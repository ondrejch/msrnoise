"""TFM-C P5: TRIGA K(omega) from the P3 exports -- the V6 identity gates, the
reported diagnostics, the uncertainty band, the case loader blocks and the
``run_tfm`` exports path (msrnoise.tfm.verification,
msrnoise.workflows.tfm_exports, msrnoise.config.load_tfm_case).

Card TASK-20261002-02, phase P5 (V6 criteria; Execution record: verifier
note O2 -- the residue split by part --, the owner decisions of 2026-10-04 on
the R1 point estimate and its band, the implementer choices listed for the
verifier). Every expected value is derived here, never read from the code
under test:

* **Complex-step residue, by part.** On one-bin born-type systems (the P4
  ``one_bin`` construction: every birth produces k (1 - beta, beta_f), so k
  = scale, x0 = (1 - beta, beta) on the pooled states, psi = (1, 1), psi^T x0
  = 1) with exponential kernels F = 1/(1 + s T) the parts have closed forms
  at s = i h: the flight part -Im F(i h)/h = T/(1 + (h T)^2) (weighted by the
  production shares), the delay part -Im H_f(i h)/h = lambda_f/(lambda_f^2 +
  h^2) = (1/lambda_f)(1 - (h/lambda_f)^2 + ...), so the delay part's own
  relative truncation is sum_f (beta_f/lambda_f)((h/lambda_f)^2/(1 +
  (h/lambda_f)^2)) / sum_f beta_f/lambda_f. Verifier note O2: the
  complex-step TOTAL minus the analytic delay part, taken as the flight
  part, carries that delay truncation times the delay/flight ratio (~1550
  on TRIGA): with TRIGA-like parameters (the R1 seed-1 beta_f, decay
  constants 0.0133..2.855 /s, Lambda 5.155e-5 s) at h = 1e-8 rad/s the delay
  part is -1.8e-13 off (inside its 1e-12 gate) and the split flight part
  exact to rounding, while total-minus-analytic reads -2.8e-10, beyond the
  1e-10 flight gate. Large h (1 rad/s) makes every truncation O(1e-1) and
  checkable to rounding; normalization 'none' scales both parts by k. The
  complex step of the assembled K (products H_f F_f; REV-dccc277-03) differs
  from the sum of the split parts by the cross term sum_f beta_f (-h^2 T (1 +
  lambda_f T) / ((lambda_f - h^2 T)^2 + h^2 (1 + lambda_f T)^2)), derived
  here: -3.1e-3 of the residue at h = 1 rad/s, -1.8e-19 (below rounding) at
  the card's h; no gate uses it.
* **Multi-bin weighting.** A blind-grouping system with C = 1, a random
  production matrix and per-element exponential means: k, x0 and psi from a
  dense eigendecomposition written here (K0 = M / s_b, s the destination
  shares), the flight part sum_i psi^T (P_i / s_b o g(T_i)) x0 / k, the P3
  parameters (beta over the active columns, Lambda_TFM from the moment rows
  over all births) and the operator convention Lambda_c^op = psi^T (sum_i
  G_i o T_i) x0 / k. Without a status-3 column Lambda_c^op/(k Lambda_TFM) =
  1 and k = sum M exactly (K0 s = (sum M) s); with one (a born bin that
  receives no production but produces) both depart by closed amounts.
* **Parameter identity.** Against a gate-record entry written from the
  closed forms, then perturbed by known relative amounts: rel = |1/(1 +
  delta) - 1|; k/sum M - 1 absolute.
* **Fixed-source moments, relative error, additivity, claim rule** on
  hand-built arrays: the OD-3 rule with the gain | |K_a/K_b| - 1 | (not
  |ln|K_a/K_b||: |q| = 0.9801 is claimed at 2 %, its |ln| = 0.0201 is not),
  the phase of the ratio (wrapped), strict bounds (exactly representable
  |q| = 1.25 and phase pi/4 at the bound are not claimed), every observable
  at an omega, contiguous runs.
* **Uncertainty band** (owner 2026-10-04): half-width = k_stat se + |pooled -
  mean| strictly above pooled_bias_above_rad_s, k_stat se at and below,
  linear (a 2 se = 0.02 and |pooled - mean| = 0.03 point gives 0.05, not the
  quadrature 0.036), per point; se the complex standard error of the replica
  mean computed here from the replicas.
* **Loader.** Each refusal of the identity and reporting blocks (ConfigError,
  CLI exit 2, nothing written), the card's preregistered defaults (1e-10,
  1e-12, 1e-12 absolute, h 1e-8 with 1e-12 / 1e-10, PK 2e-3 below 10 rad/s,
  additivity 1e-13, no-kernel share 1e-3), fixed_source.mesh (default the
  source mesh, recorded in the resolved config so that an omitted and an
  explicit default give the same case and physics hashes, as the
  systematics reference default 'primary' does; the default kernel policy
  follows the binding's mesh), the Lambda-conventions eigen_variant (an
  eigenvalue-moment operator only), and physics_sha256: reporting and
  verification excluded, the fixed-source pin hashed with its mesh.
* **run_tfm on synthetic exports** (the P1 export builders, imported by
  path; four TFM-B P3 replicas whose time moments are scaled 1.0, 1.1, 1.2,
  1.3, the fourth with a heavier mesh-A bin 10; a P2 fixed-source kernel
  without a tally on element (10, 10); gates_v2 records). The gate record's
  analysis.json is written by ``tools/tfm_b_p3.resolved_mesh`` -- the TFM-B
  record of reference -- from the raw replica arrays, so the identity gates
  compare the package with the tool. The PK gate is recomputed from the V0
  forms coded here on the recorded parameters, the residue delay part from
  the closed form on the recorded beta_f^op and the exports' decay
  constants, the kernel check, additivity, the no-kernel share (the
  replica production of element (10, 10)), the band and the claim band from
  the npz arrays and the raw exports. Injected record discrepancies (beta_f
  x (1 + 3e-10), Lambda_TFM x (1 + 4e-10), k x (1 + 5e-12), k/sum M - 1 +
  2e-12), a complex step of 1e-5 rad/s and limits below the measured values
  fail exactly their gate (exit 1, outputs written); an unregistered
  candidate exits 1 and the same run with it registered exits 0 (a
  'resolved' entry: a recurrence, exit 1; a register off its pin: exit 2);
  an R1 primary with ``fixed_source.mesh: A`` carries the mesh-A binned
  cross mesh, which equals the A case's primary. A pinned register is
  verified before any export or gate record is read (a wrong pin, a missing
  file or an invalid entry: exit 2 with the readers replaced by ones that
  fail if called). The synthetic thresholds
  of lambda conventions, PK and the kernel check are declared for these
  data (index-coded moments, a 5-bin histogram), not the card's TRIGA
  values.
* **V5 unchanged.** The V5 case's case_sha256 and physics_sha256 equal the
  pre-P5 values (master 84197af); with that commit in the repository the V5
  npz of both trees is bitwise equal except the new ``applicability`` array
  (and ``source_sha256``, the package source hash).
* **Real data** (00runs/tfm_c/2026-10-04/p5-r3, skipped when absent; CI has
  no exports): every recorded gate at the card's limits, the card's
  expectations (k/sum M - 1 = -3.7e-8 and -2.1e-7 on A seeds 4 and 5, the
  binned_moment Lambda +0.14 % to +0.88 % over the eigenvalue means, the
  no-kernel share 1.2-1.9e-5, the fallback sensitivity 3.17e-5), the
  residue delay part against the closed form on the recorded parameters,
  the O2 reading beyond 1e-10, the band and the OD-3 claim band 0.01-31.6
  rad/s recomputed from the npz (its edge set by the phase spread). p5-r4
  and p5-r5 (after the round-1 and round-2 fixes): every V6 gate and npz
  array as p5-r3 (except the case and source hashes).
* **Register attribution rule** (after p5-r4, REV-3a48918-01), written
  here from the register header: (a) every registering entry carries a
  component of an exact additive decomposition of the candidate's own
  discrepancy D (kernel form, mean-time dispersion, one-time-scale
  structure, Lambda and beta parts, mesh representation; a configuration
  displacement is none); (b) the residual D - sum of the registered
  components lies within eps_rel |ref| at EVERY band point (not a band
  maximum); (c) the largest registered component reaches half the size
  beyond the floor. Unit-tested on synthetic candidates. On p5-r5 the
  decompositions are rebuilt here (D from the run's npz; PK, LAMBDA, BETA
  and the cross-mesh parts from the V0 forms on the recorded parameters;
  the probe's exponential TFM checked bitwise against the run's exponential
  variant) and are exact, and all 74 candidates pass with the committed
  register's patterns. The superseded linear-sum rule is kept to show the
  review's finding: it registered the 12 R1 TFM-vs-PK candidates by
  dispersion plus the pooled-shape displacement without the kernel form,
  which the new rule refuses (residual 1.4-39 x the floor without it).
  The register a run pinned is history once notes-only edits re-pin it: the
  tests require the committed register to register exactly what the run's
  pinned copy did (same entries, match blocks and statuses), the two
  entries TFM-C P7c2 appended aside; the P5 records' register pin is
  P5_REGISTER_SHA, the file at P5_ERA (the commit before P7c2).
* **tools/tfm_c_attribution.py** (decompose / table / born-type): --help and
  exit 2 on invalid input (append-only outputs); a synthetic round trip
  (the A and R1 synthetic cases through run_tfm, decompose, table under a
  mixed register) checked independently -- the exponential TFM is the run's
  exponential variant, the uniform-mean operator keeps Lambda_c^op (its PK
  equals the exponential one), every decomposition is exact and every
  verdict is the rule's as written here; the tool's outputs on p5-r5 equal
  the p5-r5 evidence arrays bitwise and its table row for row (74/74), and
  the p5-r6/A rerun equals p5-r5/A except case_sha256. Every scalar
  candidate carries its own difference (Lambda_c: LAMBDA, beta: BETA; the
  tool counted only Lambda_c until bfeac74), and the table rerun by the
  fixed tool (attribution-p5-r5-table2) equals the first row for row. The
  tool sha256 a table manifest records is history (pinned per table): the
  table regenerated after the P6b ReplicaPool rename
  (attribution-p5-r5-table3, tool 7f4edef9 = 53b2669) is table2's, file for
  file, and the tool changed between the two only in that import.

No OpenMC, no h5py, no committed real artifacts.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, tfm
from msrnoise.tfm import verification as vf
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm, tfm_exports

from p8a_refine import gate_verdicts, run_tfm_argv, u2_arrays
from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
PYPATH = str(PKG.parent)
EPS = float(np.finfo(float).eps)

# TRIGA-like kinetics (R1 seed 1 of the P3 reprov exports, rounded; the
# decay constants of the TFM-B gate records)
TRIGA_BETA_F = np.array([2.527e-4, 1.309e-3, 1.249e-3, 2.804e-3, 1.158e-3, 4.839e-4])
TRIGA_LAM = np.array([0.0133, 0.0327, 0.121, 0.303, 0.850, 2.855])
TRIGA_LAMBDA = 5.155e-5
BETA6 = 0.0065 * np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])
LAM6 = np.array([0.0125, 0.0318, 0.109, 0.317, 1.35, 8.64])


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ===================================================== one-bin closed forms

def one_bin(beta_f, T_p, T_d=None, scale=1.0):
    """One bin, every birth (any born type) produces scale x (1 - beta,
    beta_f) (k = scale); exponential-form moments with mean T_p (prompt
    production) and T_d (delayed production; default T_p)."""
    T_d = T_p if T_d is None else T_d
    w = np.concatenate([[1.0 - beta_f.sum()], beta_f])
    nu = scale * w[:, None, None] * np.ones((1, 1, 1))
    de = nu[..., None] * beta_f
    pm0 = scale * (1.0 - beta_f.sum()) * np.ones((1, 1))
    pm = np.stack([pm0, pm0 * T_p, 2.0 * pm0 * T_p * T_p])
    dm0 = scale * np.ones((1, 1, 1)) * beta_f
    dm = np.stack([dm0, dm0 * T_d, 2.0 * dm0 * T_d * T_d])
    return nu, de, tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))


def one_bin_op(beta_f, lam, T_p, T_d=None, scale=1.0, normalization='critical',
               grouping='pooled', kernel_policy='exponential'):
    nu, de, mom = one_bin(beta_f, T_p, T_d, scale)
    return tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping,
                                       normalization=normalization,
                                       kernel_policy=kernel_policy)


def g_exp(T, h):
    """-Im F(i h)/h of F = 1/(1 + s T): T/(1 + (h T)^2)."""
    return T / (1.0 + (h * T) ** 2)


def g_delay(lam, h):
    """-Im H(i h)/h of H = lambda/(lambda + s): lambda/(lambda^2 + h^2)."""
    return lam / (lam * lam + h * h)


def residue_closed(beta_f, lam, T_p, T_d, h, scale=1.0, k_norm=None):
    """Closed forms of the one-bin residue parts (analytic and complex step),
    the complex step of the assembled K (products H_f F_f), its cross term
    against the sum of the split parts, and the O2 readings (a total minus
    the analytic delay part, against the analytic flight part).

    Cross term of family f (exponential F, s = i h): H F - H - F + 1 = (H -
    1)(F - 1) = (i h)^2 T / ((lambda + i h)(1 + i h T)), whose -Im(.)/h is
    -h^2 T (1 + lambda T) / ((lambda - h^2 T)^2 + h^2 (1 + lambda T)^2)."""
    kn = scale if k_norm is None else k_norm
    b = float(beta_f.sum())
    c = scale / kn
    an_f = c * ((1 - b) * T_p + b * T_d)
    an_d = c * float(np.sum(beta_f / lam))
    cs_f = c * ((1 - b) * g_exp(T_p, h) + b * g_exp(T_d, h))
    cs_d = c * float(np.sum(beta_f * g_delay(lam, h)))
    # the product H_f F_f of the delayed types at s = i h, complex-step total
    s = 1j * h
    prod = (1 - b) / (1 + s * T_p) + np.sum(beta_f * lam / (lam + s) / (1 + s * T_d))
    cs_total = c * float(-prod.imag / h)
    trunc = float(np.sum(beta_f / lam * (h / lam) ** 2 / (1 + (h / lam) ** 2))
                  / np.sum(beta_f / lam))
    cross = c * float(np.sum(beta_f * (-h * h * T_d * (1 + lam * T_d))
                             / ((lam - h * h * T_d) ** 2 + h * h * (1 + lam * T_d) ** 2)))
    return {'an_f': an_f, 'an_d': an_d, 'cs_f': cs_f, 'cs_d': cs_d, 'cs_total': cs_total,
            'cross': cross, 'flight_rel': cs_f / an_f - 1, 'delay_rel': cs_d / an_d - 1,
            'delay_trunc': -trunc, 'o2': (cs_total - an_d) / an_f - 1,
            'o2_split': (cs_f + cs_d - an_d) / an_f - 1}


@pytest.mark.parametrize('normalization', ['critical', 'none'])
@pytest.mark.parametrize('scale', [1.0, 1.37])
def test_complex_step_residue_parts_against_closed_forms_at_large_h(normalization, scale):
    """h = 1 rad/s (truncations O(1e-1)): each part of the split complex step
    equals its closed form to rounding, the analytic parts are Lambda_c^op =
    (1 - beta) T_p + beta T_d and sum_f beta_f/lambda_f (times k/k_norm),
    their sum is psi^T K1 x0, the recorded delay truncation estimate is the
    leading term and the corrected delay part is exact."""
    h = 1.0
    T_p, T_d = 4.5e-2, 7.0e-2            # h T ~ 0.05: the flight truncation is visible too
    op = one_bin_op(BETA6, LAM6, T_p, T_d, scale=scale, normalization=normalization)
    want = residue_closed(BETA6, LAM6, T_p, T_d, h, scale,
                          k_norm=scale if normalization == 'critical' else 1.0)
    r = vf.complex_step_residue(op, h)
    assert r['h_rad_s'] == h
    an, cs = r['analytic'], r['complex_step']
    assert an['flight_part_s'] == pytest.approx(want['an_f'], rel=1e-14)
    assert an['delay_part_s'] == pytest.approx(want['an_d'], rel=1e-14)
    assert an['psi_K1_x0_s'] == pytest.approx(want['an_f'] + want['an_d'], rel=1e-14)
    assert abs(r['analytic_identity_rel']) <= 4 * EPS
    assert cs['flight_part_s'] == pytest.approx(want['cs_f'], rel=1e-13)
    assert cs['delay_part_s'] == pytest.approx(want['cs_d'], rel=1e-13)
    assert cs['total_s'] == pytest.approx(want['cs_f'] + want['cs_d'], rel=1e-13)
    assert r['flight_rel'] == pytest.approx(want['flight_rel'], rel=1e-10)
    assert r['delay_rel'] == pytest.approx(want['delay_rel'], rel=1e-10)
    assert want['flight_rel'] < -1e-3 and want['delay_rel'] < -1e-2       # really visible
    # leading-order truncation estimate sum (beta/lambda)(h/lambda)^2 / sum beta/lambda
    lead = -np.sum(BETA6 / LAM6 * (h / LAM6) ** 2) / np.sum(BETA6 / LAM6)
    assert r['delay_truncation_rel_estimate'] == pytest.approx(lead, rel=1e-12)
    assert abs(r['delay_corrected_rel']) <= 1e-14
    # the recorded 'total' is the sum of the split parts, and the O2 diagnostic
    # is that sum minus the analytic delay part, against the flight part
    split_o2 = (want['cs_f'] + want['cs_d'] - want['an_d']) / want['an_f'] - 1
    assert r['o2_flight_from_total_minus_analytic_delay_rel'] == pytest.approx(split_o2,
                                                                              rel=1e-10)
    # at finite h the complex step of the assembled K (products H_f F_f) is NOT the
    # sum of the separate parts: they differ by the cross term derived in
    # residue_closed (here -3.1e-3 of the total); the split is what isolates each
    # part; at the card's h = 1e-8 the two agree to ~1e-19
    assert want['cs_total'] - (want['cs_f'] + want['cs_d']) == pytest.approx(want['cross'],
                                                                             rel=1e-9)
    an_total = want['an_f'] + want['an_d']
    assert want['cross'] / an_total < -1e-4
    # REV-dccc277-03: the assembled complex step recorded beside the split parts
    assert cs['assembled_total_s'] == pytest.approx(want['cs_total'], rel=1e-13)
    assert r['assembled_total_rel'] == pytest.approx(want['cs_total'] / an_total - 1, rel=1e-9)
    assert r['assembled_minus_sum_of_parts_rel'] == pytest.approx(want['cross'] / an_total,
                                                                   rel=1e-8)
    assert r['o2_flight_from_assembled_total_minus_analytic_delay_rel'] == pytest.approx(
        want['o2'], rel=1e-10)
    # total_s stays the sum of the split parts
    assert cs['total_s'] == pytest.approx(want['cs_f'] + want['cs_d'], rel=1e-13)
    assert r['total_rel'] == pytest.approx((want['cs_f'] + want['cs_d']) / an_total - 1,
                                           rel=1e-9)


def test_complex_step_residue_o2_triga_like_split_passes_total_minus_analytic_fails():
    """Verifier note O2 at the card's h = 1e-8 rad/s on a TRIGA-like one-bin
    system: the delay part is off by its own truncation, -1.8e-13 relative
    (inside the 1e-12 gate); the split flight part is exact to rounding
    (inside 1e-10); taking the flight part as the complex-step total minus
    the analytic delay part reads the delay truncation times the
    delay/flight ratio, ~ -2.8e-10: beyond the 1e-10 flight gate."""
    h = vf.COMPLEX_STEP_H
    assert h == 1e-8                                            # the card's step
    op = one_bin_op(TRIGA_BETA_F, TRIGA_LAM, TRIGA_LAMBDA, scale=0.99495)
    r = vf.complex_step_residue(op)
    want = residue_closed(TRIGA_BETA_F, TRIGA_LAM, TRIGA_LAMBDA, TRIGA_LAMBDA, h, 0.99495)
    ratio = want['an_d'] / want['an_f']
    assert 1400 < ratio < 1700                                  # delay dominates the residue
    assert -1.0e-12 < want['delay_trunc'] < -1.0e-13
    assert r['delay_rel'] == pytest.approx(want['delay_trunc'], abs=2e-15)
    assert abs(r['delay_rel']) <= 1e-12                         # the delay gate passes
    assert abs(r['flight_rel']) <= 4 * EPS                      # the split flight part
    assert abs(r['flight_rel']) <= 1e-10
    o2 = r['o2_flight_from_total_minus_analytic_delay_rel']
    assert o2 == pytest.approx(want['delay_trunc'] * ratio, rel=2e-3)
    assert o2 == pytest.approx(want['o2'], rel=2e-3)
    assert o2 < -1e-10                                          # would fail the flight gate
    assert -4e-10 < o2 < -2e-10
    # at h = 1e-8 the split sum is the complex step of the assembled K(s) (the
    # products H_f F_f): closed form, and the operator's assembled K(i h)
    assert r['complex_step']['total_s'] == pytest.approx(want['cs_total'], rel=1e-15)
    kk = op.K(1j * h)
    kk = kk if isinstance(kk, np.ndarray) else kk.toarray()
    assembled = float(-(op.psi @ (kk @ op.x0)).imag / h)
    assert r['complex_step']['total_s'] == pytest.approx(assembled, rel=1e-14)
    # REV-dccc277-03 fields at the card's h: the assembled total is the closed-form
    # product total, its cross term (-1.8e-19) is below rounding, and the O2 reading
    # from the assembled total is the same -2.8e-10 (beyond the 1e-10 flight gate)
    an_total = want['an_f'] + want['an_d']
    assert abs(want['cross'] / an_total) < 1e-18
    assert r['complex_step']['assembled_total_s'] == pytest.approx(want['cs_total'], rel=1e-15)
    assert abs(r['assembled_minus_sum_of_parts_rel']) <= 1e-15
    assert r['assembled_total_rel'] == pytest.approx(r['total_rel'], abs=1e-15)
    o2a = r['o2_flight_from_assembled_total_minus_analytic_delay_rel']
    assert o2a == pytest.approx(o2, abs=1e-12) and o2a < -1e-10


def test_complex_step_residue_h_is_validated_and_instantaneous_delayed_kernel():
    op = one_bin_op(BETA6, LAM6, 4.5e-4)
    for bad in (0.0, -1e-8, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='finite and > 0'):
            vf.complex_step_residue(op, bad)
    # delayed_kernel 'instantaneous': the delayed types carry F = 1 (mean 0), so the
    # flight part is the prompt share only, (1 - beta) T, in both evaluations
    nu, de, mom = one_bin(BETA6, 4.5e-4, 9.0e-4)
    opi = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, kernel_policy='exponential',
                                      delayed_kernel='instantaneous')
    r = vf.complex_step_residue(opi, 1e-8)
    b = BETA6.sum()
    assert r['analytic']['flight_part_s'] == pytest.approx((1 - b) * 4.5e-4, rel=1e-14)
    assert r['complex_step']['flight_part_s'] == pytest.approx((1 - b) * 4.5e-4, rel=1e-14)


# ============================================== multi-bin systems (blind, C = 1)

def blind_system(n=4, seed=11, status3=False, beta=0.007, lam=0.08):
    """C = 1, blind grouping: total production M[d, b] (random), delayed
    fraction beta (1 + 0.3 u[d, b]) per element, exponential means T0[d, b]
    (prompt) and T1[d, b] (delayed). status3: the last bin receives no
    production (no births there) but its births column produces."""
    rng = np.random.default_rng(seed)
    M = rng.uniform(0.2, 1.0, (n, n))
    if status3:
        M[-1, :] = 0.0
    bel = beta * (1 + 0.3 * rng.uniform(-1, 1, (n, n)))
    T0 = rng.uniform(2e-5, 9e-5, (n, n))
    T1 = rng.uniform(2e-5, 9e-5, (n, n))
    w = np.array([1 - beta, beta])                       # born-type shares (pooled away)
    nu = w[:, None, None] * M[None]
    de = (nu * bel[None])[..., None]
    P0, P1 = M * (1 - bel), M * bel
    pm = np.stack([P0, P0 * T0, 2 * P0 * T0 ** 2])
    dm = np.stack([P1, P1 * T1, 2 * P1 * T1 ** 2])[..., None]
    mom = tfm.MomentSet(pm, dm, pm + dm[..., 0])
    lamv = np.array([lam])
    op = tfm.TFMOperator.from_arrays(nu, de, lamv, mom, grouping='blind',
                                     kernel_policy='exponential')
    return op, {'M': M, 'P': (P0, P1), 'T': (T0, T1), 'lam': lam}


def blind_reference(sysd):
    """k, x0, psi (psi^T x0 = 1) on the active bins, the operator- and
    P3-convention parameters, written out from the definitions."""
    M = sysd['M']
    P0, P1 = sysd['P']
    T0, T1 = sysd['T']
    tot = M.sum()
    s = M.sum(axis=1) / tot                              # destination shares = births
    act = np.flatnonzero(s > 0)
    K0 = M[np.ix_(act, act)] / s[act][None, :]
    w, vr = np.linalg.eig(K0.T)                          # left vectors of K0
    i = int(np.argmax(w.real))
    psi = np.abs(vr[:, i].real)
    w2, vr2 = np.linalg.eig(K0)
    j = int(np.argmax(w2.real))
    x0 = np.abs(vr2[:, j].real)
    x0 /= x0.sum()
    psi /= psi @ x0
    k = float(w2[j].real)
    G0 = P0[np.ix_(act, act)] / s[act][None, :]
    G1 = P1[np.ix_(act, act)] / s[act][None, :]
    lam_c = float(psi @ ((G0 * T0[np.ix_(act, act)] + G1 * T1[np.ix_(act, act)]) @ x0)) / k
    beta_op = float(psi @ (G1 @ x0)) / k
    # P3: beta over the active columns (unweighted by x0), Lambda from the rows over
    # all births (status-3 columns included), importance of the receiving bin
    psi_full = np.zeros(M.shape[0])
    psi_full[act] = psi
    pr0 = P0[:, act].sum(axis=1)
    pr1 = P1[:, act].sum(axis=1)
    beta_p3 = float(psi_full @ pr1 / (psi_full @ (pr0 + pr1)))
    rows1 = (P0 * T0 + P1 * T1).sum(axis=1)
    rows0 = (P0 + P1).sum(axis=1)
    lam_tfm = float(psi_full @ rows1 / (k * (psi_full @ rows0)))
    return {'k': k, 'x0': x0, 'psi': psi, 'act': act, 'sum_M': tot, 'Lambda_c': lam_c,
            'beta_op': beta_op, 'beta_p3': beta_p3, 'Lambda_TFM': lam_tfm,
            'delay': beta_op / sysd['lam'], 'G': (G0, G1)}


@pytest.mark.parametrize('status3', [False, True])
def test_complex_step_residue_weights_psi_and_x0_on_a_multibin_operator(status3):
    """The flight part is sum_i psi^T (G_i o g(T_i)) x0 / k with the
    operator's own Perron pair (psi^T x0 = 1), each element's own mean; the
    delay part beta_op g_delay(lambda); written here from a dense
    eigendecomposition. h = 3e3 rad/s makes h T ~ 0.1-0.3."""
    op, sysd = blind_system(status3=status3)
    ref = blind_reference(sysd)
    assert op.k == pytest.approx(ref['k'], rel=1e-13)
    h = 3.0e3
    G0, G1 = ref['G']
    a = ref['act']
    T0, T1 = (t[np.ix_(a, a)] for t in sysd['T'])
    flight = float(ref['psi'] @ ((G0 * g_exp(T0, h) + G1 * g_exp(T1, h)) @ ref['x0'])) / ref['k']
    delay = ref['beta_op'] * g_delay(sysd['lam'], h)
    r = vf.complex_step_residue(op, h)
    assert r['analytic']['flight_part_s'] == pytest.approx(ref['Lambda_c'], rel=1e-12)
    assert r['analytic']['delay_part_s'] == pytest.approx(ref['delay'], rel=1e-12)
    assert r['complex_step']['flight_part_s'] == pytest.approx(flight, rel=1e-12)
    assert r['complex_step']['delay_part_s'] == pytest.approx(delay, rel=1e-12)
    assert r['flight_rel'] == pytest.approx(flight / ref['Lambda_c'] - 1, rel=1e-9)
    assert r['flight_rel'] < -1e-3


# ============================================= parameter identity, conventions

def _resolved_from(ref, **perturb):
    out = {'beta_by_family': [ref['beta_p3']], 'beta': ref['beta_p3'],
           'lambda_s': ref['Lambda_TFM'], 'k': ref['k'],
           'k_over_sum_production_minus_1': ref['k'] / ref['sum_M'] - 1.0}
    out.update(perturb)
    return out


@pytest.mark.parametrize('status3', [False, True])
def test_parameter_identity_against_the_p3_convention_closed_forms(status3):
    """The P3 convention: beta over the operator's active columns (importance
    of the receiving bin, not weighted by x0) and Lambda_TFM from the moment
    rows summed over ALL births (status-3 column included); k the Perron
    root and k/sum M - 1 (exactly 0 without a status-3 column: K0 s = (sum
    M) s). Every relative difference is at rounding against these closed
    forms."""
    op, sysd = blind_system(status3=status3)
    ref = blind_reference(sysd)
    rec = vf.parameter_identity(op, _resolved_from(ref))
    for key in ('beta_by_family_rel_max', 'beta_rel', 'Lambda_TFM_rel', 'k_rel'):
        assert rec[key] <= 1e-12, key
    assert rec['k_over_sum_M_minus_1_abs_diff'] <= 1e-14
    if status3:
        # the last bin's births column is dropped: k < sum M by its production share
        assert ref['k'] / ref['sum_M'] - 1 < -0.05
        assert rec['k_over_sum_M_minus_1'] == pytest.approx(ref['k'] / ref['sum_M'] - 1,
                                                            rel=1e-12)
        # Lambda_TFM counts the dropped column's moments, Lambda_c^op does not
        assert abs(ref['Lambda_c'] / (ref['k'] * ref['Lambda_TFM']) - 1) > 1e-3
    else:
        assert abs(rec['k_over_sum_M_minus_1']) <= 4 * EPS
        assert ref['Lambda_c'] / (ref['k'] * ref['Lambda_TFM']) == pytest.approx(1, abs=1e-13)
    assert rec['values']['beta'] == pytest.approx(ref['beta_p3'], rel=1e-12)
    assert rec['recorded']['Lambda_TFM_s'] == ref['Lambda_TFM']


def test_parameter_identity_reports_injected_relative_and_absolute_differences():
    op, sysd = blind_system()
    ref = blind_reference(sysd)
    d_b, d_l, d_k, d_ks = 3e-10, -7e-9, 5e-12, 2e-12
    rec = vf.parameter_identity(op, _resolved_from(
        ref, beta_by_family=[ref['beta_p3'] * (1 + d_b)], beta=ref['beta_p3'] * (1 + d_b),
        lambda_s=ref['Lambda_TFM'] * (1 + d_l), k=ref['k'] * (1 + d_k),
        k_over_sum_production_minus_1=ref['k'] / ref['sum_M'] - 1 + d_ks))
    assert rec['beta_by_family_rel_max'] == pytest.approx(abs(1 / (1 + d_b) - 1), rel=1e-3)
    assert rec['beta_rel'] == pytest.approx(abs(1 / (1 + d_b) - 1), rel=1e-3)
    assert rec['Lambda_TFM_rel'] == pytest.approx(abs(1 / (1 + d_l) - 1), rel=1e-5)
    assert rec['k_rel'] == pytest.approx(d_k, rel=1e-3)
    # k/sum M - 1 is compared ABSOLUTELY (seeds 4 and 5 of mesh A: ~1e-7)
    assert rec['k_over_sum_M_minus_1_abs_diff'] == pytest.approx(d_ks, rel=1e-3)


def test_parameter_identity_zero_families_mismatch_and_missing_rows():
    op = one_bin_op(BETA6, LAM6, 4.5e-4)
    p3 = op.p3_parameters()
    base = {'beta_by_family': p3['beta_by_family'], 'beta': p3['beta'],
            'lambda_s': p3['Lambda_TFM_s'], 'k': op.k, 'k_over_sum_production_minus_1': 0.0}
    assert vf.parameter_identity(op, base)['beta_by_family_rel_max'] <= 1e-15
    # one family off by 1e-9: the family gate is the WORST family (not a mean),
    # the total beta moves by its share only
    one = list(p3['beta_by_family'])
    one[3] *= 1 + 1e-9
    r1 = vf.parameter_identity(op, dict(base, beta_by_family=one))
    assert r1['beta_by_family_rel_max'] == pytest.approx(1e-9, rel=1e-5)
    assert r1['beta_by_family_rel'][3] == r1['beta_by_family_rel_max']
    assert max(r1['beta_by_family_rel'][:3] + r1['beta_by_family_rel'][4:]) <= 1e-15
    # a recorded zero against a nonzero operator value: inf, never 0
    bad = dict(base, beta_by_family=[0.0] + list(p3['beta_by_family'][1:]))
    assert vf.parameter_identity(op, bad)['beta_by_family_rel_max'] == float('inf')
    with pytest.raises(TFMDataError, match='families'):
        vf.parameter_identity(op, dict(base, beta_by_family=p3['beta_by_family'][:5]))
    # an operator without P3 moment rows has no Lambda_TFM
    nu, de, mom = one_bin(BETA6, 4.5e-4)
    shared = tfm.MomentSet(mom.prompt, mom.delayed.sum(axis=3), mom.total, 'derived',
                           np.ones((1, 1)))
    op2 = tfm.TFMOperator.from_arrays(nu, de, LAM6, shared, kernel_policy='exponential')
    assert op2.p3_parameters()['Lambda_TFM_s'] is None
    with pytest.raises(TFMDataError, match='no P3 moment rows'):
        vf.parameter_identity(op2, base)


def test_lambda_convention_ratio_one_bin_and_eigenvalue_policy_truth_table():
    """One bin, uniform T: Lambda_c^op = T and Lambda_TFM = (rows M1 / rows
    M0)/k = T/k, so Lambda_c^op/(k Lambda_TFM) = 1 to rounding.
    is_eigenvalue_policy: every form an eigenvalue-moment form (two_moment,
    gamma, exponential) AND the delayed production carrying the element
    kernel."""
    op = one_bin_op(BETA6, LAM6, 4.5e-4, scale=1.2)
    d = op.parameters()['difference']['Lambda_c_op_over_k_Lambda_TFM_minus_1']
    assert abs(d) <= 4 * EPS
    nu, de, mom = one_bin(BETA6, 4.5e-4, 6e-4)
    for policy, dk, want in (('two_moment', 'element', True), ('gamma', 'element', True),
                             ('exponential', 'element', True),
                             ('gamma>exponential', 'element', True),
                             ('exponential', 'instantaneous', False)):
        o = tfm.TFMOperator.from_arrays(nu, de, LAM6, mom, kernel_policy=policy,
                                        delayed_kernel=dk)
        assert vf.is_eigenvalue_policy(o) is want, (policy, dk)

    class Fake:
        delayed_kernel = 'element'
    for policy, want in (('binned_moment>two_moment', False), ('binned>exponential', False),
                         ('exact', False), ('instantaneous', False), ('two_moment', True)):
        f = Fake()
        f.kernel_policy = policy
        assert vf.is_eigenvalue_policy(f) is want, policy


# ================================================== fixed-source moments

def test_fixed_source_moments_substitutes_tallied_elements_for_every_type():
    """Elements tallied by the fixed-source run (histogram mass > 0, M0 > 0,
    M1 > 0) take that run's total moments for EVERY production type
    (type-blind, as the binned kernels) with kappa 1; every other element
    keeps the eigenvalue moments (and its kappa)."""
    rng = np.random.default_rng(5)
    n, C, J = 3, 2, 4
    prompt = rng.uniform(1, 2, (3, n, n))
    delayed = rng.uniform(0.01, 0.02, (3, n, n, C))
    total = prompt + delayed.sum(axis=3)
    fm = rng.uniform(3, 4, (3, n, n))
    fa = rng.uniform(0.1, 1, (n, n, J))
    fa[0, 1] = 0.0                       # no histogram mass
    fm[0, 2, 2] = 0.0                    # no M0
    fm[1, 1, 0] = 0.0                    # no M1
    ok = np.ones((n, n), dtype=bool)
    ok[0, 1] = ok[2, 2] = ok[1, 0] = False
    mom = tfm.MomentSet(prompt, delayed, total, label='r1')
    out, mask = vf.fixed_source_moments(mom, {'a': fa, 'm': fm})
    assert np.array_equal(mask, ok)
    for i in range(C + 1):
        m, _ = out.for_type(i)
        src = prompt if i == 0 else delayed[..., i - 1]
        assert np.array_equal(m[:, ok], fm[:, ok]) and np.array_equal(m[:, ~ok], src[:, ~ok])
    assert np.array_equal(out.total[:, ok], fm[:, ok])
    assert np.array_equal(out.total[:, ~ok], total[:, ~ok])
    assert out.delayed_origin == 'tallied' and out.delayed_kappa is None
    assert 'fixed_source_moments(r1)' == out.label
    # derived (family-summed) delayed moments: kappa 1 where substituted, kept elsewhere
    kappa = rng.uniform(1, 30, (n, n))
    der = tfm.MomentSet(prompt, delayed.sum(axis=3), total, 'derived', kappa)
    out2, mask2 = vf.fixed_source_moments(der, {'a': fa, 'm': fm})
    assert np.array_equal(mask2, ok)
    assert np.array_equal(out2.delayed[:, ok], fm[:, ok])
    assert np.array_equal(out2.delayed_kappa[ok], np.ones(ok.sum()))
    assert np.array_equal(out2.delayed_kappa[~ok], kappa[~ok])
    with pytest.raises(TFMDataError, match='does not match'):
        vf.fixed_source_moments(mom, {'a': fa[:2, :2], 'm': fm[:, :2, :2]})


# ================================================ relative error, additivity

def test_relative_error_pointwise_abs_denominators_and_omega_restriction():
    w = np.array([1.0, 10.0, 100.0, 1000.0])
    ref = np.ones((4, 2, 3), dtype=complex) * (2.0 - 1.0j)
    ref[:, 1, :] *= 1e-3                               # a small observable: pointwise counts
    k = ref.copy()
    k[1, 1, 2] *= 1 + 4e-3                             # 4e-3 at omega 10 on the small one
    k[3, 0, 0] *= 1 + 0.2                              # 0.2 at omega 1000
    r = vf.relative_error(k, ref, w)
    assert r['max_rel'] == pytest.approx(0.2, rel=1e-12)
    assert r['argmax_index'] == [3, 0, 0] and r['omega_at_max_rad_s'] == 1000.0
    assert r['n_omega'] == 4
    r10 = vf.relative_error(k, ref, w, 10.0)           # omega <= 10 (inclusive)
    assert r10['n_omega'] == 2
    assert r10['max_rel'] == pytest.approx(4e-3, rel=1e-10)
    assert r10['omega_at_max_rad_s'] == 10.0
    # per omega abs-max form: max |dK| over max |ref| (the small observable's
    # 4e-3 shrinks to 4e-6 there)
    assert r10['per_omega_rel_absmax'][1] == pytest.approx(4e-6, rel=1e-8)
    assert r10['max_rel_absmax'] == pytest.approx(4e-6, rel=1e-8)
    assert r10['pointwise'].shape == (2, 2, 3)
    with pytest.raises(ValueError, match='no omega'):
        vf.relative_error(k, ref, w, 0.5)
    with pytest.raises(ValueError, match='shape'):
        vf.relative_error(k[:, :1], ref, w)


def test_relative_error_zero_reference_and_all_negative_reference():
    """0/0 = 0 and x/0 = inf pointwise; an all-negative reference (real,
    complex dtype) against K = -ref gives 2, never a vacuous pass of a
    signed-max denominator; K = 0.5 ref gives 0.5 both ways."""
    ref = -np.array([[[1.0, 2.0]], [[3.0, 4.0]]], dtype=complex)        # (2, 1, 2)
    assert vf.relative_error(-ref, ref)['max_rel'] == pytest.approx(2.0)
    assert vf.relative_error(-ref, ref)['max_rel_absmax'] == pytest.approx(2.0)
    half = vf.relative_error(0.5 * ref, ref)
    assert half['max_rel'] == pytest.approx(0.5) and half['max_rel_absmax'] == pytest.approx(0.5)
    z = np.zeros((1, 1, 2), dtype=complex)
    assert vf.relative_error(z, z)['max_rel'] == 0.0
    k = z.copy()
    k[0, 0, 1] = 1e-30
    assert vf.relative_error(k, z)['max_rel'] == float('inf')


def test_additivity_of_regional_modes():
    """K[omega, det, mode] with mode 0 = total and modes 1, 2 parts: an exact
    partition gives 0; a known defect eps at one point gives |eps|/|total|."""
    rng = np.random.default_rng(2)
    p1 = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
    p2 = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
    k = np.stack([p1 + p2, p1, p2, 3 * p1], axis=2)
    assert vf.additivity(k, 0, [1, 2])['max_rel'] <= 4 * EPS
    eps = 1e-9 * (1 + 1j)
    k2 = k.copy()
    k2[3, 1, 0] += eps
    a = vf.additivity(k2, 0, [1, 2])
    tot = k2[3, 1, 0]
    assert a['max_rel'] == pytest.approx(abs(eps) / abs(tot), rel=1e-6)
    assert a['argmax_index'][:2] == [3, 1]
    # a part listed twice is not a partition: the error is the part itself
    assert vf.additivity(k, 0, [1, 2, 2])['max_rel'] > 0.1


# ======================================================== OD-3 claim band

def _q_field(q):
    """K_a = q K_b on K_b = 2 - i (omega, 1, 1)."""
    kb = np.full((len(q), 1, 1), 2.0 - 1.0j)
    return np.asarray(q, dtype=complex).reshape(-1, 1, 1) * kb, kb


def test_claim_band_gain_is_the_relative_magnitude_not_the_log():
    """|q| = 0.9801: gain 0.0199 < 2 % (claimed); |ln 0.9801| = 0.0201 would
    not be. |q| = 1.0202: gain 0.0202 (not claimed); ln 1.0202 = 0.01999 would
    be."""
    w = np.array([1.0, 2.0, 3.0])
    ka, kb = _q_field([0.9801, 1.0202, 1.0])
    cb = vf.claim_band(ka, kb, w, gain_max=0.02, phase_max=0.02, detectors=['b'], modes=['m'])
    assert abs(np.log(0.9801)) > 0.02 and abs(np.log(1.0202)) < 0.02
    assert list(cb['claimed']) == [True, False, True]
    assert cb['gain_spread'][:, 0, 0] == pytest.approx([0.0199, 0.0202, 0.0], abs=1e-12)
    assert cb['n_claimed'] == 2 and cb['n_omega'] == 3


def test_claim_band_phase_of_the_ratio_wrapped_and_strict_bounds():
    """The phase spread is |angle(K_a/K_b)| (wrapped: K_a at pi - 0.0025 and
    K_b at -pi + 0.0025 differ by 0.005 rad, not 2 pi - 0.005); both bounds
    strict: |q| = 1.25 at gain_max 0.25 and angle(1 + i) = pi/4 at
    phase_max pi/4 (exact doubles) are not claimed, just below they are."""
    w = np.arange(1.0, 5.0)
    a = np.array([np.exp(1j * (np.pi - 0.0025)), 1.25, 1.0 + 1.0j, 1.2499999])
    b = np.array([np.exp(-1j * (np.pi - 0.0025)), 1.0, 1.0, 1.0])
    ka, kb = a.reshape(-1, 1, 1), b.reshape(-1, 1, 1)
    cb = vf.claim_band(ka, kb, w, gain_max=0.25, phase_max=np.pi / 4, detectors=['b'],
                       modes=['m'])
    assert np.angle(1.0 + 1.0j) == np.pi / 4 and abs(1.25) - 1 == 0.25
    assert cb['phase_spread'][0, 0, 0] == pytest.approx(0.005, abs=1e-12)
    assert list(cb['claimed']) == [True, False, False, True]
    cb2 = vf.claim_band(ka, kb, w, gain_max=0.5, phase_max=0.004, detectors=['b'], modes=['m'])
    assert list(cb2['claimed']) == [False, True, False, True]


def test_claim_band_every_observable_runs_bands_and_refusals():
    """An omega is claimed only when every (detector, mode) passes; the
    claimed intervals are the contiguous runs of claimed grid points (a
    single point, a run ending at the last point); per-observable and
    per-band maxima; a zero reference refuses; shapes must match."""
    w = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4])
    kb = np.ones((7, 2, 2), dtype=complex) * (1.0 + 0.5j)
    q = np.ones((7, 2, 2), dtype=complex)
    q[1, 1, 0] = 1.05                     # one observable fails at 0.1
    q[3, 0, 1] = np.exp(0.03j)            # phase fails at 10
    q[4, 1, 1] = 0.97                     # gain 0.03 fails at 100
    ka = q * kb
    cb = vf.claim_band(ka, kb, w, gain_max=0.02, phase_max=0.02, detectors=['b', 'p'],
                       modes=['nu', 'src'],
                       bands=[('lo', 0.01, 1.0), ('hi', 10.0, 1e4), ('none', 2.0, 3.0)])
    assert list(cb['claimed']) == [True, False, True, False, False, True, True]
    assert cb['claimed_intervals_rad_s'] == [[0.01, 0.01], [1.0, 1.0], [1000.0, 1e4]]
    po = cb['per_observable']
    assert po['p/nu']['gain_spread_max'] == pytest.approx(0.05, rel=1e-12)
    assert po['p/nu']['omega_at_gain_max'] == 0.1 and po['p/nu']['n_claimed'] == 6
    assert po['b/src']['phase_spread_max_rad'] == pytest.approx(0.03, rel=1e-12)
    assert po['b/src']['omega_at_phase_max'] == 10.0
    assert po['p/src']['gain_spread_max'] == pytest.approx(0.03, rel=1e-12)
    assert po['b/nu']['gain_spread_max'] <= 4 * EPS and po['b/nu']['n_claimed'] == 7
    bands = cb['bands']
    assert bands['lo'] == {'gain_spread_max': pytest.approx(0.05), 'phase_spread_max_rad':
                           pytest.approx(0.0, abs=1e-15), 'n_points': 3, 'n_claimed': 2,
                           'all_claimed': False}
    assert bands['hi']['n_points'] == 4 and bands['hi']['n_claimed'] == 2
    assert bands['none'] is None
    assert cb['gain_max'] == 0.02 and cb['phase_max_rad'] == 0.02 and '< 0.02' in cb['rule']
    # nothing claimed, everything claimed
    assert vf.claim_band(ka, kb, w, gain_max=1e-9, phase_max=1e-9, detectors=['b', 'p'],
                         modes=['nu', 'src'])['claimed_intervals_rad_s'] == [
        [0.01, 0.01], [1.0, 1.0], [1000.0, 1e4]]
    allc = vf.claim_band(ka, kb, w, gain_max=1.0, phase_max=1.0, detectors=['b', 'p'],
                         modes=['nu', 'src'])
    assert allc['claimed_intervals_rad_s'] == [[0.01, 1e4]] and allc['bands'] is None
    nonec = vf.claim_band(2 * kb, kb, w, gain_max=0.5, phase_max=1.0, detectors=['b', 'p'],
                          modes=['nu', 'src'])
    assert nonec['claimed_intervals_rad_s'] == [] and nonec['n_claimed'] == 0
    kz = kb.copy()
    kz[2, 0, 0] = 0
    with pytest.raises(TFMDataError, match='zero'):
        vf.claim_band(ka, kz, w, gain_max=0.02, phase_max=0.02, detectors=['b', 'p'],
                      modes=['nu', 'src'])
    with pytest.raises(ValueError, match='K\\[omega, detector, mode\\]'):
        vf.claim_band(ka[:, :, 0], kb[:, :, 0], w, gain_max=0.02, phase_max=0.02,
                      detectors=['b', 'p'], modes=['nu'])
    with pytest.raises(ValueError):
        vf.claim_band(ka, kb, w[:-1], gain_max=0.02, phase_max=0.02, detectors=['b', 'p'],
                      modes=['nu', 'src'])


# ================================================ the uncertainty band (unit)

def _band_eval(omega, det_ids=('b',), mode_ids=('m',), mesh='A'):
    ev = object.__new__(tfm_exports.ExportsEvaluation)
    ev.omega = np.asarray(omega, dtype=float)
    ev.det_ids, ev.mode_ids, ev.mesh = list(det_ids), list(mode_ids), mesh
    return ev


def test_band_half_width_linear_strictly_above_the_threshold():
    """Owner decision 2026-10-04: at omega <= 100 rad/s the half-width is
    k_stat se; strictly above 100 it is k_stat se + |pooled - mean| (linear:
    0.02 + 0.03 = 0.05, never the quadrature 0.036); per point; the
    relative half-width over |mean|; the mask; the record's summary."""
    w = np.array([10.0, 100.0, 100.00000000000001, 1000.0])
    assert w[2] > 100.0
    mean = np.full((4, 1, 1), 1.0 + 0.0j)
    se = np.full((4, 1, 1), 0.01)
    pooled = mean + np.array([0.03j, 0.03j, 0.03j, -0.04]).reshape(4, 1, 1)
    arrays, rec = _band_eval(w)._band({'K_mean': mean, 'K_se': se, 'K_pooled': pooled},
                                      {'k_stat': 2.0, 'pooled_bias_above_rad_s': 100.0})
    assert list(arrays['stats_band_sys_applied']) == [False, False, True, True]
    assert arrays['stats_band_stat_half_width'][:, 0, 0] == pytest.approx([0.02] * 4)
    assert arrays['stats_band_sys_half_width'][:, 0, 0] == pytest.approx([0, 0, 0.03, 0.04])
    assert arrays['stats_band_half_width'][:, 0, 0] == pytest.approx([0.02, 0.02, 0.05, 0.06],
                                                                     rel=1e-14)
    assert arrays['stats_band_rel_half_width'][:, 0, 0] == pytest.approx([0.02, 0.02, 0.05,
                                                                         0.06], rel=1e-14)
    assert rec['combination'] == 'linear' and rec['k_stat'] == 2.0
    assert rec['pooled_bias_above_rad_s'] == 100.0
    assert rec['n_omega_with_systematic'] == 2
    assert rec['omega_with_systematic_rad_s'] == [w[2], 1000.0]
    assert rec['mesh'] == 'A'
    assert 'replica mean' in rec['point_estimate']
    assert set(rec['arrays']) == {'stats_band_stat_half_width', 'stats_band_sys_half_width',
                                  'stats_band_half_width', 'stats_band_rel_half_width',
                                  'stats_band_sys_applied'}
    assert 'no V6 gate' in rec['used_by']
    pb = rec['per_band_max_over_observables']
    assert pb['rel_sys_half_width']['1e1..1e2'] == 0.0           # 100 itself: no sys term
    assert pb['rel_sys_half_width']['1e2..1e3'] == pytest.approx(0.04)
    assert pb['rel_half_width']['1e2..1e3'] == pytest.approx(0.06)
    assert pb['rel_stat_half_width']['1e2..1e3'] == pytest.approx(0.02)
    po = rec['per_observable_per_band_max']
    assert po['sys_over_stat']['b/m']['1e2..1e3'] == pytest.approx(2.0)


def test_band_per_point_other_k_stat_and_zero_mean():
    """k_stat 3; a threshold of 0 applies the term at every positive omega;
    each (omega, detector, mode) point gets its own terms; a zero mean has
    no relative half-width (NaN, the absolute one is kept)."""
    w = np.array([0.5, 2.0])
    rng = np.random.default_rng(1)
    mean = rng.normal(size=(2, 2, 3)) + 1j * rng.normal(size=(2, 2, 3))
    mean[1, 1, 2] = 0.0
    se = rng.uniform(0.01, 0.1, (2, 2, 3))
    pooled = mean + rng.normal(size=(2, 2, 3)) * 0.05
    arrays, rec = _band_eval(w, ('b', 'p'), ('x', 'y', 'z'))._band(
        {'K_mean': mean, 'K_se': se, 'K_pooled': pooled},
        {'k_stat': 3.0, 'pooled_bias_above_rad_s': 0.0})
    want = 3.0 * se + np.abs(pooled - mean)
    assert np.allclose(arrays['stats_band_half_width'], want, rtol=1e-15, atol=0)
    rel = arrays['stats_band_rel_half_width']
    assert np.isnan(rel[1, 1, 2]) and arrays['stats_band_half_width'][1, 1, 2] == want[1, 1, 2]
    m = np.abs(mean) > 0
    assert np.allclose(rel[m], (want / np.where(m, np.abs(mean), 1))[m], rtol=1e-14)
    assert rec['n_omega_with_systematic'] == 2
    _, rec2 = _band_eval(w, ('b', 'p'), ('x', 'y', 'z'))._band(
        {'K_mean': mean, 'K_se': se, 'K_pooled': pooled},
        {'k_stat': 2.0, 'pooled_bias_above_rad_s': 1e9})
    assert rec2['n_omega_with_systematic'] == 0 and rec2['omega_with_systematic_rad_s'] is None


# ================================================================ loader

def write_case(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _set(d, path, value):
    cur = d
    for key in path[:-1]:
        cur = cur[key]
    if value is _DEL:
        del cur[path[-1]]
    else:
        cur[path[-1]] = value


_DEL = object()


def p5_dict(tmp):
    """A loadable exports case with every P5 block (the loader opens no
    export: dummy paths and pins)."""
    tmp = Path(tmp)
    return {'name': 'p5_loader',
            'source': {'kind': 'exports', 'mesh': 'A',
                       'replicas': [{'id': f'r{i}', 'path': str(tmp / f'r{i}'),
                                     'sha256': str(i) * 64} for i in (1, 2, 3)],
                       'fixed_source': {'id': 'fs', 'path': str(tmp / 'fs'), 'sha256': 'f' * 64},
                       'gate_records': [{'id': 'g2', 'path': str(tmp / 'g2.json'),
                                         'sha256': 'a' * 64},
                                        {'id': 'g3', 'path': str(tmp / 'g3.json'),
                                         'sha256': 'b' * 64}]},
            'frequency': {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+4, 'n_points': 13,
                          'spacing': 'log'},
            'operator': {'grouping': 'pooled', 'kernel_policy': 'binned_moment>two_moment',
                         'shape_source': 'pooled'},
            'variants': [{'id': 'tm', 'kernel_policy': 'two_moment'},
                         {'id': 'expo', 'kernel_policy': 'exponential', 'shape_source': 'own'}],
            'regions': [{'id': 'lo', 'bin_range': [0, 6]}, {'id': 'hi', 'bin_range': [6, 12]},
                        {'id': 'mid', 'bins': [5, 6]}],
            'modes': [{'id': 'nu', 'kind': 'production_scaling'},
                      {'id': 'nu_lo', 'kind': 'production_scaling', 'region': 'lo'},
                      {'id': 'nu_hi', 'kind': 'production_scaling', 'region': 'hi'},
                      {'id': 'nu_mid', 'kind': 'production_scaling', 'region': 'mid'},
                      {'id': 'nu_prompt', 'kind': 'production_scaling', 'types': 'prompt'},
                      {'id': 'nu_prompt_lo', 'kind': 'production_scaling', 'types': 'prompt',
                       'region': 'lo'},
                      {'id': 'src', 'kind': 'source'},
                      {'id': 'src_lo', 'kind': 'source', 'region': 'lo'},
                      {'id': 'ab', 'kind': 'absorption'}],
            'detectors': [{'id': 'births', 'kind': 'births'},
                          {'id': 'production', 'kind': 'production'},
                          {'id': 'b_lo', 'kind': 'births', 'region': 'lo'},
                          {'id': 'b_own', 'kind': 'births', 'normalize': 'own'},
                          {'id': 'b_el', 'kind': 'births', 'electronics': {'gain': 2.0}},
                          {'id': 'a', 'kind': 'absorption'}],
            'verification': {'max_backward_error': 1.0e-12, 'identity': {
                'gate_record': 'g3',
                'lambda_conventions': {'rtol': 1.0e-6, 'eigen_variant': 'tm'},
                'pk': {'modes': ['nu', 'src'], 'detectors': ['births', 'production']},
                'kernel_check': {'bands': [{'omega_max': 1.0e+1, 'rtol': 1.0e-4},
                                           {'omega_max': 1.0e+2, 'rtol': 2.0e-3}]},
                'additivity': {'partitions': [{'total': 'nu', 'parts': ['nu_lo', 'nu_hi']}]}}},
            'reporting': {
                'statistics': {'band': {'k_stat': 2.0, 'pooled_bias_above_rad_s': 1.0e+2}},
                'pk': {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
                       'regional_modes': ['nu_lo', 'nu_hi'], 'floor': {'eps_rel': 2.0e-3}},
                'systematics': [{'id': 'form', 'variants': ['expo']},
                                {'id': 'shape', 'variants': ['tm'], 'reference': 'primary'}],
                'cross_mesh': {'id': 'R1', 'mesh': 'R1', 'modes': ['nu', 'src'],
                               'detectors': ['births', 'production']},
                'claim_rule': {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2},
                'spatial': {'modes': ['nu']},
                'static_products': True,
                'register': {'path': 'registers/r.yaml', 'sha256': 'C' * 64,
                             'require_registered': True}},
            'outputs': {'format': 'npz', 'dir': 'unused'}}


def _load_p5(tmp_path, d, name='case.yaml'):
    return config.load_tfm_case(write_case(tmp_path / name, d))


def test_p5_blocks_resolve_with_the_card_defaults(tmp_path):
    """The V6 defaults are the card's preregistered values (P5 V6 list):
    parameters 1e-10, k 1e-12 relative, k/sum M - 1 1e-12 absolute, the
    residue at h = 1e-8 rad/s with 1e-12 (delay) and 1e-10 (flight), TFM vs
    PK 2e-3 for omega <= 10 rad/s, additivity 1e-13, no-kernel share 1e-3;
    reporting defaults: statistics pooled_estimate and loo on, PK with IFP and
    no floor, cross-mesh operator the defaults with the policy resolved for
    its mesh (no binding there: two_moment), no static products unless asked,
    the register resolved relative to the case file with its pin lowercased."""
    d = p5_dict(tmp_path)
    del d['reporting']['static_products']
    del d['reporting']['register']['require_registered']
    case = _load_p5(tmp_path, d)
    ident = case['verification']['identity']
    assert ident['parameters_rtol'] == 1e-10 and ident['k_rtol'] == 1e-12
    assert ident['k_over_sum_M_atol'] == 1e-12 and ident['no_kernel_share_max'] == 1e-3
    assert ident['residue'] == {'h': 1e-8, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10}
    assert ident['pk']['omega_max'] == 10.0 and ident['pk']['rtol'] == 2e-3
    assert ident['additivity']['rtol'] == 1e-13
    assert ident['lambda_conventions'] == {'rtol': 1e-6, 'eigen_variant': 'tm'}
    rep = case['reporting']
    assert rep['statistics'] == {'pooled_estimate': True, 'loo': True,
                                 'band': {'k_stat': 2.0, 'pooled_bias_above_rad_s': 100.0}}
    assert rep['pk']['ifp'] is True and rep['pk']['floor'] == {'eps_rel': 2e-3}
    cm = rep['cross_mesh']
    assert cm['operator'] == {'grouping': 'pooled', 'normalization': 'critical',
                              'kernel_policy': 'two_moment', 'delayed_kernel': 'element',
                              'shape_source': 'own', 'absorption_kernel': 'two_moment'}
    assert cm['floor'] == {}
    assert rep['static_products'] is False
    reg = rep['register']
    assert reg['resolved_path'] == str((tmp_path / 'registers' / 'r.yaml').resolve())
    assert reg['sha256'] == 'c' * 64 and reg['require_registered'] is False
    # the resolved config keeps the register path as given (not the absolute one)
    assert case['resolved_config']['reporting']['register'] == {
        'path': 'registers/r.yaml', 'sha256': 'c' * 64, 'require_registered': False}
    assert case['resolved_config']['verification']['identity'] == ident
    # explicit values are kept; the band needs no loo
    d2 = p5_dict(tmp_path)
    d2['verification']['identity'].update(parameters_rtol=3.0e-10, residue={'h': 1.0e-7},
                                          pk={'modes': ['nu'], 'detectors': ['births'],
                                              'omega_max': 5.0, 'rtol': 1.0e-3})
    d2['reporting']['statistics'] = {'loo': False, 'band': {'k_stat': 3.0,
                                                           'pooled_bias_above_rad_s': 0.0}}
    c2 = _load_p5(tmp_path, d2, 'c2.yaml')
    i2 = c2['verification']['identity']
    assert i2['parameters_rtol'] == 3e-10
    assert i2['residue'] == {'h': 1e-7, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10}
    assert i2['pk'] == {'modes': ['nu'], 'detectors': ['births'], 'omega_max': 5.0,
                        'rtol': 1e-3}
    assert c2['reporting']['statistics'] == {'pooled_estimate': True, 'loo': False,
                                             'band': {'k_stat': 3.0,
                                                      'pooled_bias_above_rad_s': 0.0}}


def test_fixed_source_mesh_defaults_to_the_source_mesh_and_sets_the_default_policy(tmp_path):
    """fixed_source.mesh defaults to source.mesh: the resolved pin and the
    resolved config (resolved_config.json, the case sha256) carry it
    (REV-dccc277-05); the default kernel policy is binned_moment>two_moment
    only when the binding is on the source mesh, else two_moment; the
    cross-mesh default is binned on the binding's mesh."""
    d = p5_dict(tmp_path)
    del d['operator']['kernel_policy']
    del d['variants']
    del d['verification']['identity']['lambda_conventions']
    d['reporting']['systematics'] = []
    case = _load_p5(tmp_path, d)
    assert case['source']['fixed_source']['mesh'] == 'A'
    assert case['source']['fixed_source']['sha256'] == 'f' * 64
    assert case['resolved_config']['source']['fixed_source']['mesh'] == 'A'
    assert case['operator']['kernel_policy'] == 'binned_moment>two_moment'
    d['source']['fixed_source']['mesh'] = 'R1'
    del d['verification']['identity']['kernel_check']
    c2 = _load_p5(tmp_path, d, 'r1.yaml')
    assert c2['source']['fixed_source']['mesh'] == 'R1'
    assert c2['resolved_config']['source']['fixed_source']['mesh'] == 'R1'
    assert c2['operator']['kernel_policy'] == 'two_moment'
    assert c2['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    # an R1 primary with the binding on mesh A: the TRIGA R1 case layout
    d3 = p5_dict(tmp_path)
    d3['source']['mesh'] = 'R1'
    d3['source']['fixed_source']['mesh'] = 'A'
    del d3['operator']['kernel_policy']
    del d3['verification']['identity']['kernel_check']
    d3['reporting']['cross_mesh']['mesh'] = 'A'
    c3 = _load_p5(tmp_path, d3, 'r1p.yaml')
    assert c3['operator']['kernel_policy'] == 'two_moment'
    assert c3['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'


def _without(*paths):
    def fn(d):
        for p in paths:
            _set(d, p, _DEL)
    return fn


def _edit(*edits):
    def fn(d):
        for path, value in edits:
            _set(d, path, value)
    return fn


def _no_fixed_source(d):
    del d['source']['fixed_source']


def _manufactured(with_block):
    def fn(d):
        v5 = config.load_yaml(ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml')
        v5['source']['material'] = str(ROOT / 'configs' / 'materials' / 'msr_1g_baseline.yaml')
        v5['source']['geometry'] = str(ROOT / 'configs' / 'geometries' /
                                       'slab_1d_uniform.yaml')
        if with_block == 'identity':
            v5['verification']['identity'] = {'gate_record': 'g'}
        else:
            v5['reporting'] = {'static_products': True}
        d.clear()
        d.update(v5)
    return fn


def _with_variant(variant, eigen_variant):
    """Append an operator variant and name it as the Lambda-conventions
    eigen_variant."""
    def fn(d):
        d['variants'].append(variant)
        d['verification']['identity']['lambda_conventions']['eigen_variant'] = eigen_variant
    return fn


IDENT = ('verification', 'identity')
REP = ('reporting',)
P5_REFUSALS = [
    ('gate_record_unknown', _edit((IDENT + ('gate_record',), 'g9')),
     "identity.gate_record: unknown gate record id 'g9'"),
    ('eigen_variant_unknown', _edit((IDENT + ('lambda_conventions', 'eigen_variant'), 'nope')),
     "eigen_variant: unknown operator label 'nope'"),
    # REV-dccc277-04: the eigen_variant must be an eigenvalue-moment operator (forms
    # two_moment / gamma / exponential only, delayed production on the element kernel)
    ('eigen_variant_binned_primary', _edit((IDENT + ('lambda_conventions', 'eigen_variant'),
                                            'primary')),
     "eigen_variant: 'primary' is not an eigenvalue-moment operator"),
    ('eigen_variant_binned_variant', _with_variant({'id': 'bsh',
                                                    'kernel_policy': 'binned_shift>two_moment'},
                                                   'bsh'),
     "eigen_variant: 'bsh' is not an eigenvalue-moment operator"),
    ('eigen_variant_raw_binned', _with_variant({'id': 'bin', 'kernel_policy':
                                                'binned>exponential'}, 'bin'),
     "eigen_variant: 'bin' is not an eigenvalue-moment operator"),
    ('eigen_variant_instantaneous_delayed', _with_variant(
        {'id': 'inst', 'kernel_policy': 'two_moment', 'delayed_kernel': 'instantaneous'},
        'inst'), "eigen_variant: 'inst' is not an eigenvalue-moment operator"),
    ('pk_mode_unknown', _edit((IDENT + ('pk', 'modes'), ['nu', 'nope'])),
     "identity.pk: unknown mode id 'nope'"),
    ('pk_mode_regional', _edit((IDENT + ('pk', 'modes'), ['nu_lo'])), 'must be the uniform nu'),
    ('pk_mode_prompt_types', _edit((IDENT + ('pk', 'modes'), ['nu_prompt'])),
     'must be the uniform nu'),
    ('pk_mode_absorption', _edit((IDENT + ('pk', 'modes'), ['ab'])), 'must be the uniform nu'),
    ('pk_mode_regional_source', _edit((IDENT + ('pk', 'modes'), ['src_lo'])),
     'must be the uniform nu'),
    ('pk_detector_unknown', _edit((IDENT + ('pk', 'detectors'), ['nope'])),
     "identity.pk: unknown detector id 'nope'"),
    ('pk_detector_regional', _edit((IDENT + ('pk', 'detectors'), ['b_lo'])),
     'must be a total births or production'),
    ('pk_detector_own', _edit((IDENT + ('pk', 'detectors'), ['b_own'])),
     'must be a total births or production'),
    ('pk_detector_electronics', _edit((IDENT + ('pk', 'detectors'), ['b_el'])),
     'must be a total births or production'),
    ('pk_detector_absorption', _edit((IDENT + ('pk', 'detectors'), ['a'])),
     'must be a total births or production'),
    ('kernel_check_without_binding', _no_fixed_source,
     'kernel_check needs the fixed-source binding on the source mesh'),
    ('kernel_check_binding_elsewhere', _edit((('source', 'fixed_source', 'mesh'), 'R1')),
     'kernel_check needs the fixed-source binding on the source mesh'),
    ('kernel_check_not_binned_moment', _edit((('operator', 'kernel_policy'), 'two_moment')),
     'must start with binned_moment'),
    ('kernel_check_binned_shift_first', _edit((('operator', 'kernel_policy'),
                                               'binned_shift>two_moment')),
     'must start with binned_moment'),
    ('additivity_total_unknown', _edit((IDENT + ('additivity', 'partitions', 0, 'total'), 'x')),
     "total 'x' must be a mode without a region"),
    ('additivity_total_regional', _edit((IDENT + ('additivity', 'partitions', 0, 'total'),
                                         'nu_lo')), 'must be a mode without a region'),
    ('additivity_part_unknown', _edit((IDENT + ('additivity', 'partitions', 0, 'parts'),
                                       ['nu_lo', 'x'])), "part 'x' must be a regional mode"),
    ('additivity_part_not_regional', _edit((IDENT + ('additivity', 'partitions', 0, 'parts'),
                                            ['nu_lo', 'nu'])), "part 'nu' must be a regional"),
    ('additivity_part_other_kind', _edit((IDENT + ('additivity', 'partitions', 0, 'parts'),
                                          ['nu_lo', 'src_lo'])), "part 'src_lo' must be"),
    ('additivity_part_other_types', _edit((IDENT + ('additivity', 'partitions', 0, 'parts'),
                                           ['nu_prompt_lo', 'nu_hi'])), "part 'nu_prompt_lo'"),
    ('additivity_overlap', _edit((IDENT + ('additivity', 'partitions', 0, 'parts'),
                                  ['nu_lo', 'nu_hi', 'nu_mid'])), 'overlap'),
    ('statistics_one_replica', _edit((('source', 'replicas'),
                                      [{'id': 'r1', 'path': 'x', 'sha256': '1' * 64}]),
                                     (('operator', 'shape_source'), 'own'),
                                     (REP + ('cross_mesh',), _DEL), (REP + ('claim_rule',), _DEL)),
     'reporting.statistics needs at least two replicas'),
    ('band_without_pooled_estimate', _edit((REP + ('statistics', 'pooled_estimate'), False)),
     'band needs pooled_estimate'),
    ('rep_pk_mode_regional', _edit((REP + ('pk', 'modes'), ['nu_hi'])),
     'reporting.pk: mode nu_hi must be the uniform nu'),
    ('rep_pk_detector_own', _edit((REP + ('pk', 'detectors'), ['b_own'])),
     'reporting.pk: detector b_own must be a total'),
    ('rep_pk_regional_unknown', _edit((REP + ('pk', 'regional_modes'), ['x'])),
     "regional_modes: 'x' must be a regional nu"),
    ('rep_pk_regional_not_regional', _edit((REP + ('pk', 'regional_modes'), ['nu'])),
     "regional_modes: 'nu' must be a regional nu"),
    ('rep_pk_regional_prompt', _edit((REP + ('pk', 'regional_modes'), ['nu_prompt_lo'])),
     "regional_modes: 'nu_prompt_lo' must be"),
    ('rep_pk_regional_absorption', _edit((('modes', 8, 'region'), 'lo'),
                                         (REP + ('pk', 'regional_modes'), ['ab'])),
     "regional_modes: 'ab' must be"),
    ('systematics_duplicate', _edit((REP + ('systematics', 1, 'id'), 'form')),
     'duplicate reporting.systematics id: form'),
    ('systematics_unknown_variant', _edit((REP + ('systematics', 0, 'variants'), ['nope'])),
     "reporting.systematics form: unknown operator label 'nope'"),
    ('systematics_unknown_reference', _edit((REP + ('systematics', 1, 'reference'), 'nope')),
     "reporting.systematics shape: unknown operator label 'nope'"),
    ('cross_mesh_one_replica', _edit((('source', 'replicas'),
                                      [{'id': 'r1', 'path': 'x', 'sha256': '1' * 64}]),
                                     (('operator', 'shape_source'), 'own'),
                                     (REP + ('statistics',), _DEL)),
     'cross_mesh needs at least two replicas'),
    ('cross_mesh_same_mesh', _edit((REP + ('cross_mesh', 'mesh'), 'A')),
     'cross_mesh.mesh must differ from source.mesh'),
    ('cross_mesh_binned_without_binding', _edit((REP + ('cross_mesh', 'operator'),
                                                 {'kernel_policy': 'binned_moment>two_moment'})),
     'a binned kernel policy needs the fixed-source binding on that mesh'),
    ('cross_mesh_mode_unknown', _edit((REP + ('cross_mesh', 'modes'), ['x'])),
     "cross_mesh: mode 'x' must exist and have no region"),
    ('cross_mesh_mode_regional', _edit((REP + ('cross_mesh', 'modes'), ['nu_lo'])),
     "cross_mesh: mode 'nu_lo' must exist and have no region"),
    ('cross_mesh_detector_unknown', _edit((REP + ('cross_mesh', 'detectors'), ['x'])),
     "cross_mesh: detector 'x' must exist and have no region"),
    ('cross_mesh_detector_regional', _edit((REP + ('cross_mesh', 'detectors'), ['b_lo'])),
     "cross_mesh: detector 'b_lo' must exist"),
    ('claim_rule_without_cross_mesh', _edit((REP + ('cross_mesh',), _DEL)),
     'claim_rule needs reporting.cross_mesh'),
    ('spatial_unknown_mode', _edit((REP + ('spatial', 'modes'), ['x'])),
     "reporting.spatial: unknown mode id 'x'"),
    ('manufactured_identity', _manufactured('identity'),
     'verification.identity and reporting apply to exports sources only'),
    ('manufactured_reporting', _manufactured('reporting'),
     'verification.identity and reporting apply to exports sources only'),
    # schema (additionalProperties false, required keys, ranges)
    ('identity_unknown_key', _edit((IDENT + ('bogus',), 1)), 'Additional properties'),
    ('identity_without_gate_record', _edit((IDENT + ('gate_record',), _DEL)),
     "'gate_record' is a required property"),
    ('residue_unknown_key', _edit((IDENT + ('residue',), {'step': 1.0e-8})),
     'Additional properties'),
    ('residue_h_zero', _edit((IDENT + ('residue',), {'h': 0.0})),
     'less than or equal to the minimum of 0'),
    ('parameters_rtol_negative', _edit((IDENT + ('parameters_rtol',), -1.0e-10)),
     'less than or equal to the minimum of 0'),
    ('lambda_conventions_without_rtol', _edit((IDENT + ('lambda_conventions',),
                                               {'eigen_variant': 'tm'})),
     "'rtol' is a required property"),
    ('kernel_check_empty_bands', _edit((IDENT + ('kernel_check', 'bands'), [])),
     'should be non-empty|too short'),
    ('pk_empty_modes', _edit((IDENT + ('pk', 'modes'), [])), 'should be non-empty|too short'),
    ('pk_duplicate_modes', _edit((IDENT + ('pk', 'modes'), ['nu', 'nu'])), 'non-unique'),
    ('reporting_unknown_key', _edit((REP + ('bogus',), 1)), 'Additional properties'),
    ('band_without_k_stat', _edit((REP + ('statistics', 'band'),
                                   {'pooled_bias_above_rad_s': 1.0e+2})),
     "'k_stat' is a required property"),
    ('band_k_stat_zero', _edit((REP + ('statistics', 'band', 'k_stat'), 0.0)),
     'less than or equal to the minimum of 0'),
    ('band_threshold_negative', _edit((REP + ('statistics', 'band',
                                              'pooled_bias_above_rad_s'), -1.0)),
     'less than the minimum'),
    ('band_unknown_key', _edit((REP + ('statistics', 'band', 'quadrature'), True)),
     'Additional properties'),
    ('claim_rule_without_phase', _edit((REP + ('claim_rule',), {'gain_max': 2.0e-2})),
     "'phase_max_rad' is a required property"),
    ('floor_negative', _edit((REP + ('pk', 'floor'), {'eps_rel': -1.0})),
     'less than the minimum'),
    ('register_without_sha', _edit((REP + ('register',), {'path': 'r.yaml'})),
     "'sha256' is a required property"),
    ('register_bad_sha', _edit((REP + ('register', 'sha256'), 'xyz')), 'does not match'),
    # (the source block is a oneOf of the manufactured and exports sources)
    ('fixed_source_mesh_empty', _edit((('source', 'fixed_source', 'mesh'), '')),
     'is not valid under any of the given schemas'),
    ('fixed_source_unknown_key', _edit((('source', 'fixed_source', 'meshes'), 'A')),
     'is not valid under any of the given schemas'),
    ('cross_mesh_without_mesh', _edit((REP + ('cross_mesh', 'mesh'), _DEL)),
     "'mesh' is a required property"),
]


@pytest.mark.parametrize('cid, edit, match', P5_REFUSALS, ids=[r[0] for r in P5_REFUSALS])
def test_p5_block_refusals_are_config_errors(tmp_path, cid, edit, match):
    """Each identity/reporting rule the loader adds (and the schema's) is a
    ConfigError with its message; the unedited base loads."""
    d = p5_dict(tmp_path)
    _load_p5(tmp_path, d, 'base.yaml')
    edit(d)
    with pytest.raises(config.ConfigError, match=match):
        _load_p5(tmp_path, d, f'{cid}.yaml')


@pytest.mark.parametrize('variant, ev', [
    (None, 'tm'),                                                 # two_moment, pooled shapes
    (None, 'expo'),                                               # exponential, own shapes
    ({'id': 'gm', 'kernel_policy': 'gamma>exponential'}, 'gm'),
    ({'id': 'tme', 'kernel_policy': 'two_moment>gamma>exponential', 'grouping': 'family'},
     'tme'),
    ('two_moment_primary', 'primary')])
def test_eigen_variant_accepts_every_eigenvalue_moment_operator(tmp_path, variant, ev):
    """REV-dccc277-04, accepted side: any operator whose every form is an
    eigenvalue-moment form (two_moment, gamma, exponential; any grouping or
    shape source) with delayed production on the element kernel, the
    primary included when it is one (no kernel check then: that needs a
    binned_moment primary)."""
    d = p5_dict(tmp_path)
    if variant == 'two_moment_primary':
        d['operator']['kernel_policy'] = 'two_moment'
        del d['verification']['identity']['kernel_check']
    elif variant is not None:
        d['variants'].append(variant)
    d['verification']['identity']['lambda_conventions']['eigen_variant'] = ev
    c = _load_p5(tmp_path, d)
    assert c['verification']['identity']['lambda_conventions'] == {'rtol': 1e-6,
                                                                   'eigen_variant': ev}


@pytest.mark.parametrize('cid', ['gate_record_unknown', 'band_without_pooled_estimate',
                                 'claim_rule_without_cross_mesh', 'manufactured_reporting',
                                 'kernel_check_binding_elsewhere'])
def test_p5_block_refusals_exit_2_and_write_nothing(tmp_path, cid, capsys):
    d = p5_dict(tmp_path)
    edit = {r[0]: r[1] for r in P5_REFUSALS}[cid]
    edit(d)
    out = tmp_path / 'out'
    assert run_tfm.main([str(write_case(tmp_path / 'c.yaml', d)), '--output-dir', str(out)]) == 2
    assert 'tfm case failed' in capsys.readouterr().err
    assert not out.exists()


def _hashes(tmp_path, d, name):
    c = _load_p5(tmp_path, d, name)
    return c['physics_sha256'], c['sha256']


def test_physics_sha256_excludes_reporting_and_identity_and_hashes_the_binding_mesh(tmp_path):
    """physics_sha256: the reporting block and verification (identity
    included) are excluded (adding, removing or changing them keeps it; the
    case sha256 changes); the fixed-source pin is hashed as {sha256, mesh}:
    an explicit mesh equal to the default hashes as the default, another
    mesh (same pin, same explicit kernel policy) and another pin change it,
    the pin's letter case does not."""
    base = p5_dict(tmp_path)
    ph0, sh0 = _hashes(tmp_path, base, 'base.yaml')
    seen = {sh0}
    for name, edit in (
            ('no_reporting', _edit((REP, _DEL))),
            ('other_band', _edit((REP + ('statistics', 'band', 'k_stat'), 3.0))),
            ('other_claim', _edit((REP + ('claim_rule', 'gain_max'), 5.0e-2))),
            ('other_cross_op', _edit((REP + ('cross_mesh', 'operator'),
                                      {'kernel_policy': 'exponential'}))),
            ('other_register', _edit((REP + ('register', 'sha256'), 'd' * 64))),
            ('no_identity', _edit((IDENT, _DEL))),
            ('other_identity', _edit((IDENT + ('parameters_rtol',), 1.0e-9))),
            ('other_residue_h', _edit((IDENT + ('residue',), {'h': 1.0e-7})))):
        d = copy.deepcopy(base)
        edit(d)
        ph, sh = _hashes(tmp_path, d, f'{name}.yaml')
        assert ph == ph0, name
        assert sh not in seen, name
        seen.add(sh)
    d = copy.deepcopy(base)
    d['source']['fixed_source']['mesh'] = 'A'                    # = the default
    # an omitted default and the same value written out: the same physics AND
    # case hashes (the resolved config records the binding's mesh; REV-dccc277-05)
    assert _hashes(tmp_path, d, 'explicit.yaml') == (ph0, sh0)
    # likewise the systematics reference (default primary), resolved in the config
    e2 = copy.deepcopy(base)
    e2['reporting']['systematics'][0]['reference'] = 'primary'
    assert _hashes(tmp_path, e2, 'explicit_ref.yaml') == (ph0, sh0)
    rs = _load_p5(tmp_path, base, 'base_again.yaml')
    assert [s['reference'] for s in rs['reporting']['systematics']] == ['primary', 'primary']
    assert [s['reference'] for s in rs['resolved_config']['reporting']['systematics']] == [
        'primary', 'primary']
    e3 = copy.deepcopy(base)                                     # another reference
    e3['reporting']['systematics'][0]['reference'] = 'tm'
    assert _hashes(tmp_path, e3, 'ref_tm.yaml')[0] == ph0
    assert _hashes(tmp_path, e3, 'ref_tm.yaml')[1] != sh0
    d['source']['fixed_source']['sha256'] = 'F' * 64              # letter case only
    assert _hashes(tmp_path, d, 'upper.yaml')[0] == ph0
    d['source']['fixed_source']['sha256'] = 'e' * 64              # another pin
    assert _hashes(tmp_path, d, 'pin.yaml')[0] != ph0
    # the binding's mesh: same pin, explicit policies, no mesh-A-only blocks
    e = copy.deepcopy(base)
    del e[REP[0]]
    del e['verification']['identity']['kernel_check']
    e['operator']['kernel_policy'] = 'two_moment'
    pa = _hashes(tmp_path, e, 'mesh_a.yaml')[0]
    e['source']['fixed_source']['mesh'] = 'R1'
    pr = _hashes(tmp_path, e, 'mesh_r1.yaml')[0]
    assert pa != pr
    # an exports case without a fixed source hashes it as None (and loads)
    del e['source']['fixed_source']
    del e['verification']['identity']
    assert _hashes(tmp_path, e, 'none.yaml')[0] not in (pa, pr)


# ================================================ run_tfm on synthetic exports

P1 = None                      # the P1 export builders (loaded with the fixture)
TOOL = None                    # tools/tfm_b_p3.py: the TFM-B record of reference
TIME_SCALES = (1.0, 1.1, 1.2, 1.3)


def _helpers():
    global P1, TOOL
    if P1 is None:
        p2a = _load('_tfm_c_p2a_helpers_for_p5', ROOT / 'tests' / 'test_tfm_c_p2a.py')
        P1 = p2a.P1
        P1._physical_m2 = p2a._physical_m2
        TOOL = _load('_tfm_b_p3_tool_for_p5', ROOT / 'tools' / 'tfm_b_p3.py')
    return P1, TOOL


def _time_scaled(f):
    """M1 x f and M2 x f^2 of every eigenvalue moment (meshes A and R1);
    M0, the born-type production and every c2 unchanged."""
    def fn(arr):
        for key in ('nu_fission_mom_mean', 'prompt_nu_fission_mom_mean',
                    'delayed_nu_fission_mom_mean', 'r1_nu_fission_mom_mean',
                    'r1_prompt_nu_fission_mom_mean', 'r1_delayed_nu_fission_rowmom_mean'):
            m = arr[key].copy()
            m[1] = m[1] * f
            m[2] = m[2] * f * f
            arr[key] = m
            s = arr[key.replace('_mean', '_std')].copy()
            s[1], s[2] = s[1] * f, s[2] * f * f
            arr[key.replace('_mean', '_std')] = s
    return fn


def tool_analysis(reps, edit=None):
    """The gates_v2 analysis.json of the replicas, every resolved parameter
    from tools/tfm_b_p3.resolved_mesh on the raw export arrays (meshes A and
    R1, every grouping); edit(replica_index, record) perturbs a record."""
    p1, tool = _helpers()
    out = []
    for i, r in enumerate(reps):
        a = p1.load_npz(r.npz)
        k = float(a['k_combined_mean'])
        bi = float(a['ifp_beta_num_mean']) / float(a['ifp_denom_mean'])
        li = float(a['ifp_time_num_mean']) / (float(a['ifp_denom_mean']) * k)
        fam = np.asarray(a['ifp_beta_num_by_family_mean'], dtype=float)
        rec = {'seed': i + 1, 'export_manifest_sha256': r.manifest_sha,
               'decay_constants_per_s': np.asarray(a['decay_constant_per_s']).tolist(),
               'k_combined': k, 'beta_IFP': bi, 'lambda_IFP_s': li,
               'beta_IFP_by_family': (bi * fam / fam.sum()).tolist(),
               'resolved': {key: tool.resolved_mesh(a, key, bi, li, (bi * fam / fam.sum()))
                            for key in ('A', 'R1')}}
        rec = json.loads(json.dumps(rec, default=float))
        if edit is not None:
            edit(i, rec)
        out.append(rec)
    return {'gate_mesh': 'R1', 'replicas': out}


def gate_record_with(tmp, name, reps, analysis):
    """A synthetic TFM-B P3 gates_v2 record (P1 helper) whose analysis.json is
    ``analysis``, re-pinned; returns (manifest path, sha256)."""
    p1, _ = _helpers()
    path, _ = p1.write_gate_record(tmp, 'TFM-B P3', name=name, exports=reps,
                                   builds=(p1.BUILD_2,))
    sha_a = p1.write_json(path.parent / 'analysis' / 'analysis.json', analysis)
    man = p1.read_json(path)
    man['results']['analysis.json'] = sha_a
    return path, p1.write_json(path, man)


@pytest.fixture(scope='module')
def p5x(tmp_path_factory):
    """Four TFM-B P3 replicas (build 2, physical M2; time moments x 1.0,
    1.1, 1.2, 1.3; replica 4 with a heavier mesh-A bin 10, births profile
    0.35 instead of 0.25, so its production, k and no-kernel share differ),
    their gates_v2 record with the tool's analysis, a P2 fixed-source kernel
    (element (10, 10) without a tally) with its record."""
    p1, _ = _helpers()
    tmp = tmp_path_factory.mktemp('p5x')
    heavy = dict(p1.MESHES, A=dict(p1.MESHES['A'], u={**p1.MESHES['A']['u'], 10: 0.35}))
    reps = [p1.make(tmp, 'p3', seed=s, build=p1.BUILD_2, meshes=heavy if s == 4 else None)
            for s in range(1, 5)]
    for r, f in zip(reps, TIME_SCALES):
        r.rewrite(p1._physical_m2())
        if f != 1.0:
            r.rewrite(_time_scaled(f))
    g3 = gate_record_with(tmp, 'g3', reps, tool_analysis(reps))
    fs = p1.make_fs(tmp, name='fs', build=p1.BUILD_1, drop=[(10, 10)])
    g2 = p1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(p1.BUILD_1,))
    return {'tmp': tmp, 'reps': reps, 'fs': fs, 'g2': g2, 'g3': g3, 'sha': p1.sha256,
            'raw': [p1.load_npz(r.npz) for r in reps], 'fs_raw': p1.load_npz(fs.npz),
            'analysis': tool_analysis(reps), 'runs': {}}


# thresholds of the synthetic case: the card's values where the synthetic
# exports meet them; elsewhere declared for these data (index-coded moments
# put the prompt moments 1e-3 off the P3 rows; a 5-bin fixed-source histogram)
SYN_IDENTITY = {'lambda_conventions': {'rtol': 1.0e-2, 'eigen_variant': 'tm'},
                'pk': {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
                       'omega_max': 1.0e+1, 'rtol': 5.0e-2},
                'kernel_check': {'bands': [{'omega_max': 1.0e+1, 'rtol': 5.0e-2},
                                           {'omega_max': 1.0e+2, 'rtol': 2.0e-1}]},
                'additivity': {'partitions': [{'total': 'nu', 'parts': ['nu_lo', 'nu_hi']}]}}


def p5x_case(ex, tmp, *, name='p5x', mesh='A', register=None, edits=None, gate=None,
             identity=True, fs_mesh=None):
    sha = ex['sha']
    g3p, g3s = gate or ex['g3']
    case = {
        'name': name,
        'source': {'kind': 'exports', 'mesh': mesh,
                   'replicas': [{'id': f'r{i + 1}', 'path': str(r.root), 'sha256': sha(r.npz)}
                                for i, r in enumerate(ex['reps'])],
                   'fixed_source': {'id': 'fs', 'path': str(ex['fs'].root),
                                    'sha256': sha(ex['fs'].npz)},
                   'gate_records': [{'id': 'g2', 'path': str(ex['g2'][0]),
                                     'sha256': ex['g2'][1]},
                                    {'id': 'g3', 'path': str(g3p), 'sha256': g3s}]},
        'frequency': {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+4, 'n_points': 13,
                      'spacing': 'log'},
        'operator': {'grouping': 'pooled', 'kernel_policy': 'binned_moment>two_moment',
                     'shape_source': 'pooled'},
        'variants': [{'id': 'tm', 'kernel_policy': 'two_moment'},
                     {'id': 'expo', 'kernel_policy': 'exponential', 'shape_source': 'own'},
                     {'id': 'fam', 'grouping': 'family'}],
        'regions': [{'id': 'lo', 'bin_range': [0, 6]}, {'id': 'hi', 'bin_range': [6, 12]}],
        'modes': [{'id': 'nu', 'kind': 'production_scaling'},
                  {'id': 'nu_lo', 'kind': 'production_scaling', 'region': 'lo'},
                  {'id': 'nu_hi', 'kind': 'production_scaling', 'region': 'hi'},
                  {'id': 'src', 'kind': 'source'}],
        'detectors': [{'id': 'births', 'kind': 'births'},
                      {'id': 'production', 'kind': 'production'}],
        'verification': {'max_backward_error': 1.0e-12},
        'reporting': {
            'statistics': {'band': {'k_stat': 2.0, 'pooled_bias_above_rad_s': 1.0e+2}},
            'pk': {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
                   'regional_modes': ['nu_lo', 'nu_hi'], 'floor': {'eps_rel': 2.0e-3}},
            'systematics': [{'id': 'form', 'variants': ['expo']},
                            {'id': 'shape', 'variants': ['tm']}],
            'cross_mesh': {'id': 'R1', 'mesh': 'R1', 'modes': ['nu', 'src'],
                           'detectors': ['births', 'production'],
                           'operator': {'kernel_policy': 'two_moment',
                                        'shape_source': 'pooled'},
                           'floor': {'eps_rel': 2.0e-2}},
            'claim_rule': {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2},
            'spatial': {'modes': ['nu']}, 'static_products': True},
        'outputs': {'format': 'npz', 'dir': 'unused'}}
    if identity:
        case['verification']['identity'] = dict(copy.deepcopy(SYN_IDENTITY), gate_record='g3')
    if fs_mesh is not None:
        case['source']['fixed_source']['mesh'] = fs_mesh
    if register is not None:
        case['reporting']['register'] = register
    for path, value in (edits or {}).items():
        _set(case, path, value)
    return write_case(Path(tmp) / f'{name}.yaml', case)


def _run(case, out):
    rc = run_tfm.main([str(case), '--output-dir', str(out)])
    man = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() \
        else None
    z = dict(np.load(out / 'tfm_kernel.npz')) if (out / 'tfm_kernel.npz').exists() else None
    return rc, man, z


@pytest.fixture(scope='module')
def run_a(p5x, tmp_path_factory):
    """The mesh-A case with every P5 block, no register: exit 0."""
    tmp = tmp_path_factory.mktemp('run_a')
    return _run(p5x_case(p5x, tmp), tmp / 'out')


def pk_v0(mode_kind, det_kind, omega, beta_f, lam, Lambda):
    """The V0 point-kinetics forms, D = s Lambda + sum_f beta_f s/(lambda_f +
    s), N = 1 - sum_f beta_f s/(lambda_f + s): nu on births N(1 + s
    Lambda)/D, on production (1 + s Lambda)/D; source on births (1 + s
    Lambda)/D, on production 1/D."""
    s = 1j * np.asarray(omega, dtype=float)[:, None]
    h = (np.asarray(beta_f)[None, :] * s / (np.asarray(lam)[None, :] + s)).sum(axis=1)
    s = s[:, 0]
    D, N = s * Lambda + h, 1.0 - h
    return {('production_scaling', 'births'): N * (1 + s * Lambda) / D,
            ('production_scaling', 'production'): (1 + s * Lambda) / D,
            ('source', 'births'): (1 + s * Lambda) / D,
            ('source', 'production'): 1 / D}[(mode_kind, det_kind)]


def _labels(man):
    return [r['label'] for r in man['replicas']]


def _key(label):
    return 'K' if label == 'primary' else f'K_variant_{label}'


def _op_params(man, label):
    """Per replica, the operator-convention parameters recorded for an
    operator label."""
    return [row['parameters']['operator'] for row in man['parameters'][label]]


def test_exports_case_identity_gates_against_the_tfm_b_tool(p5x, run_a):
    """Exit 0 with every V6 gate evaluated on every operator (primary and
    variants) and replica. Parameters and k: the package's P3-convention
    values equal tools/tfm_b_p3.resolved_mesh (the TFM-B record of
    reference) to rounding; under the family grouping the dropped status-3
    column (family 5 into bin 6) makes k/sum M - 1 = -6.4e-5, matched
    absolutely. The gates' worst values and definitions are recorded."""
    rc, man, z = run_a
    assert rc == 0 and man['verification_passed'] is True
    gates = man['verification']['gates']
    assert set(gates) == {'backward_error', 'identity_parameters', 'identity_k',
                          'residue_delay', 'residue_flight', 'lambda_conventions',
                          'pk_tfm_own', 'kernel_check', 'additivity', 'no_kernel_share'}
    assert all(g['pass'] is True for g in gates.values())
    labels = ['primary', 'tm', 'expo', 'fam']
    reps = _labels(man)
    assert len(reps) == 4
    for g in ('identity_parameters', 'identity_k'):
        assert set(gates[g]['per_operator']) == set(labels)
        assert all(set(gates[g]['per_operator'][lab]) == set(reps) for lab in labels)
    assert gates['identity_parameters']['max'] <= 1e-13
    assert gates['identity_parameters']['limit'] == 1e-10
    assert gates['identity_k']['max'] <= 1e-13 and gates['identity_k']['limit'] == 1e-12
    assert gates['identity_k']['k_over_sum_M_minus_1_limit'] == 1e-12
    an = p5x['analysis']['replicas']
    ident = man['reporting']['identity']
    grouping = {'primary': 'pooled', 'tm': 'pooled', 'expo': 'pooled', 'fam': 'family'}
    for lab in labels:
        for i, r in enumerate(reps):
            rec = ident[lab][r]['parameters']
            tool = an[i]['resolved']['A'][grouping[lab]]
            assert rec['recorded']['k'] == tool['k']
            assert rec['values']['k'] == pytest.approx(tool['k'], rel=1e-13)
            assert rec['values']['Lambda_TFM_s'] == pytest.approx(tool['lambda_s'], rel=1e-13)
            assert np.allclose(rec['values']['beta_by_family'], tool['beta_by_family'],
                               rtol=1e-13, atol=0)
            assert rec['k_over_sum_M_minus_1'] == pytest.approx(
                tool['k_over_sum_production_minus_1'], abs=1e-14)
    fam = gates['identity_k']['per_operator']['fam'][reps[0]]
    assert -1e-4 < fam['k_over_sum_M_minus_1'] < -1e-5          # status 3 under 'family'
    pooled = gates['identity_k']['per_operator']['primary'][reps[0]]
    assert abs(pooled['k_over_sum_M_minus_1']) <= 1e-14         # none under 'pooled'
    assert 'status-3 included' in gates['identity_parameters']['definition']
    assert man['inputs']['fixed_source']['mesh'] == 'A'
    assert man['applicability'] == 'solid_fuel_workflow_verification'
    assert str(z['applicability']) == 'solid_fuel_workflow_verification'
    assert man['reporting']['applicability'] == 'solid_fuel_workflow_verification'
    assert man['wall_time_s'] > 0 and man['peak_rss_bytes'] > 0


def test_exports_case_residue_gates_against_the_closed_form_delay_truncation(p5x, run_a):
    """Per operator and replica: the delay part's relative difference is
    the closed-form truncation sum_f beta_f^op (lambda_f/(lambda_f^2 + h^2)
    - 1/lambda_f) / sum_f beta_f^op/lambda_f on the recorded beta_f^op and
    the exports' decay constants (h = 1e-8); the flight part is exact to
    rounding; the gates are the worst |values| of the SPLIT parts against
    1e-12 and 1e-10. The assembled complex step (REV-dccc277-03) equals the
    sum of the parts to rounding at this h and is recorded beside them; its
    O2 reading lies beyond 1e-10 on the eigenvalue-moment operators while the
    flight gate passes: no gate uses it."""
    rc, man, _ = run_a
    gates = man['verification']['gates']
    lam = np.asarray(p5x['raw'][0]['decay_constant_per_s'], dtype=float)
    h = 1e-8
    worst_d = worst_f = 0.0
    o2_assembled = []
    for lab in ('primary', 'tm', 'expo', 'fam'):
        for i, r in enumerate(_labels(man)):
            b = np.asarray(_op_params(man, lab)[i]['beta_by_family'])
            want = float(np.sum(b * (lam / (lam ** 2 + h ** 2) - 1 / lam)) / np.sum(b / lam))
            res = man['reporting']['identity'][lab][r]['residue']
            assert res['delay_rel'] == pytest.approx(want, abs=2e-15), (lab, r)
            assert abs(res['flight_rel']) <= 4 * EPS
            assert res['h_rad_s'] == h
            worst_d = max(worst_d, abs(res['delay_rel']))
            worst_f = max(worst_f, abs(res['flight_rel']))
            # the O2 reading (total minus analytic delay) is the delay truncation
            # times the delay/flight ratio
            ratio = res['analytic']['delay_part_s'] / res['analytic']['flight_part_s']
            assert res['o2_flight_from_total_minus_analytic_delay_rel'] == pytest.approx(
                want * ratio, rel=1e-2, abs=1e-13)
            assert abs(res['assembled_minus_sum_of_parts_rel']) <= 1e-14
            assert res['assembled_total_rel'] == pytest.approx(res['total_rel'], abs=1e-14)
            o2a = res['o2_flight_from_assembled_total_minus_analytic_delay_rel']
            assert o2a == pytest.approx(want * ratio, rel=1e-2, abs=1e-13)
            o2_assembled.append(o2a)
            rec = gates['residue_flight']['per_operator'][lab][r]
            for key in ('assembled_total_rel', 'assembled_minus_sum_of_parts_rel',
                        'o2_flight_from_assembled_total_minus_analytic_delay_rel'):
                assert rec[key] == res[key]
    # (the eigenvalue-moment operators, T ~ 5e-5 s: ~ -3e-10; the binned primary's
    # longer flight means make its delay/flight ratio, and the reading, smaller)
    assert min(o2_assembled) < -1e-10 and gates['residue_flight']['pass'] is True
    assert gates['residue_delay']['max'] == worst_d and gates['residue_delay']['limit'] == 1e-12
    assert gates['residue_flight']['max'] == worst_f and gates['residue_flight']['limit'] == 1e-10
    assert 1e-13 < worst_d < 1e-12


def test_exports_case_lambda_conventions_pk_kernel_check_additivity_from_the_npz(p5x, run_a):
    """Lambda conventions on the eigenvalue-moment operators only (tm, expo;
    not the binned primary nor its family variant): |Lambda_c^op/(k
    Lambda_TFM) - 1| with Lambda_TFM and k of the tool; the primary over tm
    per replica. TFM against PK: the V0 forms written here on the recorded
    beta_f^op, Lambda_c^op and decay constants against the npz K for omega
    <= 10. Kernel check and additivity recomputed from the npz arrays.
    No-kernel share: the replica production of element (10, 10) over its
    total."""
    rc, man, z = run_a
    g = man['verification']['gates']
    reps = _labels(man)
    an = p5x['analysis']['replicas']
    lc = g['lambda_conventions']
    assert sorted(lc['eigenvalue_moment_operators']) == ['expo', 'tm']
    worst = 0.0
    for lab in ('tm', 'expo'):
        for i, r in enumerate(reps):
            lam_c = _op_params(man, lab)[i]['Lambda_c_s']
            tool = an[i]['resolved']['A']['pooled']
            worst = max(worst, abs(lam_c / (tool['k'] * tool['lambda_s']) - 1))
    assert lc['max'] == pytest.approx(worst, rel=1e-10)
    pe = lc['primary_over_eigen_variant_minus_1']
    assert pe['eigen_variant'] == 'tm'
    want = [a['Lambda_c_s'] / b['Lambda_c_s'] - 1 for a, b in
            zip(_op_params(man, 'primary'), _op_params(man, 'tm'))]
    assert pe['values'] == pytest.approx(want, rel=1e-12)
    # PK (tfm_own) on the primary, every replica, omega <= 10
    w = z['omega']
    lam = np.asarray(p5x['raw'][0]['decay_constant_per_s'], dtype=float)
    dets, modes = list(z['detector_ids']), list(z['mode_ids'])
    kinds = {'nu': 'production_scaling', 'src': 'source'}
    sel = w <= 10.0
    worst = 0.0
    for i in range(len(reps)):
        p = _op_params(man, 'primary')[i]
        for dn in ('births', 'production'):
            for mn in ('nu', 'src'):
                ref = pk_v0(kinds[mn], dn, w, p['beta_by_family'], lam, p['Lambda_c_s'])
                k = z['K'][i, :, dets.index(dn), modes.index(mn)]
                worst = max(worst, float(np.max(np.abs(k[sel] - ref[sel]) / np.abs(ref[sel]))))
    assert g['pk_tfm_own']['max'] == pytest.approx(worst, rel=1e-8)
    assert g['pk_tfm_own']['omega_max_rad_s'] == 10.0
    # kernel check: pointwise over every detector and mode, per band
    kc = z['kernel_check_K']
    assert kc.shape == z['K'].shape
    for band in g['kernel_check']['bands']:
        s2 = w <= band['omega_max']
        per = [float(np.max(np.abs(z['K'][i][s2] - kc[i][s2]) / np.abs(kc[i][s2])))
               for i in range(len(reps))]
        assert band['max_rel'] == pytest.approx(max(per), rel=1e-10)
        assert band['pass'] is (max(per) <= band['rtol'])
    assert g['kernel_check']['max'] == pytest.approx(
        max(b['max_rel'] / b['rtol'] for b in g['kernel_check']['bands']), rel=1e-12)
    # the kernel check differs from the primary (another kernel on the tallied elements)
    assert np.max(np.abs(kc - z['K'])) > 1e-6 * np.max(np.abs(z['K']))
    # additivity on every operator: nu_lo + nu_hi against nu
    worst = 0.0
    for lab in ('primary', 'tm', 'expo', 'fam'):
        k = z[_key(lab)]
        tot = k[..., modes.index('nu')]
        part = k[..., modes.index('nu_lo')] + k[..., modes.index('nu_hi')]
        worst = max(worst, float(np.max(np.abs(part - tot) / np.abs(tot))))
    assert g['additivity']['max'] == pytest.approx(worst, rel=1e-6, abs=1e-18)
    assert worst <= 1e-13
    # no-kernel share: element (dest 10, born 10) carries no fixed-source tally;
    # the gate is the worst replica (replica 4's bin 10 is heavier)
    want = []
    for i, r in enumerate(reps):
        m0 = np.asarray(p5x['raw'][i]['nu_fission_mom_mean'][0], dtype=float)
        want.append(m0[10, 10] / m0.sum())
        assert g['no_kernel_share']['per_replica'][r] == pytest.approx(want[-1], rel=1e-12)
    assert want[3] > 1.5 * want[0]
    assert g['no_kernel_share']['max'] == pytest.approx(max(want), rel=1e-12)
    assert g['no_kernel_share']['binding_mesh'] == 'A'
    # kernel-check record: the tallied elements and their production share
    fa, fm = p5x['fs_raw']['A_mean'], p5x['fs_raw']['M_mean']
    ok = (fa.sum(axis=2) > 0) & (fm[0] > 0) & (fm[1] > 0)
    rec = man['reporting']['identity']['primary'][reps[0]]['kernel_check']
    m0 = np.asarray(p5x['raw'][0]['nu_fission_mom_mean'][0], dtype=float)
    assert rec['n_fixed_source_elements'] == int(ok.sum())
    assert rec['replica_production_share_on_fixed_source_elements'] == pytest.approx(
        m0[ok].sum() / m0.sum(), rel=1e-12)
    assert not ok[10, 10]


def _band_max(values, omega, lo, hi):
    m = (omega >= lo) & (omega <= hi)
    v = values[m]
    v = v[np.isfinite(v)]
    return float(v.max()) if v.size else None


def test_exports_case_uncertainty_band_from_the_npz_replicas(run_a):
    """The replica mean and its complex se recomputed from the npz replica
    kernels; the band's half-width 2 se + |pooled - mean| strictly above 100
    rad/s and 2 se at and below (the 13-point grid holds 100 exactly), the
    sys term zero there; the relative half-width; the manifest summary and
    its per-band maxima (closed band edges)."""
    rc, man, z = run_a
    K = z['K']
    R = K.shape[0]
    mean = K.mean(axis=0)
    se = np.sqrt((np.abs(K - mean) ** 2).sum(axis=0) / (R - 1)) / np.sqrt(R)
    assert np.allclose(z['stats_K_mean'], mean, rtol=1e-15, atol=0)
    assert np.allclose(z['stats_K_se'], se, rtol=1e-12, atol=0)
    w = z['omega']
    assert 100.0 in w
    on = w > 100.0
    assert list(z['stats_band_sys_applied']) == list(on)
    sys_ = np.where(on[:, None, None], np.abs(z['stats_K_pooled'] - mean), 0.0)
    assert np.allclose(z['stats_band_stat_half_width'], 2 * se, rtol=1e-12, atol=0)
    assert np.allclose(z['stats_band_sys_half_width'], sys_, rtol=1e-12, atol=0)
    half = 2 * se + sys_
    assert np.allclose(z['stats_band_half_width'], half, rtol=1e-12, atol=0)
    assert np.allclose(z['stats_band_rel_half_width'], half / np.abs(mean), rtol=1e-12)
    assert np.all(z['stats_band_sys_half_width'][~on] == 0.0)
    assert np.any(z['stats_band_sys_half_width'][on] > 0)
    # the systematic term matters where the replicas differ (time moments x 1.0-1.3)
    assert np.max(sys_[on] / (2 * se[on])) > 1e-3
    b = man['reporting']['statistics']['band']
    assert b['k_stat'] == 2.0 and b['pooled_bias_above_rad_s'] == 100.0
    assert b['combination'] == 'linear'
    assert b['n_omega_with_systematic'] == int(on.sum()) == 4
    assert b['omega_with_systematic_rad_s'] == [float(w[on].min()), float(w[on].max())]
    bands = (('1e-2..1e-1', 1e-2, 1e-1), ('1e-1..1e0', 0.1, 1.0), ('1e0..1e1', 1.0, 10.0),
             ('1e1..1e2', 10.0, 100.0), ('1e2..1e3', 100.0, 1e3), ('1e3..1e4', 1e3, 1e4))
    pb = b['per_band_max_over_observables']
    for lab, lo, hi in bands:
        assert pb['rel_half_width'][lab] == pytest.approx(
            _band_max(half / np.abs(mean), w, lo, hi), rel=1e-12)
        assert pb['rel_sys_half_width'][lab] == pytest.approx(
            _band_max(sys_ / np.abs(mean), w, lo, hi), rel=1e-12, abs=0)
    assert pb['rel_sys_half_width']['1e1..1e2'] == 0.0           # 100 rad/s itself: no term
    assert pb['rel_sys_half_width']['1e2..1e3'] > 0
    # the point estimate stays the replica mean; the claim band uses the means
    st = man['reporting']['statistics']
    assert 'replica mean' in st['point_estimate'] and 'replica mean' in b['point_estimate']
    assert st['R'] == 4 and st['per_element_std_propagated'] is False


def test_exports_case_claim_band_spatial_and_static_products(p5x, run_a):
    """The OD-3 claim band recomputed from the npz replica means (the cross
    mesh R1 against the primary A, gain | |K_R1/K_A| - 1 |, phase of the
    ratio, both < 0.02 for every observable), per replica too; the spatial
    births per bin sum to the total births detector; static k per replica is
    the tool's k."""
    rc, man, z = run_a
    w = z['omega']
    dets, modes = list(z['detector_ids']), list(z['mode_ids'])
    kx = z['cross_mesh_K']
    ka = z['K'][:, :, [dets.index('births'), dets.index('production')]][
        :, :, :, [modes.index('nu'), modes.index('src')]]
    assert kx.shape == ka.shape
    q = kx.mean(axis=0) / ka.mean(axis=0)
    gain, phase = np.abs(np.abs(q) - 1), np.abs(np.angle(q))
    claimed = ((gain < 0.02) & (phase < 0.02)).reshape(w.size, -1).all(axis=1)
    assert np.array_equal(z['claim_claimed'], claimed)
    assert np.allclose(z['claim_gain_spread'], gain, rtol=1e-12, atol=1e-15)
    cb = man['reporting']['cross_mesh']['claim_band']
    assert cb['claimed_omega_rad_s'] == w[claimed].tolist()
    assert cb['n_claimed'] == int(claimed.sum())
    for i, r in enumerate(_labels(man)):
        qi = kx[i] / ka[i]
        ci = ((np.abs(np.abs(qi) - 1) < 0.02) & (np.abs(np.angle(qi)) < 0.02)).reshape(
            w.size, -1).all(axis=1)
        runs = [[float(w[j]), float(w[j])] for j in np.flatnonzero(ci)]
        assert cb['per_replica_intervals_rad_s'][r] == _merge_runs(runs, w)
    # spatial births per bin: their sum is the total births detector
    sp = z['spatial_K']                                        # (R, omega, bin, mode)
    assert sp.shape[2] == 12
    tot = z['K'][:, :, dets.index('births'), modes.index('nu')]
    assert np.allclose(sp[..., 0].sum(axis=2), tot, rtol=1e-12, atol=0)
    # static products: k per replica, unit steady births, fission source sums to 1
    an = p5x['analysis']['replicas']
    assert z['static_births_per_bin'].sum(axis=1) == pytest.approx(np.ones(4), rel=1e-13)
    assert z['static_fission_source'].sum(axis=1) == pytest.approx(np.ones(4), rel=1e-13)
    ks = man['reporting']['static_products']['k']['values']
    assert ks == pytest.approx([a['resolved']['A']['pooled']['k'] for a in an], rel=1e-13)


def _merge_runs(points, w):
    """Contiguous runs of grid points ([[lo, hi], ...]) from single-point runs."""
    idx = [int(np.flatnonzero(w == p[0])[0]) for p in points]
    out = []
    for j in idx:
        if out and out[-1][1] == j - 1:
            out[-1][1] = j
        else:
            out.append([j, j])
    return [[float(w[a]), float(w[b])] for a, b in out]


# ------------------------------------------------- register: exit 1 then 0

def _register_yaml(cands, *, drop=None, resolved=None):
    """A register with one entry per candidate (exact patterns; the band
    labels hold no fnmatch metacharacters), without ``drop`` and with
    ``resolved`` marked status resolved."""
    entries = []
    for i, c in enumerate(cands):
        key = (c['comparison'], c['observable'], c['band'])
        if key == drop:
            continue
        e = {'id': f'e{i}', 'match': {'comparison': c['comparison'],
                                      'observable': c['observable'], 'band': c['band']},
             'cause_hypothesis': 'synthetic exports differ by construction', 'owner': 'test',
             'next_experiment': 'none (synthetic)'}
        if key == resolved:
            e['status'] = 'resolved'
        entries.append(e)
    return yaml.safe_dump({'name': 'p5x', 'entries': entries}, sort_keys=False)


def test_unregistered_candidate_exits_1_and_registering_it_exits_0(p5x, run_a, tmp_path):
    """The run without a register lists its candidates (the IFP scalars among
    them: beta_op of the replicas against beta_IFP = 0.98 sum beta_f of the
    synthetic IFP tallies, |d| > floor 2e-3 |ref| + 2 sigma, sigma the
    unpaired se of the replica betas). A pinned register lacking the beta
    candidate with require_registered: exit 1, only discrepancy_register
    fails, the outputs are written with verification_passed false and the
    same K. The same register plus that entry: exit 0. That entry 'resolved':
    a recurrence, exit 1. A register whose pin differs: exit 2, nothing
    written."""
    rc0, man0, z0 = run_a
    cands = man0['reporting']['candidates']
    keys = [(c['comparison'], c['observable'], c['band']) for c in cands]
    beta = ('A:pk_ifp', 'beta', 'scalar')
    assert beta in keys and len(set(keys)) == len(keys)
    c = cands[keys.index(beta)]
    raw = p5x['raw'][0]
    b_ifp = float(raw['ifp_beta_num_mean']) / float(raw['ifp_denom_mean'])
    assert b_ifp == pytest.approx(0.98 * P1.BETA_F.sum(), rel=1e-14)
    b_ops = np.array([p['beta'] for p in _op_params(man0, 'primary')])
    assert c['difference'] == pytest.approx(abs(b_ops.mean() - b_ifp), rel=1e-12)
    sigma = b_ops.std(ddof=1) / 2.0                 # se of 4 replicas; IFP se 0 (one value)
    assert sigma > 0
    assert c['limit'] == pytest.approx(2e-3 * b_ifp + 2 * sigma, rel=1e-9)
    assert 'register' not in man0['reporting'] or man0['reporting']['register'][
        'require_registered'] is False
    assert 'discrepancy_register' not in man0['verification']['gates']
    runs = {}
    for name, text in (('missing', _register_yaml(cands, drop=beta)),
                       ('full', _register_yaml(cands)),
                       ('resolved', _register_yaml(cands, resolved=beta))):
        reg = tmp_path / f'{name}.yaml'
        reg.write_text(text)
        sha = hashlib.sha256(reg.read_bytes()).hexdigest()
        case = p5x_case(p5x, tmp_path, name=f'case_{name}',
                        register={'path': reg.name, 'sha256': sha, 'require_registered': True})
        runs[name] = _run(case, tmp_path / f'out_{name}')
    rc, man, z = runs['missing']
    assert rc == 1 and man['verification_passed'] is False
    g = man['verification']['gates']
    assert [n for n, v in g.items() if not v['pass']] == ['discrepancy_register']
    dr = g['discrepancy_register']
    assert dr['unregistered'] == [{'comparison': beta[0], 'observable': beta[1],
                                   'band': beta[2]}]
    assert dr['max'] == 1.0 and dr['n_candidates'] == len(cands)
    assert np.array_equal(z['K'], z0['K'])
    rc, man, _ = runs['full']
    assert rc == 0 and man['verification_passed'] is True
    reg = man['reporting']['register']
    assert reg['unregistered'] == [] and reg['unused_entries'] == []
    assert man['verification']['gates']['discrepancy_register']['pass'] is True
    rc, man, _ = runs['resolved']
    assert rc == 1
    rr = man['reporting']['register']
    assert rr['recurrences'] == [{'comparison': beta[0], 'observable': beta[1], 'band': beta[2],
                                  'resolved_entries': [rr['recurrences'][0]['resolved_entries']
                                                       [0]], 'registered': False}]
    # a register whose content differs from its pin: exit 2, nothing written
    reg = tmp_path / 'full.yaml'
    case = p5x_case(p5x, tmp_path, name='case_badpin',
                    register={'path': reg.name, 'sha256': '0' * 64, 'require_registered': True})
    assert run_tfm.main([str(case), '--output-dir', str(tmp_path / 'out_badpin')]) == 2
    assert not (tmp_path / 'out_badpin').exists()


def _spy_inputs(monkeypatch, fail_on_export=False):
    """Record (in order) every register load, gate-record load and export
    opening of a run; with fail_on_export, opening an export or a gate
    record raises (it must not happen)."""
    from msrnoise.tfm import compare as cmp_mod
    from msrnoise.tfm import validate as val_mod
    events = []
    real_reg, real_open = cmp_mod.load_register, val_mod.open_artifact
    real_gate = val_mod.load_gate_record

    def reg(*a, **k):
        events.append('register')
        return real_reg(*a, **k)

    def opn(*a, **k):
        events.append('export')
        if fail_on_export:
            raise AssertionError('an export was opened before the register pin was checked')
        return real_open(*a, **k)
    def gate(*a, **k):
        events.append('gate_record')
        if fail_on_export:
            raise AssertionError('a gate record was read before the register pin was checked')
        return real_gate(*a, **k)
    monkeypatch.setattr(cmp_mod, 'load_register', reg)
    monkeypatch.setattr(val_mod, 'open_artifact', opn)
    monkeypatch.setattr(val_mod, 'load_gate_record', gate)
    return events


@pytest.mark.parametrize('what', ['wrong_pin', 'missing_file', 'invalid_entry'])
def test_register_is_verified_before_any_export_is_opened(p5x, run_a, tmp_path, monkeypatch,
                                                          capsys, what):
    """REV-dccc277-06: a pinned register that does not match its pin, is
    missing, or fails its schema refuses the run (exit 2, no output
    directory) before any export is opened (the export reader is replaced by
    one that fails if called)."""
    cands = run_a[1]['reporting']['candidates']
    reg = tmp_path / 'reg.yaml'
    text = _register_yaml(cands)
    if what == 'invalid_entry':                    # an entry without its owner
        data = yaml.safe_load(text)
        del data['entries'][0]['owner']
        text = yaml.safe_dump(data, sort_keys=False)
    reg.write_text(text)
    sha = hashlib.sha256(reg.read_bytes()).hexdigest()
    if what == 'wrong_pin':
        sha = '0' * 64
    if what == 'missing_file':
        reg.unlink()
    case = p5x_case(p5x, tmp_path, name=f'reg_{what}',
                    register={'path': reg.name, 'sha256': sha, 'require_registered': True})
    config.load_tfm_case(case)                     # the configuration itself is valid
    events = _spy_inputs(monkeypatch, fail_on_export=True)
    out = tmp_path / 'out'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2
    err = capsys.readouterr().err
    assert 'tfm case failed' in err
    assert {'wrong_pin': 'differs from the pin', 'missing_file': 'reg.yaml',
            'invalid_entry': 'owner'}[what] in err, err
    assert events == ['register'] and not out.exists()


def test_a_valid_register_is_loaded_first_and_again_at_reconciliation(p5x, run_a, tmp_path,
                                                                     monkeypatch):
    """With a valid pinned register the run checks it before opening any
    export, opens the exports, and re-reads it to reconcile (exit 0)."""
    reg = tmp_path / 'reg.yaml'
    reg.write_text(_register_yaml(run_a[1]['reporting']['candidates']))
    sha = hashlib.sha256(reg.read_bytes()).hexdigest()
    case = p5x_case(p5x, tmp_path, name='reg_ok',
                    register={'path': reg.name, 'sha256': sha, 'require_registered': True})
    events = _spy_inputs(monkeypatch)
    assert run_tfm.main([str(case), '--output-dir', str(tmp_path / 'out')]) == 0
    assert events[0] == 'register' and events[-1] == 'register'
    assert events.count('register') == 2 and events.count('export') >= len(p5x['reps'])


# ------------------------------------------- each identity gate fails alone

def _perturb(field, factor=None, add=None, replica=1, groupings=('pooled', 'family')):
    def edit(i, rec):
        if i != replica:
            return
        for grp in groupings:
            res = rec['resolved']['A'][grp]
            if factor is not None:
                v = res[field]
                res[field] = [x * factor for x in v] if isinstance(v, list) else v * factor
            else:
                res[field] = res[field] + add
    return edit


INJECTED = {
    # recorded beta_f x (1 + 3e-10): |1/(1 + 3e-10) - 1| = 3e-10 > 1e-10
    'identity_parameters': ({'gate': _perturb('beta_by_family', factor=1 + 3e-10)}, 3e-10),
    # recorded Lambda_TFM x (1 + 4e-10) (the gate covers beta_f, beta and Lambda_TFM)
    'identity_parameters_lambda': ({'gate': _perturb('lambda_s', factor=1 + 4e-10)}, 4e-10),
    # recorded k x (1 + 5e-12)
    'identity_k': ({'gate': _perturb('k', factor=1 + 5e-12)}, 5e-12),
    # recorded k/sum M - 1 + 2e-12 (absolute)
    'identity_k_over_sum': ({'gate': _perturb('k_over_sum_production_minus_1', add=2e-12)},
                            2e-12),
    # the family grouping's record entry only: the 'fam' variant alone departs
    # (the gates cover every operator, not only the primary)
    'identity_parameters_one_grouping': ({'gate': _perturb('beta_by_family', factor=1 + 3e-10,
                                                           groupings=('family',))}, 3e-10),
    'identity_k_one_grouping': ({'gate': _perturb('k_over_sum_production_minus_1', add=2e-12,
                                                  groupings=('family',))}, 2e-12),
    # h = 1e-5 rad/s: delay truncation ~(h/lambda_1)^2 x its share, ~1e-7
    'residue_delay': ({'edits': {('verification', 'identity', 'residue'): {'h': 1.0e-5}}}, None),
    'lambda_conventions': ({'edits': {('verification', 'identity', 'lambda_conventions',
                                       'rtol'): 1.0e-4}}, None),
    'pk_tfm_own': ({'edits': {('verification', 'identity', 'pk', 'rtol'): 1.0e-3}}, None),
    'kernel_check': ({'edits': {('verification', 'identity', 'kernel_check', 'bands'):
                                [{'omega_max': 1.0e+1, 'rtol': 1.0e-3}]}}, None),
    # two bands, the FIRST beyond its rtol (5.3e-3 > 1e-3) and the last within
    # its own (7.0e-2 < 2e-1): every band decides, not the last one
    'kernel_check_first_band': ({'edits': {('verification', 'identity', 'kernel_check', 'bands'):
                                           [{'omega_max': 1.0e+1, 'rtol': 1.0e-3},
                                            {'omega_max': 1.0e+2, 'rtol': 2.0e-1}]}}, None),
    # and the other way round: the first band within (5.3e-3 < 5e-2), the last
    # beyond (7.0e-2 > 1e-2)
    'kernel_check_last_band': ({'edits': {('verification', 'identity', 'kernel_check', 'bands'):
                                          [{'omega_max': 1.0e+1, 'rtol': 5.0e-2},
                                           {'omega_max': 1.0e+2, 'rtol': 1.0e-2}]}}, None),
    'no_kernel_share': ({'edits': {('verification', 'identity', 'no_kernel_share_max'):
                                   1.0e-4}}, None),
    'additivity': ({'edits': {('verification', 'identity', 'additivity', 'rtol'): 1.0e-300}},
                   None),
}


@pytest.mark.parametrize('what', sorted(INJECTED))
def test_each_identity_gate_fails_alone_with_exit_1(p5x, run_a, tmp_path, what):
    """A gate-record discrepancy or a limit below the measured value fails
    exactly that gate: exit 1, outputs written, verification_passed false,
    every other gate passes; the injected record discrepancies are recovered
    as the gate values."""
    spec, injected = INJECTED[what]
    gate = None
    if 'gate' in spec:
        gate = gate_record_with(tmp_path, 'g3x', p5x['reps'],
                                tool_analysis(p5x['reps'], spec['gate']))
    case = p5x_case(p5x, tmp_path, gate=gate, edits=spec.get('edits'))
    rc, man, z = _run(case, tmp_path / 'out')
    name = {'identity_k_over_sum': 'identity_k', 'identity_k_one_grouping': 'identity_k',
            'identity_parameters_lambda': 'identity_parameters',
            'identity_parameters_one_grouping': 'identity_parameters',
            'kernel_check_first_band': 'kernel_check',
            'kernel_check_last_band': 'kernel_check'}.get(what, what)
    assert rc == 1 and man['verification_passed'] is False
    g = man['verification']['gates']
    assert [n for n, v in g.items() if not v['pass']] == [name]
    if what == 'identity_parameters':
        assert g[name]['max'] == pytest.approx(injected, rel=1e-3)
        assert g[name]['worst']['beta_by_family_rel_max']['replica'] == _labels(man)[1]
    elif what == 'identity_parameters_lambda':
        assert g[name]['max'] == pytest.approx(injected, rel=1e-3)
        assert g[name]['worst']['Lambda_TFM_rel']['value'] == g[name]['max']
        assert g[name]['worst']['beta_rel']['value'] <= 1e-13
    elif what == 'identity_parameters_one_grouping':
        assert g[name]['max'] == pytest.approx(injected, rel=1e-3)
        w = g[name]['worst']['beta_by_family_rel_max']
        assert w['operator'] == 'fam' and w['replica'] == _labels(man)[1]
        per = g[name]['per_operator']
        assert max(v['beta_by_family_rel_max'] for lab in ('primary', 'tm', 'expo')
                   for v in per[lab].values()) <= 1e-13
    elif what == 'identity_k_one_grouping':
        assert g[name]['max'] <= 1e-13
        assert g[name]['k_over_sum_M_minus_1_abs_diff_max'] == pytest.approx(injected,
                                                                             rel=1e-2)
        per = g[name]['per_operator']
        assert per['fam'][_labels(man)[1]]['k_over_sum_M_minus_1_abs_diff'] == pytest.approx(
            injected, rel=1e-2)
        assert max(v['k_over_sum_M_minus_1_abs_diff'] for lab in ('primary', 'tm', 'expo')
                   for v in per[lab].values()) <= 1e-13
    elif what in ('kernel_check_first_band', 'kernel_check_last_band'):
        # each band's verdict from the npz arrays, recomputed here
        w, kc = z['omega'], z['kernel_check_K']
        verdicts = []
        for band in g[name]['bands']:
            s2 = w <= band['omega_max']
            m = max(float(np.max(np.abs(z['K'][i][s2] - kc[i][s2]) / np.abs(kc[i][s2])))
                    for i in range(z['K'].shape[0]))
            assert band['max_rel'] == pytest.approx(m, rel=1e-10)
            verdicts.append(m <= band['rtol'])
        assert verdicts == ([False, True] if what == 'kernel_check_first_band'
                            else [True, False])
        assert [b['pass'] for b in g[name]['bands']] == verdicts
    elif what == 'identity_k':
        assert g[name]['max'] == pytest.approx(injected, rel=1e-2)
    elif what == 'identity_k_over_sum':
        assert g[name]['max'] <= 1e-13
        assert g[name]['k_over_sum_M_minus_1_abs_diff_max'] == pytest.approx(injected,
                                                                             rel=1e-2)
    elif what == 'residue_delay':
        lam = np.asarray(p5x['raw'][0]['decay_constant_per_s'], dtype=float)
        h, worst = 1e-5, 0.0
        for lab in ('primary', 'tm', 'expo', 'fam'):
            for p in _op_params(man, lab):
                b = np.asarray(p['beta_by_family'])
                worst = max(worst, abs(float(np.sum(b * (lam / (lam ** 2 + h ** 2) - 1 / lam))
                                             / np.sum(b / lam))))
        assert g[name]['max'] == pytest.approx(worst, rel=1e-6)
        assert g[name]['h_rad_s'] == 1e-5 and g['residue_flight']['h_rad_s'] == 1e-5
    assert np.array_equal(z['K'], run_a[2]['K'])


def test_kernel_check_reference_takes_the_primary_shapes_off_the_fixed_source_elements(
        p5x, run_a, tmp_path):
    """The kernel-check reference is two_moment on the fixed-source run's own
    moments where that run tallies the element and, everywhere else, exactly
    the primary's kernel: the eigenvalue moments with the primary's shape
    source (pooled shapes here: the four replicas' moments re-pooled in
    replica order). Rebuilt per replica from that definition
    (verification.kernel_check_operator with the pooled shapes, the binding
    of the pinned exports and gate records) it equals the npz
    kernel_check_K to rounding. The definition matters on this fixture: the
    fallback element (10, 10) has own c2 0.6 but pooled c2 ~0.615 (its
    replicas' means differ by 1.0-1.3x), and own shapes there move the
    reference by ~1.9e-9 of max |K| (on TRIGA the fallback elements carry
    1.2-1.9e-5 of the production: small, not zero)."""
    rc, man, z = run_a
    case = config.load_tfm_case(p5x_case(p5x, tmp_path, name='kc_ref'))
    sha = p5x['sha']
    dss = [tfm.open_artifact(r.root, pin=sha(r.npz)) for r in p5x['reps']]
    gates = [tfm.load_gate_record(*p5x[k]) for k in ('g2', 'g3')]
    binding = tfm.bind_fixed_source(tfm.open_artifact(p5x['fs'].root, pin=sha(p5x['fs'].npz)),
                                    dss, gate_records=gates)
    pooled = tfm.pool_moment_sets([tfm.moment_set(ds, 'A') for ds in dss])
    modes = [m for _, m in run_tfm.build_modes(case)]
    dets = [d for _, d in run_tfm.build_detectors(case)]
    w = z['omega']
    kc = z['kernel_check_K']
    den = np.abs(kc).max()
    worst_pooled = worst_own = 0.0
    for i, ds in enumerate(dss):
        ref = {}
        for name, shapes in (('pooled', pooled), ('own', None)):
            op, rec = vf.kernel_check_operator(ds, 'A', binding, shape_moments=shapes)
            ref[name] = tfm.solve(op, w, modes, dets).K
        worst_pooled = max(worst_pooled, float(np.max(np.abs(kc[i] - ref['pooled']))) / den)
        worst_own = max(worst_own, float(np.max(np.abs(kc[i] - ref['own']))) / den)
        assert rec['n_fixed_source_elements'] == \
            man['reporting']['identity']['primary'][_labels(man)[i]]['kernel_check'][
                'n_fixed_source_elements']
    assert worst_pooled <= 1e-13
    assert worst_own > 1e-10 and worst_own > 1e3 * worst_pooled   # own shapes: another one


def test_r1_primary_with_the_binding_on_mesh_a_and_the_binned_cross_mesh(p5x, run_a, tmp_path):
    """The TRIGA R1 layout on the synthetic exports: source.mesh R1,
    fixed_source.mesh A. The R1 primary resolves two_moment (no binding on
    R1), the cross mesh A binned_moment>two_moment with pooled shapes; that
    cross-mesh K equals the A case's primary (the same operators) on the
    shared modes and detectors; the no-kernel share is the mesh-A binding's;
    the claim band compares A with R1 the other way round (gain
    | |K_A/K_R1| - 1 |)."""
    case = p5x_case(p5x, tmp_path, name='r1', mesh='R1', fs_mesh='A', edits={
        ('operator',): {'grouping': 'pooled', 'shape_source': 'pooled'},
        ('regions',): [{'id': 'lo', 'bin_range': [0, 3]}, {'id': 'hi', 'bin_range': [3, 6]}],
        ('verification', 'identity', 'kernel_check'): _DEL,
        ('verification', 'identity', 'lambda_conventions'): {'rtol': 1.0e-2},
        ('reporting', 'cross_mesh'): {'id': 'A', 'mesh': 'A', 'modes': ['nu', 'src'],
                                      'detectors': ['births', 'production'],
                                      'operator': {'shape_source': 'pooled'},
                                      'floor': {'eps_rel': 2.0e-2}},
        ('variants',): [{'id': 'tm_own', 'shape_source': 'own'}],
        ('reporting', 'systematics'): [{'id': 'shape', 'variants': ['tm_own']}]})
    loaded = config.load_tfm_case(case)
    assert loaded['operator']['kernel_policy'] == 'two_moment'
    assert loaded['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    rc, man, z = _run(case, tmp_path / 'out')
    assert rc == 0, man and {k: v['pass'] for k, v in man['verification']['gates'].items()}
    assert man['inputs']['fixed_source']['mesh'] == 'A'
    g = man['verification']['gates']
    assert 'kernel_check' not in g and g['no_kernel_share']['binding_mesh'] == 'A'
    assert g['no_kernel_share']['per_replica'] == \
        run_a[1]['verification']['gates']['no_kernel_share']['per_replica']
    assert {r['kernel_policy'] for r in man['kernel_policy']['primary']} == {'two_moment'}
    za = run_a[2]
    da, ma = list(za['detector_ids']), list(za['mode_ids'])
    ka = za['K'][:, :, [da.index('births'), da.index('production')]][
        :, :, :, [ma.index('nu'), ma.index('src')]]
    assert np.max(np.abs(z['cross_mesh_K'] - ka)) <= 1e-14 * np.max(np.abs(ka))
    dr, mr = list(z['detector_ids']), list(z['mode_ids'])
    kr = z['K'][:, :, [dr.index('births'), dr.index('production')]][
        :, :, :, [mr.index('nu'), mr.index('src')]]
    q = ka.mean(axis=0) / kr.mean(axis=0)
    claimed = ((np.abs(np.abs(q) - 1) < 0.02) & (np.abs(np.angle(q)) < 0.02)).reshape(
        q.shape[0], -1).all(axis=1)
    assert np.array_equal(z['claim_claimed'], claimed)
    # the R1 primary is the TFM-B tool's R1 operator: parameters at rounding
    assert g['identity_parameters']['max'] <= 1e-13 and g['identity_k']['max'] <= 1e-13


# ============================================================== V5 unchanged

CASE_V5 = ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml'
PRE_P5 = '84197af'                     # master before P5 (P4 merge docs)
V5_CASE_SHA256 = '2e910deed7bb21af43a4015db9e59f4a5a45a2feee87a8b45060ae698e10cf62'
V5_PHYSICS_SHA256 = 'dcee11b9d18e49baf31c5e74f0d4d011770c1eb6249e93054ef308ea2e64d74d'


def test_v5_case_hashes_are_the_pre_p5_values():
    """P5 adds blocks only to exports cases: the V5 case loads with no
    reporting and its case_sha256 and physics_sha256 are those of master
    before P5 (the physics value recorded at P3 beed655: dcee11b9)."""
    case = config.load_tfm_case(CASE_V5)
    assert case['reporting'] is None and 'identity' not in case['verification']
    assert 'reporting' not in case['resolved_config']
    assert case['sha256'] == V5_CASE_SHA256
    assert case['physics_sha256'] == V5_PHYSICS_SHA256


def _git_env():
    """os.environ without any GIT_* key, for every git process and every
    child that runs git (run_tfm.repo_state, the attribution tool's exporter
    identity) started here: an inherited GIT_DIR must not make a git-backed
    test read, or record the provenance of, another repository
    (TASK-20261007-03 item 1)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _git_has(rev) -> bool:
    """This file's tree is a git checkout (its own toplevel, not an export
    nested in another repository) that holds commit ``rev``."""
    try:
        top = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, timeout=30, env=_git_env())
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != ROOT.resolve():
            return False
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{rev}^{{commit}}'],
                           capture_output=True, timeout=30, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def _run_v5(src_root, cwd, out, refine=True):
    """The V5 case run by the package at src_root; refine=False runs this
    tree with the P8a Perron refinement switched off (p8a_refine)."""
    env = dict(_git_env(), PYTHONPATH=str(src_root))
    p = subprocess.run(run_tfm_argv(refine) + ['configs/tfm/v5_fv_manufactured_1g.yaml',
                                               '--output-dir', str(out)],
                       cwd=cwd, env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr
    return dict(np.load(out / 'tfm_kernel.npz')), json.loads((out / 'manifest.json').read_text())


@pytest.mark.skipif(not _git_has(PRE_P5), reason=f'commit {PRE_P5} not in this repository '
                                                 '(shallow CI checkout)')
def test_v5_npz_bitwise_equal_to_pre_p5_master_except_applicability(tmp_path):
    """The V5 case run by this tree and by master before P5 (git archive
    84197af; one environment, so one thread count): every npz array is
    bitwise equal except the new ``applicability`` label and
    ``source_sha256`` (the package source hash); case_sha256 and
    physics_sha256 are equal; the manifest adds ``reporting: null``.

    Retargeted at TASK-20261012-04 P8a (Q40): P8a refines the Perron vector
    (one bordered Newton step), which moves every x0-, k- and solve-derived
    array at the roundoff level by design. The claim above is checked on
    this tree with that refinement switched off (``p8a_refine``), bit for
    bit as before; this tree as shipped is then held to the card's U2
    bounds against that run (K-relative <= 5e-12, backward errors <= 1e-12,
    k and parameters within 1e-12, non-float arrays bitwise) with every
    gate verdict and case hash unchanged."""
    import io
    import tarfile
    arc = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', PRE_P5, 'src',
                          'configs'], capture_output=True, timeout=120, check=True,
                         env=_git_env()).stdout
    old = tmp_path / 'pre_p5'
    old.mkdir()
    with tarfile.open(fileobj=io.BytesIO(arc)) as tf:
        tf.extractall(old, filter='data')
    zo, mo = _run_v5(old / 'src', old, tmp_path / 'out_old')
    zn, mn = _run_v5(PYPATH, ROOT, tmp_path / 'out_new', refine=False)
    assert set(zn) - set(zo) == {'applicability'} and set(zo) <= set(zn)
    assert str(zn['applicability']) == 'manufactured_code_verification'
    differ = [k for k in zo if not (zo[k].dtype == zn[k].dtype and zo[k].shape == zn[k].shape
                                    and zo[k].tobytes() == zn[k].tobytes())]
    assert differ in ([], ['source_sha256'])
    assert mo['case_sha256'] == mn['case_sha256'] == V5_CASE_SHA256
    assert mo['physics_sha256'] == mn['physics_sha256'] == V5_PHYSICS_SHA256
    assert set(mn) - set(mo) == {'reporting'} and mn['reporting'] is None
    assert mo['verification'] == mn['verification']
    assert mo['operators'] == mn['operators']
    # P8a as shipped: U2 against the unrefined run (= 84197af's but the label)
    zr, mr = _run_v5(PYPATH, ROOT, tmp_path / 'out_refined')
    u2_arrays(zr, zn, n_omega=zn['omega'].size)
    assert gate_verdicts(mr) == gate_verdicts(mn) and mr['verification_passed'] is True
    assert (mr['case_sha256'], mr['physics_sha256']) == (V5_CASE_SHA256, V5_PHYSICS_SHA256)


# ================================================ real data (skip if absent)

def _real_root():
    """The repository root holding 00runs (this checkout, or the main
    worktree of a linked one)."""
    cands = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_git_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            common = common if common.is_absolute() else (ROOT / common)
            cands.append(common.resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / '00runs' / 'tfm_c' / '2026-10-04' / 'p5-r3' / 'R1' / 'manifest.json'):
            return c
    return None


REAL = _real_root()
real = pytest.mark.skipif(REAL is None, reason='TRIGA P5 run 00runs/tfm_c/2026-10-04/p5-r3 '
                                               'not present or unreadable (CI has no exports)')


def _real(case):
    d = REAL / '00runs' / 'tfm_c' / '2026-10-04' / 'p5-r3' / case
    return json.loads((d / 'manifest.json').read_text()), d


# the recorded V6 gate values of p5-r3 (owner-reviewed evidence; 12 threads)
REAL_GATES = {
    'A': {'identity_parameters': 3.552713678800501e-15, 'identity_k': 3.1086244689504383e-15,
          'residue_delay': 2.0317081350640365e-13, 'residue_flight': 4.440892098500626e-16,
          'lambda_conventions': 9.416920154770025e-08, 'pk_tfm_own': 8.635382672617499e-04,
          'kernel_check': 8.185779539866272e-02, 'additivity': 1.5893162013332592e-15,
          'no_kernel_share': 1.8658850405197037e-05, 'backward_error': 9.79180392617043e-14,
          'discrepancy_register': 0.0},
    'R1': {'identity_parameters': 4.440892098500626e-15, 'identity_k': 5.551115123125783e-16,
           'residue_delay': 2.057243264630415e-13, 'residue_flight': 5.551115123125783e-16,
           'lambda_conventions': 2.6180997358959957e-07, 'pk_tfm_own': 1.2895370080897501e-03,
           'additivity': 1.1614690813973552e-15, 'no_kernel_share': 1.8658850405197037e-05,
           'backward_error': 9.984415085586559e-14, 'discrepancy_register': 0.0}}
REAL_LIMITS = {'identity_parameters': 1e-10, 'identity_k': 1e-12, 'residue_delay': 1e-12,
               'residue_flight': 1e-10, 'pk_tfm_own': 2e-3, 'additivity': 1e-13,
               'no_kernel_share': 1e-3, 'backward_error': 1e-12, 'discrepancy_register': 0.0}


@real
@pytest.mark.parametrize('case', ['A', 'R1'])
def test_real_p5_gates_recorded_and_within_the_card_limits(case):
    """p5-r3: exit-0 manifests (verification_passed), the solid-fuel label,
    every V6 gate at the card's preregistered limit (Lambda conventions 1e-6
    on A, 1e-4 on R1; the kernel check 1e-4 below 10 rad/s and 2e-3 below 100
    rad/s on A), the recorded values, 12 threads, wall time and RSS."""
    man, _ = _real(case)
    assert man['verification_passed'] is True
    assert man['applicability'] == 'solid_fuel_workflow_verification'
    g = man['verification']['gates']
    assert set(g) == set(REAL_GATES[case])
    for name, val in REAL_GATES[case].items():
        assert g[name]['pass'] is True, name
        assert g[name]['max'] == pytest.approx(val, rel=1e-9, abs=0), name
        if name in REAL_LIMITS:
            assert g[name]['limit'] == REAL_LIMITS[name], name
    assert g['lambda_conventions']['limit'] == {'A': 1e-6, 'R1': 1e-4}[case]
    assert g['pk_tfm_own']['omega_max_rad_s'] == 10.0
    assert g['residue_delay']['h_rad_s'] == 1e-8
    if case == 'A':
        bands = g['kernel_check']['bands']
        assert [(b['omega_max'], b['rtol']) for b in bands] == [(10.0, 1e-4), (100.0, 2e-3)]
        assert all(b['pass'] for b in bands)
    assert man['threads']['required'] == 12
    assert man['wall_time_s'] > 0 and man['peak_rss_bytes'] > 0
    assert man['reporting']['register']['unregistered'] == []
    # the card's expectations (P5 V6 list and Execution record)
    shares = list(g['no_kernel_share']['per_replica'].values())
    assert 1.2e-5 <= min(shares) and max(shares) <= 1.9e-5      # card cross-check 5
    seeds = sorted(g['identity_k']['per_operator']['primary'].items())
    k1 = [v['k_over_sum_M_minus_1'] for _, v in seeds]
    if case == 'A':
        # seeds 4 and 5 carry a status-3 column: k/sum M - 1 = -3.7e-8 and -2.1e-7
        assert all(abs(x) <= 1e-14 for x in k1[:3])
        assert k1[3] == pytest.approx(-3.65e-8, rel=1e-2)
        assert k1[4] == pytest.approx(-2.11e-7, rel=1e-2)
        # binned_moment against the eigenvalue means: +0.14 % to +0.88 % (card)
        pe = g['lambda_conventions']['primary_over_eigen_variant_minus_1']
        assert pe['eigen_variant'] == 'two_moment'
        assert all(1.4e-3 <= v <= 8.8e-3 for v in pe['values'])
        assert g['lambda_conventions']['eigenvalue_moment_operators'] == ['two_moment',
                                                                         'exponential']
        # the P2a fallback sensitivity on the mesh-A binding: 3.17e-5
        assert man['fallback_sensitivity']['k_omega_sensitivity_to_exponential'] == \
            pytest.approx(3.17e-5, rel=2e-3)


@real
@pytest.mark.parametrize('case', ['A', 'R1'])
def test_real_p5_residue_against_the_closed_form_and_the_o2_reading(case):
    """Per operator and replica of p5-r3: the delay part's relative
    difference is the closed-form truncation on the recorded beta_f^op and
    the gates_v2 decay constants (|.| ~ 1.8-2.1e-13, inside 1e-12); the
    split flight part is exact to rounding; the O2 reading (total minus
    analytic delay) is beyond the 1e-10 flight gate on every primary
    replica: the split is needed on TRIGA."""
    man, _ = _real(case)
    ap = REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'gates_v2' / 'analysis' / 'analysis.json'
    if not readable_file(ap):
        pytest.skip('gates_v2 analysis not present or unreadable')
    an = {r['export_manifest_sha256']: r for r in json.loads(ap.read_text())['replicas']}
    shas = {r['label']: r['manifest_sha256'] for r in man['inputs']['replicas']}
    h = 1e-8
    for lab, rows in man['parameters'].items():
        for row in rows:
            lam = np.asarray(an[shas[row['replica']]]['decay_constants_per_s'])
            b = np.asarray(row['parameters']['operator']['beta_by_family'])
            want = float(np.sum(b * (lam / (lam ** 2 + h ** 2) - 1 / lam)) / np.sum(b / lam))
            res = man['reporting']['identity'][lab][row['replica']]['residue']
            assert res['delay_rel'] == pytest.approx(want, abs=3e-15), (lab, row['replica'])
            assert 1.5e-13 < -res['delay_rel'] < 1e-12
            assert abs(res['flight_rel']) <= 1e-15
            if lab == 'primary':
                assert res['o2_flight_from_total_minus_analytic_delay_rel'] < -1e-10


@real
def test_real_p5_band_and_claim_band_from_the_npz():
    """R1 (p5-r3): the band recomputed from the npz replica kernels (2 se +
    |pooled - mean| at the 20 points above 100 rad/s, 2 se at and below) and
    the OD-3 claim band recomputed from the replica means of the mesh-A
    cross kernel and the R1 primary: claimed 0.01-31.6 rad/s (36 points)."""
    man, d = _real('R1')
    z = np.load(d / 'tfm_kernel.npz')
    K = z['K']
    R = K.shape[0]
    mean = K.mean(axis=0)
    se = np.sqrt((np.abs(K - mean) ** 2).sum(axis=0) / (R - 1)) / np.sqrt(R)
    w = z['omega']
    on = w > 100.0
    assert int(on.sum()) == 20 and w[40] == 100.0 and not on[40]
    half = 2 * se + np.where(on[:, None, None], np.abs(z['stats_K_pooled'] - mean), 0.0)
    assert np.allclose(z['stats_band_half_width'], half, rtol=1e-12, atol=0)
    b = man['reporting']['statistics']['band']
    assert b['n_omega_with_systematic'] == 20 and b['combination'] == 'linear'
    assert b['omega_with_systematic_rad_s'][0] == pytest.approx(10 ** 2.1, rel=1e-12)
    dets, modes = list(z['detector_ids']), list(z['mode_ids'])
    kr = K[:, :, [dets.index('births'), dets.index('production')]][
        :, :, :, [modes.index('nu'), modes.index('src')]]
    q = z['cross_mesh_K'].mean(axis=0) / kr.mean(axis=0)
    claimed = ((np.abs(np.abs(q) - 1) < 0.02) & (np.abs(np.angle(q)) < 0.02)).reshape(
        w.size, -1).all(axis=1)
    assert np.array_equal(claimed, z['claim_claimed'])
    idx = np.flatnonzero(claimed)
    assert list(idx) == list(range(36))
    assert w[idx[0]] == 0.01 and w[idx[-1]] == pytest.approx(31.6227766, rel=1e-8)
    cb = man['reporting']['cross_mesh']['claim_band']
    assert cb['claimed_intervals_rad_s'] == [[0.01, float(w[35])]]
    assert cb['gain_max'] == 0.02 and cb['phase_max_rad'] == 0.02
    # the band ends where the phase spread reaches 0.02 rad (39.8 rad/s; the gain
    # spread is 6e-4 there); at 250-630 rad/s the gain spread is 5.8-7.7 % (the
    # card's 6-7 %: mesh A's Lambda bias)
    gain = np.abs(np.abs(q) - 1).reshape(w.size, -1).max(axis=1)
    phase = np.abs(np.angle(q)).reshape(w.size, -1).max(axis=1)
    assert phase[36] >= 0.02 > gain[36] and phase[35] < 0.02 and gain[35] < 0.02
    mid = (w >= 250.0) & (w <= 631.0)
    assert 0.05 < gain[mid].min() and gain[mid].max() < 0.08


# ------------------------------------- gate-record lookup, partial blocks

def test_gate_record_analysis_and_record_replica(p5x, tmp_path):
    """The analysis.json is read through the pinned record (its results
    sha256); the replica entry is matched by the export manifest sha256
    exactly once (absent or repeated: TFMDataError); a changed analysis is
    refused."""
    reps = p5x['reps']
    an = tool_analysis(reps)
    gp, gs = gate_record_with(tmp_path / 'one', 'g', reps, an)
    gr = tfm.load_gate_record(gp, gs)
    got = vf.gate_record_analysis(gr)
    assert got == json.loads(json.dumps(an))
    ds = tfm.open_artifact(reps[2].root)
    assert vf.record_replica(got, ds)['seed'] == 3
    dup = dict(an, replicas=an['replicas'] + [an['replicas'][2]])
    gp2, gs2 = gate_record_with(tmp_path / 'dup', 'g', reps, dup)
    with pytest.raises(TFMDataError, match='found 2 times'):
        vf.record_replica(vf.gate_record_analysis(tfm.load_gate_record(gp2, gs2)), ds)
    with pytest.raises(TFMDataError, match='found 0 times'):
        vf.record_replica({'replicas': an['replicas'][:2]}, ds)
    (gp.parent / 'analysis' / 'analysis.json').write_text(json.dumps(dict(an, x=1)))
    with pytest.raises(TFMDataError, match='analysis.json'):
        vf.gate_record_analysis(gr)


def test_gate_record_without_the_grouping_or_a_partition_gap_exit_2(p5x, tmp_path, capsys):
    """Run-time refusals of the identity gates (exit 2, nothing written): a
    gate record without resolved parameters for an operator's grouping (the
    family variant), and additivity parts whose regions leave a bin of the
    12-bin mesh out (the loader checks only overlap)."""
    def drop_family(i, rec):
        del rec['resolved']['A']['family']
    gate = gate_record_with(tmp_path, 'g3nofam', p5x['reps'],
                            tool_analysis(p5x['reps'], drop_family))
    out = tmp_path / 'out1'
    assert run_tfm.main([str(p5x_case(p5x, tmp_path, name='nofam', gate=gate)),
                         '--output-dir', str(out)]) == 2
    assert 'no resolved parameters' in capsys.readouterr().err and not out.exists()
    case = p5x_case(p5x, tmp_path, name='gap',
                    edits={('regions', 1): {'id': 'hi', 'bin_range': [6, 11]}})
    config.load_tfm_case(case)
    out = tmp_path / 'out2'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 2
    assert 'do not partition' in capsys.readouterr().err and not out.exists()


def test_reporting_without_identity_and_identity_without_reporting(p5x, run_a, tmp_path):
    """reporting alone: the only gate is the backward error, the reported
    diagnostics are written; identity alone: the V6 gates and their records,
    no statistics, PK report, cross mesh or band arrays; the same K."""
    rc, man, z = _run(p5x_case(p5x, tmp_path, name='rep_only', identity=False),
                      tmp_path / 'o1')
    assert rc == 0 and set(man['verification']['gates']) == {'backward_error'}
    assert {'statistics', 'pk', 'cross_mesh', 'static_products'} <= set(man['reporting'])
    assert 'identity' not in man['reporting'] and 'stats_band_half_width' in z
    assert np.array_equal(z['K'], run_a[2]['K'])
    rc, man, z = _run(p5x_case(p5x, tmp_path, name='ident_only',
                               edits={('reporting',): _DEL}), tmp_path / 'o2')
    assert rc == 0
    assert set(man['verification']['gates']) == set(run_a[1]['verification']['gates'])
    # the kernel check's own systematics (eigenvalue against fixed-source moments)
    # come with the identity block
    assert set(man['reporting']) == {'applicability', 'identity', 'candidates', 'systematics'}
    assert set(man['reporting']['systematics']) == {
        'eigen_vs_fixed_source_moments', 'binned_moment_vs_fixed_source_two_moment'}
    assert man['reporting']['candidates'] == []
    assert not any(k.startswith(('stats_', 'pk_', 'cross_mesh', 'claim_', 'spatial_',
                                 'static_')) for k in z)
    assert np.array_equal(z['K'], run_a[2]['K'])


def test_single_replica_identity_gates(p5x, tmp_path):
    """One replica (own shapes): the V6 gates run on it alone (no replica
    set statistics) and pass; its parameters are the tool's."""
    case = p5x_case(p5x, tmp_path, name='single', edits={
        ('source', 'replicas'): [{'id': 'r1', 'path': str(p5x['reps'][0].root),
                                  'sha256': p5x['sha'](p5x['reps'][0].npz)}],
        ('operator', 'shape_source'): 'own', ('variants',): [{'id': 'tm',
                                                             'kernel_policy': 'two_moment'}],
        ('reporting',): _DEL})
    rc, man, z = _run(case, tmp_path / 'out')
    assert rc == 0, {k: v['pass'] for k, v in man['verification']['gates'].items()}
    assert z['K'].shape[0] == 1
    rec = man['reporting']['identity']['primary'][man['replicas'][0]['label']]['parameters']
    tool = p5x['analysis']['replicas'][0]['resolved']['A']['pooled']
    assert rec['values']['Lambda_TFM_s'] == pytest.approx(tool['lambda_s'], rel=1e-13)


@real
@pytest.mark.parametrize('case', ['A', 'R1'])
def test_real_p5_case_composition_follows_the_card(case):
    """The P5 case list (card, Cases): pooled grouping (family and blind
    diagnostics); mesh A binned_moment>two_moment with the raw binned,
    binned_shift, two_moment and exponential diagnostics; R1 two_moment with
    pooled shapes, own shapes and exponential as diagnostics; uniform and
    regional nu modes and the source, no absorption mode (OD-2 (a)); births
    and production detectors, absorption on mesh A; 61 points over
    1e-2..1e4 rad/s."""
    man, _ = _real(case)
    op = man['operator']
    assert op['grouping'] == 'pooled' and op['shape_source'] == 'pooled'
    variants = {v['id']: v for v in man['variants']}
    assert variants['family']['grouping'] == 'family'
    assert variants['blind']['grouping'] == 'blind'
    if case == 'A':
        assert op['kernel_policy'] == 'binned_moment>two_moment'
        # (the binned diagnostics fall back to two_moment off the fixed-source elements)
        assert {v['kernel_policy'].split('>')[0] for v in variants.values()} >= {
            'binned', 'binned_shift', 'two_moment', 'exponential'}
    else:
        assert op['kernel_policy'] == 'two_moment'
        assert variants['two_moment_own']['shape_source'] == 'own'
        assert variants['exponential']['kernel_policy'] == 'exponential'
        cm = man['reporting']['cross_mesh']
        assert cm['mesh'] == 'A' and cm['operator']['kernel_policy'] == \
            'binned_moment>two_moment'
    kinds = [m['kind'] for m in man['axes']['modes']]
    assert set(kinds) == {'production_scaling', 'source'} and man['closures'] == []
    assert any('region' in m and m['region'] for m in man['axes']['modes'])
    dets = {d['kind'] for d in man['axes']['detectors']}
    assert dets == ({'births', 'production', 'absorption'} if case == 'A'
                    else {'births', 'production'})
    assert man['n_omega'] == 61
    assert (man['frequency']['min'], man['frequency']['max']) == (1e-2, 1e4)


# ======================================== register attribution rule (REV-3a48918-01)

REGISTER = ROOT / 'configs' / 'tfm' / 'registers' / 'triga_p3.yaml'
# the entries' components (register header: element kernel form KF, spread of the
# element mean times DISP, one-time-scale structure U -- the higher spatial modes
# on regional modes --, the Lambda and beta parts, the mesh representation of the
# flight times MESHREP); an id prefix names its hypothesis, the longest prefix
# wins; every other entry (a configuration displacement such as the pooled-vs-own
# shapes, or a sub-cause inside a component) carries no component
COMPONENT_OF = {'kernel-form': 'KF', 'element-mean-time-dispersion': 'DISP',
                'regional-higher-modes': 'U', 'one-time-scale-structure': 'U',
                'A-lambda-bias-ifp': 'LAMBDA', 'A-lambda-bias-cross-mesh': 'LAMBDA',
                'r1-lambda-vs-ifp': 'LAMBDA', 'beta-tfm-vs-ifp': 'BETA', 'mesh-beta': 'BETA',
                'mesh-representation-of-flight-times': 'MESHREP'}
SCALAR_COMPONENT = {'Lambda_c': 'LAMBDA', 'beta': 'BETA'}


def component_of(entry_id):
    hit = [k for k in COMPONENT_OF if entry_id.startswith(k)]
    return COMPONENT_OF[max(hit, key=len)] if hit else None


def component_rule(D, ref, components, registered, eps_rel, eps_abs=0.0, size=None):
    """The register's attribution rule after p5-r4 (header of
    configs/tfm/registers/triga_p3.yaml), written from its text, on one
    candidate's band points: D (n,) its own discrepancy theta - ref (complex),
    ref (n,), components {key: X (n,)} an exact additive decomposition of D
    (only these keys are components), registered {entry id: component key or
    None} of the entries that register the candidate.
    (a) every registering entry carries a component of D (its key is one of
        ``components``; a configuration displacement is none);
    (b) the residual R = D - sum of the registered components (each counted
        once) lies within the floor at EVERY point, |R| <= eps_abs + eps_rel
        |ref|;
    (c) the largest registered component, max |X| / max |ref|, is at least
        half of the size beyond the floor, size - eps_rel (size: the
        candidate's max_rel_absmax, default max |D| / max |ref|)."""
    D, ref = np.asarray(D, dtype=complex), np.asarray(ref, dtype=complex)
    den = float(np.abs(ref).max())
    size = float(np.abs(D).max() / den) if size is None else float(size)
    beyond = size - eps_rel
    keys = set(registered.values())
    a = bool(registered) and all(k is not None and k in components for k in keys)
    used = sorted(k for k in keys if k is not None and k in components)
    R = D - sum((np.asarray(components[k], dtype=complex) for k in used), np.zeros_like(D))
    floor = eps_abs + eps_rel * np.abs(ref)
    with np.errstate(divide='ignore', invalid='ignore'):
        over = np.where(floor > 0, np.abs(R) / np.where(floor > 0, floor, 1.0),
                        np.where(np.abs(R) > 0, np.inf, 0.0))
    b = bool(registered) and bool(np.all(np.abs(R) <= floor))
    eff = {k: float(np.abs(np.asarray(components[k])).max() / den) for k in used}
    largest = max(eff.values(), default=0.0)
    c = largest >= 0.5 * beyond
    return {'size': size, 'beyond': beyond, 'a': a, 'b': b, 'c': c, 'ok': a and b and c,
            'residual_over_floor': float(over.max()), 'effects': eff, 'largest': largest}


def scalar_rule(size, eps_rel, registered, observable):
    """The rule on a scalar candidate (register header: 'a scalar
    candidate's component is its difference'): (a) every registering entry
    carries the component of that quantity (Lambda_c: LAMBDA, beta: BETA);
    (b) the residual is then 0; (c) the component, the size itself, is at
    least half of size - eps_rel."""
    want = SCALAR_COMPONENT.get(observable)
    a = bool(registered) and want is not None and all(k == want for k in registered.values())
    c = (size if a else 0.0) >= 0.5 * (size - eps_rel)
    return {'a': a, 'b': a, 'c': c, 'ok': a and c}


def linear_sum_rule(size, eps_rel, effects):
    """The SUPERSEDED rule (p5-r4; quoted verbatim in the register header):
    (a) every registering entry's effect is quantified; (b) the effects,
    summed linearly as band maxima of magnitudes, reach size - eps_rel; (c)
    the largest is at least half of it. Kept to show what it registered."""
    beyond = size - eps_rel
    vals = [v for v in effects.values() if v is not None]
    a = all(v is not None and v > 0 for v in effects.values())
    b = bool(effects) and sum(vals) >= beyond
    c = max(vals, default=0.0) >= 0.5 * beyond
    return {'beyond': beyond, 'a': a, 'b': b, 'c': c, 'ok': a and b and c}


def _synthetic_candidate():
    """Six band points, a reference whose magnitude dips at point 3, and an
    exact decomposition D = KF + DISP + U."""
    ref = np.array([1.0, 0.9 - 0.2j, 0.8j, 0.05, -0.7, 0.6 + 0.6j])
    kf = 0.004 * np.exp(1j * np.arange(6)) * np.abs(ref)
    disp = 0.009 * np.exp(-0.5j * np.arange(6)) * np.abs(ref)
    u = np.zeros(6, dtype=complex)
    return ref, {'KF': kf, 'DISP': disp, 'U': u}


def test_component_rule_exact_sum_and_the_pointwise_residual():
    """Components summing exactly: registering every one leaves R = 0. With
    U nonzero at one point only, registering KF and DISP leaves R = U there:
    |U| = 0.999 x the floor passes, 1.001 x fails -- at that point alone."""
    ref, X = _synthetic_candidate()
    eps = 2e-3
    D = X['KF'] + X['DISP'] + X['U']
    full = component_rule(D, ref, X, {'kf': 'KF', 'disp': 'DISP', 'u': 'U'}, eps)
    assert full['ok'] and full['residual_over_floor'] == 0.0
    for f, want in ((0.999, True), (1.001, False)):
        Xu = dict(X, U=np.where(np.arange(6) == 4, f * eps * np.abs(ref), 0.0) * (0.6 + 0.8j))
        Du = Xu['KF'] + Xu['DISP'] + Xu['U']
        r = component_rule(Du, ref, Xu, {'kf': 'KF', 'disp': 'DISP'}, eps)
        assert r['b'] is want and r['a'] and r['c']
        assert r['residual_over_floor'] == pytest.approx(f, rel=1e-12)
    # a component registered by two entries is counted once
    two = component_rule(D, ref, X, {'kf1': 'KF', 'kf2': 'KF', 'disp': 'DISP'}, eps)
    assert two['ok'] and two['residual_over_floor'] == 0.0


def test_component_rule_residual_is_pointwise_not_a_band_maximum():
    """A residual of 2 x the floor where |ref| dips (point 3, |ref| = 0.05)
    is still far below eps max|ref|: a band-maximum test would pass it, the
    rule (pointwise, eps_rel |ref(omega)|) does not."""
    ref, X = _synthetic_candidate()
    eps = 2e-3
    Xu = dict(X, U=np.where(np.arange(6) == 3, 2 * eps * np.abs(ref), 0.0) + 0j)
    D = Xu['KF'] + Xu['DISP'] + Xu['U']
    r = component_rule(D, ref, Xu, {'kf': 'KF', 'disp': 'DISP'}, eps)
    R = D - Xu['KF'] - Xu['DISP']
    assert np.abs(R).max() <= eps * np.abs(ref).max()          # band-maximum form: passes
    assert r['b'] is False and r['residual_over_floor'] == pytest.approx(2.0, rel=1e-12)


def test_component_rule_refuses_a_displacement_and_unnamed_dominance():
    """A configuration displacement (here the pooled-vs-own shape change) is
    no component of D: its entry fails (a) however large it is, and it does
    not reduce the residual; a parked entry (None) fails (a) as well. Three
    comparable components that sum exactly but none of which reaches half
    the size beyond the floor fail (c); no registering entry fails."""
    ref, X = _synthetic_candidate()
    eps = 2e-3
    D = X['KF'] + X['DISP']
    disp_only = component_rule(D, ref, X, {'disp': 'DISP', 'shapes': 'POOLED_SHAPES'}, eps)
    assert disp_only['a'] is False and disp_only['b'] is False
    assert component_rule(D, ref, X, {'kf': 'KF', 'disp': 'DISP', 'parked': None}, eps)['a'] \
        is False
    assert component_rule(D, ref, X, {}, eps)['ok'] is False
    third = [0.01 * np.exp(1j * k * np.arange(6)) * np.abs(ref) for k in (0, 2, 4)]
    X3 = {'KF': third[0], 'DISP': third[1], 'U': third[2]}
    D3 = sum(third)
    r = component_rule(D3, ref, X3, {'kf': 'KF', 'disp': 'DISP', 'u': 'U'}, eps)
    assert r['a'] and r['b'] and r['residual_over_floor'] <= 1e-12
    assert r['largest'] < 0.5 * r['beyond'] and r['c'] is False and r['ok'] is False
    # one dominant component: (c) holds
    X1 = {'KF': 0.03 * np.abs(ref) + 0j, 'DISP': 0.002 * np.abs(ref) + 0j}
    assert component_rule(X1['KF'] + X1['DISP'], ref, X1, {'k': 'KF', 'd': 'DISP'}, eps)['ok']


def test_superseded_linear_sum_rule_semantics():
    """The p5-r4 rule (quoted in the header): band maxima of magnitudes
    summed linearly against the size beyond the floor, the largest at least
    half; the header's R1 example (0.95 % + 0.24 % against 0.99 %)."""
    size = 0.0099 + 2e-3
    assert linear_sum_rule(size, 2e-3, {'emtd': 0.0095, 'kf': 0.0024})['ok']
    assert not linear_sum_rule(size, 2e-3, {'kf': 0.0024})['ok']
    assert not linear_sum_rule(size, 2e-3, {'emtd': 0.0095, 'bt': None})['ok']
    assert not linear_sum_rule(0.01 + 2e-3, 2e-3, {'x': 0.0045, 'y': 0.004, 'z': 0.0035})['ok']
    assert component_of('kernel-form-pk-mid') == 'KF'
    assert component_of('A-lambda-bias-ifp-scalar') == 'LAMBDA'
    assert component_of('r1-pooled-shapes') is None and component_of('binning-shape') is None


def test_triga_register_states_the_rule_and_both_cases_pin_it():
    """The committed register states the component-and-residual rule (a)-(c)
    and both changes after p5-r3 and p5-r4 (the previous rules quoted); both
    TRIGA cases pin the register file's own sha256; it loads with that pin;
    the kernel-form entries match both meshes and the pooled-shapes
    displacement is parked ({comparison: none}), which no P5 comparison
    ('<mesh>:<name>') matches."""
    text = REGISTER.read_text()
    head = ' '.join(text.split('\nname:')[0].replace('#', ' ').split())
    for phrase in ('exact additive decomposition into pointwise complex components',
                   'the residual R(omega) = D(omega) - the sum of the registered components '
                   'lies within the candidate\'s floor at every grid point',
                   'configuration displacement', 'at least half', 'max_rel_absmax - eps_rel',
                   'Changed after run p5-r4 (REV-3a48918-01)',
                   'Changed after run p5-r3 (REV-dccc277-01)', 'summed linearly'):
        assert phrase in head, phrase
    sha = hashlib.sha256(REGISTER.read_bytes()).hexdigest()
    for case in ('triga_p3_A.yaml', 'triga_p3_R1.yaml'):
        d = config.load_yaml(ROOT / 'configs' / 'tfm' / case)
        assert d['reporting']['register']['path'] == 'registers/triga_p3.yaml'
        assert d['reporting']['register']['sha256'] == sha
        assert d['reporting']['register']['require_registered'] is True
    reg = tfm.load_register(REGISTER, sha)
    ids = {e['id']: e for e in reg.entries}
    parked = [e for e in reg.entries if e['match'].get('comparison') == 'none']
    assert 'r1-pooled-shapes' in {e['id'] for e in parked}
    for e in parked:
        assert component_of(e['id']) is None or e['id'].startswith('mesh-beta')
        for comp in ('A:pk_tfm_own', 'R1:pk_ifp', 'R1:cross_mesh_A', 'A:pk_worth'):
            assert e['id'] not in reg.match({'comparison': comp, 'observable': 'births/nu',
                                            'band': '1e1..1e2'})
    for mesh in ('A', 'R1'):                  # the kernel form is registered on both meshes
        for band in ('1e1..1e2', '1e2..1e3', '1e3..1e4'):
            got = reg.match({'comparison': f'{mesh}:pk_tfm_own', 'observable': 'births/nu',
                             'band': band})
            assert any(component_of(i) == 'KF' for i in got), (mesh, band, got)
    assert all(e['owner'].strip() and e['next_experiment'].strip() for e in ids.values())


def register_entries(data):
    """What a register registers: (id, match block, status) of every entry
    (notes, hypotheses and owners aside)."""
    return [(e['id'], dict(e['match']), e.get('status', 'open')) for e in data['entries']]


# TFM-C P7c2 appended two entries to the committed register, before the P7c run of
# record (a49a391; the scalar entry's notes gained a post-results paragraph in
# c76c05d). The P5 records pinned the register of the P5 era, P5_REGISTER_SHA (the
# file at P5_ERA, the commit before P7c2): every P5 entry is the committed one.
P7C_ENTRIES = ('r1-lambda-vs-ifp-scalar', 'secondary-convention')
P5_ERA = '7d3d6f3'
P5_REGISTER_SHA = '6c27b3389f5ef1fc31fc88647c0f1e96b8bbde2eb78002f714ad3c136db2250a'


def p5_entries_of_the_committed_register():
    """register_entries of the committed register without the P7c2 entries,
    which are its last two, in that order (and nowhere else)."""
    ents = register_entries(config.load_yaml(REGISTER))
    assert [e[0] for e in ents[-2:]] == list(P7C_ENTRIES)
    assert not set(P7C_ENTRIES) & {e[0] for e in ents[:-2]}
    return ents[:-2]


def _same_entries_as_the_runs_register(run_dir):
    """The register a run pinned (its copy in the run's evidence/configs,
    matching the pin of both cases) registers exactly what the committed one
    does for P5: same entries, match blocks and statuses, the two P7c2
    entries appended after it aside (a later notes-only edit re-pins the
    register; the run's pin is history). Returns the run's pin."""
    copy = run_dir / 'evidence' / 'configs' / 'tfm' / 'registers' / 'triga_p3.yaml'
    pins = {json.loads((run_dir / m / 'manifest.json').read_text())['reporting']['register'][
        'register']['sha256'] for m in ('A', 'R1') if (run_dir / m / 'manifest.json').is_file()}
    assert len(pins) == 1
    pin = pins.pop()
    assert hashlib.sha256(copy.read_bytes()).hexdigest() == pin
    assert register_entries(config.load_yaml(copy)) == p5_entries_of_the_committed_register()
    return pin


# The register at P5_ERA is the first P5_ERA_REGISTER_LEN bytes of the committed file
# (git show 7d3d6f3:configs/tfm/registers/triga_p3.yaml | wc -c; TASK-20261130-01 P5: the
# stored length and P5_REGISTER_SHA stand in for the git blob).
P5_ERA_REGISTER_LEN = 35080


def test_p5_era_register_is_the_committed_one_without_the_p7c_entries():
    """The P5 records' register pin P5_REGISTER_SHA is the register at
    P5_ERA, a prefix of the committed file (P7c2 only appended: its first
    P5_ERA_REGISTER_LEN bytes have that sha256), whose entries, matches and
    statuses are the committed register's minus the two P7c2 entries."""
    p5_entries_of_the_committed_register()
    old = REGISTER.read_bytes()[:P5_ERA_REGISTER_LEN]
    assert hashlib.sha256(old).hexdigest() == P5_REGISTER_SHA
    assert register_entries(yaml.safe_load(old)) == p5_entries_of_the_committed_register()


def _run_dir(name):
    if REAL is None:
        return None
    d = REAL / '00runs' / 'tfm_c' / '2026-10-04' / name
    t = d / 'evidence' / 'attribution' / 'attribution_table.json'
    return d if (readable_file(t) and readable_file(d / 'A' / 'manifest.json')
                 and readable_file(d / 'R1' / 'manifest.json')) else None


R4 = _run_dir('p5-r4')
R5 = _run_dir('p5-r5')
real_r4 = pytest.mark.skipif(R4 is None, reason='TRIGA P5 run 00runs/tfm_c/2026-10-04/p5-r4 '
                                                '(with its attribution table) not present or '
                                                'unreadable')
real_r5 = pytest.mark.skipif(R5 is None, reason='TRIGA P5 run 00runs/tfm_c/2026-10-04/p5-r5 '
                                                '(with its attribution evidence) not present or '
                                                'unreadable')
BAND_EDGES = {'1e-2..1e-1': (1e-2, 1e-1), '1e-1..1e0': (1e-1, 1.0), '1e0..1e1': (1.0, 10.0),
              '1e1..1e2': (10.0, 100.0), '1e2..1e3': (100.0, 1e3), '1e3..1e4': (1e3, 1e4)}


def _r5_data():
    """Per mesh: the run's npz, manifest, resolved config and the evidence
    probe arrays (attribution_arrays_<mesh>.npz: K_exp, K_uni and their PK);
    the replica-mean fields on (births, production) x (nu, src) and the
    regional modes, and the per-replica PK parameters as recorded."""
    out = {}
    for m in ('A', 'R1'):
        z = dict(np.load(R5 / m / 'tfm_kernel.npz'))
        P = dict(np.load(R5 / 'evidence' / 'attribution' / f'attribution_arrays_{m}.npz'))
        man = json.loads((R5 / m / 'manifest.json').read_text())
        rc = json.loads((R5 / m / 'resolved_config.json').read_text())
        dets, modes = list(z['detector_ids']), list(z['mode_ids'])
        jd = [dets.index('births'), dets.index('production')]

        def sel(k, names, jd=jd, modes=modes):
            return k[:, jd][:, :, [modes.index(n) for n in names]]
        pkp = man['reporting']['pk']['parameters']
        par = {lab: [r['parameters']['operator'] for r in rows]
               for lab, rows in man['parameters'].items()}
        own = [(np.array(p['beta_by_family']), float(p['Lambda_c_s']),
                np.array(q['tfm_own']['decay_constants_per_s']))
               for p, q in zip(par['primary'], pkp)]
        ifp = [(np.array(q['ifp']['beta_by_family']), float(q['ifp']['Lambda_s']),
                np.array(q['ifp']['decay_constants_per_s'])) for q in pkp]
        K = z['K'].mean(axis=0)
        out[m] = dict(z=z, P=P, man=man, rc=rc, w=z['omega'], par=par, own=own, ifp=ifp,
                      Kpk=sel(K, ['nu', 'src']), Kreg=sel(K, ['nu_lower', 'nu_upper']),
                      Kexp=P['K_exp'], Kuni=P['K_uni'], sel=sel)
    return out


def _pk_field(w, beta_f, lam, Lambda):
    """The V0 forms on (births, production) x (nu, src): (omega, 2, 2)."""
    out = np.empty((w.size, 2, 2), dtype=complex)
    for j, det in enumerate(('births', 'production')):
        for i, kind in enumerate(('production_scaling', 'source')):
            out[:, j, i] = pk_v0(kind, det, w, beta_f, lam, Lambda)
    return out


def _r5_decompositions(data):
    """{(mesh, comparison): (D, ref, {component: X})} on the full grid,
    written here: pk_tfm_own D = K - PK_own = KF + DISP + U (KF = (K - PK) -
    (K_exp - PK_exp), DISP = (K_exp - PK_exp) - (K_uni - PK_uni), U = K_uni -
    PK_uni); pk_worth the same on the regional modes; pk_ifp D = K - PK_IFP,
    plus LAMBDA = mean_r[PK(beta_IFP, Lambda_c) - PK(beta_IFP, Lambda_IFP)] and
    BETA = mean_r[PK(beta_op, Lambda_c) - PK(beta_IFP, Lambda_c)] (each replica
    with its own decay constants); cross_mesh_A D = K_A - K_R1 = MESHREP +
    LAMBDA + BETA, MESHREP = (K_A - PK_A) - (K_R1 - PK_R1), LAMBDA =
    mean_r[PK(beta_R1, Lambda_A) - PK(beta_R1, Lambda_R1)], BETA =
    mean_r[PK(beta_A, Lambda_A) - PK(beta_R1, Lambda_A)]."""
    dec = {}
    for m, d in data.items():
        w, P, z = d['w'], d['P'], d['z']
        PK = z['pk_own_K'].mean(axis=0)
        E = d['Kpk'] - PK
        Eexp = d['Kexp'][:, :, [0, 3]] - P['PK_exp']
        Euni = d['Kuni'][:, :, [0, 3]] - P['PK_uni']
        X = {'KF': E - Eexp, 'DISP': Eexp - Euni, 'U': Euni}
        dec[(m, 'pk_tfm_own')] = (E, PK, X)
        lam_part = np.mean([_pk_field(w, bi, li, Lo) - _pk_field(w, bi, li, Li)
                            for (bo, Lo, lo), (bi, Li, li) in zip(d['own'], d['ifp'])], axis=0)
        beta_part = np.mean([_pk_field(w, bo, lo, Lo) - _pk_field(w, bi, li, Lo)
                             for (bo, Lo, lo), (bi, Li, li) in zip(d['own'], d['ifp'])], axis=0)
        PKi = z['pk_ifp_K'].mean(axis=0)
        dec[(m, 'pk_ifp')] = (d['Kpk'] - PKi, PKi, dict(X, LAMBDA=lam_part, BETA=beta_part))
        PKw = z['pk_worth_K'].mean(axis=0)
        Ew = d['Kreg'] - PKw
        Ewexp = d['Kexp'][:, :, [1, 2]] - P['PKw_exp']
        Ewuni = d['Kuni'][:, :, [1, 2]] - P['PKw_uni']
        dec[(m, 'pk_worth')] = (Ew, PKw, {'KF': Ew - Ewexp, 'DISP': Ewexp - Ewuni, 'U': Ewuni})
    dA, dR = data['A'], data['R1']
    w = dR['w']
    KA = dR['z']['cross_mesh_K'].mean(axis=0)
    PKA = dA['z']['pk_own_K'].mean(axis=0)
    PKR = dR['z']['pk_own_K'].mean(axis=0)
    lam_x = np.mean([_pk_field(w, bR, lR, LA) - _pk_field(w, bR, lR, LR)
                     for (bA, LA, lA), (bR, LR, lR) in zip(dA['own'], dR['own'])], axis=0)
    beta_x = np.mean([_pk_field(w, bA, lA, LA) - _pk_field(w, bR, lR, LA)
                      for (bA, LA, lA), (bR, LR, lR) in zip(dA['own'], dR['own'])], axis=0)
    dec[('R1', 'cross_mesh_A')] = (KA - dR['Kpk'], dR['Kpk'],
                                   {'MESHREP': (KA - PKA) - (dR['Kpk'] - PKR),
                                    'LAMBDA': lam_x, 'BETA': beta_x})
    return dec


@pytest.fixture(scope='module')
def r5():
    data = _r5_data()
    return data, _r5_decompositions(data)


@real_r5
def test_real_p5_r5_decomposition_inputs_are_the_run_arrays(r5):
    """The decomposition's inputs, checked against the run itself: my V0 PK
    forms on the recorded per-replica parameters and decay constants
    reproduce the npz PK(own) and PK(IFP) means; the probe's exponential
    TFM equals the run's exponential variant (replica mean) bitwise; its PK
    is the V0 form on the exponential variant's recorded parameters, and
    the uniform-mean operator keeps it (PK_uni = PK_exp); the replica
    labels of the two meshes pair seed by seed (the cross-mesh parts)."""
    data, _ = r5
    for m, d in data.items():
        w, z, P = d['w'], d['z'], d['P']
        assert np.array_equal(P['omega'], w)
        for which, key in (('own', 'pk_own_K'), ('ifp', 'pk_ifp_K')):
            mine = np.mean([_pk_field(w, b, lam, L) for b, L, lam in d[which]], axis=0)
            ref = z[key].mean(axis=0)
            assert np.abs(mine - ref).max() <= 1e-12 * np.abs(ref).max(), (m, which)
        kx = z['K_variant_exponential'].mean(axis=0)[:, [list(z['detector_ids']).index(x)
                                                        for x in ('births', 'production')]]
        assert np.array_equal(P['K_exp'], kx)
        lam = [np.array(q['tfm_own']['decay_constants_per_s'])
               for q in d['man']['reporting']['pk']['parameters']]
        pke = np.mean([_pk_field(w, np.array(p['beta_by_family']), lam_r, float(p['Lambda_c_s']))
                       for p, lam_r in zip(d['par']['exponential'], lam)], axis=0)
        assert np.abs(P['PK_exp'] - pke).max() <= 1e-12 * np.abs(pke).max(), m
        assert np.abs(P['PK_uni'] - P['PK_exp']).max() <= 1e-14 * np.abs(pke).max(), m
        assert np.abs(P['PKw_uni'] - P['PKw_exp']).max() <= 1e-14 * np.abs(P['PKw_exp']).max()
    seeds = [[r['label'].split(':')[1] for r in data[m]['man']['replicas']] for m in data]
    assert seeds[0] == seeds[1]


@real_r5
def test_real_p5_r5_every_candidate_passes_the_component_and_residual_rule(r5):
    """p5-r5 (the committed register): 33 + 41 = 74 candidates, none
    unregistered. Per candidate, recomputed here: the decomposition of its
    own discrepancy is exact (sum of the components = D to 1e-12 of max
    |ref|); its size max_band |D| / max_band |ref| is the recorded
    max_rel_absmax; the registering entries are the committed register's
    patterns (= the manifest's and the attribution table's); every one
    carries a component (a); the residual after the registered components
    lies within eps_rel |ref| at every point of the band (b); the largest
    registered component reaches half the size beyond the floor (c). The
    table's residual and component values agree with these."""
    data, dec = r5
    tab = json.loads((R5 / 'evidence' / 'attribution' / 'attribution_table.json').read_text())
    sha = hashlib.sha256(REGISTER.read_bytes()).hexdigest()
    # the run's pin is history (the register was re-pinned after notes-only edits);
    # the committed register must carry the same entries, matches and statuses
    run_pin = _same_entries_as_the_runs_register(R5)
    assert tab['register_sha256'] == run_pin
    reg = tfm.load_register(REGISTER, sha)
    rows = {(r['comparison'], r['observable'], r['band']): r for r in tab['rows']}
    for (m, comp), (D, ref, X) in dec.items():
        assert np.abs(D - sum(X.values())).max() <= 1e-12 * np.abs(ref).max(), (m, comp)
    n = 0
    for m, d in data.items():
        man, rc = d['man'], d['rc']
        rr = man['reporting']['register']
        assert rr['register']['sha256'] == run_pin and rr['unregistered'] == []
        assert rr['n_candidates'] == {'A': 33, 'R1': 41}[m]
        eps = {k: rc['reporting']['pk']['floor']['eps_rel']
               for k in ('pk_tfm_own', 'pk_ifp', 'pk_worth')}
        assert rc['reporting']['pk']['floor'].get('eps_abs', 0.0) == 0.0
        if 'cross_mesh' in rc['reporting']:
            eps['cross_mesh_A'] = rc['reporting']['cross_mesh']['floor']['eps_rel']
        for c in rr['candidates']:
            n += 1
            key = (c['comparison'], c['observable'], c['band'])
            mesh, comp = c['comparison'].split(':')
            got = reg.match(c)
            assert sorted(got) == sorted(c['registered_by']) == sorted(rows[key]['registered_by'])
            registered = {i: component_of(i) for i in got}
            if c['band'] == 'scalar':
                blk = man['reporting']['pk' if comp == 'pk_ifp' else 'cross_mesh']['scalars']
                size = abs(blk[c['observable']]['relative_difference'])
                want = SCALAR_COMPONENT[c['observable']]
                assert registered and set(registered.values()) == {want}, key   # (a), (b): R = 0
                assert size >= 0.5 * (size - eps[comp])                          # (c)
                continue
            det, mode = c['observable'].split('/')
            D, ref, X = dec[(mesh, comp)]
            j = ('births', 'production').index(det)
            i = (('nu_lower', 'nu_upper') if comp == 'pk_worth' else ('nu', 'src')).index(mode)
            lo, hi = BAND_EDGES[c['band']]
            msk = (d['w'] >= lo) & (d['w'] <= hi)
            Db, rb = D[msk, j, i], ref[msk, j, i]
            assert np.abs(Db).max() / np.abs(rb).max() == pytest.approx(c['max_rel_absmax'],
                                                                        rel=1e-9)
            r = component_rule(Db, rb, {k: x[msk, j, i] for k, x in X.items()}, registered,
                               eps[comp], size=c['max_rel_absmax'])
            assert r['ok'], (key, r)
            row = rows[key]
            assert r['residual_over_floor'] == pytest.approx(
                row['residual_pointwise_over_floor'], rel=1e-6, abs=1e-12)
            for eid, k in registered.items():
                assert row['component_effects'][eid] == pytest.approx(r['effects'][k], rel=1e-6)
    assert n == 74 == len(rows)


@real_r5
def test_real_p5_r5_old_rule_registered_r1_pk_without_the_kernel_form_new_rule_needs_it(r5):
    """The review finding (REV-3a48918-01) on the p5-r5 arrays, R1 TFM
    against its own PK (12 candidates): the superseded linear-sum rule is
    met by element mean-time dispersion plus the pooled-vs-own shape
    displacement max(|K_own - K|, |K_pooled - K|) (the p5-r4 registration,
    no kernel form); under the component-and-residual rule that registration
    fails: the displacement is no component (a), and dispersion alone
    leaves a residual 1.4-39 x the floor (b); with the kernel form
    registered the residual is within the floor (at most 0.51 of it)."""
    data, dec = r5
    d = data['R1']
    z = d['z']
    D, ref, X = dec[('R1', 'pk_tfm_own')]
    K = d['Kpk']
    own = d['sel'](z['K_variant_two_moment_own'].mean(axis=0), ['nu', 'src'])
    pooled = d['sel'](z['stats_K_pooled'], ['nu', 'src'])
    shapes = np.maximum(np.abs(own - K), np.abs(pooled - K))
    eps = d['rc']['reporting']['pk']['floor']['eps_rel']
    cands = [c for c in d['man']['reporting']['register']['candidates']
             if c['comparison'] == 'R1:pk_tfm_own']
    assert len(cands) == 12
    worst_without = []
    for c in cands:
        det, mode = c['observable'].split('/')
        j, i = ('births', 'production').index(det), ('nu', 'src').index(mode)
        lo, hi = BAND_EDGES[c['band']]
        msk = (d['w'] >= lo) & (d['w'] <= hi)
        den = np.abs(ref[msk, j, i]).max()
        met = {'element-mean-time-dispersion': np.abs(X['DISP'][msk, j, i]).max() / den,
               'r1-pooled-shapes': shapes[msk, j, i].max() / den}
        assert linear_sum_rule(c['max_rel_absmax'], eps, met)['ok'], c
        Xb = {k: x[msk, j, i] for k, x in X.items()}
        old = component_rule(D[msk, j, i], ref[msk, j, i], Xb,
                             {'element-mean-time-dispersion': 'DISP',
                              'r1-pooled-shapes': component_of('r1-pooled-shapes')}, eps)
        assert old['a'] is False and old['ok'] is False
        alone = component_rule(D[msk, j, i], ref[msk, j, i], Xb,
                               {'element-mean-time-dispersion': 'DISP'}, eps)
        assert alone['b'] is False
        worst_without.append(alone['residual_over_floor'])
        new = component_rule(D[msk, j, i], ref[msk, j, i], Xb,
                             {'kernel-form': 'KF', 'element-mean-time-dispersion': 'DISP'}, eps,
                             size=c['max_rel_absmax'])
        assert new['ok'] and new['residual_over_floor'] <= 0.51
    assert 1.3 < min(worst_without) and max(worst_without) < 40.0


@real_r5
@pytest.mark.parametrize('case', ['A', 'R1'])
def test_real_p5_r5_equals_p5_r4_gate_for_gate_and_array_for_array(case):
    """p5-r5 (the component-and-residual register) against p5-r4: the same
    gates with the same values and verdicts, every npz array bitwise equal
    except case_sha256 (the register pin) and source_sha256 (the package
    source after the master merge), physics_sha256 unchanged; the same 74
    candidates, registered by the new register."""
    if R4 is None:
        pytest.skip('p5-r4 not present')
    m4 = json.loads((R4 / case / 'manifest.json').read_text())
    m5 = json.loads((R5 / case / 'manifest.json').read_text())
    g4, g5 = m4['verification']['gates'], m5['verification']['gates']
    assert set(g4) == set(g5)
    for name in g4:
        assert (g5[name]['max'], g5[name]['pass']) == (g4[name]['max'], g4[name]['pass']), name
    assert m5['physics_sha256'] == m4['physics_sha256']
    z4, z5 = np.load(R4 / case / 'tfm_kernel.npz'), np.load(R5 / case / 'tfm_kernel.npz')
    assert set(z4.files) == set(z5.files)
    differ = sorted(k for k in z4.files if not (z4[k].dtype == z5[k].dtype
                                                and z4[k].shape == z5[k].shape
                                                and z4[k].tobytes() == z5[k].tobytes()))
    assert differ == ['case_sha256', 'source_sha256']
    keys = [[(c['comparison'], c['observable'], c['band']) for c in m['reporting']['register'][
        'candidates']] for m in (m4, m5)]
    assert keys[0] == keys[1]
    assert m5['reporting']['register']['register']['sha256'] == \
        _same_entries_as_the_runs_register(R5)


@real_r4
@pytest.mark.parametrize('case', ['A', 'R1'])
def test_real_p5_r4_v6_gates_and_arrays_equal_p5_r3(case):
    """p5-r4 (after the round-1 fixes) against p5-r3: the same gates with
    the same values and verdicts, every npz array bitwise equal except
    case_sha256 (the register pin and the resolved fixed_source.mesh) and
    source_sha256 (the package source); physics_sha256 unchanged; the
    assembled complex step recorded beside the split parts."""
    m3, d3 = _real(case)
    m4 = json.loads((R4 / case / 'manifest.json').read_text())
    g3, g4 = m3['verification']['gates'], m4['verification']['gates']
    assert set(g3) == set(g4)
    for name in g3:
        assert (g4[name]['max'], g4[name]['pass']) == (g3[name]['max'], g3[name]['pass']), name
    assert m4['physics_sha256'] == m3['physics_sha256']
    assert m4['case_sha256'] != m3['case_sha256']
    z3, z4 = np.load(d3 / 'tfm_kernel.npz'), np.load(R4 / case / 'tfm_kernel.npz')
    assert set(z3.files) == set(z4.files)
    differ = sorted(k for k in z3.files if not (z3[k].dtype == z4[k].dtype
                                                and z3[k].shape == z4[k].shape
                                                and z3[k].tobytes() == z4[k].tobytes()))
    assert differ == ['case_sha256', 'source_sha256']
    rc4 = json.loads((R4 / case / 'resolved_config.json').read_text())
    assert rc4['source']['fixed_source']['mesh'] == 'A'
    for lab, reps in m4['reporting']['identity'].items():
        for r, row in reps.items():
            res = row['residue']
            assert abs(res['assembled_minus_sum_of_parts_rel']) <= 1e-14, (lab, r)
            assert res['assembled_total_rel'] == pytest.approx(res['total_rel'], abs=1e-14)


# ============================== tools/tfm_c_attribution.py (REV-c06aea7-02)

TOOL_PATH = ROOT / 'tools' / 'tfm_c_attribution.py'


def _run_tool(*args, cwd=None):
    env = dict(_git_env(), PYTHONPATH=PYPATH)
    return subprocess.run([sys.executable, str(TOOL_PATH), *map(str, args)], cwd=cwd or ROOT,
                          env=env, capture_output=True, text=True, timeout=900)


def test_attribution_tool_help_and_invalid_input_exit_2(tmp_path):
    """--help (the tool and each subcommand) exits 0 and names the
    subcommands and their options; no subcommand, an unknown one, missing
    options, missing run directories, a manufactured case for decompose and
    an existing output each exit 2 (the tool's 'failed' message where it
    gets that far), and nothing is written."""
    r = _run_tool('--help')
    assert r.returncode == 0
    for word in ('decompose', 'table', 'born-type', 'append-only', 'exit 0'):
        assert word in r.stdout, word
    for sub, opts in (('decompose', ('--case', '--run', '--out-dir')),
                      ('table', ('--run-root', '--arrays', '--register', '--out-dir')),
                      ('born-type', ('--case-a', '--run-root', '--out-dir'))):
        r = _run_tool(sub, '--help')
        assert r.returncode == 0 and all(o in r.stdout for o in opts), sub
    assert _run_tool().returncode == 2
    assert _run_tool('bogus').returncode == 2
    assert _run_tool('table', '--run-root', tmp_path).returncode == 2
    out = tmp_path / 'table_out'
    r = _run_tool('table', '--run-root', tmp_path / 'none', '--arrays', tmp_path / 'none',
                  '--register', REGISTER, '--out-dir', out)
    assert r.returncode == 2 and 'tfm_c_attribution failed' in r.stderr
    assert not (out / 'attribution_table.json').exists()
    r = _run_tool('decompose', '--case', ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml',
                  '--run', tmp_path, '--out-dir', tmp_path / 'dec')
    assert r.returncode == 2 and 'needs an exports' in r.stderr
    assert not any((tmp_path / 'dec').glob('*.npz'))
    r = _run_tool('born-type', '--case-a', ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml',
                  '--run-root', tmp_path, '--out-dir', tmp_path / 'bt')
    assert r.returncode == 2 and 'tfm_c_attribution failed' in r.stderr
    # append-only: an existing output is refused
    (tmp_path / 'exists').mkdir()
    (tmp_path / 'exists' / 'attribution_table.json').write_text('{}')
    r = _run_tool('table', '--run-root', tmp_path, '--arrays', tmp_path, '--register', REGISTER,
                  '--out-dir', tmp_path / 'exists')
    assert r.returncode == 2
    assert (tmp_path / 'exists' / 'attribution_table.json').read_text() == '{}'


# the synthetic register of the round trip: entry ids name their components by the
# tool's (and the header's) prefixes; mixed on purpose, so that some candidates
# pass and some fail (a displacement entry, components left unregistered)
SYN_REGISTER = {'name': 'p5x_attribution', 'entries': [
    {'id': 'kernel-form-all', 'match': {'comparison': '*:pk_*', 'band': '1e*'}},
    {'id': 'element-mean-time-dispersion', 'match': {'comparison': '*:pk_*', 'band': '1e*'}},
    {'id': 'one-time-scale-structure', 'match': {'comparison': '*:pk_tfm_own'}},
    {'id': 'regional-higher-modes', 'match': {'comparison': 'R1:pk_worth'}},
    {'id': 'r1-lambda-vs-ifp', 'match': {'comparison': 'R1:pk_ifp', 'band': '1e*'}},
    {'id': 'beta-tfm-vs-ifp', 'match': {'comparison': 'R1:pk_ifp', 'band': '1e*'}},
    {'id': 'mesh-representation-of-flight-times', 'match': {'comparison': 'R1:cross_mesh_A'}},
    {'id': 'A-lambda-bias-cross-mesh', 'match': {'comparison': 'R1:cross_mesh_A',
                                                 'band': '1e*'}},
    {'id': 'r1-pooled-shapes', 'match': {'comparison': 'R1:pk_tfm_own', 'band': '1e3..1e4'}},
    {'id': 'A-lambda-bias-ifp-scalar', 'match': {'comparison': '*:pk_ifp',
                                                 'observable': 'Lambda_c', 'band': 'scalar'}},
    {'id': 'beta-tfm-vs-ifp-scalar', 'match': {'comparison': '*:pk_ifp', 'observable': 'beta',
                                               'band': 'scalar'}}]}


@pytest.fixture(scope='module')
def attr_rt(p5x, tmp_path_factory):
    """A synthetic decompose/table round trip: the mesh-A case (no cross
    mesh, as the TRIGA A case) and the R1 case (binding on A, cross mesh A
    binned) run by run_tfm into RUN_ROOT/A and RUN_ROOT/R1, decompose of
    both, table under SYN_REGISTER (pinned by both runs, not required: the
    runs exit 0 with unregistered candidates)."""
    tool = _load('_tfm_c_attribution_for_p5', TOOL_PATH)
    tmp = tmp_path_factory.mktemp('attr_rt')
    reg = tmp / 'register.yaml'
    entries = [dict(e, cause_hypothesis='synthetic', owner='test', next_experiment='none')
               for e in SYN_REGISTER['entries']]
    reg.write_text(yaml.safe_dump({'name': SYN_REGISTER['name'], 'entries': entries},
                                  sort_keys=False))
    pin = {'path': str(reg), 'sha256': hashlib.sha256(reg.read_bytes()).hexdigest(),
           'require_registered': False}
    expo = [{'id': 'exponential', 'kernel_policy': 'exponential', 'shape_source': 'own'}]
    common = {('variants',): expo, ('reporting', 'systematics'): [
        {'id': 'form', 'variants': ['exponential']}], ('reporting', 'register'): pin}
    case_a = p5x_case(p5x, tmp, name='attr_A', identity=False, edits={
        **common, ('reporting', 'cross_mesh'): _DEL, ('reporting', 'claim_rule'): _DEL})
    case_r = p5x_case(p5x, tmp, name='attr_R1', mesh='R1', fs_mesh='A', identity=False,
                      edits={
                          **common,
                          ('operator',): {'grouping': 'pooled', 'shape_source': 'pooled'},
                          ('regions',): [{'id': 'lo', 'bin_range': [0, 3]},
                                         {'id': 'hi', 'bin_range': [3, 6]}],
                          ('reporting', 'cross_mesh'): {
                              'id': 'A', 'mesh': 'A', 'modes': ['nu', 'src'],
                              'detectors': ['births', 'production'],
                              'operator': {'shape_source': 'pooled'},
                              'floor': {'eps_rel': 2.0e-2}}})
    root = tmp / 'runs'
    assert run_tfm.main([str(case_a), '--output-dir', str(root / 'A')]) == 0
    assert run_tfm.main([str(case_r), '--output-dir', str(root / 'R1')]) == 0
    arrays = tmp / 'arrays'
    for case, m in ((case_a, 'A'), (case_r, 'R1')):
        assert tool.main(['decompose', '--case', str(case), '--run', str(root / m),
                          '--out-dir', str(arrays)]) == 0
    code = tool.main(['table', '--run-root', str(root), '--arrays', str(arrays), '--register',
                      str(reg), '--out-dir', str(tmp / 'table')])
    return {'tool': tool, 'root': root, 'arrays': arrays, 'register': reg, 'code': code,
            'table': json.loads((tmp / 'table' / 'attribution_table.json').read_text()),
            'table_dir': tmp / 'table', 'cases': {'A': case_a, 'R1': case_r}}


def _rt_data(rt):
    """The round trip's inputs in the layout of _r5_data (runs, the tool's
    decompose arrays as the 'probe')."""
    out = {}
    for m in ('A', 'R1'):
        z = dict(np.load(rt['root'] / m / 'tfm_kernel.npz'))
        P = dict(np.load(rt['arrays'] / f'attribution_arrays_{m}.npz'))
        man = json.loads((rt['root'] / m / 'manifest.json').read_text())
        rc = json.loads((rt['root'] / m / 'resolved_config.json').read_text())
        dets, modes = list(z['detector_ids']), list(z['mode_ids'])
        jd = [dets.index('births'), dets.index('production')]

        def sel(k, names, jd=jd, modes=modes):
            return k[:, jd][:, :, [modes.index(n) for n in names]]
        pkp = man['reporting']['pk']['parameters']
        par = {lab: [r['parameters']['operator'] for r in rows]
               for lab, rows in man['parameters'].items()}
        own = [(np.array(p['beta_by_family']), float(p['Lambda_c_s']),
                np.array(q['tfm_own']['decay_constants_per_s']))
               for p, q in zip(par['primary'], pkp)]
        ifp = [(np.array(q['ifp']['beta_by_family']), float(q['ifp']['Lambda_s']),
                np.array(q['ifp']['decay_constants_per_s'])) for q in pkp]
        K = z['K'].mean(axis=0)
        out[m] = dict(z=z, P=P, man=man, rc=rc, w=z['omega'], par=par, own=own, ifp=ifp,
                      Kpk=sel(K, ['nu', 'src']), Kreg=sel(K, ['nu_lo', 'nu_hi']),
                      Kexp=P['K_exp'], Kuni=P['K_uni'], sel=sel)
    return out


def test_attribution_tool_decompose_outputs_on_synthetic_exports(attr_rt):
    """decompose, checked independently: its exponential TFM is the run's
    exponential variant (replica mean) to rounding; its PK is the V0 form on
    that variant's recorded parameters; the uniform-mean operator (every
    element mean = Lambda_c^op) keeps Lambda_c^op, so its PK equals the
    exponential one; the arrays lie on the run's omega grid; the manifest
    records each output's sha256, the run files and the exports pins; an
    existing output is refused (exit 2)."""
    rt = attr_rt
    data = _rt_data(rt)
    for m, d in data.items():
        P, z, w = d['P'], d['z'], d['w']
        assert np.array_equal(P['omega'], w)
        kx = d['sel'](z['K_variant_exponential'].mean(axis=0), ['nu', 'nu_lo', 'nu_hi', 'src'])
        assert np.abs(P['K_exp'] - kx).max() <= 1e-14 * np.abs(kx).max(), m
        lam = [np.array(q['tfm_own']['decay_constants_per_s'])
               for q in d['man']['reporting']['pk']['parameters']]
        pke = np.mean([_pk_field(w, np.array(p['beta_by_family']), lr, float(p['Lambda_c_s']))
                       for p, lr in zip(d['par']['exponential'], lam)], axis=0)
        assert np.abs(P['PK_exp'] - pke).max() <= 1e-12 * np.abs(pke).max(), m
        assert np.abs(P['PK_uni'] - P['PK_exp']).max() <= 1e-13 * np.abs(pke).max(), m
        assert np.abs(P['PKw_uni'] - P['PKw_exp']).max() <= 1e-13 * np.abs(P['PKw_exp']).max()
        # the uniform mean removes the element-mean-time dispersion: K_uni != K_exp
        assert np.abs(P['K_uni'] - P['K_exp']).max() > 1e-8 * np.abs(kx).max()
        man = json.loads((rt['arrays'] / f'decompose_{m}_manifest.json').read_text())
        for name in (f'attribution_arrays_{m}.npz', f'attribution_{m}.json'):
            assert man['outputs'][name] == hashlib.sha256(
                (rt['arrays'] / name).read_bytes()).hexdigest()
        assert man['inputs']['run']['files']['tfm_kernel.npz']['sha256'] == hashlib.sha256(
            (rt['root'] / m / 'tfm_kernel.npz').read_bytes()).hexdigest()
        loaded = config.load_tfm_case(rt['cases'][m])
        assert [e['npz_sha256_pin'] for e in man['inputs']['exports']] == [
            r['sha256'] for r in loaded['source']['replicas']]
        assert man['inputs']['case']['physics_sha256'] == loaded['physics_sha256']
    assert rt['tool'].main(['decompose', '--case', str(rt['cases']['A']), '--run',
                            str(rt['root'] / 'A'), '--out-dir', str(rt['arrays'])]) == 2


def test_attribution_tool_table_round_trip_exact_decomposition_and_verdicts(attr_rt):
    """table, checked independently on the round trip: every field
    candidate's decomposition (rebuilt here from the run npz, the decompose
    arrays and the V0 forms) is exact; the registering entries are the
    register's patterns; the verdicts (a), (b) and (c), the pointwise
    residual over the floor and the components' effects are those of the
    component-and-residual rule written here; the mixed register makes
    some candidates fail (the pooled-shapes displacement, unregistered
    components), so the table exits 1 and records all_ok false."""
    rt = attr_rt
    tab = rt['table']
    data = _rt_data(rt)
    dec = _r5_decompositions(data)
    for (m, comp), (D, ref, X) in dec.items():
        assert np.abs(D - sum(X.values())).max() <= 1e-12 * np.abs(ref).max(), (m, comp)
    assert tab['decomposition_exactness_max_rel'] <= 1e-12
    reg = tfm.register_from_dict(config.load_yaml(rt['register']))
    rows = {(r['comparison'], r['observable'], r['band']): r for r in tab['rows']}
    n_field = n_fail = 0
    for m, d in data.items():
        cands = d['man']['reporting']['register']['candidates']
        eps = {k: d['rc']['reporting']['pk']['floor']['eps_rel']
               for k in ('pk_tfm_own', 'pk_ifp', 'pk_worth')}
        if 'cross_mesh' in d['rc']['reporting']:
            eps['cross_mesh_A'] = d['rc']['reporting']['cross_mesh']['floor']['eps_rel']
        for c in cands:
            key = (c['comparison'], c['observable'], c['band'])
            row = rows[key]
            got = reg.match(c)
            assert row['registered_by'] == [e['id'] for e in SYN_REGISTER['entries']
                                            if e['id'] in got]
            if c['band'] == 'scalar':
                comp = c['comparison'].split(':')[1]
                blk = d['man']['reporting']['pk' if comp == 'pk_ifp' else 'cross_mesh']['scalars']
                size = abs(blk[c['observable']]['relative_difference'])
                r = scalar_rule(size, eps[comp], {e: component_of(e) for e in got},
                                c['observable'])
                assert (row['rule_a'], row['rule_b'], row['rule_c'], row['ok']) == (
                    r['a'], r['b'], r['c'], r['ok']), (key, row, r)
                if c['comparison'] == 'A:pk_ifp':
                    assert got == {'Lambda_c': ['A-lambda-bias-ifp-scalar'],
                                   'beta': ['beta-tfm-vs-ifp-scalar']}[c['observable']]
                    assert r['ok']
                continue
            n_field += 1
            mesh, comp = c['comparison'].split(':')
            det, mode = c['observable'].split('/')
            D, ref, X = dec[(mesh, comp)]
            j = ('births', 'production').index(det)
            i = (('nu_lo', 'nu_hi') if comp == 'pk_worth' else ('nu', 'src')).index(mode)
            lo, hi = BAND_EDGES[c['band']]
            msk = (d['w'] >= lo) & (d['w'] <= hi)
            r = component_rule(D[msk, j, i], ref[msk, j, i],
                               {k: x[msk, j, i] for k, x in X.items()},
                               {e: component_of(e) for e in got}, eps[comp],
                               size=c['max_rel_absmax'])
            assert (row['rule_a'], row['rule_b'], row['rule_c'], row['ok']) == (
                r['a'], r['b'], r['c'], r['ok']), (key, row, r)
            if r['a']:
                assert row['residual_pointwise_over_floor'] == pytest.approx(
                    r['residual_over_floor'], rel=1e-9, abs=1e-15)
            n_fail += not r['ok']
    assert n_field == tab['n_candidates'] - sum(1 for k in rows if k[2] == 'scalar')
    assert 0 < n_fail < n_field                         # the mixed register: both verdicts
    assert rt['code'] == 1 and tab['all_ok'] is False
    pooled = [r for k, r in rows.items() if 'r1-pooled-shapes' in r['registered_by']]
    assert pooled and all(r['rule_a'] is False for r in pooled)
    man = json.loads((rt['table_dir'] / 'table_manifest.json').read_text())
    assert man['outputs']['attribution_table.json'] == hashlib.sha256(
        (rt['table_dir'] / 'attribution_table.json').read_bytes()).hexdigest()
    assert man['all_ok'] is False and man['n_candidates'] == len(rows)
    sha = hashlib.sha256(rt['register'].read_bytes()).hexdigest()
    assert tab['register_sha256'] == sha and tab['register_matches_the_runs_pin'] is True
    assert tab['register_pinned_by_the_runs'] == {'A': sha, 'R1': sha}


TINY_EPS = 2e-3
TINY_REGISTER = {'name': 'tiny', 'entries': [
    {'id': 'kernel-form-x', 'match': {'comparison': 'A:pk_tfm_own', 'band': '1e2..1e3'}},
    {'id': 'element-mean-time-dispersion-x', 'match': {'comparison': 'A:pk_tfm_own',
                                                       'band': '1e2..1e3'}},
    {'id': 'one-time-scale-structure-x', 'match': {'comparison': 'A:pk_tfm_own',
                                                   'observable': 'production/nu'}},
    {'id': 'r1-pooled-shapes-x', 'match': {'comparison': 'A:pk_tfm_own',
                                           'observable': 'births/src'}},
    {'id': 'A-lambda-bias-ifp-scalar', 'match': {'comparison': 'A:pk_ifp',
                                                 'observable': 'Lambda_c', 'band': 'scalar'}},
    {'id': 'beta-tfm-vs-ifp-scalar', 'match': {'comparison': 'A:pk_ifp', 'observable': 'beta',
                                               'band': 'scalar'}}]}


def tiny_table_inputs(tmp):
    """Hand-made table inputs (two replicas, 13 frequencies, one precursor
    family) whose decomposition is set by construction on A:pk_tfm_own,
    band 1e2..1e3 (100, 316, 1000 rad/s; |PK| falls 6.1x there):
    births/nu   KF 1.5 %, DISP 0.5 %, U = 1.5 eps |ref| at 1000 rad/s only
                (registered KF, DISP): the residual is outside the floor at
                that point although max |R| < eps max |ref| -> (b) fails;
    production/nu  three equal components of 1 % (all registered): exact,
                but none reaches half the size beyond the floor -> (c) fails;
    births/src  KF 2 %, DISP 1 % (registered with the pooled-shapes
                displacement) -> (a) fails;
    production/src KF 2 %, DISP 0.5 % (registered KF, DISP) -> passes;
    scalars A:pk_ifp Lambda_c (2 %) and beta (1.5 %), each registered by its
    own scalar entry. PK(own) and PK(IFP) are the V0 forms of the recorded
    parameters, so the pk_ifp decomposition is exact too. Returns (run
    root, arrays dir, register path, {candidate key: (D, ref, components,
    registered)})."""
    from msrnoise.tfm.compare import PKParameters, pk_transfer
    tmp = Path(tmp)
    w = np.logspace(-2.0, 4.0, 13)
    lam = [0.08]
    own = {'beta_by_family': [0.0065], 'Lambda_c_s': 5.0e-5}
    ifp = {'beta_by_family': [0.0064], 'Lambda_s': 5.1e-5, 'decay_constants_per_s': lam}

    def pk(beta, L):
        par = PKParameters(beta, lam, L, 'tiny')
        out = np.empty((w.size, 2, 2), dtype=complex)
        for j, det in enumerate(('births', 'production')):
            for i, kind in enumerate(('production_scaling', 'source')):
                out[:, j, i] = pk_transfer(kind, det, w, par)
        return out
    PK = pk(own['beta_by_family'], own['Lambda_c_s'])
    PKi = pk(ifp['beta_by_family'], ifp['Lambda_s'])
    band = (w >= 100.0) & (w <= 1000.0)
    ph = np.exp(0.3j * np.arange(w.size))
    KF, DISP, U = (np.zeros((w.size, 2, 2), dtype=complex) for _ in range(3))
    a = np.abs(PK)
    KF[:, 0, 0], DISP[:, 0, 0] = 0.015 * a[:, 0, 0] * ph, 0.005 * a[:, 0, 0] * ph
    U[:, 0, 0] = np.where(w == 1000.0, 1.5 * TINY_EPS * a[:, 0, 0], 0.0) * 1j
    for X in (KF, DISP, U):
        X[:, 1, 0] = 0.01 * a[:, 1, 0]
    KF[:, 0, 1], DISP[:, 0, 1] = 0.02 * a[:, 0, 1] * ph, 0.01 * a[:, 0, 1] * ph
    KF[:, 1, 1], DISP[:, 1, 1] = 0.02 * a[:, 1, 1] * ph, 0.005 * a[:, 1, 1] * ph
    Kpk = PK + KF + DISP + U
    Kexp_pk, Kuni_pk = PK + DISP + U, PK + U               # PK_exp = PK_uni = PK
    PKw = 0.5 * PK
    Kreg = 0.5 * Kpk
    # (omega, det, 4 modes) in the order nu, nu_lo, nu_hi, src
    full = lambda pkp, reg: np.stack([pkp[:, :, 0], reg[:, :, 0], reg[:, :, 1], pkp[:, :, 1]],
                                     axis=2)               # noqa: E731
    root, arrays = tmp / 'runs', tmp / 'arrays'
    arrays.mkdir(parents=True)
    keys = {}
    mrel = lambda X, j, i: float(np.abs(X[band, j, i]).max() / np.abs(PK[band, j, i]).max())  # noqa: E731
    cands = []
    for (j, i, obs) in ((0, 0, 'births/nu'), (1, 0, 'production/nu'), (0, 1, 'births/src'),
                        (1, 1, 'production/src')):
        D = Kpk - PK
        cands.append({'comparison': 'A:pk_tfm_own', 'observable': obs, 'band': '1e2..1e3',
                      'max_rel_absmax': mrel(D, j, i), 'registered_by': []})
        keys[('A:pk_tfm_own', obs, '1e2..1e3')] = (
            D[band, j, i], PK[band, j, i],
            {'KF': KF[band, j, i], 'DISP': DISP[band, j, i], 'U': U[band, j, i]})
    cands += [{'comparison': 'A:pk_ifp', 'observable': 'Lambda_c', 'band': 'scalar',
               'registered_by': []},
              {'comparison': 'A:pk_ifp', 'observable': 'beta', 'band': 'scalar',
               'registered_by': []}]
    reg_path = tmp / 'register.yaml'
    reg_path.write_text(yaml.safe_dump({'name': 'tiny', 'entries': [
        dict(e, cause_hypothesis='t', owner='t', next_experiment='t')
        for e in TINY_REGISTER['entries']]}, sort_keys=False))
    reg_sha = hashlib.sha256(reg_path.read_bytes()).hexdigest()
    for m in ('A', 'R1'):
        d = root / m
        d.mkdir(parents=True)
        K = np.stack([full(Kpk, Kreg)] * 2)
        np.savez(d / 'tfm_kernel.npz', omega=w, K=K, detector_ids=np.array(['births', 'production']),
                 mode_ids=np.array(['nu', 'nu_lo', 'nu_hi', 'src']), pk_own_K=np.stack([PK] * 2),
                 pk_ifp_K=np.stack([PKi] * 2), pk_worth_K=np.stack([PKw] * 2),
                 cross_mesh_K=np.stack([Kpk] * 2))
        pkp = [{'tfm_own': {'decay_constants_per_s': lam}, 'ifp': ifp}] * 2
        man = {'operators': {'primary': {'per_replica': [{'parameters': {'operator': own}}] * 2}},
               'reporting': {'pk': {'parameters': pkp, 'modes': ['nu', 'src'],
                                    'scalars': {'Lambda_c': {'relative_difference': 0.02},
                                                'beta': {'relative_difference': -0.015}}},
                             'cross_mesh': {'scalars': {}},
                             'register': {'candidates': cands if m == 'A' else [],
                                          'register': {'sha256': reg_sha}}}}
        (d / 'manifest.json').write_text(json.dumps(man))
        rc = {'reporting': {'pk': {'floor': {'eps_rel': TINY_EPS}}}}
        if m == 'R1':
            rc['reporting']['cross_mesh'] = {'floor': {'eps_rel': 2e-2}}
        (d / 'resolved_config.json').write_text(json.dumps(rc))
        np.savez(arrays / f'attribution_arrays_{m}.npz', omega=w,
                 K_exp=full(Kexp_pk, 0.5 * Kexp_pk), K_uni=full(Kuni_pk, 0.5 * Kuni_pk),
                 PK_exp=PK, PK_uni=PK, PKw_exp=PKw, PKw_uni=PKw)
        (arrays / f'attribution_{m}.json').write_text(json.dumps(
            {'mode_ids': ['nu', 'nu_lo', 'nu_hi', 'src'], 'detector_ids': ['births', 'production']}))
    return root, arrays, reg_path, keys


@pytest.fixture(scope='module')
def tiny_table(tmp_path_factory):
    tool = _load('_tfm_c_attribution_tiny', TOOL_PATH)
    tmp = tmp_path_factory.mktemp('tiny_table')
    root, arrays, reg, keys = tiny_table_inputs(tmp)
    code = tool.main(['table', '--run-root', str(root), '--arrays', str(arrays), '--register',
                      str(reg), '--out-dir', str(tmp / 'out')])
    tab = json.loads((tmp / 'out' / 'attribution_table.json').read_text())
    return {'code': code, 'tab': tab, 'keys': keys, 'register': reg,
            'rows': {(r['comparison'], r['observable'], r['band']): r for r in tab['rows']}}


def test_attribution_tool_table_verdicts_on_a_constructed_decomposition(tiny_table):
    """The table on hand-made inputs with known components: the pointwise
    residual case fails (b) although its band-maximum residual is inside
    eps max |ref|; three comparable components fail (c) although they sum
    past half the size; the displacement entry fails (a); the clean case
    passes; each scalar (Lambda_c 2 %, beta 1.5 %) registered by its own
    quantity's entry carries its difference and passes. Every verdict is
    derived here from the constructed components (3 of the 6 pass); the
    registering entries follow the patterns; the decomposition is exact;
    the table exits 1."""
    tt = tiny_table
    rows = tt['rows']
    reg = tfm.register_from_dict(config.load_yaml(tt['register']))
    mine = {}
    for obs, size in (('Lambda_c', 0.02), ('beta', 0.015)):
        key = ('A:pk_ifp', obs, 'scalar')
        got = reg.match({'comparison': key[0], 'observable': obs, 'band': 'scalar'})
        assert rows[key]['registered_by'] == got and len(got) == 1
        r = scalar_rule(size, TINY_EPS, {e: component_of(e) for e in got}, obs)
        assert r['ok'], (obs, r)
        assert (rows[key]['rule_a'], rows[key]['rule_b'], rows[key]['rule_c'],
                rows[key]['ok']) == (r['a'], r['b'], r['c'], r['ok']), (obs, rows[key])
        assert rows[key]['size'] == pytest.approx(size, rel=1e-15)
        mine[key] = r['ok']
    want = {'births/nu': (True, False, True), 'production/nu': (True, True, False),
            'births/src': (False, True, True), 'production/src': (True, True, True)}
    for (comp, obs, band), (D, ref, X) in tt['keys'].items():
        row = rows[(comp, obs, band)]
        got = reg.match({'comparison': comp, 'observable': obs, 'band': band})
        assert row['registered_by'] == got
        r = component_rule(D, ref, X, {e: component_of(e) for e in got}, TINY_EPS,
                           size=row['size'])
        assert (r['a'], r['b'], r['c']) == want[obs], (obs, r)
        assert (row['rule_a'], row['rule_b'], row['rule_c'], row['ok']) == (
            r['a'], r['b'], r['c'], r['ok']), (obs, row)
        if r['a']:                     # (residuals over the floor: 1 = at the floor)
            assert row['residual_pointwise_over_floor'] == pytest.approx(
                r['residual_over_floor'], rel=1e-9, abs=1e-9)
        mine[(comp, obs, band)] = r['ok']
    assert set(mine) == set(rows)
    # the pointwise case: max |R| / max |ref| is inside the floor, |R| / floor is 1.5
    D, ref, X = tt['keys'][('A:pk_tfm_own', 'births/nu', '1e2..1e3')]
    R = D - X['KF'] - X['DISP']
    assert np.abs(R).max() / np.abs(ref).max() < TINY_EPS
    assert rows[('A:pk_tfm_own', 'births/nu', '1e2..1e3')][
        'residual_pointwise_over_floor'] == pytest.approx(1.5, rel=1e-9)
    # the dominance case: the components sum past half the size, none reaches it
    row = rows[('A:pk_tfm_own', 'production/nu', '1e2..1e3')]
    eff = list(row['component_effects'].values())
    assert sum(eff) >= 0.5 * row['size_beyond_floor'] > max(eff)
    assert tt['tab']['decomposition_exactness_max_rel'] <= 1e-14
    n_ok = sum(mine.values())
    assert n_ok == 3 and tt['tab']['n_ok'] == n_ok and tt['tab']['n_candidates'] == len(mine)
    assert tt['code'] == 1 and tt['tab']['all_ok'] is False


def test_attribution_tool_beta_scalar_carries_its_difference(tiny_table):
    """A beta scalar candidate registered by the beta entry carries its
    difference as its component, as the register header states (fixed in
    bfeac74; it was refused before): (a), (b) and (c) hold, the component
    effect is the scalar's size; a Lambda entry does not carry it."""
    row = tiny_table['rows'][('A:pk_ifp', 'beta', 'scalar')]
    assert row['registered_by'] == ['beta-tfm-vs-ifp-scalar']
    assert (row['rule_a'], row['rule_b'], row['rule_c'], row['ok']) == (True, True, True, True)
    assert row['component_effects'] == {'beta-tfm-vs-ifp-scalar': pytest.approx(0.015)}
    assert not scalar_rule(0.015, TINY_EPS, {'A-lambda-bias-ifp-scalar': 'LAMBDA'}, 'beta')['a']


@real_r5
def test_real_attribution_tool_reproduces_the_p5_r5_evidence():
    """attribution-p5-r5 (the tool on the p5-r5 runs): its decompose arrays
    equal the p5-r5 evidence arrays bitwise (same keys, every key), its
    table equals the evidence table row for row in every field, 74/74 pass,
    under the P5-era register P5_REGISTER_SHA (whose entries are the runs'
    pin's and the committed register's P5 entries); the decompose manifests
    record the cases' export pins; the born-type bound
    and its effects are the evidence's, and the estimate is recomputed from
    its recorded constants."""
    out = REAL / '00runs' / 'tfm_c' / '2026-10-05' / 'attribution-p5-r5'
    if not readable_file(out / 'attribution_table.json'):
        pytest.skip('00runs/tfm_c/2026-10-05/attribution-p5-r5 not present or unreadable')
    ev = R5 / 'evidence' / 'attribution'
    for m in ('A', 'R1'):
        a, b = np.load(out / f'attribution_arrays_{m}.npz'), np.load(ev / f'attribution_arrays_{m}.npz')
        assert set(a.files) == set(b.files)
        for k in a.files:
            assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
            assert a[k].tobytes() == b[k].tobytes(), (m, k)
        man = json.loads((out / f'decompose_{m}_manifest.json').read_text())
        case = config.load_tfm_case(ROOT / 'configs' / 'tfm' / f'triga_p3_{m}.yaml')
        assert [e['npz_sha256_pin'] for e in man['inputs']['exports']] == [
            r['sha256'] for r in case['source']['replicas']]
    t_new = json.loads((out / 'attribution_table.json').read_text())
    t_ev = json.loads((ev / 'attribution_table.json').read_text())
    assert t_new['rows'] == t_ev['rows']
    assert (t_new['n_candidates'], t_new['n_ok'], t_new['all_ok']) == (74, 74, True)
    assert t_new['register_sha256'] == P5_REGISTER_SHA       # the P5-era register (history)
    pin = _same_entries_as_the_runs_register(R5)
    assert t_new['register_pinned_by_the_runs'] == {'A': pin, 'R1': pin}
    assert t_new['decomposition_exactness_max_rel'] <= 1e-15
    # born-type: the bound 0.0065 x 1.08 x 6e-5 s (register notes) and its effects as
    # in the evidence; the estimate = share x importance x (prompt-born minus the
    # family-weighted delayed-born absorption time) from its recorded constants; it
    # moves from the evidence only by the delayed-born share now taken from the data
    # (the evidence used the rounded 0.00646 with the same importance and time)
    bn = json.loads((out / 'born_type_closed_loop.json').read_text())
    be = json.loads((ev / 'born_type_closed_loop.json').read_text())
    assert bn['delta_bound_s'] == pytest.approx(0.0065 * 1.08 * 6e-5, rel=1e-15)
    assert bn['delta_bound_s'] == be['delta_bound_s']
    assert (bn['A_bound'], bn['R1_bound']) == (be['A_bound'], be['R1_bound'])
    k = bn['constants']
    T = np.asarray(k['absorption_time_by_type_s'])
    dt = T[0] - float(np.sum(np.asarray(k['family_fractions']) * T[1:]))
    assert k['prompt_minus_delayed_born_absorption_time_s'] == pytest.approx(dt, rel=1e-12)
    est = k['delayed_born_birth_share'] * k['importance_ratio'] * dt
    assert bn['delta_estimate_s'] == pytest.approx(est, rel=1e-12)
    assert bn['delta_estimate_s'] / be['delta_estimate_s'] == pytest.approx(
        k['delayed_born_birth_share'] / 0.00646, rel=1e-9)


# tools/tfm_c_attribution.py sha256 recorded by the table manifests (history pins):
# table2 ran the tool of bfeac74..ad3c8ef (the beta-scalar fix), table3 the tool of
# 53b2669 (TFM-C P6b: the replica pool imported by its public name ReplicaPool)
TABLE2_TOOL = ('e54a3c29f62079c1090c400a117f200676cf08be0608f93bdb6000f71d9f7ed7', 'ad3c8ef')
TABLE3_TOOL = ('7f4edef964fe7158ba73ebe193c56ac2aa97a9a5e9631a535777828e199e43a3', '53b2669')


def _tool_at(commit):
    """tools/tfm_c_attribution.py at a commit (bytes; None without git history)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'show', f'{commit}:tools/tfm_c_attribution.py'],
                           capture_output=True, timeout=60, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


@real_r5
def test_real_attribution_table2_with_the_fixed_tool_equals_the_first_table():
    """attribution-p5-r5-table2 (the table rerun by the tool after the scalar
    fix, on the same decompose arrays and register): row for row equal to
    attribution-p5-r5 in every field (no p5-r5 candidate is a beta scalar),
    74/74; its manifest records the tool sha256 of that fix (history pin; the
    tool of ad3c8ef when git history is available) and the P5-era
    register's (P5_REGISTER_SHA)."""
    base = REAL / '00runs' / 'tfm_c' / '2026-10-05'
    t2, t1 = base / 'attribution-p5-r5-table2', base / 'attribution-p5-r5'
    if not (readable_file(t2 / 'attribution_table.json')
            and readable_file(t1 / 'attribution_table.json')):
        pytest.skip('00runs/tfm_c/2026-10-05/attribution-p5-r5{,-table2} not present or '
                    'unreadable')
    a = json.loads((t2 / 'attribution_table.json').read_text())
    b = json.loads((t1 / 'attribution_table.json').read_text())
    assert a['rows'] == b['rows']
    assert (a['n_candidates'], a['n_ok'], a['all_ok']) == (74, 74, True)
    assert not any(r['band'] == 'scalar' and r['observable'] == 'beta' for r in a['rows'])
    man = json.loads((t2 / 'table_manifest.json').read_text())
    assert man['tool']['sha256_at_import'] == TABLE2_TOOL[0]
    src = _tool_at(TABLE2_TOOL[1])
    if src is not None:
        assert hashlib.sha256(src).hexdigest() == TABLE2_TOOL[0]
    assert man['inputs']['register']['sha256'] == P5_REGISTER_SHA      # (history)
    for name, sha in man['inputs']['arrays'].items():
        if name.startswith('attribution_arrays_') or name in ('attribution_A.json',
                                                               'attribution_R1.json'):
            assert sha == hashlib.sha256((t1 / name).read_bytes()).hexdigest(), name


@real_r5
def test_real_attribution_table3_after_the_replica_pool_rename_equals_table2():
    """attribution-p5-r5-table3 (the table rerun after TFM-C P6b made the
    replica pool public, REV-502693c-01): its attribution_table.json is
    table2's byte for byte (74/74, every row), its manifest differs from
    table2's only in argv, code, time and tool, and records the P6b tool
    sha256 (history pin; the tool of 53b2669 when git history is available),
    the P5-era register (P5_REGISTER_SHA) and the same decompose arrays;
    between the two
    tool versions only the ReplicaPool import lines changed."""
    base = REAL / '00runs' / 'tfm_c' / '2026-10-05'
    t3, t2 = base / 'attribution-p5-r5-table3', base / 'attribution-p5-r5-table2'
    if not (readable_file(t3 / 'table_manifest.json')
            and readable_file(t2 / 'table_manifest.json')):
        pytest.skip('00runs/tfm_c/2026-10-05/attribution-p5-r5-table{2,3} not present or '
                    'unreadable')
    assert (t3 / 'attribution_table.json').read_bytes() == \
        (t2 / 'attribution_table.json').read_bytes()
    a = json.loads((t3 / 'attribution_table.json').read_text())
    assert (a['n_candidates'], a['n_ok'], a['all_ok']) == (74, 74, True)
    m3 = json.loads((t3 / 'table_manifest.json').read_text())
    m2 = json.loads((t2 / 'table_manifest.json').read_text())
    assert {k for k in set(m2) | set(m3) if m2.get(k) != m3.get(k)} == \
        {'argv', 'code', 'generated_utc', 'tool'}
    assert m3['argv'][-1].endswith('attribution-p5-r5-table3')
    assert m3['argv'][:-1] == m2['argv'][:-1]
    assert m3['tool']['sha256_at_import'] == TABLE3_TOOL[0] != TABLE2_TOOL[0]
    assert m3['tool']['tfm_provenance_sha256'] == m2['tool']['tfm_provenance_sha256']
    assert m3['outputs'] == m2['outputs']
    assert m3['outputs']['attribution_table.json'] == hashlib.sha256(
        (t3 / 'attribution_table.json').read_bytes()).hexdigest()
    assert m3['inputs']['register']['sha256'] == P5_REGISTER_SHA       # (history)
    new, old = _tool_at(TABLE3_TOOL[1]), _tool_at(TABLE2_TOOL[1])
    if new is None or old is None:
        return
    assert hashlib.sha256(new).hexdigest() == TABLE3_TOOL[0]
    import difflib
    changed = [ln for ln in difflib.unified_diff(old.decode().splitlines(),
                                                 new.decode().splitlines(), lineterm='', n=0)
               if ln[:1] in '+-' and not ln.startswith(('+++', '---'))]
    assert len(changed) == 4 and all('Pool' in ln for ln in changed), changed


@real_r5
def test_real_p5_r6_a_equals_p5_r5_a_except_the_case_hash():
    """p5-r6/A (case A rerun under the re-pinned register): every npz array
    bitwise equal to p5-r5/A except case_sha256, the same gates, values and
    verdicts, physics_sha256 unchanged, the same candidates and registering
    entries, and the P5-era register's sha256 (P5_REGISTER_SHA) as its pin."""
    d6 = REAL / '00runs' / 'tfm_c' / '2026-10-05' / 'p5-r6' / 'A'
    if not readable_file(d6 / 'manifest.json'):
        pytest.skip('00runs/tfm_c/2026-10-05/p5-r6/A not present or unreadable')
    m5 = json.loads((R5 / 'A' / 'manifest.json').read_text())
    m6 = json.loads((d6 / 'manifest.json').read_text())
    z5, z6 = np.load(R5 / 'A' / 'tfm_kernel.npz'), np.load(d6 / 'tfm_kernel.npz')
    assert set(z5.files) == set(z6.files)
    differ = sorted(k for k in z5.files if not (z5[k].dtype == z6[k].dtype
                                                and z5[k].shape == z6[k].shape
                                                and z5[k].tobytes() == z6[k].tobytes()))
    assert differ == ['case_sha256']
    g5, g6 = m5['verification']['gates'], m6['verification']['gates']
    assert set(g5) == set(g6)
    for name in g5:
        assert (g6[name]['max'], g6[name]['pass']) == (g5[name]['max'], g5[name]['pass']), name
    assert m6['verification_passed'] is True and m6['physics_sha256'] == m5['physics_sha256']
    c5, c6 = (m['reporting']['register']['candidates'] for m in (m5, m6))
    assert [(c['comparison'], c['observable'], c['band'], c['registered_by']) for c in c5] == \
        [(c['comparison'], c['observable'], c['band'], c['registered_by']) for c in c6]
    assert m6['reporting']['register']['register']['sha256'] == P5_REGISTER_SHA   # (history)
