"""TFM-C P6b (TASK-20261002-02): the V7/V8 gates scored on the P6a OpenMC
multigroup runs (tools/tfm_c.py mg-gates), the Holm-Sidak step-down of a
gate family (msrnoise.tfm.compare), the one-speed reflecting-slab series TFM
(msrnoise.tfm.SlabSeriesTFM) and the public replica pool
(msrnoise.tfm.ReplicaPool). Every expected value is derived here, never read
back from the code under test.

Holm-Sidak (owner decision 2026-10-05: one family per gate, step-down):

* compare.holm_sidak against a textbook implementation written below (Holm
  1979 step-down with Sidak per-step levels 1 - (1 - alpha)^(1/(n - i + 1)),
  stop at the first acceptance; adjusted p-values max_{j <= i} 1 - (1 -
  p_(j))^(n - j + 1)) on hand-derived 5-test sets (the step-down rejecting
  more than the single step, stopping before a later p below its own level,
  a first-step failure that a step-up procedure would turn into 5
  rejections) and 400 random sets (family larger than the tests included);
  the gate verdict ("nothing rejected") is the single-step Sidak verdict on
  every set and the step-down rejects a superset; the family-wise rate
  under the null is 1 % (Monte Carlo, 40000 sets of 26 uniform p-values);
  refusals.
* hotelling_band(procedure='holm_sidak') on replicas built with a known
  Hotelling T2 at every point (R = 10 replicas whose (Re, Im) sample
  covariance is L L^T exactly and whose mean offset is sqrt(T2/R) L u): the
  T2 and the F-reference p-value (1 + T2/9)^-4 (closed form of F(2, 8));
  the step critical values from the closed form (R - 1)(alpha^(-2/(R-2)) -
  1) of the one-sample p = 2 Hotelling critical value; step-down
  rejections, the first point not rejected, the adjusted p-values, the
  per-observable family scope, a grid that lacks gate omegas (the nominal
  13 m family is kept), a degenerate point; the family false-fail record;
  the default 'sidak' record equal key by key (arrays bitwise, the family
  record byte for byte) to the parent ad3c8ef compare.py (git; skipped
  without history).

O1 (owner 2026-10-05: replica-scatter se, thresholds mapped to t(9)): the
t(9) quantiles of the normal two-sided tails at 3.3 and 5 (4.8051, 12.422)
from the regularized incomplete beta function and a root solve; the rule as
applied by tools/tfm_c.py _moment_sets, driven with stand-in replicas whose
z (replica se) is constructed exactly: share at the 1 % limit and above it,
none above 12.4, elements excluded at relative se >= 10 %, the elements
between the rounded and the exact threshold, the series tail check on the
O1 elements only; a constructed set that passes under t(9) and fails under
the normal thresholds, and one whose understated batch std would fail.

SlabSeriesTFM against closed forms derived here: the diffusion Green's
function of the reflecting slab, cosh(k x<) cosh(k (L - x>)) / (D k sinh(k
L)), integrated over bins in closed form, gives the element transfer P(s)
at complex s and, by Cauchy integrals in sigma_a (s/v enters as sigma_a
does), the moments M1 = -(1/v) dM0/dsigma_a and M2 = (1/v^2) d2M0/dsigma_a2;
the same Green's function at sigma_a (1 - N(s)) + s/v gives the continuous
response of the nu and source modes (births = N(s) (production) + source
births). Also: column sums k [1, T, 2 T^2] (no leakage), reciprocity, the
one-bin infinite medium, the born-type arrays, the exact field ratio and its
cancellation-free complement, the operators ('exact' and 'two_moment')
against an independent mesh TFM (z = (N/k) P z + q with my own H2 / gamma
two-moment kernels), the births identity converging like 1/N^3 (diffusion)
and 1/N^2 (transport) while the indicator series converges like 1/N, the
TFM mesh-term order, refusals.

ReplicaPool: the public name is the pre-P6b _Pool, its pooled inputs are
the replica means computed here, mixed kinds refuse; the attribution tool's
table regenerated with the renamed import (attribution-p5-r5-table3) is the
P5 table (tests/test_tfm_c_p5.py).

tools/tfm_c.py mg-gates: --help, argparse and invalid-execution exits 2
(existing outputs, config sha mismatch, not a production record, campaign
mismatch, deck constants, a non-V7/V8 material, fewer than 10 replicas, a
missing export, a V7 campaign without its meshes) with nothing written; on a
synthetic 10-replica campaign the exit-0 / exit-1 mapping, the outputs and
the manifest (written last, output sha256, inputs).

Real data (skipped when absent; never committed): the records of the
committed scoring, p6b-r3 (7560c60, TASK-20261011-01 H1b), pinned: every
gate value and verdict, the gate_summary with V8.field_fv as an identity of
V8.field_series_tfm (REV-1c8c250-01), the runs' exit 0, the tool sha as
history; p6b-r2 (3f9537f) as history, reproduced by p6b-r3 bitwise except
the four V8 values uniform_bound_at_N_max, which follow the transport
tail-bound constant of H1b (REV-ab2cb97-01: p6b-r2's are the formula with
the old g of slab_mode_green's grid maximum, p6b-r3's with the decimal
reference g); p6b-r1 (53b2669, V8.field_fv then a gate) as history, every
array bitwise equal in p6b-r2. Recomputed independently from the P6a
exports and the stored replica fields: V7 beta_hat/lambda_hat (track
length; the collision ratio would fail 1e-12), the five scalars and their
t, the B1 field T2 against my own g_uniform_1g; V8 element moments from
the raw npz against my own transport series (O1 counts), the series-TFM
reference from my own two-moment mesh TFM, the FV response from the
msrnoise FV solver, the continuous diffusion
response from the closed form, the informativeness ratios, the telescoping
of the FV prediction, both T2 fields, and the FV evidence (the X20/X50
ratio of X_D - FV, from the record arrays and from my own X_D and FV). A V7
rerun reproduces the record's gates and reports; V8 is scored in the default
suite with fewer series modes (gates, identity, informativeness, FV
evidence, decomposition against the record; REV-f93b722-01) and once with a
constructed broken identity (exit 2); the full V8 rerun with
MSRNOISE_P6B_RERUN_V8=1.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from scipy import optimize, special

from msrnoise import analytical as A
from msrnoise import tfm
from msrnoise.mesh import Mesh1D
from msrnoise.operators import noise_block
from msrnoise.perturbations import fission_forcing
from msrnoise.tfm import compare as C
from msrnoise.tfm import uncertainty as U

from path_probe import readable_file

# TASK-20261013-01 P7.3/F10: reviewed kernel-aware member (kernel/targeted tiers).
pytestmark = pytest.mark.kernel_sensitive

# P3a.2 margin record (TASK-20261024-02 P3a; additive only): at every
# assertion comparing a computed float with a tolerance, threshold or pinned
# value, the test records record_property('margin:<test>:<k>', value) and
# record_property('limit:<test>:<k>', limit). k numbers the in-scope
# assertion sites of the test function in source order from 1 (np.testing
# and np.allclose calls count as sites); value is the compared quantity as
# a Python float (worst over the test's own loop); limit is the constant
# compared with (a literal, module constant or pinned table entry); where
# the assertion compares against a computed bound err <= tol*scale, value
# = err/scale and limit = tol. Exact == checks against a loop-varying pin
# record the worst relative deviation with limit 0.0 (reported, never
# judged). Exact == checks against stored structure (counts, flags, sha,
# dicts) are not sites; == against a pinned table entry (REC_*, CK) is. No
# assertion, constant, parametrize, skip/skipif or fixture-scope line
# changes. test_real_p6b_r2_is_history_reproduced_by_r3 is also called
# directly by tests/test_path_probe.py::_f_p6b, so it takes no fixture
# parameter: its pairs are queued by _p3a_rec and flushed onto the test
# node by the autouse fixture _p3a_flush_margin_properties (both added;
# request.node.user_properties becomes junit properties exactly like the
# record_property fixture does).

_P3A_PROPS: list = []


def _p3a_rec(name: str, value: float) -> None:
    """Queue one P3a.2 margin/limit pair for the autouse fixture (added)."""
    _P3A_PROPS.append((name, float(value)))


@pytest.fixture(autouse=True)
def _p3a_flush_margin_properties(request):
    """Flush the queued P3a.2 pairs onto the test node (added)."""
    _P3A_PROPS.clear()
    yield
    for _p3a_name, _p3a_value in _P3A_PROPS:
        request.node.user_properties.append((_p3a_name, _p3a_value))
    _P3A_PROPS.clear()

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load('_tfm_c_for_p6b', ROOT / 'tools' / 'tfm_c.py')
P6 = _load('_tfm_c_p6_helpers_for_p6b', ROOT / 'tests' / 'test_tfm_c_p6.py')

# msr_1g_baseline: D = 1 cm (Sigma_t = 1/3 /cm), v, Sigma_a = nu Sigma_f (k = 1), one family
D0, V0, SA0, NSF0 = 1.0, 2.2e5, 1.0e-2, 1.0e-2
ST0 = 1.0 / (3.0 * D0)
PREC0 = [{'beta': 0.0064, 'lambda': 0.0784}]
PREC2 = [{'beta': 0.0021, 'lambda': 0.0127}, {'beta': 0.0043, 'lambda': 0.115}]
T0 = 1.0 / (V0 * SA0)
L0 = 100.0
EDGES_NU = np.array([0.0, 3.0, 7.5, 9.0, 20.0, 41.0, 42.5, 70.0, 100.0])
W = np.logspace(-2.0, 4.0, 61)                  # the card's reporting grid
GI = np.arange(0, 61, 5)                         # the 13 preregistered gate omegas


def rel(a, b) -> float:
    """max|a - b| / max|b| (abs-max denominator)."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emission(s, prec=PREC0):
    """N(s) = 1 - sum_f beta_f s / (lambda_f + s), written out here."""
    return 1.0 - sum(p['beta'] * s / (p['lambda'] + s) for p in prec)


def mat(nsf=NSF0, sa=SA0):
    return dict(sigma_t=ST0, sigma_a=sa, nu_sigma_f=nsf, v=V0)


# ======================================================== statistics by hand

def t2_critical(R, n, level=0.99) -> float:
    """Critical one-sample Hotelling T2 (p = 2) at per-point alpha = 1 -
    level^(1/n): T2 = (2(R-1)/(R-2)) F and F(2, nu) has the survival function
    (1 + 2 f/nu)^(-nu/2), so T2_crit = (R - 1)(alpha^(-2/(R-2)) - 1)."""
    a = -math.expm1(math.log(level) / n)
    return (R - 1) * (a ** (-2.0 / (R - 2)) - 1.0)


def t2_p_value(t2, R=10):
    """P(T2 > t2) = (1 + t2/(R - 1))^(-(R - 2)/2) (the same closed form)."""
    return (1.0 + np.asarray(t2, dtype=float) / (R - 1)) ** (-(R - 2) / 2.0)


def t_two_sided_p(t, nu):
    """Two-sided Student-t tail P(|T| > t) = I_{nu/(nu + t^2)}(nu/2, 1/2)."""
    return special.betainc(nu / 2.0, 0.5, nu / (nu + t * t))


def t_quantile_two_sided(p, nu):
    """t with P(|T| > t) = p (root of the incomplete-beta tail)."""
    return optimize.brentq(lambda x: t_two_sided_p(x, nu) - p, 1e-6, 1e3, xtol=1e-14,
                           rtol=1e-15)


def normal_two_sided_p(z):
    return math.erfc(z / math.sqrt(2.0))


def textbook_holm_sidak(p, alpha, n=None):
    """Holm's step-down with Sidak levels: sort p ascending (ties by input
    order); for i = 1..m reject H_(i) while p_(i) <= 1 - (1 - alpha)^(1/(n -
    i + 1)), stop at the first acceptance (n >= m the family size; untested
    members count as accepted). Adjusted p_(i) = max_{j <= i} min(1, 1 - (1 -
    p_(j))^(n - j + 1)). Returns (rejected list, adjusted list) in input
    order."""
    p = [float(x) for x in p]
    m = len(p)
    n = m if n is None else n
    order = sorted(range(m), key=lambda i: (p[i], i))
    rej = [False] * m
    for i, j in enumerate(order, start=1):
        if p[j] <= -math.expm1(math.log1p(-alpha) / (n - i + 1)):
            rej[j] = True
        else:
            break
    adj = [0.0] * m
    run = 0.0
    for i, j in enumerate(order, start=1):
        run = max(run, min(1.0, -math.expm1((n - i + 1) * math.log1p(-p[j]))))
        adj[j] = run
    return rej, adj


# ============================================================ Holm-Sidak unit

# Sidak step levels at alpha = 0.05, n = 5: 1 - 0.95^(1/j), j = 5, 4, 3, 2, 1
LEVELS_5 = (0.010206218313011495, 0.012741455098566168, 0.016952427508441503,
            0.025320565519103666, 0.05)

HS_CASES = [
    # (id, p (input order), rejected, single-step count)
    ('step_down_adds_two', [0.04, 0.001, 0.5, 0.013, 0.012],
     [False, True, False, True, True], 1),
    # 0.0128 > 0.012741 stops the procedure; 0.0130 and 0.0131 lie below the
    # third and fourth levels but are never tested
    ('stops_at_first_acceptance', [0.0128, 0.001, 0.04, 0.0130, 0.0131],
     [False, True, False, False, False], 1),
    ('all_below_the_first_level', [0.01, 0.002, 0.009, 0.0005, 0.0001], [True] * 5, 5),
    # the first step fails, so nothing is rejected; a step-up (Hochberg) order
    # would reject all five (0.049 <= 0.05)
    ('first_step_fails', [0.0103, 0.0104, 0.02, 0.03, 0.049], [False] * 5, 0),
    ('each_just_below_its_level', [0.0499, 0.0127, 0.001, 0.0253, 0.0169], [True] * 5, 1),
]


def test_holm_sidak_step_levels_are_the_sidak_levels(record_property):
    """alpha_step of a 5-test family at level 0.95 are 1 - 0.95^(1/j), j = 5..1
    (literal values above), and my textbook levels are the same."""
    _p3a_worst_1 = 0.0
    for j, a in zip(range(5, 0, -1), LEVELS_5):
        assert abs((1 - 0.95 ** (1 / j)) - a) <= 1e-16
        _p3a_worst_1 = max(_p3a_worst_1, float(abs((1 - 0.95 ** (1 / j)) - a)))
    record_property('margin:test_holm_sidak_step_levels_are_the_sidak_levels:1',
                    float(_p3a_worst_1))
    record_property('limit:test_holm_sidak_step_levels_are_the_sidak_levels:1',
                    float(1e-16))
    r = C.holm_sidak([0.5, 0.4, 0.3, 0.2, 0.1], family=0.95)
    assert np.allclose(r['alpha_step'], LEVELS_5, rtol=1e-14, atol=0)
    record_property('margin:test_holm_sidak_step_levels_are_the_sidak_levels:2',
                    float(rel(r['alpha_step'], LEVELS_5)))
    record_property('limit:test_holm_sidak_step_levels_are_the_sidak_levels:2',
                    float(1e-14))
    assert r['level'] == 0.95 and r['n_tests'] == 5 and r['n_family'] == 5
    assert r['definition'] == C.HOLM_SIDAK_DEFINITION


@pytest.mark.parametrize('cid,p,expect,n_single', HS_CASES, ids=[c[0] for c in HS_CASES])
def test_holm_sidak_hand_derived_sets(cid, p, expect, n_single, record_property):
    """Each 5-test set (alpha 0.05) against the hand-derived rejections; the
    single-step Sidak test (p <= 0.010206) rejects n_single; the step-down
    rejects those and possibly more, and nothing exactly when the single step
    rejects nothing; adjusted p-values and order by the textbook."""
    r = C.holm_sidak(p, family=0.95)
    assert r['rejected'].tolist() == expect
    assert r['n_rejected'] == sum(expect)
    single = np.asarray(p) <= LEVELS_5[0]
    assert int(single.sum()) == n_single
    assert np.all(r['rejected'][single])
    assert bool(r['rejected'].any()) == bool(single.any())
    rej, adj = textbook_holm_sidak(p, 0.05)
    assert rej == expect
    assert np.allclose(r['adjusted'], adj, rtol=1e-13, atol=0)
    record_property('margin:test_holm_sidak_hand_derived_sets:1',
                    float(rel(r['adjusted'], adj)))
    record_property('limit:test_holm_sidak_hand_derived_sets:1', float(1e-13))
    assert np.array_equal(r['rejected'], r['adjusted'] <= 0.05)
    assert r['order'].tolist() == sorted(range(5), key=lambda i: (p[i], i))


def test_holm_sidak_matches_the_textbook_on_random_sets(record_property):
    """400 random families (1..40 tests, family size up to 4 larger, level
    0.9/0.95/0.99, p-values a mix of uniform and log-uniform small ones):
    rejections equal the textbook's, adjusted p-values to 1e-12, rejected =
    (adjusted <= 1 - level); the verdict equals the single-step Sidak verdict
    and the step-down rejects a superset of the single-step rejections."""
    rng = np.random.default_rng(20261005)
    n_more = 0
    _p3a_worst_1 = 0.0
    for _ in range(400):
        m = int(rng.integers(1, 41))
        n = m + int(rng.integers(0, 5))
        level = float(rng.choice([0.9, 0.95, 0.99]))
        p = np.where(rng.random(m) < 0.5, rng.random(m), 10.0 ** -rng.uniform(1, 8, m))
        r = C.holm_sidak(p, family=level, n_family=n)
        rej, adj = textbook_holm_sidak(p, 1.0 - level, n)
        assert r['rejected'].tolist() == rej
        assert np.allclose(r['adjusted'], adj, rtol=1e-12, atol=0)
        _p3a_worst_1 = max(_p3a_worst_1, float(rel(r['adjusted'], adj)))
        assert np.array_equal(r['rejected'], r['adjusted'] <= 1.0 - level)
        single = p <= -math.expm1(math.log(level) / n)
        assert np.all(r['rejected'][single])
        assert bool(r['rejected'].any()) == bool(single.any())
        n_more += int(r['n_rejected'] > single.sum())
    record_property('margin:test_holm_sidak_matches_the_textbook_on_random_sets:1',
                    float(_p3a_worst_1))
    record_property('limit:test_holm_sidak_matches_the_textbook_on_random_sets:1',
                    float(1e-12))
    assert n_more >= 20          # the step-down has located extra points on many sets


def test_holm_sidak_family_wise_rate_under_the_null_is_one_percent(record_property):
    """40000 null families of 26 independent uniform p-values at level 0.99:
    a family is rejected anywhere exactly when its smallest p is below 1 -
    0.99^(1/26), so P(any rejection) = 1 % (the single-step Sidak rate):
    the count lies within 4 binomial sd of 400 (seeded)."""
    rng = np.random.default_rng(7)
    p = rng.random((40000, 26))
    level1 = -math.expm1(math.log(0.99) / 26)
    hits = 0
    for row in p:
        r = C.holm_sidak(row, family=0.99)
        assert bool(r['rejected'].any()) == bool(row.min() <= level1)
        hits += bool(r['rejected'].any())
    sd = math.sqrt(40000 * 0.01 * 0.99)
    assert abs(hits - 400) <= 4 * sd, hits
    record_property('margin:test_holm_sidak_family_wise_rate_under_the_null_is_one_percent:1',
                    float(abs(hits-400)/sd))
    record_property('limit:test_holm_sidak_family_wise_rate_under_the_null_is_one_percent:1',
                    float(4))


def test_holm_sidak_untested_family_members_count_as_accepted(record_property):
    """3 tests of a nominal family of 5 (alpha 0.05): the step levels are the
    first three of the 5-family (0.010206, 0.012741, 0.016952), not those of a
    3-family; adjusted p-values use exponents 5, 4, 3."""
    p = [0.0168, 0.0101, 0.0126]
    r = C.holm_sidak(p, family=0.95, n_family=5)
    assert np.allclose(r['alpha_step'], LEVELS_5[:3], rtol=1e-14, atol=0)
    record_property('margin:test_holm_sidak_untested_family_members_count_as_accepted:1',
                    float(rel(r['alpha_step'], LEVELS_5[:3])))
    record_property('limit:test_holm_sidak_untested_family_members_count_as_accepted:1',
                    float(1e-14))
    assert r['rejected'].tolist() == [True, True, True]
    r3 = C.holm_sidak(p, family=0.95)                 # the 3-family itself
    assert np.allclose(r3['alpha_step'], [1 - 0.95 ** (1 / 3), 1 - 0.95 ** 0.5, 0.05],
                       rtol=1e-13, atol=0)
    record_property('margin:test_holm_sidak_untested_family_members_count_as_accepted:2',
                    float(rel(r3['alpha_step'],
                              [1 - 0.95 ** (1 / 3), 1 - 0.95 ** 0.5, 0.05])))
    record_property('limit:test_holm_sidak_untested_family_members_count_as_accepted:2',
                    float(1e-13))
    _, adj = textbook_holm_sidak(p, 0.05, 5)
    assert np.allclose(r['adjusted'], adj, rtol=1e-13, atol=0)
    record_property('margin:test_holm_sidak_untested_family_members_count_as_accepted:3',
                    float(rel(r['adjusted'], adj)))
    record_property('limit:test_holm_sidak_untested_family_members_count_as_accepted:3',
                    float(1e-13))
    assert r['n_family'] == 5 and r['n_tests'] == 3


def test_holm_sidak_boundary_shapes_and_order():
    """p equal to its step level is rejected (<=); 2-D input keeps its shape
    in rejected and adjusted, order holds flat indices (smallest p first,
    stable on ties); p = 1 has adjusted value 1; p = 0 is rejected."""
    lv = C.holm_sidak([0.5, 0.5], family=0.95)['alpha_step']
    r = C.holm_sidak([lv[0], 0.5], family=0.95)
    assert r['rejected'].tolist() == [True, False]
    p = np.array([[0.2, 0.0], [0.2, 1.0]])
    r = C.holm_sidak(p, family=0.99)
    assert r['rejected'].shape == (2, 2) and r['adjusted'].shape == (2, 2)
    assert r['rejected'].tolist() == [[False, True], [False, False]]
    assert r['order'].tolist() == [1, 0, 2, 3]
    assert r['adjusted'][1, 1] == 1.0 and r['adjusted'][0, 1] == 0.0


@pytest.mark.parametrize('p,n,match', [([0.1, float('nan')], None, 'no NaN'),
                                       ([0.1, -0.01], None, r'\[0, 1\]'),
                                       ([0.1, 1.01], None, r'\[0, 1\]'),
                                       ([0.1, 0.2, 0.3], 2, 'family size 2 < number of tests 3'),
                                       ([], None, 'family size 0')],
                         ids=['nan', 'negative', 'above_one', 'family_too_small', 'empty'])
def test_holm_sidak_refusals(p, n, match):
    with pytest.raises(ValueError, match=match):
        C.holm_sidak(p, n_family=n)


# ====================================================== Hotelling, known T2

R10 = 10
U10 = np.array([1.0, -1.0] * 5) * math.sqrt(0.9)                  # sum 0, sum sq 9
V10 = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0]) * math.sqrt(9 / 8)


def replicas_with_t2(t2, seed=1):
    """(R = 10, *t2.shape) complex replicas and a reference with Hotelling T2
    = t2 at every point: deviations a U + i (b U + c V) (U, V zero-mean,
    orthogonal, sum of squares 9: sample covariance L L^T, L = [[a, 0], [b,
    c]]) and the mean offset d = sqrt(t2/R) L (cos th, sin th), so T2 = R d^T
    (L L^T)^-1 d = t2. Infinite t2 is not constructed here."""
    t2 = np.asarray(t2, dtype=float)
    rng = np.random.default_rng(seed)
    sh = t2.shape
    ref = rng.normal(size=sh) + 1j * rng.normal(size=sh)
    a, b, c = rng.uniform(0.5, 2, sh), rng.uniform(-1, 1, sh), rng.uniform(0.5, 2, sh)
    th = rng.uniform(0, 2 * np.pi, sh)
    r = np.sqrt(t2 / R10)
    d = a * r * np.cos(th) + 1j * (b * r * np.cos(th) + c * r * np.sin(th))
    uu = U10.reshape((R10,) + (1,) * len(sh))
    vv = V10.reshape((R10,) + (1,) * len(sh))
    x = ref + d + a * uu + 1j * (b * uu + c * vv)
    return x, ref


def _band(x, ref, omega=W, **kw):
    kw.setdefault('shape_source', 'own')
    return C.hotelling_band(x, ref, omega, detectors=['d0', 'd1'], modes=['m'], **kw)


def test_constructed_replicas_have_the_designed_t2_and_p_value(record_property):
    rng = np.random.default_rng(3)
    t2 = 10.0 ** rng.uniform(-2, 3, (61, 2, 1))
    x, ref = replicas_with_t2(t2)
    h = C.hotelling_t2(x, ref)
    assert np.allclose(h['T2'], t2, rtol=1e-11, atol=0)
    record_property('margin:test_constructed_replicas_have_the_designed_t2_and_p_value:1',
                    float(rel(h['T2'], t2)))
    record_property('limit:test_constructed_replicas_have_the_designed_t2_and_p_value:1',
                    float(1e-11))
    assert np.allclose(h['p_value'], t2_p_value(t2), rtol=1e-9, atol=1e-300)
    record_property('margin:test_constructed_replicas_have_the_designed_t2_and_p_value:2',
                    float((np.abs(np.asarray(h['p_value'])-t2_p_value(t2))
                           /(1e-300+1e-9*np.abs(t2_p_value(t2)))).max()))
    record_property('limit:test_constructed_replicas_have_the_designed_t2_and_p_value:2',
                    float(1.0))


def test_critical_values_closed_form(record_property):
    """hotelling_critical equals (R - 1)(alpha^(-2/(R-2)) - 1): 44.979 (13
    points; V7), 105.141 (260; V8), 55.189 (26)."""
    for n, v in ((13, 44.97904172449232), (260, 105.14129647252898), (26, 55.18915915360539)):
        assert abs(t2_critical(10, n) / v - 1) <= 1e-14
        assert abs(C.hotelling_critical(10, n) / t2_critical(10, n) - 1) <= 1e-12
    record_property('margin:test_critical_values_closed_form:1',
                    float(max(abs(t2_critical(10, n) / v - 1)
                              for n, v in ((13, 44.97904172449232),
                                           (260, 105.14129647252898),
                                           (26, 55.18915915360539)))))
    record_property('limit:test_critical_values_closed_form:1', float(1e-14))
    record_property('margin:test_critical_values_closed_form:2',
                    float(max(abs(C.hotelling_critical(10, n) / t2_critical(10, n) - 1)
                              for n in (13, 260, 26))))
    record_property('limit:test_critical_values_closed_form:2', float(1e-12))


def _design(points, base_seed=11):
    """T2 field (61, 2, 1): small values everywhere (0.1..5), large values at
    two non-gate omegas, and the designed gate points {(gate index, obs): T2}."""
    rng = np.random.default_rng(base_seed)
    t2 = rng.uniform(0.1, 5.0, (61, 2, 1))
    t2[1, 0, 0], t2[2, 1, 0] = 1e4, 5e3                   # not gate points: never tested
    for (g, j), v in points.items():
        t2[GI[g], j, 0] = v
    return t2


CK = [t2_critical(10, 26 - k + 1) for k in range(1, 27)]     # step k critical, gate family of 26


def test_step_down_rejects_more_than_the_single_step_and_stops(record_property):
    """Gate family of 26 points (13 omegas x 2 observables, level 0.99):
    A = 1.02 c1, B between c2 and c1, C between c3 and c2, D = 0.999 c4 (not
    rejected: the procedure stops) and E = 0.998 c4 > c5 (below D, never
    tested although above its own step level). Single step rejects {A};
    Holm-Sidak {A, B, C}; both fail the gate; non-gate T2 1e4 never enter."""
    pts = {(3, 0): 1.02 * CK[0], (7, 1): 0.5 * (CK[0] + CK[1]),
           (0, 1): 0.5 * (CK[1] + CK[2]), (12, 0): 0.999 * CK[3], (5, 0): 0.998 * CK[3]}
    assert pts[(5, 0)] > CK[4]
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:1',
                    float(pts[(5, 0)]))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:1',
                    float(CK[4]))
    x, ref = replicas_with_t2(_design(pts))
    s = _band(x, ref, family_scope='gate')
    h = _band(x, ref, family_scope='gate', procedure='holm_sidak')
    _p3a_worst_2 = 0.0
    for b in (s, h):
        assert b['pass'] is False and b['gated'] is True
        assert abs(b['T2_critical'] / CK[0] - 1) <= 1e-12
        _p3a_worst_2 = max(_p3a_worst_2, float(abs(b['T2_critical']/CK[0]-1)))
        assert b['family']['n_points_family'] == 26
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:2',
                    float(_p3a_worst_2))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:2',
                    float(1e-12))
    exp_s = np.zeros((61, 2, 1), dtype=bool)
    exp_s[GI[3], 0, 0] = True
    exp_h = exp_s.copy()
    exp_h[GI[7], 1, 0] = exp_h[GI[0], 1, 0] = True
    assert np.array_equal(s['rejected'], exp_s) and s['n_rejected'] == 1
    assert np.array_equal(h['rejected'], exp_h) and h['n_rejected'] == 3
    assert s['procedure'] == 'sidak' and s['step_down'] is None
    sd = h['step_down']
    assert sd['scope'] == 'gate' and sd['n_families'] == 1 and sd['families'] is None
    assert sd['n_rejected'] == 3 and sd['level'] == 0.99
    fam = sd['family']
    assert (fam['n_family'], fam['n_tested'], fam['n_rejected']) == (26, 26, 3)
    assert abs(fam['T2_critical_first_step'] / CK[0] - 1) <= 1e-12
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:3',
                    float(abs(fam['T2_critical_first_step']/CK[0]-1)))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:3',
                    float(1e-12))
    want = [((3, 0), 1), ((7, 1), 2), ((0, 1), 3)]
    gate_p = t2_p_value(_design(pts)[GI])                  # (13, 2, 1)
    _, adj = textbook_holm_sidak(gate_p.ravel(), 0.01, 26)
    adj = np.asarray(adj).reshape(13, 2)
    _p3a_worst_4, _p3a_worst_5 = 0.0, 0.0
    _p3a_worst_6, _p3a_worst_7 = 0.0, 0.0
    for row, ((g, j), k) in zip(fam['rejected'], want):
        assert row['step'] == k and row['omega'] == W[GI[g]]
        assert row['observable'] == f'd{j}/m'
        assert abs(row['T2'] / pts[(g, j)] - 1) <= 1e-11
        _p3a_worst_4 = max(_p3a_worst_4, float(abs(row['T2']/pts[(g, j)]-1)))
        assert abs(row['T2_critical_step'] / CK[k - 1] - 1) <= 1e-12
        _p3a_worst_5 = max(_p3a_worst_5, float(abs(row['T2_critical_step']/CK[k-1]-1)))
        assert abs(row['p_value'] / t2_p_value(pts[(g, j)]) - 1) <= 1e-9
        _p3a_worst_6 = max(_p3a_worst_6,
                           float(abs(row['p_value']/t2_p_value(pts[(g, j)])-1)))
        assert abs(row['adjusted_p_value'] / adj[g, j] - 1) <= 1e-9
        _p3a_worst_7 = max(_p3a_worst_7,
                           float(abs(row['adjusted_p_value']/adj[g, j]-1)))
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:4',
                    float(_p3a_worst_4))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:4',
                    float(1e-11))
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:5',
                    float(_p3a_worst_5))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:5',
                    float(1e-12))
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:6',
                    float(_p3a_worst_6))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:6',
                    float(1e-9))
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:7',
                    float(_p3a_worst_7))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:7',
                    float(1e-9))
    nr = fam['first_not_rejected']
    assert nr['step'] == 4 and nr['omega'] == W[GI[12]] and nr['observable'] == 'd0/m'
    assert abs(nr['T2_critical_step'] / CK[3] - 1) <= 1e-12
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:8',
                    float(abs(nr['T2_critical_step']/CK[3]-1)))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:8',
                    float(1e-12))
    assert abs(fam['adjusted_p_value_min'] / adj.min() - 1) <= 1e-9
    record_property('margin:test_step_down_rejects_more_than_the_single_step_and_stops:9',
                    float(abs(fam['adjusted_p_value_min']/adj.min()-1)))
    record_property('limit:test_step_down_rejects_more_than_the_single_step_and_stops:9',
                    float(1e-9))
    po = h['per_observable']
    assert (po['d0/m']['n_rejected'], po['d1/m']['n_rejected']) == (1, 2)
    assert (s['per_observable']['d0/m']['n_rejected'],
            s['per_observable']['d1/m']['n_rejected']) == (1, 0)
    # REV-1c8c250-02: under the step-down an observable passes when none of its
    # gate points is rejected; d1 has two step-down rejections (B, C) although
    # every one of its gate points lies below the single-step critical value
    assert (po['d0/m']['pass'], po['d0/m']['pass_single_step']) == (False, False)
    assert (po['d1/m']['pass'], po['d1/m']['pass_single_step']) == (False, True)
    so = s['per_observable']
    assert (so['d0/m']['pass'], so['d1/m']['pass']) == (False, True)
    assert 'pass_single_step' not in so['d0/m'] and 'pass_single_step' not in so['d1/m']
    for k in ('T2', 'p_value', 'd', 'mean', 'cov_mean', 'gate_T2_max', 'T2_max_all'):
        assert np.array_equal(np.asarray(s[k]), np.asarray(h[k])), k


def test_step_down_passes_exactly_when_the_single_step_passes(record_property):
    """A = 0.999 c1 and three points at 1.001 c2 (above c2, below c1): the
    first step accepts A, so nothing is rejected and the gate passes under
    both procedures (a step-up order or a test that continues after an
    acceptance would reject them); the first point not rejected is A."""
    pts = {(4, 1): 0.999 * CK[0], (1, 0): 1.001 * CK[1], (9, 1): 1.001 * CK[1],
           (11, 0): 1.001 * CK[1]}
    x, ref = replicas_with_t2(_design(pts, 5))
    _p3a_worst_1 = 0.0
    for proc in ('sidak', 'holm_sidak'):
        b = _band(x, ref, family_scope='gate', procedure=proc)
        assert b['pass'] is True and b['n_rejected'] == 0 and not b['rejected'].any()
        assert abs(b['gate_T2_max'] / pts[(4, 1)] - 1) <= 1e-11
        _p3a_worst_1 = max(_p3a_worst_1, float(abs(b['gate_T2_max']/pts[(4, 1)]-1)))
    record_property('margin:test_step_down_passes_exactly_when_the_single_step_passes:1',
                    float(_p3a_worst_1))
    record_property('limit:test_step_down_passes_exactly_when_the_single_step_passes:1',
                    float(1e-11))
    fam = b['step_down']['family']
    assert fam['rejected'] == [] and fam['n_rejected'] == 0
    for ob in ('d0/m', 'd1/m'):
        assert b['per_observable'][ob]['pass'] is True
        assert b['per_observable'][ob]['pass_single_step'] is True
    nr = fam['first_not_rejected']
    assert nr['step'] == 1 and nr['omega'] == W[GI[4]] and nr['observable'] == 'd1/m'
    p_a = float(t2_p_value(pts[(4, 1)]))
    assert abs(fam['adjusted_p_value_min'] / (-math.expm1(26 * math.log1p(-p_a))) - 1) <= 1e-9
    record_property('margin:test_step_down_passes_exactly_when_the_single_step_passes:2',
                    float(abs(fam['adjusted_p_value_min']
                              / (-math.expm1(26*math.log1p(-p_a)))-1)))
    record_property('limit:test_step_down_passes_exactly_when_the_single_step_passes:2',
                    float(1e-9))


def test_step_down_per_observable_family_scope(record_property):
    """family_scope 'observable': one family of 13 per observable (step k
    critical c_k(13)); observable d0 has A = 1.01 c1(13) (gate 2) and B
    between c2(13) and c1(13) (gate 9): both rejected; d1 has only a point
    between c2(13) and c1(13) (gate 1): its own first step accepts it (the
    points are placed so that families cut across the (gate point,
    observable) order would group A with d1's point instead)."""
    c13 = [t2_critical(10, 13 - k + 1) for k in range(1, 14)]
    pts = {(2, 0): 1.01 * c13[0], (9, 0): 0.5 * (c13[0] + c13[1]),
           (1, 1): 0.5 * (c13[0] + c13[1])}
    x, ref = replicas_with_t2(_design(pts, 9))
    b = _band(x, ref, procedure='holm_sidak')
    assert b['family_scope'] == 'observable' and b['pass'] is False
    sd = b['step_down']
    assert sd['family'] is None and sd['n_families'] == 2 and len(sd['families']) == 2
    f0, f1 = sd['families']
    assert f0['n_family'] == f1['n_family'] == 13
    assert f0['n_rejected'] == 2 and f1['n_rejected'] == 0
    assert [r['T2_critical_step'] for r in f0['rejected']] == pytest.approx(c13[:2], rel=1e-12)
    record_property('margin:test_step_down_per_observable_family_scope:1',
                    float(max(abs(r['T2_critical_step']/e-1)
                              for r, e in zip(f0['rejected'], c13[:2]))))
    record_property('limit:test_step_down_per_observable_family_scope:1',
                    float(1e-12))
    assert [(r['omega'], r['observable']) for r in f0['rejected']] == [(W[GI[2]], 'd0/m'),
                                                                        (W[GI[9]], 'd0/m')]
    assert f1['first_not_rejected']['step'] == 1
    assert f1['first_not_rejected']['omega'] == W[GI[1]]
    assert f1['first_not_rejected']['observable'] == 'd1/m'
    exp = np.zeros((61, 2, 1), dtype=bool)
    exp[GI[2], 0, 0] = exp[GI[9], 0, 0] = True
    assert np.array_equal(b['rejected'], exp)
    assert abs(f1['first_not_rejected']['T2_critical_step'] / c13[0] - 1) <= 1e-12
    record_property('margin:test_step_down_per_observable_family_scope:2',
                    float(abs(f1['first_not_rejected']['T2_critical_step']/c13[0]-1)))
    record_property('limit:test_step_down_per_observable_family_scope:2',
                    float(1e-12))
    s = _band(x, ref)
    assert s['n_rejected'] == 1 and b['n_rejected'] == 2
    po = b['per_observable']
    assert (po['d0/m']['pass'], po['d0/m']['pass_single_step']) == (False, False)
    assert (po['d1/m']['pass'], po['d1/m']['pass_single_step']) == (True, True)
    # d0's B is rejected by the step-down only: single-step d0 fails on A alone
    assert s['per_observable']['d0/m']['n_rejected'] == 1


def test_step_down_random_fields_verdict_and_superset():
    """40 random T2 fields concentrated around the gate-family critical
    values: the Holm-Sidak verdict equals the single-step verdict; its
    rejections contain the single-step ones (gate T2 > c1)."""
    rng = np.random.default_rng(12)
    for i in range(40):
        t2 = CK[0] * rng.uniform(0.5, 1.05, (61, 2, 1)) ** 3
        x, ref = replicas_with_t2(t2, seed=100 + i)
        s = _band(x, ref, family_scope='gate')
        h = _band(x, ref, family_scope='gate', procedure='holm_sidak')
        assert s['pass'] == h['pass'] == (not bool((t2[GI] > CK[0]).any()))
        assert np.array_equal(s['rejected'][GI], s['T2'][GI] > s['T2_critical'])
        assert np.all(h['rejected'][s['rejected']])
        assert not h['rejected'][np.setdiff1d(np.arange(61), GI)].any()


def test_step_down_on_a_grid_without_some_gate_omegas(record_property):
    """A grid without its last 6 points lacks 2 of the 13 gate omegas: the
    band is reported only, 22 of the nominal 26 family members are tested and
    the step levels stay those of the 26-family (c1, c2, ...)."""
    w = W[:-6]
    pts = {(3, 0): 1.01 * CK[0], (5, 1): 0.5 * (CK[0] + CK[1])}
    x, ref = replicas_with_t2(_design(pts, 21)[:-6])
    b = _band(x, ref, w, family_scope='gate', procedure='holm_sidak')
    assert b['gated'] is False and len(b['gate_omega_missing']) == 2
    fam = b['step_down']['family']
    assert (fam['n_family'], fam['n_tested'], fam['n_rejected']) == (26, 22, 2)
    assert [r['T2_critical_step'] for r in fam['rejected']] == pytest.approx(CK[:2], rel=1e-12)
    record_property('margin:test_step_down_on_a_grid_without_some_gate_omegas:1',
                    float(max(abs(r['T2_critical_step']/e-1)
                              for r, e in zip(fam['rejected'], CK[:2]))))
    record_property('limit:test_step_down_on_a_grid_without_some_gate_omegas:1',
                    float(1e-12))


def test_step_down_rejects_a_degenerate_point():
    """Identical replicas at one gate point (with an offset): T2 = inf,
    rejected at step 1 by both procedures; the gate fails, no error."""
    x, ref = replicas_with_t2(_design({}, 4))
    x[:, GI[6], 1, 0] = ref[GI[6], 1, 0] + 0.1
    for proc in ('sidak', 'holm_sidak'):
        b = _band(x, ref, family_scope='gate', procedure=proc)
        assert b['pass'] is False and b['n_degenerate'] == 1
        assert b['rejected'][GI[6], 1, 0] and b['n_rejected'] == 1
    assert math.isinf(b['step_down']['family']['rejected'][0]['T2'])


def test_band_refuses_an_unknown_procedure():
    x, ref = replicas_with_t2(_design({}))
    with pytest.raises(ValueError, match='procedure must be one of'):
        _band(x, ref, procedure='holm')
    assert C.PROCEDURES == ('sidak', 'holm_sidak')


def test_gate_family_false_fail_record(record_property):
    """Gate family (13 x 2 = 26 points, level 0.99): alpha per point 1 -
    0.99^(1/26), the Sidak false-fail 1 - (1 - alpha)^26 = 1 %, the union
    bound 26 alpha; with Holm-Sidak the record names the procedure and adds
    the step-down sentence; the single-step record has no procedure key."""
    x, ref = replicas_with_t2(_design({}))
    a = -math.expm1(math.log(0.99) / 26)
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for proc in ('sidak', 'holm_sidak'):
        f = _band(x, ref, family_scope='gate', procedure=proc)['family']
        assert abs(f['alpha_per_point'] / a - 1) <= 1e-14
        _p3a_worst_1 = max(_p3a_worst_1, float(abs(f['alpha_per_point']/a-1)))
        assert abs(f['overall_false_fail_sidak'] - 0.01) <= 1e-15
        _p3a_worst_2 = max(_p3a_worst_2,
                           float(abs(f['overall_false_fail_sidak']-0.01)))
        assert abs(f['overall_false_fail_union_bound'] / (26 * a) - 1) <= 1e-14
        _p3a_worst_3 = max(_p3a_worst_3, float(
            abs(f['overall_false_fail_union_bound']/(26*a)-1)))
        assert (f['n_points_family'], f['n_points_gate'], f['n_observables']) == (26, 26, 2)
        assert f['definition'].startswith(GATE_DEF_26)
        if proc == 'sidak':
            assert 'procedure' not in f and f['definition'] == GATE_DEF_26
        else:
            assert f['procedure'] == 'holm_sidak'
            assert f['definition'] == GATE_DEF_26 + HS_SENTENCE
    record_property('margin:test_gate_family_false_fail_record:1',
                    float(_p3a_worst_1))
    record_property('limit:test_gate_family_false_fail_record:1',
                    float(1e-14))
    record_property('margin:test_gate_family_false_fail_record:2',
                    float(_p3a_worst_2))
    record_property('limit:test_gate_family_false_fail_record:2',
                    float(1e-15))
    record_property('margin:test_gate_family_false_fail_record:3',
                    float(_p3a_worst_3))
    record_property('limit:test_gate_family_false_fail_record:3',
                    float(1e-14))


# the family definitions of the parent ad3c8ef (single step), and the P6b sentence
GATE_DEF_26 = ('Sidak over every gate point of every gated observable (gate points x m = 26 '
               'points): family-wise 0.01 for the whole gate')
OBS_DEF_2 = ('Sidak over the gate points of ONE observable (one detector/mode pair): 13 points '
             'per family, family-wise 0.01 per observable; the gate passes only when every '
             'observable passes, so its overall false-fail rate is up to about 1 - 0.99^m (m = 2 '
             'observables)')
HS_SENTENCE = ('; Holm-Sidak step-down within each family (the first step is the single-step '
               'test above, so the verdict and the false-fail rate are the single-step '
               "family's; later steps locate further rejected points)")
PARENT = 'ad3c8ef'       # the commit before P6b (tfm-c merge of P5)


def _git_env():
    """os.environ without any GIT_* key, for the git processes started here:
    an inherited GIT_DIR must not make them read another repository
    (TASK-20261007-03 item 1)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _parent_compare(tmp_path):
    """compare.py of the parent commit, imported inside msrnoise.tfm (git
    history needed; None without it)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'show',
                            f'{PARENT}:src/msrnoise/tfm/compare.py'],
                           capture_output=True, text=True, timeout=60, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    path = tmp_path / 'compare_parent.py'
    path.write_text(p.stdout)
    name = 'msrnoise.tfm._compare_ad3c8ef'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod             # dataclasses resolve their module while executing
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


@pytest.mark.parametrize('scope', ['observable', 'gate'])
def test_default_sidak_record_unchanged_from_the_parent(tmp_path, scope):
    """The default procedure leaves the P4 record as it was: every key of the
    parent's hotelling_band record is present with the same value (arrays
    bitwise), its family record serializes byte for byte the same, and the
    only additions are 'procedure', 'step_down', 'rejected', 'n_rejected' and
    the per-observable 'n_rejected'; with procedure='holm_sidak' the
    per-observable record adds 'pass_single_step' = the parent's 'pass'. Run on
    the same constructed replicas in one process (same BLAS)."""
    pts = {(3, 0): 1.02 * CK[0], (8, 1): 0.3 * CK[0]}
    x, ref = replicas_with_t2(_design(pts, 31))
    new = _band(x, ref, family_scope=scope)
    f = new['family']
    assert 'procedure' not in f
    assert f['definition'] == (GATE_DEF_26 if scope == 'gate' else OBS_DEF_2)
    old_mod = _parent_compare(tmp_path)
    if old_mod is None:
        pytest.skip(f'git history with {PARENT} not available')
    assert not hasattr(old_mod, 'holm_sidak')
    old = old_mod.hotelling_band(x, ref, W, shape_source='own', family_scope=scope,
                                 detectors=['d0', 'd1'], modes=['m'])
    assert set(new) - set(old) == {'procedure', 'step_down', 'rejected', 'n_rejected'}
    assert set(old) <= set(new)
    for k, v in old.items():
        if k == 'per_observable':
            for ob, rec in v.items():
                assert set(new[k][ob]) - set(rec) == {'n_rejected'}
                assert all(new[k][ob][q] == rec[q] for q in rec), ob
        elif isinstance(v, np.ndarray):
            assert new[k].dtype == v.dtype and new[k].shape == v.shape
            assert new[k].tobytes() == v.tobytes(), k
        else:
            assert new[k] == v, k
    assert json.dumps(new['family']) == json.dumps(old['family'])
    assert new['procedure'] == 'sidak' and new['step_down'] is None
    # with the step-down the per-observable record keeps the parent's single-step
    # verdict as pass_single_step and adds n_rejected (REV-1c8c250-02)
    hs = _band(x, ref, family_scope=scope, procedure='holm_sidak')
    for ob, rec in old['per_observable'].items():
        assert set(hs['per_observable'][ob]) - set(rec) == {'n_rejected', 'pass_single_step'}
        assert hs['per_observable'][ob]['pass_single_step'] == rec['pass']
        assert hs['per_observable'][ob]['pass'] == (hs['per_observable'][ob]['n_rejected'] == 0)


# ======================================================================= O1

def test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails(record_property):
    """O1 maps |z| 3.3 ('at most 1 %') and 5 ('none') to the same two-sided
    tail probabilities under t(9) (R = 10): p = erfc(3.3/sqrt 2) = 9.67e-4 and
    erfc(5/sqrt 2) = 5.73e-7 give t = 4.80508 and 12.4220 (incomplete beta
    root solve here); the owner's rounded values 4.81 and 12.4 are within
    0.005 and 0.03 of them; the tool's record carries them."""
    p1, p2 = normal_two_sided_p(3.3), normal_two_sided_p(5.0)
    assert abs(p1 / 9.668482847675552e-4 - 1) <= 1e-12
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:1',
                    float(abs(p1/9.668482847675552e-4-1)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:1',
                    float(1e-12))
    assert abs(p2 / 5.733031437583892e-7 - 1) <= 1e-10
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:2',
                    float(abs(p2/5.733031437583892e-7-1)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:2',
                    float(1e-10))
    t1, t2 = t_quantile_two_sided(p1, 9), t_quantile_two_sided(p2, 9)
    assert abs(t1 - 4.805082354842005) <= 1e-9 and abs(t2 - 12.422024062879675) <= 1e-8
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:3',
                    float(abs(t1-4.805082354842005)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:3',
                    float(1e-9))
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:4',
                    float(abs(t2-12.422024062879675)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:4',
                    float(1e-8))
    assert abs(t1 - 4.81) <= 0.005 and abs(t2 - 12.4) <= 0.03
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:5',
                    float(abs(t1-4.81)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:5',
                    float(0.005))
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:6',
                    float(abs(t2-12.4)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:6',
                    float(0.03))
    assert TC.O1_RULE == {'se_source': 'replica', 'rel_se_max': 0.10, 'z_share': 4.81,
                          'share_max': 0.01, 'z_none': 12.4, 'normal_thresholds': (3.3, 5.0),
                          'R': 10}
    # the Sidak t over 5 scalars of V7 (alpha = 1 - 0.99^(1/5), R = 10)
    a5 = -math.expm1(math.log(0.99) / 5)
    assert abs(t_quantile_two_sided(a5, 9) / C.sidak_t(10, 5, 0.99) - 1) <= 1e-12
    record_property('margin:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:7',
                    float(abs(t_quantile_two_sided(a5, 9)/C.sidak_t(10, 5, 0.99)-1)))
    record_property('limit:test_o1_thresholds_are_the_t9_quantiles_of_the_normal_tails:7',
                    float(1e-12))


class StandInReplica:
    """A replica as tools/tfm_c.py _moment_sets reads it: load('nu_fission_mom',
    mesh) and load('birth_fraction', mesh); 'std' returns an understated
    batch std (1e-6 of the value) that no replica-se rule may use."""

    def __init__(self, mom, bf, label):
        self.mom, self.bf, self.label = mom, bf, label

    def load(self, name, mesh, which='value'):
        if name == 'nu_fission_mom':
            return self.mom if which == 'value' else 1e-6 * np.abs(self.mom)
        if name == 'birth_fraction':
            assert which == 'value'
            return self.bf
        raise KeyError(name)


class StandInSeries:
    """The analytical module as _moment_sets uses it: the moments at the
    tool's MOMENT_TERMS are ``ref``, at MOMENT_TERMS_CHECK ``ref + tail``;
    the uniform tail bound is a constant."""

    def __init__(self, ref, tail):
        self.ref, self.tail, self.calls = ref, tail, []

    def slab_element_moments(self, edges, *, model, n_terms, **mat):
        self.calls.append((model, n_terms))
        assert model == 'transport'
        return self.ref.copy() if n_terms == TC.MOMENT_TERMS else self.ref + self.tail

    def slab_series_tail_bound(self, s, edges, *, model, n_terms, **mat):
        n = edges.size - 1
        return np.full((n, n), 1e-30)


NB_O1 = 20                                        # 400 elements per moment


def o1_case(z_by_moment, rel_se_by_moment=None, tail=None, seed=0):
    """Stand-in replicas of the per-birth moments G_n = M_n / s_b with z =
    (replica mean - ref)/(replica se) = the designed z per element and relative
    se 1 % (or the designed values): G_r = ref (1 + rse (z + sqrt(R) u_r)), u
    a permutation of the zero-mean, unit-sd pattern U10; exports carry M_n =
    G_n s_b with non-flat birth fractions s_b. Returns (sets, tails, arrays,
    stand-in series)."""
    rng = np.random.default_rng(seed)
    n = NB_O1
    ref = np.stack([rng.uniform(1, 2, (n, n)) * 10.0 ** -(3 * m) for m in range(3)])
    z = np.stack([z_by_moment[m] for m in range(3)])
    rse = np.full(ref.shape, 0.01) if rel_se_by_moment is None else np.stack(rel_se_by_moment)
    u = np.stack([rng.permutation(U10) for _ in range(ref.size)], axis=1).reshape(
        (R10,) + ref.shape)
    G = ref[None] * (1.0 + rse[None] * (z[None] + math.sqrt(R10) * u))
    bf = rng.uniform(0.5, 1.5, n)
    bf /= bf.sum()
    dsets = [StandInReplica(G[r] * bf[None, None, :], bf, f'r{r}') for r in range(R10)]
    an = StandInSeries(ref, np.zeros_like(ref) if tail is None else tail)
    edges = np.linspace(0.0, L0, n + 1)
    c = {'sigma_t': ST0, 'sigma_a': SA0, 'nu_sigma_f': NSF0, 'v': V0}
    sets, tails, arrays = TC._moment_sets(tfm, an, c, dsets, 'X20', edges)
    return sets, tails, arrays, an, ref, rse


def _zfield(spec, base=1.5, seed=1):
    """(20, 20) z: |z| <= base (alternating sign) plus {flat index: z}."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-base, base, (NB_O1, NB_O1)).ravel()
    for i, v in spec.items():
        z[i] = v
    return z.reshape(NB_O1, NB_O1)


O1_CASES = [
    # (id, {flat index: z} per moment (same for M0..M2 unless a list), expected pass,
    #  count above 4.81, count above 12.4)
    ('share_at_the_limit', {3: 4.9, 50: -4.9, 222: 5.5, 399: -11.0}, True, 4, 0),
    ('share_above_the_limit', {3: 4.9, 50: -4.9, 222: 5.5, 399: -11.0, 7: 4.82}, False, 5, 0),
    ('one_above_12_4', {17: -12.5}, False, 1, 1),
    ('one_just_below_12_4', {17: 12.35}, True, 1, 0),
    ('just_below_4_81', {i: 4.80 for i in range(0, 400, 40)}, True, 0, 0),
    # 20 at |z| 4.0 and 3 at 6.0: within the t(9) rule; the normal-theory rule
    # (3.3 at most 1 %, none above 5) would fail on both counts
    ('normal_thresholds_would_fail', {**{i: (-1) ** i * 4.0 for i in range(1, 400, 20)},
                                      5: 6.0, 105: -6.0, 305: 6.0}, True, 3, 0),
]


@pytest.mark.parametrize('cid,spec,ok,n481,n124', O1_CASES, ids=[c[0] for c in O1_CASES])
def test_o1_rule_on_constructed_z(cid, spec, ok, n481, n124, record_property):
    """The O1 rule per (mesh, moment) on constructed z (replica se, R = 10):
    share of |z| > 4.81 at most 1 % and no |z| > 12.4, over the 400 elements
    with relative se 1 %; counts, shares and max |z| as constructed; the
    stand-in series is asked for 2^20 and 2^18 transport modes."""
    z = _zfield(spec)
    sets, tails, arrays, an, ref, rse = o1_case([z, z, z])
    assert an.calls == [('transport', TC.MOMENT_TERMS), ('transport', TC.MOMENT_TERMS_CHECK)]
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for m in range(3):
        s = sets[f'M{m}']
        assert s['pass'] is ok, (m, s)
        assert s['n_elements'] == 400 and s['R'] == 10
        assert s['counts']['4.81']['count'] == n481 and s['count_above_z_none'] == n124
        assert s['share_above_z_share'] == pytest.approx(n481 / 400, rel=1e-15)
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(0.0 if n481 == 0
                                 else abs(s['share_above_z_share']/(n481/400)-1)))
        assert s['max_abs_z'] == pytest.approx(np.abs(z).max(), rel=1e-9)
        _p3a_worst_2 = max(_p3a_worst_2,
                           float(abs(s['max_abs_z']/np.abs(z).max()-1)))
        assert np.allclose(arrays[f'z_M{m}'], z, rtol=1e-9, atol=1e-9)
        _p3a_worst_3 = max(_p3a_worst_3, float(
            (np.abs(arrays[f'z_M{m}']-z)/(1e-9+1e-9*np.abs(z))).max()))
        assert tails[f'M{m}']['pass'] is True
    record_property('margin:test_o1_rule_on_constructed_z:1', float(_p3a_worst_1))
    record_property('limit:test_o1_rule_on_constructed_z:1', float(1e-15))
    record_property('margin:test_o1_rule_on_constructed_z:2', float(_p3a_worst_2))
    record_property('limit:test_o1_rule_on_constructed_z:2', float(1e-9))
    record_property('margin:test_o1_rule_on_constructed_z:3', float(_p3a_worst_3))
    record_property('limit:test_o1_rule_on_constructed_z:3', float(1.0))
    if cid == 'normal_thresholds_would_fail':
        c = sets['M0']['counts']
        assert c['3.3']['share'] > 0.01 and c['5.0']['count'] == 3
        record_property('margin:test_o1_rule_on_constructed_z:4',
                        float(c['3.3']['share']))
        record_property('limit:test_o1_rule_on_constructed_z:4', float(0.01))


def test_o1_rule_excludes_elements_at_relative_se_10_percent(record_property):
    """Elements with relative se just above 10 % (strictly below is
    required) or 15 % carry |z| = 50 and do not count: 360 elements remain
    (10 of them just below 10 %), 3 of them above 4.81 (0.83 %): pass; the
    series tail of 2 se on an excluded element does not enter the tail
    gate either."""
    z = _zfield({11: 4.9, 222: -5.0, 333: 7.0})
    rs = np.full((NB_O1, NB_O1), 0.01).ravel()
    excl = np.arange(0, 400, 10)                     # 40 elements
    rs[excl[::2]], rs[excl[1::2]] = 0.10 * (1 + 1e-9), 0.15
    rs[np.arange(5, 400, 40)] = 0.10 * (1 - 1e-9)    # 10 elements just inside the limit
    zz = z.ravel().copy()
    zz[excl] = 50.0
    z = zz.reshape(NB_O1, NB_O1)
    rs = rs.reshape(NB_O1, NB_O1)
    rng = np.random.default_rng(0)
    ref = np.stack([rng.uniform(1, 2, (NB_O1, NB_O1)) * 10.0 ** -(3 * m) for m in range(3)])
    tail = np.zeros_like(ref)
    tail[:, 0, 0] = 2.0 * 0.10 * ref[:, 0, 0]           # element 0: excluded, 2 se
    sets, tails, arrays, _, ref2, _ = o1_case([z] * 3, [rs] * 3, tail=tail)
    assert np.array_equal(ref, ref2)
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for m in range(3):
        s = sets[f'M{m}']
        assert s['n_elements'] == 360 and s['pass'] is True
        assert s['counts']['4.81']['count'] == 3 and s['max_abs_z'] == pytest.approx(7.0, rel=1e-9)
        _p3a_worst_1 = max(_p3a_worst_1, float(abs(s['max_abs_z']/7.0-1)))
        assert np.isnan(arrays[f'z_M{m}'].ravel()[excl]).all()
        assert tails[f'M{m}']['pass'] is True and tails[f'M{m}']['max_tail_over_se'] == 0.0
        assert tails[f'M{m}']['max_tail_estimate'] == pytest.approx(tail[m].max(), rel=1e-15)
        _p3a_worst_2 = max(_p3a_worst_2, float(
            0.0 if tail[m].max() == 0
            else abs(tails[f'M{m}']['max_tail_estimate']/tail[m].max()-1)))
    record_property('margin:test_o1_rule_excludes_elements_at_relative_se_10_percent:1',
                    float(_p3a_worst_1))
    record_property('limit:test_o1_rule_excludes_elements_at_relative_se_10_percent:1',
                    float(1e-9))
    record_property('margin:test_o1_rule_excludes_elements_at_relative_se_10_percent:2',
                    float(_p3a_worst_2))
    record_property('limit:test_o1_rule_excludes_elements_at_relative_se_10_percent:2',
                    float(1e-15))


def test_o1_series_tail_gate_on_the_o1_elements(record_property):
    """A series tail estimate |M(2^20) - M(2^18)| of 2e-3 se on one O1
    element (relative se 1 %) fails the tail gate (limit 1e-3 se) of that
    moment only; 5e-4 se passes. Recorded: max tail/se."""
    z = _zfield({})
    rng = np.random.default_rng(0)
    ref = np.stack([rng.uniform(1, 2, (NB_O1, NB_O1)) * 10.0 ** -(3 * m) for m in range(3)])
    tail = np.zeros_like(ref)
    tail[1, 4, 7] = 2e-3 * 0.01 * ref[1, 4, 7]
    tail[2, 9, 9] = 5e-4 * 0.01 * ref[2, 9, 9]
    sets, tails, _, _, _, _ = o1_case([z] * 3, tail=tail)
    assert [tails[f'M{m}']['pass'] for m in range(3)] == [True, False, True]
    assert tails['M1']['max_tail_over_se'] == pytest.approx(2e-3, rel=1e-6)
    record_property('margin:test_o1_series_tail_gate_on_the_o1_elements:1',
                    float(abs(tails['M1']['max_tail_over_se']/2e-3-1)))
    record_property('limit:test_o1_series_tail_gate_on_the_o1_elements:1',
                    float(1e-6))
    assert tails['M2']['max_tail_over_se'] == pytest.approx(5e-4, rel=1e-6)
    record_property('margin:test_o1_series_tail_gate_on_the_o1_elements:2',
                    float(abs(tails['M2']['max_tail_over_se']/5e-4-1)))
    record_property('limit:test_o1_series_tail_gate_on_the_o1_elements:2',
                    float(1e-6))
    assert all(sets[f'M{m}']['pass'] for m in range(3))


def test_o1_elements_between_the_rounded_and_the_exact_thresholds():
    """|z| = 4.808 lies above the exact t(9) value 4.80508 and below the rule's
    4.81: counted as 'between', not above 4.81; |z| = 12.41 lies between 12.4
    and 12.4220 and is above the rule's 12.4 (fails, counted between)."""
    z = _zfield({20: 4.808, 21: -4.808})
    sets, *_ = o1_case([z] * 3)
    s = sets['M0']
    assert s['n_z_between_rounded_and_exact_threshold'] == 2
    assert s['counts']['4.81']['count'] == 0 and s['pass'] is True
    z = _zfield({20: 12.41})
    sets, *_ = o1_case([z] * 3)
    s = sets['M2']
    assert s['n_z_between_rounded_and_exact_threshold'] == 1
    assert s['count_above_z_none'] == 1 and s['pass'] is False


# ======================================================= the slab series TFM

def _gint(x1, x2, y1, y2, kap, L, D):
    """int_{x1}^{x2} int_{y1}^{y2} G(x, y) dy dx for the reflecting-slab
    diffusion Green's function G = cosh(k x<) cosh(k (L - x>)) / (D k sinh(k
    L)) of -D phi'' + D k^2 phi = delta (any intervals in [0, L]; complex k):
    split at the endpoints; disjoint pieces factor, a piece with itself is
    2/(D k^2 sinh kL) [(q - p) sinh(kL)/2 + (cosh k(2q - L) - cosh k(2p -
    L))/(4k) - sinh(kp)(sinh k(L - p) - sinh k(L - q))/k]."""
    pts = sorted({x1, x2, y1, y2})
    den = D * kap * np.sinh(kap * L)
    tot = 0j
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if not (x1 <= a and b <= x2):
            continue
        for j in range(len(pts) - 1):
            c, d = pts[j], pts[j + 1]
            if not (y1 <= c and d <= y2):
                continue
            if i == j:
                t1 = (b - a) * np.sinh(kap * L) / 2
                t2 = (np.cosh(kap * (2 * b - L)) - np.cosh(kap * (2 * a - L))) / (4 * kap)
                t3 = np.sinh(kap * a) * (np.sinh(kap * (L - a)) - np.sinh(kap * (L - b))) / kap
                tot += 2.0 * (t1 + t2 - t3) / (kap * den)
            elif i < j:
                fx = (np.sinh(kap * b) - np.sinh(kap * a)) / kap
                fy = (np.sinh(kap * (L - c)) - np.sinh(kap * (L - d))) / kap
                tot += fx * fy / den
            else:
                fy = (np.sinh(kap * d) - np.sinh(kap * c)) / kap
                fx = (np.sinh(kap * (L - a)) - np.sinh(kap * (L - b))) / kap
                tot += fx * fy / den
    return tot


def diffusion_transfer_cf(edges, sig, nsf, D=D0):
    """Element production transfer of the diffusion slab with absorption
    ``sig`` (complex: sigma_a + s/v): P[d, b] = (nsf / h_b) int_d int_b G."""
    e = np.asarray(edges, dtype=float)
    h, L = np.diff(e), e[-1]
    kap = np.sqrt(complex(sig) / D)
    n = h.size
    out = np.empty((n, n), dtype=complex)
    for d in range(n):
        for b in range(n):
            out[d, b] = nsf / h[b] * _gint(e[d], e[d + 1], e[b], e[b + 1], kap, L, D)
    return out


def cauchy_derivative(f, x0, r, order, K=64):
    """f^(order)(x0) by the trapezoid rule on the circle |z - x0| = r
    (exponentially accurate for f analytic in the disc)."""
    th = 2 * np.pi * np.arange(K) / K
    vals = np.array([f(x0 + r * np.exp(1j * t)) for t in th])
    w = np.exp(-1j * order * th).reshape((K,) + (1,) * (vals.ndim - 1))
    return math.factorial(order) * np.mean(vals * w, axis=0) / r ** order


def test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form(record_property):
    """Diffusion, non-uniform bins, k = 1.25, the default 2^17 modes (the
    diffusion tail falls like 1/N^3: 1.2e-11 at 2^14): element M0 against the bin
    integrals of the closed-form Green's function (<= 1e-12), M1 and M2
    against -(1/v) M0' and (1/v^2) M0'' in sigma_a (Cauchy integrals on a
    circle of radius sigma_a/2; <= 1e-12), the exact transfer P(s) and the
    field F(s) = P(s)/P(0) at s = i omega (<= 1e-11)."""
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC0, model='diffusion', **mat(1.25e-2))
    m0 = diffusion_transfer_cf(EDGES_NU, SA0, 1.25e-2)
    assert rel(st.moments[0], m0.real) <= 1e-12
    record_property('margin:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:1',
                    float(rel(st.moments[0], m0.real)))
    record_property('limit:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:1',
                    float(1e-12))
    f = lambda sg: diffusion_transfer_cf(EDGES_NU, sg, 1.25e-2)     # noqa: E731
    m1 = -cauchy_derivative(f, SA0, SA0 / 2, 1).real / V0
    m2 = cauchy_derivative(f, SA0, SA0 / 2, 2).real / V0 ** 2
    assert rel(st.moments[1], m1) <= 1e-12 and rel(st.moments[2], m2) <= 1e-12
    record_property('margin:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:2',
                    float(rel(st.moments[1], m1)))
    record_property('limit:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:2',
                    float(1e-12))
    record_property('margin:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:3',
                    float(rel(st.moments[2], m2)))
    record_property('limit:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:3',
                    float(1e-12))
    _p3a_worst_4, _p3a_worst_5 = 0.0, 0.0
    for om in (0.1, 10.0, 1e3, 1e4):
        s = 1j * om
        p = diffusion_transfer_cf(EDGES_NU, SA0 + s / V0, 1.25e-2)
        assert rel(st.transfer(s), p) <= 1e-11
        _p3a_worst_4 = max(_p3a_worst_4, float(rel(st.transfer(s), p)))
        assert rel(st.kernel_F(s), p / m0.real) <= 1e-11
        _p3a_worst_5 = max(_p3a_worst_5, float(rel(st.kernel_F(s), p / m0.real)))
    record_property('margin:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:4',
                    float(_p3a_worst_4))
    record_property('limit:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:4',
                    float(1e-11))
    record_property('margin:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:5',
                    float(_p3a_worst_5))
    record_property('limit:test_series_tfm_diffusion_moments_and_transfer_against_the_closed_form:5',
                    float(1e-11))
    assert st.moments.dtype == float and st.moments.shape == (3, 8, 8)


@pytest.mark.parametrize('model', ['transport', 'diffusion'])
def test_series_tfm_per_birth_moments_structure(model, record_property):
    """Per-birth moments M[n, d, b] (non-uniform bins, k = 1.25): equal to
    analytical.slab_element_moments; column sums k [1, T, 2 T^2] (reflecting:
    no leakage); reciprocity h_b M[d, b] = h_d M[b, d]; mean_time = M1/M0 and
    second_moment = M2/M0; a one-bin slab is the infinite medium k [1, T,
    2 T^2]; record() reports k = nu Sigma_f/Sigma_a, the column-sum check,
    the element c2 range and 1/(v Sigma_a)."""
    k = 1.25
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC2, model=model, n_terms=2 ** 12,
                           **mat(k * SA0))
    ref = A.slab_element_moments(EDGES_NU, model=model, n_terms=2 ** 12, **mat(k * SA0))
    assert np.array_equal(st.moments, ref)
    h = np.diff(EDGES_NU)
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for n, want in enumerate((k, k * T0, 2 * k * T0 ** 2)):
        assert rel(st.moments[n].sum(axis=0), np.full(8, want)) <= 1e-13
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(rel(st.moments[n].sum(axis=0), np.full(8, want))))
        X = st.moments[n] * h[None, :]
        assert rel(X, X.T) <= 1e-12
        _p3a_worst_2 = max(_p3a_worst_2, float(rel(X, X.T)))
    record_property('margin:test_series_tfm_per_birth_moments_structure:1',
                    float(_p3a_worst_1))
    record_property('limit:test_series_tfm_per_birth_moments_structure:1',
                    float(1e-13))
    record_property('margin:test_series_tfm_per_birth_moments_structure:2',
                    float(_p3a_worst_2))
    record_property('limit:test_series_tfm_per_birth_moments_structure:2',
                    float(1e-12))
    assert np.allclose(st.mean_time, st.moments[1] / st.moments[0], rtol=1e-15, atol=0)
    record_property('margin:test_series_tfm_per_birth_moments_structure:3',
                    float(rel(st.mean_time, st.moments[1] / st.moments[0])))
    record_property('limit:test_series_tfm_per_birth_moments_structure:3',
                    float(1e-15))
    assert np.allclose(st.second_moment, st.moments[2] / st.moments[0], rtol=1e-15, atol=0)
    record_property('margin:test_series_tfm_per_birth_moments_structure:4',
                    float(rel(st.second_moment, st.moments[2] / st.moments[0])))
    record_property('limit:test_series_tfm_per_birth_moments_structure:4',
                    float(1e-15))
    assert st.k == k and st.n_bins == 8 and st.length == 100.0
    assert np.array_equal(st.x0, h / 100.0) and np.array_equal(st.psi, np.ones(8))
    one = tfm.SlabSeriesTFM([0.0, 20.0], precursors=PREC0, model=model, n_terms=64,
                            **mat(k * SA0))
    assert rel(one.moments[:, 0, 0], k * np.array([1.0, T0, 2 * T0 ** 2])) <= 1e-13
    record_property('margin:test_series_tfm_per_birth_moments_structure:5',
                    float(rel(one.moments[:, 0, 0], k * np.array([1.0, T0, 2 * T0 ** 2]))))
    record_property('limit:test_series_tfm_per_birth_moments_structure:5',
                    float(1e-13))
    rec = st.record()
    c2 = st.moments[0] * st.moments[2] / st.moments[1] ** 2 - 1
    assert rec['k'] == k and rec['column_sum_M0_minus_k_max_abs'] <= 1e-14
    record_property('margin:test_series_tfm_per_birth_moments_structure:6',
                    float(rec['column_sum_M0_minus_k_max_abs']))
    record_property('limit:test_series_tfm_per_birth_moments_structure:6',
                    float(1e-14))
    assert rec['element_c2_min'] == pytest.approx(c2.min(), rel=1e-14)
    record_property('margin:test_series_tfm_per_birth_moments_structure:7',
                    float(abs(rec['element_c2_min']/c2.min()-1)))
    record_property('limit:test_series_tfm_per_birth_moments_structure:7',
                    float(1e-14))
    assert rec['element_c2_max'] == pytest.approx(c2.max(), rel=1e-14)
    record_property('margin:test_series_tfm_per_birth_moments_structure:8',
                    float(abs(rec['element_c2_max']/c2.max()-1)))
    record_property('limit:test_series_tfm_per_birth_moments_structure:8',
                    float(1e-14))
    assert rec['infinite_medium_generation_time_s'] == pytest.approx(T0, rel=1e-15)
    record_property('margin:test_series_tfm_per_birth_moments_structure:9',
                    float(abs(rec['infinite_medium_generation_time_s']/T0-1)))
    record_property('limit:test_series_tfm_per_birth_moments_structure:9',
                    float(1e-15))
    assert (rec['model'], rec['n_bins'], rec['n_terms']) == (model, 8, 2 ** 12)


def test_series_tfm_born_type_arrays(record_property):
    """One speed: production per birth does not depend on the born type.
    nu_bt[t, d, b] = (1 - beta, beta_1, beta_2)_t M0[d, b] x0[b]; delayed
    production of family f = beta_f nu_bt; absorption moments = (Sigma_a/nu
    Sigma_f) M_n x0[b] times the type share; sum of nu_bt = k (unit steady
    birth rate); the moment set is the joint (x0-weighted) normalization."""
    k = 1.25
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC2, n_terms=2 ** 10, **mat(k * SA0))
    share = np.array([1 - 0.0064, 0.0021, 0.0043])
    x0 = np.diff(EDGES_NU) / 100.0
    M = st.moments
    assert np.allclose(st.born_fraction, share, rtol=1e-15, atol=0)
    record_property('margin:test_series_tfm_born_type_arrays:1',
                    float(rel(st.born_fraction, share)))
    record_property('limit:test_series_tfm_born_type_arrays:1', float(1e-15))
    want = share[:, None, None] * M[0][None] * x0[None, None, :]
    assert np.allclose(st.nu_bt, want, rtol=1e-14, atol=0)
    record_property('margin:test_series_tfm_born_type_arrays:2',
                    float(rel(st.nu_bt, want)))
    record_property('limit:test_series_tfm_born_type_arrays:2', float(1e-14))
    assert np.allclose(st.de_bt, want[..., None] * np.array([0.0021, 0.0043]), rtol=1e-14, atol=0)
    record_property('margin:test_series_tfm_born_type_arrays:3',
                    float(rel(st.de_bt, want[..., None] * np.array([0.0021, 0.0043]))))
    record_property('limit:test_series_tfm_born_type_arrays:3', float(1e-14))
    absm = (SA0 / (k * SA0)) * M[None] * share[:, None, None, None] * x0[None, None, None, :]
    assert np.allclose(st.absorption_moments, absm, rtol=1e-14, atol=0)
    record_property('margin:test_series_tfm_born_type_arrays:4',
                    float(rel(st.absorption_moments, absm)))
    record_property('limit:test_series_tfm_born_type_arrays:4', float(1e-14))
    assert abs(st.nu_bt.sum() - k) <= 1e-13
    record_property('margin:test_series_tfm_born_type_arrays:5',
                    float(abs(st.nu_bt.sum()-k)))
    record_property('limit:test_series_tfm_born_type_arrays:5', float(1e-13))
    ms = st.moment_set()
    assert np.allclose(ms.total, M * x0[None, None, :], rtol=1e-15, atol=0)
    record_property('margin:test_series_tfm_born_type_arrays:6',
                    float(rel(ms.total, M * x0[None, None, :])))
    record_property('limit:test_series_tfm_born_type_arrays:6', float(1e-15))
    assert np.allclose(ms.prompt, (1 - 0.0064) * M * x0[None, None, :], rtol=1e-14, atol=0)
    record_property('margin:test_series_tfm_born_type_arrays:7',
                    float(rel(ms.prompt, (1 - 0.0064) * M * x0[None, None, :])))
    record_property('limit:test_series_tfm_born_type_arrays:7', float(1e-14))
    assert ms.delayed_origin == 'tallied'


def test_series_tfm_exact_field_and_its_complement(record_property):
    """kernel_F(0) = 1 and 1 - F(0) = 0; F + (1 - F) = 1; on one bin F =
    1/(1 + sT) and 1 - F = sT/(1 + sT) to 1e-9 relative even at 1e-2 rad/s
    (sT = 4.5e-6: the complement (P(0) - P(s))/P(0) carries a relative
    error of about eps/|sT| = 5e-11 there, as the class docstring states);
    the ExactField declares the series mean and second moments; transfer is
    cached read-only for the last s."""
    one = tfm.SlabSeriesTFM([0.0, 20.0], precursors=PREC0, n_terms=256, **mat())
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for om in (1e-2, 1.0, 1e3):
        s = 1j * om
        assert abs(one.kernel_F(s)[0, 0] / (1 / (1 + s * T0)) - 1) <= 1e-12
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(abs(one.kernel_F(s)[0, 0]/(1/(1+s*T0))-1)))
        assert abs(one.kernel_one_minus_F(s)[0, 0] / (s * T0 / (1 + s * T0)) - 1) <= 1e-9
        _p3a_worst_2 = max(_p3a_worst_2, float(
            abs(one.kernel_one_minus_F(s)[0, 0]/(s*T0/(1+s*T0))-1)))
    record_property('margin:test_series_tfm_exact_field_and_its_complement:1',
                    float(_p3a_worst_1))
    record_property('limit:test_series_tfm_exact_field_and_its_complement:1',
                    float(1e-12))
    record_property('margin:test_series_tfm_exact_field_and_its_complement:2',
                    float(_p3a_worst_2))
    record_property('limit:test_series_tfm_exact_field_and_its_complement:2',
                    float(1e-9))
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC0, n_terms=2 ** 10, **mat())
    assert np.array_equal(st.kernel_F(0), np.ones((8, 8))) and not st.kernel_one_minus_F(0).any()
    _p3a_worst_3 = 0.0
    for s in (3j, 3e3j):
        assert np.max(np.abs(st.kernel_F(s) + st.kernel_one_minus_F(s) - 1)) <= 1e-14
        _p3a_worst_3 = max(_p3a_worst_3,
                           float(np.max(np.abs(st.kernel_F(s)+st.kernel_one_minus_F(s)-1))))
    record_property('margin:test_series_tfm_exact_field_and_its_complement:3',
                    float(_p3a_worst_3))
    record_property('limit:test_series_tfm_exact_field_and_its_complement:3',
                    float(1e-14))
    ef = st.exact_field()
    assert np.array_equal(ef.mean, st.mean_time) and np.array_equal(ef.second, st.second_moment)
    p1 = st.transfer(7j)
    assert st.transfer(7j) is p1 and not p1.flags.writeable
    assert rel(p1, A.slab_element_transfer(7j, EDGES_NU, n_terms=2 ** 10, **mat())) <= 1e-15
    record_property('margin:test_series_tfm_exact_field_and_its_complement:4',
                    float(rel(p1, A.slab_element_transfer(7j, EDGES_NU, n_terms=2 ** 10, **mat()))))
    record_property('limit:test_series_tfm_exact_field_and_its_complement:4',
                    float(1e-15))


@pytest.mark.parametrize('nb', [20, 50])
def test_series_tfm_complement_accuracy_near_dc_on_the_v8_meshes(nb, record_property):
    """1 - F on the V8 meshes (diffusion, so that a cancellation-free
    reference exists: G_n(0) - G_n(s) = (s/v) G_n(0) G_n(s) per mode, summed
    here): kernel_one_minus_F is accurate to <= 1e-7 relative and 1e-11
    absolute at 1e-2..10 rad/s. Measured 1.7e-8 (20 bins) and 2.8e-8 (50
    bins) relative at 1e-2 rad/s on the far elements (the subtraction P(0) -
    P(s) cancels against the series' own rounding), not the 2e-11 of the
    one-bin case."""
    e = np.linspace(0.0, L0, nb + 1)
    h = np.diff(e)
    st = tfm.SlabSeriesTFM(e, precursors=PREC0, model='diffusion', n_terms=2 ** 14, **mat())
    B, Cn = A.slab_bin_cosines(e, 2 ** 14)
    g0 = 1.0 / (D0 * B ** 2 + SA0)
    worst = 0.0
    _p3a_worst_1 = 0.0
    for om in (1e-2, 1e-1, 1.0, 10.0):
        s = 1j * om
        dg = (s / V0) * g0 / (D0 * B ** 2 + SA0 + s / V0)
        dP = (NSF0 / L0) * (np.outer(h, h) * dg[0] + 2 * (Cn[1:].T * dg[1:]) @ Cn[1:]) / h[None, :]
        ref = dP / st.moments[0]
        got = st.kernel_one_minus_F(s)
        assert np.max(np.abs(got - ref)) <= 1e-11
        _p3a_worst_1 = max(_p3a_worst_1, float(np.max(np.abs(got-ref))))
        worst = max(worst, float(np.max(np.abs(got / ref - 1))))
    record_property('margin:test_series_tfm_complement_accuracy_near_dc_on_the_v8_meshes:1',
                    float(_p3a_worst_1))
    record_property('limit:test_series_tfm_complement_accuracy_near_dc_on_the_v8_meshes:1',
                    float(1e-11))
    assert worst <= 1e-7
    record_property('margin:test_series_tfm_complement_accuracy_near_dc_on_the_v8_meshes:2',
                    float(worst))
    record_property('limit:test_series_tfm_complement_accuracy_near_dc_on_the_v8_meshes:2',
                    float(1e-7))


def own_two_moment_F(M, s):
    """The two_moment element kernel from (M0, M1, M2), written here:
    T = M1/M0, c2 = M0 M2/M1^2 - 1; c2 >= 1: balanced-means hyperexponential
    p1 = (1 + sqrt((c2 - 1)/(c2 + 1)))/2, p2 = 1 - p1, means T/(2 p_i);
    0 < c2 < 1: gamma with shape 1/c2 and scale T c2."""
    m0, m1, m2 = M
    T = m1 / m0
    c2 = m0 * m2 / m1 ** 2 - 1
    out = np.empty(m0.shape, dtype=complex)
    h = c2 >= 1
    r = np.sqrt((c2[h] - 1) / (c2[h] + 1))
    p1 = (1 + r) / 2
    p2 = 1 - p1
    out[h] = p1 / (1 + s * T[h] / (2 * p1)) + p2 / (1 + s * T[h] / (2 * p2))
    g = ~h
    assert np.all(c2[g] > 1e-6)
    out[g] = (1 + s * T[g] * c2[g]) ** (-1 / c2[g])
    return out


def own_mesh_tfm(P_of_s, M0, k, x0, omega, prec, src_w, det_w):
    """Mesh TFM of a slab from element transfers P(s) (dest, born): births z =
    (N/k) P z + q, q = N w p0 (nu mode; p0 = M0 x0/k the steady production) or
    w x0 (source); production = P z/k (+ w p0 for the nu mode). Returns K[omega,
    detector, mode] for detectors (births, production, births own, production
    own) on the region det_w and modes (nu, source) on src_w."""
    n = x0.size
    p0 = (M0 @ x0) / k
    out = np.empty((len(omega), 4, 2), dtype=complex)
    for i, om in enumerate(omega):
        s = 1j * om
        N = emission(s, prec)
        P = P_of_s(s)
        Am = np.eye(n) - N * P / k
        for mi, q in enumerate((N * src_w * p0, src_w * x0)):
            z = np.linalg.solve(Am, q)
            prod = P @ z / k + (src_w * p0 if mi == 0 else 0.0)
            b, p = det_w @ z, det_w @ prod
            out[i, :, mi] = [b, p, b / (det_w @ x0), p / (det_w @ p0)]
    return out


def _mesh_modes_dets(n):
    reg = np.zeros(n, dtype=bool)
    reg[[1, 2, 5]] = True
    dreg = np.zeros(n, dtype=bool)
    dreg[[0, 2, 6]] = True
    modes = [tfm.ProductionScalingMode(region=reg, label='r'),
             tfm.SourceMode(region=reg, label='r')]
    dets = [tfm.Detector('births', region=dreg, label='d'),
            tfm.Detector('production', region=dreg, label='d'),
            tfm.Detector('births', region=dreg, normalize='own', label='d'),
            tfm.Detector('production', region=dreg, normalize='own', label='d')]
    return reg.astype(float), dreg.astype(float), modes, dets


@pytest.mark.parametrize('k', [1.0, 1.25])
@pytest.mark.parametrize('policy', ['exact', 'two_moment'])
def test_series_tfm_operator_equals_an_independent_mesh_tfm(policy, k, record_property):
    """SlabSeriesTFM.operator('pooled', policy) solved by msrnoise.tfm against
    the mesh TFM written here (two families, non-uniform bins, regional nu and
    source modes, births and production detectors, absolute and own): 'exact'
    with the series element transfers, 'two_moment' with my own H2/gamma
    kernels from the series moments; <= 1e-11 relative; the operator's
    Perron root is k = nu Sigma_f/Sigma_a to 1e-14; provenance names the
    series."""
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC2, n_terms=2 ** 12, **mat(k * SA0))
    w_src, w_det, modes, dets = _mesh_modes_dets(8)
    om = np.array([0.01, 0.3, 10.0, 300.0, 1e4])
    op = st.operator('pooled', policy)
    assert abs(op.k / k - 1) <= 1e-14
    record_property('margin:test_series_tfm_operator_equals_an_independent_mesh_tfm:1',
                    float(abs(op.k/k-1)))
    record_property('limit:test_series_tfm_operator_equals_an_independent_mesh_tfm:1',
                    float(1e-14))
    assert op.provenance['source'] == 'slab_series' and op.provenance['k_exact'] == k
    assert op.provenance['fingerprint'] == st.fingerprint
    K = tfm.solve(op, om, modes, dets).K
    if policy == 'exact':
        P_of_s = lambda s: A.slab_element_transfer(s, EDGES_NU, n_terms=2 ** 12,  # noqa: E731
                                                   **mat(k * SA0))
    else:
        P_of_s = lambda s: st.moments[0] * own_two_moment_F(st.moments, s)  # noqa: E731
    mine = own_mesh_tfm(P_of_s, st.moments[0], k, np.diff(EDGES_NU) / 100.0, om, PREC2,
                        w_src, w_det)
    assert rel(K, mine) <= 1e-11
    record_property('margin:test_series_tfm_operator_equals_an_independent_mesh_tfm:2',
                    float(rel(K, mine)))
    record_property('limit:test_series_tfm_operator_equals_an_independent_mesh_tfm:2',
                    float(1e-11))


def test_series_tfm_one_bin_operators_are_the_infinite_medium(record_property):
    """One bin: c2 = 1 (exponential flight), so two_moment = exact and the
    uniform nu/source responses are the infinite-medium point kinetics:
    births = N w/(1 - N/(1 + sT)) (nu), 1/(1 - N/(1 + sT)) (source)."""
    one = tfm.SlabSeriesTFM([0.0, 20.0], precursors=PREC0, n_terms=256, **mat())
    om = np.logspace(-1, 4, 11)
    s = 1j * om
    modes = [tfm.ProductionScalingMode(), tfm.SourceMode()]
    dets = [tfm.Detector('births')]
    N = emission(s)
    pk = np.stack([N / (1 - N / (1 + s * T0)), 1 / (1 - N / (1 + s * T0))], axis=1)
    _p3a_worst_1 = 0.0
    for pol in ('exact', 'two_moment'):
        K = tfm.solve(one.operator('pooled', pol), om, modes, dets).K[:, 0, :]
        assert rel(K, pk) <= 1e-10
        _p3a_worst_1 = max(_p3a_worst_1, float(rel(K, pk)))
    record_property('margin:test_series_tfm_one_bin_operators_are_the_infinite_medium:1',
                    float(_p3a_worst_1))
    record_property('limit:test_series_tfm_one_bin_operators_are_the_infinite_medium:1',
                    float(1e-10))


def diffusion_continuous_cf(om, L, src, dets, nsf, prec=PREC0, sa=SA0, D=D0):
    """Continuous (mesh-free) diffusion response per unit steady total birth
    rate, derived here: births z = N (sa phi + w/L) for the nu mode on
    ``src`` (production normalized by k = nsf/sa is sa phi; the direct term
    w/L) or z = N sa phi + w/L for the source mode, with -D phi'' + (sa + s/v)
    phi = z, so -D phi'' + mu phi = c 1_src, mu = sa (1 - N) + s/v, c = N/L
    (nu) or 1/L (source). Returns {mode: (births, production)} on the
    detector intervals."""
    s = 1j * om
    N = emission(s, prec)
    kap = np.sqrt((sa * (1 - N) + s / V0) / D)
    out = {}
    for mode in ('nu', 'source'):
        c = (N if mode == 'nu' else 1.0) / L
        b, p = [], []
        for a1, a2 in dets:
            phi = c * _gint(a1, a2, src[0], src[1], kap, L, D)
            ov = max(0.0, min(a2, src[1]) - max(a1, src[0])) / L
            if mode == 'nu':
                p.append(sa * phi + ov)
                b.append(N * (sa * phi + ov))
            else:
                p.append(sa * phi)
                b.append(N * sa * phi + ov)
        out[mode] = (np.array(b), np.array(p))
    return out


def _region(edges, lo, hi):
    return (edges[:-1] >= lo - 1e-9) & (edges[1:] <= hi + 1e-9)


DET_IV = [(10.0 * j, 10.0 * (j + 1)) for j in range(10)]


@pytest.mark.parametrize('k', [1.0, 1.25])
@pytest.mark.parametrize('src', [(0.0, 10.0), (30.0, 45.0)])
def test_continuous_diffusion_response_against_the_closed_form(src, k, record_property):
    """continuous_response of the diffusion series (20 bins of 5 cm; 2^13
    modes) against the closed form: nu and source modes on a region, births
    and production on the ten 10-cm regions, absolute and own (own = absolute
    / (h/L) of the detector region), 0.1..1e4 rad/s, k = 1 and 1.25:
    <= 1e-10 relative. The indicator series of the births (analytical) is
    1e-5 off at this N: the births are formed by the identity."""
    e = np.linspace(0.0, L0, 21)
    st = tfm.SlabSeriesTFM(e, precursors=PREC0, model='diffusion', n_terms=2 ** 13,
                           **mat(k * SA0))
    reg = _region(e, *src)
    modes = [tfm.ProductionScalingMode(region=reg, label='r'),
             tfm.SourceMode(region=reg, label='r')]
    dets = [tfm.Detector(kind, region=_region(e, lo, hi), normalize=nz, label=f'{lo:g}')
            for nz in ('absolute', 'own') for kind in ('births', 'production')
            for lo, hi in DET_IV]
    om = np.array([0.1, 1.0, 10.0, 100.0, 1e3, 1e4])
    r = st.continuous_response(om, modes, dets)
    assert r['K'].shape == (6, 40, 2) and r['model'] == 'diffusion' and r['n_terms'] == 2 ** 13
    assert r['detectors'] == [d.name for d in dets] and r['modes'] == [m.name for m in modes]
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for i, o in enumerate(om):
        cf = diffusion_continuous_cf(o, L0, src, DET_IV, k * SA0)
        for mi, mode in enumerate(('nu', 'source')):
            b, p = cf[mode]
            ab = np.concatenate([b, p])
            assert rel(r['K'][i, :20, mi], ab) <= 1e-10, (o, mode)
            _p3a_worst_1 = max(_p3a_worst_1, float(rel(r['K'][i, :20, mi], ab)))
            assert rel(r['K'][i, 20:, mi], ab / 0.1) <= 1e-10, (o, mode)
            _p3a_worst_2 = max(_p3a_worst_2, float(rel(r['K'][i, 20:, mi], ab / 0.1)))
    record_property('margin:test_continuous_diffusion_response_against_the_closed_form:1',
                    float(_p3a_worst_1))
    record_property('limit:test_continuous_diffusion_response_against_the_closed_form:1',
                    float(1e-10))
    record_property('margin:test_continuous_diffusion_response_against_the_closed_form:2',
                    float(_p3a_worst_2))
    record_property('limit:test_continuous_diffusion_response_against_the_closed_form:2',
                    float(1e-10))
    raw = A.slab_series_response(om, e, reg.astype(float), precursors=PREC0, model='diffusion',
                                 n_terms=2 ** 13, **mat(k * SA0))['births']
    rawd = np.stack([raw[:, _region(e, lo, hi)].sum(axis=1) for lo, hi in DET_IV], axis=1)
    ref = np.stack([diffusion_continuous_cf(o, L0, src, DET_IV, k * SA0)['nu'][0] for o in om])
    assert rel(rawd, ref) >= 1e-6
    record_property('margin:test_continuous_diffusion_response_against_the_closed_form:3',
                    float(rel(rawd, ref)))
    record_property('limit:test_continuous_diffusion_response_against_the_closed_form:3',
                    float(1e-6))


@pytest.mark.parametrize('model', ['diffusion', 'transport'])
def test_births_identity_converges_faster_than_the_indicator_series(model, record_property):
    """Births of the regional nu mode on the ten 10-cm regions (20 bins):
    through the identity births = N(s) x production (continuous_response) the
    error falls by >= 7x (diffusion, 1/N^3) or >= 3.5x (transport, 1/N^2)
    per doubling of N = 2^8..2^11; the indicator cosine series of the births
    (analytical.slab_series_response) falls only ~2x (1/N) and is >= 100x
    larger at N = 2^11. Reference: the closed form (diffusion) or the
    identity at 2^16 (transport)."""
    e = np.linspace(0.0, L0, 21)
    reg = _region(e, 0.0, 10.0)
    om = np.array([0.3, 30.0, 3e3])
    mode = tfm.ProductionScalingMode(region=reg, label='r')
    dets = [tfm.Detector('births', region=_region(e, lo, hi), label=f'{lo:g}') for lo, hi in DET_IV]
    if model == 'diffusion':
        ref = np.stack([diffusion_continuous_cf(o, L0, (0.0, 10.0), DET_IV, NSF0)['nu'][0]
                        for o in om])
    else:
        ref = tfm.SlabSeriesTFM(e, precursors=PREC0, model=model, n_terms=2 ** 16,
                                **mat()).continuous_response(om, [mode], dets)['K'][:, :, 0]
    ident, ind = [], []
    for N in (2 ** 8, 2 ** 9, 2 ** 10, 2 ** 11):
        st = tfm.SlabSeriesTFM(e, precursors=PREC0, model=model, n_terms=N, **mat())
        ident.append(rel(st.continuous_response(om, [mode], dets)['K'][:, :, 0], ref))
        raw = A.slab_series_response(om, e, reg.astype(float), precursors=PREC0, model=model,
                                     n_terms=N, **mat())['births']
        ind.append(rel(np.stack([raw[:, _region(e, lo, hi)].sum(axis=1)
                                 for lo, hi in DET_IV], axis=1), ref))
    ident, ind = np.array(ident), np.array(ind)
    fast = 7.0 if model == 'diffusion' else 3.5
    assert np.all(ident[:-1] / ident[1:] >= fast), ident
    record_property('margin:test_births_identity_converges_faster_than_the_indicator_series:1',
                    float(np.min(ident[:-1]/ident[1:])/fast))
    record_property('limit:test_births_identity_converges_faster_than_the_indicator_series:1',
                    float(1.0))
    assert np.all((ind[:-1] / ind[1:] >= 1.8) & (ind[:-1] / ind[1:] <= 2.2)), ind
    record_property('margin:test_births_identity_converges_faster_than_the_indicator_series:2',
                    float(np.max(ind[:-1]/ind[1:])/2.2))
    record_property('limit:test_births_identity_converges_faster_than_the_indicator_series:2',
                    float(1.0))
    assert ind[-1] >= 100 * ident[-1]
    record_property('margin:test_births_identity_converges_faster_than_the_indicator_series:3',
                    float(ind[-1]/ident[-1]/100))
    record_property('limit:test_births_identity_converges_faster_than_the_indicator_series:3',
                    float(1.0))


def test_continuous_uniform_transport_response_is_point_kinetics(record_property):
    """Uniform nu and source modes excite only the flat mode (transport
    series, non-uniform bins): births on a detector region = (h_D/L) x the
    infinite-medium kinetics; the same physical detectors integrated on two
    meshes agree to 1e-12."""
    om = np.logspace(-1, 4, 11)
    s = 1j * om
    N = emission(s)
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC0, n_terms=2 ** 12, **mat())
    dmask = np.zeros(8, dtype=bool)
    dmask[[1, 4, 7]] = True
    hD = np.diff(EDGES_NU)[dmask].sum() / 100.0
    r = st.continuous_response(om, [tfm.ProductionScalingMode(), tfm.SourceMode()],
                               [tfm.Detector('births', region=dmask, label='d'),
                                tfm.Detector('production', region=dmask, label='d')])['K']
    g = 1 / (1 - N / (1 + s * T0))
    assert rel(r[:, 0, 0], hD * N * g) <= 1e-11
    record_property('margin:test_continuous_uniform_transport_response_is_point_kinetics:1',
                    float(rel(r[:, 0, 0], hD * N * g)))
    record_property('limit:test_continuous_uniform_transport_response_is_point_kinetics:1',
                    float(1e-11))
    assert rel(r[:, 0, 1], hD * g) <= 1e-11
    record_property('margin:test_continuous_uniform_transport_response_is_point_kinetics:2',
                    float(rel(r[:, 0, 1], hD * g)))
    record_property('limit:test_continuous_uniform_transport_response_is_point_kinetics:2',
                    float(1e-11))
    assert rel(r[:, 1, 0], hD * g) <= 1e-11                    # nu mode: births = N x production
    record_property('margin:test_continuous_uniform_transport_response_is_point_kinetics:3',
                    float(rel(r[:, 1, 0], hD * g)))
    record_property('limit:test_continuous_uniform_transport_response_is_point_kinetics:3',
                    float(1e-11))
    e20, e50 = np.linspace(0, L0, 21), np.linspace(0, L0, 51)
    out = []
    for e in (e20, e50):
        sx = tfm.SlabSeriesTFM(e, precursors=PREC0, n_terms=2 ** 12, **mat())
        out.append(sx.continuous_response(
            om, [tfm.ProductionScalingMode(region=_region(e, 0, 10), label='r')],
            [tfm.Detector('births', region=_region(e, lo, hi), label=f'{lo:g}')
             for lo, hi in DET_IV])['K'])
    assert rel(out[0], out[1]) <= 1e-12
    record_property('margin:test_continuous_uniform_transport_response_is_point_kinetics:4',
                    float(rel(out[0], out[1])))
    record_property('limit:test_continuous_uniform_transport_response_is_point_kinetics:4',
                    float(1e-12))


def test_series_tfm_mesh_term_order_through_the_class(record_property):
    """The exact-kernel mesh TFM of the class (10, 20, 40 bins) against its
    continuous response on ten 10-cm births detectors (nu mode on x < 50 cm):
    the TFM mesh term falls with order in [1.7, 2.3] at 1..1e3 rad/s."""
    om = np.array([1.0, 10.0, 100.0, 1000.0])
    e10 = np.linspace(0, L0, 11)
    ref = tfm.SlabSeriesTFM(e10, precursors=PREC0, n_terms=2 ** 16, **mat()).continuous_response(
        om, [tfm.ProductionScalingMode(region=_region(e10, 0, 50), label='r')],
        [tfm.Detector('births', region=_region(e10, lo, hi), label=f'{lo:g}')
         for lo, hi in DET_IV])['K']
    errs = []
    for m in (10, 20, 40):
        e = np.linspace(0, L0, m + 1)
        st = tfm.SlabSeriesTFM(e, precursors=PREC0, n_terms=2 ** 14, **mat())
        K = tfm.solve(st.operator('pooled', 'exact'), om,
                      [tfm.ProductionScalingMode(region=_region(e, 0, 50), label='r')],
                      [tfm.Detector('births', region=_region(e, lo, hi), label=f'{lo:g}')
                       for lo, hi in DET_IV]).K
        errs.append([rel(K[i], ref[i]) for i in range(om.size)])
    errs = np.array(errs)
    assert np.all(errs[0] > 1e-3)
    record_property('margin:test_series_tfm_mesh_term_order_through_the_class:1',
                    float(np.min(errs[0])/1e-3))
    record_property('limit:test_series_tfm_mesh_term_order_through_the_class:1',
                    float(1.0))
    orders = np.log2(errs[:-1] / errs[1:])
    assert np.all((orders >= 1.7) & (orders <= 2.3)), orders
    record_property('margin:test_series_tfm_mesh_term_order_through_the_class:2',
                    float(np.max(orders)/2.3))
    record_property('limit:test_series_tfm_mesh_term_order_through_the_class:2',
                    float(1.0))


def test_series_tfm_fingerprint_and_record():
    """The fingerprint is a sha256 of the defining inputs: equal for equal
    inputs, different for another N, model or precursor set."""
    kw = dict(precursors=PREC0, n_terms=2 ** 8, **mat())
    a = tfm.SlabSeriesTFM(EDGES_NU, **kw)
    assert a.fingerprint == tfm.SlabSeriesTFM(EDGES_NU, **kw).fingerprint
    assert len(a.fingerprint) == 64 and int(a.fingerprint, 16) >= 0
    others = [tfm.SlabSeriesTFM(EDGES_NU, **dict(kw, n_terms=2 ** 9)),
              tfm.SlabSeriesTFM(EDGES_NU, model='diffusion', **kw),
              tfm.SlabSeriesTFM(EDGES_NU, **dict(kw, precursors=PREC2)),
              tfm.SlabSeriesTFM(EDGES_NU, n_terms_moments=2 ** 9,
                                **{k: v for k, v in kw.items()})]
    assert len({a.fingerprint, *(o.fingerprint for o in others)}) == 5
    assert a.record()['fingerprint'] == a.fingerprint


SERIES_REFUSALS = [
    ('model', dict(model='p1'), ValueError, 'model must be one of'),
    ('no_precursors', dict(precursors=[]), ValueError, 'at least one precursor family'),
    ('vector_beta', dict(precursors=[{'beta': [0.0064], 'lambda': 0.0784}]), ValueError,
     'scalar beta and lambda'),
    ('no_fission', dict(nu_sigma_f=0.0), ValueError, 'nu_sigma_f must be positive'),
    ('edges', dict(edges=[1.0, 2.0]), ValueError, 'start at 0'),
    ('terms', dict(n_terms=0), ValueError, 'positive integer'),
]


@pytest.mark.parametrize('cid,over,exc,match', SERIES_REFUSALS, ids=[c[0] for c in SERIES_REFUSALS])
def test_series_tfm_refusals(cid, over, exc, match):
    kw = dict(edges=EDGES_NU, precursors=PREC0, n_terms=64, **mat())
    kw.update(over)
    edges = kw.pop('edges')
    with pytest.raises(exc, match=match):
        tfm.SlabSeriesTFM(edges, **kw)


def test_series_tfm_operator_and_response_refusals():
    """No histogram kernels; the continuous response knows the all-type nu
    mode and the source mode (no state vector) on births/production
    detectors without electronics only."""
    st = tfm.SlabSeriesTFM(EDGES_NU, precursors=PREC0, n_terms=64, **mat())
    for pol in ('binned_moment>two_moment', 'binned>exact'):
        with pytest.raises(ValueError, match='no histogram'):
            st.operator('pooled', pol)
    d = [tfm.Detector('births')]
    bad_modes = [tfm.ProductionScalingMode(types='prompt'),
                 tfm.SourceMode(state_vector=np.ones(8)),
                 tfm.AbsorptionMode(),
                 tfm.BirthsScalingTFMBStep()]
    for m, match in zip(bad_modes, ('scales every type', 'state_vector', 'no series form',
                                    'no series form')):
        with pytest.raises(ValueError, match=match):
            st.continuous_response([1.0], [m], d)
    for det in (tfm.Detector('absorption'), tfm.Detector('births', electronics={'gain': 2.0})):
        with pytest.raises(ValueError, match='births or production without electronics'):
            st.continuous_response([1.0], [tfm.SourceMode()], [det])


# ============================================================== ReplicaPool

def test_replica_pool_is_public_and_the_old_name_is_an_alias():
    assert tfm.ReplicaPool is U.ReplicaPool is U._Pool
    assert 'ReplicaPool' in tfm.__all__ and 'holm_sidak' in tfm.__all__
    assert 'SlabSeriesTFM' in tfm.__all__ and 'PROCEDURES' in tfm.__all__
    assert tfm.SlabSeriesTFM.__module__ == 'msrnoise.tfm.manufactured'
    assert U.ReplicaPool.ARRAYS == ('nu_bt', 'de_bt', 'rows', 'absorption')
    src = (ROOT / 'tools' / 'tfm_c_attribution.py').read_text()
    assert 'from msrnoise.tfm.uncertainty import ReplicaPool' in src and '_Pool' not in src


def test_replica_pool_inputs_are_the_replica_means(tmp_path, record_property):
    """Three synthetic MG replicas (two families, mesh X3): the pooled
    born-type arrays, rows, absorption and moments are the means of the
    replicas' operator inputs (summed in replica order, divided by 3), the
    decay constants sum(decay_rate)/sum(delayed production); mixing meshes
    refuses."""
    from msrnoise.tfm.operator import operator_inputs
    reps = [tfm.open_artifact(P6.make_mg_eigen(tmp_path, C=2, seed=s).root) for s in (1, 2, 3)]
    inps = [operator_inputs(ds, 'X3') for ds in reps]
    pool = tfm.ReplicaPool()
    for ds, inp in zip(reps, inps):
        pool.add(inp, ds.label)
    got = pool.inputs()
    for k in ('nu_bt', 'de_bt', 'rows', 'absorption'):
        want = (np.asarray(inps[0][k]) + np.asarray(inps[1][k]) + np.asarray(inps[2][k])) / 3
        assert np.array_equal(got[k], want), k
    for part in ('prompt', 'total', 'delayed'):
        want = sum(getattr(i['moments'], part) for i in inps) / 3
        assert np.allclose(getattr(got['moments'], part), want, rtol=1e-15, atol=0), part
    record_property('margin:test_replica_pool_inputs_are_the_replica_means:1',
                    float(max(rel(getattr(got['moments'], part),
                                  sum(getattr(i['moments'], part) for i in inps) / 3)
                              for part in ('prompt', 'total', 'delayed'))))
    record_property('limit:test_replica_pool_inputs_are_the_replica_means:1',
                    float(1e-15))
    lam = sum(np.asarray(i['decay_rate']) for i in inps) / sum(np.asarray(i['delayed_global'])
                                                                for i in inps)
    assert np.allclose(got['lam'], lam, rtol=1e-15, atol=0)
    record_property('margin:test_replica_pool_inputs_are_the_replica_means:2',
                    float(rel(got['lam'], lam)))
    record_property('limit:test_replica_pool_inputs_are_the_replica_means:2',
                    float(1e-15))
    assert got['provenance']['n_pooled'] == 3
    assert got['provenance']['pooled_replicas'] == [ds.label for ds in reps]
    other = tfm.ReplicaPool()
    other.add(inps[0], 'a')
    with pytest.raises(tfm.TFMDataError, match='differ in kind'):
        other.add(operator_inputs(reps[1], 'Q4'), 'b')
    with pytest.raises(ValueError, match='nothing pooled'):
        tfm.ReplicaPool().inputs()


# ============================================================ mg-gates CLI

def test_mg_gates_help_lists_its_options_and_exit_codes(capsys):
    """mg-gates --help names its three options; the tool's --help lists the
    subcommand with its exit codes (0 pass, 1 a gate fails, 2 invalid)."""
    with pytest.raises(SystemExit) as e:
        TC.main(['mg-gates', '--help'])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for opt in ('--campaign-dir', '--config', '--out-dir'):
        assert opt in out
    assert 'its sha256 must equal the campaign record' in ' '.join(out.split())
    with pytest.raises(SystemExit) as e:
        TC.main(['--help'])
    top = ' '.join(capsys.readouterr().out.split())
    assert e.value.code == 0 and 'mg-gates' in top
    assert 'exit 0 every gate passes, 1 a gate fails, 2 invalid' in top
    assert '(mg-gates: 0 every gate passes, 1 a gate fails)' in top


@pytest.mark.parametrize('argv', [['mg-gates'], ['mg-gates', '--campaign-dir', 'x'],
                                  ['mg-gates', '--campaign-dir', 'x', '--config', 'y']],
                         ids=['none', 'no_config', 'no_out_dir'])
def test_mg_gates_missing_arguments_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as e:
        TC.main(argv)
    assert e.value.code == 2


def _syn_campaign(tmp, *, seeds=tuple(range(1, 11)), campaign='V7', label='production',
                  phase='TFM-C P6', config_sha=None, material=None, consts=None, skip=(),
                  cfg_campaign=None, record=None):
    """A synthetic campaign: config YAML (the baseline material unless
    given; no fixed source), campaign.json (with the config's budget and
    seeds, as mg-run writes them; ``record`` edits it), deck/mg_model.json
    with the material constants, eig_seed<s>/export synthetic MG replicas
    (C = 1, meshes X3/Q4)."""
    root = Path(tmp) / 'camp'
    root.mkdir(parents=True)
    matp = P6.MAT_BASE if material is None else P6._yaml_dump(Path(tmp) / 'mat.yaml', material)
    cfg = P6._base_cfg(matp, campaign=cfg_campaign or campaign)
    cfg['eigenvalue']['seeds'] = list(seeds)
    del cfg['fixed_source']
    cfg_path = P6._yaml_dump(Path(tmp) / 'cfg.yaml', cfg)
    rec = {'phase': phase, 'label': label, 'campaign': campaign, 'seeds': list(seeds),
           'config': {'path': str(cfg_path), 'sha256': config_sha or sha256(cfg_path)},
           'budget_source': 'config',
           'budget': {'particles': 200, 'inactive': 2, 'active': 3, 'batches': 5}}
    if record is not None:
        record(rec)
    (root / 'campaign.json').write_text(json.dumps(rec))
    import yaml
    c = TC.material_constants(yaml.safe_load(Path(matp).read_text()))
    if consts:
        c.update(consts)
    (root / 'deck').mkdir()
    (root / 'deck' / 'mg_model.json').write_text(json.dumps({'constants': c}))
    for s in seeds:
        if s not in skip:
            P6.make_mg_eigen(root, C=1, seed=s, name=f'eig_seed{s}')
    return root, cfg_path


def _gates(camp, cfg, out, capsys):
    rc = TC.main(['mg-gates', '--campaign-dir', str(camp), '--config', str(cfg),
                  '--out-dir', str(out)])
    return rc, capsys.readouterr()


def _one_family_material(nsf=1.0e-2, prec=None):
    m = P6._material(name='one', D=1.0, prec=prec or [{'beta': 0.0064, 'lambda': 0.0784}])
    m['medium'].update(sigma_a=1.0e-2, nu_sigma_f=nsf, v=2.2e+5)
    return m


GATES_REFUSALS = [
    ('config_sha', dict(config_sha='0' * 64), 'is not the config of the campaign'),
    ('not_production', dict(label='pilot'), 'not a TFM-C P6 production campaign record'),
    ('wrong_phase', dict(phase='TFM-C P5'), 'not a TFM-C P6 production campaign record'),
    ('campaign_mismatch', dict(campaign='V8', cfg_campaign='V7'), "campaign 'V8' vs config 'V7'"),
    ('not_v7_v8', dict(campaign='T'), 'V7 or V8 required'),
    ('deck_constants', dict(consts={'sigma_a': 1.1e-2}), 'constants differ from the material'),
    ('k_inf', dict(material=_one_family_material(nsf=1.1e-2)), 'one family and k_inf = 1'),
    ('two_families', dict(material=_one_family_material(
        prec=[{'beta': 0.002, 'lambda': 0.05}, {'beta': 0.0044, 'lambda': 1.2}])),
     'one family and k_inf = 1'),
    ('few_replicas', dict(seeds=(1, 2, 3)), '3 replicas < 10'),
    ('missing_export', dict(skip=(4,)), 'eig_seed4'),
]


@pytest.mark.parametrize('cid,kw,match', GATES_REFUSALS, ids=[c[0] for c in GATES_REFUSALS])
def test_mg_gates_refusals_exit_2_and_write_nothing(tmp_path, capsys, cid, kw, match):
    camp, cfg = _syn_campaign(tmp_path, **kw)
    out = tmp_path / 'out'
    rc, cap = _gates(camp, cfg, out, capsys)
    assert rc == 2 and 'tfm_c failed' in cap.err and match in cap.err, cap.err
    assert not out.exists()


def _budget(**kw):
    return lambda r: r['budget'].update(kw)


#: F26 (TASK-20261223-01, REV-53b2669-601): a campaign.json labeled production
#: whose budget or seeds are not the config's.
BUDGET_REFUSALS = {
    'source_override': lambda r: r.update(budget_source='override (pilot)'),
    'source_absent': lambda r: r.pop('budget_source'),
    'source_null': lambda r: r.update(budget_source=None),
    'particles': _budget(particles=199),
    'inactive': _budget(inactive=1),
    'active': _budget(active=4),
    'batches': _budget(batches=6),
    'fewer_batches_in_all': _budget(inactive=1, batches=4),
    'budget_absent': lambda r: r.pop('budget'),
    'budget_null': lambda r: r.update(budget=None),
    'one_key_absent': lambda r: r['budget'].pop('batches'),
    'seeds_subset': lambda r: r.update(seeds=list(range(1, 11))[:-1]),
    'seeds_superset': lambda r: r.update(seeds=list(range(1, 12))),
    'seeds_other': lambda r: r.update(seeds=list(range(2, 12))),
    'seeds_repeated': lambda r: r.update(seeds=[1, 1] + list(range(3, 11))),
    'seeds_order': lambda r: r.update(seeds=list(range(10, 0, -1))),
    'seeds_absent': lambda r: r.pop('seeds'),
}


@pytest.mark.parametrize('campaign', ['V7', 'V8'])
@pytest.mark.parametrize('case', ['control', *BUDGET_REFUSALS])
def test_f26_mg_gates_refuses_another_budget_than_the_configs(tmp_path, capsys, monkeypatch, case, campaign):
    """F26 (M68, M69, M70): V7 and V8 are scored only on a campaign whose
    budget_source is 'config' and whose particles, inactive, active,
    batches and seeds are the config's; else exit 2 with nothing written.
    The ten exports are there in every case, so only the record differs."""
    monkeypatch.setattr(TC, '_' + campaign.lower(),
                        lambda ctx: {'gates': {'g': {'pass': True}}, 'reports': {}, 'arrays': {'a': np.eye(2)}})
    camp, cfg = _syn_campaign(tmp_path, campaign=campaign, record=BUDGET_REFUSALS.get(case))
    out = tmp_path / 'out'
    rc, cap = _gates(camp, cfg, out, capsys)
    if case == 'control':
        assert rc == 0 and (out / 'manifest.json').is_file(), cap.err
    else:
        assert rc == 2 and 'not the budget of the config' in cap.err, cap.err
        assert not out.exists()


def test_mg_gates_refuses_a_missing_campaign_record(tmp_path, capsys):
    camp, cfg = _syn_campaign(tmp_path)
    (camp / 'campaign.json').unlink()
    rc, cap = _gates(camp, cfg, tmp_path / 'out', capsys)
    assert rc == 2 and 'campaign.json' in cap.err and not (tmp_path / 'out').exists()


def test_mg_gates_v7_campaign_without_its_meshes_exits_2(tmp_path, capsys):
    """Ten valid replicas whose meshes are X3/Q4, not V7's B1/B4: scoring
    fails (exit 2, invalid execution), nothing is written."""
    camp, cfg = _syn_campaign(tmp_path)
    rc, cap = _gates(camp, cfg, tmp_path / 'out', capsys)
    assert rc == 2 and 'tfm_c failed' in cap.err and 'B1' in cap.err
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('name', TC.GATES_NAMES)
def test_mg_gates_refuses_existing_outputs(tmp_path, capsys, name):
    """Outputs are append-only: an out dir holding any of gates.json,
    gates_arrays.npz, manifest.json is refused (exit 2) before anything is
    read, and the file is left as it was."""
    camp, cfg = _syn_campaign(tmp_path)
    out = tmp_path / 'out'
    out.mkdir()
    (out / name).write_text('keep')
    rc, cap = _gates(camp, cfg, out, capsys)
    assert rc == 2 and 'append-only' in cap.err
    assert (out / name).read_text() == 'keep' and sorted(p.name for p in out.iterdir()) == [name]


def _stub(results):
    seen = {}

    def run(ctx):
        seen['ctx'] = ctx
        return {'gates': {k: {'pass': v, 'value': 1.5} for k, v in results.items()},
                'reports': {'note': 'stub'}, 'arrays': {'a': np.arange(3.0), 'b': np.eye(2)}}
    return run, seen


@pytest.mark.parametrize('results,rc_want', [({'V7.one': True, 'V7.two': True}, 0),
                                             ({'V7.one': True, 'V7.two': False}, 1)],
                         ids=['all_pass', 'one_fails'])
def test_mg_gates_exit_code_and_outputs_on_a_synthetic_campaign(tmp_path, capsys, monkeypatch,
                                                                 results, rc_want):
    """With the V7 scoring replaced by a stub (the campaign plumbing is what
    is tested): exit 0 when every gate passes, 1 when one fails; gates.json,
    gates_arrays.npz and manifest.json written (an existing unrelated file in
    the out dir is fine); the manifest records the verdicts, the outputs'
    sha256, the 10 replicas (seeds, npz sha256), the config and campaign
    hashes and the exit rule; the stub sees the material constants and 10
    datasets."""
    camp, cfg = _syn_campaign(tmp_path)
    run, seen = _stub(results)
    monkeypatch.setattr(TC, '_v7', run)
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'notes.txt').write_text('unrelated')
    rc, cap = _gates(camp, cfg, out, capsys)
    assert rc == rc_want, cap.err
    assert ('a gate FAILS' in cap.out) == (rc_want == 1)
    ctx = seen['ctx']
    assert len(ctx['datasets']) == 10 and ctx['kernels'] == {}
    assert ctx['const']['k_inf'] == 1.0 and ctx['const']['n_families'] == 1
    body = json.loads((out / 'gates.json').read_text())
    man = json.loads((out / 'manifest.json').read_text())
    assert body['passed'] is (rc_want == 0) and man['passed'] is (rc_want == 0)
    assert body['gate_summary'] == results == man['gate_summary']
    assert body['campaign'] == man['campaign'] == 'V7'
    assert body['phase'] == man['phase'] == 'TFM-C P6b'
    assert body['preregistered']['field_procedure'] == 'holm_sidak'
    assert body['preregistered']['field_family_scope'] == 'gate'
    assert body['preregistered']['o1_rule']['z_share'] == 4.81
    assert man['outputs'] == {'gates.json': sha256(out / 'gates.json'),
                              'gates_arrays.npz': sha256(out / 'gates_arrays.npz')}
    arr = np.load(out / 'gates_arrays.npz')
    assert np.array_equal(arr['a'], np.arange(3.0)) and np.array_equal(arr['b'], np.eye(2))
    reps = man['inputs']['replicas']
    assert [r['seed'] for r in reps] == list(range(1, 11))
    for r, s in zip(reps, range(1, 11)):
        npz = camp / f'eig_seed{s}' / 'export' / 'tfm_c_mg_matrices.npz'
        assert r['npz_sha256'] == sha256(npz)
    assert man['inputs']['config']['sha256'] == sha256(cfg)
    assert man['inputs']['campaign']['sha256'] == sha256(camp / 'campaign.json')
    assert man['exit_code_rule'] == '0 every gate passes, 1 a gate fails, 2 invalid execution'
    assert man['tool']['sha256_at_import'] == sha256(ROOT / 'tools' / 'tfm_c.py')
    assert (out / 'notes.txt').read_text() == 'unrelated'
    assert not list(out.glob('*.partial*'))


def test_field_gate_passes_only_when_gated_and_nothing_is_rejected(record_property):
    """tools/tfm_c.py _field_gate: a band that passes but is not gated
    (shape_source 'pooled', or R = 5) does not pass the gate; a gated band
    passes exactly when it passes; the record carries the first-step
    critical value and the family's false-fail rates."""
    x, ref = replicas_with_t2(_design({}))
    ok = TC._field_gate(_band(x, ref, family_scope='gate', procedure='holm_sidak'))
    assert ok['pass'] is True and ok['gated'] is True and ok['n_points_family'] == 26
    assert abs(ok['T2_critical_first_step'] / CK[0] - 1) <= 1e-12
    record_property('margin:test_field_gate_passes_only_when_gated_and_nothing_is_rejected:1',
                    float(abs(ok['T2_critical_first_step']/CK[0]-1)))
    record_property('limit:test_field_gate_passes_only_when_gated_and_nothing_is_rejected:1',
                    float(1e-12))
    assert abs(ok['overall_false_fail_sidak'] - 0.01) <= 1e-15
    record_property('margin:test_field_gate_passes_only_when_gated_and_nothing_is_rejected:2',
                    float(abs(ok['overall_false_fail_sidak']-0.01)))
    record_property('limit:test_field_gate_passes_only_when_gated_and_nothing_is_rejected:2',
                    float(1e-15))
    pooled = TC._field_gate(_band(x, ref, family_scope='gate', shape_source='pooled'))
    assert pooled['band_pass'] is True and pooled['gated'] is False and pooled['pass'] is False
    r5 = TC._field_gate(_band(x[:5], ref, family_scope='gate'))
    assert r5['band_pass'] is True and r5['pass'] is False and r5['reported_only_reasons']
    x2, ref2 = replicas_with_t2(_design({(2, 1): 1.01 * CK[0]}))
    bad = TC._field_gate(_band(x2, ref2, family_scope='gate', procedure='holm_sidak'))
    assert bad['pass'] is False and bad['gated'] is True and bad['n_rejected'] == 1


def test_mesh_helpers_refuse_unaligned_regions_and_non_x_meshes(record_property):
    from types import SimpleNamespace
    m = SimpleNamespace(key='X20', dims=(20, 1, 1), lower_left=(0.0, 0, 0),
                        upper_right=(100.0, 100, 100))
    e = TC._x_edges(m)
    assert np.allclose(e, np.linspace(0, 100, 21), rtol=0, atol=1e-13)
    record_property('margin:test_mesh_helpers_refuse_unaligned_regions_and_non_x_meshes:1',
                    float(np.abs(e-np.linspace(0, 100, 21)).max()))
    record_property('limit:test_mesh_helpers_refuse_unaligned_regions_and_non_x_meshes:1',
                    float(1e-13))
    assert TC._region(e, 0.0, 10.0).tolist() == [True, True] + [False] * 18
    with pytest.raises(ValueError, match='not aligned'):
        TC._region(e, 0.0, 7.0)
    with pytest.raises(ValueError, match='not aligned'):
        TC._region(e, 10.0, 10.0)
    for bad in (SimpleNamespace(key='Q', dims=(2, 2, 1), lower_left=(0.0, 0, 0),
                                upper_right=(1.0, 1, 1)),
                SimpleNamespace(key='S', dims=(4, 1, 1), lower_left=(5.0, 0, 0),
                                upper_right=(25.0, 1, 1))):
        with pytest.raises(ValueError, match=r'\(n, 1, 1\) x-mesh from x = 0'):
            TC._x_edges(bad)


@pytest.mark.parametrize('gate_ok,rc_want', [(True, 0), (False, 1)],
                         ids=['gate_passes', 'gate_fails'])
def test_mg_gates_summary_records_an_identity_apart_from_the_gates(tmp_path, capsys, monkeypatch,
                                                                   gate_ok, rc_want):
    """A scorer returning one gate and one identity entry (kind identity,
    identity_of, independent False, pass None, holds True; REV-1c8c250-01):
    gate_summary maps the gate to its verdict and the identity to
    {identity_of, independent False, holds}; 'passed' and the exit code follow
    the gate only (an identity has no verdict of its own); n_gates = 1,
    identities lists the entry; the manifest carries the same summary."""
    camp, cfg = _syn_campaign(tmp_path)
    ident = {'kind': 'identity', 'identity_of': 'V7.real', 'independent': False, 'pass': None,
             'holds': True}

    def run(ctx):
        return {'gates': {'V7.real': {'pass': gate_ok}, 'V7.same': dict(ident)},
                'reports': {}, 'arrays': {'a': np.arange(2.0)}}
    monkeypatch.setattr(TC, '_v7', run)
    out = tmp_path / 'out'
    rc, cap = _gates(camp, cfg, out, capsys)
    assert rc == rc_want, cap.err
    body = json.loads((out / 'gates.json').read_text())
    man = json.loads((out / 'manifest.json').read_text())
    want = {'V7.real': gate_ok,
            'V7.same': {'identity_of': 'V7.real', 'independent': False, 'holds': True}}
    assert body['gate_summary'] == want == man['gate_summary']
    assert body['passed'] is gate_ok and man['passed'] is gate_ok
    assert body['n_gates'] == 1 and body['identities'] == ['V7.same']
    assert body['gates']['V7.same'] == ident
    assert body['identity_tolerances']['prediction_rtol'] == 1e-12
    assert body['identity_tolerances']['T2_rtol'] == 1e-8
    assert 'identity' in body['gate_summary_definition']


# ============================================================== real data

def _real_root():
    """The repository root holding 00runs (this checkout, or the main worktree
    of a linked one)."""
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
        if readable_file(c / '00runs' / 'tfm_c_mg' / '2026-10-12' / 'p6b-r3' / 'v8' /
                         'manifest.json') and all(
                readable_file(c / '00runs' / 'tfm_c_mg' / '2026-10-03' / 'p6a-r1' / cp /
                              f'eig_seed{s}' / 'export' / 'tfm_c_mg_matrices.npz')
                for cp in ('v7', 'v8') for s in range(1, 11)):
            return c
    return None


REAL = _real_root()
real = pytest.mark.skipif(REAL is None, reason='00runs/tfm_c_mg/2026-10-12/p6b-r3 or the p6a-r1 '
                                               'exports absent or unreadable (real OpenMC '
                                               'output, never committed)')
MG = None if REAL is None else REAL / '00runs' / 'tfm_c_mg'
# the records of the committed scoring (p6b-r3, 7560c60) and their history (p6b-r2,
# 3f9537f; p6b-r1, 53b2669)
P6B = None if MG is None else MG / '2026-10-12' / 'p6b-r3'
P6B_R2 = None if MG is None else MG / '2026-10-06' / 'p6b-r2'
P6B_R1 = None if MG is None else MG / '2026-10-05' / 'p6b-r1'
CAMP = None if MG is None else MG / '2026-10-03' / 'p6a-r1'
RUN_TOOL = {'p6b-r1': ('453524aacea85aaccdc8586da84335842e927f8a81420b902e2bc3afa078d54b',
                       '53b2669'),
            'p6b-r2': ('8eaedb117285a4aeceb00e102bdf561ebd9eabac29e6e92cc5a8739e8d5ea835',
                       '3f9537f'),
            'p6b-r3': ('05d6f76c485548d9909b4875f999e2c9c4c7af057469207295574b7b33a322f7',
                       '7560c60')}

# recorded values (owl, 12 threads); p6b-r2 reproduces every p6b-r1 array bitwise, and
# p6b-r3 every p6b-r2 array and value but the four tail-bound values
REC_V7 = {'beta': 1.0658141036401503e-14, 'lambda': 1.4432899320127035e-14,
          't': {'k_TFM': 0.9866649777864765, 'T_hat_s': 2.520523045221292,
                'R_hat': 1.1409528052625428, 'Lambda_TFM_s': 2.268262293841023,
                'beta_eff': -1.9339661713459448},
          't_crit': 4.294068088952039, 'B1_T2': 7.112998135138831, 'B1_crit': 44.97904172449172}
REC_V8 = {'series_T2': 53.29996271467012, 'fv_T2': 53.29996271466975,
          'crit': 105.14129647252945,
          'moments': {'X20': {'M0': (400, 0, 4.765444648181638), 'M1': (400, 1, 4.90911262586177),
                              'M2': (400, 1, 4.918039833148075)},
                      'X50': {'M0': (2500, 3, 7.409780303085405), 'M1': (2500, 4, 6.97030635359331),
                              'M2': (2499, 6, 7.671014103128682)}},
          'informative': {'X20': 87.31443580931304, 'X50': 92.27933891327504},
          'omega_min_informative': 630.9573444801943,
          'identity': {'T2': 2.927777963780667e-12, 'pred': 3.4879089928806767e-17},
          'fv_evidence': {'median': 6.24831443376803, 'of_max_abs': 6.249973808137499,
                          'min': 4.989633802746856, 'max': 6.249973808137499,
                          'p05': 5.98619706069804, 'p95': 6.249899246685117,
                          'order_median': 1.9997056316725887, 'n_points': 610,
                          'max_abs': {'X20': 0.0037473976341187674, 'X50': 0.000599586134143416},
                          'max_over_se': {'X20': 100.37558161950219, 'X50': 16.424335027241728}}}
V8_GATES = ('V8.element_moments', 'V8.series_tail', 'V8.field_series_tfm')
IDENTITY_SUMMARY = {'identity_of': 'V8.field_series_tfm', 'independent': False, 'holds': True}


def _gj(c, root=None):
    return json.loads(((root or P6B) / c / 'gates.json').read_text())


def _npz(camp, s):
    return np.load(CAMP / camp / f'eig_seed{s}' / 'export' / 'tfm_c_mg_matrices.npz')


def _git_sha(commit, path):
    """sha256 of a committed file (None without git history)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'show', f'{commit}:{path}'],
                           capture_output=True, timeout=60, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return hashlib.sha256(p.stdout).hexdigest() if p.returncode == 0 else None


@real
def test_real_p6b_records_pass_with_their_inputs_and_tool(record_property):
    """p6b-r3 (the committed scoring): both runs exited 0 (logs) and passed.
    V7: three gates. V8: three gates and one identity -- V8.field_fv is
    summarized as {identity_of V8.field_series_tfm, independent False, holds
    True}, n_gates 3, identities [V8.field_fv] (REV-1c8c250-01); the manifest
    carries the same summary; output sha256 match the files; inputs: the
    committed configs, 10 replicas (seeds 1..10) with the P6a npz sha256; the
    tool sha (history pin) is tools/tfm_c.py at 7560c60 (git when available)."""
    logs = {c: (P6B / f'{c}.log').read_text() for c in ('v7', 'v8')}
    assert 'v7 exit=0' in logs['v7'] and 'v8 exit=0' in logs['v8']
    want = {'v7': {'V7.beta_lambda': True, 'V7.scalars': True, 'V7.field_B1': True},
            'v8': {**{k: True for k in V8_GATES}, 'V8.field_fv': IDENTITY_SUMMARY}}
    cfgs = {'v7': 'mg_v7_infinite_1g.yaml', 'v8': 'mg_v8_slab_1g.yaml'}
    for c in ('v7', 'v8'):
        g = _gj(c)
        man = json.loads((P6B / c / 'manifest.json').read_text())
        assert g['passed'] is True and man['passed'] is True
        assert g['gate_summary'] == want[c] == man['gate_summary']
        assert g['n_gates'] == 3
        assert g['identities'] == ([] if c == 'v7' else ['V8.field_fv'])
        assert g['identity_tolerances']['prediction_rtol'] == 1e-12
        record_property('margin:test_real_p6b_records_pass_with_their_inputs_and_tool:1',
                        float(g['identity_tolerances']['prediction_rtol']))
        record_property('limit:test_real_p6b_records_pass_with_their_inputs_and_tool:1',
                        float(1e-12))
        assert g['identity_tolerances']['T2_rtol'] == 1e-8
        record_property('margin:test_real_p6b_records_pass_with_their_inputs_and_tool:2',
                        float(g['identity_tolerances']['T2_rtol']))
        record_property('limit:test_real_p6b_records_pass_with_their_inputs_and_tool:2',
                        float(1e-8))
        assert all(v['pass'] for k, v in g['gates'].items() if k != 'V8.field_fv')
        for n in ('gates.json', 'gates_arrays.npz'):
            assert man['outputs'][n] == sha256(P6B / c / n)
        assert man['inputs']['config']['sha256'] == sha256(ROOT / 'configs' / 'tfm' / cfgs[c])
        assert [r['seed'] for r in man['inputs']['replicas']] == list(range(1, 11))
        for r in man['inputs']['replicas']:
            npz = CAMP / c / f'eig_seed{r["seed"]}' / 'export' / 'tfm_c_mg_matrices.npz'
            assert r['npz_sha256'] == sha256(npz)
        assert man['tool']['sha256_at_import'] == RUN_TOOL['p6b-r3'][0]
        assert g['preregistered']['field_procedure'] == 'holm_sidak'
        assert 'REV-1c8c250-01' in g['owner_decisions']
    sha = _git_sha(RUN_TOOL['p6b-r3'][1], 'tools/tfm_c.py')
    if sha is not None:
        assert sha == RUN_TOOL['p6b-r3'][0]


@real
def test_real_p6b_r1_is_history_reproduced_by_r2():
    """p6b-r1 (tool 453524aa = 53b2669) recorded V8.field_fv as a passing
    gate; p6b-r2 holds every gates_arrays.npz array of p6b-r1 bitwise (both
    campaigns, the same keys), every other gate and report value equal (the
    reports of r2 add only the per-observable pass_single_step), and
    V8.field_fv's computation is the r1 gate's record (its T2 difference to
    the series gate now an identity check)."""
    if not readable_file(P6B_R1 / 'v8' / 'gates.json'):
        pytest.skip('00runs/tfm_c_mg/2026-10-05/p6b-r1 absent or unreadable')
    if not readable_file(P6B_R2 / 'v8' / 'gates.json'):
        pytest.skip('00runs/tfm_c_mg/2026-10-06/p6b-r2 absent or unreadable')
    for c in ('v7', 'v8'):
        m1 = json.loads((P6B_R1 / c / 'manifest.json').read_text())
        assert m1['tool']['sha256_at_import'] == RUN_TOOL['p6b-r1'][0]
        a1, a2 = (np.load(P6B_R1 / c / 'gates_arrays.npz'),
                  np.load(P6B_R2 / c / 'gates_arrays.npz'))
        assert set(a1.files) == set(a2.files)
        for k in a1.files:
            assert a1[k].dtype == a2[k].dtype and a1[k].tobytes() == a2[k].tobytes(), (c, k)
        g1, g2 = _gj(c, P6B_R1), _gj(c, P6B_R2)
        for name, rec in g1['gates'].items():
            if name != 'V8.field_fv':
                assert g2['gates'][name] == rec, name

        def drop(x):
            if isinstance(x, dict):
                return {k: drop(v) for k, v in x.items() if k != 'pass_single_step'}
            if isinstance(x, list):
                return [drop(v) for v in x]
            return x
        assert drop(g2['reports']) == g1['reports']
    r1 = _gj('v8', P6B_R1)['gates']['V8.field_fv']
    r2 = _gj('v8', P6B_R2)['gates']['V8.field_fv']
    assert r1['pass'] is True and r2['pass'] is None
    for k, v in r2['computation'].items():
        assert r1[k] == v, k
    assert r1['T2_max_rel_diff_vs_series_gate'] == \
        r2['identity_checks']['T2_max_rel_diff_vs_series_gate']
    s1 = _gj('v8', P6B_R1)['gate_summary']
    assert s1 == {**{k: True for k in V8_GATES}, 'V8.field_fv': True}
    sha = _git_sha(RUN_TOOL['p6b-r1'][1], 'tools/tfm_c.py')
    if sha is not None:
        assert sha == RUN_TOOL['p6b-r1'][0]


# the four V8 values H1b changes (TASK-20261011-01, REV-ab2cb97-01): the transport tail
# bound at the moments' N, per mesh, in the series_tail gate and in its report
TAIL_BOUND_PATHS = tuple(p for mk in ('X20', 'X50') for p in (
    ('gates', 'V8.series_tail', 'per_mesh', mk, 'M0', 'uniform_bound_at_N_max'),
    ('reports', mk, 'series_tail', 'M0', 'uniform_bound_at_N_max')))
TAIL_BOUND_R3 = {'X20': 3.722937036434532e-12, 'X50': 9.307342591086331e-12}   # card A6


def _leaf_diffs(a, b, path=()):
    """The paths (key tuples) where two JSON documents differ: a leaf of
    another value or type, a key present on one side only, or lists of
    unequal length."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [path + (k,) for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += _leaf_diffs(a[k], b[k], path + (k,))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in _leaf_diffs(x, y, path + (i,))]
    same = type(a) is type(b) and (a == b or (isinstance(a, float) and math.isnan(a)
                                              and math.isnan(b)))
    return [] if same else [path]


def _at(doc, path):
    for k in path:
        doc = doc[k]
    return doc


@real
def test_real_p6b_r2_is_history_reproduced_by_r3():
    """p6b-r2 (3f9537f) is history, reproduced by p6b-r3 (7560c60, the
    transport tail-bound constant of TASK-20261011-01 H1b; reading (b) case
    (i)): per campaign the manifests carry each run's tool sha, the
    gates_arrays.npz key sets are equal and every array is bitwise equal;
    V7's gates.json is byte-equal, and V8's differs from p6b-r2's exactly
    at the four uniform_bound_at_N_max paths (the X20 and X50 series_tail
    gate and report entries, equal within each run), the gate_summary
    included. p6b-r3's four values are 4 g (L/pi)^3 nu_sigma_f/(L h N^2)
    (msr_1g_baseline, L 100, h 5 and 2, N 2^20, s 0) with the decimal
    reference g = 1.01 r(N + 1), r = |G_n| B_n, whose supremum lies at
    n = N + 1 (above pi/2 and every point of the bound's grid), and the
    card's prediction, both to 1e-12. p6b-r2's are the same formula with
    the old g, 1.01 x the grid maximum of slab_mode_green's |G| B (still
    computable: slab_mode_green is untouched), to 1e-12, and p6b-r2/p6b-r3
    is 1.91998 +- 1e-5 on both meshes."""
    if not readable_file(P6B_R2 / 'v8' / 'gates.json'):
        pytest.skip('00runs/tfm_c_mg/2026-10-06/p6b-r2 absent or unreadable')
    for c in ('v7', 'v8'):
        for d, run in ((P6B_R2, 'p6b-r2'), (P6B, 'p6b-r3')):
            man = json.loads((d / c / 'manifest.json').read_text())
            assert man['tool']['sha256_at_import'] == RUN_TOOL[run][0], (c, run)
        a2, a3 = np.load(P6B_R2 / c / 'gates_arrays.npz'), np.load(P6B / c / 'gates_arrays.npz')
        assert set(a2.files) == set(a3.files)
        for k in a2.files:
            assert (a2[k].dtype, a2[k].shape) == (a3[k].dtype, a3[k].shape), (c, k)
            assert a2[k].tobytes() == a3[k].tobytes(), (c, k)
    assert (P6B_R2 / 'v7' / 'gates.json').read_bytes() == (P6B / 'v7' / 'gates.json').read_bytes()
    g2, g3 = _gj('v8', P6B_R2), _gj('v8')
    assert sorted(_leaf_diffs(g2, g3), key=repr) == sorted(TAIL_BOUND_PATHS, key=repr)
    assert g3['gate_summary'] == g2['gate_summary']
    N, L = 2 ** 20, L0
    assert g3['series_terms']['moments'] == N
    TB = _load('_tailbound_for_p6b', ROOT / 'tests' / 'test_backlog_20261011_tailbound.py')
    r1 = TB.r_ref(N + 1, L, 0.0, ST0, SA0, V0)
    grid = np.unique(np.round((N + 1) * 2.0 ** np.arange(0, 61, 0.25)))
    assert r1 > TB.HALF_PI
    _p3a_rec('margin:test_real_p6b_r2_is_history_reproduced_by_r3:1',
                    float(r1))
    _p3a_rec('limit:test_real_p6b_r2_is_history_reproduced_by_r3:1',
                    float(TB.HALF_PI))
    assert all(r1 >= TB.r_ref(int(n), L, 0.0, ST0, SA0, V0) for n in grid)
    _p3a_rec('margin:test_real_p6b_r2_is_history_reproduced_by_r3:2',
                    float(min(r1-TB.r_ref(int(n), L, 0.0, ST0, SA0, V0) for n in grid)))
    _p3a_rec('limit:test_real_p6b_r2_is_history_reproduced_by_r3:2',
                    float(0.0))
    B = grid * np.pi / L
    g_old = 1.01 * float(np.max(np.abs(A.slab_mode_green(B, 0.0, sigma_t=ST0, sigma_a=SA0,
                                                          v=V0)) * B))
    _p3a_worst_3, _p3a_worst_4, _p3a_worst_5 = 0.0, 0.0, 0.0
    _p3a_worst_6 = 0.0
    for mk, nb in (('X20', 20), ('X50', 50)):
        h = L / nb
        v2 = {_at(g2, p) for p in TAIL_BOUND_PATHS if p[1] == mk or p[3] == mk}
        v3 = {_at(g3, p) for p in TAIL_BOUND_PATHS if p[1] == mk or p[3] == mk}
        assert len(v2) == len(v3) == 1, (mk, v2, v3)
        v2, v3 = v2.pop(), v3.pop()

        def bound(g):
            return 4.0 * g * (L / math.pi) ** 3 * NSF0 / (L * h * N ** 2)
        assert v3 == pytest.approx(bound(1.01 * float(r1)), rel=1e-12, abs=0), mk
        _p3a_worst_3 = max(_p3a_worst_3, float(abs(v3/bound(1.01*float(r1))-1)))
        assert v3 == pytest.approx(TAIL_BOUND_R3[mk], rel=1e-12, abs=0), mk
        _p3a_worst_4 = max(_p3a_worst_4, float(abs(v3/TAIL_BOUND_R3[mk]-1)))
        assert v2 == pytest.approx(bound(g_old), rel=1e-12, abs=0), mk
        _p3a_worst_5 = max(_p3a_worst_5, float(abs(v2/bound(g_old)-1)))
        assert abs(v2 / v3 - 1.91998) <= 1e-5, (mk, v2 / v3)
        _p3a_worst_6 = max(_p3a_worst_6, float(abs(v2/v3-1.91998)))
    _p3a_rec('margin:test_real_p6b_r2_is_history_reproduced_by_r3:3',
                    float(_p3a_worst_3))
    _p3a_rec('limit:test_real_p6b_r2_is_history_reproduced_by_r3:3',
                    float(1e-12))
    _p3a_rec('margin:test_real_p6b_r2_is_history_reproduced_by_r3:4',
                    float(_p3a_worst_4))
    _p3a_rec('limit:test_real_p6b_r2_is_history_reproduced_by_r3:4',
                    float(1e-12))
    _p3a_rec('margin:test_real_p6b_r2_is_history_reproduced_by_r3:5',
                    float(_p3a_worst_5))
    _p3a_rec('limit:test_real_p6b_r2_is_history_reproduced_by_r3:5',
                    float(1e-12))
    _p3a_rec('margin:test_real_p6b_r2_is_history_reproduced_by_r3:6',
                    float(_p3a_worst_6))
    _p3a_rec('limit:test_real_p6b_r2_is_history_reproduced_by_r3:6',
                    float(1e-5))


@real
def test_real_v7_recorded_values(record_property):
    g = _gj('v7')['gates']
    b = g['V7.beta_lambda']
    assert b['beta_hat_max_rel_dev'] == REC_V7['beta']
    record_property('margin:test_real_v7_recorded_values:1',
                    float(b['beta_hat_max_rel_dev']))
    record_property('limit:test_real_v7_recorded_values:1',
                    float(REC_V7['beta']))
    assert b['lambda_hat_max_rel_dev'] == REC_V7['lambda']
    record_property('margin:test_real_v7_recorded_values:2',
                    float(b['lambda_hat_max_rel_dev']))
    record_property('limit:test_real_v7_recorded_values:2',
                    float(REC_V7['lambda']))
    assert b['limit'] == 1e-12 and b['pass'] is True
    record_property('margin:test_real_v7_recorded_values:3',
                    float(b['limit']))
    record_property('limit:test_real_v7_recorded_values:3', float(1e-12))
    _p3a_worst_4, _p3a_worst_5 = 0.0, 0.0
    for n, t in REC_V7['t'].items():
        s = g['V7.scalars']['scalars'][n]
        assert s['t'] == t and s['t_critical'] == REC_V7['t_crit'] and s['pass'] is True
        _p3a_worst_4 = max(_p3a_worst_4, float(0.0 if t == 0 else abs(s['t']/t-1)))
        _p3a_worst_5 = max(_p3a_worst_5,
                           float(abs(s['t_critical']/REC_V7['t_crit']-1)))
        assert (s['R'], s['n_scalars'], s['family_level']) == (10, 5, 0.99)
    record_property('margin:test_real_v7_recorded_values:4',
                    float(_p3a_worst_4))
    record_property('limit:test_real_v7_recorded_values:4', float(0.0))
    record_property('margin:test_real_v7_recorded_values:5',
                    float(_p3a_worst_5))
    record_property('limit:test_real_v7_recorded_values:5',
                    float(REC_V7['t_crit']))
    f = g['V7.field_B1']
    assert f['gate_T2_max'] == REC_V7['B1_T2'] and f['T2_critical_first_step'] == REC_V7['B1_crit']
    record_property('margin:test_real_v7_recorded_values:6',
                    float(f['gate_T2_max']))
    record_property('limit:test_real_v7_recorded_values:6',
                    float(REC_V7['B1_T2']))
    record_property('margin:test_real_v7_recorded_values:7',
                    float(f['T2_critical_first_step']))
    record_property('limit:test_real_v7_recorded_values:7',
                    float(REC_V7['B1_crit']))
    assert (f['gated'], f['band_pass'], f['n_rejected'], f['n_points_family']) == \
        (True, True, 0, 13)
    assert abs(f['overall_false_fail_sidak'] - 0.01) <= 1e-15
    record_property('margin:test_real_v7_recorded_values:8',
                    float(abs(f['overall_false_fail_sidak']-0.01)))
    record_property('limit:test_real_v7_recorded_values:8', float(1e-15))
    po = _gj('v7')['reports']['field_B1_band']['per_observable']['production/absorption[uniform]']
    assert (po['pass'], po['pass_single_step'], po['n_rejected']) == (True, True, 0)


@real
def test_real_v7_beta_lambda_from_the_exports(record_property):
    """From each replica's npz: beta_hat = delayed_nu_fission_global /
    sum(<mesh>_nu_fission_tl) on B1 and B4 and lambda_hat = decay_rate /
    delayed_nu_fission_global, against beta = 0.0064 and lambda = 0.0784:
    max relative deviations equal the record (<= 1e-12); the collision-moment
    ratio (not used, O2) deviates by more than 1e-12 on some replica."""
    wb = wl = wc = 0.0
    for s in range(1, 11):
        z = _npz('v7', s)
        dg = z['delayed_nu_fission_global_mean']
        for mk in ('B1', 'B4'):
            wb = max(wb, float(np.abs(dg / z[f'{mk}_nu_fission_tl_mean'].sum() / 0.0064 - 1).max()))
            cm = z[f'{mk}_delayed_nu_fission_mom_mean'][0].sum(axis=(0, 1))
            m0 = z[f'{mk}_nu_fission_mom_mean'][0].sum()
            wc = max(wc, float(np.abs(cm / m0 / 0.0064 - 1).max()))
        wl = max(wl, float(np.abs(z['decay_rate_mean'] / dg / 0.0784 - 1).max()))
    assert abs(wb - REC_V7['beta']) <= 2e-16 and abs(wl - REC_V7['lambda']) <= 2e-16
    record_property('margin:test_real_v7_beta_lambda_from_the_exports:1',
                    float(abs(wb-REC_V7['beta'])))
    record_property('limit:test_real_v7_beta_lambda_from_the_exports:1',
                    float(2e-16))
    record_property('margin:test_real_v7_beta_lambda_from_the_exports:2',
                    float(abs(wl-REC_V7['lambda'])))
    record_property('limit:test_real_v7_beta_lambda_from_the_exports:2',
                    float(2e-16))
    assert wb <= 1e-12 and wl <= 1e-12
    record_property('margin:test_real_v7_beta_lambda_from_the_exports:3',
                    float(wb))
    record_property('limit:test_real_v7_beta_lambda_from_the_exports:3',
                    float(1e-12))
    record_property('margin:test_real_v7_beta_lambda_from_the_exports:4',
                    float(wl))
    record_property('limit:test_real_v7_beta_lambda_from_the_exports:4',
                    float(1e-12))
    assert 1e-12 < wc < 1e-9
    record_property('margin:test_real_v7_beta_lambda_from_the_exports:5',
                    float(wc))
    record_property('limit:test_real_v7_beta_lambda_from_the_exports:5',
                    float(1e-9))


@real
def test_real_v7_scalars_from_the_exports(record_property):
    """Per replica from the B1 moments: T_hat = M1/M0, R_hat = M0 M2/(2 M1^2)
    equal the record to 1e-13, k_TFM the born-type production sum to 1e-13;
    with the recorded per-replica Lambda_TFM and beta_eff, my t = (mean -
    exact)/se (sd ddof 1 / sqrt 10) equals the record and |t| <= the Sidak t
    over 5 (4.29407, computed here)."""
    g = _gj('v7')['gates']['V7.scalars']
    pr = g['per_replica']
    assert len(pr) == 10
    _p3a_worst_1, _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0, 0.0
    for s, r in zip(range(1, 11), pr):
        z = _npz('v7', s)
        m = z['B1_nu_fission_mom_mean']
        assert abs(r['T_hat_s'] / (m[1].sum() / m[0].sum()) - 1) <= 1e-13
        _p3a_worst_1 = max(_p3a_worst_1,
                           float(abs(r['T_hat_s']/(m[1].sum()/m[0].sum())-1)))
        assert abs(r['R_hat'] / (m[0].sum() * m[2].sum() / (2 * m[1].sum() ** 2)) - 1) <= 1e-13
        _p3a_worst_2 = max(_p3a_worst_2, float(
            abs(r['R_hat']/(m[0].sum()*m[2].sum()/(2*m[1].sum()**2))-1)))
        assert abs(r['k_TFM'] / z['B1_bt_nu_fission_mean'].sum() - 1) <= 1e-13
        _p3a_worst_3 = max(_p3a_worst_3, float(
            abs(r['k_TFM']/z['B1_bt_nu_fission_mean'].sum()-1)))
    record_property('margin:test_real_v7_scalars_from_the_exports:1',
                    float(_p3a_worst_1))
    record_property('limit:test_real_v7_scalars_from_the_exports:1',
                    float(1e-13))
    record_property('margin:test_real_v7_scalars_from_the_exports:2',
                    float(_p3a_worst_2))
    record_property('limit:test_real_v7_scalars_from_the_exports:2',
                    float(1e-13))
    record_property('margin:test_real_v7_scalars_from_the_exports:3',
                    float(_p3a_worst_3))
    record_property('limit:test_real_v7_scalars_from_the_exports:3',
                    float(1e-13))
    exact = {'k_TFM': 1.0, 'T_hat_s': T0, 'R_hat': 1.0, 'Lambda_TFM_s': 1.0 / (V0 * NSF0),
             'beta_eff': 0.0064}
    tc = t_quantile_two_sided(-math.expm1(math.log(0.99) / 5), 9)
    _p3a_worst_4, _p3a_worst_5, _p3a_worst_6 = 0.0, 0.0, 0.0
    for n, x in exact.items():
        v = np.array([r[n] for r in pr])
        t = (v.mean() - x) / (v.std(ddof=1) / math.sqrt(10))
        assert abs(t / g['scalars'][n]['t'] - 1) <= 1e-9 and abs(t) <= tc
        _p3a_worst_4 = max(_p3a_worst_4, float(abs(t/g['scalars'][n]['t']-1)))
        _p3a_worst_5 = max(_p3a_worst_5, float(abs(t)/tc))
        assert g['scalars'][n]['reference'] == pytest.approx(x, rel=1e-15)
        _p3a_worst_6 = max(_p3a_worst_6,
                           float(abs(g['scalars'][n]['reference']/x-1)))
    record_property('margin:test_real_v7_scalars_from_the_exports:4',
                    float(_p3a_worst_4))
    record_property('limit:test_real_v7_scalars_from_the_exports:4',
                    float(1e-9))
    record_property('margin:test_real_v7_scalars_from_the_exports:5',
                    float(_p3a_worst_5))
    record_property('limit:test_real_v7_scalars_from_the_exports:5',
                    float(tc))
    record_property('margin:test_real_v7_scalars_from_the_exports:6',
                    float(_p3a_worst_6))
    record_property('limit:test_real_v7_scalars_from_the_exports:6',
                    float(1e-15))


def _hotelling_t2_mine(x, ref):
    """One-sample T2 = R d^T S^-1 d on (Re, Im), S the ddof-1 covariance."""
    R = x.shape[0]
    d = x.mean(axis=0) - ref
    dev = x - x.mean(axis=0)
    sxx = (dev.real ** 2).sum(axis=0) / (R - 1)
    syy = (dev.imag ** 2).sum(axis=0) / (R - 1)
    sxy = (dev.real * dev.imag).sum(axis=0) / (R - 1)
    det = sxx * syy - sxy ** 2
    return R * (syy * d.real ** 2 - 2 * sxy * d.real * d.imag + sxx * d.imag ** 2) / det


@real
def test_real_v7_field_b1_t2_against_my_reference(record_property):
    """The stored B1 replica field (closure-B absorption mode, production
    detector) against -s^-1 (1/v + nu Sigma_f sum beta/(lambda + s))^-1 x
    Sigma_a (the critical uniform medium, written out): my T2 at the 13 gate
    omegas has the recorded maximum (to 1e-9) below my critical 44.979."""
    a = np.load(P6B / 'v7' / 'gates_arrays.npz')
    K = a['v7_B1_K'][:, :, 0, 0]
    s = 1j * W
    ref = -1.0 / (s * (1 / V0 + NSF0 * 0.0064 / (0.0784 + s))) * SA0
    assert rel(a['v7_B1_ref_absorption_production'], ref) <= 1e-14
    record_property('margin:test_real_v7_field_b1_t2_against_my_reference:1',
                    float(rel(a['v7_B1_ref_absorption_production'], ref)))
    record_property('limit:test_real_v7_field_b1_t2_against_my_reference:1',
                    float(1e-14))
    t2 = _hotelling_t2_mine(K, ref)
    assert abs(t2[GI].max() / REC_V7['B1_T2'] - 1) <= 1e-9
    record_property('margin:test_real_v7_field_b1_t2_against_my_reference:2',
                    float(abs(t2[GI].max()/REC_V7['B1_T2']-1)))
    record_property('limit:test_real_v7_field_b1_t2_against_my_reference:2',
                    float(1e-9))
    assert t2[GI].max() < t2_critical(10, 13)
    record_property('margin:test_real_v7_field_b1_t2_against_my_reference:3',
                    float(t2[GI].max()/t2_critical(10, 13)))
    record_property('limit:test_real_v7_field_b1_t2_against_my_reference:3',
                    float(1.0))
    assert abs(REC_V7['B1_crit'] / t2_critical(10, 13) - 1) <= 1e-12
    record_property('margin:test_real_v7_field_b1_t2_against_my_reference:4',
                    float(abs(REC_V7['B1_crit']/t2_critical(10, 13)-1)))
    record_property('limit:test_real_v7_field_b1_t2_against_my_reference:4',
                    float(1e-12))


@real
def test_real_v8_recorded_values(record_property):
    """p6b-r3 V8: the O1 counts, the series gate, the series tail, the
    informativeness and the step-down; V8.field_fv is an identity entry
    (kind identity, identity_of V8.field_series_tfm, independent False, pass
    None, holds True) whose identity checks lie within their tolerances and
    whose computation is the band record of K - FV against the prediction."""
    g = _gj('v8')['gates']
    em = g['V8.element_moments']
    assert em['rule'] == {'R': 10, 'normal_thresholds': [3.3, 5.0], 'rel_se_max': 0.1,
                          'se_source': 'replica', 'share_max': 0.01, 'z_none': 12.4,
                          'z_share': 4.81}
    assert em['thresholds_t9_exact']['z_share'] == pytest.approx(4.805082354842005, rel=1e-12)
    record_property('margin:test_real_v8_recorded_values:1',
                    float(abs(em['thresholds_t9_exact']['z_share']/4.805082354842005-1)))
    record_property('limit:test_real_v8_recorded_values:1', float(1e-12))
    assert em['thresholds_t9_exact']['z_none'] == pytest.approx(12.422024062879675, rel=1e-12)
    record_property('margin:test_real_v8_recorded_values:2',
                    float(abs(em['thresholds_t9_exact']['z_none']/12.422024062879675-1)))
    record_property('limit:test_real_v8_recorded_values:2', float(1e-12))
    _p3a_worst_3 = 0.0
    for mk, sets in REC_V8['moments'].items():
        for m, (n, c481, zmax) in sets.items():
            s = em['per_mesh'][mk][m]
            assert (s['n_elements'], s['counts']['4.81']['count'], s['max_abs_z']) == \
                (n, c481, zmax)
            _p3a_worst_3 = max(_p3a_worst_3, float(
                0.0 if zmax == 0 else abs(s['max_abs_z']/zmax-1)))
            assert s['count_above_z_none'] == 0 and s['pass'] is True
            assert s['share_above_z_share'] == c481 / n
            assert s['n_z_between_rounded_and_exact_threshold'] == 0
    record_property('margin:test_real_v8_recorded_values:3',
                    float(_p3a_worst_3))
    record_property('limit:test_real_v8_recorded_values:3', float(0.0))
    assert max(em['per_mesh'][mk][m]['share_above_z_share'] for mk in ('X20', 'X50')
               for m in ('M0', 'M1', 'M2')) == 0.0025
    record_property('margin:test_real_v8_recorded_values:4',
                    float(max(em['per_mesh'][mk][m]['share_above_z_share']
                              for mk in ('X20', 'X50') for m in ('M0', 'M1', 'M2'))))
    record_property('limit:test_real_v8_recorded_values:4', float(0.0025))
    f = g['V8.field_series_tfm']
    assert f['gate_T2_max'] == REC_V8['series_T2'] and f['T2_critical_first_step'] == REC_V8['crit']
    record_property('margin:test_real_v8_recorded_values:5',
                    float(f['gate_T2_max']))
    record_property('limit:test_real_v8_recorded_values:5',
                    float(REC_V8['series_T2']))
    record_property('margin:test_real_v8_recorded_values:6',
                    float(f['T2_critical_first_step']))
    record_property('limit:test_real_v8_recorded_values:6',
                    float(REC_V8['crit']))
    assert (f['gated'], f['band_pass'], f['n_rejected'], f['pass']) == (True, True, 0, True)
    assert (f['n_observables'], f['n_points_family']) == (20, 260)
    fv = g['V8.field_fv']
    assert (fv['kind'], fv['identity_of'], fv['independent'], fv['pass'], fv['holds']) == \
        ('identity', 'V8.field_series_tfm', False, None, True)
    ic = fv['identity_checks']
    assert ic['T2_max_rel_diff_vs_series_gate'] == REC_V8['identity']['T2'] <= ic['T2_rtol'] == 1e-8
    record_property('margin:test_real_v8_recorded_values:7',
                    float(ic['T2_max_rel_diff_vs_series_gate']))
    record_property('limit:test_real_v8_recorded_values:7',
                    float(ic['T2_rtol']))
    assert ic['prediction_minus_tfm_2m_minus_fv_max_rel_absmax'] == REC_V8['identity']['pred'] \
        <= ic['prediction_rtol'] == 1e-12
    record_property('margin:test_real_v8_recorded_values:8',
                    float(ic['prediction_minus_tfm_2m_minus_fv_max_rel_absmax']))
    record_property('limit:test_real_v8_recorded_values:8',
                    float(ic['prediction_rtol']))
    assert ic['verdict_and_rejections_equal_series_gate'] is True
    cp = fv['computation']
    assert cp['gate_T2_max'] == REC_V8['fv_T2'] and cp['T2_critical_first_step'] == REC_V8['crit']
    record_property('margin:test_real_v8_recorded_values:9',
                    float(cp['gate_T2_max']))
    record_property('limit:test_real_v8_recorded_values:9',
                    float(REC_V8['fv_T2']))
    record_property('margin:test_real_v8_recorded_values:10',
                    float(cp['T2_critical_first_step']))
    record_property('limit:test_real_v8_recorded_values:10',
                    float(REC_V8['crit']))
    assert (cp['gated'], cp['n_rejected'], cp['n_observables'], cp['n_points_family']) == \
        (True, 0, 20, 260)
    assert 'pass' not in cp and 'band_pass' not in cp
    assert g['V8.series_tail']['pass'] is True
    rep = _gj('v8')['reports']
    assert rep['informativeness']['informative'] is True
    _p3a_worst_11 = 0.0
    _p3a_worst_13 = 0.0
    for mk, v in REC_V8['informative'].items():
        inf = rep['informativeness']['per_mesh'][mk]
        assert inf['max_ratio_over_se'] == v and inf['informative_on_gate_omegas'] is True
        _p3a_worst_11 = max(_p3a_worst_11,
                            float(0.0 if v == 0 else abs(inf['max_ratio_over_se']/v-1)))
        assert inf['omega_min_informative'] == REC_V8['omega_min_informative']
        _p3a_worst_13 = max(_p3a_worst_13,
                            float(abs(inf['omega_min_informative']
                                      / REC_V8['omega_min_informative']-1)))
    record_property('margin:test_real_v8_recorded_values:13',
                    float(_p3a_worst_13))
    record_property('limit:test_real_v8_recorded_values:13', float(0.0))
    record_property('margin:test_real_v8_recorded_values:11',
                    float(_p3a_worst_11))
    record_property('limit:test_real_v8_recorded_values:11', float(0.0))
    sd = rep['field_series_tfm_band']['step_down']['family']
    assert sd['n_rejected'] == 0 and sd['first_not_rejected']['step'] == 1
    assert sd['first_not_rejected']['T2'] == REC_V8['series_T2']
    record_property('margin:test_real_v8_recorded_values:12',
                    float(sd['first_not_rejected']['T2']))
    record_property('limit:test_real_v8_recorded_values:12',
                    float(REC_V8['series_T2']))
    for ob in rep['field_series_tfm_band']['per_observable'].values():
        assert (ob['pass'], ob['pass_single_step'], ob['n_rejected']) == (True, True, 0)


def own_transport_moments(edges, N, sa=SA0, nsf=NSF0, st=ST0, v=V0):
    """Element moments M0..M2 of the one-speed transport slab (derived here):
    per mode G = Lam/(1 - Sigma_s Lam), Lam = arctan(B/Sigma)/B; dG/ds =
    Lam'/(v (1 - Sigma_s Lam)^2), Lam' = -1/(Sigma^2 + B^2); d2G/ds2 =
    (Lam''/(1 - Sigma_s Lam)^2 + 2 Sigma_s Lam'^2/(1 - Sigma_s Lam)^3)/v^2,
    Lam'' = 2 Sigma/(Sigma^2 + B^2)^2; M_n[d, b] = (nu Sigma_f/(L h_b)) [h_d h_b
    g_0 + 2 sum_n g_n C_n(d) C_n(b)] with g = G, -G', G'' at s = 0. 1 - arctan
    z / z by its Taylor series below z = 0.3."""
    e = np.asarray(edges, dtype=float)
    L, h = e[-1], np.diff(e)
    B = np.arange(N + 1) * np.pi / L
    Cn = np.empty((N + 1, h.size))
    Cn[0] = h
    Cn[1:] = np.diff(np.sin(np.outer(B[1:], e)), axis=1) / B[1:, None]
    z = B / st
    oma = np.empty_like(z)
    sm = z < 0.3
    z2 = z[sm] ** 2
    oma[sm] = sum((-1) ** (j + 1) * z2 ** j / (2 * j + 1) for j in range(1, 30))
    oma[~sm] = 1 - np.arctan(z[~sm]) / z[~sm]
    lam = (1 - oma) / st
    ss = st - sa
    om = (sa + ss * oma) / st                       # 1 - Sigma_s Lam
    q = st ** 2 + B ** 2
    g = [lam / om, (1 / q) / om ** 2 / v,
         (2 * st / q ** 2 / om ** 2 + 2 * ss / q ** 2 / om ** 3) / v ** 2]
    out = []
    for gn in g:
        body = (Cn[1:].T * gn[1:]) @ Cn[1:]
        out.append((nsf / L) * (np.outer(h, h) * gn[0] + 2 * body) / h[None, :])
    return np.array(out)


def own_series_moments(edges):
    """Richardson on the 1/N^2 tail: M(2N) + (M(2N) - M(N))/3, N = 2^15."""
    m1, m2 = own_transport_moments(edges, 2 ** 15), own_transport_moments(edges, 2 ** 16)
    return m2 + (m2 - m1) / 3


V8_NB = {'X20': 20, 'X50': 50}


@real
@pytest.mark.parametrize('mk', ['X20', 'X50'])
def test_real_v8_element_moments_from_the_exports(mk, record_property):
    """From the raw npz: G_n = M_n / s_b per replica; my own transport series
    (Richardson at 2^16) equals the stored 2^20 series to 1e-11; z = (replica
    mean - series)/(replica sd/sqrt 10) on elements with relative se < 10 %:
    the element counts, the counts above 4.81 and 12.4 and max |z| equal the
    record; every set passes the O1 rule."""
    nb = V8_NB[mk]
    e = np.linspace(0.0, L0, nb + 1)
    G = np.array([_npz('v8', s)[f'{mk}_nu_fission_mom_mean']
                  / _npz('v8', s)[f'{mk}_birth_fraction'][None, None, :] for s in range(1, 11)])
    ref = own_series_moments(e)
    stored = np.load(P6B / 'v8' / 'gates_arrays.npz')[f'v8_{mk}_series_moments']
    _p3a_worst_1 = 0.0
    for n in range(3):
        assert rel(ref[n], stored[n]) <= 1e-11, n
        _p3a_worst_1 = max(_p3a_worst_1, float(rel(ref[n], stored[n])))
    record_property('margin:test_real_v8_element_moments_from_the_exports:1',
                    float(_p3a_worst_1))
    record_property('limit:test_real_v8_element_moments_from_the_exports:1',
                    float(1e-11))
    _p3a_worst_2, _p3a_worst_3 = 0.0, 0.0
    for n in range(3):
        mean = G[:, n].mean(axis=0)
        se = G[:, n].std(axis=0, ddof=1) / math.sqrt(10)
        mask = (se / np.abs(ref[n]) < 0.10) & (se > 0)
        z = np.abs((mean - ref[n]) / se)[mask]
        n_el, c481, zmax = REC_V8['moments'][mk][f'M{n}']
        assert int(mask.sum()) == n_el and int((z > 4.81).sum()) == c481
        assert int((z > 12.4).sum()) == 0 and c481 / n_el <= 0.01
        _p3a_worst_2 = max(_p3a_worst_2, float(c481/n_el))
        assert abs(z.max() / zmax - 1) <= 1e-8
        _p3a_worst_3 = max(_p3a_worst_3, float(abs(z.max()/zmax-1)))
    record_property('margin:test_real_v8_element_moments_from_the_exports:2',
                    float(_p3a_worst_2))
    record_property('limit:test_real_v8_element_moments_from_the_exports:2',
                    float(0.01))
    record_property('margin:test_real_v8_element_moments_from_the_exports:3',
                    float(_p3a_worst_3))
    record_property('limit:test_real_v8_element_moments_from_the_exports:3',
                    float(1e-8))


@pytest.fixture(scope='module')
def own_v8():
    """My own V8 references per mesh (nu mode on [0, 10] cm, births on the
    ten 10-cm regions, the 61-point grid): the series TFM from my own mesh TFM
    with my own two-moment kernels on my own series moments, the FV response
    from noise_block + fission_forcing (births = N (h/L)(dphi/phi0 + w)), the
    continuous diffusion response from the closed form and the continuous
    transport response from the analytical production series with births =
    N x production."""
    if REAL is None:
        pytest.skip('real data absent')
    out = {}
    xd = np.stack([diffusion_continuous_cf(om, L0, (0.0, 10.0), DET_IV, NSF0)['nu'][0]
                   for om in W])
    medium = {'D': D0, 'v': V0, 'sigma_a': SA0, 'nu_sigma_f': NSF0, 'u': 0.0}
    for mk, nb in V8_NB.items():
        e = np.linspace(0.0, L0, nb + 1)
        h = np.diff(e)
        x0 = h / L0
        w = _region(e, 0.0, 10.0).astype(float)
        dets = np.array([_region(e, lo, hi) for lo, hi in DET_IV], dtype=float)
        M = own_series_moments(e)
        k2m = np.empty((61, 10), dtype=complex)
        p0 = M[0] @ x0
        for i, om in enumerate(W):
            s = 1j * om
            N = emission(s)
            P = M[0] * own_two_moment_F(M, s)
            k2m[i] = dets @ np.linalg.solve(np.eye(nb) - N * P, N * w * p0)
        mesh = Mesh1D(cell_centers=0.5 * (e[:-1] + e[1:]), cell_widths=h, length=L0)
        bn, bc = fission_forcing(np.ones(nb), w, NSF0, PREC0)
        rhs = np.concatenate([bn.ravel(), bc.ravel()])
        fv = np.empty((61, 10), dtype=complex)
        for i, om in enumerate(W):
            sol = spla.spsolve(noise_block(mesh, medium, PREC0, om).tocsc(), rhs)[:nb]
            fv[i] = dets @ (emission(1j * om) * x0 * (sol + w))
        prod = A.slab_series_response(W, e, w, precursors=PREC0, n_terms=2 ** 15,
                                      **mat())['production']
        xt = (emission(1j * W)[:, None] * prod) @ dets.T
        out[mk] = {'k2m': k2m, 'fv': fv, 'xd': xd, 'xt': xt}
    return out


@real
@pytest.mark.parametrize('mk', ['X20', 'X50'])
def test_real_v8_references_recomputed(mk, own_v8, record_property):
    """The stored V8 references against mine (own_v8): series TFM <= 1e-9, FV
    <= 1e-10, continuous diffusion <= 1e-9, continuous transport <= 1e-8; the
    prediction telescopes to series - FV (<= 1e-12); the informativeness
    ratio |X_T - X_D|/se (my se of the stored replicas) equals the record."""
    a = np.load(P6B / 'v8' / 'gates_arrays.npz')
    mine = own_v8[mk]
    assert rel(a[f'v8_{mk}_series_two_moment'][:, :, 0], mine['k2m']) <= 1e-9
    record_property('margin:test_real_v8_references_recomputed:1',
                    float(rel(a[f'v8_{mk}_series_two_moment'][:, :, 0], mine['k2m'])))
    record_property('limit:test_real_v8_references_recomputed:1', float(1e-9))
    assert rel(a[f'v8_{mk}_fv'][:, :, 0], mine['fv']) <= 1e-10
    record_property('margin:test_real_v8_references_recomputed:2',
                    float(rel(a[f'v8_{mk}_fv'][:, :, 0], mine['fv'])))
    record_property('limit:test_real_v8_references_recomputed:2', float(1e-10))
    assert rel(a[f'v8_{mk}_continuous_diffusion'][:, :, 0], mine['xd']) <= 1e-9
    record_property('margin:test_real_v8_references_recomputed:3',
                    float(rel(a[f'v8_{mk}_continuous_diffusion'][:, :, 0], mine['xd'])))
    record_property('limit:test_real_v8_references_recomputed:3', float(1e-9))
    assert rel(a[f'v8_{mk}_continuous_transport'][:, :, 0], mine['xt']) <= 1e-8
    record_property('margin:test_real_v8_references_recomputed:4',
                    float(rel(a[f'v8_{mk}_continuous_transport'][:, :, 0], mine['xt'])))
    record_property('limit:test_real_v8_references_recomputed:4', float(1e-8))
    terms = sum(a[f'v8_{mk}_{t}'] for t in ('transport_minus_diffusion', 'tfm_mesh_term',
                                             'kernel_form', 'fv_dx2_term'))
    assert rel(terms, a[f'v8_{mk}_series_two_moment'] - a[f'v8_{mk}_fv']) <= 1e-12
    record_property('margin:test_real_v8_references_recomputed:5',
                    float(rel(terms, a[f'v8_{mk}_series_two_moment']-a[f'v8_{mk}_fv'])))
    record_property('limit:test_real_v8_references_recomputed:5', float(1e-12))
    K = a[f'v8_{mk}_K'][:, :, :, 0]
    se = np.sqrt((np.abs(K - K.mean(axis=0)) ** 2).sum(axis=0) / 9) / math.sqrt(10)
    ratio = np.abs(mine['xt'] - mine['xd']) / se
    assert abs(ratio.max() / REC_V8['informative'][mk] - 1) <= 1e-6
    record_property('margin:test_real_v8_references_recomputed:6',
                    float(abs(ratio.max()/REC_V8['informative'][mk]-1)))
    record_property('limit:test_real_v8_references_recomputed:6', float(1e-6))
    assert ratio.max() > 5.0 and W[np.any(ratio > 5.0, axis=1)].min() == pytest.approx(
        REC_V8['omega_min_informative'], rel=1e-12)
    record_property('margin:test_real_v8_references_recomputed:7',
                    float(ratio.max()))
    record_property('limit:test_real_v8_references_recomputed:7', float(5.0))
    record_property('margin:test_real_v8_references_recomputed:8',
                    float(abs(W[np.any(ratio > 5.0, axis=1)].min()
                              / REC_V8['omega_min_informative']-1)))
    record_property('limit:test_real_v8_references_recomputed:8', float(1e-12))


def _ratio_stats(t20, t50):
    """|t20|/|t50| statistics over the points where both are nonzero."""
    a, b = np.abs(t20), np.abs(t50)
    ok = (a > 0) & (b > 0)
    r = a[ok] / b[ok]
    med = float(np.median(r))
    return {'median': med, 'min': float(r.min()), 'max': float(r.max()),
            'p05': float(np.percentile(r, 5)), 'p95': float(np.percentile(r, 95)),
            'of_max_abs': float(a.max() / b.max()), 'n_points': int(r.size),
            'order_median': math.log(med) / math.log(2.5)}


@real
def test_real_v8_fv_evidence(own_v8, record_property):
    """The FV evidence of V8.field_fv (REV-1c8c250-01): from the record's own
    X_D - FV arrays my ratio statistics |X20|/|X50| (median, min, max, 5/95 %,
    ratio of the maxima, order ln(median)/ln(h20/h50)) equal fv_evidence to
    1e-12; from my independent X_D (closed form) and FV the median ratio is
    6.2483 and the maxima ratio 6.24997 (to 1e-6), second order (6.25, order
    1.9997); per mesh max |X_D - FV| and its ratio to the replica se as
    recorded."""
    ev = _gj('v8')['gates']['V8.field_fv']['fv_evidence']
    a = np.load(P6B / 'v8' / 'gates_arrays.npz')
    st = _ratio_stats(a['v8_X20_fv_dx2_term'], a['v8_X50_fv_dx2_term'])
    rec = ev['ratio_X20_over_X50']
    _p3a_worst_1, _p3a_worst_2 = 0.0, 0.0
    for k in ('median', 'min', 'max', 'p05', 'p95', 'of_max_abs'):
        assert abs(st[k] / rec[k] - 1) <= 1e-12, k
        _p3a_worst_1 = max(_p3a_worst_1, float(abs(st[k]/rec[k]-1)))
        assert abs(rec[k] / REC_V8['fv_evidence'][k] - 1) <= 1e-15, k
        _p3a_worst_2 = max(_p3a_worst_2,
                           float(abs(rec[k]/REC_V8['fv_evidence'][k]-1)))
    record_property('margin:test_real_v8_fv_evidence:1', float(_p3a_worst_1))
    record_property('limit:test_real_v8_fv_evidence:1', float(1e-12))
    record_property('margin:test_real_v8_fv_evidence:2', float(_p3a_worst_2))
    record_property('limit:test_real_v8_fv_evidence:2', float(1e-15))
    assert st['n_points'] == rec['n_points'] == REC_V8['fv_evidence']['n_points']
    assert abs(st['order_median'] / ev['order_median'] - 1) <= 1e-12
    record_property('margin:test_real_v8_fv_evidence:3',
                    float(abs(st['order_median']/ev['order_median']-1)))
    record_property('limit:test_real_v8_fv_evidence:3', float(1e-12))
    assert ev['expected_second_order'] == 6.25
    mine = _ratio_stats(own_v8['X20']['xd'] - own_v8['X20']['fv'],
                        own_v8['X50']['xd'] - own_v8['X50']['fv'])
    assert abs(mine['median'] / REC_V8['fv_evidence']['median'] - 1) <= 1e-6
    record_property('margin:test_real_v8_fv_evidence:4',
                    float(abs(mine['median']/REC_V8['fv_evidence']['median']-1)))
    record_property('limit:test_real_v8_fv_evidence:4', float(1e-6))
    assert abs(mine['of_max_abs'] / REC_V8['fv_evidence']['of_max_abs'] - 1) <= 1e-6
    record_property('margin:test_real_v8_fv_evidence:5',
                    float(abs(mine['of_max_abs']/REC_V8['fv_evidence']['of_max_abs']-1)))
    record_property('limit:test_real_v8_fv_evidence:5', float(1e-6))
    assert abs(mine['order_median'] - 2.0) <= 1e-3 and abs(mine['of_max_abs'] - 6.25) <= 1e-3
    record_property('margin:test_real_v8_fv_evidence:6',
                    float(abs(mine['order_median']-2.0)))
    record_property('limit:test_real_v8_fv_evidence:6', float(1e-3))
    record_property('margin:test_real_v8_fv_evidence:7',
                    float(abs(mine['of_max_abs']-6.25)))
    record_property('limit:test_real_v8_fv_evidence:7', float(1e-3))
    _p3a_worst_8, _p3a_worst_9, _p3a_worst_10 = 0.0, 0.0, 0.0
    for mk in ('X20', 'X50'):
        K = a[f'v8_{mk}_K'][:, :, :, 0]
        se = np.sqrt((np.abs(K - K.mean(axis=0)) ** 2).sum(axis=0) / 9) / math.sqrt(10)
        d = np.abs(own_v8[mk]['xd'] - own_v8[mk]['fv'])
        pm = ev['per_mesh'][mk]
        assert abs(d.max() / pm['max_abs'] - 1) <= 1e-8
        _p3a_worst_8 = max(_p3a_worst_8, float(abs(d.max()/pm['max_abs']-1)))
        assert abs((d / se).max() / pm['max_over_se'] - 1) <= 1e-8
        _p3a_worst_9 = max(_p3a_worst_9, float(abs((d/se).max()/pm['max_over_se']-1)))
        assert pm['cells'] == V8_NB[mk] and pm['fv_backward_error_max'] <= 1e-14
        _p3a_worst_10 = max(_p3a_worst_10, float(pm['fv_backward_error_max']))
    record_property('margin:test_real_v8_fv_evidence:8', float(_p3a_worst_8))
    record_property('limit:test_real_v8_fv_evidence:8', float(1e-8))
    record_property('margin:test_real_v8_fv_evidence:9', float(_p3a_worst_9))
    record_property('limit:test_real_v8_fv_evidence:9', float(1e-8))
    record_property('margin:test_real_v8_fv_evidence:10', float(_p3a_worst_10))
    record_property('limit:test_real_v8_fv_evidence:10', float(1e-14))


@real
def test_real_v8_field_gate_t2_recomputed(record_property):
    """My T2 of the stored replica fields (both meshes, 20 observables)
    against my series TFM: the maximum over the 260 gate points equals the
    recorded 53.30 (to 1e-8), below my c1(260) = 105.141: nothing is
    rejected, step 1 included; the FV-identity T2 (K - FV against the summed
    prediction) equals the series-gate T2 (telescoping) to 1e-9."""
    a = np.load(P6B / 'v8' / 'gates_arrays.npz')
    t2s, t2f = [], []
    for mk in ('X20', 'X50'):
        K = a[f'v8_{mk}_K'][:, :, :, 0]
        t2s.append(_hotelling_t2_mine(K, a[f'v8_{mk}_series_two_moment'][:, :, 0]))
        pred = sum(a[f'v8_{mk}_{t}'] for t in ('transport_minus_diffusion', 'tfm_mesh_term',
                                                'kernel_form', 'fv_dx2_term'))[:, :, 0]
        t2f.append(_hotelling_t2_mine(K - a[f'v8_{mk}_fv'][None, :, :, 0], pred))
    t2s, t2f = np.concatenate(t2s, axis=1), np.concatenate(t2f, axis=1)
    assert abs(t2s[GI].max() / REC_V8['series_T2'] - 1) <= 1e-8
    record_property('margin:test_real_v8_field_gate_t2_recomputed:1',
                    float(abs(t2s[GI].max()/REC_V8['series_T2']-1)))
    record_property('limit:test_real_v8_field_gate_t2_recomputed:1',
                    float(1e-8))
    assert np.max(np.abs(t2f - t2s) / t2s) <= 1e-9
    record_property('margin:test_real_v8_field_gate_t2_recomputed:2',
                    float(np.max(np.abs(t2f-t2s)/t2s)))
    record_property('limit:test_real_v8_field_gate_t2_recomputed:2',
                    float(1e-9))
    assert t2s[GI].max() < t2_critical(10, 260)
    record_property('margin:test_real_v8_field_gate_t2_recomputed:3',
                    float(t2s[GI].max()/t2_critical(10, 260)))
    record_property('limit:test_real_v8_field_gate_t2_recomputed:3',
                    float(1.0))
    assert abs(REC_V8['crit'] / t2_critical(10, 260) - 1) <= 1e-12
    record_property('margin:test_real_v8_field_gate_t2_recomputed:4',
                    float(abs(REC_V8['crit']/t2_critical(10, 260)-1)))
    record_property('limit:test_real_v8_field_gate_t2_recomputed:4',
                    float(1e-12))
    hs = C.holm_sidak(t2_p_value(t2s[GI]).ravel(), family=0.99)
    assert hs['n_rejected'] == 0


# Record entries that are rounding errors themselves (a difference of two sums
# at the last bits, a backward error): their value depends on the BLAS kernel
# and thread count (OPENBLAS_CORETYPE=Haswell: T2_max_rel_diff_vs_series_gate
# 1.5e-12 vs 2.9e-12, the V8 FV prediction identity 3.5e-17 vs ~1e-17), so a
# rerun holds them to their order of magnitude; numbers below 1e-14 in the gates
# (identity checks, FV backward errors) are rounding level too.
ROUNDING_KEYS = {'T2_max_rel_diff_vs_series_gate', 'max_tail_estimate',
                 'max_tail_estimate_on_mask', 'max_tail_over_se',
                 'T2_max_rel_diff_vs_production'}
# report subtrees whose every value is rounding level (k / sum M - 1 ~ 1e-16):
# their flags may flip (bias_flag under Haswell); values are held to the atol
ROUNDING_SUBTREES = {'k_over_sum_M_minus_1'}
GATE_TOL = (1e-9, 1e-14)      # (rtol, atol) of a rerun's gate values
REPORT_TOL = (1e-6, 1e-9)     # (rtol, atol) of a rerun's report values (diagnostics)


def _compare_record(new, old, tol, path='', rounding=False, subtree=False):
    """Structure, strings and None exactly; bools exactly (except in a
    rounding subtree); numbers to |new - old| <= rtol |old| + atol, a
    rounding-level entry (ROUNDING_KEYS) to within 10x of max(|old|, 1e-15)."""
    if isinstance(old, dict):
        assert set(new) == set(old), path
        for k in old:
            _compare_record(new[k], old[k], tol, f'{path}/{k}', rounding or k in ROUNDING_KEYS,
                            subtree or k in ROUNDING_SUBTREES)
    elif isinstance(old, list):
        assert len(new) == len(old), path
        for i, (x, y) in enumerate(zip(new, old)):
            _compare_record(x, y, tol, f'{path}[{i}]', rounding, subtree)
    elif isinstance(old, bool):
        assert isinstance(new, bool) and (subtree or new == old), path
    elif old is None or isinstance(old, str):
        assert new == old, path
    elif rounding:
        assert abs(new) <= 10 * max(abs(old), 1e-15), path
    else:
        assert abs(new - old) <= tol[0] * abs(old) + tol[1], (path, new, old)


def _compare_arrays(new_path, old_path):
    """Every array of a rerun to 1e-7 of its record maximum (Haswell moves the
    jackknife-bias and kernel-form differences by up to 5.5e-8 of theirs);
    integer/bool arrays exactly; the series tail estimates (differences of
    two truncated series at the last bits) to their order of magnitude."""
    an, ao = np.load(new_path), np.load(old_path)
    assert set(an.files) == set(ao.files)
    for k in ao.files:
        a, b = an[k], ao[k]
        assert a.shape == b.shape and a.dtype == b.dtype, k
        if b.dtype.kind not in 'fc':
            assert np.array_equal(a, b), k
        elif k.endswith('series_tail_estimate'):
            assert np.abs(a).max() <= 10 * max(np.abs(b).max(), 1e-15), k
        else:
            nan = np.isnan(b)
            assert np.array_equal(np.isnan(a), nan), k
            if np.any(~nan) and np.abs(b[~nan]).max() > 0:
                assert np.max(np.abs(a[~nan] - b[~nan])) <= 1e-7 * np.abs(b[~nan]).max(), k


def _rerun(camp, cfg, out):
    return TC.main(['mg-gates', '--campaign-dir', str(CAMP / camp), '--config',
                    str(ROOT / 'configs' / 'tfm' / cfg), '--out-dir', str(out)])


@real
def test_real_v7_rerun_reproduces_the_record(tmp_path, capsys):
    """mg-gates on the P6a V7 campaign with the committed config: exit 0, the
    record's summary and every gate value of p6b-r3 to 1e-9 and every report
    value to 1e-6 (BLAS kernels and threads may differ; rounding-level
    entries to their order of magnitude); the arrays to 1e-7 of their
    maximum."""
    out = tmp_path / 'v7'
    assert _rerun('v7', 'mg_v7_infinite_1g.yaml', out) == 0, capsys.readouterr().err
    new, old = json.loads((out / 'gates.json').read_text()), _gj('v7')
    assert new['gate_summary'] == old['gate_summary'] and new['passed'] is True
    assert (new['n_gates'], new['identities']) == (old['n_gates'], old['identities'])
    _compare_record(new['gates'], old['gates'], GATE_TOL)
    _compare_record(new['reports'], old['reports'], REPORT_TOL)
    _compare_arrays(out / 'gates_arrays.npz', P6B / 'v7' / 'gates_arrays.npz')


# the default-suite V8 scoring: the record's computation with fewer series modes
# (transfers and responses 2^12, their check 2^10, moments 2^17, their check 2^16):
# ~9 s instead of ~50 s; the series truncation then moves values by <= ~2e-6
FAST_TERMS = {'SERIES_TERMS': 2 ** 12, 'SERIES_CHECK_TERMS': 2 ** 10, 'MOMENT_TERMS': 2 ** 17,
              'MOMENT_TERMS_CHECK': 2 ** 16}


@pytest.fixture(scope='module')
def v8_fast(tmp_path_factory):
    """mg-gates V8 on the P6a campaign in-process with FAST_TERMS: (exit
    code, gates.json, the output dir)."""
    if REAL is None:
        pytest.skip('real data absent')
    mp = pytest.MonkeyPatch()
    for k, v in FAST_TERMS.items():
        mp.setattr(TC, k, v)
    out = tmp_path_factory.mktemp('v8_fast') / 'v8'
    try:
        rc = _rerun('v8', 'mg_v8_slab_1g.yaml', out)
    finally:
        mp.undo()
    body = json.loads((out / 'gates.json').read_text()) if rc in (0, 1) else None
    return rc, body, out


@real
def test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record(v8_fast, record_property):
    """The V8 scoring run in the default suite (REV-f93b722-01; FAST_TERMS):
    exit 0 and the record's gate_summary (the identity entry included),
    n_gates and identities; the identity holds within its tolerances; every
    gate verdict, every O1 count, the informativeness record (verdicts,
    observable, omegas, counts exactly; ratios to 1e-6), the FV evidence (to
    1e-6), the gate T2 maxima (to 1e-6), the decomposition maxima (to 1e-5)
    and the static fields (to 1e-12) as recorded."""
    rc, new, out = v8_fast
    assert rc == 0
    old = _gj('v8')
    assert new['gate_summary'] == old['gate_summary'] == {**{k: True for k in V8_GATES},
                                                          'V8.field_fv': IDENTITY_SUMMARY}
    assert (new['n_gates'], new['identities']) == (3, ['V8.field_fv'])
    assert new['series_terms'] == {'transfer_and_response': 2 ** 12, 'moments': 2 ** 17,
                                   'moments_tail_check': 2 ** 16,
                                   'transfer_and_response_tail_check': 2 ** 10}
    g, go = new['gates'], old['gates']
    fv = g['V8.field_fv']
    assert (fv['kind'], fv['identity_of'], fv['independent'], fv['pass'], fv['holds']) == \
        ('identity', 'V8.field_series_tfm', False, None, True)
    ic = fv['identity_checks']
    assert ic['T2_max_rel_diff_vs_series_gate'] <= 1e-8
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:1',
                    float(ic['T2_max_rel_diff_vs_series_gate']))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:1',
                    float(1e-8))
    assert ic['prediction_minus_tfm_2m_minus_fv_max_rel_absmax'] <= 1e-12
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:2',
                    float(ic['prediction_minus_tfm_2m_minus_fv_max_rel_absmax']))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:2',
                    float(1e-12))
    assert ic['verdict_and_rejections_equal_series_gate'] is True
    _p3a_worst_3 = 0.0
    for k in ('median', 'of_max_abs', 'max', 'p95'):
        assert abs(fv['fv_evidence']['ratio_X20_over_X50'][k]
                   / go['V8.field_fv']['fv_evidence']['ratio_X20_over_X50'][k] - 1) <= 1e-6, k
        _p3a_worst_3 = max(_p3a_worst_3, float(abs(
            fv['fv_evidence']['ratio_X20_over_X50'][k]
            / go['V8.field_fv']['fv_evidence']['ratio_X20_over_X50'][k]-1)))
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:3',
                    float(_p3a_worst_3))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:3',
                    float(1e-6))
    assert abs(fv['fv_evidence']['order_median'] / REC_V8['fv_evidence']['order_median']
               - 1) <= 1e-6
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:4',
                    float(abs(fv['fv_evidence']['order_median']
                              / REC_V8['fv_evidence']['order_median']-1)))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:4',
                    float(1e-6))
    for k in ('V8.field_series_tfm',):
        for q in ('pass', 'gated', 'band_pass', 'n_rejected', 'n_points_family'):
            assert g[k][q] == go[k][q], q
        assert abs(g[k]['gate_T2_max'] / go[k]['gate_T2_max'] - 1) <= 1e-6
        record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:5',
                        float(abs(g[k]['gate_T2_max']/go[k]['gate_T2_max']-1)))
        record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:5',
                        float(1e-6))
    assert abs(fv['computation']['gate_T2_max'] / REC_V8['fv_T2'] - 1) <= 1e-6
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:6',
                    float(abs(fv['computation']['gate_T2_max']/REC_V8['fv_T2']-1)))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:6',
                    float(1e-6))
    assert g['V8.series_tail']['pass'] is True and g['V8.element_moments']['pass'] is True
    _p3a_worst_7 = 0.0
    for mk in ('X20', 'X50'):
        for m in ('M0', 'M1', 'M2'):
            s, so = g['V8.element_moments']['per_mesh'][mk][m], \
                go['V8.element_moments']['per_mesh'][mk][m]
            for q in ('pass', 'n_elements', 'count_above_z_none', 'share_above_z_share',
                      'n_z_between_rounded_and_exact_threshold'):
                assert s[q] == so[q], (mk, m, q)
            assert abs(s['max_abs_z'] / so['max_abs_z'] - 1) <= 1e-6
            _p3a_worst_7 = max(_p3a_worst_7,
                               float(abs(s['max_abs_z']/so['max_abs_z']-1)))
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:7',
                    float(_p3a_worst_7))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:7',
                    float(1e-6))
    rep, ro = new['reports'], old['reports']
    assert rep['informativeness']['informative'] is True
    _p3a_worst_8, _p3a_worst_9, _p3a_worst_10, _p3a_worst_11 = 0.0, 0.0, 0.0, 0.0
    for mk in ('X20', 'X50'):
        inf, io = rep['informativeness']['per_mesh'][mk], ro['informativeness']['per_mesh'][mk]
        for q in ('informative', 'informative_on_gate_omegas', 'omega_at_max',
                  'observable_at_max', 'omega_min_informative', 'n_points_informative',
                  'threshold_se'):
            assert inf[q] == io[q], (mk, q)
        for q in ('max_ratio_over_se', 'max_ratio_over_se_gate_omegas'):
            assert abs(inf[q] / io[q] - 1) <= 1e-6, (mk, q)
            _p3a_worst_8 = max(_p3a_worst_8, float(abs(inf[q]/io[q]-1)))
        assert rep[mk]['informativeness'] == inf
        for part in ('decomposition_max_abs', 'decomposition_max_over_se'):
            for q, v in ro[mk][part].items():
                assert abs(rep[mk][part][q] / v - 1) <= 1e-5, (mk, part, q)
                _p3a_worst_9 = max(_p3a_worst_9, float(abs(rep[mk][part][q]/v-1)))
        for q, v in ro[mk]['static_fields'].items():
            if isinstance(v, float):
                assert abs(rep[mk]['static_fields'][q] / v - 1) <= 1e-12, (mk, q)
                _p3a_worst_10 = max(_p3a_worst_10,
                                    float(abs(rep[mk]['static_fields'][q]/v-1)))
        assert rep[mk]['prediction_identity_max_rel_absmax'] <= 1e-12
        _p3a_worst_11 = max(_p3a_worst_11,
                            float(rep[mk]['prediction_identity_max_rel_absmax']))
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:8',
                    float(_p3a_worst_8))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:8',
                    float(1e-6))
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:9',
                    float(_p3a_worst_9))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:9',
                    float(1e-5))
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:10',
                    float(_p3a_worst_10))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:10',
                    float(1e-12))
    record_property('margin:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:11',
                    float(_p3a_worst_11))
    record_property('limit:test_real_v8_scoring_with_fewer_series_modes_reproduces_the_record:11',
                    float(1e-12))


@real
def test_real_v8_broken_fv_identity_exits_2(tmp_path, capsys, monkeypatch):
    """A constructed broken identity: the FV comparison's band (the second
    Hotelling band of the V8 scoring) with its T2 scaled by 1 + 1e-6, i.e.
    no longer the series gate's to 1e-8: the scoring refuses it as a broken
    computation (exit 2, 'V8 FV identity does not hold'), nothing written.
    Few series modes: the identity check is independent of them."""
    for k, v in {'SERIES_TERMS': 2 ** 9, 'SERIES_CHECK_TERMS': 2 ** 8, 'MOMENT_TERMS': 2 ** 12,
                 'MOMENT_TERMS_CHECK': 2 ** 11}.items():
        monkeypatch.setattr(TC, k, v)
    orig, calls = TC._band, []

    def band(*a, **kw):
        b = orig(*a, **kw)
        calls.append(1)
        if len(calls) == 2:
            b['T2'] = b['T2'] * (1 + 1e-6)
        return b
    monkeypatch.setattr(TC, '_band', band)
    out = tmp_path / 'v8'
    rc = _rerun('v8', 'mg_v8_slab_1g.yaml', out)
    err = capsys.readouterr().err
    assert rc == 2 and 'V8 FV identity does not hold' in err and 'T2 1.000e-06' in err, err
    assert len(calls) == 2 and not out.exists()


@real
@pytest.mark.skipif(os.environ.get('MSRNOISE_P6B_RERUN_V8') != '1',
                    reason='the full V8 rerun takes ~1 min: set MSRNOISE_P6B_RERUN_V8=1 (the '
                           'default suite scores V8 with fewer series modes)')
def test_real_v8_rerun_reproduces_the_record(tmp_path, capsys):
    """mg-gates on the P6a V8 campaign at the record's series modes (opt-in):
    exit 0, gate_summary equal to p6b-r3's (the identity entry included),
    every gate value to 1e-9, report value to 1e-6 and array to 1e-7 of its
    maximum (as for V7)."""
    out = tmp_path / 'v8'
    assert _rerun('v8', 'mg_v8_slab_1g.yaml', out) == 0, capsys.readouterr().err
    new, old = json.loads((out / 'gates.json').read_text()), _gj('v8')
    assert new['gate_summary'] == old['gate_summary'] and new['passed'] is True
    assert (new['n_gates'], new['identities']) == (old['n_gates'], old['identities'])
    _compare_record(new['gates'], old['gates'], GATE_TOL)
    _compare_record(new['reports'], old['reports'], REPORT_TOL)
    _compare_arrays(out / 'gates_arrays.npz', P6B / 'v8' / 'gates_arrays.npz')
