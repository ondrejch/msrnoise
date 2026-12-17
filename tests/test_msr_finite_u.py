"""TASK-20261018-01: the finite-velocity two-group Green's matrix
``literature.msr_two_group_finite_u`` (P2 implementation abbaeb1; F1 repair
e0fc872: multiple shooting with a refine-2 determinacy check refused above
1e-3, the precursor deficit, the spectrum-sum and tiny-u checks;
REV-abbaeb1-05/-06).

References:
* msrnoise.flowing.green_function, the independent finite-u route
  (F1, REV-f174e16-02): the flowing solver's exact point-source response,
  coded separately (its state matrix flowing._a_matrix assembled from a
  medium dict, its own multiple-shooting layout and sparse LU), on the same
  bare slab (x shifted by a, zero-flux faces, loop_time_s = loop_length/u,
  return_fraction r). It checks the model, not only the arithmetic: open
  inlet, closed circuits with r = 1 and r < 1, omega = 0, 1 and 30 rad/s,
  both forms, slabs to a = 150 cm (and a = 500 cm on the shipped medium), a
  stiff thermal group, a precursor-fed thermal group, and the u -> 0 end
  through the solver (REV-de0f6bc-02);
* the steady circuit balance and the weighted (Galerkin) balances, computed
  here from the returned flux alone: the precursor density is rebuilt from
  the flux by the test's own solution of u C' = beta F - (lam + i omega) C
  with the loop law C(-a) = h C(a), h = r exp(-(lam + i omega) loop/u);
* tests/fixtures/msr_fu_references.json (generator
  tests/fixtures/make_msr_fu_references.py, 120-digit mpmath): independent of
  the function in precision and code, NOT in the model: the generator
  transcribes the same P1 state matrix and boundary rows (review r1). It
  pins the arithmetic at a = 8 cm;
* msrnoise.uinf.green_function for the u -> infinity limit (P4c-U);
* msrnoise.literature.iet_green_matrix for the u = 0 static limit.

msrnoise has no two-group solver at u = 0 (flowing and noise_field refuse
u <= 0, operators.noise_block is one group with reflecting faces), so the
static end is the closed form iet_green_matrix, reached by the solver route
through u -> 0+ (flowing.green_function at u = 0.1, 0.01, 1e-3 cm/s).

Media (D1, D2 != 1 everywhere, so a lost factor D is visible): the fixture's
(a = 8 cm, subcritical, iet_kinf 0.871), the shipped msr_2g_flowing (a = 50
cm), the test author's fast medium FAST (a = 40 cm; chi_p and chi_d split,
so the precursors feed the thermal group), and STIFF (the fixture medium
with a thermal group of D2 = 0.04 cm, sigma_a2 = 1 /cm: growth rate 4.9
/cm). The fixture's a = 8 cm dates from the single-shooting implementation
(until F1), whose double-precision 3 x 3 boundary system lost accuracy with
the slab length (on the fixture medium wrong by 2.2e-5 .. 1.6e-4 at a = 50
cm and singular in 3 of 24 cases at a = 75 cm, review r1); F1 has no such
limit, and the flowing-route tests run a = 100-150 cm (500 cm on the
shipped medium), where the single-shooting code returned matrices wrong by
1e-4 to 40 without an error.

Metrics are per component, max|got - ref| / max|ref| (abs-max denominators,
AGENTS.md), group by group: until F1 the helper rel_max compared whole source
columns over both groups with one denominator, so a weak group was held to
the strong group's scale (F1 test fix; every P2 test still passes).

Tolerance provenance (REV-de0f6bc-01). No tolerance here was recorded before
its measurement. The P2 tolerances (de0f6bc: the fixture 1e-9, the u -> 0
6e-4/1e-4/1e-5 and 1e-3/1e-4/1e-5, the u -> infinity bound 20 |lam + i
omega| T/u and its ratio windows, the jump 1e-6) entered in the same commit
as the measurements they quote, so "preregistered" (the P2 wording) cannot be
checked; they are set with the measurements. The F1 tolerances were set by
the F1 test author after measuring on owl (native OpenBLAS kernel), each with
its measured worst quoted beside it and a margin of at least 20x unless
stated. Speeds and frequencies are those of the P2 tests where they exist.
The owner's G-A decision (2026-10-19) applies to the F1 change of values: 4
of 720 grid cases moved by 1.13e-9 to 1.24e-9, corrections of the old
single-shooting error (old vs truth 1.24e-9, new 1.7e-14); no test here
pinned the old values (the P2 module passes unchanged on e0fc872).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from msrnoise import flowing, literature, uinf

FIXTURE = Path(__file__).parent / 'fixtures' / 'msr_fu_references.json'
DOC = json.loads(FIXTURE.read_text())
MED = DOC['meta']['medium']

# the D form is L G = I delta, J_g = D_g phi_g'
KS = dict(
    a=MED['a'], D1=MED['D1'], D2=MED['D2'], v1=MED['v1'], v2=MED['v2'],
    sigma_a1=MED['sigma_a1'], sigma_a2=MED['sigma_a2'],
    nu_sigma_f1=MED['nu_sigma_f1'], nu_sigma_f2=MED['nu_sigma_f2'],
    sigma_r=MED['sigma_r'], beta=MED['beta'], lam=MED['lam'],
    chi_p1=MED['chi_p1'], chi_p2=MED['chi_p2'],
    chi_d1=MED['chi_d1'], chi_d2=MED['chi_d2'],
)
A = MED['a']
L = 2 * A
LOOP = MED['loop']
R = MED['r']


def fu(x, x0, omega, *, u, loop_length, r=R, form='D', **over):
    p = dict(KS, **over)
    return literature.msr_two_group_finite_u(
        x=x, x0=x0, omega=omega, u=u, loop_length=loop_length, r=r,
        form=form, **p)


def fu_medium(u: float) -> dict:
    """The msrnoise.uinf medium dict of the same physics."""
    return dict(D=[MED['D1'], MED['D2']], v=[MED['v1'], MED['v2']],
                sigma_a=[MED['sigma_a1'], MED['sigma_a2']],
                nu_sigma_f=[MED['nu_sigma_f1'], MED['nu_sigma_f2']],
                u=u,
                scatter=[[0.0, 0.0], [MED['sigma_r'], 0.0]],
                chi_prompt=[MED['chi_p1'], MED['chi_p2']])


def fu_precursors() -> list[dict]:
    return [dict([('beta', [MED['beta'], MED['beta']]),
                  ('lambda', MED['lam']),
                  ('chi', [MED['chi_d1'], MED['chi_d2']])])]


def uinf_green(u: float, x, x0, omega, *, loop_length, a, med_factory,
               precursors, scatter=None) -> np.ndarray:
    """G[i, j] at each centred x in [-a, a] for sources j = 0, 1 via uinf
    (uinf works on [0, 2a]); the medium is med_factory(u)."""
    x_u = np.asarray(x, dtype=float) + a
    med = med_factory(u)
    if scatter is not None:
        med['scatter'] = scatter
    g = np.empty((x_u.size, 2, 2), dtype=complex)
    for j in (0, 1):
        out = uinf.green_function(med, precursors, 2 * a,
                                  loop_length, x_u, x0 + a, float(omega),
                                  form='D', group=j,
                                  left='zero_flux', right='zero_flux')
        g[:, :, j] = np.asarray(out['phi']).T
    return g


def uinf_green_fixture(u, x, x0, omega, **kw) -> np.ndarray:
    """The fixture-medium uinf comparison (the existing call shape)."""
    return uinf_green(u, x, x0, omega, a=A, med_factory=fu_medium,
                      precursors=fu_precursors(), **kw)


# The u -> infinity comparison at sigma_r = 0 (the scatter-free control):
# with sigma_r = 0 the two state matrices coincide, and the medium still
# carries D1 != D2 != 1, the chi_p birth spectrum, the scatter-free
# removals and both precursor-free/precursor couplings. The recorded
# sigma_r = 0.004 is directional (fast-row removal plus the thermal row's
# fast-group coupling), so it is exactly uinf's directional scatter
# [[0, 0], [sigma_r, 0]]; the recorded-scatter tests below run the limit
# with it (REV-f174e16-01).
UINF_OVER = dict(sigma_r=0.0)
UINF_SCATTER = [[0.0, 0.0], [0.0, 0.0]]
UINF_SCATTER_RECORDED = [[0.0, 0.0], [MED['sigma_r'], 0.0]]

# the shipped two-group flowing medium (configs/materials/
# msr_2g_flowing.yaml, the slab of configs/geometries/slab_1d_flowing.yaml
# at L = 100 cm; zero-flux faces here): directional scatter 8.3e-3
# (1 -> 2, the notebook's Sigma_R role), all prompt and delayed neutrons
# born fast, one precursor family.
SHIP = dict(a=50.0, D1=1.45, D2=0.85, v1=1.8e7, v2=4.0e5,
            sigma_a1=2.0e-3, sigma_a2=1.73e-2, nu_sigma_f1=1.0e-3,
            nu_sigma_f2=2.02e-2, sigma_r=8.3e-3, beta=6.4e-3, lam=0.0784,
            chi_p1=1.0, chi_p2=0.0, chi_d1=1.0, chi_d2=0.0)
SHIP_LOOP = 800.0

# F1: the test author's fast-spectrum medium (strong fast fission, prompt
# and delayed spectra both split, so the precursors also feed the thermal
# group: chi_d2 > 0, unlike the fixture and shipped media), and a stiff
# medium (the fixture's with a strongly absorbing thermal group: growth
# rate 4.9 /cm, so the layout cuts 1.2 cm segments instead of 10 cm).
FAST = dict(a=40.0, D1=1.9, D2=0.7, v1=1.5e8, v2=8.0e5,
            sigma_a1=5.0e-3, sigma_a2=1.0e-2, nu_sigma_f1=8.5e-3,
            nu_sigma_f2=1.4e-2, sigma_r=2.5e-3, beta=3.4e-3, lam=0.05,
            chi_p1=0.8, chi_p2=0.2, chi_d1=0.55, chi_d2=0.45)
STIFF = dict(KS, a=30.0, D2=0.04, sigma_a2=1.0, nu_sigma_f2=0.5)
MEDIA = dict(fixture=KS, shipped=SHIP, fast=FAST, stiff=STIFF)


def fu_ship(x, x0, omega, *, u, loop_length):
    return literature.msr_two_group_finite_u(
        x=x, x0=x0, omega=omega, u=u, loop_length=loop_length, r=1.0,
        form='D', **SHIP)


def lit(med, x, x0, omega, *, u, loop_length, r, form='D'):
    """msr_two_group_finite_u on a medium dict of this module."""
    return literature.msr_two_group_finite_u(
        x=x, x0=x0, omega=omega, u=u, loop_length=loop_length, r=r,
        form=form, **med)


def flowing_green(med, x, x0, omega, *, u, loop_length, r, form='D'):
    """G[:, i, j] by msrnoise.flowing.green_function: the same bare slab on
    [0, 2a] (x and x0 shifted by a), zero-flux faces, directional scatter
    [[0, 0], [sigma_r, 0]] (scatter[g][h] from h into g), the prompt
    spectrum chi_prompt, one precursor family with beta in both fissioning
    groups, loop_time_s = loop_length/u (None: open inlet), return_fraction
    r. Unit source in group j: column j."""
    a = med['a']
    medium = dict(D=[med['D1'], med['D2']], v=[med['v1'], med['v2']],
                  sigma_a=[med['sigma_a1'], med['sigma_a2']],
                  nu_sigma_f=[med['nu_sigma_f1'], med['nu_sigma_f2']],
                  u=u, scatter=[[0.0, 0.0], [med['sigma_r'], 0.0]],
                  chi_prompt=[med['chi_p1'], med['chi_p2']])
    precursors = [{'beta': [med['beta'], med['beta']], 'lambda': med['lam'],
                   'chi': [med['chi_d1'], med['chi_d2']]}]
    loop_time = None if loop_length is None else loop_length / u
    xs = np.asarray(x, dtype=float) + a
    G = np.empty((xs.size, 2, 2), dtype=complex)
    for j in (0, 1):
        out = flowing.green_function(medium, precursors, 2 * a, loop_time, r,
                                     xs, x0 + a, float(omega), form=form,
                                     group=j, left='zero_flux',
                                     right='zero_flux')
        G[:, :, j] = np.asarray(out['phi']).T
    return G


def medium_uinf(med):
    """uinf medium factory of a medium dict of this module."""
    def factory(u):
        return dict(D=[med['D1'], med['D2']], v=[med['v1'], med['v2']],
                    sigma_a=[med['sigma_a1'], med['sigma_a2']],
                    nu_sigma_f=[med['nu_sigma_f1'], med['nu_sigma_f2']],
                    u=u, scatter=[[0.0, 0.0], [med['sigma_r'], 0.0]],
                    chi_prompt=[med['chi_p1'], med['chi_p2']])
    return factory


def precursors_uinf(med):
    return [{'beta': [med['beta'], med['beta']], 'lambda': med['lam'],
             'chi': [med['chi_d1'], med['chi_d2']]}]


def shipped_uinf_medium(u: float) -> dict:
    """The msrnoise.uinf medium dict of the same physics."""
    return dict(D=[SHIP['D1'], SHIP['D2']], v=[SHIP['v1'], SHIP['v2']],
                sigma_a=[SHIP['sigma_a1'], SHIP['sigma_a2']],
                nu_sigma_f=[SHIP['nu_sigma_f1'], SHIP['nu_sigma_f2']],
                u=u,
                scatter=[[0.0, 0.0], [SHIP['sigma_r'], 0.0]],
                chi_prompt=[SHIP['chi_p1'], SHIP['chi_p2']])


def shipped_precursors() -> list[dict]:
    return [dict([('beta', [SHIP['beta'], SHIP['beta']]),
                  ('lambda', SHIP['lam']),
                  ('chi', [SHIP['chi_d1'], SHIP['chi_d2']])])]


def rel_max(got, ref) -> float:
    """Per-component max|got - ref| / max|ref|, worst component (group i,
    source j: the last two axes). A component that vanishes in ref must
    vanish in got (else inf). Until F1 this helper indexed ``got[...,
    comp]`` with the tuple comp = (i, j), which numpy reads as the column
    list [i, j] on the last axis: every "component" was a source column
    over both groups, with one denominator for both (a weak group was held
    to the strong one's scale, e.g. 1.46e-8 reported for a 4.1e-8 error)."""
    worst = 0.0
    got = np.asarray(got, dtype=complex)
    ref = np.asarray(ref, dtype=complex)
    for comp in np.ndindex(*np.shape(ref)[-2:]):
        g = got[(Ellipsis,) + comp]
        r = ref[(Ellipsis,) + comp]
        den = float(np.abs(r).max())
        if den == 0.0:
            if float(np.abs(g).max()) != 0.0:
                return math.inf
            continue
        worst = max(worst, float(np.abs(g - r).max() / den))
    return worst


# ---------------------------------------------------------------------------
# u = 0: delegation to the static limit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('form', ['D', 'grad2'])
@pytest.mark.parametrize('loop_length,r', [(LOOP, R), (LOOP, 0.7), (None, R)])
def test_u0_delegates_to_iet_green_matrix(form, loop_length, r):
    x = np.array([-6.0, 0.0, 2.0, 3.5, 7.0])
    got = fu(x, 2.0, 1.0, u=0.0, loop_length=loop_length, r=r, form=form)
    ref = literature.iet_green_matrix(
        x=x, x0=2.0, omega=1.0, form=form, **KS)
    assert got.shape == ref.shape == (5, 2, 2)
    assert np.array_equal(got, ref), 'u = 0 must delegate, bit for bit'
    # scalar x, and loop/r genuinely ignored at u = 0
    got_s = fu(0.0, 2.0, 1.0, u=0.0, loop_length=LOOP, r=r, form=form)
    ref_s = literature.iet_green_matrix(
        x=0.0, x0=2.0, omega=1.0, form=form, **KS)
    assert np.array_equal(got_s, ref_s)


def test_u0_open_inlet_closed_circuit_coincide_at_small_u():
    """At u = 1e-2 cm/s the loop transfer exp(-lam*loop/u) = exp(-6400)
    underflows to 0 in double precision, so the closed circuit is
    bit-for-bit the open inlet at the same speed."""
    x = np.array([-6.0, 0.0, 3.5, 7.0])
    closed = fu(x, -2.0, 1.0, u=1e-2, loop_length=LOOP, form='D')
    open_inlet = fu(x, -2.0, 1.0, u=1e-2, loop_length=None, form='D')
    assert np.array_equal(closed, open_inlet)


# ---------------------------------------------------------------------------
# u -> 0: convergence at nonzero u to the static iet_green_matrix
#
# The u = 0 delegation test above only pins the bitwise limit. A state
# matrix that transcribes a model term wrongly (e.g. a spurious sigma_r in
# the fast row's group-2 coupling) plateaus away from iet_green_matrix as
# u -> 0+ and is invisible to the u = 0 delegation; these tests catch it
# (REV-f174e16-01). The same limit through the flowing solver is
# test_u_to_zero_through_the_flowing_solver (F1, REV-de0f6bc-02).
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('x0', [2.0, -2.0])
def test_u_toward_zero_fixture(x0):
    """Open inlet, u = 10, 1, 0.1 cm/s, omega = 1 rad/s: the discrepancy
    against iet_green_matrix (same medium, both form and sigma_r) is O(u)
    -- the inlet precursor boundary layer of width u/|lam + i omega| -- and
    shrinks ~10x per decade. Tolerances 6e-4 / 1e-4 / 1e-5, set with the
    measurements in de0f6bc (P2; 2.3e-4..4.4e-4, 2.3e-5..5.2e-5,
    1.9e-6..4.1e-6 over x0; the first sits 1.4x below its tolerance)."""
    omega = 1.0
    x = np.array([-6.0, 0.0, 2.0, 3.5, 7.0])
    ref = literature.iet_green_matrix(x=x, x0=x0, omega=omega, form='D', **KS)
    tol = {10.0: 6e-4, 1.0: 1e-4, 0.1: 1e-5}
    rels = []
    for u in (10.0, 1.0, 0.1):
        got = fu(x, x0, omega, u=u, loop_length=None, form='D')
        rels.append(rel_max(got, ref))
        assert rels[-1] <= tol[u], (u, rels[-1], tol[u])
    # the leading correction is O(u): a tenfold speed drop shrinks it ~10x
    assert (10.0 / 3.0) <= rels[0] / rels[1] <= 30.0, rels
    assert (10.0 / 3.0) <= rels[1] / rels[2] <= 30.0, rels


def test_u_toward_zero_shipped():
    """The shipped msr_2g_flowing medium (a = 50 cm, x0 = 10, open inlet,
    omega = 1 rad/s): the same O(u) convergence to its static limit and
    1/u law. Tolerances 1e-3 / 1e-4 / 1e-5, set with the measurements in
    de0f6bc (P2; 5.6e-4, 2.0e-5, 1.9e-6: the first 1.8x below its
    tolerance)."""
    omega = 1.0
    x = np.array([-40.0, 0.0, 10.0, 25.0, 45.0])
    ref = literature.iet_green_matrix(x=x, x0=10.0, omega=omega, form='D',
                                      **SHIP)
    tol = {10.0: 1e-3, 1.0: 1e-4, 0.1: 1e-5}
    rels = []
    for u in (10.0, 1.0, 0.1):
        got = fu_ship(x, 10.0, omega, u=u, loop_length=None)
        rels.append(rel_max(got, ref))
        assert rels[-1] <= tol[u], (u, rels[-1], tol[u])
    assert (10.0 / 3.0) <= rels[0] / rels[1] <= 30.0, rels
    assert (10.0 / 3.0) <= rels[1] / rels[2] <= 30.0, rels


# ---------------------------------------------------------------------------
# u -> infinity: the finite-u path approaches msrnoise.uinf
#
# Each test checks rel(u) <= 20 |lam + i omega| T/u at u = 1e9, 1e8, 1e7
# cm/s (the P2 bound, set with its measurements in de0f6bc; it lies 4e5 to
# 5e7 above the measured discrepancy, so the ratio windows carry the power)
# and the 1/u law rel(u/10)/rel(u) in [10/3, 30] (the P2 window) on every
# decade; the shipped media's first decades had the lower bound 2.0 in P2
# and F1 until the owner's decision of 2026-10-19 (below).
#
# F1 redesign (REV-de0f6bc-01): a ratio's denominator must not be a
# roundoff floor. Each test measures the floor of its own comparison, rel at
# u = 1e16 and 1e300 cm/s, where the 1/u term (u rel(u) <= 0.19 measured) is
# below 2e-17, and requires every denominator rel(u) >= FLOOR_FACTOR = 30
# times that floor, so a flattened ratio fails instead of passing. Until F1
# the shipped closed circuit's rel(1e9) was the single-shooting floor
# (1.8e-11..6.1e-11, ratios 2.84..9.35 over both kernels in review r1),
# which is why its window was widened to 2.0; since e0fc872 it is 1.70e-11
# with ratio 10.00 (9.99 .. 10.00 over these tests), and the floors are <=
# 1.1e-14 (owl, native: the smallest denominator/floor over these tests is
# 267, fixture closed circuit). The guard (and its factor 30) is new in F1.
# Tightening the shipped first decades' 2.0 back to 10/3 was an open owner
# question beside it; the owner decided it post-results on 2026-10-19,
# "Tighten to 10/3" (declining "Keep 2.0"), on the measured ratio 10.00 on
# both OpenBLAS kernels (owl native SkylakeX and OPENBLAS_CORETYPE=Haswell;
# docstrings of the two shipped tests below).
# ---------------------------------------------------------------------------

FLOOR_U = (1e16, 1e300)
FLOOR_FACTOR = 30.0


def _inverse_u_decades(got_fn, ref, bound, speeds=(1e9, 1e8, 1e7)):
    """rel(u) for the speeds (each within bound(u)) and the comparison's
    roundoff floor max(rel(1e16), rel(1e300))."""
    rels = []
    for u in speeds:
        rels.append(rel_max(got_fn(u), ref))
        assert rels[-1] <= bound(u), (u, rels[-1], bound(u))
    floor = max(rel_max(got_fn(u), ref) for u in FLOOR_U)
    return rels, floor


def _assert_decade(rels, k, floor, lo=10.0 / 3.0, hi=30.0):
    """The decade from speeds[k] to speeds[k + 1] = speeds[k]/10: its
    denominator rels[k] is >= FLOOR_FACTOR x the floor, and the ratio is in
    [lo, hi]."""
    assert rels[k] >= FLOOR_FACTOR * floor, \
        ('ratio denominator at the roundoff floor', k, rels, floor)
    assert lo <= rels[k + 1] / rels[k] <= hi, (k, rels, floor)


@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_uinf_limit_closed_circuit(omega):
    x = np.array([-6.0, 0.0, 2.0, 3.5, 7.0])
    x0 = 2.0
    T = L + LOOP  # circuit time scale: slab + loop
    ref = uinf_green_fixture(1e9, x, x0, omega, loop_length=LOOP,
                             scatter=UINF_SCATTER)
    rels, floor = _inverse_u_decades(
        lambda u: fu(x, x0, omega, u=u, loop_length=LOOP, form='D', **UINF_OVER),
        ref, lambda u: 20.0 * abs(MED['lam'] + 1j * omega) * T / u)
    # the leading error scales as 1/u: dropping the speed tenfold grows the
    # discrepancy ~10x. Check that ratio (with a 3x margin) on each decade.
    _assert_decade(rels, 0, floor)
    _assert_decade(rels, 1, floor)


def test_uinf_limit_open_inlet():
    omega = 1.0
    x = np.array([-6.0, 0.0, 3.5, 7.0])
    x0 = -2.0
    T = L
    ref = uinf_green_fixture(1e9, x, x0, omega, loop_length=None,
                             scatter=UINF_SCATTER)
    rels, floor = _inverse_u_decades(
        lambda u: fu(x, x0, omega, u=u, loop_length=None, form='D', **UINF_OVER),
        ref, lambda u: 20.0 * abs(MED['lam'] + 1j * omega) * T / u)
    _assert_decade(rels, 0, floor)
    _assert_decade(rels, 1, floor)


# The same limits with the RECORDED sigma_r = 0.004 and its directional
# scatter (the sigma_r = 0 pair above is the scatter-free control). The
# fixture medium's neutron block is then identical to uinf's _a with
# S = [[0, 0], [sigma_r, 0]], so the limit must hold at the recorded
# removal, not with it zeroed (REV-f174e16-01).

@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_uinf_limit_recorded_scatter_closed(omega):
    x = np.array([-6.0, 0.0, 2.0, 3.5, 7.0])
    x0 = 2.0
    T = L + LOOP
    ref = uinf_green_fixture(1e9, x, x0, omega, loop_length=LOOP,
                             scatter=UINF_SCATTER_RECORDED)
    rels, floor = _inverse_u_decades(
        lambda u: fu(x, x0, omega, u=u, loop_length=LOOP, form='D'),
        ref, lambda u: 20.0 * abs(MED['lam'] + 1j * omega) * T / u)
    # the leading error scales as 1/u on each decade (measured 10.00)
    _assert_decade(rels, 0, floor)
    _assert_decade(rels, 1, floor)


@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_uinf_limit_recorded_scatter_open(omega):
    x = np.array([-6.0, 0.0, 3.5, 7.0])
    x0 = -2.0
    T = L
    ref = uinf_green_fixture(1e9, x, x0, omega, loop_length=None,
                             scatter=UINF_SCATTER_RECORDED)
    rels, floor = _inverse_u_decades(
        lambda u: fu(x, x0, omega, u=u, loop_length=None, form='D'),
        ref, lambda u: 20.0 * abs(MED['lam'] + 1j * omega) * T / u)
    _assert_decade(rels, 0, floor)
    _assert_decade(rels, 1, floor)


# The same u -> infinity limit on the shipped msr_2g_flowing medium
# (the card names the shipped media; its directional scatter is 8.3e-3,
# the notebook's Sigma_R role).

@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_uinf_limit_shipped_closed(omega):
    """The shipped medium, closed circuit (r = 1, loop SHIP_LOOP): the 1/u
    law on both decades in [10/3, 30]. The first decade's lower bound was 2.0
    from P2 (de0f6bc) through F1 (64c2d7e), set when rel(1e9) was the
    single-shooting roundoff floor (1.8e-11..6.1e-11, ratios 2.84..9.35 over
    both kernels, review r1). Since e0fc872 rel(1e9) = 1.70e-11 is the 1/u
    term (floor <= 7.2e-15, denominator/floor >= 1718), and the first-decade
    ratio measures 10.00 on both kernels at omega = 0.1, 1 and 10 rad/s
    (owl, 64c2d7e: native SkylakeX 9.9996 .. 10.0027, OPENBLAS_CORETYPE=
    Haswell 10.0000 .. 10.0033), 3.0x above 10/3. Owner decision 2026-10-19,
    post-results: "Tighten to 10/3" (declined "Keep 2.0")."""
    x = np.array([-40.0, 0.0, 10.0, 25.0, 45.0])
    x0 = 10.0
    T = 2 * SHIP['a'] + SHIP_LOOP
    ref = uinf_green(1e9, x, x0, omega, loop_length=SHIP_LOOP,
                     a=SHIP['a'], med_factory=shipped_uinf_medium,
                     precursors=shipped_precursors())
    rels, floor = _inverse_u_decades(
        lambda u: fu_ship(x, x0, omega, u=u, loop_length=SHIP_LOOP),
        ref, lambda u: 20.0 * abs(SHIP['lam'] + 1j * omega) * T / u)
    # first decade: lower bound 10/3 since the owner's 2026-10-19 decision
    # (2.0 before; docstring); the floor guard refuses a floor-level
    # denominator.
    _assert_decade(rels, 0, floor)
    _assert_decade(rels, 1, floor)


@pytest.mark.parametrize('omega', [0.1, 1.0, 10.0])
def test_uinf_limit_shipped_open(omega):
    """The shipped medium, open inlet: the 1/u law on both decades in
    [10/3, 30]. P2 (de0f6bc) and F1 through 64c2d7e kept the first decade's
    lower bound at 2.0 here too (measured 9.0..17.6 in P2). Since e0fc872
    rel(1e9) = 1.87e-10 (denominator/floor >= 50556) and the first-decade
    ratio measures 10.00 on both kernels at omega = 0.1, 1 and 10 rad/s
    (owl, 64c2d7e: native SkylakeX 9.9999 .. 10.0002, OPENBLAS_CORETYPE=
    Haswell 9.9995 .. 10.0004), 3.0x above 10/3. Owner decision 2026-10-19,
    post-results: "Tighten to 10/3" (declined "Keep 2.0")."""
    x = np.array([-40.0, -20.0, -10.0, 10.0, 45.0])
    x0 = -30.0
    T = 2 * SHIP['a']
    ref = uinf_green(1e9, x, x0, omega, loop_length=None, a=SHIP['a'],
                     med_factory=shipped_uinf_medium,
                     precursors=shipped_precursors())
    rels, floor = _inverse_u_decades(
        lambda u: fu_ship(x, x0, omega, u=u, loop_length=None),
        ref, lambda u: 20.0 * abs(SHIP['lam'] + 1j * omega) * T / u)
    # first decade: lower bound 10/3 since 2026-10-19 (2.0 before; docstring)
    _assert_decade(rels, 0, floor)
    _assert_decade(rels, 1, floor)


@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast'])
@pytest.mark.parametrize('loop_factor', [None, 4.0])
def test_uinf_limit_at_extreme_speeds(name, loop_factor):
    """F1: u = 1e15 .. 1e300 cm/s returns the msrnoise.uinf limit (closed
    circuit r = 1 with loop = 4a, and the open inlet), omega = 0.1 and 10
    rad/s. There the 1/u term is <= 2e-16, so rel is the roundoff of the two
    computations: measured <= 1.1e-14 (owl, native); tolerance 1e-12. The
    circuit loss per pass, lam (loop + 2a)/u, is <= 1e-13 here: it must come
    from expm1 and the augmented exponential, never from 1 - h or E - 1
    (lost to cancellation), and the growth-rate pencil must stay unpolluted
    by the fuel speed (an unscaled pencil refused u >= 1e18)."""
    med = MEDIA[name]
    a = med['a']
    loop = None if loop_factor is None else loop_factor * a
    x = np.linspace(-a, a, 9)[1:-1] + 0.01 * a
    x0 = 0.2 * a
    for omega in (0.1, 10.0):
        ref = uinf_green(1.0, x, x0, omega, loop_length=loop, a=a,
                         med_factory=medium_uinf(med),
                         precursors=precursors_uinf(med))
        for u in (1e15, 1e18, 1e30, 1e100, 1e300):
            got = lit(med, x, x0, omega, u=u, loop_length=loop, r=1.0)
            assert rel_max(got, ref) <= 1e-12, (name, loop, omega, u)


@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast'])
def test_uinf_limit_with_return_fraction_below_one_is_the_open_inlet(name):
    """F1: with r < 1 the u -> infinity limit is the OPEN inlet (each pass
    loses the fraction 1 - r while the production per pass vanishes), not
    uinf's closed circuit (review r1, section 2). r = 0.6, loop = 4a: rel
    against uinf's open inlet <= 1e-12 at u = 1e15 and 1e300 (measured <=
    5.1e-15), while the r = 1 circuit stays 1.3e-5 .. 7.2e-3 away from it
    (> 1e-6 required)."""
    med = MEDIA[name]
    a = med['a']
    x = np.linspace(-a, a, 9)[1:-1]
    x0 = 0.2 * a
    for omega in (0.1, 10.0):
        open_ref = uinf_green(1.0, x, x0, omega, loop_length=None, a=a,
                              med_factory=medium_uinf(med),
                              precursors=precursors_uinf(med))
        for u in (1e15, 1e300):
            got = lit(med, x, x0, omega, u=u, loop_length=4 * a, r=0.6)
            assert rel_max(got, open_ref) <= 1e-12, (name, omega, u)
            closed = lit(med, x, x0, omega, u=u, loop_length=4 * a, r=1.0)
            assert rel_max(closed, open_ref) > 1e-6, (name, omega, u)


# ---------------------------------------------------------------------------
# forms, shapes, faces
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('form', ['D', 'grad2'])
@pytest.mark.parametrize('loop_length', [LOOP, None])
def test_form_grad2_scales_columns_by_D(form, loop_length):
    x = np.array([-4.0, 1.0, 6.0])
    gd = fu(x, 2.0, 3.0, u=1e5, loop_length=loop_length, form='D')
    g2 = fu(x, 2.0, 3.0, u=1e5, loop_length=loop_length, form=form)
    if form == 'grad2':
        # grad2 multiplies each SOURCE column j by D_j (per flowing.green_function)
        assert np.array_equal(g2, gd * np.array([MED['D1'], MED['D2']])[None, None, :])
    else:
        assert np.array_equal(g2, gd)


def test_shapes_broadcast_and_faces():
    g_scalar = fu(0.0, 2.0, 1.0, u=1e5, loop_length=LOOP, form='D')
    assert g_scalar.shape == (2, 2)
    x = np.array([-6.0, 0.0, 2.0, 3.5, 7.0])
    g_vec = fu(x, 2.0, 1.0, u=1e5, loop_length=LOOP, form='D')
    assert g_vec.shape == (5, 2, 2)
    # broadcast x (4, 1, 1), x0 (1, 7, 1), omega (1, 1, 2) -> (4, 7, 2, 2)
    xb = x[:4].reshape(4, 1, 1)
    x0b = np.array([[-6.0, -2.0, 0.0, 1.0, 2.0, 4.0, 6.0]]).reshape(1, 7, 1)
    wb = np.array([0.5, 5.0]).reshape(1, 1, 2)
    g_b = fu(xb, x0b, wb, u=1e5, loop_length=LOOP, form='D')
    # the implementation stacks over the broadcast (x, x0, omega) grid, then
    # the (flux, source) axes: orig + (2, 2)
    assert g_b.shape == (4, 7, 2, 2, 2)
    assert np.isfinite(g_b).all()
    # each broadcast entry equals the scalar call at that (x, x0, omega)
    for i, xi in enumerate(x[:4]):
        for k, wk in enumerate((0.5, 5.0)):
            ref = fu(float(xi), -2.0, float(wk), u=1e5, loop_length=LOOP,
                     form='D')
            assert np.array_equal(g_b[i, 1, k], ref)
    # zero flux at the faces: the phi rows vanish at x = +-a
    for xf in (-A, A):
        gf = fu(xf, 2.0, 1.0, u=1e5, loop_length=LOOP, form='D')
        assert np.abs(gf).max() <= 1e-12 * np.abs(g_vec).max()


@pytest.mark.parametrize('loop_length,r', [(LOOP, 1.0), (LOOP, 0.6), (None, 1.0)])
def test_source_on_a_face_gives_zero(loop_length, r):
    """F1: a source on a zero-flux face (x0 = -a or a) drives nothing: G = 0
    at every x, the limit of the interior source as x0 -> +-a (1e-6 cm from
    a face the response is at most 2.4e-7 of the x0 = 0 one, measured; <=
    1e-5 required; at the face <= 1e-13 required, measured exactly 0)."""
    x = np.array([-A, -5.0, 0.0, 5.0, A])
    scale = np.abs(fu(x, 0.0, 1.0, u=1e5, loop_length=loop_length, r=r)).max()
    for x0 in (-A, A):
        g = fu(x, x0, 1.0, u=1e5, loop_length=loop_length, r=r)
        assert g.shape == (5, 2, 2) and np.all(np.isfinite(g))
        assert np.abs(g).max() <= 1e-13 * scale, x0
    for x0 in (-A + 1e-6, A - 1e-6):
        g = fu(x, x0, 1.0, u=1e5, loop_length=loop_length, r=r)
        assert 0.0 < np.abs(g).max() <= 1e-5 * scale, x0


# ---------------------------------------------------------------------------
# the D-form source jump
# ---------------------------------------------------------------------------

def _back_d4(f, h):
    """One-sided 4th-order derivative at x0 from f(x0 - h) .. f(x0 - 5h)
    (in that order):
    (6.4167 f_1 - 17.8333 f_2 + 19.5 f_3 - 10.1667 f_4 + 2.0833 f_5)/h
    = (77 f_1 - 214 f_2 + 234 f_3 - 122 f_4 + 25 f_5)/(12 h) with the
    stencil shifted off x0 (Vandermonde match of sum_k w_k k^p, p = 0..4).
    f may be (5,) or (5, m); returns the m-vector of per-column
    derivatives at x0."""
    return np.dot(np.array([77.0, -214.0, 234.0, -122.0, 25.0]) / (12 * h), f)


def _fwd_d4(f, h):
    """One-sided 4th-order derivative at x0 from f(x0 + h) .. f(x0 + 5h)
    (in that order). f may be (5,) or (5, m)."""
    return np.dot(np.array([-77.0, 214.0, -234.0, 122.0, -25.0]) / (12 * h), f)


def test_current_jump_d_form():
    """J_g = D_g phi_g' jumps by +delta_gj at the D-form source x0
    (integrate L G = I delta across x0); the other group's current does
    not jump. One-sided 4th-order differences, h = 0.04 cm (error ~ h^4
    kappa^5 / 30 ~ 1e-7; tolerance 1e-6, set with that estimate in P2)."""
    omega, x0, h = 5.0, 2.0, 0.04
    x_left = x0 + np.array([1, 2, 3, 4, 5]) * (-h)
    x_right = x0 + np.array([1, 2, 3, 4, 5]) * h
    for loop in (LOOP, None):
        gl = fu(x_left, x0, omega, u=1e5, loop_length=loop, form='D')
        gr = fu(x_right, x0, omega, u=1e5, loop_length=loop, form='D')
        for j in (0, 1):
            dphi_l = _back_d4(gl[:, :, j], h)
            dphi_r = _fwd_d4(gr[:, :, j], h)
            jump = np.array([MED['D1'] * (dphi_r[0] - dphi_l[0]),
                             MED['D2'] * (dphi_r[1] - dphi_l[1])])
            expect = np.array([1.0, 0.0]) if j == 0 else np.array([0.0, 1.0])
            assert np.abs(jump - expect).max() <= 1e-6, (loop, j, jump)


# ---------------------------------------------------------------------------
# the circuit balances (F1, REV-f174e16-02), from the returned flux alone
#
# The model (P1, docs/MSR_FAST_TWO_GROUP_THEORY.md, re-derived here), source
# column j, s = i omega, F = nu_sigma_f1 phi_1 + nu_sigma_f2 phi_2:
#   J_1' = (s/v1 + sa1 + sr) phi_1 - chi_p1 (1 - beta) F - lam chi_d1 C
#          + delta_1j delta(x - x0),
#   J_2' = (s/v2 + sa2) phi_2 - sr phi_1 - chi_p2 (1 - beta) F - lam chi_d2 C
#          + delta_2j delta(x - x0),
#   u C' = beta F - (lam + s) C,  C(-a) = h C(a),
#   h = r exp(-(lam + s) loop/u) (0: open inlet), phi_g(+-a) = 0.
# C is rebuilt from the flux, z = x + a in [0, 2a], kappa = (lam + s)/u:
#   C(a) = (beta/u) int_0^2a exp(-kappa (2a - z')) F dz' / (1 - h exp(-2 a kappa)),
#   int psi C dz = C(-a) W(0) + (beta/u) int F(z') W(z') dz',
#   W(z') = int_z'^2a psi(z) exp(-kappa (z - z')) dz (closed form for the sines),
# and 1 - h exp(-2 a kappa) = (1 - r) - r expm1(-(lam + s)(loop + 2a)/u).
# Integrals: Gauss-Legendre, 4 panels of 24 nodes on each side of x0 (the
# flux kinks at x0).
# ---------------------------------------------------------------------------

def _gauss_pieces(a, x0, panels=4, n=24):
    t, w = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for lo, hi in ((-a, x0), (x0, a)):
        edges = np.linspace(lo, hi, panels + 1)
        for e0, e1 in zip(edges[:-1], edges[1:]):
            xs.append(e0 + (e1 - e0) * (t + 1) / 2)
            ws.append((e1 - e0) / 2 * w)
    return np.concatenate(xs), np.concatenate(ws)


def _circuit_gap(med, s, u, loop_length, r):
    """(h, 1 - h exp(-2 a (lam + s)/u)) of the loop law."""
    if loop_length is None:
        return 0.0, 1.0
    lam = med['lam']
    h = r * np.exp(-(lam + s) * loop_length / u)
    gap = (1 - r) - r * np.expm1(-(lam + s) * (loop_length + 2 * med['a']) / u)
    return h, gap


def _onesided_weights(n):
    """c_k, k = 0..n: f'(0) = sum_k c_k f(k h)/h + O(h^n)."""
    k = np.arange(n + 1, dtype=float)
    rhs = np.zeros(n + 1)
    rhs[1] = 1.0
    return np.linalg.solve(np.vander(k, n + 1, increasing=True).T, rhs)


def _steady_circuit_residuals(med, x0, *, u, loop_length, r, h=0.1):
    """omega = 0: per source column j, (residual, outflow), both divided by
    the largest balance term, of the circuit balance
        [J_1 + J_2]_-a^a - int (sa1 phi_1 + sa2 phi_2) + int F - 1
            = u (C(a) - C(-a)) = u C(a) (1 - h),
    the neutrons the core loses beyond its absorption and leakage are the
    precursors carried out through the outlet net of those returned through
    the inlet (summed group balances with the core precursor balance
    u (C(a) - C(-a)) = beta int F - lam int C; chi_p and chi_d sum to 1).
    Face currents: 8th-order one-sided differences of the returned flux
    (phi(+-a) = 0 included), step h."""
    a = med['a']
    x, w = _gauss_pieces(a, x0)
    G = lit(med, x, x0, 0.0, u=u, loop_length=loop_length, r=r)
    c = _onesided_weights(8)
    k = np.arange(9)
    gl = lit(med, -a + k * h, x0, 0.0, u=u, loop_length=loop_length, r=r)
    gr = lit(med, a - k * h, x0, 0.0, u=u, loop_length=loop_length, r=r)
    D = np.array([med['D1'], med['D2']])
    J_left = D[:, None] * np.einsum('k,kgj->gj', c, gl) / h
    J_right = -D[:, None] * np.einsum('k,kgj->gj', c, gr) / h
    hl, gap = _circuit_gap(med, 0.0, u, loop_length, r)
    kappa = med['lam'] / u
    out = []
    for j in (0, 1):
        F = med['nu_sigma_f1'] * G[:, 0, j] + med['nu_sigma_f2'] * G[:, 1, j]
        int_F = np.sum(w * F)
        absorbed = np.sum(w * (med['sigma_a1'] * G[:, 0, j]
                               + med['sigma_a2'] * G[:, 1, j]))
        C_out = med['beta'] / u * np.sum(w * np.exp(-kappa * (a - x)) * F) / gap
        outflow = u * C_out * (1 - hl)
        leak = (J_right[0, j] - J_left[0, j]) + (J_right[1, j] - J_left[1, j])
        scale = max(abs(leak), abs(absorbed), abs(int_F), 1.0)
        out.append((abs(leak - absorbed + int_F - 1.0 - outflow) / scale,
                    abs(outflow) / scale))
    return out


@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast'])
@pytest.mark.parametrize('u,loop_factor,r', [
    (1.0, None, 1.0), (1.0, 4.0, 0.6), (50.0, 4.0, 1.0), (1e3, 4.0, 1.0),
    (1e5, 4.0, 0.6), (1e5, 4.0, 1.0), (1e5, None, 1.0)])
def test_steady_circuit_balance(name, u, loop_factor, r):
    """The steady (omega = 0) circuit balance of _steady_circuit_residuals,
    replacing the P2 test of that name (a neutron balance with the delayed
    term eliminated, which no precursor or loop quantity entered; it passed
    10 of 13 precursor and loop mutants, review r1). Here the net precursor
    outflow u C(a) (1 - h), 2.9e-4 .. 6.4e-3 of the balance terms (>= 1e-4
    required, so the check has power), is rebuilt from the flux with the
    loop law, so r, the loop length, lam, beta and the inlet enter.
    Residual measured <= 3.2e-13 at h = 0.1 cm (owl, native); tolerance
    1e-10."""
    med = MEDIA[name]
    loop = None if loop_factor is None else loop_factor * med['a']
    for x0 in (-0.45 * med['a'], 0.3 * med['a']):
        for res, share in _steady_circuit_residuals(med, x0, u=u,
                                                    loop_length=loop, r=r):
            assert res <= 1e-10, (name, u, loop, r, x0, res, share)
            assert share >= 1e-4, (name, u, loop, r, x0, share)


def _weighted_residuals(med, x0, omega, *, u, loop_length, r, ks=(1, 2, 3)):
    """Per (source j, mode k, group g): the residual of the group-g equation
    weighted by psi_k = sin(k pi z/2a) (psi_k(+-a) = 0), integrated by parts
    twice (phi_g(+-a) = 0), no derivative of the flux needed:
        -D_g K^2 int psi phi_g = int psi (removal and in-scatter of g)
            - chi_pg (1 - beta) int psi F - lam chi_dg int psi C + psi(x0) delta_gj,
    K = k pi/2a, divided by the largest of those terms; and the delayed
    term's share of that largest term."""
    a = med['a']
    Lz = 2 * a
    s = 1j * omega
    x, w = _gauss_pieces(a, x0)
    z = x + a
    G = lit(med, x, x0, omega, u=u, loop_length=loop_length, r=r)
    lam, beta = med['lam'], med['beta']
    kappa = (lam + s) / u
    hl, gap = _circuit_gap(med, s, u, loop_length, r)
    out = []
    for j in (0, 1):
        p1, p2 = G[:, 0, j], G[:, 1, j]
        F = med['nu_sigma_f1'] * p1 + med['nu_sigma_f2'] * p2
        C_out = beta / u * np.sum(w * np.exp(-kappa * (Lz - z)) * F) / gap
        C_in = hl * C_out
        for k in ks:
            K = k * np.pi / Lz
            psi = np.sin(K * z)
            sgn = (-1) ** k
            W = (kappa * psi + K * np.cos(K * z)
                 - sgn * K * np.exp(-kappa * (Lz - z))) / (kappa ** 2 + K ** 2)
            W0 = (K - sgn * K * np.exp(-kappa * Lz)) / (kappa ** 2 + K ** 2)
            int_psi_C = C_in * W0 + beta / u * np.sum(w * F * W)
            int_psi_F = np.sum(w * psi * F)
            src = np.sin(K * (x0 + a))
            terms = {
                0: (-med['D1'] * K ** 2 * np.sum(w * psi * p1),
                    (s / med['v1'] + med['sigma_a1'] + med['sigma_r'])
                    * np.sum(w * psi * p1),
                    -med['chi_p1'] * (1 - beta) * int_psi_F,
                    -lam * med['chi_d1'] * int_psi_C,
                    src * (j == 0)),
                1: (-med['D2'] * K ** 2 * np.sum(w * psi * p2),
                    (s / med['v2'] + med['sigma_a2']) * np.sum(w * psi * p2)
                    - med['sigma_r'] * np.sum(w * psi * p1),
                    -med['chi_p2'] * (1 - beta) * int_psi_F,
                    -lam * med['chi_d2'] * int_psi_C,
                    src * (j == 1)),
            }
            for g in (0, 1):
                lhs, *rhs = terms[g]
                scale = max(abs(t) for t in terms[g])
                out.append((j, k, g, abs(lhs - sum(rhs)) / scale,
                            abs(rhs[2]) / scale))
    return out


@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast', 'stiff'])
@pytest.mark.parametrize('u,loop_factor,r', [
    (1.0, None, 1.0), (1.0, 4.0, 0.6), (1e3, 4.0, 1.0), (1e5, 4.0, 0.6),
    (1e5, None, 1.0)])
def test_weighted_group_balances(name, u, loop_factor, r):
    """Each group equation, weighted by the first three slab modes, closes
    with the precursor density rebuilt from the flux and the loop law
    (_weighted_residuals), at omega = 0 and 2 rad/s: the prompt and delayed
    spectra, the scatter, 1/v, the jump and the circuit enter group by
    group. Measured <= 2.3e-13 (1.1e-12 on the stiff medium, whose thermal
    flux decays over 0.2 cm; owl, native); tolerance 1e-10."""
    med = MEDIA[name]
    loop = None if loop_factor is None else loop_factor * med['a']
    for omega in (0.0, 2.0):
        for (j, k, g, res, share) in _weighted_residuals(
                med, 0.3 * med['a'], omega, u=u, loop_length=loop, r=r):
            assert res <= 1e-10, (name, u, loop, r, omega, j, k, g, res, share)


# ---------------------------------------------------------------------------
# the recorded finite-u values (the fixture's 120-digit transcription)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('form', ['D', 'grad2'])
def test_recorded_finite_u_values(form):
    """The fixture records (a = 8 cm, u = 1e5 cm/s, closed and open):
    tolerance 1e-9, set with the measurement in de0f6bc (7.5e-15 there;
    9.5e-15 in review r1). The generator is independent in precision, not
    in the model (module docstring)."""
    for rec in DOC['records']:
        loop = None if rec['loop'] is None else rec['loop']
        x = np.array(rec['x'])
        got = fu(x, rec['x0'], rec['omega'], u=rec['u'], loop_length=loop,
                 r=rec['r'], form=form)
        ref = np.empty((len(x), 2, 2), dtype=complex)
        for i, xv in enumerate(rec['x']):
            for ii in range(2):
                for jj in range(2):
                    re_, im_ = rec['G'][i][ii][jj]
                    ref[i, ii, jj] = complex(float(re_), float(im_))
        if form == 'grad2':
            # G_grad2[i, j] = G_D[i, j] D_j: columns scaled by D_j
            ref = ref * np.array([MED['D1'], MED['D2']])[None, None, :]
        assert rel_max(got, ref) <= 1e-9, rec['name']


# ---------------------------------------------------------------------------
# aliases and input validation
# ---------------------------------------------------------------------------

def test_aliases():
    assert literature.msr_two_group_finite_u_green_matrix is literature.msr_two_group_finite_u
    assert literature.msr_fast_two_group_green_matrix is literature.msr_two_group_finite_u


@pytest.mark.parametrize('mutate,match', [
    (lambda p: dict(p, form='x'), 'form'),
    (lambda p: dict(p, u=-1.0), 'u must be'),
    (lambda p: dict(p, u=float('nan')), 'u must be'),
    (lambda p: dict(p, u=float('inf')), 'u must be'),
    (lambda p: dict(p, u=True), 'u must be'),
    (lambda p: dict(p, r=1.5), 'r must be'),
    (lambda p: dict(p, r=-0.1), 'r must be'),
    (lambda p: dict(p, r=True), 'r must be'),
    (lambda p: dict(p, loop_length=-1.0), 'loop_length'),
    (lambda p: dict(p, loop_length=True), 'loop_length'),
    (lambda p: dict(p, a=-8.0), 'a must be'),
    (lambda p: dict(p, D1=0.0), 'D1 must be'),
    (lambda p: dict(p, lam=0.0), 'lam must be'),
    (lambda p: dict(p, v1=0.0), 'v1 must be'),
    (lambda p: dict(p, beta=1.0), 'beta must be'),
    (lambda p: dict(p, x=A + 0.1), 'x must lie in'),
    (lambda p: dict(p, x0=-A - 0.1), 'x0 must lie in'),
    (lambda p: dict(p, omega=float('nan')), 'omega must be finite'),
])
def test_input_validation(mutate, match):
    base = dict(x=0.0, x0=2.0, omega=1.0, u=1e5, loop_length=LOOP,
                r=R, form='D', **KS)
    p = mutate(base)
    with pytest.raises(ValueError, match=match):
        literature.msr_two_group_finite_u(**p)


@pytest.mark.parametrize('u', [0.0, 1e5])
@pytest.mark.parametrize('over,match', [
    (dict(chi_d1=0.5, chi_d2=0.4), r'chi_d = \(0\.5, 0\.4\) is not a spectrum'),
    (dict(chi_p1=0.9, chi_p2=0.1 + 1e-11), 'chi_p = .* is not a spectrum'),
    (dict(chi_d1=1.0, chi_d2=1e-11), 'chi_d = .* is not a spectrum'),
    (dict(chi_p1=1.1, chi_p2=-0.1), 'chi_p2 must be'),
    (dict(chi_d1=1.1, chi_d2=-0.1), 'chi_d2 must be'),
    (dict(chi_p1=0.0, chi_p2=0.0), 'chi_p = .* is not a spectrum'),
])
def test_spectra_must_sum_to_one(u, over, match):
    """F1 (REV-abbaeb1-06): chi_p and chi_d are each a spectrum, finite,
    >= 0 and summing to 1 within 1e-12 (flowing's rule), at u = 0 (the
    static delegation) as at u > 0. The refused sums are 1e-11 off (10x the
    tolerance); a sum 2e-13 off is accepted (below)."""
    p = dict(KS, **over)
    with pytest.raises(ValueError, match=match):
        literature.msr_two_group_finite_u(x=0.0, x0=2.0, omega=1.0, u=u,
                                          loop_length=LOOP, r=R, form='D', **p)


@pytest.mark.parametrize('u', [0.0, 1e5])
def test_spectra_within_the_sum_tolerance_are_accepted(u):
    for over in (dict(chi_p1=0.9, chi_p2=0.1 + 2e-13),
                 dict(chi_d1=1.0 - 2e-13, chi_d2=0.0)):
        g = fu(np.array([0.0, 3.0]), 2.0, 1.0, u=u, loop_length=LOOP, **over)
        assert np.all(np.isfinite(g))


# ---------------------------------------------------------------------------
# F1: the independent finite-u route, flowing.green_function
# (REV-f174e16-02, REV-abbaeb1-05)
# ---------------------------------------------------------------------------

def flowing_tolerance(u, loop_length, r):
    """The open inlet and r < 1: 1e-10 (measured <= 5.9e-13 over every
    flowing-route case, owl, native). The closed circuit r = 1 carries
    flowing's own error, which grows with u (its loop and core transfers
    lose the small loss per circuit to cancellation; backlogged in review
    r1): measured 3.6e-13 (u = 1), 5.6e-12 (1e3), 7.8e-10 (1e5) and 1.3e-7
    (1e7 cm/s); in the four worst closed cases (stiff a = 30, shipped a =
    100 and 150 cm, u = 1e7) the closed form is within 9.2e-14 of the test
    author's own 60-170-digit mpmath solve and flowing is the one off
    (scratch, not of record). Tolerances 1e-10, 3e-10, 3e-8, 3e-6 (margins
    275, 54, 39, 23)."""
    if loop_length is None or r < 1.0:
        return 1e-10
    return {1.0: 1e-10, 1e3: 3e-10, 1e5: 3e-8, 1e7: 3e-6}[u]


FLOW_CASES = [('fixture', 8.0), ('fixture', 50.0), ('fixture', 100.0),
              ('shipped', 50.0), ('shipped', 100.0), ('shipped', 150.0),
              ('shipped', 500.0), ('fast', 40.0), ('fast', 100.0),
              ('fast', 150.0), ('stiff', 30.0)]


@pytest.mark.parametrize('name,a', FLOW_CASES)
def test_finite_u_agrees_with_flowing_green_function(name, a):
    """The closed form against flowing.green_function on the same slab:
    sources at x0 = -0.45a and 0.3a, nine off-node points, u = 1, 1e3, 1e5
    and 1e7 cm/s, the open inlet and a loop of 4a with r = 1 and r = 0.6,
    omega = 0, 1 and 30 rad/s, D form (tolerances: flowing_tolerance).
    Large slabs: until F1 the single-shooting form returned the fixture
    medium at a = 100 cm wrong by 15 to 40 and the shipped one at a = 150
    cm by 1.0 to 9.3, without an error (review r1)."""
    med = dict(MEDIA[name], a=a)
    x = np.linspace(-a, a, 11)[1:-1] + 0.37 * a / 8.0
    for x0 in (-0.45 * a, 0.3 * a):
        for u in (1.0, 1e3, 1e5, 1e7):
            for loop, r in ((None, 1.0), (4 * a, 1.0), (4 * a, 0.6)):
                for omega in (0.0, 1.0, 30.0):
                    got = lit(med, x, x0, omega, u=u, loop_length=loop, r=r)
                    ref = flowing_green(med, x, x0, omega, u=u,
                                        loop_length=loop, r=r)
                    tol = flowing_tolerance(u, loop, r)
                    assert rel_max(got, ref) <= tol, \
                        (name, a, x0, u, loop, r, omega, rel_max(got, ref))


@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast'])
def test_finite_u_grad2_agrees_with_flowing_green_function(name):
    """form='grad2' (each source column times D_j) against flowing's own
    grad2 form, r = 0.6 and the open inlet, u = 1e3 cm/s, omega = 1 rad/s;
    tolerance 1e-10 (as the D form; measured 1.2e-14)."""
    med = MEDIA[name]
    a = med['a']
    x = np.linspace(-a, a, 9)[1:-1] + 0.01 * a
    for loop, r in ((4 * a, 0.6), (None, 1.0)):
        got = lit(med, x, 0.25 * a, 1.0, u=1e3, loop_length=loop, r=r, form='grad2')
        ref = flowing_green(med, x, 0.25 * a, 1.0, u=1e3, loop_length=loop, r=r,
                            form='grad2')
        assert rel_max(got, ref) <= 1e-10, (name, loop)


def test_precursor_fed_thermal_group():
    """sigma_r = 0 and chi_p2 = 0 with chi_d2 = 0.3: the thermal group is fed
    by the precursors only, so G_21 is small (3.7e-7 .. 9.3e-5 of G_11 here;
    > 1e-8 required) but not zero. Against flowing.green_function:
    tolerance 1e-8 (measured <= 2.5e-10), because flowing's own error on
    this weak component is 1.4e-10 .. 1.5e-10 at u = 1e3 cm/s (the closed
    form 1.1e-15 against the test author's 50-digit mpmath solve,
    scratch)."""
    med = dict(SHIP, sigma_r=0.0, chi_d1=0.7, chi_d2=0.3)
    x = np.linspace(-45.0, 45.0, 7)
    for u in (1.0, 1e3):
        for loop, r in ((None, 1.0), (200.0, 0.9)):
            for omega in (0.0, 1.0):
                got = lit(med, x, 10.0, omega, u=u, loop_length=loop, r=r)
                ref = flowing_green(med, x, 10.0, omega, u=u, loop_length=loop, r=r)
                assert np.abs(got[:, 1, 0]).max() > 1e-8 * np.abs(got[:, 0, 0]).max()
                assert rel_max(got, ref) <= 1e-8, (u, loop, r, omega)


def test_structural_zero_cross_group_components_are_exact_zeros():
    """A cross-group component that vanishes identically is returned as an
    exact 0, and the matrix is returned (not refused: the roundoff of the
    other group would give that component an estimate of 2.6). G_21 with
    sigma_r = 0 and every neutron born fast (shipped medium: chi_p2 = chi_d2
    = 0); G_12 with nu_sigma_f2 = 0 and chi_d1 = 0 (group 1 fed neither by
    group 2 nor by the precursors). The other components against
    flowing.green_function within flowing_tolerance (measured <= 1.5e-11)."""
    x = np.linspace(-45.0, 45.0, 7)
    cases = [(dict(SHIP, sigma_r=0.0), (1, 0)),
             (dict(SHIP, nu_sigma_f2=0.0, chi_d1=0.0, chi_d2=1.0), (0, 1))]
    for med, (i, j) in cases:
        for u, loop, r in ((1.0, None, 1.0), (1e3, 200.0, 0.9), (1e5, 200.0, 1.0)):
            for omega in (0.0, 1.0):
                got = lit(med, x, 10.0, omega, u=u, loop_length=loop, r=r)
                assert np.all(got[:, i, j] == 0), (i, j, u, loop, omega)
                ref = flowing_green(med, x, 10.0, omega, u=u, loop_length=loop, r=r)
                tol = flowing_tolerance(u, loop, r)
                for comp in ((0, 0), (1, 1), (j, i)):
                    g, f = got[:, comp[0], comp[1]], ref[:, comp[0], comp[1]]
                    assert np.abs(g - f).max() <= tol * np.abs(f).max(), (comp, u, loop)


# ---------------------------------------------------------------------------
# F1: u -> 0 through the two-group solver route (REV-de0f6bc-02)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast'])
def test_u_to_zero_through_the_flowing_solver(name):
    """The u -> 0 limit through msrnoise's two-group solver. flowing refuses
    u = 0 (no msrnoise two-group solver is static), so the solver route is
    flowing.green_function at u = 0.1, 0.01 and 1e-3 cm/s, open inlet, x0 =
    -0.35a and 0.2a, omega = 0 and 1 rad/s:
      (i) the closed form agrees with the solver at each speed, open inlet
          and a loop of 4a with r = 0.9: measured <= 1.9e-12, tolerance
          1e-10;
      (ii) the solver's own responses approach the static closed form
          iet_green_matrix as O(u): rel <= 20 beta u/(|lam + i omega| a),
          the inlet boundary layer u/|lam + i omega| against the slab, times
          beta (measured ratio to beta u/(|lam + i omega| a) 0.068 .. 5.6;
          the factor 20 was set with it), and a tenfold speed drop shrinks
          it by 10/3 .. 30 (measured 6.97 .. 12.1).
    omega = 30 rad/s is left out of (ii): there the solver's distance to the
    static form reaches its own precision floor, 5e-11, by u = 1e-3 cm/s."""
    med = MEDIA[name]
    a = med['a']
    x = np.linspace(-a, a, 13)[1:-1] + 0.123 * a / 8.0
    for x0 in (-0.35 * a, 0.2 * a):
        for omega in (0.0, 1.0):
            static = literature.iet_green_matrix(x, x0, omega, form='D', **med)
            rels = []
            for u in (0.1, 0.01, 1e-3):
                solver = flowing_green(med, x, x0, omega, u=u, loop_length=None, r=1.0)
                got = lit(med, x, x0, omega, u=u, loop_length=None, r=1.0)
                assert rel_max(got, solver) <= 1e-10, (x0, omega, u)
                got_c = lit(med, x, x0, omega, u=u, loop_length=4 * a, r=0.9)
                solver_c = flowing_green(med, x, x0, omega, u=u, loop_length=4 * a, r=0.9)
                assert rel_max(got_c, solver_c) <= 1e-10, (x0, omega, u)
                rels.append(rel_max(solver, static))
                bound = 20.0 * med['beta'] * u / (abs(med['lam'] + 1j * omega) * a)
                assert rels[-1] <= bound, (x0, omega, u, rels[-1], bound)
            assert (10.0 / 3.0) <= rels[0] / rels[1] <= 30.0, rels
            assert (10.0 / 3.0) <= rels[1] / rels[2] <= 30.0, rels


# ---------------------------------------------------------------------------
# F1: slow fuel, the documented precision limit, and tiny speeds
# ---------------------------------------------------------------------------

SLOW_LIMIT = 2e-7      # the F1 limit of 64c2d7e; since 2026-10-20 the value at a <= SLOW_A0
SLOW_A0 = 50.0         # cm: the longest half-width of the original slow-fuel cases
STIFF_SLOW_LIMIT = 5e-6
SLOW_SPEEDS = (1e-6, 1e-9, 1e-15, 1e-30, 1e-35)


def slow_limit(a: float) -> float:
    """The length-dependent slow-fuel limit at half-width a (cm), owner
    2026-10-20 ("Document as length-dependent", REV-da86523-01): SLOW_LIMIT =
    2e-7 up to a = SLOW_A0 = 50 cm, then in proportion to the slab length,
    SLOW_LIMIT a/SLOW_A0 (1.2e-6 at a = 300 cm, 4e-6 at 1000 cm, 8e-6 at the
    stated reach a = 2000 cm). With 10 cm segments this is 2e-8 per segment
    of the slab beyond 100 cm (measured growth up to 4.4e-9 per segment). It
    holds for media whose segments are FU_MS_SEG = 10 cm (growth rate <= 0.6
    /cm; the four media here have 0.11-0.34 /cm), not for a stiff medium
    (test_slow_fuel_stiff_medium_floor_does_not_follow_the_length)."""
    return SLOW_LIMIT * max(1.0, a / SLOW_A0)


# the review r2 verifier's own medium (REV-da86523-01: 4.4e-7 at a = 2000 cm on
# its 21-point grid), re-entered from its stated values: split prompt and
# delayed spectra, strong fast fission, growth rate 0.128 /cm
R2 = dict(a=30.0, D1=1.7, D2=0.6, v1=2.0e8, v2=1.0e6,
          sigma_a1=6.0e-3, sigma_a2=1.2e-2, nu_sigma_f1=9.0e-3,
          nu_sigma_f2=1.5e-2, sigma_r=3.0e-3, beta=3.2e-3, lam=0.06,
          chi_p1=0.7, chi_p2=0.3, chi_d1=0.6, chi_d2=0.4)
SLOW_MEDIA = dict(MEDIA, r2=R2)
SLOW_CASES = [(n, None) for n in ('fixture', 'shipped', 'fast', 'r2')] + [
    (n, a) for n in ('fixture', 'shipped', 'fast', 'r2')
    for a in (300.0, 1000.0, 2000.0)]


def _slow_fuel_sweep(med, limit, monkeypatch, *, u_1e3_check):
    """rel_max against iet_green_matrix <= limit and the refine-2 estimate <=
    1e-10 at every speed of SLOW_SPEEDS, x0 = 0.2a, -0.6a, 0.55a and omega =
    0, 1, 30 rad/s (open inlet; 11 interior points of a 13-point grid, shifted
    by 0.123 a/8). With u_1e3_check also the u = 1e-3 cm/s distance within
    20 beta u/(|lam + i omega| a)."""
    seen = []
    estimate = literature._fu_estimate

    def recording(*args, **kw):
        seen.append(estimate(*args, **kw))
        return seen[-1]

    monkeypatch.setattr(literature, '_fu_estimate', recording)
    a = med['a']
    x = np.linspace(-a, a, 13)[1:-1] + 0.123 * a / 8.0
    for x0 in (0.2 * a, -0.6 * a, 0.55 * a):
        for omega in (0.0, 1.0, 30.0):
            static = literature.iet_green_matrix(x, x0, omega, form='D', **med)
            if u_1e3_check:
                got = lit(med, x, x0, omega, u=1e-3, loop_length=None, r=1.0)
                bound = 20.0 * med['beta'] * 1e-3 / (abs(med['lam'] + 1j * omega) * a)
                assert rel_max(got, static) <= bound, (x0, omega, 1e-3)
            for u in SLOW_SPEEDS:
                seen.clear()
                got = lit(med, x, x0, omega, u=u, loop_length=None, r=1.0)
                assert np.all(np.isfinite(got))
                rel = rel_max(got, static)
                assert rel <= limit, (a, x0, omega, u, rel, limit)
                assert seen and max(seen) <= 1e-10, (a, x0, omega, u, seen)


@pytest.mark.parametrize('name, a', SLOW_CASES)
def test_slow_fuel_documented_precision_limit(name, a, monkeypatch):
    """The documented limit, length-dependent. For u <= 1e-6 cm/s the
    precursor mode's eigenvalue -(lam + i omega)/u makes each segment's expm
    lose accuracy by the same amount in both layouts, so the refine-2
    estimate does not see it; the error accumulates over the segments, so it
    grows with the slab. Pinned here, not hidden: at u = 1e-6, 1e-9, 1e-15,
    1e-30 and 1e-35 cm/s (x0 = 0.2a, -0.6a, 0.55a; omega = 0, 1, 30 rad/s;
    open inlet) the matrix is returned within slow_limit(a) of the static
    form iet_green_matrix, and the estimate stays <= 1e-10, i.e. the error is
    invisible to the determinacy check. Media: the fixture, shipped, fast and
    r2 (the verifier's) media at their own a (8, 50, 40, 30 cm) and at a =
    300, 1000 and 2000 cm.

    History. Until 2026-10-20 one limit, SLOW_LIMIT = 2e-7, at the own a
    and x0 = 0.2a only (owner 2026-10-19, "Document the limit"; measured
    4.1e-8 fixture, 1.1e-8 shipped, 9.9e-9 fast). Review r2 (REV-da86523-01)
    found the error growing with the slab: 4.8e-8 (fixture, a = 40 cm), 2.0e-7
    (shipped, 2000 cm), 4.4e-7 (r2, 2000 cm), above 2e-7. Owner decision
    2026-10-20: "Document as length-dependent". The limit is now slow_limit(a)
    = SLOW_LIMIT max(1, a/50 cm), unchanged at a <= 50 cm.

    Measured (owl, test author, F1 attempt 3, on 1526b59; the same values on
    SkylakeX and Haswell to 1.7e-4 relative), worst over this test's
    configurations: own a: 4.1e-8 fixture, 2.1e-8 shipped, 1.4e-8 fast,
    1.7e-8 r2 (margin 4.9x, 9.5x, 14x, 11x against 2e-7); a = 2000 cm: 5.1e-8
    fixture, 6.2e-7 shipped, 5.3e-7 fast, 7.0e-7 r2 (margins 157x, 13x, 15x,
    11x against 8e-6); the smallest margin beyond 50 cm is 8.5x (shipped, a =
    300 cm, 1.4e-7). The estimate is <= 1.04e-11 (shipped, a = 1000 cm; 9.6x
    below 1e-10). A dense scan (160 half-widths log-spaced over 8-2000 cm, the
    four media, these x0, omega and u = 1e-6, 1e-9, 1e-20, 1e-35) meets
    slow_limit everywhere: smallest margin 2.6x (fixture, a = 11.3 cm, 7.6e-8;
    the fixture's floor, 7.0e-9 to 7.6e-8, does not grow with a), 3.8x beyond
    50 cm; the floor (u <= 1e-9) grows up to 4.4e-9 per segment (fast, a =
    482 cm) and exceeds the old 2e-7 from a = 276 cm (shipped). The reference
    is exact here: iet_green_matrix lies within 1.7e-13 of the test author's
    40-digit static solution (mpmath, an exponential basis bounded by 1 on
    each piece) at all these a. At large a the distance at 1e-6 cm/s is
    partly physical, O(u) but amplified on these near-critical slabs
    (shipped, fast and r2 are supercritical media, k_inf > 1): the u = 1e-3
    distance is up to 6.3e-4 at a = 2000 cm (this function and
    flowing.green_function agree there to 4.6e-12: fast, a = 1000 cm), and
    the u = 1e-6 one is 1e-3 of it. So the u = 1e-3 check (the physical O(u)
    bound of test_u_to_zero_through_the_flowing_solver, 7.6e-6 measured)
    runs at the own a only (measured <= 0.36 of the bound)."""
    med = SLOW_MEDIA[name] if a is None else dict(SLOW_MEDIA[name], a=a)
    _slow_fuel_sweep(med, slow_limit(med['a']), monkeypatch,
                     u_1e3_check=a is None)


@pytest.mark.parametrize('a', [None, 300.0, 2000.0])
def test_slow_fuel_stiff_medium_floor_does_not_follow_the_length(a, monkeypatch):
    """The length rule slow_limit holds only for 10 cm segments. On STIFF
    (growth rate 4.87 /cm, segments of 1.23 cm; 50 segments at its own a = 30
    cm, about 3250 at 2000 cm) the slow-fuel floor is larger and does not
    grow with the slab: 1.1e-8 to 1.29e-6 over a = 2-2000 cm (dense scan, 120
    half-widths log-spaced, x0 = 0.2a, -0.6a, 0.55a, omega = 0, 1, 30 rad/s,
    u = 1e-9, 1e-20, 1e-35 cm/s; worst at a = 20.4 cm, 6.5x the original
    2e-7, which it exceeds from a = 2.1 cm), in G[2, 1] (thermal response to
    a fast source); 5.4e-9 to 7.6e-8 at u = 1e-6 cm/s, so it is the floor of
    u <= 1e-9. Found by the test author, F1 attempt 3 (2026-10-20), outside
    the owner's length decision; pinned with its own limit STIFF_SLOW_LIMIT
    = 5e-6 (measured here 5.6e-7 at a = 30, 8.1e-8 at 300, 5.4e-7 at 2000 cm:
    margins 8.9x, 62x, 9.2x; 3.9x over the dense scan; estimate <= 3.2e-13).
    iet_green_matrix is within 7.4e-15 of the test author's static solution
    at a = 30, 300 and 2000 cm. The u = 1e-3 check runs at a = 30 cm (0.18 of
    its bound)."""
    med = STIFF if a is None else dict(STIFF, a=a)
    _slow_fuel_sweep(med, STIFF_SLOW_LIMIT, monkeypatch, u_1e3_check=a is None)


@pytest.mark.parametrize('name', ['fixture', 'shipped', 'fast'])
def test_tiny_speeds_are_refused_naming_u_never_non_finite(name):
    """From about u = 3e-37 to 1e-39 cm/s down (by medium, omega and x0) the
    transfers overflow. Every call from u = 1e-30 to 1e-45 cm/s (half
    decades, omega = 0, 1, 30 rad/s) either returns a finite matrix within
    slow_limit(a) (= SLOW_LIMIT = 2e-7 at these a <= 50 cm) of the static
    form or raises ValueError naming u; at least
    30 of the 93 are refused (measured 45-46: refused from 10^-36.5 cm/s at
    30 rad/s, 10^-38 .. 10^-39 at 0 and 1 rad/s); and u = 1e-300 and
    5e-324 are refused naming u, open and closed (at 5e-324 by the entry
    check of the state matrix). The shipped medium at
    omega = 1 rad/s and u = 1e-38 cm/s (x offset 0.123 cm) is refused by
    the final finiteness check alone: its node states and estimate are
    finite, a point transfer is not."""
    med = MEDIA[name]
    a = med['a']
    x = np.linspace(-a, a, 13)[1:-1] + 0.123 * a / 8.0
    x0 = 0.2 * a
    refused = 0
    for omega in (0.0, 1.0, 30.0):
        static = literature.iet_green_matrix(x, x0, omega, form='D', **med)
        for e in np.arange(-30.0, -45.5, -0.5):
            u = float(10.0 ** e)
            try:
                got = lit(med, x, x0, omega, u=u, loop_length=None, r=1.0)
            except ValueError as exc:
                assert f'u = {u!r}' in str(exc), (u, str(exc))
                refused += 1
                continue
            assert np.all(np.isfinite(got)), (omega, u)
            assert rel_max(got, static) <= slow_limit(a), (omega, u)
    assert refused >= 3 * 10, refused
    if name == 'shipped':
        x_m = np.linspace(-a, a, 13)[1:-1] + 0.123
        with pytest.raises(ValueError, match=re.escape('u = 1e-38 cm/s')):
            lit(med, x_m, x0, 1.0, u=1e-38, loop_length=None, r=1.0)
    for u in (1e-300, 5e-324):
        for loop in (None, 4 * a):
            with pytest.raises(ValueError, match=re.escape(f'u = {u!r}')):
                lit(med, x, x0, 1.0, u=u, loop_length=loop, r=1.0)
    # at 5e-324 cm/s beta nu_sigma_f/u overflows: the state matrix itself is
    # not finite, and the entry check says so (docstring: "a state matrix,
    # loop transfer or result that is not finite")
    with pytest.raises(ValueError, match='not finite in double precision'):
        lit(med, x, x0, 1.0, u=5e-324, loop_length=None, r=1.0)


# ---------------------------------------------------------------------------
# F1: the multiple-shooting layout and the determinacy check
# ---------------------------------------------------------------------------

def test_layout_rule():
    """The layout of the docstring (white box, literature._fu_layout): each
    piece of [-a, x0], [x0, a] (zero-length pieces dropped) cut into
    refine * max(1, ceil(length/cap)) equal segments, cap = FU_MS_SEG = 10
    cm when rate * 10 <= FU_MS_GROWTH = 6, else 6/rate."""
    assert (literature.FU_MS_SEG, literature.FU_MS_GROWTH,
            literature.FU_MS_MAX_SEGS, literature.FU_NULL_TOL,
            literature.FU_EST_FACTOR, literature.FU_SPECTRUM_TOL) == \
        (10.0, 6.0, 20000, 1e-3, 1.25, 1e-12)
    lay = literature._fu_layout
    assert [p[2] for p in lay(100.0, 0.0, 0.01, 1)] == [10, 10]
    assert [p[2] for p in lay(100.0, 0.0, 0.6, 1)] == [10, 10]
    assert [p[2] for p in lay(100.0, 0.0, 1.0, 1)] == [17, 17]
    assert [p[2] for p in lay(100.0, 0.0, 1.0, 2)] == [34, 34]
    assert [p[2] for p in lay(8.0, 2.0, 0.0, 1)] == [1, 1]
    assert [(p[0], p[1], p[2]) for p in lay(8.0, -8.0, 0.3, 1)] == [(-8.0, 8.0, 2)]
    assert [(p[0], p[1], p[2]) for p in lay(8.0, 8.0, 0.3, 1)] == [(-8.0, 8.0, 2)]
    for lo, hi, k, h in lay(100.0, 30.0, 1.0, 1):
        assert h == (hi - lo) / k


def test_stiff_medium_needs_the_rate_cap():
    """The stiff medium (growth rate 4.9 /cm: 49 e-folds over 10 cm) is
    returned and agrees with flowing.green_function (measured <= 2.0e-12,
    tolerance 1e-10) only because the layout cuts 6/rate = 1.2 cm segments;
    a 10 cm cap would amplify roundoff by e^49 per segment."""
    med = STIFF
    x = np.linspace(-29.0, 29.0, 13)
    for u, loop, r in ((1.0, None, 1.0), (1e3, 120.0, 0.8), (1e5, 120.0, 0.8)):
        for omega in (0.0, 30.0):
            got = lit(med, x, 3.3, omega, u=u, loop_length=loop, r=r)
            ref = flowing_green(med, x, 3.3, omega, u=u, loop_length=loop, r=r)
            assert rel_max(got, ref) <= 1e-10, (u, loop, omega)


def test_layout_segment_limit():
    """At most FU_MS_MAX_SEGS = 20000 segments in the halved layout: the
    fixture medium (rate 0.34 /cm, 10 cm segments) with x0 = 0 is accepted at
    a = 5e4 cm (exactly 20000) and refused at a = 50001 cm (20004)."""
    x = np.array([0.0, 10.0, 1000.0])
    g = fu(x, 0.0, 1.0, u=1e3, loop_length=None, a=5.0e4)
    assert np.all(np.isfinite(g)) and np.abs(g).max() > 0
    with pytest.raises(ValueError, match='needs 20004 segments'):
        fu(x, 0.0, 1.0, u=1e3, loop_length=None, a=5.0001e4)


@pytest.mark.parametrize('est,refused', [
    (0.0, False), (1e-3, False), (1.000001e-3, True), (2e-3, True),
    (9e-3, True), (float('inf'), True), (float('nan'), True)])
def test_refusal_rule_of_the_estimate(monkeypatch, est, refused):
    """The decision on the estimate (white box: literature._fu_estimate
    replaced): refused when it is above FU_NULL_TOL = 1e-3 or not finite
    (NaN included), returned at or below it."""
    monkeypatch.setattr(literature, '_fu_estimate', lambda *a, **k: est)
    call = lambda: fu(np.array([0.0, 3.0]), 2.0, 1.0, u=1e5, loop_length=LOOP)
    if refused:
        with pytest.raises(ValueError, match='numerically undetermined'):
            call()
    else:
        assert np.all(np.isfinite(call()))


def _probe_states(n_nodes, values):
    """Node states (n_nodes, 5, 2) with the flux rows phi_1, phi_2 (state
    rows 0, 2) set from values[(group, source)] (each an n_nodes vector)."""
    Y = np.zeros((n_nodes, 5, 2), dtype=complex)
    for (i, j), v in values.items():
        Y[:, 2 * i, j] = v
    return Y


def test_estimate_rule():
    """The refine-2 estimate of the docstring (white box,
    literature._fu_estimate): FU_EST_FACTOR = 1.25 x the largest difference
    of the base and halved layouts' fluxes at the base nodes and the base
    segments' midpoints, per component (group i, source j) relative to that
    component's own largest halved-layout flux; structurally zero components
    skipped; a component vanishing in both layouts skipped, in the halved
    one only inf; any non-finite value inf. One piece of two base segments,
    identity transfers (a midpoint's base value is its left node's)."""
    pieces = [(0.0, 1.0, 2, 0.5)]
    trans_r = [np.eye(5)]
    none = np.zeros((2, 2), dtype=bool)
    est = literature._fu_estimate
    base = {(0, 0): np.array([1.0, 0.5, 0.25]), (1, 0): np.array([1e-6, 2e-6, 1e-6]),
            (0, 1): np.array([0.3, 0.2, 0.1]), (1, 1): np.array([0.7, 0.7, 0.7])}
    Yb = _probe_states(3, base)
    # halved layout: its even nodes are the base nodes, its odd nodes the
    # midpoints (here equal to the left base node)
    half = {k: np.array([v[0], v[0], v[1], v[1], v[2]]) for k, v in base.items()}
    assert est(Yb, _probe_states(5, half), pieces, trans_r, none) == 0.0
    # a weak group: G_21 ~ 1e-6 of G_11, wrong by 1e-8 at one MIDPOINT only
    # (halved node 1): 1e-8/2e-6 = 5e-3 relative to itself, so 6.25e-3;
    # a common denominator over the groups would give 1.25e-8, nodes only 0
    weak = dict(half)
    weak[(1, 0)] = half[(1, 0)] + np.array([0.0, 1e-8, 0.0, 0.0, 0.0])
    got = est(Yb, _probe_states(5, weak), pieces, trans_r, none)
    assert got == pytest.approx(1.25 * 1e-8 / 2e-6, rel=1e-12)
    # a structurally zero G_21 is skipped
    zero = none.copy()
    zero[1, 0] = True
    assert est(Yb, _probe_states(5, weak), pieces, trans_r, zero) == 0.0
    # a component vanishing in both layouts is skipped, in the halved one only inf
    both0 = dict(half)
    both0[(1, 1)] = np.zeros(5)
    assert est(_probe_states(3, {**base, (1, 1): np.zeros(3)}),
               _probe_states(5, both0), pieces, trans_r, none) == 0.0
    assert est(Yb, _probe_states(5, both0), pieces, trans_r, none) == math.inf
    bad = dict(half)
    bad[(0, 0)] = half[(0, 0)] * np.array([1, 1, np.nan, 1, 1])
    assert est(Yb, _probe_states(5, bad), pieces, trans_r, none) == math.inf


@pytest.mark.parametrize('name,u,loop_factor,r', [
    ('fixture', 1e5, 100.0, 1.0), ('shipped', 1e3, 4.0, 0.9),
    ('fast', 50.0, None, 1.0)])
def test_near_critical_slab_is_refused_not_returned(name, u, loop_factor, r):
    """Approaching a critical point (nu_sigma_f1, nu_sigma_f2 scaled by f
    toward the omega = 0 pole of the Green's matrix, bisected on the sign of
    Re G_11), the matrix's conditioning grows without bound, and the refine-2
    estimate must refuse it before the bracket collapses to adjacent doubles
    (measured: refused within 5e-12 .. 2.2e-11 relative of the pole, after
    30-34 bisections). Without a working estimate every call returns."""
    med = MEDIA[name]
    a = med['a']
    loop = None if loop_factor is None else loop_factor * a

    def g11(f):
        m = dict(med, nu_sigma_f1=med['nu_sigma_f1'] * f,
                 nu_sigma_f2=med['nu_sigma_f2'] * f)
        return lit(m, np.array([0.1 * a]), -0.2 * a, 0.0, u=u, loop_length=loop,
                   r=r)[0, 0, 0].real

    fs = np.linspace(0.5, 12.0, 116)
    vals = [g11(f) for f in fs]
    k = next(i for i in range(len(fs) - 1) if np.sign(vals[i]) != np.sign(vals[i + 1]))
    lo, hi, s_lo = fs[k], fs[k + 1], np.sign(vals[k])
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            pytest.fail(f'no refusal down to adjacent doubles at f = {lo!r}')
        try:
            v = g11(mid)
        except ValueError as exc:
            assert 'numerically undetermined' in str(exc)
            assert (hi - lo) / lo < 1e-6
            return
        lo, hi = (mid, hi) if np.sign(v) == s_lo else (lo, mid)
    pytest.fail('bisection did not end')
