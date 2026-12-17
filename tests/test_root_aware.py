"""TASK-20261004-01 P3: the root-aware determinacy check.

On the default path (sigma_a from the critical_sigma_a scan), and with a
root_bracket passed beside a supplied scan root, the references locate the
criticality root on the multiple-shooting steady system's own determinant
(flowing._ms_det_sign, its sign from the SuperLU factors and the parities
of their permutations; flowing._ms_root, bisected to _MS_ROOT_RTOL = 1e-13
within sigma_a*(1 -+ _CRIT_RTOL)) and solve the unchanged determinacy check
(1.25 x the per-group discrepancy) at the bracket point nearest the scan
root (flowing._check_factor). The estimate then includes the scan root's
offset from the exact root. run_case passes the static reference's bracket
to its harmonic sweep.

References (no msrnoise code; tests/exact_flowing.py):
* numpy's dense determinant of the assembled multiple-shooting matrix, and
  a 60-digit decimal single-shooting determinant of the same slab
  (exact_flowing.slab_det), whose ratio must be +-1 (block elimination of
  the transition rows leaves det(B0 + BN E_N...E_1) for any segment count);
* the decimal criticality root (exact_flowing.slab_critical_scale);
* the decimal fundamental, its exact cell averages and the exact harmonic
  response to the fast-group absorption forcing about it, at unit fission
  production (exact_flowing.slab_fundamental / slab_steady_cells /
  slab_harmonic_cells), checked here against the exact rational
  infinite-medium transfer function on a flat configuration.

True per-group errors follow the P2 record (scripts/measure_2g_record.py):
harmonic, max_g max|a_g - t_g|/max|t_g| with both at unit production; steady,
both scaled at the largest |a| entry, each group over its own max|t_g|. The
preregistered criterion (docs/VERIFICATION.md): no state or response with a
true error above _NULL_TOL = 1e-3 accepted, no refusal of one at or below
1e-3/1.25 (the 1.25 margin).

The P2 counterexamples (the four harmonic responses the check at the scan
root accepted with true per-group errors 1.2e-3 to 2.3e-3, and its false
refusal at 166 cm, 20 s loop, r = 0.9, 10 rad/s) sit where the scan root is
resolved only to 1e-6 relative: one ulp of sigma_a or D moves it and the
decision flips both ways (measured, 2026-10-05, on sigma_a and D moved by
-3..3 ulps: 65 variants, SkylakeX and Haswell). Their decisions are
therefore NOT pinned as robust results. What is robust, and gated here on
every variant (the exact doubles and sigma_a, D moved by -3, -1, 1, 3 ulps):
the root-aware estimate is 1.25 x the true per-group error (measured
1.25000 on all 65 variants on both kernels) and the criterion holds; the
check at the scan root violates it on 23 (SkylakeX) / 14 (Haswell) of those
65. The decisions at the exact doubles are pinned only as documented
exact-double regression pins, where the SkylakeX, Haswell, Zen and
SandyBridge OpenBLAS kernels agree (the 162 cm response is refused on
SkylakeX, true 1.30e-3, and accepted on the others, true 2.9e-4 / 4.3e-4:
not pinned). This module passes on all four kernels (Zen computes as
Haswell here; on SandyBridge the scan, unchanged by P3, refuses a few of
the 166-168 cm variants, which are then not judged).
"""
from __future__ import annotations

import decimal
import functools
import os
import re
import shutil
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, flowing, mesh
from msrnoise.workflows import run_case

import exact_flowing as exact

REPO_ROOT = Path(__file__).parents[1]
_SHIPPED = config.load_yaml(REPO_ROOT/'configs'/'materials'/'msr_2g_flowing.yaml')
FUEL, PRE = _SHIPPED['medium'], _SHIPPED['precursors']
TOL = 1e-3                      # flowing._NULL_TOL (asserted below)
MARGIN = 1.25                   # flowing._NULL_EST_FACTOR

# The P2 record's sets on the 0.3.0 medium (scripts/measure_2g_record.py,
# media('N') / set_def): zoneB = fuel on [0, 0.4 L] + ZONEB; refl = fuel on
# [0, 0.6 L] + a reflector; sixB = the fuel at u = 30 cm/s with six
# families; one = the 1-G shipped medium.
ZONEB = dict(D=[1.5, .6], v=FUEL['v'], sigma_a=[4e-3, 3e-2], nu_sigma_f=[8e-3, 1.6e-2],
             u=20., scatter=[[0., 3e-4], [5e-3, 0.]], chi_prompt=[1., 0.])
REFL = dict(D=[1.3, .9], v=FUEL['v'], sigma_a=[0., 4e-4], nu_sigma_f=[0., 0.], u=20.,
            scatter=FUEL['scatter'], chi_prompt=[1., 0.])
_LAMS = (.0124, .0305, .111, .301, 1.14, 3.01)
_BETAS = (2.15e-4, 1.424e-3, 1.274e-3, 2.568e-3, 7.48e-4, 2.73e-4)
SIXB = [dict(beta=[b, .5*b], chi=c, **{'lambda': lam}) for b, lam, c in zip(
    _BETAS, _LAMS, ([.95, .05], [.97, .03], [.9, .1], [.99, .01], [.85, .15], [.92, .08]))]
ONE = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
PRE1 = [{'beta': .0064, 'lambda': .0784}]
# Beyond the P2 sets (the P3 r1 verifier's three-region slab, REV-f00d146-01):
# fuel on [0, 0.4 L] | this non-fissile absorber on [0.4 L, 0.5 L] | ZONEB on
# [0.5 L, L], shipped precursors.
ABSORBER = dict(D=[1.2, .7], v=FUEL['v'], sigma_a=[3e-3, 2.5e-2], nu_sigma_f=[0., 0.],
                u=20., scatter=[[0., 0.], [8.3e-3, 0.]], chi_prompt=[1., 0.])


def test_constants_are_the_documented_ones():
    assert flowing._NULL_TOL == TOL and flowing._NULL_EST_FACTOR == MARGIN
    assert flowing._MS_ROOT_RTOL == 1e-13 and flowing._CRIT_RTOL == 1e-5
    assert FUEL['D'] == [1.45, .85] and FUEL['chi_prompt'] == [1., 0.]


# ==========================================================================
# helpers
# ==========================================================================

def _ulps(x: float, k: int) -> float:
    for _ in range(abs(k)):
        x = float(np.nextafter(x, np.inf if k > 0 else -np.inf))
    return float(x)


def _nudge(med: dict, key: str | None, k: int) -> dict:
    """med with every entry of `key` moved by k ulps (k = 0: unchanged)."""
    if key is None or k == 0:
        return med
    val = med[key]
    if isinstance(val, (int, float)):
        return dict(med, **{key: _ulps(float(val), k)})
    return dict(med, **{key: [_ulps(float(x), k) for x in val]})


def _problem(name: str, L: float, key: str | None = None, k: int = 0):
    """(root medium, precursors, exact regions [(x0, x1, medium)], API regions
    or None) of a record set at length L; key/k: every region's coefficient
    `key` moved by k ulps."""
    fuel = _nudge(FUEL, key, k)
    if name == 'shipped':
        return fuel, PRE, [(0., L, fuel)], None
    if name == 'sixB':
        f30 = dict(fuel, u=30.)
        return f30, SIXB, [(0., L, f30)], None
    if name == 'one':
        one = _nudge(ONE, key, k)
        return one, PRE1, [(0., L, one)], None
    if name == 'zoneB':
        regs = [(0., .4*L, fuel), (.4*L, L, _nudge(ZONEB, key, k))]
    elif name == 'refl':
        regs = [(0., .6*L, fuel), (.6*L, L, _nudge(REFL, key, k))]
    elif name == 'three':
        regs = [(0., .4*L, fuel), (.4*L, .5*L, _nudge(ABSORBER, key, k)),
                (.5*L, L, _nudge(ZONEB, key, k))]
    else:
        raise KeyError(name)
    return fuel, PRE, regs, [dict(x0=a, x1=b, medium=m) for a, b, m in regs]


def _tables(med, pre, L, regions):
    G = 1 if np.ndim(med['D']) == 0 else len(med['D'])
    reg = flowing._region_tables(regions, L, G, med)
    betas, chis = flowing._precursor_arrays(pre, G)
    return G, reg, betas, chis


def _scan(med, pre, L, tau, r, regions):
    """(f, sigma_a, scale): the scan root as a common factor of the root
    medium's sigma_a, the critical sigma_a, and the references' per-group
    scale (flowing._sigma_scale of that sigma_a)."""
    crit = flowing.critical_sigma_a(med, pre, L, tau, r, regions)
    if isinstance(crit, tuple):
        f, sa = float(crit[0]), np.asarray(crit[1], dtype=float)
        return f, sa, sa/np.asarray(med['sigma_a'], dtype=float)
    return float(crit)/med['sigma_a'], float(crit), np.array([float(crit)/med['sigma_a']])


class _Spy:
    """Record the return values of a flowing module function while active
    (the references call it through the module namespace)."""

    def __init__(self, name: str):
        self.name, self.values = name, []

    def __enter__(self):
        self.orig = getattr(flowing, self.name)

        def wrapper(*a, **k):
            v = self.orig(*a, **k)
            self.values.append(v)
            return v
        setattr(flowing, self.name, wrapper)
        return self

    def __exit__(self, *exc):
        setattr(flowing, self.name, self.orig)


class _Lifted:
    """_NULL_TOL = inf: the references return what they compute (accepted
    values are unchanged by the check), so the true error of a response
    they refuse can be measured."""

    def __enter__(self):
        self.tol = flowing._NULL_TOL
        flowing._NULL_TOL = float('inf')

    def __exit__(self, *exc):
        flowing._NULL_TOL = self.tol


def _harmonic(med, pre, m, w, tau, r, regions, **kw):
    """(decision 'A' or the message, steady estimates, harmonic estimates,
    response or None) of harmonic_reference_cell_averages."""
    with _Spy('_cell_average_error') as sc, _Spy('_harmonic_error') as sh:
        try:
            a = np.asarray(flowing.harmonic_reference_cell_averages(
                med, pre, m, w, tau, r, 1., regions=regions, **kw))
            dec = 'A'
        except ValueError as e:
            a, dec = None, str(e)
    return dec, list(sc.values), list(sh.values), a


def _static(med, pre, L, tau, r, m, regions, **kw):
    """(decision 'A' or the message, estimates, result dict or None)."""
    with _Spy('_cell_average_error') as sc:
        try:
            st = flowing.static_reference_cell_averages(med, pre, L, tau, r, m,
                                                        regions=regions, **kw)
            dec = 'A'
        except ValueError as e:
            st, dec = None, str(e)
    return dec, list(sc.values), st


def _harm_true(a, t) -> float:
    """Per-group harmonic error, both at unit production (the P2 record)."""
    a, t = np.atleast_2d(a), np.atleast_2d(t)
    return float(max(np.abs(a[g]-t[g]).max()/np.abs(t[g]).max() for g in range(t.shape[0])))


def _steady_true(a, t) -> float:
    """Per-group steady error in the estimate's normalization: both scaled at
    the largest |a| entry, each group over its own max |t_g| (the P2 record's
    true_a)."""
    a, t = np.atleast_2d(np.real(a)), np.atleast_2d(np.asarray(t))
    i = np.unravel_index(int(np.argmax(np.abs(a))), a.shape)
    an, tn = a/a[i], t/t[i]
    return float(max(np.abs(an[g]-tn[g]).max()/np.abs(tn[g]).max() for g in range(t.shape[0])))


@functools.lru_cache(maxsize=None)
def _fundamental(name: str, L: float, tau, r, key=None, k=0) -> dict:
    """Decimal fundamental of a set (60 digits), located from the scan root."""
    med, pre, regs, aregs = _problem(name, L, key, k)
    f, _, _ = _scan(med, pre, L, tau, r, aregs)
    fund = exact.slab_fundamental(regs, pre, tau, r, f)
    assert fund['positive'], (name, L, tau, r)
    return fund


# ==========================================================================
# the decimal truth itself (an exact check of the new helper)
# ==========================================================================

def test_decimal_harmonic_truth_is_the_exact_flat_transfer_function():
    # Reflecting uniform slab, tau = 0, r = 1 (every precursor returns
    # undecayed): the fundamental is flat and the response to the flat
    # forcing -phi0_0 in group 0 is the infinite-medium transfer function
    # (exact rationals). Checks the decimal fundamental (root, unit
    # production) and the harmonic response (forcing sign, frequency terms,
    # loop law) of exact_flowing against exact_flowing's R1 algebra.
    L, n = 50., 10
    d = exact.medium_data(FUEL, PRE)
    f_flat = exact.flat_critical_scale(d)
    fund = exact.slab_fundamental([(0., L, FUEL)], PRE, 0., 1., float(f_flat))
    assert abs(fund['f']/f_flat-1) < Decimal('1e-40')
    assert fund['positive']
    phi = exact.slab_steady_cells(fund, n)
    spec = exact.flat_spectrum(d, Fraction(fund['f']))
    nsf = FUEL['nu_sigma_f']
    phi0 = 1./(L*(nsf[0]+nsf[1]*float(spec[1])))       # unit production, flat
    np.testing.assert_allclose(phi[0], phi0, rtol=1e-13)
    np.testing.assert_allclose(phi[1], phi0*float(spec[1]), rtol=1e-13)
    for w in (.1, 10., 1e3):
        h = np.asarray(exact.slab_harmonic_cells(fund, n, w))
        ref = exact.flat_response(d, Fraction(fund['f']), w, [-phi0, 0.])
        for g in range(2):
            np.testing.assert_allclose(h[g], ref[g], rtol=1e-12, atol=0)


# ==========================================================================
# _perm_parity and _ms_det_sign
# ==========================================================================

def _inversion_parity(perm) -> float:
    n = len(perm)
    inv = sum(1 for i in range(n) for j in range(i+1, n) if perm[i] > perm[j])
    return -1. if inv % 2 else 1.


def test_perm_parity_equals_inversion_parity():
    from itertools import permutations
    for p in permutations(range(5)):
        assert flowing._perm_parity(np.array(p)) == _inversion_parity(p), p
    for n in range(1, 14):
        p = list(range(n))[::-1]
        assert flowing._perm_parity(np.array(p)) == _inversion_parity(p), n
    assert flowing._perm_parity(np.array([], dtype=int)) == 1.


_DET_CASES = [('one', 30., 8., 1.), ('shipped', 20., None, 1.), ('shipped', 40., 8., 1.),
              ('shipped', 30., 20., .9), ('zoneB', 30., None, 1.), ('refl', 40., 8., 1.),
              ('sixB', 30., 20., 1.)]
_DET_FACTORS = (.9, .99, .999, 1.001, 1.01, 1.1)


@pytest.mark.parametrize('name, L, tau, r', _DET_CASES,
                         ids=[f'{c[0]}-L{c[1]:g}-{c[2]}-{c[3]}' for c in _DET_CASES])
def test_ms_det_sign_is_the_sign_of_the_assembled_matrix_det(name, L, tau, r):
    # Small systems, factors away from the root (det well resolved):
    # _ms_det_sign == sign(numpy det) of the multiple-shooting matrix;
    # the det VALUE is the same for 1, 2 and 3 times the segment count; and
    # it is +-1 times the 60-digit decimal single-shooting det of the same
    # slab, one sign for every factor (so the two dets change sign together).
    med, pre, regs, aregs = _problem(name, L)
    G, reg, betas, chis = _tables(med, pre, L, aregs)
    f0, _, scale = _scan(med, pre, L, tau, r, aregs)
    ratios = []
    sign_changes = 0
    prev = None
    for x in _DET_FACTORS:
        s = flowing._ms_det_sign(reg, pre, betas, chis, G, tau, r, scale*x)
        dets = []
        for refine in (1, 2, 3):
            big = flowing._ms_steady_system(reg, pre, betas, chis, G, tau, r, scale*x,
                                            refine=refine)['big']
            A = np.asarray(big.toarray())
            assert np.all(A.imag == 0)
            dets.append(float(np.linalg.det(A.real)))
        assert s == np.sign(dets[0]), (x, s, dets)
        np.testing.assert_allclose(dets[1:], dets[0], rtol=1e-8)
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            dd = exact.slab_det(regs, pre, Decimal(repr(f0*x)), tau, r)
        ratios.append(dets[0]/float(dd))
        if prev is not None and s != prev:
            sign_changes += 1
        prev = s
    np.testing.assert_allclose(np.abs(ratios), 1., rtol=1e-8)
    assert len(set(np.sign(ratios))) == 1, ratios
    assert sign_changes >= 1                  # the root lies in (0.999, 1.001)


# ==========================================================================
# _ms_root: the resolved bracket contains the decimal root
# ==========================================================================

# Slack: the multiple-shooting det's own roundoff at the root (a few ulps;
# measured: the shipped 140 cm, 8 s bracket misses the root by 1.45e-16,
# the others contain it; at most 7.9e-16 on the 396 P2 problems).
_ROOT_SLACK = Decimal('2e-15')

_BRACKET_CASES = [
    # far from the reach limit
    ('shipped', 100., 8., 1.), ('shipped', 100., None, 1.), ('refl', 150., 8., 1.),
    ('one', 600., 8., 1.),
    # near it: scan roots 2.4e-8 to 2.6e-6 off the exact root
    ('shipped', 140., 8., 1.), ('shipped', 159., 8., 1.), ('shipped', 162., 8., 1.), ('shipped', 166., None, 1.),
    ('shipped', 166., 20., .9), ('shipped', 166., 20., 1.), ('shipped', 168., None, 1.),
    ('zoneB', 132., None, 1.), ('sixB', 150., 20., 1.)]


def _bracket_and_truth(name, L, tau, r, key=None, k=0):
    med, pre, regs, aregs = _problem(name, L, key, k)
    G, reg, betas, chis = _tables(med, pre, L, aregs)
    f, _, scale = _scan(med, pre, L, tau, r, aregs)
    br = flowing._ms_root(reg, pre, betas, chis, G, tau, r, scale)
    truth = exact.slab_critical_scale(regs, pre, tau, r, f, prec=60)
    return f, scale, br, truth


def _assert_bracket_holds(f, scale, br, truth, label):
    assert br is not None and np.isfinite(br[0]), label
    lo, hi = br
    assert 1.-1e-5 <= lo <= hi <= 1.+1e-5, (label, br)
    assert hi-lo < 1e-13, (label, hi-lo)
    s = Decimal(float(scale[0]))
    a, b = s*Decimal(lo), s*Decimal(hi)
    assert a*(1-_ROOT_SLACK) <= truth <= b*(1+_ROOT_SLACK), \
        (label, float(a/truth-1), float(b/truth-1))
    # the check solves at the bracket point nearest the scan root
    assert flowing._check_factor(br) == min(max(1., lo), hi)


@pytest.mark.parametrize('name, L, tau, r', _BRACKET_CASES,
                         ids=[f'{c[0]}-L{c[1]:g}-{c[2]}-{c[3]}' for c in _BRACKET_CASES])
def test_ms_root_bracket_contains_the_decimal_root(name, L, tau, r):
    f, scale, br, truth = _bracket_and_truth(name, L, tau, r)
    _assert_bracket_holds(f, scale, br, truth, (name, L, tau, r))


@pytest.mark.parametrize('name, L, tau, r', [('shipped', 166., None, 1.),
                                             ('zoneB', 132., None, 1.)])
@pytest.mark.parametrize('key, k', [('sigma_a', -3), ('sigma_a', -1), ('sigma_a', 1),
                                    ('sigma_a', 3)])
def test_ms_root_bracket_contains_the_decimal_root_under_ulps(name, L, tau, r, key, k):
    # the scan root moves by up to ~1e-6 with one ulp here; the bracket of
    # the multiple-shooting root does not depend on where it lands
    f, scale, br, truth = _bracket_and_truth(name, L, tau, r, key, k)
    _assert_bracket_holds(f, scale, br, truth, (name, L, tau, r, key, k))


def _ss_root(reg, pre, betas, chis, G, tau, r, scale):
    """The same bisection on the SINGLE-shooting det sign (the control)."""
    def sign(x):
        m, _ = flowing._steady_system(reg, pre, betas, chis, G, tau, r, scale*x)
        return float(np.real(np.linalg.slogdet(m)[0]))
    lo, hi = 1.-1e-5, 1.+1e-5
    s_lo = sign(lo)
    assert s_lo != sign(hi)
    mid = 1.
    while hi-lo >= 1e-13:
        if sign(mid) == s_lo:
            lo = mid
        else:
            hi = mid
        mid = .5*(lo+hi)
    return lo, hi


@pytest.mark.parametrize('name, L, tau, r', [('shipped', 162., 8., 1.),
                                             ('shipped', 166., None, 1.),
                                             ('zoneB', 132., None, 1.)])
def test_single_shooting_det_sign_bracket_misses_the_root_near_the_limit(name, L, tau, r):
    # Why the root is located on the multiple-shooting det: bisecting the
    # single-shooting det sign to the same width gives a bracket the exact
    # root lies far outside (measured 1.45e-6, 2.50e-6 and 7.9e-7 relative,
    # identical on SkylakeX, Haswell and Zen; 5.5e-8 at 162 cm on SandyBridge;
    # exact doubles, a documented control: at least 1e4 bracket widths).
    med, pre, regs, aregs = _problem(name, L)
    G, reg, betas, chis = _tables(med, pre, L, aregs)
    f, _, scale = _scan(med, pre, L, tau, r, aregs)
    lo, hi = _ss_root(reg, pre, betas, chis, G, tau, r, scale)
    truth = exact.slab_critical_scale(regs, pre, tau, r, f, prec=60)
    s = Decimal(float(scale[0]))
    miss = min(abs(s*Decimal(lo)/truth-1), abs(s*Decimal(hi)/truth-1))
    assert not s*Decimal(lo) <= truth <= s*Decimal(hi)
    assert miss > Decimal('1e-9'), float(miss)


def test_ms_root_none_without_a_root_and_nan_when_not_computable(monkeypatch):
    med, pre, regs, aregs = _problem('shipped', 100.)
    G, reg, betas, chis = _tables(med, pre, 100., aregs)
    _, _, scale = _scan(med, pre, 100., 8., 1., aregs)
    assert flowing._ms_root(reg, pre, betas, chis, G, 8., 1., scale*1.01) is None
    # a bracket already narrower than _MS_ROOT_RTOL costs its two end signs
    br = flowing._ms_root(reg, pre, betas, chis, G, 8., 1., scale)
    assert flowing._ms_root(reg, pre, betas, chis, G, 8., 1., scale, br[0], br[1],
                            start=None) == br
    monkeypatch.setattr(flowing, '_MS_MAX_SEGS', 1)          # _ms_layout gives up
    assert np.isnan(flowing._ms_det_sign(reg, pre, betas, chis, G, 8., 1., scale))
    out = flowing._ms_root(reg, pre, betas, chis, G, 8., 1., scale)
    assert out is not None and all(np.isnan(x) for x in out)


def test_check_factor_and_offset():
    assert flowing._check_factor(None) == 1. and flowing._root_offset(None) is None
    assert flowing._check_factor((1.-1e-14, 1.+1e-14)) == 1.
    assert flowing._root_offset((1.-1e-14, 1.+1e-14)) == 0.
    assert flowing._check_factor((1.+2e-6, 1.+2.00000000000005e-6)) == 1.+2e-6
    assert flowing._check_factor((1.-3e-6, 1.-2.99999999999995e-6)) == 1.-2.99999999999995e-6


# ==========================================================================
# default path == supplied scan root with its root_bracket
# ==========================================================================

_SAME_CASES = [('shipped', 100., 8., 1., 40, (.1, 1e3)), ('shipped', 166., None, 1., 40, (10.,)),
               ('shipped', 166., 20., .9, 40, (10.,)), ('zoneB', 132., None, 1., 40, (1.,)),
               ('one', 300., 8., 1., 40, (.1, 1e3))]


def _same_outcome(x, y):
    assert x[0] == y[0]                      # decision / message
    assert x[1] == y[1] and x[2] == y[2]     # estimates
    if x[-1] is not None:
        assert np.array_equal(x[-1], y[-1])


@pytest.mark.parametrize('name, L, tau, r, n, ws', _SAME_CASES,
                         ids=[f'{c[0]}-L{c[1]:g}-{c[2]}-{c[3]}' for c in _SAME_CASES])
def test_default_path_equals_supplied_scan_root_with_root_bracket(name, L, tau, r, n, ws):
    med, pre, regs, aregs = _problem(name, L)
    m = mesh.slab_1d(L, n)
    dec, est, st = _static(med, pre, L, tau, r, m, aregs)
    assert dec == 'A', dec
    rb = st['root_bracket']
    assert isinstance(rb, tuple) and len(rb) == 2 and rb[1]-rb[0] < 1e-13
    dec2, est2, st2 = _static(med, pre, L, tau, r, m, aregs, sigma_a=st['sigma_a'],
                              root_bracket=rb)
    assert dec2 == 'A' and est2 == est
    for key in ('phi0', 'coefficient', 'sigma_a'):
        assert np.array_equal(np.asarray(st[key]), np.asarray(st2[key])), key
    assert all(np.array_equal(a, b) for a, b in zip(st['C0'], st2['C0']))
    assert st2['root_bracket'] == rb
    # a supplied sigma_a without root_bracket: checked at itself (no bracket)
    dec3, est3, st3 = _static(med, pre, L, tau, r, m, aregs, sigma_a=st['sigma_a'])
    assert st3['root_bracket'] is None
    assert np.array_equal(np.asarray(st3['phi0']), np.asarray(st['phi0']))
    offset = flowing._check_factor(rb)-1.
    if offset == 0.:
        assert est3 == est
    for w in ws:
        h1 = _harmonic(med, pre, m, w, tau, r, aregs)
        h2 = _harmonic(med, pre, m, w, tau, r, aregs, sigma_a=st['sigma_a'], root_bracket=rb)
        _same_outcome(h1, h2)
        h3 = _harmonic(med, pre, m, w, tau, r, aregs, sigma_a=st['sigma_a'])
        if offset == 0.:
            _same_outcome(h1, h3)
        else:                               # the bracket moves the check
            assert h3[2] != h1[2]
        if h1[0] == 'A' and h3[0] == 'A':
            assert np.array_equal(h1[-1], h3[-1])


def test_wider_root_bracket_is_bisected_to_the_same_check():
    # A caller's wider bracket (here the whole window) is bisected to
    # _MS_ROOT_RTOL: the check then matches the default path's to the
    # bracket's width (a state moves by < 1e4 x the relative offset).
    med, pre, regs, aregs = _problem('shipped', 166.)
    m = mesh.slab_1d(166., 40)
    dec, est, st = _static(med, pre, 166., None, 1., m, aregs)
    wide = (1.-1e-5, 1.+1e-5)
    dec2, est2, st2 = _static(med, pre, 166., None, 1., m, aregs, sigma_a=st['sigma_a'],
                              root_bracket=wide)
    lo, hi = st2['root_bracket']
    assert wide[0] <= lo <= hi <= wide[1] and hi-lo < 1e-13
    assert max(lo, st['root_bracket'][0]) <= min(hi, st['root_bracket'][1])+1e-15
    assert dec2 == dec == 'A'
    np.testing.assert_allclose(est2, est, rtol=1e-6)
    h1 = _harmonic(med, pre, m, 10., None, 1., aregs)
    h2 = _harmonic(med, pre, m, 10., None, 1., aregs, sigma_a=st['sigma_a'], root_bracket=wide)
    np.testing.assert_allclose(h2[2], h1[2], rtol=1e-6)


@pytest.mark.parametrize('name, L, tau, r', [('shipped', 100., 8., 1.),
                                             ('shipped', 166., None, 1.)])
def test_harmonic_reference_steady_check_solves_at_the_multiple_shooting_root(
        name, L, tau, r):
    # The harmonic reference checks its own steady state too, at the same
    # root as the static reference (REV-b3a9906-01): on the default path and
    # with the static reference's root_bracket, its steady estimate is the
    # static reference's bitwise; with a supplied scan root and no bracket it
    # is the static reference's check at the scan root. Both slabs have a
    # non-zero check offset (-2.29e-11 and -2.50e-6). Shipped 100 cm, 8 s:
    # 6.115193629252502e-9 root-aware on SkylakeX and Haswell, against
    # 6.0496595233328065e-9 (SkylakeX) / 6.049658274331904e-9 (Haswell) at
    # the scan root.
    med, pre, regs, aregs = _problem(name, L)
    m = mesh.slab_1d(L, 40)
    dec, est_root, st = _static(med, pre, L, tau, r, m, aregs)
    dec0, est_scan, _ = _static(med, pre, L, tau, r, m, aregs, sigma_a=st['sigma_a'])
    assert dec == dec0 == 'A'
    assert flowing._check_factor(st['root_bracket']) != 1.
    assert len(est_root) == len(est_scan) == 1 and est_root != est_scan
    for w in (1., 1e3):
        for kw in ({}, dict(sigma_a=st['sigma_a'], root_bracket=st['root_bracket'])):
            h = _harmonic(med, pre, m, w, tau, r, aregs, **kw)
            assert h[1] == est_root, (w, kw.keys(), h[1], est_root)
        h = _harmonic(med, pre, m, w, tau, r, aregs, sigma_a=st['sigma_a'])
        assert h[1] == est_scan, (w, h[1], est_scan)


# ==========================================================================
# root_bracket refusals
# ==========================================================================

def _shipped100():
    med, pre, regs, aregs = _problem('shipped', 100.)
    m = mesh.slab_1d(100., 40)
    st = flowing.static_reference_cell_averages(med, pre, 100., 8., 1., m)
    return med, pre, m, st


def _both(med, pre, m, **kw):
    """Call both references with the same keywords (shipped 100 cm, 8 s)."""
    yield lambda: flowing.static_reference_cell_averages(med, pre, 100., 8., 1., m, **kw)
    yield lambda: flowing.harmonic_reference_cell_averages(med, pre, m, 1., 8., 1., 1., **kw)


def test_root_bracket_without_sigma_a_refused():
    med, pre, m, st = _shipped100()
    for call in _both(med, pre, m, root_bracket=st['root_bracket']):
        with pytest.raises(ValueError, match=r'root_bracket goes with a supplied sigma_a '
                                             r'\(the critical_sigma_a root it brackets\); '
                                             r'the default path resolves its own root'):
            call()


@pytest.mark.parametrize('bad', [1., (1.,), (1., 1., 1.), ('a', 'b'), (None, 1.), 'xy'],
                         ids=['scalar', 'one', 'three', 'strings', 'none', 'str'])
def test_root_bracket_wrong_shape_refused(bad):
    med, pre, m, st = _shipped100()
    for call in _both(med, pre, m, sigma_a=st['sigma_a'], root_bracket=bad):
        with pytest.raises(ValueError, match=r'root_bracket must be a pair \(lo, hi\) of '
                                             r'common sigma_a factors, as '
                                             r'static_reference_cell_averages returns it'):
            call()


@pytest.mark.parametrize('bad', [(.99, 1.), (1., 1.01), (1.-1.1e-5, 1.), (1., 1.+1.1e-5),
                                 (1.+1e-6, 1.-1e-6), (float('nan'), 1.), (1., float('inf'))],
                         ids=['lo-far', 'hi-far', 'lo-just', 'hi-just', 'reversed', 'nan',
                              'inf'])
def test_root_bracket_outside_the_window_refused(bad):
    med, pre, m, st = _shipped100()
    for call in _both(med, pre, m, sigma_a=st['sigma_a'], root_bracket=bad):
        with pytest.raises(ValueError, match=r'root_bracket \(lo, hi\) must satisfy '
                                             r'1 - 1e-05 <= lo <= hi <= 1 \+ 1e-05 '
                                             r'\(factors of the supplied sigma_a\)'):
            call()


def test_root_bracket_at_the_window_edges_accepted():
    med, pre, m, st = _shipped100()
    for call in _both(med, pre, m, sigma_a=st['sigma_a'], root_bracket=(1.-1e-5, 1.+1e-5)):
        call()


@pytest.mark.parametrize('bad', [(1.+1e-6, 1.+2e-6), (1.-2e-6, 1.-1e-6), (1., 1.)],
                         ids=['above', 'below', 'point'])
def test_root_bracket_without_a_sign_change_refused(bad):
    # The shipped 100 cm root lies 2.3e-11 below the scan root (bracket
    # (1 - 2.3e-11) +- 7e-14): none of these intervals contains it.
    med, pre, m, st = _shipped100()
    lo, hi = st['root_bracket']
    assert not (bad[0] <= lo and hi <= bad[1])
    for call in _both(med, pre, m, sigma_a=st['sigma_a'], root_bracket=bad):
        with pytest.raises(ValueError, match=r'root_bracket does not bracket a sign change '
                                             r'of the det of the multiple-shooting steady '
                                             r'system at the supplied sigma_a: pass the '
                                             r'root_bracket that '
                                             r'static_reference_cell_averages returned '
                                             r'with that sigma_a'):
            call()


def test_root_not_computable_refused_as_undetermined(monkeypatch):
    # the multiple-shooting det cannot be computed (_ms_layout gives up): the
    # root bracket cannot be resolved, refused like an infinite estimate
    med, pre, m, st = _shipped100()
    monkeypatch.setattr(flowing, '_MS_MAX_SEGS', 1)
    for call in _both(med, pre, m, sigma_a=st['sigma_a'], root_bracket=st['root_bracket']):
        with pytest.raises(ValueError, match=r'steady null state is numerically '
                                             r'undetermined'):
            call()


# A judged root of the scan that it refuses (record set sixB, 180 cm, open
# inlet; P2 record val_steady): 1.094e-5 above the decimal root, outside the
# window sigma_a*(1 -+ 1e-5). The single-shooting det sign passes it as
# critical (biased there); the multiple-shooting det has no sign change in
# the window, so the root is not confirmed. Measured with the root moved by
# -3..3 ulps, on SkylakeX and Haswell: refused as not confirmed every time.
_SIXB180 = 1.032510387903713


@pytest.mark.parametrize('k', [-3, -1, 0, 1, 3])
def test_default_path_root_not_confirmed_refused(monkeypatch, k):
    med, pre, regs, aregs = _problem('sixB', 180.)
    f = _ulps(_SIXB180, k)
    sa = np.asarray(med['sigma_a'])*f
    monkeypatch.setattr(flowing, 'critical_sigma_a', lambda *a, **kw: (f, sa))
    m = mesh.slab_1d(180., 40)
    msg = (r'the critical_sigma_a scan root is not confirmed by the multiple-shooting '
           r'steady system: its det \(mathematically the single-shooting det, computed '
           r'without the exp\(kappa\*L\) roundoff growth\) has no sign change for '
           r'sigma_a\*\(1 \+- 1e-05\) about the scan root, so the root is not resolved '
           r'within that window at L = 180 cm')
    with pytest.raises(ValueError, match=msg):
        flowing.static_reference_cell_averages(med, pre, 180., None, 1., m)
    with pytest.raises(ValueError, match=msg):
        flowing.harmonic_reference_cell_averages(med, pre, m, 1., None, 1., 1.)
    # the same root supplied with the whole window as its bracket
    with pytest.raises(ValueError, match=r'root_bracket does not bracket a sign change'):
        flowing.static_reference_cell_averages(med, pre, 180., None, 1., m, sigma_a=sa,
                                               root_bracket=(1.-1e-5, 1.+1e-5))
    if k == 0:
        # the refusal is right: the exact root lies outside the window
        truth = exact.slab_critical_scale(regs, pre, None, 1., f, prec=60)
        assert Decimal(f)/truth-1 > Decimal('1e-5')


_NOT_CONFIRMED = 'scan root is not confirmed by the multiple-shooting steady system'
_NOT_CRITICAL = 'the critical_sigma_a root fails the criticality check'


def test_scan_root_beyond_the_window_refused_three_region_slab():
    # Beyond the P2 sets the scan itself returns a root more than _CRIT_RTOL
    # from the exact root: the three-region slab (fuel | absorber | zone-B
    # fuel), 152 cm, open inlet, 40 cells. At the exact doubles (SkylakeX,
    # Haswell, Zen) the scan returns 1.1852538632558933, 2.265e-5 below the
    # decimal root; efb3c64 (the check at the scan root) accepted that state
    # (estimate 8.86e-4, true per-group error 6.88e-4); the root-aware
    # references refuse it as not confirmed: the window sigma_a*(1 -+ 1e-5)
    # holds no root, the criticality contract. Not robust as a decision
    # (measured on sigma_a and D moved by -3..3 ulps and the four OpenBLAS
    # kernels): the scan refuses most variants itself (on SandyBridge the
    # exact doubles too), and the roots it does return lie 1.27e-5 to
    # 3.1e-5 off and are refused as not confirmed or by the single-shooting
    # criticality check. So the implication is gated: whenever the scan
    # returns a root here, it lies outside the window and the default path
    # refuses it with one of those two messages, never accepting.
    L, n = 152., 40
    m = mesh.slab_1d(L, n)
    returned = []
    # variants whose scan returns a root on SkylakeX, Haswell and Zen (on
    # SandyBridge the scan refuses all five: skipped there; its only returned
    # variant, D -2, is refused as not confirmed, 3.1e-5 off, but its scan
    # refusals on the other kernels cost ~10 s)
    for key, k in [(None, 0), ('sigma_a', -1), ('sigma_a', 1), ('sigma_a', 2), ('D', 2)]:
        med, pre, regs, aregs = _problem('three', L, key, k)
        with _Spy('critical_sigma_a') as scan:
            dec, est, st = _static(med, pre, L, None, 1., m, aregs)
        assert dec != 'A', (key, k)
        if not scan.values:                 # the scan refused the root itself
            continue
        f = scan.values[0][0]
        truth = exact.slab_critical_scale(regs, pre, None, 1., f, prec=60)
        offset = Decimal(f)/truth-1
        assert abs(offset) > Decimal('1e-5'), (key, k, float(offset))
        assert _NOT_CONFIRMED in dec or _NOT_CRITICAL in dec, (key, k, dec[:100])
        returned.append((key, k, float(offset), _NOT_CONFIRMED in dec))
        if key is None and _NOT_CONFIRMED in dec:
            h = _harmonic(med, pre, m, 1., None, 1., aregs)
            assert _NOT_CONFIRMED in h[0]
            # the check at the scan root accepts an accurate state there: a
            # refusal by the criticality contract, not by determinacy
            dec0, est0, st0 = _static(med, pre, L, None, 1., m, aregs,
                                      sigma_a=scan.values[0][1])
            fund = exact.slab_fundamental(regs, pre, None, 1., f)
            true = _steady_true(st0['phi0'], exact.slab_steady_cells(fund, n))
            assert dec0 == 'A' and est0[0] <= TOL and true <= TOL, (est0, true)
    if not returned:
        pytest.skip('the scan refuses every variant of this slab on this kernel')


# ==========================================================================
# the P2 counterexamples: the criterion, robustly; decisions at exact doubles
# ==========================================================================

_P2 = [('shipped', 166., None, 1., 40, 10.), ('shipped', 162., 8., 1., 120, .1),
       ('zoneB', 132., None, 1., 40, 1.), ('zoneB', 132., None, 1., 40, 10.),
       ('shipped', 166., 20., .9, 40, 10.)]
_P2_IDS = [f'{c[0]}-L{c[1]:g}-{c[2]}-{c[3]}-n{c[4]}-w{c[5]:g}' for c in _P2]
# sigma_a and D of every region moved by these ulps, plus the exact doubles
# (the offline study: -3..3 on both kernels)
_VARIANTS = [(None, 0)]+[(key, k) for key in ('sigma_a', 'D') for k in (-3, -1, 1, 3)]


@functools.lru_cache(maxsize=None)
def _p2_records(cfg) -> list[dict]:
    name, L, tau, r, n, w = cfg
    t = np.asarray(exact.slab_harmonic_cells(_fundamental(name, L, tau, r), n, w))
    m = mesh.slab_1d(L, n)
    out = []
    for key, k in _VARIANTS:
        med, pre, _, aregs = _problem(name, L, key, k)
        with _Spy('critical_sigma_a') as scan:
            new = _harmonic(med, pre, m, w, tau, r, aregs)
        if not scan.values:                 # the scan refused (unchanged by P3)
            assert new[0] != 'A'
            out.append(dict(variant=(key, k), scan=new[0]))
            continue
        sa = scan.values[0][1]
        with _Lifted():                     # the check at the scan root itself
            old = _harmonic(med, pre, m, w, tau, r, aregs, sigma_a=sa)
        a = old[-1]
        out.append(dict(variant=(key, k), new=new, old=old, true=_harm_true(a, t),
                        same=new[-1] is None or np.array_equal(new[-1], a)))
    return out


@pytest.mark.parametrize('cfg', _P2, ids=_P2_IDS)
def test_p2_counterexample_criterion_holds_under_ulps(cfg):
    # A variant whose scan refuses its root has no response to judge (the
    # scan is unchanged by P3; measured on SandyBridge only, 166 cm open).
    judged = [rec for rec in _p2_records(cfg) if 'scan' not in rec]
    assert len(judged) >= 6, [rec['variant'] for rec in _p2_records(cfg)]
    for rec in judged:
        lab = (cfg, rec['variant'], rec['true'])
        dec, est_steady, est_harm, a = rec['new']
        assert est_steady and est_steady[0] <= TOL, lab        # the steady state passes
        assert len(est_harm) == 1, lab
        ratio = est_harm[0]/rec['true']
        # the root-aware estimate is 1.25 x the true per-group error
        # (measured 1.25000 on all 65 variants, SkylakeX and Haswell)
        assert 1.24 <= ratio <= 1.26, (lab, ratio)
        if dec == 'A':
            assert rec['same'], lab                            # the response returned
            assert rec['true'] <= TOL, lab
        else:
            assert 'harmonic response at omega' in dec, (lab, dec[:80])
            assert rec['true'] > TOL/MARGIN, lab


def test_check_at_the_scan_root_violates_the_criterion_on_these_variants():
    # The P2 finding, as a property of the variant set (not of one double):
    # the check solved at the scan root itself accepts responses wrong by
    # more than 1e-3 or refuses accurate ones outside the margin.
    bad = []
    for cfg in _P2:
        for rec in _p2_records(cfg):
            if 'scan' in rec:
                continue
            old_ok = all(e <= TOL for e in rec['old'][1]+rec['old'][2])
            if (old_ok and rec['true'] > TOL) or (not old_ok and rec['true'] <= TOL/MARGIN):
                bad.append((cfg, rec['variant']))
    assert len(bad) >= 5, bad


# Exact-double regression pins (documented: decisions at these doubles flip
# with one ulp, see the module docstring; the four OpenBLAS kernels agree).
_PINS = [(_P2[0], False), (_P2[2], False), (_P2[3], False), (_P2[4], True)]


@pytest.mark.parametrize('cfg, accepted', _PINS, ids=[_P2_IDS[i] for i in (0, 2, 3, 4)])
def test_p2_counterexample_decisions_at_the_exact_doubles(cfg, accepted):
    rec = _p2_records(cfg)[0]
    assert rec['variant'] == (None, 0) and 'scan' not in rec, rec
    assert (rec['new'][0] == 'A') == accepted, rec['new'][0][:120]
    if not accepted:
        # the refusal names the root offset it includes
        assert re.search(r'the multiple-shooting solve is at that system\'s own '
                         r'criticality root, which lies [0-9.e+-]+ \(relative\) from the '
                         r'critical_sigma_a scan root', rec['new'][0])
    if cfg == _P2[0]:
        # shipped 166 cm, open, 10 rad/s: the check at the scan root accepted
        # a response wrong by 1.34e-3 to 1.37e-3 (per kernel)
        assert all(e <= TOL for e in rec['old'][1]+rec['old'][2])
        assert rec['true'] > TOL


# ==========================================================================
# steady: the root-aware estimate tracks the state's error at the scan root
# ==========================================================================

_STEADY = [('shipped', 166., None, 1., 40), ('shipped', 166., 20., 1., 40),
           ('shipped', 168., None, 1., 40), ('zoneB', 132., None, 1., 40)]


@pytest.mark.parametrize('name, L, tau, r, n', _STEADY,
                         ids=[f'{c[0]}-L{c[1]:g}-{c[2]}-{c[3]}' for c in _STEADY])
def test_steady_root_aware_estimate_tracks_true_error(name, L, tau, r, n):
    # Default path, exact doubles and sigma_a / D moved by -+3 ulps (the
    # offline study, -3..3 on 7 sets and both kernels: ratio 1.248-1.250,
    # every state accepted, the largest true error 6.3e-4).
    t = exact.slab_steady_cells(_fundamental(name, L, tau, r), n)
    m = mesh.slab_1d(L, n)
    judged = 0
    for key, k in [(None, 0), ('sigma_a', -3), ('sigma_a', 3), ('D', -3), ('D', 3)]:
        med, pre, _, aregs = _problem(name, L, key, k)
        with _Spy('critical_sigma_a') as scan:
            dec, est, st = _static(med, pre, L, tau, r, m, aregs)
        if not scan.values:                 # the scan refused (SandyBridge, 168 cm)
            assert dec != 'A' and not est
            continue
        judged += 1
        assert len(est) == 1
        if dec != 'A':
            with _Lifted():                 # the state at the same scan root
                st = flowing.static_reference_cell_averages(
                    med, pre, L, tau, r, m, regions=aregs, sigma_a=scan.values[0][1])
        true = _steady_true(st['phi0'], t)
        assert 1.2 <= est[0]/true <= 1.26, ((key, k), est[0], true)
        assert (dec == 'A') == (est[0] <= TOL)
        if dec == 'A':
            assert true <= TOL
        else:
            assert true > TOL/MARGIN
    assert judged >= 3


# ==========================================================================
# run_case passes the static reference's bracket to the harmonic sweep
# ==========================================================================

def test_run_case_passes_the_static_root_bracket(monkeypatch):
    calls, statics, harm_est = [], [], []
    orig_h = flowing.harmonic_reference_cell_averages
    orig_s = flowing.static_reference_cell_averages
    orig_e = flowing._harmonic_error

    def static(*a, **k):
        v = orig_s(*a, **k)
        statics.append((k, v))
        return v

    def harmonic(*a, **k):
        calls.append(k)
        return orig_h(*a, **k)

    def herr(*a, **k):
        v = orig_e(*a, **k)
        harm_est.append(v)
        return v
    monkeypatch.setattr(flowing, 'static_reference_cell_averages', static)
    monkeypatch.setattr(flowing, 'harmonic_reference_cell_averages', harmonic)
    monkeypatch.setattr(flowing, '_harmonic_error', herr)
    res = run_case.run(REPO_ROOT/'configs'/'cases'/'t1_flowing_slab_2g.yaml')
    assert len(statics) == 1 and 'sigma_a' not in statics[0][0]     # default path
    st = statics[0][1]
    rb = st['root_bracket']
    assert isinstance(rb, tuple) and rb[1]-rb[0] < 1e-13
    offset = flowing._check_factor(rb)-1.
    assert offset != 0.                 # 2.3e-11 on the shipped case (SkylakeX, Haswell)
    assert len(calls) == res['omega'].size == len(harm_est) == 41
    for k in calls:
        assert k['root_bracket'] == rb
        assert np.array_equal(np.asarray(k['sigma_a']), np.asarray(st['sigma_a']))
    assert max(harm_est) < 1e-6
    # the sweep's estimates are the root-aware ones, not the scan root's
    m = mesh.slab_1d(100., res['mesh'].n_cells)
    med, pre = FUEL, PRE
    for i in (0, 20, 40):
        w = float(res['omega'][i])
        with_rb = _harmonic(med, pre, m, w, 8., 1., None, sigma_a=st['sigma_a'],
                            root_bracket=rb)
        without = _harmonic(med, pre, m, w, 8., 1., None, sigma_a=st['sigma_a'])
        assert with_rb[2] == [harm_est[i]] != without[2]


# ==========================================================================
# 1-G and short 2-G checks bitwise today's (efb3c64)
# ==========================================================================
#
# When the scan root lies in the multiple-shooting bracket (check factor 1)
# the check is the one at the scan root: estimates bitwise equal to the
# parent commit efb3c64; returned states, responses and the shipped 2-G case
# arrays bitwise equal everywhere (decisions unchanged), the estimates of the
# shipped 100 cm 2-G slab moved (its scan root is 2.3e-11 from the bracket).
# Run from `git archive efb3c64 src configs` (skipped where the commit is not
# available, e.g. CI's shallow checkout), one BLAS thread in both runs.

_BASE = 'efb3c64'
_DUMP = r'''
import json, sys
from pathlib import Path
import numpy as np
from msrnoise import flowing, mesh
from msrnoise.workflows import run_case
root, dest = Path(sys.argv[1]), Path(sys.argv[2])
est = {'steady': [], 'harm': []}
oc, oh = flowing._cell_average_error, flowing._harmonic_error
def wc(*a, **k):
    v = oc(*a, **k); est['steady'].append(v); return v
def wh(*a, **k):
    v = oh(*a, **k); est['harm'].append(v); return v
flowing._cell_average_error, flowing._harmonic_error = wc, wh
v2 = [1.8e7, 4e5]
fuel = dict(D=[1.45, .85], v=v2, sigma_a=[2e-3, 1.73e-2], nu_sigma_f=[1e-3, 2.02e-2], u=20.,
            scatter=[[0., 0.], [8.3e-3, 0.]], chi_prompt=[1., 0.])
pre = [dict(beta=[6.4e-3, 6.4e-3], chi=[1., 0.], **{'lambda': .0784})]
zoneb = dict(D=[1.5, .6], v=v2, sigma_a=[4e-3, 3e-2], nu_sigma_f=[8e-3, 1.6e-2], u=20.,
             scatter=[[0., 3e-4], [5e-3, 0.]], chi_prompt=[1., 0.])
refl = dict(D=[1.3, .9], v=v2, sigma_a=[0., 4e-4], nu_sigma_f=[0., 0.], u=20.,
            scatter=[[0., 0.], [8.3e-3, 0.]], chi_prompt=[1., 0.])
six = [dict(beta=[b, .5*b], chi=c, **{'lambda': lam}) for b, lam, c in zip(
    (2.15e-4, 1.424e-3, 1.274e-3, 2.568e-3, 7.48e-4, 2.73e-4),
    (.0124, .0305, .111, .301, 1.14, 3.01),
    ([.95, .05], [.97, .03], [.9, .1], [.99, .01], [.85, .15], [.92, .08]))]
one = dict(D=1., v=2.2e5, sigma_a=.01, nu_sigma_f=.01, u=20.)
pre1 = [{'beta': .0064, 'lambda': .0784}]
def regs(L, frac, b):
    return [dict(x0=0., x1=frac*L, medium=fuel), dict(x0=frac*L, x1=L, medium=b)]
cases = []
for L, tau, r in ((300., 8., 1.), (600., None, 1.), (100., 20., .9)):
    cases.append(('one-%g-%s-%g' % (L, tau, r), one, pre1, L, tau, r, None, 40, (.1, 10., 100.)))
for tau, r in ((None, 1.), (8., 1.), (20., .9)):
    cases.append(('shipped-30-%s-%g' % (tau, r), fuel, pre, 30., tau, r, None, 30, (1., 100.)))
cases.append(('zoneB-30', fuel, pre, 30., None, 1., regs(30., .4, zoneb), 30, (1., 100.)))
cases.append(('refl-40', fuel, pre, 40., 20., .9, regs(40., .6, refl), 40, (1., 100.)))
cases.append(('sixB-30', dict(fuel, u=30.), six, 30., 8., 1., None, 30, (1., 100.)))
cases.append(('shipped-100', fuel, pre, 100., 8., 1., None, 40, (.1, 1e3)))
out, offsets = {}, {}
for tag, med, p, L, tau, r, rg, n, ws in cases:
    m = mesh.slab_1d(L, n)
    est['steady'].clear(); est['harm'].clear()
    st = flowing.static_reference_cell_averages(med, p, L, tau, r, m, regions=rg)
    out[tag+'/phi0'] = np.asarray(st['phi0'])
    out[tag+'/C0'] = np.asarray(st['C0'])
    out[tag+'/coef'] = np.asarray(st['coefficient'])
    out[tag+'/sigma_a'] = np.asarray(st['sigma_a'])
    out[tag+'/est_static'] = np.array(est['steady'])
    if st.get('root_bracket') is not None:
        offsets[tag] = flowing._check_factor(st['root_bracket'])-1.
    for w in ws:
        est['steady'].clear(); est['harm'].clear()
        out[tag+'/harm/%g' % w] = np.asarray(flowing.harmonic_reference_cell_averages(
            med, p, m, w, tau, r, 1., regions=rg))
        out[tag+'/est_harm/%g' % w] = np.array(est['steady']+est['harm'])
r = run_case.run(root/'configs'/'cases'/'t1_flowing_slab_2g.yaml')
run_case.write_outputs(r, dest/'case2g')
with np.load(dest/'case2g'/'transfer_function.npz') as z:
    for k in z.files:
        if k != 'source_sha256':
            out['case2g/'+k] = z[k]
np.savez(dest/'dump.npz', **out)
(dest/'offsets.json').write_text(json.dumps(offsets))
print(hasattr(flowing, '_ms_root'))
print(flowing.__file__)
'''


def _git_env():
    """os.environ without any GIT_* key, for the git processes started here:
    an inherited GIT_DIR must not make them read another repository
    (TASK-20261007-03 item 1)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _base_archive() -> bytes | None:
    """efb3c64's src/ and configs/ as a tar stream, or None when it cannot
    be had (no git, not a git work tree, the commit absent, a git failure)."""
    if shutil.which('git') is None:
        return None
    try:
        top = subprocess.run(['git', '-C', str(REPO_ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, check=True, text=True,
                             timeout=60, env=_git_env()).stdout.strip()
        subprocess.run(['git', '-C', top, 'cat-file', '-e', f'{_BASE}^{{commit}}'],
                       capture_output=True, check=True, timeout=60, env=_git_env())
        return subprocess.run(['git', '-C', top, 'archive', _BASE, 'src', 'configs'],
                              capture_output=True, check=True, timeout=300,
                              env=_git_env()).stdout
    except (OSError, subprocess.SubprocessError):
        return None


@pytest.mark.skipif(shutil.which('git') is None, reason='git not available')
def test_checks_bitwise_equal_to_parent_commit_where_the_bracket_holds_the_scan_root(tmp_path):
    arch = _base_archive()
    if arch is None:
        pytest.skip(f'base commit {_BASE} not available (no git work tree, shallow '
                    'checkout, or a git failure)')
    base = tmp_path/'base'
    base.mkdir()
    subprocess.run(['tar', '-x', '-C', str(base)], input=arch, check=True)
    src_now = Path(flowing.__file__).parents[1]
    procs = {}
    for tag, src, root in (('base', base/'src', base), ('now', src_now, REPO_ROOT)):
        dest = tmp_path/f'out-{tag}'
        dest.mkdir()
        env = dict(os.environ, PYTHONPATH=str(src), TMPDIR=str(tmp_path),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        procs[tag] = subprocess.Popen([sys.executable, '-c', _DUMP, str(root), str(dest)],
                                      env=env, cwd=str(tmp_path),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    lines = {}
    for tag, p in procs.items():
        out, err = p.communicate(timeout=900)
        assert p.returncode == 0, (tag, err.decode()[-2000:])
        lines[tag] = out.decode().split()
        src = base/'src' if tag == 'base' else src_now
        assert Path(lines[tag][-1]).resolve().is_relative_to(src.resolve()), tag
    # control: the base export predates the root-aware check
    assert lines['base'][-2] == 'False' and lines['now'][-2] == 'True'
    import json
    offsets = json.loads((tmp_path/'out-now'/'offsets.json').read_text())
    exact_tags = [t for t in offsets if not t.startswith('shipped-100')]
    assert len(exact_tags) == 9 and all(offsets[t] == 0. for t in exact_tags), offsets
    assert offsets['shipped-100'] != 0.
    with np.load(tmp_path/'out-base'/'dump.npz') as zb, \
            np.load(tmp_path/'out-now'/'dump.npz') as zn:
        assert sorted(zb.files) == sorted(zn.files)
        n_est = 0
        for k in zb.files:
            a, b = zb[k], zn[k]
            assert a.dtype == b.dtype and a.shape == b.shape, k
            if '/est_' in k and k.startswith('shipped-100'):
                assert np.all(a <= 1e-6) and np.all(b <= 1e-6), k
                continue
            assert a.tobytes() == b.tobytes(), k
            n_est += '/est_' in k
        assert n_est == 9+3*3+6*2         # static + per-omega estimates, exact tags
        moved = [k for k in zb.files if k.startswith('shipped-100/est_')
                 and zb[k].tobytes() != zn[k].tobytes()]
        assert moved                      # checked at the multiple-shooting root now
