"""TASK-20261011-01 H1b (REV-ab2cb97-01): the transport tail-bound constant of
``analytical.slab_series_tail_bound``.

Expected behaviour restated from the card's H1b section (the fix, Reference
and sets, A1-A5), never read from the implementer's notes or drivers:

* The bound of every (dest, born) element is
  ``4 g (L/pi)^3 nu_sigma_f / (L h_b N^2)`` (h_b the born bin's width), with
  g taken over the geometric grid n = N + 1 .. 2^60.75 (N + 1) in quarter
  octaves (``np.unique(np.round((N + 1) * 2.0 ** np.arange(0, 61, 0.25)))``,
  unchanged by the fix).
* Transport: g = 1.01 x max(M, pi/2). M is the grid maximum of |G_n| B_n
  computed accurately (a = arctan(z)/z formed directly for |z| >= 0.5,
  z = B/Sigma, Sigma = Sigma_t + s/v; the Taylor form of 1 - a below), and
  pi/2 is the exact limit of |G_n| B_n as B_n -> infinity (Re Sigma > 0).
  slab_mode_green's values are not the rule: its a = 1 - (1 - a) carries an
  absolute error of about eps, so near the grid's top (z up to ~1e24) its
  |G| B was garbage or 0 and the bound up to 1.98x loose (still an upper
  bound). Diffusion: unchanged bit for bit (1.01 x the grid maximum of
  slab_mode_green, no limit term; its limit is 0).
* The refusals stay: the material, edges and n_terms checks and
  slab_mode_green's (s finite, the model name, D only with diffusion).

The reference r(n) = |G_n| B_n of the transport model is computed here in
decimal arithmetic at 60 significant digits: B_n = n pi / L with pi from
Machin's formula at that precision, the material values and s as their exact
doubles, the complex arctan of the right half plane from real arctans
(halving reduction, Taylor series) and one logarithm. It never calls numpy's
arctan. (Scratch cross-check, not of record: mpmath at 70 digits agrees to
3.2e-49 on 5040 points of these materials, z from 3e-9 to 1e25.) sup_ref is
the maximum of r over n = N + 1 .. N + 400, over n = round((N + 1)
2^(k/16)), k = 0..1024, and over the 201 rounded points between the
neighbours of an interior argmax, together with the limit pi/2; it lies at
n = N + 1 ('first'), at the limit ('limit') or inside ('interior').

* T-H1b-1 (A1-A3) on 16 sets of the card's H1b-S and one constructed set:
  the verifier's four rows (h2; L 100 with N 16, 64, 4096; L 300 with N 64;
  s 0), V8 (msr_1g_baseline, L 100, N 2^20, s 0) and its L 20 twin (where
  the capped-grid alternative M-H1b-6 gives 1.010021), the worst interior
  set (h2, L 100, N 1, s 1e4 i), the interior set (h2, L 300, N 1, s 1e4 i)
  whose maximum n = 27 lies on the quarter-octave grid but not on a
  half-octave one, so that it pins the grid's spacing (a half-octave grid
  gives g/sup_ref = 0.9944 there; REV-c8869d3-02), limit sets (pure
  absorber, L 20, N 64, s 0; L 300, N 2^17, s 50; weak scatter at s 300 i
  and 5e4 e^(0.6 i)), the thick set (Sigma_t 10, Sigma_a 1e-5, L 300,
  N 1, s 0: |z| < 0.5 at the grid's start), complex s (1e3 i, 5e4 e^(0.6 i)), and the constructed
  opaque absorber (Sigma_t = Sigma_a = 1e6 /cm, L 1e5 cm, N 1, s 0), where
  |G| B = arctan(z) still lies 5.2e-9 (relative) below pi/2 at the grid's
  top, so the limit term decides g there (it is not equivalent to drop it in general;
  on H1b-S it is). A1: the helper's |G_n| B_n on every grid point within
  1e-13 of r(n) (measured 1.702e-15 at most). A2: g >= sup_ref, g read back from
  the returned matrix (g = bound[d, b] L h_b 2 N^2 / (8 (L/pi)^3
  nu_sigma_f), equal over the elements to 1e-13). A3: 1 <= g/sup_ref <=
  1.01 (1 + 1e-12), and g/sup_ref = 1.01 to 1e-12 where sup_ref lies at
  n = N + 1 or at the limit; the location is pinned per set.
* T-H1b-2: the returned matrix equals the formula with g = 1.01 x max(the
  reference's grid maximum, pi/2), non-uniform bins, rtol 1e-12, on the
  same sets.
* T-H1b-3 (A4): |P(N) - P(2^17)| <= bound elementwise for the transport
  model on the non-uniform bins EDGES_NU (L 100), N = 2^9..2^11, s 0, 1e3 i
  and 5e4 e^(0.6 i), two materials; the largest tail/bound is >= 0.05 (the
  card) and >= 0.2 (measured 0.248-0.251 at 7560c60; the base's
  slab_mode_green rule gave 0.130-0.148).
* T-H1b-4 (A5, git history: skipped without the base commit a6c629c):
  against the base module, bitwise on every H1b-S set, the diffusion bound
  (D = 1/(3 Sigma_t) by default and explicitly, D = 1.3 cm) and
  slab_mode_green (both models, derivatives 0-2) on the set's grid.
* T-H1b-5: the bound's refusals, transport included (s = nan or inf, an
  unknown model name, D given with transport; M-H1b-15).

Opt-in: MSRNOISE_H1B_ALL_SETS=1 runs T-H1b-1 and T-H1b-2 on all 448 H1b-S
sets (about 70 s on owl): A1 2.6e-15 (2.627e-15), A2 no failure, A3
1.0019935 to 1.0100000000000027 (190 sets at n = N + 1, 216 at the limit,
42 inside). The top lies on (msr_1g_baseline, L 300, N 16, s 1e3 i); its
last digits are rounding in the bound's formula and the read-back, so they
depend on the nu_sigma_f the bound is formed and read back with, not on the
bins: MATS's 1.0e-2 gives ...27 with EDGES_NU, one bin or four uniform
bins, and 1.25e-2 or 0.0137 gives 1.0100000000000022 with each of them.
"""
from __future__ import annotations

import decimal
import functools
import importlib.util
import math
import os
import subprocess
import sys
from decimal import Decimal as Dec
from pathlib import Path

import numpy as np
import pytest

from msrnoise import analytical as A

ROOT = Path(__file__).resolve().parents[1]
BASE = 'a6c629c'          # the branch commit before H1b (H2's last)

# ---------------------------------------------------------------- reference

PREC = 60
_CTX = decimal.Context(prec=PREC, rounding=decimal.ROUND_HALF_EVEN, Emax=10 ** 6,
                       Emin=-10 ** 6)


def _atan_series(t):
    """arctan(t) by its Taylor series (|t| <= 0.2), to the context's precision."""
    eps = Dec(10) ** -(PREC + 8)
    t2 = t * t
    term, acc, k = t, t, 1
    while True:
        term = -term * t2
        k += 2
        d = term / k
        if abs(d) <= eps * abs(acc):
            return acc
        acc += d


with decimal.localcontext(_CTX):
    PI = 16 * _atan_series(Dec(1) / 5) - 4 * _atan_series(Dec(1) / 239)   # Machin
    HALF_PI = PI / 2


def _atan(t):
    """Real arctan(t): 1/t above 1, then halving t -> t/(1 + sqrt(1 + t^2))
    down to 1/32, then the series."""
    if t == 0:
        return Dec(0)
    sign = 1 if t > 0 else -1
    t = abs(t)
    inv = t > 1
    if inv:
        t = 1 / t
    m = 0
    while t > Dec(1) / 32:
        t = t / (1 + (1 + t * t).sqrt())
        m += 1
    r = _atan_series(t) * (2 ** m)
    return sign * (HALF_PI - r if inv else r)


def _catan(x, y):
    """Principal arctan(x + i y) for x > 0: Re = (Arg(1 + iz) - Arg(1 - iz))/2
    = (pi - atan((1 - y)/x) - atan((1 + y)/x))/2 and
    Im = ln(|1 - iz|^2/|1 + iz|^2)/4."""
    assert x > 0
    re = (PI - _atan((1 - y) / x) - _atan((1 + y) / x)) / 2
    im = (((1 + y) ** 2 + x * x) / ((1 - y) ** 2 + x * x)).ln() / 4
    return re, im


def _cdiv(ar, ai, br, bi):
    d = br * br + bi * bi
    return (ar * br + ai * bi) / d, (ai * br - ar * bi) / d


def r_ref(n, L, s, sigma_t, sigma_a, v) -> Dec:
    """|G_n| B_n of the transport plane-wave response, B_n = n pi/L,
    G = a/(Sigma_a + s/v + Sigma_s (1 - a)), a = arctan(z)/z, z = B/Sigma,
    Sigma = Sigma_t + s/v, Sigma_s = Sigma_t - Sigma_a; 60 digits, every
    input its exact double."""
    with decimal.localcontext(_CTX):
        st, sa, vv, LL = Dec(sigma_t), Dec(sigma_a), Dec(v), Dec(L)
        s = complex(s)
        sr, si = Dec(s.real) / vv, Dec(s.imag) / vv
        B = Dec(int(n)) * PI / LL
        zr, zi = _cdiv(B, Dec(0), st + sr, si)
        tr, ti = _catan(zr, zi)
        ar, ai = _cdiv(tr, ti, zr, zi)
        ss = st - sa
        gr, gi = _cdiv(ar, ai, sa + sr + ss * (1 - ar), si - ss * ai)
        return (gr * gr + gi * gi).sqrt() * B


# ---------------------------------------------------------------- sets

# name: (sigma_t, sigma_a, v, nu_sigma_f) as the card lists them (h2: the
# B53 test's Sigma_t = 1/(3 x 0.8)); nu_sigma_f enters the bound linearly
MATS = {'msr_1g_baseline': (1.0 / 3.0, 1.0e-2, 2.2e+5, 1.0e-2),
        'h2': (1.0 / (3.0 * 0.8), 1.2e-2, 2.0e+5, 1.25e-2),
        'weak_scatter': (1.0, 0.8, 2.2e+5, 1.25e-2),
        'pure_absorber': (0.5, 0.5, 2.2e+5, 1.25e-2),
        'thick_1e-5': (10.0, 1.0e-5, 2.2e+5, 1.25e-2),
        'thick_1e-3': (10.0, 1.0e-3, 2.2e+5, 1.25e-2),
        # constructed, not H1b-S: |G| B = arctan(B/Sigma) rises to pi/2 so
        # slowly that the grid's top is still 5.3e-9 below it
        'opaque_absorber': (1.0e+6, 1.0e+6, 2.2e+5, 1.0)}
S5 = 5.0e+4 * np.exp(0.6j)                      # 5e4 e^(0.6 i)
H1B_LS, H1B_NS = (20.0, 100.0, 300.0), (1, 16, 64, 4096, 2 ** 17, 2 ** 20)
H1B_SS = (0.0, 50.0, 300j, 1e3j, 1e4j, S5)
H1B_S = ([(m, L, N, s) for m in ('msr_1g_baseline', 'h2', 'weak_scatter', 'pure_absorber')
          for L in H1B_LS for N in H1B_NS for s in H1B_SS]
         + [(m, L, N, s) for m in ('thick_1e-5', 'thick_1e-3') for L in (100.0, 300.0)
            for N in (1, 16) for s in (0.0, 1e3j)])

# (material, L, N, s): where sup_ref lies (pinned)
CI_SETS = {('h2', 100.0, 16, 0.0): 'first',                  # the verifier's rows
           ('h2', 100.0, 64, 0.0): 'first',                  # (old rule 1.566 x sup)
           ('h2', 100.0, 4096, 0.0): 'first',
           ('h2', 300.0, 64, 0.0): 'first',
           ('msr_1g_baseline', 100.0, 2 ** 20, 0.0): 'first',    # V8 (p6b-r3)
           ('msr_1g_baseline', 20.0, 2 ** 20, 0.0): 'first',
           ('h2', 100.0, 1, 1e4j): 'interior',               # the worst interior set
           ('h2', 300.0, 1, 1e4j): 'interior',               # argmax n = 27: pins the spacing
           ('h2', 300.0, 16, S5): 'interior',
           ('thick_1e-3', 100.0, 1, 1e3j): 'interior',
           ('pure_absorber', 20.0, 64, 0.0): 'limit',
           ('pure_absorber', 300.0, 2 ** 17, 50.0): 'limit',
           ('weak_scatter', 20.0, 4096, S5): 'limit',
           ('weak_scatter', 100.0, 1, 300j): 'limit',
           ('thick_1e-5', 300.0, 1, 0.0): 'first',           # the thick set
           ('msr_1g_baseline', 100.0, 16, 1e3j): 'first',
           ('opaque_absorber', 1.0e+5, 1, 0.0): 'limit'}     # constructed
EDGES_NU = np.array([0.0, 3.0, 7.5, 9.0, 20.0, 41.0, 42.5, 70.0, 100.0])   # non-uniform


def _sid(key):
    m, L, N, s = key
    return f'{m}-L{L:g}-N{N}-s{complex(s):.4g}'.replace(' ', '')


def _edges(L):
    e = EDGES_NU * L / 100.0
    assert e[-1] == L
    return e


def _code_grid(N):
    """The bound's grid (card: unchanged)."""
    return np.unique(np.round((N + 1) * 2.0 ** np.arange(0, 61, 0.25)))


@functools.lru_cache(maxsize=None)
def _reference(key):
    """sup_ref, where it lies, and r on the bound's grid, for one set."""
    m, L, N, s = key
    st, sa, v, _ = MATS[m]
    rr = {}

    def r(n):
        n = int(n)
        if n not in rr:
            rr[n] = r_ref(n, L, s, st, sa, v)
        return rr[n]

    for n in range(N + 1, N + 401):
        r(n)
    geo = [int(np.round((N + 1) * 2.0 ** (k / 16))) for k in range(1025)]
    for n in geo:
        r(n)
    n_top = max(rr, key=rr.get)
    if n_top > N + 400:
        i = geo.index(n_top)
        lo, hi = geo[max(i - 1, 0)], geo[min(i + 1, 1024)]
        for n in np.round(np.linspace(float(lo), float(hi), 201)):
            r(n)
        n_top = max(rr, key=rr.get)
    if rr[n_top] >= HALF_PI:
        sup, where = rr[n_top], ('first' if n_top == N + 1 else 'interior')
    else:
        sup, where = HALF_PI, 'limit'
    grid = [int(n) for n in _code_grid(N)]
    r_grid = [r(n) for n in grid]
    return {'sup': sup, 'where': where, 'n_top': n_top, 'grid': grid, 'r_grid': r_grid,
            'grid_max': max(r_grid)}


def _bound(key, **kw):
    m, L, N, s = key
    st, sa, v, nsf = MATS[m]
    return A.slab_series_tail_bound(s, _edges(L), sigma_t=st, sigma_a=sa, nu_sigma_f=nsf, v=v,
                                    model='transport', n_terms=N, **kw)


def _formula(g, key):
    m, L, N, _ = key
    nsf = MATS[m][3]
    h = np.diff(_edges(L))
    return np.broadcast_to(4.0 * g * (L / math.pi) ** 3 * nsf / (L * h[None, :] * N ** 2),
                           (h.size, h.size))


def _check_a1_to_a3(key, where_pinned=None):
    m, L, N, s = key
    st, sa, v, nsf = MATS[m]
    ref = _reference(key)
    if where_pinned is not None:
        assert ref['where'] == where_pinned, (ref['where'], ref['n_top'])
    # A1: the helper's |G_n| B_n on every grid point
    grid = _code_grid(N)
    B = grid * np.pi / L
    gb = np.abs(A._transport_green_direct(B, s, sigma_t=st, sigma_a=sa, v=v)) * B
    assert [int(n) for n in grid] == ref['grid']
    with decimal.localcontext(_CTX):
        a1 = max(abs(float(Dec(float(x)) / y - 1)) for x, y in zip(gb, ref['r_grid']))
    assert a1 <= 1e-13, a1
    # g read back from the returned matrix
    bd = _bound(key)
    h = np.diff(_edges(L))
    assert bd.shape == (h.size, h.size)
    gm = bd * L * h[None, :] * 2.0 * N ** 2 / (8.0 * (L / np.pi) ** 3 * nsf)
    assert float(gm.max() / gm.min() - 1.0) <= 1e-13
    g = float(gm.max())
    # A2 validity, A3 tightness
    assert Dec(g) >= ref['sup'], (g, ref['sup'])
    ratio = g / float(ref['sup'])
    assert 1.0 <= ratio <= 1.01 * (1.0 + 1e-12), ratio
    if ref['where'] in ('first', 'limit'):
        assert abs(ratio / 1.01 - 1.0) <= 1e-12, ratio
    return ref, ratio


def _check_formula(key):
    ref = _reference(key)
    g = 1.01 * max(float(ref['grid_max']), float(HALF_PI))
    got = _bound(key)
    want = _formula(g, key)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


# ================================================================ T-H1b-1

@pytest.mark.parametrize('key', list(CI_SETS), ids=[_sid(k) for k in CI_SETS])
def test_t_h1b_1_constant_is_accurate_valid_and_tight(key):
    """A1-A3 on one set (module docstring): the helper's |G_n| B_n within
    1e-13 of the decimal r(n) on every grid point; g >= sup_ref;
    1 <= g/sup_ref <= 1.01 (1 + 1e-12), and = 1.01 to 1e-12 where sup_ref
    lies at n = N + 1 or at the limit (the location pinned per set)."""
    _check_a1_to_a3(key, CI_SETS[key])


def test_t_h1b_1_reference_against_closed_forms():
    """The decimal reference itself. pi against its digits, 4 arctan(1) = pi
    and 6 arctan(1/sqrt 3) = pi (the halving reduction, not Machin's
    combination); the complex arctan against cmath.atan in the right half
    plane (1e-14); the pure absorber at s = 0, where |G| B = arctan(B/Sigma)
    exactly: against math.atan at moderate z (1e-15) and, at n = 2^70, the
    asymptote pi/2 - 1/z + 1/(3 z^3) (1e-50); a scattering material
    against a double-precision direct formula at moderate z (1e-14). The
    V8 set's supremum is r(N + 1) and exceeds pi/2 (scattering:
    r ~ pi/2 + (Sigma_s pi^2/4 - Sigma)/B for real Sigma)."""
    import cmath
    with decimal.localcontext(_CTX):
        digits = Dec('3.14159265358979323846264338327950288419716939937510582097494459')
        assert abs(PI - digits) <= Dec(10) ** -58
        assert abs(4 * _atan(Dec(1)) - PI) <= Dec(10) ** -57
        assert abs(6 * _atan(1 / Dec(3).sqrt()) - PI) <= Dec(10) ** -57
        for z in (0.3 + 0.2j, 0.01 - 0.004j, 2.0 + 0.5j, 5.0 - 3.0j, 40.0 + 90.0j, 1e3 - 1e5j):
            re, im = _catan(Dec(z.real), Dec(z.imag))
            want = cmath.atan(z)
            assert abs(complex(float(re), float(im)) - want) <= 1e-14 * abs(want), z
    st, sa, v, _ = MATS['pure_absorber']
    L = 20.0
    for n in (1, 2, 7, 64, 1000):
        z = n * math.pi / L / st
        assert abs(float(r_ref(n, L, 0.0, st, sa, v)) / math.atan(z) - 1) <= 1e-15, n
    with decimal.localcontext(_CTX):
        n = 2 ** 70
        z = Dec(n) * PI / Dec(L) / Dec(st)
        want = HALF_PI - 1 / z + 1 / (3 * z ** 3)
        assert abs(r_ref(n, L, 0.0, st, sa, v) / want - 1) <= Dec(10) ** -50
    st, sa, v, _ = MATS['h2']
    for n in (20, 40, 900, 5000):                 # z = 1.5 .. 377: no cancellation in 1 - a
        B = n * math.pi / 100.0
        z = B / st
        a = math.atan(z) / z
        want = a / (sa + (st - sa) * (1.0 - a)) * B
        assert abs(float(r_ref(n, 100.0, 0.0, st, sa, v)) / want - 1) <= 1e-14, n
    ref = _reference(('msr_1g_baseline', 100.0, 2 ** 20, 0.0))
    assert ref['where'] == 'first' and ref['n_top'] == 2 ** 20 + 1
    assert ref['sup'] > HALF_PI


# ================================================================ T-H1b-2

@pytest.mark.parametrize('key', list(CI_SETS), ids=[_sid(k) for k in CI_SETS])
def test_t_h1b_2_bound_is_the_formula_with_the_reference_g(key):
    """The returned matrix equals 4 g (L/pi)^3 nu_sigma_f/(L h_b N^2), every
    (dest, born) element of the non-uniform bins, with g = 1.01 x
    max(reference grid maximum, pi/2), rtol 1e-12."""
    _check_formula(key)


# ================================================================ T-H1b-3

@pytest.mark.parametrize('mat', ['msr_1g_baseline', 'h2'])
def test_t_h1b_3_series_tail_below_the_bound_on_non_uniform_bins(mat):
    """A4: |P(N) - P(2^17)| <= bound elementwise, transport, EDGES_NU (L 100),
    N = 2^9..2^11, s = 0, 1e3 i and 5e4 e^(0.6 i). The bound is not vacuous:
    the largest tail/bound is >= 0.05 (card) and >= 0.2 (measured
    0.248-0.251 at 7560c60; 0.130-0.148 with the base's rule)."""
    st, sa, v, nsf = MATS[mat]
    kw = dict(sigma_t=st, sigma_a=sa, nu_sigma_f=nsf, v=v, model='transport')
    for s in (0.0, 1e3j, S5):
        ref = A.slab_element_transfer(s, EDGES_NU, n_terms=2 ** 17, **kw)
        for N in (2 ** 9, 2 ** 10, 2 ** 11):
            P = A.slab_element_transfer(s, EDGES_NU, n_terms=N, **kw)
            bd = A.slab_series_tail_bound(s, EDGES_NU, n_terms=N, **kw)
            tail = np.abs(P - ref)
            assert np.all(tail <= bd), (s, N, float((tail / bd).max()))
            worst = float((tail / bd).max())
            assert worst >= 0.05 and worst >= 0.2, (s, N, worst)


# ================================================================ T-H1b-4 (A5)

def _git_env():
    """os.environ without any GIT_* key (an inherited GIT_DIR must not send
    git to another repository; TASK-20261007-03)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(scope='module')
def base_analytical(tmp_path_factory):
    """analytical.py of the base commit, imported inside msrnoise (git
    history needed; skipped without it, e.g. a shallow CI checkout)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE}:src/msrnoise/analytical.py'],
                           capture_output=True, text=True, timeout=60, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        pytest.skip('git unavailable')
    if p.returncode != 0:
        pytest.skip(f'base commit {BASE} not in this history')
    path = tmp_path_factory.mktemp('h1b_base') / 'analytical_base.py'
    path.write_text(p.stdout)
    name = 'msrnoise._analytical_h1b_base'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def _bits(x):
    x = np.asarray(x)
    return x.dtype.str, x.shape, x.tobytes()


def test_t_h1b_4_diffusion_bound_and_mode_green_bitwise_as_the_base(base_analytical):
    """A5: on every H1b-S set (448), the diffusion bound with D = None
    (1/(3 Sigma_t)), D = 1/(3 Sigma_t) given and D = 1.3 cm, and
    slab_mode_green (transport and diffusion, derivatives 0, 1, 2) on the
    set's grid are bitwise those of the base commit."""
    old = base_analytical
    n_bound = n_green = 0
    for (m, L, N, s) in H1B_S:
        st, sa, v, nsf = MATS[m]
        e = _edges(L)
        mat = dict(sigma_t=st, sigma_a=sa, nu_sigma_f=nsf, v=v)
        for D in (None, 1.0 / (3.0 * st), 1.3):
            new_b = A.slab_series_tail_bound(s, e, model='diffusion', D=D, n_terms=N, **mat)
            old_b = old.slab_series_tail_bound(s, e, model='diffusion', D=D, n_terms=N, **mat)
            assert _bits(new_b) == _bits(old_b), (m, L, N, s, D)
            n_bound += 1
        B = _code_grid(N) * np.pi / L
        for model in ('transport', 'diffusion'):
            for k in (0, 1, 2):
                kw = dict(sigma_t=st, sigma_a=sa, v=v, model=model, derivative=k)
                assert _bits(A.slab_mode_green(B, s, **kw)) == \
                    _bits(old.slab_mode_green(B, s, **kw)), (m, L, N, s, model, k)
                n_green += 1
    assert (n_bound, n_green) == (3 * 448, 6 * 448)


def test_t_h1b_4_transport_bound_changed_from_the_base_only_by_g(base_analytical):
    """The transport bound differs from the base's only by its constant:
    the elementwise ratio old/new is one number per set, the base's bound
    is the formula with the old rule's g (1.01 x the grid maximum of
    slab_mode_green's |G| B), and old/new is 1.5503431199 at h2, L 100,
    N 64, s 0 (the verifier's row: old g/sup_ref 1.5658) and 1.9199845974
    at V8 (the p6b-r2/p6b-r3 ratio of the records)."""
    for key, want in ((('h2', 100.0, 64, 0.0), 1.5503431199381201),
                      (('msr_1g_baseline', 100.0, 2 ** 20, 0.0), 1.9199845973921308)):
        m, L, N, s = key
        st, sa, v, nsf = MATS[m]
        new = _bound(key)
        old = base_analytical.slab_series_tail_bound(s, _edges(L), sigma_t=st, sigma_a=sa,
                                                     nu_sigma_f=nsf, v=v, model='transport',
                                                     n_terms=N)
        q = old / new
        assert float(q.max() / q.min() - 1) <= 1e-13
        B = _code_grid(N) * np.pi / L
        g_old = 1.01 * float(np.max(np.abs(A.slab_mode_green(B, s, sigma_t=st, sigma_a=sa,
                                                              v=v)) * B))
        np.testing.assert_allclose(old, _formula(g_old, key), rtol=1e-12, atol=0)
        assert abs(float(q.max()) / want - 1) <= 1e-9, float(q.max())


# ================================================================ T-H1b-5

_MAT = dict(sigma_t=1.0 / 3.0, sigma_a=1.0e-2, nu_sigma_f=1.0e-2, v=2.2e+5)
_E = np.array([0.0, 40.0, 100.0])
REFUSALS = [
    ('s-nan', dict(s=float('nan')), 's must be finite'),
    ('s-nan-imag', dict(s=complex(0.0, float('nan'))), 's must be finite'),
    ('s-inf', dict(s=complex(float('inf'), 0.0)), 's must be finite'),
    ('s-nan-diffusion', dict(s=float('nan'), model='diffusion'), 's must be finite'),
    ('model-capital', dict(model='Transport'), "model must be 'transport' or 'diffusion'"),
    ('model-p1', dict(model='p1'), "model must be 'transport' or 'diffusion'"),
    ('D-with-default-transport', dict(D=1.3), 'D applies to the diffusion model only'),
    ('D-with-transport', dict(D=1.3, model='transport'), 'D applies to the diffusion model only'),
    ('D-negative-diffusion', dict(D=-1.0, model='diffusion'), 'D must be positive'),
    ('D-zero-transport', dict(D=0.0), 'D must be positive'),
    ('D-nan', dict(D=float('nan'), model='diffusion'), 'D must be a finite scalar'),
    ('sigma_a-above-sigma_t', dict(sigma_a=0.5), r'0 < sigma_a <= sigma_t'),
    ('sigma_a-zero', dict(sigma_a=0.0), r'0 < sigma_a <= sigma_t'),
    ('v-nan', dict(v=float('nan')), 'v must be a finite scalar'),
    ('nu_sigma_f-negative', dict(nu_sigma_f=-1e-3), 'nu_sigma_f must be nonnegative'),
    ('n_terms-zero', dict(n_terms=0), 'n_terms must be a positive integer'),
    ('n_terms-float', dict(n_terms=64.0), 'n_terms must be a positive integer'),
    ('n_terms-bool', dict(n_terms=True), 'n_terms must be a positive integer'),
    ('edges-offset', dict(edges=np.array([1.0, 2.0])), 'edges must be finite'),
    ('edges-decreasing', dict(edges=np.array([0.0, 2.0, 1.0])), 'edges must be finite'),
]


@pytest.mark.parametrize('kw,match', [(k, m) for _, k, m in REFUSALS],
                         ids=[i for i, _, _ in REFUSALS])
def test_t_h1b_5_bound_refusals(kw, match):
    """The bound refuses invalid input with ValueError, on the transport
    path too (M-H1b-15: the helper alone would return NaN for s = nan and
    accept D with transport)."""
    args = dict(s=0.0, edges=_E, n_terms=64, **_MAT)
    args.update(kw)
    s, edges = args.pop('s'), args.pop('edges')
    with pytest.raises(ValueError, match=match):
        A.slab_series_tail_bound(s, edges, **args)


# ================================================================ opt-in: all of H1b-S

@pytest.mark.skipif(os.environ.get('MSRNOISE_H1B_ALL_SETS') != '1',
                    reason='all 448 H1b-S sets take ~70 s: set MSRNOISE_H1B_ALL_SETS=1 (the '
                           'default suite runs the CI subset)')
def test_t_h1b_1_and_2_on_all_h1b_sets():
    """T-H1b-1 (the location not pinned) and T-H1b-2 on every H1b-S set;
    the CI subset's pinned locations agree, and sup_ref lies at n = N + 1
    on 190 sets, at the limit on 216 and inside on 42 (the planner's 182,
    216 and 34 of its 432 sets, plus 8 and 8 of the 16 thick ones)."""
    where = {}
    for key in H1B_S:
        ref, ratio = _check_a1_to_a3(key)
        _check_formula(key)
        where[ref['where']] = where.get(ref['where'], 0) + 1
        if key in CI_SETS:
            assert ref['where'] == CI_SETS[key], key
    assert where == {'first': 190, 'limit': 216, 'interior': 42}
