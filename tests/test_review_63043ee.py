"""TASK-20261016-01 G1: the four findings of the review of master 63043ee.

REV-63043ee-03 (``msrnoise.tfm.flow.phi_difference`` near ``z0 + w = 0``),
REV-63043ee-01 (zero denominators of ``tools/tfm_msre.py``: E3 identity (a)
and the two FL5 (iii) sites), REV-63043ee-04 (the second moment and the
expected CSD of ``msrnoise.synthesis.poisson_void_train``) and
REV-63043ee-02 (``scripts/msre_deck_c1.py dt-debug-run``: exit code and the
child environment), criteria A-03.*, A-01.*, A-04.* and A-02.* of the card.

References are the test author's own:

* ``phi_m(z0) - phi_m(z0 + w) = int_0^1 (1 - x)^(m-1) e^{-z0 x} (1 - e^{-w x})
  dx / (m-1)!`` by ``scipy.integrate.quad`` (real and imaginary parts, epsrel
  1e-13, ``1 - e^{-w x} = -expm1(-w x)``), and the same difference at 60
  significant digits in ``decimal`` (complex exp from exp, cos and sin
  series), on the doubles actually passed (``w = z1 - z0`` rounded, so the
  realised ``z1 = z0 + w`` is exact by Sterbenz).
* The emission difference ``E(0) - E(-lambda)`` of an open plug channel
  (``W[k, j] = phi1(lambda t_j) e^{-lambda between} lambda t_k phi1(lambda
  t_k)`` below the diagonal, ``lambda t_j phi2(lambda t_j)`` on it; at ``s =
  -lambda`` every exponential is 1 and ``phi_m(0) = 1/m!``) and of an open
  plug compartment (``v_k lambda tau phi2``) at 50 digits.
* FL5 (iii) and identity (a) from the expressions the card records for
  63043ee (F8, F9), evaluated here.
* The Campbell density ``2 rate m2 |H|^2`` and the uniform second moment
  ``(lo^2 + lo hi + hi^2)/3`` in ``fractions.Fraction`` from the doubles.
* A fake OpenMC (a ``/bin/sh`` script in ``tmp_path``) for ``dt-debug-run``.

One check is structural, not a reference: the third branch of
``phi_difference`` is ``phi_m(z0) - phi_m(z1)`` through ``flow.phi1`` and
``flow.phi2`` exactly (equal doubles), as its docstring states
(REV-4aeb882-01).

The committed harnesses are imported as modules: ``test_tfm_msre_p1``
(``_rays_harness``, ``_base_tables``, ``_exact_harness``, ``exact_design``),
``test_tfm_msre_p2`` (``ToolRun``, ``model``), ``test_tfm_flow``
(``FL1_TIMES``, ``FL2_TIMES``, ``LAM6``, ``synthetic3``) and
``test_synthesis`` (``small_train_H``, ``spawn``, ``RATE_Y7``).

Two tests compare with the base commit 63043ee (``git archive`` of its
``src/`` into ``tmp_path``, each tree in a subprocess): ``phi_difference`` on
the harmonic axis bit for bit (gate S6 (a)) and the small Y7 trains (A-04.6).
They skip where 63043ee is not in the history (a depth-1 checkout). The
tests that run ``volumes`` on the committed deck c2 skip where c2 is not a
tracked deck (as in ``test_tfm_msre_p1``). Nothing here needs ``00runs/``.
"""
from __future__ import annotations

import cmath
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from msrnoise import synthesis as sy
from msrnoise import tfm
from msrnoise.tfm import flow
from msrnoise.tfm.layout import TFMDataError

import test_synthesis as TS
import test_tfm_flow as TF
import test_tfm_msre_p1 as P1
import test_tfm_msre_p2 as P2
from path_probe import readable_file

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = '63043ee'          # the base of the card (master at G1's dispatch)
SCRIPT = ROOT / 'scripts' / 'msre_deck_c1.py'
DBL_MAX = sys.float_info.max

needs_c2 = pytest.mark.skipif(not P1._tracked(P1.C2),
                              reason='c2 is not a tracked deck here (deck_record)')


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The tool and the harnesses run git (deck records, code snapshots): no
    inherited GIT_* variable may reach them."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _rel_absmax(got, ref) -> float:
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got - ref).max() / np.abs(ref).max())


# ======================================================== base tree (git archive)

def _base_src(dest: Path):
    """BASE_COMMIT's src/ exported into dest, or None when git or the commit
    is unavailable."""
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=_clean_env())
        if p.returncode != 0:
            return None
        tar = dest / 'base.tar'
        with open(tar, 'wb') as fh:
            p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE_COMMIT, 'src'],
                               stdout=fh, timeout=120, env=_clean_env())
        if p.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    with tarfile.open(tar) as tf:
        tf.extractall(dest / 'base', filter='data')
    return dest / 'base' / 'src'


def _run_both(tmp: Path, script: str, inputs: Path) -> dict:
    """Run script (argv: inputs, output) with the base's src and with this
    tree's src (separate interpreters, same environment); the two npz."""
    base = _base_src(tmp)
    if base is None:
        pytest.skip(f'{BASE_COMMIT} unavailable (git missing or a shallow checkout)')
    import msrnoise
    here = Path(msrnoise.__file__).resolve().parents[1]
    out = {}
    for name, src in (('base', base), ('tip', here)):
        path = tmp / f'{name}.npz'
        env = dict(_clean_env(), PYTHONPATH=str(src))
        p = subprocess.run([sys.executable, '-c', script, str(inputs), str(path)], env=env,
                           capture_output=True, text=True, timeout=600)
        assert p.returncode == 0, p.stderr[-3000:]
        with np.load(path) as z:
            out[name] = {k: z[k] for k in z.files}
    return out


# ============================================================ REV-63043ee-03

def quad_difference(m: int, z0, w) -> complex:
    """phi_m(z0) - phi_m(z0 + w) by its integral representation (quad)."""
    def f(x, part):
        v = ((1.0 - x) ** (m - 1) * np.exp(-z0 * x) * (-np.expm1(-w * x))
             / math.factorial(m - 1))
        return v.real if part == 0 else v.imag
    kw = {'epsabs': 0.0, 'epsrel': 1e-13, 'limit': 400}
    return complex(quad(f, 0, 1, args=(0,), **kw)[0], quad(f, 0, 1, args=(1,), **kw)[0])


_DIGITS = 60


class _DC:
    """A complex number of two Decimals (the context's precision)."""

    def __init__(self, re, im=None):
        self.re, self.im = re, Decimal(0) if im is None else im

    @classmethod
    def of(cls, z) -> '_DC':
        z = complex(z)
        return cls(Decimal(z.real), Decimal(z.imag))

    def __add__(self, o):
        return _DC(self.re + o.re, self.im + o.im)

    def __sub__(self, o):
        return _DC(self.re - o.re, self.im - o.im)

    def __mul__(self, o):
        return _DC(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)

    def __truediv__(self, o):
        d = o.re * o.re + o.im * o.im
        return _DC((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)

    def __neg__(self):
        return _DC(-self.re, -self.im)

    def abs2(self):
        return self.re * self.re + self.im * self.im

    def complex(self) -> complex:
        return complex(float(self.re), float(self.im))


def _dsincos(x: Decimal) -> tuple:
    tiny = Decimal(10) ** (-_DIGITS - 8)
    c, s = Decimal(1), x
    tc, ts, k = Decimal(1), x, 0
    while abs(tc) > tiny or abs(ts) > tiny:
        k += 2
        tc = -tc * x * x / (k * (k - 1))
        ts = -ts * x * x / ((k + 1) * k)
        c, s = c + tc, s + ts
    return s, c


def _dexp(z: _DC) -> _DC:
    e = z.re.exp()
    s, c = _dsincos(z.im)
    return _DC(e * c, e * s)


def _dphi(m: int, z: _DC) -> _DC:
    """phi1 = (1 - e^-z)/z, phi2 = (z - 1 + e^-z)/z^2; the series sum_k (-z)^k
    /(k + m)! where |z| < 1e-3 (at 60 digits)."""
    if z.abs2() < Decimal('1e-6'):
        acc, p = _DC(Decimal(0)), _DC(Decimal(1))
        for k in range(40):
            acc = acc + p * _DC(Decimal(1) / Decimal(math.factorial(k + m)))
            p = p * -z
        return acc
    em = _dexp(-z)
    one = _DC(Decimal(1))
    return (one - em) / z if m == 1 else (z - one + em) / (z * z)


def decimal_difference(m: int, z0, w) -> complex:
    """phi_m(z0) - phi_m(z0 + w) at 60 digits on the given doubles."""
    with localcontext() as ctx:
        ctx.prec = _DIGITS
        a, ww = _DC.of(z0), _DC.of(w)
        return (_dphi(m, a) - _dphi(m, a + ww)).complex()


def _dyadic_out(x: float) -> float:
    """x rounded away from zero onto the grid 2^-30 (exact z1 - z0 for |z0| <= 8)."""
    return math.copysign(math.ceil(abs(x) * 2.0 ** 30) / 2.0 ** 30, x)


# |z1| in the grid's gap from 1e-4 to 0.1, where the closed forms err by more than 1e-12
THRESHOLD_RADII = (1e-3, 3e-3, 1e-2)
THRESHOLD_ANGLES = (0.0, math.pi / 3, math.pi / 2, 2 * math.pi / 3)


def _threshold_points(z0: float) -> list:
    """(z0, w) with z1 = r e^{i theta} for r in THRESHOLD_RADII and theta in
    THRESHOLD_ANGLES, each part of z1 rounded away from zero onto 2^-30, so
    that w = z1 - z0 and z0 + w are exact and the realized |z1| is at least
    r (by a factor of at least 1 + 8.7e-9)."""
    out = []
    for r in THRESHOLD_RADII:
        for th in THRESHOLD_ANGLES:
            z1 = complex(_dyadic_out(r * math.cos(th)), _dyadic_out(r * math.sin(th)))
            w = complex(z1.real - z0, z1.imag)
            assert complex(z0) + w == z1 and abs(z1) >= r
            out.append((complex(z0), w))
    return out


def _a03_points() -> dict:
    """The A-03.2 points as (z0, w) doubles, w = z1 - z0 rounded, by group;
    'own' adds exactly reached tiny z1 (z0 + w exact), the M03d point (|z0|
    = 2, 1.5 <= |z1| < 2, w small) and the M03e points (|z0| < 1.5, |z1| >=
    2); 'z0_2_threshold' and 'z0_8_threshold' the points of
    _threshold_points (REV-4aeb882-01: |z1| = 1e-3, 3e-3 and 1e-2, real and
    at arg pi/3, pi/2, 2 pi/3)."""
    g = {'z1_zero': [(complex(z0), complex(-z0)) for z0 in (2.0, 2.4, 3.0, 8.0, 12.0, 50.0)]}
    for z0 in (2.0, 8.0):
        g[f'z0_{z0:g}_real'] = [(complex(z0), complex(z1 - z0)) for z1 in
                                (1e-16, -1e-16, 1e-14, -1e-14, 1e-12, -1e-12, 1e-8, 1e-4,
                                 0.1, 0.5, 1.0, 1.49)]
        g[f'z0_{z0:g}_rotated'] = [(complex(z0), r * cmath.exp(1j * th) - z0)
                                   for r in (1e-4, 0.5, 1.49)
                                   for th in (math.pi / 3, math.pi / 2, 2 * math.pi / 3)]
        g[f'z0_{z0:g}_threshold'] = _threshold_points(z0)
    g['complex_z0'] = [(z0, -z0) for z0 in (2 * cmath.exp(1j * math.pi / 4), 8j)]
    up, dn = float(np.nextafter(2.0, 3.0)), float(np.nextafter(2.0, 0.0))
    e45 = cmath.exp(1j * math.pi / 4)
    g['own'] = [(complex(z0), complex(-z0) + v) for z0 in (2.0, 8.0)
                for v in (1e-16j, -1e-16j, 1e-300j)] + [
        (complex(up), complex(-2.0)),            # z1 = 2^-51 exactly
        (2.0 + 0j, complex(-dn)),                # z1 = 2^-52 exactly
        (2.0 + 0j, -1e-7 + 0j),                  # z1 = 1.9999999 (M03d)
        (2 * e45, -1e-7 * e45),                  # |z1| = 2 - 1e-7 (M03d)
        (0j, 3.0 + 0j), (0j, 2.5j), (0j, -3.0 + 0j),   # z0 = 0, |z1| >= 2 (M03e)
        (1e-3 + 0j, 5j)]
    return g


A03 = _a03_points()


@pytest.mark.parametrize('group', list(A03))
def test_a03_2_phi_difference_near_z1_zero(group):
    """A-03.2: phi_difference(m, z0, w), m = 1, 2, is finite and within 1e-12
    relative of the quad representation and of the 60-digit difference at
    z1 = 0 (z0 = 2, 2.4, 3, 8, 12, 50, 2 e^{i pi/4}, 8i), at z0 = 2 and 8
    with z1 = +-1e-16 .. 1.49 and with |z1| = 1e-4, 0.5, 1.49 at arg pi/3,
    pi/2, 2 pi/3, at z0 = 2 and 8 with |z1| = 1e-3, 3e-3, 1e-2 (real and at
    the three arguments; z1 exact, REV-4aeb882-01), and at the own points
    (z1 = +-1e-16 i, 1e-300 i, 2^-51, 2^-52 exactly; z0 = 2, z1 = 2 - 1e-7;
    z0 = 0 with |z1| = 3, 2.5).

    Measured (owl, native and Haswell alike): at most 1.63e-15 over every
    group (z0 = 2, real z1), 3.9e-16 at the threshold points. The closed
    forms at the threshold points (a |z1| threshold of 1e-3 or 1e-2 in
    place of 1.5) are off by up to 8.2e-10 (m = 2, z0 = 2, |z1| = 1e-3) and
    9.7e-12 (|z1| = 1e-2), so such a threshold fails here."""
    bad = []
    for z0, w in A03[group]:
        for m in (1, 2):
            got = complex(np.asarray(flow.phi_difference(m, z0, w))[()])
            if not cmath.isfinite(got):
                bad.append((m, z0, w, got, 'not finite'))
                continue
            for name, ref in (('quad', quad_difference(m, z0, w)),
                              ('decimal', decimal_difference(m, z0, w))):
                err = abs(got - ref) / abs(ref)
                if not err <= 1e-12:
                    bad.append((m, z0, w, got, name, ref, err))
    assert bad == []


def test_a03_2_limits_at_z1_zero():
    """A-03.2: at z1 = 0 the difference equals the limits phi1(z0) - 1 (=
    -z0 phi2(z0)) and phi2(z0) - 1/2 through flow.phi1 and flow.phi2 within
    1e-15 relative, at real and complex z0."""
    for z0 in (2.0, 2.4, 3.0, 8.0, 12.0, 50.0, 2 * cmath.exp(1j * math.pi / 4), 8j):
        z = np.array([complex(z0)])
        d1 = complex(np.asarray(flow.phi_difference(1, z0, -z0))[()])
        d2 = complex(np.asarray(flow.phi_difference(2, z0, -z0))[()])
        for got, want in ((d1, complex(flow.phi1(z)[0]) - 1.0),
                          (d1, complex(-z[0] * flow.phi2(z)[0])),
                          (d2, complex(flow.phi2(z)[0]) - 0.5)):
            assert abs(got - want) <= 1e-15 * abs(want), (z0, got, want)


def test_phi_difference_array_call_equals_the_scalar_calls():
    """One array call over every A-03.2 point (the three branches mixed)
    returns the scalar calls bit for bit (the branch masks are per entry)."""
    pts = [p for v in A03.values() for p in v]
    z0 = np.array([p[0] for p in pts])
    w = np.array([p[1] for p in pts])
    for m in (1, 2):
        vec = flow.phi_difference(m, z0, w)
        one = np.array([complex(np.asarray(flow.phi_difference(m, a, b))[()]) for a, b in pts])
        assert vec.tobytes() == one.tobytes()


DIRECT_POINTS = ([(complex(z0), complex(z1 - z0)) for z0 in (2.0, 8.0)
                  for z1 in (0.0, 1e-16, -1e-12, 1e-8, 1e-4, 0.1, 0.5, 1.0, 1.25, 1.49, -1.49)]
                 + _threshold_points(2.0) + _threshold_points(8.0)
                 + [(3 + 4j, r * cmath.exp(1j * th) - (3 + 4j)) for r in (1e-3, 1e-2, 0.7, 1.49)
                    for th in (0.4, 2.5, -1.9)]
                 + [(0j, 3.0 + 0j), (0j, 2.5j), (1e-3 + 0j, 5j), (0.5 + 0j, -4.0 + 0j),
                    (1.49j, 2.0 + 0j)])


def test_phi_difference_direct_branch_is_the_plain_difference():
    """The docstring's third branch, pinned per point: where neither the
    series (|z0|, |z1| < 2) nor the closed forms (|z0|, |z1| >= 1.5) apply,
    phi_difference(m, z0, w) is phi_m(z0) - phi_m(z0 + w) through flow.phi1
    and flow.phi2 exactly (==: equal doubles, the sign of a zero part not
    compared), m = 1, 2: |z0| = 2, 8 and |3 + 4i| = 5 with |z1| from 0 to
    1.49 (the threshold points of REV-4aeb882-01 included), and |z0| < 1.5
    with |z1| >= 2. A closed-form threshold at or below 1.49 on either
    modulus moves some of these points into the closed forms, which this
    test sees whatever their accuracy there (their largest modulus below
    1.5 is 1.49, to one ulp; REV-3e6fd74-02)."""
    for z0, w in DIRECT_POINTS:
        z1 = z0 + w
        a0, a1 = abs(z0), abs(z1)
        assert not max(a0, a1) < 2.0 and not (a0 >= 1.5 and a1 >= 1.5)
        for a in (a0, a1):           # the branch is decided far from 1.5 and 2 (or at 2 exactly)
            assert a == 2.0 or min(abs(a - 1.5), abs(a - 2.0)) > 1e-3, (z0, w)
        for m, fn in ((1, flow.phi1), (2, flow.phi2)):
            got = complex(np.asarray(flow.phi_difference(m, z0, w))[()])
            want = complex(fn(np.array([z0]))[0]) - complex(fn(np.array([z1]))[0])
            assert got == want, (m, z0, w, got, want)


def _plug_compartment(volumes) -> flow.FlowNetwork:
    n = len(volumes)
    return flow.FlowNetwork(n, [{'id': 'pc', 'kind': 'plug_compartment', 'bins': list(range(n)),
                                 'residence_s': 8.0}],
                            [{'from': 'pc', 'to': 'exit', 'fraction': 1.0}], volumes=volumes)


A03_NETS = {
    'plug_1bin_2_over_0.3s': (lambda: flow.channel_network([2 / 0.3]), (0.3,)),
    'plug_compartment_8s': (lambda: _plug_compartment([1.0]), (0.3,)),
    'plug_compartment_8s_volumes_123': (lambda: _plug_compartment([1.0, 2.0, 3.0]), (0.3,)),
    'plug_5bin': (lambda: flow.channel_network([1.0, 7.0, 0.5, 10.0, 3.0]), (0.0124, 0.3, 3.0))}
PLUG_TIMES = {'plug_1bin_2_over_0.3s': [2 / 0.3], 'plug_5bin': [1.0, 7.0, 0.5, 10.0, 3.0]}


def _decimal_plug_difference(times, lam) -> np.ndarray:
    """E(0) - E(-lambda) of an open plug channel at 50 digits."""
    with localcontext() as ctx:
        ctx.prec = 50
        L, t = Decimal(lam), [Decimal(x) for x in times]
        p1 = lambda z: (1 - (-z).exp()) / z                                   # noqa: E731
        p2 = lambda z: (z - 1 + (-z).exp()) / (z * z)                         # noqa: E731
        n = len(t)
        out = np.zeros((n, n))
        for j in range(n):
            out[j, j] = float(L * t[j] * (p2(L * t[j]) - Decimal('0.5')))
            for k in range(j + 1, n):
                btw = sum(t[j + 1:k], Decimal(0))
                out[k, j] = float(p1(L * t[j]) * (-L * btw).exp() * L * t[k] * p1(L * t[k])
                                  - L * t[k])
        return out


def _decimal_compartment_difference(volumes, lam, tau=8.0) -> np.ndarray:
    """E(0) - E(-lambda) = v_k lambda tau (phi2(lambda tau) - 1/2), every
    column (open plug compartment, weights v = V/sum V), at 50 digits."""
    with localcontext() as ctx:
        ctx.prec = 50
        z = Decimal(lam) * Decimal(tau)
        d = z * ((z - 1 + (-z).exp()) / (z * z) - Decimal('0.5'))
        v = [Decimal(x) for x in volumes]
        tot = sum(v, Decimal(0))
        col = np.array([float(x / tot * d) for x in v])
    return np.tile(col[:, None], (1, len(volumes)))


@pytest.mark.parametrize('name', list(A03_NETS))
def test_a03_3_emission_difference_at_s_minus_lambda(name):
    """A-03.3: emission_difference(lam, -lam) is finite and equals
    emission(lam, 0) - emission(lam, -lam) within 1e-13 of the latter's
    abs-max (the subtraction does not cancel at s = -lambda), and the
    test author's 50-digit closed form within 1e-13; emission_pair(lam,
    -lam) returns (emission(lam, -lam), emission_difference(lam, -lam)).
    Measured (owl, native and Haswell alike): at most 5.7e-16 against the
    former and 3.8e-16 against the latter."""
    make, lams = A03_NETS[name]
    net = make()
    for lam in lams:
        d = net.emission_difference(lam, -lam)
        assert np.all(np.isfinite(d)), lam
        ref = net.emission(lam, 0.0) - net.emission(lam, -lam)
        assert np.all(np.isfinite(ref))
        assert _rel_absmax(d, ref) <= 1e-13, (lam, _rel_absmax(d, ref))
        own = (_decimal_plug_difference(PLUG_TIMES[name], lam) if name in PLUG_TIMES
               else _decimal_compartment_difference(net.volumes, lam))
        assert _rel_absmax(d, own) <= 1e-13, (lam, _rel_absmax(d, own))
        e, dd = net.emission_pair(lam, -lam)
        assert np.array_equal(e, net.emission(lam, -lam)) and np.array_equal(dd, d)
    if name == 'plug_1bin_2_over_0.3s':          # F5: (e^-2 - 1)/2
        assert np.abs(ref).max() == pytest.approx(0.4323323583816936, rel=1e-15)


def test_flowing_operator_dA_is_finite_at_s_minus_lambda():
    """The flowing TFMOperator's dA (the network's emission difference)
    at s = -lambda_2 on a 3-bin synthetic export whose plug bins have
    lambda_2 tau = 2.2 and 3.3 (the closed-form bins of the old rule):
    finite, pooled and per family, and equal to K(0) - K(s) within 1e-12 of
    its abs-max (no cancellation there); dA_times(s, 1) = dA(s) 1."""
    nu, de, lam, mom = TF.synthetic3()
    assert lam[1] == 1.1
    net = flow.FlowNetwork(3, [{'id': 'p', 'kind': 'plug', 'bins': [0, 1], 'times_s': [2.0, 3.0]},
                               {'id': 'm', 'kind': 'mixed', 'bins': [2], 'residence_s': 2.0}],
                           [{'from': 'p', 'to': 'm', 'fraction': 1.0},
                            {'from': 'm', 'to': 'loop', 'fraction': 1.0},
                            {'from': 'loop', 'to': 'p', 'fraction': 1.0}],
                           {'time_s': 5.0, 'return_fraction': 0.9}, volumes=np.ones(3))
    dense = lambda a: np.asarray(a.todense()) if hasattr(a, 'todense') else np.asarray(a)  # noqa
    s = -float(lam[1])
    for grouping in ('pooled', 'family'):
        op = tfm.TFMOperator.from_arrays(nu, de, lam, mom, grouping=grouping, flow=net)
        d = dense(op.dA(s))
        assert np.all(np.isfinite(d)), grouping
        assert _rel_absmax(d, dense(op.K(0.0)) - dense(op.K(s))) <= 1e-12, grouping
        one = np.ones(d.shape[1])
        assert np.abs(op.dA_times(s, one) - d @ one).max() <= 1e-15 * np.abs(d).sum(axis=1).max()


_S6_SCRIPT = r'''
import sys
import numpy as np
from msrnoise.tfm import flow
with np.load(sys.argv[1]) as z:
    inp = {k: z[k] for k in z.files}
out = {}
for m in (1, 2):
    out[f'pairs_{m}'] = np.asarray(flow.phi_difference(m, inp['pz0'], inp['pw']))
    out[f'grid_{m}'] = np.asarray(flow.phi_difference(m, inp['z0'], inp['w']))
    out[f'scalar_{m}'] = np.array([complex(np.asarray(flow.phi_difference(m, a, b))[()])
                                   for a, b in zip(inp['pz0'], inp['pw'])])
np.savez(sys.argv[2], **out)
'''

S6_OMEGA = (0.0, 1e-9, 1e-6, 1e-3, 1e-2, 0.1, 1.0, 10.0, 30.0, 100.0, 1e3)
S6_PAIRS = [(0.3, 1e-9j), (0.3, 1e-3 + 2e-3j), (1.2, 0.5j), (1.4, 0.7), (1.6, 1e-10j),
            (2.5, 1e-7 - 3e-7j), (3.0, 40.0j), (0.01, 2.5j), (12.0, 1e-12j)]


def test_a03_4_harmonic_axis_bitwise_the_base(tmp_path):
    """A-03.4 / gate S6 (a): phi_difference(m, z0, w), m = 1, 2, bit for bit
    as at 63043ee on the nine pairs of test_phi_difference_is_cancellation_free
    (array and scalar calls) and on z0 = lam tau, lam in LAM6 and 3.0, tau in
    FL1_TIMES, FL2_TIMES, 2/0.3, 8 and 25.2 s, w = s tau, s = sigma + i omega
    (sigma 0, 1e-3, 1, 10 /s; omega 0, +-1e-9 .. +-1e3 rad/s): Re s >= 0, so
    |z0 + w| >= |z0| and the |z1| condition moves no pair. Base and tip each
    in its own interpreter; skipped without 63043ee."""
    lams = np.array(list(TF.LAM6) + [3.0])
    taus = np.concatenate([TF.FL1_TIMES, TF.FL2_TIMES, [2 / 0.3, 8.0, 25.2]])
    om = np.array(sorted({o for x in S6_OMEGA for o in (x, -x)}))
    s = np.array([sg + 1j * o for sg in (0.0, 1e-3, 1.0, 10.0) for o in om])
    z0 = (lams[:, None, None] * taus[None, :, None]) * np.ones(s.size)[None, None, :]
    w = s[None, None, :] * taus[None, :, None] * np.ones(lams.size)[:, None, None]
    assert z0.size == 7 * 43 * 84
    assert np.all(np.abs(z0 + w) >= np.abs(z0))
    inputs = tmp_path / 'in.npz'
    np.savez(inputs, z0=z0.astype(complex).ravel(), w=w.ravel(),
             pz0=np.array([complex(a) for a, _ in S6_PAIRS]),
             pw=np.array([complex(b) for _, b in S6_PAIRS]))
    out = _run_both(tmp_path, _S6_SCRIPT, inputs)
    a, b = out['base'], out['tip']
    assert set(a) == set(b)
    assert [k for k in a if a[k].tobytes() != b[k].tobytes() or a[k].dtype != b[k].dtype] == []
    assert np.all(np.isfinite(b['grid_1'])) and np.all(np.isfinite(b['grid_2']))


# ============================================================ REV-63043ee-01

TM2 = P2.TM          # tools/tfm_msre.py as test_tfm_msre_p2 loads it
TM1 = P1.M           # ... and as test_tfm_msre_p1 loads it


def _model():
    meshes, _, arrays = P2.model()
    return {k: M.descriptor() for k, M in meshes.items()}, arrays


def _a_63043ee(arrays, desc) -> dict:
    """Identity (a) as 63043ee computed it (card F8): |sum - glob|/|glob|."""
    glob = float(arrays['nu_fission_global_mean'])
    return {k: abs(float(arrays[f'{m["prefix"]}bt_nu_fission_mean'].sum()) - glob) / abs(glob)
            for k, m in desc.items()}


def test_a01_1_identity_a_at_a_zero_global_mean():
    """A-01.1: with nu_fission_global_mean = 0, (a) is inf for every mesh
    whatever the numerator (the born-type sums as modelled, and all 0: 0/0),
    max.a inf, pass.a and pass.all False, (b), (c), (d) and their verdicts
    unchanged; with born-type sums 0 and a nonzero global mean (a) = 1.0
    exactly (keyed on the denominator, not the numerator); with a nonzero
    global mean (a) is the 63043ee expression bit for bit (the model and 40
    scaled or extreme global means)."""
    desc, arrays = _model()
    ref = TM2.identities(arrays, desc)
    assert ref['pass']['all'] and ref['a'] == _a_63043ee(arrays, desc)
    zero = dict(arrays, nu_fission_global_mean=np.float64(0.0))
    both = dict(zero, **{f'{m["prefix"]}bt_nu_fission_mean':
                         np.zeros_like(arrays[f'{m["prefix"]}bt_nu_fission_mean'])
                         for m in desc.values()})
    for arr in (zero, both):
        out = TM2.identities(arr, desc)
        assert set(out['a']) == set(desc) and all(v == math.inf for v in out['a'].values())
        assert out['max']['a'] == math.inf
        assert out['pass']['a'] is False and out['pass']['all'] is False
        if arr is zero:
            for k in ('b', 'c', 'd', 'd_tracklength'):
                assert out[k] == ref[k], k
            assert {k: out['pass'][k] for k in 'bcd'} == {k: ref['pass'][k] for k in 'bcd'}
    num0 = dict(both, nu_fission_global_mean=arrays['nu_fission_global_mean'])
    out = TM2.identities(num0, desc)
    assert out['a'] == {k: 1.0 for k in desc} and out['pass']['a'] is False
    g0 = float(arrays['nu_fission_global_mean'])
    rng = np.random.default_rng(63043)
    globs = [g0 * f for f in rng.uniform(0.5, 2.0, 30)] + [
        g0 * (1 + 1e-13), g0 * (1 - 3e-14), -g0, 1e-300, 5e-324, 1e300, -2.5, 7.0,
        float(np.nextafter(g0, 0.0)), float(np.nextafter(g0, 2 * g0))]
    for g in globs:
        arr = dict(arrays, nu_fission_global_mean=np.float64(g))
        assert TM2.identities(arr, desc)['a'] == _a_63043ee(arr, desc), g


def test_a01_2_eigen_export_at_a_zero_global_mean(tmp_path, monkeypatch, capsys):
    """A-01.2: eigen export on raw tallies (test_tfm_msre_p2.ToolRun) with
    nu_fission_global_mean = 0: exit 0, export npz and manifest written,
    identities.pass {a: False, b, c, d: True, all: False}, identities.a
    entries null; msrnoise.tfm.open_artifact refuses the export with
    exactly the refusal msre_identities."""
    _, _, arrays = P2.model()
    arrays = dict(arrays, nu_fission_global_mean=np.float64(0.0))
    run = P2.ToolRun(tmp_path, monkeypatch, arrays=arrays)
    rc = run.export()
    err = capsys.readouterr().err
    assert rc == 0, err
    assert (run.out / TM2.EXPORT_NPZ).is_file() and (run.out / TM2.MANIFEST).is_file()
    man = json.loads((run.out / TM2.MANIFEST).read_text())
    ident = man['identities']
    assert ident['pass'] == {'a': False, 'b': True, 'c': True, 'd': True, 'all': False}
    assert set(ident['a']) == {'C2', 'C1'} and all(v is None for v in ident['a'].values())
    assert ident['max']['a'] is None
    with pytest.raises(TFMDataError) as exc:
        tfm.open_artifact(run.out)
    assert exc.value.record is not None and exc.value.record.refusals == ['msre_identities']


FL5 = {'eps': 1e-10, 'lambda_per_s': 3.01, 'omega_rad_s': 1.0, 'tau_circ_s': 25.2,
       'flag_below': 0.008}          # the card's FL5 (tools/tfm_msre.py:309-310, unchanged)


def _fl5_63043ee(v: np.ndarray) -> dict:
    """Both 63043ee sites (card F9), for nonzero denominators: f0 from
    v[:, 0].sum(), the fractions from v.sum(axis=0)."""
    a = math.hypot(FL5['lambda_per_s'], FL5['omega_rad_s'])
    ring0, total = float(v[:, 0].sum()), float(v.sum())
    f0 = ring0 / total
    assert f0 == float(v[:, 0].sum() / v.sum())               # the exact site's form
    return {'f0': f0, 'fl5_iii_estimate': FL5['eps'] * a * FL5['tau_circ_s'] * (1 - f0) / f0,
            'flag_f0_below_0.008': bool(f0 < FL5['flag_below']),
            'ring_fractions': (v.sum(axis=0) / total).tolist(), 'ring0': ring0, 'total': total}


def _no_nan(d: dict) -> bool:
    vals = [x for v in d.values() for x in (v if isinstance(v, list) else [v])]
    return not any(isinstance(x, float) and math.isnan(x) for x in vals)


def test_a01_3_fl5_iii_helper_values():
    """A-01.3: the one FL5 (iii) helper (tools/tfm_msre.py _fl5_iii) on (core
    layers, core rings) salt arrays: nonzero denominators bit for bit the
    63043ee expressions, including arrays where v[:, 0].sum() and
    v.sum(axis=0)[0] differ in the last bit (both are kept); ring 0 empty:
    f0 0.0, estimate inf, flag True, fractions as before; total 0: f0 0.0,
    every fraction 0.0, estimate inf, flag True; never a NaN."""
    assert TM1.FL5 == FL5 and TM2.FL5 == FL5
    rng = np.random.default_rng(20261016)
    split = 0
    for shape in [(20, 10)] * 60 + [(10, 5)] * 20 + [(1, 1), (3, 1), (1, 4)]:
        v = rng.uniform(0.0, 1.0, shape) * 10.0 ** rng.integers(-3, 6)
        want = _fl5_63043ee(v)
        got = TM1._fl5_iii(v)
        for k, x in want.items():
            assert got[k] == x and type(got[k]) is type(x), (shape, k)
        split += float(v[:, 0].sum()) != float(v.sum(axis=0)[0])
    assert split >= 5          # the two ring-0 sums do differ somewhere in this set
    v = rng.uniform(1.0, 2.0, (20, 10))
    v[:, 0] = 0.0
    got = TM1._fl5_iii(v)
    total = float(v.sum())
    assert got['f0'] == 0.0 and got['fl5_iii_estimate'] == math.inf
    assert got['flag_f0_below_0.008'] is True
    assert got['ring_fractions'] == (v.sum(axis=0) / total).tolist() and got['total'] == total
    assert _no_nan(got)
    for shape in ((20, 10), (10, 5)):
        got = TM1._fl5_iii(np.zeros(shape))
        assert got['f0'] == 0.0 and got['fl5_iii_estimate'] == math.inf
        assert got['flag_f0_below_0.008'] is True
        assert got['ring_fractions'] == [0.0] * shape[1] and got['total'] == 0.0
        assert all(type(x) is float for x in got['ring_fractions'])
        assert _no_nan(got)


def _v11_layout(fill=0.3):
    """V11 per mesh on the C2/C1 bin layouts, positive everywhere."""
    out = {}
    for key in ('C2', 'C1'):
        m = TM1.mesh_defs()[key]
        bv = TM1.analytic_bin_volumes(m)
        out[key] = (fill + 0.01 * (np.arange(bv.size) % 13)) * bv
    return out


def _core_bins(key, rings=None):
    cl, nr = TM1.bin_classes(key), TM1.mesh_defs()[key]['nr']
    iz0, iz1 = cl['core_layers_iz']
    rings = range(cl['n_core_rings']) if rings is None else rings
    return [i + nr * iz for iz in range(iz0, iz1 + 1) for i in rings]


def test_a01_3_check_e_at_zero_denominators():
    """A-01.3 through _check_e (the ray-traced site): nonzero denominators
    as 63043ee bit for bit; C2 core ring 0 empty and all C1 core rings empty:
    f0 0.0, estimate inf, flag True, fractions as specified; no NaN."""
    V = _v11_layout()
    e = TM1._check_e(V)
    for key in ('C2', 'C1'):
        cl, m = TM1.bin_classes(key), TM1.mesh_defs()[key]
        iz0, iz1 = cl['core_layers_iz']
        v = V[key].reshape(m['nz'], m['nr'])[iz0:iz1 + 1, :cl['n_core_rings']]
        want = _fl5_63043ee(v)
        assert e[key]['f0'] == want['f0'] and e[key]['ring_fractions'] == want['ring_fractions']
        assert e[key]['fl5_iii_estimate'] == want['fl5_iii_estimate']
        assert (e[key]['ring0_cm3'], e[key]['core_rings_cm3']) == (want['ring0'], want['total'])
    V['C2'][_core_bins('C2', [0])] = 0.0
    V['C1'][_core_bins('C1')] = 0.0
    e = TM1._check_e(V)
    c2, c1 = e['C2'], e['C1']
    assert c2['f0'] == 0.0 and c2['fl5_iii_estimate'] == math.inf and c2['flag_f0_below_0.008']
    assert c2['ring_fractions'][0] == 0.0 and sum(c2['ring_fractions'][1:]) == pytest.approx(1.0)
    assert c1['f0'] == 0.0 and c1['fl5_iii_estimate'] == math.inf and c1['flag_f0_below_0.008']
    assert c1['ring_fractions'] == [0.0] * 5 and c1['core_rings_cm3'] == 0.0
    assert _no_nan(c2) and _no_nan(c1)


@needs_c2
def test_a01_3_both_sites_call_the_one_helper(tmp_path, monkeypatch):
    """A-01.3: _check_e and the exact-volume block of cmd_volumes_exact both
    call the module-level helper (a spy on _fl5_iii; the exact block for
    V_11 and V_salt_eq of C2 and C1) and record its values under their own
    keys."""
    calls = []
    orig = TM1._fl5_iii

    def spy(v):
        r = orig(v)
        calls.append((np.array(v, copy=True), r))
        return r
    monkeypatch.setattr(TM1, '_fl5_iii', spy)
    e = TM1._check_e(_v11_layout())
    assert len(calls) == 2
    for (v, r), key in zip(calls, ('C2', 'C1')):
        assert e[key]['f0'] == r['f0'] and e[key]['ring_fractions'] == r['ring_fractions']
    calls.clear()
    rc, rec, npz, _ = P1._exact_harness(tmp_path, monkeypatch, order=4)
    assert rc == 0 and rec['pass']
    assert len(calls) == 4
    seen = iter(calls)
    for key in ('C2', 'C1'):
        for lab in ('V_11', 'V_salt_eq'):
            v, r = next(seen)
            got = rec['checks'][key]['e'][lab]
            assert set(got) == {'f0', 'fl5_iii_estimate', 'flag_f0_below_0.008',
                                'ring_fractions'}
            assert got['f0'] == r['f0'] and got['ring_fractions'] == r['ring_fractions']
            assert got['fl5_iii_estimate'] == r['fl5_iii_estimate']


def _rays_tables_zeroed(key_rings: dict) -> dict:
    """test_tfm_msre_p1._base_tables with the C2 salt of the given core
    rings set to 0 in every core layer (basket kept; C1 the aggregate)."""
    base = P1._base_tables()
    v32 = base[('C2', 'N')][1][:, 1]
    bumps = {b: (0.0, float(v32[b])) for b in _core_bins('C2', key_rings['C2'])}
    return P1._base_tables({lab: bumps for lab in ('N', '4N', '16N')})


@needs_c2
@pytest.mark.parametrize('rings', ['ring0', 'all'])
def test_a01_4_rays_volumes_with_empty_core_rings(tmp_path, monkeypatch, rings):
    """A-01.4: volumes --method rays (test_tfm_msre_p1._rays_harness) with the
    C2 core-ring-0 salt zeroed in every core layer, and with every C2 core
    ring zeroed (C1 aggregated from C2): exit 0, volume_record.json and the
    manifest written, C2 check (e) f0 0.0, estimate null, flag True (and C1
    likewise when every ring is empty); never exit 2."""
    sel = {'C2': [0] if rings == 'ring0' else None}
    tables = _rays_tables_zeroed(sel)
    rc, rec, _ = P1._rays_harness(tmp_path, monkeypatch, tables)
    assert rc == 0
    out = tmp_path / 'out'
    assert (out / TM1.VOLUME_JSON).is_file() and (out / TM1.MANIFEST).is_file()
    for key in (('C2',) if rings == 'ring0' else ('C2', 'C1')):
        e = rec['checks']['e'][key]
        assert e['f0'] == 0.0 and e['fl5_iii_estimate'] is None
        assert e['flag_f0_below_0.008'] is True and rec['verdicts']['e_flags'][key] is True
    if rings == 'ring0':
        e1 = rec['checks']['e']['C1']
        assert e1['f0'] > 0.0 and math.isfinite(e1['fl5_iii_estimate'])
    else:
        assert rec['checks']['e']['C2']['ring_fractions'] == [0.0] * 10
        assert rec['checks']['e']['C1']['ring_fractions'] == [0.0] * 5


def _exact_designs_zeroed(rings) -> dict:
    """test_tfm_msre_p1.exact_design with the material-11 salt of the given
    core rings (None: every core ring) set to 0 in every core layer, C2 and
    C1."""
    d = {k: P1.exact_design(k) for k in ('C2', 'C1')}
    for key, dk in d.items():
        j11 = dk['materials'].index(11)
        dk['V_core'][_core_bins(key, rings), j11] = 0.0
    return d


@needs_c2
@pytest.mark.parametrize('rings', ['ring0', 'all'])
def test_a01_3_exact_volume_site_at_zero_denominators(tmp_path, monkeypatch, rings):
    """A-01.3 at the exact-volume site (cmd_volumes_exact through
    test_tfm_msre_p1._exact_harness): with the core-ring-0 salt (material
    11) zeroed in every core layer, and with every core ring zeroed, the
    command finishes and writes its record (exit 0 or 1, never 2); V_11
    check (e): f0 0.0, estimate null, flag True, and with every ring empty
    every fraction 0.0 (63043ee: ZeroDivisionError, or NaN with the flag
    cleared)."""
    rc, rec, npz, _ = P1._exact_harness(tmp_path, monkeypatch,
                                        _exact_designs_zeroed([0] if rings == 'ring0' else None))
    assert rc in (0, 1) and rec is not None
    for key, n in (('C2', 10), ('C1', 5)):
        e = rec['checks'][key]['e']['V_11']
        assert e['f0'] == 0.0 and e['fl5_iii_estimate'] is None
        assert e['flag_f0_below_0.008'] is True
        if rings == 'all':
            assert e['ring_fractions'] == [0.0] * n
        else:
            assert e['ring_fractions'][0] == 0.0
        s = rec['checks'][key]['e']['V_salt_eq']
        assert s['f0'] is not None and s['flag_f0_below_0.008'] in (True, False)


# ============================================================ REV-63043ee-04

GRID = {'fs': 500.0, 'N': 1000, 'band': (1.0, 10.0), 'seed': 1}      # A-04.1


def _train(H, rate, amp, grid=None):
    g = grid or GRID
    return sy.poisson_void_train(H, rate, amp, g['fs'], g['N'], g['band'], g['seed'])


def _H(values, nb=19) -> np.ndarray:
    return np.tile(np.asarray(values, dtype=complex), (nb, 1))


def _exact_campbell(rate, m2: Fraction, H: np.ndarray):
    """2 rate m2 H_d conj(H_e) in Fraction: (|B|, D, D) real and imaginary parts."""
    r = 2 * Fraction(rate) * m2
    nb, D = H.shape
    re = np.empty((nb, D, D), dtype=object)
    im = np.empty((nb, D, D), dtype=object)
    for b in range(nb):
        for d in range(D):
            for e in range(D):
                a, c = Fraction(H[b, d].real), Fraction(H[b, d].imag)
                x, y = Fraction(H[b, e].real), Fraction(H[b, e].imag)
                re[b, d, e] = r * (a * x + c * y)          # (a + ic)(x - iy)
                im[b, d, e] = r * (c * x - a * y)
    return re, im


def _rel_to_exact(E: np.ndarray, exact) -> float:
    """max over entries of |E - exact| / |exact| (exact moduli > 0)."""
    re, im = exact
    worst = 0.0
    for idx in np.ndindex(E.shape):
        dr = Fraction(float(E[idx].real)) - re[idx]
        di = Fraction(float(E[idx].imag)) - im[idx]
        mod2 = re[idx] ** 2 + im[idx] ** 2
        worst = max(worst, math.sqrt(float((dr * dr + di * di) / mod2)))
    return worst


def _m2_exact(lo, hi) -> Fraction:
    lo, hi = Fraction(lo), Fraction(hi)
    return (lo * lo + lo * hi + hi * hi) / 3


def _hermitian_exact(E) -> bool:
    """E == E^H entry for entry, exactly (np.array_equal; the only bits that
    may differ are the sign of a zero imaginary part, which conj flips), and
    every diagonal entry real."""
    return (np.array_equal(E, E.conj().transpose(0, 2, 1))
            and not np.einsum('bdd->bd', E).imag.any())


@pytest.mark.parametrize('law', ['constant', 'uniform'])
def test_a04_1_campbell_density_of_the_reviews_case(law):
    """A-04.1: constant amplitude 1e154 (and the uniform law (0, 1e154)), H =
    1e-10 (every entry, D = 1), rate 1, fs = 500 Hz, N = 1000, band (1, 10)
    Hz (19 bins), seed 1: returns; every expected_csd entry finite, real and
    within 2e-15 relative of the exact 2 rate m2 |H|^2 (Fraction; m2 = a^2,
    hi^2/3); exactly Hermitian (A-04.5)."""
    amp, m2 = (1e154, Fraction(1e154) ** 2) if law == 'constant' else (
        ('uniform', 0.0, 1e154), _m2_exact(0.0, 1e154))
    H = _H([1e-10])
    res = _train(H, 1.0, amp)
    E = res['expected_csd']
    assert E.shape == (19, 1, 1) and res['n_bins'] == 19
    assert np.all(np.isfinite(E)) and not E.imag.any()
    assert _rel_to_exact(E, _exact_campbell(1.0, m2, H)) <= 2e-15
    assert res['m2'] == float(m2) or abs(Fraction(res['m2']) - m2) <= Fraction(1, 10 ** 15) * m2
    assert _hermitian_exact(E)


def test_a04_1_campbell_density_two_channels():
    """A-04.1 at D = 2 (complex, unequal channels): constant 1e154 and uniform
    (0, 1e154), H = (1e-10, 3e-10 e^{i 0.7}), rate 2.5: every entry within
    2e-15 of the exact 2 rate m2 H_d conj(H_e) (modulus-relative), exactly
    Hermitian."""
    H = _H([1e-10, 3e-10 * cmath.exp(0.7j)])
    for amp, m2 in ((1e154, Fraction(1e154) ** 2), (('uniform', 0.0, 1e154),
                                                     _m2_exact(0.0, 1e154))):
        E = _train(H, 2.5, amp)['expected_csd']
        assert np.all(np.isfinite(E))
        assert _rel_to_exact(E, _exact_campbell(2.5, m2, H)) <= 2e-15
        assert _hermitian_exact(E)


A042_LAWS = [(0.5, 1.5), (math.sqrt(7e307), math.sqrt(7e307)), (0.0, 1.5e154),
             (1e154, 1.3e154), (1e-150, 1e-150), (0.3, 0.7)]


def test_a04_2_second_moment():
    """A-04.2: the returned m2 is finite and within 1e-15 relative of the
    exact (lo^2 + lo hi + hi^2)/3 (Fraction) on (0.5, 1.5), (s, s) with s =
    sqrt(7e307), (0, 1.5e154), (1e154, 1.3e154), (1e-150, 1e-150), (0.3,
    0.7); exactly 0 at (0, 0) (expected_csd all 0); inf at (0, 1e155),
    where the train still returns a finite expected_csd within 2e-15 of
    exact (~6.67e289); 13/12 as a double at (0.5, 1.5). The expected CSD of
    the laws whose exact value is a normal double is within 2e-15."""
    H = _H([1e-10])
    for lo, hi in A042_LAWS:
        res = _train(H, 1.0, ('uniform', lo, hi))
        m2, want = res['m2'], _m2_exact(lo, hi)
        assert math.isfinite(m2), (lo, hi)
        assert abs(Fraction(m2) - want) <= Fraction(1, 10 ** 15) * want, (lo, hi, m2)
        exact = 2 * want * Fraction(1e-10) ** 2
        if exact > Fraction(1e-290):
            assert _rel_to_exact(res['expected_csd'], _exact_campbell(1.0, want, H)) <= 2e-15
    assert _train(H, 1.0, ('uniform', 0.5, 1.5))['m2'] == 13.0 / 12.0
    res = _train(H, 1.0, ('uniform', 0.0, 0.0))
    assert res['m2'] == 0.0 and not res['expected_csd'].any() and not res['x'].any()
    res = _train(H, 1.0, ('uniform', 0.0, 1e155))
    assert res['m2'] == math.inf
    E = res['expected_csd']
    assert np.all(np.isfinite(E)) and float(E[0, 0, 0].real) == pytest.approx(2e290 / 3,
                                                                               rel=1e-14)
    assert _rel_to_exact(E, _exact_campbell(1.0, _m2_exact(0.0, 1e155), H)) <= 2e-15


def test_a04_3_second_moment_not_representable():
    """A-04.3: constant 1.5e154 (a^2 = 2.25e308 > DBL_MAX), H = 1e-10, rate
    1, the A-04.1 grid: either (i) a return with m2 == inf and expected_csd
    within 2e-15 of the exact 4.5e288, exactly Hermitian, or (ii) the final
    check's ValueError naming expected_csd; nothing else (a wrong finite
    value, a NaN, another exception)."""
    H = _H([1e-10])
    m2 = Fraction(1.5e154) ** 2
    try:
        res = _train(H, 1.0, 1.5e154)
    except ValueError as exc:                                  # outcome (ii)
        assert str(exc).startswith('poisson_void_train: the returned expected_csd must be '
                                   'finite'), str(exc)
        return
    assert res['m2'] == math.inf                                # outcome (i)
    E = res['expected_csd']
    assert np.all(np.isfinite(E)) and _hermitian_exact(E)
    assert _rel_to_exact(E, _exact_campbell(1.0, m2, H)) <= 2e-15
    assert float(E[0, 0, 0].real) == pytest.approx(4.5e288, rel=1e-15)


def test_expected_csd_refused_only_when_not_representable():
    """The docstring's rule (refused only when an entry of 2 rate m2 H H^H is
    not representable), at the edges of the scaled arithmetic: |H| = 1.5e308
    (above DBL_MAX/2) with rate 2^-700 and a constant 0.9 2^-163 (the
    mantissa product sqrt(2 n_m) r_m = 1.27 > 1; exact 5.1e307) returns
    within 2e-15 of exact; rate 2^-700 with a = 0.9 2^-160 (exact 3.2e309,
    not representable) is refused naming expected_csd; a rate of odd and of
    even binary exponent (3, 6, 0.75) and a constant 1e154 return within
    2e-15 of exact."""
    rate, a = 2.0 ** -700, 0.9 * 2.0 ** -163
    grid = {'fs': 1.0, 'N': 1000, 'band': (0.01, 0.1), 'seed': 1}    # fs H finite
    H = _H([1.5e308], nb=91)
    res = _train(H, rate, a, grid)
    assert res['count'] == 0 and not res['X'].any()
    E = res['expected_csd']
    m2 = Fraction(a) ** 2
    assert np.all(np.isfinite(E)) and float(E[0, 0, 0].real) > 4e307
    assert _rel_to_exact(E, _exact_campbell(rate, m2, H)) <= 2e-15
    with pytest.raises(ValueError, match=r'^poisson_void_train: the returned expected_csd must '
                                         r'be finite'):
        _train(H, rate, 0.9 * 2.0 ** -160, grid)
    H = _H([1e-10])
    for rate in (3.0, 6.0, 0.75):
        E = _train(H, rate, 1e154)['expected_csd']
        assert _rel_to_exact(E, _exact_campbell(rate, Fraction(1e154) ** 2, H)) <= 2e-15


@pytest.mark.parametrize('a, h, rate, kind', [(1.5e154, 1e-10, 1.0, 'overflow'),
                                              (1e300, 1e-200, 1.0, 'overflow'),
                                              (1e-170, 1e140, 1.0, 'zero'),
                                              (2.0 ** -540, 2.0 ** 500, 0.75, 'zero'),
                                              (1e-160, 1e140, 1.0, 'subnormal')],
                         ids=['1.5e154', '1e300', '1e-170', '2^-540', '1e-160'])
def test_expected_csd_where_a_squared_is_not_a_normal_double(a, h, rate, kind):
    """The docstring's rule for a constant amplitude whose square is not a
    normal double (REV-4aeb882-02, REV-3e6fd74-01): a = 1.5e154 (A-04.3's
    law, a^2 = 2.25e308) and 1e300 overflow, a = 1e-170 and 2^-540
    underflow (a^2 rounds to 0), and a = 1e-160 has a subnormal a^2
    (1e-320 = 2024 x 2^-1074, 11 significant bits), while every entry of
    2 rate m2 H H^H is a normal double (D = 2, H = (h, 3 h e^{0.7 i}), the
    A-04.1 grid; real and imaginary parts, the diagonal real). The train
    returns (outcome (i) of A-04.3, which the rule requires), expected_csd
    within 2e-15 of exact (Fraction), exactly Hermitian, and m2 = a*a
    (inf, 0.0, 1e-320). Measured (owl, native and Haswell alike): 3.9e-16,
    2.4e-16, 2.0e-16, 1.5e-16, 3.1e-16. Scaling a through a*a (sqrt(a*a))
    refuses the first two, returns 0 for the next two and is off by 1.1e-5
    at a = 1e-160 (the rounding of a*a); sqrt(a*a) == a wherever a*a is a
    normal double (binary rounding to nearest), so only a subnormal square
    sees it where a*a is finite and nonzero."""
    H = _H([h, 3 * h * cmath.exp(0.7j)])
    exact = _exact_campbell(rate, Fraction(a) ** 2, H)
    re, im = exact
    diag = np.broadcast_to(np.eye(2, dtype=bool), re.shape)
    assert not any(im[diag])
    assert all(Fraction(sys.float_info.min) < abs(x) < Fraction(DBL_MAX)
               for x in (*re.ravel(), *im[~diag]))
    res = _train(H, rate, a)
    m2 = res['m2']
    assert m2 == a * a
    assert {'overflow': m2 == math.inf, 'zero': m2 == 0.0,
            'subnormal': 0.0 < m2 < sys.float_info.min}[kind], (kind, m2)
    E = res['expected_csd']
    assert np.all(np.isfinite(E)) and _hermitian_exact(E)
    assert _rel_to_exact(E, exact) <= 2e-15


def _small_trains():
    fs, N, band = 500.0, 2 ** 12, (1.0, 50.0)
    H, bins = TS.small_train_H(fs, N, band)
    return fs, N, band, H, (('uniform', 0.5, 1.5), 0.8)


def test_a04_5_small_trains_exactly_hermitian_and_as_before():
    """A-04.5 / A-04.6 without git: the two small trains of
    test_train_regeneration_and_campbell_record (D = 3; uniform (0.5, 1.5)
    and constant 0.8): expected_csd exactly Hermitian; m2 equal to the
    63043ee expression ((lo*lo + lo*hi + hi*hi)/3, a*a) and expected_csd
    within 1e-15 (abs-max) of 63043ee's 2 rate m2 H H^H."""
    fs, N, band, H, laws = _small_trains()
    for amp in laws:
        res = sy.poisson_void_train(H, TS.RATE_Y7, amp, fs, N, band, TS.spawn(4)[3])
        E = res['expected_csd']
        assert _hermitian_exact(E)
        if isinstance(amp, tuple):
            lo, hi = amp[1], amp[2]
            m2_base = (lo * lo + lo * hi + hi * hi) / 3.0
        else:
            m2_base = amp * amp
        assert res['m2'] == m2_base
        base = 2.0 * TS.RATE_Y7 * m2_base * np.einsum('bd,be->bde', H, H.conj())
        assert _rel_absmax(E, base) <= 1e-15


_TRAIN_SCRIPT = r'''
import sys
import numpy as np
from msrnoise import synthesis as sy
with np.load(sys.argv[1]) as z:
    inp = {k: z[k] for k in z.files}
out = {}
for name, amp in (('uniform', ('uniform', 0.5, 1.5)), ('constant', 0.8)):
    ss = np.random.SeedSequence(int(inp['entropy']), spawn_key=tuple(int(x) for x in inp['key']))
    res = sy.poisson_void_train(inp['H'], float(inp['rate']), amp, float(inp['fs']),
                                int(inp['N']), tuple(float(b) for b in inp['band']), ss)
    for k in ('count', 'times_s', 'amplitudes', 'x', 'X', 'H', 'm2', 'expected_csd'):
        out[f'{name}.{k}'] = np.asarray(res[k])
np.savez(sys.argv[2], **out)
'''


def test_a04_6_small_trains_against_the_base(tmp_path):
    """A-04.6: the two small trains computed by 63043ee and by this tree
    (separate interpreters): count, times_s, amplitudes, x, X and H bit for
    bit, m2 equal, expected_csd within 1e-15 (abs-max). Skipped without
    63043ee."""
    fs, N, band, H, _ = _small_trains()
    ss = TS.spawn(4)[3]
    inputs = tmp_path / 'in.npz'
    np.savez(inputs, H=H, rate=TS.RATE_Y7, fs=fs, N=N, band=np.array(band),
             entropy=ss.entropy, key=np.array(ss.spawn_key))
    out = _run_both(tmp_path, _TRAIN_SCRIPT, inputs)
    a, b = out['base'], out['tip']
    assert set(a) == set(b)
    for law in ('uniform', 'constant'):
        for k in ('count', 'times_s', 'amplitudes', 'x', 'X', 'H'):
            key = f'{law}.{k}'
            assert a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes(), key
        assert a[f'{law}.m2'] == b[f'{law}.m2']
        assert _rel_absmax(b[f'{law}.expected_csd'], a[f'{law}.expected_csd']) <= 1e-15


# ============================================================ REV-63043ee-02

COMMIT_PRINTED = '0123456789abcdef0123456789abcdef01234567'
FAKE_OPENMC = '''#!/bin/sh
if [ "$1" = "--version" ]; then
  echo "OpenMC version 0.16.1"
  echo "Commit hash: {commit}"
  exit 0
fi
if [ "$1" = "--geometry-debug" ]; then
  cat /proc/$$/environ > child_env.bin
  {action}
fi
exit 97
'''


def _load_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location('_msre_deck_c1_for_rev63043ee', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_openmc(tmp: Path, action: str) -> Path:
    b = tmp / 'bin' / 'openmc'
    b.parent.mkdir(parents=True)
    b.write_text(FAKE_OPENMC.format(commit=COMMIT_PRINTED, action=action))
    b.chmod(0o755)
    return b


def _run_dir(tmp: Path) -> tuple:
    d = tmp / 'run'
    d.mkdir()
    (d / 'materials.xml').write_text('<?xml version="1.0"?>\n<materials>\n</materials>\n')
    (d / 'geometry.xml').write_text('<?xml version="1.0"?>\n<geometry/>\n')
    xs = tmp / 'data' / 'cross_sections.xml'
    xs.parent.mkdir()
    xs.write_text('<?xml version="1.0"?>\n<cross_sections/>\n')
    return d, xs


def _child_env(run: Path) -> dict:
    raw = (run / 'child_env.bin').read_bytes().split(b'\0')
    out = {}
    for item in raw:
        if item:
            k, _, v = item.decode().partition('=')
            out[k] = v
    return out


needs_proc = pytest.mark.skipif(not readable_file(Path('/proc/self/environ')),
                                reason='the fake OpenMC reads its environment from /proc '
                                       '(absent or unreadable here)')


@pytest.fixture
def dt_script(monkeypatch):
    monkeypatch.setattr(sys, 'path', list(sys.path))      # the script adds tools/
    return _load_script()


@needs_proc
@pytest.mark.parametrize('action, rc, code', [('exit 0', 0, 0), ('exit 3', 3, 1),
                                              ('ulimit -c 0; kill -s SEGV $$', -11, 1)],
                         ids=['k0', 'k3', 'sigsegv'])
def test_a02_dt_debug_run_exit_record_and_environment(tmp_path, monkeypatch, capsys, dt_script,
                                                      action, rc, code):
    """A-02.1-A-02.3: a fake OpenMC (--version prints OpenMC version 0.16.1
    and a Commit hash line; --geometry-debug writes its environment and
    exits with k, or kills itself with SIGSEGV) in a run directory with a
    materials.xml without <cross_sections>: exit 0 for k = 0, 1 for k = 3
    and for the signal (return code -11, as c0's DT1 run of record), each
    with dt_run_info.json written and holding that return code; the printed
    line names it. With GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE (scratch
    values), MSRNOISE_PROBE=1, GITPROBE_KEEP (no underscore), git_lower_keep
    and Git_Mixed_Keep (not upper case; REV-4aeb882-02) and
    MSRNOISE_GIT_KEEP (GIT_ not at the start) in the parent, the child's
    environment (its /proc environ, as exec'd) is the parent's without the
    GIT_* keys and with OPENMC_CROSS_SECTIONS equal to the library path:
    the markers kept, every other variable unchanged (the match is
    case-sensitive and anchored, as in tests/test_git_env_hygiene.py)."""
    binary = _fake_openmc(tmp_path, action)
    run, xs = _run_dir(tmp_path)
    for k in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'):
        monkeypatch.setenv(k, str(tmp_path / 'no-such-git' / k.lower()))
    monkeypatch.setenv('MSRNOISE_PROBE', '1')
    monkeypatch.setenv('GITPROBE_KEEP', 'not a GIT_ key')     # kept: only GIT_* is removed
    keep = {'git_lower_keep': 'lower case', 'Git_Mixed_Keep': 'mixed case',
            'MSRNOISE_GIT_KEEP': 'GIT_ inside'}
    for k, v in keep.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(tmp_path / 'not-this-library.xml'))
    parent = dict(os.environ)
    got = dt_script.main(['dt-debug-run', '--run-dir', str(run), '--openmc-binary', str(binary),
                          '--cross-sections', str(xs)])
    printed = capsys.readouterr()
    assert got == code, printed.err
    info = json.loads((run / 'dt_run_info.json').read_text())
    assert info['returncode'] == rc and info['tool'] == 'msre_deck_c1 dt-debug-run'
    assert info['OPENMC_CROSS_SECTIONS'] == str(xs)
    assert info['openmc_binary']['commit_hash_printed'] == COMMIT_PRINTED
    assert f'openmc --geometry-debug exited {rc}' in printed.out
    child = _child_env(run)
    assert [k for k in child if k.startswith('GIT_')] == []
    assert child['MSRNOISE_PROBE'] == '1' and child['GITPROBE_KEEP'] == 'not a GIT_ key'
    assert {k: child.get(k) for k in keep} == keep
    assert child['OPENMC_CROSS_SECTIONS'] == str(xs)
    want = {k: v for k, v in parent.items() if not k.startswith('GIT_')}
    want['OPENMC_CROSS_SECTIONS'] = str(xs)
    assert child == want


def test_a02_dt_debug_run_invalid_input_exits_2(tmp_path, monkeypatch, capsys, dt_script):
    """A-02.1: a relative --openmc-binary, a binary that does not report an
    OpenMC version, a missing library and a run directory that already
    holds a record exit 2; OpenMC is not launched (no child environment)
    and no new record is written."""
    binary = _fake_openmc(tmp_path, 'exit 0')
    run, xs = _run_dir(tmp_path)
    monkeypatch.delenv('OPENMC_CROSS_SECTIONS', raising=False)
    notmc = tmp_path / 'bin' / 'notmc'
    notmc.write_text('#!/bin/sh\necho hello\ncat /proc/$$/environ > child_env.bin\nexit 0\n')
    notmc.chmod(0o755)
    monkeypatch.chdir(tmp_path / 'bin')
    for argv in (['--openmc-binary', 'openmc', '--cross-sections', str(xs)],
                 ['--openmc-binary', str(notmc), '--cross-sections', str(xs)],
                 ['--openmc-binary', str(binary), '--cross-sections', str(tmp_path / 'no.xml')],
                 ['--openmc-binary', str(binary)]):
        assert dt_script.main(['dt-debug-run', '--run-dir', str(run), *argv]) == 2, argv
        assert not (run / 'dt_run_info.json').exists() and not (run / 'child_env.bin').exists()
    capsys.readouterr()
    (run / 'dt_run_info.json').write_text('{}')
    assert dt_script.main(['dt-debug-run', '--run-dir', str(run), '--openmc-binary', str(binary),
                           '--cross-sections', str(xs)]) == 2
    assert (run / 'dt_run_info.json').read_text() == '{}' and not (run / 'child_env.bin').exists()
