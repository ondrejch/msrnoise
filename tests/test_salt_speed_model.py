"""Tests of scripts/salt_speed_model.py: the records, the fits, the check for a second speed, the limit, and the files.

The expected values come from this file and not from the script:

* the shares of the bubble classes are exact fractions, and the random numbers of a record are drawn again from the
  key (branch, data set, law, record, use) and put together with factors calculated here from the kernels;
* the posterior is integrated again on an own grid that is split at the true values, and the value of the check comes
  from inverse covariance matrices;
* standard errors come from Fisher matrices of all 48 detectors, the closest law with one speed from an own search,
  and the power of a test from gamma laws and from the partial fractions of a sum of exponentials;
* ranks and counts are found by plain loops over invented records with ties.

The command runs on a tiny model: 16 and 32 cells, 6 and 8 transverse modes, 64 frequencies, and coarse panels. The full
version has random numbers of its own, and the published comparison rests on them. The tests stay away from them:
otherwise the script would be tested, and perhaps corrected, on the very records that the comparison is made with. The
guard below gives every key another root and refuses all keys but those of the quick version and of development.
"""
import copy
import functools
import importlib.util
import json
import math
import os
import pickle
import signal
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.optimize
import scipy.stats
from scipy.interpolate import CubicSpline

from msrnoise import flowing, modal, noise_field
from msrnoise.mesh import slab_1d

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'scripts'/'salt_speed_model.py'


def load_script():
    """The script as a module; its folder is on the path meanwhile, as when it is started from the command line."""
    spec = importlib.util.spec_from_file_location('salt_speed_model_under_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name], path = module, list(sys.path)
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = path
    return module


sm = load_script()

DATASETS = ('1g-C1', '1g-C2', '1g-C3', '2g-C1', '2g-C2', '2g-C3')
SLIPS = {'slip-1': 1.0, 'slip-2': 2.0, 'slip-5': 5.0, 'slip-10': 10.0, 'slip-20': 20.0}
LAWS = ('calibration', 'control', 'fixed', *SLIPS, 'averaged')
USES = ('truth', 'record')
QUICK_KEY, FULL_KEY, DEVELOPMENT_KEY = 1, 2, 9
SENTENCES = (
    'All records are simulated and Gaussian, from the same linear model as the fit: those of the sets fixed and '
    'averaged on its mesh, all others on one twice as fine. The analyst knows the noise, the detectors, and the '
    'reactor exactly, and the source is white.',
    'The fitted speed is limited to 10 to 40 cm/s and the level to 0.1 to 10, by choice, while the second bubble '
    'class moves at up to 60 cm/s. At the end of the range an interval is narrow because the range ends.',
    'On a plant the check would also respond to every other misfit, and an alarm does not name its cause.',
    'The paper and this run use different random records, so their counts differ.')


# ---- the guard of the random numbers ----
OTHER_ROOT = 4242
_Seed = np.random.SeedSequence
KEYS = []                                      # every key that this process has asked for


class GuardedSeed(_Seed):
    """Refuses the published root, and every key but those of the quick version and of development."""
    def __init__(self, entropy=None, *, spawn_key=(), pool_size=4):
        if entropy != OTHER_ROOT or len(spawn_key) != 5 or spawn_key[0] not in (QUICK_KEY, DEVELOPMENT_KEY):
            raise AssertionError(f'the random numbers of the key {spawn_key} must not be drawn in a test')
        KEYS.append(tuple(spawn_key))
        super().__init__(entropy, spawn_key=spawn_key, pool_size=pool_size)


_leggauss = functools.cache(modal.leggauss)


def gauss(n):
    """The same nodes, not calculated thousands of times."""
    return tuple(v.copy() for v in _leggauss(n))


_critical, CRITICAL = flowing.critical_nu_sigma_f, {}


def critical(*args, **kw):
    """The same critical state, searched for once per reactor: it does not depend on the mesh."""
    key = pickle.dumps((args, kw))
    if key not in CRITICAL:
        CRITICAL[key] = _critical(*args, **kw)
    return copy.deepcopy(CRITICAL[key])


@pytest.fixture(scope='module', autouse=True)
def guarded():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(np.random, 'SeedSequence', GuardedSeed)
        patch.setattr(sm, 'SEED', OTHER_ROOT)
        patch.setattr(modal, 'leggauss', gauss)
        patch.setattr(flowing, 'critical_nu_sigma_f', critical)
        yield


PUBLISHED_ROOT = sm.SEED                       # read before the guard replaces it


def own_generator(branch, dataset, law, record, use):
    key = (branch, DATASETS.index(dataset), LAWS.index(law), record, USES.index(use))
    return np.random.Generator(np.random.PCG64(_Seed(OTHER_ROOT, spawn_key=key)))


def rng(i):
    """Random numbers of the tests themselves."""
    return np.random.Generator(np.random.PCG64(_Seed((777, i))))


def test_the_guard_refuses_the_numbers_of_the_full_version():
    for branch in (0, FULL_KEY):
        with pytest.raises(AssertionError, match='must not be drawn'):
            np.random.SeedSequence(OTHER_ROOT, spawn_key=(branch, 0, 0, 0, 0))
    with pytest.raises(AssertionError, match='must not be drawn'):
        np.random.SeedSequence(PUBLISHED_ROOT, spawn_key=(QUICK_KEY, 0, 0, 0, 0))
    with pytest.raises(AssertionError, match='must not be drawn'):
        sm.generator('full', '1g-C1', 'control', 0, 'truth')


# ---- settings ----
def test_seeds_and_plans():
    """Read, not drawn: the full version has the keys 2, the quick one 1, and development 9."""
    assert PUBLISHED_ROOT == 20261228
    assert sm.BRANCHES == dict(quick=QUICK_KEY, full=FULL_KEY, development=DEVELOPMENT_KEY)
    assert tuple(sm.DATASETS) == DATASETS and tuple(sm.LAWS) == LAWS and tuple(sm.USES) == USES
    assert sm.SLIPS == SLIPS and sm.FIXED == (20.0, 1.0)
    assert sm.FULL == dict(
        cells=dict(fit=1024, data=2048), pairs=dict(fit=2037, data=4079), tail=True, datasets=DATASETS,
        records={'calibration': 1999, 'control': 1000, 'fixed': 200, 'slip-1': 500, 'slip-2': 500, 'slip-5': 500,
                 'slip-10': 500, 'slip-20': 500, 'averaged': 400})
    assert sm.QUICK == dict(cells=dict(fit=256, data=512), pairs=dict(fit=40, data=40), tail=False,
                            datasets=('1g-C2',),
                            records={'calibration': 199, 'control': 100, 'slip-1': 100, 'slip-5': 100})
    assert tuple(sm.AVERAGED) == ('C3',) and sm.LIMIT_STRIDE == 5 and sm.CHECK['level'] == 0.05
    assert sm.LONG_SUM == 1000


def test_the_wording_of_the_four_sentences():
    """The only test that pins the words; the others ask where the script's sentences appear."""
    assert tuple(sm.SENTENCES) == SENTENCES


@pytest.mark.parametrize('options, mode', [([], 'full'), (['--quick'], 'quick')])
def test_the_mode_of_the_command(monkeypatch, tmp_path, options, mode):
    """Which plan and which keys the command hands on; nothing is calculated."""
    seen = []
    monkeypatch.setattr(sm, 'run', lambda *args: seen.append(args))
    assert sm.main(['run', '--out', str(tmp_path/'a'), '--jobs', '3', *options]) == 0
    plan = sm.QUICK if mode == 'quick' else sm.FULL
    assert seen == [(tmp_path/'a', plan, mode, plan['datasets'], 3)]
    assert sm.main(['run', '--out', str(tmp_path/'a'), '--only', '2g-C1', '1g-C3', *options]) == 0
    assert seen[1][1:4] == (plan, mode, ['2g-C1', '1g-C3']) and seen[1][4] >= 1


# ---- random numbers, truths, and bubble classes ----
def test_every_record_has_a_key_of_its_own():
    del KEYS[:]
    for name in DATASETS:
        for law in LAWS:
            for record in (0, 1, 7):
                for use in USES:
                    got = sm.generator('development', name, law, record, use).standard_normal(3)
                    want = own_generator(DEVELOPMENT_KEY, name, law, record, use).standard_normal(3)
                    assert np.array_equal(got, want), (name, law, record, use)
    assert len(KEYS) == len(set(KEYS)) == 6*9*3*2 and {k[0] for k in KEYS} == {DEVELOPMENT_KEY}
    sm.generator('quick', '1g-C2', 'control', 0, 'truth')
    assert KEYS[-1] == (QUICK_KEY, 1, 1, 0, 0)


def own_truth(branch, dataset, law, record):
    if law == 'fixed':
        return 20.0, 1.0
    a, b = own_generator(branch, dataset, law, record, 'truth').random(2)
    return 10.0*4.0**a, 0.1*100.0**b


def test_the_true_values():
    x = []
    for r in range(400):
        t = sm.draw_truth('development', '2g-C2', 'control', r)
        u, s = own_truth(DEVELOPMENT_KEY, '2g-C2', 'control', r)
        assert math.isclose(t['u'], u, rel_tol=1e-13) and math.isclose(t['s'], s, rel_tol=1e-13)
        assert math.isclose(t['lnu'], math.log(u), rel_tol=1e-13)
        assert abs(t['lns'] - math.log(s)) < 1e-13
        x.append((math.log(t['u']/10.0)/math.log(4.0), math.log(t['s']/0.1)/math.log(100.0)))
    x = np.array(x)
    assert x.min() >= 0.0 and x.max() <= 1.0
    assert all(scipy.stats.kstest(v, 'uniform').pvalue > 1e-3 for v in x.T)
    t = sm.draw_truth('development', '2g-C2', 'fixed', 3)
    assert (t['u'], t['s'], t['lnu'], t['lns']) == (pytest.approx(20.0, rel=1e-15), 1.0, math.log(20.0), 0.0)


def own_shares(u, slip):
    """The level of a class goes with its number of bubbles and the square of volume over speed."""
    speeds = Fraction(u), Fraction(u) + Fraction(slip)
    w = [Fraction(n, 10)*(Fraction(d, 100)**3/v)**2 for n, d, v in zip((6, 4), (5, 8), speeds)]
    return [float(v) for v in speeds], [float(v/sum(w)) for v in w]


@pytest.mark.parametrize('u, slip', [(10, 1), (20, 5), (20, 20), (37.5, 2), (40, 20)])
def test_the_two_bubble_classes(u, slip):
    speeds, shares = sm.two_classes(float(u), float(slip))
    want = own_shares(u, slip)
    assert speeds.tolist() == want[0] and speeds[0] == u                      # the first class moves with the salt
    assert np.allclose(shares, want[1], rtol=1e-14, atol=0.0)
    levels = sm.classes(f'slip-{slip}', dict(u=float(u), s=3.0))[1]
    assert np.allclose(levels, 3.0*np.array(want[1]), rtol=1e-14, atol=0.0)


@pytest.mark.parametrize('law', ['calibration', 'control', 'fixed', 'averaged'])
def test_one_class_elsewhere(law):
    speeds, levels = sm.classes(law, dict(u=17.0, s=0.4))
    assert speeds.tolist() == [17.0] and levels.tolist() == [0.4]


def test_the_covariance_of_the_drawn_coefficients():
    """20,000 draws at each of five frequencies: every entry of the covariance within five standard errors, for two
    classes of unequal level, and no correlation without the conjugate."""
    count, J, D, levels = 20000, 5, 7, np.array([4.0, 0.3])
    g = rng(1)
    z = (g.standard_normal((J, D, 2)) + 1j*g.standard_normal((J, D, 2)))*np.linspace(0.2, 1.0, J)[:, None, None]
    for j in range(J):
        y = sm.draw_coefficients(np.broadcast_to(z[j], (count, D, 2)), levels, rng(10 + j))
        assert y.shape == (count, D)
        want = np.eye(D) + sum(s*np.outer(z[j, :, c], z[j, :, c].conj()) for c, s in enumerate(levels))
        got = np.einsum('nd,ne->de', y, y.conj())/count
        power = np.sqrt(np.outer(np.diag(want).real, np.diag(want).real)/count)       # sd of an entry
        assert np.all(np.abs(got - want) <= 5.0*power)
        assert np.all(np.abs(np.einsum('nd,ne->de', y, y)/count) <= 5.0*math.sqrt(2.0)*power)
        assert np.all(np.abs(y.mean(axis=0)) <= 5.0*np.sqrt(np.diag(want).real/count))


# ---- an invented model with factors in closed form ----
J, D, TIME_S = 64, 48, 2**18/500.0
BIN = np.concatenate([[9, 12, 16, 20], np.linspace(25, 83, 10).astype(int), np.linspace(90, 500, 18).astype(int),
                      np.linspace(520, 2285, 32).astype(int)])                # 4, 10, 18, and 32 frequencies
OMEGA = 2.0*math.pi*BIN/TIME_S
BAND = np.repeat(np.arange(4), (4, 10, 18, 32))
HEIGHT = np.tile(np.linspace(8.0, 92.0, 6), 8)/2.0                            # detector 6 a + k
SIDE = np.repeat(1.0/(1.0 + 0.3*np.arange(8)), 6)
NOISE = np.linspace(0.5, 3.0, D)*1.0e-4                                       # power density of the detector noise


def invented(u, model='fit', order=0):
    """``z (J, D)``, or its derivative in ln u, of an invented reactor; ``(n, J, D)`` for n speeds."""
    out, u = 0.0, np.asarray(u, dtype=float)[..., None, None]
    late = 0.35 if model == 'fit' else 0.45
    for x, a in ((HEIGHT, 1.0), (HEIGHT + 6.0, late)):
        phase = OMEGA[:, None]*x/u
        out = out + a*np.exp(-1j*phase)*(1j*phase if order else 1.0)
    return 0.55*SIDE*out/(1.0 + (OMEGA[:, None]/6.0)**2)


def invented_table(model='fit'):
    range_ = (10.0, 40.0) if model == 'fit' else (10.0, 60.0)
    t = sm.disk_bins.FactorTable(OMEGA, NOISE, range_, 96)
    t.z[:] = invented(1.0/t.v, model).transpose(1, 0, 2)
    return t


@pytest.fixture(scope='module')
def tables():
    return invented_table(), invented_table('data')


@pytest.fixture(scope='module')
def errors(tables):
    return sm.precision(*tables, 1)                            # channel C2: detectors 18 to 23, and 20 alone


def outer(a, b):
    return a[:, :, None]*b[:, None, :].conj()


def dense_error(cov, du, others):
    """The standard error of ln u from covariances and their derivatives ``(J, D, D)``."""
    M = np.linalg.inv(cov)
    P = [np.matmul(M, v) for v in [du, *others]]
    F = np.array([[np.einsum('jab,jba->', p, q).real for q in P] for p in P])
    scale = 1.0/np.sqrt(np.diag(F))
    return math.sqrt(np.linalg.inv(F*np.outer(scale, scale))[0, 0])*scale[0]


def own_error(u, s, kind, detectors=slice(None), edge=math.inf, factor=0.0):
    on = OMEGA <= edge
    z, dz = invented(u)[on], invented(u, order=1)[on]
    a_all = (np.abs(z)**2).sum(axis=1)
    at = (np.abs(invented(u))**2).sum(axis=1)[np.argmin(np.abs(OMEGA - 0.5))]
    share, background = (np.abs(z)**2/a_all[:, None])[:, detectors], factor*s*at
    z, dz, x = z[:, detectors], dz[:, detectors], np.log(OMEGA[on])
    zz, unit = outer(z, z), np.eye(z.shape[1])
    du = s*(outer(dz, z) + outer(z, dz))
    bands = [(BAND[on] == b).astype(float)[:, None, None] for b in np.unique(BAND[on])]
    if kind == 'independent':
        own = share[:, :, None]*unit
        return dense_error(unit + background*own + s*zz, du, [zz] + [b*own for b in bands])
    pattern = zz/a_all[:, None, None]
    others = dict(level=[zz], known=[zz], smooth=[zz*(x**k)[:, None, None] for k in range(4)],
                  unknown=[zz] + [b*pattern for b in bands])[kind]
    return dense_error(unit + s*zz + background*pattern, du, others)


def own_constant(A):
    """The part of the divergence that does not depend on the law with one speed."""
    G = np.eye(A.shape[2]) + np.einsum('jdc,jde->jce', A.conj(), A)
    return float(((np.abs(A)**2).sum(axis=(1, 2)) - np.linalg.slogdet(G)[1]).sum())


def own_divergence(x, A, constant, factor=invented):
    """Of the law ``1 + s z z^H`` at ``x = (ln u, ln s)`` from the law ``1 + A A^H``."""
    z, s = factor(math.exp(x[0])), math.exp(x[1])
    a = (np.abs(z)**2).sum(axis=1)
    q = (np.abs(np.matmul(z.conj()[:, None, :], A))**2).sum(axis=(1, 2))
    return constant + float((np.log1p(s*a) - s*(a + q)/(1.0 + s*a)).sum())


def own_closest(A, start, factor=invented):
    r = min((scipy.optimize.minimize(own_divergence, (math.log(u), math.log(start[1])),
                                     args=(A, own_constant(A), factor), method='Nelder-Mead',
                                     bounds=[np.log([10.0, 40.0]), np.log([0.1, 10.0])],
                                     options=dict(xatol=1e-9, fatol=1e-13, maxiter=600)) for u in start[0]),
            key=lambda r: r.fun)
    return math.exp(r.x[0]), math.exp(r.x[1]), r.fun


def own_eigenvalues(u, s, A, factor=invented):
    z = factor(u)
    root = np.linalg.cholesky(np.eye(D) + s*outer(z, z))
    half = np.linalg.solve(root, np.concatenate([np.broadcast_to(np.eye(D), (J, D, D)), A], axis=2))
    return np.linalg.eigvalsh(np.matmul(half, half.conj().transpose(0, 2, 1)))


def factors(speeds, levels):
    return np.stack([math.sqrt(s)*invented(u, 'data') for u, s in zip(speeds, levels)], axis=2)


def test_standard_errors(errors):
    """Every kind of standard error at 20 cm/s and level 1 against Fisher matrices of the detectors."""
    p = errors
    assert (p['u'], p['s']) == (20.0, 1.0)
    assert p['band_edges_rad_s'] == [0.25, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 10.0, 27.4]
    close = lambda got, *args, **kw: got == pytest.approx(own_error(20.0, 1.0, *args, **kw), rel=1e-6)
    assert close(p['standard_error'], 'level') and close(p['smooth_spectrum'], 'smooth')
    assert close(p['six_detectors'], 'level', slice(18, 24)) and close(p['one_detector'], 'level', slice(20, 21))
    for e, v in zip(p['band_edges_rad_s'], p['by_band_edge']):
        assert close(v, 'level', edge=e)
    assert p['background']['power'] == [0.1, 1.0]
    for i, f in enumerate((0.1, 1.0)):
        for kind in ('unknown', 'known', 'independent'):
            assert close(p['background'][kind][i], kind, factor=f), (kind, f)
    assert p['standard_error'] < p['background']['known'][1] < p['background']['unknown'][1]


def test_spread_of_speeds_and_longer_records(errors):
    p = errors
    x = np.linspace(-3.0, 3.0, 41)
    w = np.exp(-0.5*x**2)/np.exp(-0.5*x**2).sum()
    assert [q['relative_sd'] for q in p['spread']] == [0.05, 0.1]
    for q in p['spread']:
        r = q['relative_sd']
        u = own_closest(factors(20.0*(1.0 + r*x), w), ((20.0,), 1.0))[0]
        assert q['fitted_u'] == pytest.approx(u, rel=1e-6)
        assert q['shift_in_standard_errors'] == pytest.approx(math.log(u/20.0)/own_error(20.0, 1.0, 'level'), rel=1e-4)
    speeds, shares = own_shares(20, 2)
    A = factors(speeds, shares)
    u, s, _f = own_closest(A, (speeds, 1.0))
    mu = own_eigenvalues(u, s, A).ravel()
    q = p['longer_records']
    assert (q['slip'], q['lengths']) == (2.0, [1, 4, 16, 64])
    assert q['limit'] == pytest.approx([sm.power(mu, k) for k in (1, 4, 16, 64)], abs=1e-6)
    assert all(0.05 <= a < b <= 1.0 for a, b in zip(q['limit'], q['limit'][1:]))


@pytest.mark.parametrize('u, s, slip', [(20.0, 1.0, 5.0), (14.0, 6.0, 20.0), (39.0, 9.5, 10.0)])
def test_closest_law_and_limit(tables, u, s, slip):
    """The last case has its closest law at the highest speed of the fit."""
    speeds, shares = own_shares(u, slip)
    levels = s*np.array(shares)
    A = factors(speeds, levels)
    starts = [u, float(np.dot(shares, speeds)), u + slip]
    p = sm.nearest(tables[0], A, starts, s)
    want = own_closest(A, ([min(v, 40.0) for v in starts], s))
    assert p['kl'] == pytest.approx(want[2], rel=1e-9) and p['kl'] == pytest.approx(
        own_divergence((math.log(p['u']), math.log(p['s'])), A, own_constant(A)), rel=1e-9)
    assert (p['u'], p['s']) == (pytest.approx(want[0], rel=1e-5), pytest.approx(want[1], rel=1e-5))
    assert p['at_bound'] == int(u == 39.0)
    grid = [own_divergence((a, b), A, own_constant(A)) for a in np.log(np.geomspace(10.0, 40.0, 40))
            for b in np.log(np.geomspace(0.1, 10.0, 15))]
    assert p['kl'] <= min(grid)
    mu = own_eigenvalues(p['u'], p['s'], A)
    got = sm.ratios(tables[0].whitened(p['u']), p['s'], A).reshape(J, -1)
    every = np.sort(np.concatenate([got, np.ones((J, D - got.shape[1]))], axis=1), axis=1)
    assert np.allclose(every, mu, rtol=0.0, atol=1e-10)
    limit = sm.limits(*tables, np.array(speeds), levels, starts)
    assert limit == [pytest.approx(sm.power(mu.ravel()), abs=1e-6)]


# ---- the power of the likelihood ratio ----
def test_power_with_equal_eigenvalues():
    """The ratio is then a gamma variable under both laws."""
    n = 12
    for m in (1.3, 2.5):
        for copies in (1, 3):
            law = scipy.stats.gamma(n*copies)
            assert sm.power(np.full(n, m), copies) == pytest.approx(law.sf(law.isf(0.05)/m), abs=1e-9)
            assert sm.power(np.full(n, 1.0/m), copies) == pytest.approx(law.cdf(law.ppf(0.05)*m), abs=1e-9)
    assert sm.power(np.ones(5)) == 0.05                        # equal laws: the false alarms themselves


def exponential_tail(weights, q):
    """``P(sum w E > q)`` for different ``w`` of both signs, by partial fractions."""
    w = [Fraction(v) for v in weights]
    up = q >= 0
    total = 0.0
    for i, a in enumerate(w):
        if (a > 0) == up:
            c = Fraction(1)
            for k, b in enumerate(w):
                if k != i:
                    c *= a/(a - b)
            total += float(c)*math.exp(-q/float(a))
    return total if up else 1.0 - total


def test_power_with_different_eigenvalues():
    mu = np.array([0.4, 0.5, 0.65, 0.8, 1.25, 1.5, 1.8, 2.2, 2.7, 3.3, 4.0, 5.0])
    null, true = (mu - 1.0)/mu, mu - 1.0
    q = scipy.optimize.brentq(lambda x: exponential_tail(null, x) - 0.05, -5.0, 30.0, xtol=1e-13)
    assert sm.power(mu) == pytest.approx(exponential_tail(true, q), abs=1e-8)
    tail = sm.ExponentialSum(true)
    for x in (-3.0, -0.5, 4.0, 20.0):
        assert tail.tail(x) == pytest.approx(exponential_tail(true, x), abs=1e-9)
    assert sm.power(mu, 2) == pytest.approx(sm.power(np.repeat(mu, 2)), abs=1e-9)


# ---- one fit ----
def rule(lo, hi, panels):
    """Panels of equal width with four Gauss points each."""
    t, w = np.polynomial.legendre.leggauss(4)
    e = np.linspace(lo, hi, panels + 1)
    h = np.diff(e)[:, None]
    return dict(x=(e[:-1, None] + 0.5*(t + 1.0)*h).ravel(), w=(0.5*w*h).ravel(), edges=e, panels=panels, nodes=4,
                lo=lo, hi=hi)


RANGES = np.log([10.0, 40.0]), np.log([0.1, 10.0])


def coarse_rules(refined=False, panels=(240, 60)):
    return tuple(rule(float(v[0]), float(v[1]), n*(2 if refined else 1)) for v, n in zip(RANGES, panels))


def finer_rules(refined=False):
    return coarse_rules(refined, (1000, 60))


def split_nodes(range_, at, panels):
    t, w = np.polynomial.legendre.leggauss(6)
    x, weight = [], []
    for lo, hi in ((range_[0], at), (at, range_[1])):
        e = np.linspace(lo, hi, panels + 1)
        h = np.diff(e)[:, None]
        x.append((e[:-1, None] + 0.5*(t + 1.0)*h).ravel())
        weight.append((0.5*w*h).ravel())
    return np.concatenate(x), np.concatenate(weight), 6*panels


def own_likelihood(factor, y, lnu, lns):
    """``(|ln u|, |ln s|)`` for records ``y`` over the noise and their ``factor``."""
    z = factor(np.exp(lnu))                                    # (|ln u|, J, D)
    a, p = (np.abs(z)**2).sum(axis=2), np.abs(np.einsum('ujd,jd->uj', z.conj(), y))**2
    out = np.empty((lnu.size, lns.size))
    for k, s in enumerate(np.exp(lns)):
        out[:, k] = (s*p/(1.0 + s*a) - np.log1p(s*a)).sum(axis=1)
    return out


def own_posterior(factor, y, lnu, lns, panels):
    """The nodes in ln u, the posterior under flat densities of ln u and ln S on both sets of nodes, and how many of
    them lie below ``lnu`` and below ``lns``."""
    (x, w, k), (xs, ws, ks) = split_nodes(RANGES[0], lnu, panels), split_nodes(RANGES[1], lns, 8)
    l = own_likelihood(factor, y, x, xs)
    m = np.exp(l - l.max())*np.outer(w, ws)
    return x, m/m.sum(), k, ks


def own_fit(factor, y, u, s, rules=None, panels=80):
    """The posterior, and the best nodes of the rules of the script's fit."""
    x, m, k, ks = own_posterior(factor, y, math.log(u), math.log(s), panels)
    mu = m.sum(axis=1)
    q = [r['x'] for r in (rules or coarse_rules)()]
    i, j = np.unravel_index(np.argmax(own_likelihood(factor, y, *q)), (q[0].size, q[1].size))
    side = lambda at, n: -1 if at == 0 else 1 if at == n - 1 else 0
    v = float(mu[:k].sum())

    def below(lnu):
        _x, m, k, _ks = own_posterior(factor, y, lnu, math.log(s), panels)
        return float(m[:k].sum())
    return dict(v=v, v_level=float(m[:, :ks].sum()), score=abs(2.0*v - 1.0), fit_u=math.exp(q[0][i]),
                fit_s=math.exp(q[1][j]), at_u=side(i, q[0].size), at_s=side(j, q[1].size),
                sd_lnu=math.sqrt(mu @ (x - mu @ x)**2), below=below)


def own_check(factor, y, u, s, speeds):
    """The largest standardized score of a little level at one of ``speeds``, from inverse covariance matrices, with
    the information shared with the fitted speed and level taken out."""
    h = 2.0e-3
    z = factor(u)
    stencil = ((-3, -1/60), (-2, 3/20), (-1, -3/4), (1, 3/4), (2, -3/20), (3, 1/60))
    dz = sum(c*factor(u*math.exp(k*h)) for k, c in stencil)/h
    M = np.linalg.inv(np.eye(z.shape[1]) + s*outer(z, z))
    My = np.einsum('jab,jb->ja', M, y)
    known = [s*outer(z, z), s*(outer(dz, z) + outer(z, dz))]
    score = lambda dC: float((np.einsum('ja,jab,jb->', My.conj(), dC, My) - np.einsum('jab,jba->', M, dC)).real)
    MD = [np.matmul(M, v) for v in known]
    F = np.array([[np.einsum('jab,jba->', p, q).real for q in MD] for p in MD])
    g = np.array([score(v) for v in known])
    k = factor(speeds)                                         # (speeds, J, D)
    Mk = np.einsum('jab,njb->nja', M, k)
    size = np.einsum('nja,nja->nj', k.conj(), Mk).real
    own = (size**2).sum(axis=1)
    cross = np.stack([np.einsum('nja,nja->n', Mk.conj(), np.einsum('jab,njb->nja', dC, Mk)).real for dC in known])
    change = np.linalg.solve(F, cross)
    left = own - (cross*change).sum(axis=0)
    gain = (np.abs(np.einsum('nja,ja->nj', k.conj(), My))**2 - size).sum(axis=1)
    on = left >= 1.0e-3*own
    return float(((gain - g @ change)[on]/np.sqrt(left[on])).max())


def compare(row, want, check=None, median=0.02):
    """``median``: how far from one half the posterior below the median may be: a narrow peak is as wide as a panel."""
    for k in ('v', 'v_level'):
        assert row[k] == pytest.approx(want[k], abs=2e-6)
    assert row['score'] == pytest.approx(want['score'], abs=4e-6)
    for k in ('fit_u', 'fit_s'):
        assert row[k] == pytest.approx(want[k], rel=1e-9)
    assert (row['at_u'], row['at_s']) == (want['at_u'], want['at_s'])
    assert want['below'](row['median_lnu']) == pytest.approx(0.5, abs=median)
    assert row['sd_lnu'] == pytest.approx(want['sd_lnu'], rel=1e-4)
    if check is not None:
        assert row['T'] == pytest.approx(check, rel=1e-6)


@pytest.mark.parametrize('u, s, second', [(18.0, 1.0, 0.0), (39.5, 3.0, 30.0)])
def test_the_fit_of_one_record(tables, u, s, second):
    """The coefficients carry the units of the noise, ``y`` times its amplitude; the noise differs by detector."""
    fit = tables[0]
    posterior = sm.disk_bins.BinPosterior(fit, rules=finer_rules)
    g = rng(int(u))
    n = lambda *shape: (g.standard_normal(shape) + 1j*g.standard_normal(shape))*math.sqrt(0.5)
    y = math.sqrt(s)*invented(u)*n(J, 1) + math.sqrt(second)*invented(12.0)*n(J, 1) + n(J, D)
    row = sm.fit_record(posterior, y*np.sqrt(NOISE), dict(lnu=math.log(u), lns=math.log(s)))
    want = own_fit(invented, y, u, s, finer_rules, 160)
    compare(row, want, own_check(invented, y, want['fit_u'], want['fit_s'], 1.0/fit.v), median=1e-3)
    assert 'T' not in sm.fit_record(posterior, y*np.sqrt(NOISE), dict(lnu=math.log(u), lns=math.log(s)), False)


# ---- ranks and counts ----
def test_ranks():
    for n, tail, want in ((1999, 10, 1800), (1999, 5, 1900), (199, 10, 180), (199, 5, 190), (39, 5, 38), (100, 10, 91)):
        x = rng(n).permutation(np.arange(1, n + 1))
        assert want == math.ceil(Fraction(100 - tail, 100)*(n + 1)) and sm.rank(x, tail) == want
    held = sm.covers(np.array([0.0, 0.0499999, 0.05, 0.5, 0.95, 0.9500001, 1.0]))
    assert held.tolist() == [False, False, True, True, True, False, False]


def invented_rows(law, n):
    """Rows as the fits give them. The scores and check values of the calibration are the numbers 1 to n over n, so
    that a rank shows in the threshold; the other sets hold both thresholds themselves."""
    g = rng(LAWS.index(law))
    order = g.permutation(n) + 1
    rows = []
    for r in range(n):
        u = float(g.uniform(10.0, 40.0))
        row = dict(u=u, s=float(g.uniform(0.1, 10.0)))
        if law in SLIPS:
            row.update(second_u=u + SLIPS[law], second_share=0.9)
        row.update(v=float(g.choice([0.01, 0.05, 0.3, 0.95, 0.97])), v_level=0.5, fit_u=u, fit_s=1.0,
                   at_u=int(g.integers(-1, 2)), at_s=int(g.integers(-1, 2)), median_lnu=math.log(u),
                   sd_lnu=float(g.choice([0.02, 0.05, 0.08])))
        row.update(score=float(order[r])/n, T=float(order[n - 1 - r])/n)
        if law != 'calibration':
            row.update(score=float(g.choice([0.2, 1800/1999, 1801/1999])),
                       T=float(g.choice([0.3, 1900/1999, 1901/1999])))
        rows.append(row)
    return rows


def own_counts(rows, score, check):
    out = {}
    for q in rows:
        holds, found = 0.05 <= q['v'] <= 0.95, q['T'] > check                  # a value at the threshold is no alarm
        for k, v in dict(records=True, covered=holds, conformal=q['score'] <= score, interval_not_above=q['v'] >= 0.05,
                         found=found, wrong=not holds, unseen=not holds and not found, not_found=not found,
                         covered_after=holds and not found, at_highest_u=q['at_u'] == 1, at_lowest_u=q['at_u'] == -1,
                         at_highest_s=q['at_s'] == 1, at_lowest_s=q['at_s'] == -1).items():
            out[k] = out.get(k, 0) + bool(v)
    return out


def test_thresholds_and_counts_of_a_data_set(monkeypatch):
    """1999 records with one speed set the thresholds: the 1800th score and the 1900th value of the check."""
    counts = {'calibration': 1999, 'control': 60, 'slip-1': 60, 'slip-2': 60, 'slip-5': 60, 'slip-20': 60}
    rows = {k: invented_rows(k, n) for k, n in counts.items()}
    asked = []
    monkeypatch.setattr(sm, 'build_tables', lambda *args: asked.append(args))
    monkeypatch.setattr(sm, '_record', lambda branch, name, law, r: dict(rows[law][r]))
    monkeypatch.setattr(sm, '_limit', lambda branch, name, law, r: r/1000.0)
    monkeypatch.setattr(sm, 'precision', lambda fit, data, channel: dict(channel=channel))
    fit = SimpleNamespace(omega=np.array([1.0, 6.0, 6.1]), whitened=lambda u: np.full((3, 2), u*1j))
    monkeypatch.setattr(sm, 'DATA', dict(fit=fit, data=None))
    out = sm.run_dataset('2g-C1', dict(records=dict(counts, averaged=5)), 'development', 1)
    assert asked == [(0, False, 1)] and list(out['sets']) == list(counts)       # no averaged spectrum outside C3
    assert out['thresholds'] == dict(conformal=1800/1999, check=1900/1999)
    assert (out['dataset'], out['seed'], out['precision']) == ('2g-C1', [OTHER_ROOT, DEVELOPMENT_KEY], dict(channel=0))
    assert tuple(out['sentences']) == tuple(sm.SENTENCES)
    assert out['signal_over_noise'] == dict(omega=[1.0, 6.0], u20=[800.0, 800.0], u25=[1250.0, 1250.0])
    for law, q in rows.items():
        got = out['sets'][law]
        want = own_counts(q, 1800/1999, 1900/1999)
        if law == 'control':
            want['resolved'] = sum(v['sd_lnu'] <= 0.05 for v in q)
        assert got['counts'] == want, law
        kept = {k: [v[k] for v in q] for k in q[0] if k not in ('v_level', 'sd_lnu')}
        if law == 'control':
            kept['sd_lnu'] = [v['sd_lnu'] if v['at_u'] == v['at_s'] == 0 else None for v in q]
        assert got['values'] == kept, law
        assert got.get('limit') == (None if law == 'calibration' else [r/1000.0 for r in range(0, 60, 5)])
        if law in SLIPS:
            near = [v for v in q if v['second_u'] <= 40.0]
            assert 0 < len(near) < 60
            assert got['counts_second_class_within_range'] == own_counts(near, 1800/1999, 1900/1999)
        apart = 'median_distance_of_classes_in_sd'
        assert (apart in got) == (law in ('slip-1', 'slip-2'))                  # the slips up to 2 cm/s
    for law in ('slip-1', 'slip-2'):
        near = [math.log(v['second_u']/v['u'])/v['sd_lnu'] for v in rows[law] if v['second_u'] <= 40.0]
        assert out['sets'][law][apart] == pytest.approx(float(np.median(near)), rel=1e-12)
    of_calibration = out['sets']['calibration']['counts']
    assert (of_calibration['found'], of_calibration['conformal']) == (99, 1800)


# ---- the command on a tiny model ----
class StandIn:
    """A part of the library with some of its members replaced."""
    def __init__(self, original, **changes):
        self.__dict__.update(changes, original=original)

    def __getattr__(self, name):
        return getattr(self.__dict__['original'], name)


CENTERS, LOW = np.array([0.1, 0.7, 3.0, 16.0]), np.array([0.1, 0.7, 3.0, 16.0, 28.0])
CELLS = dict(fit=16, data=32)
TINY = dict(cells=CELLS, pairs=dict(fit=6, data=8), tail=False, datasets=('1g-C2', '1g-C3'),
            records={'calibration': 39, 'control': 4, 'fixed': 3, 'slip-1': 2, 'slip-20': 6, 'averaged': 2})


def make_tiny(patch):
    patch.setattr(sm, 'disk_speed', StandIn(sm.disk_speed, block_omegas=lambda: CENTERS.copy(), N_BLOCKS=4,
                                            BLOCK_L=(4, 10, 18, 32)))
    patch.setattr(sm, 'disk_bins', StandIn(sm.disk_bins, bin_omegas=lambda: OMEGA.copy(), low_omegas=lambda: LOW.copy(),
                                           LOW_PAIRS=3, graded_rules=coarse_rules))
    patch.setattr(sm, 'QUICK', TINY)


@pytest.fixture(scope='module')
def tiny(tmp_path_factory, guarded):
    """The command with one process and with two, on one group, channels C2 and C3."""
    base = tmp_path_factory.mktemp('speed')
    written, texts = [], []
    with pytest.MonkeyPatch.context() as patch:
        make_tiny(patch)
        write = sm.write_json

        def noted(path, doc):
            written.append((path.name, sorted(p.name for p in path.parent.iterdir())))
            write(path, doc)
        patch.setattr(sm, 'write_json', noted)
        patch.setattr('builtins.print', lambda *args, **kw: texts.append(' '.join(map(str, args))))
        del KEYS[:]
        codes = [sm.main(['run', '--quick', '--out', str(base/'one'), '--jobs', '1'])]
        keys, state = list(KEYS), {k: dict(v) for k, v in sm.STATE.items()}
        codes.append(sm.main(['run', '--quick', '--out', str(base/'two'), '--jobs', '2']))
    yield SimpleNamespace(base=base, codes=codes, written=written, text='\n'.join(texts), keys=keys, state=state,
                          docs={n: json.loads((base/'one'/f'{n}.json').read_text()) for n in TINY['datasets']})
    sm.STATE.clear()
    sm.DATA.clear()


def test_files_are_equal_for_one_and_two_processes(tiny):
    assert tiny.codes == [0, 0], tiny.text
    names = ['1g-C2.json', '1g-C3.json', 'settings.json']
    for run in ('one', 'two'):
        assert sorted(p.name for p in (tiny.base/run).iterdir()) == names
    for name in names[:2]:
        assert (tiny.base/'one'/name).read_bytes() == (tiny.base/'two'/name).read_bytes()
    a, b = (json.loads((tiny.base/run/'settings.json').read_text()) for run in ('one', 'two'))
    assert (a['processes'], b['processes']) == (1, 2)
    for k in ('mode', 'seed', 'branch', 'datasets', 'plan', 'sentences', 'versions'):
        assert a[k] == b[k], k


def test_settings_are_written_last(tiny):
    """The file shows that a directory is complete."""
    assert tiny.written == [('1g-C2.json', []), ('1g-C3.json', ['1g-C2.json']),
                            ('settings.json', ['1g-C2.json', '1g-C3.json'])]*2
    q = json.loads((tiny.base/'one'/'settings.json').read_text())
    assert (q['mode'], q['seed'], q['branch'], q['datasets']) == ('quick', OTHER_ROOT, QUICK_KEY, ['1g-C2', '1g-C3'])
    assert q['plan'] == {k: v for k, v in TINY.items() if k != 'datasets'}
    assert set(q['times']) == {'kernels 1g', '1g-C2', '1g-C3'}
    assert set(q['versions']) == {'python', 'numpy', 'scipy', 'msrnoise'}


def test_the_four_sentences_are_in_the_output(tiny):
    assert len(set(sm.SENTENCES)) == 4
    for text in sm.SENTENCES:
        assert tiny.text.count(text) == 2                      # once per run
        for name in ('1g-C2', '1g-C3', 'settings'):
            assert text in json.loads((tiny.base/'one'/f'{name}.json').read_text())['sentences']


def test_the_keys_of_a_run(tiny):
    """Truth and record of every record, and the truth again for every fifth limit; the quick version's keys only."""
    want = {(QUICK_KEY, d, LAWS.index(law), r, use) for d, name in ((1, 'C2'), (2, 'C3'))
            for law, n in TINY['records'].items() if law != 'averaged' or name == 'C3'
            for r in range(n) for use in (0, 1)}
    assert set(tiny.keys) == want
    assert len([k for k in tiny.keys if k[4] == 1]) == len({k for k in want if k[4] == 1})


def own_weights(omega, u, cells):
    """The salt carries the bubbles: the mean of exp(-i omega x/u) over each cell."""
    u = np.asarray(u, dtype=float)[..., None]
    x, half = (np.arange(cells) + 0.5)*100.0/cells, 0.5*omega*100.0/cells/u
    return np.exp(-1j*omega*x/u)*np.sin(half)/half              # (cells,), or (n, cells) for n speeds


def own_detectors():
    return modal.standoff_array(100.0, 8, 6, 30.0, groups=None, normalization='own')


def own_disk(cells):
    q = noise_field.C8_MEDIA['msr_1g_flowing']
    return modal.disk_system(75.0, slab_1d(100.0, cells), dict(q['medium']),
                             [dict(p) for p in q['precursors']], 8.0, 1.0, verified_band_rad_s=(0.1, 1.0e+3),
                             left='zero_flux', right='zero_flux')


@functools.cache
def static_reading(cells):
    return np.abs(modal.disk_static_readings(own_disk(cells), own_detectors()))


def own_noise(tiny, model):
    """A share of one over the static reading; the median over the detectors is 1 % of the signal at 0.3 rad/s."""
    st = tiny.state[model]
    signal = sum(np.abs(st['full'][-1][c] @ own_weights(0.3, 20.0, CELLS[model]))**2 for c in range(3))
    static = static_reading(CELLS[model])
    return 0.01/np.median(1.0/(static*signal))/static


def own_model(tiny, model, channel):
    """``factor(u) (J, D)`` over the noise from the kernels of the run: the first modes, and what is missing."""
    st, noise = tiny.state[model], own_noise(tiny, model)
    low, full = st['low'][:, channel], st['full'][:4, channel]
    K = CubicSpline(LOW, low)(OMEGA) + CubicSpline(np.log(CENTERS), full - low[:4])(np.log(OMEGA))
    cells = CELLS[model]
    return lambda u: np.stack([own_weights(w, u, cells) @ K[j].T for j, w in enumerate(OMEGA)], axis=-2)/np.sqrt(noise)


def own_averaged(tiny, channel):
    K, noise = tiny.state['fit']['full'][:, channel], own_noise(tiny, 'fit')
    return lambda u: np.stack([own_weights(CENTERS[b], u, 16) @ K[b].T for b in BAND], axis=-2)/np.sqrt(noise)


def test_the_kernels_and_the_noise_of_a_run(tiny):
    shapes = [modal.disk_channel(r, t, 1.0) for r, t in ((67.5, 0.0), (60.0, 135.0), (37.5, 270.0))]
    detectors = own_detectors()
    for model, cells in CELLS.items():
        st, disk = tiny.state[model], own_disk(cells)
        assert st['low'].shape == (5, 3, 48, cells) and st['full'].shape == (5, 3, 48, cells)
        void = noise_field.void_terms(disk.fundamental, c_f=0.0, c_r=0.0)
        most = dict(fit=6, data=8)[model]
        for part, i, omega, modes in (('low', 1, 0.7, 3), ('full', 4, 0.3, most), ('full', 3, 16.0, most)):
            K = modal.disk_element_kernels(disk, detectors, void, shapes, omega, n_modes=modes, kummer=False)
            assert np.allclose(st[part][i], K, rtol=0.0, atol=1e-12*np.abs(K).max()), (model, part, i)
        assert np.allclose(st['noise'], own_noise(tiny, model), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('medium, tail', [('1g', True), ('2g', True), ('1g', False)])
def test_the_kernels_that_a_plan_asks_for(monkeypatch, medium, tail):
    """Every frequency of both models once, each model with its own mesh and number of modes, and the noise from the
    kernel at 0.3 rad/s; the sums over the modes are not calculated."""
    asked, built = [], []

    def make(name, model, n):
        built.append((name, model, n))
        return own_disk(n)

    def kernels(disk, detectors, void, shapes, omega, n_modes=None, kummer=True, **more):
        cells = disk.mesh.n_cells
        asked.append((cells, float(omega), n_modes, kummer))
        return np.full((3, 48, cells), 1.0 + omega, dtype=complex)
    make_tiny(monkeypatch)
    monkeypatch.setattr(sm, 'STATE', {})
    monkeypatch.setattr(sm, 'DATA', {})
    monkeypatch.setattr(sm, 'disk_speed', StandIn(sm.disk_speed, make_disk=make,
                                                  detectors=lambda name: own_detectors()))
    monkeypatch.setattr(modal, 'disk_element_kernels', kernels)
    sm.build_kernels(medium, dict(TINY, pairs=dict(fit=21, data=43), tail=tail), 1)
    assert sorted(built) == [(medium, 'data', 32), (medium, 'fit', 16)]
    want = [(n, w, modes, tail) for n, modes in ((16, 21), (32, 43)) for w in (*CENTERS, 0.3)]
    want += [(n, w, 3, False) for n in (16, 32) for w in LOW]
    assert sorted(asked) == sorted(want)
    for model, n in CELLS.items():
        st = sm.STATE[model]
        assert np.array_equal(st['full'][:, 1, 7, 2], 1.0 + np.append(CENTERS, 0.3))
        assert np.array_equal(st['low'][:, 2, 0, n - 1], 1.0 + LOW)
        assert np.allclose(st['noise'], own_noise(SimpleNamespace(state=sm.STATE), model), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('modes, sizes', [(40, [(48, 6)]), (41, [(12, 2)]*4)])
def test_a_long_sum_in_four_calls_gives_the_same_bits(monkeypatch, modes, sizes):
    """Above a number of modes, here 40 and not 1000, 12 detectors at a time, at no more than two heights, since a call
    needs memory for every height; every number is that of one call with all 48 in their order. (The arrays are small
    enough for one thread; with several, long sums differ in the last bits.)"""
    disk, detectors, kernels, seen = own_disk(16), own_detectors(), modal.disk_element_kernels, []

    def noted(disk, some, *args, **kw):
        seen.append((len(some), len({d.z_cm for d in some})))
        return kernels(disk, some, *args, **kw)
    out = np.full((2, 3, 48, 16), np.nan, dtype=complex)
    monkeypatch.setattr(sm, 'LONG_SUM', 40)
    monkeypatch.setattr(sm, 'STATE', dict(fit=dict(disk=disk, detectors=detectors, omega_full=[0.3, 3.0], full=out)))
    monkeypatch.setattr(modal, 'disk_element_kernels', noted)
    sm._kernel('fit', 'full', 1, modes, False)
    want = kernels(disk, detectors, sm.disk_speed.terms(disk), sm.disk_speed.channel_shapes(), 3.0, n_modes=modes,
                   kummer=False)
    assert seen == sizes and np.array_equal(out[1], want) and np.isnan(out[0]).all()
    assert len({v.tobytes() for v in np.moveaxis(want, 1, 0)}) == 48                  # a wrong place would show


@pytest.mark.parametrize('only', [(), ('2g-C3', '1g-C1'), ('2g-C2',)])
def test_every_data_set_has_the_kernels_of_its_medium(monkeypatch, tmp_path, only):
    """All six data sets, or those of ``--only``: one group first, then two, each file under its name. The full version
    is asked for, but the model, the records, and the fits are left out, so that nothing is drawn."""
    steps = []
    monkeypatch.setattr(sm, 'build_kernels', lambda medium, *args: steps.append(medium))
    monkeypatch.setattr(sm, 'signals', lambda: dict(medium=steps.count('1g') + 2*steps.count('2g')))
    monkeypatch.setattr(sm, 'run_dataset', lambda name, *args: steps.append(name) or dict(dataset=name))
    names, out = only or DATASETS, tmp_path/'new'
    assert sm.main(['run', '--out', str(out), '--jobs', '1', *(['--only', *only] if only else [])]) == 0
    assert steps == [v for medium in ('1g', '2g') if any(n.startswith(medium) for n in names)
                     for v in (medium, *(n for n in DATASETS if n in names and n.startswith(medium)))]
    assert sorted(p.name for p in out.iterdir()) == sorted([*(f'{n}.json' for n in names), 'settings.json'])
    for n in names:
        doc = json.loads((out/f'{n}.json').read_text())
        assert (doc['dataset'], doc['mode']) == (n, 'full')
    assert json.loads((out/'settings.json').read_text())['datasets'] == [n for n in DATASETS if n in names]


def test_the_signal_of_all_channels(tiny):
    st = tiny.state['fit']
    omegas = np.concatenate([[0.3, 0.2344*2.0*math.pi], np.linspace(math.pi, 4.0*math.pi, 200)])
    total = 0.0
    for c in range(3):
        low = st['low'][:, c]
        K = CubicSpline(LOW, low)(omegas) + CubicSpline(np.log(CENTERS), st['full'][:4, c] - low[:4])(np.log(omegas))
        total = total + np.abs(np.stack([k @ own_weights(w, 20.0, 16) for w, k in zip(omegas, K)]))**2
    want = {'at_0.3_rad_s': np.median(total[0]), 'at_0.2344_hz': np.median(total[1]),
            'mean_0.5_to_2_hz': np.median(total[2:].mean(axis=0))}
    for doc in tiny.docs.values():
        assert doc['signal_of_all_channels'] == {k: pytest.approx(v, rel=1e-9) for k, v in want.items()}


CASES = [('1g-C2', 'calibration', 0), ('1g-C2', 'control', 3), ('1g-C2', 'slip-1', 1), ('1g-C2', 'slip-20', 0),
         ('1g-C3', 'fixed', 2), ('1g-C3', 'slip-20', 5), ('1g-C3', 'averaged', 1)]


@pytest.mark.parametrize('name, law, r', CASES)
def test_records_of_a_run_drawn_and_fitted_again(tiny, name, law, r):
    """One speed at a fixed value comes from the coarser model, every other record from the finer one; the fit uses
    the coarser one, or a spectrum averaged over bands."""
    q, channel = tiny.docs[name]['sets'][law]['values'], int(name[-1]) - 1
    row = {k: v[r] for k, v in q.items()}
    u, s = own_truth(QUICK_KEY, name, law, r)
    assert (row['u'], row['s']) == (pytest.approx(u, rel=1e-13), pytest.approx(s, rel=1e-13))
    speeds, shares = own_shares(u, SLIPS[law]) if law in SLIPS else ([u], [1.0])
    if law in SLIPS:
        assert row['second_u'] == pytest.approx(speeds[1], rel=1e-14)
        assert row['second_share'] == pytest.approx(shares[1], rel=1e-12)
    fit = own_model(tiny, 'fit', channel)
    source = fit if law in ('fixed', 'averaged') else own_model(tiny, 'data', channel)
    n = own_generator(QUICK_KEY, name, law, r, 'record').standard_normal((J, len(speeds) + D, 2))
    n = (n[:, :, 0] + 1j*n[:, :, 1])*math.sqrt(0.5)             # one number per class, then one per detector
    y = sum(math.sqrt(s*p)*source(v)*n[:, [c]] for c, (v, p) in enumerate(zip(speeds, shares))) + n[:, len(speeds):]
    if source is not fit:                                       # each model carries its own noise density
        y = y*np.sqrt(own_noise(tiny, 'data')/own_noise(tiny, 'fit'))
    own = own_averaged(tiny, channel) if law == 'averaged' else fit
    want = own_fit(own, y, u, s)
    nodes = 0.5*(1/40 + 1/10) + 0.5*(1/10 - 1/40)*np.cos((2*np.arange(192) + 1)*math.pi/384)
    compare(dict(row, v_level=want['v_level'], sd_lnu=row.get('sd_lnu') or want['sd_lnu']), want,
            None if law == 'averaged' else own_check(fit, y, want['fit_u'], want['fit_s'], 1.0/nodes))
    assert ('T' in row) == (law != 'averaged') and ('sd_lnu' in row) == (law in ('control', 'fixed'))


@pytest.mark.parametrize('law', ['control', 'slip-20'])
def test_limits_of_a_run(tiny, law):
    """The limit of the first record: its own law on the finer model against the closest law of the fit."""
    u, s = own_truth(QUICK_KEY, '1g-C3', law, 0)
    speeds, shares = own_shares(u, 20.0) if law == 'slip-20' else ([u], [1.0])
    fit, data = own_model(tiny, 'fit', 2), own_model(tiny, 'data', 2)
    A = np.stack([math.sqrt(s*p)*data(v) for v, p in zip(speeds, shares)], axis=2)
    best = own_closest(A, ([min(v, 40.0) for v in (u, float(np.dot(speeds, shares)), speeds[-1])], s), fit)
    want = sm.power(own_eigenvalues(best[0], best[1], A, fit).ravel())
    assert tiny.docs['1g-C3']['sets'][law]['limit'][0] == pytest.approx(want, abs=1e-6)


def test_thresholds_and_counts_of_a_run(tiny):
    for name, doc in tiny.docs.items():
        sets = {law: [dict(zip(q['values'], v)) for v in zip(*q['values'].values())] for law, q in doc['sets'].items()}
        assert {k: len(v) for k, v in sets.items()} == {k: n for k, n in TINY['records'].items()
                                                         if k != 'averaged' or name == '1g-C3'}
        score, check = (sorted(v[k] for v in sets['calibration'])[i - 1] for k, i in (('score', 36), ('T', 38)))
        assert doc['thresholds'] == dict(conformal=score, check=check)
        for law, rows in sets.items():
            got = dict(doc['sets'][law]['counts'])
            got.pop('resolved', None)
            assert got == (own_counts(rows, score, check) if law != 'averaged'
                           else dict(records=2, covered=sum(0.05 <= v['v'] <= 0.95 for v in rows)))
        assert (doc['mode'], doc['seed'], doc['dataset']) == ('quick', [OTHER_ROOT, QUICK_KEY], name)
        limit = doc['sets']['slip-20']['limit']
        assert len(limit) == 2 and all(0.0 <= v <= 1.0 for v in limit)


def test_only_one_data_set(tiny, monkeypatch, capsys):
    """A data set does not depend on the others of the run. The kernels of the first run are used again."""
    make_tiny(monkeypatch)
    monkeypatch.setattr(sm, 'STATE', tiny.state)
    monkeypatch.setattr(sm, 'build_kernels', lambda *args: None)
    out = tiny.base/'only'
    assert sm.main(['run', '--quick', '--out', str(out), '--only', '1g-C3', '--jobs', '1']) == 0
    assert sorted(p.name for p in out.iterdir()) == ['1g-C3.json', 'settings.json']
    assert (out/'1g-C3.json').read_bytes() == (tiny.base/'one'/'1g-C3.json').read_bytes()
    assert json.loads((out/'settings.json').read_text())['datasets'] == ['1g-C3']
    text = capsys.readouterr().out
    assert all(v in text for v in sm.SENTENCES)


# ---- processes and memory ----
@pytest.fixture
def machine(monkeypatch, tmp_path):
    """Another machine: ``machine(path, text)`` writes a file of /proc or of the control groups; 16 GB are free."""
    def put(path, text):
        file = tmp_path/path.lstrip('/')
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    monkeypatch.setattr(sm, 'Path', lambda path: tmp_path/str(path).lstrip('/'))
    monkeypatch.setattr(sm, 'CGROUPS', tmp_path/'sys/fs/cgroup')
    put('/proc/meminfo', 'MemTotal:       32000000 kB\nMemFree:         1000000 kB\nMemAvailable:   15625000 kB\n')
    put('/proc/self/cgroup', '0::/\n')
    return put


def group(put, folder, limit, used, cache, old=False):
    """A control group with a limit; ``cache``: file pages that the system can take back."""
    names = ('limit_in_bytes', 'usage_in_bytes', 'stat') if old else ('max', 'current', 'stat')
    for name, text in zip(names, (limit, used, f'anon 5\ninactive_file {cache}\nactive_file 7')):
        put(f'/sys/fs/cgroup/{folder}/memory.{name}', f'{text}\n')


def test_memory_without_a_control_group(machine):
    assert sm.memory_at_hand() == pytest.approx(16.0, rel=1e-12)
    machine('/proc/self/cgroup', '0::/user.slice/a.scope\n')                        # a group that cannot be seen
    assert sm.memory_at_hand() == pytest.approx(16.0, rel=1e-12)
    group(machine, 'user.slice/a.scope', 'max', 3*10**9, 10**9)                      # one without a limit
    assert sm.memory_at_hand() == pytest.approx(16.0, rel=1e-12)


@pytest.mark.parametrize('where, limits, want', [
    ('job/step', {'job/step': 8}, 6.0), ('job/step', {'job': 8, 'job/step': 'max'}, 6.0), ('job/step', {'job': 8}, 6.0),
    ('job/step', {'job': 6, 'job/step': 12}, 4.0), ('job/step', {'job': 12, 'job/step': 6}, 4.0),
    ('', {'': 5}, 3.0), ('job/step', {'': 5, 'job/step': 'max'}, 3.0), ('job', {'job': 40}, 16.0),
    ('job', {'job': 1}, 0.0), ('job', {'other': 4}, 16.0)])
def test_memory_in_a_control_group(machine, where, limits, want):
    """In GB: the smallest rest of the group and of all groups above it. 3 GB are used, of which 1 can be taken back."""
    for old in (None, 'memory', 'hugetlb,memory'):               # the older kind names what a group controls
        machine('/proc/self/cgroup', f'4:cpu,cpuacct:/x\n3:{old}:/{where}\n0::/\n' if old else f'0::/{where}\n')
        for folder, limit in limits.items():
            if old:                                        # the older kind has a very large number for no limit
                limit = 9223372036854771712 if limit == 'max' else limit*10**9
                group(machine, f'memory/{folder}', limit, 3*10**9, 10**9, True)
            else:
                group(machine, folder, limit if limit == 'max' else limit*10**9, 3*10**9, 10**9)
        assert sm.memory_at_hand() == pytest.approx(want, rel=1e-12), old
        if not old:                                        # the second round must not see the first one's files
            for folder in limits:
                for name in ('max', 'current', 'stat'):
                    (sm.CGROUPS/folder/f'memory.{name}').unlink()


def test_the_default_number_of_processes(monkeypatch):
    """All together need 5 GB and each process 1.2 GB, in the quick version 2 GB and 0.5 GB."""
    monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: set(range(8)))
    for free, full, quick in ((0.0, 1, 1), (2.9, 1, 1), (5.0, 1, 6), (6.3, 1, 8), (8.7, 3, 8), (14.5, 7, 8),
                              (14.7, 8, 8), (500.0, 8, 8)):
        monkeypatch.setattr(sm, 'memory_at_hand', lambda free=free: free)
        assert (sm.default_jobs('full'), sm.default_jobs('quick')) == (full, quick), free
    assert all(f'{v:g} GB' in sm.__doc__ for pair in sm.MEMORY_GB.values() for v in pair)


@pytest.mark.parametrize('options, mode', [([], 'full'), (['--quick'], 'quick')])
def test_the_number_of_processes_of_the_command(monkeypatch, tmp_path, options, mode):
    """The default by the version that runs; a given number is taken as it is."""
    seen, asked = [], []
    monkeypatch.setattr(sm, 'run', lambda *args: seen.append(args[4]))
    monkeypatch.setattr(sm, 'default_jobs', lambda name: asked.append(name) or 5)
    start = ['run', '--out', str(tmp_path/'a'), *options]
    assert sm.main([*start, '--jobs', '1']) == sm.main([*start, '--jobs', '300']) == 0
    assert (seen, asked) == ([1, 300], [])
    assert sm.main(start) == 0 and (seen, asked) == ([1, 300, 5], [mode])


def ended(*args):
    """A process that the system ends, as when the memory runs out; never the one that runs the tests."""
    if os.getpid() != TESTS:
        os.kill(os.getpid(), signal.SIGKILL)
    raise AssertionError('not in a process of its own')


TESTS = os.getpid()


def test_a_process_that_the_system_ends(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sm, 'build_kernels', lambda *args: sm.parallel(ended, [(1,), (2,), (3,)], 2))
    out = tmp_path/'new'
    assert sm.main(['run', '--quick', '--out', str(out), '--jobs', '2']) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith('error: ') and 'memory' in captured.err and '--jobs' in captured.err
    assert list(out.iterdir()) == [] and 'written' not in captured.out


# ---- refusals ----
@pytest.fixture
def nothing_runs(monkeypatch):
    """No model is built and no record drawn, whatever the script lets pass."""
    started = []
    for name in ('build_kernels', 'signals', 'run_dataset'):
        monkeypatch.setattr(sm, name, lambda *args, name=name: started.append(name))
    monkeypatch.setattr(sm, 'write_json', lambda *args: started.append('write_json'))
    return started


@pytest.mark.parametrize('options', [['--quick'], []])
def test_an_existing_directory_is_refused(nothing_runs, tmp_path, capsys, options):
    (tmp_path/'result.txt').write_text('kept')
    assert sm.main(['run', '--out', str(tmp_path), '--jobs', '1', *options]) == 2
    assert nothing_runs == [] and [p.name for p in tmp_path.iterdir()] == ['result.txt']
    captured = capsys.readouterr()
    assert captured.err.startswith('error: FileExistsError') and 'written' not in captured.out


@pytest.mark.parametrize('arguments', [
    ['run', '--out', 'OUT', '--only', '3g-C1'], ['run', '--out', 'OUT', '--only', '1g-C1', 'c2'],
    ['run', '--out', 'OUT', '--only'], ['run', '--out', 'OUT', '--jobs', '0'],
    ['run', '--out', 'OUT', '--jobs', 'many'], ['run'], [], ['draw', '--out', 'OUT']])
def test_wrong_input_is_refused(nothing_runs, tmp_path, capsys, arguments):
    out = tmp_path/'new'
    with pytest.raises(SystemExit) as stop:
        sm.main([str(out) if a == 'OUT' else a for a in arguments])
    assert stop.value.code == 2 and nothing_runs == [] and not out.exists()
    assert 'error' in capsys.readouterr().err


def test_an_error_gives_no_settings(monkeypatch, tmp_path, capsys):
    def fails(*args):
        raise ValueError('no result')
    monkeypatch.setattr(sm, 'build_kernels', fails)
    assert sm.main(['run', '--quick', '--out', str(tmp_path/'new'), '--jobs', '1']) == 2
    assert list((tmp_path/'new').iterdir()) == [] and 'ValueError: no result' in capsys.readouterr().err


def test_a_file_holds_finite_numbers_and_is_not_written_twice(tmp_path):
    doc = dict(a=[1.0, 0.1], b=dict(c=None))
    sm.write_json(tmp_path/'a.json', doc)
    assert json.loads((tmp_path/'a.json').read_text()) == doc
    with pytest.raises(FileExistsError):
        sm.write_json(tmp_path/'a.json', doc)
    with pytest.raises(ValueError):
        sm.write_json(tmp_path/'b.json', dict(a=math.nan))


def test_the_command_line():
    """Started as a program: the help text, and exit code 2 for a wrong number of processes."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT/'src'), os.environ.get('PYTHONPATH', '')]))
    call = lambda *args: subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env,
                                        timeout=60)
    r = call('--help')
    assert r.returncode == 0 and 'exit code' in r.stdout.lower()
    assert all(v in r.stdout for v in ('--out', '--quick', '--only', '--jobs'))
    words = ' '.join(r.stdout.split())                  # the processor time that the full and the quick run take
    assert 'about 27 hours of processor time' in words and 'about 20 minutes of processor time' in words
    assert call('run', '--quick', '--out', 'never-made', '--jobs', '0').returncode == 2
