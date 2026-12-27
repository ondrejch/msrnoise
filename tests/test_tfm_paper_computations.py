"""Computations behind the comparison of a rerun (``scripts/tfm_paper_numbers.py``, ``scripts/tfm_paper_diffusion.py``)
that the whole program shows only in its results, or that need more than a table of runs.

Every expected value is worked out here without the program: from matrices with known eigenvectors, from small systems
that ``numpy`` solves directly, from the exact values of an infinite medium, and from tables of production that made-up
state points are written from. No transport, no record of our runs, and no ``openmc`` package: a stand-in takes its place.
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import math
import sys
import types
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import tfm_paper_runs as made
import test_tfm_openmc_reader as exports
from tfm_paper_runs import DECAY, SERIES, TwoModes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import tfm_paper_diffusion as D  # noqa: E402
import tfm_paper_numbers as N  # noqa: E402


def standard_error(x):
    x = np.asarray(x, dtype=float)
    return math.sqrt(((x - x.mean()) ** 2).sum() / (len(x) * (len(x) - 1)))


# --------------------------------------------------------------- small pieces

def test_standard_errors_and_offsets():
    a, b = [1.0, 2.0, 6.0], [2.0, 2.5, 3.0]                        # variances 7 and 1/4, means 3 and 5/2
    assert N.se(a) == pytest.approx(math.sqrt(7 / 3), rel=1e-15) and N.sd(a) == pytest.approx(math.sqrt(7), rel=1e-15)
    assert N.offset(a, b) == pytest.approx(0.2, rel=1e-14)
    assert N.offset_se(a, b) == pytest.approx(math.sqrt(7 / 3 + 1 / 12) / 2.5, rel=1e-14)
    assert N.z_of(a, b) == pytest.approx(0.5 / math.sqrt(7 / 3 + 1 / 12), rel=1e-14)
    # paired: the differences -1, -0.5, 3 have the mean 0.5 and the variance 4.75
    assert N.paired_z(a, b) == pytest.approx(0.5 / math.sqrt(4.75 / 3), rel=1e-14)
    np.testing.assert_allclose(N.step(a, b), [-0.5, -0.2, 1.0], rtol=1e-14)
    value, error = N.jackknife_of(lambda i: np.mean(np.array(a)[i]) ** 2, 3)
    assert value == pytest.approx(9.0) and error == pytest.approx(standard_error([16.0, 12.25, 2.25]) * 2, rel=1e-14)
    for x in ([], [1.0]):                                           # no scatter: what depends on it is no number
        assert math.isnan(N.se(x)) and math.isnan(N.sd(x))
    assert math.isnan(N.z_of([1.0], b)) and math.isnan(N.offset_se(a, [1.0]))


@pytest.mark.parametrize('text, value', [('2^20', 1048576.0), ('1/3', 1 / 3), ('1.30e-5', 1.3e-5), ('-0.28', -0.28), ('1E+2', 100.0)])
def test_printed_numbers_are_read(text, value):
    assert N.number(text) == value


def test_expected_values_keep_the_digits_that_their_error_needs():
    assert N.digits(1.23456789e-5, None) == 1.23457e-5 and N.digits(np.int64(252), None) == 252
    assert N.digits(1.23456789012345, 1e-6) == 1.23456789 and N.digits(1.23456789012345, 1e-30) == 1.23456789012
    assert N.digits(1.23456789012345, 0.5) == 1.23457 and N.digits(0.0, None) == 0
    for x, u in ((0.0071234567, 3e-6), (-138.123456, 0.02), (5.4970171234e-5, 3.4e-9)):
        assert abs(N.digits(x, u) - x) < 0.01 * u


# --------------------------------------------------------------- the importance

@pytest.mark.parametrize('seed', [1, 2])
def test_importance_after_some_generations(seed):
    """With two eigenvalues the importance after m generations is the last one plus (mu/k)^m times the other mode."""
    m = TwoModes('test', 'R1', seed)
    truth, late = m.truth(), np.array([0.2, 0.1, 0.5, 0.3, 0.4, 0.2, 0.7, 0.1, 0.6, 0.3, 0.2, 0.9])
    mask = np.arange(12) >= 8
    p, k, time, out = N.importance_curve(m.matrix, m.times * m.s, m.s, (mask, late))
    assert (k, time) == pytest.approx((truth['k'], truth['time']), rel=1e-12)
    np.testing.assert_allclose(p / p.max(), m.v / m.v.max(), rtol=1e-12)
    for n in (5, 10):
        assert abs(truth[f'after_{n}']) > 1e-7 and out[f'after_{n}'] == pytest.approx(truth[f'after_{n}'], rel=1e-7)

    def share(x):
        return (x * late)[mask].sum() / (x * late).sum()
    # the delayed fraction takes one generation more than the time
    assert out['beta_after_10'] == pytest.approx(share(m.importance(11)) / share(m.v) - 1, rel=1e-6)
    assert out['beta_after_10'] != pytest.approx(share(m.importance(10)) / share(m.v) - 1, rel=1e-2)
    joint = m.matrix * m.s                                          # produced per source neutron by those born in a bin
    assert N.blind_time(joint, m.times * joint.sum(axis=1)) == pytest.approx(truth, rel=1e-7)


def test_growth_rate_of_a_matrix_with_different_times():
    """The rate at which the largest eigenvalue of K(s) is k (1 - rho), against eigenvalues by ``numpy``."""
    g = np.random.default_rng(5)
    prompt, late = g.uniform(0.5, 1.5, (4, 4)), 0.002 * g.uniform(0.5, 1.5, (6, 4, 4))
    times = 5e-5 * g.uniform(0.5, 1.5, (4, 4))
    model = {'prompt': prompt, 'late': late, 'times': times, 'decay': DECAY}

    def largest(s):
        k = prompt / (1 + s * times) + sum(d / (d + s) * x for d, x in zip(DECAY, late))
        return np.linalg.eigvals(k).real.max()
    k, (x, y) = N.largest_eigenvalue(prompt)
    assert k == pytest.approx(np.linalg.eigvals(prompt).real.max(), rel=1e-13)
    np.testing.assert_allclose(prompt @ x, k * x, rtol=1e-7)
    np.testing.assert_allclose(y @ prompt, k * y, rtol=1e-7)
    for rho in (3e-4, 1.5e-3):
        s = N.growth_rate(model, rho, 0.01)
        assert s > 0 and largest(s) == pytest.approx(largest(0.0) * (1 - rho), rel=1e-11)


# ------------------------------------------- columns of the delayed-born neutrons

def test_delayed_fraction_with_columns_from_other_runs(tmp_path):
    """Rank one again: a prompt-born neutron has the importance w0 of its bin, one from the fixed-source runs the mean of
    w1 over the runs. The births are q, so the delayed fraction is a ratio of two sums."""
    g = np.random.default_rng(2)
    w, q, times = made.born_types('msre', 'C2', 1)
    prod = np.einsum('id,jb->ijdb', q, w * q)
    n = q.shape[1]
    q0, q1 = q[0], q[1:].sum(axis=0)
    # without other runs the types are put together in two groups
    own = ((w[1:] * q[1:]).sum(axis=0) / q1)

    def fraction(late):
        return (late * q1).sum() / ((w[0] * q0).sum() + (late * q1).sum())
    assert N.beta_with_columns(prod, []) == pytest.approx(fraction(own), rel=1e-10)
    paths, each = [], []
    for seed in (1, 2):
        share = g.uniform(0.5, 1.5, n)
        share /= share.sum()
        each.append(own * g.uniform(1.1, 1.3, n))
        column = np.einsum('id,b->idb', q, each[-1] * share)
        paths.append(made.write_export(tmp_path / f'columns{seed}', seed, {
            'C2_source_share': share, 'C2_prompt_nu_fission_mean': column[0],
            'C2_delayed_nu_fission_mean': np.moveaxis(column[1:], 0, 2)}))
    assert N.beta_with_columns(prod, paths) == pytest.approx(fraction(np.mean(each, axis=0)), rel=1e-10)
    assert N.beta_with_columns(prod, paths[1:]) == pytest.approx(fraction(each[1]), rel=1e-10)


@pytest.fixture(scope='module')
def package():
    """Exports of small made-up runs that the package opens, written without the real ``h5py``."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', exports.H5PY)
        yield mp


def test_columns_against_those_of_the_eigenvalue_runs(tmp_path, package, monkeypatch):
    monkeypatch.setattr(exports.made, 'Run', functools.partial(exports.made.Run, n_particles=20000))
    seeds, others = (1, 2, 3), (21, 22)
    runs = [exports.msre(tmp_path, s) for s in seeds]
    columns = [exports.columns(tmp_path, s) for s in others]
    got = N.salt_columns(runs, columns)
    late_share = 16 / 64                                                                # of the births, in every bin
    fuel = np.setdiff1d(np.arange(12), exports.EMPTY)
    strength = np.array([exports.SOURCES.get(b, 0) for b in range(12)]) / 64
    # [run, bin, bin] per batch mean: production by all types; a delayed-born one is a quarter of it
    x = np.array([exports.production(s, 12, exports.EMPTY).sum(axis=(1, 4)).mean(axis=0) for s in seeds])
    y = np.array([exports.production(s, 12, exports.EMPTY, strength).sum(axis=(1, 4)).mean(axis=0) for s in others])
    births = x.sum(axis=2) / x.sum(axis=(1, 2))[:, None]
    own_column = x.sum(axis=1)[:, fuel] / births[:, fuel]                                # by run, per birth
    fixed_column = (y.sum(axis=1)[:, fuel] / strength[fuel]).mean(axis=0)

    def median(i):
        i = list(i)
        together = x[i].sum(axis=(0, 1))[fuel] / births[i].sum(axis=0)[fuel]
        return 100 * np.median(fixed_column / together - 1)
    three = [median(i) for i in combinations(range(3), 2)]
    assert got['columns.delayed_births'][0] == pytest.approx(100 * late_share, rel=1e-13)
    assert got['columns.sampled_bins'][0] == len(fuel)
    assert got['columns.median'] == pytest.approx((median(range(3)), math.sqrt(2 / 3 * np.sum(
        (np.array(three) - np.mean(three)) ** 2))), rel=1e-9)
    # eigenvalue with the columns replaced for the quarter of the neutrons that is born delayed
    step = []
    for m, s in zip(x, births):
        own = np.divide(m, s, out=np.zeros_like(m), where=s > 0)
        mean = np.divide(y, strength, out=np.zeros_like(y), where=strength > 0).mean(axis=0)
        two = np.block([[0.75 * own, 0.75 * mean], [0.25 * own, 0.25 * mean]])
        step.append(np.linalg.eigvals(two).real.max() - np.linalg.eigvals(own).real.max())
    assert got['columns.k'] == pytest.approx((np.mean(step), standard_error(step)), rel=1e-6)
    assert got['columns.k.standard_error'][0] == got['columns.k'][1]
    # the mean over the bins with weights from the errors of both kinds of runs
    ratio = fixed_column / (x.sum(axis=(0, 1))[fuel] / births.sum(axis=0)[fuel])
    mean, error = got['columns.mean']
    assert 100 * (ratio.min() - 1) < mean < 100 * (ratio.max() - 1) and error == got['columns.mean.standard_error'][0] > 0


# ------------------------------------------------------- matrices of several runs

def test_mesh_step_of_matrices_that_are_summed_over_runs(tmp_path):
    runs = [made.write_run(tmp_path, SERIES, s) for s in range(1, 6)]
    joint = {}
    for mesh in ('R1', 'R2'):
        joint[mesh] = [(m.matrix * m.s, m.times * (m.matrix * m.s).sum(axis=1))
                       for m in (made.series_run(SERIES, mesh, s) for s in range(1, 6))]

    def time(parts):
        m0, first = sum(p[0] for p in parts), sum(p[1] for p in parts)
        made_in = m0.sum(axis=1)
        value, vector = np.linalg.eig((m0 / (made_in / made_in.sum())).T)
        p = np.abs(vector[:, value.real.argmax()].real)
        return (p @ first) / (p @ made_in) / value.real.max()

    def step(group):
        return 100 * (time([joint['R2'][i] for i in group]) / time([joint['R1'][i] for i in group]) - 1)
    by_size = {n: [step(g) for g in combinations(range(5), n)] for n in (1, 2, 5)}
    y = [np.mean(by_size[n]) for n in (1, 2, 5)]
    x = np.array([1, 0.5, 0.2])
    slope = ((x - x.mean()) * y).sum() / ((x - x.mean()) ** 2).sum()
    limit, u = np.mean(y) - slope * x.mean(), standard_error(by_size[1])
    got = N.pooled_mesh_step(runs)
    assert abs(y[0] - limit) > 1e-6 and y[1] != pytest.approx(y[2], abs=1e-8)
    want = {'pairs': (y[1], u), 'five': (y[2], u), 'limit': (limit, u), 'bias': (abs(y[0] - limit), None)}
    for name, (value, error) in want.items():
        found = got[f'text.time.step_R1_to_R2.{name}']
        assert found[0] == pytest.approx(value, abs=1e-9), name
        assert found[1] is None if error is None else found[1] == pytest.approx(error, rel=1e-6), name


def test_point_kinetics_of_matrices_that_are_summed_over_runs(tmp_path):
    """Every flight takes no time. The families are kept apart here as kinds of births, and nothing is of rank one."""
    g = np.random.default_rng(8)
    n, paths, total = 4, [], 0.0
    shape = g.uniform(0.5, 1.5, (7, 7, n, n)) * np.r_[1.0, made.FAMILY * 0.007][:, None, None, None]
    shape *= np.r_[1.0, 0.0065 * made.FAMILY][None, :, None, None]
    shape[:, 1:] *= np.linspace(0.8, 1.5, n)[:, None]
    for seed in N.POOLED_SEEDS:
        prod = shape * g.uniform(0.98, 1.02, shape.shape)                                   # to, from, d, b
        total = total + prod
        paths.append(made.write_export(tmp_path / str(seed), seed, {
            'r1_bt_prompt_nu_fission_mean': prod[0], 'r1_bt_delayed_nu_fission_mean': np.moveaxis(prod[1:], 0, 3),
            **made.probability('triga', seed)[1]}))
    # two kinds of parents, prompt-born and delayed-born, and seven kinds of births
    both = np.stack([total[:, 0], total[:, 1:].sum(axis=1)], axis=1)                         # to, parent, d, b
    births = total.sum(axis=(1, 3)) / total.sum()                                            # kind, bin
    parent = np.stack([births[0], births[1:].sum(axis=0)])
    per = both / parent[None, :, None, :]
    size = 7 * n
    a = np.zeros((size, size))
    for i in range(7):
        for j in range(7):
            a[i * n:(i + 1) * n, j * n:(j + 1) * n] = per[i, min(j, 1)]
    x0 = births.ravel()
    k = (a @ x0).sum()
    value, vector = np.linalg.eig(a.T)
    v = np.abs(vector[:, value.real.argmax()].real)
    v /= v @ x0
    beta = np.array([v[i * n:(i + 1) * n] @ (a @ x0)[i * n:(i + 1) * n] for i in range(1, 7)]) / k
    delay = np.r_[1.0, DECAY / (DECAY + 1j)]
    d = np.repeat(delay, n)
    # every fission gives 1 + eps times as many neutrons: births y = delay (K y + K x0), production K y + K x0
    y = np.linalg.solve(np.eye(size) - d[:, None] * a / k, d * (a @ x0) / k)
    whole = a @ (y + x0) / k
    point = 1 / (beta * (1 - delay[1:])).sum()
    got = N.pooled_point_kinetics(paths)
    for name, weight in (('unweighted', np.ones(size)), ('weighted', v)):
        want = abs(weight @ whole / point - 1)
        assert got[f'text.point_kinetics.{name}.triga_R1'][0] == pytest.approx(want, abs=1e-10), name
    assert got['text.point_kinetics.unweighted.triga_R1'][0] > 1e-5


# ------------------------------------------------------------- the one-speed medium

SPEED, ABSORPTION, BETA, RATE = 2.2e5, 0.01, 0.0064, 0.0784


def test_exact_values_of_the_one_speed_medium(monkeypatch):
    """With fewer terms of the series than in the paper; what does not depend on them is exact."""
    monkeypatch.setattr(N, 'MODES', 2 ** 10)
    monkeypatch.setattr(N, 'MODES_MOMENTS', 2 ** 11)
    got = N.one_speed_exact()
    assert all(u is None for _, u in got.values())
    got = {k: v for k, (v, _) in got.items()}
    life = 1 / (SPEED * ABSORPTION)
    for name, want in (('k', 1), ('beta', BETA), ('generation_time', life), ('mean_time', life), ('second_moment_ratio', 1)):
        assert got[f'one_speed.{name}.exact'] == pytest.approx(want, rel=1e-14), name
    # five two-sided t tests with 9 degrees of freedom, and T^2 = 2 (n - 1)/(n - 2) F(2, n - 2) for two components
    assert got['one_speed_box.t_critical'] == pytest.approx(stats.t.ppf((1 + 0.99 ** (1 / 5)) / 2, 9), rel=1e-9)
    for name, tests in (('one_speed_box', 13), ('one_speed_slab', 260)):
        assert got[f'{name}.t2_critical'] == pytest.approx(18 / 8 * stats.f.isf(1 - 0.99 ** (1 / tests), 2, 8), rel=1e-9), name
    p = 'one_speed_slab.'
    assert got[p + 'mesh_term.width_ratio'] == 6.25
    assert got[p + 'mesh_term.ratio'] == got[p + '20_bins.mesh.largest'] / got[p + '50_bins.mesh.largest'] > 4
    for bins in (20, 50):
        for term in ('transport_minus_diffusion', 'mesh', 'kernel_form', 'finite_volume'):
            part = got[f'{p}{bins}_bins.{term}.fraction'] * got[p + 'max_response']
            assert part == pytest.approx(got[f'{p}{bins}_bins.{term}.largest'], rel=1e-3) and part > 0
    assert got[p + 'kernel_form.frequency'] in np.logspace(-2, 4, 61)
    assert got[p + 'kernel_form.summary'] == got[p + '50_bins.kernel_form.fraction']


def test_runs_of_the_one_speed_box(tmp_path, package):
    """Without leakage the matrix has one element, so the parameters of a run are ratios of its tallies."""
    g, runs, truth = np.random.default_rng(4), [], []
    m = exports.made
    for seed in range(1, 11):
        k, mean, square = 1 + 3e-4 * g.standard_normal(), 1e-3 * g.standard_normal(), 1e-3 * g.standard_normal()
        life = (1 + mean) / (SPEED * ABSORPTION)
        moments = k * np.array([1, life, 2 * life ** 2 * (1 + square)])
        beta = BETA * (1 + 1e-2 * g.standard_normal())
        run = m.Run(tmp_path / str(seed), seed=seed, energy_mode='multi-group').box(1, 1, 1, 1).box(2, 4, 1, 1)

        def fixed(x, *shape):
            return np.broadcast_to(np.asarray(x, dtype=float).reshape(shape), (m.BATCHES, *shape))
        types_ = np.array([1 - beta, beta])
        run.tally(1, 'mdb', {'nu-fission': ('mdb', fixed(moments, 3, 1, 1)),
                             'prompt-nu-fission': ('mdb', fixed(moments * (1 - beta), 3, 1, 1))}, mesh=1)
        run.tally(2, 'mdbf', {'delayed-nu-fission': ('mdbf', fixed(moments * beta, 3, 1, 1, 1))}, mesh=1)
        run.tally(3, 'tdb', {'nu-fission': ('tdb', fixed(k * types_, 2, 1, 1)),
                             'prompt-nu-fission': ('tdb', fixed(k * types_ * (1 - beta), 2, 1, 1))}, mesh=1)
        run.tally(4, 'tdbf', {'delayed-nu-fission': ('tdbf', fixed(k * types_ * beta, 2, 1, 1, 1))}, mesh=1)
        run.tally(9, 'tmdb', {'absorption': ('tmdb', fixed(np.outer(types_, moments / k), 2, 3, 1, 1))}, mesh=1)
        tracks = k * (1 + (1e-9 if seed == 3 else 0))
        run.tally(5, 'bd', {'nu-fission': ('db', fixed(tracks, 1, 1))}, mesh=1, estimator='tracklength')
        run.tally(6, 'bd', {'nu-fission': ('db', fixed(np.full(16, k / 16), 4, 4))}, mesh=2, estimator='tracklength')
        quarters = fixed(np.repeat(moments / 16, 16), 3, 4, 4)
        run.tally(8, 'mdb', {'nu-fission': ('mdb', quarters)}, mesh=2)
        run.tally(7, 'f', {'delayed-nu-fission': ('f', fixed(k * BETA, 1)),
                           'decay-rate': ('f', fixed(k * BETA * RATE * (1 + (2e-9 if seed == 5 else 0)), 1))},
                  estimator='tracklength')
        exports.inputs(run)
        (run.folder / 'mgxs.h5').write_bytes(b'cross sections')
        runs.append(exports.export(run, 'one-speed-box', run.folder / 'export', *exports.build(tmp_path)[:2]))
        truth.append([k, beta, life / k, life, 1 + square])
    got = N.one_speed_box(runs)
    exact = [1, BETA, 1 / (SPEED * ABSORPTION), 1 / (SPEED * ABSORPTION), 1]
    for name, x, y in zip(('k', 'beta', 'generation_time', 'mean_time', 'second_moment_ratio'), np.array(truth).T, exact):
        mean, u = x.mean(), standard_error(x)
        assert got[f'one_speed.{name}.mean'] == pytest.approx((mean, u), rel=1e-7), name
        assert got[f'one_speed.{name}.difference'] == pytest.approx((100 * (mean / y - 1), 100 * u / y), rel=1e-6), name
        assert got[f'one_speed.{name}.t'][0] == pytest.approx((mean - y) / u, rel=1e-6), name
    # the largest of all runs, and of both meshes
    assert got['one_speed_box.beta_identity'][0] == pytest.approx(1e-9, rel=1e-4)
    assert got['one_speed_box.lambda_identity'][0] == pytest.approx(2e-9, rel=1e-4)
    assert got['one_speed_box.t2'][0] > 0


# --------------------------------------------------------- the form of the kernels

def test_change_and_the_critical_pair_without_refinement():
    ref = np.array([[[1.0, 100.0]], [[4.0j, 50.0]]])
    k = ref + np.array([[[0.2, 0.0]], [[0.0, 3.0j]]])
    assert N.change(k, ref) == pytest.approx(0.2 / 4)                        # against 3/100 of the other mode
    from msrnoise.tfm import operator
    before = operator.perron
    k0 = np.array([[0.6, 0.3], [0.2, 0.7]])
    plain = N.unrefined(lambda: operator.perron(k0, refine=1))
    assert operator.perron is before
    np.testing.assert_allclose(np.abs(np.asarray(plain[0], dtype=float)), before(k0)[0], rtol=1e-12)
    with pytest.raises(ZeroDivisionError):
        N.unrefined(lambda: 1 / 0)
    assert operator.perron is before


@pytest.mark.parametrize('one_time', [False, True])
def test_spread_of_the_times_and_form_of_the_kernels(tmp_path, package, one_time):
    """Exponential kernels leave no change for their form, and one mean time for all elements none for the spread."""
    g = np.random.default_rng(6)
    m = exports.made
    times = 5e-5 * (np.ones((12, 12)) if one_time else g.uniform(0.5, 1.5, (12, 12)))
    square = 2 * times ** 2 * (1.6 if one_time else 1)
    runs = []
    for seed in (1, 2):
        joint = exports.production(seed, 12).sum(axis=(1, 4))                                # batch, d, b
        moments = np.stack([joint, times * joint, square * joint], axis=1)                   # batch, moment, d, b
        by_type = moments[:, None] * exports.SHARES[2][None, :, None, None, None]
        source = m.samples_of(by_type * exports.SHARES[2][0], by_type[..., None] * exports.SHARES[2][1:])
        run = m.Run(tmp_path / str(seed), seed=seed).box(2, 2, 3, 2)
        m.add_all(run, 31, m.MAIN | m.BORN | m.BORN_MOMENTS, source, 2)
        exports.rates(run, source, seed)
        exports.inputs(run)
        runs.append(exports.export(run, 'triga', run.folder / 'export', *exports.build(tmp_path)))
    got = {k: v for k, (v, _) in N.kernel_form(runs).items()}
    none, some = ('time_spread', 'kernel_form') if one_time else ('kernel_form', 'time_spread')
    for i in (1, 2, 3):
        assert got[f'text.series.{none}.{i}'] < 1e-8 and got[f'text.series.{some}.{i}'] > 1e-4
    assert got[f'text.series.{some}.3'] > 10 * got[f'text.series.{some}.1']


def test_the_open_last_bin(monkeypatch):
    """The ratio of each run with both kernels together, and the scatter of the kernels, one after another."""
    from msrnoise.tfm import operator, validate, wp5
    value = {('C2', 'both'): [0.84, 0.86, 0.85], ('C2', 'a'): [0.80, 0.82, 0.84], ('C2', 'b'): [0.90, 0.88, 0.86],
             ('C1', 'both'): [0.88, 0.87, 0.89], ('C1', 'c'): [0.9, 0.9, 0.9], ('C1', 'd'): [0.8, 0.8, 0.8]}
    monkeypatch.setattr(N, 'open_datasets', list)
    monkeypatch.setattr(validate, 'bind_fixed_source_set', lambda k, runs, mesh: (mesh, 'both') if len(k) == 2 else None)
    monkeypatch.setattr(validate, 'bind_fixed_source', lambda k, runs, mesh: (mesh, k))
    monkeypatch.setattr(operator, 'build_operator', lambda r, mesh, binding: value[binding][r])
    monkeypatch.setattr(wp5, 'overflow_sensitivity',
                        lambda op, *_: {'readings': {'O3': {'ratio_to_l_eff_s': op}, 'O2': {'ratio_to_l_eff_s': 9.0}}})
    got = N.open_bin([0, 1, 2], ['a', 'b'], ['c', 'd'])
    assert got['_open_bin.C2'] == pytest.approx((0.85, math.hypot(0.01 / math.sqrt(3), 0.03)), rel=1e-12)
    assert got['_open_bin.C1'] == pytest.approx((0.88, math.hypot(0.01 / math.sqrt(3), 0.05)), rel=1e-12)


def test_the_highest_and_the_lowest_keep_a_nan():
    """`max` and `min` of Python return a NaN only from the first place."""
    values = [0.3, -2.0, 5.0]
    assert (N.highest(values), N.lowest(values)) == (5.0, -2.0) == (N.highest(iter(values)), N.lowest(x for x in values))
    assert N.highest((np.float64(3),)) == N.lowest([3]) == 3.0 and type(N.highest(values)) is type(N.lowest(values)) is float
    for i in range(3):
        bad = [*values[:i], math.nan, *values[i + 1:]]
        assert math.isnan(N.highest(bad)) and math.isnan(N.lowest(x for x in bad)), i


#: Where the program may take `max` or `min`: numbers of runs and of digits, seeds, files, and limits (never measured values).
PLAIN_MAXIMA = {'beta_with_columns': 1, 'first': 1, 'result_of': 1, 'jackknife': 1, 'compare': 1, 'kernel_values': 1,
                'compare_kernels': 1, 'passes': 1, 'digits': 2}


def test_a_maximum_over_measured_values_can_hold_a_nan():
    """Every other maximum goes through `highest`, `lowest`, or numpy. A new entry of the list above needs a look: can the
    second or a later argument be a NaN that then gets lost?"""
    found = {}

    def look(node, name):
        for x in ast.iter_child_nodes(node):
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in ('max', 'min'):
                found[name] = found.get(name, 0) + 1
            look(x, x.name if isinstance(x, ast.FunctionDef) else name)
    look(ast.parse(Path(N.__file__).read_text(encoding='utf-8')), None)
    assert found == PLAIN_MAXIMA


@pytest.mark.parametrize('place', range(4))
def test_topics_with_a_value_that_is_no_number(place):
    """One of the four meshes gives a NaN: the extreme over the meshes is a NaN, wherever it stands."""
    names = ('triga_A', 'triga_R1', 'msre_C1', 'msre_C2')
    x = dict.fromkeys(names, 1.02)

    def case(name):
        return types.SimpleNamespace(scalar=lambda _: np.array([x[name], 1.01]), last_time_bin=lambda _: np.array([x[name]]))
    d = types.SimpleNamespace(case=case, part=lambda name: (x['msre' + name[len('_open_bin'):].replace('.', '_')], 0.1))
    topics = (N.prompt_convention, N.prompt_method, N.open_bins)
    good = [f(d) for f in topics]
    assert good[0] == {'text.k_prompt_convention': pytest.approx(1.5)} and all(math.isfinite(v) for g in good for v in g.values())
    assert good[1]['text.scalars.beta_agreement'] == 1.02 and good[2]['time_bins.open_bin.highest'] == 1.02
    x[names[place]] = math.nan
    for f in topics:
        assert all(math.isnan(v) for v in f(d).values()), f.__name__


def test_topics_of_the_columns_and_of_the_last_bin():
    """Lowering by the columns: pairs of values of one run. Against the iterated fission probability: two means."""
    own, fixed, ref = np.array([[7.0, 7.2, 7.4], [6.9, 7.2, 7.1], [7.1, 7.3, 7.2]]) * 1e-3
    d = types.SimpleNamespace(records={'msre': {1: {'C2': {'beta_fixed_columns': 0}}}},
                              col=lambda name, mesh, key: {'beta_own_columns': own, 'beta_fixed_columns': fixed, 'beta': ref}[key])
    got, lower = N.first_salt_columns(d), 100 * (1 - fixed / own)
    assert got['columns.first_salt.beta'] == pytest.approx(fixed.mean())
    assert got['columns.first_salt.lowering'] == pytest.approx(lower.mean(), rel=1e-12)
    assert got['columns.first_salt.lowering.standard_error'] == pytest.approx(standard_error(lower), rel=1e-12)
    assert got['columns.first_salt.difference'] == pytest.approx(100 * (1 - fixed.mean() / ref.mean()), rel=1e-12)
    assert got['columns.first_salt.difference.uncertainty'] == pytest.approx(
        100 * math.hypot(standard_error(fixed), standard_error(ref)) / ref.mean(), rel=1e-12)
    d.records = {'msre': {1: {'C2': {}}}}
    with pytest.raises(N.Missing, match='columns'):
        N.first_salt_columns(d)

    cases = {'triga_A': [0.80, 0.84], 'triga_R1': [0.86, 0.88, 0.9]}
    d = types.SimpleNamespace(part=lambda name: ({'_open_bin.C2': 0.87, '_open_bin.C1': 0.85}[name], 0.1), case=lambda name:
                              types.SimpleNamespace(last_time_bin=lambda x: np.array(cases[name] if x == 'O3' else [9.0])))
    assert N.open_bins(d) == pytest.approx({
        'time_bins.open_bin.lowest': 0.82, 'time_bins.open_bin.highest': 0.88, 'text.conclusions.open_bin.lowest': 12,
        'text.conclusions.open_bin.highest': 18})


def test_values_of_a_case_without_one_fixed_source_run(tmp_path):
    """The mean over the replicas that are kept, and what it changes by without the run, in each case its own.
    The kernels on the coarser mesh are those of the other case, without the same run and with the same replicas."""
    seeds, mean, change = [1, 2, 3, 4], {}, {name: made.without_one_run(name) for name in ('triga_A', 'triga_R1')}
    cases = {name: N.Case(made.write_case(tmp_path, name, seeds=seeds)) for name in change}
    cases['triga_R1'].coarse = cases['triga_A']
    for name, c in cases.items():
        c.changes = change[name]
        mean[name] = {k: made.case_values(name)['late'][v][[0, 1, 3]].mean() for k, v in made.LAST_BIN.items()}

    def lost(run):
        kept = {name: c.without_seed(3) for name, c in cases.items()}
        return kept if run is None else {name: c.without_run(run) for name, c in kept.items()}
    for run in (None, 0, 3):
        want = {name: {k: v + (0 if run is None else change[name][k][run]) for k, v in x.items()} for name, x in mean.items()}
        got = {name: {k: c.last_time_bin(k).mean() for k in x} for (name, c), x in zip(lost(run).items(), want.values())}
        assert got == {name: pytest.approx(x, rel=1e-13) for name, x in want.items()}
        d = types.SimpleNamespace(part=lambda name: (0.5 * (want['triga_A']['O3'] + want['triga_R1']['O3']), 0.1), case=lost(run).get)
        low, high = sorted(x['O3'] for x in want.values())
        assert N.open_bins(d)['time_bins.open_bin.lowest'] == pytest.approx(low, rel=1e-13)
        assert N.open_bins(d)['time_bins.open_bin.highest'] == pytest.approx(high, rel=1e-13)
        coarse = made.case_values('triga_A')['K'][[0, 1, 3]] * (1 if run is None else 1 + made.SHIFT['triga_A'][run])
        np.testing.assert_allclose(lost(run)['triga_R1'].coarse_kernels(), coarse, rtol=1e-13)


def test_what_the_scalars_change_by_without_one_fixed_source_run(tmp_path, package, monkeypatch):
    """The program builds the operator of each replica with the kernels of all runs but one. Here: the largest eigenvalue of
    the prompt-born production from ``numpy``, and the times and the histograms summed over the runs that are left."""
    edges = [0.0, 2 * exports.TICK, 1e-3, 8 * exports.TICK]                      # no fission between 1e-3 s and four ticks
    monkeypatch.setitem(exports.EDGES, 'A', edges)
    seeds, others = (1, 2, 3, 4, 5), (11, 12, 13)
    m, runs = exports.made, []
    for seed in seeds:                                                           # one mesh of six bins, with all moments by type
        source = m.samples_of(*m.coarser(*exports.table(exports.production(seed, 12)), [i // 2 for i in range(12)]))
        run = m.Run(tmp_path / str(seed), seed=seed).box(1, 3, 2, 1)
        m.add_all(run, 1, m.MAIN | m.BORN | m.BORN_MOMENTS, source, 1)
        exports.rates(run, source, seed)
        exports.inputs(run)
        runs.append(exports.export(run, 'triga', run.folder / 'export', *exports.build(tmp_path)))
    kernels = [exports.time_kernel(tmp_path, s, source=f'sites {s}'.encode()) for s in others]
    got = N.fixed_source_changes('A', runs, kernels)
    assert {k: len(v) for k, v in got.items()} == dict.fromkeys([*made.OF_THE_OPERATOR, *made.LAST_BIN], 3)

    def coarse(x):
        return x.reshape(6, 2, 6, 2, *x.shape[2:]).sum(axis=(1, 3))
    each = [coarse(exports.production(s, 12).sum(axis=(0, 1))) for s in others]                 # bin of the new, of the old, time
    middle = 0.5 * np.add(edges[1:], edges[:-1])

    def values(kept):
        x = sum(each[i] for i in kept)
        time = x @ exports.TIMES / x.sum(axis=2)
        h = np.stack([x[..., a:b].sum(axis=2) for a, b in ((0, 2), (2, 4), (4, 8))], axis=-1) / x.sum(axis=2, keepdims=True)
        out = []
        for s in seeds:
            m = coarse(exports.production(s, 12).sum(axis=(0, 1, 4)))
            m = m / m.sum(axis=1)                                                              # per birth in the old bin
            (k, v), (l, w) = (np.linalg.eig(a) for a in (m, m.T))
            weight = np.abs(w[:, l.real.argmax()].real)[:, None] * m * np.abs(v[:, k.real.argmax()].real)
            weight /= weight.sum()
            moment = (weight[..., None] * h * middle).sum(axis=(0, 1))
            life, below = (weight * time).sum(), h[..., :2] @ middle[:2] / h[..., :2].sum(axis=2)
            out.append({'l_eff_s': life, 'mass_share_at_and_above': (weight * h[..., 2]).sum(), 'O3': (weight * below).sum() / life,
                        'first_moment_share_at_and_above': moment[2] / moment.sum()})
        return {k: np.mean([x[k] for x in out]) for k in out[0]}
    every = values(range(3))
    left = [values([i for i in range(3) if i != lost]) for lost in range(3)]
    for k in every:
        change = [x[k] - every[k] for x in left]
        assert max(map(abs, change)) > 1e-6 * every[k]
        assert got[k] == pytest.approx(change, rel=1e-6), k
    # the decay constants fall as one over the times, beta and k do not change
    assert np.sign(got['alpha_pk_per_s']).tolist() == np.sign(got['Lambda_c_op_s']).tolist() == np.sign(
        got['Lambda_c_op_over_k_s']).tolist()


# ---------------------------------------------------------- the diffusion model

FAST, SLOW = slice(4, 8), slice(0, 4)                                     # tally groups, from low to high energy
KNOWN = {'sigma_t': [0.5, 1.5], 'sigma_a': [0.01, 0.12], 'nu_sigma_f': [0.008, 0.19], 'v': [2e7, 3e5],
         'scatter': [[0.4, 0.002], [0.05, 1.3]], 'leak': [0.004, 0.001], 'D': [1.6, 0.4]}
SHARE = np.array([0.0003, 0.0010, 0.0011, 0.0030, 0.0009, 0.0002])


def rates(scale=1.0, fuel=range(20, 60), seen=range(16, 66), noise=0.0, seed=0):
    """Rates on 80 slices of a medium with these constants in both groups; no flux error but outside ``seen``."""
    g = np.random.default_rng(seed)
    flux = np.empty((80, 8))
    flux[:] = np.r_[[0.5, 1, 1, 0.5], [1, 2, 3, 1]] * scale
    flux *= (2 + np.cos(np.linspace(-1, 1, 80)))[:, None] * (1 + noise * g.standard_normal((80, 8)))
    fissile = np.isin(np.arange(80), fuel)[:, None]

    def of(name):
        return flux * np.repeat(np.array(KNOWN[name])[::-1], 4)
    triple = 0.001 * flux
    made_ = of('nu_sigma_f') * fissile
    out = {'rates.flux': flux, 'rates.total': of('sigma_t'), 'rates.absorption': of('sigma_a') + 6 * triple,
           'rates.(n,2n)': triple, 'rates.(n,3n)': triple, 'rates.(n,4n)': triple, 'rates.nu-fission': made_,
           'rates.inverse-velocity': flux / np.repeat(np.array(KNOWN['v'])[::-1], 4),
           'flux_sd': np.where(np.isin(np.arange(80), seen)[:, None], 1e-3, 0.5) * flux}
    out['p1.nu-scatter'] = np.stack([0 * flux, 0.1 * flux], axis=2)
    out['p1.scatter'] = out['p1.nu-scatter']
    scatter = np.zeros((80, 8, 8, 2))
    s = np.array(KNOWN['scatter'])                                          # from, to; fast first
    for i, a in enumerate((FAST, SLOW)):
        for j, b in enumerate((FAST, SLOW)):
            scatter[:, a, b, 0] = (flux[:, a] * s[i, j] / 4)[:, :, None]
    scatter[..., 1] = 7.0
    born = 0.99 * made_.sum(axis=1)
    out.update({'scatter': scatter, 'born': born[:, None],
                'spectrum': born[:, None] * np.array([0, 0, 0, 0.02, 0.08, 0.2, 0.3, 0.4]),
                'core_born': np.array([[born.sum()]]),
                'core_spectrum': born.sum() * np.array([[0, 0, 0, 0.02, 0.08, 0.2, 0.3, 0.4]])})
    by_group = made_.sum(axis=0)
    late = SHARE[:, None] * by_group
    spectrum = np.array([0, 0, 0.01, 0.04, 0.15, 0.3, 0.3, 0.2])
    out.update({'fission.nu-fission': by_group[None], 'fission.flux': by_group[None], 'delayed': late[None],
                'delayed_born': late.sum(axis=1)[None], 'delayed_spectrum': (late.sum(axis=1)[:, None] * spectrum)[None],
                'decay.delayed-nu-fission': late.sum(axis=1), 'decay.decay-rate': late.sum(axis=1) * DECAY})
    # axial current, its total and scattering rates: D = J / (3 (T - S)); no current in the middle
    current = flux * np.linspace(-1, 1, 80)[:, None]
    diffusion = np.repeat(np.array(KNOWN['D'])[::-1], 4)
    first, axial = np.zeros((80, 8, 3)), np.zeros((80, 8, 8, 3))
    first[..., 2] = current
    total = np.zeros((80, 8, 3))
    total[..., 2] = current / (3 * diffusion) * 2.5
    axial[..., 2] = (current / (3 * diffusion) * 1.5)[:, None, :] / 8
    out.update({'moments.flux': first, 'moments.total': total, 'axial_order_1': axial,
                'radial': (flux * np.repeat(np.array(KNOWN['leak'])[::-1], 4))[None]})
    return out


def test_cross_sections_come_back_from_their_rates():
    r = rates()
    got = D.constants(r)
    fuel, water = np.arange(80)[25], 3
    for name in ('sigma_t', 'sigma_a', 'nu_sigma_f', 'v'):
        np.testing.assert_allclose(got[name][fuel], KNOWN[name], rtol=1e-12, err_msg=name)
    np.testing.assert_allclose(got['scatter'][fuel], np.array(KNOWN['scatter']).T, rtol=1e-12)     # to, from
    np.testing.assert_allclose(got['chi_prompt'][[fuel, water]], [[0.98, 0.02]] * 2, rtol=1e-12)   # that of the core
    np.testing.assert_allclose(got['chi_delayed'], [[0.95, 0.05]] * 6, rtol=1e-12)
    np.testing.assert_allclose(got['beta'], np.tile(SHARE[:, None], 2), rtol=1e-12)
    np.testing.assert_allclose(got['lambda_'], DECAY, rtol=1e-12)
    np.testing.assert_allclose(got['D'][fuel], [1 / (3 * (0.5 - 0.1)), 1 / (3 * (1.5 - 0.1))], rtol=1e-12)
    np.testing.assert_allclose(got['flux'][fuel], [r['rates.flux'][fuel, 4:].sum(), r['rates.flux'][fuel, :4].sum()])
    assert (got['nu_sigma_f'][water] == 0).all() and got['fission_production'][water] == 0


def test_slices_and_coefficients_of_the_model():
    """Fission from slice 20 to 59; the flux is known well enough from 16 to 65, so these are kept."""
    sets = [rates(noise=0.01, seed=s) for s in range(3)]
    assert D.kept_slices([D.constants(r) for r in sets]).tolist() == list(range(16, 66))
    got = D.coefficients(sets)
    kept = got['kept']
    np.testing.assert_allclose(got['transverse_leakage'], [KNOWN['leak']] * 50, rtol=1e-12)
    weak = np.abs(np.linspace(-1, 1, 80)[kept]) < 0.02                      # too small a current: from the cross section
    away = np.abs(np.linspace(-1, 1, 80)[kept]) > 0.05
    np.testing.assert_allclose(got['D'][away], [KNOWN['D']] * away.sum(), rtol=1e-12)
    np.testing.assert_allclose(got['D'][weak], [[1 / 1.2, 1 / 4.2]] * weak.sum(), rtol=1e-12)
    np.testing.assert_allclose(got['flux'], np.mean([D.constants(r)['flux'][kept] for r in sets], axis=0), rtol=1e-14)
    assert D.coefficients(sets, np.arange(30, 40))['flux'].shape == (10, 2)


@pytest.fixture(scope='module')
def slab():
    data = D.coefficients([rates(seen=range(20, 60)), rates(2.0, seen=range(20, 60))])
    data['chi_delayed'] = np.broadcast_to(data['chi_prompt'][0], (6, 2))           # then the delayed fraction is SHARE
    return D.model(data)


def test_the_diffusion_model_against_matrices_that_are_its_own(slab):
    from msrnoise import surrogate
    omega = np.logspace(-2, 4, 61)[::4]
    state = surrogate.static_state(slab, D.CELLS)
    beta, time = D.parameters(slab, state)
    np.testing.assert_allclose(beta, SHARE, rtol=1e-9)
    own = np.abs(D.response(slab, state, omega))
    got = D.compare(slab, omega, own, beta, time)
    assert {k: got[k] for k in ('beta', 'generation_time', 'target.beta', 'target.generation_time')} == pytest.approx(
        {'beta': SHARE.sum(), 'generation_time': 1e6 * time, 'target.beta': SHARE.sum(), 'target.generation_time': 1e6 * time})
    assert [got[k] for k in ('low', 'high', 'matched')] == pytest.approx([0, 0, 0], abs=1e-6)
    assert [got[k] for k in ('layers.lowest', 'layers.highest', 'matched.smallest')] == pytest.approx([1, 1, 1], rel=1e-8)
    # a slab with 1.2 times the delayed neutrons and half of the speeds has 1.2 times the fraction and twice the time
    other = dataclasses.replace(slab, beta=1.2 * slab.beta, v=slab.v / 2)
    away = np.abs(D.response(other, surrogate.static_state(other, D.CELLS), omega))
    factor = np.ones((len(omega), 8))
    factor[0, 2], factor[0, 5], factor[-2, -1], factor[2, -1] = 1.25, 0.8, 1.6, 1 / 1.03
    factor[3, 1], factor[3, 4] = 3.0, 0.2                               # the layers are read at the lowest frequency
    got = D.compare(slab, omega, away * factor, 1.2 * SHARE, 2 * time)
    assert got['matched'] == pytest.approx(3.0, rel=1e-6) and got['low'] == pytest.approx(100 * (own[0, -1] / away[0, -1] - 1))
    assert (got['layers.lowest'], got['layers.highest']) == pytest.approx((0.8, 1.25), rel=1e-6)
    assert (got['matched.smallest'], got['matched.smallest.frequency']) == pytest.approx((1 / 1.6, omega[-2]), rel=1e-6)
    top = omega >= 999
    assert got['high'] == pytest.approx(100 * (1 - (own / away / factor)[top, -1].min()))
    assert got['low'] == pytest.approx(20, abs=1)                                            # as one over the fraction


def test_matrices_beside_the_diffusion_model_and_their_errors(monkeypatch):
    """Leaving out one of the matrices, then one of the runs with the cross sections, gives the scatter over each set."""
    from msrnoise import tfm
    from msrnoise.tfm import validate
    place = np.arange(1, 9)                                              # seven layers and the core
    k = np.arange(1, 4)[:, None, None, None] * np.ones((3, 61, 8, 8), dtype=complex) * place
    k += 100 * (1 - np.eye(8))                                           # what is not on the diagonal has no part in it
    seen = {}

    def kernels(data, mesh, omega, modes, detectors, on_operator=None, **kw):
        seen.update(mesh=mesh, modes=len(modes), detectors=len(detectors))
        for i in range(3):
            p = {'operator': {'beta_by_family': [0.001 * (i + 1)] * 6, 'Lambda_c_s': 1e-5 * (i + 1)}}
            on_operator('replica', '', types.SimpleNamespace(parameters=lambda p=p: p), None, None)
        return types.SimpleNamespace(K=k)
    monkeypatch.setattr(N, 'open_datasets', list)
    monkeypatch.setattr(validate, 'bind_fixed_source_set', lambda *a, **kw: None)
    monkeypatch.setattr(tfm, 'replica_kernels', kernels)
    (tables, none), = N.diffusion_matrices([1, 2, 3], [4]).values()
    assert none is None and seen == {'mesh': 'R1', 'modes': 8, 'detectors': 8}
    assert [t['time'] for t in tables] == pytest.approx([2e-5, 2.5e-5, 2e-5, 1.5e-5])
    assert [t['beta'][0] for t in tables] == pytest.approx([2e-3, 2.5e-3, 2e-3, 1.5e-3])
    for t, mean in zip(tables, (2, 2.5, 2, 1.5)):
        np.testing.assert_allclose(t['modulus'], np.tile(mean * place, (61, 1)), rtol=1e-12)
    monkeypatch.setattr(D, 'model', lambda x: x)
    monkeypatch.setattr(D, 'compare', lambda s, omega, m, beta, time: {'x': s + time})
    tables = [{**x, 'time': time} for x, time in zip(tables, (2e-5, 2.5e-5, 2.1e-5, 1.4e-5))]
    parts = {'_cross_sections': ([10.0, 11.0, 13.0], None), '_matrices': (tables, None)}
    value, sets = N.diffusion(parts)['text.diffusion.x']
    assert value == pytest.approx(10 + 2e-5, rel=1e-14)
    # twice the deviation of the three times without one of the matrices, and once that of 11 and 13 without one of the runs
    assert sets == {N.TYPES: (pytest.approx(2 * np.std([2.5e-5, 2.1e-5, 1.4e-5], ddof=1), rel=1e-9), 3, 2), 'diffusion-cross-sections': (pytest.approx(math.sqrt(2), rel=1e-9), 2, 1)}
    monkeypatch.setattr(D, 'compare', lambda s, omega, m, beta, time: {'x': s})
    from tfm_rerun import read_config, run_sets
    values, _ = N.compute(N.Runs({}, {}, parts, {N.TYPES: 1e6, 'diffusion-cross-sections': 5e6}), run_sets(read_config()), {})
    assert values['text.diffusion.x'] == (10.0, {'diffusion-cross-sections': (pytest.approx(math.sqrt(2), rel=1e-9), 2, 1)})
    assert N.diffusion({'_matrices': parts['_matrices']}) == {}


def test_rates_without_the_package_of_openmc(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'openmc', None)
    with pytest.raises(ValueError, match='the cross sections need the Python package of OpenMC'):
        D.read_rates(tmp_path / 'statepoint.150.h5')


def test_rates_of_a_statepoint(tmp_path, monkeypatch):
    """The tallies by number, each with one axis per filter, and another tally of that number is refused."""
    class Tally:
        def __init__(self, scores, shape):
            self.scores, self.filters = list(scores), [types.SimpleNamespace(num_bins=n) for n in shape]
            n = int(np.prod(shape))
            self.mean = (np.arange(n)[:, None] + 1000.0 * np.arange(len(scores)))[:, None, :]
            self.std_dev = self.mean / 8
    tallies = {number: Tally(scores, (3, 2)) for number, scores in D.TALLIES.values()}

    class StatePoint:
        def __init__(self, path, autolink):
            self.tallies = tallies
        __enter__ = lambda self: self
        __exit__ = lambda self, *_: None
    monkeypatch.setitem(sys.modules, 'openmc', types.SimpleNamespace(StatePoint=StatePoint))
    got = D.read_rates(tmp_path / 'statepoint.150.h5')
    grid = np.arange(6.0).reshape(3, 2)
    assert np.array_equal(got['rates.flux'], grid) and np.array_equal(got['rates.(n,2n)'], grid + 3000)
    assert np.array_equal(got['flux_sd'], grid / 8) and np.array_equal(got['scatter'], grid)
    assert np.array_equal(got['p1.scatter'], grid + 1000)
    tallies[29] = Tally(('scatter',), (3, 2))
    with pytest.raises(ValueError, match='tally 29 does not hold nu-scatter'):
        D.read_rates(tmp_path / 'statepoint.150.h5')
