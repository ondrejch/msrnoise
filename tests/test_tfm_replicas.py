"""Statistics of independent runs, and the kernel as a linear system in time.

The runs are made-up tables around the exact fission matrices of a two-group
slab (``dense_slab.fission_matrices``): each is the exact table with a known
error in every element, so the scatter of a result, its bias, and its limit
for infinite histories follow from the exact table.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

import dense_slab as ds
from msrnoise.tfm import TFMDataError, compare, realization, uncertainty
from msrnoise.tfm.detectors import Detector
from msrnoise.tfm.modes import ProductionScalingMode, SourceMode
from msrnoise.tfm.operator import MomentSet, TFMOperator

N, LENGTH = 3, 60.0
LAM = np.array([0.05, 0.6])
W = np.array([1e-3, 0.05, 0.7, 30.0, 4e3])


@pytest.fixture(scope='module')
def slab():
    m = ds.fission_matrices(ds.two_groups(), N, LENGTH)
    return SimpleNamespace(M=np.einsum('mihdb,hb->mihdb', m['G'], m['x']), **m)


def pooled(runs, **kw):
    """The operator of the summed tables (moment, i, h, dest, born) of runs."""
    pool = uncertainty.ReplicaPool()
    for j, M in enumerate(runs):
        moments = MomentSet(M[:, 0].sum(axis=1), M[:, 1:].sum(axis=2).transpose(0, 2, 3, 1), M.sum(axis=(1, 2)))
        pool.add(dict(nu_bt=M[0].sum(axis=0), de_bt=M[0, 1:].transpose(1, 2, 3, 0), lam=LAM, moments=moments,
                      rows=M.sum(axis=(2, 4)), fixed_source=None, typeblind=False, absorption=None, mesh_key='A',
                      decay_rate=None, delayed_global=None), f'run{j}')
    return TFMOperator.from_arrays(**pool.inputs(), **dict(dict(grouping='family'), **kw))


def beta(op):
    return op.parameters()['operator']['beta']


def beta_by_hand(M):
    """beta of a table by a dense eigenvalue solve: sources from the row sums, 7.1 and 7.4."""
    x = M[0].sum(axis=(1, 3))/M[0].sum()                                           # type, cell
    size = x.size
    val, left = np.linalg.eig((M[0]/x[:, None]).transpose(0, 2, 1, 3).reshape(size, size).T)
    top = np.argmax(val.real)
    psi = np.abs(left[:, top].real)
    psi = (psi/(psi@x.ravel())).reshape(x.shape)
    return float((psi[1:]*x[1:]).sum())


def with_error(M, z, size):
    """The table with a relative error size*z in every element; a run with n
    times the histories has an error smaller by sqrt(n)."""
    return M*(1+size*z)


# ------------------------------------------------------------- the jackknife

def test_jackknife_of_a_mean_and_of_its_square():
    """The jackknife of a mean has the known variance s^2/R and no bias. For
    the square of a mean the bias s^2/R is found exactly, and the estimate
    left is the unbiased one."""
    v = np.random.default_rng(1).normal(3.0, 0.5, (8, 4))
    R, mean, s2 = 8, v.mean(axis=0), v.var(axis=0, ddof=1)
    left_out = (v.sum(axis=0)-v)/(R-1)
    j = uncertainty.jackknife(mean, left_out)
    assert j['se'] == pytest.approx(np.sqrt(s2/R), rel=1e-12)
    assert j['bias'] == pytest.approx(np.zeros(4), abs=1e-12)
    j = uncertainty.jackknife(mean**2, left_out**2)
    assert j['bias'] == pytest.approx(s2/R, rel=1e-10)
    assert j['estimate'] == pytest.approx(mean**2-s2/R, rel=1e-12)
    # a complex value has a covariance of its real and imaginary parts
    z = v+1j*v[::-1]**2
    j = uncertainty.jackknife(z.mean(axis=0), (z.sum(axis=0)-z)/(R-1))
    for i in range(4):
        cov = np.cov(z[:, i].real, z[:, i].imag)/R
        assert j['cov'][i] == pytest.approx(cov, rel=1e-10)
        assert j['se'][i] == pytest.approx(np.sqrt(np.trace(cov)), rel=1e-10)
    with pytest.raises(ValueError):
        uncertainty.jackknife(mean[:2], left_out)


def test_jackknife_error_of_beta_is_the_propagated_one(slab):
    """beta of pooled tables is nonlinear in them. Its first-order change with
    the error of each element, by differences of the dense solve, gives the
    variance to expect; the terms left out are of second order, 1e-2 here."""
    M, R, size = slab.M, 12, 0.01
    z = np.random.default_rng(3).standard_normal((R, *M.shape[1:]))
    runs = [with_error(M, y, size) for y in z]
    h = 1e-5
    first = np.array([(beta_by_hand(with_error(M, y, h))-beta_by_hand(with_error(M, y, -h)))/(2*h) for y in z])
    full = beta(pooled(runs))
    left_out = np.array([beta(pooled(runs[:j]+runs[j+1:])) for j in range(R)])
    assert full == pytest.approx(beta_by_hand(np.mean(runs, axis=0)), rel=1e-10)
    got = uncertainty.jackknife(full, left_out)
    assert got['se'] == pytest.approx(size*first.std(ddof=1)/np.sqrt(R), rel=2e-2)
    # over all possible errors the variance of beta is the sum over the elements
    gradient = np.array([(beta_by_hand(with_error(M, e, h))-beta_by_hand(with_error(M, e, -h)))/(2*h)
                         for e in np.eye(M[0].size).reshape(-1, *M.shape[1:])])
    chi2 = (R-1)*(got['se']/(size*np.linalg.norm(gradient)/np.sqrt(R)))**2
    assert stats.chi2.ppf(1e-3, R-1) < chi2 < stats.chi2.ppf(1-1e-3, R-1)


def test_bias_falls_as_one_over_the_histories(slab):
    """Errors that cancel in the sum of the runs: the pooled tables are exact,
    so every deviation is the bias. The mean of the results of single runs is
    off by a term in 1/histories; two run lengths give its limit. The bias
    of the pooled result by the jackknife is smaller by the number of runs - 1."""
    M = slab.M
    z = np.random.default_rng(5).standard_normal((3, *M.shape[1:]))
    z = np.concatenate([z, -z])
    exact, R = beta_by_hand(M), 6
    off = []
    for size in (0.08, 0.04):                                   # four times the histories
        runs = [with_error(M, y, size) for y in z]
        single = np.mean([beta(pooled([r])) for r in runs])
        full = beta(pooled(runs))
        assert full == pytest.approx(exact, rel=1e-12)
        off.append(single-exact)
        j = uncertainty.jackknife(full, [beta(pooled(runs[:i]+runs[i+1:])) for i in range(R)])
        assert (R-1)*j['bias'] == pytest.approx(single-exact, rel=0.1)
    assert abs(off[0]) > 1e-4*exact
    assert off[0]/off[1] == pytest.approx(4, rel=0.05)
    assert abs((4*off[1]-off[0])/3) < 0.02*abs(off[0])               # the limit is the exact value


def test_pool_is_the_sum_of_the_tables(slab):
    M = slab.M
    a, b = with_error(M, np.random.default_rng(7).standard_normal(M.shape[1:]), 0.05), M
    op = pooled([a, b])
    x = (a+b)[0].sum(axis=(1, 3))/(a+b)[0].sum()
    k = (a+b)[0].sum()/2
    for w in W[1:]:
        want = ds.generation_matrix((a+b)/2, x, k, LAM, 1j*w)
        assert ds.relative_difference(np.asarray(op.K(1j*w)), want) < 1e-11
    given = uncertainty.ReplicaPool()
    with pytest.raises(ValueError):
        given.inputs()


# ------------------------------------------------------- statistics of a set

def test_statistics_of_complex_values():
    rng = np.random.default_rng(11)
    K = 2*np.exp(0.3j)*(1+0.1*(rng.standard_normal((9, 5))+1j*rng.standard_normal((9, 5))))
    s = uncertainty.field_stats(K)
    assert (s.R, s.dof) == (9, 8)
    for i in range(5):
        cov = np.cov(K[:, i].real, K[:, i].imag)
        assert s.cov_mean[i] == pytest.approx(cov/9, rel=1e-12)
        assert s.se[i] == pytest.approx(np.sqrt(np.trace(cov)/9), rel=1e-12)
        assert s.gain_sd[i] == pytest.approx(np.std(np.log(abs(K[:, i])), ddof=1), rel=1e-12)
        assert s.phase_se[i] == pytest.approx(np.std(np.angle(K[:, i]/K[:, i].mean()), ddof=1)/3, rel=1e-12)
    assert s.rel_se == pytest.approx(s.se/abs(K.mean(axis=0)), rel=1e-12)
    one = uncertainty.scalar_stats([1.0, 2.0, 4.0])
    assert one['mean'] == pytest.approx(7/3) and one['se'] == pytest.approx(np.sqrt(7/3)/np.sqrt(3))
    assert list(uncertainty.bias_flag([1.0, 1.0, np.nan], [1.1, 1.3, 1.0], [0.2, 0.2, 0.2])) == [False, True, True]
    with pytest.raises((TFMDataError, ValueError)):
        uncertainty.field_stats(K[:1])


def test_error_from_the_kernels_of_fixed_source_runs():
    """Values that are linear in the runs: both forms give s/sqrt(n)."""
    a = np.random.default_rng(13).standard_normal((6, 3))+1j*np.random.default_rng(14).standard_normal((6, 3))
    want = np.sqrt((a.real.var(axis=0, ddof=1)+a.imag.var(axis=0, ddof=1))/6)
    assert uncertainty.kernel_set_se(a) == pytest.approx(want, rel=1e-12)
    se = uncertainty.kernel_jackknife_se((a.sum(axis=0)-a)/5)
    assert se == pytest.approx(want, rel=1e-12)
    splits = uncertainty.half_splits(6)
    assert len(splits) == 10 and all(sorted(p+q) == list(range(6)) and 0 in p for p, q in splits)
    ratio = [abs(a[list(p)].mean(axis=0)-a[list(q)].mean(axis=0))/se for p, q in splits]
    assert np.max(ratio) < uncertainty.kt2_ratio_ceiling(6) == pytest.approx(2*np.sqrt(5))
    # the largest ratio: all runs of a half off by the same amount
    c = np.array([1.0, 1, 1, -1, -1, -1])
    assert 2/uncertainty.kernel_jackknife_se(-c/5) == pytest.approx(2*np.sqrt(5), rel=1e-12)
    got = uncertainty.kt2_halves(np.array([[[9.0]], [[1.0]], [[5.0]]]), np.zeros((3, 1, 1)), np.ones((3, 1, 1)),
                                 np.array([10.0, 200.0, 300.0]))
    assert got['n_points'] == 2 and got['fraction'] == 0.5 and got['max_ratio_above'] == 5


def test_spread_of_variants_and_deviation_from_a_reference():
    ref = np.array([[[1.0+0j, -4.0]], [[2.0, 1.0]]])
    other = ref+np.array([[[0.0, 0.4]], [[0.1j, 0.0]]])
    got = uncertainty.systematic_spread({'a': ref, 'b': other}, omega=np.array([1.0, 10.0]), bands=[('high', 5, 20)])
    assert got['spread_per_omega'] == pytest.approx([0.1, 0.05], rel=1e-12)
    assert got['variants']['b']['bands']['high'] == pytest.approx(0.05, rel=1e-12)
    x = np.array([[1.0, 5.0], [3.0, 5.2], [2.0, 5.1]])
    z = uncertainty.moment_z(x, [1.5, 5.1], se_source='replica', rel_se_max=10)
    assert z['z'] == pytest.approx([0.5*np.sqrt(3), 0], abs=1e-9)
    z = uncertainty.moment_z(x, [1.5, 5.1], se_source='max', batch_std=np.full((3, 2), 2.0), rel_se_max=10)
    assert z['z'][0] == pytest.approx(0.5/(2/np.sqrt(3)), rel=1e-12)
    assert z['thresholds']['3.3']['expected_count_normal'] == pytest.approx(4*stats.norm.sf(3.3), rel=1e-9)


def test_comparison_with_a_reference():
    """Tests of a mean against an exact value and against another set."""
    v = np.random.default_rng(17).normal(1.0, 0.1, 10)
    limit = stats.t.ppf(1-(1-0.95**0.25)/2, 9)*v.std(ddof=1)/np.sqrt(10)
    for shift, wanted in ((0.99, True), (1.01, False)):
        got = compare.scalar_mc_vs_exact(v, v.mean()+shift*limit, n_scalars=4, family=0.95)
        assert got['pass'] is wanted
    K = v[:, None]*np.exp(1j*np.random.default_rng(18).normal(0, 0.1, (10, 1)))
    d = np.array([K.mean().real-0.9, K.mean().imag])
    cov = np.cov(K[:, 0].real, K[:, 0].imag)/10
    assert compare.hotelling_t2(K, np.array([0.9+0j]))['T2'] == pytest.approx([d@np.linalg.solve(cov, d)], rel=1e-9)
    alpha = 1-0.95**(1/5)
    want = 2*9/8*stats.f.ppf(1-alpha, 2, 8)
    assert compare.hotelling_critical(10, 5, 0.95) == pytest.approx(want, rel=1e-9)
    # ordered tests with a level that grows as tests are passed
    p = [0.2, 0.001, 0.012, 0.03]
    got = compare.holm_sidak(p, 0.95)
    assert list(got['rejected']) == [False, True, True, False]


# ------------------------------------------------- the kernel as a system in time

def test_linear_system_has_the_response_of_the_kernel(slab):
    """Exponential times, and two exponentials with twice the variance."""
    M = slab.M.copy()
    x, k = slab.x, slab.k
    M[2] = 3*M[1].sum(axis=1)[:, None]**2/M[0].sum(axis=1)[:, None]*M[0]/M[0].sum(axis=1)[:, None]
    M[1] = M[1].sum(axis=1)[:, None]*M[0]/M[0].sum(axis=1)[:, None]                     # one time per type
    modes = [SourceMode(), ProductionScalingMode(region=[0])]
    detectors = [Detector('births'), Detector('production', [2])]
    steady = np.einsum('ihdb->id', M[0])/k
    size = 3*N
    for policy in ('two_moment', 'exponential'):
        used = M.copy()
        if policy == 'exponential':
            used[2] = 2*M[1]**2/M[0]
        system = realization.realize(pooled([M], kernel_policy=policy), modes, detectors)
        want = []
        for w in W:
            K = ds.generation_matrix(used, x, k, LAM, 1j*w)
            H = ds.decay_factors(LAM, 1j*w)[:, None]
            part = np.arange(N) == 0
            q = np.zeros((size, 2), dtype=complex)
            q[:N, 0] = x[0]/x[0].sum()
            q[:, 1] = (H*np.where(part, steady, 0)).ravel()
            z = np.linalg.solve(np.eye(size)-K, q)
            made = ((K.reshape(3, N, size)/H[..., None])@z).sum(axis=0)
            want.append([z.sum(axis=0), made[2]])
        got = system.frequency_response(W)
        for iw in range(len(W)):
            assert ds.relative_difference(got[iw], np.array(want[iw])) < 1e-9, (policy, W[iw])
        # one pole at zero, all others stable, each a zero of det(I - K)
        poles = system.poles()
        order = np.argsort(abs(poles))
        assert abs(poles[order[0]]) < 1e-9 and np.all(poles[order[1:]].real < 0)
        slow = poles[order[1]].real
        assert -LAM[0] < slow < -0.9*LAM[0]              # precursors of a shape that dies out, fed a little by it
        I_K = np.eye(size)-ds.generation_matrix(used, x, k, LAM, slow)
        assert np.linalg.svd(I_K, compute_uv=False)[-1] < 1e-9
        assert system.record()['residue_s'] == pytest.approx(residue(used, slab), rel=1e-9)
    with pytest.raises(TFMDataError):                       # a gamma law is no finite system
        realization.realize(pooled([slab.M], kernel_policy='gamma'), modes, detectors)


def residue(M, slab):
    G = M/slab.x[:, None]
    share = np.einsum('id,ihdb,hb->i', slab.psi, G[0], slab.x)/slab.k
    Lambda = np.einsum('id,ihdb,hb->', slab.psi, G[1], slab.x)/slab.k
    return Lambda+np.sum(share[1:]/LAM)
