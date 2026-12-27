"""The transient fission matrix against exact matrices and closed forms.

``dense_slab.fission_matrices`` gives the exact matrices of a two-group slab
with leakage on one face, so births of different type and place have different
importance. The tables that a Monte Carlo run would score, M[dest, born] per
source neutron, are formed from them, and every result of the operator is
compared with the same quantity computed here from the exact matrices.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

import dense_slab as ds
from msrnoise.mesh import Mesh1D, slab_1d
from msrnoise.tfm import compare, flow, frequency, kernels, manufactured, verification, wp5
from msrnoise.tfm import TFMDataError
from msrnoise.tfm.detectors import Detector
from msrnoise.tfm.modes import AbsorptionMode, ProductionScalingMode, SourceMode
from msrnoise.tfm.operator import MomentSet, TFMOperator

N, LENGTH = 6, 60.0
W = np.array([1e-2, 0.7, 30.0, 4e3])
LAM = np.array([0.05, 0.6])


@pytest.fixture(scope='module')
def exact():
    d = ds.two_groups()
    m = ds.fission_matrices(d, N, LENGTH)
    x = m['x'][:, None, :]
    G = m['G']                                                     # moment, i, h, dest, born
    M = np.einsum('mihdb,hb->mihdb', G, m['x'])                      # joint: per source neutron
    nu = M[0].sum(axis=0)                                            # h, dest, born
    delayed = M[0, 1:].transpose(1, 2, 3, 0)                           # h, dest, born, family
    typed = dict(prompt=M[:, 0].transpose(1, 0, 2, 3), total=M.sum(axis=1).transpose(1, 0, 2, 3),
                 delayed=M[:, 1:].transpose(2, 0, 3, 4, 1))
    moments = MomentSet(M[:, 0].sum(axis=1), M[:, 1:].sum(axis=2).transpose(0, 2, 3, 1),
                        M.sum(axis=(1, 2)), born_type=typed)
    absorbed = np.einsum('mhdb,hb->hmdb', m['absorbed'], m['x'])
    return SimpleNamespace(d=d, x=m['x'], psi=m['psi'], k=m['k'], G=G, M=M, nu=nu,
                           delayed=delayed, moments=moments, absorbed=absorbed, ones=x*0+1)


def build(e, **kw):
    kw = dict(dict(grouping='family', absorption=e.absorbed), **kw)
    return TFMOperator.from_arrays(e.nu, e.delayed, LAM, e.moments, **kw)


def kernel_by_hand(e, s, resolved=False):
    return ds.generation_matrix(e.M, e.x, e.k, LAM, s, resolved)


# ------------------------------------------------------------ steady state, parameters

def test_state_is_critical_with_births_and_importance(exact):
    e, op = exact, build(exact)
    x, psi = e.x.ravel(), e.psi.ravel()
    assert op.k == pytest.approx(e.k, rel=1e-12)
    assert ds.relative_difference(op.x0, x) < 1e-11
    assert ds.relative_difference(op.psi, psi) < 1e-11
    K0 = np.asarray(op.K(0.0))
    want = e.G[0].transpose(0, 2, 1, 3).reshape(3*N, 3*N)/e.k
    assert ds.relative_difference(K0, want) < 1e-12
    assert ds.relative_difference(K0@x, x) < 1e-12 and ds.relative_difference(psi@K0, psi) < 1e-12
    assert np.sum(op.x0) == pytest.approx(1) and op.psi@op.x0 == pytest.approx(1)
    # the exact matrices are not symmetric: the transposed ones give another importance
    assert ds.relative_difference(want.T, want) > 0.1 and ds.relative_difference(psi, x) > 0.1


def by_hand(e):
    """beta of each family and Lambda, with importance as weight, 7.4."""
    beta = np.array([np.einsum('d,hdb,hb->', e.psi[f], e.G[0, f], e.x) for f in (1, 2)])/e.k
    Lambda = np.einsum('id,ihdb,hb->', e.psi, shared_time(e)*e.G[0], e.x)/e.k
    return beta, Lambda


def shared_time(e):
    mean = e.M[1].sum(axis=1)/e.M[0].sum(axis=1)                         # i, dest, born
    return mean[:, None]


@pytest.mark.parametrize('grouping', ['family', 'pooled'])
def test_kinetic_parameters(exact, grouping):
    e, op = exact, build(exact, grouping=grouping)
    beta, Lambda = by_hand(e)
    if grouping == 'pooled':                                    # one importance for both families
        share = e.x[1:]/e.x[1:].sum(axis=0)
        merged = np.array([np.einsum('hdb,hb->db', e.G[0, i, 1:], share) for i in range(3)])
        A = np.block([[e.G[0, 0, 0], merged[0]],
                      [e.G[0, 1:, 0].sum(axis=0), merged[1:].sum(axis=0)]])
        val, left = np.linalg.eig(A.T)
        psi = np.abs(left[:, np.argmax(val.real)].real)
        x = np.concatenate([e.x[0], e.x[1:].sum(axis=0)])
        psi = (psi/(psi@x)).reshape(2, N)
        beta = np.array([np.einsum('d,hdb,hb->', psi[1], e.G[0, f], e.x) for f in (1, 2)])/e.k
        T = shared_time(e)
        Lambda = sum(np.einsum('d,hdb,hb->', psi[min(i, 1)], T[i]*e.G[0, i], e.x)
                     for i in range(3))/e.k
    got = op.parameters()['operator']
    assert got['beta_by_family'] == pytest.approx(beta, rel=1e-10)
    assert got['Lambda_c_s'] == pytest.approx(Lambda, rel=1e-10)
    r = op.residue()
    assert r['psi_K1_x0_s'] == pytest.approx(Lambda+np.sum(beta/LAM), rel=1e-10)
    # x0 follows the birth fractions, so the parameters from summed rows agree
    rows = op.moment_row_parameters()
    assert rows['beta_by_family'] == pytest.approx(beta, rel=1e-10)
    assert rows['Lambda_TFM_s'] == pytest.approx(Lambda/e.k, rel=1e-10)
    # delayed births are worth more here: their share alone is not beta
    assert abs(e.x[1:].sum()/beta.sum()-1) > 0.01


def test_type_blind_matrix_misses_the_importance_of_delayed_births(exact):
    e, op = exact, build(exact, grouping='blind', absorption=None)
    full = e.M[0].sum(axis=(0, 1))/e.x.sum(axis=0)
    assert op.k == pytest.approx(np.max(np.linalg.eigvals(full).real), rel=1e-11)
    blind = sum(op.parameters()['operator']['beta_by_family'])
    assert abs(blind/by_hand(e)[0].sum()-1) > 0.005


@pytest.mark.parametrize('resolved', [False, True])
def test_kernel_at_frequency(exact, resolved):
    e = exact
    op = build(e, born_kernels='resolved' if resolved else 'independent')
    c2 = e.M[0]*e.M[2]/e.M[1]**2-1
    assert c2.min() < 1 < c2.max()                         # both branches occur
    for w in W:
        want = kernel_by_hand(e, 1j*w, resolved)
        assert ds.relative_difference(np.asarray(op.K(1j*w)), want) < 1e-11
        assert ds.relative_difference(np.asarray(op.I_minus_K(1j*w)),
                                      np.eye(3*N)-want) < 1e-11
    # the derivative at zero
    h = 1e-20
    slope = -np.imag(kernel_by_hand(e, 1j*0+1j*h, resolved))/h
    assert ds.relative_difference(np.asarray(op.K1()), slope) < 1e-9


def test_response_of_every_mode_and_detector(exact):
    """Y = R (I - K)^-1 q + direct, 7.5, with every part written out."""
    e, op = exact, build(exact)
    part = np.arange(N) < 3
    modes = [SourceMode(), ProductionScalingMode(region=[0, 1, 2]), AbsorptionMode(region=[0, 1, 2])]
    detectors = [Detector('births'), Detector('production', [4, 5]), Detector('absorption', [2]),
                 Detector('production', [1], normalize='own')]
    got = frequency.solve(op, W, modes, detectors)
    steady = np.einsum('ihdb,hb->id', e.G[0], e.x)/e.k                      # production by type
    lost = np.einsum('hdb,hb->hd', e.absorbed[:, 0]/e.x[:, None], e.x)       # by birth type
    for iw, w in enumerate(W):
        s = 1j*w
        K = kernel_by_hand(e, s)
        F = np.array([ds.time_transform(*e.M[:, i].sum(axis=1), s) for i in range(3)])
        flight = np.einsum('ihdb,idb->idhb', e.G[0], F)/e.k                    # no decay factor
        A = np.einsum('hdb,hdb->dhb', e.absorbed[:, 0]/e.x[:, None],
                      np.array([ds.time_transform(*e.absorbed[h], s) for h in range(3)]))
        removed = np.where(part, -lost, 0.0)
        q = np.zeros((3*N, 3), dtype=complex)
        q[:N, 0] = e.x[0]/e.x[0].sum()
        q[:, 1] = (ds.decay_factors(LAM, s)[:, None]*np.where(part, steady, 0)).ravel()
        q[:, 2] = K@removed.ravel()
        z = np.linalg.solve(np.eye(3*N)-K, q)
        z_all = z.copy()
        z_all[:, 2] += removed.ravel()                  # removed births also stop producing
        made = np.einsum('idhb,hbm->dm', flight, z_all.reshape(3, N, 3))
        made[:, 1] += np.where(part, steady.sum(axis=0), 0)
        gone = np.einsum('dhb,hbm->dm', A, z_all.reshape(3, N, 3))
        gone[:, 2] += np.where(part, lost.sum(axis=0), 0)
        want = np.array([z.sum(axis=0), made[4:].sum(axis=0), gone[2], made[1]/steady[:, 1].sum()])
        assert ds.relative_difference(got.K[iw], want) < 1e-8, w
    back = frequency.to_mpact_layout(got)
    assert np.array_equal(back['kernel'].transpose(0, 2, 1), got.K)


def test_transpose_identity_of_the_adjoint_solve(exact):
    op = build(exact)
    det, modes = [Detector('births', [3])], [SourceMode(region=[1])]
    a = frequency.solve(op, W, modes, det, adjoint=True).K
    b = frequency.solve(op, W, modes, det, adjoint=False).K
    assert ds.relative_difference(a, b) < 1e-9


# ---------------------------------------------------------------- time distributions

def test_time_distributions_of_known_shape():
    s = 1j*np.array([0.3, 40.0])
    t = np.array([0.02])
    for v in s:
        # c2 = 1 is one exponential, c2 = 0 a fixed delay, c2 = 1/3 a gamma law of order 3
        for m2, want in ((2*t**2, 1/(1+v*t)), (t**2, np.exp(-v*t)), (4/3*t**2, (1+v*t/3)**-3)):
            k = kernels.two_moment(np.ones(1), t, m2)
            assert k.F(v) == pytest.approx(want, rel=1e-12)
            assert k.one_minus_F(v) == pytest.approx(1-want, rel=1e-9)
            assert k.moments()[:, 0] == pytest.approx([1, t[0], m2[0]], rel=1e-12)
        assert kernels.exponential(np.ones(1), t).F(v) == pytest.approx(1/(1+v*t), rel=1e-12)
        assert kernels.Instantaneous(1).F(v) == 1
    below = kernels.two_moment(np.ones(1), t, 0.9*t**2)                 # negative variance
    assert not below.valid[0] and np.isnan(below.F(v)[0])


def test_time_bins():
    """A histogram has the transform of a density that is flat in each bin;
    a linear slope or a shift restores the mean time."""
    edges = np.array([0.0, 0.01, 0.04, 0.2])
    a = np.array([[3.0, 2.0, 1.0]])
    s = 5.0j
    share = a[0]/6
    flat = sum(w*(np.exp(-s*lo)-np.exp(-s*hi))/(s*(hi-lo))
               for w, lo, hi in zip(share, edges, edges[1:]))
    assert kernels.binned(a, edges).F(s) == pytest.approx([flat], rel=1e-12)
    mean = share@(edges[1:]+edges[:-1])/2
    target = 1.05*mean
    m0, m1 = np.ones(1), np.array([target])
    tilted = kernels.binned_moment(a, edges, m0, m1)
    slope = (target-mean)/(share@np.diff(edges)/6)
    x = np.linspace(-1, 1, 20001)
    want = 0
    for w, lo, hi in zip(share, edges, edges[1:]):
        t = (lo+hi)/2+x*(hi-lo)/2
        want += w*np.trapezoid((1+slope*x)/2*np.exp(-s*t), x)
    assert tilted.F(s) == pytest.approx([want], rel=1e-7)
    assert tilted.mean == pytest.approx([target], rel=1e-12)
    moved = kernels.binned_shift(a, edges, m0, m1)
    assert moved.F(s) == pytest.approx([flat*np.exp(-s*(target-mean))], rel=1e-12)
    cut = kernels.binned_moment(a, edges, m0, np.array([3*mean]))
    assert cut.flags['clipped'][0] and cut.mean[0] < 3*mean
    with pytest.raises((ValueError, TFMDataError)):
        kernels.binned(-a, edges)


def test_histogram_of_a_slab_reproduces_its_response():
    """Time bins of 10 per decade, with the mean restored, against the exact
    distribution: 1e-3 where omega times the mean time is below 0.1."""
    model = slab_model()
    w = np.array([0.1, 10.0, 200.0])
    exact = frequency.solve(model.operator(), w).K
    for policy, tol in (('binned_moment>two_moment', 1e-3), ('two_moment', 1e-3), ('gamma', 1e-2)):
        got = frequency.solve(model.operator(kernel_policy=policy), w).K
        assert ds.relative_difference(got, exact) < tol


# ------------------------------------------------- one group: the finite-volume equations

def slab_model(u=0.0, **kw):
    w = 1+0.5*np.sin(np.arange(9.0))
    mesh = Mesh1D(np.cumsum(w)-w/2, w, w.sum())
    d = ds.one_group(u)
    cls = manufactured.ManufacturedFlowTFM if u else manufactured.ManufacturedTFM
    return cls(mesh, d.medium(), d.precursors(), **kw)


@pytest.mark.parametrize('grouping', ['pooled', 'family', 'blind'])
@pytest.mark.parametrize('u, loop', [(0.0, None), (4.0, None), (4.0, 3.0)])
def test_operator_equals_the_finite_volume_equations(grouping, u, loop):
    """One group has one importance per place, so all groupings describe the
    same slab. With flow the salt carries precursors through the cells and
    back through the loop."""
    kw = dict(loop_time_s=loop, return_fraction=0.8) if u else {}
    model = slab_model(u, **kw)
    op = model.operator(grouping)
    d = ds.one_group(u)
    h = model.mesh.cell_widths
    n = h.size

    def matrix(w, k):
        return ds.fv_matrix(ds.replace(d, nsf=d.nsf/k), h, w, loop, 0.8)

    # criticality and steady state, by bisection on the determinant through its null vector
    loss = matrix(0.0, 1e300).real
    births = loss-matrix(0.0, 1.0).real
    val, vec = np.linalg.eig(np.linalg.solve(loss, births))
    k = val.real.max()
    y0 = np.abs(vec[:, np.argmax(val.real)].real)
    x0 = (1-d.beta.sum())*d.nsf[0]/k*y0[:n]*h + (d.lam[:, None]*y0[n:].reshape(2, n)*h).sum(axis=0)
    y0, x0 = y0/x0.sum(), x0/x0.sum()
    assert op.k == pytest.approx(k, rel=1e-11)
    assert ds.relative_difference(op.bin_values(op.x0), x0) < 1e-10
    if u:                                          # reactivity lost with the salt, in 1e-5
        lost = 1e5*(1/k-d.sa[0]/d.nsf[0])
        assert op.parameters()['flow']['drho_circ_pcm'] == pytest.approx(lost, rel=1e-7)
    where = np.arange(n) < 4
    phi, rate = y0[:n], d.nsf[0]/k*y0[:n]
    b = np.zeros((3*n, 3))
    if grouping == 'blind':
        start = x0
    else:
        start = (1-d.beta.sum())*rate*h
        start = start/start.sum()
    b[:n, 0] = start/h
    b[:n, 1] = (1-d.beta.sum())*rate*where
    b[n:, 1] = (d.beta*rate*where).ravel()
    b[:n, 2] = -d.sa[0]*phi*where
    modes = [SourceMode(), ProductionScalingMode(region=where), AbsorptionMode(region=where)]
    detectors = [Detector('births'), Detector('production', [5]),
                 manufactured.FluxDetector(model, [7])]
    got = frequency.solve(op, W, modes, detectors).K
    for iw, w in enumerate(W):
        y = np.linalg.solve(matrix(w, k), b)
        made = d.nsf[0]/k*y[:n]
        made[:, 1] += rate*where
        real = (1-d.beta.sum())*made*h[:, None]
        for f in range(2):
            real += d.lam[f]*y[(1+f)*n:(2+f)*n]*h[:, None]
        real[:, 0] += start
        want = np.array([real.sum(axis=0), made[5]*h[5], y[7]*h[7]])
        assert ds.relative_difference(got[iw], want) < 1e-7, w


def test_plug_flow_between_bins():
    """A precursor made evenly in one bin decays in another after the transit
    between them, or after passes through the loop."""
    t, lam, s = np.array([0.5, 1.2, 0.7]), 0.3, 2.0j
    got = flow.channel_network(t, loop_time_s=1.9, return_fraction=0.6).emission(lam, s)
    want = ds.plug_emission(t, lam, s, 1.9, 0.6)
    assert ds.relative_difference(got, want) < 1e-12


def test_transport_slab_keeps_the_balance_of_its_medium():
    """Without leakage every neutron born produces nu Sigma_f/Sigma_a, the
    mean time is 1/(v Sigma_a), and a uniform change follows point kinetics."""
    st, sa, nsf, v = 0.4, 0.02, 0.021, 3e5
    pre = [{'beta': 0.006, 'lambda': 0.1}]
    slab = manufactured.SlabSeriesTFM(np.linspace(0, 30, 5), sigma_t=st, sigma_a=sa,
                                      nu_sigma_f=nsf, v=v, precursors=pre)
    # the cosine series is cut, which leaves 1e-6 of the balance
    assert slab.moments[0].sum(axis=0) == pytest.approx(np.full(4, nsf/sa), rel=1e-5)
    assert slab.moments[1].sum(axis=0) == pytest.approx(np.full(4, nsf/sa/(v*sa)), rel=1e-5)
    modes, detectors = [ProductionScalingMode()], [Detector('births'), Detector('production')]
    w = np.array([0.05, 5.0, 2e3])
    D = 1j*w/(v*sa)+0.006*1j*w/(0.1+1j*w)
    made = (1+1j*w/(v*sa))/D
    want = np.stack([(1-0.006*1j*w/(0.1+1j*w))*made, made], axis=1)
    got = slab.continuous_response(w, modes, detectors)['K'][:, :, 0]
    assert ds.relative_difference(got, want) < 1e-6
    op = frequency.solve(slab.operator(kernel_policy='exact'), w, modes, detectors).K[:, :, 0]
    assert ds.relative_difference(op, want) < 1e-5


# ------------------------------------------------------------------- point kinetics

def test_point_kinetics_table():
    """One bin of an infinite medium: the six forms of section 7.6, exactly,
    for uniform changes, and the comparison module's own forms."""
    d = ds.one_group(0.0)
    model = manufactured.ManufacturedTFM(slab_1d(10.0, 1), d.medium(), d.precursors())
    op = model.operator()
    s, L = 1j*W, 1/(d.v[0]*d.sa[0])
    lag = sum(b*s/(l+s) for b, l in zip(d.beta[:, 0], d.lam))
    D, Nd = s*L+lag, 1-lag
    want = np.array([[(1+s*L)/D, Nd*(1+s*L)/D, -Nd/D], [1/D, (1+s*L)/D, -1/D]]).transpose(2, 0, 1)
    modes = [SourceMode(), ProductionScalingMode(), AbsorptionMode()]
    detectors = [Detector('births'), Detector('production')]
    got = frequency.solve(op, W, modes, detectors)
    assert np.max(np.abs(got.K/want-1)) < 1e-9
    own = compare.pk_parameters_tfm_own(op)
    assert own.beta_f == pytest.approx(d.beta[:, 0], rel=1e-12)
    assert own.Lambda == pytest.approx(L, rel=1e-12)
    ref = compare.pk_reference(own, W, modes, detectors)
    assert np.max(np.abs(ref.K/want-1)) < 1e-10
    weighed = compare.pk_reference(own, W, modes, detectors, op=op, weights='worth')
    assert np.max(np.abs(weighed.K/want-1)) < 1e-9
    with pytest.raises(TFMDataError):
        compare.pk_reference(own, W, modes, [Detector('absorption')])


def test_local_change_is_weighted_by_its_importance(exact):
    """At low frequency a local change acts through its worth psi^T q."""
    e, op = exact, build(exact)
    mode = ProductionScalingMode(region=[4, 5])
    steady = np.einsum('ihdb,hb->id', e.G[0], e.x)/e.k
    got = compare.mode_weights(op, mode)
    assert got['worth'] == pytest.approx(np.sum((e.psi*steady)[:, 4:]), rel=1e-10)
    assert got['share'] == pytest.approx(np.sum(steady[:, 4:]), rel=1e-10)
    beta, Lambda = by_hand(e)
    w = np.array([1e-4])
    pole = got['worth']/(1j*w*(Lambda+np.sum(beta/LAM)))
    K = frequency.solve(op, w, [mode], [Detector('births')]).K.ravel()
    assert K == pytest.approx(pole, rel=5e-3)


# --------------------------------------------------------------------- verification

def test_residue_by_complex_step(exact):
    e = exact
    beta, Lambda = by_hand(e)
    got = verification.complex_step_residue(build(e))
    assert got['complex_step']['flight_part_s'] == pytest.approx(Lambda, rel=1e-8)
    assert got['complex_step']['delay_part_s'] == pytest.approx(np.sum(beta/LAM), rel=1e-8)
    with pytest.raises(ValueError):
        verification.complex_step_residue(build(e), h=-1.0)


def test_parameters_against_a_stored_record(exact):
    e = exact
    beta, Lambda = by_hand(e)
    stored = dict(beta_by_family=beta.tolist(), beta=beta.sum(), lambda_s=Lambda/e.k, k=e.k,
                  k_over_sum_production_minus_1=e.k/e.M[0].sum()-1)
    got = verification.parameter_identity(build(e), stored)
    assert max(got['beta_by_family_rel_max'], got['beta_rel'], got['Lambda_TFM_rel'],
               got['k_rel'], got['k_over_sum_M_minus_1_abs_diff']) < 1e-10
    stored['lambda_s'] *= 1.01
    assert verification.parameter_identity(build(e), stored)['Lambda_TFM_rel'] > 0.009


def test_error_measures():
    w = np.array([0.1, 1.0, 10.0])
    ref = np.array([[[1.0, 2.0]], [[1j, 2j]], [[0.0, -4.0]]])
    k = ref*np.array([1.0, 1.02, 1.0])[:, None, None]
    got = verification.relative_error(k, ref, w)
    assert got['max_rel'] == pytest.approx(0.02) and got['omega_at_max_rad_s'] == 1.0
    assert got['max_rel_absmax'] == pytest.approx(0.02)
    assert verification.relative_error(k, ref, w, omega_max=0.5)['max_rel'] == 0
    assert np.isinf(verification.relative_error(k+1e-3, ref)['max_rel'])
    parts = np.stack([ref[..., 0]+ref[..., 1], ref[..., 0], ref[..., 1]], axis=2)
    assert verification.additivity(parts, 0, [1, 2])['max_rel'] == 0
    band = verification.claim_band(ref[:2]*np.array([1.01, 1.2])[:, None, None], ref[:2], w[:2],
                                   gain_max=0.05, phase_max=0.1, detectors=['d'], modes=['a', 'b'])
    assert band['claimed'].tolist() == [True, False]
    assert band['claimed_intervals_rad_s'] == [[0.1, 0.1]]
    with pytest.raises(TFMDataError):
        verification.claim_band(ref, ref, w, gain_max=1, phase_max=1, detectors=['d'],
                                modes=['a', 'b'])


def test_moments_of_a_fixed_source_run_replace_those_of_the_eigenvalue_run(exact):
    e = exact
    m = 2*e.moments.total
    tallied = np.zeros((N, N, 1))
    tallied[:3] = 1.0
    new, where = verification.fixed_source_moments(e.moments, dict(a=tallied, m=m))
    assert where[:3].all() and not where[3:].any()
    assert np.array_equal(new.prompt[:, :3], m[:, :3])
    assert np.array_equal(new.prompt[:, 3:], e.moments.prompt[:, 3:])
    assert np.array_equal(new.delayed[:, :3, :, 1], m[:, :3])
    op = build(e)
    assert verification.is_eigenvalue_policy(op)


# ----------------------------------------------- comparison of fields and statistics

def test_comparison_of_two_fields():
    w = np.array([0.1, 1.0])
    ref = np.array([[[2.0]], [[2j]]])
    got = compare.band_summary(ref*1.03*np.exp(0.01j), ref, w, floor=compare.Floor(0.01, 0.04))
    e = abs(1.03*np.exp(0.01j)-1)
    assert got['all']['max_rel_pointwise'] == pytest.approx(e)
    assert got['all']['max_abs_log_gain'] == pytest.approx(np.log(1.03))
    assert got['all']['max_abs_phase_rad'] == pytest.approx(0.01)
    assert got['all']['floor']['max_margin'] == pytest.approx(2*e/0.09)
    assert got['all']['floor']['pass']
    with pytest.raises(compare.OmegaGridMismatch):
        compare.check_grids(w, w*1.01)


def test_statistics_of_a_comparison():
    """Student and Hotelling tests against their textbook formulas."""
    x = np.array([1.0, 1.2, 0.9, 1.1, 1.3])
    got = compare.scalar_mc_vs_exact(x, 1.0, n_scalars=5)
    se = x.std(ddof=1)/np.sqrt(5)
    level = 1-compare.FAMILY_LEVEL**0.2
    assert got['t'] == pytest.approx(0.1/se)
    assert got['t_critical'] == pytest.approx(stats.t.isf(level/2, 4))
    two = compare.scalar_mc_vs_mc(x, x[::-1]+0.5)
    assert two['z'] == pytest.approx(-0.5/(np.sqrt(2)*se)) and not two['pass']
    z = np.array([1+1j, 1.2+0.7j, 0.9+1.1j, 1.1+1.3j, 1.4+0.8j])
    pairs = np.stack([z.real, z.imag])
    delta = pairs.mean(axis=1)-1
    t2 = delta@np.linalg.solve(np.cov(pairs)/5, delta)
    hot = compare.hotelling_t2(z, 1+1j)
    assert hot['T2'] == pytest.approx(t2, rel=1e-10)
    assert hot['p_value'] == pytest.approx(stats.f.sf(t2*3/8, 2, 3), rel=1e-10)
    p = np.array([0.001, 0.04, 0.03, 0.9])
    holm = compare.holm_sidak(p, 0.95)
    assert list(holm['rejected']) == [True, False, False, False]


def test_reference_layouts(exact, tmp_path):
    got = frequency.solve(build(exact), W, [SourceMode()], [Detector('births'),
                                                             Detector('production')])
    ref = compare.reference_from_response(got)
    ref.check_grid(W)
    back = compare.reference_from_mpact_layout(frequency.to_mpact_layout(got))
    assert np.array_equal(ref.K, got.K) and np.array_equal(back.K, got.K)
    np.savez(tmp_path/'transfer_function.npz', omega=W, g_exact=1/(1+1j*W))
    stored = compare.reference_from_transfer_function(tmp_path/'transfer_function.npz', scale=2.0)
    assert stored.K[:, 0, 0] == pytest.approx(2/(1+1j*W))
    with pytest.raises(TFMDataError):
        compare.reference_from_transfer_function(tmp_path/'transfer_function.npz', sha256='0'*64)


# ----------------------------------------------------------- scalars of other methods

def test_prompt_block_scalars(exact):
    """k of the prompt block, the delayed fraction from it, and the lifetime
    with the importance of prompt births."""
    e, op = exact, build(exact, grouping='pooled')
    A = e.G[0, 0, 0]
    val, right = np.linalg.eig(A)
    x = np.abs(right[:, np.argmax(val.real)].real)
    val2, left = np.linalg.eig(A.T)
    y = np.abs(left[:, np.argmax(val2.real)].real)
    k_p = val.real.max()
    T = shared_time(e)[0, 0]
    life = y@(A*T)@x/(y@A@x)
    got = wp5.rapid_scalars(op)['scalars']
    assert got['k_p'] == pytest.approx(k_p, rel=1e-11)
    assert got['beta_prompt_method'] == pytest.approx(1-k_p/e.k, rel=1e-8)
    assert got['l_eff_s'] == pytest.approx(life, rel=1e-10)
    assert got['Lambda_eff_rapid_s'] == pytest.approx(life/k_p, rel=1e-10)
    slow = wp5.rapid_slow_operator(op)
    K = np.asarray(slow.K(3j))
    want = e.G[0, 0, 0]/e.k/(1+3j*life)
    assert ds.relative_difference(K[:N, :N], want) < 1e-10


def test_band_of_agreement_starts_at_its_anchor():
    """A grid point counts when every reading agrees within both limits; the
    band is the run of such points around 0.01 rad/s, and later runs are listed
    apart."""
    w = np.array([5e-3, 1e-2, 3e-2, 0.2, 1.0, 5.0, 40.0])
    ref = (1+2j)*np.arange(1.0, 15.0).reshape(7, 2, 1)
    factor = np.ones((7, 2, 1), dtype=complex)
    factor[3, 1] = 1.06                             # gain, one detector
    factor[5, 0] = np.exp(-0.2j)                    # phase alone
    factor[4, 0] = 1.04*np.exp(0.09j)               # inside both limits
    got = wp5.informative_band(ref*factor, ref, w, gain_max=0.05, phase_max=0.1, detectors=['a', 'b'], modes=['m'])
    assert got['informative'].tolist() == [True, True, True, False, True, False, True]
    assert got['headline']['run_rad_s'] == [5e-3, 3e-2] and got['headline']['n_points'] == 3
    assert got['also_within_rule_rad_s'] == [[1.0, 1.0], [40.0, 40.0]] and got['n_informative'] == 5
    assert np.allclose(got['gain_spread'][:, 1, 0], [0, 0, 0, 0.06, 0, 0, 0], atol=1e-14)
    assert np.allclose(got['phase_spread'][:, 0, 0], [0, 0, 0, 0, 0.09, 0.2, 0], atol=1e-14)
    assert wp5.anchored_run([True]*3, w[:3])['run_rad_s'] == [5e-3, 3e-2]       # to both ends of the grid
    assert wp5.anchored_run([False, False, True], w[:3])['run_rad_s'] is None
    assert wp5.anchored_run([True, True], w[2:4])['run_rad_s'] is None         # the anchor is not on the grid
    with pytest.raises(ValueError, match='gain_max'):
        wp5.informative_band(ref, ref, w, gain_max=0.0, phase_max=0.1, detectors=['a', 'b'], modes=['m'])
