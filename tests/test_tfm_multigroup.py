"""Absorption and scattering changes at a chosen energy, two groups.

A change of a removal in group g acts as a source of neutrons in group g, not
as a source of births. The matrix method with injection columns is exact for
the discrete slab, so it must give the dense finite-volume solution of
``dense_slab`` to roundoff; the tolerances leave a margin of 100 for the
critical pole at low frequency.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import dense_slab as ds
from msrnoise.mesh import slab_1d
from msrnoise.tfm import TFMDataError, frequency
from msrnoise.tfm.detectors import Detector
from msrnoise.tfm.energy import (InjectionColumns, InjectionMode, absorber_strengths,
                                 closure_b_shape, injection_importance, scatter_strengths)
from msrnoise.tfm.manufactured_mg import ManufacturedMG
from msrnoise.tfm.modes import AbsorptionMode

N, LENGTH = 6, 60.0
H = LENGTH/N
W = np.array([1e-2, 0.7, 30.0, 4e3])
FACES = ('reflecting', 'zero_flux')
EPS = 0.01


def constants():
    """Two groups with one birth spectrum, as the exact model requires."""
    d = ds.two_groups(0.0)
    return replace(d, chi_d=np.array([d.chi_p, d.chi_p]))


def solver(d):
    return ManufacturedMG(slab_1d(LENGTH, N), d.D, d.v, d.sa, d.nsf, d.precursors(),
                          scatter=d.scatter, chi_prompt=d.chi_p, left=FACES[0], right=FACES[1],
                          edges_eV=[0.0, 1.0, 2e7])


@pytest.fixture(scope='module')
def slab():
    d = constants()
    m = ds.fission_matrices(d, N, LENGTH)
    critical = replace(d, nsf=d.nsf/m['k'])

    def matrix(w):
        return ds.fv_matrix(critical, np.full(N, H), w, faces=FACES)

    phi = np.linalg.svd(matrix(0.0))[2][-1].conj().real[:2*N].reshape(2, N)
    phi = phi/(np.sum(critical.nsf[:, None]*phi)*H)                    # one birth per second
    return SimpleNamespace(d=d, critical=critical, exact=m, k=m['k'], phi=phi, matrix=matrix,
                           model=solver(d), op=solver(d).operator())


def test_model_equals_the_exact_matrices(slab):
    s, m = slab, slab.exact
    assert s.model.k == pytest.approx(s.k, rel=1e-12)
    assert ds.relative_difference(s.model.phi0, s.phi) < 1e-11
    assert ds.relative_difference(s.model.x0_by_type, m['x']) < 1e-11
    assert ds.relative_difference(s.op.psi, m['psi'].ravel()) < 1e-10
    decay = np.concatenate([[1.0], s.d.lam/(s.d.lam+3j)])
    want = (decay[:, None, None, None]*m['transfer'](3j)/s.k).transpose(0, 2, 1, 3)
    assert ds.relative_difference(np.asarray(s.op.K(3j)), want.reshape(3*N, 3*N)) < 1e-11
    # one injected neutron: production by type, and its absorption
    col = s.model.injection_columns([(2, 0), (4, 1)])
    quiet = ds.fv_matrix(replace(s.d, nsf=0*s.d.nsf), np.full(N, H), 0.0, faces=FACES)
    R = np.linalg.inv(quiet[:2*N, :2*N].real)[:, [2, N+4]].reshape(2, N, 2)
    share = np.vstack([1-s.d.beta.sum(axis=0), s.d.beta])*s.d.nsf
    assert ds.relative_difference(col.P, np.einsum('tg,gdj->tdj', share, R)) < 1e-11
    assert ds.relative_difference(col.absorption[0], np.einsum('g,gdj->dj', s.d.sa, R)) < 1e-11


def sources(s):
    """Three changes of 1 %: absorption in the fast group of cells 0 to 2,
    absorption in the slow group of cell 4, down-scattering in cell 3."""
    col = s.model.injection_columns()
    fast = {(c, 0): s.model.absorption_rates(0)[c] for c in range(3)}
    slow = {(4, 1): s.model.absorption_rates(1)[4]}
    down = np.where(np.arange(N) == 3, s.model.scatter_rates(0, 1), 0.0)
    modes = [InjectionMode.absorber(col, fast, EPS, 'fast'),
             InjectionMode.absorber(col, slow, EPS, 'slow'),
             InjectionMode(col, scatter_strengths(down, EPS, 0, 1), 'down', absorbed=0.0)]
    b = np.zeros((4*N, 3))
    own = np.zeros((N, 3))
    d, phi = s.d, s.phi
    b[:3, 0] = -EPS*d.sa[0]*phi[0, :3]
    b[N+4, 1] = -EPS*d.sa[1]*phi[1, 4]
    b[3, 2], b[N+3, 2] = [sign*EPS*d.scatter[1, 0]*phi[0, 3] for sign in (-1, 1)]
    own[:3, 0], own[4, 1] = -b[:3, 0]*H, -b[N+4, 1]*H
    return modes, b, own


def test_response_equals_the_finite_volume_solution(slab):
    s = slab
    modes, b, own = sources(s)
    detectors = [Detector('births'), Detector('production', [5]), Detector('absorption', [2, 4])]
    got = frequency.solve(s.op, W, modes, detectors).K
    c = s.critical
    other = [s.model.fv_response(W, modes, detectors)['K'],
             s.model.uzero_response(W, modes, detectors)['K']]
    for iw, w in enumerate(W):
        y = np.linalg.solve(s.matrix(w), b).reshape(4, N, 3)
        births = (np.einsum('g,gdm->dm', (1-c.beta.sum(axis=0))*c.nsf, y[:2])
                  + np.einsum('f,fdm->dm', c.lam, y[2:]))*H
        made = np.einsum('g,gdm->dm', c.nsf, y[:2])*H
        gone = np.einsum('g,gdm->dm', c.sa, y[:2])*H+own
        want = np.array([births.sum(axis=0), made[5], gone[2]+gone[4]])
        for k in other:
            assert ds.relative_difference(k[iw], want) < 1e-8, w
        assert ds.relative_difference(got[iw, :2], want[:2]) < 1e-8, w
        # later births reach the absorption detector with a time distribution from two moments
        assert ds.relative_difference(got[iw, 2], want[2]) < (0.02 if w > 100 else 1e-6), w


def test_births_are_a_poor_stand_in_for_removed_neutrons(slab):
    """The mode without energy puts the removed neutrons back as average
    births. With two groups that is off by several percent; the injection
    columns are not."""
    s = slab
    modes, b, _ = sources(s)
    removed = np.where(np.arange(N) < 3, EPS*s.d.sa[0]*s.phi[0]*H, 0.0)
    shape = closure_b_shape(s.op, removed)
    blunt = AbsorptionMode(shape=shape)
    det = [Detector('production')]
    k = frequency.solve(s.op, W, [modes[0], blunt], det).K[:, 0]
    assert np.min(np.abs(k[:, 1]/k[:, 0]-1)) > 0.01
    # one group: the two are the same
    d = ds.one_group(0.0)
    one = ManufacturedMG(slab_1d(LENGTH, N), d.D[0], d.v[0], d.sa[0], d.nsf[0], d.precursors(),
                         left=FACES[0], right=FACES[1])
    col = one.injection_columns()
    inject = InjectionMode.absorber(col, one.absorption_rates(0), EPS)
    k = frequency.solve(one.operator(), W, [inject, AbsorptionMode()], det).K[:, 0]
    assert np.max(np.abs(k[:, 0]/(EPS*k[:, 1])-1)) < 1e-8


def test_importance_is_the_change_of_k(slab):
    """A change of k by a small absorber, from the eigenvalue of the changed
    matrices, against the first-order worth of the injected neutrons."""
    s = slab
    col = s.model.injection_columns()
    worth = injection_importance(s.op, col).reshape(2, N)
    quiet = ds.fv_matrix(replace(s.d, nsf=0*s.d.nsf), np.full(N, H), 0.0,
                         faces=FACES)[:2*N, :2*N].real
    births = np.kron(np.outer(s.d.chi_p, s.d.nsf), np.eye(N))

    def k_of(change):
        return np.max(np.linalg.eigvals(np.linalg.solve(quiet+np.diag(change), births)).real)

    for g, c in ((0, 1), (1, 1), (1, 5)):
        step = np.zeros(2*N)
        step[g*N+c] = 1e-3*s.d.sa[g]
        slope = (k_of(step)-k_of(-step))/2/s.k
        assert -1e-3*s.d.sa[g]*s.phi[g, c]*H*worth[g, c] == pytest.approx(slope, rel=1e-5)
    modes, b, _ = sources(s)
    want = np.array([worth.ravel()@(b[:2*N, m]*H) for m in range(3)])
    assert s.model.worth(modes).real == pytest.approx(want, rel=1e-9)


def test_kernels_from_moments_of_the_columns(slab):
    """With moments in place of the exact time distribution the source keeps
    its static value, its slope at zero, and the two-moment form."""
    s = slab
    col = s.model.injection_columns([(1, 0)])
    plain = InjectionColumns(col.P, col.moments, col.sites, col.edges_eV,
                             absorption=col.absorption)
    mode = InjectionMode(plain, 2.0, kernel='exponential', absorbed=0.0)
    mean = col.moments[1]/col.moments[0]
    decay = np.concatenate([[1.0], s.d.lam/(s.d.lam+30j)])[:, None]
    want = 2*decay/s.k*(col.P/(1+30j*mean))[:, :, 0]
    assert ds.relative_difference(mode.vector(s.op, 30j).reshape(3, N), want) < 1e-12
    exact = frequency.solve(s.op, W[:3], [InjectionMode(col, 2.0)], [Detector('births')]).K
    for form in ('two_moment', 'gamma', 'exponential'):
        got = frequency.solve(s.op, W[:3], [InjectionMode(plain, 2.0, kernel=form)],
                              [Detector('births')]).K
        assert ds.relative_difference(got, exact) < 1e-3
    slow = frequency.solve(s.op, W, [mode], [Detector('absorption')])
    assert np.all(np.isfinite(slow.K))


def test_strength_helpers():
    assert absorber_strengths(np.array([1.0, 2.0]), 0.1) == pytest.approx([-0.1, -0.2])
    assert absorber_strengths({(0, 1): 3.0}, 0.1) == {(0, 1): pytest.approx(-0.3)}
    got = scatter_strengths({2: 5.0}, 0.1, 0, 1)
    assert got == {(2, 0): pytest.approx(-0.5), (2, 1): pytest.approx(0.5)}
    with pytest.raises(ValueError):
        absorber_strengths(np.array([1.0]), np.nan)


def test_refusals(slab):
    s = slab
    col = s.model.injection_columns([(1, 0), (2, 1)])
    P, m, sites, edges = col.P, col.moments, col.sites, col.edges_eV
    bad = [(P, 2*m, sites, edges), (-P, -m, sites, edges), (P, m, sites[:1], edges),
           (P, m, [(1, 0), (1, 0)], edges), (P, m, [(1, 0), (9, 1)], edges),
           (P, m, [(1, 0), (2, 5)], edges), (P, m, sites, edges[::-1])]
    for args in bad:
        with pytest.raises(ValueError):
            InjectionColumns(*args)
    with pytest.raises(TFMDataError):
        InjectionMode(col, {(3, 0): 1.0})                             # no such column
    with pytest.raises(TFMDataError):                                  # absorbed not given
        frequency.solve(s.op, W, [InjectionMode(col, 1.0)], [Detector('absorption')])
    with pytest.raises(TFMDataError):
        InjectionMode(InjectionColumns(P[:, :4], m[:, :, :4], sites, edges), 1.0).check(s.op)
    with pytest.raises(TFMDataError):                   # delayed births with another spectrum
        solver(ds.two_groups(0.0))
    with pytest.raises(ValueError):
        InjectionMode(col, 1.0, kernel='flat')
