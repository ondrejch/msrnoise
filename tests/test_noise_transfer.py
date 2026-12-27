"""Noise kernels, importance, detector spectra, and point sources of a slab.

Every expected value comes from outside the package: closed forms, or the
dense matrices and matrix exponentials of ``dense_slab``. One comparison is
between two routes of the package, the spectra of a partly coherent and of an
uncorrelated field on a mesh and without one; there the error must fall in
proportion to the cell width. The two-group medium
there has upscatter, prompt births in both groups, D far from 1, and delayed
fractions that depend on the fissioning group, so that an exchanged index or a
missing factor shows. Unless a test says otherwise the tolerance is 1e-9
relative to the largest reference value: both sides solve the same well
conditioned linear problem, and the critical absorption is known to 1e-10.
"""
import numpy as np
import pytest

import dense_slab as ds
from msrnoise import (analytical, detector, flowing, literature, noise, noise_field, noise_sim,
                      perturbations, reference, spectra, uzero)
from msrnoise.mesh import Mesh1D, slab_1d

RTOL = 1e-9
LENGTH, LOOP, BACK = 50.0, 6.0, 0.8
FACES = [('reflecting', 'reflecting'), ('zero_flux', 'zero_flux')]


def graded_mesh(length, n):
    """Cells of widths 1 : 1.5 in turn."""
    w = np.where(np.arange(n) % 2 == 0, 1.0, 1.5)
    w *= length/w.sum()
    return Mesh1D(np.cumsum(w)-w/2, w, w.sum())


@pytest.fixture(scope='module', params=[(1, FACES[0]), (2, FACES[0]), (2, FACES[1])],
                ids=['one-group', 'two-group', 'two-group-zero-flux'])
def slab(request):
    """(critical data, package system, own steady flux and precursors)."""
    G, faces = request.param
    data = ds.critical(ds.one_group() if G == 1 else ds.two_groups(), LENGTH, LOOP, BACK, faces,
                       bracket=(0.4, 1.3))
    mesh = slab_1d(LENGTH, 36)
    system = noise_sim.flowing_system(mesh, data.medium(), data.precursors(), LOOP, BACK,
                                      verified_band_rad_s=(0.1, 1e3), left=faces[0],
                                      right=faces[1])
    start = ds.steady_start(data, LENGTH, LOOP, BACK, faces)
    mean = ds.cell_averages(ds.ode_matrix(data, 0.0), start, mesh.cell_widths).real
    return dict(data=data, system=system, mesh=mesh, faces=faces, start=start, phi=mean[:G],
                C=mean[2*G:])


def dense(slab, omega):
    return ds.fv_matrix(slab['data'], slab['mesh'].cell_widths, omega, LOOP, BACK, slab['faces'])


def detectors(G):
    w = 0 if G == 1 else (0.3, 1.0)
    return [noise_sim.Detector('all', groups=w),
            noise_sim.Detector('window', 'window', x_lo_cm=10.0, x_hi_cm=30.0, groups=w,
                               normalization='own'),
            noise_sim.Detector('point', 'point', x_cm=41.0, groups=w)]


def rows(slab):
    """The three detectors above, written out over the cells."""
    data, x, h = slab['data'], slab['mesh'].cell_centers, slab['mesh'].cell_widths
    lo, hi = x-h/2, x+h/2
    window = np.clip(np.minimum(hi, 30.0)-np.maximum(lo, 10.0), 0, None)/20.0
    w = np.array([1.0] if data.G == 1 else [0.3, 1.0])
    out = np.array([np.kron(w, f) for f in (h/LENGTH, window, (lo <= 41.0) & (41.0 < hi))])
    out[1] /= out[1]@slab['phi'].ravel()
    return out


def forcing(slab, omega):
    """Unit relative absorption (last group), unit relative fission (all
    groups) with the salt-carried wave, and a source in group 0."""
    d, phi, x = slab['data'], slab['phi'], slab['mesh'].cell_centers
    n = x.size
    b = np.zeros(((d.G+d.C)*n, 3), dtype=complex)
    g = d.G-1
    b[g*n:(g+1)*n, 0] = -d.sa[g]*phi[g]
    wave = np.exp(-1j*omega*x/d.u)
    for h in range(d.G):
        rate = d.nsf[h]*phi[h]*wave
        for g in range(d.G):
            b[g*n:(g+1)*n, 1] += d.chi_p[g]*(1-d.beta[:, h].sum())*rate
        for f in range(d.C):
            b[(d.G+f)*n:(d.G+f+1)*n, 1] += d.beta[f, h]*rate
    b[:n, 2] = 1.0
    return b


def modes(G):
    every = 0 if G == 1 else (1.0, 1.0)
    return [noise_sim.absorption_mode('absorption', groups=G-1),
            noise_sim.fission_mode('fission', noise_sim.advected(), groups=every),
            noise_sim.source_mode('source')]


# ------------------------------------------------------------------- the kernel

def test_kernel_equals_a_dense_solve_by_every_route(slab):
    """Births from the prompt spectrum with 1 - beta of the fissioning group,
    delayed births through the precursors with exp(-(lambda + i omega) t)."""
    G, omega = slab['data'].G, np.array([0.3, 4.0, 150.0])
    want = np.array([rows(slab)@np.linalg.solve(dense(slab, w), forcing(slab, w))[:G*36]
                     for w in omega])
    for got in (noise_sim.kernel(slab['system'], modes(G), detectors(G), omega),
                noise_field.kernel(slab['system'], modes(G), detectors(G), omega),
                noise_field.kernel(slab['system'], modes(G), detectors(G), omega,
                                   method='forward')):
        assert got['K'].shape == (3, 3, 3)
        for m in range(3):
            assert ds.relative_difference(got['K'][:, :, m], want[:, :, m]) < 30*RTOL


def test_kernel_approaches_the_exact_wave_response_at_first_order(slab):
    """Against the matrix exponential of the differential equations: the
    error of the upwind mesh halves with the cell width."""
    d, faces, omega = slab['data'], slab['faces'], 2.0
    G, N = d.G, 2*d.G+d.C
    B = np.zeros((N, N))
    for h in range(G):
        for g in range(G):
            B[G+g, h] = -d.chi_p[g]*(1-d.beta[:, h].sum())*d.nsf[h]
        B[2*G:, h] = d.beta[:, h]*d.nsf[h]/d.u
    error = []
    for n in (400, 800):
        mesh = slab_1d(LENGTH, n)
        exact = ds.forced_averages(d, B, slab['start'], omega, omega/d.u, LENGTH,
                                   mesh.cell_widths, LOOP, BACK, faces)[:G]
        system = noise_sim.flowing_system(mesh, d.medium(), d.precursors(), LOOP, BACK,
                                          verified_band_rad_s=(0.1, 1e3), left=faces[0],
                                          right=faces[1])
        got = noise_sim.mode_responses(system, modes(G)[1:2], omega)['delta_phi'][0]
        error.append(ds.relative_difference(got, exact))
        ref = flowing.propagating_reference_cell_averages(
            d.medium(), d.precursors(), mesh, omega, LOOP, BACK,
            dict(nu_sigma_f=d.nsf.copy()), k=omega/d.u, left=faces[0], right=faces[1])
        assert ds.relative_difference(np.atleast_2d(ref['phi']), exact) < 1e-7
    assert max(error) < 1e-3
    if faces[0] == 'reflecting':    # at zero-flux faces an opposite second-order part mixes in
        assert 1.8 < error[0]/error[1] < 2.2


def test_the_helper_refuses_a_slab_too_long_for_one_exponential():
    """Its steady state is the reference of this module: at 150 cm roundoff has
    grown to 1e-4 of the state, and a medium that is not critical has none."""
    with pytest.raises(ValueError, match='face conditions'):
        ds.steady_start(ds.critical(ds.two_groups(), 150.0, LOOP, BACK, bracket=(0.4, 1.3)), 150.0, LOOP, BACK)
    with pytest.raises(ValueError, match='not critical'):
        ds.steady_start(ds.two_groups(), LENGTH, LOOP, BACK)


def test_importance_is_the_transposed_solve(slab):
    """y = A^-T r, not A^-H r; the two differ by far more than the
    tolerance."""
    G = slab['data'].G
    dets = detectors(G)[::2]
    got = noise_field.importance(slab['system'], dets, 1.3)
    r = np.zeros((2, dense(slab, 1.3).shape[0]))
    r[:, :G*36] = rows(slab)[::2]
    want = np.linalg.solve(dense(slab, 1.3).T, r.T).T
    assert ds.relative_difference(got['importance'], want) < 10*RTOL
    assert ds.relative_difference(want.conj(), want) > 0.05
    assert ds.relative_difference(got['y0'], r[:, :G*36]@slab['phi'].ravel()) < 10*RTOL


def test_element_kernel_of_a_void_fluctuation(slab):
    """Void in one cell lowers absorption, fission, and scattering there."""
    d, phi, n, w = slab['data'], slab['phi'], 36, 0.9
    A, r = dense(slab, w), rows(slab)
    unit = np.zeros((A.shape[0], n), dtype=complex)
    change = np.zeros((A.shape[0], d.G), dtype=complex)    # -(dA) per unit flux, one cell
    for h in range(d.G):
        change[h, h] += d.sa[h]
        for g in range(d.G):
            change[g, h] -= d.chi_p[g]*(1-d.beta[:, h].sum())*d.nsf[h]
            if g != h:
                change[h, h] += d.scatter[g, h]
                change[g, h] -= d.scatter[g, h]
        change[d.G:d.G+d.C, h] = -d.beta[:, h]*d.nsf[h]
    for j in range(n):
        for c in range(d.G+d.C):
            unit[c*n+j, j] = change[c]@phi[:, j]
    want = r@np.linalg.solve(A, unit)[:d.G*n]
    got = noise_field.element_kernel(slab['system'], detectors(d.G),
                                     noise_field.void_terms(slab['system']), w)
    assert ds.relative_difference(got, want) < 30*RTOL


def test_face_current_reads_the_outward_leakage():
    data = ds.critical(ds.two_groups(), LENGTH, LOOP, BACK, FACES[1], (0.4, 1.3))
    mesh = graded_mesh(LENGTH, 30)
    system = noise_sim.flowing_system(mesh, data.medium(), data.precursors(), LOOP, BACK,
                                      verified_band_rad_s=(0.1, 1e3), left='zero_flux',
                                      right='zero_flux')
    det = noise_field.FaceCurrent('leak', 'right', groups=(0.2, 1.0),
                                  electronics=dict(gain=2.0, time_constant_s=0.1, delay_s=0.05))
    w = 5.0
    A = ds.fv_matrix(data, mesh.cell_widths, w, LOOP, BACK, FACES[1])
    b = np.zeros(A.shape[0])
    b[:30] = 1.0
    x = np.linalg.solve(A, b)
    h = mesh.cell_widths[-1]
    leak = 0.2*2*data.D[0]*x[29]/h+1.0*2*data.D[1]*x[59]/h
    want = 2.0*np.exp(-1j*w*0.05)/(1+1j*w*0.1)*leak
    for method in ('adjoint', 'forward'):
        got = noise_field.kernel(system, [noise_sim.source_mode('source')], [det], [w],
                                 method=method)['K'][0, 0, 0]
        assert abs(got-want) < 1e-10*abs(want)


# -------------------------------------------------------- the speed perturbation

def test_speed_change_forces_the_precursors_with_minus_the_gradient(slab):
    """b_C = -du dC0/dx. The gradient comes from the exact solution, and the
    finite-volume steady state gives the derivative of the matrix."""
    d, mesh = slab['data'], slab['mesh']
    A0 = ds.ode_matrix(d, 0.0)
    start = slab['start']
    edges = np.array([ds.expm(A0*x)@start for x in np.arange(37)*LENGTH/36]).real
    slope = np.diff(edges[:, 2*d.G:], axis=0).T/mesh.cell_widths
    b_n, b_C = perturbations.velocity_forcing(slab['phi'], slab['C'], np.ones(36), 0.7,
                                              d.precursors(), d.u, d.nsf)
    assert not np.any(b_n)
    assert ds.relative_difference(b_C, -0.7*slope) < 1e-8
    assert np.ptp(slope) > 0.5*np.max(np.abs(slope))


@pytest.mark.parametrize('form, loop', [('conservative', 'unmodulated'), ('advective', 'modulated'),
                                        ('conservative', 'modulated')])
def test_uniform_speed_change_is_the_derivative_of_the_equations(slab, form, loop):
    """A steady change of the speed in the whole slab: the forcing is minus the
    derivative of the finite-volume matrix by the speed, taken with a complex
    step. With a modulated loop the salt in it speeds up as well."""
    d, mesh, n, tl, du = slab['data'], slab['mesh'], 36, 5.0, 0.7
    state = np.concatenate([slab['phi'], slab['C']]).ravel()

    def matrix(u):
        return ds.fv_matrix(ds.replace(d, u=u), mesh.cell_widths, 0.0, tl*(d.u/u if loop == 'modulated' else 1), 0.8,
                            slab['faces'])
    want = -du*np.imag(matrix(d.u+1e-20j)@state).reshape(-1, n)[d.G:]/1e-20
    _, b_C, q_in = perturbations.velocity_forcing_fv(
        mesh, slab['phi'], slab['C'], du, d.precursors(), d.u, d.nsf, k=0.0, omega=0.0, loop_time_s=tl,
        return_fraction=0.8, velocity_form=form, loop_transit=loop)
    got = b_C.copy()
    got[:, 0] += d.u/mesh.cell_widths[0]*q_in
    if form == 'advective':
        # this form takes the gradient from the balance of the exact solution, so the change of the
        # loop is compared alone: derivative of the return with the transit time
        back = 0.8*np.exp(-d.lam*tl)
        assert q_in == pytest.approx(du/d.u*d.lam*tl*back*slab['C'][:, -1], rel=1e-12)
    else:
        assert ds.relative_difference(got, want) < 1e-11


# -------------------------------------------------------------- fluctuating fields

def absorber_elements(slab, omega):
    """Readings per relative change of the absorption of the last group in one
    cell, [detector, cell]."""
    d, n = slab['data'], 36
    b = np.zeros(((d.G+d.C)*n, n), dtype=complex)
    b[(d.G-1)*n:d.G*n] = np.diag(-d.sa[d.G-1]*slab['phi'][d.G-1])
    return rows(slab)@np.linalg.solve(dense(slab, omega), b)[:d.G*n]


def test_field_spectra_of_three_covariances(slab):
    G, w, n = slab['data'].G, np.array([0.7, 3.0]), 36
    system, dets = slab['system'], detectors(G)
    term = [noise_sim.Term('absorption', groups=G-1)]
    x, h, u = slab['mesh'].cell_centers, slab['mesh'].cell_widths, slab['data'].u
    K = [absorber_elements(slab, v) for v in w]
    # uncorrelated in space: strength per cell width; two-sided per rad/s input
    level = np.linspace(1.0, 2.0, n)
    got = noise_field.field_csd(system, dets, term, noise_field.local_white(
        system, level, per='rad/s', sides='two'), w)['S_y']
    want = np.array([k@np.diag(4*np.pi*level/h)@k.conj().T for k in K])
    assert ds.relative_difference(got, want) < 60*RTOL
    # carried without loss of coherence: one factor, and the phase of a delay
    res = noise_field.field_csd(system, dets, term, noise_field.propagating(system, 0.3), w)
    m = np.array([k@(np.exp(-1j*v*x/u)*np.sinc(v*h/u/2/np.pi)) for k, v in zip(K, w)])
    assert ds.relative_difference(res['rank1_factor'], m) < 60*RTOL
    assert ds.relative_difference(res['S_y'], 0.3*m[:, :, None]*m[:, None, :].conj()) < 60*RTOL
    assert np.allclose(res['coherence'], 1.0, atol=1e-12)
    # carried, with a correlation length: the double integral over each pair of
    # cells by Gauss points, the diagonal cells split at the kink
    ell = 15.0
    z, q = np.polynomial.legendre.leggauss(12)
    z, q = (z+1)/2, q/2
    cov = np.empty((n, n), dtype=complex)
    k = w[1]/u
    for i in range(n):
        for j in range(n):
            if i == j:      # both triangles; r = h t is the distance
                dist = h[0]*z
                cov[i, i] = np.sum(q*2*(1-z)*np.exp(-dist/ell)*np.cos(k*dist))
            else:
                r = (x[i]-x[j])+h[0]*(z[:, None]-z[None, :])
                cov[i, j] = np.sum(q[:, None]*q*np.exp(-1j*k*r-abs(r)/ell))
    got = noise_field.field_csd(system, dets, term, noise_field.propagating(system, 0.3, ell=ell),
                                w[1:])['S_y'][0]
    assert ds.relative_difference(got, 0.3*K[1]@cov@K[1].conj().T) < 60*RTOL


def test_field_spectra_of_a_given_covariance(slab):
    """A Hermitian covariance between the cells, complex and of low rank: S_y =
    K S K^H, one matrix for every frequency, one for each, or a function."""
    G, w, n = slab['data'].G, np.array([0.7, 3.0]), 36
    dets, term = detectors(G), [noise_sim.Term('absorption', groups=G-1)]
    x = slab['mesh'].cell_centers

    def between(omega):
        a = np.stack([np.exp(-1j*omega*x/7.0), (1+0.2j*omega)*np.cos(x/9.0), np.where(x < 20, 1j, 2.0)])
        return a.T@a.conj()
    K = [absorber_elements(slab, v) for v in w]
    each = np.array([between(v) for v in w])
    assert np.max(np.abs(each.imag)) > 0.5
    for given, there in (((each[0],), each[[0, 0]]), ((each, w), each), ((between,), each)):
        for per, sides, factor in (('Hz', 'one', 1.0), ('rad/s', 'two', 4*np.pi)):
            cov = noise_field.explicit_covariance(*given, per=per, sides=sides)
            got = noise_field.field_csd(slab['system'], dets, term, cov, w)['S_y']
            want = np.array([factor*k@s@k.conj().T for k, s in zip(K, there)])
            assert ds.relative_difference(got, want) < 60*RTOL
            assert ds.relative_difference(cov.matrix(w[1]), factor*there[1]) < 1e-14
    # the transposed covariance is another field
    assert ds.relative_difference(K[1]@each[1].T@K[1].conj().T, K[1]@each[1]@K[1].conj().T) > 1e-3


def test_covariances_that_are_refused(slab):
    n, w, white = 36, np.array([0.7, 3.0]), noise_field.explicit_covariance(np.eye(36))
    skew, negative = np.eye(n), np.diag(np.where(np.arange(n) == 5, -1e-6, 1.0))
    skew[0, 1] = 0.1
    for given, words in (((skew,), 'Hermitian'), ((negative,), 'eigenvalue'), ((np.ones(n),), 'explicit covariance'),
                         ((np.eye(n), w), 'takes no omega grid'), ((np.array([np.eye(n)]*2),), 'needs its omega grid'),
                         ((np.array([np.eye(n)]*2), w[:1]), '2 matrices for'),
                         ((lambda v: negative, w), 'takes no omega')):
        with pytest.raises(ValueError, match=words):
            noise_field.explicit_covariance(*given)
    with pytest.raises(ValueError, match='eigenvalue'):
        noise_field.explicit_covariance(lambda v: negative).matrix(1.0)
    with pytest.raises(ValueError, match='not on the explicit covariance grid'):
        noise_field.explicit_covariance(np.array([np.eye(n)]*2), w).matrix(1.0)
    dets, term = detectors(slab['data'].G), [noise_sim.Term('absorption', groups=slab['data'].G-1)]
    with pytest.raises(ValueError, match='35 cells'):
        noise_field.field_csd(slab['system'], dets, term, noise_field.explicit_covariance(np.eye(35)), w)
    assert noise_field.field_csd(slab['system'], dets, term, white, w)['S_y'].shape == (2, 3, 3)


def test_exact_routes_of_the_field_spectra():
    """The mesh-free route of a carried field equals the matrix exponential of
    the helper. The mesh spectra of the other two fields approach the package's
    own mesh-free routes: a constant error of either route would stop the
    difference from halving with the cell width."""
    groups = 2
    data = ds.critical(ds.two_groups(), LENGTH, LOOP, BACK)
    mesh, fine = slab_1d(LENGTH, 60), slab_1d(LENGTH, 120)
    # the routes without a mesh take only the windows and the state from their system: ten cells do
    system, finer, short = (noise_sim.flowing_system(m, data.medium(), data.precursors(), LOOP, BACK,
                                                     verified_band_rad_s=(0.1, 1e3))
                            for m in (mesh, fine, slab_1d(LENGTH, 10)))
    g = groups-1
    det = [noise_sim.Detector('left', 'window', x_lo_cm=0.0, x_hi_cm=20.0, groups=g),
           noise_sim.Detector('right', 'window', x_lo_cm=30.0, x_hi_cm=50.0, groups=g)]
    term, w = [noise_sim.Term('absorption', groups=g, unit='1/cm')], 2.0
    N = 2*groups+2
    B = np.zeros((N, N))
    B[groups+g, g] = 1.0
    start = ds.steady_start(data, LENGTH, LOOP, BACK)
    phi = ds.forced_averages(data, B, start, w, w/data.u, LENGTH, mesh.cell_widths, LOOP, BACK)[g]
    m = np.array([phi[:24].mean(), phi[36:].mean()])
    exact = noise_field.exact_propagating_csd(short, det, term, [w], S_in=2.0)['S_y'][0]
    assert ds.relative_difference(exact, 2.0*np.outer(m, m.conj())) < 1e-7
    for field, route, kw in (
            (lambda s: noise_field.propagating(s, 2.0, ell=20.0), noise_field.exact_propagating_csd,
             dict(S_in=2.0, ell=20.0)),
            (lambda s: noise_field.local_white(s, 1.0), noise_field.exact_local_white_csd,
             dict(piece_cm=10.0))):
        args = () if 'S_in' in kw else (field(short),)
        exact = route(short, det, term, *args, [w], **kw)['S_y'][0]
        coarse, half = (noise_field.field_csd(s, det, term, field(s), [w])['S_y'][0]
                        for s in (system, finer))
        error = [ds.relative_difference(s, exact) for s in (coarse, half)]
        assert error[1] < 5e-3 and 1.8 < error[0]/error[1] < 2.2
        # without the part linear in the cell width a tenth of that error is left (4e-4): an error of 1e-3 of
        # either route would show
        assert ds.relative_difference(2*half-coarse, exact) < 0.15*error[1]


# --------------------------------------------------------------------- fuel at rest

def test_stagnant_slab_against_its_closed_form():
    """delta phi/delta Sigma_a = -phi0/[s (1/v + nuSf sum beta/(lambda + s))]
    with phi0 = 1/(nuSf L); graded mesh, so an unweighted mean would show."""
    data = ds.one_group(u=0.0)
    med = dict(data.medium(), sigma_a=float(data.nsf[0]))
    mesh = graded_mesh(LENGTH, 14)
    phi0 = reference.static_flux(mesh, med)
    assert np.allclose(phi0, 1/(data.nsf[0]*LENGTH), rtol=1e-14)
    assert reference.static_flux(mesh, med, power=3.0)[0] == pytest.approx(3*phi0[0], rel=1e-15)
    case = dict(frequency=dict(min=1e-3, max=1e4, n_points=15, spacing='log', unit='rad/s'),
                perturbation=dict(type='sigma_a_modulation', delta_sigma_a=-2e-5))
    out = noise.solve_noise_sweep(mesh, med, data.precursors(), case, phi0)
    s = 1j*np.geomspace(1e-3, 1e4, 15)
    exact = -phi0[0]/(s*(1/data.v[0]+data.nsf[0]*sum(
        b/(lam+s) for b, lam in zip(data.beta[:, 0], data.lam))))
    assert np.max(np.abs(out['transfer_phi']/exact[:, None]-1)) < 1e-9
    assert np.max(np.abs(out['delta_phi']/exact[:, None]/-2e-5-1)) < 1e-9
    assert np.max(out['backward_error']) < 1e-13
    assert out['max_relative_flux_amplitude'] == pytest.approx(2e-5*abs(exact[0])/phi0[0], rel=1e-9)
    assert np.allclose(analytical.g_uniform_1g(s.imag, phi0[0], data.v[0], data.nsf[0],
                                               data.precursors()), exact, rtol=1e-13)
    # the detector of these cases: a volume average with first-order electronics
    ramp = np.arange(14.0)
    average = np.sum(ramp*mesh.cell_widths)/LENGTH
    det = {'type': 'uniform'}
    assert detector.project_static(det, ramp, mesh) == pytest.approx(average, rel=1e-14)
    assert detector.project(det, np.vstack([ramp, 1j*ramp]), mesh)[1] == pytest.approx(1j*average)
    assert abs(average-ramp.mean()) > 0.01
    got = detector.electronics_response(np.array([0.0, 8.0]), 2.5, 0.25, 0.1)
    assert np.allclose(got, [2.5, 2.5*np.exp(-0.8j)/(1+2j)], rtol=1e-14)
    # the same system through the common kernel
    system = noise_sim.stagnant_system(mesh, med, data.precursors(), verified_band_rad_s=(1e-3, 1e4))
    for route in (noise_sim.kernel, noise_field.kernel):
        K = route(system, [noise_sim.absorption_mode('a', unit='1/cm')],
                  [noise_sim.Detector('d')], s.imag[5:])['K'][:, 0, 0]
        assert np.max(np.abs(K/exact[5:]-1)) < 1e-9
    got = noise_sim.mode_responses(system, [noise_sim.absorption_mode('a', unit='1/cm')], s.imag[7])['delta_c'][0]
    want = data.beta[:, 0]*data.nsf[0]*exact[7]/(data.lam+s[7])
    assert np.max(np.abs(got/want[:, None]-1)) < 1e-9


def test_linear_frequency_grid_and_refusals():
    grid = noise.frequency_grid(dict(min=1.0, max=3.0, n_points=5, spacing='linear'))
    assert np.array_equal(grid, [1.0, 1.5, 2.0, 2.5, 3.0])
    for bad in (dict(min=0.0, max=1.0, n_points=3, spacing='log'),
                dict(min=1.0, max=2.0, n_points=1, spacing='log'),
                dict(min=1.0, max=2.0, n_points=3, spacing='cubic'),
                dict(min=1.0, max=2.0, n_points=3, spacing='log', unit='Hz')):
        with pytest.raises(ValueError):
            noise.frequency_grid(bad)
    mesh = slab_1d(10.0, 4)
    med = dict(ds.one_group(0.0).medium())
    with pytest.raises(ValueError, match='not critical'):
        reference.static_flux(mesh, med)
    with pytest.raises(ValueError, match='unknown detector'):
        detector.project({'type': 'ring'}, np.ones(4), mesh)


@pytest.mark.parametrize('faces', ['reflecting', 'zero_flux'])
def test_green_functions_at_rest_in_both_normalizations(faces):
    """With delayed births chi_i beta_i lambda_i/(lambda_i + i omega). The
    form 'D' is minus the response; 'grad2' has the factor D of the source
    group, 1.4 and 0.6 here."""
    data, L, x0, w = ds.two_groups(u=0.0), 40.0, 13.0, 0.8
    x = np.array([5.0, 13.0, 31.0])
    want = np.array([ds.green_at_rest(data, L, v, x0, w, faces) for v in x])    # [x, g, source]
    kw = dict(left=faces, right=faces)
    for j in range(2):
        args = (data.medium(), data.precursors(), L, x, x0, w)
        got = uzero.point_source_response(*args, group=j, strength=1.0, **kw)
        assert ds.relative_difference(got['phi'].T, want[:, :, j]) < 1e-9
        s = 1j*w
        C = (want[:, :, j]*data.nsf)@data.beta.T/(data.lam+s)
        assert ds.relative_difference(got['C'].T, C) < 1e-9
        G = {f: uzero.green_function(*args, form=f, group=j, **kw)['phi'].T
             for f in ('D', 'grad2')}
        assert ds.relative_difference(G['D'], -want[:, :, j]) < 1e-9
        assert ds.relative_difference(G['grad2'], -data.D[j]*want[:, :, j]) < 1e-9
        with pytest.raises(TypeError):
            uzero.green_function(*args, group=j, **kw)
    # the finite-volume form of the same slab, a uniform source in one cell
    mesh = slab_1d(L, 1000)
    b = np.zeros((2, 1000))
    cell = 325
    b[1, cell] = 1/mesh.cell_widths[0]
    phi, _ = uzero.solve_coupled(mesh, data.medium(), data.precursors(), w, source_n=b, **kw)
    xc = mesh.cell_centers
    want = ds.green_at_rest(data, L, xc[800], xc[cell], w, faces)[:, 1]
    assert ds.relative_difference(np.array(phi)[:, 800], want) < 1e-5


def test_published_two_group_green_matrix_has_the_factor_D():
    """The bare slab [-a, a] of the literature module, in both forms, against
    the same closed form; one delayed family."""
    a, w = 25.0, 3.0
    data = ds.Data(D=np.array([1.4, 0.6]), v=np.array([1.2e7, 4e5]), sa=np.array([0.005, 0.03]),
                   nsf=np.array([0.004, 0.035]), scatter=np.array([[0, 0], [0.012, 0]]),
                   chi_p=np.array([0.9, 0.1]), beta=np.full((1, 2), 0.0065), lam=np.array([0.08]),
                   chi_d=np.array([[0.7, 0.3]]), u=0.0)
    xs = dict(D1=1.4, D2=0.6, nu_sigma_f1=0.004, nu_sigma_f2=0.035, sigma_a1=0.005, sigma_a2=0.03,
              sigma_r=0.012, beta=0.0065, lam=0.08, v1=1.2e7, v2=4e5, chi_d1=0.7, chi_d2=0.3,
              **{f'chi_p{g+1}': data.chi_p[g] for g in range(2)})
    for x, x0 in ((-7.0, 11.0), (15.0, -3.0)):
        want = -ds.green_at_rest(data, 2*a, x+a, x0+a, w, 'zero_flux')
        G = {f: np.asarray(literature.iet_green_matrix(x, x0, w, a=a, form=f, **xs)).reshape(2, 2)
             for f in ('D', 'grad2')}
        assert ds.relative_difference(G['D'], want) < 1e-9
        assert ds.relative_difference(G['grad2'], want*data.D[None, :]) < 1e-9


def test_slab_with_fuel_of_infinite_speed():
    """Precursors spread evenly over slab and loop: the delayed births are
    K times the integral of the thermal flux, K = beta nuSf/T lam/(lam + i
    omega), T the length of the circuit. This adds one product of two
    functions to the Green's matrix of the slab with prompt births alone, and
    the steady state is the response to an even source of fast neutrons."""
    H, a, circuit, beta, lam = 100.0, 50.0, 180.0, 0.0065, 0.08
    base = ds.Data(D=np.array([1.4, 0.6]), v=np.array([1.2e7, 4e5]), sa=np.array([0.004, 0.02]),
                   nsf=np.array([0.0, 0.03]), scatter=np.array([[0, 0], [0.012, 0]]), chi_p=np.array([1.0, 0.0]),
                   beta=np.full((1, 2), beta), lam=np.array([lam]), chi_d=np.zeros((1, 2)), u=0.0)
    z, q = np.polynomial.legendre.leggauss(20)

    def prompt(d, x, x0, w):
        return ds.green_at_rest(d, H, x+a, x0+a, w, 'zero_flux')

    def over(f, *cuts):
        """The integral over the slab, piece by piece between the cuts."""
        ends = np.unique([-a, *cuts, a])
        return sum((hi-lo)/2*sum(k*f((lo+hi)/2+(hi-lo)/2*t) for t, k in zip(z, q))
                   for lo, hi in zip(ends[:-1], ends[1:]))

    def even(d, x, w):
        return over(lambda y: prompt(d, x, y, w)[:, 0], x)

    def balance(nsf):
        d = ds.replace(base, nsf=np.array([0.0, nsf]))
        return beta*nsf/circuit*over(lambda x: even(d, x, 0.0)[1]).real-1
    # without leakage, and in this slab, critical by prompt births alone: the steady state lies between
    flat, bare = (np.prod([D*(b*np.pi/H)**2+s for D, s in ((1.4, 0.016), (0.6, 0.02))])/0.012/(1-beta) for b in (0, 1))
    nsf = ds.brentq(balance, flat, (1-1e-6)*bare, xtol=1e-15, rtol=1e-13)
    d = ds.replace(base, nsf=np.array([0.0, nsf]))
    xs = dict(H=H, L=circuit-H, D1=1.4, D2=0.6, sigma_1=0.016, sigma_2=0.02, sigma_r=0.012, beta=beta)
    assert literature.s021_critical_nu_sigma_f(**xs) == pytest.approx(nsf, rel=1e-9)
    left, there, right = (literature.s021_criticality_residual(c*nsf, **xs) for c in (0.99, 1.0, 1.01))
    assert abs(there) < 1e-7*min(abs(left), abs(right)) and left*right < 0
    # the squares of the wave numbers are those of the matrix of the equations
    w = 3.0
    s = np.array([0.016, 0.02])+1j*w/d.v
    square = np.linalg.eigvals(np.array([[s[0], -(1-beta)*nsf], [-0.012, s[1]]])/d.D[:, None])
    mu2, nu2, *_ = literature.s021_roots(w, sigma_1=0.016, sigma_2=0.02, sigma_r=0.012, nu_sigma_f=nsf, beta=beta,
                                         D1=1.4, D2=0.6, v1=1.2e7, v2=4e5)
    square = square[np.argsort(square.real)]
    assert -mu2 == pytest.approx(square[0], rel=1e-10) and nu2 == pytest.approx(square[1], rel=1e-10)
    # steady state
    x = np.array([-31.0, 4.0, 45.0])
    phi1, phi2, C = literature.s021_static_state(x, nu_sigma_f=nsf, lam=lam, **xs)
    want = np.array([even(d, v, 0.0) for v in x]).real.T
    scale = phi1[1]/want[0, 1]
    assert ds.relative_difference(np.array([phi1, phi2]), scale*want) < 1e-8
    assert C == pytest.approx(scale*beta*nsf/lam/circuit*over(lambda v: even(d, v, 0.0)[1]).real, rel=1e-8)
    # response at a frequency
    K = beta*nsf/circuit*lam/(lam+1j*w)
    loop = 1-K*over(lambda v: even(d, v, w)[1])
    for at, x0 in ((-31.0, 12.0), (45.0, 12.0)):
        thermal = over(lambda v: prompt(d, v, x0, w)[1], x0)
        first = prompt(d, at, x0, w)
        want = -(first+np.outer(even(d, at, w), K*thermal/loop))
        G = {f: literature.s021_green_matrix(at, x0, w, nu_sigma_f=nsf, lam=lam, v1=1.2e7, v2=4e5, form=f, **xs)
             for f in ('D', 'grad2')}
        assert ds.relative_difference(G['D'], want) < 1e-8
        assert ds.relative_difference(G['grad2'], want*d.D) < 1e-8
        assert ds.relative_difference(-first, want) > 0.01


def test_weights_of_a_carried_perturbation():
    """The sources that a carried change of density makes in the two groups:
    its loss and birth terms on the static flux (1, c), with the leakage left
    out. In a critical slab the full set is therefore minus the leakage."""
    D, sa, nsf = np.array([1.4, 0.6]), np.array([0.005, 0.03]), np.array([0.004, 0.035])
    sr, chi_p, chi_d, beta = 0.012, [0.9, 0.1], [0.7, 0.3], 0.0065
    chi = (1-beta)*np.array(chi_p)+beta*np.array(chi_d)
    loss, births = np.array([[sa[0]+sr, 0], [-sr, sa[1]]]), np.outer(chi, nsf)
    square, shapes = np.linalg.eig((loss-births)/D[:, None])
    k = np.argmin(square)
    static = shapes[:, k]/shapes[0, k]
    assert square[k] < 0 < static[1]                        # a cosine, both groups positive
    xs = dict(D1=D[0], D2=D[1], nu_sigma_f1=nsf[0], nu_sigma_f2=nsf[1], sigma_a1=sa[0], sigma_a2=sa[1], sigma_r=sr,
              beta=beta, chi_d1=chi_d[0], chi_d2=chi_d[1], **{f'chi_p{g+1}': chi_p[g] for g in range(2)})
    rate, absorbed = np.dot(nsf, static), sa*static
    want = {'eq4.2': square[k]*D*static/(sum(sa)+sum(nsf)+sr),
            'eq2.159': loss@static/(sum(sa)+sr),
            'eq3.2': (absorbed-[rate, 0])/(sum(sa)+sum(nsf)),
            'eq4.8': absorbed/sum(sa), 'removal': [1.0, -1.0]}
    for rule, alpha in want.items():
        assert np.allclose(literature.iet_alpha(rule, **xs), alpha, rtol=1e-10, atol=0), rule
    with pytest.raises(ValueError, match='rule'):
        literature.iet_alpha('eq9.9', **xs)
    G = np.array([[[1.0, 2j], [3.0, 5.0]], [[0.5, 1.0], [1j, -1.0]]])
    assert np.array_equal(literature.iet_psi(G, (2.0, -1.0)), np.einsum('kij,j->ki', G, [2.0, -1.0]))
    # the equation as printed has the other element in the second line
    assert np.array_equal(literature.iet_psi(G, (2.0, -1.0), psi2_rule='eq2.163')[:, 1], 2*G[:, 1, 0]-G[:, 0, 1])
    with pytest.raises(ValueError, match='psi2_rule'):
        literature.iet_psi(G, (1.0, 1.0), psi2_rule='other')


def test_flowing_green_function_forms():
    """The exact flowing Green's function: minus the response, and the factor
    D of the source group in 'grad2'."""
    data = ds.critical(ds.two_groups(), LENGTH, LOOP, BACK)
    x0, x, w = 35.0, np.array([12.0, 42.0]), 6.0
    A = ds.ode_matrix(data, w)
    P, Q = ds.face_rows(data, w, LOOP, BACK, FACES[0])
    E = ds.expm(A*LENGTH)
    for j in range(2):
        jump = np.zeros(6)
        jump[2+j] = -1.0
        start = np.linalg.solve(P+Q@E, -Q@ds.expm(A*(LENGTH-x0))@jump)
        y = np.array([ds.expm(A*x[0])@start,
                      ds.expm(A*x[1])@start+ds.expm(A*(x[1]-x0))@jump])
        for form, factor in (('D', -1.0), ('grad2', -data.D[j])):
            got = flowing.green_function(data.medium(), data.precursors(), LENGTH, LOOP, BACK, x,
                                         x0, w, form=form, group=j)
            assert ds.relative_difference(got['phi'].T, factor*y[:, :2]) < 1e-9
            assert ds.relative_difference(got['C'].T, factor*y[:, 4:]) < 1e-9


# ------------------------------------------------------------------------- spectra

def test_density_conventions_keep_the_variance():
    """A process with the correlation V exp(-a |t|) has the two-sided density
    V a/(pi (a^2 + omega^2)) per rad/s; one-sided per Hz it integrates to V
    over positive frequencies."""
    V, a = 2.3, 0.7
    f = np.concatenate([[1e-7], np.geomspace(1e-6, 1e6, 40001)])
    w = 2*np.pi*f
    S = spectra.to_one_sided_per_hz(V*a/(np.pi*(a*a+w*w)), per='rad/s', sides='two')
    assert np.allclose(S, 4*V*a/(a*a+w*w), rtol=1e-14)
    assert spectra.band_variance(f, S)['variance'] == pytest.approx(V, rel=1e-5)
    for per, sides, factor in (('Hz', 'one', 1), ('Hz', 'two', 2), ('rad/s', 'one', 2*np.pi)):
        assert spectra.to_one_sided_per_hz(np.array([3.0]), per, sides)[0] == pytest.approx(
            3*factor, rel=1e-15)
        assert spectra.white_csd([1.0], 3.0, per, sides)[0, 0, 0].real == pytest.approx(3*factor)


def test_later_channel_has_a_positive_phase():
    """S_ij = E[Y_i conj(Y_j)]: a second detector that sees the signal later
    by t has arg S_12 = + omega t. The source noise is complex correlated, so
    that a transposed product shows as well."""
    w, t = np.array([0.5, 2.0]), 0.4
    K = np.ones((2, 2, 1), dtype=complex)
    K[:, 1, 0] = 0.5*np.exp(-1j*w*t)
    S = spectra.detector_spectra(K, w, np.full((2, 1, 1), 3.0))
    assert np.allclose(S['S_y'][:, 0, 1], 1.5*np.exp(1j*w*t), rtol=1e-14)
    assert np.allclose(S['phase'][:, 0, 1], w*t, rtol=1e-13)
    assert np.allclose(S['apsd'], [[3.0, 0.75]]*2, rtol=1e-14)
    rng = np.random.default_rng(3)
    K = rng.normal(size=(2, 2, 3))+1j*rng.normal(size=(2, 2, 3))
    F = rng.normal(size=(2, 3, 3))+1j*rng.normal(size=(2, 3, 3))
    Sq = np.array([f@f.conj().T for f in F])
    noise_level = np.array([np.diag([0.1, 0.2])]*2, dtype=complex)
    want = np.zeros((2, 2, 2), dtype=complex)
    for k in range(2):
        for i in range(2):
            for j in range(2):
                for p in range(3):
                    for q in range(3):
                        want[k, i, j] += K[k, i, p]*Sq[k, p, q]*np.conj(K[k, j, q])
    got = spectra.propagate_csd(K, Sq, noise_level)
    assert ds.relative_difference(got, want+noise_level) < 1e-13
    coh = np.abs(got[:, 0, 1])**2/(got[:, 0, 0]*got[:, 1, 1]).real
    assert np.allclose(spectra.coherence(got)[:, 0, 1], coh, rtol=1e-12)
    # the same through a kernel result
    system = noise_sim.stagnant_system(slab_1d(20.0, 4), dict(ds.one_group(0.0).medium(),
                                       sigma_a=0.0115), [], verified_band_rad_s=(1.0, 10.0))
    res = noise_sim.kernel(system, [noise_sim.absorption_mode('a')], [noise_sim.Detector('d')],
                           [0.5, 2.0])
    out = noise_sim.spectra_from_kernel(res, np.full((2, 1, 1), 2.0))
    assert np.allclose(out['apsd'][:, 0], 2*np.abs(res['K'][:, 0, 0])**2, rtol=1e-13)
    assert list(out['below_verified_band']) == [True, False]
