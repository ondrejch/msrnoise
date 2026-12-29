"""Noise kernels on a rectangle and on a cylinder by transverse modes.

The expected values are built here from the definitions in chapter 4.7 of the
manual: one dense axial problem per mode (``dense_slab``), with the absorption
raised by D B^2, times transverse factors from numerical integrals of the
sine and Bessel modes, and the tail of the sum from the Green's function of the
transverse Laplacian. The tolerance is 1e-8 of the largest reference value,
the accuracy of the critical factor and of the quadratures, unless a test
compares a truncated sum with its limit.
"""
from dataclasses import replace

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jn_zeros, jv

import dense_slab as ds
from msrnoise import modal, noise_field, noise_sim
from msrnoise.mesh import slab_1d

RTOL = 1e-8
W, H, N = 60.0, 50.0, 16                  # width, height, axial cells
R = 40.0
LOOP, BACK = 5.0, 0.7
AXIAL = ('zero_flux', 'reflecting')
OMEGA = np.array([0.6, 9.0])


def psi(p, x):
    return np.sqrt(2/W)*np.sin(p*np.pi*np.asarray(x)/W)


def gauss(f, a, b, n=60):
    z, q = np.polynomial.legendre.leggauss(n)
    x = (a+b)/2+(b-a)/2*z
    return np.sum(q*f(x))*(b-a)/2


class Axial:
    """The axial problem of every mode, with dense matrices."""

    def __init__(self, B1):
        base = ds.one_group()
        first = ds.critical(replace(base, sa=base.sa+base.D*B1**2), H, LOOP, BACK, AXIAL,
                            bracket=(0.8, 2.2), change='nsf')
        self.scale = first.nsf[0]/base.nsf[0]
        self.data = replace(base, nsf=first.nsf)
        self.dz = np.full(N, H/N)
        self.phi = ds.cell_averages(ds.ode_matrix(first, 0.0), ds.steady_start(
            first, H, LOOP, BACK, AXIAL), self.dz)[0].real

    def response(self, B, omega, b):
        """Axial flux of mode B for the forcing columns b."""
        d = replace(self.data, sa=self.data.sa+self.data.D*B**2)
        return np.linalg.solve(ds.fv_matrix(d, self.dz, omega, LOOP, BACK, AXIAL), b)[:N]

    def absorption(self):
        b = np.zeros(3*N, dtype=complex)
        b[:N] = -self.data.sa[0]*self.phi
        return b

    def fission(self):
        rate, beta = self.data.nsf[0]*self.phi, self.data.beta[:, 0]
        return np.concatenate([(1-beta.sum())*rate, beta[0]*rate, beta[1]*rate])


@pytest.fixture(scope='module')
def slab():
    own = Axial(np.pi/W)
    base = ds.one_group()
    system = modal.modal_system(W, slab_1d(H, N), base.medium(), base.precursors(), LOOP, BACK,
                                verified_band_rad_s=(0.1, 1e3), left=AXIAL[0], right=AXIAL[1])
    return own, system


@pytest.fixture(scope='module')
def disk():
    own = Axial(jn_zeros(0, 1)[0]/R)
    base = ds.one_group()
    system = modal.disk_system(R, slab_1d(H, N), base.medium(), base.precursors(), LOOP, BACK,
                               verified_band_rad_s=(0.1, 1e3), left=AXIAL[0], right=AXIAL[1])
    return own, system


# ----------------------------------------------------------------------- rectangle

def overlap(lo, hi):
    """Length of [lo, hi] in each axial cell."""
    e = np.linspace(0, H, N+1)
    return np.clip(np.minimum(e[1:], hi)-np.maximum(e[:-1], lo), 0, None)


def rectangle_setup():
    """Sources and detectors, with their transverse factors and axial rows."""
    window = modal.transverse_window(12.0, 21.0)
    sources = [modal.Source('absorber', window, (noise_sim.Term('absorption'),)),
               modal.Source('fission', modal.transverse_uniform(), (noise_sim.Term('fission'),)),
               modal.external_source('neutrons', window)]
    detectors = [modal.InCoreDetector('point', modal.transverse_point(33.0), 'point', z_cm=20.0),
                 modal.InCoreDetector('window', modal.transverse_window(5.0, 15.0), 'window',
                                      z_lo_cm=10.0, z_hi_cm=27.0),
                 modal.PatchDetector('left', 'left', 5.0, 30.0),
                 modal.PatchDetector('right', 'right', 20.0, 44.0,
                                     electronics=dict(gain=3.0, delay_s=0.02))]
    shapes = [(12.0, 21.0, True), (0.0, W, True), (12.0, 21.0, False)]
    rows = np.array([(np.arange(N) == 6).astype(float), overlap(10, 27)/17,
                     1.7*overlap(5, 30), 1.7*overlap(20, 44)])
    return sources, detectors, shapes, rows


def rectangle_factors(p, shapes):
    b = p*np.pi/W
    T = np.array([psi(p, 33.0), gauss(lambda x: psi(p, x), 5, 15)/10, np.sqrt(2/W)*b,
                  np.sqrt(2/W)*b*(-1)**(p+1)])
    c = np.array([gauss(lambda x: psi(p, x)*(psi(1, x) if cross else 1), lo, hi, 200)
                  for lo, hi, cross in shapes])
    return T, c


def rectangle_tail(shapes):
    """sum_p T_p c_p/B_p^2 = the reading of the solution h of -h'' = f on the
    width with h = 0 at both ends."""
    out = []
    for lo, hi, cross in shapes:
        def f(x):
            return psi(1, x) if cross else 1.0

        def h(x):
            left = quad(lambda t: t*f(t), lo, min(max(x, lo), hi), epsabs=1e-13)[0]*(W-x)/W
            right = quad(lambda t: (W-t)*f(t), min(max(x, lo), hi), hi, epsabs=1e-13)[0]*x/W
            return left+right
        mean = sum(gauss(np.vectorize(h), a, b, 12) for a, b in ((5, 12), (12, 15)))/10
        out.append([h(33.0), mean, quad(lambda t: (W-t)*f(t), lo, hi)[0]/W,
                    quad(lambda t: t*f(t), lo, hi)[0]/W])
    return np.array(out).T


def test_rectangle_state_and_modes(slab):
    own, system = slab
    assert system.nu_scale == pytest.approx(own.scale, rel=1e-9)
    assert ds.relative_difference(system.fundamental.phi0[0], own.phi) < RTOL
    x = np.linspace(0, W, 7)
    assert np.allclose(modal.psi(3, x, W), psi(3, x), atol=1e-14)
    assert modal.buckling2(3, W) == pytest.approx((3*np.pi/W)**2, rel=1e-15)
    assert ds.relative_difference(system.static_flux(x)[0], np.outer(psi(1, x), own.phi)) < RTOL
    second = system.axial_system(2)
    assert second.group_values('sigma_a')[0] == pytest.approx(
        0.011+1.7*(2*np.pi/W)**2, rel=1e-14)
    _, detectors, shapes, rows = rectangle_setup()
    T, _ = rectangle_factors(1, shapes)
    assert np.allclose(modal.static_readings(system, detectors), T*(rows@own.phi), rtol=1e-8)


def test_rectangle_kernel_is_the_sum_of_its_modes(slab):
    """The plain sum, and the sum with the closed form of the local tail."""
    own, system = slab
    sources, detectors, shapes, rows = rectangle_setup()
    M = 50
    external = np.concatenate([np.ones(N), np.zeros(2*N)])
    b = np.array([own.absorption(), own.fission(), external]).T
    plain, local = np.zeros((2, 4, 3), dtype=complex), np.zeros((2, 4, 3), dtype=complex)
    for p in range(1, M+1):
        T, c = rectangle_factors(p, shapes)
        for i, w in enumerate(OMEGA):
            plain[i] += np.outer(T, c)*(rows@own.response(p*np.pi/W, w, b))
        local += np.outer(T, c)/(p*np.pi/W)**2*(rows@b[:N])/1.7
    limit = rectangle_tail(shapes)*(rows@b[:N])/1.7
    E = np.ones((2, 4, 1), dtype=complex)
    E[:, 3, 0] = 3*np.exp(-1j*OMEGA*0.02)
    for method in ('adjoint', 'forward'):
        got = modal.kernel(system, sources, detectors, OMEGA, n_modes=M, kummer=False,
                           method=method)
        for d in range(4):
            assert ds.relative_difference(got['K'][:, d], (E*plain)[:, d]) < RTOL
    got = modal.kernel(system, sources, detectors, OMEGA, n_modes=M, checkpoints=[25, M],
                       keep_modes=True)
    want = E*(plain-local+limit)
    for d in range(4):
        assert ds.relative_difference(got['K'][:, d], want[:, d]) < RTOL
    assert ds.relative_difference(got['K_local'], E*limit) < RTOL
    assert ds.relative_difference(modal.local_kernel(system, sources, detectors, OMEGA),
                                  E*limit) < RTOL
    # the tail makes the sum converge: half the modes give the same kernel
    assert ds.relative_difference(got['K_checkpoints'][0], want) < 1e-4


def test_rectangle_field_spectra(slab):
    """A void wave in a channel: one factor for a carried field, and the
    product with the covariance otherwise."""
    own, system = slab
    _, detectors, shapes, rows = rectangle_setup()
    detectors, rows, M, w, cell = detectors[1:3], rows[1:3], 30, 2.0, np.eye(N)
    window = modal.transverse_window(12.0, 21.0)
    fission = own.fission().reshape(3, N)
    b = np.concatenate([cell*(0.011*own.phi-fission[0]), -cell*fission[1], -cell*fission[2]])
    K = np.zeros((2, N), dtype=complex)
    for p in range(1, M+1):
        T, c = rectangle_factors(p, shapes[:1])
        K += T[1:3, None]*c[0]*(rows@own.response(p*np.pi/W, w, b))
    terms = modal.void_terms(system)
    got = modal.element_kernel(system, detectors, terms, window, w, n_modes=M, kummer=False)
    assert ds.relative_difference(got, K) < RTOL
    z = np.linspace(0, H, N+1)
    k = w/20.0
    wave = np.exp(-1j*k*(z[:-1]+z[1:])/2)*np.sinc(k*H/N/2/np.pi)
    res = modal.field_csd(system, detectors, terms, window,
                          noise_field.propagating(system.fundamental, 0.4), [w], n_modes=M,
                          kummer=False)
    m = K@wave
    assert ds.relative_difference(res['S_y'][0], 0.4*np.outer(m, m.conj())) < RTOL
    noise = np.array([np.diag([1e-6, 2e-6])], dtype=complex)
    res = modal.field_csd(system, detectors, terms, window,
                          noise_field.local_white(system.fundamental, 0.4), [w], n_modes=M,
                          kummer=False, noise_csd=noise)
    assert ds.relative_difference(res['S_y'][0], 0.4*K@K.conj().T*N/H+noise[0]) < RTOL


@pytest.mark.parametrize('groups', [1, 2])
def test_green_function_at_rest_by_both_expansions(groups):
    """Modes across the width with closed forms along the height, or the
    reverse: the same function, written here with matrix square roots."""
    d = replace(ds.one_group(0.0) if groups == 1 else ds.two_groups(0.0))
    d = replace(d, beta=d.beta[:1], lam=d.lam[:1], chi_d=np.eye(groups)[:1])
    if groups == 2:         # the model of the closed form: births in the fast group, no upscatter
        d = replace(d, chi_p=np.array([1.0, 0.0]), scatter=np.array([[0, 0], [0.012, 0]]),
                    beta=np.full((1, 2), 0.006))
    w, x0, z0, x, z = 1.5, 22.0, 13.0, np.array([31.0, 41.0]), np.array([35.0, 17.0])
    want = np.zeros((2, groups, groups), dtype=complex)
    for p in range(1, 300):
        e = replace(d, sa=d.sa+d.D*(p*np.pi/W)**2)
        for i in range(2):
            want[i] += psi(p, x[i])*psi(p, x0)*ds.green_at_rest(e, H, z[i], z0, w, 'zero_flux')
    med = dict(d.medium(), u=10.0)
    for route in ('transverse', 'axial'):
        got = modal.static_fuel_green(x, z, x0, z0, w, width_cm=W, height_cm=H, medium=med,
                                      precursors=d.precursors(), n_modes=300, route=route)
        assert ds.relative_difference(got, want) < 1e-6


def test_mesh_and_exact_routes_of_a_point_source(slab):
    own, system = slab
    source = modal.external_source('point', modal.transverse_window(12.0, 21.0), z0_cm=11.0)
    detector = modal.InCoreDetector('far', modal.transverse_point(33.0), 'window', z_lo_cm=25.0,
                                    z_hi_cm=50.0)
    row = overlap(25, 50)/25
    b = np.zeros(3*N)
    b[3] = N/H
    want = 0
    exact = 0
    centre = 3.5*H/N
    for p in range(1, 7):
        c = gauss(lambda x: psi(p, x), 12, 21, 100)*psi(p, 33.0)
        want += c*(row@own.response(p*np.pi/W, 0.6, b))
        d = replace(own.data, sa=own.data.sa+own.data.D*(p*np.pi/W)**2)
        A = ds.ode_matrix(d, 0.6)
        P, Q = ds.face_rows(d, 0.6, LOOP, BACK, AXIAL)
        jump = np.array([0, -1.0, 0, 0])
        start = np.linalg.solve(P+Q@ds.expm(A*H), -Q@ds.expm(A*(H-centre))@jump)
        at = ds.expm(A*centre)@start+jump
        exact += c*gauss(lambda z: np.array([(ds.expm(A*(v-centre))@at)[0] for v in z]),
                         25, 50, 16)/25
    got = modal.kernel(system, [source], [detector], [0.6], n_modes=6, kummer=False)
    assert abs(got['K'][0, 0, 0]-want) < RTOL*abs(want)
    got = modal.exact_kernel(system, [source], [detector], [0.6], n_modes=6)
    assert abs(got['K'][0, 0, 0]-exact) < 1e-7*abs(exact)
    # the Green's function on the mesh
    med = dict(own.data.medium())
    res = modal.fv_green(W, slab_1d(H, N), med, own.data.precursors(), 0.6, LOOP, BACK,
                         x=[33.0], z=[40.0], x0=15.0, z0=11.0, n_modes=6, left=AXIAL[0],
                         right=AXIAL[1])
    want = sum(psi(p, 33.0)*psi(p, 15.0)*own.response(p*np.pi/W, 0.6, b)[12]
               for p in range(1, 7))
    assert abs(res['response'][0, 0, 0]-want) < RTOL*abs(want)


# ------------------------------------------------------------------------ cylinder

def reading_of_a_point(d, omega, centre, strength, lo, hi):
    """The integral over [lo, hi] of the axial flux in each group that a point
    source at ``centre`` makes, from the matrix exponentials: J falls by the
    strength across the source."""
    A = ds.ode_matrix(d, omega)
    P, Q = ds.face_rows(d, omega, LOOP, BACK, AXIAL)
    jump = np.zeros(2*d.G+d.C)
    jump[d.G:2*d.G] = -np.asarray(strength)
    start = np.linalg.solve(P+Q@ds.expm(A*H), -Q@ds.expm(A*(H-centre))@jump)
    ends = [lo, centre, hi] if lo < centre < hi else [lo, hi]
    total = 0
    for a, b in zip(ends[:-1], ends[1:]):
        at = ds.expm(A*a)@start
        if a >= centre:
            at = at+ds.expm(A*(a-centre))@jump
        total = total+(b-a)*ds.cell_averages(A, at, [b-a])[:d.G, 0]
    return total


@pytest.mark.parametrize('groups', [1, 2])
def test_disk_kernel_of_a_point_without_a_mesh(groups):
    """Mode by mode the matrix exponential, with the wall patch reading D phi
    and the detector in the core the mean of its window, which holds the
    source here."""
    base = ds.one_group() if groups == 1 else ds.two_groups()
    j0 = jn_zeros(0, 1)[0]/R
    first = ds.critical(replace(base, sa=base.sa+base.D*j0**2), H, LOOP, BACK, AXIAL, bracket=(0.8, 2.2), change='nsf')
    data = replace(base, nsf=first.nsf)
    system = modal.disk_system(R, slab_1d(H, N), base.medium(), base.precursors(), LOOP, BACK,
                               verified_band_rad_s=(0.1, 1e3), left=AXIAL[0], right=AXIAL[1])
    read = [1.0] if groups == 1 else [0.3, 1.0]
    strength = [1.0] if groups == 1 else [1.0, 0.4]
    detectors = [modal.DiskPatchDetector('patch', 20.0, 30.0, 10.0, 40.0, groups=read,
                                         electronics=dict(gain=3.0, delay_s=0.02)),
                 modal.DiskInCoreDetector('core', 12.0, 160.0, 5.0, 25.0, groups=read)]
    sources = [modal.disk_external_source('point', modal.disk_point(25.0, -100.0), groups=strength, z0_cm=20.0),
               modal.disk_external_source('channel', modal.disk_channel(18.0, 30.0, 6.0), groups=strength, z0_cm=33.0,
                                          coefficient=2.5)]
    centres = [6.5*H/N, 10.5*H/N]                   # of the cells that hold the two sources
    want = np.zeros((2, 2, 2), dtype=complex)
    for m, j, norm in bessel_pairs(5):
        weight = np.zeros((2, 2))
        for trig in ((np.cos, np.sin) if m else (np.cos,)):
            T, c = disk_factors(m, j, norm, trig)
            weight += np.outer(T[:2], c[1:]*[1.0, 2.5])
        d = replace(data, sa=data.sa+data.D*(j/R)**2)
        for i, w in enumerate(OMEGA):
            for q, centre in enumerate(centres):
                want[i, 0, q] += weight[0, q]*np.dot(read*d.D, reading_of_a_point(d, w, centre, strength, 10, 40))
                want[i, 1, q] += weight[1, q]*np.dot(read, reading_of_a_point(d, w, centre, strength, 5, 25))/20
    want[:, 0] *= 3*np.exp(-1j*OMEGA*0.02)[:, None]
    got = modal.disk_exact_kernel(system, sources, detectors, OMEGA, n_modes=5)
    for k in range(2):
        assert ds.relative_difference(got['K'][:, k], want[:, k]) < 1e-7
    # the kernel on a mesh approaches it: half the cells' width, half the error or less, here with three modes
    errors = []
    for n in (80, 160):
        fine = modal.disk_system(R, slab_1d(H, n), base.medium(), base.precursors(), LOOP, BACK,
                                 verified_band_rad_s=(0.1, 1e3), left=AXIAL[0], right=AXIAL[1])
        a, b = (route(fine, sources, detectors, OMEGA[:1], n_modes=3, **kw)['K'] for route, kw in (
            (modal.disk_exact_kernel, {}), (modal.disk_kernel, dict(kummer=False))))
        errors.append(ds.relative_difference(b, a))
    assert errors[1] < 0.02 and errors[0]/errors[1] > 1.8
    for bad in (modal.disk_external_source('even', modal.disk_point(25.0)), modal.DiskSource(
            'absorber', modal.disk_point(25.0), (noise_sim.Term('absorption'),), 20.0)):
        with pytest.raises(ValueError, match='exact route'):
            modal.disk_exact_kernel(system, [bad], detectors, OMEGA, n_modes=2)
    with pytest.raises(ValueError, match='standoff'):
        modal.disk_exact_kernel(system, sources, [modal.DiskStandoffDetector('far', 70.0, 20.0, 8.0)], OMEGA, n_modes=2)


@pytest.mark.parametrize('groups', [1, 2])
def test_cylinder_at_rest_by_both_expansions(groups):
    """Bessel modes across with closed forms along the axis, or sines along it
    with Bessel functions of the radius: the same function."""
    d = ds.one_group(0.0) if groups == 1 else ds.two_groups(0.0)
    d = replace(d, beta=d.beta[:1], lam=d.lam[:1], chi_d=np.eye(groups)[:1])
    if groups == 2:         # the model of the closed form: births in the fast group, no upscatter
        d = replace(d, chi_p=np.array([1.0, 0.0]), scatter=np.array([[0, 0], [0.012, 0]]), beta=np.full((1, 2), 0.006))
    w, at = 1.5, (30.0, 40.0, 13.0)                  # the source: r, theta, z
    r, theta, z = np.array([14.0, 9.0]), np.array([25.0, -110.0]), np.array([34.0, 43.0])
    want = np.zeros((2, groups, groups), dtype=complex)
    for m, j, norm in bessel_pairs(220):            # the last ones fall by exp(-j 21/R), below 1e-8
        e = replace(d, sa=d.sa+d.D*(j/R)**2)
        for i in range(2):
            across = norm**2*jv(m, j*r[i]/R)*jv(m, j*at[0]/R)*np.cos(m*np.radians(theta[i]-at[1]))
            want[i] += across*ds.green_at_rest(e, H, z[i], at[2], w, 'zero_flux')
    for kw in (dict(route='transverse', n_modes=220), dict(route='axial', q_max=40, m_max=45)):
        got = modal.disk_static_fuel_green(r, theta, z, *at, w, radius_cm=R, height_cm=H,
                                           medium=dict(d.medium(), u=10.0), precursors=d.precursors(), **kw)
        assert ds.relative_difference(got, want) < 1e-6, kw


def bessel_pairs(count):
    """(m, zero, norm) of the first pairs in ascending order of the zeros."""
    every = [(j, m, n) for m in range(40) for n, j in enumerate(jn_zeros(m, 25), 1)]
    out = []
    for j, m, _ in sorted(every)[:count]:
        area = 2*np.pi if m == 0 else np.pi
        integral = quad(lambda r: r*jv(m, j*r/R)**2, 0, R, limit=200, epsabs=1e-12)[0]
        out.append((m, j, 1/np.sqrt(area*integral)))
    return out


def disk_setup():
    sources = [modal.DiskSource('absorber', modal.disk_channel(18.0, 30.0, 6.0),
                                (noise_sim.Term('absorption'),)),
               modal.disk_external_source('point', modal.disk_point(25.0, -100.0)),
               modal.disk_external_source('channel', modal.disk_channel(18.0, 30.0, 6.0))]
    detectors = [modal.DiskPatchDetector('patch', 20.0, 30.0, 10.0, 40.0),
                 modal.DiskInCoreDetector('core', 12.0, 160.0, 5.0, 25.0),
                 modal.DiskInCoreDetector('section', 12.0, 160.0, 5.0, 25.0,
                                          section_radius_cm=4.0)]
    rows = np.array([1.7*overlap(10, 40), overlap(5, 25)/20, overlap(5, 25)/20])
    return sources, detectors, rows


def disk_factors(m, j, norm, trig):
    """Detector factors and source weights of one function by integration."""
    def mode(x, y):
        return norm*jv(m, j*np.hypot(x, y)/R)*trig(m*np.arctan2(y, x))

    def section(x0, y0, a, f):
        z, q = np.polynomial.legendre.leggauss(24)
        r, t = a*(z+1)/2, 2*np.pi*np.arange(64)/64
        x, y = x0+r[:, None]*np.cos(t), y0+r[:, None]*np.sin(t)
        return np.sum((q*r*a/2)[:, None]*f(x, y))*2*np.pi/64
    slope = -norm*j/R*(jv(m-1, j)-jv(m+1, j))/2
    arc = gauss(lambda t: trig(m*t), np.radians(5), np.radians(35))
    a, b = np.radians(30), np.radians(160)
    j0 = jn_zeros(0, 1)[0]
    n0 = 1/np.sqrt(np.pi)/R/abs(jv(1, j0))
    x, y = 12*np.cos(b), 12*np.sin(b)
    T = [slope*R*arc, mode(x, y), section(x, y, 4.0, mode)/(16*np.pi)]
    x, y = 18*np.cos(a), 18*np.sin(a)
    c = [section(x, y, 6.0, lambda u, v: mode(u, v)*n0*jv(0, j0*np.hypot(u, v)/R)),
         mode(25*np.cos(np.radians(-100)), 25*np.sin(np.radians(-100))),
         section(x, y, 6.0, mode)]
    return np.array(T), np.array(c)


def test_disk_modes_and_state(disk):
    own, system = disk
    assert system.nu_scale == pytest.approx(own.scale, rel=1e-9)
    assert ds.relative_difference(system.fundamental.phi0[0], own.phi) < RTOL
    for m in (0, 3):
        zeros = modal.bessel_zeros(m, 1010)
        assert np.max(np.abs(jv(m, zeros))*np.sqrt(zeros)) < 1e-11
        assert np.all(np.abs(np.diff(zeros)[20:]-np.pi) < 0.01) and zeros[0] < 6.4
    pairs = bessel_pairs(12)
    found = modal.disk_modes(pairs[-1][1]+1e-6)
    assert np.array_equal(found['m'], [p[0] for p in pairs])
    assert np.allclose(found['j'], [p[1] for p in pairs], rtol=1e-13)
    assert np.allclose(modal.disk_norm(found['m'], found['j'], R), [p[2] for p in pairs],
                       rtol=1e-9)
    m, j, norm = pairs[4]
    assert modal.disk_psi(m, j, 11.0, 25.0, R, 'sin') == pytest.approx(
        norm*jv(m, j*11/R)*np.sin(np.radians(25*m)), rel=1e-9)


def test_disk_kernel_is_the_sum_of_its_modes(disk):
    own, system = disk
    sources, detectors, rows = disk_setup()
    external = np.concatenate([np.ones(N), np.zeros(2*N)])
    b = np.array([own.absorption(), external, external]).T
    want = np.zeros((2, 3, 3), dtype=complex)
    for m, j, norm in bessel_pairs(30):
        weight = np.zeros((3, 3))
        for trig in ((np.cos, np.sin) if m else (np.cos,)):
            T, c = disk_factors(m, j, norm, trig)
            weight += np.outer(T, c)
        for i, w in enumerate(OMEGA):
            want[i] += weight*(rows@own.response(j/R, w, b))
    for method in ('adjoint', 'forward'):
        got = modal.disk_kernel(system, sources, detectors, OMEGA, n_modes=30, kummer=False,
                                method=method)
        for d in range(3):
            assert ds.relative_difference(got['K'][:, d], want[:, d]) < RTOL
    # static readings: the fundamental alone
    m, j, norm = bessel_pairs(1)[0]
    T, _ = disk_factors(m, j, norm, np.cos)
    assert np.allclose(modal.disk_static_readings(system, detectors), T*(rows@own.phi), rtol=1e-8)


def test_disk_tail_is_a_potential_problem(disk):
    """For a source at a point the tail of a wall patch is the harmonic
    measure of its arc, and that of a point detector is the Green's function
    of the Laplacian, from the image point."""
    own, system = disk
    sources, detectors, rows = disk_setup()
    r, t = 25.0, np.radians(-100.0)
    arc = quad(lambda a: (R*R-r*r)/(R*R+r*r-2*R*r*np.cos(a-t))/2/np.pi, np.radians(5),
               np.radians(35))[0]
    z, z0 = 12*np.exp(1j*np.radians(160)), r*np.exp(1j*t)
    image = np.log(abs(R*R-z*np.conj(z0))/R/abs(z-z0))/2/np.pi
    assert modal.disk_laplace_green(12.0, 160.0, r, -100.0, radius_cm=R) == pytest.approx(
        image, rel=1e-12)
    series = modal.disk_laplace_series(12.0, 160.0, r, -100.0, radius_cm=R, m_max=60, n_max=60)
    assert series == pytest.approx(image, abs=2e-3*image)
    want = np.array([arc*1.7*30, image, image])/1.7
    got = modal.disk_local_kernel(system, sources, detectors, OMEGA)
    # a harmonic function's mean over a section is its value at the center
    assert np.allclose(got[0, :, 1], want, rtol=1e-8)
    # with the tail, few modes give what many give
    few = modal.disk_kernel(system, sources, detectors, OMEGA[:1], n_modes=60)['K']
    many = modal.disk_kernel(system, sources, detectors, OMEGA[:1], n_modes=400)['K']
    plain = modal.disk_kernel(system, sources, detectors, OMEGA[:1], n_modes=60,
                              kummer=False)['K']
    scale = np.max(np.abs(many), axis=(0, 2), keepdims=True)
    assert np.max(np.abs(few-many)/scale) < 1e-3
    assert np.max(np.abs(plain-many)/scale) > 5*np.max(np.abs(few-many)/scale)


def test_detector_away_from_the_wall_sees_the_visible_current(disk):
    """Flux at a distance from the static wall current J leaving with a cosine
    distribution: integral of J n.(P - x)/(pi |P - x|^3) over the wall in
    sight."""
    own, system = disk
    h, zd = 8.0, 20.0
    det = modal.DiskStandoffDetector('far', 70.0, zd, h)
    j0 = jn_zeros(0, 1)[0]
    J = 1.7*own.phi/np.sqrt(np.pi)/R/abs(jv(1, j0))*(j0/R)*jv(1, j0)
    a, qa = np.polynomial.legendre.leggauss(80)
    a, qa = a*np.arccos(R/(R+h)), qa*np.arccos(R/(R+h))
    v, qz = np.polynomial.legendre.leggauss(12)
    want = 0.0
    for k in range(N):
        z = (k+(v+1)/2)*H/N
        towards = (R+h)*np.cos(a)-R
        side = (R+h)*np.sin(a)
        dist = np.sqrt(towards**2+side**2+(z[:, None]-zd)**2)
        want += J[k]*np.sum(qz[:, None]*qa*towards/np.pi/dist**3)*R*H/N/2
    assert modal.disk_static_readings(system, [det])[0] == pytest.approx(want, rel=1e-6)
    ring = modal.standoff_array(H, 4, 2, h)
    y = modal.disk_static_readings(system, ring)
    assert len(ring) == 8 and np.allclose(y[0::2], y[0], rtol=1e-12)


def test_disk_zone_spectra_by_orthogonality(disk):
    """White noise over the whole cylinder: because the modes are orthonormal
    the double sum over modes is a single one."""
    own, system = disk
    _, detectors, rows = disk_setup()
    det, rows, w, M = detectors[:2], rows[:2], 2.0, 12
    unit = np.concatenate([np.eye(N), np.zeros((2*N, N))])
    want = np.zeros((2, 2), dtype=complex)
    for m, j, norm in bessel_pairs(M):
        e = rows@own.response(j/R, w, unit)
        for trig in ((np.cos, np.sin) if m else (np.cos,)):
            T, _ = disk_factors(m, j, norm, trig)
            k = T[:2, None]*e
            want += k@k.conj().T*N/H
    zones = [modal.DiskZone(0.0, 22.0, 0.0, 360.0, 0.0, H),
             modal.DiskZone(22.0, R, -90.0, 90.0, 0.0, H),
             modal.DiskZone(22.0, R, 90.0, 270.0, 0.0, 25.0),
             modal.DiskZone(22.0, R, 90.0, 270.0, 25.0, H)]
    terms = [noise_sim.Term('source')]
    got = modal.disk_zone_kernels(system, det, terms, zones, [w], n_modes=M, kummer=False)
    assert ds.relative_difference(got['A'][0].sum(axis=0), want) < 1e-6
    assert sum(z.area_cm2 for z in zones[:3]) == pytest.approx(np.pi*R*R, rel=1e-12)
    res = modal.disk_map_csd(system, det, terms, zones, [1.0, 0.0, 2.0, 2.0], [w], n_modes=M)
    full = modal.disk_zone_kernels(system, det, terms, zones, [w], n_modes=M)['A'][0]
    assert ds.relative_difference(res['S_y'][0], full[0]+2*full[2]+2*full[3]) < 1e-10


def test_disk_carried_field_and_many_shapes(disk):
    """One carried void column: its spectrum is the product of its factor; a
    kernel of several shapes at once equals the single ones."""
    own, system = disk
    _, detectors, rows = disk_setup()
    det, rows, w, M = detectors[:2], rows[:2], 2.0, 15
    shape = modal.disk_channel(18.0, 30.0, 6.0)
    terms = [noise_sim.Term('absorption')]
    b = np.concatenate([np.diag(-0.011*own.phi), np.zeros((2*N, N))])
    K = np.zeros((2, N), dtype=complex)
    for m, j, norm in bessel_pairs(M):
        e = rows@own.response(j/R, w, b)
        for trig in ((np.cos, np.sin) if m else (np.cos,)):
            T, c = disk_factors(m, j, norm, trig)
            K += T[:2, None]*c[0]*e
    got = modal.disk_element_kernel(system, det, terms, shape, w, n_modes=M, kummer=False)
    assert ds.relative_difference(got, K) < RTOL
    both = modal.disk_element_kernels(system, det, terms, [modal.disk_point(3.0, 0.0), shape], w,
                                      n_modes=M, kummer=False)
    assert ds.relative_difference(both[1], K) < RTOL
    z, k = (np.arange(N)+0.5)*H/N, w/20.0
    m = K@(np.exp(-1j*k*z)*np.sinc(k*H/N/2/np.pi))
    res = modal.disk_field_csd(system, det, terms, shape,
                               noise_field.propagating(system.fundamental, 0.4), [w], n_modes=M,
                               kummer=False)
    assert ds.relative_difference(res['S_y'][0], 0.4*np.outer(m, m.conj())) < RTOL


def test_ring_of_detectors_and_its_harmonics():
    ring = modal.ring_array(H, 4, 2, width_deg=20.0)
    assert [d.theta_deg for d in ring[::2]] == [0, 90, 180, 270] or \
        [d.theta_deg % 360 for d in ring[::2]] == [0, 90, 180, 270]
    U = modal.ring_harmonic_matrix(4, 2)
    F = np.exp(-2j*np.pi*np.outer(range(4), range(4))/4)/2
    assert np.allclose(U, np.kron(F, np.eye(2)), atol=1e-15)
    y = np.arange(8.0)+1j
    there = modal.ring_harmonics(y, 4, 2, axis=0)
    assert np.allclose(there, U@y, atol=1e-13)
    assert np.allclose(modal.ring_harmonics(there, 4, 2, axis=0, inverse=True), y, atol=1e-13)


GREEN_KAPPA = (0.1, 1e-3, 0.03+0.04j, 0.2-0.15j, 30.0)          # 1/cm


def green_on_the_axis(kappa, r0, radius):
    """K_0(kappa r0) - K_0(kappa R) I_0(kappa r0)/I_0(kappa R), 40 digits."""
    with mp.workdps(40):
        k = mp.mpmathify(kappa)
        x, y = k*mp.mpf(r0), k*mp.mpf(radius)
        return mp.besselk(0, x)-mp.besselk(0, y)*mp.besseli(0, x)/mp.besseli(0, y)


@pytest.mark.parametrize('kappa', GREEN_KAPPA)
def test_radial_green_function_on_the_axis(kappa):
    """At r = 0 only the order 0 is left. 30 per cm on 50 cm would overflow
    without the logarithms of the Bessel functions, and leaves about 1e-262."""
    r0, radius = 20.0, 50.0
    got = modal.disk_radial_green(3, 0.0, r0, kappa, radius_cm=radius)
    assert got.shape == (4, 1) and got.dtype == complex
    want = green_on_the_axis(kappa, r0, radius)
    # double precision carries kappa r0 in the exponent, hence the last digits at 30 per cm
    assert abs(mp.mpc(complex(got[0, 0]))/want-1) < max(1e-12, 4*2.3e-16*abs(kappa)*r0)
    assert np.array_equal(got[1:], np.zeros((3, 1)))
    if kappa == 0.1:
        assert abs(got[0, 0]-0.11358498093219) < 1e-14
    # the limit of the points beside the axis
    near = modal.disk_radial_green(3, 1e-5, r0, kappa, radius_cm=radius)
    assert abs(near[0, 0]/got[0, 0]-1) < 1e-6
    assert np.all(np.abs(near[1:]) < 1e-3*np.abs(got[0])) and np.all(near[1:] != 0)


def test_radial_green_function_with_axis_points_among_others():
    """Points on and off the axis in any order: the others keep the values,
    bit for bit, that they have without the axis; -0.0 is on the axis."""
    r = np.array([20.0, 0.0, 7.0, -0.0, 50.0, 31.0])
    off = r != 0
    for kappa in GREEN_KAPPA[:4]:
        got = modal.disk_radial_green(5, r, 20.0, kappa, radius_cm=50.0)
        alone = modal.disk_radial_green(5, r[off], 20.0, kappa, radius_cm=50.0)
        assert got.shape == (6, 6) and np.array_equal(got[:, off], alone)
        assert np.all(got[0, off][[0, 1, 3]] != 0) and np.array_equal(got[1:, ~off], np.zeros((5, 2)))
        want = complex(green_on_the_axis(kappa, 20.0, 50.0))
        assert np.abs(got[0, ~off]/want-1).max() < 1e-12
    assert modal.disk_radial_green(0, [0.0, 0.0], 20.0, 0.1, radius_cm=50.0).shape == (1, 2)


@pytest.mark.parametrize('kappa', [0.1, 0.03+0.04j])
def test_green_functions_are_even_in_kappa(kappa):
    """The equation holds kappa^2 only, so -kappa gives the value of kappa, on
    the axis and beside it. (K_0 jumps across the negative axis, but the jump
    cancels between the two terms of the order 0.)"""
    want = complex(green_on_the_axis(kappa, 20.0, 50.0))
    assert abs(complex(green_on_the_axis(-kappa, 20.0, 50.0))/want-1) < 1e-14
    for r in (0.0, [0.0, 7.0, 31.0]):
        got = modal.disk_radial_green(2, r, 20.0, -kappa, radius_cm=50.0)
        assert abs(got[0, 0]/want-1) < 1e-12 and np.all(got[1:, 0] == 0)
        assert np.array_equal(got, modal.disk_radial_green(2, r, 20.0, kappa, radius_cm=50.0))
    got = modal.disk_helmholtz_green(0.0, 0.0, 20.0, 30.0, -kappa, radius_cm=50.0, m_max=2)
    assert abs(got[0]*2*np.pi/want-1) < 1e-12


def test_radial_green_function_refuses_points_off_the_disk():
    """Beside the disk, and a source on the axis (its value there is
    infinite). The message states the ranges that are accepted: r = 0 and
    r = R belong to them, r0 = 0 and r0 = R do not."""
    ranges = r'disk_radial_green needs 0 <= r <= R and 0 < r0 < R = 50 cm'
    for r in (0.0, 50.0):
        assert np.all(np.isfinite(modal.disk_radial_green(2, r, 20.0, 0.1, radius_cm=50.0)))
    for r in (-1e-300, -3.0, float('nan'), 50.1, [0.0, -1.0], [0.0, float('nan')]):
        with pytest.raises(ValueError, match=ranges):
            modal.disk_radial_green(2, r, 20.0, 0.1, radius_cm=50.0)
    for r0 in (0.0, 50.0):
        with pytest.raises(ValueError, match=ranges):
            modal.disk_radial_green(2, 0.0, r0, 0.1, radius_cm=50.0)


def test_green_function_of_the_disk_at_its_centre():
    """The azimuthal series at r = 0 is its order 0 over 2 pi, at any angle."""
    got = modal.disk_helmholtz_green([0.0, 0.0, 10.0], [0.0, 77.0, 5.0], 20.0, 30.0, 0.1,
                                     radius_cm=50.0, m_max=6)
    want = float(green_on_the_axis(0.1, 20.0, 50.0))/(2*np.pi)
    assert np.abs(got[:2]/want-1).max() < 1e-12 and got[2].real > 0


def nan_calls(monkeypatch, solve):
    """solve() with the backward error of one linear solve replaced by NaN,
    for each of its solves in turn, after one run that counts them."""
    true, state = noise_sim._backward_error, {'n': 0, 'at': None}

    def error(a, x, b):
        state['n'] += 1
        return float('nan') if state['n']-1 == state['at'] else true(a, x, b)
    monkeypatch.setattr(noise_sim, '_backward_error', error)
    good = solve()
    n = state['n']
    for at in range(n):
        state.update(n=0, at=at)
        yield n, good, solve
    monkeypatch.setattr(noise_sim, '_backward_error', true)


def modal_solves(slab, disk):
    """The routes that report the largest backward error of many solves."""
    sources, detectors, _, _ = rectangle_setup()
    s, d = slab[1], disk[1]
    terms = (noise_sim.Term('absorption'),)
    wave = noise_field.propagating(s.fundamental, 1.0)
    dwave = noise_field.propagating(d.fundamental, 1.0)
    chan = modal.disk_channel(18.0, 30.0, 6.0)
    patch = [modal.DiskPatchDetector('a', 20.0, 30.0, 10.0, 40.0),
             modal.DiskInCoreDetector('b', 12.0, 160.0, 5.0, 25.0)]
    far = [modal.DiskStandoffDetector('c', 50.0, z_cm=20.0, standoff_cm=5.0),
           modal.DiskStandoffDetector('d', 90.0, z_cm=31.0, standoff_cm=5.0)]
    dsrc = [modal.DiskSource('x', chan, terms), modal.disk_external_source('y', chan)]

    def field(det):
        return lambda: modal.disk_field_csd(d, det, terms, chan, dwave, [0.6], n_modes=3)
    return {
        'kernel, forward': lambda: modal.kernel(s, sources, detectors, [0.6], n_modes=3,
                                                method='forward'),
        'field': lambda: modal.field_csd(s, detectors, terms, modal.transverse_window(12.0, 21.0),
                                         wave, [0.6], n_modes=3),
        'disk kernel, forward': lambda: modal.disk_kernel(d, dsrc, patch, [0.6], n_modes=3,
                                                          method='forward'),
        'disk field': field(patch), 'disk field, standoff': field(far),
        'disk field, both': field(patch+far)}


@pytest.mark.parametrize('route', ['kernel, forward', 'field', 'disk kernel, forward',
                                   'disk field', 'disk field, standoff', 'disk field, both'])
def test_nan_backward_error_of_any_solve_is_reported(slab, disk, monkeypatch, route):
    """A NaN in any one solve, the first, the last, or one between, is the
    reported error; the standoff route refuses it instead. (max(best, x)
    keeps best when x is NaN.)"""
    count = 0
    for n, good, solve in nan_calls(monkeypatch, modal_solves(slab, disk)[route]):
        assert n >= 6 and 0 <= np.max(good['backward_error']) < 1e-12
        try:
            worst = np.max(solve()['backward_error'])
        except FloatingPointError as err:
            assert 'standoff' in route+' standoff'*('both' in route) and 'non-finite' in str(err)
        else:
            assert np.isnan(worst), (route, count)
        count += 1
    assert count == n


def test_nan_backward_error_of_the_standoff_part_is_kept(slab, disk, monkeypatch):
    """Detectors on the wall and at a distance together: the error of the
    second part joins that of the first. It cannot be NaN by the route itself,
    which refuses it, so it is put in here."""
    true = modal._axial_responses

    def responses(*args):
        out = true(*args)
        return dict(out, backward_error=np.append(out['backward_error'][:-1], np.nan))
    solve = modal_solves(slab, disk)['disk field, both']
    assert np.max(solve()['backward_error']) < 1e-12
    monkeypatch.setattr(modal, '_axial_responses', responses)
    assert np.isnan(np.max(solve()['backward_error']))
