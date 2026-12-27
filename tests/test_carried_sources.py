"""Sources that the salt carries, against closed forms.

Harmonic exp(+i omega t): a signal that reaches x a time x/u later has the
phase -omega x/u. Expected values are integrals along the channel written
here, a direct sum over bubbles, or the balance of one cell written out.
"""
import numpy as np
import pytest
from scipy.integrate import quad

import dense_slab as ds
from msrnoise import emitter_transport as et
from msrnoise import feedback, fv2d, modal, noise_field, noise_sim, synthesis, transport
from msrnoise import void_noise as vn
from msrnoise.mesh import Mesh1D, slab_1d

L, U, TAU, BACK = 50.0, 20.0, 5.0, 0.7
OMEGAS = (0.3, 4.0, 40.0)
BAND = dict(verified_band_rad_s=(0.1, 1e3))


def system(loop=TAU, back=BACK, mesh=None):
    d = ds.one_group(U)
    return noise_sim.flowing_system(mesh or slab_1d(L, 40), d.medium(),
                                    d.precursors(), loop_time_s=loop, return_fraction=back, **BAND)


def family(decay, back=None):
    return et.EmitterFamily('f', decay, 1.0, 0.0, np.array([1.0]), back)


def graded():
    w = 1+0.6*np.sin(np.arange(24))
    w *= L/w.sum()
    return Mesh1D(np.cumsum(w)-w/2, w, w.sum())


def faces(mesh):
    return np.concatenate([[0], np.cumsum(mesh.cell_widths)])


# ------------------------------------------------------------- emitters in the salt

@pytest.mark.parametrize('loop', [None, TAU])
@pytest.mark.parametrize('omega', OMEGAS)
@pytest.mark.parametrize('decay', [1e-3, 0.4, 30.0])
def test_linear_production_is_carried_exactly(loop, omega, decay):
    """a N + u N' = p + q x with N(0) = H N(L) has an elementary solution, and
    the default scheme gives its cell averages to roundoff (1e-11)."""
    mesh, a, p, q = graded(), decay+1j*omega, 2.0, 0.3-0.1j
    H = 0 if loop is None else BACK*np.exp(-a*loop)
    slope, base = q/a, (p-U*q/a)/a                        # particular solution base + slope x
    decayed = np.exp(-a*L/U)
    start = (H*(base+slope*L)-base)/(1-H*decayed)        # N(0) - base
    lo, hi = faces(mesh)[:-1], faces(mesh)[1:]
    edge = base+slope*hi+start*np.exp(-a*hi/U)
    mean = base+slope*(lo+hi)/2-start*U/a*(np.exp(-a*hi/U)-np.exp(-a*lo/U))/(hi-lo)
    got = et.emitter_response(system(loop, mesh=mesh), family(decay), p+q*mesh.cell_centers, omega)
    assert ds.relative_difference(got['edges'], edge) < 1e-11
    assert ds.relative_difference(got['cell_average'], mean) < 1e-11
    assert got['outlet'] == pytest.approx(edge[-1], rel=1e-11)
    assert abs(got['inlet']-H*edge[-1]) <= 1e-11*abs(edge[-1])


@pytest.mark.parametrize('scheme', ['plug_linear', 'plug'])
def test_a_signal_downstream_lags_by_the_transit_time(scheme):
    """Emitters made in the first cell only: between two faces the amplitude
    falls by exp(-lambda t) and the phase by omega t, t the transit time."""
    s = system(None)
    P = np.zeros(s.n)
    P[0] = 1.0
    decay, omega = 0.02, 1.7
    e = et.emitter_response(s, family(decay), P, omega, transport=scheme)['edges']
    transit = (faces(s.mesh)[31]-faces(s.mesh)[11])/U
    assert e[30]/e[10] == pytest.approx(np.exp(-(decay+1j*omega)*transit), rel=1e-11)
    assert np.angle(e[30]/e[10]) == pytest.approx(-omega*transit, rel=1e-9)


def test_the_loop_returns_the_outlet_one_transit_later():
    s = system()
    decay, omega = 0.02, 1.7
    for scheme in et.TRANSPORTS:
        got = et.emitter_response(s, family(decay, 0.4), np.ones(s.n), omega, transport=scheme)
        assert got['inlet']/got['outlet'] == pytest.approx(0.4*np.exp(-(decay+1j*omega)*TAU),
                                                           rel=1e-12)


def test_first_order_rows_approach_the_exact_transfer():
    """Halving the cells halves the error of the upwind rows; the exact
    transfer of a constant production needs no mesh."""
    decay, omega, a = 0.4, 2.0, 0.4+2.0j
    err = []
    for n in (200, 400):
        s = system(mesh=slab_1d(L, n))
        H, x = BACK*np.exp(-a*TAU), faces(s.mesh)
        start = -(1-H)/a/(1-H*np.exp(-a*L/U))
        mean = 1/a-start*U/a*np.diff(np.exp(-a*x/U))*n/L
        up = et.emitter_response(s, family(decay), np.ones(n), omega, transport='upwind')
        err.append(ds.relative_difference(up['cell_average'], mean))
        exact = et.emitter_response(s, family(decay), np.ones(n), omega, transport='plug')
        assert ds.relative_difference(exact['cell_average'], mean) < 1e-11
    assert err[1] < 0.02 and 1.8 < err[0]/err[1] < 2.2


def test_production_parabola_converges_at_second_order_or_better():
    a, err = 0.4+2.0j, []
    for n in (20, 40):
        s = system(None, mesh=slab_1d(L, n))
        lo, hi = faces(s.mesh)[:-1], faces(s.mesh)[1:]
        P = 1-((lo**2+lo*hi+hi**2)/3-(lo+hi)/2*L)/L**2       # 1 + x (L - x)/L^2 averaged
        c2 = -1/L**2/a                                      # particular solution c0 + c1 x + c2 x^2
        c1 = (1/L-2*U*c2)/a
        c0 = (1-U*c1)/a
        got = et.emitter_response(s, family(0.4), P, 2.0)['edges']
        err.append(ds.relative_difference(got, c0+c1*hi+c2*hi**2-c0*np.exp(-a*hi/U)))
    assert err[1] < 1e-3 and err[0]/err[1] > 3.5


def test_salt_at_rest_and_refusals():
    d = ds.one_group()
    rest = noise_sim.stagnant_system(slab_1d(L, 10), dict(d.medium(), nu_sigma_f=0.011, u=0.0),
                                     d.precursors(), **BAND)
    P = np.arange(1.0, 11.0)
    got = et.emitter_response(rest, family(0.4), P, 2.0)
    assert ds.relative_difference(got['cell_average'], P/(0.4+2j)) < 1e-14
    assert got['inlet'] is None
    s = system()
    for bad in (lambda: et.emitter_response(s, family(0.4), P, 2.0),
                lambda: et.emitter_response(s, family(0.4), np.ones(s.n), -1.0),
                lambda: et.emitter_response(s, family(0.4), np.ones(s.n), 1.0, transport='exact'),
                lambda: et.emitter_response(rest, family(0.4, 0.5), P, 1.0),
                lambda: family(0.0), lambda: family(0.1, 1.5),
                lambda: et.EmitterFamily('', 0.1, 1.0, 0.0, np.array([1.0])),
                lambda: et.EmitterFamily('f', 0.1, 1.0, 0.0, np.array([-1.0]))):
        with pytest.raises(ValueError):
            bad()
    assert family(0.1).describe()['half_life_s'] == pytest.approx(np.log(2)/0.1)


# --------------------------------------------------------------------------- void

W = np.array(OMEGAS)


def detectors():
    return [noise_sim.Detector('low', 'point', x_cm=12.0),
            noise_sim.Detector('high', 'point', x_cm=38.0)]


def element(s, terms):
    """Readings per unit change in one cell, (F, D, n)."""
    return np.array([noise_field.element_kernel(s, detectors(), terms, w) for w in W])


def wave(mesh, speed):
    """Cell averages of exp(-i w x/speed) at every w, (F, n)."""
    x = faces(mesh)
    return np.array([np.diff(np.exp(-1j*w*x/speed))*1j*speed/w/mesh.cell_widths for w in W])


def test_compression_and_carried_void():
    """Two independent void sources add as powers; the pressure record is the
    first channel."""
    s = system()
    a0, p_mean, SP, ST, stages, tl, r, K = 0.004, 20.0, 3e-3, 2e-4, 3, 6.0, 0.5, 1.2
    cont = vn.void_continuum(mean_void_fraction=a0, pressure_abs=p_mean, pressure_psd=SP,
                             salt_speed_cm_s=U, core_length_cm=L, transport_psd=ST,
                             return_fraction=r, loop_time_s=tl, loop_stages=stages, slip_K=K)
    ug = U*(1-a0)/(K-a0)
    E = element(s, noise_field.void_terms(s))
    h_inf = E.sum(axis=2)
    h_g = np.einsum('fdn,fn->fd', E, wave(s.mesh, ug))
    got = vn.slab_continuum_transfers(s, detectors(), noise_field.void_terms(s), cont, W)
    assert ds.relative_difference(got['h_inf'], h_inf) < 1e-9
    assert ds.relative_difference(got['h_g'], h_g) < 1e-9
    phi = (1+1j*W*tl/stages)**(-stages)
    total = sum(phi*(r*phi*np.exp(-1j*W*L/ug))**k for k in range(80))      # pass by pass
    factor = vn.loop_factor(W, tau_core_s=L/ug, loop_time_s=tl, return_fraction=r,
                            loop_law='gamma', loop_stages=stages)
    assert ds.relative_difference(factor, total) < 1e-12
    csd = vn.continuum_csd(got['h_inf'], got['h_g'], cont, W, noise_csd=1e-9*np.eye(2))
    k0 = np.concatenate([np.ones((3, 1)), -a0/p_mean*h_inf], axis=1)
    k1 = np.concatenate([np.zeros((3, 1)), a0*total[:, None]*h_g], axis=1)
    want = (SP*k0[:, :, None]*k0[:, None].conj()+ST*k1[:, :, None]*k1[:, None].conj()
            + 1e-9*np.diag([0, 1, 1]))
    assert ds.relative_difference(csd['S_aug'], want) < 1e-9


def test_plug_loop_and_refusals():
    r, tl, tc = 0.6, 3.0, 2.5
    got = vn.loop_factor(W, tau_core_s=tc, loop_time_s=tl, return_fraction=r, loop_law='plug',
                         loop_stages=None)
    want = sum(r**k*np.exp(-1j*W*(tl+k*(tl+tc))) for k in range(100))
    assert ds.relative_difference(got, want) < 1e-12
    with pytest.raises(ValueError):
        vn.loop_factor(W, tau_core_s=tc, loop_time_s=tl, return_fraction=1.0, loop_law='plug',
                       loop_stages=None)
    with pytest.raises(ValueError):
        vn.void_continuum(mean_void_fraction=0.02, pressure_abs=20.0, pressure_psd=1.0,
                          salt_speed_cm_s=U, core_length_cm=L)


def test_continuum_records_have_the_expected_spectrum():
    fs, N, band = 100.0, 4096, (0.5, 20.0)
    cont = vn.void_continuum(mean_void_fraction=0.004, pressure_abs=20.0, pressure_psd=3e-3,
                             salt_speed_cm_s=U, core_length_cm=L)
    f = synthesis.fft_grid(fs, N)['f_hz']
    inside = (f >= band[0]) & (f <= band[1])
    h = np.stack([np.full(inside.sum(), 2.0), np.full(inside.sum(), 1.0+1j)], axis=1)
    got = vn.continuum_records(h, None, cont, fs, N, band, 11)
    X = np.fft.rfft(got['x'], axis=1)[:, inside]
    density = 2*np.abs(X[0])**2/(N*fs)
    assert np.mean(density) == pytest.approx(3e-3, rel=4/np.sqrt(inside.sum()))
    assert ds.relative_difference(X[2], -(0.004/20.0)*(1+1j)*X[0]) < 1e-10


# -------------------------------------------------------------- plume and local sources

def test_plume_cools_to_the_graphite():
    s = system()
    af, ag, xs = 0.8, 0.3, 11.3
    plume = vn.plume_source('plume', psd=0.5, x_s_cm=xs, salt_speed_cm_s=U, core_length_cm=L,
                            exchange_salt_per_s=af, exchange_graphite_per_s=ag)
    salt = noise_field.void_terms(s)
    graphite = noise_field.void_terms(s, c_f=0.0)
    w = np.zeros((3, s.n), dtype=complex)
    for i, om in enumerate(W):
        # salt: i w T + u T' = -af (T - g); graphite: i w g = ag (T - g)
        kappa = (1j*om+af-af*ag/(1j*om+ag))/U
        for k, (lo, hi) in enumerate(zip(faces(s.mesh)[:-1], faces(s.mesh)[1:])):
            if hi > xs:
                f = [quad(lambda x: part(np.exp(-kappa*(x-xs))), max(lo, xs), hi, epsabs=1e-13)[0]
                     for part in (np.real, np.imag)]
                w[i, k] = (f[0]+1j*f[1])/(hi-lo)
        assert ds.relative_difference(vn.plume_factor(faces(s.mesh), om, plume), w[i]) < 1e-11
    got = vn.slab_plume_transfers(s, detectors(), salt, plume, W, graphite)
    want = (np.einsum('fdn,fn->fd', element(s, salt), w)
            + (ag/(1j*W+ag))[:, None]*np.einsum('fdn,fn->fd', element(s, graphite), w))
    assert ds.relative_difference(got['h'], want) < 1e-9


def test_local_sources_add_as_powers():
    s = system()
    window = vn.localized_source('window', kind='absorber', psd=vn.lorentzian_psd(2.0, 0.5),
                                 amplitude_unit='1', shape='window', x_lo_cm=10.0, x_hi_cm=17.0)
    spot = vn.localized_source('spot', kind='absorber', psd=vn.band_psd(3.0, 0.1, 1.0),
                               amplitude_unit='1', shape='gaussian', x0_cm=30.0, width_cm=4.0)
    terms = noise_field.void_terms(s, c_f=0.0)
    E, x, h = element(s, terms), s.mesh.cell_centers, s.mesh.cell_widths
    cover = np.clip(np.minimum(x+h/2, 17.0)-np.maximum(x-h/2, 10.0), 0, None)/h
    want = [E@cover, E@np.exp(-(x-30.0)**2/32)]
    got = [vn.slab_localized_transfers(s, detectors(), terms, q, W)['h'] for q in (window, spot)]
    for a, b in zip(got, want):
        assert ds.relative_difference(a, b) < 1e-9
    f = W/(2*np.pi)
    levels = [2.0/(1+(0.5*W)**2), np.where((f >= 0.1) & (f <= 1.0), 3.0, 0.0)]
    S = vn.localized_csd(got, [window, spot], W)['S_y']
    assert ds.relative_difference(S, sum(p[:, None, None]*b[:, :, None]*b[:, None].conj()
                                         for p, b in zip(levels, want))) < 1e-9


def test_hot_spot_changes_the_cross_sections_per_kelvin():
    """The terms against the change of the dense matrix of the balance: a
    relative change of the production, given derivatives in each group, or a
    lower density of the salt, scattering included."""
    d = ds.critical(ds.two_groups(U), L, TAU, BACK, bracket=(0.4, 1.3))
    mesh, n = slab_1d(L, 40), 40
    s = noise_sim.flowing_system(mesh, d.medium(), d.precursors(), loop_time_s=TAU, return_fraction=BACK, **BAND)
    phi = ds.cell_averages(ds.ode_matrix(d, 0.0), ds.steady_start(d, L, TAU, BACK), mesh.cell_widths).real[:2]
    spot = vn.localized_source('spot', kind='hot_spot', psd=1.0, amplitude_unit='K', shape='gaussian', x0_cm=30.0,
                               width_cm=4.0)
    shape = np.exp(-(mesh.cell_centers-30.0)**2/32)
    place = [noise_sim.Detector('low', 'point', x_cm=12.0, groups=1),
             noise_sim.Detector('high', 'point', x_cm=38.0, groups=0)]
    read = [n+int(12.0/L*n), int(38.0/L*n)]
    dsa, dnsf, beta_V = np.array([3e-6, -2e-5]), np.array([-1e-6, 4e-5]), 2e-4
    fewer = {k: getattr(d, k)*(1-beta_V) for k in ('sa', 'nsf', 'scatter')}
    for per_kelvin, change in (
            (dict(form='production', alpha_per_K=-3e-5), dict(nsf=d.nsf*(1-3e-5))),
            (dict(form='derivative', sigma_a_per_cm_K=dsa), dict(sa=d.sa+dsa)),
            (dict(form='derivative', nu_sigma_f_per_cm_K=dnsf), dict(nsf=d.nsf+dnsf)),
            (dict(form='derivative', sigma_a_per_cm_K=2e-6, nu_sigma_f_per_cm_K=dnsf),
             dict(sa=d.sa+2e-6, nsf=d.nsf+dnsf)),
            (dict(form='derivative', channels=feedback.DerivativeChannels(
                sigma_a_salt_per_cm_K=dsa, nu_sigma_f_salt_per_cm_K=dnsf)), dict(sa=d.sa+dsa, nsf=d.nsf+dnsf)),
            (dict(form='expansion', expansion_per_K=beta_V), fewer),
            (dict(form='expansion', expansion_per_K=beta_V, c_a=0.5, c_f=0.0, c_r=0.0), dict(sa=d.sa*(1-beta_V/2)))):
        got = vn.slab_localized_transfers(s, place, vn.hot_spot_terms(s, **per_kelvin), spot, W)['h']
        want = []
        for om in W:
            matrix = [ds.fv_matrix(v, mesh.cell_widths, om, TAU, BACK) for v in (d, ds.replace(d, **change))]
            forcing = -(matrix[1]-matrix[0])[:, :2*n]@(phi*shape).ravel()
            want.append(np.linalg.solve(matrix[0], forcing)[read])
        # the flux is known to 1e-11, and with a lower density absorption and births nearly cancel: each alone is
        # 1500 times their sum
        assert ds.relative_difference(got, np.array(want)) < (1e-7 if change is fewer else 1e-9), per_kelvin
    for bad, words in ((dict(form='production'), 'needs alpha_per_K'),
                       (dict(form='production', alpha_per_K=0.0), 'nonzero'),
                       (dict(form='production', alpha_per_K=1e-5, expansion_per_K=1e-4), 'takes none of'),
                       (dict(form='production', alpha_per_K=1e-5, c_a=0.5), 'c_a applies'),
                       (dict(form='derivative'), 'needs sigma_a_per_cm_K'),
                       (dict(form='derivative', sigma_a_per_cm_K=0.0), 'nonzero derivative'),
                       (dict(form='derivative', sigma_a_per_cm_K=np.ones(3)), 'G = 2 groups'),
                       (dict(form='derivative', channels=feedback.DerivativeChannels(
                           sigma_a_salt_per_cm_K=1e-6, sigma_a_graphite_per_cm_K=1e-6)), 'exactly zero'),
                       (dict(form='expansion', expansion_per_K=-1e-4), 'expansion_per_K'),
                       (dict(form='void'), 'must be one of')):
        with pytest.raises(ValueError, match=words):
            vn.hot_spot_terms(s, **bad)


def test_records_of_local_sources():
    """The sources come first, each with its own density, and a detector reads
    the sum of the transfers times the sources, bin by bin."""
    fs, samples, band = 100.0, 4096, (0.5, 20.0)
    f = synthesis.fft_grid(fs, samples)['f_hz']
    inside = (f >= band[0]) & (f <= band[1])
    count, w = inside.sum(), 2*np.pi*f[inside]
    sources = [vn.localized_source(name, kind='hot_spot', psd=level, amplitude_unit='K', shape='gaussian', x0_cm=30.0,
                                   width_cm=4.0) for name, level in (('a', 2.0), ('b', vn.lorentzian_psd(5.0, 0.02)))]
    h = [np.stack([1/(1+0.1j*w), np.exp(-0.2j*w)], axis=1), np.stack([0.5j+0*w, 2/(1+0.05j*w)], axis=1)]
    got = vn.localized_records(h, sources, fs, samples, band, 13, factor='eigh')
    X = np.fft.rfft(got['x'], axis=1)[:, inside]
    level = np.array([np.full(count, 2.0), 5.0/(1+(0.02*w)**2)])
    assert ds.relative_difference(X[2:].T, sum(h[q]*X[q][:, None] for q in range(2))) < 1e-7
    for q in range(2):
        density = 2*np.abs(X[q])**2/(samples*fs)/level[q]
        assert np.mean(density) == pytest.approx(1.0, abs=4/np.sqrt(count))
    assert abs(np.mean(X[0]*X[1].conj()/np.sqrt(level[0]*level[1])))*2/(samples*fs) < 4/np.sqrt(count)
    noise = np.diag([0.3, 0.4])
    got = vn.localized_records(h, sources, fs, samples, band, 13, noise_csd_band=noise)
    k = np.concatenate([np.repeat(np.eye(2)[:, None], count, axis=1), np.array(h)], axis=2)
    want = sum(level[q][:, None, None]*k[q][:, :, None]*k[q][:, None].conj() for q in range(2))
    want[:, 2:, 2:] += noise
    assert ds.relative_difference(got['S_aug'], want) < 1e-13
    with pytest.raises(ValueError, match='noise'):
        vn.localized_records(h, sources, fs, samples, band, 13)


# ---------------------------------------------------------------------------- bubbles

FS, N, FBAND = 100.0, 2**14, (0.5, 25.0)


def band_bins():
    f = np.arange(N//2+1)*FS/N
    return f[(f >= FBAND[0]) & (f <= FBAND[1])]


def in_band(x):
    f = np.arange(N//2+1)*FS/N
    return np.fft.rfft(x, axis=1)[:, (f >= FBAND[0]) & (f <= FBAND[1])].T


def test_bubble_train_is_a_sum_over_arrivals():
    """Every arrival at t adds a h exp(-i omega t); the density of the record
    is 2 nu E[a^2] |h|^2, one-sided per Hz, within four standard errors."""
    f = band_bins()
    w = 2*np.pi*f
    h = np.stack([1/(1+0.05j*w), np.exp(-0.3j*w)/(1+0.05j*w)], axis=1)   # second 0.3 s later
    got = synthesis.poisson_void_train(h, 60.0, ('uniform', 0.5, 1.5), FS, N, FBAND, 5)
    arrivals = np.exp(-1j*np.outer(w, got['times_s']))@got['amplitudes']
    assert ds.relative_difference(in_band(got['x']), FS*h*arrivals[:, None]) < 1e-11
    want = 2*60.0*(0.25+0.75+2.25)/3*h[:, :, None]*h[:, None].conj()
    assert ds.relative_difference(got['expected_csd'], want) < 1e-13
    ratio = 2*np.abs(in_band(got['x'])[:, 0])**2/(N*FS)/want[:, 0, 0].real
    assert np.mean(ratio) == pytest.approx(1.0, abs=4/np.sqrt(f.size))
    assert np.angle(want[0, 0, 1]) == pytest.approx(0.3*w[0])          # later channel, + omega t


@pytest.mark.parametrize('law', ['plug', 'gamma'])
def test_returning_bubbles_form_clusters(law):
    """A bubble that survives each pass with probability q passes the core K
    times. The density is 2 nu a^2 F^2 E|sum over its passes|^2, summed here
    term by term."""
    q, tl, n = 0.6, 4.0, 5
    pop = vn.synthetic_population([vn.SyntheticBubbleClass(0.3, 0.4, 2.0),
                                   vn.SyntheticBubbleClass(0.5, 0.6, 5.0)],
                                  rate_per_s=40.0, area_cm2=9.0, salt_speed_cm_s=U,
                                  core_length_cm=L, slip='table', form='sphere',
                                  pass_survival_probability=q, loop_time_s=tl, loop_law=law,
                                  loop_stages=n if law == 'gamma' else None)
    f = band_bins()
    w = 2*np.pi*f
    h = np.stack([np.ones((f.size, 1)), 2*np.exp(-0.1j*w)[:, None]])
    want = np.zeros(f.size)
    for (dia, share, slip), hc in zip([(0.3, 0.4, 2.0), (0.5, 0.6, 5.0)], h):
        u = U+slip
        z = w*dia/2/u
        sphere = 3*(np.sin(z)-z*np.cos(z))/z**3
        loop = np.exp(-1j*w*tl) if law == 'plug' else (1+1j*w*tl/n)**(-n)
        step = np.exp(-1j*w*L/u)*loop
        # passes j and j + m both happen with probability q^(j + m)
        pairs = 1/(1-q)*(1+2*np.real(sum((q*step)**m for m in range(1, 90))))
        want += 2*40.0*share*(np.pi*dia**3/6/9.0/u)**2*sphere**2*pairs*np.abs(hc[:, 0])**2
    S = vn.synthetic_bubble_csd(h, pop, w)['S_y'][:, 0, 0].real
    assert ds.relative_difference(S, want) < 1e-9
    got = vn.synthetic_bubble_train(h, pop, FS, N, FBAND, 7)
    ratio = 2*np.abs(in_band(got['x'])[:, 0])**2/(N*FS)/want
    assert np.mean(ratio) == pytest.approx(1.0, abs=5/np.sqrt(f.size))
    assert np.concatenate(got['passes']).mean() == pytest.approx(1/(1-q), rel=0.05)


def test_bubble_class_wave_travels_at_its_own_speed():
    s = system()
    pop = vn.synthetic_population([vn.SyntheticBubbleClass(0.3, 1.0, 6.0)], rate_per_s=1.0,
                                  area_cm2=9.0, salt_speed_cm_s=U, core_length_cm=L, slip='table')
    terms = noise_field.void_terms(s)
    got = vn.slab_synthetic_class_transfers(s, detectors(), terms, pop, W)['H'][0]
    want = np.einsum('fdn,fn->fd', element(s, terms), wave(s.mesh, U+6.0))
    assert ds.relative_difference(got, want) < 1e-9


# ------------------------------------------------------------------ a flow change

SPEED = np.array([12.0, 30.0, 21.0, 18.0])


def core(inlet, geometry='xz', nz=8):
    d = ds.one_group()
    grid = (fv2d.grid_xz if geometry == 'xz' else fv2d.grid_rz)(40.0, L, 4, nz)
    return fv2d.system_2d(grid, SPEED, inlet, d.medium(), d.precursors(), loop_time_s=TAU,
                          return_fraction=BACK, faces_z=('zero_flux', 'zero_flux'), **BAND)


@pytest.mark.parametrize('geometry', ['xz', 'rz'])
@pytest.mark.parametrize('inlet', ['channel', 'mixed'])
@pytest.mark.parametrize('kind', ['none', 'conserved'])
def test_flow_change_forces_the_precursor_balance(geometry, inlet, kind):
    """More speed in a column takes c (C_k - C_(k-1))/dz more precursors out of
    cell k. With one mixed return the outlet shares change as well, and the
    salt that carries this change arrives one loop transit later."""
    s, w = core(inlet, geometry), 1.3
    lam, dz = np.array([0.05, 0.6]), L/8
    area = np.full(4, 10.0) if geometry == 'xz' else np.pi*np.diff(np.linspace(0, 40, 5)**2)
    c = np.array([0.0, 1.0, 1.0, 0.0])
    if kind == 'conserved':
        c = c-(1-c)*(area@c)/(area@(1-c))
    share = SPEED*area/(SPEED@area)
    dshare = (c*area-share*(c@area))/(SPEED@area)
    C, out = s.c0, s.c0[:, :, -1]
    now, later = BACK*np.exp(-lam*TAU), BACK*np.exp(-(lam+1j*w)*TAU)
    enter = now[:, None]*(out if inlet == 'channel' else np.outer(out@share, np.ones(4)))
    before = np.concatenate([enter[:, :, None], C[:, :, :-1]], axis=2)
    want = (-c[None, :, None]*(C-before)/dz).astype(complex)
    if inlet == 'mixed':
        want[:, :, 0] += SPEED/dz*(later*(out@dshare))[:, None]
    source = vn.flow_source('channel', psd=0.1, columns=[1, 2], redistribution=kind)
    if geometry == 'xz':
        got = vn.channel_flow_forcing(s, source, w)
        place = [modal.InCoreDetector('in', modal.transverse_point(15.0), 'point', z_cm=20.0)]
        tf = [vn.channel_flow_transfers(s, place, source, [w], method=m)['h']
              for m in ('adjoint', 'forward')]
        flux = np.linalg.solve(s.block(w).toarray(), got['b'])
        assert tf[0][0, 0] == pytest.approx(s.unpack(flux)[0][0, 1, 3], rel=1e-8)
    else:
        got = vn.rz_flow_forcing(s, source, 0, m_max=0, omega_rad_s=w)
        place = [modal.DiskInCoreDetector('in', 15.0, 30.0, 12.5, 25.0)]
        tf = [vn.rz_flow_transfers(s, place, source, [w], m_max=0, method=m)['h']
              for m in ('adjoint', 'forward')]
    neutrons, salt = s.unpack(got['b' if geometry == 'xz' else 'b_cos'])
    assert ds.relative_difference(salt, want) < 1e-10 and not np.any(neutrons)
    assert ds.relative_difference(tf[0], tf[1]) < 1e-8


def test_flow_change_in_a_round_channel():
    """A section centered on the axis is the inner ring; elsewhere the
    response depends only on the angle between channel and detector."""
    s, w = core('mixed', 'rz'), [0.9]
    ring = vn.flow_source('ring', psd=1.0, columns=[0], redistribution='conserved')
    disk = vn.disk_flow_source('disk', psd=1.0, shape=modal.disk_channel(0.0, 0.0, 10.0),
                               redistribution='conserved')

    def h(source, theta, m_max):
        place = [modal.DiskInCoreDetector('in', 25.0, theta, 12.5, 25.0)]
        return vn.rz_flow_transfers(s, place, source, w, m_max=m_max)['h'][0, 0]

    assert h(disk, 40.0, 3) == pytest.approx(h(ring, 40.0, 0), rel=1e-6)
    side = [vn.disk_flow_source('side', psd=1.0, shape=modal.disk_channel(20.0, t, 5.0),
                                redistribution='none') for t in (0.0, 70.0)]
    a, b, c = h(side[0], 40.0, 5), h(side[1], 110.0, 5), h(side[1], 150.0, 5)
    assert a == pytest.approx(b, rel=1e-8)
    assert abs(a-c) > 1e-3*abs(a)
    first = vn.rz_flow_weights(s, side[0], m_max=1)['cos'][0]
    area = np.pi*np.diff(np.linspace(0, 40, 5)**2)
    assert first@area == pytest.approx(np.pi*25.0, rel=1e-6)


def test_precursor_rows_and_emitter_rows_agree():
    """The first-order emitter rows are the precursor rows of the solver."""
    s = system()
    got = et.emitter_response(s, family(0.4), np.ones(s.n), 2.0, transport='upwind')
    want = transport.precursor_operator(s.mesh, U, 0.4, 2.0, TAU, BACK)
    assert abs(got['operator']-want).max() == 0
