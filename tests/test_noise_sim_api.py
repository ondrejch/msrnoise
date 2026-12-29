"""API of the noise-output front end:
NoiseSystem constructors, Shape factories, Term / Mode / Detector
validation and refusals, amplitude units, the electronics display and unit
records, the spectral-layer builders and refusals, and a transient fission matrix kernel
through spectra.detector_spectra.

Expected values are derived here (cell overlaps, Gaussian and advected
shapes at cell centers, the forcing of each term kind, unit-production
normalization of phi0, E(omega) = gain exp(-i omega delay)/(1 + i omega tau),
S_y = K S_q K^H), not read from the code under test.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from msrnoise import config, flowing, noise_field, noise_sim as ns, spectra
from msrnoise.mesh import slab_1d

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
CASES = ('t1_infinite_medium_1g', 't1_flowing_slab_1g', 't1_flowing_slab_2g',
         't1_loop_delay_1g')
TWO_PI = 2*np.pi


def _case(name):
    return config.load_case(CASE_DIR/f'{name}.yaml')


@pytest.fixture(scope='module')
def systems():
    return {c: ns.system_from_case(_case(c)) for c in CASES}


@pytest.fixture(scope='module')
def seed(systems):
    return systems['t1_infinite_medium_1g']


@pytest.fixture(scope='module')
def flow1(systems):
    return systems['t1_flowing_slab_1g']


@pytest.fixture(scope='module')
def flow2(systems):
    return systems['t1_flowing_slab_2g']


def _rel_absmax(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got-ref).max()/np.abs(ref).max())


def _small_stagnant(n=10, length=10.0):
    """A 10-cell, 10 cm stagnant critical slab (dx = 1 cm) for shape and
    detector geometry checks."""
    med = dict(D=1.0, v=2.2e5, sigma_a=1e-2, nu_sigma_f=1e-2, u=0.0)
    prec = [{'beta': 0.0064, 'lambda': 0.0784}]
    return ns.stagnant_system(slab_1d(length, n), med, prec, verified_band_rad_s=(1e-3, 1e3))


# ------------------------------------------------------------ systems

def test_system_from_case_for_every_shipped_case(systems):
    """system_from_case: kind, groups, cells, loop, the verified band = the
    case's gated grid [min, max], and phi0 in the unit-production
    normalization sum_g integral nu_sigma_f,g phi0_g dx = 1 (1e-12)."""
    expect = {'t1_infinite_medium_1g': ('stagnant', 1, 64, None, (1e-4, 1e3)),
              't1_flowing_slab_1g': ('flowing', 1, 512, 8.0, (0.1, 1e3)),
              't1_flowing_slab_2g': ('flowing', 2, 512, 8.0, (0.1, 1e3)),
              't1_loop_delay_1g': ('flowing', 1, 512, 40.0, (0.1, 1e3))}
    for name, (kind, G, n, loop, band) in expect.items():
        s = systems[name]
        assert (s.kind, s.G, s.n, s.loop_time_s, s.verified_band_rad_s) == (kind, G, n, loop, band)
        assert s.name == name and s.C == 1
        assert s.phi0.shape == (G, n) and np.all(s.phi0 > 0)
        prod = sum(np.sum(s.group_values('nu_sigma_f')[g]*s.phi0[g]*s.mesh.cell_widths)
                   for g in range(G))
        assert prod == pytest.approx(1.0, rel=1e-12, abs=0)
        d = s.describe()
        assert d['kind'] == kind and d['groups'] == G and d['boundary'] == 'reflecting'
        assert 'not watts' in d['phi0_normalization']
        assert d['verified_band_rad_s'] == list(band)
        assert 'no feedback' in d['response']
    assert systems['t1_flowing_slab_1g'].u == 20.0 and systems['t1_infinite_medium_1g'].u == 0.0
    assert systems['t1_flowing_slab_2g'].chi_prompt == [1.0, 0.0]


def test_stagnant_system_flux_and_refusals():
    """stagnant_system: phi0 = 1/(nu_sigma_f L) on every cell; a
    non-critical stagnant medium and a stagnant system with a loop are
    refused."""
    s = _small_stagnant()
    assert s.kind == 'stagnant' and s.G == 1
    np.testing.assert_allclose(s.phi0, np.full((1, 10), 1/(1e-2*10.0)), rtol=1e-15, atol=0)
    assert not s.phi0.flags.writeable
    med = dict(D=1.0, v=2.2e5, sigma_a=1.1e-2, nu_sigma_f=1e-2, u=0.0)
    with pytest.raises(ValueError):
        ns.stagnant_system(slab_1d(10.0, 10), med, [], verified_band_rad_s=(1e-3, 1e3))
    with pytest.raises(ValueError, match='external loop'):
        ns.NoiseSystem('stagnant', s.mesh, s.medium, s.precursors, s.phi0, (1e-3, 1e3),
                       loop_time_s=8.0)


def test_flowing_system_matches_the_static_reference(flow1):
    """flowing_system: the critical sigma_a and phi0 of
    flowing.static_reference_cell_averages (as run_case); a supplied
    sigma_a is used as given."""
    mat = _case('t1_flowing_slab_1g')['material']['config']
    st = flowing.static_reference_cell_averages(mat['medium'], mat['precursors'], 100.0, 8.0,
                                                1.0, flow1.mesh)
    assert flow1.group_values('sigma_a')[0] == st['sigma_a']
    assert np.array_equal(flow1.phi0[0], np.real(np.asarray(st['phi0'])))
    again = ns.flowing_system(flow1.mesh, mat['medium'], mat['precursors'], 8.0, 1.0,
                              verified_band_rad_s=(0.1, 1e3), sigma_a=st['sigma_a'])
    assert np.array_equal(again.phi0, flow1.phi0)
    assert again.return_fraction == 1.0 and again.loop_time_s == 8.0


def test_noise_system_validation(flow1, flow2):
    m = flow1.mesh
    with pytest.raises(ValueError, match='kind'):
        ns.NoiseSystem('static', m, flow1.medium, flow1.precursors, flow1.phi0, (0.1, 1e3))
    with pytest.raises(ValueError, match='u > 0'):
        ns.NoiseSystem('flowing', m, dict(flow1.medium, u=0.0), flow1.precursors,
                       flow1.phi0, (0.1, 1e3))
    with pytest.raises(ValueError, match='real'):
        ns.NoiseSystem('flowing', m, flow1.medium, flow1.precursors, flow1.phi0+0j, (0.1, 1e3))
    with pytest.raises(ValueError, match='shape'):
        ns.NoiseSystem('flowing', m, flow1.medium, flow1.precursors, flow1.phi0[:, :-1],
                       (0.1, 1e3))
    with pytest.raises(ValueError, match='shape'):
        ns.NoiseSystem('flowing', m, flow2.medium, flow2.precursors, flow2.phi0[:1], (0.1, 1e3))
    bad = flow1.phi0.copy()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError):
        ns.NoiseSystem('flowing', m, flow1.medium, flow1.precursors, bad, (0.1, 1e3))
    for band in [(0.0, 1e3), (1e3, 0.1), (np.nan, 1.0), (0.1,), (0.1, np.inf)]:
        with pytest.raises(ValueError):
            ns.NoiseSystem('flowing', m, flow1.medium, flow1.precursors, flow1.phi0, band)
    with pytest.raises(ValueError):
        ns.NoiseSystem('flowing', m, flow1.medium, [{'beta': 1.2, 'lambda': 0.1}],
                       flow1.phi0, (0.1, 1e3))
    one_d = ns.NoiseSystem('flowing', m, flow1.medium, flow1.precursors, flow1.phi0[0],
                           (0.1, 1e3))
    assert one_d.phi0.shape == (1, m.n_cells)
    for c in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            flow1.scaled(c)
    assert np.array_equal(flow1.scaled(2.0).phi0, 2*flow1.phi0)


def test_system_from_case_refuses_a_non_reflecting_geometry():
    case = copy.deepcopy(_case('t1_flowing_slab_1g'))
    case['geometry']['config']['bc'] = 'vacuum'
    with pytest.raises(ValueError, match='reflecting'):
        ns.system_from_case(case)


# ------------------------------------------------------------ shapes

def test_shape_factories_cell_values(flow1):
    """Shapes per cell: uniform ones; window = overlap fraction of each
    cell; gaussian exp(-(x_c - x0)^2/(2 w^2)); advected exp(-i omega x_c/u);
    explicit values as given (real or complex)."""
    s = _small_stagnant()
    assert np.array_equal(ns.uniform().cell_values(s, 1.0), np.ones(10))
    np.testing.assert_allclose(ns.window(2.5, 4.0).cell_values(s, 1.0),
                               [0, 0, 0.5, 1.0, 0, 0, 0, 0, 0, 0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(ns.window(0.25, 0.75).cell_values(s, 1.0),
                               [0.5]+[0]*9, rtol=0, atol=1e-15)
    assert np.array_equal(ns.window(0.0, 10.0).cell_values(s, 1.0), np.ones(10))
    x = s.mesh.cell_centers
    np.testing.assert_allclose(ns.gaussian(3.2, 1.7).cell_values(s, 1.0),
                               np.exp(-(x-3.2)**2/(2*1.7**2)), rtol=1e-15, atol=0)
    v = np.linspace(-1, 1, 10)+0.3j
    assert np.array_equal(ns.explicit(v).cell_values(s, 1.0), v)
    xc = flow1.mesh.cell_centers
    for w in (0.1, 2.0, 300.0):
        got = ns.advected().cell_values(flow1, w)
        np.testing.assert_allclose(got, np.exp(-1j*w*xc/20.0), rtol=1e-12, atol=1e-15)
        # downstream lags: phase(x + dx) - phase(x) = -omega dx/u
        dphase = np.angle(got[1:]/got[:-1])
        np.testing.assert_allclose(dphase, -w*np.diff(xc)/20.0, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match='flowing'):
        ns.advected().cell_values(s, 1.0)
    with pytest.raises(ValueError, match='values'):
        ns.explicit(np.ones(9)).cell_values(s, 1.0)
    with pytest.raises(ValueError, match='window'):
        ns.window(5.0, 10.5).cell_values(s, 1.0)


def test_shape_validation():
    with pytest.raises(ValueError):
        ns.Shape('ramp')
    with pytest.raises(ValueError):
        ns.Shape('uniform', x0_cm=1.0)
    with pytest.raises(ValueError):
        ns.Shape('window', x_lo_cm=1.0)
    with pytest.raises(ValueError):
        ns.Shape('gaussian', x0_cm=1.0, width_cm=1.0, values=np.ones(3))
    for lo, hi in [(3.0, 3.0), (4.0, 3.0), (-1.0, 3.0), (0.0, np.nan)]:
        with pytest.raises(ValueError):
            ns.window(lo, hi)
    for w in (0.0, -1.0, np.inf):
        with pytest.raises(ValueError):
            ns.gaussian(1.0, w)
    with pytest.raises(ValueError):
        ns.gaussian(np.nan, 1.0)
    for bad in (np.array([1.0, np.nan]), np.ones((2, 2)), np.array([])):
        with pytest.raises(ValueError):
            ns.explicit(bad)
    d = ns.window(1.0, 2.0).describe()
    assert d['kind'] == 'window' and d['x_lo_cm'] == 1.0 and d['x_hi_cm'] == 2.0
    assert 'exp(-i omega x/u)' in ns.advected().describe()['definition']
    assert ns.explicit(np.ones(3)+1j).describe()['complex'] is True


# Z1: an explicit shape with
# no nonzero value is a zero-forcing shape, refused at construction. +0.0,
# -0.0 and 0j are zero; no tolerance, so a subnormal entry is nonzero.
ZERO_N = 512
_Z1_ZEROS = [('zeros', np.zeros(ZERO_N)),
             ('complex_zeros', np.zeros(ZERO_N, dtype=complex)),
             ('negative_zeros', np.full(ZERO_N, -0.0)),
             ('complex_negative_zeros', np.full(ZERO_N, complex(-0.0, -0.0))),
             ('one_cell', np.zeros(1)),
             ('int_list', [0]*7)]


@pytest.mark.parametrize('values', [v for _, v in _Z1_ZEROS], ids=[i for i, _ in _Z1_ZEROS])
def test_explicit_shape_of_zeros_is_refused(values):
    """Z1: ns.explicit and the Shape constructor itself raise ValueError
    whose message contains 'explicit shape' and 'zero' (substrings,
    not the whole message)."""
    for build in (lambda: ns.explicit(values), lambda: ns.Shape('explicit', values=values)):
        with pytest.raises(ValueError) as exc:
            build()
        msg = str(exc.value)
        assert 'explicit shape' in msg and 'zero' in msg, msg


def test_explicit_shape_finiteness_check_keeps_precedence():
    """The zero-shape refusal runs after the existing explicit check: an empty, a 2-D or a
    non-finite array that is otherwise zero gets the old message, not the
    zero-forcing one."""
    for bad in (np.array([]), np.zeros((2, 2)), np.array([0.0, np.nan]),
                np.array([0.0, np.inf]), np.array([0.0, complex(np.nan, 0.0)])):
        with pytest.raises(ValueError) as exc:
            ns.explicit(bad)
        msg = str(exc.value)
        assert msg == 'explicit shape: one finite value per cell', msg


def _one_subnormal():
    v = np.zeros(ZERO_N)
    v[137] = 5e-324                       # the smallest subnormal double
    return v


_Z1_ACCEPTED = [('one_subnormal', _one_subnormal()),
                ('imaginary_only', np.zeros(ZERO_N) + 1e-3j),
                ('complex_real_only', np.ones(ZERO_N) + 0j),
                ('one_negative_entry', np.r_[np.zeros(ZERO_N-1), -2.5]),
                ('all_subnormal_1e-310', np.full(ZERO_N, 1.0e-310))]


@pytest.mark.parametrize('values', [v for _, v in _Z1_ACCEPTED],
                         ids=[i for i, _ in _Z1_ACCEPTED])
def test_explicit_shape_with_any_nonzero_value_is_accepted(values, flow1):
    """Z1 has no tolerance: one 5e-324 among zeros, a purely imaginary
    1e-3j array, a complex array with zero imaginary parts, one negative
    entry and 512 subnormals 1e-310 are accepted, and their cell values on
    the 512-cell flowing slab are the given values bit for bit."""
    s = ns.explicit(values)
    v = np.asarray(values)
    got = s.cell_values(flow1, 1.0)
    assert got.dtype == (complex if np.iscomplexobj(v) else float)
    assert np.array_equal(got, v) and np.array_equal(np.signbit(got.real), np.signbit(v.real))
    assert np.count_nonzero(got) == np.count_nonzero(v) > 0


# ------------------------------------------------------------ terms and modes

def test_term_forcing_by_kind_and_unit(seed, flow2):
    """Forcing per unit amplitude, built here: absorption -c delta shape
    phi0 (delta = sigma_a for 'relative', 1 for '1/cm'); fission
    chi_p (1 - beta) delta shape phi0 on the neutron rows and beta delta
    shape phi0 on the precursor row; source c shape (no precursor part)."""
    phi = seed.phi0[0]
    sa = seed.medium['sigma_a']
    nsf = seed.medium['nu_sigma_f']
    beta = seed.precursors[0]['beta']
    shp = ns.gaussian(40.0, 9.0)
    g = shp.cell_values(seed, 1.0)
    b, c = ns.Term('absorption', shp, coefficient=-2.5).forcing(seed, 1.0)
    np.testing.assert_allclose(b[0], 2.5*sa*g*phi, rtol=1e-15, atol=0)
    assert c is None
    b, _ = ns.Term('absorption', shp, unit='1/cm').forcing(seed, 1.0)
    np.testing.assert_allclose(b[0], -g*phi, rtol=1e-15, atol=0)
    b, c = ns.Term('fission', shp, coefficient=0.5).forcing(seed, 1.0)
    np.testing.assert_allclose(b[0], 0.5*(1-beta)*nsf*g*phi, rtol=1e-14, atol=0)
    np.testing.assert_allclose(c[0], 0.5*beta*nsf*g*phi, rtol=1e-14, atol=0)
    b, c = ns.Term('fission', shp, unit='1/cm').forcing(seed, 1.0)
    np.testing.assert_allclose(b[0], (1-beta)*g*phi, rtol=1e-14, atol=0)
    b, c = ns.Term('source', shp, coefficient=3.0).forcing(seed, 1.0)
    np.testing.assert_allclose(b[0], 3.0*g, rtol=1e-15, atol=0)
    assert c is None
    # 2-G: weights per group; the source emits in the weighted groups
    b, _ = ns.Term('source', ns.uniform(), groups=(0.0, 2.0)).forcing(flow2, 1.0)
    assert np.all(b[0] == 0) and np.allclose(b[1], 2.0, rtol=1e-15, atol=0)
    sa2 = flow2.group_values('sigma_a')
    b, _ = ns.Term('absorption', ns.uniform(), groups=(1.0, 0.5)).forcing(flow2, 1.0)
    np.testing.assert_allclose(b, -np.array([1.0, 0.5])[:, None]*sa2[:, None]*flow2.phi0,
                               rtol=1e-15, atol=0)


def test_amplitude_units_relative_vs_absolute(flow2):
    """K of a relative mode = sigma_a,g (nu_sigma_f,h) x K of the same mode
    in 1/cm (1e-14); the coefficient scales K linearly; unit strings."""
    omega = np.geomspace(0.1, 1e3, 5)
    sa = flow2.group_values('sigma_a')
    nsf = flow2.group_values('nu_sigma_f')
    modes = [ns.absorption_mode('ar', groups=1), ns.absorption_mode('aa', groups=1, unit='1/cm'),
             ns.fission_mode('fr', groups=0), ns.fission_mode('fa', groups=0, unit='1/cm'),
             ns.absorption_mode('a3', groups=1, coefficient=-3.0)]
    res = ns.kernel(flow2, modes, [ns.Detector('t', groups=1)], omega)
    k = res['K'][:, 0]
    assert _rel_absmax(k[:, 0], sa[1]*k[:, 1]) <= 1e-14
    assert _rel_absmax(k[:, 2], nsf[0]*k[:, 3]) <= 1e-14
    assert _rel_absmax(k[:, 4], -3.0*k[:, 0]) <= 1e-14
    assert [m['amplitude_unit'] for m in res['modes']] == ['relative', '1/cm', 'relative',
                                                           '1/cm', 'relative']
    assert 'dimensionless' in res['modes'][0]['amplitude_unit_text']
    assert 'per unit mode amplitude' in res['units'][0][0]
    assert 'delta X/X' in res['units'][0][0] and 'delta X in 1/cm' in res['units'][0][1]
    src = ns.source_mode('s')
    assert src.unit == 'n/(cm^3 s)'


def test_term_validation(seed, flow2):
    for kw in (dict(kind='heat'), dict(kind='absorption', shape=np.ones(3)),
               dict(kind='absorption', unit='n/(cm^3 s)'), dict(kind='source', unit='relative'),
               dict(kind='fission', unit='barn'), dict(kind='absorption', coefficient=0.0),
               dict(kind='absorption', coefficient=np.nan), dict(kind='absorption', coefficient=1j),
               dict(kind='absorption', groups=True), dict(kind='absorption', groups='fast'),
               dict(kind='absorption', groups=(0.0, 0.0)),
               dict(kind='absorption', groups=(1.0, np.nan)), dict(kind='absorption', groups=())):
        with pytest.raises(ValueError):
            ns.Term(**kw)
    with pytest.raises(ValueError, match='out of range'):
        ns.Term('absorption', groups=1).forcing(seed, 1.0)
    with pytest.raises(ValueError, match='one finite value per group'):
        ns.Term('absorption', groups=(1.0, 1.0, 1.0)).forcing(flow2, 1.0)
    with pytest.raises(ValueError, match='one finite value per group'):
        ns.Term('absorption', groups=(1.0, 1.0)).forcing(seed, 1.0)


def test_relative_amplitude_of_a_zero_cross_section_is_refused(flow2):
    """A relative amplitude needs X != 0 in the perturbed group: a group
    without fission (or absorption) refuses 'relative' and accepts 1/cm."""
    med = dict(flow2.medium, nu_sigma_f=[0.0, flow2.medium['nu_sigma_f'][1]])
    s = ns.NoiseSystem('flowing', flow2.mesh, med, flow2.precursors, flow2.phi0, (0.1, 1e3))
    with pytest.raises(ValueError, match='relative'):
        ns.fission_mode('f', groups=0).forcing(s, 1.0)
    b, _ = ns.fission_mode('f', groups=0, unit='1/cm').forcing(s, 1.0)
    assert np.all(np.isfinite(b))
    med = dict(flow2.medium, sigma_a=[0.0, flow2.group_values('sigma_a')[1]])
    s = ns.NoiseSystem('flowing', flow2.mesh, med, flow2.precursors, flow2.phi0, (0.1, 1e3))
    with pytest.raises(ValueError, match='relative'):
        ns.absorption_mode('a', groups=0).forcing(s, 1.0)


def test_mode_validation_and_combination(seed):
    with pytest.raises(ValueError):
        ns.Mode('', (ns.Term('absorption'),))
    with pytest.raises(ValueError):
        ns.Mode('m', ())
    with pytest.raises(ValueError):
        ns.Mode('m', (ns.uniform(),))
    with pytest.raises(ValueError, match='one\\s+amplitude unit|one amplitude unit'):
        ns.Mode('m', (ns.Term('absorption'), ns.Term('absorption', unit='1/cm')))
    with pytest.raises(ValueError):
        ns.combined_mode('m', ns.absorption_mode('a'), ns.source_mode('s'))
    a = ns.absorption_mode('a', ns.window(10.0, 20.0))
    f = ns.fission_mode('f', ns.gaussian(50.0, 5.0))
    both = ns.combined_mode('af', a, f.terms[0])
    assert len(both.terms) == 2 and both.unit == 'relative'
    bn, bc = both.forcing(seed, 0.5)
    an, _ = a.forcing(seed, 0.5)
    fn, fc = f.forcing(seed, 0.5)
    np.testing.assert_allclose(bn, an+fn, rtol=1e-15, atol=0)
    np.testing.assert_allclose(bc, fc, rtol=1e-15, atol=0)
    omega = np.geomspace(1e-3, 1e2, 5)
    k = ns.kernel(seed, [a, f, both], [ns.Detector('u'), ns.Detector('p', 'point', x_cm=12.0)],
                  omega)['K']
    assert _rel_absmax(k[:, :, 2], k[:, :, 0]+k[:, :, 1]) <= 1e-12
    d = both.describe()
    assert d['name'] == 'af' and [t['kind'] for t in d['terms']] == ['absorption', 'fission']
    assert both.advected is False and d['advected'] is False
    late = ns.combined_mode('late', a, ns.absorption_mode('x', ns.advected()))
    assert late.advected is True and late.describe()['advected'] is True
    assert ns.source_mode('s', ns.advected()).advected is True
    assert d['terms'][0]['perturbed'] == 'sigma_a' and d['terms'][1]['perturbed'] == 'nu_sigma_f'


# ------------------------------------------------------------ detectors

def test_detector_functionals_and_steady_values():
    """uniform = volume average; window = sum phi overlap / sum overlap;
    point = the cell containing x (left <= x < right, x = L the last cell);
    the window [0, L] is the uniform detector bit for bit."""
    s = _small_stagnant()
    data = np.arange(10.0)[None, :]+1.0
    w = ns.Detector('w', 'window', 2.5, 4.0)
    assert w.apply(s, data) == pytest.approx((0.5*3.0+1.0*4.0)/1.5, rel=1e-15)
    assert ns.Detector('u').apply(s, data) == pytest.approx(5.5, rel=1e-15)
    full = ns.Detector('f', 'window', 0.0, 10.0)
    rng = np.random.default_rng(7)
    field = rng.normal(size=(1, 10))+1j*rng.normal(size=(1, 10))
    assert full.apply(s, field) == ns.Detector('u').apply(s, field)
    for x, cell in [(0.0, 0), (2.999, 2), (3.0, 3), (9.5, 9), (10.0, 9)]:
        p = ns.Detector('p', 'point', x_cm=x)
        assert p.cell(s.mesh) == cell
        assert p.apply(s, data) == data[0, cell]
    with pytest.raises(ValueError):
        ns.Detector('p', 'point', x_cm=10.5).cell(s.mesh)
    with pytest.raises(ValueError):
        ns.Detector('w', 'window', 5.0, 11.0).apply(s, data)
    assert ns.Detector('u').steady(s) == pytest.approx(1/(1e-2*10.0), rel=1e-15)
    own = ns.Detector('o', 'window', 2.5, 4.0, normalization='own')
    assert own.apply(s, data) == pytest.approx(w.apply(s, data)/(1/(1e-2*10.0)), rel=1e-15)


NON_DYADIC = [(100.0, 11), (100.0, 7), (1.0, 3), (37.3, 13), (0.9, 9)]


@pytest.mark.parametrize('length,n', NON_DYADIC+[(100.0, 512), (100.0, 64)])
def test_point_detector_on_interior_faces(length, n):
    """A point typed on an interior face belongs to the cell
    on its right on any mesh, for every spelling of the face (k L/n,
    k (L/n), (k/n) L, the decimal to 17, 15 or 13 significant digits, one
    ulp either side): all within 1e-12 L of the face. A point 1e-9 L off a
    face is in the cell it lies in; x = 0 and x = L the end cells."""
    m = slab_1d(length, n)
    cell = lambda x: ns.Detector('p', 'point', x_cm=float(x)).cell(m)
    for k in range(1, n):
        face = k*length/n
        spellings = [k*length/n, k*(length/n), (k/n)*length]
        spellings += [float(f'{face:.{d}g}') for d in (17, 15, 13)]
        spellings += [np.nextafter(face, -np.inf), np.nextafter(face, np.inf)]
        for x in spellings:
            assert abs(x-face) <= 1e-12*length
            assert cell(x) == k, (k, x)
        assert cell(face-1e-9*length) == k-1
        assert cell(face+1e-9*length) == k
        assert cell(face-0.4e-12*length) == k
    assert cell(0.0) == 0 and cell(length) == n-1
    for i, xc in enumerate(m.cell_centers):
        assert cell(xc) == i
    if (length, n) == (100.0, 11):
        assert cell(300/11) == 3


@pytest.mark.parametrize('length,n', NON_DYADIC)
def test_window_over_the_whole_slab_is_uniform_bit_for_bit_on_non_dyadic_meshes(length, n):
    """The window [0, L] detector equals the uniform detector bit for bit, and
    the window shape [0, L] is all ones, also on meshes whose cell edges are
    not dyadic (the contained-cell branch gives each cell its exact width); a
    window typed on interior faces has unit fractions inside and at most
    roundoff outside."""
    med = dict(D=1.0, v=2.2e5, sigma_a=1e-2, nu_sigma_f=1e-2, u=0.0)
    s = ns.stagnant_system(slab_1d(length, n), med, [{'beta': 0.0064, 'lambda': 0.0784}],
                           verified_band_rad_s=(1e-3, 1e3))
    rng = np.random.default_rng(n)
    for _ in range(5):
        field = rng.normal(size=(1, n))+1j*rng.normal(size=(1, n))
        assert ns.Detector('w', 'window', 0.0, length).apply(s, field) == \
            ns.Detector('u').apply(s, field)
    assert np.array_equal(ns.window(0.0, length).cell_values(s, 1.0), np.ones(n))
    lo, hi = 1*length/n, (n-1)*length/n
    frac = ns.window(lo, hi).cell_values(s, 1.0)
    assert np.array_equal(frac[1:n-1], np.ones(n-2))
    assert abs(frac[0]) <= 1e-12 and abs(frac[-1]) <= 1e-12


def test_detector_validation(flow2, seed):
    for kw in (dict(name=''), dict(name='d', kind='excore'), dict(name='d', kind='window'),
               dict(name='d', kind='window', x_lo_cm=1.0), dict(name='d', kind='point'),
               dict(name='d', kind='uniform', x_cm=1.0),
               dict(name='d', kind='window', x_lo_cm=3.0, x_hi_cm=3.0),
               dict(name='d', kind='window', x_lo_cm=-1.0, x_hi_cm=3.0),
               dict(name='d', kind='point', x_cm=-0.5), dict(name='d', kind='point', x_cm=np.nan),
               dict(name='d', normalization='relative'), dict(name='d', groups=False),
               dict(name='d', groups=(0.0, 0.0)),
               dict(name='d', electronics={}), dict(name='d', electronics={'gain': 1.0, 'pole': 1}),
               dict(name='d', electronics={'time_constant_s': -1.0}),
               dict(name='d', electronics={'delay_s': -1e-3}),
               dict(name='d', electronics={'gain': np.nan}), dict(name='d', electronics=[1.0])):
        with pytest.raises(ValueError):
            ns.Detector(**kw)
    m = [ns.absorption_mode('a')]
    with pytest.raises(ValueError, match='required'):
        ns.kernel(flow2, m, [ns.Detector('d')], [1.0])
    with pytest.raises(ValueError, match='out of range'):
        ns.kernel(flow2, m, [ns.Detector('d', groups=2)], [1.0])
    with pytest.raises(ValueError, match='not positive'):
        ns.kernel(seed, m, [ns.Detector('d', groups=(-1.0,), normalization='own')], [1.0])
    neg = ns.kernel(seed, m, [ns.Detector('d', groups=(-1.0,))], [1.0])
    pos = ns.kernel(seed, m, [ns.Detector('d')], [1.0])
    assert neg['K'][0, 0, 0] == -pos['K'][0, 0, 0]
    with pytest.raises(ValueError, match='omega'):
        ns.Detector('e', electronics={'gain': 2.0}).apply(seed, seed.phi0)


def test_electronics_factor_and_records(seed):
    """E(omega) = gain exp(-i omega delay)/(1 + i omega tau) only when
    stated (1 otherwise); the detector records its electronics in its
    display name, unit and description."""
    el = dict(gain=2.0, time_constant_s=0.05, delay_s=0.01)
    d = ns.Detector('det', 'window', 10.0, 30.0, electronics=el)
    w = np.geomspace(1e-2, 1e3, 9)
    np.testing.assert_allclose(d.electronics_factor(w),
                               2.0*np.exp(-1j*w*0.01)/(1+1j*w*0.05), rtol=1e-15, atol=0)
    bare = ns.Detector('bare')
    assert np.array_equal(bare.electronics_factor(w), np.ones(9, dtype=complex))
    assert bare.display_name == 'bare' and d.display_name == 'det+electronics'
    assert 'electronics' not in bare.unit()
    u = d.unit()
    assert 'electronics_response(' in u and 'gain=2' in u and 'time_constant_s=0.05' in u \
        and 'delay_s=0.01' in u
    assert 'not watts' in u
    own = ns.Detector('o', normalization='own', electronics={'gain': 3.0})
    assert own.unit().startswith('delta y / y0') and 'gain=3' in own.unit()
    desc = d.describe(seed)
    assert desc['electronics'] == el and desc['display_name'] == 'det+electronics'
    assert 'ideal in-core' in desc['model']
    assert desc['group_weights'] == [1.0]
    assert desc['y0'] == pytest.approx(1.0, rel=1e-14)
    assert bare.describe()['electronics'] is None
    pd = ns.Detector('p', 'point', x_cm=50.0).describe(seed)
    assert pd['cell'] == 32
    res = ns.kernel(seed, [ns.absorption_mode('a')], [bare, d], w)
    assert [x['display_name'] for x in res['detectors']] == ['bare', 'det+electronics']
    assert 'electronics_response(' in res['units'][1][0]
    assert 'electronics_response(' not in res['units'][0][0]


# ------------------------------------------------------------ kernel record

def test_kernel_record_and_refusals(flow1):
    omega = np.geomspace(0.1, 1e3, 4)
    a = ns.absorption_mode('a')
    res = ns.kernel(flow1, [a, ns.source_mode('s')], [ns.Detector('u'), ns.Detector(
        'p', 'point', x_cm=10.0)], omega)
    assert res['K'].shape == (4, 2, 2) and res['K'].dtype == complex
    assert res['backward_error'].shape == (4, 2) and res['backward_error'].max() <= 1e-10
    np.testing.assert_allclose(res['f_hz'], omega/TWO_PI, rtol=1e-15, atol=0)
    assert 'K[f, detector, mode]' in res['orientation'] and 'omega_rad_s' in res['orientation']
    assert res['conventions'] == spectra.conventions()
    assert res['verified_band_rad_s'] == (0.1, 1e3)
    assert len(res['units']) == 2 and len(res['units'][0]) == 2
    assert res['y0'].shape == (2,)
    assert res['system']['kind'] == 'flowing'
    r = ns.mode_responses(flow1, [a], 1.0)
    assert r['delta_phi'].shape == (1, 1, 512) and r['delta_c'].shape == (1, 1, 512)
    np.testing.assert_allclose(r['forcing_n'][0, 0], -flow1.group_values('sigma_a')[0]
                               * flow1.phi0[0], rtol=1e-15, atol=0)
    for modes in ([], [a, a], [ns.uniform()]):
        with pytest.raises(ValueError):
            ns.kernel(flow1, modes, [ns.Detector('u')], omega)
    for dets in ([], [ns.Detector('u'), ns.Detector('u')], ['u']):
        with pytest.raises(ValueError):
            ns.kernel(flow1, [a], dets, omega)
    with pytest.raises(ValueError):
        ns.kernel(flow1, [a], [ns.Detector('u')], np.ones((2, 2)))
    with pytest.raises(ValueError):
        ns.kernel(flow1, [a], [ns.Detector('u')], [1.0+1j])


def test_library_kernel_of_a_zero_forcing_mode_is_zero_without_an_error(flow1):
    """The default: the zero-forcing refusal is
    run_noise's only. The library still solves R2's mode (two uniform
    relative absorption terms, coefficients 1.0 and -1.0, which cancel
    exactly) and R3's (a gaussian at 200 cm, width 1 cm, exactly 0.0 at
    every cell center of the 100 cm slab) on the specified grid and
    detectors: no error, K == 0 exactly, and the forcing exactly zero."""
    omega = np.geomspace(1.0e-2, 1.0e+3, 11)
    x = (np.arange(512) + 0.5)*(100.0/512)
    assert np.all(np.exp(-((x - 200.0)/1.0)**2/2) == 0.0)     # R3's shape, built here
    r2 = ns.Mode('Z', (ns.Term('absorption', ns.uniform(), 0, 'relative', 1.0),
                       ns.Term('absorption', ns.uniform(), 0, 'relative', -1.0)))
    r3 = ns.absorption_mode('Z3', ns.gaussian(2.0e+2, 1.0))
    dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0, normalization='own'),
            ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                        normalization='own')]
    res = ns.kernel(flow1, [r2, r3], dets, omega)
    assert res['K'].shape == (11, 2, 2) and not np.any(res['K'])
    for w in omega:
        for m in (r2, r3):
            b_n, b_c = m.forcing(flow1, float(w))
            assert b_c is None and b_n.shape == (1, 512) and not np.any(b_n)
    r = ns.mode_responses(flow1, [r2, r3], 1.0)
    assert not np.any(r['delta_phi'])


# ------------------------------------------------------------ spectral layer

def test_spectra_builders_and_refusals():
    f = np.array([0.1, 1.0, 10.0])
    w = spectra.white_csd(f, [1.0, 2.0])
    assert w.shape == (3, 2, 2) and np.array_equal(w[:, 0, 1], np.zeros(3))
    m = np.array([[2.0, 0.5j], [-0.5j, 1.0]])
    np.testing.assert_allclose(spectra.white_csd(f, m), np.broadcast_to(m, (3, 2, 2)),
                               rtol=1e-15, atol=0)
    lp = spectra.lowpass_csd(f, 4.0, 1.0)
    np.testing.assert_allclose(lp[:, 0, 0].real, 4.0/(1+f**2), rtol=1e-15, atol=0)
    assert spectra.explicit_csd(f, [1.0, 2.0, 3.0]).shape == (3, 1, 1)
    noise = spectra.white_detector_noise(f, [1e-3, 0.0])
    assert noise.shape == (3, 2, 2) and noise[0, 1, 1] == 0
    bad = [lambda: spectra.white_csd(f, -1.0), lambda: spectra.white_csd(f, 1.0+1j),
           lambda: spectra.white_csd(f, [1.0, np.nan]),
           lambda: spectra.white_csd(f, np.array([[1.0, 1.0], [0.0, 1.0]])),
           lambda: spectra.white_csd(f, np.array([[1.0, 2.0], [2.0, 1.0]])),
           lambda: spectra.white_csd(f, np.ones((2, 3))),
           lambda: spectra.white_csd(f, 1.0, per='Hz^2'),
           lambda: spectra.white_csd(f, 1.0, sides='both'),
           lambda: spectra.lowpass_csd(f, 1.0, 0.0), lambda: spectra.lowpass_csd(f, 1.0, np.nan),
           lambda: spectra.explicit_csd(f, np.ones(2)),
           lambda: spectra.explicit_csd(f, np.ones((3, 2, 3))),
           lambda: spectra.explicit_csd(f, -np.ones(3)),
           lambda: spectra.white_detector_noise(f, np.ones((2, 2))),
           lambda: spectra.frequency_axes(np.ones((2, 2))),
           lambda: spectra.frequency_axes([1.0+0j]),
           lambda: spectra.check_csd(np.ones((2, 2))),
           lambda: spectra.check_csd(np.full((1, 1, 1), np.inf)),
           lambda: spectra.apsd(np.ones((2, 2, 3)))]
    for b in bad:
        with pytest.raises(ValueError):
            b()


def test_apsd_coherence_phase_helpers():
    s = np.zeros((2, 3, 3), dtype=complex)
    s[:, 0, 0], s[:, 1, 1] = 4.0, 1.0
    s[:, 0, 1] = 1.0*np.exp(1j*np.array([0.3, np.pi]))
    s[:, 1, 0] = np.conj(s[:, 0, 1])
    np.testing.assert_array_equal(spectra.apsd(s), [[4.0, 1.0, 0.0]]*2)
    c = spectra.coherence(s)
    np.testing.assert_allclose(c[:, 0, 1], 0.25, rtol=1e-15)
    assert np.all(np.isnan(c[:, 2, :])) and np.all(np.isnan(c[:, :, 2]))
    ph = spectra.phase(s)
    np.testing.assert_allclose(ph[:, 0, 1], [0.3, np.pi], rtol=1e-15)
    assert np.all(ph <= np.pi) and np.all(ph >= -np.pi)
    # a zero kernel row gives an undefined coherence unless detector noise is added
    k = np.zeros((2, 2, 1), dtype=complex)
    k[:, 0, 0] = [1.0, 2.0]
    omega = np.array([1.0, 2.0])
    out = spectra.detector_spectra(k, omega, spectra.white_csd(omega/TWO_PI, 1.0))
    assert np.all(np.isnan(out['coherence'][:, 0, 1])) and out['detector_noise'] is False
    assert np.array_equal(out['S_e'], np.zeros((2, 2, 2)))
    out = spectra.detector_spectra(k, omega, spectra.white_csd(omega/TWO_PI, 1.0),
                                   spectra.white_detector_noise(omega/TWO_PI, [0.0, 1.0]))
    np.testing.assert_allclose(out['coherence'][:, 0, 1], 0.0, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        spectra.detector_spectra(k, omega[:1], spectra.white_csd(omega/TWO_PI, 1.0))
    with pytest.raises(ValueError):
        spectra.detector_spectra(k[0], omega, spectra.white_csd(omega/TWO_PI, 1.0))
    with pytest.raises(ValueError):
        spectra.detector_spectra(k, omega, spectra.white_csd(omega/TWO_PI, [1.0, 1.0]))


def test_phase_range_on_the_negative_real_axis():
    """arg S_ij is np.angle, range [-pi, pi]: on the
    negative real axis +pi or -pi by the sign of the zero imaginary part;
    the Hermitian partner of an entry at +pi is -pi. The documented range
    says [-pi, pi]."""
    s = np.array([[[1.0, complex(-1.0, 0.0)], [complex(-1.0, -0.0), 1.0]]])
    ph = spectra.phase(s)
    assert ph[0, 0, 1] == np.pi and ph[0, 1, 0] == -np.pi
    herm = np.array([[[1.0, -1.0+0j], [0.0, 1.0]]])
    herm[0, 1, 0] = np.conj(herm[0, 0, 1])
    assert spectra.phase(herm)[0, 1, 0] == -np.pi
    assert '[-pi, pi]' in spectra.conventions()['phase']
    assert '[-pi, pi]' in spectra.phase.__doc__
    assert '(-pi, pi]' not in spectra.conventions()['phase']


def test_csd_checks_use_the_documented_1e_12_tolerance():
    """check_csd (and the builders that use it) holds Hermitian symmetry and
    positive semidefiniteness to rtol 1e-12, atol 1e-12 max|S|: a defect of
    1e-14 relative passes, one of 1e-9 is refused."""
    f = np.array([1.0])
    a = np.array([[2.0, 0.5+0.1j], [0.5-0.1j, 1.0]])
    for defect, ok in ((2e-14, True), (2e-9, False)):
        b = a.copy()
        b[0, 1] += defect
        calls = [lambda: spectra.check_csd(b[None]), lambda: spectra.explicit_csd(f, b[None]),
                 lambda: spectra.white_csd(f, b), lambda: spectra.lowpass_csd(f, b, 1.0)]
        for call in calls:
            if ok:
                call()
            else:
                with pytest.raises(ValueError, match='Hermitian'):
                    call()
    v = np.array([1.0, 1j])/np.sqrt(2.0)
    rank1 = 2.0*np.outer(v, v.conj())             # eigenvalues 2, 0
    for shift, ok in ((2e-14, True), (2e-9, False)):
        b = rank1-shift*np.eye(2)
        if ok:
            spectra.check_csd(b[None])
            spectra.white_csd(f, b)
        else:
            with pytest.raises(ValueError, match='positive semidefinite'):
                spectra.check_csd(b[None])
            with pytest.raises(ValueError, match='positive semidefinite'):
                spectra.white_csd(f, b)
    # the detector-spectra output check: S_y = K S_q K^H + S_e within it
    k = np.ones((1, 2, 2), dtype=complex)
    out = spectra.detector_spectra(k, 2*np.pi*f, spectra.white_csd(f, a))
    assert np.abs(out['S_y'][0]-out['S_y'][0].conj().T).max() <= 1e-12*np.abs(out['S_y']).max()


def test_band_variance_helper():
    f = np.geomspace(1.0, 100.0, 201)
    s = np.full(f.size, 2.0)
    # f-trapezoid: exact for a constant density; ln f trapezoid of f S:
    # Euler-Maclaurin (d^2/12)(F'(b) - F'(a))/I = d^2/12 for F = 2 f
    bv = spectra.band_variance(f, s, rule='trapezoid_f')
    assert bv['variance'] == pytest.approx(2.0*99.0, rel=1e-12)
    assert bv['convention'].startswith('one-sided per Hz')
    d = np.log(f[1]/f[0])
    lnf = spectra.band_variance(f, s)['variance']/(2.0*99.0)-1
    assert lnf == pytest.approx(d**2/12, rel=1e-3)
    csd = np.broadcast_to(np.array([[2.0, 1j], [-1j, 1.0]]), (f.size, 2, 2))
    cv = spectra.band_variance(f, csd, rule='trapezoid_f')['variance']
    assert cv.shape == (2, 2)
    np.testing.assert_allclose(cv, 99.0*np.array([[2.0, 1j], [-1j, 1.0]]), rtol=1e-12)
    part = spectra.band_variance(f, s, band_hz=(10.0, 50.0), rule='trapezoid_f')
    assert part['f_lo_hz'] >= 10.0 and part['f_hi_hz'] <= 50.0
    assert part['variance'] == pytest.approx(2.0*(part['f_hi_hz']-part['f_lo_hz']), rel=1e-12)
    bad = [dict(f_hz=f[::-1], density=s), dict(f_hz=f, density=s[:-1]),
           dict(f_hz=f, density=np.where(f > 50, np.nan, s)), dict(f_hz=f, density=s, rule='simpson'),
           dict(f_hz=f, density=s, below_band='ignore'),
           dict(f_hz=f, density=s, band_hz=(10.0, 10.0)), dict(f_hz=f, density=s, band_hz=(50.0, 10.0)),
           dict(f_hz=f, density=s, verified_min_hz=0.0),
           dict(f_hz=f, density=s, verified_min_hz=np.nan), dict(f_hz=f[:1], density=s[:1]),
           dict(f_hz=-f, density=s)]
    for kw in bad:
        with pytest.raises(ValueError):
            spectra.band_variance(**kw)


def test_conventions_record():
    c = spectra.conventions()
    assert c['harmonic'] == 'exp(+i omega t)'
    assert c['kernel_orientation'] == '[f, detector, mode]'
    assert c['frequency_axes']['f_hz'] == 'Hz' and c['frequency_axes']['omega_rad_s'] == 'rad/s'
    assert 'variance = integral_0^inf S(f) df' in c['variance']
    assert c['propagation'] == 'S_y = K S_q K^H + S_e'
    assert 'arg S_12 = omega (t2 - t1)' in c['phase']


def test_propagate_csd_unchanged_contract():
    """propagate_csd (imported by the transient fission matrix code) keeps S_y = K S_q K^H + S_e and its
    refusals."""
    rng = np.random.default_rng(3)
    k = rng.normal(size=(4, 3, 2))+1j*rng.normal(size=(4, 3, 2))
    q = np.broadcast_to(np.array([[1.0, 0.2j], [-0.2j, 0.5]]), (4, 2, 2))
    e = np.broadcast_to(np.diag([0.1, 0.0, 0.3]).astype(complex), (4, 3, 3))
    want = np.einsum('fim,fmn,fjn->fij', k, q, np.conj(k))+e
    np.testing.assert_allclose(spectra.propagate_csd(k, q, e), want, rtol=1e-13, atol=1e-15)
    with pytest.raises(ValueError):
        spectra.propagate_csd(k, q[:, :1, :1])
    with pytest.raises(ValueError):
        spectra.propagate_csd(k, -q)


# ------------------------------------------------------------ transient fission matrix kernel

def test_tfm_c_kernel_through_detector_spectra():
    """A transient fission matrix kernel K[omega, detector, mode] (the manufactured exact-kernel
    TFM of a small stagnant 1-G slab) passes through detector_spectra as a
    plain array: S_y = K S_q K^H (computed here), Hermitian PSD, f_hz =
    omega/(2 pi), and an electronics detector's APSD ratio is
    g^2/(1 + omega^2 tau^2)."""
    from msrnoise import tfm
    from msrnoise.tfm import manufactured as mf
    med = dict(D=1.0, v=2.2e5, sigma_a=1e-2, nu_sigma_f=1e-2, u=0.0)
    prec = [{'beta': 0.0064, 'lambda': 0.0784}]
    model = mf.ManufacturedTFM(slab_1d(100.0, 8), med, prec)
    omega = np.geomspace(1e-2, 1e3, 7)
    el = dict(gain=2.0, time_constant_s=0.01)
    dets = [tfm.Detector('births'), tfm.Detector('births', electronics=el),
            tfm.Detector('production', normalize='own')]
    modes = [tfm.ProductionScalingMode(), tfm.SourceMode()]
    r = tfm.solve(model.operator('pooled', 'exact'), omega, modes, dets)
    assert r.K.shape == (7, 3, 2)
    f = omega/TWO_PI
    s_q = spectra.white_csd(f, [1.0, 0.25])
    out = spectra.detector_spectra(r.K, r.omega, s_q)
    want = np.einsum('fim,fmn,fjn->fij', r.K, s_q, np.conj(r.K))
    for k in range(omega.size):
        a = out['S_y'][k]
        assert _rel_absmax(a, want[k]) <= 1e-13
        assert np.abs(a-a.conj().T).max() <= 1e-12*np.abs(a).max()
        assert np.linalg.eigvalsh(a).min() >= -1e-12*np.abs(a).max()
    np.testing.assert_allclose(out['f_hz'], f, rtol=1e-15, atol=0)
    ratio = out['apsd'][:, 1]/out['apsd'][:, 0]
    np.testing.assert_allclose(ratio, 4.0/(1+(omega*0.01)**2), rtol=1e-13, atol=0)
    assert np.nanmax(out['coherence']) <= 1+1e-12


# ---- a bool is no frequency, corner or band edge

def _bool_forms(good, at, flag=True):
    """The list ``good`` with element ``at`` a bool, in each container, and an
    all-bool array."""
    lst = list(good)
    lst[at] = flag
    obj = np.empty(len(lst), dtype=object)
    obj[:] = lst
    npb = obj.copy()
    npb[at] = np.bool_(flag)
    return [lst, tuple(lst), obj, npb, npb.tolist(), np.full(len(lst), flag),
            np.full(len(lst), flag).astype(object)]


BOOL_AXES = {
    'frequency_axes': lambda v: spectra.frequency_axes(v)[1],
    'omega_from_hz': spectra.omega_from_hz,
    'white_csd': lambda v: spectra.white_csd(v, 2.0),
    'lowpass_csd': lambda v: spectra.lowpass_csd(v, 2.0, 3.0),
    'explicit_csd': lambda v: spectra.explicit_csd(v, np.ones(3)),
    'white_detector_noise': lambda v: spectra.white_detector_noise(v, [1.0]),
    'band_flags': lambda v: spectra.band_flags(v, (0.5, 2.0))['above_verified_band'],
    'band_variance': lambda v: spectra.band_variance(v, np.ones(3))['variance'],
}


@pytest.mark.parametrize('name', sorted(BOOL_AXES))
def test_f4_bool_on_a_frequency_axis_refused(name):
    """Every public function that reads a frequency grid through
    ``_positive_axis``: a bool at the first or the last place of a list, a
    tuple or an object array, or a bool array, is refused by name (read as 1
    before); 1.0 at that place is accepted, with the same bits as an array, a
    list and an object array."""
    call = BOOL_AXES[name]
    for good, at in (([1.0, 1.5, 2.5], 0), ([0.25, 0.5, 1.0], 2)):
        want = np.asarray(call(np.array(good)))
        for same in (good, tuple(good), np.array(good, dtype=object)):
            assert np.array_equal(np.asarray(call(same)), want)
        for v in _bool_forms(good, at):
            with pytest.raises(ValueError, match='must hold real numbers, not bool values'):
                call(v)
    with pytest.raises(ValueError):
        call(True)


def test_f4_bool_corner_and_band_edges_refused():
    f, d = np.array([0.5, 1.0, 2.0]), np.ones(3)
    assert spectra.lowpass_csd(f, 1.0, 1).tolist() == spectra.lowpass_csd(f, 1.0, 1.0).tolist()
    for v in (True, np.bool_(True), np.array(True), np.array(True, dtype=object)):
        with pytest.raises(ValueError, match='corner_hz'):
            spectra.lowpass_csd(f, 1.0, v)
        with pytest.raises(ValueError, match='verified_min_hz'):
            spectra.band_variance(f, d, verified_min_hz=v, below_band='flag')
    for v in _bool_forms([1.0, 2.0], 0):
        with pytest.raises(ValueError, match='verified_band_rad_s'):
            spectra.band_flags(f, v)
        with pytest.raises(ValueError, match='band_hz'):
            spectra.band_variance(f, d, band_hz=v)
    assert spectra.band_variance(f, d, band_hz=(1, 2))['variance'] \
        == spectra.band_variance(f, d, band_hz=[1.0, 2.0])['variance']


@pytest.mark.parametrize('value, want', [
    (True, True), (np.False_, True), (np.array(True), True), (np.array(False, dtype=object), True),
    ([1.0, False], True), ((1, np.True_), True), ([[1.0, 2.0], [3.0, True]], True),
    ([[[0.5], [0.0]], [[True], [0.0]]], True),
    ([np.array([1.0, 2.0]), np.array([True, False])], True),
    (np.array([[1.0, 2], [3, False]], dtype=object), True), (np.zeros((2, 2), dtype=bool), True),
    ([np.array(True), 2.0], True),
    (1, False), (1.0, False), (0, False), (None, False), ('True', False), (1j, False), ([], False),
    ([1, 0], False), (np.array([1, 0]), False), (np.array([1.0, 0], dtype=object), False),
    (np.array([1, 0], dtype=np.int8), False), ([[1, 2], [3]], False), (['a', 1.0], False),
    (np.float64(1.0), False),
])
def test_f4_holds_bool(value, want):
    """The one test behind these refusals: a bool of either kind at any depth
    of a rectangular nesting, never an int, a float or a text."""
    assert spectra._holds_bool(value) is want


SINGLE_OMEGA = {        # public calls that take one frequency, on the flowing 1-group slab
    'noise_sim.mode_responses': lambda s, w: ns.mode_responses(s, [_absorber()], w)['delta_phi'],
    'noise_field.importance': lambda s, w: noise_field.importance(
        s, [ns.Detector('d', 'uniform')], w)['importance'],
    'noise_field.element_kernel': lambda s, w: noise_field.element_kernel(
        s, [ns.Detector('d', 'uniform')], [ns.Term('absorption', ns.uniform(), 0)], w),
    'local_white.matrix': lambda s, w: noise_field.local_white(s, 1.0).matrix(w),
    'propagating.factor': lambda s, w: noise_field.propagating(s, 1.0, u_p=20.0).factor(w),
}


def _absorber():
    return ns.Mode('a', [ns.Term('absorption', ns.uniform(), 0)])


@pytest.mark.parametrize('name', sorted(SINGLE_OMEGA))
def test_one_frequency_is_a_number_not_a_bool(flow1, name):
    """True was read as 1 rad/s. The number one in any other form (int,
    NumPy scalar, 0-d array) is accepted and gives the bits of 1.0; False is
    refused as a bool, 0.0 as a frequency at the pole."""
    call = SINGLE_OMEGA[name]
    want = np.asarray(call(flow1, 1.0))
    for v in (1, np.float64(1.0), np.float32(1.0), np.int64(1), np.array(1.0), np.array(1),
              np.array(1.0, dtype=object)):
        assert np.array_equal(np.asarray(call(flow1, v)), want), repr(v)
    for flag in (True, False):
        for v in (flag, np.bool_(flag), np.array(flag), np.array(flag, dtype=object), [flag]):
            with pytest.raises(ValueError, match='omega must be a real number.*not a bool'):
                call(flow1, v)
    for v in (0.0, 0, -1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='omega must be finite and > 0'):
            call(flow1, v)


# ---- a bool is no density and no level

LEVELS = {         # call on a 1-D list of three values, and the name in the message
    'to_one_sided_per_hz': (spectra.to_one_sided_per_hz, 'density'),
    'to_one_sided_per_hz two-sided': (
        lambda v: spectra.to_one_sided_per_hz(v, per='rad/s', sides='two'), 'density'),
    'white_csd': (lambda v: spectra.white_csd([1.0, 2.0], v), 'white level'),
    'lowpass_csd': (lambda v: spectra.lowpass_csd([1.0, 2.0], v, 3.0), 'low-pass level'),
    'explicit_csd': (lambda v: spectra.explicit_csd([1.0, 2.0, 3.0], v), 'explicit CSD'),
    'white_detector_noise': (lambda v: spectra.white_detector_noise([1.0, 2.0], v),
                             'detector noise levels'),
}


@pytest.mark.parametrize('name', sorted(LEVELS))
def test_bool_in_a_density_or_level_refused(name):
    """A bool at the first or the last place of a list, a tuple or an object
    array, and an all-bool array, is refused under the function's own name (a
    cast reads it as 1 or 0); 1.0 and 0.0 at that place are accepted, with the
    same bits from an array, a list and an object array."""
    call, what = LEVELS[name]
    for good, at, flag in (([1.0, 0.5, 2.5], 0, True), ([0.25, 2.0, 0.0], 2, False)):
        want = call(np.array(good))
        for same in (good, tuple(good), np.array(good, dtype=object)):
            got = call(same)
            assert got.dtype == want.dtype and got.tobytes() == want.tobytes()
        for v in _bool_forms(good, at, flag):
            with pytest.raises(ValueError, match=f'^{what} must hold numbers, not bool values'):
                call(v)


@pytest.mark.parametrize('name', ['to_one_sided_per_hz', 'white_csd', 'lowpass_csd',
                                  'white_detector_noise'])
@pytest.mark.parametrize('value', [True, False, np.True_, np.False_, np.array(True),
                                   np.array(False, dtype=object), [True], [np.True_]])
def test_bool_scalar_level_refused(name, value):
    call, what = LEVELS[name]
    with pytest.raises(ValueError, match=f'^{what} must hold numbers, not bool values'):
        call(value)
    assert np.array_equal(call(1), call(1.0))


@pytest.mark.parametrize('flag', [True, np.True_])
def test_bool_inside_a_level_matrix_refused(flag):
    """In a real and in a complex Hermitian matrix, as a nested list, where
    numpy gives the mixed list a numeric dtype."""
    for m, good in (([[flag, 0.5], [0.5, 2.0]], [[1.0, 0.5], [0.5, 2.0]]),
                    ([[2.0, 0.5j], [-0.5j, flag]], [[2.0, 0.5j], [-0.5j, 1.0]])):
        assert np.asarray(m).dtype != bool
        for call, what in (
                (lambda v: spectra.white_csd([1.0], v), 'white level'),
                (lambda v: spectra.lowpass_csd([1.0], v, 3.0), 'low-pass level'),
                (lambda v: spectra.explicit_csd([1.0], [v]), 'explicit CSD'),
                (spectra.to_one_sided_per_hz, 'density')):
            assert np.all(np.isfinite(call(good)))
            with pytest.raises(ValueError, match=f'^{what} must hold numbers, not bool values'):
                call(m)
