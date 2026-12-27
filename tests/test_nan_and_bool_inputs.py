"""A value that is not a number is refused or shows in the result, and bools are not read as 0 and 1.

``max(0.0, nan)`` is 0.0 in Python and ``nan > limit`` is false, so the largest residual of a loop and a limit can hide
a NaN. Each test puts one NaN where such a maximum or limit reads it, as the second argument or in the last place.
"""
import ctypes
import math
import types

import numpy as np
import pytest

import dense_slab as ds
from msrnoise import feedback, fv2d, modal, mpact, noise_sim, spectra, synthesis
from msrnoise import time_domain as td
from msrnoise import void_noise as vn
from msrnoise.mesh import slab_1d
from msrnoise.tfm import TFMDataError, compare, uncertainty
from msrnoise.workflows import tfm_exports

L, U, TAU, BACK = 50.0, 20.0, 5.0, 0.7
NAN = math.nan


# --------------------------------------------------------------------------- time domain

class Solves:
    """Stands for ``splu`` in a module: ``change(factorization, solve, x)`` edits each solution (both count from 0)."""

    def __init__(self, change):
        self.change, self.count = change, 0

    def __call__(self, A, *args, **kw):
        lu, k, calls = splu(A, *args, **kw), self.count, [0]
        self.count += 1

        def solve(b, *a, **more):
            x = np.array(lu.solve(b, *a, **more))
            self.change(k, calls[0], x)
            calls[0] += 1
            return x
        return types.SimpleNamespace(solve=solve)


splu = td.splu


def heated(loop=TAU):
    """A slab of ten cells with flowing fuel at power, one node of salt and one of graphite."""
    d = ds.one_group(U)
    s = noise_sim.flowing_system(slab_1d(L, 10), d.medium(), d.precursors(), loop_time_s=loop, return_fraction=BACK,
                                 verified_band_rad_s=(0.1, 1e3))
    thermal = feedback.ThermalModel(power_W=8e6, salt_heat_capacity_J_per_K=3e6, graphite_heat_capacity_J_per_K=6e6,
                                    conductance_W_per_K=4e4, salt_power_fraction=0.9)
    return td.from_noise_system(s, base='fv_critical', feedback=feedback.FeedbackModel(
        thermal, feedback.ProductionChannels(-8e-5, -6e-5)))


def few_steps(system):
    mode = noise_sim.absorption_mode('a', noise_sim.uniform(), 0, noise_sim.RELATIVE)
    return td.integrate(system, mode, td.Sinusoid(1.0, 1e-3), dt=TAU/8, t_end=6*TAU/8, _step_residuals=True)


def test_the_scale_of_the_state_keeps_a_nan(monkeypatch):
    """The scale is the largest of the flux and the precursors, whose densities come from a solve."""
    d, base = ds.one_group(U), heated()
    plain = td.from_noise_system(base.noise_system, base='fv_critical')
    top = plain.phi0.max()
    # at rest a family holds beta nu_sigma_f phi/lambda per cm3, and moving salt holds less than the highest of these
    assert all(p['beta']*d.medium()['nu_sigma_f']/plain.k_fv/p['lambda'] < 1 for p in d.precursors())
    assert td._build_augmented(plain, base.feedback).x0_inf == top

    def last(factorization, solve, x):
        x[-1] = NAN
    monkeypatch.setattr(td, 'splu', Solves(last))
    assert math.isnan(td._build_augmented(plain, base.feedback).x0_inf)


def test_a_step_with_a_nan_does_not_converge(monkeypatch):
    """The increment of a step is the larger of the neutron part and the thermal part; here the NaN comes with the solve
    whose neutron part is small enough to end the step."""
    system = heated()
    solves = few_steps(system)['step_residuals']['iterations'][2]

    def last(factorization, solve, x):
        if factorization == 2 and solve == solves-1:
            x[-1] = NAN
    monkeypatch.setattr(td, 'splu', Solves(last))
    with pytest.raises(ValueError, match='did not converge at step 3 .*nan'):
        few_steps(system)


def test_the_residual_after_a_step_keeps_a_nan(monkeypatch):
    system = heated()
    good = few_steps(system)['step_residuals']
    assert np.all(good['s_next'] < 1e-10)

    def last(factorization, solve, x):
        if factorization == 3 and solve == good['iterations'][3]:          # the solve after the accepted one
            x[-1] = NAN
    monkeypatch.setattr(td, 'splu', Solves(last))
    got = few_steps(system)['step_residuals']
    assert np.flatnonzero(np.isnan(got['s_next'])).tolist() == [3]
    np.testing.assert_array_equal(got['s_last'], good['s_last'])


def test_the_clock_of_the_moving_salt_refuses_a_nan():
    """The search ends when its bracket no longer moves, which a NaN also brings about."""
    ok = td._fluid_clock(0.1, 1.0, 3, math.cos, math.sin)
    for k in range(1, 4):
        assert abs(ok['delta'][k]+0.1*math.sin(k+ok['delta'][k])) < 1e-14*k
    with pytest.raises(ValueError, match='did not converge at step 1 .*nan'):
        td._fluid_clock(0.1, 1.0, 3, lambda t: 1.0, lambda t: 1.0 if t == 1.0 else NAN)


def test_a_time_that_is_no_number_is_on_no_step():
    t = 0.1*np.arange(40)
    y = np.cos(2*t)
    assert td.fit_gain(t, y, 2.0, 1.0, step=0.1)['K'][0] == pytest.approx(1.0, abs=1e-9)
    for i in (0, 17, 39):
        bad = t.copy()
        bad[i] = NAN
        with pytest.raises(ValueError, match='on the step grid'):
            td.fit_gain(bad, y, 2.0, 1.0, step=0.1)


# --------------------------------------------------------------------------- flow sources

SPEED = np.array([12.0, 30.0, 21.0, 18.0])


def core(geometry):
    d = ds.one_group()
    grid = (fv2d.grid_xz if geometry == 'xz' else fv2d.grid_rz)(40.0, L, 4, 5)
    return fv2d.system_2d(grid, SPEED, 'mixed', d.medium(), d.precursors(), loop_time_s=TAU, return_fraction=BACK,
                          faces_z=('zero_flux', 'zero_flux'), verified_band_rad_s=(0.1, 1e3))


def nan_at(omega, forcing):
    """The forcing with a NaN in its last entry at one frequency."""
    def changed(system, b, rows, w):
        out = np.array(forcing(system, b, rows, w), dtype=complex)
        if w == omega:
            out[-1] = NAN
        return out
    return changed


def finite_solve(system, w, source_c=None, order=0):
    """A solver that does not look at its source."""
    return {'x': np.ones(system.n_unknowns, dtype=complex), 'backward_error': 0.0}


OMEGA = [0.5, 1.0, 2.0]


@pytest.mark.parametrize('omega', OMEGA)
@pytest.mark.parametrize('geometry', ['xz', 'rz'])
def test_the_largest_forcing_of_a_flow_source_keeps_a_nan(geometry, omega, monkeypatch):
    s, source = core(geometry), vn.flow_source('q', psd=1.0, columns=[1, 2], redistribution='conserved')
    if geometry == 'xz':
        place = [modal.InCoreDetector('in', modal.transverse_point(15.0), 'point', z_cm=20.0)]

        def run(method):
            return vn.channel_flow_transfers(s, place, source, OMEGA, method=method)
    else:
        place = [modal.DiskInCoreDetector('in', 15.0, 30.0, 12.5, 25.0)]

        def run(method):
            return vn.rz_flow_transfers(s, place, source, OMEGA, m_max=0, method=method)
    assert np.all(np.isfinite(run('forward')['forcing']['max_abs_b']))
    monkeypatch.setattr(vn, '_delayed_weight_forcing', nan_at(omega, vn._delayed_weight_forcing))
    for method in ('adjoint', 'forward'):
        with pytest.raises((FloatingPointError, ValueError)):
            run(method)
    monkeypatch.setattr(fv2d, 'solve', finite_solve)
    assert np.all(np.isnan(run('forward')['forcing']['max_abs_b']))


@pytest.mark.parametrize('part', ['cos', 'sin'])
def test_the_forcing_of_one_order_keeps_a_nan(part, monkeypatch):
    s = core('rz')
    side = vn.disk_flow_source('side', psd=1.0, shape=modal.disk_channel(20.0, 70.0, 5.0), redistribution='none')
    good = vn.rz_flow_forcing(s, side, 1, m_max=1)
    assert good['max_abs_b'] == max(np.abs(good['b_cos']).max(), np.abs(good['b_sin']).max()) > 0
    forcing = vn._rz_order_forcing

    def changed(*args):
        b = [np.array(x, dtype=complex) for x in forcing(*args)]
        b[part == 'sin'][-1] = NAN
        return tuple(b)
    monkeypatch.setattr(vn, '_rz_order_forcing', changed)
    assert math.isnan(vn.rz_flow_forcing(s, side, 1, m_max=1)['max_abs_b'])


@pytest.mark.parametrize('which', [0, 1])
def test_a_solve_of_unknown_error_is_refused(which, monkeypatch):
    """Order 1 takes two solves, for the cosine and the sine part."""
    s = core('rz')
    side = vn.disk_flow_source('side', psd=1.0, shape=modal.disk_channel(20.0, 70.0, 5.0), redistribution='none')
    place = [modal.DiskInCoreDetector('in', 25.0, 30.0, 12.5, 25.0)]
    solve, orders = fv2d.solve, []

    def changed(system, w, source_c=None, order=0):
        out = dict(solve(system, w, source_c=source_c, order=order))
        orders.append(order)
        if order == 1 and orders.count(1) == which+1:
            out['backward_error'] = NAN
        return out
    monkeypatch.setattr(fv2d, 'solve', changed)
    with pytest.raises(FloatingPointError, match='order 1'):
        vn.rz_flow_transfers(s, place, side, [1.0], m_max=1, method='forward')
    assert orders == [0, 1, 1]


# --------------------------------------------------------------------------- spectra of the fuel, reference kernels

def test_a_delayed_spectrum_that_is_no_number_is_refused():
    mesh = slab_1d(L, 4)

    def basis(chi):
        ones = np.ones((2, 4))
        return mpact.BasisState(mesh, ones, 1e5*ones, 0.01*ones, 0.01*ones, 20.0, np.zeros((2, 2)), ones,
                                [{'beta': [0.003, 0.003], 'lambda': 0.1, 'chi': chi}], chi_prompt=[1.0, 0.0])
    assert basis([0.4, 0.6]).G == 2
    for chi in ([NAN, 0.6], [0.4, NAN], [0.4, 0.5], [0.4, 0.7]):
        with pytest.raises(ValueError, match='chi must sum to 1'):
            basis(chi)


def test_a_reference_kernel_that_is_no_number_is_named():
    ref = np.ones((3, 2, 2), dtype=complex)
    for bad, says in ((NAN, 'NaN'), (complex(0, NAN), 'NaN'), (0.0, 'zero')):
        k = ref.copy()
        k[1] = bad if bad == 0 else k[1]
        k[1, 1, 1] = bad
        with pytest.raises(TFMDataError, match=f'reference is {says} at some omega'):
            uncertainty.systematic_spread({'a': k, 'b': ref})
        with pytest.raises(TFMDataError, match=f'reference is {says}'):
            uncertainty.systematic_spread({'b': ref, 'a': k}, reference='a')
    k = 1.1*ref
    k[2, 0, 1] = NAN
    got = uncertainty.systematic_spread({'a': ref, 'b': k})
    assert math.isnan(got['spread_max']) and math.isnan(got['variants']['b']['max_rel_absmax'])
    np.testing.assert_allclose(got['spread_per_omega'], [0.1, 0.1, NAN], rtol=1e-12)


# --------------------------------------------------------------------------- an infinite value is a value

def test_the_largest_value_of_a_frequency_band_keeps_an_infinite_one():
    lab, lo, hi = tfm_exports.BANDS[0]
    w = np.geomspace(lo, hi, 5)[1:4]                                    # inside the first band
    inf, nan = np.inf, np.nan
    for values, want in (([1.0, inf, 2.0], inf), ([nan, inf, nan], inf), ([nan, 1.0, 2.0], 2.0),
                         ([-inf, nan, nan], -inf), ([nan, nan, nan], None)):
        assert tfm_exports._band_max(np.array(values), w)[lab] == want


def test_the_largest_modulus_of_values_keeps_an_infinite_one():
    inf, nan = np.inf, np.nan
    for values, want in (([inf], inf), ([-inf, nan], inf), ([inf, -2.0], inf), ([nan, -2.0], 2.0),
                         ([nan, nan], None), ([], None)):
        assert compare._nanmax_abs(np.array(values)) == want


# --------------------------------------------------------------------------- bools

def test_a_spectral_matrix_of_bools_is_refused():
    one = np.eye(2)[None]
    np.testing.assert_array_equal(spectra.check_csd(one), one)
    np.testing.assert_array_equal(spectra.check_csd(one.astype(int)), one)
    mixed = one.astype(object)
    mixed[0, 1, 1] = True
    for bad in (one.astype(bool), one.astype(bool).tolist(), [[[1.0, 0.0], [0.0, True]]],
                [[[1.0, 0.0], [0.0, np.True_]]], mixed):
        with pytest.raises(ValueError, match='S must hold numbers, not bool'):
            spectra.check_csd(bad, 'S')


# --------------------------------------------------------------------------- no path in a stored record

PLACES = ['/home/someone/lib/libopenblas.so', r'C:\Users\someone\openblas.dll', "'/opt/x/libopenblas.so.0'",
          '../someone/lib.so']


@pytest.mark.parametrize('place', PLACES)
def test_the_name_of_the_blas_kernel_comes_without_a_path(place, monkeypatch):
    """The reason why the kernel is not known goes into the record of a run."""
    def fails(*args, **kw):
        raise OSError(f'{place}: cannot open shared object file')
    monkeypatch.setattr(ctypes, 'CDLL', fails)
    name, reason = synthesis._blas_kernel()
    assert name is None and 'OSError' in reason and 'cannot open shared object file' in reason
    assert not {'/', '\\'} & set(reason) and 'someone' not in reason


def test_a_missing_ctypes_is_told_without_a_path(monkeypatch):
    import builtins
    load = builtins.__import__

    def fails(name, *args, **kw):
        if name == 'ctypes':
            raise ImportError('/home/someone/_ctypes.so: undefined symbol')
        return load(name, *args, **kw)
    monkeypatch.setattr(builtins, '__import__', fails)
    name, reason = synthesis._blas_kernel()
    monkeypatch.undo()
    assert name is None and 'undefined symbol' in reason and '/' not in reason and 'someone' not in reason


def test_the_environment_of_a_run_names_only_the_kind_of_error(monkeypatch):
    def fails():
        raise RuntimeError(f'no kernel in {PLACES[0]}')
    monkeypatch.setattr(synthesis, '_blas_kernel', fails)
    assert td.environment()['blas_kernel'] == [None, 'RuntimeError']
