"""Tests of scripts/msre_void_model.py: the slab model of the MSRE, the synthetic records, and the void coefficient.

The expected values come from this file and not from the script:

* the static slab, its critical absorption, and the exact response are sums of exponentials that satisfy the boundary
  conditions; the finite volumes are small dense matrices written out here, with temperatures in degF and powers in MW,
  the units of the sources. The input values are typed again below;
* the loss by circulation is also compared with the balance of the precursors under a flat flux, which has a formula;
* the reactivity of a period is the root of the eigenvalue problem of the point kinetics equations;
* the records are compared with sums of sines, with scipy.signal.csd, with msrnoise.synthesis.synthesize_csd, and, for
  the bias of a modulus, with a numerical integral over the Rice distribution;
* the thinned materials are recalculated from the density of the salt and the masses of its nuclides.

The solves use 64 cells, and the command `run` is started with a few frequencies in place of its own list, which has a
test of its own. No OpenMC run and no digitized curve is needed.
"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import integrate, signal, special
from scipy.optimize import brentq

from msrnoise import synthesis

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_model.py'
SLAB_FILE = ROOT / 'configs' / 'void' / 'msre_slab.yaml'
EXAMPLE = ROOT / 'configs' / 'void' / 'readings_example.yaml'
DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c3'

CELLS = 64
TOLERANCE = 1.0e-9
CACHED = ('inputs', 'critical_system', 'reactivity_per_absorption', 'exact_static_state', 'signal_with_test')

# The slab, typed from the sources named in msre_slab.yaml: cm, s, MW, degF
CORE_S, LOOP_S = 8.46, 16.73
DECAY = np.array([0.013336, 0.032739, 0.12078, 0.30278, 0.84949, 2.853])
YIELDS = np.array([5.548697507304625e-4, 2.864066899610035e-3, 2.7342870801430616e-3, 6.130497204574581e-3,
                   2.513417297012594e-3, 1.052861767929265e-3])
BETA = 6.66e-3 * YIELDS / math.fsum(YIELDS)
ALPHA = {'kerlin': (-4.84e-5, -3.70e-5), 'steffy': (-4.1e-5, -4.0e-5)}
FLOW_HEAT = 8.0 / 40.0                    # MW/degF: 8 MW warm the salt by 40 degF
GRAPHITE_HEAT, CONDUCTANCE, SALT_SHARE = 3.58, 0.02, 0.934
CASES = {(residence, power, r_T, 'absorption', 'kerlin')
         for residence in ('baseline', 'calibrated') for power in (5.0, 8.0) for r_T in (0.0, 0.5, 1.0)}
CASES |= {('baseline', 0.0, 0.0, 'absorption', 'kerlin'), ('baseline', 5.0, 0.5, 'absorption', 'steffy'),
          ('baseline', 5.0, 0.5, 'fission', 'kerlin')}


# ---------------------------------------------------------------------------
# The script under test
# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def loaded():
    """The script as a module. It sets thread variables of its own process, and imports the other script to check
    readings; both are taken back here."""
    names = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')
    before, path = {name: os.environ.get(name) for name in names}, list(sys.path)
    spec = importlib.util.spec_from_file_location('msre_void_model_under_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, value in before.items():
        if value is None:
            os.environ.pop(name, None)
    yield module
    sys.path[:] = path
    sys.modules.pop('msre_void_numbers', None)


def clear(module):
    for name in CACHED:
        getattr(module, name).cache_clear()


@pytest.fixture
def script(loaded, monkeypatch):
    """The script, and `script.change(section, key=value)`, which changes its inputs for one test."""
    changed = {}

    def change(section, **values):
        if not changed:
            changed.update(copy.deepcopy(loaded.inputs()))
            clear(loaded)
            stand_in = lru_cache(lambda: changed)
            monkeypatch.setattr(loaded, 'inputs', stand_in)
        changed[section].update(values)

    monkeypatch.setattr(loaded, 'change', change, raising=False)
    yield loaded
    if changed:
        clear(loaded)


# ---------------------------------------------------------------------------
# The slab, written again
# ---------------------------------------------------------------------------
class Slab:
    """A critical slab with flowing fuel and zero flux on both faces; the total fission rate is 1."""

    def __init__(self, core=CORE_S, loop=LOOP_S, n=CELLS, D=1.0, nsf=1.0e-2, length=170.027, generation=2.4e-4,
                 returned=1.0):
        self.u, self.loop, self.n, self.D, self.nsf, self.length = length / core, loop, n, D, nsf, length
        self.per_speed = generation * nsf                         # 1/v
        self.returned, self.dx = returned, length / n
        no_loss = nsf - D * (math.pi / length) ** 2               # absorption that is critical without circulation
        self.sigma_a = brentq(lambda s: self._conditions(self._rates(s, 0.0), 0.0, scaled=True),
                              no_loss - BETA.sum() * nsf, no_loss - 1.0e-6 * nsf, xtol=1e-18, rtol=1e-15)
        mu, V, rows = self._conditions(self._rates(self.sigma_a, 0.0), 0.0)
        phi = self._averages(mu) @ (V[0] * np.linalg.svd(rows)[2][-1].conj())
        self.phi = (phi / phi.sum()).real / nsf                   # sum(nsf phi) = 1

    # exact: d/dx (phi, phi', C_1..C_6) = M (phi, phi', C_1..C_6)
    def _rates(self, sigma_a, omega):
        M = np.zeros((8, 8), dtype=complex)
        M[0, 1] = 1.0
        M[1, 0] = (sigma_a - (1.0 - BETA.sum()) * self.nsf + 1j * omega * self.per_speed) / self.D
        M[1, 2:] = -DECAY / self.D
        M[2:, 0] = BETA * self.nsf / self.u
        M[range(2, 8), range(2, 8)] = -(DECAY + 1j * omega) / self.u
        return M

    def _return(self, omega):
        return self.returned * np.exp(-(DECAY + 1j * omega) * self.loop)

    def _conditions(self, M, omega, scaled=False):
        mu, V = np.linalg.eig(M)
        end = V * np.exp(mu * self.length)
        rows = np.vstack([V[0], end[0], V[2:8] - self._return(omega)[:, None] * end[2:8]])
        return (np.linalg.det(rows) / np.linalg.det(V)).real if scaled else (mu, V, rows)

    def _averages(self, mu):
        x = np.linspace(0.0, self.length, self.n + 1)[:, None]
        return (np.exp(mu * x[1:]) - np.exp(mu * x[:-1])) / (mu * self.dx)

    def exact_flux(self, omega):
        """Cell averages of the flux change by a unit change of the absorption, no feedback."""
        M = np.zeros((16, 16), dtype=complex)
        M[:8, :8], M[8:, 8:] = self._rates(self.sigma_a, omega), self._rates(self.sigma_a, 0.0)
        M[1, 8] = 1.0 / self.D                                    # the static flux drives the change
        mu, V = np.linalg.eig(M)
        end, averages = V * np.exp(mu * self.length), self._averages(mu)
        back = np.concatenate([self._return(omega), self._return(0.0)])[:, None]
        kept = np.r_[2:8, 10:16]
        rows = np.vstack([V[0], end[0], V[8], averages.sum(axis=0) * V[8] * self.nsf, V[kept] - back * end[kept]])
        right = np.zeros(16, dtype=complex)
        right[3] = 1.0
        return averages @ (V[0] * np.linalg.solve(rows, right))

    # finite volumes, first-order upwind for what the salt carries
    def _loss(self, omega):
        A = np.zeros((self.n, self.n), dtype=complex)
        i = np.arange(self.n)
        A[i, i] = self.sigma_a + 1j * omega * self.per_speed + 2.0 * self.D / self.dx ** 2
        A[[0, -1], [0, -1]] += self.D / self.dx ** 2              # half a cell to the face
        A[i[1:], i[:-1]] = A[i[:-1], i[1:]] = -self.D / self.dx ** 2
        return A

    def _carried(self, rate, speed, back):
        """Rows of rate y + speed dy/dx with y(0) = back y(L)."""
        R = np.diag(np.full(self.n, rate + speed / self.dx, dtype=complex))
        R -= np.diag(np.full(self.n - 1, speed / self.dx), -1)
        R[0, -1] -= speed / self.dx * back
        return R

    def _births(self, omega):
        """Neutrons born per unit of fission source: prompt, and from the precursors where they decay."""
        births = (1.0 - BETA.sum()) * np.eye(self.n, dtype=complex)
        for beta, decay, back in zip(BETA, DECAY, self._return(omega)):
            births += decay * beta * np.linalg.inv(self._carried(decay + 1j * omega, self.u, back))
        return births

    @lru_cache
    def worth(self):
        """Fall of reactivity per unit of added absorption, by first-order perturbation theory."""
        A = self._loss(0.0).real
        H = self.nsf * np.linalg.solve(A, self._births(0.0).real)
        (w, V), (w_left, V_left) = np.linalg.eig(H), np.linalg.eig(H.T)
        f, g = V[:, w.real.argmax()].real, V_left[:, w_left.real.argmax()].real
        return float(g @ np.linalg.solve(A, f) / (g @ f))

    def circulation_loss(self):
        H = self.nsf * np.linalg.solve(self._loss(0.0).real, self._births(0.0).real)
        at_rest = self.sigma_a + 4.0 * self.D * (math.sin(math.pi / (2 * self.n)) / self.dx) ** 2
        return 1.0 / np.linalg.eigvals(H).real.max() - at_rest / self.nsf

    def flux_change(self, omega, power=0.0, r_T=0.0, alpha=(0.0, 0.0), fission=False):
        """(flux change, relative change of the core power) by a unit change of absorption or of the fission source."""
        n, unit = self.n, np.eye(self.n)
        salt = self._carried(1j * omega, self.length / CORE_S, r_T * np.exp(-1j * omega * LOOP_S))
        salt = FLOW_HEAT * CORE_S / n * salt + CONDUCTANCE / n * unit
        graphite = (1j * omega * GRAPHITE_HEAT + CONDUCTANCE) / n
        # graphite T_g = ((1 - share) P + h T_s)/graphite, put into the balance of the salt
        T_s = np.linalg.solve(salt - (CONDUCTANCE / n) ** 2 / graphite * unit,
                              power * (SALT_SHARE + (1.0 - SALT_SHARE) * CONDUCTANCE / n / graphite) * unit)
        T_g = ((1.0 - SALT_SHARE) * power * unit + CONDUCTANCE / n * T_s) / graphite
        share = np.diag(self.nsf * self.phi)
        # source q = nsf dphi + nsf phi (alpha_s T_s + alpha_g T_g + input)
        per_flux = np.linalg.solve(unit - share @ (alpha[0] * T_s + alpha[1] * T_g), self.nsf * unit)
        births = self._births(omega)
        if fission:
            driven = per_flux @ self.phi
            dphi = np.linalg.solve(self._loss(omega) - births @ per_flux, births @ driven)
            return dphi, (per_flux @ dphi + driven).sum()
        dphi = np.linalg.solve(self._loss(omega) - births @ per_flux, -self.phi)
        return dphi, (per_flux @ dphi).sum()


@lru_cache
def slab(residence=None, n=CELLS):
    core = CORE_S if residence is None else residence
    return Slab(core, CORE_S + LOOP_S - core, n)


def expected_response(system, power, r_T, mode, coefficients, f_hz):
    omega = 2.0 * math.pi * f_hz
    change = system.flux_change(omega, power, r_T, ALPHA[coefficients], mode == 'fission')[1]
    return change if mode == 'fission' else change / -system.worth()     # added absorption is negative reactivity


def close(actual, expected, rtol=TOLERANCE):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape
    assert np.abs(actual - expected).max() <= rtol * np.abs(expected).max(), (actual, expected)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('residence', [None, 13.0])
def test_static_slab(script, residence):
    system = script.critical_system(CELLS, *script.flow_times(residence))
    own = slab(residence)
    assert script.absorption(system) == pytest.approx(own.sigma_a, rel=1e-12)
    close(system.phi0[0] / system.phi0[0].sum(), own.phi / own.phi.sum())
    assert script.circulation_loss(system) == pytest.approx(own.circulation_loss(), rel=TOLERANCE)
    assert script.reactivity_per_absorption(system) == pytest.approx(-own.worth(), rel=TOLERANCE)


@pytest.mark.parametrize('residence, power, r_T, mode, coefficients', [
    (None, 0.0, 0.0, 'absorption', 'kerlin'), (None, 5.0, 0.0, 'absorption', 'kerlin'),
    (None, 5.0, 0.5, 'absorption', 'kerlin'), (None, 5.0, 1.0, 'absorption', 'kerlin'),
    (13.0, 8.0, 0.5, 'absorption', 'kerlin'), (None, 5.0, 0.5, 'absorption', 'steffy'),
    (None, 5.0, 0.5, 'fission', 'kerlin'), (13.0, 5.0, 1.0, 'fission', 'steffy')])
def test_response(script, residence, power, r_T, mode, coefficients):
    """Heat moves with the measured flow also where the residence time of the precursors is another one."""
    f_hz = [0.004, 0.025, 0.7]
    values = script.response(CELLS, residence, power, r_T, mode, coefficients, f_hz)
    for value, f in zip(values, f_hz):
        close(value, expected_response(slab(residence), power, r_T, mode, coefficients, f))


def test_response_of_another_slab(script):
    """A diffusion coefficient other than 1 cm shows a face condition without it; part of the precursors is lost."""
    script.change('neutronics', D_cm=1.7, nu_sigma_f_per_cm=1.2e-2, generation_time_s=3.0e-4)
    script.change('flow', return_fraction=0.6)
    own = Slab(D=1.7, nsf=1.2e-2, generation=3.0e-4, returned=0.6)
    system = script.critical_system(CELLS, *script.flow_times())
    assert script.circulation_loss(system) == pytest.approx(own.circulation_loss(), rel=TOLERANCE)
    for f in (0.01, 0.1, 2.0):
        close(script.response(CELLS, None, 5.0, 0.5, 'absorption', 'kerlin', [f])[0],
              expected_response(own, 5.0, 0.5, 'absorption', 'kerlin', f))


def test_response_refuses_an_inaccurate_solve(script, monkeypatch):
    monkeypatch.setattr(script, 'BACKWARD_ERROR_LIMIT', 0.0)
    with pytest.raises(RuntimeError, match='backward error'):
        script.response(CELLS, None, 5.0, 0.5, 'absorption', 'kerlin', [0.025])


@pytest.mark.parametrize('rows', ['backward_error', 'thermal_backward_error'])
def test_response_checks_the_neutron_and_the_thermal_rows(script, monkeypatch, rows):
    """An error above the limit of 1e-10 in one of the two, at one of the frequencies, is enough."""
    solve = script.feedback.kernel
    for error, good in ((0.9e-10, True), (1.1e-10, False)):
        def kernel(*args, error=error, **options):
            result = dict(solve(*args, **options))
            assert max(result['backward_error'].max(), result['thermal_backward_error'].max()) < 1e-12
            result[rows] = result[rows].copy()
            result[rows][-1] = error
            return result
        monkeypatch.setattr(script.feedback, 'kernel', kernel)
        case = (CELLS, None, 5.0, 0.5, 'absorption', 'kerlin', [0.025, 0.1])
        if good:
            assert np.isfinite(script.response(*case)).all()
        else:
            with pytest.raises(RuntimeError, match='backward error 1.1e-10'):
                script.response(*case)


@pytest.mark.parametrize('core, loop, returned', [(8.46, 16.73, 1.0), (13.0, 12.19, 1.0), (8.46, 16.73, 0.3)])
def test_loss_under_a_flat_flux(script, core, loop, returned):
    """With reflecting faces and a large diffusion coefficient the flux is flat. Of the precursors born in the core the
    part (1 - a)(1 - r b)/(1 - r a b)/(decay T) leaves and does not return, a and b being the survival in the core and
    in the loop. In n mixed cells a is (1 + decay T/n)^-n in place of exp(-decay T)."""
    script.change('geometry', left='reflecting', right='reflecting')
    script.change('neutronics', D_cm=1.0e+5)
    script.change('flow', return_fraction=returned)

    def lost(survival):
        back = returned * np.exp(-DECAY * loop)
        return float((BETA * (1 - survival) * (1 - back) / (1 - survival * back) / (DECAY * core)).sum())

    value = script.circulation_loss(script.critical_system(CELLS, core, loop))
    in_cells, exact = lost((1.0 + DECAY * core / CELLS) ** -CELLS), lost(np.exp(-DECAY * core))
    # the slab is critical for the exact transport, so 1/k is (1 - exact)/(1 - in_cells) and 1 - exact at rest
    assert value == pytest.approx((1 - exact) * in_cells / (1 - in_cells), rel=1e-5)
    assert value == pytest.approx(exact, rel=2e-2)


def test_flow_times(script):
    assert script.flow_times() == (CORE_S, LOOP_S)
    core, loop = script.flow_times(13.0)
    assert core == 13.0 and core + loop == pytest.approx(CORE_S + LOOP_S, rel=1e-14)


def test_fitted_residence(script):
    residence = script.fitted_residence(CELLS)
    assert slab(residence).circulation_loss() == pytest.approx(2.12e-3, rel=1e-8)
    assert 13.0 < residence < 13.3


def reactivity_of_period(period, betas, decays, generation):
    """The reactivity that makes 1/period the largest eigenvalue of the point kinetics equations."""
    def largest(rho):
        A = np.diag(np.concatenate([[(rho - sum(betas)) / generation], -np.asarray(decays)]))
        A[0, 1:], A[1:, 0] = decays, np.asarray(betas) / generation
        return np.linalg.eigvals(A).real.max()
    return brentq(lambda rho: largest(rho) * period - 1.0, 1e-7, 0.9 * sum(betas), xtol=1e-16, rtol=1e-13)


def test_converted_loss(script):
    result = script.converted_loss()
    assert result['periods_s'] == [30.0, 60.0, 100.0, 150.0]
    ornl = ([2.23e-4, 14.57e-4, 13.07e-4, 26.28e-4, 7.66e-4, 2.80e-4], [0.0124, 0.0305, 0.1114, 0.3013, 1.140, 3.010])
    factors = [reactivity_of_period(t, BETA, DECAY, 2.4e-4) / reactivity_of_period(t, *ornl, 2.6e-4)
               for t in result['periods_s']]
    assert result['factor'] == pytest.approx(factors, rel=TOLERANCE)
    assert result['loss'] == pytest.approx([2.12e-3 * f for f in factors], rel=TOLERANCE)
    assert max(factors) < 1.0


def expected_reference_difference(f_hz):
    omega = 2.0 * math.pi * f_hz
    exact = slab().exact_flux(omega)
    return np.abs(slab().flux_change(omega)[0] - exact).max() / np.abs(exact).max()


@pytest.mark.parametrize('f_hz', [0.004, 0.7])
def test_reference_difference(script, f_hz):
    assert script.reference_difference(CELLS, f_hz) == pytest.approx(expected_reference_difference(f_hz), rel=1e-6)


# ---------------------------------------------------------------------------
# Frequencies and readings
# ---------------------------------------------------------------------------
def test_frequency_lists(script):
    own = [n / 40 for n in range(1, 7)] + [15 * k / 128 for k in range(1, 18)]
    own += [15 * (k + 0.5) / 128 for k in range(4, 18)] + [0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]
    assert sorted(script.own_frequencies()) == pytest.approx(sorted(own), rel=1e-14)
    curves = script.curve_frequencies()
    grid = 1.5e-3 * (1.0 / 1.5e-3) ** (np.arange(400) / 399)
    expected = [n / 40 for n in range(1, 128)] + [15 * k / 128 for k in range(1, 35)] + grid.tolist()
    assert sorted(curves) == pytest.approx(sorted(expected), rel=1e-12)


def test_frequencies_of_readings(script, tmp_path):
    """The abscissas of Fig. 13 are angular frequencies."""
    assert script.reader_frequencies(None, None) == (None, {})
    label, found = script.reader_frequencies(EXAMPLE, None)
    figures = yaml.safe_load(EXAMPLE.read_text(encoding='utf-8'))['figures']
    assert label == 'example' and set(found) == {'tm2318_fig03a', 'kerlin1971_fig13'}
    for name, factor in (('tm2318_fig03a', 1.0), ('kerlin1971_fig13', 1.0 / (2.0 * math.pi))):
        expected = [x * factor for curve in figures[name]['curves'].values() for x, _ in curve]
        assert sorted(found[name]) == pytest.approx(sorted(expected), rel=1e-14)
    own = readings_file(tmp_path / 'own.yaml', tm2318_fig03a=[[0.03, 700.0]])
    assert script.reader_frequencies(own, None) == ('own', {'tm2318_fig03a': [0.03, 0.03]})


def readings_file(path, **figures):
    """The same pairs for the calculated and the measured curve of each figure; both are required."""
    data = dict(format='msre-void-readings/1', figures={name: dict(curves=dict(calculated=pairs, measured=pairs))
                                                        for name, pairs in figures.items()})
    path.write_text(yaml.safe_dump(data), encoding='utf-8')
    return path


@pytest.fixture
def checkout_041(script, tmp_path):
    """A directory with two files in the form of release 0.4.1 and invented numbers, registered by their digests."""
    figures = copy.deepcopy(script.inputs()['figures'])
    for name, key in (('tm2318_fig03a', 'x_value'), ('kerlin1971_fig13', 'omega')):
        nodes = [{'node': 0.02, key: 0.0201}, {'node': 0.05, 'missing': True}, {'node': 0.1, key: 0.1001}]
        modulus = dict(curves=[dict(reading=dict(nodes=nodes))], point_sets=[dict(points=[{key: 0.07}, {key: 0.3}])])
        phase = dict(curves=[dict(reading=dict(nodes=[{'node': 9.0}]))], point_sets=[])
        path = tmp_path / 'v041' / figures[name]['path']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(dict(panels=[modulus, phase])), encoding='utf-8')
        figures[name]['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    script.change('figures', **figures)
    return tmp_path / 'v041'


def test_frequencies_of_release_041(script, checkout_041):
    label, found = script.reader_frequencies(None, checkout_041)
    assert label == 'release 0.4.1'
    assert sorted(found['tm2318_fig03a']) == [0.02, 0.07, 0.1, 0.3]
    assert sorted(found['kerlin1971_fig13']) == pytest.approx([x / 2 / math.pi for x in (0.02, 0.07, 0.1, 0.3)])


def test_a_changed_file_of_release_041_is_refused(script, no_calculation, checkout_041, tmp_path, capsys):
    path = checkout_041 / script.inputs()['figures']['kerlin1971_fig13']['path']
    path.write_text(path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
    command = ['run', '--out', str(tmp_path / 'out'), '--release-041', str(checkout_041)]
    refused(script, capsys, command, 'sha256 differs')
    path.unlink()
    refused(script, capsys, command, 'is missing')
    assert not (tmp_path / 'out').exists()


# ---------------------------------------------------------------------------
# Command run
# ---------------------------------------------------------------------------
@pytest.fixture
def no_calculation(script, monkeypatch):
    """A command that should be refused fails at once if it starts to calculate."""
    def started(*arguments):
        raise AssertionError('the calculation has started')
    monkeypatch.setattr(script, 'fitted_residence', started)
    monkeypatch.setattr(script, 'replicate', started)


def refused(script, capsys, command, message):
    """Exit code 2, one line on the error stream, no traceback."""
    capsys.readouterr()
    assert script.main([str(word) for word in command]) == 2
    error = capsys.readouterr().err
    assert re.search(message, error) and error.startswith('error: ') and len(error.splitlines()) == 1, error


def run(script, monkeypatch, directory, own, curve, *options):
    monkeypatch.setattr(script, 'own_frequencies', lambda: list(own))
    monkeypatch.setattr(script, 'curve_frequencies', lambda: list(curve))
    code = script.main(['run', '--out', str(directory), '--cells', str(CELLS), *map(str, options)])
    return code, json.loads((directory / 'model.json').read_text(encoding='utf-8'))


def case(curve):
    return tuple(curve[key] for key in ('residence', 'power_MW', 'r_T', 'input', 'coefficients'))


def test_run_with_checks_above_the_limit(script, monkeypatch, tmp_path, capsys):
    """On 64 cells the comparison with the exact solution is above 2 %: exit code 1, and the file is written."""
    readings = readings_file(tmp_path / 'own.yaml', tm2318_fig03a=[[0.004, 1.0]], kerlin1971_fig13=[[4.5, 1.0]])
    code, model = run(script, monkeypatch, tmp_path / 'out', [0.001, 0.7], [0.03], '--checks', '--readings', readings)
    assert code == 1
    assert (model['format'], model['cells'], model['readings']) == ('msre-void-model/1', CELLS, 'own')
    assert model['inputs_sha256'] == hashlib.sha256(SLAB_FILE.read_bytes()).hexdigest()
    assert all(word in model['description'] for word in ('(dP/P)/rho', 're + i im', 'f_hz', 'MW', 'r_T', 'not pcm'))

    loss, residence = model['loss'], model['residence_s']
    assert slab(residence).circulation_loss() == pytest.approx(2.12e-3, rel=1e-8)
    for name, core, loop in (('baseline', CORE_S, LOOP_S), ('design', 9.4, 15.8),
                             ('calibrated', residence, CORE_S + LOOP_S - residence)):
        expected = Slab(core, loop).circulation_loss()
        assert loss[name] == pytest.approx(dict(core_transit_s=core, loop_time_s=loop, loss=expected,
                                                circulating_fraction=6.66e-3 - expected), rel=1e-8)
    assert loss['converted'] == script.converted_loss()

    short = [0.001, 0.004, 0.7, 4.5 / (2.0 * math.pi)]
    assert len(model['curves']) == len(CASES) and {case(c) for c in model['curves']} == CASES
    for curve in model['curves']:
        name, power, *rest = case(curve)
        long = power == 5.0 and rest[1:] == ['absorption', 'kerlin']
        assert curve['f_hz'] == pytest.approx(sorted(short + [0.03] * long), rel=1e-14)
        values = np.array(curve['re']) + 1j * np.array(curve['im'])
        system = slab(residence if name == 'calibrated' else None)
        for value, f in zip(values, curve['f_hz']):
            close(value, expected_response(system, power, *rest, f), rtol=1e-8)

    checks, points = model['checks'], [0.001, 0.004, 0.7]
    assert checks['f_hz'] == points and checks['fig03a'] is True
    differences = {}
    for f in points:
        for r_T in (0.0, 0.5, 1.0):
            fine, coarse = (abs(expected_response(slab(None, n), 5.0, r_T, 'absorption', 'kerlin', f))
                            for n in (CELLS, CELLS // 2))
            differences[f, r_T] = abs(fine - coarse) / fine
    worst = max(differences, key=differences.get)
    assert checks['mesh'] == dict(largest=pytest.approx(differences[worst], rel=1e-6), at_hz=worst[0], r_T=worst[1],
                                  cells=CELLS // 2)
    # 0.001 Hz is 0.006 rad/s, below the lowest frequency of the second check
    assert checks['reference'] == dict(largest=pytest.approx(expected_reference_difference(0.004), rel=1e-6),
                                       at_hz=0.004, from_rad_per_s=0.01, frequencies=2)
    assert checks['reference']['largest'] > 2e-2
    assert 'limit 2e-02' in capsys.readouterr().out


def test_exit_code_follows_the_larger_check(script, monkeypatch, tmp_path):
    """At 0.7 Hz both checks pass on 64 cells. Then each of them alone is above its limit."""
    checks = {}

    def stand_in(*arguments):
        return checks or original(*arguments)
    original = script.run_checks
    monkeypatch.setattr(script, 'run_checks', stand_in)
    monkeypatch.setattr(script, 'CASES', script.CASES[:1])
    monkeypatch.setattr(script, 'fitted_residence', lambda cells: 13.0)          # tested above
    code, model = run(script, monkeypatch, tmp_path / 'pass', [0.7], [], '--checks')
    assert code == 0 and max(model['checks'][name]['largest'] for name in ('mesh', 'reference')) < 2e-2
    assert model['checks']['fig03a'] is False and model['readings'] is None
    for number, (mesh, reference, expected) in enumerate([(0.021, 0.001, 1), (0.001, 0.021, 1), (0.02, 0.02, 0)]):
        checks.update(mesh=dict(largest=mesh), reference=dict(largest=reference))
        assert run(script, monkeypatch, tmp_path / str(number), [0.7], [], '--checks')[0] == expected
    code, model = run(script, monkeypatch, tmp_path / 'without', [0.7], [])
    assert code == 0 and model['checks'] is None


def test_curves_are_put_together_in_order(script):
    """Curves are cut into pieces of 50 frequencies."""
    def stand_in(function, tasks):
        assert function is script.solve
        for name, (*arguments, f_hz) in tasks:
            assert name == 'response' and len(f_hz) <= 50
            yield np.array(f_hz) + arguments[0] * 1j
    lengths = (50, 1, 101, 49)
    curves = script.solve_curves([((k,), [100.0 * k + j for j in range(n)]) for k, n in enumerate(lengths)], stand_in)
    for k, (values, n) in enumerate(zip(curves, lengths)):
        assert values.tolist() == [100.0 * k + j + k * 1j for j in range(n)]


def test_refusals_of_run(script, no_calculation, tmp_path, capsys):
    out = tmp_path / 'out'
    for cells in (30, 33, 0):
        refused(script, capsys, ['run', '--out', out, '--cells', cells], 'even number')
    refused(script, capsys, ['run', '--out', out, '--jobs', 0], '--jobs')
    refused(script, capsys, ['run', '--out', out, '--readings', tmp_path / 'absent.yaml'],
            r'absent\.yaml: No such file')
    refused(script, capsys, ['run', '--out', out, '--readings', SLAB_FILE], 'msre-void-readings/1')
    for bad in (0.0, -1.0, 'one', float('nan')):
        path = readings_file(tmp_path / 'bad.yaml', kerlin1971_fig13=[[bad, 1.0]])
        refused(script, capsys, ['run', '--out', out, '--readings', path],
                'kerlin1971_fig13: .*(positive|pairs of numbers)')
    assert not out.exists()
    with pytest.raises(SystemExit) as stop:
        script.main(['run', '--out', str(out), '--readings', str(EXAMPLE), '--release-041', str(tmp_path)])
    assert stop.value.code == 2
    out.mkdir()
    refused(script, capsys, ['run', '--out', out], 'exists')
    assert list(out.iterdir()) == []


def test_inputs_of_another_form_are_refused(script, no_calculation, monkeypatch, tmp_path, capsys):
    other = tmp_path / 'slab.yaml'
    other.write_text('format: something/1\n', encoding='utf-8')
    monkeypatch.setattr(script, 'INPUTS', other)
    clear(script)
    try:
        refused(script, capsys, ['run', '--out', tmp_path / 'out'], 'msre-void-slab/1')
    finally:
        clear(script)


# ---------------------------------------------------------------------------
# Command records
# ---------------------------------------------------------------------------
SAMPLES, RATE, HARMONICS, HEIGHT = 32768, 6.4, 127, 0.3
STUDIES = {10.0: 2026111201, 1.0: 2026111203}
FREQUENCIES = np.arange(1, HARMONICS + 1) / 40.0
RESPONSE = 900.0 / (1.0 + 60j * FREQUENCIES)                     # an invented K(f) that falls with frequency
G_TRUE = 0.18 * 4.5e-4 / 19.696 * RESPONSE                       # dk/k per void fraction, void fraction, psia


@pytest.fixture
def model_directory(tmp_path):
    """model.json with the invented response; every other curve is wrong by a factor."""
    curves = []
    for number, (residence, power, r_T, mode, coefficients) in enumerate(sorted(CASES)):
        right = (residence, power, r_T, mode, coefficients) == ('baseline', 5.0, 0.5, 'absorption', 'kerlin')
        K = RESPONSE * (1.0 if right else 2.0 + number)
        f_hz = np.concatenate([[0.0123], FREQUENCIES, [3.9]])
        K = np.concatenate([[1.0e+6], K, [1.0e+6]])
        curves.append(dict(residence=residence, power_MW=power, r_T=r_T, input=mode, coefficients=coefficients,
                           f_hz=f_hz.tolist(), re=K.real.tolist(), im=K.imag.tolist()))
    return write_model(tmp_path / 'model', curves=curves)


def write_model(directory, **changes):
    directory.mkdir(exist_ok=True)
    data = dict(format='msre-void-model/1', inputs_sha256=hashlib.sha256(SLAB_FILE.read_bytes()).hexdigest(), curves=[],
                cells=192)
    (directory / 'model.json').write_text(json.dumps(data | changes), encoding='utf-8')
    return directory


def test_pressure_response(script, model_directory):
    close(script.pressure_response(script.read_model(model_directory)), G_TRUE, rtol=1e-14)


def sawtooth_line():
    """Mean square of the fundamental of a pressure that falls by the height in each period."""
    amplitude = 2.0 * integrate.quad(lambda x: HEIGHT * (0.5 - x) * math.sin(2 * math.pi * x), 0.0, 1.0)[0]
    return 0.5 * amplitude ** 2


def flux_density(snr):
    """The line power is snr times the density times the bandwidth of the analyzer, 0.0125 Hz."""
    return sawtooth_line() * abs(G_TRUE[0]) ** 2 / (snr * 0.0125)


@lru_cache
def expected_signal():
    t = np.arange(256) / RATE                                     # one period of 40 s
    waves = np.exp(2j * math.pi * np.outer(t, FREQUENCIES))
    line = 1j * HEIGHT / (math.pi * np.arange(1, HARMONICS + 1))
    return np.tile(np.stack([(waves @ line).real, (waves @ (line * G_TRUE)).real]), SAMPLES // 256)


def test_signal(script):
    """The pressure is a sawtooth of 0.3 psi between its peaks, and the flux follows it with G."""
    pressure, flux = script.signal_with_test(tuple(G_TRUE.tolist()))
    close(pressure, expected_signal()[0], rtol=1e-12)
    close(flux, expected_signal()[1], rtol=1e-12)
    phase = (np.arange(256) / 256)[40:-40]
    ramp = pressure[40:216]
    assert np.abs(np.abs(ramp) - HEIGHT * np.abs(0.5 - phase)).max() < 0.02 * HEIGHT
    assert script.line_power(G_TRUE) == pytest.approx(sawtooth_line() * abs(G_TRUE[0]) ** 2, rel=1e-12)
    assert script.flux_background(G_TRUE, 10.0) == pytest.approx(flux_density(10.0), rel=1e-12)


def expected_background(density, seed):
    """Record of a one-sided density: |X|^2 has the mean density x samples x rate/2, half of it in each part of X. The
    band has the bins 26 to 15360; the numbers are drawn bin by bin, pressure before flux, real before imaginary."""
    drawn = np.random.default_rng(seed).normal(scale=math.sqrt(0.5), size=4 * 15335).reshape(-1, 2, 2)
    spectrum = np.zeros((2, SAMPLES // 2 + 1), dtype=complex)
    for channel, value in enumerate((1.0e-6, density)):
        parts = math.sqrt(0.5 * value * SAMPLES * RATE) * drawn[:, channel]
        spectrum[channel, 26:15361] = parts[:, 0] + 1j * parts[:, 1]
    return np.fft.irfft(spectrum, n=SAMPLES)


def test_background(script):
    """The variance of each channel is its one-sided density times the width of the band, and the channels are
    independent. With 15335 bins the relative standard deviation of a variance is 0.8 %. The record is also that of the
    library, which this file uses here only, since it is slower."""
    density = 3.0e-9
    noise = script.background(density, np.random.SeedSequence(5))
    S = np.tile(np.diag([1.0e-6, density]).astype(complex), (15335, 1, 1))
    library = synthesis.synthesize_csd(S, RATE, SAMPLES, (5e-3, 3.0), np.random.SeedSequence(5), factor='cholesky')['x']
    for channel in (0, 1):
        close(noise[channel], library[channel], rtol=1e-11)
        close(expected_background(density, np.random.SeedSequence(5))[channel], library[channel], rtol=1e-11)
    assert noise.var(axis=1) == pytest.approx([1.0e-6 * 2.995, density * 2.995], rel=0.04)
    assert abs(np.corrcoef(noise)[0, 1]) < 0.04
    f_hz, spectrum = signal.periodogram(noise, RATE)
    outside = (f_hz < 4.9e-3) | (f_hz > 3.001)
    assert spectrum[:, outside].max() < 1e-20 * spectrum.max()


@lru_cache
def expected_replicate(snr, number):
    """The estimators from the two records in the time domain."""
    seeds = [np.random.SeedSequence(STUDIES[snr], spawn_key=(number, k)) for k in (0, 1)]
    test, quiet = (expected_background(flux_density(snr), seed) for seed in seeds)
    test = test + expected_signal()
    wave = np.exp(-2j * math.pi * np.outer(np.arange(1, 7) / 40.0, np.arange(SAMPLES) / RATE)) * 2.0 / SAMPLES
    line, quiet_line = wave @ test.T, wave @ quiet.T              # amplitudes at six harmonics
    welch = dict(fs=RATE, window='hann', nperseg=2048, noverlap=1024, detrend=False)
    f_hz, across = signal.csd(test[0], test[1], **welch)          # E[conj(pressure) flux]
    own = [signal.welch(x, **welch)[1] for x in test]
    bins = [int(np.abs(f_hz - n / 40.0).argmin()) for n in range(1, 7)]
    difference = 0.5 * np.abs(line[:, 1]) ** 2 - 0.5 * np.abs(quiet_line[:, 1]) ** 2
    return dict(E1=difference / (0.5 * np.abs(line[:, 0]) ** 2), E2=(across / own[0])[bins], E3=line[:, 1] / line[:, 0],
                difference=difference, coherence=(np.abs(across) ** 2 / own[0] / own[1])[bins])


def test_replicate(script):
    G = tuple(G_TRUE.tolist())
    for snr, number in ((10.0, 0), (1.0, 3)):
        found, expected = script.replicate(G, snr, STUDIES[snr], number), expected_replicate(snr, number)
        assert set(found) == set(expected)
        for name in found:
            for value, wanted in zip(found[name], expected[name]):
                close(value, wanted, rtol=1e-8)


def expected_study(snr, count):
    results = [expected_replicate(snr, number) for number in range(count)]
    data = {name: np.array([r[name] for r in results]) for name in results[0]}
    truth = np.abs(G_TRUE[:6])

    def column(values):
        values = [float(v) for v in values]
        mean = math.fsum(values) / len(values) if values else None
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else None
        return mean, sd, len(values)

    ratio = dict(E1=[[math.sqrt(e) / truth[j] for e in data['E1'][:, j] if e >= 0] for j in range(6)],
                 E2=[abs(data['E2'][:, j]) / truth[j] for j in range(6)],
                 E3=[abs(data['E3'][:, j]) / truth[j] for j in range(6)])
    estimators = {name: dict(zip(('mean', 'sd', 'n'), map(list, zip(*map(column, columns)))))
                  for name, columns in ratio.items()}
    coherence = [column(c) for c in data['coherence'].T]
    spread = []
    for r in range(count):
        if data['E1'][r, 0] >= 0:
            mean, sd, _ = column([math.sqrt(data['E1'][r, 0]), abs(data['E2'][r, 0]), abs(data['E3'][r, 0])])
            spread.append(sd / mean)
    scatter = {}
    for k in (3, 4, 5):
        rows = [column(np.abs(data['E2'][r, :k]) / truth[:k]) for r in range(count)]
        scatter[f'first{k}'] = float(np.median([sd / mean for mean, sd, _ in rows]))
    line = sawtooth_line() * truth[0] ** 2
    tests = {}
    for name, values, scale in (('E1_line', data['difference'][:, 0] - line, line),
                                ('E2_real', (data['E2'][:, 0] - G_TRUE[0]).real, truth[0]),
                                ('E2_imag', (data['E2'][:, 0] - G_TRUE[0]).imag, truth[0]),
                                ('E3_real', (data['E3'][:, 0] - G_TRUE[0]).real, truth[0]),
                                ('E3_imag', (data['E3'][:, 0] - G_TRUE[0]).imag, truth[0])):
        mean, sd, _ = column(values)
        error = sd / math.sqrt(count)
        tests[name] = dict(mean=mean, standard_error=error, t=mean / error, scale=scale)
    return dict(snr=snr, seed=STUDIES[snr], flux_background_per_hz=flux_density(snr), estimators=estimators,
                coherence=dict(mean=[c[0] for c in coherence], sd=[c[1] for c in coherence]),
                negative_E1_fraction=[float(np.mean(data['E1'][:, j] < 0)) for j in range(6)],
                spread_fundamental=dict(n=len(spread), median=float(np.median(spread)), largest=max(spread)),
                scatter_E2_median=scatter, differences_fundamental=tests)


def compare(found, expected, where=''):
    if isinstance(expected, dict):
        assert set(found) == set(expected), where
        for key in expected:
            compare(found[key], expected[key], f'{where}/{key}')
    elif isinstance(expected, list):
        assert len(found) == len(expected), where
        for k, (a, b) in enumerate(zip(found, expected)):
            compare(a, b, f'{where}/{k}')
    elif expected is None:
        assert found is None, where
    else:
        assert found == pytest.approx(expected, rel=1e-7, abs=0.0), where


def python(*words, **options):
    environment = os.environ | dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, words)], env=environment, capture_output=True,
                          text=True, timeout=120, **options)


def test_records_command(script, model_directory, tmp_path):
    """Four replicates on two processes, started as a reader does it; negative line powers occur and are left out."""
    done = python('records', '--model', model_directory, '--out', tmp_path / 'records', '--replicates', 4, '--jobs', 2)
    assert done.returncode == 0, done.stderr
    text = (tmp_path / 'records' / 'records.json').read_text(encoding='utf-8')
    found = json.loads(text)
    studies = found.pop('studies')
    assert found == dict(format='msre-void-records/1', replicates=4, harmonics=[1, 2, 3, 4, 5, 6],
                         inputs_sha256=hashlib.sha256(SLAB_FILE.read_bytes()).hexdigest(), model_cells=192,
                         response=dict(f_hz=pytest.approx(FREQUENCIES, rel=1e-14), re=RESPONSE.real.tolist(),
                                       im=RESPONSE.imag.tolist()))
    assert [s['snr'] for s in studies] == [10.0, 1.0]
    for study in studies:
        compare(study, expected_study(study['snr'], 4), f'snr {study["snr"]:g}')
    assert max(studies[1]['negative_E1_fraction']) > 0
    again = tmp_path / 'again'
    assert script.main(['records', '--model', str(model_directory), '--out', str(again), '--replicates', '4']) == 0
    compare(json.loads((again / 'records.json').read_text(encoding='utf-8'))['studies'], studies)


def test_summary_of_few_replicates(script):
    """One replicate has no standard deviation, and a replicate without a positive line power no spread."""
    G = tuple(G_TRUE.tolist())
    one = dict(E1=-np.ones(6), E2=G_TRUE[:6].copy(), E3=2.0 * G_TRUE[:6], difference=np.zeros(6), coherence=np.ones(6))
    entry = script.summarize(G, 1.0, 7, [one])
    assert entry['estimators']['E1'] == dict(mean=[None] * 6, sd=[None] * 6, n=[0] * 6)
    assert entry['estimators']['E3'] == dict(mean=pytest.approx([2.0] * 6), sd=[None] * 6, n=[1] * 6)
    assert entry['spread_fundamental'] == dict(n=0, median=None, largest=None)
    assert entry['negative_E1_fraction'] == [1.0] * 6
    assert entry['differences_fundamental']['E3_real']['t'] is None
    json.dumps(entry, allow_nan=False)


def rice_mean(level, sigma):
    """Mean of |level + z|, z complex normal with the standard deviation sigma in each part."""
    def weighted(r):
        return r * r / sigma ** 2 * math.exp(-0.5 * ((r - level) / sigma) ** 2) * special.i0e(r * level / sigma ** 2)
    return integrate.quad(weighted, max(0.0, level - 12 * sigma), level + 12 * sigma, epsabs=0, epsrel=1e-10)[0]


def test_bias_of_the_modulus(script):
    """Noise makes the modulus of a Fourier ratio too large, as the Rice distribution says, and leaves the
    differences of the line powers right."""
    G, count = tuple(G_TRUE.tolist()), 150
    results = [script.replicate(G, 1.0, STUDIES[1.0], number) for number in range(count)]
    entry = script.summarize(G, 1.0, STUDIES[1.0], results)
    for name in ('E1_line', 'E2_real', 'E2_imag', 'E3_real', 'E3_imag'):
        assert abs(entry['differences_fundamental'][name]['t']) < 4.0
    biases = []
    for j in range(6):
        pressure = HEIGHT / (math.pi * (j + 1))                   # amplitude; that of the noise in one bin is small
        sigma = math.sqrt(2.0 * flux_density(1.0) * RATE / SAMPLES / 2.0) / pressure
        biases.append(rice_mean(abs(G[j]), sigma) / abs(G[j]))
        error = entry['estimators']['E3']['sd'][j] / math.sqrt(count)
        assert abs(entry['estimators']['E3']['mean'][j] - biases[j]) < 4.0 * error
        assert error < 0.06 * biases[j]
    assert biases[0] < 1.01 and biases[5] > 1.3


def test_refusals_of_records(script, no_calculation, model_directory, tmp_path, capsys):
    out = tmp_path / 'records'
    command = ['records', '--out', out, '--model']
    refused(script, capsys, [*command, tmp_path / 'absent'],
            r'model\.json is missing; make it with: msre_void_model\.py run --out')
    refused(script, capsys, [*command, model_directory, '--replicates', 0], '--replicates')
    refused(script, capsys, [*command, model_directory, '--jobs', -1], '--jobs')
    other = tmp_path / 'other'
    refused(script, capsys, [*command, write_model(other, format='msre-void-model/2')], 'msre-void-model/1')
    refused(script, capsys, [*command, write_model(other, inputs_sha256='0' * 64)],
            r'other inputs than the present msre_slab\.yaml; repeat `msre_void_model\.py run`')
    curve = dict(residence='baseline', power_MW=5.0, r_T=0.5, input='absorption', coefficients='kerlin',
                 f_hz=[0.025, 0.05], re=[1.0, 1.0], im=[0.0, 0.0])
    refused(script, capsys, [*command, write_model(other, curves=[curve])], 'not calculated at a frequency')
    assert not out.exists()
    out.mkdir()
    refused(script, capsys, [*command, model_directory], 'exists')
    done = python('records', '--model', model_directory, '--out', out, '--replicates', 1)
    assert done.returncode == 2 and 'exists' in done.stderr and 'Traceback' not in done.stderr


# ---------------------------------------------------------------------------
# Command coefficient
# ---------------------------------------------------------------------------
THIN = 61.884 / 65.25
SALT_IN_BASKETS = 0.1292957219416082                             # volume fraction
MASSES = dict(Li6=6.015123, Li7=7.016003, F19=18.998403, Be9=9.012183, Zr90=89.904699, Zr91=90.905640, Zr92=91.905035,
              Zr94=93.906313, Zr96=95.908278, U234=234.040950, U235=235.043928, U236=236.045566, U238=238.050787)


def materials(path):
    """{id: (density entry, {nuclide: amount})}"""
    return {int(m.get('id')): (m.find('density').attrib,
                               {n.get('name'): float(n.get('ao') or n.get('wo')) for n in m.iter('nuclide')})
            for m in ET.parse(path).getroot().iter('material')}


def test_decks(script, tmp_path):
    """All salt is thinned, in the salt material and in the sample baskets, and nothing else changes."""
    out = tmp_path / 'decks'
    command = ['coefficient', 'decks', '--out', str(out), '--particles', '1234', '--batches', '70', '--seed', '5']
    assert script.main(command) == 0
    names = sorted(p.name for p in DECK.iterdir())
    for deck, changed in (('full', {'settings.xml'}), ('thin', {'settings.xml', 'materials.xml'})):
        assert sorted(p.name for p in (out / deck).iterdir()) == names
        assert {n for n in names if (out / deck / n).read_bytes() != (DECK / n).read_bytes()} == changed
    for deck, seed in (('full', '5'), ('thin', '6')):
        own, new = (ET.parse(path / 'settings.xml').getroot() for path in (DECK, out / deck))
        found = [new.find(tag).text for tag in ('particles', 'batches', 'inactive', 'seed')]
        assert found == ['1234', '70', '50', seed]
        for root in (own, new):
            for tag in ('particles', 'batches', 'seed'):
                for element in root.findall(tag):
                    root.remove(element)
        assert ET.canonicalize(ET.tostring(own), strip_text=True) == ET.canonicalize(ET.tostring(new), strip_text=True)

    before, after = materials(DECK / 'materials.xml'), materials(out / 'thin' / 'materials.xml')
    assert [i for i, (_, nuclides) in before.items() if 'F19' in nuclides or 'U235' in nuclides] == [11, 32]
    assert set(before) == set(after)
    for number in set(before) - {11, 32}:
        assert before[number] == after[number]
    (density, salt), (density_thin, salt_thin) = before[11], after[11]
    assert salt == salt_thin and density_thin['units'] == density['units'] == 'g/cm3'
    assert float(density_thin['value']) == pytest.approx(float(density['value']) * THIN, rel=1e-14)
    (_, basket), (_, basket_thin) = before[32], after[32]
    assert basket_thin['F19'] == pytest.approx(basket['F19'] * THIN, rel=1e-13)
    total = sum(salt.values())
    atoms = float(density['value']) * 0.602214076 * total / sum(a * MASSES[name] for name, a in salt.items())
    assert list(basket) == list(basket_thin)
    for name, amount in basket.items():
        if name not in salt:
            assert basket_thin[name] == amount
            continue
        removed = (1.0 - THIN) * SALT_IN_BASKETS * atoms * salt[name] / total       # atoms/(barn cm)
        assert amount - basket_thin[name] == pytest.approx(removed, rel=1e-4)


def test_refusals_of_decks(script, tmp_path, capsys):
    out = tmp_path / 'decks'
    for option, value in (('--batches', 54), ('--particles', 0), ('--seed', 0)):
        refused(script, capsys, ['coefficient', 'decks', '--out', out, option, value], 'at least 55')
    assert not out.exists()
    out.mkdir()
    refused(script, capsys, ['coefficient', 'decks', '--out', out], 'exists')
    tree = ET.parse(DECK / 'materials.xml')
    next(m for m in tree.iter('material') if m.get('id') == '32').find('density').set('units', 'g/cm3')
    with pytest.raises(script.UsageError, match='units'):
        script.thin_salt(tree)


def test_void_coefficient(script):
    """k proportional to a power of the salt density has that power as its coefficient."""
    value, _ = script.void_coefficient(1.02, 1e-4, 1.02 * 0.95 ** 0.21, 1e-4, 0.95)
    assert value == pytest.approx(0.21, rel=1e-12)
    runs = (1.023106, 7.3e-5, 1.009985, 7.8e-5)
    value, uncertainty = script.void_coefficient(*runs, THIN)
    assert (round(value, 4), round(uncertainty, 4)) == (0.2437, 0.0020)

    def moved(full, thin):                                        # one input at a time by its uncertainty
        return script.void_coefficient(runs[0] + full, runs[1], runs[2] + thin, runs[3], THIN)[0]
    parts = [(moved(runs[1], 0) - moved(-runs[1], 0)) / 2, (moved(0, runs[3]) - moved(0, -runs[3])) / 2]
    assert parts[0] > 0 > parts[1]
    assert uncertainty == pytest.approx(math.hypot(*parts), rel=1e-6)


def statepoint(path, k):
    import h5py
    with h5py.File(path, 'w') as data:
        if k is not None:
            data['k_combined'] = np.array(k)
    return path


def test_coefficient_from_statepoints(script, tmp_path, capsys):
    pytest.importorskip('h5py')
    full = statepoint(tmp_path / 'full.h5', (1.023106, 7.3e-5))
    thin = statepoint(tmp_path / 'thin.h5', (1.009985, 7.8e-5))
    out = tmp_path / 'new' / 'coefficient.json'
    command = ['coefficient', 'read', '--out', out]
    refused(script, capsys, [*command, '--full', thin, '--thin', full], 'exchanged')
    refused(script, capsys, [*command, '--full', full, '--thin', tmp_path / 'absent.h5'],
            r'absent\.h5 is missing; first run OpenMC on both inputs')
    refused(script, capsys, [*command, '--full', SLAB_FILE, '--thin', thin], r'msre_slab\.yaml: not an HDF5 file')
    for name, k in (('none', None), ('nan', (math.nan, 1e-4)), ('exact', (1.0, 0.0)), ('inf', (1.0, math.inf))):
        bad = statepoint(tmp_path / f'{name}.h5', k)
        refused(script, capsys, [*command, '--full', full, '--thin', bad], 'combined k|not usable')
    assert not out.exists()
    capsys.readouterr()
    assert script.main([*map(str, command), '--full', str(full), '--thin', str(thin)]) == 0
    assert re.search(r'magnitude .*0\.2437 \+- 0\.0020 dk/k per unit void fraction\n$', capsys.readouterr().out)
    result = json.loads(out.read_text(encoding='utf-8'))
    assert result == dict(format='msre-void-coefficient/1', salt_factor=pytest.approx(THIN, rel=1e-14),
                          inputs_sha256=hashlib.sha256(SLAB_FILE.read_bytes()).hexdigest(), k_full=1.023106,
                          k_full_uncertainty=7.3e-5, k_thin=1.009985, k_thin_uncertainty=7.8e-5,
                          coefficient=pytest.approx(0.2437, abs=5e-5), uncertainty=pytest.approx(0.0020, abs=5e-5))
    before = out.read_bytes()
    refused(script, capsys, [*command, '--full', full, '--thin', thin], 'exists')
    assert out.read_bytes() == before
