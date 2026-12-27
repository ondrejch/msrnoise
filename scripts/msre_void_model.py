#!/usr/bin/env python3
"""One-dimensional model of the MSRE for the study of its helium void fraction.

The Molten-Salt Reactor Experiment (MSRE) is a slab of flowing fuel salt with one neutron group, six families of
delayed neutrons that leave with the salt and return from the loop, and two temperatures (salt and graphite) in every
cell. The script calculates

  run          the reactivity lost by circulation, the residence time of the precursors that gives the measured loss,
               and the response K(f) = (dP/P)/rho of the power to reactivity, written to model.json;
  records      synthetic records of pressure and neutron flux with a known void fraction, and the three estimators of
               the 1969 experiment applied to them, written to records.json;
  coefficient  the change of k with salt density from two OpenMC runs: `decks` writes their input, `read` reads their
               statepoints.

All inputs with their sources are in configs/void/msre_slab.yaml. The time convention is exp(+i omega t). A mean void
fraction V at the absolute pressure p turns a pressure change dp into the reactivity a V dp/p, a being the magnitude
of the void coefficient, so the response of the flux to pressure is G(f) = (a V/p) K(f).

    python scripts/msre_void_model.py run --out out/model --jobs 4
    python scripts/msre_void_model.py records --model out/model --out out/records --jobs 4
    python scripts/msre_void_model.py coefficient decks --out out/decks
    python scripts/msre_void_model.py coefficient read --full FILE --thin FILE --out out/coefficient.json

An existing output is never overwritten. Exit code 0: written; 1: written, but a check of `run --checks` is above its
limit; 2: invalid input or another error.
"""
import os

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):     # --jobs sets the number of processes instead
    os.environ.setdefault(_name, '1')

import argparse
import hashlib
import json
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import brentq

from msrnoise import feedback, flowing, noise_sim, surrogate, synthesis
from msrnoise.mesh import slab_1d

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / 'configs/void/msre_slab.yaml'
DECK = ROOT / 'reactors/MSRE-OpenMC_c3'

F_PER_K = 1.8
MW = 1.0e+6
VERIFIED_BAND = (1.0e-2, 1.0e+1)     # rad/s; the solver only labels frequencies outside it
DESCRIPTION = ('Response K(f) = (dP/P)/rho = re + i im of the relative power to reactivity (absolute, not pcm) at the '
               'frequencies f_hz, for a power in MW and the share r_T of temperature changes that returns from the '
               'loop; reactivity lost by circulation; times in s')
CHECK_LIMIT = 2.0e-2                 # of both checks of `run --checks`
CHECK_FROM = 1.0e-2                  # rad/s, lowest frequency of the comparison with the exact solution
BACKWARD_ERROR_LIMIT = 1.0e-10       # of every linear solve
STILL = 1.0e-9                       # cm/s, speed of the salt "at rest"

# (residence, power in MW, input, coefficients, long frequency grid?); each at the values of r_T that follow
CASES = [('baseline', 5.0, 'absorption', 'kerlin', True, (0.0, 0.5, 1.0)),
         ('calibrated', 5.0, 'absorption', 'kerlin', True, (0.0, 0.5, 1.0)),
         ('baseline', 8.0, 'absorption', 'kerlin', False, (0.0, 0.5, 1.0)),
         ('calibrated', 8.0, 'absorption', 'kerlin', False, (0.0, 0.5, 1.0)),
         ('baseline', 0.0, 'absorption', 'kerlin', False, (0.0,)),
         ('baseline', 5.0, 'absorption', 'steffy', False, (0.5,)),
         ('baseline', 5.0, 'fission', 'kerlin', False, (0.5,))]


class UsageError(Exception):
    """Invalid input: printed without a traceback, exit code 2."""


# ---------------------------------------------------------------------------
# Input and output
# ---------------------------------------------------------------------------
@lru_cache
def inputs():
    data = yaml.safe_load(INPUTS.read_bytes())
    if data.get('format') != 'msre-void-slab/1':
        raise UsageError(f'{INPUTS.name}: not a file of format msre-void-slab/1')
    return data


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def refuse_existing(path):
    if Path(path).exists():
        raise UsageError(f'{path} exists; give a new name')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8') as stream:
        stream.write(json.dumps(data, allow_nan=False) + '\n')
    print(f'written: {path}')


# ---------------------------------------------------------------------------
# Frequencies
# ---------------------------------------------------------------------------
def harmonics(numbers):
    fundamental = Fraction(inputs()['frequencies']['fundamental_hz'])
    return [float(n * fundamental) for n in numbers]


def own_frequencies():
    """The frequencies of the tables: harmonics of the test, bins of the band average and the same bins moved by half a
    width, and the frequencies at which the shape of the spectrum is read."""
    spec = inputs()['frequencies']
    width = Fraction(spec['bin_width_hz'])
    first, last = spec['band_bins']
    return (harmonics(spec['harmonics_of_the_test'])
            + [float(k * width) for k in range(1, last + 1)]
            + [float((k + Fraction(1, 2)) * width) for k in range(first, last + 1)]
            + [float(Fraction(text)) for text in spec['shape_hz']])


def curve_frequencies():
    """The additional frequencies of the curves at 5 MW: all harmonics of the synthetic records, the other bins of the
    histogram, and 400 points for the extrema and the figure."""
    width = Fraction(inputs()['frequencies']['bin_width_hz'])
    return (harmonics(range(1, inputs()['records']['harmonics'] + 1)) + [float(k * width) for k in range(1, 35)]
            + np.geomspace(1.5e-3, 1.0, 400).tolist())


def reader_frequencies(readings, release_041):
    """(what was read, {figure: frequencies in Hz}) of the two figures that are compared with this model."""
    names = ('tm2318_fig03a', 'kerlin1971_fig13')
    if release_041:
        label, found = 'release 0.4.1', {n: abscissas_041(Path(release_041), n) for n in names}
    elif readings:
        sys.path.append(str(Path(__file__).resolve().parent))
        import msre_void_numbers as numbers                   # its check of the file: both scripts take the same files
        try:
            figures, example = numbers.own_figures(Path(readings))
        except numbers.InputError as error:
            raise UsageError(str(error)) from error
        label = 'example' if example else 'own'
        found = {n: [p.x for curve in figures[n].values() for p in curve.points] for n in names if n in figures}
    else:
        return None, {}
    for name, values in found.items():
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in values):
            raise UsageError(f'{name}: an abscissa is not a positive number')
    if 'kerlin1971_fig13' in found:                           # given in rad/s
        found['kerlin1971_fig13'] = [x / (2.0 * math.pi) for x in found['kerlin1971_fig13']]
    return label, found


def abscissas_041(checkout, name):
    """Abscissas of a digitized figure in a checkout of release 0.4.1: points on the curve and symbols."""
    entry = inputs()['figures'][name]
    path = checkout / entry['path']
    if not path.is_file():
        raise UsageError(f'{path} is missing; --release-041 takes a checkout of the tag v0.4.1')
    if sha256(path) != entry['sha256']:
        raise UsageError(f'{path} is not the file of release 0.4.1 (its sha256 differs)')
    panel = yaml.safe_load(path.read_bytes())['panels'][0]    # the modulus; a second panel holds the phase
    points = [p for curve in panel['curves'] for p in curve['reading']['nodes'] if not p.get('missing')]
    points += [p for symbols in panel['point_sets'] for p in symbols['points']]
    return [p.get('node') or p.get('omega') or p.get('x_value') for p in points]      # a node is a round abscissa


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def flow_times(residence_s=None):
    """(core, loop) transit times of the precursors in seconds. A residence time changes the core time and leaves the
    time of the whole circuit."""
    core, loop = inputs()['flow']['core_transit_s'], inputs()['flow']['loop_time_s']
    return (core, loop) if residence_s is None else (residence_s, loop - (residence_s - core))


@lru_cache(maxsize=4)
def critical_system(cells, core_s, loop_s):
    """The critical slab with flowing fuel; the absorption cross section follows from criticality."""
    data = inputs()
    length, neutrons = data['geometry']['length_cm'], data['neutronics']
    fission = neutrons['nu_sigma_f_per_cm']
    medium = dict(D=neutrons['D_cm'], v=1.0 / (neutrons['generation_time_s'] * fission), sigma_a=fission,
                  nu_sigma_f=fission, u=length / core_s)
    return noise_sim.flowing_system(slab_1d(length, cells), medium, precursors(), loop_s,
                                    data['flow']['return_fraction'], verified_band_rad_s=VERIFIED_BAND,
                                    left=data['geometry']['left'], right=data['geometry']['right'])


def precursors():
    delayed = inputs()['delayed']
    share = np.array(delayed['yields']) / np.sum(delayed['yields'])
    return [{'beta': float(b), 'lambda': float(decay)}
            for b, decay in zip(delayed['beta_total'] * share, delayed['decay_constants_per_s'])]


def absorption(system):
    return float(system.group_values('sigma_a')[0])


def k_eff(system, sigma_a, at_rest=False):
    """k of the finite-volume slab with the given absorption; at rest, no precursor leaves the core."""
    def cells(value):
        return np.full((1, system.n), float(value))
    medium = system.medium
    state = surrogate.lambda_mode(system.mesh, cells(medium['D']), cells(medium['v']), cells(sigma_a),
                                  cells(medium['nu_sigma_f']), system.precursors, groups=1,
                                  u=STILL if at_rest else medium['u'], left=system.faces[0], right=system.faces[1],
                                  loop_time_s=None if at_rest else system.loop_time_s,
                                  return_fraction=system.return_fraction)
    return float(state.k)


def circulation_loss(system):
    """Reactivity (dk/k, positive) that the slab loses when the salt starts to flow."""
    sigma_a = absorption(system)
    return 1.0 / k_eff(system, sigma_a) - 1.0 / k_eff(system, sigma_a, at_rest=True)


def fitted_residence(cells):
    """Residence time of the precursors in the core that gives the measured loss."""
    loss, fit = inputs()['loss'], inputs()['loss']['residence']
    return float(brentq(lambda t: circulation_loss(critical_system(cells, *flow_times(t))) - loss['measured'],
                        *fit['bracket_s'], xtol=fit['xtol_s'], rtol=fit['rtol']))


def converted_loss():
    """The measured loss with our delayed-neutron data. The rods were calibrated by stable periods, which the inhour
    equation turned into reactivity; the factor is the reactivity of a period with our data over that with ORNL's."""
    loss, ornl = inputs()['loss'], inputs()['loss']['ornl_delayed']

    def reactivity(period, betas, decays, generation_time):
        w = 1.0 / period
        return generation_time * w + sum(b * w / (w + decay) for b, decay in zip(betas, decays))

    ours = ([p['beta'] for p in precursors()], [p['lambda'] for p in precursors()],
            inputs()['neutronics']['generation_time_s'])
    theirs = (ornl['yields'], ornl['decay_constants_per_s'], ornl['generation_time_s'])
    factors = [reactivity(t, *ours) / reactivity(t, *theirs) for t in loss['periods_s']]
    return dict(periods_s=loss['periods_s'], factor=factors, loss=[loss['measured'] * f for f in factors])


def loss_entry(cells, core_s, loop_s):
    """Loss of the slab with these transit times. The delayed neutrons that remain effective, each weighted by the
    importance of the cell where it is born, are the total fraction less the loss."""
    loss = circulation_loss(critical_system(cells, core_s, loop_s))
    return dict(core_transit_s=core_s, loop_time_s=loop_s, loss=loss,
                circulating_fraction=inputs()['delayed']['beta_total'] - loss)


@lru_cache
def reactivity_per_absorption(system):
    """Reactivity per unit change (1/cm) of the absorption cross section, by a central difference."""
    sigma_a = absorption(system)
    step = 1.0e-4 * sigma_a
    return (k_eff(system, sigma_a) * (1.0 / k_eff(system, sigma_a - step) - 1.0 / k_eff(system, sigma_a + step))
            / (2.0 * step))


def temperature_feedback(power_MW, r_T, coefficients):
    """Salt and graphite temperatures and their reactivity. The heat always moves with the measured salt flow: a fitted
    residence time belongs to the precursors only."""
    data, thermal = inputs(), inputs()['thermal']
    core_s, loop_s = flow_times()
    heat_rate = thermal['core_rise_power_MW'] * MW / (thermal['core_rise_F'] / F_PER_K)       # W/K, flow times c_p
    alpha = data['channels' if coefficients == 'kerlin' else 'channels_steffy']
    model = feedback.ThermalModel(
        power_W=power_MW * MW, salt_heat_capacity_J_per_K=heat_rate * core_s,
        graphite_heat_capacity_J_per_K=thermal['graphite_heat_capacity_MW_s_per_F'] * MW * F_PER_K,
        conductance_W_per_K=thermal['conductance_MW_per_F'] * MW * F_PER_K,
        salt_power_fraction=thermal['salt_power_fraction'], loop_return_fraction_T=r_T, nodes='cells',
        heat_speed_cm_s=data['geometry']['length_cm'] / core_s, heat_loop_time_s=loop_s)
    return feedback.FeedbackModel(model, feedback.ProductionChannels(alpha['alpha_salt_per_F'] * F_PER_K,
                                                                     alpha['alpha_graphite_per_F'] * F_PER_K))


def absorption_input():
    return noise_sim.absorption_mode('rod', groups=0, unit=noise_sim.CROSS_SECTION_UNIT, coefficient=1.0)


def response(cells, residence_s, power_MW, r_T, mode, coefficients, f_hz):
    """K(f) = (dP/P)/rho: the relative change of the core power per unit of reactivity. residence_s None is the
    residence time of the measured flow."""
    system = critical_system(cells, *flow_times(residence_s))
    if mode == 'absorption':
        source, rho = absorption_input(), reactivity_per_absorption(system)
    else:                                 # a relative change of the fission source is the reactivity itself
        source, rho = noise_sim.fission_mode('production', groups=0, unit=noise_sim.RELATIVE, coefficient=1.0), 1.0
    detector = noise_sim.Detector('core average', kind='uniform', normalization='own')
    result = feedback.kernel(system, temperature_feedback(power_MW, r_T, coefficients), [source], [detector],
                             2.0 * math.pi * np.asarray(f_hz))
    error = max(result['backward_error'].max(), result['thermal_backward_error'].max())
    if error > BACKWARD_ERROR_LIMIT:
        raise RuntimeError(f'a linear solve has the backward error {error:.1e}')
    return result['power'][:, 0] / rho


@lru_cache(maxsize=1)
def exact_static_state(system):
    """The static state of the slab from the exact solution, which the exact response needs."""
    return flowing.static_reference_cell_averages(
        system.medium, system.precursors, system.mesh.length, system.loop_time_s, system.return_fraction, system.mesh,
        sigma_a=absorption(system), left=system.faces[0], right=system.faces[1])


def reference_difference(cells, f_hz):
    """Largest difference, over the cells, between the flux change of the finite volumes and that of the exact solution
    (matrix exponential), relative to the largest flux change; zero power, one frequency."""
    system = critical_system(cells, *flow_times())
    static = exact_static_state(system)
    omega = 2.0 * math.pi * f_hz
    ours = noise_sim.mode_responses(system, [absorption_input()], omega)['delta_phi'][0, 0]
    exact = np.ravel(flowing.harmonic_reference_cell_averages(
        system.medium, system.precursors, system.mesh, omega, system.loop_time_s, system.return_fraction, 1.0,
        sigma_a=static['sigma_a'], root_bracket=static['root_bracket'], left=system.faces[0], right=system.faces[1]))
    return float(np.abs(ours - exact).max() / np.abs(exact).max())


# ---------------------------------------------------------------------------
# Command run
# ---------------------------------------------------------------------------
def solve(task):
    """One piece of work of a process: a function of this module with its arguments."""
    name, arguments = task
    return globals()[name](*arguments)


def solve_curves(cases, map_tasks):
    """Responses of [(arguments before f_hz, f_hz), ...]; each curve is cut into pieces of 50 frequencies."""
    tasks = [('response', (*arguments, f_hz[i:i + 50])) for arguments, f_hz in cases for i in range(0, len(f_hz), 50)]
    pieces = iter(map_tasks(solve, tasks))
    return [np.concatenate([next(pieces) for _ in range(0, len(f_hz), 50)]) for _, f_hz in cases]


def run_checks(cells, curves, f_hz, with_fig03a, map_tasks):
    """The mesh check (three responses at 5 MW with half the cells) and the comparison with the exact solution."""
    fine = [c for c in curves if (c['residence'], c['power_MW'], c['coefficients'], c['input'])
            == ('baseline', 5.0, 'kerlin', 'absorption')]
    coarse = solve_curves([((cells // 2, None, 5.0, c['r_T'], 'absorption', 'kerlin'), f_hz) for c in fine], map_tasks)
    rows = []
    for curve, values in zip(fine, coarse):
        modulus = np.abs(curve_at(curve, f_hz))
        difference = np.abs(modulus - np.abs(values)) / modulus
        worst = int(difference.argmax())
        rows.append((float(difference[worst]), f_hz[worst], curve['r_T']))
    mesh = dict(zip(('largest', 'at_hz', 'r_T'), max(rows)), cells=cells // 2)
    judged = [f for f in f_hz if 2.0 * math.pi * f >= CHECK_FROM]
    differences = list(map_tasks(solve, [('reference_difference', (cells, f)) for f in judged]))
    reference = dict(largest=max(differences), at_hz=judged[int(np.argmax(differences))], from_rad_per_s=CHECK_FROM,
                     frequencies=len(judged))
    return dict(f_hz=f_hz, fig03a=with_fig03a, mesh=mesh, reference=reference)


def curve_at(curve, f_hz):
    """Values of a stored curve at frequencies that it holds."""
    grid = np.asarray(curve['f_hz'])
    index = [int(np.abs(grid - f).argmin()) for f in f_hz]
    if not np.allclose(grid[index], f_hz, rtol=1e-9, atol=0.0):
        raise UsageError('the model was not calculated at a frequency that is needed')
    return (np.asarray(curve['re']) + 1j * np.asarray(curve['im']))[index]


def run_command(args):
    out = Path(args.out)
    refuse_existing(out)
    cells = args.cells
    if cells < 32 or cells % 2:
        raise UsageError('--cells must be an even number of at least 32')
    label, read = reader_frequencies(args.readings, args.release_041)
    short = sorted(set(own_frequencies()).union(*read.values()))
    long = sorted(set(short + curve_frequencies()))

    residence = fitted_residence(cells)
    design = inputs()['loss']['design_times']
    loss = dict(baseline=loss_entry(cells, *flow_times()),
                design=loss_entry(cells, design['core_transit_s'], design['loop_time_s']),
                calibrated=loss_entry(cells, *flow_times(residence)), converted=converted_loss())
    print(f'loss of reactivity {loss["baseline"]["loss"]:.4e}; residence time for the measured loss {residence:.4f} s')

    curves = [dict(residence=name, power_MW=power, r_T=r_T, input=mode, coefficients=coefficients,
                   f_hz=long if is_long else short)
              for name, power, mode, coefficients, is_long, values in CASES for r_T in values]
    with ProcessPoolExecutor(args.jobs) as pool:
        map_tasks = map if args.jobs == 1 else pool.map
        solved = solve_curves([((cells, residence if c['residence'] == 'calibrated' else None, c['power_MW'], c['r_T'],
                                 c['input'], c['coefficients']), c['f_hz']) for c in curves], map_tasks)
        for curve, values in zip(curves, solved):
            curve.update(re=values.real.tolist(), im=values.imag.tolist())
        checks = None
        if args.checks:
            points = sorted(set(own_frequencies() + read.get('tm2318_fig03a', [])))
            checks = run_checks(cells, curves, points, 'tm2318_fig03a' in read, map_tasks)
    write_json(out / 'model.json', dict(format='msre-void-model/1', description=DESCRIPTION, cells=cells,
                                        inputs_sha256=sha256(INPUTS), readings=label, loss=loss, residence_s=residence,
                                        curves=curves, checks=checks))
    if checks:
        for name in ('mesh', 'reference'):
            print(f'check {name}: largest difference {checks[name]["largest"]:.3e}, limit {CHECK_LIMIT:.0e}')
        return int(max(checks['mesh']['largest'], checks['reference']['largest']) > CHECK_LIMIT)
    return 0


# ---------------------------------------------------------------------------
# Command records
# ---------------------------------------------------------------------------
def power_response(model):
    """K(f) at the harmonics of the sawtooth, from model.json: all that the records take from the model."""
    spec = inputs()['records']
    curve = next(c for c in model['curves'] if (c['residence'], c['power_MW'], c['r_T'], c['input'], c['coefficients'])
                 == ('baseline', spec['power_MW'], spec['r_T'], 'absorption', 'kerlin'))
    return curve_at(curve, harmonics(range(1, spec['harmonics'] + 1)))


def pressure_response(model):
    """G(f) at the same harmonics for the true void fraction."""
    spec, void = inputs()['records'], inputs()['void']
    scale = void['coefficient_per_unit_void_fraction'] * spec['truth_void_fraction'] / void['pressure_psia']
    return scale * power_response(model)


def line_power(G):
    """Mean square of the flux at the fundamental: the sawtooth of height h has the amplitudes h/(pi n)."""
    return float(abs(G[0]) ** 2 * inputs()['records']['sawtooth_height_psi'] ** 2 / (2.0 * math.pi ** 2))


def flux_background(G, snr):
    """Spectral density (1/Hz) of the flux without the test: the line power is snr times the density times the
    bandwidth of the analyzer."""
    return line_power(G) / (snr * inputs()['records']['snr_bandwidth_hz'])


@lru_cache(maxsize=1)
def signal_with_test(G):
    """Pressure p(t) = -(h/pi) sum_n sin(omega_n t)/n and the flux that it causes, without noise."""
    spec = inputs()['records']
    n = np.arange(1, spec['harmonics'] + 1)
    line = 1j * spec['sawtooth_height_psi'] / (math.pi * n)   # p = Re sum_n line_n exp(i omega_n t)
    spectrum = np.zeros((2, spec['samples'] // 2 + 1), dtype=complex)
    spectrum[:, spec['fourier_bin_per_harmonic'] * n] = 0.5 * spec['samples'] * np.stack([line, line * np.array(G)])
    return np.fft.irfft(spectrum, n=spec['samples'])


def background(flux_density, seed):
    """Noise of the pressure gauge and of the flux, independent and white within a band: every Fourier coefficient of
    the band is complex normal. msrnoise.synthesis.synthesize_csd gives the same record, but checks every bin."""
    spec = inputs()['records']
    samples, rate, (lo, hi) = spec['samples'], spec['sampling_hz'], spec['noise_band_hz']
    f_hz = synthesis.fft_grid(rate, samples)['f_hz']
    band = (f_hz >= lo) & (f_hz <= hi)
    z = np.random.default_rng(seed).standard_normal((np.count_nonzero(band), 2, 2))   # bin, channel, real and imaginary
    densities = np.array([spec['pressure_noise_psi2_per_hz'], flux_density])           # one-sided, per Hz
    spectrum = np.zeros((2, f_hz.size), dtype=complex)
    spectrum[:, band] = (np.sqrt(densities * samples * rate / 4.0) * (z[..., 0] + 1j * z[..., 1])).T
    return np.fft.irfft(spectrum, n=samples)


def estimates(test, quiet):
    """The estimators at six harmonics from a record with the test and one without, each (pressure, flux):

    E1  |G|^2 as the line power of the flux, less that of the record without the test, over that of the pressure
    E2  cross spectral density over the density of the pressure, averaged over overlapping windows
    E3  ratio of the Fourier coefficients
    """
    spec = inputs()['records']
    n = np.array(spec['estimator_harmonics'])
    bins = spec['fourier_bin_per_harmonic'] * n
    X, X_quiet = np.fft.rfft(test)[:, bins], np.fft.rfft(quiet)[:, bins]
    power, power_quiet = (2.0 / spec['samples'] ** 2 * np.abs(x) ** 2 for x in (X, X_quiet))
    spectra = synthesis.welch_csd(test, spec['sampling_hz'], spec['welch_samples'])['S_hat']      # E[Y_i conj(Y_j)]
    S = spectra[spec['welch_bin_per_harmonic'] * n]
    difference = power[1] - power_quiet[1]
    return dict(E1=difference / power[0], E2=S[:, 1, 0] / S[:, 0, 0], E3=X[1] / X[0], difference=difference,
                coherence=np.abs(S[:, 1, 0]) ** 2 / (S[:, 0, 0].real * S[:, 1, 1].real))


def replicate(G, snr, seed, number):
    """Estimates of one pair of records; replicate `number` is the same whatever the number of replicates."""
    seeds = np.random.SeedSequence(seed).spawn(number + 1)[number].spawn(2)
    test, quiet = (background(flux_background(G, snr), s) for s in seeds)
    return estimates(signal_with_test(G) + test, quiet)


def mean_and_sd(values):
    """Mean, standard deviation (n - 1), and number; null where there are too few values."""
    n = len(values)
    return (float(np.mean(values)) if n else None), (float(np.std(values, ddof=1)) if n > 1 else None), n


def relative_scatter(values):
    """Standard deviation (n - 1) over the mean of each row."""
    return np.std(values, axis=1, ddof=1) / np.mean(values, axis=1)


def summarize(G, snr, seed, results):
    """The entry of one signal-to-noise ratio in records.json."""
    data = {name: np.stack([r[name] for r in results]) for name in results[0]}
    truth = np.abs(np.array(G)[np.array(inputs()['records']['estimator_harmonics']) - 1])
    positive = data['E1'] >= 0.0
    void = dict(E1=np.sqrt(np.where(positive, data['E1'], 0.0)) / truth, E2=np.abs(data['E2']) / truth,
                E3=np.abs(data['E3']) / truth)                # V/V_true: the void fraction is proportional to |G|
    estimators = {}
    for name, ratio in void.items():
        rows = [mean_and_sd(ratio[positive[:, j], j] if name == 'E1' else ratio[:, j]) for j in range(truth.size)]
        estimators[name] = dict(zip(('mean', 'sd', 'n'), map(list, zip(*rows))))
    coherence = [mean_and_sd(column) for column in data['coherence'].T]

    used = positive[:, 0]
    spread = relative_scatter(np.stack([void[name][used, 0] for name in void], axis=1))
    differences = dict(E1_line=(data['difference'][:, 0] - line_power(G), line_power(G)))
    for name in ('E2', 'E3'):
        error = data[name][:, 0] - G[0]
        differences[f'{name}_real'], differences[f'{name}_imag'] = (error.real, abs(G[0])), (error.imag, abs(G[0]))
    tests = {}
    for name, (values, scale) in differences.items():
        mean, sd, n = mean_and_sd(values)
        error = None if sd is None else sd / math.sqrt(n)
        tests[name] = dict(mean=mean, standard_error=error, t=mean / error if error else None, scale=float(scale))
    return dict(snr=snr, seed=seed, flux_background_per_hz=flux_background(G, snr), estimators=estimators,
                coherence=dict(mean=[c[0] for c in coherence], sd=[c[1] for c in coherence]),
                negative_E1_fraction=np.mean(~positive, axis=0).tolist(),
                spread_fundamental=dict(n=int(used.sum()), median=float(np.median(spread)) if used.any() else None,
                                        largest=float(spread.max()) if used.any() else None),
                scatter_E2_median={f'first{k}': float(np.median(relative_scatter(void['E2'][:, :k])))
                                   for k in (3, 4, 5)},
                differences_fundamental=tests)


def read_model(directory):
    path = Path(directory) / 'model.json'
    if not path.is_file():
        raise UsageError(f'{path} is missing; make it with: msre_void_model.py run --out {directory}')
    model = json.loads(path.read_text(encoding='utf-8'))
    if model.get('format') != 'msre-void-model/1':
        raise UsageError(f'{path}: not a file of format msre-void-model/1')
    if model['inputs_sha256'] != sha256(INPUTS):
        raise UsageError(f'{path} was made with other inputs than the present {INPUTS.name}; repeat '
                         '`msre_void_model.py run`')
    return model


def records_command(args):
    out, spec = Path(args.out), inputs()['records']
    refuse_existing(out)
    if args.replicates < 1:
        raise UsageError('--replicates must be at least 1')
    model = read_model(args.model)
    K = power_response(model)
    source = dict(model_cells=model['cells'], response=dict(
        f_hz=harmonics(range(1, spec['harmonics'] + 1)), re=K.real.tolist(), im=K.imag.tolist()))
    G = tuple(pressure_response(model).tolist())
    studies = []
    with ProcessPoolExecutor(args.jobs) as pool:
        map_tasks = map if args.jobs == 1 else pool.map
        for study in spec['studies']:
            tasks = [('replicate', (G, study['snr'], study['seed'], r)) for r in range(args.replicates)]
            studies.append(summarize(G, study['snr'], study['seed'], list(map_tasks(solve, tasks))))
            print(f'signal-to-noise ratio {study["snr"]:g}: {args.replicates} replicates')
    write_json(out / 'records.json', dict(format='msre-void-records/1', inputs_sha256=sha256(INPUTS), **source,
                                          replicates=args.replicates, harmonics=spec['estimator_harmonics'],
                                          studies=studies))
    return 0


# ---------------------------------------------------------------------------
# Command coefficient
# ---------------------------------------------------------------------------
def thin_salt(materials):
    """Thin the salt of an OpenMC materials tree in place: the salt material, whose nuclides are relative to its
    density, and the salt part of the homogenized sample baskets, whose nuclides are atom densities. All fluorine of
    the baskets is in their salt, so fluorine gives the salt part of every other nuclide."""
    spec = inputs()['void_coefficient_runs']
    factor = spec['salt_factor']
    by_id = {int(m.get('id')): m for m in materials.iter('material')}
    salt, basket = by_id[spec['salt_material']], by_id[spec['basket_material']]
    if salt.find('density').get('units') != 'g/cm3' or basket.find('density').get('units') != 'sum':
        raise UsageError('the densities of the salt and of the sample baskets are not in the expected units')
    density = salt.find('density')
    density.set('value', repr(float(density.get('value')) * factor))
    share = {n.get('name'): float(n.get('ao')) for n in salt.iter('nuclide')}
    nuclides = {n.get('name'): n for n in basket.iter('nuclide')}
    salt_atoms = float(nuclides['F19'].get('ao')) / share['F19']
    for name, part in share.items():
        value = float(nuclides[name].get('ao')) - (1.0 - factor) * part * salt_atoms
        nuclides[name].set('ao', repr(value))


def decks_command(args):
    """Input of two OpenMC runs: the reactor as built and with all salt thinned."""
    out = Path(args.out)
    refuse_existing(out)
    settings = ET.parse(DECK / 'settings.xml')
    inactive = int(settings.find('inactive').text)
    if args.particles < 1 or args.seed < 1 or args.batches < inactive + 5:
        raise UsageError(f'--particles and --seed must be positive, --batches at least {inactive + 5} '
                         f'({inactive} batches are inactive)')
    for number, name in enumerate(('full', 'thin')):
        shutil.copytree(DECK, out / name)
        settings.find('particles').text = str(args.particles)
        settings.find('batches').text = str(args.batches)
        seed = settings.find('seed')
        if seed is None:
            seed = ET.SubElement(settings.getroot(), 'seed')
        seed.text = str(args.seed + number)
        settings.write(out / name / 'settings.xml', encoding='utf-8', xml_declaration=True)
    materials = ET.parse(DECK / 'materials.xml')
    thin_salt(materials)
    materials.write(out / 'thin/materials.xml', encoding='utf-8', xml_declaration=True)
    print(f'written: {out}/full and {out}/thin; run openmc in each, then: msre_void_model.py coefficient read '
          f'--full {out}/full/statepoint.{args.batches}.h5 --thin {out}/thin/statepoint.{args.batches}.h5 --out FILE')
    return 0


def void_coefficient(k_full, u_full, k_thin, u_thin, salt_factor):
    """(coefficient, uncertainty): d ln k/d ln(salt density), which is the loss of reactivity per unit void fraction."""
    width = math.log(1.0 / salt_factor)
    return math.log(k_full / k_thin) / width, math.hypot(u_full / k_full, u_thin / k_thin) / width


def combined_k(statepoint):
    import h5py                                               # needed by this command only
    if not Path(statepoint).is_file():
        raise UsageError(f'{statepoint} is missing; first run OpenMC on both inputs of msre_void_model.py coefficient '
                         'decks')
    if not h5py.is_hdf5(statepoint):
        raise UsageError(f'{statepoint}: not an HDF5 file; a statepoint of OpenMC is expected')
    with h5py.File(statepoint, 'r') as data:
        if 'k_combined' not in data:
            raise UsageError(f'{statepoint}: no combined k; is it a statepoint of an eigenvalue run?')
        k, uncertainty = (float(x) for x in data['k_combined'][()])
    if not (math.isfinite(k) and math.isfinite(uncertainty) and k > 0 and uncertainty > 0):
        raise UsageError(f'{statepoint}: k = {k} +- {uncertainty} is not usable')
    return k, uncertainty


def read_command(args):
    refuse_existing(args.out)
    full, thin = combined_k(args.full), combined_k(args.thin)
    if thin[0] >= full[0]:
        raise UsageError('k with thinned salt is not below k as built; are --full and --thin exchanged?')
    factor = inputs()['void_coefficient_runs']['salt_factor']
    value, uncertainty = void_coefficient(*full, *thin, factor)
    write_json(args.out, dict(format='msre-void-coefficient/1', inputs_sha256=sha256(INPUTS), salt_factor=factor,
                              k_full=full[0], k_full_uncertainty=full[1], k_thin=thin[0], k_thin_uncertainty=thin[1],
                              coefficient=value, uncertainty=uncertainty))
    print(f'magnitude of the void coefficient: {value:.4f} +- {uncertainty:.4f} dk/k per unit void fraction')
    return 0


# ---------------------------------------------------------------------------
def parser():
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = top.add_subparsers(dest='command', required=True)

    run = commands.add_parser('run', help='reactivity loss, residence time, and responses')
    run.add_argument('--out', required=True, metavar='DIR', help='new directory for model.json')
    source = run.add_mutually_exclusive_group()
    source.add_argument('--readings', metavar='FILE', help='your readings of the figures; the model is also calculated '
                        'at their frequencies (form: configs/void/readings_example.yaml)')
    source.add_argument('--release-041', metavar='DIR', help='checkout of the tag v0.4.1, for the frequencies of its '
                        'digitized figures')
    run.add_argument('--cells', type=int, default=inputs()['geometry']['cells'],
                     help='mesh cells (default %(default)s)')
    run.add_argument('--jobs', type=int, default=1, metavar='N', help='processes (default 1)')
    run.add_argument('--checks', action='store_true',
                     help='also compare with half the cells, and with the exact solution without feedback')
    run.set_defaults(function=run_command)

    records = commands.add_parser('records', help='synthetic records and the three estimators')
    records.add_argument('--model', required=True, metavar='DIR', help='directory with model.json')
    records.add_argument('--out', required=True, metavar='DIR', help='new directory for records.json')
    records.add_argument('--replicates', type=int, default=inputs()['records']['replicates'],
                         help='per signal-to-noise ratio (default %(default)s)')
    records.add_argument('--jobs', type=int, default=1, metavar='N', help='processes (default 1)')
    records.set_defaults(function=records_command)

    coefficient = commands.add_parser('coefficient', help='void coefficient from two OpenMC runs')
    steps = coefficient.add_subparsers(dest='step', required=True)
    decks = steps.add_parser('decks', help='write the input of the two runs')
    decks.add_argument('--out', required=True, metavar='DIR', help='new directory for full/ and thin/')
    decks.add_argument('--particles', type=int, default=100000, help='per batch (default %(default)s)')
    decks.add_argument('--batches', type=int, default=250, help='with the inactive ones (default %(default)s)')
    decks.add_argument('--seed', type=int, default=1, help='of full; thin gets the next one (default %(default)s)')
    decks.set_defaults(function=decks_command)
    read = steps.add_parser('read', help='coefficient from the two statepoints')
    read.add_argument('--full', required=True, metavar='STATEPOINT', help='of the run as built')
    read.add_argument('--thin', required=True, metavar='STATEPOINT', help='of the run with thinned salt')
    read.add_argument('--out', required=True, metavar='FILE', help='new JSON file')
    read.set_defaults(function=read_command)
    return top


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        if getattr(args, 'jobs', 1) < 1:
            raise UsageError('--jobs must be at least 1')
        return args.function(args)
    except (UsageError, OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as error:
        print(f'error: {type(error).__name__}: {error}' if not isinstance(error, UsageError) else f'error: {error}',
              file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
