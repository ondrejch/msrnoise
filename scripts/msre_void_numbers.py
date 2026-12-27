#!/usr/bin/env python3
"""Every number of the study of the helium void fraction in the MSRE, beside its recomputed value.

    msre_void_numbers.py --out DIR [--model DIR] [--records DIR] [--coefficient FILE]
                         [--readings FILE | --release-041 DIR]

The script does the arithmetic of the two ORNL reports (ORNL-TM-2315, ORNL-TM-2318) from their printed numbers, the
refits to their figures, and the check of the later test with 233U fuel, and combines them with the results of
``msre_void_model.py``. It compares each value with the digits printed in the paper; the list of numbers is
``configs/void/paper_numbers.json``. Without any option it still does everything that needs printed numbers only.

--model DIR          output of ``msre_void_model.py run``
--records DIR        output of ``msre_void_model.py records``
--coefficient FILE   output of ``msre_void_model.py coefficient read``
--release-041 DIR    a checkout of the tag v0.4.1 of this repository, for example from ``git worktree add
                     ../msrnoise-0.4.1 v0.4.1``. It holds nine digitized figures; the script checks their sha256.
--readings FILE      your own readings of the figures, in the form of ``configs/void/readings_example.yaml``. They are
                     printed beside the values of the paper and never judged.

A number whose input is absent is "input missing", never agreeing. Numbers transcribed from the reports and settings
(chosen or copied values) are compared too, but counted apart. With an example file nothing is compared.

DIR of ``--out`` must not exist. It receives ``table.txt``, ``table.json``, and the values of the four figures of the
paper, ``figure-1.csv`` to ``figure-4.csv``.
Exit status: 0 every judged number agrees, 1 one does not (the table is written), 2 invalid input.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import yaml
from scipy import integrate, special, stats

CONFIG = Path(__file__).resolve().parents[1] / 'configs' / 'void'
NUMBERS_FORMAT = 'msre-void-paper-numbers/1'
OUTPUT_FORMAT = 'msre-void-numbers/1'

PSI_KPA = 6.894757293168
GAS_CONSTANT = 82.0573                    # cm^3 atm/(mol K)
LB_FT3 = 16.018463373960142               # kg/m^3
READING = 0.015                           # reading uncertainty of an ordinate of a figure, decade
FREQUENCY = 0.01                          # reading uncertainty of a frequency of a figure, decade
K_READ = 588.849, 397.826                 # calculated curve of Fig. 3a of ORNL-TM-2318 at 0.025 and 0.050 Hz, and
F_READ = 17.9748, 24.2826                 # its Fig. 4, Model A: readings that the paper uses before it rounds them
SALT_HEAT = 0.47                          # Btu/(lb degF), heat capacity of the fuel salt; ORNL-TM-728, Table 2.1
CORE_HEAT = 4.19                          # MW s/degF, the same of the salt in the core; Kerlin et al., Table I
BIN = 15 / 128                            # Hz, spacing of the bins of the histograms of ORNL-TM-2315
HALF = Fraction(1, 2) * (1 + Fraction(1, 10**6))    # half of the last printed digit, with room for roundoff
FEWEST_REPLICATES = 32                    # below this number nothing from the records is judged
LARGEST_COEFFICIENT_ERROR = 0.02          # above this uncertainty the void coefficient is not judged

SCHEMES = (                               # name here, name in the table of void fractions, table of measured moduli
    ('analog', 'analog', None), ('cpsd', 'd_analog_cpsd', 'tm2318_table1'),
    ('fourco', 'fourco', 'tm2318_table2'), ('cabs', 'cabs', 'tm2318_table3'))
FIRST = '0.025'                           # Hz, fundamental of the sawtooth, as printed
F1 = float(FIRST)
RETURNS = {'rT0': 0.0, 'rT0.5': 0.5, 'rT1': 1.0}
SCALE = 'tm2315_page27_abscissa_scale'
KAPPA = {'V0_0': 'tm2315_page27_fit_v0_0', 'V0_0.1': 'tm2315_page27_fit_v0_0p1'}
ESTIMATORS = ('E1', 'E2', 'E3')

# Settings that no input file holds: limits that we chose, and values that the paper quotes without using them.
LIMITS = """
arithmetic.above_3_percent.limit = 3 | kappa.V0.low = 0 | kappa.printed.ratio = 1 | responses.R_A.0.025Hz = 1
sidedness.density = 2 | ratio.calculated = 1 | slab.groups = 1 | extrema.below = 0.2 | limit.frequency = 4
checks.mesh.limit = 0.02 | checks.reference.from = 0.01 | exchange.void = 0.03 | sound.void.high = 0.2
fig3a.from = 0.007 | fig13.high.from = 0.06 | fig13.high.to = 0.13 | fig13.low.from = 0.003 | fig13.low.to = 0.024
recovery.power.limit = 1e-12 | recovery.modulus.limit = 1e-10 | detection.tests = 5 | detection.level = 5
shape.reference = 1 | shape.low = 0.2 | shape.high = 4 | engel.bowl = 19.7 | engel.upstream = 46.1
engel.downstream = 32.7"""    # psia; ORNL-TM-3464, Table 4, p. 53
# Values that the paper copies from msre_slab.yaml (a path), from msre_printed.yaml (@item, or @item:k for its value k),
# or from msre_loop_pressures.yaml (#key).
COPIED = """
fundamental = frequencies.fundamental_hz | bins.width = frequencies.bin_width_hz | bins.last = frequencies.band_bins.1
bins.first = frequencies.band_bins.0 | sawtooth.height = @tm2318_page22_rise | draws.number = calibration_draws.draws
bins.band.lowest = @tm2315_page16_npsd_band | bins.band.highest = @tm2315_page16_npsd_band:1 | power.8 = powers_MW.2
joint.V0.bound = calibration_draws.minimum_void_bounds.1 | draws.limit = calibration_draws.minimum_void_limit
draws.factor.lowest = calibration_draws.factor.0 | draws.factor.highest = calibration_draws.factor.1
fig7.pressure = @tm2315_page19_pressure_high | spectra.limit = @tm2315_page15_fall_band:1 | slab.D = neutronics.D_cm
void_coefficient.quoted = @tm2315_page4_void_reactivity | spectra.void.high = @tm2315_page17_fig4_void_high
spectra.void.low = @tm2315_page17_fig4_void_low | coefficient.quoted = void.coefficient_per_unit_void_fraction
cover_gas.gauge = @tm2315_page19_pressure_normal | slab.length = geometry.length_cm | slab.cells = geometry.cells
checks.mesh.cells = geometry.cells_coarse | slab.nu_sigma_f = neutronics.nu_sigma_f_per_cm | slab.power = powers_MW.1
slab.beta = delayed.beta_total | slab.generation_time = neutronics.generation_time_s | loss.measured = loss.measured
slab.salt_power = thermal.salt_power_fraction | slab.core_time = flow.core_transit_s
slab.heat.power = thermal.core_rise_power_MW | slab.heat.rise = thermal.core_rise_F | slab.loop_time = flow.loop_time_s
loss.design.core_time = loss.design_times.core_transit_s | loss.periods.shortest = loss.periods_s.0
loss.periods.longest = loss.periods_s.3 | records.samples = records.samples | pressure.233U = test_8MW.pressure_psia
test8.coefficient = test_8MW.density_coefficient | design.power = #power | article.fit.A = test_8MW.fit_model_A_percent
article.fit.B = test_8MW.fit_model_B_percent | article.known = test_8MW.known_void_percent
exchange.henry = helium_exchange.henry_mol_per_cm3_atm | exchange.diameter.small = helium_exchange.diameters_mil.0
exchange.diameter = helium_exchange.diameters_mil.1 | exchange.diameter.large = helium_exchange.diameters_mil.2
exchange.k.low = helium_exchange.mass_transfer_ft_per_h.0 | exchange.k.high = helium_exchange.mass_transfer_ft_per_h.1
records.rate = records.sampling_hz | design.flow = #flow | records.harmonics = records.harmonics
records.replicates = records.replicates | welch.length = records.welch_samples
records.pressure_density = records.pressure_noise_psi2_per_hz | records.bandwidth = records.snr_bandwidth_hz
records.snr.high = records.studies.0.snr | records.snr.low = records.studies.1.snr | design.temperature = #temperature
printed.analog.modulus = @tm2318_page33_g_analog | printed.reference_void = @tm2318_page40_vf_ref
chain.full_power = @tm2318_page33_npsd_eq49 | chain.pressure_power = @tm2318_page33_ppsd_used
means.A.reported = @tm2318_page39_mean_model_A | means.B.reported = @tm2318_page39_mean_model_B
delayed.static = @tm2318_page17_beta_static | delayed.loss = @tm2318_page17_circulating_loss
delayed.loss.uncertainty = @tm2318_page17_circulating_loss:1 | curves.exception.V0 = @tm2315_page27_v0_assumed
kappa.printed.V0_0 = @tm2315_page27_fit_v0_0 | kappa.printed.V0_0.1 = @tm2315_page27_fit_v0_0p1
accuracy = @tm2315_page26_dv_accuracy | fig7.printed = @tm2315_page19_factor_9psig | design.inlet = #reactor_inlet
core_pressure.engel = void.pressure_core_later_psia | engel.bottom = printed_by_authors.engel_steffy_core_psia.0
engel.top = printed_by_authors.engel_steffy_core_psia.1 | design.outlet = #reactor_outlet
design.distributor = #distributor_inlet | design.height.vessel = #vessel_height | design.height.core = #graphite_height
design.density.first = #thorium_uranium | design.density.second = #highly_enriched
design.density.partial = #partially_enriched"""
# Numbers that the paper repeats with another meaning or in another place.
REPEATED = """
identity.model_A = printed.model_A.modulus.0.025Hz | identity.model_B = printed.model_B.modulus.0.025Hz
second.coherence.cabs = printed.cabs.coherence.0.050Hz | second.coherence.cpsd = printed.cpsd.coherence.0.050Hz
matching.authors.B = equal_pressure.B | range.lowest = void.calculated.24.177 | range.highest = void.measured.37.9
range.calculated.highest = void.calculated.37.9 | range.measured.lowest = void.measured.24.177
correction.void = correction.B.after | pressure.upper.short = pressure.upper | fig3.minima = loop.frequency
conclusions.pressure = pressure.estimate | detection.bound.short = detection.bound
conclusions.residence = residence.time | modulus.fundamental.lowest = modulus.rT0
modulus.fundamental.highest = modulus.rT1 | conclusions.void.baseline.lowest = void.baseline.24.177.rT1
conclusions.void.baseline.highest = void.baseline.37.9.rT0 | conclusions.noise.lowest = noise.density.V0_0.1.24.177
conclusions.void.calibrated.lowest = void.calibrated.24.177.rT1 | bias.sixth = results.mean.n6.lowest
conclusions.void.calibrated.highest = void.calibrated.37.9.rT0 | conclusions.noise.highest = noise.density.V0_0.24.177
results.bias.n6.snr1.lowest = bias.snr1.n6.E3.exact | results.bias.n6.snr1.highest = bias.snr1.n6.E2.exact
verified.curve.lowest = fig3a.curve.lowest | verified.curve.highest = fig3a.curve.highest"""
WINDOWS = (0.05, 0.08, 0.12, 0.15, 0.20, 0.25, 0.30)      # half widths tried for the gains of the later test

# Where the files of v0.4.1 hold the curves: panel, then the kind and the name of the points.
RELEASE = {
    'tm2315_fig04': ('main', {'void_0.30': ('point_sets', 'vf030'), 'void_0.095': ('point_sets', 'vf0095')}),
    'tm2315_fig07': ('main', {'pressure_9_psig': ('point_sets', 'p9psig')}),
    'tm2315_fig08': ('main', {'maximum_void': ('histograms', 'max_void'), 'minimum_void': ('histograms', 'min_void')}),
    'tm2315_fig10': ('main', {'points_V0_0': ('point_sets', 'v0_0'), 'points_V0_0.1': ('point_sets', 'v0_0p1'),
                              'drawn_V0_0': ('curves', 'v0_0'), 'drawn_V0_0.1': ('curves', 'v0_0p1')}),
    'tm2318_fig03a': ('modulus', {'calculated': ('curves', 'calculated'), 'measured': ('point_sets', 'experimental')}),
    'tm2318_fig09': ('main', {'without_test': ('point_sets', 'b_without')}),
    'kerlin1971_fig13': ('gain', {'calculated': ('curves', 'theory'), 'measured': ('point_sets', 'cabs')}),
    'kerlin1971_fig14': ('gain', {'measured': ('point_sets', 'fourco_cabs_cpsd')})}

class InputError(Exception):
    """Invalid input: exit status 2."""

class Missing(Exception):
    """An optional input is absent or does not hold what a number needs."""

def require(found, what: str):
    """Raise Missing unless an input holds what a number needs."""
    if not found:
        raise Missing(what)

class Point(NamedTuple):
    x: float
    y: float
    flagged: bool = False

class Curve(NamedTuple):
    points: list
    ux: float | None = None               # reading uncertainties in the units of the axes (decades on a
    uy: float | None = None               # logarithmic axis); None for the reader's own readings
    def clear(self) -> list:
        return [p for p in self.points if not p.flagged]

class Sample(NamedTuple):
    """A result of the synthetic records. ``spread`` times (1/R + 1/1024)^(1/2) is the standard error of its
    difference from the value of the paper with R replicates; None: compared at 1024 replicates only."""
    value: float
    spread: float | None = None

# Input files ---------------------------------------------------------------------------------------------------------
def read_bytes(path: Path, hint: str = '') -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise InputError(f'{path}: {exc.strerror}{hint}') from exc

def load(path: Path, form: str | None = None, hint: str = ''):
    """The data of a YAML or JSON file with the key ``format: form``; ``hint`` says how to get a missing one."""
    try:
        data = (json.loads if path.suffix == '.json' else yaml.safe_load)(read_bytes(path, hint))
    except (ValueError, yaml.YAMLError) as exc:
        raise InputError(f'{path}: not valid: {exc}') from exc
    if not isinstance(data, dict) or (form is not None and data.get('format') != form):
        raise InputError(f'{path}: `format: {form}` expected')
    return data

def decimal(text: str) -> Decimal:
    """A printed decimal number, such as 0.0650 or 4.34 x 10^-6."""
    try:
        return Decimal(text.replace(' x 10^', 'e'))
    except (InvalidOperation, AttributeError) as exc:
        raise InputError(f'not a printed decimal number: {text!r}') from exc

def number(text: str) -> Fraction:
    """A printed number, or a printed ratio such as 15/128, as a fraction."""
    above, slash, below = text.partition('/')
    return Fraction(decimal(above)) / Fraction(decimal(below if slash else '1'))

class Printed:
    """The transcribed tables and single values of the two reports."""
    def __init__(self, path: Path):
        data = load(path)
        self.tables = {name: {row[0]: dict(zip(t['columns'], row)) for row in t['rows']}
                       for name, t in data['tables'].items()}
        # some copies of the file shorten "page" in the identifiers to "p"
        self.items = {re.sub(r'_p(?=\d)', '_page', i['id']): i['value'] for i in data['items']}
    def text(self, name: str, k: int = 0) -> str:
        return self.items[name][k]
    def value(self, name: str, k: int = 0) -> float:
        return float(number(self.items[name][k]))
    def modulus(self, scheme: str, f: str) -> str | None:
        """Printed measured modulus, 1/psi, of a scheme at a printed frequency."""
        if scheme == 'analog':
            return self.text('tm2318_page33_g_analog') if f == FIRST else None
        table = self.tables[next(t for s, _, t in SCHEMES if s == scheme)]
        return table[f]['G'] if f in table else None

def release_figures(root: Path, slab: dict) -> dict:
    """The figures of a checkout of v0.4.1, after a check of their sha256."""
    out: dict = {}
    for name, entry in slab['figures'].items():
        path = root / entry['path']
        raw = read_bytes(path, '; --release-041 takes a checkout of the tag v0.4.1')
        if hashlib.sha256(raw).hexdigest() != entry['sha256']:
            raise InputError(f'{path}: not the file of v0.4.1 (sha256 differs)')
        if name not in RELEASE:                 # Fig. 11 of ORNL-TM-2318: checked, no number uses it
            continue
        panel_id, curves = RELEASE[name]
        panel = next(p for p in yaml.safe_load(raw)['panels'] if p['id'] == panel_id)
        for curve, (kind, key) in curves.items():
            data = next(s for s in panel[kind] if s['id'] == key)
            if kind == 'histograms':
                points = [Point(b['k'] * BIN, b['y_value'], b['ambiguous']) for b in data['bins'] if 'y_value' in b]
            else:
                rows = data['points'] if kind == 'point_sets' else data['reading']['nodes']
                points = [Point(float(p.get('omega', p.get('x_value'))), float(p.get('gain', p.get('y_value'))),
                                bool(p['ambiguous'])) for p in rows if not p.get('missing')]
            u = data['reading']['uncertainty']
            out.setdefault(name, {})[curve] = Curve(sorted(points), u['x'], u['y'])
    return out

def own_figures(path: Path) -> tuple[dict, bool]:
    """The reader's readings, and whether the file is still the example with invented numbers."""
    data = load(path, 'msre-void-readings/1')
    example, figures, out = data.get('example', False), data.get('figures'), {}
    if not isinstance(example, bool) or not isinstance(figures, dict) or not figures:
        raise InputError(f'{path}: `figures` (and `example: true` or nothing) expected')
    for name, figure in figures.items():
        if name not in RELEASE:
            raise InputError(f'{path}: unknown figure {name!r}; known are {", ".join(RELEASE)}')
        try:
            curves = {key: [Point(float(x), float(y)) for x, y in rows] for key, rows in figure['curves'].items()}
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise InputError(f'{path}: {name}: `curves` with lists of pairs of numbers expected') from exc
        if set(curves) != set(RELEASE[name][1]):
            raise InputError(f'{path}: {name}: `curves` must hold {", ".join(RELEASE[name][1])}')
        for key, points in curves.items():
            x = [p.x for p in points]
            if (not all(math.isfinite(z) for p in points for z in p[:2]) or not x or x != sorted(x) or x[0] <= 0
                    or (name != 'tm2315_fig10' and min(p.y for p in points) <= 0)):
                raise InputError(f'{path}: {name}: {key}: finite pairs with positive, ascending abscissas and positive '
                                 'ordinates expected')
        out[name] = {key: Curve(points) for key, points in curves.items()}
    return out, example

class Model:
    """Curves of |K|, the response of the relative power to reactivity, from ``msre_void_model.py run``."""
    def __init__(self, directory: Path, inputs_sha256: str):
        path = directory / 'model.json'
        data = load(path, 'msre-void-model/1', f'; make it with msre_void_model.py run --out {directory}')
        if data.get('inputs_sha256') != inputs_sha256:
            raise InputError(f'{path}: made with another msre_slab.yaml; repeat `msre_void_model.py run`')
        try:
            self.cells, self.loss, self.checks, self.residence = (
                data[k] for k in ('cells', 'loss', 'checks', 'residence_s'))
            self.curves = {}
            for c in data['curves']:
                f, re_, im = (np.array(c[k], dtype=float) for k in ('f_hz', 're', 'im'))
                key = (c['residence'], float(c['power_MW']), float(c['r_T']), c['input'], c['coefficients'])
                self.curves[key] = f, re_ + 1j * im
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError(f'{path}: not a complete model file: {exc!r}') from exc
    def curve(self, r_t=0.5, residence='baseline', power=5.0, source='absorption', coefficients='kerlin'):
        if (key := (residence, power, r_t, source, coefficients)) not in self.curves:
            raise InputError(f'model.json lacks the curve {key}')
        f, k = self.curves[key]
        return f, np.hypot(k.real, k.imag)
    def gave(self, f_hz, re, im) -> bool:
        """Whether records that used this K(f) belong to the model; between machines K changes by less than 1e-9."""
        (grid, _), k = self.curve(), self.curves['baseline', 5.0, 0.5, 'absorption', 'kerlin'][1]
        i = [int(np.argmin(np.abs(grid - f))) for f in f_hz]
        return bool(i) and np.allclose((grid[i], k[i]), (f_hz, np.array(re) + 1j * np.array(im)), 1e-9, 0)
    def at(self, f: float, r_t=0.5, **case) -> float:
        """|K| at a frequency of the file; nothing is interpolated."""
        grid, k = self.curve(r_t, **case)
        i = int(np.argmin(np.abs(grid - f)))
        if abs(grid[i] - f) > 1e-9 * f:
            raise Missing('model at the frequencies of this figure (run the model with the same readings)')
        return float(k[i])

# Arithmetic with rounding intervals, and small numerical tools -------------------------------------------------------
class Interval(NamedTuple):
    """Closed interval of positive rational numbers."""
    low: Fraction
    high: Fraction
    @property
    def middle(self) -> Fraction:
        return (self.low + self.high) / 2
    def __mul__(self, other):
        return Interval(self.low * other.low, self.high * other.high)
    def __truediv__(self, other):
        return Interval(self.low / other.high, self.high / other.low)
    def meets(self, other) -> bool:
        return self.low <= other.high and other.low <= self.high
    def root(self) -> float:
        """Midpoint of the interval of the square roots."""
        return (float(self.low)**0.5 + float(self.high)**0.5) / 2

def rounded(text: str) -> Interval:
    """All numbers that round to a printed one."""
    d = decimal(text)
    half = Fraction(Decimal(1).scaleb(d.as_tuple().exponent)) / 2
    return Interval(Fraction(d) - half, Fraction(d) + half)

def mean_interval(intervals, weights=None) -> Interval:
    xs = list(intervals)
    ws = [Fraction(1)] * len(xs) if weights is None else list(weights)
    total = sum(ws)
    return Interval(sum(w * x.low for w, x in zip(ws, xs)) / total, sum(w * x.high for w, x in zip(ws, xs)) / total)

def deviation(middle, printed: str) -> float:
    """Percent by which the midpoint of a recomputed interval exceeds a printed number."""
    return float(100 * (Fraction(middle) / number(printed) - 1))

def loglog(points: list, x: float) -> float:
    """Ordinate at x, linear in the logarithms between the two neighboring points."""
    for p, q in itertools.pairwise(sorted(points)):
        if p.x <= x <= q.x and q.x > p.x:
            t = math.log(x / p.x) / math.log(q.x / p.x)
            return math.exp((1 - t) * math.log(p.y) + t * math.log(q.y))
    raise Missing(f'readings on both sides of {x:g}')

def relative_sd(values) -> float:
    return statistics.stdev(values) / statistics.fmean(values)

def ends(name: str, values) -> dict:
    """The smallest and the largest value, as two numbers of the list."""
    values = list(values)
    return {f'{name}.lowest': min(values), f'{name}.highest': max(values)}

def band_weights(shift: Fraction = Fraction(0)) -> dict:
    """Overlap of the histogram bins 4 to 17 with 0.5 to 2 Hz; bin k is centered on (k + shift) x 15/128 Hz."""
    width, out = Fraction(BIN), {}
    for k in range(4, 18):
        low, high = (k + shift - Fraction(1, 2)) * width, (k + shift + Fraction(1, 2)) * width
        out[k] = float((min(high, Fraction(2)) - max(low, Fraction(1, 2))) / width)
    return out

def welch_factor(samples: int, length: int) -> float:
    """Noise bandwidth of the sum of all half-overlapping Hann windows, over that of the full record."""
    total, window = np.zeros(samples), 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)
    for i in range(0, samples - length + 1, length // 2):
        total[i:i + length] += window
    return float(samples * (total**2).sum() / total.sum()**2)

def rice_mean(s: float) -> float:
    """Mean of |1 + n| for circular complex Gaussian noise n of variance 1/s (E3; E2 with a smaller s)."""
    return math.sqrt(math.pi / (4 * s)) * ((1 + s) * special.ive(0, s / 2) + s * special.ive(1, s / 2))

def difference_mean(s: float) -> float:
    """Mean of (|1 + n|^2 - |m|^2)^(1/2) where that difference is positive; n and m as in ``rice_mean`` (E1)."""
    def density(r):
        return 2 * s * r * math.exp(-s * (1 - r)**2) * special.ive(0, 2 * s * r)
    def root(r):                # mean of (r^2 - v)^(1/2) over v < r^2, v exponential with rate s
        return r - special.dawsn(math.sqrt(s) * r) / math.sqrt(s)
    top, options = 1 + 12 / math.sqrt(s), dict(points=[1.0], limit=400, epsabs=1e-12)
    above = integrate.quad(lambda r: density(r) * root(r), 0, top, **options)[0]
    below = integrate.quad(lambda r: -density(r) * math.expm1(-s * r * r), 0, top, **options)[0]
    return above / below

def closed_form(c, snr: float, ratio: float = 1.0) -> dict:
    """s_n and the relative bias of the three estimators; ``ratio`` is |G(f_n)|/(n |G(f_1)|)."""
    r = c.slab['records']
    s = r['snr_bandwidth_hz'] * r['samples'] / r['sampling_hz'] * snr * ratio**2
    q = welch_factor(r['samples'], r['welch_samples'])
    return {'s': s, 'E1': difference_mean(s) - 1, 'E2': rice_mean(s / q) - 1, 'E3': rice_mean(s) - 1}

# Numbers from printed values -----------------------------------------------------------------------------------------
def pairs(table: str):
    """The entries `name = source` of a table above."""
    return (entry.strip().split(' = ') for line in table.strip().splitlines() for entry in line.split('|'))

def copied(c, source: str):
    """The value that an entry of COPIED names."""
    if source[0] == '@':
        item, _, k = source[1:].partition(':')
        return number(c.printed.text(item, int(k or 0)))
    if source[0] == '#':
        return c.loop[source[1:]]
    value = c.slab
    for key in source.split('.'):
        value = value[int(key) if isinstance(value, list) else key]
    return number(value) if isinstance(value, str) else value

def settings(c) -> dict:
    """Values that are chosen or copied, as this script and the model use them."""
    s, records, test, design = c.slab, c.slab['records'], c.slab['test_8MW'], c.slab['loss']['design_times']
    modulus = {float(f): number(m) for _, f, m, _ in test['measured_moduli']['rows']}
    pulses = [number(x) for x in c.printed.items['tm2315_page19_temperatures']]
    v = {name: number(value) for name, value in pairs(LIMITS)}
    v |= {name: copied(c, source) for name, source in pairs(COPIED)}
    v |= {f'article.modulus.{f}Hz': m for f, m in modulus.items()} | {f'test8.frequency.{f}': f for f in modulus}
    v |= {f'frequency.n{n}': n * number(FIRST) for n in range(2, 7)}
    v |= {f'slab.r_T.{r:g}': r for r in s['thermal']['loop_return_fractions_T']}
    return v | ends('article.modulus.others', (m for f, m in modulus.items() if f not in (0.024, 0.049))) | {
        'band.unverified.first': next(k for k in range(1, 40) if 2 * math.pi * k * BIN > 10),   # above 10 rad/s
        'fig7.temperature.low': min(pulses), 'fig7.temperature.high': max(pulses),
        'responses.limit': 2 * READING * math.sqrt(4), 'fig3a.limit': 2 * READING, 'atmosphere': c.atmosphere,
        'slab.families': len(s['delayed']['yields']), 'loss.design.circuit': sum(design.values()),
        'records.duration': records['samples'] / records['sampling_hz'], 'detection.dof': records['replicates'] - 1,
        'test8.window': 100 * test['window'], 'test8.K.floor': 100 * test['gain_uncertainty_floor'],
        'test8.dof': len(modulus) - 1, 'test8.six.dof': len(modulus) - 2,
        **ends('test8.windows', (100 * w for w in WINDOWS))}

def transcribed(c) -> dict:
    """The printed tables of ORNL-TM-2318 that the paper repeats."""
    v, tables = {}, c.printed.tables
    for scheme, _, table in SCHEMES[1:]:
        for f, row in tables[table].items():
            v |= {f'printed.{scheme}.{name}.{f}Hz': number(row[column])
                  for name, column in (('modulus', 'G'), ('coherence', 'coherence')) if column in row}
    v |= {f'printed.model_{m}.modulus.{f}Hz': number(row[f'model_{m}'])
          for f, row in tables['tm2318_table4'].items() for m in 'AB'}
    return v | {'arithmetic.exception.printed': number(tables['tm2318_table5'][FIRST]['analog_A']),
                'arithmetic.example.printed': number(tables['tm2318_table5']['0.050']['cabs_B']),
                'chain.printed_void_B': number(tables['tm2318_table5'][FIRST]['analog_B'])}

def void_entries(c) -> list:
    """The void fractions of Table 5 of ORNL-TM-2318: V = |G| measured/|G| calculated x 0.064 vol%."""
    p, out, reference = c.printed, [], rounded(c.printed.text('tm2318_page40_vf_ref'))
    for model, (scheme, column, _) in itertools.product('AB', SCHEMES):
        for f, row in p.tables['tm2318_table5'].items():
            printed = row[f'{column}_{model}']
            if printed != '—':
                calculated = rounded(p.tables['tm2318_table4'][f][f'model_{model}'])
                value, interval = rounded(p.modulus(scheme, f)) * reference / calculated, rounded(printed)
                out.append(SimpleNamespace(
                    model=model, scheme=scheme, f=f, n=round(float(f) / F1), printed=printed, interval=interval,
                    value=value, agrees=value.meets(interval), percent=deviation(value.middle, printed)))
    return out

def arithmetic(c) -> dict:
    """The void fractions and the other printed relations of ORNL-TM-2318, with the rounding of every input."""
    p, item, v = c.printed, c.printed.text, {}
    def pick(**keys):
        return [e for e in c.entries if all(getattr(e, k) == x for k, x in keys.items())]
    def tally(name, **keys):
        v[f'{name}.entries'], v[f'{name}.consistent'] = len(pick(**keys)), sum(e.agrees for e in pick(**keys))
    first, table = pick(f=FIRST), p.tables['tm2318_table4']
    tally('arithmetic')
    for m in 'AB':
        tally(f'arithmetic.model_{m}', model=m)
    for s, _, _ in SCHEMES:
        tally(f'arithmetic.{s}', scheme=s)
    odd, = pick(scheme='analog', model='A')
    v |= {
        'arithmetic.entries_fundamental': len(first), 'arithmetic.largest_deviation': odd.percent,
        'arithmetic.different_fundamental': sum(not e.agrees for e in first),
        'arithmetic.exception.lowest': odd.value.low, 'arithmetic.exception.highest': odd.value.high,
        'arithmetic.exception.midpoint': odd.value.middle, 'arithmetic.exception.printed_lowest': odd.interval.low,
        'arithmetic.exception.printed_highest': odd.interval.high,
        'arithmetic.above_3_percent.count': sum(e.agrees and abs(e.percent) > 3 for e in c.entries),
        'arithmetic.example.deviation': pick(scheme='cabs', model='B', f='0.050')[0].percent}
    # flux line power and modulus of the analog scheme, and the power of a sawtooth
    full, half = rounded(item('tm2318_page33_npsd_eq49')), item('tm2318_page33_npsd_used')
    pressure, reference = rounded(item('tm2318_page33_ppsd_used')), rounded(item('tm2318_page40_vf_ref'))
    power = p.value('tm2318_page22_rise')**2 / (2 * math.pi**2)
    v |= {
        'chain.half_power': full.middle / 2, 'chain.half_power.deviation': deviation(full.middle / 2, half),
        'chain.modulus.deviation': deviation((rounded(half) / pressure).root(), item('tm2318_page33_g_analog')),
        'chain.full_power.modulus': (full / pressure).root(), 'chain.full_power.factor': (full / rounded(half)).root(),
        'sawtooth.over_calculated': 100 * (power / p.value('tm2318_page31_ppsd_calculated') - 1),
        'sawtooth.below_reading': 100 * (1 - power / p.value('tm2318_page31_ppsd_analyzer')), 'sawtooth.power': power}
    # means over the schemes and the harmonics
    def weighted(rows):
        return mean_interval((e.interval for e in rows), [Fraction(1, e.n**2) for e in rows])
    v['means.consistent'] = 0
    for m in 'AB':
        target, chosen = item(f'tm2318_page39_mean_model_{m}'), pick(model=m, f=FIRST)
        ratio = reference / rounded(table[FIRST][f'model_{m}'])
        v[f'chain.full_power.void_{m}'] = (full / pressure * ratio * ratio).root()
        means = {'means.{}.printed_entries': mean_interval(e.interval for e in chosen),
                 'means.{}.recomputed': mean_interval(e.value for e in chosen),
                 'weighted.{}.pooled': weighted(pick(model=m)),
                 'weighted.{}.schemes': mean_interval(weighted(pick(model=m, scheme=s)) for s, _, _ in SCHEMES)}
        for name, mean in means.items():
            v[name.format(m)], v[name.format(m) + '.deviation'] = mean.middle, deviation(mean.middle, target)
            v['means.consistent'] += name.startswith('means') and mean.meets(rounded(target))
        v[f'results.historical.{m}'] = 100 * relative_sd([float(number(e.printed)) for e in chosen])
    for s in ('cabs', 'fourco', 'cpsd'):
        v[f'results.scatter.report.{s}'] = relative_sd([float(number(e.printed)) for e in pick(model='A', scheme=s)])
        v[f'second.measured.{s}'] = number(p.modulus(s, '0.050')) / number(p.modulus(s, FIRST))
    static, loss = (number(item(k)) for k in ('tm2318_page17_beta_static', 'tm2318_page17_circulating_loss'))
    v['delayed.circulating'] = static - loss / 100
    v['delayed.deviation'] = deviation(static - loss / 100, item('tm2318_page18_beta_circulating'))
    v['loss.authors.ratio'] = (static - number(item('tm2318_page18_beta_model'))) / number('0.00212')
    # ratios of the two models, and of the harmonics to the fundamental
    ratio = {f: number(row['model_B']) / number(row['model_A']) for f, row in table.items()}
    low, high = min(ratio, key=ratio.get), max(ratio, key=ratio.get)
    voids = [number(a.printed) / number(b.printed) for a, b in zip(pick(model='A', f=FIRST), pick(model='B', f=FIRST))]
    v.update({'ratio.calculated.fundamental': ratio[FIRST], 'ratio.calculated.lowest': ratio[low],
              'ratio.calculated.highest': ratio[high], 'ratio.calculated.lowest.frequency': number(low),
              'ratio.calculated.highest.frequency': number(high), 'ratio.void.lowest': min(voids),
              'ratio.void.highest': max(voids)})
    for m, key in zip('AB', ('model_A', 'model_B')):
        rest = {f: number(row[key]) / number(table[FIRST][key]) for f, row in table.items() if f != FIRST}
        v[f'change.table.{m}'], v[f'harmonics.{m}.above'] = rest['0.050'], sum(x > 1 for x in rest.values())
        v[f'harmonics.{m}.lowest'], v[f'harmonics.{m}.highest'] = min(rest.values()), max(rest.values())
    return v

def printed_responses(c) -> dict:
    """The table of the responses of Models A and B, from the values of the figures that the paper prints."""
    r, table, product, ratio = c.slab['printed_responses'], c.printed.tables['tm2318_table4'], {}, {}
    for m in 'AB':
        product[m] = [x * number(y) for x, y in zip(r['K'], r[f'F_{m}'])]
        ratio[m] = [number(table[f][f'model_{m}']) / y for f, y in zip(r['frequencies_hz'], product[m])]
    shape, change = [x / ratio['B'][0] for x in ratio['B']], {m: product[m][1] / product[m][0] for m in 'AB'}
    v = {f'responses.R_{m}.{f}Hz': x / ratio['A'][0] for m in 'AB' for f, x in zip(r['frequencies_hz'], ratio[m])}
    v |= {f'responses.shape_B.{f}Hz': x for f, x in zip(r['frequencies_hz'], shape)}
    second = number(table['0.050']['model_A']) / number(table[FIRST]['model_A'])
    v['responses.R_A.0.050Hz'] = float(second) * K_READ[0] * F_READ[0] / (K_READ[1] * F_READ[1])
    return v | ends('abstract.shape', shape[1:]) | {
        'responses.A.largest': 100 * max(abs(x / ratio['A'][0] - 1) for x in ratio['A']),
        'responses.A.variation': max(ratio['A']) / min(ratio['A']), 'change.figures.A': change['A'],
        'change.figures.B': change['B'], 'second.difference': 100 * (change['B'] / change['A'] - 1),
        'responses.reading.percent': 100 * (10**READING - 1), 'responses.limit.factor': 10**0.060,
        'responses.uncertainty.percent': [100 * (10**0.028 - 1), 100 * (10**0.030 - 1)],
        'fig4.ratio.fundamental': number(r['F_B'][0]) / number(r['F_A'][0])}

def uniform_compression(c) -> dict:
    """Uniform compression with the printed moduli: V = 100 |G| P/(a K), and what follows from it."""
    v, a, k_calc, k_meas, g, test = {}, c.a, c.k_calculated, c.k_measured, c.modulus, c.slab['test_8MW']
    model = {m: float(number(c.printed.tables['tm2318_table4'][FIRST][f'model_{m}'])) for m in 'AB'}
    for label, p in c.pressures.items():
        v[f'void.calculated.{label}'], v[f'void.measured.{label}'] = (100 * g * p / (a * k) for k in (k_calc, k_meas))
    p_model = {m: a * c.reference_void * k_calc / (100 * model[m]) for m in 'AB'}
    mean = {m: c.reference_void * g / model[m] for m in 'AB'}
    over, x = k_calc / k_meas, c.ours / a                 # x: with the void coefficient of our two OpenMC runs
    compression = a * c.reference_void / (100 * c.cover_gas) * k_calc
    quiet, kappa = c.slab['printed_moduli']['flux_noise_per_hz'], {t: c.printed.value(i) for t, i in KAPPA.items()}
    v |= {f'no_test.ratio.{tag}.{void}': quiet / (k * float(void)**2) for tag, k in kappa.items()
          for void in ('0.023', '0.045')}
    return v | {
        'reactivity_per_psi.A': model['A'] / k_calc, 'reactivity_per_psi.B': model['B'] / K_READ[0],
        'equal_pressure.A': p_model['A'], 'equal_pressure.B': p_model['B'], 'identity.compression': compression,
        'identity.difference_B': 100 * (compression / model['B'] - 1), 'identity.ratio_A': compression / model['A'],
        'identity.measured_mean': g, 'identity.mean_A': mean['A'], 'per_pressure.measured': g / k_meas,
        'per_pressure.calculated': g / k_calc, 'ratio.measured': k_meas / k_calc, 'modulus.authors_over_measured': over,
        'void.measured.above': v['void.measured.37.9'] / 0.045,
        'void.measured.exceeds': v['void.measured.57.140'] / 0.045, 'correction.B.before': mean['B'],
        'correction.B.after': mean['B'] * over, 'correction.A.after': mean['A'] * over,
        'void.ratio': test['fit_model_B_percent'] / 0.031, 'range.pressure.lowest': p_model['B'] / over,
        'range.pressure.highest': p_model['A'] / over, 'no_test.void': math.sqrt(quiet / kappa['V0_0']),
        'sidedness.void': math.sqrt(2), 'spectra.ratio.square': (0.30 / 0.095)**2, 'noise.factor.highest': 1.95**2,
        'article.fit.A.ratio': test['fit_model_A_percent'] / test['known_void_percent'],
        'coefficient.void_factor': 1 / x, 'coefficient.noise_factor': 1 / x**2, 'coefficient.pressure_factor': x,
        'range.ours.lowest': p_model['B'] / over * x, 'range.ours.highest': p_model['A'] / over * x,
        'range.ours.void.lowest': v['void.calculated.24.177'] / x,
        'range.ours.void.highest': v['void.measured.37.9'] / x, 'coefficient.ours.four_digits': c.ours,
        'coefficient.ours.uncertainty': c.ours_uncertainty,
        'coefficient.thinning': 100 * (1 - c.slab['void_coefficient_runs']['salt_factor'])}

def pressures_and_slab(c) -> dict:
    """Pressures in the loop, inputs of the slab in SI units, helium exchange, and the speed of sound."""
    v, s, loop, psia = {}, c.slab, c.loop, c.pressures
    for name, unit, label in (('cover_gas', '.pressure', '19.696'), ('pressure.lower', '', '21.696'),
                              ('pressure.estimate', '', '24.177'), ('pressure.upper', '', '57.140')):
        v[name + unit], v[f'{name}.kPa'] = psia[label], psia[label] * PSI_KPA
    light, heavy, density = (float(loop[k]) for k in ('highly_enriched', 'thorium_uranium', 'partially_enriched'))
    t, core, h, omega = s['thermal'], s['flow']['core_transit_s'], s['helium_exchange'], 2 * math.pi * F1
    partition = h['henry_mol_per_cm3_atm'] * GAS_CONSTANT * ((h['temperature_F'] - 32) / 1.8 + 273.15)
    def tau(mil, feet_per_hour):          # s; bubble diameter over six times the mass transfer into solution
        return mil * 2.54e-3 / (6 * feet_per_hour * 30.48 / 3600 * partition)
    def factor(mil, feet_per_hour, w=omega):
        return math.hypot(1, 1 / (w * tau(mil, feet_per_hour)))
    (small, middle, large), (slow, fast) = h['diameters_mil'], h['mass_transfer_ft_per_h']
    for name, void in (('low', 0.03 / 100), ('high', 0.2 / 100)):
        v[f'sound.{name}'] = math.sqrt(psia['24.177'] * PSI_KPA * 1000 / (density * LB_FT3 * void * (1 - void)))
    return v | {
        'pressure.estimate.light': c.core_pressure(light), 'pressure.estimate.heavy': c.core_pressure(heavy),
        'pressure.upper.heavy': c.upper_pressure(heavy), 'pressure.ratio': psia['37.9'] / psia['24.177'],
        'pressure.bounds.ratio': psia['57.140'] / psia['21.696'], 'slab.speed': s['geometry']['length_cm'] / core,
        'residence.circuit': c.circuit, 'loop.frequency': 1 / c.circuit, 'transport.circuits': 40 / c.circuit,
        'transport.frequency': 1 / core, 'slab.heat_removal': t['core_rise_power_MW'] * 1e6 / (t['core_rise_F'] / 1.8),
        'slab.heat.design': t['core_rise_power_MW'] * 1.8e6 / c.rises['smaller'],
        'slab.heat.table_rise': c.rises['larger'],
        'slab.graphite_heat_capacity': t['graphite_heat_capacity_MW_s_per_F'] * 1.8e6,
        'slab.conductance': t['conductance_MW_per_F'] * 1.8e6,
        'slab.alpha_salt': s['channels']['alpha_salt_per_F'] * 1.8,
        'slab.alpha_graphite': s['channels']['alpha_graphite_per_F'] * 1.8, 'exchange.HRT': partition,
        'exchange.dissolved': partition / (0.03 / 100), 'exchange.diameter.mm': middle * 0.0254,
        'exchange.tau.long': tau(middle, slow), 'exchange.tau.short': tau(middle, fast),
        'exchange.period': 1 / number(FIRST), **ends('exchange.factor', (factor(middle, slow), factor(middle, fast))),
        **ends('exchange.wide', (factor(large, slow), factor(small, fast))),
        'exchange.band': 100 * (factor(small, fast, 2 * math.pi * 0.5) - 1)}

def record_design(c) -> dict:
    """Settings of the synthetic records, and the closed form at the fundamental."""
    r, weights, v = c.slab['records'], band_weights(), {}
    duration, line = r['samples'] / r['sampling_hz'], r['sawtooth_height_psi']**2 / (2 * math.pi**2)
    windows = r['snr_bandwidth_hz'] / (1.5 * r['sampling_hz'] / r['welch_samples'])
    for tag, snr in c.studies.items():
        form = closed_form(c, snr)
        v |= {f'bias.{tag}.n1.{e}.exact': 100 * form[e] for e in ESTIMATORS}
        v[f'closed_form.s1.{tag}'], v[f'closed_form.bias.{tag}'] = form['s'], [100 * abs(form[e]) for e in ESTIMATORS]
    return v | {
        'records.periods': duration * F1, 'records.pressure_noise': r['pressure_noise_psi2_per_hz'] / duration / line,
        'welch.segments': (r['samples'] - r['welch_samples']) // (r['welch_samples'] // 2) + 1,
        'bin.factor': r['snr_bandwidth_hz'] * duration, 'welch.bandwidth_ratio': windows,
        'welch.coherence': 10 * windows / (1 + 10 * windows), 'detection.bound': c.bound,
        'closed_form.welch_factor': welch_factor(r['samples'], r['welch_samples']),
        'results.means': len(ESTIMATORS) * len(r['estimator_harmonics']) * len(r['studies']),
        'test8.frequencies': len(c.slab['test_8MW']['measured_moduli']['rows']), 'band.width': 2 - 0.5,
        'band.interval': BIN,
        'band.unverified.weight': 100 * sum(weights[k] for k in range(14, 18)) / sum(weights.values())}

# Numbers from the figures of the reports -----------------------------------------------------------------------------
def kappa_estimates(density: list, void: list) -> dict:
    """Constant of density = kappa V^2 by three least-squares fits through the origin."""
    root = [math.sqrt(n) for n in density]
    cross = sum(v * s for v, s in zip(void, root))
    return {'density_on_V2': sum(n * v * v for n, v in zip(density, void)) / sum(v**4 for v in void),
            'V_on_root': (sum(density) / cross)**2, 'root_on_V': (cross / sum(v * v for v in void))**2}

def joint_fit(root: np.ndarray, change: np.ndarray, bounds) -> tuple:
    """Fit of change = b root - V0 to each row of ``change``, with V0 inside the bounds; returns V0 and b."""
    n, s1, s2 = root.size, root.sum(), (root * root).sum()
    y, ys = change.sum(axis=1), change @ root
    b = (n * ys - s1 * y) / (n * s2 - s1 * s1)
    v0 = np.clip(-(y - b * s1) / n, *bounds)
    return v0, ((change + v0[:, None]) @ root) / s2

def calibration_figure(c) -> dict:
    """Fig. 10 of ORNL-TM-2315: void fraction against the band average of the flux noise."""
    figure, v, ratios, consistent, scale = c.figures['tm2315_fig10'], {}, [], 0, c.printed.value(SCALE)
    kappa = {tag: c.printed.value(item) for tag, item in KAPPA.items()}
    for tag, printed in kappa.items():
        curve, n = figure[f'points_{tag}'], len(figure[f'points_{tag}'].points)
        def estimates(z):
            return kappa_estimates([scale * x for x in z[:n]], z[n:])
        z = [p.x for p in curve.points] + [p.y for p in curve.points]
        fits = estimates(z)
        for name, value in fits.items():
            v[f'kappa.{name}.{tag}'], v[f'kappa.{name}.{tag}.ratio'] = value, value / printed
        ratios += [value / printed for value in fits.values()]
        v[f'kappa.spread.{tag}'] = 100 * (max(fits.values()) - min(fits.values())) / printed
        if curve.ux is not None:
            errors = dict.fromkeys(fits, 0.0)            # first order, every coordinate on its own
            for i, u in enumerate([curve.ux] * n + [curve.uy] * n):
                step = 1e-6 * u
                up, down = (estimates([*z[:i], z[i] + s, *z[i + 1:]]) for s in (step, -step))
                errors = {name: e + ((up[name] - down[name]) / (2.0 * step) * u)**2 for name, e in errors.items()}
            errors = {name: math.sqrt(e) for name, e in errors.items()}
            v |= ends(f'kappa.uncertainty.{tag}', errors.values())
            consistent += sum(abs(fits[name] - printed) <= 2 * errors[name] for name in fits)
    v['kappa.ratio.lowest'], v['kappa.ratio.highest'] = min(ratios), max(ratios)
    drawn = [(p.y - math.sqrt(scale * p.x / kappa[tag]), figure[f'drawn_{tag}'].uy)
             for tag in KAPPA for p in figure[f'drawn_{tag}'].points]
    v['curves.nodes'] = len(drawn)
    if drawn[0][1] is not None:
        v.update({'kappa.consistent': consistent, 'curves.within': sum(abs(d) <= 2 * u for d, u in drawn),
                  'curves.exception': -min(d / u for d, u in drawn)})
    setting, points = c.slab['calibration_draws'], figure['points_V0_0'].points
    density, change = np.array([scale * p.x for p in points]), np.array([[p.y for p in points]])
    root, bounds = np.sqrt(density), setting['minimum_void_bounds']
    require(len(points) >= 3, 'three or more points of the calibration')
    v0, b = joint_fit(root, change, bounds)
    free, assumed = (float(((change[0] + shift - ((change[0] + shift) @ root) / (root @ root) * root)**2).sum())
                       for shift in (0.0, 0.1))
    v |= {'joint.kappa': float(1 / b[0]**2), 'joint.V0': float(v0[0]), 'joint.residual_ratio': assumed / free,
          'lowest.density': float(density.min()), 'largest.density': float(density.max()),
          'lowest.void': math.sqrt(density.min() / kappa['V0_0'])}
    random = np.random.default_rng(setting['seed'])
    for true, tag, name in ((0.0, 'V0_0', 'draws.zero_below'), (0.1, 'V0_0.1', 'draws.below')):
        factors = random.uniform(*setting['factor'], size=(setting['draws'], density.size))
        fitted, _ = joint_fit(root, (np.sqrt(density / kappa[tag]) - true) * factors, bounds)
        v[name] = int(np.sum(fitted <= setting['minimum_void_limit']))
    return v

def spectra_figures(c) -> dict:
    """Fig. 8 of ORNL-TM-2315, histograms: band averages and the change from 0.2 to 1 Hz."""
    v, weights = {}, band_weights()
    for name, tag in (('minimum_void', 'minimum'), ('maximum_void', 'maximum')):
        bins = {round(p.x / BIN): p.y for p in c.figures['tm2315_fig08'][name].points}
        require(set(weights) | {2, 9} <= set(bins), 'all bins of the histogram from 2 to 17')
        v[f'band.{tag}'] = sum(w * bins[k] for k, w in weights.items()) / sum(weights.values())
        v[f'shape.{name}'] = math.log10(bins[2] / bins[9])       # the bins that hold 0.2 and 1 Hz
    v['shape.maximum_void'] *= -1
    return v

def band_excess(c) -> dict:
    largest = c.printed.value(SCALE) * max(p.x for p in c.figures['tm2315_fig10']['points_V0_0'].points)
    return {'band.maximum.excess': 100 * (spectra_figures(c)['band.maximum'] / largest - 1)}

def temperature_figure(c) -> dict:
    points = c.figures['tm2315_fig07']['pressure_9_psig'].points
    cold, hot = (min(points, key=lambda p: abs(p.x - t)).y for t in (1180, 1225))
    return {'fig7.ratio': cold / hot}

def calculated_spectra(c) -> dict:
    """Fig. 4 of ORNL-TM-2315: two calculated spectra, their ratio and their change from 0.2 to 1 Hz."""
    high, low = (c.figures['tm2315_fig04'][k] for k in ('void_0.30', 'void_0.095'))
    limit, ratios = 2 * max(high.ux or READING, low.ux or READING), []
    for p in high.points:
        q = min(low.points, key=lambda z: abs(math.log10(z.x / p.x)))
        ratios += [p.y / q.y] if 0.2 <= p.x <= 10**FREQUENCY and abs(math.log10(q.x / p.x)) <= limit else []
    require(ratios, 'pairs of readings at the same frequency')
    change = [abs(math.log10(loglog(s.points, 0.2) / loglog(s.points, 1.0))) for s in (high, low)]
    return ends('spectra.ratio', ratios) | {'shape.report.pressure': max(change)}

def quiet_spectrum(c) -> dict:
    points = [p.y for p in c.figures['tm2318_fig09']['without_test'].points if 0.5 <= p.x <= 2.0]
    require(points, 'readings from 0.5 to 2 Hz')
    return {'no_test.density': statistics.fmean(points), 'no_test.symbols': len(points)}

def weighted_void(c, response) -> float:
    """Mean with weights 1/n^2 of modulus/response(n) over the 17 measured moduli."""
    rows = [(n, float(number(g))) for (s, _, _), n in itertools.product(SCHEMES, range(1, 7))
            if (g := c.printed.modulus(s, f'{n * F1:.3f}'))]
    return sum(g / response(n) / n**2 for n, g in rows) / sum(1 / n**2 for n, _ in rows)

def response_figure(c) -> dict:
    """Fig. 3a of ORNL-TM-2318, the flux response to reactivity, and the void fractions with its measured moduli."""
    figure, table, relative = c.figures['tm2318_fig03a'], c.printed.tables['tm2318_table4'], {}
    calculated, measured = figure['calculated'].clear(), figure['measured'].clear()
    calc, meas = ({n: loglog(points, n * F1) for n in range(1, 7)} for points in (calculated, measured))
    printed = {m: {round(float(f) / F1): float(number(row[f'model_{m}'])) for f, row in table.items()} for m in 'AB'}
    top = max(measured, key=lambda p: p.y)
    v = {'curve.modulus': calc[1], 'measured.modulus': meas[1], 'measured.points': len(measured),
         'measured.maximum': top.y, 'measured.maximum.frequency': top.x,
         'measured.last_frequency': max(measured).x, 'fig3a.curve.end.frequency': figure['calculated'].points[0].x,
         'fig3a.curve.points': len(figure['calculated'].points), 'fig3a.symbols.points': len(figure['measured'].points)}
    v |= {f'responses.K.{n * F1:.3f}Hz': calc[n] for n in (1, 2, 4, 6)}
    v |= {f'identity.ratio_{m}.{n * F1:.2f}Hz': c.a * c.reference_void / (100 * c.cover_gas) * calc[n] / printed[m][n]
          for n in (2, 4) for m in 'AB'}
    v['second.correction'] = (calc[1] / meas[1]) / (calc[2] / meas[2])
    for label in ('19.696', '24.177'):
        v[f'void.measured.pooled.{label}'] = weighted_void(c, lambda n: c.a * meas[n] / (100 * c.pressures[label]))
    # shape of the response to pressure per unit reactivity, relative to the fundamental
    for scheme in ('cpsd', 'fourco', 'cabs'):
        g = {n: float(number(x)) / meas[n] for n in range(1, 7) if (x := c.printed.modulus(scheme, f'{n * F1:.3f}'))}
        relative[scheme] = {n: x / g[1] for n, x in g.items()}
    rows = relative.values()
    v |= ends('shape.5MW', (r[2] for r in rows))
    v |= ends('shape.5MW.higher', (r[n] for r in rows for n in (3, 4, 5) if n in r))
    v['shape.5MW.sixth.cpsd'], v['shape.5MW.sixth.cabs'] = relative['cpsd'][6], relative['cabs'][6]
    for m, g in printed.items():
        misfits = [math.log(r[n] / (g[n] / calc[n]) * (g[1] / calc[1])) for r in rows for n in (2, 3, 4, 5) if n in r]
        v[f'misfit.{m}'] = math.sqrt(statistics.fmean(x * x for x in misfits))
    below, above = max(p.x for p in measured if p.x <= F1), min(p.x for p in measured if p.x >= F1)
    w = 1.0 if above == below else math.log(F1 / below) / math.log(above / below)
    v['correction.uncertainty'] = 100 * math.log(10) * READING * math.sqrt(1 + w**2 + (1 - w)**2)
    return v

def later_figure(c) -> dict:
    """Fig. 13 of Kerlin et al. (1971), 8 MW with 235U fuel: calculated curve over measured gains."""
    figure = c.figures['kerlin1971_fig13']
    high = [p for p in figure['measured'].clear() if p.x > 0.4]
    curve = sorted(figure['calculated'].points)
    ratios = [loglog([a, b], p.x) / p.y for p in high for a, b in zip(curve[:-1], curve[1:])
              if a.x < p.x <= b.x and not (a.flagged or b.flagged)]
    require(ratios, 'readings of the curve and of the gains from 0.4 rad/s')
    return {'fig13.points': len(high), 'fig13.curve': 10**statistics.median(math.log10(r) for r in ratios)}

def least_squares(x: np.ndarray, y: np.ndarray, covariance: np.ndarray) -> tuple:
    """b of y = b x by least squares with a covariance matrix, its standard error, and chi^2."""
    w = np.linalg.inv(covariance)
    norm = float(x @ w @ x)
    b = float(x @ w @ y) / norm
    return b, norm**-0.5, float((y - b * x) @ w @ (y - b * x))

def repeated_test(c) -> dict:
    """The later test at 8 MW with 233U fuel: uniform compression with the seven measured moduli."""
    t, known = c.slab['test_8MW'], c.slab['test_8MW']['known_void_percent']
    gains = c.figures['kerlin1971_fig14']['measured'].points      # all of them: the symbols overlap, most are flagged
    rows = sorted([float(number(x)) for x in row[1:]] for row in t['measured_moduli']['rows'])
    f, m, sigma = (np.array(column) for column in zip(*rows))
    def inside(hz, width):                                # gains near a frequency
        return {i for i, p in enumerate(gains) if abs(p.x / (2 * math.pi * hz) - 1) <= width}
    def mean(chosen):
        return math.exp(statistics.fmean(math.log(gains[i].y) for i in chosen))
    windows = [inside(x, t['window']) for x in f]
    require(min(map(len, windows)) >= 2, f'two or more gains within {t["window"]:.0%} of each of the seven frequencies')
    k = np.array([mean(w) for w in windows])
    scatter = [statistics.stdev(math.log(gains[i].y) for i in w) for w in windows]
    u = np.array([max(t['gain_uncertainty_floor'], x) for x in scatter])
    correlation = np.array([[len(p & q) / math.sqrt(len(p) * len(q)) for q in windows] for p in windows])
    shared = correlation * np.outer(u, u)                 # covariance of ln K: neighboring windows share gains
    x = t['density_coefficient'] * k / (100 * t['pressure_psia'])      # measured modulus per vol%
    void, at = m / x, {hz: i for i, hz in enumerate(f)}
    changes = [abs(k[i] / mean(w) - 1) for width in WINDOWS for i, hz in enumerate(f) if (w := inside(hz, width))]
    def mean_of_logs(first):                              # void fraction from the moduli after the first ones
        covariance = (np.diag((sigma / m)**2) + shared)[first:, first:]
        b, _, chi2 = least_squares(np.ones(len(f) - first), np.log(void[first:]), covariance)
        return math.exp(b), chi2
    def fit(with_gains):                                  # void fraction of m = V x
        value = 1.0
        for _ in range(200 if with_gains else 1):
            covariance = np.diag(sigma**2) + with_gains * value**2 * np.outer(x, x) * shared
            value, error, chi2 = least_squares(x, m, covariance)
        return value, error, chi2
    (every, chi2), (six, six_chi2), (value, error, fit_chi2) = mean_of_logs(0), mean_of_logs(1), fit(False)
    value_all, error_all, _ = fit(True)
    return {f'test8.void.{hz:.3f}': y for hz, y in zip(f, void)} | {
        **ends('test8.points', map(len, windows)), **ends('test8.K', k), 'test8.K.uncertainty': 100 * max(scatter),
        'test8.correlation.1': correlation[at[0.068], at[0.073]],
        'test8.correlation.2': correlation[at[0.098], at[0.122]], 'test8.windows.change': 100 * max(changes),
        'test8.spread': void.max() / void.min(), 'test8.chi2': chi2, 'test8.first.ratio': void[0] / known,
        **ends('test8.six', void[1:] / known), 'test8.six.chi2': six_chi2,
        'test8.six.probability': stats.chi2.sf(six_chi2, len(f) - 2), 'test8.six.mean': six,
        'test8.six.mean.ratio': six / known, 'test8.fit': value, 'test8.fit.uncertainty': error,
        'test8.fit.chi2': fit_chi2, 'test8.fit.ratio': value / known, 'test8.fit_all': value_all,
        'test8.fit_all.uncertainty': error_all, 'test8.log_mean': every}

# Numbers from the one-dimensional model ------------------------------------------------------------------------------
def band_average(k, shift: Fraction = Fraction(0)) -> float:
    """Average of k(f)^2 over 0.5 to 2 Hz in the histogram bins of ORNL-TM-2315."""
    weights = band_weights(shift)
    return sum(w * k(float((n + shift) * Fraction(BIN)))**2 for n, w in weights.items()) / sum(weights.values())

def extrema(model: Model, r_t: float) -> list:
    """(frequency, |K|) of the first maximum, the next minimum, and the next maximum below 0.2 Hz."""
    (f, k), found = model.curve(r_t), []
    for i in range(1, np.searchsorted(f, 0.2)):
        sign = 1 if len(found) % 2 == 0 else -1
        if len(found) < 3 and i + 1 < f.size and sign * k[i] >= max(sign * k[i - 1], sign * k[i + 1]):
            found.append((float(f[i]), float(k[i])))
    if len(found) < 3:
        raise InputError('model.json: the curve at 5 MW lacks the extrema below 0.2 Hz')
    return found

def model_numbers(c) -> dict:
    """Section 6: loss, modulus, void fraction, and required pressure noise."""
    model, v, x = c.model, {}, c.ours / c.a
    loss, measured_loss, length = model.loss, c.slab['loss']['measured'], c.slab['geometry']['length_cm']
    base, factors = loss['baseline']['loss'], loss['converted']['factor']
    v |= {
        'loss.baseline.fraction': loss['baseline']['circulating_fraction'], 'loss.baseline': base,
        'loss.baseline.ratio': base / measured_loss, 'loss.design': loss['design']['loss'],
        'loss.design.ratio': loss['design']['loss'] / measured_loss,
        **ends('loss.converted.change', (100 * (1 - f) for f in factors)),
        **ends('loss.converted', (measured_loss * f for f in factors)),
        'loss.converted.ratio': [base / (measured_loss * f) for f in factors],
        'residence.precision': abs(loss['calibrated']['loss'] - measured_loss), 'residence.time': model.residence,
        'residence.speed': length / model.residence, 'residence.loop_time': c.circuit - model.residence,
        'residence.fraction': loss['calibrated']['circulating_fraction']}
    for tag, r_t in RETURNS.items():
        for (f, k), name in zip(extrema(model, r_t), ('', 'minimum', 'maximum') if r_t == 0
                                else ('maximum', 'minimum', 'second')):
            v[f'extrema.{tag}.{name}'], v[f'extrema.{tag}.{name}.frequency'] = k, f
    v |= ends('extrema.second.frequency', (v[f'extrema.{tag}.second.frequency'] for tag in ('rT0.5', 'rT1')))
    # the void fraction that uniform compression with the modulus of the model needs
    void: dict = {'baseline': {}, 'calibrated': {}}
    for tag, r_t in RETURNS.items():
        k = v[f'modulus.{tag}'] = model.at(F1, r_t)
        calibrated = model.at(F1, r_t, residence='calibrated')
        response = v[f'response.fundamental.{tag}'] = c.a * c.reference_void / (100 * c.cover_gas) * k
        for scheme, _, _ in SCHEMES:
            v[f'void.{scheme}.{tag}'] = c.reference_void * float(number(c.printed.modulus(scheme, FIRST))) / response
        v.update({f'modulus.ratio.{tag}': k / c.k_calculated, f'model_over_measured.{tag}': k / c.k_measured,
                  f'modulus.calibrated.ratio.{tag}': calibrated / c.k_calculated,
                  f'model_over_measured.calibrated.{tag}': calibrated / c.k_measured,
                  f'modulus.8MW.{tag}': model.at(F1, r_t, power=8.0) / k})
        for residence, modulus in (('baseline', k), ('calibrated', calibrated)):
            mean = void[residence][tag] = 100 * c.modulus * c.cover_gas / (c.a * modulus)
            v.update({f'void.{residence}.{label}.{tag}': mean * p / c.cover_gas for label, p in c.pressures.items()})
        v[f'void.mean.{tag}'] = void['baseline'][tag]
        v[f'void.estimate.{tag}'], v[f'void.engel.{tag}'] = (v[f'void.baseline.{p}.{tag}'] for p in ('24.177', '37.9'))
    for m, reported in (('A', 0.045), ('B', 0.023)):
        for residence, name in (('baseline', 'matching'), ('calibrated', 'matching.calibrated')):
            psia = {tag: c.cover_gas * reported / mean for tag, mean in void[residence].items()}
            v.update({f'{name}.{m}.{tag}': p for tag, p in psia.items()})
            for end, p in (('lowest', min(psia.values())), ('highest', max(psia.values()))):
                v[f'{name}.{m}.{end}'], v[f'{name}.ours.{m}.{end}'] = p, p * x
    estimate, engel = ([v[f'void.{name}.{tag}'] for tag in RETURNS] for name in ('estimate', 'engel'))
    for name, value in (('mean', max(void['baseline'].values())), ('estimate', max(estimate)), ('engel', min(engel)),
                        ('calibrated', max(void['calibrated'].values()))):
        v[f'void.{name}.shortfall'] = 0.023 / value
    # harmonics, and the pressure noise that explains the flux noise of the band
    one = v['modulus.rT0.5']
    v.update({f'harmonics.model.n{n}': model.at(n * F1) / one for n in range(1, 7)})
    v['void.pooled'] = weighted_void(c, lambda n: c.a * model.at(n * F1) / (100 * c.cover_gas))
    k2 = v['band.K2'] = band_average(model.at)
    k2_calibrated = v['band.K2.calibrated'] = band_average(lambda f: model.at(f, residence='calibrated'))
    v['band.shift'] = abs(band_average(model.at, Fraction(1, 2)) / k2 - 1)
    for tag, item in KAPPA.items():
        for label in ('19.696', '24.177', '37.9'):
            density = c.printed.value(item) * (100 * c.pressures[label] / c.a)**2 / k2
            v |= {f'noise.density.{tag}.{label}': density, f'noise.rms_band.{tag}.{label}': math.sqrt(density * 1.5),
                  f'noise.rms_interval.{tag}.{label}': math.sqrt(density * BIN),
                  f'noise.calibrated.{tag}.{label}': density * k2 / k2_calibrated}
    v['noise.calibrated.factor'], v['noise.calibrated.rms_factor'] = k2 / k2_calibrated, math.sqrt(k2 / k2_calibrated)
    v['noise.unnormalized'] = c.slab['printed_moduli']['flux_noise_per_hz'] / ((c.modulus / c.k_measured)**2 * k2)
    v['noise.raised.highest'] = v['noise.unnormalized'] * 1.95**2
    low, middle, high = (model.at(f)**2 for f in (0.2, 1.0, 4.0))
    v['shape.low.value'], v['shape.high.value'], v['shape.fall'] = low / middle, high / middle, math.log10(low / middle)
    def change(**case):                                   # percent, with one change of the model
        return (100 * (one / model.at(F1, **case) - 1), 100 * (band_average(lambda f: model.at(f, **case)) / k2 - 1))

    v['sensitivity.coefficients.void'], v['sensitivity.coefficients.band'] = change(coefficients='steffy')
    v['sensitivity.input'] = max(abs(y) for y in change(source='fission')) / 100
    return v

def heat_removal(c) -> dict:
    """The modulus at the fundamental with two other salt heat-removal rates, solved here in a few seconds."""
    sys.path.append(str(Path(__file__).resolve().parent))
    import msre_void_model as solver
    thermal, v, case = solver.inputs()['thermal'], {}, ('absorption', 'kerlin', [F1])
    stated = thermal['core_rise_F']
    for name, rise in c.rises.items():
        thermal['core_rise_F'] = rise
        v |= ends(f'slab.heat.{name}', (
            100 * abs(abs(solver.response(c.model.cells, None, 5.0, r, *case)[0]) / c.model.at(F1, r) - 1)
            for r in RETURNS.values()))
    thermal['core_rise_F'] = stated
    return v

def model_records(c) -> dict:
    """Section 7: the signal-to-noise ratio in one bin, and the closed form of the bias at every harmonic."""
    r, v, one, c.bias = c.slab['records'], {}, c.model.at(F1), {}
    response = c.a * r['truth_void_fraction'] / c.cover_gas * one
    line = r['sawtooth_height_psi']**2 / (2 * math.pi**2)
    for tag, snr in c.studies.items():
        v[f'records.flux_density.{tag}'] = response**2 * line / (snr * r['snr_bandwidth_hz'])
        for n in r['estimator_harmonics']:
            form = c.bias[tag, n] = closed_form(c, snr, c.model.at(n * F1) / one / n)
            v |= {f'bias.{tag}.n{n}.s': form['s']} | {f'bias.{tag}.n{n}.{e}.exact': 100 * form[e] for e in ESTIMATORS}
    v['results.bias.n6.snr10'] = [v['bias.snr10.n6.E2.exact'], v['bias.snr10.n6.E3.exact']]
    v['results.E1.n3'], v['results.E1.n4'] = -v['bias.snr10.n3.E1.exact'], -v['bias.snr10.n4.E1.exact']
    return v

def model_checks(c) -> dict:
    checks = c.model.checks
    require(checks and checks.get('fig03a'), 'model.json with the points of Fig. 3a and --checks')
    return {'checks.mesh': checks['mesh']['largest'], 'checks.reference': checks['reference']['largest'],
            'checks.reference.frequencies': checks['reference']['frequencies']}

def model_and_response(c) -> dict:
    """The model at 5 MW beside Fig. 3a of ORNL-TM-2318."""
    figure, v = c.figures['tm2318_fig03a'], {}
    for name, points in (('curve', figure['calculated'].points), ('symbols', figure['measured'].points)):
        ratios = [c.model.at(p.x) / p.y for p in points]
        above = [r for p, r in zip(points, ratios) if p.x > 0.007 and not p.flagged]
        require(above, 'readings above 0.007 Hz')
        v |= ends(f'fig3a.{name}', above) | {f'fig3a.{name}.end': ratios[0]}
        v[f'fig3a.{name}.within'] = sum(abs(math.log10(r)) <= 2 * READING for r in ratios)
    top = max(figure['measured'].clear(), key=lambda p: p.y)
    return v | {'measured.maximum.half': top.x / extrema(c.model, 0.5)[0][0]}

def model_and_later_figure(c) -> dict:
    """The model at 8 MW beside the measured gains of Fig. 13 of Kerlin et al. (1971)."""
    points, v = c.figures['kerlin1971_fig13']['measured'].clear(), {}
    for band, low, high in (('high', math.nextafter(0.4, 1), math.inf), ('low', 0.02, 0.15)):      # rad/s
        chosen = [p for p in points if low <= p.x < high]
        require(chosen, 'gains from 0.02 to 0.15 and from 0.4 rad/s')
        for case in ('baseline', 'calibrated'):
            v |= ends(f'fig13.{band}.{case}', (10**statistics.median(
                math.log10(c.model.at(p.x / (2 * math.pi), r, residence=case, power=8.0) / p.y) for p in chosen)
                for r in RETURNS.values()))
    return v

# Numbers from the synthetic records ----------------------------------------------------------------------------------
def record_numbers(c) -> dict:
    """Section 7: means and scatter of the estimators over the replicates."""
    v, ratios, total, to_paper = {}, [], c.replicates, math.sqrt(c.replicates / c.slab['records']['replicates'])
    def mean(value, sd, n=total):
        return Sample(value, abs(sd) * math.sqrt(total / n))
    def deviation_of(sd):                                 # standard deviation, times any factor
        return Sample(sd, abs(sd) / math.sqrt(2))
    for tag, study in c.records.items():
        for e, r in study['estimators'].items():
            for n, m, sd, used in zip(range(1, 7), r['mean'], r['sd'], r['n']):
                v[f'bias.{tag}.n{n}.{e}.mean'] = mean(100 * (m - 1), 100 * sd, used)
                v[f'bias.{tag}.n{n}.{e}.standard_error'] = deviation_of(100 * sd / math.sqrt(used) * to_paper)
        scatter = [study['estimators'][e]['sd'][0] for e in ESTIMATORS]
        ratios += [s / abs(closed_form(c, study['snr'])[e]) for e, s in zip(ESTIMATORS, scatter)]
        sd, share = study['estimators']['E2']['sd'], study['negative_E1_fraction'][5 if tag == 'snr10' else 4]
        spread, coherence = study['spread_fundamental'], study['coherence']
        v.update({
            **ends(f'results.sd.{tag}', (deviation_of(100 * s) for s in scatter)),
            f'results.sd_E2.{tag}.n1': deviation_of(sd[0]), f'results.sd_E2.{tag}.n6': deviation_of(sd[5]),
            f'results.sd_growth.{tag}': Sample(sd[5] / sd[0], sd[5] / sd[0]),       # errors of both, in quadrature
            f'results.negative.{tag}': mean(share, math.sqrt(share * (1 - share))),
            f'results.spread.{tag}': Sample(100 * spread['median']),
            f'results.spread.{tag}.largest': Sample(100 * spread['largest'])})
        for n in (1, 5, 6):
            v[f'results.coherence.{tag}.n{n}'] = mean(coherence['mean'][n - 1], coherence['sd'][n - 1])
        v.update({f'results.scatter.{tag}.{name}': Sample(x) for name, x in study['scatter_E2_median'].items()})
    v['bias.scatter_ratio'] = deviation_of(min(ratios))
    one, form = c.records['snr1']['estimators'], closed_form(c, 1.0)
    v['results.fundamental_difference'] = [
        mean(100 * (one[e]['mean'][0] - 1 - form[e]), 100 * one[e]['sd'][0], one[e]['n'][0]) for e in ESTIMATORS]
    v['conclusions.sixth'] = sixth = sorted(mean(*(one[e][k][5] for k in ('mean', 'sd', 'n'))) for e in ESTIMATORS)
    v |= ends('results.mean.n6', sixth)
    v['second.scatter'] = [deviation_of(100 * one[e]['sd'][1]) for e in ('E2', 'E3')]
    tests = c.records['snr10']['differences_fundamental']
    v['detection.t'] = Sample(max(abs(t['t']) for t in tests.values()))
    errors = {k: deviation_of(100 * c.bound * t['standard_error'] / t['scale'] * to_paper) for k, t in tests.items()}
    v['detection.line'] = errors.pop('E1_line')
    return v | ends('detection.components', errors.values())

def records_and_model(c) -> dict:
    """Means of the records less the closed form, in standard errors."""
    t = {(tag, e, n): (r['mean'][n - 1] - 1 - c.bias[tag, n][e]) / (r['sd'][n - 1] / math.sqrt(r['n'][n - 1]))
         for tag, study in c.records.items() for e, r in study['estimators'].items() for n in range(1, 7)}
    return {'results.largest_t': Sample(max(map(abs, t.values()))),
            'results.fundamental_t': [Sample(t['snr1', e, 1]) for e in ESTIMATORS]}

# Comparison ----------------------------------------------------------------------------------------------------------
FIG = 'readings: '
PARTS = (                                 # inputs that a part needs, and its function; the order matters for c.bias
    ('', settings), ('', transcribed), ('', arithmetic), ('', printed_responses), ('', uniform_compression),
    ('', pressures_and_slab), ('', record_design), ('tm2315_fig10', calibration_figure),
    ('tm2315_fig08', spectra_figures), ('tm2315_fig08 tm2315_fig10', band_excess), ('tm2315_fig07', temperature_figure),
    ('tm2315_fig04', calculated_spectra), ('tm2318_fig09', quiet_spectrum), ('tm2318_fig03a', response_figure),
    ('kerlin1971_fig13', later_figure), ('kerlin1971_fig14', repeated_test), ('model', model_numbers),
    ('model', heat_removal), ('model', model_records), ('model tm2318_fig03a', model_checks),
    ('model tm2318_fig03a', model_and_response), ('model kerlin1971_fig13', model_and_later_figure),
    ('records', record_numbers), ('model records', records_and_model),
    ('coefficient', lambda c: {'coefficient.ours': Sample(*c.coefficient)}))

def calculate(c) -> dict:
    """All numbers that the given inputs allow. ``c.failed`` receives why others are missing."""
    values = {}
    for names, part in PARTS:
        needs = tuple(FIG + x if x in RELEASE else x for x in names.split())
        if not any(n in c.absent for n in needs):
            try:
                values |= part(c)
            except Missing as exc:
                c.failed[needs] = str(exc)
            except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as exc:
                if not needs:
                    raise
                raise InputError(f'unusable input ({", ".join(needs)}): {exc!r}') from exc
    return values | {name: values[other] for name, other in pairs(REPEATED) if other in values}

def allowed(entry: dict, value, more: float = 0.0) -> bool:
    """Whether one value agrees with the printed one by the rule of the entry; ``more`` widens a rounding limit."""
    p, rule = number(entry['printed']), entry['rule']
    if not math.isfinite(value):
        return False
    x = value if isinstance(value, Fraction) else Fraction(float(value))
    if rule in ('exact', 'setting'):
        return abs(x - p) <= Fraction(1, 10**9) * (abs(p) or 1)
    if rule == 'within':
        return abs(x - p) <= number(entry['tolerance']) * abs(p)
    limit = HALF * number(entry['rounding_step']) + Fraction(more)
    return {'rounds': abs(x - p) <= limit, 'at_most': x <= p + limit, 'at_least': x >= p - limit}[rule]

def judge(c, entry: dict, values: dict) -> dict:
    """Result of one number of the list: ``result``, the calculated value or values, and a remark."""
    needs, name, paper = entry['needs'], entry['id'], c.slab['records']['replicates']
    from_figures = any(n.startswith(FIG) for n in needs)
    def answer(result, remark='', computed=None):
        return dict(result=result, computed=computed, remark=remark)
    if entry['class'] == 'not rerun':
        return answer('not rerun', entry['reason'])
    if lacking := [c.absent[n] for n in needs if n in c.absent]:
        return answer('input missing', '; '.join(lacking))
    if name not in values:
        reasons = [reason for part, reason in c.failed.items() if set(part) <= set(needs)]
        if c.own and from_figures:
            reasons.append('reading uncertainties, only in release 0.4.1')
        return answer('input missing', reasons[0]) if reasons else answer('disagrees', 'not calculated by this script')
    raw, printed = values[name], number(entry['printed'])
    samples = [x if isinstance(x, Sample) else Sample(x) for x in (raw if isinstance(raw, list) else [raw])]
    computed = [float(x.value) for x in samples]
    shown, more, remark = computed if isinstance(raw, list) else computed[0], [0.0] * len(samples), ''
    if c.example:
        return answer('not judged', 'invented numbers', shown)
    if c.own and from_figures:
        ratio = f'; computed/printed {computed[0] / float(printed):.4g}' if printed else ''
        return answer('not judged', 'your own readings' + ratio, shown)
    if entry['class'] == 'coefficient':
        u, limit = raw.spread, 3 * math.hypot(raw.spread, float(number(entry['printed_uncertainty'])))
        if u > LARGEST_COEFFICIENT_ERROR:
            return answer('not judged', f'uncertainty {u:.2g}, above {LARGEST_COEFFICIENT_ERROR}', shown)
        return answer('agrees' if abs(raw.value - float(printed)) <= limit else 'disagrees',
                      f'uncertainty {u:.2g}, limit {limit:.2g}', shown)
    cells = c.slab['geometry']['cells']
    if 'model' in needs and c.model.cells != cells:
        return answer('not judged', f'model with {c.model.cells} cells, not {cells}', shown)
    if 'records' in needs and c.records_cells != cells:
        return answer('not judged', f'records from a model with {c.records_cells} cells, not {cells}' if c.records_cells
                      else 'records do not name their model; repeat `msre_void_model.py records`', shown)
    if 'records' in needs and c.replicates != paper:
        if any(s.spread is None for s in samples):
            return answer('not judged', f'compared only with exactly {paper} replicates', shown)
        if c.replicates < FEWEST_REPLICATES:
            return answer('not judged', f'compared from {FEWEST_REPLICATES} replicates on', shown)
        more = [3 * s.spread * math.sqrt(1 / c.replicates + 1 / paper) for s in samples]
        remark = f'statistical allowance {max(more):.2g}, three standard errors'
    good = all(allowed(entry, s.value, m) for s, m in zip(samples, more))
    return answer('agrees' if good else 'disagrees', remark, shown)

# Output --------------------------------------------------------------------------------------------------------------
def write_figures(c, out: Path) -> list:
    """The values of the four figures of the paper, as far as the inputs allow."""
    made = []
    def write(k, header, rows):
        if rows:
            made.append(f'figure-{k}.csv')
            with open(out / made[-1], 'w', newline='', encoding='utf-8') as handle:
                writer = csv.writer(handle, lineterminator='\n')
                writer.writerow(header.split())
                writer.writerows([f'{x:.10g}' if isinstance(x, float) else x for x in row] for row in rows)
    # the four ends of the intervals are divided by the printed value
    write(1, 'model scheme harmonic printed_vol_percent printed_low printed_high '
             'recomputed_low recomputed_high consistent',
          [(e.model, e.scheme, e.n, e.printed, *(float(x / number(e.printed)) for x in (*e.interval, *e.value)),
            'yes' if e.agrees else 'no') for e in c.entries])
    curves = [(f'report, Model {m}', c.printed.tables['tm2318_table4'], f'model_{m}') for m in 'AB']
    curves += [(f'measured, {scheme}', c.printed.tables[name], 'G') for scheme, _, name in SCHEMES[1:]]
    ratios = [(label, int(number(f) / number(FIRST)), float(number(row[key]) / number(table[FIRST][key])))
              for label, table, key in curves for f, row in table.items()]
    moduli, records = [], []
    for r in RETURNS.values() if c.model else ():
        f, k = c.model.curve(r)
        ratios += [(f'model, r_T = {r:g}', n, c.model.at(n * F1, r) / c.model.at(F1, r)) for n in range(1, 7)]
        moduli += [(f'model, r_T = {r:g}', float(x), float(y)) for x, y in zip(f, k) if 0.005 <= x <= 0.2]
    if 'tm2318_fig03a' in c.figures:
        kind = 'invented numbers' if c.example else 'measured'
        moduli += [(kind, p.x, p.y) for p in c.figures['tm2318_fig03a']['measured'].clear()]
    for tag, snr in c.studies.items():
        records += [(f'{snr:g}', e, n, 'closed form', 1 + form[e], '')
                    for (key, n), form in (c.bias or {}).items() if key == tag for e in ESTIMATORS]
        records += [(f'{snr:g}', e, n, 'records', r['mean'][n - 1], r['sd'][n - 1])
                    for e, r in (c.records[tag]['estimators'].items() if c.records else ()) for n in range(1, 7)]
    write(2, 'curve harmonic modulus_over_fundamental', ratios)
    write(3, 'curve frequency_hz modulus', moduli)
    write(4, 'signal_to_noise estimator harmonic source void_over_true standard_deviation', records)
    return made

def show(computed) -> str:
    return ', '.join('-' if x is None else f'{x:.6g}' for x in (computed if isinstance(computed, list) else [computed]))

def write_table(c, paper: dict, results: list, out: Path) -> str:
    """table.json and table.txt; returns the summary."""
    def note(r):
        return f' ({r["remark"]})' if r['remark'] else ''
    total = {k: sum(r['result'] == k for r in results)
             for k in ('agrees', 'disagrees', 'input missing', 'not judged', 'not rerun')}
    copies = sum(r['result'] == 'agrees' and r['rule'] == 'setting' for r in results)
    same = sum(r['result'] == 'agrees' and r['rule'] == 'exact' and 'transcribed' in r['definition'] for r in results)
    lines = [f'{len(results)} numbers of the paper "{paper["paper"]}"', '']
    if c.example:
        lines += ['INVENTED NUMBERS: the readings are from the example file. Nothing is compared with the paper.', '']
    lines += [f'{k:<14}{n:5d}' for k, n in total.items()]
    lines[-5] += f'  ({total["agrees"] - same - copies} calculated, {same} transcribed, {copies} settings)'
    wrong = [f'  {r["id"]}: {r["printed"]}, {show(r["computed"])}, {r["place"]}{note(r)}' for r in results
             if r['result'] == 'disagrees']
    summary = '\n'.join([*lines, *(['', 'Disagreements (id, printed, computed, place):'] if wrong else []), *wrong, ''])
    text, place, reasons = [summary, 'Values of the figures: ' + ', '.join(write_figures(c, out))], None, {}
    for r in results:
        if r['result'] == 'not rerun':
            reasons.setdefault(r['remark'], []).append(f'    {r["id"]:<44}{r["printed"] or "":>12}  {r["place"]}')
            continue
        if r['place'] != place:
            place = r['place']
            text += ['', place, f'  {"id":<44}{"printed":>12}  {"computed":<28}{"unit":<16}result']
        text.append(f'  {r["id"]:<44}{r["printed"]:>12}  {show(r["computed"]):<28}{r["unit"] or "":<16}'
                    f'{r["result"]}{note(r)}')
    text += ['', 'Not rerun, with the reason:']
    for reason, rows in reasons.items():
        text += ['', f'  {reason}:', *rows]
    (out / 'table.txt').write_text('\n'.join(text) + '\n', encoding='utf-8')
    data = dict(format=OUTPUT_FORMAT, paper=paper['paper'], readings=c.source, invented_numbers=c.example, counts=total,
                numbers=results)
    (out / 'table.json').write_text(json.dumps(data, indent=1, allow_nan=False) + '\n', encoding='utf-8')
    return summary

# Command -------------------------------------------------------------------------------------------------------------
def load_loop(path: Path) -> dict:
    """The printed loop pressures and heights by name, as fractions."""
    items = load(path)['items']           # the inlet and outlet temperatures share names with the pressures
    out = {x['key']: number(x['number']) for item in items for x in item['values'] if x['unit'] != 'degF'}
    text = ' '.join(item['locator'] + ' ' + item['quote'] for item in items)      # the rest stands in the quotations
    for k, pattern in (('power', r'(\d+) Mw power'), ('flow', r'at (\d+) gpm'), ('temperature', r'lb/ft3, at (\d+)°F')):
        out[k] = number(re.search(pattern, text).group(1))
    return out

def load_records(directory: Path, inputs_sha256: str, slab: dict, model: Model | None) -> tuple:
    """The two studies of the synthetic records, the number of replicates, and the cells of their model or None."""
    path = directory / 'records.json'
    data = load(path, 'msre-void-records/1', f'; make it with msre_void_model.py records --model DIR --out {directory}')
    if data.get('inputs_sha256') != inputs_sha256:
        raise InputError(f'{path}: made with another msre_slab.yaml; repeat `msre_void_model.py run` and `records`')
    cells = data.get('model_cells') if data.get('response') else None
    try:
        if model and cells and not (cells == model.cells and model.gave(**data['response'])):
            raise InputError(f'{path}: not made from the model of --model; repeat `msre_void_model.py records`')
        studies = {f'snr{s["snr"]:g}': s for s in data['studies']}
        rows = [r for s in studies.values() for e in ESTIMATORS for r in zip(*(s['estimators'][e][k]
                                                                             for k in ('mean', 'sd', 'n')))]
        if data['harmonics'] != slab['records']['estimator_harmonics'] or set(studies) != {'snr10', 'snr1'}:
            raise ValueError('six harmonics and two noise levels expected')
        if len(rows) != 36 or any(None in r or r[2] < 2 for r in rows):
            raise ValueError('too few replicates for a standard deviation at every harmonic')
        return studies, int(data['replicates']), cells
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(f'{path}: {exc!r}') from exc

def gather(args) -> SimpleNamespace:
    """All inputs, and the few quantities that several parts share."""
    path = CONFIG / 'msre_slab.yaml'
    slab, digest = load(path, 'msre-void-slab/1'), hashlib.sha256(read_bytes(path)).hexdigest()
    c = SimpleNamespace(slab=slab, printed=Printed(CONFIG / 'msre_printed.yaml'), own=False, example=False, source=None,
                        loop=load_loop(CONFIG / 'msre_loop_pressures.yaml'), figures={}, bias=None, failed={})
    c.entries = void_entries(c)
    c.studies = {f'snr{s["snr"]:g}': s['snr'] for s in slab['records']['studies']}
    c.a, c.reference_void = slab['void']['coefficient_per_unit_void_fraction'], c.printed.value('tm2318_page40_vf_ref')
    c.k_calculated, c.k_measured = slab['printed_moduli']['K_calculated'], slab['printed_moduli']['K_measured']
    c.modulus = statistics.fmean(float(number(c.printed.modulus(s, FIRST))) for s, _, _ in SCHEMES)
    c.circuit = slab['flow']['core_transit_s'] + slab['flow']['loop_time_s']
    c.atmosphere, c.cover_gas = Fraction('14.696'), slab['void']['pressure_psia']
    outlet, inlet = (float(c.loop[k] + c.atmosphere) for k in ('reactor_outlet', 'reactor_inlet'))
    c.core_pressure = lambda density: outlet + float(c.loop['graphite_height']) / 24 * density / 144     # half of 64 in
    c.upper_pressure = lambda density: inlet + float(c.loop['vessel_height']) * density / 144
    fuel = float(c.loop['partially_enriched'])
    c.pressures = {'19.696': c.cover_gas, '21.696': outlet, '24.177': c.core_pressure(fuel),
                   '37.9': slab['void']['pressure_core_later_psia'], '57.140': c.upper_pressure(fuel)}
    runs = slab['void_coefficient_runs']
    thinning = math.log(1 / runs['salt_factor'])
    c.ours = math.log(runs['k_full'] / runs['k_thin']) / thinning
    c.ours_uncertainty = math.hypot(*(runs[f'{k}_uncertainty'] / runs[k] for k in ('k_full', 'k_thin'))) / thinning
    # Sidak limit of five t statistics at a joint level of 5 %
    c.bound = float(stats.t.ppf(1 - (1 - 0.95**(1 / 5)) / 2, slab['records']['replicates'] - 1))
    # core temperature rise, degF, at 8 MW: from the flow of the design report, and from Table I of Kerlin et al.
    power, flow = slab['thermal']['core_rise_power_MW'], float(c.loop['flow']) / 60 / 7.48051948 * fuel    # MW, lb/s
    c.rises = {'smaller': power / (flow * SALT_HEAT * 1.055056e-3),
               'larger': power * slab['flow']['core_transit_s'] / CORE_HEAT}
    if args.release_041:
        c.figures, c.source = release_figures(args.release_041, slab), 'release 0.4.1'
    elif args.readings:
        c.figures, c.example = own_figures(args.readings)
        c.own, c.source = True, 'example' if c.example else 'own'
    c.absent = {FIG + name: f'readings of {name}' + ('' if c.own else ' (--release-041 or --readings)')
                for name in RELEASE if name not in c.figures}
    c.absent |= {k: f'{k} (--{k})' for k in ('model', 'records', 'coefficient') if getattr(args, k) is None}
    c.model = Model(args.model, digest) if args.model else None
    c.records, c.replicates, c.records_cells = (
        load_records(args.records, digest, slab, c.model) if args.records else (None, 0, None))
    if args.coefficient:
        data = load(args.coefficient, 'msre-void-coefficient/1', '; make it with msre_void_model.py coefficient read')
        c.coefficient = [data.get(k) for k in ('coefficient', 'uncertainty')]
        if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in c.coefficient):
            raise InputError(f'{args.coefficient}: positive `coefficient` and `uncertainty` expected')
    return c

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    figures = parser.add_mutually_exclusive_group()
    for group, flag, metavar, text in (
            (parser, '--out', 'DIR', 'new directory for the results'),
            (parser, '--model', 'DIR', 'output of `msre_void_model.py run`'),
            (parser, '--records', 'DIR', 'output of `msre_void_model.py records`'),
            (parser, '--coefficient', 'FILE', 'output of `msre_void_model.py coefficient read`'),
            (figures, '--readings', 'FILE', 'your own readings of the figures'),
            (figures, '--release-041', 'DIR', 'checkout of the tag v0.4.1')):
        group.add_argument(flag, type=Path, metavar=metavar, help=text, required=flag == '--out')
    args = parser.parse_args(argv)
    try:
        if args.out.exists():
            raise InputError(f'{args.out}: exists already; name a new directory')
        paper, c = load(CONFIG / 'paper_numbers.json', NUMBERS_FORMAT), gather(args)
        values = calculate(c)
        results = [dict({k: e.get(k) for k in ('id', 'place', 'also_in', 'printed', 'unit', 'class', 'rule')},
                        **judge(c, e, values), definition=e['definition']) for e in paper['numbers']]
        args.out.mkdir(parents=True)
        print(write_table(c, paper, results, args.out), f'written: {args.out / "table.txt"}', sep='\n')
    except InputError as exc:
        print(f'msre_void_numbers: {exc}', file=sys.stderr)
        return 2
    return int(any(r['result'] == 'disagrees' for r in results))

if __name__ == '__main__':
    sys.exit(main())
