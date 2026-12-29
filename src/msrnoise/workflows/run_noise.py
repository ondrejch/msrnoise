"""``python -m msrnoise.workflows.run_noise <case.yaml> --output-dir <fresh>``: a
frequency-domain noise simulation.

The case (``schemas/noise_sim.schema.json``, :func:`msrnoise.config.load_noise_sim`)
names a run_case base case, a frequency grid, noise-source modes, ideal in-core
detectors, a source cross-spectral density and optional white detector noise.
The run computes, with :mod:`msrnoise.noise_sim` and
:mod:`msrnoise.spectra`:

* the critical system of the base case (``noise_sim.system_from_case``: as
  run_case, the flowing medium scaled to criticality by the reference's
  sigma_a scan; the verified band is the base case's frequency grid
  [min, max]). With the optional key ``critical_state: own`` (flowing base
  cases) the discrete system is then made exactly critical
  (``critical_state.own_critical_system``) before the modes and the
  feedback are built, and the manifest adds ``critical_record``. It matters
  at low frequency without feedback, or with feedback at low power. Below
  about 0.2 rad/s own is the closer one without feedback; from 0.25 to 0.5
  rad/s up (it depends on the loop) the default usually is, but there the
  two differ by a few tenths of a percent at most on 512 cells; the
  difference grows with the cell width;
* ``K[f, detector, mode]`` per unit mode amplitude at omega_rad_s = 2 pi f_hz
  (``noise_sim.kernel``: one factorization per omega for every mode);
* ``S_y = K S_q K^H + S_e`` (``spectra.propagate_csd``), the APSD, coherence
  gamma^2 = |S_ij|^2/(S_ii S_jj) (NaN where S_ii <= 0 or S_jj <= 0) and phase
  arg S_ij;
* optional band variances of every detector's APSD
  (``spectra.band_variance``, always checked against the verified band's
  lower edge);
* with an optional ``feedback`` block, temperature
  reactivity feedback through :mod:`msrnoise.feedback`: K is the closed-loop
  kernel (``feedback.kernel``, route 'augmented' by default; with every
  reactivity coefficient exactly 0.0 it is ``noise_sim.kernel``'s bit for
  bit), and the spectra.npz adds K_open (the open-loop kernel), dT_salt and
  dT_graphite [f, mode, node] (K), dT_outlet [f, mode] (K), power [f, mode]
  (dP/P0), thermal_backward_error, answer_error [f, mode], thermal_above_omega_res [f]
  (the limit omega_T of the upwind salt rows; all False where it does not apply, then
  thermal_omega_res_rad_s is NaN), thermal_omega_res_rad_s,
  thermal_omega_res_json and node_edges_cm, all per unit mode amplitude;
  the manifest records the resolved block and the kernel record. Without
  the block every output is as before the block existed. ``feedback.route``
  selects feedback.kernel's route ('augmented', the default, or 'loop'). A
  mode of kind inlet_temperature (no terms; flowing base cases with a
  feedback block only) is feedback's inlet-temperature mode, 1 K of inlet
  salt temperature per unit amplitude: it gives its kernel column,
  temperatures and power;
* the inlet-temperature noise source: such a
  mode's source_csd entries are the density of dT_in, a zero-mean
  stationary inlet salt temperature deviation added at the core inlet
  after the loop return (T_in = r_T T_out(t - tau_L) + dT_in), in K^2 per
  frequency unit on the diagonal and K x the unit of mode j off it,
  converted like every entry; it reaches S_y through its kernel column
  (zero when every reactivity coefficient is exactly 0.0, while the
  temperatures still respond). With a feedback block on a flowing base
  case the spectra.npz adds the one-sided per-Hz APSDs (K^2/Hz) of the
  outlet and core inlet salt temperatures, S_T_x[f] = Re(t_x S_q t_x^H)
  with t_out[f, m] = dT_outlet[f, m] and t_in[f, m] = H_T dT_outlet[f, m]
  + [m an inlet-temperature mode], H_T = r_T exp(-i omega tau_L) on a
  loop and 0 on an open inlet (S_T_outlet, S_T_inlet; they join the
  finiteness check);
* density and void feedback (opt-in): channel
  forms expansion (density_void.SaltExpansion: salt thermal expansion with
  leakage and removal), void (density_void.VoidChannels, the temperature
  part of ``feedback.void_law``, the ideal-gas law) and set
  (density_void.ChannelSet, one part per effect); a mode of kind pressure
  (density_void.PressureMode, dP/P0 through the void law) and an optional
  ``effect`` on a mode with terms (density_void.attributed). The loader
  applies density_void.accounting's rules (a refusal is a ConfigError,
  exit 2); with any of these objects the manifest's kernel record holds
  ``accounting`` (each effect once with its role) and the applicability
  is APPLICABILITY_DENSITY_VOID, its summary naming only the salt
  expansion and void that the feedback channels carry. Without
  them every output is as before.

Stored conventions: every density one-sided per Hz (variance = integral_0^inf
S(f) df), S_ij = E[Y_i conj(Y_j)], harmonic exp(+i omega t), both frequency
axes (f_hz in Hz, omega_rad_s in rad/s), K oriented [f, detector, mode].
Input densities declare per Hz / per rad/s and one- / two-sided and are
converted on input (spectra.to_one_sided_per_hz).

Checks (exit 1 on failure, outputs written, ``verification_passed: false``):
finiteness of every stored array (coherence NaN only where S_ii <= 0 or
S_jj <= 0);
S_y Hermitian and positive semidefinite at every frequency
(``spectra.check_csd``: rtol 1e-12, atol 1e-12 max|S_y(f)|); coherence <=
1 + 1e-12; every per-omega, per-mode componentwise backward error
<= ``max_backward_error`` (default the base case's). A solve that fails at
one omega leaves a NaN row (``solve_failed``) and fails the finiteness check.
With a feedback block the finiteness check also covers its numeric arrays,
and the backward-error check also judges thermal_backward_error (the thermal
rows of the closed-loop solve, or in the zero short-circuit the thermal
solve that gives the temperatures), with the same threshold.

Behaviour copied from :mod:`msrnoise.workflows.run_case`: a ``.writing``
lock, an existing output is refused, ``resolved_config.json`` and
``spectra.npz`` (case, physics and source sha256 embedded), and
``manifest.json`` written last and atomically (the completion marker).
Exit codes: 0 pass; 1 a check failed (all three outputs written,
``verification_passed: false``); 2 invalid input (ConfigError, an all-zero
explicit shape included) or any other error, an unexpected exception
included, and a zero-forcing mode (a mode whose assembled
forcing, neutron and precursor parts, is exactly zero at some omega; refused
before the solve, naming the mode and omega): the run
writes no manifest (the completion marker), so exit 1 always means a failed
check with outputs written. A failure while printing the summary after
the outputs are written is reported on stderr (``noise case summary failed:
<Type>: <message>``) and leaves the code 0 or 1.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .. import __version__, config, spectra
from .. import density_void as dv
from .. import feedback as fb
from .. import noise_sim as ns
from .run_case import _source_hash

ARTIFACT = 'spectra.npz'
OUTPUT_NAMES = (ARTIFACT, 'resolved_config.json', 'manifest.json')
ARTIFACT_SCHEMA_VERSION = 1
COHERENCE_ATOL = 1e-12          # 0 <= gamma^2 <= 1 + 1e-12
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'OPENBLAS_CORETYPE')
SPECTRAL_DENSITY_CONVENTION = ('one-sided power spectral density per Hz; '
                               'variance = integral_0^inf S(f) df')
CROSS_SPECTRUM_CONVENTION = 'S_ij = E[Y_i conj(Y_j)]'
HARMONIC_CONVENTION = 'exp(+i*omega*t)'
K_AXES = ('f', 'detector', 'mode')
UNCERTAINTY = 'none (deterministic first-order response)'
APPLICABILITY = dict(
    summary='no feedback; ideal in-core detectors; not watts',
    response=('first-order linear response about the critical steady state; no '
              'feedback (no thermal or density feedback)'),
    detectors=('ideal in-core detectors (uniform, window, point): no transport to an '
               'ex-core location, no shielding or efficiency, no counting statistics; '
               'optional white additive detector noise only'),
    normalization=('absolute detector outputs are per unit production normalization ('
                   + ns.PHI0_NORMALIZATION + '); own outputs are delta y / y0'),
    time_domain='no time-domain synthesis')
APPLICABILITY_FEEDBACK = dict(
    APPLICABILITY,
    summary='temperature reactivity feedback (closed loop); ideal in-core detectors; not watts',
    response=('first-order linear response about the critical steady state with temperature '
              'reactivity feedback (msrnoise.feedback, closed loop): '
              'salt and graphite node temperatures, instantaneous fission power proportional '
              'to production, the medium of the base case taken as the at-power medium; with '
              'every reactivity coefficient exactly 0.0 the kernel is the open-loop one bit '
              'for bit and the temperatures are its thermal response'),
    feedback_limits=('not modeled: decay heat, heat-exchanger and secondary-loop dynamics '
                     '(the loop is a pure delay with a temperature return fraction), a '
                     'self-consistent at-power steady state, a leakage channel, void, pressure '
                     'and flow-rate feedback; the upwind salt temperature rows are verified '
                     'only up to thermal_omega_res (a single-pass estimate)'))
# a model with density and void objects (density_void.needs_record)
APPLICABILITY_DENSITY_VOID = dict(
    APPLICABILITY_FEEDBACK,
    summary=('temperature reactivity feedback with salt expansion and void (closed loop); ideal '
             'in-core detectors; not watts'),
    feedback_limits=('not modeled: decay heat, heat-exchanger and secondary-loop dynamics '
                     '(the loop is a pure delay with a temperature return fraction), a '
                     'self-consistent at-power steady state, the salt speed change of the '
                     'expansion (u held: constant volumetric flow), the transported gas mass, '
                     'graphite expansion, pressure as a state (a pressure mode is a prescribed '
                     'driver, uniform in the core and quasi-static) and flow-rate feedback; the '
                     'upwind salt temperature rows are verified only up to thermal_omega_res '
                     '(a single-pass estimate)'),
    accounting=('one accounting of each effect (density_void.accounting): '
                'the kernel record\'s accounting lists each effect once '
                'with its role; a mode attributed to an effect that a channel or a driver '
                'already carries is refused at load'))
OWN_STATE_BAND_NOTE = ('; the base case is checked at the critical state of the continuous model, not at '
                       'the system\'s own one that this run uses (critical_record)')
FEEDBACK_ROUTE = 'augmented'    # feedback.kernel's route of record (the default)
INLET_UNIT_TEXT = 'K (inlet salt temperature deviation dT_in)'
# temperature APSDs, flowing base cases with a feedback block
TEMPERATURE_SPECTRA = ('S_T_outlet', 'S_T_inlet')
TEMPERATURE_SPECTRA_AXES = dict(S_T_outlet=['f'], S_T_inlet=['f'])
TEMPERATURE_SPECTRA_UNIT = '(K) squared per Hz (one-sided)'
TEMPERATURE_SPECTRA_OUTPUTS = dict(
    S_T_outlet=('one-sided per-Hz APSD of the outlet salt temperature deviation (K^2/Hz), [f]: '
                'S_T_outlet[f] = Re(t_out[f] S_q[f] t_out[f]^H), t_out[f, m] = dT_outlet[f, m] '
                '(spectra.propagate_csd with t_out as a one-row kernel, the orientation of '
                'S_y)'),
    S_T_inlet=('one-sided per-Hz APSD of the core inlet salt temperature deviation T_in = H_T '
               'T_out + dT_in (K^2/Hz), [f]: S_T_inlet[f] = Re(t_in[f] S_q[f] t_in[f]^H), '
               't_in[f, m] = H_T(omega_f) dT_outlet[f, m] + [m is an inlet-temperature mode], '
               'H_T = r_T exp(-i omega tau_L) on a loop (r_T = loop_return_fraction_T, tau_L '
               'the base case loop time; kernel_record.derived.loop) and 0 on an open inlet; '
               'with H_T = 0 and one inlet-temperature mode it is that mode\'s S_q diagonal '
               'entry, with r_T > 0 it differs from it (the returned outlet temperature adds '
               'to dT_in)'))
INLET_SOURCE = dict(
    definition=('the density of dT_in(t), a zero-mean stationary inlet salt temperature '
                'deviation (K) added at the core inlet after the loop return: T_in(t) = r_T '
                'T_out(t - tau_L) + dT_in(t) on a loop, T_in = dT_in on an open '
                'inlet; its one-sided per-Hz density (K^2/Hz) is the '
                'inlet-temperature mode\'s diagonal entry of S_q, S_q[in, j] = E[dT_in '
                'conj(Q_j)] (K x the unit of mode j, per Hz) off it; with r_T = 0 or an open '
                'inlet it is the APSD of the inlet temperature, with r_T > 0 that APSD is '
                'S_T_inlet'),
    coupling=('S_y = K S_q K^H + S_e through the inlet column of K (the closed-loop solve '
              'with Wc/(w_0 M_f) on the first salt row; detector unit per K); with every '
              'reactivity coefficient exactly 0.0 the column is exactly 0 and the source adds '
              'nothing to S_y while the temperatures respond; with power_W = 0 and nonzero '
              'coefficients the column is the zero-power response to the temperature '
              'reactivity carried from the inlet'),
    correlation=('independent of the other modes unless correlated through S_q\'s '
                 'off-diagonal entries (a level matrix with level_imag, or explicit values '
                 'with values_imag); the inlet column already holds the reactivity of the '
                 'temperature channels, so a separate absorption or fission mode for the same '
                 'temperature-driven density change counts it twice (not checked)'))
FEEDBACK_FINITE = ('K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                   'thermal_backward_error')
FEEDBACK_AXES = dict(K_open=list(K_AXES), dT_salt=['f', 'mode', 'node'],
                     dT_graphite=['f', 'mode', 'node'], dT_outlet=['f', 'mode'],
                     power=['f', 'mode'], thermal_backward_error=['f', 'mode'],
                     thermal_above_omega_res=['f'], node_edges_cm=['node edge'],
                     answer_error=['f', 'mode'])
AMPLITUDE_UNIT_CONVENTION = ('relative (delta X/X, dimensionless) is the primary '
                             'convention and the default; absolute (1/cm for cross '
                             'sections, n/(cm^3 s) for an external source) only with an '
                             'explicit unit')
BAND_VARIANCE_SEMANTICS = (
    'spectra.band_variance on the APSD of every detector over the grid points with '
    'band_hz[0] <= f <= band_hz[1] (one-sided per Hz; variance = integral S(f) df over '
    'the band, in the squared detector unit). run_noise always passes verified_min_hz '
    '(the verified band lower edge in Hz), so verified_band_checked is True and '
    'below_verified_band is True or False (checked); spectra.band_variance reports '
    'below_verified_band = None (unchecked) only when called without verified_min_hz, '
    'which run_noise never does. below_band refuse: a band reaching below the edge is '
    'refused at load (ConfigError); flag: integrated and flagged. above_verified_band '
    'and advected_above_omega_res: any grid point of the band carries that flag (the '
    'verified-band flags do not cover the advected limit). computed: the variance was '
    'computed (False after a failed solve: the APSD is not finite, the variance is NaN); '
    'the edges, point count and flags depend on the grid alone and are recorded either '
    'way.')


# ------------------------------------------------------------ case objects

def build_shape(cfg: dict) -> ns.Shape:
    kind = cfg['kind']
    if kind == 'uniform':
        return ns.uniform()
    if kind == 'window':
        return ns.window(cfg['x_lo_cm'], cfg['x_hi_cm'])
    if kind == 'gaussian':
        return ns.gaussian(cfg['x0_cm'], cfg['width_cm'])
    if kind == 'advected':
        return ns.advected()
    values = np.array(cfg['values'], dtype=float)
    if 'values_imag' in cfg:
        values = values + 1j*np.array(cfg['values_imag'], dtype=float)
    return ns.explicit(values)


def _groups(value):
    return tuple(value) if isinstance(value, list) else value


def build_modes(case: dict) -> list:
    """ns.Mode per resolved mode, in case order; a mode of kind
    inlet_temperature is feedback.inlet_temperature_mode (1 K of inlet
    salt temperature per unit amplitude); a mode of kind pressure is
    density_void.PressureMode (dP/P0 per unit amplitude, the case's void law
    and the mode's shares); a mode with an
    effect is density_void.attributed(mode, effect)."""
    law = config.noise_void_law(case.get('feedback'))
    out = []
    for m in case['modes']:
        if m.get('kind') == config.NOISE_INLET_KIND:
            out.append(fb.inlet_temperature_mode(m['name']))
        elif m.get('kind') == config.NOISE_PRESSURE_KIND:
            out.append(dv.PressureMode(m['name'], law, config.noise_share_dict(m)))
        else:
            mode = ns.Mode(m['name'], tuple(
                ns.Term(t['kind'], build_shape(t['shape']), _groups(t['groups']), t['unit'],
                        t['coefficient']) for t in m['terms']))
            out.append(dv.attributed(mode, m['effect']) if 'effect' in m else mode)
    return out


def build_detectors(case: dict) -> list:
    """ns.Detector per resolved detector, in case order."""
    return [ns.Detector(d['name'], d['kind'], x_lo_cm=d.get('x_lo_cm'),
                        x_hi_cm=d.get('x_hi_cm'), x_cm=d.get('x_cm'),
                        groups=_groups(d['groups']), normalization=d['normalization'],
                        electronics=d.get('electronics')) for d in case['detectors']]


def build_feedback(case: dict, system):
    """feedback.FeedbackModel of the resolved ``feedback`` block, or None
    without it. A density form (or part) is built on the critical system
    (feedback.density_channels: the system's sigma_a and nu_sigma_f); the
    forms expansion, void and set are
    density_void.SaltExpansion, VoidChannels (the case's void law) and
    ChannelSet of the parts in order (config.noise_channels)."""
    ns.refuse_cell_system(system, 'workflows.run_noise.build_feedback')
    block = case.get('feedback')
    if block is None:
        return None
    th = dict(block['thermal'])
    if isinstance(th['nodes'], list):
        th['nodes'] = tuple(th['nodes'])
    thermal = fb.ThermalModel(**th)
    channels = config.noise_channels(block['channels'], config.noise_void_law(block), system)
    return fb.FeedbackModel(thermal, channels)


def source_csd(case: dict, f_hz: np.ndarray) -> np.ndarray:
    """S_q[f, mode, mode], stored one-sided per Hz (converted from the
    declared unit by the spectra builders)."""
    s = case['source_csd']
    per, sides = s['unit']['per'], s['unit']['sides']
    if s['kind'] == 'explicit':
        values = np.array(s['values'], dtype=float)
        if 'values_imag' in s:
            values = values + 1j*np.array(s['values_imag'], dtype=float)
        return spectra.explicit_csd(f_hz, values, per, sides)
    level = s['level']
    if isinstance(level, list) and isinstance(level[0], list):
        level = np.array(level, dtype=float)
        if 'level_imag' in s:
            level = level + 1j*np.array(s['level_imag'], dtype=float)
    else:
        level = np.array(level, dtype=float)
    if s['kind'] == 'white':
        return spectra.white_csd(f_hz, level, per, sides)
    return spectra.lowpass_csd(f_hz, level, s['corner_hz'], per, sides)


def detector_noise(case: dict, f_hz: np.ndarray):
    """S_e[f, detector, detector] (diagonal, stored one-sided per Hz) in
    detector order, or None without detector noise."""
    dn = case['detector_noise']
    if dn is None:
        return None
    levels = [dn['levels'][d['name']] for d in case['detectors']]
    return spectra.white_detector_noise(f_hz, levels, dn['unit']['per'], dn['unit']['sides'])


# ----------------------------------------------------------------- kernel

def mode_forcing_record(system, modes, omega, feedback=None) -> dict:
    """The forcing record of the manifest (``forcing_max_abs``) and the
    zero-forcing refusal.

    For omega in grid order and modes in case order, ``(b_n, b_C) =
    mode.forcing(system, omega)``; the first pair whose neutron part has no
    nonzero entry and whose precursor part is None or has no nonzero entry
    raises ValueError naming the mode and omega (rad/s). No tolerance: only
    an exactly zero forcing (cancelling terms, a shape that rounds to zero on
    the mesh) is refused. Otherwise returns ``{'per_mode': {name:
    {'neutron': [F floats], 'precursor': [F floats] or None}}, 'definition':
    ..., 'reported_only': True}`` with the largest modulus of each part per
    omega. Reads the forcing only (``noise_sim.kernel`` is not called, and
    the kernel is unchanged).

    An inlet-temperature mode (feedback.InletTemperatureMode; it needs the
    feedback model) has no neutron or precursor forcing and is not checked:
    its entry is ``{'neutron': None, 'precursor': None, 'thermal_inlet':
    [F floats]}``, the modulus of its forcing of the first salt node's row
    per K (feedback.thermal_block inlet_input, 1/s), and the definition
    says so (only when such a mode is present)."""
    ns.refuse_cell_system(system, 'workflows.run_noise.mode_forcing_record')
    omega = np.asarray(omega, dtype=float)
    inlet = [m.name for m in modes if isinstance(m, fb.InletTemperatureMode)]
    neutron = {m.name: [] for m in modes}
    precursor = {m.name: [] for m in modes}
    thermal = {name: [] for name in inlet}
    for w in omega:
        w = float(w)
        if inlet:
            q = float(np.abs(fb.thermal_block(system, feedback, w)['inlet_input']).max())
        for m in modes:
            if m.name in thermal:
                thermal[m.name].append(q)
                continue
            b_n, b_c = dv.unwrap(m).forcing(system, w)
            if not np.any(b_n) and (b_c is None or not np.any(b_c)):
                raise ValueError(f'mode {m.name!r}: the assembled forcing (neutron and '
                                 'precursor parts) is exactly zero at omega = '
                                 f'{float(w)!r} rad/s (a zero-forcing mode, e.g. cancelling '
                                 'terms or a shape that is zero on every cell)')
            neutron[m.name].append(float(np.abs(b_n).max()))
            precursor[m.name].append(None if b_c is None else float(np.abs(b_c).max()))
    per_mode = {m.name: ({'neutron': None, 'precursor': None, 'thermal_inlet': thermal[m.name]}
                         if m.name in thermal else
                         {'neutron': neutron[m.name],
                          'precursor': (None if all(v is None for v in precursor[m.name])
                                        else precursor[m.name])})
                for m in modes}
    definition = (
        'per mode, at the k-th omega of omega_rad_s: neutron[k] = max |b_n| over groups and '
        'cells and precursor[k] = max |b_C| over families and cells (numpy abs) of the '
        "mode's assembled forcing per unit mode amplitude (Mode.forcing: the sum of its "
        'terms, the right-hand side of the noise solve); precursor null when the forcing has '
        'no precursor part. Reported only: no check reads it, and its last bits may differ '
        'between hosts (it is never compared bitwise). A mode whose assembled forcing is '
        'exactly zero (both parts) at any omega is refused before the solve (exit 2), with no '
        'tolerance; a nonzero forcing so small that the spectra underflow (about 1e-160) is '
        'not refused')
    if inlet:
        definition += (
            '. An inlet-temperature mode (feedback, 1 K of inlet salt temperature per unit '
            'amplitude) has no neutron or precursor forcing and is not checked: neutron and '
            'precursor null, thermal_inlet[k] = the modulus of its forcing of the first salt '
            'node\'s row per K (feedback.thermal_block inlet_input, 1/s, Wc/(w_0 M_f))')
    return {'per_mode': per_mode, 'definition': definition, 'reported_only': True}


def compute_kernel(system, modes, detectors, omega, feedback=None,
                   route=None, backward_limit=fb.ANSWER_RTOL) -> dict:
    """noise_sim.kernel on the whole grid, or with a feedback model
    feedback.kernel (route: 'augmented', the default, or 'loop';
    backward_limit: the largest backward error the run accepts, for the
    kernel's record of the answers' errors); if a solve fails
    (ArithmeticError, e.g. a non-finite solve, RuntimeError, e.g. an
    exactly singular factorization, or numpy.linalg.LinAlgError, e.g. a
    singular dense solve of route 'loop') the grid is solved omega by omega and
    each failing omega gets a NaN row of K and backward_error,
    solve_failed True, its band flags (spectra.band_flags) and
    advected_above_omega_res True for every advected mode (unverified);
    with feedback also NaN rows of K_open, the temperatures, the power and
    thermal_backward_error, and its thermal_above_omega_res
    (from the grid alone). Every solved row equals the whole-grid call's bit
    for bit (each omega is an independent solve)."""
    ns.refuse_cell_system(system, 'workflows.run_noise.compute_kernel')
    F = omega.size

    def solve(om):
        if feedback is None:
            return ns.kernel(system, modes, detectors, om)
        return fb.kernel(system, feedback, modes, detectors, om,
                         route=FEEDBACK_ROUTE if route is None else route,
                         backward_limit=backward_limit)

    try:
        kr = solve(omega)
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        pass
    else:
        return dict(kr, solve_failed=np.zeros(F, dtype=bool), solve_errors=[])
    rows, errors = [], []
    for k in range(F):
        try:
            rows.append(solve(omega[k:k+1]))
        except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
            rows.append(None)
            errors.append({'omega_rad_s': float(omega[k]), 'error': f'{type(exc).__name__}: {exc}'})
    good = [r for r in rows if r is not None]
    if not good:
        raise RuntimeError(f'every noise solve failed (first: {errors[0]["error"]})')
    kr = dict(good[0])
    D, M = len(detectors), len(modes)
    adv = np.array([dv.unwrap(m).advected for m in modes])
    K = np.full((F, D, M), np.nan+0j)
    be = np.full((F, M), np.nan)
    below, above = np.zeros(F, dtype=bool), np.zeros(F, dtype=bool)
    adv_above = np.zeros((F, M), dtype=bool)
    for k, r in enumerate(rows):
        if r is None:
            flags = spectra.band_flags(omega[k:k+1], system.verified_band_rad_s)
            below[k], above[k] = flags['below_verified_band'][0], flags['above_verified_band'][0]
            adv_above[k] = adv
            continue
        K[k], be[k] = r['K'][0], r['backward_error'][0]
        below[k], above[k] = r['below_verified_band'][0], r['above_verified_band'][0]
        adv_above[k] = r['advected_above_omega_res'][0]
    f_hz, omega = spectra.frequency_axes(omega)
    kr.update(omega_rad_s=omega, f_hz=f_hz, K=K, backward_error=be, below_verified_band=below,
              above_verified_band=above, advected_above_omega_res=adv_above,
              solve_failed=np.array([r is None for r in rows]), solve_errors=errors)
    if feedback is not None:
        nT = good[0]['dT_salt'].shape[2]
        fill = dict(K_open=np.full((F, D, M), np.nan+0j),
                    dT_salt=np.full((F, M, nT), np.nan+0j),
                    dT_graphite=np.full((F, M, nT), np.nan+0j),
                    dT_outlet=np.full((F, M), np.nan+0j), power=np.full((F, M), np.nan+0j),
                    thermal_backward_error=np.full((F, M), np.nan),
                    answer_error=np.full((F, M), np.nan))
        parts = {key: np.full((F,)+v.shape[1:], np.nan)
                 for key, v in good[0]['answer_errors'].items()}
        for k, r in enumerate(rows):
            if r is not None:
                for key, arr in fill.items():
                    arr[k] = r[key][0]
                for key, arr in parts.items():
                    arr[k] = r['answer_errors'][key][0]
        tres = kr['thermal_omega_res']
        t_above = None if tres is None else omega > tres['omega_T_rad_s']
        record = dict(kr['record'], solved='omega by omega (a whole-grid solve failed)')
        record['flags'] = dict(record['flags'],
                               thermal_above_count=(None if t_above is None
                                                    else int(t_above.sum())),
                               below_verified_band_count=int(below.sum()),
                               above_verified_band_count=int(above.sum()))
        est = [r['record']['answer_error'] for r in good]
        record['answer_error'] = dict(
            est[0], largest={key: max(e['largest'][key] for e in est) for key in est[0]['largest']},
            **{key: [x for e in est for x in e[key]] for key in ('warnings',
                                                                 'accepted_by_estimate')})
        kr.update(fill, answer_errors=parts, thermal_above_omega_res=t_above, record=record)
    return kr


def propagate(K, S_q, S_e) -> np.ndarray:
    """S_y = K S_q K^H + S_e (spectra.propagate_csd) on the rows of K that
    are finite (every row in a run without a failed solve: one call on the
    whole grid); NaN rows elsewhere."""
    ok = np.all(np.isfinite(K), axis=(1, 2))
    if ok.all():
        return spectra.propagate_csd(K, S_q, S_e)
    s_y = np.full((K.shape[0], K.shape[1], K.shape[1]), np.nan+0j)
    if ok.any():
        s_y[ok] = spectra.propagate_csd(K[ok], S_q[ok], None if S_e is None else S_e[ok])
    return s_y


def loop_return(system, feedback, omega) -> np.ndarray:
    """H_T(omega) (F,) complex: the fraction of the outlet salt temperature
    deviation that reaches the core inlet, r_T exp(-i omega tau_L) on a loop
    (feedback's own loop entry, r_T = loop_return_fraction_T, tau_L the
    system's loop time) and 0 on an open inlet."""
    ns.refuse_cell_system(system, 'workflows.run_noise.loop_return')
    if feedback.thermal.plant is not None:
        raise ValueError('run_noise has no plant return: feedback.thermal.plant is set, and '
                         'the pure-delay H_T(omega) here would be wrong for it; take the '
                         "plant's H_T(omega) from feedback.kernel (PlantReturn)")
    if feedback.thermal.separate_heat_transport:
        raise ValueError('run_noise has no separate heat transport: feedback.thermal sets '
                         'heat_speed_cm_s and heat_loop_time_s, and H_T(omega) here takes the '
                         "system's loop time")
    omega = np.asarray(omega, dtype=float)
    if system.loop_time_s is None:
        return np.zeros(omega.size, dtype=complex)
    return feedback.thermal.loop_return_fraction_T*np.exp(-1j*omega*float(system.loop_time_s))


def temperature_spectra(system, feedback, modes, kr, S_q) -> dict:
    """S_T_outlet and S_T_inlet (F,), one-sided per Hz in K^2/Hz:
    S_T_x[f] = Re(t_x[f] S_q[f] t_x[f]^H)
    with t_out[f, m] = dT_outlet[f, m] and t_in[f, m] = H_T(omega_f)
    dT_outlet[f, m] + [m an inlet-temperature mode] (loop_return), each
    through :func:`propagate` as a one-row kernel (the orientation of S_y;
    NaN rows where a solve failed). Empty on a stagnant system (no inlet)."""
    ns.refuse_cell_system(system, 'workflows.run_noise.temperature_spectra')
    if system.kind != 'flowing':
        return {}
    t_out = np.asarray(kr['dT_outlet'])
    inlet = np.array([1.0 if isinstance(m, fb.InletTemperatureMode) else 0.0 for m in modes])
    t_in = loop_return(system, feedback, kr['omega_rad_s'])[:, None]*t_out+inlet[None, :]
    return {name: propagate(t[:, None, :], S_q, None)[:, 0, 0].real.copy()
            for name, t in (('S_T_outlet', t_out), ('S_T_inlet', t_in))}


# ------------------------------------------------------------------ gates

def _flagged(omega, mask) -> list:
    return [float(w) for w in np.asarray(omega)[np.asarray(mask)]]


def evaluate_gates(arrays: dict, max_backward_error: float) -> dict:
    """The run_noise checks on the stored arrays (pure; no solver):

    * finite: K, S_q, S_e, S_y, apsd, phase, y0, backward_error and
      band_variance finite; coherence finite where S_ii > 0 and S_jj > 0
      and NaN exactly where S_ii <= 0 or S_jj <= 0 (undefined; each APSD
      tested on its own, so a product S_ii S_jj that underflows to 0 or
      overflows does not decide it);
    * hermitian_psd: S_y at every frequency passes spectra.check_csd
      (Hermitian with rtol 1e-12, atol 1e-12 max|S_y(f)|; smallest eigenvalue
      >= -1e-12 max|S_y(f)|), the propagate_csd rule;
    * coherence: every defined gamma^2 <= 1 + COHERENCE_ATOL;
    * backward_error: every per-omega, per-mode componentwise backward error
      finite and <= max_backward_error.

    arrays: omega_rad_s, K, S_q, S_e, S_y, apsd, coherence, phase, y0,
    backward_error, band_variance; with a feedback block (thermal_backward_error
    present) also K_open, dT_salt, dT_graphite, dT_outlet, power and
    thermal_backward_error, and on a flowing base case S_T_outlet and
    S_T_inlet: they join the finite check, and
    the backward_error check judges thermal_backward_error too (same
    threshold). With answer_error present (feedback.kernel's estimated
    relative error of the answers) a mode at a frequency whose finite backward
    errors exceed the threshold passes when that estimate is within
    min(threshold, feedback.ANSWER_RTOL); where the backward errors pass and
    the estimate is above feedback.ANSWER_WARN_RTOL, the check records a
    warning and its verdict stays."""
    omega = np.asarray(arrays['omega_rad_s'])
    s_y = np.asarray(arrays['S_y'])
    apsd, coh = np.asarray(arrays['apsd']), np.asarray(arrays['coherence'])
    defined = (apsd[:, :, None] > 0) & (apsd[:, None, :] > 0)
    with_feedback = 'thermal_backward_error' in arrays
    extra = ((FEEDBACK_FINITE+tuple(k for k in TEMPERATURE_SPECTRA if k in arrays))
             if with_feedback else ())
    finite = {k: bool(np.all(np.isfinite(arrays[k])))
              for k in ('K', 'S_q', 'S_e', 'S_y', 'apsd', 'phase', 'y0', 'backward_error',
                        'band_variance') + extra}
    coh_defined_finite = bool(np.all(np.isfinite(coh[defined])))
    coh_nan_undefined = bool(np.all(np.isnan(coh[~defined])))
    row_finite = np.array([all(np.all(np.isfinite(np.asarray(arrays[k])[i]))
                               for k in ('K', 'S_y', 'apsd', 'phase', 'backward_error') + extra)
                           for i in range(omega.size)])
    gates = {'finite': {
        'pass': all(finite.values()) and coh_defined_finite and coh_nan_undefined,
        'arrays': finite, 'coherence_finite_where_defined': coh_defined_finite,
        'coherence_nan_only_where_undefined': coh_nan_undefined,
        'n_coherence_undefined': int((~defined).sum()),
        'failing_omega_rad_s': _flagged(omega, ~row_finite),
        'rule': ('every stored array finite; coherence NaN exactly where S_ii <= 0 or '
                 'S_jj <= 0 (undefined)')}}
    psd_ok = np.zeros(omega.size, dtype=bool)
    herm = np.full(omega.size, np.nan)
    min_eig = np.full(omega.size, np.nan)
    for k in range(omega.size):
        a = s_y[k]
        try:
            spectra.check_csd(a[None], 'S_y')
            psd_ok[k] = True
        except ValueError:
            psd_ok[k] = False
        if np.all(np.isfinite(a)):
            scale = max(float(np.abs(a).max()), np.finfo(float).tiny)
            herm[k] = float(np.abs(a-a.conj().T).max())/scale
            min_eig[k] = float(np.linalg.eigvalsh(a).min())/scale
    gates['hermitian_psd'] = {
        'pass': bool(psd_ok.all()), 'failing_omega_rad_s': _flagged(omega, ~psd_ok),
        'max_hermitian_deviation_rel': (float(np.nanmax(herm)) if np.isfinite(herm).any()
                                        else None),
        'min_eigenvalue_rel': float(np.nanmin(min_eig)) if np.isfinite(min_eig).any() else None,
        'tolerance_rel': spectra.CSD_RTOL,
        'rule': ('spectra.check_csd at every frequency: allclose(S_y, S_y^H, rtol=1e-12, '
                 'atol=1e-12 max|S_y(f)|) and min eig(S_y(f)) >= -1e-12 max|S_y(f)| '
                 '(the propagate_csd rule)')}
    vals = coh[defined & np.isfinite(coh)]
    cmax = float(vals.max()) if vals.size else None
    row_max = np.array([np.max(c[d & np.isfinite(c)], initial=-np.inf)
                        for c, d in zip(coh, defined)])
    gates['coherence'] = {
        'pass': bool(coh_defined_finite and (cmax is None or cmax <= 1.0+COHERENCE_ATOL)),
        'max': cmax, 'threshold': 1.0+COHERENCE_ATOL, 'n_defined': int(defined.sum()),
        'failing_omega_rad_s': _flagged(omega, row_max > 1.0+COHERENCE_ATOL),
        'rule': 'every defined gamma^2 = |S_ij|^2/(S_ii S_jj) <= 1 + 1e-12'}

    def judged(a):
        return np.all(np.isfinite(a), axis=1) & np.all(
            np.where(np.isfinite(a), a, np.inf) <= max_backward_error, axis=1)

    be = np.asarray(arrays['backward_error'])
    be_ok = judged(be)
    gates['backward_error'] = {
        'pass': bool(be_ok.all()),
        'max': float(np.max(be)) if np.all(np.isfinite(be)) else None,
        'threshold': float(max_backward_error),
        'failing_omega_rad_s': _flagged(omega, ~be_ok),
        'rule': ('every per-omega, per-mode componentwise (Oettli-Prager) backward error '
                 'max_i |A x - b|_i/(|A| |x| + |b|)_i finite and <= max_backward_error')}
    if with_feedback:
        tbe = np.asarray(arrays['thermal_backward_error'])
        ok = be_ok & judged(tbe)
        estimate = {}
        if 'answer_error' in arrays:
            estimate, ok = _answer_gate(omega, np.asarray(arrays['answer_error']), (be, tbe),
                                        max_backward_error)
        gates['backward_error'].update(
            {'pass': bool(ok.all()), 'failing_omega_rad_s': _flagged(omega, ~ok),
             'thermal_max': float(np.max(tbe)) if np.all(np.isfinite(tbe)) else None,
             'rule': ('every per-omega, per-mode componentwise (Oettli-Prager) backward error '
                      'max_i |A x - b|_i/(|A| |x| + |b|)_i finite and <= max_backward_error, '
                      'for backward_error (feedback.kernel: the closed-loop augmented block, all '
                      'rows; in the zero short-circuit noise_sim.kernel\'s open-loop block) and '
                      'for thermal_backward_error (the thermal rows of that solve; in the zero '
                      'short-circuit the thermal solve that gives the temperatures)'
                      + (ANSWER_GATE_RULE if estimate else ''))})
        gates['backward_error'].update(estimate)
    return gates


ANSWER_GATE_RULE = (
    '; or, where one of the two is larger, the estimated relative error of the answers '
    '(answer_error: power, every K, dT_outlet, the deposited power, and the largest error of '
    f'dT_salt and dT_graphite) <= min(max_backward_error, {fb.ANSWER_RTOL:g}). An estimate '
    f'above {fb.ANSWER_WARN_RTOL:g} beside backward errors within the threshold is a warning '
    'and refuses nothing')


def _answer_gate(omega, error: np.ndarray, backward, threshold: float) -> tuple[dict, np.ndarray]:
    """(the answer_error entry of the check, the frequencies accepted (F,)): the rule is
    feedback.answers_accepted, mode by mode."""
    limit = min(threshold, fb.ANSWER_RTOL)
    ok, warned = fb.answers_accepted(error, backward, threshold)
    by_estimate = ok & np.any([~(b <= threshold) for b in backward], axis=0)

    def summary(mask):
        at = np.where(mask, error, -np.inf)
        out = dict(count=int(mask.sum()), omega_rad_s=_flagged(omega, mask.any(axis=1)))
        if mask.any():
            k, m = np.unravel_index(int(np.argmax(at)), at.shape)
            out['largest'] = dict(omega_rad_s=float(omega[k]), mode_index=int(m),
                                  answer_error=float(at[k, m]))
        return out
    seen = np.isfinite(error)
    return dict(answer_error=dict(
        max=float(error[seen].max()) if seen.any() else None,
        n_without_estimate=int((~seen).sum()), limit=float(limit),
        warning_limit=fb.ANSWER_WARN_RTOL,
        accepted_by_estimate=summary(by_estimate), warnings=summary(warned))), ok.all(axis=1)


def gate_passed(result: dict) -> bool:
    return bool(all(g['pass'] for g in result['gates'].values()))


# -------------------------------------------------------------------- run

def _band_variances(case, out, verified_band_hz) -> tuple:
    """(band_variance (B, D), records) on the APSD of every detector.

    The grid-based fields of every band are recorded whether or not its
    variance is computed: the edges and the point count
    are spectra.band_variance's own, from a call on a zero density of the
    grid (they depend on the grid alone); below_verified_band is True when
    spectra's rule (its lower edge in Hz below the verified band's, the rule
    that also refuses under below_band refuse) or the per-frequency flag
    (omega < lo, rad/s) of any of the band's grid points says so, so the
    band and its points agree within an ulp of the edge;
    above_verified_band and advected_above_omega_res are the per-frequency
    flags of the band's grid points. The variance comes from a second call
    on the APSD, only when the APSD is finite (computed True); after a
    failed solve it stays NaN (computed False) and the finiteness check
    fails."""
    f_hz, apsd = out['f_hz'], out['apsd']
    D = apsd.shape[1]
    finite = bool(np.all(np.isfinite(apsd)))
    values, records = np.full((len(case['band_variances']), D), np.nan), []
    for i, b in enumerate(case['band_variances']):
        args = dict(band_hz=b['band_hz'], verified_min_hz=verified_band_hz[0],
                    below_band=b['below_band'], rule=b['rule'])
        g = spectra.band_variance(f_hz, np.zeros(f_hz.size), **args)     # grid fields only
        sel = (f_hz >= g['f_lo_hz']) & (f_hz <= g['f_hi_hz'])
        rec = dict(b, computed=finite, variance=None,
                   f_lo_hz=g['f_lo_hz'], f_hi_hz=g['f_hi_hz'], n_points=g['n_points'],
                   below_verified_band=(g['below_verified_band']
                                        or bool(out['below_verified_band'][sel].any())),
                   verified_band_checked=g['verified_band_checked'],
                   verified_min_hz=g['verified_min_hz'],
                   above_verified_band=bool(out['above_verified_band'][sel].any()),
                   advected_above_omega_res=bool(out['advected_above_omega_res'][sel].any()),
                   convention=g['convention'], semantics=BAND_VARIANCE_SEMANTICS)
        if 'thermal_above_omega_res' in out:          # a feedback block
            rec['thermal_above_omega_res'] = bool(out['thermal_above_omega_res'][sel].any())
        if finite:
            r = spectra.band_variance(f_hz, apsd, **args)
            values[i] = r['variance']
            rec['variance'] = [float(v) for v in r['variance']]
        else:
            rec['note'] = ('variance not computed: the APSD is not finite (a failed solve; '
                           'the finiteness check fails); the grid-based fields and flags are '
                           'recorded')
        records.append(rec)
    return values, records


def feedback_arrays(kr: dict) -> dict:
    """The per-frequency feedback outputs of a feedback.kernel result, as
    stored: K_open, dT_salt, dT_graphite, dT_outlet, power,
    thermal_backward_error, answer_error, and thermal_above_omega_res as a boolean (F,)
    array (all False when the limit omega_T does not apply: a lumped node or a
    stagnant system)."""
    F = kr['K'].shape[0]
    t_above = kr['thermal_above_omega_res']
    return dict(K_open=kr['K_open'], dT_salt=kr['dT_salt'], dT_graphite=kr['dT_graphite'],
                dT_outlet=kr['dT_outlet'], power=kr['power'],
                thermal_backward_error=kr['thermal_backward_error'],
                answer_error=kr['answer_error'],
                thermal_above_omega_res=(np.zeros(F, dtype=bool) if t_above is None
                                         else np.asarray(t_above, dtype=bool)))


def run(case_path) -> dict:
    """Load, validate and run a noise-sim case; returns the result for
    :func:`write_outputs`. A mode whose assembled forcing is exactly zero at
    any omega raises ValueError before the solve (:func:`mode_forcing_record`;
    exit 2 through :func:`main`, no output directory). With ``critical_state:
    own`` the system is critical_state.own_critical_system's, whose ValueError
    is not caught here (exit 2 likewise)."""
    t0 = time.time()
    case = config.load_noise_sim(case_path)
    system = ns.system_from_case(case['base_case'])
    if tuple(system.verified_band_rad_s) != tuple(case['verified_band_rad_s']):
        raise RuntimeError('verified band of the system differs from the loader\'s')
    critical = None
    if case['critical_state'] == 'own':
        from .. import critical_state         # only this option needs the module
        system = critical_state.own_critical_system(system)
        critical = critical_state.critical_record(system)
    modes, detectors = build_modes(case), build_detectors(case)
    feedback = build_feedback(case, system)
    route = None if case.get('feedback') is None else case['feedback'].get('route')
    f_grid, omega = config.noise_frequency_axes(case['frequency'])
    forcing = mode_forcing_record(system, modes, omega, feedback=feedback)
    kr = compute_kernel(system, modes, detectors, omega, feedback=feedback, route=route,
                        backward_limit=case['verification']['max_backward_error'])
    f_hz = kr['f_hz']
    s_q = source_csd(case, f_hz)
    s_e_in = detector_noise(case, f_hz)
    s_y = propagate(kr['K'], s_q, s_e_in)
    s_e = np.zeros(s_y.shape, dtype=complex) if s_e_in is None else np.asarray(s_e_in,
                                                                               dtype=complex)
    lo, hi = system.verified_band_rad_s
    verified_band_hz = (lo/spectra.TWO_PI, hi/spectra.TWO_PI)
    out = dict(f_hz=f_hz, omega_rad_s=kr['omega_rad_s'], K=kr['K'], S_q=s_q, S_e=s_e, S_y=s_y,
               apsd=spectra.apsd(s_y), coherence=spectra.coherence(s_y),
               phase=spectra.phase(s_y), y0=kr['y0'], backward_error=kr['backward_error'],
               below_verified_band=kr['below_verified_band'],
               above_verified_band=kr['above_verified_band'],
               advected_above_omega_res=kr['advected_above_omega_res'],
               solve_failed=kr['solve_failed'])
    if feedback is not None:
        out.update(feedback_arrays(kr))
        out.update(temperature_spectra(system, feedback, modes, kr, s_q))
    out['band_variance'], bands = _band_variances(case, out, verified_band_hz)
    gates = evaluate_gates(out, case['verification']['max_backward_error'])
    return dict(case=case, system=system, kernel=kr, arrays=out, bands=bands, gates=gates,
                feedback=feedback, forcing_max_abs=forcing, critical_record=critical,
                verified_band_rad_s=(lo, hi), verified_band_hz=verified_band_hz,
                detector_noise=s_e_in is not None, threads=thread_record(),
                wall_time_s=time.time()-t0)


def thread_record() -> dict:
    return {'environment': {k: os.environ.get(k) for k in THREAD_VARS},
            'cpu_count': os.cpu_count()}


# ---------------------------------------------------------------- outputs

def _json(x):
    """JSON-ready copy: numpy to Python, non-finite floats to None."""
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, Path):
        return str(x)
    return x


def _units(result) -> dict:
    """Unit strings of every stored array (per element where they differ)."""
    kr, case = result['kernel'], result['case']
    det_units = [d['unit'] for d in kr['detectors']]
    inlet = [m.get('kind') == config.NOISE_INLET_KIND for m in kr['modes']]
    mode_units = [INLET_UNIT_TEXT if i else
                  dv.PRESSURE_UNIT_TEXT if m.get('kind') == config.NOISE_PRESSURE_KIND else
                  ns.UNIT_TEXT[m['amplitude_unit']] for i, m in zip(inlet, kr['modes'])]
    # an inlet mode's K and K_open entries carry INLET_UNIT_TEXT, the text of its S_q,
    # temperature and power entries and mode record (feedback.kernel words it otherwise);
    # the other entries are the kernel's own, as noise_sim words them
    k_units = [[f'({a}) per unit mode amplitude ({INLET_UNIT_TEXT})' if inlet[jm] else u
                for jm, u in enumerate(row)] for a, row in zip(det_units, kr['units'])]
    per_hz = ' per Hz (one-sided)'
    sq = [[f'({a}) x ({b}){per_hz}' for b in mode_units] for a in mode_units]
    sy = [[f'({a}) x ({b}){per_hz}' for b in det_units] for a in det_units]
    out = dict(f_hz='Hz', omega_rad_s='rad/s', K=k_units, S_q=sq, S_e=sy, S_y=sy,
               apsd=[f'({a}) squared{per_hz}' for a in det_units],
               coherence='dimensionless (NaN where S_ii <= 0 or S_jj <= 0)',
               phase='rad, [-pi, pi]',
               y0=[('flux functional of phi0 per unit production normalization (before the '
                    "'own' normalization and electronics)") for _ in det_units],
               backward_error='dimensionless',
               band_variance=[f'({a}) squared' for a in det_units],
               phi0='flux per unit production normalization (' + ns.PHI0_NORMALIZATION + ')',
               cell_centers_cm='cm', cell_widths_cm='cm',
               verified_band_rad_s='rad/s', verified_band_hz='Hz',
               advected_omega_res_rad_s='rad/s (NaN: no bound; see advected_omega_res_json)')
    for k in ('below_verified_band', 'above_verified_band', 'advected_above_omega_res',
              'solve_failed', 'band_variance_below_verified_band',
              'band_variance_verified_band_checked', 'band_variance_above_verified_band',
              'band_variance_advected_above_omega_res', 'band_variance_computed'):
        out[k] = 'boolean flag'
    out.update(band_variance_f_lo_hz='Hz', band_variance_f_hi_hz='Hz')
    for k in ('case_sha256', 'physics_sha256', 'base_case_sha256', 'base_case_physics_sha256',
              'source_sha256'):
        out[k] = 'sha256 (hex)'
    per_mode = [f'per unit mode amplitude ({u})' for u in mode_units]
    out.update(          # feedback outputs (only stored with a feedback block)
        K_open=k_units,
        dT_salt=[f'K (salt temperature deviation of each node) {p}' for p in per_mode],
        dT_graphite=[f'K (graphite temperature deviation of each node) {p}' for p in per_mode],
        dT_outlet=[f'K (salt temperature deviation of the last node, the outlet) {p}'
                   for p in per_mode],
        power=[f'dP/P0 (dimensionless, whole core) {p}' for p in per_mode],
        thermal_backward_error='dimensionless', thermal_above_omega_res='boolean flag',
        thermal_omega_res_rad_s=('rad/s (NaN: the limit omega_T does not apply, a lumped node or a '
                                 'stagnant system; see thermal_omega_res_json)'),
        node_edges_cm='cm', answer_error='dimensionless (inf: no estimate)')
    out.update({k: TEMPERATURE_SPECTRA_UNIT for k in TEMPERATURE_SPECTRA})   # flowing feedback
    return out


def _mode_records(kr, case=None) -> list:
    """The kernel's mode records for the manifest; an inlet mode's
    amplitude_unit_text is INLET_UNIT_TEXT, the text of its array units; a
    mode with an effect adds effect and role
    'prescribed' (no key otherwise)."""
    effects = ({} if case is None else
               {m['name']: m['effect'] for m in case['modes'] if 'effect' in m})
    out = []
    for m in kr['modes']:
        if m.get('kind') == config.NOISE_INLET_KIND:
            m = dict(m, amplitude_unit_text=INLET_UNIT_TEXT)
        elif m.get('name') in effects:
            m = dict(m, effect=effects[m['name']], role='prescribed')
        out.append(m)
    return out


AXES = dict(f_hz=['f'], omega_rad_s=['f'], K=list(K_AXES), S_q=['f', 'mode', 'mode'],
            S_e=['f', 'detector', 'detector'], S_y=['f', 'detector', 'detector'],
            apsd=['f', 'detector'], coherence=['f', 'detector', 'detector'],
            phase=['f', 'detector', 'detector'], y0=['detector'], backward_error=['f', 'mode'],
            below_verified_band=['f'], above_verified_band=['f'],
            advected_above_omega_res=['f', 'mode'], solve_failed=['f'],
            band_variance=['band', 'detector'], band_variance_names=['band'],
            band_variance_f_lo_hz=['band'], band_variance_f_hi_hz=['band'],
            band_variance_below_verified_band=['band'],
            band_variance_verified_band_checked=['band'],
            band_variance_above_verified_band=['band'],
            band_variance_advected_above_omega_res=['band'], band_variance_computed=['band'],
            phi0=['group', 'cell'],
            cell_centers_cm=['cell'], cell_widths_cm=['cell'], mode_names=['mode'],
            detector_names=['detector'], detector_display_names=['detector'],
            verified_band_rad_s=['lo, hi'], verified_band_hz=['lo, hi'], axes=['K axis'])
NPZ_CORE = ('f_hz', 'omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd', 'coherence', 'phase',
            'y0', 'backward_error', 'below_verified_band', 'above_verified_band',
            'advected_above_omega_res', 'solve_failed')


def _applicability(result) -> dict:
    """The manifest's applicability: APPLICABILITY without a feedback
    block, APPLICABILITY_FEEDBACK with one, and APPLICABILITY_DENSITY_VOID
    when the model or the modes carry density and void objects
    (the kernel record holds accounting exactly then,
    density_void.needs_record: a ChannelSet, SaltExpansion or VoidChannels,
    an attributed mode or a pressure mode). Its summary names only what the
    feedback channels hold: _density_void_summary."""
    if result.get('feedback') is None:
        return APPLICABILITY
    record = result['kernel']['record']
    if 'accounting' in record:
        return dict(APPLICABILITY_DENSITY_VOID,
                    summary=_density_void_summary(record['accounting']))
    return APPLICABILITY_FEEDBACK


def _density_void_summary(acc) -> str:
    """The applicability summary of a run with an accounting record: "salt
    expansion" when a role-'feedback' effect has form 'expansion', "void"
    when one has form 'void' (a part with every coefficient 0.0 carries no
    effect; prescribed and driver modes name nothing), else
    APPLICABILITY_FEEDBACK's summary."""
    forms = {e['form'] for e in acc['effects'].values() if e.get('role') == 'feedback'}
    held = [w for f, w in (('expansion', 'salt expansion'), ('void', 'void')) if f in forms]
    if not held:
        return APPLICABILITY_FEEDBACK['summary']
    return ('temperature reactivity feedback with ' + ' and '.join(held)
            + ' (closed loop); ideal in-core detectors; not watts')


def _flag_summary(result) -> dict:
    a, kr = result['arrays'], result['kernel']
    omega = a['omega_rad_s']
    names = [m['name'] for m in result['case']['modes']]
    adv = a['advected_above_omega_res']
    extra = {}
    if result.get('feedback') is not None:
        tres = kr['thermal_omega_res']
        extra['thermal_above_omega_res'] = dict(
            applicable=tres is not None,
            omega_T_rad_s=None if tres is None else tres['omega_T_rad_s'],
            count=int(a['thermal_above_omega_res'].sum()),
            omega_rad_s=_flagged(omega, a['thermal_above_omega_res']),
            definition=('omega > omega_T = sqrt(2 eps u^2/(dx_max L)), eps = '
                        '2e-2, dx_max the largest thermal node length, on a flowing base case '
                        'with two or more nodes (the single-pass upwind damping of the salt '
                        'temperature reaching eps); not applicable (all False) for one node '
                        'or a stagnant base case'),
            note=('a single-pass estimate: recirculation (loop_return_fraction_T > 0) can '
                  'exceed it near loop resonances; values above it are unverified, not '
                  'removed'))
    return dict(
        extra,
        below_verified_band=dict(count=int(a['below_verified_band'].sum()),
                                 omega_rad_s=_flagged(omega, a['below_verified_band']),
                                 definition='omega < verified band lower edge (rad/s)'),
        above_verified_band=dict(count=int(a['above_verified_band'].sum()),
                                 omega_rad_s=_flagged(omega, a['above_verified_band']),
                                 definition='omega > verified band upper edge (rad/s)'),
        advected_above_omega_res=dict(
            per_mode={nm: dict(advected=bool(m['advected']), count=int(adv[:, j].sum()),
                               omega_rad_s=_flagged(omega, adv[:, j]))
                      for j, (nm, m) in enumerate(zip(names, kr['modes']))},
            definition=('per (omega, mode): True for a mode with an advected term at '
                        'omega > omega_res = sqrt(2 lambda u eps/dx) (every omega '
                        'when the bound is undefined); always False for other modes'),
            note=('the verified-band flags do not cover the advected limit: inside the '
                  'verified band an advected mode is verified only up to omega_res; values '
                  'above it are unverified, not removed')),
        solve_failed=dict(count=int(a['solve_failed'].sum()),
                          omega_rad_s=_flagged(omega, a['solve_failed']),
                          errors=kr['solve_errors'],
                          definition='the noise solve failed at this omega: NaN row'))


FEEDBACK_OUTPUTS = dict(
    K=('the closed-loop kernel (feedback.kernel); with every reactivity coefficient exactly '
       '0.0, noise_sim.kernel\'s K bit for bit (zero short-circuit)'),
    K_open='the open-loop kernel (noise_sim.kernel), [f, detector, mode]',
    dT_salt='salt temperature deviation of each thermal node (K), [f, mode, node]',
    dT_graphite='graphite temperature deviation of each thermal node (K), [f, mode, node]',
    dT_outlet='salt temperature deviation of the last node, the outlet (K), [f, mode]',
    power='dP/P0 of the whole core, [f, mode]',
    thermal_backward_error=('componentwise backward error of the thermal rows (the closed-loop '
                            'solve; in the zero short-circuit the thermal solve), [f, mode]'),
    answer_error=('estimated relative error of the answers (the largest over power, every K, '
                  'dT_outlet, the deposited power, and the largest error of dT_salt and '
                  'dT_graphite), [f, mode]; not a correction, no output holds it'),
    thermal_above_omega_res='flag of omega > omega_T, [f] (all False where it does not apply)',
    thermal_omega_res_rad_s=('omega_T, the limit of the upwind salt rows (NaN where it does '
                             'not apply)'),
    thermal_omega_res_json='the record of omega_T (JSON; null where it does not apply)',
    node_edges_cm='thermal node edges (cm), n_T + 1 values',
    per_unit='every response per unit mode amplitude')


def _inlet_source_record(case: dict) -> dict:
    """The manifest's source_csd ``inlet_temperature`` entry, only when the case has an
    inlet-temperature mode: the mode names, the amplitude unit of their S_q
    entries and the definitions; empty otherwise (the manifest unchanged)."""
    names = [m['name'] for m in case['modes'] if m.get('kind') == config.NOISE_INLET_KIND]
    if not names:
        return {}
    return {'inlet_temperature': dict(INLET_SOURCE, modes=names, amplitude_unit=INLET_UNIT_TEXT,
                                      diagonal_unit='K^2 per Hz (one-sided), stored')}


def feedback_record(result: dict) -> dict:
    """The manifest's ``feedback`` entry (only with a feedback block): the
    resolved block, the model as built (feedback.FeedbackModel.describe),
    the route, the kernel record (inputs, scaling, derived rates, flags,
    environment) and the meaning of the added arrays."""
    kr = result['kernel']
    rec = kr['record']
    return dict(config=result['case']['feedback'], model=kr['feedback'], route=rec['route'],
                used=rec['used'], zero_short_circuit=rec['zero_short_circuit'],
                response=kr['response'], thermal_omega_res=kr['thermal_omega_res'],
                kernel_record=rec, outputs=FEEDBACK_OUTPUTS)


def write_outputs(result: dict, output_dir=None) -> Path:
    """Write resolved_config.json, spectra.npz and (last, atomically)
    manifest.json into a fresh directory (run_case behaviour)."""
    case, kr, a = result['case'], result['kernel'], result['arrays']
    system = result['system']
    out_dir = Path(output_dir or case['outputs']['dir']).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir/'manifest.json'
    lock_path = out_dir/'.writing'
    with lock_path.open('x'):
        pass
    try:
        if any((out_dir/name).exists() for name in OUTPUT_NAMES):
            raise FileExistsError(f'{out_dir}: output exists; choose a fresh --output-dir')
        source_sha = _source_hash()
        base = case['base_case']
        config_path = out_dir/'resolved_config.json'
        config_path.write_text(json.dumps(case['resolved_config'], indent=2, sort_keys=True,
                                          allow_nan=False)+'\n')
        res = kr['advected_omega_res']
        bound = None if res is None else res['omega_res_rad_s']
        bands = result['bands']
        band_arrays = dict(
            band_variance=a['band_variance'],
            band_variance_names=np.array([b['name'] for b in bands], dtype=str),
            band_variance_f_lo_hz=np.array([b['f_lo_hz'] for b in bands], dtype=float),
            band_variance_f_hi_hz=np.array([b['f_hi_hz'] for b in bands], dtype=float),
            band_variance_below_verified_band=np.array(
                [b['below_verified_band'] for b in bands], dtype=bool),
            band_variance_verified_band_checked=np.array(
                [b['verified_band_checked'] for b in bands], dtype=bool),
            band_variance_above_verified_band=np.array(
                [b['above_verified_band'] for b in bands], dtype=bool),
            band_variance_advected_above_omega_res=np.array(
                [b['advected_above_omega_res'] for b in bands], dtype=bool),
            band_variance_computed=np.array([b['computed'] for b in bands], dtype=bool))
        npz_path = out_dir/ARTIFACT
        npz = {k: a[k] for k in NPZ_CORE}
        npz.update(band_arrays,
                   advected_omega_res_rad_s=np.array(np.nan if bound is None else bound),
                   advected_omega_res_json=np.array(json.dumps(_json(res), sort_keys=True)),
                   verified_band_rad_s=np.array(result['verified_band_rad_s']),
                   verified_band_hz=np.array(result['verified_band_hz']),
                   phi0=system.phi0, cell_centers_cm=system.mesh.cell_centers,
                   cell_widths_cm=system.mesh.cell_widths,
                   mode_names=np.array([m['name'] for m in case['modes']], dtype=str),
                   detector_names=np.array([d['name'] for d in case['detectors']], dtype=str),
                   detector_display_names=np.array(
                       [d['display_name'] for d in kr['detectors']], dtype=str),
                   axes=np.array(K_AXES, dtype=str),
                   spectral_density_convention=np.array(SPECTRAL_DENSITY_CONVENTION),
                   cross_spectrum_convention=np.array(CROSS_SPECTRUM_CONVENTION),
                   harmonic_convention=np.array(HARMONIC_CONVENTION),
                   case_sha256=np.array(case['sha256']),
                   physics_sha256=np.array(case['physics_sha256']),
                   base_case_sha256=np.array(base['sha256']),
                   base_case_physics_sha256=np.array(base['physics_sha256']),
                   source_sha256=np.array(source_sha))
        with_feedback = result.get('feedback') is not None
        if with_feedback:
            tres = kr['thermal_omega_res']
            npz.update({k: a[k] for k in FEEDBACK_FINITE+('thermal_above_omega_res', 'answer_error')},
                       thermal_omega_res_rad_s=np.array(np.nan if tres is None
                                                        else tres['omega_T_rad_s']),
                       thermal_omega_res_json=np.array(json.dumps(_json(tres), sort_keys=True)),
                       node_edges_cm=np.array(kr['record']['derived']['node_edges_cm'],
                                              dtype=float))
        with_t = [k for k in TEMPERATURE_SPECTRA if k in a]       # flowing feedback runs
        npz.update({k: a[k] for k in with_t})
        axes_map = dict(AXES, **FEEDBACK_AXES) if with_feedback else AXES
        if with_t:
            axes_map = dict(axes_map, **{k: TEMPERATURE_SPECTRA_AXES[k] for k in with_t})
        np.savez(npz_path, **npz)
        versions = {name: importlib.metadata.version(name)
                    for name in ('numpy', 'scipy', 'PyYAML', 'jsonschema', 'referencing')}
        F, D, M = a['K'].shape
        units = _units(result)
        arrays = {k: dict(shape=list(np.shape(v)), dtype=str(np.asarray(v).dtype),
                          axes=axes_map.get(k), unit=units.get(k, 'text'))
                  for k, v in npz.items()}
        s = case['source_csd']
        dn = case['detector_noise']
        manifest = dict(
            artifact_schema_version=ARTIFACT_SCHEMA_VERSION,
            kind='noise-output simulation (run_noise)', case_name=case['name'],
            case_sha256=case['sha256'], physics_sha256=case['physics_sha256'],
            source_sha256=source_sha,
            base_case=dict(name=base['name'], path=case['base_case_path'],
                           path_as_given=case['resolved_config']['base_case']['path'],
                           sha256=base['sha256'], physics_sha256=base['physics_sha256'],
                           case_type=case['system_kind']),
            msrnoise_version=__version__, python_version=platform.python_version(),
            dependency_versions=versions, platform=platform.platform(),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            harmonic_convention=HARMONIC_CONVENTION,
            cross_spectrum_convention=CROSS_SPECTRUM_CONVENTION,
            spectral_density_convention=SPECTRAL_DENSITY_CONVENTION,
            spectral_density=dict(sides='one', per='Hz', one_sided=True,
                                  variance='variance = integral_0^inf S(f) df',
                                  applies_to=['S_q', 'S_e', 'S_y', 'apsd']),
            conventions=spectra.conventions(),
            frequency_axes=dict(
                f_hz=dict(unit='Hz', array='f_hz'),
                omega_rad_s=dict(unit='rad/s', array='omega_rad_s'),
                relation='omega_rad_s = 2 pi f_hz; f_hz = omega_rad_s/(2 pi)',
                kernel_evaluated_at='omega_rad_s (rad/s)'),
            orientation=dict(K=list(K_AXES), K_shape=[F, D, M], description=kr['orientation'],
                             evaluated_at='omega_rad_s = 2 pi f_hz (rad/s)',
                             axes={k: v for k, v in axes_map.items()},
                             mode_order=[m['name'] for m in case['modes']],
                             detector_order=[d['name'] for d in case['detectors']]),
            frequency=dict(case['frequency'], n_omega=F,
                           f_hz_range=[float(a['f_hz'][0]), float(a['f_hz'][-1])],
                           omega_rad_s_range=[float(a['omega_rad_s'][0]),
                                              float(a['omega_rad_s'][-1])]),
            arrays=arrays,
            amplitude_unit_convention=AMPLITUDE_UNIT_CONVENTION,
            modes=_mode_records(kr, case), detectors=kr['detectors'],
            source_csd=dict(s, stored='one-sided per Hz',
                            conversion_factor_to_stored=float(spectra.to_one_sided_per_hz(
                                1.0, s['unit']['per'], s['unit']['sides'])),
                            conversion=('S_stored = factor x S_given: 2 pi for per rad/s '
                                        '(S_f = 2 pi S_omega), 2 for two-sided; 4 pi for both'),
                            independence=('modes independent unless correlated explicitly '
                                          '(a level matrix or explicit matrices)'),
                            **_inlet_source_record(case)),
            detector_noise=(None if dn is None else dict(
                dn, stored='one-sided per Hz',
                conversion_factor_to_stored=float(spectra.to_one_sided_per_hz(
                    1.0, dn['unit']['per'], dn['unit']['sides'])),
                model=('independent white additive noise per detector, in the detector output '
                       'unit (after normalization and electronics) squared per frequency '
                       'unit'))),
            system=kr['system'],
            verified_band=dict(rad_s=list(result['verified_band_rad_s']),
                               hz=list(result['verified_band_hz']),
                               basis=('the base case verified frequency grid [min, max] (flowing '
                                      'cases: FV vs the expm reference; the stagnant seed: FV '
                                      'vs the uniform closed form); values outside are '
                                      'flagged, not removed')),
            flags=_flag_summary(result),
            forcing_max_abs=result['forcing_max_abs'],
            advected_omega_res=res,
            band_variances=bands, band_variance_semantics=BAND_VARIANCE_SEMANTICS,
            uncertainty=UNCERTAINTY,
            applicability=_applicability(result),
            verification=dict(case['verification'], gates=result['gates'],
                              coherence_atol=COHERENCE_ATOL, csd_rtol=spectra.CSD_RTOL),
            verification_passed=gate_passed(result),
            threads=result['threads'], wall_time_s=result['wall_time_s'],
            output_path_convention='relative to invocation CWD unless --output-dir supplied',
            artifact=npz_path.name,
            artifacts_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (npz_path, config_path)})
        if with_feedback:
            manifest['feedback'] = feedback_record(result)
            if with_t:
                manifest['feedback']['outputs'] = dict(
                    manifest['feedback']['outputs'],
                    **{k: TEMPERATURE_SPECTRA_OUTPUTS[k] for k in with_t})
        if result.get('critical_record') is not None:     # critical_state: own
            manifest['critical_record'] = result['critical_record']
            manifest['verified_band']['basis'] += OWN_STATE_BAND_NOTE
        temporary = out_dir/'manifest.json.tmp'
        temporary.write_text(json.dumps(_json(manifest), indent=1, sort_keys=True,
                                        allow_nan=False)+'\n')
        temporary.replace(manifest_path)          # the manifest is the completion marker
    finally:
        lock_path.unlink(missing_ok=True)
    return manifest_path


def _print_summary(result: dict, manifest: Path) -> None:
    """The stdout summary of a run whose outputs are written (case, checks,
    manifest path)."""
    print(f"noise case: {result['case']['name']} (base case "
          f"{result['case']['base_case']['name']}, {result['case']['system_kind']})")
    if result.get('feedback') is not None:
        print(f"  feedback: {result['kernel']['record']['used']}")
    for name, g in result['gates'].items():
        val = g.get('max')
        tmax = g.get('thermal_max')                   # a feedback block only
        print(f"  check {name}: {'pass' if g['pass'] else 'FAIL'}"
              + (f' (max {val:.3e}' + (f', thermal max {tmax:.3e}' if isinstance(tmax, float)
                                       else '') + ')' if isinstance(val, float) else ''))
        est = g.get('answer_error')
        if est and est['accepted_by_estimate']['count']:
            print(f"    {est['accepted_by_estimate']['count']} solves accepted by the estimated "
                  f"error of their answers (limit {est['limit']:g})")
    print(f'manifest: {manifest}')
    warned = result['gates'].get('backward_error', {}).get('answer_error', {}).get('warnings', {})
    if warned.get('count'):
        top = warned['largest']
        print(f"warning: the estimated relative error of the answers is above "
              f"{fb.ANSWER_WARN_RTOL:g} at "
              f"{len(warned['omega_rad_s'])} frequencies, although the backward error passes; "
              f"largest {top['answer_error']:.1e} at {top['omega_rad_s']:g} rad/s, mode "
              f"{result['case']['modes'][top['mode_index']]['name']} (verdict and values "
              'unchanged; see verification.gates.backward_error.answer_error in the manifest)',
              file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m msrnoise.workflows.run_noise',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=('Frequency-domain noise simulation: K[f, detector, mode],\n'
                     'S_y = K S_q K^H + S_e, APSD, coherence and phase, one-sided per Hz.\n'
                     'An optional feedback block closes the loop through temperature\n'
                     'reactivity feedback (msrnoise.feedback): K is then the closed-loop\n'
                     'kernel, and the outputs add K_open, dT_salt, dT_graphite, dT_outlet\n'
                     'and power; a mode of kind inlet_temperature gives the kernel column\n'
                     'of the inlet salt temperature, and its source_csd level (K^2 per\n'
                     'frequency unit) is the inlet-temperature noise source; on a flowing\n'
                     'base case the outputs add S_T_outlet and S_T_inlet (K^2/Hz).\n'
                     'Density and void feedback (opt-in): channel forms expansion, void\n'
                     '(with feedback.void_law) and set (one part per effect), a mode of\n'
                     'kind pressure (dP/P0 through the void law) and a mode key effect;\n'
                     'an effect counted twice is refused at load (exit 2).\n'
                     'critical_state: own (opt-in, flowing base cases) makes the discrete\n'
                     'system exactly critical, as a reactor at steady state is. It matters\n'
                     'at low frequency without feedback, or with feedback at low power.\n'
                     'Below about 0.2 rad/s own is the closer one without feedback; from\n'
                     '0.25 to 0.5 rad/s up (it depends on the loop) the default usually is,\n'
                     'but there the two differ by a few tenths of a percent at most on 512\n'
                     'cells; the difference grows with the cell width.\n'
                     '\n'
                     'exit codes:\n'
                     '  0 pass\n'
                     '  1 verification failure: a check failed; all outputs written\n'
                     '    (verification_passed: false)\n'
                     '  2 invalid input (ConfigError) or any other error; no manifest written\n'
                     '    (a zero-forcing mode, its forcing exactly zero at some omega, included)'))
    parser.add_argument('case_yaml', help='noise-sim case YAML (schemas/noise_sim.schema.json)')
    parser.add_argument('--output-dir', help='fresh output directory (existing artifacts are '
                                             'never overwritten)')
    args = parser.parse_args(argv)
    try:
        result = run(args.case_yaml)
        manifest = write_outputs(result, args.output_dir)
        code = 0 if gate_passed(result) else 1
    except (config.ConfigError, ValueError, ArithmeticError, OSError, RuntimeError,
            KeyError) as exc:
        print(f'noise case failed: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:              # noqa: BLE001 - exit 1 is reserved for gate failures
        print(f'noise case failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    try:                                  # the outputs are written: the code stays the gate's
        _print_summary(result, manifest)
    except Exception as exc:              # noqa: BLE001
        sys.stderr.write(f'noise case summary failed: {type(exc).__name__}: {exc}\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
