#!/usr/bin/env python3
"""The MSRE comparison with the circulating delayed fraction calibrated to
the measured loss: sensitivity S9 (card TASK-20261027-03, phase P7a2; the
owner's "S6" of 2026-11-30 is this S9, OQ-49). Reported, not judged against
the MSRE.

This script imports ``scripts/msre_feedback_compare.py`` (P5c) and
``scripts/msre_feedback_plant.py`` (P6c) unchanged and loads
``scripts/msre_void_replication.py`` (RC) and ``scripts/msre_void_pressure.py``
by path, unchanged; every one of them is pinned by sha256 in
``configs/feedback/msre_residence.yaml`` (format ``msrnoise-msre-residence/1``),
which fixes every value of the card (D14 to D19) and refuses any other.

The S9 model (D14) is P5c's with one change: the precursors of every family
ride an equivalent in-vessel residence, a core transit tau_p at the lattice
importance (u_p = L/tau_p) and a loop tau_Lp = tau_L - (tau_p - tau_c), so
tau_p + tau_Lp = tau_c + tau_L = 25.19 s (exact at tau_p = tau_c). The heat
side is P5c's unchanged: the thermal model of the unmodified derived model
(or P6c's plant) with ``ThermalModel(heat_speed_cm_s=L/tau_c,
heat_loop_time_s=tau_L)`` (card P7a1, D13), so u = L/8.46 s, the loop
16.73 s, M_f = Wc x 8.46 s and Wc as in P5c. The 233U model takes the 235U
tau_p (a transfer, OQ-52). RC's void continuum takes the salt speed L/tau_c.

Subcommands:

* ``calibrate --output-dir DIR --host-label TEXT [--config FILE] [--cells N]``
  (D15): tau_p* by brentq on [8.46, 20.0] s (xtol 1e-9 s, rtol 1e-12) of
  delta_rho_circ(tau_p) = 1/k_static - 1/k_flow (R0's quantity, both k_FV of
  the critical S9 system, k_static at u = 1e-9 cm/s with an open inlet)
  against -2.12e-3 dk/k at M = 4096, 235U; every trial recorded; CR-2a
  (|loss(tau_p*) + 2.12e-3| <= 1e-7) and CR-2b (at M/2 within 4e-5, and
  |loss(M) - loss(M/2)| <= 4e-6) and tau_p* in [10, 16] s are judged; a
  failed calibration writes no tau_p*. Writes ``calibration.json`` then
  ``manifest.json``.
* ``run --calibration DIR --output-dir DIR (--host-label TEXT | --chunk i/N)
  [--only GLOB] [--jobs N] [--cells N] [--base]``: the 212 units of D17 at
  M = 4096 and M/2 = 2048: ``sys``, ``v6`` (both fuels), ``m1`` (both
  fuels), ``m2`` (235U), ``p1`` (both fuels, P6c's plant), ``p2`` (235U)
  and RC's ``ker`` units (235U, RC's grid, absorption input). Per unit
  ``result.npz`` and an identity-only ``manifest.json``; record bodies, the
  host and the environment in the driver record (``driver-<UTC>-<pid>.json``
  or, with ``--chunk``, ``chunk-driver.json``; gateway convention P2b.1).
  ``--base`` runs the same plan at tau_p = tau_c (no calibration; never of
  record): its arrays equal those of the compare, plant and replication
  scripts bit for bit (CR-0c). ``v6__235U__N<M>`` also holds V-C6 on RC's
  grid (``rc_*`` arrays), the S9 system's own unavailable mask for the void
  readings.
* ``summary --runs DIR... --calibration DIR --p5c-run DIR --rc-run DIR
  [--p5c-summary FILE] [--p6c-summary FILE] [--rc-readings FILE]
  [--pressure-readings FILE] [--chunk-records FILE... --overlap-gather FILE]
  --output-dir DIR``: judges CR-1 to CR-6 (CR-4: V5 and V-C5; CR-5: V1-V4,
  V6-V8, V-C3, V-C4, V-C6, V-C8, V9) and reports the readings of D18; the
  record defaults are the F7-1 paths under the tree, each pinned (a pin
  mismatch exits 2). ``of_record`` as P5's: an owl run that is not a smoke
  or a base run, or a farmed run with its passing overlap gather (CR-7).
* ``tolerance-spec --out FILE``: CR-7's rule set (omega rel 1e-15, every
  continuous value rel 1e-7, flags and booleans equal, manifests bitwise).

Exit codes: 0 every judged item of the command passes; 1 one fails, with the
record written; 2 invalid input, a pin mismatch, a refusal, an existing
output directory, or any other error.

Nothing in this file is a host name, an account, a home path or a
repository URL.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'BLIS_NUM_THREADS')
if __name__ == '__main__':
    # every process with the six thread variables at 1 (before numpy)
    for _name in _THREAD_VARS:
        os.environ[_name] = '1'

import argparse
import dataclasses
import fnmatch
import json
import math
import re
import shutil
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction


def _tree_root() -> Path:
    env = os.environ.get('NOISEDT_GW_TREE')      # chunk mode: the bundled tree
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[1]


_ROOT = _tree_root()
for _p in (_ROOT / 'src', _ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import msre_feedback_compare as mfc  # noqa: E402  (P5c, unchanged)
import msre_feedback_plant as mfp  # noqa: E402  (P6c, unchanged)
from msre_feedback_compare import (  # noqa: E402
    DELTA_REL, H5_ACCEPTED_STATUSES, SHIPPED_CONFIGS, STATIC_U, UsageError, Unit, _jsonify,
    _num_text, _scrub, _sha256_bytes, _sha256_file, _slim, _system_key, _now,
    check_host_label, load_config, load_digitized, source_curves, e3_source, run_readings,
    r4_readings, wrap_deg)
from msrnoise import feedback, flowing, noise_sim, surrogate, time_domain  # noqa: E402
from msrnoise.mesh import slab_1d  # noqa: E402

_REPO = _ROOT

# ===========================================================================
# card P7 (D13-D19), fixed before any S9 result
# ===========================================================================
SCHEMA = 'msrnoise.feedback.msre_residence.p7'
CONFIG_FORMAT = 'msrnoise-msre-residence/1'
SHIPPED_CONFIG = 'configs/feedback/msre_residence.yaml'
SENSITIVITY = 'S9'
CALIBRATION_FILE = 'calibration.json'
CHUNK_DRIVER = 'chunk-driver.json'
DRIVER_NAME = 'scripts/msre_feedback_residence.py'
REPLICATION_MODULE = 'msre_void_replication_p7'
PRESSURE_MODULE = 'msre_void_pressure_p7'
RC_FUEL = '235U'
PHRASE_BELOW = 'below the reading floor'
PHRASE_ABOVE = 'above the reading floor'
WORD_CALIBRATED = 'equal by calibration'
NOT_FORMED = 'not formed'
LOOP_WINDOW_RAD_S = (0.20, 0.30)          # D18.8: the per-point g in the loop window
HEADLINE_POWERS_MW = (3.0, 7.0)           # D18.4, D18.8: T_pk at 3 to 7 MW
EXPECTATIONS = dict(                      # D18.9 (scratch; reported against, never judged)
    tau_p_s=13.1453, fig13_B4_rT=(1.13, 1.20), fig13_B4_plant=1.14, fig3a_B4=1.26,
    m=(1.40, 1.53, 1.66), T_pk_ratio=(0.75, 0.98),
    note=('card D18.9: expectations recorded before any run (finding of 2026-11-30, PK '
          'recombination at 1024 cells); reported against, never a criterion'))

TEXT = object()           # spec leaf: any non-empty string
SHA = object()            # spec leaf: 64 lowercase hex digits

# the card's values; the loader refuses any other (D19)
CARD = {
    'format': CONFIG_FORMAT,
    'name': TEXT,
    'description': TEXT,
    'sensitivity': SENSITIVITY,
    'owner_label': 'S6',
    'target': {'delta_rho_circ': -2.12e-3, 'uncertainty': 4.0e-5, 'locator': TEXT},
    'calibration': {'fuel': '235U', 'bracket_s': [8.46, 20.0], 'xtol_s': 1.0e-9,
                    'rtol': 1.0e-12, 'mesh_M': 4096, 'range_s': [10.0, 16.0]},
    'mesh_M': 4096,
    'sets': {
        'sys': {'fuels': ['235U', '233U']},
        'v6': {'fuels': ['235U', '233U']},
        'm1': {'fuels': ['235U', '233U'], 'powers_MW': [0.0, 1.0, 5.0, 8.0],
               'r_T': [0.0, 0.5, 1.0], 'grid': 'G1'},
        'm2': {'fuels': ['235U'], 'powers': 'P5c period set', 'r_T': [0.0, 0.5, 1.0],
               'grid': 'G2'},
        'p1': {'fuels': ['235U', '233U'], 'powers_MW': [1.0, 5.0, 8.0], 'plant': 'primary',
               'grid': 'G1'},
        'p2': {'fuels': ['235U'], 'powers': 'P5c period set', 'plant': 'primary',
               'grid': 'G2'},
        'ker': {'fuels': ['235U'], 'powers_MW': [0.0, 5.0], 'r_T': [0.0, 0.5, 1.0],
                'grid': 'RC'},
        'n_units': 212,
    },
    'criteria': {
        'CR1_total_rtol': 1.0e-12, 'CR2a_abs': 1.0e-7, 'CR2b_abs': 4.0e-5,
        'CR2b_mesh_abs': 4.0e-6, 'CR3_rel': 2.0e-2, 'CR3_range_rad_s': [1.0e-3, 10.0],
        'CR3_points': 401, 'VC5_rel': 2.0e-2, 'V3': 1.0e-6, 'V4': 1.0e-10, 'V6': 2.0e-2,
        'V6_from_rad_s': 1.0e-2, 'VC3': 1.0e-6, 'VC4': 1.0e-10, 'VC6': 2.0e-2,
        'VC6_from_rad_s': 1.0e-2, 'VC8': 1.0e-14, 'CR7_omega_rel': 1.0e-15,
        'CR7_value_rel': 1.0e-7},
    'pk': {'generation_time_s': 2.4e-4},
    'floors': {'gain_decade': 0.015, 'phase_deg': 2.0, 'omega_decade': 0.01,
               'period_decade': 0.015},
    'r0_sources': {
        '235U': {
            'unweighted': [{'id': 'e1_table1', 'value': 3.62e-3, 'locator': TEXT}],
            'weighted': [{'id': 'robinson_fry_1969_measured', 'value': 4.54e-3,
                          'locator': TEXT},
                         {'id': 'tm2318_model', 'value': 4.43e-3, 'locator': TEXT},
                         {'id': 'prince_e3_table2', 'value': 4.44e-3, 'locator': TEXT}],
            'loss': [{'id': 'robinson_fry_1969_measured', 'value': -2.12e-3, 'locator': TEXT},
                     {'id': 'e3_table2', 'value': -2.22e-3, 'locator': TEXT}]},
        '233U': {
            'unweighted': [{'id': 'e1_table1', 'value': 1.9e-3, 'locator': TEXT}],
            'weighted': [{'id': 'e3_table2', 'value': 1.71e-3, 'locator': TEXT}],
            'loss': [{'id': 'e3_table2', 'value': -9.3e-4, 'locator': TEXT}]}},
    'plant': {'path': 'configs/feedback/msre_plant.yaml', 'sha256': SHA, 'variant': 'primary'},
    'pins': {
        'files': {
            'compare_script': {'path': 'scripts/msre_feedback_compare.py', 'sha256': SHA},
            'plant_script': {'path': 'scripts/msre_feedback_plant.py', 'sha256': SHA},
            'replication_script': {'path': 'scripts/msre_void_replication.py', 'sha256': SHA},
            'pressure_script': {'path': 'scripts/msre_void_pressure.py', 'sha256': SHA},
            'config_235U': {'path': 'configs/feedback/msre_235u.yaml', 'sha256': SHA},
            'config_233U': {'path': 'configs/feedback/msre_233u.yaml', 'sha256': SHA},
            'plant_config': {'path': 'configs/feedback/msre_plant.yaml', 'sha256': SHA},
            'void_model_config': {'path': 'configs/void/msre_void_model.yaml', 'sha256': SHA},
        },
        'records': {
            'p5c_summary': {'path': TEXT, 'sha256': SHA},
            'p5c_m1_235U_P0': {'path': TEXT, 'sha256': SHA},
            'p5c_m1_233U_P0': {'path': TEXT, 'sha256': SHA},
            'p5c_sys_235U': {'path': TEXT, 'sha256': SHA},
            'p6c_summary': {'path': TEXT, 'sha256': SHA},
            'rc_readings': {'path': TEXT, 'sha256': SHA},
            'rc_summary': {'path': TEXT, 'sha256': SHA},
            'rc_ker_P5_rT0p5': {'path': TEXT, 'sha256': SHA},
            'pressure_readings': {'path': TEXT, 'sha256': SHA},
        },
    },
}
# the F7-1 file pins (full sha256 of the card's prefixes; checked against the config)
PIN_PREFIXES = {
    'compare_script': 'd128636a', 'config_235U': '5e96f3b3', 'replication_script': '6e36afc9',
    'void_model_config': 'e05d2a3b', 'plant_script': '07af8b54', 'plant_config': '38a61965',
    'p5c_summary': '0b418d85', 'p5c_m1_235U_P0': '9a32a728', 'p5c_sys_235U': '4d511ada',
    'p6c_summary': '3e1093b4', 'rc_readings': 'd9681456', 'rc_summary': '1c431ae2',
    'rc_ker_P5_rT0p5': 'a798466d', 'pressure_readings': 'e5cf3938'}


# ===========================================================================
# the residence config
# ===========================================================================
def _check_spec(value, spec, where: str) -> None:
    if spec is TEXT:
        if not isinstance(value, str) or not value.strip():
            raise UsageError(f'residence config {where}: a non-empty text')
        return
    if spec is SHA:
        if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
            raise UsageError(f'residence config {where}: 64 lowercase hex digits')
        return
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            raise UsageError(f'residence config {where or "top"}: a mapping')
        unknown, missing = set(value) - set(spec), set(spec) - set(value)
        if unknown or missing:
            raise UsageError(f'residence config {where or "top"}: unknown keys '
                             f'{sorted(unknown)}, missing keys {sorted(missing)}')
        for k, s in spec.items():
            _check_spec(value[k], s, f'{where}.{k}' if where else k)
        return
    if isinstance(spec, list):
        if not isinstance(value, list) or len(value) != len(spec):
            raise UsageError(f'residence config {where}: must be {_spec_text(spec)} (card P7)')
        for i, (v, s) in enumerate(zip(value, spec)):
            _check_spec(v, s, f'{where}[{i}]')
        return
    if isinstance(spec, bool) or isinstance(spec, str):
        if type(value) is not type(spec) or value != spec:
            raise UsageError(f'residence config {where}: must be {spec!r} (card P7)')
        return
    if isinstance(spec, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or \
                isinstance(spec, int) and not isinstance(value, int) or float(value) != float(spec):
            raise UsageError(f'residence config {where}: must be {spec!r} (card P7)')
        return
    raise RuntimeError(f'internal: spec leaf {spec!r}')


def _spec_text(spec) -> str:
    if spec is TEXT:
        return 'text'
    if spec is SHA:
        return 'sha256'
    if isinstance(spec, list):
        return '[' + ', '.join(_spec_text(s) for s in spec) + ']'
    if isinstance(spec, dict):
        return '{' + ', '.join(f'{k}: {_spec_text(v)}' for k, v in spec.items()) + '}'
    return repr(spec)


def _resolve(path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = (_REPO / p) if not p.exists() else p.resolve()
    return p


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        return _scrub(str(p))


def load_residence(path=None) -> dict:
    """The checked residence config (format msrnoise-msre-residence/1): every
    key and value the card's (D19), the full sha256 pins of F7-1 with the
    card's prefixes, and every pinned FILE read and compared (a mismatch
    refuses, exit 2). The record pins are checked where a record is read."""
    p = _resolve(path or SHIPPED_CONFIG)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'residence config {path}: unreadable: {exc}') from exc
    try:
        d = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise UsageError(f'residence config {path}: not YAML: {exc}') from exc
    _check_spec(d, CARD, '')
    pins = dict(d['pins']['files'], **d['pins']['records'])
    for name, prefix in PIN_PREFIXES.items():
        if not pins[name]['sha256'].startswith(prefix):
            raise UsageError(f'residence config pins.{name}.sha256 must start with {prefix} '
                             '(card F7-1)')
    if d['plant']['sha256'] != d['pins']['files']['plant_config']['sha256']:
        raise UsageError('residence config plant.sha256 differs from pins.files.plant_config')
    files = {}
    for name, e in d['pins']['files'].items():
        fp = _ROOT / e['path']
        try:
            sha = _sha256_file(fp)
        except OSError as exc:
            raise UsageError(f'pinned file {e["path"]}: unreadable: {exc}') from exc
        if sha != e['sha256']:
            raise UsageError(f'pinned file {e["path"]}: sha256 {sha} != pinned {e["sha256"]} '
                             '(card F7-1: the file must stay byte-identical)')
        files[name] = dict(path=e['path'], sha256=sha)
    if _sha256_file(Path(mfc.__file__).resolve()) != files['compare_script']['sha256']:
        raise UsageError('the imported msre_feedback_compare is not the pinned file')
    if _sha256_file(Path(mfp.__file__).resolve()) != files['plant_script']['sha256']:
        raise UsageError('the imported msre_feedback_plant is not the pinned file')
    return dict(cfg=d, sha256=_sha256_bytes(raw), path=_rel(p), abspath=str(p), files=files)


def record_path(res: dict, name: str, override=None) -> tuple[Path, str]:
    """A pinned record (F7-1): the path (override or the config's, relative
    to the tree) and its sha256, compared with the pin (exit 2 otherwise)."""
    e = res['cfg']['pins']['records'][name]
    p = Path(override) if override is not None else (_ROOT / e['path'])
    try:
        sha = _sha256_file(p)
    except OSError as exc:
        raise UsageError(f'pinned record {name} ({_scrub(str(p))}): unreadable: {exc} (pass '
                         'its path)') from exc
    if sha != e['sha256']:
        raise UsageError(f'pinned record {name} ({_scrub(str(p))}): sha256 {sha} != pinned '
                         f'{e["sha256"]}')
    return p, sha


def _criteria(res: dict) -> dict:
    return res['cfg']['criteria']


# ===========================================================================
# the unchanged RC and pressure scripts, loaded by path
# ===========================================================================
def _load_by_path(name: str, rel: str):
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def _replication():
    return _load_by_path(REPLICATION_MODULE, 'scripts/msre_void_replication.py')


def _pressure():
    return _load_by_path(PRESSURE_MODULE, 'scripts/msre_void_pressure.py')


def rc_inputs() -> dict:
    """RC's model config, printed transcription, digitized figures and grid
    (V-C1 pins of RC checked by RC's own rc_sources; a mismatch refuses)."""
    R = _replication()
    model = R.load_model(R.DEFAULT_MODEL)
    src = R.rc_sources(model)
    if src['mismatched']:
        raise UsageError(f'RC pinned inputs differ (V-C1): {src["mismatched"]}')
    loaded = R.load_printed(model['cfg']['printed']['path'])
    dig = R.load_digitized(model['cfg']['digitized']['directory'])
    R._pin_check(dig, loaded['cfg'])
    grid = R.rc_grid(dig)
    return dict(model=model, loaded=loaded, dig=dig, grid=grid,
                f_hz=[float(x) for x in grid['f_hz']])


# ===========================================================================
# the S9 model (D14)
# ===========================================================================
def derived_s9(cfg: dict, tau_p: float) -> tuple[dict, dict]:
    """(dm, dp): dm the UNMODIFIED derived model (the heat side, D14) with
    the residence recorded under 'residence'; dp the precursor model, u_p =
    L/tau_p and tau_Lp = tau_L - (tau_p - tau_c) (exact at tau_p = tau_c)."""
    base = mfc.derived_model(cfg)
    tau_p = float(tau_p)
    L, tau_c, tau_L = base['length_cm'], base['core_transit_s'], base['loop_time_s']
    tau_Lp = tau_L - (tau_p - tau_c)
    u_p = L/tau_p
    dp = dict(base, u_cm_s=u_p, loop_time_s=tau_Lp)
    dm = dict(base, residence=dict(
        sensitivity=SENSITIVITY, tau_p_s=tau_p, tau_p_repr=repr(tau_p), tau_Lp_s=tau_Lp,
        u_p_cm_s=u_p, tau_c_s=tau_c, tau_L_s=tau_L, total_s=tau_p + tau_Lp,
        heat_speed_cm_s=base['u_cm_s'], heat_loop_time_s=tau_L,
        definition=('precursors at u_p = L/tau_p with loop tau_Lp = tau_L - (tau_p - tau_c); '
                    'heat transport at L/tau_c and tau_L (ThermalModel heat_speed_cm_s, '
                    'heat_loop_time_s; M_f and Wc as P5c)')))
    return dm, dp


def s9_system(cfg: dict, n: int, tau_p: float):
    """The critical S9 system (noise_sim.flowing_system on the precursor
    medium; P5c's mesh, faces, band and name)."""
    dm, dp = derived_s9(cfg, tau_p)
    medium, prec = mfc.medium_and_precursors(dp)
    mesh = slab_1d(dm['length_cm'], int(n))
    g = cfg['geometry']
    system = noise_sim.flowing_system(mesh, medium, prec, dp['loop_time_s'],
                                      dp['return_fraction'], verified_band_rad_s=mfc.FLOWING_BAND,
                                      name=f'{cfg["name"]}_N{n}', left=g['left'], right=g['right'])
    return system, dm, dp, medium, prec, mesh


def build_s9(cfg: dict, n: int, tau_p: float) -> dict:
    """P5c's build_flowing on the S9 precursor medium: the system, its static
    reference (root_bracket, C0) and dm (the unmodified derived model with
    the residence)."""
    system, dm, dp, medium, prec, mesh = s9_system(cfg, n, tau_p)
    g = cfg['geometry']
    static = flowing.static_reference_cell_averages(
        medium, prec, dm['length_cm'], dp['loop_time_s'], dp['return_fraction'], mesh,
        left=g['left'], right=g['right'])
    phi0 = np.asarray(static['phi0'])
    C0 = np.asarray(static['C0'])
    imag = max(float(np.abs(np.imag(phi0)).max())/float(np.abs(phi0).max()),
               float(np.abs(np.imag(C0)).max())/float(np.abs(C0).max()))
    return dict(system=system, static=dict(sigma_a=float(static['sigma_a']),
                                           root_bracket=static['root_bracket'],
                                           phi0=np.real(phi0).astype(float),
                                           C0=np.real(C0).astype(float),
                                           imag_rel=imag),
                derived=dm)


def loss_of(system) -> dict:
    """R0's delta_rho_circ = 1/k_static - 1/k_flow of a critical system
    (P5c's r0_facts quantity, by P5c's k_fv)."""
    sa = float(system.group_values('sigma_a')[0])
    k_flow = mfc.k_fv(system, sa)
    k_static = mfc.k_fv(system, sa, u=STATIC_U, open_inlet=True)
    return dict(sigma_a=sa, k_flow=k_flow, k_static=k_static,
                loss=1.0/k_static - 1.0/k_flow)


def k_fv_with(system, sigma_a: float, precursors, *, u=None, open_inlet=False) -> float:
    """P5c's k_fv with the precursor families given (D18.2: one family
    alone)."""
    p = flowing._group_arrays(system.medium)
    cells = mfc._cells
    s = surrogate.lambda_mode(system.mesh, cells(system, p['D'][0]), cells(system, p['v'][0]),
                              cells(system, sigma_a), cells(system, p['nu_sigma_f'][0]),
                              list(precursors), u=(p['u'] if u is None else u), groups=1,
                              left=system.faces[0], right=system.faces[1],
                              loop_time_s=(None if open_inlet else system.loop_time_s),
                              return_fraction=system.return_fraction)
    return float(s.k)


def family_fractions(system) -> dict:
    """D18.2: per family i alone (the full system's critical sigma_a, both k
    by k_fv), loss_i = 1/k_static,i - 1/k_flow,i and the importance-weighted
    in-core fraction f_i = 1 + loss_i/beta_i."""
    sa = float(system.group_values('sigma_a')[0])
    rows = []
    for fam in system.precursors:
        one = [dict(fam)]
        kf = k_fv_with(system, sa, one)
        ks = k_fv_with(system, sa, one, u=STATIC_U, open_inlet=True)
        loss = 1.0/ks - 1.0/kf
        beta = float(np.asarray(fam['beta']).reshape(-1)[0])
        rows.append(dict(beta=beta, decay_per_s=float(fam['lambda']), k_flow=kf, k_static=ks,
                         loss=loss, f=1.0 + loss/beta))
    return dict(sigma_a=sa, families=rows)


# --- D16: the point-kinetics reduction (CR-3) ------------------------------
def pk_family(lam: float, omega, *, L: float, tau: float, tau_loop: float):
    """R(omega) of one family, plug flow on [0, L] at u = L/tau, loop
    tau_loop (return 1), fission shape and importance sin(pi x/L) (D16)."""
    w = np.asarray(omega, dtype=float)
    u = L/tau
    k = math.pi/L
    s = lam + 1j*w
    a = s/u
    E = np.exp(-s*tau)
    d = a*a + k*k
    I_L = (k/u)*(1.0 + E)/d
    C_in = I_L*np.exp(-s*tau_loop)/(1.0 - E*np.exp(-s*tau_loop))
    return (2.0*lam/L)*(C_in*k*(1.0 + E)/d + (a*L/2.0 + k*k*(1.0 + E)/d)/(u*d))


def pk_transfer(omega, *, beta, lam, Lambda: float, L: float, tau: float, tau_c: float,
                tau_L: float) -> dict:
    """G_PK(omega; tau) = 1/(i omega Lambda + sum beta_i f_i - sum beta_i
    R_i(omega)), f_i = Re R_i(0) by the same formula, the loop tau_L - (tau -
    tau_c) (D14's total held)."""
    w = np.asarray(omega, dtype=float)
    tau_loop = tau_L - (tau - tau_c)
    R = np.array([pk_family(float(lm), w, L=L, tau=tau, tau_loop=tau_loop) for lm in lam])
    f = np.array([float(np.real(pk_family(float(lm), 0.0, L=L, tau=tau, tau_loop=tau_loop)))
                  for lm in lam])
    b = np.asarray(beta, dtype=float)
    G = 1.0/(1j*w*Lambda + float(np.sum(b*f)) - np.sum(b[:, None]*R, axis=0))
    return dict(G=G, f=f, beta_circ_pk=float(np.sum(b*f)), tau_loop=tau_loop)


# ===========================================================================
# the plan (D17)
# ===========================================================================
@dataclass(frozen=True)
class ResidenceUnit(Unit):
    """An S9 unit: P5c's Unit fields (the m1, m2, sys, v6 units of P5c's
    plan, the p1, p2 units of P6c's, RC's ker units with grid 'RC') and
    ``plant`` (the P6c variant of a p1/p2 unit, None otherwise)."""
    plant: str | None = None


def _convert(u, plant=None) -> ResidenceUnit:
    return ResidenceUnit(**{f: getattr(u, f) for f in Unit.__dataclass_fields__}, plant=plant)


def _rt_id(r) -> str:
    return format(float(r), '.10g').replace('.', 'p')


def _cls(u) -> tuple:
    return (u.kind, u.grid, u.n)


def plan_s9(cfgs: dict, curves_by_fuel: dict, M: int) -> list:
    """D17: per fuel and mesh (M, M/2) P5c's sys, v6, m1 (and m2 for a
    config with a period set) and P6c's p1 (and p2), then RC's ker units
    (235U, RC's grid). Ordered so that contiguous blocks carry equal shares
    of every class (kind, grid, n); the order depends on the configs only."""
    units = []
    for u in mfc.plan(cfgs, curves_by_fuel, M):
        if u.series in ('sys', 'v6', 'm1', 'm2') and u.mesh_role in ('M', 'M/2') and \
                u.D_cm is None:
            units.append(_convert(u))
    for u in mfp.plan_plant(cfgs, curves_by_fuel, M):
        if u.series in ('p1', 'p2'):
            units.append(_convert(u, plant=u.plant))
    if RC_FUEL in cfgs:
        for n, role in ((M, 'M'), (M//2, 'M/2')):
            units.append(ResidenceUnit(f'ker__P0__N{n}', 'ker', 'ker', RC_FUEL, n, role,
                                       power_MW=0.0, r_T=None, grid='RC'))
            for r in (0.0, 0.5, 1.0):
                units.append(ResidenceUnit(f'ker__P5__rT{_rt_id(r)}__N{n}', 'ker', 'ker',
                                           RC_FUEL, n, role, power_MW=5.0, r_T=r, grid='RC'))
    ids = [u.run_id for u in units]
    if len(set(ids)) != len(ids):
        raise RuntimeError('duplicate run ids in the plan')
    classes = {}
    for u in units:
        classes.setdefault(_cls(u), []).append(u)
    order = {c: i for i, c in enumerate(classes)}
    keyed = [((k + 0.5)/len(us), order[c], k, u) for c, us in classes.items()
             for k, u in enumerate(us)]
    return [t[3] for t in sorted(keyed, key=lambda t: t[:3])]


# ===========================================================================
# execution of units
# ===========================================================================
_STATE: dict = {}


def _init_worker(state):
    for name in _THREAD_VARS:
        os.environ[name] = '1'
    _STATE.update(state)


def thermal_pair(u, dm: dict, st: dict) -> tuple:
    """(base, S9) thermal models: P5c's (or P6c's plant) of the unmodified
    derived model, and the same with the heat transport at L/tau_c and tau_L
    (D14; dm['u_cm_s'] and dm['loop_time_s'] are the unmodified values)."""
    if u.plant is not None:
        th = mfp.thermal_model_plant(dm, u.power_MW, st['plants'][u.plant], nodes=u.nodes)
    else:
        r_T = 0.0 if u.r_T is None else u.r_T
        th = mfc.thermal_model(dm, u.power_MW, r_T, nodes=u.nodes, literal_mf=u.literal_mf)
    return th, dataclasses.replace(th, heat_speed_cm_s=dm['u_cm_s'],
                                   heat_loop_time_s=dm['loop_time_s'])


def _heat_values(system, fb) -> dict:
    sf = feedback._setup(system, fb)
    tres = feedback.thermal_omega_res(system, fb)
    return dict(Wc=float(sf['Wc']), flow=np.asarray(sf['rates']['flow'], dtype=float),
                tau_L=(np.nan if sf['tau_L'] is None else float(sf['tau_L'])),
                r_T=(np.nan if sf['r_T'] is None else float(sf['r_T'])),
                omega_T=(np.nan if tres is None else float(tres['omega_T_rad_s'])))


def cr1_arrays(u, system, base_system, dm: dict, th_base, fb_s9, channels) -> dict:
    """CR-1 values of a kernel unit: the S9 heat side (Wc, flow rates, tau_L,
    r_T, omega_T) and the base system's with P5c's thermal model (same fuel
    and n), the precursor speed and loop of the system, and the residence."""
    s9 = _heat_values(system, fb_s9)
    b = _heat_values(base_system, feedback.FeedbackModel(th_base, channels))
    res = dm['residence']
    return dict(cr1_Wc=s9['Wc'], cr1_Wc_base=b['Wc'], cr1_flow_rate=s9['flow'],
                cr1_flow_rate_base=b['flow'], cr1_tau_L=s9['tau_L'], cr1_tau_L_base=b['tau_L'],
                cr1_r_T=s9['r_T'], cr1_r_T_base=b['r_T'], cr1_omega_T=s9['omega_T'],
                cr1_omega_T_base=b['omega_T'], system_u_cm_s=float(system.u),
                system_loop_time_s=float(system.loop_time_s), tau_p_s=res['tau_p_s'],
                tau_Lp_s=res['tau_Lp_s'], u_p_cm_s=res['u_p_cm_s'])


def cr1_pass(a: dict, total_s: float, rtol: float) -> tuple[bool, list]:
    """CR-1 judged on stored values (bit for bit, NaN equal to NaN for an
    undefined omega_T); the total within rtol x 25.19 s (<=)."""
    bad = []
    for k in ('cr1_Wc', 'cr1_flow_rate', 'cr1_tau_L', 'cr1_r_T', 'cr1_omega_T'):
        x, y = np.asarray(a[k]), np.asarray(a[k + '_base'])
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
            bad.append(k[4:])
    if float(a['system_u_cm_s']) != float(a['u_p_cm_s']):
        bad.append('system.u != u_p')
    if float(a['system_loop_time_s']) != float(a['tau_Lp_s']):
        bad.append('system.loop_time_s != tau_Lp')
    if not abs(float(a['tau_p_s']) + float(a['tau_Lp_s']) - total_s) <= rtol*total_s:
        bad.append('total')
    return (not bad), bad


def run_sys_s9(u, st: dict) -> tuple[dict, dict]:
    """P5c's run_sys on the S9 system (R0, rho_A, V2, V3) plus the residence
    and the per-family fractions of the S9 and base systems (D18.2)."""
    arrays, record = mfc.run_sys(u, st)
    key = _system_key(u)
    system = st['systems'][key]['system']
    base = st['base_systems'][key]
    res = st['systems'][key]['derived']['residence']
    fam, famb = family_fractions(system), family_fractions(base)
    arrays.update(tau_p_s=res['tau_p_s'], tau_Lp_s=res['tau_Lp_s'], u_p_cm_s=res['u_p_cm_s'],
                  system_u_cm_s=float(system.u), system_loop_time_s=float(system.loop_time_s),
                  base_sigma_a=famb['sigma_a'])
    for tag, ff in (('', fam), ('_base', famb)):
        for k in ('beta', 'decay_per_s', 'k_flow', 'k_static', 'loss', 'f'):
            arrays[f'fam_{k}{tag}'] = np.array([r[k] for r in ff['families']], dtype=float)
    record.update(residence=res, families=dict(s9=fam, base=famb, definition=(
        'one family alone on the critical system (its sigma_a), loss_i = 1/k_static - '
        '1/k_flow by k_fv (k_static at u = 1e-9 cm/s, open inlet), f_i = 1 + loss_i/beta_i')))
    return arrays, record


def run_v6_s9(u, st: dict) -> tuple[dict, dict]:
    """P5c's run_v6 on the S9 system; for 235U at mesh M also V-C6 on RC's
    grid (RC's rule), stored with the prefix rc_."""
    arrays, record = mfc.run_v6(u, st)
    if u.fuel == RC_FUEL and u.mesh_role == 'M':
        f = np.asarray(st['rc_f_hz'], dtype=float)
        omega = 2.0*math.pi*f
        mst = dict(systems=st['systems'], grids={u.run_id: (omega, np.ones(omega.size,
                                                                             dtype=bool))})
        a2, rec2 = mfc.run_v6(u, mst)
        cr = _criteria(st['residence'])
        rel = np.asarray(a2['rel_err'])
        refused = np.asarray(a2['refused'], dtype=bool)
        judged = omega >= cr['VC6_from_rad_s']
        bad = ~refused & ~(rel <= cr['VC6'])
        failed = judged & bad
        excluded = (~judged) & bad
        arrays.update(rc_f_hz=f, rc_omega=omega, rc_rel_err=rel, rc_ref_max=a2['ref_max'],
                      rc_refused=refused, rc_judged=judged, rc_VC6_failed=failed,
                      rc_VC6_excluded=excluded, rc_unavailable=refused | excluded,
                      rc_VC6_pass=bool(not failed.any()))
        record['rc_V6'] = dict(rec2['V6'], VC6_tol=cr['VC6'],
                               VC6_judged_from_rad_s=cr['VC6_from_rad_s'],
                               note='V-C6 on RC grid (RC rule): the unavailable mask of the S9 '
                                    'void readings')
    return arrays, record


def run_ker_s9(u, st: dict) -> tuple[dict, dict]:
    """P5c's run_ker (P6c's run_ker_plant for a plant unit, RC's ker for an
    RC-grid unit) with the S9 thermal model; adds the CR-1 values."""
    key = _system_key(u)
    built = st['systems'][key]
    system, dm = built['system'], built['derived']
    omega, base = st['grids'][u.run_id]
    th_base, th = thermal_pair(u, dm, st)
    chans = mfc.channels(dm, u.channels)
    fb = feedback.FeedbackModel(th, chans)
    mode = mfc.absorption_input()
    r = feedback.kernel(system, fb, [mode], [mfc.detector()], omega)
    rho = st['rho'][key]
    power = r['power'][:, 0]
    be = r['backward_error'][:, 0]
    t_above = r['thermal_above_omega_res']
    tres = r['thermal_omega_res']
    arrays = dict(omega=omega, is_base=base, power=power, K=r['K'][:, 0, 0],
                  K_open=r['K_open'][:, 0, 0], K_rho=power/rho, rho_A=rho,
                  backward_error=be, thermal_backward_error=r['thermal_backward_error'][:, 0],
                  dT_outlet=r['dT_outlet'][:, 0],
                  thermal_above_omega_res=(np.zeros(omega.size, dtype=bool) if t_above is None
                                           else t_above),
                  thermal_flag_defined=t_above is not None,
                  omega_T=(np.nan if tres is None else tres['omega_T_rad_s']),
                  advected_above_omega_res=r['advected_above_omega_res'][:, 0],
                  below_verified_band=r['below_verified_band'],
                  above_verified_band=r['above_verified_band'],
                  V4_pass=bool(np.all(be <= mfc.V4_TOL)))
    record = dict(V4=dict(tol=mfc.V4_TOL, max=float(be.max()),
                          thermal_max=float(r['thermal_backward_error'].max())),
                  feedback=r['feedback'], thermal_omega_res=tres,
                  kernel_record=_slim(_jsonify(r['record'])), mode=r['modes'][0],
                  detector=r['detectors'][0], units=r['units'],
                  transfer=('K_rho = power/rho_A: feedback.kernel power (dP/P0, D2) per unit '
                            'mode amplitude over the reactivity per unit amplitude (rho_A of '
                            'the absorption mode on the S9 system)'),
                  derived=dm)
    if u.plant is not None:
        plant = st['plants'][u.plant]
        Wc = float(r['record']['derived']['Wc_W_per_K'])
        v8 = mfp.v8_values(plant, Wc, st['plant_references'])
        arrays.update(H_T=np.array([plant.transfer(float(w), Wc) for w in omega], dtype=complex),
                      H_T0=v8['H_T0'], V8_primary_sum_s=v8['primary_sum_s'],
                      V8_secondary_sum_s=v8['secondary_sum_s'],
                      V8_primary_sum_rel=v8['primary_sum_rel'],
                      V8_secondary_sum_rel=v8['secondary_sum_rel'],
                      V8_imag_H_T0=v8['imag_H_T0'], V8_balance_rel=v8['balance_rel'],
                      V8_primary_rate_W_per_K=v8['primary_rate_W_per_K'],
                      V8_pass=v8['passed'])
        record['plant'] = dict(variant=u.plant, V8=dict(checks=v8['checks'], passed=v8['passed'],
                                                         balance_lhs=v8['balance_lhs'],
                                                         balance_rhs=v8['balance_rhs']))
    if u.grid == 'RC':
        cr = _criteria(st['residence'])
        bmax = float(np.max(arrays['backward_error']))
        tmax = float(np.max(arrays['thermal_backward_error']))
        arrays['VC4_pass'] = bool(bmax <= cr['VC4'] and tmax <= cr['VC4'])
        arrays['f_hz'] = np.asarray(st['rc_f_hz'], dtype=float)
    c1 = cr1_arrays(u, system, st['base_systems'][key], dm, th_base, fb, chans)
    ok, bad = cr1_pass(c1, mfc.LOOP_TOTAL_S, _criteria(st['residence'])['CR1_total_rtol'])
    c1['CR1_pass'] = ok
    arrays.update(c1)
    record['CR1'] = dict(passed=ok, failed=bad)
    if float(r['record']['derived']['Wc_W_per_K']) != c1['cr1_Wc']:
        raise RuntimeError('internal: the kernel record Wc differs from _setup')
    return arrays, record


def execute(u) -> dict:
    t0 = time.perf_counter()
    started = _now()
    try:
        fn = dict(sys=run_sys_s9, v6=run_v6_s9, ker=run_ker_s9)[u.kind]
        arrays, record = fn(u, _STATE)
        return dict(status='ok', unit=u, arrays=arrays, record=record,
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())
    except Exception:
        return dict(status='error', unit=u, error=_scrub(traceback.format_exc()),
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())


# ===========================================================================
# publishing (identity-only manifests, as P6c and P5)
# ===========================================================================
def _unit_pins(u, st: dict) -> dict:
    lc = st['configs'][u.fuel]
    digs = st['digitized'][u.fuel]
    pins = dict(config=lc['path'], config_sha256=lc['sha256'],
                digitized={d['name']: d['sha256'] for d in digs},
                pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs},
                residence=dict(path=st['residence']['path'], sha256=st['residence']['sha256']),
                calibration=st['calibration_pin'])
    if u.plant is not None:
        pins['plant'] = dict(path=st['plant']['path'], sha256=st['plant']['sha256'])
    return pins


def _case_sha256(u, st: dict) -> str:
    dm = st['systems'][_system_key(u)]['derived']
    spec = dict(unit={k: getattr(u, k) for k in u.__dataclass_fields__ if k != 'run_id'},
                derived=dm, pins=_unit_pins(u, st),
                plant=(None if u.plant is None else st['plants'][u.plant].describe()))
    text = json.dumps(_jsonify(spec), sort_keys=True, separators=(',', ':'))
    return _sha256_bytes(text.encode())


def _meta(u, st: dict, keys: list) -> dict:
    cr = _criteria(st['residence'])
    return dict(record='p7-residence-run', schema=SCHEMA, sensitivity=SENSITIVITY,
                run_id=u.run_id, unit={k: getattr(u, k) for k in u.__dataclass_fields__},
                case_sha256=_case_sha256(u, st), pins=_unit_pins(u, st),
                commit=st['ident']['commit'], tree=st['ident']['tree'],
                tree_dirty=st['ident']['dirty'], script_sha256=st['script_sha256'],
                smoke=st['smoke'], base=st['base'], tau_p_repr=repr(st['tau_p']),
                mesh_M=st['M'], npz_keys=sorted(keys),
                criteria=dict(V3_tol=mfc.V3_TOL, V4_tol=mfc.V4_TOL, V6_tol=mfc.V6_TOL,
                              V6_judged_from_rad_s=mfc.V6_FROM, V8_sum_rtol=mfp.V8_SUM_RTOL,
                              V8_imag_tol=mfp.V8_IMAG_TOL, V8_balance_rtol=mfp.V8_BALANCE_RTOL,
                              VC4_tol=cr['VC4'], VC6_tol=cr['VC6'],
                              CR1_total_rtol=cr['CR1_total_rtol']),
                record_body_in='driver record (runs[].record)')


def publish(output_dir: Path, res: dict, st: dict) -> Path:
    u = res['unit']
    dest = output_dir/u.run_id
    if dest.exists():
        raise UsageError(f'run directory already exists (append-only): {u.run_id}')
    partial = output_dir/f'.{u.run_id}.partial'
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        if res['status'] == 'ok':
            arrays = mfp._numeric(res['arrays'])
            np.savez(partial/'result.npz', **arrays)
            keys = list(arrays)
        else:
            keys = []
        meta = _meta(u, st, keys)
        meta['status'] = res['status']
        (partial/'manifest.json').write_text(json.dumps(_jsonify(meta), indent=1, sort_keys=True)
                                             + '\n', encoding='utf-8')
        os.rename(partial, dest)
    except Exception:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return dest


def _failed(arrays: dict) -> list:
    return [k[:-5] for k in ('V3_pass', 'V4_pass', 'V6_pass', 'V8_pass', 'VC4_pass',
                             'rc_VC6_pass', 'CR1_pass') if k in arrays and not bool(arrays[k])]


def _cost(u, st: dict) -> float:
    if u.kind == 'sys':
        return 1.0e+9
    w = st['grids'][u.run_id][0].size
    per = dict(v6=6.0, ker=1.0)[u.kind]
    return per*w*u.n


def prepare_s9(units: list, cfgs: dict, *, M: int, smoke: bool, tau_p: float, plant: dict,
               residence: dict, rc: dict, calibration_pin) -> dict:
    """P5c's prepare on the S9 systems: digitized sources, systems (S9 and
    base, the base by P5c's build_flowing), rho_A, grids (RC's for the
    RC-grid units), the plants and the ENDF h5 status."""
    digitized, curves, e3s = {}, {}, {}
    for fuel, lc in cfgs.items():
        digs = [load_digitized(n) for n in lc['cfg']['digitized']]
        digitized[fuel] = digs
        curves[fuel] = [c for d in digs for c in source_curves(d)]
        e3s[fuel] = [t for d in digs for t in e3_source(d)]
    systems, base, rho, grids = {}, {}, {}, {}
    need = {(u.fuel, u.n, u.D_cm) for u in units}
    for key in sorted(need):
        fuel, n, _ = key
        systems[key] = build_s9(cfgs[fuel]['cfg'], n, tau_p)
        base[key] = mfc.build_flowing(cfgs[fuel]['cfg'], n)['system']
        sys_ = systems[key]['system']
        sa = float(sys_.group_values('sigma_a')[0])
        rho[key] = mfc.rho_absorption(sys_, DELTA_REL*sa)['rho_A']
    f = np.asarray(rc['f_hz'], dtype=float)
    for u in units:
        if u.grid == 'RC':
            grids[u.run_id] = (2.0*math.pi*f, np.ones(f.size, dtype=bool))
        elif u.kind in ('v6', 'ker'):
            grids[u.run_id] = mfc.unit_grid(u, curves[u.fuel], e3s[u.fuel])
    return dict(configs=cfgs, digitized=digitized, systems=systems, base_systems=base, rho=rho,
                grids=grids, h5={fu: mfc._h5_status(lc['cfg']) for fu, lc in cfgs.items()},
                M=M, smoke=smoke, tau_p=float(tau_p),
                plant={k: plant[k] for k in ('path', 'sha256')}, plants=plant['plants'],
                plant_references=plant['references'],
                residence={k: residence[k] for k in ('cfg', 'path', 'sha256')},
                rc_f_hz=list(rc['f_hz']), calibration_pin=calibration_pin)


def _load_cfgs(res: dict) -> dict:
    cfgs = {}
    for fuel in ('235U', '233U'):
        lc = load_config(res['cfg']['pins']['files'][f'config_{fuel}']['path'])
        if lc['cfg']['fuel'] != fuel:
            raise UsageError(f'config {lc["path"]} is not the {fuel} model')
        cfgs[fuel] = lc
    return cfgs


def _plant_checked(res: dict) -> dict:
    plant = mfp.load_plant(res['cfg']['plant']['path'])
    if plant['sha256'] != res['cfg']['plant']['sha256']:
        raise UsageError(f'plant file {plant["path"]}: sha256 {plant["sha256"]} != pinned '
                         f'{res["cfg"]["plant"]["sha256"]}')
    return plant


def load_calibration(directory) -> dict:
    """The calibration record: calibration.json whose sha256 is the one
    manifest.json lists (the manifest is the completion marker), passed, with
    a tau_p* (its exact float from repr)."""
    d = Path(directory)
    try:
        man = json.loads((d/'manifest.json').read_text(encoding='utf-8'))
        raw = (d/CALIBRATION_FILE).read_bytes()
    except (OSError, ValueError) as exc:
        raise UsageError(f'--calibration {_scrub(str(d))}: unreadable: {exc}') from exc
    sha = _sha256_bytes(raw)
    want = (man.get('artifacts') or {}).get(CALIBRATION_FILE)
    if sha != want:
        raise UsageError(f'--calibration: {CALIBRATION_FILE} sha256 {sha} differs from its '
                         f'manifest ({want})')
    cal = json.loads(raw)
    if cal.get('schema') != SCHEMA or cal.get('record') != 'p7-calibration':
        raise UsageError(f'--calibration: not a {SCHEMA} calibration record')
    if cal.get('passed') is not True or cal.get('tau_p_repr') is None:
        raise UsageError('--calibration: the calibration failed (no tau_p*)')
    tau_p = float(cal['tau_p_repr'])
    if repr(tau_p) != cal['tau_p_repr']:
        raise UsageError('--calibration: tau_p_repr is not an exact float repr')
    return dict(record=cal, sha256=sha, tau_p=tau_p, smoke=bool(cal.get('smoke')),
                mesh_M=int(cal.get('mesh_M')), path=_scrub(str(d.resolve())))


def run_command(args) -> int:
    chunk_mode = args.chunk is not None
    if chunk_mode:
        bad = [n for n, v in (('--jobs', args.jobs), ('--host-label', args.host_label),
                              ('--only', args.only)) if v is not None]
        if bad:
            raise UsageError(f'--chunk takes none of {", ".join(bad)}')
        jobs, label = mfp._chunk_env()
    else:
        label = check_host_label(args.host_label)
    res = load_residence(args.config)
    cfgs = _load_cfgs(res)
    plant = _plant_checked(res)
    smoke = args.cells is not None
    if smoke:
        if args.cells < 16 or args.cells % 4:
            raise UsageError('--cells must be a multiple of 4, >= 16 (a smoke run)')
        M = int(args.cells)
    else:
        M = int(res['cfg']['mesh_M'])
    if args.base:
        if args.calibration is not None:
            raise UsageError('--base runs at tau_p = tau_c and takes no --calibration')
        tc = {f: float(lc['cfg']['flow']['core_transit_s']) for f, lc in cfgs.items()}
        tau_p = tc[res['cfg']['calibration']['fuel']]
        cal = None
        cal_pin = dict(kind='base', note='tau_p = tau_c (never of record)')
    else:
        if args.calibration is None:
            raise UsageError('run needs --calibration DIR (or --base)')
        cal = load_calibration(args.calibration)
        if not smoke and (cal['smoke'] or cal['mesh_M'] != M):
            raise UsageError('a run at the mesh of record needs a calibration of record (not a '
                             f'smoke, mesh {M})')
        tau_p = cal['tau_p']
        cal_pin = dict(kind='calibration', sha256=cal['sha256'], tau_p_repr=repr(tau_p),
                       smoke=cal['smoke'], mesh_M=cal['mesh_M'])
    imported = mfc._import_record()
    if not smoke and not imported['msrnoise_from_tree_src']:
        raise UsageError("a run of record needs msrnoise imported from the tree's src/ (a "
                         'smoke run with --cells records the location instead)')
    if chunk_mode:
        out = Path(args.output_dir).resolve()
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise UsageError('the chunk output directory exists and is not empty')
    else:
        out = mfc._under_runs(Path(args.output_dir))
        if out.exists():
            raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
        jobs = 1 if args.jobs is None else int(args.jobs)
        if jobs < 1:
            raise UsageError('--jobs must be an integer >= 1')
    rc = rc_inputs()
    curves_by_fuel = {fuel: [c for n in lc['cfg']['digitized']
                             for c in source_curves(load_digitized(n))]
                      for fuel, lc in cfgs.items()}
    units = plan_s9(cfgs, curves_by_fuel, M)
    unit_count = len(units)
    if unit_count != res['cfg']['sets']['n_units']:
        raise UsageError(f'the plan has {unit_count} units, card D17: '
                         f'{res["cfg"]["sets"]["n_units"]}')
    chunk = None
    if chunk_mode:
        i, n = mfp.parse_chunk(args.chunk, len(units))
        units = [units[j] for j in mfp.chunk_block(len(units), i, n)]
        chunk = f'{i}/{n}'
    elif args.only is not None:
        if not args.only.strip():
            raise UsageError('--only needs one non-empty run-id glob')
        units = [u for u in units if fnmatch.fnmatchcase(u.run_id, args.only)]
        if not units:
            raise UsageError(f'--only {args.only!r} matches no run id')
    ident = mfc.tree_identity()
    t0 = time.perf_counter()
    started = _now()
    state = prepare_s9(units, cfgs, M=M, smoke=smoke, tau_p=tau_p, plant=plant, residence=res,
                       rc=rc, calibration_pin=cal_pin)
    state.update(ident=ident, script_sha256=_sha256_file(Path(__file__).resolve()),
                 base=bool(args.base))
    prep_s = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=chunk_mode)
    order = sorted(units, key=lambda u: -_cost(u, state))
    runs, code = [], 0
    if jobs == 1:
        _init_worker(state)
        results = (execute(u) for u in order)
        pool = None
    else:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(min(jobs, len(order)), initializer=_init_worker,
                                            initargs=(state,))
        results = pool.imap_unordered(execute, order, chunksize=1)
    try:
        for r in results:
            u = r['unit']
            publish(out, r, state)
            entry = dict(run_id=u.run_id, status=r['status'], wall_time_s=r['wall_time_s'],
                         started_utc=r['started'], finished_utc=r['finished'])
            if r['status'] == 'ok':
                failed = _failed(r['arrays'])
                entry['failed'] = failed
                if failed:
                    code = max(code, 1)
                tag = ('fail ' + ','.join(failed)) if failed else 'pass'
                entry['record'] = _jsonify(r['record'])
            else:
                entry['error'] = r['error']
                code = 2
                tag = 'error'
            runs.append(entry)
            print(f'{u.run_id} {tag} {r["wall_time_s"]:.1f}s', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if any(h['status'] == 'mismatch' for h in state['h5'].values()):
        code = max(code, 1)
    env = time_domain.environment()
    pair = env.get('blas_kernel')
    kernel = pair[0] if isinstance(pair, (list, tuple)) and pair else pair
    driver = dict(record=('p7-residence-chunk-driver' if chunk_mode
                          else 'p7-residence-batch-driver'),
                  schema=SCHEMA, sensitivity=SENSITIVITY, driver=DRIVER_NAME,
                  script_sha256=state['script_sha256'],
                  compare_script_sha256=_sha256_file(Path(mfc.__file__).resolve()),
                  plant_script_sha256=_sha256_file(Path(mfp.__file__).resolve()),
                  pinned_files=res['files'],
                  residence=dict(path=res['path'], sha256=res['sha256']),
                  calibration=cal_pin, tau_p_repr=repr(tau_p), base=bool(args.base),
                  host_label=label, procs=jobs, threads=1,
                  thread_vars={k: os.environ.get(k) for k in _THREAD_VARS},
                  commit=ident['commit'], tree=ident['tree'], tree_dirty=ident['dirty'],
                  dirty_paths=ident['dirty_paths'], smoke=smoke, mesh_M=M, only=args.only,
                  chunk=chunk, units=[u.run_id for u in units], unit_count=unit_count,
                  configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                           for f, lc in cfgs.items()},
                  plant=dict(path=plant['path'], sha256=plant['sha256']),
                  endf_h5=state['h5'], environment=env, blas_kernel=kernel,
                  coretype=os.environ.get('OPENBLAS_CORETYPE'), **imported,
                  started_utc=started, finished_utc=_now(), prepare_seconds=prep_s,
                  wall_seconds=time.perf_counter() - t0,
                  runs=sorted(runs, key=lambda e: e['run_id']), exit_code=code)
    text = json.dumps(_jsonify(driver), sort_keys=True, separators=(',', ':')) + '\n'
    name = (CHUNK_DRIVER if chunk_mode else
            f'driver-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{os.getpid()}.json')
    (out/name).write_text(text, encoding='utf-8')
    return code


# ===========================================================================
# calibrate (D15)
# ===========================================================================
def calibrate(cfg: dict, *, n: int, target: float, bracket, xtol: float, rtol: float) -> dict:
    """brentq of loss(tau_p) - target on the bracket (each trial rebuilds the
    critical S9 system); every trial recorded."""
    from scipy.optimize import brentq
    trials, cache = [], {}

    def loss_at(tau):
        tau = float(tau)
        if tau not in cache:
            system = s9_system(cfg, n, tau)[0]
            r = dict(tau_p_s=tau, tau_p_repr=repr(tau), **loss_of(system))
            r['residual'] = r['loss'] - target
            cache[tau] = r
            trials.append(r)
        return cache[tau]
    lo, hi = float(bracket[0]), float(bracket[1])
    a, b = loss_at(lo), loss_at(hi)
    out = dict(trials=trials, bracket_ends=dict(lo=a, hi=b))
    if not a['residual']*b['residual'] < 0:
        out.update(converged=False, root=None,
                   reason='no sign change of loss - target on the bracket')
        return out
    root, info = brentq(lambda t: loss_at(t)['residual'], lo, hi, xtol=xtol, rtol=rtol,
                        full_output=True)
    out.update(converged=bool(info.converged), root=float(root), iterations=int(info.iterations),
               function_calls=int(info.function_calls), flag=str(info.flag),
               at_root=loss_at(root))
    return out


def calibrate_command(args) -> int:
    label = check_host_label(args.host_label)
    res = load_residence(args.config)
    cfgs = _load_cfgs(res)
    c = res['cfg']['calibration']
    t = res['cfg']['target']
    cr = _criteria(res)
    smoke = args.cells is not None
    if smoke:
        if args.cells < 16 or args.cells % 4:
            raise UsageError('--cells must be a multiple of 4, >= 16 (a smoke calibration)')
        M = int(args.cells)
    else:
        M = int(c['mesh_M'])
    imported = mfc._import_record()
    if not smoke and not imported['msrnoise_from_tree_src']:
        raise UsageError("a calibration of record needs msrnoise imported from the tree's src/")
    out = mfc._under_runs(Path(args.output_dir))
    if out.exists():
        raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
    ident = mfc.tree_identity()
    t0 = time.perf_counter()
    started = _now()
    lc = cfgs[c['fuel']]
    target = float(t['delta_rho_circ'])
    cal = calibrate(lc['cfg'], n=M, target=target, bracket=c['bracket_s'], xtol=c['xtol_s'],
                    rtol=c['rtol'])
    checks = {}
    tau_p = cal['root']
    if tau_p is None:
        checks['bracket'] = dict(passed=False, reason=cal['reason'])
    else:
        checks['bracket'] = dict(passed=cal['converged'], flag=cal['flag'])
        lm = cal['at_root']['loss']
        checks['CR-2a'] = dict(passed=bool(abs(lm - target) <= cr['CR2a_abs']),
                               value=lm, abs_diff=abs(lm - target), tol=cr['CR2a_abs'],
                               mesh=M)
        half = loss_of(s9_system(lc['cfg'], M//2, tau_p)[0])
        lh = half['loss']
        checks['CR-2b'] = dict(passed=bool(abs(lh - target) <= cr['CR2b_abs']
                                           and abs(lm - lh) <= cr['CR2b_mesh_abs']),
                               value_half=lh, abs_diff_half=abs(lh - target),
                               tol=cr['CR2b_abs'], mesh_diff=abs(lm - lh),
                               mesh_tol=cr['CR2b_mesh_abs'], mesh_half=M//2, at_half=half)
        lo, hi = c['range_s']
        checks['range'] = dict(passed=bool(lo <= tau_p <= hi), tau_p_s=tau_p, range_s=[lo, hi],
                               note='card: tau_p* outside [10, 16] s stops for the owner')
    passed = all(v['passed'] for v in checks.values())
    dm = derived_s9(lc['cfg'], tau_p if tau_p is not None else
                    float(lc['cfg']['flow']['core_transit_s']))[0]
    env = time_domain.environment()
    pair = env.get('blas_kernel')
    kernel = pair[0] if isinstance(pair, (list, tuple)) and pair else pair
    rec = dict(record='p7-calibration', schema=SCHEMA, sensitivity=SENSITIVITY,
               owner_label=res['cfg']['owner_label'], fuel=c['fuel'], mesh_M=M, smoke=smoke,
               target=dict(t), bracket_s=list(c['bracket_s']), xtol_s=c['xtol_s'],
               rtol=c['rtol'], method='scipy.optimize.brentq on loss(tau_p) - target',
               loss_definition=('1/k_static - 1/k_flow (R0 delta_rho_circ), both k_FV of the '
                                'critical S9 system; k_static at u = 1e-9 cm/s, open inlet'),
               passed=passed, checks=checks,
               tau_p_repr=(repr(tau_p) if passed else None),
               tau_p_s=(tau_p if passed else None),
               residence=(dm['residence'] if passed else None),
               candidate_root_s=tau_p, iterations=cal.get('iterations'),
               function_calls=cal.get('function_calls'),
               bracket_ends=cal['bracket_ends'], trials=cal['trials'],
               residence_config=dict(path=res['path'], sha256=res['sha256']),
               model_config=dict(path=lc['path'], sha256=lc['sha256']),
               pinned_files=res['files'], host_label=label,
               commit=ident['commit'], tree=ident['tree'], tree_dirty=ident['dirty'],
               dirty_paths=ident['dirty_paths'],
               script_sha256=_sha256_file(Path(__file__).resolve()),
               environment=env, blas_kernel=kernel, coretype=os.environ.get('OPENBLAS_CORETYPE'),
               thread_vars={k: os.environ.get(k) for k in _THREAD_VARS}, **imported,
               started_utc=started, finished_utc=_now(), wall_seconds=time.perf_counter() - t0)
    out.mkdir(parents=True)
    raw = (json.dumps(_jsonify(rec), indent=1, sort_keys=True) + '\n').encode()
    (out/CALIBRATION_FILE).write_bytes(raw)
    man = dict(schema=SCHEMA, record='p7-calibration-manifest', passed=passed,
               artifacts={CALIBRATION_FILE: _sha256_bytes(raw)}, created_utc=_now())
    (out/'manifest.json').write_text(json.dumps(man, indent=1, sort_keys=True) + '\n',
                                     encoding='utf-8')
    for k, v in checks.items():
        print(f'{k} {"pass" if v["passed"] else "FAIL"}', flush=True)
    print(f'tau_p* = {tau_p!r} s' if passed else 'calibration failed: no tau_p*', flush=True)
    return 0 if passed else 1


# ===========================================================================
# the overlap tolerance spec (CR-7: P6c run 2's rule set)
# ===========================================================================
_EQUAL_KEYS = ('is_base', 'thermal_above_omega_res', 'thermal_flag_defined',
               'advected_above_omega_res', 'below_verified_band', 'above_verified_band',
               'V2_pass', 'V3_pass', 'V3_judged', 'V4_pass', 'V6_pass', 'V8_pass', 'VC4_pass',
               'CR1_pass', 'sigma_a_equal', 'alpha_salt', 'alpha_graphite', 'refused', 'judged',
               'failed', 'excluded', 'rc_refused', 'rc_judged', 'rc_VC6_failed',
               'rc_VC6_excluded', 'rc_unavailable', 'rc_VC6_pass', 'f_hz', 'rc_f_hz',
               'tau_p_s', 'tau_Lp_s', 'u_p_cm_s', 'system_u_cm_s', 'system_loop_time_s',
               'fam_beta', 'fam_decay_per_s', 'fam_beta_base', 'fam_decay_per_s_base')
_REPORT_KEYS = ('backward_error', 'thermal_backward_error', 'rho_A_rel_diff', 'alpha_rel_salt',
                'alpha_rel_graphite', 'static_imag_rel', 'rel_err', 'rc_rel_err',
                'V8_primary_sum_rel', 'V8_secondary_sum_rel', 'V8_imag_H_T0', 'V8_balance_rel')
_VALUE_KEYS = ('power', 'K', 'K_open', 'K_rho', 'rho_A', 'dT_outlet', 'omega_T', 'H_T', 'H_T0',
               'V8_primary_sum_s', 'V8_secondary_sum_s', 'V8_primary_rate_W_per_K',
               'rho_A_half', 'k0', 'k_plus', 'k_minus', 'k_plus_half', 'k_minus_half',
               'critical_sigma_a', 'static_sigma_a', 'alpha_salt_FV', 'alpha_graphite_FV',
               'k_flow', 'k_static', 'delta_rho_circ', 'beta_circ', 'phi0', 'C0', 'root_bracket',
               'ref_max', 'rc_ref_max', 'rc_omega', 'base_sigma_a', 'fam_k_flow', 'fam_k_static',
               'fam_loss', 'fam_f', 'fam_k_flow_base', 'fam_k_static_base', 'fam_loss_base',
               'fam_f_base', 'cr1_Wc', 'cr1_Wc_base', 'cr1_flow_rate', 'cr1_flow_rate_base',
               'cr1_tau_L', 'cr1_tau_L_base', 'cr1_r_T', 'cr1_r_T_base', 'cr1_omega_T',
               'cr1_omega_T_base')


def tolerance_spec(res: dict) -> dict:
    cr = _criteria(res)
    keys = {'omega': {'rel': cr['CR7_omega_rel']}}
    keys.update({k: 'equal' for k in _EQUAL_KEYS})
    keys.update({k: 'report' for k in _REPORT_KEYS})
    keys.update({k: {'rel': cr['CR7_value_rel']} for k in _VALUE_KEYS})
    return dict(format='noisedt-gw-tolerance/1',
                record=('TASK-20261027-03 P7 (S9) overlap tolerance (CR-7, fixed before the '
                        'map: P6c run 2 rule set, owner ruling 2026-11-14)'),
                note=('omega rel 1e-15; every continuous value rel 1e-7; backward errors and '
                      'diagnostics report; grids, flags, booleans and the residence equal; '
                      'JSON manifests bitwise'),
                default='equal', keys=keys)


def tolerance_command(args) -> int:
    res = load_residence(args.config)
    out = Path(args.out)
    if out.exists():
        raise UsageError(f'--out exists (fresh files only): {_scrub(str(out))}')
    mfc._under_runs(out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tolerance_spec(res), indent=2, sort_keys=True) + '\n',
                   encoding='utf-8')
    print(f'{_sha256_file(out)}  {out.name}')
    return 0


# ===========================================================================
# reading glue (CR-6) and the reading values (D18)
# ===========================================================================
def v6_exclusions(runs: dict) -> dict:
    """P5c's V6 exclusions per (fuel, n): the omegas a v6 unit excluded."""
    excl = {}
    for r in runs.values():
        u = r['meta']['unit']
        if u['kind'] != 'v6' or r['arrays'] is None:
            continue
        a = r['arrays']
        excl[(u['fuel'], int(u['n']))] = set(float(w) for w in a['omega'][a['excluded']])
    return excl


def readings_glue(runs: dict, curves: dict, e3s: dict, series) -> dict:
    """The readings of every kernel unit of the series, by P5c's code: a G1
    unit run_readings with the V6 exclusions of its (fuel, n) at P = 0 (none
    at P > 0), a G2 unit r4_readings (P5c's and P6c's summaries)."""
    excl = v6_exclusions(runs)
    out = {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        a = r['arrays']
        if a is None or u['kind'] != 'ker' or u['series'] not in series:
            continue
        fuel = u['fuel']
        if u['grid'] == 'G1':
            ex = set() if u['power_MW'] != 0.0 else excl.get((fuel, int(u['n'])), set())
            out[rid] = run_readings(a, curves[fuel], e3s[fuel], fuel=fuel,
                                    power=float(u['power_MW']), static=False, excluded=ex)
        elif u['grid'] == 'G2':
            out[rid] = r4_readings(a, float(u['power_MW']), curves[fuel])
    return out


def _canon(x) -> str:
    return json.dumps(_jsonify(x), sort_keys=True, default=float)


def _canon_rc(x) -> str:
    """RC's serialization (json.dumps(..., default=float), RC summary_command),
    keys sorted: the bit-for-bit form of readings.json."""
    return json.dumps(x, sort_keys=True, default=float)


def _jsonable(x):
    """x as read back from JSON (tuples to lists, numpy scalars to floats)."""
    return json.loads(_canon(x))


def reading_values(R: dict | None, grid: str) -> dict:
    """{(class, key): value} of one unit's readings (D18.3): G1 gain band
    medians (log10 g) and phase band medians (deg) in both views, omega_pk,
    dip frequency (log10 rad/s), dip ratio (log10) and T_pk (log10 min); G2
    R4's model T_pk and T_d (log10 min)."""
    out = {}
    if R is None:
        return out
    if grid == 'G2':
        m = R['model']
        for name in ('T_pk', 'T_d'):
            v = m.get(f'{name}_min')
            out[(name, 'model')] = math.log10(v) if v else None
        return out
    for c in R['r1']:
        for view in ('unambiguous', 'with_ambiguous'):
            for band in ('B1', 'B2', 'B3', 'B4'):
                b = c['bands'][view][band]
                if b.get('n', 0) == 0:
                    continue
                if c['quantity'] == 'gain':
                    out[('gain_band', f'{c["key"]}@{band}/{view}')] = float(b['log10_g_med'])
                else:
                    out[('phase_band', f'{c["key"]}@{band}/{view}')] = float(b['dphi_med'])
    m = R['model']
    pk, dp = m['peak'], m['dip']
    out[('omega_pk', 'model')] = (math.log10(pk['omega']) if pk.get('status') == 'peak' else None)
    out[('T_pk', 'model')] = (math.log10(m['period_min']) if m.get('period_min') else None)
    out[('dip_frequency', 'model')] = (math.log10(dp['omega']) if dp.get('status') == 'dip'
                                       else None)
    out[('dip_ratio', 'model')] = (math.log10(dp['R']) if dp.get('R') else None)
    return out


def _floor(cls: str, floors: dict) -> tuple[float, str]:
    if cls == 'phase_band':
        return floors['phase_deg'], 'deg'
    if cls in ('omega_pk', 'dip_frequency'):
        return floors['omega_decade'], 'decade'
    if cls in ('T_pk', 'T_d'):
        return floors['period_decade'], 'decade'
    return floors['gain_decade'], 'decade'


def change_rows(A: dict, B: dict, floors: dict) -> list:
    """Per reading the S9 value (A) beside the baseline's (B), the change
    (decade, or deg wrapped for a phase) and the floor phrase (|change| <=
    floor: below)."""
    rows = []
    for cls, key in sorted(set(A) | set(B)):
        a, b = A.get((cls, key)), B.get((cls, key))
        floor, unit = _floor(cls, floors)
        row = dict(kind=cls, key=key, value=a, reference=b, floor=floor, unit=unit)
        if a is None or b is None:
            row.update(phrase=NOT_FORMED, reason=('unavailable: ' + ', '.join(
                w for w, v in (('S9', a), ('baseline', b)) if v is None)))
        else:
            d = float(wrap_deg(a - b)) if cls == 'phase_band' else a - b
            row.update(change=d, phrase=(PHRASE_BELOW if abs(d) <= floor else PHRASE_ABOVE))
        rows.append(row)
    return rows


def consistent_counts(R: dict | None, grid: str) -> dict:
    """Counts of consistent readings of one unit (D18.3): G1 the R1 points,
    the R1 band medians (unambiguous), E3, and R2, R3, R5 (unambiguous view);
    G2 R4's T_pk comparisons (unambiguous)."""
    if R is None:
        return {}
    if grid == 'G2':
        cs = [c for c in R['comparisons'] if c['variant'] == 'unambiguous'
              and c.get('status') == 'ok' and c['T_pk'].get('status') == 'ok']
        return dict(r4_T_pk=sum(bool(c['T_pk']['consistent']) for c in cs), r4_T_pk_n=len(cs))
    pts = [p for c in R['r1'] for p in c['points'] if p.get('consistent') is not None]
    bands = [b for c in R['r1'] for b in c['bands']['unambiguous'].values() if b.get('n', 0)]
    out = dict(r1_points=sum(bool(p['consistent']) for p in pts), r1_points_n=len(pts),
               r1_bands=sum(bool(b['consistent']) for b in bands), r1_bands_n=len(bands),
               e3=sum(bool(t.get('consistent')) for t in R['e3']), e3_n=len(R['e3']))
    for name in ('r2', 'r3', 'r5'):
        vs = [v['unambiguous'] for v in R[name].values()
              if v['unambiguous'].get('status') == 'ok']
        out[name] = sum(bool(v.get('consistent')) for v in vs)
        out[f'{name}_n'] = len(vs)
    return out


def _words_factor(x) -> str:
    return mfc._words_factor(x)


# ===========================================================================
# RC readings on an _RC (CR-6 and D18.5)
# ===========================================================================
def rc_unavailable(a: dict | None, f: np.ndarray, *, prefix: str, tol: float,
                   frm: float) -> np.ndarray:
    """RC's V-C6 unavailable mask (refused or excluded below 1e-2 rad/s) from
    a v6 unit's arrays (RC's v6, or the S9 v6 unit's rc_ arrays); every
    frequency unavailable without it (RC's rule)."""
    if a is None or f'{prefix}rel_err' not in a:
        return np.ones(f.size, dtype=bool)
    rel = np.asarray(a[f'{prefix}rel_err'])
    refused = np.asarray(a[f'{prefix}refused'], dtype=bool)
    judged = (2.0*math.pi*f) >= frm if prefix else np.asarray(a['judged'], dtype=bool)
    bad = ~refused & ~(rel <= tol)
    return refused | ((~judged) & bad)


def rc_readings(runs: dict, M: int, unav: np.ndarray, rcin: dict, *, u_cm_s: float,
                L_cm: float) -> dict:
    """RC's readings R1, R2, R3, R5 (and V-C7's band powers, V-C8's wiring)
    by RC's own functions on an _RC of the kernel units at mesh M (rc_evaluate
    order and rules); G_P by rc_gp at the salt speed u_cm_s."""
    R = _replication()
    cfg, items, dig, grid = rcin['loaded']['cfg'], rcin['loaded']['items'], rcin['dig'], \
        rcin['grid']
    f = np.asarray(grid['f_hz'], dtype=float)
    omega = 2.0*math.pi*f
    rc = R._RC(runs, grid, M, unav)
    xs = []
    K0 = rc.K.get(('ker', 0.0, None))
    for rT in R.RC_RTS:
        K5 = rc.K.get(('ker', 5.0, rT))
        if K0 is None or K5 is None:
            continue
        for fv in grid['sets']['F2']:
            a5, a0 = rc.at(K5, fv), rc.at(K0, fv)
            if a5 is None or a0 is None:
                continue
            xs.append((abs(float(abs(a5))/float(abs(a0)) - 1.0), fv, rT))
    x = max(xs) if xs else None
    use_5 = x is not None and x[0] <= R.VC7_X
    band_powers = (5.0,) if use_5 else (0.0, 5.0)
    vf_ref = R._fnum(R._val(items, rcin['model']['cfg']['void']['vf_ref_item']))
    v8, gp_ref = [], {}
    for key, K in rc.K.items():
        for V in R.RC_WIRING_V:
            g = R.rc_gp(K, omega, V, u_cm_s=u_cm_s, L_cm=L_cm)
            den = float(np.abs(g['closed']).max())
            v8.append(dict(unit=key[0], power_MW=key[1], r_T=key[2], V=V,
                           rel=float(np.abs(g['K_aug'] - g['closed']).max())/den))
        gp_ref[key] = R.rc_gp(K, omega, vf_ref/100.0, u_cm_s=u_cm_s, L_cm=L_cm)['K_aug']
    b7 = R.reading_b7(dig, cfg, items)
    r1 = R.reading_r1(rc, gp_ref, cfg, items, vf_ref)
    readings = dict(
        R1=r1, R2=R.reading_r2(r1, b7), R3=R.reading_r3(rc, dig),
        R5=dict(powers_MW=list(band_powers), marked=None if use_5 else R.WORD_FEEDBACK,
                **R.reading_r5(rc, items, band_powers)))
    return dict(readings=readings, VC7=dict(x=None if x is None else x[0],
                                            at_f_cps=None if x is None else x[1],
                                            at_r_T=None if x is None else x[2],
                                            threshold=R.VC7_X, band_powers_MW=list(band_powers)),
                VC8=v8, n_K=len(rc.K), vf_ref=vf_ref,
                salt_speed_cm_s=u_cm_s, mesh_M=M)


def rc_runs_from_s9(runs: dict) -> dict:
    """The S9 RC-grid kernel units in RC's run shape (meta.unit id, kind, n,
    power_MW, r_T; arrays)."""
    out = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['kind'] != 'ker' or u['grid'] != 'RC':
            continue
        out[rid] = dict(meta=dict(unit=dict(id=rid, kind='ker', n=int(u['n']),
                                            power_MW=u['power_MW'], r_T=u['r_T']),
                                  status=r['meta'].get('status')),
                        arrays=r['arrays'])
    return out


# ===========================================================================
# model-free source ratios b (D18.6) and shares (D18.7)
# ===========================================================================
def _logmedian(vals: list):
    if not vals:
        return None
    return float(10**np.median(np.log10(np.asarray(vals, dtype=float))))


def b_fig13(curves: list) -> dict:
    """E2 Fig. 13 (8 MW): the authors' theory curve over the CABS points, the
    curve interpolated log-log between adjacent unambiguous nodes at each
    unflagged point (P5c's source_value, allow_ambiguous=False); per band the
    median (of log10)."""
    th = next(c for c in curves if c['key'] == 'e2_fig13/gain/theory')
    pts = next(c for c in curves if c['key'] == 'e2_fig13/gain/cabs')
    rows = []
    for e in pts['entries']:
        if e['ambiguous']:
            continue
        sv = mfc.source_value(th, e['x'], allow_ambiguous=False)
        row = dict(omega=e['x'], measured=e['value'], band=mfc.band_of(e['x']))
        if sv['status'] == 'ok':
            row.update(theory=sv['value'], b=sv['value']/e['value'])
        else:
            row.update(status='unavailable', reason=sv['reason'])
        rows.append(row)
    bands = {}
    for name, *_ in mfc.BANDS:
        vals = [r['b'] for r in rows if r['band'] == name and 'b' in r]
        bands[name] = dict(n=len(vals), b_med=_logmedian(vals))
    return dict(figure='e2_fig13 (8 MW)', curve=th['key'], points=pts['key'],
                rule=('theory curve over the unflagged CABS points, log-log between adjacent '
                      'unambiguous nodes (source_value, allow_ambiguous=False); band median of '
                      'log10 b'), bands=bands, points_b=rows)


def b_fig3a(rcin: dict) -> dict:
    """TM-2318 Fig. 3a (5 MW): the calculated curve over the unflagged
    experimental symbols (nodes not missing; log-log between adjacent
    unambiguous nodes); per band (omega = 2 pi f) the median of log10 b; at
    f1 = 0.025 cps the curve over the symbols interpolated by RC's _interp_log
    (as Q4)."""
    R = _replication()
    panel = R._panel(rcin['dig'], 'tm2318_fig03a')
    nodes = [n for n in R._curve(panel, 'calculated')['reading']['nodes'] if not n.get('missing')]
    curve = dict(quantity='gain', key='tm2318_fig03a/calculated', extrema=[],
                 entries=sorted([dict(x=float(n['x_value']), value=float(n['y_value']),
                                      ambiguous=bool(n['ambiguous'])) for n in nodes],
                                key=lambda e: e['x']))
    syms = R._pts(R._set(panel, 'experimental'), only_unflagged=True)
    rows = []
    for p in syms:
        x = float(p['x_value'])
        sv = mfc.source_value(curve, x, allow_ambiguous=False)
        row = dict(f_cps=x, omega=2.0*math.pi*x, measured=float(p['y_value']),
                   band=mfc.band_of(2.0*math.pi*x))
        if sv['status'] == 'ok':
            row.update(calculated=sv['value'], b=sv['value']/float(p['y_value']))
        else:
            row.update(status='unavailable', reason=sv['reason'])
        rows.append(row)
    bands = {}
    for name, *_ in mfc.BANDS:
        vals = [r['b'] for r in rows if r['band'] == name and 'b' in r]
        bands[name] = dict(n=len(vals), b_med=_logmedian(vals))
    f1 = float(R.F0)
    sv = mfc.source_value(curve, f1, allow_ambiguous=False)
    y = R._interp_log(syms, f1)
    if sv['status'] == 'ok' and y is not None:
        fund = dict(f_cps=f1, calculated=sv['value'], symbols=10.0**y, b=sv['value']/10.0**y)
    else:
        fund = dict(f_cps=f1, status='unavailable',
                    reason=(sv.get('reason') if sv['status'] != 'ok' else
                            'f1 not bracketed by unflagged symbols'))
    return dict(figure='tm2318_fig03a (5 MW)', bands=bands, fundamental=fund, points_b=rows,
                rule=('calculated curve over the unflagged symbols (nodes not missing; '
                      'source_value, allow_ambiguous=False); band median of log10 b; f1 by '
                      '_interp_log of the unflagged symbols (as Q4)'))


def shares(g0, g9, b) -> dict:
    """D18.7: s_beta = log(g0/g9)/log(g0), s_b = log(b)/log(g0), rho = g9/b
    with share log(rho)/log(g0); not formed when g0 <= 1 or a value is
    missing."""
    if g0 is None or g9 is None or b is None or not g0 > 1.0:
        return dict(g0=g0, g9=g9, b=b, status=NOT_FORMED,
                    reason=('g0 <= 1' if g0 is not None and not g0 > 1.0 else
                            'a value is unavailable'))
    lg = math.log(g0)
    rho = g9/b
    return dict(g0=g0, g9=g9, b=b, s_beta=math.log(g0/g9)/lg, s_b=math.log(b)/lg, rho=rho,
                s_rho=math.log(rho)/lg)


def _band_g(R: dict | None, key: str, band: str, view='unambiguous'):
    if R is None:
        return None
    for c in R.get('r1', []):
        if c['key'] == key:
            b = c['bands'][view][band]
            return float(b['g_med']) if b.get('n', 0) else None
    return None


def _fig3a_band_g(r3: dict, rt: str, band: str):
    """Fig. 3a band g: the median (of log10) of R3's symbol ratios |K_rho|/
    digitized over the unflagged symbols in the band (omega = 2 pi f)."""
    by = r3['by_r_T'].get(rt) or {}
    items = (by.get('symbols') or {}).get('items') or []
    vals = [it['ratio'] for it in items if 'ratio' in it and not it['ambiguous']
            and mfc.band_of(2.0*math.pi*it['f_cps']) == band]
    return _logmedian(vals)


def _loop_window(R: dict | None, key: str) -> dict:
    if R is None:
        return dict(status='unavailable')
    lo, hi = LOOP_WINDOW_RAD_S
    for c in R.get('r1', []):
        if c['key'] == key:
            gs = [p['g'] for p in c['points'] if lo <= p['omega'] <= hi and not p['ambiguous']
                  and not p['excluded_v6']]
            return dict(n=len(gs), min=min(gs) if gs else None, max=max(gs) if gs else None)
    return dict(status='unavailable')


def _loop_window_fig3a(r3: dict, rt: str) -> dict:
    lo, hi = LOOP_WINDOW_RAD_S
    by = r3['by_r_T'].get(rt) or {}
    items = (by.get('symbols') or {}).get('items') or []
    gs = [it['ratio'] for it in items if 'ratio' in it and not it['ambiguous']
          and lo <= 2.0*math.pi*it['f_cps'] <= hi]
    return dict(n=len(gs), min=min(gs) if gs else None, max=max(gs) if gs else None)


# ===========================================================================
# summary
# ===========================================================================
def _drivers(dirs, loaded: list, chunk_records) -> tuple[dict, list]:
    """run id -> (driver entry, header) over the run directories' driver
    records and the gateway chunk records (P5's rule, this schema)."""
    items = [(h, 'driver record in a run directory') for h in loaded]
    for d in dirs:
        p = Path(d)/CHUNK_DRIVER
        if p.is_file():
            items.append((json.loads(p.read_text(encoding='utf-8')), _scrub(str(p))))
    for p in chunk_records or []:
        try:
            data = json.loads(Path(p).read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise UsageError(f'--chunk-records {p}: unreadable: {exc}') from exc
        if isinstance(data, dict) and isinstance(data.get('driver'), dict):
            header = dict(data['driver'])
            header['gateway_worker'] = data.get('worker')
            header['gateway_kernel_probed'] = data.get('kernel_probed')
            header['gateway_env_h8'] = data.get('env_h8')
        else:
            header = data
        items.append((header, _scrub(str(p))))
    found, headers = {}, []
    for header, src in items:
        if not isinstance(header, dict) or header.get('schema') != SCHEMA:
            raise UsageError(f'{src}: not a {SCHEMA} driver record')
        head = {k: v for k, v in header.items() if k != 'runs'}
        head['source'] = src
        headers.append(head)
        for entry in header.get('runs') or []:
            rid = entry.get('run_id')
            if rid in found:
                raise UsageError(f'run {rid} appears in two driver records')
            found[rid] = (entry, head)
    return found, headers


def _of_record(smoke: bool, base: bool, cal_smoke: bool, headers: list, chunk_records,
               gather_path) -> tuple[bool, dict]:
    """of_record: never a smoke, a base run or a smoke calibration; an owl
    run (no chunk) otherwise; a farmed set only by its passing overlap gather
    of the same run and map (CR-7; P5's rule)."""
    farmed = any(h.get('chunk') is not None for h in headers)
    src = dict(farmed=farmed, smoke=smoke, base=base, calibration_smoke=cal_smoke,
               overlap_gather=None)
    blocked = smoke or base or cal_smoke
    if not farmed:
        if gather_path is not None:
            raise UsageError('--overlap-gather is for a farmed set (chunk records) only')
        src['basis'] = ('smoke, base or smoke-calibration run' if blocked else
                        'owl run (not farmed), not a smoke')
        return (not blocked), src
    if gather_path is None:
        src['basis'] = 'farmed set without --overlap-gather: not of record'
        return False, src
    p = Path(gather_path)
    try:
        raw = p.read_bytes()
        g = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise UsageError(f'--overlap-gather {gather_path}: unreadable: {exc}') from exc
    if not isinstance(g, dict) or g.get('record') != 'farm-gather':
        raise UsageError(f'--overlap-gather {gather_path}: not a farm-gather record')
    ov = g.get('overlap') if isinstance(g.get('overlap'), dict) else None
    verd = g.get('verdicts') if isinstance(g.get('verdicts'), dict) else {}
    mans = []
    for fp in chunk_records or []:
        b = Path(fp).read_bytes()
        d = json.loads(b)
        if isinstance(d, dict) and isinstance(d.get('driver'), dict):
            mans.append((_sha256_bytes(b), d))
    want = sorted(str(c.get('manifest_sha256')) for c in g.get('chunks') or [])
    have = sorted(sha for sha, _ in mans)
    bound = bool(mans) and have == want and all(
        d.get('run') == g.get('run') and d.get('map_sha256') == g.get('map_sha256')
        for _, d in mans)
    items = dict(gather_of_record=g.get('of_record') is True,
                 verdict_overlap=verd.get('overlap') is True,
                 overlap_pass=ov is not None and ov.get('pass') is True,
                 bound_to_chunk_records=bound)
    src['overlap_gather'] = dict(path=_scrub(str(p)), sha256=_sha256_bytes(raw), run=g.get('run'),
                                 map_sha256=g.get('map_sha256'),
                                 overlap_chunk=(None if ov is None else ov.get('chunk')),
                                 items=items)
    ok = all(items.values()) and not blocked
    src['basis'] = 'overlap gather' if not blocked else 'smoke or base run (gather not counted)'
    return ok, src


def _ref_id(rid: str, M: int) -> str:
    return re.sub(rf'__N{M}$', f'__N{mfp.P5C_MESH}', rid)


def _sys_facts(a: dict) -> dict:
    return dict(critical_sigma_a=float(a['critical_sigma_a']), k_flow=float(a['k_flow']),
                k_static=float(a['k_static']), delta_rho_circ=float(a['delta_rho_circ']),
                beta_circ=float(a['beta_circ']))


def r0_like(res: dict, cfgs: dict, base_r0: dict, s9_sys: dict, M: int) -> dict:
    """D18.1: per fuel the unweighted beta_circ beside E1 Table I, the
    importance-weighted beta_T + delta_rho_circ beside the measured, TM-2318
    and Prince values, the loss beside the measured and E3 (233U: E3), base
    (P5c's R0) and S9; 'equal by calibration' for the S9 235U loss beside the
    measurement."""
    out = {}
    cal_fuel = res['cfg']['calibration']['fuel']
    for fuel, srcs in res['cfg']['r0_sources'].items():
        bt = float(cfgs[fuel]['cfg']['delayed']['beta_total'])
        b = base_r0.get(f'sys__{fuel}__N{mfp.P5C_MESH}', {}).get('facts')
        s = s9_sys.get(f'sys__{fuel}__N{M}')
        vals = {}
        for tag, facts in (('baseline', b), ('S9', s)):
            if facts is None:
                vals[tag] = None
                continue
            vals[tag] = dict(beta_circ_unweighted=facts['beta_circ'],
                             beta_circ_weighted=bt + facts['delta_rho_circ'],
                             loss=facts['delta_rho_circ'], beta_T=bt)
        rows = []
        for kind, qty in (('unweighted', 'beta_circ_unweighted'),
                          ('weighted', 'beta_circ_weighted'), ('loss', 'loss')):
            for src in srcs[kind]:
                row = dict(kind=kind, id=src['id'], source=src['value'], locator=src['locator'])
                for tag in ('baseline', 'S9'):
                    if vals[tag] is None:
                        row[tag] = None
                        continue
                    m = vals[tag][qty]
                    words = _words_factor(m/src['value'])
                    if (tag == 'S9' and kind == 'loss' and fuel == cal_fuel
                            and src['value'] == res['cfg']['target']['delta_rho_circ']):
                        words = WORD_CALIBRATED
                    row[tag] = dict(model=m, factor=m/src['value'], words=words)
                rows.append(row)
        out[fuel] = dict(values=vals, rows=rows,
                         definition=('unweighted: sum lambda C over production (E1 p. 119); '
                                     'weighted: beta_T + delta_rho_circ; loss: delta_rho_circ = '
                                     '1/k_static - 1/k_flow'))
    return out


def summary_command(args) -> int:
    out = mfc._under_runs(Path(args.output_dir))
    if out.exists():
        raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
    res = load_residence(args.config)
    cr = _criteria(res)
    floors = res['cfg']['floors']
    cfgs = _load_cfgs(res)
    plant = _plant_checked(res)
    cal = load_calibration(args.calibration)
    rec_paths = {}
    for name, opt in (('p5c_summary', args.p5c_summary), ('p6c_summary', args.p6c_summary),
                      ('rc_readings', args.rc_readings),
                      ('pressure_readings', args.pressure_readings)):
        rec_paths[name] = record_path(res, name, opt)
    rec_paths['rc_summary'] = record_path(
        res, 'rc_summary', None if args.rc_readings is None else
        Path(args.rc_readings).parent/'summary.json')
    p5c_run = Path(args.p5c_run)
    rec_paths['p5c_m1_235U_P0'] = record_path(res, 'p5c_m1_235U_P0',
                                              p5c_run/'m1__235U__P0__N4096'/'result.npz')
    rec_paths['p5c_m1_233U_P0'] = record_path(res, 'p5c_m1_233U_P0',
                                              p5c_run/'m1__233U__P0__N4096'/'result.npz')
    rec_paths['p5c_sys_235U'] = record_path(res, 'p5c_sys_235U',
                                            p5c_run/'sys__235U__N4096'/'result.npz')
    rc_run = Path(args.rc_run)
    rec_paths['rc_ker_P5_rT0p5'] = record_path(res, 'rc_ker_P5_rT0p5',
                                               rc_run/'ker__P5__rT0p5__N4096'/'result.npz')
    p5c_sum = json.loads(rec_paths['p5c_summary'][0].read_text(encoding='utf-8'))
    p6c_sum = json.loads(rec_paths['p6c_summary'][0].read_text(encoding='utf-8'))
    rc_read = json.loads(rec_paths['rc_readings'][0].read_text(encoding='utf-8'))
    press = json.loads(rec_paths['pressure_readings'][0].read_text(encoding='utf-8'))
    runs, loaded = mfc._load_runs(args.runs)
    schemas = {r['meta'].get('schema') for r in runs.values()}
    if schemas != {SCHEMA}:
        raise UsageError(f'summary reads {SCHEMA} run records only')
    found, headers = _drivers(args.runs, loaded, args.chunk_records)
    taus = {r['meta'].get('tau_p_repr') for r in runs.values()}
    bases = {bool(r['meta'].get('base')) for r in runs.values()}
    if len(taus) != 1 or len(bases) != 1:
        raise UsageError('the runs mix residences (tau_p) or base and S9 runs')
    base_run = bases.pop()
    tau_run = taus.pop()
    M = max(int(r['meta']['mesh_M']) for r in runs.values())
    smoke = any(bool(r['meta'].get('smoke')) for r in runs.values())
    checks = {}
    curves, e3s, digs = {}, {}, {}
    for fuel, lc in cfgs.items():
        digs[fuel] = [load_digitized(n) for n in lc['cfg']['digitized']]
        curves[fuel] = [c for d in digs[fuel] for c in source_curves(d)]
        e3s[fuel] = [t for d in digs[fuel] for t in e3_source(d)]
    # --- V9 pins (every F7-1 pin read and compared above; the calibration) ----
    v9 = []
    if not base_run and tau_run != repr(cal['tau_p']):
        v9.append('the runs do not take the calibration record tau_p*')
    for rid, r in runs.items():
        cp = (r['meta'].get('pins') or {}).get('calibration') or {}
        if not base_run and cp.get('sha256') != cal['sha256']:
            v9.append(f'{rid}: calibration sha256 differs')
    checks['V9'] = dict(passed=not v9, failures=v9[:20], n_failures=len(v9),
                        files=res['files'],
                        records={k: dict(path=_scrub(str(p)), sha256=s)
                                 for k, (p, s) in rec_paths.items()},
                        calibration=dict(sha256=cal['sha256'], tau_p_repr=repr(cal['tau_p']),
                                         smoke=cal['smoke'], mesh_M=cal['mesh_M']),
                        note=('every F7-1 file and record pin is read and compared before '
                              'any reading (a mismatch exits 2)'))
    # --- V1 pins of the units ------------------------------------------------------
    v1 = []
    for rid, r in sorted(runs.items()):
        m = r['meta']
        u = m['unit']
        fuel = u['fuel']
        pins = m.get('pins') or {}
        want = dict(config_sha256=cfgs[fuel]['sha256'],
                    digitized={d['name']: d['sha256'] for d in digs[fuel]},
                    pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs[fuel]},
                    residence=dict(path=res['path'], sha256=res['sha256']))
        if u.get('plant') is not None:
            want['plant'] = dict(path=plant['path'], sha256=plant['sha256'])
        bad = [k for k, v in want.items() if pins.get(k) != v]
        if bad:
            v1.append(dict(run_id=rid, mismatched=bad))
    h5 = {}
    for h in headers:
        block = h.get('endf_h5')
        if not isinstance(block, dict) or not block:
            v1.append(dict(driver=h.get('source'), mismatched=['endf_h5 missing']))
            continue
        for fu, s in block.items():
            h5.setdefault(fu, set()).add(json.dumps(s, sort_keys=True))
            if (s or {}).get('status') not in H5_ACCEPTED_STATUSES:
                v1.append(dict(driver=h.get('source'), mismatched=[f'endf_h5 {fu}']))
    checks['V1'] = dict(passed=not v1, failures=v1, endf_h5={k: sorted(v) for k, v in h5.items()})
    # --- V2, V3, V4, V6 (P5c's) ----------------------------------------------------
    errors, _excl = mfp._unit_checks(runs, checks)
    v4f, v4flags = [], []
    for rid, r in runs.items():
        if r['meta']['unit']['kind'] != 'ker' or r['arrays'] is None:
            continue
        a = r['arrays']
        ok = 'backward_error' in a and bool(np.all(np.asarray(a['backward_error']) <= cr['V4']))
        if not ok:
            v4f.append(rid)
        if 'V4_pass' in a and bool(a['V4_pass']) != ok:
            v4flags.append(rid)
    checks['V4'].update(passed=not v4f, failures=sorted(v4f), stored_flag_disagreements=v4flags,
                        judged_from='recomputed from the stored backward_error (<= tol)')
    # --- readings (S9) ----------------------------------------------------------------
    readings = readings_glue(runs, curves, e3s, ('m1', 'm2', 'p1', 'p2'))
    # --- CR-4: V5 over m1, m2, p1, p2; V-C5 over the ker pairs -------------------------
    checks['V5'] = mfp._v5_check(runs, readings, M, ('m1', 'p1'), ('m2', 'p2'))
    kers = {rid: r for rid, r in runs.items() if r['meta']['unit']['kind'] == 'ker'
            and r['meta']['unit']['grid'] == 'RC' and r['arrays'] is not None}
    rcin = rc_inputs()
    f_rc = np.asarray(rcin['grid']['f_hz'], dtype=float)
    v5rows, v5fail = [], []
    for rid, r in sorted(kers.items()):
        if int(r['meta']['unit']['n']) != M:
            continue
        half = rid.replace(f'__N{M}', f'__N{M//2}')
        if half not in kers:
            v5fail.append(dict(pair=rid, reason='the M/2 unit is missing'))
            continue
        a = np.abs(np.asarray(r['arrays']['K_rho']))
        b = np.abs(np.asarray(kers[half]['arrays']['K_rho']))
        d = np.abs(a - b)/a
        worst = int(np.argmax(d))
        row = dict(pair=[rid, half], max_rel=float(d.max()), at_f_cps=float(f_rc[worst]),
                   n_over=int((d > cr['VC5_rel']).sum()))
        v5rows.append(row)
        if not (d <= cr['VC5_rel']).all():
            v5fail.append(row)
    checks['V-C5'] = dict(passed=not v5fail and len(v5rows) == 4, tol=cr['VC5_rel'],
                          pairs=v5rows, failures=v5fail)
    checks['CR-4'] = dict(passed=checks['V5']['passed'] and checks['V-C5']['passed'],
                          items=['V5', 'V-C5'])
    # --- CR-1 ------------------------------------------------------------------------
    c1f, c1flags, n_c1 = [], [], 0
    for rid, r in sorted(runs.items()):
        if r['meta']['unit']['kind'] != 'ker' or r['arrays'] is None:
            continue
        a = r['arrays']
        n_c1 += 1
        if 'cr1_Wc' not in a:
            c1f.append(dict(run_id=rid, failed=['CR-1 values missing']))
            continue
        ok, bad = cr1_pass(a, mfc.LOOP_TOTAL_S, cr['CR1_total_rtol'])
        if not ok:
            c1f.append(dict(run_id=rid, failed=bad))
        if bool(a['CR1_pass']) != ok:
            c1flags.append(rid)
    checks['CR-1'] = dict(passed=not c1f and n_c1 > 0, failures=c1f, n_units=n_c1,
                          stored_flag_disagreements=c1flags, total_s=mfc.LOOP_TOTAL_S,
                          total_rtol=cr['CR1_total_rtol'],
                          definition=('Wc, rates flow, tau_L, r_T, omega_T bit for bit equal to '
                                      'the base system (same fuel, n, P5c thermal model); '
                                      'system.u = u_p, loop = tau_Lp exactly; |tau_p + tau_Lp '
                                      '- 25.19| <= 1e-12 x 25.19 s'))
    # --- CR-2a, CR-2b ----------------------------------------------------------------
    target = float(res['cfg']['target']['delta_rho_circ'])
    cf = res['cfg']['calibration']['fuel']
    sysM = runs.get(f'sys__{cf}__N{M}')
    sysH = runs.get(f'sys__{cf}__N{M//2}')
    crec = cal['record']['checks'].get('CR-2a') or {}
    dM = None if sysM is None or sysM['arrays'] is None else float(sysM['arrays']['delta_rho_circ'])
    dH = None if sysH is None or sysH['arrays'] is None else float(sysH['arrays']['delta_rho_circ'])
    c2a = dict(target=target, tol=cr['CR2a_abs'], calibration_value=crec.get('value'),
               run_value=dM, mesh_M=M)
    c2a['passed'] = bool(not base_run and crec.get('value') is not None and dM is not None
                         and abs(crec['value'] - target) <= cr['CR2a_abs']
                         and abs(dM - target) <= cr['CR2a_abs'])
    if base_run:
        c2a['note'] = 'a base run (tau_p = tau_c) is not judged for CR-2'
    checks['CR-2a'] = c2a
    c2b = dict(target=target, tol=cr['CR2b_abs'], mesh_tol=cr['CR2b_mesh_abs'], run_value_M=dM,
               run_value_half=dH)
    c2b['passed'] = bool(not base_run and dM is not None and dH is not None
                         and abs(dH - target) <= cr['CR2b_abs']
                         and abs(dM - dH) <= cr['CR2b_mesh_abs'])
    if dM is not None and dH is not None:
        c2b.update(abs_diff_half=abs(dH - target), mesh_diff=abs(dM - dH))
    checks['CR-2b'] = c2b
    # --- CR-3 PK reduction (D16) -------------------------------------------------------
    pk_out = {}
    Lam = float(res['cfg']['pk']['generation_time_s'])
    lo3, hi3 = cr['CR3_range_rad_s']
    for fuel in ('235U', '233U'):
        rid = f'm1__{fuel}__P0__N{M}'
        r9 = runs.get(rid)
        refp = p5c_run/f'm1__{fuel}__P0__N4096'/'result.npz'
        with np.load(refp, allow_pickle=False) as z:
            ref = {k: z[k] for k in z.files}
        if r9 is None or r9['arrays'] is None:
            pk_out[fuel] = dict(passed=False, reason=f'{rid} missing')
            continue
        a = r9['arrays']
        dm = mfc.derived_model(cfgs[fuel]['cfg'])
        lam_fuel = Lam if fuel == '235U' else float(dm['generation_time_s'])
        sel = np.asarray(a['is_base'], dtype=bool)
        sel_ref = np.asarray(ref['is_base'], dtype=bool)
        w = np.asarray(a['omega'])[sel]
        w_ref = np.asarray(ref['omega'])[sel_ref]
        # owner ruling 2026-12-01 (P7b, "Grid within 1e-15"): per point |w - w_ref| <=
        # CR7_omega_rel x |w_ref| (CR-7's omega rule); original rule: bitwise equal grids
        grid_tol = cr['CR7_omega_rel']
        grid_rel = (np.abs(w - w_ref)/np.abs(w_ref) if w.shape == w_ref.shape
                    and w.size else None)
        grid_max = None if grid_rel is None else float(grid_rel.max())
        same_grid = bool(grid_rel is not None and np.all(grid_rel <= grid_tol))
        grid_rec = dict(rule='per point |omega_S9 - omega_base| <= tol x |omega_base|',
                        tol=grid_tol, max_rel_diff=grid_max,
                        n_points_differ=(None if grid_rel is None
                                         else int(np.count_nonzero(w != w_ref))))
        g9 = np.asarray(a['K_rho'])[sel]
        g0 = np.asarray(ref['K_rho'])[sel_ref]
        tau_p = float(tau_run)
        kw = dict(beta=dm['beta'], lam=dm['decay_constants_per_s'], Lambda=lam_fuel,
                  L=dm['length_cm'], tau_c=dm['core_transit_s'], tau_L=dm['loop_time_s'])
        p9 = pk_transfer(w, tau=tau_p, **kw)
        p0 = pk_transfer(w, tau=dm['core_transit_s'], **kw)
        if g9.shape != g0.shape or not same_grid:
            pk_out[fuel] = dict(passed=False, reason='the S9 and base grids differ',
                                grid=grid_rec)
            continue
        r = np.abs(g9/g0)/np.abs(p9['G']/p0['G'])
        dph = np.degrees(np.angle((g9/g0)/(p9['G']/p0['G'])))
        dev = np.abs(r - 1.0)
        rng = bool(w.size == cr['CR3_points'] and w.min() <= lo3 and w.max() >= hi3)
        pk_out[fuel] = dict(
            passed=bool(rng and np.all(dev <= cr['CR3_rel'])), max_dev=float(dev.max()),
            at_omega=float(w[int(np.argmax(dev))]), n_points=int(w.size),
            omega_range=[float(w.min()), float(w.max())], range_ok=rng,
            ratio_min=float(r.min()), ratio_max=float(r.max()),
            modulus_ratio_min=float(np.abs(g9/g0).min()),
            modulus_ratio_max=float(np.abs(g9/g0).max()),
            phase_diff_deg_max=float(np.abs(dph).max()), Lambda_s=lam_fuel,
            beta_circ_pk_base=p0['beta_circ_pk'], beta_circ_pk_s9=p9['beta_circ_pk'],
            f_pk_base=p0['f'].tolist(), f_pk_s9=p9['f'].tolist(), grid=grid_rec,
            reference=dict(path=_scrub(str(refp)), sha256=_sha256_file(refp)))
    checks['CR-3'] = dict(passed=bool(pk_out.get('235U', {}).get('passed') and not base_run),
                          tol=cr['CR3_rel'], range_rad_s=[lo3, hi3], points=cr['CR3_points'],
                          judged_fuel='235U', fuels=pk_out,
                          definition=('r_pk = |G0_S9/G0_base| / |G_PK(tau_p*)/G_PK(tau_c)| at '
                                      'the 401 G1 base points of m1__<fuel>__P0 (D16); 233U '
                                      'reported'))
    # --- V-C3, V-C4, V-C6, V-C8 (the ker units) ---------------------------------------
    vc3 = {rid: float(r['arrays']['rho_A_rel_diff']) for rid, r in runs.items()
           if r['meta']['unit']['kind'] == 'sys' and r['meta']['unit']['fuel'] == RC_FUEL
           and r['arrays'] is not None}
    checks['V-C3'] = dict(passed=len(vc3) == 2 and all(v <= cr['VC3'] for v in vc3.values()),
                          tol=cr['VC3'], values=vc3)
    vc4 = {rid: dict(
        backward_error_max=float(np.max(r['arrays']['backward_error'])),
        thermal_backward_error_max=float(np.max(r['arrays']['thermal_backward_error'])))
        for rid, r in kers.items()}
    checks['V-C4'] = dict(passed=len(vc4) == 8 and all(
        v['backward_error_max'] <= cr['VC4'] and v['thermal_backward_error_max'] <= cr['VC4']
        for v in vc4.values()), tol=cr['VC4'], values=vc4)
    v6M = runs.get(f'v6__{RC_FUEL}__N{M}')
    a6 = None if v6M is None else v6M['arrays']
    unav9 = rc_unavailable(a6, f_rc, prefix='rc_', tol=cr['VC6'], frm=cr['VC6_from_rad_s'])
    if a6 is None or 'rc_rel_err' not in a6:
        checks['V-C6'] = dict(passed=False, reason=f'v6__{RC_FUEL}__N{M} without the rc_ arrays: '
                                                   'every RC frequency unavailable')
    else:
        failed = np.asarray(a6['rc_VC6_failed'], dtype=bool)
        checks['V-C6'] = dict(passed=bool(not failed.any()), tol=cr['VC6'],
                              judged_from_rad_s=cr['VC6_from_rad_s'],
                              worst_judged=float(np.nanmax(np.where(
                                  np.asarray(a6['rc_judged'], bool)
                                  & ~np.asarray(a6['rc_refused'], bool),
                                  np.asarray(a6['rc_rel_err']), np.nan))),
                              failed_f_cps=[float(x) for x in f_rc[failed]],
                              unavailable_f_cps=[float(x) for x in f_rc[unav9]])
    dm235 = mfc.derived_model(cfgs[RC_FUEL]['cfg'])
    rc9 = rc_readings(rc_runs_from_s9(kers), M, unav9, rcin, u_cm_s=dm235['u_cm_s'],
                      L_cm=dm235['length_cm'])
    checks['V-C8'] = dict(passed=bool(rc9['VC8']) and all(v['rel'] <= cr['VC8']
                                                         for v in rc9['VC8']),
                          tol=cr['VC8'], worst=max((v['rel'] for v in rc9['VC8']), default=None),
                          n=len(rc9['VC8']), salt_speed_cm_s=dm235['u_cm_s'])
    # --- V7 completeness ------------------------------------------------------------------
    v7 = []
    for rid, r in runs.items():
        m = r['meta']
        u = m['unit']
        miss = [k for k in ('case_sha256', 'pins', 'commit', 'tree', 'script_sha256')
                if m.get(k) in (None, '', {})]
        drv = found.get(rid)
        if drv is None:
            miss.append('driver record')
        else:
            entry, head = drv
            for k in ('commit', 'script_sha256'):
                if head.get(k) != m.get(k):
                    miss.append(f'driver {k} differs from the manifest')
            if u['kind'] in ('sys', 'ker') and not (entry.get('record') or {}).get('derived'):
                miss.append('derived')
        if u['kind'] == 'ker':
            need = ['omega_T', 'thermal_above_omega_res', 'K_rho', 'cr1_Wc', 'CR1_pass']
            if u.get('plant') is not None:
                need += ['H_T', 'V8_pass']
            miss += [k for k in need if k not in (r['arrays'] or {})]
        if miss:
            v7.append(dict(run_id=rid, missing=miss))
    if not headers:
        v7.append(dict(run_id=None, missing=['driver record']))
    for h in headers:
        miss = [k for k in ('host_label', 'environment', 'commit') if not h.get(k)]
        if h.get('host_label') and not mfp._label_ok(h['host_label']):
            miss.append('host_label rule')
        if miss:
            v7.append(dict(driver=h.get('source'), missing=miss))
    cbf = {fu: [c for n in lc['cfg']['digitized'] for c in source_curves(load_digitized(n))]
           for fu, lc in cfgs.items()}
    planned = {u.run_id for u in plan_s9(cfgs, cbf, M)}
    missing = sorted(planned - set(runs))
    extra = sorted(set(runs) - planned)
    chunk_probs = mfp._chunk_set_failures(headers, len(planned))
    if chunk_probs:
        v7.append(dict(run_id=None, missing=chunk_probs))
    checks['V7'] = dict(passed=not v7 and not errors and not missing, failures=v7,
                        errors=sorted(errors), missing_run_ids=missing, unplanned_run_ids=extra,
                        n_planned=len(planned))
    # --- V8 the plant ---------------------------------------------------------------------
    v8, v8flags, n8 = [], [], 0
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['kind'] != 'ker' or u.get('plant') is None or r['arrays'] is None:
            continue
        a = r['arrays']
        n8 += 1
        H = complex(a['H_T0'])
        items = dict(primary_sum=float(a['V8_primary_sum_rel']) <= mfp.V8_SUM_RTOL,
                     secondary_sum=float(a['V8_secondary_sum_rel']) <= mfp.V8_SUM_RTOL,
                     imag=abs(H.imag) <= mfp.V8_IMAG_TOL, range=bool(0.0 <= H.real < 1.0),
                     balance=float(a['V8_balance_rel']) <= mfp.V8_BALANCE_RTOL)
        ok = all(items.values())
        if bool(a['V8_pass']) != ok:
            v8flags.append(rid)
        if not ok:
            v8.append(dict(run_id=rid, failed=sorted(k for k, v in items.items() if not v)))
    checks['V8'] = dict(passed=not v8, failures=v8, n_runs=n8, stored_flag_disagreements=v8flags)
    # --- CR-5 -----------------------------------------------------------------------------
    cr5_items = ('V1', 'V2', 'V3', 'V4', 'V6', 'V7', 'V8', 'V-C3', 'V-C4', 'V-C6', 'V-C8', 'V9')
    checks['CR-5'] = dict(passed=all(checks[k]['passed'] for k in cr5_items), items=cr5_items)
    # --- CR-6 the reading glue on the P5c and RC records --------------------------------------
    p5c_runs, _ = mfc._load_runs([str(p5c_run)])
    p5c_read = readings_glue(p5c_runs, curves, e3s, ('m1', 'm2'))
    diff6 = []
    ids6 = sorted(rid for rid, r in p5c_runs.items() if r['meta']['unit']['kind'] == 'ker'
                  and r['meta']['unit']['series'] in ('m1', 'm2'))
    for rid in ids6:
        if _canon(p5c_read.get(rid)) != _canon(p5c_sum['readings'].get(rid)):
            diff6.append(rid)
    R = _replication()
    rc_runs = R._rc_load_runs(rc_run)
    v6rc = rc_runs.get('v6__N4096')
    unav_rc = rc_unavailable(None if v6rc is None else v6rc['arrays'], f_rc, prefix='',
                             tol=R.VC6_TOL, frm=R.VC6_FROM)
    rc_base = rc_readings(rc_runs, R.RC_MESH, unav_rc, rcin, u_cm_s=dm235['u_cm_s'],
                          L_cm=dm235['length_cm'])
    rc_diff = [k for k in ('R1', 'R2', 'R3', 'R5')
               if _canon_rc(rc_base['readings'][k]) != _canon_rc(rc_read['readings'][k])]
    w_rec = R._collect_words(rc_read['readings'])
    w_new = R._collect_words(json.loads(_canon_rc(dict(rc_read['readings'],
                                                       **rc_base['readings']))))
    words_same = _canon_rc(w_new) == _canon_rc(w_rec)
    checks['CR-6'] = dict(passed=not diff6 and len(ids6) > 0 and not rc_diff and words_same,
                          p5c=dict(n_ids=len(ids6), differing=diff6),
                          rc=dict(items=['R1', 'R2', 'R3', 'R5'], differing=rc_diff,
                                  words_identical=words_same,
                                  unavailable_f_cps=[float(x) for x in f_rc[unav_rc]]),
                          definition=('canonical JSON (sorted keys) of every m1, m2 reading of '
                                      'p5c-run-M4096 equal to the P5c summary; R1, R2, R3, R5 of '
                                      'rc-model-M4096 equal to RC readings.json'))
    # --- readings (D18; reported) -----------------------------------------------------------
    s9_sys = {rid: _sys_facts(r['arrays']) for rid, r in runs.items()
              if r['meta']['unit']['kind'] == 'sys' and r['arrays'] is not None}
    r0 = r0_like(res, cfgs, p5c_sum.get('r0', {}), s9_sys, M)
    # D18.2 residence facts
    resid = {}
    sysr = runs.get(f'sys__{cf}__N{M}')
    if sysr is not None and sysr['arrays'] is not None:
        a = sysr['arrays']
        dmc = mfc.derived_model(cfgs[cf]['cfg'])
        bt = float(cfgs[cf]['cfg']['delayed']['beta_total'])
        resid = dict(tau_p_s=float(a['tau_p_s']), tau_Lp_s=float(a['tau_Lp_s']),
                     u_p_cm_s=float(a['u_p_cm_s']), tau_c_s=dmc['core_transit_s'],
                     tau_L_s=dmc['loop_time_s'],
                     beta_circ_pk_tau_c=pk_out.get(cf, {}).get('beta_circ_pk_base'),
                     beta_circ_pk_tau_p=pk_out.get(cf, {}).get('beta_circ_pk_s9'),
                     families=dict(
                         beta=a['fam_beta'].tolist(), decay_per_s=a['fam_decay_per_s'].tolist(),
                         f_s9=a['fam_f'].tolist(), f_base=a['fam_f_base'].tolist(),
                         loss_s9=a['fam_loss'].tolist(), loss_base=a['fam_loss_base'].tolist()),
                     sum_beta_f_s9=float(np.sum(a['fam_beta']*a['fam_f'])),
                     sum_beta_f_base=float(np.sum(a['fam_beta_base']*a['fam_f_base'])),
                     beta_T_plus_loss_s9=bt + float(a['delta_rho_circ']),
                     note=('per family alone at the full system critical sigma_a; the sum over '
                           'families is not additive in k, so it is set beside beta_T + '
                           'delta_rho_circ'))
    # D18.3 change rows
    changes, counts = {}, {}
    for rid in sorted(readings):
        u = runs[rid]['meta']['unit']
        if u['mesh_role'] != 'M':
            continue
        plant_u = u.get('plant') is not None
        ref_sum = p6c_sum if plant_u else p5c_sum
        refid = _ref_id(rid, M)
        B = ref_sum.get('readings', {}).get(refid)
        changes[rid] = dict(reference=('P6c' if plant_u else 'P5c'), reference_run=refid,
                            series=u['series'], fuel=u['fuel'], power_MW=u['power_MW'],
                            r_T=u['r_T'], plant=u.get('plant'),
                            rows=change_rows(reading_values(_jsonable(readings[rid]), u['grid']),
                                             reading_values(B, u['grid']), floors))
        counts[rid] = dict(S9=consistent_counts(_jsonable(readings[rid]), u['grid']),
                           baseline=consistent_counts(B, u['grid']))
    largest = {}
    for ser in sorted({c['series'] for c in changes.values()}):
        sel = [(rid, row) for rid, c in changes.items() if c['series'] == ser
               for row in c['rows'] if 'change' in row]
        per = {}
        for cls in ('gain_band', 'phase_band', 'omega_pk', 'dip_frequency', 'dip_ratio', 'T_pk',
                    'T_d'):
            cand = [(abs(row['change']), rid, row) for rid, row in sel if row['kind'] == cls]
            if not cand:
                per[cls] = None
                continue
            mag, rid, row = max(cand, key=lambda t: t[0])
            per[cls] = dict(abs_change=mag, run_id=rid, key=row['key'], unit=row['unit'],
                            phrase=row['phrase'],
                            n_above=sum(1 for _, _, r_ in cand if r_['phrase'] == PHRASE_ABOVE),
                            n_formed=len(cand))
        tot = {}
        for rid, c in counts.items():
            if changes[rid]['series'] != ser:
                continue
            for tag in ('S9', 'baseline'):
                for k, v in c[tag].items():
                    tot.setdefault(tag, {})
                    tot[tag][k] = tot[tag].get(k, 0) + v
        largest[ser] = dict(largest=per, consistent_counts=tot)
    # D18.4 headline readings
    s9r = {rid: _jsonable(v) for rid, v in readings.items()}

    def rid_at(series, fuel, P, rT=None, plant_u=False):
        if plant_u:
            return f'{series}__{fuel}__P{_num_text(P)}__N{M}'
        return f'{series}__{fuel}__P{_num_text(P)}{mfc._rt_text(rT)}__N{M}'
    fig13 = {}
    for tag, rid in ([(f'rT{_rt_id(r)}', rid_at('m1', '235U', 8.0, r)) for r in (0.0, 0.5, 1.0)]
                     + [('plant', rid_at('p1', '235U', 8.0, plant_u=True))]):
        ref = (p6c_sum if tag == 'plant' else p5c_sum)['readings'].get(_ref_id(rid, M))
        fig13[tag] = {b: dict(S9=_band_g(s9r.get(rid), 'e2_fig13/gain/cabs', b),
                              baseline=_band_g(ref, 'e2_fig13/gain/cabs', b))
                      for b in ('B1', 'B2', 'B3', 'B4')}
    tpk = {}
    for rid, R2_ in sorted(s9r.items()):
        u = runs[rid]['meta']['unit']
        if u['grid'] != 'G2' or u['mesh_role'] != 'M' or not (
                HEADLINE_POWERS_MW[0] <= u['power_MW'] <= HEADLINE_POWERS_MW[1]):
            continue
        ref = (p6c_sum if u.get('plant') else p5c_sum)['readings'].get(_ref_id(rid, M))
        rows = []
        for c in R2_['comparisons']:
            if c['variant'] != 'unambiguous':
                continue
            bc = next((x for x in (ref or {}).get('comparisons', [])
                       if x['key'] == c['key'] and x['variant'] == c['variant']), None)
            rows.append(dict(key=c['key'], S9=(c.get('T_pk') or {}).get('factor'),
                             baseline=(None if bc is None else
                                       (bc.get('T_pk') or {}).get('factor'))))
        tpk[rid] = rows
    e1z = {}
    zr = s9r.get(rid_at('m1', '235U', 0.0))
    zb = p5c_sum['readings'].get(f'm1__235U__P0__N{mfp.P5C_MESH}')
    for b in ('B1', 'B2', 'B3', 'B4'):
        e1z[b] = dict(S9=_band_g(zr, 'e1_fig08/gain/zero_power', b),
                      baseline=_band_g(zb, 'e1_fig08/gain/zero_power', b))
    headline = dict(e2_fig13_cabs_8MW=fig13, T_pk_ratio_3_to_7MW=tpk,
                    e1_fig08_zero_power=e1z,
                    note='g = model/measured band medians (unambiguous view); T_pk factor = '
                         'model/source')
    # D18.5 void level c at S9
    R1v = rc9['readings']
    vm1 = R1v['R2']['V_M1_vol_pct']
    q1c = press['readings']['Q1']['Q1c']
    fq = float(Fraction(q1c['exact'])/Fraction(repr(R.RC_P0_PSIA)))
    scaled = {rt: (None if vm1.get(rt) is None else vm1[rt]*fq) for rt in ('0', '0p5', '1')}
    w_q = R._bracket_word([scaled[rt] for rt in ('0', '0p5', '1')])
    V_A1 = press['readings']['Q4']['by_pressure']['P_bowl']['V_A1_vol_pct']
    m_base = press['readings']['Q4']['model_form_factor_m']
    m_s9 = {rt: (None if vm1.get(rt) is None or isinstance(V_A1, dict) else V_A1/vm1[rt])
            for rt in ('0', '0p5', '1')}
    P = _pressure()
    s9_4096 = {_ref_id(rid, M): v for rid, v in s9r.items()
               if runs[rid]['meta']['unit']['mesh_role'] == 'M'}
    try:
        q5 = P.q5({'p5c_summary': {'readings': s9_4096}, 'p6c_summary': {'readings': s9_4096}},
                  vm1)
    except Exception as exc:   # a unit missing: reported, not judged
        q5 = dict(status='unavailable', reason=_scrub(str(exc)))
    void = dict(R1=R1v['R1'], R2=R1v['R2'], R3=R1v['R3'], R5=R1v['R5'], VC7=rc9['VC7'],
                V_M1_at_Q1c=dict(P_psia=q1c['psia'], P_exact=q1c['exact'], factor=fq,
                                 V_M1_vol_pct=scaled, words=w_q['words'], x=w_q['x']),
                m=dict(S9=m_s9, baseline=m_base, V_A1_vol_pct=V_A1,
                       V_A1_source='pressure-run readings Q4.by_pressure.P_bowl (read, not '
                                   'recomputed)', definition='m = V_A1/V_M1(r_T)'),
                Q5=q5, salt_speed_cm_s=dm235['u_cm_s'],
                unavailable_f_cps=[float(x) for x in f_rc[unav9]],
                baseline=dict(R2_V_M1=rc_read['readings']['R2']['V_M1_vol_pct'],
                              R2_words=rc_read['readings']['R2']['words']))
    # D18.6 model-free b
    bf13 = b_fig13(curves['235U'])
    bf3a = b_fig3a(rcin)
    # D18.7 shares
    sh = {}
    for tag in fig13:
        for band in ('B3', 'B4'):
            sh[f'e2_fig13_{band}_{tag}'] = shares(fig13[tag][band]['baseline'],
                                                  fig13[tag][band]['S9'],
                                                  bf13['bands'][band]['b_med'])
    for rt in ('0', '0p5', '1'):
        sh[f'fig3a_B4_rT{rt}'] = shares(_fig3a_band_g(rc_read['readings']['R3'], rt, 'B4'),
                                        _fig3a_band_g(R1v['R3'], rt, 'B4'),
                                        bf3a['bands']['B4']['b_med'])
        sh[f'fig3a_fundamental_m_rT{rt}'] = shares(m_base.get(rt), m_s9.get(rt),
                                                   bf3a['fundamental'].get('b'))
    # D18.8 residuals
    resids = dict(
        e2_fig13_B2={tag: dict(g9=fig13[tag]['B2']['S9'], b=bf13['bands']['B2']['b_med'],
                               g9_over_b=(None if fig13[tag]['B2']['S9'] is None
                                          or bf13['bands']['B2']['b_med'] is None else
                                          fig13[tag]['B2']['S9']/bf13['bands']['B2']['b_med']))
                     for tag in fig13},
        loop_window=dict(
            window_rad_s=list(LOOP_WINDOW_RAD_S),
            e2_fig13={tag: dict(S9=_loop_window(s9r.get(rid), 'e2_fig13/gain/cabs'),
                                baseline=_loop_window((p6c_sum if tag == 'plant' else p5c_sum)
                                                      ['readings'].get(_ref_id(rid, M)),
                                                      'e2_fig13/gain/cabs'))
                      for tag, rid in ([(f'rT{_rt_id(r)}', rid_at('m1', '235U', 8.0, r))
                                        for r in (0.0, 0.5, 1.0)]
                                       + [('plant', rid_at('p1', '235U', 8.0, plant_u=True))])},
            fig3a={rt: dict(S9=_loop_window_fig3a(R1v['R3'], rt),
                            baseline=_loop_window_fig3a(rc_read['readings']['R3'], rt))
                   for rt in ('0', '0p5', '1')}),
        r3_dip={tag: dict(S9=(s9r.get(rid) or {}).get('r3', {}).get('e2_fig13/gain/theory'),
                          baseline=((p6c_sum if tag == 'plant' else p5c_sum)['readings'].get(
                              _ref_id(rid, M)) or {}).get('r3', {}).get('e2_fig13/gain/theory'))
                for tag, rid in ([(f'rT{_rt_id(r)}', rid_at('m1', '235U', 8.0, r))
                                  for r in (0.0, 0.5, 1.0)]
                                 + [('plant', rid_at('p1', '235U', 8.0, plant_u=True))])},
        e1_fig08_zero_power_B3=e1z['B3'], T_pk_3_to_7MW=tpk,
        per_family=resid.get('families'))
    # --- verdict ------------------------------------------------------------------------------
    judged = ('CR-1', 'CR-2a', 'CR-2b', 'CR-3', 'CR-4', 'CR-5', 'CR-6')
    passed = all(checks[k]['passed'] for k in judged)
    of_record, of_src = _of_record(smoke, base_run, cal['smoke'], headers, args.chunk_records,
                                   args.overlap_gather)
    checks['CR-7'] = dict(passed=bool(of_record) if of_src['farmed'] else None,
                          judged=of_src['farmed'], source=of_src,
                          note='judged for a farmed run only (its overlap gather)')
    if of_src['farmed']:
        passed = passed and bool(of_record)
    summary = dict(record='p7-residence-summary', schema=SCHEMA, sensitivity=SENSITIVITY,
                   owner_label=res['cfg']['owner_label'],
                   script_sha256=_sha256_file(Path(__file__).resolve()),
                   compare_script_sha256=_sha256_file(Path(mfc.__file__).resolve()),
                   plant_script_sha256=_sha256_file(Path(mfp.__file__).resolve()),
                   residence=dict(path=res['path'], sha256=res['sha256']),
                   calibration=dict(sha256=cal['sha256'], tau_p_repr=repr(cal['tau_p']),
                                    smoke=cal['smoke'], mesh_M=cal['mesh_M']),
                   tau_p_repr=tau_run, base=base_run,
                   commits=sorted({r['meta']['commit'] for r in runs.values()}),
                   tree_dirty=sorted({bool(r['meta']['tree_dirty']) for r in runs.values()}),
                   smoke=smoke, of_record=of_record, of_record_source=of_src, mesh_M=M,
                   host_labels=sorted({str(h.get('host_label')) for h in headers}),
                   blas_kernels=sorted({str(h.get('blas_kernel')) for h in headers}),
                   gateway=[dict(source=h.get('source'), chunk=h.get('chunk'),
                                 worker=h.get('gateway_worker'),
                                 kernel_probed=h.get('gateway_kernel_probed'),
                                 env_h8=h.get('gateway_env_h8')) for h in headers],
                   checks=checks, judged=list(judged), passed=passed,
                   readings=dict(R0=r0, residence=resid, changes=changes,
                                 largest_change=largest, headline=headline, void_level_c=void,
                                 b=dict(e2_fig13=bf13, tm2318_fig03a=bf3a), shares=sh,
                                 residuals=resids),
                   unit_readings=readings, floors=floors,
                   phrases=[PHRASE_BELOW, PHRASE_ABOVE, NOT_FORMED, WORD_CALIBRATED],
                   expectations=EXPECTATIONS, n_runs=len(runs),
                   reported_not_judged=('the readings of D18 are reported; CR-1 to CR-6 (and '
                                        'CR-7 for a farmed run) are judged; no verdict on the '
                                        'MSRE'))
    out.mkdir(parents=True)
    raw = (json.dumps(_jsonify(summary), indent=1, sort_keys=True, default=float) + '\n').encode()
    (out/'summary.json').write_bytes(raw)
    man = dict(schema=SCHEMA, record='p7-residence-summary-manifest', passed=passed,
               of_record=of_record, artifacts={'summary.json': _sha256_bytes(raw)},
               created_utc=_now())
    (out/'manifest.json').write_text(json.dumps(man, indent=1, sort_keys=True) + '\n',
                                     encoding='utf-8')
    for name in judged + ('CR-7',):
        c = checks[name]
        print(f'{name} {"n/a" if c["passed"] is None else ("pass" if c["passed"] else "FAIL")}',
              flush=True)
    return 0 if passed else 1


# ===========================================================================
# CLI
# ===========================================================================
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_feedback_residence.py',
        description='MSRE comparison with the circulating delayed fraction calibrated to the '
                    'measured loss, sensitivity S9 (card TASK-20261027-03 P7). Exit 0 every '
                    'judged item passes, 1 one fails (record written), 2 invalid input, a pin '
                    'mismatch, a refusal or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    cal = sub.add_parser('calibrate', help='calibrate tau_p* to the measured loss (D15)')
    cal.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    cal.add_argument('--host-label', required=True, metavar='TEXT',
                     help="host description (never its host name; the literal 'owl' accepted)")
    cal.add_argument('--config', default=None, metavar='FILE',
                     help=f'the residence config (format {CONFIG_FORMAT}; default '
                          f'{SHIPPED_CONFIG})')
    cal.add_argument('--cells', type=int, default=None,
                     help='smoke calibration at M = N cells (never of record)')
    run = sub.add_parser('run', help='run the D17 plan (or --only a subset, or one --chunk)')
    run.add_argument('--calibration', default=None, metavar='DIR',
                     help='the calibration record directory (calibration.json, manifest.json)')
    run.add_argument('--base', action='store_true',
                     help='the same plan at tau_p = tau_c (no calibration; never of record; '
                          'CR-0c)')
    run.add_argument('--config', default=None, metavar='FILE', help='the residence config')
    run.add_argument('--output-dir', required=True,
                     help='fresh directory under 00runs/ (chunk mode: the gateway {out})')
    run.add_argument('--host-label', default=None, metavar='TEXT',
                     help="host description (never its host name; the literal 'owl' accepted)")
    run.add_argument('--jobs', type=int, default=None, help='processes (default 1)')
    run.add_argument('--only', default=None, help='run only ids matching this glob')
    run.add_argument('--cells', type=int, default=None,
                     help='smoke run at M = N cells (never of record)')
    run.add_argument('--chunk', default=None, metavar='i/N',
                     help='gateway chunk mode: the i-th of N contiguous blocks of the plan; '
                          'NOISEDT_GW_PROCS processes, NOISEDT_GW_THREADS = 1, host label '
                          'NOISEDT_GW_WORKER_LABEL, tree NOISEDT_GW_TREE; no --jobs, '
                          '--host-label or --only; writes chunk-driver.json')
    sm = sub.add_parser('summary', help='judge CR-1 to CR-6 (CR-7) and report the readings')
    sm.add_argument('--runs', nargs='+', required=True, help='run directories')
    sm.add_argument('--calibration', required=True, metavar='DIR',
                    help='the calibration record directory')
    sm.add_argument('--p5c-run', required=True, metavar='DIR',
                    help='the P5c run directory of record (p5c-run-M4096; CR-3, CR-6)')
    sm.add_argument('--rc-run', required=True, metavar='DIR',
                    help='the RC model run directory of record (rc-model-M4096; CR-6)')
    sm.add_argument('--p5c-summary', default=None, metavar='FILE',
                    help='P5c summary.json (default the F7-1 path; pinned)')
    sm.add_argument('--p6c-summary', default=None, metavar='FILE',
                    help='P6c run 2 summary.json (default the F7-1 path; pinned)')
    sm.add_argument('--rc-readings', default=None, metavar='FILE',
                    help='RC readings.json (default the F7-1 path; pinned)')
    sm.add_argument('--pressure-readings', default=None, metavar='FILE',
                    help='pressure-run readings.json (default the F7-1 path; pinned)')
    sm.add_argument('--config', default=None, metavar='FILE', help='the residence config')
    sm.add_argument('--chunk-records', nargs='*', default=None, metavar='FILE',
                    help='gateway chunk-manifest.json (or chunk-driver.json) files of a farmed run')
    sm.add_argument('--overlap-gather', default=None, metavar='FILE',
                    help="the farmed run's overlap gather.json; a farmed set is of record only "
                         'by its passing overlap (CR-7)')
    sm.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    ts = sub.add_parser('tolerance-spec', help="write CR-7's overlap tolerance spec")
    ts.add_argument('--out', required=True, help='fresh file under 00runs/')
    ts.add_argument('--config', default=None, metavar='FILE', help='the residence config')
    args = parser.parse_args(argv)
    try:
        if args.command == 'calibrate':
            return calibrate_command(args)
        if args.command == 'run':
            return run_command(args)
        if args.command == 'summary':
            return summary_command(args)
        return tolerance_command(args)
    except UsageError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
