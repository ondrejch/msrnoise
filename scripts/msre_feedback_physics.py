#!/usr/bin/env python3
"""The MSRE comparison rerun with the at-power state and decay heat (card
TASK-20261111-01, phase P5; reported, not judged).

This script carries the P5 run. It imports ``scripts/msre_feedback_compare.py``
(P5c; pinned by sha256 elsewhere) and ``scripts/msre_feedback_plant.py`` (P6c)
unchanged and uses everything they define as is: the 1-D MSRE model, the
configs, the digitized sources, the units ``sys`` and ``v6``, the G1 grids,
the input (the uniform absolute absorption mode, group 0, 1/cm, amplitude 1),
the reading functions R1-R5, the plant (variant ``primary``) and its V8.

``configs/feedback/msre_physics.yaml`` (format ``msrnoise-msre-physics/1``)
fixes the sets (card P5 "Sets"; each value checked against the card):

* ``a1`` the self-consistent at-power state (``at_power.solve``, control
  'k', zero inlet offset) and the kernel about it (``at_power.kernel``);
  r_T 0 and 0.5;
* ``d1`` the 37 chain families of ``decay_heat_u235.yaml`` /
  ``_u233.yaml`` fixed in place, on the D5 medium (``feedback.kernel``);
  r_T 0, 0.5, 1;
* ``d2`` the same families carried by the salt (the system's return
  fraction); r_T 0, 0.5, 1;
* ``d3a``-``d3c`` E1's one fixed family in its three readings, (f, lambda)
  = (0.066, 0.0053 /s), (0.0053, 0.066 /s), (0.0564, 0.0053 /s); r_T 0, 0.5,
  1;
* ``b1`` ``a1`` with the ``d2`` families; r_T 0 and 0.5;

each at 1, 5 and 8 MW for both fuels at M = 4096 and M/2, and each also with
E1's plant return in place of r_T (P6c's thermal model, ``__plant`` run
ids; for a1 and b1 the core inlet held at the reference temperature at each
power through at_power's inlet_offset_K, the plant's H_T(omega) in the
dynamics only, the implied sink temperature T_s with T_in = T_s + H_T(0)
(T_out - T_s) recorded; owner ruling 2026-11-17); per fuel and mesh the units ``sys`` and ``v6`` (V2, V3, V6). 320 units.

The compared transfer is K_rho = power/rho_A. On the D5 medium (d sets)
rho_A is P5c's (central differences of k_FV of the uniform system). About an
at-power state (a1, b1; owner ruling 2026-11-17) rho_A is the central
difference about the state: k(d) the FV lambda mode of the state's per-cell
sigma_a + d (group 0) and per-cell nu_sigma_f (temperatures held),
rho_A = k0 (1/k(-d) - 1/k(+d))/(2 d), d = 1.0e-4 x the reference sigma_a;
P5c's rho_A and K_rho_p5c = power/rho_A_p5c are recorded beside it.

``run`` writes per unit ``<run_id>/result.npz`` and an identity-only
``manifest.json`` (as P6c: no computed value, time or host); the record
bodies, the ENDF h5 status, the host label and the environment go into the
driver record (``driver-<UTC>-<pid>.json``, or ``chunk-driver.json`` with
``--chunk i/N``, the gateway driver convention P2b.1). ``tolerance-spec
--out FILE`` writes the owl-overlap tolerance spec (P6c run 2's rule set:
omega rel 1e-15, every continuous value rel 1e-7, backward errors and
diagnostics reported, flags and booleans equal).

``summary --runs DIR... --p5c-summary DIR --p6c-summary DIR
[--chunk-records FILE... --overlap-gather FILE] --output-dir DIR`` judges
(validity only; V4, V8 and V10 recomputed from the stored values, the
units' stored flags compared and their disagreements listed) P5c's
V1-V7 with its thresholds (V5 over every set's (M, M/2) pair), V8 (P6c's
plant DC checks, plant units), V10 (every at-power state converged with a
last change <= 1e-10 K; every decay-heat balance |c + l + d - 1| <= 1e-12,
from the kernel's record['decay_heat']['steady']; every plant state with
|T_in| <= 1e-12 K) and V11 (the P5c and P6c
summaries have the sha256 of record), and reports, for every P5c reading
(gain and phase band medians, omega_pk, dip frequency and ratio, T_pk of the
G1 peak) the set's value at mesh M beside P5c's (m1 at N4096, same fuel,
power and r_T) or P6c's (p1 at N4096, plant runs), the change in decade or
degrees and the phrase "below the reading floor" (|change| <= 0.015 decade,
2 deg, 0.01 decade in omega) or "above the reading floor"; the largest
change per set; the F-10 quantities of the states; the core, loop and
discharged heat fractions; beside the expectations (0.013 decade for decay
heat, 0.009 decade for the state) and with no verdict on the MSRE or on E1.
``of_record`` is false for a smoke; for a farmed set (chunk records) it is
true only by the passing overlap gather of the same run and map
(``--overlap-gather``; without it false); ``of_record_source`` says why.

Exit codes: ``run`` 0 every validity check of its units passes, 1 one fails
(records written), 2 invalid input or any other error; ``summary`` 0 every
judged check passes, 1 one fails (summary written), 2 otherwise;
``tolerance-spec`` 0 or 2.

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
import fnmatch
import json
import math
import re
import shutil
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone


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
    DELTA_REL, H5_ACCEPTED_STATUSES, MW, SHIPPED_CONFIGS, V3_TOL, V4_TOL, V6_TOL, V6_FROM,
    UsageError, Unit, _jsonify, _num, _num_text, _rt_text, _scrub, _sha256_bytes,
    _sha256_file, _slim, _system_key, _now, check_host_label, load_config, load_digitized,
    source_curves, e3_source, run_readings, wrap_deg)
from msrnoise import at_power, decay_heat as dhm, feedback, flowing, time_domain  # noqa: E402

_REPO = mfc._REPO

# --- P5 (card TASK-20261111-01 P5 and the owner rulings of 2026-11-17) -------
SCHEMA_P5 = 'msrnoise.feedback.msre_compare.p5-physics'
PHYSICS_FORMAT = 'msrnoise-msre-physics/1'
SHIPPED_PHYSICS = 'configs/feedback/msre_physics.yaml'
P5_MESH = 4096
P5_POWERS_MW = (1.0, 5.0, 8.0)
P5C_SUMMARY_SHA256 = '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'  # F-14
P6C_SUMMARY_SHA256 = '3e1093b4f4d587e5bb6b42bbc68059e2dd918fd9f16b5670c39f94cf67e913d0'
CARD_SETS = {   # name: (state, decay_heat, r_T values); every set also with the plant
    'a1': (True, 'none', (0.0, 0.5)),
    'd1': (False, 'chain_fixed', (0.0, 0.5, 1.0)),
    'd2': (False, 'chain_salt', (0.0, 0.5, 1.0)),
    'd3': (False, 'e1_fixed', (0.0, 0.5, 1.0)),
    'b1': (True, 'chain_salt', (0.0, 0.5)),
}
SET_ORDER = ('a1', 'd1', 'd2', 'd3', 'b1')
CARD_E1 = (('d3a', 0.066, 0.0053), ('d3b', 0.0053, 0.066), ('d3c', 0.0564, 0.0053))
CARD_FLOORS = dict(gain_decade=0.015, phase_deg=2.0, omega_decade=0.01)
CARD_EXPECTATIONS = dict(decay_heat_decade=0.013, state_decade=0.009)
V10_LAST_CHANGE_K = 1.0e-10
V10_BALANCE = 1.0e-12
PHRASE_BELOW = 'below the reading floor'
PHRASE_ABOVE = 'above the reading floor'
CHUNK_DRIVER = 'chunk-driver.json'
DRIVER_NAME = 'scripts/msre_feedback_physics.py'
SALT_COST = 15.0               # chunk-internal ordering: a salt unit ~15x a fixed one (cost probe)
OVERLAP_OMEGA_REL = 1.0e-15    # P6c run 2 rule set (owner ruling 2026-11-17, setting ii)
OVERLAP_VALUE_REL = 1.0e-7
HOLD_TOL_K = 1.0e-12           # plant states: |T_in| after the held-inlet fixed point (roundoff level)
HOLD_MAX_SOLVES = 8


# ===========================================================================
# the physics config
# ===========================================================================
def _sha_ok(v) -> bool:
    return isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v) is not None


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


def load_physics(path) -> dict:
    """The checked physics config (format msrnoise-msre-physics/1): every
    set, reading, floor, expectation and pin equal to the card's; the
    decay-heat and plant files read and their sha256 compared with the
    pins (a mismatch refuses)."""
    p = _resolve(path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'physics config {path}: unreadable: {exc}') from exc
    try:
        d = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise UsageError(f'physics config {path}: not YAML: {exc}') from exc
    top = {'format', 'name', 'description', 'mesh_M', 'powers_MW', 'decay_heat_files', 'plant',
           'records', 'e1_readings', 'sets', 'floors', 'expectations'}
    mfc._keys(d, '', top)
    if d['format'] != PHYSICS_FORMAT:
        raise UsageError(f'physics config format must be {PHYSICS_FORMAT!r}')
    mfc._text(d['name'], 'name')
    mfc._text(d['description'], 'description')
    if d['mesh_M'] != P5_MESH or isinstance(d['mesh_M'], bool):
        raise UsageError(f'physics config mesh_M must be {P5_MESH} (card P5)')
    if mfc._numlist(d['powers_MW'], 'powers_MW', positive=True) != list(P5_POWERS_MW):
        raise UsageError(f'physics config powers_MW must be {list(P5_POWERS_MW)} (card P5)')
    dhf = d['decay_heat_files']
    mfc._keys(dhf, 'decay_heat_files', set(mfc.FUELS))
    dh = {}
    for fuel in mfc.FUELS:
        e = dhf[fuel]
        mfc._keys(e, f'decay_heat_files.{fuel}', {'path', 'sha256'})
        if not _sha_ok(e['sha256']):
            raise UsageError(f'decay_heat_files.{fuel}.sha256 must be 64 lowercase hex digits')
        fp = _resolve(mfc._text(e['path'], f'decay_heat_files.{fuel}.path'))
        try:
            sha = _sha256_file(fp)
        except OSError as exc:
            raise UsageError(f'decay-heat file {e["path"]}: unreadable: {exc}') from exc
        if sha != e['sha256']:
            raise UsageError(f'decay-heat file {e["path"]}: sha256 {sha} != pinned {e["sha256"]}')
        dh[fuel] = dict(path=_rel(fp), abspath=str(fp), sha256=sha)
    pl = d['plant']
    mfc._keys(pl, 'plant', {'path', 'sha256', 'variant'})
    if pl['variant'] != 'primary':
        raise UsageError("physics config plant.variant must be 'primary' (P6c's p1 model)")
    if not _sha_ok(pl['sha256']):
        raise UsageError('plant.sha256 must be 64 lowercase hex digits')
    rec = d['records']
    mfc._keys(rec, 'records', {'p5c_summary_sha256', 'p6c_summary_sha256'})
    if rec['p5c_summary_sha256'] != P5C_SUMMARY_SHA256:
        raise UsageError('records.p5c_summary_sha256 must be the P5c summary of record (F-14)')
    if rec['p6c_summary_sha256'] != P6C_SUMMARY_SHA256:
        raise UsageError('records.p6c_summary_sha256 must be the P6c summary of record (run 2)')
    e1 = d['e1_readings']
    if not isinstance(e1, list) or len(e1) != len(CARD_E1):
        raise UsageError('physics config e1_readings: the three readings of the card')
    readings = []
    for i, (row, (rid, f, lam)) in enumerate(zip(e1, CARD_E1)):
        mfc._keys(row, f'e1_readings[{i}]', {'id', 'power_fraction', 'decay_per_s', 'locator'})
        got = (row['id'], _num(row['power_fraction'], f'e1_readings[{i}].power_fraction'),
               _num(row['decay_per_s'], f'e1_readings[{i}].decay_per_s'))
        if got != (rid, f, lam):
            raise UsageError(f'physics config e1_readings[{i}] must be {(rid, f, lam)} (card P5 d3)')
        readings.append(dict(id=rid, power_fraction=f, decay_per_s=lam,
                             locator=mfc._text(row['locator'], f'e1_readings[{i}].locator')))
    sets = d['sets']
    mfc._keys(sets, 'sets', set(CARD_SETS))
    for name, (state, dhk, rts) in CARD_SETS.items():
        s = sets[name]
        mfc._keys(s, f'sets.{name}', {'state', 'decay_heat', 'r_T', 'plant'})
        got = (s['state'], s['decay_heat'], tuple(mfc._numlist(s['r_T'], f'sets.{name}.r_T',
                                                                nonneg=True)), s['plant'])
        if got != (state, dhk, rts, True):
            raise UsageError(f'physics config sets.{name} must be state={state}, '
                             f'decay_heat={dhk}, r_T={list(rts)}, plant=true (card P5)')
    fl = d['floors']
    mfc._keys(fl, 'floors', set(CARD_FLOORS))
    if {k: _num(v, f'floors.{k}') for k, v in fl.items()} != CARD_FLOORS:
        raise UsageError(f'physics config floors must be {CARD_FLOORS} (card P5)')
    ex = d['expectations']
    mfc._keys(ex, 'expectations', set(CARD_EXPECTATIONS))
    if {k: _num(v, f'expectations.{k}') for k, v in ex.items()} != CARD_EXPECTATIONS:
        raise UsageError(f'physics config expectations must be {CARD_EXPECTATIONS} (card P5)')
    return dict(cfg=d, sha256=_sha256_bytes(raw), path=_rel(p), abspath=str(p),
                decay_heat=dh, plant_pin=dict(path=pl['path'], sha256=pl['sha256']),
                e1=readings)


def _plant_checked(phys: dict) -> dict:
    plant = mfp.load_plant(phys['plant_pin']['path'])
    if plant['sha256'] != phys['plant_pin']['sha256']:
        raise UsageError(f'plant file {plant["path"]}: sha256 {plant["sha256"]} != pinned '
                         f'{phys["plant_pin"]["sha256"]}')
    return plant


# ===========================================================================
# the plan
# ===========================================================================
@dataclass(frozen=True)
class PhysicsUnit(Unit):
    """A P5 unit: ``physics`` the set (a1, d1, d2, d3, b1; None for sys and
    v6), ``plant`` 'primary' for the plant leg (r_T then None), ``reading``
    the E1 reading id of a d3 unit (series d3a-d3c)."""
    physics: str | None = None
    plant: str | None = None
    reading: str | None = None


def _is_salt(u) -> bool:
    return u.kind == 'ker' and u.physics in ('d2', 'b1')


def plan_physics(cfgs: dict, M: int) -> list:
    """The P5 matrix: per fuel and mesh (M, M/2) sys and v6, then every set
    at 1, 5, 8 MW with its r_T values and the plant. Returned interleaved
    (the salt units spread evenly) so that contiguous chunks carry equal
    shares of the salt units; the order depends on the configs only."""
    units = []
    half = M//2
    for fuel in cfgs:
        for n, role in ((M, 'M'), (half, 'M/2')):
            units.append(PhysicsUnit(f'sys__{fuel}__N{n}', 'sys', 'sys', fuel, n, role))
            units.append(PhysicsUnit(f'v6__{fuel}__N{n}', 'v6', 'v6', fuel, n, role,
                                     power_MW=0.0))
    for name in SET_ORDER:
        _, _, rts = CARD_SETS[name]
        series = [r[0] for r in CARD_E1] if name == 'd3' else [name]
        for fuel in cfgs:
            for n, role in ((M, 'M'), (half, 'M/2')):
                for P in P5_POWERS_MW:
                    for ser in series:
                        reading = ser if name == 'd3' else None
                        for r in rts:
                            units.append(PhysicsUnit(
                                f'{ser}__{fuel}__P{_num_text(P)}{_rt_text(r)}__N{n}', 'ker', ser,
                                fuel, n, role, power_MW=P, r_T=r, physics=name, reading=reading))
                        units.append(PhysicsUnit(
                            f'{ser}__{fuel}__P{_num_text(P)}__plant__N{n}', 'ker', ser, fuel, n,
                            role, power_MW=P, r_T=None, physics=name, plant='primary',
                            reading=reading))
    ids = [u.run_id for u in units]
    if len(set(ids)) != len(ids):
        raise RuntimeError('duplicate run ids in the plan')
    heavy = [u for u in units if _is_salt(u)]
    light = [u for u in units if not _is_salt(u)]
    keyed = ([((k + 0.5)/len(heavy), 0, k, u) for k, u in enumerate(heavy)]
             + [((k + 0.5)/len(light), 1, k, u) for k, u in enumerate(light)])
    return [t[3] for t in sorted(keyed, key=lambda t: t[:3])]


# ===========================================================================
# execution of units
# ===========================================================================
_STATE: dict = {}


def _init_worker(state):
    for name in _THREAD_VARS:
        os.environ[name] = '1'
    _STATE.update(state)


def decay_model(u, st: dict):
    """The unit's DecayHeat (None for a1)."""
    kind = CARD_SETS[u.physics][1]
    if kind == 'none':
        return None
    if kind in ('chain_fixed', 'chain_salt'):
        carrier = 'fixed' if kind == 'chain_fixed' else 'salt'
        return dhm.from_yaml(st['decay_heat'][u.fuel]['abspath'], carrier=carrier)
    rd = {r['id']: r for r in st['e1']}[u.reading]
    return dhm.DecayHeat((dhm.HeatFamily('e1_' + rd['id'], rd['decay_per_s'],
                                          rd['power_fraction'], 'fixed'),),
                         source=dict(kind='E1 one-family reading', id=rd['id'],
                                     locator=rd['locator']))


def thermal_for(u, dm: dict, st: dict) -> feedback.ThermalModel:
    if u.plant is not None:
        return mfp.thermal_model_plant(dm, u.power_MW, st['plants'][u.plant])
    return mfc.thermal_model(dm, u.power_MW, u.r_T)


def solve_held(system, fb) -> tuple:
    """The at-power state of a plant unit: the core inlet held at D1's
    reference temperature (deviation 0) at each power by the owner's ruling
    (2026-11-17, 'P6c HX at operating point'; the tracked inlet comment is
    for 8 MW only), the heat-exchanger sink a model number set per power,
    through at_power's inlet_offset_K (T_in = rho T_out + offset, rho =
    Re H_T(0)): offset = -rho P0 c / Wc with c the
    core-deposited fraction (sum p without decay heat, the decay-heat core
    fraction with), a fixed point on c from c = 1, stopped when |T_in| <=
    HOLD_TOL_K (at most HOLD_MAX_SOLVES solves, else RuntimeError). The
    plant's H_T(omega) enters the dynamics only. Returns (state, hold
    record); the record holds the implied sink temperature T_s with T_in =
    T_s + H_T(0) (T_out - T_s), in the reference's deviation units (K)."""
    sf = feedback._setup(system, fb)
    if not sf['loop']:
        raise RuntimeError('internal: a plant unit without a thermal loop')
    # at_power's own rho expression (the same double)
    rho = (float(np.real(-feedback._thermal_loop_value(sf, 0.0)))
           / float(sf['rates']['flow'][0]))
    Wc = float(sf['Wc'])
    P0 = float(fb.thermal.power_W)
    c = 1.0
    history = []
    for _ in range(HOLD_MAX_SOLVES):
        offset = -rho*P0*c/Wc
        state = at_power.solve(system, fb, inlet_offset_K=offset)
        c = (float(state.decay_heat_steady['core']) if state.decay_heat_steady is not None
             else float(np.sum(state.node_power_fraction)))
        history.append(dict(inlet_offset_K=offset, inlet_K=state.inlet_K, core_fraction=c))
        if abs(state.inlet_K) <= HOLD_TOL_K:
            break
    else:
        raise RuntimeError(f'the held inlet did not reach |T_in| <= {HOLD_TOL_K} K in '
                           f'{HOLD_MAX_SOLVES} solves: {history}')
    if state.loop_return != rho:
        raise RuntimeError(f'internal: rho {rho!r} differs from the state loop return '
                           f'{state.loop_return!r}')
    sink = (state.inlet_K - rho*state.outlet_K)/(1.0 - rho)
    return state, dict(rule=('owner ruling 2026-11-17 "P6c HX at operating point": core inlet held '
                             'at the reference temperature at each power through '
                             'inlet_offset_K; H_T(omega) of the plant in the dynamics only'),
                       H_T0=rho, Wc_W_per_K=Wc, inlet_offset_K=state.inlet_offset_K,
                       inlet_K=state.inlet_K, outlet_K=state.outlet_K, sink_K=sink,
                       sink_definition='T_in = T_s + H_T(0) (T_out - T_s), K above the reference',
                       solves=len(history), history=history, tol_K=HOLD_TOL_K,
                       held=bool(abs(state.inlet_K) <= HOLD_TOL_K))


def state_rho(state, system) -> dict:
    """rho_A about the at-power state (owner ruling 2026-11-17): central
    differences of the FV lambda mode of the state's per-cell sigma_a + d
    (group 0) and per-cell nu_sigma_f, temperatures and cross sections held,
    at d = 1.0e-4 sigma_a,ref and d/2."""
    p = flowing._group_arrays(system.medium)
    sa_ref = float(system.group_values('sigma_a')[0])
    sa0 = np.array(state.sigma_a, dtype=float)
    nf0 = np.array(state.nu_sigma_f, dtype=float)

    def k_of(d):
        sa = sa0.copy()
        sa[0] = sa[0] + d
        return float(at_power._eigen(system, p, sa, nf0).k)
    k0 = k_of(0.0)
    out = dict(k0=k0, k0_equals_k_hot=bool(k0 == state.k_hot))
    for tag, delta in (('', DELTA_REL*sa_ref), ('_half', 0.5*DELTA_REL*sa_ref)):
        kp, km = k_of(delta), k_of(-delta)
        out[f'delta{tag}'] = delta
        out[f'k_plus{tag}'] = kp
        out[f'k_minus{tag}'] = km
        out[f'rho_A{tag}'] = k0*(1.0/km - 1.0/kp)/(2.0*delta)
    out['rho_A_rel_diff'] = abs(out['rho_A_half']/out['rho_A'] - 1.0)
    return out


def _decay_arrays(rec_dh: dict | None, prefix='dh_') -> dict:
    """The steady decay-heat fractions of the kernel record as arrays."""
    if not rec_dh or not rec_dh.get('used'):
        return {}
    s = rec_dh['steady']
    fams = s['families']
    return {f'{prefix}core': float(s['core']), f'{prefix}loop': float(s['loop']),
            f'{prefix}discharged': float(s['discharged']), f'{prefix}balance': float(s['balance']),
            f'{prefix}total_fraction': float(s['total_fraction']),
            f'{prefix}max_imag': float(s['max_imag']),
            f'{prefix}fam_decay_per_s': np.array([f['decay_per_s'] for f in fams], dtype=float),
            f'{prefix}fam_power_fraction': np.array([f['power_fraction'] for f in fams],
                                                    dtype=float),
            f'{prefix}fam_core': np.array([f['core'] for f in fams], dtype=float),
            f'{prefix}fam_loop': np.array([f['loop'] for f in fams], dtype=float),
            f'{prefix}fam_discharged': np.array([f['discharged'] for f in fams], dtype=float),
            f'{prefix}fam_is_salt': np.array([f['carrier'] == 'salt' for f in fams], dtype=bool)}


def _decay_brief(fb) -> dict | None:
    dh = fb.decay_heat
    if dh is None:
        return None
    carriers = sorted({f.carrier for f in dh.families})
    return dict(n_families=len(dh.families), total_fraction=dh.total_fraction, carriers=carriers,
                source=dh.source, definition=dhm.DEFINITION, loop_heat=dhm.LOOP_HEAT,
                equilibrium=dhm.EQUILIBRIUM, transport=dhm.TRANSPORT)


def run_physics(u, st: dict) -> tuple[dict, dict]:
    """One P5 kernel unit: P5c's run_ker with the unit's set."""
    key = _system_key(u)
    built = st['systems'][key]
    system, dm = built['system'], built['derived']
    omega, base = st['grids'][u.run_id]
    th = thermal_for(u, dm, st)
    dh = decay_model(u, st)
    fb = feedback.FeedbackModel(th, mfc.channels(dm, 'primary'), decay_heat=dh)
    mode, det = mfc.absorption_input(), mfc.detector()
    rho_p5c = float(st['rho'][key])
    state = None
    hold = None
    if CARD_SETS[u.physics][0]:
        if u.plant is not None:
            state, hold = solve_held(system, fb)
        else:
            state = at_power.solve(system, fb)
        r = at_power.kernel(state, [mode], [det], omega)
        sr = state_rho(state, system)
        rho = sr['rho_A']
    else:
        r = feedback.kernel(system, fb, [mode], [det], omega)
        sr = None
        rho = rho_p5c
    power = r['power'][:, 0]
    be = r['backward_error'][:, 0]
    t_above = r['thermal_above_omega_res']
    tres = r['thermal_omega_res']
    arrays = dict(omega=omega, is_base=base, power=power, K=r['K'][:, 0, 0],
                  K_open=r['K_open'][:, 0, 0], K_rho=power/rho, rho_A=rho,
                  rho_A_p5c=rho_p5c, K_rho_p5c=power/rho_p5c,
                  backward_error=be, thermal_backward_error=r['thermal_backward_error'][:, 0],
                  dT_outlet=r['dT_outlet'][:, 0],
                  thermal_above_omega_res=(np.zeros(omega.size, dtype=bool) if t_above is None
                                           else t_above),
                  thermal_flag_defined=t_above is not None,
                  omega_T=(np.nan if tres is None else tres['omega_T_rad_s']),
                  advected_above_omega_res=r['advected_above_omega_res'][:, 0],
                  below_verified_band=r['below_verified_band'],
                  above_verified_band=r['above_verified_band'],
                  V4_pass=bool(np.all(be <= V4_TOL)))
    if 'deposited_power' in r:
        arrays['deposited_power'] = r['deposited_power'][:, 0]
    rec_dh = r['record'].get('decay_heat')
    arrays.update(_decay_arrays(rec_dh))
    balance = (float(rec_dh['steady']['balance']) if rec_dh and rec_dh.get('used') else None)
    last = None
    if state is not None:
        sres = state.record
        last = float(state.history[-1]) if state.history else 0.0
        arrays.update(state_k_hot=state.k_hot, state_k_iso=state.k_iso,
                      state_k_hot_over_k_iso_minus_1=sres['k_hot_over_k_iso_minus_1'],
                      state_flux_change_over_max=sres['flux_change_over_max'],
                      state_flux_change_pointwise=sres['flux_change_pointwise'],
                      state_salt_K=state.salt_K, state_graphite_K=state.graphite_K,
                      state_inlet_K=state.inlet_K, state_outlet_K=state.outlet_K,
                      state_node_power_fraction=state.node_power_fraction,
                      state_power_W=state.power_W, state_loop_return=state.loop_return,
                      state_iterations=state.iterations,
                      state_history_K=np.array(state.history, dtype=float),
                      state_last_change_K=last,
                      state_sum_p_minus_1=sres['checks']['sum_p_minus_1'],
                      state_heat_out_rel=(np.nan if sres['checks']['salt_heat_out_over_P0_minus_1']
                                          is None else sres['checks']['salt_heat_out_over_P0_minus_1']),
                      state_rho_k0=sr['k0'], state_rho_k0_equals_k_hot=sr['k0_equals_k_hot'],
                      state_rho_k_plus=sr['k_plus'], state_rho_k_minus=sr['k_minus'],
                      state_rho_k_plus_half=sr['k_plus_half'],
                      state_rho_k_minus_half=sr['k_minus_half'],
                      state_rho_A_half=sr['rho_A_half'], state_rho_A_rel_diff=sr['rho_A_rel_diff'])
        dhs = (sres.get('decay_heat') or {})
        if dhs.get('used'):
            arrays['state_heat_out_over_deposited_rel'] = dhs['salt_heat_out_over_deposited_minus_1']
        arrays['state_inlet_offset_K'] = state.inlet_offset_K
        if hold is not None:
            arrays.update(state_sink_K=hold['sink_K'], state_inlet_hold_solves=hold['solves'],
                          state_inlet_hold_history_K=np.array([h['inlet_K']
                                                               for h in hold['history']]))
    v10 = dict(last_change_K=last, last_change_tol_K=V10_LAST_CHANGE_K, balance=balance,
               balance_tol=V10_BALANCE,
               converged=(None if state is None else bool(last <= V10_LAST_CHANGE_K)),
               balanced=(None if balance is None else bool(abs(balance) <= V10_BALANCE)),
               inlet_K=(None if hold is None else hold['inlet_K']), inlet_tol_K=HOLD_TOL_K,
               inlet_held=(None if hold is None else hold['held']))
    arrays['V10_pass'] = bool((v10['converged'] is not False) and (v10['balanced'] is not False)
                              and (v10['inlet_held'] is not False))
    plant_rec = None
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
                      V8_primary_rate_W_per_K=v8['primary_rate_W_per_K'], V8_pass=v8['passed'])
        plant_rec = dict(variant=u.plant, V8=dict(checks=v8['checks'], passed=v8['passed']),
                         H_T0=v8['H_T0'])
    fdesc = dict(r['feedback'])
    if 'decay_heat' in fdesc:
        fdesc['decay_heat'] = _decay_brief(fb)
    record = dict(V4=dict(tol=V4_TOL, max=float(be.max()),
                          thermal_max=float(r['thermal_backward_error'].max())),
                  V10=v10, feedback=_slim(_jsonify(fdesc)), decay_heat=_decay_brief(fb),
                  thermal_omega_res=tres, mode=r['modes'][0], detector=r['detectors'][0],
                  units=r['units'], kernel=dict(kind=r['record'].get('kind'),
                                                route=r['record'].get('route')),
                  rho=(dict(kind='P5c (uniform system)', rho_A=rho_p5c) if sr is None else
                       dict(kind='about the at-power state (owner ruling 2026-11-17)',
                            **sr, rho_A_p5c=rho_p5c)),
                  state=(None if state is None else dict(
                      k_hot=state.k_hot, k_iso=state.k_iso, power_W=state.power_W,
                      iterations=state.iterations, history_K=list(state.history),
                      loop_return_rho=state.loop_return,
                      k_hot_over_k_iso_minus_1=state.record['k_hot_over_k_iso_minus_1'],
                      flux_change_over_max=state.record['flux_change_over_max'],
                      flux_change_pointwise=state.record['flux_change_pointwise'],
                      inlet_K=state.inlet_K, outlet_K=state.outlet_K,
                      graphite_max_K=float(np.max(state.graphite_K)),
                      checks=state.record['checks'], inlet_offset_K=state.inlet_offset_K)),
                  inlet_hold=hold,
                  plant=plant_rec,
                  transfer=('K_rho = power/rho_A: the kernel power (dP/P0, fission power) per unit '
                            'mode amplitude over the reactivity per unit amplitude; rho_A about '
                            'the at-power state for a1, b1 (P5c rho_A beside: K_rho_p5c), P5c '
                            'rho_A on the D5 medium'),
                  derived=dm)
    return arrays, record


def execute(u) -> dict:
    t0 = time.perf_counter()
    started = _now()
    try:
        fn = dict(sys=mfc.run_sys, v6=mfc.run_v6, ker=run_physics)[u.kind]
        arrays, record = fn(u, _STATE)
        return dict(status='ok', unit=u, arrays=arrays, record=record,
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())
    except Exception:
        return dict(status='error', unit=u, error=_scrub(traceback.format_exc()),
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())


# ===========================================================================
# publishing (identity-only manifests, as P6c)
# ===========================================================================
def _unit_pins(u, st: dict) -> dict:
    lc = st['configs'][u.fuel]
    digs = st['digitized'][u.fuel]
    pins = dict(config=lc['path'], config_sha256=lc['sha256'],
                digitized={d['name']: d['sha256'] for d in digs},
                pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs},
                physics=dict(path=st['physics']['path'], sha256=st['physics']['sha256']))
    if u.kind == 'ker' and CARD_SETS[u.physics][1] in ('chain_fixed', 'chain_salt'):
        dh = st['decay_heat'][u.fuel]
        pins['decay_heat'] = dict(path=dh['path'], sha256=dh['sha256'])
    if getattr(u, 'plant', None) is not None:
        pins['plant'] = dict(path=st['plant']['path'], sha256=st['plant']['sha256'])
    return pins


def _case_sha256(u, st: dict) -> str:
    dm = st['systems'][_system_key(u)]['derived']
    spec = dict(unit={k: getattr(u, k) for k in u.__dataclass_fields__ if k != 'run_id'},
                derived=dm, pins=_unit_pins(u, st),
                e1=({r['id']: r for r in st['e1']}.get(getattr(u, 'reading', None))))
    text = json.dumps(_jsonify(spec), sort_keys=True, separators=(',', ':'))
    return _sha256_bytes(text.encode())


def _meta(u, st: dict, keys: list) -> dict:
    return dict(record='p5-physics-run', schema=SCHEMA_P5, run_id=u.run_id,
                unit={k: getattr(u, k) for k in u.__dataclass_fields__},
                case_sha256=_case_sha256(u, st), pins=_unit_pins(u, st),
                commit=st['ident']['commit'], tree=st['ident']['tree'],
                tree_dirty=st['ident']['dirty'], script_sha256=st['script_sha256'],
                smoke=st['smoke'], mesh_M=st['M'], npz_keys=sorted(keys),
                criteria=dict(V3_tol=V3_TOL, V4_tol=V4_TOL, V6_tol=V6_TOL,
                              V6_judged_from_rad_s=V6_FROM, V8_sum_rtol=mfp.V8_SUM_RTOL,
                              V8_imag_tol=mfp.V8_IMAG_TOL, V8_balance_rtol=mfp.V8_BALANCE_RTOL,
                              V10_last_change_K=V10_LAST_CHANGE_K, V10_balance=V10_BALANCE),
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
    return [k[:-5] for k in ('V3_pass', 'V4_pass', 'V6_pass', 'V8_pass', 'V10_pass')
            if k in arrays and not bool(arrays[k])]


def _cost(u, st: dict) -> float:
    c = mfc._cost(u, st)
    return c*SALT_COST if _is_salt(u) else c


def prepare_physics(units: list, cfgs: dict, *, M: int, smoke: bool, phys: dict,
                    plant: dict) -> dict:
    st = mfc.prepare(units, cfgs, M=M, smoke=smoke)
    st.update(physics={k: phys[k] for k in ('path', 'sha256')}, decay_heat=phys['decay_heat'],
              e1=phys['e1'], plant={k: plant[k] for k in ('path', 'sha256')},
              plants=plant['plants'], plant_references=plant['references'])
    return st


def _load_cfgs(paths) -> dict:
    cfgs = {}
    for p in paths:
        lc = load_config(p)
        fuel = lc['cfg']['fuel']
        if fuel in cfgs:
            raise UsageError(f'two configs for fuel {fuel}')
        cfgs[fuel] = lc
    return cfgs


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
    smoke = args.cells is not None
    if smoke and args.mesh is not None:
        raise UsageError('--cells (a smoke run) and --mesh exclude each other')
    cfgs = _load_cfgs(args.config or list(SHIPPED_CONFIGS))
    if set(cfgs) != set(mfc.FUELS):
        raise UsageError(f'the P5 plan needs both fuels {mfc.FUELS}')
    phys = load_physics(args.physics)
    plant = _plant_checked(phys)
    if smoke:
        if args.cells < 16 or args.cells % 2:
            raise UsageError('--cells must be an even integer >= 16')
        M = int(args.cells)
    else:
        M = int(args.mesh) if args.mesh is not None else P5_MESH
        if M != P5_MESH:
            raise UsageError(f'--mesh must be {P5_MESH} (card P5)')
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
    units = plan_physics(cfgs, M)
    unit_count = len(units)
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
    state = prepare_physics(units, cfgs, M=M, smoke=smoke, phys=phys, plant=plant)
    state.update(ident=ident, script_sha256=_sha256_file(Path(__file__).resolve()))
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
        for res in results:
            u = res['unit']
            publish(out, res, state)
            entry = dict(run_id=u.run_id, status=res['status'], wall_time_s=res['wall_time_s'],
                         started_utc=res['started'], finished_utc=res['finished'])
            if res['status'] == 'ok':
                failed = _failed(res['arrays'])
                entry['failed'] = failed
                if failed:
                    code = max(code, 1)
                tag = ('fail ' + ','.join(failed)) if failed else 'pass'
                entry['record'] = _jsonify(res['record'])
            else:
                entry['error'] = res['error']
                code = 2
                tag = 'error'
            runs.append(entry)
            print(f'{u.run_id} {tag} {res["wall_time_s"]:.1f}s', flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if any(h['status'] == 'mismatch' for h in state['h5'].values()):
        code = max(code, 1)
    env = time_domain.environment()
    pair = env.get('blas_kernel')
    kernel = pair[0] if isinstance(pair, (list, tuple)) and pair else pair
    driver = dict(record=('p5-physics-chunk-driver' if chunk_mode else 'p5-physics-batch-driver'),
                  schema=SCHEMA_P5, driver=DRIVER_NAME,
                  script_sha256=state['script_sha256'],
                  compare_script_sha256=_sha256_file(Path(mfc.__file__).resolve()),
                  plant_script_sha256=_sha256_file(Path(mfp.__file__).resolve()),
                  host_label=label, procs=jobs, threads=1,
                  thread_vars={k: os.environ.get(k) for k in _THREAD_VARS},
                  commit=ident['commit'], tree=ident['tree'], tree_dirty=ident['dirty'],
                  dirty_paths=ident['dirty_paths'], smoke=smoke, mesh_M=M, only=args.only,
                  chunk=chunk, units=[u.run_id for u in units], unit_count=unit_count,
                  configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                           for f, lc in cfgs.items()},
                  physics=dict(path=phys['path'], sha256=phys['sha256']),
                  decay_heat={f: dict(path=v['path'], sha256=v['sha256'])
                              for f, v in phys['decay_heat'].items()},
                  plant=dict(path=plant['path'], sha256=plant['sha256']),
                  endf_h5=state['h5'], environment=env, blas_kernel=kernel,
                  coretype=os.environ.get('OPENBLAS_CORETYPE'), **imported,
                  started_utc=started, finished_utc=_now(), prepare_seconds=prep_s,
                  wall_seconds=time.perf_counter() - t0,
                  runs=sorted(runs, key=lambda r: r['run_id']), exit_code=code)
    # compact: the gateway reads at most 1 MiB of chunk-driver.json
    text = json.dumps(_jsonify(driver), sort_keys=True, separators=(',', ':')) + '\n'
    name = (CHUNK_DRIVER if chunk_mode else
            f'driver-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{os.getpid()}.json')
    (out/name).write_text(text, encoding='utf-8')
    return code


# ===========================================================================
# the overlap tolerance spec (P6c run 2 rule set; owner ruling 2026-11-17)
# ===========================================================================
_EQUAL_KEYS = ('is_base', 'thermal_above_omega_res', 'thermal_flag_defined',
               'advected_above_omega_res', 'below_verified_band', 'above_verified_band',
               'V2_pass', 'V3_pass', 'V3_judged', 'V4_pass', 'V6_pass', 'V8_pass', 'V10_pass',
               'sigma_a_equal', 'alpha_salt', 'alpha_graphite', 'refused', 'judged', 'failed',
               'excluded', 'state_iterations', 'state_rho_k0_equals_k_hot', 'dh_fam_is_salt',
               'state_inlet_hold_solves',
               'dh_fam_decay_per_s', 'dh_fam_power_fraction', 'dh_total_fraction')
_REPORT_KEYS = ('backward_error', 'thermal_backward_error', 'rho_A_rel_diff', 'alpha_rel_salt',
                'alpha_rel_graphite', 'static_imag_rel', 'rel_err', 'V8_primary_sum_rel',
                'V8_secondary_sum_rel', 'V8_imag_H_T0', 'V8_balance_rel', 'dh_balance',
                'dh_max_imag', 'state_history_K', 'state_last_change_K', 'state_sum_p_minus_1',
                'state_heat_out_rel', 'state_heat_out_over_deposited_rel',
                'state_rho_A_rel_diff', 'state_inlet_K', 'state_inlet_hold_history_K')
_VALUE_KEYS = ('power', 'K', 'K_open', 'K_rho', 'rho_A', 'rho_A_p5c', 'K_rho_p5c', 'dT_outlet',
               'omega_T', 'deposited_power', 'H_T', 'H_T0', 'V8_primary_sum_s',
               'V8_secondary_sum_s', 'V8_primary_rate_W_per_K', 'rho_A_half', 'k0', 'k_plus',
               'k_minus', 'k_plus_half', 'k_minus_half', 'critical_sigma_a', 'static_sigma_a',
               'alpha_salt_FV', 'alpha_graphite_FV', 'k_flow', 'k_static', 'delta_rho_circ',
               'beta_circ', 'phi0', 'C0', 'root_bracket', 'ref_max', 'dh_core', 'dh_loop',
               'dh_discharged', 'dh_fam_core', 'dh_fam_loop', 'dh_fam_discharged',
               'state_k_hot', 'state_k_iso', 'state_k_hot_over_k_iso_minus_1',
               'state_flux_change_over_max', 'state_flux_change_pointwise', 'state_salt_K',
               'state_graphite_K', 'state_outlet_K', 'state_inlet_offset_K', 'state_sink_K',
               'state_node_power_fraction', 'state_power_W', 'state_loop_return',
               'state_rho_k0', 'state_rho_k_plus', 'state_rho_k_minus', 'state_rho_k_plus_half',
               'state_rho_k_minus_half', 'state_rho_A_half')


def tolerance_spec() -> dict:
    keys = {'omega': {'rel': OVERLAP_OMEGA_REL}}
    keys.update({k: 'equal' for k in _EQUAL_KEYS})
    keys.update({k: 'report' for k in _REPORT_KEYS})
    keys.update({k: {'rel': OVERLAP_VALUE_REL} for k in _VALUE_KEYS})
    return dict(format='noisedt-gw-tolerance/1',
                record=('TASK-20261111-01 P5 overlap tolerance (fixed before map; owner ruling '
                        '2026-11-17: P6c run 2 rule set)'),
                note=('omega rel 1e-15; every continuous value rel 1e-7; backward errors and '
                      'diagnostics report; grids, flags, booleans and the family table equal; '
                      'JSON manifests bitwise'),
                default='equal', keys=keys)


def tolerance_command(args) -> int:
    out = Path(args.out)
    if out.exists():
        raise UsageError(f'--out exists (fresh files only): {_scrub(str(out))}')
    mfc._under_runs(out.parent)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tolerance_spec(), indent=2, sort_keys=True) + '\n',
                   encoding='utf-8')
    print(f'{_sha256_file(out)}  {out.name}')
    return 0


# ===========================================================================
# summary
# ===========================================================================
def _drivers(dirs, loaded: list, chunk_records) -> tuple[dict, list]:
    """run id -> (driver entry, driver header) over the driver records of
    the run directories and the gateway chunk records (P6c's rule, P5
    schema)."""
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
        if not isinstance(header, dict) or header.get('schema') != SCHEMA_P5:
            raise UsageError(f'{src}: not a {SCHEMA_P5} driver record')
        head = {k: v for k, v in header.items() if k != 'runs'}
        head['source'] = src
        headers.append(head)
        for entry in header.get('runs') or []:
            rid = entry.get('run_id')
            if rid in found:
                raise UsageError(f'run {rid} appears in two driver records')
            found[rid] = (entry, head)
    return found, headers


def reading_values(R: dict | None) -> dict:
    """{(class, key): value} of one G1 run's readings: gain band medians
    (log10 g, unambiguous view), phase band medians (deg), and the model's
    omega_pk, dip frequency (log10 rad/s), dip ratio and T_pk (log10)."""
    out = {}
    if R is None:
        return out
    for c in R['r1']:
        for band in ('B1', 'B2', 'B3', 'B4'):
            b = c['bands']['unambiguous'][band]
            if b.get('n', 0) == 0:
                continue
            if c['quantity'] == 'gain':
                out[('gain_band', f'{c["key"]}@{band}')] = float(b['log10_g_med'])
            else:
                out[('phase_band', f'{c["key"]}@{band}')] = float(b['dphi_med'])
    m = R['model']
    pk, dp = m['peak'], m['dip']
    out[('omega_pk', 'model')] = (math.log10(pk['omega']) if pk.get('status') == 'peak' else None)
    out[('T_pk', 'model')] = (math.log10(m['period_min']) if m.get('period_min') else None)
    out[('dip_frequency', 'model')] = (math.log10(dp['omega']) if dp.get('status') == 'dip'
                                       else None)
    out[('dip_ratio', 'model')] = (math.log10(dp['R']) if dp.get('R') else None)
    return out


def _floor(cls: str) -> tuple[float, str]:
    if cls == 'phase_band':
        return CARD_FLOORS['phase_deg'], 'deg'
    if cls in ('omega_pk', 'dip_frequency'):
        return CARD_FLOORS['omega_decade'], 'decade'
    return CARD_FLOORS['gain_decade'], 'decade'


def change_rows(A: dict, B: dict) -> list:
    """Per reading: the set's value (A) beside the reference's (B), the
    change (decade, or deg for phase) and the floor phrase."""
    rows = []
    for cls, key in sorted(set(A) | set(B)):
        a, b = A.get((cls, key)), B.get((cls, key))
        floor, unit = _floor(cls)
        row = dict(kind=cls, key=key, value=a, reference=b, floor=floor, unit=unit)
        if a is None or b is None:
            row.update(phrase='not formed', reason=('unavailable: ' + ', '.join(
                w for w, v in (('set', a), ('reference', b)) if v is None)))
        else:
            d = float(wrap_deg(a - b)) if cls == 'phase_band' else a - b
            row.update(change=d, phrase=(PHRASE_BELOW if abs(d) <= floor else PHRASE_ABOVE))
        rows.append(row)
    return rows


def _reference_id(u: dict, ref_M: int) -> str:
    P = _num_text(u['power_MW'])
    if u.get('plant') is not None:
        return f'p1__{u["fuel"]}__P{P}__N{ref_M}'
    return f'm1__{u["fuel"]}__P{P}{_rt_text(u["r_T"])}__N{ref_M}'


def _summary_record(path, expected: str, name: str) -> tuple[dict, dict | None]:
    p = Path(path)/'summary.json'
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'--{name}-summary: {exc}') from exc
    sha = _sha256_bytes(raw)
    ok = sha == expected
    return dict(passed=ok, sha256=sha, expected=expected, path=_scrub(str(p))), \
        (json.loads(raw) if ok else None)


def _v4_recomputed(runs: dict, checks: dict) -> None:
    """V4 recomputed from the stored backward errors (REV-4ac4b54-01): a
    kernel unit passes when max backward_error <= V4_TOL (the bound of
    run_physics); the stored V4_pass flags are compared, not judged."""
    fails, flags = [], []
    for rid, r in runs.items():
        if r['meta']['unit']['kind'] not in ('ker', 'r6') or r['arrays'] is None:
            continue
        a = r['arrays']
        ok = 'backward_error' in a and bool(np.all(np.asarray(a['backward_error']) <= V4_TOL))
        if not ok:
            fails.append(rid)
        if 'V4_pass' in a and bool(a['V4_pass']) != ok:
            flags.append(rid)
    c = checks['V4']
    c.update(passed=not fails, failures=fails, judged_from=(
        'recomputed from the stored backward_error: max <= tol per kernel unit'),
        stored_flag_disagreements=sorted(flags))


def _v8_recomputed(a: dict) -> tuple[bool, list]:
    """V8 of one plant unit recomputed from its stored values (P6c's
    v8_values bounds): residence sums within V8_SUM_RTOL, |Im H_T(0)| <=
    V8_IMAG_TOL, 0 <= Re H_T(0) < 1, DC balance within V8_BALANCE_RTOL."""
    H = complex(a['H_T0'])
    items = dict(primary_sum=float(a['V8_primary_sum_rel']) <= mfp.V8_SUM_RTOL,
                 secondary_sum=float(a['V8_secondary_sum_rel']) <= mfp.V8_SUM_RTOL,
                 imag=abs(H.imag) <= mfp.V8_IMAG_TOL, range=bool(0.0 <= H.real < 1.0),
                 balance=float(a['V8_balance_rel']) <= mfp.V8_BALANCE_RTOL)
    return all(items.values()), sorted(k for k, v in items.items() if not v)


def _v10_recomputed(u: dict, a: dict) -> list:
    """The V10 items a kernel unit fails, recomputed from its stored
    values: an at-power state with state_last_change_K <= V10_LAST_CHANGE_K,
    a decay-heat set with |dh_balance| <= V10_BALANCE, a plant state with
    |state_inlet_K| <= HOLD_TOL_K; a value the set requires but missing
    fails."""
    bad = []
    state, dh = CARD_SETS[u['physics']][0], CARD_SETS[u['physics']][1] != 'none'
    if state:
        if 'state_last_change_K' not in a:
            bad.append('state_last_change_K missing')
        elif not float(a['state_last_change_K']) <= V10_LAST_CHANGE_K:
            bad.append('last change')
        if u.get('plant') is not None:
            if 'state_inlet_K' not in a:
                bad.append('state_inlet_K missing')
            elif not abs(float(a['state_inlet_K'])) <= HOLD_TOL_K:
                bad.append('inlet held')
    if dh:
        if 'dh_balance' not in a:
            bad.append('dh_balance missing')
        elif not abs(float(a['dh_balance'])) <= V10_BALANCE:
            bad.append('balance')
    return bad


def _of_record(smoke: bool, headers: list, chunk_records, gather_path) -> tuple[bool, dict]:
    """The summary's of_record flag and its source (REV-8cf4cd9-01): a
    smoke is never of record; a farmed set (a driver header with a chunk)
    is of record only by its overlap gather (record farm-gather, of_record
    and verdicts.overlap true, overlap pass, the same run and map as every
    gateway chunk record and the same chunk-record sha256 set); an owl run
    (no chunk) is of record unless a smoke."""
    farmed = any(h.get('chunk') is not None for h in headers)
    src = dict(farmed=farmed, smoke=smoke, overlap_gather=None)
    if not farmed:
        if gather_path is not None:
            raise UsageError('--overlap-gather is for a farmed set (chunk records) only')
        src['basis'] = 'smoke run' if smoke else 'owl run (not farmed), not a smoke'
        return (not smoke), src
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
    for f in chunk_records or []:
        b = Path(f).read_bytes()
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
    ok = all(items.values()) and not smoke
    src['basis'] = ('overlap gather' if not smoke else 'smoke run (overlap gather not counted)')
    return ok, src


def summary_command(args) -> int:
    out = mfc._under_runs(Path(args.output_dir))
    if out.exists():
        raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
    runs, loaded = mfc._load_runs(args.runs)
    schemas = {r['meta'].get('schema') for r in runs.values()}
    if schemas != {SCHEMA_P5}:
        raise UsageError(f'summary reads P5 physics run records only (schema {SCHEMA_P5})')
    found, headers = _drivers(args.runs, loaded, args.chunk_records)
    checks = {}
    phys = load_physics(args.physics)
    plant = _plant_checked(phys)
    # --- V1 pins ---------------------------------------------------------------
    cfgs, curves, e3s, digs = {}, {}, {}, {}
    fuels = sorted({r['meta']['unit']['fuel'] for r in runs.values()})
    for fuel in fuels:
        metas = [r['meta'] for r in runs.values() if r['meta']['unit']['fuel'] == fuel]
        lc = load_config(metas[0]['pins']['config'])
        cfgs[fuel] = lc
        digs[fuel] = [load_digitized(n) for n in lc['cfg']['digitized']]
        curves[fuel] = [c for d in digs[fuel] for c in source_curves(d)]
        e3s[fuel] = [t for d in digs[fuel] for t in e3_source(d)]
    v1 = []
    for rid, r in sorted(runs.items()):
        m = r['meta']
        u = m['unit']
        fuel = u['fuel']
        pins = m.get('pins') or {}
        want = dict(config_sha256=cfgs[fuel]['sha256'],
                    digitized={d['name']: d['sha256'] for d in digs[fuel]},
                    pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs[fuel]},
                    physics=dict(path=phys['path'], sha256=phys['sha256']))
        if u['kind'] == 'ker' and CARD_SETS[u['physics']][1] in ('chain_fixed', 'chain_salt'):
            want['decay_heat'] = dict(path=phys['decay_heat'][fuel]['path'],
                                      sha256=phys['decay_heat'][fuel]['sha256'])
        if u.get('plant') is not None:
            want['plant'] = dict(path=plant['path'], sha256=plant['sha256'])
        bad = [k for k, v in want.items() if pins.get(k) != v]
        if bad:
            v1.append(dict(run_id=rid, mismatched=bad))
    h5 = {}
    for h in headers:
        for f, s in (h.get('endf_h5') or {}).items():
            h5.setdefault(f, set()).add(json.dumps(s, sort_keys=True))
            if (s or {}).get('status') not in H5_ACCEPTED_STATUSES:
                v1.append(dict(driver=h.get('source'), mismatched=[f'endf_h5 {f}']))
    checks['V1'] = dict(passed=not v1, failures=v1, endf_h5={f: sorted(v) for f, v in h5.items()})
    # --- V2, V3, V4, V6 (P5c's) ------------------------------------------------
    errors, excl = mfp._unit_checks(runs, checks)
    _v4_recomputed(runs, checks)
    # --- readings ---------------------------------------------------------------
    readings, readings_p5c_rho = {}, {}
    M = max(int(r['meta']['mesh_M']) for r in runs.values())
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        a = r['arrays']
        if a is None or u['kind'] != 'ker':
            continue
        fuel = u['fuel']
        readings[rid] = run_readings(a, curves[fuel], e3s[fuel], fuel=fuel,
                                     power=float(u['power_MW']), static=False, excluded=set())
        if CARD_SETS[u['physics']][0]:
            alt = dict(a, K_rho=a['K_rho_p5c'])
            readings_p5c_rho[rid] = run_readings(alt, curves[fuel], e3s[fuel], fuel=fuel,
                                                 power=float(u['power_MW']), static=False,
                                                 excluded=set())
    # --- V5 over every set's (M, M/2) pairs --------------------------------------
    series = tuple(sorted({r['meta']['unit']['series'] for r in runs.values()
                           if r['meta']['unit']['kind'] == 'ker'}))
    checks['V5'] = mfp._v5_check(runs, readings, M, series, ())
    # --- V7 completeness ------------------------------------------------------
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
            rec = entry.get('record') or {}
            if u['kind'] in ('sys', 'ker') and not rec.get('derived'):
                miss.append('derived')
            if u['kind'] == 'ker' and not rec.get('V10'):
                miss.append('V10 record')
        if u['kind'] == 'ker':
            arr = r['arrays'] or {}
            need = ['omega_T', 'thermal_above_omega_res', 'V10_pass', 'K_rho', 'K_rho_p5c']
            if u.get('plant') is not None:
                need += ['H_T', 'V8_pass']
            if CARD_SETS[u['physics']][0]:
                need += ['state_k_hot', 'state_last_change_K', 'state_rho_A_half']
                if u.get('plant') is not None:
                    need += ['state_sink_K', 'state_inlet_offset_K']
            if CARD_SETS[u['physics']][1] != 'none':
                need += ['dh_balance', 'deposited_power']
            miss += [k for k in need if k not in arr]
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
    plan_cfgs = {}
    for h in headers:
        for f, c in (h.get('configs') or {}).items():
            plan_cfgs.setdefault(f, c['path'])
    for f in fuels:
        plan_cfgs.setdefault(f, cfgs[f]['path'])
    lcs = {f: load_config(pth) for f, pth in sorted(plan_cfgs.items())}
    planned = {u.run_id for u in plan_physics(lcs, M)}
    missing = sorted(planned - set(runs))
    extra = sorted(set(runs) - planned)
    chunk_probs = mfp._chunk_set_failures(headers, len(planned))
    if chunk_probs:
        v7.append(dict(run_id=None, missing=chunk_probs))
    checks['V7'] = dict(passed=not v7 and not errors and not missing, failures=v7,
                        errors=sorted(errors), missing_run_ids=missing, unplanned_run_ids=extra,
                        n_planned=len(planned))
    # --- V8 the plant (plant units) ---------------------------------------------
    v8, v8vals, v8flags = [], {}, []
    v8_keys = ('H_T0', 'V8_balance_rel', 'V8_imag_H_T0', 'V8_primary_sum_rel',
               'V8_secondary_sum_rel')
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['kind'] != 'ker' or u.get('plant') is None or r['arrays'] is None:
            continue
        a = r['arrays']
        if any(k not in a for k in v8_keys):
            v8.append(dict(run_id=rid, reason='no V8 record'))
            continue
        v8vals[rid] = dict(H_T0=complex(a['H_T0']), balance_rel=float(a['V8_balance_rel']),
                           imag_H_T0=float(a['V8_imag_H_T0']),
                           primary_sum_rel=float(a['V8_primary_sum_rel']),
                           secondary_sum_rel=float(a['V8_secondary_sum_rel']))
        ok, bad = _v8_recomputed(a)
        if 'V8_pass' in a and bool(a['V8_pass']) != ok:
            v8flags.append(rid)
        if not ok:
            v8.append(dict(run_id=rid, values=v8vals[rid], failed=bad))
    checks['V8'] = dict(passed=not v8, failures=v8, n_runs=len(v8vals),
                        judged_from=('recomputed from the stored H_T0, V8_balance_rel, '
                                     'V8_primary_sum_rel and V8_secondary_sum_rel against '
                                     'the bounds in tols'),
                        stored_flag_disagreements=v8flags,
                        worst={k: max((v[k] for v in v8vals.values()), default=None)
                               for k in ('balance_rel', 'imag_H_T0', 'primary_sum_rel',
                                         'secondary_sum_rel')},
                        tols=dict(sum_rtol=mfp.V8_SUM_RTOL, imag=mfp.V8_IMAG_TOL,
                                  balance_rtol=mfp.V8_BALANCE_RTOL, range='0 <= H_T(0) < 1'))
    # --- V10 states and heat balances ----------------------------------------------
    v10, worst_last, worst_bal, v10flags, v10items = [], None, None, [], {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        a = r['arrays']
        if u['kind'] != 'ker' or a is None:
            continue
        if 'state_last_change_K' in a:
            x = float(a['state_last_change_K'])
            worst_last = x if worst_last is None else max(worst_last, x)
        if 'dh_balance' in a:
            x = abs(float(a['dh_balance']))
            worst_bal = x if worst_bal is None else max(worst_bal, x)
        bad = _v10_recomputed(u, a)
        if bad:
            v10.append(rid)
            v10items[rid] = bad
        if 'V10_pass' in a and bool(a['V10_pass']) != (not bad):
            v10flags.append(rid)
    checks['V10'] = dict(passed=not v10, failures=v10, worst_last_change_K=worst_last,
                         failed_items=v10items, inlet_tol_K=HOLD_TOL_K,
                         judged_from=('recomputed from the stored state_last_change_K, '
                                      'dh_balance and state_inlet_K (plant states) against '
                                      'the tolerances'),
                         stored_flag_disagreements=v10flags,
                         worst_balance=worst_bal, last_change_tol_K=V10_LAST_CHANGE_K,
                         balance_tol=V10_BALANCE,
                         definition=('every at-power state converged with a last change <= '
                                     '1e-10 K; every decay-heat balance |c + l + d - 1| <= 1e-12 '
                                     "(the kernel's record['decay_heat']['steady']); every plant "
                                     'state with its inlet held, |T_in| <= 1e-12 K (owner ruling '
                                     '2026-11-17)'))
    # --- V11 the P5c and P6c summaries --------------------------------------------
    c5, p5c = _summary_record(args.p5c_summary, P5C_SUMMARY_SHA256, 'p5c')
    c6, p6c = _summary_record(args.p6c_summary, P6C_SUMMARY_SHA256, 'p6c')
    checks['V11'] = dict(passed=c5['passed'] and c6['passed'], p5c=c5, p6c=c6)
    # --- reported: changes against P5c / P6c ---------------------------------------
    ref_M = mfp.P5C_MESH
    changes, changes_alt = {}, {}
    for rid in sorted(readings):
        u = runs[rid]['meta']['unit']
        if u['mesh_role'] != 'M':
            continue
        ref = p6c if u.get('plant') is not None else p5c
        refid = _reference_id(u, ref_M)
        B = reading_values(None if ref is None else ref.get('readings', {}).get(refid))
        rows = change_rows(reading_values(readings[rid]), B)
        changes[rid] = dict(reference=('P6c' if u.get('plant') is not None else 'P5c'),
                            reference_run=refid, set=u['physics'], series=u['series'],
                            fuel=u['fuel'], power_MW=u['power_MW'], r_T=u['r_T'],
                            plant=u.get('plant'), rows=rows)
        if rid in readings_p5c_rho:
            changes_alt[rid] = dict(changes[rid], rows=change_rows(
                reading_values(readings_p5c_rho[rid]), B), normalization='P5c rho_A')
    largest = {}
    for ser in sorted({c['series'] for c in changes.values()}):
        sel = [(rid, row) for rid, c in changes.items() if c['series'] == ser
               for row in c['rows'] if 'change' in row]
        per = {}
        for cls in ('gain_band', 'phase_band', 'omega_pk', 'dip_frequency', 'dip_ratio', 'T_pk'):
            cand = [(abs(row['change']), rid, row) for rid, row in sel if row['kind'] == cls]
            if not cand:
                per[cls] = None
                continue
            mag, rid, row = max(cand, key=lambda t: t[0])
            per[cls] = dict(abs_change=mag, run_id=rid, key=row['key'], unit=row['unit'],
                            phrase=row['phrase'],
                            n_above=sum(1 for _, _, r_ in cand if r_['phrase'] == PHRASE_ABOVE),
                            n_formed=len(cand))
        largest[ser] = per
    states, heat = {}, {}
    for rid, r in sorted(runs.items()):
        a = r['arrays']
        if a is None or r['meta']['unit']['kind'] != 'ker':
            continue
        if 'state_k_hot' in a:
            states[rid] = dict(
                flux_change_over_max=float(a['state_flux_change_over_max']),
                flux_change_pointwise=float(a['state_flux_change_pointwise']),
                k_hot_over_k_iso_minus_1=float(a['state_k_hot_over_k_iso_minus_1']),
                inlet_K=float(a['state_inlet_K']), outlet_K=float(a['state_outlet_K']),
                graphite_max_K=float(np.max(a['state_graphite_K'])),
                iterations=int(a['state_iterations']),
                last_change_K=float(a['state_last_change_K']),
                rho_A_state=float(a['rho_A']), rho_A_p5c=float(a['rho_A_p5c']),
                rho_A_state_over_p5c_minus_1=float(a['rho_A'])/float(a['rho_A_p5c']) - 1.0,
                inlet_offset_K=float(a['state_inlet_offset_K']),
                sink_K=(float(a['state_sink_K']) if 'state_sink_K' in a else None),
                inlet_hold_solves=(int(a['state_inlet_hold_solves'])
                                   if 'state_inlet_hold_solves' in a else None))
        if 'dh_core' in a:
            heat[rid] = dict(core=float(a['dh_core']), loop=float(a['dh_loop']),
                             discharged=float(a['dh_discharged']),
                             balance=float(a['dh_balance']),
                             total_fraction=float(a['dh_total_fraction']))
    passed = all(c['passed'] for c in checks.values())
    smoke = any(bool(r['meta'].get('smoke')) for r in runs.values())
    of_record, of_record_source = _of_record(smoke, headers, args.chunk_records,
                                             args.overlap_gather)
    summary = dict(record='p5-physics-summary', schema=SCHEMA_P5,
                   script_sha256=_sha256_file(Path(__file__).resolve()),
                   compare_script_sha256=_sha256_file(Path(mfc.__file__).resolve()),
                   plant_script_sha256=_sha256_file(Path(mfp.__file__).resolve()),
                   commits=sorted({r['meta']['commit'] for r in runs.values()}),
                   tree_dirty=sorted({bool(r['meta']['tree_dirty']) for r in runs.values()}),
                   smoke=smoke, of_record=of_record,
                   of_record_source=of_record_source, mesh_M=M,
                   host_labels=sorted({str(h.get('host_label')) for h in headers}),
                   blas_kernels=sorted({str(h.get('blas_kernel')) for h in headers}),
                   gateway=[dict(source=h.get('source'), chunk=h.get('chunk'),
                                 worker=h.get('gateway_worker'),
                                 kernel_probed=h.get('gateway_kernel_probed'),
                                 env_h8=h.get('gateway_env_h8')) for h in headers],
                   checks=checks, passed=passed, readings=readings,
                   readings_p5c_rho=readings_p5c_rho, changes=changes,
                   changes_p5c_rho=changes_alt, largest_change=largest, states=states,
                   heat_fractions=heat, floors=CARD_FLOORS, phrases=[PHRASE_BELOW, PHRASE_ABOVE],
                   expectations=dict(CARD_EXPECTATIONS, text=(
                       'Stated first, item 1: decay heat at most 0.013 decade of band-median '
                       'gain (lumped point-kinetics probe); the self-consistent state at most '
                       '0.009 decade (hand estimate)')),
                   n_runs=len(runs), physics=dict(path=phys['path'], sha256=phys['sha256']),
                   configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                            for f, lc in cfgs.items()},
                   plant=dict(path=plant['path'], sha256=plant['sha256']),
                   reference=('changes at mesh M against P5c m1 (N4096, same fuel, power, r_T) '
                              'or P6c p1 (N4096, plant runs) from the pinned summaries; '
                              'unambiguous views; decade = log10 change, phase in deg'),
                   reported_not_judged=('P5 is reported: only V1-V8, V10 and V11 are judged; '
                                        'no verdict on the MSRE or on E1'))
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(_jsonify(summary), indent=1, sort_keys=True)
                                    + '\n', encoding='utf-8')
    for name, c in checks.items():
        print(f'{name} {"pass" if c["passed"] else "FAIL"}', flush=True)
    return 0 if passed else 1


# ===========================================================================
# CLI
# ===========================================================================
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_feedback_physics.py',
        description='MSRE comparison rerun with the at-power state and decay heat (card '
                    'TASK-20261111-01 P5). Exit 0 every validity check passes, 1 one fails '
                    '(records written), 2 invalid input or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='run the P5 matrix (or --only a subset, or one --chunk)')
    run.add_argument('--physics', default=SHIPPED_PHYSICS, metavar='FILE',
                     help=f'the physics config (format {PHYSICS_FORMAT}; default '
                          f'{SHIPPED_PHYSICS})')
    run.add_argument('--config', action='append', default=None,
                     help='model config (repeatable; default both shipped configs)')
    run.add_argument('--output-dir', required=True,
                     help='fresh directory under 00runs/ (chunk mode: the gateway {out})')
    run.add_argument('--host-label', default=None, metavar='TEXT',
                     help="host description (never its host name; the literal 'owl' accepted)")
    run.add_argument('--jobs', type=int, default=None, help='processes (default 1)')
    run.add_argument('--only', default=None, help='run only ids matching this glob')
    run.add_argument('--mesh', type=int, default=None, help=f'mesh M (only {P5_MESH})')
    run.add_argument('--cells', type=int, default=None,
                     help='smoke run at M = N cells (never of record)')
    run.add_argument('--chunk', default=None, metavar='i/N',
                     help='gateway chunk mode: the i-th of N contiguous blocks of the plan; '
                          'NOISEDT_GW_PROCS processes, NOISEDT_GW_THREADS = 1, host label '
                          'NOISEDT_GW_WORKER_LABEL, tree NOISEDT_GW_TREE; no --jobs, '
                          '--host-label or --only; writes chunk-driver.json')
    sm = sub.add_parser('summary', help='judge V1-V8, V10, V11 and report the changes')
    sm.add_argument('--runs', nargs='+', required=True, help='run directories')
    sm.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    sm.add_argument('--physics', default=SHIPPED_PHYSICS, metavar='FILE',
                    help='the physics config (pins compared, V1)')
    sm.add_argument('--p5c-summary', required=True, metavar='DIR',
                    help='the P5c summary directory of record (sha256 checked, V11)')
    sm.add_argument('--p6c-summary', required=True, metavar='DIR',
                    help='the P6c summary directory of record (sha256 checked, V11)')
    sm.add_argument('--chunk-records', nargs='*', default=None, metavar='FILE',
                    help='gateway chunk-manifest.json (or chunk-driver.json) files of a farmed run')
    sm.add_argument('--overlap-gather', default=None, metavar='FILE',
                    help="the farmed run's overlap gather.json (pytest_job gather with the owl "
                         'overlap); a farmed set is of record only by its passing overlap')
    ts = sub.add_parser('tolerance-spec', help='write the owl-overlap tolerance spec')
    ts.add_argument('--out', required=True, help='fresh file under 00runs/')
    args = parser.parse_args(argv)
    try:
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
