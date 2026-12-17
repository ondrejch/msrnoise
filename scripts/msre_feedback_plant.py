#!/usr/bin/env python3
"""The 1-D MSRE model with E1's plant return against the published MSRE
frequency responses (card TASK-20261027-03, phase P6c).

This script carries the P6c run; the P5c comparison stays in
``scripts/msre_feedback_compare.py``, which it imports unchanged (that file
is pinned by sha256 elsewhere, so P6c adds no line to it). Everything P5c
defines (the 1-D model, the configs, the digitized sources, the units sys
and v6, the grids and the reading functions R1-R5) is used as is.

``run --plant FILE`` (``configs/feedback/msre_plant.yaml``, format
``msrnoise-msre-plant/1``, transcribed in P6a) replaces the pure-delay
return fraction r_T by E1's reference plant (``feedback.PlantReturn``, D12)
with its values as transcribed (the 10 MW air side at every power) and
runs the P6c matrix at M = 4096 (schema ``msrnoise.feedback.msre_compare.p6c``,
80 units): per fuel and mesh (4096, 2048) ``sys`` and ``v6`` (V2, V3, V6),
``p1__<fuel>__P<p>__N<n>`` at 1, 5, 8 MW (G1) and, for 235U,
``p2__235U__P<p>__N<n>`` at P5c's period powers (G2); at 4096 the
sensitivities ``s6__<fuel>__P<p>__mix0|mix5__N4096`` (mixing pot 0 s and
5 s, the hot-leg delay changed by the same amount; E1 Fig. 15),
``s7__...`` (nodes=1) and ``s8__...`` (the primary lumps with the primary
heat-capacity rate the source implies, P6a PI-5, in the plant equations
only). The core model is P5c's (Wc = 3.6e+5 W/K); r_T is not used and
nothing is tuned.

A P6c manifest holds the unit's identity only (no computed value, time or
host-dependent pin); the record bodies, the ENDF h5 pin, the host label and
the environment are in the driver record. ``--chunk i/N`` runs the i-th of
N contiguous blocks of the plan as a gateway chunk (driver convention
P2b.1: ``NOISEDT_GW_PROCS`` processes, ``NOISEDT_GW_THREADS`` = 1, the host
label ``NOISEDT_GW_WORKER_LABEL``, the tree ``NOISEDT_GW_TREE``; no
``--jobs``, ``--host-label`` or ``--only``) and writes ``chunk-driver.json``.
Otherwise ``--jobs N``, ``--host-label TEXT`` (P5c's rule), ``--only GLOB``,
``--cells N`` (a smoke run, never of record) and a fresh ``--output-dir``
under ``00runs/``, as P5c's ``run``.

``summary --runs DIR... --p5c-summary DIR [--chunk-records FILE...]
--output-dir DIR`` judges V1-V7 by P5c's code and thresholds (V5 over the
p1 and p2 pairs), V8 (residence sums 16.73 s and 21.48 s within 1e-9
relative, ``|Im H_T(0)| <= 1e-12``, ``0 <= H_T(0) < 1``, the DC heat balance
within 1e-12) and V9 (the P5c summary's sha256 is that of record), and
writes R1-R5 and R7 by P5c's code with the plant run in the place of an r_T
run, and R8: for every R1 band median, omega_pk, dip frequency, dip ratio
and T_pk reading the plant value beside P5c's three r_T values with the
phrase "closer than every return fraction", "farther than every return
fraction" or "within the range of the return fractions" (distance from the
source; floors 0.015 decade, 2 deg, 0.01 decade in omega), and the counts
per class. R0 and R6 are not rerun. V1 also fails a driver record whose
``endf_h5`` block is absent, not a mapping, or empty, and V7 lists it among
the driver keys. The summary records each driver's ``compare_script_sha256``
beside this tree's compare module (``compare_module``, with
``compare_differs`` per driver), reported and not judged.

Exit codes: ``run`` 0 every validity check of its units passes, 1 one fails
(records written), 2 invalid input or any other error; ``summary`` 0 V1-V9
pass, 1 one fails (summary written), 2 otherwise. The readings are recorded
either way (reported, not judged; OQ-7).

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
from msre_feedback_compare import (  # noqa: E402
    H5_ACCEPTED_STATUSES, MW, OWL_LABEL, SHIPPED_CONFIGS, V3_TOL, V4_TOL, V6_TOL, V6_FROM,
    FLOORS, MESH_LADDER, UsageError, Unit, _jsonify, _num, _num_text, _rt_text, _scrub,
    _sha256_bytes, _sha256_file, _slim, _system_key, _now, check_host_label, load_config,
    load_digitized, source_curves, e3_source, run_readings, r4_readings, wrap_deg)
from msrnoise import feedback, time_domain  # noqa: E402

_REPO = mfc._REPO

# --- P6c (card P6c, fixed before any plant run) -------------------------------
SCHEMA_P6C = 'msrnoise.feedback.msre_compare.p6c'
PLANT_FORMAT = 'msrnoise-msre-plant/1'
PLANT_FIELDS = ('mixing_s', 'hot_leg_delay_s', 'cold_leg_delay_s', 'hx_primary_residence_s',
                'hx_primary_hA_W_per_K', 'hx_metal_capacity_J_per_K', 'hx_secondary_hA_W_per_K',
                'hx_secondary_residence_s', 'secondary_capacity_rate_W_per_K',
                'secondary_hot_delay_s', 'secondary_cold_delay_s', 'rad_coolant_residence_s',
                'rad_coolant_hA_W_per_K', 'rad_metal_capacity_J_per_K', 'rad_air_hA_W_per_K',
                'air_capacity_rate_W_per_K')
PLANT_PAIRS = ('hx_primary_residence_s', 'hx_primary_hA_W_per_K', 'hx_secondary_hA_W_per_K',
               'hx_secondary_residence_s', 'rad_coolant_residence_s', 'rad_coolant_hA_W_per_K')
PLANT_VARIANTS = ('primary', 'mix0', 'mix5', 'wc_source')
S6_MIXING_S = {'mix0': 0.0, 'mix5': 5.0}   # E1 Fig. 15; hot-leg delay shifted by the same amount
P6C_POWERS_MW = (1.0, 5.0, 8.0)            # p1, s6-s8
P5C_SUMMARY_SHA256 = '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'  # F-5
P5C_MESH = 4096
V8_SUM_RTOL = 1.0e-9
V8_IMAG_TOL = 1.0e-12
V8_BALANCE_RTOL = 1.0e-12
R8_FLOORS = dict(gain=0.015, phase=2.0, omega=0.01)
R8_PHRASES = ('closer than every return fraction', 'farther than every return fraction',
              'within the range of the return fractions')
R8_RT = (0.0, 0.5, 1.0)
CHUNK_DRIVER = 'chunk-driver.json'
DRIVER_NAME = 'scripts/msre_feedback_plant.py'
_WORKER_RE = re.compile(r'^necluster worker \d+$')


def thermal_model_plant(dm: dict, power_MW: float, plant, *, nodes='cells') -> feedback.ThermalModel:
    """P5c's thermal model (Wc = 3.6e+5 W/K at every power, M_f = Wc x 8.46 s)
    with the plant return in place of r_T (loop_return_fraction_T = 0.0)."""
    return feedback.ThermalModel(power_W=float(power_MW)*MW,
                                 salt_heat_capacity_J_per_K=dm['salt_heat_capacity_J_per_K'],
                                 graphite_heat_capacity_J_per_K=dm['graphite_heat_capacity_J_per_K'],
                                 conductance_W_per_K=dm['conductance_W_per_K'],
                                 salt_power_fraction=dm['salt_power_fraction'],
                                 loop_return_fraction_T=0.0, nodes=nodes, plant=plant)



# ===========================================================================
# the plant, the plan, the P6c records and the P6c summary
# ===========================================================================
@dataclass(frozen=True, eq=False)
class SourceRatePlant(feedback.PlantReturn):
    """Sensitivity s8 (card P6c, OQ-46): E1's plant (D12) whose primary lumps
    take the primary heat-capacity rate the source implies (P6a PI-5,
    ``pi5.primary_capacity_rate_source_W_per_K``: hA(fuel, total)/n_2) in
    place of the core's Wc, in the plant equations only; the core's Wc and
    M_f are unchanged (the kernel's loop entry stays -Wc/(w_0 M_f) H_T)."""
    primary_capacity_rate_W_per_K: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        v = self.primary_capacity_rate_W_per_K
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) \
                or not v > 0:
            raise ValueError(f'primary_capacity_rate_W_per_K must be finite and > 0, got {v!r}')
        object.__setattr__(self, 'primary_capacity_rate_W_per_K', float(v))

    def response(self, omega_rad_s, Wc_W_per_K) -> dict:
        return super().response(omega_rad_s, self.primary_capacity_rate_W_per_K)

    def describe(self) -> dict:
        d = super().describe()
        d['s8'] = ('primary lumps with the primary heat-capacity rate the source implies '
                   '(primary_capacity_rate_W_per_K), in the plant equations only; the core Wc '
                   'is unchanged')
        return d


def plant_primary_rate(plant, Wc_core: float) -> float:
    """The primary heat-capacity rate the plant equations use."""
    if isinstance(plant, SourceRatePlant):
        return plant.primary_capacity_rate_W_per_K
    return float(Wc_core)


def plant_secondary_sum(plant) -> float:
    """t21 + t22 + d3 + tr1 + tr2 + d4 (s): the secondary loop transit."""
    t21, t22 = plant.hx_secondary_residence_s
    tr1, tr2 = plant.rad_coolant_residence_s
    return t21 + t22 + plant.secondary_hot_delay_s + tr1 + tr2 + plant.secondary_cold_delay_s


def load_plant(path) -> dict:
    """The checked plant file (format msrnoise-msre-plant/1) and the P6c
    plant variants: 'primary' (as transcribed), 'mix0' and 'mix5' (s6: the
    mixing pot 0 s and 5 s, the hot-leg delay changed by the same amount),
    'wc_source' (s8). STOP-C2: a mixing pot recorded outside the 16.73 s
    refuses (exit 2)."""
    p = Path(path)
    if not p.is_absolute():
        p = (_REPO / p) if not p.exists() else p.resolve()
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'plant {path}: unreadable: {exc}') from exc
    try:
        d = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise UsageError(f'plant {path}: not YAML: {exc}') from exc
    if not isinstance(d, dict) or d.get('format') != PLANT_FORMAT:
        raise UsageError(f'plant {path}: format must be {PLANT_FORMAT!r}')
    fields = d.get('fields')
    if not isinstance(fields, dict):
        raise UsageError(f'plant {path}: fields must be a mapping')
    unknown, missing = set(fields) - set(PLANT_FIELDS), set(PLANT_FIELDS) - set(fields)
    if unknown or missing:
        raise UsageError(f'plant {path}: fields unknown {sorted(unknown)}, missing '
                         f'{sorted(missing)} (the 16 D12 fields)')
    kw, status = {}, {}
    for name in PLANT_FIELDS:
        f = fields[name]
        if not isinstance(f, dict) or 'si' not in f:
            raise UsageError(f'plant {path}: fields.{name} needs si')
        if f.get('status') not in ('printed', 'derived'):
            raise UsageError(f'plant {path}: fields.{name}.status must be printed or derived '
                             '(a null field: STOP-A1, no comparison of record)')
        status[name] = f['status']
        si = f['si']
        if name in PLANT_PAIRS:
            if not isinstance(si, list) or len(si) != 2:
                raise UsageError(f'plant {path}: fields.{name}.si must be a list of two numbers')
            kw[name] = tuple(_num(x, f'plant fields.{name}.si[{i}]', nonneg=True)
                             for i, x in enumerate(si))
        else:
            kw[name] = _num(si, f'plant fields.{name}.si', nonneg=True)
    pi4 = d.get('pi4') or {}
    try:
        ref_p = _num(pi4['primary']['reference_s'], 'plant pi4.primary.reference_s', positive=True)
        ref_s = _num(pi4['secondary']['reference_s'], 'plant pi4.secondary.reference_s',
                     positive=True)
        inside = pi4['primary']['mixing_pot_inside_reference']
        wc_src = _num((d.get('pi5') or {})['primary_capacity_rate_source_W_per_K'],
                      'plant pi5.primary_capacity_rate_source_W_per_K', positive=True)
    except (KeyError, TypeError) as exc:
        raise UsageError(f'plant {path}: pi4/pi5 entry missing: {exc}') from exc
    if inside is not True:
        raise UsageError(f'plant {path}: STOP-C2: P6a recorded the mixing pot outside the '
                         '16.73 s (the residence rule needs an owner ruling)')
    plants = {}
    try:
        plants['primary'] = feedback.PlantReturn(**kw)
        for v, tau_m in S6_MIXING_S.items():
            kv = dict(kw)
            kv['mixing_s'] = tau_m
            kv['hot_leg_delay_s'] = kw['hot_leg_delay_s'] + kw['mixing_s'] - tau_m
            plants[v] = feedback.PlantReturn(**kv)
        plants['wc_source'] = SourceRatePlant(**kw, primary_capacity_rate_W_per_K=wc_src)
    except ValueError as exc:
        raise UsageError(f'plant {path}: {exc}') from exc
    try:
        rel = p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    return dict(path=rel or _scrub(str(p)), abspath=str(p), sha256=_sha256_bytes(raw),
                fields=kw, status=status, plants=plants, wc_source_W_per_K=wc_src,
                references=dict(primary_s=ref_p, secondary_s=ref_s))


def v8_values(plant, Wc_core: float, references: dict) -> dict:
    """V8 (card P6c) of one plant: the residence sums against 16.73 s and
    21.48 s (1e-9 relative), |Im H_T(0)| <= 1e-12, 0 <= H_T(0) < 1, and the
    DC heat balance Wc_p (1 - H_T(0)) = hA_air (1 - q) ThR(0) within 1e-12
    relative (Wc_p the plant's primary rate)."""
    r0 = plant.response(0.0, Wc_core)
    H = complex(r0['H_T'])
    wc_p = plant_primary_rate(plant, Wc_core)
    lhs = wc_p*(1.0 - H)
    rhs = plant.rad_air_hA_W_per_K*(1.0 - plant.q)*complex(r0['ThR'])
    den = max(abs(lhs), abs(rhs))
    bal = 0.0 if den == 0 else abs(lhs - rhs)/den
    sp_, ss_ = plant.residence_sum_s, plant_secondary_sum(plant)
    rp = abs(sp_/references['primary_s'] - 1.0)
    rs = abs(ss_/references['secondary_s'] - 1.0)
    checks = dict(primary_sum=rp <= V8_SUM_RTOL, secondary_sum=rs <= V8_SUM_RTOL,
                  imag=abs(H.imag) <= V8_IMAG_TOL, range=bool(0.0 <= H.real < 1.0),
                  balance=bal <= V8_BALANCE_RTOL)
    return dict(H_T0=H, primary_sum_s=sp_, secondary_sum_s=ss_, primary_sum_rel=rp,
                secondary_sum_rel=rs, imag_H_T0=abs(H.imag), balance_rel=bal,
                balance_lhs=lhs, balance_rhs=rhs, primary_rate_W_per_K=wc_p,
                checks=checks, passed=bool(all(checks.values())))


@dataclass(frozen=True)
class PlantUnit(Unit):
    """A P6c unit (card P6c): ``plant`` names the plant variant of a kernel
    unit ('primary', 'mix0', 'mix5', 'wc_source'), None for sys and v6."""
    plant: str | None = None


def _period_set(cfg: dict, curves: list) -> list:
    return sorted(set(cfg['period_powers_MW']) | set(
        e['x'] for c in curves if c['figure'] == 'e2_fig12'
        and c['set_kind'] == 'points' for e in c['entries']))


def plan_plant(cfgs: dict, curves_by_fuel: dict, M: int) -> list:
    """The P6c matrix (card P6c "Matrix"): per fuel and mesh (M, M/2) the
    sys and v6 units, p1 at 1, 5, 8 MW (G1) and p2 at P5c's period set (G2,
    configs with a period set); at M the sensitivities s6 (mixing pot 0 s
    and 5 s), s7 (nodes=1) and s8 (the source's primary capacity rate) at
    1, 5, 8 MW. Every kernel unit has the plant; r_T is not used."""
    units = []
    half = M//2
    for fuel, lc in cfgs.items():
        cfg = lc['cfg']
        for n, role in ((M, 'M'), (half, 'M/2')):
            units.append(PlantUnit(f'sys__{fuel}__N{n}', 'sys', 'sys', fuel, n, role))
            units.append(PlantUnit(f'v6__{fuel}__N{n}', 'v6', 'v6', fuel, n, role, power_MW=0.0))
            for P in P6C_POWERS_MW:
                units.append(PlantUnit(f'p1__{fuel}__P{_num_text(P)}__N{n}', 'ker', 'p1', fuel, n,
                                       role, power_MW=P, plant='primary'))
            if cfg['period_powers_MW'] is not None:
                for P in _period_set(cfg, curves_by_fuel[fuel]):
                    units.append(PlantUnit(f'p2__{fuel}__P{_num_text(P)}__N{n}', 'ker', 'p2',
                                           fuel, n, role, power_MW=float(P), grid='G2',
                                           plant='primary'))
        for P in P6C_POWERS_MW:
            tail = f'__P{_num_text(P)}'
            for v in S6_MIXING_S:
                units.append(PlantUnit(f's6__{fuel}{tail}__{v}__N{M}', 'ker', 's6', fuel, M, 'M',
                                       power_MW=P, plant=v))
            units.append(PlantUnit(f's7__{fuel}{tail}__N{M}', 'ker', 's7', fuel, M, 'M',
                                   power_MW=P, nodes=1, plant='primary'))
            units.append(PlantUnit(f's8__{fuel}{tail}__N{M}', 'ker', 's8', fuel, M, 'M',
                                   power_MW=P, plant='wc_source'))
    ids = [u.run_id for u in units]
    if len(set(ids)) != len(ids):
        raise RuntimeError('duplicate run ids in the plan')
    return units


def parse_chunk(text, n_units: int) -> tuple[int, int]:
    m = re.fullmatch(r'(\d+)/(\d+)', str(text or ''))
    if not m:
        raise UsageError(f'--chunk must be i/N, got {text!r}')
    i, n = int(m.group(1)), int(m.group(2))
    if n < 1 or not 0 <= i < n:
        raise UsageError(f'--chunk needs 0 <= i < N, got {text!r}')
    if n > n_units:
        raise UsageError(f'--chunk N = {n} exceeds the {n_units} units')
    return i, n


def chunk_block(n_units: int, i: int, n: int) -> range:
    """The i-th of n contiguous blocks; the first n_units mod n one longer
    (gateway driver convention P2b.1)."""
    base, extra = divmod(n_units, n)
    lo = i*base + min(i, extra)
    hi = lo + base + (1 if i < extra else 0)
    return range(lo, hi)


def _unit_pins_p6c(u: Unit, st: dict) -> dict:
    """P6c pins: host-independent only (the ENDF h5 status goes into the
    driver record, so the owl overlap compares the manifests bitwise)."""
    lc = st['configs'][u.fuel]
    digs = st['digitized'][u.fuel]
    pl = st['plant']
    return dict(config=lc['path'], config_sha256=lc['sha256'],
                digitized={d['name']: d['sha256'] for d in digs},
                pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs},
                plant=dict(path=pl['path'], sha256=pl['sha256']))


def _case_sha256_p6c(u: Unit, st: dict) -> str:
    """sha256 of the canonical JSON of a P6c unit's model specification
    (unit, derived model and, for a kernel unit, the plant variant)."""
    dm = st['systems'][_system_key(u)]['derived']
    pname = getattr(u, 'plant', None)
    spec = dict(unit={k: getattr(u, k) for k in u.__dataclass_fields__ if k != 'run_id'},
                derived=dm,
                plant=(None if pname is None else st['plants'][pname].describe()))
    text = json.dumps(_jsonify(spec), sort_keys=True, separators=(',', ':'))
    return _sha256_bytes(text.encode())


def _meta_p6c(u: Unit, st: dict, keys: list) -> dict:
    """A P6c manifest: identity only (no computed value, time or host)."""
    return dict(record='p6c-run', schema=SCHEMA_P6C, run_id=u.run_id,
                unit={k: getattr(u, k) for k in u.__dataclass_fields__},
                case_sha256=_case_sha256_p6c(u, st), pins=_unit_pins_p6c(u, st),
                commit=st['ident']['commit'], tree=st['ident']['tree'],
                tree_dirty=st['ident']['dirty'], script_sha256=st['script_sha256'],
                smoke=st['smoke'], mesh_M=st['M'], npz_keys=sorted(keys),
                criteria=dict(V3_tol=V3_TOL, V4_tol=V4_TOL, V6_tol=V6_TOL,
                              V6_judged_from_rad_s=V6_FROM, V8_sum_rtol=V8_SUM_RTOL,
                              V8_imag_tol=V8_IMAG_TOL, V8_balance_rtol=V8_BALANCE_RTOL),
                record_body_in='driver record (runs[].record)')


def _chunk_env() -> tuple[int, str]:
    """Chunk mode (gateway driver convention P2b.1): NOISEDT_GW_PROCS
    processes of NOISEDT_GW_THREADS = 1 thread, the host labeled
    NOISEDT_GW_WORKER_LABEL, the tree NOISEDT_GW_TREE."""
    try:
        procs = int(os.environ.get('NOISEDT_GW_PROCS', ''))
    except ValueError:
        raise UsageError('--chunk needs NOISEDT_GW_PROCS (an integer)') from None
    if procs < 1:
        raise UsageError('NOISEDT_GW_PROCS must be >= 1')
    if os.environ.get('NOISEDT_GW_THREADS', '') != '1':
        raise UsageError('NOISEDT_GW_THREADS must be 1 (card: one thread per process)')
    label = os.environ.get('NOISEDT_GW_WORKER_LABEL', '').strip()
    if not (label == OWL_LABEL or _WORKER_RE.match(label)):
        raise UsageError('--chunk needs NOISEDT_GW_WORKER_LABEL ("necluster worker <i>" or '
                         '"owl")')
    if not os.environ.get('NOISEDT_GW_TREE'):
        raise UsageError('--chunk needs NOISEDT_GW_TREE (the bundled tree)')
    return procs, label


def _unit_checks(runs: dict, checks: dict) -> tuple[list, dict]:
    """V2, V3, V4 and V6 of the unit records (into ``checks``); returns the
    error run ids and the V6 exclusions per (fuel, n)."""
    errors = [rid for rid, r in runs.items() if r['meta'].get('status') != 'ok' or r['arrays'] is None]
    v2 = [rid for rid, r in runs.items() if r['meta']['unit']['kind'] == 'sys' and r['arrays']
          is not None and not bool(r['arrays']['V2_pass'])]
    v3 = [rid for rid, r in runs.items() if r['meta']['unit']['kind'] == 'sys' and r['arrays']
          is not None and not bool(r['arrays']['V3_pass'])]
    v4 = [rid for rid, r in runs.items() if r['meta']['unit']['kind'] in ('ker', 'r6')
          and r['arrays'] is not None and not bool(r['arrays']['V4_pass'])]
    v6 = [rid for rid, r in runs.items() if r['meta']['unit']['kind'] == 'v6' and r['arrays']
          is not None and not bool(r['arrays']['V6_pass'])]
    v2 += [e for e in errors if runs[e]['meta']['unit']['kind'] == 'sys']
    checks['V2'] = dict(passed=not v2, failures=sorted(v2))
    checks['V3'] = dict(passed=not v3, failures=v3, tol=V3_TOL, values={
        rid: dict(alpha_rel_salt=float(r['arrays']['alpha_rel_salt']),
                  alpha_rel_graphite=float(r['arrays']['alpha_rel_graphite']),
                  rho_A_rel_diff=float(r['arrays']['rho_A_rel_diff']),
                  judged_alpha=bool(r['arrays']['V3_judged']))
        for rid, r in runs.items() if r['meta']['unit']['kind'] == 'sys' and r['arrays'] is not None})
    be = [float(np.max(r['arrays']['backward_error'])) for r in runs.values()
          if r['meta']['unit']['kind'] in ('ker', 'r6') and r['arrays'] is not None]
    checks['V4'] = dict(passed=not v4, failures=v4, tol=V4_TOL,
                        worst=(max(be) if be else None), n_runs=len(be))
    # V6 exclusions per (fuel, n)
    excl, v6vals = {}, {}
    for rid, r in runs.items():
        if r['meta']['unit']['kind'] != 'v6' or r['arrays'] is None:
            continue
        a = r['arrays']
        key = (r['meta']['unit']['fuel'], int(r['meta']['unit']['n']))
        excl[key] = set(float(w) for w in a['omega'][a['excluded']])
        rel = a['rel_err']
        j = a['judged']
        v6vals[rid] = dict(worst_judged=(float(np.nanmax(rel[j])) if j.any() else None),
                           n_judged=int(j.sum()), n_failed=int(a['failed'].sum()),
                           excluded_below=[float(w) for w in a['omega'][a['excluded']]],
                           rel_at_excluded=[float(x) for x in rel[a['excluded']]])
    checks['V6'] = dict(passed=not v6, failures=v6, tol=V6_TOL, values=v6vals)
    return errors, excl


def _v5_check(runs: dict, readings: dict, M: int, g1_series: tuple, g2_series: tuple) -> dict:
    """V5 (mesh): every reading of the (M, M/2) pairs of the G1 series
    (R1 points, E3 phases, omega_pk, omega_dip, R) and the G2 series
    (omega_pk) within a quarter of its consistency band."""
    v5 = []
    pairs = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['kind'] != 'ker' or u['series'] not in g1_series + g2_series:
            continue
        key = (u['series'], u['fuel'], u['power_MW'], u['r_T'])
        pairs.setdefault(key, {})[u['mesh_role']] = rid
    v5_rows = []
    for key, pr in sorted(pairs.items(), key=lambda kv: json.dumps(kv[0])):
        if 'M' not in pr or 'M/2' not in pr or pr['M'] not in readings or pr['M/2'] not in readings:
            v5_rows.append(dict(pair=list(key), status='incomplete', runs=pr))
            v5.append(dict(pair=list(key), reason='a mesh of the pair is missing'))
            continue
        A, B = readings[pr['M']], readings[pr['M/2']]
        row = dict(pair=list(key), runs=pr, items=[], failures=[])
        if key[0] in g1_series:
            for ca, cb in zip(A['r1'], B['r1']):
                for pa, pb in zip(ca['points'], cb['points']):
                    if pa['excluded_v6'] or pb['excluded_v6']:
                        row['items'].append(dict(curve=ca['key'], omega=pa['omega'],
                                                 status='listed (V6-excluded at a mesh)'))
                        continue
                    if ca['quantity'] == 'gain':
                        d = abs(math.log10(pa['model']/pb['model']))
                        lim = 0.5*ca['u']
                    else:
                        d = abs(float(wrap_deg(pa['model'] - pb['model'])))
                        lim = 0.5*ca['u']
                    if d > lim:
                        row['failures'].append(dict(curve=ca['key'], omega=pa['omega'], d=d,
                                                    lim=lim))
                    else:
                        row['items'].append(dict(curve=ca['key'], omega=pa['omega'], d=d, lim=lim))
            for ta, tb in zip(A['e3'], B['e3']):
                d = abs(float(wrap_deg(ta['model_phase'] - tb['model_phase'])))
                lim = 0.5*ta['source_phase']['s']
                if d > lim:
                    row['failures'].append(dict(curve=ta['key'], omega=ta['omega'], d=d, lim=lim))
                else:
                    row['items'].append(dict(curve=ta['key'], omega=ta['omega'], d=d, lim=lim))
            mods = [(A['model']['peak'], B['model']['peak'], 'omega_pk'),
                    (A['model']['dip'], B['model']['dip'], 'omega_dip')]
        else:
            mods = [(A['model']['peak'], B['model']['peak'], 'omega_pk')]
        for ma, mb, name in mods:
            sa, sb = ma.get('status'), mb.get('status')
            if sa != sb:
                row['failures'].append(dict(item=name, status=[sa, sb]))
                continue
            if 'omega' in ma and 'omega' in mb and sa in ('peak', 'dip'):
                d = abs(math.log10(ma['omega']/mb['omega']))
                lim = 0.5*FLOORS['omega']
                (row['failures'] if d > lim else row['items']).append(dict(item=name, d=d, lim=lim))
            if name == 'omega_dip' and ma.get('R') is not None and mb.get('R') is not None:
                d = abs(math.log10(ma['R']/mb['R']))
                lim = 0.5*math.sqrt(3)*FLOORS['gain']
                (row['failures'] if d > lim else row['items']).append(dict(item='R', d=d, lim=lim))
        if row['failures']:
            v5.append(dict(pair=list(key), failures=row['failures'][:20],
                           n_failures=len(row['failures'])))
        ratios = [it['d']/it['lim'] for it in row['items'] if 'd' in it]
        v5_rows.append(dict(pair=list(key), runs=pr, n_judged=len(ratios) + len(
            [f for f in row['failures'] if 'd' in f]), n_listed=len([it for it in row['items']
                                                                     if 'status' in it]),
            n_failures=len(row['failures']),
            worst_ratio=max(ratios + [f['d']/f['lim'] for f in row['failures'] if 'd' in f],
                            default=None)))
    return dict(passed=not v5, failures=v5, pairs=v5_rows, n_pairs=len(pairs), mesh_M=M,
                next_mesh=(None if not v5 else
                           next((m for m in MESH_LADDER if m > M), 'stop for the owner')))


def _sensitivity_row(S: dict, P: dict, pid: str) -> dict:
    """R7 of one sensitivity run S against its primary run P: the change of
    each R1 band median (gain: factor; phase: difference), of omega_pk,
    omega_dip and R (factors)."""
    bands = {}
    for cs, cp in zip(S['r1'], P['r1']):
        for b in ('B1', 'B2', 'B3', 'B4'):
            bs, bp = cs['bands']['unambiguous'][b], cp['bands']['unambiguous'][b]
            if bs.get('n', 0) == 0 or bp.get('n', 0) == 0:
                continue
            if cs['quantity'] == 'gain':
                bands[f'{cs["key"]}@{b}'] = dict(factor=bs['g_med']/bp['g_med'])
            else:
                bands[f'{cs["key"]}@{b}'] = dict(difference_deg=bs['dphi_med'] - bp['dphi_med'])
    ms, mp = S['model'], P['model']
    mods = {}
    for name, a, b in (('omega_pk', ms['peak'], mp['peak']), ('omega_dip', ms['dip'], mp['dip'])):
        if 'omega' in a and 'omega' in b and a['status'] == b['status'] and a['status'] in ('peak', 'dip'):
            mods[name] = dict(factor=a['omega']/b['omega'])
        else:
            mods[name] = dict(status=[a['status'], b['status']])
    if ms['dip'].get('R') is not None and mp['dip'].get('R') is not None:
        mods['R'] = dict(factor=ms['dip']['R']/mp['dip']['R'])
    return dict(primary=pid, bands=bands, model=mods)


def _p6c_drivers(dirs, loaded: list, chunk_records) -> tuple[dict, list]:
    """run id -> (driver entry, driver header, source) over the run
    directories' driver records (``driver-*.json``, ``chunk-driver.json``)
    and the gateway chunk records (``chunk-manifest.json``, whose ``driver``
    is the chunk's ``chunk-driver.json``)."""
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
        if not isinstance(header, dict) or header.get('schema') != SCHEMA_P6C:
            raise UsageError(f'{src}: not a {SCHEMA_P6C} driver record')
        head = {k: v for k, v in header.items() if k != 'runs'}
        head['source'] = src
        headers.append(head)
        for entry in header.get('runs') or []:
            rid = entry.get('run_id')
            if rid in found:
                raise UsageError(f'run {rid} appears in two driver records')
            found[rid] = (entry, head)
    return found, headers


def _label_ok(label) -> bool:
    if label == OWL_LABEL or (isinstance(label, str) and _WORKER_RE.match(label)):
        return True
    try:
        check_host_label(label)
    except UsageError:
        return False
    return True


def _chunk_set_failures(headers: list, n_planned: int) -> list:
    """The chunk records of a farmed run: indices 0..N-1, each once, one N,
    and unit_count equal to the planned unit count."""
    chunked = [h for h in headers if h.get('chunk') is not None]
    if not chunked:
        return []
    probs = []
    parsed = []
    for h in chunked:
        m = re.fullmatch(r'(\d+)/(\d+)', str(h['chunk']))
        if not m:
            probs.append(f'chunk {h["chunk"]!r} is not i/N')
            continue
        parsed.append((int(m.group(1)), int(m.group(2))))
        if h.get('unit_count') != n_planned:
            probs.append(f'chunk {h["chunk"]}: unit_count {h.get("unit_count")!r} != '
                         f'{n_planned} planned')
    sizes = sorted({n for _, n in parsed})
    if len(sizes) > 1:
        probs.append(f'chunk counts differ: {sizes}')
    elif sizes and sorted(i for i, _ in parsed) != list(range(sizes[0])):
        probs.append(f'chunk indices {sorted(i for i, _ in parsed)} are not 0..{sizes[0] - 1} '
                     'each once')
    if len(chunked) != len(headers):
        probs.append('chunk and non-chunk driver records mixed')
    return probs


def _band_value(c: dict, band: str):
    b = c['bands']['unambiguous'][band]
    if b.get('n', 0) == 0:
        return None
    d = b['log10_g_med'] if c['quantity'] == 'gain' else b['dphi_med']
    return dict(d=float(d), consistent=bool(b['consistent']))


def aggregate_plant(runs: dict, readings: dict, M: int) -> dict:
    """The P5c by-r_T aggregation with the plant run in the place of an r_T
    run: per M1-type reading (p1 at mesh M) its consistency and signed
    discrepancy; R4 (T_pk, T_d) on p2 at mesh M."""
    out = {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['series'] != 'p1' or u['mesh_role'] != 'M' or rid not in readings:
            continue
        R = readings[rid]
        items = {}
        for c in R['r1']:
            for p in c['points']:
                items[f'{c["key"]}@{p["omega"]!r}'] = dict(
                    consistent=p['consistent'],
                    d=(p['log10_g'] if c['quantity'] == 'gain' else p['dphi']),
                    ambiguous=p['ambiguous'], excluded_v6=p['excluded_v6'])
            for band in ('B1', 'B2', 'B3', 'B4'):
                items[f'{c["key"]}@{band}'] = _band_value(c, band)
        for kind in ('r2', 'r3', 'r5'):
            for key, v in R[kind].items():
                x = v['unambiguous']
                if x.get('status') != 'ok':
                    items[f'{kind}:{key}'] = dict(status=x.get('status'), reason=x.get('reason'),
                                                  words=x.get('words'))
                    continue
                dd = dict(r2=x.get('log10_factor'), r3=x.get('log10_R_factor'),
                          r5=x.get('difference'))[kind]
                items[f'{kind}:{key}'] = dict(consistent=x['consistent'], d=dd,
                                              words=x.get('words'))
        for t in R['e3']:
            items[f'e3:{t["key"]}'] = dict(consistent=t['consistent'], d=t['dphi'])
        out[f'{u["fuel"]}@P{u["power_MW"]:g}'] = items
    r4 = {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['series'] != 'p2' or u['mesh_role'] != 'M' or rid not in readings:
            continue
        for row in readings[rid]['comparisons']:
            if row['variant'] != 'unambiguous' or row['status'] != 'ok':
                continue
            for name in ('T_pk', 'T_d'):
                x = row[name]
                r4[f'{row["key"]}@P{u["power_MW"]!r}:{name}'] = (
                    None if x['status'] != 'ok' else
                    dict(consistent=x['consistent'], d=x['log10_factor'], words=x['words']))
    out['r4'] = r4
    return out


def sensitivities_plant(runs: dict, readings: dict, M: int) -> dict:
    """R7 of P6c: s6 (mixing pot 0 s, 5 s), s7 (nodes=1) and s8 (the source's
    primary capacity rate) against the plant run p1 (mesh M, same fuel and
    power), by P5c's rule."""
    prim = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['series'] == 'p1' and u['mesh_role'] == 'M' and rid in readings:
            prim[(u['fuel'], u['power_MW'])] = rid
    out = {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['series'] not in ('s6', 's7', 's8') or rid not in readings:
            continue
        pid = prim.get((u['fuel'], u['power_MW']))
        if pid is None:
            out[rid] = dict(status='unavailable', reason='primary run missing')
            continue
        out[rid] = _sensitivity_row(readings[rid], readings[pid], pid)
    return out


def r8_item(kind: str, key: str, plant, per_rt: dict, floor: float, *, phase: bool) -> dict:
    """R8 of one reading: the plant value beside the three r_T values and the
    phrase by distance from the source (card P6c R8): closer than every
    return fraction (smaller than the smallest by more than the floor),
    farther (larger than the largest by more than the floor), else within
    the range. Formed only with the plant and all three r_T values. The
    planner's expectation: the reading 'moves' iff the plant's signed value
    differs from every r_T value by more than the floor."""
    row = dict(kind=kind, key=key, floor=floor, plant=plant,
               r_T={f'{rt:g}': per_rt.get(rt) for rt in R8_RT})
    absent = (['plant'] if plant is None else []) + [f'r_T = {rt:g}' for rt in R8_RT
                                                     if per_rt.get(rt) is None]
    if absent:
        row.update(phrase='not formed', reason='unavailable: ' + ', '.join(absent))
        return row
    dp = abs(plant['d'])
    ds = {rt: abs(per_rt[rt]['d']) for rt in R8_RT}
    if dp < min(ds.values()) - floor:
        phrase = R8_PHRASES[0]
    elif dp > max(ds.values()) + floor:
        phrase = R8_PHRASES[1]
    else:
        phrase = R8_PHRASES[2]
    diff = {rt: (float(wrap_deg(plant['d'] - per_rt[rt]['d'])) if phase
                 else plant['d'] - per_rt[rt]['d']) for rt in R8_RT}
    row.update(phrase=phrase, distance=dict(plant=dp, r_T={f'{rt:g}': v for rt, v in ds.items()}),
               plant_minus_r_T={f'{rt:g}': v for rt, v in diff.items()},
               moves=bool(all(abs(v) > floor for v in diff.values())))
    return row


R8_CLASSES = ('r1_gain_band', 'r1_phase_band', 'r2_omega_pk', 'r3_dip_frequency',
              'r3_dip_ratio', 'r4_T_pk')


def _r8_values(R: dict | None) -> dict:
    """{(class, key): dict(d, consistent)} of one run's readings (None where
    unavailable)."""
    out = {}
    if R is None:
        return out
    if 'r1' in R:
        for c in R['r1']:
            cls = 'r1_gain_band' if c['quantity'] == 'gain' else 'r1_phase_band'
            for band in ('B1', 'B2', 'B3', 'B4'):
                out[(cls, f'{c["key"]}@{band}')] = _band_value(c, band)
        for key, v in R['r2'].items():
            x = v['unambiguous']
            out[('r2_omega_pk', key)] = (dict(d=float(x['log10_factor']),
                                              consistent=bool(x['consistent']))
                                         if x.get('status') == 'ok' else None)
        for key, v in R['r3'].items():
            x = v['unambiguous']
            out[('r3_dip_frequency', key)] = (dict(d=math.log10(x['omega_factor']),
                                                   consistent=bool(x['omega_consistent']))
                                              if 'omega_factor' in x else None)
            out[('r3_dip_ratio', key)] = (dict(d=float(x['log10_R_factor']),
                                               consistent=bool(x['R_consistent']))
                                          if x.get('status') == 'ok' else None)
    if 'comparisons' in R:
        for row in R['comparisons']:
            if row['variant'] != 'unambiguous':
                continue
            k = f'{row["key"]}@P{row["power_MW"]!r}'
            x = row.get('T_pk') if row['status'] == 'ok' else None
            out[('r4_T_pk', k)] = (dict(d=float(x['log10_factor']), consistent=bool(x['consistent']))
                                   if x is not None and x.get('status') == 'ok' else None)
    return out


def _r8_floor(cls: str) -> tuple[float, bool]:
    if cls == 'r1_phase_band':
        return R8_FLOORS['phase'], True
    if cls in ('r2_omega_pk', 'r3_dip_frequency'):
        return R8_FLOORS['omega'], False
    return R8_FLOORS['gain'], False


def r8_readings(readings: dict, p5c: dict, M: int, fuels) -> dict:
    """R8: per reading the plant value (p1, p2 at mesh M) beside P5c's three
    r_T values (m1, m2 at N4096, the pinned P5c summary), the phrase, and
    the counts per class."""
    pairs = []
    for fuel in fuels:
        for P in P6C_POWERS_MW:
            pairs.append((f'{fuel}@P{P:g}', f'p1__{fuel}__P{_num_text(P)}__N{M}',
                          {rt: f'm1__{fuel}__P{_num_text(P)}{_rt_text(rt)}__N{P5C_MESH}'
                           for rt in R8_RT}))
    p2 = sorted({rid for rid in readings if rid.startswith('p2__') and rid.endswith(f'__N{M}')})
    for rid in p2:
        fuel, ptxt = rid.split('__')[1], rid.split('__')[2]
        pairs.append((f'{fuel}@{ptxt}', rid,
                      {rt: f'm2__{fuel}__{ptxt}{_rt_text(rt)}__N{P5C_MESH}' for rt in R8_RT}))
    rows = []
    p5r = p5c.get('readings', {})
    for where, pid, rids in pairs:
        A = _r8_values(readings.get(pid))
        B = {rt: _r8_values(p5r.get(rid)) for rt, rid in rids.items()}
        keys = sorted(set(A) | set().union(*(set(b) for b in B.values())))
        for cls, key in keys:
            vals = [A.get((cls, key))] + [B[rt].get((cls, key)) for rt in R8_RT]
            if all(v is None for v in vals):
                continue
            floor, phase = _r8_floor(cls)
            row = r8_item(cls, key, A.get((cls, key)), {rt: B[rt].get((cls, key)) for rt in R8_RT},
                          floor, phase=phase)
            row.update(where=where, plant_run=pid, p5c_runs={f'{rt:g}': v for rt, v in rids.items()})
            rows.append(row)
    counts = {}
    for cls in R8_CLASSES:
        sel = [r for r in rows if r['kind'] == cls]
        formed = [r for r in sel if r['phrase'] != 'not formed']
        c = dict(n=len(sel), n_formed=len(formed),
                 phrases={ph: sum(r['phrase'] == ph for r in formed) for ph in R8_PHRASES},
                 n_moves=sum(bool(r.get('moves')) for r in formed),
                 consistent_over_formed=dict(
                     plant=sum(bool(r['plant']['consistent']) for r in formed),
                     **{f'r_T={rt:g}': sum(bool(r['r_T'][f'{rt:g}']['consistent'])
                                           for r in formed) for rt in R8_RT}),
                 consistent_over_available=dict(
                     plant=[sum(bool(r['plant']['consistent']) for r in sel if r['plant']),
                            sum(1 for r in sel if r['plant'])],
                     **{f'r_T={rt:g}': [sum(bool(r['r_T'][f'{rt:g}']['consistent'])
                                            for r in sel if r['r_T'][f'{rt:g}']),
                                        sum(1 for r in sel if r['r_T'][f'{rt:g}'])]
                        for rt in R8_RT}))
        if cls in ('r1_gain_band', 'r1_phase_band'):
            c['by_band'] = {b: dict(n_formed=sum(1 for r in formed if r['key'].endswith('@' + b)),
                                    n_moves=sum(bool(r.get('moves')) for r in formed
                                                if r['key'].endswith('@' + b)),
                                    phrases={ph: sum(r['phrase'] == ph for r in formed
                                                     if r['key'].endswith('@' + b))
                                             for ph in R8_PHRASES})
                            for b in ('B1', 'B2', 'B3', 'B4')}
        counts[cls] = c
    return dict(rows=rows, counts=counts, floors=R8_FLOORS, phrases=list(R8_PHRASES),
                rule=('distance from the source: |log10| of the ratio (gain band, dip ratio, '
                      'T_pk, omega_pk, dip frequency) or |deg| (phase band); closer/farther '
                      'than every return fraction when smaller than the smallest / larger than '
                      'the largest of the three r_T distances by more than the floor, else '
                      'within the range; formed only with the plant and all three r_T values; '
                      'unambiguous views; P5c at N4096 from the pinned summary'),
                planner_expectation=dict(
                    text=('B1 gain, B2 phase, omega_pk, T_pk and the dip ratio move; B4, R0 and '
                          'R6 do not (R0 and R6 are not rerun)'),
                    moves_rule=('a reading moves iff the plant signed value differs from every '
                                'r_T value by more than its floor'),
                    observed=dict(
                        B1_gain=counts['r1_gain_band']['by_band']['B1'],
                        B2_phase=counts['r1_phase_band']['by_band']['B2'],
                        B4_gain=counts['r1_gain_band']['by_band']['B4'],
                        B4_phase=counts['r1_phase_band']['by_band']['B4'],
                        omega_pk=dict(n_formed=counts['r2_omega_pk']['n_formed'],
                                      n_moves=counts['r2_omega_pk']['n_moves']),
                        T_pk=dict(n_formed=counts['r4_T_pk']['n_formed'],
                                  n_moves=counts['r4_T_pk']['n_moves']),
                        dip_ratio=dict(n_formed=counts['r3_dip_ratio']['n_formed'],
                                       n_moves=counts['r3_dip_ratio']['n_moves'])),
                    R0_R6='not rerun (card P6c)'))


def summary_p6c(args, out: Path, runs: dict, loaded: list) -> int:
    checks = {}
    found, headers = _p6c_drivers(args.runs, loaded, getattr(args, 'chunk_records', None))
    if getattr(args, 'p5c_summary', None) is None:
        raise UsageError('a P6c summary needs --p5c-summary DIR (V9, R8)')
    # --- configs, sources and the plant (from this tree; V1) -----------------
    cfgs, curves, e3s, digs = {}, {}, {}, {}
    fuels = sorted({r['meta']['unit']['fuel'] for r in runs.values()})
    for fuel in fuels:
        metas = [r['meta'] for r in runs.values() if r['meta']['unit']['fuel'] == fuel]
        lc = load_config(metas[0]['pins']['config'])
        cfgs[fuel] = lc
        digs[fuel] = [load_digitized(n) for n in lc['cfg']['digitized']]
        curves[fuel] = [c for d in digs[fuel] for c in source_curves(d)]
        e3s[fuel] = [t for d in digs[fuel] for t in e3_source(d)]
    plant_paths = sorted({(r['meta'].get('pins') or {}).get('plant', {}).get('path')
                          for r in runs.values()} - {None})
    if len(plant_paths) != 1:
        raise UsageError(f'the P6c records name {len(plant_paths)} plant files (one required)')
    plant_lc = load_plant(plant_paths[0])
    v1 = []
    for rid, r in sorted(runs.items()):
        m = r['meta']
        fuel = m['unit']['fuel']
        pins = m.get('pins') or {}
        want = dict(config_sha256=cfgs[fuel]['sha256'],
                    digitized={d['name']: d['sha256'] for d in digs[fuel]},
                    pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs[fuel]},
                    plant=dict(path=plant_lc['path'], sha256=plant_lc['sha256']))
        bad = [k for k, v in want.items() if pins.get(k) != v]
        if bad:
            v1.append(dict(run_id=rid, mismatched=bad))
    h5 = {}
    for h in headers:
        block = h.get('endf_h5')
        if not isinstance(block, dict) or not block:
            # a driver that records no ENDF HDF5 status cannot show its data
            # (REV-afb3199-01): absent, not a mapping, or empty fails V1
            v1.append(dict(driver=h.get('source'), mismatched=['endf_h5 missing']))
            continue
        for f, st in block.items():
            h5.setdefault(f, set()).add(json.dumps(st, sort_keys=True))
            if (st or {}).get('status') not in H5_ACCEPTED_STATUSES:
                v1.append(dict(driver=h.get('source'), mismatched=[f'endf_h5 {f}']))
    checks['V1'] = dict(passed=not v1, failures=v1, endf_h5={f: sorted(v) for f, v in h5.items()},
                        plant=dict(path=plant_lc['path'], sha256=plant_lc['sha256']))
    # --- V2, V3, V4, V6 (P5c's) -----------------------------------------------
    errors, excl = _unit_checks(runs, checks)
    # --- readings per run ------------------------------------------------------
    readings = {}
    M = max(int(r['meta']['mesh_M']) for r in runs.values())
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        a = r['arrays']
        if a is None or u['kind'] != 'ker':
            continue
        fuel = u['fuel']
        if u['grid'] == 'G1':
            ex = set() if u['power_MW'] != 0.0 else excl.get((fuel, int(u['n'])), set())
            readings[rid] = run_readings(a, curves[fuel], e3s[fuel], fuel=fuel,
                                         power=float(u['power_MW']), static=False, excluded=ex)
        else:
            readings[rid] = r4_readings(a, float(u['power_MW']), curves[fuel])
    # --- V5 over the p1 and p2 pairs -------------------------------------------
    checks['V5'] = _v5_check(runs, readings, M, ('p1',), ('p2',))
    # --- V7 completeness ---------------------------------------------------------
    v7 = []
    for rid, r in runs.items():
        m = r['meta']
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
            if m['unit']['kind'] in ('sys', 'ker') and not rec.get('derived'):
                miss.append('derived')
            if m['unit']['kind'] == 'ker' and not rec.get('plant'):
                miss.append('plant record')
        if m['unit']['kind'] == 'ker':
            arr = r['arrays'] or {}
            for k in ('omega_T', 'thermal_above_omega_res', 'V8_pass', 'H_T'):
                if k not in arr:
                    miss.append(k)
        if miss:
            v7.append(dict(run_id=rid, missing=miss))
    if not headers:
        v7.append(dict(run_id=None, missing=['driver record']))
    for h in headers:
        miss = [k for k in ('host_label', 'environment', 'commit', 'endf_h5') if not h.get(k)]
        if h.get('host_label') and not _label_ok(h['host_label']):
            miss.append('host_label rule')
        if miss:
            v7.append(dict(driver=h.get('source'), missing=miss))
    plan_cfgs = {}
    for h in headers:
        for f, c in (h.get('configs') or {}).items():
            plan_cfgs.setdefault(f, c['path'])
    for f in fuels:
        plan_cfgs.setdefault(f, cfgs[f]['path'])
    lcs = {f: load_config(pth) for f, pth in plan_cfgs.items()}
    cbf = {f: [c for n in lc['cfg']['digitized'] for c in source_curves(load_digitized(n))]
           for f, lc in lcs.items()}
    planned = {u.run_id for u in plan_plant(lcs, cbf, M)}
    missing = sorted(planned - set(runs))
    extra = sorted(set(runs) - planned)
    chunk_probs = _chunk_set_failures(headers, len(planned))
    if chunk_probs:
        v7.append(dict(run_id=None, missing=chunk_probs))
    checks['V7'] = dict(passed=not v7 and not errors and not missing, failures=v7,
                        errors=sorted(errors), missing_run_ids=missing, unplanned_run_ids=extra,
                        n_planned=len(planned))
    # --- V8 the plant ------------------------------------------------------------
    v8, v8vals = [], {}
    for rid, r in sorted(runs.items()):
        if r['meta']['unit']['kind'] != 'ker' or r['arrays'] is None:
            continue
        a = r['arrays']
        if 'V8_pass' not in a:
            v8.append(dict(run_id=rid, reason='no V8 record'))
            continue
        H0 = complex(a['H_T0'])
        v8vals[rid] = dict(plant=r['meta']['unit'].get('plant'), H_T0=H0,
                           primary_sum_s=float(a['V8_primary_sum_s']),
                           secondary_sum_s=float(a['V8_secondary_sum_s']),
                           primary_sum_rel=float(a['V8_primary_sum_rel']),
                           secondary_sum_rel=float(a['V8_secondary_sum_rel']),
                           imag_H_T0=float(a['V8_imag_H_T0']),
                           balance_rel=float(a['V8_balance_rel']),
                           primary_rate_W_per_K=float(a['V8_primary_rate_W_per_K']))
        if not bool(a['V8_pass']):
            v8.append(dict(run_id=rid, values=v8vals[rid]))
    worst = {k: max((v[k] for v in v8vals.values()), default=None)
             for k in ('primary_sum_rel', 'secondary_sum_rel', 'imag_H_T0', 'balance_rel')}
    checks['V8'] = dict(passed=not v8 and bool(v8vals), failures=v8, worst=worst,
                        H_T0_by_plant={p: sorted({json.dumps(_jsonify(v['H_T0']), sort_keys=True)
                                                  for v in v8vals.values() if v['plant'] == p})
                                       for p in sorted({v['plant'] for v in v8vals.values()})},
                        tols=dict(sum_rtol=V8_SUM_RTOL, imag=V8_IMAG_TOL,
                                  balance_rtol=V8_BALANCE_RTOL, range='0 <= H_T(0) < 1'),
                        references=plant_lc['references'], n_runs=len(v8vals))
    # --- V9 the P5c summary --------------------------------------------------------
    p5c_path = Path(args.p5c_summary)/'summary.json'
    try:
        raw = p5c_path.read_bytes()
    except OSError as exc:
        raise UsageError(f'--p5c-summary: {exc}') from exc
    sha = _sha256_bytes(raw)
    checks['V9'] = dict(passed=sha == P5C_SUMMARY_SHA256, sha256=sha, expected=P5C_SUMMARY_SHA256,
                        path=_scrub(str(p5c_path)))
    p5c = json.loads(raw) if checks['V9']['passed'] else None
    # --- readings: aggregation, R7, R8 -------------------------------------------
    agg = aggregate_plant(runs, readings, M)
    r7 = sensitivities_plant(runs, readings, M)
    r8 = (r8_readings(readings, p5c, M, fuels) if p5c is not None else
          dict(status='not formed', reason='V9 failed: the P5c summary is not the record of F-5'))
    passed = all(c['passed'] for c in checks.values())
    smoke = any(bool(r['meta'].get('smoke')) for r in runs.values())
    # The readings are recomputed with this tree's compare module; each
    # driver's is recorded beside it, reported and not judged (REV-afb3199-02,
    # card TASK-20261124-03 OQ-5): a driver without the field reads differs.
    compare_here = _sha256_file(Path(mfc.__file__).resolve())
    compare_module = dict(
        summarizing_sha256=compare_here,
        drivers=[dict(source=h.get('source'),
                      compare_script_sha256=h.get('compare_script_sha256'),
                      compare_differs=h.get('compare_script_sha256') != compare_here)
                 for h in headers],
        judged=False)
    summary = dict(record='p6c-summary', schema=SCHEMA_P6C,
                   script_sha256=_sha256_file(Path(__file__).resolve()),
                   commits=sorted({r['meta']['commit'] for r in runs.values()}),
                   tree_dirty=sorted({bool(r['meta']['tree_dirty']) for r in runs.values()}),
                   smoke=smoke, of_record=(not smoke), mesh_M=M,
                   host_labels=sorted({str(h.get('host_label')) for h in headers}),
                   blas_kernels=sorted({str(h.get('blas_kernel')) for h in headers}),
                   gateway=[dict(source=h.get('source'), chunk=h.get('chunk'),
                                 worker=h.get('gateway_worker'),
                                 kernel_probed=h.get('gateway_kernel_probed'),
                                 env_h8=h.get('gateway_env_h8')) for h in headers],
                   checks=checks, passed=passed, readings=readings, by_plant=agg, r7=r7, r8=r8,
                   compare_module=compare_module,
                   n_runs=len(runs), configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                                              for f, lc in cfgs.items()},
                   plant=dict(path=plant_lc['path'], sha256=plant_lc['sha256'],
                              wc_source_W_per_K=plant_lc['wc_source_W_per_K']),
                   p5c_summary=dict(sha256=sha, path=_scrub(str(p5c_path))),
                   not_rerun='R0 and R6 (card P6c); the sys units serve V2 and V3 only',
                   limits=('the printed 10 MW air-side values are used at every power (owner '
                           'ruling 2026-11-13; no h ~ flow^0.6 scaling)'),
                   reported_not_judged=('P6c is reported (OQ-7, OQ-40): only V1-V9 are judged; '
                                        'the readings are recorded either way'))
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(_jsonify(summary), indent=1, sort_keys=True)
                                    + '\n', encoding='utf-8')
    for name, c in checks.items():
        print(f'{name} {"pass" if c["passed"] else "FAIL"}', flush=True)
    return 0 if passed else 1



# ===========================================================================
# execution of units
# ===========================================================================
_STATE: dict = {}


def _init_worker(state):
    for name in _THREAD_VARS:
        os.environ[name] = '1'
    _STATE.update(state)


def _plant_wc_record(rec: dict | None, plant, Wc_core: float) -> dict | None:
    """The kernel's plant record with the primary heat-capacity rate the
    plant equations use (REV-9048428-01): for s8 the source's rate, the
    core's Wc kept beside it."""
    if rec is None:
        return None
    out = dict(rec)
    out['Wc_W_per_K'] = plant_primary_rate(plant, Wc_core)
    out['core_Wc_W_per_K'] = float(Wc_core)
    out['Wc_note'] = ('Wc_W_per_K is the primary heat-capacity rate of the plant equations '
                      '(s8: the source rate); core_Wc_W_per_K the core M_f u/L of the loop '
                      'entry')
    return out


def run_ker_plant(u, st: dict) -> tuple[dict, dict]:
    """P5c's kernel unit (``msre_feedback_compare.run_ker``) with the plant
    return; adds H_T on the grid and V8."""
    built = st['systems'][_system_key(u)]
    system, dm = built['system'], built['derived']
    omega, base = st['grids'][u.run_id]
    plant = st['plants'][u.plant]
    fb = feedback.FeedbackModel(thermal_model_plant(dm, u.power_MW, plant, nodes=u.nodes),
                                mfc.channels(dm, u.channels))
    mode = mfc.absorption_input()
    r = feedback.kernel(system, fb, [mode], [mfc.detector()], omega)
    rho = st['rho'][_system_key(u)]
    power = r['power'][:, 0]
    be = r['backward_error'][:, 0]
    t_above = r['thermal_above_omega_res']
    tres = r['thermal_omega_res']
    Wc = float(r['record']['derived']['Wc_W_per_K'])
    v8 = v8_values(plant, Wc, st['plant_references'])
    H = np.array([plant.transfer(float(w), Wc) for w in omega], dtype=complex)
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
                  V4_pass=bool(np.all(be <= V4_TOL)),
                  H_T=H, H_T0=v8['H_T0'], V8_primary_sum_s=v8['primary_sum_s'],
                  V8_secondary_sum_s=v8['secondary_sum_s'],
                  V8_primary_sum_rel=v8['primary_sum_rel'],
                  V8_secondary_sum_rel=v8['secondary_sum_rel'],
                  V8_imag_H_T0=v8['imag_H_T0'], V8_balance_rel=v8['balance_rel'],
                  V8_primary_rate_W_per_K=v8['primary_rate_W_per_K'],
                  V8_pass=v8['passed'])
    kernel_record = _slim(_jsonify(r['record']))
    loop = (kernel_record.get('derived') or {}).get('loop') or {}
    if isinstance(loop.get('plant'), dict):
        loop['plant'] = _plant_wc_record(loop['plant'], plant, Wc)
    record = dict(V4=dict(tol=V4_TOL, max=float(be.max()),
                          thermal_max=float(r['thermal_backward_error'].max())),
                  feedback=r['feedback'], thermal_omega_res=tres,
                  kernel_record=kernel_record, mode=r['modes'][0],
                  detector=r['detectors'][0], units=r['units'],
                  transfer=('K_rho = power/rho_A: feedback.kernel power (dP/P0, D2) per unit '
                            'mode amplitude over the reactivity per unit amplitude (rho_A of '
                            'the absorption mode)'),
                  derived=dm)
    # the plant's description is in record['feedback'] (ThermalModel.describe)
    record['plant'] = dict(variant=u.plant,
                           kernel_plant_record=_plant_wc_record(
                               r['record']['derived']['loop'].get('plant'), plant, Wc),
                           V8=dict(checks=v8['checks'], passed=v8['passed'],
                                   balance_lhs=v8['balance_lhs'],
                                   balance_rhs=v8['balance_rhs'],
                                   tols=dict(sum_rtol=V8_SUM_RTOL, imag=V8_IMAG_TOL,
                                             balance_rtol=V8_BALANCE_RTOL),
                                   references=st['plant_references']))
    return arrays, record


def execute(u) -> dict:
    t0 = time.perf_counter()
    started = _now()
    try:
        fn = dict(sys=mfc.run_sys, v6=mfc.run_v6, ker=run_ker_plant)[u.kind]
        arrays, record = fn(u, _STATE)
        return dict(status='ok', unit=u, arrays=arrays, record=record,
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())
    except Exception:
        return dict(status='error', unit=u, error=_scrub(traceback.format_exc()),
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())


def _numeric(arrays: dict) -> dict:
    out = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype.kind not in 'biufc':
            raise RuntimeError(f'npz member {k} is not numeric ({a.dtype})')
        out[k] = a
    return out


def publish(output_dir: Path, res: dict, st: dict) -> Path:
    """npz + identity-only manifest (the record body goes to the driver)."""
    import shutil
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
            arrays = _numeric(res['arrays'])
            np.savez(partial/'result.npz', **arrays)
            keys = list(arrays)
        else:
            keys = []
        meta = _meta_p6c(u, st, keys)
        meta['status'] = res['status']
        (partial/'manifest.json').write_text(json.dumps(_jsonify(meta), indent=1, sort_keys=True)
                                             + '\n', encoding='utf-8')
        os.rename(partial, dest)
    except Exception:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return dest


def _failed(arrays: dict) -> list:
    return [k[:2] for k in ('V3_pass', 'V4_pass', 'V6_pass', 'V8_pass')
            if k in arrays and not bool(arrays[k])]


def prepare_plant(units: list, cfgs: dict, *, M: int, smoke: bool, plant: dict) -> dict:
    """P5c's prepare (systems, rho_A, grids, h5 status) plus the plants."""
    st = mfc.prepare(units, cfgs, M=M, smoke=smoke)
    st.update(plant={k: plant[k] for k in ('path', 'sha256')}, plants=plant['plants'],
              plant_references=plant['references'])
    return st


def run_command(args) -> int:
    chunk_mode = args.chunk is not None
    if chunk_mode:
        bad = [n for n, v in (('--jobs', args.jobs), ('--host-label', args.host_label),
                              ('--only', args.only)) if v is not None]
        if bad:
            raise UsageError(f'--chunk takes none of {", ".join(bad)}')
        jobs, label = _chunk_env()
    else:
        label = check_host_label(args.host_label)
    smoke = args.cells is not None
    if smoke and args.mesh is not None:
        raise UsageError('--cells (a smoke run) and --mesh exclude each other')
    paths = args.config or list(SHIPPED_CONFIGS)
    cfgs = {}
    for p in paths:
        lc = load_config(p)
        fuel = lc['cfg']['fuel']
        if fuel in cfgs:
            raise UsageError(f'two configs for fuel {fuel}')
        cfgs[fuel] = lc
    plant_lc = load_plant(args.plant)
    if smoke:
        if args.cells < 16 or args.cells % 2:
            raise UsageError('--cells must be an even integer >= 16')
        M = int(args.cells)
    else:
        M = int(args.mesh) if args.mesh is not None else P5C_MESH
        if M != P5C_MESH:
            raise UsageError(f'--mesh must be {P5C_MESH} (card P6c)')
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
    curves_by_fuel = {fuel: [c for n in lc['cfg']['digitized']
                             for c in source_curves(load_digitized(n))]
                      for fuel, lc in cfgs.items()}
    units = plan_plant(cfgs, curves_by_fuel, M)
    unit_count = len(units)
    chunk = None
    if chunk_mode:
        i, n = parse_chunk(args.chunk, len(units))
        units = [units[j] for j in chunk_block(len(units), i, n)]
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
    state = prepare_plant(units, cfgs, M=M, smoke=smoke, plant=plant_lc)
    state.update(ident=ident, script_sha256=_sha256_file(Path(__file__).resolve()))
    prep_s = time.perf_counter() - t0
    out.mkdir(parents=True, exist_ok=chunk_mode)
    order = sorted(units, key=lambda u: -mfc._cost(u, state))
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
    driver = dict(record=('p6c-chunk-driver' if chunk_mode else 'p6c-batch-driver'),
                  schema=SCHEMA_P6C, driver=DRIVER_NAME,
                  script_sha256=state['script_sha256'],
                  compare_script_sha256=_sha256_file(Path(mfc.__file__).resolve()),
                  host_label=label, procs=jobs, threads=1,
                  thread_vars={k: os.environ.get(k) for k in _THREAD_VARS},
                  commit=ident['commit'], tree=ident['tree'], tree_dirty=ident['dirty'],
                  dirty_paths=ident['dirty_paths'], smoke=smoke, mesh_M=M, only=args.only,
                  chunk=chunk, units=[u.run_id for u in units], unit_count=unit_count,
                  configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                           for f, lc in cfgs.items()},
                  plant=dict(path=plant_lc['path'], sha256=plant_lc['sha256']),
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


def summary_command(args) -> int:
    out = mfc._under_runs(Path(args.output_dir))
    if out.exists():
        raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
    runs, drivers = mfc._load_runs(args.runs)
    schemas = {r['meta'].get('schema') for r in runs.values()}
    if schemas != {SCHEMA_P6C}:
        raise UsageError(f'summary reads P6c run records only (schema {SCHEMA_P6C}); P5c '
                         'records: scripts/msre_feedback_compare.py summary')
    return summary_p6c(args, out, runs, drivers)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_feedback_plant.py',
        description='1-D MSRE model with the plant return against the published MSRE frequency '
                    'responses (card TASK-20261027-03 P6c). Exit 0 every validity check '
                    'passes, 1 one fails (records written), 2 invalid input or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='run the P6c matrix (or --only a subset, or one --chunk)')
    run.add_argument('--plant', required=True, metavar='FILE',
                     help='the plant file (format msrnoise-msre-plant/1, e.g. '
                          'configs/feedback/msre_plant.yaml)')
    run.add_argument('--config', action='append', default=None,
                     help='model config (repeatable; default both shipped configs)')
    run.add_argument('--output-dir', required=True,
                     help='fresh directory under 00runs/ (chunk mode: the gateway {out})')
    run.add_argument('--host-label', default=None, metavar='TEXT',
                     help="host description (never its host name; the literal 'owl' accepted)")
    run.add_argument('--jobs', type=int, default=None, help='processes (default 1)')
    run.add_argument('--only', default=None, help='run only ids matching this glob')
    run.add_argument('--mesh', type=int, default=None, help=f'mesh M (only {P5C_MESH})')
    run.add_argument('--cells', type=int, default=None,
                     help='smoke run at M = N cells (never of record)')
    run.add_argument('--chunk', default=None, metavar='i/N',
                     help='gateway chunk mode: the i-th of N contiguous blocks of the plan; '
                          'NOISEDT_GW_PROCS processes, NOISEDT_GW_THREADS = 1, host label '
                          'NOISEDT_GW_WORKER_LABEL, tree NOISEDT_GW_TREE; no --jobs, '
                          '--host-label or --only; writes chunk-driver.json')
    sm = sub.add_parser('summary', help='judge V1-V9 and record the readings')
    sm.add_argument('--runs', nargs='+', required=True, help='run directories')
    sm.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    sm.add_argument('--p5c-summary', required=True, metavar='DIR',
                    help='the P5c summary directory of record (summary.json sha256 checked, V9; '
                         'read for R8)')
    sm.add_argument('--chunk-records', nargs='*', default=None, metavar='FILE',
                    help='gateway chunk-manifest.json (or chunk-driver.json) files holding the '
                         'driver records of a farmed run')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            return run_command(args)
        return summary_command(args)
    except UsageError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    sys.exit(main())
