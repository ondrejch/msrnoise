#!/usr/bin/env python3
"""Comparison of the 1-D MSRE model with the published MSRE frequency
responses (card TASK-20261027-03, phase P5c).

The 1-D MSRE model (card "The 1-D MSRE model", fixed before any value was
computed) is built from ``configs/feedback/msre_235u.yaml`` and
``msre_233u.yaml``: a slab of the lattice height L = 170.027 cm with
zero-flux faces, one group (D, nu_sigma_f, v = 1/(Lambda nu_sigma_f)),
sigma_a from the criticality scan of ``noise_sim.flowing_system``, six
delayed families (lambda_i, beta_i = beta_T y_i/sum y), salt speed u =
L/8.46 s, a 16.73 s loop with return fraction 1, and ``feedback`` with
``nodes='cells'``, Wc = 3.6e+5 W/K at every power (M_f = Wc x 8.46 s), M_g,
hA, gamma from E1 Table I and the production channels of E1 Table I (per
degF in the config, x 1.8 per K here). The input is a uniform absolute
absorption mode (group 0, 1/cm, amplitude 1) whose reactivity per unit
amplitude rho_A comes from central differences of k_FV
(``surrogate.lambda_mode``) at +-delta, delta = 1.0e-4 sigma_a; the
compared transfer is K_rho = power/rho_A (E1's delta n/(N0 delta rho)),
phase arg K_rho in degrees wrapped to (-180, 180]. The zero-power
static-fuel system is ``noise_sim.stagnant_system`` (64 reflecting cells,
sigma_a = nu_sigma_f, rho_A = -1/nu_sigma_f).

Subcommands
===========
``run``
    The matrix (card P5c "Run matrix"): M1 both fuels, P in {0, 1, 5, 8} MW,
    r_T in {0, 0.5, 1} (P = 0 once), G1, at meshes M and M/2; M2 235U, the
    period set plus the power of every E2 Fig. 12 point, every r_T, G2, at M
    and M/2; S1 (nodes=1), S2 (Table I literal M_f), S3 (E3 Table II 235U
    coefficients), S4 (uniform relative fission mode, rho = 1), S5 (D = 0.5,
    2.0 cm) at M; the zero-power static system (R6) once per fuel; per fuel
    and mesh one system unit (R0, rho_A at delta and delta/2, V2, V3) and one
    V6 unit (the FV open-loop cell responses at zero power against
    ``flowing.harmonic_reference_cell_averages``). Every unit writes
    ``<run_id>/result.npz`` (numeric) and ``<run_id>/manifest.json`` (its
    deterministic identity and pins); the batch writes a driver record
    ``driver-<UTC>-<pid>.json`` with the host label, environment and times.
``summary``
    Reads one or more run directories, judges V1-V7 and writes the
    readings R0-R7 (card "Readings") into ``summary.json`` of a fresh
    ``--output-dir``.

Options of ``run``: ``--config`` (repeatable; default both shipped configs),
``--output-dir`` (fresh, under a ``00runs/`` directory), ``--host-label``
(required; the time-domain script's checked rule, the literal ``owl``
accepted), ``--jobs N`` (processes, default 1; every process sets the six
thread variables to 1 before numpy is imported), ``--only GLOB`` (run ids;
no match exits 2), ``--mesh M`` (1024, 2048 or 4096: the V5 ladder; default
the config's), ``--cells N`` (a smoke run at M = N, never of record).

Exit codes: ``run`` 0 every validity check of its units passes, 1 one fails
(records written), 2 invalid input or any other error; ``summary`` 0 V1-V7
pass, 1 one fails (summary written), 2 otherwise. The readings are recorded
either way: P5 is reported, not judged (OQ-7, OQ-40).

Grids and readings (card "Readings"; the interpretations below were fixed
before any run of record):

* G1 = 401 log points on [1e-3, 10] rad/s plus every digitized frequency of
  the run's compared curves (fuel and power equal; E2 Fig. 7 only for the
  static run; E3 Tables III-V for 233U at 8 MW); G2 = 201 log points on
  [1e-4, 0.15] rad/s. Digitized frequencies within 1e-9 relative of a base
  point or of each other are one grid point (their values differ only by
  the roundoff of the axis maps); the model is never interpolated.
* R1 per digitized node and measured point: g = |K_rho|/G_src and the
  phase difference; band summaries B1-B4 per curve, primary without the
  ambiguous entries, secondary with them (owner 2026-11-09); points
  excluded by V6 are listed without a verdict; points above omega_T are
  kept and flagged. The source is interpolated (log-log; phase linear in
  log omega) only between adjacent nodes; a reading that needs an
  ambiguous node is unavailable in the primary view (never substituted).
* R2 model peak on G1 in [1e-3, 0.15] (ties within 1e-6: the lower omega;
  window end: no peak; parabola in (log omega, log |K|)); source the
  ``peak_r2_window`` read, I_pk walked out along the nodes and extremum
  reads to the 2 u_G crossing, widened by 2 u_omega. R3 the smallest
  strict local minimum on G1 in [0.15, 0.40], R with the arg max in
  [0.08, omega_dip) and (omega_dip, 0.6]; source the dip reads. R4 on G2
  (T_pk primary; T_d with omega_-+ by log-log interpolation between the
  bracketing grid points); the E2 Fig. 12 points take their slope from the
  figure's theoretical curve. R5 the five G1 points nearest 1, 1.5, 2, 2.5,
  3 e-3 rad/s against the source at 1, 2, 3 e-3. E3: phase only (E3 states
  that the magnitude ratios of test 27341 are normalized), source the mean
  of the CABS and FOURCO "8" rows, s = max(sd_1/sqrt(8), |CABS-FOURCO|/2).
* V5 judges every R1 point (its own u: 0.5 u_G in log10 gain, 0.5 u_phi),
  the E3 phases (0.5 s), and omega_pk, omega_dip, R with the floors
  (0.5 u_omega, 0.5 sqrt(3) u_G); V6 judges at omega >= 1e-2 rad/s and
  excludes the points above 2e-2 below it.

Run ids: ``sys__<fuel>__N<n>[__D<d>]``, ``v6__<fuel>__N<n>``,
``r6__<fuel>__N<n>``, ``m1__<fuel>__P<p>[__rT<r>]__N<n>``,
``m2__<fuel>__P<p>__rT<r>__N<n>``, ``s1``-``s4`` as m1,
``s5__<fuel>__D<d>__P<p>__rT<r>__N<n>`` (``.`` written ``p``).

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
    # card P5c: every process with the six thread variables at 1 (before numpy)
    for _name in _THREAD_VARS:
        os.environ[_name] = '1'

import argparse
import fnmatch
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import yaml


def _tree_root() -> Path:
    return Path(__file__).resolve().parents[1]


_REPO = _tree_root()
if str(_REPO / 'src') not in sys.path:
    sys.path.insert(0, str(_REPO / 'src'))

import msrnoise  # noqa: E402
from msrnoise import feedback, flowing, noise_sim, surrogate, time_domain  # noqa: E402
from msrnoise.mesh import slab_1d  # noqa: E402

SCHEMA = 'msrnoise.feedback.msre_compare.p5c'
CONFIG_FORMAT = 'msrnoise-msre-model/1'
DIGITIZED_FORMAT = 'msrnoise-msre-digitized/1'
CONFIG_DIR = Path('configs/feedback')
DIGITIZED_DIR = CONFIG_DIR / 'msre_digitized'
SHIPPED_CONFIGS = ('configs/feedback/msre_235u.yaml', 'configs/feedback/msre_233u.yaml')

# --- unit conversion (E1 Table I prints per degF) ---------------------------
F_PER_K = 1.8                 # 1 K = 1.8 degF: per-degF values x 1.8 are per K
MW = 1.0e+6

# --- matrix (card P5c, fixed) -----------------------------------------------
G1_SPEC = (1.0e-3, 1.0e+1, 401)
G2_SPEC = (1.0e-4, 0.15, 201)
POWERED_MW = (1.0, 5.0, 8.0)          # S1-S3
S4_POWERS_MW = (0.0, 1.0, 5.0, 8.0)
S5_POWERS_MW = (0.0, 8.0)
S_FIXED_RT = 0.5                       # S4, S5
MESH_LADDER = (1024, 2048, 4096)
FLOWING_BAND = (1.0e-2, 1.0e+1)        # flags only (the V6-judged range)
STAGNANT_BAND = (1.0e-3, 1.0e+2)

# --- reactivity input --------------------------------------------------------
DELTA_REL = 1.0e-4             # delta = 1.0e-4 sigma_a
STATIC_U = 1.0e-9              # R0: k_static at u = 1.0e-9 cm/s, open inlet

# --- readings (card "Readings", fixed) ---------------------------------------
FLOORS = dict(omega=0.01, gain=0.015, phase=2.0, period=0.015, power=0.01)
BANDS = (('B1', 1.0e-3, 2.0e-2, False), ('B2', 2.0e-2, 0.15, False),
         ('B3', 0.15, 0.40, True), ('B4', 0.40, 10.0, None))
PEAK_WINDOW = (1.0e-3, 0.15)
DIP_WINDOW = (0.15, 0.40)
DIP_LEFT_LO = 0.08
DIP_RIGHT_HI = 0.6
PERIOD_WINDOW = (1.0e-4, 0.15)
SLOPE_TARGETS = (1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3)
SLOPE_SOURCE = (1.0e-3, 2.0e-3, 3.0e-3)
LOOP_TOTAL_S = 8.46 + 16.73
LOOP_DIP_RAD_S = 2*math.pi/LOOP_TOTAL_S
TIE_RTOL = 1.0e-6
NODE_MATCH_RTOL = 1.0e-9
GRID_MERGE_RTOL = 1.0e-9       # one frequency: digitized values within 1e-9 relative
NO_PEAK_NOTE = 'maximum at a window end (no interior peak)'
NO_DIP_NOTE = 'no interior local minimum in the window (no dip)'

# --- validity checks (card P5c, fixed) ---------------------------------------
V3_TOL = 1.0e-6
V4_TOL = 1.0e-10
V6_TOL = 2.0e-2
V6_FROM = 1.0e-2


class UsageError(Exception):
    """Invalid input: exit 2."""


# ===========================================================================
# small helpers
# ===========================================================================
def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _scrub(text: str) -> str:
    out = text.replace(str(_REPO), '<repo>')
    home = os.environ.get('HOME')
    if home:
        out = out.replace(home, '<home>')
    return out


def _jsonify(value):
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, (complex, np.complexfloating)):
        z = complex(value)
        return {'re': _jsonify(z.real), 'im': _jsonify(z.imag)}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        x = float(value)
        return x if math.isfinite(x) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if value is None or isinstance(value, str):
        return value
    return repr(value)


def _slim(value, limit: int = 16):
    """Lists longer than ``limit`` become ``{n, sha256, min, max}``."""
    if isinstance(value, dict):
        return {k: _slim(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)) and len(value) > limit:
        try:
            arr = np.asarray(value, dtype=float).ravel()
            return dict(n=int(arr.size), sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
                        min=float(np.nanmin(arr)), max=float(np.nanmax(arr)))
        except (TypeError, ValueError):
            return dict(n=len(value), items=[_slim(v, limit) for v in value[:limit]])
    if isinstance(value, (list, tuple)):
        return [_slim(v, limit) for v in value]
    return value


def _git(args, strip: bool = True) -> str | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    proc = subprocess.run(['git', '-C', str(_REPO)] + list(args), env=env,
                          capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() if strip else proc.stdout


def tree_identity() -> dict:
    commit = _git(['rev-parse', 'HEAD'])
    if commit is None or len(commit) != 40:
        raise UsageError('git rev-parse HEAD failed in the tree')
    tree = _git(['rev-parse', 'HEAD^{tree}'])
    status = _git(['status', '--porcelain'], strip=False)   # keep the leading space of ' M path'
    return dict(commit=commit, tree=tree, dirty=bool(status),
                dirty_paths=(sorted(line[3:] for line in status.splitlines())
                             if status else []))


def _import_record() -> dict:
    here = Path(msrnoise.__file__).resolve()
    return dict(msrnoise_file=_scrub(str(here)),
                msrnoise_from_tree_src=here.is_relative_to((_REPO / 'src').resolve()))


def _num_text(x: float) -> str:
    """A run-id number: '.' written 'p', '-' written 'm'."""
    t = format(float(x), '.10g')
    return t.replace('-', 'm').replace('.', 'p').replace('+', '')


def wrap_deg(x):
    """Wrap degrees into (-180, 180]."""
    return 180.0 - np.mod(180.0 - np.asarray(x, dtype=float), 360.0)


def phase_deg(z):
    """arg z in degrees, wrapped to (-180, 180] (convention exp(+i omega t))."""
    return wrap_deg(np.degrees(np.angle(np.asarray(z))))


def _sig2(x: float) -> str:
    return f'{x:.2g}' if math.isfinite(x) else str(x)


# ===========================================================================
# host label (the time-domain script's checked rule; 'owl' accepted)
# ===========================================================================
_HOSTLIKE_RE = re.compile(r'[A-Za-z][A-Za-z0-9-]*(?:\.[A-Za-z0-9-]+)+')
_IPV4_RE = re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')
OWL_LABEL = 'owl'


def check_host_label(label, node: str | None = None) -> str:
    if label == OWL_LABEL:
        return label
    node = platform.node() if node is None else node
    if not isinstance(label, str) or not label.strip():
        raise UsageError('a run needs --host-label (a description of the host; never its '
                         'host name)')
    if '\n' in label or '\r' in label:
        raise UsageError('--host-label must be one line')
    names = {n for n in (node, node.split('.')[0]) if n}
    if any(n.lower() in label.lower() for n in names):
        raise UsageError('--host-label must not contain the host name')
    if '/' in label or '\\' in label or label.strip().startswith('~') or '@' in label:
        raise UsageError('--host-label must not be a path or user@host')
    if _HOSTLIKE_RE.search(label) or _IPV4_RE.search(label):
        raise UsageError('--host-label must not contain a host name or an address '
                         '(a dotted name or IPv4)')
    return label


# ===========================================================================
# configuration (checked: unknown and missing keys refused)
# ===========================================================================
_CONFIG_KEYS = {
    '': ({'format', 'name', 'fuel', 'description', 'geometry', 'flow', 'neutronics', 'delayed',
          'thermal', 'channels', 'sensitivities', 'stagnant', 'powers_MW', 'period_powers_MW',
          'digitized', 'r0_sources'}, set()),
    'geometry': ({'length_cm', 'left', 'right', 'cells'}, set()),
    'flow': ({'core_transit_s', 'loop_time_s', 'return_fraction'}, set()),
    'neutronics': ({'D_cm', 'nu_sigma_f_per_cm', 'generation_time_s'}, set()),
    'delayed': ({'library', 'h5_path', 'h5_sha256', 'h5_locator', 'decay_constants_per_s',
                 'yields', 'beta_total'}, set()),
    'thermal': ({'core_rise_F', 'core_rise_power_MW', 'graphite_heat_capacity_MW_s_per_F',
                 'conductance_MW_per_F', 'salt_power_fraction',
                 'salt_heat_capacity_literal_MW_s_per_F', 'loop_return_fractions_T',
                 'nodes'}, set()),
    'channels': ({'alpha_salt_per_F', 'alpha_graphite_per_F'}, set()),
    'sensitivities': ({'s3_channels', 's5_D_cm'}, set()),
    'stagnant': ({'cells'}, set()),
}
_R0_KEYS = {'id', 'beta_stationary', 'beta_circulating', 'delta_rho_circ', 'locator'}
FUELS = ('235U', '233U')


def _keys(d, where: str, required: set, optional: set = frozenset()) -> None:
    if not isinstance(d, dict):
        raise UsageError(f'config {where or "(top level)"}: a mapping is required')
    unknown = set(d) - required - set(optional)
    missing = required - set(d)
    if unknown:
        raise UsageError(f'config {where or "(top level)"}: unknown keys {sorted(unknown)}')
    if missing:
        raise UsageError(f'config {where or "(top level)"}: missing keys {sorted(missing)}')


def _num(v, where: str, *, positive=False, nonneg=False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise UsageError(f'config {where}: a number is required, got {v!r} (write exponents '
                         'signed, e.g. 1.0e-2)')
    x = float(v)
    if not math.isfinite(x):
        raise UsageError(f'config {where}: must be finite')
    if positive and not x > 0:
        raise UsageError(f'config {where}: must be > 0')
    if nonneg and x < 0:
        raise UsageError(f'config {where}: must be >= 0')
    return x


def _numlist(v, where: str, **kw) -> list:
    if not isinstance(v, list) or not v:
        raise UsageError(f'config {where}: a nonempty list of numbers is required')
    return [_num(x, f'{where}[{i}]', **kw) for i, x in enumerate(v)]


def _text(v, where: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise UsageError(f'config {where}: a nonempty string is required')
    return v


def load_config(path) -> dict:
    """The checked config with its sha256 and path (relative to the tree
    when inside it)."""
    p = Path(path)
    if not p.is_absolute():
        p = (_REPO / p) if not p.exists() else p.resolve()
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'config {path}: unreadable: {exc}') from exc
    try:
        cfg = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise UsageError(f'config {path}: not YAML: {exc}') from exc
    for where, (req, opt) in _CONFIG_KEYS.items():
        _keys(cfg if not where else (cfg or {}).get(where), where, req, opt)
    if cfg['format'] != CONFIG_FORMAT:
        raise UsageError(f'config format must be {CONFIG_FORMAT!r}')
    _text(cfg['name'], 'name')
    if cfg['fuel'] not in FUELS:
        raise UsageError(f'config fuel must be one of {FUELS}')
    _text(cfg['description'], 'description')
    g = cfg['geometry']
    _num(g['length_cm'], 'geometry.length_cm', positive=True)
    for side in ('left', 'right'):
        if g[side] != 'zero_flux':
            raise UsageError(f'config geometry.{side}: the 1-D MSRE model has zero_flux faces')
    if isinstance(g['cells'], bool) or not isinstance(g['cells'], int) or g['cells'] not in MESH_LADDER[:1]:
        raise UsageError(f'config geometry.cells must be {MESH_LADDER[0]} (the V5 rule start)')
    f = cfg['flow']
    _num(f['core_transit_s'], 'flow.core_transit_s', positive=True)
    _num(f['loop_time_s'], 'flow.loop_time_s', positive=True)
    r = _num(f['return_fraction'], 'flow.return_fraction', nonneg=True)
    if r > 1:
        raise UsageError('config flow.return_fraction must lie in [0, 1]')
    n = cfg['neutronics']
    for k in ('D_cm', 'nu_sigma_f_per_cm', 'generation_time_s'):
        _num(n[k], f'neutronics.{k}', positive=True)
    d = cfg['delayed']
    for k in ('library', 'h5_path', 'h5_locator'):
        _text(d[k], f'delayed.{k}')
    if not (isinstance(d['h5_sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', d['h5_sha256'])):
        raise UsageError('config delayed.h5_sha256 must be 64 lowercase hex digits')
    lam = _numlist(d['decay_constants_per_s'], 'delayed.decay_constants_per_s', positive=True)
    y = _numlist(d['yields'], 'delayed.yields', positive=True)
    if len(lam) != len(y):
        raise UsageError('config delayed: one yield per decay constant')
    bt = _num(d['beta_total'], 'delayed.beta_total', positive=True)
    if not bt < 1:
        raise UsageError('config delayed.beta_total must be < 1')
    t = cfg['thermal']
    for k in ('core_rise_F', 'core_rise_power_MW', 'graphite_heat_capacity_MW_s_per_F',
              'conductance_MW_per_F', 'salt_heat_capacity_literal_MW_s_per_F'):
        _num(t[k], f'thermal.{k}', positive=True)
    gam = _num(t['salt_power_fraction'], 'thermal.salt_power_fraction', nonneg=True)
    if gam > 1:
        raise UsageError('config thermal.salt_power_fraction must lie in [0, 1]')
    rts = _numlist(t['loop_return_fractions_T'], 'thermal.loop_return_fractions_T', nonneg=True)
    if rts != [0.0, 0.5, 1.0]:
        raise UsageError('config thermal.loop_return_fractions_T must be [0.0, 0.5, 1.0] (OQ-34)')
    if t['nodes'] != 'cells':
        raise UsageError("config thermal.nodes must be 'cells' (the primary model)")
    for k in ('alpha_salt_per_F', 'alpha_graphite_per_F'):
        _num(cfg['channels'][k], f'channels.{k}')
    s = cfg['sensitivities']
    if s['s3_channels'] is not None:
        _keys(s['s3_channels'], 'sensitivities.s3_channels',
              {'alpha_salt_per_F', 'alpha_graphite_per_F'})
        for k in ('alpha_salt_per_F', 'alpha_graphite_per_F'):
            _num(s['s3_channels'][k], f'sensitivities.s3_channels.{k}')
    if s['s5_D_cm'] is not None:
        _numlist(s['s5_D_cm'], 'sensitivities.s5_D_cm', positive=True)
    sc = cfg['stagnant']['cells']
    if isinstance(sc, bool) or not isinstance(sc, int) or sc < 2:
        raise UsageError('config stagnant.cells must be an integer >= 2')
    pw = _numlist(cfg['powers_MW'], 'powers_MW', nonneg=True)
    if pw != [0.0, 1.0, 5.0, 8.0]:
        raise UsageError('config powers_MW must be [0.0, 1.0, 5.0, 8.0] (card M1)')
    if cfg['period_powers_MW'] is not None:
        pp = _numlist(cfg['period_powers_MW'], 'period_powers_MW', positive=True)
        if pp != sorted(set(pp)):
            raise UsageError('config period_powers_MW must be strictly increasing')
    if not isinstance(cfg['digitized'], list) or not cfg['digitized']:
        raise UsageError('config digitized: a nonempty list of file names is required')
    for i, name in enumerate(cfg['digitized']):
        if (not isinstance(name, str) or '/' in name or '\\' in name
                or not name.endswith('.yaml')):
            raise UsageError(f'config digitized[{i}]: a file name under {DIGITIZED_DIR}/')
    if not isinstance(cfg['r0_sources'], list) or not cfg['r0_sources']:
        raise UsageError('config r0_sources: a nonempty list is required')
    for i, src in enumerate(cfg['r0_sources']):
        _keys(src, f'r0_sources[{i}]', _R0_KEYS)
        _text(src['id'], f'r0_sources[{i}].id')
        _text(src['locator'], f'r0_sources[{i}].locator')
        for k in ('beta_stationary', 'beta_circulating'):
            _num(src[k], f'r0_sources[{i}].{k}', positive=True)
        if src['delta_rho_circ'] is not None:
            _num(src['delta_rho_circ'], f'r0_sources[{i}].delta_rho_circ')
    try:
        rel = p.resolve().relative_to(_REPO.resolve()).as_posix()
    except ValueError:
        rel = None
    return dict(cfg=cfg, sha256=_sha256_bytes(raw), path=rel or _scrub(str(p)),
                abspath=str(p))


# ===========================================================================
# the model (derived values)
# ===========================================================================
def derived_model(cfg: dict, *, D_cm: float | None = None) -> dict:
    """Every derived value of the model section (recorded, V7)."""
    g, f, n, d, t = (cfg['geometry'], cfg['flow'], cfg['neutronics'], cfg['delayed'],
                     cfg['thermal'])
    L = float(g['length_cm'])
    tau_c = float(f['core_transit_s'])
    u = L/tau_c
    nsf = float(n['nu_sigma_f_per_cm'])
    lam_gen = float(n['generation_time_s'])
    v = 1.0/(lam_gen*nsf)
    y = np.asarray(d['yields'], dtype=float)
    a = y/y.sum()
    beta = float(d['beta_total'])*a
    lam = np.asarray(d['decay_constants_per_s'], dtype=float)
    rise_K = float(t['core_rise_F'])/F_PER_K
    Wc = float(t['core_rise_power_MW'])*MW/rise_K
    Mf = Wc*tau_c
    Mf_lit = float(t['salt_heat_capacity_literal_MW_s_per_F'])*MW*F_PER_K
    Mg = float(t['graphite_heat_capacity_MW_s_per_F'])*MW*F_PER_K
    hA = float(t['conductance_MW_per_F'])*MW*F_PER_K
    ch = cfg['channels']
    alpha = (float(ch['alpha_salt_per_F'])*F_PER_K, float(ch['alpha_graphite_per_F'])*F_PER_K)
    s3 = cfg['sensitivities']['s3_channels']
    alpha_s3 = (None if s3 is None else
                (float(s3['alpha_salt_per_F'])*F_PER_K, float(s3['alpha_graphite_per_F'])*F_PER_K))
    D = float(n['D_cm']) if D_cm is None else float(D_cm)
    return dict(length_cm=L, u_cm_s=u, core_transit_s=tau_c,
                loop_time_s=float(f['loop_time_s']), return_fraction=float(f['return_fraction']),
                D_cm=D, nu_sigma_f_per_cm=nsf, generation_time_s=lam_gen, v_cm_s=v,
                relative_yields=a.tolist(), beta=beta.tolist(), beta_total=float(beta.sum()),
                decay_constants_per_s=lam.tolist(),
                core_rise_K=rise_K, Wc_W_per_K=Wc, salt_heat_capacity_J_per_K=Mf,
                salt_heat_capacity_literal_J_per_K=Mf_lit,
                Wc_literal_W_per_K=Mf_lit/tau_c,
                core_rise_literal_K_at_8MW=8.0*MW/(Mf_lit/tau_c),
                graphite_heat_capacity_J_per_K=Mg, conductance_W_per_K=hA,
                salt_power_fraction=float(t['salt_power_fraction']),
                thermal_time_constant_s=Mg/hA,
                alpha_per_K=dict(salt=alpha[0], graphite=alpha[1]),
                alpha_s3_per_K=(None if alpha_s3 is None else
                                dict(salt=alpha_s3[0], graphite=alpha_s3[1])),
                loop_dip_reference_rad_s=LOOP_DIP_RAD_S,
                conversions=dict(per_F_to_per_K=F_PER_K, MW_s_per_F_to_J_per_K=MW*F_PER_K,
                                 MW_per_F_to_W_per_K=MW*F_PER_K))


def medium_and_precursors(dm: dict) -> tuple[dict, list]:
    medium = dict(D=dm['D_cm'], v=dm['v_cm_s'], sigma_a=dm['nu_sigma_f_per_cm'],
                  nu_sigma_f=dm['nu_sigma_f_per_cm'], u=dm['u_cm_s'])
    prec = [{'beta': float(b), 'lambda': float(lam)}
            for b, lam in zip(dm['beta'], dm['decay_constants_per_s'])]
    return medium, prec


def build_flowing(cfg: dict, n: int, *, D_cm: float | None = None) -> dict:
    """The flowing system (V2: criticality by flowing_system), its static
    reference (root_bracket, C0) and derived model."""
    dm = derived_model(cfg, D_cm=D_cm)
    medium, prec = medium_and_precursors(dm)
    mesh = slab_1d(dm['length_cm'], int(n))
    g = cfg['geometry']
    system = noise_sim.flowing_system(mesh, medium, prec, dm['loop_time_s'],
                                      dm['return_fraction'], verified_band_rad_s=FLOWING_BAND,
                                      name=f'{cfg["name"]}_N{n}', left=g['left'],
                                      right=g['right'])
    static = flowing.static_reference_cell_averages(
        medium, prec, dm['length_cm'], dm['loop_time_s'], dm['return_fraction'], mesh,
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


def build_stagnant(cfg: dict) -> dict:
    dm = derived_model(cfg)
    medium, prec = medium_and_precursors(dm)
    med = dict(D=medium['D'], v=medium['v'], sigma_a=medium['nu_sigma_f'],
               nu_sigma_f=medium['nu_sigma_f'], u=0.0)
    mesh = slab_1d(dm['length_cm'], int(cfg['stagnant']['cells']))
    system = noise_sim.stagnant_system(mesh, med, prec, verified_band_rad_s=STAGNANT_BAND,
                                       name=f'{cfg["name"]}_static')
    return dict(system=system, derived=dm)


def _cells(system, a) -> np.ndarray:
    return np.repeat(np.asarray(a, dtype=float).reshape(1, 1), system.n, axis=1)


def k_fv(system, sigma_a: float, *, u: float | None = None, open_inlet: bool = False) -> float:
    """k_FV of the system's FV block (surrogate.lambda_mode) with sigma_a
    replaced (and u, or an open inlet, for R0's k_static)."""
    p = flowing._group_arrays(system.medium)
    s = surrogate.lambda_mode(system.mesh, _cells(system, p['D'][0]), _cells(system, p['v'][0]),
                              _cells(system, sigma_a), _cells(system, p['nu_sigma_f'][0]),
                              system.precursors, u=(p['u'] if u is None else u), groups=1,
                              left=system.faces[0], right=system.faces[1],
                              loop_time_s=(None if open_inlet else system.loop_time_s),
                              return_fraction=system.return_fraction)
    return float(s.k)


def rho_absorption(system, delta: float) -> dict:
    """rho_A = k0 (1/k(-delta) - 1/k(+delta))/(2 delta), rho(d) = 1 - k(0)/k(d)."""
    sa = float(system.group_values('sigma_a')[0])
    k0 = k_fv(system, sa)
    kp = k_fv(system, sa + delta)
    km = k_fv(system, sa - delta)
    return dict(delta=delta, k0=k0, k_plus=kp, k_minus=km,
                rho_A=k0*(1.0/km - 1.0/kp)/(2.0*delta))


def r0_facts(built: dict) -> dict:
    """R0 model facts on one flowing system."""
    system, st = built['system'], built['static']
    sa = float(system.group_values('sigma_a')[0])
    k_flow = k_fv(system, sa)
    k_static = k_fv(system, sa, u=STATIC_U, open_inlet=True)
    dx = system.mesh.cell_widths
    lam = np.array([p['lambda'] for p in system.precursors])
    nsf = float(system.group_values('nu_sigma_f')[0])
    phi0 = np.asarray(system.phi0, dtype=float).reshape(-1)
    C0 = st['C0'].reshape(len(lam), -1)
    production = float(np.sum(nsf*phi0*dx))
    emitted = float(np.sum(lam[:, None]*C0*dx[None, :]))
    return dict(critical_sigma_a=sa, k_flow=k_flow, k_static=k_static, static_u_cm_s=STATIC_U,
                delta_rho_circ=1.0/k_static - 1.0/k_flow,
                beta_circ=emitted/production,
                beta_circ_definition=('sum_i lambda_i int_core C_i dx / int nu_sigma_f phi0 dx '
                                      '(E1 p. 119, unweighted; exact steady cell averages of '
                                      'flowing.static_reference_cell_averages)'),
                delta_rho_circ_definition=('1/k_static - 1/k_flow, both k_FV of '
                                           'surrogate.lambda_mode on the same mesh, critical '
                                           'medium and faces; k_static at u = 1.0e-9 cm/s with '
                                           'an open inlet'))


def thermal_model(dm: dict, power_MW: float, r_T: float, *, nodes='cells',
                  literal_mf: bool = False) -> feedback.ThermalModel:
    mf = dm['salt_heat_capacity_literal_J_per_K'] if literal_mf else dm['salt_heat_capacity_J_per_K']
    return feedback.ThermalModel(power_W=float(power_MW)*MW, salt_heat_capacity_J_per_K=mf,
                                 graphite_heat_capacity_J_per_K=dm['graphite_heat_capacity_J_per_K'],
                                 conductance_W_per_K=dm['conductance_W_per_K'],
                                 salt_power_fraction=dm['salt_power_fraction'],
                                 loop_return_fraction_T=float(r_T), nodes=nodes)


def channels(dm: dict, which: str) -> feedback.ProductionChannels:
    a = dm['alpha_per_K'] if which == 'primary' else dm['alpha_s3_per_K']
    return feedback.ProductionChannels(a['salt'], a['graphite'])


def absorption_input():
    return noise_sim.absorption_mode('rod', groups=0, unit=noise_sim.CROSS_SECTION_UNIT,
                                     coefficient=1.0)


def fission_input():
    return noise_sim.fission_mode('production', groups=0, unit=noise_sim.RELATIVE,
                                  coefficient=1.0)


def detector():
    return noise_sim.Detector('core_average', kind='uniform', normalization='own')


# ===========================================================================
# digitized sources
# ===========================================================================
def load_digitized(name: str) -> dict:
    p = _REPO / DIGITIZED_DIR / name
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise UsageError(f'digitized source {name}: unreadable: {exc}') from exc
    d = yaml.safe_load(raw)
    if not isinstance(d, dict) or d.get('format') != DIGITIZED_FORMAT:
        raise UsageError(f'digitized source {name}: format must be {DIGITIZED_FORMAT!r}')
    return dict(name=name, data=d, sha256=_sha256_bytes(raw),
                pdf_sha256=d['source']['sha256'], pdf_file=d['source']['file'],
                source_id=d['source']['id'])


def _is_static(d: dict) -> bool:
    return d.get('identity', {}).get('fuel_salt') == 'static'


def source_curves(dig: dict) -> list:
    """Curves and point sets of a digitized figure, normalized:
    dict(key, figure, panel, quantity ('gain'|'phase'|'period'), set_kind
    ('curve'|'points'), kind, fuel, power (float or 'abscissa'), static,
    entries [(x, value, ambiguous, reason)], extrema, u_x, u_y)."""
    d = dig['data']
    out = []
    if d.get('kind') != 'figure':
        return out
    static = _is_static(d)
    for panel in d['panels']:
        q = panel['y']['quantity']
        xq = panel['x']['quantity']
        groups = [('curve', c, c['reading'].get('nodes', [])) for c in panel.get('curves', [])]
        groups += [('points', s, s['points']) for s in panel.get('point_sets', [])]
        for set_kind, c, items in groups:
            entries = []
            for it in items:
                entries.append(dict(x=float(it[xq]), value=float(it[q]),
                                    ambiguous=bool(it['ambiguous']),
                                    reason=it.get('reason'),
                                    label=(it.get('node') if set_kind == 'curve'
                                           else it.get('index'))))
            entries.sort(key=lambda e: e['x'])
            u = c['reading']['uncertainty']
            ext = []
            for e in c['reading'].get('extrema', []) if set_kind == 'curve' else []:
                ext.append(dict(kind=e['kind'], x=float(e[xq]), value=float(e[q]),
                                ambiguous=bool(e['ambiguous']), reason=e.get('reason'),
                                note=e.get('note')))
            out.append(dict(key=f'{d["id"]}/{panel["id"]}/{c["id"]}', figure=d['id'],
                            panel=panel['id'], quantity=q, abscissa=xq, set_kind=set_kind,
                            kind=c['kind'], fuel=c['fuel'], power=c['power_MW'], static=static,
                            entries=entries, extrema=ext, u_x=float(u['x']),
                            u_y=float(u['y'])))
    return out


def e3_source(dig: dict) -> list:
    """E3 Tables III-V (R1): source = mean of the CABS and FOURCO '8' rows;
    s = max(sd_1/sqrt(8), |CABS - FOURCO|/2), sd_1 the FOURCO '1 Std. Dev.'
    row as printed. Magnitude and phase both given; the record decides."""
    d = dig['data']
    out = []
    if d.get('kind') != 'tables':
        return out
    periods = int(d['identity']['periods'])
    for tab in d['tables']:
        cols = tab['columns']
        rows = {r['label']: r['values'] for r in tab['rows']}
        eight, sd1 = rows['8'], rows['1 Std. Dev.']

        def col(row, name):
            return float(row[cols.index(name)])
        res = {}
        for qty, cabs_name, four_name in (('magnitude', 'CABS M.R.', 'FOURCO M.R.'),
                                          ('phase', 'CABS Phase (Deg.)', 'FOURCO Phase (Deg.)')):
            cabs, four = col(eight, cabs_name), col(eight, four_name)
            sd = col(sd1, four_name)
            res[qty] = e3_value(cabs, four, sd, periods)
        out.append(dict(key=f'{d["id"]}/{tab["id"]}', table=tab['id'],
                        omega=float(tab['omega_rad_s']), fuel=d['identity']['fuel'],
                        power=float(d['identity']['powers_MW'][0]), **res))
    return out


def e3_value(cabs: float, fourco: float, sd_1: float, periods: int = 8) -> dict:
    """Source value and uncertainty of one E3 entry (card R1)."""
    mean = 0.5*(cabs + fourco)
    s = max(sd_1/math.sqrt(periods), abs(cabs - fourco)/2.0)
    return dict(cabs=cabs, fourco=fourco, sd_1=sd_1, value=mean, s=s,
                s_terms=dict(sd_term=sd_1/math.sqrt(periods), split_term=abs(cabs - fourco)/2.0))


def _power_match(a, b) -> bool:
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b)


def digitized_omegas(curves: list, e3: list, fuel: str, power: float, static: bool) -> np.ndarray:
    """Every digitized frequency of the run's compared curves."""
    xs = []
    for c in curves:
        if c['abscissa'] != 'omega' or c['fuel'] != fuel or c['static'] != static:
            continue
        if not _power_match(c['power'], power):
            continue
        xs.extend(e['x'] for e in c['entries'])
        xs.extend(e['x'] for e in c['extrema'])
    if not static:
        xs.extend(t['omega'] for t in e3 if t['fuel'] == fuel and _power_match(t['power'], power))
    return np.array(sorted(set(xs)), dtype=float)


def grid(spec, extra=()) -> tuple[np.ndarray, np.ndarray]:
    """The base log grid plus the extra (digitized) frequencies. An extra
    frequency within GRID_MERGE_RTOL (relative) of a base point or of a
    smaller kept extra frequency is the same frequency (the digitized
    values of one node differ between curves only by the roundoff of their
    axis maps): it is not added, and the readings take the model at the
    kept point (_match). Returns (omega, is_base)."""
    lo, hi, n = spec
    base = np.logspace(math.log10(lo), math.log10(hi), n)
    kept = []
    for w in sorted(set(float(x) for x in np.asarray(extra, dtype=float).ravel())):
        k = int(np.searchsorted(base, w))
        near_base = any(0 <= j < base.size and abs(base[j] - w) <= GRID_MERGE_RTOL*w
                        for j in (k - 1, k))
        if near_base or (kept and abs(w - kept[-1]) <= GRID_MERGE_RTOL*w):
            continue
        kept.append(w)
    allw = np.concatenate([base, np.array(kept, dtype=float)])
    is_base = np.concatenate([np.ones(base.size, dtype=bool), np.zeros(len(kept), dtype=bool)])
    order = np.argsort(allw, kind='stable')
    return allw[order], is_base[order]


# ===========================================================================
# the plan
# ===========================================================================
@dataclass(frozen=True)
class Unit:
    run_id: str
    kind: str              # 'sys' | 'v6' | 'r6' | 'ker'
    series: str            # 'sys' | 'v6' | 'r6' | 'm1' | 'm2' | 's1'..'s5'
    fuel: str
    n: int
    mesh_role: str         # 'M' | 'M/2' | 'static'
    power_MW: float | None = None
    r_T: float | None = None
    nodes: object = 'cells'
    literal_mf: bool = False
    channels: str = 'primary'
    mode: str = 'absorption'
    D_cm: float | None = None
    grid: str = 'G1'


def _rt_text(r):
    return '' if r is None else f'__rT{_num_text(r)}'


def plan(cfgs: dict, curves_by_fuel: dict, M: int) -> list:
    units = []
    half = M//2
    for fuel, lc in cfgs.items():
        cfg = lc['cfg']
        rts = cfg['thermal']['loop_return_fractions_T']
        for n, role in ((M, 'M'), (half, 'M/2')):
            units.append(Unit(f'sys__{fuel}__N{n}', 'sys', 'sys', fuel, n, role))
            units.append(Unit(f'v6__{fuel}__N{n}', 'v6', 'v6', fuel, n, role,
                              power_MW=0.0))
            for P in cfg['powers_MW']:
                if P == 0.0:
                    units.append(Unit(f'm1__{fuel}__P0__N{n}', 'ker', 'm1', fuel, n, role,
                                      power_MW=0.0, r_T=None))
                    continue
                for r in rts:
                    units.append(Unit(f'm1__{fuel}__P{_num_text(P)}{_rt_text(r)}__N{n}', 'ker',
                                      'm1', fuel, n, role, power_MW=P, r_T=r))
            if cfg['period_powers_MW'] is not None:
                pset = sorted(set(cfg['period_powers_MW']) | set(
                    e['x'] for c in curves_by_fuel[fuel] if c['figure'] == 'e2_fig12'
                    and c['set_kind'] == 'points' for e in c['entries']))
                for P in pset:
                    for r in rts:
                        units.append(Unit(f'm2__{fuel}__P{_num_text(P)}{_rt_text(r)}__N{n}',
                                          'ker', 'm2', fuel, n, role, power_MW=float(P), r_T=r,
                                          grid='G2'))
        units.append(Unit(f'r6__{fuel}__N{cfg["stagnant"]["cells"]}', 'r6', 'r6', fuel,
                          int(cfg['stagnant']['cells']), 'static', power_MW=0.0))
        for P in POWERED_MW:
            for r in rts:
                tail = f'__P{_num_text(P)}{_rt_text(r)}__N{M}'
                units.append(Unit(f's1__{fuel}{tail}', 'ker', 's1', fuel, M, 'M', power_MW=P,
                                  r_T=r, nodes=1))
                units.append(Unit(f's2__{fuel}{tail}', 'ker', 's2', fuel, M, 'M', power_MW=P,
                                  r_T=r, literal_mf=True))
                if cfg['sensitivities']['s3_channels'] is not None:
                    units.append(Unit(f's3__{fuel}{tail}', 'ker', 's3', fuel, M, 'M',
                                      power_MW=P, r_T=r, channels='s3'))
        for P in S4_POWERS_MW:
            units.append(Unit(f's4__{fuel}__P{_num_text(P)}{_rt_text(S_FIXED_RT)}__N{M}', 'ker',
                              's4', fuel, M, 'M', power_MW=P, r_T=S_FIXED_RT, mode='fission'))
        if cfg['sensitivities']['s5_D_cm'] is not None:
            for D in cfg['sensitivities']['s5_D_cm']:
                units.append(Unit(f'sys__{fuel}__N{M}__D{_num_text(D)}', 'sys', 'sys', fuel, M,
                                  'M', D_cm=float(D)))
                for P in S5_POWERS_MW:
                    units.append(Unit(f's5__{fuel}__D{_num_text(D)}__P{_num_text(P)}'
                                      f'{_rt_text(S_FIXED_RT)}__N{M}', 'ker', 's5', fuel, M, 'M',
                                      power_MW=P, r_T=S_FIXED_RT, D_cm=float(D)))
    ids = [u.run_id for u in units]
    if len(set(ids)) != len(ids):
        raise RuntimeError('duplicate run ids in the plan')
    return units


def unit_grid(u: Unit, curves: list, e3: list) -> tuple[np.ndarray, np.ndarray]:
    if u.grid == 'G2':
        return grid(G2_SPEC)
    if u.kind == 'r6':
        return grid(G1_SPEC, digitized_omegas(curves, e3, u.fuel, 0.0, True))
    return grid(G1_SPEC, digitized_omegas(curves, e3, u.fuel, float(u.power_MW or 0.0), False))


# ===========================================================================
# execution of units
# ===========================================================================
_STATE: dict = {}


def _init_worker(state):
    for name in _THREAD_VARS:
        os.environ[name] = '1'
    _STATE.update(state)


def _system_key(u: Unit):
    return (u.fuel, u.n, u.D_cm)


def run_sys(u: Unit, st: dict) -> tuple[dict, dict]:
    """R0, rho_A at delta and delta/2, V2 (criticality by flowing_system) and
    V3 (reactivity_coefficients on the primary channels)."""
    built = st['systems'][_system_key(u)]
    system, dm = built['system'], built['derived']
    sa = float(system.group_values('sigma_a')[0])
    rho1 = rho_absorption(system, DELTA_REL*sa)
    rho2 = rho_absorption(system, 0.5*DELTA_REL*sa)
    rho_rel = abs(rho2['rho_A']/rho1['rho_A'] - 1.0)
    fb = feedback.FeedbackModel(thermal_model(dm, 8.0, 0.0), channels(dm, 'primary'))
    rc = feedback.reactivity_coefficients(system, fb)
    a_true = dm['alpha_per_K']
    alpha_rel = dict(salt=abs(rc['alpha_salt_per_K']/a_true['salt'] - 1.0),
                     graphite=abs(rc['alpha_graphite_per_K']/a_true['graphite'] - 1.0))
    r0 = r0_facts(built)
    primary = u.D_cm is None
    v3_pass = bool(rho_rel <= V3_TOL and (not primary or max(alpha_rel.values()) <= V3_TOL))
    arrays = dict(rho_A=rho1['rho_A'], rho_A_half=rho2['rho_A'], rho_A_rel_diff=rho_rel,
                  k0=rho1['k0'], k_plus=rho1['k_plus'], k_minus=rho1['k_minus'],
                  k_plus_half=rho2['k_plus'], k_minus_half=rho2['k_minus'],
                  critical_sigma_a=sa, static_sigma_a=built['static']['sigma_a'],
                  sigma_a_equal=bool(sa == built['static']['sigma_a']),
                  alpha_salt_FV=rc['alpha_salt_per_K'], alpha_graphite_FV=rc['alpha_graphite_per_K'],
                  alpha_salt=a_true['salt'], alpha_graphite=a_true['graphite'],
                  alpha_rel_salt=alpha_rel['salt'], alpha_rel_graphite=alpha_rel['graphite'],
                  k_flow=r0['k_flow'], k_static=r0['k_static'],
                  delta_rho_circ=r0['delta_rho_circ'], beta_circ=r0['beta_circ'],
                  phi0=np.asarray(system.phi0, dtype=float).reshape(-1),
                  C0=built['static']['C0'],
                  root_bracket=np.asarray(built['static']['root_bracket'], dtype=float),
                  static_imag_rel=built['static']['imag_rel'],
                  V2_pass=True, V3_pass=v3_pass, V3_judged=primary)
    record = dict(r0=r0, rho=dict(delta=rho1, half=rho2, rel_diff=rho_rel,
                                  definition=('rho_A = k0 (1/k(-delta) - 1/k(+delta))/(2 delta), '
                                              'rho(d) = 1 - k(0)/k(d), k = k_FV of '
                                              'surrogate.lambda_mode with sigma_a + d; delta = '
                                              '1.0e-4 sigma_a')),
                  reactivity_coefficients=dict(alpha_salt_per_K=rc['alpha_salt_per_K'],
                                               alpha_graphite_per_K=rc['alpha_graphite_per_K'],
                                               k0=rc['k0'], k_table=rc['k_table'],
                                               definition=rc['definition'], method=rc['method']),
                  V2=dict(passed=True, note='noise_sim.flowing_system built the critical system '
                          '(its own refusals stand)'),
                  V3=dict(passed=v3_pass, judged_alpha=primary, tol=V3_TOL, alpha_rel=alpha_rel,
                          rho_rel=rho_rel),
                  system=system.describe(), derived=dm)
    return arrays, record


def run_v6(u: Unit, st: dict) -> tuple[dict, dict]:
    built = st['systems'][_system_key(u)]
    system, static = built['system'], built['static']
    omega, base = st['grids'][u.run_id]
    mode = absorption_input()
    rel = np.full(omega.size, np.nan)
    ex_max = np.full(omega.size, np.nan)
    refused = np.zeros(omega.size, dtype=bool)
    messages = {}
    for k, w in enumerate(omega):
        fv = noise_sim.mode_responses(system, [mode], float(w))['delta_phi'][0, 0]
        try:
            ex = flowing.harmonic_reference_cell_averages(
                system.medium, system.precursors, system.mesh, float(w), system.loop_time_s,
                system.return_fraction, 1.0, sigma_a=static['sigma_a'],
                root_bracket=static['root_bracket'], left=system.faces[0],
                right=system.faces[1])
        except ValueError as exc:
            refused[k] = True
            messages[f'{w!r}'] = str(exc)[:400]
            continue
        ex = np.asarray(ex).reshape(-1)
        den = float(np.abs(ex).max())
        ex_max[k] = den
        rel[k] = float(np.abs(fv - ex).max())/den
    judged = omega >= V6_FROM
    fail = judged & (refused | ~(rel <= V6_TOL))
    excluded = (~judged) & (refused | ~(rel <= V6_TOL))
    arrays = dict(omega=omega, is_base=base, rel_err=rel, ref_max=ex_max, refused=refused,
                  judged=judged, failed=fail, excluded=excluded, V6_pass=bool(not fail.any()))
    record = dict(V6=dict(tol=V6_TOL, judged_from_rad_s=V6_FROM, n_judged=int(judged.sum()),
                          n_failed=int(fail.sum()), n_excluded_below=int(excluded.sum()),
                          worst_judged=(float(np.nanmax(rel[judged])) if judged.any() else None),
                          refusals=messages,
                          definition=('max|dphi_FV - dphi_ex|/max|dphi_ex| over cells; FV '
                                      'noise_sim.mode_responses (open loop, absorption mode 1/cm), '
                                      'exact flowing.harmonic_reference_cell_averages with the '
                                      "system's sigma_a and the static reference's root_bracket")))
    return arrays, record


def run_r6(u: Unit, st: dict) -> tuple[dict, dict]:
    built = st['stagnant'][u.fuel]
    system = built['system']
    omega, base = st['grids'][u.run_id]
    r = noise_sim.kernel(system, [absorption_input()], [detector()], omega)
    nsf = float(system.group_values('nu_sigma_f')[0])
    rho = -1.0/nsf
    K = r['K'][:, 0, 0]
    be = r['backward_error'][:, 0]
    arrays = dict(omega=omega, is_base=base, K=K, rho_A=rho, K_rho=K/rho, backward_error=be,
                  V4_pass=bool(np.all(be <= V4_TOL)))
    record = dict(V4=dict(tol=V4_TOL, max=float(be.max())), system=system.describe(),
                  rho_A_definition='-1/nu_sigma_f (k = nu_sigma_f/sigma_a, k0 = 1, analytic)',
                  transfer='K_rho = K/rho_A, K the uniform own detector (dphi/phi0 average)',
                  derived=built['derived'])
    return arrays, record


def run_ker(u: Unit, st: dict) -> tuple[dict, dict]:
    built = st['systems'][_system_key(u)]
    system, dm = built['system'], built['derived']
    omega, base = st['grids'][u.run_id]
    r_T = 0.0 if u.r_T is None else u.r_T
    fb = feedback.FeedbackModel(thermal_model(dm, u.power_MW, r_T, nodes=u.nodes,
                                              literal_mf=u.literal_mf),
                                channels(dm, u.channels))
    mode = absorption_input() if u.mode == 'absorption' else fission_input()
    r = feedback.kernel(system, fb, [mode], [detector()], omega)
    rho = st['rho'][_system_key(u)] if u.mode == 'absorption' else 1.0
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
                  V4_pass=bool(np.all(be <= V4_TOL)))
    record = dict(V4=dict(tol=V4_TOL, max=float(be.max()),
                          thermal_max=float(r['thermal_backward_error'].max())),
                  feedback=r['feedback'], thermal_omega_res=tres,
                  kernel_record=_slim(_jsonify(r['record'])), mode=r['modes'][0],
                  detector=r['detectors'][0], units=r['units'],
                  transfer=('K_rho = power/rho_A: feedback.kernel power (dP/P0, D2) per unit '
                            'mode amplitude over the reactivity per unit amplitude (rho_A of '
                            'the absorption mode; 1 for the relative fission mode, S4)'),
                  derived=dm)
    return arrays, record


def execute(u: Unit) -> dict:
    t0 = time.perf_counter()
    started = _now()
    try:
        fn = dict(sys=run_sys, v6=run_v6, r6=run_r6, ker=run_ker)[u.kind]
        arrays, record = fn(u, _STATE)
        return dict(status='ok', unit=u, arrays=arrays, record=record,
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())
    except Exception:
        return dict(status='error', unit=u, error=_scrub(traceback.format_exc()),
                    wall_time_s=time.perf_counter() - t0, started=started, finished=_now())


# ===========================================================================
# publishing
# ===========================================================================
def _numeric(arrays: dict) -> dict:
    out = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype.kind not in 'biufc':
            raise RuntimeError(f'npz member {k} is not numeric ({a.dtype})')
        out[k] = a
    return out


def _unit_pins(u: Unit, st: dict) -> dict:
    lc = st['configs'][u.fuel]
    digs = st['digitized'][u.fuel]
    return dict(config=lc['path'], config_sha256=lc['sha256'],
                digitized={d['name']: d['sha256'] for d in digs},
                pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs},
                endf_h5=st['h5'][u.fuel])


def _case_sha256(u: Unit, st: dict) -> str:
    """sha256 of the canonical JSON of the unit's model specification."""
    dm = st['systems'][_system_key(u)]['derived'] if u.kind != 'r6' else \
        st['stagnant'][u.fuel]['derived']
    spec = dict(unit={k: getattr(u, k) for k in u.__dataclass_fields__ if k != 'run_id'},
                derived=dm)
    text = json.dumps(_jsonify(spec), sort_keys=True, separators=(',', ':'))
    return _sha256_bytes(text.encode())


def _meta(u: Unit, st: dict, keys: list) -> dict:
    return dict(record='p5c-run', schema=SCHEMA, run_id=u.run_id,
                unit={k: getattr(u, k) for k in u.__dataclass_fields__},
                case_sha256=_case_sha256(u, st), pins=_unit_pins(u, st),
                commit=st['ident']['commit'], tree=st['ident']['tree'],
                tree_dirty=st['ident']['dirty'], script_sha256=st['script_sha256'],
                smoke=st['smoke'], mesh_M=st['M'], npz_keys=sorted(keys),
                criteria=dict(V3_tol=V3_TOL, V4_tol=V4_TOL, V6_tol=V6_TOL,
                              V6_judged_from_rad_s=V6_FROM))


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
            arrays = _numeric(res['arrays'])
            np.savez(partial/'result.npz', **arrays)
            keys = list(arrays)
        else:
            keys = []
        meta = _meta(u, st, keys)
        meta['status'] = res['status']
        meta['record_body'] = (_jsonify(res['record']) if res['status'] == 'ok' else None)
        (partial/'manifest.json').write_text(json.dumps(_jsonify(meta), indent=1, sort_keys=True)
                                             + '\n', encoding='utf-8')
        os.rename(partial, dest)
    except Exception:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return dest


def _failed(arrays: dict) -> list:
    out = []
    for k in ('V3_pass', 'V4_pass', 'V6_pass'):
        if k in arrays and not bool(arrays[k]):
            out.append(k[:2])
    return out


# pin statuses of the ENDF h5 file that V1 accepts: 'unreadable' (stat or
# open raised an OSError other than "not found", e.g. EACCES for a CI user
# without read access) is treated exactly like 'absent'
H5_ACCEPTED_STATUSES = ('match', 'absent', 'unreadable')


def _h5_status(cfg: dict) -> dict:
    d = cfg['delayed']
    p = Path(d['h5_path'])
    try:
        found = p.exists()
        sha = _sha256_file(p) if found else None
    except OSError as exc:
        return dict(path=d['h5_path'], status='unreadable', expected_sha256=d['h5_sha256'],
                    errno=exc.errno, strerror=exc.strerror)
    if not found:
        return dict(path=d['h5_path'], status='absent', expected_sha256=d['h5_sha256'])
    return dict(path=d['h5_path'], status=('match' if sha == d['h5_sha256'] else 'mismatch'),
                expected_sha256=d['h5_sha256'], sha256=sha)


def prepare(units: list, cfgs: dict, *, M: int, smoke: bool) -> dict:
    digitized, curves, e3s = {}, {}, {}
    for fuel, lc in cfgs.items():
        digs = [load_digitized(n) for n in lc['cfg']['digitized']]
        digitized[fuel] = digs
        curves[fuel] = [c for d in digs for c in source_curves(d)]
        e3s[fuel] = [t for d in digs for t in e3_source(d)]
    systems, rho, stagnant, grids = {}, {}, {}, {}
    need = {(u.fuel, u.n, u.D_cm) for u in units if u.kind in ('sys', 'v6', 'ker')}
    for key in sorted(need, key=lambda k: (k[0], k[1], -1.0 if k[2] is None else k[2])):
        fuel, n, D = key
        systems[key] = build_flowing(cfgs[fuel]['cfg'], n, D_cm=D)
    for key, built in systems.items():
        sys_ = built['system']
        sa = float(sys_.group_values('sigma_a')[0])
        rho[key] = rho_absorption(sys_, DELTA_REL*sa)['rho_A']
    for fuel in {u.fuel for u in units if u.kind == 'r6'}:
        stagnant[fuel] = build_stagnant(cfgs[fuel]['cfg'])
    for u in units:
        if u.kind in ('v6', 'r6', 'ker'):
            grids[u.run_id] = unit_grid(u, curves[u.fuel], e3s[u.fuel])
    return dict(configs=cfgs, digitized=digitized, systems=systems, rho=rho, stagnant=stagnant,
                grids=grids, h5={f: _h5_status(lc['cfg']) for f, lc in cfgs.items()},
                M=M, smoke=smoke)


def _under_runs(path: Path) -> Path:
    p = path.resolve()
    if '00runs' not in p.parts:
        raise UsageError(f'--output-dir must lie under a 00runs/ directory: {_scrub(str(p))}')
    return p


def run_command(args) -> int:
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
    if smoke:
        if args.cells < 16 or args.cells % 2:
            raise UsageError('--cells must be an even integer >= 16')
        M = int(args.cells)
    else:
        M = int(args.mesh) if args.mesh is not None else MESH_LADDER[0]
        if M not in MESH_LADDER:
            raise UsageError(f'--mesh must be one of {MESH_LADDER} (the V5 ladder)')
    imported = _import_record()
    if not smoke and not imported['msrnoise_from_tree_src']:
        raise UsageError("a run of record needs msrnoise imported from the tree's src/ (a "
                         'smoke run with --cells records the location instead)')
    out = _under_runs(Path(args.output_dir))
    if out.exists():
        raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
    jobs = 1 if args.jobs is None else int(args.jobs)
    if jobs < 1:
        raise UsageError('--jobs must be an integer >= 1')
    curves_by_fuel = {}
    for fuel, lc in cfgs.items():
        curves_by_fuel[fuel] = [c for n in lc['cfg']['digitized']
                                for c in source_curves(load_digitized(n))]
    units = plan(cfgs, curves_by_fuel, M)
    if args.only is not None:
        if not args.only.strip():
            raise UsageError('--only needs one non-empty run-id glob')
        units = [u for u in units if fnmatch.fnmatchcase(u.run_id, args.only)]
        if not units:
            raise UsageError(f'--only {args.only!r} matches no run id')
    ident = tree_identity()
    t0 = time.perf_counter()
    started = _now()
    state = prepare(units, cfgs, M=M, smoke=smoke)
    state.update(ident=ident, script_sha256=_sha256_file(Path(__file__).resolve()))
    prep_s = time.perf_counter() - t0
    out.mkdir(parents=True)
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
    driver = dict(record='p5c-batch-driver', schema=SCHEMA,
                  driver='scripts/msre_feedback_compare.py',
                  script_sha256=state['script_sha256'], host_label=label, procs=jobs, threads=1,
                  thread_vars={k: os.environ.get(k) for k in _THREAD_VARS},
                  commit=ident['commit'], tree=ident['tree'], tree_dirty=ident['dirty'],
                  dirty_paths=ident['dirty_paths'], smoke=smoke, mesh_M=M, only=args.only,
                  configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                           for f, lc in cfgs.items()},
                  endf_h5=state['h5'], environment=env,
                  coretype=os.environ.get('OPENBLAS_CORETYPE'), **imported,
                  started_utc=started, finished_utc=_now(), prepare_seconds=prep_s,
                  wall_seconds=time.perf_counter() - t0,
                  runs=sorted(runs, key=lambda r: r['run_id']), exit_code=code)
    name = f'driver-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{os.getpid()}.json'
    (out/name).write_text(json.dumps(_jsonify(driver), indent=1, sort_keys=True) + '\n',
                          encoding='utf-8')
    return code


def _cost(u: Unit, st: dict) -> float:
    if u.kind == 'sys':
        return 1.0e+9
    w = st['grids'][u.run_id][0].size
    per = dict(v6=6.0, r6=0.05, ker=1.0)[u.kind]
    return per*w*u.n


# ===========================================================================
# reading functions (card "Readings"; pure, on arrays)
# ===========================================================================
def band_of(omega: float) -> str | None:
    for name, lo, hi, closed in BANDS:
        if closed is None:                 # (lo, hi]
            if lo < omega <= hi:
                return name
        elif closed:                       # [lo, hi]
            if lo <= omega <= hi:
                return name
        elif lo <= omega < hi:             # [lo, hi)
            return name
    return None


def _match(omega: np.ndarray, w: float) -> int:
    """The grid index of frequency w (the same frequency within
    GRID_MERGE_RTOL); the model is never interpolated."""
    k = int(np.searchsorted(omega, w))
    best = None
    for j in (k - 1, k):
        if 0 <= j < omega.size and abs(omega[j] - w) <= GRID_MERGE_RTOL*abs(w):
            if best is None or abs(omega[j] - w) < abs(omega[best] - w):
                best = j
    if best is None:
        raise KeyError(f'omega {w!r} is not on the run grid (the model is never interpolated)')
    return best


def parabola_vertex(x: np.ndarray, y: np.ndarray) -> float:
    """Vertex abscissa of the parabola through three points."""
    (x0, x1, x2), (y0, y1, y2) = x, y
    d = (x0 - x1)*(x0 - x2)*(x1 - x2)
    a = (x2*(y1 - y0) + x1*(y0 - y2) + x0*(y2 - y1))/d
    b = (x2*x2*(y0 - y1) + x1*x1*(y2 - y0) + x0*x0*(y1 - y2))/d
    if a == 0:
        return float(x1)
    return float(-b/(2*a))


def model_peak(omega: np.ndarray, mag: np.ndarray, window=PEAK_WINDOW) -> dict:
    """R2/R4: arg max of |K| on the grid within the window (ties within
    1e-6 relative: the lower omega); a window-end arg max is 'no peak';
    else refined by the parabola through the maximum and its two grid
    neighbors in (log10 omega, log10 |K|)."""
    sel = np.flatnonzero((omega >= window[0]) & (omega <= window[1]))
    if sel.size < 3:
        return dict(status='no peak', reason='fewer than three grid points in the window')
    m = mag[sel]
    top = m.max()
    i = int(sel[np.flatnonzero(m >= top*(1.0 - TIE_RTOL))[0]])
    if i == sel[0] or i == sel[-1]:
        return dict(status='no peak', omega_argmax=float(omega[i]), reason='arg max at a window end')
    xs = np.log10(omega[i - 1:i + 2])
    ys = np.log10(mag[i - 1:i + 2])
    xv = parabola_vertex(xs, ys)
    return dict(status='peak', omega_grid=float(omega[i]), index=i, omega=float(10**xv),
                magnitude_grid=float(mag[i]))


def model_dip(omega: np.ndarray, mag: np.ndarray) -> dict:
    """R3: the local minimum of |K| on the grid in [0.15, 0.40] (strictly
    below both grid neighbors; several: the smallest |K|); dip ratio R with
    omega_l, omega_r the arg max in [0.08, omega_dip) and (omega_dip, 0.6]."""
    cand = [i for i in range(1, omega.size - 1)
            if DIP_WINDOW[0] <= omega[i] <= DIP_WINDOW[1]
            and mag[i] < mag[i - 1] and mag[i] < mag[i + 1]]
    if not cand:
        return dict(status='no dip')
    i = min(cand, key=lambda j: (mag[j], omega[j]))
    wd = omega[i]
    left = np.flatnonzero((omega >= DIP_LEFT_LO) & (omega < wd))
    right = np.flatnonzero((omega > wd) & (omega <= DIP_RIGHT_HI))
    if not left.size or not right.size:
        return dict(status='dip', omega=float(wd), R=None, candidates=[float(omega[j]) for j in cand])
    il = int(left[np.argmax(mag[left])])
    ir = int(right[np.argmax(mag[right])])
    R = float(mag[i]/math.sqrt(mag[il]*mag[ir]))
    return dict(status='dip', omega=float(wd), magnitude=float(mag[i]), omega_l=float(omega[il]),
                omega_r=float(omega[ir]), R=R, candidates=[float(omega[j]) for j in cand],
                vs_loop=float(wd/LOOP_DIP_RAD_S))


def dip_ratio(mag_dip: float, mag_l: float, mag_r: float) -> float:
    return float(mag_dip/math.sqrt(mag_l*mag_r))


def model_slope(omega: np.ndarray, mag: np.ndarray, targets=SLOPE_TARGETS) -> dict:
    """R5: least-squares log-log slope over the grid points nearest (in log10
    omega) to each target."""
    lw = np.log10(omega)
    idx = []
    for t in targets:
        k = int(np.argmin(np.abs(lw - math.log10(t))))
        idx.append(k)
    idx = sorted(set(idx))
    x, y = lw[idx], np.log10(mag[idx])
    slope = float(np.polyfit(x, y, 1)[0])
    return dict(slope=slope, omegas=[float(omega[k]) for k in idx])


def lsq_slope(x, y) -> float:
    return float(np.polyfit(np.asarray(x, dtype=float), np.asarray(y, dtype=float), 1)[0])


def damped_period(omega: np.ndarray, mag: np.ndarray, pk: dict) -> dict:
    """R4 secondary: T_d = T_pk sqrt(1 - 2 zeta^2)/sqrt(1 - zeta^2), zeta =
    (omega_+ - omega_-)/(2 omega_pk), omega_-+ where |K| falls to
    |K|_pk/sqrt(2) on each side (linear interpolation in (log10 omega,
    log10 |K|) between the bracketing grid points)."""
    if pk.get('status') != 'peak':
        return dict(status='none', reason='no peak')
    i = pk['index']
    level = math.log10(mag[i]/math.sqrt(2.0))
    lm = np.log10(mag)
    lw = np.log10(omega)

    def cross(step):
        j = i
        while 0 <= j + step < omega.size:
            if lm[j + step] <= level:
                a, b = j, j + step
                t = (level - lm[a])/(lm[b] - lm[a])
                return float(10**(lw[a] + t*(lw[b] - lw[a])))
            j += step
        return None
    wm, wp = cross(-1), cross(+1)
    if wm is None or wp is None:
        return dict(status='none', reason='|K| does not fall to |K|_pk/sqrt(2) within the grid',
                    omega_minus=wm, omega_plus=wp)
    zeta = (wp - wm)/(2.0*pk['omega'])
    if zeta >= 1.0/math.sqrt(2.0):
        return dict(status='none', reason='zeta >= 1/sqrt(2)', zeta=zeta)
    T_pk = 2*math.pi/pk['omega']/60.0
    return dict(status='ok', omega_minus=wm, omega_plus=wp, zeta=zeta,
                T_d_min=T_pk*math.sqrt(1 - 2*zeta**2)/math.sqrt(1 - zeta**2))


def period_minutes(omega_pk: float) -> float:
    return 2*math.pi/omega_pk/60.0


# --- source side --------------------------------------------------------------
def _seq(curve: dict, *, with_extrema: bool) -> list:
    items = [dict(x=e['x'], value=e['value'], ambiguous=e['ambiguous']) for e in curve['entries']]
    if with_extrema:
        items += [dict(x=e['x'], value=e['value'], ambiguous=e['ambiguous'])
                  for e in curve['extrema'] if e['kind'] in ('peak_r2_window', 'dip_r3_window',
                                                              'dip_left_max', 'dip_right_max')]
    items.sort(key=lambda e: e['x'])
    return items


def _logy(curve: dict) -> bool:
    return curve['quantity'] in ('gain', 'period')


def source_value(curve: dict, x: float, *, allow_ambiguous: bool) -> dict:
    """The source at abscissa x: the node itself at a node (rel 1e-9), else
    linear in (log10 x, log10 y) (gain, period) or (log10 x, y) (phase)
    between ADJACENT nodes; outside the node span, or with an ambiguous node
    used (unless allowed): unavailable."""
    items = _seq(curve, with_extrema=False)
    for e in items:
        if abs(e['x'] - x) <= NODE_MATCH_RTOL*abs(x):
            if e['ambiguous'] and not allow_ambiguous:
                return dict(status='unavailable', reason='the node at this abscissa is ambiguous')
            return dict(status='ok', value=e['value'], interpolated=False)
    xs = [e['x'] for e in items]
    k = int(np.searchsorted(xs, x))
    if k == 0 or k == len(xs):
        return dict(status='unavailable', reason='outside the digitized node span')
    a, b = items[k - 1], items[k]
    if (a['ambiguous'] or b['ambiguous']) and not allow_ambiguous:
        return dict(status='unavailable', reason='an adjacent node is ambiguous')
    t = (math.log10(x) - math.log10(a['x']))/(math.log10(b['x']) - math.log10(a['x']))
    if _logy(curve):
        v = 10**(math.log10(a['value']) + t*(math.log10(b['value']) - math.log10(a['value'])))
    else:
        v = a['value'] + t*(b['value'] - a['value'])
    return dict(status='ok', value=float(v), interpolated=True, between=[a['x'], b['x']])


def source_slope(curve: dict, x: float, *, allow_ambiguous: bool) -> dict:
    """Local log-log slope of a period curve at abscissa x from its
    neighboring nodes (inside a segment: that segment; at a node: the mean of
    its two adjacent segments, one at an end)."""
    items = _seq(curve, with_extrema=False)
    xs = np.array([e['x'] for e in items])
    lx = np.log10(xs)
    ly = np.log10([e['value'] for e in items])
    seg = np.diff(ly)/np.diff(lx)
    amb = [e['ambiguous'] for e in items]
    at = [i for i, e in enumerate(items) if abs(e['x'] - x) <= NODE_MATCH_RTOL*abs(x)]
    if at:
        i = at[0]
        segs = [j for j in (i - 1, i) if 0 <= j < seg.size]
    else:
        k = int(np.searchsorted(xs, x))
        if k == 0 or k == xs.size:
            return dict(status='unavailable', reason='outside the digitized node span')
        segs = [k - 1]
    if not segs:
        return dict(status='unavailable', reason='a single node')
    if not allow_ambiguous and any(amb[j] or amb[j + 1] for j in segs):
        return dict(status='unavailable', reason='an adjacent node is ambiguous')
    return dict(status='ok', slope=float(np.mean([seg[j] for j in segs])))


def _extremum(curve: dict, kind: str) -> dict | None:
    for e in curve['extrema']:
        if e['kind'] == kind:
            return e
    return None


def source_interval(curve: dict, ext: dict, sense: str, *, allow_ambiguous: bool) -> dict:
    """I_pk / I_dip: the interval where the source lies within 2 u_y of its
    extremum (sense 'max' or 'min'), walked outward along the nodes and
    extremum reads, crossing by linear interpolation in (log10 omega, log10
    G), widened by 2 u_x (decades) at each end."""
    items = _seq(curve, with_extrema=True)
    xs = [e['x'] for e in items]
    i0 = xs.index(ext['x'])
    ly0 = math.log10(ext['value'])
    lim = 2*curve['u_y']
    sign = 1.0 if sense == 'max' else -1.0

    def inside(e):
        return sign*(ly0 - math.log10(e['value'])) <= lim

    ends, used_amb = [], False
    for step in (-1, +1):
        j = i0
        end = None
        while 0 <= j + step < len(items):
            nxt = items[j + step]
            used_amb |= nxt['ambiguous']
            if not inside(nxt):
                a, b = items[j], nxt
                la, lb = math.log10(a['value']), math.log10(b['value'])
                target = ly0 - sign*lim
                t = (target - la)/(lb - la)
                end = math.log10(a['x']) + t*(math.log10(b['x']) - math.log10(a['x']))
                break
            j += step
        if end is None:
            ends.append(dict(log10_omega=math.log10(items[j]['x']), open=True))
        else:
            ends.append(dict(log10_omega=end, open=False))
    if used_amb and not allow_ambiguous:
        return dict(status='unavailable', reason='an ambiguous node lies within the interval walk')
    lo = ends[0]['log10_omega'] - 2*curve['u_x']
    hi = ends[1]['log10_omega'] + 2*curve['u_x']
    return dict(status='ok', lo=float(10**lo), hi=float(10**hi),
                center=float(10**((lo + hi)/2)), open_ends=[ends[0]['open'], ends[1]['open']])


# ===========================================================================
# readings of one run against the sources
# ===========================================================================
def _words_factor(x: float) -> str:
    return f'differs by a factor of {_sig2(x)}'


def r1_curve(omega, Krho, curve, excluded: set, above_T=None) -> dict:
    """R1 per point of one curve or point set, with band summaries (primary:
    unambiguous; secondary: with ambiguous)."""
    q = curve['quantity']
    u = curve['u_y']
    points = []
    for e in curve['entries']:
        w = e['x']
        k = _match(omega, w)
        if q == 'gain':
            g = float(abs(Krho[k])/e['value'])
            d = math.log10(g)
            ok = abs(d) <= 2*u
            row = dict(omega=w, source=e['value'], model=float(abs(Krho[k])), g=g, log10_g=d,
                       consistent=ok, words=('consistent' if ok else _words_factor(g)))
        else:
            mp = float(phase_deg(Krho[k]))
            d = float(wrap_deg(mp - e['value']))
            ok = abs(d) <= 2*u
            row = dict(omega=w, source=e['value'], model=mp, dphi=d, consistent=ok,
                       words=('consistent' if ok else f'differs by {abs(d):.2g} deg'))
        row.update(ambiguous=e['ambiguous'], reason=e['reason'], band=band_of(w),
                   label=e['label'], omega_model=float(omega[k]),
                   above_omega_T=(None if above_T is None else bool(above_T[k])),
                   excluded_v6=(float(omega[k]) in excluded))
        if row['excluded_v6']:
            row.update(consistent=None, words='excluded (V6: FV off the exact reference by '
                                              'more than 2e-2 below 1e-2 rad/s)')
        points.append(row)
    bands = {}
    for variant, use in (('unambiguous', lambda p: not p['ambiguous'] and not p['excluded_v6']),
                         ('with_ambiguous', lambda p: not p['excluded_v6'])):
        bv = {}
        for name, *_ in BANDS:
            sel = [p for p in points if p['band'] == name and use(p)]
            if not sel:
                bv[name] = dict(n=0, status='unavailable')
                continue
            if q == 'gain':
                lg = np.array([p['log10_g'] for p in sel])
                med = float(np.median(lg))
                p10, p90 = (float(x) for x in np.percentile(lg, [10, 90]))
                bv[name] = dict(n=len(sel), g_med=float(10**med), log10_g_med=med,
                                range_10_90=[float(10**p10), float(10**p90)],
                                n_consistent=int(sum(p['consistent'] for p in sel)),
                                consistent=bool(abs(med) <= 2*u),
                                words=('consistent in gain' if abs(med) <= 2*u
                                       else _words_factor(10**med)))
            else:
                dp = np.array([p['dphi'] for p in sel])
                med = float(np.median(dp))
                p10, p90 = (float(x) for x in np.percentile(dp, [10, 90]))
                bv[name] = dict(n=len(sel), dphi_med=med, range_10_90=[p10, p90],
                                n_consistent=int(sum(p['consistent'] for p in sel)),
                                consistent=bool(abs(med) <= 2*u),
                                words=('consistent in phase' if abs(med) <= 2*u
                                       else f'differs by {abs(med):.2g} deg'))
        bands[variant] = bv
    outside = [p['omega'] for p in points if p['band'] is None]
    return dict(key=curve['key'], quantity=q, set_kind=curve['set_kind'], kind=curve['kind'],
                u=u, points=points, bands=bands, outside_bands=outside,
                excluded=[dict(omega=p['omega'], reason='V6') for p in points if p['excluded_v6']]
                + [dict(omega=p['omega'], reason=p['reason'] or 'ambiguous')
                   for p in points if p['ambiguous']])


def r2_curve(omega, Krho, curve, model_pk: dict, *, allow_ambiguous: bool) -> dict:
    ext = _extremum(curve, 'peak_r2_window')
    if ext is None:
        return dict(status='unavailable', reason='no peak_r2_window read')
    if ext['ambiguous'] and not allow_ambiguous:
        return dict(status='unavailable', reason=f'the source peak read is ambiguous: {ext["reason"]}')
    src_peak = not (ext.get('note') or '').startswith(NO_PEAK_NOTE)
    if not src_peak and model_pk['status'] != 'peak':
        return dict(status='reported', words='no peak in msrnoise or the source')
    if not src_peak:
        return dict(status='reported', words='peak in msrnoise only', omega_pk=model_pk['omega'])
    k = _match(omega, ext['x'])
    height = float(abs(Krho[k])/ext['value'])
    if model_pk['status'] != 'peak':
        return dict(status='reported', words='peak in the source only', omega_src=ext['x'],
                    peak_height_ratio=height)
    I = source_interval(curve, ext, 'max', allow_ambiguous=allow_ambiguous)
    if I['status'] != 'ok':
        return dict(status='unavailable', reason=I['reason'], omega_pk=model_pk['omega'],
                    omega_src=ext['x'], peak_height_ratio=height)
    ok = I['lo'] <= model_pk['omega'] <= I['hi']
    f = model_pk['omega']/I['center']
    return dict(status='ok', omega_pk=model_pk['omega'], omega_src=ext['x'], I_pk=[I['lo'], I['hi']],
                I_open_ends=I['open_ends'], omega_c=I['center'], factor=f, log10_factor=math.log10(f),
                consistent=ok, words=('consistent' if ok else _words_factor(f)),
                peak_height_ratio=height)


def r3_curve(curve, model_dp: dict, *, allow_ambiguous: bool) -> dict:
    ext = _extremum(curve, 'dip_r3_window')
    if ext is None:
        return dict(status='unavailable', reason='no dip_r3_window read')
    if ext['ambiguous'] and not allow_ambiguous:
        return dict(status='unavailable', reason=f'the source dip read is ambiguous: {ext["reason"]}')
    src_dip = not (ext.get('note') or '').startswith(NO_DIP_NOTE)
    mdip = model_dp['status'] == 'dip'
    if not src_dip and not mdip:
        return dict(status='reported', words='no dip in msrnoise or the source')
    if not src_dip:
        return dict(status='reported', words='dip in msrnoise only', omega_dip=model_dp['omega'])
    if not mdip:
        return dict(status='reported', words='dip in the source only', omega_src=ext['x'])
    I = source_interval(curve, ext, 'min', allow_ambiguous=allow_ambiguous)
    sides = [_extremum(curve, k) for k in ('dip_left_max', 'dip_right_max')]
    out = dict(omega_dip=model_dp['omega'], omega_src=ext['x'], R=model_dp.get('R'),
               vs_loop=model_dp.get('vs_loop'))
    if I['status'] != 'ok':
        return dict(out, status='unavailable', reason=I['reason'])
    out.update(I_dip=[I['lo'], I['hi']], I_open_ends=I['open_ends'], omega_c=I['center'],
               omega_factor=model_dp['omega']/I['center'],
               omega_consistent=bool(I['lo'] <= model_dp['omega'] <= I['hi']))
    if any(s is None for s in sides) or (not allow_ambiguous and any(s['ambiguous'] for s in sides)):
        return dict(out, status='unavailable', reason='a side maximum of the source dip is '
                    'missing or ambiguous (R_src unavailable)')
    R_src = dip_ratio(ext['value'], sides[0]['value'], sides[1]['value'])
    out['R_src'] = R_src
    if out['R'] is None:
        return dict(out, status='unavailable', reason='model R undefined')
    lr = math.log10(out['R']/R_src)
    r_ok = abs(lr) <= 2*math.sqrt(3)*curve['u_y']
    ok = out['omega_consistent'] and r_ok
    words = 'consistent' if ok else '; '.join(
        w for w in (None if out['omega_consistent'] else
                    f'dip frequency {_words_factor(out["omega_factor"])}',
                    None if r_ok else f'dip ratio {_words_factor(out["R"]/R_src)}') if w)
    return dict(out, status='ok', R_factor=out['R']/R_src, log10_R_factor=lr,
                R_consistent=r_ok, consistent=ok, words=words)


def r5_curve(curve, model_sl: dict, *, allow_ambiguous: bool) -> dict:
    vals = []
    for t in SLOPE_SOURCE:
        v = source_value(curve, t, allow_ambiguous=allow_ambiguous)
        if v['status'] != 'ok':
            return dict(status='unavailable', reason=f'source at {t}: {v["reason"]}',
                        model_slope=model_sl['slope'])
        vals.append(v['value'])
    s_src = lsq_slope(np.log10(SLOPE_SOURCE), np.log10(vals))
    d = model_sl['slope'] - s_src
    band = 2*math.sqrt(2)*curve['u_y']/math.log10(3.0)
    ok = abs(d) <= band
    return dict(status='ok', model_slope=model_sl['slope'], source_slope=s_src, difference=d,
                band=band, consistent=ok, words=('consistent' if ok else f'differs by {abs(d):.2g}'))


def e3_readings(omega, Krho, e3: list) -> list:
    out = []
    for t in e3:
        k = _match(omega, t['omega'])
        mp = float(phase_deg(Krho[k]))
        d = float(wrap_deg(mp - t['phase']['value']))
        ok = abs(d) <= 2*t['phase']['s']
        out.append(dict(key=t['key'], omega=t['omega'], model_phase=mp,
                        source_phase=t['phase'], dphi=d, consistent=ok,
                        words=('consistent' if ok else f'differs by {abs(d):.2g} deg'),
                        model_magnitude=float(abs(Krho[k])), source_magnitude=t['magnitude'],
                        magnitude='not compared: E3 states that the magnitude ratios of test '
                                  '27341 are normalized (Fig. 26(c) caption, x 1.30; Table VIII '
                                  'assigns Fig. 26(c) to test 27341); the statements are quoted '
                                  'in e3_tables_3_5.yaml (normalization_statements)'))
    return out


def run_readings(arrays: dict, curves: list, e3: list, *, fuel, power, static, excluded) -> dict:
    """R1, R2, R3, R5 of one G1 run (or R1 of the static run, R6)."""
    omega = arrays['omega']
    Krho = arrays['K_rho']
    mag = np.abs(Krho)
    out = dict(r1=[], r2={}, r3={}, r5={}, e3=[])
    pk = model_peak(omega, mag)
    dp = model_dip(omega, mag)
    sl = model_slope(omega, mag)
    out['model'] = dict(peak=pk, dip=dp, slope=sl,
                        period_min=(period_minutes(pk['omega']) if pk['status'] == 'peak' else None))
    for c in curves:
        if c['abscissa'] != 'omega' or c['fuel'] != fuel or c['static'] != static:
            continue
        if not _power_match(c['power'], power):
            continue
        above_T = (arrays['thermal_above_omega_res'] if 'thermal_above_omega_res' in arrays
                   and bool(arrays['thermal_flag_defined']) else None)
        out['r1'].append(r1_curve(omega, Krho, c, excluded, above_T))
        if static or c['quantity'] != 'gain' or c['set_kind'] != 'curve':
            continue
        out['r2'][c['key']] = {v: r2_curve(omega, Krho, c, pk, allow_ambiguous=(v == 'with_ambiguous'))
                               for v in ('unambiguous', 'with_ambiguous')}
        out['r3'][c['key']] = {v: r3_curve(c, dp, allow_ambiguous=(v == 'with_ambiguous'))
                               for v in ('unambiguous', 'with_ambiguous')}
        out['r5'][c['key']] = {v: r5_curve(c, sl, allow_ambiguous=(v == 'with_ambiguous'))
                               for v in ('unambiguous', 'with_ambiguous')}
    if not static:
        out['e3'] = e3_readings(omega, Krho, [t for t in e3 if t['fuel'] == fuel
                                              and _power_match(t['power'], power)])
    return out


def r4_readings(arrays: dict, power: float, curves: list) -> dict:
    """R4 on one G2 run: T_pk (and T_d) against the period curves and points."""
    omega = arrays['omega']
    mag = np.abs(arrays['K_rho'])
    pk = model_peak(omega, mag, window=PERIOD_WINDOW)
    td = damped_period(omega, mag, pk)
    T_pk = period_minutes(pk['omega']) if pk['status'] == 'peak' else None
    T_d = td.get('T_d_min') if td['status'] == 'ok' else None
    model = dict(peak=pk, T_pk_min=T_pk, damped=td, T_d_min=T_d)
    comps = []
    theory = {c['figure']: c for c in curves if c['quantity'] == 'period'
              and c['set_kind'] == 'curve'}
    for c in curves:
        if c['quantity'] != 'period':
            continue
        for variant in ('unambiguous', 'with_ambiguous'):
            allow = variant == 'with_ambiguous'
            if c['set_kind'] == 'curve':
                sv = source_value(c, power, allow_ambiguous=allow)
                ss = source_slope(c, power, allow_ambiguous=allow)
                u_T, u_P = c['u_y'], c['u_x']
                src_label = 'curve'
            else:
                hits = [e for e in c['entries'] if e['x'] == power]
                if not hits:
                    continue
                e = hits[0]
                if e['ambiguous'] and not allow:
                    sv = dict(status='unavailable', reason=f'ambiguous point: {e["reason"]}')
                else:
                    sv = dict(status='ok', value=e['value'], interpolated=False)
                th = theory.get(c['figure'])
                ss = (source_slope(th, power, allow_ambiguous=allow) if th is not None
                      else dict(status='unavailable', reason='no theory curve for the slope'))
                u_T, u_P = c['u_y'], c['u_x']
                src_label = 'point'
            row = dict(key=c['key'], variant=variant, source_kind=src_label, power_MW=power)
            if sv['status'] != 'ok' or ss['status'] != 'ok':
                row.update(status='unavailable',
                           reason=sv.get('reason') if sv['status'] != 'ok' else ss.get('reason'))
                comps.append(row)
                continue
            band = 2*(u_T + abs(ss['slope'])*u_P)
            row.update(status='ok', T_src_min=sv['value'], s_src=ss['slope'], u_T=u_T, u_P=u_P,
                       band_log10=band)
            for name, T in (('T_pk', T_pk), ('T_d', T_d)):
                if T is None:
                    row[name] = dict(status='unavailable', reason='no model value')
                    continue
                lr = math.log10(T/sv['value'])
                ok = abs(lr) <= band
                row[name] = dict(status='ok', T_min=T, factor=T/sv['value'], log10_factor=lr,
                                 consistent=ok,
                                 words=('consistent' if ok else _words_factor(T/sv['value'])))
            comps.append(row)
    return dict(model=model, comparisons=comps)


# ===========================================================================
# summary
# ===========================================================================
def _load_runs(dirs) -> tuple[dict, list]:
    runs, drivers = {}, []
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            raise UsageError(f'--runs {d}: not a directory')
        for m in sorted(p.glob('*/manifest.json')):
            meta = json.loads(m.read_text(encoding='utf-8'))
            rid = meta.get('run_id')
            if rid in runs:
                raise UsageError(f'run id {rid} appears twice')
            arrays = None
            npz = m.parent/'result.npz'
            if npz.exists():
                with np.load(npz, allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
            runs[rid] = dict(meta=meta, arrays=arrays, dir=str(m.parent))
        for drv in sorted(p.glob('driver-*.json')):
            drivers.append(json.loads(drv.read_text(encoding='utf-8')))
    if not runs:
        raise UsageError('no run records found')
    return runs, drivers


def _scalar(a):
    return a.item() if isinstance(a, np.ndarray) and a.ndim == 0 else a


def _consistent_rT(per_rT: dict) -> dict:
    """The r_T values at which a reading is consistent and the brackets
    (adjacent r_T whose signed discrepancies differ in sign)."""
    keys = sorted(k for k in per_rT if per_rT[k] is not None)
    cons = [k for k in keys if per_rT[k].get('consistent')]
    brackets = []
    for a, b in zip(keys, keys[1:]):
        da, db = per_rT[a].get('d'), per_rT[b].get('d')
        if da is None or db is None:
            continue
        if da*db <= 0 and not (per_rT[a].get('phase') and max(abs(da), abs(db)) >= 90):
            brackets.append(f'bracketed by r_T = {a:g} and {b:g}')
    return dict(consistent_at_r_T=cons, brackets=brackets)


def summary_command(args) -> int:
    out = _under_runs(Path(args.output_dir))
    if out.exists():
        raise UsageError(f'--output-dir exists (fresh directories only): {_scrub(str(out))}')
    runs, drivers = _load_runs(args.runs)
    checks = {}
    # --- configs and sources (from this tree; pins compared, V1) ----------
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
        fuel = m['unit']['fuel']
        pins = m.get('pins') or {}
        want = dict(config_sha256=cfgs[fuel]['sha256'],
                    digitized={d['name']: d['sha256'] for d in digs[fuel]},
                    pdf_sha256={d['pdf_file']: d['pdf_sha256'] for d in digs[fuel]})
        bad = [k for k, v in want.items() if pins.get(k) != v]
        h5 = pins.get('endf_h5') or {}
        if h5.get('status') not in H5_ACCEPTED_STATUSES:
            bad.append('endf_h5')
        if bad:
            v1.append(dict(run_id=rid, mismatched=bad))
    checks['V1'] = dict(passed=not v1, failures=v1,
                        endf_h5={f: sorted({json.dumps(r['meta']['pins'].get('endf_h5'),
                                                       sort_keys=True)
                                            for r in runs.values()
                                            if r['meta']['unit']['fuel'] == f}) for f in fuels})
    # --- per-unit checks (V2, V3, V4, V6) ------------------------------------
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
    # --- readings per run -------------------------------------------------
    readings = {}
    M = max(int(r['meta']['mesh_M']) for r in runs.values())
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        a = r['arrays']
        if a is None:
            continue
        fuel = u['fuel']
        if u['kind'] == 'ker' and u['grid'] == 'G1':
            if u['power_MW'] != 0.0:
                ex = set()
            elif u['series'] == 'm1':
                ex = excl.get((fuel, int(u['n'])), set())
            else:                      # S4, S5 at P = 0: the primary run's (mesh M) exclusions
                ex = excl.get((fuel, M), set())
            readings[rid] = run_readings(a, curves[fuel], e3s[fuel], fuel=fuel,
                                         power=float(u['power_MW']), static=False, excluded=ex)
        elif u['kind'] == 'ker' and u['grid'] == 'G2':
            readings[rid] = r4_readings(a, float(u['power_MW']), curves[fuel])
        elif u['kind'] == 'r6':
            readings[rid] = run_readings(a, curves[fuel], [], fuel=fuel, power=0.0, static=True,
                                         excluded=set())
    # --- R0 ---------------------------------------------------------------
    r0 = {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['kind'] != 'sys' or r['arrays'] is None:
            continue
        a = r['arrays']
        fuel = u['fuel']
        facts = dict(critical_sigma_a=float(a['critical_sigma_a']), k_flow=float(a['k_flow']),
                     k_static=float(a['k_static']), delta_rho_circ=float(a['delta_rho_circ']),
                     beta_circ=float(a['beta_circ']), rho_A=float(a['rho_A']))
        comp = []
        for src in cfgs[fuel]['cfg']['r0_sources']:
            row = dict(id=src['id'], locator=src['locator'])
            for key, mval in (('beta_circulating', facts['beta_circ']),
                              ('delta_rho_circ', facts['delta_rho_circ'])):
                sv = src.get(key)
                if sv is None:
                    continue
                row[key] = dict(source=sv, model=mval, factor=mval/sv,
                                words=_words_factor(mval/sv))
            beta_in = float(cfgs[fuel]['cfg']['delayed']['beta_total'])
            row['beta_stationary'] = dict(source=src['beta_stationary'], model=beta_in,
                                          factor=beta_in/src['beta_stationary'],
                                          words=_words_factor(beta_in/src['beta_stationary']),
                                          note='the model input (E1 Table I stationary), not '
                                               'computed')
            comp.append(row)
        r0[rid] = dict(facts=facts, comparisons=comp)
    # --- V5 mesh -------------------------------------------------------------
    v5 = []
    pairs = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['kind'] != 'ker' or u['series'] not in ('m1', 'm2'):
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
        if key[0] == 'm1':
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
    checks['V5'] = dict(passed=not v5, failures=v5, pairs=v5_rows, n_pairs=len(pairs), mesh_M=M,
                        next_mesh=(None if not v5 else
                                   next((m for m in MESH_LADDER if m > M), 'stop for the owner')))
    # --- V7 completeness ---------------------------------------------------
    v7 = []
    need_meta = ('case_sha256', 'pins', 'commit', 'tree', 'script_sha256', 'record_body')
    for rid, r in runs.items():
        m = r['meta']
        miss = [k for k in need_meta if m.get(k) in (None, '', {})]
        body = m.get('record_body') or {}
        if m['unit']['kind'] in ('sys', 'ker', 'r6') and not body.get('derived'):
            miss.append('derived')
        if m['unit']['kind'] == 'ker':
            if 'omega_T' not in (r['arrays'] or {}):
                miss.append('omega_T')
            if 'thermal_above_omega_res' not in (r['arrays'] or {}):
                miss.append('flags')
        if miss:
            v7.append(dict(run_id=rid, missing=miss))
    if not drivers:
        v7.append(dict(run_id=None, missing=['driver record']))
    for drv in drivers:
        miss = [k for k in ('host_label', 'environment', 'commit') if not drv.get(k)]
        if miss:
            v7.append(dict(driver=drv.get('started_utc'), missing=miss))
    # the whole plan present (every run id of the drivers' configs at mesh M)
    plan_cfgs = {}
    for drv in drivers:
        for f, c in (drv.get('configs') or {}).items():
            plan_cfgs.setdefault(f, c['path'])
    for f in fuels:
        plan_cfgs.setdefault(f, cfgs[f]['path'])
    lcs = {f: load_config(pth) for f, pth in plan_cfgs.items()}
    cbf = {f: [c for n in lc['cfg']['digitized'] for c in source_curves(load_digitized(n))]
           for f, lc in lcs.items()}
    planned = {u.run_id for u in plan(lcs, cbf, M)}
    missing = sorted(planned - set(runs))
    extra = sorted(set(runs) - planned)
    checks['V7'] = dict(passed=not v7 and not errors and not missing, failures=v7,
                        errors=sorted(errors), missing_run_ids=missing, unplanned_run_ids=extra,
                        n_planned=len(planned))
    # --- cross-r_T aggregation and R7 --------------------------------------
    agg = aggregate(runs, readings, M)
    r7 = sensitivities(runs, readings, M)
    passed = all(c['passed'] for c in checks.values())
    smoke = any(bool(r['meta'].get('smoke')) for r in runs.values())
    summary = dict(record='p5c-summary', schema=SCHEMA,
                   script_sha256=_sha256_file(Path(__file__).resolve()),
                   commits=sorted({r['meta']['commit'] for r in runs.values()}),
                   tree_dirty=sorted({bool(r['meta']['tree_dirty']) for r in runs.values()}),
                   smoke=smoke, of_record=(not smoke), mesh_M=M,
                   host_labels=sorted({str(d.get('host_label')) for d in drivers}),
                   checks=checks, passed=passed, r0=r0, readings=readings, by_r_T=agg, r7=r7,
                   n_runs=len(runs), configs={f: dict(path=lc['path'], sha256=lc['sha256'])
                                              for f, lc in cfgs.items()},
                   reported_not_judged=('P5 is reported (OQ-7, OQ-40): only V1-V7 are judged; '
                                        'the readings are recorded either way'))
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(_jsonify(summary), indent=1, sort_keys=True)
                                    + '\n', encoding='utf-8')
    for name, c in checks.items():
        print(f'{name} {"pass" if c["passed"] else "FAIL"}', flush=True)
    return 0 if passed else 1


def aggregate(runs: dict, readings: dict, M: int) -> dict:
    """For each M1 reading at mesh M: the r_T values at which it is
    consistent and the brackets."""
    groups = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['series'] != 'm1' or u['mesh_role'] != 'M' or rid not in readings:
            continue
        groups.setdefault((u['fuel'], u['power_MW']), {})[u['r_T']] = readings[rid]
    out = {}
    for (fuel, P), per in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if P == 0.0:
            continue
        rts = sorted(per)
        items = {}
        first = per[rts[0]]
        for ci, c in enumerate(first['r1']):
            for pi, p in enumerate(c['points']):
                d = {}
                for rt in rts:
                    q = per[rt]['r1'][ci]['points'][pi]
                    d[rt] = dict(consistent=q['consistent'],
                                 d=(q['log10_g'] if c['quantity'] == 'gain' else q['dphi']),
                                 phase=c['quantity'] != 'gain')
                items[f'{c["key"]}@{p["omega"]!r}'] = dict(ambiguous=p['ambiguous'],
                                                           excluded_v6=p['excluded_v6'],
                                                           **_consistent_rT(d))
            for band in ('B1', 'B2', 'B3', 'B4'):
                d = {}
                for rt in rts:
                    b = per[rt]['r1'][ci]['bands']['unambiguous'][band]
                    if b.get('n', 0) == 0:
                        d[rt] = None
                        continue
                    d[rt] = dict(consistent=b['consistent'],
                                 d=(b['log10_g_med'] if c['quantity'] == 'gain' else b['dphi_med']),
                                 phase=c['quantity'] != 'gain')
                items[f'{c["key"]}@{band}'] = _consistent_rT(d)
        for kind in ('r2', 'r3', 'r5'):
            for key in first[kind]:
                d = {}
                for rt in rts:
                    x = per[rt][kind][key]['unambiguous']
                    if x.get('status') != 'ok':
                        d[rt] = None
                        continue
                    dd = dict(r2=x.get('log10_factor'), r3=x.get('log10_R_factor'),
                              r5=x.get('difference'))[kind]
                    d[rt] = dict(consistent=x['consistent'], d=dd, phase=False)
                items[f'{kind}:{key}'] = _consistent_rT(d)
        for ti, t in enumerate(first['e3']):
            d = {rt: dict(consistent=per[rt]['e3'][ti]['consistent'], d=per[rt]['e3'][ti]['dphi'],
                          phase=True) for rt in rts}
            items[f'e3:{t["key"]}'] = _consistent_rT(d)
        out[f'{fuel}@P{P:g}'] = items
    # R4 on M2 at mesh M
    r4 = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['series'] != 'm2' or u['mesh_role'] != 'M' or rid not in readings:
            continue
        for row in readings[rid]['comparisons']:
            if row['variant'] != 'unambiguous' or row['status'] != 'ok':
                continue
            for name in ('T_pk', 'T_d'):
                x = row[name]
                k = f'{row["key"]}@P{u["power_MW"]!r}:{name}'
                r4.setdefault(k, {})[u['r_T']] = (None if x['status'] != 'ok' else
                                                   dict(consistent=x['consistent'],
                                                        d=x['log10_factor'], phase=False))
    out['r4'] = {k: _consistent_rT(v) for k, v in sorted(r4.items())}
    return out


def sensitivities(runs: dict, readings: dict, M: int) -> dict:
    """R7: the change of each R1 band median, omega_pk, omega_dip and R of
    S1-S5 from the primary run (mesh M), as factors (phase: differences)."""
    prim = {}
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['series'] == 'm1' and u['mesh_role'] == 'M' and rid in readings:
            prim[(u['fuel'], u['power_MW'], u['r_T'])] = rid
    out = {}
    for rid, r in sorted(runs.items()):
        u = r['meta']['unit']
        if u['series'] not in ('s1', 's2', 's3', 's4', 's5') or rid not in readings:
            continue
        key = (u['fuel'], u['power_MW'], None if u['power_MW'] == 0.0 else u['r_T'])
        pid = prim.get(key)
        if pid is None:
            out[rid] = dict(status='unavailable', reason='primary run missing')
            continue
        S, P = readings[rid], readings[pid]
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
        out[rid] = dict(primary=pid, bands=bands, model=mods)
    return out


# ===========================================================================
# CLI
# ===========================================================================
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog='msre_feedback_compare.py',
        description='1-D MSRE model against the published MSRE frequency responses (card '
                    'TASK-20261027-03 P5c). Exit 0 every validity check passes, 1 one fails '
                    '(records written), 2 invalid input or any other error.')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run', help='run the matrix (or --only a subset) into a fresh directory')
    run.add_argument('--config', action='append', default=None,
                     help='model config (repeatable; default both shipped configs)')
    run.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
    run.add_argument('--host-label', default=None, metavar='TEXT',
                     help="host description (never its host name; the literal 'owl' accepted)")
    run.add_argument('--jobs', type=int, default=None, help='processes (default 1)')
    run.add_argument('--only', default=None, help='run only ids matching this glob')
    run.add_argument('--mesh', type=int, default=None,
                     help=f'mesh M of record, one of {MESH_LADDER} (default the config\'s)')
    run.add_argument('--cells', type=int, default=None,
                     help='smoke run at M = N cells (never of record)')
    sm = sub.add_parser('summary', help='judge V1-V7 and record the readings R0-R7')
    sm.add_argument('--runs', nargs='+', required=True, help='run directories')
    sm.add_argument('--output-dir', required=True, help='fresh directory under 00runs/')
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
