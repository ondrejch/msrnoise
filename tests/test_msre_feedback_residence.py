"""TASK-20261027-03 P7a2: sensitivity S9, the circulating delayed fraction
calibrated to the measured loss (``scripts/msre_feedback_residence.py``,
``configs/feedback/msre_residence.yaml``; card P7, D14-D19, CR-0 to CR-7).

References are derived here from the card, never from the script's outputs:

* the loader: every card value of D19 refused when changed (the target
  -2.22e-3 and +2.12e-3, the bracket, tolerances, mesh, fuel, the CR-3 range
  and point count, the edges of every criterion), unknown and missing keys,
  and a pinned F7-1 file or record whose sha256 differs (exit 2);
* D14: tau_Lp = tau_L - (tau_p - tau_c) and u_p = L/tau_p, exact at tau_p =
  tau_c, the total 25.19 s held, the heat side unmodified;
* D15: the calibration at 64 cells; the loss at tau_p* recomputed here on an
  S9 system built here (R0's 1/k_static - 1/k_flow) equals -2.12e-3, while
  the unweighted loss (beta_circ - beta_T) there does not; criterion edges
  inclusive (calibrate with the brentq stage stubbed);
* CR-0c at 64 and 128 cells: the base (tau_p = tau_c) arrays of the sys, m1,
  p1 and RC ker units bit for bit those of the compare, plant and
  replication scripts' own functions (G1 units on six of their omegas); one
  sys unit end to end through ``run --base`` against ``msre_feedback_compare.py
  run``. The whole-grid end-to-end form at 64 and 128 cells is opt in
  (MSRNOISE_P7A2_CR0C_CLI=1);
* CR-1: the S9 kernel units against a heat side and an S9 system built here
  (Wc, flow rate, tau_L, r_T, omega_T bit for bit those of P5c's system; the
  kernel K_rho bit for bit; the plant unit as P6c's);
* D16: the PK reduction against a Gauss-Legendre quadrature of the plug-flow
  precursor balance with importance sin(pi x/L) (1e-10 relative);
* D18 reading code on synthetic inputs: the floor phrase (edges inclusive),
  the wrapped phase change, shares, the model-free b (ambiguous nodes and
  flagged symbols out), the reference id at 4096, the V6 exclusions of the
  glue at P = 0 only;
* ``summary`` on a set of 16-cell S9 sys units and units built from the P5c,
  P6c and RC records (gitignored 00runs/; skipped when absent, failing
  instead when MSRNOISE_P7A2_RECORDS=1): CR-6 (the reading glue reproduces the
  P5c and RC readings bit for bit), CR-2a judged on the run's value, CR-3 on a
  K_rho made here from the P5c record and D16, the void readings at mesh M
  (not M/2) and at the salt speed, m = V_A1/V_M1 with V_A1 read, the change
  rows against the 4096 ids of P5c (P6c for plant units), and the edges of
  CR-2a, CR-2b and V-C3.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_feedback_residence.py'
RES_YAML = ROOT / 'configs' / 'feedback' / 'msre_residence.yaml'
RECORDS_ENV = 'MSRNOISE_P7A2_RECORDS'        # 1: the record tests fail when records are absent
RUNS_ENV = 'MSRNOISE_P7A2_RUNS_ROOT'         # the 00runs/ holding the F7-1 records
CLI_ENV = 'MSRNOISE_P7A2_CR0C_CLI'           # 1: CR-0c end to end on the whole grids
LABEL = 'test author'

# card F7-1: the files P7 must not edit (sha256 prefixes of the card; full values here)
F7_FILES = {
    'scripts/msre_feedback_compare.py':
        'd128636a2d79794701ffdbde7e88a958f302e98af1e99d12cc3a64226d27fbd5',
    'scripts/msre_feedback_plant.py':
        '07af8b54741220c107125fd72acdae3341948866da93deeb016eeff49b9b22cb',
    'scripts/msre_void_replication.py':
        '6e36afc9a73701691668c7a658676c9ebf6e71045868336ab47d5735a5a73ef9',
    'configs/feedback/msre_235u.yaml':
        '5e96f3b3d84f0a0ad2ed148446dc1eaad86e35bd647dd563b430cd57ada69639',
    'configs/feedback/msre_plant.yaml':
        '38a619651744dbf01b61420c46f922f35fcdcc48e9a3c67020718a667c259a51',
    'configs/void/msre_void_model.yaml':
        'e05d2a3b0720ac8cbdd95512b47b6690738182c69d863406d6d989e1c130436e',
}
P5C_SUMMARY = Path('feedback/2026-11-09/p5c-summary-M4096/summary.json')
P5C_SUMMARY_SHA = '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'
P5C_RUN = Path('feedback/2026-11-09/p5c-run-M4096')
P6C_SUMMARY = Path('feedback/2026-11-14/p6c-summary2-M4096/summary.json')
P6C_RUN = Path('feedback/2026-11-14/p6c-run2-M4096')
RC_READINGS = Path('void/2026-11-13/rc-summary/readings.json')
RC_RUN = Path('void/2026-11-13/rc-model-M4096')
PRESSURE = Path('void/2026-11-21/pressure-run/readings.json')
# F7-2: R0 of record (235U, 4096)
R0_DELTA_235 = -2.936427302616451e-3
R0_BETA_CIRC_235 = 4.144475715576776e-3
# card values
TARGET = -2.12e-3
L_CM, TAU_C, TAU_L = 170.027, 8.46, 16.73
TOTAL = 8.46 + 16.73
LAMBDA_235 = 2.4e-4
SMALL = 64                                    # the small calibration mesh
SUMMARY_CELLS = 16


def _load_script():
    name = 'msre_feedback_residence_p7a2_under_test'
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod             # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


RS = _load_script()
MC = RS.mfc
MP = RS.mfp
UsageError = MC.UsageError


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _runs(tmp_path) -> Path:
    d = tmp_path / '00runs'
    d.mkdir(exist_ok=True)
    return d


_DIGITIZED_CACHE: dict = {}
_RC_INPUTS = RS.rc_inputs
_LOAD_DIGITIZED = MC.load_digitized


def _cached_load_digitized(name):
    """MC.load_digitized parses YAML (0.3 s a file); a deep copy of the first
    parse of each name serves the repeated prepares here."""
    if name not in _DIGITIZED_CACHE:
        _DIGITIZED_CACHE[name] = _LOAD_DIGITIZED(name)
    return copy.deepcopy(_DIGITIZED_CACHE[name])


@pytest.fixture(scope='module', autouse=True)
def _fast_digitized():
    with pytest.MonkeyPatch.context() as mp:
        for mod in (MC, MP, RS):
            mp.setattr(mod, 'load_digitized', _cached_load_digitized)
        mp.setattr(RS, 'rc_inputs', lambda: copy.deepcopy(_rcin()))     # 1.2 s a call
        yield


@functools.lru_cache(maxsize=None)
def _res() -> dict:
    return RS.load_residence()


@functools.lru_cache(maxsize=None)
def _cfgs() -> dict:
    return RS._load_cfgs(_res())


@functools.lru_cache(maxsize=None)
def _plant() -> dict:
    return RS._plant_checked(_res())


@functools.lru_cache(maxsize=None)
def _rcin() -> dict:
    return _RC_INPUTS()


def _cfg(fuel='235U') -> dict:
    return _cfgs()[fuel]['cfg']


@functools.lru_cache(maxsize=None)
def _curves() -> dict:
    return {f: [c for n in lc['cfg']['digitized'] for c in MC.source_curves(MC.load_digitized(n))]
            for f, lc in _cfgs().items()}


def _plan(M: int) -> dict:
    return {u.run_id: u for u in RS.plan_s9(_cfgs(), _curves(), M)}


# =============================================================================
# my own S9 system (D14) and loss (R0's quantity)
# =============================================================================
def _my_s9_system(fuel: str, n: int, tau_p: float):
    """noise_sim.flowing_system on P5c's medium with u = L/tau_p and the loop
    tau_L - (tau_p - tau_c), return 1 (card D14), built here."""
    from msrnoise import noise_sim
    from msrnoise.mesh import slab_1d
    cfg = _cfg(fuel)
    dm = MC.derived_model(cfg)
    L, tc, tL = dm['length_cm'], dm['core_transit_s'], dm['loop_time_s']
    medium = dict(D=dm['D_cm'], v=dm['v_cm_s'], sigma_a=dm['nu_sigma_f_per_cm'],
                  nu_sigma_f=dm['nu_sigma_f_per_cm'], u=L/tau_p)
    prec = [{'beta': float(b), 'lambda': float(lam)}
            for b, lam in zip(dm['beta'], dm['decay_constants_per_s'])]
    g = cfg['geometry']
    return noise_sim.flowing_system(slab_1d(L, n), medium, prec, tL - (tau_p - tc), 1.0,
                                    verified_band_rad_s=MC.FLOWING_BAND,
                                    name=f'{cfg["name"]}_N{n}', left=g['left'], right=g['right'])


def _my_loss(system) -> float:
    sa = float(system.group_values('sigma_a')[0])
    return 1.0/MC.k_fv(system, sa, u=1.0e-9, open_inlet=True) - 1.0/MC.k_fv(system, sa)


# =============================================================================
# D16 by quadrature (independent of the closed form)
# =============================================================================
def _gl(a, b, panels, nodes):
    x, w = np.polynomial.legendre.leggauss(nodes)
    e = np.linspace(a, b, panels + 1)
    h = 0.5*(e[1:] - e[:-1])
    X = (h[:, None]*x[None, :] + 0.5*(e[1:] + e[:-1])[:, None]).ravel()
    W = (h[:, None]*w[None, :]).ravel()
    return X, W


def _R_quad(lam, omega, *, L, tau, tau_loop, panels=8, nodes=40):
    """(2 lam/L) int_0^L C(x) sin(pi x/L) dx for u C' + s C = sin(pi x/L) on
    [0, L] at u = L/tau, C(0) = C(L) exp(-s tau_loop) (return 1): both the
    particular part and the inner product by composite Gauss-Legendre."""
    u = L/tau
    k = math.pi/L
    s = lam + 1j*omega
    a = s/u
    t, wt = _gl(0.0, 1.0, panels, nodes)

    def part(x):        # (1/u) int_0^x exp(-a (x - y)) sin(k y) dy, y = x t
        x = np.asarray(x, dtype=float)[:, None]
        return (x[:, 0]/u)*np.sum(wt[None, :]*np.exp(-a*x*(1.0 - t[None, :]))
                                  * np.sin(k*x*t[None, :]), axis=1)
    IL = part(np.array([L]))[0]
    e_loop = np.exp(-s*tau_loop)
    C_in = IL*e_loop/(1.0 - np.exp(-a*L)*e_loop)
    X, W = _gl(0.0, L, panels, nodes)
    C = C_in*np.exp(-a*X) + part(X)
    return complex((2.0*lam/L)*np.sum(W*C*np.sin(k*X)))


def _pk_closed(lam, omega, *, L, tau, tau_loop):
    """D16's R(omega), written here from the card (checked against _R_quad)."""
    w = np.asarray(omega, dtype=float)
    u, k = L/tau, math.pi/L
    s = lam + 1j*w
    a = s/u
    E = np.exp(-s*tau)
    d = a**2 + k**2
    IL = (k/u)*(1.0 + E)/d
    Cin = IL*np.exp(-s*tau_loop)/(1.0 - E*np.exp(-s*tau_loop))
    return (2.0*lam/L)*(Cin*k*(1.0 + E)/d + (a*L/2.0 + k**2*(1.0 + E)/d)/(u*d))


def _my_G(omega, *, beta, lam, Lambda, L, tau, total):
    w = np.asarray(omega, dtype=float)
    tl = total - tau
    R = np.array([_pk_closed(x, w, L=L, tau=tau, tau_loop=tl) for x in lam])
    f = np.array([float(np.real(_pk_closed(x, 0.0, L=L, tau=tau, tau_loop=tl))) for x in lam])
    b = np.asarray(beta, dtype=float)
    return 1.0/(1j*w*Lambda + np.sum(b*f) - np.sum(b[:, None]*R, axis=0))


# =============================================================================
# the loader (D19)
# =============================================================================
def test_shipped_config_loads_with_the_card_values_and_the_f71_files_unchanged():
    res = _res()
    c = res['cfg']
    assert c['format'] == 'msrnoise-msre-residence/1'
    assert c['target']['delta_rho_circ'] == -2.12e-3
    assert c['calibration']['bracket_s'] == [8.46, 20.0]
    assert c['criteria']['CR3_range_rad_s'] == [1.0e-3, 10.0]
    assert c['criteria']['CR3_points'] == 401
    for rel, sha in F7_FILES.items():
        assert _sha(ROOT / rel) == sha, rel           # the card's pinned files are byte-identical
    assert {e['path']: e['sha256'] for e in c['pins']['files'].values()}.items() >= \
        F7_FILES.items()
    assert res['sha256'] == _sha(RES_YAML)


def _edit(tmp_path, path, value, name='bad.yaml'):
    d = yaml.safe_load(RES_YAML.read_text(encoding='utf-8'))
    node = d
    for k in path[:-1]:
        node = node[k]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    return p


@pytest.mark.parametrize('path,value', [
    (('target', 'delta_rho_circ'), -2.22e-3),                 # MR9: E3's value
    (('target', 'delta_rho_circ'), 2.12e-3),                  # MR9: sign flipped
    (('target', 'delta_rho_circ'), -2.12e-2),
    (('target', 'uncertainty'), 4.0e-4),
    (('target', 'locator'), ' '),
    (('calibration', 'fuel'), '233U'),                        # X6
    (('calibration', 'bracket_s'), [8.46, 25.0]),             # X6
    (('calibration', 'bracket_s'), [8.0, 20.0]),
    (('calibration', 'bracket_s'), [8.46]),
    (('calibration', 'xtol_s'), 1.0e-8),                      # X6
    (('calibration', 'rtol'), 1.0e-10),                       # X6
    (('calibration', 'mesh_M'), 2048),                        # X6
    (('calibration', 'mesh_M'), '4096'),
    (('calibration', 'range_s'), [10.0, 17.0]),
    (('mesh_M',), 2048),
    (('criteria', 'CR3_range_rad_s'), [1.0e-3, 1.0]),         # MR13: range short
    (('criteria', 'CR3_range_rad_s'), [1.0e-2, 10.0]),        # MR13
    (('criteria', 'CR3_points'), 400),                        # MR13
    (('criteria', 'CR3_rel'), 5.0e-2),
    (('criteria', 'CR2a_abs'), 1.0e-6),
    (('criteria', 'CR2b_abs'), 4.0e-4),
    (('criteria', 'CR2b_mesh_abs'), 4.0e-5),
    (('criteria', 'CR1_total_rtol'), 1.0e-11),
    (('criteria', 'VC5_rel'), 5.0e-2),
    (('criteria', 'VC8'), 1.0e-13),
    (('criteria', 'CR7_value_rel'), 1.0e-6),
    (('criteria', 'CR7_omega_rel'), 1.0e-14),
    (('pk', 'generation_time_s'), 2.5e-4),
    (('floors', 'gain_decade'), 0.02),
    (('floors', 'phase_deg'), 3.0),
    (('r0_sources', '235U', 'loss', 0, 'value'), -2.22e-3),
    (('r0_sources', '235U', 'weighted', 0, 'value'), 4.43e-3),
    (('sets', 'n_units'), 213),
    (('sets', 'm1', 'powers_MW'), [0.0, 1.0, 5.0]),
    (('sets', 'ker', 'r_T'), [0.0, 1.0]),
    (('sensitivity',), 'S6'),
    (('owner_label',), 'S9'),
    (('format',), 'msrnoise-msre-residence/2'),
    (('pk',), KeyError),                                      # missing key
    (('calibration', 'xtol_s'), KeyError),
    (('extra',), 1),                                          # unknown key
    (('target', 'extra'), 1),
    (('plant', 'variant'), 'mix0'),
])
def test_loader_refuses_any_value_other_than_the_cards(tmp_path, path, value):
    p = _edit(tmp_path, path, value)
    with pytest.raises(UsageError):
        RS.load_residence(p)


def _flip(h: str) -> str:
    return h[:-1] + ('0' if h[-1] != '0' else '1')


@pytest.mark.parametrize('name', ['compare_script', 'plant_script', 'replication_script',
                                  'pressure_script', 'config_235U', 'config_233U',
                                  'void_model_config'])
def test_loader_refuses_a_file_pin_that_differs_from_the_file(tmp_path, name):
    d = yaml.safe_load(RES_YAML.read_text(encoding='utf-8'))
    d['pins']['files'][name]['sha256'] = _flip(d['pins']['files'][name]['sha256'])
    p = tmp_path / 'pin.yaml'
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    with pytest.raises(UsageError, match='sha256'):
        RS.load_residence(p)


def test_loader_refuses_a_changed_card_prefix_and_a_plant_pin_mismatch(tmp_path):
    d = yaml.safe_load(RES_YAML.read_text(encoding='utf-8'))
    d['pins']['records']['p5c_summary']['sha256'] = '1' + d['pins']['records'][
        'p5c_summary']['sha256'][1:]
    p = tmp_path / 'a.yaml'
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    with pytest.raises(UsageError, match='must start with'):
        RS.load_residence(p)
    d = yaml.safe_load(RES_YAML.read_text(encoding='utf-8'))
    d['plant']['sha256'] = _flip(d['plant']['sha256'])
    p = tmp_path / 'b.yaml'
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    with pytest.raises(UsageError):
        RS.load_residence(p)


def test_a_changed_pinned_file_refuses_and_the_cli_exits_2(tmp_path, monkeypatch):
    """X17: a tree whose compare script differs by one byte from its F7-1 pin."""
    tree = tmp_path / 'tree'
    for e in _res()['cfg']['pins']['files'].values():
        dst = tree / e['path']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / e['path'], dst)
    RS.load_residence()                                   # the copy itself loads
    monkeypatch.setattr(RS, '_ROOT', tree)
    RS.load_residence()
    target = tree / 'scripts' / 'msre_feedback_compare.py'
    target.write_bytes(target.read_bytes() + b'\n')
    with pytest.raises(UsageError, match='byte-identical'):
        RS.load_residence()
    out = _runs(tmp_path) / 'spec.json'
    assert RS.main(['tolerance-spec', '--out', str(out)]) == 2
    assert not out.exists()


def test_cli_exits_2_on_a_changed_config_value(tmp_path):
    bad = _edit(tmp_path, ('target', 'delta_rho_circ'), -2.22e-3)
    out = _runs(tmp_path) / 'spec.json'
    assert RS.main(['tolerance-spec', '--config', str(bad), '--out', str(out)]) == 2
    assert RS.main(['calibrate', '--config', str(bad), '--cells', '16', '--output-dir',
                    str(_runs(tmp_path) / 'cal'), '--host-label', LABEL]) == 2
    assert not (_runs(tmp_path) / 'cal').exists()


def test_record_pins_are_compared(tmp_path):
    p = tmp_path / 'summary.json'
    p.write_text('{}\n', encoding='utf-8')
    with pytest.raises(UsageError, match='sha256'):
        RS.record_path(_res(), 'p5c_summary', p)
    with pytest.raises(UsageError, match='unreadable'):
        RS.record_path(_res(), 'rc_readings', tmp_path / 'absent.json')


# =============================================================================
# D14: the residence
# =============================================================================
@pytest.mark.parametrize('fuel', ['235U', '233U'])
def test_d14_at_tau_c_is_the_base_bit_for_bit(fuel):
    cfg = _cfg(fuel)
    base = MC.derived_model(cfg)
    dm, dp = RS.derived_s9(cfg, base['core_transit_s'])
    assert dp['loop_time_s'] == base['loop_time_s']           # MR1/X3: exact at tau_c
    assert dp['u_cm_s'] == base['u_cm_s']
    assert {k: v for k, v in dm.items() if k != 'residence'} == base
    assert dm['residence']['total_s'] == base['core_transit_s'] + base['loop_time_s']


@pytest.mark.parametrize('tau_p', [9.0, 12.5, 13.14895946794691, 16.92, 19.75])
def test_d14_precursor_residence_holds_the_total(tau_p):
    cfg = _cfg('235U')
    base = MC.derived_model(cfg)
    dm, dp = RS.derived_s9(cfg, tau_p)
    tau_Lp = TAU_L - (tau_p - TAU_C)
    assert dp['loop_time_s'] == tau_Lp                         # MR4
    assert dp['u_cm_s'] == L_CM/tau_p
    assert abs(tau_p + dp['loop_time_s'] - 25.19) <= 1e-12*25.19
    r = dm['residence']
    assert (r['tau_p_s'], r['tau_Lp_s'], r['u_p_cm_s']) == (tau_p, tau_Lp, L_CM/tau_p)
    assert r['tau_p_repr'] == repr(tau_p)
    # the heat side is the unmodified model (D14)
    assert dm['u_cm_s'] == base['u_cm_s'] == L_CM/TAU_C
    assert dm['loop_time_s'] == base['loop_time_s'] == TAU_L
    assert dm['salt_heat_capacity_J_per_K'] == base['salt_heat_capacity_J_per_K']
    assert (r['heat_speed_cm_s'], r['heat_loop_time_s']) == (L_CM/TAU_C, TAU_L)
    system = RS.s9_system(cfg, 32, tau_p)[0]
    assert float(system.u) == L_CM/tau_p
    assert float(system.loop_time_s) == tau_Lp
    assert float(system.return_fraction) == 1.0


# =============================================================================
# D15: calibration
# =============================================================================
@pytest.fixture(scope='module')
def cal_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('p7a2cal') / '00runs' / f'cal{SMALL}'
    assert RS.main(['calibrate', '--cells', str(SMALL), '--output-dir', str(d),
                    '--host-label', LABEL]) == 0
    return d


def test_calibration_root_is_the_measured_weighted_loss_not_the_unweighted(cal_dir):
    """MR2, MR9: the loss at tau_p*, recomputed on an S9 system built here, is
    -2.12e-3; the unweighted loss there is not."""
    man = json.loads((cal_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert man['artifacts']['calibration.json'] == _sha(cal_dir / 'calibration.json')
    cal = json.loads((cal_dir / 'calibration.json').read_text(encoding='utf-8'))
    assert cal['passed'] is True and cal['smoke'] is True and cal['mesh_M'] == SMALL
    tau = float(cal['tau_p_repr'])
    assert repr(tau) == cal['tau_p_repr']
    assert 10.0 <= tau <= 16.0
    system = _my_s9_system('235U', SMALL, tau)
    loss = _my_loss(system)
    assert abs(loss - TARGET) <= 1e-10, loss               # brentq xtol 1e-9 s: ~2e-13
    assert cal['checks']['CR-2a']['value'] == loss          # same system, same kernel
    built = RS.build_s9(_cfg('235U'), SMALL, tau)
    r0 = MC.r0_facts(built)
    assert r0['delta_rho_circ'] == loss
    unweighted = r0['beta_circ'] - float(_cfg('235U')['delayed']['beta_total'])
    assert abs(unweighted - TARGET) > 1e-4                  # MR2 would land elsewhere
    # the bracket ends are trials, both sides of the target
    ends = cal['bracket_ends']
    assert (ends['lo']['tau_p_s'], ends['hi']['tau_p_s']) == (8.46, 20.0)
    assert ends['lo']['loss'] < TARGET < ends['hi']['loss']
    assert all(t['residual'] == t['loss'] - TARGET for t in cal['trials'])
    # CR-2b at M/2 recomputed
    half = _my_loss(_my_s9_system('235U', SMALL//2, tau))
    b = cal['checks']['CR-2b']
    assert b['value_half'] == half and b['mesh_half'] == SMALL//2
    assert abs(half - TARGET) <= 4e-5 and abs(loss - half) <= 4e-6
    assert cal['target']['delta_rho_circ'] == TARGET


def test_family_fractions_take_one_family_alone():
    """D18.2, X8: each family alone on the critical system (its sigma_a),
    f_i = 1 + loss_i/beta_i, by a one-family system made here."""
    system = _my_s9_system('235U', 32, 13.0)
    sa = float(system.group_values('sigma_a')[0])
    got = RS.family_fractions(system)
    assert got['sigma_a'] == sa and len(got['families']) == 6
    for fam, row in zip(system.precursors, got['families']):
        one = dataclasses.replace(system, precursors=[dict(fam)])
        kf = MC.k_fv(one, sa)
        ks = MC.k_fv(one, sa, u=1.0e-9, open_inlet=True)
        loss = 1.0/ks - 1.0/kf
        assert (row['k_flow'], row['k_static'], row['loss']) == (kf, ks, loss)
        assert row['beta'] == float(fam['beta']) and row['decay_per_s'] == float(fam['lambda'])
        assert row['f'] == 1.0 + loss/float(fam['beta'])
        assert 0.0 < row['f'] < 1.0


def test_build_s9_static_reference_on_the_precursor_loop():
    """REV-08a08ec-02: the S9 static reference (C0, beta_circ, sigma_a) is
    built at u_p and tau_Lp, here at 64 cells and tau_p = 13 s."""
    from msrnoise import flowing
    from msrnoise.mesh import slab_1d
    tau = 13.0
    cfg = _cfg('235U')
    dm = MC.derived_model(cfg)
    medium, prec = MC.medium_and_precursors(dict(dm, u_cm_s=L_CM/tau,
                                                 loop_time_s=TAU_L - (tau - TAU_C)))
    g = cfg['geometry']
    ref = flowing.static_reference_cell_averages(
        medium, prec, L_CM, TAU_L - (tau - TAU_C), 1.0, slab_1d(L_CM, 64),
        left=g['left'], right=g['right'])
    built = RS.build_s9(cfg, 64, tau)
    st = built['static']
    assert st['sigma_a'] == float(ref['sigma_a'])
    assert st['sigma_a'] == float(built['system'].group_values('sigma_a')[0])
    C0 = np.real(np.asarray(ref['C0'])).astype(float)
    assert np.array_equal(st['C0'], C0)
    lam = np.array([p['lambda'] for p in prec])
    dx = built['system'].mesh.cell_widths
    phi0 = np.asarray(built['system'].phi0, dtype=float).reshape(-1)
    nsf = float(built['system'].group_values('nu_sigma_f')[0])
    assert MC.r0_facts(built)['beta_circ'] == float(
        np.sum(lam[:, None]*C0.reshape(len(lam), -1)*dx[None, :]))/float(np.sum(nsf*phi0*dx))


def test_load_calibration_refuses_a_failed_record_with_a_tau(cal_dir, tmp_path):
    """REV-08a08ec-04: passed false refuses even with a tau_p_repr."""
    d = _copy_cal(cal_dir, tmp_path / 'failed_tau', lambda c: c.update(passed=False))
    cal = json.loads((d / 'calibration.json').read_text(encoding='utf-8'))
    assert cal['tau_p_repr'] is not None
    with pytest.raises(UsageError, match='failed'):
        RS.load_calibration(d)
    RS.load_calibration(cal_dir)


def test_calibration_loss_moves_with_the_residence():
    """The base loss (tau_p = tau_c) is P5c's; the bracket ends straddle the target."""
    cfg = _cfg('235U')
    lo = RS.loss_of(RS.s9_system(cfg, 32, 8.46)[0])
    ref = MC.r0_facts(MC.build_flowing(cfg, 32))
    assert lo['loss'] == ref['delta_rho_circ']
    hi = RS.loss_of(RS.s9_system(cfg, 32, 20.0)[0])
    assert lo['loss'] < TARGET < hi['loss']


def _away(x: float, base: float) -> float:
    """The next double beyond x, away from base."""
    return float(np.nextafter(x, math.copysign(math.inf, x - base)))


def _with_criteria(**tols):
    """RS._criteria with tolerances replaced by values a difference of doubles
    can reach exactly (1e-7 is not a multiple of ulp(2.12e-3)): the edge of
    each <= is then testable."""
    orig = RS._criteria

    def patched(res):
        c = dict(orig(res))
        c.update(tols)
        return c
    return patched


@pytest.mark.parametrize('case', ['edges', 'CR-2a out', 'CR-2b out', 'mesh out', 'range lo',
                                  'range hi', 'range out'])
def test_calibrate_criteria_edges_are_inclusive(tmp_path, monkeypatch, case):
    """MR13 at the calibration: CR-2a, CR-2b and the [10, 16] s range judged
    with <= (stage stubbed: the brentq result and the M/2 loss; tolerances
    at the exact differences of the values)."""
    lm = TARGET + 1e-7
    lh = lm - 4e-6
    tols = dict(CR2a_abs=abs(lm - TARGET), CR2b_abs=abs(lh - TARGET),
                CR2b_mesh_abs=abs(lm - lh))
    assert tols['CR2a_abs'] <= 1e-7*(1 + 1e-9) and tols['CR2b_abs'] < 4e-5
    tau = 13.0
    if case == 'CR-2a out':
        lm = _away(lm, TARGET)
        tols['CR2b_mesh_abs'] = abs(lm - lh)
    elif case == 'CR-2b out':
        lh = _away(lh, TARGET)
        tols['CR2b_mesh_abs'] = abs(lm - lh)
    elif case == 'mesh out':
        tols['CR2b_mesh_abs'] = float(np.nextafter(tols['CR2b_mesh_abs'], 0.0))
    elif case == 'range lo':
        tau = 10.0
    elif case == 'range hi':
        tau = 16.0
    elif case == 'range out':
        tau = float(np.nextafter(16.0, 20.0))

    def fake_cal(cfg, *, n, target, bracket, xtol, rtol):
        assert target == TARGET and list(bracket) == [8.46, 20.0]
        assert (xtol, rtol) == (1e-9, 1e-12)
        r = dict(tau_p_s=tau, loss=lm, residual=lm - target)
        return dict(trials=[r], bracket_ends=dict(lo=r, hi=r), converged=True, root=tau,
                    iterations=1, function_calls=1, flag='converged', at_root=r)
    monkeypatch.setattr(RS, 'calibrate', fake_cal)
    monkeypatch.setattr(RS, 's9_system', lambda cfg, n, t: (None,))
    monkeypatch.setattr(RS, 'loss_of', lambda s: dict(loss=lh))
    monkeypatch.setattr(RS, '_criteria', _with_criteria(**tols))
    out = _runs(tmp_path) / 'cal'
    code = RS.main(['calibrate', '--cells', '16', '--output-dir', str(out),
                    '--host-label', LABEL])
    cal = json.loads((out / 'calibration.json').read_text(encoding='utf-8'))
    ok = case in ('edges', 'range lo', 'range hi')
    assert code == (0 if ok else 1)
    assert cal['passed'] is ok
    assert (cal['tau_p_repr'] == repr(tau)) if ok else cal['tau_p_repr'] is None
    assert cal['checks']['CR-2a']['value'] == lm and cal['checks']['CR-2b']['value_half'] == lh


# =============================================================================
# the calibration record as run input (X15, X16)
# =============================================================================
def _copy_cal(src: Path, dst: Path, edit=None, keep_manifest=False) -> Path:
    shutil.copytree(src, dst)
    if edit is not None:
        cal = json.loads((dst / 'calibration.json').read_text(encoding='utf-8'))
        edit(cal)
        raw = (json.dumps(cal, indent=1, sort_keys=True) + '\n').encode()
        (dst / 'calibration.json').write_bytes(raw)
        if not keep_manifest:
            man = json.loads((dst / 'manifest.json').read_text(encoding='utf-8'))
            man['artifacts']['calibration.json'] = hashlib.sha256(raw).hexdigest()
            (dst / 'manifest.json').write_text(json.dumps(man), encoding='utf-8')
    return dst


def test_run_refuses_unsuitable_calibrations(cal_dir, tmp_path, monkeypatch):
    runs = _runs(tmp_path)
    argv = ['run', '--only', 'sys__235U__N16', '--host-label', LABEL]
    reached = []

    def no_run():                       # every refusal comes before the inputs of a run
        reached.append(True)
        raise RuntimeError('run reached its inputs')
    monkeypatch.setattr(RS, 'rc_inputs', no_run)
    # X15: a smoke calibration at the mesh of record
    assert RS.main(argv + ['--calibration', str(cal_dir), '--output-dir',
                           str(runs / 'a')]) == 2
    s4096 = _copy_cal(cal_dir, tmp_path / 'smoke4096', lambda c: c.update(mesh_M=4096))
    assert RS.main(argv + ['--calibration', str(s4096), '--output-dir',
                           str(runs / 'g')]) == 2
    # X15: calibration.json differing from its manifest
    t = _copy_cal(cal_dir, tmp_path / 'tampered', lambda c: c.update(host_label='x'),
                  keep_manifest=True)
    assert RS.main(argv + ['--cells', '16', '--calibration', str(t), '--output-dir',
                           str(runs / 'b')]) == 2
    # a failed calibration (no tau_p*)
    f = _copy_cal(cal_dir, tmp_path / 'failed',
                  lambda c: c.update(passed=False, tau_p_repr=None, tau_p_s=None))
    assert RS.main(argv + ['--cells', '16', '--calibration', str(f), '--output-dir',
                           str(runs / 'c')]) == 2
    # tau_p_repr not an exact float repr
    r = _copy_cal(cal_dir, tmp_path / 'repr',
                  lambda c: c.update(tau_p_repr=c['tau_p_repr'] + '0'))
    assert RS.main(argv + ['--cells', '16', '--calibration', str(r), '--output-dir',
                           str(runs / 'd')]) == 2
    # X16: --base takes no calibration; run needs one of them
    assert RS.main(argv + ['--cells', '16', '--base', '--calibration', str(cal_dir),
                           '--output-dir', str(runs / 'e')]) == 2
    assert RS.main(argv + ['--cells', '16', '--output-dir', str(runs / 'f')]) == 2
    assert not any((runs / x).exists() for x in 'abcdefg')
    assert not reached


def test_of_record_never_for_a_smoke_or_base_run():
    """X16: of_record (P5's rule)."""
    owl = [dict(chunk=None)]
    assert RS._of_record(False, False, False, owl, None, None)[0] is True
    assert RS._of_record(False, True, False, owl, None, None)[0] is False
    assert RS._of_record(True, False, False, owl, None, None)[0] is False
    assert RS._of_record(False, False, True, owl, None, None)[0] is False
    farmed = [dict(chunk='0/3')]
    assert RS._of_record(False, False, False, farmed, None, None)[0] is False


# =============================================================================
# CR-0c: the option at the base, against the reference scripts' functions
# =============================================================================
def _ids(n):
    return dict(sys=f'sys__235U__N{n}', m1=f'm1__235U__P8__rT0p5__N{n}',
                p1=f'p1__235U__P8__N{n}', ker=f'ker__P5__rT0p5__N{n}',
                sys233=f'sys__233U__N{n}')


def _few(grid, k=6):
    omega, base = grid
    idx = np.unique(np.linspace(0, omega.size - 1, k).round().astype(int))
    return omega[idx].copy(), base[idx].copy()


def _s9_state(n, tau_p, keys=('sys', 'm1', 'p1', 'ker', 'sys233')):
    plan = _plan(n)
    ids = _ids(n)
    units = {k: plan[ids[k]] for k in keys}
    st = RS.prepare_s9(list(units.values()), _cfgs(), M=n, smoke=True, tau_p=tau_p,
                       plant=_plant(), residence=_res(), rc=_rcin(), calibration_pin={})
    for k in ('m1', 'p1'):
        if k in units:
            st['grids'][ids[k]] = _few(st['grids'][ids[k]])
    if 'ker' in units:          # six RC frequencies (the whole grid: the CLI opt in)
        f = np.asarray(st['rc_f_hz'], dtype=float)
        f = f[np.unique(np.linspace(0, f.size - 1, 6).round().astype(int))]
        st['rc_f_hz'] = list(f)
        st['grids'][ids['ker']] = (2.0*math.pi*f, np.ones(f.size, dtype=bool))
    return units, st


def _load_rc_ref():
    name = 'msre_void_replication_p7a2_ref'
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / 'scripts' / 'msre_void_replication.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


def _assert_bitwise(ours: dict, ref: dict, what: str):
    missing = sorted(set(ref) - set(ours))
    assert not missing, f'{what}: keys missing {missing}'
    for k, v in ref.items():
        a, b = np.asarray(ours[k]), np.asarray(v)
        assert a.dtype == b.dtype and a.shape == b.shape, (what, k)
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc'), (what, k)


@pytest.mark.parametrize('n', [64, 128])
def test_cr0c_base_arrays_equal_the_reference_scripts(n):
    cfgs = _cfgs()
    tc = float(_cfg('235U')['flow']['core_transit_s'])
    units, st = _s9_state(n, tc, keys=('sys', 'm1', 'p1', 'ker'))
    ids = _ids(n)
    ours = dict(sys=RS.run_sys_s9(units['sys'], st)[0],
                m1=RS.run_ker_s9(units['m1'], st)[0], p1=RS.run_ker_s9(units['p1'], st)[0],
                ker=RS.run_ker_s9(units['ker'], st)[0])
    # P5c
    cplan = {u.run_id: u for u in MC.plan(cfgs, _curves(), n)}
    cu = [cplan[ids['sys']], cplan[ids['m1']]]
    cst = MC.prepare(cu, cfgs, M=n, smoke=True)
    cst['grids'][ids['m1']] = st['grids'][ids['m1']]
    _assert_bitwise(ours['sys'], MC.run_sys(cplan[ids['sys']], cst)[0], 'sys')
    _assert_bitwise(ours['m1'], MC.run_ker(cplan[ids['m1']], cst)[0], 'm1')
    # P6c
    pplan = {u.run_id: u for u in MP.plan_plant(cfgs, _curves(), n)}
    pst = MP.prepare_plant([pplan[ids['p1']]], cfgs, M=n, smoke=True, plant=_plant())
    pst['grids'][ids['p1']] = st['grids'][ids['p1']]
    _assert_bitwise(ours['p1'], MP.run_ker_plant(pplan[ids['p1']], pst)[0], 'p1')
    # RC (its own prepare of model_command and _rc_execute)
    R = _load_rc_ref()
    model = R.load_model(R.DEFAULT_MODEL)
    grid = R.rc_grid(R.load_digitized(model['cfg']['digitized']['directory']))
    RMC = R._p5c()
    built = RMC.build_flowing(_cfg('235U'), n)
    sa = float(built['system'].group_values('sigma_a')[0])
    key = (R.RC_FUEL, n, None)
    R._rc_init(dict(systems={key: built},
                    rho={key: RMC.rho_absorption(built['system'], RMC.DELTA_REL*sa)['rho_A']},
                    f_hz=st['rc_f_hz']))
    u = next(x for x in R.rc_plan(n) if x['id'] == ids['ker'])
    res = R._rc_execute(u)
    assert res['status'] == 'ok', res.get('error')
    _assert_bitwise(ours['ker'], res['arrays'], 'ker')
    # the S9 records at the base: tau_p = tau_c, CR-1 holds
    for k in ('m1', 'p1', 'ker'):
        a = ours[k]
        assert bool(a['CR1_pass'])
        assert float(a['system_u_cm_s']) == L_CM/TAU_C
        assert float(a['system_loop_time_s']) == TAU_L


def test_cr0c_run_base_end_to_end_equals_the_compare_script(tmp_path):
    """X16 and the --base path: tau_p = tau_c, never of record."""
    runs = _runs(tmp_path)
    rid = 'sys__235U__N16'
    assert RS.main(['run', '--base', '--cells', '16', '--only', rid, '--output-dir',
                    str(runs / 'base'), '--host-label', LABEL]) == 0
    assert MC.main(['run', '--cells', '16', '--only', rid, '--output-dir',
                    str(runs / 'p5c'), '--host-label', LABEL]) == 0
    with np.load(runs / 'base' / rid / 'result.npz') as z:
        ours = {k: z[k] for k in z.files}
    with np.load(runs / 'p5c' / rid / 'result.npz') as z:
        ref = {k: z[k] for k in z.files}
    _assert_bitwise(ours, ref, rid)
    meta = json.loads((runs / 'base' / rid / 'manifest.json').read_text(encoding='utf-8'))
    assert meta['base'] is True and meta['smoke'] is True
    assert meta['tau_p_repr'] == repr(8.46)
    assert meta['pins']['calibration']['kind'] == 'base'
    drv = [json.loads(p.read_text(encoding='utf-8'))
           for p in (runs / 'base').glob('driver-*.json')]
    assert len(drv) == 1 and drv[0]['base'] is True and drv[0]['exit_code'] == 0


@pytest.mark.skipif(os.environ.get(CLI_ENV) != '1', reason=f'opt in: {CLI_ENV}=1')
@pytest.mark.parametrize('n', [64, 128])
def test_cr0c_cli_whole_grids(tmp_path, n):
    """CR-0c end to end: ``run --base`` of the four units against the compare,
    plant and replication scripts' runs, every array bit for bit."""
    runs = _runs(tmp_path)
    ids = _ids(n)
    for k in ('sys', 'm1', 'p1', 'ker'):
        assert RS.main(['run', '--base', '--cells', str(n), '--only', ids[k], '--output-dir',
                        str(runs / f'b_{k}'), '--host-label', LABEL]) == 0
    for k in ('sys', 'm1'):
        assert MC.main(['run', '--cells', str(n), '--only', ids[k], '--output-dir',
                        str(runs / f'c_{k}'), '--host-label', LABEL]) == 0
    assert MP.main(['run', '--plant', str(ROOT / 'configs/feedback/msre_plant.yaml'),
                    '--cells', str(n), '--only', ids['p1'], '--output-dir',
                    str(runs / 'c_p1'), '--host-label', LABEL]) == 0
    R = _load_rc_ref()
    assert R.main(['model', '--cells', str(n), '--output-dir', str(runs / 'c_ker'),
                   '--host-label', LABEL]) in (0, 1)
    for k in ('sys', 'm1', 'p1', 'ker'):
        with np.load(runs / f'b_{k}' / ids[k] / 'result.npz') as z:
            ours = {x: z[x] for x in z.files}
        with np.load(runs / f'c_{k}' / ids[k] / 'result.npz') as z:
            ref = {x: z[x] for x in z.files}
        _assert_bitwise(ours, ref, ids[k])


# =============================================================================
# CR-1: the S9 kernel units against a heat side built here
# =============================================================================
def test_cr1_heat_side_is_p5c_and_the_kernel_rides_the_s9_precursors():
    """X1, X2, MR4, X5: S9 at tau_p = 13 s, 64 cells."""
    from msrnoise import feedback
    n, tau = 64, 13.0
    units, st = _s9_state(n, tau, keys=('m1', 'p1', 'ker', 'sys233'))
    ids = _ids(n)
    cfg = _cfg('235U')
    dm0 = MC.derived_model(cfg)
    base_sys = MC.build_flowing(cfg, n)['system']
    my_sys = _my_s9_system('235U', n, tau)
    sa = float(my_sys.group_values('sigma_a')[0])
    rho = MC.rho_absorption(my_sys, MC.DELTA_REL*sa)['rho_A']
    chans = MC.channels(dm0, 'primary')
    tau_Lp = TAU_L - (tau - TAU_C)
    for k, th0 in (('m1', MC.thermal_model(dm0, 8.0, 0.5)),
                   ('p1', MP.thermal_model_plant(dm0, 8.0, _plant()['plants']['primary'])),
                   ('ker', MC.thermal_model(dm0, 5.0, 0.5))):
        a, rec = RS.run_ker_s9(units[k], st)
        fb0 = feedback.FeedbackModel(th0, chans)
        sf = feedback._setup(base_sys, fb0)
        tres = feedback.thermal_omega_res(base_sys, fb0)
        assert float(a['cr1_Wc']) == float(sf['Wc']), k
        assert np.array_equal(a['cr1_flow_rate'], np.asarray(sf['rates']['flow'], dtype=float))
        assert float(a['cr1_tau_L']) == float(sf['tau_L']) == TAU_L
        assert float(a['cr1_omega_T']) == float(tres['omega_T_rad_s'])
        assert float(a['system_u_cm_s']) == L_CM/tau
        assert float(a['system_loop_time_s']) == tau_Lp
        assert bool(a['CR1_pass']) and rec['CR1']['passed']
        # the kernel on an S9 system and heat side built here, bit for bit
        th9 = dataclasses.replace(th0, heat_speed_cm_s=L_CM/TAU_C, heat_loop_time_s=TAU_L)
        omega = np.asarray(a['omega'])
        r = feedback.kernel(my_sys, feedback.FeedbackModel(th9, chans), [MC.absorption_input()],
                            [MC.detector()], omega)
        assert np.array_equal(a['K_rho'], r['power'][:, 0]/rho), k
        assert float(r['record']['derived']['Wc_W_per_K']) == float(sf['Wc'])
        # and it differs from the base system's
        rb = feedback.kernel(base_sys, fb0, [MC.absorption_input()], [MC.detector()], omega)
        assert np.max(np.abs(rb['power'][:, 0] - r['power'][:, 0])) > \
            1e-3*np.max(np.abs(rb['power'][:, 0]))
    # X5: 233U rides the same tau_p (the 235U calibration)
    a233, _ = RS.run_sys_s9(units['sys233'], st)
    cfg3 = _cfg('233U')
    assert float(a233['tau_p_s']) == tau
    assert float(a233['system_u_cm_s']) == float(cfg3['geometry']['length_cm'])/tau
    assert float(a233['system_loop_time_s']) == float(cfg3['flow']['loop_time_s']) - (
        tau - float(cfg3['flow']['core_transit_s']))


def test_cr1_pass_judges_each_item_and_the_total_edge_inclusive():
    """MR13 at CR-1: |tau_p + tau_Lp - total| <= rtol x total."""
    a = dict(cr1_Wc=1.0, cr1_Wc_base=1.0, cr1_flow_rate=np.array([2.0]),
             cr1_flow_rate_base=np.array([2.0]), cr1_tau_L=16.73, cr1_tau_L_base=16.73,
             cr1_r_T=0.5, cr1_r_T_base=0.5, cr1_omega_T=np.nan, cr1_omega_T_base=np.nan,
             system_u_cm_s=3.0, u_p_cm_s=3.0, system_loop_time_s=0.5, tau_Lp_s=0.5,
             tau_p_s=1.0)
    assert RS.cr1_pass(a, 1.0, 0.5) == (True, [])          # |1.5 - 1| == 0.5 x 1
    assert RS.cr1_pass(a, 1.0, float(np.nextafter(0.5, 0.0)))[0] is False
    for k, v in (('cr1_Wc', 1.0 + 2**-52), ('cr1_flow_rate', np.array([2.0, 2.0])),
                 ('cr1_tau_L', 16.73 + 1e-12), ('cr1_omega_T', 1.0),
                 ('system_u_cm_s', 3.0000000000000004),
                 ('system_loop_time_s', 0.5000000000000001)):
        b = dict(a, **{k: v})
        assert RS.cr1_pass(b, 1.0, 0.5)[0] is False, k


# =============================================================================
# D16: the PK reduction
# =============================================================================
@pytest.mark.parametrize('tau', [8.46, 13.14895946794691])
def test_d16_family_response_equals_the_quadrature(tau):
    """MR10: the loop at 25.19 s - tau, importance sin(pi x/L), f = R(0)."""
    dm = MC.derived_model(_cfg('235U'))
    tl = TOTAL - tau
    omegas = (0.0, 1.0e-3, 0.03, 0.25, 1.0, 10.0)
    for lam in dm['decay_constants_per_s']:
        got = RS.pk_family(lam, np.array(omegas), L=L_CM, tau=tau, tau_loop=tl)
        for w, g in zip(omegas, got):
            ref = _R_quad(lam, w, L=L_CM, tau=tau, tau_loop=tl)
            assert abs(g - ref) <= 1e-10*abs(ref), (lam, w)
    # the closed form written here agrees too (it builds the summary's fixture)
    for lam in dm['decay_constants_per_s'][::2]:
        for w in (1.0e-3, 0.3, 10.0):
            ref = _R_quad(lam, w, L=L_CM, tau=tau, tau_loop=tl)
            assert abs(complex(_pk_closed(lam, w, L=L_CM, tau=tau, tau_loop=tl)) - ref) <= \
                1e-10*abs(ref)


def test_d16_transfer_holds_the_total_and_uses_f_at_zero():
    dm = MC.derived_model(_cfg('235U'))
    w = np.geomspace(1.0e-3, 10.0, 41)
    kw = dict(beta=dm['beta'], lam=dm['decay_constants_per_s'], Lambda=LAMBDA_235, L=L_CM,
              tau_c=TAU_C, tau_L=TAU_L)
    for tau in (TAU_C, 13.14895946794691, 19.0):
        p = RS.pk_transfer(w, tau=tau, **kw)
        assert p['tau_loop'] == TAU_L - (tau - TAU_C)
        f = [_R_quad(x, 0.0, L=L_CM, tau=tau, tau_loop=TOTAL - tau)
             for x in dm['decay_constants_per_s']]
        assert np.allclose(p['f'], np.real(f), rtol=1e-10, atol=0.0)
        assert all(abs(x.imag) <= 1e-14 for x in f)
        G = _my_G(w, beta=dm['beta'], lam=dm['decay_constants_per_s'], Lambda=LAMBDA_235,
                  L=L_CM, tau=tau, total=TOTAL)
        assert np.max(np.abs(p['G'] - G)/np.abs(G)) <= 1e-10
        assert p['beta_circ_pk'] == pytest.approx(float(np.sum(np.asarray(dm['beta'])*p['f'])),
                                                  rel=1e-15)
    # S9 lowers |G| at low frequency by a factor recorded by the planner probe
    g9 = RS.pk_transfer(w, tau=13.14895946794691, **kw)['G']
    g0 = RS.pk_transfer(w, tau=TAU_C, **kw)['G']
    r = np.abs(g9/g0)
    assert 0.55 < r.min() < 0.65 and 0.85 < r.max() < 0.9


# =============================================================================
# D18 reading code on synthetic inputs
# =============================================================================
FLOORS = dict(gain_decade=0.015, phase_deg=2.0, omega_decade=0.01, period_decade=0.015)


def test_change_rows_floor_edges_inclusive_and_the_phase_wrapped():
    """X10, X11."""
    g = ('gain_band', 'k@B1/unambiguous')
    p = ('phase_band', 'k@B2/unambiguous')
    o = ('omega_pk', 'model')
    t = ('T_pk', 'model')
    A = {g: 0.015, p: 179.0, o: 0.01, t: 0.0, ('dip_ratio', 'model'): None}
    B = {g: 0.0, p: -179.0, o: 0.0, t: 0.015, ('dip_ratio', 'model'): 0.1}
    rows = {(r['kind'], r['key']): r for r in RS.change_rows(A, B, FLOORS)}
    assert rows[g]['change'] == 0.015 and rows[g]['phrase'] == RS.PHRASE_BELOW
    assert rows[p]['change'] == -2.0 and rows[p]['phrase'] == RS.PHRASE_BELOW
    assert rows[p]['unit'] == 'deg'
    assert rows[o]['phrase'] == RS.PHRASE_BELOW and rows[o]['floor'] == 0.01
    assert rows[t]['change'] == -0.015 and rows[t]['phrase'] == RS.PHRASE_BELOW
    assert rows[('dip_ratio', 'model')]['phrase'] == RS.NOT_FORMED
    A2 = {g: float(np.nextafter(0.015, 1.0)), p: 178.0 - 2**-40}
    B2 = {g: 0.0, p: -180.0}
    rows = {(r['kind'], r['key']): r for r in RS.change_rows(A2, B2, FLOORS)}
    assert rows[g]['phrase'] == RS.PHRASE_ABOVE
    assert rows[p]['phrase'] == RS.PHRASE_ABOVE and abs(rows[p]['change']) < 3.0


def test_shares_and_their_sum():
    """X13: not formed for g0 <= 1; s_b = log(b)/log(g0); the shares sum to 1."""
    for g0 in (1.0, 0.9):
        assert RS.shares(g0, 1.5, 1.2)['status'] == RS.NOT_FORMED
    assert RS.shares(None, 1.5, 1.2)['status'] == RS.NOT_FORMED
    s = RS.shares(2.0, 1.5, 1.2)
    lg = math.log(2.0)
    assert s['s_beta'] == pytest.approx(math.log(2.0/1.5)/lg, rel=1e-15)
    assert s['s_b'] == pytest.approx(math.log(1.2)/lg, rel=1e-15)
    assert s['rho'] == pytest.approx(1.25, rel=1e-15)
    assert s['s_rho'] == pytest.approx(math.log(1.25)/lg, rel=1e-15)
    assert s['s_beta'] + s['s_b'] + s['s_rho'] == pytest.approx(1.0, abs=1e-15)
    assert 'status' not in RS.shares(float(np.nextafter(1.0, 2.0)), 1.0, 1.0)


def _curve(key, entries):
    return dict(quantity='gain', key=key, extrema=[],
                entries=[dict(x=x, value=v, ambiguous=a) for x, v, a in entries])


def test_b_fig13_uses_unambiguous_nodes_and_unflagged_points_only():
    """X12."""
    th = _curve('e2_fig13/gain/theory', [(0.01, 2.0, False), (0.02, 8.0, False),
                                         (0.1, 4.0, True), (1.0, 8.0, False)])
    pts = _curve('e2_fig13/gain/cabs', [(0.012, 1.0, True), (0.0141421356237, 1.0, False),
                                        (0.05, 1.0, False), (0.5, 2.0, False)])
    out = RS.b_fig13([th, pts])
    rows = out['points_b']
    assert [r['omega'] for r in rows] == [0.0141421356237, 0.05, 0.5]
    ok = [r for r in rows if 'b' in r]
    assert len(ok) == 1
    assert ok[0]['b'] == pytest.approx(10**(math.log10(2.0) + (math.log10(0.0141421356237)
                                                                - math.log10(0.01))
                                            / (math.log10(0.02) - math.log10(0.01))
                                            * (math.log10(8.0) - math.log10(2.0))), rel=1e-12)
    assert all(r['status'] == 'unavailable' for r in rows if 'b' not in r)
    assert out['bands']['B1'] == dict(n=1, b_med=pytest.approx(ok[0]['b'], rel=1e-15))
    assert out['bands']['B2']['n'] == 0 and out['bands']['B2']['b_med'] is None


def test_b_fig3a_over_the_unflagged_symbols():
    """X12 on the digitized TM-2318 Fig. 3a."""
    R = RS._replication()
    rcin = _rcin()
    out = RS.b_fig3a(rcin)
    panel = rcin['dig']['tm2318_fig03a']['doc']['panels'][0]
    exp = next(ps for ps in panel['point_sets'] if ps['id'] == 'experimental')
    clean = [p for p in exp['points'] if not p['ambiguous']]
    assert len(clean) < len(exp['points'])
    assert [r['f_cps'] for r in out['points_b']] == [float(p['x_value']) for p in clean]
    f1 = 0.025
    assert out['fundamental']['f_cps'] == f1
    y = R._interp_log(clean, f1)
    assert out['fundamental']['symbols'] == 10.0**y


def test_ref_id_is_the_4096_id():
    """X9: change rows against P5c's and P6c's ids at 4096, never M/2."""
    assert RS._ref_id('m1__235U__P5__rT0p5__N16', 16) == 'm1__235U__P5__rT0p5__N4096'
    assert RS._ref_id('p1__235U__P8__N4096', 4096) == 'p1__235U__P8__N4096'
    assert RS._ref_id('m1__235U__P5__rT0p5__N8', 16) == 'm1__235U__P5__rT0p5__N8'


def test_readings_glue_v6_exclusions_at_zero_power_only(monkeypatch):
    """X14: run_readings gets the v6 exclusions of its (fuel, n) at P = 0, none at P > 0."""
    calls = {}

    def fake_run(a, curves, e3, *, fuel, power, static, excluded):
        calls[a['id']] = dict(fuel=fuel, power=power, static=static, excluded=set(excluded))
        return a['id']

    def fake_r4(a, power, curves):
        calls[a['id']] = dict(power=power, r4=True)
        return a['id']
    monkeypatch.setattr(RS, 'run_readings', fake_run)
    monkeypatch.setattr(RS, 'r4_readings', fake_r4)

    def unit(rid, kind, series, n, P, grid='G1', fuel='235U'):
        return rid, dict(meta=dict(unit=dict(kind=kind, series=series, fuel=fuel, n=n,
                                             power_MW=P, grid=grid)), arrays=dict(id=rid))
    runs = dict([
        ('v6__235U__N16', dict(meta=dict(unit=dict(kind='v6', fuel='235U', n=16)),
                               arrays=dict(omega=np.array([1e-3, 2e-3, 0.5]),
                                           excluded=np.array([True, True, False])))),
        unit('m1__235U__P0__N16', 'ker', 'm1', 16, 0.0),
        unit('m1__235U__P5__rT0__N16', 'ker', 'm1', 16, 5.0),
        unit('m1__235U__P0__N8', 'ker', 'm1', 8, 0.0),
        unit('m1__233U__P0__N16', 'ker', 'm1', 16, 0.0, fuel='233U'),
        unit('m2__235U__P10__rT0__N16', 'ker', 'm2', 16, 10.0, grid='G2'),
        unit('p1__235U__P8__N16', 'ker', 'p1', 16, 8.0),
        unit('sys__235U__N16', 'sys', 'sys', 16, None),
    ])
    out = RS.readings_glue(runs, {'235U': [], '233U': []}, {'235U': [], '233U': []},
                           ('m1', 'm2'))
    assert set(out) == {'m1__235U__P0__N16', 'm1__235U__P5__rT0__N16', 'm1__235U__P0__N8',
                        'm1__233U__P0__N16', 'm2__235U__P10__rT0__N16'}
    assert calls['m1__235U__P0__N16']['excluded'] == {1e-3, 2e-3}
    assert calls['m1__235U__P0__N16']['static'] is False
    assert calls['m1__235U__P5__rT0__N16']['excluded'] == set()
    assert calls['m1__235U__P0__N8']['excluded'] == set()
    assert calls['m1__233U__P0__N16']['excluded'] == set()
    assert calls['m2__235U__P10__rT0__N16'] == dict(power=10.0, r4=True)


def test_tolerance_spec_rules(tmp_path):
    out = _runs(tmp_path) / 'spec.json'
    assert RS.main(['tolerance-spec', '--out', str(out)]) == 0
    spec = json.loads(out.read_text(encoding='utf-8'))
    assert spec['default'] == 'equal'
    k = spec['keys']
    assert k['omega'] == {'rel': 1e-15}
    for name in ('K_rho', 'K', 'power', 'delta_rho_circ', 'k_flow', 'cr1_Wc', 'fam_f'):
        assert k[name] == {'rel': 1e-7}, name
    for name in ('is_base', 'CR1_pass', 'tau_p_s', 'system_loop_time_s', 'f_hz'):
        assert k[name] == 'equal', name
    assert RS.main(['tolerance-spec', '--out', str(out)]) == 2        # fresh files only


# =============================================================================
# summary on records (gitignored 00runs/; skip when absent, fail under the opt in)
# =============================================================================
def _records_root() -> Path | None:
    cands = []
    if os.environ.get(RUNS_ENV):
        cands.append(Path(os.environ[RUNS_ENV]))
    cands.append(ROOT / '00runs')
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            main = (common if common.is_absolute() else ROOT / common).resolve().parent
            cands.append(main / '00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / P5C_SUMMARY) and readable_dir(c / P5C_RUN) and \
                readable_dir(c / RC_RUN) and readable_dir(c / P6C_RUN) and \
                readable_file(c / PRESSURE) and readable_file(c / RC_READINGS) and \
                readable_file(c / P6C_SUMMARY):
            return c
    return None


def _need_records() -> Path:
    root = _records_root()
    if root is None:
        if os.environ.get(RECORDS_ENV) == '1':
            pytest.fail(f'{RECORDS_ENV}=1 and the P5c, P6c, RC or pressure records are absent')
        pytest.skip('P5c, P6c, RC and pressure records absent (gitignored 00runs/)')
    return root


def _npz(p) -> dict:
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _write_unit(d: Path, template: dict, u, arrays: dict) -> None:
    (d / u.run_id).mkdir(parents=True)
    np.savez(d / u.run_id / 'result.npz', **arrays)
    meta = copy.deepcopy(template)
    meta['run_id'] = u.run_id
    meta['unit'] = json.loads(json.dumps({k: getattr(u, k) for k in u.__dataclass_fields__}))
    meta['npz_keys'] = sorted(arrays)
    (d / u.run_id / 'manifest.json').write_text(json.dumps(meta, indent=1, sort_keys=True),
                                                encoding='utf-8')


def _pk_ratio(fuel: str, omega, tau_p: float) -> np.ndarray:
    dm = MC.derived_model(_cfg(fuel))
    Lam = LAMBDA_235 if fuel == '235U' else float(dm['generation_time_s'])
    kw = dict(beta=dm['beta'], lam=dm['decay_constants_per_s'], Lambda=Lam,
              L=dm['length_cm'], total=dm['core_transit_s'] + dm['loop_time_s'])
    return _my_G(omega, tau=tau_p, **kw)/_my_G(omega, tau=dm['core_transit_s'], **kw)


def _summary_argv(root: Path, runs, cal: Path, out: Path) -> list:
    argv = ['summary', '--runs', *[str(r) for r in runs], '--calibration', str(cal),
            '--p5c-run', str(root / P5C_RUN), '--rc-run', str(root / RC_RUN),
            '--p5c-summary', str(root / P5C_SUMMARY), '--p6c-summary', str(root / P6C_SUMMARY),
            '--rc-readings', str(root / RC_READINGS),
            '--pressure-readings', str(root / PRESSURE), '--output-dir', str(out)]
    return argv


def _shift_base(a: dict, shifts: dict) -> np.ndarray:
    """The unit's omega with base point k (index among the base points) moved
    by n ulp (sign: direction)."""
    w = a['omega'].copy()
    idx = np.flatnonzero(a['is_base'])
    for k, n in shifts.items():
        x = w[idx[k]]
        for _ in range(abs(n)):
            x = np.nextafter(x, math.copysign(math.inf, n))
        w[idx[k]] = x
    return w


@pytest.fixture(scope='module')
def summary_sets(tmp_path_factory, cal_dir):
    """Set 1: the real 16-cell S9 sys units, plus units built from the
    records (m1 P0 = P5c's K_rho x D16's ratio at tau_p*; m1 P8 rT0p5 = P5c's;
    p1 P8 = P6c's; ker = RC's 4096 units at M, its 2048 units at M/2; v6 =
    P5c's with RC's V-C6 arrays). Set 2: the same with the CR-2a, CR-2b and
    V-C3 values at their edges, K_rho of m1 P0 off by 5 % at 1e-3 rad/s,
    K_rho of the ker units at M scaled by 1.25, and 0.3 Hz refused in the v6
    unit's rc_ arrays."""
    root = _need_records()
    assert _sha(root / P5C_SUMMARY) == P5C_SUMMARY_SHA
    base = tmp_path_factory.mktemp('p7a2sum') / '00runs'
    M = SUMMARY_CELLS
    real = base / 'real'
    assert RS.main(['run', '--calibration', str(cal_dir), '--cells', str(M), '--only',
                    'sys__*', '--output-dir', str(real), '--host-label', LABEL]) == 0
    template = json.loads((real / f'sys__235U__N{M}' / 'manifest.json').read_text(
        encoding='utf-8'))
    tau = float(json.loads((cal_dir / 'calibration.json').read_text(
        encoding='utf-8'))['tau_p_repr'])
    plan = _plan(M)
    fab = base / 'fab'
    p5c, p6c, rc = root / P5C_RUN, root / P6C_RUN, root / RC_RUN
    base_w = {}
    for fuel in ('235U', '233U'):
        a = _npz(p5c / f'm1__{fuel}__P0__N4096' / 'result.npz')
        a['K_rho'] = a['K_rho']*_pk_ratio(fuel, a['omega'], tau)
        base_w[fuel] = a['omega'][a['is_base']].copy()
        if fuel == '235U':                  # P7b ruling: 1 and 2 ulp off the P5c grid
            a['omega'] = _shift_base(a, {250: 1, 350: -2})
        _write_unit(fab, template, plan[f'm1__{fuel}__P0__N{M}'], a)
    _write_unit(fab, template, plan[f'm1__235U__P8__rT0p5__N{M}'],
                _npz(p5c / 'm1__235U__P8__rT0p5__N4096' / 'result.npz'))
    _write_unit(fab, template, plan[f'p1__235U__P8__N{M}'],
                _npz(p6c / 'p1__235U__P8__N4096' / 'result.npz'))
    for src, n in (('N4096', M), ('N2048', M//2)):
        for tag in ('P0', 'P5__rT0', 'P5__rT0p5', 'P5__rT1'):
            _write_unit(fab, template, plan[f'ker__{tag}__N{n}'],
                        _npz(rc / f'ker__{tag}__{src}' / 'result.npz'))
    v6 = _npz(p5c / 'v6__235U__N4096' / 'result.npz')
    r6 = _npz(rc / 'v6__N4096' / 'result.npz')
    v6.update(rc_f_hz=r6['f_hz'], rc_omega=r6['omega'], rc_rel_err=r6['rel_err'],
              rc_ref_max=r6['ref_max'], rc_refused=r6['refused'], rc_judged=r6['judged'],
              rc_VC6_failed=r6['VC6_failed'], rc_VC6_excluded=r6['VC6_excluded'],
              rc_unavailable=r6['unavailable'], rc_VC6_pass=r6['VC6_pass'])
    _write_unit(fab, template, plan[f'v6__235U__N{M}'], v6)
    out1 = base / 'sum1'
    code1 = RS.main(_summary_argv(root, [real, fab], cal_dir, out1))
    # set 2: the edges
    real2, fab2 = base / 'real2', base / 'fab2'
    shutil.copytree(real, real2)
    shutil.copytree(fab, fab2)
    dM = TARGET + 1e-7
    dH = dM - 4e-6
    tols = dict(CR2a_abs=abs(dM - TARGET), CR2b_abs=abs(dH - TARGET),
                CR2b_mesh_abs=abs(dM - dH))
    for rid, d in ((f'sys__235U__N{M}', dM), (f'sys__235U__N{M//2}', dH)):
        a = _npz(real2 / rid / 'result.npz')
        a['delta_rho_circ'] = np.asarray(d)
        a['rho_A_rel_diff'] = np.asarray(1.0e-6)
        np.savez(real2 / rid / 'result.npz', **a)
    for tag in ('P0', 'P5__rT0', 'P5__rT0p5', 'P5__rT1'):     # V_M1 no longer RC's
        rid = f'ker__{tag}__N{M}'
        a = _npz(fab2 / rid / 'result.npz')
        a['K_rho'] = a['K_rho']*1.25
        np.savez(fab2 / rid / 'result.npz', **a)
    rid = f'v6__235U__N{M}'                       # 0.3 Hz refused: R3's mask in use
    a = _npz(fab2 / rid / 'result.npz')
    j = int(np.flatnonzero(a['rc_f_hz'] == 0.3)[0])
    for k in ('rc_refused', 'rc_unavailable'):
        a[k] = a[k].copy()
        a[k][j] = True
    np.savez(fab2 / rid / 'result.npz', **a)
    rid = f'm1__235U__P0__N{M}'
    a = _npz(fab2 / rid / 'result.npz')
    i = int(np.flatnonzero(a['omega'] == 1.0e-3)[0])
    a['K_rho'] = a['K_rho'].copy()
    a['K_rho'][i] *= 1.05
    np.savez(fab2 / rid / 'result.npz', **a)
    rid = f'm1__233U__P0__N{M}'                  # P7b ruling: just over 1e-15
    a = _npz(fab2 / rid / 'result.npz')
    a['omega'] = _shift_base(a, {200: 14})
    np.savez(fab2 / rid / 'result.npz', **a)
    out2 = base / 'sum2'
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RS, '_criteria', _with_criteria(**tols))
        code2 = RS.main(_summary_argv(root, [real2, fab2], cal_dir, out2))
    # set 3 (P7b ruling): 235U 9 ulp off at the tolerance (set to that exact
    # difference), 233U one base point short
    fab3 = base / 'fab3'
    shutil.copytree(fab, fab3)
    rid = f'm1__235U__P0__N{M}'
    a = _npz(fab3 / rid / 'result.npz')
    a['omega'] = _shift_base(a, {300: 9})
    np.savez(fab3 / rid / 'result.npz', **a)
    w3 = a['omega'][a['is_base']]
    edge = float(np.max(np.abs(w3 - base_w['235U'])/np.abs(base_w['235U'])))
    rid = f'm1__233U__P0__N{M}'
    a = _npz(fab3 / rid / 'result.npz')
    a['is_base'] = a['is_base'].copy()
    a['is_base'][np.flatnonzero(a['is_base'])[100]] = False
    np.savez(fab3 / rid / 'result.npz', **a)
    out3 = base / 'sum3'
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RS, '_criteria', _with_criteria(CR7_omega_rel=edge))
        RS.main(_summary_argv(root, [real, fab3], cal_dir, out3))
    load = lambda o: json.loads((o / 'summary.json').read_text(encoding='utf-8'))
    return dict(root=root, cal_dir=cal_dir, real=real, fab2=fab2, tau=tau, code1=code1, s1=load(out1),
                code2=code2, s2=load(out2), dM=dM, dH=dH, tols=tols, M=M,
                s3=load(out3), edge=edge, base_w=base_w, fab=fab, fab3=fab3)


def test_summary_cr6_reading_glue_reproduces_p5c_and_rc(summary_sets):
    """CR-6, X14: the glue on p5c-run-M4096 and rc-model-M4096 bit for bit."""
    c = summary_sets['s1']['checks']['CR-6']
    assert c['passed'] is True
    assert c['p5c']['n_ids'] > 100 and c['p5c']['differing'] == []
    assert c['rc']['differing'] == [] and c['rc']['words_identical'] is True


def test_summary_cr2a_is_judged_on_the_runs_value(summary_sets):
    """X7: the 64-cell calibration passes; the 16-cell run's value does not."""
    s = summary_sets['s1']
    assert summary_sets['code1'] == 1
    a = _npz(summary_sets['real'] / 'sys__235U__N16' / 'result.npz')
    c = s['checks']['CR-2a']
    assert abs(c['calibration_value'] - TARGET) <= 1e-7
    assert c['run_value'] == float(a['delta_rho_circ'])
    assert abs(c['run_value'] - TARGET) > 1e-6
    assert c['passed'] is False


def test_summary_criteria_edges_inclusive(summary_sets):
    """MR13: CR-2a, CR-2b (tolerances at the exact differences) and V-C3
    (rho_A_rel_diff = 1e-6) at their edges pass."""
    s = summary_sets['s2']['checks']
    t = summary_sets['tols']
    assert s['CR-2a']['run_value'] == summary_sets['dM']
    assert abs(s['CR-2a']['run_value'] - TARGET) == s['CR-2a']['tol'] == t['CR2a_abs']
    assert s['CR-2a']['passed'] is True
    assert s['CR-2b']['run_value_half'] == summary_sets['dH']
    assert s['CR-2b']['mesh_diff'] == t['CR2b_mesh_abs']
    assert s['CR-2b']['abs_diff_half'] == t['CR2b_abs']
    assert s['CR-2b']['passed'] is True
    assert s['V-C3']['values'] == {'sys__235U__N16': 1e-6, 'sys__235U__N8': 1e-6}
    assert s['V-C3']['passed'] is True


def test_summary_cr3_against_d16(summary_sets):
    """MR10, MR13 at the summary: the 401 base points over [1e-3, 10] rad/s;
    a 5 % error at 1e-3 rad/s fails."""
    c = summary_sets['s1']['checks']['CR-3']
    for fuel in ('235U', '233U'):
        f = c['fuels'][fuel]
        assert f['max_dev'] <= 1e-9, (fuel, f['max_dev'])
        assert f['n_points'] == 401 and f['omega_range'] == [1.0e-3, 10.0]
        assert f['range_ok'] is True
        assert f['phase_diff_deg_max'] <= 1e-7
    assert c['fuels']['235U']['Lambda_s'] == LAMBDA_235
    assert c['passed'] is True
    c2 = summary_sets['s2']['checks']['CR-3']['fuels']['235U']
    assert c2['passed'] is False
    assert c2['at_omega'] == 1.0e-3
    assert c2['max_dev'] == pytest.approx(0.05, rel=1e-8)


def test_summary_void_readings_at_mesh_m_and_the_salt_speed(summary_sets):
    """MR12: the S9 ker units at M are RC's 4096 units, so the void readings
    are RC's; at M/2 they would be RC's 2048 readings. The continuum takes
    the salt speed L/tau_c."""
    s = summary_sets['s1']
    rc = json.loads((summary_sets['root'] / RC_READINGS).read_text(encoding='utf-8'))
    v = s['readings']['void_level_c']
    for k in ('R1', 'R2', 'R3', 'R5'):
        assert json.dumps(v[k], sort_keys=True) == json.dumps(rc['readings'][k], sort_keys=True), k
    u = L_CM/TAU_C
    assert v['salt_speed_cm_s'] == u
    assert s['checks']['V-C8']['salt_speed_cm_s'] == u
    assert s['checks']['V-C5']['passed'] is True and len(s['checks']['V-C5']['pairs']) == 4


def test_summary_m_is_va1_over_vm1_with_va1_read(summary_sets):
    """MR11: m = V_A1/V_M1, V_A1 from the pressure record (not recomputed)."""
    root = summary_sets['root']
    press = json.loads((root / PRESSURE).read_text(encoding='utf-8'))
    va1 = press['readings']['Q4']['by_pressure']['P_bowl']['V_A1_vol_pct']
    assert va1 == 0.0311376734901946
    m = summary_sets['s1']['readings']['void_level_c']['m']
    assert m['V_A1_vol_pct'] == va1
    vm1 = summary_sets['s1']['readings']['void_level_c']['R2']['V_M1_vol_pct']
    for rt in ('0', '0p5', '1'):
        assert m['S9'][rt] == va1/vm1[rt]
        assert m['S9'][rt] == press['readings']['Q4']['model_form_factor_m'][rt]
    # set 2: the S9 V_M1 differs from RC's; V_A1 is still the record's
    m2 = summary_sets['s2']['readings']['void_level_c']['m']
    vm2 = summary_sets['s2']['readings']['void_level_c']['R2']['V_M1_vol_pct']
    assert m2['V_A1_vol_pct'] == va1
    for rt in ('0', '0p5', '1'):
        assert vm2[rt] != vm1[rt]
        assert m2['S9'][rt] == va1/vm2[rt]
        assert m2['baseline'][rt] == press['readings']['Q4']['model_form_factor_m'][rt]
    q = summary_sets['s1']['readings']['void_level_c']['V_M1_at_Q1c']
    fq = float(Fraction('81599/3375')/Fraction('19.696'))
    assert q['factor'] == fq
    assert q['V_M1_vol_pct'] == {rt: vm1[rt]*fq for rt in ('0', '0p5', '1')}


def test_summary_change_rows_against_the_4096_ids_and_p6c_for_plant(summary_sets):
    """X9: the m1 unit built from P5c's 4096 record and the p1 unit from
    P6c's read no change against their own ids."""
    ch = summary_sets['s1']['readings']['changes']
    for rid, ref, ref_run in (('m1__235U__P8__rT0p5__N16', 'P5c', 'm1__235U__P8__rT0p5__N4096'),
                              ('p1__235U__P8__N16', 'P6c', 'p1__235U__P8__N4096')):
        c = ch[rid]
        assert c['reference'] == ref and c['reference_run'] == ref_run
        formed = [r for r in c['rows'] if 'change' in r]
        assert len(formed) > 10, rid
        assert all(r['change'] == 0.0 and r['phrase'] == RS.PHRASE_BELOW for r in formed), rid
    assert 'm1__235U__P0__N8' not in ch


def test_summary_r0_and_residence_facts(summary_sets):
    """D18.1-2: base from P5c's R0, S9 from the sys unit; the calibrated
    loss reads 'equal by calibration'; X5 for 233U."""
    s = summary_sets['s1']['readings']
    tau = summary_sets['tau']
    a = _npz(summary_sets['real'] / 'sys__235U__N16' / 'result.npz')
    bt = float(_cfg('235U')['delayed']['beta_total'])
    v = s['R0']['235U']['values']
    assert v['baseline']['loss'] == R0_DELTA_235
    assert v['baseline']['beta_circ_unweighted'] == R0_BETA_CIRC_235
    assert v['baseline']['beta_circ_weighted'] == bt + R0_DELTA_235
    assert v['S9']['loss'] == float(a['delta_rho_circ'])
    rows = {(r['kind'], r['id']): r for r in s['R0']['235U']['rows']}
    assert rows[('loss', 'robinson_fry_1969_measured')]['S9']['words'] == RS.WORD_CALIBRATED
    assert rows[('loss', 'e3_table2')]['S9']['words'] != RS.WORD_CALIBRATED
    assert rows[('weighted', 'robinson_fry_1969_measured')]['baseline']['factor'] == \
        (bt + R0_DELTA_235)/4.54e-3
    r = s['residence']
    assert r['tau_p_s'] == tau and r['tau_Lp_s'] == TAU_L - (tau - TAU_C)
    assert r['u_p_cm_s'] == L_CM/tau
    a3 = _npz(summary_sets['real'] / 'sys__233U__N16' / 'result.npz')
    assert float(a3['tau_p_s']) == tau and float(a3['system_u_cm_s']) == L_CM/tau
    # D18.2: per family alone, f_i = 1 + loss_i/beta_i
    assert np.array_equal(a['fam_f'], 1.0 + a['fam_loss']/a['fam_beta'])
    assert len(set(a['fam_loss'].tolist())) == a['fam_loss'].size        # X8: not the total
    assert float(a['delta_rho_circ']) not in set(a['fam_loss'].tolist())


def test_summary_change_rows_put_s9_as_value_and_p5c_as_reference(summary_sets):
    """REV-08a08ec-01: on m1 P0 (S9 = P5c's K_rho x D16's ratio, so the
    readings differ) each row's value is the S9 reading, its reference P5c's,
    change = value - reference."""
    s = summary_sets['s1']
    rid = 'm1__235U__P0__N16'
    p5c = json.loads((summary_sets['root'] / P5C_SUMMARY).read_text(encoding='utf-8'))
    A = RS.reading_values(s['unit_readings'][rid], 'G1')
    B = RS.reading_values(p5c['readings']['m1__235U__P0__N4096'], 'G1')
    rows = [r for r in s['readings']['changes'][rid]['rows'] if 'change' in r]
    moved = [r for r in rows if r['value'] != r['reference']]
    assert len(moved) > 10
    for r in rows:
        assert r['value'] == A[(r['kind'], r['key'])]
        assert r['reference'] == B[(r['kind'], r['key'])]
        d = r['value'] - r['reference']
        if r['kind'] == 'phase_band':
            d = float(MC.wrap_deg(d))
        assert r['change'] == d


def test_summary_void_readings_use_the_s9_unavailable_mask(summary_sets):
    """REV-08a08ec-03: set 2 refuses 0.3 Hz in the v6 rc_ arrays; the void
    R3 is RC's code on the set-2 ker units with that mask, not without it."""
    v = summary_sets['s2']['readings']['void_level_c']
    assert v['unavailable_f_cps'] == [0.3]
    runs, _ = MC._load_runs([str(summary_sets['fab2'])])
    kers = {rid: r for rid, r in runs.items() if r['meta']['unit']['kind'] == 'ker'}
    rcin = _rcin()
    f = np.asarray(rcin['grid']['f_hz'], dtype=float)
    kw = dict(u_cm_s=L_CM/TAU_C, L_cm=L_CM)
    masked = RS.rc_readings(RS.rc_runs_from_s9(kers), SUMMARY_CELLS, f == 0.3, rcin, **kw)
    free = RS.rc_readings(RS.rc_runs_from_s9(kers), SUMMARY_CELLS, np.zeros(f.size, bool),
                          rcin, **kw)

    def c(x):
        return json.dumps(x, sort_keys=True, default=float)
    assert c(masked['readings']['R3']) != c(free['readings']['R3'])
    for k in ('R1', 'R2', 'R3', 'R5'):
        assert c(v[k]) == c(json.loads(c(masked['readings'][k]))), k


def test_summary_s9_static_reference_on_the_precursor_loop(summary_sets):
    """REV-08a08ec-02 (records): the static reference's sigma_a equals the
    S9 system's critical sigma_a on every S9 sys unit."""
    for rid in ('sys__235U__N16', 'sys__235U__N8', 'sys__233U__N16', 'sys__233U__N8'):
        a = _npz(summary_sets['real'] / rid / 'result.npz')
        assert bool(a['sigma_a_equal']), rid
        assert float(a['static_sigma_a']) == float(a['critical_sigma_a']), rid


def _grid_expect(fab: Path, rid: str, w_ref: np.ndarray) -> dict:
    a = _npz(fab / rid / 'result.npz')
    w = a['omega'][a['is_base']]
    rel = np.abs(w - w_ref)/np.abs(w_ref)
    return dict(max_rel_diff=float(rel.max()), n_points_differ=int(np.count_nonzero(w != w_ref)))


RULE = 'per point |omega_S9 - omega_base| <= tol x |omega_base|'


def test_cr3_grid_within_ulps_passes_with_its_record(summary_sets):
    """P7b ruling (2026-12-01): 1 and 2 ulp off the P5c base grid pass; the
    grid record's max_rel_diff is against omega_base; an equal grid reads 0."""
    f = summary_sets['s1']['checks']['CR-3']['fuels']
    g = f['235U']['grid']
    exp = _grid_expect(summary_sets['fab'], 'm1__235U__P0__N16', summary_sets['base_w']['235U'])
    assert g == dict(rule=RULE, tol=1e-15, **exp)
    assert exp['n_points_differ'] == 2 and 0.0 < exp['max_rel_diff'] < 1e-15
    assert f['235U']['passed'] is True and 'reason' not in f['235U']
    assert f['233U']['grid'] == dict(rule=RULE, tol=1e-15, max_rel_diff=0.0, n_points_differ=0)


def test_cr3_grid_over_the_tolerance_is_refused(summary_sets):
    """14 ulp (about 3e-15, under every other criterion of the config) off
    one base point: refused, with the reason and the grid recorded."""
    f = summary_sets['s2']['checks']['CR-3']['fuels']['233U']
    exp = _grid_expect(summary_sets['fab2'], 'm1__233U__P0__N16',
                       summary_sets['base_w']['233U'])
    assert 1e-15 < exp['max_rel_diff'] < 1e-14 and exp['n_points_differ'] == 1
    assert f == dict(passed=False, reason='the S9 and base grids differ',
                     grid=dict(rule=RULE, tol=1e-15, **exp))


def test_cr3_grid_at_the_tolerance_passes(summary_sets):
    """Edge inclusive: CR7_omega_rel set to the exact difference of a 9-ulp
    shift (1e-15 itself is not reachable on this grid)."""
    f = summary_sets['s3']['checks']['CR-3']['fuels']['235U']
    edge = summary_sets['edge']
    assert 5e-16 < edge < 2e-15
    assert f['grid'] == dict(rule=RULE, tol=edge, max_rel_diff=edge, n_points_differ=3)
    assert f['passed'] is True


def test_cr3_grid_shape_mismatch_is_refused(summary_sets):
    f = summary_sets['s3']['checks']['CR-3']['fuels']['233U']
    assert f == dict(passed=False, reason='the S9 and base grids differ',
                     grid=dict(rule=RULE, tol=summary_sets['edge'], max_rel_diff=None,
                               n_points_differ=None))


def test_cr3_grid_empty_base_grid_is_refused(summary_sets, tmp_path):
    """REV-1d886d4-01: an empty base grid on both sides (equal shapes, no
    points) is refused cleanly with the grid recorded as None, not a crash
    at the maximum of an empty array."""
    s = summary_sets
    root = s['root']
    # the S9 side: the fab units with no base point in m1 P0
    fabe = tmp_path / 'fabe'
    shutil.copytree(s['fab'], fabe)
    # the reference side: P5c's run directory with the same two units emptied
    p5c = tmp_path / 'p5c_empty'
    p5c.mkdir()
    emptied = {f'm1__{f}__P0__N4096': f'm1__{f}__P0__N{s["M"]}' for f in ('235U', '233U')}
    for d in (root / P5C_RUN).iterdir():
        if d.name in emptied:
            shutil.copytree(d, p5c / d.name)
            a = _npz(p5c / d.name / 'result.npz')
            a['is_base'] = np.zeros_like(a['is_base'], dtype=bool)
            np.savez(p5c / d.name / 'result.npz', **a)
            b = _npz(fabe / emptied[d.name] / 'result.npz')
            b['is_base'] = np.zeros_like(b['is_base'], dtype=bool)
            np.savez(fabe / emptied[d.name] / 'result.npz', **b)
        else:
            (p5c / d.name).symlink_to(d.resolve(), target_is_directory=d.is_dir())
    argv = _summary_argv(root, [s['real'], fabe], s['cal_dir'], tmp_path / 'sum')
    argv[argv.index('--p5c-run') + 1] = str(p5c)
    sha = RS._sha256_file
    pins = {str(p5c / n / 'result.npz'): sha(root / P5C_RUN / n / 'result.npz')
            for n in emptied}       # the pin is of the real record; judge the copy by it

    def pinned(path, *a, **k):
        return pins.get(str(path)) or sha(path, *a, **k)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RS, '_sha256_file', pinned)
        RS.main(argv)
    out = json.loads((tmp_path / 'sum' / 'summary.json').read_text(encoding='utf-8'))
    for fuel in ('235U', '233U'):
        f = out['checks']['CR-3']['fuels'][fuel]
        assert f == dict(passed=False, reason='the S9 and base grids differ',
                         grid=dict(rule=RULE, tol=1e-15, max_rel_diff=None,
                                   n_points_differ=None)), fuel


# TASK-20261130-01 P2 (C1, owner ruling 2026-12-05 "Cover 1-2 by test"): the
# import-time sys.path guard of the plant and residence scripts. In one pytest
# process an earlier module already puts scripts/ on sys.path, so the guard's
# insert runs only in a clean interpreter. The child is ``sys.executable -I``
# (no PYTHONPATH, no script or working directory on sys.path); under the
# coverage job (``patch = subprocess``) it is measured through the job venv's
# a1_coverage.pth and COVERAGE_PROCESS_CONFIG, which the child inherits.
_GUARD_CHILD = r'''
import importlib.util, json, sys
from pathlib import Path
path, name = Path(sys.argv[1]), sys.argv[2]
before = list(sys.path)
spec = importlib.util.spec_from_file_location(name, path)
mod = importlib.util.module_from_spec(spec)
sys.modules[name] = mod
spec.loader.exec_module(mod)
print(json.dumps({"before": before, "after": list(sys.path), "root": str(mod._ROOT)}))
'''


@pytest.mark.parametrize('script', ['msre_feedback_plant.py', 'msre_feedback_residence.py'])
def test_p2_import_in_a_clean_interpreter_inserts_scripts_and_src(script, tmp_path):
    """Imported by file path in ``python -I``, the script puts ROOT/scripts
    (absent before) at sys.path[0], ROOT/src in front of it only when
    missing, nothing twice, and resolves its root to this tree."""
    drop = ('PYTHONPATH', 'NOISEDT_GW_TREE')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_') and k not in drop}
    name = 'p2_clean_import_' + script[:-3]
    res = subprocess.run([sys.executable, '-I', '-c', _GUARD_CHILD, str(ROOT / 'scripts' / script), name],
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert res.returncode == 0, res.stderr[-2000:]
    rec = json.loads(res.stdout.strip().splitlines()[-1])
    scripts, src = str(ROOT / 'scripts'), str(ROOT / 'src')
    before, after = rec['before'], rec['after']
    assert scripts not in before                       # the clean context: the insert must run
    assert rec['root'] == str(ROOT)
    inserted = [p for p in (src, scripts) if p not in before][::-1]   # insert(0) in loop order
    assert inserted[0] == scripts
    assert after[:len(inserted)] == inserted
    assert after[len(inserted):len(inserted) + len(before)] == before
    assert after.count(scripts) == 1 and after.count(src) == 1
