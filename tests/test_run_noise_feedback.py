"""run_noise with a ``feedback:`` block (card TASK-20261027-03 P2).

Written from the card (W-1, Z-3, R-3; design D1-D7 and the D10 values) and
the committed workflow, loader and schema; the references are built here.
Checked:

* W-1: ``configs/noise/flowing_slab_1g_feedback.yaml`` exits 0 with every
  gate passing (finite, Hermitian PSD, coherence, backward error, the last
  with the thermal rows); its K and every added array (K_open, dT_salt,
  dT_graphite, dT_outlet, power, thermal_backward_error, the D7 flag) equal
  ``feedback.kernel`` called here directly, bit for bit, with a
  FeedbackModel built here from the D10 numbers and the modes and detectors
  written here from the YAML's meaning; S_y, APSD, coherence and phase
  follow the closed-loop K; the D7 flag, omega_T and the node edges against
  D7 and the mesh computed here; the config is the CI windows case plus the
  D10 block at ``nodes: cells``.
* The same direct-call identity for the other block forms on small grids:
  node edges with a temperature return fraction 0.5, the per-group
  derivative form (2-G), the density form (2-G per-group shares; 1-G with
  the default nu_sigma_f share), and the stagnant base with a sink (cells
  and node edges).
* D3 summed over the nodes (written here): s M_f sum_j w_j T_j + s M_g
  sum_j w_j Gamma_j + Wc (T_out - r_T exp(-s tau_L) T_out) = P0 dP/P0 on a
  flowing base (Wc = M_f u/L), with K_s sum_j w_j T_j in place of the Wc
  term on a stagnant one, w_j = l_j/L; judged on the stored arrays
  against the sum of the terms' magnitudes (1e-11; about 1e-14 seen).
* Z-3: each of the three shipped noise configs with a zero-coefficient
  block (production, derivative and density forms; nodes 1, cells and
  edges) exits 0 with every npz member bitwise that of the config without
  the block apart from the added keys and the two identity hashes
  (case_sha256, physics_sha256); K_open equals K. The added keys are the
  feedback ones, and on a flowing base case also S_T_outlet and S_T_inlet
  (card P2b, IS-D5; retargeted from P2's set), never on the stagnant
  seed. Without the block the outputs carry no feedback key, the
  applicability text is the open-loop one and the loader adds nothing to
  the resolved config; and (git
  archive of the base 064ef4c, skipped without git or the commit) the
  three configs through the CLI give npz members bitwise equal to the base
  tree's apart from source_sha256, the same resolved_config.json bytes
  and the same manifest apart from source_sha256, timestamps, wall time,
  host, threads, the base case's absolute path and the npz hash; the
  feedback example against f64435c adds exactly S_T_outlet and S_T_inlet
  and their manifest entries (arrays, axes, finite gate, feedback output
  texts; P2b IS-1, retargeted), nothing else. Without
  git (so also in CI): both hashes of the three configs pinned at 064ef4c's
  values and the feedback example's at f64435c's (loader, npz and
  manifest), and the example's unit texts of the added arrays as f64435c
  writes them.
* R-3: every library refusal of R-1 that the YAML can express, an unknown
  key, a stagnant base without a sink (and a flowing base with one), node
  edges off a cell face or out of order, per-group lists of the wrong
  length and an unsigned exponent string: ConfigError at
  ``config.load_noise_sim``, and exit 2 with no output directory through
  ``run_noise.main``. Defaults resolved into the hashes; every block value
  changes both hashes.
* Gates: the finite gate covers every added numeric array and the
  backward-error gate judges thermal_backward_error (bound inclusive, NaN
  fails); exit 1 through the CLI with the outputs written.
* The omega-by-omega fallback with a block: a failing omega leaves NaN rows
  of K and every added array, the other rows bitwise those of the clean
  run, and the D7 flag of every row from the grid; with the route absent,
  with ``route: loop`` and with ``route: loop`` and the inlet mode (the
  per-omega solves take the route: rows bitwise the clean loop run's, the
  route recorded).
* Every ``configs/noise/`` case runs (exit 0).
* ``feedback.route`` (35dbc00): absent, the resolved block and both
  hashes are f64435c's (git archive of f64435c: the feedback example's
  outputs bitwise apart from source_sha256); given, it is hashed; route
  loop equals feedback.kernel's route 'loop' bit for bit and the
  augmented kernel within 1e-8; unknown values refused.
* The inlet-temperature mode (``kind: inlet_temperature``, no terms): its
  K column, temperatures, power and backward errors equal feedback.kernel
  with the same route and mode order bit for bit (D10 on cells, both
  routes; node edges with r_T = 0.5); K_open's column is 0; the summed heat
  balance with dT_in = 1 K; its zero source row and column leave S_y and
  the other columns as without it (1e-13); the forcing record's
  thermal_inlet is u/l_0; one unit text, 'K (inlet salt temperature
  deviation dT_in)' (37f5985), exactly, in the inlet entries of K, K_open,
  S_q, the temperatures, the power and its mode record, the relative
  entries unchanged (both routes and the zero short-circuit); on one node with zero coefficients the other columns are the CI
  case's K bit for bit, and on cells it exits 1 (owner rule, pinned far
  from the bound only); refusals: a stagnant base, no feedback block,
  terms, an unknown kind; zero levels load in every form; its name and
  description are not physics. P2's level-0 rule (any nonzero level on
  the inlet's row or column refused) is lifted by P2b (card IS-6): the
  same eleven forms (scalar, list, low-pass, matrix diagonal,
  off-diagonal, row, column, level_imag, explicit values and values_imag,
  explicit one mode) now load where the rules of every mode allow them,
  and are otherwise refused by those rules only (Hermitian, positive
  semidefinite), never by a level-0 text (retargeted from the P2
  refusals; tests/test_noise_inlet_source.py holds P2b's own tests).

Fast (about 1 s per run, about 30 s for the module on a quiet owl); no
opt-in leg. The two git-backed tests skip without git or the commit (CI's
shallow checkout); the git-less pins above cover their hash and unit-text
clauses there.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, noise_sim as ns, spectra
from msrnoise import feedback as fb
from msrnoise.workflows import run_noise

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
NOISE_DIR = ROOT/'configs'/'noise'
SEED = CASE_DIR/'t1_infinite_medium_1g.yaml'
FLOW_1G = CASE_DIR/'t1_flowing_slab_1g.yaml'
FLOW_2G = CASE_DIR/'t1_flowing_slab_2g.yaml'
EX1, EX2, EX3 = 'n1_stagnant_seed_1g', 'flowing_slab_1g_windows', 'flowing_slab_2g_groups'
SHIPPED_NOISE = (EX1, EX2, EX3)
FBCASE = 'flowing_slab_1g_feedback'
BASE_COMMIT = '064ef4cbddb6c5eaebb4f6c843c28b6fa9b0fa61'   # master at the P2 dispatch
P2_FIRST = 'f64435c0b6f19115a62482a6740ecaa78e556208'      # P2 before the route and inlet mode
OUTPUTS = {'spectra.npz', 'resolved_config.json', 'manifest.json'}
GATES = ('finite', 'hermitian_psd', 'coherence', 'backward_error')
ADDED = ('K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power', 'thermal_backward_error',
         'thermal_above_omega_res', 'thermal_omega_res_rad_s', 'thermal_omega_res_json',
         'node_edges_cm')
NUMERIC_ADDED = ('K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                 'thermal_backward_error')
IDENTITY = ('case_sha256', 'physics_sha256')
T_SPECTRA = ('S_T_outlet', 'S_T_inlet')     # P2b (IS-D5): flowing base cases with a block

# card D10 (AP-toy, Kerlin-Ball-Steffy 1971 Table I, 235U, SI)
P0, MF, MG, HA, GAMMA = 8.0e+6, 1.8e+6, 6.444e+6, 3.6e+4, 0.934
ALPHA_S, ALPHA_G = -8.712e-5, -6.66e-5
KS = 3.6e+5                    # stagnant sink (D10)
D7_EPS = 2e-2                  # D7
BALANCE_RTOL = 1e-11           # summed D3 rows over the term scale (about 1e-14 seen)


# ------------------------------------------------------------- helpers

def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _base_parts(base: Path) -> dict:
    """The base case's material and geometry, read here (not through the
    loader)."""
    case = _yaml(base)
    return dict(case=case, material=_yaml(base.parent/case['material']),
                geometry=_yaml(base.parent/case['geometry']))


def _write(tmp_path: Path, d: dict, name: str = 'case.yaml') -> Path:
    p = tmp_path/name
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return p


def _main(case_path, out) -> int:
    return run_noise.main([str(case_path), '--output-dir', str(out)])


def _read(out: Path) -> dict:
    with np.load(out/'spectra.npz') as z:
        arrays = {k: z[k] for k in z.files}
    return dict(z=arrays, man=json.loads((out/'manifest.json').read_text()),
                cfg=json.loads((out/'resolved_config.json').read_text()),
                cfg_bytes=(out/'resolved_config.json').read_bytes())


def _same(a, b) -> bool:
    """Bitwise: dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _failing(gates) -> set:
    return {k for k, g in gates.items() if not g['pass']}


def _thermal(**over) -> dict:
    t = dict(power_W=P0, salt_heat_capacity_J_per_K=MF, graphite_heat_capacity_J_per_K=MG,
             conductance_W_per_K=HA, salt_power_fraction=GAMMA)
    t.update(over)
    return t


def _production(a_s=ALPHA_S, a_g=ALPHA_G) -> dict:
    return dict(form='production', alpha_salt_per_K=a_s, alpha_graphite_per_K=a_g)


def _block(channels=None, **thermal) -> dict:
    return dict(thermal=_thermal(**thermal), channels=channels or _production())


def _doc(base: Path, feedback=None, fmin=1.0e-1, fmax=1.0e+1, n=5) -> dict:
    """A small noise case: two modes (relative absorption and relative
    fission, uniform; 2-G: absorption of group 0 and fission of group 1)
    and two detectors (1-G: uniform absolute and window [75, 100] cm own;
    2-G: uniform own of group 0 and uniform absolute of group 1), white
    independent sources, a log grid inside every base case's band."""
    two = base == FLOW_2G
    g_a, g_f = ({'groups': 0}, {'groups': 1}) if two else ({}, {})
    dets = ([dict(name='fast', kind='uniform', groups=0, normalization='own'),
             dict(name='thermal', kind='uniform', groups=1, normalization='absolute')] if two else
            [dict(name='u', kind='uniform', normalization='absolute'),
             dict(name='w', kind='window', x_lo_cm=75.0, x_hi_cm=100.0, normalization='own')])
    d = dict(name='fbsmall', base_case=str(base),
             frequency=dict(unit='rad/s', min=fmin, max=fmax, n_points=n, spacing='log'),
             modes=[dict(name='A', terms=[dict(kind='absorption', **g_a)]),
                    dict(name='F', terms=[dict(kind='fission', **g_f)])],
             detectors=dets,
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'),
                             level=[1.0e-6, 1.0e-6]),
             output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/fbsmall'))
    if feedback is not None:
        d['feedback'] = feedback
    return d


def _lib_modes(base: Path):
    """The modes and detectors of _doc through the noise_sim API."""
    if base == FLOW_2G:
        modes = [ns.absorption_mode('A', ns.uniform(), 0, 'relative'),
                 ns.fission_mode('F', ns.uniform(), 1, 'relative')]
        dets = [ns.Detector('fast', 'uniform', groups=0, normalization='own'),
                ns.Detector('thermal', 'uniform', groups=1, normalization='absolute')]
    else:
        modes = [ns.absorption_mode('A', ns.uniform(), 0, 'relative'),
                 ns.fission_mode('F', ns.uniform(), 0, 'relative')]
        dets = [ns.Detector('u', 'uniform', normalization='absolute'),
                ns.Detector('w', 'window', x_lo_cm=75.0, x_hi_cm=100.0, normalization='own')]
    return modes, dets


def _d7(base: Path, dx_max: float):
    """omega_T = sqrt(2 eps u^2/(dx_max L)) (D7) from the base YAML."""
    b = _base_parts(base)
    u = b['material']['medium']['u']
    return float(np.sqrt(2*D7_EPS*u**2/(dx_max*b['geometry']['length_cm'])))


def _faces(base: Path) -> np.ndarray:
    g = _base_parts(base)['geometry']
    return np.linspace(0.0, g['length_cm'], g['n_cells']+1)


def _balance(z: dict, base: Path, edges, r_T: float, sink=None, inlet=()) -> float:
    """Largest |sum of the D3 rows over the nodes| over the term scale;
    inlet: the indices of inlet-temperature modes (dT_in = 1 K enters
    through Wc T_{-1})."""
    b = _base_parts(base)
    L = b['geometry']['length_cm']
    w = np.diff(np.asarray(edges, dtype=float))/L
    s = 1j*z['omega_rad_s'][:, None]
    salt = s*MF*np.einsum('fmj,j->fm', z['dT_salt'], w)
    graph = s*MG*np.einsum('fmj,j->fm', z['dT_graphite'], w)
    if sink is None:
        u = b['material']['medium']['u']
        tau = b['case']['flowing']['loop_time_s']
        wc = MF*u/L
        d_in = np.zeros(z['dT_outlet'].shape[1])
        d_in[list(inlet)] = 1.0
        out = wc*(z['dT_outlet'] - r_T*np.exp(-s*tau)*z['dT_outlet'] - d_in[None, :])
    else:
        out = sink*np.einsum('fmj,j->fm', z['dT_salt'], w)
    src = P0*z['power']
    scale = np.abs(salt) + np.abs(graph) + np.abs(out) + np.abs(src)
    return float(np.max(np.abs(salt + graph + out - src)/scale))


# ------------------------------------------------------------ fixtures

@pytest.fixture(scope='module')
def noise_runs(tmp_path_factory):
    """Every configs/noise/ case run once in-process into a fresh
    directory."""
    out = {}
    for path in sorted(NOISE_DIR.glob('*.yaml')):
        d = tmp_path_factory.mktemp(path.stem)/'out'
        rc = _main(path, d)
        out[path.stem] = dict(rc=rc, out=d, **_read(d))
    return out


@pytest.fixture(scope='module')
def systems():
    return {b: ns.system_from_case(config.load_case(b)) for b in (SEED, FLOW_1G, FLOW_2G)}


@pytest.fixture(scope='module')
def w1_direct(systems):
    """feedback.kernel called directly on the feedback example: the D10
    model, the windows case's modes and detectors and grid, written here."""
    model = fb.FeedbackModel(
        fb.ThermalModel(P0, MF, MG, HA, GAMMA, loop_return_fraction_T=0.0, nodes='cells'),
        fb.ProductionChannels(ALPHA_S, ALPHA_G))
    modes = [ns.absorption_mode('A_uniform', ns.uniform(), 0, 'relative'),
             ns.absorption_mode('A_advected', ns.advected(), 0, 'relative')]
    dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0, normalization='own'),
            ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                        normalization='own')]
    omega = np.geomspace(1.0e-2, 1.0e+3, 51)
    return dict(model=model, modes=modes, dets=dets,
                kr=fb.kernel(systems[FLOW_1G], model, modes, dets, omega))


# ================================================================== W-1

def test_w1_feedback_example_exits_0_and_every_gate_passes(noise_runs):
    """W-1: exit 0, exactly the three outputs, the four gates pass; the
    backward-error gate also judged the thermal rows (thermal_max within
    the base case's 1e-10)."""
    r = noise_runs[FBCASE]
    assert r['rc'] == 0
    assert {p.name for p in r['out'].iterdir()} == OUTPUTS
    gates = r['man']['verification']['gates']
    assert set(gates) == set(GATES) and _failing(gates) == set()
    assert r['man']['verification_passed'] is True
    be = gates['backward_error']
    assert be['threshold'] == 1.0e-10
    assert be['thermal_max'] == float(np.max(r['z']['thermal_backward_error'])) <= 1.0e-10
    assert 'thermal_backward_error' in be['rule']


def test_w1_kernel_and_added_arrays_equal_a_direct_feedback_kernel_call(noise_runs, w1_direct):
    """W-1: K and every added per-frequency array equal feedback.kernel
    called here (route 'augmented', the default) bit for bit; y0, the
    backward error and the noise_sim flags too. The closed loop is not the
    open loop: K differs from K_open by about 100% at the low end of the
    grid."""
    z, kr = noise_runs[FBCASE]['z'], w1_direct['kr']
    assert _same(z['omega_rad_s'], kr['omega_rad_s']) and _same(z['f_hz'], kr['f_hz'])
    for key in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                'thermal_backward_error', 'backward_error', 'y0', 'below_verified_band',
                'above_verified_band', 'advected_above_omega_res'):
        assert _same(z[key], kr[key]), key
    assert z['dT_salt'].shape == (51, 2, 512)
    assert _same(z['dT_outlet'], z['dT_salt'][:, :, -1])
    assert kr['record']['used'] == 'augmented'
    rel = np.abs(z['K']-z['K_open'])/np.abs(z['K_open'])
    assert rel[0].min() > 0.5 and rel[-1].max() < 1e-4
    assert not z['solve_failed'].any()


def test_w1_spectra_follow_the_closed_loop_kernel(noise_runs, w1_direct):
    """S_y = K S_q K^H + S_e with the closed-loop K (propagate_csd and the
    spectra helpers bit for bit; the formula to 1e-13), not with K_open."""
    z, kr = noise_runs[FBCASE]['z'], w1_direct['kr']
    s_q = spectra.white_csd(z['f_hz'], np.array([1.0e-6, 1.0e-6]), 'Hz', 'one')
    s_e = np.zeros((51, 2, 2), dtype=complex)
    s_e[:, [0, 1], [0, 1]] = 1.0e-8
    s_y = spectra.propagate_csd(kr['K'], s_q, s_e)
    assert _same(z['S_q'], s_q) and _same(z['S_y'], s_y)
    assert _same(z['apsd'], spectra.apsd(s_y)) and _same(z['phase'], spectra.phase(s_y))
    assert np.array_equal(z['coherence'], spectra.coherence(s_y), equal_nan=True)
    own = np.einsum('fdm,fmn,fen->fde', z['K'], s_q, z['K'].conj()) + s_e
    assert float(np.abs(z['S_y']-own).max()/np.abs(own).max()) <= 1e-13
    open_ = np.einsum('fdm,fmn,fen->fde', z['K_open'], s_q, z['K_open'].conj()) + s_e
    assert float(np.abs(z['S_y'][0]-open_[0]).max()/np.abs(open_[0]).max()) > 0.1


def test_w1_thermal_flag_omega_t_and_node_edges(noise_runs):
    """D7 on the example (nodes cells, 512 cells of 100/512 cm, u = 20
    cm/s): omega_T = sqrt(2 eps u^2/(dx L)) = 0.905 rad/s; the stored flag
    is omega > omega_T at every grid point, omega_T and its JSON record are
    stored, and the node edges are the 513 cell faces."""
    r = noise_runs[FBCASE]
    z = r['z']
    om_t = _d7(FLOW_1G, 100.0/512)
    assert om_t == pytest.approx(0.905, abs=5e-4)
    want = z['omega_rad_s'] > om_t
    assert want.any() and (~want).any()
    assert _same(z['thermal_above_omega_res'], want)
    assert float(z['thermal_omega_res_rad_s']) == pytest.approx(om_t, rel=1e-13)
    rec = json.loads(str(z['thermal_omega_res_json']))
    assert rec['omega_T_rad_s'] == pytest.approx(om_t, rel=1e-13)
    assert z['node_edges_cm'].dtype == np.float64
    assert np.allclose(z['node_edges_cm'], _faces(FLOW_1G), rtol=0, atol=1e-12)
    fl = r['man']['flags']['thermal_above_omega_res']
    assert fl['applicable'] is True and fl['count'] == int(want.sum())
    assert fl['omega_rad_s'] == [float(w) for w in z['omega_rad_s'][want]]
    assert fl['omega_T_rad_s'] == pytest.approx(om_t, rel=1e-13)


def test_w1_energy_balance_of_the_stored_outputs(noise_runs):
    """D3 summed over the 512 nodes, r_T = 0: the stored temperatures,
    outlet and power satisfy the whole-core heat balance (1e-11)."""
    z = noise_runs[FBCASE]['z']
    assert _balance(z, FLOW_1G, _faces(FLOW_1G), 0.0) <= BALANCE_RTOL


def test_w1_band_records_carry_the_thermal_flag(noise_runs):
    """Each band record's thermal_above_omega_res is the flag of any grid
    point of the band (the record's own edges): False, True, False on the
    example's three bands."""
    r = noise_runs[FBCASE]
    z, bands = r['z'], r['man']['band_variances']
    got = []
    for b in bands:
        sel = (z['f_hz'] >= b['f_lo_hz']) & (z['f_hz'] <= b['f_hi_hz'])
        assert int(sel.sum()) == b['n_points']
        assert b['thermal_above_omega_res'] is bool(z['thermal_above_omega_res'][sel].any())
        got.append(b['thermal_above_omega_res'])
    assert got == [False, True, False]


def test_w1_manifest_feedback_record_axes_units_and_applicability(noise_runs, w1_direct):
    """The manifest records the resolved block, the model as built, the
    route of record and that the closed loop was solved; every added array
    with its shape, dtype, axes and unit; the applicability text is the
    closed-loop one."""
    r = noise_runs[FBCASE]
    man, z = r['man'], r['z']
    f = man['feedback']
    assert f['config'] == dict(
        thermal=dict(power_W=P0, salt_heat_capacity_J_per_K=MF,
                     graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                     salt_power_fraction=GAMMA, loop_return_fraction_T=0.0,
                     sink_conductance_W_per_K=None, nodes='cells'),
        channels=_production())
    assert f['config'] == r['cfg']['feedback']
    assert f['route'] == 'augmented' and f['used'] == 'augmented'
    assert f['zero_short_circuit'] is False
    assert f['model'] == json.loads(json.dumps(w1_direct['kr']['feedback']))
    axes = dict(K_open=['f', 'detector', 'mode'], dT_salt=['f', 'mode', 'node'],
                dT_graphite=['f', 'mode', 'node'], dT_outlet=['f', 'mode'],
                power=['f', 'mode'], thermal_backward_error=['f', 'mode'],
                thermal_above_omega_res=['f'], node_edges_cm=['node edge'])
    for key in ADDED:
        a = man['arrays'][key]
        assert a['shape'] == list(z[key].shape) and a['dtype'] == str(z[key].dtype), key
        if key in axes:
            assert a['axes'] == axes[key], key
            assert man['orientation']['axes'][key] == axes[key], key
    assert man['arrays']['K_open']['unit'] == man['arrays']['K']['unit']
    for key, head in (('dT_salt', 'K (salt'), ('dT_graphite', 'K (graphite'),
                      ('dT_outlet', 'K (salt'), ('power', 'dP/P0')):
        unit = man['arrays'][key]['unit']
        assert len(unit) == 2 and all(u.startswith(head) for u in unit), key
        assert all('per unit mode amplitude (delta X/X' in u for u in unit), key
    app = man['applicability']
    assert 'no feedback' not in app['response'] and 'no feedback' not in app['summary']
    assert 'feedback' in app['response'] and 'closed loop' in app['response']
    assert 'feedback_limits' in app


def test_w1_config_is_the_windows_case_plus_the_d10_block():
    """The new config is the CI windows case with the card D10 block at
    nodes: cells (M_f = Wc L/u with Wc = 3.6e+5 W/K on the 100 cm, 20 cm/s
    slab); exponents signed."""
    new, ci = _yaml(NOISE_DIR/f'{FBCASE}.yaml'), _yaml(NOISE_DIR/f'{EX2}.yaml')
    block = new.pop('feedback')
    for key in ('name', 'description', 'outputs'):
        new.pop(key), ci.pop(key)
    assert new == ci
    assert block == dict(thermal=_thermal(loop_return_fraction_T=0.0, nodes='cells'),
                         channels=_production())
    b = _base_parts(FLOW_1G)
    assert MF == pytest.approx(3.6e+5*b['geometry']['length_cm']/b['material']['medium']['u'],
                               rel=1e-15)
    text = (NOISE_DIR/f'{FBCASE}.yaml').read_text()
    values = '\n'.join(line.split('#', 1)[0] for line in text.splitlines())
    assert re.search(r'\d[eE][+-]\d', values), 'the config writes exponents'
    assert not re.search(r'\d[eE]\d', values), 'unsigned exponent'


# ====================================================== other block forms

VARIANTS = {
    'edges_rT05': dict(
        base=FLOW_1G, edges=[0.0, 12.5, 50.0, 100.0], r_T=0.5,
        block=_block(loop_return_fraction_T=0.5, nodes=[0.0, 12.5, 50.0, 100.0]),
        model=lambda s: fb.FeedbackModel(
            fb.ThermalModel(P0, MF, MG, HA, GAMMA, loop_return_fraction_T=0.5,
                            nodes=(0.0, 12.5, 50.0, 100.0)),
            fb.ProductionChannels(ALPHA_S, ALPHA_G))),
    'derivative_2g': dict(
        base=FLOW_2G, edges=[0.0, 100.0], r_T=1.0,
        block=_block(dict(form='derivative', sigma_a_salt_per_cm_K=[8.712e-7, 4.0e-7],
                          sigma_a_graphite_per_cm_K=6.66e-7,
                          nu_sigma_f_salt_per_cm_K=[-1.0e-7, -2.0e-7],
                          nu_sigma_f_graphite_per_cm_K=[0.0, -3.0e-7]),
                     loop_return_fraction_T=1.0),
        model=lambda s: fb.FeedbackModel(
            fb.ThermalModel(P0, MF, MG, HA, GAMMA, loop_return_fraction_T=1.0, nodes=1),
            fb.DerivativeChannels(sigma_a_salt_per_cm_K=[8.712e-7, 4.0e-7],
                                  sigma_a_graphite_per_cm_K=[6.66e-7, 6.66e-7],
                                  nu_sigma_f_salt_per_cm_K=[-1.0e-7, -2.0e-7],
                                  nu_sigma_f_graphite_per_cm_K=[0.0, -3.0e-7]))),
    'density_2g': dict(
        base=FLOW_2G, edges='cells', r_T=0.0,
        block=_block(dict(form='density', beta_V_per_K=2.0e-4, salt_share_sigma_a=[0.3, 0.6],
                          salt_share_nu_sigma_f=[1.0, 0.8]), nodes='cells'),
        model=lambda s: fb.FeedbackModel(
            fb.ThermalModel(P0, MF, MG, HA, GAMMA, nodes='cells'),
            fb.density_channels(2.0e-4, {'sigma_a': [0.3, 0.6], 'nu_sigma_f': [1.0, 0.8]}, s))),
    'density_1g_default_share': dict(
        base=FLOW_1G, edges=[0.0, 100.0], r_T=0.0,
        block=_block(dict(form='density', beta_V_per_K=2.0e-4, salt_share_sigma_a=0.5)),
        model=lambda s: fb.FeedbackModel(
            fb.ThermalModel(P0, MF, MG, HA, GAMMA, nodes=1),
            fb.density_channels(2.0e-4, {'sigma_a': 0.5, 'nu_sigma_f': 1.0}, s))),
    'stagnant_cells': dict(
        base=SEED, edges='cells', r_T=0.0, sink=KS,
        block=_block(sink_conductance_W_per_K=KS, nodes='cells'),
        model=lambda s: fb.FeedbackModel(
            fb.ThermalModel(P0, MF, MG, HA, GAMMA, sink_conductance_W_per_K=KS, nodes='cells'),
            fb.ProductionChannels(ALPHA_S, ALPHA_G))),
    'stagnant_edges_salt_only': dict(
        base=SEED, edges=[0.0, 25.0, 100.0], r_T=0.0, sink=KS,
        block=_block(_production(ALPHA_S, 0.0), sink_conductance_W_per_K=KS,
                     nodes=[0.0, 25.0, 100.0]),
        model=lambda s: fb.FeedbackModel(
            fb.ThermalModel(P0, MF, MG, HA, GAMMA, sink_conductance_W_per_K=KS,
                            nodes=(0.0, 25.0, 100.0)),
            fb.ProductionChannels(ALPHA_S, 0.0))),
}


@pytest.fixture(scope='module')
def variant_runs(tmp_path_factory, systems):
    out = {}
    for vid, v in VARIANTS.items():
        tmp = tmp_path_factory.mktemp(vid)
        d = tmp/'out'
        rc = _main(_write(tmp, _doc(v['base'], v['block'])), d)
        modes, dets = _lib_modes(v['base'])
        system = systems[v['base']]
        omega = np.geomspace(1.0e-1, 1.0e+1, 5)
        kr = fb.kernel(system, v['model'](system), modes, dets, omega)
        out[vid] = dict(rc=rc, kr=kr, **_read(d))
    return out


@pytest.mark.parametrize('vid', list(VARIANTS))
def test_block_forms_equal_a_direct_feedback_kernel_call(variant_runs, vid):
    """Each block form through run_noise equals feedback.kernel called on
    a model built here (bit for bit), exits 0, and its node count and edges
    are those given."""
    r, v = variant_runs[vid], VARIANTS[vid]
    z, kr = r['z'], r['kr']
    assert r['rc'] == 0 and _failing(r['man']['verification']['gates']) == set()
    assert _same(z['omega_rad_s'], kr['omega_rad_s'])
    for key in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                'thermal_backward_error', 'backward_error', 'y0'):
        assert _same(z[key], kr[key]), key
    edges = _faces(v['base']) if v['edges'] == 'cells' else np.array(v['edges'])
    assert z['dT_salt'].shape == (5, 2, edges.size-1)
    assert np.allclose(z['node_edges_cm'], edges, rtol=0, atol=1e-12)
    assert not np.array_equal(z['K'], z['K_open'])
    assert r['man']['feedback']['zero_short_circuit'] is False


@pytest.mark.parametrize('vid', list(VARIANTS))
def test_block_forms_satisfy_the_summed_heat_balance(variant_runs, vid):
    """D3 summed over the nodes with the block's own M_f, M_g, P0, r_T,
    loop time and (stagnant) sink, node weights l_j/L (1e-11)."""
    r, v = variant_runs[vid], VARIANTS[vid]
    edges = _faces(v['base']) if v['edges'] == 'cells' else v['edges']
    assert _balance(r['z'], v['base'], edges, v['r_T'], v.get('sink')) <= BALANCE_RTOL


@pytest.mark.parametrize('vid', list(VARIANTS))
def test_block_forms_thermal_flag(variant_runs, vid):
    """D7 applies to a flowing base with two or more nodes (dx_max the
    largest node); a lumped node or a stagnant base stores all False, a
    NaN omega_T, a null JSON record, and the manifest says not applicable."""
    r, v = variant_runs[vid], VARIANTS[vid]
    z = r['z']
    edges = _faces(v['base']) if v['edges'] == 'cells' else np.array(v['edges'])
    applies = v['base'] != SEED and edges.size > 2
    fl = r['man']['flags']['thermal_above_omega_res']
    if applies:
        om_t = _d7(v['base'], float(np.diff(edges).max()))
        assert _same(z['thermal_above_omega_res'], z['omega_rad_s'] > om_t)
        assert float(z['thermal_omega_res_rad_s']) == pytest.approx(om_t, rel=1e-13)
        assert fl['applicable'] is True
    else:
        assert _same(z['thermal_above_omega_res'], np.zeros(5, dtype=bool))
        assert np.isnan(z['thermal_omega_res_rad_s'])
        assert json.loads(str(z['thermal_omega_res_json'])) is None
        assert fl['applicable'] is False and fl['count'] == 0 and fl['omega_T_rad_s'] is None


def test_edges_variant_flag_is_mixed_on_a_wider_grid(tmp_path, systems):
    """Node edges [0, 12.5, 50, 100] cm: dx_max = 50 cm, omega_T = 0.0566
    rad/s; a grid 1e-2..1 rad/s straddles it."""
    v = VARIANTS['edges_rT05']
    out = tmp_path/'out'
    assert _main(_write(tmp_path, _doc(FLOW_1G, v['block'], fmin=1.0e-2, fmax=1.0e+0)), out) == 0
    z = _read(out)['z']
    om_t = _d7(FLOW_1G, 50.0)
    want = z['omega_rad_s'] > om_t
    assert want.any() and (~want).any()
    assert _same(z['thermal_above_omega_res'], want)


# ================================================================== Z-3

ZERO_BLOCKS = [
    ('seed_production_cells', EX1,
     _block(_production(0.0, 0.0), sink_conductance_W_per_K=KS, nodes='cells')),
    ('seed_derivative_lumped', EX1,
     _block(dict(form='derivative', sigma_a_salt_per_cm_K=0.0), sink_conductance_W_per_K=KS)),
    ('windows_production_cells_rT05', EX2,
     _block(_production(0.0, 0.0), loop_return_fraction_T=0.5, nodes='cells')),
    ('windows_derivative_defaults_edges', EX2,
     _block(dict(form='derivative'), nodes=[0.0, 50.0, 100.0])),
    ('groups_derivative_lists_lumped', EX3,
     _block(dict(form='derivative', sigma_a_salt_per_cm_K=[0.0, 0.0],
                 sigma_a_graphite_per_cm_K=0.0, nu_sigma_f_salt_per_cm_K=[0.0, 0.0],
                 nu_sigma_f_graphite_per_cm_K=0.0), loop_return_fraction_T=1.0)),
    ('windows_production_cells_route_loop', EX2,
     dict(_block(_production(0.0, 0.0), nodes='cells'), route='loop')),
    ('groups_density_zero_beta_cells', EX3,
     _block(dict(form='density', beta_V_per_K=0.0, salt_share_sigma_a=[1.0, 0.5]),
            nodes='cells')),
]


@pytest.mark.parametrize('zid,name,block', ZERO_BLOCKS, ids=[b[0] for b in ZERO_BLOCKS])
def test_z3_zero_block_outputs_are_bitwise_those_without_the_block(tmp_path, noise_runs,
                                                                    zid, name, block):
    """Z-3: with a zero-coefficient block every npz member of the config
    without the block is bitwise equal, apart from the two identity hashes
    (which change); the added members are exactly the feedback ones, plus
    S_T_outlet and S_T_inlet on a flowing base case (P2b, IS-D5; never on
    the stagnant seed); K_open is K; the zero short-circuit ran; exit 0
    both ways."""
    ref = noise_runs[name]
    d = _yaml(NOISE_DIR/f'{name}.yaml')
    d['base_case'] = str((NOISE_DIR/d['base_case']).resolve())
    d['feedback'] = block
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0 and ref['rc'] == 0
    r = _read(out)
    z, z0 = r['z'], ref['z']
    added = set(ADDED) | (set(T_SPECTRA) if name != EX1 else set())
    assert set(z) == set(z0) | added and not set(z0) & added
    for key in z0:
        if key in IDENTITY:
            assert str(z[key]) != str(z0[key]), key
        else:
            assert _same(z[key], z0[key]), key
    assert _same(z['K_open'], z['K'])
    assert r['man']['feedback']['zero_short_circuit'] is True
    assert 'zero short-circuit' in r['man']['feedback']['used']
    assert _failing(r['man']['verification']['gates']) == set()
    assert np.all(np.isfinite(z['dT_salt'])) and np.all(np.isfinite(z['power']))


@pytest.mark.parametrize('name', SHIPPED_NOISE)
def test_no_block_outputs_carry_no_feedback_entry(noise_runs, name):
    """Without the block: no added npz member, no manifest feedback entry
    or thermal flag, the open-loop applicability text, and the loader's
    resolved config and physics have no feedback key (the hashes are the
    pre-P2 ones)."""
    r = noise_runs[name]
    assert r['rc'] == 0
    assert not set(r['z']) & set(ADDED)
    assert 'feedback' not in r['man'] and 'feedback' not in r['cfg']
    assert 'thermal_above_omega_res' not in r['man']['flags']
    assert r['man']['applicability'] == json.loads(json.dumps(run_noise.APPLICABILITY))
    assert 'no feedback' in r['man']['applicability']['response']
    assert all('thermal_above_omega_res' not in b for b in r['man']['band_variances'])
    assert 'thermal_max' not in r['man']['verification']['gates']['backward_error']
    case = config.load_noise_sim(NOISE_DIR/f'{name}.yaml')
    assert case['feedback'] is None and 'feedback' not in case['resolved_config']
    assert case['sha256'] == hashlib.sha256(json.dumps(
        case['resolved_config'], sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


# (physics_sha256, case_sha256) of the shipped noise configs, computed by
# config.load_noise_sim on git archive exports of the named commits (the same
# values in the worktree and in exports at three other paths, so independent
# of the checkout's location): the three configs without a block at the base
# 064ef4c (equal at f64435c and 3dadd5f), the feedback example (no route) at
# f64435c (equal at 3dadd5f). A deliberate change to a shipped config or to
# what the loader hashes retargets these pins.
PINNED_HASHES = {
    EX1: ('0083b9611ce632e8fe69f9437853faec207d722b714dac081aad02c0c6bd0953',
          'e258a5f5862e120561a261710e2d6ab335c6f5f8bfbbe3407b77cbcf4ce1a8bf'),
    EX2: ('b5beb7719a811377b4e89476eb5a64383188fb0232a8ef855bddeba21926f863',
          'c0d770eae910d144645b5043c4f52df6e55b044c345d4e2bdcfa04672052f20f'),
    EX3: ('bd3ac904db6335b100945c6782561beba33d74d247a6c01c2c8a92b30043344d',
          '23aadf522204f8c4ac3e1a683e69f0cc48c7a1895f7c8de3b5950629a27f870e'),
    FBCASE: ('37b07f7de0d14b8899c721281b99c6d751f1f083b496bc404e1b5682825c761d',
             '55b54a9b9f75dc2c88c5b78ee93db22ed9b8cd4556198bd0726c41795e07ef3c'),
}


@pytest.mark.parametrize('name', list(PINNED_HASHES))
def test_shipped_config_hashes_are_the_earlier_trees(noise_runs, name):
    """Z-3's "both hashes unchanged without the block", without git (CI's
    shallow checkout skips the git-backed test below): the three shipped
    configs' physics_sha256 and case_sha256 are the base 064ef4c's, and the
    feedback example's (no route given) f64435c's, through the loader, the
    npz and the manifest."""
    phys, case_sha = PINNED_HASHES[name]
    case = config.load_noise_sim(NOISE_DIR/f'{name}.yaml')
    assert (case['physics_sha256'], case['sha256']) == (phys, case_sha)
    r = noise_runs[name]
    assert r['rc'] == 0
    assert (str(r['z']['physics_sha256']), str(r['z']['case_sha256'])) == (phys, case_sha)
    assert (r['man']['physics_sha256'], r['man']['case_sha256']) == (phys, case_sha)


def test_feedback_example_unit_texts(noise_runs):
    """The feedback example's unit texts of the added arrays, as f64435c
    writes them (without git): dT_outlet is the last node, the outlet;
    every mode is relative (delta X/X); K_open's units are K's."""
    per = ' per unit mode amplitude (delta X/X (dimensionless))'
    units = noise_runs[FBCASE]['man']['arrays']
    expected = dict(dT_salt='K (salt temperature deviation of each node)',
                    dT_graphite='K (graphite temperature deviation of each node)',
                    dT_outlet='K (salt temperature deviation of the last node, the outlet)',
                    power='dP/P0 (dimensionless, whole core)')
    for key, text in expected.items():
        assert units[key]['unit'] == [text + per]*2, key
    assert units['K_open']['unit'] == units['K']['unit']
    assert units['dT_outlet']['axes'] == ['f', 'mode']


# ------------------------------------------------- Z-3 against the base tree

def _base_tree(dest: Path, commit: str):
    """The commit's src/ and configs/ exported into dest, or None when git
    or the commit is unavailable (CI's shallow checkout)."""
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{commit}^{{commit}}'],
                           capture_output=True, timeout=60, env=_clean_env())
        if p.returncode != 0:
            return None
        top = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, timeout=60, env=_clean_env())
        if top.returncode != 0:
            return None
        tar = dest/'base.tar'
        with open(tar, 'wb') as fh:       # pathspecs are relative to -C: the top level
            p = subprocess.run(['git', '-C', top.stdout.strip(), 'archive', commit, 'src',
                                'configs'], stdout=fh, timeout=120, env=_clean_env())
        if p.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    with tarfile.open(tar) as tf:
        tf.extractall(dest/'base', filter='data')
    return dest/'base'


_CLI = ('import sys, msrnoise\n'
        'from pathlib import Path\n'
        'assert Path(msrnoise.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), '
        'msrnoise.__file__\n'
        'from msrnoise.workflows import run_noise\n'
        'sys.exit(run_noise.main(sys.argv[2:]))\n')


def _cli_run(tree: Path, src: Path, name: str, out: Path) -> int:
    env = dict(_clean_env(), PYTHONPATH=str(src))
    p = subprocess.run([sys.executable, '-c', _CLI, str(src),
                        f'configs/noise/{name}.yaml', '--output-dir', str(out)],
                       cwd=tree, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode in (0, 1), p.stderr[-3000:]
    return p.returncode


def _manifest_core(man: dict) -> dict:
    m = copy.deepcopy(man)
    for key in ('source_sha256', 'timestamp_utc', 'wall_time_s', 'platform', 'threads'):
        m.pop(key)
    m['base_case'].pop('path')
    m['artifacts_sha256'].pop('spectra.npz')        # holds source_sha256
    _mask_version(m)
    return m


VERSION_MASK = '<msrnoise version masked>'


def _mask_version(m: dict) -> None:
    """Mask the package version, and only it (owner 2026-12-04, "Mask
    msrnoise_version"): the manifest's msrnoise_version and, under a
    feedback block, the kernel record environment's msrnoise (the same
    version, feedback._environment). The keys stay; every other byte is
    compared."""
    if 'msrnoise_version' in m:
        m['msrnoise_version'] = VERSION_MASK
    env = (m.get('feedback') or {}).get('kernel_record', {}).get('environment')
    if isinstance(env, dict) and 'msrnoise' in env:
        env['msrnoise'] = VERSION_MASK


def _strip_t_spectra(man: dict) -> tuple[dict, dict]:
    """The manifest without P2b's S_T_outlet and S_T_inlet entries (arrays,
    orientation axes, the finite gate's arrays, the feedback output texts),
    and the removed entries keyed by (place, name)."""
    m = copy.deepcopy(man)
    places = [('arrays',), ('orientation', 'axes'), ('verification', 'gates', 'finite', 'arrays')]
    if 'feedback' in m:
        places.append(('feedback', 'outputs'))
    removed = {}
    for path in places:
        node = m
        for k in path:
            node = node[k]
        for key in T_SPECTRA:
            if key in node:
                removed[('.'.join(path), key)] = node.pop(key)
    return m, removed


@pytest.mark.parametrize('commit,names', [(BASE_COMMIT, SHIPPED_NOISE), (P2_FIRST, (FBCASE,))],
                         ids=['base_064ef4c_without_block', 'f64435c_feedback_example'])
def test_z3_outputs_equal_the_earlier_tree(tmp_path, commit, names):
    """Z-3, second clause, CI-shaped (each config through the CLI in its
    own interpreter, the earlier tree's src and configs from git archive,
    the same environment): the three shipped configs against the base
    064ef4c, and the feedback example (no route given) against f64435c,
    the P2 commit before the route key and the inlet mode: every npz
    member bitwise apart from source_sha256 (so case_sha256 and
    physics_sha256 too), resolved_config.json byte for byte, the manifest
    apart from source_sha256, timestamps, wall time, host, threads, the
    base case's absolute path, the npz hash and the package version
    (masked, _mask_version); exit codes equal. P2b
    (IS-1, retargeted): the feedback example adds exactly S_T_outlet and
    S_T_inlet to the npz and their entries to the manifest (arrays,
    orientation axes, the finite gate's arrays, the feedback output
    texts); the configs without a block add nothing."""
    base = _base_tree(tmp_path, commit)
    if base is None:
        pytest.skip(f'{commit[:7]} unavailable (git missing or a shallow checkout)')
    tip_src = Path(msrnoise.__file__).resolve().parents[1]
    for name in names:
        y = _yaml(NOISE_DIR/f'{name}.yaml')
        for rel in (f'noise/{name}.yaml', f'cases/{Path(y["base_case"]).name}'):
            assert (base/'configs'/rel).read_bytes() == (ROOT/'configs'/rel).read_bytes(), rel
        bc = _yaml(NOISE_DIR/y['base_case'])
        for key in ('material', 'geometry', 'detector'):
            rel = (CASE_DIR/bc[key]).resolve().relative_to((ROOT/'configs').resolve())
            assert (base/'configs'/rel).read_bytes() == (ROOT/'configs'/rel).read_bytes(), rel
        rc_b = _cli_run(base, base/'src', name, tmp_path/f'{name}-base')
        rc_t = _cli_run(ROOT, tip_src, name, tmp_path/f'{name}-tip')
        assert rc_b == rc_t == 0
        b, t = _read(tmp_path/f'{name}-base'), _read(tmp_path/f'{name}-tip')
        added = set(T_SPECTRA) if name == FBCASE else set()
        assert set(t['z']) == set(b['z']) | added and not set(b['z']) & added, name
        for key in b['z']:
            if key != 'source_sha256':
                assert _same(t['z'][key], b['z'][key]), (name, key)
        assert t['cfg_bytes'] == b['cfg_bytes'], name
        core, removed = _strip_t_spectra(_manifest_core(t['man']))
        assert core == _manifest_core(b['man']), name
        assert len(removed) == (8 if name == FBCASE else 0), (name, sorted(removed))


# ================================================================== R-3

def _set(path, value):
    def edit(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
        return d
    return edit


def _drop(path):
    def edit(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]
        return d
    return edit


_TH, _CH = ('feedback', 'thermal'), ('feedback', 'channels')
SCHEMA = 'noise_sim validation failed'
DERIV = dict(form='derivative', sigma_a_salt_per_cm_K=8.712e-7)
DENS = dict(form='density', beta_V_per_K=2.0e-4, salt_share_sigma_a=0.5)

# (id, base, block, edit, match): block None is the flowing D10 block
REFUSALS = [
    # the block's shape and unknown keys (schema)
    ('no_thermal', FLOW_1G, None, _drop(['feedback', 'thermal']), SCHEMA),
    ('no_channels', FLOW_1G, None, _drop(['feedback', 'channels']), SCHEMA),
    ('unknown_key_block', FLOW_1G, None, _set(['feedback', 'decay_heat'], True), SCHEMA),
    ('unknown_key_thermal', FLOW_1G, None, _set([*_TH, 'inlet_temperature_K'], 1.0), SCHEMA),
    ('unknown_key_channels', FLOW_1G, None, _set([*_CH, 'alpha_leakage_per_K'], 1.0e-5),
     SCHEMA),
    ('production_with_derivative_key', FLOW_1G, None,
     _set([*_CH, 'sigma_a_salt_per_cm_K'], 1.0e-7), SCHEMA),
    ('derivative_with_alpha', FLOW_1G, _block(dict(DERIV)),
     _set([*_CH, 'alpha_salt_per_K'], ALPHA_S), SCHEMA),
    ('density_with_alpha', FLOW_1G, _block(dict(DENS)),
     _set([*_CH, 'alpha_graphite_per_K'], ALPHA_G), SCHEMA),
    ('unknown_form', FLOW_1G, None, _set([*_CH, 'form'], 'leakage'), SCHEMA),
    ('production_missing_alpha', FLOW_1G, None, _drop([*_CH, 'alpha_graphite_per_K']), SCHEMA),
    ('density_missing_beta', FLOW_1G, _block(dict(DENS)), _drop([*_CH, 'beta_V_per_K']),
     SCHEMA),
    ('density_missing_sigma_a_share', FLOW_1G, _block(dict(DENS)),
     _drop([*_CH, 'salt_share_sigma_a']), SCHEMA),
    ('thermal_missing_power', FLOW_1G, None, _drop([*_TH, 'power_W']), SCHEMA),
    ('thermal_missing_gamma', FLOW_1G, None, _drop([*_TH, 'salt_power_fraction']), SCHEMA),
    ('alpha_bool', FLOW_1G, None, _set([*_CH, 'alpha_salt_per_K'], True), SCHEMA),
    ('power_string', FLOW_1G, None, _set([*_TH, 'power_W'], '8 MW'), SCHEMA),
    # R-1 values
    ('negative_power', FLOW_1G, None, _set([*_TH, 'power_W'], -1.0), SCHEMA),
    ('salt_capacity_zero', FLOW_1G, None, _set([*_TH, 'salt_heat_capacity_J_per_K'], 0.0),
     SCHEMA),
    ('salt_capacity_negative', FLOW_1G, None,
     _set([*_TH, 'salt_heat_capacity_J_per_K'], -1.8e+6), SCHEMA),
    ('graphite_capacity_zero', FLOW_1G, None,
     _set([*_TH, 'graphite_heat_capacity_J_per_K'], 0.0), SCHEMA),
    ('graphite_capacity_negative', FLOW_1G, None,
     _set([*_TH, 'graphite_heat_capacity_J_per_K'], -6.444e+6), SCHEMA),
    ('power_list', FLOW_1G, None, _set([*_TH, 'power_W'], [P0]), SCHEMA),
    ('conductance_negative', FLOW_1G, None, _set([*_TH, 'conductance_W_per_K'], -1.0), SCHEMA),
    ('gamma_below_0', FLOW_1G, None, _set([*_TH, 'salt_power_fraction'], -0.1), SCHEMA),
    ('gamma_above_1', FLOW_1G, None, _set([*_TH, 'salt_power_fraction'], 1.5), SCHEMA),
    ('r_T_below_0', FLOW_1G, None, _set([*_TH, 'loop_return_fraction_T'], -0.1), SCHEMA),
    ('r_T_above_1', FLOW_1G, None, _set([*_TH, 'loop_return_fraction_T'], 1.5), SCHEMA),
    ('density_share_above_1', FLOW_1G, _block(dict(DENS)),
     _set([*_CH, 'salt_share_sigma_a'], 1.5), SCHEMA),
    ('density_share_list_below_0', FLOW_2G, _block(dict(DENS)),
     _set([*_CH, 'salt_share_nu_sigma_f'], [1.0, -0.5]), SCHEMA),
    # the sink
    ('stagnant_without_sink', SEED, None, None, 'sink_conductance_W_per_K'),
    ('stagnant_sink_zero', SEED, _block(sink_conductance_W_per_K=KS),
     _set([*_TH, 'sink_conductance_W_per_K'], 0.0), SCHEMA),
    ('stagnant_sink_negative', SEED, _block(sink_conductance_W_per_K=KS),
     _set([*_TH, 'sink_conductance_W_per_K'], -KS), SCHEMA),
    ('flowing_with_sink', FLOW_1G, None, _set([*_TH, 'sink_conductance_W_per_K'], KS),
     'sink_conductance_W_per_K'),
    # nodes
    ('nodes_2', FLOW_1G, None, _set([*_TH, 'nodes'], 2), SCHEMA),
    ('nodes_0', FLOW_1G, None, _set([*_TH, 'nodes'], 0), SCHEMA),
    ('nodes_true', FLOW_1G, None, _set([*_TH, 'nodes'], True), SCHEMA),
    ('nodes_cell', FLOW_1G, None, _set([*_TH, 'nodes'], 'cell'), SCHEMA),
    ('nodes_one_edge', FLOW_1G, None, _set([*_TH, 'nodes'], [50.0]), SCHEMA),
    ('nodes_edge_string', FLOW_1G, None, _set([*_TH, 'nodes'], [0.0, '50', 100.0]), SCHEMA),
    ('edge_off_face', FLOW_1G, None, _set([*_TH, 'nodes'], [0.0, 50.1, 100.0]), 'cell face'),
    ('edge_off_face_far_from_tolerance', FLOW_1G, None,
     _set([*_TH, 'nodes'], [0.0, 50.0+1.0e-8, 100.0]), 'cell face'),
    ('edges_decreasing', FLOW_1G, None, _set([*_TH, 'nodes'], [0.0, 60.0, 40.0, 100.0]),
     'increasing'),
    ('edges_repeated', FLOW_1G, None, _set([*_TH, 'nodes'], [0.0, 50.0, 50.0, 100.0]),
     'increasing'),
    ('edges_not_from_0', FLOW_1G, None, _set([*_TH, 'nodes'], [12.5, 100.0]), 'start at 0'),
    ('edges_not_to_L', FLOW_1G, None, _set([*_TH, 'nodes'], [0.0, 50.0]), 'end at L'),
    ('edges_beyond_L', FLOW_1G, None, _set([*_TH, 'nodes'], [0.0, 50.0, 200.0]), 'cell face'),
    ('stagnant_edge_off_face', SEED, _block(sink_conductance_W_per_K=KS),
     _set([*_TH, 'nodes'], [0.0, 10.0, 100.0]), 'cell face'),
    # per-group lists
    ('derivative_two_values_1g', FLOW_1G, _block(dict(DERIV)),
     _set([*_CH, 'sigma_a_salt_per_cm_K'], [1.0e-7, 1.0e-7]), '2 values for a 1-group'),
    ('derivative_one_value_2g', FLOW_2G, _block(dict(DERIV)),
     _set([*_CH, 'nu_sigma_f_graphite_per_cm_K'], [1.0e-7]), '1 values for a 2-group'),
    ('derivative_three_values_2g', FLOW_2G, _block(dict(DERIV)),
     _set([*_CH, 'sigma_a_graphite_per_cm_K'], [1.0e-7]*3), '3 values for a 2-group'),
    ('derivative_empty_list', FLOW_1G, _block(dict(DERIV)),
     _set([*_CH, 'nu_sigma_f_salt_per_cm_K'], []), SCHEMA),
    ('density_share_list_2g_wrong_length', FLOW_2G, _block(dict(DENS)),
     _set([*_CH, 'salt_share_nu_sigma_f'], [1.0]), '1 values for a 2-group'),
    ('density_share_list_1g_wrong_length', FLOW_1G, _block(dict(DENS)),
     _set([*_CH, 'salt_share_sigma_a'], [0.5, 0.5]), '2 values for a 1-group'),
    # the frequency grid (omega > 0) keeps its own rule with a block
    ('omega_zero', FLOW_1G, None, lambda d: _set(['frequency', 'min'], 0.0)(d), None),
]


def _refusal_doc(base, block, edit) -> dict:
    d = _doc(base, copy.deepcopy(_block() if block is None else block))
    return edit(d) if edit is not None else d


@pytest.mark.parametrize('rid,base,block,edit,match', REFUSALS, ids=[r[0] for r in REFUSALS])
def test_r3_refusals_are_config_errors_and_exit_2(tmp_path, rid, base, block, edit, match):
    """R-3: refused at load (ConfigError, the cause named), and through
    run_noise.main exit 2 with nothing written."""
    p = _write(tmp_path, _refusal_doc(base, block, edit))
    with pytest.raises(config.ConfigError, match=match):
        config.load_noise_sim(p)
    out = tmp_path/'out'
    assert _main(p, out) == 2
    assert not out.exists()


@pytest.mark.parametrize('text,value', [('8.0e6', None), ('8.0e+6', 8.0e+6), ('8000000', 8.0e+6)])
def test_r3_unsigned_exponent_string_is_refused(tmp_path, text, value):
    """`power_W: 8.0e6` is a YAML string: refused (ConfigError, exit 2);
    8.0e+6 and the integer 8000000 load as the float 8.0e+6."""
    good = yaml.safe_dump(_doc(FLOW_1G, _block()), sort_keys=False)
    assert 'power_W: 8000000.0' in good
    p = tmp_path/'c.yaml'
    p.write_text(good.replace('power_W: 8000000.0', f'power_W: {text}'))
    if value is None:
        with pytest.raises(config.ConfigError, match=SCHEMA):
            config.load_noise_sim(p)
        out = tmp_path/'out'
        assert _main(p, out) == 2 and not out.exists()
    else:
        t = config.load_noise_sim(p)['feedback']['thermal']['power_W']
        assert t == value and type(t) is float


@pytest.mark.parametrize('key,text', [('power_W: 8000000.0', 'power_W: .inf'),
                                      ('alpha_salt_per_K: -8.712e-05', 'alpha_salt_per_K: .nan'),
                                      ('conductance_W_per_K: 36000.0',
                                       'conductance_W_per_K: -.inf')])
def test_r3_non_finite_values_are_refused(tmp_path, key, text):
    good = yaml.safe_dump(_doc(FLOW_1G, _block()), sort_keys=False)
    assert key in good
    p = tmp_path/'c.yaml'
    p.write_text(good.replace(key, text))
    with pytest.raises(config.ConfigError):
        config.load_noise_sim(p)
    out = tmp_path/'out'
    assert _main(p, out) == 2 and not out.exists()


# ------------------------------------------------------- loader acceptance

def test_defaults_are_resolved_and_hashed_as_explicit_values(tmp_path):
    """loop_return_fraction_T 0.0, nodes 1, sink None (flowing), the
    derivative coefficients 0.0 and the nu_sigma_f share 1.0 are resolved;
    a block stating the defaults has the same physics and case hashes."""
    implicit = config.load_noise_sim(_write(tmp_path, _doc(FLOW_1G, _block()), 'a.yaml'))
    explicit = config.load_noise_sim(_write(
        tmp_path, _doc(FLOW_1G, _block(loop_return_fraction_T=0.0, nodes=1)), 'b.yaml'))
    th = implicit['feedback']['thermal']
    assert th == dict(power_W=P0, salt_heat_capacity_J_per_K=MF,
                      graphite_heat_capacity_J_per_K=MG, conductance_W_per_K=HA,
                      salt_power_fraction=GAMMA, loop_return_fraction_T=0.0,
                      sink_conductance_W_per_K=None, nodes=1)
    assert implicit['resolved_config']['feedback'] == implicit['feedback']
    assert implicit['physics_sha256'] == explicit['physics_sha256']
    assert implicit['sha256'] == explicit['sha256']
    der = config.load_noise_sim(_write(tmp_path, _doc(FLOW_2G, _block(dict(form='derivative'))),
                                       'c.yaml'))['feedback']['channels']
    assert der == dict(form='derivative', sigma_a_salt_per_cm_K=0.0,
                       sigma_a_graphite_per_cm_K=0.0, nu_sigma_f_salt_per_cm_K=0.0,
                       nu_sigma_f_graphite_per_cm_K=0.0)
    den = config.load_noise_sim(_write(tmp_path, _doc(FLOW_2G, _block(dict(DENS))),
                                       'd.yaml'))['feedback']['channels']
    assert den == dict(form='density', beta_V_per_K=2.0e-4, salt_share_sigma_a=0.5,
                       salt_share_nu_sigma_f=1.0)
    st = config.load_noise_sim(_write(tmp_path, _doc(SEED, _block(sink_conductance_W_per_K=KS)),
                                      'e.yaml'))['feedback']['thermal']
    assert st['sink_conductance_W_per_K'] == KS


def test_accepted_node_forms(tmp_path):
    """nodes 1.0 resolves to 1; edges on faces load (also a non-integer
    face, 12.5 cm on 512 cells, and a face within 1e-12 L = 1e-10 cm, at
    1e-12 cm); edges are kept as floats."""
    def nodes(value, name):
        return config.load_noise_sim(_write(
            tmp_path, _doc(FLOW_1G, _block(nodes=value)), name))['feedback']['thermal']['nodes']
    assert nodes(1.0, 'a.yaml') == 1
    assert nodes('cells', 'b.yaml') == 'cells'
    assert nodes([0.0, 12.5, 100.0], 'c.yaml') == [0.0, 12.5, 100.0]
    assert nodes([0, 50, 100], 'd.yaml') == [0.0, 50.0, 100.0]
    got = nodes([0.0, 50.0+1.0e-12, 100.0], 'e.yaml')
    assert got[1] == 50.0+1.0e-12


THERMAL_EDITS = [
    ('power', _set([*_TH, 'power_W'], 4.0e+6)),
    ('salt_capacity', _set([*_TH, 'salt_heat_capacity_J_per_K'], 2.0e+6)),
    ('graphite_capacity', _set([*_TH, 'graphite_heat_capacity_J_per_K'], 6.0e+6)),
    ('conductance', _set([*_TH, 'conductance_W_per_K'], 3.0e+4)),
    ('gamma', _set([*_TH, 'salt_power_fraction'], 0.9)),
    ('r_T', _set([*_TH, 'loop_return_fraction_T'], 0.5)),
    ('nodes_cells', _set([*_TH, 'nodes'], 'cells')),
    ('nodes_edges', _set([*_TH, 'nodes'], [0.0, 50.0, 100.0])),
    ('alpha_salt', _set([*_CH, 'alpha_salt_per_K'], -8.0e-5)),
    ('alpha_graphite', _set([*_CH, 'alpha_graphite_per_K'], -6.0e-5)),
    ('form', _set(['feedback', 'channels'], dict(form='derivative',
                                                 sigma_a_salt_per_cm_K=8.712e-7))),
    ('no_block', _drop(['feedback'])),
]


@pytest.mark.parametrize('eid,edit', THERMAL_EDITS, ids=[e[0] for e in THERMAL_EDITS])
def test_every_block_value_changes_both_hashes(tmp_path, eid, edit):
    """physics_sha256 and case_sha256 cover every value of the block (and
    its presence); case_sha256 is the hash of the resolved config."""
    a = config.load_noise_sim(_write(tmp_path, _doc(FLOW_1G, _block()), 'a.yaml'))
    b = config.load_noise_sim(_write(tmp_path, edit(_doc(FLOW_1G, _block())), 'b.yaml'))
    assert a['physics_sha256'] != b['physics_sha256']
    assert a['sha256'] != b['sha256']
    for c in (a, b):
        assert c['sha256'] == hashlib.sha256(json.dumps(
            c['resolved_config'], sort_keys=True, separators=(',', ':'),
            allow_nan=False).encode()).hexdigest()


def test_derivative_per_group_values_keep_their_keys(tmp_path):
    """Each derivative coefficient lands under its own key, per group."""
    ch = dict(form='derivative', sigma_a_salt_per_cm_K=[1.0e-7, 2.0e-7],
              sigma_a_graphite_per_cm_K=3.0e-7, nu_sigma_f_salt_per_cm_K=[4.0e-7, 5.0e-7],
              nu_sigma_f_graphite_per_cm_K=6.0e-7)
    got = config.load_noise_sim(_write(tmp_path, _doc(FLOW_2G, _block(dict(ch)))))
    assert got['feedback']['channels'] == ch


# ================================================================== gates

def _gate_arrays(z) -> dict:
    keys = ('omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd', 'coherence', 'phase', 'y0',
            'backward_error', 'band_variance') + NUMERIC_ADDED
    return {k: np.array(z[k]) for k in keys}


def test_gates_on_the_clean_feedback_arrays(noise_runs):
    a = _gate_arrays(noise_runs[FBCASE]['z'])
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == set()
    assert set(g['finite']['arrays']) >= set(NUMERIC_ADDED)
    assert g['backward_error']['thermal_max'] == float(a['thermal_backward_error'].max())


@pytest.mark.parametrize('key', NUMERIC_ADDED)
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_finite_gate_covers_every_added_array(noise_runs, key, bad):
    """A non-finite entry in any added numeric array fails the finiteness
    gate at its omega."""
    a = _gate_arrays(noise_runs[FBCASE]['z'])
    a[key][7].flat[0] = bad
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert 'finite' in _failing(g) and g['finite']['arrays'][key] is False
    assert g['finite']['failing_omega_rad_s'] == [float(a['omega_rad_s'][7])]
    assert run_noise.gate_passed({'gates': g}) is False


def test_backward_error_gate_judges_the_thermal_rows(noise_runs):
    """thermal_backward_error <= max_backward_error, bound inclusive: a
    value at the bound passes, a value above fails at its omega (the
    neutron backward error unchanged), and a NaN fails."""
    z = noise_runs[FBCASE]['z']
    a = _gate_arrays(z)
    a['thermal_backward_error'][3, 1] = 5.0e-11
    assert float(a['backward_error'].max()) < 1e-13
    assert _failing(run_noise.evaluate_gates(a, 5.0e-11)) == set()
    g = run_noise.evaluate_gates(a, 5.0e-11*(1-1e-12))
    assert _failing(g) == {'backward_error'}
    assert g['backward_error']['failing_omega_rad_s'] == [float(z['omega_rad_s'][3])]
    a['thermal_backward_error'][3, 1] = 2.0e-10
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == {'backward_error'}
    assert g['backward_error']['thermal_max'] == 2.0e-10
    assert g['backward_error']['max'] == float(z['backward_error'].max())
    a = _gate_arrays(z)
    a['thermal_backward_error'][5, 0] = np.nan
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert {'finite', 'backward_error'} <= _failing(g)
    assert g['backward_error']['failing_omega_rad_s'] == [float(z['omega_rad_s'][5])]


def test_gates_without_feedback_arrays_are_unchanged(noise_runs):
    """Without the added arrays the gates judge the open-loop set only."""
    z = noise_runs[EX2]['z']
    a = {k: np.array(z[k]) for k in ('omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd',
                                     'coherence', 'phase', 'y0', 'backward_error',
                                     'band_variance')}
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == set() and set(g['finite']['arrays']) == {
        'K', 'S_q', 'S_e', 'S_y', 'apsd', 'phase', 'y0', 'backward_error', 'band_variance'}
    assert 'thermal_max' not in g['backward_error']


@pytest.mark.parametrize('key,value,gate', [('dT_graphite', np.nan, 'finite'),
                                            ('power', np.inf, 'finite'),
                                            ('thermal_backward_error', 1.0e-6, 'backward_error')])
def test_cli_exits_1_on_a_feedback_gate_failure(tmp_path, monkeypatch, capsys, key, value, gate):
    """A bad added value from feedback.kernel: exit 1 with the three
    outputs written, the gate failing at that omega; the summary names the
    feedback route."""
    orig = fb.kernel

    def bad(*args, **kwargs):
        kr = orig(*args, **kwargs)
        kr[key] = np.array(kr[key])
        kr[key][2].flat[0] = value
        return kr
    monkeypatch.setattr(fb, 'kernel', bad)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, _doc(FLOW_1G, _block(nodes='cells'))), out) == 1
    assert {p.name for p in out.iterdir()} == OUTPUTS
    r = _read(out)
    gates = r['man']['verification']['gates']
    assert gate in _failing(gates)
    assert gates[gate]['failing_omega_rad_s'] == [float(r['z']['omega_rad_s'][2])]
    assert r['man']['verification_passed'] is False
    assert 'feedback: augmented' in capsys.readouterr().out


# ============================================================== fallback

FALLBACK_FORMS = [('route_absent', None, False), ('route_loop', 'loop', False),
                  ('route_loop_inlet', 'loop', True)]


def test_a_singular_dense_solve_of_route_loop_is_a_nan_row(tmp_path, monkeypatch):
    """REV-f64435c0-304: route 'loop' solves small dense systems with numpy.linalg.solve, whose
    LinAlgError is a ValueError. One singular system at one omega: exit 1, the three files, a
    NaN row there with 'LinAlgError: Singular matrix' in the manifest, and every other row that
    of the clean run bit for bit."""
    d = _doc(FLOW_1G, dict(_block(nodes='cells'), route='loop'))
    p = _write(tmp_path, d)
    assert _main(p, tmp_path/'ref') == 0
    z0 = _read(tmp_path/'ref')['z']
    bad = float(z0['omega_rad_s'][2])
    orig = fb._augmented

    def wrapped(st, w):
        if float(w) == bad:
            np.linalg.solve(np.zeros((2, 2)), np.ones(2))
        return orig(st, w)
    monkeypatch.setattr(fb, '_augmented', wrapped)
    out = tmp_path/'out'
    assert _main(p, out) == 1
    assert {f.name for f in out.iterdir()} == OUTPUTS
    r = _read(out)
    z, failed = r['z'], np.arange(5) == 2
    assert _same(z['solve_failed'], failed)
    for key in ('K', 'backward_error') + NUMERIC_ADDED:
        assert np.all(np.isnan(z[key][failed])), key
        assert _same(z[key][~failed], z0[key][~failed]), key
    assert r['man']['flags']['solve_failed']['errors'] == [
        dict(omega_rad_s=bad, error='LinAlgError: Singular matrix')]


@pytest.mark.parametrize('fid,route,inlet', FALLBACK_FORMS, ids=[f[0] for f in FALLBACK_FORMS])
def test_fallback_omega_by_omega_with_a_feedback_block(tmp_path, monkeypatch, fid, route, inlet):
    """A closed-loop solve failing at two omegas (one below, one above
    omega_T): the whole-grid call fails, the grid is solved omega by omega
    with feedback.kernel, the failing rows are NaN in K and every added
    numeric array, every other row is bitwise that of the clean run, the
    D7 flag of every row (the failing ones included) is the grid's, the
    manifest names the solve, and the run exits 1. With ``route: loop``
    (also with the inlet mode as mode 1 of [A, T_in, F]) the per-omega
    solves take that route: the solved rows are the clean loop run's bit
    for bit (which differ from the augmented route's) and the manifest
    records route and used 'loop'. Both routes factor the block that
    feedback._augmented assembles, so one injected failure serves both."""
    block = _block(nodes='cells') if route is None else dict(_block(nodes='cells'), route=route)
    d = _doc(FLOW_1G, block, fmin=1.0e-1, fmax=1.0e+2, n=6)
    if inlet:
        d['modes'].insert(1, dict(INLET))
        d['source_csd']['level'] = [1.0e-6, 0.0, 1.0e-6]
    p = _write(tmp_path, d)
    ref = tmp_path/'ref'
    assert _main(p, ref) == 0
    r0 = _read(ref)
    z0 = r0['z']
    used = 'augmented' if route is None else route
    assert r0['man']['feedback']['route'] == r0['man']['feedback']['used'] == used
    if route is not None:          # the bitwise row checks below can tell the routes apart
        d_aug = copy.deepcopy(d)
        del d_aug['feedback']['route']
        assert _main(_write(tmp_path, d_aug, 'aug.yaml'), tmp_path/'aug') == 0
        k_aug = _read(tmp_path/'aug')['z']['K']
        assert not np.array_equal(z0['K'][[0, 2, 4, 5]], k_aug[[0, 2, 4, 5]])
    om_t = _d7(FLOW_1G, 100.0/512)
    flags = z0['omega_rad_s'] > om_t
    assert list(flags) == [False, False, True, True, True, True]
    bad = {float(z0['omega_rad_s'][1]), float(z0['omega_rad_s'][3])}
    orig = fb._augmented

    def wrapped(st, w):
        if float(w) in bad:
            raise FloatingPointError('injected closed-loop failure')
        return orig(st, w)
    monkeypatch.setattr(fb, '_augmented', wrapped)
    out = tmp_path/'out'
    assert _main(p, out) == 1
    r = _read(out)
    z, man = r['z'], r['man']
    failed = np.isin(np.arange(6), [1, 3])
    assert _same(z['solve_failed'], failed)
    for key in ('K', 'backward_error') + NUMERIC_ADDED:
        assert np.all(np.isnan(z[key][failed])), key
        assert _same(z[key][~failed], z0[key][~failed]), key
    assert _same(z['thermal_above_omega_res'], flags)
    assert _same(z['thermal_above_omega_res'], z0['thermal_above_omega_res'])
    sf = man['flags']['solve_failed']
    assert sf['count'] == 2 and sorted(sf['omega_rad_s']) == sorted(bad)
    rec = man['feedback']['kernel_record']
    assert 'omega by omega' in rec['solved']
    assert rec['route'] == rec['used'] == used
    assert man['feedback']['route'] == man['feedback']['used'] == used
    if inlet:
        assert list(z['mode_names']) == ['A', 'T_in', 'F']
        assert np.all(z['K_open'][~failed][:, :, 1] == 0)
    assert rec['flags']['thermal_above_count'] == 4
    assert man['flags']['thermal_above_omega_res']['count'] == 4
    assert sorted(man['verification']['gates']['finite']['failing_omega_rad_s']) == sorted(bad)
    assert man['verification_passed'] is False


# ======================================================= every noise case

def test_every_configs_noise_case_runs(noise_runs):
    """Every configs/noise/ case exits 0 with every gate passing (the CI
    windows case, the two other shipped examples and the feedback
    example)."""
    assert {EX1, EX2, EX3, FBCASE} <= set(noise_runs)
    for name, r in noise_runs.items():
        assert r['rc'] == 0, name
        assert _failing(r['man']['verification']['gates']) == set(), name


# ============================================ route and inlet-temperature mode

INLET = dict(name='T_in', description='inlet salt temperature, 1 K per unit amplitude',
             kind='inlet_temperature')


def _inlet_example(route=None, channels=None, nodes='cells') -> dict:
    """The feedback example with the inlet mode between its two modes
    (source level 0 on the inlet's row and column)."""
    d = _yaml(NOISE_DIR/f'{FBCASE}.yaml')
    d['base_case'] = str((NOISE_DIR/d['base_case']).resolve())
    d['modes'].insert(1, dict(INLET))
    d['source_csd']['level'] = [1.0e-6, 0.0, 1.0e-6]
    d['feedback']['thermal']['nodes'] = nodes
    if channels is not None:
        d['feedback']['channels'] = channels
    if route is not None:
        d['feedback']['route'] = route
    return d


def _inlet_small(base=FLOW_1G, **over) -> dict:
    """The small doc with the inlet mode as mode 1 of [A, T_in, F]."""
    block = _block(sink_conductance_W_per_K=KS) if base == SEED else _block(nodes='cells')
    d = _doc(base, block)
    d['modes'].insert(1, dict(INLET))
    d['source_csd']['level'] = [1.0e-6, 0.0, 1.0e-6]
    d.update(over)
    return d


@pytest.fixture(scope='module')
def inlet_runs(tmp_path_factory, systems, w1_direct):
    """The inlet example (D10, cells) run with the route absent and with
    route loop, each beside feedback.kernel called directly with the modes
    [A_uniform, inlet_temperature_mode('T_in'), A_advected] and that route;
    and the zero-coefficient inlet examples on cells and on one node."""
    out = {}
    m = w1_direct['modes']
    modes = [m[0], fb.inlet_temperature_mode('T_in'), m[1]]
    omega = np.geomspace(1.0e-2, 1.0e+3, 51)
    for key, route in (('augmented', None), ('loop', 'loop')):
        tmp = tmp_path_factory.mktemp(f'inlet_{key}')
        rc = _main(_write(tmp, _inlet_example(route)), tmp/'out')
        kr = fb.kernel(systems[FLOW_1G], w1_direct['model'], modes, w1_direct['dets'], omega,
                       route=key)
        out[key] = dict(rc=rc, kr=kr, out=tmp/'out', **_read(tmp/'out'))
    for key, nodes in (('zero_cells', 'cells'), ('zero_lumped', 1)):
        tmp = tmp_path_factory.mktemp(f'inlet_{key}')
        rc = _main(_write(tmp, _inlet_example(channels=_production(0.0, 0.0), nodes=nodes)),
                   tmp/'out')
        out[key] = dict(rc=rc, out=tmp/'out', **_read(tmp/'out'))
    return out


@pytest.mark.parametrize('route', ['augmented', 'loop'])
def test_inlet_column_equals_a_direct_feedback_kernel_call(inlet_runs, route):
    """The inlet mode through run_noise (route absent: augmented; route
    loop): K, K_open, the temperatures, the power and both backward errors
    equal feedback.kernel with the same route and mode order, bit for bit;
    the inlet column of K_open is exactly 0 (no open-loop forcing), that of
    K is not; the manifest names the route solved."""
    r = inlet_runs[route]
    z, kr = r['z'], r['kr']
    assert r['rc'] == 0 and _failing(r['man']['verification']['gates']) == set()
    assert list(z['mode_names']) == ['A_uniform', 'T_in', 'A_advected']
    for key in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                'thermal_backward_error', 'backward_error', 'y0', 'advected_above_omega_res',
                'below_verified_band', 'above_verified_band'):
        assert _same(z[key], kr[key]), key
    assert np.all(z['K_open'][:, :, 1] == 0) and np.all(z['K'][:, :, 1] != 0)
    assert not np.any(z['advected_above_omega_res'][:, 1])
    f = r['man']['feedback']
    assert f['route'] == route and f['used'] == route and f['zero_short_circuit'] is False
    assert ('route' in f['config']) is (route == 'loop')


def test_route_loop_solves_the_same_closed_loop(inlet_runs):
    """Routes A and B solve the same closed loop: not the same bits, the
    same kernel within 1e-8 of its largest modulus per omega."""
    a, b = inlet_runs['augmented']['z'], inlet_runs['loop']['z']
    assert not np.array_equal(a['K'], b['K'])
    for k in range(a['K'].shape[0]):
        assert float(np.abs(a['K'][k]-b['K'][k]).max()/np.abs(a['K'][k]).max()) <= 1e-8


@pytest.mark.parametrize('route', ['augmented', 'loop'])
def test_inlet_mode_heat_balance(inlet_runs, route):
    """D3 summed over the nodes with dT_in = 1 K entering the first salt
    node through Wc T_{-1} (the inlet column) and r_T = 0 (1e-11)."""
    z = inlet_runs[route]['z']
    assert _balance(z, FLOW_1G, _faces(FLOW_1G), 0.0, inlet=(1,)) <= BALANCE_RTOL


def test_inlet_mode_adds_nothing_to_the_spectra(noise_runs, inlet_runs):
    """The inlet's source row and column are exactly 0, so S_y, and the
    other modes' K columns, are those of the example without the inlet mode
    (1e-13 of the largest modulus per omega)."""
    z, z0 = inlet_runs['augmented']['z'], noise_runs[FBCASE]['z']
    assert np.all(z['S_q'][:, 1, :] == 0) and np.all(z['S_q'][:, :, 1] == 0)
    assert _same(z['S_q'], spectra.white_csd(z['f_hz'], np.array([1.0e-6, 0.0, 1.0e-6]),
                                             'Hz', 'one'))
    for k in range(z['K'].shape[0]):
        for a, b in ((z['S_y'][k], z0['S_y'][k]), (z['K'][k][:, [0, 2]], z0['K'][k])):
            assert float(np.abs(a-b).max()/np.abs(b).max()) <= 1e-13


def test_inlet_forcing_record(noise_runs, inlet_runs):
    """forcing_max_abs: the inlet mode has no neutron or precursor forcing
    (null) and records thermal_inlet, the forcing of the first salt node's
    row per K, Wc/(w_0 M_f) = u/l_0 (512 cells: 102.4 /s; one node: u/L =
    0.2 /s); the other modes keep their neutron record; the definition
    names thermal_inlet only when an inlet mode is present."""
    u = _base_parts(FLOW_1G)['material']['medium']['u']
    for key, l0 in (('augmented', 100.0/512), ('zero_lumped', 100.0)):
        rec = inlet_runs[key]['man']['forcing_max_abs']
        t = rec['per_mode']['T_in']
        assert t['neutron'] is None and t['precursor'] is None
        assert len(t['thermal_inlet']) == 51
        assert all(v == pytest.approx(u/l0, rel=1e-13) for v in t['thermal_inlet'])
        for name in ('A_uniform', 'A_advected'):
            assert 'thermal_inlet' not in rec['per_mode'][name]
            assert len(rec['per_mode'][name]['neutron']) == 51
        assert 'thermal_inlet' in rec['definition']
    assert 'thermal_inlet' not in noise_runs[FBCASE]['man']['forcing_max_abs']['definition']


INLET_TEXT = 'K (inlet salt temperature deviation dT_in)'      # REV-35dbc00-01: one text
REL_TEXT = 'delta X/X (dimensionless)'
OWN_TEXT = 'delta y / y0 (dimensionless; y0 the same functional of phi0)'


@pytest.mark.parametrize('key', ['augmented', 'loop', 'zero_lumped'])
def test_inlet_units_and_records(inlet_runs, key):
    """The inlet mode's amplitude unit has one text, 'K (inlet salt
    temperature deviation dT_in)' (REV-35dbc00-01, 37f5985), exactly, in
    K and K_open (its column only; the relative columns keep 'delta X/X
    (dimensionless)'), S_q, the temperature, outlet and power arrays and its
    manifest mode record's amplitude_unit_text; on both routes and in the
    zero short-circuit. The manifest and the resolved config record its
    kind."""
    man, cfg = inlet_runs[key]['man'], inlet_runs[key]['cfg']
    units = man['arrays']
    texts = [REL_TEXT, INLET_TEXT, REL_TEXT]
    assert [d['unit'] for d in man['detectors']] == [OWN_TEXT, OWN_TEXT]
    k_units = [[f'({OWN_TEXT}) per unit mode amplitude ({t})' for t in texts]]*2
    assert units['K']['unit'] == k_units
    assert units['K_open']['unit'] == k_units
    assert units['S_q']['unit'] == [[f'({a}) x ({b}) per Hz (one-sided)' for b in texts]
                                    for a in texts]
    for name, text in (('dT_salt', 'K (salt temperature deviation of each node)'),
                       ('dT_graphite', 'K (graphite temperature deviation of each node)'),
                       ('dT_outlet', 'K (salt temperature deviation of the last node, the outlet)'),
                       ('power', 'dP/P0 (dimensionless, whole core)')):
        assert units[name]['unit'] == [f'{text} per unit mode amplitude ({t})' for t in texts], name
    assert [m['amplitude_unit_text'] for m in man['modes']] == texts
    mode = man['modes'][1]
    assert mode['name'] == 'T_in' and mode['kind'] == 'inlet_temperature'
    assert mode['amplitude_unit'] == 'K' and mode['terms'] == []
    assert cfg['modes'][1] == INLET


def test_zero_block_with_inlet_on_one_node_matches_the_open_loop(noise_runs, inlet_runs):
    """A zero-coefficient block with the inlet mode on one node exits 0:
    the inlet column of K is exactly 0 (zero short-circuit) and the other
    columns are the CI windows case's K bit for bit."""
    r = inlet_runs['zero_lumped']
    z = r['z']
    assert r['rc'] == 0 and r['man']['feedback']['zero_short_circuit'] is True
    assert np.all(z['K'][:, :, 1] == 0)
    assert _same(np.ascontiguousarray(z['K'][:, :, [0, 2]]), noise_runs[EX2]['z']['K'])
    assert np.all(z['dT_outlet'][:, 1] != 0)


def test_zero_block_with_inlet_on_cells_exits_1(inlet_runs):
    """Owner rule (2026-10-29, "Keep the gate, exit 1"): a zero-coefficient
    block with the inlet mode on cells fails the backward-error gate on the
    inlet column's thermal rows (the zero short-circuit's thermal solve,
    whose downstream salt temperature decays below the representable range
    at high omega): exit 1 with the outputs written. Pinned far from the
    1e-10 bound only: the inlet column fails at the four grid points from
    501 rad/s to 1000 rad/s (>= 0.5; 1.0-1.41 seen), every omega up to 316
    rad/s and the two relative-absorption columns stay below 1e-11 (2.6e-12
    seen); 398 rad/s (1.10e-10 seen, on both OpenBLAS kernels) is not
    pinned. K's inlet column is exactly 0."""
    r = inlet_runs['zero_cells']
    z, gates = r['z'], r['man']['verification']['gates']
    assert r['rc'] == 1 and {p.name for p in r['out'].iterdir()} == OUTPUTS
    assert _failing(gates) == {'backward_error'}
    om, tbe = z['omega_rad_s'], z['thermal_backward_error']
    fail = set(gates['backward_error']['failing_omega_rad_s'])
    high = om > 450.0
    assert high.sum() == 4 and om[-1] == 1000.0
    assert np.all(tbe[high, 1] >= 0.5) and {float(w) for w in om[high]} <= fail
    low = om <= 316.3
    assert np.all(tbe[low] <= 1e-11) and not fail & {float(w) for w in om[low]}
    assert np.all(tbe[:, [0, 2]] <= 1e-11)
    assert np.all(z['backward_error'] <= 1e-11)
    assert fail <= {float(w) for w in om[om > 316.3]}
    assert np.all(z['K'][:, :, 1] == 0)


# ------------------------------------------------------------ route hashes

def test_route_is_hashed_only_when_given(tmp_path):
    """No route: the resolved block has no route key (the f64435c hashes);
    route augmented given: hashed (both hashes change) and the outputs are
    those of the absent route bit for bit; route loop: a third physics
    hash."""
    absent = config.load_noise_sim(_write(tmp_path, _doc(FLOW_1G, _block()), 'a.yaml'))
    aug_d = _doc(FLOW_1G, dict(_block(), route='augmented'))
    aug = config.load_noise_sim(_write(tmp_path, aug_d, 'b.yaml'))
    loop = config.load_noise_sim(_write(tmp_path, _doc(FLOW_1G, dict(_block(), route='loop')),
                                        'c.yaml'))
    assert set(absent['feedback']) == {'thermal', 'channels'}
    assert 'route' not in absent['resolved_config']['feedback']
    assert aug['feedback']['route'] == 'augmented' and loop['feedback']['route'] == 'loop'
    hashes = [(c['physics_sha256'], c['sha256']) for c in (absent, aug, loop)]
    assert len({h[0] for h in hashes}) == 3 and len({h[1] for h in hashes}) == 3
    za, zb = tmp_path/'oa', tmp_path/'ob'
    assert _main(tmp_path/'a.yaml', za) == 0 and _main(tmp_path/'b.yaml', zb) == 0
    a, b = _read(za)['z'], _read(zb)['z']
    for key in a:
        if key not in IDENTITY:
            assert _same(a[key], b[key]), key


# --------------------------------------------------------------- refusals

def _lvl(level, **extra):
    def edit(d):
        d['source_csd'] = dict(d['source_csd'], level=level, **extra)
        return d
    return edit


def _explicit(values, values_imag=None):
    def edit(d):
        d['source_csd'] = dict(kind='explicit', unit=dict(per='Hz', sides='one'), values=values)
        if values_imag is not None:
            d['source_csd']['values_imag'] = values_imag
        return d
    return edit


def _two_modes(d):
    """[A, T_in] (inlet second), level [1e-6, 0]."""
    d['modes'] = d['modes'][:2]
    d['source_csd']['level'] = [1.0e-6, 0.0]
    return d


def _inlet_only(d):
    d['modes'] = [dict(INLET)]
    d['source_csd']['level'] = 0.0
    return d


_M0 = [[1.0e-6, 0.0], [0.0, 0.0]]
_MZ = [[0.0, 0.0], [0.0, 0.0]]
INLET_REFUSALS = [
    ('stagnant_base', SEED, None, 'needs a flowing base case'),
    ('no_feedback_block', FLOW_1G, _drop(['feedback']), 'needs a feedback block'),
    ('with_terms', FLOW_1G, _set(['modes', 1, 'terms'], [dict(kind='absorption')]), SCHEMA),
    ('unknown_kind', FLOW_1G, _set(['modes', 1, 'kind'], 'outlet_temperature'), SCHEMA),
    ('unknown_route', FLOW_1G, _set(['feedback', 'route'], 'exact'), SCHEMA),
    ('route_capitalized', FLOW_1G, _set(['feedback', 'route'], 'Augmented'), SCHEMA),
    ('route_null', FLOW_1G, _set(['feedback', 'route'], None), SCHEMA),
]


@pytest.mark.parametrize('rid,base,edit,match', INLET_REFUSALS, ids=[r[0] for r in INLET_REFUSALS])
def test_inlet_and_route_refusals_are_config_errors_and_exit_2(tmp_path, rid, base, edit, match):
    """The inlet mode on a stagnant base, without a feedback block, with
    terms; an unknown mode kind or route: ConfigError at load, exit 2 with
    nothing written. (P2's level-0 refusals are retargeted below: P2b
    lifts that rule.)"""
    d = _inlet_small(base)
    p = _write(tmp_path, edit(d) if edit is not None else d)
    with pytest.raises(config.ConfigError, match=match):
        config.load_noise_sim(p)
    out = tmp_path/'out'
    assert _main(p, out) == 2
    assert not out.exists()


# P2's level-0 refusals (each a nonzero entry, 1e-9, on the inlet's row or
# column) retargeted to P2b (card IS-6, P2's rule lifted): a form that the
# rules of every mode allow loads with its value kept; a matrix that is not
# Hermitian or not PSD (the zero inlet diagonal beside a nonzero cross
# entry: smallest eigenvalue about -1e-12 against the tolerance 1e-18) is
# refused by those rules, never by a level-0 text.
LOADS = None
HERMITIAN = 'source_csd: .*must be Hermitian'
NOT_PSD = 'source_csd: .*must be positive semidefinite'
INLET_LEVEL_FORMS = [
    ('scalar_level', lambda d: _lvl(1.0e-9)(_inlet_only(d)), LOADS),
    ('list_level', _lvl([1.0e-6, 1.0e-9, 1.0e-6]), LOADS),
    ('lowpass_list_level',
     lambda d: _set(['source_csd'], dict(kind='lowpass', unit=dict(per='Hz', sides='one'),
                                         level=[1.0e-6, 1.0e-9, 1.0e-6], corner_hz=1.0))(d),
     LOADS),
    ('matrix_diagonal', lambda d: _lvl([[1.0e-6, 0.0], [0.0, 1.0e-9]])(_two_modes(d)), LOADS),
    ('matrix_off_diagonal', lambda d: _lvl([[1.0e-6, 1.0e-9], [1.0e-9, 0.0]])(_two_modes(d)),
     NOT_PSD),
    ('matrix_row_only', lambda d: _lvl([[1.0e-6, 0.0], [1.0e-9, 0.0]])(_two_modes(d)), HERMITIAN),
    ('matrix_column_only', lambda d: _lvl([[1.0e-6, 1.0e-9], [0.0, 0.0]])(_two_modes(d)),
     HERMITIAN),
    ('level_imag', lambda d: _lvl(_M0, level_imag=[[0.0, 1.0e-9], [-1.0e-9, 0.0]])(_two_modes(d)),
     NOT_PSD),
    ('explicit_matrices',
     lambda d: _explicit([_M0, _M0, [[1.0e-6, 0.0], [0.0, 1.0e-9]], _M0, _M0])(_two_modes(d)),
     LOADS),
    ('explicit_values_imag',
     lambda d: _explicit([_M0]*5, [_MZ, [[0.0, 1.0e-9], [-1.0e-9, 0.0]], _MZ, _MZ, _MZ])(
         _two_modes(d)), NOT_PSD),
    ('explicit_one_mode', lambda d: _explicit([0.0, 0.0, 1.0e-9, 0.0, 0.0])(_inlet_only(d)),
     LOADS),
]


@pytest.mark.parametrize('fid,edit,match', INLET_LEVEL_FORMS, ids=[f[0] for f in INLET_LEVEL_FORMS])
def test_inlet_nonzero_levels_follow_the_rules_of_every_mode(tmp_path, fid, edit, match):
    """Retargeted from P2's level-0 refusals (P2b, card IS-6): the eleven
    forms with a nonzero (1e-9) entry on the inlet's row or column either
    load, the resolved source keeping the declared values (scalar, list,
    low-pass, matrix diagonal, explicit matrices, explicit one mode), or
    are refused by the Hermitian or PSD rule of every mode (ConfigError,
    exit 2, nothing written); no message names a level-0 rule."""
    d = edit(_inlet_small())
    p = _write(tmp_path, d)
    if match is LOADS:
        case = config.load_noise_sim(p)
        assert {k: case['source_csd'][k] for k in d['source_csd']} == d['source_csd']
        assert [m for m in case['modes'] if m.get('kind') == 'inlet_temperature'] == [INLET]
        return
    with pytest.raises(config.ConfigError, match=match) as info:
        config.load_noise_sim(p)
    assert 'exactly 0' not in str(info.value) and 'P3' not in str(info.value)
    out = tmp_path/'out'
    assert _main(p, out) == 2
    assert not out.exists()


ZERO_LEVEL_FORMS = [
    ('list', lambda d: d),
    ('lowpass', lambda d: _set(['source_csd'], dict(kind='lowpass', unit=dict(per='Hz', sides='one'),
                                                    level=[1.0e-6, 0.0, 1.0e-6],
                                                    corner_hz=1.0))(d)),
    ('matrix', lambda d: _lvl(_M0)(_two_modes(d))),
    ('matrix_imag_zero', lambda d: _lvl(_M0, level_imag=_MZ)(_two_modes(d))),
    ('explicit', lambda d: _explicit([_M0]*5, [_MZ]*5)(_two_modes(d))),
    ('scalar_inlet_only', _inlet_only),
]


@pytest.mark.parametrize('fid,edit', ZERO_LEVEL_FORMS, ids=[f[0] for f in ZERO_LEVEL_FORMS])
def test_inlet_zero_level_forms_load(tmp_path, fid, edit):
    """A zero source level on the inlet's row and column loads in every
    form; the inlet mode is resolved as {name, description, kind}."""
    case = config.load_noise_sim(_write(tmp_path, edit(_inlet_small())))
    inlet = [m for m in case['modes'] if m.get('kind') == 'inlet_temperature']
    assert inlet == [INLET]


def test_inlet_mode_names_are_not_physics(tmp_path):
    """The inlet mode's name and description change case_sha256 only;
    adding the inlet mode (with its zero level) changes both hashes."""
    def hashes(d, name):
        c = config.load_noise_sim(_write(tmp_path, d, name))
        return c['physics_sha256'], c['sha256']
    h0 = hashes(_inlet_small(), 'a.yaml')
    d = _inlet_small()
    d['modes'][1] = dict(name='inlet', kind='inlet_temperature')
    h1 = hashes(d, 'b.yaml')
    assert h1[0] == h0[0] and h1[1] != h0[1]
    d = _doc(FLOW_1G, _block(nodes='cells'))
    h2 = hashes(d, 'c.yaml')
    assert h2[0] != h0[0] and h2[1] != h0[1]


def test_inlet_mode_on_the_small_case_runs_and_balances(tmp_path, systems):
    """The small case [A, T_in, F] on 1-G with node edges and r_T = 0.5:
    exit 0, bitwise the direct feedback.kernel call, the summed heat
    balance with dT_in (1e-11)."""
    edges = [0.0, 12.5, 50.0, 100.0]
    d = _inlet_small()
    d['feedback'] = _block(loop_return_fraction_T=0.5, nodes=edges)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0
    z = _read(out)['z']
    modes, dets = _lib_modes(FLOW_1G)
    modes = [modes[0], fb.inlet_temperature_mode('T_in'), modes[1]]
    model = VARIANTS['edges_rT05']['model'](systems[FLOW_1G])
    kr = fb.kernel(systems[FLOW_1G], model, modes, dets, np.geomspace(1.0e-1, 1.0e+1, 5))
    for key in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                'thermal_backward_error', 'backward_error'):
        assert _same(z[key], kr[key]), key
    assert _balance(z, FLOW_1G, edges, 0.5, inlet=(1,)) <= BALANCE_RTOL
