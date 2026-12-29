"""The run_noise workflow:
``python -m msrnoise.workflows.run_noise <case.yaml> --output-dir <fresh>``.

Checked here:

* outputs: spectra.npz (keys, shapes, dtypes, the unit of every array),
  resolved_config.json, manifest.json as the completion marker written last,
  append-only directories, bitwise repeat at a fixed thread count;
* the manifest conventions in words and as fields (one-sided per Hz with
  variance = integral_0^inf S(f) df; S_ij = E[Y_i conj(Y_j)]; exp(+i omega
  t); both frequency axes with units; K oriented [f, detector, mode] at
  omega = 2 pi f; "uncertainty: none (deterministic first-order
  response)"; applicability), sha256 records and the mode / detector
  definitions;
* exit codes: 0 pass; 1 on each gate failure (a non-finite stored value,
  S_y not Hermitian or not PSD, a coherence above 1 + 1e-12, a backward
  error above the bound, a failed solve), constructed by monkeypatching
  the library calls run_noise makes or by a YAML bound; 2 on invalid
  input; the gate rules also on run_noise.evaluate_gates directly;
* flags: advected_above_omega_res (F, M) against omega_res = sqrt(2 lambda
  u eps/dx), eps = 2e-2, computed here from the base case's YAML; the
  verified-band flags against the base case's grid [min, max]; band
  variances (checked against the verified lower edge, flagged, values
  integrated here);
* equality with the library: on the N4 configuration run_noise's K equals
  run_case's g_num (and g_num_by_group) bit for bit on the four shipped
  cases; each example case's arrays equal hand-built library calls (and
  the N1 closed form for the seed example);
* the CI step (one example from the installed wheel).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import analytical, config, noise_sim as ns, spectra
from msrnoise.workflows import run_noise

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
NOISE_DIR = ROOT/'configs'/'noise'
PKG = Path(msrnoise.__file__).resolve().parent
PYPATH = str(PKG.parent)
SEED, FLOW_1G, FLOW_2G, LOOP_1G = ('t1_infinite_medium_1g', 't1_flowing_slab_1g',
                                   't1_flowing_slab_2g', 't1_loop_delay_1g')
SHIPPED = (SEED, FLOW_1G, FLOW_2G, LOOP_1G)
EX1, EX2, EX3 = 'n1_stagnant_seed_1g', 'flowing_slab_1g_windows', 'flowing_slab_2g_groups'
EXAMPLES = (EX1, EX2, EX3)
OUTPUTS = {'spectra.npz', 'resolved_config.json', 'manifest.json'}
TWO_PI = 2*np.pi
EPS = 2e-2                     # N5: the shipped flowing rtol
GATES = ('finite', 'hermitian_psd', 'coherence', 'backward_error')
CORE_KEYS = ('f_hz', 'omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd', 'coherence', 'phase',
             'y0', 'backward_error', 'below_verified_band', 'above_verified_band',
             'advected_above_omega_res', 'solve_failed')


# ------------------------------------------------------------- helpers

def _base_path(name) -> Path:
    return CASE_DIR/f'{name}.yaml'


def _base_yaml(name) -> dict:
    """The base case's own YAML parts (read here, not through the loader)."""
    case = yaml.safe_load(_base_path(name).read_text())
    mat = yaml.safe_load((CASE_DIR/case['material']).read_text())
    geo = yaml.safe_load((CASE_DIR/case['geometry']).read_text())
    return dict(case=case, material=mat, geometry=geo,
                band=(case['noise_case']['frequency']['min'],
                      case['noise_case']['frequency']['max']))


def _own_omega_res(name) -> float:
    """omega_res = sqrt(2 lambda u eps/dx): lambda the smallest decay
    constant, u the salt speed, dx = L/n (uniform mesh), eps = 2e-2."""
    b = _base_yaml(name)
    lam = min(p['lambda'] for p in b['material']['precursors'])
    u = b['material']['medium']['u']
    dx = b['geometry']['length_cm']/b['geometry']['n_cells']
    return float(np.sqrt(2*lam*u*EPS/dx))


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
                cfg=json.loads((out/'resolved_config.json').read_text()))


def _names(out: Path) -> set:
    return {p.name for p in out.iterdir()}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _source_tree_sha(root: Path) -> str:
    """sha256 over the package's .py and .json files (path, NUL, bytes,
    NUL), sorted by path: the source_sha256 of run_case and run_noise."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob('*')):
        if p.is_file() and p.suffix in ('.py', '.json'):
            h.update(p.relative_to(root).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


def _rel_absmax(got, ref) -> float:
    got, ref = np.asarray(got), np.asarray(ref)
    return float(np.abs(got-ref).max()/np.abs(ref).max())


def _small_doc(**over) -> dict:
    """A fast stagnant case (seed base, 6 log points in [1e-2, 1e2] rad/s):
    one absorption mode per unit delta sigma_a, a uniform absolute and a
    window 'own' detector, white source, no detector noise."""
    d = dict(name='small', base_case=str(_base_path(SEED)),
             frequency=dict(unit='rad/s', min=1.0e-2, max=1.0e+2, n_points=6, spacing='log'),
             modes=[dict(name='A', terms=[dict(kind='absorption', unit='1/cm')])],
             detectors=[dict(name='a', kind='uniform', normalization='absolute'),
                        dict(name='b', kind='window', x_lo_cm=0.0, x_hi_cm=50.0,
                             normalization='own')],
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0e-10),
             output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/small'))
    d.update(over)
    return d


def _own_band(f, s, lo, hi, rule='trapezoid_log_f'):
    """The trapezoid rule over the grid points in [lo, hi]: in ln f on
    f S(f) (trapezoid_log_f) or in f on S(f) (trapezoid_f)."""
    sel = (f >= lo) & (f <= hi)
    fs, ss = f[sel], s[sel]
    y, x = (fs[:, None]*ss, np.log(fs)) if rule == 'trapezoid_log_f' else (ss, fs)
    return (0.5*(y[1:]+y[:-1])*np.diff(x)[:, None]).sum(axis=0), fs[0], fs[-1], int(sel.sum())


# ------------------------------------------------------------ fixtures

@pytest.fixture(scope='module')
def examples(tmp_path_factory):
    """Each example case run once in-process into a fresh directory."""
    out = {}
    for name in EXAMPLES:
        d = tmp_path_factory.mktemp(name)/'out'
        rc = _main(NOISE_DIR/f'{name}.yaml', d)
        out[name] = dict(rc=rc, out=d, **_read(d))
    return out


@pytest.fixture(scope='module')
def systems():
    return {c: ns.system_from_case(config.load_case(_base_path(c))) for c in SHIPPED}


def _library(name, systems) -> dict:
    """The example's arrays from hand-built library calls (modes,
    detectors, grid and densities written out here from the YAML's
    meaning, not through run_noise's builders)."""
    if name == EX1:
        system = systems[SEED]
        omega = np.geomspace(1.0e-4, 1.0e+3, 61)
        modes = [ns.absorption_mode('A_uniform', ns.uniform(), 0, '1/cm')]
        dets = [ns.Detector('core', 'uniform', normalization='absolute')]
        level, noise = 1.0e-12*np.ones((1, 1)), None
    elif name == EX2:
        system = systems[FLOW_1G]
        omega = np.geomspace(1.0e-2, 1.0e+3, 51)
        modes = [ns.absorption_mode('A_uniform', ns.uniform(), 0, 'relative'),
                 ns.absorption_mode('A_advected', ns.advected(), 0, 'relative')]
        dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0,
                            normalization='own'),
                ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                            normalization='own')]
        level, noise = np.diag([1.0e-6, 1.0e-6]), np.array([1.0e-8, 1.0e-8])
    else:
        system = systems[FLOW_2G]
        omega = 2*np.pi*np.geomspace(1.6e-2, 1.5e+2, 41)
        modes = [ns.absorption_mode('A_fast', ns.uniform(), 0, 'relative'),
                 ns.fission_mode('F_thermal', ns.uniform(), 1, 'relative')]
        dets = [ns.Detector('fast', 'uniform', groups=0, normalization='own'),
                ns.Detector('thermal', 'uniform', groups=1, normalization='own',
                            electronics={'gain': 1.0, 'time_constant_s': 1.0e-3})]
        level, noise = np.array([[1.0e-7, 5.0e-8], [5.0e-8, 1.0e-7]]), None
    kr = ns.kernel(system, modes, dets, omega)
    f = kr['f_hz']
    F, D = omega.size, len(dets)
    if name == EX3:                      # low-pass, given per rad/s: S_f = 2 pi S_omega
        s_q_own = TWO_PI*level[None]/(1 + (f/1.0)**2)[:, None, None]
        s_q_lib = spectra.lowpass_csd(f, level, 1.0, 'rad/s', 'one')
    else:
        s_q_own = np.broadcast_to(level, (F,)+level.shape).astype(complex)
        s_q_lib = spectra.white_csd(f, np.diag(level), 'Hz', 'one')
    s_e_own = np.zeros((F, D, D), dtype=complex)
    if noise is not None:
        s_e_own[:, np.arange(D), np.arange(D)] = noise
    s_y = spectra.propagate_csd(kr['K'], s_q_lib, None if noise is None else s_e_own)
    return dict(system=system, modes=modes, dets=dets, kr=kr, S_q_own=s_q_own, S_q_lib=s_q_lib,
                S_e=s_e_own, S_y=s_y)


@pytest.fixture(scope='module')
def library(systems):
    return {name: _library(name, systems) for name in EXAMPLES}


@pytest.fixture(scope='module')
def run_case_results():
    from msrnoise.workflows import run_case
    return {c: run_case.run(_base_path(c)) for c in SHIPPED}


# ======================================================= the examples

@pytest.mark.parametrize('name', EXAMPLES)
def test_example_exits_0_with_exactly_the_three_outputs(examples, name):
    """Each example exits 0, every gate passes, and the directory holds
    exactly spectra.npz, resolved_config.json and manifest.json (no lock,
    no temporary manifest). Runtime stays CI-friendly (< 60 s each)."""
    r = examples[name]
    assert r['rc'] == 0
    assert _names(r['out']) == OUTPUTS
    assert r['man']['verification_passed'] is True
    assert set(r['man']['verification']['gates']) == set(GATES)
    assert all(g['pass'] for g in r['man']['verification']['gates'].values())
    assert r['man']['wall_time_s'] < 60


@pytest.mark.parametrize('name', EXAMPLES)
def test_example_arrays_equal_hand_built_library_calls(examples, library, name):
    """K, y0, backward error and the flags equal noise_sim.kernel's bit for
    bit; S_q equals the spectra builder's bit for bit and the density
    computed here (one-sided per Hz; per rad/s x 2 pi) to 1e-15; S_e the
    detector noise written out here; S_y, APSD, coherence and phase equal
    propagate_csd / the spectra helpers bit for bit, and the formulas
    K S_q K^H + S_e, Re S_ii, |S_ij|^2/(S_ii S_jj), arg S_ij to 1e-13."""
    z, lib = examples[name]['z'], library[name]
    kr = lib['kr']
    assert np.array_equal(z['omega_rad_s'], kr['omega_rad_s'])
    assert np.array_equal(z['f_hz'], kr['f_hz'])
    assert z['K'].shape == kr['K'].shape and np.array_equal(z['K'], kr['K'])
    for key in ('y0', 'backward_error', 'below_verified_band', 'above_verified_band',
                'advected_above_omega_res'):
        assert np.array_equal(z[key], kr[key]), key
    assert not z['solve_failed'].any()
    assert np.array_equal(z['S_q'], lib['S_q_lib'])
    assert np.allclose(z['S_q'], lib['S_q_own'], rtol=1e-15, atol=0)
    assert np.array_equal(z['S_e'], lib['S_e'])
    assert np.array_equal(z['S_y'], lib['S_y'])
    assert np.array_equal(z['apsd'], spectra.apsd(lib['S_y']))
    assert np.array_equal(z['coherence'], spectra.coherence(lib['S_y']), equal_nan=True)
    assert np.array_equal(z['phase'], spectra.phase(lib['S_y']))
    K = kr['K']
    own_sy = np.einsum('fdm,fmn,fen->fde', K, lib['S_q_own'], K.conj()) + lib['S_e']
    for k in range(K.shape[0]):
        assert _rel_absmax(z['S_y'][k], own_sy[k]) <= 1e-13
    p = np.real(np.einsum('fii->fi', own_sy))
    assert np.allclose(z['apsd'], p, rtol=1e-13, atol=0)
    assert np.allclose(z['coherence'], np.abs(own_sy)**2/(p[:, :, None]*p[:, None, :]),
                       rtol=1e-12, atol=0)
    assert np.allclose(z['phase'], np.angle(own_sy), rtol=0, atol=1e-12)
    assert np.allclose(z['phi0'], lib['system'].phi0, rtol=0, atol=0)
    assert np.array_equal(z['cell_centers_cm'], lib['system'].mesh.cell_centers)


def test_n1_example_apsd_equals_the_uniform_closed_form(examples):
    """Example 1 (N1 conditions): APSD(f) = S0 |g_uniform_1g(2 pi f)|^2
    within 2e-8 relative over the seed grid, S0 = 1e-12 (1/cm)^2 per Hz
    one-sided; the detector's y0 is the slab average of phi0 = 1/(nu_sigma_f
    L) (unit production)."""
    z = examples[EX1]['z']
    b = _base_yaml(SEED)
    med, prec = b['material']['medium'], b['material']['precursors']
    phi0_det = 1/(med['nu_sigma_f']*b['geometry']['length_cm'])
    assert z['y0'][0] == pytest.approx(phi0_det, rel=1e-12)
    g = analytical.g_uniform_1g(z['omega_rad_s'], phi0_det, med['v'], med['nu_sigma_f'], prec)
    want = 1.0e-12*np.abs(g)**2
    assert z['apsd'].shape == (61, 1)
    assert float(np.max(np.abs(z['apsd'][:, 0]-want)/want)) <= 2e-8
    assert np.allclose(z['omega_rad_s'], np.geomspace(1.0e-4, 1.0e+3, 61), rtol=1e-15, atol=0)


def test_example_2g_thermal_electronics_and_own_normalization(examples, library):
    """Example 3 (2-G): the thermal detector's K is the plain group-1
    slab-average response divided by its y0 times E(omega) = 1/(1 + i
    omega tau), tau = 1 ms; the fast detector's is the group-0 response
    over its y0 (absolute kernels and E written out here, 1e-14)."""
    z, lib = examples[EX3]['z'], library[EX3]
    abs_dets = [ns.Detector('g0', 'uniform', groups=0), ns.Detector('g1', 'uniform', groups=1)]
    ka = ns.kernel(lib['system'], lib['modes'], abs_dets, z['omega_rad_s'])
    y0 = ka['y0']
    assert np.array_equal(z['y0'], y0)
    e = 1/(1 + 1j*z['omega_rad_s']*1.0e-3)
    assert _rel_absmax(z['K'][:, 0], ka['K'][:, 0]/y0[0]) <= 1e-14
    assert _rel_absmax(z['K'][:, 1], ka['K'][:, 1]/y0[1]*e[:, None]) <= 1e-14


# ======================================================= the N4 configuration

@pytest.mark.parametrize('case', SHIPPED)
def test_n4_run_noise_kernel_equals_run_case_g_num_bitwise(tmp_path, run_case_results, case):
    """N4 through run_noise: the base case's own grid, a uniform fast-group
    absorption mode per unit delta sigma_a (1/cm), uniform absolute
    detectors without electronics (one per group): spectra.npz's K equals
    run_case's g_num (and every g_num_by_group column) bit for bit, and so
    does the per-omega backward error."""
    b = _base_yaml(case)
    G = b['material']['groups']
    freq = dict(b['case']['noise_case']['frequency'])
    dets = [dict(name=f'g{g}', kind='uniform', normalization='absolute',
                 **({'groups': g} if G > 1 else {})) for g in range(G)]
    d = dict(name=f'n4_{case}', base_case=str(_base_path(case)), frequency=freq,
             modes=[dict(name='A', terms=[dict(kind='absorption', unit='1/cm', groups=0)])],
             detectors=dets,
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0),
             output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/n4'))
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0
    z = _read(out)['z']
    r = run_case_results[case]
    assert np.array_equal(z['omega_rad_s'], r['omega'])
    assert z['K'].shape == (r['omega'].size, G, 1)
    assert np.array_equal(z['K'][:, 0, 0], r['g_num'])
    assert np.array_equal(z['backward_error'][:, 0], r['backward_error'])
    if 'g_num_by_group' in r:
        for g in range(G):
            assert np.array_equal(z['K'][:, g, 0], r['g_num_by_group'][:, g])
    assert np.array_equal(z['phi0'], np.asarray(r['phi0']).reshape(G, -1))
    assert not z['below_verified_band'].any() and not z['above_verified_band'].any()


# ======================================================= spectra.npz

@pytest.mark.parametrize('name', EXAMPLES)
def test_npz_keys_shapes_dtypes(examples, name):
    """The arrays the specification lists (omega, K, S_q, S_e, S_y, APSD, coherence,
    phase, y0, flags) with both axes; shapes [f], [f, detector, mode],
    [f, mode, mode], [f, detector, detector], [f, detector]; complex
    spectral matrices, real APSD/coherence/phase, boolean flags."""
    z, man = examples[name]['z'], examples[name]['man']
    yml = yaml.safe_load((NOISE_DIR/f'{name}.yaml').read_text())
    F, D, M = yml['frequency']['n_points'], len(yml['detectors']), len(yml['modes'])
    assert set(CORE_KEYS) <= set(z)
    shapes = dict(f_hz=(F,), omega_rad_s=(F,), K=(F, D, M), S_q=(F, M, M), S_e=(F, D, D),
                  S_y=(F, D, D), apsd=(F, D), coherence=(F, D, D), phase=(F, D, D), y0=(D,),
                  backward_error=(F, M), below_verified_band=(F,), above_verified_band=(F,),
                  advected_above_omega_res=(F, M), solve_failed=(F,))
    for k, s in shapes.items():
        assert z[k].shape == s, k
    for k in ('K', 'S_q', 'S_e', 'S_y'):
        assert z[k].dtype == np.complex128, k
    for k in ('f_hz', 'omega_rad_s', 'apsd', 'coherence', 'phase', 'y0', 'backward_error'):
        assert z[k].dtype == np.float64, k
    for k in ('below_verified_band', 'above_verified_band', 'advected_above_omega_res',
              'solve_failed'):
        assert z[k].dtype == np.bool_, k
    assert list(z['axes']) == ['f', 'detector', 'mode']
    assert list(z['mode_names']) == [m['name'] for m in yml['modes']]
    assert list(z['detector_names']) == [x['name'] for x in yml['detectors']]
    nb = len(yml.get('band_variances', []))
    assert z['band_variance'].shape == (nb, D)
    assert man['orientation']['K_shape'] == [F, D, M]


@pytest.mark.parametrize('name', EXAMPLES)
def test_manifest_records_the_unit_shape_and_dtype_of_every_array(examples, name):
    """manifest.arrays has one entry per npz array with its shape, dtype
    and unit; the axes in Hz and rad/s; every density per Hz (one-sided);
    per-element units of K / S_y / APSD follow each detector's
    normalization and electronics and each mode's amplitude unit."""
    z, man = examples[name]['z'], examples[name]['man']
    arr = man['arrays']
    assert set(arr) == set(z)
    for k, v in z.items():
        assert arr[k]['shape'] == list(v.shape), k
        assert arr[k]['dtype'] == str(v.dtype), k
        assert arr[k]['unit'], k
    assert arr['f_hz']['unit'] == 'Hz' and arr['omega_rad_s']['unit'] == 'rad/s'
    assert arr['f_hz']['axes'] == ['f'] and arr['K']['axes'] == ['f', 'detector', 'mode']
    assert arr['S_q']['axes'] == ['f', 'mode', 'mode']
    assert arr['S_y']['axes'] == arr['S_e']['axes'] == ['f', 'detector', 'detector']
    assert arr['advected_above_omega_res']['axes'] == ['f', 'mode']
    for k in ('S_q', 'S_e', 'S_y'):
        assert all('per Hz (one-sided)' in u for row in arr[k]['unit'] for u in row), k
    assert all('per Hz (one-sided)' in u for u in arr['apsd']['unit'])
    assert 'dimensionless' in arr['coherence']['unit'] and 'rad' in arr['phase']['unit']
    assert 'rad/s' in arr['advected_omega_res_rad_s']['unit']
    yml = yaml.safe_load((NOISE_DIR/f'{name}.yaml').read_text())
    for i, det in enumerate(yml['detectors']):
        units = arr['K']['unit'][i]
        assert len(units) == len(yml['modes'])
        word = 'delta y / y0' if det['normalization'] == 'own' else 'production normalization'
        assert all(word in u for u in units)
        assert all(('electronics' in u) == ('electronics' in det) for u in units)
        assert word in arr['apsd']['unit'][i]
    for j, m in enumerate(yml['modes']):
        unit = m['terms'][0].get('unit', 'relative')
        text = 'delta X/X' if unit == 'relative' else 'in 1/cm'
        assert all(text in arr['K']['unit'][i][j] for i in range(len(yml['detectors'])))
        assert all(text in u for u in arr['S_q']['unit'][j])


# ======================================================= resolved config

@pytest.mark.parametrize('name', EXAMPLES)
def test_resolved_config_json_and_hashes(examples, name):
    """resolved_config.json is the loader's resolved config (defaults
    filled in, the base case's resolved config embedded); case_sha256 is
    the sha256 of its canonical JSON; the npz and the manifest carry the
    same case / physics / base-case / source sha256; source_sha256 is the
    hash of the msrnoise package under test; artifacts_sha256 are the
    files' sha256."""
    r = examples[name]
    case = config.load_noise_sim(NOISE_DIR/f'{name}.yaml')
    assert r['cfg'] == json.loads(json.dumps(case['resolved_config']))
    man, z = r['man'], r['z']
    assert man['case_sha256'] == _canonical_sha(r['cfg']) == case['sha256']
    assert man['physics_sha256'] == case['physics_sha256']
    for key in ('case_sha256', 'physics_sha256', 'source_sha256'):
        assert str(z[key]) == man[key], key
    base = config.load_case(CASE_DIR/Path(yaml.safe_load(
        (NOISE_DIR/f'{name}.yaml').read_text())['base_case']).name)
    assert man['base_case']['sha256'] == str(z['base_case_sha256']) == base['sha256']
    assert man['base_case']['physics_sha256'] == str(z['base_case_physics_sha256']) \
        == base['physics_sha256']
    assert r['cfg']['base_case']['resolved_config'] == json.loads(
        json.dumps(base['resolved_config']))
    assert man['source_sha256'] == _source_tree_sha(PKG)
    assert man['artifacts_sha256'] == {'spectra.npz': _sha(r['out']/'spectra.npz'),
                                       'resolved_config.json':
                                           _sha(r['out']/'resolved_config.json')}
    assert man['artifact'] == 'spectra.npz'
    assert isinstance(man['artifact_schema_version'], int) and man['artifact_schema_version'] >= 1


# ======================================================= the manifest

@pytest.mark.parametrize('name', EXAMPLES)
def test_manifest_conventions_in_words_and_fields(examples, name):
    """One-sided per Hz with variance = integral_0^inf S(f) df (words and
    fields), S_ij = E[Y_i conj(Y_j)], exp(+i omega t), both frequency axes
    with units, K oriented [f, detector, mode] at omega_rad_s = 2 pi f_hz;
    the same strings in the npz; uncertainty and applicability."""
    man, z = examples[name]['man'], examples[name]['z']
    words = man['spectral_density_convention']
    assert 'one-sided' in words and 'per Hz' in words and 'two-sided' not in words
    assert 'variance = integral_0^inf S(f) df' in words
    sd = man['spectral_density']
    assert (sd['sides'], sd['per'], sd['one_sided']) == ('one', 'Hz', True)
    assert sd['variance'] == 'variance = integral_0^inf S(f) df'
    assert {'S_q', 'S_e', 'S_y', 'apsd'} <= set(sd['applies_to'])
    assert man['cross_spectrum_convention'] == 'S_ij = E[Y_i conj(Y_j)]'
    assert man['harmonic_convention'].replace('*', '').replace(' ', '') == 'exp(+iomegat)'
    for key in ('spectral_density_convention', 'cross_spectrum_convention',
                'harmonic_convention'):
        assert str(z[key]) == man[key], key
    conv = man['conventions']
    assert (conv['sides'], conv['per']) == ('one', 'Hz')
    assert conv['cross_spectrum'] == 'S_ij = E[Y_i conj(Y_j)]'
    assert conv['kernel_orientation'] == '[f, detector, mode]'
    fa = man['frequency_axes']
    assert fa['f_hz']['unit'] == 'Hz' and fa['f_hz']['array'] == 'f_hz'
    assert fa['omega_rad_s']['unit'] == 'rad/s' and fa['omega_rad_s']['array'] == 'omega_rad_s'
    assert 'omega_rad_s = 2 pi f_hz' in fa['relation']
    assert np.allclose(z['omega_rad_s'], TWO_PI*z['f_hz'], rtol=1e-15, atol=0)
    o = man['orientation']
    assert o['K'] == ['f', 'detector', 'mode'] and o['K_shape'] == list(z['K'].shape)
    assert 'omega_rad_s = 2 pi f_hz' in o['evaluated_at']
    yml = yaml.safe_load((NOISE_DIR/f'{name}.yaml').read_text())
    assert o['mode_order'] == [m['name'] for m in yml['modes']]
    assert o['detector_order'] == [d['name'] for d in yml['detectors']]
    assert man['uncertainty'] == 'none (deterministic first-order response)'
    app = man['applicability']
    for phrase in ('no feedback', 'ideal in-core detectors', 'not watts'):
        assert phrase in app['summary'], phrase
    assert 'no time-domain synthesis' in app['time_domain']
    assert 'relative' in man['amplitude_unit_convention'] and 'primary' in \
        man['amplitude_unit_convention']


@pytest.mark.parametrize('name', EXAMPLES)
def test_manifest_mode_detector_grid_and_verification_records(examples, name):
    """Mode definitions (perturbation class, shape, group, amplitude unit),
    detector definitions (location, group weights, normalization,
    electronics, y0), the frequency grid, the verified band (the base
    case's grid) and the backward-error bound (the base case's)."""
    man, z = examples[name]['man'], examples[name]['z']
    yml = yaml.safe_load((NOISE_DIR/f'{name}.yaml').read_text())
    base = _base_yaml(Path(yml['base_case']).stem)
    G = base['material']['groups']
    perturbed = {'absorption': 'sigma_a', 'fission': 'nu_sigma_f'}
    for m, rec in zip(yml['modes'], man['modes']):
        assert rec['name'] == m['name']
        (t,), (tr,) = m['terms'], rec['terms']
        assert tr['kind'] == t['kind'] and tr['perturbed'] == perturbed[t['kind']]
        assert tr['shape']['kind'] == t.get('shape', {'kind': 'uniform'})['kind']
        assert tr['groups'] == t.get('groups', 0)
        assert rec['amplitude_unit'] == tr['unit'] == t.get('unit', 'relative')
        assert rec['advected'] == (tr['shape']['kind'] == 'advected')
    for i, (det, rec) in enumerate(zip(yml['detectors'], man['detectors'])):
        assert (rec['name'], rec['kind'], rec['normalization']) == (
            det['name'], det['kind'], det['normalization'])
        assert rec['electronics'] == det.get('electronics')
        w = np.zeros(G)
        w[det.get('groups', 0)] = 1.0
        assert rec['group_weights'] == w.tolist()
        assert rec['y0'] == z['y0'][i]
        if det['kind'] == 'window':
            assert (rec['x_lo_cm'], rec['x_hi_cm']) == (det['x_lo_cm'], det['x_hi_cm'])
        assert ('electronics' in rec['display_name']) == ('electronics' in det)
    fr = man['frequency']
    for key in ('unit', 'min', 'max', 'n_points', 'spacing'):
        assert fr[key] == yml['frequency'][key], key
    assert fr['n_omega'] == z['f_hz'].size
    vb = man['verified_band']
    assert tuple(vb['rad_s']) == base['band'] == tuple(z['verified_band_rad_s'])
    assert vb['basis'].startswith('the base case verified frequency grid [min, max] (flowing ')
    assert np.allclose(vb['hz'], np.array(base['band'])/TWO_PI, rtol=1e-15, atol=0)
    assert np.allclose(z['verified_band_hz'], np.array(base['band'])/TWO_PI, rtol=1e-15, atol=0)
    v = man['verification']
    assert v['max_backward_error'] == base['case']['verification']['max_backward_error']
    assert v['gates']['backward_error']['threshold'] == v['max_backward_error']
    assert v['gates']['coherence']['threshold'] == 1.0 + 1e-12
    assert man['system']['kind'] == ('flowing' if 'flowing' in base['case'] else 'stagnant')
    assert man['system']['groups'] == G
    assert man['base_case']['name'] == base['case']['name']
    assert set(man['threads']['environment']) >= {'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'}
    src = man['source_csd']
    assert src['kind'] == yml['source_csd']['kind'] and src['unit'] == yml['source_csd']['unit']
    assert src['stored'] == 'one-sided per Hz'
    assert (man['detector_noise'] is None) == ('detector_noise' not in yml)


# ======================================================= flags

def test_advected_flag_and_bound_of_the_1g_example(examples):
    """Example 2: omega_res computed here (0.567 rad/s); the advected mode
    is flagged exactly at omega > omega_res and the uniform mode nowhere;
    the bound and its inputs are recorded in the npz (value and JSON) and
    the manifest (record and per-mode flag summary)."""
    z, man = examples[EX2]['z'], examples[EX2]['man']
    res = _own_omega_res(FLOW_1G)
    assert res == pytest.approx(0.5666801567, rel=1e-9)
    omega = z['omega_rad_s']
    flag = z['advected_above_omega_res']
    assert flag.shape == (51, 2)
    assert np.array_equal(flag[:, 1], omega > res) and not flag[:, 0].any()
    assert flag[:, 1].sum() == 33
    assert float(z['advected_omega_res_rad_s']) == pytest.approx(res, rel=1e-15)
    b = _base_yaml(FLOW_1G)
    want = dict(eps=EPS, lambda_per_s=b['material']['precursors'][0]['lambda'],
                u_cm_s=b['material']['medium']['u'],
                dx_cm=b['geometry']['length_cm']/b['geometry']['n_cells'])
    for rec in (json.loads(str(z['advected_omega_res_json'])), man['advected_omega_res']):
        assert rec['omega_res_rad_s'] == pytest.approx(res, rel=1e-15)
        for k, v in want.items():
            assert rec[k] == pytest.approx(v, rel=1e-15), k
        assert rec['modes'] == ['A_advected']
        assert 'sqrt(2 lambda u eps/dx)' in rec['formula']
    per = man['flags']['advected_above_omega_res']['per_mode']
    assert per['A_advected']['advected'] is True and per['A_uniform']['advected'] is False
    assert per['A_advected']['count'] == 33 and per['A_uniform']['count'] == 0
    assert per['A_advected']['omega_rad_s'] == pytest.approx(omega[omega > res].tolist(),
                                                             rel=1e-15)
    assert man['arrays']['advected_above_omega_res']['shape'] == [51, 2]


def test_advected_flags_without_advected_modes(examples):
    """Example 3 (flowing, no advected mode): the bound is recorded (the
    same formula on the 2-G base) for no mode, nothing is flagged.
    Example 1 (stagnant): no bound (NaN in the npz, null record), nothing
    flagged."""
    z3, m3 = examples[EX3]['z'], examples[EX3]['man']
    assert not z3['advected_above_omega_res'].any()
    res = _own_omega_res(FLOW_2G)
    assert float(z3['advected_omega_res_rad_s']) == pytest.approx(res, rel=1e-15)
    assert m3['advected_omega_res']['modes'] == []
    assert json.loads(str(z3['advected_omega_res_json']))['omega_res_rad_s'] == \
        pytest.approx(res, rel=1e-15)
    z1, m1 = examples[EX1]['z'], examples[EX1]['man']
    assert z1['advected_above_omega_res'].shape == (61, 1)
    assert not z1['advected_above_omega_res'].any()
    assert np.isnan(z1['advected_omega_res_rad_s'])
    assert json.loads(str(z1['advected_omega_res_json'])) is None
    assert m1['advected_omega_res'] is None


def test_verified_band_flags_follow_the_base_case_band(examples):
    """Example 2 starts a decade below its base case's verified band [0.1,
    1e3] rad/s (from the base YAML): exactly its points below 0.1 rad/s
    (ten) are flagged below, none above; examples 1 and 3 lie inside their
    bands (example 3's Hz grid from 0.016 Hz = 0.1005 rad/s)."""
    z, man = examples[EX2]['z'], examples[EX2]['man']
    lo, hi = _base_yaml(FLOW_1G)['band']
    omega = z['omega_rad_s']
    assert np.array_equal(z['below_verified_band'], omega < lo)
    assert z['below_verified_band'].sum() == 10
    assert np.array_equal(z['above_verified_band'], omega > hi) and not z['above_verified_band'].any()
    fl = man['flags']
    assert fl['below_verified_band']['count'] == 10
    assert fl['below_verified_band']['omega_rad_s'] == pytest.approx(omega[omega < lo].tolist(),
                                                                     rel=1e-15)
    assert fl['above_verified_band']['count'] == 0 and fl['solve_failed']['count'] == 0
    for name in (EX1, EX3):
        zz = examples[name]['z']
        assert not zz['below_verified_band'].any() and not zz['above_verified_band'].any()
    assert examples[EX3]['z']['omega_rad_s'][0] == pytest.approx(TWO_PI*1.6e-2, rel=1e-15)


def test_band_variances_of_the_1g_example(examples):
    """Example 2's three bands: values = the ln-f trapezoid on f S(f) over
    the grid points in each band, integrated here (1e-13), per detector;
    every band is checked against the verified band's lower edge
    (verified_band_checked True); below_verified_band True only for the
    band reaching below it (below_band flag) and False (not None) for the
    others; advected_above_omega_res True only for the band reaching past
    omega_res; above_verified_band False; the npz arrays and the manifest
    records agree."""
    z, man = examples[EX2]['z'], examples[EX2]['man']
    f, apsd = z['f_hz'], z['apsd']
    res = _own_omega_res(FLOW_1G)
    lo_edge = _base_yaml(FLOW_1G)['band'][0]/TWO_PI
    yml = yaml.safe_load((NOISE_DIR/f'{EX2}.yaml').read_text())
    bands = yml['band_variances']
    assert list(z['band_variance_names']) == [b['name'] for b in bands]
    recs = {r['name']: r for r in man['band_variances']}
    want_flags = {'below_omega_res': (False, False), 'to_10_hz': (False, True),
                  'from_below_band': (True, False)}
    for i, b in enumerate(bands):
        var, flo, fhi, n = _own_band(f, apsd, *b['band_hz'])
        assert np.allclose(z['band_variance'][i], var, rtol=1e-13, atol=0)
        assert (z['band_variance_f_lo_hz'][i], z['band_variance_f_hi_hz'][i]) == (flo, fhi)
        below = bool(flo < lo_edge)
        adv = bool(TWO_PI*fhi > res)
        assert (below, adv) == want_flags[b['name']]
        assert bool(z['band_variance_below_verified_band'][i]) is below
        assert bool(z['band_variance_advected_above_omega_res'][i]) is adv
        assert bool(z['band_variance_verified_band_checked'][i]) is True
        assert bool(z['band_variance_above_verified_band'][i]) is False
        r = recs[b['name']]
        assert r['computed'] is True and r['verified_band_checked'] is True
        assert r['below_verified_band'] is below and r['advected_above_omega_res'] is adv
        assert r['above_verified_band'] is False
        assert r['verified_min_hz'] == pytest.approx(lo_edge, rel=1e-15)
        assert r['n_points'] == n and r['variance'] == pytest.approx(var.tolist(), rel=1e-13)
        assert r['below_band'] == b.get('below_band', 'refuse')
        assert r['rule'] == 'trapezoid_log_f'
    assert man['arrays']['band_variance']['axes'] == ['band', 'detector']
    assert np.array_equal(z['band_variance_computed'], [True]*len(bands))


def test_flags_and_bands_beyond_both_edges(tmp_path):
    """A grid over [1e-2, 1e4] rad/s on the 1-G flowing base: below/above
    flags exactly outside [0.1, 1e3]; an advected mode flagged above
    omega_res; band variances reaching above the verified band (flag True),
    one inside (both band flags False, advected flag True), one reaching
    below with below_band flag, and the f-trapezoid rule; values integrated
    here."""
    d = dict(name='edges', base_case=str(_base_path(FLOW_1G)),
             frequency=dict(unit='rad/s', min=1.0e-2, max=1.0e+4, n_points=13, spacing='log'),
             modes=[dict(name='adv', terms=[dict(kind='absorption', shape={'kind': 'advected'})]),
                    dict(name='uni', terms=[dict(kind='absorption')])],
             detectors=[dict(name='p', kind='point', x_cm=60.0, normalization='own')],
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=[1.0, 2.0]),
             band_variances=[dict(name='above', band_hz=[1.0e+1, 2.0e+3]),
                             dict(name='inside', band_hz=[2.0e-2, 1.0e+2], rule='trapezoid_f'),
                             dict(name='below', band_hz=[1.0e-3, 1.0e+0], below_band='flag')],
             output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/edges'))
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0
    r = _read(out)
    z, man = r['z'], r['man']
    omega, f = z['omega_rad_s'], z['f_hz']
    assert np.array_equal(z['below_verified_band'], omega < 0.1)
    assert np.array_equal(z['above_verified_band'], omega > 1.0e+3)
    assert z['below_verified_band'].sum() == 2 and z['above_verified_band'].sum() == 2
    res = _own_omega_res(FLOW_1G)
    assert np.array_equal(z['advected_above_omega_res'][:, 0], omega > res)
    assert not z['advected_above_omega_res'][:, 1].any()
    want = {'above': (False, True, True), 'inside': (False, False, True),
            'below': (True, False, True)}
    rules = {'above': 'trapezoid_log_f', 'inside': 'trapezoid_f', 'below': 'trapezoid_log_f'}
    for i, b in enumerate(d['band_variances']):
        var, flo, fhi, _ = _own_band(f, z['apsd'], *b['band_hz'], rule=rules[b['name']])
        assert np.allclose(z['band_variance'][i], var, rtol=1e-13, atol=0)
        sel = (f >= flo) & (f <= fhi)
        got = (bool(z['band_variance_below_verified_band'][i]),
               bool(z['band_variance_above_verified_band'][i]),
               bool(z['band_variance_advected_above_omega_res'][i]))
        assert got == want[b['name']] == (bool((omega[sel] < 0.1).any()),
                                          bool((omega[sel] > 1.0e+3).any()),
                                          bool((omega[sel] > res).any()))
        rec = man['band_variances'][i]
        assert (rec['below_verified_band'], rec['above_verified_band'],
                rec['advected_above_omega_res']) == got
        assert rec['rule'] == rules[b['name']]
    assert man['flags']['above_verified_band']['count'] == 2


# ======================================================= exit codes and gates

def _gate_arrays(z) -> dict:
    keys = ('omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd', 'coherence', 'phase', 'y0',
            'backward_error', 'band_variance')
    return {k: np.array(z[k]) for k in keys}


def _failing(gates) -> set:
    return {k for k, g in gates.items() if not g['pass']}


def test_evaluate_gates_on_a_clean_run(examples):
    a = _gate_arrays(examples[EX2]['z'])
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert set(g) == set(GATES) and _failing(g) == set()
    assert run_noise.gate_passed({'gates': g}) is True


@pytest.mark.parametrize('key', ['K', 'S_q', 'S_e', 'S_y', 'apsd', 'phase', 'y0',
                                 'backward_error', 'band_variance'])
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_evaluate_gates_finite_rule(examples, key, bad):
    """A non-finite value in any stored array fails the finiteness check."""
    a = _gate_arrays(examples[EX2]['z'])
    a[key].flat[min(3, a[key].size-1)] = bad
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert 'finite' in _failing(g) and g['finite']['arrays'][key] is False
    assert run_noise.gate_passed({'gates': g}) is False


def test_evaluate_gates_coherence_nan_only_where_undefined(examples):
    """Coherence is NaN exactly where S_ii S_jj <= 0: a NaN where it is
    defined fails (finite and coherence gates); a finite value where it is
    undefined fails; NaN there passes."""
    a = _gate_arrays(examples[EX2]['z'])
    a['coherence'][5, 0, 1] = np.nan
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert {'finite', 'coherence'} <= _failing(g)
    assert g['finite']['coherence_finite_where_defined'] is False
    a = _gate_arrays(examples[EX2]['z'])
    a['apsd'][:, 1] = 0.0
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert 'finite' in _failing(g) and g['finite']['coherence_nan_only_where_undefined'] is False
    a['coherence'][:, 1, :] = np.nan
    a['coherence'][:, :, 1] = np.nan
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == set()
    assert g['finite']['n_coherence_undefined'] == 3*51 and g['coherence']['n_defined'] == 51


def test_evaluate_gates_hermitian_psd_rule(examples):
    """S_y must be Hermitian (rtol 1e-12, atol 1e-12 max|S_y(f)|) and PSD
    (min eig >= -1e-12 max|S_y(f)|) at every frequency."""
    z = examples[EX2]['z']
    a = _gate_arrays(z)
    a['S_y'][7, 0, 1] *= 1 + 1e-9
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == {'hermitian_psd'}
    assert g['hermitian_psd']['failing_omega_rad_s'] == [float(z['omega_rad_s'][7])]
    a = _gate_arrays(z)
    a['S_y'][7, 0, 1] *= 1 + 1e-15
    assert _failing(run_noise.evaluate_gates(a, 1.0e-10)) == set()
    a = _gate_arrays(z)
    s = float(np.abs(a['S_y'][9]).max())
    a['S_y'][9] = np.diag([s, -1e-6*s])
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert 'hermitian_psd' in _failing(g)
    assert g['hermitian_psd']['min_eigenvalue_rel'] == pytest.approx(-1e-6, rel=1e-9)


def test_evaluate_gates_coherence_threshold(examples):
    """Every defined gamma^2 <= 1 + 1e-12 (N3): 1 + 1e-9 fails, 1 +
    1e-12 and 1 + 1e-13 pass."""
    for value, ok in ((1 + 1e-9, False), (1 + 1e-11, False), (1 + 1e-12, True),
                      (1 + 1e-13, True)):
        a = _gate_arrays(examples[EX2]['z'])
        a['coherence'][4, 1, 0] = value
        g = run_noise.evaluate_gates(a, 1.0e-10)
        assert _failing(g) == (set() if ok else {'coherence'}), value


def test_evaluate_gates_backward_error_bound(examples):
    a = _gate_arrays(examples[EX2]['z'])
    worst = float(a['backward_error'].max())
    assert _failing(run_noise.evaluate_gates(a, worst)) == set()
    assert _failing(run_noise.evaluate_gates(a, worst*(1-1e-12))) == {'backward_error'}
    a['backward_error'][2, 1] = 2.0e-10
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == {'backward_error'}
    assert g['backward_error']['threshold'] == 1.0e-10
    assert g['backward_error']['failing_omega_rad_s'] == [float(a['omega_rad_s'][2])]


@pytest.fixture
def clean(tmp_path):
    """The small stagnant case run cleanly (the reference for injected
    failures)."""
    p = _write(tmp_path, _small_doc(), 'small.yaml')
    out = tmp_path/'clean'
    assert _main(p, out) == 0
    return dict(path=p, out=out, **_read(out))


def _patch_kernel(monkeypatch, edit):
    """Wrap noise_sim.kernel (as run_noise calls it) and edit its result."""
    orig = ns.kernel

    def wrapped(*args, **kwargs):
        r = dict(orig(*args, **kwargs))
        for key in ('K', 'y0', 'backward_error'):
            r[key] = np.array(r[key])
        edit(r)
        return r
    monkeypatch.setattr(ns, 'kernel', wrapped)


def _patch_sy(monkeypatch, make):
    """Replace the S_y that run_noise gets from spectra.propagate_csd."""
    orig = spectra.propagate_csd

    def wrapped(k, q, e=None):
        s = orig(k, q, e)
        return make(s)
    monkeypatch.setattr(spectra, 'propagate_csd', wrapped)


def _exit_1_with(tmp_path, clean, failing):
    """Run the small case into a fresh directory: exit 1, the three outputs
    written, verification_passed false, exactly the named gates failing."""
    out = tmp_path/'failed'
    assert _main(clean['path'], out) == 1
    assert _names(out) == OUTPUTS
    r = _read(out)
    assert r['man']['verification_passed'] is False
    assert _failing(r['man']['verification']['gates']) == failing
    return r


def test_exit_1_on_a_non_finite_y0(tmp_path, clean, monkeypatch):
    _patch_kernel(monkeypatch, lambda r: r['y0'].__setitem__(0, np.nan))
    r = _exit_1_with(tmp_path, clean, {'finite'})
    assert r['man']['verification']['gates']['finite']['arrays']['y0'] is False
    assert np.isnan(r['z']['y0'][0])


def test_exit_1_on_a_non_finite_kernel_row(tmp_path, clean, monkeypatch):
    def edit(r):
        r['K'][2, 0, 0] = np.nan
    _patch_kernel(monkeypatch, edit)
    r = _exit_1_with(tmp_path, clean, {'finite', 'hermitian_psd'})
    g = r['man']['verification']['gates']
    w = float(clean['z']['omega_rad_s'][2])
    assert g['finite']['failing_omega_rad_s'] == [w]
    assert g['hermitian_psd']['failing_omega_rad_s'] == [w]


def test_exit_1_on_a_non_finite_backward_error(tmp_path, clean, monkeypatch):
    _patch_kernel(monkeypatch, lambda r: r['backward_error'].__setitem__((1, 0), np.nan))
    _exit_1_with(tmp_path, clean, {'finite', 'backward_error'})


def test_exit_1_on_a_non_hermitian_s_y(tmp_path, clean, monkeypatch):
    """S_21 shrunk by 1e-9 (one mode: gamma^2 = 1, so shrinking keeps the
    coherence below 1): only the Hermitian/PSD gate fails."""
    def make(s):
        s = np.array(s)
        s[3, 1, 0] *= 1 - 1e-9
        return s
    _patch_sy(monkeypatch, make)
    r = _exit_1_with(tmp_path, clean, {'hermitian_psd'})
    assert r['man']['verification']['gates']['hermitian_psd']['failing_omega_rad_s'] == [
        float(clean['z']['omega_rad_s'][3])]


def test_exit_1_on_an_indefinite_s_y(tmp_path, clean, monkeypatch):
    """A Hermitian S_y with a negative eigenvalue (a negative APSD):
    coherence is undefined there (NaN), only the PSD gate fails."""
    def make(s):
        s = np.array(s)
        s[4] = np.diag([1.0, -1.0e-6])
        return s
    _patch_sy(monkeypatch, make)
    r = _exit_1_with(tmp_path, clean, {'hermitian_psd'})
    assert np.isnan(r['z']['coherence'][4, 0, 1]) and r['z']['apsd'][4, 1] == -1.0e-6


def _coherent_pair(delta, F):
    """S = [[1, a], [a, b]], b = 1e-4, a^2 = b (1 + delta): gamma^2 = 1 +
    delta, smallest eigenvalue about -b delta (inside the PSD tolerance)."""
    b = 1.0e-4
    a = np.sqrt(b*(1 + delta))
    return np.broadcast_to(np.array([[1.0, a], [a, b]], dtype=complex), (F, 2, 2)).copy()


@pytest.mark.parametrize('delta,code', [(1e-9, 1), (1e-13, 0)])
def test_exit_code_of_the_coherence_gate(tmp_path, clean, monkeypatch, delta, code):
    """gamma^2 = 1 + 1e-9 fails the coherence gate alone (S_y Hermitian and
    PSD to its tolerance); 1 + 1e-13 passes."""
    _patch_sy(monkeypatch, lambda s: _coherent_pair(delta, s.shape[0]))
    out = tmp_path/'coh'
    assert _main(clean['path'], out) == code
    r = _read(out)
    assert r['z']['coherence'][:, 0, 1] == pytest.approx(1 + delta, rel=1e-15, abs=0)
    assert _failing(r['man']['verification']['gates']) == ({'coherence'} if code else set())


def test_exit_1_on_a_nan_coherence_where_defined(tmp_path, clean, monkeypatch):
    orig = spectra.coherence

    def wrapped(s):
        c = np.array(orig(s))
        c[1, 0, 1] = np.nan
        return c
    monkeypatch.setattr(spectra, 'coherence', wrapped)
    r = _exit_1_with(tmp_path, clean, {'finite', 'coherence'})
    assert r['man']['verification']['gates']['finite']['coherence_finite_where_defined'] is False


def test_zero_response_detector_has_undefined_coherence_and_passes(tmp_path, clean, monkeypatch):
    """A detector with zero response and no detector noise: S_ii = 0, its
    coherences are NaN (undefined) and every gate passes (exit 0)."""
    def edit(r):
        r['K'][:, 1, :] = 0.0
    _patch_kernel(monkeypatch, edit)
    out = tmp_path/'zero'
    assert _main(clean['path'], out) == 0
    r = _read(out)
    c = r['z']['coherence']
    assert np.all(np.isnan(c[:, 1, :])) and np.all(np.isnan(c[:, :, 1]))
    assert np.all(c[:, 0, 0] == 1.0)
    assert r['man']['verification']['gates']['finite']['n_coherence_undefined'] == 3*6


@pytest.mark.parametrize('bound,code', [(1.0e-30, 1), (1.0e-3, 0)])
def test_backward_error_bound_from_the_case(tmp_path, bound, code):
    """verification.max_backward_error of the noise-sim case is the gate's
    bound (exit 1 below the achieved backward error, 0 above), recorded as
    the threshold; the base case's bound would pass both."""
    p = _write(tmp_path, _small_doc(verification={'max_backward_error': bound}))
    out = tmp_path/'out'
    assert _main(p, out) == code
    r = _read(out)
    g = r['man']['verification']['gates']['backward_error']
    assert g['threshold'] == bound and r['man']['verification']['max_backward_error'] == bound
    assert _failing(r['man']['verification']['gates']) == ({'backward_error'} if code else set())
    assert 0 < r['z']['backward_error'].max() <= 1.0e-12


#: what a failing solve raises: a non-finite solve, an exactly singular factorization, and a
#: singular dense solve (numpy's LinAlgError, a ValueError)
SOLVE_ERRORS = [FloatingPointError, RuntimeError, np.linalg.LinAlgError]


@pytest.mark.parametrize('error', SOLVE_ERRORS)
def test_a_failed_solve_leaves_a_nan_row_and_exits_1(tmp_path, monkeypatch, error):
    """A solve that fails at one omega (``error`` from the
    per-omega response) is not an abort: K and the backward error carry a
    NaN row there, solve_failed flags it (npz and manifest, with the
    error), every other row equals the clean run bit for bit, the band
    variance is not computed, and the finiteness check fails (exit 1)."""
    d = _small_doc(band_variances=[dict(name='b', band_hz=[1.0e-3, 1.0e+1])])
    p = _write(tmp_path, d)
    ref = tmp_path/'ref'
    assert _main(p, ref) == 0
    z0 = _read(ref)['z']
    bad = float(z0['omega_rad_s'][2])
    orig = ns.mode_responses

    def wrapped(system, modes, omega, *args, **kwargs):
        if float(omega) == bad:
            raise error('injected failure')
        return orig(system, modes, omega, *args, **kwargs)
    monkeypatch.setattr(ns, 'mode_responses', wrapped)
    out = tmp_path/'out'
    assert _main(p, out) == 1
    assert _names(out) == OUTPUTS
    r = _read(out)
    z, man = r['z'], r['man']
    assert np.array_equal(z['solve_failed'], np.arange(6) == 2)
    assert np.all(np.isnan(z['K'][2])) and np.all(np.isnan(z['backward_error'][2]))
    assert np.all(np.isnan(z['S_y'][2]))
    keep = np.arange(6) != 2
    for key in ('K', 'backward_error', 'S_y', 'apsd', 'S_q'):
        assert np.array_equal(z[key][keep], z0[key][keep]), key
    assert np.array_equal(z['omega_rad_s'], z0['omega_rad_s'])
    assert np.all(np.isnan(z['band_variance']))
    assert man['band_variances'][0]['computed'] is False
    assert man['band_variances'][0]['variance'] is None
    # the grid-based band fields do not depend on the solve
    assert np.array_equal(z['band_variance_computed'], [False])
    assert np.array_equal(z0['band_variance_computed'], [True])
    assert np.all(np.isfinite(z0['band_variance']))
    for key in ('band_variance_f_lo_hz', 'band_variance_f_hi_hz',
                'band_variance_below_verified_band', 'band_variance_verified_band_checked',
                'band_variance_above_verified_band', 'band_variance_advected_above_omega_res'):
        assert np.array_equal(z[key], z0[key]), key
    sf = man['flags']['solve_failed']
    assert sf['count'] == 1 and sf['omega_rad_s'] == [bad]
    assert sf['errors'] == [dict(omega_rad_s=bad, error=f'{error.__name__}: injected failure')]
    assert _failing(man['verification']['gates']) >= {'finite'}
    assert man['verification']['gates']['finite']['failing_omega_rad_s'] == [bad]
    assert man['verification_passed'] is False


def test_failed_rows_keep_their_flags_and_the_band_fields(tmp_path, monkeypatch):
    """Example 2 with its grid extended to 1e4 rad/s (61 log points) and a
    band reaching above the verified band; the solve fails at the first
    omega (0.01 rad/s: below the verified band and below omega_res) and the
    last (1e4: above it). The failed rows keep their verified-band flags
    (below / above, from omega against the base band) and, for the
    advected mode only, advected_above_omega_res = True (unverified), even
    where the clean value is False. Every band's grid fields are recorded:
    the edges, the below flag (from_below_band True) and the above /
    advected flags of its grid points, computed here from the expected
    per-frequency flags; band_variance_computed is False for every band and
    the variances NaN, while the clean run has them True and finite."""
    d = yaml.safe_load((NOISE_DIR/f'{EX2}.yaml').read_text())
    d['base_case'] = str(_base_path(FLOW_1G))
    d['frequency'] = dict(unit='rad/s', min=1.0e-2, max=1.0e+4, n_points=61, spacing='log')
    d['band_variances'].append(dict(name='to_top', band_hz=[1.0e+1, 2.0e+3]))
    p = _write(tmp_path, d)
    ref = tmp_path/'ref'
    assert _main(p, ref) == 0
    r0 = _read(ref)
    z0 = r0['z']
    omega = z0['omega_rad_s']
    assert np.allclose(omega, np.geomspace(1.0e-2, 1.0e+4, 61), rtol=1e-15, atol=0)
    bad = {float(omega[0]), float(omega[-1])}
    orig = ns.mode_responses

    def wrapped(system, modes, w, *args, **kwargs):
        if float(w) in bad:
            raise FloatingPointError('injected non-finite solve')
        return orig(system, modes, w, *args, **kwargs)
    monkeypatch.setattr(ns, 'mode_responses', wrapped)
    out = tmp_path/'out'
    assert _main(p, out) == 1
    r = _read(out)
    z, man = r['z'], r['man']
    failed = np.zeros(61, dtype=bool)
    failed[[0, -1]] = True
    assert np.array_equal(z['solve_failed'], failed)
    lo, hi = _base_yaml(FLOW_1G)['band']
    res = _own_omega_res(FLOW_1G)
    below, above = omega < lo, omega > hi
    assert below[0] and above[-1] and omega[0] < res
    adv = (omega > res) | failed
    assert np.array_equal(z['below_verified_band'], below)
    assert np.array_equal(z['above_verified_band'], above)
    assert np.array_equal(z['advected_above_omega_res'][:, 1], adv)
    assert not z['advected_above_omega_res'][:, 0].any()
    assert not z0['advected_above_omega_res'][0, 1]           # clean: verified there
    keep = ~failed
    assert np.array_equal(z['K'][keep], z0['K'][keep])
    f = z['f_hz']
    names = [b['name'] for b in d['band_variances']]
    assert list(z['band_variance_names']) == names
    want = {}
    for b in d['band_variances']:
        sel = (f >= b['band_hz'][0]) & (f <= b['band_hz'][1])
        fs = f[sel]
        want[b['name']] = (fs[0], fs[-1], int(sel.sum()), bool(fs[0] < lo/TWO_PI),
                           bool(above[sel].any()), bool(adv[sel].any()))
    assert [want[n][3] for n in names] == [False, False, True, False]
    assert [want[n][4] for n in names] == [False, False, False, True]
    for i, n in enumerate(names):
        flo, fhi, npts, b_below, b_above, b_adv = want[n]
        assert (z['band_variance_f_lo_hz'][i], z['band_variance_f_hi_hz'][i]) == (flo, fhi), n
        assert bool(z['band_variance_below_verified_band'][i]) is b_below, n
        assert bool(z['band_variance_above_verified_band'][i]) is b_above, n
        assert bool(z['band_variance_advected_above_omega_res'][i]) is b_adv, n
        assert bool(z['band_variance_verified_band_checked'][i]) is True, n
        rec = man['band_variances'][i]
        assert (rec['name'], rec['computed'], rec['variance']) == (n, False, None)
        assert (rec['n_points'], rec['below_verified_band'], rec['above_verified_band'],
                rec['advected_above_omega_res']) == (npts, b_below, b_above, b_adv), n
        assert rec['f_lo_hz'] == flo and rec['f_hi_hz'] == fhi
    assert np.array_equal(z['band_variance_computed'], [False]*4)
    assert np.all(np.isnan(z['band_variance']))
    assert np.array_equal(z0['band_variance_computed'], [True]*4)
    assert np.all(np.isfinite(z0['band_variance']))
    for key in ('band_variance_f_lo_hz', 'band_variance_f_hi_hz',
                'band_variance_below_verified_band', 'band_variance_above_verified_band'):
        assert np.array_equal(z[key], z0[key]), key
    assert man['arrays']['band_variance_computed']['axes'] == ['band']
    assert man['arrays']['band_variance_computed']['unit'] == 'boolean flag'
    fl = man['flags']
    assert fl['solve_failed']['count'] == 2
    assert fl['below_verified_band']['count'] == int(below.sum())
    assert fl['above_verified_band']['count'] == int(above.sum())
    assert fl['advected_above_omega_res']['per_mode']['A_advected']['count'] == int(adv.sum())


@pytest.mark.parametrize('error', SOLVE_ERRORS)
def test_every_solve_failed_is_invalid(tmp_path, monkeypatch, capsys, error):
    def wrapped(*args, **kwargs):
        raise error('injected')
    monkeypatch.setattr(ns, 'mode_responses', wrapped)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, _small_doc()), out) == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert f'every noise solve failed (first: {error.__name__}: injected)' in err


@pytest.mark.parametrize('error', [ValueError, UnicodeError, TypeError])
def test_another_error_in_a_solve_is_not_a_failed_solve(tmp_path, monkeypatch, capsys, error):
    """Only LinAlgError of the ValueErrors is a failed solve: any other one at one omega ends in
    exit 2 without outputs, as an invalid input does."""
    orig, calls = ns.mode_responses, []

    def wrapped(system, modes, omega, *args, **kwargs):
        calls.append(float(omega))
        if len(calls) == 3:
            raise error('injected refusal')
        return orig(system, modes, omega, *args, **kwargs)
    monkeypatch.setattr(ns, 'mode_responses', wrapped)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, _small_doc()), out) == 2
    assert not out.exists() and 'injected refusal' in capsys.readouterr().err
    assert len(calls) == 3                      # no second, omega-by-omega pass


def test_a_refusal_inside_the_omega_by_omega_pass_is_not_a_nan_row(monkeypatch):
    """The whole-grid solve fails with a LinAlgError; a ValueError of a single solve after it
    leaves compute_kernel, and is not recorded as a failed omega."""
    monkeypatch.setattr(ns, 'refuse_cell_system', lambda *a, **k: None)

    def kernel(system, modes, detectors, omega):
        if omega.size > 1:
            raise np.linalg.LinAlgError('Singular matrix')
        raise ValueError('a refusal')
    monkeypatch.setattr(ns, 'kernel', kernel)
    with pytest.raises(ValueError, match='^a refusal$'):
        run_noise.compute_kernel(None, [], [], np.array([1.0, 2.0]))


@pytest.mark.parametrize('where', ['build_modes', '_units'])
def test_an_unexpected_exception_exits_2_without_a_manifest(tmp_path, monkeypatch, capsys,
                                                             where):
    """Exit 1 is reserved for a gate failure: a TypeError
    raised while building the modes (before any output) or while writing
    the manifest (after spectra.npz and resolved_config.json) exits 2 with
    its type in the message, no manifest.json and no lock."""
    def boom(*args, **kwargs):
        raise TypeError('injected type error')
    monkeypatch.setattr(run_noise, where, boom)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, _small_doc()), out) == 2
    err = capsys.readouterr().err
    assert 'noise case failed' in err and 'TypeError' in err and 'injected type error' in err
    if where == 'build_modes':
        assert not out.exists()
    else:
        assert _names(out) == {'spectra.npz', 'resolved_config.json'}


def test_invalid_input_exits_2_and_writes_nothing(tmp_path, capsys):
    d = _small_doc()
    d['detectors'][1]['x_hi_cm'] = 150.0
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 2
    assert not out.exists()
    assert 'noise case failed' in capsys.readouterr().err
    assert _main(tmp_path/'missing.yaml', out) == 2
    assert not out.exists()


# ======================================================= the CLI (subprocess)

def _cli(args, cwd=ROOT):
    env = dict(os.environ, PYTHONPATH=PYPATH)
    return subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_noise', *args],
                          cwd=cwd, env=env, capture_output=True, text=True, timeout=600)


def test_ci_step_runs_one_example_from_the_installed_package(tmp_path):
    """The workflow file has one step that runs this example case with run_noise on the installed
    package; the same command (fresh output directory) exits 0 here and reports every gate."""
    if not (ROOT/'.github'/'workflows'/'ci.yml').is_file():
        pytest.skip('not part of this release')
    cmd = ('python -m msrnoise.workflows.run_noise configs/noise/flowing_slab_1g_windows.yaml '
           '--output-dir out/flowing_slab_1g_windows\n')
    assert (ROOT/'.github'/'workflows'/'ci.yml').read_text().count(cmd) == 1
    _run_the_ci_example(tmp_path)


def _run_the_ci_example(tmp_path):
    """Run the example case of the workflow step: exit 0, every gate passes, the three outputs."""
    out = tmp_path/'ci_noise'
    proc = _cli(['configs/noise/flowing_slab_1g_windows.yaml', '--output-dir', str(out)])
    assert proc.returncode == 0, proc.stderr
    for gate in GATES:
        assert f'check {gate}: pass' in proc.stdout
    assert _names(out) == OUTPUTS


def test_cli_exit_codes_1_and_2(tmp_path):
    """Through the interpreter: a gate failure (a backward-error bound
    below the achieved one) exits 1 with the outputs written; an invalid
    case exits 2 with nothing written; --help states the codes."""
    p = _write(tmp_path, _small_doc(verification={'max_backward_error': 1.0e-30}), 'g.yaml')
    out = tmp_path/'g'
    proc = _cli([str(p), '--output-dir', str(out)])
    assert proc.returncode == 1, proc.stderr
    assert 'check backward_error: FAIL' in proc.stdout and _names(out) == OUTPUTS
    bad = _small_doc()
    bad['modes'][0]['terms'][0]['unit'] = 'n/(cm^3 s)'
    p = _write(tmp_path, bad, 'bad.yaml')
    out = tmp_path/'bad'
    proc = _cli([str(p), '--output-dir', str(out)])
    assert proc.returncode == 2 and 'noise case failed' in proc.stderr
    assert not out.exists()
    proc = _cli(['--help'])
    assert proc.returncode == 0
    lines = [ln.strip() for ln in proc.stdout.splitlines()]
    i = lines.index('exit codes:')
    assert lines[i+1:i+5] == ['0 pass', '1 verification failure: a check failed; all outputs written',
                              '(verification_passed: false)',
                              '2 invalid input (ConfigError) or any other error; no manifest '
                              'written']
    proc = _cli([])
    assert proc.returncode == 2


# ======================================================= outputs: marker, append-only, repeat

def test_manifest_is_written_last(tmp_path, monkeypatch):
    """The manifest is the completion marker: a failure while building it
    (after spectra.npz and resolved_config.json are written) leaves no
    manifest.json and no lock (exit 2); a failing npz write leaves no
    manifest either."""
    p = _write(tmp_path, _small_doc())

    def boom(*args, **kwargs):
        raise RuntimeError('injected manifest failure')
    monkeypatch.setattr(run_noise, '_flag_summary', boom)
    out = tmp_path/'a'
    assert _main(p, out) == 2
    assert _names(out) == {'spectra.npz', 'resolved_config.json'}
    monkeypatch.undo()

    def no_npz(*args, **kwargs):
        raise OSError('injected npz failure')
    monkeypatch.setattr(run_noise.np, 'savez', no_npz)
    out = tmp_path/'b'
    assert _main(p, out) == 2
    assert 'manifest.json' not in _names(out) and '.writing' not in _names(out)


def test_outputs_are_append_only(tmp_path, clean):
    """A directory holding any output (or a .writing lock) is refused (exit
    2) and left as it was; an existing empty directory is fresh."""
    before = {n: _sha(clean['out']/n) for n in OUTPUTS}
    assert _main(clean['path'], clean['out']) == 2
    assert {n: _sha(clean['out']/n) for n in OUTPUTS} == before
    for name in sorted(OUTPUTS):
        out = tmp_path/f'only_{name}'
        out.mkdir()
        (out/name).write_text('x')
        assert _main(clean['path'], out) == 2
        assert _names(out) == {name} and (out/name).read_text() == 'x'
    out = tmp_path/'locked'
    out.mkdir()
    (out/'.writing').write_text('')
    assert _main(clean['path'], out) == 2
    assert _names(out) == {'.writing'}
    out = tmp_path/'empty'
    out.mkdir()
    assert _main(clean['path'], out) == 0 and _names(out) == OUTPUTS


def test_default_output_dir_is_the_case_outputs_dir_relative_to_cwd(tmp_path, monkeypatch):
    p = _write(tmp_path, _small_doc(outputs=dict(format='npz', dir='rel/out')))
    monkeypatch.chdir(tmp_path)
    assert run_noise.main([str(p)]) == 0
    assert _names(tmp_path/'rel'/'out') == OUTPUTS


def test_outputs_repeat_bitwise(tmp_path, examples):
    """A second run of example 2 (same process, same thread count) gives
    bit-identical arrays and resolved_config.json; the manifests differ
    only in timestamp, wall time and the npz file's sha256."""
    out = tmp_path/'again'
    assert _main(NOISE_DIR/f'{EX2}.yaml', out) == 0
    r, r0 = _read(out), examples[EX2]
    assert set(r['z']) == set(r0['z'])
    for k in r['z']:
        assert np.array_equal(r['z'][k], r0['z'][k]), k
        assert r['z'][k].dtype == r0['z'][k].dtype, k
    assert (out/'resolved_config.json').read_bytes() == (r0['out']/'resolved_config.json').read_bytes()
    m, m0 = copy.deepcopy(r['man']), copy.deepcopy(r0['man'])
    for x in (m, m0):
        for key in ('timestamp_utc', 'wall_time_s'):
            x.pop(key)
        x['artifacts_sha256'].pop('spectra.npz')
    assert m == m0


# ======================================================= orientation and detector options

def test_cross_phase_sign_of_a_pure_delay_through_run_noise(tmp_path):
    """S_ij = E[Y_i conj(Y_j)] in the stored data: two detectors identical
    except a delay t2 - t1 = 0.02 s in detector 2's electronics give arg
    S_12 = +omega (t2 - t1) (below pi on this grid, so unwrapped; 1e-12
    rad), coherence 1 (one mode, 1e-12) and equal APSDs (1e-14)."""
    d = _small_doc(detectors=[dict(name='one', kind='uniform', normalization='own',
                                   electronics={'delay_s': 0.01}),
                              dict(name='two', kind='uniform', normalization='own',
                                   electronics={'delay_s': 0.03})])
    out = tmp_path/'delay'
    assert _main(_write(tmp_path, d), out) == 0
    z = _read(out)['z']
    w = z['omega_rad_s']
    assert np.all(w*0.02 < np.pi)
    assert np.allclose(z['phase'][:, 0, 1], w*0.02, rtol=0, atol=1e-12)
    assert np.allclose(z['phase'][:, 1, 0], -w*0.02, rtol=0, atol=1e-12)
    assert np.allclose(z['coherence'][:, 0, 1], 1.0, rtol=0, atol=1e-12)
    assert np.allclose(z['apsd'][:, 1], z['apsd'][:, 0], rtol=1e-14, atol=0)


def test_orientation_and_detector_options_with_three_detectors_two_modes(tmp_path):
    """D = 3 detectors, M = 2 modes: K is stored [f, detector, mode]
    (shape (F, 3, 2)); column m is the response of mode m (equal to a
    one-mode run bit for bit); 'own' = absolute / y0 and electronics
    E(omega) = gain exp(-i omega delay)/(1 + i omega tau) on top, written
    out here (1e-14); S_q is [f, mode, mode] with the per-mode levels in
    mode order."""
    d = _small_doc(
        modes=[dict(name='A', terms=[dict(kind='absorption', unit='1/cm')]),
               dict(name='F', terms=[dict(kind='fission', unit='1/cm',
                                          shape={'kind': 'window', 'x_lo_cm': 0.0,
                                                 'x_hi_cm': 30.0})])],
        detectors=[dict(name='abs', kind='uniform', normalization='absolute'),
                   dict(name='own', kind='uniform', normalization='own'),
                   dict(name='elec', kind='uniform', normalization='own',
                        electronics={'gain': 2.0, 'time_constant_s': 1.0e-2, 'delay_s': 0.05})],
        source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=[1.0e-10, 3.0e-10]))
    out = tmp_path/'three'
    assert _main(_write(tmp_path, d, 'three.yaml'), out) == 0
    z = _read(out)['z']
    assert z['K'].shape == (6, 3, 2) and z['S_q'].shape == (6, 2, 2)
    assert np.all(z['S_q'][:, 0, 0] == 1.0e-10) and np.all(z['S_q'][:, 1, 1] == 3.0e-10)
    assert np.all(z['S_q'][:, 0, 1] == 0)
    one = copy.deepcopy(d)
    one['modes'] = one['modes'][1:]
    one['source_csd']['level'] = 3.0e-10
    out1 = tmp_path/'one'
    assert _main(_write(tmp_path, one, 'one.yaml'), out1) == 0
    z1 = _read(out1)['z']
    assert np.array_equal(z['K'][:, :, 1], z1['K'][:, :, 0])
    y0 = z['y0']
    assert y0[0] == y0[1] == y0[2]
    w = z['omega_rad_s']
    e = 2.0*np.exp(-1j*w*0.05)/(1 + 1j*w*1.0e-2)
    assert _rel_absmax(z['K'][:, 1, :], z['K'][:, 0, :]/y0[0]) <= 1e-14
    assert _rel_absmax(z['K'][:, 2, :], z['K'][:, 1, :]*e[:, None]) <= 1e-14


# ======================================================= YAML parameters reach the library

# Non-symmetric parameters on the stagnant seed (64 cells of 1.5625 cm): a
# swapped sign, a dropped or wrong parameter changes K, S_q or S_e.
_N = 64
_DX = 100.0/_N
_X = (np.arange(_N) + 0.5)*_DX
_RE = (0.2 + (np.arange(_N)/63.0)**2).tolist()
_IM = (np.sin(0.37*np.arange(_N)) - 0.1).tolist()
_WIN = (12.3, 47.9)
_GAUSS = (63.0, 7.5)
_COEF_W, _COEF_E = -2.5, 1.7
_POINT = 71.3
_LEVELS = [1.0e-8, 2.0e-12, 3.0e-4]           # S_q: per rad/s, one-sided
_NOISE = {'w': 3.0e-10, 'p': 1.0e-10}        # S_e: per Hz, two-sided (YAML order != detector order)
_ELEC = {'gain': -1.5, 'time_constant_s': 2.0e-3, 'delay_s': 1.0e-2}


def _param_doc(modes, detectors):
    return _small_doc(
        frequency=dict(unit='rad/s', min=1.0e-2, max=1.0e+2, n_points=5, spacing='log'),
        modes=modes, detectors=detectors,
        source_csd=dict(kind='white', unit=dict(per='rad/s', sides='one'),
                        level=_LEVELS[:len(modes)] + [1.0e-6]*max(0, len(modes)-3)),
        detector_noise=dict(kind='white', unit=dict(per='Hz', sides='two'), levels=dict(_NOISE)))


def _param_modes():
    return [dict(name='W', terms=[dict(kind='absorption', coefficient=_COEF_W,
                                       shape=dict(kind='window', x_lo_cm=_WIN[0],
                                                  x_hi_cm=_WIN[1]))]),
            dict(name='Gs', terms=[dict(kind='fission', unit='1/cm',
                                        shape=dict(kind='gaussian', x0_cm=_GAUSS[0],
                                                   width_cm=_GAUSS[1]))]),
            dict(name='E', terms=[dict(kind='source', coefficient=_COEF_E,
                                       shape=dict(kind='explicit', values=_RE, values_imag=_IM))])]


def _param_detectors(first):
    return [first, dict(name='u', kind='uniform', normalization='absolute'),
            dict(name='w', kind='window', x_lo_cm=5.5, x_hi_cm=30.25, normalization='own',
                 electronics=dict(_ELEC))]


@pytest.fixture(scope='module')
def param_runs(tmp_path_factory):
    """Run A: window / gaussian / complex explicit shapes, coefficients
    -2.5 and 1.7, a point detector at 71.3 cm, S_q per rad/s and S_e
    two-sided per Hz. Run B (independent references): the window and the
    gaussian as explicit cell values computed here, the window mode with
    coefficient 1, the complex shape split into its real and imaginary
    parts, and the point detector replaced by a window over exactly the
    cell holding 71.3 cm."""
    tmp = tmp_path_factory.mktemp('params')
    a = _param_doc(_param_modes(),
                   _param_detectors(dict(name='p', kind='point', x_cm=_POINT, normalization='own')))
    left = np.arange(_N)*_DX
    overlap = np.clip(np.minimum(left + _DX, _WIN[1]) - np.maximum(left, _WIN[0]), 0, None)/_DX
    gauss = np.exp(-(_X - _GAUSS[0])**2/(2*_GAUSS[1]**2))
    c = int(_POINT//_DX)
    b_modes = [dict(name='Wx', terms=[dict(kind='absorption', coefficient=_COEF_W,
                                           shape=dict(kind='explicit', values=overlap.tolist()))]),
               dict(name='Gx', terms=[dict(kind='fission', unit='1/cm',
                                           shape=dict(kind='explicit', values=gauss.tolist()))]),
               dict(name='Er', terms=[dict(kind='source', coefficient=_COEF_E,
                                           shape=dict(kind='explicit', values=_RE))]),
               dict(name='Ei', terms=[dict(kind='source', coefficient=_COEF_E,
                                           shape=dict(kind='explicit', values=_IM))]),
               dict(name='W1', terms=[dict(kind='absorption',
                                           shape=dict(kind='window', x_lo_cm=_WIN[0],
                                                      x_hi_cm=_WIN[1]))])]
    b = _param_doc(b_modes, _param_detectors(dict(name='p', kind='window', x_lo_cm=c*_DX,
                                                  x_hi_cm=(c+1)*_DX, normalization='own')))
    out = {}
    for tag, d in (('A', a), ('B', b)):
        o = tmp/tag
        assert _main(_write(tmp, d, f'{tag}.yaml'), o) == 0
        out[tag] = _read(o)
    out['cell'] = c
    return out


def test_yaml_parameters_equal_hand_built_library_calls(param_runs):
    """Run A's K equals noise_sim.kernel with the same parameters written
    out here (window [12.3, 47.9] coefficient -2.5; gaussian x0 63, width
    7.5; explicit values + i values_imag, coefficient 1.7; a point at 71.3
    cm; electronics gain -1.5, tau 2 ms, delay 10 ms) bit for bit; S_q is 2
    pi times the per-rad/s levels and S_e twice the two-sided per-Hz levels
    in detector order (each density in its own declared unit)."""
    z = param_runs['A']['z']
    system = ns.system_from_case(config.load_case(_base_path(SEED)))
    modes = [ns.Mode('W', (ns.Term('absorption', ns.window(*_WIN), 0, 'relative', _COEF_W),)),
             ns.Mode('Gs', (ns.Term('fission', ns.gaussian(*_GAUSS), 0, '1/cm', 1.0),)),
             ns.Mode('E', (ns.Term('source', ns.explicit(np.array(_RE) + 1j*np.array(_IM)), 0,
                                   'n/(cm^3 s)', _COEF_E),))]
    dets = [ns.Detector('p', 'point', x_cm=_POINT, normalization='own'),
            ns.Detector('u', 'uniform', normalization='absolute'),
            ns.Detector('w', 'window', x_lo_cm=5.5, x_hi_cm=30.25, normalization='own',
                        electronics=dict(_ELEC))]
    kr = ns.kernel(system, modes, dets, np.geomspace(1.0e-2, 1.0e+2, 5))
    assert np.array_equal(z['K'], kr['K'])
    assert np.array_equal(z['y0'], kr['y0'])
    want_q = np.zeros((5, 3, 3))
    want_q[:, np.arange(3), np.arange(3)] = TWO_PI*np.array(_LEVELS)
    assert np.allclose(z['S_q'], want_q, rtol=1e-15, atol=0)
    want_e = np.zeros((5, 3, 3))
    want_e[:, np.arange(3), np.arange(3)] = 2*np.array([_NOISE['p'], 0.0, _NOISE['w']])
    assert np.array_equal(z['S_e'], want_e)
    assert np.array_equal(z['S_y'], spectra.propagate_csd(kr['K'], z['S_q'], want_e))


def test_yaml_parameters_against_independent_references(param_runs):
    """Run A against run B (references built here, not from the shape and
    detector code under test), per mode and detector (abs-max relative,
    1e-12): the window shape = its cell overlap fractions; the gaussian =
    exp(-(x - x0)^2/(2 width^2)) at the cell centres; the complex explicit
    shape = real part + i imaginary part (linearity); coefficient -2.5 =
    -2.5 x the coefficient-1 response; the point detector = a window over
    exactly its cell. The point's position matters: the first cell's
    response differs by more than 1e-3."""
    za, zb = param_runs['A']['z'], param_runs['B']['z']
    Ka, Kb = za['K'], zb['K']
    pairs = {'window': (Ka[:, :, 0], Kb[:, :, 0]), 'gaussian': (Ka[:, :, 1], Kb[:, :, 1]),
             'complex explicit': (Ka[:, :, 2], Kb[:, :, 2] + 1j*Kb[:, :, 3]),
             'coefficient': (Ka[:, :, 0], _COEF_W*Kb[:, :, 4])}
    for what, (got, ref) in pairs.items():
        for d in range(3):
            assert _rel_absmax(got[:, d], ref[:, d]) <= 1e-12, (what, d)
    # the point detector (run A, detector 0) against the one-cell window (run B, detector 0)
    for m, mb in ((0, 0), (1, 1)):
        assert _rel_absmax(Ka[:, 0, m], Kb[:, 0, mb]) <= 1e-12, m
    assert _rel_absmax(Ka[:, 0, 2], Kb[:, 0, 2] + 1j*Kb[:, 0, 3]) <= 1e-12
    system = ns.system_from_case(config.load_case(_base_path(SEED)))
    first = ns.kernel(system, [ns.Mode('W', (ns.Term('absorption', ns.window(*_WIN), 0,
                                                      'relative', _COEF_W),))],
                      [ns.Detector('c0', 'point', x_cm=0.0, normalization='own')],
                      za['omega_rad_s'])['K'][:, 0, 0]
    assert _rel_absmax(Ka[:, 0, 0], first) > 1e-3
    assert param_runs['cell'] == 45


def test_band_flags_include_the_band_upper_edge(tmp_path):
    """A band's above_verified_band / advected_above_omega_res are the
    flags of all its grid points, its last included: on the 1-G flowing
    base with an advected mode (grid 0.1..1e4 rad/s, 40 log points), a band
    ending at the first point above omega_res carries the advected flag, a
    band ending at the first point above 1e3 rad/s the above flag (in both,
    only the last point is flagged, checked here first), and a band of
    points below omega_res carries neither."""
    omega = np.geomspace(1.0e-1, 1.0e+4, 40)
    f = omega/TWO_PI
    res = _own_omega_res(FLOW_1G)
    i_adv = int(np.argmax(omega > res))
    i_top = int(np.argmax(omega > 1.0e+3))

    def band(i0, i1):
        return [float(f[i0]*(1 - 1e-9)), float(f[i1]*(1 + 1e-9))]
    bands = [dict(name='adv_edge', band_hz=band(1, i_adv)),
             dict(name='top_edge', band_hz=band(i_top - 3, i_top)),
             dict(name='quiet', band_hz=band(1, i_adv - 1))]
    for b, i1, flagged in ((bands[0], i_adv, omega > res), (bands[1], i_top, omega > 1.0e+3)):
        sel = (f >= b['band_hz'][0]) & (f <= b['band_hz'][1])
        assert np.flatnonzero(sel)[-1] == i1 and np.flatnonzero(sel & flagged).tolist() == [i1]
    d = dict(name='edges', base_case=str(_base_path(FLOW_1G)),
             frequency=dict(unit='rad/s', min=1.0e-1, max=1.0e+4, n_points=40, spacing='log'),
             modes=[dict(name='adv', terms=[dict(kind='absorption', shape={'kind': 'advected'})])],
             detectors=[dict(name='u', kind='uniform', normalization='own')],
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0e-6),
             band_variances=bands, output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/edges'))
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0
    r = _read(out)
    z = r['z']
    assert np.allclose(z['omega_rad_s'], omega, rtol=1e-15, atol=0)
    assert np.array_equal(z['band_variance_advected_above_omega_res'], [True, True, False])
    assert np.array_equal(z['band_variance_above_verified_band'], [False, True, False])
    assert np.array_equal(z['band_variance_below_verified_band'], [False, False, False])
    recs = r['man']['band_variances']
    assert [x['advected_above_omega_res'] for x in recs] == [True, True, False]
    assert [x['above_verified_band'] for x in recs] == [False, True, False]


# ======================================================= zero-forcing modes and the record
#
# The decision on zero forcing. Z3: run_noise refuses, before
# the solve, a mode whose assembled forcing (neutron and precursor parts) is
# exactly zero at any omega, naming the mode (repr) and omega (repr of the
# float, rad/s): exit 2, no output directory. No tolerance. Z4: the manifest
# key forcing_max_abs, reported only, holds max |b_n| and max |b_C| (null
# without a precursor part) per mode at each omega of the npz omega_rad_s.
# Expected values are built here from the forcing definitions (absorption
# -delta shape phi0; fission chi_p (1 - beta_h) delta_h shape phi0_h on the
# neutron rows, beta_h delta_h shape phi0_h on the precursor row), the base
# cases' YAML and the system's critical state.

ZERO_N = 512
ZERO_OMEGA = np.geomspace(1.0e-2, 1.0e+3, 11)          # the specified grid (rad/s)
_OMEGA_001 = r"(?<![\d.])0\.01(?![\d])"                # repr(float(0.01)), as a number


def _zero_doc(terms) -> dict:
    """The specified common R1-R3 / N1-N4 configuration: base
    t1_flowing_slab_1g; 11 log points in [1e-2, 1e3] rad/s; detectors
    upstream [0, 25] and downstream [75, 100] (window, own, group 0);
    white source 1e-6 per Hz, one-sided; one mode Z of the given terms."""
    return dict(name='b77', base_case=str(_base_path(FLOW_1G)),
                frequency=dict(unit='rad/s', min=1.0e-2, max=1.0e+3, n_points=11,
                               spacing='log'),
                modes=[dict(name='Z', terms=terms)],
                detectors=[dict(name='upstream', kind='window', x_lo_cm=0.0, x_hi_cm=25.0,
                                normalization='own', groups=0),
                           dict(name='downstream', kind='window', x_lo_cm=75.0,
                                x_hi_cm=100.0, normalization='own', groups=0)],
                source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0e-6),
                output_convention=dict(per='Hz', sides='one'),
                outputs=dict(format='npz', dir='00runs/noise/b77'))


_UNI = dict(kind='absorption', unit='relative', groups=0)
ZERO_TERMS = {
    'R1': [dict(_UNI, shape={'kind': 'explicit', 'values': [0.0]*ZERO_N})],
    'R2': [dict(_UNI, coefficient=1.0), dict(_UNI, coefficient=-1.0)],
    'R3': [dict(_UNI, shape={'kind': 'gaussian', 'x0_cm': 2.0e+2, 'width_cm': 1.0})],
    'R2a': [dict(_UNI, shape={'kind': 'advected'}, coefficient=1.0),        # advected pair
            dict(_UNI, shape={'kind': 'advected'}, coefficient=-1.0)],
    'N1': [dict(_UNI, shape={'kind': 'gaussian', 'x0_cm': 1.1e+2, 'width_cm': 5.0})],
    'N2': [dict(_UNI, coefficient=1.0), dict(_UNI, coefficient=-0.9999999999999998)],
    'N3': [dict(_UNI, shape={'kind': 'explicit', 'values': [1.0e-160]*ZERO_N})],
    'N4': [dict(_UNI, shape={'kind': 'explicit', 'values': [1.0e-310]*ZERO_N})],
}


def _zero_path(tmp_path, name) -> Path:
    return _write(tmp_path, _zero_doc(ZERO_TERMS[name]), f'{name}.yaml')


def _cell_centers() -> np.ndarray:
    geo = _base_yaml(FLOW_1G)['geometry']
    return (np.arange(geo['n_cells']) + 0.5)*(geo['length_cm']/geo['n_cells'])


def test_zero_case_data_built_here():
    """The specified arithmetic, checked on the base case's mesh: R3's
    gaussian is exactly 0.0 at all 512 cell centers, N1's lies in
    [1.2e-105, 0.130] (none zero), and N2's second coefficient is
    -(1 - 2^-52), so 1.0 + c2 != 0."""
    x = _cell_centers()
    assert x.size == ZERO_N
    assert np.all(np.exp(-((x - 2.0e+2)/1.0)**2/2) == 0.0)
    g1 = np.exp(-((x - 1.1e+2)/5.0)**2/2)
    assert 1.2e-105 < g1.min() < 1.3e-105 and 0.12 < g1.max() < 0.131
    c2 = ZERO_TERMS['N2'][1]['coefficient']
    assert c2 == -(1 - 2.0**-52) and 1.0 + c2 == 2.0**-52
    assert np.geomspace(1.0e-2, 1.0e+3, 11)[0] == 0.01 and repr(float(ZERO_OMEGA[0])) == '0.01'


def test_r1_all_zero_explicit_shape_exits_2_with_nothing_written(tmp_path, capsys):
    """R1 through main: exit 2 (the loader's ConfigError, Z2), its message
    on stderr, no output directory."""
    out = tmp_path/'out'
    assert _main(_zero_path(tmp_path, 'R1'), out) == 2
    err = capsys.readouterr().err
    assert 'noise case failed: mode Z term 0:' in err and 'zero' in err, err
    assert not out.exists()


@pytest.mark.parametrize('name', ['R2', 'R3', 'R2a'])
def test_zero_forcing_mode_exits_2_naming_the_mode_and_omega(tmp_path, capsys, name):
    """R2 (cancelling uniform terms 1.0 and -1.0), R3 (a gaussian that
    is 0.0 on every cell) and R2a (cancelling advected terms 1.0 and -1.0,
    so the mode is advected: Z3 has no advected exemption)
    load, then exit 2 by Z3, naming 'Z' and the first grid omega
    0.01 rad/s; no output directory."""
    path = _zero_path(tmp_path, name)
    case = config.load_noise_sim(path)          # loads: Z2 is an explicit-shape rule
    assert [m.advected for m in run_noise.build_modes(case)] == [name == 'R2a']
    out = tmp_path/'out'
    assert _main(path, out) == 2
    err = capsys.readouterr().err
    assert err.startswith('noise case failed: ') and "'Z'" in err, err
    assert re.search(_OMEGA_001, err) and 'rad/s' in err, err
    assert not out.exists()


def test_zero_forcing_refusal_comes_before_the_solve(tmp_path, monkeypatch):
    """The zero-forcing refusal runs in run() after build_modes and before compute_kernel: R2
    raises ValueError (naming 'Z' and 0.01) with compute_kernel never
    called."""
    calls = []

    def spy(*args, **kwargs):
        calls.append(args)
        raise AssertionError('compute_kernel reached')
    monkeypatch.setattr(run_noise, 'compute_kernel', spy)
    with pytest.raises(ValueError) as exc:
        run_noise.run(_zero_path(tmp_path, 'R2'))
    assert "'Z'" in str(exc.value) and re.search(_OMEGA_001, str(exc.value))
    assert calls == []


def test_cli_exits_2_on_r1_and_r2(tmp_path):
    """Through the interpreter: R1 (load) and R2 (run time) exit 2 with
    'noise case failed' on stderr and no output directory."""
    for name, where in (('R1', 'mode Z term 0:'), ('R2', "'Z'")):
        out = tmp_path/f'cli_{name}'
        proc = _cli([str(_zero_path(tmp_path, name)), '--output-dir', str(out)])
        assert proc.returncode == 2, proc.stderr
        assert 'noise case failed' in proc.stderr and where in proc.stderr, proc.stderr
        assert not out.exists()


def test_help_names_the_zero_forcing_refusal_under_exit_2():
    """The --help exit-code block lists the zero-forcing mode under 2."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), pytest.raises(SystemExit) as exc:
        run_noise.main(['--help'])
    assert exc.value.code == 0
    lines = [ln.strip() for ln in buf.getvalue().splitlines()]
    i = lines.index('exit codes:')
    assert lines[i+4].startswith('2 invalid input')
    assert 'zero-forcing mode' in lines[i+5]


@pytest.mark.parametrize('name', ['N1', 'N2', 'N3', 'N4'])
def test_nonzero_forcing_cases_are_not_refused(tmp_path, capsys, systems, record_property,
                                               name):
    """N1 (gaussian at 110 cm, width 5 cm), N2 (coefficients 1.0 and
    -(1 - 2^-52)), N3 (512 values 1e-160, the documented underflow limit)
    and N4 (512 subnormal values 1e-310) are not refused by Z1-Z3: exit 0
    or 1 (an exit 2 for another reason fails here and is a finding), the
    outputs written, no zero-forcing message. The forcing record, built
    here: N1 sigma_a max(g phi0); N2 positive at every omega and at most a
    few ulp of sigma_a max(phi0); N3 1e-160 sigma_a max(phi0); N4
    1e-310 sigma_a max(phi0) (subnormal, relative precision about 5e-12).
    The exit code, the largest APSD and the record are recorded."""
    out = tmp_path/'out'
    rc = _main(_zero_path(tmp_path, name), out)
    err = capsys.readouterr().err
    record_property('exit_code', rc)
    assert rc in (0, 1), err
    assert 'zero' not in err, err
    assert _names(out) == OUTPUTS
    r = _read(out)
    z, rec = r['z'], r['man']['forcing_max_abs']
    record_property('apsd_max', float(np.abs(z['apsd']).max()))
    assert list(rec['per_mode']) == ['Z'] and rec['reported_only'] is True
    neutron = np.array(rec['per_mode']['Z']['neutron'])
    assert rec['per_mode']['Z']['precursor'] is None
    assert neutron.shape == z['omega_rad_s'].shape == (11,)
    record_property('forcing_neutron_min', float(neutron.min()))
    record_property('forcing_neutron_max', float(neutron.max()))
    s = systems[FLOW_1G]
    sa, phi0 = float(s.group_values('sigma_a')[0]), s.phi0[0]
    assert np.all(neutron > 0)
    if name == 'N1':
        g = np.exp(-((_cell_centers() - 1.1e+2)/5.0)**2/2)
        np.testing.assert_allclose(neutron, sa*np.max(g*phi0), rtol=1e-14, atol=0)
    elif name == 'N2':
        assert neutron.max() <= 4*2.0**-52*sa*phi0.max()
    elif name == 'N3':
        np.testing.assert_allclose(neutron, 1.0e-160*sa*phi0.max(), rtol=1e-14, atol=0)
    else:
        assert np.all(neutron < 2.2250738585072014e-308)      # subnormal
        np.testing.assert_allclose(neutron, 1.0e-310*sa*phi0.max(), rtol=1e-10, atol=0)


# ------------------------------------------------- mode_forcing_record on stub modes

class _StubMode:
    """A duck-typed mode: a name and forcing(system, omega) -> (b_n, b_C)."""

    def __init__(self, name, fn):
        self.name, self.fn, self.seen = name, fn, []

    def forcing(self, system, omega):
        self.seen.append((system, omega))
        return self.fn(omega)


_SYS = object()                    # the helper only passes the system through


def _z(*shape):
    return np.zeros(shape, dtype=complex)


def test_record_of_a_precursor_only_forcing_is_not_refused():
    """A zero b_n with a nonzero b_C is a forcing (Z3 reads both parts):
    not refused, and the record holds both parts (neutron 0.0, precursor
    max |b_C|) at every omega, in grid order, for the system given."""
    b_c = np.array([[0.0, -2.5e-3j, 1.0e-3]])
    m = _StubMode('C_only', lambda w: (_z(1, 3), b_c))
    rec = run_noise.mode_forcing_record(_SYS, [m], ZERO_OMEGA)
    assert set(rec) == {'per_mode', 'definition', 'reported_only'}
    assert rec['reported_only'] is True and isinstance(rec['definition'], str) and rec['definition']
    assert rec['per_mode'] == {'C_only': {'neutron': [0.0]*11, 'precursor': [2.5e-3]*11}}
    assert [w for _, w in m.seen] == ZERO_OMEGA.tolist() and all(s is _SYS for s, _ in m.seen)


def test_record_is_the_largest_modulus_of_each_part():
    """neutron[k] = max |b_n| and precursor[k] = max |b_C| over groups or
    families and cells (moduli, not real parts or sums): b_n with entries
    3 + 4i, -1, 0 gives 5; b_C with 0, -2i, 7, 1 gives 7; an omega-scaled
    b_n gives 2 omega at the k-th omega (grid order, F entries); a mode
    without a precursor part has precursor null."""
    b_n = np.array([[3+4j, -1.0, 0.0], [0.5j, 0.0, -4.5]])
    b_c = np.array([[0.0, -2j], [7.0, 1.0]])
    a = _StubMode('A', lambda w: (b_n, b_c))
    b = _StubMode('B', lambda w: (w*np.array([[1.0, -2.0]], dtype=complex), None))
    rec = run_noise.mode_forcing_record(_SYS, [a, b], ZERO_OMEGA)
    assert set(rec['per_mode']) == {'A', 'B'}
    assert rec['per_mode']['A'] == {'neutron': [5.0]*11, 'precursor': [7.0]*11}
    assert rec['per_mode']['B']['neutron'] == (2*ZERO_OMEGA).tolist()
    assert rec['per_mode']['B']['precursor'] is None
    assert all(type(v) is float for v in rec['per_mode']['A']['neutron']
               + rec['per_mode']['A']['precursor'] + rec['per_mode']['B']['neutron'])
    json.dumps(rec, allow_nan=False)                 # JSON-ready


def _zero_at(k_zero):
    """b_n zero only at the grid omegas with index in k_zero."""
    zero_w = {float(ZERO_OMEGA[k]) for k in k_zero}
    return lambda w: ((_z(1, 4) if w in zero_w else np.full((1, 4), 1.0+0j)), None)


def test_zero_forcing_at_a_later_omega_is_refused_naming_that_omega():
    """Z3 checks every omega, not the first only: a mode zero only at the
    fourth grid point (10^-0.5 rad/s) raises ValueError naming the mode
    (repr) and that omega (repr of the float), in rad/s."""
    w3 = float(ZERO_OMEGA[3])
    assert repr(w3) == '0.31622776601683794'
    with pytest.raises(ValueError) as exc:
        run_noise.mode_forcing_record(_SYS, [_StubMode('late', _zero_at([3]))], ZERO_OMEGA)
    msg = str(exc.value)
    assert "'late'" in msg and repr(w3) in msg and 'rad/s' in msg, msg


def test_zero_forcing_refusal_order_is_omega_then_mode():
    """For omega in grid order and modes in case order, the first zero pair
    is named: P zero at omega[2] and Q at omega[1] name Q at omega[1]; both
    zero at omega[1] name P, the first in case order."""
    w1 = repr(float(ZERO_OMEGA[1]))
    p, q = _StubMode('P', _zero_at([2])), _StubMode('Q', _zero_at([1]))
    with pytest.raises(ValueError) as exc:
        run_noise.mode_forcing_record(_SYS, [p, q], ZERO_OMEGA)
    assert "'Q'" in str(exc.value) and w1 in str(exc.value) and "'P'" not in str(exc.value)
    p2, q2 = _StubMode('P', _zero_at([1, 2])), _StubMode('Q', _zero_at([1]))
    with pytest.raises(ValueError) as exc:
        run_noise.mode_forcing_record(_SYS, [p2, q2], ZERO_OMEGA)
    assert "'P'" in str(exc.value) and w1 in str(exc.value) and "'Q'" not in str(exc.value)


def test_zero_forcing_of_an_advected_mode_is_refused():
    """Z3 reads the forcing only, whatever the mode's kind: a mode with
    advected = True (as ns.Mode reports for an advected term) and a zero
    forcing (both parts) at every omega is refused, naming the mode and
    0.01 rad/s; the same mode with a nonzero forcing is recorded."""
    for b_c in (None, _z(1, 4)):
        m = _StubMode('Zadv', lambda w, b_c=b_c: (_z(1, 4), b_c))
        m.advected = True
        with pytest.raises(ValueError) as exc:
            run_noise.mode_forcing_record(_SYS, [m], ZERO_OMEGA)
        msg = str(exc.value)
        assert "'Zadv'" in msg and re.search(_OMEGA_001, msg) and 'rad/s' in msg, msg
    m = _StubMode('Zadv', lambda w: (np.full((1, 4), 0.5j), None))
    m.advected = True
    rec = run_noise.mode_forcing_record(_SYS, [m], ZERO_OMEGA)
    assert rec['per_mode'] == {'Zadv': {'neutron': [0.5]*11, 'precursor': None}}


@pytest.mark.parametrize('b_n,b_c,refused', [
    (_z(2, 3), None, True),
    (_z(2, 3), _z(1, 3), True),                                  # both parts present, zero
    (np.full((2, 3), complex(-0.0, -0.0)), None, True),          # -0.0 is zero
    (np.full((2, 3), complex(-0.0, 0.0)), np.full((1, 3), -0.0+0j), True),
    (np.r_[_z(1, 3), [[0.0, 5e-324, 0.0]]], None, False),        # no tolerance: subnormal
    (_z(2, 3), np.array([[0.0, 0.0, 5e-324j]]), False),          # precursor part only
    (np.full((2, 3), 1.0e-310+0j), None, False),                 # N4's size
], ids=['zero_n', 'zero_n_zero_c', 'neg_zero_n', 'neg_zero_both', 'subnormal_n',
        'subnormal_c', 'tiny_1e-310'])
def test_zero_forcing_rule_has_no_tolerance(b_n, b_c, refused):
    """Z3 refuses exactly when no entry of b_n and none of b_C (if any) is
    nonzero; a 5e-324 entry in either part, or 1e-310 everywhere, is a
    forcing, and its record is that value."""
    m = _StubMode('M', lambda w: (b_n, b_c))
    if refused:
        with pytest.raises(ValueError) as exc:
            run_noise.mode_forcing_record(_SYS, [m], ZERO_OMEGA[:3])
        assert "'M'" in str(exc.value) and re.search(_OMEGA_001, str(exc.value))
    else:
        rec = run_noise.mode_forcing_record(_SYS, [m], ZERO_OMEGA[:3])['per_mode']['M']
        assert rec['neutron'] == [float(np.abs(b_n).max())]*3
        assert rec['precursor'] == (None if b_c is None else [float(np.abs(b_c).max())]*3)
        assert max(rec['neutron'] + (rec['precursor'] or [])) > 0


# ------------------------------------------------- the record of the shipped examples

def test_forcing_record_of_the_shipped_examples(examples, systems):
    """Z4 on the three examples (the specified record case is example 2):
    forcing_max_abs is in the manifest, reported only, one entry per mode
    with F = len(omega_rad_s) values; no npz key carries it.
    Built here: a uniform relative absorption mode's neutron entry is
    sigma_a max(phi0) (critical sigma_a of the group) within 1 ulp at every
    omega, a 1/cm one max(phi0) within 1 ulp, the advected one the same
    within 1e-15 (|exp(-i k x)| = 1 up to rounding), and precursor null for
    every absorption mode; example 3's thermal relative fission mode has
    neutron (1 - beta_1) nu_sigma_f,1 max(phi0_1) (chi_p = [1, 0]) and
    precursor beta_1 nu_sigma_f,1 max(phi0_1), within 1e-15, with beta_1 and
    nu_sigma_f,1 from the material YAML."""
    def ulp1(got, want):
        got = np.asarray(got)
        assert np.all(np.abs(got - want) <= np.spacing(want)), (got, want)

    for name, base in ((EX1, SEED), (EX2, FLOW_1G), (EX3, FLOW_2G)):
        man, z = examples[name]['man'], examples[name]['z']
        rec = man['forcing_max_abs']
        assert rec['reported_only'] is True and isinstance(rec['definition'], str)
        assert 'Reported only: no check reads it, and its last bits may differ' in rec['definition']
        assert set(rec['per_mode']) == {m['name'] for m in man['modes']}   # JSON keys sorted
        F = z['omega_rad_s'].size
        for m in man['modes']:
            r = rec['per_mode'][m['name']]
            assert len(r['neutron']) == F
            if all(t['kind'] == 'absorption' for t in m['terms']):
                assert r['precursor'] is None, (name, m['name'])
        assert not any('forcing' in k for k in z), name
        s = systems[base]
        sa, phi0 = s.group_values('sigma_a'), s.phi0
        pm = rec['per_mode']
        if name == EX1:
            ulp1(pm['A_uniform']['neutron'], phi0[0].max())           # unit 1/cm: delta = 1
        elif name == EX2:
            ulp1(pm['A_uniform']['neutron'], sa[0]*phi0[0].max())
            np.testing.assert_allclose(pm['A_advected']['neutron'], sa[0]*phi0[0].max(),
                                       rtol=1e-15, atol=0)
        else:
            mat = _base_yaml(FLOW_2G)['material']
            beta1 = mat['precursors'][0]['beta'][1]
            nsf1 = mat['medium']['nu_sigma_f'][1]
            assert mat['medium']['chi_prompt'] == [1.0, 0.0] and len(mat['precursors']) == 1
            ulp1(pm['A_fast']['neutron'], sa[0]*phi0[0].max())
            np.testing.assert_allclose(pm['F_thermal']['neutron'],
                                       (1 - beta1)*nsf1*phi0[1].max(), rtol=1e-15, atol=0)
            assert len(pm['F_thermal']['precursor']) == F
            np.testing.assert_allclose(pm['F_thermal']['precursor'],
                                       beta1*nsf1*phi0[1].max(), rtol=1e-15, atol=0)
