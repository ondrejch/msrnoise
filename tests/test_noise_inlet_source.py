"""The inlet-temperature noise source in run_noise (card TASK-20261027-03 P2b).

Written from the card (IS-D1 to IS-D6, criteria IS-1 to IS-7) and the
committed workflow, loader, schema and example; every reference is built
here: mpmath at 50 digits for the quadratic forms and for the discrete and
continuum salt-temperature transfers, and ``tests/feedback_exact.py``'s
``fx1_exact`` (read, not edited) for the one-node at-power temperature.
Checked:

* IS-7: ``configs/noise/flowing_slab_1g_feedback_inlet.yaml`` exits 0 with
  the finite, Hermitian PSD, coherence and backward-error gates passing;
  ``S_T_outlet`` and ``S_T_inlet`` are stored as float64 (F,) arrays.
* IS-2: on the example, K, K_open, dT_salt, dT_graphite, dT_outlet, power,
  backward_error and thermal_backward_error equal ``feedback.kernel`` called
  here with route 'augmented' (D10 model, modes, detectors and grid written
  here), bit for bit; every per-mode array of A_uniform and A_advected
  equals that of the same config without T_inlet, bit for bit.
* IS-3: (a) white, low-pass (corner 0.05 Hz) and explicit sources in the
  four (per, sides) combinations: the stored S_q equals the spectra
  builder called here on the declared values, bit for bit, and a white
  inlet level is stored times 1, 2, 2 pi and 4 pi within 2 eps; (b) the
  example with T_inlet alone (M = 1, scalar level) and no detector noise:
  apsd = |K|^2 S_q within 16 eps relative; (c) the correlated pair
  (A_uniform, T_inlet), coherence 0.125 with an imaginary cross level, no
  detector noise: S_y, S_T_outlet and S_T_inlet against 50-digit quadratic
  forms of the run's own K, dT_outlet and S_q, and of H_T = r_T exp(-i
  fl(omega tau_L)) written here, within 10 (M + 1) eps (|A| |S_q| |A|^T),
  at r_T = 0 (the card's case) and at r_T = 0.5 (added: with r_T = 0,
  t_in is real and cannot show the orientation of S_T_inlet); the
  diagonal-only and the transposed forms are shown to miss by more than
  1e6 bounds there (the test can tell them); (d) the manifest's units and
  axes of the inlet entries of S_q and K, of S_T_outlet and S_T_inlet, the
  source_csd inlet_temperature record (only with an inlet mode) and the
  feedback output texts of the two spectra.
* IS-4: (i) the example with the T_inlet level 0.0 and (ii) the IS grid
  (41 log points, 1e-2..1e+2 rad/s) with every coefficient 0.0 and T_inlet
  at 1.0e-2 K^2/Hz, each against the same config without T_inlet: S_y and
  apsd per entry within 10 (M + 1) eps (|K| |S_q| |K|^T), band variances
  within that bound integrated by the band's rule plus 4 n_pts eps |var|;
  in (ii) the inlet column of K is exactly 0 and S_T_outlet > 0; all four
  exit 0.
* IS-5: (a) S_T_inlet == S_q[:, in, in] bit for bit on the example (r_T =
  0, the inlet the third of three modes) and on the open inlet
  (``loop_time_s: null``) with r_T = 0.5 (H_T = 0 there whatever r_T);
  (b) the IS grid, every coefficient 0.0, cells, T_inlet alone, r_T in
  {0, 0.5, 1}: S_T_outlet and S_T_inlet against |H_d/D|^2 S_in and |1/D|^2
  S_in (D3's upwind rows with the graphite eliminated, mpmath) within 16 n
  eps (1 + 2 |r_T H_d|/|D|); (c) r_T = 0 against the continuum exp(-(L/u)
  a(s)) within 5e-2 at omega <= omega_T (0.905 rad/s), reported above;
  (d) library level, nodes = 1, the at-power dT_outlet of the inlet mode
  on FX-1's systems (C2, C3, C4, tZ at 512 cells), r_T in {0, 1}, the D10
  production and the absorption-only derivative channels, FX-1's nine
  frequencies, against fx1_exact's theta[0] within 2e-2 wherever FX-1
  judges the same pair's K (R_c est <= 2e-3 for some group).
* IS-6: accepted, the inlet level nonzero in every form (scalar, per mode,
  the smallest subnormal 5e-324, low-pass, matrix with coherence 0.99 and
  1, level_imag, explicit matrices with and without values_imag, explicit
  one value per frequency); refused (ConfigError, exit 2, no output
  directory): M - 1 and M + 1 levels, a negative inlet level (also
  -5e-324), a level matrix or explicit matrix with |S_q[in, j]|^2 = 1.01
  S_q[in, in] S_q[j, j] (real or imaginary cross level), the inlet mode on
  a stagnant base and without a feedback block. P2's level-0 rule
  (REV-3dadd5f-02) is gone: no residual zero or threshold rule remains,
  the subnormal level loads.
* IS-D5 placement: no S_T_* without a feedback block or on a stagnant base
  with one (and no manifest entry for them); on a flowing feedback run
  without an inlet mode, S_T_inlet is exactly 0 at r_T = 0; the finite
  gate covers both spectra (NaN and inf, at their omega); after a failed
  solve their row is NaN and every other row is the clean run's bit for
  bit.
* IS-1: (git archive of the P2 landing 1167567, skipped without git or the
  commit, as in CI's shallow checkout) every configs/noise/ config present
  there through the CLI at the base and here: every npz member bitwise
  apart from source_sha256, resolved_config.json byte for byte, and the
  manifest as P2's Z-3 compares it, apart from S_T_outlet and S_T_inlet
  and their entries (arrays, orientation axes, the finite gate's arrays,
  the feedback output texts), which appear on the feedback example only.
  Without git: the P2 feedback example's npz members are P2's set plus the
  two spectra, the CI windows case's are P2's.

The git-backed IS-1 test is the only one that needs the history; the rest
run in a shallow checkout, and every preregistered and added mutant is
killed there too. Default leg 35 s on owl at 6 threads (load about 17;
IS-5(d) 17 s of it, the IS-1 git test 8 s); no opt-in leg.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import mpmath
import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, noise_sim as ns, spectra
from msrnoise import feedback as fb
from msrnoise.workflows import run_noise

import feedback_exact as fx

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
NOISE_DIR = ROOT/'configs'/'noise'
FLOW_1G = CASE_DIR/'t1_flowing_slab_1g.yaml'
SEED = CASE_DIR/'t1_infinite_medium_1g.yaml'
EX = 'flowing_slab_1g_feedback_inlet'
P2FB = 'flowing_slab_1g_feedback'
EX2 = 'flowing_slab_1g_windows'
P2_CONFIGS = ('n1_stagnant_seed_1g', EX2, 'flowing_slab_2g_groups', P2FB)
P2_LANDING = '11675671fb96e4cbd73a919c426c1142eca385cb'     # master with P2 landed
OUTPUTS = {'spectra.npz', 'resolved_config.json', 'manifest.json'}
GATES = ('finite', 'hermitian_psd', 'coherence', 'backward_error')
T_KEYS = ('S_T_outlet', 'S_T_inlet')
T_UNIT = '(K) squared per Hz (one-sided)'
INLET_TEXT = 'K (inlet salt temperature deviation dT_in)'        # F15, 37f5985
REL_TEXT = 'delta X/X (dimensionless)'
OWN_TEXT = 'delta y / y0 (dimensionless; y0 the same functional of phi0)'
ISGRID = dict(unit='rad/s', min=1.0e-2, max=1.0e+2, n_points=41, spacing='log')
SMALL_GRID = dict(unit='rad/s', min=1.0e-1, max=1.0e+1, n_points=5, spacing='log')
EPS = 2.0**-52
DPS = 50

# card D10 (the example's block): M_f = Wc L/u = 3.6e5 x 100/20
P0, MF, MG, HA, GAMMA = 8.0e+6, 1.8e+6, 6.444e+6, 3.6e+4, 0.934
ALPHA_S, ALPHA_G = -8.712e-5, -6.66e-5
OMEGA_T = 0.905                 # D7 on the 512-cell slab (card IS-5(c))
CONT_TOL = 5.0e-2               # IS-5(c)
FX_TOL = 2.0e-2                 # IS-5(d), FX-1's bound
FX_JUDGE = 2.0e-3               # FX-1: R_c est <= 2e-3

# IS-3(c): coherence |S_12|^2/(S_11 S_22) = 2 (2.5e-5)^2/(1e-6 1e-2) = 0.125
CORR_LEVEL = [[1.0e-6, 2.5e-5], [2.5e-5, 1.0e-2]]
CORR_IMAG = [[0.0, 2.5e-5], [-2.5e-5, 0.0]]

# npz members of the P2 feedback example (and of every flowing run with a
# feedback block) at the P2 landing 1167567 (read from its outputs)
P2_FEEDBACK_MEMBERS = frozenset((
    'K', 'K_open', 'S_e', 'S_q', 'S_y', 'above_verified_band', 'advected_above_omega_res',
    'advected_omega_res_json', 'advected_omega_res_rad_s', 'apsd', 'axes', 'backward_error',
    'band_variance', 'band_variance_above_verified_band',
    'band_variance_advected_above_omega_res', 'band_variance_below_verified_band',
    'band_variance_computed', 'band_variance_f_hi_hz', 'band_variance_f_lo_hz',
    'band_variance_names', 'band_variance_verified_band_checked', 'base_case_physics_sha256',
    'base_case_sha256', 'below_verified_band', 'case_sha256', 'cell_centers_cm',
    'cell_widths_cm', 'coherence', 'cross_spectrum_convention', 'dT_graphite', 'dT_outlet',
    'dT_salt', 'detector_display_names', 'detector_names', 'f_hz', 'harmonic_convention',
    'mode_names', 'node_edges_cm', 'omega_rad_s', 'phase', 'phi0', 'physics_sha256', 'power',
    'solve_failed', 'source_sha256', 'spectral_density_convention', 'thermal_above_omega_res',
    'thermal_backward_error', 'thermal_omega_res_json', 'thermal_omega_res_rad_s',
    'verified_band_hz', 'verified_band_rad_s', 'y0'))
FEEDBACK_ONLY = frozenset(('K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                           'thermal_backward_error', 'thermal_above_omega_res',
                           'thermal_omega_res_rad_s', 'thermal_omega_res_json',
                           'node_edges_cm'))


# ------------------------------------------------------------- helpers

def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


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
                cfg_bytes=(out/'resolved_config.json').read_bytes())


def _same(a, b) -> bool:
    """Bitwise: dtype, shape and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def _failing(gates) -> set:
    return {k for k, g in gates.items() if not g['pass']}


def _example() -> dict:
    """The shipped inlet example as a dict, base case path absolute."""
    d = _yaml(NOISE_DIR/f'{EX}.yaml')
    d['base_case'] = str((NOISE_DIR/d['base_case']).resolve())
    return d


def _small_grid(d, grid=None) -> dict:
    """d (a copy) on a small grid (5 log points over 1e-1..1e+1 rad/s by
    default), without band variances (the example's bands need more grid
    points than a small grid holds)."""
    d = copy.deepcopy(d)
    d['frequency'] = dict(grid or SMALL_GRID)
    d.pop('band_variances', None)
    return d


def _inlet_index(d) -> int:
    return [m.get('kind') for m in d['modes']].index('inlet_temperature')


def _without_inlet(d) -> dict:
    """The same config without its inlet mode (and its level)."""
    d = copy.deepcopy(d)
    j = _inlet_index(d)
    del d['modes'][j]
    lv = d['source_csd']['level']
    d['source_csd']['level'] = lv[:j]+lv[j+1:]
    return d


def _zero_coefficients(d) -> dict:
    d = copy.deepcopy(d)
    d['feedback']['channels'] = dict(form='production', alpha_salt_per_K=0.0,
                                     alpha_graphite_per_K=0.0)
    return d


def _inlet_alone(d, level) -> dict:
    """T_inlet as the only mode, no detector noise."""
    d = copy.deepcopy(d)
    d['modes'] = [d['modes'][_inlet_index(d)]]
    d['source_csd'] = dict(kind='white', unit=dict(per='Hz', sides='one'), level=level)
    d.pop('detector_noise', None)
    return d


def _correlated(d, r_T) -> dict:
    """(A_uniform, T_inlet), the IS-3(c) level matrix, no detector noise."""
    d = copy.deepcopy(d)
    d['modes'] = [d['modes'][0], d['modes'][_inlet_index(d)]]
    d['source_csd'] = dict(kind='white', unit=dict(per='Hz', sides='one'),
                           level=copy.deepcopy(CORR_LEVEL), level_imag=copy.deepcopy(CORR_IMAG))
    d.pop('detector_noise', None)
    d['feedback']['thermal']['loop_return_fraction_T'] = r_T
    return d


def _open_inlet_base(tmp_path: Path) -> Path:
    """t1_flowing_slab_1g with flowing.loop_time_s: null (F16), its
    material, geometry and detector paths absolute."""
    bc = _yaml(FLOW_1G)
    for key in ('material', 'geometry', 'detector'):
        bc[key] = str((CASE_DIR/bc[key]).resolve())
    bc['name'] = 't1_flowing_slab_1g_open'
    bc['flowing']['loop_time_s'] = None
    return _write(tmp_path, bc, 'open_base.yaml')


def _slab() -> dict:
    """L, n, u and the loop time of the C2 base case, read here."""
    bc = _yaml(FLOW_1G)
    geo = _yaml(CASE_DIR/bc['geometry'])
    mat = _yaml(CASE_DIR/bc['material'])
    return dict(L=float(geo['length_cm']), n=int(geo['n_cells']), u=float(mat['medium']['u']),
                tau=float(bc['flowing']['loop_time_s']))


def _mp(x):
    return mpmath.mpc(complex(x))


def _quad(A, S) -> list:
    """A S A^H at DPS digits: A (R, M) and S (M, M), complex arrays (each
    entry taken exactly) or nested lists of mpmath values; returns R x R
    mpmath values."""
    with mpmath.workdps(DPS):
        a = [[x if isinstance(x, mpmath.mpc) else _mp(x) for x in row] for row in A]
        s = [[x if isinstance(x, mpmath.mpc) else _mp(x) for x in row] for row in S]
        R, M = len(a), len(s)
        return [[mpmath.fsum(a[i][j]*s[j][k]*mpmath.conj(a[m][k])
                             for j in range(M) for k in range(M)) for m in range(R)]
                for i in range(R)]


def _quad_bound(A, S, M) -> np.ndarray:
    """10 (M + 1) eps (|A| |S| |A|^T) (card IS-3(c), IS-4)."""
    return 10*(M+1)*EPS*(np.abs(A)@np.abs(S)@np.abs(A).T)


def _loop_return_mp(r_T, omega, tau):
    """H_T = r_T exp(-i theta) at DPS digits with theta = fl(omega tau_L),
    the double product every implementation forms (its rounding is the
    run's, not an error of S_T: up to 0.5 ulp(omega tau), 4.5e-13 rad at
    omega tau = 8e3)."""
    theta = float(omega)*float(tau)
    with mpmath.workdps(DPS):
        return mpmath.mpf(r_T)*mpmath.exp(mpmath.mpc(0, -theta))


# ------------------------------------------------------------ fixtures

@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    """Every run of the module's fixtures, in-process, each in a fresh
    directory: the shipped example; it without T_inlet; with the T_inlet
    level 0.0; the IS grid with every coefficient 0.0, with and without
    T_inlet; T_inlet alone (D10; scalar level, no detector noise); the
    correlated pair at r_T 0 and 0.5; the open inlet with r_T = 0.5; the
    IS-5(b) runs (IS grid, zero coefficients, T_inlet alone) at r_T 0, 0.5
    and 1; the P2 feedback example and the CI windows case; a flowing
    feedback run without an inlet mode; the seed with a stagnant feedback
    block."""
    ex = _example()
    docs = {
        'ex': None,
        'ex_without': _without_inlet(ex),
        'ex_level0': dict(ex, source_csd=dict(ex['source_csd'], level=[1.0e-6, 1.0e-6, 0.0])),
        'zero_with': dict(_zero_coefficients(ex), frequency=dict(ISGRID)),
        'zero_without': dict(_without_inlet(_zero_coefficients(ex)), frequency=dict(ISGRID)),
        'alone': _inlet_alone(ex, 1.0e-2),
        'corr_r0': _correlated(ex, 0.0),
        'corr_r05': _correlated(ex, 0.5),
        'p2fb': None, 'ex2': None,
    }
    for r_T in (0.0, 0.5, 1.0):
        d = dict(_inlet_alone(_zero_coefficients(ex), [1.0e-2]), frequency=dict(ISGRID))
        d['feedback']['thermal']['loop_return_fraction_T'] = r_T
        docs[f'is5b_{r_T}'] = d
    d = _small_grid(_without_inlet(ex))
    d['feedback']['thermal']['loop_return_fraction_T'] = 0.0
    docs['no_inlet'] = d
    out = {}
    tmp = tmp_path_factory.mktemp('inlet_source')
    base = _open_inlet_base(tmp)
    d = copy.deepcopy(ex)
    d['base_case'] = str(base)
    d['feedback']['thermal']['loop_return_fraction_T'] = 0.5
    docs['open_r05'] = d
    seed = _yaml(NOISE_DIR/'n1_stagnant_seed_1g.yaml')
    seed['base_case'] = str((NOISE_DIR/seed['base_case']).resolve())
    seed['feedback'] = dict(thermal=dict(power_W=P0, salt_heat_capacity_J_per_K=MF,
                                         graphite_heat_capacity_J_per_K=MG,
                                         conductance_W_per_K=HA, salt_power_fraction=GAMMA,
                                         sink_conductance_W_per_K=3.6e+5, nodes='cells'),
                            channels=dict(form='production', alpha_salt_per_K=ALPHA_S,
                                          alpha_graphite_per_K=ALPHA_G))
    docs['seed_feedback'] = seed
    for key, d in docs.items():
        if d is None:
            path = NOISE_DIR/f'{dict(ex=EX, p2fb=P2FB, ex2=EX2)[key]}.yaml'
        else:
            path = _write(tmp, d, f'{key}.yaml')
        o = tmp/key
        rc = _main(path, o)
        out[key] = dict(rc=rc, out=o, doc=d, **_read(o))
    return out


@pytest.fixture(scope='module')
def direct(runs):
    """feedback.kernel called here on the example: the D10 model at cells
    with r_T = 0, the modes [A_uniform, A_advected, T_inlet] and the two
    window detectors written from the YAML's meaning, 51 log points over
    1e-2..1e+3 rad/s, route 'augmented'."""
    system = ns.system_from_case(config.load_case(FLOW_1G))
    model = fb.FeedbackModel(
        fb.ThermalModel(P0, MF, MG, HA, GAMMA, loop_return_fraction_T=0.0, nodes='cells'),
        fb.ProductionChannels(ALPHA_S, ALPHA_G))
    modes = [ns.absorption_mode('A_uniform', ns.uniform(), 0, 'relative'),
             ns.absorption_mode('A_advected', ns.advected(), 0, 'relative'),
             fb.inlet_temperature_mode('T_inlet')]
    dets = [ns.Detector('upstream', 'window', x_lo_cm=0.0, x_hi_cm=25.0, normalization='own'),
            ns.Detector('downstream', 'window', x_lo_cm=75.0, x_hi_cm=100.0,
                        normalization='own')]
    return fb.kernel(system, model, modes, dets, np.geomspace(1.0e-2, 1.0e+3, 51),
                     route='augmented')


# ================================================================== IS-7

def test_is7_example_exits_0_and_every_gate_passes(runs):
    """IS-7: the example exits 0, writes exactly the three outputs, and the
    finite, Hermitian PSD, coherence and backward-error gates pass (the
    last with the thermal rows); the inlet mode is the third of three;
    S_T_outlet and S_T_inlet are finite, positive float64 (F,) arrays."""
    r = runs['ex']
    assert r['rc'] == 0 and {p.name for p in r['out'].iterdir()} == OUTPUTS
    gates = r['man']['verification']['gates']
    assert set(gates) == set(GATES) and _failing(gates) == set()
    assert r['man']['verification_passed'] is True
    assert gates['backward_error']['thermal_max'] <= 1.0e-10
    z = r['z']
    assert list(z['mode_names']) == ['A_uniform', 'A_advected', 'T_inlet']
    F = z['omega_rad_s'].size
    assert F == 51
    for key in T_KEYS:
        assert z[key].dtype == np.float64 and z[key].shape == (F,), key
        assert np.all(np.isfinite(z[key])) and np.all(z[key] > 0), key
        assert gates['finite']['arrays'][key] is True, key


# ================================================================== IS-2

def test_is2_kernel_passthrough_is_bitwise_a_direct_feedback_kernel_call(runs, direct):
    """IS-2: K, K_open, dT_salt, dT_graphite, dT_outlet, power,
    backward_error and thermal_backward_error equal feedback.kernel with
    route 'augmented' called here, bit for bit; K_open's inlet column is
    exactly 0 and K's is not."""
    z = runs['ex']['z']
    for key in ('K', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet', 'power',
                'backward_error', 'thermal_backward_error'):
        assert _same(z[key], direct[key]), key
    assert np.all(z['K_open'][:, :, 2] == 0) and np.all(z['K'][:, :, 2] != 0)
    assert runs['ex']['man']['feedback']['used'] == 'augmented'


def test_is2_other_columns_are_those_without_the_inlet_mode(runs):
    """IS-2: every per-mode array of A_uniform and A_advected (K, K_open,
    the temperatures, the power and both backward errors) equals that of
    the same config without T_inlet, bit for bit (each mode is solved on
    the same factors)."""
    z, z0 = runs['ex']['z'], runs['ex_without']['z']
    assert runs['ex_without']['rc'] == 0
    for j in (0, 1):
        for key in ('K', 'K_open'):
            assert _same(z[key][:, :, j], z0[key][:, :, j]), (key, j)
        for key in ('dT_salt', 'dT_graphite'):
            assert _same(z[key][:, j, :], z0[key][:, j, :]), (key, j)
        for key in ('dT_outlet', 'power', 'backward_error', 'thermal_backward_error'):
            assert _same(z[key][:, j], z0[key][:, j]), (key, j)


# ================================================================== IS-3

UNITS = [('Hz', 'one', 1.0), ('Hz', 'two', 2.0), ('rad/s', 'one', 2*np.pi),
         ('rad/s', 'two', 4*np.pi)]
INLET_V = 1.0e-2


def _source_doc(kind: str, per: str, sides: str) -> dict:
    """The example on a 5-point grid with a white, low-pass (0.05 Hz) or
    explicit source in (per, sides); explicit: diag(1e-6, 1e-6, v_k), v_k =
    1e-2 (k + 1)."""
    d = _small_grid(_example())
    unit = dict(per=per, sides=sides)
    if kind == 'white':
        d['source_csd'] = dict(kind='white', unit=unit, level=[1.0e-6, 1.0e-6, INLET_V])
    elif kind == 'lowpass':
        d['source_csd'] = dict(kind='lowpass', unit=unit, level=[1.0e-6, 1.0e-6, INLET_V],
                               corner_hz=5.0e-2)
    else:
        vals = [[[1.0e-6, 0.0, 0.0], [0.0, 1.0e-6, 0.0], [0.0, 0.0, INLET_V*(k+1)]]
                for k in range(5)]
        d['source_csd'] = dict(kind='explicit', unit=unit, values=vals)
    return d


@pytest.mark.parametrize('per,sides,factor', UNITS, ids=[f'{u[0]}-{u[1]}' for u in UNITS])
@pytest.mark.parametrize('kind', ['white', 'lowpass', 'explicit'])
def test_is3a_inlet_entries_follow_the_declared_unit(tmp_path, kind, per, sides, factor):
    """IS-3(a): the stored S_q (the inlet entries included) equals the
    spectra builder called here on the declared values in the declared
    (per, sides), bit for bit; a white inlet level is stored times 1, 2,
    2 pi and 4 pi (Hz one, Hz two, rad/s one, rad/s two) within 2 eps;
    the manifest records the conversion factor."""
    d = _source_doc(kind, per, sides)
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0
    r = _read(out)
    z = r['z']
    f = z['f_hz']
    s = d['source_csd']
    if kind == 'white':
        ref = spectra.white_csd(f, np.array(s['level']), per, sides)
    elif kind == 'lowpass':
        ref = spectra.lowpass_csd(f, np.array(s['level']), s['corner_hz'], per, sides)
    else:
        ref = spectra.explicit_csd(f, np.array(s['values']), per, sides)
    assert _same(z['S_q'], ref)
    assert _same(z['S_q'][:, 2, 2], ref[:, 2, 2])
    assert r['man']['source_csd']['conversion_factor_to_stored'] == pytest.approx(factor,
                                                                                  rel=2*EPS)
    if kind == 'white':
        ratio = z['S_q'][:, 2, 2]/INLET_V
        assert np.all(np.abs(ratio.real/factor-1) <= 2*EPS) and np.all(ratio.imag == 0)
    if kind == 'explicit':
        v = np.array([INLET_V*(k+1) for k in range(5)])
        assert np.all(np.abs(z['S_q'][:, 2, 2].real/(v*factor)-1) <= 2*EPS)
    # the stored density, not the declared one, enters S_T_inlet (r_T = 0)
    assert _same(z['S_T_inlet'], z['S_q'][:, 2, 2].real.copy())


def test_is3b_inlet_alone_apsd_is_the_kernel_squared_times_the_source(runs):
    """IS-3(b): T_inlet alone (M = 1, scalar level 1e-2 K^2/Hz, D10) and no
    detector noise: apsd[f, d] = |K[f, d, 0]|^2 S_q[f, 0, 0] within 16 eps
    relative (the product at 50 digits from the run's K and S_q); S_e is
    exactly 0 and S_q is 1e-2."""
    r = runs['alone']
    z = r['z']
    assert r['rc'] == 0 and _failing(r['man']['verification']['gates']) == set()
    assert np.all(z['S_e'] == 0) and np.all(z['S_q'] == 1.0e-2)
    worst = 0.0
    with mpmath.workdps(DPS):
        for k in range(z['K'].shape[0]):
            for dd in range(z['K'].shape[1]):
                ref = abs(_mp(z['K'][k, dd, 0]))**2*_mp(z['S_q'][k, 0, 0]).real
                assert ref > 0
                rel = float(abs(mpmath.mpf(float(z['apsd'][k, dd]))/ref-1))
                worst = max(worst, rel)
    assert worst <= 16*EPS, worst


@pytest.mark.parametrize('key,r_T', [('corr_r0', 0.0), ('corr_r05', 0.5)])
def test_is3c_correlated_pair_against_50_digit_quadratic_forms(runs, key, r_T, record_property):
    """IS-3(c): (A_uniform, T_inlet) with the level matrix and level_imag
    of the card (coherence 0.125), no detector noise: S_y, S_T_outlet and
    S_T_inlet against the quadratic forms at 50 digits of the run's own K,
    dT_outlet and S_q, with t_out = dT_outlet and t_in = H_T dT_outlet +
    [m = T_inlet], H_T = r_T exp(-i fl(omega tau_L)) written here, within
    10 (M + 1) eps (|A| |S_q| |A|^T) per entry (M = 2). r_T = 0 is the
    card's case, 0.5 the addition that makes t_in complex. Non-vacuity:
    the diagonal-only form and the transposed (conj(t) S_q t^T) form miss
    the reference by more than 1e6 bounds at some frequency (for
    S_T_inlet only where r_T > 0)."""
    r = runs[key]
    z = r['z']
    assert r['rc'] == 0 and _failing(r['man']['verification']['gates']) == set()
    level = np.array(CORR_LEVEL)+1j*np.array(CORR_IMAG)
    assert _same(z['S_q'], spectra.white_csd(z['f_hz'], level, 'Hz', 'one'))
    tau = _slab()['tau']
    M = 2
    worst = dict(S_y=0.0, S_T_outlet=0.0, S_T_inlet=0.0)
    alt = dict(S_T_outlet=[0.0, 0.0], S_T_inlet=[0.0, 0.0])
    for k, w in enumerate(z['omega_rad_s']):
        Sq = z['S_q'][k]
        ref = _quad(z['K'][k], Sq)
        bnd = _quad_bound(z['K'][k], Sq, M)
        for i in range(2):
            for j in range(2):
                dev = abs(complex(z['S_y'][k, i, j])-complex(ref[i][j]))
                worst['S_y'] = max(worst['S_y'], dev/bnd[i, j])
        with mpmath.workdps(DPS):
            H = _loop_return_mp(r_T, w, tau)
            t_out = [_mp(x) for x in z['dT_outlet'][k]]
            t_in = [H*x for x in t_out]
            t_in[1] += 1
            for name, t in (('S_T_outlet', t_out), ('S_T_inlet', t_in)):
                tc = np.array([complex(x) for x in t])[None]
                ref_t = _quad([t], Sq)[0][0].real            # t at 50 digits, not rounded
                b = float(_quad_bound(tc, Sq, M)[0, 0])
                worst[name] = max(worst[name], float(abs(mpmath.mpf(float(z[name][k]))-ref_t))/b)
                diag = float(np.sum(np.abs(tc[0])**2*np.diag(Sq).real))
                trans = float((np.conj(tc)@Sq@tc.T)[0, 0].real)
                alt[name][0] = max(alt[name][0], abs(diag-float(ref_t))/b)
                alt[name][1] = max(alt[name][1], abs(trans-float(ref_t))/b)
    record_property('is3c_worst_over_bound', worst)
    record_property('is3c_alternatives_over_bound', alt)
    assert max(worst.values()) <= 1.0, worst
    assert min(alt['S_T_outlet']) > 1e6, alt
    if r_T > 0:
        assert min(alt['S_T_inlet']) > 1e6, alt
    else:
        assert _same(z['S_T_inlet'], z['S_q'][:, 1, 1].real.copy())


def test_is3d_manifest_units_axes_and_records(runs):
    """IS-3(d): S_q[in][in] is '(u) x (u) per Hz (one-sided)' with u the
    inlet text, S_q[in][j] and S_q[j][in] name u and mode j's unit, the
    inlet column of K and K_open is the detector unit per K; S_T_outlet and
    S_T_inlet are '(K) squared per Hz (one-sided)', float64, axes ['f'],
    shape [F]; the source_csd record carries inlet_temperature (the mode
    names, the amplitude unit, the definitions); the feedback outputs name
    the two spectra."""
    man = runs['ex']['man']
    units = man['arrays']
    texts = [REL_TEXT, REL_TEXT, INLET_TEXT]
    per = ' per Hz (one-sided)'
    assert units['S_q']['unit'] == [[f'({a}) x ({b}){per}' for b in texts] for a in texts]
    assert units['S_q']['unit'][2][2] == f'({INLET_TEXT}) x ({INLET_TEXT}){per}'
    k_units = [[f'({OWN_TEXT}) per unit mode amplitude ({t})' for t in texts]]*2
    assert units['K']['unit'] == k_units and units['K_open']['unit'] == k_units
    F = 51
    for key in T_KEYS:
        assert units[key] == dict(shape=[F], dtype='float64', axes=['f'], unit=T_UNIT), key
        assert man['orientation']['axes'][key] == ['f'], key
        assert key in man['feedback']['outputs'], key
    assert 'K^2/Hz' in man['feedback']['outputs']['S_T_outlet']
    assert 'H_T' in man['feedback']['outputs']['S_T_inlet']
    rec = man['source_csd']['inlet_temperature']
    assert rec['modes'] == ['T_inlet'] and rec['amplitude_unit'] == INLET_TEXT
    assert {'definition', 'coupling', 'correlation', 'diagonal_unit'} <= set(rec)
    assert 'K^2' in rec['diagonal_unit']
    assert [m['amplitude_unit_text'] for m in man['modes']] == texts
    assert man['modes'][2]['kind'] == 'inlet_temperature'
    assert man['source_csd']['level'] == [1.0e-6, 1.0e-6, 1.0e-2]


# ================================================================== IS-4

def _band_bound(man_bands, f_hz, bound_apsd, var) -> np.ndarray:
    """The IS-4 bound of the band variances: the APSD bound integrated by
    each band's own rule and range, plus 4 n_pts eps |var|."""
    lo = man_bands[0]['verified_min_hz']
    out = []
    for b, v in zip(man_bands, var):
        g = spectra.band_variance(f_hz, bound_apsd, band_hz=b['band_hz'], verified_min_hz=lo,
                                  below_band=b['below_band'], rule=b['rule'])
        out.append(np.asarray(g['variance'])+4*b['n_points']*EPS*np.abs(v))
    return np.array(out)


@pytest.mark.parametrize('case', ['i', 'ii'])
def test_is4_zero_source_and_zero_coupling_add_nothing(runs, case, record_property):
    """IS-4 against the same config without T_inlet: (i) the example with
    the T_inlet level 0.0; (ii) the IS grid, every coefficient 0.0 in both
    runs, T_inlet at 1.0e-2 K^2/Hz. S_y and apsd per (f, d, e) within 10
    (M + 1) eps (|K| |S_q| |K|^T)_de (M, K and S_q of the run with
    T_inlet), band variances within that bound integrated by the band's
    rule plus 4 n_pts eps |var|. In (ii) the inlet column of K is exactly
    0 and S_T_outlet > 0 at every f (the temperatures respond). All four
    runs exit 0."""
    a, b = {'i': ('ex_level0', 'ex_without'), 'ii': ('zero_with', 'zero_without')}[case]
    r1, r0 = runs[a], runs[b]
    assert r1['rc'] == 0 and r0['rc'] == 0
    z1, z0 = r1['z'], r0['z']
    M = z1['K'].shape[2]
    assert M == 3 and z0['K'].shape[2] == 2
    bnd = 10*(M+1)*EPS*np.einsum('fdm,fmn,fen->fde', np.abs(z1['K']), np.abs(z1['S_q']),
                                 np.abs(z1['K']))
    dev = np.abs(z1['S_y']-z0['S_y'])
    assert np.all(dev <= bnd)
    bnd_apsd = np.einsum('fdd->fd', bnd)
    assert np.all(np.abs(z1['apsd']-z0['apsd']) <= bnd_apsd)
    vb = _band_bound(r1['man']['band_variances'], z1['f_hz'], bnd_apsd, z1['band_variance'])
    assert np.all(np.abs(z1['band_variance']-z0['band_variance']) <= vb)
    record_property('is4_S_y_dev_over_bound', float(np.max(dev/np.where(bnd > 0, bnd, np.inf))))
    if case == 'i':
        assert np.all(z1['S_q'][:, 2, :] == 0) and np.all(z1['S_q'][:, :, 2] == 0)
        assert np.all(z1['K'][:, :, 2] != 0)
    else:
        assert r1['man']['feedback']['zero_short_circuit'] is True
        assert np.all(z1['K'][:, :, 2] == 0)
        assert np.all(z1['S_T_outlet'] > 0)
        assert np.all(z1['S_q'][:, 2, 2] == 1.0e-2)


# ================================================================== IS-5

@pytest.mark.parametrize('key', ['ex', 'open_r05'])
def test_is5a_inlet_apsd_is_the_source_entry_bitwise(runs, key):
    """IS-5(a): with r_T = 0 on C2 (the example: the inlet the third of
    three modes) and on the same base case with loop_time_s: null, where
    H_T = 0 whatever r_T (r_T = 0.5 here), S_T_inlet equals S_q[:, in, in]
    bit for bit. The open inlet run exits 0 and records no loop."""
    r = runs[key]
    z = r['z']
    assert r['rc'] == 0 and _failing(r['man']['verification']['gates']) == set()
    assert _same(z['S_T_inlet'], z['S_q'][:, 2, 2].real.copy())
    if key == 'open_r05':
        assert r['man']['feedback']['config']['thermal']['loop_return_fraction_T'] == 0.5
        assert r['man']['system']['loop_time_s'] is None


@pytest.mark.parametrize('r_T', [0.0, 0.5, 1.0])
def test_is5b_temperature_spectra_against_the_discrete_upwind_transfer(runs, r_T,
                                                                       record_property):
    """IS-5(b): the IS grid, every coefficient 0.0, cells (n = 512), C2,
    T_inlet alone (white 1e-2 K^2/Hz): with a(s) = s + (hA/M_f) s/(s +
    hA/M_g), H_d = (1 + a dx/u)^-n and D = 1 - r_T exp(-i omega tau_L) H_d
    at 50 digits, |S_T_outlet/(|H_d/D|^2 S_in) - 1| and |S_T_inlet/(|1/D|^2
    S_in) - 1| <= 16 n eps (1 + 2 |r_T H_d|/|D|) wherever the reference is
    >= 1e-280 K^2/Hz (every point of the IS grid)."""
    r = runs[f'is5b_{r_T}']
    z = r['z']
    assert r['rc'] == 0 and r['man']['feedback']['zero_short_circuit'] is True
    sl = _slab()
    n, dx, u, tau = sl['n'], sl['L']/sl['n'], sl['u'], sl['tau']
    assert n == 512 and z['omega_rad_s'].size == 41
    worst, judged = [0.0, 0.0], 0
    with mpmath.workdps(DPS):
        s_in = mpmath.mpf(1.0e-2)
        for k, w in enumerate(z['omega_rad_s']):
            s = mpmath.mpc(0, mpmath.mpf(float(w)))
            a = s+(mpmath.mpf(HA)/MF)*s/(s+mpmath.mpf(HA)/MG)
            Hd = (1+a*mpmath.mpf(dx)/u)**(-n)
            D = 1-mpmath.mpf(r_T)*mpmath.exp(-s*tau)*Hd
            ref_out = abs(Hd/D)**2*s_in
            ref_in = abs(1/D)**2*s_in
            bound = 16*n*EPS*(1+2*float(abs(r_T*Hd)/abs(D)))
            for i, (name, ref) in enumerate((('S_T_outlet', ref_out), ('S_T_inlet', ref_in))):
                if ref >= mpmath.mpf('1e-280'):
                    judged += 1
                    e = float(abs(mpmath.mpf(float(z[name][k]))/ref-1))
                    worst[i] = max(worst[i], e/bound)
    record_property('is5b_worst_over_bound', worst)
    assert judged == 2*41
    assert max(worst) <= 1.0, worst


def test_is5c_outlet_spectrum_against_the_continuum(runs, record_property):
    """IS-5(c): r_T = 0 (the IS-5(b) run) against the continuum H_ex =
    exp(-(L/u) a(s)): |S_T_outlet/(|H_ex|^2 S_in) - 1| <= 5.0e-2 at omega
    <= omega_T = 0.905 rad/s (D7 on 512 cells, also as the run records it);
    reported above it."""
    r = runs['is5b_0.0']
    z = r['z']
    sl = _slab()
    assert float(z['thermal_omega_res_rad_s']) == pytest.approx(OMEGA_T, abs=5e-4)
    below, above = [], []
    with mpmath.workdps(DPS):
        for k, w in enumerate(z['omega_rad_s']):
            s = mpmath.mpc(0, mpmath.mpf(float(w)))
            a = s+(mpmath.mpf(HA)/MF)*s/(s+mpmath.mpf(HA)/MG)
            ref = abs(mpmath.exp(-(sl['L']/sl['u'])*a))**2*mpmath.mpf(1.0e-2)
            e = float(abs(mpmath.mpf(float(z['S_T_outlet'][k]))/ref-1))
            (below if w <= OMEGA_T else above).append((float(w), e))
    record_property('is5c_below', below)
    record_property('is5c_above', above)
    assert len(below) == 20              # 1e-2 .. 10^-0.1 rad/s
    assert max(e for _, e in below) <= CONT_TOL, below


FX_SYSTEMS = ('C2', 'C3', 'C4', ('tZ', 512))
FX_OMEGA = (1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0)


def _fx_model(system, channel, r_T):
    th = fx.thermal_params(system, r_T)
    tm = fb.ThermalModel(power_W=th['P0'], salt_heat_capacity_J_per_K=th['Mf'],
                         graphite_heat_capacity_J_per_K=th['Mg'], conductance_W_per_K=th['hA'],
                         salt_power_fraction=th['gamma'], loop_return_fraction_T=r_T,
                         sink_conductance_W_per_K=th['Ks'], nodes=1)
    form, cs, cg = channel
    ch = (fb.ProductionChannels(alpha_salt_per_K=cs, alpha_graphite_per_K=cg)
          if form == 'production' else
          fb.DerivativeChannels(sigma_a_salt_per_cm_K=cs, sigma_a_graphite_per_cm_K=cg))
    return fb.FeedbackModel(thermal=tm, channels=ch)


@pytest.mark.parametrize('sys_key', FX_SYSTEMS,
                         ids=lambda k: k if isinstance(k, str) else f'{k[0]}{k[1]}')
def test_is5d_one_node_outlet_temperature_at_power(sys_key, record_property):
    """IS-5(d), library level: nodes = 1, D10 at power, r_T in {0, 1}, the
    D10 production channels and the absorption-only derivative channels,
    FX-1's nine frequencies: feedback.kernel's dT_outlet of the inlet mode
    against fx1_exact's theta[0] within 2e-2 wherever FX-1 judges the same
    pair's K (R_c est <= 2e-3 for some group); other pairs are reported
    (reference not resolved)."""
    system = fx.system_by_key(sys_key)
    dets = [ns.Detector(f'g{g}', groups=g) for g in range(system.G)]
    judged, worst, unresolved = 0, 0.0, []
    for ch in (fx.PROD_D10, fx.DERIV_ABS):
        for r_T in (0.0, 1.0):
            kr = fb.kernel(system, _fx_model(system, ch, r_T), [fb.inlet_temperature_mode('in')],
                           dets, FX_OMEGA)
            for k, w in enumerate(FX_OMEGA):
                ex = fx.fx1_exact(sys_key, w, ch, r_T, 'inlet')
                ok = ex['R_c']*ex['est'] <= FX_JUDGE
                dT, dT_ex = complex(kr['dT_outlet'][k, 0]), complex(ex['theta'][0])
                rel = abs(dT-dT_ex)/abs(dT_ex)
                if not ok.any():
                    unresolved.append((ch[0], r_T, w, rel))
                    continue
                judged += 1
                worst = max(worst, rel)
                # card: a failure at >= 0.1 rad/s is a bug, below it an owner stop (the pole)
                assert rel <= FX_TOL, ('bug' if w >= 0.1 else 'owner stop (below 0.1 rad/s)',
                                       sys_key, ch[0], r_T, w, rel)
    record_property('is5d_judged', judged)
    record_property('is5d_worst', worst)
    record_property('is5d_unresolved', unresolved)
    assert judged >= 24


# ================================================================== IS-6

def _small_inlet() -> dict:
    """The example on a 5-point grid (modes [A_uniform, A_advected,
    T_inlet])."""
    return _small_grid(_example())


def _pair(d) -> dict:
    """[A_uniform, T_inlet]."""
    d['modes'] = [d['modes'][0], d['modes'][2]]
    return d


def _src(**s):
    def edit(d):
        d['source_csd'] = dict(dict(unit=dict(per='Hz', sides='one')), **s)
        return d
    return edit


def _diag3(v):
    return [[1.0e-6, 0.0, 0.0], [0.0, 1.0e-6, 0.0], [0.0, 0.0, v]]


C99 = float(np.sqrt(0.99*1.0e-6*1.0e-2))
C101 = float(np.sqrt(1.01*1.0e-6*1.0e-2))
ACCEPTED = [
    ('scalar_inlet_alone', lambda d: _src(kind='white', level=1.0e-2)(
        dict(d, modes=[d['modes'][2]])), 1.0e-2),
    ('per_mode', _src(kind='white', level=[1.0e-6, 1.0e-6, 1.0e-2]), 1.0e-2),
    ('per_mode_subnormal', _src(kind='white', level=[1.0e-6, 1.0e-6, 5.0e-324]), 5.0e-324),
    ('lowpass', _src(kind='lowpass', level=[1.0e-6, 1.0e-6, 1.0e-2], corner_hz=5.0e-2), 1.0e-2),
    ('matrix_coherence_099', lambda d: _src(kind='white', level=[[1.0e-6, C99],
                                                                  [C99, 1.0e-2]])(_pair(d)),
     1.0e-2),
    ('matrix_rank_one', lambda d: _src(kind='white', level=[[1.0e-6, 1.0e-4],
                                                             [1.0e-4, 1.0e-2]])(_pair(d)),
     1.0e-2),
    ('matrix_level_imag', lambda d: _src(kind='white', level=copy.deepcopy(CORR_LEVEL),
                                         level_imag=copy.deepcopy(CORR_IMAG))(_pair(d)), 1.0e-2),
    ('explicit_matrices', _src(kind='explicit', values=[_diag3(1.0e-2)]*5), 1.0e-2),
    ('explicit_values_imag', lambda d: _src(
        kind='explicit', values=[copy.deepcopy(CORR_LEVEL)]*5,
        values_imag=[copy.deepcopy(CORR_IMAG)]*5)(_pair(d)), 1.0e-2),
    ('explicit_one_mode', lambda d: _src(kind='explicit', values=[1.0e-2]*5)(
        dict(d, modes=[d['modes'][2]])), 1.0e-2),
]


@pytest.mark.parametrize('fid,edit,v', ACCEPTED, ids=[a[0] for a in ACCEPTED])
def test_is6_nonzero_inlet_levels_load_in_every_form(tmp_path, fid, edit, v):
    """IS-6, accepted now: a nonzero inlet level in every form the rules of
    every mode allow (scalar for one mode, per mode, the smallest
    subnormal, low-pass, a level matrix with coherence 0.99 and 1, with
    level_imag, explicit matrices with and without values_imag, explicit
    values for one mode): it loads, the resolved source keeps the
    declared values and the inlet mode is resolved as given."""
    d = edit(_small_inlet())
    case = config.load_noise_sim(_write(tmp_path, d))
    s = case['source_csd']
    assert {k: s[k] for k in d['source_csd']} == d['source_csd']
    inlet = [m for m in case['modes'] if m.get('kind') == 'inlet_temperature']
    assert [m['name'] for m in inlet] == ['T_inlet']
    j = [m['name'] for m in case['modes']].index('T_inlet')
    if s['kind'] == 'explicit':
        vals = s['values']
        got = vals[0] if not isinstance(vals[0], list) else vals[0][j][j]
    else:
        lv = s['level']
        got = lv if not isinstance(lv, list) else (lv[j][j] if isinstance(lv[0], list) else lv[j])
    assert got == v and got > 0


def test_is6_subnormal_inlet_level_runs_and_is_stored(tmp_path):
    """REV-3dadd5f-02 (superseded by P2b): the smallest positive double
    5e-324 as the inlet level loads and runs (exit 0), and S_q stores it
    exactly; no residual zero or threshold rule."""
    d = _src(kind='white', level=[1.0e-6, 1.0e-6, 5.0e-324])(_small_inlet())
    out = tmp_path/'out'
    assert _main(_write(tmp_path, d), out) == 0
    z = _read(out)['z']
    assert np.all(z['S_q'][:, 2, 2] == 5.0e-324)


REFUSED = [
    ('levels_M_minus_1', FLOW_1G, _src(kind='white', level=[1.0e-6, 1.0e-2]),
     '2 levels for 3 modes'),
    ('levels_M_plus_1', FLOW_1G, _src(kind='white', level=[1.0e-6, 1.0e-6, 1.0e-2, 1.0e-2]),
     '4 levels for 3 modes'),
    ('negative_inlet', FLOW_1G, _src(kind='white', level=[1.0e-6, 1.0e-6, -1.0e-2]),
     'noise_sim validation failed'),
    ('negative_subnormal_inlet', FLOW_1G, _src(kind='white', level=[1.0e-6, 1.0e-6, -5.0e-324]),
     'noise_sim validation failed'),
    ('lowpass_negative_inlet', FLOW_1G,
     _src(kind='lowpass', level=[1.0e-6, 1.0e-6, -1.0e-2], corner_hz=5.0e-2),
     'noise_sim validation failed'),
    ('matrix_coherence_101', FLOW_1G,
     lambda d: _src(kind='white', level=[[1.0e-6, C101], [C101, 1.0e-2]])(_pair(d)),
     'positive semidefinite'),
    ('matrix_coherence_101_imag', FLOW_1G,
     lambda d: _src(kind='white', level=[[1.0e-6, 0.0], [0.0, 1.0e-2]],
                    level_imag=[[0.0, C101], [-C101, 0.0]])(_pair(d)),
     'positive semidefinite'),
    ('explicit_coherence_101', FLOW_1G,
     lambda d: _src(kind='explicit', values=[[[1.0e-6, 0.0], [0.0, 1.0e-2]]]*4
                    + [[[1.0e-6, C101], [C101, 1.0e-2]]])(_pair(d)),
     'positive semidefinite'),
    ('stagnant_base', SEED, None, 'needs a flowing base case'),
    ('no_feedback_block', FLOW_1G, lambda d: (d.pop('feedback'), d)[1], 'needs a feedback block'),
]


@pytest.mark.parametrize('rid,base,edit,match', REFUSED, ids=[r[0] for r in REFUSED])
def test_is6_refusals_are_config_errors_and_exit_2(tmp_path, rid, base, edit, match):
    """IS-6, refused (ConfigError at load, exit 2 through the CLI, no output
    directory): M - 1 and M + 1 levels with T_inlet present, a negative
    inlet level (-1e-2 and -5e-324; white and low-pass), a level matrix
    (real or imaginary cross level) or an explicit matrix with |S_q[in,
    j]|^2 = 1.01 S_q[in, in] S_q[j, j] (smallest eigenvalue about -1e-8,
    the tolerance 1e-14), and P2's inlet refusals as landed: a stagnant base
    case (with a sink) and no feedback block."""
    d = _small_inlet()
    if base == SEED:
        d['base_case'] = str(SEED)
        d['feedback']['thermal']['sink_conductance_W_per_K'] = 3.6e+5
        d['modes'] = [m for m in d['modes'] if m['name'] != 'A_advected']
        d['source_csd']['level'] = [1.0e-6, 1.0e-2]
    p = _write(tmp_path, edit(d) if edit is not None else d)
    with pytest.raises(config.ConfigError, match=match):
        config.load_noise_sim(p)
    out = tmp_path/'out'
    assert _main(p, out) == 2
    assert not out.exists()


def test_is6_no_message_names_the_level_0_rule(tmp_path):
    """P2's level-0 refusal text is gone: a nonzero inlet level on the
    inlet's row and column of a PSD matrix (where P2 refused) loads, and
    the schema's mode description no longer states the rule."""
    d = _src(kind='white', level=[[1.0e-6, 1.0e-5], [1.0e-5, 1.0e-2]],
             level_imag=[[0.0, 1.0e-5], [-1.0e-5, 0.0]])(_pair(_small_inlet()))
    config.load_noise_sim(_write(tmp_path, d))
    schema = json.loads((Path(config.__file__).parent/'schemas'/'noise_sim.schema.json')
                        .read_text())
    text = schema['$defs']['mode']['description']
    assert 'exactly 0' not in text and 'planned for P3' not in text
    assert 'K^2' in text


# ============================================== IS-D5 placement and gates

def test_temperature_spectra_only_on_flowing_feedback_runs(runs):
    """IS-D5: no S_T_* (npz, manifest arrays and axes, finite gate,
    feedback outputs) without a feedback block (the CI windows case) or on
    a stagnant base with one (the seed with a sink); no source_csd
    inlet_temperature record without an inlet mode. On a flowing feedback
    run without an inlet mode both are stored and S_T_inlet is exactly 0
    at r_T = 0 (t_in = 0); S_T_outlet > 0."""
    for key in ('ex2', 'seed_feedback'):
        r = runs[key]
        assert r['rc'] == 0, key
        man = r['man']
        assert not set(T_KEYS) & set(r['z']), key
        assert not set(T_KEYS) & set(man['arrays']), key
        assert not set(T_KEYS) & set(man['orientation']['axes']), key
        assert not set(T_KEYS) & set(man['verification']['gates']['finite']['arrays']), key
        assert 'inlet_temperature' not in man['source_csd'], key
    assert not set(T_KEYS) & set(runs['seed_feedback']['man']['feedback']['outputs'])
    assert 'feedback' not in runs['ex2']['man']
    for key in ('no_inlet', 'p2fb'):
        r = runs[key]
        assert r['rc'] == 0, key
        assert set(T_KEYS) <= set(r['z']) and 'inlet_temperature' not in r['man']['source_csd']
        assert np.all(r['z']['S_T_inlet'] == 0) and np.all(r['z']['S_T_outlet'] > 0), key
        assert set(T_KEYS) <= set(r['man']['feedback']['outputs']), key


def _gate_arrays(z) -> dict:
    keys = ('omega_rad_s', 'K', 'S_q', 'S_e', 'S_y', 'apsd', 'coherence', 'phase', 'y0',
            'backward_error', 'band_variance', 'K_open', 'dT_salt', 'dT_graphite', 'dT_outlet',
            'power', 'thermal_backward_error') + T_KEYS
    return {k: np.array(z[k]) for k in keys}


@pytest.mark.parametrize('key', T_KEYS)
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_finite_gate_covers_the_temperature_spectra(runs, key, bad):
    """IS-D5: a non-finite S_T_outlet or S_T_inlet fails the finiteness gate
    at its omega (and only that gate); the clean arrays pass."""
    a = _gate_arrays(runs['ex']['z'])
    g0 = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g0) == set() and set(T_KEYS) <= set(g0['finite']['arrays'])
    a[key][9] = bad
    g = run_noise.evaluate_gates(a, 1.0e-10)
    assert _failing(g) == {'finite'} and g['finite']['arrays'][key] is False
    assert g['finite']['failing_omega_rad_s'] == [float(a['omega_rad_s'][9])]


def test_failed_solve_leaves_nan_temperature_spectra_rows(tmp_path, monkeypatch):
    """A closed-loop solve failing at one omega (the grid solved omega by
    omega): S_T_outlet and S_T_inlet are NaN there and bitwise the clean
    run's elsewhere; the finite gate fails at that omega only; exit 1."""
    d = _small_grid(_example(), dict(unit='rad/s', min=1.0e-1, max=1.0e+2, n_points=6,
                                     spacing='log'))
    p = _write(tmp_path, d)
    assert _main(p, tmp_path/'ref') == 0
    z0 = _read(tmp_path/'ref')['z']
    bad = float(z0['omega_rad_s'][2])
    orig = fb._augmented

    def wrapped(st, w):
        if float(w) == bad:
            raise FloatingPointError('injected closed-loop failure')
        return orig(st, w)
    monkeypatch.setattr(fb, '_augmented', wrapped)
    out = tmp_path/'out'
    assert _main(p, out) == 1
    r = _read(out)
    z = r['z']
    failed = np.arange(6) == 2
    for key in T_KEYS:
        assert np.all(np.isnan(z[key][failed])), key
        assert _same(z[key][~failed], z0[key][~failed]), key
    gates = r['man']['verification']['gates']
    assert gates['finite']['failing_omega_rad_s'] == [bad]
    assert gates['finite']['arrays']['S_T_outlet'] is False


# ================================================================== IS-1

def test_is1_no_git_member_sets(runs):
    """IS-1 without git (CI's shallow checkout): the P2 feedback example's
    npz members are those of the P2 landing plus S_T_outlet and S_T_inlet;
    the CI windows case's are the P2 set without the feedback members;
    both exit 0."""
    assert runs['p2fb']['rc'] == 0 and runs['ex2']['rc'] == 0
    assert set(runs['p2fb']['z']) == P2_FEEDBACK_MEMBERS | set(T_KEYS)
    assert set(runs['ex2']['z']) == P2_FEEDBACK_MEMBERS - FEEDBACK_ONLY
    assert set(runs['ex']['z']) == P2_FEEDBACK_MEMBERS | set(T_KEYS)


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
        with open(tar, 'wb') as fh:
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


def _strip_temperature_spectra(man: dict) -> tuple[dict, dict]:
    """The manifest without the S_T_outlet and S_T_inlet entries P2b adds
    (arrays, orientation axes, the finite gate's arrays, the feedback
    output texts), and those entries."""
    m = copy.deepcopy(man)
    places = [('arrays',), ('orientation', 'axes'), ('verification', 'gates', 'finite', 'arrays')]
    if 'feedback' in m:
        places.append(('feedback', 'outputs'))
    removed = {}
    for path in places:
        node = m
        for k in path:
            node = node[k]
        for key in T_KEYS:
            if key in node:
                removed[('.'.join(path), key)] = node.pop(key)
    return m, removed


def test_is1_p2_landing_configs_are_unchanged_but_for_the_temperature_spectra(tmp_path):
    """IS-1 (git archive of the P2 landing 1167567; skipped without git or
    the commit): every configs/noise/ config present at the P2 landing,
    through the CLI in its own interpreter at the base and here: every npz
    member of the base run bitwise (apart from source_sha256), the same
    resolved_config.json bytes, and the manifest as P2's Z-3 compares it
    (the package version masked, _mask_version);
    the only additions are S_T_outlet and S_T_inlet with their arrays,
    axes, finite-gate and feedback-output entries, on the configs with a
    feedback block on a flowing base case only (the feedback example)."""
    base = _base_tree(tmp_path, P2_LANDING)
    if base is None:
        pytest.skip(f'{P2_LANDING[:7]} unavailable (git missing or a shallow checkout)')
    assert sorted(p.stem for p in (base/'configs'/'noise').glob('*.yaml')) == sorted(P2_CONFIGS)
    tip_src = Path(msrnoise.__file__).resolve().parents[1]
    for name in P2_CONFIGS:
        rc_b = _cli_run(base, base/'src', name, tmp_path/f'{name}-base')
        rc_t = _cli_run(ROOT, tip_src, name, tmp_path/f'{name}-tip')
        assert rc_b == rc_t == 0, name
        b, t = _read(tmp_path/f'{name}-base'), _read(tmp_path/f'{name}-tip')
        added = set(t['z'])-set(b['z'])
        assert set(b['z']) <= set(t['z']), name
        assert added == (set(T_KEYS) if name == P2FB else set()), (name, added)
        for key in b['z']:
            if key != 'source_sha256':
                assert _same(t['z'][key], b['z'][key]), (name, key)
        assert t['cfg_bytes'] == b['cfg_bytes'], name
        core, removed = _strip_temperature_spectra(_manifest_core(t['man']))
        assert core == _manifest_core(b['man']), name
        if name == P2FB:
            assert {k for _, k in removed} == set(T_KEYS)
            assert len(removed) == 8
            for key in T_KEYS:
                assert removed[('arrays', key)]['unit'] == T_UNIT
                assert removed[('orientation.axes', key)] == ['f']
                assert removed[('verification.gates.finite.arrays', key)] is True
        else:
            assert removed == {}, name
