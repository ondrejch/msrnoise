"""TASK-20261025-07 phase RC (level c): the msrnoise estimate of
``scripts/msre_void_replication.py model`` and ``summary`` (card, addendum of 2026-11-12,
section H, and the owner's confirmation of 2026-11-13: F2 at the [2315] Fig. 8 bin centers
k d, the card's (k + 0.5) d kept as a labeled secondary).

Independence: every reference below is the test author's own computation from the card. The
transfer is G_P(omega; V) = (a_V V/P0) K_rho with a_V = 0.18 per unit void fraction and P0 =
19.696 psia, derived here from M-C1 (dV = -V dP/P0, rho = -a_V dV); then V_M = |G|_exp/|G_P(VF_ref)|
VF_ref = 100 |G|_exp P0/(a_V |K_rho|) in vol % (independent of VF_ref), Kbar2 the
weighted mean of |K_rho|^2 over F2 with exact ``Fraction`` overlaps of the bins with [0.5, 2]
cps, S_P = alpha (100 P0/a_V)^2/Kbar2, rms sqrt(1.5 S_P) and sqrt(3 S_P). The printed |G|_exp
come from the independent transcription ``tests/fixtures/msre_void_printed_independent.yaml``.
Kernels at 16 cells are recomputed with the unedited P5c library
(``scripts/msre_feedback_compare.py``, pinned by sha256) at omega = 2 pi f and an own
central-difference rho_A. Synthetic runs carry K_rho, the detector K and the power as three
different arrays, a 0 MW kernel that differs from the 5 MW ones at F1, and are decided far from
every tolerance.

- RC-T1  config loader: the committed config, unknown/missing keys, every card setting.
- RC-T2  frequency sets (F2 = k d by the ruling, F2L = (k + 1/2) d, F1 harmonics from 1) and
         the bin weights of both layouts; R6's bins.
- RC-T3  V-C8 wiring: continuum_csd's detector entry against (a_V V/P0) K_rho, complex.
- RC-T4  words of R2 and R5 (nearest end, nearest r_T, closed bracket).
- RC-T5  rc_evaluate on synthetic runs: V-C2..V-C9 decisions and R1-R7 against own values;
         unavailable frequencies (refused or below the judged band) never substituted.
- RC-T6  _rc_execute: omega = 2 pi f, V-C4 on both backward errors, V-C6 masks.
- RC-T7  the overlap rule (per element and max denominator; words identical).
- RC-T8  the CLI: summary on synthetic runs (exit 0/1/2), refusals; a 16-cell smoke model run
         recomputed with the P5c library (K_rho = power/rho_A, rho_A at delta and delta/2).
- RC-T9  record binding (skips without 00runs/): pins, own recomputation of V-C3..V-C7 and
         R1-R6 from the stored kernels, the summary rerun, the fixed words.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_replication.py'
MODEL_CFG = ROOT / 'configs' / 'void' / 'msre_void_model.yaml'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'msre_void_printed_independent.yaml'

_spec = importlib.util.spec_from_file_location('msre_void_replication_rc_under_test', SCRIPT)
R = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = R
_spec.loader.exec_module(R)

# --- the card's settings (section H), written here independently ---------------------------
A_V = 0.18                          # dk/k per unit void fraction (|-0.18| % per vol %)
P0 = 19.696                         # psia: 5 psig + 14.696
VF_REF_PCT = 0.064                  # [2318] p. 40, vol %
WIRING_V = (6.4e-4, 2.3e-4, 4.5e-4)
D = Fraction(15, 128)               # [2315] Fig. 8 bin width, cps
F2_BINS = range(4, 18)
BAND = (Fraction(1, 2), Fraction(2))
ALPHA = {'4.34 x 10^-6': 4.34e-6, '1.17 x 10^-6': 1.17e-6}   # per (vol %)^2
RTS = (0.0, 0.5, 1.0)
RT_ID = {0.0: '0', 0.5: '0p5', 1.0: '1'}
SCHEMES = ('analog', 'd_analog_cpsd', 'fourco', 'cabs')
WORDS_FIXED = {"inside the reports' bracket", 'partly inside',
               'inside the printed 0.01 to 0.05 psi', 'consistent', 'not consistent',
               'unavailable'}

FIX = yaml.safe_load(FIXTURE.read_text())
MODEL = R.load_model(MODEL_CFG)
SRC = R.rc_sources(MODEL)
PINS = R._rc_pins(MODEL, SRC)
#: the pins of the RC record (13 units, summary): the model config and the compare script as
#: they were when it ran, before the 2026-11-14 tree_identity re-pin (GROK-20261114-04)
MODEL_CFG_SHA_RECORD = '6e322551f0b1a85c7ac334d61c9f0431ea9c3d1d2a2b420d869b2787afe94262'
COMPARE_SHA_RECORD = 'e704347063863ac4c5a7903d68f8ae3e77fd727675e839c929375ba55ad82aa9'
PINS_RECORD = copy.deepcopy(PINS)
PINS_RECORD['model_config']['sha256'] = MODEL_CFG_SHA_RECORD
PINS_RECORD['p5c_script']['sha256'] = COMPARE_SHA_RECORD
LOADED = R.load_printed(R.DEFAULT_PRINTED)
DIG = R.load_digitized(R.DEFAULT_DIGITIZED)
GRID = R.rc_grid(DIG)
F = np.asarray(GRID['f_hz'], dtype=float)
IDX = GRID['index']


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _printed_rows():
    """(scheme, f cps, harmonic n, |G|_exp) from the independent transcription."""
    freq = FIX['freq']
    rows = [('analog', 0.025, 1, float(FIX['text'][6][2]))]
    assert FIX['text'][6][:2] == [2318, 33] and FIX['text'][6][2] == '0.00128'
    for scheme, key in (('d_analog_cpsd', 'table1_danalog'), ('fourco', 'table2_fourco'),
                        ('cabs', 'table3_cabs')):
        for j, g in enumerate(FIX[key]['G']):
            n = j + 1
            assert Fraction(freq[j]) == Fraction(n, 40)
            rows.append((scheme, float(Fraction(n, 40)), n, float(g)))
    return rows


ROWS = _printed_rows()
G_OF = {(s, n): g for s, _, n, g in ROWS}


def own_vm(g_exp, K):
    """V_M in vol %: |G|_exp/|G_P(VF_ref)| x VF_ref with G_P = (a_V VF_ref/P0) K_rho."""
    gp = A_V * (VF_REF_PCT / 100.0) / P0 * abs(K)
    return g_exp / gp * VF_REF_PCT


def own_weights(layout):
    out = {}
    for k in F2_BINS:
        if layout == 'k d':
            lo, hi = (k - Fraction(1, 2)) * D, (k + Fraction(1, 2)) * D
        else:
            lo, hi = k * D, (k + 1) * D
        out[k] = (min(hi, BAND[1]) - max(lo, BAND[0])) / D
    return out


def own_f2(layout):
    return {k: float(k * D) if layout == 'k d' else float((k + Fraction(1, 2)) * D)
            for k in F2_BINS}


def own_kbar2(Kf, layout='k d'):
    """Kf: f -> complex K_rho (or None)."""
    w = own_weights(layout)
    f2 = own_f2(layout)
    vals = [(float(w[k]), Kf(f2[k])) for k in F2_BINS]
    if any(v is None for _, v in vals):
        return None
    return sum(wk * abs(v) ** 2 for wk, v in vals) / sum(wk for wk, _ in vals)


def own_sp(alpha, kb):
    return alpha * (100.0 * P0 / A_V) ** 2 / kb


def own_bracket_word(vals):
    lo, hi = 0.023, 0.045
    ins = [lo <= v <= hi for v in vals]
    if all(ins):
        return "inside the reports' bracket", None
    if any(ins):
        return 'partly inside', None
    x = min(lo / v if v < lo else v / hi for v in vals)
    return f'outside by a factor {x:.3g}', x


def own_pressure_word(rms):
    lo, hi = 0.01, 0.05
    if lo <= rms <= hi:
        return 'inside the printed 0.01 to 0.05 psi', None
    x = lo / rms if rms < lo else rms / hi
    return f'outside by a factor {x:.3g}', x


def rel(a, b):
    return abs(a - b) / abs(b)


# ===========================================================================
# RC-T1  the config loader
# ===========================================================================
def test_committed_config_is_the_cards():
    cfg = yaml.safe_load(MODEL_CFG.read_text())
    assert cfg['format'] == 'msrnoise-msre-void-model/1'
    m, v, fr = cfg['model'], cfg['void'], cfg['frequencies']
    assert m['config'] == 'configs/feedback/msre_235u.yaml'
    assert m['script'] == 'scripts/msre_feedback_compare.py'
    assert (m['mesh_cells'], m['mesh_cells_half']) == (4096, 2048)
    assert m['powers_MW'] == [0.0, 5.0] and m['loop_return_fractions_T'] == [0.0, 0.5, 1.0]
    assert m['input'] == 'absorption'
    assert (m['sensitivity_power_MW'], m['sensitivity_r_T']) == (5.0, 0.5)
    assert v['model'] == 'M-C1'
    assert v['void_coefficient_per_unit_void_fraction'] == A_V
    assert v['pressure_psia'] == P0
    assert v['wiring_void_fractions'] == list(WIRING_V)
    assert fr['f1'] == {'base_cps': '0.025', 'harmonics': [1, 2, 3, 4, 5, 6]}
    assert fr['f2'] == {'bin_width_cps': '15/128', 'bins': [4, 17], 'center': 'k d'}
    assert fr['f2_pre_ruling']['center'] == '(k + 1/2) d'
    assert fr['f3'] == ['0.2', '0.3', '0.5', '0.7', '1', '1.5', '2', '3', '4']
    # the pins are the tracked files' sha256
    root = ROOT
    assert SRC['mismatched'] == []
    assert m['config_sha256'] == R._sha256_file(root / m['config'])
    assert m['script_sha256'] == R._sha256_file(root / m['script'])
    assert cfg['printed']['sha256'] == R._sha256_file(root / cfg['printed']['path'])
    for fid, sha in cfg['digitized']['sha256'].items():
        assert sha == R._sha256_file(root / cfg['digitized']['directory'] / f'{fid}.yaml')
    assert MODEL['sha256'] == R._sha256_file(MODEL_CFG)


def _write_cfg(tmp_path, edit):
    cfg = yaml.safe_load(MODEL_CFG.read_text())
    edit(cfg)
    p = tmp_path / 'model.yaml'
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def _set(sec, key, val):
    def f(cfg):
        cfg[sec][key] = val
    return f


REFUSALS = {
    'a_V as a percent (M1)': _set('void', 'void_coefficient_per_unit_void_fraction', 0.0018),
    'a_V signed (M2)': _set('void', 'void_coefficient_per_unit_void_fraction', -0.18),
    'P0 gauge (M3)': _set('void', 'pressure_psia', 5.0),
    'P0 bool': _set('void', 'pressure_psia', True),
    'harmonics from 0 (M11)': _set('frequencies', 'f1',
                                   {'base_cps': '0.025', 'harmonics': [0, 1, 2, 3, 4, 5]}),
    'f2 pre-ruling as primary (M9)': _set('frequencies', 'f2',
                                          {'bin_width_cps': '15/128', 'bins': [4, 17],
                                           'center': '(k + 1/2) d'}),
    'f2 width as float': _set('frequencies', 'f2',
                              {'bin_width_cps': 0.1171875, 'bins': [4, 17], 'center': 'k d'}),
    'f3 without 4 cps': _set('frequencies', 'f3', ['0.2', '0.3', '0.5', '0.7', '1', '1.5', '2',
                                                   '3']),
    'mesh 2048': _set('model', 'mesh_cells', 2048),
    'half mesh 1024': _set('model', 'mesh_cells_half', 1024),
    'powers': _set('model', 'powers_MW', [5.0]),
    'r_T': _set('model', 'loop_return_fractions_T', [0.5]),
    'fission input': _set('model', 'input', 'fission'),
    'sensitivity r_T': _set('model', 'sensitivity_r_T', 1.0),
    'void model': _set('void', 'model', 'M-C2'),
    'wiring V': _set('void', 'wiring_void_fractions', [6.4e-4]),
    'VF_ref item': _set('void', 'vf_ref_item', 'tm2318_p40_vf_other'),
    'P5c config': _set('model', 'config', 'configs/feedback/msre_233u.yaml'),
    'bad sha': _set('model', 'config_sha256', 'ABC'),
    'digitized pins short': lambda c: c['digitized']['sha256'].pop('tm2315_fig08'),
    'unknown top key': lambda c: c.update(extra=1),
    'missing top key': lambda c: c.pop('void'),
    'unknown void key': _set('void', 'slip', 1.0),
    'missing model key': lambda c: c['model'].pop('input'),
    'format': lambda c: c.update(format='msrnoise-msre-void-model/2'),
    'empty note': _set('void', 'pressure_note', ''),
}


@pytest.mark.parametrize('name', sorted(REFUSALS))
def test_loader_refuses(tmp_path, name):
    p = _write_cfg(tmp_path, REFUSALS[name])
    with pytest.raises(R.UsageError):
        R.load_model(p)


def test_loader_accepts_an_unedited_copy(tmp_path):
    p = _write_cfg(tmp_path, lambda c: None)
    m = R.load_model(p)
    assert m['cfg']['void']['pressure_psia'] == P0


# ===========================================================================
# RC-T2  frequency sets, bin weights
# ===========================================================================
def test_frequency_sets_follow_the_ruling():
    s = GRID['sets']
    assert s['F1'] == [float(Fraction(n, 40)) for n in range(1, 7)]
    assert s['F2'] == [float(k * D) for k in F2_BINS]          # bin centers k d (ruling)
    assert s['F2'][0] == 0.46875 and s['F2'][-1] == 1.9921875
    assert s['F2L'] == [float((k + Fraction(1, 2)) * D) for k in F2_BINS]
    assert s['F5'] == [float(k * D) for k in (1, 2, 3)]
    assert s['F3'] == [0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]
    # F4: the digitized Fig. 3a curve nodes (not missing) and the experimental symbols
    doc = yaml.safe_load((ROOT / 'configs/void/msre_digitized/tm2318_fig03a.yaml').read_text())
    pan = doc['panels'][0]
    curve = next(c for c in pan['curves'] if c['id'] == 'calculated')
    nodes = [float(n['node']) for n in curve['reading']['nodes'] if not n.get('missing')]
    syms = [float(p['x_value'])
            for p in next(q for q in pan['point_sets'] if q['id'] == 'experimental')['points']]
    assert s['F4n'] == nodes and s['F4s'] == syms
    allf = sorted(set(s['F1'] + s['F2'] + s['F2L'] + s['F5'] + s['F3'] + nodes + syms))
    assert GRID['f_hz'] == allf


def test_bin_weights_both_layouts():
    kd = own_weights('k d')
    assert kd[4] == Fraction(7, 30) and kd[17] == Fraction(17, 30)
    assert all(kd[k] == 1 for k in range(5, 17))
    pre = own_weights('(k + 1/2) d')
    assert pre[4] == Fraction(11, 15) and pre[17] == Fraction(1, 15)
    assert all(pre[k] == 1 for k in range(5, 17))
    assert R._weights('k d') == kd
    assert R._weights('(k + 1/2) d') == pre


def test_r6_bins():
    # bin k spans [(k - 1/2) d, (k + 1/2) d]: 1 cps lies in bin 9, 0.2 cps in bin 2
    assert R._bin_of(1.0) == 9 and R._bin_of(0.2) == 2
    assert (Fraction(17, 2) * D <= 1 < Fraction(19, 2) * D)
    assert (Fraction(3, 2) * D <= Fraction(1, 5) < Fraction(5, 2) * D)


def test_chunks_cover_the_plan():
    units = R.rc_plan(4096)
    assert len(units) == 13
    for N in (1, 2, 5, 13):
        got = []
        for i in range(N):
            part, ci, cn = R.chunk_units(units, f'{i}/{N}')
            assert (ci, cn) == (i, N)
            got += part
        assert got == units
    for bad in ('13/13', '1/0', 'a/b', '-1/2'):
        with pytest.raises(R.UsageError):
            R.chunk_units(units, bad)


# ===========================================================================
# RC-T3  V-C8 wiring (own closed form, complex, at D-like non-unit values)
# ===========================================================================
def _ktest(n=41, seed=7):
    rng = np.random.default_rng(seed)
    mag = 10.0 ** rng.uniform(-1, 3.5, n)
    ph = rng.uniform(-np.pi, np.pi, n)
    return mag * np.exp(1j * ph)


@pytest.mark.parametrize('V', WIRING_V)
def test_gp_wiring_closed_form(V):
    K = _ktest()
    omega = 2 * np.pi * np.geomspace(1e-3, 4.0, K.size)
    g = R.rc_gp(K, omega, V, u_cm_s=20.1, L_cm=170.027)
    want = (A_V * V / P0) * K                    # +: more pressure, less void, more reactivity
    err = np.abs(g['K_aug'] - want).max() / np.abs(want).max()
    assert err <= 1e-14
    # the sign and phase matter, not only the modulus
    assert np.abs(g['K_aug'] + want).max() / np.abs(want).max() > 1.9


def test_gp_at_vf_ref_magnitude():
    K = np.array([1000.0 + 0j, -250.0j])
    g = R.rc_gp(K, np.array([0.1, 1.0]), VF_REF_PCT / 100.0, u_cm_s=20.1, L_cm=170.027)
    assert np.allclose(g['K_aug'], [0.18 * 6.4e-4 / 19.696 * 1000.0,
                                    -0.18 * 6.4e-4 / 19.696 * 250.0j], rtol=1e-14, atol=0)


# ===========================================================================
# RC-T4  words
# ===========================================================================
@pytest.mark.parametrize('vals', [
    [0.03, 0.04, 0.025],               # all inside
    [0.023, 0.045, 0.03],              # closed bracket ends
    [0.03, 0.01, 0.01],                # some inside
    [0.01, 0.01, 0.06],                # none inside, both sides
    [0.0154, 0.0133, 0.0117],          # below: nearest r_T is the largest value
    [0.05, 0.06, 0.07],                # above: nearest r_T is the smallest value
    [0.010, 0.060, 0.020],             # both sides: nearest end per value
])
def test_bracket_words(vals):
    got = R._bracket_word(vals)
    want, x = own_bracket_word(vals)
    assert got['words'] == want
    if x is None:
        assert got['x'] is None
    else:
        assert rel(got['x'], x) <= 1e-15


def test_bracket_word_pins():
    assert R._bracket_word([0.0154, 0.0133, 0.0117])['words'] == 'outside by a factor 1.49'
    assert R._bracket_word([0.03, 0.01, 0.01])['words'] == 'partly inside'
    assert R._bracket_word([0.05, 0.06, 0.07])['words'] == 'outside by a factor 1.11'
    assert R._bracket_word([0.010, 0.060, 0.020])['words'] == 'outside by a factor 1.15'
    assert R._bracket_word([0.03, None, 0.03])['words'] == 'unavailable'


@pytest.mark.parametrize('rms', [0.005, 0.01, 0.03, 0.05, 0.0621, 0.12])
def test_pressure_words(rms):
    got = R._pressure_word(rms)
    want, x = own_pressure_word(rms)
    assert got['words'] == want
    assert (got['x'] is None) == (x is None)
    assert R._pressure_word(None)['words'] == 'unavailable'


# ===========================================================================
# RC-T5  rc_evaluate on synthetic runs
# ===========================================================================
COMMIT = '1' * 40
TREE = '2' * 40
RHO = -3.75e-3           # a stand-in rho_A (K_rho = power/rho_A); != 1, so power != K_rho


def k0(f):
    f = np.asarray(f, dtype=float)
    return (300.0 / (1 + 1j * f / 0.08) + 40.0 * np.exp(-0.7j) / (1 + 1j * f / 1.3)
            + 150.0 * np.exp(-((f - 1.1) / 0.35) ** 2 + 2j * f))     # structure in the band


def k5(f, rT):
    f = np.asarray(f, dtype=float)
    return k0(f) * (1 + (0.4 + 0.25 * rT) * np.exp(-(f / 0.15) ** 2))


def _ker_arrays(K):
    n = F.size
    z = np.zeros(n, dtype=bool)
    return dict(K_rho=np.asarray(K, dtype=complex), power=np.asarray(K) * RHO,
                K=3.0 * np.asarray(K) + 2.0, K_open=0.5 * np.asarray(K),
                rho_A=np.array(RHO), backward_error=np.full(n, 1e-15),
                thermal_backward_error=np.full(n, 2e-15), thermal_above_omega_res=z.copy(),
                advected_above_omega_res=z.copy(), below_verified_band=z.copy(),
                above_verified_band=z.copy(), omega_T=np.array(0.05), f_hz=F.copy(),
                VC4_pass=np.array(True))


def synth_kernels():
    """unit id -> K_rho on the grid."""
    out = {}
    for n, fac in ((4096, 1.0), (2048, 1.0 + 1e-3)):
        out[f'ker__P0__N{n}'] = k0(F) * fac
        for r in RTS:
            out[f'ker__P5__rT{RT_ID[r]}__N{n}'] = k5(F, r) * fac
    out['s4__P5__rT0p5__N4096'] = k5(F, 0.5) * 1.002
    out['s3__P5__rT0p5__N4096'] = k5(F, 0.5) * 0.97 * np.exp(0.1j)
    return out


def synth_runs(kernels=None):
    kernels = synth_kernels() if kernels is None else kernels
    runs = {}
    for u in R.rc_plan(4096):
        rid = u['id']
        if u['kind'] == 'sys':
            arrays = dict(rho_A=np.array(RHO), rho_A_half=np.array(RHO * (1 + 1e-9)),
                          rho_A_rel_diff=np.array(1e-9), VC2_pass=np.array(True),
                          VC3_pass=np.array(True), sigma_a_equal=np.array(True))
        elif u['kind'] == 'v6':
            omega = 2 * np.pi * F
            arrays = dict(rel_err=np.full(F.size, 1e-4), refused=np.zeros(F.size, bool),
                          judged=omega >= 1e-2, f_hz=F.copy(), VC6_pass=np.array(True))
        else:
            arrays = _ker_arrays(kernels[rid])
        meta = dict(record='rc-model-unit', schema=R.RC_SCHEMA, task=R.RC_TASK, unit=u,
                    status='ok', npz_keys=sorted(arrays), pins=copy.deepcopy(PINS),
                    commit=COMMIT, tree=TREE,
                    script=dict(path='scripts/msre_void_replication.py', sha256='3' * 64),
                    mesh_M=4096, smoke=False, grid_size=F.size)
        runs[rid] = dict(meta=meta, arrays=arrays, manifest_sha256='4' * 64)
    return runs


def synth_driver():
    return dict(record='rc-model-driver', host_label='synthetic host',
                environment=dict(numpy=np.__version__), blas_kernel='native', commit=COMMIT,
                endf_h5=dict(status='absent'), runs=[])


def evaluate(runs=None, driver='default'):
    runs = synth_runs() if runs is None else runs
    driver = synth_driver() if driver == 'default' else driver
    return R.rc_evaluate(runs, MODEL, LOADED, DIG, driver)


@pytest.fixture(scope='module')
def base_eval():
    return evaluate()


def Kf_of(K, unav=()):
    def f(x):
        i = IDX[x]
        return None if i in unav else K[i]
    return f


def test_synthetic_checks_pass(base_eval):
    c = base_eval['checks']
    for k in ('V-C2', 'V-C3', 'V-C4', 'V-C5', 'V-C6', 'V-C7', 'V-C8', 'V-C9'):
        assert c[k]['passed'], k
    assert base_eval['unavailable_f_cps'] == []
    assert c['V-C8']['n'] == 6 * 3 and c['V-C8']['worst'] <= 1e-14


def test_vc5_own(base_eval):
    rows = base_eval['checks']['V-C5']['pairs']
    assert len(rows) == 4
    for row in rows:
        assert abs(row['max_rel'] - 1e-3) <= 1e-12


def test_vc7_own(base_eval):
    c = base_eval['checks']['V-C7']
    xs = []
    for r in RTS:
        for k in F2_BINS:
            f = float(k * D)
            xs.append(abs(abs(k5(f, r)) / abs(k0(f)) - 1.0))
    assert rel(c['x'], max(xs)) <= 1e-12 and c['x'] < 1e-3
    assert c['band_readings'].startswith('5 MW')


def test_r1_r2_own(base_eval):
    r = base_eval['readings']
    assert r['R1']['VF_ref_vol_pct'] == VF_REF_PCT
    vm1 = {}
    for rT in RTS:
        ents = r['R1']['by_r_T'][RT_ID[rT]]
        assert len(ents) == len(ROWS) == 17
        for e, (scheme, f, n, g) in zip(ents, ROWS):
            assert (e['scheme'], e['harmonic']) == (scheme, n)
            assert Fraction(e['frequency_cps']) == Fraction(n, 40)
            K = k5(f, rT)
            assert rel(e['V_M'], own_vm(g, K)) <= 1e-13
            assert rel(e['G_P_modulus'], A_V * 6.4e-4 / P0 * abs(K)) <= 1e-13
        vm1[rT] = sum(own_vm(g, k5(f, rT)) for s, f, n, g in ROWS if n == 1) / 4
        assert rel(r['R2']['V_M1_vol_pct'][RT_ID[rT]], vm1[rT]) <= 1e-13
        p = r['R2']['pressures_equal_to_models'][RT_ID[rT]]
        assert rel(p['P_model_A_psia'], P0 * 0.045 / vm1[rT]) <= 1e-13
        assert rel(p['P_model_B_psia'], P0 * 0.023 / vm1[rT]) <= 1e-13
    want, x = own_bracket_word([vm1[t] for t in RTS])
    assert r['R2']['words'] == want


def test_r1_uses_k_rho_at_5_mw_not_power_k_or_0_mw(base_eval):
    """The synthetic 0 MW kernel differs from the 5 MW ones by about 40 % at F1, and the
    stored power and detector K differ from K_rho: R1 must follow K_rho at 5 MW."""
    e = base_eval['readings']['R1']['by_r_T']['0p5'][0]
    assert abs(abs(k0(0.025)) / abs(k5(0.025, 0.5)) - 1) > 0.3
    assert rel(e['V_M'], own_vm(0.00128, k5(0.025, 0.5))) <= 1e-13


def test_r4_own(base_eval):
    r4 = base_eval['readings']['R4']
    r1 = base_eval['readings']['R1']
    for rT in RTS:
        o = r4['by_r_T'][RT_ID[rT]]
        for n in range(2, 7):
            assert rel(o['model_ratio'][str(n)],
                       abs(k5(n / 40, rT)) / abs(k5(1 / 40, rT))) <= 1e-13
        ents = [(n, own_vm(g, k5(f, rT)), s) for s, f, n, g in ROWS]
        num = sum(v / n ** 2 for n, v, _ in ents)
        den = sum(1 / n ** 2 for n, _, _ in ents)
        assert rel(o['weighted_mean_pooled'], num / den) <= 1e-13
        per = {}
        for s in SCHEMES:
            es = [(n, v) for n, v, ss in ents if ss == s]
            per[s] = sum(v / n ** 2 for n, v in es) / sum(1 / n ** 2 for n, _ in es)
            assert rel(o['weighted_mean_per_scheme'][s], per[s]) <= 1e-13
        assert rel(o['mean_of_schemes'], sum(per.values()) / 4) <= 1e-13
        assert len(r1['by_r_T'][RT_ID[rT]]) == 17
    # Table 4 ratios from the independent transcription
    for m in ('A', 'B'):
        t = [float(x) for x in FIX['table4_calc'][m]]
        for n in range(2, 7):
            assert rel(r4['table4_ratio'][m][str(n)], t[n - 1] / t[0]) <= 1e-15


def test_r5_own(base_eval):
    r5 = base_eval['readings']['R5']
    assert r5['powers_MW'] == [5.0] and r5['marked'] is None
    for rT in RTS:
        case = r5['by_case'][f'P5__rT{RT_ID[rT]}']
        for key, layout in (('primary', 'k d'), ('secondary_pre_ruling', '(k + 1/2) d')):
            kb = own_kbar2(lambda f: complex(k5(f, rT)), layout)
            got = case[key]
            assert got['layout'] == layout
            assert rel(got['Kbar2'], kb) <= 1e-13
            for atxt, alpha in ALPHA.items():
                a = got['alpha'][atxt]
                sp = own_sp(alpha, kb)
                assert rel(a['S_P_psi2_per_cps'], sp) <= 1e-13
                one, two = math.sqrt(1.5 * sp), math.sqrt(3.0 * sp)
                assert rel(a['one_sided']['rms_psi'], one) <= 1e-13
                assert rel(a['two_sided']['rms_psi'], two) <= 1e-13
                assert a['one_sided']['words'] == own_pressure_word(one)[0]
                assert a['two_sided']['words'] == own_pressure_word(two)[0]
    # the two layouts read different frequencies (the synthetic kernel is not flat)
    c = r5['by_case']['P5__rT0p5']
    assert rel(c['primary']['Kbar2'], c['secondary_pre_ruling']['Kbar2']) > 1e-4


def test_r5_unweighted_or_square_of_mean_differ():
    """Guards that the synthetic kernel separates the weighted mean of squares from the
    unit-weight mean and from the square of the mean (so the R5 test above decides)."""
    vals = [(float(own_weights('k d')[k]), complex(k5(float(k * D), 0.5))) for k in F2_BINS]
    ms = sum(w * abs(v) ** 2 for w, v in vals) / sum(w for w, _ in vals)
    unit = sum(abs(v) ** 2 for _, v in vals) / len(vals)
    sq = (sum(w * abs(v) for w, v in vals) / sum(w for w, _ in vals)) ** 2
    assert rel(unit, ms) > 1e-3 and rel(sq, ms) > 1e-3


def test_r6_own(base_eval):
    r6 = base_eval['readings']['R6']
    assert r6['norm_bin'] == 9 and r6['fall_bins'] == [2, 9]
    doc = yaml.safe_load((ROOT / 'configs/void/msre_digitized/tm2315_fig08.yaml').read_text())
    hists = {h['id']: {b['k']: b for b in h['bins']} for h in doc['panels'][0]['histograms']}
    for rT in RTS:
        case = r6['by_case'][f'P5__rT{RT_ID[rT]}']
        K1 = abs(k5(1.0, rT)) ** 2
        for t in ('0.2', '0.3', '0.5', '0.7', '1', '1.5', '2', '3', '4'):
            assert rel(case['model_shape_at_F3'][t], abs(k5(float(t), rT)) ** 2 / K1) <= 1e-13
        assert abs(case['model_fall_decades']
                   - math.log10(abs(k5(0.2, rT)) ** 2 / K1)) <= 1e-13
        for hid, bins in hists.items():
            got = {row['k']: row for row in case['fig8'][hid]['implied_S_P_over_bin_norm']}
            assert sorted(got) == list(range(1, 18))
            b9 = bins[9]
            for k in range(1, 18):
                b = bins.get(k)
                if b is None or 'y_value' not in b:
                    assert got[k]['status'] == 'unavailable'
                    continue
                want = ((b['y_value'] / abs(k5(float(k * D), rT)) ** 2)
                        / (b9['y_value'] / abs(k5(float(9 * D), rT)) ** 2))
                assert rel(got[k]['S_P_ratio'], want) <= 1e-13
            fall = case['fig8'][hid]['fall_decades']
            assert abs(fall - math.log10(bins[2]['y_value'] / b9['y_value'])) <= 1e-13
    # Fig. 4: normalization at the symbol nearest 1 cps (in log frequency)
    doc4 = yaml.safe_load((ROOT / 'configs/void/msre_digitized/tm2315_fig04.yaml').read_text())
    for ps in doc4['panels'][0]['point_sets']:
        near = min(ps['points'], key=lambda p: abs(math.log10(p['x_value'])))
        assert r6['fig4'][ps['id']]['norm_symbol']['f'] == near['x_value']


def test_r7_own(base_eval):
    r7 = base_eval['readings']['R7']
    assert r7['at'] == dict(power_MW=5.0, r_T=0.5)
    base_vm1 = sum(own_vm(g, k5(f, 0.5)) for s, f, n, g in ROWS if n == 1) / 4
    base_kb = own_kbar2(lambda f: complex(k5(f, 0.5)))
    for series, fac in (('s4', 1.002), ('s3', 0.97 * np.exp(0.1j))):
        o = r7['sensitivities'][series]
        vm1 = sum(own_vm(g, k5(f, 0.5) * fac) for s, f, n, g in ROWS if n == 1) / 4
        kb = own_kbar2(lambda f: complex(k5(f, 0.5) * fac))
        assert rel(o['V_M1'], vm1) <= 1e-13 and rel(o['Kbar2'], kb) <= 1e-13
        assert abs(o['V_M1_rel_change'] - (vm1 / base_vm1 - 1)) <= 1e-12
        assert abs(o['Kbar2_rel_change'] - (kb / base_kb - 1)) <= 1e-12
    assert abs(r7['sensitivities']['s3']['V_M1_rel_change'] - (1 / 0.97 - 1)) <= 1e-12


class FakeRC:
    def __init__(self, K, unav=()):
        self.K = K
        self.unav = set(unav)

    def k(self, series, P, rT):
        return self.K[(series, float(P), None if rT is None else float(rT))]

    def at(self, arr, f):
        i = IDX[f]
        return None if i in self.unav else arr[i]


def test_r3_two_u():
    """|K_rho| put 1.5 u above or 2.5 u below each digitized value (u in decades)."""
    doc = yaml.safe_load((ROOT / 'configs/void/msre_digitized/tm2318_fig03a.yaml').read_text())
    pan = doc['panels'][0]
    curve = next(c for c in pan['curves'] if c['id'] == 'calculated')
    sym = next(q for q in pan['point_sets'] if q['id'] == 'experimental')
    items = [('curve_nodes', float(n['node']), n['y_value'], curve['reading']['uncertainty']['y'])
             for n in curve['reading']['nodes'] if not n.get('missing')]
    items += [('symbols', float(p['x_value']), p['y_value'], sym['reading']['uncertainty']['y'])
              for p in sym['points']]
    idx = [IDX[f] for _, f, _, _ in items]
    assert len(set(idx)) == len(idx)            # no shared frequency: each item decided alone
    K = np.ones(F.size, dtype=complex)
    want = {}
    for j, (tag, f, y, u) in enumerate(items):
        s = 1.5 if j % 2 == 0 else -2.5
        K[IDX[f]] = y * 10.0 ** (s * u) * np.exp(0.3j * j)
        want[(tag, f)] = 'consistent' if s == 1.5 else 'not consistent'
    fk = FakeRC({('ker', 5.0, r): K for r in RTS})
    out = R.reading_r3(fk, DIG)
    for r in RTS:
        rows = out['by_r_T'][RT_ID[r]]
        n = 0
        for tag in ('curve_nodes', 'symbols'):
            for it in rows[tag]['items']:
                assert it['word'] == want[(tag, it['f_cps'])]
                assert rel(it['ratio'], abs(K[IDX[it['f_cps']]]) / it['digitized']) <= 1e-14
                assert rel(it['K_rho_modulus'], abs(K[IDX[it['f_cps']]])) <= 1e-15
                assert rel(it['two_u'], 2 * 0.015) <= 1e-15
                n += 1
            assert rows[tag]['n_consistent_all'] == sum(
                1 for (t, _), w in want.items() if t == tag and w == 'consistent')
        assert n == len(items)


def test_r3_unavailable_is_not_substituted():
    K = np.full(F.size, 100.0 + 0j)
    f = GRID['sets']['F4s'][3]
    fk = FakeRC({('ker', 5.0, r): K for r in RTS}, unav={IDX[f]})
    out = R.reading_r3(fk, DIG)
    it = next(i for i in out['by_r_T']['0p5']['symbols']['items'] if i['f_cps'] == f)
    assert it['status'] == 'unavailable' and 'word' not in it


def test_kbar2_own_and_unavailable_bin():
    K = k5(F, 0.5)
    fk = FakeRC({('ker', 5.0, 0.5): K})
    got = R.kbar2(fk, K, 'k d')
    assert rel(got['value'], own_kbar2(Kf_of(K))) <= 1e-13
    assert got['weights']['4'] == '7/30' and got['weights']['17'] == '17/30'
    got = R.kbar2(fk, K, '(k + 1/2) d')
    assert rel(got['value'], own_kbar2(Kf_of(K), '(k + 1/2) d')) <= 1e-13
    assert got['weights']['4'] == '11/15' and got['weights']['17'] == '1/15'
    fk = FakeRC({('ker', 5.0, 0.5): K}, unav={IDX[float(9 * D)]})
    got = R.kbar2(fk, K, 'k d')
    assert got['value'] is None and got['unavailable_bins'] == [9]


def test_r5_one_own():
    kb = dict(value=54547.0, layout='k d', unavailable_bins=[])
    out = R._r5_one(kb, LOADED['items'])
    for atxt, alpha in ALPHA.items():
        a = out['alpha'][atxt]
        sp = own_sp(alpha, 54547.0)
        assert rel(a['S_P_psi2_per_cps'], sp) <= 1e-14
        assert rel(a['one_sided']['rms_psi'], math.sqrt(1.5 * sp)) <= 1e-14
        assert rel(a['two_sided']['rms_psi'], math.sqrt(3.0 * sp)) <= 1e-14
    # the record's order of magnitude: 0.0621 psi (factor 1.24) and 0.12 psi (2.39)
    assert out['alpha']['1.17 x 10^-6']['one_sided']['words'] == 'outside by a factor 1.24'
    assert out['alpha']['4.34 x 10^-6']['one_sided']['words'] == 'outside by a factor 2.39'
    none = R._r5_one(dict(value=None, layout='k d', unavailable_bins=[5]), LOADED['items'])
    for a in none['alpha'].values():
        assert a['one_sided']['words'] == 'unavailable' and a['S_P'] is None


# --- perturbed synthetic runs -------------------------------------------------------------
def _v6(runs):
    return runs['v6__N4096']['arrays']


def test_refused_f1_frequency_is_unavailable_never_substituted():
    runs = synth_runs()
    i2 = IDX[0.05]
    _v6(runs)['refused'][i2] = True
    _v6(runs)['rel_err'][i2] = np.nan
    res = evaluate(runs)
    assert res['checks']['V-C6']['passed']
    assert res['unavailable_f_cps'] == [0.05]
    for rT in RTS:
        for e in res['readings']['R1']['by_r_T'][RT_ID[rT]]:
            if e['harmonic'] == 2:
                assert e['status'] == 'unavailable' and e['V_M'] is None
            else:
                assert rel(e['V_M'], own_vm(G_OF[(e['scheme'], e['harmonic'])],
                                            k5(e['harmonic'] / 40, rT))) <= 1e-13
        assert res['readings']['R4']['by_r_T'][RT_ID[rT]]['model_ratio']['2'] is None
    # R2 does not depend on harmonic 2
    assert res['readings']['R2']['words'] == evaluate()['readings']['R2']['words']


def test_refused_fundamental_makes_r2_unavailable():
    runs = synth_runs()
    i1 = IDX[0.025]
    _v6(runs)['refused'][i1] = True
    _v6(runs)['rel_err'][i1] = np.nan
    res = evaluate(runs)
    r2 = res['readings']['R2']
    assert r2['words'] == 'unavailable'
    assert all(v is None for v in r2['V_M1_vol_pct'].values())
    assert res['readings']['R7']['primary']['V_M1'] is None


def test_refused_band_bin_makes_kbar2_unavailable():
    runs = synth_runs()
    f = float(11 * D)
    _v6(runs)['refused'][IDX[f]] = True
    _v6(runs)['rel_err'][IDX[f]] = np.nan
    res = evaluate(runs)
    case = res['readings']['R5']['by_case']['P5__rT0p5']
    assert case['primary']['Kbar2'] is None and case['primary']['unavailable_bins'] == [11]
    for a in case['primary']['alpha'].values():
        assert a['one_sided']['words'] == 'unavailable'
        assert a['two_sided']['words'] == 'unavailable'
    # the secondary layout reads (k + 1/2) d, so it stays available
    assert case['secondary_pre_ruling']['Kbar2'] is not None


def test_below_judged_band_failure_is_unavailable():
    runs = synth_runs()
    i1 = IDX[0.025]
    _v6(runs)['judged'][i1] = False
    _v6(runs)['rel_err'][i1] = 0.5
    res = evaluate(runs)
    assert res['checks']['V-C6']['passed']
    assert res['checks']['V-C6']['excluded_f_cps'] == [0.025]
    assert 0.025 in res['unavailable_f_cps']
    assert res['readings']['R2']['words'] == 'unavailable'


def test_judged_failure_fails_vc6():
    runs = synth_runs()
    _v6(runs)['rel_err'][IDX[1.0]] = 0.5
    res = evaluate(runs)
    assert not res['checks']['V-C6']['passed']
    assert res['checks']['V-C6']['failed_f_cps'] == [1.0]
    assert not res['passed']


@pytest.mark.parametrize('which', ['backward_error', 'thermal_backward_error'])
def test_vc4_judges_both_backward_errors(which):
    runs = synth_runs()
    runs['ker__P5__rT1__N2048']['arrays'][which][5] = 1e-9
    res = evaluate(runs)
    assert not res['checks']['V-C4']['passed']
    runs = synth_runs()
    runs['ker__P5__rT1__N2048']['arrays'][which][5] = 1e-11
    assert evaluate(runs)['checks']['V-C4']['passed']


def test_vc3_and_vc2():
    runs = synth_runs()
    runs['sys__N2048']['arrays']['rho_A_rel_diff'] = np.array(3e-6)
    res = evaluate(runs)
    assert not res['checks']['V-C3']['passed'] and res['checks']['V-C2']['passed']
    runs = synth_runs()
    runs['sys__N4096']['arrays']['VC2_pass'] = np.array(False)
    assert not evaluate(runs)['checks']['V-C2']['passed']


def test_vc5_relative_to_the_fine_mesh_per_frequency():
    # |a - b| = 0.0199 |a|, = 0.0203 |b|: passes against the 4096-cell value only
    ks = synth_kernels()
    ks['ker__P5__rT0__N2048'] = ks['ker__P5__rT0__N4096'] * 0.9801
    res = evaluate(synth_runs(ks))
    assert res['checks']['V-C5']['passed']
    row = next(r for r in res['checks']['V-C5']['pairs'] if r['pair'][0] == 'ker__P5__rT0__N4096')
    assert abs(row['max_rel'] - 0.0199) <= 1e-12
    # a 50 % error at a small |K_rho| (4 cps, off F2) fails, though 2e-3 of max|K_rho|
    ks = synth_kernels()
    j = IDX[4.0]
    ks['ker__P0__N4096'][j] = 1.0
    ks['ker__P0__N2048'] = ks['ker__P0__N4096'].copy()
    ks['ker__P0__N2048'][j] = 1.5
    assert 0.5 / np.abs(ks['ker__P0__N4096']).max() < 2e-3
    res = evaluate(synth_runs(ks))
    assert not res['checks']['V-C5']['passed']
    # 3 % everywhere fails (tolerance 2e-2)
    ks = synth_kernels()
    ks['ker__P5__rT1__N2048'] = ks['ker__P5__rT1__N4096'] * 1.03
    assert not evaluate(synth_runs(ks))['checks']['V-C5']['passed']


def test_vc7_is_the_modulus_ratio_not_the_complex_ratio():
    """Card H: x = max ||K5|/|K0| - 1| over F2 and r_T. K5 rotated by 0.3 rad against K0 with
    equal modulus: x stays at the in-phase value (< 1e-3); |K5/K0 - 1| would read about 0.3."""
    ks = synth_kernels()
    for r in RTS:
        for n in (4096, 2048):
            ks[f'ker__P5__rT{RT_ID[r]}__N{n}'] = ks[f'ker__P5__rT{RT_ID[r]}__N{n}'] * np.exp(0.3j)
    res = evaluate(synth_runs(ks))
    c = res['checks']['V-C7']
    x = max(abs(abs(k5(float(k * D), r)) / abs(k0(float(k * D))) - 1.0)
            for r in RTS for k in F2_BINS)
    assert rel(c['x'], x) <= 1e-9 and c['x'] < 1e-3
    assert abs(abs(np.exp(0.3j) - 1) - 0.2989) < 1e-4
    assert c['band_readings'].startswith('5 MW') and res['readings']['R5']['powers_MW'] == [5.0]


def test_vc7_reads_f2_only():
    # 10 % at F3 frequencies only (none on F2): x stays small, the band uses 5 MW
    ks = synth_kernels()
    for f in (0.2, 0.3, 3.0, 4.0):
        assert f not in GRID['sets']['F2']
        ks['ker__P5__rT1__N4096'][IDX[f]] *= 1.1
        ks['ker__P5__rT1__N2048'][IDX[f]] *= 1.1
    res = evaluate(synth_runs(ks))
    assert res['checks']['V-C7']['x'] < 1e-3
    assert res['readings']['R5']['powers_MW'] == [5.0]


def test_vc7_large_feedback_share_reports_both_powers():
    ks = synth_kernels()
    f = float(10 * D)
    for n in (4096, 2048):
        ks[f'ker__P5__rT0p5__N{n}'][IDX[f]] *= 1.08
    res = evaluate(synth_runs(ks))
    c = res['checks']['V-C7']
    assert abs(c['x'] - 0.08) <= 1e-3 and c['at_f_cps'] == f and c['at_r_T'] == 0.5
    assert 'depends on unresolved feedback' in c['band_readings']
    for key in ('R5', 'R6'):
        assert res['readings'][key]['powers_MW'] == [0.0, 5.0]
        assert res['readings'][key]['marked'] == 'depends on unresolved feedback'
    case = res['readings']['R5']['by_case']['P0']
    assert rel(case['primary']['Kbar2'], own_kbar2(Kf_of(k0(F)))) <= 1e-13


def test_vc7_moderate_feedback_share_keeps_5_mw():
    # x = 2e-2: below the 5e-2 threshold by a factor 2.5, so the band readings use 5 MW only
    ks = synth_kernels()
    f = float(10 * D)
    for n in (4096, 2048):
        ks[f'ker__P5__rT0p5__N{n}'][IDX[f]] *= 1.02
    res = evaluate(synth_runs(ks))
    assert abs(res['checks']['V-C7']['x'] - 0.02) <= 1e-3
    assert res['checks']['V-C7']['band_readings'].startswith('5 MW')
    assert res['readings']['R5']['powers_MW'] == [5.0] and res['readings']['R5']['marked'] is None


def test_r2_factor_and_pressures():
    b7 = R.reading_b7(DIG, LOADED['cfg'], LOADED['items'])
    for vals in ([0.0154, 0.0133, 0.0117], [0.05, 0.06, 0.07], [0.03, 0.04, 0.025],
                 [0.03, 0.01, 0.01]):
        r1 = dict(by_r_T={RT_ID[r]: [dict(scheme=s, harmonic=1, V_M=v * (0.9 + 0.1 * j))
                                     for j, s in enumerate(SCHEMES)]
                          for r, v in zip(RTS, vals)})
        out = R.reading_r2(r1, b7)
        vm1 = [v * (0.9 + 0.1 * 1.5) for v in vals]
        for r, v in zip(RTS, vm1):
            assert rel(out['V_M1_vol_pct'][RT_ID[r]], v) <= 1e-14
            p = out['pressures_equal_to_models'][RT_ID[r]]
            assert rel(p['P_model_A_psia'], P0 * 0.045 / v) <= 1e-14
            assert rel(p['P_model_B_psia'], P0 * 0.023 / v) <= 1e-14
        want, x = own_bracket_word(vm1)
        assert out['words'] == want
        if x is None:
            assert out['factor'] is None
        else:
            assert rel(out['factor'], x) <= 1e-14
        assert out['P0_psia'] == P0


def test_vc8_sees_a_wrong_sign(monkeypatch):
    from msrnoise import void_noise
    real = void_noise.continuum_csd

    def flipped(*a, **k):
        out = real(*a, **k)
        out['K_aug'] = out['K_aug'].copy()
        out['K_aug'][:, 1:, :] *= -1
        return out
    monkeypatch.setattr(void_noise, 'continuum_csd', flipped)
    res = evaluate()
    assert not res['checks']['V-C8']['passed']
    assert res['checks']['V-C8']['worst'] > 1.9


def test_vc8_tolerance(monkeypatch):
    from msrnoise import void_noise
    real = void_noise.continuum_csd

    def off(*a, **k):
        out = real(*a, **k)
        out['K_aug'] = out['K_aug'] * (1 + 1e-12)
        return out
    monkeypatch.setattr(void_noise, 'continuum_csd', off)
    res = evaluate()
    assert not res['checks']['V-C8']['passed'] and 5e-13 < res['checks']['V-C8']['worst'] < 2e-12


def test_vc8_sees_a_wrong_phase(monkeypatch):
    from msrnoise import void_noise
    real = void_noise.continuum_csd

    def conj(*a, **k):
        out = real(*a, **k)
        out['K_aug'] = np.conj(out['K_aug'])
        return out
    monkeypatch.setattr(void_noise, 'continuum_csd', conj)
    assert not evaluate()['checks']['V-C8']['passed']


def test_vc9_completeness():
    runs = synth_runs()
    runs['ker__P5__rT0__N2048']['meta']['status'] = 'error'
    runs['ker__P5__rT0__N2048']['arrays'] = None
    res = evaluate(runs)
    assert not res['checks']['V-C9']['passed']
    assert res['checks']['V-C9']['error_units'] == ['ker__P5__rT0__N2048']
    runs = synth_runs()
    runs['ker__P5__rT0__N4096']['meta']['status'] = 'error'      # arrays kept
    res = evaluate(runs)
    assert not res['checks']['V-C9']['passed'] and not res['passed']
    assert res['checks']['V-C9']['error_units'] == ['ker__P5__rT0__N4096']
    runs = synth_runs()
    del runs['sys__N2048']
    res = evaluate(runs)
    assert res['checks']['V-C9']['missing_units'] == ['sys__N2048']
    assert not res['checks']['V-C9']['passed'] and not res['checks']['V-C2']['passed']
    assert not evaluate(driver=None)['checks']['V-C9']['passed']
    for key in ('host_label', 'environment', 'blas_kernel', 'commit'):
        drv = synth_driver()
        drv[key] = None
        assert not evaluate(driver=drv)['checks']['V-C9']['passed'], key
    drv = synth_driver()
    drv['commit'] = '9' * 40
    assert not evaluate(driver=drv)['checks']['V-C9']['passed']
    runs = synth_runs()
    runs['ker__P0__N4096']['meta']['commit'] = '8' * 40
    assert not evaluate(runs)['checks']['V-C9']['passed']
    runs = synth_runs()
    runs['ker__P0__N4096']['arrays']['f_hz'] = F * 2
    assert not evaluate(runs)['checks']['V-C9']['passed']


UNAV = dict(status='unavailable', word='unavailable')


@pytest.mark.parametrize('rid,how', [('ker__P5__rT0__N4096', 'missing'),
                                     ('ker__P5__rT0__N4096', 'error'),
                                     ('s3__P5__rT0p5__N4096', 'missing'),
                                     ('s3__P5__rT0p5__N4096', 'error')])
def test_vc9_incomplete_fine_mesh_unit_is_judged_and_recorded(tmp_path, rid, how):
    """Card H: a V-C9 failure exits 1 with summary.json, readings.json and manifest.json
    written; the readings that need the unit are unavailable, never substituted."""
    h5_here = R._p5c()._h5_status(R._p5c().load_config(MODEL['cfg']['model']['config'])['cfg'])
    if h5_here['status'] not in ('match', 'absent', 'unreadable'):
        pytest.skip(f'the ENDF h5 of this host reads {h5_here["status"]}')
    runs = synth_runs()
    if how == 'missing':
        del runs[rid]
    else:
        runs[rid]['meta']['status'] = 'error'
        runs[rid]['arrays'] = None
    base = tmp_path / '00runs'
    _write_runs(base / 'runs', runs, synth_driver())
    out = base / 'summary'
    assert R.main(['summary', '--runs', str(base / 'runs'), '--output-dir', str(out)]) == 1
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'readings.json',
                                                     'summary.json']
    man = json.loads((out / 'manifest.json').read_text())
    for name, sha in man['artifacts'].items():
        assert R._sha256_file(out / name) == sha
    assert man['passed'] is False and man['checks']['V-C9'] is False
    v9 = json.loads((out / 'summary.json').read_text())['checks']['V-C9']
    assert v9['passed'] is False
    assert v9['missing_units'] == ([rid] if how == 'missing' else [])
    assert v9['error_units'] == ([rid] if how == 'error' else [])
    rd = json.loads((out / 'readings.json').read_text())['readings']
    if rid.startswith('ker__'):
        # r_T = 0 is unavailable everywhere; r_T = 0.5 and 1 keep their own values
        for e in rd['R1']['by_r_T']['0']:
            assert e['status'] == 'unavailable' and e['V_M'] is None
        for rT in (0.5, 1.0):
            for e, (s_, f, n, g) in zip(rd['R1']['by_r_T'][RT_ID[rT]], ROWS):
                assert rel(e['V_M'], own_vm(g, k5(f, rT))) <= 1e-13
        assert rd['R2']['V_M1_vol_pct']['0'] is None and rd['R2']['words'] == 'unavailable'
        assert rd['R2']['factor'] is None
        assert rd['R2']['pressures_equal_to_models']['0'] is None
        assert rd['R3']['by_r_T']['0'] == UNAV and rd['R4']['by_r_T']['0'] == UNAV
        assert rd['R5']['by_case']['P5__rT0'] == UNAV and rd['R6']['by_case']['P5__rT0'] == UNAV
        assert 'primary' in rd['R5']['by_case']['P5__rT0p5']
        assert rd['R3']['by_r_T']['0p5'] != UNAV and rd['R4']['by_r_T']['1'] != UNAV
        assert rel(rd['R7']['sensitivities']['s3']['Kbar2'],
                   own_kbar2(lambda f: complex(k5(f, 0.5) * 0.97 * np.exp(0.1j)))) <= 1e-13
    else:
        s3 = rd['R7']['sensitivities']['s3']
        assert (s3['V_M1'], s3['Kbar2'], s3['V_M1_rel_change'], s3['Kbar2_rel_change']) \
            == (None, None, None, None)
        s4 = rd['R7']['sensitivities']['s4']
        assert rel(s4['Kbar2'], own_kbar2(lambda f: complex(k5(f, 0.5) * 1.002))) <= 1e-13
        assert rd['R2']['words'] == evaluate()['readings']['R2']['words']
        for key in ('R1', 'R3', 'R4'):
            assert all(v != UNAV for v in rd[key]['by_r_T'].values())


def _h5_ok_or_skip():
    h5 = R._p5c()._h5_status(R._p5c().load_config(MODEL['cfg']['model']['config'])['cfg'])
    if h5['status'] not in ('match', 'absent', 'unreadable'):
        pytest.skip(f'the ENDF h5 of this host reads {h5["status"]}')


@pytest.mark.parametrize('how', ['missing', 'error'])
def test_v6_missing_makes_every_reading_unavailable(tmp_path, how):
    """Without the V-C6 unit no frequency is known to be available: V-C6 and V-C7 fail, every
    word of R1-R7 is "unavailable" and no reading carries a number; exit 1, record written."""
    _h5_ok_or_skip()
    runs = synth_runs()
    if how == 'missing':
        del runs['v6__N4096']
    else:
        runs['v6__N4096']['meta']['status'] = 'error'
        runs['v6__N4096']['arrays'] = None
    base = tmp_path / '00runs'
    _write_runs(base / 'runs', runs, synth_driver())
    out = base / 'summary'
    assert R.main(['summary', '--runs', str(base / 'runs'), '--output-dir', str(out)]) == 1
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'readings.json',
                                                     'summary.json']
    man = json.loads((out / 'manifest.json').read_text())
    for name, sha in man['artifacts'].items():
        assert R._sha256_file(out / name) == sha
    s = json.loads((out / 'summary.json').read_text())
    c = s['checks']
    assert not c['V-C6']['passed'] and not c['V-C7']['passed'] and c['V-C7']['x'] is None
    if how == 'error':
        assert c['V-C9']['error_units'] == ['v6__N4096']
    else:
        assert c['V-C9']['missing_units'] == ['v6__N4096']
    for k in ('V-C2', 'V-C3', 'V-C4', 'V-C5', 'V-C8'):
        assert c[k]['passed'], k
    assert s['unavailable_f_cps'] == list(F)
    body = json.loads((out / 'readings.json').read_text())
    assert body['words'] and set(body['words'].values()) == {'unavailable'}
    rd = body['readings']
    for rT in RTS:
        assert all(e['V_M'] is None and e['status'] == 'unavailable'
                   for e in rd['R1']['by_r_T'][RT_ID[rT]])
        assert rd['R2']['V_M1_vol_pct'][RT_ID[rT]] is None
        assert all(v is None for v in rd['R4']['by_r_T'][RT_ID[rT]]['model_ratio'].values())
        assert rd['R4']['by_r_T'][RT_ID[rT]]['weighted_mean_pooled'] is None
    assert rd['R2']['words'] == 'unavailable' and rd['R2']['factor'] is None
    for case in rd['R5']['by_case'].values():
        for lay in ('primary', 'secondary_pre_ruling'):
            assert case[lay]['Kbar2'] is None
            assert all(a['S_P'] is None for a in case[lay]['alpha'].values())
    for case in rd['R6']['by_case'].values():
        assert case['model_fall_decades'] is None
        assert all(v is None for v in case['model_shape_at_F3'].values())
        for h in case['fig8'].values():
            assert all(r_['status'] == 'unavailable' for r_ in h['implied_S_P_over_bin_norm'])
    assert rd['R7']['primary'] == dict(V_M1=None, Kbar2=None)
    for o in rd['R7']['sensitivities'].values():
        assert (o['V_M1'], o['Kbar2']) == (None, None)


def test_default_driver_record_falls_back_to_the_chunk_manifest(tmp_path):
    """A gathered copy holds chunk-manifest.json, not chunk-driver.json: summary reads it by
    default; with both present chunk-driver.json is read; with neither V-C9 fails."""
    _h5_ok_or_skip()
    base = tmp_path / '00runs'
    cm = dict(record='farm-chunk-manifest', worker='necluster worker 3', env_h8='49819ede',
              kernel_asked='haswell', kernel_probed='Haswell', sha=COMMIT, tree=TREE,
              gateway_job_id='J', chunk_index=0, chunks=1,
              driver={k: v for k, v in synth_driver().items() if k != 'host_label'})
    _write_runs(base / 'a', synth_runs(), None)
    (base / 'a' / 'chunk-manifest.json').write_text(json.dumps(cm))
    assert R.main(['summary', '--runs', str(base / 'a'), '--output-dir', str(base / 'sa')]) == 0
    s = json.loads((base / 'sa' / 'summary.json').read_text())
    assert s['driver']['source'] == 'chunk-manifest.json'
    assert s['driver']['host_label'] == 'necluster worker 3'
    assert s['driver']['gateway']['env_h8'] == '49819ede' and s['checks']['V-C9']['passed']
    _write_runs(base / 'b', synth_runs(), synth_driver())
    (base / 'b' / 'chunk-manifest.json').write_text(json.dumps(cm))
    assert R.main(['summary', '--runs', str(base / 'b'), '--output-dir', str(base / 'sb')]) == 0
    s = json.loads((base / 'sb' / 'summary.json').read_text())
    assert s['driver']['source'] == 'chunk-driver.json'
    assert s['driver']['host_label'] == 'synthetic host'
    _write_runs(base / 'c', synth_runs(), None)
    assert R.main(['summary', '--runs', str(base / 'c'), '--output-dir', str(base / 'sc')]) == 1
    s = json.loads((base / 'sc' / 'summary.json').read_text())
    assert s['driver'] is None and not s['checks']['V-C9']['passed']


def test_kbar2_of_a_missing_unit():
    got = R.kbar2(FakeRC({}), None, 'k d')
    assert got['value'] is None and got['unavailable_bins'] == list(F2_BINS)
    assert got['weights']['4'] == '7/30' and got['layout'] == 'k d'


def test_vc1_pins():
    runs = synth_runs()
    runs['ker__P0__N4096']['meta']['pins']['printed']['sha256'] = '0' * 64
    res = evaluate(runs)
    assert not res['checks']['V-C1']['passed']
    drv = synth_driver()
    drv['endf_h5'] = dict(status='mismatch')
    assert not evaluate(driver=drv)['checks']['V-C1']['passed']


# ===========================================================================
# RC-T6  _rc_execute with stand-ins for the P5c kernels
# ===========================================================================
@pytest.fixture
def fake_p5c(monkeypatch):
    MC = R._p5c()
    seen = {}
    f = np.array([0.025, 0.5, 1.0, 4.0])

    def fake_ker(mu, mst):
        omega = mst['grids'][mu.run_id][0]
        seen['omega'] = omega
        n = omega.size
        return dict(K_rho=np.ones(n, complex), backward_error=np.full(n, seen['be']),
                    thermal_backward_error=np.full(n, seen['tbe'])), {}

    def fake_v6(mu, mst):
        omega = mst['grids'][mu.run_id][0]
        n = omega.size
        return dict(rel_err=np.array(seen['rel']), refused=np.array(seen['refused']),
                    judged=np.array(seen['judged'])), dict(V6=dict(refusals={}))
    monkeypatch.setattr(MC, 'run_ker', fake_ker)
    monkeypatch.setattr(MC, 'run_v6', fake_v6)
    R._rc_init(dict(systems={}, rho={}, f_hz=list(f)))
    yield seen, f
    R._rc_init({})


def _unit(kind):
    return next(u for u in R.rc_plan(64) if u['kind'] == kind)


def test_execute_omega_is_two_pi_f(fake_p5c):
    seen, f = fake_p5c
    seen.update(be=1e-15, tbe=1e-15)
    res = R._rc_execute(_unit('ker'))
    assert res['status'] == 'ok', res.get('error')
    assert np.array_equal(seen['omega'], 2.0 * math.pi * f)
    assert np.array_equal(res['arrays']['f_hz'], f)
    assert bool(res['arrays']['VC4_pass']) and R._rc_failed(res['arrays']) == []


@pytest.mark.parametrize('be,tbe,ok', [(1e-9, 1e-15, False), (1e-15, 1e-9, False),
                                       (1e-12, 1e-12, True)])
def test_execute_vc4(fake_p5c, be, tbe, ok):
    seen, _ = fake_p5c
    seen.update(be=be, tbe=tbe)
    res = R._rc_execute(_unit('ker'))
    assert res['status'] == 'ok', res.get('error')
    assert bool(res['arrays']['VC4_pass']) is ok
    assert (R._rc_failed(res['arrays']) == []) is ok


def test_execute_v6_masks(fake_p5c):
    seen, _ = fake_p5c
    seen.update(rel=[0.5, 1e-4, np.nan, 0.5], refused=[False, False, True, False],
                judged=[False, True, True, True])
    res = R._rc_execute(_unit('v6'))
    assert res['status'] == 'ok', res.get('error')
    a = res['arrays']
    assert a['unavailable'].tolist() == [True, False, True, False]
    assert a['VC6_excluded'].tolist() == [True, False, False, False]
    assert a['VC6_failed'].tolist() == [False, False, False, True]
    assert not bool(a['VC6_pass'])
    seen.update(rel=[0.5, 1e-4, np.nan, 1e-3])
    a = R._rc_execute(_unit('v6'))['arrays']
    assert bool(a['VC6_pass']) and a['unavailable'].tolist() == [True, False, True, False]


# ===========================================================================
# RC-T7  overlap rule
# ===========================================================================
def _ov(K, words):
    return dict(K_by_unit={'ker__P0__N4096': K}, words=words)


def test_overlap_rule():
    K = np.array([1000.0 + 5j, 1e-3 + 0j, -200j])
    w = {'/R2/words': 'outside by a factor 1.49'}
    assert R.rc_overlap(_ov(K, w), _ov(K * (1 + 1e-12), dict(w)))['passed']
    # per element: 1e-7 at the smallest entry, 1e-13 against max|K|
    K2 = K.copy()
    K2[1] *= 1 + 1e-7
    o = R.rc_overlap(_ov(K, w), _ov(K2, dict(w)))
    assert not o['passed']
    # against max|K|: 1e-8 of the largest entry
    K3 = K.copy()
    K3[0] *= 1 + 1e-8
    assert not R.rc_overlap(_ov(K, w), _ov(K3, dict(w)))['passed']
    # words
    o = R.rc_overlap(_ov(K, w), _ov(K.copy(), {'/R2/words': 'outside by a factor 1.5'}))
    assert not o['passed'] and not o['words_identical']
    o = R.rc_overlap(_ov(K, w), _ov(K.copy(), {}))
    assert not o['passed']
    o = R.rc_overlap(_ov(K, w), dict(K_by_unit={}, words=dict(w)))
    assert not o['passed']


# ===========================================================================
# RC-T8  the CLI
# ===========================================================================
def _write_runs(d: Path, runs, driver):
    d.mkdir(parents=True)
    for rid, r in runs.items():
        u = d / rid
        u.mkdir()
        if r['arrays'] is not None:
            np.savez(u / 'result.npz', **r['arrays'])
        (u / 'manifest.json').write_text(json.dumps(r['meta'], indent=1))
    if driver is not None:
        (d / 'chunk-driver.json').write_text(json.dumps(driver, indent=1))


def test_cli_summary_on_synthetic_runs(tmp_path, capsys):
    base = tmp_path / '00runs'
    runs_dir = base / 'runs'
    _write_runs(runs_dir, synth_runs(), synth_driver())
    out = base / 'summary'
    h5_here = R._p5c()._h5_status(R._p5c().load_config(MODEL['cfg']['model']['config'])['cfg'])
    if h5_here['status'] not in ('match', 'absent', 'unreadable'):
        pytest.skip(f'the ENDF h5 of this host reads {h5_here["status"]}')
    code = R.main(['summary', '--runs', str(runs_dir), '--output-dir', str(out)])
    assert code == 0
    man = json.loads((out / 'manifest.json').read_text())
    for name, sha in man['artifacts'].items():
        assert R._sha256_file(out / name) == sha
    assert man['passed'] is True and man['checks'] == {f'V-C{i}': True for i in range(1, 10)}
    assert man['config']['sha256'] == MODEL['sha256']
    s = json.loads((out / 'summary.json').read_text())
    assert all(c['passed'] for c in s['checks'].values())
    rd = json.loads((out / 'readings.json').read_text())
    want, _ = own_bracket_word([sum(own_vm(g, k5(f, r)) for _, f, n, g in ROWS if n == 1) / 4
                                for r in RTS])
    assert rd['readings']['R2']['words'] == want
    assert set(rd['words'].values()) <= WORDS_FIXED | {
        w for w in rd['words'].values() if w.startswith('outside by a factor ')}
    # an error unit: exit 1 with the records written
    runs = synth_runs()
    runs['ker__P5__rT1__N2048']['meta']['status'] = 'error'
    runs['ker__P5__rT1__N2048']['arrays'] = None
    rd2 = base / 'runs-err'
    _write_runs(rd2, runs, synth_driver())
    out2 = base / 'summary-err'
    assert R.main(['summary', '--runs', str(rd2), '--output-dir', str(out2)]) == 1
    s2 = json.loads((out2 / 'summary.json').read_text())
    assert not s2['checks']['V-C9']['passed'] and (out2 / 'manifest.json').is_file()
    # an existing output directory, one outside 00runs/, a missing run directory: exit 2
    assert R.main(['summary', '--runs', str(runs_dir), '--output-dir', str(out)]) == 2
    nowhere = Path('/') / 'msrnoise-rc-test-no-such-root' / 'out'
    assert not nowhere.parent.exists()
    assert R.main(['summary', '--runs', str(runs_dir), '--output-dir', str(nowhere)]) == 2
    assert R.main(['summary', '--runs', str(base / 'none'),
                   '--output-dir', str(base / 'x')]) == 2


def test_cli_summary_overlap(tmp_path):
    base = tmp_path / '00runs'
    _write_runs(base / 'a', synth_runs(), synth_driver())
    ks = synth_kernels()
    ks['ker__P0__N4096'] = ks['ker__P0__N4096'] * (1 + 1e-7)
    _write_runs(base / 'b', synth_runs(ks), synth_driver())
    code = R.main(['summary', '--runs', str(base / 'a'), '--overlap-runs', str(base / 'b'),
                   '--output-dir', str(base / 's')])
    s = json.loads((base / 's' / 'summary.json').read_text())
    assert s['overlap'] is not None and not s['overlap']['passed']
    assert code == 1
    _write_runs(base / 'c', synth_runs(), synth_driver())
    code = R.main(['summary', '--runs', str(base / 'a'), '--overlap-runs', str(base / 'c'),
                   '--output-dir', str(base / 's2')])
    s = json.loads((base / 's2' / 'summary.json').read_text())
    assert s['overlap']['passed'] and s['overlap']['words_identical']
    assert s['overlap']['failures'] == [] and s['overlap']['overlap_checks_passed'] is True
    assert code == 0 and s['passed'] is True


def _gathered(base: Path, runs, cm_worker='necluster worker 3', driver_extra=None):
    """A gateway chunk directory: units under outputs/, chunk-manifest.json one level up."""
    _write_runs(base / 'outputs', runs, None)
    cm = dict(record='farm-chunk-manifest', worker=cm_worker, env_h8='49819ede',
              kernel_asked='haswell', kernel_probed='Haswell', sha=COMMIT, tree=TREE,
              gateway_job_id='J', chunk_index=0, chunks=1,
              driver={k: v for k, v in dict(synth_driver(), **(driver_extra or {})).items()
                      if k != 'host_label'})
    (base / 'chunk-manifest.json').write_text(json.dumps(cm))
    return base / 'outputs'


def test_cli_summary_gathered_layout_driver_records(tmp_path):
    """Without driver-record flags the chunk-manifest.json one level above a gateway outputs/
    directory is read, for the main runs and for the overlap; the overlap passes, exit 0."""
    _h5_ok_or_skip()
    base = tmp_path / '00runs'
    main_out = _gathered(base / 'main', synth_runs(), 'necluster worker 0')
    ov_out = _gathered(base / 'ov', synth_runs(), 'necluster worker 5')
    code = R.main(['summary', '--runs', str(main_out), '--overlap-runs', str(ov_out),
                   '--output-dir', str(base / 's')])
    s = json.loads((base / 's' / 'summary.json').read_text())
    assert s['driver']['source'] == 'chunk-manifest.json'
    assert s['driver']['host_label'] == 'necluster worker 0'
    assert s['checks']['V-C9']['passed']
    o = s['overlap']
    assert o['overlap_driver'] == dict(host_label='necluster worker 5', blas_kernel='native')
    assert o['overlap_checks_passed'] is True and o['failures'] == [] and o['passed'] is True
    assert code == 0 and s['passed'] is True
    assert 'blas_kernel_asked' not in s['driver']       # records before TASK-20261128-01 P2


def test_cli_summary_copies_blas_kernel_asked(tmp_path):
    """TASK-20261128-01 P2 (D2): a driver record that names ``blas_kernel_asked`` has it
    copied beside ``blas_kernel`` into the summary's driver block and the overlap's."""
    _h5_ok_or_skip()
    base = tmp_path / '00runs'
    main_out = _gathered(base / 'main', synth_runs(), 'necluster worker 0',
                         dict(blas_kernel='Haswell', blas_kernel_asked='native'))
    ov_out = _gathered(base / 'ov', synth_runs(), 'necluster worker 5',
                       dict(blas_kernel='SkylakeX', blas_kernel_asked='skylakex'))
    code = R.main(['summary', '--runs', str(main_out), '--overlap-runs', str(ov_out),
                   '--output-dir', str(base / 's')])
    s = json.loads((base / 's' / 'summary.json').read_text())
    assert code == 0
    assert s['driver']['blas_kernel'] == 'Haswell' and s['driver']['blas_kernel_asked'] == 'native'
    assert s['overlap']['overlap_driver'] == dict(host_label='necluster worker 5',
                                                  blas_kernel='SkylakeX',
                                                  blas_kernel_asked='skylakex')


def test_cli_summary_failing_overlap_rerun_exits_1(tmp_path):
    """Identical K_rho and words, but V-C3 fails on the rerun: the overlap fails, exit 1, the
    three files written, overlap.failures names exactly the failed check."""
    _h5_ok_or_skip()
    base = tmp_path / '00runs'
    _write_runs(base / 'a', synth_runs(), synth_driver())
    runs = synth_runs()
    runs['sys__N4096']['arrays']['rho_A_rel_diff'] = np.array(3e-6)
    _write_runs(base / 'b', runs, synth_driver())
    out = base / 's'
    code = R.main(['summary', '--runs', str(base / 'a'), '--overlap-runs', str(base / 'b'),
                   '--output-dir', str(out)])
    assert code == 1
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'readings.json',
                                                     'summary.json']
    s = json.loads((out / 'summary.json').read_text())
    assert all(c['passed'] for c in s['checks'].values())        # the main run itself passes
    o = s['overlap']
    assert o['words_identical'] and all(r_['max_rel_per_element'] == 0.0 for r_ in o['K_rho'])
    assert o['overlap_checks_passed'] is False and o['passed'] is False
    assert o['failures'] == [dict(overlap_checks_failed=['V-C3'])]
    man = json.loads((out / 'manifest.json').read_text())
    assert man['passed'] is False and man['overlap_passed'] is False
    for name, sha in man['artifacts'].items():
        assert R._sha256_file(out / name) == sha


def test_cli_summary_refuses_bad_config(tmp_path):
    p = _write_cfg(tmp_path, _set('void', 'pressure_psia', 5.0))
    base = tmp_path / '00runs'
    _write_runs(base / 'r', synth_runs(), synth_driver())
    assert R.main(['summary', '--config', str(p), '--runs', str(base / 'r'),
                   '--output-dir', str(base / 'o')]) == 2
    assert not (base / 'o').exists()


@pytest.fixture
def model_env(monkeypatch):
    for name in R.RC_SIX_THREAD_VARS + ('PYTHONDONTWRITEBYTECODE',):
        monkeypatch.setenv(name, os.environ.get(name, '1'))
    monkeypatch.setattr(sys, 'dont_write_bytecode', sys.dont_write_bytecode)


def test_cli_model_refusals(tmp_path, model_env):
    base = tmp_path / '00runs'
    assert R.main(['model', '--cells', '10', '--host-label', 'owl',
                   '--output-dir', str(base / 'a')]) == 2
    assert R.main(['model', '--cells', '16', '--chunk', '13/13', '--host-label', 'owl',
                   '--output-dir', str(base / 'b')]) == 2
    p = _write_cfg(tmp_path, _set('void', 'void_coefficient_per_unit_void_fraction', 0.0018))
    assert R.main(['model', '--config', str(p), '--cells', '16', '--host-label', 'owl',
                   '--output-dir', str(base / 'c')]) == 2
    # shipped inputs whose sha256 differs from the pins (V-C1): refused before any unit
    inp = tmp_path / 'inputs'
    (inp / 'msre_digitized').mkdir(parents=True)
    for fid in R.DIGITIZED_IDS:
        (inp / 'msre_digitized' / f'{fid}.yaml').write_bytes(
            (ROOT / 'configs/void/msre_digitized' / f'{fid}.yaml').read_bytes())
    (inp / 'msre_printed.yaml').write_bytes((ROOT / R.DEFAULT_PRINTED).read_bytes())
    (inp / 'msre_235u.yaml').write_bytes(
        (ROOT / 'configs/feedback/msre_235u.yaml').read_bytes() + b'\n# edited\n')
    assert R.main(['model', '--inputs-dir', str(inp), '--cells', '16', '--host-label', 'owl',
                   '--output-dir', str(base / 'd')]) == 2
    for x in 'abcd':
        assert not (base / x).exists()


SMOKE_CELLS = 16


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    """One 16-cell smoke model run (13 units, about 15 s single-threaded) and its summary."""
    base = tmp_path_factory.mktemp('rc-smoke') / '00runs'
    out = base / 'model'
    env = _clean_env()
    env['NOISEDT_GW_THREADS'] = '1'
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL', 'NOISEDT_GW_PROCS'):
        env.pop(k, None)
    p = subprocess.run([sys.executable, str(SCRIPT), 'model', '--cells', str(SMOKE_CELLS),
                        '--host-label', 'owl', '--procs', '1', '--output-dir', str(out)],
                       env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=900)
    q = subprocess.run([sys.executable, str(SCRIPT), 'summary', '--runs', str(out),
                        '--output-dir', str(base / 'summary')],
                       env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=900)
    return dict(out=out, code=p.returncode, log=p.stdout + p.stderr, sum=base / 'summary',
                sum_code=q.returncode, sum_log=q.stdout + q.stderr)


def _load_unit(d: Path):
    with np.load(d / 'result.npz') as z:
        return {k: z[k] for k in z.files}, json.loads((d / 'manifest.json').read_text())


def test_smoke_run_records(smoke):
    # at 16 cells V-C6 fails by far (worst 0.68 against 2e-2): exit 1, records written
    assert smoke['code'] == 1, smoke['log']
    drv = json.loads((smoke['out'] / 'chunk-driver.json').read_text())
    assert drv['exit_code'] == 1 and drv['smoke'] and drv['mesh_M'] == SMOKE_CELLS
    assert drv['unit_count'] == 13 and drv['chunk'] == '0/1'
    failed = {r['unit']: r['failed'] for r in drv['runs']}
    assert failed.pop('v6__N16') == ['VC6'] and all(v == [] for v in failed.values())
    for u in R.rc_plan(SMOKE_CELLS):
        arrays, meta = _load_unit(smoke['out'] / u['id'])
        assert meta['status'] == 'ok' and meta['pins'] == PINS
        assert sorted(arrays) == meta['npz_keys']


def _own_system(n):
    MC = R._p5c()
    lc = MC.load_config(ROOT / 'configs/feedback/msre_235u.yaml')
    built = MC.build_flowing(lc['cfg'], n)
    return MC, built


def _own_rho(MC, system, frac):
    sa = float(system.group_values('sigma_a')[0])
    d = frac * sa
    k0_, kp, km = (MC.k_fv(system, sa), MC.k_fv(system, sa + d), MC.k_fv(system, sa - d))
    return k0_ * (1.0 / km - 1.0 / kp) / (2.0 * d), kp, km


def test_smoke_rho_at_delta_and_half(smoke):
    MC, built = _own_system(SMOKE_CELLS)
    a, _ = _load_unit(smoke['out'] / f'sys__N{SMOKE_CELLS}')
    rho1, kp1, km1 = _own_rho(MC, built['system'], 1e-4)
    rho2, kp2, km2 = _own_rho(MC, built['system'], 0.5e-4)
    assert rel(float(a['k_plus']), kp1) <= 1e-12 and rel(float(a['k_minus']), km1) <= 1e-12
    assert rel(float(a['k_plus_half']), kp2) <= 1e-12
    assert rel(float(a['k_minus_half']), km2) <= 1e-12
    assert rel(float(a['k_plus_half']), float(a['k_plus'])) > 1e-6     # really delta/2
    assert rel(float(a['rho_A']), rho1) <= 1e-8 and rel(float(a['rho_A_half']), rho2) <= 1e-8
    assert abs(float(a['rho_A_rel_diff']) - abs(float(a['rho_A_half']) / float(a['rho_A']) - 1)) \
        <= 1e-15
    assert float(a['rho_A_rel_diff']) <= 1e-6 and bool(a['VC3_pass'])


def test_smoke_kernel_against_p5c(smoke):
    """K_rho = power/rho_A at omega = 2 pi f, recomputed by the P5c library with an own rho_A."""
    MC, built = _own_system(SMOKE_CELLS)
    rho, _, _ = _own_rho(MC, built['system'], 1e-4)
    a, meta = _load_unit(smoke['out'] / f'ker__P5__rT0p5__N{SMOKE_CELLS}')
    f = a['f_hz']
    assert np.array_equal(f, F)
    assert np.abs(a['K_rho'] * rho / a['power'] - 1).max() <= 1e-8
    assert np.abs(a['K'] / a['power'] - 1).max() > 1e-4      # the detector K is not K_rho
    rid = 'own'
    unit = MC.Unit(rid, 'ker', 'm1', '235U', SMOKE_CELLS, 'M', power_MW=5.0, r_T=0.5,
                   channels='primary', mode='absorption')
    st = dict(systems={('235U', SMOKE_CELLS, None): built},
              rho={('235U', SMOKE_CELLS, None): rho},
              grids={rid: (2.0 * np.pi * f, np.ones(f.size, dtype=bool))})
    mine, _ = MC.run_ker(unit, st)
    err = np.abs(a['K_rho'] - mine['K_rho']) / np.abs(mine['K_rho'])
    assert err.max() <= 1e-8
    # the 0 MW kernel differs from the 5 MW one at F1
    a0, _ = _load_unit(smoke['out'] / f'ker__P0__N{SMOKE_CELLS}')
    i = IDX[0.025]
    assert abs(abs(a0['K_rho'][i]) / abs(a['K_rho'][i]) - 1) > 1e-2


def test_smoke_summary(smoke):
    # 16 cells: V-C5 (0.60) and V-C6 (0.68) fail by far; exit 1 with every record written
    assert smoke['sum_code'] == 1, smoke['sum_log']
    s = json.loads((smoke['sum'] / 'summary.json').read_text())
    c = s['checks']
    assert not c['V-C5']['passed'] and not c['V-C6']['passed']
    assert c['V-C5']['pairs'][0]['max_rel'] > 0.2 and c['V-C6']['worst_judged'] > 0.2
    for k in ('V-C2', 'V-C3', 'V-C4', 'V-C8', 'V-C9'):
        assert c[k]['passed'], k
    assert s['of_record'] is False and s['mesh_M'] == SMOKE_CELLS
    man = json.loads((smoke['sum'] / 'manifest.json').read_text())
    assert man['of_record'] is False and man['passed'] is False
    for name, sha in man['artifacts'].items():
        assert R._sha256_file(smoke['sum'] / name) == sha


# ===========================================================================
# RC-T9  record binding (skips without the gitignored 00runs/ records)
# ===========================================================================
REC_DATE = '2026-11-13'
REC_SUMMARY_SHA = '3b66438f8ceab19d5234092f068520d06c8697a98c64f207285eb40dbee28291'
REC_TREE = 'fb9a7e2660013840533ca5feecb75807cf71ce82'


def _records():
    """(model dir, summary dir) of the run of record, or None; probed at run time."""
    env = os.environ.get('MSRNOISE_RC_RECORD_ROOT')
    starts = [Path(env)] if env else [ROOT, *ROOT.parents]
    roots = []
    for p in starts:
        # the date directory itself, an 00runs/ directory, or a tree that holds 00runs/
        roots += [p, p / 'void' / REC_DATE, p / '00runs' / 'void' / REC_DATE]
    for r in roots:
        m, s = r / 'rc-model-M4096', r / 'rc-summary'
        if readable_dir(m) and readable_file(s / 'manifest.json'):
            return m, s
    if env:
        return 'set'
    return None


@pytest.fixture(scope='module')
def rec():
    r = _records()
    if r == 'set':
        pytest.fail(f'MSRNOISE_RC_RECORD_ROOT={os.environ["MSRNOISE_RC_RECORD_ROOT"]!r} holds no '
                    f'rc-model-M4096/ and rc-summary/ (as the date directory, an 00runs/ '
                    f'directory, or a tree with 00runs/void/{REC_DATE}/); unset it to skip')
    if r is None:
        pytest.skip('the RC run of record (00runs/void/2026-11-13/rc-*) is absent')
    m, s = r
    units = {}
    for d in sorted(p for p in m.iterdir() if p.is_dir()):
        units[d.name] = _load_unit(d)
    return dict(model=m, summary=s, units=units,
                manifest=json.loads((s / 'manifest.json').read_text()),
                summ=json.loads((s / 'summary.json').read_text()),
                readings=json.loads((s / 'readings.json').read_text()))


def test_record_manifest_binding(rec):
    assert R._sha256_file(rec['summary'] / 'manifest.json') == REC_SUMMARY_SHA
    man = rec['manifest']
    for name, sha in man['artifacts'].items():
        assert R._sha256_file(rec['summary'] / name) == sha
    assert man['tree'] == REC_TREE and man['dirty'] is False
    assert man['passed'] and man['of_record'] and man['overlap_passed']
    assert all(man['checks'][f'V-C{i}'] for i in range(1, 10))
    assert man['config']['sha256'] == MODEL_CFG_SHA_RECORD != R._sha256_file(MODEL_CFG)
    assert man['pins'] == PINS_RECORD
    assert {k: v for k, v in PINS_RECORD.items() if k not in ('model_config', 'p5c_script')} == {
        k: v for k, v in PINS.items() if k not in ('model_config', 'p5c_script')}
    for rid, sha in rec['summ']['runs']['unit_manifests'].items():
        assert R._sha256_file(rec['model'] / rid / 'manifest.json') == sha
    assert sorted(rec['units']) == sorted(u['id'] for u in R.rc_plan(4096))
    drv = rec['summ']['driver']
    assert drv['blas_kernel'] == 'Haswell' and drv['gateway']['env_h8'] == '49819ede'
    assert drv['gateway']['kernel_probed'] == 'Haswell'
    assert drv['host_label'].startswith('necluster worker ') and drv['tree'] == REC_TREE
    assert drv['smoke'] is False and rec['summ']['mesh_M'] == 4096
    for rid, (a, meta) in rec['units'].items():
        assert meta['pins'] == PINS_RECORD and meta['tree'] == REC_TREE and meta['status'] == 'ok'


def test_record_grid_is_the_ruled_one(rec):
    g = rec['summ']['grid']['sets']
    assert g['F2'] == [float(k * D) for k in F2_BINS]
    assert g['F2L'] == [float((k + Fraction(1, 2)) * D) for k in F2_BINS]
    for rid, (a, meta) in rec['units'].items():
        if 'f_hz' in a:
            assert np.array_equal(a['f_hz'], F), rid
    p = rec['readings']['readings']['R5']['by_case']['P5__rT0p5']
    assert p['primary']['layout'] == 'k d'
    assert p['secondary_pre_ruling']['layout'] == '(k + 1/2) d'


def _rK(rec, rid):
    return rec['units'][rid][0]['K_rho']


def test_record_checks_recomputed(rec):
    c = rec['summ']['checks']
    for n in (4096, 2048):
        a = rec['units'][f'sys__N{n}'][0]
        r = abs(float(a['rho_A_half']) / float(a['rho_A']) - 1)
        assert r <= 1e-6 and r > 0
        assert rel(float(a['k_plus_half']), float(a['k_plus'])) > 1e-7
    for rid, (a, meta) in rec['units'].items():
        if meta['unit']['kind'] == 'ker':
            assert a['backward_error'].max() <= 1e-10 and a['thermal_backward_error'].max() <= 1e-10
            assert np.abs(a['K_rho'] * a['rho_A'] / a['power'] - 1).max() <= 1e-12
            if meta['unit']['mode'] == 'absorption':
                n = int(meta['unit']['n'])
                assert rel(float(a['rho_A']), float(rec['units'][f'sys__N{n}'][0]['rho_A'])) \
                    <= 1e-15
    worst = 0.0
    for rid in rec['units']:
        if rid.startswith('ker__') and rid.endswith('__N4096'):
            a = np.abs(_rK(rec, rid))
            b = np.abs(_rK(rec, rid.replace('N4096', 'N2048')))
            worst = max(worst, float((np.abs(a - b) / a).max()))
    assert worst <= 2e-2
    assert abs(max(p['max_rel'] for p in c['V-C5']['pairs']) - worst) <= 1e-15
    k0r = np.abs(_rK(rec, 'ker__P0__N4096'))
    x = max(abs(np.abs(_rK(rec, f'ker__P5__rT{RT_ID[r]}__N4096'))[IDX[float(k * D)]]
                / k0r[IDX[float(k * D)]] - 1) for r in RTS for k in F2_BINS)
    assert abs(c['V-C7']['x'] - x) <= 1e-15 and x <= 5e-2
    assert abs(x - 6.849693e-3) <= 1e-9          # the card's modulus-ratio measure
    v6 = rec['units']['v6__N4096'][0]
    judged = 2 * np.pi * F >= 1e-2
    assert np.array_equal(v6['judged'], judged)
    assert not v6['refused'].any() and (v6['rel_err'] <= 2e-2).all()
    assert rec['summ']['unavailable_f_cps'] == []
    assert c['V-C8']['worst'] <= 1e-14


def test_record_readings_recomputed(rec):
    R_ = rec['readings']['readings']
    vm1 = {}
    for r in RTS:
        K = _rK(rec, f'ker__P5__rT{RT_ID[r]}__N4096')
        ents = R_['R1']['by_r_T'][RT_ID[r]]
        for e, (scheme, f, n, g) in zip(ents, ROWS):
            assert (e['scheme'], e['harmonic']) == (scheme, n)
            assert rel(e['V_M'], own_vm(g, K[IDX[f]])) <= 1e-12
        vm1[r] = sum(own_vm(g, K[IDX[f]]) for _, f, n, g in ROWS if n == 1) / 4
        assert rel(R_['R2']['V_M1_vol_pct'][RT_ID[r]], vm1[r]) <= 1e-12
        case = R_['R5']['by_case'][f'P5__rT{RT_ID[r]}']
        for key, layout in (('primary', 'k d'), ('secondary_pre_ruling', '(k + 1/2) d')):
            kb = own_kbar2(Kf_of(K), layout)
            assert rel(case[key]['Kbar2'], kb) <= 1e-12
            for atxt, alpha in ALPHA.items():
                sp = own_sp(alpha, kb)
                a = case[key]['alpha'][atxt]
                for side, fac in (('one_sided', 1.5), ('two_sided', 3.0)):
                    assert rel(a[side]['rms_psi'], math.sqrt(fac * sp)) <= 1e-12
                    assert a[side]['words'] == own_pressure_word(math.sqrt(fac * sp))[0]
        o = R_['R4']['by_r_T'][RT_ID[r]]
        for n in range(2, 7):
            assert rel(o['model_ratio'][str(n)], abs(K[IDX[n / 40]]) / abs(K[IDX[0.025]])) <= 1e-12
        sh = R_['R6']['by_case'][f'P5__rT{RT_ID[r]}']['model_shape_at_F3']
        for t, v in sh.items():
            assert rel(v, abs(K[IDX[float(Fraction(t))]]) ** 2 / abs(K[IDX[1.0]]) ** 2) <= 1e-12
    want, x = own_bracket_word([vm1[r] for r in RTS])
    assert R_['R2']['words'] == want == 'outside by a factor 1.49'
    assert [f'{vm1[r]:.3g}' for r in RTS] == ['0.0154', '0.0133', '0.0117']
    assert rel(R_['R2']['factor'], 0.023 / vm1[0.0]) <= 1e-12
    p = R_['R5']['by_case']['P5__rT0p5']['primary']['alpha']
    assert p['1.17 x 10^-6']['one_sided']['words'] == 'outside by a factor 1.24'
    assert p['4.34 x 10^-6']['one_sided']['words'] == 'outside by a factor 2.39'
    assert R_['R5']['powers_MW'] == [5.0] and R_['R5']['marked'] is None
    assert R_['R6']['norm_bin'] == 9 and R_['R6']['fall_bins'] == [2, 9]
    for w in rec['readings']['words'].values():
        assert w in WORDS_FIXED or (w.startswith('outside by a factor ')
                                    and f'{float(w.split()[-1]):.3g}' == w.split()[-1])


def test_record_summary_rerun_reproduces_the_readings(rec, tmp_path):
    """summary of the current tree on the stored units gives the stored readings."""
    out = tmp_path / '00runs' / 'rerun'
    code = R.main(['summary', '--runs', str(rec['model']), '--output-dir', str(out)])
    s = json.loads((out / 'summary.json').read_text())
    assert s['driver']['source'] == 'chunk-manifest.json'      # the default of a gathered run
    assert s['driver']['source_sha256'] == rec['summ']['driver']['source_sha256']
    for k in ('V-C2', 'V-C3', 'V-C4', 'V-C5', 'V-C6', 'V-C7', 'V-C8', 'V-C9'):
        assert s['checks'][k]['passed'], k
    # V-C7 recomputed by the current tree against the own modulus-ratio measure of the record
    k0r = np.abs(_rK(rec, 'ker__P0__N4096'))
    best = max((abs(np.abs(_rK(rec, f'ker__P5__rT{RT_ID[r]}__N4096'))[IDX[float(k * D)]]
                    / k0r[IDX[float(k * D)]] - 1), float(k * D), r)
               for r in RTS for k in F2_BINS)
    c7 = s['checks']['V-C7']
    assert abs(c7['x'] - best[0]) <= 1e-15 and (c7['at_f_cps'], c7['at_r_T']) == best[1:]
    assert abs(c7['x'] - 6.849693e-3) <= 1e-9 and best[1:] == (0.46875, 0.0)
    # V-C1 (pins against the tree files) fails by construction since the 2026-11-14 re-pin: the
    # 13 units carry the model-config and compare-script pins of the tree they ran on. Nothing
    # else is in its failures (the current config is the current script's), and the exit is 1.
    c1 = s['checks']['V-C1']
    assert not c1['passed'] and code == 1
    assert sorted(c1['failures']) == sorted(
        f'unit {u["id"]}: pins differ from the tree files' for u in R.rc_plan(4096))
    assert len(c1['failures']) == 13
    new = json.loads((out / 'readings.json').read_text())
    assert new['words'] == rec['readings']['words']

    def walk(a, b, path=''):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                walk(a[k], b[k], f'{path}/{k}')
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f'{path}[{i}]')
        elif isinstance(a, float) and isinstance(b, float):
            assert a == b or abs(a - b) <= 1e-12 * max(abs(a), abs(b)), path
        else:
            assert a == b, path
    walk(new['readings'], rec['readings']['readings'])


def test_failed_probe_driver_record_fails_vc9():
    """TASK-20261128-01 P2: blas_kernel null (probe failed, reason recorded) fails V-C9."""
    drv = synth_driver()
    drv.update(blas_kernel='Haswell', blas_kernel_asked='native')
    assert evaluate(driver=drv)['checks']['V-C9']['passed']
    drv.update(blas_kernel=None, blas_kernel_reason='the probe failed')
    assert not evaluate(driver=drv)['checks']['V-C9']['passed']
