"""TASK-20261025-07 phase RD (level d): the closed loop of
``scripts/msre_void_replication.py closed-loop`` and ``closed-loop-summary`` (card, addendum of
2026-11-12, section I).

Independence: every reference below is the test author's own computation from the card. The
pressure record is the band-limited sawtooth p(t) = -(a/pi) sum_{n=1}^{127} sin(2 pi n f0 t)/n,
which is Re[c_n e^(i omega_n t)] with c_n = i a/(pi n); here it is built through the inverse
FFT (X[128 n] = N c_n/2, the flux X[128 n] = N G_P(omega_n) c_n/2), a route other than the
script's sum of sines. Harmonic n has power |c_n|^2/2 = a^2/(2 pi^2 n^2). The background is the
law of ``synthesis.synthesize_csd`` (NRH 45) written out for a diagonal CSD: on the band bins
26..15360 (exact: f_j = j/5120 Hz in [0.005, 3]), X_j = sqrt(N fs/2) diag(sqrt(S_n), sqrt(S_b))
xi_j, xi complex normal from PCG64(SeedSequence(entropy, spawn_key=(r, k))), k = 0 the test
record's background, k = 1 the no-test record. E1 is the line power 2|X_k|^2/N^2 of the flux in
the test record minus that of the no-test record over the test record's pressure line power, E2
the ratio of segment-averaged Y_N conj(Y_P) to |Y_P|^2 over own periodic-Hann segments (2048
samples, hop 1024, 31 segments), E3 X_N/X_P, all at the harmonic bins. G_P = (a_V alpha0/P0)
K_rho with a_V = 0.18, P0 = 19.696 psia, alpha0 = 4.5e-4; Eq. (57) gives V = |G_e|/|G_P(VF_ref)|
VF_ref, VF_ref = 6.4e-4. The D2 bound is the Sidak t quantile (m = 5, df 63).

- RD-T1  config loader: the committed config, unknown/missing keys, every card setting.
- RD-T2  the grid (f0/fs = 1/256), the 130-unit plan, the studies' seeds, chunks.
- RD-T3  seed spawning (test (r, 0), no-test (r, 1)); the seed record.
- RD-T4  the sawtooth and the flux against the inverse-FFT route (1e-14; a float phase misses).
- RD-T5  the background against the own cholesky law (bitwise class); S_b of the card.
- RD-T6  E1-E3, the coherence, the line powers on synthetic records against own code.
- RD-T7  units (``_rd_execute``): d1 without background, replicates against own records.
- RD-T8  G_P at 16 cells against an own P5c call (5 MW, r_T 0.5, absorption, alpha0).
- RD-T9  rd_evaluate on synthetic runs: completeness, rc_identity, D1, D2 (own t, decisions far
         from the bound), D3 against own values, the Table 5 spread from the independent
         transcription.
- RD-T10 the overlap rule (per element; t absolute).
- RD-T11 the CLI: closed-loop-summary on synthetic runs (exit 0/1/2), closed-loop refusals and a
         16-cell chunk smoke run against own records.
- RD-T12 record binding (skips without 00runs/): pins, spawn keys, own recomputation of
         rc_identity, D1, D2, D3, two replicates resynthesized, the summary rerun.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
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
CL_CFG = ROOT / 'configs' / 'void' / 'msre_void_closed_loop.yaml'
P5C_CFG = ROOT / 'configs' / 'feedback' / 'msre_235u.yaml'
P5C_SCRIPT = ROOT / 'scripts' / 'msre_feedback_compare.py'
PRINTED = ROOT / 'configs' / 'void' / 'msre_printed.yaml'
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'msre_void_printed_independent.yaml'

_spec = importlib.util.spec_from_file_location('msre_void_replication_rd_under_test', SCRIPT)
R = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = R
_spec.loader.exec_module(R)

# --- the card's settings (section I), written here independently ---------------------------
FS = Fraction(32, 5)                # 6.4 Hz
N = 2 ** 15
F0 = Fraction(1, 40)                # 0.025 cps
A = 0.3                             # psi
NH = 127
HN = (1, 2, 3, 4, 5, 6)
S_N = 1.0e-6                        # psi^2/Hz
BW = 0.0125                         # cps
A_V = 0.18
P0 = 19.696
ALPHA0 = 4.5e-4
VF_REF = 6.4e-4
SIDAK = 2.648467
NREP = 64
STUDIES = ((10.0, 2026111201), (1.0, 2026111203))
SNR_ID = {10.0: '10', 1.0: '1'}
NPERSEG = 2048
BAND_BINS = np.arange(26, 15361)    # j/5120 Hz in [0.005, 3.0]
SB10 = 6.315e-7                     # an S_b below S_n, as at SNR 10 (eigh orders the columns)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PINS = dict(closed_loop_config=dict(path='configs/void/msre_void_closed_loop.yaml',
                                    sha256=_sha(CL_CFG)),
            p5c_config=dict(path='configs/feedback/msre_235u.yaml', sha256=_sha(P5C_CFG)),
            p5c_script=dict(path='scripts/msre_feedback_compare.py', sha256=_sha(P5C_SCRIPT)))
CL_CFG_SHA_RECORD = '6ec14148642c869bf831720325be36055fe7cc0c29c688e9cb6d41a2fd02e06f'
COMPARE_SHA_RECORD = 'e704347063863ac4c5a7903d68f8ae3e77fd727675e839c929375ba55ad82aa9'
#: the pins the RD record ran on (before the 2026-11-14 tree_identity re-pin, GROK-20261114-04)
PINS_RECORD = copy.deepcopy(PINS)
PINS_RECORD['closed_loop_config']['sha256'] = CL_CFG_SHA_RECORD
PINS_RECORD['p5c_script']['sha256'] = COMPARE_SHA_RECORD
CL = R.load_closed_loop(CL_CFG)
LOADED = R.load_printed(R.DEFAULT_PRINTED)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def rel(a, b):
    return abs(a - b) / abs(b)


def maxrel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def line_power(n):
    return A ** 2 / (2.0 * math.pi ** 2 * n ** 2)


def own_signal(G):
    """(2, N): the sawtooth and the flux through the inverse FFT."""
    G = np.asarray(G, dtype=complex)
    X = np.zeros((2, N // 2 + 1), dtype=complex)
    for n in range(1, NH + 1):
        c = 1j * A / (math.pi * n)
        X[0, 128 * n] = N * c / 2.0
        X[1, 128 * n] = N * G[n - 1] * c / 2.0
    return np.fft.irfft(X, n=N, axis=-1)


def own_ss(entropy, r, k):
    return np.random.SeedSequence(entropy, spawn_key=(r, k))


def own_background(S_b, ss):
    rng = np.random.Generator(np.random.PCG64(ss))
    z = rng.standard_normal((BAND_BINS.size, 2, 2))
    xi = (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.0)
    scale = np.sqrt(N * float(FS) / 2.0)
    X = np.zeros((2, N // 2 + 1), dtype=complex)
    X[0, BAND_BINS] = scale * (math.sqrt(S_N) * xi[:, 0])
    X[1, BAND_BINS] = scale * (math.sqrt(S_b) * xi[:, 1])
    return np.fft.irfft(X, n=N, axis=-1)


def own_sb(G1, snr):
    return abs(G1) ** 2 * A ** 2 / (2.0 * math.pi ** 2) / (snr * BW)


def own_welch(x):
    """Segment averages of Y_i conj(Y_j) (periodic Hann, hop M/2), density scaled, one-sided."""
    M = NPERSEG
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(M) / M)
    starts = range(0, N - M + 1, M // 2)
    Y = np.stack([np.fft.rfft(x[:, s:s + M] * w, axis=-1) for s in starts])   # (K, 2, M/2+1)
    S = np.einsum('kif,kjf->fij', Y, Y.conj()) / len(starts)
    S = S * 2.0 / (float(FS) * np.sum(w ** 2))
    return S, len(starts)


def own_estimates(test, notest):
    hn = np.asarray(HN)
    kf, kw = 128 * hn, 8 * hn
    X = np.fft.rfft(test, axis=-1)
    Xn = np.fft.rfft(notest, axis=-1)
    lp = 2.0 * np.abs(X[0, kf]) ** 2 / N ** 2
    lt = 2.0 * np.abs(X[1, kf]) ** 2 / N ** 2
    ln = 2.0 * np.abs(Xn[1, kf]) ** 2 / N ** 2
    S, _ = own_welch(test)
    S = S[kw]
    return dict(L_P=lp, L_N_test=lt, L_N_notest=ln, delta_N=lt - ln, E1=(lt - ln) / lp,
                E3=X[1, kf] / X[0, kf], E2=S[:, 1, 0] / S[:, 0, 0],
                coherence=np.abs(S[:, 1, 0]) ** 2 / (S[:, 0, 0].real * S[:, 1, 1].real),
                S_PP=S[:, 0, 0].real, S_NN=S[:, 1, 1].real, S_NP=S[:, 1, 0],
                X_P=X[0, kf], X_N=X[1, kf], k_fft=kf, k_welch=kw, harmonics=hn,
                f_welch_hz=hn / 40.0)


def own_t(d):
    d = np.asarray(d, dtype=float)
    return d.mean() / (d.std(ddof=1) / math.sqrt(d.size))


def synth_K(seed=11):
    rng = np.random.default_rng(seed)
    mag = rng.uniform(500.0, 1500.0, NH)
    ph = rng.uniform(-np.pi, -0.2, NH)
    return mag * np.exp(1j * ph)


def g_true_of(K):
    return (A_V * ALPHA0 / P0) * np.asarray(K)


# ===========================================================================
# RD-T1  the config loader
# ===========================================================================
def test_committed_config_is_the_cards():
    cfg = yaml.safe_load(CL_CFG.read_text())
    assert cfg['format'] == 'msrnoise-msre-void-closed-loop/1'
    m, v, r, b = cfg['model'], cfg['void'], cfg['records'], cfg['background']
    assert m['config'] == 'configs/feedback/msre_235u.yaml'
    assert m['script'] == 'scripts/msre_feedback_compare.py'
    assert (m['mesh_cells'], m['power_MW'], m['r_T'], m['input']) == (4096, 5.0, 0.5,
                                                                       'absorption')
    assert m['config_sha256'] == _sha(P5C_CFG) and m['script_sha256'] == _sha(P5C_SCRIPT)
    assert cfg['printed'] == dict(path='configs/void/msre_printed.yaml', sha256=_sha(PRINTED))
    assert cfg['rc_record']['unit_directory'] == \
        '00runs/void/2026-11-13/rc-model-M4096/ker__P5__rT0p5__N4096'
    assert v['model'] == 'M-C1' and v['void_coefficient_per_unit_void_fraction'] == A_V
    assert v['pressure_psia'] == P0 and v['truth_void_fraction'] == ALPHA0
    assert v['vf_ref_item'] == 'tm2318_p40_vf_ref'
    assert Fraction(r['fs_hz']).limit_denominator(100) == FS and r['fs_hz'] == 6.4
    assert r['n_samples'] == N and r['sawtooth_amplitude_psi'] == A
    assert Fraction(r['f0_cps']) == F0 and r['n_harmonics'] == NH
    assert b['factor'] == 'cholesky' and b['band_hz'] == [0.005, 3.0]
    assert b['pressure_psd_psi2_per_hz'] == S_N and b['snr_bandwidth_cps'] == BW
    assert cfg['replicates'] == dict(count=NREP, studies=[dict(snr=s, seed=e) for s, e in STUDIES])
    assert cfg['estimators'] == dict(harmonics=list(HN), fft_bin_per_harmonic=128,
                                     welch_nperseg=NPERSEG, welch_bin_per_harmonic=8)
    c = cfg['criteria']
    assert (c['d1_power_rtol'], c['d1_estimate_rtol'], c['d1_void_rtol']) == (1e-12, 1e-10, 1e-10)
    assert (c['d2_snr'], c['d2_harmonic'], c['d2_sidak_bound']) == (10.0, 1, SIDAK)
    assert cfg['overlap'] == dict(estimate_rtol=1e-9, t_atol=1e-6)
    assert CL['sha256'] == _sha(CL_CFG)


def test_sidak_bound_is_the_t_quantile():
    from scipy import stats
    q = stats.t.ppf(1.0 - (1.0 - 0.95 ** (1.0 / 5.0)) / 2.0, 63)
    assert abs(q - SIDAK) <= 5e-7
    assert R.D2_SIDAK == SIDAK


def _write_cfg(tmp_path, edit):
    cfg = yaml.safe_load(CL_CFG.read_text())
    edit(cfg)
    p = tmp_path / 'closed_loop.yaml'
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def _set(sec, key, val):
    def f(cfg):
        cfg[sec][key] = val
    return f


REFUSALS = {
    'format': lambda c: c.update(format='msrnoise-msre-void-closed-loop/2'),
    'unknown top key': lambda c: c.update(extra=1),
    'missing top key': lambda c: c.pop('background'),
    'unknown records key': _set('records', 'window', 'hann'),
    'missing estimators key': lambda c: c['estimators'].pop('welch_nperseg'),
    'empty note': lambda c: c.update(note=''),
    'empty snr note': _set('background', 'snr_note', ' '),
    'P5c config 233U': _set('model', 'config', 'configs/feedback/msre_233u.yaml'),
    'mesh 2048 (M23)': _set('model', 'mesh_cells', 2048),
    'power 0 MW (M23)': _set('model', 'power_MW', 0.0),
    'r_T 0 (M23)': _set('model', 'r_T', 0.0),
    'fission input (M23)': _set('model', 'input', 'fission'),
    'RC unit other': _set('rc_record', 'unit_directory',
                          '00runs/void/2026-11-13/rc-model-M4096/ker__P5__rT0__N4096'),
    'bad sha': _set('rc_record', 'result_sha256', 'abc'),
    'printed path': _set('printed', 'path', 'configs/void/other.yaml'),
    'void model': _set('void', 'model', 'M-C2'),
    'a_V percent': _set('void', 'void_coefficient_per_unit_void_fraction', 0.0018),
    'P0 gauge': _set('void', 'pressure_psia', 5.0),
    'truth inverted (M6)': _set('void', 'truth_void_fraction', 6.4e-4),
    'VF_ref item': _set('void', 'vf_ref_item', 'tm2318_p31_ppsd_calculated'),
    'fs': _set('records', 'fs_hz', 6.0),
    'N float': _set('records', 'n_samples', 32768.0),
    'N 2^14': _set('records', 'n_samples', 2 ** 14),
    'a': _set('records', 'sawtooth_amplitude_psi', 0.15),
    'f0 float': _set('records', 'f0_cps', 0.025),
    'n_max 128 (M15)': _set('records', 'n_harmonics', 128),
    'n_max 126 (M15)': _set('records', 'n_harmonics', 126),
    'eigh (M9)': _set('background', 'factor', 'eigh'),
    'band': _set('background', 'band_hz', [0.005, 3.1]),
    'S_n': _set('background', 'pressure_psd_psi2_per_hz', 1.0e-5),
    'bandwidth dropped (M16)': _set('background', 'snr_bandwidth_cps', 1.0),
    'bandwidth doubled (M16)': _set('background', 'snr_bandwidth_cps', 0.025),
    'R 65 (M29)': _set('replicates', 'count', 65),
    'SNR 1 seed 01 (M17)': _set('replicates', 'studies', [dict(snr=10.0, seed=2026111201),
                                                          dict(snr=1.0, seed=2026111201)]),
    'harmonics from 0 (M12)': _set('estimators', 'harmonics', [0, 1, 2, 3, 4, 5]),
    'fft bin 129': _set('estimators', 'fft_bin_per_harmonic', 129),
    'nperseg 4096 (M28)': _set('estimators', 'welch_nperseg', 4096),
    'welch bin 9 (M3)': _set('estimators', 'welch_bin_per_harmonic', 9),
    'd1 power rtol': _set('criteria', 'd1_power_rtol', 1e-11),
    'd2 bound': _set('criteria', 'd2_sidak_bound', 2.0),
    'd2 snr bool': _set('criteria', 'd2_snr', True),
    'd2 harmonic 2': _set('criteria', 'd2_harmonic', 2),
    'identity rtol': _set('criteria', 'rc_identity_rtol', 1e-6),
    'overlap rtol': _set('overlap', 'estimate_rtol', 1e-6),
    't atol': _set('overlap', 't_atol', 1e-3),
}


@pytest.mark.parametrize('name', sorted(REFUSALS))
def test_loader_refuses(tmp_path, name):
    p = _write_cfg(tmp_path, REFUSALS[name])
    with pytest.raises(R.UsageError):
        R.load_closed_loop(p)


def test_loader_accepts_an_unedited_copy(tmp_path):
    p = _write_cfg(tmp_path, lambda c: None)
    cl = R.load_closed_loop(p)
    assert cl['cfg']['records']['n_samples'] == N and cl['sha256'] == _sha(p)


def test_loader_refuses_unreadable(tmp_path):
    p = tmp_path / 'bad.yaml'
    p.write_text('format: [unclosed\n')
    with pytest.raises(R.UsageError):
        R.load_closed_loop(p)


# ===========================================================================
# RD-T2  grid, plan, seeds of the studies, chunks
# ===========================================================================
def test_grid():
    g = R.rd_grid()
    assert (g['div'], g['k_fft'], g['k_welch']) == (256, 128, 8)
    assert FS / F0 == 256 and N / (FS / F0) == 128 and NPERSEG / (FS / F0) == 8
    assert g['n'] == list(range(1, NH + 1))
    assert g['f_hz'] == [n / 40.0 for n in range(1, NH + 1)]
    assert np.max(np.abs(np.asarray(g['omega']) / (2 * np.pi * np.arange(1, NH + 1) / 40) - 1)) \
        <= 2.3e-16
    assert 128 * NH < N // 2


def test_plan():
    units = R.rd_plan()
    assert len(units) == 130
    assert units[0] == dict(id='gp', kind='gp') and units[1] == dict(id='d1', kind='d1')
    reps = units[2:]
    for i, (snr, seed) in enumerate(STUDIES):
        block = reps[i * NREP:(i + 1) * NREP]
        assert [u['r'] for u in block] == list(range(NREP))
        assert all(u['kind'] == 'rep' and u['snr'] == snr and u['seed'] == seed for u in block)
        assert [u['id'] for u in block] == [f'snr{SNR_ID[snr]}__r{r:02d}' for r in range(NREP)]


@pytest.mark.parametrize('n', [1, 2, 3, 7, 43, 130])
def test_chunks_cover_the_plan(n):
    units = R.rd_plan()
    got = []
    sizes = []
    for i in range(n):
        part, ci, cn = R.chunk_units(units, f'{i}/{n}')
        assert (ci, cn) == (i, n)
        got += part
        sizes.append(len(part))
    assert got == units and max(sizes) - min(sizes) <= 1


# ===========================================================================
# RD-T3  seed spawning
# ===========================================================================
@pytest.mark.parametrize('seed,r', [(2026111201, 0), (2026111201, 63), (2026111203, 5)])
def test_seeds_are_spawned_per_card(seed, r):
    st, sn = R.rd_seeds(seed, r)
    assert tuple(st.spawn_key) == (r, 0) and tuple(sn.spawn_key) == (r, 1)
    assert st.entropy == seed and sn.entropy == seed
    for got, k in ((st, 0), (sn, 1)):
        a = np.random.Generator(np.random.PCG64(got)).standard_normal(4)
        b = np.random.Generator(np.random.PCG64(own_ss(seed, r, k))).standard_normal(4)
        assert np.array_equal(a, b)
    # the two records are independent streams
    a = np.random.Generator(np.random.PCG64(st)).standard_normal(4)
    b = np.random.Generator(np.random.PCG64(sn)).standard_normal(4)
    assert not np.array_equal(a, b)


def test_seed_record():
    u = dict(id='snr1__r07', kind='rep', snr=1.0, seed=2026111203, r=7)
    s = R._rd_seed_record(u)
    assert s['entropy'] == 2026111203 and s['replicate'] == 7
    assert s['test_spawn_key'] == [7, 0] and s['notest_spawn_key'] == [7, 1]
    assert R._rd_seed_record(dict(id='gp', kind='gp')) is None
    assert R._rd_seed_record(dict(id='d1', kind='d1')) is None


# ===========================================================================
# RD-T4  the noise-free records
# ===========================================================================
def test_signal_against_inverse_fft():
    G = g_true_of(synth_K())
    s = R.rd_signal(G)
    o = own_signal(G)
    assert s.shape == (2, N)
    # the exact route sits at 2e-16; a float phase 2 pi n f0 t misses by ~3e-13 (M14)
    assert np.abs(s - o).max() <= 1e-14
    # harmonic powers and transfer by the FFT of the script's record
    X = np.fft.rfft(s, axis=-1)
    for n in (1, 2, 6, 127):
        assert rel(2 * abs(X[0, 128 * n]) ** 2 / N ** 2, line_power(n)) <= 1e-12
        assert rel(X[1, 128 * n] / X[0, 128 * n], G[n - 1]) <= 1e-12
    # mean 0, periodic in 256 samples
    assert abs(s[0].mean()) <= 1e-15
    assert np.abs(s[0, :256] - s[0, 256:512]).max() <= 1e-14
    # outside the harmonic bins nothing
    mask = np.ones(N // 2 + 1, bool)
    mask[128 * np.arange(1, NH + 1)] = False
    assert np.abs(X[:, mask]).max() <= 1e-10 * np.abs(X).max()


SAW_TOL = {64: 1e-3, 128: 1e-12, 192: 1e-3}     # band-limit error 3.7e-4 at the quarter points


def test_signal_pressure_sign_and_amplitude():
    """p(t) = -(a/pi) sum sin(omega_n t)/n is the rising sawtooth -a/2 + a t/T inside a
    period (sum sin(x n)/n = (pi - x)/2 on (0, 2 pi)), band-limited at n = 127."""
    s = R.rd_signal(np.zeros(NH, complex))
    for j in (64, 128, 192):
        ideal = -A / 2 + A * j / 256
        assert abs(s[0, j] - ideal) <= SAW_TOL[j]
    assert np.abs(s[1]).max() == 0.0


def test_signal_refuses_wrong_length():
    with pytest.raises(ValueError):
        R.rd_signal(np.ones(NH - 1, complex))


# ===========================================================================
# RD-T5  background and S_b
# ===========================================================================
@pytest.mark.parametrize('S_b', [SB10, 6.315e-6])
def test_background_is_the_cholesky_law(S_b):
    ss = own_ss(2026111201, 3, 0)
    x, rec = R.rd_background(S_b, own_ss(2026111201, 3, 0))
    o = own_background(S_b, ss)
    assert x.shape == (2, N)
    assert np.abs(x - o).max() <= 1e-13 * np.abs(o).max()
    assert rec['factor'] == 'cholesky'
    assert list(rec['bins']) == list(BAND_BINS)
    assert rec['seed_record']['spawn_key'] == [3, 0]
    # pressure channel S_n, flux S_b: the per-bin power of the record
    X = np.fft.rfft(x, axis=-1)[:, BAND_BINS]
    p = np.mean(np.abs(X) ** 2, axis=-1) * 2.0 / (N * float(FS))
    assert abs(p[0] / S_N - 1) < 0.05 and abs(p[1] / S_b - 1) < 0.05


def test_flux_background_formula():
    G1 = 0.0032584 - 0.0025876j
    for snr in (10.0, 1.0, 3.0):
        assert rel(R.rd_flux_background(G1, snr), own_sb(G1, snr)) <= 1e-15
    assert rel(own_sb(G1, 10.0), 6.315e-7) <= 1e-3


# ===========================================================================
# RD-T6  the estimators
# ===========================================================================
def _noisy(G, seed=5):
    rng = np.random.default_rng(seed)
    test = own_signal(G) + np.stack([0.01 * rng.standard_normal(N),
                                     2e-3 * rng.standard_normal(N)])
    notest = np.stack([0.01 * rng.standard_normal(N), 2e-3 * rng.standard_normal(N)])
    return test, notest


ESTIMATE_KEYS = ('L_P', 'L_N_test', 'L_N_notest', 'delta_N', 'E1', 'E2', 'E3', 'coherence',
                 'S_PP', 'S_NN', 'S_NP', 'X_P', 'X_N')


def test_estimators_against_own_code():
    G = g_true_of(synth_K())
    test, notest = _noisy(G)
    got = R.rd_estimates(test, notest)
    own = own_estimates(test, notest)
    for k in ESTIMATE_KEYS:
        assert maxrel(got[k], own[k]) <= 1e-11, k
    for k in ('k_fft', 'k_welch', 'harmonics'):
        assert np.array_equal(got[k], own[k]), k
    assert maxrel(got['f_welch_hz'], own['f_welch_hz']) <= 3e-16
    # the noise makes every distinction visible: E2 is not conj, E1 subtracts the no-test line
    assert maxrel(np.conj(own['E2']), own['E2']) > 1e-2
    assert maxrel(own['L_N_test'] / own['L_P'], own['E1']) > 1e-3
    assert maxrel(own['delta_N'] / line_power(np.asarray(HN, float)), own['E1']) > 1e-4
    assert np.all(own['coherence'] < 1.0) and np.all(own['coherence'] > 0.0)


def test_estimators_without_background():
    G = g_true_of(synth_K())
    e = R.rd_estimates(own_signal(G), np.zeros((2, N)))
    g6 = G[:6]
    hn = np.asarray(HN, float)
    assert maxrel(e['L_P'], line_power(hn)) <= 1e-12
    assert maxrel(e['E2'], g6) <= 1e-12 and maxrel(e['E3'], g6) <= 1e-12
    assert maxrel(e['E1'], np.abs(g6) ** 2) <= 1e-12
    assert np.abs(e['coherence'] - 1).max() <= 1e-12
    assert np.array_equal(e['L_N_notest'], np.zeros(6))


# ===========================================================================
# RD-T7  units
# ===========================================================================
@pytest.fixture
def rd_state():
    K = synth_K()
    G = g_true_of(K)
    R._rd_init(dict(gp=dict(G_P_true=G, K_rho=K)))
    yield G
    R._rd_init({})


def test_execute_d1_has_no_background(rd_state):
    res = R._rd_execute(dict(id='d1', kind='d1'))
    assert res['status'] == 'ok', res.get('error')
    own = own_estimates(own_signal(rd_state), np.zeros((2, N)))
    for k in ('E1', 'E2', 'E3', 'L_P', 'coherence'):
        assert maxrel(res['arrays'][k], own[k]) <= 1e-12, k


@pytest.mark.parametrize('snr,seed,r', [(10.0, 2026111201, 0), (1.0, 2026111203, 41)])
def test_execute_replicate_against_own_records(rd_state, snr, seed, r):
    G = rd_state
    u = dict(id=f'snr{SNR_ID[snr]}__r{r:02d}', kind='rep', snr=snr, seed=seed, r=r)
    res = R._rd_execute(u)
    assert res['status'] == 'ok', res.get('error')
    a = res['arrays']
    sb = own_sb(G[0], snr)
    assert rel(float(a['S_b']), sb) <= 1e-15 and float(a['snr']) == snr
    test = own_signal(G) + own_background(sb, own_ss(seed, r, 0))
    notest = own_background(sb, own_ss(seed, r, 1))
    own = own_estimates(test, notest)
    for k in ESTIMATE_KEYS:
        assert maxrel(a[k], own[k]) <= 1e-9, k


def test_execute_gp_and_error(rd_state):
    res = R._rd_execute(dict(id='gp', kind='gp'))
    assert res['status'] == 'ok' and np.array_equal(res['arrays']['G_P_true'], rd_state)
    R._rd_init(dict(gp=dict(G_P_true=rd_state[:5])))
    res = R._rd_execute(dict(id='d1', kind='d1'))
    assert res['status'] == 'error' and 'G_P must have shape' in res['error']


# ===========================================================================
# RD-T8  G_P at 16 cells against an own P5c call
# ===========================================================================
SMOKE_CELLS = 16


@pytest.fixture(scope='module')
def gp16():
    MC = R._p5c()
    lc = MC.load_config(str(P5C_CFG))
    gp = R._rd_gp(MC, lc, SMOKE_CELLS)
    built = MC.build_flowing(lc['cfg'], SMOKE_CELLS)
    system = built['system']
    sa = float(system.group_values('sigma_a')[0])
    d = 1e-4 * sa
    k0 = MC.k_fv(system, sa)
    rho = k0 * (1.0 / MC.k_fv(system, sa - d) - 1.0 / MC.k_fv(system, sa + d)) / (2.0 * d)
    om = 2.0 * np.pi * np.arange(1, NH + 1) / 40.0

    def ker(power, r_T, mode):
        u = MC.Unit('own', 'ker', 'm1', '235U', SMOKE_CELLS, 'M', power_MW=power, r_T=r_T,
                    channels='primary', mode=mode)
        st = dict(systems={('235U', SMOKE_CELLS, None): built},
                  rho={('235U', SMOKE_CELLS, None): rho},
                  grids={'own': (om, np.ones(om.size, dtype=bool))})
        return MC.run_ker(u, st)[0]['K_rho']
    return dict(gp=gp, ker=ker, rho=rho, om=om, dm=built['derived'])


def test_gp_is_the_card_kernel(gp16):
    gp, K = gp16['gp'], gp16['ker'](5.0, 0.5, 'absorption')
    assert rel(float(gp['rho_A']), gp16['rho']) <= 1e-8
    assert maxrel(gp['K_rho'], K) <= 1e-11
    for alt in ((0.0, None, 'absorption'), (5.0, 0.0, 'absorption'), (5.0, 0.5, 'fission')):
        assert maxrel(gp16['ker'](*alt), K) > 1e-3, alt        # M23 is far from 1e-11
    assert maxrel(gp['G_P_true'], g_true_of(K)) <= 1e-11
    assert maxrel(gp['G_P_true'], gp['G_P_true_closed']) <= 1e-14
    assert maxrel(gp['G_P_true_closed'], g_true_of(gp['K_rho'])) <= 1e-15
    assert list(gp['f_hz']) == [n / 40.0 for n in range(1, NH + 1)]
    assert np.max(np.abs(gp['omega'] / gp16['om'] - 1)) <= 2.3e-16
    assert list(gp['snr']) == [10.0, 1.0]
    for i, snr in enumerate((10.0, 1.0)):
        assert rel(float(gp['S_b'][i]), own_sb(gp['G_P_true'][0], snr)) <= 1e-15
    assert float(gp['u_cm_s']) == gp16['dm']['u_cm_s']
    assert float(gp['length_cm']) == gp16['dm']['length_cm']
    assert gp['backward_error'].shape == (NH,)


# ===========================================================================
# RD-T9  rd_evaluate on synthetic runs
# ===========================================================================
COMMIT = 'c' * 40
TREE = 't' * 40


def _meta(u, status='ok'):
    m = dict(record='rd-closed-loop-unit', unit=u, status=status, pins=copy.deepcopy(PINS),
             commit=COMMIT, tree=TREE, script=dict(path='scripts/msre_void_replication.py',
                                                    sha256='s' * 64),
             mesh_M=4096, smoke=False)
    if u['kind'] == 'rep':
        m['seeds'] = dict(entropy=u['seed'], replicate=u['r'],
                          test_spawn_key=[u['r'], 0], notest_spawn_key=[u['r'], 1])
    else:
        m['seeds'] = None
    return m


def _designed(t_target, rng, scale):
    z = rng.standard_normal(NREP)
    z = z - z.mean()
    return z * scale + t_target * (z * scale).std(ddof=1) / math.sqrt(NREP)


D2_PASS = dict(Re_E2=0.5, Im_E2=-1.2, Re_E3=1.7, Im_E3=-0.3, E1_line=2.0)
D2_FAIL_NEG = dict(Re_E2=0.5, Im_E2=-1.2, Re_E3=1.7, Im_E3=-3.5, E1_line=2.0)


def synth_reps(G, snr, d2=None, seed=0):
    """64 replicate arrays: E2, E3 near G, delta_N near the signal line power; for SNR 1 some
    negative E1. With d2, the n = 1 deviations have the given t exactly."""
    rng = np.random.default_rng(1000 + seed)
    hn = np.asarray(HN, float)
    g6 = G[:6]
    lp = line_power(hn)
    sd = 0.05 if snr == 10.0 else 0.8
    e2 = g6 * (1 + sd * (rng.standard_normal((NREP, 6)) + 1j * rng.standard_normal((NREP, 6))))
    e3 = g6 * (1 + sd * (rng.standard_normal((NREP, 6)) + 1j * rng.standard_normal((NREP, 6))))
    dn = np.abs(g6) ** 2 * lp * (1 + 2 * sd * rng.standard_normal((NREP, 6)))
    LP = lp * (1 + 1e-3 * rng.standard_normal((NREP, 6)))
    if d2 is not None:
        g1 = g6[0]
        sig = abs(g1) ** 2 * A ** 2 / (2 * math.pi ** 2)
        e2[:, 0] = g1 + _designed(d2['Re_E2'], rng, 1e-4) + 1j * _designed(d2['Im_E2'], rng, 1e-4)
        e3[:, 0] = g1 + _designed(d2['Re_E3'], rng, 1e-4) + 1j * _designed(d2['Im_E3'], rng, 1e-4)
        dn[:, 0] = sig + _designed(d2['E1_line'], rng, 4e-9)
    coh = rng.uniform(0.05, 0.99, (NREP, 6))
    out = []
    for r in range(NREP):
        out.append(dict(E1=dn[r] / LP[r], E2=e2[r], E3=e3[r], delta_N=dn[r], L_P=LP[r],
                        coherence=coh[r], S_b=np.asarray(own_sb(G[0], snr)),
                        snr=np.asarray(snr)))
    return out


def synth_gp(K):
    om = 2.0 * math.pi * np.asarray([n / 40.0 for n in range(1, NH + 1)])
    G = g_true_of(K)
    return dict(n=np.arange(1, NH + 1), f_hz=np.asarray([n / 40.0 for n in range(1, NH + 1)]),
                omega=om, K_rho=K, G_P_true=G, G_P_true_closed=G, rho_A=np.asarray(-100.0),
                backward_error=np.full(NH, 1e-16), thermal_backward_error=np.full(NH, 1e-16),
                thermal_above_omega_res=np.arange(NH) >= 9,
                advected_above_omega_res=np.zeros(NH, bool),
                below_verified_band=np.zeros(NH, bool), above_verified_band=np.zeros(NH, bool),
                omega_T=np.asarray(1.5), u_cm_s=np.asarray(20.1), length_cm=np.asarray(170.0),
                snr=np.asarray([10.0, 1.0]),
                S_b=np.asarray([own_sb(G[0], 10.0), own_sb(G[0], 1.0)]))


def synth_runs(K=None, d2=D2_PASS):
    K = synth_K() if K is None else K
    G = g_true_of(K)
    runs = {}
    for u in R.rd_plan():
        if u['kind'] == 'gp':
            arrays = synth_gp(K)
        elif u['kind'] == 'd1':
            arrays = own_estimates(own_signal(G), np.zeros((2, N)))
        else:
            continue
        runs[u['id']] = dict(meta=_meta(u), arrays=arrays, manifest_sha256='m')
    for snr, seed in STUDIES:
        reps = synth_reps(G, snr, d2 if snr == 10.0 else None, seed=int(snr))
        for r in range(NREP):
            u = dict(id=f'snr{SNR_ID[snr]}__r{r:02d}', kind='rep', snr=snr, seed=seed, r=r)
            runs[u['id']] = dict(meta=_meta(u), arrays=reps[r], manifest_sha256='m')
    return runs


def synth_driver():
    return dict(record='rd-closed-loop-driver', host_label='owl', environment=dict(numpy='x'),
                blas_kernel='native', commit=COMMIT, tree=TREE)


def synth_rc(K, rel_off=0.0):
    f = np.asarray([0.0125] + [n / 40.0 for n in HN] + [0.5])
    Kr = np.concatenate([[1.0 + 0j], K[:6] * (1 + rel_off), [2.0 + 0j]])
    return dict(arrays=dict(f_hz=f, K_rho=Kr), sha256=dict(result='r', manifest='m'),
                directory='rc')


def evaluate(runs=None, driver='default', rc=None):
    runs = synth_runs() if runs is None else runs
    driver = synth_driver() if driver == 'default' else driver
    rc = synth_rc(np.asarray(runs['gp']['arrays']['K_rho'])) if rc is None else rc
    return R.rd_evaluate(runs, CL, LOADED, driver, rc)


@pytest.fixture(scope='module')
def base_runs():
    return synth_runs()


@pytest.fixture(scope='module')
def base_eval(base_runs):
    return R.rd_evaluate(base_runs, CL, LOADED, synth_driver(),
                         synth_rc(base_runs['gp']['arrays']['K_rho']))


def test_synthetic_checks_pass(base_eval):
    c = base_eval['checks']
    assert set(c) == {'completeness', 'rc_identity', 'D1', 'D2'}
    assert all(v['passed'] for v in c.values()), {k: v['passed'] for k, v in c.items()}
    assert base_eval['passed'] and base_eval['smoke'] is False
    assert len(base_eval['estimates']) == 129 and 'gp' not in base_eval['estimates']


def test_d1_own(base_eval, base_runs):
    p = base_eval['checks']['D1']['parts']
    for k in ('power', 'E1', 'E2', 'E3', 'void_E1', 'void_E2', 'void_E3'):
        assert p[k]['passed'] and p[k]['max'] <= 1e-13, (k, p[k]['max'])
    assert p['power']['tol'] == 1e-12 and p['E2']['tol'] == 1e-10 and p['void_E2']['tol'] == 1e-10
    gi = base_eval['gp']
    assert gi['VF_ref'] == VF_REF and gi['alpha0'] == ALPHA0
    K = base_runs['gp']['arrays']['K_rho']
    for j, (re_, im_) in enumerate(gi['G_P_ref_n1_6']):
        assert rel(complex(re_, im_), (A_V * VF_REF / P0) * K[j]) <= 1e-13
    for j, (re_, im_) in enumerate(gi['G_P_true_n1_6']):
        assert complex(re_, im_) == g_true_of(K)[j]


def _d1_with(runs, key, factor):
    runs = copy.deepcopy(runs)
    a = runs['d1']['arrays']
    a[key] = np.asarray(a[key]) * factor
    return runs


@pytest.mark.parametrize('key,factor,part', [
    ('E2', 1 + 1e-8, 'E2'), ('E3', 1 - 1e-8j, 'E3'), ('E1', 1 + 1e-8, 'E1'),
    ('L_P', 1 + 1e-10, 'power'), ('E2', -1, 'E2'), ('E2', 1.0 + 0j, None)])
def test_d1_decisions(base_runs, key, factor, part):
    ev = evaluate(_d1_with(base_runs, key, factor))
    p = ev['checks']['D1']['parts']
    if part is None:
        assert ev['checks']['D1']['passed']
    else:
        assert not p[part]['passed'] and not ev['checks']['D1']['passed'] and not ev['passed']


def test_d1_void_needs_the_ratio_of_vf_ref_to_alpha0(base_runs):
    """Eq. (57) at VF_ref: V/alpha0 - 1 moves with the modulus (2e-10 in, 2e-10 out)."""
    runs = copy.deepcopy(base_runs)
    a = runs['d1']['arrays']
    a['E2'] = np.asarray(a['E2']) * (1 + 2e-10)
    p = evaluate(runs)['checks']['D1']['parts']
    assert 1.5e-10 <= p['void_E2']['max'] <= 2.5e-10 and not p['void_E2']['passed']


def test_d2_own_t(base_eval, base_runs):
    d2 = base_eval['checks']['D2']
    G = g_true_of(base_runs['gp']['arrays']['K_rho'])
    g1 = G[0]
    ids = [f'snr10__r{r:02d}' for r in range(NREP)]
    E2 = np.asarray([base_runs[i]['arrays']['E2'][0] for i in ids])
    E3 = np.asarray([base_runs[i]['arrays']['E3'][0] for i in ids])
    dn = np.asarray([base_runs[i]['arrays']['delta_N'][0] for i in ids])
    sig = abs(g1) ** 2 * A ** 2 / (2 * math.pi ** 2)
    own = dict(Re_E2=own_t((E2 - g1).real), Im_E2=own_t((E2 - g1).imag),
               Re_E3=own_t((E3 - g1).real), Im_E3=own_t((E3 - g1).imag),
               E1_line=own_t(dn - sig))
    for k, v in own.items():
        assert abs(d2['statistics'][k]['t'] - v) <= 1e-12 * max(1, abs(v)), k
        assert abs(v - D2_PASS[k]) <= 1e-9, k
        assert d2['statistics'][k]['n'] == NREP
    assert abs(d2['max_abs_t'] - 2.0) <= 1e-9 and d2['passed'] and d2['bound'] == SIDAK
    assert rel(d2['signal_line_power'], sig) <= 1e-15
    assert base_eval['readings']['d2_t'] == {k: d2['statistics'][k]['t'] for k in own}


@pytest.mark.parametrize('design,passed', [
    (D2_FAIL_NEG, False),                                         # signed max 2.0 would pass
    (dict(Re_E2=3.2, Im_E2=0.0, Re_E3=0.0, Im_E3=0.0, E1_line=0.0), False),   # mean |t| 0.64
    (dict(Re_E2=0.0, Im_E2=0.0, Re_E3=0.0, Im_E3=0.0, E1_line=-6.0), False),  # sd: t/8 = 0.75
    (dict(Re_E2=0.0, Im_E2=-2.8, Re_E3=0.0, Im_E3=0.0, E1_line=0.0), False),  # above 2.648467
    (dict(Re_E2=-2.3, Im_E2=2.3, Re_E3=-2.3, Im_E3=2.3, E1_line=-2.3), True)])
def test_d2_decisions(design, passed):
    ev = evaluate(synth_runs(d2=design))
    d2 = ev['checks']['D2']
    want = max(abs(v) for v in design.values())
    assert abs(d2['max_abs_t'] - want) <= 1e-9
    assert d2['passed'] is passed and ev['passed'] is passed


def test_d2_missing_replicate():
    runs = synth_runs()
    del runs['snr10__r17']
    ev = evaluate(runs)
    assert not ev['checks']['D2']['passed'] and not ev['checks']['completeness']['passed']
    assert ev['readings']['D3']['studies']['snr10'] == 'unavailable'
    assert ev['readings']['D3']['studies']['snr1'] != 'unavailable'


def test_d3_own(base_eval, base_runs):
    d3 = base_eval['readings']['D3']
    K = np.asarray(base_runs['gp']['arrays']['K_rho'])
    G = g_true_of(K)
    assert d3['harmonics'] == list(HN)
    for snr, seed in STUDIES:
        s = d3['studies'][f'snr{SNR_ID[snr]}']
        ids = [f'snr{SNR_ID[snr]}__r{r:02d}' for r in range(NREP)]
        st = {k: np.stack([np.asarray(base_runs[i]['arrays'][k]) for i in ids])
              for k in ('E1', 'E2', 'E3', 'delta_N', 'coherence')}
        assert s['seed'] == seed
        assert rel(s['S_b_per_hz'], own_sb(G[0], snr)) <= 1e-15
        assert np.max(np.abs(np.asarray(s['coherence_mean']) - st['coherence'].mean(0))) <= 1e-15
        neg = (st['delta_N'] < 0).mean(0)
        assert s['E1_difference_negative_fraction'] == [float(x) for x in neg]
        if snr == 1.0:
            assert neg.max() > 0.1                     # the design makes E1 negatives
        for e in ('E1', 'E2', 'E3'):
            for j, n in enumerate(HN):
                row = s[e][j]
                assert row['n'] == n
                if e == 'E1':
                    v = st['E1'][:, j]
                    mod = np.sqrt(v[v >= 0])
                else:
                    mod = np.abs(st[e][:, j])
                gref = abs((A_V * VF_REF / P0) * K[j])
                vr = mod / gref * VF_REF / ALPHA0
                mb = mod / abs(G[j])
                assert row['n_used'] == mod.size
                assert rel(row['void_over_alpha0_mean'], vr.mean()) <= 1e-12
                assert rel(row['void_over_alpha0_sd'], vr.std(ddof=1)) <= 1e-12
                assert abs(row['modulus_bias'] - (mb.mean() - 1)) <= 1e-12
                assert rel(row['modulus_bias_se'], mb.std(ddof=1) / math.sqrt(mb.size)) <= 1e-12


def test_d3_e1_negatives_counted_not_folded():
    runs = synth_runs()
    for r in range(NREP):
        a = runs[f'snr10__r{r:02d}']['arrays']
        if r % 4 == 0:
            a['E1'] = np.asarray(a['E1']).copy()
            a['E1'][2] = -abs(a['E1'][2])
            a['delta_N'] = np.asarray(a['delta_N']).copy()
            a['delta_N'][2] = -abs(a['delta_N'][2])
    s = evaluate(runs)['readings']['D3']['studies']['snr10']
    row = s['E1'][2]
    assert row['n_used'] == 48
    assert s['E1_difference_negative_fraction'][2] == 0.25


def _fixture_spread():
    fx = yaml.safe_load(FIXTURE.read_text())['table5_vact']
    names = dict(analog_A='analog_A', analog_B='analog_B', danalog_A='d_analog_cpsd_A',
                 danalog_B='d_analog_cpsd_B', fourco_A='fourco_A', fourco_B='fourco_B',
                 cabs_A='cabs_A', cabs_B='cabs_B')
    return {names[k]: v for k, v in fx.items()}


def test_d3_table5_spread_own():
    sp = evaluate()['readings']['D3']['table5_spread']
    cols = _fixture_spread()
    for c, vals in cols.items():
        x = [float(v) for v in vals if v != '-']
        hs = [i + 1 for i, v in enumerate(vals) if v != '-']
        got = sp['per_column_over_harmonics'][c]
        mu = sum(x) / len(x)
        assert got['n'] == len(x) and got['harmonics'] == hs
        assert rel(got['mean'], mu) <= 1e-14
        assert abs(got['range_over_mean'] - (max(x) - min(x)) / mu) <= 1e-13
        if len(x) > 1:
            sd = math.sqrt(sum((v - mu) ** 2 for v in x) / (len(x) - 1))
            assert rel(got['sd'], sd) <= 1e-13 and rel(got['sd_over_mean'], sd / mu) <= 1e-13
        else:
            assert got['sd'] is None
    for mdl in ('A', 'B'):
        x = [float(cols[f'{s}_{mdl}'][0]) for s in ('analog', 'd_analog_cpsd', 'fourco', 'cabs')]
        got = sp['per_model_at_0p025_over_schemes'][mdl]
        assert got['n'] == 4 and rel(got['mean'], sum(x) / 4) <= 1e-14


def test_rc_identity(base_runs):
    K = np.asarray(base_runs['gp']['arrays']['K_rho'])
    ev = evaluate(base_runs, rc=synth_rc(K))
    c = ev['checks']['rc_identity']
    assert c['passed'] and c['worst'] == 0.0 and all(r['bitwise'] for r in c['rows'])
    assert [r['n'] for r in c['rows']] == list(HN)
    assert evaluate(base_runs, rc=synth_rc(K, 1e-11))['checks']['rc_identity']['passed']
    c = evaluate(base_runs, rc=synth_rc(K, 1e-7))['checks']['rc_identity']
    assert not c['passed'] and abs(c['worst'] - 1e-7) <= 1e-12
    # the RC record holds no n = 3: refused, not substituted
    rc = synth_rc(K)
    rc['arrays']['f_hz'] = rc['arrays']['f_hz'].copy()
    rc['arrays']['f_hz'][3] = 0.0751
    assert not evaluate(base_runs, rc=rc)['checks']['rc_identity']['passed']
    # a grid other than n/40 fails
    runs = copy.deepcopy(base_runs)
    runs['gp']['arrays']['omega'] = runs['gp']['arrays']['omega'] * (1 + 1e-15)
    c = evaluate(runs, rc=synth_rc(K))['checks']['rc_identity']
    assert not c['grid_equal'] and not c['passed'] and c['worst'] == 0.0


def _edit(fn):
    runs = synth_runs()
    fn(runs)
    return runs


COMPLETENESS = {
    'missing unit (M25)': lambda rs: rs.pop('snr1__r63'),
    'error unit (M25)': lambda rs: rs['snr1__r02']['meta'].update(status='error'),
    'no arrays': lambda rs: rs['snr10__r05'].update(arrays=None),
    'unplanned unit': lambda rs: rs.update(snr10__r64=copy.deepcopy(rs['snr10__r00'])),
    'two commits': lambda rs: rs['d1']['meta'].update(commit='d' * 40),
    'smoke unit': lambda rs: rs['d1']['meta'].update(smoke=True, mesh_M=16),
    'pins differ': lambda rs: rs['snr10__r01']['meta']['pins']['p5c_config'].update(sha256='0'),
    'all pins off the config': lambda rs: [r['meta']['pins']['closed_loop_config'].update(
        sha256='0' * 64) for r in rs.values()],
    'seeds swapped (M18)': lambda rs: rs['snr10__r09']['meta']['seeds'].update(
        test_spawn_key=[9, 1], notest_spawn_key=[9, 0]),
    'one seed for both (M5)': lambda rs: rs['snr1__r09']['meta']['seeds'].update(
        notest_spawn_key=[9, 0]),
    'neighbor child (M29)': lambda rs: rs['snr1__r10']['meta']['seeds'].update(
        test_spawn_key=[11, 0], notest_spawn_key=[11, 1]),
    'no seed record': lambda rs: rs['snr1__r11']['meta'].update(seeds=None),
    # REV-0a0555d-01: keys (r, 0)/(r, 1) are equal in both studies; the seed must be the study's
    'seed of the other study (M17)': lambda rs: (
        rs['snr1__r10']['meta']['unit'].update(seed=2026111201),
        rs['snr1__r10']['meta']['seeds'].update(entropy=2026111201)),
    # REV-c137e50-01 (mutant F2): only the unit's seed is the other study's; entropy unchanged
    'unit seed of the other study (F2)': lambda rs: rs['snr1__r10']['meta']['unit'].update(
        seed=2026111201),
    'recorded entropy of the other study': lambda rs: rs['snr10__r03']['meta']['seeds'].update(
        entropy=2026111203),
    'id off its replicate': lambda rs: (
        rs['snr1__r12']['meta']['unit'].update(r=13),
        rs['snr1__r12']['meta']['seeds'].update(replicate=13, test_spawn_key=[13, 0],
                                                notest_spawn_key=[13, 1])),
    'script sha differs': lambda rs: rs['d1']['meta']['script'].update(sha256='e' * 64),
    'no tree': lambda rs: rs['gp']['meta'].update(tree=None),
}


@pytest.mark.parametrize('name', sorted(COMPLETENESS))
def test_completeness_refuses(name):
    ev = evaluate(_edit(COMPLETENESS[name]))
    assert not ev['checks']['completeness']['passed'] and not ev['passed']


@pytest.mark.parametrize('driver', [None, dict(synth_driver(), host_label=''),
                                    dict(synth_driver(), commit='e' * 40),
                                    {k: v for k, v in synth_driver().items()
                                     if k != 'environment'}])
def test_completeness_needs_the_driver(driver):
    ev = evaluate(driver=driver)
    assert not ev['checks']['completeness']['passed']


def test_gp_missing():
    runs = synth_runs()
    runs.pop('gp')
    ev = evaluate(runs, rc=synth_rc(synth_K()))
    for k in ('completeness', 'rc_identity', 'D1', 'D2'):
        assert not ev['checks'][k]['passed'], k
    assert ev['gp'] is None


# ===========================================================================
# RD-T10  the overlap rule
# ===========================================================================
def _ov(est, t, passed=True):
    return dict(estimates=est, readings=dict(d2_t=t),
                checks={k: dict(passed=passed) for k in ('completeness', 'rc_identity', 'D1',
                                                          'D2')})


def _est(scale_small=1.0):
    e = np.asarray([1.0e3, 1.0e-3 * scale_small, 2.0, 3.0, 4.0, 5.0])
    return {'snr10__r00': dict(E1=e, E2=e * (1 + 1j), E3=e * (1 - 1j))}


T5 = dict(Re_E2=100.0, Im_E2=-2.0, Re_E3=1.0, Im_E3=0.5, E1_line=-1.0)


def test_overlap_passes_within_tolerance():
    o = R.rd_overlap(_ov(_est(), T5), _ov(_est(1 + 1e-10), dict(T5, Re_E2=100.0 + 5e-7)))
    assert o['passed'] and o['failures'] == [] and abs(o['worst_estimate_rel'] - 1e-10) < 1e-12


def test_overlap_is_per_element():
    """1e-7 relative on the smallest element is 1e-13 of the largest: refused (M26)."""
    o = R.rd_overlap(_ov(_est(), T5), _ov(_est(1 + 1e-7), T5))
    assert not o['passed'] and o['worst_estimate_rel'] >= 0.9e-7


def test_overlap_t_is_absolute():
    """5e-6 on t = 100 is 5e-8 relative: refused at the absolute 1e-6 (M26)."""
    o = R.rd_overlap(_ov(_est(), T5), _ov(_est(), dict(T5, Re_E2=100.0 + 5e-6)))
    assert not o['passed'] and abs(o['t_abs_diff']['Re_E2'] - 5e-6) <= 1e-12


def test_overlap_verdicts_and_units():
    assert not R.rd_overlap(_ov(_est(), T5), _ov(_est(), T5, passed=False))['passed']
    assert not R.rd_overlap(_ov(_est(), T5), _ov({}, T5))['passed']
    extra = dict(_est(), snr1__r00=_est()['snr10__r00'])
    assert not R.rd_overlap(_ov(_est(), T5), _ov(extra, T5))['passed']
    assert not R.rd_overlap(_ov(_est(), T5), _ov(_est(), None))['passed']


# ===========================================================================
# RD-T11  the CLI
# ===========================================================================
def _write_runs(d: Path, runs, driver):
    d.mkdir(parents=True)
    for rid, r in runs.items():
        u = d / rid
        u.mkdir()
        if r['arrays'] is not None:
            np.savez(u / 'result.npz', **{k: np.asarray(v) for k, v in r['arrays'].items()})
        (u / 'manifest.json').write_text(json.dumps(r['meta'], indent=1))
    if driver is not None:
        (d / 'chunk-driver.json').write_text(json.dumps(driver, indent=1))


@pytest.fixture
def cli_setup(tmp_path):
    """A config copy whose RC pins name an own RC record; synthetic runs pinned to it."""
    base = tmp_path / '00runs'
    rc = base / 'rc'
    rc.mkdir(parents=True)
    K = synth_K()
    s = synth_rc(K)
    np.savez(rc / 'result.npz', **s['arrays'])
    (rc / 'manifest.json').write_text('{"record": "own"}\n')
    text = CL_CFG.read_text()
    old = yaml.safe_load(text)['rc_record']
    text = text.replace(old['result_sha256'], _sha(rc / 'result.npz'))
    text = text.replace(old['manifest_sha256'], _sha(rc / 'manifest.json'))
    cfg = tmp_path / 'closed_loop.yaml'
    cfg.write_text(text)
    runs = synth_runs(K)
    for r in runs.values():
        r['meta']['pins']['closed_loop_config']['sha256'] = _sha(cfg)
    return dict(base=base, rc=rc, cfg=cfg, runs=runs)


def _summary(cs, runs_dir, out, *extra):
    return R.main(['closed-loop-summary', '--config', str(cs['cfg']), '--runs', str(runs_dir),
                   '--rc-record', str(cs['rc']), '--output-dir', str(out), *extra])


def test_cli_summary_on_synthetic_runs(cli_setup):
    cs = cli_setup
    _write_runs(cs['base'] / 'runs', cs['runs'], synth_driver())
    out = cs['base'] / 'summary'
    assert _summary(cs, cs['base'] / 'runs', out) == 0
    assert sorted(p.name for p in out.iterdir()           # RD2 (OQ-G4) may add the scatter
                  if p.name != 'readings_scatter.json') == ['manifest.json', 'readings.json',
                                                            'summary.json']
    man = json.loads((out / 'manifest.json').read_text())
    for name, sha in man['artifacts'].items():
        assert _sha(out / name) == sha
    assert man['passed'] and man['of_record'] and man['config']['sha256'] == _sha(cs['cfg'])
    assert man['checks'] == dict(completeness=True, rc_identity=True, D1=True, D2=True)
    s = json.loads((out / 'summary.json').read_text())
    assert s['settings']['studies'] == [dict(snr=sn, seed=e) for sn, e in STUDIES]
    assert s['settings']['factor'] == 'cholesky' and s['settings']['N'] == N
    assert abs(s['checks']['D2']['max_abs_t'] - 2.0) <= 1e-9
    # existing output, an output outside 00runs/, a missing run directory: exit 2
    assert _summary(cs, cs['base'] / 'runs', out) == 2
    nowhere = Path('/') / 'msrnoise-rd-test-no-such-root' / 'out'
    assert not nowhere.parent.exists()
    assert _summary(cs, cs['base'] / 'runs', nowhere) == 2
    assert _summary(cs, cs['base'] / 'none', cs['base'] / 'x') == 2
    assert not (cs['base'] / 'x').exists()


def test_cli_summary_failure_writes_the_record(cli_setup):
    cs = cli_setup
    runs = copy.deepcopy(cs['runs'])
    runs.pop('snr10__r30')
    _write_runs(cs['base'] / 'runs', runs, synth_driver())
    out = cs['base'] / 'summary'
    assert _summary(cs, cs['base'] / 'runs', out) == 1
    man = json.loads((out / 'manifest.json').read_text())
    assert man['passed'] is False and man['checks']['completeness'] is False
    s = json.loads((out / 'summary.json').read_text())
    assert s['checks']['completeness']['missing_units'] == ['snr10__r30']


def test_cli_summary_refuses_rc_pin_and_config(cli_setup, tmp_path):
    cs = cli_setup
    _write_runs(cs['base'] / 'runs', cs['runs'], synth_driver())
    (cs['rc'] / 'manifest.json').write_text('{"record": "edited"}\n')
    assert _summary(cs, cs['base'] / 'runs', cs['base'] / 'o1') == 2
    assert not (cs['base'] / 'o1').exists()
    bad = _write_cfg(tmp_path, _set('records', 'n_harmonics', 126))
    assert R.main(['closed-loop-summary', '--config', str(bad), '--runs',
                   str(cs['base'] / 'runs'), '--output-dir', str(cs['base'] / 'o2')]) == 2
    assert not (cs['base'] / 'o2').exists()


def test_cli_summary_refuses_a_changed_printed_pin(cli_setup):
    """VF_ref comes from msre_printed.yaml: a pin that differs from the file is invalid input."""
    cs = cli_setup
    _write_runs(cs['base'] / 'runs', cs['runs'], synth_driver())
    text = cs['cfg'].read_text()
    pin = _sha(PRINTED)
    assert text.count(pin) == 1
    cs['cfg'].write_text(text.replace(pin, pin[::-1]))
    assert _summary(cs, cs['base'] / 'runs', cs['base'] / 'o') == 2
    assert not (cs['base'] / 'o').exists()


def test_cli_summary_overlap(cli_setup):
    cs = cli_setup
    _write_runs(cs['base'] / 'a', cs['runs'], synth_driver())
    _write_runs(cs['base'] / 'b', cs['runs'], dict(synth_driver(), host_label='other'))
    assert _summary(cs, cs['base'] / 'a', cs['base'] / 's1', '--overlap-runs',
                    str(cs['base'] / 'b')) == 0
    s = json.loads((cs['base'] / 's1' / 'summary.json').read_text())
    assert s['overlap']['passed'] and s['overlap']['worst_estimate_rel'] == 0.0
    assert s['overlap']['overlap_driver']['host_label'] == 'other'
    runs = copy.deepcopy(cs['runs'])
    a = runs['snr1__r12']['arrays']
    a['E3'] = np.asarray(a['E3']) * (1 + 1e-8)
    _write_runs(cs['base'] / 'c', runs, synth_driver())
    assert _summary(cs, cs['base'] / 'a', cs['base'] / 's2', '--overlap-runs',
                    str(cs['base'] / 'c')) == 1
    s = json.loads((cs['base'] / 's2' / 'summary.json').read_text())
    assert not s['overlap']['passed'] and s['passed'] is False
    assert all(c['passed'] for c in s['checks'].values())


@pytest.fixture
def cl_env(monkeypatch):
    for name in R.RC_SIX_THREAD_VARS + ('PYTHONDONTWRITEBYTECODE',):
        monkeypatch.setenv(name, os.environ.get(name, '1'))
    monkeypatch.setattr(sys, 'dont_write_bytecode', sys.dont_write_bytecode)
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL'):
        monkeypatch.delenv(k, raising=False)


def test_cli_closed_loop_refusals(tmp_path, cl_env):
    base = tmp_path / '00runs'
    # (chunk 0/130 bounds the run to the gp unit should the refusal go)
    assert R.main(['closed-loop', '--cells', '10', '--chunk', '0/130', '--host-label', 'owl',
                   '--output-dir', str(base / 'a')]) == 2
    assert R.main(['closed-loop', '--cells', '18', '--chunk', '0/130', '--host-label', 'owl',
                   '--output-dir', str(base / 'a2')]) == 2
    assert R.main(['closed-loop', '--cells', '16', '--chunk', '130/130', '--host-label', 'owl',
                   '--output-dir', str(base / 'b')]) == 2
    p = _write_cfg(tmp_path, _set('background', 'factor', 'eigh'))
    assert R.main(['closed-loop', '--config', str(p), '--cells', '16', '--host-label', 'owl',
                   '--output-dir', str(base / 'c')]) == 2
    inp = tmp_path / 'inputs'
    inp.mkdir()
    (inp / 'msre_235u.yaml').write_bytes(P5C_CFG.read_bytes() + b'\n# edited\n')
    assert R.main(['closed-loop', '--inputs-dir', str(inp), '--cells', '16', '--host-label',
                   'owl', '--output-dir', str(base / 'd')]) == 2
    for x in ('a', 'a2', 'b', 'c', 'd'):
        assert not (base / x).exists()


class _Stop(Exception):
    pass


@pytest.mark.parametrize('cells,want', [(None, 4096), (16, 16)])
def test_cli_closed_loop_mesh(tmp_path, cl_env, monkeypatch, cells, want):
    """A run of record takes G_P at 4096 cells (RC's unit), a smoke run at --cells; the mesh
    handed to the G_P stage is captured and the run stopped there."""
    MC = R._p5c()
    seen = {}
    monkeypatch.setattr(MC, '_import_record', lambda: dict(msrnoise_from_tree_src=True))

    def fake_gp(mc, lc, M):
        seen['M'] = M
        seen['config'] = lc['cfg'] is not None
        raise _Stop()
    monkeypatch.setattr(R, '_rd_gp', fake_gp)
    args = ['closed-loop', '--host-label', 'owl', '--chunk', '0/130',
            '--output-dir', str(tmp_path / '00runs' / 'm')]
    if cells is not None:
        args += ['--cells', str(cells)]
    assert R.main(args) == 2
    assert seen == dict(M=want, config=True)


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    """closed-loop at 16 cells, chunk 0/43: gp, d1, snr10__r00, snr10__r01 (about 8 s)."""
    base = tmp_path_factory.mktemp('rd-smoke') / '00runs'
    out = base / 'cl'
    env = _clean_env()
    env['NOISEDT_GW_THREADS'] = '1'
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL', 'NOISEDT_GW_PROCS'):
        env.pop(k, None)
    p = subprocess.run([sys.executable, str(SCRIPT), 'closed-loop', '--cells', str(SMOKE_CELLS),
                        '--chunk', '0/43', '--host-label', 'owl', '--procs', '1',
                        '--output-dir', str(out)],
                       env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=900)
    return dict(out=out, code=p.returncode, log=p.stdout + p.stderr)


def _load_unit(d: Path):
    with np.load(d / 'result.npz') as z:
        return {k: z[k] for k in z.files}, json.loads((d / 'manifest.json').read_text())


#: the pins a run on the default config records: since TASK-20261124-03 P3 (V8) the closed-loop
#: config's pin also names the file read (``actual_path``), here the config of record itself
PINS_RUN = copy.deepcopy(PINS)
PINS_RUN['closed_loop_config']['actual_path'] = 'configs/void/msre_void_closed_loop.yaml'


def test_smoke_records(smoke):
    assert smoke['code'] == 0, smoke['log']
    drv = json.loads((smoke['out'] / 'chunk-driver.json').read_text())
    assert drv['units'] == ['gp', 'd1', 'snr10__r00', 'snr10__r01'] and drv['chunk'] == '0/43'
    assert drv['smoke'] is True and drv['mesh_M'] == SMOKE_CELLS and drv['exit_code'] == 0
    # the driver record keeps the file read (actual_path); since TASK-20261128-01 P2 (D1)
    # the unit manifests carry the judged pins only
    assert drv['pins'] == PINS_RUN and drv['host_label'] == 'owl'
    gp, gmeta = _load_unit(smoke['out'] / 'gp')
    assert gmeta['pins'] == PINS and gmeta['seeds'] is None and gmeta['smoke'] is True
    G = gp['G_P_true']
    assert maxrel(G, g_true_of(gp['K_rho'])) <= 1e-14
    d1, _ = _load_unit(smoke['out'] / 'd1')
    own = own_estimates(own_signal(G), np.zeros((2, N)))
    for k in ('E1', 'E2', 'E3', 'L_P'):
        assert maxrel(d1[k], own[k]) <= 1e-12, k
    for r in (0, 1):
        a, meta = _load_unit(smoke['out'] / f'snr10__r{r:02d}')
        assert meta['status'] == 'ok' and sorted(a) == meta['npz_keys']
        assert meta['seeds']['test_spawn_key'] == [r, 0]
        assert meta['seeds']['notest_spawn_key'] == [r, 1]
        assert meta['seeds']['entropy'] == 2026111201
        sb = own_sb(G[0], 10.0)
        assert rel(float(a['S_b']), sb) <= 1e-15
        test = own_signal(G) + own_background(sb, own_ss(2026111201, r, 0))
        notest = own_background(sb, own_ss(2026111201, r, 1))
        o = own_estimates(test, notest)
        for k in ESTIMATE_KEYS:
            assert maxrel(a[k], o[k]) <= 1e-9, (r, k)


# ===========================================================================
# RD-T12  record binding (skips without the gitignored 00runs/ records)
# ===========================================================================
REC_DATE = '2026-11-13'
REC_SUMMARY_SHA = '36edc06d61184a8b1d9e405a59cc392bd0bab745a78b5d635699a411511a84ff'
REC_TREE = '2b99a6e4bfed35d6957aff23eb68ee20396af59f'
REC_MAX_T = 1.9991272244747755


def _records():
    """The date directory holding rd-closed-loop/ and rc-model-M4096/, or None; probed at run
    time (MSRNOISE_RD_RECORD_ROOT: the date directory, an 00runs/ directory, or a tree)."""
    env = os.environ.get('MSRNOISE_RD_RECORD_ROOT')
    starts = [Path(env)] if env else [ROOT, *ROOT.parents]
    for p in starts:
        for r in (p, p / 'void' / REC_DATE, p / '00runs' / 'void' / REC_DATE):
            if readable_file(r / 'rd-closed-loop' / 'summary' / 'manifest.json') and \
                    readable_dir(r / 'rd-closed-loop' / 'units') and \
                    readable_dir(r / 'rc-model-M4096' / 'ker__P5__rT0p5__N4096'):
                return r
    return 'set' if env else None


@pytest.fixture(scope='module')
def rec():
    r = _records()
    if r == 'set':
        pytest.fail(f'MSRNOISE_RD_RECORD_ROOT={os.environ["MSRNOISE_RD_RECORD_ROOT"]!r} holds no '
                    f'rd-closed-loop/ with rc-model-M4096/; unset it to skip')
    if r is None:
        pytest.skip('the RD run of record (00runs/void/2026-11-13/rd-closed-loop) is absent')
    rd = r / 'rd-closed-loop'
    units = {}
    for d in sorted(p for p in (rd / 'units').iterdir() if p.is_dir() and
                    (p / 'manifest.json').is_file()):
        units[d.name] = _load_unit(d)
    s = rd / 'summary'
    return dict(root=r, rd=rd, units=units, rc=r / 'rc-model-M4096' / 'ker__P5__rT0p5__N4096',
                manifest=json.loads((s / 'manifest.json').read_text()),
                summ=json.loads((s / 'summary.json').read_text()),
                readings=json.loads((s / 'readings.json').read_text()))


def test_record_binding(rec):
    s = rec['rd'] / 'summary'
    assert _sha(s / 'manifest.json') == REC_SUMMARY_SHA
    man = rec['manifest']
    for name, sha in man['artifacts'].items():
        assert _sha(s / name) == sha
    assert man['tree'] == REC_TREE and man['dirty'] is False
    assert man['passed'] and man['of_record'] and man['overlap_passed']
    assert man['checks'] == dict(completeness=True, rc_identity=True, D1=True, D2=True)
    assert man['config']['sha256'] == CL_CFG_SHA_RECORD != _sha(CL_CFG)
    assert man['printed']['sha256'] == _sha(PRINTED)
    cfg = yaml.safe_load(CL_CFG.read_text())['rc_record']
    assert _sha(rec['rc'] / 'result.npz') == cfg['result_sha256']
    assert _sha(rec['rc'] / 'manifest.json') == cfg['manifest_sha256']
    assert sorted(rec['units']) == sorted(u['id'] for u in R.rd_plan())
    for rid, sha in rec['summ']['runs']['unit_manifests'].items():
        assert _sha(rec['rd'] / 'units' / rid / 'manifest.json') == sha
    drv = rec['summ']['driver']
    assert drv['blas_kernel'] == 'Haswell' and drv['gateway']['kernel_probed'] == 'Haswell'
    assert drv['gateway']['env_h8'] == '49819ede' and drv['tree'] == REC_TREE
    assert drv['host_label'].startswith('necluster worker ') and drv['smoke'] is False


def test_record_unit_pins_and_seeds(rec):
    plan = {u['id']: u for u in R.rd_plan()}
    for rid, (a, meta) in rec['units'].items():
        assert meta['pins'] == PINS_RECORD and meta['tree'] == REC_TREE and meta['status'] == 'ok'
        assert meta['mesh_M'] == 4096 and meta['smoke'] is False
        assert sorted(a) == meta['npz_keys']
        u = meta['unit']
        assert u == plan[rid]
        if u['kind'] == 'rep':
            seed = dict(STUDIES)[u['snr']]
            sr = meta['seeds']
            assert sr['entropy'] == seed == u['seed'] and sr['replicate'] == u['r']
            assert sr['test_spawn_key'] == [u['r'], 0] and sr['notest_spawn_key'] == [u['r'], 1]


def test_record_gp_and_rc_identity(rec):
    gp = rec['units']['gp'][0]
    K = gp['K_rho']
    assert list(gp['f_hz']) == [n / 40.0 for n in range(1, NH + 1)]
    assert maxrel(gp['G_P_true'], g_true_of(K)) <= 1e-14
    with np.load(rec['rc'] / 'result.npz') as z:
        fr, Kr = z['f_hz'], z['K_rho']
    for n in HN:
        i = int(np.flatnonzero(fr == n / 40.0)[0])
        assert K[n - 1] == Kr[i]                                    # bitwise, as recorded
    for i, snr in enumerate((10.0, 1.0)):
        assert rel(float(gp['S_b'][i]), own_sb(gp['G_P_true'][0], snr)) <= 1e-15
    assert float(gp['S_b'][0]) < S_N < float(gp['S_b'][1])          # eigh would swap at SNR 10
    assert gp['backward_error'].max() <= 1e-10 and gp['thermal_backward_error'].max() <= 1e-10
    for rid, (a, meta) in rec['units'].items():
        if meta['unit']['kind'] == 'rep':
            assert rel(float(a['S_b']), own_sb(gp['G_P_true'][0], meta['unit']['snr'])) <= 1e-15


def test_record_d1_own(rec):
    G = rec['units']['gp'][0]['G_P_true'][:6]
    d1 = rec['units']['d1'][0]
    hn = np.asarray(HN, float)
    assert maxrel(d1['L_P'], line_power(hn)) <= 1e-12
    for e in ('E2', 'E3'):
        assert maxrel(d1[e], G) <= 1e-10
    assert maxrel(d1['E1'], np.abs(G) ** 2) <= 1e-10
    K = rec['units']['gp'][0]['K_rho'][:6]
    for mod in (np.sqrt(d1['E1']), np.abs(d1['E2']), np.abs(d1['E3'])):
        v = mod / np.abs((A_V * VF_REF / P0) * K) * VF_REF
        assert np.abs(v / ALPHA0 - 1).max() <= 1e-10
    own = own_estimates(own_signal(rec['units']['gp'][0]['G_P_true']), np.zeros((2, N)))
    for k in ('E1', 'E2', 'E3', 'L_P'):
        assert maxrel(d1[k], own[k]) <= 1e-12, k


def test_record_d2_own(rec):
    g1 = rec['units']['gp'][0]['G_P_true'][0]
    ids = [f'snr10__r{r:02d}' for r in range(NREP)]
    E2 = np.asarray([rec['units'][i][0]['E2'][0] for i in ids])
    E3 = np.asarray([rec['units'][i][0]['E3'][0] for i in ids])
    dn = np.asarray([rec['units'][i][0]['delta_N'][0] for i in ids])
    sig = abs(g1) ** 2 * A ** 2 / (2 * math.pi ** 2)
    own = dict(Re_E2=own_t((E2 - g1).real), Im_E2=own_t((E2 - g1).imag),
               Re_E3=own_t((E3 - g1).real), Im_E3=own_t((E3 - g1).imag),
               E1_line=own_t(dn - sig))
    st = rec['summ']['checks']['D2']['statistics']
    for k, v in own.items():
        assert abs(st[k]['t'] - v) <= 1e-12, k
    m = max(abs(v) for v in own.values())
    assert abs(m - REC_MAX_T) <= 1e-9 and m <= SIDAK
    assert rec['readings']['readings']['d2_t'] == {k: st[k]['t'] for k in own}


def test_record_d3_own(rec):
    d3 = rec['readings']['readings']['D3']['studies']
    gp = rec['units']['gp'][0]
    K, G = gp['K_rho'], gp['G_P_true']
    for snr, seed in STUDIES:
        s = d3[f'snr{SNR_ID[snr]}']
        ids = [f'snr{SNR_ID[snr]}__r{r:02d}' for r in range(NREP)]
        st = {k: np.stack([rec['units'][i][0][k] for i in ids])
              for k in ('E1', 'E2', 'E3', 'delta_N', 'coherence')}
        assert s['seed'] == seed
        assert s['E1_difference_negative_fraction'] == [float(x) for x in
                                                         (st['delta_N'] < 0).mean(0)]
        for e in ('E1', 'E2', 'E3'):
            for j in range(6):
                v = st['E1'][:, j]
                mod = np.sqrt(v[v >= 0]) if e == 'E1' else np.abs(st[e][:, j])
                vr = mod / abs((A_V * VF_REF / P0) * K[j]) * VF_REF / ALPHA0
                row = s[e][j]
                assert row['n_used'] == mod.size
                assert rel(row['void_over_alpha0_mean'], vr.mean()) <= 1e-12
                assert rel(row['void_over_alpha0_sd'], vr.std(ddof=1)) <= 1e-12
                assert abs(row['modulus_bias'] - (np.mean(mod / abs(G[j])) - 1)) <= 1e-12
    # the reported numbers of the RD entry
    assert f"{d3['snr10']['E2'][0]['void_over_alpha0_mean']:.3f}" == '0.996'
    assert d3['snr1']['E1'][5]['n_used'] == 39


@pytest.mark.parametrize('rid', ['snr10__r00', 'snr1__r63'])
def test_record_replicate_resynthesized(rec, rid):
    """The stored estimates from the stored G_P and the own background law (the worker's
    Haswell kernel against this host's: within the card's overlap tolerance)."""
    gp = rec['units']['gp'][0]
    a, meta = rec['units'][rid]
    u = meta['unit']
    G = gp['G_P_true']
    sb = own_sb(G[0], u['snr'])
    test = own_signal(G) + own_background(sb, own_ss(u['seed'], u['r'], 0))
    notest = own_background(sb, own_ss(u['seed'], u['r'], 1))
    o = own_estimates(test, notest)
    for k in ESTIMATE_KEYS:
        assert maxrel(a[k], o[k]) <= 1e-9, k


def test_record_overlap_units(rec):
    ov = rec['rd'] / 'overlap'
    for rid in ('d1', 'snr10__r00', 'snr1__r40'):
        b, _ = _load_unit(ov / rid)
        a = rec['units'][rid][0]
        for e in ('E1', 'E2', 'E3'):
            assert maxrel(b[e], a[e]) <= 1e-9
    o = rec['summ']['overlap']
    assert o['passed'] and o['n_units'] == 129 and o['failures'] == []


def test_record_summary_rerun(rec, tmp_path):
    out = tmp_path / '00runs' / 'rerun'
    # completeness judges the unit pins against the config: the record's own, not the re-pinned file
    p = subprocess.run(['git', '-C', str(ROOT), 'show',
                        f'{REC_TREE}:configs/void/msre_void_closed_loop.yaml'],
                       capture_output=True, env={k: v for k, v in os.environ.items()
                                                 if not k.startswith('GIT_')})
    if p.returncode != 0:
        pytest.skip('the record tree is not in this checkout')
    assert hashlib.sha256(p.stdout).hexdigest() == CL_CFG_SHA_RECORD
    cfg = tmp_path / 'record_cfg.yaml'
    cfg.write_bytes(p.stdout)
    code = R.main(['closed-loop-summary', '--runs', str(rec['rd'] / 'units'), '--config', str(cfg),
                   '--rc-record', str(rec['rc']), '--overlap-runs', str(rec['rd'] / 'overlap'),
                   '--output-dir', str(out)])
    assert code == 0
    s = json.loads((out / 'summary.json').read_text())
    assert s['driver']['source'] == 'chunk-manifest.json'
    assert s['driver']['source_sha256'] == rec['summ']['driver']['source_sha256']
    assert s['overlap']['passed']
    new = json.loads((out / 'readings.json').read_text())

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
    walk(s['checks'], rec['summ']['checks'] | {'rc_identity': s['checks']['rc_identity']})


# ===========================================================================
# TASK-20261128-01 P2 (D1): unit pins without actual_path; old-form units still judged
# ===========================================================================
def test_rd_pins_judged_drops_only_actual_path():
    j = R._rd_pins_judged(PINS_RUN)
    assert j == PINS and set(j) == {'closed_loop_config', 'p5c_config', 'p5c_script'}
    assert all(set(v) == {'path', 'sha256'} for v in j.values())
    assert 'actual_path' in PINS_RUN['closed_loop_config']        # the input is not edited


def _old_form(runs, paths):
    runs = copy.deepcopy(runs)
    for (rid, r), p in zip(runs.items(), itertools.cycle(paths)):
        r['meta']['pins']['closed_loop_config']['actual_path'] = p
    return runs


def test_old_form_units_with_actual_path_pass_completeness(base_runs):
    """Records before D1 carry actual_path in every unit, a different one per site: the
    completeness check still passes (not judged)."""
    runs = _old_form(base_runs, ['configs/void/msre_void_closed_loop.yaml', '<repo>/x.yaml',
                                 '/scrubbed/copy.yaml'])
    res = evaluate(runs)
    assert res['checks']['completeness']['passed'], res['checks']['completeness']
    assert evaluate(base_runs)['checks']['completeness']['passed']     # the new form too


@pytest.mark.parametrize('how', ['path', 'sha256', 'p5c_script', 'p5c_config'])
def test_unit_pin_path_and_sha_still_judged_in_both_forms(base_runs, how):
    for old in (False, True):
        runs = _old_form(base_runs, ['a.yaml']) if old else copy.deepcopy(base_runs)
        pins = runs['snr10__r01']['meta']['pins']
        if how in ('path', 'sha256'):
            pins['closed_loop_config'][how] = 'other' if how == 'path' else '0' * 64
        else:
            pins[how]['sha256'] = '0' * 64
        assert not evaluate(runs)['checks']['completeness']['passed'], (how, old)


def test_pins_against_the_config_judged_on_old_and_new_forms(base_runs):
    """All units agree with each other but not with the config: fails in both forms."""
    for old in (False, True):
        runs = _old_form(base_runs, ['a.yaml']) if old else copy.deepcopy(base_runs)
        for r in runs.values():
            r['meta']['pins']['closed_loop_config']['path'] = 'configs/void/elsewhere.yaml'
        assert not evaluate(runs)['checks']['completeness']['passed'], old


def test_failed_probe_driver_record_fails_completeness(base_runs):
    """A driver record of TASK-20261128-01 P2 whose probe failed (blas_kernel null with a
    reason, blas_kernel_asked set) is failed as missing blas_kernel; the new form with a
    probed kernel passes."""
    drv = synth_driver()
    drv.update(blas_kernel='Haswell', blas_kernel_asked='native')
    assert evaluate(driver=drv)['checks']['completeness']['passed']
    drv.update(blas_kernel=None, blas_kernel_reason='the probe failed')
    assert not evaluate(driver=drv)['checks']['completeness']['passed']
