"""TASK-20261015-01 P9a: ``tools/surrogate_tfm.py``, the TRIGA diffusion
surrogate against the TFM-C R1 layer kernels (subcommands ``case``,
``surrogate``, ``compare``), as fixed by the card's "P9 addendum
(2026-11-11; planner, pre-results)" and the owner's rulings of 2026-11-11
(OQ-70 to OQ-75 defaults; option C: the case drops ``lambda_conventions``;
R-e uses K's band half-width, R-f takes the surrogate's per-decade K1 error
from P4c4's ``k1.json`` (m = 8), V3 counts ``production_own/nu`` as whole-core).

Written from the card text alone (the implementer's tool is imported, its
drivers and evidence never read). References are this module's own:

* the mapping tables typed from the addendum (layer i is the surrogate window
  [-40 + 6 i, -34 + 6 i] cm and TFM bins [100 i, 100 i + 100); D9 modes 22-32,
  detectors 11-21; core layers 3-9; the decade bands; the 2 % / 0.02 rad and
  10 % / 0.1 rad classes with inclusive edges);
* a synthetic 'z' surrogate set (12 regions on [-60, 62] cm, ten fuel layers
  with different nu_sigma_f, G = 2, C = 2, D != 1, k_FV = 1.75, far from 1)
  whose static production per layer, direct term and mapped block theta are
  derived here with numpy from the set's arrays, the state's phi0 and k, and
  the kernel's K (never through the tool's ``direct_term`` or ``map_surrogate``);
* a synthetic TFM layer run (the npz keys ``run_tfm`` writes, ids shuffled)
  whose reference is theta divided by exp(g + i phi) for DESIGNED log-gains
  g and phases phi per pair, band and normalization, so every class, band
  status, abs-max error and count is known by construction; its band
  half-width h is a designed multiple of |theta - ref|;
* a copy of the R1 case with dummy pinned inputs (the loader checks paths,
  not hashes), so ``case`` runs end to end in the default suite.

Default suite (no ``00runs/`` input; about 15 s): the mapping tables, the
direct term, the classes at their edges, the abs-max denominators, the
by-value omega grid, every judged check V1-V6 on constructed inputs, the
refusals, the exit codes, the append-only outputs, the written case loading
with ``config.load_tfm_case``, and the three commands end to end on the
synthetic world (the tool's pins patched to the synthetic files).

Records (skip when the main checkout's ``00runs/`` is absent; the root is
``$MSRNOISE_WP2_P9_RUNS`` or ``00runs/`` of this tree or of the main
checkout): the pins of the four plane sets and eight record kernels (set and
kernel sha256, forward m = 8), the real R1 case through ``case``, V5 from the
record kernel's R0 against R1 r2's static production, and the opt-in
``MSRNOISE_WP2_P9_FULL=1`` recompute of V1 and V2 on the CASMO-2 set of
record.

Mutants (the card's M1-M18 and the implementer's I1-I13) are killed in the
default suite except those named in the kill map at the end of this module:
the pins of M18 are killed by the record pins test and, by default, by the
constants test of ``SETS``.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from msrnoise import config
from msrnoise import surrogate as sg
from msrnoise.tfm import compare as C
from msrnoise.tfm.frequency import REPORTING_OMEGA
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools'/'surrogate_tfm.py'
RUNS_ENV = 'MSRNOISE_WP2_P9_RUNS'
FULL = os.environ.get('MSRNOISE_WP2_P9_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_WP2_P9_FULL=1')

_spec = importlib.util.spec_from_file_location('surrogate_tfm_under_test', TOOL)
T = importlib.util.module_from_spec(_spec)
sys.modules['surrogate_tfm_under_test'] = T
_spec.loader.exec_module(T)

# ---- the addendum's tables, typed here -------------------------------------------------
LAYER_WINDOWS = [(-40.0, -34.0), (-34.0, -28.0), (-28.0, -22.0), (-22.0, -16.0), (-16.0, -10.0),
                 (-10.0, -4.0), (-4.0, 2.0), (2.0, 8.0), (8.0, 14.0), (14.0, 20.0)]
BANDS = [(1e-2, 1e-1), (1e-1, 1e0), (1e0, 1e1), (1e1, 1e2), (1e2, 1e3), (1e3, 1e4)]
BAND_LABELS = ['1e-2..1e-1', '1e-1..1e0', '1e0..1e1', '1e1..1e2', '1e2..1e3', '1e3..1e4']
CORE = [3, 4, 5, 6, 7, 8, 9]
FINE, COARSE, DIFFERS = 'within 2 % and 0.02 rad', 'within 10 % and 0.1 rad', 'differs'
SLAB = 10
OM = np.asarray(REPORTING_OMEGA, dtype=float)
F = OM.size
EPS = float(np.finfo(float).eps)


def band_idx(lo, hi):
    return np.flatnonzero((OM >= lo) & (OM <= hi))


def exp_class(g, p):
    if g <= 2e-2 and p <= 2e-2:
        return FINE
    if g <= 1e-1 and p <= 1e-1:
        return COARSE
    return DIFFERS


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ======================================================================== tables
def test_mapping_tables_are_the_addenda():
    assert [tuple(w) for w in T.LAYERS] == LAYER_WINDOWS
    assert T.N_LAYERS == 10 and T.SLAB == 10 and T.N_MAP == 11
    assert T.BINS_PER_LAYER == 100 and T.N_BINS == 1000
    assert T.DET0 == 11 and T.MODE0 == 22                  # D9: modes 22-32, detectors 11-21
    assert tuple(T.CORE) == tuple(CORE)
    assert T.REGION_IDS == tuple(f'layer_{i}' for i in range(10))
    assert T.MODE_IDS == ('nu',) + tuple(f'nu_L{i}' for i in range(10))
    assert T.DET_ABS == ('production',) + tuple(f'production_L{i}' for i in range(10))
    assert T.DET_OWN == ('production_own',) + tuple(f'production_own_L{i}' for i in range(10))
    assert T.NORMS == ('own', 'absolute')
    assert T.PRIMARY == 'casmo-2' and T.M_CELLS == 8 and T.LEGS == ('native', 'haswell')
    assert (T.V1_RTOL, T.V1_R0_RTOL, T.V2_RTOL, T.V4_K_RTOL, T.V4_P_RTOL, T.V5_MAX) == (
        1e-10, 1e-14, 1e-13, 1e-8, 1e-12, 2e-2)
    assert T.V1_N_COMMON == 9
    assert T.CLASS_FINE == (2e-2, 2e-2) and T.CLASS_COARSE == (1e-1, 1e-1)
    assert T.CLASSES == (FINE, COARSE, DIFFERS)
    assert T.WALL_MAX_S == 3*3600.0 and T.RSS_MAX_B == 16e9


def test_region_bins_are_layer_blocks_of_the_flat_index():
    """d = ix + 10 (iy + 10 iz): layer iz is the bins [100 iz, 100 iz + 100); the slab is all."""
    for i in range(10):
        b = T.region_bins(i)
        assert b.tolist() == list(range(100*i, 100*i + 100))
    assert T.region_bins(SLAB).tolist() == list(range(1000))


def test_pinned_sets_and_kernels_are_the_cards():
    """Fact 1 of the addendum: P4c4 CASMO-2/-4/-8 m = 8 forward kernels on the P4c3 z plane
    sets (set sha256 prefixes 6395e95b, 6ab4242b, 928517af), P4b's record surrogate P3
    (c483c2f8), the primary's native kernel cff0afac; never an m = 4 or adjoint kernel."""
    assert list(T.SETS) == ['casmo-2', 'casmo-4', 'casmo-8', 'p4b_record_casmo-2']
    want = {'casmo-2': ('z_casmo-2', '6395e95b', 'casmo-2_m8_forward'),
            'casmo-4': ('z_casmo-4', '6ab4242b', 'casmo-4_m8_forward'),
            'casmo-8': ('z_casmo-8', '928517af', 'casmo-8_m8_forward')}
    for name, (setdir, pre, kname) in want.items():
        sdir, sha, kpath, kshas = T.SETS[name]
        assert sdir.endswith('2026-11-06/p4c3/plane_sets/' + setdir)
        assert sha.startswith(pre)
        assert kpath == '00runs/wp2_surrogate/2026-11-10/p4c4/{leg}/kernels/' + kname
        assert set(kshas) == {'native', 'haswell'} and kshas['native'] != kshas['haswell']
    assert T.SETS['casmo-2'][3]['native'].startswith('cff0afac')
    sdir, sha, kpath, _ = T.SETS['p4b_record_casmo-2']
    assert sdir.endswith('2026-10-20/p3/export_record/surrogate_z_casmo-2')
    assert sha.startswith('c483c2f8')
    assert kpath == '00runs/wp2_surrogate/2026-10-22/p4b/{leg}/kernels/casmo-2_m8_forward'
    for name, (_, sha, kpath, kshas) in T.SETS.items():
        assert 'm8_forward' in kpath and 'adjoint' not in kpath and '_m2_' not in kpath
        assert '_m4_' not in kpath
        assert len(sha) == 64 and all(len(v) == 64 for v in kshas.values())
    assert T.R1_CONFIG == 'configs/tfm/triga_p3_R1.yaml'
    assert T.R1_CONFIG_SHA256.startswith('054d0341')
    assert T.R1_R2_DIR == '00runs/tfm_c/2026-10-09/p7c-r1/r2/R1'
    assert T.R1_R2_NPZ_SHA256.startswith('67a2222c')


# ================================================================ classes (R-a)
@pytest.mark.parametrize('g,p,want', [
    (0.0, 0.0, FINE), (2e-2, 0.0, FINE), (0.0, 2e-2, FINE), (2e-2, 2e-2, FINE),
    (2.0000000000000004e-2, 0.0, COARSE), (0.0, 2.0000000000000004e-2, COARSE),
    (1.99e-2, 1.99e-2, FINE),
    (1e-1, 1e-1, COARSE), (1e-1, 0.0, COARSE), (0.0, 1e-1, COARSE),
    (1.0000000000000002e-1, 0.0, DIFFERS), (0.0, 1.0000000000000002e-1, DIFFERS),
    (5e-2, 5e-2, COARSE), (3.0, 0.0, DIFFERS), (0.0, 3.0, DIFFERS)])
def test_classify_edges_are_inclusive(g, p, want):
    assert T.classify(g, p, False) == want


def test_classify_nan_and_nonfinite_are_differs():
    assert T.classify(0.0, 0.0, True) == DIFFERS
    assert T.classify(math.nan, 0.0, False) == DIFFERS
    assert T.classify(0.0, math.inf, False) == DIFFERS


# ================================================================ abs-max errors
def test_abs_max_error_uses_the_abs_max_denominator():
    ref = -np.array([1.0, 2.0, 3.0])                      # all negative: ref.max() = -1
    assert T.abs_max_error(1.5*ref, ref) == pytest.approx(0.5, rel=1e-15)
    ref2 = np.array([-4.0, 1.0, 2.0])                     # signed max 2, abs max 4
    th2 = ref2 + np.array([0.0, 0.0, 1.0])
    assert T.abs_max_error(th2, ref2) == pytest.approx(0.25, rel=1e-15)
    z = np.array([-2.0 + 1.0j, 1.0 - 3.0j])
    assert T.abs_max_error(z*(1 + 0.1), z) == pytest.approx(0.1, rel=1e-14)


def test_abs_max_error_zero_denominator():
    assert T.abs_max_error(np.zeros(3), np.zeros(3)) == 0.0
    assert T.abs_max_error(np.array([0.0, 1e-30, 0.0]), np.zeros(3)) == math.inf


# ================================================================ pair readings (R-a, R-b)
def _complex_ref(rng, shape=(F,)):
    mag = rng.uniform(0.5, 2.0, shape)
    ph = rng.uniform(-3.0, 3.0, shape)                    # large phases: a conjugate is visible
    return mag*np.exp(1j*ph)


def _pair(rng, g, p, c=1.5):
    ref = _complex_ref(rng)
    theta = ref*np.exp(np.asarray(g) + 1j*np.asarray(p))
    h = c*np.abs(theta - ref)
    return theta, ref, h


def test_pair_reading_bands_classes_and_phase_sign():
    rng = np.random.default_rng(1)
    g = np.full(F, 0.005)
    p = np.full(F, 0.005)
    g[33] = 0.05            # 19.95 rad/s: band 1e1..1e2 only
    p[25] = 0.05            # 3.16 rad/s: band 1e0..1e1 only
    g[45] = -0.3            # 316 rad/s: band 1e2..1e3 only
    theta, ref, h = _pair(rng, g, p)
    out = T.pair_reading(theta, ref, h, OM)
    assert list(out) == BAND_LABELS
    for lab, (lo, hi) in zip(BAND_LABELS, BANDS):
        ix = band_idx(lo, hi)
        gm, pm = np.abs(g[ix]).max(), np.abs(p[ix]).max()
        r = out[lab]
        assert r['cls'] == exp_class(gm, pm), lab
        assert r['max_abs_log_gain'] == pytest.approx(gm, abs=1e-13)
        assert r['max_abs_phase_rad'] == pytest.approx(pm, abs=1e-13)
        assert r['exp_max_abs_log_gain'] == pytest.approx(math.exp(gm), rel=1e-13)
        assert r['nan'] is False
    assert out['1e1..1e2']['cls'] == COARSE and out['1e0..1e1']['cls'] == COARSE
    assert out['1e2..1e3']['cls'] == DIFFERS and out['1e-2..1e-1']['cls'] == FINE
    # the phase sign: a conjugated theta is not within 2 % of a complex reference
    conj = T.pair_reading(np.conj(theta), ref, h, OM)
    assert all(conj[lab]['cls'] == DIFFERS for lab in BAND_LABELS)


def test_pair_reading_flags_per_band():
    rng = np.random.default_rng(2)
    theta, ref, h = _pair(rng, np.full(F, 0.005), np.full(F, 0.005))
    out = T.pair_reading(theta, ref, h, OM)
    flagged = {lab for lab in BAND_LABELS if 'flag' in out[lab]}
    assert flagged == {'1e-2..1e-1', '1e0..1e1', '1e3..1e4'}
    assert 'below' in out['1e-2..1e-1']['flag'] and 'verified band' in out['1e-2..1e-1']['flag']
    assert '2.15e-2' in out['1e-2..1e-1']['flag']
    assert '4.24e-3' in out['1e0..1e1']['flag'] and 'no bound' in out['1e0..1e1']['flag']
    assert 'above' in out['1e3..1e4']['flag'] and 'K1 band' in out['1e3..1e4']['flag']


def test_pair_reading_band_status_with_designed_h():
    rng = np.random.default_rng(3)
    g = np.full(F, 0.01)
    theta, ref, _ = _pair(rng, g, np.zeros(F))
    d = np.abs(theta - ref)
    for c, inside in ((1.5, True), (0.5, False)):
        out = T.pair_reading(theta, ref, c*d, OM)
        for lab in BAND_LABELS:
            assert out[lab]['inside_band'] is inside
            assert out[lab]['max_diff_over_h'] == pytest.approx(1.0/c, rel=1e-13)
    # one point outside decides the band
    h = 1.5*d
    k = int(band_idx(10.0, 100.0)[3])
    h[k] = 0.9*d[k]
    out = T.pair_reading(theta, ref, h, OM)
    in_band = [lab for lab, (lo, hi) in zip(BAND_LABELS, BANDS) if lo <= OM[k] <= hi]
    for lab in BAND_LABELS:
        assert out[lab]['inside_band'] is (lab not in in_band)


def test_pair_reading_equality_is_inside_the_band():
    """|theta - ref| == h exactly (0.5 against 0.5): inside (R-b is <=)."""
    ref = np.ones(F, dtype=complex)
    theta = ref + 0.5
    out = T.pair_reading(theta, ref, np.full(F, 0.5), OM)
    assert all(out[lab]['inside_band'] is True for lab in BAND_LABELS)
    assert all(out[lab]['max_diff_over_h'] == 1.0 for lab in BAND_LABELS)
    out2 = T.pair_reading(theta, ref, np.full(F, np.nextafter(0.5, 0.0)), OM)
    assert all(out2[lab]['inside_band'] is False for lab in BAND_LABELS)


def test_pair_reading_zero_ref_is_counted_apart_as_differs():
    rng = np.random.default_rng(4)
    theta, ref, h = _pair(rng, np.full(F, 0.001), np.full(F, 0.001))
    k = 25                                                # 3.16 rad/s: band 1e0..1e1
    ref[k] = 0.0
    theta[k] = 0.0
    out = T.pair_reading(theta, ref, h, OM)
    assert out['1e0..1e1']['nan'] is True and out['1e0..1e1']['cls'] == DIFFERS
    assert all(out[lab]['nan'] is False and out[lab]['cls'] == FINE
               for lab in BAND_LABELS if lab != '1e0..1e1')
    theta2 = theta.copy()
    theta2[k] = 1e-3
    h2 = h.copy()
    h2[k] = 1e-4                                          # |theta - ref| = 1e-3 > h at the zero
    out2 = T.pair_reading(theta2, ref, h2, OM)
    assert out2['1e0..1e1']['nan'] is True and out2['1e0..1e1']['cls'] == DIFFERS
    assert out2['1e0..1e1']['inside_band'] is False


def test_pair_reading_k1_marks():
    rng = np.random.default_rng(5)
    th_f, rf_f, h = _pair(rng, np.full(F, 0.015), np.zeros(F))      # fine (2 %) everywhere
    k1b = {lab: dict(k1_e_max=0.001, k1_omegas=[1.0], unmeasured_above=False)
           for lab in BAND_LABELS}
    k1b['1e1..1e2'] = dict(k1_e_max=0.03, k1_omegas=[10.0], unmeasured_above=False)
    k1b['1e3..1e4'] = dict(k1_e_max=None, k1_omegas=[], unmeasured_above=True)
    k1b['1e0..1e1'] = dict(k1_e_max=0.015, k1_omegas=[1.0], unmeasured_above=False)
    out = T.pair_reading(th_f, rf_f, h, OM, k1b)
    assert 'k1_mark' not in out['1e-2..1e-1']
    assert 'k1_mark' not in out['1e0..1e1']                 # 0.015 < 0.02: not finer than K1
    assert 'finer than K1' in out['1e1..1e2']['k1_mark'] and '0.03' in out['1e1..1e2']['k1_mark']
    assert 'no K1 value' in out['1e3..1e4']['k1_mark']
    out0 = T.pair_reading(th_f, rf_f, h, OM, None)
    assert all('k1_mark' not in out0[lab] for lab in BAND_LABELS)
    th_d, rf_d, h_d = _pair(rng, np.full(F, 0.3), np.zeros(F))      # differs: never marked
    outd = T.pair_reading(th_d, rf_d, h_d, OM, k1b)
    assert all('k1_mark' not in outd[lab] for lab in BAND_LABELS)
    # the coarse class is compared with its own 0.1 edge
    th_c, rf_c, h_c = _pair(rng, np.full(F, 0.05), np.zeros(F))
    k1c = {lab: dict(k1_e_max=0.06, k1_omegas=[1.0], unmeasured_above=False)
           for lab in BAND_LABELS}
    outc = T.pair_reading(th_c, rf_c, h_c, OM, k1c)
    assert all(outc[lab]['cls'] == COARSE and 'k1_mark' not in outc[lab] for lab in BAND_LABELS)
    k1c['1e0..1e1']['k1_e_max'] = 0.12
    assert 'finer than K1' in T.pair_reading(th_c, rf_c, h_c, OM, k1c)['1e0..1e1']['k1_mark']


def test_k1_per_band_is_the_max_over_cases_and_closed_bands():
    def case(w, a, b):
        return f'omega={w} z_s=-15.0 group=0', dict(e_a=a, e_b=b, ref_u1e2_vs_u2e2=[0.0])
    cases = dict([case(0.01, [0.02, 0.005], [0.01]), case(0.01, [0.001], [0.015]),
                  case(0.1, [0.0145], [0.001]), case(1.0, [0.004], [0.001]),
                  case(10.0, [0.002], [0.00424]), case(100.0, [0.0008], [0.0009]),
                  case(1000.0, [0.0013], [0.0002])])
    cases['omega=0.01 z_s=-30.0 group=1'] = dict(e_a=[0.0207], e_b=[0.0206], ref_u1e2_vs_u2e2=[])
    k1 = {'meshes': {'8': {'cases': cases}, '4': {'cases': {
        'omega=1.0 z_s=0 group=0': dict(e_a=[9.0], e_b=[9.0])}}}}
    out = T.k1_per_band(k1)
    assert list(out) == BAND_LABELS
    assert out['1e-2..1e-1']['k1_e_max'] == 0.0207             # max over cases, e_a and e_b
    assert out['1e-2..1e-1']['k1_omegas'] == [0.01, 0.1]       # closed band: 0.1 is in both
    assert out['1e-1..1e0']['k1_e_max'] == 0.0145 and out['1e-1..1e0']['k1_omegas'] == [0.1, 1.0]
    assert out['1e0..1e1']['k1_e_max'] == 0.00424 and out['1e0..1e1']['k1_omegas'] == [1.0, 10.0]
    assert out['1e1..1e2']['k1_e_max'] == 0.00424 and out['1e1..1e2']['k1_omegas'] == [10.0, 100.0]
    assert out['1e2..1e3']['k1_e_max'] == 0.0013
    assert out['1e3..1e4']['k1_e_max'] == 0.0013 and out['1e3..1e4']['k1_omegas'] == [1000.0]
    assert [out[lab]['unmeasured_above'] for lab in BAND_LABELS] == [False]*5 + [True]


# ================================================================ mapped block (M1, M4, M5, M10, M11)
def test_map_surrogate_block_direct_term_and_normalization():
    rng = np.random.default_rng(6)
    Kf = rng.normal(size=(4, 22, 33)) + 1j*rng.normal(size=(4, 22, 33))
    R0 = rng.uniform(0.01, 3.0, size=22)
    D = rng.uniform(0.0, 1.0, size=(11, 11))                      # asymmetric
    th = T.map_surrogate(Kf, R0, D)
    assert set(th) == {'absolute', 'own', 'absolute_response', 'own_response'}
    for w in range(4):
        for d in range(11):
            for j in range(11):
                blk = Kf[w, 11 + d, 22 + j]
                assert th['absolute_response'][w, d, j] == blk
                assert th['absolute'][w, d, j] == pytest.approx(blk + D[d, j], rel=1e-15)
                assert th['own'][w, d, j] == pytest.approx((blk + D[d, j])/R0[11 + d], rel=1e-14)
                assert th['own_response'][w, d, j] == pytest.approx(blk/R0[11 + d], rel=1e-14)
    assert th['absolute'].dtype.kind == 'c'
    assert np.abs(th['absolute'].imag).max() > 0.1              # not conjugated, not real-cast
    assert np.array_equal(th['absolute'].imag, Kf[:, 11:22, 22:33].imag)


# ================================================================ TFM side
def test_tfm_direct_layers_and_slab():
    rng = np.random.default_rng(7)
    prod = rng.uniform(0.5, 2.0, size=(3, 1000))
    Dt = T.tfm_direct(prod)
    lay = [prod[:, 100*i:100*i + 100].sum(axis=1) for i in range(10)]
    tot = prod.sum(axis=1)
    for d in range(11):
        for j in range(11):
            if d < 10 and j < 10:
                want = lay[d] if d == j else np.zeros(3)
                steady = lay[d]
            elif d < 10:                                   # mode = whole core
                want, steady = lay[d], lay[d]
            elif j < 10:                                   # detector = whole core
                want, steady = lay[j], tot
            else:
                want, steady = tot, tot
            assert np.allclose(Dt['absolute'][:, d, j], want, rtol=1e-14, atol=0)
            assert np.allclose(Dt['own'][:, d, j], want/steady, rtol=1e-14, atol=0)
    assert Dt['own'][:, 4, 4].tolist() == [1.0]*3 and Dt['own'][:, 4, 5].tolist() == [0.0]*3
    assert np.array_equal(Dt['absolute'][:, 2, 7], np.zeros(3))
    assert np.allclose(Dt['own'][:, 10, 10], 1.0, rtol=1e-15)


def _ids():
    rng = np.random.default_rng(8)
    dets = ['births'] + list(T.DET_ABS) + list(T.DET_OWN)
    modes = ['src'] + list(T.MODE_IDS)
    return ([dets[i] for i in rng.permutation(len(dets))],
            [modes[i] for i in rng.permutation(len(modes))])


def _tag_z():
    """A fake npz mapping whose entries encode (kind, detector id, mode id)."""
    dets, modes = _ids()
    Dn, Mn, R = len(dets), len(modes), 2
    base = np.add.outer(np.arange(Dn)*1000.0, np.arange(Mn)*1.0)
    K = np.zeros((R, 3, Dn, Mn), dtype=complex)
    for r in range(R):
        K[r] = (r + 1)*1e6 + base[None, :, :]*(1 + 0j) + 1j*np.arange(3)[:, None, None]
    z = dict(detector_ids=np.array(dets), mode_ids=np.array(modes), K=K,
             stats_K_mean=(1 + 1j)*base[None].repeat(3, axis=0) + 0.1,
             stats_band_half_width=0.5*base[None].repeat(3, axis=0) + 0.2,
             stats_K_se=0.01*base[None].repeat(3, axis=0) + 0.3)
    return z, dets, modes, base


def test_tfm_block_locates_by_id_for_each_normalization():
    z, dets, modes, base = _tag_z()
    for norm, names in (('own', T.DET_OWN), ('absolute', T.DET_ABS)):
        tb = T.tfm_block(z, norm)
        for d in range(11):
            dn = names[1 + d] if d < 10 else names[0]
            for j in range(11):
                mn = T.MODE_IDS[1 + j] if j < 10 else T.MODE_IDS[0]
                b = base[dets.index(dn), modes.index(mn)]
                assert tb['mean'][2, d, j] == (1 + 1j)*b + 0.1
                assert tb['h'][2, d, j] == 0.5*b + 0.2
                assert tb['se'][2, d, j] == 0.01*b + 0.3
                assert tb['K'][0, 1, d, j] == 1e6 + b + 1j
                assert tb['K'][1, 2, d, j] == 2e6 + b + 2j
    assert T.tfm_block(z, 'own')['mean'].shape == (3, 11, 11)
    assert T.tfm_block(z, 'absolute')['K'].shape == (2, 3, 11, 11)
    # the layer detectors and modes are the layers' (i -> its own id), the slab the whole-core id
    tb = T.tfm_block(z, 'own')
    assert tb['det_index'][0] == dets.index('production_own_L0')
    assert tb['det_index'][9] == dets.index('production_own_L9')
    assert tb['det_index'][10] == dets.index('production_own')
    assert tb['mode_index'][3] == modes.index('nu_L3') and tb['mode_index'][10] == modes.index('nu')


def test_tfm_block_refuses_a_missing_id():
    z, dets, modes, _ = _tag_z()
    z2 = dict(z, detector_ids=np.array([d if d != 'production_own_L4' else 'x' for d in dets]))
    with pytest.raises(T.Refusal, match='missing'):
        T.tfm_block(z2, 'own')
    T.tfm_block(z2, 'absolute')                           # the other normalization is intact
    z3 = dict(z, mode_ids=np.array([m if m != 'nu_L7' else 'x' for m in modes]))
    with pytest.raises(T.Refusal, match='missing'):
        T.tfm_block(z3, 'absolute')


# ================================================================ readings (R-c, R-d, R-e, R-g)
def _designed_readings(rng):
    """theta/ref/h (F, 11, 11) for one normalization with designed (g, phi)."""
    g = np.full((F, 11, 11), 0.005)
    p = np.full((F, 11, 11), 0.005)
    g[33, 4, 4] = 0.05
    p[25, 5, 6] = 0.05
    g[45, 6, 6] = 0.3
    g[5, 3, 7] = -0.07
    g[15, 0, 0] = 0.5                  # layer 0: not core
    g[15, 4, 1] = 0.5                  # core detector, non-core mode: not core
    g[15, 1, 4] = 0.5                  # non-core detector
    g[15, 8, 8] = 0.015                # fine
    g[12, 10, 10] = 0.2                # slab pair: differs at 1.58e-1 ... band 1e-1..1e0
    ref = _complex_ref(rng, (F, 11, 11))
    theta = ref*np.exp(g + 1j*p)
    c = np.full((11, 11), 1.5)
    c[5, 5] = 0.5
    h = c[None]*np.abs(theta - ref)
    return theta, ref, h, g, p


def _expected_pairs(g, p):
    """class and maxima per pair and band, from the designed arrays."""
    out = {}
    for d in range(11):
        for j in range(11):
            for lab, (lo, hi) in zip(BAND_LABELS, BANDS):
                ix = band_idx(lo, hi)
                gm, pm = np.abs(g[ix, d, j]).max(), np.abs(p[ix, d, j]).max()
                out[d, j, lab] = (exp_class(gm, pm), gm, pm)
    return out


def test_readings_set_pairs_classes_and_counts():
    rng = np.random.default_rng(9)
    thA, rfA, hA, gA, pA = _designed_readings(rng)
    thB, rfB, hB, gB, pB = _designed_readings(rng)
    gB[:] = 0.04                                          # the other normalization: all coarse
    pB[:] = 0.001
    gB[33, 4, 4] = 0.2
    thB = rfB*np.exp(gB + 1j*pB)
    hB = 1.5*np.abs(thB - rfB)
    th = {'own': thA, 'absolute': thB}
    tf = {'own': dict(mean=rfA, h=hA), 'absolute': dict(mean=rfB, h=hB)}
    out = T.readings_set(th, tf, OM)
    assert set(out) == {'own', 'absolute'}
    for norm, (g, p) in (('own', (gA, pA)), ('absolute', (gB, pB))):
        exp = _expected_pairs(g, p)
        pairs = out[norm]['pairs']
        assert len(pairs) == 101 and 'slab/slab' in pairs
        for d in range(10):
            for j in range(10):
                pr = pairs[f'{d}/{j}']
                assert pr['diagonal'] == (d == j)
                assert pr['core'] == (d in CORE and j in CORE)
                for lab in BAND_LABELS:
                    cls, gm, pm = exp[d, j, lab]
                    assert pr['bands'][lab]['cls'] == cls, (norm, d, j, lab)
                    assert pr['bands'][lab]['max_abs_log_gain'] == pytest.approx(gm, abs=1e-12)
        sl = pairs['slab/slab']
        assert sl['diagonal'] is True
        for lab in BAND_LABELS:
            assert sl['bands'][lab]['cls'] == exp[10, 10, lab][0]
    # R-b: the pair (5, 5) of the own normalization has h = |theta - ref| / 2: outside everywhere
    own55 = out['own']['pairs']['5/5']['bands']
    assert all(own55[lab]['inside_band'] is False for lab in BAND_LABELS)
    assert all(own55[lab]['max_diff_over_h'] == pytest.approx(2.0, rel=1e-12)
               for lab in BAND_LABELS)
    assert all(out['own']['pairs']['4/5']['bands'][lab]['inside_band'] is True
               for lab in BAND_LABELS)


def test_reading_d_counts_core_pairs_only():
    rng = np.random.default_rng(10)
    thA, rfA, hA, gA, pA = _designed_readings(rng)
    th = {'own': thA, 'absolute': thA}
    tf = {'own': dict(mean=rfA, h=hA), 'absolute': dict(mean=rfA, h=hA)}
    rd = T.readings_set(th, tf, OM)['own']['R_d']
    exp = _expected_pairs(gA, pA)
    assert list(rd) == BAND_LABELS
    for lab in BAND_LABELS:
        for kind in ('diagonal', 'off_diagonal'):
            c = rd[lab][kind]
            assert c['n_pairs'] == (7 if kind == 'diagonal' else 42), (lab, kind)
            cnt = {k: 0 for k in (FINE, COARSE, DIFFERS)}
            for d in CORE:
                for j in CORE:
                    if (d == j) != (kind == 'diagonal'):
                        continue
                    cnt[exp[d, j, lab][0]] += 1
            assert [c[k] for k in (FINE, COARSE, DIFFERS)] == [cnt[k] for k in (FINE, COARSE, DIFFERS)]
            assert sum(c[k] for k in (FINE, COARSE, DIFFERS)) == c['n_pairs']
            assert c['n_nan'] == 0
        sb = rd[lab]['slab']
        assert sb['cls'] == exp[10, 10, lab][0]
    # layer 0 and the non-core pairs do not enter the counts: (0,0) differs at idx 15
    assert rd['1e-1..1e0']['diagonal'][DIFFERS] == 0         # (0,0) is the only differing diagonal
    assert rd['1e-1..1e0']['off_diagonal'][DIFFERS] == 0     # (4,1), (1,4) are not core


def test_reading_d_counts_nan_and_inside_apart():
    rng = np.random.default_rng(11)
    thA, rfA, hA, gA, pA = _designed_readings(rng)
    rfA = rfA.copy()
    thA = thA.copy()
    rfA[25, 4, 6] = 0.0                                    # a zero reference in a core pair
    thA[25, 4, 6] = 0.0
    th = {'own': thA, 'absolute': thA}
    tf = {'own': dict(mean=rfA, h=hA), 'absolute': dict(mean=rfA, h=hA)}
    rd = T.readings_set(th, tf, OM)['own']['R_d']
    assert rd['1e0..1e1']['off_diagonal']['n_nan'] == 1
    assert rd['1e0..1e1']['off_diagonal'][DIFFERS] >= 1
    assert rd['1e0..1e1']['diagonal']['n_nan'] == 0
    assert rd['1e-2..1e-1']['off_diagonal']['n_nan'] == 0
    assert rd['1e1..1e2']['diagonal']['inside_band'] == 6   # (5,5) is outside
    assert rd['1e1..1e2']['off_diagonal']['inside_band'] == 42


def test_r_c_abs_max_per_detector_on_the_core_modes_and_band():
    rng = np.random.default_rng(12)
    ref = _complex_ref(rng, (F, 11, 11))
    theta = ref*(1 + 0.001)
    big = band_idx(1e1, 1e2)[2]
    theta[big, 6, 4] = ref[big, 6, 4]*1.5                  # inside band 1e1..1e2, core mode
    theta[big, 6, 1] = ref[big, 6, 1]*9.0                  # non-core mode: not in R-c
    out_of_band = band_idx(1e3, 1e4)[3]
    theta[out_of_band, 7, 5] = ref[out_of_band, 7, 5]*3.0  # a different band
    theta[band_idx(1e2, 1e3)[1], 10, 10] = ref[band_idx(1e2, 1e3)[1], 10, 10]*1.25
    h = np.abs(theta - ref)
    rs = T.readings_set({'own': theta, 'absolute': theta},
                        {'own': dict(mean=ref, h=h), 'absolute': dict(mean=ref, h=h)}, OM)
    for norm in ('own', 'absolute'):
        rc = rs[norm]['R_c']
        for lab, (lo, hi) in zip(BAND_LABELS, BANDS):
            ix = band_idx(lo, hi)
            for d in range(10):
                num = np.abs(theta[ix][:, d, CORE] - ref[ix][:, d, CORE]).max()
                den = np.abs(ref[ix][:, d, CORE]).max()
                assert rc[lab][str(d)]['e'] == pytest.approx(num/den, rel=1e-12), (lab, d)
                assert rc[lab][str(d)]['core'] == (d in CORE)
            num = np.abs(theta[ix][:, 10, 10] - ref[ix][:, 10, 10]).max()
            den = np.abs(ref[ix][:, 10, 10]).max()
            assert rc[lab]['slab']['e'] == pytest.approx(num/den, rel=1e-12)
            assert rc[lab]['slab']['core'] is True
    rc = rs['own']['R_c']
    assert rc['1e1..1e2']['6']['e'] > 0.1 and rc['1e1..1e2']['6']['e'] < 0.5
    assert rc['1e0..1e1']['6']['e'] == pytest.approx(0.001, rel=1e-6)    # the 9x entry excluded


def test_response_reading_removes_the_direct_term_on_both_sides():
    rng = np.random.default_rng(13)
    ref = _complex_ref(rng, (F, 11, 11)) + 2.0
    R = 5
    Dt = {'own': rng.uniform(0.5, 1.0, size=(R, 11, 11)),
          'absolute': rng.uniform(0.05, 0.1, size=(R, 11, 11))}
    th, tf = {}, {}
    for norm in T.NORMS:
        mean = ref*(1.1 if norm == 'absolute' else 1.0)
        resp = mean - Dt[norm].mean(axis=0)[None]
        th[f'{norm}_response'] = resp*(1 + 0.004)           # fine everywhere
        tf[norm] = dict(mean=mean, h=np.full((F, 11, 11), 0.7))
    out = T.response_reading(th, tf, Dt, OM)
    assert set(out) == {'own', 'absolute', 'h'}
    for norm in T.NORMS:
        assert list(out[norm]) == [f'{d}/{d}' for d in CORE]
        for key, rd in out[norm].items():
            assert all(rd[lab]['cls'] == FINE for lab in BAND_LABELS), (norm, key)
            assert all(rd[lab]['max_abs_log_gain'] == pytest.approx(math.log(1.004), rel=1e-9)
                       for lab in BAND_LABELS)
    # h of the pair is K's band half-width (not recomputed): 0.7 against |d| ~ 0.004 |resp|
    assert all(out['own']['5/5'][lab]['inside_band'] for lab in BAND_LABELS)
    tf2 = {n: dict(v, h=np.full((F, 11, 11), 1e-9)) for n, v in tf.items()}
    out2 = T.response_reading(th, tf2, Dt, OM)
    assert not any(out2['own']['5/5'][lab]['inside_band'] for lab in BAND_LABELS)
    # a reference with the direct term left in (or a theta that has it) is not within 2 %
    th_bad = dict(th, own_response=th['own_response'] + Dt['own'].mean(axis=0)[None])
    bad = T.response_reading(th_bad, tf, Dt, OM)
    assert all(bad['own']['4/4'][lab]['cls'] != FINE for lab in BAND_LABELS)


def _hotelling_inputs(omega, R=5, seed=14):
    rng = np.random.default_rng(seed)
    n = omega.size
    th = {}
    tf = {}
    for norm in T.NORMS:
        ref = _complex_ref(rng, (n, 11, 11))
        rep = ref[None]*(1 + 0.01*(rng.normal(size=(R, n, 11, 11))
                                   + 1j*rng.normal(size=(R, n, 11, 11))))
        th[norm] = ref
        tf[norm] = dict(K=rep, mean=rep.mean(axis=0), h=np.ones((n, 11, 11)))
    return th, tf


def test_hotelling_is_reported_only_per_core_pair_at_the_gate_omegas():
    th, tf = _hotelling_inputs(OM)
    out = T.hotelling_reading(th, tf, OM)
    gate = C.GATE_OMEGA
    assert len(gate) == 13
    for norm in T.NORMS:
        h = out[norm]
        assert h['R'] == 5 and h['gated'] is False
        assert h['reported_only_reasons']
        assert np.allclose(h['gate_omega'], gate, rtol=1e-12) and h['gate_omega_missing'] == []
        assert len(h['per_observable']) == 49
        assert 'reported only' in h['note'] and 'no verdict' in h['note']
        for k, v in h['per_observable'].items():
            assert set(v) == {'gate_T2_max', 'n_rejected', 'T2_max_all'}
        assert not any(f'L{i}' in k.split('/')[0] for k in h['per_observable'] for i in (0, 1, 2))


def _my_t2(rep, ref):
    """Independent one-sample Hotelling T2 on (Re, Im): R d^T S^-1 d, S the ddof-1 sample
    covariance of the replicas, d = mean - ref (rep (R, n), ref (n,)); returns (n,)."""
    R, n = rep.shape
    out = np.empty(n)
    for i in range(n):
        xy = np.stack([rep[:, i].real, rep[:, i].imag])
        S = np.cov(xy, ddof=1)
        d = np.array([rep[:, i].mean().real - ref[i].real, rep[:, i].mean().imag - ref[i].imag])
        out[i] = R*d @ np.linalg.solve(S, d)
    return out


def test_hotelling_values_are_per_normalization_against_an_independent_t2():
    """REV-3fa65db-01 (mutant B32): each normalization's R-g reading is the Hotelling T2 of ITS
    own replicas and theta (own: K/R_d0 inputs, absolute: K's), not the other's."""
    th, tf = _hotelling_inputs(OM)
    out = T.hotelling_reading(th, tf, OM)
    assert np.allclose(OM[::5], C.GATE_OMEGA, rtol=1e-12) and OM[::5].size == 13
    gate = np.arange(0, OM.size, 5)
    mine = {}
    for norm in T.NORMS:
        for a, i in enumerate(CORE):
            for b, j in enumerate(CORE):
                rep = tf[norm]['K'][:, :, i, j]
                t2 = _my_t2(rep, th[norm][:, i, j])
                key = f'L{i}/L{j}'
                got = out[norm]['per_observable'][key]
                assert got['gate_T2_max'] == pytest.approx(t2[gate].max(), rel=1e-8), (norm, key)
                assert got['T2_max_all'] == pytest.approx(t2.max(), rel=1e-8), (norm, key)
                mine[norm, key] = t2[gate].max()
    # the two normalizations' inputs differ, so a swap is visible on every pair
    keys = [f'L{i}/L{j}' for i in CORE for j in CORE]
    assert all(abs(mine['own', k] - mine['absolute', k]) > 0.05*mine['own', k] for k in keys)
    # R-g's dict is keyed by normalization: swapping the two inputs swaps the readings
    sw = T.hotelling_reading({'own': th['absolute'], 'absolute': th['own']},
                             {'own': tf['absolute'], 'absolute': tf['own']}, OM)
    for k in keys:
        assert sw['own']['per_observable'][k]['gate_T2_max'] == \
            out['absolute']['per_observable'][k]['gate_T2_max']


def test_hotelling_locates_gate_omegas_by_value_on_another_grid():
    om = OM[1:]                                             # 0.01 rad/s dropped
    th, tf = _hotelling_inputs(om)
    out = T.hotelling_reading(th, tf, om)
    for norm in T.NORMS:
        assert out[norm]['gate_omega_missing'] == [0.01]
        assert len(out[norm]['gate_omega']) == 12
        assert out[norm]['gated'] is False


# ================================================================ omega by value (M12)
def test_common_omegas_by_value_never_by_index():
    rec = np.array([0.01, OM[5]*(1 + 5e-13), 0.5, OM[10], 3.7, OM[33]*(1 + 3e-9), OM[60]])
    pairs = T.common_omegas(rec, OM)
    assert pairs == [(0, 0), (1, 5), (3, 10), (6, 60)]      # 0.5, 3.7 and the 3e-9 are absent
    assert T.common_omegas(OM[[7, 9, 40]], OM) == [(0, 7), (1, 9), (2, 40)]
    assert T.common_omegas(OM, OM[::-1].copy()) == [(i, F - 1 - i) for i in range(F)]
    with pytest.raises(T.Refusal, match='more than once'):
        T.common_omegas([OM[4]], np.concatenate([OM, [OM[4]]]))
    assert T.common_omegas([], OM) == []


# ================================================================ V1 (M18's tie), V2
def _fake_kernel(omega, K, R0, sha='a'*64):
    return SimpleNamespace(omega_rad_s=np.asarray(omega), K=K, R0=R0, sha256=sha,
                           route='forward', labels={'operator': {'m': 8}})


def _v1_pair(seed=15, nrec=17):
    rng = np.random.default_rng(seed)
    idx = [0, 5, 10, 20, 25, 30, 40, 50, 60]
    rec_w = np.sort(np.concatenate([OM[idx], np.sqrt(OM[[1, 3, 8, 15, 22, 35, 45, 55]]
                                                     *OM[[2, 4, 9, 16, 23, 36, 46, 56]])]))
    new_w = OM
    Kn = rng.normal(size=(F, 22, 33)) + 1j*rng.normal(size=(F, 22, 33))
    R0 = rng.uniform(0.01, 2.0, size=22)
    rec_idx = [int(np.flatnonzero(np.abs(OM - w) <= 1e-12*w)[0]) if (np.abs(OM - w) <= 1e-12*w).any()
               else None for w in rec_w]
    Kr = rng.normal(size=(rec_w.size, 22, 33)) + 1j*rng.normal(size=(rec_w.size, 22, 33))
    for i, ri in enumerate(rec_idx):
        if ri is not None:
            Kr[i] = Kn[ri]
    return _fake_kernel(new_w, Kn, R0.copy()), _fake_kernel(rec_w, Kr, R0.copy()), rec_idx


def test_v1_tie_measure_and_tolerances():
    new, rec, rec_idx = _v1_pair()
    assert sum(r is not None for r in rec_idx) == 9
    v1 = T.v1_tie(new, rec)
    assert v1['passed'] is True and v1['n_common'] == 9 and v1['e_max'] == 0.0
    assert v1['R0_rel_max'] == 0.0 and v1['record_m'] == 8 and v1['record_route'] == 'forward'
    ci = [i for i, r in enumerate(rec_idx) if r is not None]
    # a perturbation of the compared block: e = max_j |dK| / max_j |K_rec| per (omega, detector)
    ri, d, j = ci[3], 14, 29
    den = np.abs(rec.K[ri, d, 22:33]).max()
    for rel, ok in ((0.5e-10, True), (2e-10, False)):
        rec2 = _fake_kernel(rec.omega_rad_s, rec.K.copy(), rec.R0.copy())
        rec2.K[ri, d, j] += rel*den
        v = T.v1_tie(new, rec2)
        assert v['passed'] is ok and v['e_max'] == pytest.approx(rel, rel=1e-6)
    # outside the block (flux detectors 0-10, absorption modes 0-21) it is not compared
    rec3 = _fake_kernel(rec.omega_rad_s, rec.K.copy(), rec.R0.copy())
    rec3.K[ci[0], 3, 5] *= 2.0              # flux detector, absorption mode
    rec3.K[ci[1], 14, 5] *= 2.0             # fission-rate detector, absorption mode
    rec3.K[ci[2], 3, 30] *= 2.0             # flux detector, fission mode
    v3 = T.v1_tie(new, rec3)
    assert v3['passed'] is True and v3['e_max'] == 0.0
    rec4 = _fake_kernel(rec.omega_rad_s, rec.K.copy(), rec.R0.copy())
    rec4.K[ci[2], 14, 30] *= 2.0            # fission-rate detector, fission mode: compared
    v4 = T.v1_tie(new, rec4)
    assert v4['passed'] is False and v4['e_max'] > 0.1


def test_v1_tie_perturbation_in_a_column_off_the_grid_is_not_compared():
    new, rec, rec_idx = _v1_pair()
    off = [i for i, r in enumerate(rec_idx) if r is None]
    rec2 = _fake_kernel(rec.omega_rad_s, rec.K.copy(), rec.R0.copy())
    rec2.K[off[2], 15, 25] *= 5.0                           # an omega not on the run grid
    assert T.v1_tie(new, rec2)['passed'] is True


def test_v1_tie_r0_and_common_count():
    new, rec, rec_idx = _v1_pair()
    for dd, rel, ok in ((2, 0.5e-14, True), (2, 2e-14, False), (20, 2e-14, False),
                        (15, 0.5e-14, True)):
        rec2 = _fake_kernel(rec.omega_rad_s, rec.K.copy(), rec.R0.copy())
        rec2.R0[dd] *= (1 + rel)
        v = T.v1_tie(new, rec2)
        assert v['passed'] is ok, (dd, rel)
    # fewer or more than 9 common omegas fails
    keep = [i for i, r in enumerate(rec_idx) if r is None or i % 2 == 0][:-2]
    rec3 = _fake_kernel(rec.omega_rad_s[keep], rec.K[keep], rec.R0.copy())
    v = T.v1_tie(new, rec3)
    assert v['n_common'] != 9 and v['passed'] is False
    new2 = _fake_kernel(OM[1:], new.K[1:], new.R0)           # the grid lacks 0.01: 8 common
    v2 = T.v1_tie(new2, rec)
    assert v2['n_common'] == 8 and v2['passed'] is False
    new3 = _fake_kernel(np.array([1.234, 5.678]), new.K[:2], new.R0)
    v3 = T.v1_tie(new3, rec)
    assert v3['n_common'] == 0 and v3['passed'] is False and v3['e_max'] == math.inf


def test_v2_direct_term_tolerances_and_zero_offdiagonals():
    rng = np.random.default_rng(16)
    R0 = rng.uniform(0.01, 0.3, size=11)
    D = np.zeros((11, 11))
    D[np.arange(11), np.arange(11)] = R0
    D[:10, SLAB] = R0[:10]
    D[SLAB, SLAB] = R0[SLAB]
    v = T.v2_direct(D, R0)
    assert v['passed'] is True and v['diag_rel_max'] == 0.0 and v['slab_rel_max'] == 0.0
    assert v['off_diagonal_abs_max'] == 0.0
    D2 = D.copy()
    D2[4, 4] = R0[4]*(1 + 5e-14)
    assert T.v2_direct(D2, R0)['passed'] is True
    D2[4, 4] = R0[4]*(1 + 3e-13)
    v = T.v2_direct(D2, R0)
    assert v['passed'] is False and v['diag_rel_max'] == pytest.approx(3e-13, rel=1e-2)
    D3 = D.copy()
    D3[2, 7] = 1e-300                                        # off-diagonal: exactly 0 required
    v = T.v2_direct(D3, R0)
    assert v['passed'] is False and v['off_diagonal_abs_max'] == 1e-300
    D4 = D.copy()
    D4[SLAB, SLAB] = R0[SLAB]*(1 + 3e-13)
    assert T.v2_direct(D4, R0)['passed'] is False
    D5 = D.copy()
    D5[6, SLAB] = R0[6]*(1 - 3e-13)
    assert T.v2_direct(D5, R0)['passed'] is False
    D6 = D.copy()
    D6[SLAB, 3] = 0.1                                        # a slab detector row on a layer mode
    assert T.v2_direct(D6, R0)['passed'] is True              # (not part of the V2 rule)


# ================================================================ V3, V4, V5, V6
def _gate_manifest(failed=None, over=None, passed=True):
    gates = {'backward_error': {'pass': True}, 'additivity': {'pass': True},
             'kernel_check': {'pass': True, 'per_replica': {}}}
    obs_all = ['production/nu', 'production_L3/nu_L3', 'production_own/nu',
               'production_own_L4/nu_L4', 'production_L3/nu']
    base = {o: 0.5 for o in obs_all}
    base.update(over or {})
    pr = {f'rep{r}': {'bands': [{'omega_max': 10.0, 'rtol': 1e-4,
                                 'per_observable_max_rel': {o: v*1e-4 for o, v in base.items()}},
                                {'omega_max': 100.0, 'rtol': 2e-3,
                                 'per_observable_max_rel': {o: v*2e-3 for o, v in base.items()}}]}
          for r in range(2)}
    gates['kernel_check'] = {'pass': not any(v > 1 for v in base.values()), 'per_replica': pr}
    for g in failed or []:
        gates[g]['pass'] = False
    return {'verification_passed': passed and not any(v > 1 for v in base.values())
            and not (failed or []), 'verification': {'gates': gates}}


def test_v3_exit_zero_passes():
    v = T.v3_tfm(_gate_manifest())
    assert v['passed'] is True and v['route'] == 'exit 0' and v['failed_gates'] == []


def test_v3_kernel_check_on_layer_observables_only_proceeds():
    for obs in ('production_L3/nu_L3', 'production_L3/nu', 'production_own_L4/nu_L4'):
        v = T.v3_tfm(_gate_manifest(over={obs: 3.0}))
        assert v['passed'] is True, obs
        assert v['failed_gates'] == ['kernel_check'] and 'OQ-73' in v['route']
        assert list(v['over_rtol']) == [obs] and v['production_nu_inside'] is True
        assert v['non_layer_over'] == []
        assert v['worst_over_rtol'][obs] == pytest.approx(3.0, rel=1e-12)


def test_v3_whole_core_observable_over_its_band_stops():
    """Owner 2026-11-11: production_own/nu counts as whole-core (OQ-73 cannot excuse it)."""
    for obs in ('production/nu', 'production_own/nu'):
        man = _gate_manifest(over={obs: 1.5, 'production_L3/nu_L3': 3.0})
        v = T.v3_tfm(man)
        assert v['passed'] is False, obs
        assert 'outside the OQ-73 case' in v['route']
        assert obs in v['non_layer_over']
    v = T.v3_tfm(_gate_manifest(over={'production/nu': 1.5}))
    assert v['passed'] is False and v['production_nu_inside'] is False


def test_v3_another_failed_gate_stops():
    v = T.v3_tfm(_gate_manifest(failed=['additivity']))
    assert v['passed'] is False and v['failed_gates'] == ['additivity']
    assert 'other than kernel_check' in v['route']
    man = _gate_manifest(over={'production_L3/nu_L3': 3.0})
    man['verification']['gates']['backward_error']['pass'] = False
    v = T.v3_tfm(man)
    assert v['passed'] is False and v['failed_gates'] == ['backward_error', 'kernel_check']
    man = _gate_manifest()
    man['verification_passed'] = False                        # no named failed gate: not a pass
    assert T.v3_tfm(man)['passed'] is False
    assert T.v3_tfm({})['passed'] is False


def test_v3_needs_production_nu_in_the_check():
    man = _gate_manifest(over={'production_L3/nu_L3': 3.0})
    for pr in man['verification']['gates']['kernel_check']['per_replica'].values():
        for b in pr['bands']:
            b['per_observable_max_rel'].pop('production/nu')
    assert T.v3_tfm(man)['passed'] is False


def _v4_arrays(labels, rng, F_=7, Rn=len(['a', 'b', 'c'])):
    dets, modes = ['births', 'production', 'x'], ['src', 'nu']
    K = rng.normal(size=(len(labels), F_, 3, 2)) + 1j*rng.normal(size=(len(labels), F_, 3, 2))
    prod = rng.uniform(0.5, 2.0, size=(len(labels), 40))
    return dict(replica_labels=np.array(labels), detector_ids=np.array(dets),
                mode_ids=np.array(modes), K=K, static_production_per_bin=prod)


def test_v4_matches_replicas_by_label_and_tolerances():
    rng = np.random.default_rng(17)
    z = _v4_arrays(['seedA', 'seedB', 'seedC'], rng)
    perm = [2, 0, 1]
    r2 = dict(z, replica_labels=z['replica_labels'][perm], K=z['K'][perm],
              static_production_per_bin=z['static_production_per_bin'][perm])
    v = T.v4_tie(z, r2)
    assert v['passed'] is True and v['K_rel_max'] == 0.0 and v['P_rel_max'] == 0.0
    assert set(v['per_replica']) == {'seedA', 'seedB', 'seedC'}
    # position matching would pair different replicas: the arrays differ replica to replica
    assert not np.allclose(z['K'][0], r2['K'][0])
    r2b = dict(r2, K=r2['K']*(1 + 5e-9))
    assert T.v4_tie(z, r2b)['passed'] is True
    r2c = dict(r2, K=r2['K']*(1 + 3e-8))
    v = T.v4_tie(z, r2c)
    assert v['passed'] is False and v['K_rel_max'] == pytest.approx(3e-8, rel=1e-6)
    r2d = dict(r2, static_production_per_bin=r2['static_production_per_bin']*(1 + 5e-13))
    assert T.v4_tie(z, r2d)['passed'] is True
    r2e = dict(r2, static_production_per_bin=r2['static_production_per_bin']*(1 + 3e-12))
    v = T.v4_tie(z, r2e)
    assert v['passed'] is False and v['P_rel_max'] == pytest.approx(3e-12, rel=1e-3)
    # only the (production, nu) element is compared; K elsewhere is free
    r2f = dict(r2, K=r2['K'].copy())
    r2f['K'][:, :, 0, :] = 99.0
    r2f['K'][:, :, :, 0] = -3.0
    assert T.v4_tie(z, r2f)['passed'] is True
    r2g = dict(r2, replica_labels=np.array(['seedA', 'seedB', 'other']))
    v = T.v4_tie(z, r2g)
    assert v['passed'] is False and 'labels differ' in v['reason']


def test_v4_relative_measure_is_abs_max_over_the_omegas():
    rng = np.random.default_rng(18)
    z = _v4_arrays(['a', 'b'], rng)
    r2 = {k: np.array(v, copy=True) for k, v in z.items()}
    r2['K'][0, 3, 1, 1] += 2e-9*np.abs(z['K'][0, :, 1, 1]).max()
    v = T.v4_tie(z, r2)
    assert v['per_replica']['a']['K_rel'] == pytest.approx(2e-9, rel=1e-6)
    assert v['per_replica']['b']['K_rel'] == 0.0 and v['passed'] is True


def test_layer_shares_and_v5_mapping():
    rng = np.random.default_rng(19)
    shares = np.array([2.9e-4, 8.2e-4, 2.1e-3, 0.061, 0.154, 0.192, 0.196, 0.184, 0.133, 0.076])
    prod = np.zeros((4, 1000))
    for r in range(4):
        sc = shares*(1 + 0.2*rng.uniform(-1, 1, 10))
        for i in range(10):
            prod[r, 100*i:100*i + 100] = sc[i]/100*rng.uniform(0.5, 1.5, 100)
    prod = prod*rng.uniform(0.9, 1.1, size=(4, 1))
    got = T.layer_shares(prod)
    want = np.mean([[prod[r, 100*i:100*i + 100].sum()/prod[r].sum() for i in range(10)]
                    for r in range(4)], axis=0)
    assert np.allclose(got, want, rtol=1e-13, atol=0) and abs(got.sum() - 1) < 1e-13
    assert not np.allclose(got, got[::-1])
    # V5: the denominator is the largest share, not the layer's own
    P = np.array(shares)
    R0 = np.concatenate([P*(1 + 0.0), [1.0]])
    assert T.v5_mapping(R0, P)['passed'] is True and T.v5_mapping(R0, P)['e'] == 0.0
    R0b = R0.copy()
    R0b[0] = P[0]*1.5                                        # 50 % off on a tiny layer: 1.4e-4 of max
    v = T.v5_mapping(R0b, P)
    assert v['passed'] is True and v['e'] == pytest.approx(0.5*P[0]/P.max(), rel=1e-12)
    R0c = R0.copy()
    R0c[6] = P[6] + 0.025*P.max()                            # 2.5 % of the max
    v = T.v5_mapping(R0c, P)
    assert v['passed'] is False and v['e'] == pytest.approx(0.025, rel=1e-9)
    R0d = R0.copy()
    R0d[6] = P[6] + 0.0125*P.max()
    assert T.v5_mapping(R0d, P)['passed'] is True
    # the planner's probe: a shift by one layer reads 0.466
    shifted = np.concatenate([np.roll(P, 1), [1.0]])
    v = T.v5_mapping(shifted, P)
    assert v['passed'] is False and v['e'] > 0.1
    rev = np.concatenate([P[::-1], [1.0]])
    assert T.v5_mapping(rev, P)['passed'] is False


def test_v6_grid_bitwise_reporting_and_check_grids():
    ok = T.v6_grid(OM.copy(), OM.copy())
    assert ok['passed'] is True and ok['tfm_equals_reporting'] and ok['surrogate_equals_tfm']
    w = OM.copy()
    w[17] *= (1 + 1e-13)                                     # inside check_grids' 1e-12, not bitwise
    for a, b in ((w, w), (OM, w), (w, OM)):
        v = T.v6_grid(a, b)
        assert v['passed'] is False
    assert T.v6_grid(w, OM)['tfm_equals_reporting'] is False
    assert T.v6_grid(OM, w)['surrogate_equals_tfm'] is False
    v = T.v6_grid(OM[:-1].copy(), OM.copy())                 # length mismatch: check_grids refuses
    assert v['passed'] is False and isinstance(v['check_grids'], str)
    w2 = OM.copy()
    w2[3] *= 1.001
    assert T.v6_grid(OM, w2)['passed'] is False


# ================================================================ jsonable, append-only
def test_jsonable_and_append_only_helpers(tmp_path):
    obj = dict(a=np.float64(1.5), b=np.arange(3), c=np.bool_(True), d=complex(1, -2),
               e=float('nan'), f=float('inf'), g=(1, np.int64(2)), h={'x': np.array([[1.0]])})
    j = T.jsonable(obj)
    assert j == dict(a=1.5, b=[0, 1, 2], c=True, d=[1.0, -2.0], e='nan', f='inf', g=[1, 2],
                     h={'x': [[1.0]]})
    p = tmp_path/'r.json'
    T.write_json(p, obj)
    assert json.loads(p.read_text())['e'] == 'nan'
    assert not (tmp_path/'r.json.part').exists()
    before = p.read_bytes()
    with pytest.raises(T.Refusal, match='append-only'):
        T.write_json(p, {'z': 1})
    assert p.read_bytes() == before
    d = T.fresh_dir(tmp_path/'new'/'deep')
    assert d.is_dir()
    with pytest.raises(T.Refusal, match='append-only'):
        T.fresh_dir(tmp_path/'new'/'deep')


# ======================================================================== the case
R1_TEXT = (ROOT/'configs'/'tfm'/'triga_p3_R1.yaml').read_text()


def _paths_of(doc):
    src = doc['source']
    out = [x['path'] for x in src['replicas']] + [x['path'] for x in src['fixed_source']['replicas']]
    out += [x['path'] for x in src['gate_records']]
    out += [x['path'] for x in doc['reporting']['cross_mesh']['fixed_source']['replicas']]
    return out


@pytest.fixture(scope='module')
def r1_world(tmp_path_factory):
    """A copy of the R1 case under <root>/configs/tfm with dummy pinned inputs."""
    root = tmp_path_factory.mktemp('r1root')
    cfg = root/'configs'/'tfm'/'triga_p3_R1.yaml'
    cfg.parent.mkdir(parents=True)
    cfg.write_text(R1_TEXT)
    doc = yaml.safe_load(R1_TEXT)
    for p in _paths_of(doc):
        q = (cfg.parent/p).resolve()
        if q.suffix == '.json':
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text('{}')
        else:
            q.mkdir(parents=True, exist_ok=True)
    reg = (cfg.parent/doc['reporting']['register']['path']).resolve()
    reg.parent.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(root=root, cfg=cfg, doc=doc, sha=hashlib.sha256(cfg.read_bytes()).hexdigest())


def _norm_paths(block, base):
    """Resolve every 'path' of a pinned block against base (for comparing the case's rewritten
    relative paths with the R1 config's)."""
    b = copy.deepcopy(block)

    def walk(x):
        if isinstance(x, dict):
            if 'path' in x and 'sha256' in x:
                x['path'] = str(Path(os.path.normpath(Path(base)/x['path'])))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(b)
    return b


def test_case_document_is_r1_restricted_with_layer_blocks(r1_world, tmp_path):
    r1 = yaml.safe_load(R1_TEXT)
    out = tmp_path/'o'
    out.mkdir()
    doc = T.case_document(r1, r1_world.cfg.parent, out)
    assert doc['name'] == 'triga_p3_R1_layers'
    # copied blocks equal R1's (paths compared after resolution)
    assert _norm_paths(doc['source'], out) == _norm_paths(
        {k: r1['source'][k] for k in ('kind', 'mesh', 'replicas', 'fixed_source', 'gate_records')},
        r1_world.cfg.parent)
    assert doc['frequency'] == r1['frequency'] and doc['threads'] == r1['threads'] == 12
    assert doc['operator'] == r1['operator']
    assert doc['verification']['max_backward_error'] == r1['verification']['max_backward_error']
    assert doc['reporting']['statistics'] == r1['reporting']['statistics']
    assert doc['reporting']['static_products'] is True
    assert set(doc['reporting']) == {'statistics', 'static_products'}
    # left out
    for k in ('variants', 'systematics', 'cross_mesh', 'spatial', 'wp5', 'claim_rule', 'register'):
        assert k not in doc and k not in doc['reporting']
    assert set(doc) == {'name', 'description', 'source', 'frequency', 'threads', 'operator',
                        'regions', 'modes', 'detectors', 'verification', 'reporting', 'outputs'}
    # regions, modes, detectors
    assert [r['id'] for r in doc['regions']] == [f'layer_{i}' for i in range(10)]
    assert [r['bin_range'] for r in doc['regions']] == [[100*i, 100*i + 100] for i in range(10)]
    assert [m['id'] for m in doc['modes']] == ['nu'] + [f'nu_L{i}' for i in range(10)]
    assert doc['modes'][0] == dict(id='nu', kind='production_scaling')
    for i, m in enumerate(doc['modes'][1:]):
        assert m == dict(id=f'nu_L{i}', kind='production_scaling', region=f'layer_{i}')
    dets = {d['id']: d for d in doc['detectors']}
    assert len(doc['detectors']) == 22
    for norm, pre in (('absolute', 'production'), ('own', 'production_own')):
        assert dets[pre] == dict(id=pre, kind='production', normalize=norm,
                                 delayed_production='fission')
        for i in range(10):
            assert dets[f'{pre}_L{i}'] == dict(id=f'{pre}_L{i}', kind='production',
                                               region=f'layer_{i}', normalize=norm,
                                               delayed_production='fission')
    ident = doc['verification']['identity']
    assert 'lambda_conventions' not in ident                  # owner 2026-11-11, option C
    assert ident['pk']['modes'] == ['nu'] and ident['pk']['detectors'] == ['production']
    assert ident['pk']['omega_max'] == 10.0 and ident['pk']['rtol'] == 2e-3
    assert ident['additivity']['partitions'] == [dict(
        total='nu', parts=[f'nu_L{i}' for i in range(10)])]
    assert ident['additivity']['rtol'] == 1e-13
    for k in ('gate_record', 'parameters_rtol', 'k_rtol', 'k_over_sum_M_atol', 'residue',
              'kernel_check', 'no_kernel_share_max'):
        assert ident[k] == r1['verification']['identity'][k]
    assert r1['verification']['identity']['lambda_conventions']       # R1 has it: dropped, not absent
    assert r1['verification']['identity']['pk']['modes'] == ['nu', 'src']   # and R1's pk untouched
    assert doc['outputs'] == dict(format='npz', dir='00runs/tfm_c/triga_p3_R1_layers')


def test_case_document_rewrites_paths_relative_to_the_new_file(r1_world, tmp_path):
    r1 = yaml.safe_load(R1_TEXT)
    out = tmp_path/'deep'/'er'/'o'
    out.mkdir(parents=True)
    doc = T.case_document(r1, r1_world.cfg.parent, out)
    for p, q in zip(_paths_of(r1)[:5], [x['path'] for x in doc['source']['replicas']]):
        assert not Path(q).is_absolute()
        assert (out/q).resolve() == (r1_world.cfg.parent/p).resolve()
    for x in doc['source']['gate_records'] + doc['source']['fixed_source']['replicas']:
        assert (out/x['path']).resolve().exists()
    # an absolute pinned path is kept pointing at the same file
    r1b = copy.deepcopy(r1)
    abs_path = str((r1_world.cfg.parent/r1['source']['replicas'][0]['path']).resolve())
    r1b['source']['replicas'][0]['path'] = abs_path
    docb = T.case_document(r1b, r1_world.cfg.parent, out)
    assert (out/docb['source']['replicas'][0]['path']).resolve() == Path(abs_path).resolve()
    # a missing pinned input is refused
    r1c = copy.deepcopy(r1)
    r1c['source']['replicas'][1]['path'] = '../../00runs/nowhere/export'
    with pytest.raises(T.Refusal, match='does not exist'):
        T.case_document(r1c, r1_world.cfg.parent, out)


def test_case_cli_writes_a_loadable_case_and_records(r1_world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(T, 'R1_CONFIG_SHA256', r1_world.sha)
    out = tmp_path/'case'
    code = T.main(['case', '--output-dir', str(out), '--root', str(r1_world.root)])
    assert code == 0, capsys.readouterr()
    assert sorted(p.name for p in out.iterdir()) == ['case.json', 'case.yaml', 'manifest.json']
    text = (out/'case.yaml').read_text()
    loaded = config.load_tfm_case(out/'case.yaml')
    assert loaded['name'] == 'triga_p3_R1_layers'
    rec = json.loads((out/'case.json').read_text())
    assert rec['load_tfm_case']['sha256'] == loaded['sha256']
    assert rec['load_tfm_case']['physics_sha256'] == loaded['physics_sha256']
    assert rec['case_yaml_sha256'] == hashlib.sha256(text.encode()).hexdigest()
    assert rec['r1_config_sha256'] == r1_world.sha
    assert 'lambda_conventions' in ' '.join(rec['copied']) and 'dropped' in ' '.join(rec['copied'])
    assert rec['new']['regions'] == [f'layer_{i}' for i in range(10)]
    assert 'variants' in rec['left_out'] and 'reporting.systematics' in rec['left_out']
    assert 'reporting.register' in rec['left_out'] and 'reporting.cross_mesh' in rec['left_out']
    assert 'regions' not in rec['left_out']
    man = json.loads((out/'manifest.json').read_text())
    assert man['verdict'] == dict(passed=True, exit_code=0)
    assert man['case_sha256'] == loaded['sha256']
    assert set(man['artifacts_sha256']) == {'case.json', 'case.yaml'}
    for name, sha in man['artifacts_sha256'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == sha
    assert 'common-cause comparison of two reductions of one CE model' in man['wording']
    assert 'not a validation' in man['wording']
    # signed exponents: PyYAML would read 1.0e3 back as a string
    assert not re.search(r'(?<![0-9A-Za-z_.])[0-9]+\.[0-9]+[eE][0-9]', text)
    assert yaml.safe_load(text)['frequency']['min'] == 1.0e-2
    resolved = loaded['resolved_config']
    assert [m['id'] for m in resolved['modes']][0] == 'nu'
    # append-only: a second run into the same directory is refused and changes nothing
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert T.main(['case', '--output-dir', str(out), '--root', str(r1_world.root)]) == 2
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_case_cli_refuses_a_pin_mismatch_a_missing_config_and_missing_inputs(
        r1_world, tmp_path, monkeypatch, capsys):
    out = tmp_path/'c1'
    other = tmp_path/'other'
    (other/'configs'/'tfm').mkdir(parents=True)
    (other/'configs'/'tfm'/'triga_p3_R1.yaml').write_text(R1_TEXT + '# edited\n')
    assert T.main(['case', '--output-dir', str(out), '--root', str(other)]) == 2
    assert 'is not the pinned' in capsys.readouterr().err and not out.exists()
    assert T.R1_CONFIG_SHA256 == r1_world.sha                 # the repository copy is the pin
    monkeypatch.setattr(T, 'R1_CONFIG_SHA256', r1_world.sha)
    assert T.main(['case', '--output-dir', str(tmp_path/'c2'), '--root', str(tmp_path)]) == 2
    assert 'is missing' in capsys.readouterr().err
    bare = tmp_path/'bare'
    (bare/'configs'/'tfm').mkdir(parents=True)
    (bare/'configs'/'tfm'/'triga_p3_R1.yaml').write_text(R1_TEXT)
    assert T.main(['case', '--output-dir', str(tmp_path/'c3'), '--root', str(bare)]) == 2
    assert 'does not exist' in capsys.readouterr().err
    assert not (tmp_path/'c3'/'manifest.json').exists()


def test_case_yaml_reads_back_with_signed_exponents():
    doc = {'x': 1.0e+16, 'y': [1.0e-5, 2.5e+3], 'z': {'w': 1.0e-12}}
    text = T.case_yaml(doc)
    assert yaml.safe_load(text) == doc
    assert text.startswith('# Generated by tools/surrogate_tfm.py case')


# ======================================================================== CLI basics
def test_main_usage_errors_exit_two_and_help_zero(capsys):
    assert T.main([]) == 2
    assert T.main(['bogus']) == 2
    assert T.main(['surrogate', '--output-dir', 'x', '--tfm-run', 'y']) == 2      # no --leg
    assert T.main(['surrogate', '--output-dir', 'x', '--tfm-run', 'y', '--leg', 'avx']) == 2
    assert T.main(['compare', '--output-dir', 'x']) == 2
    assert T.main(['--help']) == 0
    capsys.readouterr()


def test_check_leg_against_openblas_coretype(monkeypatch):
    monkeypatch.delenv('OPENBLAS_CORETYPE', raising=False)
    T.check_leg('native')
    with pytest.raises(T.Refusal, match='needs OPENBLAS_CORETYPE=Haswell'):
        T.check_leg('haswell')
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    T.check_leg('haswell')
    with pytest.raises(T.Refusal, match='needs OPENBLAS_CORETYPE unset'):
        T.check_leg('native')
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'SkylakeX')
    with pytest.raises(T.Refusal):
        T.check_leg('haswell')
    with pytest.raises(T.Refusal):
        T.check_leg('native')
    monkeypatch.setenv('OPENBLAS_CORETYPE', '')
    T.check_leg('native')                                       # an empty value reads as unset


# ======================================================================== the synthetic world
PROFILE = np.array([0.5, 0.8, 1.0, 1.2, 1.3, 1.3, 1.2, 1.1, 0.9, 0.6])
ME = {'delta_rho_pcm': 2726.214539249949, 'reading': 'synthetic stated model error'}
N_REG, CELLS = 12, 8


def _prov() -> dict:
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp')], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


def make_set(scale: float = 1.0, z_lo: float = -60.0, profile=PROFILE) -> sg.SurrogateSet:
    """Reflector [-60, -40] | ten fuel layers of 6 cm | reflector [20, 62], G = 2, C = 2, D != 1."""
    w = np.array([20.0] + [6.0]*10 + [42.0])
    R_ = N_REG
    fuel = np.array([0] + [1]*10 + [0], bool)
    D = np.tile([1.4, 0.42], (R_, 1))
    D[~fuel] = [1.15, 0.25]
    D[:, 0] *= np.linspace(0.97, 1.03, R_)
    v = np.tile([1.6e+7, 3.1e+5], (R_, 1))
    sa = np.tile([2.4e-3, 6.0e-2], (R_, 1))
    sa[~fuel] = [4.0e-4, 1.9e-2]
    ns = np.zeros((R_, 2))
    ns[1:11, 0] = 3.4e-3*profile*scale
    ns[1:11, 1] = 1.05e-1*profile*scale
    sc = np.zeros((R_, 2, 2))
    sc[:, 1, 0] = 1.9e-2
    sc[~fuel, 1, 0] = 4.3e-2
    sc[:, 0, 1] = 2.0e-5
    chi = np.tile([0.975, 0.025], (R_, 1))
    arrays = dict(
        D=D, v=v, sigma_a=sa, sigma_t=sa + sc.sum(axis=1), nu_sigma_f=ns, chi_prompt=chi,
        scatter=sc, flux=np.ones((R_, 2)), fission_production=ns.sum(axis=1),
        beta=np.array([[4.0e-3, 9.0e-3], [6.0e-3, 2.0e-3]]),
        chi_delayed=np.array([[0.80, 0.20], [0.92, 0.08]]),
        lambda_=np.array([0.08, 1.2]),
        beta_region=np.zeros((R_, 2, 2)), lambda_region=np.zeros((R_, 2)),
        chi_fallback=~fuel, group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=z_lo + np.concatenate([[0.0], np.cumsum(w)]))
    return sg.SurrogateSet(group_structure='CASMO-2', layout='z', provenance=_prov(), **arrays)


def my_direct(s, st) -> np.ndarray:
    """D_S[d, j] from the set's own arrays: the neutrons produced in W_d and W_j per unit
    production, cell by cell (regions repeated CELLS times; never the tool's mesh read)."""
    widths = np.diff(np.asarray(s.z_edges_cm, dtype=float))
    reg = np.repeat(np.arange(N_REG), CELLS)
    dx = np.repeat(widths/CELLS, CELLS)
    ns = np.asarray(s.nu_sigma_f, dtype=float)[reg].T                     # (G, n)
    dens = (ns/st.k*np.asarray(st.phi0)).sum(axis=0)*dx
    lay = [dens[reg == i + 1].sum() for i in range(10)]
    D = np.zeros((11, 11))
    for i in range(10):
        D[i, i] = lay[i]
        D[i, SLAB] = lay[i]
        D[SLAB, i] = lay[i]
    D[SLAB, SLAB] = dens.sum()
    return D


def my_theta(kern, D):
    blk = np.asarray(kern.K)[:, 11:22, 22:33]
    r0 = np.asarray(kern.R0)[11:22]
    ab = blk + D[None]
    return dict(absolute=ab, own=ab/r0[None, :, None], absolute_response=blk,
                own_response=blk/r0[None, :, None])


def design(norm):
    """Designed (g, phi, c) per pair and omega: theta/ref = exp(g + i phi), h = c |theta - ref|."""
    if norm == 'own':
        g = np.full((F, 11, 11), 0.005)
        p = np.full((F, 11, 11), 0.005)
        g[33, 4, 4] = 0.05
        p[25, 5, 6] = 0.05
        g[45, 6, 6] = 0.3
        g[5, 3, 7] = -0.07
        g[15, 0, 0] = 0.5
        g[15, 4, 1] = 0.5
        g[15, 1, 4] = 0.5
        g[15, 8, 8] = 0.015
        g[12, 10, 10] = 0.2
        c = np.full((11, 11), 1.5)
        c[5, 5] = 0.5
    else:
        g = np.full((F, 11, 11), 0.04)
        p = np.full((F, 11, 11), 0.001)
        g[33, 4, 4] = 0.2
        c = np.full((11, 11), 1.5)
        c[7, 8] = 0.25
    return g, p, c


@dataclasses.dataclass
class World:
    root: Path
    sets: dict
    kern: dict
    D: dict
    th: dict
    ref: dict
    h: dict
    z: dict
    r2: dict
    prod: np.ndarray
    case_sha: str
    sdir: Path
    cdir: Path
    run: Path
    r2dir: Path
    pins: dict
    r1_sha: str
    r2_sha: str


def _rec_omegas():
    idx = [0, 5, 10, 20, 25, 30, 40, 50, 60]
    off = np.sqrt(OM[[1, 3, 8, 15, 22, 35, 45, 55]]*OM[[2, 4, 9, 16, 23, 36, 46, 56]])
    return np.sort(np.concatenate([OM[idx], off]))


def _write_record(root: Path, name: str, s, rec_kernel, leg_dirs=('native', 'haswell'),
                  base='rec'):
    shas = {}
    for leg in leg_dirs:
        man = sg.write_kernel(rec_kernel, root/base/leg/name)
        shas[leg] = man['kernel_sha256']
    return shas


def _kernel_for(s, omega, m=8, route='forward'):
    st = sg.static_state(s, m)
    wins = list(LAYER_WINDOWS) + [sg.slab_window(s)]
    return st, sg.noise_kernel(s, st, sg.default_modes(s, wins), sg.default_detectors(s, wins),
                               omega, route, model_error=ME)


def write_run(d: Path, z: dict, case_sha: str, manifest_edit=None):
    d.mkdir(parents=True)
    np.savez(d/'tfm_kernel.npz', **z)
    man = dict(artifacts_sha256={'tfm_kernel.npz': T.sha256_file(d/'tfm_kernel.npz')},
               case_sha256=case_sha, verification_passed=True,
               verification={'gates': _gate_manifest()['verification']['gates']},
               wall_time_s=5452.317, peak_rss_bytes=4420153344)
    man.update(manifest_edit or {})
    (d/'manifest.json').write_text(json.dumps(man))
    return d


def build_tfm_arrays(kern_primary, D, rng, *, shift=0):
    """The synthetic run's npz arrays (ids shuffled, junk outside the mapped block)."""
    R = 5
    th = my_theta(kern_primary, D)
    dets, modes = _ids()
    Dn, Mn = len(dets), len(modes)
    K = rng.normal(size=(R, F, Dn, Mn)) + 1j*rng.normal(size=(R, F, Dn, Mn))
    mean = (rng.normal(size=(F, Dn, Mn)) + 1j*rng.normal(size=(F, Dn, Mn)))
    hw = rng.uniform(0.1, 1.0, size=(F, Dn, Mn))
    se = rng.uniform(0.1, 1.0, size=(F, Dn, Mn))
    ref, hh = {}, {}
    for norm in T.NORMS:
        g, p, c = design(norm)
        ref[norm] = th[norm]*np.exp(-(g + 1j*p))
        hh[norm] = c[None]*np.abs(th[norm] - ref[norm])
        names = T.DET_OWN if norm == 'own' else T.DET_ABS
        for d in range(11):
            di = dets.index(names[1 + d] if d < 10 else names[0])
            for j in range(11):
                mi = modes.index(T.MODE_IDS[1 + j] if j < 10 else T.MODE_IDS[0])
                mean[:, di, mi] = ref[norm][:, d, j]
                hw[:, di, mi] = hh[norm][:, d, j]
                se[:, di, mi] = 0.1*hh[norm][:, d, j]
                noise = 1e-3*(rng.normal(size=(R, F)) + 1j*rng.normal(size=(R, F)))
                noise -= noise.mean(axis=0)[None]
                K[:, :, di, mi] = ref[norm][None, :, d, j]*(1 + noise)
    shares = np.asarray(kern_primary.R0)[11:21]
    shares = np.roll(shares, shift)
    prod = np.zeros((R, 1000))
    for r in range(R):
        for i in range(10):
            prod[r, 100*i:100*i + 100] = shares[i]/100*(1 + 1e-3*rng.normal(size=100))
    labels = np.array([f'tfm_b_p3_eigen_v1:seed{r + 1}:eig_seed{r + 1}/export' for r in range(R)])
    z = dict(omega=OM.copy(), K=K, replica_labels=labels, detector_ids=np.array(dets),
             mode_ids=np.array(modes), static_production_per_bin=prod, stats_K_mean=mean,
             stats_band_half_width=hw, stats_K_se=se)
    return z, ref, hh, prod


def build_r2(z, rng, *, K_scale=1.0):
    perm = [3, 0, 4, 1, 2]
    di = list(z['detector_ids']).index('production')
    mi = list(z['mode_ids']).index('nu')
    R, Fn = z['K'].shape[:2]
    K2 = rng.normal(size=(R, Fn, 2, 4)) + 1j*rng.normal(size=(R, Fn, 2, 4))
    for ia in range(R):
        K2[perm.index(ia), :, 1, 0] = z['K'][ia, :, di, mi]*K_scale
    return dict(K=K2, replica_labels=np.array(z['replica_labels'])[perm],
                detector_ids=np.array(['births', 'production']),
                mode_ids=np.array(['nu', 'nu_lower', 'nu_upper', 'src']),
                static_production_per_bin=np.asarray(z['static_production_per_bin'])[perm])


def write_r2(d: Path, r2: dict) -> str:
    d.mkdir(parents=True)
    np.savez(d/'tfm_kernel.npz', **r2)
    return T.sha256_file(d/'tfm_kernel.npz')


K1_CASES = {
    'omega=0.01 z_s=-15.0 group=0': (0.0208, 0.0206), 'omega=0.01 z_s=-30.0 group=1': (0.0196, 0.0183),
    'omega=0.1 z_s=-15.0 group=0': (0.0150, 0.0100), 'omega=1.0 z_s=-15.0 group=0': (0.0040, 0.0010),
    'omega=10.0 z_s=-15.0 group=0': (0.0042, 0.0030), 'omega=100.0 z_s=-15.0 group=1': (0.0010, 0.0005),
    'omega=1000.0 z_s=-15.0 group=1': (0.0013, 0.0004)}


def write_k1(root: Path, leg: str):
    d = root/'k1'
    d.mkdir(parents=True, exist_ok=True)
    cases = {k: dict(e_a=[a, 0.5*a], e_b=[b, 0.5*b], ref_u1e2_vs_u2e2=[0.0])
             for k, (a, b) in K1_CASES.items()}
    (d/f'{leg}.json').write_text(json.dumps({'meshes': {'8': {'cases': cases}}}))


def _k1_shas(root: Path) -> dict:
    """The world's own k1 files' sha256 per leg (stand-in for the pinned P4c4 values)."""
    return {leg: hashlib.sha256((root/'k1'/f'{leg}.json').read_bytes()).hexdigest()
            for leg in ('native', 'haswell')}


def _patched_sets(pins):
    return {name: (f'sets/{name}', p['set_sha'], f'rec/{{leg}}/{name}',
                   {'native': p['native'], 'haswell': p['haswell']})
            for name, p in pins.items()}


def apply_patches(monkeypatch, w: World):
    monkeypatch.setattr(T, 'SETS', _patched_sets(w.pins))
    monkeypatch.setattr(T, 'K1_RECORD', 'k1/{leg}.json')
    monkeypatch.setattr(T, 'K1_SHA256', _k1_shas(w.root))
    monkeypatch.setattr(T, 'R1_R2_NPZ_SHA256', w.r2_sha)
    monkeypatch.setattr(T, 'R1_CONFIG_SHA256', w.r1_sha)
    monkeypatch.delenv('OPENBLAS_CORETYPE', raising=False)


@pytest.fixture(scope='module')
def world(tmp_path_factory, r1_world):
    root = tmp_path_factory.mktemp('world')
    mp = pytest.MonkeyPatch()
    mp.delenv('OPENBLAS_CORETYPE', raising=False)
    rng = np.random.default_rng(2026)
    rec_w = _rec_omegas()
    sets, kern, Ds, ths, pins = {}, {}, {}, {}, {}
    for name, scale in (('casmo-2', 1.0), ('casmo-4', 1.06)):
        s = make_set(scale, profile=PROFILE*(np.linspace(0.9, 1.1, 10) if scale != 1.0 else 1.0))
        sets[name] = s
        s.write(root/'sets'/name)
        st, k = _kernel_for(s, OM)
        _, rec = _kernel_for(s, rec_w)
        kshas = _write_record(root, name, s, rec)
        kern[name] = k
        Ds[name] = my_direct(s, st)
        ths[name] = my_theta(k, Ds[name])
        pins[name] = dict(set_sha=s.sha256, **kshas)
    z, ref, hh, prod = build_tfm_arrays(kern['casmo-2'], Ds['casmo-2'], rng)
    mp.setattr(T, 'R1_CONFIG_SHA256', r1_world.sha)
    cdir = root/'case'
    assert T.main(['case', '--output-dir', str(cdir), '--root', str(r1_world.root)]) == 0
    case_sha = config.load_tfm_case(cdir/'case.yaml')['sha256']
    run = write_run(root/'run', z, case_sha)
    r2 = build_r2(z, rng)
    r2_sha = write_r2(root/'r2', r2)
    write_k1(root, 'native')
    write_k1(root, 'haswell')
    w = World(root=root, sets=sets, kern=kern, D=Ds, th=ths, ref=ref, h=hh, z=z, r2=r2,
              prod=prod, case_sha=case_sha, sdir=root/'surr_native', cdir=cdir, run=run,
              r2dir=root/'r2', pins=pins, r1_sha=r1_world.sha, r2_sha=r2_sha)
    mp.setattr(T, 'SETS', _patched_sets(pins))
    mp.setattr(T, 'K1_RECORD', 'k1/{leg}.json')
    mp.setattr(T, 'K1_SHA256', _k1_shas(root))
    code = T.main(['surrogate', '--output-dir', str(w.sdir), '--tfm-run', str(run), '--leg',
                   'native', '--root', str(root)])
    mp.undo()
    assert code == 0
    return w


@pytest.fixture()
def w(world, monkeypatch):
    apply_patches(monkeypatch, world)
    return world


def test_reference_direct_term_equals_the_layer_production(world):
    """The test's own D (from the set's arrays) satisfies the addendum's identities against
    the kernel's R0 (a check of the reference, not of the tool)."""
    for name in ('casmo-2', 'casmo-4'):
        D = world.D[name]
        R0 = np.asarray(world.kern[name].R0)[11:22]
        assert np.allclose(np.diag(D), R0, rtol=1e-12, atol=0)
        assert np.allclose(D[:, SLAB], R0, rtol=1e-12, atol=0)
        assert D[SLAB, SLAB] == pytest.approx(1.0, rel=1e-12)
        assert np.count_nonzero(D[:10, :10] - np.diag(np.diag(D[:10, :10]))) == 0
        assert np.allclose(np.asarray(world.kern[name].R0)[SLAB + 11], 1.0, rtol=1e-14)
    st = sg.static_state(world.sets['casmo-2'], 8)
    assert abs(st.k - 1.0) > 0.5                                  # far from critical: k_FV != 1


@pytest.fixture(scope='module')
def syn():
    return make_set(1.0)


def test_direct_term_equals_the_independent_derivation(syn):
    s = syn
    st = sg.static_state(s, 8)
    wins = T.windows(s)
    assert wins == [tuple(x) for x in LAYER_WINDOWS] + [(-60.0, 62.0)]
    D = T.direct_term(st, float(s.z_edges_cm[0]), wins)
    assert np.allclose(D, my_direct(s, st), rtol=1e-12, atol=0)
    assert D[4, 5] == 0.0 and D[9, 0] == 0.0 and D[0, 9] == 0.0     # exactly zero off the diagonal
    assert D[3, 3] != D[4, 4]
    # a window set shifted off the layers by one is not the layer production
    shifted = [(a + 6.0, b + 6.0) for a, b in LAYER_WINDOWS] + [wins[-1]]
    Ds = T.direct_term(st, float(s.z_edges_cm[0]), shifted)
    assert not np.allclose(np.diag(Ds)[:9], np.diag(D)[:9], rtol=1e-3)
    # z_lo enters: the cell centres are relative to the slab's lower face
    D0 = T.direct_term(st, 0.0, wins)
    assert not np.allclose(D0, D, rtol=1e-3)


def test_check_d9_accepts_the_layers_and_refuses_reversed_or_other_modes(syn):
    s = syn
    wins = T.windows(s)
    modes, dets = sg.default_modes(s, wins), sg.default_detectors(s, wins)
    T.check_d9([x.describe() for x in modes], [x.describe() for x in dets], s, 'x')
    rev = [wins[9 - i] for i in range(10)] + [wins[10]]
    rm, rd = sg.default_modes(s, rev), sg.default_detectors(s, rev)
    with pytest.raises(T.Refusal, match='not the fission mode'):
        T.check_d9([x.describe() for x in rm], [x.describe() for x in dets], s, 'x')
    with pytest.raises(T.Refusal, match='not the fission rate'):
        T.check_d9([x.describe() for x in modes], [x.describe() for x in rd], s, 'x')
    off = [(a + 0.75, b + 0.75) for a, b in LAYER_WINDOWS] + [wins[-1]]
    om = sg.default_modes(s, off)
    with pytest.raises(T.Refusal, match='not the fission mode'):
        T.check_d9([x.describe() for x in om], [x.describe() for x in dets], s, 'x')
    # the flux detectors (0-10) or absorption modes in the mapped slots are refused
    dm = [x.describe() for x in modes]
    dd_ = [x.describe() for x in dets]
    with pytest.raises(T.Refusal):
        T.check_d9(dm, dd_[:11] + dd_[:11], s, 'x')
    with pytest.raises(T.Refusal):
        T.check_d9(dm[:22] + dm[11:22], dd_, s, 'x')                  # absorption in 22-32
    assert dm[22]['kind'] == 'fission' and dm[11]['kind'] == 'absorption'
    assert dd_[11]['kind'] == 'fission_rate' and dd_[0]['kind'] == 'flux'
    assert list(map(tuple, (dm[22 + i]['window_z_cm'] for i in range(10)))) == LAYER_WINDOWS


# ================================================================ surrogate, end to end
def run_surrogate(w, out, *, leg='native', sets=None, run=None, capsys=None):
    return T.main(['surrogate', '--output-dir', str(out), '--tfm-run', str(run or w.run), '--leg',
                   leg, '--root', str(w.root)])


def _variant_sets(w, tag, name, rec_kernel):
    shas = _write_record(w.root, name, w.sets[name], rec_kernel, base=f'rec_{tag}')
    sets = _patched_sets(w.pins)
    sets[name] = (f'sets/{name}', w.pins[name]['set_sha'], f'rec_{tag}/{{leg}}/{name}', shas)
    return sets


def test_surrogate_record_and_arrays(w):
    out = w.sdir
    assert sorted(p.name for p in out.iterdir()) == ['kernels', 'manifest.json', 'surrogate.json',
                                                     'surrogate.npz']
    assert sorted(p.name for p in (out/'kernels').iterdir()) == ['casmo-2', 'casmo-4']
    rec = json.loads((out/'surrogate.json').read_text())
    man = json.loads((out/'manifest.json').read_text())
    assert rec['leg'] == 'native' and rec['passed'] is True
    assert rec['omega_equals_reporting_grid'] is True
    assert man['verdict'] == dict(passed=True, exit_code=0) and man['subcommand'] == 'surrogate'
    assert man['leg'] == 'native'
    files = sorted(str(p.relative_to(out)) for p in out.rglob('*')
                   if p.is_file() and p.name != 'manifest.json')
    assert sorted(man['artifacts_sha256']) == files
    for f, sha in man['artifacts_sha256'].items():
        assert T.sha256_file(out/f) == sha
    assert 'not a validation' in man['wording']
    assert set(rec['sets']) == {'casmo-2', 'casmo-4'}
    c2, c4 = rec['sets']['casmo-2'], rec['sets']['casmo-4']
    assert c2['judged'] == ['V2', 'V1'] and c4['judged'] == ['V2']
    assert c2['V1']['passed'] and c2['V1']['n_common'] == 9 and c2['V1']['e_max'] < 1e-12
    assert c2['V1']['record_m'] == 8 and c2['V1']['record_route'] == 'forward'
    assert c2['V2']['passed'] and c4['V2']['passed']
    assert c2['read_back_bitwise'] is True and c4['read_back_bitwise'] is True
    assert c2['set_sha256'] == w.pins['casmo-2']['set_sha']
    assert c2['k_fv'] == pytest.approx(sg.static_state(w.sets['casmo-2'], 8).k, rel=1e-14)
    assert c2['role'].startswith('primary') and 'sensitivity' in c4['role']
    # the arrays
    z = np.load(out/'surrogate.npz', allow_pickle=False)
    assert np.array_equal(z['omega'], OM)
    for name in ('casmo-2', 'casmo-4'):
        assert np.allclose(z[f'{name}__D_S'], w.D[name], rtol=1e-12, atol=0)
        assert np.allclose(z[f'{name}__R0_fission_rate'], np.asarray(w.kern[name].R0)[11:22],
                           rtol=1e-13, atol=0)
        k = sg.read_kernel(out/'kernels'/name)
        assert k.sha256 == rec['sets'][name]['kernel_sha256']
        assert np.allclose(k.K, w.kern[name].K, rtol=1e-12, atol=0)
        assert np.array_equal(k.omega_rad_s, OM) and k.route == 'forward'
        assert k.labels['operator']['m'] == 8
        assert dict(k.labels['model_error']) == ME            # copied from the record kernel
        assert [m['kind'] for m in k.modes[22:33]] == ['fission']*11
        assert [tuple(m['window_z_cm']) for m in k.modes[22:32]] == LAYER_WINDOWS
        assert [d['kind'] for d in k.detectors[11:22]] == ['fission_rate']*11
        assert tuple(k.modes[32]['window_z_cm']) == (-60.0, 62.0)
    assert not np.allclose(z['casmo-2__D_S'], z['casmo-4__D_S'])


def test_surrogate_uses_the_tfm_runs_omega_not_a_fixed_grid(w, tmp_path):
    z = dict(w.z)
    z['omega'] = np.array([0.05, 0.5, 5.0, 50.0])
    run = write_run(tmp_path/'run4', z, w.case_sha)
    out = tmp_path/'s4'
    assert run_surrogate(w, out, run=run) == 1                   # V1: fewer than 9 common omegas
    rec = json.loads((out/'surrogate.json').read_text())
    assert rec['omega_equals_reporting_grid'] is False
    assert np.array_equal(np.load(out/'surrogate.npz')['omega'], z['omega'])
    assert rec['sets']['casmo-2']['V1']['n_common'] == 0
    assert rec['sets']['casmo-2']['V2']['passed'] is True
    assert json.loads((out/'manifest.json').read_text())['verdict'] == dict(passed=False,
                                                                           exit_code=1)


def test_surrogate_haswell_leg_needs_the_haswell_environment(w, tmp_path, monkeypatch, capsys):
    out = tmp_path/'sh'
    assert run_surrogate(w, out, leg='haswell') == 2             # OPENBLAS_CORETYPE unset
    assert 'needs OPENBLAS_CORETYPE=Haswell' in capsys.readouterr().err and not out.exists()
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    assert run_surrogate(w, tmp_path/'sn', leg='native') == 2
    assert not (tmp_path/'sn').exists()
    assert run_surrogate(w, out, leg='haswell') == 0
    rec = json.loads((out/'surrogate.json').read_text())
    assert rec['leg'] == 'haswell'
    man = json.loads((out/'manifest.json').read_text())
    assert man['provenance']['threads']['OPENBLAS_CORETYPE'] == 'Haswell'
    assert rec['sets']['casmo-2']['record_kernel'] == 'rec/haswell/casmo-2'


def test_surrogate_refuses_a_non_fresh_directory_and_changes_nothing(w, tmp_path):
    out = tmp_path/'exists'
    out.mkdir()
    (out/'keep.txt').write_text('x')
    assert run_surrogate(w, out) == 2
    assert [p.name for p in out.iterdir()] == ['keep.txt']
    done = w.sdir
    before = {str(p.relative_to(done)): p.read_bytes() for p in done.rglob('*') if p.is_file()}
    assert run_surrogate(w, done) == 2
    assert {str(p.relative_to(done)): p.read_bytes() for p in done.rglob('*') if p.is_file()} == before


def test_surrogate_refusals_exit_two_and_write_nothing(w, tmp_path, monkeypatch, capsys):
    # missing run npz
    assert T.main(['surrogate', '--output-dir', str(tmp_path/'a'), '--tfm-run',
                   str(tmp_path/'nowhere'), '--leg', 'native', '--root', str(w.root)]) == 2
    assert 'is missing' in capsys.readouterr().err and not (tmp_path/'a').exists()
    # a set whose sha256 is not the pinned one
    sets = dict(T.SETS)
    sets['casmo-4'] = (sets['casmo-4'][0], '0'*64) + tuple(sets['casmo-4'][2:])
    monkeypatch.setattr(T, 'SETS', sets)
    assert run_surrogate(w, tmp_path/'b') == 2
    assert 'is not the pinned' in capsys.readouterr().err and not (tmp_path/'b').exists()
    monkeypatch.setattr(T, 'SETS', _patched_sets(w.pins))
    # a record kernel whose sha256 is not the pinned one
    sets = dict(T.SETS)
    sets['casmo-2'] = sets['casmo-2'][:3] + ({'native': 'f'*64, 'haswell': 'f'*64},)
    monkeypatch.setattr(T, 'SETS', sets)
    assert run_surrogate(w, tmp_path/'c') == 2
    assert 'is not the pinned' in capsys.readouterr().err and not (tmp_path/'c').exists()


@pytest.mark.parametrize('m,route', [(4, 'forward'), (8, 'adjoint')])
def test_surrogate_refuses_a_record_kernel_that_is_not_forward_m8(w, tmp_path, monkeypatch,
                                                                  capsys, m, route):
    """M18's meaning: the record the recompute is tied to must be the forward m = 8 kernel."""
    s = w.sets['casmo-2']
    _, rec = _kernel_for(s, _rec_omegas(), m=m, route=route)
    monkeypatch.setattr(T, 'SETS', _variant_sets(w, f'm{m}{route}', 'casmo-2', rec))
    assert run_surrogate(w, tmp_path/'o') == 2
    assert 'not the forward m = 8 kernel' in capsys.readouterr().err
    assert not (tmp_path/'o').exists() or not (tmp_path/'o'/'manifest.json').exists()


def test_surrogate_refuses_a_record_kernel_of_another_set(w, tmp_path, monkeypatch, capsys):
    """The record kernel must carry its own set's surrogate_sha256 (the shared helper's first
    clause): casmo-4's forward m = 8 kernel written (and pinned) as casmo-2's record refuses."""
    _, rec = _kernel_for(w.sets['casmo-4'], _rec_omegas())
    monkeypatch.setattr(T, 'SETS', _variant_sets(w, 'other', 'casmo-2', rec))
    assert run_surrogate(w, tmp_path/'o') == 2
    assert 'not the forward m = 8 kernel' in capsys.readouterr().err
    assert not (tmp_path/'o').exists() or not (tmp_path/'o'/'manifest.json').exists()


def test_surrogate_v1_failure_on_the_primary_is_exit_one_with_the_record(w, tmp_path,
                                                                         monkeypatch):
    s = w.sets['casmo-2']
    _, rec = _kernel_for(s, _rec_omegas())
    bad = dataclasses.replace(rec, K=np.asarray(rec.K)*(1 + 2e-9))
    monkeypatch.setattr(T, 'SETS', _variant_sets(w, 'v1bad', 'casmo-2', bad))
    out = tmp_path/'o'
    assert run_surrogate(w, out) == 1
    r = json.loads((out/'surrogate.json').read_text())
    assert r['passed'] is False and r['sets']['casmo-2']['V1']['passed'] is False
    assert r['sets']['casmo-2']['V1']['e_max'] == pytest.approx(2e-9, rel=1e-3)
    assert r['sets']['casmo-2']['V2']['passed'] is True
    assert r['sets']['casmo-4']['passed'] is True
    man = json.loads((out/'manifest.json').read_text())
    assert man['verdict'] == dict(passed=False, exit_code=1)
    # compare reads that surrogate record: V1 failed -> exit 1, no readings
    outc = tmp_path/'cmp'
    assert run_compare(w, outc, sdir=out) == 1
    c = json.loads((outc/'compare.json').read_text())
    assert c['readings'] is None and c['validity']['V1']['passed'] is False
    assert c['validity']['V2']['passed'] is True and c['passed'] is False


def test_surrogate_v1_is_judged_on_the_primary_only(w, tmp_path, monkeypatch):
    s = w.sets['casmo-4']
    _, rec = _kernel_for(s, _rec_omegas())
    bad = dataclasses.replace(rec, K=np.asarray(rec.K)*(1 + 1e-6))
    monkeypatch.setattr(T, 'SETS', _variant_sets(w, 'v1bad4', 'casmo-4', bad))
    out = tmp_path/'o'
    assert run_surrogate(w, out) == 0
    r = json.loads((out/'surrogate.json').read_text())
    assert r['sets']['casmo-4']['V1']['passed'] is False and r['sets']['casmo-4']['passed'] is True
    assert r['passed'] is True


def test_surrogate_v2_failure_is_exit_one(w, tmp_path, monkeypatch):
    orig = T.direct_term

    def bad(state, z_lo, wins):
        D = orig(state, z_lo, wins)
        D[2, 5] = 1e-9                                           # an off-diagonal layer pair
        return D
    monkeypatch.setattr(T, 'direct_term', bad)
    out = tmp_path/'o'
    assert run_surrogate(w, out) == 1
    r = json.loads((out/'surrogate.json').read_text())
    assert r['sets']['casmo-2']['V2']['passed'] is False
    assert r['sets']['casmo-2']['V2']['off_diagonal_abs_max'] == 1e-9
    assert r['sets']['casmo-2']['V1']['passed'] is True
    outc = tmp_path/'cmp'
    assert run_compare(w, outc, sdir=out) == 1
    c = json.loads((outc/'compare.json').read_text())
    assert c['validity']['V2']['passed'] is False and c['readings'] is None


# ================================================================ compare, end to end
def run_compare(w, out, *, run=None, sdir=None, cdir=None, r2dir=None):
    return T.main(['compare', '--output-dir', str(out), '--tfm-run', str(run or w.run),
                   '--surrogate', str(sdir or w.sdir), '--case', str(cdir or w.cdir),
                   '--r1-r2', str(r2dir or w.r2dir), '--root', str(w.root)])


@pytest.fixture(scope='module')
def compared(world, tmp_path_factory):
    out = tmp_path_factory.mktemp('cmp')/'out'
    mp = pytest.MonkeyPatch()
    apply_patches(mp, world)
    try:
        code = run_compare(world, out)
    finally:
        mp.undo()
    assert code == 0
    return SimpleNamespace(out=out, rec=json.loads((out/'compare.json').read_text()),
                           npz=np.load(out/'compare.npz', allow_pickle=False))


def _my_band_maxima(theta, ref):
    """{band: (max|g|, max|phi|)} of theta/ref over the band's omegas."""
    q = theta/ref
    g, p = np.log(np.abs(q)), np.angle(q)
    return {lab: (np.abs(g[band_idx(lo, hi)]).max(), np.abs(p[band_idx(lo, hi)]).max())
            for lab, (lo, hi) in zip(BAND_LABELS, BANDS)}


def test_compare_validity_record(compared, world):
    v = compared.rec['validity']
    assert compared.rec['passed'] is True and compared.rec['leg'] == 'native'
    assert set(v) == {'V0', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'budget'}
    assert all(x['passed'] for x in v.values())
    assert v['V1']['judged_on'] == 'casmo-2' and v['V1']['n_common'] == 9
    assert v['V2']['per_set']['casmo-2']['passed'] and v['V2']['per_set']['casmo-4']['passed']
    assert v['V3']['route'] == 'exit 0' and v['V4']['K_rel_max'] == 0.0 and v['V4']['P_rel_max'] == 0.0
    assert v['V5']['judged_on'] == 'casmo-2' and v['V5']['e'] < 5e-3
    assert set(v['V5']['reported']) == {'casmo-4'}
    assert v['V6']['tfm_equals_reporting'] and v['V6']['per_set'] == {'casmo-2': True, 'casmo-4': True}
    assert v['V0']['case_sha256'] == world.case_sha and v['V0']['r1_r2_npz_sha256'] == world.r2_sha
    assert v['budget']['wall_time_s'] == 5452.317 and v['budget']['peak_rss_bytes'] == 4420153344
    assert 'not a validation' in compared.rec['wording']
    man = json.loads((compared.out/'manifest.json').read_text())
    assert man['verdict'] == dict(passed=True, exit_code=0) and man['subcommand'] == 'compare'
    assert sorted(man['artifacts_sha256']) == ['compare.json', 'compare.npz']
    # V5 against the shares the test computes itself
    shares = np.array([world.prod[:, 100*i:100*i + 100].sum(axis=1)/world.prod.sum(axis=1)
                       for i in range(10)]).mean(axis=1)
    assert np.allclose(compared.npz['P_T_layer_share'], shares, rtol=1e-13)
    R0 = np.asarray(world.kern['casmo-2'].R0)[11:21]
    assert v['V5']['e'] == pytest.approx(np.abs(R0 - shares).max()/shares.max(), rel=1e-9)


def test_compare_arrays_are_the_independent_mapping(compared, world):
    z = compared.npz
    assert np.array_equal(z['omega'], OM)
    for name in ('casmo-2', 'casmo-4'):
        for key in ('absolute', 'own', 'absolute_response', 'own_response'):
            assert np.allclose(z[f'{name}__theta_{key}'], world.th[name][key], rtol=1e-11,
                               atol=0), (name, key)
    for norm in T.NORMS:
        assert np.allclose(z[f'tfm_mean_{norm}'], world.ref[norm], rtol=1e-13, atol=0)
        assert np.allclose(z[f'tfm_h_{norm}'], world.h[norm], rtol=1e-13, atol=0)
    lay = np.array([world.prod[:, 100*i:100*i + 100].sum(axis=1) for i in range(10)])   # (10, R)
    Dab = z['D_T_absolute']
    assert Dab.shape == (5, 11, 11)
    for i in range(10):
        assert np.allclose(Dab[:, i, i], lay[i], rtol=1e-13)
        assert np.allclose(Dab[:, i, SLAB], lay[i], rtol=1e-13)
        assert np.allclose(z['D_T_own'][:, i, i], 1.0, rtol=1e-13)
    assert np.allclose(Dab[:, SLAB, SLAB], world.prod.sum(axis=1), rtol=1e-13)


def test_compare_pair_readings_are_the_designed_ones(compared, world):
    rd = compared.rec['readings']['casmo-2']
    assert rd['role'].startswith('primary')
    for norm in T.NORMS:
        g, p, c = design(norm)
        exp = _expected_pairs(g, p)
        pairs = rd[norm]['pairs']
        assert len(pairs) == 101
        for d in range(10):
            for j in range(10):
                pr = pairs[f'{d}/{j}']
                for lab in BAND_LABELS:
                    b = pr['bands'][lab]
                    assert b['cls'] == exp[d, j, lab][0], (norm, d, j, lab)
                    assert b['max_abs_log_gain'] == pytest.approx(exp[d, j, lab][1], abs=1e-11)
                    assert b['max_abs_phase_rad'] == pytest.approx(exp[d, j, lab][2], abs=1e-11)
                    assert b['inside_band'] is bool(c[d, j] >= 1.0), (norm, d, j, lab)
                    assert b['max_diff_over_h'] == pytest.approx(1.0/c[d, j], rel=1e-9)
        for lab in BAND_LABELS:
            assert pairs['slab/slab']['bands'][lab]['cls'] == exp[10, 10, lab][0]
    own = rd['own']['pairs']
    assert own['6/6']['bands']['1e2..1e3']['cls'] == DIFFERS
    assert own['6/6']['bands']['1e2..1e3']['exp_max_abs_log_gain'] == pytest.approx(math.exp(0.3),
                                                                                    rel=1e-9)
    assert own['4/4']['bands']['1e1..1e2']['cls'] == COARSE
    assert own['4/4']['bands']['1e0..1e1']['cls'] == FINE
    assert rd['absolute']['pairs']['4/4']['bands']['1e1..1e2']['cls'] == DIFFERS
    assert rd['absolute']['pairs']['5/5']['bands']['1e1..1e2']['cls'] == COARSE


def test_compare_core_counts_and_r_c(compared, world):
    rd = compared.rec['readings']
    for norm in T.NORMS:
        g, p, c = design(norm)
        exp = _expected_pairs(g, p)
        for lab in BAND_LABELS:
            for kind in ('diagonal', 'off_diagonal'):
                cnt = rd['casmo-2'][norm]['R_d'][lab][kind]
                assert cnt['n_pairs'] == (7 if kind == 'diagonal' else 42)
                for cls in (FINE, COARSE, DIFFERS):
                    want = sum(1 for d in CORE for j in CORE if (d == j) == (kind == 'diagonal')
                               and exp[d, j, lab][0] == cls)
                    assert cnt[cls] == want, (norm, lab, kind, cls)
                want_in = sum(1 for d in CORE for j in CORE if (d == j) == (kind == 'diagonal')
                              and c[d, j] >= 1.0)
                assert cnt['inside_band'] == want_in
                assert cnt['n_nan'] == 0
        # R-c on the TFM denominator, core modes only, for the primary and the sensitivity set
        for name in ('casmo-2', 'casmo-4'):
            theta = world.th[name][norm]
            ref = world.ref[norm]
            rc = rd[name][norm]['R_c']
            for lab, (lo, hi) in zip(BAND_LABELS, BANDS):
                ix = band_idx(lo, hi)
                for d in range(10):
                    num = np.abs(theta[ix][:, d, CORE] - ref[ix][:, d, CORE]).max()
                    den = np.abs(ref[ix][:, d, CORE]).max()
                    assert rc[lab][str(d)]['e'] == pytest.approx(num/den, rel=1e-8)
                num = np.abs(theta[ix][:, 10, 10] - ref[ix][:, 10, 10]).max()
                assert rc[lab]['slab']['e'] == pytest.approx(num/np.abs(ref[ix][:, 10, 10]).max(),
                                                             rel=1e-8)
    # the sensitivity sets carry R-c and R-d only
    for name in ('casmo-4',):
        assert set(rd[name]) == {'role', 'own', 'absolute'}
        assert set(rd[name]['own']) == {'R_c', 'R_d'}
        assert 'sensitivity' in rd[name]['role']
    assert set(rd['casmo-2']) == {'role', 'own', 'absolute', 'R_e', 'R_g'}
    assert set(rd['casmo-2']['own']) == {'pairs', 'R_c', 'R_d'}


def test_compare_response_part_and_hotelling(compared, world):
    rd = compared.rec['readings']['casmo-2']
    Dt_abs = np.array([world.prod[:, 100*i:100*i + 100].sum(axis=1) for i in range(10)])
    for norm in T.NORMS:
        for d in CORE:
            dtm = 1.0 if norm == 'own' else Dt_abs[d].mean()
            theta = world.th['casmo-2'][f'{norm}_response'][:, d, d]
            ref = world.ref[norm][:, d, d] - dtm
            mx = _my_band_maxima(theta, ref)
            got = rd['R_e'][norm][f'{d}/{d}']
            for lab in BAND_LABELS:
                assert got[lab]['cls'] == exp_class(*mx[lab]), (norm, d, lab)
                assert got[lab]['max_abs_log_gain'] == pytest.approx(mx[lab][0], rel=1e-7)
                assert got[lab]['max_abs_phase_rad'] == pytest.approx(mx[lab][1], rel=1e-7)
        assert list(rd['R_e'][norm]) == [f'{d}/{d}' for d in CORE]
    assert 'stats_band_half_width of K' in rd['R_e']['h']
    # R-g: reported only
    for norm in T.NORMS:
        h = rd['R_g'][norm]
        assert h['R'] == 5 and h['gated'] is False and len(h['gate_omega']) == 13
        assert h['gate_omega_missing'] == [] and len(h['per_observable']) == 49
        assert 'no verdict' in h['note']
    assert compared.rec['primary_normalization'].startswith('own (K / R_d0; OQ-70)')
    assert compared.rec['mapping']['core_layers'] == CORE
    assert compared.rec['mapping']['layers_cm'] == [list(x) for x in LAYER_WINDOWS]
    assert compared.rec['mapping']['surrogate_modes'] == '22..32'
    assert compared.rec['mapping']['surrogate_detectors'] == '11..21'
    # the mean of the replicas is reported against the stored point estimate
    mc = compared.rec['stats_mean_vs_replica_mean']
    assert set(mc) == {'own', 'absolute'} and all(0 < v < 1e-2 for v in mc.values())


def test_compare_k1_marks_and_flags(compared):
    k1b = compared.rec['k1_per_band']
    assert k1b['1e-2..1e-1']['k1_e_max'] == 0.0208 and k1b['1e-1..1e0']['k1_e_max'] == 0.015
    assert k1b['1e0..1e1']['k1_e_max'] == 0.0042 and k1b['1e1..1e2']['k1_e_max'] == 0.0042
    assert k1b['1e2..1e3']['k1_e_max'] == 0.0013 and k1b['1e3..1e4']['k1_e_max'] == 0.0013
    assert k1b['1e3..1e4']['unmeasured_above'] is True
    own = compared.rec['readings']['casmo-2']['own']['pairs']['4/5']['bands']
    assert own['1e-2..1e-1']['cls'] == FINE and 'finer than K1' in own['1e-2..1e-1']['k1_mark']
    assert '0.0208' in own['1e-2..1e-1']['k1_mark']
    assert 'k1_mark' not in own['1e0..1e1'] and 'k1_mark' not in own['1e-1..1e0']
    assert 'no K1 value' in own['1e3..1e4']['k1_mark']
    assert 'flag' in own['1e-2..1e-1'] and 'flag' in own['1e0..1e1'] and 'flag' in own['1e3..1e4']
    assert 'flag' not in own['1e1..1e2'] and 'flag' not in own['1e2..1e3']
    # the sensitivity sets are not marked and the absolute (coarse) class sits above 0.0208
    ab = compared.rec['readings']['casmo-2']['absolute']['pairs']['4/5']['bands']
    assert ab['1e-2..1e-1']['cls'] == COARSE and 'k1_mark' not in ab['1e-2..1e-1']
    assert 'no K1 value' in ab['1e3..1e4']['k1_mark']


# ================================================================ compare: validity failures and refusals
def _copy_surrogate(w, dst):
    import shutil
    shutil.copytree(w.sdir, dst)
    return dst


def _assert_stopped(out, failed, code=1):
    c = json.loads((out/'compare.json').read_text())
    man = json.loads((out/'manifest.json').read_text())
    assert c['passed'] is False and c['readings'] is None and 'stop' in c
    assert man['verdict'] == dict(passed=False, exit_code=code)
    assert not (out/'compare.npz').exists()
    bad = sorted(k for k, v in c['validity'].items() if not v['passed'])
    assert bad == failed, bad
    return c


def test_compare_v3_failed_gate_stops_with_no_readings(w, tmp_path):
    man = {'verification_passed': False}
    gates = _gate_manifest(failed=['additivity'])['verification']
    run = write_run(tmp_path/'run', w.z, w.case_sha, dict(man, verification=gates))
    out = tmp_path/'o'
    assert run_compare(w, out, run=run) == 1
    c = _assert_stopped(out, ['V3'])
    assert c['validity']['V3']['failed_gates'] == ['additivity']


def test_compare_v3_oq73_kernel_check_on_layer_observables_proceeds(w, tmp_path):
    ver = _gate_manifest(over={'production_L3/nu_L3': 3.0, 'production_own_L4/nu_L4': 2.0})
    run = write_run(tmp_path/'run', w.z, w.case_sha,
                    {'verification_passed': False, 'verification': ver['verification']})
    out = tmp_path/'o'
    assert run_compare(w, out, run=run) == 0
    c = json.loads((out/'compare.json').read_text())
    assert 'OQ-73' in c['validity']['V3']['route'] and c['passed'] is True
    assert c['readings'] is not None and (out/'compare.npz').exists()
    # whole-core production_own/nu over its band is not excused
    ver2 = _gate_manifest(over={'production_L3/nu_L3': 3.0, 'production_own/nu': 1.4})
    run2 = write_run(tmp_path/'run2', w.z, w.case_sha,
                     {'verification_passed': False, 'verification': ver2['verification']})
    out2 = tmp_path/'o2'
    assert run_compare(w, out2, run=run2) == 1
    _assert_stopped(out2, ['V3'])


def test_compare_v4_tie_failure_stops(w, tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    r2 = build_r2(w.z, rng, K_scale=1 + 1e-6)
    sha = write_r2(tmp_path/'r2bad', r2)
    monkeypatch.setattr(T, 'R1_R2_NPZ_SHA256', sha)
    out = tmp_path/'o'
    assert run_compare(w, out, r2dir=tmp_path/'r2bad') == 1
    c = _assert_stopped(out, ['V4'])
    assert c['validity']['V4']['K_rel_max'] == pytest.approx(1e-6, rel=1e-2)
    assert c['validity']['V4']['P_rel_max'] == 0.0


def test_compare_v5_mapping_failure_stops(w, tmp_path, monkeypatch):
    rng = np.random.default_rng(6)
    z, _, _, _ = build_tfm_arrays(w.kern['casmo-2'], w.D['casmo-2'], rng, shift=1)
    run = write_run(tmp_path/'run', z, w.case_sha)
    r2 = build_r2(z, rng)
    sha = write_r2(tmp_path/'r2s', r2)
    monkeypatch.setattr(T, 'R1_R2_NPZ_SHA256', sha)
    out = tmp_path/'o'
    assert run_compare(w, out, run=run, r2dir=tmp_path/'r2s') == 1
    c = _assert_stopped(out, ['V5'])
    assert c['validity']['V5']['e'] > 0.1 and c['validity']['V4']['passed'] is True


def test_compare_v6_grid_failure_stops(w, tmp_path):
    z = dict(w.z)
    om = OM.copy()
    om[17] *= (1 + 1e-13)
    z['omega'] = om
    run = write_run(tmp_path/'run', z, w.case_sha)
    out = tmp_path/'o'
    assert run_compare(w, out, run=run) == 1
    c = _assert_stopped(out, ['V6'])
    assert c['validity']['V6']['tfm_equals_reporting'] is False


@pytest.mark.parametrize('edit,ok', [
    ({'wall_time_s': 3*3600.0, 'peak_rss_bytes': 16e9}, True),
    ({'wall_time_s': 3*3600.0 + 1.0}, False), ({'peak_rss_bytes': 16.1e9}, False),
    ({'wall_time_s': None}, False), ({'peak_rss_bytes': None}, False)])
def test_compare_budget_is_a_stop(w, tmp_path, edit, ok):
    run = write_run(tmp_path/'run', w.z, w.case_sha, edit)
    out = tmp_path/'o'
    assert run_compare(w, out, run=run) == (0 if ok else 1)
    if not ok:
        _assert_stopped(out, ['budget'])


def test_compare_v0_refusals_exit_two(w, tmp_path, monkeypatch, capsys):
    import shutil
    # a surrogate artifact that no longer matches its manifest
    sd = _copy_surrogate(w, tmp_path/'s1')
    with open(sd/'surrogate.npz', 'ab') as f:
        f.write(b'x')
    assert run_compare(w, tmp_path/'o1', sdir=sd) == 2
    assert 'does not match its manifest' in capsys.readouterr().err and not (tmp_path/'o1').exists()
    # the TFM npz does not match its manifest
    run = tmp_path/'run2'
    shutil.copytree(w.run, run)
    with open(run/'tfm_kernel.npz', 'ab') as f:
        f.write(b'x')
    assert run_compare(w, tmp_path/'o2', run=run) == 2
    assert 'does not match its manifest sha256' in capsys.readouterr().err
    # no manifest of the TFM run
    run3 = tmp_path/'run3'
    shutil.copytree(w.run, run3)
    (run3/'manifest.json').unlink()
    assert run_compare(w, tmp_path/'o3', run=run3) == 2
    assert 'is missing' in capsys.readouterr().err
    # the run was made from another case
    run4 = write_run(tmp_path/'run4', w.z, '0'*64)
    assert run_compare(w, tmp_path/'o4', run=run4) == 2
    assert 'is not the case' in capsys.readouterr().err
    # R1 r2's npz is not the pinned one
    monkeypatch.setattr(T, 'R1_R2_NPZ_SHA256', '1'*64)
    assert run_compare(w, tmp_path/'o5') == 2
    assert 'is not the pinned' in capsys.readouterr().err
    monkeypatch.setattr(T, 'R1_R2_NPZ_SHA256', w.r2_sha)
    # a case directory without its manifest
    cd = tmp_path/'case2'
    shutil.copytree(w.cdir, cd)
    (cd/'manifest.json').unlink()
    assert run_compare(w, tmp_path/'o6', cdir=cd) == 2
    # a kernel replaced after the surrogate record was written
    sd2 = _copy_surrogate(w, tmp_path/'s2')
    (sd2/'surrogate.json').write_text('{}')
    assert run_compare(w, tmp_path/'o7', sdir=sd2) == 2          # its manifest sha256 differs
    for k in range(1, 8):
        assert not (tmp_path/f'o{k}'/'manifest.json').exists()


def test_compare_refuses_a_non_fresh_directory_and_a_missing_k1_record(w, tmp_path, monkeypatch):
    out = tmp_path/'there'
    out.mkdir()
    assert run_compare(w, out) == 2
    assert list(out.iterdir()) == []
    monkeypatch.setattr(T, 'K1_RECORD', 'k1/missing_{leg}.json')
    assert run_compare(w, tmp_path/'o') == 2
    assert not (tmp_path/'o').exists()


def test_compare_refuses_a_k1_record_that_is_not_the_pinned_one(w, tmp_path, monkeypatch,
                                                                capsys):
    """V0 (REV-751acc3-01; mutant I14): k1.json's sha256 is compared with K1_SHA256 of the leg.
    A readable, well-formed k1.json with other bytes refuses (exit 2, no manifest); so does a leg
    with no pin."""
    k1 = json.loads((w.root/'k1'/'native.json').read_text())
    k1['meshes']['8']['cases'][next(iter(K1_CASES))]['e_a'][0] *= 1.001
    d = tmp_path/'k1alt'
    d.mkdir()
    (d/'native.json').write_text(json.dumps(k1))
    (d/'haswell.json').write_text((w.root/'k1'/'haswell.json').read_text())
    monkeypatch.setattr(T, 'K1_RECORD', str(d) + '/{leg}.json')
    assert run_compare(w, tmp_path/'o1') == 2
    assert 'K1 record' in capsys.readouterr().err
    assert not (tmp_path/'o1').exists() or not (tmp_path/'o1'/'manifest.json').exists()
    # the pinned sha256 of the leg is what counts (a wrong pin on the run's leg refuses)
    monkeypatch.setattr(T, 'K1_RECORD', 'k1/{leg}.json')
    shas = _k1_shas(w.root)
    monkeypatch.setattr(T, 'K1_SHA256', {'native': '0'*64, 'haswell': shas['haswell']})
    assert run_compare(w, tmp_path/'o2') == 2
    assert not (tmp_path/'o2'/'manifest.json').exists()
    monkeypatch.setattr(T, 'K1_SHA256', {'haswell': shas['haswell']})      # no native pin
    assert run_compare(w, tmp_path/'o3') == 2
    assert not (tmp_path/'o3'/'manifest.json').exists()
    # control: the world's own sha256 passes
    monkeypatch.setattr(T, 'K1_SHA256', shas)
    assert run_compare(w, tmp_path/'o4') == 0


# ---- compare V0 re-checks the surrogate directory's kernels (REV-751acc3-02) ----------------
def _hand_surrogate(w, dst, *, kernels=None, v1_pin=None, leg=None):
    """A hand-assembled copy of the world's `surrogate` output: kernels[name] replaces that set's
    kernel directory (written by write_kernel), v1_pin[name] replaces the V1
    record_kernel_sha256, `leg` the record's leg. Every sha256 that compare checks before the new
    checks (surrogate.json kernel_sha256, the directory manifest's artifact table) is rewritten,
    so only the new V0 checks can refuse."""
    import shutil
    _copy_surrogate(w, dst)
    rec = json.loads((dst/'surrogate.json').read_text())
    for name, k in (kernels or {}).items():
        shutil.rmtree(dst/'kernels'/name)
        rec['sets'][name]['kernel_sha256'] = sg.write_kernel(k, dst/'kernels'/name)['kernel_sha256']
    for name, pin in (v1_pin or {}).items():
        rec['sets'][name]['V1']['record_kernel_sha256'] = pin
    if leg is not None:
        rec['leg'] = leg
    (dst/'surrogate.json').write_text(json.dumps(rec))
    man = json.loads((dst/'manifest.json').read_text())
    man['artifacts_sha256'] = {str(p.relative_to(dst)): T.sha256_file(p)
                               for p in sorted(dst.rglob('*'))
                               if p.is_file() and p.name != 'manifest.json'}
    (dst/'manifest.json').write_text(json.dumps(man))
    return dst


def _assert_refused_v0(out, capsys, code, needle):
    err = capsys.readouterr().err
    assert code == 2 and 'refused:' in err and needle in err, (code, err)
    assert not out.exists() or not (out/'manifest.json').exists()
    assert not out.exists() or not (out/'compare.json').exists()


def test_compare_hand_assembled_surrogate_control_exits_zero(w, tmp_path):
    """The rewrite helper alone (no edit, or the same kernel rewritten) leaves compare green, so
    a refusal below is the new V0 check and nothing else."""
    sd = _hand_surrogate(w, tmp_path/'s')
    assert run_compare(w, tmp_path/'o') == 0
    sd2 = _hand_surrogate(w, tmp_path/'s2', kernels={'casmo-4': w.kern['casmo-4']})
    assert run_compare(w, tmp_path/'o2', sdir=sd2) == 0
    assert (tmp_path/'o2'/'manifest.json').is_file() and sd.is_dir()


@pytest.mark.parametrize('name', ['casmo-2', 'casmo-4'])
@pytest.mark.parametrize('m,route', [(8, 'adjoint'), (4, 'forward'), (16, 'forward')])
def test_compare_refuses_a_surrogate_kernel_that_is_not_forward_m8(w, tmp_path, capsys, name, m,
                                                                   route):
    """An adjoint kernel or one at m != 8 in the surrogate directory (consistent sha256 and set
    label), on the primary and on a non-primary set, is refused: exit 2 and no manifest."""
    _, k = _kernel_for(w.sets[name], OM, m=m, route=route)
    assert k.labels['surrogate_sha256'] == w.pins[name]['set_sha']
    sd = _hand_surrogate(w, tmp_path/'s', kernels={name: k})
    out = tmp_path/'o'
    code = run_compare(w, out, sdir=sd)
    _assert_refused_v0(out, capsys, code, 'not the forward m = 8 kernel of its set')


@pytest.mark.parametrize('name', ['casmo-2', 'casmo-4'])
def test_compare_refuses_a_wrong_v1_record_kernel_pin(w, tmp_path, capsys, name):
    """The V1 record_kernel_sha256 stored in surrogate.json must be the leg's pin, for every set
    (primary and non-primary)."""
    sd = _hand_surrogate(w, tmp_path/'s', v1_pin={name: '0'*64})
    out = tmp_path/'o'
    code = run_compare(w, out, sdir=sd)
    _assert_refused_v0(out, capsys, code, 'record_kernel_sha256')


def test_compare_v1_pin_is_the_record_legs_own(w, tmp_path, monkeypatch, capsys):
    """With per-leg pins that differ, a native record carries the native pin and refuses the
    haswell one; a haswell record the converse (the world's own legs share one record kernel)."""
    pins = {n: p['native'] for n, p in w.pins.items()}
    assert len(set(pins.values())) == len(pins)                  # sets differ: no set borrows another's
    sets = {n: v[:3] + ({'native': v[3]['native'], 'haswell': _hx('h' + n)},)
            for n, v in T.SETS.items()}
    monkeypatch.setattr(T, 'SETS', sets)
    hw = {n: v[3]['haswell'] for n, v in sets.items()}
    assert all(hw[n] != pins[n] for n in pins)
    # right pin on each leg: accepted
    s1 = _hand_surrogate(w, tmp_path/'s1')
    assert run_compare(w, tmp_path/'o1', sdir=s1) == 0
    s2 = _hand_surrogate(w, tmp_path/'s2', leg='haswell', v1_pin=hw)
    assert run_compare(w, tmp_path/'o2', sdir=s2) == 0
    # the other leg's pin: refused, on the primary and on a non-primary set
    for tag, leg, wrong, name in (('3', 'native', hw, 'casmo-2'), ('4', 'native', hw, 'casmo-4'),
                                  ('5', 'haswell', pins, 'casmo-2'),
                                  ('6', 'haswell', pins, 'casmo-4')):
        right = pins if leg == 'native' else hw
        sd = _hand_surrogate(w, tmp_path/f's{tag}', leg=leg,
                             v1_pin={**right, name: wrong[name]})
        out = tmp_path/f'o{tag}'
        code = run_compare(w, out, sdir=sd)
        _assert_refused_v0(out, capsys, code, 'record_kernel_sha256')


def test_compare_case_must_be_the_one_the_run_used(w, tmp_path):
    """V0: the run's case_sha256 is the loaded case's and the case manifest's."""
    import shutil
    cd = tmp_path/'case2'
    shutil.copytree(w.cdir, cd)
    man = json.loads((cd/'manifest.json').read_text())
    man['case_sha256'] = '2'*64
    (cd/'manifest.json').write_text(json.dumps(man))
    assert run_compare(w, tmp_path/'o', cdir=cd) == 2


# ======================================================================== the records
@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT/'00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                cands.append((common if common.is_absolute() else ROOT/common).resolve().parent
                             / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_dir(c/'wp2_surrogate'/'2026-11-10'/'p4c4') and readable_dir(
                c/'tfm_c'/'2026-10-09'/'p7c-r1'/'r2'/'R1'):
            return c
    return None


def _need_runs() -> Path:
    r = _runs_root()
    if r is None:
        pytest.skip('00runs/ records of P4c4 and R1 r2 are absent or unreadable')
    return r


def _rel_under_runs(rel: str) -> Path:
    """T.SETS paths are '00runs/...' relative to a repository root."""
    root = _need_runs()
    assert rel.startswith('00runs/')
    p = root/rel[len('00runs/'):]
    if not readable_dir(p):
        pytest.skip(f'{p} is absent or unreadable')
    return p


def test_record_pins_sets_and_kernels():
    """Every pinned set and record kernel reads back with its sha256; the kernels are the
    forward m = 8 ones of their set on the D9 layout; the legs differ (6.9e-12 apart)."""
    for name, (sdir, sha, kpath, kshas) in T.SETS.items():
        s = sg.read(_rel_under_runs(sdir))
        assert s.sha256 == sha, name
        assert s.layout == 'z'
        for leg, ksha in kshas.items():
            k = sg.read_kernel(_rel_under_runs(kpath.format(leg=leg)))
            assert k.sha256 == ksha, (name, leg)
            assert k.route == 'forward' and k.labels['operator']['m'] == 8
            assert k.labels['surrogate_sha256'] == sha
            assert k.K.shape == (17, 22, 33) and k.R0.shape == (22,)
            assert [m['kind'] for m in k.modes[22:33]] == ['fission']*11
            assert [d['kind'] for d in k.detectors[11:22]] == ['fission_rate']*11
            assert [tuple(m['window_z_cm']) for m in k.modes[22:32]] == LAYER_WINDOWS
            assert [tuple(d['window_z_cm']) for d in k.detectors[11:21]] == LAYER_WINDOWS
            assert tuple(k.modes[32]['window_z_cm']) == tuple(tuple(k.detectors[21]['window_z_cm']))
            assert k.R0[21] == pytest.approx(1.0, rel=1e-13)
    # the primary's omegas meet the 61-point reporting grid at nine points by value
    k = sg.read_kernel(_rel_under_runs(T.SETS['casmo-2'][2].format(leg='native')))
    pairs = T.common_omegas(k.omega_rad_s, OM)
    assert len(pairs) == 9
    assert [p[1] for p in pairs] == [0, 10, 20, 25, 30, 35, 40, 45, 50]


def test_record_r1_r2_npz_is_the_pinned_one_and_has_the_ids_v4_needs():
    root = _need_runs()
    p = root/'tfm_c'/'2026-10-09'/'p7c-r1'/'r2'/'R1'/'tfm_kernel.npz'
    assert T.sha256_file(p) == T.R1_R2_NPZ_SHA256
    with np.load(p, allow_pickle=False) as z:
        assert [str(x) for x in z['detector_ids']].index('production') == 1
        assert [str(x) for x in z['mode_ids']].index('nu') == 0
        assert np.array_equal(z['omega'], OM)                      # V6: bitwise REPORTING_OMEGA
        assert z['K'].shape == (5, 61, 2, 4)
        assert z['static_production_per_bin'].shape == (5, 1000)


def test_record_k1_per_band_reads_the_card_numbers():
    root = _need_runs()
    for leg in T.LEGS:
        p = root/'wp2_surrogate'/'2026-11-10'/'p4c4'/leg/'k1.json'
        if not readable_file(p):
            pytest.skip(f'{p} absent')
        out = T.k1_per_band(json.loads(p.read_text()))
        assert out['1e-2..1e-1']['k1_e_max'] == pytest.approx(2.15e-2, rel=3e-3)
        assert out['1e0..1e1']['k1_e_max'] == pytest.approx(4.24e-3, rel=3e-3)
        assert out['1e3..1e4']['k1_omegas'] == [1000.0] and out['1e3..1e4']['unmeasured_above']
        assert max(v['k1_e_max'] for v in out.values()) < 2.2e-2


def test_record_k1_sha256_pins_are_p4c4_k1_files_and_manifest_entries():
    """K1_SHA256 (REV-751acc3-01) = sha256 of P4c4's native/k1.json and haswell/k1.json = their
    entries in P4c4's manifest."""
    root = _need_runs()
    base = root/'wp2_surrogate'/'2026-11-10'/'p4c4'
    man_p = base/'manifest.json'
    if not readable_file(man_p):
        pytest.skip(f'{man_p} absent')
    files = json.loads(man_p.read_text())['files']
    assert set(T.K1_SHA256) == set(T.LEGS)
    assert T.K1_RECORD.format(leg='native') == T.P4C4 + '/native/k1.json'
    for leg in T.LEGS:
        p = base/leg/'k1.json'
        if not readable_file(p):
            pytest.skip(f'{p} absent')
        assert hashlib.sha256(p.read_bytes()).hexdigest() == T.K1_SHA256[leg], leg
        assert files[f'{leg}/k1.json'] == T.K1_SHA256[leg], leg
    assert T.K1_SHA256['native'] != T.K1_SHA256['haswell']


def test_record_v5_layer_mapping_against_r1_r2():
    """The planner's probe: 4.88e-3 from P4c4's R0 and R1 r2's static production; a shift by
    one layer reads 0.466."""
    root = _need_runs()
    k = sg.read_kernel(_rel_under_runs(T.SETS['casmo-2'][2].format(leg='native')))
    with np.load(root/'tfm_c'/'2026-10-09'/'p7c-r1'/'r2'/'R1'/'tfm_kernel.npz',
                 allow_pickle=False) as z:
        prod = np.asarray(z['static_production_per_bin'])
    sh = np.mean([[prod[r, 100*i:100*i + 100].sum()/prod[r].sum() for i in range(10)]
                  for r in range(5)], axis=0)
    r0 = np.asarray(k.R0)[11:21]
    e = np.abs(r0 - sh).max()/sh.max()
    assert e == pytest.approx(4.88e-3, rel=5e-3) and e < 2e-2
    v = T.v5_mapping(np.asarray(k.R0)[11:22], T.layer_shares(prod))
    assert v['e'] == pytest.approx(e, rel=1e-12) and v['passed'] is True
    e_shift = np.abs(np.roll(r0, 1) - sh).max()/sh.max()
    assert e_shift == pytest.approx(0.466, rel=2e-3)
    assert sh[3:].min() > 1e-2 and sh[:3].max() < 1e-2           # the core set: layers 3-9
    assert sh[:3].sum() < 4e-3


def test_record_case_through_the_cli_loads_and_differs_from_r1_as_stated(tmp_path):
    root = _need_runs()
    main_root = root.parent
    cfg = main_root/'configs'/'tfm'/'triga_p3_R1.yaml'
    if not readable_file(cfg) or T.sha256_file(cfg) != T.R1_CONFIG_SHA256:
        pytest.skip('the main checkout lacks the pinned R1 config')
    out = tmp_path/'case'
    assert T.main(['case', '--output-dir', str(out), '--root', str(main_root)]) == 0
    loaded = config.load_tfm_case(out/'case.yaml')
    r1 = config.load_tfm_case(cfg)
    assert [r['id'] for r in loaded['resolved_config']['regions']][:2] == ['layer_0', 'layer_1']
    # the same pinned inputs (sha256 in set order) as R1's primary
    assert [x['sha256'] for x in loaded['resolved_config']['source']['replicas']] == [
        x['sha256'] for x in r1['resolved_config']['source']['replicas']]
    doc = yaml.safe_load((out/'case.yaml').read_text())
    for x in doc['source']['replicas'] + doc['source']['gate_records']:
        assert (out/x['path']).resolve().exists()
    assert doc['operator'] == yaml.safe_load(cfg.read_text())['operator']


def _my_direct_general(s, st, wins):
    """The direct term from the set's own geometry: m cells per region, cell centres from the
    region faces, production per cell (nu_sigma_f / k) phi0 dx."""
    edges = np.asarray(s.z_edges_cm, dtype=float)
    R_ = edges.size - 1
    m = st.phi0.shape[1]//R_
    xc, dx, reg = [], [], []
    for r in range(R_):
        f = np.linspace(edges[r], edges[r + 1], m + 1)
        xc += list(0.5*(f[:-1] + f[1:]))
        dx += list(np.diff(f))
        reg += [r]*m
    xc, dx, reg = np.array(xc), np.array(dx), np.array(reg)
    ns = np.asarray(s.nu_sigma_f, dtype=float)[reg].T
    dens = (ns/st.k*np.asarray(st.phi0)).sum(axis=0)*dx
    ins = [(xc > a) & (xc < b) for a, b in wins]
    return np.array([[dens[ins[d] & ins[j]].sum() for j in range(len(wins))]
                     for d in range(len(wins))])


def _record_recompute(names, tmp_path, monkeypatch):
    root = _need_runs()
    main_root = root.parent
    for name in names:
        _rel_under_runs(T.SETS[name][0])
    leg = 'haswell' if os.environ.get('OPENBLAS_CORETYPE') == 'Haswell' else 'native'
    run = tmp_path/'run'
    run.mkdir()
    np.savez(run/'tfm_kernel.npz', omega=OM)
    monkeypatch.setattr(T, 'SETS', {n: T.SETS[n] for n in names})
    out = tmp_path/'surr'
    code = T.main(['surrogate', '--output-dir', str(out), '--tfm-run', str(run), '--leg', leg,
                   '--root', str(main_root)])
    rec = json.loads((out/'surrogate.json').read_text())
    return code, rec, out, leg


def test_record_recompute_v1_v2_casmo2(tmp_path, monkeypatch):
    """V1 and V2 on the CASMO-2 set of record (about 4 s): the recompute ties to P4c4's own
    kernel at 9 omegas (the legs differ by <= 6.9e-12; each against its own record leg), the
    direct term equals the layer production, and the test's own tie measure agrees."""
    code, rec, out, leg = _record_recompute(['casmo-2'], tmp_path, monkeypatch)
    assert code == 0
    c = rec['sets']['casmo-2']
    assert c['V1']['passed'] and c['V1']['n_common'] == 9 and c['V1']['e_max'] < 1e-12
    assert c['V1']['R0_rel_max'] <= 1e-14
    assert c['V2']['passed'] and c['V2']['diag_rel_max'] <= 1e-13
    assert c['V2']['off_diagonal_abs_max'] == 0.0 and c['V2']['slab_rel_max'] <= 1e-13
    # the tie measure again, here: abs-max per (omega, detector) over the modes
    new = sg.read_kernel(out/'kernels'/'casmo-2')
    old = sg.read_kernel(_rel_under_runs(T.SETS['casmo-2'][2].format(leg=leg)))
    worst = 0.0
    n = 0
    for i, w in enumerate(old.omega_rad_s):
        hit = np.flatnonzero(np.abs(new.omega_rad_s - w) <= 1e-12*w)
        if not hit.size:
            continue
        n += 1
        a = np.asarray(new.K)[hit[0]][11:22, 22:33]
        b = np.asarray(old.K)[i][11:22, 22:33]
        worst = max(worst, float((np.abs(a - b).max(axis=1)/np.abs(b).max(axis=1)).max()))
    assert n == 9 and worst < 1e-10 and c['V1']['e_max'] == pytest.approx(worst, abs=1e-14)
    # V2 from the set's own geometry
    s = sg.read(_rel_under_runs(T.SETS['casmo-2'][0]))
    st = sg.static_state(s, 8)
    wins = list(LAYER_WINDOWS) + [(float(s.z_edges_cm[0]), float(s.z_edges_cm[-1]))]
    D = _my_direct_general(s, st, wins)
    z = np.load(out/'surrogate.npz')
    assert np.allclose(z['casmo-2__D_S'], D, rtol=1e-12, atol=0)
    assert np.allclose(np.diag(D)[:10], np.asarray(new.R0)[11:21], rtol=1e-12, atol=0)
    assert np.count_nonzero(D[:10, :10] - np.diag(np.diag(D[:10, :10]))) == 0
    assert D[10, 10] == pytest.approx(1.0, rel=1e-12)


@full_only
def test_record_recompute_v1_v2_all_four_sets(tmp_path, monkeypatch):
    code, rec, out, leg = _record_recompute(list(T.SETS), tmp_path, monkeypatch)
    assert code == 0 and rec['passed'] is True
    for name, c in rec['sets'].items():
        assert c['V2']['passed'], name
        assert c['V1']['n_common'] == 9 and c['V1']['e_max'] < 1e-10, name
        assert c['read_back_bitwise'] is True


# ======================================================================== kill map
# Mutants of tools/surrogate_tfm.py at 751acc3 (the card's M1-M18, the implementer's I1-I13 and
# this module's own N*), each run on an export in scratch; every one fails at least one default
# test. Killers (default suite unless marked R = needs 00runs/ records):
#   M1 transposed K: test_map_surrogate_block_direct_term_and_normalization, the compare
#      arrays/pairs tests.
#   M2 layers reversed: LAYERS (test_mapping_tables_are_the_addenda, the world fixture's V5/
#      check_d9), tfm_block ids (test_tfm_block_locates_by_id_*), REGION_IDS (the case tests).
#   M3 windows/bins off by one: LAYERS as M2; case regions (test_case_document_is_r1_*);
#      region_bins (test_region_bins_are_layer_blocks_*, test_tfm_direct_*).
#   M4/M5 direct term absent/doubled: test_map_surrogate_*, test_compare_arrays_*.
#   M6 direct term off the diagonal: test_direct_term_equals_the_independent_derivation,
#      test_surrogate_record_and_arrays (V2).
#   M7/M8 flux detectors / absorption modes: test_mapping_tables_*, check_d9 refusal in the
#      surrogate command (world fixture), test_check_d9_*.
#   M9 own against absolute: test_tfm_block_*, test_compare_pair_readings_*.
#   M10 R0 of the flux detectors: test_map_surrogate_*.   M11 conjugate: test_map_surrogate_*,
#      test_pair_reading_bands_classes_and_phase_sign.
#   M12 omega by index: test_common_omegas_by_value_never_by_index, the V1 tie tests,
#      test_hotelling_locates_gate_omegas_by_value_on_another_grid.
#   M13 signed ref.max(): test_abs_max_error_*, test_r_c_*.   M14 h = se, M15 first replica:
#      test_tfm_block_*, test_compare_arrays_*.   M16 layers 0-2 counted: test_reading_d_*,
#      test_readings_set_*, test_mapping_tables_*.   M17 and I1: test_classify_edges_*.
#   M18 V1 on an m = 4 or adjoint record: test_pinned_sets_and_kernels_are_the_cards (default),
#      test_record_pins_sets_and_kernels (R), test_record_recompute_v1_v2_casmo2 (R);
#      test_surrogate_refuses_a_record_kernel_that_is_not_forward_m8 for the loader's check.
#   I2 NaN: test_pair_reading_zero_ref_*, test_reading_d_counts_nan_*.   I3: test_pair_reading_
#      equality_*.   I4: test_v2_*.   I5: test_layer_shares_and_v5_mapping.   I6: test_v4_*.
#   I7: test_v3_*.   I8, I9, I13: the case tests.   I10: test_surrogate_refuses_a_non_fresh_*,
#      test_compare_refuses_a_non_fresh_*.   I11: test_check_leg_*.   I12: test_compare_v*_stops_*.
#   Own: N1/N2/N38 V1 tolerance/slice/measure (test_v1_tie_*), N3 V2 slab column, N4 own without
#   the direct term, N5/N6 R-d counts, N7 phase bound, N8 production/nu band, N9 first-replica
#   direct term in R-e, N10 own steady, N12/N13 K1 mesh and routes, N15 V6 bitwise, N17 case
#   sha checks, N19 V1 not judged, N20 model_error label, N21 fixed omega grid, N24 budget edges,
#   N26 native leg env, N27 R-c core flag, N28 z_lo, N29 unscaled nu_sigma_f, N30 manifest sha,
#   N32 threads, N34 delayed_production, N35 normalize swap, N36 pk detectors, N37 duplicate
#   grid omega. No mutant survives; none is equivalent.
