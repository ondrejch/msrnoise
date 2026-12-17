"""TASK-20261012-04 P10a (addendum 2026-11-11, A4): the MSRE time-binned
kernels (``tools/tfm_msre.py time-kernels banks|generate|run|export|coverage``),
the producer ``('TFM-MSRE P10', 'ce fixed-source kernel', 1)`` in
``msrnoise.tfm.readers`` and its validator checks
(``validate._check_msre_tk_chain``, ``_check_tk_edges``,
``_tk_named_build``).

References are the test author's own:

- the card, A4.3-A4.7: RB1-RB4 (the five banks, bank order, counts 680,
  662, 699, 660, 691, the union in seed order at t = 0), the settings and
  tallies of A4.4 (the P2 edges ``[0, 10^lo .. 10^hi]`` at n per decade,
  72 edges for (-8, -1, 10), 322 for (-9, -1, 40); the collision
  estimator), A4.5 (N the smallest multiple of 1e6 projecting the worst
  replica to 0.8 x 1e-3, at least 1e7; 100 batches of N/100), CT2
  (P_seed = N / r_pilot + init, proceed at <= 3 h, C = min(1.25 P, 3.75 h)),
  TK1 (1e-12 per element and globally), TK2 (1e-10 per element, globally
  and per time bin), TK3 (1e-3), TK4 (born support = bins with sites), TK5
  (reported), TK6 (the check CLI; a p7b2 kernel refused); the 2026-11-12
  owner ruling on SH1 (i) (RB2 bitwise is the reproduction test);
- a synthetic world of this module: the two nested cylindrical meshes of
  ``test_tfm_msre_p2.mesh_pair`` (C2 24 bins, C1 6), a union bank with
  sites at the centres of the fueled C2 bins, a kernel model built here in
  the card's orientation (A (dest, born, time bin), M (moment, dest,
  born)), laid out in the OpenMC flat order by this module's own index
  arithmetic (first filter slowest), five necluster P2 replicas (seeds
  1-5) from ``test_tfm_msre_p2.make_export``;
- with the records of record (skip without ``00runs/``): RB2-RB4 by this
  module's h5py reading of the owl copies of the five state points and
  source.h5, TK1-TK4 from the four kernels and the two pilot kernels with
  numpy, TK3 against the five P3 exports, the coverage N and CT2, the
  generated settings and tallies, the sha256 pins of the records the card
  binds, and TK6 (opt-in ``MSRNOISE_MSRE_P10A_FULL=1``: the check CLI and
  ``bind_fixed_source_set`` on the owl copies, about 1.5 GB read).

The default tests need numpy; the export, banks and real-data tests need
h5py (the CI venv has none: they skip there). Without openmc, ``generate``
runs with this module's stand-ins for the file-source element and the
tally objects and ``banks`` writes source.h5 through this module's
stand-in for ``openmc.write_source_file``.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import readers
from msrnoise.tfm import validate as V

import test_tfm_msre_p2 as P2T
from path_probe import readable_dir, readable_file

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
HAVE_H5PY = importlib.util.find_spec('h5py') is not None
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
needs_h5py = pytest.mark.skipif(not HAVE_H5PY, reason='h5py is not importable (CI venv)')
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

write_json, sha256, load_npz = P2T.write_json, P2T.sha256, P2T.load_npz
TWO_PI = 2.0 * math.pi


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records, code snapshots): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ================================================================ card values

PRODUCER = ('TFM-MSRE P10', 'ce fixed-source kernel', 1)       # A4.1
TK_NPZ = 'tfm_msre_time_kernel.npz'
SPEC_JSON, RUN_JSON = 'msre_tk_spec.json', 'msre_tk_run.json'
TASK, PHASE = 'TASK-20261012-04', 'TFM-MSRE P10'
# fact U2 / Z1: the necluster build (three values; no build record)
NB = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
      'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
      'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
P7B2 = dict(readers.TFM_MSRE_BUILD)                            # the owl build of P2
XS = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'   # A4.2
EDGES_A, EDGES_B = (-8, -1, 10), (-9, -1, 40)                  # A4.4 (the P2 edges)
N_EDGES_A, N_EDGES_B = 72, 322
RB2_COUNTS = {1: 680, 2: 662, 3: 699, 4: 660, 5: 691}          # A4.3 RB2
P3_SITES = 100000                                              # RB3: 1e5 sites per bank
PILOT = {'seed': 900, 'particles': 100000, 'batches': 20}      # A4.4
SEEDS = (901, 902)                                             # A4.4
N_MIN, N_STEP, BATCHES = 10_000_000, 1_000_000, 100            # A4.5
TARGET, MARGIN = 1e-3, 0.8                                     # A4.5
CT1_H, CT2_H, CT2_F, CT2_MAX_H, CT3_H = 2.5, 3.0, 1.25, 3.75, 20.0   # A4.6
RSS_LIMIT = 16e9                                               # A4.6
TK1, TK2, TK3 = 1e-12, 1e-10, 1e-3                             # A4.7
N_FAM = 6


def own_edges(lo: int, hi: int, n: int) -> np.ndarray:
    """[0, 10^lo, ..., 10^hi] at n points per decade, each 10^(lo + k/n)."""
    k = np.arange((hi - lo) * n + 1)
    return np.concatenate([[0.0], 10.0 ** (lo + k / n)])


def assert_p2_edges(e, spec) -> None:
    """e are the P2 edges of spec: the count, 0 exactly, each other edge
    within 1e-14 relative of this module's 10^(lo + k/n) (logspace and the
    power differ in the last bits; neighbouring edges differ by 26 % or
    6 %), increasing."""
    want = own_edges(*spec)
    e = np.asarray(e, dtype=float)
    assert e.shape == want.shape
    assert e[0] == 0.0
    assert np.all(np.abs(e[1:] - want[1:]) <= 1e-14 * want[1:])
    assert np.all(np.diff(e) > 0)


# ================================================================ 1. registry, constants

def test_producer_registry_entry():
    """V1: the producer is registered as a fixed-source kernel with time
    moments, run by tools/tfm_b.py run, spec msre_tk_spec.json; the
    fixed-source mesh is the manifest's mesh_key (V2)."""
    p = tfm.PRODUCERS[PRODUCER]
    assert p is readers.TFM_MSRE_TIME_KERNEL and readers.TK_PRODUCERS == (p,)
    assert (p.role, p.time_moments, p.born_type) == ('fixed_source', True, False)
    assert (p.run_tool, p.spec_name) == ('tfm_b run', SPEC_JSON)
    assert (p.manifest_name, p.npz_name, p.h5_name, p.std_suffix) == (
        'manifest.json', TK_NPZ, None, '_std')
    assert tfm.lookup_producer({'phase': PHASE, 'kind': 'ce fixed-source kernel',
                                'artifact_schema_version': 1}) is p
    assert p not in readers.CYL_PRODUCERS and p not in readers.DC_PRODUCERS
    for k in ('C2', 'C1'):
        m = {'mesh_key': k, 'meshes': {k: P2T.mesh_pair()[0 if k == 'C2' else 1].descriptor()}}
        assert readers.fixed_source_mesh(p, m) == k
    with pytest.raises(tfm.TFMDataError):
        readers.fixed_source_mesh(p, {'mesh_key': 'C2', 'meshes': {
            'C1': P2T.mesh_pair()[1].descriptor()}})


def test_reader_constants_are_the_cards():
    """V3/V8: the P10 builds are the cluster build only; the time edges the
    P2 edges; the necluster entry is fact Z1."""
    assert readers.TFM_MSRE_TK_BUILDS == ('necluster',)
    assert readers.TFM_MSRE_BUILDS['necluster']['build'] == NB
    assert readers.TFM_MSRE_TK_TIME_EDGES == {'time': EDGES_A, 'time_global': EDGES_B}
    assert readers.TFM_MSRE_TK_EDGE_RTOL == 1e-14
    assert_p2_edges(V.tk_time_edges(*EDGES_A), EDGES_A)
    assert_p2_edges(V.tk_time_edges(*EDGES_B), EDGES_B)
    assert readers.TFM_MSRE_XS_SHA256 == XS


def test_tool_strings_equal_the_readers_copies():
    assert TM.TK_NORMALIZATION == readers.TFM_MSRE_TK_NORMALIZATION
    assert TM.TK_LAYOUT == readers.TFM_MSRE_TK_LAYOUT
    assert TM.TK_CONVENTION == readers.TFM_MSRE_TK_CONVENTION
    assert TM.KIND_TK_EXPORT == PRODUCER[1] and TM.PHASE_P10 == PHASE
    assert (TM.TK_SPEC_JSON, TM.TK_RUN_JSON, TM.TK_NPZ) == (SPEC_JSON, RUN_JSON, TK_NPZ)


def test_tool_numbers_are_the_cards():
    """A4.3-A4.7 numbers (T10, T12, T13, K10)."""
    assert TM.RB2_COUNTS == RB2_COUNTS and TM.P3_SEEDS == (1, 2, 3, 4, 5)
    assert TM.P3_BANK_SITES == P3_SITES
    assert TM.TK_PILOT_SEED == PILOT['seed'] and TM.TK_SEEDS == SEEDS
    assert TM.TK_BUDGETS['pilot'] == {'particles': PILOT['particles'],
                                      'batches': PILOT['batches']}
    assert TM.TK_BUDGETS['production'] == {'batches': BATCHES}
    assert (TM.TK_N_MIN, TM.TK_N_STEP) == (N_MIN, N_STEP)
    assert (TM.TK_COVERAGE_TARGET, TM.TK_COVERAGE_MARGIN) == (TARGET, MARGIN)
    assert TM.CT1_CAP_S == CT1_H * 3600 and TM.CT2_LIMIT_S == CT2_H * 3600
    assert (TM.CT2_FACTOR, TM.CT2_MAX_S) == (CT2_F, CT2_MAX_H * 3600)
    assert TM.CT3_LIMIT_S == CT3_H * 3600 and TM.TK_RSS_LIMIT == RSS_LIMIT
    assert (TM.TK1_RTOL, TM.TK2_RTOL, TM.TK3_MAX, TM.TK5_EDGE_S) == (TK1, TK2, TK3, 1e-3)
    assert TM.P3_STATEPOINT_SHA256[1].startswith('a26bffc1')
    assert TM.P3_STATEPOINT_SHA256[5].startswith('f4377152')


def test_tool_time_edges_are_the_p2_edges():
    """K1/T14: A = time_edges(-8, -1, 10) (72 edges, 0 and 1e-8..0.1 s),
    B = time_edges(-9, -1, 40) (322 edges)."""
    e = TM._tk_time_edges()
    assert set(e) == {'A', 'B'}
    assert len(e['A']) == N_EDGES_A and len(e['B']) == N_EDGES_B
    assert_p2_edges(e['A'], EDGES_A)
    assert_p2_edges(e['B'], EDGES_B)
    assert e['A'][1] == pytest.approx(1e-8, rel=1e-15) and e['A'][-1] == pytest.approx(0.1)


def test_tally_set_is_the_cards():
    """A4.4 (K7, T14, T15): per mesh [MeshBorn, Mesh, Time A] and [MeshBorn,
    Mesh, LifetimeMoment(2)] x nu-fission on that mesh's filters; globally
    [Time B], [LifetimeMoment(2)], [Time B, LifetimeMoment(2)] x nu-fission and
    (n,2n), (n,3n), (n,4n); the collision estimator on every tally."""
    F2, F1 = P2T.mesh_pair()
    meshes = {'C2': F2.descriptor(), 'C1': F1.descriptor()}
    edges = {'A': list(own_edges(*EDGES_A)), 'B': list(own_edges(*EDGES_B))}
    t = TM.tk_tallies(meshes, edges)
    assert sorted(t) == sorted([f'{k}_{s}' for k in meshes for s in ('tk_time_elem',
                                                                      'tk_mom_elem')]
                               + ['tk_time_glob', 'tk_mom_glob', 'tk_time_mom', 'tk_nxn'])
    ids = [x['id'] for x in t.values()]
    assert len(set(ids)) == len(ids)
    for name, x in t.items():
        assert x['estimator_xml'] == 'collision' and x['estimator_expected'] == 'collision'
        types_ = [f['type'] for f in x['filters']]
        if x['mesh'] is not None:
            m = meshes[x['mesh']]
            assert name.startswith(x['mesh'] + '_')
            assert x['scores'] == ['nu-fission']
            assert types_[:2] == ['MeshBorn', 'Mesh']
            for f in x['filters'][:2]:
                assert f['mesh'] == x['mesh'] and f['id'] == m['filter_ids'][f['type']]
                assert f['n_bins'] == m['n_bins']
            if x['suffix'] == 'tk_time_elem':
                assert types_[2] == 'Time'
                assert x['filters'][2]['edges'] == edges['A']
            else:
                assert types_[2] == 'LifetimeMoment' and x['filters'][2]['order'] == 2
        else:
            want = {'tk_time_glob': (['Time'], ['nu-fission']),
                    'tk_mom_glob': (['LifetimeMoment'], ['nu-fission']),
                    'tk_time_mom': (['Time', 'LifetimeMoment'], ['nu-fission']),
                    'tk_nxn': ([], ['(n,2n)', '(n,3n)', '(n,4n)'])}[name]
            assert (types_, x['scores']) == want
            for f in x['filters']:
                if f['type'] == 'Time':
                    assert f['edges'] == edges['B']
                else:
                    assert f['order'] == 2


# ================================================================ 2. site bins, RB2

def test_site_bins_against_this_modules_location():
    """TK4's reference: the flat bin of a site, r = hypot, phi in [0, 2 pi),
    bin i holds e[i] <= v < e[i+1]; -1 outside (on the outer edge too)."""
    F2, F1 = P2T.mesh_pair()
    rng = np.random.default_rng(20261112)
    n = 400
    r = rng.uniform(0.0, 3.4, n)
    r[:4] = [0.0, 1.0, 2.5, 3.0]              # on edges; r = 3.0 is outside
    phi = rng.uniform(0.0, TWO_PI, n)
    phi[4:6] = [math.pi, 0.0]
    z = rng.uniform(-1.3, 2.2, n)
    z[6:8] = [0.0, 2.0]                       # z = 2.0 is outside
    bank = {'r': {'x': r * np.cos(phi), 'y': r * np.sin(phi), 'z': z}}
    for M in (F2, F1):
        got = TM.site_bins(bank, M.descriptor())
        for i in range(n):
            rr = math.hypot(bank['r']['x'][i], bank['r']['y'][i])
            pp = math.atan2(bank['r']['y'][i], bank['r']['x'][i]) % TWO_PI
            inside = M.r[0] <= rr < M.r[-1] and M.z[0] <= z[i] < M.z[-1]
            assert got[i] == (M.locate((rr, pp, z[i])) if inside else -1), i


def delayed_bank(n=60, seed=7):
    """A bank in OpenMC's source dtype: delayed_group 0..6, distinct E."""
    dt = source_dtype()
    b = np.zeros(n, dtype=dt)
    i = np.arange(n)
    b['E'] = 1.0e3 + 1.234567e5 * ((i * 0.6180339887498949 + seed * 0.1) % 1.0) + i
    b['wgt'] = 1.0 + 0.01 * (i % 5)
    b['delayed_group'] = ((i * 3 + seed) % 7).astype(np.int32)
    b['time'] = 1e-4 * (i + 1)
    b['r']['x'], b['r']['y'], b['r']['z'] = 0.1 * i, 0.2, 0.5
    b['u']['z'] = 1.0
    return b


def own_delayed(bank) -> dict:
    sel = np.asarray(bank['delayed_group']) >= 1
    return {'E': np.asarray(bank['E'], dtype=np.float64)[sel].copy(),
            'wgt': np.asarray(bank['wgt'], dtype=np.float64)[sel].copy(),
            'delayed_group': np.asarray(bank['delayed_group'])[sel].astype(np.int32)}


def _rb2(monkeypatch, bank, ref, count=None):
    n = int(np.count_nonzero(bank['delayed_group'] >= 1)) if count is None else count
    monkeypatch.setitem(TM.RB2_COUNTS, 1, n)
    return TM.rb2_record(1, bank, ref)


def test_rb2_bank_order_bitwise(monkeypatch):
    """RB2 passes on the delayed-born sites (delayed_group >= 1, family 1
    included, prompt 0 excluded) in bank order with the count of record."""
    b = delayed_bank()
    assert set(np.unique(b['delayed_group'])) == set(range(7))
    rec = _rb2(monkeypatch, b, own_delayed(b))
    assert rec['pass'] is True and all(rec['fields_bitwise'].values())
    assert rec['counts']['rerun'] == int(np.count_nonzero(b['delayed_group'] >= 1))


def test_rb2_refuses_another_order(monkeypatch):
    """K11: the same sites in another order fail (sorted comparison is not
    bank order)."""
    b = delayed_bank()
    ref = own_delayed(b)
    perm = np.roll(np.arange(ref['E'].size), 1)
    rec = _rb2(monkeypatch, b, {k: v[perm] for k, v in ref.items()})
    assert rec['pass'] is False and not rec['fields_bitwise']['E']


@pytest.mark.parametrize('case', ['count_of_record', 'family1_dropped', 'prompt_added',
                                  'float32_E', 'one_ulp_E', 'one_ulp_wgt', 'family_int64',
                                  'family_uint32'])
def test_rb2_refusals(monkeypatch, case):
    """T1 (counts; the delayed_group >= 1 rule), T2 (dtype; bitwise, not
    allclose; families as uint32 have the same bytes and values as int32,
    so only the dtype tells them apart)."""
    b = delayed_bank()
    ref = own_delayed(b)
    count = None
    if case == 'count_of_record':
        count = int(ref['E'].size) + 1
    elif case == 'family1_dropped':
        sel = ref['delayed_group'] > 1
        ref = {k: v[sel] for k, v in ref.items()}
    elif case == 'prompt_added':
        sel = np.asarray(b['delayed_group']) >= 0
        ref = {'E': np.asarray(b['E'])[sel], 'wgt': np.asarray(b['wgt'])[sel],
               'delayed_group': np.asarray(b['delayed_group'])[sel].astype(np.int32)}
        count = int(ref['E'].size)
    elif case == 'float32_E':
        ref['E'] = ref['E'].astype(np.float32)
    elif case == 'one_ulp_E':
        ref['E'][3] = np.nextafter(ref['E'][3], np.inf)
    elif case == 'one_ulp_wgt':
        ref['wgt'][0] = np.nextafter(ref['wgt'][0], 0.0)
    elif case == 'family_int64':
        ref['delayed_group'] = ref['delayed_group'].astype(np.int64)
    elif case == 'family_uint32':
        ref['delayed_group'] = ref['delayed_group'].astype(np.uint32)
        assert ref['delayed_group'].tobytes() == own_delayed(b)['delayed_group'].tobytes()
    rec = _rb2(monkeypatch, b, ref, count)
    assert rec['pass'] is False, case


# ================================================================ 3. TK1, TK2, TK4, TK5 (units)

def _bounds_time(e):
    """A representative time inside each bin [lo, hi): the geometric mean
    (the midpoint for the first bin)."""
    lo, hi = e[:-1], e[1:]
    return np.where(lo > 0, np.sqrt(lo * hi), 0.5 * hi)


def small_kernel(n=4, seed=3):
    """A kernel dict on n bins: A (d, b, j) on the P2 edges, M from A with
    each bin's time inside its bounds, the global histogram on edges B."""
    ea, eb = own_edges(*EDGES_A), own_edges(*EDGES_B)
    ta, tb = _bounds_time(ea), _bounds_time(eb)
    d, b, j = np.meshgrid(np.arange(n), np.arange(n), np.arange(ea.size - 1), indexing='ij')
    A = 1e-3 * (1.0 + 0.1 * ((3 * d + b + seed) % 5)) * (
        np.exp(-((j - 20 - 3 * b - d) / 7.0) ** 2) + 1e-6)
    M = np.stack([A.sum(axis=-1), (A * ta).sum(axis=-1), (A * ta ** 2).sum(axis=-1)])
    jb = np.arange(eb.size - 1)
    h = 0.4 * np.exp(-((jb - 150) / 30.0) ** 2) + 1e-9
    TMm = np.stack([h, h * tb, h * tb ** 2])
    G = TMm.sum(axis=1)
    return {'A_mean': A, 'M_mean': M, 'hist_B_mean': h, 'global_moments_mean': G,
            'time_bin_moments_B_mean': TMm}, ea, eb


def _checks(kern, ea, eb, site=None):
    n = kern['M_mean'].shape[1]
    site = np.ones(n, dtype=bool) if site is None else site
    return TM.tk_checks(kern, ea, eb, site, 0)


def test_tk_checks_pass_on_the_model():
    kern, ea, eb = small_kernel()
    c = _checks(kern, ea, eb)
    assert c['TK1']['pass'] and c['TK2']['pass'] and c['TK4']['pass']
    assert c['TK1']['per_element_max_rel'] <= 1e-15 and c['TK1']['global_rel'] <= 1e-15


@pytest.mark.parametrize('rel,ok', [(5e-13, True), (5e-12, False), (5e-11, False)])
def test_tk1_per_element_in_a_small_element(rel, ok):
    """K9, T8: TK1 judges sum_j A = M0 per element relative to that
    element's M0 at 1e-12: a deviation of 5e-12 in an element holding 1e-7
    of the largest M0 fails (the global sums are untouched)."""
    kern, ea, eb = small_kernel()
    A, M = kern['A_mean'], kern['M_mean']
    A[2, 1] *= 1e-7 / (A[2, 1].sum() / M[0].max())
    M[0, 2, 1] = A[2, 1].sum()
    M[1, 2, 1] = (A[2, 1] * _bounds_time(ea)).sum()
    M[2, 2, 1] = (A[2, 1] * _bounds_time(ea) ** 2).sum()
    assert _checks(kern, ea, eb)['TK1']['pass']
    M[0, 2, 1] *= 1.0 + rel
    c = _checks(kern, ea, eb)
    assert c['TK1']['global_rel'] <= 1e-15
    assert c['TK1']['pass'] is ok
    assert c['TK1']['per_element_max_rel'] == pytest.approx(rel, rel=1e-3)


@pytest.mark.parametrize('rel,ok', [(5e-13, True), (5e-12, False)])
def test_tk1_global(rel, ok):
    kern, ea, eb = small_kernel()
    kern['global_moments_mean'][0] *= 1.0 + rel
    assert _checks(kern, ea, eb)['TK1']['pass'] is ok


def test_tk2_per_time_bin_is_judged():
    """T7: one time bin's first moment above hist x its upper edge fails
    TK2 although the per-element and global containment hold."""
    kern, ea, eb = small_kernel()
    TMm, h = kern['time_bin_moments_B_mean'], kern['hist_B_mean']
    j = 140
    TMm[1, j] = h[j] * eb[j + 1] * (1.0 + 1e-8)
    kern['global_moments_mean'] = TMm.sum(axis=1)
    c = _checks(kern, ea, eb)
    assert c['TK2']['per_element']['worst_violation_rel'] <= TK2
    assert c['TK2']['global']['worst_violation_rel'] <= TK2
    assert c['TK2']['per_time_bin']['worst_violation_rel'] > TK2
    assert c['TK2']['pass'] is False


def test_tk2_global_is_judged():
    """The global second moment above the global histogram's upper bound
    fails TK2 while every time bin's own moments stay inside."""
    kern, ea, eb = small_kernel()
    h = kern['hist_B_mean']
    kern['global_moments_mean'][2] = (h * eb[1:] ** 2).sum() * (1.0 + 1e-8)
    c = _checks(kern, ea, eb)
    assert c['TK2']['per_time_bin']['worst_violation_rel'] < 0
    assert c['TK2']['global']['worst_violation_rel'] > TK2 and c['TK2']['pass'] is False


def test_tk2_per_element_is_judged():
    kern, ea, eb = small_kernel()
    kern['M_mean'][2, 0, 3] = (kern['A_mean'][0, 3] * ea[1:] ** 2).sum() * (1.0 + 1e-8)
    c = _checks(kern, ea, eb)
    assert c['TK2']['pass'] is False and c['TK2']['per_time_bin']['worst_violation_rel'] < 0


def test_tk4_support_reads_m0_and_a():
    """T6: a born column with M0 > 0 and no time-binned production is in the
    support (it holds sites: TK4 passes while TK1 fails); a column holding
    sites without any production fails TK4."""
    kern, ea, eb = small_kernel()
    kern['A_mean'][:, 2, :] = 0.0
    c = _checks(kern, ea, eb)
    assert c['TK4']['pass'] is True and c['TK1']['pass'] is False
    kern, ea, eb = small_kernel()
    kern['A_mean'][:, 1, :] = 0.0
    kern['M_mean'][:, :, 1] = 0.0
    c = _checks(kern, ea, eb)
    assert c['TK4']['pass'] is False and c['TK4']['sites_not_support'] == [1]
    site = np.array([True, False, True, True])
    c = _checks(kern, ea, eb, site)
    assert c['TK4']['pass'] is True


def test_tk5_late_share_from_the_edge_nearest_1ms():
    """T9: the share at and above 1 ms counts the bin whose lower edge is
    the edge nearest 1e-3 s (on the P2 edges that edge is 1e-3 itself)."""
    eb = own_edges(*EDGES_B)
    i = int(np.argmin(np.abs(eb - 1e-3)))
    assert abs(eb[i] - 1e-3) <= 1e-14 * 1e-3
    h = np.zeros(eb.size - 1)
    h[i] = 3.0
    h[i - 1] = 5.0
    h[i + 7] = 2.0
    got = TM.tk_late_share(eb, h)
    assert got['edge_index'] == i and got['mass_share'] == pytest.approx(0.5, rel=1e-15)
    ea = own_edges(*EDGES_A)
    k = int(np.argmin(np.abs(ea - 1e-3)))
    h = np.zeros(ea.size - 1)
    h[k] = 1.0
    h[k - 1] = 1.0
    assert TM.tk_late_share(ea, h)['mass_share'] == pytest.approx(0.5, rel=1e-15)


def own_consistency(M, Ms, em: dict) -> dict:
    """TK5 z of this module: per quantity, fixed-source value with the
    uncorrelated ratio sigma against the replica mean, se = sd/sqrt(R)."""
    seeds = sorted(em)
    hot = np.unravel_index(int(np.argmax(em[seeds[0]][0])), em[seeds[0]][0].shape)

    def ratio(n1, s1, n0, s0):
        return n1 / n0, abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2)
    fs = {'global': ratio(M[1].sum(), math.sqrt((Ms[1] ** 2).sum()), M[0].sum(),
                          math.sqrt((Ms[0] ** 2).sum())),
          'dominant_element': ratio(M[1][hot], Ms[1][hot], M[0][hot], Ms[0][hot]),
          'second_moment_global': ratio(M[2].sum(), math.sqrt((Ms[2] ** 2).sum()), M[0].sum(),
                                        math.sqrt((Ms[0] ** 2).sum()))}
    eig = {'global': [em[s][1].sum() / em[s][0].sum() for s in seeds],
           'dominant_element': [em[s][1][hot] / em[s][0][hot] for s in seeds],
           'second_moment_global': [em[s][2].sum() / em[s][0].sum() for s in seeds]}
    out = {}
    for k, (v, s) in fs.items():
        x = np.array(eig[k])
        se = x.std(ddof=1) / math.sqrt(x.size)
        out[k] = (v - x.mean()) / math.sqrt(s * s + se * se)
    return out


def test_tk5_consistency_on_stand_in_moments():
    """T18: z against the replica mean with the standard error (not the
    lowest seed's sd)."""
    rng = np.random.default_rng(5)
    em = {s: np.abs(rng.normal(1.0, 0.2, (3, 5, 5))) * np.array([1.0, 1e-2, 2e-4])[:, None, None]
          for s in (1, 2, 3, 4, 5)}
    M = np.abs(rng.normal(1.0, 0.2, (3, 5, 5))) * np.array([1.0, 1e-2, 2e-4])[:, None, None]
    Ms = 0.01 * M
    got = TM.tk_consistency(M, Ms, em)
    want = own_consistency(M, Ms, em)
    for k, z in want.items():
        assert got['z'][k] == pytest.approx(z, rel=1e-12), k


# ================================================================ 4. coverage model (A4.5)

def sparse_replicas(R=5, n=30, seed=11):
    """R replica M0 (dest, born) with partly different supports: element
    (d, b) is present in replica r when u < q(d, b)."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.5, 1.5, (n, n)) * np.exp(-0.15 * np.abs(np.subtract.outer(
        np.arange(n), np.arange(n))))
    q = np.clip(0.3 + 2.0 * w, 0.0, 0.999)
    out = {}
    for r in range(1, R + 1):
        u = rng.uniform(0.0, 1.0, (n, n))
        out[r] = np.where(u < q, w, 0.0)
    return out


def own_coverage(m0, n_eig, pilot, n_p, has_site, margin=MARGIN):
    seeds = sorted(m0)
    means = []
    for k in range(1, len(seeds)):
        vals = []
        for s in seeds:
            for comb in itertools.combinations([o for o in seeds if o != s], k):
                cov = np.zeros(m0[s].shape, dtype=bool)
                for o in comb:
                    cov |= m0[o] > 0
                vals.append(m0[s][(m0[s] > 0) & ~cov].sum() / m0[s].sum())
        means.append((k * n_eig, float(np.mean(vals))))
    (h1, a1), (h2, a2) = means[-2], means[-1]
    alpha = math.log(a1 / a2) / math.log(h2 / h1)
    t = margin * TARGET
    need = {}
    for s in seeds:
        fl = m0[s][:, ~has_site].sum() / m0[s].sum()
        sh = m0[s][(m0[s] > 0) & ~(pilot > 0)].sum() / m0[s].sum()
        need[s] = n_p * ((sh - fl) / (t - fl)) ** (1.0 / alpha) if sh > fl else float(n_p)
    req = max(need.values())
    return alpha, need, req, max(N_MIN, int(math.ceil(req / N_STEP)) * N_STEP)


def _pilot_from(m0, keep=0.97, seed=2):
    rng = np.random.default_rng(seed)
    ref = m0[1] + m0[2]
    return np.where((ref > 0) & (rng.uniform(0, 1, ref.shape) < keep), 1.0, 0.0)


def test_coverage_model_against_this_modules_projection():
    """K10, T10, T11: N_seed = max(1e7, the next multiple of 1e6 of the
    largest per-replica need) at 0.8 x 1e-3; preconditions make the margin
    1.0, the best replica and the unrounded N each give another N_seed."""
    m0 = sparse_replicas()
    has = np.ones(30, dtype=bool)
    pilot = _pilot_from(m0)
    n_eig = 10_000_000
    alpha, need, req, nseed = own_coverage(m0, n_eig, pilot, 1, has)
    n_p = int(3.27e7 / (req / 1))                   # scale the pilot: N_required about 3.3e7
    alpha, need, req, nseed = own_coverage(m0, n_eig, pilot, n_p, has)
    _, _, req10, nseed10 = own_coverage(m0, n_eig, pilot, n_p, has, margin=1.0)
    best = min(need.values())
    assert req > N_MIN and nseed != nseed10 and math.ceil(best / N_STEP) * N_STEP != nseed
    assert req % N_STEP != 0
    got = TM.tk_coverage_model(m0, n_eig, pilot, n_p, has)
    assert got['margin'] == MARGIN and got['target_effective'] == pytest.approx(8e-4, rel=1e-15)
    assert got['eigenvalue_proxy']['alpha'] == pytest.approx(alpha, rel=1e-12)
    assert got['N_required'] == pytest.approx(req, rel=1e-12)
    assert got['N_seed'] == nseed and got['N_seed'] % N_STEP == 0
    assert got['projected_worst'] <= MARGIN * TARGET * (1 + 1e-12)
    for s, v in need.items():
        assert got['N_required_per_seed'][str(s)] == pytest.approx(v, rel=1e-12)


def test_coverage_floor_1e7():
    """T10: a pilot that already projects below the target gives N = 1e7."""
    m0 = sparse_replicas()
    has = np.ones(30, dtype=bool)
    pilot = _pilot_from(m0, keep=1.0)
    _, _, req, nseed = own_coverage(m0, 10_000_000, pilot, 100000, has)
    assert req < N_MIN and nseed == N_MIN
    assert TM.tk_coverage_model(m0, 10_000_000, pilot, 100000, has)['N_seed'] == N_MIN


def test_coverage_floor_columns_without_sites():
    """The floor: a replica's production in born columns without a site is
    unreachable; a floor above 0.8e-3 is refused."""
    m0 = sparse_replicas()
    has = np.ones(30, dtype=bool)
    has[29] = False
    pilot = _pilot_from(m0)
    fl = {s: m0[s][:, 29].sum() / m0[s].sum() for s in m0}
    if max(fl.values()) >= MARGIN * TARGET:
        with pytest.raises(ValueError, match='floor'):
            TM.tk_coverage_model(m0, 10_000_000, pilot, 100000, has)
    for s in m0:
        m0[s][:, 29] *= 1e-6
    got = TM.tk_coverage_model(m0, 10_000_000, pilot, 100000, has)
    for s in m0:
        assert got['floor_columns_without_sites'][str(s)] == pytest.approx(
            m0[s][:, 29].sum() / m0[s].sum(), rel=1e-12)


def test_ct2_projection_includes_the_initialization(tmp_path):
    """T12: P = histories / the pilot's active rate + its initialization."""
    d = tmp_path / 'pilot'
    d.mkdir()
    (d / TM.B.RUN_LOG).write_text(' Total time for initialization     = 1.2500e+02 seconds\n'
                                  ' Calculation Rate (active)         = 2500.5 particles/second\n')
    spec = {'budget': {'particles': 120000, 'batches': 100}}
    p = TM.tk_projection(spec, d)
    assert p['projection_s'] == pytest.approx(1.2e7 / 2500.5 + 125.0, rel=1e-15)


# ================================================================ 5. the synthetic world

F2, F1 = P2T.mesh_pair()
NM = P2T.own_nesting(F2, F1)
FUELED2 = np.array([ir != P2T.CAN_RING['C2'] for ir, _, _ in F2.indices()])
FUELED1 = np.array([ir != P2T.CAN_RING['C1'] for ir, _, _ in F1.indices()])
assert sorted(set(NM[FUELED2].tolist())) == np.flatnonzero(FUELED1).tolist()
C2_DECK = P2T.C2_DECK


def descs() -> dict:
    return {'C2': F2.descriptor(), 'C1': F1.descriptor()}


def source_dtype():
    """OpenMC's source-bank dtype (state points and source.h5 of record)."""
    xyz = [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]
    return np.dtype([('r', xyz), ('u', xyz), ('E', '<f8'), ('time', '<f8'), ('wgt', '<f8'),
                     ('delayed_group', '<i4'), ('surf_id', '<i4'), ('particle', '<i4')])


def union_bank() -> np.ndarray:
    """Sites at the centres of every fueled C2 bin (1 or 2 each) and one
    outside the meshes; times nonzero (the union zeroes them)."""
    rows = []
    for d, (r, p, z) in enumerate(F2.centres()):
        if FUELED2[d]:
            for k in range(1 + d % 2):
                rows.append((r * (1 + 0.01 * k), p, z))
    rows.append((5.0, 0.3, 0.5))
    b = np.zeros(len(rows), dtype=source_dtype())
    for i, (r, p, z) in enumerate(rows):
        b[i]['r'] = (r * math.cos(p), r * math.sin(p), z)
        b[i]['u'] = (0.0, 0.0, 1.0)
    i = np.arange(b.size)
    b['E'] = 2.0e5 + 1.0e3 * i
    b['wgt'] = 1.0
    b['delayed_group'] = (i % 7).astype(np.int32)
    b['particle'] = 2112
    return b


def write_h5_bank(path: Path, bank, attrs=None, extra=None) -> None:
    import h5py
    with h5py.File(path, 'w') as f:
        for k, v in (attrs or {}).items():
            f.attrs[k] = v
        f.create_dataset('source_bank', data=bank)
        for k, v in (extra or {}).items():
            f.create_dataset(k, data=v)


def bank_record(d: Path, *, checks=None, of_record=False, bank=None) -> tuple[Path, str]:
    """tk_banks.json + source.h5 as `banks` writes them (the fields generate
    reads)."""
    d.mkdir(parents=True)
    bank = union_bank() if bank is None else bank
    b0 = bank.copy()
    b0['time'] = 0.0
    write_h5_bank(d / 'source.h5', b0, {'filetype': np.bytes_(b'source'),
                                        'version': np.array([18, 2])})
    rec = {'kind': TM.KIND_TK_BANKS, 'phase': PHASE, 'task': TASK, 'of_record': of_record,
           'checks': dict({k: True for k in ('RB1', 'RB2', 'RB3', 'RB4', 'all_five_seeds')},
                          **(checks or {})),
           'source_file': {'name': 'source.h5', 'sha256': sha256(d / 'source.h5'),
                           'n_sites': int(b0.size), 'time': 'all 0.0',
                           'statepoint_sha256': [hashlib.sha256(f'sp{s}'.encode()).hexdigest()
                                                 for s in range(1, 6)]}}
    return d, write_json(d / TM.TK_BANKS_JSON, rec)


def coverage_record(d: Path, n_seed=10_000_000, proceed=True) -> tuple[Path, str]:
    d.mkdir(parents=True)
    rec = {'kind': TM.KIND_TK_COVERAGE, 'phase': PHASE, 'N_seed': n_seed,
           'CT2': {'proceed': proceed, 'P_seed_s': 3600.0 if proceed else 4e4}}
    return d, write_json(d / TM.TK_COVERAGE_JSON, rec)


def stub_file_source():
    el = ET.Element('source', {'type': 'file', 'strength': '1.0', 'file': 'source.h5'})
    return el


class World:
    """The tool's meshes patched to this module's; a bank record; the five
    necluster P2 replicas (seeds 1-5) with their state-point pins; and,
    without openmc, the stand-ins for the file-source element and tallies."""

    def __init__(self, tmp: Path, mp):
        self.tmp, self.mp = Path(tmp), mp
        mp.setattr(TM, 'eigen_mesh_specs', descs)
        self.bank = union_bank()
        self.banks = bank_record(self.tmp / 'banks')
        self.deck_sha = TM.P.deck_sha256(C2_DECK)
        if not HAVE_OPENMC:
            mp.setattr(TM, '_file_source_element', stub_file_source)
            mp.setattr(TM, 'build_eigen_tallies', lambda spec: (None, P2T._StubTallies()))
        self.replicas = {}
        pins = {}
        for s in (1, 2, 3, 4, 5):
            e = necluster_replica(self.tmp / 'p3', s, self.deck_sha)
            self.replicas[s] = e
            pins[s] = e.m()['statepoint_sha256']
        mp.setattr(TM, 'P3_STATEPOINT_SHA256', pins)

    def replica_dirs(self) -> list:
        return [str(self.replicas[s].root) for s in (1, 2, 3, 4, 5)]


def necluster_replica(tmp: Path, s: int, deck_sha: str, build=None, name=None) -> P2T.Export:
    """A synthetic TFM-MSRE P2 export of the necluster build (P3's replica s)."""
    b = NB if build is None else build
    e = P2T.make_export(tmp, seed=s, name=name or f'p3seed{s}', build=b,
                        arrays=P2T.model(900 + s)[2])
    bname = 'necluster' if b == NB else 'p7b2'

    def man(m):
        m['deck_sha256'] = deck_sha
        if bname == 'necluster':
            m['build_name'], m['build_record'] = 'necluster', None
    e.edit(man)

    def spec(x):
        x['deck_sha256'] = deck_sha
        if bname == 'necluster':
            x['build_name'] = 'necluster'
    e.edit_run_file('msre_eigen_spec.json', spec, 'spec')
    if bname == 'necluster':
        e.edit_run_file('msre_eigen_run.json', lambda r: r['prerun_check'][
            'build_of_record'].update(name='necluster', expected=dict(NB)), 'run_record')
    return e


@pytest.fixture
def world(tmp_path, monkeypatch):
    pytest.importorskip('h5py')  # the bank records are h5py files; CI has none
    return World(tmp_path, monkeypatch)


def gen(world, out, *, budget='production', seed=901, banks=None, coverage=None, extra=()):
    bdir, bsha = banks or world.banks
    cov = []
    if budget == 'production':
        cdir, csha = coverage or coverage_record(Path(out).parent / f'cov_{Path(out).name}')
        cov = ['--coverage', str(cdir), '--coverage-sha256', csha]
    return TM.main(['time-kernels', 'generate', '--budget', budget, '--seed', str(seed),
                    '--banks', str(bdir), '--banks-sha256', bsha, '--deck', str(C2_DECK),
                    '--out-dir', str(out), *cov, *extra])


# ------------------------------------------------------------------ 5a. generate

def parse_settings(path: Path) -> ET.Element:
    return ET.parse(path).getroot()


def test_generate_production_run_directory(world, tmp_path):
    """A4.4/A4.5 (K5, K6, T13): deck c2 geometry and materials byte for
    byte; settings: fixed source, N/100 particles x 100 batches from the
    coverage record, the seed, create_fission_neutrons false, the file
    source source.h5, no inactive, output/tallies false, the opt-in line
    exactly once and true; the spec's settings, edges, tallies, build."""
    out = tmp_path / 'seed901'
    cov = coverage_record(tmp_path / 'cov', n_seed=23_000_000)
    assert gen(world, out, coverage=cov) == 0
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C2_DECK / n).read_bytes()
    assert sha256(out / 'source.h5') == sha256(world.banks[0] / 'source.h5')
    root = parse_settings(out / 'settings.xml')
    assert root.findtext('run_mode').strip() == 'fixed source'
    assert int(root.findtext('particles')) == 230000 and int(root.findtext('batches')) == 100
    assert int(root.findtext('seed')) == 901
    assert root.find('inactive') is None
    cfn = root.findall('create_fission_neutrons')
    assert len(cfn) == 1 and cfn[0].text.strip() == 'false'
    opt = root.findall('secondary_birth_inheritance')
    assert len(opt) == 1 and opt[0].text.strip() == 'true'
    srcs = root.findall('source')
    assert len(srcs) == 1
    s = srcs[0]
    fname = s.get('file') if s.get('file') is not None else s.findtext('file')
    assert s.get('type') == 'file' and fname.strip() == 'source.h5'
    assert root.find('output').findtext('tallies').strip() == 'false'
    spec = json.loads((out / SPEC_JSON).read_text())
    assert spec['kind'] == 'fixed source' and spec['phase'] == PHASE
    assert spec['settings'] == {'run_mode': 'fixed source', 'energy_mode': 'continuous-energy',
                                'particles': 230000, 'batches': 100, 'seed': 901,
                                'create_fission_neutrons': False, 'time': 0.0}
    assert spec['budget']['histories_total'] == 23_000_000
    assert spec['build_name'] == 'necluster' and spec['expected_build'] == NB
    assert spec['build_record'] is None
    assert_p2_edges(spec['time_edges']['A'], EDGES_A)
    assert_p2_edges(spec['time_edges']['B'], EDGES_B)
    assert spec['meshes'] == descs()
    assert spec['source_file']['sha256'] == sha256(out / 'source.h5')
    assert spec['inputs_sha256'] == {n: sha256(out / n) for n in (*TM.P.RUN_INPUTS,
                                                                    'source.h5')}
    assert spec['of_record'] is False          # the bank record is not of record
    for t in spec['tallies'].values():
        assert t['estimator_xml'] == 'collision'


@needs_openmc
def test_generate_tallies_xml(world, tmp_path):
    """K7, T14, T15 on the written tallies.xml (OpenMC's XML): each mesh
    tally on its own mesh's filters, whose mesh has that mesh's edges; the
    Time filters' bins the P2 edges; estimator collision on every tally."""
    out = tmp_path / 'pilot'
    assert gen(world, out, budget='pilot', seed=900) == 0
    root = ET.parse(out / 'tallies.xml').getroot()
    meshes = {m.get('id'): m for m in root.findall('mesh')}
    filters = {f.get('id'): f for f in root.findall('filter')}
    d = descs()
    by_id = {str(v['id']): k for k, v in d.items()}
    for mid, m in meshes.items():
        k = by_id[mid]
        assert floats(m.findtext('r_grid')).tolist() == d[k]['r_edges']
        assert floats(m.findtext('z_grid')).tolist() == d[k]['z_edges']
        assert floats(m.findtext('phi_grid')).tolist() == d[k]['phi_edges']
    tallies = root.findall('tally')
    assert len(tallies) == 8
    n_time = {'A': 0, 'B': 0}
    for t in tallies:
        assert t.findtext('estimator').strip() == 'collision'
        fids = t.findtext('filters', '').split()
        kinds = [filters[f].get('type') for f in fids]
        mesh_ids = {filters[f].findtext('bins').strip() for f in fids
                    if filters[f].get('type') in ('meshborn', 'mesh')}
        assert len(mesh_ids) <= 1
        for f in fids:
            if filters[f].get('type') == 'time':
                e = floats(filters[f].findtext('bins'))
                which = 'A' if mesh_ids else 'B'
                assert_p2_edges(e, EDGES_A if which == 'A' else EDGES_B)
                n_time[which] += 1
        if mesh_ids:
            assert kinds[:2] == ['meshborn', 'mesh']
    assert n_time == {'A': 2, 'B': 2}


def floats(text) -> np.ndarray:
    return np.array([float(x) for x in (text or '').split()], dtype=float)


def test_generate_pilot_budget(world, tmp_path):
    out = tmp_path / 'pilot'
    assert gen(world, out, budget='pilot', seed=900) == 0
    root = parse_settings(out / 'settings.xml')
    assert (int(root.findtext('particles')), int(root.findtext('batches'))) == (100000, 20)
    spec = json.loads((out / SPEC_JSON).read_text())
    assert spec['pilot'] is True and spec['of_record'] is False


@pytest.mark.parametrize('case', ['rb2_failed', 'rb1_failed', 'not_five_seeds', 'bank_sha',
                                  'source_changed', 'coverage_stop', 'coverage_not_multiple',
                                  'coverage_below_1e7', 'pilot_with_coverage'])
def test_generate_refusals(world, tmp_path, capsys, case):
    """T16: a bank record whose RB checks failed (a stop for the owner), a
    bank record or source.h5 off its sha256, a coverage record that does not
    proceed or whose N is not a multiple of 1e6 >= 1e7: exit 2, nothing
    written."""
    banks, cov, budget = None, None, 'production'
    if case in ('rb2_failed', 'rb1_failed', 'not_five_seeds'):
        key = {'rb2_failed': 'RB2', 'rb1_failed': 'RB1', 'not_five_seeds': 'all_five_seeds'}[case]
        banks = bank_record(tmp_path / 'b2', checks={key: False})
    elif case == 'bank_sha':
        banks = (world.banks[0], 'f' * 64)
    elif case == 'source_changed':
        banks = bank_record(tmp_path / 'b2')
        with open(banks[0] / 'source.h5', 'ab') as f:
            f.write(b'\0')
    elif case == 'coverage_stop':
        cov = coverage_record(tmp_path / 'c2', proceed=False)
    elif case == 'coverage_not_multiple':
        cov = coverage_record(tmp_path / 'c2', n_seed=12_500_000)
    elif case == 'coverage_below_1e7':
        cov = coverage_record(tmp_path / 'c2', n_seed=9_000_000)
    elif case == 'pilot_with_coverage':
        budget = 'pilot'
    out = tmp_path / 'run'
    extra = ()
    if case == 'pilot_with_coverage':
        cdir, csha = coverage_record(tmp_path / 'c3')
        extra = ('--coverage', str(cdir), '--coverage-sha256', csha)
    assert gen(world, out, budget=budget, seed=901, banks=banks, coverage=cov,
               extra=extra) == 2
    assert not (out / SPEC_JSON).exists()


# ------------------------------------------------------------------ 5b. the kernel model

def model_c2(seed: int, ea, eb) -> dict:
    """The C2 kernel of this module in the card's orientation: production
    only from and into fueled bins, about 0.9 per source neutron (the
    validator's transposition rule reads production per birth), A (dest,
    born, time bin) not symmetric in (dest, born), M from A with each bin's
    time inside its bounds;
    the global histogram on edges B with its moments; (n,xn) rates."""
    n, J = F2.n, ea.size - 1
    ta = _bounds_time(ea)
    d, b, j = np.meshgrid(np.arange(n), np.arange(n), np.arange(J), indexing='ij')
    fu = (FUELED2[d] & FUELED2[b]).astype(float)
    w = 2.5e-4 * (1.0 + 0.1 * ((3 * d + b) % 7) + 0.01 * b + 1e-3 * (seed - 900)) * fu
    c = 18 + (2 * b + d) % 30
    A = w * (np.exp(-((j - c) / 6.0) ** 2) + 1e-6)
    M = np.stack([A.sum(axis=-1), (A * ta).sum(axis=-1), (A * ta ** 2).sum(axis=-1)])
    tb = _bounds_time(eb)
    jb = np.arange(eb.size - 1)
    h = 0.5 * np.exp(-((jb - 160 - (seed - 900)) / 40.0) ** 2) + 1e-8
    TMm = np.stack([h, h * tb, h * tb ** 2])
    return {'A': A, 'M': M, 'hist_B': h, 'time_bin_moments_B': TMm,
            'global_moments': TMm.sum(axis=1)}


def model_c1(c2: dict) -> dict:
    return dict(c2, A=P2T.aggregate(c2['A'], [0, 1], NM, F1.n),
                M=P2T.aggregate(c2['M'], [1, 2], NM, F1.n))


NXN = {'(n,2n)': 2.0e-3, '(n,3n)': 1.5e-6, '(n,4n)': 2.0e-9}


def own_flat(arr, arr_axes: str, filter_axes: str) -> np.ndarray:
    """OpenMC flat filter-bin vector: index ((i1 n2 + i2) n3 + i3) over the
    filters in tally order (first slowest), value arr at the same indices."""
    arr = np.asarray(arr, dtype=float)
    size = dict(zip(arr_axes, arr.shape))
    shape = [size[a] for a in filter_axes]
    out = np.full(int(np.prod(shape)), np.nan)
    for idx in np.ndindex(*shape):
        k = 0
        for i, n in zip(idx, shape):
            k = k * n + i
        pos = dict(zip(filter_axes, idx))
        out[k] = arr[tuple(pos[a] for a in arr_axes)]
    assert np.isfinite(out).all()
    return out


def raw_of(models: dict) -> dict:
    """raw[tally][score][stat] of the run's tallies (std 1 % of the mean)."""
    raw = {}
    for key, m in models.items():
        raw[f'{key}_tk_time_elem'] = {'nu-fission': {
            'mean': own_flat(m['A'], 'dbj', 'bdj'), 'std': own_flat(0.01 * m['A'], 'dbj', 'bdj')}}
        raw[f'{key}_tk_mom_elem'] = {'nu-fission': {
            'mean': own_flat(m['M'], 'mdb', 'bdm'), 'std': own_flat(0.01 * m['M'], 'mdb', 'bdm')}}
    g = models['C2']
    raw['tk_time_glob'] = {'nu-fission': {'mean': g['hist_B'].copy(),
                                          'std': 0.01 * g['hist_B']}}
    raw['tk_mom_glob'] = {'nu-fission': {'mean': g['global_moments'].copy(),
                                         'std': 0.01 * g['global_moments']}}
    raw['tk_time_mom'] = {'nu-fission': {'mean': own_flat(g['time_bin_moments_B'], 'mj', 'jm'),
                                         'std': own_flat(0.01 * g['time_bin_moments_B'],
                                                         'mj', 'jm')}}
    raw['tk_nxn'] = {s: {'mean': np.array([v]), 'std': np.array([0.01 * v])}
                     for s, v in NXN.items()}
    return raw


_RUNS: dict = {}


def _stub_read(sp_path, spec):
    r = _RUNS[str(Path(sp_path).resolve())]
    raw = {k: v for k, v in r.raw.items() if k in spec['tallies']}
    return copy.deepcopy(r.meta), copy.deepcopy(raw), {n: 0.0 for n in raw}, {'n_sites': 0}


def bin_rec(build: dict) -> dict:
    return {'sha256': build['executable_sha256'],
            'libopenmc': {'sha256': build['libopenmc_sha256']},
            'commit_hash_printed': build['commit_hash_printed'],
            'path': '/opt/fake/openmc/bin/openmc', 'version': [0, 16, 1]}


class TKRun:
    """A time-kernel run directory made by `generate`, then a stand-in
    statepoint with the opt-in attribute, run_info and the run record, and
    the raw tallies the stubbed reader returns."""

    def __init__(self, world: World, *, seed=901, budget='production', name=None, opt_in=1,
                 edit=None, binary=None, run_edit=None, meta_edit=None):
        self.world, self.seed = world, seed
        self.run = world.tmp / (name or f'run{seed}')
        assert gen(world, self.run, budget=budget, seed=seed) == 0
        self.spec = json.loads((self.run / SPEC_JSON).read_text())
        st = self.spec['settings']
        sp = self.run / f'statepoint.{st["batches"]}.h5'
        P2T.write_fake_statepoint(sp, opt_in, seed)
        ea = np.asarray(self.spec['time_edges']['A'])
        eb = np.asarray(self.spec['time_edges']['B'])
        c2 = model_c2(seed, ea, eb)
        self.models = {'C2': c2, 'C1': model_c1(c2)}
        if edit:
            edit(self.models)
        self.raw = raw_of(self.models)
        inputs = {n: sha256(self.run / n) for n in TM.P.RUN_INPUTS}
        write_json(self.run / TM.B.RUN_INFO, {
            'tool': 'tfm_b run', 'returncode': 0, 'inputs_sha256': inputs,
            'extra_inputs_sha256': {'source.h5': sha256(self.run / 'source.h5')},
            'statepoints_sha256': {sp.name: sha256(sp)},
            'openmc_binary': bin_rec(binary or NB),
            'cross_sections': {'sha256': XS, 'path': '/x.xml'},
            'OMP_NUM_THREADS': '12', 'wall_time_s': 1000.0})
        rr = {'kind': TM.KIND_TK_RUN, 'task': TASK, 'phase': PHASE,
              'budget_name': budget, 'of_record': False, 'site': 'tnas', 'site_label': 'tnas',
              'prerun_check': {'pass': True, 'build_of_record': {
                  'name': 'necluster', 'expected': dict(NB), 'equal': True}},
              'preflight': {'pass': True}, 'error': None, 'host': {'hostname': 'synthetic'},
              'peak_rss_children_bytes': 1.0e9,
              'log': {'rates_particles_per_s': {'active': 2.0e4}}}
        if run_edit:
            run_edit(rr)
        write_json(self.run / RUN_JSON, rr)
        self.meta = {'seed': seed, 'n_particles': st['particles'], 'n_batches': st['batches'],
                     'n_realizations': st['batches'], 'run_mode': 'fixed source',
                     'openmc_version': [0, 16, 1], 'energy_mode': 'continuous-energy'}
        if meta_edit:
            meta_edit(self.meta)
        _RUNS[str(sp.resolve())] = self
        world.mp.setattr(TM, 'read_statepoint_cyl', _stub_read)

    def export(self, mesh='C2', out=None) -> int:
        out = out or (self.world.tmp / f'k{self.seed}_{mesh}')
        return TM.main(['time-kernels', 'export', '--run-dir', str(self.run), '--mesh', mesh,
                        '--out-dir', str(out), '--p3-exports', *self.world.replica_dirs()])

    def kernel(self, mesh='C2') -> 'Kernel':
        return Kernel(self.world.tmp / f'k{self.seed}_{mesh}')


class Kernel:
    """An exported kernel directory: manifest and npz edits with their
    sha256 recorded."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = self.root / 'manifest.json'
        self.npz = self.root / TK_NPZ

    def m(self) -> dict:
        return json.loads(self.manifest.read_text())

    def a(self) -> dict:
        return load_npz(self.npz)

    def edit(self, fn) -> None:
        m = self.m()
        fn(m)
        write_json(self.manifest, m)

    def rewrite(self, fn) -> None:
        a = self.a()
        fn(a)
        np.savez(self.npz, **a)
        sha = sha256(self.npz)
        self.edit(lambda m: m['kernel_export'].update(sha256=sha))

    def edit_file(self, link: str, fn) -> None:
        p = Path(self.m()[link]['path'])
        d = json.loads(p.read_text())
        fn(d)
        sha = write_json(p, d)

        def man(m):
            m[link]['sha256'] = sha
            if link == 'spec':
                m['spec_sha256'] = sha
        self.edit(man)

    def record(self):
        return tfm.open_artifact(self.root, strict=False).checks

    def open(self):
        return tfm.open_artifact(self.root)


def detail(rec, name) -> str:
    return rec.checks.get(name, {}).get('detail', '')


@pytest.fixture
def kw(world):
    """Two production runs (seeds 901, 902) exported on C2 and C1."""
    runs = {s: TKRun(world, seed=s) for s in SEEDS}
    for r in runs.values():
        for mk in ('C2', 'C1'):
            assert r.export(mk) == 0
    return types.SimpleNamespace(world=world, runs=runs)


# ------------------------------------------------------------------ 5c. export

@needs_h5py
def test_export_equals_the_model(kw):
    """K1, K2, T17: every exported array equals this module's model of its
    mesh bitwise (A (dest, born, time bin), M (moment, dest, born)); the
    edges are the P2 edges of the spec; mesh_dims and mesh_origin those of
    the mesh; TK1, TK2, TK4 pass on both meshes."""
    r = kw.runs[901]
    for mk, M in (('C2', F2), ('C1', F1)):
        k = r.kernel(mk)
        a, m = k.a(), k.m()
        mod = r.models[mk]
        assert np.array_equal(a['A_mean'], mod['A']) and a['A_mean'].shape == (M.n, M.n, 71)
        assert np.array_equal(a['M_mean'], mod['M']) and a['M_mean'].shape == (3, M.n, M.n)
        assert np.array_equal(a['A_std'], 0.01 * mod['A'])
        assert np.array_equal(a['hist_B_mean'], mod['hist_B'])
        assert np.array_equal(a['global_moments_mean'], mod['global_moments'])
        assert np.array_equal(a['time_bin_moments_B_mean'], mod['time_bin_moments_B'])
        assert_p2_edges(a['edges_A_s'], EDGES_A)
        assert_p2_edges(a['edges_B_s'], EDGES_B)
        assert a['mesh_dims'].tolist() == [M.nr, M.nphi, M.nz]
        assert a['mesh_origin'].tolist() == M.origin
        assert m['mesh_key'] == mk and list(m['meshes']) == [mk]
        assert m['meshes'][mk] == M.descriptor()
        assert m['kernel_export']['sha256'] == sha256(k.npz)
        assert all(m['tk_checks']['pass'].values())
        tk4 = m['tk_checks']['TK4']
        n_sites = int((FUELED2 if mk == 'C2' else FUELED1).sum())
        assert tk4['n_support'] == tk4['n_bins_with_sites'] == n_sites
        assert tk4['sites_outside_mesh'] == 1
        assert m['build_name'] == 'necluster' and m['build_record'] is None
        assert m['settings'] == {'run_mode': 'fixed source', 'create_fission_neutrons': False,
                                 'particles': 100000, 'batches': 100, 'seed': 901}
        assert m['histories'] == 10_000_000
        assert m['secondaries']['reaction_rates_per_source_neutron'] == NXN


@needs_h5py
def test_export_tk5_and_coverage_preview_by_this_module(kw):
    """T18: TK5 z against the five replicas' total nu-fission moments (the
    replica mean and its standard error); the no-kernel share preview."""
    r = kw.runs[902]
    for mk in ('C2', 'C1'):
        m = r.kernel(mk).m()
        em = {}
        for s, e in kw.world.replicas.items():
            em[s] = load_npz(e.npz)[f'{mk}_nu_fission_mom_mean']
        mod = r.models[mk]
        want = own_consistency(mod['M'], 0.01 * mod['M'], em)
        for q, z in want.items():
            assert m['TK5']['eigenvalue_consistency']['z'][q] == pytest.approx(z, rel=1e-12), q
        has = mod['M'][0] > 0
        for s, x in em.items():
            share = x[0][(x[0] > 0) & ~has].sum() / x[0].sum()
            assert m['no_kernel_share_preview']['per_p3_export_seed'][str(s)]['share'] == share
        late = m['TK5']['late_share_at_and_above_1ms']['edges_B_global']
        eb = own_edges(*EDGES_B)
        i = int(np.argmin(np.abs(eb - 1e-3)))
        assert late['mass_share'] == pytest.approx(
            mod['hist_B'][i:].sum() / mod['hist_B'].sum(), rel=1e-12)


@needs_h5py
def test_export_tk1_failure_is_exit_1_with_the_record(world):
    """TK1 judged per element: one element's M0 off by 5e-12 of itself: exit
    1, manifest written with TK1 false."""
    def edit(models):
        models['C2']['M'][0, 1, 4] *= 1.0 + 5e-12
    r = TKRun(world, seed=901, edit=edit)
    assert r.export('C2') == 1
    m = r.kernel('C2').m()
    assert m['tk_checks']['pass'] == {'TK1': False, 'TK2': True, 'TK4': True}


@needs_h5py
@pytest.mark.parametrize('case', ['run_mode', 'seed', 'budget', 'opt_in_off', 'binary',
                                  'mesh_missing'])
def test_export_refusals(world, capsys, case):
    kwargs = {}
    if case == 'run_mode':
        kwargs['meta_edit'] = lambda m: m.update(run_mode='eigenvalue')
    elif case == 'seed':
        kwargs['meta_edit'] = lambda m: m.update(seed=903)
    elif case == 'budget':
        kwargs['meta_edit'] = lambda m: m.update(n_particles=99999)
    elif case == 'opt_in_off':
        kwargs['opt_in'] = 0
    elif case == 'binary':
        kwargs['binary'] = P7B2
    r = TKRun(world, seed=901, **kwargs)
    if case == 'mesh_missing':
        s = json.loads((r.run / SPEC_JSON).read_text())
        del s['meshes']['C1']
        write_json(r.run / SPEC_JSON, s)
        assert r.export('C1') == 2
    else:
        assert r.export('C2') == 2
    assert not (world.tmp / 'k901_C2' / 'manifest.json').exists()


# ------------------------------------------------------------------ 5d. the validator

@needs_h5py
def test_validator_accepts_the_kernels(kw):
    for s in SEEDS:
        for mk in ('C2', 'C1'):
            ds = kw.runs[s].kernel(mk).open()
            rec = ds.checks
            assert rec.refused is False and rec.warnings == [], (s, mk, rec.refusals)
            assert rec.status('provenance_chain') == 'pass'
            assert rec.status('kernel_containment') == 'pass'
            assert rec.status('fixed_strings') == 'pass'
            assert rec.subject['chain_verified'] is True
            assert ds.producer is readers.TFM_MSRE_TIME_KERNEL


def _set(path, value):
    def f(m):
        x = m
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = value
    return f


CHAIN_EDITS = {
    'build_p7b2': ('m', _set(('build_name',), 'p7b2')),
    'build_absent': ('m', lambda m: m.pop('build_name')),
    'build_other': ('m', _set(('build_name',), 'tnas')),
    'cfn_true': ('m', _set(('settings', 'create_fission_neutrons'), True)),
    'run_mode_eigen': ('m', _set(('settings', 'run_mode'), 'eigenvalue')),
    'opt_in_flag': ('m', _set(('secondary_birth_inheritance',), False)),
    'opt_in_attr': ('m', _set(('statepoint_opt_in_attribute',),
                              {'value': 0, 'dtype': 'int8', 'on': False})),
    'xs_other': ('m', _set(('cross_sections', 'sha256'), 'e' * 64)),
    'source_time': ('m', _set(('source_file', 'time'), 'as banked')),
    'source_sha': ('m', _set(('source_file', 'sha256'), None)),
    'binary_p7b2': ('m', _set(('openmc_run_binary',), bin_rec(P7B2))),
    'build_record': ('m', _set(('build_record',), {'path': 'x', 'sha256': 'a' * 64})),
    'spec_cfn': ('spec', _set(('settings', 'create_fission_neutrons'), True)),
    'cfn_true_spec_too': ('m+spec', _set(('settings', 'create_fission_neutrons'), True)),
    'run_mode_spec_too': ('m+spec', _set(('settings', 'run_mode'), 'eigenvalue')),
    'spec_build': ('spec', _set(('build_name',), 'p7b2')),
    'spec_phase': ('spec', _set(('phase',), 'TFM-MSRE P7')),
    'spec_seed': ('spec', _set(('settings', 'seed'), 903)),
    'spec_source': ('spec', _set(('source_file', 'sha256'), 'c' * 64)),
    'run_record_build': ('run_record', _set(('prerun_check', 'build_of_record', 'name'),
                                            'p7b2')),
    'run_record_preflight': ('run_record', _set(('preflight', 'pass'), False)),
    'run_info_binary': ('run_info', _set(('openmc_binary',), bin_rec(P7B2))),
}


@needs_h5py
@pytest.mark.parametrize('name', sorted(CHAIN_EDITS))
def test_chain_refusals_one_at_a_time(world, name):
    """V3, V4, K5, K6, K8: the P10 chain refuses a kernel naming another
    build, a fixed-source run with fission neutrons on (in the manifest
    alone, and in manifest and spec alike), the opt-in off, other cross
    sections, a source not at t = 0, a spec or run record off the build,
    each alone."""
    r = TKRun(world, seed=901)
    assert r.export('C2') == 0
    k = r.kernel('C2')
    where, fn = CHAIN_EDITS[name]
    if where in ('m', 'm+spec'):
        k.edit(fn)
    if where == 'm+spec':
        k.edit_file('spec', fn)
    elif where != 'm':
        k.edit_file(where, fn)
    rec = k.record()
    assert 'provenance_chain' in rec.refusals, (name, rec.refusals)


FIXED_STRINGS = ('normalization_basis', 'energy_mode', 'mesh_bin_order', 'convention',
                 'kernel_export.layout', 'kernel_export.flat_mesh_index', 'kernel_export.file',
                 'meshes.C2.type', 'meshes.C2.flat_index')


@needs_h5py
@pytest.mark.parametrize('path', FIXED_STRINGS)
def test_fixed_strings_refusals(world, path):
    """V10: each fixed string of the producer compared."""
    r = TKRun(world, seed=901)
    assert r.export('C2') == 0
    k = r.kernel('C2')

    def f(m):
        x = m
        ks = path.split('.')
        for kk in ks[:-1]:
            x = x[kk]
        x[ks[-1]] = 'other' if not isinstance(x[ks[-1]], dict) else {'A': 'other'}
    k.edit(f)
    rec = k.record()
    assert rec.refused is True and rec.status('provenance_chain') != 'n/a', path
    assert any(c in rec.refusals for c in ('fixed_strings', 'cylindrical_mesh', 'layout',
                                           'integrity', 'derived_consistency')), (path,
                                                                                   rec.refusals)


def _shift(i, f):
    def g(a):
        a['edges_A_s'] = a['edges_A_s'].copy()
        a['edges_A_s'][i] *= f
    return g


NPZ_EDITS = {
    'edge_shifted': _shift(30, 1.0 + 1e-6),
    'edge_slightly': _shift(30, 1.0 + 1e-13),
    'first_edge': lambda a: a.update(edges_A_s=np.concatenate([[1e-12], a['edges_A_s'][1:]])),
    'edge_dropped': lambda a: a.update(edges_A_s=np.delete(a['edges_A_s'], 30),
                                       A_mean=np.delete(a['A_mean'], 30, axis=2),
                                       A_std=np.delete(a['A_std'], 30, axis=2)),
    'edges_B_shifted': lambda a: a.update(edges_B_s=a['edges_B_s'] * (1.0 + 1e-6)),
    'edges_10_per_decade_B': lambda a: a.update(edges_B_s=own_edges(-9, -1, 10)),
    'mesh_dims': lambda a: a.update(mesh_dims=a['mesh_dims'][::-1].copy()),
    'mesh_origin': lambda a: a.update(mesh_origin=a['mesh_origin'] + np.array([0.0, 0.0, 1.0])),
}


@needs_h5py
@pytest.mark.parametrize('name', sorted(NPZ_EDITS))
def test_npz_refusals(world, name):
    """K1, V7, V8, T14: an edge shifted or dropped, the first edge not 0,
    edges B at another density, mesh_dims or mesh_origin off the manifest:
    refused."""
    r = TKRun(world, seed=901)
    assert r.export('C2') == 0
    k = r.kernel('C2')
    k.rewrite(NPZ_EDITS[name])
    rec = k.record()
    want = 'layout' if name.startswith('mesh_') or name == 'edges_10_per_decade_B' \
        else 'derived_consistency'
    assert want in rec.refusals, (name, rec.refusals)


@needs_h5py
def test_validator_c1_descriptor_on_a_c2_kernel(kw):
    """K7: a kernel whose mesh_key names C2 with the C1 descriptor (or the
    other way round) is refused."""
    k = kw.runs[901].kernel('C1')

    def f(m):
        m['mesh_key'] = 'C2'
        m['meshes'] = {'C2': F1.descriptor() | {'key': 'C2'}}
    k.edit(f)
    rec = k.record()
    assert rec.refused is True


@needs_h5py
def test_validator_refuses_two_declared_meshes(kw):
    """The kernel's manifest declares exactly its one mesh: mesh_key C2
    beside a second descriptor (C1) is refused."""
    k = kw.runs[901].kernel('C2')
    k.edit(lambda m: m['meshes'].update(C1=F1.descriptor()))
    with pytest.raises(tfm.TFMDataError):
        readers.fixed_source_mesh(readers.TFM_MSRE_TIME_KERNEL, k.m())
    try:
        rec = k.record()
    except tfm.TFMDataError:
        return
    assert rec.refused is True


def make_p7b2_kernel(k: 'Kernel') -> None:
    """Rewrite an exported kernel into a consistent p7b2 one (TK6's
    synthetic case): build name, build record of record, binary in the
    manifest, run_info, spec and run record all the P7b2 build's."""
    k.edit(lambda m: m.update(build_name='p7b2', openmc_run_binary=bin_rec(P7B2), build_record={
        'path': str(k.root / 'no_such_build_record.json'),
        'sha256': readers.TFM_MSRE_BUILD_RECORD_SHA256}))
    k.edit_file('run_info', lambda d: d.update(openmc_binary=bin_rec(P7B2)))
    k.edit_file('spec', lambda d: d.update(build_name='p7b2', expected_build=dict(P7B2)))
    k.edit_file('run_record', lambda d: d['prerun_check']['build_of_record'].update(
        name='p7b2', expected=dict(P7B2)))


@needs_h5py
def test_tk6_a_consistent_p7b2_kernel_is_refused(kw, tmp_path):
    """TK6 (synthetic, V3, K8): a kernel whose manifest, run_info, spec and
    run record all name the p7b2 build is refused by its chain (the P10
    builds are the cluster build only) and by the binding to p7b2 replicas
    (msre_named_build), and the check CLI exits 2."""
    k = kw.runs[901].kernel('C2')
    make_p7b2_kernel(k)
    rec = k.record()
    assert rec.refusals == ['provenance_chain'], rec.refusals
    d = detail(rec, 'provenance_chain')
    assert 'not a build of the P10 kernels' in d and d.count(';') == 0, d
    reps = [necluster_replica(kw.world.tmp / 'p7b2r', s, kw.world.deck_sha, build=P7B2)
            for s in (1, 2, 3, 4, 5)]
    for e in reps:
        assert e.open().checks.refused is False
    with pytest.raises(tfm.TFMDataError) as ei:
        V.bind_fixed_source(tfm.open_artifact(k.root, strict=False), [e.open() for e in reps],
                            mesh='C2')
    assert 'msre_named_build' in ei.value.record.refusals
    assert _cli([*(e.root for e in reps), '--replica-set', '--fixed-source', k.root,
                 '--output-dir', tmp_path / 'chk']) == 2


@needs_h5py
def test_export_refuses_p3_exports_of_another_build(world, capsys):
    """The export reads the five P3 replicas of the cluster build only."""
    r = TKRun(world, seed=901)
    reps = [str(necluster_replica(world.tmp / 'p7b2r', s, world.deck_sha, build=P7B2).root)
            for s in (1, 2, 3, 4, 5)]
    out = world.tmp / 'k_other'
    assert TM.main(['time-kernels', 'export', '--run-dir', str(r.run), '--mesh', 'C2',
                    '--out-dir', str(out), '--p3-exports', *reps]) == 2
    assert not (out / 'manifest.json').exists()


# ------------------------------------------------------------------ 5e. binding (TK3, TK6)

def _replicas(world):
    return [e.open() for e in world.replicas.values()]


@needs_h5py
@pytest.mark.parametrize('mk', ['C2', 'C1'])
def test_bind_fixed_source_on_each_mesh(kw, mk):
    """TK3/TK6 (synthetic): each kernel binds to the five necluster replicas
    on its own mesh (msre_named_build passes, no-kernel share 0); the set
    of the two kernels binds."""
    reps = _replicas(kw.world)
    ks = [kw.runs[s].kernel(mk).open() for s in SEEDS]
    for k in ks:
        assert readers.fixed_source_mesh(k.producer, k.manifest) == mk
        b = V.bind_fixed_source(k, reps, mesh=mk)
        assert b.record.refused is False, b.record.refusals
        assert b.record.status('msre_named_build') == 'pass'
    bs = V.bind_fixed_source_set(ks, reps, mesh=mk)
    assert bs.record.refused is False, bs.record.refusals
    assert bs.record.status('msre_named_build') == 'pass'
    assert bs.record.status('kernel_set_mesh') == 'pass'


@needs_h5py
def test_bind_refuses_a_kernel_on_another_mesh(kw):
    """V5, K7: a C1 kernel bound on C2 is refused."""
    reps = _replicas(kw.world)
    k = kw.runs[901].kernel('C1').open()
    with pytest.raises(tfm.TFMDataError):
        V.bind_fixed_source(k, reps, mesh='C2')
    ks = [kw.runs[s].kernel('C1').open() for s in SEEDS]
    with pytest.raises(tfm.TFMDataError):
        V.bind_fixed_source_set(ks, reps, mesh='C2')
    with pytest.raises(tfm.TFMDataError):
        V.bind_fixed_source_set([kw.runs[901].kernel('C2').open(),
                                 kw.runs[902].kernel('C1').open()], reps, mesh='C2')


@needs_h5py
def test_bind_refuses_replicas_of_another_build(kw):
    """K8, V9: the necluster kernel beside p7b2 replicas is refused
    (msre_named_build; no build link)."""
    reps = [necluster_replica(kw.world.tmp / 'p7b2', s, kw.world.deck_sha, build=P7B2).open()
            for s in (1, 2, 3, 4, 5)]
    k = kw.runs[901].kernel('C2').open()
    with pytest.raises(tfm.TFMDataError) as ei:
        V.bind_fixed_source(k, reps, mesh='C2')
    assert 'msre_named_build' in ei.value.record.refusals
    with pytest.raises(tfm.TFMDataError) as ei:
        V.bind_fixed_source_set([kw.runs[s].kernel('C2').open() for s in SEEDS], reps,
                                mesh='C2')
    assert 'msre_named_build' in ei.value.record.refusals


@needs_h5py
def test_bind_tk3_no_kernel_share(world):
    """TK3: a kernel without production in one born column holding 2e-3 of
    the replicas' production is refused by the binding check."""
    col = int(np.flatnonzero(FUELED2)[-1])

    def edit(models):
        for key in ('A',):
            models['C2'][key][:, col, :] = 0.0
        models['C2']['M'][:, :, col] = 0.0
        models['C1'] = model_c1(models['C2'])
    r = TKRun(world, seed=901, edit=edit)
    r.export('C2')
    k = r.kernel('C2').open(), None
    share = []
    for e in world.replicas.values():
        m0 = load_npz(e.npz)['C2_nu_fission_mom_mean'][0]
        share.append(m0[:, col].sum() / m0.sum())
    assert min(share) > TK3
    with pytest.raises(tfm.TFMDataError):
        V.bind_fixed_source(k[0], _replicas(world), mesh='C2')


def _cli(argv) -> int:
    return V.main([str(a) for a in argv])


@needs_h5py
def test_tk6_check_cli_on_synthetic_kernels(kw, tmp_path):
    """TK6: python -m msrnoise.tfm <five exports> --replica-set
    --fixed-source <kernel> exits 0 for each kernel (in process); a kernel
    whose manifest names p7b2 exits 2."""
    reps = kw.world.replica_dirs()
    i = 0
    for s in SEEDS:
        for mk in ('C2', 'C1'):
            i += 1
            assert _cli([*reps, '--replica-set', '--fixed-source',
                         kw.runs[s].kernel(mk).root, '--output-dir', tmp_path / f'c{i}']) == 0
            rec = json.loads((tmp_path / f'c{i}' / 'check_record.json').read_text())
            assert rec['fixed_source_binding']['refused'] is False
    k = kw.runs[901].kernel('C2')
    k.edit(_set(('build_name',), 'p7b2'))
    assert _cli([*reps, '--replica-set', '--fixed-source', k.root, '--output-dir',
                 tmp_path / 'p7b2']) == 2


# ================================================================ 6. banks (RB1-RB4)

def stand_in_openmc():
    """openmc.SourceParticle and write_source_file stand-ins (openmc absent):
    the source.h5 layout of the records (dataset source_bank in OpenMC's
    dtype, attributes filetype and version)."""
    mod = types.ModuleType('openmc')

    class SourceParticle:
        def __init__(self, r, u, E, time, wgt, delayed_group, surf_id, particle):
            self.r, self.u, self.E, self.time, self.wgt = r, u, E, time, wgt
            self.delayed_group, self.surf_id, self.particle = delayed_group, surf_id, particle

    def write_source_file(parts, path):
        b = np.zeros(len(parts), dtype=source_dtype())
        for i, p in enumerate(parts):
            b[i] = (p.r, p.u, p.E, p.time, p.wgt, p.delayed_group, p.surf_id, p.particle)
        write_h5_bank(Path(path), b, {'filetype': np.bytes_(b'source'),
                                      'version': np.array([0, 1])})
    mod.SourceParticle, mod.write_source_file = SourceParticle, write_source_file
    return mod


XMLS = {n: f'<{n.split(".")[0]} synthetic="p3"/>\n' for n in TM.P.RUN_INPUTS}


def rerun_bank(s: int, n: int) -> np.ndarray:
    b = delayed_bank(n, seed=s)
    b['r']['x'] = 0.1 * s + 0.01 * np.arange(n)
    b['time'] = 1e-3 * (np.arange(n) + 1) * s           # nonzero banked times
    b['surf_id'] = s
    b['particle'] = 2112                                  # PDG neutron (the banks of record)
    b['wgt'] = 1.0 + 0.001 * s + 1e-4 * np.arange(n)
    b['u']['x'] = 0.6
    b['u']['z'] = 0.8
    return b


class Banks:
    """Five synthetic bank reruns (seed 1-5), owl's P3 run directories of
    the seeds, the P7a bank record; the tool's pins patched to them."""

    def __init__(self, tmp: Path, mp, n=24, edit_bank=None, attrs=None, ref_edit=None,
                 sp_name='statepoint.150.h5'):
        self.tmp, self.mp, self.n = Path(tmp), mp, n
        if not HAVE_OPENMC:
            mp.setitem(sys.modules, 'openmc', stand_in_openmc())
        self.banks, pins, counts, ref = {}, {}, {}, {}
        for s in (1, 2, 3, 4, 5):
            b = rerun_bank(s, n)
            if edit_bank:
                edit_bank(s, b)
            self.banks[s] = b
            p3 = self.tmp / 'p3runs' / f'seed{s}'
            p3.mkdir(parents=True)
            for nm, txt in XMLS.items():
                (p3 / nm).write_text(txt)
            write_json(p3 / TM.RB1_SPEC, {'kind': 'msre eigen run spec', 'seed': s})
            pins[s] = hashlib.sha256(f'p3-sp-{s}'.encode()).hexdigest()
            write_json(p3 / TM.B.RUN_INFO, {
                'tool': 'tfm_b run', 'returncode': 0, 'wall_time_s': 3600.0 + s,
                'statepoints_sha256': {'statepoint.150.h5': pins[s]},
                'inputs_sha256': {nm: sha256(p3 / nm) for nm in XMLS}})
            rd = self.tmp / 'runs' / f'bank_seed{s}'
            rd.mkdir(parents=True)
            for nm in (*XMLS, TM.RB1_SPEC):
                shutil.copyfile(p3 / nm, rd / nm)
            a = {'source_present': np.int8(1), 'secondary_birth_inheritance': np.int8(1)}
            a.update((attrs or {}).get(s, {}))
            a = {k: v for k, v in a.items() if v is not None}
            write_h5_bank(rd / sp_name, b, a, {'k_combined': np.array([0.9906 + 1e-4 * s,
                                                                       3e-4])})
            write_json(rd / TM.B.RUN_INFO, {
                'tool': 'tfm_b run', 'returncode': 0, 'OMP_NUM_THREADS': '12',
                'inputs_sha256': {nm: sha256(rd / nm) for nm in XMLS},
                'statepoints_sha256': {sp_name: sha256(rd / sp_name)},
                'openmc_binary': bin_rec(NB), 'wall_time_s': 3500.0 + s})
            write_json(rd / TM.EIGEN_RUN_JSON, {
                'kind': TM.KIND_EIGEN_RUN, 'error': None, 'site': 'necluster',
                'site_label': f'necluster worker {s - 1}',
                'prerun_check': {'pass': True, 'build_of_record': {
                    'name': 'necluster', 'equal': True}}, 'preflight': {'pass': True}})
            ref[s] = own_delayed(b)
            counts[s] = int(ref[s]['E'].size)
        if ref_edit:
            ref_edit(ref)
        p7 = self.tmp / 'p7a'
        p7.mkdir()
        np.savez(p7 / TM.BANK_NPZ, **{f'{k}_seed{s}': v for s in ref for k, v in ref[s].items()})
        write_json(p7 / TM.BANK_JSON, {'kind': 'msre delayed-born bank record'})
        mp.setattr(TM, 'P7A_BANK_JSON_SHA256', sha256(p7 / TM.BANK_JSON))
        mp.setattr(TM, 'P7A_BANK_NPZ_SHA256', sha256(p7 / TM.BANK_NPZ))
        mp.setattr(TM, 'P3_STATEPOINT_SHA256', pins)
        mp.setattr(TM, 'RB2_COUNTS', counts)
        mp.setattr(TM, 'P3_BANK_SITES', n)
        self.p7, self.counts = p7, counts
        (self.tmp / 'p3exports').mkdir()

    def run(self, out, order=(3, 1, 5, 2, 4)) -> int:
        argv = ['time-kernels', 'banks', '--out-dir', str(out), '--site', 'local',
                '--p7a-banks', str(self.p7), '--p3-exports', str(self.tmp / 'p3exports')]
        for s in order:
            argv += ['--rerun', str(s), str(self.tmp / 'runs' / f'bank_seed{s}'),
                     str(self.tmp / 'p3runs' / f'seed{s}')]
        return TM.main(argv)


def read_source(path: Path):
    import h5py
    with h5py.File(path, 'r') as f:
        return f['source_bank'][()], dict(f.attrs)


@needs_h5py
def test_banks_union_in_seed_order_at_t0(tmp_path, monkeypatch, capsys):
    """RB1-RB4 (K3, K4): given in the order 3, 1, 5, 2, 4, source.h5 holds
    the five banks concatenated in seed order 1..5, bank order within a
    seed, every field but time equal, time 0; the record lists the five
    seeds, state points and the source sha256."""
    w = Banks(tmp_path, monkeypatch)
    out = tmp_path / 'out'
    assert w.run(out) == 0
    back, attrs = read_source(out / 'source.h5')
    want = np.concatenate([w.banks[s] for s in (1, 2, 3, 4, 5)])
    assert back.size == want.size == 5 * w.n
    for fld in want.dtype.names:
        if fld == 'time':
            assert np.all(back['time'] == 0.0)
        elif fld in ('r', 'u'):
            for c in 'xyz':
                assert np.array_equal(back[fld][c], want[fld][c]), (fld, c)
        else:
            assert np.array_equal(back[fld], want[fld]), fld
    assert 'version' in attrs
    rec = json.loads((out / TM.TK_BANKS_JSON).read_text())
    assert rec['checks'] == {'RB1': True, 'RB2': True, 'RB3': True, 'RB4': True,
                             'all_five_seeds': True}
    assert rec['source_file']['seeds'] == [1, 2, 3, 4, 5]
    assert rec['source_file']['sha256'] == sha256(out / 'source.h5')
    assert rec['source_file']['n_sites'] == 5 * w.n
    assert [p['seed'] for p in rec['per_seed']] == [1, 2, 3, 4, 5]
    assert rec['source_file']['statepoint_sha256'] == [
        sha256(tmp_path / 'runs' / f'bank_seed{s}' / 'statepoint.150.h5') for s in range(1, 6)]
    assert rec['of_record'] is False                       # --site local
    # generate accepts the record
    bsha = sha256(out / TM.TK_BANKS_JSON)
    assert TM.load_tk_bank_record(out, bsha)['source_file']['sha256'] == sha256(out / 'source.h5')


@needs_h5py
@pytest.mark.parametrize('fld', ['E', 'wgt', 'delayed_group', 'surf_id', 'particle', 'r', 'u'])
def test_banks_source_readback_compares_every_field(tmp_path, monkeypatch, capsys, fld):
    """T5: a source writer that alters one field other than time is caught
    by the read-back (exit 2, no record)."""
    w = Banks(tmp_path, monkeypatch)
    om = sys.modules.get('openmc') if 'openmc' in sys.modules else None
    if om is None:
        import openmc as om
    orig = om.write_source_file

    def corrupt(parts, path):
        orig(parts, path)
        import h5py
        with h5py.File(path, 'r+') as f:
            b = f['source_bank'][()]
            if fld in ('r', 'u'):
                b[fld]['y'][7] += 0.5
            elif fld == 'E':
                b['E'][7] *= 1.0 + 1e-15
            else:
                b[fld][7] += 1
            f['source_bank'][...] = b
    monkeypatch.setattr(om, 'write_source_file', corrupt)
    out = tmp_path / 'out'
    assert w.run(out) == 2
    assert not (out / TM.TK_BANKS_JSON).exists() and not (out / 'source.h5').exists()


@needs_h5py
@pytest.mark.parametrize('case,key', [
    ('xml_edited', 'RB1'), ('spec_edited', 'RB1'), ('threads', 'RB1'), ('site_tnas', 'RB1'),
    ('build_p7b2', 'RB1'), ('sp_changed', 'RB1'), ('order', 'RB2'), ('count', 'RB2'),
    ('family1', 'RB2'),
    ('source_present', 'RB3'), ('opt_in', 'RB3'), ('sites', 'RB3')])
def test_banks_failures_are_exit_1(tmp_path, monkeypatch, capsys, case, key):
    """RB1 (T3), RB2 (K11, T1), RB3 (T4): a failed check writes the record
    with the check false and exits 1 (a stop for the owner); generate then
    refuses the record (T16)."""
    edit_bank = ref_edit = attrs = None
    if case == 'order':
        def ref_edit(ref):
            perm = np.roll(np.arange(ref[2]['E'].size), 1)
            ref[2] = {k: v[perm] for k, v in ref[2].items()}
    elif case == 'family1':
        def ref_edit(ref):
            sel = ref[4]['delayed_group'] > 1
            ref[4] = {k: v[sel] for k, v in ref[4].items()}
    elif case == 'source_present':
        attrs = {3: {'source_present': np.int8(0)}}
    elif case == 'opt_in':
        attrs = {3: {'secondary_birth_inheritance': None}}
    w = Banks(tmp_path, monkeypatch, edit_bank=edit_bank, attrs=attrs, ref_edit=ref_edit)
    rd = tmp_path / 'runs' / 'bank_seed3'
    if case == 'xml_edited':
        (rd / 'materials.xml').write_text('<materials synthetic="edited"/>\n')
        info = json.loads((rd / TM.B.RUN_INFO).read_text())
        info['inputs_sha256']['materials.xml'] = sha256(rd / 'materials.xml')
        write_json(rd / TM.B.RUN_INFO, info)
    elif case == 'spec_edited':
        write_json(rd / TM.RB1_SPEC, {'kind': 'msre eigen run spec', 'seed': 3, 'x': 1})
    elif case == 'threads':
        info = json.loads((rd / TM.B.RUN_INFO).read_text())
        info['OMP_NUM_THREADS'] = '6'
        write_json(rd / TM.B.RUN_INFO, info)
    elif case == 'site_tnas':
        r = json.loads((rd / TM.EIGEN_RUN_JSON).read_text())
        r['site'] = 'tnas'
        write_json(rd / TM.EIGEN_RUN_JSON, r)
    elif case == 'build_p7b2':
        info = json.loads((rd / TM.B.RUN_INFO).read_text())
        info['openmc_binary'] = bin_rec(P7B2)
        write_json(rd / TM.B.RUN_INFO, info)
    elif case == 'sp_changed':
        with open(rd / 'statepoint.150.h5', 'ab') as f:
            f.write(b'\0')
    elif case == 'count':
        monkeypatch.setitem(TM.RB2_COUNTS, 2, w.counts[2] + 1)
    elif case == 'sites':
        monkeypatch.setattr(TM, 'P3_BANK_SITES', w.n + 1)
    out = tmp_path / 'out'
    assert w.run(out) == 1
    rec = json.loads((out / TM.TK_BANKS_JSON).read_text())
    assert rec['checks'][key] is False
    assert all(v for k, v in rec['checks'].items() if k != key)
    with pytest.raises(ValueError, match='did not all pass'):
        TM.load_tk_bank_record(out, sha256(out / TM.TK_BANKS_JSON))


@needs_h5py
@pytest.mark.parametrize('case', ['p3_pin', 'p7a_pin', 'repeated_seed', 'other_seed'])
def test_banks_refusals(tmp_path, monkeypatch, capsys, case):
    w = Banks(tmp_path, monkeypatch)
    order = (3, 1, 5, 2, 4)
    if case == 'p3_pin':
        monkeypatch.setitem(TM.P3_STATEPOINT_SHA256, 4, 'e' * 64)
    elif case == 'p7a_pin':
        monkeypatch.setattr(TM, 'P7A_BANK_NPZ_SHA256', 'e' * 64)
    elif case == 'repeated_seed':
        order = (1, 1, 2, 3, 4)
    elif case == 'other_seed':
        monkeypatch.setitem(TM.RB2_COUNTS, 6, 1)
        rd = tmp_path / 'runs' / 'bank_seed5'
        rd.rename(tmp_path / 'runs' / 'bank_seed6')
        (tmp_path / 'p3runs' / 'seed5').rename(tmp_path / 'p3runs' / 'seed6')
        order = (1, 2, 3, 4, 6)
    out = tmp_path / 'out'
    assert w.run(out, order=order) == 2
    assert not (out / TM.TK_BANKS_JSON).exists()


# ================================================================ 7. coverage CLI (A4.5, CT2)

def _sparsify(world, seed=17):
    """Give each replica's C2 total moments a different support among the
    fueled elements (finite proxy slope), the npz sha256 re-recorded."""
    rng = np.random.default_rng(seed)
    for s, e in world.replicas.items():
        keep = rng.uniform(0.0, 1.0, (F2.n, F2.n)) < 0.5

        def f(a, keep=keep):
            a['C2_nu_fission_mom_mean'] = a['C2_nu_fission_mom_mean'] * keep[None]
        e.rewrite(f)


@needs_h5py
@pytest.mark.parametrize('rate,init,proceed', [(1500.0, 100.0, True), (900.0, 100.0, False)])
def test_coverage_cli(world, tmp_path, capsys, rate, init, proceed):
    """A4.5 and CT2 (K10, T10-T12) through `coverage` on a pilot kernel:
    N_seed by this module's projection; P_seed = N / the pilot's active
    rate + its initialization time; proceed at <= 3 h (exit 0), else exit
    1 with the record; C = min(1.25 P, 3.75 h)."""
    drop = [(d, b) for d in np.flatnonzero(FUELED2)[:3] for b in np.flatnonzero(FUELED2)[:2]]

    def edit(models):
        for d, b in drop:
            models['C2']['A'][d, b] = 0.0
            models['C2']['M'][:, d, b] = 0.0
        models['C1'] = model_c1(models['C2'])
    r = TKRun(world, seed=900, budget='pilot', name='pilot900', edit=edit)
    assert r.export('C2', out=tmp_path / 'pilot_C2') == 0
    (r.run / TM.B.RUN_LOG).write_text(
        f' Total time for initialization     = {init:.4e} seconds\n'
        f' Calculation Rate (active)         = {rate} particles/second\n')
    _sparsify(world)
    out = tmp_path / 'cov'
    rc = TM.main(['time-kernels', 'coverage', '--pilot', str(tmp_path / 'pilot_C2'),
                  '--pilot-run', str(r.run), '--mesh', 'C2', '--out-dir', str(out),
                  '--p3-exports', *world.replica_dirs()])
    assert rc == (0 if proceed else 1)
    rec = json.loads((out / TM.TK_COVERAGE_JSON).read_text())
    m0 = {s: load_npz(e.npz)['C2_nu_fission_mom_mean'][0] for s, e in world.replicas.items()}
    n_eig = P2T.BUDGET['n_particles'] * P2T.BUDGET['n_realizations']
    pilot = load_npz(tmp_path / 'pilot_C2' / TK_NPZ)['M_mean'][0]
    alpha, need, req, nseed = own_coverage(m0, n_eig, pilot, 2_000_000, FUELED2)
    assert rec['N_required'] == pytest.approx(req, rel=1e-12)
    assert rec['N_seed'] == nseed and rec['pilot_histories'] == 2_000_000
    p = nseed / rate + init
    assert rec['CT2']['P_seed_s'] == pytest.approx(p, rel=1e-15)
    assert rec['CT2']['proceed'] is proceed
    assert rec['CT2']['cap_C_s'] == pytest.approx(min(1.25 * p, 3.75 * 3600.0), rel=1e-15)
    if proceed:
        assert TM.load_tk_coverage(out, sha256(out / TM.TK_COVERAGE_JSON))['N_seed'] == nseed
    else:
        assert rec['CT2']['cap_C_s'] == 3.75 * 3600.0
        with pytest.raises(ValueError, match='CT2'):
            TM.load_tk_coverage(out, sha256(out / TM.TK_COVERAGE_JSON))


# ================================================================ 8. the records of record

RUNS_ENV = 'MSRNOISE_MSRE_P10A_RUNS'
FULL = os.environ.get('MSRNOISE_MSRE_P10A_FULL') == '1'


def _runs_root():
    env = os.environ.get(RUNS_ENV)
    for p in ([Path(env)] if env else []) + [ROOT / '00runs']:
        if readable_dir(p / 'msre-p10a-r1-exports'):
            return p
    return None


RUNS = _runs_root()
needs_records = pytest.mark.skipif(RUNS is None or not HAVE_H5PY,
                                   reason='the P10a records of record (00runs/msre-p10a-r1-*) '
                                   'or h5py are absent')
OWL = 'tfm_msre/2026-11-13/p10a-r1'
BANKS = 'msre-p10a-r1-banks'
KERNELS = {('seed901', 'C2'): 'msre-p10a-r1-exports/seed901_C2',
           ('seed901', 'C1'): 'msre-p10a-r1-exports/seed901_C1',
           ('seed902', 'C2'): 'msre-p10a-r1-exports/seed902_C2',
           ('seed902', 'C1'): 'msre-p10a-r1-exports/seed902_C1',
           ('pilot900', 'C2'): 'msre-p10a-pilot-r1-exports/pilot900_C2',
           ('pilot900', 'C1'): 'msre-p10a-pilot-r1-exports/pilot900_C1'}
P3_EXPORTS = {s: f'msre-p3-r1-exports-full/seed{s}' for s in (1, 2, 3, 4, 5)}
# the records the card binds (dispatch of 2026-11-12): full sha256
PINS = {f'{BANKS}/tk_banks.json':
        '900943d2c2000d33eacb8f4c2a1f6a37aa029d248027bb4b7fa957bb8c865d8e',
        f'{OWL}/coverage/coverage.json':
        'b27e6f7cd97f23c64d7a565bdf7f2420aae32a2910f7a81a7d98f07823e94333',
        f'{OWL}/eval/p10a_eval.json':
        'df7a862807bbb12cccbd98c1bf64678d1316e9a6f5e7a3f832ffe5a493d6b486',
        'msre-p10a-r1-meta/checks/SHA256SUMS':
        '52c842bb40fe9a33d7d5c8ab3f3b9d374c312ede1f3a2b36d3c243226b8b86ae',
        'msre-p7a-r1-banks/bank_energies.npz':
        'e17e41e80043e79e11e9a2eebffdf28855130851cc3a02c664a5bf619ce21fa8'}


def _rp(rel) -> Path:
    return RUNS / rel


def _need(*rels):
    for rel in rels:
        if not (readable_file(_rp(rel)) or readable_dir(_rp(rel))):
            pytest.skip(f'{rel} is absent')


def _sha_big(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


@needs_records
def test_real_record_pins():
    _need(*PINS)
    for rel, want in PINS.items():
        assert _sha_big(_rp(rel)) == want, rel


SUMS_MAP = (('pilot/runs/', 'msre-p10a-pilot-r1-runs/'),
            ('pilot/exports/', 'msre-p10a-pilot-r1-exports/'),
            ('banks/', f'{BANKS}/'), ('exports/', 'msre-p10a-r1-exports/'),
            ('runs/', 'msre-p10a-r1-runs/'), ('meta/', 'msre-p10a-r1-meta/'))
# files that stay on the cluster (A4.7: the production state points and
# summary.h5 until P10b lands; the pilot's too) or have no owl copy (the
# code archives, recomputed from git elsewhere)
STAYS = ('statepoint.100.h5', 'statepoint.20.h5', 'summary.h5', '0e1b927.tar', 'a26c1ea.tar')


def _owl_copy(rel: str):
    """The owl copy of a run-tree path, or a file with the same bytes by
    construction (hard links and copies of A4.3/A4.7: the bank reruns' state
    points are banks/statepoint_seed<k>.150.h5, every run's source.h5 is
    banks/source.h5, the shipped P3 exports are owl's)."""
    name = rel.rsplit('/', 1)[-1]
    if rel.startswith('runs/bank_seed') and name == 'statepoint.150.h5':
        s = rel.split('/')[1][len('bank_seed'):]
        return f'{BANKS}/statepoint_seed{s}.150.h5'
    if name == 'source.h5' and (rel.startswith('runs/') or rel.startswith('pilot/runs/')):
        return f'{BANKS}/source.h5'
    if rel.startswith('meta/inputs/p3_exports/seed'):
        s = rel.split('/')[3][len('seed'):]
        return f'{P3_EXPORTS[int(s)]}/{name}'
    for a, b in SUMS_MAP:
        if rel.startswith(a):
            return b + rel[len(a):]
    return None


def _git_blob(rev: str, path: str) -> bytes | None:
    p = subprocess.run(['git', '-C', str(ROOT), 'show', f'{rev}:{path}'], capture_output=True,
                       env=_clean_env(), timeout=60)
    return p.stdout if p.returncode == 0 else None


@needs_records
def test_real_run_tree_sha256sums_on_owl():
    """Records (A4.7): every file of the run tree's SHA256SUMS is verified
    on owl: its owl copy (or the copy it is by construction), the code trees
    against the blobs of 0e1b927 and a26c1ea (__pycache__ excepted); only
    the files that stay on the cluster are absent; nothing differs."""
    _need('msre-p10a-r1-meta/checks/SHA256SUMS')
    if _git_blob('0e1b927', 'tools/tfm_msre.py') is None:
        pytest.skip('commit 0e1b927 is not in this clone')
    n = {'owl': 0, 'git': 0, 'stays': 0, 'pycache': 0}
    for ln in _rp('msre-p10a-r1-meta/checks/SHA256SUMS').read_text().splitlines():
        h, rel = ln.split(None, 1)
        rel = rel.strip()
        if rel.startswith(('tree/', 'tree_a26c1ea/')):
            top, path = rel.split('/', 1)
            if '__pycache__/' in path:
                n['pycache'] += 1
                continue
            blob = _git_blob('0e1b927' if top == 'tree' else 'a26c1ea', path)
            assert blob is not None and hashlib.sha256(blob).hexdigest() == h, rel
            n['git'] += 1
            continue
        if rel.rsplit('/', 1)[-1] in STAYS:
            n['stays'] += 1
            continue
        q = _owl_copy(rel)
        assert q is not None and readable_file(_rp(q)), rel
        assert _sha_big(_rp(q)) == h, rel
        n['owl'] += 1
    # 5 bank-rerun summary.h5, 2 x 2 production and 2 pilot state points and
    # summary.h5, the two code archives
    assert n['stays'] == 5 + 4 + 2 + 2 and n['owl'] >= 300 and n['git'] >= 1300, n


def _p7a():
    _need('msre-p7a-r1-banks/bank_energies.npz')
    return load_npz(_rp('msre-p7a-r1-banks/bank_energies.npz'))


def _bank(s: int):
    import h5py
    with h5py.File(_rp(f'{BANKS}/statepoint_seed{s}.150.h5'), 'r') as f:
        return (f['source_bank'][()], {k: np.asarray(f.attrs[k]).item() for k in
                                      ('source_present', 'secondary_birth_inheritance')},
                np.asarray(f['k_combined'][()]))


@needs_records
def test_real_rb2_rb3_bank_reruns():
    """RB2 (owner 2026-11-12: bitwise equality is the reproduction test):
    the delayed-born sites of each rerun state point, in bank order, equal
    P7a's per-seed arrays bitwise with the counts of record; RB3: source
    present, the opt-in attribute 1, 1e5 sites; the state points are the
    bank record's."""
    _need(*(f'{BANKS}/statepoint_seed{s}.150.h5' for s in range(1, 6)), f'{BANKS}/tk_banks.json')
    ref = _p7a()
    rec = json.loads(_rp(f'{BANKS}/tk_banks.json').read_text())
    assert rec['source_file']['statepoint_sha256'] == [
        _sha_big(_rp(f'{BANKS}/statepoint_seed{s}.150.h5')) for s in range(1, 6)]
    for s in range(1, 6):
        b, attrs, k = _bank(s)
        assert attrs == {'source_present': 1, 'secondary_birth_inheritance': 1}
        assert b.size == P3_SITES and k.shape == (2,)
        sel = b['delayed_group'] >= 1
        assert int(sel.sum()) == RB2_COUNTS[s]
        for fld in ('E', 'wgt', 'delayed_group'):
            got, want = b[fld][sel], ref[f'{fld}_seed{s}']
            assert got.dtype == want.dtype and got.tobytes() == want.tobytes(), (s, fld)


@needs_records
def test_real_rb1_inputs_byte_for_byte():
    """RB1: each rerun's four XML and eigen spec equal P3's (owl's P3 run
    directory), 12 threads, the necluster build, one state point."""
    for s in range(1, 6):
        rd, p3 = f'msre-p10a-r1-runs/bank_seed{s}', f'msre-p3-r1-runs/seed{s}'
        _need(f'{rd}/run_info.json', f'{p3}/run_info.json')
        for n in (*TM.P.RUN_INPUTS, 'msre_eigen_spec.json'):
            assert _rp(f'{rd}/{n}').read_bytes() == _rp(f'{p3}/{n}').read_bytes(), (s, n)
        info = json.loads(_rp(f'{rd}/run_info.json').read_text())
        assert info['returncode'] == 0 and info['OMP_NUM_THREADS'] == '12'
        b = info['openmc_binary']
        assert (b['sha256'], b['libopenmc']['sha256'], b['commit_hash_printed']) == tuple(
            NB.values())
        assert list(info['statepoints_sha256']) == ['statepoint.150.h5']
        assert info['statepoints_sha256']['statepoint.150.h5'] == _sha_big(
            _rp(f'{BANKS}/statepoint_seed{s}.150.h5'))


@needs_records
def test_real_rb4_union_source():
    """RB4: source.h5 is the five banks in seed order at t = 0, every other
    field equal; its sha256 is the bank record's and the generated run
    directories'."""
    import h5py
    _need(f'{BANKS}/source.h5')
    with h5py.File(_rp(f'{BANKS}/source.h5'), 'r') as f:
        src = f['source_bank'][()]
    want = np.concatenate([_bank(s)[0] for s in range(1, 6)])
    assert src.dtype == want.dtype and src.size == 5 * P3_SITES
    assert np.all(src['time'] == 0.0) and np.any(want['time'] != 0.0)
    w0 = want.copy()
    w0['time'] = 0.0
    assert src.tobytes() == w0.tobytes()
    sha = _sha_big(_rp(f'{BANKS}/source.h5'))
    rec = json.loads(_rp(f'{BANKS}/tk_banks.json').read_text())
    assert rec['source_file']['sha256'] == sha and rec['source_file']['seeds'] == [1, 2, 3, 4, 5]
    assert rec['of_record'] is True and all(rec['checks'].values())
    for g in ('generated/pilot900', 'generated_prod/seed901', 'generated_prod/seed902'):
        if readable_file(_rp(f'{OWL}/{g}/source.h5')):
            assert _sha_big(_rp(f'{OWL}/{g}/source.h5')) == sha, g


def own_site_bins(bank, mesh: dict) -> np.ndarray:
    """This module's site location (np.digitize, right-open bins)."""
    o = mesh['origin']
    x, y, z = (bank['r'][c] - o[i] for i, c in enumerate('xyz'))
    r, phi = np.hypot(x, y), np.mod(np.arctan2(y, x), TWO_PI)
    out = np.zeros(r.shape, dtype=np.int64)
    ok = np.ones(r.shape, dtype=bool)
    mult = 1
    for v, e, n in ((r, mesh['r_edges'], mesh['nr']), (phi, mesh['phi_edges'], mesh['nphi']),
                    (z, mesh['z_edges'], mesh['nz'])):
        i = np.digitize(v, e) - 1
        ok &= (i >= 0) & (i < n)
        out += mult * np.clip(i, 0, n - 1)
        mult *= n
    return np.where(ok, out, -1)


_REAL: dict = {}


def _source_bank():
    if 'src' not in _REAL:
        import h5py
        _need(f'{BANKS}/source.h5')
        with h5py.File(_rp(f'{BANKS}/source.h5'), 'r') as f:
            _REAL['src'] = f['source_bank'][()]
    return _REAL['src']


def _p3_m0(mk: str) -> dict:
    key = f'p3m0_{mk}'
    if key not in _REAL:
        _need(*(f'{e}/tfm_msre_matrices.npz' for e in P3_EXPORTS.values()))
        out = {}
        for s, e in P3_EXPORTS.items():
            with np.load(_rp(f'{e}/tfm_msre_matrices.npz')) as z:
                out[s] = np.asarray(z[f'{mk}_nu_fission_mom_mean'][0])
        _REAL[key] = out
    return _REAL[key]


def own_tk(z) -> dict:
    """TK1, TK2 by this module from a kernel npz."""
    A, M = z['A_mean'], z['M_mean']
    ea, eb = z['edges_A_s'], z['edges_B_s']
    lo, hi = ea[:-1], ea[1:]
    s0 = A.sum(axis=-1)
    nz = M[0] > 0
    out = {'tk1_el': float(np.max(np.abs(s0 - M[0])[nz] / M[0][nz])),
           'a_without_m0': int(np.count_nonzero(~nz & (s0 != 0)))}
    viol = []
    for n, m in ((1, M[1]), (2, M[2])):
        lo_n, hi_n = (A * lo ** n).sum(axis=-1), (A * hi ** n).sum(axis=-1)
        viol += [np.max((lo_n - m)[nz] / m[nz]), np.max((m - hi_n)[nz] / m[nz])]
    out['tk2_el'] = float(max(viol))
    h, G, T = z['hist_B_mean'], z['global_moments_mean'], z['time_bin_moments_B_mean']
    out['tk1_gl'] = abs(float(h.sum()) - float(G[0])) / float(G[0])
    lb, hb = eb[:-1], eb[1:]
    pos = h > 0
    vg, vb = [], []
    for n in (1, 2):
        vg += [((h * lb ** n).sum() - G[n]) / G[n], (G[n] - (h * hb ** n).sum()) / G[n]]
        vb += [np.max((h * lb ** n - T[n])[pos] / T[n][pos]),
               np.max((T[n] - h * hb ** n)[pos] / T[n][pos])]
    out['tk2_gl'], out['tk2_bin'] = float(max(vg)), float(max(vb))
    out['moment_in_empty_bin'] = int(np.count_nonzero(~pos & np.any(T != 0, axis=0)))
    return out


@needs_records
@pytest.mark.parametrize('key', sorted(KERNELS))
def test_real_tk1_tk2_tk4(key):
    """TK1 (1e-12; recorded 1e-15 scale), TK2 (1e-10; every bound held by
    at least 1.5e-6 relative), TK4 (born support = bins holding sites of
    source.h5, by this module's location) on each kernel, pilot included;
    the P2 edges; the manifest verdicts agree."""
    rel = KERNELS[key]
    _need(f'{rel}/manifest.json', f'{rel}/{TK_NPZ}')
    m = json.loads(_rp(f'{rel}/manifest.json').read_text())
    assert m['kernel_export']['sha256'] == _sha_big(_rp(f'{rel}/{TK_NPZ}'))
    mk = key[1]
    assert m['mesh_key'] == mk and m['build_name'] == 'necluster'
    with np.load(_rp(f'{rel}/{TK_NPZ}')) as zf:
        z = {k: zf[k] for k in zf.files}
    assert_p2_edges(z['edges_A_s'], EDGES_A)
    assert_p2_edges(z['edges_B_s'], EDGES_B)
    t = own_tk(z)
    assert t['tk1_el'] <= 1e-14 and t['tk1_gl'] <= 1e-14 and t['a_without_m0'] == 0, t
    assert max(t['tk2_el'], t['tk2_gl'], t['tk2_bin']) <= -1e-6, t
    assert t['moment_in_empty_bin'] == 0
    mesh = m['meshes'][mk]
    sb = own_site_bins(_source_bank(), mesh)
    has = np.zeros(mesh['n_bins'], dtype=bool)
    has[sb[sb >= 0]] = True
    sup = (z['M_mean'][0].sum(axis=0) > 0) | np.any(z['A_mean'] > 0, axis=(0, 2))
    assert np.array_equal(sup, has)
    # 296 of the 298 fueled C2 bins hold a site (the bank record's count)
    assert int(has.sum()) == {'C2': 296, 'C1': 84}[mk]
    rec = json.loads(_rp(f'{BANKS}/tk_banks.json').read_text())
    assert rec['source_file']['site_bins'][mk] == {'n_bins_with_sites': int(has.sum()),
                                                   'sites_outside': int((sb < 0).sum())}
    assert m['tk_checks']['pass'] == {'TK1': True, 'TK2': True, 'TK4': True}
    assert m['settings']['create_fission_neutrons'] is False
    assert m['secondary_birth_inheritance'] is True
    assert m['source_file']['sha256'] == _sha_big(_rp(f'{BANKS}/source.h5'))


@needs_records
@pytest.mark.parametrize('key', [k for k in sorted(KERNELS) if k[0] != 'pilot900'])
def test_real_tk3_no_kernel_share(key):
    """TK3: in every P3 replica the production share in elements with
    replica M0 > 0 and no kernel M0 is <= 1e-3 (recorded at most 1.2e-4 on
    C2 and 7e-6 on C1)."""
    rel = KERNELS[key]
    _need(f'{rel}/{TK_NPZ}')
    with np.load(_rp(f'{rel}/{TK_NPZ}')) as zf:
        has = zf['M_mean'][0] > 0
    lim = {'C2': 1.2e-4, 'C1': 7e-6}[key[1]]
    for s, m0 in _p3_m0(key[1]).items():
        share = float(m0[(m0 > 0) & ~has].sum() / m0.sum())
        assert share <= lim <= TK3 / 8, (key, s, share)


@needs_records
def test_real_coverage_and_ct2():
    """A4.5 and CT2 from the pilot C2 kernel, the five P3 exports, the
    union source and the pilot's log, by this module: N_required about
    1.86e6, so N = 1e7 (the floor); P_seed = N / rate + init <= 3 h; the
    coverage record equals it; the production specs take 1e5 x 100."""
    rel = KERNELS[('pilot900', 'C2')]
    _need(f'{rel}/{TK_NPZ}', f'{OWL}/coverage/coverage.json',
          'msre-p10a-pilot-r1-runs/pilot900/run_stdout.log')
    m = json.loads(_rp(f'{rel}/manifest.json').read_text())
    with np.load(_rp(f'{rel}/{TK_NPZ}')) as zf:
        pilot = zf['M_mean'][0]
    mesh = m['meshes']['C2']
    sb = own_site_bins(_source_bank(), mesh)
    has = np.zeros(mesh['n_bins'], dtype=bool)
    has[sb[sb >= 0]] = True
    n_eig = set()
    for e in P3_EXPORTS.values():
        b = json.loads(_rp(f'{e}/manifest.json').read_text())['budget']
        n_eig.add(b['n_particles'] * b['n_realizations'])
    assert n_eig == {10_000_000}
    alpha, need, req, nseed = own_coverage(_p3_m0('C2'), 10_000_000, pilot, m['histories'], has)
    rec = json.loads(_rp(f'{OWL}/coverage/coverage.json').read_text())
    assert m['histories'] == 2_000_000
    assert 1.5e6 <= req <= 2.5e6 and nseed == N_MIN == rec['N_seed']
    assert rec['N_required'] == pytest.approx(req, rel=1e-9)
    assert rec['eigenvalue_proxy']['alpha'] == pytest.approx(alpha, rel=1e-9)
    log = _rp('msre-p10a-pilot-r1-runs/pilot900/run_stdout.log').read_text()
    rate = float(next(ln.split('=')[1].split()[0] for ln in log.splitlines()
                      if 'Calculation Rate (active)' in ln))
    init = float(next(ln.split('=')[1].split()[0] for ln in log.splitlines()
                      if 'Total time for initialization' in ln))
    p = nseed / rate + init
    assert p <= CT2_H * 3600 / 10
    assert rec['CT2']['P_seed_s'] == p and rec['CT2']['proceed'] is True
    assert rec['CT2']['cap_C_s'] == min(1.25 * p, 3.75 * 3600)
    for s in SEEDS:
        spec = json.loads(_rp(f'msre-p10a-r1-runs/seed{s}/{SPEC_JSON}').read_text())
        assert spec['budget'] == {'particles': nseed // 100, 'batches': 100,
                                  'histories_total': nseed}
        assert spec['coverage_record']['sha256'] == PINS[f'{OWL}/coverage/coverage.json']
        assert spec['settings']['seed'] == s and spec['of_record'] is True


@needs_records
@pytest.mark.parametrize('run', ['msre-p10a-r1-runs/seed901', 'msre-p10a-r1-runs/seed902',
                                 'msre-p10a-pilot-r1-runs/pilot900'])
def test_real_generated_settings_and_tallies(run):
    """A4.4 on the run inputs of record (K5, K6, T13-T15): fixed source,
    create_fission_neutrons false, the opt-in true once, the file source,
    the budget; tallies.xml: the Time filters on the P2 edges, collision
    everywhere, 8 tallies; inputs equal the spec's sha256."""
    _need(f'{run}/settings.xml', f'{run}/tallies.xml', f'{run}/{SPEC_JSON}')
    spec = json.loads(_rp(f'{run}/{SPEC_JSON}').read_text())
    for n in TM.P.RUN_INPUTS:
        assert sha256(_rp(f'{run}/{n}')) == spec['inputs_sha256'][n], n
    root = ET.parse(_rp(f'{run}/settings.xml')).getroot()
    assert root.findtext('run_mode').strip() == 'fixed source'
    assert [e.text.strip() for e in root.findall('create_fission_neutrons')] == ['false']
    assert [e.text.strip() for e in root.findall('secondary_birth_inheritance')] == ['true']
    assert root.find('inactive') is None
    (s,) = root.findall('source')
    assert s.get('type') == 'file' and (s.get('file') or s.findtext('file')).strip() == 'source.h5'
    pilot = 'pilot' in run
    want = (100000, 20, 900) if pilot else (100000, 100, int(run[-3:]))
    assert (int(root.findtext('particles')), int(root.findtext('batches')),
            int(root.findtext('seed'))) == want
    t = ET.parse(_rp(f'{run}/tallies.xml')).getroot()
    filters = {f.get('id'): f for f in t.findall('filter')}
    tallies = t.findall('tally')
    assert len(tallies) == 8
    n_a = n_b = 0
    for x in tallies:
        assert x.findtext('estimator').strip() == 'collision'
        for fid in x.findtext('filters', '').split():
            f = filters[fid]
            if f.get('type') == 'time':
                e = floats(f.findtext('bins'))
                if e.size == N_EDGES_A:
                    assert_p2_edges(e, EDGES_A)
                    n_a += 1
                else:
                    assert_p2_edges(e, EDGES_B)
                    n_b += 1
    assert (n_a, n_b) == (2, 2)


@needs_records
def test_real_caps_from_the_recorded_walls():
    """CT1-CT3 and the memory rule from the run records on owl: each bank
    rerun's cap gate C = 2.5 h passed; the production runs' gates C =
    min(1.25 P, 3.75 h); the OpenMC walls sum far below 20 worker-hours;
    the pilot's peak RSS below 16 GB."""
    total = 0.0
    for s in range(1, 6):
        d = f'msre-p10a-r1-runs/bank_seed{s}'
        _need(f'{d}/run_info.json', f'{d}/msre_eigen_run.json')
        r = json.loads(_rp(f'{d}/msre_eigen_run.json').read_text())
        assert r['cap_gate']['cap_s'] == CT1_H * 3600 and r['cap_gate']['pass'] is True
        assert r['site'] == 'necluster' and r['site_label'].startswith('necluster worker ')
        total += json.loads(_rp(f'{d}/run_info.json').read_text())['wall_time_s']
    cov = json.loads(_rp(f'{OWL}/coverage/coverage.json').read_text())
    for d in ('msre-p10a-r1-runs/seed901', 'msre-p10a-r1-runs/seed902',
              'msre-p10a-pilot-r1-runs/pilot900'):
        r = json.loads(_rp(f'{d}/{RUN_JSON}').read_text())
        if 'pilot' in d:
            assert r['memory']['peak_rss_bytes'] <= RSS_LIMIT / 4
        else:
            assert r['cap_gate']['cap_s'] == cov['CT2']['cap_C_s'] and r['cap_gate']['pass']
        total += json.loads(_rp(f'{d}/run_info.json').read_text())['wall_time_s']
    assert total <= CT3_H * 3600 / 2


def _relinked(tmp: Path, rel: str, run_rel: str, files) -> Path:
    """A copy of a manifest whose chain points at the owl copies of its run
    files; the arrays linked (read only)."""
    m = json.loads(_rp(f'{rel}/manifest.json').read_text())
    d = tmp / rel.replace('/', '_')
    d.mkdir()
    for link, name in files:
        m[link]['path'] = str(_rp(f'{run_rel}/{name}'))
        assert sha256(_rp(f'{run_rel}/{name}')) == m[link]['sha256'], (rel, link)
    (d / 'manifest.json').write_text(json.dumps(m))
    for n in os.listdir(_rp(rel)):
        if n != 'manifest.json':
            os.symlink(_rp(f'{rel}/{n}'), d / n)
    return d


@needs_records
@pytest.mark.parametrize('key', sorted(KERNELS))
def test_real_kernel_opens_on_owl(tmp_path, key):
    """The validator on each kernel of record: nothing refused; relinked to
    the owl copies of its run files the chain is verified, no warning."""
    rel = KERNELS[key]
    run = ('msre-p10a-pilot-r1-runs/' if key[0] == 'pilot900' else 'msre-p10a-r1-runs/') + key[0]
    _need(f'{rel}/manifest.json', f'{run}/run_info.json')
    ds = tfm.open_artifact(_rp(rel))
    assert ds.checks.refused is False
    d = _relinked(tmp_path, rel, run, (('run_info', 'run_info.json'), ('run_record', RUN_JSON),
                                       ('spec', SPEC_JSON)))
    ds = tfm.open_artifact(d)
    assert ds.checks.refused is False and ds.checks.warnings == [], ds.checks.warnings
    assert ds.checks.subject['chain_verified'] is True


@needs_records
@pytest.mark.skipif(not FULL, reason='opt-in MSRNOISE_MSRE_P10A_FULL=1 (reads about 1.5 GB)')
def test_real_tk6_on_owl(tmp_path):
    """TK6 on owl: the check CLI on the five P3 exports --replica-set
    --fixed-source <kernel> exits 0 for each of the four kernels; a library
    call of bind_fixed_source_set on each mesh's pair passes."""
    _need(*(f'{e}/manifest.json' for e in P3_EXPORTS.values()))
    env = {**_clean_env(), 'PYTHONPATH': str(ROOT / 'src'), 'TMPDIR': str(tmp_path)}
    for i, key in enumerate(k for k in sorted(KERNELS) if k[0] != 'pilot900'):
        out = tmp_path / f'chk{i}'
        p = subprocess.run([sys.executable, '-m', 'msrnoise.tfm',
                            *(str(_rp(e)) for e in P3_EXPORTS.values()), '--replica-set',
                            '--fixed-source', str(_rp(KERNELS[key])), '--output-dir', str(out)],
                           env=env, capture_output=True, text=True, timeout=1800)
        assert p.returncode == 0, (key, p.stderr[-2000:])
    reps = [tfm.open_artifact(_rp(e)) for e in P3_EXPORTS.values()]
    for mk in ('C2', 'C1'):
        ks = [tfm.open_artifact(_rp(KERNELS[(s, mk)])) for s in ('seed901', 'seed902')]
        b = V.bind_fixed_source_set(ks, reps, mesh=mk)
        assert b.record.refused is False
        assert b.record.status('msre_named_build') == 'pass'
