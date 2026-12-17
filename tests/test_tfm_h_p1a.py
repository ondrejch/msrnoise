"""TASK-20261121-03 P1a: the TRIGA transport tools of paper H (``tools/tfm_b_p3.py``,
``tools/tfm_c.py``): born-type moment tallies (``--tally-set p3bt``), separate source
points, the eigenvalue replica path with the cluster site layer (``eigen-replica``), the
fixed-source options (``--source-exports``, ``--born prompt``, ``--source-points``), the
one-generation eigenvalue control (``eg-control``) and ``offset-report``.

Every expected value is derived here from the card (P1a work items 1-6, criteria T-1..T-5,
facts F3, F6, F8) and independent numpy, never read from the code under test:

* **T-1** (defaults byte-identical): ``tfm_b_p3.py generate --seed 1`` writes the four inputs
  whose sha256 the reprov seed-1 run records (literals below, ``run_info.json``), and the same
  spec as the base commit's tool (``git archive 910b77c tools``) except ``generated`` and
  ``tool``; ``eigen-rerun generate`` still passes its reference check and writes what the base
  commit's writes; a default ``fixed-source generate`` writes the base commit's settings,
  tallies and ``source.h5`` bytes (synthetic exports here; the P7c 701 command on the real
  records behind ``MSRNOISE_H_P1A_FULL=1``).
* **Layout** (item 1, section 11.1): OpenMC's flat order, first filter slowest; the synthetic
  statepoint enumerates bins with ``itertools.product`` in filter order and gives each bin a
  value linear in its own indices with distinct weights, on non-cubic meshes (A 3x2x2, R1
  2x1x3 = 6 bins = the number of families, 3 moments): every exported array is checked
  element by element against hand loops over its documented axes (born_type, moment, dest,
  born[, family]).
* **T-3 rule**: per moment order m, max |sum_t X[t, m] - Y[m]| / max |Y[m]| <= 1e-12 (the
  moment orders differ by 1e-9 here, so a global denominator hides an order-2 error).
* **T-4**: tally memory (F3) = sum over the three tallies of 7 x n_born x n_dest x [6] x 3 x
  scores x 24 B, 1,272,241,152 B on the default meshes (A 256 bins, R1 1000);
  ``--born prompt`` on the P7c union bank keeps 49689 sites and drops 311 (F6).
* **Source points** (item 2): batches inactive+10, ..., the last always included (60, 70, ...,
  150 at the default budget), ``<separate>true</separate>``, files ``source.<b zero padded to
  the width of the batch count>.h5``; with separate source points the statepoint holds no
  source bank, so the export copies every file into ``source_points/`` (sha256 equal to the run
  record) and the final bank is the last batch's file (the implementer's judgment call, card
  2026-11-22 entry).
* **Site layer** (item 3, F8): class c01 only, from ``python_env.cpu_class.class`` or, without
  that block, the c01 CPU model; the cap gate refuses when prior + projection > cap (equality
  runs); refusals exit 3 and write ``refused-*.json``.
* **offset-report** (item 6, card P4): T_EIG = sum M1 / sum M0 over the group's replicas, O, M,
  P = mean_j of the ratios - 1, t = mean / (sd_j (ddof 1) / sqrt(n)), significant at |t| >=
  3.18 for n = 4 groups only; D3 against the mean of 701 and 702 with se_ref = sqrt(se701^2 +
  se702^2) / 2; Q-build se = sd (ddof 1) / sqrt(n); readings R-A..R-D; the decomposition of
  ``latex/h-open-tfm/figures/fixed_source_offset.py`` recomputed here with that script's
  expressions. T-5: on the P7c records as one group the four numbers of
  ``fixed_source_offset_out.json`` within 1e-12 relative.

Tiers: (1) pure tests, no openmc, no h5py (stub modules serve the synthetic statepoint);
(2) tests that need the venv's ``openmc`` and ``h5py`` (skipped without them, as in CI);
(3) real-data tests on ``00runs/`` records (skip when absent: this checkout or the main
worktree of a linked one); ``MSRNOISE_H_P1A_FULL=1`` adds the P7c commands on the real
statepoints (about 30 s of hashing); (4) the tnas smoke records (T-2, T-3), read from
``MSRNOISE_H_P1A_SMOKE_EXPORT`` (an eigen-replica export dir) when set, else skipped.
No transport. Every git spawn runs without any ``GIT_*`` variable.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import importlib
import importlib.util
import io
import itertools
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable, readable_dir, readable_file
from support_tfm import _deck, FakeH5, RegularMesh

ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_H_P1A_FULL') == '1'
SMOKE = os.environ.get('MSRNOISE_H_P1A_SMOKE_EXPORT')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load('_tfm_c_for_h_p1a', ROOT / 'tools' / 'tfm_c.py')   # puts ROOT/tools on sys.path
B3 = importlib.import_module('tfm_b_p3')    # the module object tfm_c's functions import
B = TC.B
P = TC.P
assert B3.B is B and Path(B3.__file__).resolve() == (ROOT / 'tools' / 'tfm_b_p3.py').resolve()

try:
    import openmc as _openmc   # noqa: F401
    import h5py as _h5py       # noqa: F401
    HAVE_OPENMC = True
except Exception:              # noqa: BLE001
    HAVE_OPENMC = False
need_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='needs the openmc and h5py packages')


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch):
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key, raising=False)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(p: Path, obj) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True))
    return p


def read_json(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ card literals
BASE = '910b77c'                    # master at the P1a base (card: "master's" inputs)
DECK = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
REPROV_INPUTS = {   # reprov/eig_seed1/run_info.json inputs_sha256 (card T-1, F7)
    'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
    'settings.xml': 'e2c3f1721ab62639e56ae51eefc2df8266fa48add5f183fbf0ea15cac5f28cb1',
    'tallies.xml': '274067e776a276144bde2dcc38deed6b49640b027de74df2fe155b0b17b3a02a'}
P7C701_INPUTS = {   # p7c-r1/fs_seed701/run inputs (T-1, the P7c command)
    'settings.xml': '7946e7f73cfc2afa888ef8b3f03604d52272a360b343b9c6ae9641af180a9dbc',
    'source.h5': '81caf3b3c371be27b10c054528b90ca9c67bd383063f958b20fe47b2cf30cfcd',
    'tallies.xml': '169de19b33816b4887899098a3f5551033221d837e3938e096195da99c0a6350'}
BT_BYTES_DEFAULT = 1_272_241_152    # F3 / T-4
P7C_KEPT, P7C_DROPPED = 49689, 311  # F6 / T-4
T5 = {'column_mean_part_rel': 0.00815356482305848,          # T-5 (fixed_source_offset_out.json)
      'column_weight_part_rel': 0.0017707773656856973,
      'element_mean_part_rel_diag': -8.092036220949106e-05,
      'element_mean_part_rel_offdiag': 0.007808243782459306}
T5_EIG_POOLED = 5.730204118370537e-05   # the same file, global_mean_time_s.eig_pooled
C01 = 'AMD EPYC 7543P 32-Core Processor'
NE_PINS = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
           'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
           'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
NF, BT = 6, 7
RTOL = 1e-12


# =================================================================== base commit
def _base_tools(dest: Path):
    """tools/ of the base commit (git archive, no GIT_* variable); None when the object is
    not in this clone (a shallow clone or an exported tree)."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE, 'tools'],
                           capture_output=True, timeout=60, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0 or not p.stdout:
        return None
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        t.extractall(dest, filter='data')
    return dest / 'tools'


def _run_tool(tool: Path, *args, cwd=None):
    env = dict(_git_env(), PYTHONDONTWRITEBYTECODE='1')
    return subprocess.run([sys.executable, str(tool), *map(str, args)], capture_output=True,
                          text=True, timeout=300, env=env, cwd=cwd)


def _drop(d: dict, keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


# ===================================================================== tier 1 =====
# --------------------------------------------------------- item 1: the tally set
def _default_spec(**kw):
    return B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT), **kw)


def test_bt_tallies_as_the_card_states():
    assert B3.TALLY_SETS == ('p3', 'p3bt') and B3.BT_SUM_RTOL == 1e-12
    want = {'bt_mom': ('A', ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'],
                       ['nu-fission', 'prompt-nu-fission']),
            'bt_del_mom': ('A', ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup',
                                 'LifetimeMoment'], ['delayed-nu-fission']),
            'r1_bt_mom': ('R1', ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'],
                          ['nu-fission', 'prompt-nu-fission'])}
    spec = _default_spec(tally_set='p3bt')
    base = _default_spec()
    used = {t['id'] for n, t in base['tallies'].items()}
    ids = []
    for name, (mesh, kinds, scores) in want.items():
        t = spec['tallies'][name]
        assert [f['type'] for f in t['filters']] == kinds and t['scores'] == scores
        assert t['estimator_xml'] == 'collision' and t['estimator_expected'] == 'collision'
        assert {f['mesh'] for f in t['filters'] if 'mesh' in f} == {mesh}
        dgb = t['filters'][0]
        assert dgb['bins'] == list(range(7))
        for f in t['filters']:
            if f['type'] == 'DelayedGroup':
                assert f['bins'] == [1, 2, 3, 4, 5, 6]
            if f['type'] == 'LifetimeMoment':
                assert f['order'] == 2
        ids.append(t['id'])
    # ids free (no P2/P3 tally uses them) and distinct; the filters reuse existing ids
    assert len(set(ids)) == 3 and not set(ids) & used
    fids = {f['id'] for t in base['tallies'].values() for f in t['filters']}
    assert {f['id'] for n in want for f in spec['tallies'][n]['filters']} <= fids
    assert spec['tally_set'] == 'p3bt'
    assert set(spec['tallies']) == set(base['tallies']) | set(want)
    for n, t in base['tallies'].items():
        assert spec['tallies'][n] == t


def test_default_spec_has_no_opt_in_keys_and_r1_only_with_r1():
    spec = _default_spec()
    assert not set(spec['tallies']) & set(B3.BT_TALLIES)
    assert 'tally_set' not in spec and 'source_points' not in spec
    assert not {k for k in spec['tally_memory'] if k.startswith('bt_')}
    a_only = B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT), born_meshes=('A',), tally_set='p3bt')
    assert {'bt_mom', 'bt_del_mom'} <= set(a_only['tallies'])
    assert 'r1_bt_mom' not in a_only['tallies']
    assert a_only['tally_memory']['bt_tallies'] == ['bt_mom', 'bt_del_mom']
    with pytest.raises(ValueError, match='tally set'):
        _default_spec(tally_set='full')


def _bt_bytes(nA, nR1, with_r1=True):
    """F3: 7 born types x n_born x n_dest x [6 families] x 3 moments x scores x 24 B."""
    n = 7 * nA * nA * 3 * 2 + 7 * nA * nA * 6 * 3 * 1
    if with_r1:
        n += 7 * nR1 * nR1 * 3 * 2
    return n * 24


def test_tally_memory_estimate_f3():
    spec = _default_spec(tally_set='p3bt')
    nA, nR1 = spec['meshes']['A']['n_bins'], spec['meshes']['R1']['n_bins']
    assert (nA, nR1) == (256, 1000)
    tm = spec['tally_memory']
    assert tm['bt_bytes'] == _bt_bytes(nA, nR1) == BT_BYTES_DEFAULT
    assert tm['bt_n_results'] * 24 == tm['bt_bytes']
    base = _default_spec()['tally_memory']
    assert tm['bytes'] == base['bytes'] + BT_BYTES_DEFAULT
    assert tm['p3_bytes'] == base['p3_bytes']
    for name, per in (('bt_mom', 7 * nA * nA * 3 * 2), ('bt_del_mom', 7 * nA * nA * 6 * 3),
                      ('r1_bt_mom', 7 * nR1 * nR1 * 3 * 2)):
        assert tm['per_tally'][name]['n_results'] == per
    a_only = B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT), born_meshes=('A',),
                           tally_set='p3bt')['tally_memory']
    assert a_only['bt_bytes'] == _bt_bytes(nA, nR1, with_r1=False)
    small = B3.tally_layout({'meshes': {'A': {'n_bins': 5}, 'R1': {'n_bins': 3}},
                             'tallies': {n: t for n, t in spec['tallies'].items()
                                         if n in B3.BT_TALLIES}})
    assert small['bt_bytes'] == _bt_bytes(5, 3)


# --------------------------------------------------------- item 2: source points
@pytest.mark.parametrize('budget,batches,files', [
    (None, list(range(60, 151, 10)), [f'source.{b:03d}.h5' for b in range(60, 151, 10)]),
    ({'batches': 155, 'inactive': 50}, [60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 155],
     None),
    ({'batches': 20, 'inactive': 5}, [15, 20], ['source.15.h5', 'source.20.h5']),
    ({'batches': 22, 'inactive': 2}, [12, 22], ['source.12.h5', 'source.22.h5']),
    ({'batches': 8, 'inactive': 2}, [8], ['source.8.h5']),
    ({'batches': 1000, 'inactive': 985}, [995, 1000], ['source.0995.h5', 'source.1000.h5'])])
def test_source_point_batches_and_files(budget, batches, files):
    got = B3.source_point_batches(budget)
    assert got == batches
    nb = (budget or {}).get('batches', 150)
    if files is not None:
        assert B3.source_point_files(got, nb) == files


def test_spec_source_points_record():
    spec = _default_spec(source_points=True)
    sp = spec['source_points']
    assert sp['batches'] == list(range(60, 151, 10)) and sp['separate'] is True
    assert sp['files'][0] == 'source.060.h5' and sp['final_bank_file'] == 'source.150.h5'
    assert sp['final_bank_batch'] == 150
    assert 'tally_set' not in spec
    assert _drop(spec, ('source_points',)) == _default_spec()


SETTINGS_TEXT = ("<?xml version='1.0' encoding='UTF-8'?>\n<settings>\n"
                 "  <run_mode>eigenvalue</run_mode>\n  <particles>100</particles>\n"
                 "  <batches>20</batches>\n  <inactive>5</inactive>\n"
                 "  <ifp_n_generation>10</ifp_n_generation>\n  <seed>1</seed>\n"
                 "  <output>\n    <tallies>false</tallies>\n  </output>\n</settings>")


def test_add_source_points_inserts_the_element_only(tmp_path):
    p = tmp_path / 'settings.xml'
    p.write_text(SETTINGS_TEXT)
    old = p.read_bytes()
    rec = B3.add_source_points(p, [15, 20])
    new = p.read_bytes()
    a, b = old.decode().splitlines(), new.decode().splitlines()
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if o[0] != 'equal']
    assert len(ops) == 1 and ops[0][0] == 'insert'
    assert b[ops[0][3]:ops[0][4]] == ['  <source_point>', '    <batches>15 20</batches>',
                                      '    <separate>true</separate>', '  </source_point>']
    assert b[ops[0][4]] == '  <output>'           # before <output>
    root = ET.fromstring(new)
    el = root.find('source_point')
    assert el.findtext('batches').split() == ['15', '20'] and el.findtext('separate') == 'true'
    assert rec['inserted_lines'] == b[ops[0][3]:ops[0][4]]
    with pytest.raises(ValueError, match='already present'):
        B3.add_source_points(p, [15, 20])
    assert p.read_bytes() == new and not list(tmp_path.glob('*.partial'))


def test_source_point_element():
    el = B3.source_point_element([60, 70])
    assert el.tag == 'source_point' and [c.tag for c in el] == ['batches', 'separate']
    assert el.findtext('batches') == '60 70' and el.findtext('separate') == 'true'


# --------------------------------------------------------- the T-3 sum rule
def _sum_arrays(rng, n=4, scale=(1.0, 3e-5, 2e-9)):
    x = rng.uniform(0.5, 1.5, size=(BT, 3, n, n)) * np.asarray(scale)[None, :, None, None]
    xd = rng.uniform(0.5, 1.5, size=(BT, 3, n, n, NF)) * np.asarray(scale)[None, :, None, None,
                                                                            None]
    return {'bt_nu_fission_mom_mean': x, 'nu_fission_mom_mean': x.sum(axis=0),
            'bt_delayed_nu_fission_mom_mean': xd, 'delayed_nu_fission_mom_mean': xd.sum(axis=0)}


def test_bt_sum_check_passes_consistent_arrays_and_names_its_references():
    a = _sum_arrays(np.random.default_rng(1))
    c = B3.bt_moment_sum_check(a)
    assert c['pass'] is True and c['rtol'] == 1e-12
    assert set(c['arrays']) == {'bt_nu_fission_mom', 'bt_delayed_nu_fission_mom'}
    assert c['arrays']['bt_nu_fission_mom']['reference'] == 'nu_fission_mom'
    assert c['arrays']['bt_delayed_nu_fission_mom']['reference'] == 'delayed_nu_fission_mom'
    assert c['max_rel'] <= 1e-15
    assert B3.BT_SUM_REFERENCE == {'bt_nu_fission_mom': 'nu_fission_mom',
                                   'bt_prompt_nu_fission_mom': 'prompt_nu_fission_mom',
                                   'bt_delayed_nu_fission_mom': 'delayed_nu_fission_mom',
                                   'r1_bt_nu_fission_mom': 'r1_nu_fission_mom',
                                   'r1_bt_prompt_nu_fission_mom': 'r1_prompt_nu_fission_mom'}
    assert B3.bt_moment_sum_check({})['pass'] is False


@pytest.mark.parametrize('m,rel,ok', [(2, 1e-6, False), (2, 5e-11, False), (2, 1e-14, True),
                                      (1, 5e-11, False), (0, 5e-11, False), (0, 1e-14, True)])
def test_bt_sum_check_per_moment_denominator_and_tolerance(m, rel, ok):
    """An error of rel x max|Y[m]| in moment m: the per-order rule sees rel; a global
    denominator sees rel x 2e-9 for m = 2 (passes); 5e-11 is 50x above 1e-12 and 100x below
    a 1e-9 tolerance, 1e-14 100x below the limit."""
    a = _sum_arrays(np.random.default_rng(2))
    y = a['nu_fission_mom_mean']
    a['nu_fission_mom_mean'] = y.copy()
    a['nu_fission_mom_mean'][m, 1, 2] += rel * np.abs(y[m]).max()
    c = B3.bt_moment_sum_check(a)
    got = c['arrays']['bt_nu_fission_mom']['max_rel_by_moment']
    assert got[m] == pytest.approx(rel, rel=1e-3 if rel > 1e-13 else 0.2)
    assert c['arrays']['bt_nu_fission_mom']['pass'] is ok and c['pass'] is ok
    assert c['arrays']['bt_delayed_nu_fission_mom']['pass'] is True


def test_bt_sum_check_sums_born_type_axis_and_refuses_shape():
    a = _sum_arrays(np.random.default_rng(3), n=3)
    # a sum over the moment axis has the shape (7, 3, 3) = (t, d, b) here
    a['nu_fission_mom_mean'] = a['bt_nu_fission_mom_mean'].sum(axis=1)[:3]
    assert B3.bt_moment_sum_check(a)['arrays']['bt_nu_fission_mom']['pass'] is False
    a = _sum_arrays(np.random.default_rng(3))
    a['nu_fission_mom_mean'] = a['nu_fission_mom_mean'][:, :, :3]
    with pytest.raises(ValueError, match='shape'):
        B3.bt_moment_sum_check(a)


# --------------------------------------------------------- synthetic p3bt statepoint
MESH_OVR = {'A': {'dims': (3, 2, 2)}, 'R1': {'dims': (2, 1, 3)}}
NBINS = {'A': 12, 'R1': 6}
BUDGET = {'particles': 1000, 'batches': 20, 'inactive': 5}
SEED = 7
N_REAL = BUDGET['batches'] - BUDGET['inactive']
SP_VERSION = (0, 16, 1)
AXIS = {'DelayedGroupBorn': 't', 'MeshBorn': 'b', 'Mesh': 'd', 'DelayedGroup': 'f',
        'LifetimeMoment': 'm'}
TW = 13 ** 4
MOMF = (1.0, 3e-5, 2e-9)
SCALE = {'A': 1.0, 'R1': 1.5}
EPS = 3e-7


def momv(t, m):
    """moment weight of born type t (= 1 at m = 0: the P3 moment-0 tallies stay the sums)."""
    return MOMF[m] * (1.0 + 0.1 * t * m)


def nu_v(t, d, b, key):
    return SCALE[key] * (1.0 + b + 13 * d + TW * t)


def de_v(t, d, b, f, key):
    return 1e-6 * SCALE[key] * (2.0 + b + 13 * d + 169 * f + TW * t)


def pr_v(t, d, b, key):
    return (1.0 - EPS) * nu_v(t, d, b, key) - sum(de_v(t, d, b, f, key) for f in range(NF))


def payload(name, j, ix):
    key = 'R1' if name.startswith('r1_') else 'A'
    t, b, d, f, m = (ix.get(a, 0) for a in 'tbdfm')
    fn = nu_v if j == 0 else pr_v
    if name in ('bt_nu', 'r1_bt_nu'):
        return fn(t, d, b, key)
    if name in ('bt_del', 'r1_bt_del'):
        return de_v(t, d, b, f, key)
    if name in ('bt_mom', 'r1_bt_mom'):
        return momv(t, m) * fn(t, d, b, key)
    if name == 'bt_del_mom':
        return momv(t, m) * de_v(t, d, b, f, 'A')
    if name == 'bt_abs':
        return 0.01 * (1.0 + b + 13 * d + 13 ** 3 * m + TW * t)
    if name in ('nu_mom', 'r1_mom'):
        return sum(momv(u, m) * fn(u, d, b, key) for u in range(BT))
    if name == 'del_mom':
        return sum(momv(u, m) * de_v(u, d, b, f, 'A') for u in range(BT))
    if name == 'r1_del':
        return sum(de_v(u, d, b, f, 'R1') for u in range(BT))
    if name == 'r1_del_rowmom':
        return MOMF[m] * sum(de_v(u, d, bb, f, 'R1') for u in range(BT)
                             for bb in range(NBINS['R1']))
    return 1.0 + 0.5 * j + b + 13 * d + 169 * f + 0.01 * len(name)


FILTER_CLS = {k: type(k + 'Filter', (), {}) for k in AXIS}


def _counts(t, spec):
    out = []
    for f in t['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            out.append(spec['meshes'][f['mesh']]['n_bins'])
        elif f['type'] in ('DelayedGroupBorn', 'DelayedGroup'):
            out.append(len(f['bins']))
        else:
            out.append(f['order'] + 1)
    return out


def _filter(f, meshes, spec):
    obj = FILTER_CLS[f['type']]()
    obj.id = f['id']
    if f['type'] in ('MeshBorn', 'Mesh'):
        obj.mesh = meshes[spec['meshes'][f['mesh']]['id']]
        obj.num_bins = spec['meshes'][f['mesh']]['n_bins']
    elif f['type'] in ('DelayedGroupBorn', 'DelayedGroup'):
        obj.bins = list(f['bins'])
        obj.num_bins = len(f['bins'])
    else:
        obj.order = f['order']
        obj.num_bins = f['order'] + 1
    return obj


def flat_values(name, t, spec, j):
    """OpenMC's flat filter-bin vector: the first filter slowest (itertools.product)."""
    names = [AXIS[f['type']] for f in t['filters']]
    return np.array([payload(name, j, dict(zip(names, c)))
                     for c in itertools.product(*[range(n) for n in _counts(t, spec)])])


def _bank(xs, delayed):
    dt = np.dtype([('r', [('x', 'f8'), ('y', 'f8'), ('z', 'f8')]), ('wgt', 'f8'),
                   ('delayed_group', 'i4')])
    b = np.zeros(len(xs), dtype=dt)
    b['r']['x'] = xs
    b['wgt'] = 1.0
    b['delayed_group'] = delayed
    return b


class FakeStatePoint:
    def __init__(self, spec, source_bank, tweak=None):
        self.seed, self.run_mode = SEED, 'eigenvalue'
        self.n_particles, self.n_batches = BUDGET['particles'], BUDGET['batches']
        self.n_inactive, self.generations_per_batch = BUDGET['inactive'], 1
        self.n_realizations = N_REAL
        self.keff = types.SimpleNamespace(n=1.0071, s=0.0004)
        self.date_and_time = '2026-11-21 10:00:00'
        self.version = SP_VERSION
        self._f = types.SimpleNamespace(attrs={'version': (18, 1), 'git_sha1': 'f' * 40})
        self.meshes = {m['id']: RegularMesh(m) for m in spec['meshes'].values()}
        self.tallies, self.h5 = {}, {}
        if source_bank is not None:
            self.h5['source_bank'] = source_bank
        for name, t in spec['tallies'].items():
            means = np.stack([flat_values(name, t, spec, j) for j in range(len(t['scores']))],
                             axis=1)
            if tweak:
                tweak(name, means)
            std = 0.25 * means + 0.1
            self.tallies[t['id']] = types.SimpleNamespace(
                filters=[_filter(f, self.meshes, spec) for f in t['filters']],
                scores=list(t['scores']), estimator=t['estimator_expected'],
                mean=means[:, None, :], std_dev=std[:, None, :])
            n = N_REAL
            res = np.stack([means * n, n * ((n - 1) * std ** 2 + means ** 2)], axis=2)
            self.h5[f'tallies/tally {t["id"]}'] = {'n_realizations': np.array(n), 'results': res}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_tally(self, id):
        return self.tallies[id]


# source-point banks of the synthetic run: distinct sizes and delayed counts per file
SP_BANKS = {15: _bank([0.0, 1.0, 2.0], [0, 1, 0]),
            20: _bank([0.0, 0.5, 1.0, 2.0, 95.0], [0, 0, 3, 0, 0])}
SP_BANK_SITES = 4           # the statepoint bank of a run without source points


def make_kit(tmp: Path, monkeypatch, *, tally_set='p3bt', source_points=False, tweak=None,
             missing=()):
    """A p3bt (or p3) run of the small non-cubic meshes run through tfm_b_p3.run with a fake
    tfm_b.run (statepoint, source points, run_info), plus stub openmc/h5py modules serving the
    synthetic statepoint; with source points the statepoint holds no source bank."""
    deck = _deck(tmp)
    with monkeypatch.context() as m:
        orig = B.eigen_spec
        m.setattr(B, 'eigen_spec', lambda *a, **k: orig(*a, **k, mesh_overrides=MESH_OVR))
        spec = B3.eigen_spec(deck, SEED, BUDGET, tally_set=tally_set,
                             source_points=source_points)
    run = tmp / 'run'
    run.mkdir()
    for n in ('geometry.xml', 'materials.xml'):
        (run / n).write_text((deck / n).read_text())
    (run / 'settings.xml').write_text(
        '<settings><run_mode>eigenvalue</run_mode><ifp_n_generation>10</ifp_n_generation>'
        f'<seed>{SEED}</seed></settings>\n')
    (run / 'tallies.xml').write_text('<tallies/>\n')
    spec['inputs_sha256'] = {n: B._sha256(run / n) for n in B.RUN_INPUTS}
    (run / B.SPEC).write_text(json.dumps(spec))
    sp_path = run / 'statepoint.20.h5'
    files = {}
    if source_points:
        names = B3.source_point_files(spec['source_points']['batches'], BUDGET['batches'])
        files = {nm: SP_BANKS[b] for nm, b in zip(names, spec['source_points']['batches'])}
    sp = FakeStatePoint(spec, None if source_points else _bank([0.0, 1.0, 2.0, 95.0],
                                                                [0, 2, 0, 0]), tweak)

    def fake_run(run_dir, binary, xs=None):
        sp_path.write_bytes(b'synthetic statepoint')
        for nm in files:
            if nm not in missing:
                (Path(run_dir) / nm).write_bytes(f'source point {nm}'.encode())
        info = {'tool': 'tfm_b run', 'returncode': 0, 'inputs_sha256': spec['inputs_sha256'],
                'statepoints_sha256': {sp_path.name: B._sha256(sp_path)},
                'openmc_binary': {'path': '/fake/openmc', 'version': list(SP_VERSION),
                                  'sha256': NE_PINS['executable_sha256'],
                                  'libopenmc': {'sha256': NE_PINS['libopenmc_sha256']},
                                  'commit_hash_printed': NE_PINS['commit_hash_printed']},
                'cross_sections': {'path': '/fake/cross_sections.xml'},
                'openmc_clone_at_run': None, 'OMP_NUM_THREADS': '1', 'wall_time_s': 1.0}
        (Path(run_dir) / B.RUN_INFO).write_text(json.dumps(info))
        return Path(run_dir) / B.RUN_INFO

    def h5file(path, mode='r'):
        name = Path(path).name
        if name.startswith('source.'):
            return FakeH5({'source_bank': files[name]})
        return FakeH5(sp.h5)
    stub = types.ModuleType('openmc')
    stub.StatePoint = lambda path, autolink=True: sp
    h5 = types.ModuleType('h5py')
    h5.File = h5file
    monkeypatch.setitem(sys.modules, 'openmc', stub)
    monkeypatch.setitem(sys.modules, 'h5py', h5)
    monkeypatch.setattr(B, 'OPENMC_CLONE', tmp / 'no-openmc-clone')
    monkeypatch.setattr(B, 'run', fake_run)
    return types.SimpleNamespace(spec=spec, run=run, sp=sp, sp_path=sp_path, files=files)


def _expected(key):
    """Hand loops over the documented axes: (t, m, d, b) and (t, m, d, b, f)."""
    n = NBINS[key]
    nu, pr = np.empty((BT, 3, n, n)), np.empty((BT, 3, n, n))
    de = np.empty((BT, 3, n, n, NF))
    for t, m, d, b in itertools.product(range(BT), range(3), range(n), range(n)):
        nu[t, m, d, b] = momv(t, m) * nu_v(t, d, b, key)
        pr[t, m, d, b] = momv(t, m) * pr_v(t, d, b, key)
        for f in range(NF):
            de[t, m, d, b, f] = momv(t, m) * de_v(t, d, b, f, key)
    return nu, pr, de


def test_p3bt_export_layout_sums_and_manifest(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch)
    B3.run(kit.run, '/fake/openmc')
    B3.export(kit.run, tmp_path / 'exp', write_h5=False)
    arrays, man = B.load_export(tmp_path / 'exp')
    for key, pre in (('A', ''), ('R1', 'r1_')):
        nu, pr, de = _expected(key)
        n = NBINS[key]
        got = arrays[f'{pre}bt_nu_fission_mom_mean']
        assert got.shape == (BT, 3, n, n)
        np.testing.assert_array_equal(got, nu)
        np.testing.assert_array_equal(arrays[f'{pre}bt_prompt_nu_fission_mom_mean'], pr)
        np.testing.assert_allclose(arrays[f'{pre}bt_nu_fission_mom_std'], 0.25 * nu + 0.1,
                                   rtol=1e-15)
        # axis traps: born type (TW), moment (MOMF), dest (13), born (1)
        a = got[:, 0] / SCALE[key]
        assert np.allclose(a[1] - a[0], TW) and np.allclose(a[:, 1] - a[:, 0], 13)
        assert np.allclose(a[:, :, 1] - a[:, :, 0], 1)
        np.testing.assert_allclose(got[0, 2] / got[0, 0], MOMF[2], rtol=1e-14)
        if key == 'A':
            g = arrays['bt_delayed_nu_fission_mom_mean']
            assert g.shape == (BT, 3, n, n, NF)
            np.testing.assert_array_equal(g, de)
            np.testing.assert_allclose(arrays['bt_delayed_nu_fission_mom_std'], 0.25 * de + 0.1,
                                       rtol=1e-15)
        # T-3 by numpy here: sum over born type = the type-blind moment arrays
        for stem, ref in ((f'{pre}bt_nu_fission_mom', f'{pre}nu_fission_mom'),
                          (f'{pre}bt_prompt_nu_fission_mom', f'{pre}prompt_nu_fission_mom')):
            y = arrays[f'{ref}_mean']
            s = arrays[f'{stem}_mean'].sum(axis=0)
            for m in range(3):
                assert np.abs(s[m] - y[m]).max() / np.abs(y[m]).max() <= 1e-14
    assert 'r1_bt_delayed_nu_fission_mom_mean' not in arrays
    c = man['bt_moment_sum_check']
    assert man['tally_set'] == 'p3bt' and c['pass'] is True and c['rtol'] == 1e-12
    assert set(c['arrays']) == set(B3.BT_SUM_REFERENCE) and c['max_rel'] <= 1e-14
    ax = man['orientation']['axes']
    assert ax['bt_nu_fission_mom'] == ax['r1_bt_prompt_nu_fission_mom'] == [
        'born_type', 'moment', 'dest', 'born']
    assert ax['bt_delayed_nu_fission_mom'] == ['born_type', 'moment', 'dest', 'born', 'family']
    mc = man['statepoint_mapping_check']['max_abs_diff']
    assert {'bt_nu_fission_mom_mean', 'bt_delayed_nu_fission_mom_std',
            'r1_bt_prompt_nu_fission_mom_mean'} <= set(mc)
    assert all(v == 0 for v in mc.values()) and man['round_trip']['npz_max_abs_diff'] == 0
    assert 'source_points' not in man and 'final_bank' not in man
    assert man['source_bank_delayed_site_fraction'] == 0.25


def test_p3bt_export_records_a_failed_sum(tmp_path, monkeypatch):
    """A born-type moment array 1e-9 (relative to its moment-2 max) off the type-blind one is
    recorded as failed (recorded, not a refusal: the design)."""
    def tweak(name, means):
        if name == 'r1_bt_mom':
            idx = 2          # (t, b, d, m) = (0, 0, 0, 2) in OpenMC's flat order
            means[idx, 1] += 1e-9 * means[2::3, 1].max()
    kit = make_kit(tmp_path, monkeypatch, tweak=tweak)
    B3.run(kit.run, '/fake/openmc')
    B3.export(kit.run, tmp_path / 'exp', write_h5=False)
    man = read_json(tmp_path / 'exp' / 'manifest.json')
    c = man['bt_moment_sum_check']
    assert c['pass'] is False and c['arrays']['r1_bt_prompt_nu_fission_mom']['pass'] is False
    by = c['arrays']['r1_bt_prompt_nu_fission_mom']['max_rel_by_moment']
    assert 1e-10 < by[2] < 1e-8 and by[0] < 1e-14 and by[1] < 1e-14
    assert c['arrays']['r1_bt_nu_fission_mom']['pass'] is True


def test_p3_export_unchanged_by_the_opt_in_code(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, tally_set='p3')
    B3.run(kit.run, '/fake/openmc')
    B3.export(kit.run, tmp_path / 'exp', write_h5=False)
    arrays, man = B.load_export(tmp_path / 'exp')
    assert not [k for k in arrays if '_mom_' in k and 'bt_' in k and 'absorption' not in k]
    assert not {'tally_set', 'bt_moment_sum_check', 'source_points', 'final_bank'} & set(man)
    mem = read_json(kit.run / 'run_memory.json')
    assert 'source_points' not in mem and 'bt_tally_memory_estimate_bytes' not in mem


# --------------------------------------------------------- source points: run and export
def test_run_records_source_points(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    B3.run(kit.run, '/fake/openmc')
    mem = read_json(kit.run / 'run_memory.json')
    sp = mem['source_points']
    assert sp['expected'] == ['source.15.h5', 'source.20.h5'] and sp['missing'] == []
    assert sp['files_sha256'] == {n: sha_file(kit.run / n) for n in kit.files}
    assert sp['final_bank_file'] == 'source.20.h5' and sp['statepoints'] == ['statepoint.20.h5']
    assert sp['statepoint_holds_source_bank'] == {'statepoint.20.h5': False}
    assert sp['unexpected'] == []
    assert mem['bt_tally_memory_estimate_bytes'] == kit.spec['tally_memory']['bt_bytes']


def test_run_refuses_missing_and_preexisting_source_points(tmp_path, monkeypatch):
    kit = make_kit(tmp_path / 'a', monkeypatch, source_points=True, missing=('source.15.h5',))
    with pytest.raises(RuntimeError, match='source points missing'):
        B3.run(kit.run, '/fake/openmc')
    assert read_json(kit.run / 'run_memory.json')['source_points']['missing'] == ['source.15.h5']
    kit = make_kit(tmp_path / 'b', monkeypatch, source_points=True)
    (kit.run / 'source.20.h5').write_bytes(b'stale')
    with pytest.raises(FileExistsError, match='source files'):
        B3.run(kit.run, '/fake/openmc')
    assert not (kit.run / 'run_memory.json').exists()


def test_export_copies_source_points_and_names_the_last_the_final_bank(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    B3.run(kit.run, '/fake/openmc')
    out = tmp_path / 'exp'
    B3.export(kit.run, out, write_h5=False)
    man = read_json(out / 'manifest.json')
    d = out / 'source_points'
    assert sorted(p.name for p in d.iterdir()) == ['source.15.h5', 'source.20.h5']
    for n in kit.files:
        assert (d / n).read_bytes() == (kit.run / n).read_bytes()
    assert man['source_points']['files_sha256'] == {n: sha_file(kit.run / n) for n in kit.files}
    assert man['source_points']['batches'] == [15, 20]
    fb = man['final_bank']
    last = SP_BANKS[20]
    assert fb['file'] == 'source_points/source.20.h5' and fb['batch'] == 20
    assert fb['sha256'] == sha_file(kit.run / 'source.20.h5') == sha_file(out / fb['file'])
    assert fb['n_sites'] == len(last) == 5 and fb['delayed_sites'] == 1
    cov = fb['coverage']
    assert cov['n_sites'] == 5 and cov['delayed_sites'] == 1
    # the statepoint holds no bank: the delayed-site fraction comes from the final bank
    assert man['source_bank_delayed_site_fraction'] == pytest.approx(1 / 5, rel=0, abs=0)
    assert man['source_bank_delayed_site_fraction_source'] == fb['file']
    assert not list(d.glob('*.partial'))


def test_export_refuses_source_points_that_differ_from_the_run_record(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    B3.run(kit.run, '/fake/openmc')
    (kit.run / 'source.15.h5').write_bytes(b'changed after the run')
    with pytest.raises(ValueError, match='differ from the run record'):
        B3.export(kit.run, tmp_path / 'exp', write_h5=False)
    assert not (tmp_path / 'exp' / 'manifest.json').exists()


def test_export_checks_the_copy(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    B3.run(kit.run, '/fake/openmc')
    orig = shutil.copyfile

    def bad(src, dst, *a, **k):
        r = orig(src, dst, *a, **k)
        if Path(src).name.startswith('source.'):
            Path(dst).write_bytes(Path(dst).read_bytes() + b'x')
        return r
    monkeypatch.setattr(shutil, 'copyfile', bad)
    with pytest.raises(ValueError, match='copy of source'):
        B3.export(kit.run, tmp_path / 'exp', write_h5=False)
    assert not (tmp_path / 'exp' / 'manifest.json').exists()


def test_export_refuses_a_run_record_without_source_points(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    B3.run(kit.run, '/fake/openmc')
    mem = read_json(kit.run / 'run_memory.json')
    mem['source_points']['expected'] = ['source.20.h5']
    write_json(kit.run / 'run_memory.json', mem)
    with pytest.raises(ValueError, match='lacks source points'):
        B3.export(kit.run, tmp_path / 'exp', write_h5=False)


# --------------------------------------------------------- tfm_b_p3 CLI
def test_tfm_b_p3_cli_choices():
    with pytest.raises(SystemExit) as e:
        B3.main(['generate', '--deck-dir', str(DECK), '--seed', '1', '--out-dir', 'x',
                 '--tally-set', 'full'])
    assert e.value.code == 2


# ============================================================ tfm_c: pure functions
def _env(tmp, obj, name='env.json'):
    return write_json(Path(tmp) / name, obj)


@pytest.mark.parametrize('obj,cls,ok', [
    ({'python_env': {'cpu_class': {'class': 'c01'}}}, 'c01', True),
    ({'python_env': {'cpu_class': {'class': 'c02'}}, 'cpu': {'model_name': C01}}, 'c02', False),
    ({'python_env': {'cpu_class': {'class': None}}}, None, False),
    ({'cpu': {'model_name': C01}}, 'c01', True),
    ({'cpu': {'model_name': 'Intel(R) Xeon(R) Gold 5218 CPU @ 2.30GHz'}}, None, False),
    ({'python_env': {}, 'cpu': {'model_name': 'AMD EPYC 9754 128-Core Processor'}}, None, False),
    ({}, None, False)])
def test_env_class(tmp_path, obj, cls, ok):
    c = TC.env_class(_env(tmp_path, obj))
    assert c['class'] == cls and c['pass'] is ok and c['required'] == 'c01'


def test_site_record_requires_c01(tmp_path):
    here = platform.node()
    good = _env(tmp_path, {'host': here, 'python_env': {'cpu_class': {'class': 'c01'}}}, 'g.json')
    bad = _env(tmp_path, {'host': here, 'python_env': {'cpu_class': {'class': 'c02'}}}, 'b.json')
    rec = TC.site_record('necluster', 3, str(good), 'a' * 64)
    assert rec['site_label'] == 'necluster worker 3' and rec['cpu_class']['pass'] is True
    with pytest.raises(ValueError, match='class c01 only'):
        TC.site_record('necluster', 3, str(bad))
    with pytest.raises(ValueError, match='worker-index'):
        TC.site_record('necluster', None, str(good))
    other = _env(tmp_path, {'host': here + '-x', 'cpu': {'model_name': C01}}, 'o.json')
    with pytest.raises(ValueError, match='not measured on this host'):
        TC.site_record('necluster', 1, str(other))
    assert TC.site_record('tnas')['site'] == 'tnas'
    with pytest.raises(ValueError):
        TC.site_record('tnas', 1)


@pytest.mark.parametrize('prior,proj,cap,ok', [
    (0.0, 1000.0, 1000.0, True),           # equality runs (<=)
    (0.0, 1000.0, 999.999, False),
    (400.0, 600.0, 1000.0, True),
    (400.0, 600.0, 999.0, False),          # the prior wall counts
    (500.0, 600.0, 1000.0, False),
    (0.0, 600.0, 1000.0, True)])
def test_cap_gate(prior, proj, cap, ok):
    g = TC.cap_gate(cap, prior, {'projection_s': proj}, '/x', 'tnas')
    assert g['pass'] is ok and g['prior_wall_s'] == prior and g['cap_s'] == cap


def test_cap_gate_needs_a_projection():
    with pytest.raises(ValueError, match='project-from'):
        TC.cap_gate(10.0, 0.0, None, None, 'tnas')


def test_projection_s(tmp_path):
    d = tmp_path / 'eig'
    d.mkdir()
    (d / B.RUN_LOG).write_text(' Calculation Rate (inactive) = 2000.0 particles/second\n'
                               ' Calculation Rate (active)   = 500.0 particles/second\n')
    p = TC.projection_s('eigenvalue', d, {'particles': 1000, 'batches': 150, 'inactive': 50})
    assert p['projection_s'] == pytest.approx(1000 * 50 / 2000.0 + 1000 * 100 / 500.0, rel=1e-15)
    f = tmp_path / 'fs'
    f.mkdir()
    write_json(f / TC.RUN_INFO, {'histories_per_s_wall': 8100.0})
    p = TC.projection_s('fixed source', f, {'particles': 200000, 'batches': 218})
    assert p['projection_s'] == pytest.approx(200000 * 218 / 8100.0, rel=1e-15)
    write_json(f / TC.RUN_INFO, {})
    with pytest.raises(ValueError):
        TC.projection_s('fixed source', f, {'particles': 1, 'batches': 1})


# --------------------------------------------------------- replica inputs checks
REF_SETTINGS = SETTINGS_TEXT.encode()


def _replica_settings(seed, batches=None, particles=100):
    text = SETTINGS_TEXT.replace('<seed>1</seed>', f'<seed>{seed}</seed>').replace(
        '<particles>100</particles>', f'<particles>{particles}</particles>')
    if batches:
        block = ('  <source_point>\n    <batches>' + ' '.join(map(str, batches))
                 + '</batches>\n    <separate>true</separate>\n  </source_point>\n')
        text = text.replace('  <output>', block + '  <output>')
    return text.encode()


@pytest.mark.parametrize('seed,batches', [(1, None), (7, None), (7, [15, 20]), (20, [15, 20])])
def test_replica_settings_check_accepts_the_recorded_diff(seed, batches):
    c = TC.replica_settings_check(REF_SETTINGS, _replica_settings(seed, batches), seed, batches)
    assert c['pass'] is True and c['seed_lines_in_reference'] == 1


@pytest.mark.parametrize('case', ['particles', 'seed', 'batches_list', 'extra_line',
                                  'no_source_points', 'unrequested_source_points'])
def test_replica_settings_check_refuses_other_diffs(case):
    seed, batches = 7, [15, 20]
    new = _replica_settings(seed, batches)
    if case == 'particles':
        new = _replica_settings(seed, batches, particles=200)
    elif case == 'seed':
        new = _replica_settings(8, batches)
    elif case == 'batches_list':
        new = _replica_settings(seed, [10, 20])
    elif case == 'extra_line':
        new = new.replace(b'</settings>', b'  <verbosity>7</verbosity>\n</settings>')
    elif case == 'no_source_points':
        new = _replica_settings(seed)
    else:
        batches = None
    c = TC.replica_settings_check(REF_SETTINGS, new, seed, batches)
    assert c['pass'] is False


def test_replica_settings_check_needs_one_seed_line():
    ref = REF_SETTINGS.replace(b'<seed>1</seed>', b'<seed>2</seed>')
    c = TC.replica_settings_check(ref, ref.replace(b'<seed>2</seed>', b'<seed>7</seed>'), 7)
    assert c['pass'] is False and c['seed_lines_in_reference'] == 0


REF_TALLIES = (b"<?xml version='1.0' encoding='UTF-8'?>\n<tallies>\n"
               b'  <filter id="1" type="mesh">\n    <bins>1</bins>\n  </filter>\n'
               b'  <tally id="1" name="nu_mom">\n    <filters>1</filters>\n'
               b'    <scores>nu-fission</scores>\n  </tally>\n'
               b'  <tally id="31" name="bt_nu">\n    <filters>1</filters>\n'
               b'    <scores>nu-fission</scores>\n  </tally>\n</tallies>')
ADDED = (b'  <tally id="51" name="bt_mom">\n    <filters>1</filters>\n'
         b'    <scores>nu-fission</scores>\n    <estimator>collision</estimator>\n  </tally>\n'
         b'  <tally id="61" name="r1_bt_mom">\n    <filters>1</filters>\n'
         b'    <scores>nu-fission</scores>\n    <estimator>collision</estimator>\n  </tally>\n')


def _with_added(ref=REF_TALLIES, added=ADDED):
    return ref.replace(b'</tallies>', added + b'</tallies>')


def test_replica_tallies_check_accepts_the_added_tallies_only():
    assert TC.replica_tallies_check(REF_TALLIES, REF_TALLIES, [])['pass'] is True
    assert TC.replica_tallies_check(REF_TALLIES, REF_TALLIES + b'\n', [])['pass'] is False
    c = TC.replica_tallies_check(REF_TALLIES, _with_added(), [61, 51])
    assert c['pass'] is True and c['added_tally_ids'] == [51, 61]


@pytest.mark.parametrize('case', ['changed_existing', 'wrong_ids', 'missing_one', 'filter_added',
                                  'two_insertions', 'nothing_added', 'nested_insertion'])
def test_replica_tallies_check_refuses(case):
    ids = [51, 61]
    new = _with_added()
    if case == 'changed_existing':
        new = new.replace(b'<tally id="31" name="bt_nu">\n    <filters>1</filters>\n'
                          b'    <scores>nu-fission</scores>',
                          b'<tally id="31" name="bt_nu">\n    <filters>1</filters>\n'
                          b'    <scores>absorption</scores>')
    elif case == 'wrong_ids':
        ids = [51, 62]
    elif case == 'missing_one':
        ids = [51, 52, 61]
    elif case == 'filter_added':
        new = _with_added(added=ADDED + b'  <filter id="9" type="mesh">\n    <bins>1</bins>\n'
                          b'  </filter>\n')
    elif case == 'two_insertions':
        new = new.replace(b'  <tally id="1" name="nu_mom">',
                          b'  <tally id="52" name="x">\n    <filters>1</filters>\n'
                          b'    <scores>nu-fission</scores>\n  </tally>\n'
                          b'  <tally id="1" name="nu_mom">')
        ids = [51, 52, 61]
    elif case == 'nested_insertion':
        # one insertion of exactly the added <tally> elements, but inside tally 31: the rest
        # is no longer the reference in C14N
        new = REF_TALLIES.replace(b'    <scores>nu-fission</scores>\n  </tally>\n</tallies>',
                                  b'    <scores>nu-fission</scores>\n' + ADDED
                                  + b'  </tally>\n</tallies>')
        assert new != REF_TALLIES
    else:
        new = REF_TALLIES
    assert TC.replica_tallies_check(REF_TALLIES, new, ids)['pass'] is False


def test_replica_spec_allowed_exact():
    bt = ['bt_mom', 'bt_del_mom', 'r1_bt_mom']
    base = [['generated'], ['inputs_sha256', 'settings.xml'], ['settings_opt_in']]
    assert TC.replica_spec_allowed(1, 'p3', False, []) == base
    assert TC.replica_spec_allowed(7, 'p3', False, []) == base + [['settings_additions', 'seed']]
    full = TC.replica_spec_allowed(7, 'p3bt', True, bt)
    want = base + [['settings_additions', 'seed'], ['inputs_sha256', 'tallies.xml'],
                   ['tally_memory'], ['tally_set']] + [['tallies', n] for n in bt] + [
        ['score_semantics', k] for k in B3.BT_SEMANTICS] + [['source_points']]
    assert sorted(map(tuple, full)) == sorted(map(tuple, want))
    assert set(B3.BT_SEMANTICS) == {'bt_nu_fission_mom', 'bt_delayed_nu_fission_mom'}
    assert not [a for a in full if a[0] in ('meshes', 'budget', 'tallies') and len(a) == 1]


@pytest.mark.parametrize('seed', [0, 21, -1, 100])
def test_eigen_replica_generate_refuses_seeds_outside_1_20(tmp_path, seed):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='replica seeds are 1..20'):
        TC.eigen_replica_generate(tmp_path / 'no-deck', seed, tmp_path / 'no-ref', 'on', out,
                                  build_name='necluster')
    assert not out.exists()
    assert TC.main(['eigen-replica', 'generate', '--deck-dir', str(DECK), '--seed', str(seed),
                    '--reference-run-dir', str(tmp_path / 'no-ref'), '--birth-inheritance', 'on',
                    '--build', 'necluster', '--out-dir', str(out)]) == 2
    assert not out.exists()
    assert TC.REPLICA_SEEDS == tuple(range(1, 21))


def test_eigen_replica_generate_other_refusals(tmp_path):
    with pytest.raises(ValueError, match='birth-inheritance'):
        TC.eigen_replica_generate(DECK, 3, tmp_path, 'maybe', tmp_path / 'o', build_name='necluster')
    with pytest.raises(ValueError, match='tally-set'):
        TC.eigen_replica_generate(DECK, 3, tmp_path, 'on', tmp_path / 'o', build_name='necluster',
                                  tally_set='full')
    with pytest.raises(ValueError, match='--build'):
        TC.eigen_replica_generate(DECK, 3, tmp_path, 'on', tmp_path / 'o', build_name='owl')


# --------------------------------------------------------- pins and banked exports
def test_parse_pins(tmp_path):
    f = tmp_path / 'source.150.h5'
    f.write_bytes(b'bank')
    sha = sha_bytes(b'bank')
    assert TC._parse_pins([f'{f}={sha}'], 'x') == [(f.resolve(), sha)]
    for bad in (f'{f}={"0" * 64}', f'{f}={sha.upper()}', f'{f}={sha[:-1]}', str(f),
                f'{tmp_path / "nope"}={sha}', f'={sha}'):
        with pytest.raises(ValueError):
            TC._parse_pins([bad], 'x')
    assert TC._parse_pins(None, 'x') == []


def _export_dir(root: Path, seed, *, bank_bytes=None, sp_bytes=None, build=None, deck=None,
                meshes=None, phase='TFM-B P3'):
    """A source-export directory shaped as a TFM-B P3 eigenvalue export (manifest, npz,
    statepoint pinned by sha256, optionally a final_bank file)."""
    d = root / f'exp{seed}'
    d.mkdir(parents=True)
    (d / B.NPZ).write_bytes(f'npz {seed}'.encode())
    sp = root / f'sp{seed}.h5'
    sp.write_bytes(sp_bytes if sp_bytes is not None else f'statepoint {seed}'.encode())
    man = {'phase': phase, 'kind': 'eigenvalue export', 'artifact_schema_version': 1,
           'artifacts_sha256': {B.NPZ: sha_file(d / B.NPZ)}, 'budget': {'seed': seed},
           'statepoint': str(sp), 'statepoint_sha256': sha_file(sp),
           'openmc_run_binary': {'libopenmc': {'sha256': (build or NE_PINS)['libopenmc_sha256']},
                                 'commit_hash_printed': (build or NE_PINS)['commit_hash_printed']},
           'deck_sha256': 'd' * 64 if deck is None else deck['sha'],
           'deck_dir': str(DECK if deck is None else deck['dir']),
           'deck_sha256_definition': 'synthetic',
           'cross_sections': {'sha256': TC.XS_SHA256, 'path': '/x'},
           'meshes': meshes or {'R1': {'dims': [2, 2, 2], 'lower_left': [0, 0, 0],
                                       'upper_right': [1, 1, 1], 'id': 2, 'n_bins': 8}},
           'run_inputs_sha256': {'geometry.xml': REPROV_INPUTS['geometry.xml'],
                                 'materials.xml': REPROV_INPUTS['materials.xml']}}
    if bank_bytes is not None:
        (d / 'source_points').mkdir()
        (d / 'source_points' / 'source.150.h5').write_bytes(bank_bytes)
        man['final_bank'] = {'file': 'source_points/source.150.h5', 'sha256': sha_bytes(bank_bytes),
                             'batch': 150}
    write_json(d / 'manifest.json', man)
    return d


def test_source_exports_banked_takes_the_final_bank(tmp_path):
    e1 = _export_dir(tmp_path, 2, bank_bytes=b'final bank 2')
    e2 = _export_dir(tmp_path, 1, bank_bytes=b'final bank 1')
    e3 = _export_dir(tmp_path, 3)                         # no source points: the statepoint
    (tmp_path / 'sp1.h5').unlink()                        # a banked export needs no statepoint
    recs = TC._ce_source_exports_banked([e1, e2, e3])
    assert [r['seed'] for r in recs] == [1, 2, 3]
    assert recs[0]['bank']['path'] == str(e2.resolve() / 'source_points' / 'source.150.h5')
    assert recs[0]['bank']['sha256'] == sha_bytes(b'final bank 1') and recs[0]['bank']['batch'] == 150
    assert recs[0]['bank']['kind'].startswith('final bank')
    assert recs[2]['bank'] == {'kind': 'statepoint source_bank', 'path': str(tmp_path / 'sp3.h5'),
                               'sha256': sha_file(tmp_path / 'sp3.h5'), 'batch': None}


@pytest.mark.parametrize('case,match', [
    ('tampered_bank', 'differs from the sha256'), ('missing_bank', 'is missing'),
    ('same_seed', 'seeds not distinct'), ('same_bank', 'final banks not distinct'),
    ('other_build', 'build'), ('producer', 'producer'), ('npz', 'differs from its manifest'),
    ('statepoint', 'differs from the sha256')])
def test_source_exports_banked_refusals(tmp_path, case, match):
    a = _export_dir(tmp_path / 'a', 1, bank_bytes=b'bank a')
    b_kw = {'bank_bytes': b'bank b'}
    seed = 2
    if case == 'same_seed':
        seed = 1
    elif case == 'same_bank':
        b_kw = {'bank_bytes': b'bank a'}
    elif case == 'other_build':
        b_kw['build'] = dict(NE_PINS, commit_hash_printed='0' * 40)
    elif case == 'producer':
        b_kw['phase'] = 'TFM-B P2'
    elif case == 'statepoint':
        b_kw = {}
    b = _export_dir(tmp_path / 'b', seed, **b_kw)
    if case == 'tampered_bank':
        (b / 'source_points' / 'source.150.h5').write_bytes(b'bank B')
    elif case == 'missing_bank':
        (b / 'source_points' / 'source.150.h5').unlink()
    elif case == 'npz':
        (b / B.NPZ).write_bytes(b'other')
    elif case == 'statepoint':
        (tmp_path / 'b' / f'sp{seed}.h5').write_bytes(b'other')
    with pytest.raises(ValueError, match=match):
        TC._ce_source_exports_banked([a, b])


# --------------------------------------------------------- offset-report
def _decomp_ref(M_e, M_f, dims):
    """fixed_source_offset.py's expressions (latex/h-open-tfm/figures), retyped here."""
    c0e, c1e = M_e[0].sum(0), M_e[1].sum(0)
    c0f, c1f = M_f[0].sum(0), M_f[1].sum(0)
    ok = (c0e > 0) & (c0f > 0)
    Te = np.where(ok, c1e / np.where(ok, c0e, 1), 0)
    Tf = np.where(ok, c1f / np.where(ok, c0f, 1), 0)
    we, wf = c0e / c0e[ok].sum(), c0f / c0f[ok].sum()
    glob_e = (we[ok] * Te[ok]).sum()
    elem = (we[ok] * (Tf[ok] - Te[ok])).sum()
    weight = ((wf[ok] - we[ok]) * Tf[ok]).sum()
    E0e, E1e, E0f, E1f = M_e[0], M_e[1], M_f[0], M_f[1]
    okE = (E0e > 0) & (E0f > 0)
    TEe = np.where(okE, E1e / np.where(okE, E0e, 1), 0)
    TEf = np.where(okE, E1f / np.where(okE, E0f, 1), 0)
    wE = E0e / E0e[okE].sum()
    diag = np.eye(E0e.shape[0], dtype=bool) & okE
    nx, ny, nz = dims
    b = np.arange(c0e.size)
    ix, iy, iz = b % nx, (b // nx) % ny, b // (nx * ny)
    r = np.hypot(ix - (nx - 1) / 2, iy - (ny - 1) / 2)

    def by(mask):
        m = ok & mask
        return (we[m].sum(), ((we[m] * (Tf[m] - Te[m])).sum() / we[m].sum()) / glob_e)
    return {'column_mean_part_rel': elem / glob_e, 'column_weight_part_rel': weight / glob_e,
            'element_mean_part_rel': (wE[okE] * (TEf[okE] - TEe[okE])).sum() / glob_e,
            'element_mean_part_rel_diag': (wE[diag] * (TEf[diag] - TEe[diag])).sum() / glob_e,
            'element_mean_part_rel_offdiag': (wE[okE & ~diag] * (TEf[okE & ~diag]
                                                                 - TEe[okE & ~diag])).sum() / glob_e,
            'n_columns': int(ok.sum()), 'delta': (wf[ok] * Tf[ok]).sum() - glob_e,
            'r<2': by(r < 2), 'r<4': by(r < 4), 'r>=4': by(r >= 4),
            'iz': [by(iz == k) for k in range(nz)],
            'outer': (we[ok & (r >= 4)] * (Tf[ok & (r >= 4)] - Te[ok & (r >= 4)])).sum() / glob_e}


def _check_decomp(got, want):
    cd = got['column_decomposition']
    for k in ('column_mean_part_rel', 'column_weight_part_rel'):
        assert cd[k] == pytest.approx(want[k], rel=1e-12, abs=0)
    assert cd['n_columns'] == want['n_columns']
    assert cd['delta'] == pytest.approx(want['delta'], rel=1e-12)
    for k in ('element_mean_part_rel', 'element_mean_part_rel_diag',
              'element_mean_part_rel_offdiag'):
        assert got[k] == pytest.approx(want[k], rel=1e-12, abs=0)
    for k in ('r<2', 'r<4', 'r>=4'):
        assert got['by_radius'][k]['reference_weight'] == pytest.approx(want[k][0], rel=1e-12)
        assert got['by_radius'][k]['rel_time_diff'] == pytest.approx(want[k][1], rel=1e-10)
    for k, w in enumerate(want['iz']):
        assert got['by_axial_layer'][f'iz={k}']['rel_time_diff'] == pytest.approx(w[1], rel=1e-10)
    assert got['outer_ring_contribution_rel'] == pytest.approx(want['outer'], rel=1e-10)


DIMS = (9, 9, 2)
NB = DIMS[0] * DIMS[1] * DIMS[2]


def _rand_M(rng, scale=1.0, t=5.7e-5, dt=0.0):
    """(3, d, b) moments: dense positive M0, M1 = M0 x a per-element time, a few zero columns."""
    M0 = rng.uniform(0.0, 1.0, (NB, NB)) ** 4 * scale
    M0[:, :3] = 0.0
    T = t * (1 + dt + 0.2 * rng.uniform(-1, 1, (NB, NB)))
    return np.stack([M0, M0 * T, M0 * T * T * 2])


def test_offset_decomposition_matches_the_paper_script():
    rng = np.random.default_rng(11)
    M_e, M_f = _rand_M(rng)[:2], _rand_M(rng, dt=0.01)[:2]
    M_f[0][:, 5] = 0.0                                  # a column absent from the test only
    got = TC.offset_decomposition(M_e, M_f, DIMS)
    want = _decomp_ref(M_e, M_f, DIMS)
    _check_decomp(got, want)
    assert got['global_mean_time_s']['reference'] == pytest.approx(M_e[1].sum() / M_e[0].sum(),
                                                                   rel=1e-13)
    # the diagonal and off-diagonal parts add up to the element part
    assert got['element_mean_part_rel_diag'] + got['element_mean_part_rel_offdiag'] == \
        pytest.approx(got['element_mean_part_rel'], rel=1e-12)
    assert abs(got['element_mean_part_rel_diag']) < abs(got['element_mean_part_rel_offdiag'])


def test_t_stat():
    v = [0.010, 0.012, 0.008, 0.011]
    t = TC._t_stat(v)
    mean = sum(v) / 4
    sd = math.sqrt(sum((x - mean) ** 2 for x in v) / 3)
    assert t['n'] == 4 and t['mean'] == pytest.approx(mean, rel=1e-15)
    assert t['sd'] == pytest.approx(sd, rel=1e-14) and t['se'] == pytest.approx(sd / 2, rel=1e-14)
    assert t['t'] == pytest.approx(mean / (sd / 2), rel=1e-14)
    assert t['t_crit'] == 3.18 and t['significant'] is True
    for n in (3, 5):
        assert TC._t_stat(v[:3] if n == 3 else v + [0.01])['significant'] is None
    # |t| = 2.5: not significant at 3.18 (a 2.0 threshold would call it)
    m = 0.01
    s = 2 * m / 2.5
    w = [m - s * math.sqrt(3) / 2, m - s * math.sqrt(3) / 2, m + s * math.sqrt(3) / 2,
         m + s * math.sqrt(3) / 2]
    assert TC._t_stat(w)['t'] == pytest.approx(2.5, rel=1e-12)
    assert TC._t_stat(w)['significant'] is False
    assert TC._t_stat([-x for x in v])['significant'] is True      # two-sided


def test_t_stat_threshold_inclusive(monkeypatch):
    v = [0.010, 0.012, 0.008, 0.011]
    t = TC._t_stat(v)['t']
    monkeypatch.setattr(TC, 'OFFSET_T_CRIT', t)
    assert TC._t_stat(v)['significant'] is True
    monkeypatch.setattr(TC, 'OFFSET_T_CRIT', math.nextafter(t, math.inf))
    assert TC._t_stat(v)['significant'] is False


def test_mean_se():
    v = [5.0, 7.0, 6.0]
    r = TC._mean_se(v)
    assert r['mean'] == 6.0 and r['sd'] == pytest.approx(1.0, rel=1e-15)
    assert r['se'] == pytest.approx(1 / math.sqrt(3), rel=1e-15)
    assert TC._mean_se([1.0])['se'] is None


def _sig(b, n=4):
    return {'significant': b, 'n': n}


@pytest.mark.parametrize('o,m,p,word', [
    (True, True, False, 'R-B'), (True, False, True, 'R-C'), (True, True, True, 'R-D'),
    (True, False, False, 'R-D'), (False, True, True, 'R-A'), (False, None, None, 'R-A'),
    (True, None, None, None), (None, True, False, None)])
def test_offset_reading_words(o, m, p, word):
    r = TC.offset_reading(_sig(o), None if m is None else _sig(m), None if p is None else _sig(p),
                          None, None)
    assert r['word'] == word


@pytest.mark.parametrize('zq,zd,build', [(None, None, False), (2.0, 2.0, False),
                                         (2.0001, None, True), (None, 2.5, True),
                                         (1.0, 3.0, True), (3.0, 1.0, True)])
def test_offset_reading_r_a_attribution(zq, zd, build):
    r = TC.offset_reading(_sig(False), None, None, {'z': zq} if zq is not None else None,
                          {'z': zd} if zd is not None else None)
    assert r['word'] == 'R-A'
    assert r['attribution'].startswith('the build') is build


def _write_eig(d: Path, M, dims=DIMS, bt=True, rng=None):
    d.mkdir(parents=True)
    arrs = {'r1_nu_fission_mom_mean': M}
    if bt:
        # prompt-born slice t = 0: a random share of M; other types carry the rest
        f = 0.9 + 0.05 * rng.uniform(size=M.shape)
        rest = M * (1 - f)
        arrs['r1_bt_nu_fission_mom_mean'] = np.stack([M * f] + [rest / 6] * 6)
    np.savez(d / B.NPZ, **arrs)
    write_json(d / 'manifest.json', {'meshes': {'R1': {'dims': list(dims)}}})
    return d


def _write_fs(d: Path, M, glob, gstd, mesh_key='R1'):
    d.mkdir(parents=True)
    np.savez(d / TC.CE_FS_NPZ, M_mean=M, global_moments_mean=np.asarray(glob),
             global_moments_std=np.asarray(gstd))
    write_json(d / 'manifest.json', {'mesh_key': mesh_key})
    return d


def _write_eg(d: Path, M, glob):
    d.mkdir(parents=True)
    np.savez(d / TC.EG_NPZ, r1_nu_fission_mom_mean=M, global_nu_fission_mom_mean=np.asarray(glob))
    write_json(d / 'manifest.json', {'kind': 'eg control export'})
    return d


def _offset_world(tmp, *, n_groups=4, with_eg=True, fs_shift=0.01, eg_shift=0.0):
    """n_groups groups of 2 eigen replicas (different M0 totals, so the ratio of sums differs
    from the mean of the ratios), 2 fixed-source runs, 1 eg-control run; d3 and q_build."""
    rng = np.random.default_rng(5)
    groups, truth = [], []
    for j in range(n_groups):
        eig = []
        mats = []
        for r in range(2):
            M = _rand_M(rng, scale=1.0 + 3.0 * r, t=5.7e-5 * (1 + 0.004 * r))
            mats.append(M)
            eig.append(_write_eig(tmp / f'g{j}' / f'eig{r}', M, rng=rng))
        fs, fsg = [], []
        for r in range(2):
            M = _rand_M(rng, dt=fs_shift + 0.002 * j)
            g = [M[0].sum() * 1.01, M[1].sum() * (1.0 + 0.001 * r), M[2].sum()]
            fsg.append(g)
            fs.append(_write_fs(tmp / f'g{j}' / f'fs{r}', M, g, [g[0] * 1e-4, g[1] * 2e-4, 0.0]))
        eg, egg = [], []
        if with_eg:
            M = _rand_M(rng, dt=eg_shift + 0.003 * j)
            g = [M[0].sum(), M[1].sum() * (1 + 0.0005 * j), M[2].sum()]
            egg.append(g)
            eg.append(_write_eg(tmp / f'g{j}' / 'eg0', M, g))
        groups.append({'name': f'G{j + 1}', 'eig': [str(x) for x in eig],
                       'fs': [str(x) for x in fs], 'eg': [str(x) for x in eg]})
        truth.append({'mats': mats, 'fsg': fsg, 'egg': egg,
                      'fsM': [np.load(x / TC.CE_FS_NPZ)['M_mean'] for x in fs],
                      'egM': [np.load(x / TC.EG_NPZ)['r1_nu_fission_mom_mean'] for x in eg]})
    d3 = {}
    for name, (m0, s0, m1, s1) in (('d3', (1.0, 1e-4, 5.80e-5, 4e-9)),
                                   ('r701', (1.0, 2e-4, 5.78e-5, 5e-9)),
                                   ('r702', (1.0, 1e-4, 5.79e-5, 3e-9))):
        M = _rand_M(rng)
        d3[name] = (_write_fs(tmp / 'd3' / name, M, [m0, m1, 0.0], [s0, s1, 0.0]),
                    (m0, s0, m1, s1))
    q = {'new': [], 'old': []}
    for side, t in (('new', 5.70e-5), ('old', 5.74e-5)):
        for r in range(3):
            M = _rand_M(rng, t=t * (1 + 0.001 * r))
            q[side].append((_write_eig(tmp / 'q' / f'{side}{r}', M, bt=False), M))
    cfg = {'groups': groups, 'eigen_slice': 'type-blind',
           'd3': {'fs': str(d3['d3'][0]), 'reference': [str(d3['r701'][0]), str(d3['r702'][0])]},
           'q_build': {'new': [str(x[0]) for x in q['new']], 'old': [str(x[0]) for x in q['old']]},
           'label': 'synthetic'}
    return cfg, truth, d3, q


def _ratio_sigma(n1, s1, n0, s0):
    return abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2)


def test_offset_report_statistics_end_to_end(tmp_path):
    cfg, truth, d3, q = _offset_world(tmp_path / 'w')
    cp = write_json(tmp_path / 'cfg.json', cfg)
    out = tmp_path / 'rep'
    assert TC.main(['offset-report', '--config', str(cp), '--out-dir', str(out)]) == 0
    rep = read_json(out / 'offset_report.json')
    o, mm, pp = [], [], []
    for g, tr in zip(rep['groups'], truth):
        t_eig = sum(M[1].sum() for M in tr['mats']) / sum(M[0].sum() for M in tr['mats'])
        mean_of_ratios = np.mean([M[1].sum() / M[0].sum() for M in tr['mats']])
        assert abs(t_eig / mean_of_ratios - 1) > 1e-5           # the two definitions differ here
        t_fs = sum(x[1] for x in tr['fsg']) / sum(x[0] for x in tr['fsg'])
        t_eg = sum(x[1] for x in tr['egg']) / sum(x[0] for x in tr['egg'])
        assert g['T_EIG_s'] == pytest.approx(t_eig, rel=1e-13)
        assert g['T_FS_s'] == pytest.approx(t_fs, rel=1e-13)
        assert g['T_EG_s'] == pytest.approx(t_eg, rel=1e-13)
        o.append(t_fs / t_eig - 1)
        mm.append(t_fs / t_eg - 1)
        pp.append(t_eg / t_eig - 1)
        M_e = np.mean([M[:2] for M in tr['mats']], axis=0)
        M_f = np.mean([M[:2] for M in tr['fsM']], axis=0)
        M_g = np.mean([M[:2] for M in tr['egM']], axis=0)
        _check_decomp(g['decomposition']['fs_vs_eig'], _decomp_ref(M_e, M_f, DIMS))
        _check_decomp(g['decomposition']['eg_vs_eig'], _decomp_ref(M_e, M_g, DIMS))
        _check_decomp(g['decomposition']['fs_vs_eg'], _decomp_ref(M_g, M_f, DIMS))
    st = rep['statistics']
    for name, vals in (('O', o), ('M', mm), ('P', pp)):
        v = np.asarray(vals)
        mean, sd = v.mean(), v.std(ddof=1)
        assert st[name]['values'] == pytest.approx(list(v), rel=1e-12)
        assert st[name]['mean'] == pytest.approx(mean, rel=1e-12)
        assert st[name]['sd'] == pytest.approx(sd, rel=1e-10)
        assert st[name]['t'] == pytest.approx(mean / (sd / 2.0), rel=1e-10)
        assert st[name]['significant'] is bool(abs(mean / (sd / 2.0)) >= 3.18)
    # D3: reference = mean of 701 and 702, se = sqrt(se701^2 + se702^2)/2
    vals = {k: (m1 / m0, _ratio_sigma(m1, s1, m0, s0)) for k, (_, (m0, s0, m1, s1)) in d3.items()}
    ref_t = (vals['r701'][0] + vals['r702'][0]) / 2
    ref_se = math.sqrt(vals['r701'][1] ** 2 + vals['r702'][1] ** 2) / 2
    z = abs(vals['d3'][0] - ref_t) / math.sqrt(vals['d3'][1] ** 2 + ref_se ** 2)
    D3 = rep['D3']
    assert D3['reference_mean_s'] == pytest.approx(ref_t, rel=1e-14)
    assert D3['reference_se_s'] == pytest.approx(ref_se, rel=1e-12)
    assert D3['z'] == pytest.approx(z, rel=1e-10) and D3['reproduces'] is bool(z <= 2)
    assert D3['z_vs_each'] == pytest.approx(
        [abs(vals['d3'][0] - vals[k][0]) / math.hypot(vals['d3'][1], vals[k][1])
         for k in ('r701', 'r702')], rel=1e-10)
    # Q-build: per replica sum M1 / sum M0, se = sd (ddof 1) / sqrt(n)
    side = {}
    for k in ('new', 'old'):
        t = np.array([M[1].sum() / M[0].sum() for _, M in q[k]])
        side[k] = (t.mean(), t.std(ddof=1) / math.sqrt(len(t)))
    zq = abs(side['new'][0] - side['old'][0]) / math.hypot(side['new'][1], side['old'][1])
    Q = rep['Q_build']
    assert Q['new']['se'] == pytest.approx(side['new'][1], rel=1e-10)
    assert Q['z'] == pytest.approx(zq, rel=1e-10)
    assert Q['consistent'] is bool(zq <= 2) and Q['stop'] is bool(zq > 3)
    assert rep['eigen_slice'] == 'type-blind' and rep['kind'] == 'offset report'
    assert set(rep['inputs_sha256']) >= {str(Path(x).resolve()) for g in cfg['groups']
                                         for x in g['eig'] + g['fs'] + g['eg']}
    w = rep['reading']['word']
    ow, mw, pw = (st[k]['significant'] for k in ('O', 'M', 'P'))
    want = ('R-A' if not ow else 'R-B' if (mw and not pw) else 'R-C' if (pw and not mw)
            else 'R-D')
    assert w == want


def test_offset_report_prompt_born_slice(tmp_path):
    cfg, truth, _, _ = _offset_world(tmp_path / 'w', n_groups=1, with_eg=False)
    cfg = {'groups': cfg['groups']}                     # eigen_slice default: prompt-born
    out = tmp_path / 'rep'
    TC.offset_report(write_json(tmp_path / 'c.json', cfg), out)
    rep = read_json(out / 'offset_report.json')
    g = rep['groups'][0]
    pb = [np.load(Path(d) / B.NPZ)['r1_bt_nu_fission_mom_mean'][0] for d in cfg['groups'][0]['eig']]
    t = sum(a[1].sum() for a in pb) / sum(a[0].sum() for a in pb)
    assert rep['eigen_slice'] == 'prompt-born' and g['T_EIG_s'] == pytest.approx(t, rel=1e-13)
    # one group: nothing judged, no reading, no between-group spread
    assert rep['statistics']['O']['significant'] is None and rep['reading']['word'] is None
    assert rep['statistics']['M'] is None and rep['fs_between_groups'] is None
    assert 'eg_vs_eig' not in g['decomposition']


@pytest.mark.parametrize('case', ['unknown_key', 'slice', 'no_groups', 'no_fs', 'mesh_A',
                                  'd3_one_ref', 'q_missing_old', 'existing_out'])
def test_offset_report_refusals_exit_2(tmp_path, case):
    cfg, _, _, _ = _offset_world(tmp_path / 'w', n_groups=1, with_eg=False)
    out = tmp_path / 'rep'
    if case == 'unknown_key':
        cfg['extra'] = 1
    elif case == 'slice':
        cfg['eigen_slice'] = 'delayed'
    elif case == 'no_groups':
        cfg['groups'] = []
    elif case == 'no_fs':
        cfg['groups'][0]['fs'] = []
    elif case == 'mesh_A':
        d = Path(cfg['groups'][0]['fs'][0])
        write_json(d / 'manifest.json', {'mesh_key': 'A'})
    elif case == 'd3_one_ref':
        cfg['d3']['reference'] = cfg['d3']['reference'][:1]
    elif case == 'q_missing_old':
        del cfg['q_build']['old']
    else:
        out.mkdir()
        (out / 'offset_report.json').write_text('{}')
    cp = write_json(tmp_path / 'cfg.json', cfg)
    with pytest.raises((ValueError, FileExistsError)):
        TC.offset_report(cp, out)
    assert TC.main(['offset-report', '--config', str(cp), '--out-dir', str(out)]) == 2
    if case != 'existing_out':
        assert not (out / 'offset_report.json').exists()


def test_offset_report_yaml_config(tmp_path):
    cfg, _, _, _ = _offset_world(tmp_path / 'w', n_groups=1, with_eg=False)
    import yaml
    cp = tmp_path / 'cfg.yaml'
    cp.write_text(yaml.safe_dump(cfg))
    assert TC.main(['offset-report', '--config', str(cp), '--out-dir', str(tmp_path / 'r')]) == 0
    rep = read_json(tmp_path / 'r' / 'offset_report.json')
    assert rep['config']['sha256'] == sha_file(cp)


# --------------------------------------------------------- the site layer (stubbed)
@pytest.fixture
def stub_site(monkeypatch):
    """Stubs for the host-dependent steps of _site_run: the pre-run check, ldd and the site
    preflight; the flags let a test refuse each."""
    MS = TC._ms()
    flags = types.SimpleNamespace(prerun=True, preflight=True, calls=[])

    def pre(run_dir, binary, expected):
        flags.calls.append('prerun')
        return {'path': binary, 'resolved': binary}, {'pass': flags.prerun}

    def pf(wait):
        flags.calls.append('preflight')
        return {'pass': flags.preflight, 'site': 'stub'}
    monkeypatch.setattr(TC, 'prerun_check', pre)
    monkeypatch.setattr(MS, 'runtime_libraries', lambda p: {'ok': True})
    monkeypatch.setattr(MS, 'preflight', pf)
    monkeypatch.setattr(MS, 'preflight_cluster', pf)
    return flags


def _eg_dir(tmp: Path, particles=1000):
    d = tmp / 'eg'
    d.mkdir(parents=True)
    for n in TC.CE_RUN_INPUTS:
        (d / n).write_text(f'synthetic {n}\n')
    spec = {'kind': TC.KIND_EG, 'task': TC.H_TASK, 'secondary_birth_inheritance': True,
            'inputs_sha256': {n: sha_file(d / n) for n in TC.CE_RUN_INPUTS},
            'settings': {'particles': particles, 'batches': 1, 'inactive': 0},
            'expected_build': dict(NE_PINS)}
    write_json(d / TC.EG_SPEC, spec)
    prior = tmp / 'prior'
    prior.mkdir(exist_ok=True)
    (prior / B.RUN_LOG).write_text(' Calculation Rate (active)   = 100.0 particles/second\n')
    return d, prior


def _eg_cli(d, prior, *extra):
    return ['eg-control', 'run', '--run-dir', str(d), '--openmc-binary', '/fake/bin/openmc',
            '--site', 'tnas', '--preflight-wait-s', '0', *extra]


def test_eg_run_cap_gate_refuses_exit_3(tmp_path, stub_site, monkeypatch):
    d, prior = _eg_dir(tmp_path)
    ran = []
    monkeypatch.setattr(B, 'run', lambda *a, **k: ran.append(a))
    # projection 1000/100 = 10 s; prior 5 s; cap 14.9 s: refused before the preflight
    rc = TC.main(_eg_cli(d, prior, '--cap-s', '14.9', '--prior-wall-s', '5',
                         '--project-from', str(prior)))
    assert rc == 3 and not ran and 'preflight' not in stub_site.calls
    ref = list(d.glob('refused-*.json'))
    assert len(ref) == 1
    rec = read_json(ref[0])
    assert rec['refused'] == 'cap gate' and rec['cap_gate']['pass'] is False
    assert rec['cap_gate']['projection_s'] == pytest.approx(10.0, rel=1e-15)
    assert not (d / TC.EG_RUN).exists()


def test_eg_run_preflight_refuses_exit_3_and_prerun_failure_exits_2(tmp_path, stub_site,
                                                                     monkeypatch):
    d, prior = _eg_dir(tmp_path)
    ran = []
    monkeypatch.setattr(B, 'run', lambda *a, **k: ran.append(a))
    stub_site.preflight = False
    assert TC.main(_eg_cli(d, prior, '--cap-s', '15', '--prior-wall-s', '5',
                           '--project-from', str(prior))) == 3
    assert not ran and read_json(next(d.glob('refused-*.json')))['refused'] == 'preflight'
    for p in d.glob('refused-*.json'):
        p.unlink()
    stub_site.preflight, stub_site.prerun = True, False
    assert TC.main(_eg_cli(d, prior)) == 2
    assert not ran and not list(d.glob('refused-*.json'))


def test_eg_run_cluster_class_and_option_refusals(tmp_path, stub_site, monkeypatch):
    d, prior = _eg_dir(tmp_path)
    monkeypatch.setattr(B, 'run', lambda *a, **k: pytest.fail('ran'))
    env = _env(tmp_path, {'host': platform.node(), 'python_env': {'cpu_class': {'class': 'c02'}}})
    base = ['eg-control', 'run', '--run-dir', str(d), '--openmc-binary', '/fake/bin/openmc']
    assert TC.main(base + ['--site', 'necluster', '--worker-index', '12', '--env-record',
                           str(env)]) == 2
    assert 'prerun' not in stub_site.calls
    with pytest.raises(SystemExit) as e:          # --site is required on eg-control run
        TC.main(base)
    assert e.value.code == 2
    (d / 'settings.xml').write_text('changed\n')
    assert TC.main(base + ['--site', 'tnas']) == 2


def test_eg_run_of_record(tmp_path, stub_site, monkeypatch):
    d, prior = _eg_dir(tmp_path)

    def fake(run_dir, binary, xs=None):
        sp = Path(run_dir) / 'statepoint.1.h5'
        sp.write_bytes(b'sp')
        write_json(Path(run_dir) / TC.RUN_INFO, {
            'statepoints_sha256': {sp.name: sha_file(sp)}, 'wall_time_s': 2.0,
            'openmc_binary': {'sha256': NE_PINS['executable_sha256'],
                              'libopenmc': {'sha256': NE_PINS['libopenmc_sha256']},
                              'commit_hash_printed': NE_PINS['commit_hash_printed']}})
    monkeypatch.setattr(B, 'run', fake)
    monkeypatch.setattr(TC, 'statepoint_opt_in', lambda p: {'value': 1, 'dtype': 'i4', 'on': True})
    assert TC.main(_eg_cli(d, prior)) == 0
    rec = read_json(d / TC.EG_RUN)
    assert rec['of_record'] is True and rec['post_run_check']['equal'] is True
    assert rec['site'] == 'tnas' and rec['files_sha256']['statepoint.1.h5'] == sha_bytes(b'sp')


def test_fixed_source_run_site_options_need_site(tmp_path, capsys):
    d = tmp_path / 'fs'
    d.mkdir()
    base = ['fixed-source', 'run', '--run-dir', str(d), '--openmc-binary', '/fake/openmc']
    for extra in (['--worker-index', '3'], ['--env-record', 'x'], ['--cap-s', '1'],
                  ['--project-from', 'x'], ['--site-config-sha256', 'a' * 64]):
        assert TC.main(base + extra) == 2
        assert 'need --site' in capsys.readouterr().err
    assert TC.main(base + ['--site', 'tnas', '--cross-sections', '/x.xml']) == 2
    assert '$OPENMC_CROSS_SECTIONS' in capsys.readouterr().err


def _replica_gen_record(kit):
    """The generate record eigen_replica_run reads, for a synthetic run directory."""
    write_json(kit.run / TC.REPLICA_GEN, {
        'kind': TC.KIND_REPLICA_GEN, 'task': TC.H_TASK, 'seed': SEED, 'tally_set': 'p3bt',
        'birth_inheritance': 'on', 'build_name': 'necluster', 'production_settings': True,
        'source_points': kit.spec.get('source_points'), 'expected_build': dict(NE_PINS),
        'final_inputs_sha256': kit.spec['inputs_sha256']})


def test_eigen_replica_run_and_export_of_record(tmp_path, monkeypatch, stub_site):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    _replica_gen_record(kit)
    monkeypatch.setattr(TC, 'statepoint_opt_in', lambda p: {'value': 1, 'dtype': 'i4', 'on': True})
    orig = B3.export
    monkeypatch.setattr(B3, 'export', lambda r, o, *a, **k: orig(r, o, write_h5=False))
    TC.eigen_replica_run(kit.run, '/fake/bin/openmc', 'tnas', preflight_wait_s=0)
    rec = read_json(kit.run / TC.REPLICA_RUN)
    assert rec['of_record'] is True and rec['statepoints'] == ['statepoint.20.h5']
    assert rec['source_points']['missing'] == [] and rec['attribute_matches_flag'] is True
    assert rec['files_sha256']['source.20.h5'] == sha_file(kit.run / 'source.20.h5')
    assert TC.REPLICA_RUN not in rec['files_sha256']
    out = tmp_path / 'exp'
    TC.eigen_replica_export(kit.run, out)
    er = read_json(out / TC.REPLICA_EXPORT)
    man = read_json(out / 'manifest.json')
    assert er['bt_moment_sum_check']['pass'] is True and er['final_bank'] == man['final_bank']
    assert er['export']['manifest_sha256'] == sha_file(out / 'manifest.json')
    assert er['statepoint_sha256'] == rec['statepoint_sha256'] == sha_file(kit.sp_path)
    assert (out / 'source_points' / 'source.20.h5').is_file()
    # a file changed after the run: refused before any export
    (kit.run / 'run_stdout.log').write_text('changed')
    with pytest.raises(ValueError, match='differ from the run record'):
        TC.eigen_replica_export(kit.run, tmp_path / 'exp2')
    assert not (tmp_path / 'exp2').exists()


def test_eigen_replica_run_missing_source_point_is_not_of_record(tmp_path, monkeypatch,
                                                                 stub_site):
    kit = make_kit(tmp_path, monkeypatch, source_points=True, missing=('source.20.h5',))
    _replica_gen_record(kit)
    monkeypatch.setattr(TC, 'statepoint_opt_in', lambda p: {'value': 1, 'dtype': 'i4', 'on': True})
    with pytest.raises(RuntimeError, match='source points missing'):
        TC.eigen_replica_run(kit.run, '/fake/bin/openmc', 'tnas', preflight_wait_s=0)
    rec = read_json(kit.run / TC.REPLICA_RUN)
    assert rec['of_record'] is False and 'source points missing' in rec['error']
    with pytest.raises(ValueError, match='not of record'):
        TC.eigen_replica_export(kit.run, tmp_path / 'exp')


def test_eigen_replica_run_wrong_flag_is_not_of_record(tmp_path, monkeypatch, stub_site):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    _replica_gen_record(kit)
    monkeypatch.setattr(TC, 'statepoint_opt_in', lambda p: {'value': 0, 'dtype': 'i4', 'on': False})
    with pytest.raises(ValueError, match='not of record'):
        TC.eigen_replica_run(kit.run, '/fake/bin/openmc', 'tnas', preflight_wait_s=0)
    assert read_json(kit.run / TC.REPLICA_RUN)['of_record'] is False


def test_eigen_replica_run_cap_refusal_exit_3(tmp_path, monkeypatch, stub_site):
    kit = make_kit(tmp_path, monkeypatch, source_points=True)
    _replica_gen_record(kit)
    prior = tmp_path / 'prior'
    prior.mkdir()
    (prior / B.RUN_LOG).write_text(' Calculation Rate (inactive) = 1000.0 particles/second\n'
                                   ' Calculation Rate (active)   = 100.0 particles/second\n')
    # BUDGET 1000 x 20, 5 inactive: 5000/1000 + 15000/100 = 155 s
    args = ['eigen-replica', 'run', '--run-dir', str(kit.run), '--openmc-binary',
            '/fake/bin/openmc', '--site', 'tnas', '--preflight-wait-s', '0', '--cap-s', '154.9',
            '--project-from', str(prior)]
    assert TC.main(args) == 3
    rec = read_json(next(kit.run.glob('refused-*.json')))
    assert rec['cap_gate']['projection_s'] == pytest.approx(155.0, rel=1e-14)
    assert not (kit.run / TC.REPLICA_RUN).exists() and not (kit.run / 'run_memory.json').exists()


def test_eigen_replica_run_refuses_a_foreign_directory(tmp_path):
    d = tmp_path / 'r'
    d.mkdir()
    write_json(d / TC.REPLICA_GEN, {'kind': 'eigen rerun generate', 'task': TC.H_TASK})
    with pytest.raises(ValueError, match='not an eigen-replica run directory'):
        TC.eigen_replica_run(d, '/fake/openmc', 'tnas')


# ===================================================================== tier 2 =====
# openmc + h5py of the venv (no transport)
@need_openmc
def test_t1_default_generate_writes_the_reprov_inputs_and_the_base_spec(tmp_path):
    out = tmp_path / 'new'
    B3.generate(DECK, out, 1)
    assert {n: sha_file(out / n) for n in B.RUN_INPUTS} == REPROV_INPUTS
    spec = read_json(out / B.SPEC)
    assert spec['inputs_sha256'] == REPROV_INPUTS
    assert 'tally_set' not in spec and 'source_points' not in spec
    # the CLI default path too
    r = _run_tool(ROOT / 'tools' / 'tfm_b_p3.py', 'generate', '--deck-dir', DECK, '--seed', 1,
                  '--out-dir', tmp_path / 'cli')
    assert r.returncode == 0, r.stderr
    assert _drop(read_json(tmp_path / 'cli' / B.SPEC), ('generated', 'tool')) == \
        _drop(spec, ('generated', 'tool'))
    for n in B.RUN_INPUTS:
        assert (tmp_path / 'cli' / n).read_bytes() == (out / n).read_bytes()
    base = _base_tools(tmp_path / 'base')
    if base is None:
        pytest.skip(f'base commit {BASE} not in this clone')
    r = _run_tool(base / 'tfm_b_p3.py', 'generate', '--deck-dir', DECK, '--seed', 1, '--out-dir',
                  tmp_path / 'old')
    assert r.returncode == 0, r.stderr
    old = read_json(tmp_path / 'old' / B.SPEC)
    for n in B.RUN_INPUTS:
        assert (tmp_path / 'old' / n).read_bytes() == (out / n).read_bytes()
    assert _drop(old, ('generated', 'tool')) == _drop(spec, ('generated', 'tool'))


@need_openmc
def test_p3bt_source_point_generate_inputs(tmp_path):
    ref, new = tmp_path / 'ref', tmp_path / 'new'
    B3.generate(DECK, ref, 7)
    B3.generate(DECK, new, 7, tally_set='p3bt', source_points=True)
    # settings: the reference plus the four source_point lines before <output>
    a = (ref / 'settings.xml').read_text().splitlines()
    b = (new / 'settings.xml').read_text().splitlines()
    i = a.index('  <output>')
    assert b == a[:i] + ['  <source_point>',
                         '    <batches>60 70 80 90 100 110 120 130 140 150</batches>',
                         '    <separate>true</separate>', '  </source_point>'] + a[i:]
    # tallies: the reference plus the three <tally> elements, nothing else
    ta, tb = ET.parse(ref / 'tallies.xml').getroot(), ET.parse(new / 'tallies.xml').getroot()
    added = [c for c in tb if c.tag == 'tally' and int(c.get('id')) in (51, 52, 61)]
    assert [(c.get('id'), c.get('name')) for c in added] == [
        ('51', 'bt_mom'), ('52', 'bt_del_mom'), ('61', 'r1_bt_mom')]
    for c in added:
        assert c.findtext('estimator') == 'collision'
    assert [c.findtext('filters') for c in added] == ['7 1 2 4', '7 1 2 3 4', '7 11 12 4']
    for c in added:
        tb.remove(c)
    assert ET.canonicalize(ET.tostring(ta), strip_text=True) == \
        ET.canonicalize(ET.tostring(tb), strip_text=True)
    assert TC.replica_tallies_check((ref / 'tallies.xml').read_bytes(),
                                    (new / 'tallies.xml').read_bytes(), [51, 52, 61])['pass']
    s = read_json(new / B.SPEC)
    assert s['tally_set'] == 'p3bt' and s['source_points']['settings_insert']['inserted_lines'] \
        == b[i:i + 4]
    assert s['tally_memory']['bt_bytes'] == BT_BYTES_DEFAULT
    for n in ('geometry.xml', 'materials.xml'):
        assert (new / n).read_bytes() == (ref / n).read_bytes()


def _reference_run(tmp: Path) -> Path:
    """A reference run directory carrying the reprov seed-1 inputs (run_info.json) only."""
    d = tmp / 'reference_seed1'
    write_json(d / B.RUN_INFO, {'inputs_sha256': dict(REPROV_INPUTS)})
    return d


@need_openmc
def test_t1_eigen_rerun_generate_still_passes_and_writes_the_base_bytes(tmp_path):
    ref = _reference_run(tmp_path)
    out = tmp_path / 'rerun'
    TC.eigen_rerun_generate(DECK, 1, ref, 'on', None, out, build_name='necluster')
    rec = read_json(out / TC.RERUN_GEN)
    assert rec['reference_run']['inputs_sha256'] == REPROV_INPUTS
    base = _base_tools(tmp_path / 'base')
    if base is None:
        pytest.skip(f'base commit {BASE} not in this clone')
    old = tmp_path / 'old'
    code = (f'import sys; sys.path.insert(0, {str(base)!r}); import tfm_c as T; '
            f'T.eigen_rerun_generate({str(DECK)!r}, 1, {str(ref)!r}, "on", None, {str(old)!r}, '
            'build_name="necluster")')
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300,
                       env=_git_env())
    assert p.returncode == 0, p.stderr
    for n in (*B.RUN_INPUTS, B.SPEC, 'tfm_b_spec.generate.json'):
        if n.endswith('.json'):
            assert _drop(read_json(old / n), ('generated', 'tool', 'settings_opt_in')) == \
                _drop(read_json(out / n), ('generated', 'tool', 'settings_opt_in')), n
        else:
            assert (old / n).read_bytes() == (out / n).read_bytes(), n


def _replica(tmp, seed, **kw):
    ref = _reference_run(tmp)
    out = tmp / f'rep{seed}'
    TC.eigen_replica_generate(DECK, seed, ref, 'on', out, build_name='necluster', **kw)
    return out


@need_openmc
def test_eigen_replica_generate_production_settings(tmp_path):
    out = _replica(tmp_path, 7, tally_set='p3bt', source_points=True, label='x')
    rec = read_json(out / TC.REPLICA_GEN)
    assert rec['production_settings'] is True and rec['seed'] == 7
    assert all(c['pass'] for c in rec['inputs_checks'].values())
    assert rec['expected_build'] == dict(rec['expected_build'], **NE_PINS)
    assert rec['reference_run']['inputs_sha256'] == REPROV_INPUTS
    # final settings = reprov seed-1 settings, seed 7, the source_point lines, the opt-in line
    B3.generate(DECK, tmp_path / 's1', 1)
    a = (tmp_path / 's1' / 'settings.xml').read_text().splitlines()
    b = (out / 'settings.xml').read_text().splitlines()
    i, j = a.index('  <seed>1</seed>'), a.index('  <output>')
    want = (a[:i] + ['  <seed>7</seed>'] + a[i + 1:j]
            + ['  <source_point>', '    <batches>60 70 80 90 100 110 120 130 140 150</batches>',
               '    <separate>true</separate>', '  </source_point>'] + a[j:-1]
            + ['  <secondary_birth_inheritance>true</secondary_birth_inheritance>', a[-1]])
    assert b == want
    spec = read_json(out / B.SPEC)
    assert spec['inputs_sha256'] == {n: sha_file(out / n) for n in B.RUN_INPUTS}
    allowed = [tuple(x) for x in rec['spec']['allowed_prefixes']]
    for dpath in rec['spec']['diff_vs_reference_spec']:
        assert any(tuple(dpath[:len(x)]) == x for x in allowed)
    assert ['meshes'] not in rec['spec']['allowed_prefixes']
    for seed, kw, prod in ((1, {}, False), (20, {'tally_set': 'p3bt'}, False),
                           (2, {'source_points': True}, False)):
        o = _replica(tmp_path / f's{seed}', seed, **kw)
        assert read_json(o / TC.REPLICA_GEN)['production_settings'] is prod


@need_openmc
def test_eigen_replica_seed1_p3_equals_eigen_rerun(tmp_path):
    out = _replica(tmp_path, 1)
    TC.eigen_rerun_generate(DECK, 1, _reference_run(tmp_path / 'b'), 'on', None, tmp_path / 'rr',
                            build_name='necluster')
    for n in B.RUN_INPUTS:
        assert (out / n).read_bytes() == (tmp_path / 'rr' / n).read_bytes()


@need_openmc
@pytest.mark.parametrize('case,match', [
    ('particles', 'beyond the recorded diffs'), ('tally', 'beyond the recorded diffs'),
    ('spec_meshes', 'differs from the reference spec'),
    ('reference', 'stop for the owner')])
def test_eigen_replica_generate_inputs_check_refuses(tmp_path, monkeypatch, case, match):
    ref = _reference_run(tmp_path)
    out = tmp_path / 'rep'
    orig = B3.generate

    def gen(deck, o, seed, budget=None, *a, **k):
        if Path(o) == out and case == 'particles':
            budget = {'particles': 20000}
        r = orig(deck, o, seed, budget, *a, **k)
        if Path(o) == out and case == 'tally':
            p = Path(o) / 'tallies.xml'
            p.write_text(p.read_text().replace('<tally id="3" name="nu_tl">',
                                               '<tally id="3" name="nu_tl2">'))
        if Path(o) == out and case == 'spec_meshes':
            s = read_json(Path(o) / B.SPEC)
            s['meshes']['A']['note'] = 'changed'
            (Path(o) / B.SPEC).write_text(json.dumps(s))
        return r
    monkeypatch.setattr(B3, 'generate', gen)
    if case == 'reference':
        write_json(ref / B.RUN_INFO, {'inputs_sha256': dict(REPROV_INPUTS,
                                                            **{'tallies.xml': '0' * 64})})
    with pytest.raises(ValueError, match=match):
        TC.eigen_replica_generate(DECK, 7, ref, 'on', out, build_name='necluster',
                                  tally_set='p3bt', source_points=True)
    assert not (out / TC.REPLICA_GEN).exists()


# --------------------------------------------------------- fixed-source generate options
def _bank_parts(pos, delayed, start=0):
    import openmc
    return [openmc.SourceParticle(r=tuple(p), u=(0.0, 0.0, 1.0), E=1.0e6 + start + i, time=0.0,
                                  wgt=1.0, delayed_group=int(dg))
            for i, (p, dg) in enumerate(zip(pos, delayed))]


def _h5_bank(path: Path, pos, delayed, start=0):
    import openmc
    openmc.write_source_file(_bank_parts(pos, delayed, start), path)
    return path


def _fs_world(tmp: Path, *, final_banks=True):
    """Two TFM-B P3 eigenvalue exports of the tracked TRIGA deck (manifests, npz, statepoints
    holding a source bank); with final_banks each also has a final-bank file whose sites
    differ from its statepoint's."""
    spec = B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT))
    meshes = {k: spec['meshes'][k] for k in ('A', 'R1')}
    deck = {'dir': DECK, 'sha': P.deck_sha256(DECK)}
    # R1 box -26..26 x -26..26 x -40..20; A -90..90 x -90..90 x -40..40
    inside = [(0.0, 0.0, 0.0), (5.0, -3.0, 10.0), (-20.0, 20.0, -30.0), (1.0, 1.0, 1.0)]
    exps, banks = [], {}
    for seed in (1, 2):
        root = tmp / f'src{seed}'
        root.mkdir(parents=True)
        sp = _h5_bank(root / 'sp.h5', inside, [0, 0, 0, 0], start=100 * seed)
        d = _export_dir(root, seed, sp_bytes=sp.read_bytes(), deck=deck, meshes=meshes)
        if final_banks:
            fb_delayed = [0, 3, 0, 1] if seed == 1 else [0, 0, 6, 0]
            f = _h5_bank(root / 'fb.h5', inside, fb_delayed, start=1000 * seed)
            (d / 'source_points').mkdir()
            shutil.copyfile(f, d / 'source_points' / 'source.150.h5')
            man = read_json(d / 'manifest.json')
            man['final_bank'] = {'file': 'source_points/source.150.h5', 'sha256': sha_file(f),
                                 'batch': 150}
            write_json(d / 'manifest.json', man)
            banks[seed] = fb_delayed
        exps.append(d)
    return exps, banks, meshes


def _fs_gen(exps, out, **kw):
    args = dict(meshes=('A', 'R1'), particles=100, batches=3, seed=801, birth_inheritance='on',
                build_name='necluster')
    args.update(kw)
    return TC.ce_fs_generate(kw.pop('exports', None) if 'exports' in kw else None, out,
                             **{k: v for k, v in args.items() if k != 'exports'})


def _read_bank(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return f['source_bank'][()]


@need_openmc
def test_fs_generate_source_exports_take_the_final_banks(tmp_path):
    exps, banks, _ = _fs_world(tmp_path)
    for e in exps:                                    # banked exports need no statepoint
        Path(read_json(e / 'manifest.json')['statepoint']).unlink()
    out = tmp_path / 'fs'
    TC.ce_fs_generate(None, out, meshes=('A', 'R1'), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster', source_exports=exps)
    bank = _read_bank(out / 'source.h5')
    assert list(bank['delayed_group']) == banks[1] + banks[2]
    assert list(bank['E']) == [1.0e6 + 1000 + i for i in range(4)] + \
        [1.0e6 + 2000 + i for i in range(4)]
    spec = read_json(out / TC.CE_SPEC)
    assert spec['source_exports_mode'] == 'final banks'
    sel = spec['source_selection']
    assert sel['born'] is None and sel['n_sites_before_selection'] == 8
    assert [r['bank']['sha256'] for r in spec['source_exports']] == [
        sha_file(e / 'source_points' / 'source.150.h5') for e in exps]


@need_openmc
def test_fs_generate_born_prompt_keeps_delayed_group_0(tmp_path):
    exps, banks, _ = _fs_world(tmp_path)
    out = tmp_path / 'fs'
    TC.ce_fs_generate(None, out, meshes=('R1',), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster', source_exports=exps,
                      born='prompt')
    bank = _read_bank(out / 'source.h5')
    allg = banks[1] + banks[2]
    keep = [i for i, g in enumerate(allg) if g == 0]
    assert len(bank) == len(keep) == 5 and np.all(bank['delayed_group'] == 0)
    e_all = [1.0e6 + 1000 + i for i in range(4)] + [1.0e6 + 2000 + i for i in range(4)]
    assert list(bank['E']) == [e_all[i] for i in keep]
    spec = read_json(out / TC.CE_SPEC)
    sel = spec['source_selection']
    assert (sel['kept'], sel['dropped']) == (5, 3) and sel['born'] == 'prompt'
    assert sel['sites_outside_tallied_meshes'] == {'R1': 0}
    assert spec['source_file']['n_sites'] == 5 and spec['source_file']['delayed_sites'] == 0
    assert spec['source_file']['composition'].endswith('(delayed_group == 0)')


@need_openmc
def test_fs_generate_born_prompt_refusals(tmp_path):
    exps, _, _ = _fs_world(tmp_path)
    # a prompt site outside R1 (inside A) in a final bank: refused with meshes R1, not A
    root = tmp_path / 'src3'
    root.mkdir()
    deck = {'dir': DECK, 'sha': P.deck_sha256(DECK)}
    meshes = read_json(exps[0] / 'manifest.json')['meshes']
    sp = _h5_bank(root / 'sp.h5', [(0.0, 0.0, 0.0)], [0], start=300)
    d3 = _export_dir(root, 3, sp_bytes=sp.read_bytes(), deck=deck, meshes=meshes)
    fb = _h5_bank(root / 'fb.h5', [(50.0, 0.0, 0.0), (0.0, 0.0, 0.0)], [0, 0], start=3000)
    (d3 / 'source_points').mkdir()
    shutil.copyfile(fb, d3 / 'source_points' / 'source.150.h5')
    man = read_json(d3 / 'manifest.json')
    man['final_bank'] = {'file': 'source_points/source.150.h5', 'sha256': sha_file(fb),
                         'batch': 150}
    write_json(d3 / 'manifest.json', man)
    kw = dict(particles=100, batches=3, seed=801, birth_inheritance='on', build_name='necluster',
              born='prompt')
    with pytest.raises(ValueError, match='outside the tallied meshes'):
        TC.ce_fs_generate(None, tmp_path / 'o1', meshes=('R1',), source_exports=[*exps, d3], **kw)
    assert not (tmp_path / 'o1' / TC.CE_SPEC).exists()
    TC.ce_fs_generate(None, tmp_path / 'o2', meshes=('A',), source_exports=[*exps, d3], **kw)
    # a delayed site outside R1 is dropped before the rule: no refusal
    # zero prompt sites: refused
    root = tmp_path / 'src4'
    root.mkdir()
    sps = []
    for seed in (4, 5):
        r = root / str(seed)
        r.mkdir()
        sp = _h5_bank(r / 'sp.h5', [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], [2, 5], start=seed)
        sps.append(_export_dir(r, seed, sp_bytes=sp.read_bytes(), deck=deck, meshes=meshes))
    with pytest.raises(ValueError, match='keeps no site'):
        TC.ce_fs_generate(None, tmp_path / 'o3', meshes=('R1',), source_exports=sps, **kw)


def _list_source_points(export_dir: Path, files: dict) -> None:
    """Record files {name: path} as the export's own source points (manifest
    source_points.files_sha256, as tools/tfm_b_p3.py export writes it)."""
    man = read_json(export_dir / 'manifest.json')
    man['source_points'] = {'dir': 'source_points',
                            'files_sha256': {n: sha_file(f) for n, f in files.items()}}
    write_json(export_dir / 'manifest.json', man)


def _sp_world(tmp_path):
    """Two banked exports; f1 is a non-final source point of seed 1's run, f2 of seed 2's;
    f3 is listed by no export."""
    exps, _, _ = _fs_world(tmp_path)
    f1 = _h5_bank(tmp_path / 'source.060.h5', [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0)], [0, 4],
                  start=7000)
    f2 = _h5_bank(tmp_path / 'source.070.h5', [(2.0, 0.0, 0.0)], [0], start=8000)
    f3 = _h5_bank(tmp_path / 'source.080.h5', [(3.0, 0.0, 0.0)], [0], start=9000)
    for e, extra in ((exps[0], {'source.060.h5': f1}), (exps[1], {'source.070.h5': f2})):
        _list_source_points(e, dict(extra, **{'source.150.h5': e / 'source_points'
                                              / 'source.150.h5'}))
    return exps, f1, f2, f3


def _fs_sp(exps, out, pins):
    return TC.ce_fs_generate(None, out, meshes=('R1',), particles=100, batches=3, seed=801,
                             birth_inheritance='on', build_name='necluster',
                             source_exports=exps, source_points=pins)


def _owner(e, name, seed):
    return {'dir': str(Path(e).resolve()), 'manifest_sha256': sha_file(Path(e) / 'manifest.json'),
            'seed': seed, 'name': name}


@need_openmc
def test_fs_generate_source_points_pinned_union(tmp_path):
    """REV-b488f93-01: the listed files, in the given order, each one of the given exports'
    own source points (a non-final one of seed 1, one of seed 2); the owner recorded."""
    exps, f1, f2, _ = _sp_world(tmp_path)
    pins = [f'{f2}={sha_file(f2)}', f'{f1}={sha_file(f1)}']
    out = tmp_path / 'fs'
    _fs_sp(exps, out, pins)
    bank = _read_bank(out / 'source.h5')
    assert list(bank['E']) == [1.0e6 + 8000, 1.0e6 + 7000, 1.0e6 + 7001]   # the given order
    spec = read_json(out / TC.CE_SPEC)
    o2, o1 = _owner(exps[1], 'source.070.h5', 2), _owner(exps[0], 'source.060.h5', 1)
    assert spec['source_selection']['source_points'] == [
        {'file': str(f2.resolve()), 'sha256': sha_file(f2), 'export': o2},
        {'file': str(f1.resolve()), 'sha256': sha_file(f1), 'export': o1}]
    assert [b['export'] for b in spec['source_selection']['from_banks']] == [o2, o1]
    assert [r['manifest_sha256'] for r in spec['source_exports']] == [
        o1['manifest_sha256'], o2['manifest_sha256']]
    bad = [f'{f1}={sha_file(f2)}']
    with pytest.raises(ValueError, match='is not the pinned'):
        _fs_sp(exps, tmp_path / 'o2', bad)
    assert not (tmp_path / 'o2').exists()


@need_openmc
def test_fs_generate_source_points_refusals(tmp_path, capsys):
    exps, f1, f2, f3 = _sp_world(tmp_path)
    p = {f: f'{f}={sha_file(f)}' for f in (f1, f2, f3)}
    for i, (pins, exp_set, msg) in enumerate((
            ([p[f3]], exps, 'is not a source point of the given --source-exports'),
            ([p[f1], p[f3]], exps, 'is not a source point'),
            ([p[f2]], exps[:1], 'is not a source point'),        # its export not given
            ([p[f1], p[f1]], exps, 'pinned twice'))):
        out = tmp_path / f'o{i}'
        with pytest.raises(ValueError, match=msg):
            _fs_sp(exp_set, out, pins)
        assert not out.exists()
    # a copy of f1 under another name is the same file by sha256: pinned twice
    g = tmp_path / 'copy' / 'source.060.h5'
    g.parent.mkdir()
    shutil.copyfile(f1, g)
    with pytest.raises(ValueError, match='pinned twice'):
        _fs_sp(exps, tmp_path / 'o9', [p[f1], f'{g}={sha_file(g)}'])
    base = ['fixed-source', 'generate', '--out-dir', str(tmp_path / 'cli'), '--particles', '10',
            '--batches', '2', '--seed', '9', '--birth-inheritance', 'on', '--build', 'necluster',
            '--meshes', 'R1', '--source-exports', *map(str, exps), '--source-points', p[f3]]
    assert TC.main(base) == 2 and 'is not a source point' in capsys.readouterr().err
    assert not (tmp_path / 'cli').exists()
    # the final bank itself may be pinned (it is listed too)
    fb = exps[0] / 'source_points' / 'source.150.h5'
    _fs_sp(exps, tmp_path / 'ok', [f'{fb}={sha_file(fb)}'])
    sel = read_json(tmp_path / 'ok' / TC.CE_SPEC)['source_selection']
    assert sel['source_points'][0]['export'] == _owner(exps[0], 'source.150.h5', 1)


def test_source_point_owners(tmp_path):
    """Offline: the owner of each pin from the given exports' source_points.files_sha256."""
    recs = [{'dir': f'/e{s}', 'manifest_sha256': f'm{s}', 'seed': s,
             'manifest': {'source_points': {'files_sha256': files},
                          'final_bank': {'sha256': fb}}}
            for s, files, fb in ((1, {'source.060.h5': 'a' * 64, 'source.150.h5': 'b' * 64},
                                  'b' * 64),
                                 (2, {'source.150.h5': 'c' * 64}, 'c' * 64),
                                 (3, {}, None))]
    pins = [(Path('/x/c'), 'c' * 64), (Path('/x/a'), 'a' * 64)]
    got = TC._source_point_owners(recs, pins)
    assert got == [{'dir': '/e2', 'manifest_sha256': 'm2', 'seed': 2, 'name': 'source.150.h5'},
                   {'dir': '/e1', 'manifest_sha256': 'm1', 'seed': 1, 'name': 'source.060.h5'}]
    for bad, msg in (([(Path('/x/d'), 'd' * 64)], 'is not a source point'),
                     ([(Path('/x/a'), 'a' * 64), (Path('/y/a'), 'a' * 64)], 'pinned twice')):
        with pytest.raises(ValueError, match=msg):
            TC._source_point_owners(recs, bad)
    recs[2]['manifest'].pop('source_points')            # an export without source points
    assert TC._source_point_owners(recs, pins[:1])[0]['seed'] == 2


def test_source_exports_banked_statepoint_under_home(tmp_path, monkeypatch):
    """REV-b488f93-02: a scrubbed export names its statepoint under ~; the statepoint
    fallback expands it."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    e1 = _export_dir(home / 'a', 1, bank_bytes=b'bank a')
    e2 = _export_dir(home / 'b', 2)                         # no source points: the statepoint
    man = read_json(e2 / 'manifest.json')
    man['statepoint'] = '~/b/sp2.h5'
    write_json(e2 / 'manifest.json', man)
    recs = TC._ce_source_exports_banked([e1, e2])
    assert recs[1]['bank']['path'] == str(home / 'b' / 'sp2.h5')
    assert recs[1]['bank']['sha256'] == sha_file(home / 'b' / 'sp2.h5')
    (home / 'b' / 'sp2.h5').unlink()
    with pytest.raises(ValueError, match='is missing'):
        TC._ce_source_exports_banked([e1, e2])


@need_openmc
def test_fs_generate_reads_a_statepoint_bank_under_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    exps, _, _ = _fs_world(home / 'w', final_banks=False)
    monkeypatch.setenv('HOME', str(home))
    for e in exps:
        man = read_json(e / 'manifest.json')
        man['statepoint'] = '~/' + str(Path(man['statepoint']).relative_to(home))
        write_json(e / 'manifest.json', man)
    out = tmp_path / 'fs'
    TC.ce_fs_generate(None, out, meshes=('R1',), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster', source_exports=exps)
    bank = _read_bank(out / 'source.h5')
    assert list(bank['E']) == [1.0e6 + 100 + i for i in range(4)] + \
        [1.0e6 + 200 + i for i in range(4)]
    rows = read_json(out / TC.CE_SPEC)['source_selection']['from_banks']
    assert [r['bank']['kind'] for r in rows] == ['statepoint source_bank'] * 2


@need_openmc
def test_fs_generate_exports_route_with_statepoints_under_home(tmp_path, monkeypatch):
    """--exports (the default route) with statepoints named under ~: checked and read at the
    expanded path, recorded as the manifest writes it; the bytes equal those of the same
    exports named by absolute paths."""
    home = tmp_path / 'home'
    home.mkdir()
    exps, _, _ = _fs_world(home / 'w', final_banks=False)
    ref = tmp_path / 'abs'
    TC.ce_fs_generate(exps, ref, meshes=('R1',), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster')
    monkeypatch.setenv('HOME', str(home))
    named = []
    for e in exps:
        man = read_json(e / 'manifest.json')
        man['statepoint'] = '~/' + str(Path(man['statepoint']).relative_to(home))
        named.append(man['statepoint'])
        write_json(e / 'manifest.json', man)
    out = tmp_path / 'fs'
    TC.ce_fs_generate(exps, out, meshes=('R1',), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster')
    bank = _read_bank(out / 'source.h5')
    assert list(bank['E']) == [1.0e6 + 100 + i for i in range(4)] + \
        [1.0e6 + 200 + i for i in range(4)]
    for n in ('source.h5', 'settings.xml', 'tallies.xml'):
        assert (out / n).read_bytes() == (ref / n).read_bytes(), n
    spec = read_json(out / TC.CE_SPEC)
    assert [r['statepoint'] for r in spec['source_exports']] == named
    assert spec['source_file']['n_sites'] == 8
    (home / named[0][2:]).unlink()
    with pytest.raises(ValueError, match='is missing'):
        TC.ce_fs_generate(exps, tmp_path / 'fs2', meshes=('R1',), particles=100, batches=3,
                          seed=801, birth_inheritance='on', build_name='necluster')


@pytest.mark.parametrize('a,b,sa,sb', [(5.0, 4.0, 0.3, 0.4), (5.0, 4.0, 0.3, 0.2),
                                       (1.0, 1.0, 0.0, 0.0), (-2.0, 3.0, 1.0, 1.0)])
def test_two_sigma_or_none_with_a_spread(a, b, sa, sb):
    """Two or more exports: tfm_b.two_sigma_test unchanged (|d| <= 2 sigma)."""
    got = TC._two_sigma_or_none(a, b, sa, sb)
    sig = math.sqrt(sa * sa + sb * sb)
    assert got == B.two_sigma_test(a, b, sa, sb)
    assert got['difference'] == a - b and got['sigma'] == sig
    assert got['z'] == ((a - b) / sig if sig > 0 else None)
    assert got['pass'] is bool(abs(a - b) <= 2 * sig)


def test_two_sigma_or_none_one_export():
    got = TC._two_sigma_or_none(5.0, 4.0, 0.3, None)
    assert got['z'] is None and got['pass'] is None and got['sigma'] is None
    assert got['difference'] == 1.0 and got['criterion'].startswith('not tested')


def _consistency_recs(tmp, n):
    rng = np.random.default_rng(8)
    recs = []
    for s in range(n):
        d = tmp / f'e{s}'
        d.mkdir(parents=True)
        M = _rand_M(rng, t=5.7e-5 * (1 + 0.01 * s))
        np.savez(d / B.NPZ, r1_nu_fission_mom_mean=M)
        recs.append({'dir': str(d), 'M': M})
    return recs


def test_ce_consistency_one_and_two_exports(tmp_path):
    rng = np.random.default_rng(9)
    M = _rand_M(rng)
    Ms = 1e-3 * np.abs(M)
    one = TC._ce_consistency(M, Ms, _consistency_recs(tmp_path / 'one', 1), 'R1')
    for name in ('global', 'dominant_element', 'second_moment_global'):
        for k in ('vs_replica_mean_se', 'vs_lowest_seed_sd'):
            assert one[name][k]['z'] is None and one[name][k]['pass'] is None
    assert one['z'] == {'global': None, 'dominant_element': None, 'second_moment_global': None}
    recs = _consistency_recs(tmp_path / 'two', 2)
    two = TC._ce_consistency(M, Ms, recs, 'R1')
    t = [r['M'][1].sum() / r['M'][0].sum() for r in recs]
    mean, sd = (t[0] + t[1]) / 2, abs(t[0] - t[1]) / math.sqrt(2)
    v = M[1].sum() / M[0].sum()
    s = _ratio_sigma(M[1].sum(), math.sqrt(np.sum(Ms[1] ** 2)), M[0].sum(),
                     math.sqrt(np.sum(Ms[0] ** 2)))
    g = two['global']
    assert g['fixed_source'] == pytest.approx(v, rel=1e-14)
    assert g['vs_replica_mean_se']['z'] == pytest.approx(
        (v - mean) / math.hypot(s, sd / math.sqrt(2)), rel=1e-10)
    assert g['vs_lowest_seed_sd']['z'] == pytest.approx((v - t[0]) / math.hypot(s, sd), rel=1e-10)
    for k in ('vs_replica_mean_se', 'vs_lowest_seed_sd'):
        assert g[k]['pass'] is bool(abs(g[k]['difference']) <= 2 * g[k]['sigma'])


@need_openmc
def test_fs_generate_option_refusals_exit_2(tmp_path, capsys):
    exps, _, _ = _fs_world(tmp_path)
    base = ['fixed-source', 'generate', '--out-dir', str(tmp_path / 'o'), '--particles', '10',
            '--batches', '2', '--seed', '9', '--birth-inheritance', 'on', '--build', 'necluster']
    for extra, msg in (([], 'exactly one of'),
                       (['--exports', str(exps[0]), '--source-exports', str(exps[1])],
                        'exactly one of'),
                       (['--exports', *map(str, exps), '--source-points', f'x={"0" * 64}'],
                        'needs --source-exports')):
        assert TC.main(base + extra) == 2
        assert msg in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        TC.main(base + ['--source-exports', *map(str, exps), '--born', 'delayed'])
    assert e.value.code == 2
    assert not (tmp_path / 'o').exists()


@need_openmc
def test_t1_fs_generate_default_equals_the_base_tool(tmp_path):
    """The default path (--exports, no opt-in) on synthetic exports writes the base commit's
    settings.xml, tallies.xml and source.h5 bytes, and its spec keys."""
    exps, _, _ = _fs_world(tmp_path / 'w', final_banks=False)
    new = tmp_path / 'new'
    TC.ce_fs_generate(exps, new, meshes=('A', 'R1'), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster')
    spec = read_json(new / TC.CE_SPEC)
    assert not {'source_selection', 'source_exports_mode'} & set(spec)
    assert all('bank' not in r for r in spec['source_exports'])
    base = _base_tools(tmp_path / 'base')
    if base is None:
        pytest.skip(f'base commit {BASE} not in this clone')
    old = tmp_path / 'old'
    code = (f'import sys; sys.path.insert(0, {str(base)!r}); import tfm_c as T; '
            f'T.ce_fs_generate({[str(e) for e in exps]!r}, {str(old)!r}, meshes=("A", "R1"), '
            'particles=100, batches=3, seed=801, birth_inheritance="on", build_name="necluster")')
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300,
                       env=_git_env())
    assert p.returncode == 0, p.stderr
    for n in ('settings.xml', 'tallies.xml', 'source.h5', 'geometry.xml', 'materials.xml'):
        assert (old / n).read_bytes() == (new / n).read_bytes(), n
    so = read_json(old / TC.CE_SPEC)
    skip = ('generated', 'tool', 'code_snapshot', 'source_file', 'settings_opt_in')
    assert _drop(so, skip) == _drop(spec, skip)
    assert _drop(so['source_file'], ('path',)) == _drop(spec['source_file'], ('path',))


# --------------------------------------------------------- eg-control generate
@need_openmc
def test_eg_generate_one_batch_from_the_fs_source(tmp_path):
    exps, _, _ = _fs_world(tmp_path / 'w')
    fs = tmp_path / 'fs'
    TC.ce_fs_generate(None, fs, meshes=('A', 'R1'), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster', source_exports=exps,
                      born='prompt')
    out = tmp_path / 'eg'
    assert TC.main(['eg-control', 'generate', '--fs-run-dir', str(fs), '--out-dir', str(out),
                    '--particles', '5000', '--seed', '811', '--birth-inheritance', 'on',
                    '--build', 'necluster']) == 0
    assert (out / 'source.h5').read_bytes() == (fs / 'source.h5').read_bytes()
    root = ET.parse(out / 'settings.xml').getroot()
    assert root.findtext('run_mode').strip() == 'eigenvalue'
    assert root.findtext('batches') == '1' and root.findtext('inactive') == '0'
    assert root.findtext('particles') == '5000' and root.findtext('seed') == '811'
    assert root.find('ifp_n_generation') is None
    assert root.findtext('secondary_birth_inheritance') == 'true'
    src = root.findall('source')
    assert len(src) == 1 and (src[0].get('file') == 'source.h5'
                              or src[0].findtext('file') == 'source.h5')
    deck = ET.parse(DECK / 'settings.xml').getroot()
    for tag in ('temperature_method', 'temperature_tolerance'):
        assert root.findtext(tag) == deck.findtext(tag)
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (DECK / n).read_bytes()
    t = ET.parse(out / 'tallies.xml').getroot()
    tal = {c.get('id'): c for c in t if c.tag == 'tally'}
    assert set(tal) == {'1', '11', '34'}
    filt = {c.get('id'): c.get('type') for c in t if c.tag == 'filter'}
    for tid, kinds in (('1', ['meshborn', 'mesh', 'lifetimemoment']),
                       ('11', ['meshborn', 'mesh', 'lifetimemoment']),
                       ('34', ['lifetimemoment'])):
        assert [filt[f] for f in tal[tid].findtext('filters').split()] == kinds
        assert tal[tid].findtext('scores').split() == ['nu-fission', 'prompt-nu-fission']
        assert tal[tid].findtext('estimator') == 'collision'
    spec = read_json(out / TC.EG_SPEC)
    assert spec['source_file']['sha256'] == sha_file(fs / 'source.h5')
    assert spec['settings']['batches'] == 1 and spec['settings']['inactive'] == 0
    assert spec['fixed_source_run']['source_selection']['born'] == 'prompt'
    assert spec['inputs_sha256'] == {n: sha_file(out / n) for n in TC.CE_RUN_INPUTS}


@need_openmc
def test_eg_generate_refuses_a_changed_fs_source(tmp_path):
    exps, _, _ = _fs_world(tmp_path / 'w')
    fs = tmp_path / 'fs'
    TC.ce_fs_generate(None, fs, meshes=('A', 'R1'), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster', source_exports=exps)
    data = (fs / 'source.h5').read_bytes()
    (fs / 'source.h5').write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match='differs from its spec'):
        TC.eg_generate(fs, tmp_path / 'eg', 100, 811, 'on', 'necluster')
    assert not (tmp_path / 'eg').exists()
    (fs / 'source.h5').write_bytes(data)
    fs1 = tmp_path / 'fs1'
    TC.ce_fs_generate(None, fs1, meshes=('R1',), particles=100, batches=3, seed=801,
                      birth_inheritance='on', build_name='necluster', source_exports=exps)
    with pytest.raises(ValueError, match='eg-control tallies A and R1'):
        TC.eg_generate(fs1, tmp_path / 'eg1', 100, 811, 'on', 'necluster')
    for bad in ((0, 811), (100, 0)):
        with pytest.raises(ValueError):
            TC.eg_generate(fs, tmp_path / 'eg2', bad[0], bad[1], 'on', 'necluster')


# ===================================================================== tier 3 =====
def _real_root():
    cands = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_git_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / '00runs' / 'tfm_c' / '2026-10-09' / 'p7c-r1' / 'fs_seed701' / 'run'
                         / 'source.h5'):
            return c
    return None


REAL = _real_root()
R00 = None if REAL is None else REAL / '00runs'
records = pytest.mark.skipif(REAL is None, reason='00runs records (p7c-r1, reprov) not present')
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_H_P1A_FULL=1: the P7c commands on the real '
                                           'statepoints (about 30 s of hashing)')


def _need(*paths):
    if REAL is None or not all(readable(p) for p in paths):
        pytest.skip('00runs records not present or unreadable')


@records
def test_t5_offset_report_on_the_p7c_records(tmp_path):
    eig = [R00 / f'tfm_b_p3/2026-10-02/analysis_run/eig_seed{s}/export' for s in range(1, 6)]
    fs = [R00 / f'tfm_c/2026-10-09/p7c-r1/fs_seed70{s}/export_R1' for s in (1, 2)]
    _need(*eig, *fs)
    cfg = write_json(tmp_path / 'c.json', {'groups': [{'name': 'P7c', 'eig': [str(x) for x in eig],
                                                       'fs': [str(x) for x in fs]}],
                                           'eigen_slice': 'type-blind'})
    assert TC.main(['offset-report', '--config', str(cfg), '--out-dir', str(tmp_path / 'r')]) == 0
    rep = read_json(tmp_path / 'r' / 'offset_report.json')
    dec = rep['groups'][0]['decomposition']['fs_vs_eig']
    got = dict(dec['column_decomposition'], **dec)
    for k, v in T5.items():
        assert abs(got[k] / v - 1) <= 1e-12, (k, got[k], v)
    assert abs(rep['groups'][0]['T_EIG_s'] / T5_EIG_POOLED - 1) <= 1e-12
    assert rep['reading']['word'] is None and rep['statistics']['O']['n'] == 1
    out = REAL / 'latex' / 'h-open-tfm' / 'figures' / 'fixed_source_offset_out.json'
    if readable_file(out):
        ref = read_json(out)
        assert dec['column_decomposition']['n_columns'] == ref['column_decomposition']['n_columns']
        for k in ('r<2', 'r<4', 'r>=4'):
            assert abs(dec['by_radius'][k]['rel_time_diff']
                       / ref['by_radius'][k]['rel_time_diff'] - 1) <= 1e-12
        assert abs(dec['outer_ring_contribution_rel'] / ref['outer_ring_contribution_rel']
                   - 1) <= 1e-12


@records
@need_openmc
def test_t1_eigen_rerun_against_reprov_and_replica(tmp_path):
    ref = R00 / 'tfm_b_p3/2026-10-02/reprov/eig_seed1'
    _need(ref / B.RUN_INFO)
    assert read_json(ref / B.RUN_INFO)['inputs_sha256'] == REPROV_INPUTS
    TC.eigen_rerun_generate(DECK, 1, ref, 'on', None, tmp_path / 'rr', build_name='necluster')
    TC.eigen_replica_generate(DECK, 1, ref, 'on', tmp_path / 'rp', build_name='necluster')
    for n in B.RUN_INPUTS:
        assert (tmp_path / 'rr' / n).read_bytes() == (tmp_path / 'rp' / n).read_bytes()
    TC.eigen_replica_generate(DECK, 13, ref, 'on', tmp_path / 'r13', build_name='necluster',
                              tally_set='p3bt', source_points=True)
    assert read_json(tmp_path / 'r13' / TC.REPLICA_GEN)['production_settings'] is True


def _p7c_bank():
    import h5py
    with h5py.File(R00 / 'tfm_c/2026-10-09/p7c-r1/fs_seed701/run/source.h5', 'r') as f:
        return f['source_bank'][()]


@records
@need_openmc
def test_t4_born_prompt_on_the_p7c_union_bank(tmp_path):
    """Fast variant of T-4: five synthetic exports whose statepoints hold the five
    10000-site slices of the P7c union bank (seed order), meshes and deck of the reprov
    exports; --born prompt keeps 49689 and drops 311, the kept sites in order."""
    import h5py
    src_man = R00 / 'tfm_b_p3/2026-10-02/reprov/eig_seed1/export/manifest.json'
    _need(src_man)
    bank = _p7c_bank()
    assert len(bank) == 50000
    man0 = read_json(src_man)
    meshes = {k: man0['meshes'][k] for k in ('A', 'R1')}
    deck = {'dir': Path(man0['deck_dir']), 'sha': man0['deck_sha256']}
    if P.deck_sha256(deck['dir']) != deck['sha']:
        pytest.skip('the reprov deck dir changed')
    exps = []
    for s in range(5):
        root = tmp_path / f's{s + 1}'
        root.mkdir()
        sp = root / 'sp.h5'
        with h5py.File(sp, 'w') as f:
            f.create_dataset('source_bank', data=bank[10000 * s:10000 * (s + 1)])
        exps.append(_export_dir(root, s + 1, sp_bytes=sp.read_bytes(), deck=deck, meshes=meshes))
    out = tmp_path / 'fs'
    TC.ce_fs_generate(None, out, meshes=('A', 'R1'), particles=100, batches=2, seed=901,
                      birth_inheritance='on', build_name='necluster', source_exports=exps,
                      born='prompt')
    sel = read_json(out / TC.CE_SPEC)['source_selection']
    assert (sel['kept'], sel['dropped']) == (P7C_KEPT, P7C_DROPPED)
    assert sel['n_sites_before_selection'] == 50000
    assert int(np.count_nonzero(bank['delayed_group'] == 0)) == P7C_KEPT
    got = _read_bank(out / 'source.h5')
    want = bank[bank['delayed_group'] == 0]
    for fld in ('r', 'u', 'E', 'wgt', 'delayed_group', 'surf_id', 'particle'):
        assert np.array_equal(got[fld], want[fld]), fld


@records
@full
@need_openmc
def test_t1_t4_p7c_command_on_the_real_statepoints(tmp_path):
    run = R00 / 'tfm_c/2026-10-09/p7c-r1/fs_seed701/run'
    exps = [R00 / f'tfm_b_p3/2026-10-02/reprov/eig_seed{s}/export' for s in range(1, 6)]
    rec = R00 / 'tfm_c/2026-10-08/p7b2-build/build_record.json'
    _need(run / TC.CE_SPEC, rec, *exps)
    spec = read_json(run / TC.CE_SPEC)
    out = tmp_path / 'fs701'
    TC.ce_fs_generate(exps, out, meshes=('A', 'R1'), particles=200000, batches=218, seed=701,
                      label=spec['budget']['label'], birth_inheritance='on', build_record=rec)
    for n, sha in P7C701_INPUTS.items():
        assert sha_file(out / n) == sha == sha_file(run / n), n
    out2 = tmp_path / 'prompt'
    TC.ce_fs_generate(None, out2, meshes=('A', 'R1'), particles=200000, batches=218, seed=701,
                      birth_inheritance='on', build_record=rec, source_exports=exps,
                      born='prompt')
    sel = read_json(out2 / TC.CE_SPEC)['source_selection']
    assert (sel['kept'], sel['dropped']) == (P7C_KEPT, P7C_DROPPED)


# ===================================================================== tier 4 =====
smoke = pytest.mark.skipif(not (SMOKE and readable_dir(SMOKE)),
                           reason='MSRNOISE_H_P1A_SMOKE_EXPORT (the tnas smoke export) not set')


@smoke
def test_t2_t3_smoke_export():
    d = Path(SMOKE)
    man = read_json(d / 'manifest.json')
    assert man['tally_set'] == 'p3bt'
    assert all(v == 0 for v in man['statepoint_mapping_check']['max_abs_diff'].values())
    assert man['round_trip']['npz_max_abs_diff'] == 0
    with np.load(d / B.NPZ) as z:
        for stem, ref in B3.BT_SUM_REFERENCE.items():
            x, y = z[f'{stem}_mean'], z[f'{ref}_mean']
            s = x.sum(axis=0)
            for m in range(y.shape[0]):
                den = np.abs(y[m]).max()
                assert den > 0 and np.abs(s[m] - y[m]).max() / den <= RTOL, (stem, m)
    assert man['bt_moment_sum_check']['pass'] is True
    fb = man['final_bank']
    assert sha_file(d / fb['file']) == fb['sha256']
    assert fb['file'] == 'source_points/' + sorted(man['source_points']['files_sha256'])[-1]
    for n, sha in man['source_points']['files_sha256'].items():
        assert sha_file(d / 'source_points' / n) == sha


# =================================================== fix round (REV-8d05ff8-01)
# The verifier's surviving mutants V5 (fixed-source export mode dispatch), V9 (a zero
# reference order with a nonzero sum), V10 (the eg reader cross-check) and V14
# (_site_message): offline, with the readers stubbed.

def test_bt_sum_check_zero_reference_order():
    """A moment order whose reference is identically 0: a nonzero born-type sum is an
    infinite relative error (fail); an all-zero sum is 0.0 (pass)."""
    a = _sum_arrays(np.random.default_rng(4), n=3)
    a['bt_nu_fission_mom_mean'][:, 2] = 0.0
    a['nu_fission_mom_mean'] = a['bt_nu_fission_mom_mean'].sum(axis=0)
    c = B3.bt_moment_sum_check(a)
    assert c['arrays']['bt_nu_fission_mom']['max_rel_by_moment'][2] == 0.0 and c['pass'] is True
    a['bt_nu_fission_mom_mean'][3, 2, 1, 1] = 1e-30
    c = B3.bt_moment_sum_check(a)
    r = c['arrays']['bt_nu_fission_mom']
    assert r['max_rel_by_moment'][2] == math.inf and r['max_rel'] == math.inf
    assert r['pass'] is False and c['pass'] is False


def test_site_message_scrubs_the_host_for_necluster(monkeypatch):
    host = 'synthhost-q7'
    monkeypatch.setattr(platform, 'node', lambda: host)
    ns = types.SimpleNamespace(site='necluster', worker_index=3)
    text = f'tfm_c failed: ValueError: {host}: load 40 on {host}.local ({host}x untouched)'
    got = TC._site_message(text, ns)
    assert host + ':' not in got and f'on {host}.' not in got
    assert got.count('necluster worker 3') == 2 and f'{host}x untouched' in got
    assert TC._site_message(text, types.SimpleNamespace(site='necluster', worker_index=None)) \
        .count('necluster worker') == 2
    for other in (types.SimpleNamespace(site='tnas', worker_index=None),
                  types.SimpleNamespace(site=None)):
        assert TC._site_message(text, other) == text


def test_site_message_used_by_main_on_a_necluster_refusal(tmp_path, monkeypatch, capsys):
    host = 'synthhost-q8'
    monkeypatch.setattr(platform, 'node', lambda: host)
    env = _env(tmp_path, {'host': host + '-other', 'cpu': {'model_name': C01}})
    d, _ = _eg_dir(tmp_path)
    rc = TC.main(['eg-control', 'run', '--run-dir', str(d), '--openmc-binary', '/x/openmc',
                  '--site', 'necluster', '--worker-index', '4', '--env-record', str(env)])
    err = capsys.readouterr().err
    assert rc == 2 and 'not measured on this host' in err and host not in err
    # an error line that names the host (a path here) is printed with the label instead
    rc = TC.main(['eg-control', 'run', '--run-dir', str(tmp_path / host / 'eg'),
                  '--openmc-binary', '/x/openmc', '--site', 'necluster', '--worker-index', '4',
                  '--env-record', str(env)])
    err = capsys.readouterr().err
    assert rc == 2 and host not in err and 'necluster worker 4' in err
    rc = TC.main(['eg-control', 'run', '--run-dir', str(tmp_path / host / 'eg'),
                  '--openmc-binary', '/x/openmc', '--site', 'tnas'])
    assert rc == 2 and host in capsys.readouterr().err        # tnas lines are unchanged


def _fs_export_world(tmp: Path, mode):
    """A version-1 fixed-source run whose readers are stubbed: one R1 element, the CE
    tallies of ce_fs_tallies, raw means of the right flat lengths."""
    meshes = {'R1': {'dims': [1, 1, 1], 'lower_left': [-1.0, -1.0, -1.0],
                     'upper_right': [1.0, 1.0, 1.0], 'id': 2, 'n_bins': 1}}
    ea, eb = (B.time_edges(*TC.CE_TIME_EDGES[x]) for x in ('A', 'B'))
    spec = {'artifact_schema_version': 1, 'phase': TC.CE_PHASE, 'kind': 'fixed source',
            'meshes': meshes, 'time_edges': {'A': [float(x) for x in ea],
                                             'B': [float(x) for x in eb]},
            'settings': {'seed': 5, 'particles': 10, 'batches': 2},
            'tallies': TC.ce_fs_tallies(meshes, ['R1'], ea, eb),
            'source_exports': [{'dir': str(tmp / 'e1'), 'manifest_sha256': 'm1'}]}
    if mode is not None:
        spec['source_exports_mode'] = mode
    lay = TC.tally_layout(spec)['per_tally']
    raw = {}
    for name, t in spec['tallies'].items():
        n = lay[name]['n_results'] // len(t['scores'])
        raw[name] = {s: {'mean': np.full(n, 0.5), 'std': np.full(n, 0.01)} for s in t['scores']}
    meta = {'openmc_version': [0, 16, 1], 'seed': 5, 'n_particles': 10, 'n_batches': 2,
            'run_mode': 'fixed source'}
    info = {'openmc_binary': {'version': [0, 16, 1]}}
    return spec, raw, meta, info


@pytest.mark.parametrize('mode,want', [('final banks', 'banked'), (None, 'statepoint')])
def test_fs_export_dispatches_on_the_source_exports_mode(tmp_path, monkeypatch, mode, want):
    spec, raw, meta, info = _fs_export_world(tmp_path, mode)
    run = tmp_path / 'run'
    run.mkdir()
    monkeypatch.setattr(TC, '_ce_load_run', lambda d: (info, spec, run / 'statepoint.2.h5', 's'))
    monkeypatch.setattr(B, 'read_statepoint', lambda p, s: (dict(meta), raw, {}, None))
    sp = types.SimpleNamespace(runtime={'total': 1.0}, _f={'energy_mode': np.array(
        b'continuous-energy')})
    stub = types.ModuleType('openmc')
    stub.StatePoint = lambda path, autolink=True: _Ctx(sp)
    monkeypatch.setitem(sys.modules, 'openmc', stub)
    calls = []

    class Hit(Exception):
        pass

    def banked(dirs):
        calls.append(('banked', list(dirs)))
        raise Hit('banked')

    def plain(dirs):
        calls.append(('statepoint', list(dirs)))
        raise Hit('statepoint')
    monkeypatch.setattr(TC, '_ce_source_exports_banked', banked)
    monkeypatch.setattr(TC, '_ce_source_exports', plain)
    with pytest.raises(Hit):
        TC.ce_fs_export(run, 'R1', tmp_path / 'out')
    assert calls == [(want, [str(tmp_path / 'e1')])]
    calls.clear()
    with pytest.raises(Hit):                  # a relocation keeps the mode
        TC.ce_fs_export(run, 'R1', tmp_path / 'out', source_exports=[tmp_path / 'moved'])
    assert calls == [(want, [tmp_path / 'moved'])]
    assert not (tmp_path / 'out').exists()


class _Ctx:
    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        return self.obj

    def __exit__(self, *exc):
        return False


def _eg_export_world(tmp: Path):
    meshes = {k: {'dims': [1, 1, 1], 'lower_left': [-1.0, -1.0, -1.0],
                  'upper_right': [1.0, 1.0, 1.0], 'id': i, 'n_bins': 1}
              for i, k in ((1, 'A'), (2, 'R1'))}
    d = tmp / 'eg'
    d.mkdir()
    sp = d / 'statepoint.1.h5'
    sp.write_bytes(b'sp')
    spec = {'kind': TC.KIND_EG, 'task': TC.H_TASK, 'meshes': meshes,
            'tallies': TC.eg_tallies(meshes), 'settings': {'seed': 9, 'particles': 100},
            'fixed_source_run': {}, 'source_file': {}, 'expected_build': {}}
    write_json(d / TC.EG_SPEC, spec)
    write_json(d / TC.RUN_INFO, {'statepoints_sha256': {sp.name: sha_file(sp)},
                                 'openmc_binary': {'version': [0, 16, 1]},
                                 'cross_sections': {}})
    write_json(d / TC.EG_RUN, {'of_record': True, 'site': 'tnas',
                               'files_sha256': TC._run_dir_listing(d, skip=(TC.EG_RUN,))})
    raw = {}
    for name, t in spec['tallies'].items():
        # one element per mesh: every tally has 3 flat bins (the moments)
        raw[name] = {s: {'mean': np.arange(1.0, 4.0) * (2 if j else 3), 'std': None, 'n': 1}
                     for j, s in enumerate(t['scores'])}
    meta = {'seed': 9, 'n_particles': 100, 'n_batches': 1, 'run_mode': 'eigenvalue',
            'openmc_version': [0, 16, 1], 'n_realizations': 1}
    return d, raw, meta


@pytest.mark.parametrize('reader,ok', [({'nu_mom': 0.0, 'r1_mom': 0.0, 'mom_glob': 0.0}, True),
                                       ({'nu_mom': 0.0, 'r1_mom': 1e-300, 'mom_glob': 0.0}, False),
                                       ({'nu_mom': 0.0, 'r1_mom': 0.0, 'mom_glob': 0.5}, False)])
def test_eg_export_refuses_a_reader_disagreement(tmp_path, monkeypatch, reader, ok):
    d, raw, meta = _eg_export_world(tmp_path)
    monkeypatch.setattr(TC, '_eg_read', lambda p, s: (dict(meta), raw, dict(reader)))
    out = tmp_path / 'out'
    if ok:
        TC.eg_export(d, out)
        man = read_json(out / 'manifest.json')
        assert man['reader_cross_check_max_abs_diff'] == reader
        assert man['global_mean_time_s'] == 2.0          # nu-fission moments 3, 6, 9
        with np.load(out / TC.EG_NPZ) as z:
            assert 'global_nu_fission_mom_std' not in z.files
    else:
        with pytest.raises(ValueError, match='eg export checks failed'):
            TC.eg_export(d, out)
        assert not (out / 'manifest.json').exists()
