"""TASK-20261121-03 P1d: the TRIGA A1 tools of paper H (``tools/tfm_b_p3.py``,
``tools/tfm_c.py``): the budgets of the replica path (``eigen-replica generate --budget``),
``pool-exports``, the mesh-series tally sets ``ms`` and ``ms-r3blind`` with ``ms-analyze``,
``fixed-source generate --subset-sites``, the FP arm and the reading word W1-W6 of
``offset-report``, and ``mg-reference``.

Every expected value is derived here from the card (P1d items 1-6, criteria D-1..D-5, A1.2,
P2, P3m, P4, facts F18, F19) and independent numpy, never read from the code under test:

* **Budgets** (A1.2, P2): P in {1e5, 5e4, 2.5e4} x 150 batches, 50 inactive, N_a = 100 P;
  n_runs = 2e8 / N_a (seeds 1..n_runs), n_ms = 5e7 / N_a (P3m: seeds 201..200 + n_ms); the
  pilots (P2: 50 inactive + 5 active, seeds 1001.., not of record); the default budget keeps
  P1a's seeds 1-20 and admits no mesh series.
* **D-1** (defaults byte-identical, P1a's T-1 rerun at the P1d head): the default outputs of
  ``tfm_b_p3.py generate``, ``eigen-replica generate``, ``fixed-source generate``,
  ``offset-report`` and the default p3 export equal those of P1a's head (``git archive
  b488f93 tools``) except ``generated``, ``tool`` and ``code_snapshot``; P1a's own module
  ``tests/test_tfm_h_p1a.py`` is the T-1 rerun itself.
* **D-2** (pool-exports): every tally array of the pool of three synthetic runs equals the
  hand pool of the runs' npz arrays, mean = (x1 + x2 + x3)/3 and std = sqrt(s1^2 + s2^2 +
  s3^2)/3, within 1e-14 of the array's abs max; every derived array equals the export of a
  statepoint that holds the hand-pooled tallies (and the summed realizations); a pool of one
  run is the identity, bit for bit (``tobytes``).
* **D-3** (ms sums): per moment order, max |sum_t X[t, m] - Y[m]| / max |Y[m]| <= 1e-12 with
  Y the type-blind rows (every mesh) and nu_fission_mom[0], r1_nu_fission_mom[0] (A, R1); the
  spec's F18 estimate 7 n^2 x 2 x 24 B: A' 250,822,656, R2 2,529,924,096, R3 21,504,000,000.
* **D-4** (subset seed): the indices follow the recorded rule (sha256 keys), the same seed
  gives the same indices and bytes, another seed or file other indices, no index repeats.
* **D-5** (mg-reference): on ``00runs/tfm_c_mg/2026-10-12/p6b-r3/v8`` the decomposition
  max-abs values recomputed here from the stored components equal the record's within
  1e-12 relative, and the tool says so (records test, skipped when absent).
* **ms-analyze**: k, beta, Lambda per mesh by a dense eigen-solve written here from the card
  definitions (pooled grouping: states (prompt-born, delayed-born) x dest; blind: one born
  group; beta = psi-weighted delayed over total production; Lambda = psi.R1 / (k psi.R0)).
* **FP / W** (card P4): x_k = T_FP,k / T_EIG, sd_pop^2 = var(x, ddof 1) - mean(se_rel^2)
  floored at 0, z_pop = 0.00970 / sqrt(sd_pop^2 + 0.00064^2 + 0.00151^2), t_FP with 7 dof at
  |t| >= 2.365, B95 = |mean O| + 3.182 sd / 2, and the word table W1-W6.

Tiers: (1) pure tests (stub openmc/h5py serve synthetic statepoints); (2) tests that need
the venv's ``openmc`` and ``h5py`` (skipped without them, as in CI); (3) records tests on
``00runs/`` (this checkout or the main checkout of a linked one; skipped when absent). No
transport. Every git spawn runs without any ``GIT_*`` variable.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import io
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable_file
from support_tfm import FakeH5, RegularMesh

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load('_tfm_c_for_h_p1d', ROOT / 'tools' / 'tfm_c.py')   # puts ROOT/tools on sys.path
B3 = importlib.import_module('tfm_b_p3')
B = TC.B
P = TC.P
assert B3.B is B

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
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(p: Path, obj) -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True))
    return p


def read_json(p):
    return json.loads(Path(p).read_text())


def approx(x, rel=1e-12, abs=0.0):        # noqa: A002
    """pytest.approx without its default absolute tolerance of 1e-12, which would pass any
    two values below 1e-12 (the synthetic Lambda is 2e-11 s)."""
    return pytest.approx(x, rel=rel, abs=abs)


def _drop(d: dict, keys) -> dict:
    return {k: v for k, v in d.items() if k not in keys}


def _strip(x, keys):
    """x without the given keys at any depth."""
    if isinstance(x, dict):
        return {k: _strip(v, keys) for k, v in x.items() if k not in keys}
    if isinstance(x, list):
        return [_strip(v, keys) for v in x]
    return x


# ------------------------------------------------------------------ card literals
P1A_HEAD = 'b488f93'                # P1a's committed head (D-1: "P1a's T-1 rerun")
DECK = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
REPROV_INPUTS = {   # reprov/eig_seed1/run_info.json inputs_sha256 (card T-1, F7)
    'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
    'settings.xml': 'e2c3f1721ab62639e56ae51eefc2df8266fa48add5f183fbf0ea15cac5f28cb1',
    'tallies.xml': '274067e776a276144bde2dcc38deed6b49640b027de74df2fe155b0b17b3a02a'}
NE_PINS = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
           'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
           'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
NF, BT = 6, 7
# A1.2: P x 150 batches, 50 inactive; P2 pilots 50 inactive + 5 active
CARD_BUDGETS = {'default': (10000, 150, 50), 'h-1e5': (100000, 150, 50),
                'h-5e4': (50000, 150, 50), 'h-2.5e4': (25000, 150, 50),
                'h-pilot-1e5': (100000, 55, 50), 'h-pilot-2.5e4': (25000, 55, 50)}
F18 = {'A': 256, 'Ap': 864, 'R1': 1000, 'R2': 2744, 'R3': 8000}     # bins per mesh
F18_BYTES = {'Ap': 250_822_656, 'R2': 2_529_924_096, 'R3': 21_504_000_000}
MS_KEYS = ('A', 'Ap', 'R1', 'R2', 'R3')
MS_PRE = {'A': 'ms_a_', 'Ap': 'ms_ap_', 'R1': 'ms_r1_', 'R2': 'ms_r2_', 'R3': 'ms_r3_'}


# =================================================================== base commit
def _old_tools(dest: Path):
    """tools/ of P1a's head (git archive, no GIT_* variable); None when not in this clone."""
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', P1A_HEAD, 'tools'],
                           capture_output=True, timeout=60, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0 or not p.stdout:
        return None
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        t.extractall(dest, filter='data')
    return dest / 'tools'


@contextlib.contextmanager
def _old_tree_in_process(old: Path):
    """Run an in-process load of an old tree's tool, then undo what it did to the process.

    A tool of ``old`` inserts ``old`` at the front of ``sys.path`` when loaded, so without this
    a later ``import tfm_msre`` (or any tool not yet in ``sys.modules``) in the same pytest
    process would get the old tree's copy (REV-8f9911e-01). On exit ``sys.path`` is restored
    to its prior contents and every module newly imported from ``old`` leaves ``sys.modules``.
    """
    saved_path = list(sys.path)
    saved_mods = set(sys.modules)
    old_r = Path(old).resolve()

    def _from_old(mod):
        f = getattr(mod, '__file__', None)
        return bool(f) and Path(f).resolve().is_relative_to(old_r)

    try:
        yield
    finally:
        sys.path[:] = saved_path
        for name in [n for n in list(sys.modules) if n not in saved_mods]:
            if _from_old(sys.modules[name]):
                del sys.modules[name]
        importlib.invalidate_caches()


def _old_tree_leftovers(old: Path):
    """``sys.path`` entries and ``sys.modules`` entries that still point into ``old``."""
    old_r = Path(old).resolve()
    paths = [e for e in sys.path if e and Path(e).resolve().is_relative_to(old_r)]
    mods = [n for n, m in list(sys.modules.items())
            if getattr(m, '__file__', None) and Path(m.__file__).resolve().is_relative_to(old_r)]
    return paths, mods


def _py(code: str):
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True,
                          timeout=300, env=dict(_git_env(), PYTHONDONTWRITEBYTECODE='1'))


# ===================================================================== tier 1 =====
# --------------------------------------------------------- item 1: budgets, seed rule
def test_budgets_as_the_card_states():
    got = {k: (v['particles'], v['batches'], v['inactive']) for k, v in TC.H_BUDGETS.items()}
    # TASK-20261127-01 P1 adds the budget of record h-1e5-60 on purpose (h-1e5's values, seeds
    # 21-60, last in the --budget choices); tests/test_tfm_h60.py pins its seed rule and records
    assert got == dict(CARD_BUDGETS, **{'h-1e5-60': (100000, 150, 50)})
    assert list(TC.H_BUDGETS)[-1] == 'h-1e5-60'
    assert TC.H_RECORD_BUDGETS == ('h-1e5', 'h-5e4', 'h-2.5e4')
    assert TC.H_TOTAL_ACTIVE == 200_000_000 and TC.H_MS_TOTAL_ACTIVE == 50_000_000
    # P1d pinned ('necluster',); P1t3 (card TASK-20261121-03 P1t3) adds the TACC build on
    # purpose, after necluster (tests/test_tfm_h_p1t.py pins its pins and its production rule)
    assert TC.H_RECORD_BUILDS == ('necluster', 'tacc') and TC.NECLUSTER_BUILD_NAME == 'necluster'
    assert TC.H_BUDGETS['default'] == B.BUDGET_DEFAULT


def _seeds(budget, tally_set):
    p, b, i = CARD_BUDGETS[budget]
    n_act = p * (b - i)
    if budget == 'default':
        return n_act, (tuple(range(1, 21)) if tally_set in ('p3', 'p3bt') else ())
    if budget.startswith('h-pilot'):
        return n_act, tuple(range(1001, 2000))
    if tally_set in ('ms', 'ms-r3blind'):
        n = 50_000_000 // n_act
        return n_act, tuple(range(201, 201 + n))
    n = 200_000_000 // n_act
    return n_act, tuple(range(1, n + 1))


@pytest.mark.parametrize('budget', sorted(CARD_BUDGETS))
@pytest.mark.parametrize('tally_set', ['p3', 'p3bt', 'ms', 'ms-r3blind'])
def test_replica_seed_rule(budget, tally_set):
    n_act, want = _seeds(budget, tally_set)
    r = TC.replica_seed_rule(budget, tally_set)
    assert tuple(r['admits']) == want and r['n_seeds'] == len(want)
    assert r['active_histories'] == n_act
    assert r['seeds'] == ([want[0], want[-1]] if want else None)
    # the card's numbers: 20, 40, 80 runs of record; 5, 10, 20 mesh-series runs
    card = {('h-1e5', False): 20, ('h-5e4', False): 40, ('h-2.5e4', False): 80,
            ('h-1e5', True): 5, ('h-5e4', True): 10, ('h-2.5e4', True): 20}
    key = (budget, tally_set.startswith('ms'))
    if key in card:
        assert len(want) == card[key]


def test_replica_seed_rule_refuses_an_unknown_budget():
    with pytest.raises(ValueError, match='--budget'):
        TC.replica_seed_rule('h-1e6', 'p3')


@pytest.mark.parametrize('budget,tally_set,seed', [
    ('h-1e5', 'p3bt', 21), ('h-1e5', 'p3bt', 0), ('h-5e4', 'p3', 41), ('h-2.5e4', 'p3bt', 81),
    ('h-1e5', 'ms', 200), ('h-1e5', 'ms', 206), ('h-1e5', 'ms', 1), ('h-5e4', 'ms', 211),
    ('h-2.5e4', 'ms-r3blind', 221), ('h-pilot-1e5', 'p3bt', 1000),
    ('h-pilot-2.5e4', 'ms', 2000), ('h-pilot-1e5', 'p3', 1), ('h-1e5', 'p3', True),
    ('h-1e5', 'p3', 3.0)])
def test_eigen_replica_generate_refuses_seeds_outside_the_rule(tmp_path, budget, tally_set,
                                                               seed):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='admits seeds'):
        TC.eigen_replica_generate(tmp_path / 'no-deck', seed, tmp_path / 'no-ref', 'on', out,
                                  build_name='necluster', tally_set=tally_set, budget=budget)
    assert not out.exists()


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_default_budget_admits_no_mesh_series(tmp_path, tally_set):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='h budget|budget h-'):
        TC.eigen_replica_generate(tmp_path / 'no-deck', 3, tmp_path / 'no-ref', 'on', out,
                                  build_name='necluster', tally_set=tally_set)
    assert not out.exists()


@pytest.mark.parametrize('budget,tally_set,seed', [
    ('h-1e5', 'p3bt', 20), ('h-1e5', 'p3bt', 1), ('h-2.5e4', 'p3', 80), ('h-1e5', 'ms', 201),
    ('h-1e5', 'ms', 205), ('h-2.5e4', 'ms-r3blind', 220), ('h-pilot-1e5', 'p3bt', 1001),
    ('h-pilot-2.5e4', 'ms', 1999), ('default', 'p3bt', 20)])
def test_eigen_replica_generate_admits_the_rule_seeds(tmp_path, budget, tally_set, seed):
    """An admitted seed passes the seed rule: the call fails later (no reference run)."""
    with pytest.raises(Exception) as e:
        TC.eigen_replica_generate(DECK, seed, tmp_path / 'no-ref', 'on', tmp_path / 'out',
                                  build_name='necluster', tally_set=tally_set, budget=budget)
    assert 'admits seeds' not in str(e.value) and 'replica seeds are' not in str(e.value)


def test_eigen_replica_cli_budget_and_tally_set(tmp_path, capsys):
    base = ['eigen-replica', 'generate', '--deck-dir', str(DECK), '--reference-run-dir',
            str(tmp_path / 'no-ref'), '--birth-inheritance', 'on', '--build', 'necluster',
            '--out-dir', str(tmp_path / 'o')]
    assert TC.main(base + ['--seed', '206', '--budget', 'h-1e5', '--tally-set', 'ms']) == 2
    assert 'admits seeds' in capsys.readouterr().err
    assert TC.main(base + ['--seed', '3', '--tally-set', 'ms']) == 2
    for bad in (['--budget', 'h-1e6'], ['--tally-set', 'ms-full']):
        with pytest.raises(SystemExit) as e:
            TC.main(base + ['--seed', '3'] + bad)
        assert e.value.code == 2
    assert not (tmp_path / 'o').exists()


@pytest.mark.parametrize('budget,want', [('default', list(range(60, 151, 10))),
                                         ('h-1e5', list(range(60, 151, 10))),
                                         ('h-2.5e4', list(range(60, 151, 10))),
                                         ('h-pilot-1e5', [55]), ('h-pilot-2.5e4', [55])])
def test_source_point_batches_of_the_budgets(budget, want):
    b = TC.H_BUDGETS[budget]
    assert B3.source_point_batches(b) == want


# --------------------------------------------------------- settings check with a budget
REF_SET = ("<?xml version='1.0' encoding='UTF-8'?>\n<settings>\n"
           "  <run_mode>eigenvalue</run_mode>\n  <particles>10000</particles>\n"
           "  <batches>150</batches>\n  <inactive>50</inactive>\n"
           "  <ifp_n_generation>10</ifp_n_generation>\n  <seed>1</seed>\n"
           "  <output>\n    <tallies>false</tallies>\n  </output>\n</settings>")
SP_BLOCK = ('  <source_point>\n    <batches>60 70 80 90 100 110 120 130 140 150</batches>\n'
            '    <separate>true</separate>\n  </source_point>\n')


def _set(seed=1, particles=10000, batches=150, inactive=50, sp=False, text=REF_SET):
    t = (text.replace('<seed>1</seed>', f'<seed>{seed}</seed>')
         .replace('<particles>10000</particles>', f'<particles>{particles}</particles>')
         .replace('<batches>150</batches>', f'<batches>{batches}</batches>')
         .replace('<inactive>50</inactive>', f'<inactive>{inactive}</inactive>'))
    if sp:
        t = t.replace('  <output>', SP_BLOCK + '  <output>')
    return t.encode()


def test_value_line_sets_the_root_line_only():
    text = REF_SET.replace('  <output>', SP_BLOCK + '  <output>')
    new, n = TC._value_line(text, 'batches', 55)
    assert n == 1
    assert '  <batches>55</batches>\n' in new
    assert '    <batches>60 70 80 90 100 110 120 130 140 150</batches>' in new
    assert new == text.replace('  <batches>150</batches>', '  <batches>55</batches>')
    _, n = TC._value_line(text, 'nonexistent', 1)
    assert n == 0
    twice = text.replace('  <seed>1</seed>\n', '  <seed>1</seed>\n  <batches>9</batches>\n')
    got, n = TC._value_line(twice, 'batches', 55)
    assert n == 2 and got == twice           # two root lines: unchanged, counted


@pytest.mark.parametrize('budget,seed,sp', [('h-1e5', 3, False), ('h-2.5e4', 80, True),
                                            ('h-pilot-1e5', 1001, True),
                                            ('h-pilot-2.5e4', 1002, False)])
def test_replica_settings_check_accepts_a_recorded_budget(budget, seed, sp):
    b = TC.H_BUDGETS[budget]
    batches = B3.source_point_batches(b) if sp else None
    new = _set(seed, b['particles'], b['batches'], b['inactive'])
    if sp:
        blk = ('  <source_point>\n    <batches>' + ' '.join(map(str, batches))
               + '</batches>\n    <separate>true</separate>\n  </source_point>\n')
        new = new.replace(b'  <output>', blk.encode() + b'  <output>')
    c = TC.replica_settings_check(REF_SET.encode(), new, seed, batches, b)
    assert c['pass'] is True
    assert c['budget_lines']['values'] == {k: int(v) for k, v in b.items()}
    assert c['budget_lines']['lines_in_reference'] == {k: 1 for k in b}


@pytest.mark.parametrize('case', ['no_budget', 'wrong_particles', 'wrong_inactive',
                                  'extra_change', 'tag_missing_in_ref', 'seed'])
def test_replica_settings_check_refuses_other_budget_diffs(case):
    b = dict(TC.H_BUDGETS['h-5e4'])
    ref = REF_SET.encode()
    new = _set(7, b['particles'], b['batches'], b['inactive'])
    budget = b
    if case == 'no_budget':
        budget = None                       # changed <particles> without a recorded budget
    elif case == 'wrong_particles':
        new = _set(7, 50001, b['batches'], b['inactive'])
    elif case == 'wrong_inactive':
        new = _set(7, b['particles'], b['batches'], 49)
    elif case == 'extra_change':
        new = new.replace(b'<run_mode>eigenvalue', b'<run_mode>fixed source')
    elif case == 'tag_missing_in_ref':
        ref = REF_SET.replace('  <inactive>50</inactive>\n', '').encode()
        new = _set(7, b['particles'], b['batches'], 50).replace(
            b'  <inactive>50</inactive>\n', b'')
    else:
        new = _set(8, b['particles'], b['batches'], b['inactive'])
    c = TC.replica_settings_check(ref, new, 7, None, budget)
    assert c['pass'] is False
    if case == 'tag_missing_in_ref':
        assert c['budget_lines']['lines_in_reference']['inactive'] == 0


def test_replica_settings_check_default_has_no_budget_record():
    c = TC.replica_settings_check(REF_SET.encode(), _set(7), 7)
    assert c['pass'] is True and 'budget_lines' not in c
    c = TC.replica_settings_check(REF_SET.encode(), _set(7), 7, None, None)
    assert 'budget_lines' not in c


def test_replica_spec_allowed_budget_keys_and_ms():
    base = [['generated'], ['inputs_sha256', 'settings.xml'], ['settings_opt_in']]
    assert TC.replica_spec_allowed(1, 'p3', False, []) == base
    assert TC.replica_spec_allowed(1, 'p3', False, [], ()) == base
    got = TC.replica_spec_allowed(3, 'p3', False, [], ['particles'])
    assert got == base + [['settings_additions', 'seed'], ['settings_additions', 'particles']]
    names = list(B3.ms_tallies('ms'))
    ms = TC.replica_spec_allowed(201, 'ms', False, names, ['particles'])
    want = base + [['settings_additions', 'seed'], ['settings_additions', 'particles'],
                   ['inputs_sha256', 'tallies.xml'], ['tally_memory'], ['tally_set'], ['ms'],
                   ['born_meshes']]
    want += [['tallies', n] for n in B3.P3_TALLIES] + [['tallies', n] for n in names]
    want += [['meshes', 'Ap'], ['meshes', 'R2'], ['meshes', 'R3']]
    want += [['score_semantics', 'bt_absorption_mom']]
    want += [['score_semantics', k] for k in B3.MS_SEMANTICS]
    assert sorted(map(tuple, ms)) == sorted(map(tuple, want))
    assert ['meshes', 'A'] not in ms and ['meshes', 'R1'] not in ms and ['meshes'] not in ms
    assert ['settings_additions'] not in ms


# --------------------------------------------------------- item 3: the ms tally set
def _ms_table(tally_set):
    rows = {}
    for i, k in enumerate(MS_KEYS):
        if tally_set == 'ms-r3blind' and k == 'R3':
            rows['ms_nu_R3'] = (76, 'R3', ('MeshBorn', 'Mesh'), ('nu-fission',))
        else:
            rows[f'ms_bt_{k}'] = (71 + i, k, ('DelayedGroupBorn', 'MeshBorn', 'Mesh'),
                                  ('nu-fission', 'prompt-nu-fission'))
            rows[f'ms_btrow_{k}'] = (81 + i, k, ('DelayedGroupBorn', 'Mesh', 'LifetimeMoment'),
                                     ('nu-fission', 'prompt-nu-fission'))
        rows[f'ms_row_{k}'] = (91 + i, k, ('Mesh', 'LifetimeMoment'),
                               ('nu-fission', 'prompt-nu-fission'))
    return rows


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_ms_tallies_as_the_card_states(tally_set):
    got = B3.ms_tallies(tally_set)
    assert {n: r[:4] for n, r in got.items()} == _ms_table(tally_set)
    assert all(r[4] == 'collision' and r[5] == 'collision' for r in got.values())
    assert B3.MS_TALLY_SETS == ('ms', 'ms-r3blind') == TC.MS_SETS
    assert B3.TALLY_SETS == ('p3', 'p3bt')
    assert B3.ALL_TALLY_SETS == ('p3', 'p3bt', 'ms', 'ms-r3blind')
    with pytest.raises(ValueError):
        B3.ms_tallies('p3bt')


def test_ms_meshes_and_filter_ids():
    a, r1 = B.MESHES['A'], B.MESHES['R1']
    ap, r3 = B3.MS_NEW_MESHES['Ap'], B3.MS_NEW_MESHES['R3']
    assert ap[0] == 4 and ap[2] == (12, 12, 6) and ap[3] == a[3] and ap[4] == a[4]
    assert r3[0] == 5 and r3[2] == (20, 20, 20) and r3[3] == r1[3] and r3[4] == r1[4]
    assert B.MESHES['R2'][2] == (14, 14, 14) and B.MESHES['R2'][3:] == r1[3:]
    ids = B3.MS_MESH_FILTER_IDS
    assert ids['Ap'] == (31, 32) and ids['R3'] == (51, 52) and ids['R2'] == (21, 22)
    assert ids['A'] == (1, 2) and ids['R1'] == (11, 12)
    flat = [i for k in MS_KEYS for i in ids[k]]
    assert len(set(flat)) == len(flat)
    assert not set(flat) & {B3.DGB_FILTER_ID, B.DG_FILTER_ID, B.LM_FILTER_ID}
    mids = [B.MESHES[k][0] for k in ('A', 'R1', 'R2')] + [ap[0], r3[0]]
    assert sorted(mids) == [1, 2, 3, 4, 5]
    assert B3.MS_STEPS == (('A', 'Ap'), ('R1', 'R2'), ('R2', 'R3'))
    assert B3.MS_SUM_RTOL == 1e-12 and B3.MS_CONVERGED_REL == 0.0025


def _spec(seed=201, budget='h-2.5e4', **kw):
    b = TC.H_BUDGETS[budget]
    return B3.eigen_spec(DECK, seed, dict(b), **kw)


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_ms_spec_meshes_tallies_and_f18(tally_set):
    s = _spec(tally_set=tally_set)
    m = s['meshes']
    assert {k: (m[k]['id'], m[k]['dims']) for k in m} == {
        'A': (1, [8, 8, 4]), 'Ap': (4, [12, 12, 6]), 'R1': (2, [10, 10, 10]),
        'R2': (3, [14, 14, 14]), 'R3': (5, [20, 20, 20])}
    assert {k: m[k]['n_bins'] for k in m} == F18
    assert m['Ap']['lower_left'] == m['A']['lower_left']
    assert m['Ap']['upper_right'] == m['A']['upper_right']
    for k in ('R2', 'R3'):
        assert (m[k]['lower_left'], m[k]['upper_right']) == (m['R1']['lower_left'],
                                                             m['R1']['upper_right'])
    p2 = B.eigen_spec(DECK, 201, dict(TC.H_BUDGETS['h-2.5e4']), mesh_keys=('A', 'R1'))
    t = s['tallies']
    for n in p2['tallies']:                            # the P2 base, IFP included, unchanged
        assert t[n] == p2['tallies'][n], n
    assert {'ifp', 'ifp_dg', 'decay', 'nu_mom', 'del_mom', 'r1_mom'} <= set(t)
    assert not set(t) & (set(B3.P3_TALLIES) | set(B3.BT_TALLIES))
    table = _ms_table(tally_set)
    assert set(t) == set(p2['tallies']) | set(table)
    fid = {'A': (1, 2), 'Ap': (31, 32), 'R1': (11, 12), 'R2': (21, 22), 'R3': (51, 52)}
    for n, (tid, mk, kinds, scores) in table.items():
        assert t[n]['id'] == tid and t[n]['scores'] == list(scores)
        assert t[n]['estimator_xml'] == 'collision' == t[n]['estimator_expected']
        assert [f['type'] for f in t[n]['filters']] == list(kinds)
        for f in t[n]['filters']:
            if f['type'] == 'DelayedGroupBorn':
                assert f['bins'] == list(range(7)) and f['id'] == 7
            elif f['type'] == 'MeshBorn':
                assert (f['id'], f['mesh'], f['n_bins']) == (fid[mk][0], mk, F18[mk])
            elif f['type'] == 'Mesh':
                assert (f['id'], f['mesh'], f['n_bins']) == (fid[mk][1], mk, F18[mk])
            else:
                assert f['type'] == 'LifetimeMoment' and f['order'] == 2
    assert s['tally_set'] == tally_set and s['born_meshes'] == []
    assert s['settings_additions']['ifp_n_generation'] == 10
    assert s['settings_additions']['particles'] == 25000
    assert s['ms']['tally_set'] == tally_set and s['ms']['meshes'] == list(MS_KEYS)
    assert s['ms']['array_prefix'] == MS_PRE
    assert (s['ms']['r3blind'] is None) == (tally_set == 'ms')
    tm = s['tally_memory']
    f18 = tm['f18_type_resolved_m0']
    keys = MS_KEYS if tally_set == 'ms' else ('A', 'Ap', 'R1', 'R2')
    assert set(f18) == set(keys)
    for k in keys:
        want = 7 * F18[k] ** 2 * 2 * 24
        assert f18[k]['n_bins'] == F18[k] and f18[k]['formula_bytes'] == want
        assert f18[k]['bytes'] == want
        if k in F18_BYTES:
            assert want == F18_BYTES[k]
    # F18 as rounded in the card: A' 2.5e8, R2 2.53e9, R3 2.15e10
    assert round(f18['Ap']['bytes'], -7) == 2.5e8 and round(f18['R2']['bytes'], -7) == 2.53e9
    if tally_set == 'ms':
        assert round(f18['R3']['bytes'], -8) == 2.15e10
    per = tm['per_tally']
    nms = sum(per[n]['n_results'] for n in table)
    assert tm['ms_n_results'] == nms and tm['ms_bytes'] == nms * 24
    assert sorted(tm['ms_tallies']) == sorted(table)
    for n, (tid, mk, kinds, scores) in table.items():
        cnt = {'DelayedGroupBorn': 7, 'MeshBorn': F18[mk], 'Mesh': F18[mk], 'LifetimeMoment': 3}
        assert per[n]['n_results'] == int(np.prod([cnt[x] for x in kinds])) * len(scores)


def test_default_and_p3bt_specs_carry_no_ms_keys():
    for ts in ('p3', 'p3bt'):
        s = B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT), tally_set=ts)
        assert 'ms' not in s and set(s['meshes']) == {'A', 'R1'}
        assert not set(s['tallies']) & set(B3.MS_ALL_TALLIES)
        tm = s['tally_memory']
        assert not {'ms_n_results', 'ms_bytes', 'ms_tallies', 'f18_type_resolved_m0',
                    'f18_formula', 'export_peak_estimate'} & set(tm)
        assert s['born_meshes'] == ['A', 'R1']
    assert 'tally_set' not in B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT))


def test_ms_refuses_born_meshes_and_unknown_sets():
    with pytest.raises(ValueError, match='born-meshes'):
        _spec(tally_set='ms', born_meshes=('A',))
    with pytest.raises(ValueError, match='tally set'):
        _spec(tally_set='ms-full')


def test_tfm_b_p3_cli_choices_and_subcommands():
    assert B3.main(['generate', '--deck-dir', str(DECK), '--seed', '1', '--out-dir',
                    '/nonexistent/x', '--tally-set', 'ms', '--born-meshes', 'A']) == 2
    with pytest.raises(SystemExit) as e:
        B3.main(['generate', '--deck-dir', str(DECK), '--seed', '1', '--out-dir', 'x',
                 '--tally-set', 'ms-full'])
    assert e.value.code == 2
    for sub in (['pool-exports', '--out', 'x'], ['ms-analyze', '--out-dir', 'x']):
        with pytest.raises(SystemExit) as e:
            B3.main(sub)                                  # --runs / --exports required
        assert e.value.code == 2


# --------------------------------------------------------- D-3: ms_moment_sum_check
def _ms_sum_arrays(rng, n=4, scale=(1.0, 3e-5, 2e-9), keys=MS_KEYS, blind_r3=False):
    out = {}
    for k in keys:
        p = MS_PRE[k]
        for sc in ('nu_fission', 'prompt_nu_fission'):
            x = rng.uniform(0.5, 1.5, size=(BT, 3, n)) * np.array(scale)[None, :, None]
            out[f'{p}bt_{sc}_rowmom_mean'] = x
            out[f'{p}{sc}_rowmom_mean'] = x.sum(axis=0)
            m0 = rng.uniform(0.5, 1.5, size=(BT, n, n))
            out[f'{p}bt_{sc}_mean'] = m0
            if k == 'A':
                out[f'{sc}_mom_mean'] = np.stack([m0.sum(axis=0), 3e-5 * m0.sum(axis=0)])
            if k == 'R1':
                out[f'r1_{sc}_mom_mean'] = np.stack([m0.sum(axis=0), 3e-5 * m0.sum(axis=0)])
    return out


def test_ms_sum_check_passes_consistent_arrays_and_names_its_references():
    rng = np.random.default_rng(3)
    a = _ms_sum_arrays(rng)
    c = B3.ms_moment_sum_check(a, {})
    assert c['pass'] is True and c['rtol'] == 1e-12 and c['max_rel'] <= 1e-14
    want = {f'{MS_PRE[k]}bt_{sc}_rowmom': f'{MS_PRE[k]}{sc}_rowmom'
            for k in MS_KEYS for sc in ('nu_fission', 'prompt_nu_fission')}
    want.update({f'ms_a_bt_{sc}': f'{sc}_mom[0]' for sc in ('nu_fission', 'prompt_nu_fission')})
    want.update({f'ms_r1_bt_{sc}': f'r1_{sc}_mom[0]'
                 for sc in ('nu_fission', 'prompt_nu_fission')})
    assert {n: v['reference'] for n, v in c['arrays'].items()} == want
    for n, v in c['arrays'].items():
        assert len(v['max_rel_by_moment']) == (3 if n.endswith('rowmom') else 1)


@pytest.mark.parametrize('m,rel,ok', [(2, 1e-6, False), (2, 5e-11, False), (2, 1e-14, True),
                                      (0, 5e-11, False), (1, 2e-12, False)])
def test_ms_sum_check_per_moment_denominator_and_tolerance(m, rel, ok):
    """An error rel x max|Y[m]| at one element of moment m: judged against that order's max
    (moment orders differ by 1e-9 here), at 1e-12."""
    rng = np.random.default_rng(4)
    a = _ms_sum_arrays(rng)
    y = a['ms_r2_prompt_nu_fission_rowmom_mean']
    a['ms_r2_bt_prompt_nu_fission_rowmom_mean'][3, m, 1] += rel * np.abs(y[m]).max()
    c = B3.ms_moment_sum_check(a, {})
    v = c['arrays']['ms_r2_bt_prompt_nu_fission_rowmom']
    assert v['pass'] is ok and c['pass'] is ok
    assert v['max_rel_by_moment'][m] == approx(rel, rel=1e-3)
    assert c['arrays']['ms_r2_bt_nu_fission_rowmom']['pass'] is True


def test_ms_sum_check_matrix_against_the_moment_zero_tally():
    rng = np.random.default_rng(5)
    a = _ms_sum_arrays(rng)
    a['ms_r1_bt_nu_fission_mean'][6, 2, 3] += 1e-10 * a['r1_nu_fission_mom_mean'][0].max()
    c = B3.ms_moment_sum_check(a, {})
    assert c['arrays']['ms_r1_bt_nu_fission']['pass'] is False and c['pass'] is False
    # the moment-1 order of the reference plays no part
    b = _ms_sum_arrays(np.random.default_rng(5))
    b['r1_nu_fission_mom_mean'][1] *= 7.0
    assert B3.ms_moment_sum_check(b, {})['pass'] is True


def test_ms_sum_check_sums_the_born_type_axis_and_uses_the_rows():
    rng = np.random.default_rng(6)
    a = _ms_sum_arrays(rng, n=BT)          # dest count = born types: an axis trap
    # births outside the mesh: the rows exceed the matrix row sums; still a pass
    for k in MS_KEYS:
        a[f'{MS_PRE[k]}bt_nu_fission_rowmom_mean'][:, 0] *= 1.01
        a[f'{MS_PRE[k]}nu_fission_rowmom_mean'] = a[
            f'{MS_PRE[k]}bt_nu_fission_rowmom_mean'].sum(axis=0)
    c = B3.ms_moment_sum_check(a, {})
    assert c['pass'] is True
    out = c['births_outside_mesh_reported']['ms_ap_nu_fission']
    row0 = a['ms_ap_bt_nu_fission_rowmom_mean'][:, 0].sum(axis=0)
    m0 = a['ms_ap_bt_nu_fission_mean'].sum(axis=(0, 2))
    assert out['row_minus_matrix_share'] == approx((row0.sum() - m0.sum()) / row0.sum(),
                                                          rel=1e-12)
    bad = dict(a, ms_a_bt_nu_fission_rowmom_mean=a['ms_a_bt_nu_fission_rowmom_mean'][:, :, :3])
    with pytest.raises(ValueError, match='shape'):
        B3.ms_moment_sum_check(bad, {})


def test_ms_sum_check_without_arrays_does_not_pass():
    c = B3.ms_moment_sum_check({}, {})
    assert c['pass'] is False and c['arrays'] == {} and c['max_rel'] is None
    # r3blind: R3 has no born-type rows and is skipped; the rest is judged
    rng = np.random.default_rng(7)
    a = _ms_sum_arrays(rng, keys=('A', 'Ap', 'R1', 'R2'))
    c = B3.ms_moment_sum_check(a, {})
    assert c['pass'] is True and not [n for n in c['arrays'] if n.startswith('ms_r3_')]


# --------------------------------------------------------- tally XML check of the ms set
def _xml(elements):
    return ("<?xml version='1.0' encoding='UTF-8'?>\n<tallies>\n" + ''.join(elements)
            + '</tallies>').encode()


def _mesh_el(i):
    return f'  <mesh id="{i}" name="m{i}">\n    <dimension>2 2 2</dimension>\n  </mesh>\n'


def _filter_el(i):
    return f'  <filter id="{i}" type="mesh">\n    <bins>1</bins>\n  </filter>\n'


def _tally_el(i, name):
    return (f'  <tally id="{i}" name="{name}">\n    <filters>2</filters>\n'
            f'    <scores>nu-fission</scores>\n  </tally>\n')


def _ms_xml_pair(tally_set='ms'):
    spec = _spec(tally_set=tally_set)
    common = [_mesh_el(1), _mesh_el(2), _filter_el(1), _filter_el(2), _filter_el(11),
              _tally_el(1, 'nu_mom'), _tally_el(6, 'ifp')]
    p3 = [_tally_el(r[0], n) for n, r in B3.P3_TALLIES.items()]
    new_m = [_mesh_el(i) for i in (3, 4, 5)]
    new_f = [_filter_el(i) for i in (21, 22, 31, 32, 51, 52)]
    ms = [_tally_el(spec['tallies'][n]['id'], n) for n in B3.ms_tallies(tally_set)]
    return spec, common, p3, new_m, new_f, ms


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_replica_tallies_check_ms_accepts_the_series(tally_set):
    spec, common, p3, new_m, new_f, ms = _ms_xml_pair(tally_set)
    c = TC.replica_tallies_check_ms(_xml(common + p3), _xml(common[:2] + new_m + common[2:]
                                                            + new_f + ms), spec)
    assert c['pass'] is True, c['reason']
    assert c['expected']['mesh'] == [3, 4, 5]
    assert c['expected']['filter'] == [21, 22, 31, 32, 51, 52]
    assert c['expected']['ref_tally'] == sorted(r[0] for r in B3.P3_TALLIES.values())
    assert c['expected']['tally'] == sorted(spec['tallies'][n]['id']
                                            for n in B3.ms_tallies(tally_set))


@pytest.mark.parametrize('case', ['missing_ms', 'extra_tally', 'extra_mesh', 'missing_filter',
                                  'changed_base', 'p3_kept', 'ref_without_p3'])
def test_replica_tallies_check_ms_refuses(case):
    spec, common, p3, new_m, new_f, ms = _ms_xml_pair()
    ref = common + p3
    new = common + new_m + new_f + ms
    if case == 'missing_ms':
        new = common + new_m + new_f + ms[1:]
    elif case == 'extra_tally':
        new = new + [_tally_el(99, 'extra')]
    elif case == 'extra_mesh':
        new = new + [_mesh_el(9)]
    elif case == 'missing_filter':
        new = common + new_m + new_f[1:] + ms
    elif case == 'changed_base':
        new = [x.replace('ifp', 'ifp2') for x in common] + new_m + new_f + ms
    elif case == 'p3_kept':
        new = new + p3
    else:
        ref = common
    assert TC.replica_tallies_check_ms(_xml(ref), _xml(new), spec)['pass'] is False


# --------------------------------------------------------- synthetic statepoints (kit)
SMALL = {'A': (3, 2, 2), 'R1': (2, 1, 3), 'R2': (1, 2, 2), 'Ap': (2, 2, 1), 'R3': (3, 1, 1)}
NB = {k: int(np.prod(v)) for k, v in SMALL.items()}
BUDGET = {'particles': 1000, 'batches': 20, 'inactive': 5}
N_REAL = BUDGET['batches'] - BUDGET['inactive']
SP_VERSION = (0, 16, 1)
AXIS = {'DelayedGroupBorn': 't', 'MeshBorn': 'b', 'Mesh': 'd', 'DelayedGroup': 'f',
        'LifetimeMoment': 'm'}
TW = 13 ** 4
MOMF = (1.0, 3e-5, 2e-9)
SCALE = {'A': 1.0, 'R1': 1.5, 'Ap': 0.7, 'R2': 1.2, 'R3': 0.9}
EPS = 3e-7
OUT = 0.01                                   # births outside the mesh in the ms rows


def momv(t, m):
    return MOMF[m] * (1.0 + 0.1 * t * m)


def nu_v(t, d, b, key):
    return SCALE[key] * (1.0 + b + 13 * d + TW * t)


def de_v(t, d, b, f, key):
    return 1e-6 * SCALE[key] * (2.0 + b + 13 * d + 169 * f + TW * t)


def pr_v(t, d, b, key):
    return (1.0 - EPS) * nu_v(t, d, b, key) - sum(de_v(t, d, b, f, key) for f in range(NF))


def pr_ms(t, d, b, key):
    """prompt-nu-fission of the ms tallies: a born-type dependent delayed share (so the
    pooled and blind groupings differ)."""
    return nu_v(t, d, b, key) * (1.0 - 0.006 * (1.0 + 0.3 * t + 0.05 * d))


def _base(name, j, ix, ms=False):
    key = 'R1' if name.startswith('r1_') else 'A'
    t, b, d, f, m = (ix.get(a, 0) for a in 'tbdfm')
    fn = nu_v if j == 0 else (pr_ms if ms else pr_v)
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
        return MOMF[m] * sum(de_v(u, d, bb, f, 'R1') for u in range(BT) for bb in range(NB['R1']))
    if name.startswith('ms_'):
        kind, k = name.rsplit('_', 1)
        g = nu_v if j == 0 else pr_ms
        if kind == 'ms_bt':
            return g(t, d, b, k)
        if kind == 'ms_btrow':
            return momv(t, m) * (sum(g(t, d, bb, k) for bb in range(NB[k])) + OUT * g(t, d, 0, k))
        if kind == 'ms_row':
            return sum(momv(u, m) * (sum(g(u, d, bb, k) for bb in range(NB[k]))
                                     + OUT * g(u, d, 0, k)) for u in range(BT))
        if kind == 'ms_nu':           # R3 of ms-r3blind: nothing produced in cell 1
            return 0.0 if d == 1 else sum(nu_v(u, d, b, k) for u in range(BT))
    return 1.0 + 0.5 * j + b + 13 * d + 169 * f + 0.01 * len(name)


def payload(name, j, ix, var, ms=False):
    """value of one bin; var perturbs every tally by a factor of its dest bin, which keeps the
    born-type sums and the row sums (a run-to-run change of the birth distribution)."""
    return _base(name, j, ix, ms) * (1.0 + 0.01 * var * (1.0 + ix.get('d', 0)))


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


def flat_values(name, t, spec, j, var):
    """OpenMC's flat filter-bin vector: the first filter slowest (itertools.product)."""
    names = [AXIS[f['type']] for f in t['filters']]
    ms = spec.get('tally_set') in ('ms', 'ms-r3blind')
    return np.array([payload(name, j, dict(zip(names, c)), var, ms)
                     for c in itertools.product(*[range(n) for n in _counts(t, spec)])])


def flat_tables(spec, var):
    """name -> (means (bins, scores), stds) of the synthetic run with perturbation var."""
    out = {}
    for name, t in spec['tallies'].items():
        means = np.stack([flat_values(name, t, spec, j, var) for j in range(len(t['scores']))],
                         axis=1)
        out[name] = (means, 0.25 * means + 0.1 + 0.01 * var)
    return out


def _bank(n, delayed):
    dt = np.dtype([('r', [('x', 'f8'), ('y', 'f8'), ('z', 'f8')]), ('wgt', 'f8'),
                   ('delayed_group', 'i4')])
    b = np.zeros(n, dtype=dt)
    b['r']['x'] = np.linspace(0.0, 2.0, n)
    b['wgt'] = 1.0
    b['delayed_group'] = delayed
    return b


class FakeStatePoint:
    def __init__(self, spec, tables, seed, n_real, keff, bank):
        self.seed, self.run_mode = seed, 'eigenvalue'
        self.n_particles, self.n_batches = BUDGET['particles'], BUDGET['batches']
        self.n_inactive, self.generations_per_batch = BUDGET['inactive'], 1
        self.n_realizations = n_real
        self.keff = types.SimpleNamespace(n=keff[0], s=keff[1])
        self.date_and_time = '2026-11-22 10:00:00'
        self.version = SP_VERSION
        self._f = types.SimpleNamespace(attrs={'version': (18, 1), 'git_sha1': 'f' * 40})
        self.meshes = {m['id']: RegularMesh(m) for m in spec['meshes'].values()}
        self.tallies, self.h5 = {}, {'source_bank': bank}
        for name, t in spec['tallies'].items():
            means, std = tables[name]
            self.tallies[t['id']] = types.SimpleNamespace(
                filters=[_filter(f, self.meshes, spec) for f in t['filters']],
                scores=list(t['scores']), estimator=t['estimator_expected'],
                mean=means[:, None, :], std_dev=std[:, None, :])
            n = n_real
            res = np.stack([means * n, n * ((n - 1) * std ** 2 + means ** 2)], axis=2)
            self.h5[f'tallies/tally {t["id"]}'] = {'n_realizations': np.array(n), 'results': res}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_tally(self, id):
        return self.tallies[id]


@pytest.fixture
def small_meshes(monkeypatch):
    """Every mesh of the ms set small and non-cubic (boxes unchanged)."""
    for k in ('A', 'R1', 'R2'):
        e = B.MESHES[k]
        monkeypatch.setitem(B.MESHES, k, (e[0], e[1], SMALL[k], e[3], e[4]))
    for k in ('Ap', 'R3'):
        e = B3.MS_NEW_MESHES[k]
        monkeypatch.setitem(B3.MS_NEW_MESHES, k, (e[0], e[1], SMALL[k], e[3], e[4]))


class World:
    """Synthetic runs of one deck, exported by tfm_b_p3 through stub openmc/h5py modules
    (one statepoint per run directory, looked up by path)."""

    def __init__(self, tmp: Path, monkeypatch):
        self.tmp = tmp
        self.deck = tmp / 'deck'
        self.deck.mkdir(parents=True)
        (self.deck / 'settings.xml').write_text(
            '<?xml version="1.0"?>\n<settings><run_mode>eigenvalue</run_mode>'
            '<particles>100</particles><batches>10</batches><inactive>2</inactive></settings>\n')
        (self.deck / 'geometry.xml').write_text('<geometry><!-- synthetic --></geometry>\n')
        (self.deck / 'materials.xml').write_text('<materials><!-- synthetic --></materials>\n')
        self.sps = {}
        world = self

        def sp_open(path, autolink=True):
            return world.sps[str(Path(path).resolve())]

        def h5file(path, mode='r'):
            return FakeH5(world.sps[str(Path(path).resolve())].h5)
        stub = types.ModuleType('openmc')
        stub.StatePoint = sp_open
        h5 = types.ModuleType('h5py')
        h5.File = h5file
        monkeypatch.setitem(sys.modules, 'openmc', stub)
        monkeypatch.setitem(sys.modules, 'h5py', h5)
        monkeypatch.setattr(B, 'OPENMC_CLONE', tmp / 'no-openmc-clone')
        self.binary = {'path': '/fake/openmc', 'version': list(SP_VERSION),
                       'sha256': NE_PINS['executable_sha256'],
                       'libopenmc': {'sha256': NE_PINS['libopenmc_sha256']},
                       'commit_hash_printed': NE_PINS['commit_hash_printed']}
        monkeypatch.setattr(B, 'run', self._fake_run)

    def spec(self, seed, tally_set):
        return B3.eigen_spec(self.deck, seed, BUDGET, tally_set=tally_set)

    def _fake_run(self, run_dir, binary, xs=None):
        run_dir = Path(run_dir)
        sp_path = run_dir / 'statepoint.20.h5'
        sp_path.write_bytes(self._sp_bytes[str(run_dir.resolve())])
        info = {'tool': 'tfm_b run', 'returncode': 0,
                'inputs_sha256': json.loads((run_dir / B.SPEC).read_text())['inputs_sha256'],
                'statepoints_sha256': {sp_path.name: B._sha256(sp_path)},
                'openmc_binary': self.binary,
                'cross_sections': {'path': '/fake/cross_sections.xml', 'sha256': 'c' * 64},
                'openmc_clone_at_run': None, 'OMP_NUM_THREADS': '1', 'wall_time_s': 1.0}
        (run_dir / B.RUN_INFO).write_text(json.dumps(info))
        return run_dir / B.RUN_INFO

    def run(self, name, seed, tally_set='p3bt', var=0.0, tables=None, n_real=N_REAL,
            keff=None, sp_tag=None):
        """One run directory (run through tfm_b_p3.run) and its export directory."""
        spec = self.spec(seed, tally_set)
        run = self.tmp / name / 'run'
        run.mkdir(parents=True)
        for n in ('geometry.xml', 'materials.xml'):
            (run / n).write_text((self.deck / n).read_text())
        (run / 'settings.xml').write_text(
            '<settings><run_mode>eigenvalue</run_mode><ifp_n_generation>10</ifp_n_generation>'
            f'<seed>{seed}</seed></settings>\n')
        (run / 'tallies.xml').write_text('<tallies/>\n')
        spec['inputs_sha256'] = {n: B._sha256(run / n) for n in B.RUN_INPUTS}
        (run / B.SPEC).write_text(json.dumps(spec))
        tables = tables if tables is not None else flat_tables(spec, var)
        keff = keff or (1.0071 + 0.001 * var, 0.0004 + 0.0001 * var)
        sp_path = (run / 'statepoint.20.h5').resolve()
        self.sps[str(sp_path)] = FakeStatePoint(spec, tables, seed, n_real, keff,
                                                _bank(4, [0, 2, 0, 0]))
        self._sp_bytes = getattr(self, '_sp_bytes', {})
        self._sp_bytes[str(run.resolve())] = f'statepoint {sp_tag or name}'.encode()
        B3.run(run, '/fake/openmc')
        exp = self.tmp / name / 'export'
        B3.export(run, exp, write_h5=False)
        return types.SimpleNamespace(run=run, export=exp, spec=spec, tables=tables, seed=seed,
                                     keff=keff, n_real=n_real)


def _npz(d):
    with np.load(Path(d) / B.NPZ) as z:
        return {k: z[k] for k in z.files}


def _tally_stems(spec):
    """exported stems of every tally (the export maps of tfm_b and tfm_b_p3)."""
    maps = {**B._EXPORT_MAP, **B3.P3_EXPORT_MAP, **B3.BT_EXPORT_MAP, **B3.MS_EXPORT_MAP}
    return sorted({stem for n in spec['tallies'] for stem in maps[n][0].values()})


# --------------------------------------------------------- the ms export
def _ms_expected(k, var=0.0):
    """Hand loops over the documented axes: bt (t, d, b), bt rowmom (t, m, d), rowmom (m, d)."""
    n = NB[k]
    f = lambda d, b: 1.0 + 0.01 * var * (1.0 + d)                 # noqa: E731
    nu, pr = np.empty((BT, n, n)), np.empty((BT, n, n))
    nur, prr = np.empty((BT, 3, n)), np.empty((BT, 3, n))
    for t, d, b in itertools.product(range(BT), range(n), range(n)):
        nu[t, d, b] = nu_v(t, d, b, k) * f(d, b)
        pr[t, d, b] = pr_ms(t, d, b, k) * f(d, b)
    for t, m, d in itertools.product(range(BT), range(3), range(n)):
        nur[t, m, d] = momv(t, m) * (sum(nu_v(t, d, b, k) for b in range(n))
                                     + OUT * nu_v(t, d, 0, k)) * f(d, 0)
        prr[t, m, d] = momv(t, m) * (sum(pr_ms(t, d, b, k) for b in range(n))
                                     + OUT * pr_ms(t, d, 0, k)) * f(d, 0)
    return nu, pr, nur, prr


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_ms_export_layout_sums_and_manifest(tmp_path, monkeypatch, small_meshes, tally_set):
    w = World(tmp_path, monkeypatch)
    r = w.run('r', 201, tally_set)
    arrays, man = B.load_export(r.export)
    for k in MS_KEYS:
        p = MS_PRE[k]
        n = NB[k]
        np.testing.assert_array_equal(arrays[f'{p}mesh_dims'], list(SMALL[k]))
        if tally_set == 'ms-r3blind' and k == 'R3':
            assert f'{p}bt_nu_fission_mean' not in arrays
            assert f'{p}bt_nu_fission_rowmom_mean' not in arrays
            want = np.empty((n, n))
            for d, b in itertools.product(range(n), range(n)):
                want[d, b] = 0.0 if d == 1 else sum(nu_v(u, d, b, k) for u in range(BT))
            np.testing.assert_array_equal(arrays[f'{p}nu_fission_mean'], want)
            assert f'{p}prompt_nu_fission_mean' not in arrays
        else:
            nu, pr, nur, prr = _ms_expected(k)
            np.testing.assert_array_equal(arrays[f'{p}bt_nu_fission_mean'], nu)
            np.testing.assert_array_equal(arrays[f'{p}bt_prompt_nu_fission_mean'], pr)
            np.testing.assert_array_equal(arrays[f'{p}bt_nu_fission_rowmom_mean'], nur)
            np.testing.assert_array_equal(arrays[f'{p}bt_prompt_nu_fission_rowmom_mean'], prr)
            np.testing.assert_allclose(arrays[f'{p}bt_nu_fission_std'], 0.25 * nu + 0.1,
                                       rtol=1e-15)
        # the type-blind rows on every mesh, (moment, dest)
        rows = np.empty((3, n))
        for m, d in itertools.product(range(3), range(n)):
            rows[m, d] = sum(momv(u, m) * (sum(nu_v(u, d, b, k) for b in range(n))
                                           + OUT * nu_v(u, d, 0, k)) for u in range(BT))
        np.testing.assert_allclose(arrays[f'{p}nu_fission_rowmom_mean'], rows, rtol=1e-15)
    # the P2 base on A and R1 only (no R2 arrays from tools/tfm_b; no P3 born-type arrays)
    assert not [a for a in arrays if a.startswith('r2_')]
    assert 'bt_nu_fission_mean' not in arrays and 'r1_bt_nu_fission_mean' not in arrays
    assert {'nu_fission_mom_mean', 'r1_nu_fission_mom_mean', 'ifp_denom_mean'} <= set(arrays)
    c = man['ms_moment_sum_check']
    assert man['tally_set'] == tally_set and man['ms'] == r.spec['ms']
    assert c['pass'] is True and c['rtol'] == 1e-12 and c['max_rel'] <= 1e-13
    judged = {n for n in c['arrays']}
    assert ('ms_r3_bt_nu_fission_rowmom' in judged) == (tally_set == 'ms')
    assert {'ms_a_bt_nu_fission', 'ms_r1_bt_prompt_nu_fission', 'ms_ap_bt_nu_fission_rowmom',
            'ms_r2_bt_prompt_nu_fission_rowmom'} <= judged
    nu, _, nur, _ = _ms_expected('A')
    row0, m0 = nur[:, 0].sum(axis=0), nu.sum(axis=(0, 2))
    out = c['births_outside_mesh_reported']['ms_a_nu_fission']
    assert out['row_minus_matrix_share'] == approx((row0.sum() - m0.sum()) / row0.sum(),
                                                          rel=1e-10)
    assert out['row_minus_matrix_share'] > 0
    assert man['born_type'] == {} and 'bt_moment_sum_check' not in man
    mc = man['statepoint_mapping_check']['max_abs_diff']
    assert all(v == 0 for v in mc.values())


def test_ms_export_records_a_failed_sum(tmp_path, monkeypatch, small_meshes):
    w = World(tmp_path, monkeypatch)
    spec = w.spec(202, 'ms')
    tables = flat_tables(spec, 0.0)
    means = tables['ms_btrow_R2'][0]
    means[2, 0] += 1e-9 * means[2::3, 0].max()          # (t, d, m) = (0, 0, 2)
    r = w.run('r', 202, 'ms', tables=tables)
    c = read_json(r.export / 'manifest.json')['ms_moment_sum_check']
    v = c['arrays']['ms_r2_bt_nu_fission_rowmom']
    assert c['pass'] is False and v['pass'] is False
    assert 1e-10 < v['max_rel_by_moment'][2] < 1e-8 and v['max_rel_by_moment'][0] < 1e-14


def test_p3_export_carries_no_ms_keys(tmp_path, monkeypatch, small_meshes):
    w = World(tmp_path, monkeypatch)
    r = w.run('r', 7, 'p3')
    man = read_json(r.export / 'manifest.json')
    assert not {'tally_set', 'ms', 'ms_moment_sum_check', 'pooled_from', 'pooled'} & set(man)
    assert not [a for a in _npz(r.export) if a.startswith('ms_')]


# --------------------------------------------------------- item 2: pool-exports
def _hand_pool(runs):
    """the runs' exported tally arrays pooled by hand: mean (sum in seed order)/m, std
    sqrt(sum s^2)/m."""
    zs = [_npz(r.export) for r in sorted(runs, key=lambda r: r.seed)]
    m = len(zs)
    out = {}
    for stem in _tally_stems(runs[0].spec):
        a = zs[0][f'{stem}_mean'].copy()
        q = zs[0][f'{stem}_std'] ** 2
        for z in zs[1:]:
            a = a + z[f'{stem}_mean']
            q = q + z[f'{stem}_std'] ** 2
        out[f'{stem}_mean'] = a / m
        out[f'{stem}_std'] = np.sqrt(q) / m
    return out


def _pooled_tables(runs):
    """flat tally tables holding the hand-pooled means and stds (OpenMC flat order)."""
    m = len(runs)
    out = {}
    for name in runs[0].tables:
        mean = sum(r.tables[name][0] for r in runs) / m
        std = np.sqrt(sum(r.tables[name][1] ** 2 for r in runs)) / m
        out[name] = (mean, std)
    return out


def _round(x):
    """floats to 11 significant digits (roundoff of the pooled sums), recursively; the
    roundoff-level check residuals (below 1e-12) read 0."""
    if isinstance(x, float):
        return 0.0 if abs(x) < 1e-12 else float(f'{x:.11g}')
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def _rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    den = np.abs(b).max()
    return float(np.abs(a - b).max() / den) if den > 0 else float(np.abs(a - b).max())


@pytest.mark.parametrize('tally_set', ['p3bt', 'ms'])
def test_pool_exports_equals_the_hand_pool_d2(tmp_path, monkeypatch, small_meshes, tally_set):
    w = World(tmp_path, monkeypatch)
    seeds = (13, 11, 12) if tally_set == 'p3bt' else (203, 201, 202)
    runs = [w.run(f'r{s}', s, tally_set, var=float(i + 1)) for i, s in enumerate(seeds)]
    out = tmp_path / 'pool'
    B3.pool_exports([r.export for r in runs], out, write_h5=False)
    pooled, man = B.load_export(out)
    hand = _hand_pool(runs)
    for k, v in hand.items():                                         # D-2
        assert _rel(pooled[k], v) <= 1e-14, k
    # every array (derived ones included) = the export of a statepoint holding the pooled
    # tallies, the summed realizations and the pooled k
    ks = [r.keff for r in sorted(runs, key=lambda r: r.seed)]
    kp = ((ks[0][0] + ks[1][0] + ks[2][0]) / 3,
          math.sqrt(ks[0][1] ** 2 + ks[1][1] ** 2 + ks[2][1] ** 2) / 3)
    eq = w.run('equiv', 999, tally_set, tables=_pooled_tables(runs), n_real=3 * N_REAL,
               keff=kp)
    ea, em = B.load_export(eq.export)
    assert set(pooled) == set(ea)
    for k in ea:
        if ea[k].dtype.kind in 'iub':
            np.testing.assert_array_equal(pooled[k], ea[k], err_msg=k)
        else:
            assert _rel(pooled[k], ea[k]) <= 1e-13, k
    if tally_set == 'p3bt':
        for key in ('A', 'R1'):
            a, b = man['born_type'][key], em['born_type'][key]
            assert a.keys() == b.keys()
            assert json.dumps(_round(a)) == json.dumps(_round(b)), key
        assert man['bt_moment_sum_check']['pass'] is True
    else:
        assert man['ms_moment_sum_check']['pass'] is True
    # k_combined: the mean of the runs', sigma sqrt(sum sigma^2)/m
    assert man['statepoint_metadata']['k_combined'] == approx(list(kp), rel=1e-15)
    assert float(pooled['k_combined_mean']) == approx(kp[0], rel=1e-15)
    assert float(pooled['k_combined_std']) == approx(kp[1], rel=1e-15)
    assert man['statepoint_metadata']['n_realizations'] == 3 * N_REAL
    assert man['budget']['n_realizations'] == 3 * N_REAL and man['budget']['n_runs'] == 3
    assert man['pooled']['histories_total'] == 3 * N_REAL * BUDGET['particles']
    # provenance: seed order, the run export's manifest sha256 and statepoint sha256
    order = sorted(runs, key=lambda r: r.seed)
    assert man['pooled_from'] == [
        {'seed': r.seed, 'export_sha256': sha_file(r.export / 'manifest.json'),
         'statepoint_sha256': sha_file(r.run / 'statepoint.20.h5')} for r in order]
    assert [x['seed'] for x in man['pooled']['runs']] == [r.seed for r in order]
    assert man['statepoint_metadata']['seed'] == order[0].seed
    assert not {'final_bank', 'source_points', 'source_bank_delayed_site_fraction_source'} \
        & set(man)
    assert man['artifacts_sha256'][B.NPZ] == sha_file(out / B.NPZ)
    assert all(v == 0 for v in man['statepoint_mapping_check']['max_abs_diff'].values())


@pytest.mark.parametrize('tally_set', ['p3', 'p3bt', 'ms-r3blind'])
def test_pool_of_one_run_is_the_identity(tmp_path, monkeypatch, small_meshes, tally_set):
    w = World(tmp_path, monkeypatch)
    spec = w.spec(11 if tally_set != 'ms-r3blind' else 201, tally_set)
    tables = flat_tables(spec, 1.7)
    name = 'abs'
    tables[name][0][0, 0] = -0.0                   # a signed zero survives the identity
    r = w.run('r', spec['settings_additions']['seed'], tally_set, tables=tables)
    out = tmp_path / 'pool1'
    B3.pool_exports([r.export], out, write_h5=False)
    a, b = _npz(out), _npz(r.export)
    assert set(a) == set(b)
    for k in b:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape, k
        assert a[k].tobytes() == b[k].tobytes(), k
    assert np.signbit(a['absorption_mean'].ravel()).any()
    man = read_json(out / 'manifest.json')
    assert len(man['pooled_from']) == 1 and man['budget']['n_runs'] == 1
    assert man['statepoint_metadata']['k_combined'] == list(r.keff)


def _copy_export(src: Path, dst: Path, edit=None):
    shutil.copytree(src, dst)
    if edit:
        man = read_json(dst / 'manifest.json')
        edit(man)
        (dst / 'manifest.json').write_text(json.dumps(man))
    return dst


@pytest.mark.parametrize('case,match', [
    ('particles', 'budget n_particles'), ('batches', 'budget n_batches'),
    ('inactive', 'budget n_inactive'), ('realizations', 'budget n_realizations'),
    ('libopenmc', 'build'), ('commit', 'build'), ('executable', 'build'),
    ('xs', 'cross-section'), ('deck', 'deck_sha256'), ('tally_set', 'tally_set'),
    ('meshes', 'meshes'), ('ifp', 'ifp_n_generation'), ('seed', 'seed not distinct'),
    ('statepoint', 'statepoint_sha256 not distinct'), ('replica_mixed', 'replica record'),
    ('replica_differs', 'replica record'), ('no_build', 'names no build'),
    ('npz_tampered', 'differs from its manifest'), ('pooled', 'already a pooled'),
    ('phase', 'not a TFM-B P3'), ('same_export', 'not distinct')])
def test_pool_check_refusals_exit_2(tmp_path, monkeypatch, small_meshes, case, match):
    w = World(tmp_path, monkeypatch)
    a = w.run('a', 1, 'p3', var=0.5)
    b_seed, b_tag = 2, None
    if case == 'seed':
        b_seed = 1
    if case == 'statepoint':
        b_tag = 'a'                               # the same statepoint bytes as run a
    b = w.run('b', b_seed, 'p3', var=1.0, sp_tag=b_tag)
    edits = {
        'particles': lambda m: m['budget'].update(n_particles=2000),
        'batches': lambda m: m['budget'].update(n_batches=21),
        'inactive': lambda m: m['budget'].update(n_inactive=6),
        'realizations': lambda m: m['budget'].update(n_realizations=16),
        'libopenmc': lambda m: m['openmc_run_binary']['libopenmc'].update(sha256='0' * 64),
        'commit': lambda m: m['openmc_run_binary'].update(commit_hash_printed='0' * 40),
        'executable': lambda m: m['openmc_run_binary'].update(sha256='1' * 64),
        'xs': lambda m: m['cross_sections'].update(sha256='e' * 64),
        'deck': lambda m: m.update(deck_sha256='d' * 64),
        'tally_set': lambda m: m.update(tally_set='p3bt'),
        'meshes': lambda m: m['meshes']['A'].update(role='other'),
        'ifp': lambda m: m.update(ifp_n_generation=5),
        'phase': lambda m: m.update(phase='TFM-B P2'),
        'pooled': lambda m: m.update(pooled_from=[{'seed': 2}]),
    }
    exports = [a.export, b.export]
    if case in edits:
        exports[1] = _copy_export(b.export, tmp_path / 'b2', edits[case])
    elif case == 'replica_mixed':
        write_json(b.export / 'tfm_c_replica_export.json', {'birth_inheritance': 'on'})
    elif case == 'replica_differs':
        write_json(a.export / 'tfm_c_replica_export.json', {'birth_inheritance': 'on',
                                                            'build_name': 'necluster'})
        write_json(b.export / 'tfm_c_replica_export.json', {'birth_inheritance': 'off',
                                                            'build_name': 'necluster'})
    elif case == 'no_build':
        exports = [_copy_export(a.export, tmp_path / 'a2', lambda m: m['openmc_run_binary'].update(
            commit_hash_printed=None)),
            _copy_export(b.export, tmp_path / 'b2', lambda m: m['openmc_run_binary'].update(
                commit_hash_printed=None))]
    elif case == 'npz_tampered':
        exports[1] = _copy_export(b.export, tmp_path / 'b2')
        with np.load(exports[1] / B.NPZ) as z:
            d = {k: z[k] for k in z.files}
        d['absorption_mean'] = d['absorption_mean'] * 2
        np.savez_compressed(exports[1] / B.NPZ, **d)
    elif case == 'same_export':
        exports = [a.export, a.export]
    out = tmp_path / 'pool'
    with pytest.raises(ValueError, match=match):
        B3.pool_exports(exports, out, write_h5=False)
    assert not (out / 'manifest.json').exists()
    assert B3.main(['pool-exports', '--runs', *map(str, exports), '--out',
                    str(tmp_path / 'pool_cli'), '--no-h5']) == 2
    assert not (tmp_path / 'pool_cli' / 'manifest.json').exists()


# REV-1acb8d6-02: generations_per_batch (statepoint metadata) is part of the equal budget

def _gpb(value):
    """A manifest edit setting statepoint_metadata.generations_per_batch (None: the key
    removed)."""
    def edit(m):
        if value is None:
            m['statepoint_metadata'].pop('generations_per_batch', None)
        else:
            m['statepoint_metadata']['generations_per_batch'] = value
    return edit


def _pool_refused(exports, tmp_path, match):
    out = tmp_path / 'pool'
    with pytest.raises(ValueError, match=match):
        B3.pool_exports(exports, out, write_h5=False)
    assert not (out / 'manifest.json').exists()
    assert B3.main(['pool-exports', '--runs', *map(str, exports), '--out',
                    str(tmp_path / 'pool_cli'), '--no-h5']) == 2
    assert not (tmp_path / 'pool_cli' / 'manifest.json').exists()


@pytest.mark.parametrize('values', [(1, 2), (2, 1), (1, 1, 2), (1, 2, 2)])
def test_pool_check_refuses_unequal_generations_per_batch(tmp_path, monkeypatch, small_meshes,
                                                         values, capsys):
    """GPB1, GPB3, GPB4, GPB6: exports whose statepoint generations_per_batch differ are
    refused (ValueError naming it, CLI exit 2, no manifest), every run judged against the
    first (1, 2, 2: the third equals the second but not the first)."""
    w = World(tmp_path, monkeypatch)
    runs = [w.run(f'r{i}', i + 1, 'p3', var=0.5 * (i + 1)) for i in range(len(values))]
    exports = [_copy_export(r.export, tmp_path / f'e{i}', _gpb(v))
               for i, (r, v) in enumerate(zip(runs, values))]
    bad = next(i for i, v in enumerate(values) if v != values[0])
    _pool_refused(exports, tmp_path,
                  rf'e{bad}: budget generations_per_batch {values[bad]} differs from '
                  rf'{values[0]} \(equal budgets required\)')
    assert 'generations_per_batch' in capsys.readouterr().err


@pytest.mark.parametrize('gpb', [1, 3, 3.0, '3'])
def test_pool_check_records_equal_generations_per_batch(tmp_path, monkeypatch, small_meshes,
                                                        gpb):
    """GPB5: equal values pool; pooled.check.budget carries generations_per_batch as an int
    (the runs' value read as an integer: a float 3.0 or a string '3' in the metadata is
    recorded as 3, REV-d435a2a-01) beside the four budget keys, and the rule names it; the
    history count is particles x realizations x generations per batch."""
    w = World(tmp_path, monkeypatch)
    runs = [w.run(f'r{s}', s, 'p3', var=float(s)) for s in (1, 2)]
    exports = [_copy_export(r.export, tmp_path / f'e{r.seed}', _gpb(gpb)) for r in runs]
    out = tmp_path / 'pool'
    B3.pool_exports(exports, out, write_h5=False)
    chk = read_json(out / 'manifest.json')['pooled']['check']
    assert chk['pass'] is True
    assert chk['budget'] == {'n_particles': BUDGET['particles'],
                             'n_batches': read_json(runs[0].export / 'manifest.json')['budget']
                             ['n_batches'], 'n_inactive': BUDGET['inactive'],
                             'n_realizations': N_REAL, 'generations_per_batch': int(gpb)}
    assert type(chk['budget']['generations_per_batch']) is int
    assert 'generations per batch' in chk['rule']
    man = read_json(out / 'manifest.json')
    assert man['pooled']['histories_total'] == 2 * N_REAL * BUDGET['particles'] * int(gpb)


@pytest.mark.parametrize('pair', [(3, 3.0), (3.0, 3), (3, '3')])
def test_pool_check_pools_equal_mixed_type_generations_per_batch(tmp_path, monkeypatch,
                                                                 small_meshes, pair):
    """GPB5, H1-T4 (REV-241eda7-01): two runs whose generations_per_batch are equal as
    integers but differ in Python type pool; the pooled budget records it as the int 3.
    Only equal-valued mixed types are pinned (a non-integral value is out of scope)."""
    w = World(tmp_path, monkeypatch)
    runs = [w.run(f'r{s}', s, 'p3', var=float(s)) for s in (1, 2)]
    exports = [_copy_export(r.export, tmp_path / f'e{i}', _gpb(g))
               for i, (r, g) in enumerate(zip(runs, pair))]
    out = tmp_path / 'pool'
    B3.pool_exports(exports, out, write_h5=False)
    chk = read_json(out / 'manifest.json')['pooled']['check']
    assert chk['pass'] is True
    assert chk['budget']['generations_per_batch'] == 3
    assert type(chk['budget']['generations_per_batch']) is int


@pytest.mark.parametrize('values', [(1, None), (None, 1), (None, None)])
def test_pool_check_refuses_a_missing_generations_per_batch(tmp_path, monkeypatch,
                                                            small_meshes, values):
    """GPB2: a run without the field, on either side or both (None == None does not pass),
    is refused before any comparison, the first such run named (ValueError, exit 2)."""
    w = World(tmp_path, monkeypatch)
    runs = [w.run(f'r{s}', s, 'p3', var=float(s)) for s in (1, 2)]
    exports = [_copy_export(r.export, tmp_path / f'e{i}', _gpb(v))
               for i, (r, v) in enumerate(zip(runs, values))]
    first = values.index(None)
    _pool_refused(exports, tmp_path, rf'e{first}: statepoint metadata lacks '
                  r'generations_per_batch \(equal budgets required\)')


def test_pool_of_one_run_without_generations_per_batch_is_refused(tmp_path, monkeypatch,
                                                                  small_meshes):
    """A pool of one run has nothing to compare; without the field it is refused all the
    same, with the same message (ValueError, CLI exit 2, no manifest)."""
    w = World(tmp_path, monkeypatch)
    e = _copy_export(w.run('r', 1, 'p3').export, tmp_path / 'e0', _gpb(None))
    _pool_refused([e], tmp_path, r'e0: statepoint metadata lacks generations_per_batch '
                  r'\(equal budgets required\)')


def test_pool_keeps_the_banks_with_the_runs(tmp_path, monkeypatch, small_meshes):
    w = World(tmp_path, monkeypatch)
    runs = [w.run(f'r{s}', s, 'p3bt', var=float(s)) for s in (1, 2)]
    exps = []
    for r in runs:
        fb = {'file': 'source_points/source.150.h5', 'sha256': f'{r.seed}' * 64, 'batch': 150}
        sp = [{'batch': 140, 'file': 'source_points/source.140.h5'}, fb]

        def edit(m, fb=fb, sp=sp):
            m.update(final_bank=fb, source_points=sp,
                     source_bank_delayed_site_fraction_source='final bank')
        exps.append(_copy_export(r.export, tmp_path / f'sp{r.seed}', edit))
    B3.pool_exports(exps, tmp_path / 'pool', write_h5=False)
    man = read_json(tmp_path / 'pool' / 'manifest.json')
    assert not {'final_bank', 'source_points', 'source_bank_delayed_site_fraction_source'} \
        & set(man)
    for r, e in zip(man['pooled']['runs'], exps):
        m = read_json(e / 'manifest.json')
        assert r['final_bank'] == m['final_bank'] and r['source_points'] == m['source_points']
        assert r['export_manifest_sha256'] == sha_file(e / 'manifest.json')


def test_pool_exports_refuses_a_pooled_export_and_an_existing_output(tmp_path, monkeypatch,
                                                                    small_meshes):
    w = World(tmp_path, monkeypatch)
    a, b = w.run('a', 1, 'p3', var=0.5), w.run('b', 2, 'p3', var=1.0)
    B3.pool_exports([a.export, b.export], tmp_path / 'pool', write_h5=False)
    c = w.run('c', 3, 'p3', var=2.0)
    with pytest.raises(ValueError, match='already a pooled'):
        B3.pool_exports([tmp_path / 'pool', c.export], tmp_path / 'pool2', write_h5=False)
    with pytest.raises((ValueError, OSError), match='append-only'):
        B3.pool_exports([a.export, b.export], tmp_path / 'pool', write_h5=False)
    assert B3.main(['pool-exports', '--runs', str(a.export), str(b.export), '--out',
                    str(tmp_path / 'pool'), '--no-h5']) == 2
    with pytest.raises(ValueError, match='no exports'):
        B3.pool_exports([], tmp_path / 'pool3', write_h5=False)
    assert B3.main(['pool-exports', '--runs', str(a.export), str(c.export), '--out',
                    str(tmp_path / 'pool4'), '--no-h5']) == 0
    assert read_json(tmp_path / 'pool4' / 'manifest.json')['pooled']['n_runs'] == 2


def test_raw_from_arrays_inverts_the_export(tmp_path, monkeypatch, small_meshes):
    """The raw flat vectors rebuilt from an export are the statepoint's, bin for bin."""
    w = World(tmp_path, monkeypatch)
    r = w.run('r', 201, 'ms', var=0.3)
    raw = B3.raw_from_arrays(_npz(r.export), B3._manifest_spec(read_json(r.export /
                                                                          'manifest.json')))
    for name, t in r.spec['tallies'].items():
        means, std = r.tables[name]
        for j, score in enumerate(t['scores']):
            np.testing.assert_array_equal(raw[name][score]['mean'], means[:, j], err_msg=name)
            np.testing.assert_array_equal(raw[name][score]['std'], std[:, j], err_msg=name)


# --------------------------------------------------------- pooled exports as sources
def _bank_export(root: Path, seed, pooled=False):
    d = root / f'exp{seed}'
    d.mkdir(parents=True)
    (d / B.NPZ).write_bytes(f'npz {seed}'.encode())
    sp = root / f'sp{seed}.h5'
    sp.write_bytes(f'statepoint {seed}'.encode())
    man = {'phase': 'TFM-B P3', 'kind': 'eigenvalue export', 'artifact_schema_version': 1,
           'artifacts_sha256': {B.NPZ: sha_file(d / B.NPZ)}, 'budget': {'seed': seed},
           'statepoint': str(sp), 'statepoint_sha256': sha_file(sp),
           'openmc_run_binary': {'libopenmc': {'sha256': NE_PINS['libopenmc_sha256']},
                                 'commit_hash_printed': NE_PINS['commit_hash_printed']},
           'deck_sha256': 'd' * 64, 'deck_dir': str(DECK), 'deck_sha256_definition': 'x',
           'cross_sections': {'sha256': TC.XS_SHA256, 'path': '/x'},
           'meshes': {'R1': {'dims': [2, 2, 2], 'lower_left': [0, 0, 0],
                             'upper_right': [1, 1, 1], 'id': 2, 'n_bins': 8}},
           'run_inputs_sha256': {'geometry.xml': REPROV_INPUTS['geometry.xml'],
                                 'materials.xml': REPROV_INPUTS['materials.xml']}}
    if pooled:
        man['pooled_from'] = [{'seed': seed}]
    write_json(d / 'manifest.json', man)
    return d


@pytest.mark.parametrize('fn', ['_ce_source_exports', '_ce_source_exports_banked'])
def test_fixed_source_refuses_a_pooled_export(tmp_path, fn):
    a = _bank_export(tmp_path / 'a', 1)
    b = _bank_export(tmp_path / 'b', 2, pooled=True)
    with pytest.raises(ValueError, match='pooled export'):
        getattr(TC, fn)([a, b])
    getattr(TC, fn)([a, _bank_export(tmp_path / 'c', 3)])          # plain exports pass


# --------------------------------------------------------- ms-analyze numerics
def ref_params(pg, rows, grouping):
    """k, beta, Lambda from the card's definitions by a dense eigen-solve (numpy.linalg.eig):
    pooled: state groups (prompt-born, delayed-born) x dest, production type g -> group g;
    blind: one group. pg[g, h, d, b] = production of type g in d by births of group h in b."""
    if grouping == 'blind':
        blk = pg.sum(axis=1)[:, None]
        gm = [0, 0]
    else:
        blk = pg
        gm = [0, 1]
    ng = blk.shape[1]
    n = blk.shape[2]
    tot = blk.sum()
    s = np.zeros((ng, n))
    for g in range(2):
        s[gm[g]] += blk[g].sum(axis=(0, 2)) / tot
    states = [(G, d) for G in range(ng) for d in range(n) if s[G, d] > 0]
    K = np.zeros((len(states), len(states)))
    for i, (G, d) in enumerate(states):
        for j, (H, b) in enumerate(states):
            K[i, j] = sum(blk[g, H, d, b] for g in range(2) if gm[g] == G) / s[H, b]
    wv, vl = np.linalg.eig(K.T)
    i = int(np.argmax(wv.real))
    k = float(wv[i].real)
    psi_s = np.real(vl[:, i])
    psi_s = psi_s / psi_s.sum()
    psi = np.zeros((ng, n))
    for (G, d), v in zip(states, psi_s):
        psi[G, d] = v
    act = s > 0
    p = np.zeros((2, n))
    for g in range(2):
        for H in range(ng):
            p[g] += (blk[g, H] * act[H][None, :]).sum(axis=1)
    wgt = np.stack([psi[gm[0]], psi[gm[1]]])
    beta = float((wgt[1] * p[1]).sum() / (wgt * p).sum())
    lam = float((wgt * rows[1]).sum() / (k * (wgt * rows[0]).sum()))
    return k, beta, lam


def _rand_pg(rng, n=5, inactive=None):
    pg = rng.uniform(0.0, 1.0, size=(2, 2, n, n))
    pg[1] *= 0.007                          # delayed production
    pg[:, 1] *= 0.3                         # delayed-born columns
    if inactive is not None:
        pg[:, :, inactive, :] = 0.0         # nothing produced in that cell
        pg[:, :, :, inactive] = 0.0
    rows = rng.uniform(0.5, 1.5, size=(2, 2, n)) * np.array([1.0, 5.7e-5])[:, None, None]
    return pg * 1.3, rows


@pytest.mark.parametrize('grouping', ['pooled', 'blind'])
@pytest.mark.parametrize('inactive', [None, 2])
def test_ms_parameters_against_the_dense_solve(grouping, inactive):
    rng = np.random.default_rng(11)
    pg, rows = _rand_pg(rng, inactive=inactive)
    got = B3.ms_parameters(pg, rows, grouping)
    k, beta, lam = ref_params(pg, rows, grouping)
    assert got['k'] == approx(k, rel=1e-12)
    assert got['beta'] == approx(beta, rel=1e-11)
    assert got['lambda_s'] == approx(lam, rel=1e-11)
    n_act = 5 - (inactive is not None)
    assert got['n_states'] == (2 if grouping == 'pooled' else 1) * n_act
    assert got['beta_unweighted'] == approx(
        pg[1][:, :, [i for i in range(5) if i != inactive]].sum()
        / pg[..., [i for i in range(5) if i != inactive]].sum(), rel=1e-12)


def test_ms_parameters_groupings_differ_and_refuse():
    rng = np.random.default_rng(12)
    pg, rows = _rand_pg(rng)
    a, b = B3.ms_parameters(pg, rows, 'pooled'), B3.ms_parameters(pg, rows, 'blind')
    assert abs(a['beta'] / b['beta'] - 1) > 1e-3
    with pytest.raises(ValueError, match='grouping'):
        B3.ms_parameters(pg, rows, 'resolved')
    with pytest.raises(ValueError, match='not positive'):
        B3.ms_parameters(np.zeros_like(pg), rows, 'pooled')


def test_ms_blocks_and_rows():
    rng = np.random.default_rng(13)
    n = 3
    nu = rng.uniform(1.0, 2.0, size=(BT, n, n))
    pr = nu * (1 - rng.uniform(0.001, 0.01, size=nu.shape))
    pr[4, 1, 2] = nu[4, 1, 2] * (1 + 1e-9)            # a negative delayed element (noise)
    pg, neg = B3._ms_blocks(nu, pr)
    dl = np.clip(nu - pr, 0.0, None)
    np.testing.assert_array_equal(pg[0, 0], pr[0])
    np.testing.assert_allclose(pg[0, 1], pr[1:].sum(axis=0), rtol=1e-15)
    np.testing.assert_array_equal(pg[1, 0], dl[0])
    np.testing.assert_allclose(pg[1, 1], dl[1:].sum(axis=0), rtol=1e-15)
    assert neg == approx(nu[4, 1, 2] - pr[4, 1, 2], rel=1e-12) and neg < 0
    assert pg[1, 1, 1, 2] >= 0
    nr = rng.uniform(1.0, 2.0, size=(BT, 3, n))
    prr = nr * 0.99
    rows = B3._ms_rows(nr, prr)
    assert rows.shape == (3, 2, n)
    np.testing.assert_allclose(rows[:, 0], prr.sum(axis=0), rtol=1e-15)
    np.testing.assert_allclose(rows[:, 1], nr.sum(axis=0) - prr.sum(axis=0), rtol=1e-15)


def _my_mesh(z, k):
    """per-mesh quantities from the export arrays, by the card's definitions."""
    p = MS_PRE[k]
    if f'{p}bt_nu_fission_mean' in z:
        nu, pr = z[f'{p}bt_nu_fission_mean'], z[f'{p}bt_prompt_nu_fission_mean']
        dl = np.clip(nu - pr, 0.0, None)
        pg = np.stack([np.stack([pr[0], pr[1:].sum(0)]), np.stack([dl[0], dl[1:].sum(0)])])
        nr = z[f'{p}bt_nu_fission_rowmom_mean'].sum(0)
        prr = z[f'{p}bt_prompt_nu_fission_rowmom_mean'].sum(0)
        rows = np.stack([prr, nr - prr], axis=1)
        out = {}
        for g in ('pooled', 'blind'):
            out[g] = ref_params(pg, rows, g)
        return out
    m0 = z[f'{p}nu_fission_mean']
    row = z[f'{p}nu_fission_rowmom_mean']
    s = m0.sum(axis=1) / m0.sum()
    act = s > 0
    K = m0[np.ix_(act, act)] / s[act][None, :]
    wv, vl = np.linalg.eig(K.T)
    i = int(np.argmax(wv.real))
    psi = np.real(vl[:, i])
    k = float(wv[i].real)
    return {'blind': (k, None, float(psi @ row[1][act] / (k * (psi @ row[0][act]))))}


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_ms_analyze_one_export(tmp_path, monkeypatch, small_meshes, tally_set):
    w = World(tmp_path, monkeypatch)
    r = w.run('r', 201, tally_set, var=0.5)
    out = B3.ms_analyze([r.export], tmp_path / 'ana')
    rep = read_json(out)
    assert out.name == 'ms_analysis.json' and rep['aggregate'] is None
    rec = rep['exports'][0]
    assert rec['run_seeds'] == [201] and rec['tally_set'] == tally_set
    assert rec['ms_moment_sum_check']['pass'] is True and rep['all_sum_checks_pass'] is True
    z = _npz(r.export)
    q = {}
    for k in MS_KEYS:
        mine = _my_mesh(z, k)
        got = rec['meshes'][k]
        if 'pooled' in mine:
            for g, (kk, beta, lam) in mine.items():
                assert got[g]['k'] == approx(kk, rel=1e-12), (k, g)
                assert got[g]['beta'] == approx(beta, rel=1e-10), (k, g)
                assert got[g]['lambda_s'] == approx(lam, rel=1e-10), (k, g)
            assert got['beta_resolved'] == got['pooled']['beta']
            assert got['beta_blind'] == got['blind']['beta']
            assert got['lambda_resolved'] == got['pooled']['lambda_s']
            assert got['lambda_blind'] == got['blind']['lambda_s']
            assert got['type_resolved'] is True
        else:
            kk, _, lam = mine['blind']
            assert got['type_resolved'] is False
            assert got['beta_resolved'] is None and got['beta_blind'] is None
            assert got['lambda_resolved'] is None
            assert got['blind']['k'] == approx(kk, rel=1e-12)
            assert got['lambda_blind'] == approx(lam, rel=1e-10)
        q[k] = got
    # steps: Q(second) - Q(first): A->A', R1->R2, R2->R3
    for (a, b), name in zip(B3.MS_STEPS, ("A->A'", 'R1->R2', 'R2->R3')):
        for qq in B3.MS_QUANTITIES:
            st = rec['steps'][name][qq]
            if q[a][qq] is None or q[b][qq] is None:
                assert st == {'step': None, 'rel': None}
            else:
                assert st['step'] == q[b][qq] - q[a][qq]
                assert st['rel'] == approx(q[b][qq] / q[a][qq] - 1, rel=1e-12)
    ifp = B.ifp_kinetics(float(z['ifp_time_num_mean']), float(z['ifp_beta_num_mean']),
                         float(z['ifp_denom_mean']), float(z['k_combined_mean']))
    assert rec['ifp'] == {'beta': ifp['beta'], 'lambda_s': ifp['lambda_s']}


def test_ms_analyze_refusals(tmp_path, monkeypatch, small_meshes):
    w = World(tmp_path, monkeypatch)
    a = w.run('a', 201, 'ms', var=0.5)
    b = w.run('b', 202, 'ms', var=1.5)
    p = w.run('p', 7, 'p3')
    with pytest.raises(ValueError, match='not a mesh'):
        B3.ms_analyze([a.export, p.export], tmp_path / 'o1')
    B3.pool_exports([a.export, b.export], tmp_path / 'pool', write_h5=False)
    with pytest.raises(ValueError, match='run seeds not distinct'):        # A9
        B3.ms_analyze([tmp_path / 'pool', a.export], tmp_path / 'o2')
    c = _copy_export(b.export, tmp_path / 'b_again')
    with pytest.raises(ValueError, match='run seeds not distinct'):
        B3.ms_analyze([b.export, c], tmp_path / 'o3')
    bad = tmp_path / 'ref.json'
    write_json(bad, {'beta': {'mean': 0.007}, 'lambda_s': {'mean': 5e-5, 'se': 1e-7}})
    with pytest.raises(ValueError, match='mean, se'):
        B3.ms_analyze([a.export, b.export], tmp_path / 'o4', bad)
    assert B3.main(['ms-analyze', '--exports', str(a.export), str(p.export), '--out-dir',
                    str(tmp_path / 'o5')]) == 2
    assert not (tmp_path / 'o5' / 'ms_analysis.json').exists()
    assert B3.main(['ms-analyze', '--exports', str(a.export), str(b.export), '--out-dir',
                    str(tmp_path / 'o6')]) == 0
    pooled = B3.ms_analyze([tmp_path / 'pool'], tmp_path / 'o7')
    assert read_json(pooled)['exports'][0]['run_seeds'] == [201, 202]


def test_ms_steps_direction():
    meshes = {k: {q: float(10 * i + j + 1) for j, q in enumerate(B3.MS_QUANTITIES)}
              for i, k in enumerate(MS_KEYS)}
    meshes['R3']['beta_resolved'] = None
    st = B3._ms_steps(meshes)
    assert list(st) == ["A->A'", 'R1->R2', 'R2->R3']
    assert st["A->A'"]['beta_blind']['step'] == meshes['Ap']['beta_blind'] - \
        meshes['A']['beta_blind'] == 10.0
    assert st['R2->R3']['lambda_blind']['step'] == 10.0
    assert st['R1->R2']['lambda_resolved']['rel'] == approx(33 / 23 - 1, rel=1e-15)
    assert st['R2->R3']['beta_resolved'] == {'step': None, 'rel': None}


# --------------------------------------------------------- ms_aggregate (P3m readings)
def _agg_recs(n=5, seed=21):
    rng = np.random.default_rng(seed)
    base = {'beta_resolved': 0.0072, 'beta_blind': 0.0066, 'lambda_resolved': 5.80e-5,
            'lambda_blind': 5.79e-5}
    recs = []
    for r in range(n):
        meshes = {}
        for i, k in enumerate(MS_KEYS):
            meshes[k] = {q: v * (1 + 0.002 * (i - 2) + 0.001 * rng.standard_normal())
                         for q, v in base.items()}
        steps = {}
        for (a, b), name in zip(B3.MS_STEPS, ("A->A'", 'R1->R2', 'R2->R3')):
            steps[name] = {q: {'step': meshes[b][q] - meshes[a][q]} for q in base}
        recs.append({'ifp': {'beta': 0.0071 + 1e-5 * rng.standard_normal(),
                             'lambda_s': 5.75e-5 + 1e-8 * rng.standard_normal()},
                     'meshes': meshes, 'steps': steps})
    return recs


def _ms(v):
    v = np.asarray(v, dtype=float)
    sd = float(v.std(ddof=1))
    return float(v.mean()), sd, sd / math.sqrt(v.size)


def test_ms_aggregate_statistics_and_readings():
    recs = _agg_recs()
    ref = {'beta': {'mean': 0.0071, 'se': 2.0e-6}, 'lambda_s': {'mean': 5.75e-5, 'se': 1e-8}}
    agg = B3.ms_aggregate(recs, ref)
    assert agg['n'] == 5
    for k in MS_KEYS:
        for q in B3.MS_QUANTITIES:
            mean, sd, se = _ms([r['meshes'][k][q] for r in recs])
            a = agg['meshes'][k][q]
            assert (a['n'], a['mean']) == (5, approx(mean, rel=1e-15))
            assert a['sd'] == approx(sd, rel=1e-13)
            assert a['se'] == approx(se, rel=1e-13)
            r = ref['beta' if q.startswith('beta') else 'lambda_s']
            e = mean / r['mean'] - 1
            se_e = math.sqrt((se / r['mean']) ** 2 + (mean * r['se'] / r['mean'] ** 2) ** 2)
            got = agg['E'][k][q]
            assert got['E'] == approx(e, rel=1e-12, abs=1e-15)
            assert got['se_E'] == approx(se_e, rel=1e-12)
            word = ('consistent with IFP' if abs(e) <= 2 * se_e else
                    'differs' if abs(e) > 3 * se_e else 'marginal')
            assert got['reading'] == word
    for name in ("A->A'", 'R1->R2', 'R2->R3'):
        for q in B3.MS_QUANTITIES:
            mean, sd, se = _ms([r['steps'][name][q]['step'] for r in recs])
            a = agg['steps'][name][q]
            assert a['mean'] == approx(mean, rel=1e-12)
            assert a['z'] == approx(mean / se, rel=1e-11)
    for q in B3.MS_QUANTITIES:
        r = ref['beta' if q.startswith('beta') else 'lambda_s']
        v = [(x['meshes']['R1'][q] - x['meshes']['R3'][q]) / r['mean'] for x in recs]
        mean, sd, se = _ms(v)
        assert agg['MS4']['per_quantity'][q]['mean'] == approx(mean, rel=1e-12)
        assert agg['MS4']['per_quantity'][q]['se'] == approx(se, rel=1e-11)
        q2 = np.mean([x['meshes']['R2'][q] for x in recs])
        q3 = np.mean([x['meshes']['R3'][q] for x in recs])
        rr = 20 / 14                                   # h(R2)/h(R3) = (52/14)/(52/20)
        for p in (1, 2):
            assert agg['MS5']['per_quantity'][q][f'p{p}'] == approx(
                q3 + (q3 - q2) / (rr ** p - 1), rel=1e-12)
    assert agg['MS5']['h_ratio_R2_over_R3'] == approx(20 / 14, rel=1e-15)
    assert B3.ms_aggregate(recs, None).get('E') is None


@pytest.mark.parametrize('ratio,word', [(1.5, 'consistent with IFP'), (2.5, 'marginal'),
                                        (3.5, 'differs'), (-2.5, 'marginal'),
                                        (-3.5, 'differs'), (0.0, 'consistent with IFP')])
def test_ms_reading_thresholds(ratio, word):
    assert B3._ms_reading(ratio * 1e-3, 1e-3) == word
    assert B3._ms_reading(None, 1e-3) is None and B3._ms_reading(1.0, None) is None


def _ms3_recs(step_rel, spread, q3=0.0072):
    """five replicas whose R2->R3 step of beta_resolved has mean step_rel * Q(R3)."""
    recs = _agg_recs()
    dev = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) * spread
    for r, dv in zip(recs, dev):
        r['meshes']['R3']['beta_resolved'] = q3
        st = step_rel * q3 + dv
        r['meshes']['R2']['beta_resolved'] = q3 - st
        r['steps']['R2->R3']['beta_resolved'] = {'step': st}
    return recs


@pytest.mark.parametrize('step_rel,spread,ok', [
    (0.002497, 0.002 * 0.0072, True),       # within 0.25 % of Q(R3) (not of Q(R2)), < 2 se
    (0.0026, 0.002 * 0.0072, False),        # above 0.25 % of Q(R3)
    (0.0010, 1e-9, False),                  # tiny se: |step| > 2 paired se
    (0.0, 1e-9, True)])
def test_ms3_converged_at_r3(step_rel, spread, ok):
    recs = _ms3_recs(step_rel, spread)
    agg = B3.ms_aggregate(recs, {'beta': {'mean': 0.0071, 'se': 2e-6},
                                 'lambda_s': {'mean': 5.75e-5, 'se': 1e-8}})
    m = agg['MS3']['per_quantity']['beta_resolved']
    mean, sd, se = _ms([r['steps']['R2->R3']['beta_resolved']['step'] for r in recs])
    assert m['step_mean'] == approx(mean, rel=1e-12, abs=1e-18)
    assert m['paired_se'] == approx(se, rel=1e-10)
    assert m['converged_at_R3'] is ok


# --------------------------------------------------------- item 4: --subset-sites
@pytest.fixture
def stub_io(monkeypatch):
    """empty openmc and h5py modules: the option refusals come before any use of them."""
    for name in ('openmc', 'h5py'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))


def ref_subset(n, k, seed, sha):
    keys = [hashlib.sha256(f'{seed}:{sha}:{j}'.encode()).digest() for j in range(n)]
    return sorted(sorted(range(n), key=lambda j: keys[j])[:k])


@pytest.mark.parametrize('n,k,seed', [(50, 10, 901), (37, 37, 0), (5, 1, 902), (1000, 999, 7)])
def test_subset_indices_rule(n, k, seed):
    sha = sha_bytes(f'file {n}'.encode())
    got = TC.subset_indices(n, k, seed, sha)
    assert got.dtype == np.int64 and got.tolist() == ref_subset(n, k, seed, sha)
    assert len(set(got.tolist())) == k and np.all(np.diff(got) > 0)
    assert np.array_equal(TC.subset_indices(n, k, seed, sha), got)     # D-4


def test_subset_indices_depend_on_seed_and_file():
    sha, sha2 = sha_bytes(b'a'), sha_bytes(b'b')
    a = TC.subset_indices(200, 20, 901, sha)
    assert not np.array_equal(a, TC.subset_indices(200, 20, 902, sha))
    assert not np.array_equal(a, TC.subset_indices(200, 20, 901, sha2))
    for bad in ((5, 6), (5, 0), (5, -1)):
        with pytest.raises(ValueError, match='subset-sites'):
            TC.subset_indices(bad[0], bad[1], 1, sha)


@pytest.mark.parametrize('kw,match', [
    ({'subset_sites': 5, 'from_source_points': ['x'], 'subset_seed': None}, 'go together'),
    ({'subset_sites': 5, 'from_source_points': None, 'subset_seed': 1}, 'go together'),
    ({'subset_sites': None, 'from_source_points': ['x'], 'subset_seed': 1}, 'go together'),
    ({'subset_sites': 5, 'from_source_points': ['x'], 'subset_seed': 1}, 'needs --source-exports'),
    ({'subset_sites': 5, 'from_source_points': ['x'], 'subset_seed': 1, 'source_exports': ['e'],
      'source_points': ['y']}, 'exclusive'),
    ({'subset_sites': 5, 'from_source_points': ['x'], 'subset_seed': 1, 'source_exports': ['e'],
      'born': 'prompt'}, 'born'),
    ({'subset_sites': 5, 'from_source_points': ['x'], 'subset_seed': -1,
      'source_exports': ['e']}, 'subset-seed'),
    ({'subset_sites': 5, 'from_source_points': ['x'], 'subset_seed': True,
      'source_exports': ['e']}, 'subset-seed'),
    ({'subset_sites': 0, 'from_source_points': ['x'], 'subset_seed': 1,
      'source_exports': ['e']}, 'subset-sites')])
def test_subset_option_refusals(tmp_path, stub_io, kw, match):
    out = tmp_path / 'fs'
    with pytest.raises(ValueError, match=match):
        TC.ce_fs_generate(None if 'source_exports' in kw else ['e'], out, particles=10,
                          batches=2, seed=9, birth_inheritance='on', build_name='necluster',
                          **kw)
    assert not out.exists()


def test_subset_cli_refusal_exit_2(tmp_path, stub_io, capsys):
    base = ['fixed-source', 'generate', '--out-dir', str(tmp_path / 'o'), '--particles', '10',
            '--batches', '2', '--seed', '9', '--birth-inheritance', 'on', '--build', 'necluster',
            '--source-exports', str(tmp_path / 'e')]
    assert TC.main(base + ['--subset-sites', '5', '--from-source-points', f'x={"0" * 64}']) == 2
    assert 'go together' in capsys.readouterr().err
    assert not (tmp_path / 'o').exists()


# --------------------------------------------------------- item 5: FP statistics, W1-W6
def test_fp_constants_as_the_card_states():
    assert TC.FP_N_RUNS == 8 and TC.FP_T_CRIT == 2.365 and TC.B95_T == 3.182
    assert TC.FP_D_P7C == 0.00970 and TC.FP_SIGMA_P7C == 0.00064 and TC.FP_SE_OLD == 0.00151
    assert TC.B95_MAX == 0.0030 and TC.W_Z_POP == 2.0 and TC.W_Z_PARTLY == 3.0
    assert (0.00941 + 0.01000) / 2 == approx(TC.FP_D_P7C, abs=5e-6)     # F19


def test_t_stat_crit_inclusive_and_judged_n():
    v = [0.011, 0.008, 0.012, 0.009, 0.010, 0.013, 0.007, 0.010]
    a = np.asarray(v)
    t = a.mean() / (a.std(ddof=1) / math.sqrt(8))
    r = TC._t_stat_crit(v, 2.365, 8)
    assert r['t'] == approx(t, rel=1e-14) and r['significant'] is True
    assert TC._t_stat_crit(v, r['t'], 8)['significant'] is True                    # >=
    assert TC._t_stat_crit(v, math.nextafter(r['t'], math.inf), 8)['significant'] is False
    assert TC._t_stat_crit(v[:7], 2.365, 8)['significant'] is None
    assert TC._t_stat_crit(v[:7], 2.365, 8)['t_crit'] is None


def _M(rng, t, scale=1.0, n=4):
    m0 = rng.uniform(0.5, 1.5, size=(n, n)) * scale
    m1 = m0 * t * (1 + 0.01 * rng.uniform(-1, 1, size=(n, n)))
    m2 = m0 * t * t
    return np.stack([m0, m1, m2])


def _fs_kernel(d: Path, M, Ms, glob_factor=1.01, mesh_key='R1'):
    d.mkdir(parents=True)
    g = [M[0].sum() * glob_factor, M[1].sum() * glob_factor ** 2, M[2].sum()]
    np.savez(d / TC.CE_FS_NPZ, M_mean=M, M_std=Ms, global_moments_mean=np.asarray(g),
             global_moments_std=np.asarray([1e-4, 1e-9, 0.0]))
    write_json(d / 'manifest.json', {'mesh_key': mesh_key})
    return d


def _eig_export(d: Path, M, rng):
    d.mkdir(parents=True)
    f = 0.9 + 0.05 * rng.uniform(size=M.shape)
    bt = np.stack([M * f * np.array([1.0, 1.003, 1.0])[:, None, None]]
                  + [M * (1 - f) / 6] * 6)
    np.savez(d / B.NPZ, r1_nu_fission_mom_mean=M, r1_bt_nu_fission_mom_mean=bt)
    write_json(d / 'manifest.json', {'meshes': {'R1': {'dims': [2, 2, 1]}}})
    return d


def _fp_world(tmp, n_fp=8, spread=0.004, se_scale=1.0, seed=31):
    rng = np.random.default_rng(seed)
    fp, truth = [], []
    for k in range(n_fp):
        t = 5.78e-5 * (1 + spread * rng.standard_normal())
        M = _M(rng, t)
        Ms = np.abs(M) * 1e-3 * se_scale
        fp.append(_fs_kernel(tmp / f'fp{k}', M, Ms))
        truth.append((M, Ms))
    eig, ets = [], []
    for r in range(3):
        M = _M(rng, 5.73e-5 * (1 + 0.002 * r), scale=1.0 + 2.0 * r)
        eig.append(_eig_export(tmp / f'eig{r}', M, rng))
        ets.append(M[1].sum() / M[0].sum())
    return fp, truth, eig, float(np.mean(ets))


def _ref_fp(truth, t_eig):
    T, se = [], []
    for M, Ms in truth:
        n1, n0 = M[1].sum(), M[0].sum()
        s1, s0 = math.sqrt((Ms[1] ** 2).sum()), math.sqrt((Ms[0] ** 2).sum())
        T.append(n1 / n0)
        se.append(abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2))
    x = np.array(T) / t_eig
    se_rel = np.array(se) / t_eig
    var = float(x.var(ddof=1))
    sd_pop2 = max(var - float(np.mean(se_rel ** 2)), 0.0)
    z = 0.00970 / math.sqrt(sd_pop2 + 0.00064 ** 2 + 0.00151 ** 2)
    y = x - 1
    t = y.mean() / (y.std(ddof=1) / math.sqrt(y.size))
    return x, se_rel, var, sd_pop2, z, t


@pytest.mark.parametrize('spread,se_scale,floored', [(0.004, 1.0, False), (1e-5, 30.0, True)])
def test_fp_statistics(tmp_path, spread, se_scale, floored):
    fp, truth, eig, t_eig = _fp_world(tmp_path, spread=spread, se_scale=se_scale)
    pin = lambda d: Path(d).resolve()                       # noqa: E731
    rec = TC.fp_statistics(fp, eig, pin)
    x, se_rel, var, sd_pop2, z, t = _ref_fp(truth, t_eig)
    assert rec['T_EIG']['mean'] == approx(t_eig, rel=1e-14)
    np.testing.assert_allclose(rec['x'], x, rtol=1e-14)
    np.testing.assert_allclose(rec['se_hist_rel'], se_rel, rtol=1e-12)
    assert rec['var_x'] == approx(var, rel=1e-10)
    assert (rec['sd_pop2'] == 0.0) is floored
    assert rec['sd_pop2'] == approx(sd_pop2, rel=1e-9, abs=1e-18)
    assert rec['z_pop'] == approx(z, rel=1e-10)
    assert rec['t_FP']['t'] == approx(t, rel=1e-10)
    assert rec['t_FP']['significant'] is bool(abs(t) >= 2.365)
    assert rec['t_FP']['t_crit'] == 2.365


def test_fp_statistics_needs_r1_and_eight_runs(tmp_path):
    fp, truth, eig, _ = _fp_world(tmp_path, n_fp=7)
    pin = lambda d: Path(d).resolve()                       # noqa: E731
    rec = TC.fp_statistics(fp, eig, pin)
    assert rec['t_FP']['significant'] is None and rec['t_FP']['n'] == 7
    rng = np.random.default_rng(1)
    a = _fs_kernel(tmp_path / 'fpA', _M(rng, 5.7e-5), np.ones((3, 4, 4)) * 1e-6, mesh_key='A')
    with pytest.raises(ValueError, match='not R1'):
        TC.fp_statistics([a], eig, pin)
    with pytest.raises(ValueError, match='eig_reference'):
        TC.fp_statistics(fp, [], pin)


def _read(word, **kw):
    return dict({'word': word}, **kw)


def _fp(z, sig):
    return {'z_pop': z, 't_FP': {'t': 1.0, 'significant': sig}, 'runs': [0] * 8}


O_SMALL = {'values': [0.0010, -0.0005, 0.0008, 0.0002]}        # B95 well below 0.30 %


def _b95(v):
    v = np.asarray(v)
    return abs(v.mean()) + 3.182 * v.std(ddof=1) / 2


@pytest.mark.parametrize('reading,fp,fsm,q,d3,word,stop,partly', [
    (_read('R-A'), _fp(1.5, False), None, None, None, 'W1', False, False),
    (_read('R-A'), _fp(2.0, False), None, {'z': 2.5}, {'z': 3.0}, 'W1', False, False),
    (_read('R-A'), _fp(1.5, True), None, None, None, 'W3', False, False),
    (_read('R-A'), _fp(2.0, True), None, None, None, 'W3', False, False),
    (_read('R-A'), _fp(1.5, True), None, None, {'z': 2.1}, 'W2', False, False),
    (_read('R-A'), _fp(2.5, False), None, {'z': 2.1}, None, 'W2', False, True),
    (_read('R-A'), _fp(2.5, False), None, {'z': 2.0}, {'z': 2.0}, 'W3', False, True),
    (_read('R-A'), _fp(3.0, False), None, None, None, 'W3', False, True),
    (_read('R-A'), _fp(3.1, False), None, None, None, 'W3', False, False),
    (_read('R-A'), _fp(-2.5, False), None, None, None, 'W3', False, True),
    (_read('R-B'), None, None, None, None, 'W4', True, None),
    (_read('R-D'), None, None, None, None, 'W6', True, None),
    (_read('R-C'), None, {'significant': False}, None, None, 'W5', False, None),
    (_read('R-C'), None, {'significant': True}, None, None, 'W6', True, None),
    (_read('R-C'), None, None, None, None, None, None, None),
    (_read('R-A'), None, None, None, None, None, None, None),
    (_read('R-A'), {'z_pop': 1.0, 't_FP': {'significant': None}}, None, None, None, None,
     None, None),
    (_read(None, reason='O not judged'), _fp(1.0, False), None, None, None, None, None,
     None)])
def test_offset_word_table(reading, fp, fsm, q, d3, word, stop, partly):
    w = TC.offset_word(reading, O_SMALL, fp, fsm, q, d3)
    assert w['word'] == word and w['stop'] == stop
    assert w['B95'] == approx(_b95(O_SMALL['values']), rel=1e-14)
    if partly is not None:
        assert w['partly'] is partly and w['candidate'] == word


@pytest.mark.parametrize('values,ok', [([0.0010, -0.0005, 0.0008, 0.0002], True),
                                       ([-0.0020, -0.0022, -0.0018, -0.0021], True),
                                       ([-0.0029, -0.0028, -0.0030, -0.0027], False),
                                       ([0.004, -0.004, 0.004, -0.004], False)])
def test_offset_word_b95_bound(values, ok):
    b95 = _b95(values)
    assert bool(b95 <= 0.0030) is ok
    w = TC.offset_word(_read('R-A'), {'values': values}, _fp(1.0, False), None, None, None)
    assert w['B95'] == approx(b95, rel=1e-14)
    assert w['candidate'] == 'W1'
    assert (w['word'], w['stop']) == (('W1', False) if ok else (None, True))
    w = TC.offset_word(_read('R-A'), {'values': values[:3]}, _fp(1.0, False), None, None, None)
    assert w['B95'] is None and w['word'] is None and w['stop'] is True


# --------------------------------------------------------- offset-report with fp and fsm
def _ratio_sigma(n1, s1, n0, s0):
    return abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2)


def _offset_cfg(tmp, with_fp=True, with_fsm=True):
    rng = np.random.default_rng(41)
    groups = []
    for j in range(4):
        eig = [_eig_export(tmp / f'g{j}' / f'eig{r}', _M(rng, 5.73e-5 * (1 + 0.003 * r),
                                                         scale=1 + r), rng) for r in range(2)]
        fs = [_fs_kernel(tmp / f'g{j}' / f'fs{r}', _M(rng, 5.735e-5 * (1 + 0.001 * j)),
                         np.ones((3, 4, 4)) * 1e-6) for r in range(2)]
        g = {'name': f'G{j + 1}', 'eig': [str(x) for x in eig], 'fs': [str(x) for x in fs]}
        if with_fsm:
            g['fsm'] = [str(_fs_kernel(tmp / f'g{j}' / 'fsm', _M(rng, 5.74e-5),
                                       np.ones((3, 4, 4)) * 1e-6))]
        groups.append(g)
    cfg = {'groups': groups, 'eigen_slice': 'type-blind', 'label': 'synthetic'}
    truth = None
    if with_fp:
        fp, truth, eig, t_eig = _fp_world(tmp / 'fp')
        cfg['fp'] = {'runs': [str(x) for x in fp], 'eig_reference': [str(x) for x in eig]}
        truth = (truth, t_eig)
    return cfg, truth


def test_offset_report_with_fp_and_fsm(tmp_path):
    cfg, truth = _offset_cfg(tmp_path / 'w')
    write_json(tmp_path / 'cfg.json', cfg)
    out = TC.offset_report(tmp_path / 'cfg.json', tmp_path / 'rep')
    rep = read_json(out)
    x, *_ , z, t = _ref_fp(*truth)
    assert rep['FP']['z_pop'] == approx(z, rel=1e-10)
    np.testing.assert_allclose(rep['FP']['x'], x, rtol=1e-14)
    assert rep['phase_p1d'] == 'TFM-C H-P1d'
    # FSM: T_FSM = sum of global M1 / sum of global M0 per group, against T_EIG
    vals = []
    for g, gr in zip(cfg['groups'], rep['groups']):
        with np.load(Path(g['fsm'][0]) / TC.CE_FS_NPZ) as zz:
            gm = zz['global_moments_mean']
        t_fsm = gm[1] / gm[0]
        assert gr['T_FSM_s'] == approx(t_fsm, rel=1e-14)
        vals.append(t_fsm / gr['T_EIG_s'] - 1)
    assert rep['FSM']['values'] == approx(vals, rel=1e-13)
    w = rep['word']
    assert w['word'] == TC.offset_word(rep['reading'], rep['statistics']['O'], rep['FP'],
                                       rep['FSM'], rep['Q_build'], rep['D3'])['word']
    assert 'B95' in w


def test_offset_report_without_fp_keeps_p1a_keys(tmp_path):
    cfg, _ = _offset_cfg(tmp_path / 'w', with_fp=False, with_fsm=False)
    write_json(tmp_path / 'cfg.json', cfg)
    rep = read_json(TC.offset_report(tmp_path / 'cfg.json', tmp_path / 'rep'))
    assert not {'FP', 'FSM', 'word', 'phase_p1d'} & set(rep)
    assert all('T_FSM_s' not in g and 'fsm' not in g for g in rep['groups'])
    bad = dict(cfg, fp={'runs': ['x']})
    write_json(tmp_path / 'bad.json', bad)
    assert TC.main(['offset-report', '--config', str(tmp_path / 'bad.json'), '--out-dir',
                    str(tmp_path / 'rep2')]) == 2
    bad = dict(cfg, fp={'runs': ['x'], 'eig_reference': ['y'], 'extra': 1})
    write_json(tmp_path / 'bad2.json', bad)
    assert TC.main(['offset-report', '--config', str(tmp_path / 'bad2.json'), '--out-dir',
                    str(tmp_path / 'rep3')]) == 2
    for key in ('fsm', 'extra', 'word'):              # root keys: only fp is new
        write_json(tmp_path / f'bad_{key}.json', dict(cfg, **{key: 1}))
        assert TC.main(['offset-report', '--config', str(tmp_path / f'bad_{key}.json'),
                        '--out-dir', str(tmp_path / f'rep_{key}')]) == 2


# --------------------------------------------------------- item 6: mg-reference
W_GRID = np.logspace(-2, 4, 61)
MG_TERMS = {'transport_minus_diffusion': ('continuous_transport', 'continuous_diffusion'),
            'tfm_mesh_term': ('series_exact', 'continuous_transport'),
            'kernel_form': ('series_two_moment', 'series_exact'),
            'fv_dx2_term': ('continuous_diffusion', 'fv')}


def _mg_record(tmp: Path, w=W_GRID, R=6, D=3, seed=51):
    rng = np.random.default_rng(seed)
    camp = tmp / 'campaign'
    camp.mkdir(parents=True)
    (camp / 'campaign.json').write_text('{"campaign": "V8"}\n')
    g = tmp / 'gates'
    g.mkdir()
    arrays, reports = {}, {}
    W = w.size
    for mk in ('X20', 'X50'):
        p = f'v8_{mk}_'
        base = (rng.standard_normal((W, D, 1)) + 1j * rng.standard_normal((W, D, 1))) \
            * (1 + np.arange(W))[:, None, None]
        comps = {'continuous_transport': base,
                 'continuous_diffusion': base * (1 + 0.01 * rng.standard_normal(base.shape)),
                 'series_exact': base * (1 + 0.02 * rng.standard_normal(base.shape)),
                 'series_two_moment': base * (1 + 0.03 * rng.standard_normal(base.shape)),
                 'fv': base * (1 + 0.04 * rng.standard_normal(base.shape))}
        K = base[None] * (1 + 0.05 * (rng.standard_normal((R,) + base.shape)
                                      + 1j * rng.standard_normal((R,) + base.shape)))
        for c, v in comps.items():
            arrays[p + c] = v
        arrays[p + 'K'] = K
        mean = K.mean(axis=0)
        se = np.sqrt((np.abs(K - mean) ** 2).sum(axis=0) / (R - 1)) / math.sqrt(R)
        arrays[p + 'unc_K_mean'] = mean
        arrays[p + 'unc_K_se'] = se
        dec, dse = {}, {}
        for t, (a, b) in MG_TERMS.items():
            arrays[p + t] = comps[a] - comps[b]
            dec[t] = float(np.abs(comps[a] - comps[b]).max())
            dse[t] = float((np.abs(comps[a] - comps[b]) / se).max())
        reports[mk] = {'decomposition_max_abs': dec, 'decomposition_max_over_se': dse}
    np.savez(g / 'gates_arrays.npz', **arrays)
    write_json(g / 'gates.json', {'campaign': 'V8', 'axes': ['omega', 'detector', 'mode'],
                                  'omega_rad_per_s': [float(x) for x in w], 'reports': reports})
    write_json(g / 'manifest.json', {
        'phase': TC.GATES_PHASE, 'campaign': 'V8',
        'outputs': {'gates.json': sha_file(g / 'gates.json'),
                    'gates_arrays.npz': sha_file(g / 'gates_arrays.npz')},
        'inputs': {'campaign': {'path': str(camp / 'campaign.json'),
                                'sha256': sha_file(camp / 'campaign.json')}}})
    return g, camp, arrays


def _bands_by_index(W):
    """decade bands of logspace(-2, 4, 61) by index: i // 10, the last point closing the
    last band."""
    out = {}
    for i in range(W):
        a = min(i // 10, 5) - 2
        out.setdefault(f'1e{a:+d}..1e{a + 1:+d}', []).append(i)
    return out


def test_mg_reference_synthetic(tmp_path):
    g, camp, arr = _mg_record(tmp_path)
    rep = read_json(TC.mg_reference(g, camp, tmp_path / 'out'))
    bands = _bands_by_index(61)
    assert set(rep['bands']) == set(bands)
    assert [len(v) for v in bands.values()] == [10, 10, 10, 10, 10, 11]
    for name, idx in bands.items():
        assert rep['bands'][name] == [float(W_GRID[idx[0]]), float(W_GRID[idx[-1]])]
    assert rep['D5']['pass'] is True and rep['D5']['max_rel_diff'] == 0.0
    assert rep['D5']['rtol'] == 1e-12
    for mk in ('X20', 'X50'):
        p = f'v8_{mk}_'
        K = arr[p + 'K']
        R = K.shape[0]
        mean = K.mean(axis=0)
        se = np.sqrt((np.abs(K - mean) ** 2).sum(axis=0) / (R - 1)) / math.sqrt(R)
        m = rep['meshes'][mk]
        assert m['replicas'] == R
        assert m['stored_mean_max_abs_diff'] <= 1e-15 * np.abs(mean).max()
        assert m['stored_se_max_abs_diff'] <= 1e-15 * se.max()
        assert m['decomposition_term_arrays_max_abs_diff'] == {t: 0.0 for t in MG_TERMS}
        assert m['decomposition_rel_diff'] == {t: 0.0 for t in MG_TERMS}
        for t, (a, b) in MG_TERMS.items():
            assert m['decomposition_max_over_se_recomputed'][t] == approx(
                float((np.abs(arr[p + a] - arr[p + b]) / se).max()), rel=1e-12)
        for which, x in (('vs_continuous_transport', arr[p + 'continuous_transport']),
                         ('vs_continuous_diffusion', arr[p + 'continuous_diffusion'])):
            d = np.abs(mean - x)
            for name, idx in list(bands.items()) + [('all', list(range(61)))]:
                v = m[which][name]
                assert v['max_abs_diff'] == approx(d[idx].max(), rel=1e-14)
                assert v['rel_to_band_absmax'] == approx(
                    d[idx].max() / np.abs(x[idx]).max(), rel=1e-14)
                assert v['rel_to_grid_absmax'] == approx(
                    d[idx].max() / np.abs(x).max(), rel=1e-14)
                assert v['max_over_se'] == approx((d[idx] / se[idx]).max(), rel=1e-12)
                assert v['n_points'] == len(idx) * K.shape[2]


def test_mg_reference_band_tolerance_and_negative_response(tmp_path):
    w = np.array([0.5, 0.9, np.nextafter(1.0, 0.0), 3.0, 9.0, np.nextafter(100.0, 0.0), 300.0])
    g, camp, arr = _mg_record(tmp_path, w=w)
    rep = read_json(TC.mg_reference(g, camp, tmp_path / 'out'))
    # floor(log10(w) + 1e-9): the point a hair below 1 and 100 joins the next band; the last
    # point closes the last band
    assert rep['bands'] == {'1e-1..1e+0': [0.5, 0.9], '1e+0..1e+1': [float(w[2]), 9.0],
                            '1e+2..1e+3': [float(w[5]), 300.0]}
    # a grid ending on a decade: that point closes the band below it
    g2, c2, _ = _mg_record(tmp_path / 'b', w=np.array([0.2, 3.0, 40.0, 100.0]))
    rep = read_json(TC.mg_reference(g2, c2, tmp_path / 'out2'))
    assert rep['bands'] == {'1e-1..1e+0': [0.2, 0.2], '1e+0..1e+1': [3.0, 3.0],
                            '1e+1..1e+2': [40.0, 100.0]}


@pytest.mark.parametrize('case,match', [
    ('gates_json', 'sha256'), ('npz', 'sha256'), ('campaign', 'not the campaign'),
    ('phase', 'not a V8'), ('campaign_v7', 'not a V8'), ('axes', 'axes'),
    ('shape', 'array shapes')])
def test_mg_reference_refusals_exit_2(tmp_path, case, match):
    g, camp, _ = _mg_record(tmp_path)
    if case == 'gates_json':
        (g / 'gates.json').write_text((g / 'gates.json').read_text() + ' ')
    elif case == 'npz':
        (g / 'gates_arrays.npz').write_bytes((g / 'gates_arrays.npz').read_bytes() + b'\0')
    elif case == 'campaign':
        (camp / 'campaign.json').write_text('{"campaign": "V7"}\n')
    elif case in ('phase', 'campaign_v7'):
        man = read_json(g / 'manifest.json')
        man.update({'phase': 'TFM-C P6a'} if case == 'phase' else {'campaign': 'V7'})
        write_json(g / 'manifest.json', man)
    elif case == 'shape':          # X_D of one detector: numpy would broadcast it silently
        with np.load(g / 'gates_arrays.npz') as z:
            d = {k: z[k] for k in z.files}
        d['v8_X50_continuous_diffusion'] = d['v8_X50_continuous_diffusion'][:, :1]
        np.savez(g / 'gates_arrays.npz', **d)
        man = read_json(g / 'manifest.json')
        man['outputs']['gates_arrays.npz'] = sha_file(g / 'gates_arrays.npz')
        write_json(g / 'manifest.json', man)
    else:
        gj = read_json(g / 'gates.json')
        gj['axes'] = ['omega', 'mode', 'detector']
        write_json(g / 'gates.json', gj)
        man = read_json(g / 'manifest.json')
        man['outputs']['gates.json'] = sha_file(g / 'gates.json')
        write_json(g / 'manifest.json', man)
    with pytest.raises(ValueError, match=match):
        TC.mg_reference(g, camp, tmp_path / 'out')
    assert TC.main(['mg-reference', '--gates-dir', str(g), '--campaign-dir', str(camp),
                    '--out-dir', str(tmp_path / 'out2')]) == 2
    assert not (tmp_path / 'out2' / 'mg_reference.json').exists()


def test_mg_reference_cli_and_refuses_an_existing_output(tmp_path):
    g, camp, _ = _mg_record(tmp_path)
    args = ['mg-reference', '--gates-dir', str(g), '--campaign-dir', str(camp), '--out-dir',
            str(tmp_path / 'out')]
    assert TC.main(args) == 0
    assert TC.main(args) == 2


# --------------------------------------------------------- fix round 1 (review r1)
# REV-1acb8d6-02: the export memory estimate, 24 B x n_results + 80 B x n_results of the largest
# tally + 3e9 B (calibrated on the verifier's c01 export peaks: p3bt 8.675e9, ms-r3blind
# 15.25e9, ms 93.15e9 B); c01 node memory 262,989,064 kB (card F16).
MEASURED_EXPORT_PEAK = {'p3bt': 8_675_131_392, 'ms-r3blind': 15_254_507_520, 'ms': 93_151_870_976}
C01_NODE_BYTES = 262_989_064 * 1024


def _my_export_estimate(tm):
    per = tm['per_tally']
    n_all = sum(v['n_results'] for v in per.values())
    n_big = max(v['n_results'] for v in per.values())
    return n_all, n_big, 24 * n_all + 80 * n_big + 3_000_000_000


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_export_memory_estimate_in_the_ms_spec(tally_set):
    s = _spec(seed=201, budget='h-2.5e4', tally_set=tally_set)
    tm = s['tally_memory']
    n_all, n_big, want = _my_export_estimate(tm)
    assert tm['n_results'] == n_all
    e = tm['export_peak_estimate']
    assert (e['bytes'], e['n_results'], e['largest_n_results']) == (want, n_all, n_big)
    assert e['largest_tally'] == ('ms_bt_R3' if tally_set == 'ms' else 'ms_bt_R2')
    assert n_big == (7 * 8000 ** 2 * 2 if tally_set == 'ms' else 7 * 2744 ** 2 * 2)
    # an estimate above every measured peak, within 10 % of it
    assert MEASURED_EXPORT_PEAK[tally_set] < want < 1.10 * MEASURED_EXPORT_PEAK[tally_set]
    assert B3.NODE_MEMORY_BYTES == {'necluster': C01_NODE_BYTES}
    assert e['node_memory_bytes'] == {'necluster': C01_NODE_BYTES}
    assert e['fits_node'] == {'necluster': True}
    assert e['concurrent_exports_per_node'] == {'necluster': C01_NODE_BYTES // want}
    assert e['concurrent_exports_per_node']['necluster'] == (2 if tally_set == 'ms' else 16)
    # the budget does not change the tallies, so neither the estimate
    assert _spec(seed=1001, budget='h-pilot-1e5', tally_set=tally_set)['tally_memory'][
        'export_peak_estimate']['bytes'] == want


def test_export_memory_estimate_p3bt_and_the_node_bound(monkeypatch):
    tm = B3.eigen_spec(DECK, 7, dict(B.BUDGET_DEFAULT), tally_set='p3bt')['tally_memory']
    assert 'export_peak_estimate' not in tm
    _, _, want = _my_export_estimate(tm)
    e = B3.export_memory_estimate(tm)
    assert e['bytes'] == want
    assert MEASURED_EXPORT_PEAK['p3bt'] < want < 1.10 * MEASURED_EXPORT_PEAK['p3bt']
    for node, fits in ((want, True), (want - 1, False), (want + 1, True)):
        monkeypatch.setattr(B3, 'NODE_MEMORY_BYTES', {'x': node})
        e = B3.export_memory_estimate(tm)
        assert e['fits_node'] == {'x': fits} and e['concurrent_exports_per_node'] == {
            'x': node // want}


@pytest.mark.parametrize('tally_set', ['ms', 'ms-r3blind'])
def test_eigen_replica_refuses_an_export_above_the_node(tmp_path, monkeypatch, tally_set):
    monkeypatch.setattr(B3, 'NODE_MEMORY_BYTES', {'necluster': 1_000_000_000})
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='export memory estimate .* exceeds the necluster node'):
        TC.eigen_replica_generate(DECK, 201, tmp_path / 'no-ref', 'on', out,
                                  build_name='necluster', tally_set=tally_set, budget='h-2.5e4')
    assert not out.exists()
    assert TC.main(['eigen-replica', 'generate', '--deck-dir', str(DECK), '--seed', '201',
                    '--reference-run-dir', str(tmp_path / 'no-ref'), '--birth-inheritance', 'on',
                    '--build', 'necluster', '--tally-set', tally_set, '--budget', 'h-2.5e4',
                    '--out-dir', str(out)]) == 2
    assert not out.exists()


def test_export_memory_warning_does_not_refuse(tmp_path, monkeypatch, small_meshes, capsys):
    s = _spec(tally_set='ms')
    monkeypatch.setattr(B3, '_mem_available', lambda: 1)
    assert B3._warn_export_memory(s) is None
    assert 'export memory estimate' in capsys.readouterr().err
    monkeypatch.setattr(B3, '_mem_available', lambda: 10 ** 15)
    B3._warn_export_memory(s)
    assert capsys.readouterr().err == ''
    monkeypatch.setattr(B3, '_mem_available', lambda: 1)
    B3._warn_export_memory(B3.eigen_spec(DECK, 7, dict(B.BUDGET_DEFAULT), tally_set='p3bt'))
    assert capsys.readouterr().err == ''                  # no estimate outside the ms sets
    w = World(tmp_path, monkeypatch)
    r = w.run('r', 201, 'ms')                              # the export warns and completes
    assert 'export memory estimate' in capsys.readouterr().err
    assert (r.export / 'manifest.json').is_file()


def test_run_memory_records_the_callers_own_peak(tmp_path, monkeypatch, small_meshes):
    """REV-1acb8d6-03: RUSAGE_SELF read before the run (the fork high-water caveat)."""
    w = World(tmp_path, monkeypatch)
    state = {'self': 1000, 'children': 5000}
    real = B3.resource.getrusage

    def fake(who):
        if who == B3.resource.RUSAGE_SELF:
            return types.SimpleNamespace(ru_maxrss=state['self'])
        if who == B3.resource.RUSAGE_CHILDREN:
            return types.SimpleNamespace(ru_maxrss=state['children'])
        return real(who)
    orig_run = w._fake_run

    def run_and_grow(*a, **k):
        state['self'] = 777_777                              # the caller grows during the run
        return orig_run(*a, **k)
    monkeypatch.setattr(B3.resource, 'getrusage', fake)
    monkeypatch.setattr(B, 'run', run_and_grow)
    w.run('r', 7, 'p3')
    mem = read_json(tmp_path / 'r' / 'run' / 'run_memory.json')
    scale = 1 if sys.platform == 'darwin' else 1024
    assert mem['ru_maxrss_self_at_run_start_bytes'] == 1000 * scale
    assert mem['ru_maxrss_raw'] == 5000
    assert 'REV-1acb8d6-03' in mem['method'] and 'high-water' in mem['method']


# REV-1acb8d6-04: birth inheritance per run from the statepoint attribute, the spec's
# settings_opt_in and the replica record; the sources must agree, all runs equal, none unknown
def _bi_run(tmp, name, *, attrs=('git_sha1',), sp_value=None, spec_bi=None, rep_bi=None):
    d = tmp / name
    d.mkdir(parents=True)
    man = {'statepoint_metadata': {'attributes_present': list(attrs)}}
    if sp_value is not None:
        sp = d / 'statepoint.h5'
        sp.write_bytes(b'sp')
        man['statepoint'] = str(sp)
    if spec_bi is not None:
        spec = d / 'tfm_b_spec.json'
        write_json(spec, {'settings_opt_in': {'birth_inheritance': spec_bi}})
        man['spec'] = {'path': str(spec), 'sha256': sha_file(spec)}
    return {'dir': d, 'manifest': man,
            'replica_record': None if rep_bi is None else {'birth_inheritance': rep_bi},
            '_sp_value': sp_value}


@pytest.fixture
def stub_h5_attrs(monkeypatch):
    """h5py stub: File(path).attrs holds secondary_birth_inheritance from a side table."""
    table = {}

    class F(dict):
        def __init__(self, path, mode='r'):
            self.attrs = table.get(str(Path(path).resolve()), {})

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    mod = types.ModuleType('h5py')
    mod.File = F
    monkeypatch.setitem(sys.modules, 'h5py', mod)
    return table


@pytest.mark.parametrize('kw,value', [
    ({}, 'none'),                                                   # P3 build: no attribute
    ({'rep_bi': 'none'}, 'none'),
    ({'attrs': ('secondary_birth_inheritance',), 'sp_value': 1}, 'on'),
    ({'attrs': ('secondary_birth_inheritance',), 'sp_value': 0}, 'off'),
    ({'attrs': ('secondary_birth_inheritance',), 'sp_value': 1, 'spec_bi': 'on',
      'rep_bi': 'on'}, 'on'),
    ({'attrs': ('secondary_birth_inheritance',), 'spec_bi': 'off'}, 'off'),
    ({'attrs': ('secondary_birth_inheritance',), 'rep_bi': 'on'}, 'on'),
    ({'attrs': ('secondary_birth_inheritance',)}, None)])
def test_birth_inheritance_sources(tmp_path, stub_h5_attrs, kw, value):
    r = _bi_run(tmp_path, 'r', **kw)
    if kw.get('sp_value') is not None:
        stub_h5_attrs[str((r['dir'] / 'statepoint.h5').resolve())] = {
            'secondary_birth_inheritance': np.int32(kw['sp_value'])}
    got = B3._birth_inheritance(r)
    assert got['value'] == value
    if not kw.get('attrs'):
        assert got['sources']['statepoint_attributes_present'] == 'none'


@pytest.mark.parametrize('kw', [
    {'spec_bi': 'on', 'rep_bi': 'off', 'attrs': ('secondary_birth_inheritance',)},
    {'spec_bi': 'on'},                                    # attribute absent ('none') against on
    {'attrs': ('secondary_birth_inheritance',), 'sp_value': 0, 'rep_bi': 'on'}])
def test_birth_inheritance_conflicting_sources_refused(tmp_path, stub_h5_attrs, kw):
    r = _bi_run(tmp_path, 'r', **kw)
    if kw.get('sp_value') is not None:
        stub_h5_attrs[str((r['dir'] / 'statepoint.h5').resolve())] = {
            'secondary_birth_inheritance': np.int32(kw['sp_value'])}
    with pytest.raises(ValueError, match='disagree on birth inheritance'):
        B3._birth_inheritance(r)


def test_birth_inheritance_spec_needs_its_sha256(tmp_path, stub_h5_attrs):
    r = _bi_run(tmp_path, 'r', attrs=('secondary_birth_inheritance',), spec_bi='on')
    r['manifest']['spec']['sha256'] = '0' * 64           # a changed spec is not a source
    assert B3._birth_inheritance(r)['value'] is None


def _edit_spec_bi(export: Path, value: str):
    """the run's spec names birth inheritance `value`; the statepoint attribute is listed but
    the statepoint file is not here (the export is read on another host)."""
    man = read_json(export / 'manifest.json')
    spec = Path(man['spec']['path'])
    sj = read_json(spec)
    sj['settings_opt_in'] = {'birth_inheritance': value}
    spec.write_text(json.dumps(sj))
    man['spec']['sha256'] = sha_file(spec)
    man['statepoint_metadata']['attributes_present'] = ['secondary_birth_inheritance']
    man['statepoint'] = str(export / 'not-here.h5')
    write_json(export / 'manifest.json', man)


def test_pool_check_birth_inheritance(tmp_path, monkeypatch, small_meshes):
    w = World(tmp_path, monkeypatch)
    a, b = w.run('a', 1, 'p3', var=0.5), w.run('b', 2, 'p3', var=1.0)
    B3.pool_exports([a.export, b.export], tmp_path / 'pool', write_h5=False)
    chk = read_json(tmp_path / 'pool' / 'manifest.json')['pooled']['check']
    assert chk['birth_inheritance']['value'] == 'none'
    assert [x['sources'] for x in chk['birth_inheritance']['per_run']] == [
        {'statepoint_attributes_present': 'none'}] * 2
    # on in one run, none in the other
    ea, eb = _copy_export(a.export, tmp_path / 'ea'), _copy_export(b.export, tmp_path / 'eb')
    _edit_spec_bi(eb, 'on')
    with pytest.raises(ValueError, match='birth inheritance differs over the runs'):
        B3.pool_exports([ea, eb], tmp_path / 'p2', write_h5=False)
    _edit_spec_bi(ea, 'on')
    B3.pool_exports([ea, eb], tmp_path / 'p3', write_h5=False)     # both on: pooled
    assert read_json(tmp_path / 'p3' / 'manifest.json')['pooled']['check'][
        'birth_inheritance']['value'] == 'on'
    # not established: the attribute listed, no statepoint, no spec, no replica record
    ec = _copy_export(a.export, tmp_path / 'ec')
    man = read_json(ec / 'manifest.json')
    man['statepoint_metadata']['attributes_present'] = ['secondary_birth_inheritance']
    man['statepoint'] = str(ec / 'not-here.h5')
    man['spec']['sha256'] = '0' * 64
    write_json(ec / 'manifest.json', man)
    with pytest.raises(ValueError, match='birth inheritance not established'):
        B3.pool_exports([ec, b.export], tmp_path / 'p4', write_h5=False)
    assert B3.main(['pool-exports', '--runs', str(ec), str(b.export), '--out',
                    str(tmp_path / 'p5'), '--no-h5']) == 2


# REV-b5b408c-01 and -02
def test_sum_rel_zero_reference_order():
    got = np.array([[1.0, 2.0], [1e-3, 0.0], [0.0, 0.0]])
    want = np.array([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]])
    assert B3._sum_rel(got, want) == [0.0, math.inf, 0.0]
    rng = np.random.default_rng(8)
    a = _ms_sum_arrays(rng)
    a['ms_ap_nu_fission_rowmom_mean'][2] = 0.0             # a zero type-blind order ...
    a['ms_ap_bt_nu_fission_rowmom_mean'][:, 2] = 0.0
    a['ms_ap_bt_nu_fission_rowmom_mean'][3, 2, 1] = 1e-20  # ... against a nonzero born-type sum
    c = B3.ms_moment_sum_check(a, {})
    v = c['arrays']['ms_ap_bt_nu_fission_rowmom']
    assert v['max_rel_by_moment'][2] == math.inf and v['pass'] is False and c['pass'] is False
    a['ms_ap_bt_nu_fission_rowmom_mean'][3, 2, 1] = 0.0    # both zero: that order passes
    assert B3.ms_moment_sum_check(a, {})['pass'] is True


def test_ms_analyze_all_sum_checks_pass_needs_every_export(tmp_path, monkeypatch, small_meshes):
    w = World(tmp_path, monkeypatch)
    good = w.run('good', 201, 'ms', var=0.5)
    spec = w.spec(202, 'ms')
    tables = flat_tables(spec, 1.0)
    means = tables['ms_btrow_R2'][0]
    means[2, 0] += 1e-9 * means[2::3, 0].max()
    bad = w.run('bad', 202, 'ms', tables=tables)
    rep = read_json(B3.ms_analyze([good.export, bad.export], tmp_path / 'ana'))
    assert [r['ms_moment_sum_check']['pass'] for r in rep['exports']] == [True, False]
    assert rep['all_sum_checks_pass'] is False
    rep = read_json(B3.ms_analyze([good.export], tmp_path / 'ana1'))
    assert rep['all_sum_checks_pass'] is True


@pytest.mark.parametrize('e,word', [(3.0, 'marginal'), (-3.0, 'marginal'),
                                    (2.0, 'consistent with IFP'), (-2.0, 'consistent with IFP'),
                                    (math.nextafter(3.0, 4.0), 'differs'),
                                    (math.nextafter(2.0, 3.0), 'marginal')])
def test_ms_reading_boundaries(e, word):
    assert B3._ms_reading(e, 1.0) == word


def test_offset_report_partial_fsm_gives_no_fsm(tmp_path):
    cfg, _ = _offset_cfg(tmp_path / 'w', with_fp=True, with_fsm=True)
    for g in cfg['groups'][1:]:
        g.pop('fsm')                                      # FSM on the first group only
    write_json(tmp_path / 'cfg.json', cfg)
    rep = read_json(TC.offset_report(tmp_path / 'cfg.json', tmp_path / 'rep'))
    assert rep['FSM'] is None and 'T_FSM_s' in rep['groups'][0]
    assert all('T_FSM_s' not in g for g in rep['groups'][1:])
    assert rep['word'] == TC.offset_word(rep['reading'], rep['statistics']['O'], rep['FP'], None,
                                         rep['Q_build'], rep['D3'])


# ===================================================================== tier 2 =====
# openmc + h5py of the venv (no transport)
def _reference_run(tmp: Path) -> Path:
    d = tmp / 'reference_seed1'
    write_json(d / B.RUN_INFO, {'inputs_sha256': dict(REPROV_INPUTS)})
    return d


def _replica(tmp, seed, **kw):
    out = tmp / f'rep{seed}_{kw.get("budget", "default")}_{kw.get("tally_set", "p3")}'
    TC.eigen_replica_generate(DECK, seed, _reference_run(tmp / f'ref{seed}'), kw.pop('bi', 'on'),
                              out, build_name='necluster', **kw)
    return out


@need_openmc
@pytest.mark.parametrize('budget,seed,tally_set,sp,bi,prod', [
    ('h-1e5', 20, 'p3bt', True, 'on', True), ('h-2.5e4', 80, 'p3bt', True, 'on', True),
    ('h-1e5', 3, 'p3bt', False, 'on', False), ('h-5e4', 40, 'p3', True, 'on', False),
    ('h-pilot-1e5', 1001, 'p3bt', True, 'on', False),
    ('h-1e5', 201, 'ms', False, 'on', True), ('h-2.5e4', 220, 'ms-r3blind', False, 'on', True),
    ('h-1e5', 202, 'ms', False, 'off', False),
    ('h-pilot-2.5e4', 1002, 'ms', False, 'on', False)])
def test_eigen_replica_generate_budgets(tmp_path, budget, seed, tally_set, sp, bi, prod):
    out = _replica(tmp_path, seed, budget=budget, tally_set=tally_set, source_points=sp, bi=bi)
    rec = read_json(out / TC.REPLICA_GEN)
    assert rec['production_settings'] is prod
    assert all(c['pass'] for c in rec['inputs_checks'].values())
    b = TC.H_BUDGETS[budget]
    assert rec['budget_name'] == budget and rec['phase_p1d'] == 'TFM-C H-P1d'
    n_act, want = _seeds(budget, tally_set)
    assert rec['seed_rule']['seeds'] == [want[0], want[-1]] and 'admits' not in rec['seed_rule']
    st = rec['inputs_checks']['settings.xml']
    assert st['budget_lines']['values'] == {k: int(v) for k, v in b.items()}
    root = ET.parse(out / 'settings.xml').getroot()
    assert (int(root.findtext('particles')), int(root.findtext('batches')),
            int(root.findtext('inactive')), int(root.findtext('seed'))) == (
        b['particles'], b['batches'], b['inactive'], seed)
    if sp:
        assert root.find('source_point').findtext('batches').split() == [
            str(x) for x in B3.source_point_batches(b)]
    spec = read_json(out / B.SPEC)
    assert spec['inputs_sha256'] == {n: sha_file(out / n) for n in B.RUN_INPUTS}
    for n in ('geometry.xml', 'materials.xml'):
        assert sha_file(out / n) == REPROV_INPUTS[n]
    if tally_set.startswith('ms'):
        t = ET.parse(out / 'tallies.xml').getroot()
        ids = sorted(int(x.get('id')) for x in t if x.tag == 'tally')
        assert not set(ids) & {r[0] for r in B3.P3_TALLIES.values()}
        assert set(ids) >= {r[0] for r in B3.ms_tallies(tally_set).values()}
        assert sorted(int(x.get('id')) for x in t if x.tag == 'mesh') == [1, 2, 3, 4, 5]
        assert rec['inputs_checks']['tallies.xml']['pass'] is True
        assert rec['export_peak_estimate'] == spec['tally_memory']['export_peak_estimate']
    else:
        assert 'export_peak_estimate' not in rec


@need_openmc
def test_eigen_replica_production_needs_a_record_build(tmp_path, monkeypatch):
    monkeypatch.setattr(TC, 'H_RECORD_BUILDS', ('tacc',))      # necluster not of record
    for budget, seed, ts, sp in (('h-1e5', 20, 'p3bt', True), ('h-1e5', 201, 'ms', False)):
        out = _replica(tmp_path / ts, seed, budget=budget, tally_set=ts, source_points=sp)
        assert read_json(out / TC.REPLICA_GEN)['production_settings'] is False
    out = _replica(tmp_path / 'default', 7, tally_set='p3bt', source_points=True)
    assert read_json(out / TC.REPLICA_GEN)['production_settings'] is True   # P1a's rule


@need_openmc
def test_eigen_replica_generate_default_record_has_no_p1d_keys(tmp_path):
    out = _replica(tmp_path, 7, tally_set='p3bt', source_points=True)
    rec = read_json(out / TC.REPLICA_GEN)
    assert not {'budget_name', 'seed_rule', 'phase_p1d'} & set(rec)
    assert 'H_RECORD_BUILDS' not in rec['production_rule']
    assert 'budget_lines' not in rec['inputs_checks']['settings.xml']
    assert rec['production_settings'] is True


@need_openmc
def test_ms_generate_warns_above_the_node_and_writes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B3, 'NODE_MEMORY_BYTES', {'necluster': 1_000_000_000})
    out = tmp_path / 'g'
    B3.generate(DECK, out, 201, budget=dict(TC.H_BUDGETS['h-2.5e4']), tally_set='ms-r3blind')
    assert 'export memory estimate' in capsys.readouterr().err
    assert all((out / n).is_file() for n in B.RUN_INPUTS)
    B3.generate(DECK, tmp_path / 'p', 1)
    assert capsys.readouterr().err == ''


@need_openmc
def test_ms_generate_tallies_xml(tmp_path):
    ref, new = tmp_path / 'ref', tmp_path / 'new'
    B3.generate(DECK, ref, 1)
    B3.generate(DECK, new, 201, budget=dict(TC.H_BUDGETS['h-2.5e4']), tally_set='ms')
    spec = read_json(new / B.SPEC)
    c = TC.replica_tallies_check_ms((ref / 'tallies.xml').read_bytes(),
                                    (new / 'tallies.xml').read_bytes(), spec)
    assert c['pass'] is True, c['reason']
    t = ET.parse(new / 'tallies.xml').getroot()
    byid = {int(x.get('id')): x for x in t if x.tag == 'tally'}
    for n, (tid, mk, kinds, scores) in _ms_table('ms').items():
        el = byid[tid]
        assert el.get('name') == n and el.findtext('estimator') == 'collision'
        assert el.findtext('scores').split() == list(scores)
        assert [int(i) for i in el.findtext('filters').split()] == [
            f['id'] for f in spec['tallies'][n]['filters']]
    meshes = {int(x.get('id')): x for x in t if x.tag == 'mesh'}
    assert meshes[4].findtext('dimension').split() == ['12', '12', '6']
    assert meshes[5].findtext('dimension').split() == ['20', '20', '20']
    assert meshes[3].findtext('dimension').split() == ['14', '14', '14']
    assert meshes[4].findtext('lower_left') == meshes[1].findtext('lower_left')
    assert meshes[5].findtext('upper_right') == meshes[2].findtext('upper_right')


# --------------------------------------------------------- D-4 on h5 banks
def _h5_bank(path: Path, n, delayed_every=4, start=0):
    import openmc
    parts = [openmc.SourceParticle(r=(0.1 * i, 0.0, 0.0), u=(0.0, 0.0, 1.0), E=1.0e6 + start + i,
                                   time=0.0, wgt=1.0 + 0.001 * i,
                                   delayed_group=(1 + i % 6) if i % delayed_every == 0 else 0)
             for i in range(n)]
    openmc.write_source_file(parts, path)
    return path


def _src_exports(tmp: Path):
    """two banked TFM-B P3 exports of the tracked deck (manifest, npz, final bank)."""
    spec = B3.eigen_spec(DECK, 1, dict(B.BUDGET_DEFAULT))
    meshes = {k: spec['meshes'][k] for k in ('A', 'R1')}
    out = []
    for seed in (1, 2):
        root = tmp / f'src{seed}'
        d = _bank_export(root, seed)
        man = read_json(d / 'manifest.json')
        man.update(deck_sha256=P.deck_sha256(DECK), meshes=meshes)
        fb = _h5_bank(root / 'fb.h5', 6, start=100 * seed)
        (d / 'source_points').mkdir()
        shutil.copyfile(fb, d / 'source_points' / 'source.150.h5')
        man['final_bank'] = {'file': 'source_points/source.150.h5', 'sha256': sha_file(fb),
                             'batch': 150}
        write_json(d / 'manifest.json', man)
        out.append(d)
    return out


def _read_bank(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return f['source_bank'][()]


def _own(export: Path, f: Path, name: str):
    """list f as one of export's own source points (the run record's sha256 that tfm_b_p3
    export copies into the manifest, source_points.files_sha256), the file beside the others."""
    shutil.copyfile(f, export / 'source_points' / name)
    man = read_json(export / 'manifest.json')
    sp = man.setdefault('source_points', {})
    sp.setdefault('files_sha256', {})[name] = sha_file(f)
    write_json(export / 'manifest.json', man)
    return export / 'source_points' / name


@need_openmc
def test_subset_sites_d4(tmp_path):
    exps = _src_exports(tmp_path / 'w')
    # the subset files are source points of the runs (REV-1acb8d6-01): batch 150 of seed 1's
    # run and batch 130 of seed 2's
    f1 = _own(exps[0], _h5_bank(tmp_path / 'b150.h5', 40, start=5000), 'source.140.h5')
    f2 = _own(exps[1], _h5_bank(tmp_path / 'b130.h5', 30, delayed_every=3, start=6000),
              'source.130.h5')
    pins = [f'{f1}={sha_file(f1)}', f'{f2}={sha_file(f2)}']

    def gen(out, seed, n=10, files=pins):
        return TC.ce_fs_generate(None, out, meshes=('R1',), particles=100, batches=3, seed=831,
                                 birth_inheritance='on', build_name='necluster',
                                 source_exports=exps, subset_sites=n, from_source_points=files,
                                 subset_seed=seed)
    gen(tmp_path / 'a', 901)
    gen(tmp_path / 'b', 901)
    gen(tmp_path / 'c', 902)
    full = [_read_bank(f1), _read_bank(f2)]
    idx = [ref_subset(40, 10, 901, sha_file(f1)), ref_subset(30, 10, 901, sha_file(f2))]
    bank = _read_bank(tmp_path / 'a' / 'source.h5')
    want = np.concatenate([full[0][idx[0]], full[1][idx[1]]])
    assert len(bank) == 20
    for fld in ('E', 'wgt', 'delayed_group'):
        np.testing.assert_array_equal(bank[fld], want[fld])
    assert (bank['delayed_group'] > 0).sum() == (want['delayed_group'] > 0).sum() > 0   # S6
    spec = read_json(tmp_path / 'a' / TC.CE_SPEC)
    sub = spec['source_selection']['subset']
    assert sub['n_per_file'] == 10 and sub['seed'] == 901
    for rec, f, ix, fb in zip(sub['files'], (f1, f2), idx, full):
        assert rec['sha256'] == sha_file(f) and rec['n_sites_in_file'] == len(fb)
        assert rec['n_sites'] == 10
        assert rec['indices_sha256'] == sha_bytes(np.asarray(ix, dtype='<i8').tobytes())
        assert rec['indices_first'] == ix[:5]
        assert rec['delayed_sites'] == int((fb[ix]['delayed_group'] > 0).sum())
    for rec, e, name, seed in zip(sub['files'], exps, ('source.140.h5', 'source.130.h5'), (1, 2)):
        assert rec['export'] == {'dir': str(e.resolve()), 'manifest_sha256': sha_file(
            e / 'manifest.json'), 'seed': seed, 'name': name}
    # D-4: the same seed, the same indices and bytes; another seed, other indices
    sb = read_json(tmp_path / 'b' / TC.CE_SPEC)['source_selection']['subset']
    sc = read_json(tmp_path / 'c' / TC.CE_SPEC)['source_selection']['subset']
    assert [r['indices_sha256'] for r in sb['files']] == [r['indices_sha256'] for r in sub['files']]
    assert (tmp_path / 'a' / 'source.h5').read_bytes() == \
        (tmp_path / 'b' / 'source.h5').read_bytes()
    assert all(x['indices_sha256'] != y['indices_sha256'] for x, y in zip(sc['files'],
                                                                          sub['files']))
    assert spec['source_file']['n_sites'] == 20
    # refusals: N above a file's sites; the same file twice
    with pytest.raises(ValueError, match='subset-sites'):
        gen(tmp_path / 'd', 901, n=31)
    assert not (tmp_path / 'd' / TC.CE_SPEC).exists()
    with pytest.raises(ValueError, match='listed twice'):
        gen(tmp_path / 'e', 901, files=[pins[0], pins[0]])
    with pytest.raises(ValueError, match='pinned|sha256'):
        gen(tmp_path / 'f', 901, files=[f'{f1}={sha_file(f2)}'])
    # a file that no given export lists is refused, by its own option's name
    stray = _h5_bank(tmp_path / 'stray.h5', 30, start=7000)
    with pytest.raises(ValueError, match='--from-source-points .*is not a source point of the '
                                         'given --source-exports'):
        gen(tmp_path / 'g', 901, files=[pins[0], f'{stray}={sha_file(stray)}'])
    assert not (tmp_path / 'g' / TC.CE_SPEC).exists()
    with pytest.raises(ValueError, match='is not a source point'):     # owned by another run
        TC.ce_fs_generate(None, tmp_path / 'h', meshes=('R1',), particles=100, batches=3,
                          seed=831, birth_inheritance='on', build_name='necluster',
                          source_exports=exps[:1], subset_sites=5, from_source_points=pins,
                          subset_seed=901)


# --------------------------------------------------------- D-1 against P1a's head
@need_openmc
def test_d1_generate_and_eigen_replica_defaults_equal_p1a(tmp_path):
    old = _old_tools(tmp_path / 'old_tree')
    if old is None:
        pytest.skip(f'{P1A_HEAD} not in this clone')
    # (a) tfm_b_p3 generate --seed 1, default
    B3.generate(DECK, tmp_path / 'new1', 1)
    p = _py(f'import sys; sys.path.insert(0, {str(old)!r}); import tfm_b_p3 as T; '
            f'T.generate({str(DECK)!r}, {str(tmp_path / "old1")!r}, 1)')
    assert p.returncode == 0, p.stderr
    for n in B.RUN_INPUTS:
        assert sha_file(tmp_path / 'new1' / n) == REPROV_INPUTS[n]
        assert (tmp_path / 'old1' / n).read_bytes() == (tmp_path / 'new1' / n).read_bytes()
    assert _drop(read_json(tmp_path / 'old1' / B.SPEC), ('generated', 'tool')) == \
        _drop(read_json(tmp_path / 'new1' / B.SPEC), ('generated', 'tool'))
    # (b) eigen-replica generate, default budget, seed 7, p3bt with source points
    ref = _reference_run(tmp_path / 'r')
    new = tmp_path / 'new2'
    TC.eigen_replica_generate(DECK, 7, ref, 'on', new, build_name='necluster',
                              tally_set='p3bt', source_points=True)
    p = _py(f'import sys; sys.path.insert(0, {str(old)!r}); import tfm_c as T; '
            f'T.eigen_replica_generate({str(DECK)!r}, 7, {str(ref)!r}, "on", '
            f'{str(tmp_path / "old2")!r}, build_name="necluster", tally_set="p3bt", '
            'source_points=True)')
    assert p.returncode == 0, p.stderr
    for n in B.RUN_INPUTS:
        assert (tmp_path / 'old2' / n).read_bytes() == (new / n).read_bytes(), n
    skip = ('generated', 'tool', 'tool_sha256', 'code_snapshot')
    so, sn = read_json(tmp_path / 'old2' / B.SPEC), read_json(new / B.SPEC)
    assert _drop(so, skip + ('settings_opt_in',)) == _drop(sn, skip + ('settings_opt_in',))
    assert _drop(so['settings_opt_in'], skip) == _drop(sn['settings_opt_in'], skip)
    ro, rn = read_json(tmp_path / 'old2' / TC.REPLICA_GEN), read_json(new / TC.REPLICA_GEN)
    assert set(ro) == set(rn)
    assert ro['inputs_checks'] == rn['inputs_checks']
    for k in ('final_sha256', 'generated_sha256'):     # the spec files: their tool and date
        ro['spec'].pop(k), rn['spec'].pop(k)
    for r in (ro, rn):                                 # the output directory's own path
        r['opt_in'].pop('path'), r['opt_in'].pop('source')
    assert _strip(ro, skip) == _strip(rn, skip)


@need_openmc
def test_d1_fixed_source_default_equals_p1a(tmp_path):
    old = _old_tools(tmp_path / 'old_tree')
    if old is None:
        pytest.skip(f'{P1A_HEAD} not in this clone')
    exps = _src_exports(tmp_path / 'w')
    for i, e in enumerate(exps):         # the default path reads the statepoint's bank
        man = read_json(e / 'manifest.json')
        sp = Path(man['statepoint'])
        _h5_bank(sp.with_suffix('.tmp.h5'), 5, start=300 * (i + 1))
        sp.write_bytes(sp.with_suffix('.tmp.h5').read_bytes())
        man['statepoint_sha256'] = sha_file(sp)
        write_json(e / 'manifest.json', man)
    kw = 'meshes=("A", "R1"), particles=100, batches=3, seed=801, birth_inheritance="on", ' \
         'build_name="necluster"'
    for label, extra in (('plain', ''), ('banked', ', source_exports=E')):
        new = tmp_path / f'new_{label}'
        if extra:
            TC.ce_fs_generate(None, new, meshes=('A', 'R1'), particles=100, batches=3,
                              seed=801, birth_inheritance='on', build_name='necluster',
                              source_exports=exps)
        else:
            TC.ce_fs_generate(exps, new, meshes=('A', 'R1'), particles=100, batches=3,
                              seed=801, birth_inheritance='on', build_name='necluster')
        o = tmp_path / f'old_{label}'
        first = 'None' if extra else 'E'
        p = _py(f'import sys; sys.path.insert(0, {str(old)!r}); import tfm_c as T; '
                f'E = {[str(e) for e in exps]!r}; T.ce_fs_generate({first}, {str(o)!r}, {kw}'
                f'{extra})')
        assert p.returncode == 0, p.stderr
        for n in ('settings.xml', 'tallies.xml', 'source.h5', 'geometry.xml', 'materials.xml'):
            assert (o / n).read_bytes() == (new / n).read_bytes(), (label, n)
        skip = ('generated', 'tool', 'code_snapshot', 'source_file', 'settings_opt_in')
        so, sn = read_json(o / TC.CE_SPEC), read_json(new / TC.CE_SPEC)
        assert _drop(so, skip) == _drop(sn, skip)
        assert _drop(so['source_file'], ('path',)) == _drop(sn['source_file'], ('path',))
        assert 'subset' not in (sn.get('source_selection') or {})


def test_d1_offset_report_default_equals_p1a(tmp_path):
    old = _old_tools(tmp_path / 'old_tree')
    if old is None:
        pytest.skip(f'{P1A_HEAD} not in this clone')
    cfg, _ = _offset_cfg(tmp_path / 'w', with_fp=False, with_fsm=False)
    write_json(tmp_path / 'cfg.json', cfg)
    new = read_json(TC.offset_report(tmp_path / 'cfg.json', tmp_path / 'new'))
    p = _py(f'import sys; sys.path.insert(0, {str(old)!r}); import tfm_c as T; '
            f'T.offset_report({str(tmp_path / "cfg.json")!r}, {str(tmp_path / "old")!r})')
    assert p.returncode == 0, p.stderr
    oldr = read_json(tmp_path / 'old' / 'offset_report.json')
    assert _drop(oldr, ('generated', 'tool')) == _drop(new, ('generated', 'tool'))


def test_d1_default_p3_export_equals_p1a(tmp_path, monkeypatch, small_meshes):
    """The default p3 export of a synthetic statepoint, by P1a's tfm_b_p3 and by this head's,
    every array bit for bit and the manifest equal but for its tool and date."""
    old = _old_tools(tmp_path / 'old_tree')
    if old is None:
        pytest.skip(f'{P1A_HEAD} not in this clone')
    w = World(tmp_path / 'w', monkeypatch)
    r = w.run('r', 7, 'p3bt', var=0.4)
    with _old_tree_in_process(old):     # the old tool puts `old` first on sys.path
        old_mod = _load('_tfm_b_p3_p1a_head', old / 'tfm_b_p3.py')
        assert old_mod.B is B
        o = tmp_path / 'old_export'
        old_mod.export(r.run, o, write_h5=False)
        a, b = _npz(o), _npz(r.export)
        assert set(a) == set(b)
        for k in a:
            assert a[k].tobytes() == b[k].tobytes() and a[k].dtype == b[k].dtype, k
        mo, mn = read_json(o / 'manifest.json'), read_json(r.export / 'manifest.json')
        skip = ('generation_date', 'tool', 'artifacts_sha256')
        assert _drop(mo, skip) == _drop(mn, skip)
        r3 = w.run('r3', 8, 'p3', var=0.2)
        o3 = tmp_path / 'old_export3'
        old_mod.export(r3.run, o3, write_h5=False)
        a, b = _npz(o3), _npz(r3.export)
        assert set(a) == set(b) and all(a[k].tobytes() == b[k].tobytes() for k in a)
        assert _drop(read_json(o3 / 'manifest.json'), skip) == \
            _drop(read_json(r3.export / 'manifest.json'), skip)
    # the process is left as found: no path entry or module of the old tree (REV-8f9911e-01)
    assert _old_tree_leftovers(old) == ([], [])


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
        if readable_file(c / '00runs' / 'tfm_c_mg' / '2026-10-12' / 'p6b-r3' / 'v8'
                         / 'gates_arrays.npz'):
            return c
    return None


REAL = _real_root()
V8 = None if REAL is None else REAL / '00runs' / 'tfm_c_mg' / '2026-10-12' / 'p6b-r3' / 'v8'
V8_CAMP = None if REAL is None else REAL / '00runs' / 'tfm_c_mg' / '2026-10-03' / 'p6a-r1' / 'v8'
records = pytest.mark.skipif(
    REAL is None or not readable_file(V8_CAMP / 'campaign.json'),
    reason='00runs records p6b-r3/v8 and p6a-r1/v8 not present')


@records
def test_d5_mg_reference_on_the_v8_record(tmp_path):
    rep = read_json(TC.mg_reference(V8, V8_CAMP, tmp_path / 'out'))
    gates = read_json(V8 / 'gates.json')
    with np.load(V8 / 'gates_arrays.npz') as z:
        for mk in ('X20', 'X50'):
            p = f'v8_{mk}_'
            stored = gates['reports'][mk]['decomposition_max_abs']
            assert set(stored) == set(MG_TERMS)
            for t, (a, b) in MG_TERMS.items():
                mine = float(np.abs(z[p + a] - z[p + b]).max())
                assert abs(mine - stored[t]) <= 1e-12 * abs(stored[t]), (mk, t)     # D-5
                assert float(np.abs((z[p + a] - z[p + b]) - z[p + t]).max()) == 0.0
                assert rep['meshes'][mk]['decomposition_max_abs_recomputed'][t] == mine
            K = z[p + 'K']
            mean = K.mean(axis=0)
            np.testing.assert_allclose(mean, z[p + 'unc_K_mean'], rtol=0, atol=1e-15 *
                                       np.abs(mean).max())
            assert rep['meshes'][mk]['replicas'] == K.shape[0]
    assert rep['D5']['pass'] is True and rep['D5']['max_rel_diff'] <= 1e-12
    assert set(rep['bands']) == {'1e-2..1e-1', '1e-1..1e+0', '1e+0..1e+1', '1e+1..1e+2',
                                 '1e+2..1e+3', '1e+3..1e+4'}
    assert rep['bands']['1e+3..1e+4'] == [1000.0, 10000.0]
    assert rep['inputs_sha256']['gates.json'] == sha_file(V8 / 'gates.json')
    assert rep['inputs_sha256']['campaign.json'] == sha_file(V8_CAMP / 'campaign.json')
