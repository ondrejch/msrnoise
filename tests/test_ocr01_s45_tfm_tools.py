"""TASK-20261124-03 P4 (OCR-20261123-01 S5-01..S5-05): the TRIGA TFM tools
``tools/tfm_a.py``, ``tools/tfm_b.py``, ``tools/tfm_b_p3.py`` and
``tools/tfm_c.py``, items T1-T11 of the card.

Every expectation is derived here from the card, never read from the code under
test:

* T1 ``tfm_b summarize`` refuses (``ValueError``, exit 2) a missing root and a
  tree without ``run_info.json`` before it creates anything: no root, no
  ``--out`` parent, no manifest.
* T2 ``tfm_a generate`` refuses a deck directory that lacks any of
  ``geometry.xml``, ``materials.xml``, ``settings.xml``, naming the missing
  ones, before it creates the output directory.
* T3 ``analysis_markdown`` renders a replica mean that ``aggregate`` leaves out
  (a born type with no births on the gate mesh) as ``-``; with every mean
  present the text equals the base commit's byte for byte.
* T4 ``eigen-replica generate`` with a mesh-series tally set (``ms``,
  ``ms-r3blind``) refuses a build whose node memory the export estimate does
  not carry (``p7b2``, the default build record), naming the guarded sites;
  ``necluster`` and ``tacc`` pass the guard; ``p3`` never reaches it.
* T5 ``mg-run`` refuses a ``source.h5`` whose sha256 is not the spec's
  ``source_file`` sha256; the fixed-source export's run loader refuses a run
  record whose ``source.h5`` sha256 is not the spec's, and a ``source.h5`` on
  disk that differs; a run with the bank absent from disk but recorded right
  loads. Every MG run directory of record (p6a-r1) still loads.
* T6 ``mg-generate``: ``--inactive 0`` records 0 and batches = active;
  ``--particles 0``, ``--active 0`` and a negative ``--inactive`` exit 2.
* T7 ``fixed-source generate --subset-sites`` records ``n_sites_in_files``, the
  union of the listed files before the draw (40 + 30 = 70 at 10 per file);
  the default record has no such key.
* T8 ``classify`` requires the X0 record (argparse and the function); both N2
  records of record carry an ``x0`` that is the X0 record on disk.
* T9 an absent fixed-source report is a reason string ("not run: the config
  names no fixed-source mesh"), never ``None``.
* T10 help of ``eigen-replica generate``: the source-point batches (every 10th
  after the inactive ones and the last: 60, ..., 150 at 150 batches, 55 at the
  55-batch pilots) and the seeds by budget (n = 2e8/(100 P), n_ms = 5e7/(100 P)).
* T11 ``--prior-wall-s`` and ``--preflight-wait-s`` need ``--site`` on
  ``fixed-source run`` (exit 2, the refusal names every site option); a site
  run gets 0.0 and 300.0 when they are not given, the given values otherwise.

Tests that need ``openmc``/``h5py``, the base commit or the records of record
skip without them. Every git spawn runs without any ``GIT_*`` variable.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = '4c868b389ee736eae9c310ab091e9aaa530d08d1'      # the phase's base commit (card)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load('_tfm_c_for_ocr01_s45', ROOT / 'tools' / 'tfm_c.py')   # puts ROOT/tools on sys.path
B3 = importlib.import_module('tfm_b_p3')
B = TC.B
P = TC.P
TA = _load('_tfm_a_for_ocr01_s45', ROOT / 'tools' / 'tfm_a.py')

try:
    import openmc as _openmc  # noqa: F401
    import h5py as _h5py      # noqa: F401
    HAVE_OPENMC = True
except Exception:             # noqa: BLE001
    HAVE_OPENMC = False
need_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='needs the openmc and h5py packages')


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj))
    return Path(p)


def _data_roots():
    """This checkout, then the main checkout of its repository (a linked worktree
    under 00runs/tmp reads the main checkout's records)."""
    roots = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return roots
    if p.returncode == 0 and p.stdout.strip():
        common = Path(p.stdout.strip())
        common = common if common.is_absolute() else ROOT / common
        roots.append(common.resolve().parent)
    return roots


def _record_dir(rel, probe):
    """The first data root holding rel/probe, or None. Called from fixtures only
    (no path probe or git call at import time, tests/test_path_probe.py P6)."""
    for r in _data_roots():
        d = r / rel
        try:
            if (d / probe).is_file():
                return d
        except OSError:
            continue
    return None


@contextlib.contextmanager
def _old_tree_in_process(old: Path):
    """Run an in-process load of an old tree's tool, then undo what it did to the process.

    A tool of ``old`` inserts ``old`` at the front of ``sys.path`` when loaded, so without this
    a later ``import tfm_msre`` (or any tool not yet in ``sys.modules``) in the same pytest
    process would get the old tree's copy (REV-8f9911e-01, as in test_tfm_h_p1d). On exit ``sys.path`` is restored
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


@pytest.fixture(scope='module')
def base_tools(tmp_path_factory):
    """tools/ of the base commit (git archive), or None without the object."""
    dest = tmp_path_factory.mktemp('base_tools')
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE, 'tools'],
                           capture_output=True, timeout=120, env=_git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0 or not p.stdout:
        return None
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        t.extractall(dest, filter='data')
    return dest / 'tools'


# ============================================================ T1: tfm_b summarize refusals

def test_t1_summarize_refuses_a_ghost_root_and_creates_nothing(tmp_path, capsys):
    ghost = tmp_path / 'ghost' / 'tree'
    with pytest.raises(ValueError, match='not found'):
        B.summarize(ghost)
    assert not (tmp_path / 'ghost').exists()
    assert B.main(['summarize', '--root', str(ghost)]) == 2
    assert 'not found' in capsys.readouterr().err
    assert not (tmp_path / 'ghost').exists()
    out = tmp_path / 'elsewhere' / 'manifest.json'
    assert B.main(['summarize', '--root', str(ghost), '--out', str(out)]) == 2
    assert not (tmp_path / 'elsewhere').exists() and not (tmp_path / 'ghost').exists()


def _run_tree(root):
    """A run tree shaped as tools/tfm_b.py writes it: run_info.json and the spec
    two levels down (root/<campaign>/eig_seed<N>/), an export beside each run
    (manifest.json with the matrices npz), no run_info.json at the root."""
    for seed in (1, 2):
        run = root / 'analysis_run' / f'eig_seed{seed}'
        run.mkdir(parents=True)
        (run / 'statepoint.150.h5').write_bytes(f'sp {seed}'.encode())
        write_json(run / B.SPEC, {'kind': 'eigenvalue', 'deck_sha256': 'd' * 64,
                                  'settings_additions': {'seed': seed}})
        write_json(run / B.RUN_INFO, {
            'returncode': 0, 'wall_time_s': 1.5, 'OMP_NUM_THREADS': '2',
            'statepoints_sha256': {'statepoint.150.h5': sha_file(run / 'statepoint.150.h5')},
            'openmc_binary': {'path': '/x/openmc', 'sha256': 'b' * 64,
                              'commit_hash_printed': 'c' * 40, 'libopenmc': {'sha256': 'e' * 64}},
            'cross_sections': {'path': '/x/cross_sections.xml', 'sha256': 'f' * 64}})
        exp = run / 'export'
        exp.mkdir()
        (exp / B.NPZ).write_bytes(b'npz')
        write_json(exp / B.MANIFEST, {'seed': seed})


def test_t1_summarize_accepts_a_nested_run_tree(tmp_path, capsys):
    """The refusals leave a real-shaped tree alone: run_info.json found below
    the root (not at it), the manifest written, every run and export listed."""
    root = tmp_path / 'tree'
    _run_tree(root)
    out = B.summarize(root)
    assert out == root.resolve() / B.MANIFEST
    man = read_json(out)
    assert sorted(man['runs']) == ['analysis_run/eig_seed1', 'analysis_run/eig_seed2']
    r1 = man['runs']['analysis_run/eig_seed1']
    assert (r1['kind'], r1['returncode'], r1['seed'], r1['binary_sha256']) == \
        ('eigenvalue', 0, 1, 'b' * 64)
    assert sorted(man['exports_manifest_sha256']) == ['analysis_run/eig_seed1/export',
                                                      'analysis_run/eig_seed2/export']
    assert man['deck_sha256'] == 'd' * 64
    root2 = tmp_path / 'tree2'
    _run_tree(root2)
    out2 = tmp_path / 'm' / 'manifest.json'
    assert B.main(['summarize', '--root', str(root2), '--out', str(out2)]) == 0, \
        capsys.readouterr().err
    assert sorted(read_json(out2)['runs']) == ['analysis_run/eig_seed1', 'analysis_run/eig_seed2']


def test_t1_summarize_refuses_a_tree_without_run_info(tmp_path, capsys):
    root = tmp_path / 'tree'
    (root / 'sub').mkdir(parents=True)
    (root / 'sub' / 'notes.txt').write_text('no run here')
    before = sorted(p.relative_to(root) for p in root.rglob('*'))
    with pytest.raises(ValueError, match=re.escape(B.RUN_INFO)):
        B.summarize(root)
    out = tmp_path / 'out' / 'm.json'
    assert B.main(['summarize', '--root', str(root), '--out', str(out)]) == 2
    assert B.RUN_INFO in capsys.readouterr().err
    assert sorted(p.relative_to(root) for p in root.rglob('*')) == before
    assert not (root / B.MANIFEST).exists() and not (tmp_path / 'out').exists()


# ================================================================ T2: tfm_a generate deck

@pytest.mark.parametrize('present', [(), ('geometry.xml',), ('geometry.xml', 'materials.xml'),
                                     ('materials.xml', 'settings.xml')])
def test_t2_generate_refuses_an_incomplete_deck_before_writing(tmp_path, capsys, present):
    deck = tmp_path / 'deck'
    deck.mkdir()
    for n in present:
        (deck / n).write_text('<x/>')
    missing = [n for n in ('geometry.xml', 'materials.xml', 'settings.xml') if n not in present]
    out = tmp_path / 'gen'
    with pytest.raises(ValueError) as exc:
        TA.generate(deck, out, 2, 2, 2)
    for n in missing:
        assert n in str(exc.value)
    for n in present:
        assert n not in str(exc.value)
    assert not out.exists()
    assert TA.main(['generate', '--deck-dir', str(deck), '--out-dir', str(out)]) == 2
    err = capsys.readouterr().err
    assert all(n in err for n in missing) and not out.exists()


def test_t2_a_directory_named_like_a_deck_file_is_not_a_file(tmp_path):
    deck = tmp_path / 'deck'
    for n in ('geometry.xml', 'materials.xml'):
        (deck / n).parent.mkdir(parents=True, exist_ok=True)
        (deck / n).write_text('<x/>')
    (deck / 'settings.xml').mkdir()
    with pytest.raises(ValueError, match='settings.xml'):
        TA.generate(deck, tmp_path / 'gen', 2, 2, 2)
    assert not (tmp_path / 'gen').exists()


# ======================================================= T3: analysis_markdown absent means

def _col_stats_two_replicas(zero_type):
    """column_statistics of two synthetic replicas on one mesh, born type
    ``zero_type`` with no births and no production (its shares are None); then
    the replica aggregates as aggregate_p3 forms them (B.aggregate per quantity)."""
    nt, nd, nb = B3.BORN_TYPES, 3, 4
    reps = []
    for r in range(2):
        rng = np.random.default_rng(10 + r)
        nu = rng.uniform(0.5, 1.5, size=(nt, nd, nb))
        nu_std = 0.01 * nu
        s = rng.uniform(0.1, 1.0, size=(nt, nb))
        s[:, 0] = 0.0                       # one birth bin without births in every type
        nu[:, :, 0] = 0.0
        nu_std[:, :, 0] = 0.0
        if zero_type is not None:
            nu[zero_type] = 0.0
            nu_std[zero_type] = 0.0
            s[zero_type] = 0.0
        s = s / s.sum()
        stats, _, _ = B3.column_statistics(nu, nu_std, s, 1000)
        reps.append(stats)
    qs = ('expected_histories', 'n_sampled', 'n_empty', 'birth_share_in_empty_columns',
          'production_per_birth', 'total_production_rel_error_no_cov',
          'column_rel_error_birth_weighted_median')
    return {t: {q: B.aggregate([rp[t][q] for rp in reps]) for q in qs}
            for t in map(str, range(nt))}


def _md_inputs(cs):
    one = {'beta': 0.007, 'lambda_s': 2.1e-4, 'beta_by_family': [1e-3] * B3.NF}
    rec = {'seed': 1, 'k_combined': 1.0001, 'beta_IFP': 0.0065, 'lambda_IFP_s': 2e-4,
           'beta_IFP_by_family': [1e-3] * B3.NF,
           'meshes': {'R1': {'beta_TFM_typeblind': 0.007, 'lambda_TFM_s': 2.1e-4}},
           'resolved': {'R1': {'pooled': dict(one), 'family': dict(one)}}}
    agg = {'resolved': {'R1': {'column_statistics': cs}}}
    g2 = {'value': 1.0, 'se': 0.1, 'reference': 1.1, 'reference_se': 0.1, 'z': -0.7, 'pass': True}
    gts = {'G6': {'explanation': 'g6', 'diagnostics': {}},
           'G2': dict(g2, explanation='g2', other_meshes={},
                      typeblind_P2_definition={'R1': dict(g2)}),
           'lambda_check': {'resolved_over_blind_minus_1': 0.0, 'resolved_over_IFP_minus_1': 0.0,
                            'vs_IFP_z': 0.0}}
    return [rec], agg, gts


def test_t3_zero_share_type_renders_dashes():
    cs = _col_stats_two_replicas(zero_type=6)
    assert 'mean' not in cs['6']['production_per_birth']          # the case of S5-02
    assert cs['6']['production_per_birth']['n'] == 0
    md = B3.analysis_markdown(*_md_inputs(cs), 'R1')
    table = md.split('Delayed-born column statistics')[1]
    rows = {ln.split('|')[2].strip(): ln for ln in table.splitlines()
            if ln.startswith('| R1 | ') and ln.count('|') == 9}
    assert set(rows) == {str(t) for t in range(B3.BORN_TYPES)}
    # type 6: no births anywhere, so 0 expected histories, 0 sampled and 0 empty columns, and
    # the three per-birth/per-production shares absent
    assert rows['6'] == '| R1 | 6 | 0 | 0 | 0 | - | - | - |'
    for t in range(6):
        c = cs[str(t)]
        want = (f'| R1 | {t} | {c["expected_histories"]["mean"]:.0f} | '
                f'{c["n_sampled"]["mean"]:.0f} | {c["n_empty"]["mean"]:.0f} | '
                f'{c["birth_share_in_empty_columns"]["mean"]:.3f} | '
                f'{c["production_per_birth"]["mean"]:.4f} | '
                f'{c["total_production_rel_error_no_cov"]["mean"]:.4f} |')
        assert rows[str(t)] == want
        assert ' - ' not in rows[str(t)]


def test_t3_analyze_writes_both_files_with_a_zero_share_type(tmp_path, monkeypatch):
    """analyze writes analysis.md and analysis.json when a born type has no
    births on the gate mesh (the replica producers are stood in for; the
    markdown is the function under test)."""
    cs = _col_stats_two_replicas(zero_type=6)
    recs, agg, gts = _md_inputs(cs)
    exp = tmp_path / 'exp'
    exp.mkdir()
    (exp / B.MANIFEST).write_text('{}')
    ri = write_json(tmp_path / 'run_info.json', {})
    monkeypatch.setattr(B3.B, 'load_export', lambda e: ({}, {'phase': B3.PHASE,
                                                            'run_info': {'path': str(ri)}}))
    monkeypatch.setattr(B3, 'replica_record', lambda a, m: dict(recs[0], statepoint_sha256='0'))
    monkeypatch.setattr(B3, 'aggregate_p3', lambda r: agg)
    monkeypatch.setattr(B3, 'gate_g6', lambda *a: dict(gts['G6'], **{'pass': True}))
    monkeypatch.setattr(B3, 'gate_g2', lambda *a: gts['G2'])
    monkeypatch.setattr(B3, 'lambda_check', lambda *a: dict(gts['lambda_check'],
                                                            vs_IFP_pass_2sigma=True))
    monkeypatch.setattr(B3.B, 'neutrality_evidence', lambda *a: {'pass': None})
    out = tmp_path / 'an'
    res = B3.analyze([exp], out)
    assert res == out / 'analysis.json' and res.is_file()
    md = (out / 'analysis.md').read_text()
    assert '| R1 | 6 | 0 | 0 | 0 | - | - | - |' in md.splitlines()
    assert read_json(res)['aggregates']['resolved']['R1']['column_statistics']['6'][
        'production_per_birth'] == {'n': 0, 'values': [None, None]}


def test_t3_every_mean_present_equals_the_base(base_tools):
    if base_tools is None:
        pytest.skip(f'{BASE} not in this clone')
    with _old_tree_in_process(base_tools):     # the base tool puts base_tools first on sys.path
        old = _load('_tfm_b_p3_base_ocr01_s45', base_tools / 'tfm_b_p3.py')
        cs = _col_stats_two_replicas(zero_type=None)
        assert all('mean' in q for c in cs.values() for q in c.values())
        args = (*_md_inputs(cs), 'R1')
        new_md = B3.analysis_markdown(*args)
        assert new_md == old.analysis_markdown(*args)
    assert _old_tree_leftovers(base_tools) == ([], [])     # REV-8f9911e-01
    assert '| - |' not in new_md.split('Delayed-born column statistics')[1]


# ================================================= T4: mesh-series memory guard per build

class _PastGuard(Exception):
    pass


def _fake_estimate(monkeypatch, fits=True):
    est = {'bytes': 1.0e9, 'node_memory_bytes': dict(B3.NODE_MEMORY_BYTES),
           'fits_node': {k: bool(fits) for k in B3.NODE_MEMORY_BYTES},
           'concurrent_exports_per_node': {k: 1 for k in B3.NODE_MEMORY_BYTES}}
    calls = []

    def spec(deck, seed, budget, tally_set='p3', **kw):
        calls.append(tally_set)
        return {'tally_memory': {'export_peak_estimate': json.loads(json.dumps(est))}}
    monkeypatch.setattr(B3, 'eigen_spec', spec)

    def past(*a, **k):
        raise _PastGuard()
    monkeypatch.setattr(TC, 'resolve_build_pins', past)
    return calls


@pytest.mark.parametrize('ts', TC.MS_SETS)
@pytest.mark.parametrize('build', [None, 'p7b2'])
def test_t4_ms_with_a_build_outside_the_estimate_is_refused(tmp_path, monkeypatch, ts, build):
    calls = _fake_estimate(monkeypatch)
    out = tmp_path / 'rep'
    with pytest.raises(ValueError) as exc:
        TC.eigen_replica_generate(tmp_path / 'deck', 201, tmp_path / 'ref', 'on', out,
                                  build_name=build, tally_set=ts, budget='h-1e5')
    msg = str(exc.value)
    # every guarded site: the estimate's own (tools/tfm_b_p3.py NODE_MEMORY_BYTES, necluster)
    # and tacc, which --build tacc adds (card F16, F34)
    assert set(B3.NODE_MEMORY_BYTES) == {'necluster'}
    assert "guards only the sites ['necluster', 'tacc']" in msg
    assert "NODE_MEMORY_BYTES ['necluster']" in msg
    assert 'p7b2' in msg and ts in msg
    assert calls == [ts] and not out.exists()


@pytest.mark.parametrize('ts', TC.MS_SETS)
@pytest.mark.parametrize('build', [TC.NECLUSTER_BUILD_NAME, TC.TACC_BUILD_NAME])
def test_t4_necluster_and_tacc_pass_the_guard(tmp_path, monkeypatch, ts, build):
    _fake_estimate(monkeypatch)
    with pytest.raises(_PastGuard):
        TC.eigen_replica_generate(tmp_path / 'deck', 201, tmp_path / 'ref', 'on',
                                  tmp_path / 'rep', build_name=build, tally_set=ts,
                                  budget='h-1e5')


def test_t4_necluster_estimate_above_the_node_is_still_refused(tmp_path, monkeypatch):
    _fake_estimate(monkeypatch, fits=False)
    with pytest.raises(ValueError, match='exceeds the necluster node memory'):
        TC.eigen_replica_generate(tmp_path / 'deck', 201, tmp_path / 'ref', 'on',
                                  tmp_path / 'rep', build_name='necluster', tally_set='ms',
                                  budget='h-1e5')


@pytest.mark.parametrize('build', [None, 'p7b2', 'necluster'])
def test_t4_p3_does_not_reach_the_guard(tmp_path, monkeypatch, build):
    calls = _fake_estimate(monkeypatch)
    with pytest.raises(_PastGuard):
        TC.eigen_replica_generate(tmp_path / 'deck', 3, tmp_path / 'ref', 'on',
                                  tmp_path / 'rep', build_name=build, tally_set='p3',
                                  budget='h-1e5')
    assert calls == []


@need_openmc
def test_t4_real_deck_p7b2_ms_refused_cli(tmp_path, capsys):
    deck = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
    out = tmp_path / 'rep'
    ref = write_json(tmp_path / 'ref' / B.RUN_INFO, {'inputs_sha256': {}}).parent
    assert TC.main(['eigen-replica', 'generate', '--deck-dir', str(deck), '--seed', '201',
                    '--reference-run-dir', str(ref), '--birth-inheritance', 'on',
                    '--out-dir', str(out), '--tally-set', 'ms', '--budget', 'h-1e5',
                    '--build', 'p7b2']) == 2
    assert "guards only the sites ['necluster', 'tacc']" in capsys.readouterr().err
    assert not out.exists()


# ============================================================ T5: source.h5 binding (MG)

FAKE_COMMIT = 'fedcba9876543210fedcba9876543210fedcba98'


def _fake_openmc(tmp_path):
    path = tmp_path / 'fake_openmc'
    path.write_text(textwrap.dedent(f'''\
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          printf 'OpenMC version 0.16.1-dev53\\nCommit hash: {FAKE_COMMIT}\\n'
          exit 0
        fi
        printf "not a statepoint" > statepoint.2.h5
        exit 0
        '''))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _mg_fs_dir(tmp_path, name='fs', record_source=True, source_on_disk=True):
    """A fixed-source MG run directory with dummy inputs, a source.h5 named
    by the spec (source_file.sha256) and, unless record_source is False, a
    successful run record listing it."""
    run = tmp_path / name
    run.mkdir()
    for n in TC.RUN_INPUTS:
        (run / n).write_text('<materials/>' if n == 'materials.xml' else f'dummy {n}')
    (run / 'source.h5').write_bytes(b'bank A ' + name.encode())
    src_sha = sha_file(run / 'source.h5')
    inputs = {n: sha_file(run / n) for n in TC.RUN_INPUTS}
    write_json(run / TC.SPEC, {'phase': TC.PHASE, 'kind': 'fixed source', 'inputs_sha256': inputs,
                               'meshes': {'X3': {'key': 'X3'}},
                               'settings': {'particles': 10, 'batches': 2},
                               'source_file': {'sha256': src_sha, 'n_sites': 5}})
    if record_source:
        (run / 'statepoint.2.h5').write_text('dummy statepoint')
        write_json(run / TC.RUN_INFO, {
            'tool': 'tfm_c mg-run', 'returncode': 0, 'inputs_sha256': inputs,
            'extra_inputs_sha256': {'source.h5': src_sha},
            'statepoints_sha256': {'statepoint.2.h5': sha_file(run / 'statepoint.2.h5')}})
    if not source_on_disk:
        (run / 'source.h5').unlink()
    return run, src_sha


def test_t5_mg_run_refuses_a_swapped_source_before_the_binary(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    fake = _fake_openmc(tmp_path)
    run, want = _mg_fs_dir(tmp_path, record_source=False)
    (run / 'source.h5').write_bytes(b'another bank')
    before = sorted(p.name for p in run.iterdir())
    with pytest.raises(ValueError, match='differs from the spec source_file sha256'):
        TC.mg_run(run, fake)
    assert TC.main(['mg-run', '--run-dir', str(run), '--openmc-binary', str(fake)]) == 2
    assert want in capsys.readouterr().err
    assert sorted(p.name for p in run.iterdir()) == before          # no log, no record
    (run / 'source.h5').unlink()
    with pytest.raises(ValueError, match='differs from the spec source_file sha256'):
        TC.mg_run(run, fake)
    assert not (run / TC.RUN_INFO).exists()


def test_t5_mg_run_with_the_spec_bank_records_it(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    fake = _fake_openmc(tmp_path)
    run, want = _mg_fs_dir(tmp_path, record_source=False)
    TC.mg_run(run, fake)
    info = read_json(run / TC.RUN_INFO)
    assert info['returncode'] == 0 and info['extra_inputs_sha256'] == {'source.h5': want}


def _fs_export_argv(run, out):
    return ['mg-fixed-source', 'export', '--run-dir', str(run), '--mesh', 'Q4',
            '--out-dir', str(out)]


def test_t5_load_run_binds_the_bank_of_the_spec(tmp_path, capsys):
    """Passing the source checks leads to the next refusal (mesh Q4 not
    tallied); failing them stops at the source binding."""
    ok, _ = _mg_fs_dir(tmp_path, 'ok')
    assert TC.main(_fs_export_argv(ok, tmp_path / 'o1')) == 2
    assert 'mesh Q4 not tallied' in capsys.readouterr().err
    gone, _ = _mg_fs_dir(tmp_path, 'gone', source_on_disk=False)   # recorded, not on disk
    assert TC.main(_fs_export_argv(gone, tmp_path / 'o2')) == 2
    assert 'mesh Q4 not tallied' in capsys.readouterr().err
    swapped, want = _mg_fs_dir(tmp_path, 'swapped')
    (swapped / 'source.h5').write_bytes(b'the review swap')
    with pytest.raises(ValueError, match='differs from the spec source_file sha256'):
        TC._load_run(swapped, 'fixed source')
    assert TC.main(_fs_export_argv(swapped, tmp_path / 'o3')) == 2
    assert 'differs from the spec source_file sha256' in capsys.readouterr().err
    rec, want = _mg_fs_dir(tmp_path, 'record')
    info = read_json(rec / TC.RUN_INFO)
    info['extra_inputs_sha256'] = {'source.h5': '0' * 64}
    write_json(rec / TC.RUN_INFO, info)
    with pytest.raises(ValueError, match='records no source.h5 with the spec sha256'):
        TC._load_run(rec, 'fixed source')
    norec, _ = _mg_fs_dir(tmp_path, 'norecord')
    info = read_json(norec / TC.RUN_INFO)
    del info['extra_inputs_sha256']
    write_json(norec / TC.RUN_INFO, info)
    assert TC.main(_fs_export_argv(norec, tmp_path / 'o4')) == 2
    assert 'records no source.h5' in capsys.readouterr().err
    assert not any((tmp_path / f'o{i}').exists() for i in range(1, 5))


@pytest.mark.parametrize('bad', ['absent', None, 'a string', {'n_sites': 5}])
def test_t5_fixed_source_spec_without_source_file_is_a_named_refusal(tmp_path, capsys, bad):
    """Owner 2026-11-24 ("Named refusal + fixture"): a fixed-source spec that
    names no source_file (absent, null, not a mapping, or without its sha256)
    is refused by name (ValueError, exit 2), never a bare KeyError or
    TypeError, and nothing is written."""
    run, _ = _mg_fs_dir(tmp_path, 'nosrc')
    spec = read_json(run / TC.SPEC)
    if bad == 'absent':
        del spec['source_file']
    else:
        spec['source_file'] = bad
    write_json(run / TC.SPEC, spec)
    with pytest.raises(ValueError, match='source_file'):
        TC._load_run(run, 'fixed source')
    out = tmp_path / 'o_nosrc'
    assert TC.main(_fs_export_argv(run, out)) == 2
    err = capsys.readouterr().err
    assert 'source_file' in err and 'KeyError' not in err and 'TypeError' not in err
    assert not out.exists()


def test_t5_eigenvalue_runs_are_not_bound_to_a_source(tmp_path):
    run, _ = _mg_fs_dir(tmp_path, 'eig')
    spec = read_json(run / TC.SPEC)
    spec['kind'] = 'eigenvalue'
    del spec['source_file']
    write_json(run / TC.SPEC, spec)
    info = read_json(run / TC.RUN_INFO)
    info['extra_inputs_sha256'] = {}
    write_json(run / TC.RUN_INFO, info)
    (run / 'source.h5').unlink()
    got = TC._load_run(run, 'eigenvalue')
    assert got[2] == run / 'statepoint.2.h5'


P6A_REL = Path('00runs') / 'tfm_c_mg' / '2026-10-03' / 'p6a-r1'


@pytest.fixture(scope='module')
def p6a():
    d = _record_dir(P6A_REL, Path('v7') / 'fixed_source' / TC.RUN_INFO)
    if d is None:
        pytest.skip('p6a-r1 MG runs absent (00runs/, not committed)')
    return d


def test_t5_every_mg_run_of_record_loads(p6a):
    """The precheck of T5: the two fixed-source runs bind their bank (the
    spec's sha256 is the run record's and the file's), and the 20 eigenvalue
    runs load as before."""
    for camp in ('v7', 'v8'):
        run = p6a / camp / 'fixed_source'
        info, spec, sp, _ = TC._load_run(run, 'fixed source')
        want = spec['source_file']['sha256']
        assert info['extra_inputs_sha256']['source.h5'] == want == sha_file(run / 'source.h5')
        for s in range(1, 11):
            TC._load_run(p6a / camp / f'eig_seed{s}', 'eigenvalue')


# ================================================================ T6: mg-generate budget

def _mg_cfg(tmp_path):
    import yaml
    mat = {'name': 'one_family', 'groups': 1,
           'units': {'D': 'cm', 'v': 'cm/s', 'sigma_a': '1/cm', 'nu_sigma_f': '1/cm',
                     'u': 'cm/s', 'beta': 'dimensionless', 'lambda': '1/s'},
           'medium': {'D': [0.8], 'v': 2.0e+5, 'sigma_a': 1.2e-2, 'nu_sigma_f': 1.25e-2,
                      'u': 0.0},
           'precursors': [{'beta': 0.0065, 'lambda': 0.08}]}
    (tmp_path / 'mat.yaml').write_text(yaml.safe_dump(mat, sort_keys=False))
    cfg = {'name': 'mg_t6', 'campaign': 'T', 'material': str(tmp_path / 'mat.yaml'),
           'geometry': {'lower_left': [0.0, 0.0, 0.0], 'upper_right': [30.0, 20.0, 20.0],
                        'boundary': 'reflective'},
           'meshes': {'X3': {'dims': [3, 1, 1]}},
           'mg_library': {'group_edges_eV': [1.0e-5, 2.0e+7], 'temperature_K': 294.0},
           'source_energy_eV': 1.0e+6,
           'eigenvalue': {'particles': 200, 'inactive': 4, 'active': 3, 'seeds': [3]}}
    (tmp_path / 'cfg.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    return tmp_path / 'cfg.yaml'


@pytest.mark.parametrize('flag,value', [('--particles', '0'), ('--active', '0'),
                                        ('--inactive', '-1'), ('--particles', '-5')])
def test_t6_non_positive_overrides_exit_2_before_anything(tmp_path, monkeypatch, capsys, flag,
                                                          value):
    cfg = _mg_cfg(tmp_path)
    monkeypatch.setitem(sys.modules, 'openmc', types.ModuleType('openmc'))  # no deck is built
    root = tmp_path / 'root'
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(root),
                    flag, value]) == 2
    assert flag in capsys.readouterr().err and not root.exists()


class _Settings(Exception):
    pass


@pytest.mark.parametrize('over,want', [({'inactive': 0}, (200, 3, 0)),
                                       ({}, (200, 7, 4)),
                                       ({'inactive': 1, 'particles': 50, 'active': 2}, (50, 3, 1))])
def test_t6_budget_reaches_the_settings_without_openmc(tmp_path, monkeypatch, over, want):
    """The budget handed to the OpenMC settings (particles, batches, inactive):
    an inactive override of 0 stays 0 (deck and settings stood in for)."""
    cfg = _mg_cfg(tmp_path)
    monkeypatch.setitem(sys.modules, 'openmc', types.ModuleType('openmc'))
    deck = tmp_path / 'deck_stub'
    deck.mkdir()
    for n in ('geometry.xml', 'materials.xml', TC.MGXS):
        (deck / n).write_text(f'stub {n}')
    monkeypatch.setattr(TC, 'ensure_deck', lambda c, d: {'path': str(deck), 'sha256': '0' * 64,
                                                         'definition': 'stub', 'files': {}})

    def settings(cfg_, mode, particles, batches, seed, inactive=None, **kw):
        raise _Settings((particles, batches, inactive))
    monkeypatch.setattr(TC, '_settings', settings)
    with pytest.raises(_Settings) as exc:
        TC.mg_generate(cfg, tmp_path / 'root', **over)
    assert exc.value.args[0] == want


@need_openmc
def test_t6_inactive_zero_is_recorded_as_zero(tmp_path):
    cfg = _mg_cfg(tmp_path)
    root = tmp_path / 'root'
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(root),
                    '--inactive', '0']) == 0
    spec = read_json(root / 'eig_seed3' / TC.SPEC)
    assert spec['settings']['inactive'] == 0 and spec['settings']['batches'] == 3
    b = spec['budget']
    assert (b['inactive'], b['active'], b['batches'], b['particles']) == (0, 3, 3, 200)
    assert (b['histories_total'], b['histories_active']) == (600, 600)
    assert b['source'] == 'override (pilot)'
    camp = read_json(root / TC.CAMPAIGN)
    assert camp['budget'] == {'particles': 200, 'inactive': 0, 'active': 3, 'batches': 3}
    import xml.etree.ElementTree as ET
    st = ET.parse(root / 'eig_seed3' / 'settings.xml').getroot()
    assert st.findtext('inactive').strip() == '0' and st.findtext('batches').strip() == '3'
    # without overrides: the config values, recorded as such
    root2 = tmp_path / 'root2'
    assert TC.main(['mg-generate', '--config', str(cfg), '--root', str(root2)]) == 0
    b2 = read_json(root2 / 'eig_seed3' / TC.SPEC)['budget']
    assert (b2['inactive'], b2['batches'], b2['source']) == (4, 7, 'config')


# ===================================================== T7: --subset-sites union count

@need_openmc
def test_t7_subset_records_the_union_before_the_draw(tmp_path):
    import test_tfm_h_p1d as D   # synthetic banked source exports of the tracked deck
    exps = D._src_exports(tmp_path / 'w')
    f1 = D._own(exps[0], D._h5_bank(tmp_path / 'b140.h5', 40, start=5000), 'source.140.h5')
    f2 = D._own(exps[1], D._h5_bank(tmp_path / 'b130.h5', 30, delayed_every=3, start=6000),
                'source.130.h5')
    TC.ce_fs_generate(None, tmp_path / 'sub', meshes=('R1',), particles=100, batches=3,
                      seed=831, birth_inheritance='on', build_name='necluster',
                      source_exports=exps, subset_sites=10,
                      from_source_points=[f'{f1}={sha_file(f1)}', f'{f2}={sha_file(f2)}'],
                      subset_seed=901)
    sel = read_json(tmp_path / 'sub' / TC.CE_SPEC)['source_selection']
    assert sel['n_sites_in_files'] == 70
    assert sel['n_sites_before_selection'] == 20
    assert [r['n_sites_in_file'] for r in sel['subset']['files']] == [40, 30]
    # the default --source-exports record carries no such key
    TC.ce_fs_generate(None, tmp_path / 'dflt', meshes=('R1',), particles=100, batches=3,
                      seed=831, birth_inheritance='on', build_name='necluster',
                      source_exports=exps)
    spec = read_json(tmp_path / 'dflt' / TC.CE_SPEC)
    assert 'n_sites_in_files' not in json.dumps(spec)


# ================================================================== T8: classify needs X0

def test_t8_classify_without_x0_is_a_usage_error(tmp_path, capsys):
    out = tmp_path / 'cls'
    argv = ['classify', '--old', str(tmp_path / 'o'), '--off', str(tmp_path / 'f'),
            '--on', str(tmp_path / 'n'), '--reference-statepoint', str(tmp_path / 'sp.h5'),
            '--out-dir', str(out)]
    with pytest.raises(SystemExit) as exc:
        TC.main(argv)
    assert exc.value.code == 2 and '--x0' in capsys.readouterr().err
    assert not out.exists()


def test_t8_classify_function_requires_x0(tmp_path):
    out = tmp_path / 'cls'
    with pytest.raises(ValueError, match='X0 record'):
        TC.classify(tmp_path / 'o', tmp_path / 'f', tmp_path / 'n', tmp_path / 'sp.h5', out,
                    x0=None)
    assert not out.exists()
    with pytest.raises(TypeError):
        TC.classify(tmp_path / 'o', tmp_path / 'f', tmp_path / 'n', tmp_path / 'sp.h5', out)


P7B4_REL = Path('00runs') / 'tfm_c' / '2026-10-09' / 'p7b4-r1' / 'records'


@pytest.fixture(scope='module')
def p7b4():
    d = _record_dir(P7B4_REL, Path('classification') / 'classification.json')
    if d is None:
        pytest.skip('p7b4-r1 N2 records absent (00runs/, not committed)')
    return d


def test_t8_both_n2_records_carry_the_x0_record(p7b4):
    x0 = p7b4 / 'x0' / 'x0.json'
    assert read_json(x0)['kind'] == TC.KIND_X0
    for name in ('classification', 'classification_r2'):
        rec = read_json(p7b4 / name / 'classification.json')
        assert rec['x0'] is not None and rec['x0']['sha256'] == sha_file(x0), name


# =================================================== T9: an absent fixed-source report

def test_t9_reason_names_the_config_meshes():
    assert TC._fs_not_run({'kernels': {}}, 'B1') == \
        'not run: the config names no fixed-source mesh'
    got = TC._fs_not_run({'kernels': {'B4': object()}}, 'B1')
    assert got.startswith('not run: ') and "['B4']" in got and 'B1' in got


@pytest.mark.parametrize('camp,cfg,key', [('v7', 'mg_v7_infinite_1g.yaml', 'fixed_source_B1'),
                                          ('v8', 'mg_v8_slab_1g.yaml', 'fixed_source_X20')])
def test_t9_mg_gates_without_fixed_source_records_the_reason(tmp_path, monkeypatch, p6a, camp,
                                                            cfg, key):
    """mg-gates on the campaign of record with the config's fixed_source block
    taken away (the config record otherwise the campaign's): the report is the
    reason string, never null. V8 with fewer series modes (as test_tfm_c_p6b)."""
    real = TC.load_config

    def no_fs(path):
        c = real(path)
        c['content'] = {k: v for k, v in c['content'].items() if k != 'fixed_source'}
        return c
    monkeypatch.setattr(TC, 'load_config', no_fs)
    if camp == 'v8':
        for k, v in {'SERIES_TERMS': 2 ** 12, 'SERIES_CHECK_TERMS': 2 ** 10,
                     'MOMENT_TERMS': 2 ** 17, 'MOMENT_TERMS_CHECK': 2 ** 16}.items():
            monkeypatch.setattr(TC, k, v)
    out = tmp_path / camp
    TC.mg_gates(p6a / camp, ROOT / 'configs' / 'tfm' / cfg, out)
    rep = read_json(out / 'gates.json')['reports']
    assert rep[key] == 'not run: the config names no fixed-source mesh'


# ======================================================================= T10: help text

def _help(argv, capsys):
    with pytest.raises(SystemExit):
        TC.main(argv + ['--help'])
    return ' '.join(capsys.readouterr().out.split())


def test_t10_source_points_and_seed_help(capsys):
    h = _help(['eigen-replica', 'generate'], capsys)
    step = 10
    full = list(range(50 + step, 150 + 1, step))           # inactive 50, 150 batches
    assert full[0] == 60 and full[-1] == 150
    pilot = list(range(50 + step, 55 + 1, step)) or [55]    # 55 batches: only the last
    assert pilot == [55]
    assert '60, 70, ..., 150' in h and '55 at the pilots' in h
    seeds = {}
    for budget, part in (('h-1e5', 1e5), ('h-5e4', 5e4), ('h-2.5e4', 2.5e4)):
        n = int(2e8 / (100 * part))
        n_ms = int(5e7 / (100 * part))
        seeds[budget] = (f'1..{n}', f'201..{200 + n_ms}')
    assert ', '.join(s[0] for s in seeds.values()) in h          # 1..20, 1..40, 1..80
    assert ', '.join(s[1] for s in seeds.values()) in h          # 201..205, 201..210, 201..220
    assert '1001..1999' in h and '1..20' in h


# ============================================================= T11: site-only options

def _ce_run_argv(tmp_path, *extra):
    return ['fixed-source', 'run', '--run-dir', str(tmp_path / 'run'), '--openmc-binary',
            str(tmp_path / 'openmc'), *extra]


@pytest.mark.parametrize('extra', [('--prior-wall-s', '3600'), ('--preflight-wait-s', '10'),
                                   ('--prior-wall-s', '0'), ('--preflight-wait-s', '300')])
def test_t11_site_values_without_site_exit_2(tmp_path, monkeypatch, capsys, extra):
    called = []
    monkeypatch.setattr(TC, 'ce_fs_run', lambda *a, **k: called.append(a))
    monkeypatch.setattr(TC, 'ce_fs_site_run', lambda *a, **k: called.append(a))
    assert TC.main(_ce_run_argv(tmp_path, *extra)) == 2
    err = ' '.join(capsys.readouterr().err.split())
    assert 'need --site' in err
    for opt in ('--worker-index', '--env-record', '--site-config-sha256', '--cap-s',
                '--prior-wall-s', '--project-from', '--preflight-wait-s', '--node-index',
                '--job-preflight', '--job-preflight-sha256', '--packed'):
        assert opt in err, opt
    assert called == []


def test_t11_no_site_option_runs_the_plain_path(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(TC, 'ce_fs_run', lambda *a, **k: called.append(('plain', a)) or
                        tmp_path / 'x')
    assert TC.main(_ce_run_argv(tmp_path)) == 0
    assert [c[0] for c in called] == ['plain']


@pytest.mark.parametrize('extra,want', [((), (0.0, 300.0)),
                                        (('--prior-wall-s', '12.5'), (12.5, 300.0)),
                                        (('--preflight-wait-s', '7'), (0.0, 7.0)),
                                        (('--prior-wall-s', '1', '--preflight-wait-s', '2'),
                                         (1.0, 2.0))])
@pytest.mark.parametrize('cmd,target', [(['fixed-source', 'run'], 'ce_fs_site_run'),
                                        (['eigen-replica', 'run'], 'eigen_replica_run'),
                                        (['eg-control', 'run'], 'eg_run')])
def test_t11_site_runs_get_the_defaults(tmp_path, monkeypatch, extra, want, cmd, target):
    got = []
    monkeypatch.setattr(TC, target, lambda *a, **k: got.append(k) or tmp_path / 'x')
    argv = cmd + ['--run-dir', str(tmp_path / 'run'), '--openmc-binary',
                  str(tmp_path / 'openmc'), '--site', 'tnas', *extra]
    assert TC.main(argv) == 0
    assert len(got) == 1
    k = got[0]
    assert (k['prior_wall_s'], k['preflight_wait_s']) == want
    assert type(k['prior_wall_s']) is float and type(k['preflight_wait_s']) is float
