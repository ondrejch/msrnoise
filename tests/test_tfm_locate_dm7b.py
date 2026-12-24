"""Recorded paths at another root (TASK-20261202-05 DM7b; owner 2026-12-09, "yes, store
relative paths").

``msrnoise.tfm.validate._locate`` resolves a path that a record cites: an absolute path
that exists is returned as is; an absolute path that does not exist and has a ``00runs``
component is searched as its tail from its FIRST ``00runs`` component, as a relative path
is, against ``base``, its ancestors (nearest first), then the working directory, a file
anywhere before a directory anywhere; a missing absolute path without ``00runs`` and a
path found nowhere are returned as recorded. The callers (``_file_json``,
``_neutrality_reference``, the build-record check of ``load_build_link``) still verify the
sha256 of what was found.

``tools/tfm_c.py build-link`` stores the paths it cites (build record, neutrality,
convention, the clean-base statepoint when absolute, the kernel directories) as the tail of
the resolved path from its first ``00runs`` component when the record's directory lies in
that tree (under the part before it), otherwise absolute as before; ``load_build_link``
accepts both forms.

Every tree is synthetic, under ``tmp_path``; a recorded root that does not exist stands for
the original host's root (``NOWHERE``). Since ``tmp_path`` may itself lie under a
``00runs/`` directory (``scripts/run_suite.py`` puts the basetemp there), every missing
recorded path is built under ``NOWHERE``, and expected tails are taken from the recorded
string itself. The working directory is an empty directory of its own in every test. No
path probe, git call or subprocess runs at import; every ``GIT_*`` variable is removed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from msrnoise import tfm
from msrnoise.tfm import validate
from msrnoise.tfm.layout import TFMDataError

ROOT = Path(__file__).resolve().parents[1]


def _load_tool():
    spec = importlib.util.spec_from_file_location('_tfm_c_for_locate_dm7b',
                                                  ROOT / 'tools' / 'tfm_c.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load_tool()

# a recorded root that does not exist (the original run host's checkout)
NOWHERE = '/nonexistent-dm7b-restore-root/home/u/git/noisedt-sim'
# the card's clean-base reference (validate.BUILD_LINK_CLEAN_BASE_SHA256), copied here
CLEAN_BASE_SHA = 'd8c9a5398f3ef430636a2654b60f8d0be800e3ddb8e466470243fb4adc44b45e'
V2_KEY = ('TFM-C P7', 'ce fixed-source kernel', 2)
LIB = hashlib.sha256(b'dm7b synthetic libopenmc').hexdigest()
EXE = hashlib.sha256(b'dm7b synthetic openmc executable').hexdigest()
COMMIT = 'ab' * 20
SUB = '00runs/dm7b_synthetic'        # every synthetic record below a name no real record uses


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key)
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    if os.path.lexists('/' + NOWHERE.split('/')[1]):
        pytest.skip(f'{NOWHERE} exists on this host')
    return cwd


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, text='x\n') -> Path:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def write_json(p, obj) -> str:
    write(p, json.dumps(obj, indent=1))
    return sha_file(p)


def first_tail(recorded: str) -> Path:
    """The spec's tail: from the FIRST ``00runs`` component on."""
    parts = Path(recorded).parts
    return Path(*parts[parts.index('00runs'):])


def last_tail(recorded: str) -> Path:
    parts = Path(recorded).parts
    i = len(parts) - 1 - parts[::-1].index('00runs')
    return Path(*parts[i:])


# =========================================================================== _locate

def test_spec_helpers_differ_on_a_nested_00runs():
    r = NOWHERE + '/00runs/a/00runs/b/f.json'
    assert first_tail(r) == Path('00runs/a/00runs/b/f.json')
    assert last_tail(r) == Path('00runs/b/f.json')


@pytest.mark.parametrize('kind', ['file', 'dir'])
def test_existing_absolute_path_is_returned_unchanged(tmp_path, _env, kind):
    """An existing absolute path wins over copies of its tails at base, its ancestors and the
    working directory (no search for an existing path)."""
    orig = tmp_path / 'orig' / '00runs' / 'dm7b_synthetic' / 'a' / 'f.json'
    if kind == 'file':
        write(orig)
    else:
        orig.mkdir(parents=True)
    base = tmp_path / 'new' / '00runs' / 'rec'
    for tail in {first_tail(str(orig)), last_tail(str(orig))}:
        for anc in (base, tmp_path / 'new', _env):
            write(anc / tail, 'decoy\n')
    assert validate._locate(str(orig), base) == orig


def test_existing_absolute_path_without_00runs_is_returned_unchanged(tmp_path, _env):
    orig = write(tmp_path / 'plain' / 'f.json')
    base = tmp_path / 'new' / 'rec'
    write(base / 'f.json', 'decoy\n')
    write(_env / 'f.json', 'decoy\n')
    assert validate._locate(str(orig), base) == orig


def test_missing_absolute_path_found_by_its_tail_at_an_ancestor(tmp_path):
    rec = NOWHERE + '/' + SUB + '/r/f.json'
    new = tmp_path / 'new'
    got = write(new / SUB / 'r' / 'f.json')
    base = new / SUB / 'link'
    assert validate._locate(rec, base) == got
    # nearest ancestor first: a copy at base itself wins over the one higher up
    near = write(base / SUB / 'r' / 'f.json')
    assert validate._locate(rec, base) == near


def test_tail_is_taken_from_the_first_00runs(tmp_path):
    """A recorded path holding two ``00runs`` components is searched from the first: a copy
    of the shorter (last) tail is not taken."""
    rec = NOWHERE + '/00runs/dm7b_a/00runs/dm7b_b/f.json'
    new = tmp_path / 'new'
    right = write(new / '00runs' / 'dm7b_a' / '00runs' / 'dm7b_b' / 'f.json')
    write(new / '00runs' / 'dm7b_b' / 'f.json', 'decoy: the last tail\n')
    base = new / '00runs' / 'dm7b_rec'
    assert validate._locate(rec, base) == right
    # and with only the last tail's copy present nothing is found: the recorded path
    right.unlink()
    assert validate._locate(rec, base) == Path(rec)


def test_missing_absolute_path_without_00runs_is_returned_as_recorded(tmp_path, _env):
    rec = NOWHERE + '/runs/dm7b_synthetic/a/f.json'
    base = tmp_path / 'new' / 'rec'
    parts = Path(rec).parts
    for anc in (base, tmp_path / 'new', tmp_path, _env):
        for k in range(1, len(parts)):           # every tail of the recorded path
            write(anc / Path(*parts[k:]), 'decoy\n')
    assert validate._locate(rec, base) == Path(rec)


def test_nothing_found_returns_the_recorded_absolute_path(tmp_path):
    rec = NOWHERE + '/' + SUB + '/gone/f.json'
    got = validate._locate(rec, tmp_path / 'new' / SUB / 'link')
    assert got == Path(rec) and got.is_absolute()
    rel = SUB + '/gone/f.json'
    assert validate._locate(rel, tmp_path / 'new' / SUB / 'link') == Path(rel)


def test_a_directory_is_found_when_no_file_is(tmp_path):
    """A recorded export directory (the kernels' form) is found by its tail."""
    rec = NOWHERE + '/' + SUB + '/fs_seed701/export_A'
    new = tmp_path / 'new'
    d = new / SUB / 'fs_seed701' / 'export_A'
    d.mkdir(parents=True)
    assert validate._locate(rec, new / SUB / 'link') == d
    # a relative directory is found the same way
    assert validate._locate(SUB + '/fs_seed701/export_A', new / SUB / 'link') == d


def test_files_anywhere_before_directories_anywhere(tmp_path, _env):
    """A directory at base (searched first) loses to a file at a higher ancestor, and to a file
    in the working directory (searched last)."""
    rec = NOWHERE + '/' + SUB + '/k/x'
    new = tmp_path / 'new'
    base = new / SUB / 'link'
    (base / SUB / 'k' / 'x').mkdir(parents=True)
    cwd_file = write(_env / SUB / 'k' / 'x')
    assert validate._locate(rec, base) == cwd_file
    up = write(new / SUB / 'k' / 'x')
    assert validate._locate(rec, base) == up


def test_base_and_its_ancestors_before_the_working_directory(tmp_path, _env):
    rec = NOWHERE + '/' + SUB + '/k/f.json'
    new = tmp_path / 'new'
    base = new / SUB / 'link'
    cwd_copy = write(_env / SUB / 'k' / 'f.json')
    assert validate._locate(rec, base) == cwd_copy          # the working directory is searched
    up = write(new / SUB / 'k' / 'f.json')
    assert validate._locate(rec, base) == up                # but after base's ancestors
    # the same order for a relative recorded path
    assert validate._locate(SUB + '/k/f.json', base) == up


# ====================================================== callers verify the sha256 after a fallback

def test_file_json_verifies_the_located_copy(tmp_path):
    rec = NOWHERE + '/' + SUB + '/c/manifest.json'
    new = tmp_path / 'new'
    copy = new / SUB / 'c' / 'manifest.json'
    sha = write_json(copy, {'a': 1})
    base = new / SUB / 'link'
    p, obj, why = validate._file_json(rec, base, sha)
    assert (p, obj, why) == (copy, {'a': 1}, '')
    write_json(copy, {'a': 2})
    p, obj, why = validate._file_json(rec, base, sha)
    assert p == copy and obj is None and 'differs from the recorded' in why


def test_neutrality_reference_verifies_the_located_copy(tmp_path):
    rec = NOWHERE + '/' + SUB + '/n/manifest.json'
    new = tmp_path / 'new'
    copy = new / SUB / 'n' / 'manifest.json'
    nm = {'pass': True, 'reference_clean_base': {'statepoint_sha256': CLEAN_BASE_SHA},
          'binary': {'openmc_v_output': v_output(COMMIT)}}
    sha = write_json(copy, nm)
    base = new / SUB / 'link'
    r = validate.CheckRecord({})
    ref, vals = validate._neutrality_reference(
        r, {'manifest': {'path': rec, 'sha256': sha}}, [(LIB, COMMIT)], base)
    assert ref == CLEAN_BASE_SHA and vals['path_resolved'] == str(copy)
    assert r.checks['gate_record_neutrality_reference']['status'] == 'pass'
    write_json(copy, dict(nm, extra=1))
    r = validate.CheckRecord({})
    ref, vals = validate._neutrality_reference(
        r, {'manifest': {'path': rec, 'sha256': sha}}, [(LIB, COMMIT)], base)
    c = r.checks['gate_record_neutrality_reference']
    assert ref is None and (c['status'], c['refusal']) == ('fail', True)


# ========================================================================= build-link world

def v_output(commit):
    return ('OpenMC version 0.16.1-dev67\n' + f'Commit hash: {commit}\n'
            + 'MPI enabled:           no\n')


# the cited records' tails (repository-relative)
T_BR = SUB + '/tfm_c/2026-10-08/p7b2-build/build_record.json'
T_NEUT = SUB + '/tfm_c/2026-10-09/p7b4-r1/records/neutrality/manifest.json'
T_CONV = SUB + '/tfm_c/2026-10-09/p7b4-r1/records/convention/manifest.json'
T_SP = SUB + '/tfm_b_p1/2026-10-01/clean_base/statepoint.150.h5'
T_KERN = (SUB + '/tfm_c/2026-10-09/p7c-r1/fs_seed701/export_A',
          SUB + '/tfm_c/2026-10-09/p7c-r1/fs_seed701/export_R1')
T_LINK = SUB + '/tfm_c/2026-10-09/p7c-r1/build_link/manifest.json'


def cited_records(root: Path, cite: str, monkeypatch) -> dict:
    """The build record, D3 neutrality manifest, D4 convention record and two version-2 CE
    kernel manifests under ``root``, as the build link reads them; the kernels' and the
    neutrality manifest's build-record path cite ``cite`` (the recorded root). The build
    record's sha256 is made the build of record's (validate and tool constants)."""
    br = {'sha256': {'prefix_bin': EXE, 'prefix_lib': LIB}, 'branch_head': COMMIT,
          'openmc_v_prefix': v_output(COMMIT),
          'opt_in': {'settings_xml_element': 'secondary_birth_inheritance'}}
    brsha = write_json(root / T_BR, br)
    monkeypatch.setattr(validate, 'BUILD_LINK_BUILD_RECORD_SHA256', brsha)
    monkeypatch.setattr(TC, 'BUILD_RECORD_SHA256', brsha)
    nm = {'kind': 'tfm_c neutrality', 'phase': 'TFM-C P7b4', 'pass': True,
          'reference_clean_base': {'statepoint': cite + '/' + T_SP,
                                   'statepoint_sha256': CLEAN_BASE_SHA},
          'binary': {'openmc_v_output': v_output(COMMIT), 'executable_sha256': EXE,
                     'libopenmc_sha256': LIB, 'build_record_sha256': brsha}}
    nsha = write_json(root / T_NEUT, nm)
    csha = write_json(root / T_CONV, {'kind': 'tfm_c convention measurement',
                                      'phase': 'TFM-C P7b4', 'verdict': 'P3/P5 stand'})
    ks = {}
    for i, t in enumerate(T_KERN):
        km = {'phase': V2_KEY[0], 'kind': V2_KEY[1], 'artifact_schema_version': V2_KEY[2],
              'openmc_run_binary': {'libopenmc': {'sha256': LIB}, 'commit_hash_printed': COMMIT},
              'build_record': {'path': cite + '/' + T_BR, 'sha256': brsha},
              'secondary_birth_inheritance': True, 'seed': 701, 'mesh_key': ('A', 'R1')[i]}
        ks[write_json(root / t / 'manifest.json', km)] = t
    return {'brsha': brsha, 'nsha': nsha, 'csha': csha, 'kernels': ks, 'nm': nm}


def hand_link(root: Path, cite: str, w: dict) -> tuple[Path, str]:
    """A build-link record written by hand at ``root/T_LINK``, its paths cited under ``cite``
    (``cite + '/'`` + tail; ``cite`` empty: the relative form)."""
    at = (lambda t: f'{cite}/{t}') if cite else (lambda t: t)
    rec = {'artifact_schema_version': 1, 'kind': 'tfm_c build link', 'phase': 'TFM-C P7b',
           'build_record': {'path': at(T_BR), 'sha256': w['brsha']},
           'build': {'libopenmc_sha256': LIB, 'commit_printed': COMMIT, 'executable_sha256': EXE},
           'neutrality': {'path': at(T_NEUT), 'sha256': w['nsha'], 'pass': True},
           'reference_clean_base': {'statepoint_sha256': CLEAN_BASE_SHA, 'statepoint': at(T_SP)},
           'convention': {'path': at(T_CONV), 'sha256': w['csha'], 'verdict': 'P3/P5 stand'},
           'secondary_birth_inheritance': True,
           'kernels': {k: at(t) for k, t in w['kernels'].items()}}
    return root / T_LINK, write_json(root / T_LINK, rec)


def assert_clean(g, root: Path, w: dict):
    assert isinstance(g, validate.GateRecord)
    assert g.record.refusals == [] and g.record.warnings == []
    assert g.neutrality_reference == CLEAN_BASE_SHA
    assert g.builds == [(LIB, COMMIT)]
    assert g.pinned_artifacts == {k: str(root / t) for k, t in w['kernels'].items()}
    v = g.record.checks['build_link_build_record']['values']
    assert v['present'] is True and v['sha256'] == w['brsha']
    assert g.neutrality_manifest['path_resolved'] == str(root / T_NEUT)


# ==================================================== restore: absolute records at another root

@pytest.mark.parametrize('cwd_is_root', [False, True])
def test_restored_absolute_build_link_resolves_by_its_tails(tmp_path, monkeypatch, cwd_is_root):
    """A build link whose every path is absolute under a root that does not exist (the
    record of record's form), restored with its cited records under another root: the
    loader finds each by its tail from the record's ancestors, the working directory being
    elsewhere or the restored root."""
    restored = tmp_path / 'restored'
    w = cited_records(restored, NOWHERE, monkeypatch)
    path, sha = hand_link(restored, NOWHERE, w)
    if cwd_is_root:
        monkeypatch.chdir(restored)
    for g in (validate.load_build_link(path, sha), tfm.load_gate_record(path, sha),
              tfm.load_gate_record(path.parent, sha)):
        assert_clean(g, restored, w)


def test_restored_absolute_build_link_from_the_working_directory_only(tmp_path, monkeypatch):
    """The record alone copied elsewhere (no cited record beside it): the working directory,
    the restored root, still supplies the cited records."""
    restored = tmp_path / 'restored'
    w = cited_records(restored, NOWHERE, monkeypatch)
    path, sha = hand_link(restored, NOWHERE, w)
    lone = tmp_path / 'lone' / 'build_link' / 'manifest.json'
    lone.parent.mkdir(parents=True)
    shutil.copy2(path, lone)
    monkeypatch.chdir(restored)
    assert_clean(validate.load_build_link(lone, sha), restored, w)


def test_restored_absolute_build_link_missing_its_records_is_refused(tmp_path, monkeypatch):
    """Without the restored records (the DM7 gap) the record is refused on the neutrality,
    convention and kernels, the build record a warning."""
    restored = tmp_path / 'restored'
    w = cited_records(restored, NOWHERE, monkeypatch)
    path, sha = hand_link(restored, NOWHERE, w)
    for t in (T_BR, T_NEUT, T_CONV):
        (restored / t).unlink()
    for t in T_KERN:
        shutil.rmtree(restored / t)
    with pytest.raises(TFMDataError) as exc:
        validate.load_build_link(path, sha)
    r = exc.value.record
    assert set(r.refusals) == {'build_link_neutrality', 'build_link_convention',
                               'build_link_kernels'}
    assert 'build_link_build_record' in r.warnings
    assert 'gate_record_neutrality_reference' in r.warnings     # not on disk: cannot link


TAMPER = [('build_record', T_BR, {'build_link_build_record'}),
          ('neutrality', T_NEUT, {'build_link_neutrality', 'gate_record_neutrality_reference'}),
          ('convention', T_CONV, {'build_link_convention'}),
          ('kernel', T_KERN[0] + '/manifest.json', {'build_link_kernels'})]


@pytest.mark.parametrize('form', ['absolute', 'relative'])
@pytest.mark.parametrize('what,tail,expect', TAMPER, ids=[t[0] for t in TAMPER])
def test_restored_record_with_another_sha256_is_refused(tmp_path, monkeypatch, form, what, tail,
                                                        expect):
    """A located copy whose bytes differ from the recorded sha256 (valid JSON, one key added)
    is refused, after the tail fallback (absolute form) as for a relative path."""
    restored = tmp_path / 'restored'
    w = cited_records(restored, NOWHERE, monkeypatch)
    path, sha = hand_link(restored, NOWHERE if form == 'absolute' else '', w)
    assert_clean(validate.load_build_link(path, sha), restored, w)
    obj = json.loads((restored / tail).read_text())
    obj['tampered'] = True
    write_json(restored / tail, obj)
    with pytest.raises(TFMDataError) as exc:
        validate.load_build_link(path, sha)
    assert set(exc.value.record.refusals) == expect


def test_relative_build_link_loads_from_any_root(tmp_path, monkeypatch):
    """The relative form: the same record at two roots, loaded at each from an unrelated
    working directory."""
    a = tmp_path / 'a'
    w = cited_records(a, NOWHERE, monkeypatch)
    path, sha = hand_link(a, '', w)
    assert_clean(validate.load_build_link(path, sha), a, w)
    b = tmp_path / 'b' / 'deeper'
    shutil.copytree(a, b)
    shutil.rmtree(a)
    assert_clean(validate.load_build_link(b / T_LINK, sha), b, w)


# ============================================================================ the writer

def test_tree_rel_units():
    """``_tree_rel`` on synthetic paths that need not exist: the tail from the first
    ``00runs`` when the record's directory lies under the part before it, else absolute."""
    r = '/nonexistent-dm7b-tree'
    tr = TC._tree_rel
    assert tr(f'{r}/T/00runs/a/f.json', f'{r}/T/00runs/link') == '00runs/a/f.json'
    assert tr(f'{r}/T/00runs/a/f.json', f'{r}/T/x/link') == '00runs/a/f.json'
    assert tr(f'{r}/T/00runs/a/00runs/b/f.json', f'{r}/T/00runs/link') == \
        '00runs/a/00runs/b/f.json'
    assert tr(f'{r}/T/00runs/a/00runs/b/f.json', f'{r}/T/00runs/a/link') == \
        '00runs/a/00runs/b/f.json'
    # outside the tree: absolute, as before
    assert tr(f'{r}/T/00runs/a/f.json', f'{r}/U/link') == f'{r}/T/00runs/a/f.json'
    assert tr(f'{r}/T/00runs/a/00runs/b/f.json', f'{r}/T/00runs/a/00runs/link') == \
        '00runs/a/00runs/b/f.json'
    assert tr(f'{r}/T/00runs/a/00runs/b/f.json', f'{r}/U/00runs/a/link') == \
        f'{r}/T/00runs/a/00runs/b/f.json'
    # a sibling whose name only starts like the tree's root is outside
    assert tr(f'{r}/T/00runs/a/f.json', f'{r}/T2/00runs/link') == f'{r}/T/00runs/a/f.json'
    # no 00runs: absolute
    assert tr(f'{r}/T/runs/a/f.json', f'{r}/T/link') == f'{r}/T/runs/a/f.json'
    # the resolved form
    assert tr(f'{r}/T/00runs/a/../b/f.json', f'{r}/T/00runs/link') == '00runs/b/f.json'


def _expected_form(cited: Path, out_dir: Path) -> str:
    """The spec: the tail from the first ``00runs`` of the resolved cited path when the
    resolved out_dir lies under the part before it; else the resolved absolute path."""
    parts = cited.resolve().parts
    i = parts.index('00runs')
    if out_dir.resolve().is_relative_to(Path(*parts[:i])):
        return '/'.join(parts[i:])
    return str(cited.resolve())


def _write_link(tree: Path, out_dir: Path, monkeypatch, *, sp_absolute=True):
    """``TC.build_link`` over records under ``tree/00runs/dm7b_nest/`` (a second ``00runs``
    inside the tree: the first and the last ``00runs`` differ)."""
    root = tree / '00runs' / 'dm7b_nest'
    w = cited_records(root, str(tree / '00runs' / 'dm7b_nest'), monkeypatch)
    if not sp_absolute:
        nm = dict(w['nm'], reference_clean_base=dict(w['nm']['reference_clean_base'],
                                                     statepoint=T_SP))
        w['nsha'] = write_json(root / T_NEUT, nm)
        w['nm'] = nm
    out = TC.build_link(root / T_BR, (root / T_NEUT).parent, (root / T_CONV).parent, 'on',
                        [root / t for t in T_KERN], out_dir)
    return root, w, out


def test_writer_stores_tree_relative_paths(tmp_path, monkeypatch):
    """Inside the tree: build record, neutrality, convention, clean-base statepoint and both
    kernel paths are the tails from the first ``00runs``; the loader accepts the record."""
    tree = tmp_path / 'tree'
    out_dir = tree / '00runs' / 'dm7b_link'
    root, w, out = _write_link(tree, out_dir, monkeypatch)
    lk = json.loads(out.read_text())
    fields = {'build_record': lk['build_record']['path'], 'neutrality': lk['neutrality']['path'],
              'convention': lk['convention']['path'],
              'statepoint': lk['reference_clean_base']['statepoint'],
              **{f'kernel:{t}': lk['kernels'][k] for k, t in w['kernels'].items()}}
    cited = {'build_record': root / T_BR, 'neutrality': root / T_NEUT,
             'convention': root / T_CONV, 'statepoint': root / T_SP,
             **{f'kernel:{t}': root / t for t in T_KERN}}
    assert len(fields) == 6 and set(lk['kernels']) == set(w['kernels'])
    for k, v in fields.items():
        assert not Path(v).is_absolute() and v.startswith('00runs/'), (k, v)
        assert v == _expected_form(cited[k], out_dir), k
        # the whole nested path under the tree (the first 00runs, not the last)
        tail = cited[k].resolve().relative_to(tree.resolve()).as_posix()
        assert v.endswith(tail), (k, v, tail)
    assert lk['build_record']['sha256'] == w['brsha']
    assert (lk['neutrality']['sha256'], lk['convention']['sha256']) == (w['nsha'], w['csha'])
    g = tfm.load_gate_record(out, sha_file(out))
    assert_clean(g, root, w)
    if '00runs' in tmp_path.resolve().parts:
        return      # the tails start at the outer tree's 00runs: a move breaks them (by design)
    # moved whole to another root, from another working directory: still loads
    moved = tmp_path / 'moved' / 'x'
    shutil.copytree(tree, moved)
    shutil.rmtree(tree)
    g = tfm.load_gate_record(moved / '00runs' / 'dm7b_link' / 'manifest.json', sha_file(
        moved / '00runs' / 'dm7b_link' / 'manifest.json'))
    assert_clean(g, moved / '00runs' / 'dm7b_nest', w)


def test_writer_keeps_a_relative_statepoint_as_is(tmp_path, monkeypatch):
    tree = tmp_path / 'tree'
    _, _, out = _write_link(tree, tree / '00runs' / 'dm7b_link', monkeypatch, sp_absolute=False)
    assert json.loads(out.read_text())['reference_clean_base']['statepoint'] == T_SP


def test_writer_outside_the_tree(tmp_path, monkeypatch):
    """An output directory outside the cited records' tree: the paths stay absolute (when
    ``tmp_path`` itself lies under a ``00runs/`` directory, every directory under it is inside
    that outer tree, and the spec's form there is relative: checked by the rule; the
    outside case is then covered by ``test_tree_rel_units``)."""
    tree = tmp_path / 'tree'
    out_dir = tmp_path / 'elsewhere' / 'link'
    root, w, out = _write_link(tree, out_dir, monkeypatch)
    lk = json.loads(out.read_text())
    outside = '00runs' not in tmp_path.resolve().parts
    pairs = [(lk['build_record']['path'], root / T_BR), (lk['neutrality']['path'], root / T_NEUT),
             (lk['convention']['path'], root / T_CONV),
             (lk['reference_clean_base']['statepoint'], root / T_SP),
             *[(lk['kernels'][k], root / t) for k, t in w['kernels'].items()]]
    for v, cited in pairs:
        assert v == _expected_form(cited, out_dir)
        if outside:
            assert v == str(cited.resolve())
    assert_clean(tfm.load_gate_record(out, sha_file(out)), root, w)
