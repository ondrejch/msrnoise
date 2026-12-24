"""tools/tfm_c.py relative paths (TASK-20261204-02 I2-fx; owner 2026-12-04, "fix it so
relative paths work as well").

The MG records (mg-generate, mg-run, mg-export, mg-fixed-source generate|export,
mg-gates) take the form of the command argument a path derives from: an absolute
argument records ``str(path)`` of the resolved path, as before; a relative one records
``os.path.relpath(path, cwd)``. ``mg-fixed-source generate`` takes the eigenvalue
export's statepoint, deck and spec as locators only: the first candidate whose sha256
pin matches wins (the recorded path, a relative one against the cwd and then the export
and its ancestors; then the trailing parts of the recorded path, longest first, below
the export and its ancestors); none refuses with the searched locations named.

Nothing here runs OpenMC transport. The campaign is the tool's own chain on a tiny V7
config (the openmc python API builds the deck; importorskip): mg-run drives a stand-in
executable that copies a synthesized source bank (``openmc.write_source_file``, group
index 0) as its statepoint, and the statepoint reader ``tfm_c._read`` is replaced by
one that returns positive tallies of the spec's layout, so mg-export and
mg-fixed-source export write their manifests. mg-gates runs with the msrnoise.tfm
readers and the V7 scorer replaced (the gates are not under test here, only the input
paths it records).

Checks, each against a value derived here (``os.path.relpath`` against the cwd of the
call, ``str(Path.resolve())`` for the absolute form):

* ``_rec_path`` and ``_locate`` units: forms, candidate order (cwd, base ancestors,
  longest tail, no tail holding '..'), the pin deciding over existence, and the
  refusal text.
* the relative chain records every path relative to the anchor (config, material,
  deck, run directories, run_info cwd and MG library, export statepoint, run_info and
  spec, fixed-source deck, bank, statepoint and export, the mg-gates inputs); an
  absolute out-dir next to a relative run or export does not change their form;
* the absolute chain records ``str`` of the resolved paths, as before the change;
* the trees moved whole (originals gone): mg-fixed-source generate succeeds from the
  new anchor and from another cwd (relative records) and with absolute arguments
  (absolute records, by the trailing parts), writes byte-equal run inputs and bank,
  and records the copies it located; a pin-failing decoy at the recorded location is
  passed over; a tampered deck, statepoint or spec (valid JSON) is refused, exit 2;
  mg-gates on the moved tree records the same inputs, and an absolute config beside a
  relative campaign records only the config and material absolute.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import stat
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(f'{name}_for_tfm_c_relpath',
                                                  ROOT / 'tools' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load_tool('tfm_c')
MAT_BASE = ROOT / 'configs' / 'materials' / 'msr_1g_baseline.yaml'
FAKE_COMMIT = 'fedcba9876543210fedcba9876543210fedcba98'
RUN_NAMES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'mgxs.h5')
MISS = '(no copy with the recorded sha256 at '


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _no_git_env(mp):
    for k in list(os.environ):
        if k.startswith('GIT_'):
            mp.delenv(k)


# ====================================================================== _rec_path

def test_rec_path_absolute_argument_keeps_str_of_the_path(tmp_path, monkeypatch):
    """An absolute argument records ``str(path)`` unchanged (no relpath, no
    normalization, no resolve), whatever the cwd."""
    monkeypatch.chdir(tmp_path)
    for path in (tmp_path / 'a' / 'b.json', Path('/x/y/../z/w.h5'), Path('/')):
        assert TC._rec_path(str(tmp_path), path) == str(path)
        assert TC._rec_path(Path('/elsewhere'), path) == str(path)


def test_rec_path_relative_argument_is_relative_to_the_cwd(tmp_path, monkeypatch):
    """A relative argument records ``os.path.relpath(path, cwd)``: below the cwd, a
    sibling ('..'), the cwd itself ('.'); not relative to the argument's own
    directory."""
    cwd = tmp_path / 'anchor'
    (cwd / 'sub').mkdir(parents=True)
    monkeypatch.chdir(cwd)
    assert TC._rec_path('sub', cwd / 'sub' / 'f.h5') == 'sub/f.h5'
    assert TC._rec_path('sub/deeper', cwd / 'sub' / 'f.h5') == 'sub/f.h5'
    assert TC._rec_path('x', tmp_path / 'other' / 'g.json') == '../other/g.json'
    assert TC._rec_path('.', cwd) == '.'
    assert TC._rec_path(Path('sub'), str(cwd / 'q')) == 'q'
    monkeypatch.chdir(cwd / 'sub')
    assert TC._rec_path('x', cwd / 'sub' / 'f.h5') == 'f.h5'


# ====================================================================== _locate

def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _pin(text):
    want = hashlib.sha256(text.encode()).hexdigest()
    return lambda q: q.is_file() and sha256(q) == want


def test_locate_absolute_recorded_path_that_matches_is_returned(tmp_path):
    f = _write(tmp_path / 'run' / 'sp.h5', 'bank')
    got = TC._locate(str(f), tmp_path / 'run' / 'export', _pin('bank'), 'm')
    assert got == f


def test_locate_moved_tree_by_the_trailing_parts(tmp_path):
    """A recorded absolute path whose tree is gone is found below the base (or one of
    its ancestors) by a trailing part of it."""
    rec = '/gone/host/anchor/camp/eig_seed1/statepoint.5.h5'
    new = _write(tmp_path / 'deep' / 'camp' / 'eig_seed1' / 'statepoint.5.h5', 'bank')
    base = tmp_path / 'deep' / 'camp' / 'eig_seed1' / 'export'
    base.mkdir()
    assert TC._locate(rec, base, _pin('bank'), 'm') == new
    # a directory pin (the deck), recorded absolute, moved
    deck = tmp_path / 'deep' / 'camp' / 'deck'
    deck.mkdir()
    assert TC._locate('/gone/host/anchor/camp/deck', base,
                      lambda q: q.is_dir() and q.name == 'deck', 'm') == deck


def test_locate_takes_the_longest_trailing_part_first(tmp_path):
    """Two pin-equal copies: the one under the longer trailing part (the recorded
    layout) wins over a bare file name next to the base."""
    rec = '/gone/anchor/camp/eig_seed1/statepoint.5.h5'
    base = tmp_path / 'camp' / 'eig_seed1' / 'export'
    right = _write(tmp_path / 'camp' / 'eig_seed1' / 'statepoint.5.h5', 'bank')
    _write(base / 'statepoint.5.h5', 'bank')
    assert TC._locate(rec, base, _pin('bank'), 'm') == right


def test_locate_tree_fetched_with_its_full_path_under_a_new_root(tmp_path):
    """A tree fetched with its full absolute path under a new root (``rsync -R``), read
    from an export outside that re-rooted path: only the whole recorded path below an
    ancestor of the base (trailing part k = 0) finds the file (REV-fad1a52-01, verifier
    mutant V5)."""
    rec_path = tmp_path / 'host' / 'anchor' / 'camp' / 'eig_seed1' / 'statepoint.5.h5'
    rec = str(rec_path)                                   # never created: the source host
    root = tmp_path / 'fetched'
    new = _write(root / rec_path.relative_to('/'), 'bank')
    base = root / 'exports' / 's4' / 'export'             # outside root/<recorded path>
    base.mkdir(parents=True)
    parts = Path(rec).parts[1:]
    anc = (base, *base.parents)
    # no shorter trailing part lies below any ancestor of the base
    assert not any((a / Path(*parts[k:])).exists()
                   for k in range(1, len(parts)) for a in anc)
    assert not rec_path.exists()
    assert TC._locate(rec, base, _pin('bank'), 'm') == new


def test_locate_relative_recorded_path_cwd_first_then_base_ancestors(tmp_path, monkeypatch):
    """A relative recorded path is tried against the cwd first, then against the base
    and each of its ancestors (the anchor need not be the cwd)."""
    anchor = tmp_path / 'b' / 'anchor'
    base = anchor / 'camp' / 'eig_seed1' / 'export'
    base.mkdir(parents=True)
    f = _write(anchor / 'camp' / 'eig_seed1' / 'statepoint.5.h5', 'bank')
    rec = 'camp/eig_seed1/statepoint.5.h5'
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert TC._locate(rec, base, _pin('bank'), 'm') == anchor / rec   # 3 levels up
    assert (anchor / rec) == f
    cwd_copy = _write(elsewhere / rec, 'bank')
    assert TC._locate(rec, base, _pin('bank'), 'm') == elsewhere / rec == cwd_copy


def test_locate_pin_decides_over_existence(tmp_path):
    """The recorded path exists but fails its pin: the pin-matching copy found by the
    trailing parts is returned, never the first file that exists."""
    old = _write(tmp_path / 'old' / 'camp' / 'eig_seed1' / 'statepoint.5.h5', 'decoy')
    new = _write(tmp_path / 'new' / 'camp' / 'eig_seed1' / 'statepoint.5.h5', 'bank')
    base = tmp_path / 'new' / 'camp' / 'eig_seed1' / 'export'
    base.mkdir()
    assert TC._locate(str(old), base, _pin('bank'), 'm') == new


def test_locate_trailing_parts_holding_dotdot_are_not_tried(tmp_path, monkeypatch):
    """A trailing part that still holds '..' is skipped: the file is found by the
    shorter part below an ancestor, as a path without '..' (the located path is
    recorded, so its form shows)."""
    x = tmp_path / 'X'
    base = x / 'c1'
    base.mkdir(parents=True)
    f = _write(x / 'd' / 'f.h5', 'bank')
    cwd = tmp_path / 'cwd' / 'a' / 'b'
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    got = TC._locate('../../d/f.h5', base, _pin('bank'), 'm')
    assert got == f and '..' not in got.parts


@pytest.mark.parametrize('form', ['absolute', 'relative'])
def test_locate_refuses_when_no_copy_matches(tmp_path, monkeypatch, form):
    """Only pin-failing copies (the recorded path among them), or nothing at all:
    ValueError naming the message, the recorded path and the base searched."""
    monkeypatch.chdir(tmp_path)
    f = _write(tmp_path / 'camp' / 'eig_seed1' / 'statepoint.5.h5', 'tampered')
    base = tmp_path / 'camp' / 'eig_seed1' / 'export'
    base.mkdir()
    rec = str(f) if form == 'absolute' else 'camp/eig_seed1/statepoint.5.h5'
    with pytest.raises(ValueError) as exc:
        TC._locate(rec, base, _pin('bank'), 'statepoint changed since export')
    msg = str(exc.value)
    assert msg.startswith('statepoint changed since export')
    assert f'{MISS}{rec} or below {base} and its ancestors)' in msg
    with pytest.raises(ValueError, match='no copy with the recorded sha256'):
        TC._locate('/gone/nothing/here.h5', base, _pin('bank'), 'm')


# ====================================================================== the campaign

CFG = {'name': 'relpath_v7', 'campaign': 'V7', 'material': 'msr_1g_baseline.yaml',
       'geometry': {'lower_left': [0.0, 0.0, 0.0], 'upper_right': [20.0, 100.0, 100.0],
                    'boundary': 'reflective'},
       'meshes': {'B1': {'dims': [1, 1, 1]}},
       'mg_library': {'group_edges_eV': [1.0e-5, 2.0e+7], 'temperature_K': 294.0},
       'source_energy_eV': 1.0e+6,
       'eigenvalue': {'particles': 100, 'inactive': 2, 'active': 3, 'seeds': [1]},
       'fixed_source': {'source_replica_seed': 1, 'seed': 101, 'particles': 100, 'batches': 2,
                        'meshes': ['B1'],
                        'time_edges': {'A': {'lo_decade': -8, 'hi_decade': -1, 'per_decade': 1},
                                       'B': {'lo_decade': -9, 'hi_decade': -1,
                                             'per_decade': 1}}}}


def _bank(path, weights=(1.0, 0.5, 2.0)):
    """A source bank file as an MG statepoint holds it: E = group index 0."""
    import openmc
    parts = [openmc.SourceParticle(r=(1.0 + i, 50.0, 50.0), u=(0.0, 0.0, 1.0), E=0.0, time=0.0,
                                   wgt=w, delayed_group=i % 2, surf_id=0)
             for i, w in enumerate(weights)]
    openmc.write_source_file(parts, path)
    return path


def _fake_openmc(where, bank):
    """A stand-in executable (not OpenMC): prints a version for --version, otherwise
    copies the bank file into the cwd as its statepoint."""
    path = where / 'fake_openmc'
    path.write_text(textwrap.dedent(f'''\
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          printf 'OpenMC version 0.16.1-dev53\\nCommit hash: {FAKE_COMMIT}\\n'
          exit 0
        fi
        cp '{bank}' statepoint.5.h5
        exit 0
        '''))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _fake_read(sp_path, spec):
    """Stand-in for tfm_c._read: constant positive tallies of the spec's flat layout,
    consistent over born types, and the statepoint metadata of the spec's budget (the
    reader is not under test)."""
    nf = int(spec['delayed_families'])
    fs = spec['kind'] == 'fixed source'
    raw = {}
    for name, t in spec['tallies'].items():
        if fs:
            stems = {'nu-fission': 0}
            src = TC.FS_EXPORT[t['suffix']][1]
        else:
            stems, src, _ = (TC.EIGEN_EXPORT if t['mesh'] is not None
                             else TC.GLOBAL_EXPORT)[t['suffix']]
        sizes = TC._sizes(t, spec['meshes'], nf)
        n = int(np.prod([sizes[a] for a in src])) if src else 1
        # born-type tallies split the type-blind ones evenly over the nf + 1 types
        v = 1.0 / (nf + 1) if str(t['suffix']).startswith('bt_') else 1.0
        raw[name] = {s: {'mean': np.full(n, v), 'std': np.full(n, 0.0625)} for s in stems}
    st = spec['settings']
    inactive = int(st.get('inactive') or 0)
    meta = {'openmc_version': [0, 16, 1], 'seed': st['seed'], 'n_particles': st['particles'],
            'n_batches': st['batches'], 'n_inactive': st.get('inactive', 0),
            'n_realizations': int(st['batches']) - inactive, 'generations_per_batch': 1,
            'k_combined': [1.0, 1.0e-3]}
    return meta, raw, {}, {}


def _fake_gates(monkeypatch):
    """mg-gates with the msrnoise.tfm readers and the V7 scorer replaced: only its
    input record is under test."""
    from msrnoise.tfm import validate

    def open_artifact(p):
        m = json.loads((Path(p) / 'manifest.json').read_text())
        return SimpleNamespace(label=m.get('kind'), seed=(m.get('budget') or {}).get('seed'),
                               files={}, manifest_sha256=sha256(Path(p) / 'manifest.json'),
                               checks=SimpleNamespace(checks={}))
    monkeypatch.setattr(validate, 'open_artifact', open_artifact)
    monkeypatch.setattr(validate, 'check_replicas',
                        lambda ds: SimpleNamespace(to_dict=lambda: {'n': len(ds)}))
    monkeypatch.setattr(validate, 'bind_fixed_source',
                        lambda k, ds, mesh: SimpleNamespace(
                            no_kernel_share=False, record=SimpleNamespace(checks={})))
    monkeypatch.setattr(TC, 'FIELD_MIN_R', 1)
    monkeypatch.setattr(TC, '_v7', lambda ctx: {'gates': {'G': {'pass': True}}, 'reports': {},
                                                'arrays': {'x': np.zeros(1)}})


def _run_chain(anchor, form, mp):
    """The whole MG chain from cwd = anchor, every argument relative (form 'rel') or
    absolute ('abs'); the export and fixed-source out-dirs are given in the other form
    (they must not set the form of what derives from the run or export)."""
    a = (lambda p: p) if form == 'rel' else (lambda p: str(anchor / p))
    other = (lambda p: str(anchor / p)) if form == 'rel' else (lambda p: p)
    mp.chdir(anchor)
    assert TC.main(['mg-generate', '--config', a('cfg/v7.yaml'), '--root', a('camp'),
                    '--label', 'production']) == 0
    assert TC.main(['mg-run', '--run-dir', a('camp/eig_seed1'), '--openmc-binary',
                    str(anchor / 'bin' / 'fake_openmc')]) == 0
    assert TC.main(['mg-export', '--run-dir', a('camp/eig_seed1'), '--out-dir',
                    other('camp/eig_seed1/export')]) == 0
    assert TC.main(['mg-fixed-source', 'generate', '--export', a('camp/eig_seed1/export'),
                    '--config', a('cfg/v7.yaml'), '--out-dir', a('camp/fixed_source/run')]) == 0
    assert TC.main(['mg-run', '--run-dir', a('camp/fixed_source/run'), '--openmc-binary',
                    str(anchor / 'bin' / 'fake_openmc')]) == 0
    assert TC.main(['mg-fixed-source', 'export', '--run-dir', a('camp/fixed_source/run'),
                    '--mesh', 'B1', '--out-dir', other('camp/fixed_source/export_B1')]) == 0
    assert TC.main(['mg-gates', '--campaign-dir', a('camp'), '--config', a('cfg/v7.yaml'),
                    '--out-dir', a('gates')]) == 0


def _stage(base, name):
    anchor = base / name / 'anchor'
    (anchor / 'cfg').mkdir(parents=True)
    (anchor / 'bin').mkdir()
    shutil.copyfile(MAT_BASE, anchor / 'cfg' / 'msr_1g_baseline.yaml')
    import yaml
    (anchor / 'cfg' / 'v7.yaml').write_text(yaml.safe_dump(CFG, sort_keys=False))
    bank = _bank(anchor / 'bin' / 'bank.h5')
    _fake_openmc(anchor / 'bin', bank)
    return anchor


@pytest.fixture(scope='module')
def chains(tmp_path_factory):
    """Both chains built once at their anchors; the records read there, then each tree
    renamed away (its recorded absolute paths no longer exist) into a stash that the
    moved-tree tests copy from."""
    pytest.importorskip('openmc')
    pytest.importorskip('h5py')
    base = tmp_path_factory.mktemp('relpath')
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        _no_git_env(mp)
        mp.setenv('OMP_NUM_THREADS', '1')
        mp.setattr(TC, '_read', _fake_read)
        _fake_gates(mp)
        for form in ('rel', 'abs'):
            anchor = _stage(base, f'host_{form}')
            _run_chain(anchor, form, mp)
            recs = _records(anchor)
            stash = base / f'stash_{form}'
            mp.chdir(base)
            (anchor.parent).rename(stash)
            out[form] = SimpleNamespace(anchor=anchor, recs=recs, stash=stash / 'anchor')
    return out


def _json(p):
    return json.loads(Path(p).read_text())


def _records(anchor):
    c = anchor / 'camp'
    return {'campaign': _json(c / 'campaign.json'),
            'eig_spec': _json(c / 'eig_seed1' / 'tfm_c_mg_spec.json'),
            'eig_info': _json(c / 'eig_seed1' / 'run_info.json'),
            'export': _json(c / 'eig_seed1' / 'export' / 'manifest.json'),
            'fs_spec': _json(c / 'fixed_source' / 'run' / 'tfm_c_mg_spec.json'),
            'fs_info': _json(c / 'fixed_source' / 'run' / 'run_info.json'),
            'fs_export': _json(c / 'fixed_source' / 'export_B1' / 'manifest.json'),
            'gates': _json(anchor / 'gates' / 'manifest.json'),
            'fs_files': {n: sha256(c / 'fixed_source' / 'run' / n)
                         for n in (*RUN_NAMES, 'source.h5')}}


def _expected_paths(anchor, form):
    """Every recorded path of the chain: relative to the anchor (the cwd of every
    call) in the relative form, ``str`` of the resolved path in the absolute one."""
    rel = {
        'config': 'cfg/v7.yaml', 'material': 'cfg/msr_1g_baseline.yaml', 'deck': 'camp/deck',
        'eig_run': 'camp/eig_seed1', 'eig_mgxs': 'camp/eig_seed1/mgxs.h5',
        'eig_sp': 'camp/eig_seed1/statepoint.5.h5', 'eig_info': 'camp/eig_seed1/run_info.json',
        'eig_spec': 'camp/eig_seed1/tfm_c_mg_spec.json', 'export': 'camp/eig_seed1/export',
        'fs_run': 'camp/fixed_source/run', 'fs_mgxs': 'camp/fixed_source/run/mgxs.h5',
        'fs_src': 'camp/fixed_source/run/source.h5',
        'fs_sp': 'camp/fixed_source/run/statepoint.5.h5',
        'fs_info': 'camp/fixed_source/run/run_info.json',
        'fs_specp': 'camp/fixed_source/run/tfm_c_mg_spec.json',
        'campaign': 'camp/campaign.json', 'model': 'camp/deck/mg_model.json',
        'fs_export': 'camp/fixed_source/export_B1'}
    if form == 'rel':
        return rel
    return {k: str((anchor / v).resolve()) for k, v in rel.items()}


@pytest.mark.parametrize('form', ['rel', 'abs'])
def test_chain_records_take_the_form_of_their_arguments(chains, form):
    """Every path of the MG records, from mg-generate to mg-gates, is the
    anchor-relative path (relative arguments) or str of the resolved path (absolute
    arguments); the export and fixed-source out-dirs, given in the other form, do not
    change it."""
    ch = chains[form]
    r, e = ch.recs, _expected_paths(ch.anchor, form)
    camp = r['campaign']
    assert camp['config']['path'] == e['config']
    assert camp['deck']['path'] == e['deck']
    assert camp['run_dirs'] == [e['eig_run']]
    for spec in (r['eig_spec'], r['fs_spec']):
        assert spec['config']['path'] == e['config']
        assert spec['material']['path'] == e['material']
        assert spec['deck_dir'] == e['deck']
    for info, run, mgxs in ((r['eig_info'], 'eig_run', 'eig_mgxs'),
                            (r['fs_info'], 'fs_run', 'fs_mgxs')):
        assert info['run_dir'] == info['cwd'] == e[run]
        assert info['cross_sections']['path'] == info['cross_sections']['resolved'] == e[mgxs]
    x = r['export']
    assert x['statepoint'] == e['eig_sp'] and x['run_dir'] == e['eig_run']
    assert x['run_info']['path'] == e['eig_info'] and x['spec']['path'] == e['eig_spec']
    assert x['deck_dir'] == e['deck'] and x['config']['path'] == e['config']
    assert x['material']['path'] == e['material']
    sf = r['fs_spec']['source_file']
    assert sf['path'] == e['fs_src'] and sf['from_statepoint'] == e['eig_sp']
    assert r['fs_spec']['eigen_export']['dir'] == e['export']
    f = r['fs_export']
    assert f['statepoint'] == e['fs_sp'] and f['run_dir'] == e['fs_run']
    assert f['run_info']['path'] == e['fs_info'] and f['spec']['path'] == e['fs_specp']
    assert f['deck_dir'] == e['deck'] and f['config']['path'] == e['config']
    g = r['gates']['inputs']
    assert g['campaign']['path'] == e['campaign'] and g['deck_model']['path'] == e['model']
    assert g['config']['path'] == e['config'] and g['material']['path'] == e['material']
    assert [q['path'] for q in g['replicas']] == [e['export']]
    assert g['fixed_source']['B1']['path'] == e['fs_export']
    # the pins recorded beside the paths are those of the files
    assert r['export']['statepoint_sha256'] == r['fs_spec']['source_file']['statepoint_sha256']
    assert x['spec']['sha256'] == sha256(ch.stash / 'camp' / 'eig_seed1' / 'tfm_c_mg_spec.json')


def test_load_config_material_path_follows_the_config_argument(chains, tmp_path, monkeypatch):
    """The material path follows the form of the config argument, also when the config
    names its material by an absolute path."""
    import yaml
    anchor = tmp_path / 'a'
    shutil.copytree(chains['rel'].stash / 'cfg', anchor / 'cfg')
    cfg = dict(CFG, material=str(anchor / 'cfg' / 'msr_1g_baseline.yaml'))
    (anchor / 'cfg' / 'abs_mat.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    monkeypatch.chdir(anchor)
    got = TC.load_config('cfg/abs_mat.yaml')
    assert (got['path'], got['material']['path']) == ('cfg/abs_mat.yaml',
                                                      'cfg/msr_1g_baseline.yaml')
    got = TC.load_config(str(anchor / 'cfg' / 'abs_mat.yaml'))
    assert (got['path'], got['material']['path']) == (
        str(anchor / 'cfg' / 'abs_mat.yaml'), str(anchor / 'cfg' / 'msr_1g_baseline.yaml'))
    monkeypatch.chdir(anchor / 'cfg')
    got = TC.load_config('v7.yaml')
    assert (got['path'], got['material']['path']) == ('v7.yaml', 'msr_1g_baseline.yaml')


# ====================================================================== moved trees

def _moved(chains, form, tmp_path, name='moved'):
    """A copy of the chain's tree at a new, deeper place (the original is gone)."""
    dst = tmp_path / name / 'deep' / 'x' / 'anchor2'
    shutil.copytree(chains[form].stash, dst, symlinks=True)
    return dst


def _fs_generate(export, cfg, out):
    return TC.main(['mg-fixed-source', 'generate', '--export', str(export), '--config',
                    str(cfg), '--out-dir', str(out)])


def _same_outputs(out, ref_files):
    assert {n: sha256(Path(out) / n) for n in (*RUN_NAMES, 'source.h5')} == ref_files


@pytest.fixture
def fsenv(monkeypatch):
    pytest.importorskip('openmc')
    _no_git_env(monkeypatch)


def test_moved_relative_tree_from_its_new_anchor(chains, tmp_path, monkeypatch, fsenv):
    """Relative records, tree moved whole: fixed-source generate from the new anchor
    succeeds, writes the same run inputs and bank, and records the same relative
    paths as at the original anchor."""
    new = _moved(chains, 'rel', tmp_path)
    monkeypatch.chdir(new)
    assert _fs_generate('camp/eig_seed1/export', 'cfg/v7.yaml', 'fs2') == 0
    _same_outputs(new / 'fs2', chains['rel'].recs['fs_files'])
    spec = _json(new / 'fs2' / 'tfm_c_mg_spec.json')
    assert spec['deck_dir'] == 'camp/deck'
    assert spec['source_file']['from_statepoint'] == 'camp/eig_seed1/statepoint.5.h5'
    assert spec['source_file']['path'] == 'fs2/source.h5'
    assert spec['eigen_export']['dir'] == 'camp/eig_seed1/export'


def test_moved_relative_tree_from_another_cwd(chains, tmp_path, monkeypatch, fsenv):
    """Relative records read from a cwd outside the tree: the recorded paths are found
    below the export's ancestors (the anchor, three levels up) and recorded relative
    to this cwd."""
    new = _moved(chains, 'rel', tmp_path)
    cwd = tmp_path / 'elsewhere' / 'w'
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    rel_anchor = os.path.relpath(new, cwd)
    assert _fs_generate(f'{rel_anchor}/camp/eig_seed1/export', f'{rel_anchor}/cfg/v7.yaml',
                        'fs3') == 0
    _same_outputs(cwd / 'fs3', chains['rel'].recs['fs_files'])
    spec = _json(cwd / 'fs3' / 'tfm_c_mg_spec.json')
    assert spec['deck_dir'] == f'{rel_anchor}/camp/deck'
    assert spec['source_file']['from_statepoint'] == \
        f'{rel_anchor}/camp/eig_seed1/statepoint.5.h5'
    assert spec['config']['path'] == f'{rel_anchor}/cfg/v7.yaml'
    assert spec['material']['path'] == f'{rel_anchor}/cfg/msr_1g_baseline.yaml'


def test_moved_absolute_tree_by_the_trailing_parts(chains, tmp_path, monkeypatch, fsenv):
    """Absolute records whose tree is gone (moved whole, as to another host):
    fixed-source generate with absolute arguments finds the statepoint, deck and spec
    by their trailing parts, writes the same run inputs and bank, and records the
    copies it located (absolute)."""
    new = _moved(chains, 'abs', tmp_path)
    man = _json(new / 'camp' / 'eig_seed1' / 'export' / 'manifest.json')
    assert not Path(man['statepoint']).exists() and not Path(man['deck_dir']).exists()
    monkeypatch.chdir(tmp_path)
    out = tmp_path / 'fs4'
    assert _fs_generate(new / 'camp' / 'eig_seed1' / 'export', new / 'cfg' / 'v7.yaml',
                        out) == 0
    _same_outputs(out, chains['abs'].recs['fs_files'])
    spec = _json(out / 'tfm_c_mg_spec.json')
    assert spec['deck_dir'] == str(new / 'camp' / 'deck')
    assert spec['source_file']['from_statepoint'] == \
        str(new / 'camp' / 'eig_seed1' / 'statepoint.5.h5')
    assert spec['source_file']['path'] == str(out / 'source.h5')
    assert spec['eigen_export']['dir'] == str(new / 'camp' / 'eig_seed1' / 'export')


def test_moved_absolute_tree_passes_over_a_decoy_at_the_recorded_path(chains, tmp_path,
                                                                     monkeypatch, fsenv):
    """A different bank (a valid one) placed at the recorded absolute statepoint path
    fails the pin and is passed over for the moved copy."""
    new = _moved(chains, 'abs', tmp_path)
    man = _json(new / 'camp' / 'eig_seed1' / 'export' / 'manifest.json')
    decoy = Path(man['statepoint'])
    decoy.parent.mkdir(parents=True)
    _bank(decoy, weights=(3.0, 3.0))
    try:
        out = tmp_path / 'fs5'
        assert _fs_generate(new / 'camp' / 'eig_seed1' / 'export', new / 'cfg' / 'v7.yaml',
                            out) == 0
        _same_outputs(out, chains['abs'].recs['fs_files'])
        assert _json(out / 'tfm_c_mg_spec.json')['source_file']['from_statepoint'] == \
            str(new / 'camp' / 'eig_seed1' / 'statepoint.5.h5')
    finally:
        decoy.unlink()


def _tamper_deck(new):
    p = new / 'camp' / 'deck' / 'geometry.xml'
    p.write_bytes(p.read_bytes() + b'\n')
    return 'deck '


def _tamper_statepoint(new):
    _bank(new / 'camp' / 'eig_seed1' / 'statepoint.5.h5', weights=(1.0, 0.5, 2.5))
    return 'statepoint.5.h5 changed since export'


def _tamper_spec(new):
    p = new / 'camp' / 'eig_seed1' / 'tfm_c_mg_spec.json'
    d = _json(p)
    p.write_text(json.dumps(d, indent=1))     # same content, valid JSON, other bytes
    return '(the export spec) changed since export'


@pytest.mark.parametrize('form', ['rel', 'abs'])
@pytest.mark.parametrize('tamper', [_tamper_deck, _tamper_statepoint, _tamper_spec],
                         ids=['deck', 'statepoint', 'spec'])
def test_moved_tree_refuses_a_tampered_input(chains, tmp_path, monkeypatch, capsys, fsenv,
                                             form, tamper):
    """In a moved tree, a deck, statepoint or eigenvalue spec whose bytes differ from
    the export's pin (the only copy) is refused, exit 2, nothing written; the message
    names the search."""
    new = _moved(chains, form, tmp_path)
    monkeypatch.chdir(new)
    match = tamper(new)
    args = ('camp/eig_seed1/export', 'cfg/v7.yaml') if form == 'rel' else \
        (new / 'camp' / 'eig_seed1' / 'export', new / 'cfg' / 'v7.yaml')
    out = tmp_path / 'fs6'
    assert _fs_generate(*args, out) == 2
    err = capsys.readouterr().err
    assert match in err and 'no copy with the recorded sha256' in err, err
    assert not out.exists() or not any(out.iterdir())


def test_moved_relative_tree_with_absolute_out_dir(chains, tmp_path, monkeypatch, fsenv):
    """Relative export, absolute out-dir: the bank path takes the out-dir's form, the
    statepoint, deck and export the export's."""
    new = _moved(chains, 'rel', tmp_path)
    monkeypatch.chdir(new)
    out = tmp_path / 'fs7'
    assert _fs_generate('camp/eig_seed1/export', 'cfg/v7.yaml', out) == 0
    spec = _json(out / 'tfm_c_mg_spec.json')
    assert spec['source_file']['path'] == str(out / 'source.h5')
    assert spec['source_file']['from_statepoint'] == 'camp/eig_seed1/statepoint.5.h5'
    assert spec['deck_dir'] == 'camp/deck'
    assert spec['eigen_export']['dir'] == 'camp/eig_seed1/export'


def test_moved_relative_tree_gates_from_the_new_anchor(chains, tmp_path, monkeypatch, fsenv):
    """mg-gates on the moved tree (relative arguments, new anchor): exit 0, inputs
    recorded relative, the same as at the original anchor."""
    new = _moved(chains, 'rel', tmp_path)
    monkeypatch.chdir(new)
    _fake_gates(monkeypatch)
    assert TC.main(['mg-gates', '--campaign-dir', 'camp', '--config', 'cfg/v7.yaml',
                    '--out-dir', 'gates2']) == 0
    got = _json(new / 'gates2' / 'manifest.json')['inputs']
    want = chains['rel'].recs['gates']['inputs']
    assert got == want
    # absolute config, relative campaign: config and material absolute, the rest relative
    assert TC.main(['mg-gates', '--campaign-dir', 'camp', '--config',
                    str(new / 'cfg' / 'v7.yaml'), '--out-dir', 'gates3']) == 0
    got = _json(new / 'gates3' / 'manifest.json')['inputs']
    assert got['config']['path'] == str(new / 'cfg' / 'v7.yaml')
    assert got['material']['path'] == str(new / 'cfg' / 'msr_1g_baseline.yaml')
    assert got['campaign']['path'] == 'camp/campaign.json'
    assert got['deck_model']['path'] == 'camp/deck/mg_model.json'
    assert [q['path'] for q in got['replicas']] == ['camp/eig_seed1/export']
    assert got['fixed_source']['B1']['path'] == 'camp/fixed_source/export_B1'
