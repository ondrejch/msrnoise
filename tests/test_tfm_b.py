"""TFM-B P1: fission-bank birth-mesh tags, checked against data written by
the tagging clone and against the clone's own Python API.

Fixtures (tests/fixtures/, regenerated only by make_tfm_b_p1_fixture.py)
are a subset of the sites of a statepoint written by the TFM-B tagging
build (sidecar tfm_b_p1_tagged_sites.json records the source sha256 and
the producing clone commit):

* tfm_b_p1_tagged_sites.npz: numpy-only (runs in CI without h5py/openmc);
* tfm_b_p1_statepoint_subset.h5: the statepoint with every attribute and
  dataset kept verbatim except source_bank / birth_mesh_bin, restricted
  to the same sites; read with the clone's openmc.StatePoint (skipped
  unless openmc with StatePoint.birth_mesh_bin is importable).

The clone's Settings.birth_mesh XML round trip is checked under the same
skip condition. No OpenMC executable is run.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'tests' / 'fixtures'
SIDECAR = FIX / 'tfm_b_p1_tagged_sites.json'
NPZ = FIX / 'tfm_b_p1_tagged_sites.npz'
H5 = FIX / 'tfm_b_p1_statepoint_subset.h5'

# The tagging run's birth mesh (settings.xml of the TFM-B P1 run): mesh 1,
# RegularMesh 8x8x4 over (-90,-90,-40)-(90,90,40) cm.
DIMS = (8, 8, 4)
LOWER = np.array([-90.0, -90.0, -40.0])
UPPER = np.array([90.0, 90.0, 40.0])
N_BINS = int(np.prod(DIMS))
TAGGING_COMMIT = '4d9c5a96c'


def _sites():
    with np.load(NPZ, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _zero_based_bins(r):
    """0-based flat RegularMesh bin of each position, x fastest
    (d = ix + nx*(iy + ny*iz)); -1 outside. Written from the OpenMC mesh
    convention, not from the clone's tagging code."""
    width = (UPPER - LOWER) / np.array(DIMS)
    out = np.empty(len(r), dtype=np.int64)
    for k, pos in enumerate(r):
        ijk = [int(np.floor((pos[a] - LOWER[a]) / width[a])) for a in range(3)]
        if all(0 <= ijk[a] < DIMS[a] for a in range(3)):
            out[k] = ijk[0] + DIMS[0] * (ijk[1] + DIMS[1] * ijk[2])
        else:
            out[k] = -1
    return out


def _settings_from_xml(openmc, path):
    # Upstream Settings.from_xml parses the <mesh> elements twice (from_xml
    # and from_xml_element), which raises IDWarning on its own; not TFM-B.
    from openmc.mixin import IDWarning
    openmc.reset_auto_ids()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', IDWarning)
        return openmc.Settings.from_xml(path)


def _clone_openmc(attr_owner, attr):
    """openmc with the TFM-B API, or skip (CI has no openmc)."""
    openmc = pytest.importorskip('openmc')
    if not hasattr(getattr(openmc, attr_owner), attr):
        pytest.skip(f'installed openmc has no {attr_owner}.{attr} (not the TFM-B clone)')
    return openmc


# ------------------------------------------------------------ CI (numpy only)

def test_delayed_group_family_range_matches_tfm_a():
    """The six-family delayed-group convention matches TFM-A."""
    spec = importlib.util.spec_from_file_location('tfm_a_for_tfm_b', ROOT / 'tools' / 'tfm_a.py')
    tfm_a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tfm_a)
    assert tfm_a.DELAYED_FAMILIES == 6


def test_fixture_matches_sidecar_provenance():
    """The committed fixtures are the files the sidecar describes, produced
    by the tagging commit from the recorded source statepoint."""
    side = json.loads(SIDECAR.read_text())
    for name, digest in side['files_sha256'].items():
        assert hashlib.sha256((FIX / name).read_bytes()).hexdigest() == digest, name
    assert set(side['files_sha256']) == {NPZ.name, H5.name}
    assert side['openmc_clone']['commit_sha'].startswith(TAGGING_COMMIT)
    assert len(side['openmc_clone']['commit_sha']) == 40
    assert len(side['source_sha256']) == 64
    assert side['mesh'] == {'id': 1, 'type': 'regular', 'dims': list(DIMS),
                            'lower_left': LOWER.tolist(), 'upper_right': UPPER.tolist()}
    s = _sites()
    assert side['n_sites'] == len(s['birth_mesh_bin']) <= 200
    assert int(s['n_sites_source']) == side['n_sites_source']
    assert int(s['attr_birth_mesh_id']) == side['mesh']['id']


def test_tags_are_int32_aligned_and_in_range():
    s = _sites()
    tags = s['birth_mesh_bin']
    assert tags.dtype == np.int32
    # Aligned by index with the source-bank fields of the same sites.
    assert tags.shape == s['delayed_group'].shape == s['time'].shape == (len(s['r']),)
    assert np.all(np.diff(s['bank_index']) > 0)
    assert np.all(s['bank_index'] < s['n_sites_source'])
    assert np.all((tags >= -1) & (tags < N_BINS))
    # The stock source_bank still carries prompt/delayed type and time.
    assert set(np.unique(s['delayed_group'])) <= set(range(0, 7))
    assert np.all(np.isfinite(s['time'])) and np.all(s['time'] >= 0.0)
    assert s['attr_birth_mesh_id'].dtype == np.int32


def test_tags_are_zero_based_flat_bins_of_site_positions():
    """A tag is the bin of the parent's birth position, itself a banked-site
    position of the same run, so the tag set lies inside the set of
    0-based x-fastest bins of the site positions. A 1-based writer
    (tag = bin + 1) or another flattening order fails this on the fixture."""
    s = _sites()
    tags = set(int(t) for t in s['birth_mesh_bin'])
    bins = _zero_based_bins(s['r'])
    assert np.all(bins >= 0)  # every fixture site is inside the mesh
    assert -1 not in tags
    assert tags <= set(int(b) for b in bins)
    # The fixture discriminates: 1-based tags or a C-order flattening of
    # the same positions would not pass the check above.
    assert not {t + 1 for t in tags} <= set(int(b) for b in bins)
    width = (UPPER - LOWER) / np.array(DIMS)
    ijk = np.floor((s['r'] - LOWER) / width).astype(int)
    c_order = ijk[:, 2] + DIMS[2] * (ijk[:, 1] + DIMS[1] * ijk[:, 0])
    assert not tags <= set(int(b) for b in c_order)


def test_tags_pair_with_their_own_sites():
    """Index alignment: a site's tag equals its own position bin far more
    often than under random pairing (parent and child are mostly in the
    same 22.5 cm bin), so tags are not shuffled against source_bank."""
    s = _sites()
    tags = s['birth_mesh_bin'].astype(np.int64)
    bins = _zero_based_bins(s['r'])
    own = float(np.mean(tags == bins))
    p_tag = np.bincount(tags, minlength=N_BINS) / len(tags)
    p_bin = np.bincount(bins, minlength=N_BINS) / len(bins)
    random_pairing = float(np.sum(p_tag * p_bin))
    assert own > 3.0 * random_pairing


def test_recorded_commit_is_the_tagging_commit_in_clone():
    """When the OpenMC clone is present, the sidecar's commit exists there
    and its StatePoint has the birth_mesh_bin accessor (skipped in CI)."""
    clone = Path.home() / 'git' / 'openmc'
    if shutil.which('git') is None or not readable(clone / '.git'):
        pytest.skip('OpenMC clone not available (absent or unreadable)')
    sha = json.loads(SIDECAR.read_text())['openmc_clone']['commit_sha']
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}  # TASK-20261007-03
    out = subprocess.run(['git', '--no-optional-locks', '-C', str(clone), 'show',
                          f'{sha}:openmc/statepoint.py'], capture_output=True, text=True,
                         env=env)
    if out.returncode != 0:
        pytest.skip(f'commit {sha} not in the clone (rebased away?)')
    assert 'def birth_mesh_bin' in out.stdout


# ----------------------------------------- clone API (local, skipped in CI)

def test_statepoint_birth_mesh_bin_reads_clone_written_layout(tmp_path):
    openmc = _clone_openmc('StatePoint', 'birth_mesh_bin')
    s = _sites()
    with openmc.StatePoint(str(H5), autolink=False) as sp:
        tags = sp.birth_mesh_bin
        bank = sp.source
        attrs = dict(sp._f.attrs)
    assert tags.dtype == np.int32
    assert tags.shape == bank.shape == s['birth_mesh_bin'].shape
    np.testing.assert_array_equal(tags, s['birth_mesh_bin'])
    np.testing.assert_array_equal(np.stack([bank['r'][k] for k in 'xyz'], axis=1), s['r'])
    np.testing.assert_array_equal(bank['delayed_group'], s['delayed_group'])
    assert int(attrs['birth_mesh_id']) == 1
    assert attrs['birth_mesh_id'].dtype == np.int32
    np.testing.assert_array_equal(attrs['openmc_version'], s['attr_openmc_version'])

    # Tagging disabled (no birth_mesh_bin dataset): the accessor returns None.
    h5py = pytest.importorskip('h5py')
    plain = tmp_path / 'untagged.h5'
    shutil.copyfile(H5, plain)
    with h5py.File(plain, 'r+') as f:
        del f['birth_mesh_bin']
        del f.attrs['birth_mesh_id']
    with openmc.StatePoint(str(plain), autolink=False) as sp:
        assert sp.birth_mesh_bin is None
        assert sp.source.shape == bank.shape


def test_settings_birth_mesh_xml_roundtrip(tmp_path):
    openmc = _clone_openmc('Settings', 'birth_mesh')
    openmc.reset_auto_ids()
    mesh = openmc.RegularMesh(mesh_id=7, name='tfm_mesh')
    mesh.dimension = DIMS
    mesh.lower_left = LOWER.tolist()
    mesh.upper_right = UPPER.tolist()
    s = openmc.Settings(run_mode='eigenvalue', particles=100, batches=5, inactive=2)
    s.birth_mesh = mesh
    assert s.birth_mesh is mesh

    elem = s.to_xml_element()
    assert elem.findtext('birth_mesh').strip() == '7'
    mesh_elems = elem.findall("mesh[@id='7']")
    assert len(mesh_elems) == 1
    assert mesh_elems[0].findtext('dimension').split() == ['8', '8', '4']

    s.export_to_xml(tmp_path / 'settings.xml')
    back = _settings_from_xml(openmc, tmp_path / 'settings.xml')
    assert back.birth_mesh is not None
    assert back.birth_mesh.id == 7
    assert tuple(back.birth_mesh.dimension) == DIMS
    np.testing.assert_array_equal(back.birth_mesh.lower_left, LOWER)
    np.testing.assert_array_equal(back.birth_mesh.upper_right, UPPER)

    with pytest.raises(TypeError):
        s.birth_mesh = 'mesh 7'
    openmc.reset_auto_ids()
    none = openmc.Settings(run_mode='eigenvalue', particles=100, batches=5, inactive=2)
    assert none.to_xml_element().find('birth_mesh') is None
    none.export_to_xml(tmp_path / 'plain.xml')
    assert _settings_from_xml(openmc, tmp_path / 'plain.xml').birth_mesh is None
