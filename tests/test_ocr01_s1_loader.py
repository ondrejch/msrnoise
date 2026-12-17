"""Loader refusals of OCR-20261123-01 session S1 (card TASK-20261123-02, P2).

L1: a material's ``groups`` must be a real integer. The JSON Schema
``integer`` type admits a float whose value is integral, so a file that
writes ``groups: 1.0`` reaches ``config.validate`` as the float 1.0 (or as
the bool True for ``groups: true``); the material rules must refuse it with
``ConfigError('groups must be an integer')``, and ``run_case`` must exit 2
with that message rather than run.

L2: a duplicate YAML key names the file and the line of the second key. A
merge key that overrides a merged key is still refused as that duplicate:
the four-line file below (``<<: *m`` then ``x: 2``) reports line 4.

L3: a ``BasisState`` file whose stored ``groups`` disagrees with the group
count of ``D`` is refused in both formats, with both values in the message;
a consistent file still loads bitwise. The stored value is rewritten both
above G (7 on a one-group basis) and below it (1 and 0 on a two-group
basis), so a one-sided check is refused too.

Expected values come from the card and the material schema, not from the
object the code under test returns: the group count of the reviewer's basis
is 1 (one row of ``D``), the stored value is rewritten to 7, and the line
numbers are counted in the four-line text the card names.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, flowing, mpact
from msrnoise import mesh as mesh_mod
from msrnoise.workflows import run_case

try:  # h5py is only in the optional 'io' extra (CI installs '.[test]')
    import h5py  # noqa: F401
    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

ROOT = Path(__file__).resolve().parents[1]
MATERIAL = ROOT / 'configs' / 'materials' / 'msr_1g_flowing.yaml'
FLOW_CASE = ROOT / 'configs' / 'cases' / 't1_flowing_slab_1g.yaml'
GEOMETRY = ROOT / 'configs' / 'geometries' / 'slab_1d_flowing.yaml'
DETECTOR = ROOT / 'configs' / 'detectors' / 'uniform.yaml'


# ---------------------------------------------------------------- L1: groups

def _groups_material(tmp_path: Path, groups: str) -> Path:
    """The shipped one-group flowing material with its ``groups`` line
    rewritten to ``groups`` (the card's L1 input)."""
    text = MATERIAL.read_text()
    assert '\ngroups: 1\n' in text
    path = tmp_path / 'material.yaml'
    path.write_text(text.replace('\ngroups: 1\n', f'\ngroups: {groups}\n'))
    return path


def _case_using(tmp_path: Path, material: Path) -> Path:
    """The shipped one-group flowing case rewritten to take ``material`` and
    absolute input paths, so that it loads from any directory."""
    case = config.load_yaml(FLOW_CASE)
    case['material'] = str(material)
    case['geometry'] = str(GEOMETRY)
    case['detector'] = str(DETECTOR)
    case['outputs']['dir'] = str(tmp_path / 'unused')
    path = tmp_path / 'case.yaml'
    path.write_text(yaml.safe_dump(case))
    return path


@pytest.mark.parametrize('groups', ['1.0', '2.0'],
                         ids=['one-point-zero', 'two-point-zero'])
def test_float_groups_is_refused_by_validate(tmp_path, groups):
    """A float ``groups`` reads as a float (the schema accepts 1.0 and 2.0 as
    integers) and is refused by the material rules with the card's exact
    message, not by a downstream rule: 2.0 would otherwise fail the 2-group
    chi_prompt requirement, and 1.0 reaches ``range()`` in a run as a float."""
    data = config.load_yaml(_groups_material(tmp_path, groups))
    assert isinstance(data['groups'], float)
    with pytest.raises(config.ConfigError) as exc:
        config.validate(data, 'material_set')
    assert str(exc.value) == 'groups must be an integer'


def test_bool_groups_is_refused(tmp_path):
    """``groups: true`` is refused by the schema itself (a JSON integer is
    not a bool), so it never reaches the material rule."""
    data = config.load_yaml(_groups_material(tmp_path, 'true'))
    assert data['groups'] is True
    with pytest.raises(config.ConfigError, match='integer'):
        config.validate(data, 'material_set')


def test_float_groups_is_refused_through_load_case(tmp_path):
    """The same refusal reaches a caller of ``config.load_case``, which is
    the pair ``load_yaml`` + ``validate`` on the material."""
    case = _case_using(tmp_path, _groups_material(tmp_path, '1.0'))
    with pytest.raises(config.ConfigError) as exc:
        config.load_case(case)
    assert str(exc.value) == 'groups must be an integer'


def test_run_case_exits_2_naming_groups(tmp_path, capsys):
    """``run_case`` refuses the case as invalid input: exit 2, the material's
    message on stderr, and no manifest."""
    case = _case_using(tmp_path, _groups_material(tmp_path, '1.0'))
    out = tmp_path / 'out'
    assert run_case.main([str(case), '--output-dir', str(out)]) == 2
    err = capsys.readouterr().err
    assert 'groups' in err
    assert 'must be an integer' in err
    assert not (out / 'manifest.json').exists()


def test_shipped_materials_still_validate():
    """The refusal is not over-broad: every shipped material writes an
    integer ``groups`` (card F9) and keeps loading."""
    paths = sorted((ROOT / 'configs' / 'materials').glob('*.yaml'))
    assert paths
    for path in paths:
        config.validate(config.load_yaml(path), 'material_set')


# ------------------------------------------------------- L2: duplicate keys

MERGE_WITH_OVERRIDE = 'a: &m {x: 1}\nb:\n  <<: *m\n  x: 2\n'


def test_merge_key_override_names_file_and_line(tmp_path):
    """The card's four-line merge-key file is refused on line 4, the line of
    the explicit key that overrides the merged one."""
    assert MERGE_WITH_OVERRIDE.count('\n') == 4
    path = tmp_path / 'merge.yaml'
    path.write_text(MERGE_WITH_OVERRIDE)
    with pytest.raises(config.ConfigError) as exc:
        config.load_yaml(path)
    message = str(exc.value)
    assert 'duplicate YAML key: x' in message
    assert f'{path}:4' in message


@pytest.mark.parametrize('body,line', [
    ('a: 1\na: 2\n', 2),
    ('a:\n  x: 1\n  x: 2\n', 3),
], ids=['top-level', 'nested'])
def test_plain_duplicate_names_file_and_line(tmp_path, body, line):
    """A plain duplicate key reports the file and the second key's line, at
    the top level and nested (a YAML mapping's line, not the document's)."""
    path = tmp_path / 'dup.yaml'
    path.write_text(body)
    with pytest.raises(config.ConfigError) as exc:
        config.load_yaml(path)
    message = str(exc.value)
    assert 'duplicate YAML key' in message
    assert f'{path}:{line}' in message


@pytest.mark.parametrize('body', [
    'a: 1\na:\n  - 2\n',
    'a: 1\na:\n  x: 2\n',
], ids=['block-sequence', 'block-mapping'])
def test_duplicate_reports_key_line_not_value_line(tmp_path, body):
    """The duplicate key is on line 2 and its block value starts on line 3:
    the message names the key's line (2) and never the value's (3)."""
    assert body.splitlines()[1] == 'a:'
    path = tmp_path / 'dup_multiline.yaml'
    path.write_text(body)
    with pytest.raises(config.ConfigError) as exc:
        config.load_yaml(path)
    message = str(exc.value)
    assert 'duplicate YAML key: a' in message
    assert message.endswith(f'{path}:2'), message
    assert f'{path}:3' not in message


def test_duplicate_key_spanning_two_lines_reports_its_first_line(tmp_path):
    """An explicit (``?``) double-quoted key folded over lines 2-3 (it reads
    'a b', the key of line 1), with its value on line 4, is reported at the
    line where the key starts, 2: not where it ends (3), nor the value's (4)."""
    body = '"a b": 1\n? "a\n  b"\n: 2\n'
    assert yaml.safe_load('? "a\n  b"\n: 2\n') == {'a b': 2}
    path = tmp_path / 'dup_folded_key.yaml'
    path.write_text(body)
    with pytest.raises(config.ConfigError) as exc:
        config.load_yaml(path)
    message = str(exc.value)
    assert 'duplicate YAML key: a b' in message
    assert message.endswith(f'{path}:2'), message


# ----------------------------------------------------- L3: stored basis groups

L_CM, TAU_S = 100., 8.
ONE_GROUP = dict(D=[1.3], v=[2.2e5], sigma_a=[.0115], nu_sigma_f=[.01],
                 u=20., scatter=[[0.]], chi_prompt=[1.])
ONE_PRECURSOR = [{'beta': .0064, 'chi': 1.0, 'lambda': .0784}]


def _one_group_basis(n=6):
    """The reviewer's one-group basis (probe_groups.py): ``n`` cells of the
    100 cm slab at its critical sigma_a, so the file carries a real state."""
    mesh = mesh_mod.slab_1d(L_CM, n)
    crit = flowing.critical_sigma_a(ONE_GROUP, ONE_PRECURSOR, L_CM, TAU_S, 1.)
    sigma_a = crit[1] if isinstance(crit, tuple) else np.asarray([crit])
    state = flowing.static_reference_cell_averages(
        dict(ONE_GROUP, sigma_a=sigma_a), ONE_PRECURSOR, L_CM, TAU_S, 1., mesh)
    phi0 = np.atleast_2d(np.real(np.asarray(state['phi0'])))
    return mpact.BasisState(
        mesh, np.full((1, n), 1.3), np.full((1, n), 2.2e5),
        np.full((1, n), float(np.asarray(sigma_a).reshape(-1)[0])),
        np.full((1, n), .01), 20., np.zeros((1, 1)), phi0, ONE_PRECURSOR,
        chi_prompt=[1.])


def _assert_same_basis(loaded, basis):
    """One group, one family, every array equal bit for bit."""
    assert loaded.G == basis.G == 1
    assert loaded.u == basis.u
    np.testing.assert_array_equal(loaded.mesh.cell_centers,
                                  basis.mesh.cell_centers)
    np.testing.assert_array_equal(loaded.mesh.cell_widths,
                                  basis.mesh.cell_widths)
    for name in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'phi0',
                 'chi_prompt'):
        np.testing.assert_array_equal(np.asarray(getattr(loaded, name)),
                                      np.asarray(getattr(basis, name)))
    assert len(loaded.precursors) == len(basis.precursors) == 1
    for key in ('beta', 'chi', 'lambda'):
        np.testing.assert_array_equal(
            np.asarray(loaded.precursors[0][key]),
            np.asarray(basis.precursors[0][key]))


def _assert_names_both_values(exc) -> None:
    """The stored value (7) and the group count of D (1) are both named."""
    message = str(exc.value)
    assert re.search(r'\b7\b', message), message
    assert re.search(r'\b1\b', message), message


def test_npz_groups_mismatch_is_refused(tmp_path):
    """``from_npz`` reads G from ``D`` (one group here) and refuses the
    rewritten ``groups: 7``, naming both values."""
    basis = _one_group_basis()
    good = tmp_path / 'basis.npz'
    basis.to_npz(str(good))
    with np.load(good, allow_pickle=False) as data:
        raw = {name: data[name] for name in data.files}
    assert int(raw['groups']) == 1
    assert np.atleast_2d(raw['D']).shape[0] == 1
    raw['groups'] = np.array(7)
    bad = tmp_path / 'groups_7.npz'
    np.savez(bad, **raw)
    with pytest.raises(ValueError) as exc:
        mpact.BasisState.from_npz(str(bad))
    _assert_names_both_values(exc)


@pytest.mark.skipif(not HAVE_H5PY, reason='h5py not installed (optional io extra)')
def test_hdf5_groups_mismatch_is_refused(tmp_path):
    """``from_hdf5`` refuses the same rewrite, naming both values."""
    basis = _one_group_basis()
    path = tmp_path / 'basis.h5'
    basis.to_hdf5(str(path))
    with h5py.File(path, 'r+') as f:
        assert int(f['groups'][()]) == 1
        assert np.atleast_2d(f['medium/D'][()]).shape[0] == 1
        f['groups'][...] = 7
    with pytest.raises(ValueError) as exc:
        mpact.BasisState.from_hdf5(str(path))
    _assert_names_both_values(exc)


def test_consistent_npz_loads_bitwise(tmp_path):
    path = tmp_path / 'basis.npz'
    basis = _one_group_basis()
    basis.to_npz(str(path))
    _assert_same_basis(mpact.BasisState.from_npz(str(path)), basis)


@pytest.mark.skipif(not HAVE_H5PY, reason='h5py not installed (optional io extra)')
def test_consistent_hdf5_loads_bitwise(tmp_path):
    path = tmp_path / 'basis.h5'
    basis = _one_group_basis()
    basis.to_hdf5(str(path))
    _assert_same_basis(mpact.BasisState.from_hdf5(str(path)), basis)


# A stored value BELOW the group count of D (REV-8f6ff03-01): a two-group
# basis (two rows of D) whose stored ``groups`` is rewritten to 1 or 0. A
# check that refuses only a larger stored value passes these files.

def _two_group_basis(n=4):
    """A two-group basis; serialization needs only valid shapes and signs,
    not criticality, so the arrays are plain positive values."""
    mesh = mesh_mod.slab_1d(L_CM, n)
    ones = np.ones((2, n))
    return mpact.BasisState(
        mesh, ones * [[1.4], [0.4]], ones * [[1.e7], [2.2e5]],
        ones * [[.002], [.08]], ones * [[.003], [.11]], 20.,
        np.array([[0., 0.], [.02, 0.]]), ones * [[2.], [1.]],
        [{'beta': [.0064, .0064], 'chi': [1., 0.], 'lambda': .0784}],
        chi_prompt=[1., 0.])


def _assert_names_values(exc, stored, groups) -> None:
    message = str(exc.value)
    assert re.search(rf"'groups' {stored}\b", message), message
    assert re.search(rf'\b{groups} groups\b', message), message


@pytest.mark.parametrize('stored', [1, 0], ids=['stored-1', 'stored-0'])
def test_npz_groups_below_D_is_refused(tmp_path, stored):
    basis = _two_group_basis()
    good = tmp_path / 'basis2.npz'
    basis.to_npz(str(good))
    with np.load(good, allow_pickle=False) as data:
        raw = {name: data[name] for name in data.files}
    assert int(raw['groups']) == 2
    assert np.atleast_2d(raw['D']).shape[0] == 2
    raw['groups'] = np.array(stored)
    bad = tmp_path / f'groups_{stored}.npz'
    np.savez(bad, **raw)
    with pytest.raises(ValueError) as exc:
        mpact.BasisState.from_npz(str(bad))
    _assert_names_values(exc, stored, 2)


@pytest.mark.skipif(not HAVE_H5PY, reason='h5py not installed (optional io extra)')
@pytest.mark.parametrize('stored', [1, 0], ids=['stored-1', 'stored-0'])
def test_hdf5_groups_below_D_is_refused(tmp_path, stored):
    basis = _two_group_basis()
    path = tmp_path / 'basis2.h5'
    basis.to_hdf5(str(path))
    with h5py.File(path, 'r+') as f:
        assert int(f['groups'][()]) == 2
        assert np.atleast_2d(f['medium/D'][()]).shape[0] == 2
        f['groups'][...] = stored
    with pytest.raises(ValueError) as exc:
        mpact.BasisState.from_hdf5(str(path))
    _assert_names_values(exc, stored, 2)


def test_consistent_two_group_npz_loads(tmp_path):
    """The two-group file with its own stored value still loads, so the
    refusals above are the stored value's, not the group count's."""
    path = tmp_path / 'basis2.npz'
    basis = _two_group_basis()
    basis.to_npz(str(path))
    loaded = mpact.BasisState.from_npz(str(path))
    assert loaded.G == 2
    np.testing.assert_array_equal(loaded.D, basis.D)
    np.testing.assert_array_equal(loaded.chi_prompt, basis.chi_prompt)


@pytest.mark.skipif(not HAVE_H5PY, reason='h5py not installed (optional io extra)')
def test_consistent_two_group_hdf5_loads(tmp_path):
    path = tmp_path / 'basis2.h5'
    basis = _two_group_basis()
    basis.to_hdf5(str(path))
    loaded = mpact.BasisState.from_hdf5(str(path))
    assert loaded.G == 2
    np.testing.assert_array_equal(loaded.D, basis.D)
    np.testing.assert_array_equal(loaded.chi_prompt, basis.chi_prompt)
