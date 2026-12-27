"""Export of transient fission matrices from a finished OpenMC run (``tools/tfm_openmc.py``).

No transport and no nuclear data: every test writes a small made-up statepoint and summary with ``h5py`` in the layout
of OpenMC and exports it. The production of each batch is a dense table over birth type, moment, fission bin, birth
bin, and delayed family. Its entries are multiples of 1/64, so sums over any axis are exact, and the expected arrays
are sums of this table, or numbers worked out by hand. No expected value comes from a function of the exporter. Tests
that need a statepoint skip where ``h5py`` is not installed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import stat
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'tfm_openmc.py'
_spec = importlib.util.spec_from_file_location('tfm_openmc_under_test', SCRIPT)
TOOL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TOOL)

BATCHES, FAMILIES = 4, 2
MULTIGROUP = {'energy_mode': 'multi-group'}          # the one-speed models are multigroup runs
LETTERS = 'tmdbf'               # axes of the production table after the batch axis
FILTER_TYPE = {'t': 'delayedgroupborn', 'm': 'lifetimemoment', 'd': 'mesh', 'b': 'meshborn', 'f': 'delayedgroup',
               'j': 'time'}
AXIS_NAME = {'t': 'born_type', 'm': 'moment', 'd': 'dest', 'b': 'born', 'f': 'family', 'j': 'time_bin'}
TWO_PI = 2 * math.pi

# r and z edges of the two cylindrical meshes; the edges of the coarse one are edges of the fine one
FINE = {'r': [0.0, 1.0, 2.0, 4.0], 'z': [0.0, 1.0, 3.0, 4.0, 8.0]}        # 3 rings, 4 layers, 12 bins
COARSE = {'r': [0.0, 2.0, 4.0], 'z': [0.0, 3.0, 8.0]}                      # 2 rings, 2 layers, 4 bins
# coarse bin of each fine bin, bin = ring + rings * layer: rings 0, 1 -> 0 and 2 -> 1; layers 0, 1 -> 0 and 2, 3 -> 1
FINE_TO_COARSE = [0, 0, 1, 0, 0, 1, 2, 2, 3, 2, 2, 3]
# pi (r1^2 - r0^2) (z1 - z0), rings 1, 3, 12 and 4, 12 (in units of pi cm^2)
FINE_VOLUME = math.pi * np.array([1, 3, 12, 2, 6, 24, 1, 3, 12, 4, 12, 48.0])
COARSE_VOLUME = math.pi * np.array([12, 36, 20, 60.0])


# ------------------------------------------------------------- made-up runs

ALONE = '<create_fission_neutrons>false</create_fission_neutrons>'


def settings_xml(sources=(), seed=7, mode='fixed source', more=ALONE):
    """The element ``settings`` of a run. In a fixed-source run the fission neutrons are not followed: their births
    would not be those of the source."""
    return (f'<settings><run_mode>{mode}</run_mode><seed>{seed}</seed>{more if mode == "fixed source" else ""}'
            f'{"".join(sources)}</settings>')


def settings(folder, sources=(), **more):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'settings.xml').write_text('<?xml version="1.0"?>\n' + settings_xml(sources, **more) + '\n')


def box_source(strength=1.0, inside='', particle='neutron'):
    """A source of neutrons, uniform in a box."""
    return (f'<source type="independent" strength="{strength}" particle="{particle}"><space type="box">'
            f'<parameters>-1 -2 -3 1 2 5</parameters></space>{inside}</source>')


class Run:
    """Statepoint, summary, and input files of a run that never took place."""

    def __init__(self, folder: Path, mode='eigenvalue', batches=BATCHES, **settings):
        self.folder, self.mode, self.batches = folder, mode, batches
        self.settings = {'seed': 7, 'n_particles': 500, 'n_inactive': 3, 'generations_per_batch': 1,
                         'energy_mode': 'continuous-energy', 'version': [0, 16, 1], 'cells': range(11, 16),
                         'materials': range(3), 'surfaces': {1: [4.0], 2: [0.1, -2.5, 0.3]},
                         'written': '2024-05-01 10:00:00',
                         **settings}
        self.meshes, self.filters, self.tallies, self.root_attrs = {}, {}, {}, {}
        self.change = []        # functions of the open statepoint, for damaged runs

    def box(self, number, *dims):
        self.meshes[number] = {'type': 'regular', 'dimension': np.array(dims, dtype=np.int32),
                               'lower_left': np.array([-1.0, -2.0, -3.0]), 'upper_right': np.array([1.0, 2.0, 5.0])}
        return self

    def cylinder(self, number, edges, origin=(0.0, 0.0, 0.0)):
        self.meshes[number] = {'type': 'cylindrical', 'r_grid': np.array(edges['r']),
                               'phi_grid': np.array([0.0, TWO_PI]), 'z_grid': np.array(edges['z']),
                               'origin': np.array(origin)}
        return self

    def bins_of(self, number):
        m = self.meshes[number]
        if m['type'] == 'regular':
            return int(np.prod(m['dimension']))
        return (len(m['r_grid']) - 1) * (len(m['z_grid']) - 1)

    def filter(self, letter, n, mesh=None, edges=None, born_mesh=None):
        mesh = born_mesh if letter == 'b' and born_mesh is not None else mesh
        key = (letter, mesh if letter in 'db' else None, None if edges is None else tuple(edges))
        if key not in self.filters:
            number = 101 + 7 * len(self.filters)
            bins = {'t': np.arange(n, dtype=np.int32), 'f': np.arange(1, n + 1, dtype=np.int32), 'm': None,
                    'j': edges if edges is None else np.array(edges), 'd': mesh, 'b': mesh}[letter]
            self.filters[key] = {'number': number, 'type': FILTER_TYPE[letter], 'n': n, 'bins': bins}
        return self.filters[key]['number']

    def tally(self, number, order, scores, mesh=None, estimator='collision', edges=None, born_mesh=None):
        """``order``: the filters in the order of the tally, first slowest. ``scores``: name -> (axes, samples), the
        samples with the batch axis first and the others as in ``axes``."""
        columns, sizes = [], {}
        for axes, samples in scores.values():
            assert sorted(axes) == sorted(order) and samples.shape[0] == self.batches
            sizes = dict(zip(axes, samples.shape[1:]))
            columns.append(samples.transpose([0] + [1 + axes.index(a) for a in order]).reshape(self.batches, -1))
        flat = np.stack(columns, axis=-1)
        self.tallies[number] = {
            'filters': [self.filter(a, sizes[a], mesh, edges if a == 'j' else None, born_mesh) for a in order],
            'scores': list(scores), 'estimator': estimator,
            'results': np.stack([flat.sum(axis=0), (flat ** 2).sum(axis=0)], axis=-1)}
        return self

    def write(self):
        h5py = pytest.importorskip('h5py')
        self.folder.mkdir(parents=True, exist_ok=True)
        s = self.settings
        with h5py.File(self.folder / 'statepoint.7.h5', 'w') as f:
            f.attrs['filetype'] = np.bytes_('statepoint')
            f.attrs['openmc_version'] = np.array(s['version'], dtype=np.int32)
            f.attrs['version'] = np.array([18, 1], dtype=np.int32)
            f.attrs['date_and_time'] = np.bytes_('2024-05-01 12:00:00')
            for k, v in self.root_attrs.items():
                f.attrs[k] = v
            f['run_mode'], f['energy_mode'] = np.bytes_(self.mode), np.bytes_(s['energy_mode'])
            f['seed'], f['n_particles'] = s['seed'], s['n_particles']
            f['n_batches'] = self.batches + (s['n_inactive'] if self.mode == 'eigenvalue' else 0)
            f['n_realizations'] = self.batches
            if self.mode == 'eigenvalue':
                f['n_inactive'], f['generations_per_batch'] = s['n_inactive'], s['generations_per_batch']
                f['k_combined'] = np.array([0.9925, 0.0015])
            top = f.create_group('tallies')
            for k, m in self.meshes.items():
                g = top.create_group(f'meshes/mesh {k}')
                for name, v in m.items():
                    g[name] = np.bytes_(v) if isinstance(v, str) else v
            for u in self.filters.values():
                g = top.create_group(f'filters/filter {u["number"]}')
                g['type'], g['n_bins'] = np.bytes_(u['type']), np.int32(u['n'])
                if u['bins'] is not None:
                    g['bins'] = u['bins']
            for k, t in self.tallies.items():
                g = top.create_group(f'tally {k}')
                if t['filters']:
                    g['filters'] = np.array(t['filters'], dtype=np.int32)
                g['n_filters'], g['n_realizations'] = len(t['filters']), np.int32(self.batches)
                g['estimator'], g['nuclides'] = np.bytes_(t['estimator']), np.array([b'total'])
                g['score_bins'], g['results'] = np.array(t['scores'], dtype='S'), t['results']
            for change in self.change:
                change(f)
        with h5py.File(self.folder / 'summary.h5', 'w') as f:
            f.attrs['filetype'] = np.bytes_('summary')
            f.attrs['openmc_version'] = np.array(s['version'], dtype=np.int32)
            f.attrs['date_and_time'] = np.bytes_(s['written'])
            f.create_group('geometry').attrs['n_cells'] = np.uint64(len(s['cells']))
            for i in s['cells']:
                f.create_group(f'geometry/cells/cell {i}')
            for i, coefficients in s['surfaces'].items():
                f[f'geometry/surfaces/surface {i}/coefficients'] = np.array(coefficients)
            for i in s['materials']:
                f.create_group(f'materials/material {i}')
        return self

    def model_files(self, together=False, sources=()):
        """``geometry.xml`` and ``materials.xml``, or ``model.xml`` with the settings too, of the model that the
        summary describes now."""
        s = self.settings
        geometry = '<geometry>' + ''.join(f'<cell id="{i}" material="0" universe="1"/>' for i in s['cells']) + ''.join(
            f'<surface id="{i}" type="any" coeffs="{" ".join(map(repr, c))}"/>' for i, c in s['surfaces'].items()
        ) + '</geometry>'
        materials = '<materials>' + ''.join(f'<material id="{i}"/>' for i in s['materials']) + '</materials>'
        if together:
            text = settings_xml(sources, s['seed'], self.mode)
            (self.folder / 'model.xml').write_text(f'<model>{materials}{geometry}{text}</model>')
        else:
            (self.folder / 'geometry.xml').write_text(geometry)
            (self.folder / 'materials.xml').write_text(materials)
        return self

    def arguments(self, model, out, *more):
        return ['export', '--statepoint', str(self.folder / 'statepoint.7.h5'), '--summary',
                str(self.folder / 'summary.h5'), '--model', model, '--out', str(out), *map(str, more)]


def exported(run: Run, model: str, out: Path, *more, npz='tfm_matrices.npz') -> tuple[dict, dict]:
    run.write()
    assert TOOL.main(run.arguments(model, out, *more)) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted([npz, 'manifest.json'])
    with np.load(out / npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads((out / 'manifest.json').read_text())


def refused(capsys, run: Run, model: str, out: Path, *more, says: str = '', write=True):
    """Exit 2 with a message, and nothing new beside the output directory, which is not made."""
    if write:
        run.write()
    capsys.readouterr()
    before = sorted(out.parent.iterdir())
    assert TOOL.main(run.arguments(model, out, *more)) == 2
    err = capsys.readouterr().err
    assert says in err and err.startswith('tfm_openmc: ')
    assert not out.exists() and sorted(out.parent.iterdir()) == before


def padded(x, bins):
    """A table [batch, type, dest, born, ...] with empty bins added up to ``bins``."""
    more = bins - x.shape[2]
    return np.pad(x, [(0, 0), (0, 0), (0, more), (0, more)] + [(0, 0)] * (x.ndim - 4))


def table(seed, bins, batches=BATCHES, families=FAMILIES, top=64):
    """Prompt and delayed production per batch: [batch, type, moment, dest, born(, family)], multiples of 1/64.

    Moments 1 and 2 are independent numbers, so an exchange of two moments shows."""
    rng = np.random.default_rng(seed)
    shape = (batches, families + 1, 3, bins, bins)
    return rng.integers(0, top, shape) / 64, rng.integers(0, top // 8, shape + (families,)) / 64


def coarser(prompt, delayed, index):
    """The same production on a coarser mesh; ``index`` is the coarse bin of each fine bin."""
    n = max(index) + 1
    out = []
    for x in (prompt, delayed):
        y = np.zeros(x.shape[:3] + (n, n) + x.shape[5:])
        for d, i in enumerate(index):
            for b, j in enumerate(index):
                y[:, :, :, i, j] += x[:, :, :, d, b]
        out.append(y)
    return tuple(out)


def reduced(x, axes):
    """Sum a table over the axes that are not in ``axes``; without ``m`` the moment 0 is taken."""
    have = LETTERS[:x.ndim - 1]
    if 'm' in have and 'm' not in axes:
        x, have = x[:, :, 0], have.replace('m', '')
    return x.sum(axis=tuple(1 + i for i, a in enumerate(have) if a not in axes))


def samples_of(prompt, delayed):
    """Score -> function of the axes that gives (axes, samples per batch)."""
    nu = prompt + delayed.sum(axis=-1)
    parts = {'nu-fission': nu, 'prompt-nu-fission': prompt, 'delayed-nu-fission': delayed}
    return lambda score, axes: (axes, reduced(parts[score], axes))


def check_tallied(arrays, manifest, name, axes, samples):
    """Mean, and the standard deviation of the mean from the batches (n - 1), of one exported array."""
    mean, std = samples.mean(axis=0), samples.std(axis=0, ddof=1) / math.sqrt(samples.shape[0])
    got = arrays[f'{name}_mean']
    assert got.shape == mean.shape, name
    assert np.array_equal(got, mean), name
    np.testing.assert_allclose(arrays[f'{name}_std'], std, rtol=1e-12, atol=1e-15, err_msg=name)
    assert manifest['axes'][name] == [AXIS_NAME[a] for a in axes], name


# name of the array -> (its axes, score), for the tallies with a mesh in an eigenvalue run
MAIN = {'nu_fission_mom': ('mdb', 'nu-fission'), 'prompt_nu_fission_mom': ('mdb', 'prompt-nu-fission'),
        'delayed_nu_fission_mom': ('mdbf', 'delayed-nu-fission')}
WITHOUT_MOMENTS = {'nu_fission': ('db', 'nu-fission'), 'delayed_nu_fission': ('dbf', 'delayed-nu-fission')}
ROWS = {'nu_fission_rowmom': ('md', 'nu-fission'), 'prompt_nu_fission_rowmom': ('md', 'prompt-nu-fission'),
        'delayed_nu_fission_rowmom': ('mdf', 'delayed-nu-fission')}
BORN = {'bt_nu_fission': ('tdb', 'nu-fission'), 'bt_prompt_nu_fission': ('tdb', 'prompt-nu-fission'),
        'bt_delayed_nu_fission': ('tdbf', 'delayed-nu-fission')}
BORN_ROWS = {'bt_nu_fission_rowmom': ('tmd', 'nu-fission'), 'bt_prompt_nu_fission_rowmom': ('tmd', 'prompt-nu-fission')}
BORN_MOMENTS = {'bt_nu_fission_mom': ('tmdb', 'nu-fission'), 'bt_prompt_nu_fission_mom': ('tmdb', 'prompt-nu-fission'),
                'bt_delayed_nu_fission_mom': ('tmdbf', 'delayed-nu-fission')}
# orders of the filters in a tally, as OpenMC input would name them
BORN_FIRST = {'b': 'b', 'mdb': 'bdm', 'mdbf': 'bdfm', 'db': 'bd', 'dbf': 'bdf', 'md': 'dm', 'mdf': 'dfm',
              'tdb': 'tbd', 'tdbf': 'tbdf', 'tmd': 'tdm', 'tmdb': 'tbdm', 'tmdbf': 'tbdfm'}
SHUFFLED = {'mdb': 'dmb', 'mdbf': 'fmdb', 'db': 'db', 'dbf': 'fdb', 'md': 'md', 'mdf': 'fmd', 'tdb': 'bdt',
            'tdbf': 'dfbt', 'tmd': 'mdt', 'tmdb': 'mdbt', 'tmdbf': 'fdmbt'}


def add_all(run, first, wanted, source, mesh, orders=BORN_FIRST):
    """One tally per set of axes with all its scores, as one run would hold them."""
    grouped = {}
    for axes, score in wanted.values():
        grouped.setdefault((axes, score.startswith('delayed')), {})[score] = source(score, axes)
    for i, ((axes, _), scores) in enumerate(grouped.items()):
        run.tally(first + i, orders[axes], scores, mesh=mesh)


def check_all(arrays, manifest, prefix, wanted, source):
    for name, (axes, score) in wanted.items():
        check_tallied(arrays, manifest, prefix + name, axes, source(score, axes)[1])


# ---------------------------------------------------------- eigenvalue runs

@pytest.mark.parametrize('orders', [BORN_FIRST, SHUFFLED], ids=['birth bin first', 'other order'])
def test_eigenvalue_run_with_two_meshes(tmp_path, orders):
    """Both meshes of one run, with moments and birth types, in two orders of the filters."""
    fine = table(1, 12)
    coarse = coarser(*fine, [i // 2 for i in range(12)])
    run = Run(tmp_path / 'run').box(1, 3, 2, 1).box(2, 2, 3, 2)
    a, r1 = samples_of(*coarse), samples_of(*fine)
    add_all(run, 1, MAIN | BORN | BORN_ROWS, a, 1, orders)
    add_all(run, 21, MAIN | BORN | BORN_MOMENTS, r1, 2, orders)
    run.tally(40, '', {'nu-fission': a('nu-fission', '')})
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    check_all(arrays, manifest, '', MAIN | BORN | BORN_ROWS, a)
    check_all(arrays, manifest, 'r1_', MAIN | BORN | BORN_MOMENTS, r1)
    check_tallied(arrays, manifest, 'nu_fission_global', '', a('nu-fission', '')[1])
    # births in a bin: production over dest, summed over the birth bins
    for prefix, source in (('', a), ('r1_', r1)):
        row = source('nu-fission', 'd')[1].mean(axis=0)
        np.testing.assert_allclose(arrays[prefix + 'birth_fraction'], row / row.sum(), rtol=1e-14)
        assert manifest['axes'][prefix + 'birth_fraction'] == ['dest']
    assert manifest['producer'] == 'openmc-tfm' and manifest['version'] == 1
    assert manifest['kind'] == 'eigenvalue' and manifest['model'] == 'triga'
    assert manifest['delayed_families'] == FAMILIES and manifest['tallies_not_exported'] == []
    assert list(manifest['meshes']) == ['A', 'R1']
    assert manifest['meshes']['A']['dims'] == [3, 2, 1] and manifest['meshes']['R1']['n_bins'] == 12
    assert arrays['mesh_dims'].tolist() == [3, 2, 1] and arrays['r1_mesh_dims'].tolist() == [2, 3, 2]
    assert arrays['mesh_lower_left'].tolist() == [-1, -2, -3] and arrays['mesh_upper_right'].tolist() == [1, 2, 5]
    assert arrays['k_combined_mean'] == 0.9925 and arrays['k_combined_std'] == 0.0015
    # the record of the arrays and of the sums that must hold
    assert set(manifest['arrays']) == set(arrays)
    for name, v in arrays.items():
        assert manifest['arrays'][name] == {'shape': list(v.shape), 'dtype': str(v.dtype)}
    checks = manifest['sum_checks_max_rel']
    assert {'bt_nu_fission', 'bt_delayed_nu_fission', 'r1_bt_nu_fission_mom', 'all_bins_against_no_mesh',
            'r1_all_bins_against_no_mesh'} <= set(checks) and max(checks.values()) < 1e-12


def test_births_by_type_worked_by_hand(tmp_path):
    """Three bins, one delayed family, two batches: every derived number is a fraction found on paper.

    Production per source neutron, [fission bin, birth bin]: born prompt 4 (0,0) and 2 (1,0), of which 1 (0,0) is
    delayed; born delayed 1 (0,1), all of it delayed. Births: bin 0 prompt 4 - 1 = 3, delayed 1 + 1 = 2; bin 1 prompt
    2; nothing in bin 2; 7 in all. The 4 is 3 in one batch and 5 in the other, so its standard deviation is 1.
    """
    nu, delayed = np.zeros((2, 2, 3, 3)), np.zeros((2, 2, 3, 3, 1))
    nu[:, 0, 0, 0], nu[:, 0, 1, 0], nu[:, 1, 0, 1] = [3, 5], 2, 1
    delayed[:, 0, 0, 0, 0], delayed[:, 1, 0, 1, 0] = 1, 1
    for model, number, prefix, bins, mode in (('triga', 1, '', 3, {}), ('triga', 2, 'r1_', 3, {}),
                                              ('one-speed-slab', 2, 'X50_', 50, MULTIGROUP)):
        run = Run(tmp_path / f'{model}{number}', batches=2, **mode).box(number, bins, 1, 1)
        run.tally(1, 'bd', {'nu-fission': ('db', padded(nu, bins).sum(axis=1))}, mesh=number)
        run.tally(2, 'tbd', {'nu-fission': ('tdb', padded(nu, bins))}, mesh=number)
        run.tally(3, 'tbdf', {'delayed-nu-fission': ('tdbf', padded(delayed, bins))}, mesh=number)
        arrays, manifest = exported(run, model, tmp_path / f'out{model}{number}')
        rest = bins - 3                  # empty bins of the slab mesh
        np.testing.assert_allclose(arrays[prefix + 'birth_fraction'], [5 / 7, 2 / 7, 0] + [0] * rest, rtol=1e-15)
        np.testing.assert_allclose(arrays[prefix + 'bt_birth_fraction'],
                                   [[3 / 7, 2 / 7, 0] + [0] * rest, [2 / 7, 0, 0] + [0] * rest], rtol=1e-15)
        transfer = np.zeros((2, bins, bins))
        transfer[0, 0, 0], transfer[0, 1, 0] = 28 / 3, 14 / 3
        np.testing.assert_allclose(arrays[prefix + 'bt_transfer_nu_fission'], transfer, rtol=1e-14)
        # born prompt in bin 1 and born delayed in bin 0: births, no production; born delayed in bin 1: the reverse
        assert arrays[prefix + 'bt_column_status'].tolist() == [[1, 2, 0] + [0] * rest, [2, 3, 0] + [0] * rest]
        np.testing.assert_allclose(arrays[prefix + 'bt_column_rel_error'],
                                   [[1 / 6, -1, -1] + [-1] * rest, [-1, 0, -1] + [-1] * rest], rtol=1e-14)
        assert arrays[prefix + 'nu_fission_std'][0, 0] == 1.0
        born = manifest['born_type_statistics'][manifest['tallies']['1']['mesh']]
        assert born['delayed_birth_fraction'] == pytest.approx(2 / 7, rel=1e-15)
        assert born['columns_by_status'] == {'0': 2 + 2 * rest, '1': 1, '2': 2, '3': 1}
        assert born['most_negative_prompt_production'] == 0.0
        assert set(manifest['derived']['bt_column_status']) == {'0', '1', '2', '3'}
        assert 'no births by fission' in manifest['derived']['bt_column_status']['3']
        assert manifest['axes'][prefix + 'bt_transfer_nu_fission'] == ['born_type', 'dest', 'born']


@pytest.mark.parametrize('model, number, key, prefix, mode', [
    ('triga', 1, 'A', '', {}), ('one-speed-box', 2, 'B4', 'B4_', MULTIGROUP)], ids=['triga', 'one-speed-box'])
def test_negative_prompt_production_is_set_to_zero_and_recorded(tmp_path, model, number, key, prefix, mode):
    """The delayed production of one entry is above its total by 1/2: 0 prompt births there, not -1/2."""
    nu, delayed = np.zeros((2, 2, 2, 2)), np.zeros((2, 2, 2, 2, 1))
    nu[:, 0, 0, 0], nu[:, 0, 0, 1], nu[:, 1, 1, 1] = 3, 1, 1
    delayed[:, 0, 0, 1, 0] = 1.5
    run = Run(tmp_path / 'run', batches=2, **mode).box(number, 4, 1, 1)
    run.tally(5, 'tbd', {'nu-fission': ('tdb', padded(nu, 4))}, mesh=number)
    run.tally(6, 'tbdf', {'delayed-nu-fission': ('tdbf', padded(delayed, 4))}, mesh=number)
    arrays, manifest = exported(run, model, tmp_path / 'out')
    # prompt births 3 in bin 0 and 1 in bin 1, delayed 1.5 in bin 0, 5.5 in all
    np.testing.assert_allclose(arrays[prefix + 'bt_birth_fraction'], np.array([[3, 1, 0, 0], [1.5, 0, 0, 0]]) / 5.5,
                               rtol=1e-15)
    assert manifest['born_type_statistics'][key]['most_negative_prompt_production'] == -0.5


def test_births_by_type_of_several_families(tmp_path):
    """Family i goes to type i + 1, and the births are those of the bin of the fission, not of the parent."""
    prompt, delayed = table(5, 4)
    source = samples_of(prompt, delayed)
    births = np.vstack([reduced(prompt, 'd').mean(axis=0)[None], reduced(delayed, 'df').mean(axis=0).T])
    for model, number, prefix, mode in (('triga', 1, '', {}), ('one-speed-box', 2, 'B4_', MULTIGROUP)):
        run = Run(tmp_path / model, **mode).box(number, 4, 1, 1)
        add_all(run, 1, BORN, source, number)
        arrays, manifest = exported(run, model, tmp_path / f'out-{model}')
        s = arrays[prefix + 'bt_birth_fraction']
        np.testing.assert_allclose(s, births / births.sum(), rtol=1e-14)
        nu = source('nu-fission', 'tdb')[1].mean(axis=0)
        expected = [[[nu[t, d, b] * births.sum() / births[t, b] for b in range(4)] for d in range(4)]
                    for t in range(3)]
        np.testing.assert_allclose(arrays[prefix + 'bt_transfer_nu_fission'], expected, rtol=1e-13)
        std = source('nu-fission', 'tdb')[1].std(axis=0, ddof=1) / 2
        np.testing.assert_allclose(arrays[prefix + 'bt_column_rel_error'],
                                   np.sqrt((std ** 2).sum(axis=1)) / nu.sum(axis=1), rtol=1e-12)
        statistics = manifest['born_type_statistics'][manifest['tallies']['1']['mesh']]
        assert statistics['prompt_plus_delayed_against_total_max_rel'] < 1e-14


def test_estimators_and_values_without_a_mesh(tmp_path):
    """Track-length and collision production stay apart; the decay constants are rate over production."""
    rng = np.random.default_rng(3)
    prompt, delayed = table(4, 6)
    source = samples_of(prompt, delayed)
    tracks, absorbed = rng.integers(0, 64, (2, BATCHES, 6, 6)) / 64
    speed = rng.integers(1, 64, (BATCHES, 6)) / 64
    single = {s: ('', rng.integers(1, 64, BATCHES) / 64)
              for s in ('ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator')}
    by_family = ('f', rng.integers(1, 64, (BATCHES, FAMILIES)) / 64)
    made = source('delayed-nu-fission', 'f')
    run = Run(tmp_path / 'run').box(1, 3, 2, 1)
    run.tally(1, 'bd', {'nu-fission': ('db', tracks), 'absorption': ('db', absorbed)}, mesh=1, estimator='tracklength')
    run.tally(2, 'bd', {'nu-fission': source('nu-fission', 'db')}, mesh=1)
    run.tally(3, 'bdf', {'delayed-nu-fission': source('delayed-nu-fission', 'dbf')}, mesh=1)
    run.tally(4, 'd', {'inverse-velocity': ('d', speed)}, mesh=1, estimator='tracklength')
    run.tally(5, '', single)
    run.tally(6, 'f', {'ifp-beta-numerator': by_family})
    run.tally(7, 'f', {'delayed-nu-fission': made, 'decay-rate': ('f', made[1] * np.array([0.125, 2.0]))})
    add_all(run, 11, ROWS, source, 1)
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    check_all(arrays, manifest, '', WITHOUT_MOMENTS | ROWS, source)
    for name, axes, samples in (('nu_fission_tl', 'db', tracks), ('absorption', 'db', absorbed),
                                ('inverse_velocity', 'd', speed), ('ifp_beta_num_by_family', *by_family),
                                ('ifp_time_num', *single['ifp-time-numerator']),
                                ('ifp_beta_num', *single['ifp-beta-numerator']),
                                ('ifp_denom', *single['ifp-denominator']), ('delayed_nu_fission_global', *made)):
        check_tallied(arrays, manifest, name, axes, samples)
    np.testing.assert_allclose(arrays['decay_constant_per_s'], [0.125, 2.0], rtol=1e-14)
    row = source('nu-fission', 'd')[1].mean(axis=0)      # the collision estimator gives the births
    np.testing.assert_allclose(arrays['birth_fraction'], row / row.sum(), rtol=1e-14)
    assert manifest['tallies']['1']['estimator'] == 'tracklength'
    assert manifest['tallies']['1']['arrays'] == ['nu_fission_tl', 'absorption']


def test_absorption_by_birth_type_and_moment(tmp_path):
    absorbed, _ = table(9, 20)
    run = Run(tmp_path / 'run', **MULTIGROUP).box(1, 20, 1, 1)
    run.tally(1, 'tbdm', {'absorption': ('tmdb', absorbed)}, mesh=1)
    arrays, manifest = exported(run, 'one-speed-slab', tmp_path / 'out')
    check_tallied(arrays, manifest, 'X20_bt_absorption_mom', 'tmdb', absorbed)


def test_a_run_without_a_mesh(tmp_path):
    """Only the values without a mesh, for every model; the cylindrical one needs no volumes then."""
    x = np.array([1.0, 2.0, 3.0, 6.0])       # mean 3, sum of squared deviations 14, so std = sqrt(14/3/4)
    for model in ('triga', 'msre', 'one-speed-box', 'one-speed-slab'):
        run = Run(tmp_path / model, **(MULTIGROUP if 'speed' in model else {})).tally(3, '', {'nu-fission': ('', x)})
        arrays, manifest = exported(run, model, tmp_path / f'out-{model}')
        assert set(arrays) == {'nu_fission_global_mean', 'nu_fission_global_std', 'k_combined_mean', 'k_combined_std'}
        assert arrays['nu_fission_global_mean'] == 3.0 and arrays['nu_fission_global_mean'].shape == ()
        assert float(arrays['nu_fission_global_std']) == pytest.approx(math.sqrt(14 / 12), rel=1e-14)
        assert manifest['meshes'] == {} and manifest['delayed_families'] is None


@pytest.mark.parametrize('model, names', [
    ('triga', {1: ('A', '', [2, 2, 1]), 2: ('R1', 'r1_', [3, 2, 1]), 3: ('R2', 'r2_', [4, 2, 1])}),
    ('one-speed-box', {1: ('B1', 'B1_', [1, 1, 1]), 2: ('B4', 'B4_', [4, 1, 1])}),
    ('one-speed-slab', {1: ('X20', 'X20_', [20, 1, 1]), 2: ('X50', 'X50_', [50, 1, 1])}),
], ids=['triga', 'one-speed-box', 'one-speed-slab'])
def test_names_of_the_box_meshes(tmp_path, model, names):
    """The number of the mesh gives its name; sizes are those of the statepoint."""
    run, sources = Run(tmp_path / 'run', **({} if model == 'triga' else MULTIGROUP)), {}
    for k, (_, _, dims) in names.items():
        run.box(k, *dims)
        sources[k] = samples_of(*table(k, math.prod(dims)))
        add_all(run, 10 * k, MAIN, sources[k], k)
    arrays, manifest = exported(run, model, tmp_path / 'out')
    for k, (key, prefix, dims) in names.items():
        check_all(arrays, manifest, prefix, MAIN, sources[k])
        assert manifest['meshes'][key]['id'] == k and arrays[prefix + 'mesh_dims'].tolist() == dims
    assert 'x fastest' in manifest['mesh_bin_order']


def test_mesh_series_has_names_of_its_own(tmp_path):
    """A run with one of the two extra meshes of the series: tallies by birth type and row moments of every mesh are
    named by mesh, the full moments keep the names of the main runs."""
    fine = table(11, 12)
    sources = {k: samples_of(*coarser(*fine, index)) for k, index in
               {1: [0] * 6 + [1] * 6, 2: [i // 4 for i in range(12)], 3: [i // 3 for i in range(12)],
                4: [i // 2 for i in range(12)], 5: list(range(12))}.items()}
    bins = {1: 2, 2: 3, 3: 4, 4: 6, 5: 12}
    names = {1: 'ms_a_', 2: 'ms_r1_', 3: 'ms_r2_', 4: 'ms_ap_', 5: 'ms_r3_'}
    own = {k: v for k, v in (BORN | BORN_ROWS | ROWS | WITHOUT_MOMENTS).items() if 'delayed' not in k}
    run = Run(tmp_path / 'run')
    for k, source in sources.items():
        run.box(k, bins[k], 1, 1)
        add_all(run, 100 * k, own, source, k)
    add_all(run, 1, MAIN, sources[1], 1)
    run.tally(99, '', {'nu-fission': sources[1]('nu-fission', '')})
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    for k, source in sources.items():
        check_all(arrays, manifest, names[k], own, source)
        assert arrays[names[k] + 'mesh_dims'].tolist() == [bins[k], 1, 1]
        for check in ('bt_nu_fission', 'bt_nu_fission_rowmom', 'bt_prompt_nu_fission_rowmom',
                      'bt_nu_fission_against_row', 'all_bins_against_no_mesh'):
            assert names[k] + check in manifest['sum_checks_max_rel']
    check_all(arrays, manifest, '', MAIN, sources[1])
    assert arrays['mesh_dims'].tolist() == [2, 1, 1]
    assert not [k for k in arrays if k.startswith(('r1_', 'r2_', 'r3_', 'ap_', 'bt_'))]
    assert list(manifest['meshes']) == ['A', 'R1', 'R2', 'Ap', 'R3']


def test_sums_of_the_series_are_checked(tmp_path, capsys):
    """On a mesh without the full moments: birth types against the tally without them, and against no mesh, of which the
    bins can only hold too much."""
    source = samples_of(*table(14, 4))
    wanted = {k: (BORN | WITHOUT_MOMENTS)[k] for k in ('bt_nu_fission', 'nu_fission')}
    for number, factor, says in ((2, 1.001, 'ms_r3_bt_nu_fission'), (9, 0.999, 'ms_r3_all_bins_against_no_mesh')):
        run = Run(tmp_path / 'run').box(5, 4, 1, 1)
        add_all(run, 1, wanted, source, 5)
        run.tally(9, '', {'nu-fission': source('nu-fission', '')})
        run.tallies[number]['results'][..., 0] *= factor
        refused(capsys, run, 'triga', tmp_path / 'out', says=says)


@pytest.mark.parametrize('extra, name', [(4, 'ms_ap_'), (5, 'ms_r3_')])
def test_one_extra_mesh_makes_a_series(tmp_path, extra, name):
    fine, coarse = samples_of(*table(13, 4)), samples_of(*coarser(*table(13, 4), [0, 0, 1, 1]))
    run = Run(tmp_path / 'run').box(extra, 4, 1, 1).box(1, 2, 1, 1)
    add_all(run, 1, BORN_ROWS, fine, extra)
    add_all(run, 11, BORN_ROWS, coarse, 1)
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    check_all(arrays, manifest, name, BORN_ROWS, fine)
    check_all(arrays, manifest, 'ms_a_', BORN_ROWS, coarse)


def test_two_main_meshes_are_no_series(tmp_path):
    """Without the extra meshes the row moments and birth types keep the names of the main runs."""
    source = samples_of(*table(12, 4))
    run = Run(tmp_path / 'run').box(3, 2, 2, 1)
    add_all(run, 1, BORN | ROWS, source, 3)
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    check_all(arrays, manifest, 'r2_', BORN | ROWS, source)
    assert not [k for k in arrays if k.startswith('ms_')]


# ------------------------------------------------ cylindrical mesh, volumes

def volumes_file(path, **change):
    """Salt in every bin of the coarse mesh, in all but three of the fine one."""
    salt = 0.25 * FINE_VOLUME
    salt[1], salt[5], salt[7] = 0.0, 1e-10 * FINE_VOLUME[5], 1e-8 * FINE_VOLUME[7]
    data = {'C2_bin_volume_cm3': FINE_VOLUME, 'C2_salt_volume_cm3': salt, 'C1_bin_volume_cm3': COARSE_VOLUME,
            'C1_salt_volume_cm3': 0.5 * COARSE_VOLUME, 'C1_salt_eq_volume_cm3': 0.75 * COARSE_VOLUME, **change}
    np.savez(path, **{k: v for k, v in data.items() if v is not None})
    return path


def cylinder_run(folder, **more):
    fine = table(21, 12)
    sources = samples_of(*fine), samples_of(*coarser(*fine, FINE_TO_COARSE))
    run = Run(folder, **more).cylinder(1, FINE).cylinder(2, COARSE)
    add_all(run, 1, MAIN | BORN, sources[0], 1)
    add_all(run, 21, MAIN | BORN | BORN_ROWS, sources[1], 2)
    return run, sources


def test_cylindrical_meshes_with_volumes(tmp_path):
    run, (fine, coarse) = cylinder_run(tmp_path / 'run')
    volumes = volumes_file(tmp_path / 'vol.npz')
    arrays, manifest = exported(run, 'msre', tmp_path / 'out', '--volumes', volumes)
    check_all(arrays, manifest, 'C2_', MAIN | BORN, fine)
    check_all(arrays, manifest, 'C1_', MAIN | BORN | BORN_ROWS, coarse)
    assert arrays['C2_mesh_dims'].tolist() == [3, 1, 4] and arrays['C1_mesh_dims'].tolist() == [2, 1, 2]
    assert arrays['C2_mesh_origin'].tolist() == [0, 0, 0]
    assert manifest['meshes']['C2']['r_edges'] == FINE['r'] and manifest['meshes']['C1']['z_edges'] == COARSE['z']
    assert 'r fastest' in manifest['mesh_bin_order']
    with np.load(volumes) as z:
        for name in z.files:
            assert np.array_equal(arrays[name], z[name]), name
    # no salt, and a share of 1e-10, count as empty; a share of 1e-8 holds fuel
    assert arrays['C2_fueled_bins'].tolist() == [1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
    assert arrays['C1_fueled_bins'].tolist() == [1, 1, 1, 1] and 'C2_salt_eq_volume_cm3' not in arrays
    assert manifest['volumes']['file'] == 'vol.npz'
    assert manifest['volumes']['sha256'] == hashlib.sha256(volumes.read_bytes()).hexdigest()


@pytest.mark.parametrize('change, says', [
    ({'C1_salt_volume_cm3': None}, 'has no C1_salt_volume_cm3'),
    ({'C2_bin_volume_cm3': FINE_VOLUME * 1.001}, 'not those of mesh C2'),
    ({'C2_bin_volume_cm3': FINE_VOLUME.reshape(4, 3).T.ravel()}, 'not those of mesh C2'),       # layers fastest
    ({'C1_bin_volume_cm3': COARSE_VOLUME[:3]}, 'not one volume per bin'),
    ({'C1_salt_volume_cm3': 1.01 * COARSE_VOLUME}, 'more salt than volume'),
    ({'C1_salt_volume_cm3': -COARSE_VOLUME}, 'not one volume per bin'),
    ({'C1_salt_eq_volume_cm3': np.nan * COARSE_VOLUME}, 'not one volume per bin'),
    ({'C1_salt_eq_volume_cm3': 0.5 * (1 - 2e-6) * COARSE_VOLUME}, 'below the salt or above the volume'),
    ({'C1_salt_eq_volume_cm3': (1 + 2e-6) * COARSE_VOLUME}, 'below the salt or above the volume'),
], ids=['missing', 'other size', 'other order', 'other length', 'too much salt', 'negative', 'not finite',
        'basket below the salt', 'basket above the bin'])
def test_volumes_that_do_not_fit_are_refused(tmp_path, capsys, change, says):
    run, _ = cylinder_run(tmp_path / 'run')
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', volumes_file(tmp_path / 'v.npz', **change), says=says)


def test_volumes_are_required(tmp_path, capsys):
    run, _ = cylinder_run(tmp_path / 'run')
    refused(capsys, run, 'msre', tmp_path / 'out', says='needs --volumes')
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', tmp_path / 'none.npz')


@pytest.mark.parametrize('content', [b'', b'PK\x03\x04 cut short', b'text', 'npy'],
                         ids=['empty', 'cut short', 'text', 'one array'])
def test_a_volumes_file_that_is_no_npz_is_refused(tmp_path, capsys, content):
    run, _ = cylinder_run(tmp_path / 'run')
    path = tmp_path / 'v.npz'
    if content == 'npy':
        with open(path, 'wb') as f:
            np.save(f, FINE_VOLUME)
    else:
        path.write_bytes(content)
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', path, says='no npz file')


# --------------------------------------------- fixed source, with time bins

EDGES_A, EDGES_B = [0.0, 2e-4, 4e-4], [0.0, 1e-4, 2e-4, 3e-4, 4e-4]


def timed_run(folder, **more):
    """Production of a pulse on two meshes: a table [batch, moment, dest, born, fine time bin] on each."""
    rng = np.random.default_rng(31)
    r1 = rng.integers(0, 64, (BATCHES, 3, 6, 6, 4)) / 64
    a = r1.reshape(BATCHES, 3, 3, 2, 3, 2, 4).sum(axis=(3, 5))
    run = Run(folder, 'fixed source', **more).box(1, 3, 1, 1).box(2, 1, 3, 2)
    for k, x in ((1, a), (2, r1)):
        run.tally(10 * k, 'bdj', {'nu-fission': ('dbj', x[:, 0].reshape(BATCHES, *x.shape[2:4], 2, 2).sum(axis=-1))},
                  mesh=k, edges=EDGES_A)
        run.tally(10 * k + 1, 'bdm', {'nu-fission': ('mdb', x.sum(axis=-1))}, mesh=k)
    whole = r1.sum(axis=(2, 3))
    run.tally(31, 'j', {'nu-fission': ('j', whole[:, 0])}, edges=EDGES_B)
    run.tally(32, 'm', {'nu-fission': ('m', whole.sum(axis=-1))})
    run.tally(33, 'jm', {'nu-fission': ('mj', whole)}, edges=EDGES_B)
    settings(folder, [box_source()])
    return run, {'A': a, 'R1': r1}


@pytest.mark.parametrize('mesh', ['A', 'R1'])
def test_time_kernel_of_one_mesh(tmp_path, mesh):
    run, tables = timed_run(tmp_path / 'run')
    rates = np.array([[0.5, 0.25, 0.125], [0.5, 0.25, 0.375], [1.0, 0.25, 0.25], [2.0, 0.25, 0.25]])
    run.tally(34, '', {f'(n,{i + 2}n)': ('', rates[:, i]) for i in range(3)})
    arrays, manifest = exported(run, 'triga', tmp_path / 'out', '--mesh', mesh, npz='tfm_time_kernel.npz')
    x = tables[mesh]
    whole = x.sum(axis=(2, 3))
    check_tallied(arrays, manifest, 'A', 'dbj', np.stack([x[:, 0, ..., :2].sum(axis=-1), x[:, 0, ..., 2:].sum(axis=-1)],
                                                        axis=-1))
    check_tallied(arrays, manifest, 'M', 'mdb', x.sum(axis=-1))
    check_tallied(arrays, manifest, 'hist_B', 'j', whole[:, 0])
    check_tallied(arrays, manifest, 'global_moments', 'm', whole.sum(axis=-1))
    check_tallied(arrays, manifest, 'time_bin_moments_B', 'mj', whole)
    assert arrays['edges_A_s'].tolist() == EDGES_A and arrays['edges_B_s'].tolist() == EDGES_B
    assert arrays['mesh_dims'].tolist() == {'A': [3, 1, 1], 'R1': [1, 3, 2]}[mesh]
    assert manifest['kind'] == 'fixed-source' and manifest['mesh_key'] == mesh and list(manifest['meshes']) == [mesh]
    assert manifest['histories'] == 500 * BATCHES
    # one, two, and three added neutrons: 1 + 2 * 0.25 + 3 * 0.25
    assert manifest['reactions_per_source_neutron'] == {'(n,2n)': 1.0, '(n,3n)': 0.25, '(n,4n)': 0.25}
    assert manifest['secondary_neutrons_per_source_neutron'] == 2.25
    assert manifest['tallies']['34']['scores'] == ['(n,2n)', '(n,3n)', '(n,4n)']
    assert manifest['tallies_not_exported'] == []


def test_time_kernel_refusals(tmp_path, capsys):
    out = tmp_path / 'out'
    run, _ = timed_run(tmp_path / 'run')
    refused(capsys, run, 'triga', out, says='needs --mesh')
    refused(capsys, run, 'triga', out, '--mesh', 'C2', says='needs --mesh')
    refused(capsys, run, 'triga', out, '--mesh', 'R2', says='did not tally A, M')
    run.tallies[31]['results'][0] *= 1.001
    refused(capsys, run, 'triga', out, '--mesh', 'A', says='hist_B_against_global_moment_0')
    run, _ = timed_run(tmp_path / 'run')
    run.tallies[10]['results'][3] *= 1.001
    refused(capsys, run, 'triga', out, '--mesh', 'A', says='A_over_time_against_M0')
    del run.tallies[33]
    refused(capsys, run, 'triga', out, '--mesh', 'R1', says='time_bin_moments_B')


# ------------------------------------------ fixed source, uniform per column

RINGS = [(0, 0, 0.25), (2, 0, 0.125), (1, 2, 0.5), (1, 3, 0.125)]     # ring, layer, strength; bins 0, 2, 7, 10


def ring_xml(ring, layer, strength, origin='0.0 0.0 0.0', r_type='powerlaw', power=' 1.0', wide=0.0):
    r, z = FINE['r'][ring:ring + 2], FINE['z'][layer:layer + 2]
    return (f'<source type="independent" strength="{strength}" particle="neutron"><space type="cylindrical">'
            f'<r type="{r_type}" parameters="{r[0]} {r[1]}{power}"/><phi type="uniform" parameters="0.0 {TWO_PI!r}"/>'
            f'<z type="uniform" parameters="{z[0]} {z[1] + wide}"/><origin>{origin}</origin></space></source>')


COLUMN = {'nu_fission': ('db', 'nu-fission'), 'prompt_nu_fission': ('db', 'prompt-nu-fission'),
          'delayed_nu_fission': ('dbf', 'delayed-nu-fission'), 'column_nu_fission': ('b', 'nu-fission')}


def column_run(folder, keep=(0, 2, 7, 10)):
    prompt, delayed = table(41, 12)
    empty = [b for b in range(12) if b not in keep]
    prompt[:, :, :, :, empty], delayed[:, :, :, :, empty] = 0, 0
    fine, coarse = samples_of(prompt, delayed), samples_of(*coarser(prompt, delayed, FINE_TO_COARSE))
    run = Run(folder, 'fixed source').cylinder(1, FINE).cylinder(2, COARSE)
    add_all(run, 1, COLUMN | MAIN, fine, 1)
    add_all(run, 21, COLUMN, coarse, 2)
    run.tally(40, '', {'nu-fission': fine('nu-fission', '')})
    settings(folder, [ring_xml(*x) for x in RINGS])
    return run, (fine, coarse)


def test_columns_of_a_source_uniform_in_rings(tmp_path):
    """The four strengths, 1 in all, are the shares of four of the twelve bins."""
    run, (fine, coarse) = column_run(tmp_path / 'run')
    absorbed = np.random.default_rng(6).integers(0, 64, (BATCHES, 3, 12, 12)) / 64
    run.tally(50, 'bd', {'absorption': ('db', absorbed[:, 0])}, mesh=1)
    run.tally(51, 'mbd', {'absorption': ('mdb', absorbed)}, mesh=1)
    volumes = volumes_file(tmp_path / 'v.npz')
    arrays, manifest = exported(run, 'msre', tmp_path / 'out', '--volumes', volumes, npz='tfm_columns.npz')
    check_all(arrays, manifest, 'C2_', COLUMN | MAIN, fine)
    check_all(arrays, manifest, 'C1_', COLUMN, coarse)
    check_tallied(arrays, manifest, 'C2_absorption', 'db', absorbed[:, 0])
    check_tallied(arrays, manifest, 'C2_absorption_mom', 'mdb', absorbed)
    check_tallied(arrays, manifest, 'nu_fission_global', '', fine('nu-fission', '')[1])
    share = [1 / 4, 0, 1 / 8, 0, 0, 0, 0, 1 / 2, 0, 0, 1 / 8, 0]
    np.testing.assert_allclose(arrays['C2_source_share'], share, rtol=1e-15)
    # the coarse bin 2 (inner rings, upper layers) holds the fine bins 7 and 10
    np.testing.assert_allclose(arrays['C1_source_share'], [1 / 4, 1 / 8, 5 / 8, 0], rtol=1e-15)
    np.testing.assert_allclose(arrays['C2_born_histories'], 500 * BATCHES * np.array(share), rtol=1e-15)
    np.testing.assert_allclose(arrays['C1_born_histories'], [500, 250, 1250, 0], rtol=1e-15)
    assert arrays['C2_source_bins'].tolist() == [1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0]
    assert arrays['C1_source_bins'].tolist() == [1, 1, 1, 0]
    for prefix, source in (('C2_', fine), ('C1_', coarse)):
        x = source('nu-fission', 'b')[1]
        mean, std = x.mean(axis=0), x.std(axis=0, ddof=1) / 2
        np.testing.assert_allclose(arrays[prefix + 'column_rel_error'],
                                   [s / m if m > 0 else -1 for m, s in zip(mean, std)], rtol=1e-12)
        assert manifest['axes'][prefix + 'source_share'] == ['born']
    assert arrays['C2_fueled_bins'].sum() == 10 and arrays['C1_mesh_dims'].tolist() == [2, 1, 2]
    assert manifest['kind'] == 'fixed-source-columns' and manifest['histories'] == 2000
    assert manifest['inputs_sha256'] == {
        'settings.xml': hashlib.sha256((tmp_path / 'run' / 'settings.xml').read_bytes()).hexdigest()}
    assert {'C2_column_sum', 'C1_column_sum', 'C2_nu_fission_moment_0'} <= set(manifest['sum_checks_max_rel'])


@pytest.mark.parametrize('rings, says', [
    ([ring_xml(0, 0, 1.0), ring_xml(1, 1, 1.0, wide=0.5)], 'more than one bin along z'),
    ([ring_xml(0, 0, 1.0, power=' 2.0')], 'not uniform along r'),
    ([ring_xml(0, 0, 1.0, r_type='uniform', power='')], 'not uniform along r'),
    ([ring_xml(0, 0, 1.0, origin='0.0 0.0 1.0')], 'another origin'),
    (['<source strength="1.0"><space type="point"><parameters>0 0 0</parameters></space></source>'],
     'not a cylindrical ring'),
    ([ring_xml(0, 0, 1.0).replace('"0.0 1.0"', '"0.0"')], 'not uniform along z'),
    (['<source strength="1.0"><space type="cylindrical"><r type="powerlaw" parameters="0 1 1"/></space></source>'], ''),
    ([], 'no source with a strength'),
    ([ring_xml(0, 0, 1.0), ring_xml(2, 0, 1.0), ring_xml(1, 2, 1.0)], 'production from a bin without source'),
    (['<source'], ''),
], ids=['two layers', 'power 2', 'uniform in r', 'origin', 'point', 'one edge',
       'incomplete', 'none', 'missing ring', 'broken xml'])
def test_sources_that_do_not_fit_are_refused(tmp_path, capsys, rings, says):
    run, _ = column_run(tmp_path / 'run')
    settings(tmp_path / 'run', rings)
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', volumes_file(tmp_path / 'v.npz'), says=says)


@pytest.mark.parametrize('value', [None, 0, 1])
def test_production_from_a_bin_without_source_names_the_option_that_was_not_set(tmp_path, capsys, value):
    """Without the option a neutron from an (n,xn) reaction counts as born there, so a right run ends here too."""
    run, _ = column_run(tmp_path / 'run')
    if value is not None:
        run.root_attrs['secondary_birth_inheritance'] = np.int8(value)
    settings(tmp_path / 'run', [ring_xml(0, 0, 1.0), ring_xml(2, 0, 1.0), ring_xml(1, 2, 1.0)])
    run.write()
    volumes = volumes_file(tmp_path / 'v.npz')
    assert TOOL.main(run.arguments('msre', tmp_path / 'out', '--volumes', volumes)) == 2
    err = capsys.readouterr().err
    assert 'production from a bin without source' in err and not (tmp_path / 'out').exists()
    assert ('did not set secondary_birth_inheritance' in err) is (value != 1)
    assert ('Repeat the run with the option' in err) is (value != 1)


def test_inputs_from_another_directory(tmp_path, capsys):
    run, _ = column_run(tmp_path / 'run')
    volumes = volumes_file(tmp_path / 'v.npz')
    (tmp_path / 'run' / 'settings.xml').rename(tmp_path / 'settings.xml')
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', volumes, says='no settings.xml')
    (tmp_path / 'tallies.xml').write_text('<tallies/>')
    arrays, manifest = exported(run, 'msre', tmp_path / 'out', '--volumes', volumes, '--inputs', tmp_path,
                                npz='tfm_columns.npz')
    assert arrays['C2_source_bins'].sum() == 4 and set(manifest['inputs_sha256']) == {'settings.xml', 'tallies.xml'}


def test_column_sums_are_checked(tmp_path, capsys):
    run, _ = column_run(tmp_path / 'run')
    number = next(k for k, t in run.tallies.items() if t['scores'] == ['nu-fission'] and len(t['results']) == 12)
    run.tallies[number]['results'][0] *= 0.999
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', volumes_file(tmp_path / 'v.npz'), says='C2_column_sum')


# --------------------------------------- model.xml beside separate input files

@pytest.mark.parametrize('name', ['geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', None],
                         ids=['geometry', 'materials', 'settings', 'tallies', 'all four'])
def test_model_xml_beside_a_separate_input_file_is_refused(tmp_path, capsys, name):
    """OpenMC would run model.xml, which may be newer than the results: neither form is taken."""
    run = small_run(tmp_path / 'run').write().model_files(together=True)
    names = [name] if name else ['geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml']
    for n in names:
        (run.folder / n).write_text(f'<{n[:-4]}/>')
    assert TOOL.main(run.arguments('triga', tmp_path / 'out')) == 2
    err = capsys.readouterr().err
    assert f'holds model.xml and also {", ".join(names)}. ' in err and '--inputs' in err
    assert not (tmp_path / 'out').exists()


def test_model_xml_beside_separate_files_is_refused_for_a_column_kernel(tmp_path, capsys):
    run, _ = column_run(tmp_path / 'run')
    run.model_files(together=True)
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', volumes_file(tmp_path / 'v.npz'),
            says='holds model.xml and also settings.xml')


def test_model_xml_with_files_that_are_no_model_is_accepted(tmp_path):
    run = small_run(tmp_path / 'run').write().model_files(together=True)
    (run.folder / 'plots.xml').write_text('<plots/>')
    _, manifest = exported(run, 'triga', tmp_path / 'out')
    assert set(manifest['inputs_sha256']) == {'model.xml'}


@pytest.mark.parametrize('together', [False, True], ids=['separate files', 'model.xml'])
def test_the_directory_of_inputs_is_the_one_that_must_be_of_one_form(tmp_path, capsys, together):
    """``--inputs`` with one form serves a run folder with both; with both forms it is refused, whatever the run folder
    holds."""
    run = small_run(tmp_path / 'run').write().model_files().model_files(together=True)
    clean = small_run(tmp_path / 'clean').write().model_files(together)
    _, manifest = exported(run, 'triga', tmp_path / 'out', '--inputs', clean.folder)
    assert set(manifest['inputs_sha256']) == ({'model.xml'} if together else {'geometry.xml', 'materials.xml'})
    refused(capsys, clean, 'triga', tmp_path / 'no', '--inputs', run.folder, says='holds model.xml and also')


# -------------------------------------------------- what the manifest states

def small_run(folder, mode='eigenvalue', bins=2, **more):
    run = Run(folder, mode, **more).box(1, bins, 1, 1)
    add_all(run, 1, MAIN | BORN, samples_of(*table(51, bins)), 1)
    return run


def test_histories_and_settings_of_the_run(tmp_path):
    run = small_run(tmp_path / 'run', generations_per_batch=5, seed=42)
    run.root_attrs['secondary_birth_inheritance'] = np.int8(1)
    _, manifest = exported(run, 'triga', tmp_path / 'out')
    meta = manifest['statepoint_metadata']
    assert manifest['histories'] == 500 * 4 * 5          # particles, active batches, generations per batch
    assert (meta['seed'], meta['n_particles'], meta['n_inactive'], meta['n_batches']) == (42, 500, 3, 7)
    assert meta['n_realizations'] == 4 and meta['generations_per_batch'] == 5
    assert meta['k_combined'] == [0.9925, 0.0015] and meta['openmc_version'] == [0, 16, 1]
    assert meta['secondary_birth_inheritance'] is True
    assert manifest['summary']['cells'] == 5 and manifest['summary']['materials'] == 3


@pytest.mark.parametrize('value, stated', [(None, None), (np.int8(0), False), (np.int8(1), True)])
def test_birth_inheritance_is_stated(tmp_path, value, stated):
    run = small_run(tmp_path / 'run')
    if value is not None:
        run.root_attrs['secondary_birth_inheritance'] = value
    _, manifest = exported(run, 'triga', tmp_path / 'out')
    assert manifest['statepoint_metadata']['secondary_birth_inheritance'] is stated


def test_generations_of_the_fission_probability(tmp_path):
    """From ``settings.xml``, or from ``model.xml``; null where the file or the entry is missing, never a default."""
    run = small_run(tmp_path / 'run', generations_per_batch=2).write()
    parts = '<materials><material id="0"/></materials><geometry><cell id="1"/></geometry>'
    run.settings.update(cells=[1], materials=[0], surfaces={})
    texts = ['<settings><batches>150</batches><generations_per_batch>2</generations_per_batch></settings>',
             '<settings><batches>150</batches><ifp_n_generation>5</ifp_n_generation></settings>']
    for i, (name, text, stated) in enumerate(((None, None, None), ('settings.xml', texts[0], None),
                                              ('settings.xml', texts[1], 5),
                                              ('model.xml', f'<model>{parts}{texts[1]}</model>', 5))):
        if name:
            (run.folder / name).write_text(text)
        _, manifest = exported(run, 'triga', tmp_path / f'out{i}')
        assert manifest['ifp_generations'] == stated, name
        if name:
            (run.folder / name).unlink()


def test_volumes_where_they_are_not_used_are_refused(tmp_path, capsys):
    volumes, out = volumes_file(tmp_path / 'v.npz'), tmp_path / 'out'
    refused(capsys, small_run(tmp_path / 'run'), 'triga', out, '--volumes', volumes, says='for the model msre')
    x = np.random.default_rng(8).integers(1, 64, (BATCHES, 3, 4, 4, 2)) / 64
    run, whole = Run(tmp_path / 'timed', 'fixed source').cylinder(2, COARSE), x.sum(axis=(2, 3))
    run.tally(1, 'bdj', {'nu-fission': ('dbj', x[:, 0])}, mesh=2, edges=EDGES_A)
    run.tally(2, 'bdm', {'nu-fission': ('mdb', x.sum(axis=-1))}, mesh=2)
    run.tally(3, 'j', {'nu-fission': ('j', whole[:, 0])}, edges=EDGES_A)
    run.tally(4, 'm', {'nu-fission': ('m', whole.sum(axis=-1))})
    run.tally(5, 'mj', {'nu-fission': ('mj', whole)}, edges=EDGES_A)
    settings(run.folder, [box_source()])
    refused(capsys, run, 'msre', out, '--mesh', 'C1', '--volumes', volumes, says='--volumes is not used')
    arrays, _ = exported(run, 'msre', out, '--mesh', 'C1', npz='tfm_time_kernel.npz')
    assert arrays['A_mean'].shape == (4, 4, 2)


def test_multigroup_runs_are_labeled(tmp_path):
    """The kind of the run says that the data were multigroup, for eigenvalue and fixed-source runs."""
    run = small_run(tmp_path / 'run', bins=1, **MULTIGROUP)
    arrays, manifest = exported(run, 'one-speed-box', tmp_path / 'out')
    assert manifest['kind'] == 'multigroup-eigenvalue' and 'B1_bt_nu_fission_mean' in arrays
    x = np.random.default_rng(8).integers(1, 64, (BATCHES, 3, 1, 1, 2)) / 64       # one bin, two time bins
    run, whole = Run(tmp_path / 'timed', 'fixed source', **MULTIGROUP).box(1, 1, 1, 1), x[:, :, 0, 0]
    run.tally(1, 'bdj', {'nu-fission': ('dbj', x[:, 0])}, mesh=1, edges=EDGES_A)
    run.tally(2, 'bdm', {'nu-fission': ('mdb', x.sum(axis=-1))}, mesh=1)
    run.tally(3, 'j', {'nu-fission': ('j', whole[:, 0])}, edges=EDGES_A)
    run.tally(4, 'm', {'nu-fission': ('m', whole.sum(axis=-1))})
    run.tally(5, 'mj', {'nu-fission': ('mj', whole)}, edges=EDGES_A)
    settings(run.folder, [box_source()])
    _, manifest = exported(run, 'one-speed-box', tmp_path / 'out2', '--mesh', 'B1', npz='tfm_time_kernel.npz')
    assert manifest['kind'] == 'multigroup-fixed-source'
    assert manifest['statepoint_metadata']['energy_mode'] == 'multi-group'


def test_build_is_recorded_and_not_required(tmp_path):
    """Without the options every value of the build is null; with them they are what the files hold."""
    run = small_run(tmp_path / 'run')
    _, manifest = exported(run, 'triga', tmp_path / 'out')
    assert manifest['openmc'] == {'version': None, 'commit': None, 'executable_sha256': None, 'library_sha256': None,
                                  'cross_sections_sha256': None}
    prefix = tmp_path / 'prefix'
    (prefix / 'bin').mkdir(parents=True)
    (prefix / 'lib').mkdir()
    exe, lib, data = prefix / 'bin' / 'openmc', prefix / 'lib' / 'libopenmc.so', tmp_path / 'cross_sections.xml'
    exe.write_text('#!/bin/sh\necho "OpenMC version 0.16.1-dev7"\necho "Commit hash: 0123abc"\n')
    exe.chmod(0o755)
    lib.write_bytes(b'library')
    data.write_bytes(b'<cross_sections/>')
    _, manifest = exported(run, 'triga', tmp_path / 'out2', '--openmc', exe, '--cross-sections', data)
    digest = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (exe, lib, data)}
    assert manifest['openmc'] == {'version': '0.16.1-dev7', 'commit': '0123abc', 'executable_sha256': digest[exe],
                                  'library_sha256': digest[lib], 'cross_sections_sha256': digest[data]}
    other = tmp_path / 'other.so'
    other.write_bytes(b'another library')
    _, manifest = exported(run, 'triga', tmp_path / 'out3', '--library', other)
    assert manifest['openmc']['library_sha256'] == hashlib.sha256(b'another library').hexdigest()
    assert manifest['openmc']['commit'] is None


def test_a_build_that_is_not_openmc_is_refused(tmp_path, capsys):
    run = small_run(tmp_path / 'run')
    refused(capsys, run, 'triga', tmp_path / 'out', '--openmc', tmp_path / 'none')
    other = tmp_path / 'other'
    other.write_text('#!/bin/sh\necho "another program"\n')
    other.chmod(0o755)
    refused(capsys, run, 'triga', tmp_path / 'out', '--openmc', other, says='OpenMC version')
    refused(capsys, run, 'triga', tmp_path / 'out', '--cross-sections', tmp_path / 'none.xml')


def test_an_executable_that_does_not_answer_is_given_up(tmp_path, capsys, monkeypatch):
    run, slow = small_run(tmp_path / 'run'), tmp_path / 'slow'
    slow.write_text('#!/bin/sh\nexec sleep 3\n')
    slow.chmod(0o755)
    monkeypatch.setattr(TOOL, 'VERSION_TIMEOUT_S', 0.2)
    refused(capsys, run, 'triga', tmp_path / 'out', '--openmc', slow, says='gave no version within 0.2 s')


def test_manifest_names_files_by_content_and_holds_no_path(tmp_path):
    folder, out = tmp_path / 'run', tmp_path / 'out'
    run = small_run(folder)
    folder.mkdir()
    contents = {'settings.xml': '<settings/>', 'tallies.xml': '<tallies/>', 'source.h5': 'sites'}
    for name, text in {**contents, 'notes.txt': 'notes'}.items():
        (folder / name).write_text(text)
    _, manifest = exported(run, 'triga', out)
    text = (out / 'manifest.json').read_text()
    assert str(tmp_path) not in text and str(Path.home()) not in text and str(SCRIPT.parent) not in text
    assert manifest['inputs_sha256'] == {n: hashlib.sha256(x.encode()).hexdigest() for n, x in contents.items()}
    for key, path in (('statepoint', folder / 'statepoint.7.h5'), ('summary', folder / 'summary.h5'),
                      ('exporter', SCRIPT)):
        assert manifest[key]['file'] == path.name
        assert manifest[key]['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    npz = hashlib.sha256((out / 'tfm_matrices.npz').read_bytes()).hexdigest()
    assert manifest['artifacts_sha256'] == {'tfm_matrices.npz': npz}
    assert manifest['convention'] == 'exp(+i omega t)' and 'G = M diag(1/s)' in manifest['normalization_basis']


def test_unknown_tallies_are_listed_and_left_out(tmp_path):
    """A score, a filter, or an estimator that the program does not know; the known tallies are exported."""
    run = small_run(tmp_path / 'run')
    run.filters['energy'] = {'number': 900, 'type': 'energy', 'n': 1, 'bins': np.array([0.0, 2e7])}
    x = np.ones(BATCHES)
    run.tally(60, '', {'flux': ('', x)})
    run.tally(61, 'bd', {'absorption': ('db', np.ones((BATCHES, 2, 2)))}, mesh=1, estimator='analog')
    run.tally(62, '', {'nu-fission': ('', x)})
    run.tallies[62]['filters'] = [900]
    run.tally(63, '', {'nu-fission': ('', x), 'flux': ('', x)})
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    assert manifest['tallies_not_exported'] == [
        {'id': 60, 'scores': ['flux']}, {'id': 61, 'scores': ['absorption']}, {'id': 62, 'scores': ['nu-fission']},
        {'id': 63, 'scores': ['nu-fission', 'flux']}]
    assert 'nu_fission_mom_mean' in arrays and not [k for k in arrays if k.startswith(('absorption', 'nu_fission_gl'))]


def test_filters_of_other_tallies_do_no_harm(tmp_path):
    """One delayed family by itself, two moments, and time bins, in tallies that are not exported: the run stays an
    eigenvalue run, or a run of columns."""
    def add_others(run):
        run.filters['family 3'] = {'number': 801, 'type': 'delayedgroup', 'n': 1, 'bins': np.array([3])}
        run.filters['two moments'] = {'number': 802, 'type': 'lifetimemoment', 'n': 2, 'bins': None}
        run.filters['time'] = {'number': 803, 'type': 'time', 'n': 1, 'bins': np.array([0.0, 1.0])}
        for i in (801, 802, 803):
            run.tally(i, '', {'flux': ('', np.ones(BATCHES))})
            run.tallies[i].update(filters=[i], results=np.ones((2 if i == 802 else 1, 1, 2)))
        return run
    _, manifest = exported(add_others(small_run(tmp_path / 'run')), 'triga', tmp_path / 'out')
    assert manifest['kind'] == 'eigenvalue' and [t['id'] for t in manifest['tallies_not_exported']] == [801, 802, 803]
    run, _ = column_run(tmp_path / 'columns')
    _, manifest = exported(add_others(run), 'msre', tmp_path / 'out2', '--volumes', volumes_file(tmp_path / 'v.npz'),
                           npz='tfm_columns.npz')
    assert manifest['kind'] == 'fixed-source-columns' and len(manifest['tallies_not_exported']) == 3


# ----------------------------------------------------------------- refusals

def dataset(path, value):
    """A change of the statepoint: the dataset at ``path`` gets another value."""
    def change(f):
        del f[path]
        f[path] = value
    return change


def tally_path(run, scores, axes, what):
    """Path of a member of the tally with these scores and filters (axis letters)."""
    kinds = {u['number']: k[0] for k, u in run.filters.items()}
    for k, t in run.tallies.items():
        if t['scores'] == scores and sorted(kinds[i] for i in t['filters']) == sorted(axes):
            return f'tallies/tally {k}/{what}'
    raise AssertionError((scores, axes))


def filter_path(run, letter, what):
    return next(f'tallies/filters/filter {u["number"]}/{what}' for k, u in run.filters.items() if k[0] == letter)


def test_damaged_statepoints_are_refused(tmp_path, capsys):
    folder, out = tmp_path / 'run', tmp_path / 'out'
    total = ['nu-fission', 'prompt-nu-fission']

    def case(change, says=''):
        run = small_run(folder)
        run.change = [change(run)]
        refused(capsys, run, 'triga', out, says=says)

    case(lambda r: lambda f: f.attrs.__setitem__('filetype', np.bytes_('summary')), 'not an OpenMC statepoint')
    case(lambda r: lambda f: f.__delitem__('tallies'), 'no tallies')
    case(lambda r: lambda f: f.__delitem__('seed'))
    case(lambda r: lambda f: f.__delitem__('k_combined'))
    case(lambda r: dataset('run_mode', np.bytes_('plot')), 'run mode')
    case(lambda r: dataset('n_realizations', 1), 'fewer than two')
    case(lambda r: dataset(tally_path(r, total, 'mdb', 'n_realizations'), 1), 'fewer than two')
    case(lambda r: dataset(tally_path(r, total, 'mdb', 'nuclides'), np.array([b'U235'])), 'split by nuclide')
    case(lambda r: dataset('k_combined', np.array([np.nan, 0.1])), 'not finite')
    # families counted from 0, and fewer moments than the three that the matrices need
    case(lambda r: dataset(filter_path(r, 'f', 'bins'), np.array([0, 1])), 'bins [0, 1] are not 1, 2')
    case(lambda r: dataset(filter_path(r, 't', 'bins'), np.array([1, 2, 3])), 'are not 0, 1')
    case(lambda r: dataset(filter_path(r, 'm', 'n_bins'), 2), 'moments')
    case(lambda r: dataset(filter_path(r, 'd', 'n_bins'), 3), 'bins differ from its mesh')
    case(lambda r: dataset('tallies/meshes/mesh 1/type', np.bytes_('cylindrical')), 'mesh 1 is cylindrical')
    case(lambda r: dataset('tallies/meshes/mesh 1/dimension', np.array([2, 1])), 'not three-dimensional')

    def not_a_number(run):
        path = tally_path(run, total, 'mdb', 'results')

        def change(f):
            f[path][0, 0, 0] = np.nan
        return change
    case(not_a_number, 'tally 1 holds')              # the message names the tally


def test_sums_that_must_agree_are_checked(tmp_path, capsys):
    """One part in a thousand in one entry of the tally by birth type is seen, in every kind of tally. The sums over the
    bins of a mesh may be smaller than the tally without that mesh; there the whole is made too small."""
    prompt, delayed = table(61, 3)
    source = samples_of(prompt, delayed)
    wanted = MAIN | BORN | BORN_MOMENTS | BORN_ROWS | {k: ROWS[k] for k in ('nu_fission_rowmom',
                                                                            'prompt_nu_fission_rowmom')}
    names = {'tdb': 'bt_nu_fission', 'tdbf': 'bt_delayed_nu_fission', 'tmdb': 'bt_nu_fission_mom', '': 'no_mesh',
             'tmdbf': 'bt_delayed_nu_fission_mom', 'tmd': 'bt_nu_fission_rowmom', 'md': 'bt_nu_fission_against_row'}
    for axes, name in names.items():
        run = Run(tmp_path / 'run').box(1, 3, 1, 1)
        add_all(run, 1, wanted if axes != 'md' else {k: v for k, v in wanted.items() if k not in BORN_ROWS}, source, 1)
        run.tally(40, '', {'nu-fission': source('nu-fission', '')})
        kinds = {u['number']: k[0] for k, u in run.filters.items()}
        tally = next(t for t in run.tallies.values() if sorted(kinds[i] for i in t['filters']) == sorted(axes))
        assert tally['results'][0, 0, 0] > 0             # moment 0 where the tally has moments
        tally['results'][0, 0, 0] *= 0.999 if axes in ('', 'md') else 1.001
        refused(capsys, run, 'triga', tmp_path / 'out', says=name)


def test_matrices_with_and_without_moments_are_compared(tmp_path, capsys):
    source = samples_of(*table(63, 2))
    run = Run(tmp_path / 'run').box(1, 2, 1, 1)
    run.tally(1, 'bdm', {'nu-fission': source('nu-fission', 'mdb')}, mesh=1)
    run.tally(2, 'bd', {'nu-fission': source('nu-fission', 'db')}, mesh=1)
    run.tallies[2]['results'][0] *= 1.001
    refused(capsys, run, 'triga', tmp_path / 'out', says="{'nu_fission': ")


def test_every_moment_is_checked(tmp_path, capsys):
    """An error in moment 1 or 2 of the tally by birth type alone; moment is the fastest axis of the tally."""
    source = samples_of(*table(62, 2))
    for moment in (1, 2):
        run = Run(tmp_path / 'run').box(1, 2, 1, 1)
        run.tally(1, 'bdm', {'nu-fission': source('nu-fission', 'mdb')}, mesh=1)
        run.tally(2, 'tbdm', {'nu-fission': source('nu-fission', 'tmdb')}, mesh=1)
        run.tallies[2]['results'][moment] *= 1.001
        refused(capsys, run, 'triga', tmp_path / 'out', says='bt_nu_fission_mom')


def test_tallies_that_do_not_fit_together_are_refused(tmp_path, capsys):
    folder, out = tmp_path / 'run', tmp_path / 'out'
    x = np.ones((BATCHES, 2, 2))
    run = small_run(folder).box(2, 1, 2, 1).tally(50, 'bd', {'nu-fission': ('db', x)}, mesh=1, born_mesh=2)
    refused(capsys, run, 'triga', out, says='the birth mesh and the fission mesh differ')
    run = small_run(folder).tally(50, 'bd', {'nu-fission': ('db', x)}, mesh=1)
    run.tally(51, 'db', {'nu-fission': ('db', x)}, mesh=1)
    refused(capsys, run, 'triga', out, says='a second tally of nu_fission')
    run = small_run(folder)
    run.filters['more'] = {'number': 901, 'type': 'delayedgroup', 'n': 3, 'bins': np.array([1, 2, 3])}
    run.tally(50, '', {'decay-rate': ('', np.ones(BATCHES))})
    run.tallies[50].update(filters=[901], results=np.ones((3, 1, 2)))
    refused(capsys, run, 'triga', out, says='delayed families')
    run = Run(folder).box(6, 2, 1, 1)
    add_all(run, 1, MAIN, samples_of(*table(1, 2)), 6)
    refused(capsys, run, 'triga', out, says='mesh 6 is not a mesh of the model triga')
    refused(capsys, Run(folder).tally(1, '', {'flux': ('', np.ones(BATCHES))}), 'triga', out,
            says='no tally that this program knows')
    run = Run(folder).tally(1, 'f', {'delayed-nu-fission': ('f', np.ones((BATCHES, 2))),
                                     'decay-rate': ('f', np.ones((BATCHES, 2)) * [1.0, 0.0])})
    refused(capsys, run, 'triga', out, says='no production or no decay rate')
    refused(capsys, small_run(folder), 'triga', out, '--mesh', 'A', says='--mesh is for')
    refused(capsys, small_run(folder, 'fixed source'), 'triga', out, says='neither time bins nor')


@pytest.mark.parametrize('name, attribute', [('statepoint.7.h5', 'openmc_version'), ('statepoint.7.h5', 'version'),
                                             ('summary.h5', 'openmc_version')])
def test_a_version_that_is_one_number_is_refused(tmp_path, capsys, name, attribute):
    run = small_run(tmp_path / 'run').write()
    with pytest.importorskip('h5py').File(run.folder / name, 'a') as f:
        f.attrs[attribute] = np.int32(16)
    refused(capsys, run, 'triga', tmp_path / 'out', write=False)


def flight_time_run(folder, meshes, **more):
    """One small tally, the inverse velocity per bin, on meshes of full size. ``meshes``: number -> bins, corners."""
    run, samples = Run(folder, **more), {}
    for k, (dims, low, high) in meshes.items():
        run.box(k, *dims)
        run.meshes[k].update(lower_left=np.array(low, dtype=float), upper_right=np.array(high, dtype=float))
        samples[k] = np.random.default_rng(k).integers(1, 64, (BATCHES, math.prod(dims))) / 64
        run.tally(k, 'd', {'inverse-velocity': ('d', samples[k])}, mesh=k, estimator='tracklength')
    return run, samples


CORE = (-26, -26, -40), (26, 26, 20)
A, R1 = ((8, 8, 4), (-90, -90, -40), (90, 90, 40)), ((10, 10, 10), *CORE)
A_PRIME, R2, R3 = ((12, 12, 6), (-27, -27, -40), (27, 27, 20)), ((14, 14, 14), *CORE), ((20, 20, 20), *CORE)


@pytest.mark.parametrize('meshes, names', [
    ({1: A, 2: R1, 3: R2}, {1: ('A', ''), 2: ('R1', 'r1_'), 3: ('R2', 'r2_')}),
    ({1: A_PRIME, 2: R1, 3: R3}, {1: ('Ap', 'ap_'), 2: ('R1', 'r1_'), 3: ('R3', 'r3_')}),
    ({7: R2, 1: R1}, {7: ('R2', 'r2_'), 1: ('R1', 'r1_')}),
], ids=['main run', 'run with other meshes', 'other numbers'])
def test_meshes_are_named_by_bins_and_extent(tmp_path, capsys, meshes, names):
    """The runs of the reactor used the numbers 1 to 3 for different meshes; what a mesh is decides its name."""
    run, samples = flight_time_run(tmp_path / 'run', meshes)
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    for k, (key, prefix) in names.items():
        check_tallied(arrays, manifest, prefix + 'inverse_velocity', 'd', samples[k])
        assert arrays[prefix + 'mesh_dims'].tolist() == list(meshes[k][0])
        assert manifest['meshes'][key]['id'] == k and manifest['meshes'][key]['as_defined'] is True
    assert set(manifest['meshes']) == {key for key, _ in names.values()}
    assert manifest['model_check']['meshes_as_in_the_paper'] is True and 'note:' not in capsys.readouterr().err


@pytest.mark.parametrize('mesh', [(A_PRIME[0], *A[1:]), (R1[0], CORE[0], (26, 26, 20.00001)),
                                  (R1[0], (-26, -26, -39), CORE[1])], ids=['bins of another', 'top', 'bottom'])
def test_a_mesh_that_is_not_defined_is_named_by_number_and_noted(tmp_path, capsys, mesh):
    run, samples = flight_time_run(tmp_path / 'run', {1: mesh})
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    check_tallied(arrays, manifest, 'inverse_velocity', 'd', samples[1])
    assert list(manifest['meshes']) == ['A'] and manifest['meshes']['A']['as_defined'] is False
    assert manifest['model_check']['meshes_as_in_the_paper'] is False
    assert 'note: A: not the bins and extent' in capsys.readouterr().err


def test_two_meshes_with_one_name_are_refused(tmp_path, capsys):
    """Mesh 1 is R1 by its bins and extent, mesh 2 is no defined mesh and would be R1 by its number."""
    run, _ = flight_time_run(tmp_path / 'run', {1: R1, 2: ((3, 1, 1), *CORE)})
    x = np.ones((BATCHES, 3, 3))
    run.tallies[2] = Run(tmp_path).box(2, 3, 1, 1).tally(2, 'bd', {'nu-fission': ('db', x)}, mesh=2).tallies[2]
    run.tallies[2]['filters'] = [run.filter('b', 3, 2), run.filter('d', 3, 2)]
    refused(capsys, run, 'triga', tmp_path / 'out', says='are both the mesh R1')


# Edges in cm of the two meshes of the vessel. Radii: rings of 7 cm out to 63, the graphite out to 70.485, the can out
# to 71.12, the annulus out to 73.66. Heights: 25 cm below the core in 4 layers, the core (170.027) in 20, and 24.973
# above it in 4. The coarse mesh joins two rings or layers, but keeps the can and the annulus apart.
FULL_SIZE = {
    'C1': {'r': [0, 14, 28, 42, 56, 70.485, 71.12, 73.66],
           'z': [-25, -12.5, *(17.0027 * i for i in range(11)), 182.5135, 195]},
    'C2': {'r': [0, 7, 14, 21, 28, 35, 42, 49, 56, 63, 70.485, 71.12, 73.66],
           'z': [-25, -18.75, -12.5, -6.25, *(8.50135 * i for i in range(21)), 176.27025, 182.5135, 188.75675, 195]}}


def vessel_run(folder, edges=FULL_SIZE, origin=(0.0, 0.0, 0.0), volumes=None):
    """Inverse velocity per bin on two cylindrical meshes, C1 with number 1 and C2 with number 2, and their volumes."""
    rng = np.random.default_rng(17)
    run, samples, given = Run(folder), {}, {}
    for k, (key, e) in enumerate(edges.items(), start=1):
        run.cylinder(k, e, origin)
        full = [math.pi * (r1 ** 2 - r0 ** 2) * (z1 - z0) for z0, z1 in zip(e['z'], e['z'][1:])
                for r0, r1 in zip(e['r'], e['r'][1:])]
        given |= {f'{key}_bin_volume_cm3': full, f'{key}_salt_volume_cm3': np.array(full) / 4}
        samples[key] = rng.integers(1, 64, (BATCHES, len(full))) / 64
        run.tally(k, 'd', {'inverse-velocity': ('d', samples[key])}, mesh=k)
    np.savez(volumes, **given)
    return run, samples


def test_cylindrical_meshes_of_full_size_with_exchanged_numbers(tmp_path, capsys):
    run, samples = vessel_run(tmp_path / 'run', volumes=tmp_path / 'v.npz')
    arrays, manifest = exported(run, 'msre', tmp_path / 'out', '--volumes', tmp_path / 'v.npz')
    assert 'note:' not in capsys.readouterr().err and manifest['model_check']['meshes_as_in_the_paper'] is True
    for key in FULL_SIZE:
        check_tallied(arrays, manifest, key + '_inverse_velocity', 'd', samples[key])
        assert manifest['meshes'][key]['as_defined'] is True
    assert manifest['meshes']['C2']['id'] == 2 and arrays['C2_mesh_dims'].tolist() == [12, 1, 28]


def test_a_run_of_another_model_is_refused(tmp_path, capsys):
    """The number of a mesh gives its name, so a run exported as another model would get wrong names. The energy mode
    tells the reactors from the one-speed media, the number of bins tells the box from the slab."""
    def run_of(meshes, **more):
        run = Run(tmp_path / 'run', **more)
        for k, dims in meshes.items():
            run.box(k, *dims)
            add_all(run, 10 * k, MAIN, samples_of(*table(k, math.prod(dims))), k)
        return run
    slab, box, reactor = {1: (20, 1, 1), 2: (50, 1, 1)}, {1: (1, 1, 1), 2: (4, 1, 1)}, {1: (8, 2, 1), 2: (2, 2, 2)}
    out = tmp_path / 'out'
    refused(capsys, run_of(reactor, **MULTIGROUP), 'triga', out, says='the run is multi-group')
    refused(capsys, run_of(slab), 'one-speed-slab', out, says='the run is continuous-energy')
    refused(capsys, run_of(box), 'one-speed-box', out, says='the run is continuous-energy')
    volumes = volumes_file(tmp_path / 'v.npz')
    refused(capsys, run_of(reactor), 'msre', out, '--volumes', volumes, says='are cylindrical')
    cylinders, _ = cylinder_run(tmp_path / 'run', **MULTIGROUP)
    refused(capsys, cylinders, 'msre', out, '--volumes', volumes, says='the run is multi-group')
    for one in (1, 2):                   # each mesh by itself
        refused(capsys, run_of({one: slab[one]}, **MULTIGROUP), 'one-speed-box', out, says='bins')
        refused(capsys, run_of({one: box[one]}, **MULTIGROUP), 'one-speed-slab', out, says='bins')
    refused(capsys, run_of({1: (2, 2, 1)}, **MULTIGROUP), 'one-speed-box', out, says='bins')


@pytest.mark.parametrize('together', [False, True], ids=['two files', 'model.xml'])
@pytest.mark.parametrize('change, says', [
    ({'cells': range(11, 17)}, 'cells'), ({'cells': range(12, 17)}, 'cells'), ({'materials': range(1, 4)}, 'materials'),
    ({'surfaces': {1: [4.0]}}, 'surfaces'), ({'surfaces': {1: [4.0], 3: [0.1, -2.5, 0.3]}}, 'surfaces'),
    ({'surfaces': {1: [4.0], 2: [0.1, -2.5, 0.3001]}}, 'surface 2'), ({'surfaces': {1: [4.0], 2: [0.1, -2.5]}},
                                                                      'surface 2'),
], ids=['one more cell', 'other cells', 'other materials', 'one surface less', 'other surface', 'moved surface',
        'surface of another type'])
def test_summary_that_does_not_fit_the_inputs_is_refused(tmp_path, capsys, together, change, says):
    """The numbers of the cells, surfaces, and materials, not only how many, and the surface coefficients."""
    run = small_run(tmp_path / 'run').write().model_files(together)
    _, manifest = exported(run, 'triga', tmp_path / 'good')
    assert set(manifest['inputs_sha256']) == ({'model.xml'} if together else {'geometry.xml', 'materials.xml'})
    assert manifest['summary']['compared_with_the_input_files'] == ['cells', 'surfaces', 'materials']
    run.settings.update(change)
    refused(capsys, run, 'triga', tmp_path / 'out', says=says)


def test_the_hashes_of_geometry_and_materials_do_not_depend_on_the_files(tmp_path):
    """Separate files and a model.xml with the seed give the same two sha256; a moved surface changes that of the
    geometry and another density that of the materials."""
    def parts(name, together=False, edit=None, **change):
        run = small_run(tmp_path / name).write()
        run.settings.update(change)
        run.write().model_files(together)
        path = run.folder / ('model.xml' if together else 'materials.xml')
        text = path.read_text()
        if edit:
            text = text.replace('<material id="0"/>', f'<material id="0"><density value="{edit}"/></material>')
        if together:            # indented, with a declaration and the seed, as OpenMC writes it
            seed = f'<settings><seed>{run.settings["seed"]}</seed></settings></model>'
            text = '<?xml version="1.0"?>\n' + text.replace('</model>', seed).replace('><', '>\n  <')
        path.write_text(text)
        return exported(run, 'triga', tmp_path / f'out-{name}')[1]['model_parts_sha256']

    apart = parts('apart')
    assert set(apart) == {'geometry', 'materials'}
    assert parts('together', True) == apart and parts('seed', True, seed=8) == apart
    moved = parts('moved', True, surfaces={1: [4.0], 2: [0.1, -2.5, 0.3001]})
    assert moved['geometry'] != apart['geometry'] and moved['materials'] == apart['materials']
    dense = parts('dense', edit=2.5)
    assert dense['materials'] != apart['materials'] and dense['geometry'] == apart['geometry']
    assert parts('denser', edit=2.6)['materials'] != dense['materials']


def test_what_was_compared_with_the_summary_is_stated(tmp_path):
    run = small_run(tmp_path / 'run').write()
    _, manifest = exported(run, 'triga', tmp_path / 'none')
    assert manifest['summary']['compared_with_the_input_files'] == []
    run.model_files()
    (run.folder / 'geometry.xml').unlink()
    _, manifest = exported(run, 'triga', tmp_path / 'materials')
    assert manifest['summary']['compared_with_the_input_files'] == ['materials']


def test_summary_written_after_the_statepoint_is_refused(tmp_path, capsys):
    run = small_run(tmp_path / 'run', written='2024-05-01 12:00:01')
    refused(capsys, run, 'triga', tmp_path / 'out', says='younger')
    run.settings['written'] = '2024-05-01 12:00:00'
    exported(run, 'triga', tmp_path / 'out')


def test_summary_of_another_openmc_or_a_broken_file_is_refused(tmp_path, capsys):
    folder, out = tmp_path / 'run', tmp_path / 'out'
    run = small_run(folder).write()
    h5py = pytest.importorskip('h5py')
    with h5py.File(folder / 'summary.h5', 'a') as f:
        f.attrs['openmc_version'] = np.array([0, 15, 3], dtype=np.int32)
    refused(capsys, run, 'triga', out, says='summary of OpenMC [0, 15, 3]', write=False)
    with h5py.File(folder / 'summary.h5', 'a') as f:
        f.attrs['filetype'] = np.bytes_('statepoint')
    refused(capsys, run, 'triga', out, says='not an OpenMC summary', write=False)
    for name in ('summary.h5', 'statepoint.7.h5'):
        run.write()
        (folder / name).write_bytes(b'not HDF5')
        refused(capsys, run, 'triga', out, write=False)
        (folder / name).unlink()
        refused(capsys, run, 'triga', out, write=False)


@pytest.mark.parametrize('name', ['tfm_matrices.npz', 'manifest.json'])
def test_nothing_is_overwritten(tmp_path, capsys, name):
    """An earlier file of either name stops the export; other files in the directory stay and do no harm."""
    run, out = small_run(tmp_path / 'run').write(), tmp_path / 'out'
    out.mkdir()
    (out / name).write_text('earlier')
    assert TOOL.main(run.arguments('triga', out)) == 2
    assert 'nothing is overwritten' in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == [name] and (out / name).read_text() == 'earlier'
    (out / name).rename(out / 'notes.txt')
    assert TOOL.main(run.arguments('triga', out)) == 0
    assert capsys.readouterr().out.strip() == str(out / 'manifest.json')
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'notes.txt', 'tfm_matrices.npz']


def test_a_failure_while_writing_leaves_nothing(tmp_path, capsys, monkeypatch):
    run, save = small_run(tmp_path / 'run'), np.savez_compressed

    def one_value_off(path, **arrays):
        save(path, **{**arrays, 'nu_fission_mom_mean': arrays['nu_fission_mom_mean'] + 1})
    with monkeypatch.context() as m:
        m.setattr(np, 'savez_compressed', one_value_off)
        refused(capsys, run, 'triga', tmp_path / 'out', says='reads back differently')
    with monkeypatch.context() as m:
        m.setattr(TOOL, 'UNITS', {'x': math.nan})        # no JSON number: the manifest cannot be written
        refused(capsys, run, 'triga', tmp_path / 'out')


@pytest.mark.parametrize('before', [False, True], ids=['new directory', 'directory with a file'])
@pytest.mark.parametrize('step', ['save', 1, 2], ids=['save', 'first move', 'second move'])
def test_a_full_disk_leaves_nothing(tmp_path, capsys, monkeypatch, step, before):
    """The system refuses to save the arrays, or the first or second move of a result to its place in the output
    directory: no file of the export and no new directory stays, and the same command works afterwards."""
    run, out = small_run(tmp_path / 'run').write(), tmp_path / 'new' / 'out'
    if before:
        out.mkdir(parents=True)
        (out / 'notes.txt').write_text('mine')

    def cut_short(path, **arrays):
        Path(path).write_bytes(b'PK')
        raise OSError(28, 'No space left on device')

    moves = []

    def refusing(call):
        def wrapped(source, target, *args, **kwargs):
            if out in (Path(target), Path(target).parent):
                moves.append(Path(target).name)
                if len(moves) == step:
                    raise OSError(28, 'No space left on device')
            return call(source, target, *args, **kwargs)
        return wrapped
    with monkeypatch.context() as m:
        if step == 'save':
            m.setattr(np, 'savez_compressed', cut_short)
        else:
            m.setattr(os, 'replace', refusing(os.replace))
            m.setattr(os, 'rename', refusing(os.rename))
        status = TOOL.main(run.arguments('triga', out))
    if step == 2 and len(moves) == 1:           # both files came with one move, which cannot fail halfway
        assert status == 0 and (out / 'manifest.json').is_file() and (out / 'tfm_matrices.npz').is_file()
        return
    assert status == 2
    if step == 2:                               # the manifest marks a complete export, so it comes last
        assert moves[:2] == ['tfm_matrices.npz', 'manifest.json']
    assert 'No space left' in capsys.readouterr().err
    # with no directory before, the one above it was new too and is gone
    assert sorted(p.name for p in tmp_path.iterdir()) == (['new', 'run'] if before else ['run'])
    if before:
        assert [p.name for p in out.iterdir()] == ['notes.txt'] and [p.name for p in out.parent.iterdir()] == ['out']
    assert TOOL.main(run.arguments('triga', out)) == 0
    assert [p.name for p in out.parent.iterdir()] == ['out']


@pytest.mark.parametrize('name', ['tfm_matrices.npz', 'manifest.json'])
def test_a_file_that_appears_during_the_export_stays(tmp_path, capsys, monkeypatch, name):
    """Another export into the same directory finishes first: its file is kept, ours are not left."""
    run, out, save = small_run(tmp_path / 'run').write(), tmp_path / 'out', np.savez_compressed
    out.mkdir()

    def late(path, **arrays):
        save(path, **arrays)
        (out / name).write_text('of the other')
    monkeypatch.setattr(np, 'savez_compressed', late)
    assert TOOL.main(run.arguments('triga', out)) == 2
    assert 'nothing is overwritten' in capsys.readouterr().err
    assert [p.name for p in out.iterdir()] == [name] and (out / name).read_text() == 'of the other'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['out', 'run']


# ------------------------------------------------------------- the output directory

BOTH = ['manifest.json', 'tfm_matrices.npz']


def names(folder):
    return sorted(p.name for p in folder.iterdir())


def identity(folder):
    s = folder.stat()
    return s.st_dev, s.st_ino, stat.S_IMODE(s.st_mode)


def private_directory(path):
    path.mkdir()
    path.chmod(0o700)
    return path


def failing_save(monkeypatch, before=lambda: None):
    """The arrays are cut off in the middle of being saved, after ``before`` has run."""
    def cut_short(path, **arrays):
        Path(path).write_bytes(b'PK half a file')
        before()
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(np, 'savez_compressed', cut_short)


def test_an_empty_output_directory_is_kept(tmp_path):
    run, out = small_run(tmp_path / 'run'), private_directory(tmp_path / 'out')
    before = identity(out)
    exported(run, 'triga', out)
    assert identity(out) == before and names(tmp_path) == ['out', 'run']


def test_a_link_to_an_empty_output_directory_stays_a_link(tmp_path):
    run, target, out = small_run(tmp_path / 'run'), private_directory(tmp_path / 'target'), tmp_path / 'out'
    out.symlink_to(target, target_is_directory=True)
    before = identity(target)
    exported(run, 'triga', out)
    assert out.is_symlink() and os.readlink(out) == str(target)
    assert identity(target) == before and names(target) == BOTH
    assert names(tmp_path) == ['out', 'run', 'target']


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='needs a user bound by directory modes')
@pytest.mark.parametrize('others', [[], ['notes.txt']], ids=['empty', 'with another file'])
def test_an_output_directory_in_a_read_only_parent(tmp_path, others):
    run = small_run(tmp_path / 'run').write()
    parent = tmp_path / 'parent'
    out = parent / 'out'
    out.mkdir(parents=True)
    for name in others:
        (out / name).write_text('mine')
    before, mode = identity(out), stat.S_IMODE(parent.stat().st_mode)
    parent.chmod(0o500)
    try:
        status = TOOL.main(run.arguments('triga', out))
        left, beside = names(out), names(parent)
    finally:
        parent.chmod(mode)
    assert status == 0
    assert left == sorted(BOTH + others) and beside == ['out'] and identity(out) == before
    assert all((out / name).read_text() == 'mine' for name in others)


@pytest.mark.parametrize('name', BOTH)
def test_a_dangling_link_with_the_name_of_a_result_stays(tmp_path, capsys, name):
    run, out = small_run(tmp_path / 'run').write(), tmp_path / 'out'
    out.mkdir()
    (out / name).symlink_to(tmp_path / 'nowhere')
    assert TOOL.main(run.arguments('triga', out)) == 2
    assert 'nothing is overwritten' in capsys.readouterr().err
    assert names(out) == [name] and (out / name).is_symlink() and os.readlink(out / name) == str(tmp_path / 'nowhere')
    assert names(tmp_path) == ['out', 'run']


def test_a_dangling_output_link_is_refused(tmp_path, capsys):
    run, out = small_run(tmp_path / 'run').write(), tmp_path / 'out'
    out.symlink_to(tmp_path / 'nowhere', target_is_directory=True)
    assert TOOL.main(run.arguments('triga', out)) == 2
    assert capsys.readouterr().err.startswith('tfm_openmc: ')
    assert out.is_symlink() and os.readlink(out) == str(tmp_path / 'nowhere')
    assert names(tmp_path) == ['out', 'run']


def test_a_failure_keeps_an_empty_output_directory(tmp_path, capsys, monkeypatch):
    run, out = small_run(tmp_path / 'run').write(), private_directory(tmp_path / 'out')
    before = identity(out)
    failing_save(monkeypatch)
    assert TOOL.main(run.arguments('triga', out)) == 2
    assert 'No space left' in capsys.readouterr().err
    assert identity(out) == before and names(out) == [] and names(tmp_path) == ['out', 'run']


def test_a_directory_that_appears_during_a_failed_export_stays(tmp_path, capsys, monkeypatch):
    """The output directory was new at the start; one that someone else makes meanwhile is not ours to remove."""
    run, out = small_run(tmp_path / 'run').write(), tmp_path / 'out'
    failing_save(monkeypatch, before=out.mkdir)
    assert TOOL.main(run.arguments('triga', out)) == 2
    assert 'No space left' in capsys.readouterr().err
    assert out.is_dir() and names(out) == [] and names(tmp_path) == ['out', 'run']


@pytest.mark.parametrize('fails', [False, True], ids=['moved', 'move fails'])
def test_a_new_output_directory_is_made_in_one_step(tmp_path, capsys, monkeypatch, fails):
    run, out = small_run(tmp_path / 'run').write(), tmp_path / 'new' / 'out'
    moves = []

    def watching(call):
        def wrapped(source, target, *args, **kwargs):
            moves.append(Path(target))
            assert not out.exists() and names(Path(source)) == BOTH     # complete before it has its name
            if fails:
                raise OSError(28, 'No space left on device')
            return call(source, target, *args, **kwargs)
        return wrapped
    with monkeypatch.context() as m:
        m.setattr(os, 'rename', watching(os.rename))
        m.setattr(os, 'replace', watching(os.replace))
        status = TOOL.main(run.arguments('triga', out))
    assert moves == [out]
    if fails:
        assert status == 2 and 'No space left' in capsys.readouterr().err and names(tmp_path) == ['run']
    else:
        assert status == 0 and names(out) == BOTH and names(out.parent) == ['out']


@pytest.mark.parametrize('error', [RuntimeError, IndexError, MemoryError, AssertionError, zlib.error])
def test_every_error_ends_with_exit_2(tmp_path, capsys, monkeypatch, error):
    def broken(*_, **__):
        raise error('something else')
    monkeypatch.setattr(np, 'savez_compressed', broken)
    refused(capsys, small_run(tmp_path / 'run'), 'triga', tmp_path / 'out', says=f'{error.__name__}: something else')


# ------------------------------------------------------------- command line

def test_command_line(tmp_path):
    """The script runs by itself, from any directory, and returns 2 for bad arguments."""
    def call(*args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True)
    shown = call('export', '--help')
    assert shown.returncode == 0
    for option in ('--statepoint', '--summary', '--model', '--mesh', '--volumes', '--inputs', '--openmc', '--library',
                   '--cross-sections', '--out'):
        assert option in shown.stdout
    files = ('--statepoint', 'none.h5', '--summary', 'none.h5')
    assert call('export', *files, '--model', 'another', '--out', 'out').returncode == 2
    assert call('export', *files, '--model', 'triga').returncode == 2
    gone = call('export', *files, '--model', 'triga', '--out', 'out')
    assert gone.returncode == 2 and gone.stderr.startswith('tfm_openmc: ') and 'Traceback' not in gone.stderr
    assert list(tmp_path.iterdir()) == []


def test_missing_h5py_is_reported(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, 'h5py', None)
    assert TOOL.main(Run(tmp_path).arguments('triga', tmp_path / 'out')) == 2
    assert 'h5py' in capsys.readouterr().err and list(tmp_path.iterdir()) == []


# ------------------------------------------- an undefined standard deviation of k

def with_k(folder, k, std):
    run = small_run(folder)

    def change(f):
        del f['k_combined']
        f['k_combined'] = np.array([k, std])
    run.change.append(change)
    return run


def test_an_undefined_std_of_k_is_exported_as_null_with_a_note(tmp_path):
    arrays, manifest = exported(with_k(tmp_path / 'run', 0.9925, math.nan), 'triga', tmp_path / 'out')
    assert arrays['k_combined_mean'] == 0.9925 and np.isnan(arrays['k_combined_std'])
    assert manifest['statepoint_metadata']['k_combined'] == [0.9925, None]
    assert 'NaN' in manifest['statepoint_metadata']['k_combined_note']
    finite = exported(small_run(tmp_path / 'finite'), 'triga', tmp_path / 'finite-out')[1]
    assert finite['statepoint_metadata']['k_combined'] == [0.9925, 0.0015]
    assert 'k_combined_note' not in finite['statepoint_metadata']


@pytest.mark.parametrize('k, std, says', [
    (math.nan, 0.0015, 'k_combined_mean'), (math.inf, 0.0015, 'k_combined_mean'),
    (math.nan, math.nan, 'k_combined_mean'), (0.9925, math.inf, 'k_combined_std'),
    (0.9925, -math.inf, 'k_combined_std')])
def test_other_values_of_k_that_are_not_finite_are_refused(tmp_path, capsys, k, std, says):
    refused(capsys, with_k(tmp_path / 'run', k, std), 'triga', tmp_path / 'out', says=says)


def test_an_undefined_std_of_k_does_not_excuse_other_values(tmp_path, capsys):
    run = with_k(tmp_path / 'run', 0.9925, math.nan)

    def damage(f):
        name = next(k for k in f['tallies'] if k.startswith('tally '))
        values = f[f'tallies/{name}/results'][()]
        values[0] = math.nan
        f[f'tallies/{name}/results'][...] = values
    run.change.append(damage)
    refused(capsys, run, 'triga', tmp_path / 'out', says='not finite')


# ------------------------------------------------------ the source of a fixed-source run

def multiplied(run, strength):
    """The tallies as OpenMC writes them when the strengths of the sources add up to ``strength``: every score times
    it."""
    for t in run.tallies.values():
        t['results'] = t['results'] * np.array([strength, strength ** 2])
    return run


def columns_out(run, tmp_path, name='out'):
    volumes = volumes_file(tmp_path / 'v.npz')
    return exported(run, 'msre', tmp_path / name, '--volumes', volumes, npz='tfm_columns.npz')


def kernel_out(run, tmp_path, name='out'):
    return exported(run, 'triga', tmp_path / name, '--mesh', 'A', npz='tfm_time_kernel.npz')


def refused_columns(capsys, run, tmp_path, says):
    refused(capsys, run, 'msre', tmp_path / 'out', '--volumes', volumes_file(tmp_path / 'v.npz'), says=says)


def refused_kernel(capsys, run, tmp_path, says):
    refused(capsys, run, 'triga', tmp_path / 'out', '--mesh', 'A', says=says)


@pytest.mark.parametrize('strength', [5.0, 0.5])
@pytest.mark.parametrize('form', ['attribute', 'element', 'model.xml'])
def test_columns_are_per_source_neutron(tmp_path, strength, form):
    """The tallies grow with the strength of the source, the arrays do not: they are the means of the tables, and the
    shares of the bins are those of strengths that add up to 1."""
    run, (fine, coarse) = column_run(tmp_path / 'run')
    rings = [ring_xml(a, b, strength * s) for a, b, s in RINGS]
    if form == 'element':
        rings = [r.replace(f' strength="{strength * s}"', '').replace('<space', f'<strength> {strength * s} </strength>'
                                                                      '<space') for r, (_, _, s) in zip(rings, RINGS)]
    (tmp_path / 'run' / 'settings.xml').unlink()
    if form == 'model.xml':
        run.model_files(together=True, sources=rings)
    else:
        settings(run.folder, rings)
    arrays, manifest = columns_out(multiplied(run, strength), tmp_path)
    check_all(arrays, manifest, 'C2_', COLUMN | MAIN, fine)
    check_all(arrays, manifest, 'C1_', COLUMN, coarse)
    check_tallied(arrays, manifest, 'nu_fission_global', '', fine('nu-fission', '')[1])
    assert arrays['C2_source_share'].tolist() == [0.25, 0, 0.125, 0, 0, 0, 0, 0.5, 0, 0, 0.125, 0]
    assert manifest['source_strength'] == {'total': strength, 'sources': 4, 'tallies_divided_by': strength}


@pytest.mark.parametrize('strengths', [(5.0,), (2.0, 3.0), (0.25, 0.25), (0.125, 0.375)])
def test_a_time_kernel_is_per_source_neutron(tmp_path, strengths):
    run, tables = timed_run(tmp_path / 'run')
    rates = np.array([[0.5, 0.25, 0.125], [0.5, 0.25, 0.375], [1.0, 0.25, 0.25], [2.0, 0.25, 0.25]])
    run.tally(34, '', {f'(n,{i + 2}n)': ('', rates[:, i]) for i in range(3)})
    settings(run.folder, [box_source(s) for s in strengths])
    total = sum(strengths)
    arrays, manifest = kernel_out(multiplied(run, total), tmp_path)
    x = tables['A']
    check_tallied(arrays, manifest, 'M', 'mdb', x.sum(axis=-1))
    check_tallied(arrays, manifest, 'hist_B', 'j', x[:, 0].sum(axis=(1, 2)))
    check_tallied(arrays, manifest, 'global_moments', 'm', x.sum(axis=(2, 3, 4)))
    assert manifest['source_strength'] == {'total': total, 'sources': len(strengths), 'tallies_divided_by': total}
    # the reactions are counted per source neutron too, and the edges of the time bins are no tally
    assert manifest['reactions_per_source_neutron'] == {'(n,2n)': 1.0, '(n,3n)': 0.25, '(n,4n)': 0.25}
    assert manifest['secondary_neutrons_per_source_neutron'] == 2.25 and arrays['edges_A_s'].tolist() == EDGES_A


def test_a_strength_of_one_changes_no_bit(tmp_path):
    """Ten sources of strength 0.1 add up to 1 but for the roundoff of the sum. Nothing is divided then, and neither
    without a strength (1 is the default) nor without a source (OpenMC takes one)."""
    # values with all bits in use: a division by 0.9999999999999999 would show
    def out(name, sources):
        run, _ = timed_run(tmp_path / name)
        for t in run.tallies.values():
            t['results'] = t['results'] * np.array([1.1, 1.21])
        settings(run.folder, sources)
        return kernel_out(run, tmp_path, f'out-{name}')
    one, manifest = out('one', [box_source(1.0)])
    assert manifest['source_strength'] == {'total': 1.0, 'sources': 1, 'tallies_divided_by': 1.0}
    tenths, total = [box_source(0.1)] * 10, 0.0
    for _ in tenths:
        total += 0.1
    assert total != 1.0
    for name, sources in (('tenths', tenths), ('no strength', [box_source().replace(' strength="1.0"', '')]),
                          ('no source', [])):
        arrays, manifest = out(name, sources)
        assert set(arrays) == set(one) and all(arrays[k].tobytes() == one[k].tobytes() for k in one), name
        assert manifest['source_strength'] == {'total': total if sources == tenths else 1.0,
                                               'sources': len(sources), 'tallies_divided_by': 1.0}
    arrays, manifest = out('more', [box_source(1 + 1e-12)])          # more than roundoff
    assert manifest['source_strength']['tallies_divided_by'] == 1 + 1e-12
    np.testing.assert_allclose(arrays['M_mean'], one['M_mean'] / (1 + 1e-12), rtol=1e-15)


def test_the_tallies_of_an_eigenvalue_run_do_not_depend_on_the_source(tmp_path):
    """OpenMC does not multiply them, so the strength in the settings is not read."""
    run = small_run(tmp_path / 'run')
    arrays, _ = exported(run, 'triga', tmp_path / 'out')
    settings(run.folder, [box_source(5.0)], mode='eigenvalue')
    again, manifest = exported(run, 'triga', tmp_path / 'again')
    assert all(again[k].tobytes() == arrays[k].tobytes() for k in arrays) and 'source_strength' not in manifest


OTHER_KINDS = {
    'compiled': '<source type="compiled" strength="2.0" library="libsource.so"/>',
    'compiled, not named': '<source strength="2.0" library="libsource.so"/>',
    'mesh': '<source type="mesh" strength="2.0" mesh="1"><source strength="1.0"/></source>',
    'tokamak': '<source type="tokamak"/>',
    'decay spectrum': box_source(inside='<energy type="decay_spectrum"/>'),
    'not a number': box_source(math.nan), 'infinite': box_source(math.inf), 'negative': box_source(-1.0),
    'a word': box_source('strong'), 'zero': box_source(0.0),
}


@pytest.mark.parametrize('kind', OTHER_KINDS)
def test_a_source_whose_strength_cannot_be_read_is_refused(tmp_path, capsys, kind):
    says = {'compiled, not named': 'type compiled', 'compiled': 'type compiled', 'mesh': 'type mesh',
            'decay spectrum': 'decay spectrum', 'tokamak': 'type tokamak', 'zero': 'no source with a strength',
            'a word': 'strong'}.get(kind, 'a source of the strength')
    run, _ = timed_run(tmp_path / 'run')
    settings(run.folder, [box_source(), OTHER_KINDS[kind]] if kind != 'zero' else [OTHER_KINDS[kind]])
    refused_kernel(capsys, run, tmp_path, says)
    run, _ = column_run(tmp_path / 'run')
    settings(run.folder, [OTHER_KINDS[kind], *(ring_xml(*r) for r in RINGS)] if kind != 'zero' else [OTHER_KINDS[kind]])
    refused_columns(capsys, run, tmp_path, says)


@pytest.mark.parametrize('text, says', [
    ('<random_ray><source_shape>flat</source_shape></random_ray>', 'random-ray'),
    ('<surf_source_read path="surface.h5"/>', 'recorded on surfaces')])
def test_other_forms_of_a_source_are_refused(tmp_path, capsys, text, says):
    run, _ = timed_run(tmp_path / 'run')
    settings(run.folder, [box_source(), text])
    refused_kernel(capsys, run, tmp_path, says)
    run, _ = column_run(tmp_path / 'run')
    settings(run.folder, [text, *(ring_xml(*r) for r in RINGS)])
    refused_columns(capsys, run, tmp_path, says)


def test_a_fixed_source_run_without_settings_is_refused(tmp_path, capsys):
    run, _ = timed_run(tmp_path / 'run')
    (run.folder / 'settings.xml').unlink()
    refused_kernel(capsys, run, tmp_path, 'no settings.xml')
    run, _ = column_run(tmp_path / 'run')
    (run.folder / 'settings.xml').unlink()
    refused_columns(capsys, run, tmp_path, 'no settings.xml')


@pytest.mark.parametrize('text, ok', [
    ('', False), ('<create_fission_neutrons>true</create_fission_neutrons>', False),
    ('<create_fission_neutrons>1</create_fission_neutrons>', False),
    ('<create_fission_neutrons>0</create_fission_neutrons>', True),
    ('<create_fission_neutrons>False</create_fission_neutrons>', True)],
    ids=['not set', 'true', '1', '0', 'False'])
def test_a_run_that_followed_the_fission_neutrons_is_refused(tmp_path, capsys, text, ok):
    """OpenMC follows them unless the settings say no, and they are born where the fissions are, not in the source."""
    run, _ = timed_run(tmp_path / 'run')
    settings(run.folder, [box_source()], more=text)
    kernel_out(run, tmp_path) if ok else refused_kernel(capsys, run, tmp_path, 'create_fission_neutrons')
    run, _ = column_run(tmp_path / 'columns')
    settings(run.folder, [ring_xml(*r) for r in RINGS], more=text)
    if ok:
        columns_out(run, tmp_path, 'out2')
    else:
        refused_columns(capsys, run, tmp_path, 'create_fission_neutrons')


@pytest.mark.parametrize('particle, ok', [('neutron', True), ('2112', True), ('photon', False), ('electron', False),
                                          ('proton', False)])
def test_only_sources_of_neutrons_are_counted(tmp_path, capsys, particle, ok):
    """Photons beside the neutrons would take a share of the strength, but no births."""
    run, _ = timed_run(tmp_path / 'run')
    settings(run.folder, [box_source(0.5), box_source(0.5, particle=particle)])
    kernel_out(run, tmp_path) if ok else refused_kernel(capsys, run, tmp_path, f'the particle {particle}')
    run, _ = column_run(tmp_path / 'columns')
    settings(run.folder, [ring_xml(*r).replace('"neutron"', f'"{particle}"') if i == 1 else ring_xml(*r)
                          for i, r in enumerate(RINGS)])
    if ok:
        columns_out(run, tmp_path, 'out2')
    else:
        refused_columns(capsys, run, tmp_path, f'the particle {particle}')


def limited(entries):
    """A ring confined by constraints, written as OpenMC writes them (elements) or as attributes."""
    return [ring_xml(*RINGS[0]).replace('</source>', entries + '</source>'), *(ring_xml(*r) for r in RINGS[1:])]


def constraints(**entries):
    return f'<constraints>{"".join(f"<{k}>{v}</{k}>" for k, v in entries.items())}</constraints>'


@pytest.mark.parametrize('entries', [
    constraints(domain_type='material', domain_ids='7 3', rejection_strategy='resample'),
    constraints(domain_type='material', domain_ids='3 7'),
    '<constraints domain_type="material" domain_ids="3 7" rejection_strategy="resample"/>',
], ids=['elements', 'default strategy', 'attributes'])
def test_a_source_confined_to_materials_is_recorded_for_columns_only(tmp_path, capsys, entries):
    """A rejected site is drawn again, so the strength of the ring stays its share; the manifest lists the materials.
    Time bins hold one source for all births, whose distribution the constraint changes."""
    run, _ = column_run(tmp_path / 'run')
    arrays, manifest = columns_out(run, tmp_path, 'plain')
    assert 'materials' not in manifest['source_strength']
    settings(run.folder, limited(entries))
    again, manifest = columns_out(run, tmp_path)
    assert manifest['source_strength'] == {'total': 1.0, 'sources': 4, 'tallies_divided_by': 1.0, 'materials': [3, 7]}
    assert all(again[k].tobytes() == arrays[k].tobytes() for k in arrays)
    run, _ = timed_run(tmp_path / 'timed')
    settings(run.folder, [box_source(inside=entries)])
    refused(capsys, run, 'triga', tmp_path / 'no', '--mesh', 'A', says='a source with constraints')


@pytest.mark.parametrize('entries, says', [
    (constraints(domain_type='material', domain_ids='3', rejection_strategy='kill'), 'the constraints'),
    (constraints(domain_type='cell', domain_ids='3'), 'the constraints'),
    (constraints(domain_type='universe', domain_ids='3'), 'the constraints'),
    (constraints(energy_bounds='0 1e6'), 'the constraints'), (constraints(time_bounds='0 1'), 'the constraints'),
    (constraints(domain_type='material', domain_ids='3', fissionable='true'), 'the constraints'),
    (constraints(domain_type='material', domain_ids='3', energy_bounds='0 1e6'), 'the constraints'),
    ('<time type="uniform" parameters="0 1"/>', 'a source with time'),
    ('<another/>', 'a source with another')],
    ids=['kill', 'cell', 'universe', 'energies', 'times', 'fissionable', 'material and energies', 'time', 'unknown'])
def test_other_limits_of_a_source_are_refused(tmp_path, capsys, entries, says):
    run, _ = column_run(tmp_path / 'run')
    settings(run.folder, limited(entries))
    refused_columns(capsys, run, tmp_path, says)
    run, _ = timed_run(tmp_path / 'run')
    settings(run.folder, [box_source(inside=entries)])
    refused_kernel(capsys, run, tmp_path, 'a source with ')


def test_histories_that_do_not_follow_the_strengths_are_refused_for_columns(tmp_path, capsys):
    text = ALONE + '<uniform_source_sampling>true</uniform_source_sampling>'
    run, _ = column_run(tmp_path / 'run')
    settings(run.folder, [ring_xml(*r) for r in RINGS], more=text)
    refused_columns(capsys, run, tmp_path, 'uniform_source_sampling')
    run, _ = timed_run(tmp_path / 'timed')
    settings(run.folder, [box_source()], more=text)
    kernel_out(run, tmp_path)


def test_a_ring_with_another_entry_is_refused(tmp_path, capsys):
    run, _ = column_run(tmp_path / 'run')
    for old, new, says in (('<origin>', '<bias>1</bias><origin>', 'a source ring with bias'),
                           ('<z type', '<z bias="1 2" type', 'not uniform along z')):
        settings(run.folder, [ring_xml(*r).replace(old, new) for r in RINGS])
        refused_columns(capsys, run, tmp_path, says)


# ------------------------------------------------------------- a variance of zero

def test_equal_batches_have_a_deviation_of_zero(tmp_path):
    """Three batches of 0.1: the sum of the squares over 3 is below the square of the mean by 2e-18."""
    x = np.full(3, 0.1)
    assert (x ** 2).sum() / 3 - (x.sum() / 3) ** 2 < 0
    run = Run(tmp_path / 'run', batches=3).tally(1, '', {'nu-fission': ('', x)})
    arrays, _ = exported(run, 'triga', tmp_path / 'out')
    assert arrays['nu_fission_global_std'] == 0.0 and arrays['nu_fission_global_mean'] == pytest.approx(0.1, rel=1e-15)


@pytest.mark.parametrize('batches', [2, 3, 7, 150, 1000])
def test_many_equal_batches(tmp_path, batches):
    """Constant values with random digits, added batch by batch in double precision as OpenMC adds them. Some of the
    variances come out negative, and none of them stops the export."""
    x = np.random.default_rng(batches).uniform(0.1, 1.0, 400)
    run = Run(tmp_path / 'run', batches=batches).box(1, 400, 1, 1)
    run.tally(1, 'd', {'inverse-velocity': ('d', np.tile(x, (batches, 1)))}, mesh=1)
    total = squares = np.zeros(400)
    for _ in range(batches):
        total, squares = total + x, squares + x ** 2
    run.tallies[1]['results'] = np.stack([total, squares], axis=-1)[:, None]
    variance = squares / batches - (total / batches) ** 2
    assert batches == 2 or (variance < 0).any()
    arrays, _ = exported(run, 'triga', tmp_path / 'out')
    std = arrays['inverse_velocity_std']
    assert (std[variance <= 0] == 0).all() and (std <= 1e-7 * x).all()


@pytest.mark.parametrize('batches', [4, 100])
def test_a_variance_below_the_roundoff_is_refused(tmp_path, capsys, batches):
    """Values of 1: roundoff can make the variance negative by about n times the spacing of doubles, no more."""
    eps = np.finfo(float).eps
    for steps, ok in ((batches, True), (3 * batches + 10, False), (1e10, False)):
        run = Run(tmp_path / 'run', batches=batches).tally(1, '', {'nu-fission': ('', np.ones(batches))})
        run.tallies[1]['results'][0, 0, 1] = batches * (1 - steps * eps)
        if ok:
            arrays, _ = exported(run, 'triga', tmp_path / 'ok')
            assert arrays['nu_fission_global_std'] == 0.0
        else:
            refused(capsys, run, 'triga', tmp_path / 'out', says='tally 1 holds a mean or a standard deviation that is')


def test_a_tally_with_another_number_of_batches_than_the_run_is_refused(tmp_path, capsys):
    for number in (3, 5):
        run = small_run(tmp_path / 'run')
        run.change = [dataset(tally_path(run, ['nu-fission', 'prompt-nu-fission'], 'tdb', 'n_realizations'), number)]
        refused(capsys, run, 'triga', tmp_path / 'out', says=f'has {number} realizations, the run has 4')


# ------------------------------------------------------- where the bins of a mesh are

QUARTER_TURN = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
IDENTITY = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize('letter', ['d', 'b'], ids=['fission', 'birth'])
@pytest.mark.parametrize('what, given, ok', [
    ('translation', [10.0, 20.0, 30.0], False), ('translation', [0.0, 0.0, 1e-6], False),
    ('translation', [0.0, 0.0, 0.0], True), ('rotation', QUARTER_TURN, False), ('rotation', list(range(9)), False),
    ('rotation', QUARTER_TURN + [0.0, 0.0, 90.0], False), ('rotation', IDENTITY, True),
    ('rotation', IDENTITY + [0.0, 0.0, 0.0], True)],
    ids=['moved', 'moved a little', 'moved by nothing', 'turned', 'no rotation matrix', 'turned, with the angles',
         'not turned', 'not turned, with the angles'])
def test_a_mesh_that_the_filter_moves_is_refused(tmp_path, capsys, letter, what, given, ok):
    """OpenMC applies both to the position before it looks for the bin, so the bins are not where the mesh is."""
    run = small_run(tmp_path / 'run').write()
    path = filter_path(run, letter, what)
    run.change = [lambda f: f.__setitem__(path, np.array(given))]
    if ok:
        exported(run, 'triga', tmp_path / 'out')
    else:
        refused(capsys, run, 'triga', tmp_path / 'out', says=f'a {what} of the mesh')


def test_a_moved_mesh_of_the_paper_is_refused_without_a_birth_filter(tmp_path, capsys):
    run, _ = flight_time_run(tmp_path / 'run', {1: A})
    run.change = [lambda f: f.__setitem__(filter_path(run, 'd', 'translation'), np.array([10.0, 20.0, 30.0]))]
    refused(capsys, run, 'triga', tmp_path / 'out', says='a translation of the mesh')


def moved_edge(key, axis, place, by):
    edges = {k: {ax: list(e) for ax, e in v.items()} for k, v in FULL_SIZE.items()}
    edges[key][axis][place] += by
    return edges


@pytest.mark.parametrize('change, odd', [
    ({'origin': (5.0, 0.0, 0.0)}, ['C1', 'C2']), ({'origin': (0.0, 0.0, -2.0)}, ['C1', 'C2']),
    ({'edges': moved_edge('C2', 'r', 4, 1e-6)}, ['C2']), ({'edges': moved_edge('C2', 'z', 14, -0.5)}, ['C2']),
    ({'edges': moved_edge('C1', 'r', 5, 0.1)}, ['C1']), ({'edges': moved_edge('C1', 'z', 1, 1e-6)}, ['C1']),
    ({'edges': moved_edge('C2', 'z', 14, 1e-11)}, []),
    ({'edges': {k: {ax: np.linspace(e[0], e[-1], len(e)).tolist() for ax, e in v.items()}
                for k, v in FULL_SIZE.items()}}, ['C1', 'C2']),
], ids=['origin x', 'origin z', 'radius of C2', 'height of C2', 'radius of C1', 'height of C1', 'last digits',
        'equal steps'])
def test_a_vessel_mesh_with_another_origin_or_edge_is_not_that_of_the_paper(tmp_path, capsys, change, odd):
    run, samples = vessel_run(tmp_path / 'run', volumes=tmp_path / 'v.npz', **change)
    arrays, manifest = exported(run, 'msre', tmp_path / 'out', '--volumes', tmp_path / 'v.npz')
    err = capsys.readouterr().err
    assert [k for k, m in manifest['meshes'].items() if not m['as_defined']] == odd
    assert manifest['model_check']['meshes_as_in_the_paper'] is (not odd)
    assert (f'note: {", ".join(odd)}: not the bins' in err) if odd else 'note:' not in err
    for key in FULL_SIZE:                        # exported all the same, with the name of its bins
        check_tallied(arrays, manifest, key + '_inverse_velocity', 'd', samples[key])


# ----------------------------------------------- birth types in a run of the series

def test_births_by_type_in_a_run_of_the_series(tmp_path):
    """On every mesh, with or without the moments: the births, the transfer per birth, and the state of the columns are
    those of the tables, under the names of the series. The delayed production keeps the name of its mesh."""
    fine = table(71, 12)
    tables = {4: fine, 1: coarser(*fine, [i // 3 for i in range(12)])}
    run = Run(tmp_path / 'run').box(4, 12, 1, 1).box(1, 4, 1, 1)
    add_all(run, 1, MAIN | BORN | BORN_ROWS, samples_of(*tables[1]), 1)
    add_all(run, 31, BORN | WITHOUT_MOMENTS, samples_of(*tables[4]), 4)
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    for number, key, name, own in ((1, 'A', 'ms_a_', ''), (4, 'Ap', 'ms_ap_', 'ap_')):
        source, (prompt, delayed) = samples_of(*tables[number]), tables[number]
        births = np.vstack([reduced(prompt, 'd').mean(axis=0)[None], reduced(delayed, 'df').mean(axis=0).T])
        np.testing.assert_allclose(arrays[name + 'bt_birth_fraction'], births / births.sum(), rtol=1e-14)
        nu = source('nu-fission', 'tdb')[1].mean(axis=0)
        np.testing.assert_allclose(arrays[name + 'bt_transfer_nu_fission'],
                                   nu * births.sum() / births[:, None, :], rtol=1e-13)
        assert arrays[name + 'bt_column_status'].tolist() == [[1] * births.shape[1]] * 3
        check_tallied(arrays, manifest, own + 'bt_delayed_nu_fission', 'tdbf', source('delayed-nu-fission', 'tdbf')[1])
        row = source('nu-fission', 'd')[1].mean(axis=0)
        np.testing.assert_allclose(arrays[(own if number == 1 else name) + 'birth_fraction'], row / row.sum(),
                                   rtol=1e-14)
        assert manifest['axes'][name + 'bt_birth_fraction'] == ['born_type', 'dest']
        assert manifest['axes'][name + 'bt_transfer_nu_fission'] == ['born_type', 'dest', 'born']
        assert manifest['born_type_statistics'][key]['delayed_birth_fraction'] == pytest.approx(
            births[1:].sum() / births.sum(), rel=1e-14)
    # the position of a mesh without the moments stands under the name of the series only
    assert 'mesh_dims' in arrays and 'ms_ap_mesh_dims' in arrays and 'ap_mesh_dims' not in arrays


@pytest.mark.parametrize('axes, name', [('tdbf', 'ap_bt_delayed_nu_fission'), ('tdb', 'ms_ap_bt_nu_fission'),
                                        ('mdf', 'ap_delayed_nu_fission_rowmom')])
def test_the_delayed_sums_of_the_series_are_checked(tmp_path, capsys, axes, name):
    run = Run(tmp_path / 'run').box(4, 4, 1, 1)
    add_all(run, 1, BORN | WITHOUT_MOMENTS | ROWS, samples_of(*table(72, 4)), 4)
    kinds = {u['number']: k[0] for k, u in run.filters.items()}
    tally = next(t for t in run.tallies.values() if sorted(kinds[i] for i in t['filters']) == sorted(axes))
    tally['results'][..., 0] *= 0.999 if axes == 'mdf' else 1.001
    refused(capsys, run, 'triga', tmp_path / 'out', says=name)


# ----------------------------------------------------------------- time bins

@pytest.mark.parametrize('first', [1e-9, 1e-4, -1e-9])
@pytest.mark.parametrize('which', ['A', 'B'], ids=['on the mesh', 'without a mesh'])
def test_time_bins_that_do_not_start_at_the_birth_are_refused(tmp_path, capsys, first, which):
    """A fission before the first edge would be in no bin."""
    run, _ = timed_run(tmp_path / 'run')
    edges = EDGES_A if which == 'A' else EDGES_B
    for u in run.filters.values():
        if u['type'] == 'time' and u['bins'].tolist() == edges:
            u['bins'] = np.array([first, *edges[1:]])
    refused_kernel(capsys, run, tmp_path, 'the time edges are not finite, increasing and starting at 0')


# ------------------------------------------------- estimators, sums, and what is outside a mesh

def test_tallies_of_two_estimators_are_not_compared(tmp_path):
    """Track lengths and collisions estimate one number by other events: the sums agree within the statistics only. The
    manifest names the pairs."""
    source, other = samples_of(*table(81, 3)), samples_of(*table(82, 3))
    run = Run(tmp_path / 'run').box(1, 3, 1, 1)
    add_all(run, 1, MAIN | {'nu_fission_rowmom': ROWS['nu_fission_rowmom']}, source, 1)
    add_all(run, 11, BORN, other, 1)
    run.tally(40, '', {'nu-fission': source('nu-fission', '')})
    for number in (11, 12):
        run.tallies[number]['estimator'] = 'tracklength'
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    check_all(arrays, manifest, '', BORN, other)
    skipped = manifest['sum_checks_not_compared']
    assert set(skipped) == {'bt_nu_fission', 'bt_prompt_nu_fission', 'bt_delayed_nu_fission',
                            'bt_nu_fission_against_row'}
    assert skipped['bt_delayed_nu_fission'] == ('different estimators: bt_delayed_nu_fission (tracklength), '
                                                'delayed_nu_fission_mom (collision)')
    # what has one estimator is compared; the bins are taken from the tally that has that of the whole
    assert set(manifest['sum_checks_max_rel']) == {'nu_fission_rowmom', 'all_bins_against_no_mesh'}
    assert manifest['tallies']['11']['estimator'] == 'tracklength' and manifest['tallies']['1']['estimator'] == \
        'collision'


def test_one_estimator_is_compared_whatever_it_is(tmp_path, capsys):
    """With a second production tally by track lengths, the tally by birth type is compared with that one."""
    source, other = samples_of(*table(81, 3)), samples_of(*table(82, 3))
    for factor in (1.0, 1.001):
        run = Run(tmp_path / 'run').box(1, 3, 1, 1)
        add_all(run, 1, {'nu_fission_mom': MAIN['nu_fission_mom']}, source, 1)
        run.tally(5, 'bd', {'nu-fission': other('nu-fission', 'db')}, mesh=1, estimator='tracklength')
        run.tally(6, 'tbd', {'nu-fission': other('nu-fission', 'tdb')}, mesh=1, estimator='tracklength')
        run.tallies[6]['results'][..., 0] *= factor
        if factor == 1.0:
            _, manifest = exported(run, 'triga', tmp_path / 'good')
            assert manifest['sum_checks_max_rel']['bt_nu_fission'] < 1e-14
            assert manifest['sum_checks_not_compared'] == {}
        else:
            refused(capsys, run, 'triga', tmp_path / 'out', says="{'bt_nu_fission': 0.00")


@pytest.mark.parametrize('number', [10, 11, 31, 32, 33])
def test_a_time_kernel_with_two_estimators_is_refused(tmp_path, capsys, number):
    run, _ = timed_run(tmp_path / 'run')
    run.tallies[number]['estimator'] = 'tracklength'
    refused_kernel(capsys, run, tmp_path, 'have different estimators')


def test_derivatives_and_scores_without_the_density_are_no_production(tmp_path):
    run, x = small_run(tmp_path / 'run'), np.ones((BATCHES, 2, 2))
    run.tally(60, 'bd', {'nu-fission': ('db', x)}, mesh=1).tally(61, 'db', {'nu-fission': ('db', x)}, mesh=1)

    def mark(f):
        f['tallies/tally 60/derivative'] = 1
        f['tallies/tally 61'].attrs['multiply_density'] = 0
        f['tallies/tally 1'].attrs['multiply_density'] = 1
    run.change = [mark]
    arrays, manifest = exported(run, 'triga', tmp_path / 'out')
    assert [t['id'] for t in manifest['tallies_not_exported']] == [60, 61]
    assert all('derivative' in t['note'] for t in manifest['tallies_not_exported'])
    assert 'nu_fission_mean' not in arrays and 'nu_fission_mom_mean' in arrays


def in_part(tables, bins, births=None):
    """The production in the first ``bins`` bins by neutrons born in the first ``births`` (default: in any)."""
    return tuple(x[:, :, :, :bins, :births] for x in tables)


OUTSIDE_NOTE = 'the bins of the mesh lack a share of the production'


@pytest.mark.parametrize('moments', [True, False], ids=['moments', 'no moments'])
def test_production_outside_the_mesh_is_recorded(tmp_path, capsys, moments):
    """Six bins, a mesh on four of them: the missing shares are those of the table."""
    everything = table(91, 6)
    inside, rows = samples_of(*in_part(everything, 4, 4)), samples_of(*in_part(everything, 4))
    whole, birth_types = samples_of(*everything), {'bt_nu_fission': BORN['bt_nu_fission'],
                                                   'bt_delayed_nu_fission': BORN['bt_delayed_nu_fission']}
    run = Run(tmp_path / 'run').box(1, 4, 1, 1)
    add_all(run, 1, (MAIN if moments else WITHOUT_MOMENTS) | birth_types, inside, 1)
    add_all(run, 21, ROWS, rows, 1)
    run.tally(40, '', {'nu-fission': whole('nu-fission', '')})
    run.tally(41, 'f', {'delayed-nu-fission': whole('delayed-nu-fission', 'f')})
    _, manifest = exported(run, 'triga', tmp_path / 'out')

    def lacking(score, part, total):
        a, b = (source(score, '')[1].mean() for source in (part, total))
        return 1 - a / b
    expected = {'all_bins_against_no_mesh': lacking('nu-fission', inside, whole),
                'delayed_all_bins_against_no_mesh': lacking('delayed-nu-fission', inside, whole),
                'nu_fission_rowmom': lacking('nu-fission', inside, rows),
                'delayed_nu_fission_rowmom': lacking('delayed-nu-fission', inside, rows),
                'bt_nu_fission_against_row': lacking('nu-fission', inside, rows),
                'bt_delayed_nu_fission_against_row': lacking('delayed-nu-fission', inside, rows)}
    if moments:
        expected['prompt_nu_fission_rowmom'] = lacking('prompt-nu-fission', inside, rows)
    assert min(expected.values()) > 0.1
    assert manifest['production_outside_mesh'] == pytest.approx(expected, rel=1e-12)
    assert max(manifest['sum_checks_max_rel'].values()) < 1e-14
    err = capsys.readouterr().err
    assert OUTSIDE_NOTE in err and f'all_bins_against_no_mesh {expected["all_bins_against_no_mesh"]:.3g}' in err


def test_production_outside_the_mesh_of_a_column_kernel(tmp_path, capsys):
    """Neutrons of a source bin that make fission outside the mesh, and fissions by births outside it."""
    prompt, delayed = table(41, 12)
    prompt[..., [b for b in range(12) if b not in (0, 2, 7, 10)]] = 0
    source, more = samples_of(prompt, 0 * delayed), np.random.default_rng(3).integers(1, 64, (BATCHES, 12)) / 64
    more[:, [b for b in range(12) if b not in (0, 2, 7, 10)]] = 0
    column = source('nu-fission', 'b')[1] + more
    run = Run(tmp_path / 'run', 'fixed source').cylinder(1, FINE)
    add_all(run, 1, {'nu_fission': COLUMN['nu_fission']}, source, 1)
    run.tally(2, 'b', {'nu-fission': ('b', column)}, mesh=1)
    run.tally(3, '', {'nu-fission': ('', column.sum(axis=1) + 0.25)})
    settings(run.folder, [ring_xml(*r) for r in RINGS])
    _, manifest = columns_out(run, tmp_path)
    assert manifest['production_outside_mesh'] == pytest.approx(
        {'C2_column_sum': more.sum() / column.sum(), 'C2_all_bins_against_no_mesh': 1 / (column.sum() + 1)}, rel=1e-12)
    assert max(manifest['sum_checks_max_rel'].values()) == 0 and OUTSIDE_NOTE in capsys.readouterr().err


def leaking_kernel(folder, scale_whole=(1.0, 1.0, 1.0)):
    """A time kernel with fissions outside its mesh, or, scaled, with less than what the bins hold."""
    run, tables = timed_run(folder)
    whole = tables['A'].sum(axis=(2, 3)) * np.array(scale_whole)[:, None]
    if scale_whole == (1.0, 1.0, 1.0):
        whole = whole + np.random.default_rng(5).integers(1, 64, whole.shape) / 64
    run.tally(31, 'j', {'nu-fission': ('j', whole[:, 0])}, edges=EDGES_B)
    run.tally(32, 'm', {'nu-fission': ('m', whole.sum(axis=-1))})
    run.tally(33, 'jm', {'nu-fission': ('mj', whole)}, edges=EDGES_B)
    return run, tables['A'].sum(axis=(2, 3, 4)), whole.sum(axis=-1)


def test_production_outside_the_mesh_of_a_time_kernel(tmp_path, capsys):
    run, inside, whole = leaking_kernel(tmp_path / 'run')
    _, manifest = kernel_out(run, tmp_path)
    share = 1 - inside[:, 0].sum() / whole[:, 0].sum()
    assert share > 0.001 and OUTSIDE_NOTE in capsys.readouterr().err
    assert manifest['production_outside_mesh'] == pytest.approx({'M_all_bins_against_global_moments': share}, rel=1e-9)
    assert manifest['sum_checks_max_rel']['M_all_bins_against_global_moments'] == 0


@pytest.mark.parametrize('moment', [0, 1, 2])
def test_a_time_kernel_with_more_in_the_bins_than_in_all_is_refused(tmp_path, capsys, moment):
    """In each moment by itself; the moments without the mesh agree among themselves."""
    for less, ok in ((2e-9, False), (0.5e-9, True)):
        run, _, _ = leaking_kernel(tmp_path / 'run', tuple(1 - less * (n == moment) for n in range(3)))
        if ok:
            kernel_out(run, tmp_path, 'good')
        else:
            refused_kernel(capsys, run, tmp_path, "differ: {'M_all_bins_against_global_moments': 2")


# tally without the mesh, moment -> the sum over the bins that is larger
WHOLES = {'nu': ('nu_fission_global', None, 'all_bins_against_no_mesh'),
          'delayed': ('delayed_nu_fission_global', None, 'delayed_all_bins_against_no_mesh'),
          'rows 0': ('nu_fission_rowmom', 0, 'nu_fission_rowmom'),
          'rows 1': ('nu_fission_rowmom', 1, 'nu_fission_rowmom'),
          'rows 2': ('nu_fission_rowmom', 2, 'nu_fission_rowmom'),
          'prompt rows': ('prompt_nu_fission_rowmom', 1, 'prompt_nu_fission_rowmom'),
          'delayed rows': ('delayed_nu_fission_rowmom', 2, 'delayed_nu_fission_rowmom')}


@pytest.mark.parametrize('case', WHOLES)
def test_more_in_the_bins_of_a_mesh_than_in_all_is_refused(tmp_path, capsys, case):
    """The limit is 1e-9 of the largest value. The rows of one bin are too small while births outside the mesh make all
    others larger: the one bin decides, not the sum. A share of 5e-10 that is missing makes no note."""
    name, moment, says = WHOLES[case]
    inside = samples_of(*table(92, 3))
    for less in (2e-9, 0.5e-9, -0.5e-9):
        run = Run(tmp_path / 'run').box(1, 3, 1, 1)
        add_all(run, 1, MAIN, inside, 1)
        rows = {k: (ROWS[k][0], inside(ROWS[k][1], ROWS[k][0])[1].copy()) for k in ROWS}
        rest = {'nu_fission_global': inside('nu-fission', ''),
                'delayed_nu_fission_global': inside('delayed-nu-fission', 'f')}
        axes, x = (rows | rest)[name]
        x = x.copy()
        if moment is None:
            x *= 1 - less
        else:                    # [batch, moment, dest(, family)]
            if less > 1e-9:
                x[:, moment, 1:] *= 1.5
            big = x[:, moment].mean(axis=0).max()
            x[:, moment, 0] -= less * big
        (rows if name in rows else rest)[name] = (axes, x)
        run.tally(21, 'dm', {'nu-fission': rows['nu_fission_rowmom'],
                             'prompt-nu-fission': rows['prompt_nu_fission_rowmom']}, mesh=1)
        run.tally(22, 'dfm', {'delayed-nu-fission': rows['delayed_nu_fission_rowmom']}, mesh=1)
        run.tally(23, '', {'nu-fission': rest['nu_fission_global']})
        run.tally(24, 'f', {'delayed-nu-fission': rest['delayed_nu_fission_global']})
        if less > 1e-9:
            refused(capsys, run, 'triga', tmp_path / 'out', says=f"differ: {{'{says}': ")
        else:
            capsys.readouterr()
            _, manifest = exported(run, 'triga', tmp_path / f'good{less}')
            assert OUTSIDE_NOTE not in capsys.readouterr().err
            if moment in (None, 0):
                assert abs(manifest['production_outside_mesh'][says]) < 1e-9


def test_the_bins_of_every_production_tally_are_compared_with_the_whole(tmp_path, capsys):
    """Whichever of them the run has: with or without moments and birth types, collisions or track lengths."""
    source = samples_of(*table(93, 3))
    for wanted, estimator in ((WITHOUT_MOMENTS, 'collision'), (WITHOUT_MOMENTS, 'tracklength'), (MAIN, 'collision'),
                              (BORN_MOMENTS, 'collision')):
        for score, name in (('nu-fission', 'all_bins_against_no_mesh'),
                            ('delayed-nu-fission', 'delayed_all_bins_against_no_mesh')):
            if wanted is BORN_MOMENTS and score != 'nu-fission':
                continue
            run = Run(tmp_path / 'run').box(2, 3, 1, 1)
            add_all(run, 1, wanted, source, 2)
            axes = '' if score == 'nu-fission' else 'f'
            run.tally(30, axes, {score: (axes, 0.5 * source(score, axes)[1])})
            for t in run.tallies.values():
                t['estimator'] = estimator
            refused(capsys, run, 'triga', tmp_path / 'out', says=f"differ: {{'r1_{name}': ")


@pytest.mark.parametrize('value, noted', [(None, True), (0, True), (1, False)], ids=['not known', 'off', 'on'])
def test_a_time_kernel_without_the_births_of_secondary_neutrons_is_noted(tmp_path, capsys, value, noted):
    run, _ = timed_run(tmp_path / 'run')
    other = small_run(tmp_path / 'other')
    for x in (run, other):
        if value is not None:
            x.root_attrs['secondary_birth_inheritance'] = np.int8(value)
    kernel_out(run, tmp_path)
    assert ('the run did not set secondary_birth_inheritance' in capsys.readouterr().err) is noted
    exported(other, 'triga', tmp_path / 'out2')                   # no time bins, no note
    assert 'secondary_birth_inheritance' not in capsys.readouterr().err


# ------------------------------------------------------- input files that OpenMC would not read

def write_inputs(run, together, change):
    run.write().model_files(together, sources=[box_source()])
    if not together:
        settings(run.folder, [box_source()], mode=run.mode)
    for path in run.folder.glob('*.xml'):
        path.write_text(change(path.name, path.read_text()))


@pytest.mark.parametrize('together, part', [(False, 'geometry'), (False, 'materials'), (False, 'settings'),
                                            (True, 'model')])
@pytest.mark.parametrize('prefix', ['', 'x:'], ids=['default', 'prefix'])
def test_input_files_with_a_namespace_are_refused(tmp_path, capsys, together, part, prefix):
    """Their elements have other names, so nothing would be found in them and nothing compared."""
    def change(name, text):
        if name != f'{part}.xml':
            return text
        mark = 'xmlns:x="urn:y"' if prefix else 'xmlns="urn:y"'
        return text.replace(f'<{part}>', f'<{prefix}{part} {mark}>').replace(f'</{part}>', f'</{prefix}{part}>')
    for run in (small_run(tmp_path / 'run'), timed_run(tmp_path / 'timed')[0]):
        (run.folder / 'settings.xml').unlink(missing_ok=True)
        write_inputs(run, together, change)
        more = ['--mesh', 'A'] if run.mode == 'fixed source' else []
        refused(capsys, run, 'triga', tmp_path / 'out', *more, says=f'{part}.xml: no element')


@pytest.mark.parametrize('together', [False, True], ids=['two files', 'model.xml'])
@pytest.mark.parametrize('part, inner', [('geometry', 'cell'), ('materials', 'material')])
def test_input_files_without_cells_or_materials_are_refused(tmp_path, capsys, together, part, inner):
    def change(name, text):
        return text.replace(f'<{inner} ', '<other ')
    run = small_run(tmp_path / 'run')
    write_inputs(run, together, change)
    refused(capsys, run, 'triga', tmp_path / 'out',
            says=f'{"model" if together else part}.xml: no element <{part}> with <{inner}>')


@pytest.mark.parametrize('part', ['geometry', 'materials', 'settings'])
def test_a_model_xml_without_one_of_its_parts_is_refused(tmp_path, capsys, part):
    run = small_run(tmp_path / 'run')
    write_inputs(run, True, lambda name, text: text.replace(f'<{part}>', '<rest>').replace(f'</{part}>', '</rest>'))
    refused(capsys, run, 'triga', tmp_path / 'out', says=f'model.xml: no element <{part}>')
