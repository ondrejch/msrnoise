"""Reading the exports of ``tools/tfm_openmc.py`` (:mod:`msrnoise.tfm.openmc_export`).

Every export is written by the real exporter from a made-up state point, so the reader is tested against what a user
has. ``h5py`` is not needed: a few lines below keep the files of the state point in memory and on disk in a form of
their own. The made-up runs obey what a run obeys: each fission happens at one of eight times after the birth of the
neutron, so the moments and the time bins are those of one distribution; the births by type are the prompt and the
delayed production; no bin without fuel produces anything. All numbers are multiples of powers of two, so that sums over
any axis are exact.

The refusal tests change one thing in a good export, renew the sha256 of the arrays (a change that the sha256 finds is a
test of its own), and ask for the name of the one check that refuses and for its words.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_tfm_openmc_export as made
from msrnoise import config, tfm
from msrnoise.tfm import flow, openmc_export, readers, validate
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm

SHARES = {2: np.array([48, 12, 4]) / 64, 1: np.array([48, 16]) / 64}       # of the births: prompt, then the families
TICK, TICKS = 2.0 ** -12, 8                     # s; a fission happens in the middle of one of eight steps
TIMES = (np.arange(TICKS) + 0.5) * TICK
EDGES = {'A': [0.0, 2 * TICK, 4 * TICK, 8 * TICK], 'B': [k * TICK for k in range(TICKS + 1)]}
EMPTY = (1, 5)                                  # bins of the fine cylindrical mesh without fuel
SOURCES = {0: 8, 2: 16, 3: 4, 4: 4, 6: 8, 7: 4, 8: 8, 9: 4, 10: 4, 11: 4}      # 64 times the strength per bin
NPZ = {'eigenvalue': 'tfm_matrices.npz', 'fixed-source': 'tfm_time_kernel.npz',
       'fixed-source-columns': 'tfm_columns.npz'}


@pytest.fixture(autouse=True)
def forms(monkeypatch):
    """The words that mark a record of volumes and a file of reference parameters. No tool of the package writes such
    a file and the package sets no word; with a word of the test the code that reads them is tested."""
    monkeypatch.setattr(readers, 'VOLUME_RECORD_PHASE', 'volumes of a test')
    monkeypatch.setattr(readers, 'IDENTITY_ANALYSIS_PHASE', 'parameters of a test')


ONE_ARRAY = readers.read_npz


@functools.lru_cache(maxsize=None)
def array_of(path, key, *file):
    return ONE_ARRAY(path, key)


@pytest.fixture(autouse=True)
def arrays_are_read_once(monkeypatch):
    """The reader opens the file of an export again for every array that a check asks for, and the tests open the same
    exports many times. Here its own function reads each array of a file once; a file that was written again is another
    file. The processes that a test starts read as they always do."""
    def read_npz(path, key):
        s = os.stat(path)
        return array_of(str(path), key, s.st_ino, s.st_size, s.st_mtime_ns).copy()
    monkeypatch.setattr(readers, 'read_npz', read_npz)


# ----------------------------------------------------- a stand-in for h5py

class Node:
    """A group (``items``) or a dataset (``value``) of a file."""

    def __init__(self, name='/', value=None):
        self.name, self.value, self.attrs, self.items_ = name, value, {}, {}

    def walk(self, path, make=False):
        node = self
        for part in path.strip('/').split('/'):
            if make and part not in node.items_:
                node.items_[part] = Node(f'{node.name.rstrip("/")}/{part}')
            node = node.items_[part]
        return node

    def create_group(self, path):
        return self.walk(path, make=True)

    def __setitem__(self, path, value):
        self.walk(path, make=True).value = np.asarray(value)

    def __getitem__(self, path):
        return self.value[()] if path == () else self.walk(path)

    def __contains__(self, path):
        try:
            self.walk(path)
        except KeyError:
            return False
        return True

    def __iter__(self):
        return iter(self.items_)

    def __len__(self):
        return len(self.items_)

    def items(self):
        return self.items_.items()

    def get(self, path, default=None):
        return self[path] if path in self else default


class File(Node):
    def __init__(self, path, mode):
        super().__init__()
        self.path, self.mode = Path(path), mode
        if mode == 'r':
            self.attrs, self.items_ = pickle.loads(self.path.read_bytes())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.mode == 'w':
            self.path.write_bytes(pickle.dumps((self.attrs, self.items_)))


H5PY = types.ModuleType('h5py')
H5PY.File, H5PY.__version__ = File, 'stand-in'


# --------------------------------------------------------- runs and exports

def production(seed, bins, empty=(), share=None, families=2):
    """Neutrons made per source neutron, [batch, birth type, dest, born, step of time]; each seed has its own noise.

    Without ``share`` a bin has about as many births as it makes neutrons, and the total lies between 1/2 and 1. With
    ``share`` (of a source, by bin) a source neutron makes between 1/2 and 1 neutron, whatever its bin."""
    gap = np.abs(np.subtract.outer(np.arange(bins), np.arange(bins)))
    base = np.where(gap == 0, 1024, np.where(gap == 1, 512, 256))
    x = base + np.random.default_rng(seed).integers(-16, 17, (made.BATCHES, bins, bins))
    x[:, list(empty)], x[:, :, list(empty)] = 0, 0
    if share is None:
        x = x / 2.0 ** math.ceil(math.log2(x[0].sum()))
    else:
        x = x * np.asarray(share) / 2.0 ** math.ceil(math.log2(x[0].sum(axis=0).max()))
    step = np.random.default_rng(99).integers(1, 16, (bins, bins, TICKS))
    step[..., 0] += 128 - step.sum(axis=-1)                    # 128 in all
    by_type = np.stack([np.roll(step, t, axis=-1) for t in range(families + 1)]) / 128
    return x[:, None, :, :, None] * SHARES[families][None, :, None, None, None] * by_type[None]


def table(made_in_time, families=2):
    """Prompt and delayed production by moment, as :func:`made.samples_of` takes them."""
    moments = np.stack([made_in_time @ TIMES ** n for n in range(3)], axis=2)
    return moments * SHARES[families][0], moments[..., None] * SHARES[families][1:]


def inputs(run, source=None, rings=()):
    """The input files of a run; they are the same for every seed except settings.xml. ``rings``: the sources of a run
    that has no file of source sites.

    With ``run.single`` (a function of the text) the run has a single model.xml, which holds the seed too."""
    run.folder.mkdir(parents=True, exist_ok=True)
    sources = rings if source is None else ['<source type="file" strength="1.0" file="source.h5"/>']
    if getattr(run, 'single', None) is not None:
        run.model_files(together=True, sources=sources)
        path = run.folder / 'model.xml'
        path.write_text(run.single(path.read_text().replace('</model>', '<tallies/></model>')))
        return
    run.model_files()
    (run.folder / 'tallies.xml').write_text('<tallies/>')
    made.settings(run.folder, sources, seed=run.settings['seed'], mode=run.mode)
    if source is not None:
        (run.folder / 'source.h5').write_bytes(source)


def build(folder, name='one'):
    """An executable that prints a commit, its library, and an index of nuclear data."""
    root = folder / f'build-{name}'
    if not root.is_dir():
        (root / 'bin').mkdir(parents=True)
        (root / 'lib').mkdir()
        exe = root / 'bin' / 'openmc'
        exe.write_text(f'#!/bin/sh\necho "OpenMC version 0.16.1"\necho "Commit hash: {hash_of(name)[:9]}"\n')
        exe.chmod(0o755)
        (root / 'lib' / 'libopenmc.so').write_text(name)
        (root / 'cross_sections.xml').write_text('<cross_sections/>')
    return ['--openmc', root / 'bin' / 'openmc', '--cross-sections', root / 'cross_sections.xml']


def hash_of(text):
    return hashlib.sha256(text if isinstance(text, bytes) else text.encode()).hexdigest()


def export(run, model, out, *more):
    """Write the run and export it with the tool."""
    run.write()
    assert made.TOOL.main(run.arguments(model, out, *more)) == 0
    return out


def rates(run, source, seed):
    """Tallies without a mesh: production by family, decay rate, and the iterated fission probability."""
    d = source('delayed-nu-fission', 'f')
    run.tally(80, 'f', {'delayed-nu-fission': d, 'decay-rate': ('f', d[1] * np.array([0.125, 2.0]))})
    one = ('', np.full(made.BATCHES, 1 / 4) + seed / 1024)
    run.tally(81, '', {'ifp-time-numerator': one, 'ifp-beta-numerator': one, 'ifp-denominator': one})


def triga(root, seed, *more, extra=True, single=None, small=False, **settings):
    """Eigenvalue run on two box meshes, 6 and 12 bins, with everything that such a run can hold. ``small``: the first
    mesh only, with the arrays that the kernels need; it opens several times faster, since the reader opens the file
    once for every array."""
    fine = table(production(seed, 12))
    coarse = made.coarser(*fine, [i // 2 for i in range(12)])
    run = made.Run(root / f'{"small" if small else "triga"}{seed}', seed=seed, **settings).box(1, 3, 2, 1)
    run.single = single
    a, r1 = made.samples_of(*coarse), made.samples_of(*fine)
    if small:
        made.add_all(run, 1, made.MAIN | made.BORN, a, 1)
        run.tally(70, '', {'nu-fission': a('nu-fission', '')})
        rates(run, a, seed)
        inputs(run)
        return export(run, 'triga', run.folder / 'export', *(more or build(root)))
    run.box(2, 2, 3, 2)
    made.add_all(run, 1, made.MAIN | made.BORN | made.BORN_ROWS | made.ROWS, a, 1)
    made.add_all(run, 31, made.MAIN | made.BORN | made.BORN_MOMENTS, r1, 2)
    run.tally(70, '', {'nu-fission': a('nu-fission', '')})
    rates(run, a, seed)
    if extra:
        absorbed = ('db', a('nu-fission', 'db')[1] * 1.25)
        run.tally(71, 'bd', {'nu-fission': a('nu-fission', 'db'), 'absorption': absorbed}, mesh=1,
                  estimator='tracklength')
        run.tally(72, 'd', {'inverse-velocity': ('d', a('nu-fission', 'd')[1] / 4096)}, mesh=1)
    inputs(run)
    return export(run, 'triga', run.folder / 'export', *(more or build(root)))


def time_kernel(root, seed, *more, source=b'sites', mesh='A', x=None, at_birth=None):
    """Fixed-source run with time bins; the same production as that of the eigenvalue runs, or ``x`` [batch, dest,
    born, step of time]. ``at_birth`` [dest, born]: the elements whose fissions all happen at time 0."""
    if x is None:
        x = production(seed, 12).sum(axis=1).reshape(made.BATCHES, 6, 2, 6, 2, TICKS).sum(axis=(2, 4))
    run = made.Run(root / f'time{seed}', 'fixed source', seed=seed).box(1, 3, 2, 1)
    bins = np.stack([x[..., a:b].sum(axis=-1) for a, b in ((0, 2), (2, 4), (4, 8))], axis=-1)
    powers = np.stack([TIMES ** n for n in range(3)])
    run.tally(1, 'bdj', {'nu-fission': ('dbj', bins)}, mesh=1, edges=EDGES['A'])
    weights = np.broadcast_to(powers[:, None, None], (3, 6, 6, TICKS)).copy()
    if at_birth is not None:
        assert not x[:, at_birth, 1:].any()
        weights[1:, at_birth] = 0
    each = x[:, None] * weights
    run.tally(2, 'bdm', {'nu-fission': ('mdb', each.sum(axis=-1))}, mesh=1)
    whole = each.sum(axis=(2, 3))
    run.tally(3, 'j', {'nu-fission': ('j', whole[:, 0])}, edges=EDGES['B'])
    run.tally(4, 'm', {'nu-fission': ('m', whole.sum(axis=-1))})
    run.tally(5, 'jm', {'nu-fission': ('mj', whole)}, edges=EDGES['B'])
    inputs(run, source)
    return export(run, 'triga', run.folder / 'export', '--mesh', mesh, *(more or build(root)))


def volumes(root):
    path = root / 'volumes.npz'
    if not path.is_file():
        salt = 0.25 * made.FINE_VOLUME
        salt[1], salt[5] = 0.0, 1e-10 * made.FINE_VOLUME[5]
        made.volumes_file(path, C2_salt_volume_cm3=salt, C2_salt_eq_volume_cm3=salt)
    return ['--volumes', path]


def msre(root, seed, *more):
    """Eigenvalue run on the two cylindrical meshes; two bins of the fine one hold no fuel."""
    fine = table(production(seed, 12, EMPTY))
    sources = made.samples_of(*fine), made.samples_of(*made.coarser(*fine, made.FINE_TO_COARSE))
    run = made.Run(root / f'msre{seed}', seed=seed).cylinder(1, made.FINE).cylinder(2, made.COARSE)
    made.add_all(run, 1, made.MAIN | made.BORN, sources[0], 1)
    made.add_all(run, 31, made.MAIN | made.BORN, sources[1], 2)
    run.tally(70, '', {'nu-fission': sources[0]('nu-fission', '')})
    rates(run, sources[0], seed)
    inputs(run)
    return export(run, 'msre', run.folder / 'export', *volumes(root), *(more or build(root)))


def columns(root, seed, *more, inherit=1, strengths=SOURCES, drop=(), times=1):
    """Fixed-source run with a source that is uniform in each bin that holds fuel, and makes ``times`` as much."""
    share = np.array([strengths.get(b, 0) for b in range(12)]) / sum(strengths.values())
    fine = table(times * production(seed, 12, EMPTY, share))
    sources = made.samples_of(*fine), made.samples_of(*made.coarser(*fine, made.FINE_TO_COARSE))
    run = made.Run(root / f'columns{seed}', 'fixed source', seed=seed).cylinder(1, made.FINE).cylinder(2, made.COARSE)
    run.root_attrs['secondary_birth_inheritance'] = np.int8(inherit)
    wanted = {k: v for k, v in (made.COLUMN | made.MAIN).items() if k not in drop}
    made.add_all(run, 1, wanted, sources[0], 1)
    made.add_all(run, 31, made.COLUMN, sources[1], 2)
    run.tally(70, '', {'nu-fission': sources[0]('nu-fission', '')})
    absorbed = np.stack([sources[0]('nu-fission', 'mdb')[1][:, n] for n in range(3)], axis=1) * 1.25
    run.tally(71, 'bd', {'absorption': ('db', absorbed[:, 0])}, mesh=1)
    run.tally(72, 'mbd', {'absorption': ('mdb', absorbed)}, mesh=1)
    inputs(run, rings=[made.ring_xml(b % 3, b // 3, s / sum(strengths.values())) for b, s in strengths.items()])
    return export(run, 'msre', run.folder / 'export', *volumes(root), *(more or build(root)))


@pytest.fixture(scope='module')
def good(tmp_path_factory):
    """One good export of each kind, and what the tests of sets need; never changed (see :func:`changed`)."""
    root = tmp_path_factory.mktemp('good')
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', H5PY)
        out = types.SimpleNamespace(root=root, eigenvalue=[triga(root, s) for s in (1, 2, 3)],
                                    small=[triga(root, s, small=True) for s in (1, 2, 3)],
                                    time=[time_kernel(root, s) for s in (11, 12, 13)],
                                    msre=[msre(root, s) for s in (1, 2, 3)],
                                    columns=[columns(root, s) for s in (21, 22)])
    return out


@pytest.fixture
def h5(monkeypatch):
    monkeypatch.setitem(sys.modules, 'h5py', H5PY)


def read(folder):
    """(manifest, arrays) of an export."""
    manifest = json.loads((folder / 'manifest.json').read_text())
    with np.load(next(folder.glob('*.npz'))) as z:
        return manifest, {k: z[k] for k in z.files}


def write(folder, manifest, arrays, name, renew=True):
    folder.mkdir(parents=True)
    np.savez(folder / name, **arrays)
    if renew:
        manifest['artifacts_sha256'] = {name: hash_of((folder / name).read_bytes())}
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    return folder


def changed(source, out, edit, renew=True):
    """A copy of an export after ``edit(manifest, arrays)``."""
    manifest, arrays = read(source)
    edit(manifest, arrays)
    return write(out, manifest, arrays, next(source.glob('*.npz')).name, renew)


def refusals(path, **kw):
    """{check: words} of the checks that refuse an export."""
    try:
        record = tfm.open_artifact(path, strict=False, **kw).checks
    except TFMDataError as exc:                  # no list of arrays: nothing can be opened
        record = exc.record
    return {k: record.checks[k]['detail'] for k in record.refusals}


# ------------------------------------------------------------- good exports

def test_an_eigenvalue_export_opens(good):
    ds = tfm.open_artifact(good.eigenvalue[0])
    manifest, arrays = read(good.eigenvalue[0])
    assert not ds.checks.refused and ds.checks.warnings == []
    assert ds.key == ('openmc-tfm', 'eigenvalue', 1) and ds.producer.role == 'eigenvalue'
    assert ds.producer.time_moments and ds.producer.born_type and ds.n_families == 2
    assert {k: m.n_bins for k, m in ds.meshes.items()} == {'A': 6, 'R1': 12}
    # the prefix of a mesh is taken off the name, and every array is there
    assert sum(len(f.keys) for f in ds.field_list()) == len(arrays) == len(manifest['arrays'])
    for name, mesh, key in (('nu_fission_mom', 'A', 'nu_fission_mom_mean'), ('decay_constant', None,
                            'decay_constant_per_s'), ('bt_delayed_nu_fission_mom', 'R1',
                            'r1_bt_delayed_nu_fission_mom_mean'), ('k_combined', None, 'k_combined_mean')):
        assert np.array_equal(ds.load(name, mesh), arrays[key]), name
    assert ds.field('bt_nu_fission_mom', 'R1').dims == ('born_type', 'moment', 'dest', 'born')
    tfm.require_kinetics(ds)
    p = ds.provenance
    assert (p['seed'], p['statepoint_sha256']) == (1, hash_of((good.root / 'triga1' / 'statepoint.7.h5').read_bytes()))
    assert p['build']['commit_hash_printed'] == hash_of('one')[:9] and p['build']['libopenmc_sha256'] == hash_of('one')
    assert p['cross_sections_sha256'] == hash_of('<cross_sections/>')
    assert p['budget'] == {'n_particles': 500, 'n_batches': 7, 'n_realizations': 4, 'seed': 1, 'n_inactive': 3,
                           'generations_per_batch': 1}
    # the inputs of the run lie in the directory above and are those of the manifest
    assert p['chain_verified'] is True
    compared = ds.checks.checks['provenance_chain']['values']['input_files_compared']
    assert compared == {'export': [], 'above': ['geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml']}


def test_a_time_kernel_opens(good):
    ds = tfm.open_artifact(good.time[0])
    _, arrays = read(good.time[0])
    assert not ds.checks.refused and ds.checks.warnings == [] and ds.producer.role == 'fixed_source'
    assert np.array_equal(ds.load('nu_fission_time', 'A'), arrays['A_mean'])
    assert ds.time_edges['time'].tolist() == EDGES['A'] and ds.time_edges['time_global'].tolist() == EDGES['B']
    assert ds.checks.status('kernel_containment') == 'pass' and ds.checks.status('openmc_arrays') == 'pass'
    with pytest.raises(TFMDataError, match='not an operator source'):
        tfm.require_kinetics(ds)


def test_exports_with_fuel_salt_open(good):
    ds = tfm.open_artifact(good.msre[0])
    assert not ds.checks.refused and ds.checks.warnings == []
    assert ds.checks.status('cylindrical_mesh') == ds.checks.status('mesh_identities') == 'pass'
    assert np.flatnonzero(ds.load('fueled_bins', 'C2', 'value') == 0).tolist() == list(EMPTY)
    k = tfm.open_artifact(good.columns[0])
    assert not k.checks.refused and k.checks.warnings == [] and k.producer.role == 'delayed_columns'
    assert k.load('source_share', 'C2', 'value')[2] == 0.25 and k.load('born_histories', 'C2', 'value')[2] == 500
    values = k.checks.checks['derived_consistency']['values']
    assert values['source_share_sum'] == 1.0 and values['C2.source_bins_without_production'] == []


def one_speed(root, seed, kind='eigenvalue', *more, k=(0.9925, 0.0015)):
    """A run with multigroup cross sections on a mesh of four bins, one delayed family."""
    x = production(seed, 4, families=1)
    mode = 'eigenvalue' if kind == 'eigenvalue' else 'fixed source'
    run = made.Run(root / f'{kind}-{seed}', mode, seed=seed, energy_mode='multi-group').box(2, 4, 1, 1)
    if kind == 'eigenvalue':
        made.add_all(run, 1, made.MAIN | made.BORN, made.samples_of(*table(x, families=1)), 2)
        run.change.append(lambda f: f.create_group('k_combined').__setattr__('value', np.array(k)))
    else:
        x, powers = x.sum(axis=1), np.stack([TIMES ** n for n in range(3)])
        whole = np.einsum('aj,mj->amj', x.sum(axis=(1, 2)), powers)
        run.tally(1, 'bdj', {'nu-fission': ('dbj', x)}, mesh=2, edges=EDGES['B'])
        run.tally(2, 'bdm', {'nu-fission': ('mdb', np.einsum('adbj,mj->amdb', x, powers))}, mesh=2)
        run.tally(3, 'j', {'nu-fission': ('j', whole[:, 0])}, edges=EDGES['B'])
        run.tally(4, 'm', {'nu-fission': ('m', whole.sum(axis=-1))})
        run.tally(5, 'jm', {'nu-fission': ('mj', whole)}, edges=EDGES['B'])
        more = ('--mesh', 'B4', *more)
    inputs(run, b'sites' if mode == 'fixed source' else None)
    (run.folder / 'mgxs.h5').write_bytes(b'cross sections')
    return export(run, 'one-speed-box', run.folder / 'export', *more)


def test_multigroup_exports_open(tmp_path, h5, good):
    openmc = build(tmp_path)[:2]                    # no index of nuclear data: a multigroup run has none
    for kind, role in (('eigenvalue', 'eigenvalue'), ('fixed-source', 'fixed_source')):
        path = one_speed(tmp_path, 5, kind, *openmc)
        ds = tfm.open_artifact(path)
        assert ds.key == ('openmc-tfm', f'multigroup-{kind}', 1) and ds.producer.role == role
        assert ds.checks.warnings == [] and ds.provenance['cross_sections_sha256'] == hash_of(b'cross sections')
        assert ds.n_families == (1 if role == 'eigenvalue' else 6)       # 6: no array of a time kernel has families
    # the exporter makes no columns of a multigroup run, since these have no cylindrical mesh; the form has the kind
    def relabel(m, a):
        m['kind'], m['statepoint_metadata']['energy_mode'] = 'multigroup-fixed-source-columns', 'multi-group'
    ds = tfm.open_artifact(changed(good.columns[0], tmp_path / 'c', relabel))
    assert ds.producer.role == 'delayed_columns' and not ds.checks.refused


def test_runs_of_a_series_of_meshes_open(tmp_path, h5):
    """A run with one of the meshes of the series keeps some arrays under names of their own."""
    fine = table(production(3, 12))
    a, ap = made.samples_of(*made.coarser(*fine, [i // 2 for i in range(12)])), made.samples_of(*fine)
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1).box(4, 2, 3, 2)
    made.add_all(run, 1, made.MAIN | made.BORN | made.BORN_ROWS, a, 1)
    made.add_all(run, 21, made.MAIN | made.BORN | made.BORN_ROWS, ap, 4)
    inputs(run)
    path = export(run, 'triga', tmp_path / 'run' / 'export')
    ds = tfm.open_artifact(path)
    _, arrays = read(path)
    assert not ds.checks.refused and 'ms_a_bt_nu_fission_mean' in arrays and 'ms_ap_mesh_dims' in arrays
    assert np.array_equal(ds.load('bt_nu_fission', 'A'), arrays['ms_a_bt_nu_fission_mean'])
    assert np.array_equal(ds.load('nu_fission_mom', 'Ap'), arrays['ap_nu_fission_mom_mean'])

    def other_dims(m, a):
        a['ms_ap_mesh_dims'][0] += 1
    assert set(refusals(changed(path, tmp_path / 'x', other_dims))) == {'openmc_arrays'}


# ------------------------------------------- an undefined deviation of k

def test_an_undefined_deviation_of_k_is_accepted_with_its_note(tmp_path, h5):
    path = one_speed(tmp_path, 5, k=(0.9925, math.nan))
    ds = tfm.open_artifact(path)
    assert np.isnan(ds.load('k_combined', None, 'std')) and ds.load('k_combined', None) == 0.9925
    assert ds.checks.status('values') == 'warn' and 'zero to roundoff' in ds.checks.checks['values']['detail']
    note = lambda m, x: m['statepoint_metadata'].update(k_combined_note=x)

    def null_only(m, a):
        del m['statepoint_metadata']['k_combined_note']

    def number(m, a):
        m['statepoint_metadata']['k_combined'][1] = 0.0015

    def number_and_no_nan(m, a):
        number(m, a)
        a['k_combined_std'] = np.array(0.0015)

    def another(m, a):
        a['B4_nu_fission_mom_std'][0, 1, 1] = math.nan

    def infinite(m, a):
        a['k_combined_std'] = np.array(math.inf)
    for i, (edit, checks, words) in enumerate((
            (null_only, {'provenance_chain', 'values'}, 'must stand exactly where'),
            (lambda m, a: note(m, ' '), {'provenance_chain'}, 'null, NaN, or infinite'),
            (lambda m, a: note(m, 3), {'provenance_chain', 'values'}, 'null, NaN, or infinite'),
            (number, {'provenance_chain', 'values', 'derived_consistency'}, 'must stand exactly where'),
            (number_and_no_nan, {'provenance_chain'}, 'must stand exactly where'),
            (another, {'values'}, 'B4_nu_fission_mom_std: non-finite'),
            (infinite, {'values', 'derived_consistency'}, 'k_combined_std: non-finite'))):
        got = refusals(changed(path, tmp_path / f'x{i}', edit))
        assert set(got) == checks and any(words in v for v in got.values()), (i, got)


# ------------------------------------------------ one refusal for each check

def put(path, value):
    """Set an entry of the manifest, named by its keys with ``/`` between them."""
    def edit(manifest, arrays):
        *way, last = path.split('/')
        for k in way:
            manifest = manifest[k]
        manifest[last] = value
    return edit


def drop(path):
    def edit(manifest, arrays):
        *way, last = path.split('/')
        for k in way:
            manifest = manifest[k]
        del manifest[last]
    return edit


def scale(name, factor, index=...):
    """Multiply one array, or a part of it."""
    def edit(manifest, arrays):
        arrays[name] = np.array(arrays[name])
        arrays[name][index] *= factor
    return edit


def assign(name, index, value):
    def edit(manifest, arrays):
        arrays[name][index] = value
    return edit


def exchange(name, i=1, j=2):
    """Exchange two places of an array along its first axis."""
    def edit(manifest, arrays):
        arrays[name][[i, j]] = arrays[name][[j, i]]
    return edit


def both(*edits):
    def edit(manifest, arrays):
        for e in edits:
            e(manifest, arrays)
    return edit


def rename(old, new):
    def edit(manifest, arrays):
        arrays[new], manifest['arrays'][new] = arrays.pop(old), manifest['arrays'].pop(old)
    return edit


CHAIN, ARRAYS, DERIVED = 'provenance_chain', 'openmc_arrays', 'derived_consistency'
LIST = 'producer_registered'             # what an export can be used for follows from its list of arrays
META = 'statepoint_metadata'
MORE, LESS = 1 + 1e-6, 1 - 1e-6
# name: (good export, change, the checks that refuse it, words of the first)
CHANGES = {
    # the manifest agrees with itself
    'run mode': ('small', put(f'{META}/run_mode', 'fixed source'), [CHAIN], 'the run mode is'),
    'run mode of a kernel': ('time', put(f'{META}/run_mode', 'eigenvalue'), [CHAIN], 'the run mode is'),
    'energy mode': ('small', put(f'{META}/energy_mode', 'multi-group'), [CHAIN], 'the energy mode is'),
    'energy mode missing': ('time', put(f'{META}/energy_mode', 'none'), [CHAIN], 'the energy mode is'),
    'multigroup by name only': ('small', put('kind', 'multigroup-eigenvalue'), [CHAIN], 'the energy mode is'),
    'histories': ('small', put('histories', 3500), [CHAIN], 'is not particles x realizations'),
    'histories of a kernel': ('time', put('histories', 2001), [CHAIN], 'x generations = 2000'),
    'generations': ('small', put(f'{META}/generations_per_batch', 2), [CHAIN], 'x generations = 4000'),
    'particles': ('time', put(f'{META}/n_particles', 0), [CHAIN], 'not positive integers'),
    'seed': ('time', put(f'{META}/seed', True), [CHAIN], 'not positive integers'),
    'more realizations than batches': ('time', put(f'{META}/n_batches', 3), [CHAIN], '4 realizations in 3 batches'),
    'a null for a number': ('small', put('summary/cells', None), [CHAIN], "('summary.cells', None)"),
    'infinite': ('time', put('summary/cells', math.inf), [CHAIN], "('summary.cells', inf)"),
    'NaN': ('time', put('summary/cells', math.nan), [CHAIN], "('summary.cells', nan)"),
    'k is one number': ('small', put(f'{META}/k_combined', [0.9925]), [CHAIN, DERIVED], 'not a mean and a'),
    'k is null': ('small', put(f'{META}/k_combined', [None, 0.0015]), [CHAIN, DERIVED], 'k_combined.0'),
    'NaN beside an undefined deviation of k': (
        'small', both(put(f'{META}/k_combined_note', 'zero to roundoff'),
                           put(f'{META}/k_combined', [0.9925, None]), assign('k_combined_std', (), math.nan),
                           assign('nu_fission_global_std', (), math.nan)),
        ['values'], 'nu_fission_global_std: non-finite'),
    'a note for a number': ('small', put(f'{META}/k_combined_note', 'NaN'), [CHAIN], 'must stand exactly where'),
    'sha256 of the state point': ('small', put('statepoint/sha256', 'ab'), [CHAIN], "sha256: ['statepoint."),
    'sha256 of the summary': ('small', put('summary/sha256', 'A' * 64), [CHAIN], "sha256: ['summary."),
    'sha256 of an input': ('time', put('inputs_sha256/source.h5', 'x' * 64), [CHAIN], 'inputs_sha256.source.h5'),
    'sha256 of the library': ('time', put('openmc/library_sha256', 'one'), [CHAIN], 'openmc.library_sha256'),
    'sha256 of the volumes': ('msre', put('volumes/sha256', None), [CHAIN], "['volumes.sha256']"),
    'no metadata': ('time', drop(META), [CHAIN], f'{META} is missing'),
    'no list of inputs': ('time', drop('inputs_sha256'), [CHAIN], 'inputs_sha256 is missing'),
    'no build': ('time', drop('openmc'), [CHAIN], 'openmc is missing'),
    # what the exporter recorded of its own sums
    'a sum above the limit': ('small', put('sum_checks_max_rel/bt_nu_fission', 1.1e-9), ['exporter_self_checks'],
                              'above 1e-09'),
    'a sum without a value': ('time', put('sum_checks_max_rel/hist_B_against_global_moment_0', 'ok'),
                              ['exporter_self_checks'], 'above 1e-09'),
    'another limit': ('small', put('sum_checks_limit', 1e-6), ['exporter_self_checks'], 'is not 1e-09'),
    'exchanged columns of one coarse bin': (
        'columns', both(*(exchange(f'C2_column_{k}', 0, 3)
                          for k in ('nu_fission_mean', 'nu_fission_std', 'rel_error'))),
        [ARRAYS], 'C2.column_nu_fission'),
    'no sums': ('columns', drop('sum_checks_max_rel'), ['exporter_self_checks'], 'sum_checks_max_rel is missing'),
    **{f'nothing compared, {k}': (k, put('sum_checks_max_rel', {}), ['exporter_self_checks'],
                                  'sum_checks_max_rel is empty') for k in ('eigenvalue', 'time', 'columns', 'msre')},
    'a negative sum': ('small', put('sum_checks_max_rel/bt_nu_fission', -1e-12), ['exporter_self_checks'],
                       'above 1e-09'),
    'sha256 of the geometry': ('time', put('model_parts_sha256/geometry', 'ab'), [CHAIN],
                               'model_parts_sha256.geometry'),
    'sha256 of the materials': ('time', put('model_parts_sha256/materials', None), [CHAIN],
                                'model_parts_sha256.materials'),
    # fixed texts
    'normalization': ('columns', put('normalization_basis', 'per source particle'), ['fixed_strings'], 'expected'),
    'normalization of another kind': ('time', put('normalization_basis', openmc_export.KINDS['eigenvalue'][3]),
                                      ['fixed_strings'], 'normalization_basis = '),
    'convention': ('small', put('convention', 'exp(-i omega t)'), ['fixed_strings'], 'convention = '),
    'birth types': ('small', put('born_type', '0 = all'), ['fixed_strings'], 'born_type = '),
    'moments': ('small', put('moment', 'n = 1, 2, 3'), ['fixed_strings'], 'moment = '),
    'order of the bins': ('msre', put('mesh_bin_order', openmc_export.FLAT_INDEX), ['fixed_strings'],
                          'mesh_bin_order = '),
    'order of the bins of a mesh': ('eigenvalue', put('meshes/R1/flat_index', 'z fastest'), ['fixed_strings'],
                                    'meshes.R1.flat_index = '),
    # the list of the arrays, and the arrays against one another
    'listed type': ('small', put('arrays/nu_fission_mom_mean/dtype', 'float32'), [ARRAYS], 'the manifest says'),
    'listed shape': ('time', put('arrays/A_std/shape', [6, 3, 6]), [ARRAYS], 'the manifest says'),
    'row sums': ('eigenvalue', scale('nu_fission_rowmom_mean', MORE, 0), [ARRAYS], 'A.nu_fission_rowmom'),
    'prompt row sums': ('eigenvalue', scale('prompt_nu_fission_rowmom_mean', MORE, (0, 2)), [ARRAYS],
                        'A.prompt_nu_fission_rowmom'),
    'rows by birth type': ('eigenvalue', scale('bt_nu_fission_rowmom_mean', MORE, (slice(None), 1)), [ARRAYS],
                           'A.bt_nu_fission_rowmom_1'),
    'rows of exchanged birth types': ('eigenvalue', exchange('bt_prompt_nu_fission_rowmom_mean'),
                                      [ARRAYS], 'A.bt_prompt_nu_fission_rowmom_0_type_1'),
    'all bins': ('small', scale('nu_fission_global_mean', LESS), [ARRAYS], 'A.all_bins_against_no_mesh'),
    'all bins, delayed': ('small', both(scale('delayed_nu_fission_global_mean', LESS),
                                             scale('decay_rate_mean', LESS)), [ARRAYS],
                          'A.delayed_all_bins_against_no_mesh: the sum over the bins exceeds the whole by 1e-06'),
    'moment 0 of the columns': ('columns', scale('C2_prompt_nu_fission_mom_mean', MORE), [ARRAYS],
                                'C2.prompt_nu_fission_moment_0'),
    'moment 0 of the absorption': ('columns', scale('C2_absorption_mean', MORE), [ARRAYS], 'C2.absorption_moment_0'),
    'all columns': ('columns', scale('nu_fission_global_mean', LESS), [ARRAYS], 'C2.all_bins_against_no_mesh'),
    'moments in the time bins': ('time', scale('time_bin_moments_B_mean', MORE, 2), [ARRAYS],
                                 'time_bin_moments_B_2_against_global_moments'),
    'production in the time bins': ('time', scale('time_bin_moments_B_mean', MORE, 0), [ARRAYS],
                                    'time_bin_moments_B_against_hist_B'),
    'sum over the time bins': ('time', both(scale('hist_B_mean', MORE), scale('time_bin_moments_B_mean', MORE, 0)),
                               [ARRAYS, 'kernel_containment'], 'hist_B_against_global_moments'),
    # derived arrays
    'birth fraction': ('eigenvalue', exchange('r1_birth_fraction'), ['stationarity'], 'R1: birth fraction differs'),
    'births by type': ('msre', exchange('C1_bt_birth_fraction'), ['stationarity', DERIVED],
                       'C1: bt_birth_fraction differs'),
    'deviation of k': ('small', assign('k_combined_std', (), 0.0016), [DERIVED], 'is not that of the manifest'),
    'share of the delayed births': ('small', put('born_type_statistics/A/delayed_birth_fraction', 0.2501),
                                    [DERIVED], 'born_type_statistics.A'),
    'number of columns by status': ('eigenvalue', put('born_type_statistics/R1/columns_by_status/1', 35), [DERIVED],
                                    'born_type_statistics.R1'),
    'no share of the delayed births': ('eigenvalue', drop('born_type_statistics/R1/delayed_birth_fraction'), [DERIVED],
                                       'born_type_statistics.R1'),
    'sum of the shares': ('columns', both(scale('C2_source_share', MORE), scale('C2_born_histories', MORE),
                                          scale('C1_source_share', MORE), scale('C1_born_histories', MORE)),
                          [DERIVED], 'the source shares add up to 1.0000'),
    'shares of the coarse mesh': ('columns', both(exchange('C1_source_share', i=0), exchange('C1_born_histories', i=0)),
                                  [DERIVED], 'C1: source_share is not that of mesh C2'),
    'histories of a column': ('columns', scale('C2_born_histories', MORE, 3), [DERIVED],
                              'C2: born_histories is not source_share x histories'),
    'production from a bin without a source': (
        'columns', both(assign('C2_absorption_mean', (3, 1), 0.5), assign('C2_absorption_mom_mean', (0, 3, 1), 0.5)),
        [DERIVED, 'mesh_identities'], 'C2: absorption has 1 columns without a source'),
    'sum over the birth types': ('small', scale('bt_nu_fission_mean', 1 + 2e-9),
                       [ARRAYS, 'born_type_consistency', DERIVED, 'stationarity'],
                       'A.bt_nu_fission: the sums differ'),
    'a marked bin without a source': ('columns', assign('C2_source_bins', 1, 1), [DERIVED], 'C2: source_bins does not'),
    'a source that is not marked': ('columns', assign('C1_source_bins', 2, 0), [DERIVED], 'C1: source_bins does not'),
    'relative error of a column': ('columns', scale('C1_column_rel_error', MORE), [DERIVED],
                                   'C1: column_rel_error differs'),
    'an empty column marked with 0': ('columns', assign('C2_column_rel_error', 1, 0.0), [DERIVED],
                                      'C2: column_rel_error differs'),
    # volumes on the cylindrical meshes
    'fuel in an empty bin': ('msre', assign('C2_fueled_bins', 5, 1), ['cylindrical_mesh'], 'C2: fueled_bins differs'),
    'no fuel in a coarse bin': ('msre', assign('C1_fueled_bins', 3, 0), ['cylindrical_mesh', 'mesh_identities'],
                                'C1: fueled_bins differs'),
    'volumes of the bins': ('msre', scale('C2_bin_volume_cm3', 1 + 1e-5), ['cylindrical_mesh'], 'C2: bin volumes'),
    'more salt than volume': ('msre', scale('C1_salt_volume_cm3', 2.001), ['cylindrical_mesh'],
                              'C1: salt volume exceeds'),
    'a source without fuel': ('columns', both(assign('C2_fueled_bins', 0, 0), assign('C2_salt_volume_cm3', 0, 0.0)),
                              [DERIVED, 'mesh_identities'], 'C2: 1 source bins hold no fuel'),
    'the two meshes': ('msre', scale('C1_delayed_nu_fission_mom_mean', MORE, 1), ['mesh_identities'],
                       'C2 aggregated over the C1 bins'),
    # names, axes, families
    'an array that the form does not have': ('eigenvalue', rename('nu_fission_tl_mean', 'nu_fission_track_mean'),
                                             [LIST], "'nu_fission_track_mean' is not one of an export"),
    'an array of a mesh that is not there': ('eigenvalue', rename('r1_nu_fission_mom_mean', 'r2_nu_fission_mom_mean'),
                                             [LIST], "'r2_nu_fission_mom_mean' is not one of"),
    'half of a tally that is not listed': ('eigenvalue', drop('arrays/inverse_velocity_std'), [ARRAYS],
                                          'the manifest says None'),
    'a tally that is not listed': ('eigenvalue', both(drop('arrays/inverse_velocity_std'),
                                                      drop('arrays/inverse_velocity_mean')), ['layout'],
                                   "unexpected keys ['inverse_velocity_mean', 'inverse_velocity_std']"),
    'an array that is missing': ('time', lambda m, a: a.pop('M_std'), ['layout'], "missing keys ['M_std']"),
    'one array under two names': ('eigenvalue', rename('nu_fission_tl_mean', 'ms_a_nu_fission_mom_mean'),
                                  [LIST], 'are both nu_fission_mom on mesh A'),
    'axes': ('small', put('axes/nu_fission_mom', ['moment', 'born', 'dest']), [LIST], 'axes of nu_fission_mom'),
    'no axes of an array': ('columns', drop('axes/C2_column_nu_fission'), [LIST], 'axes of C2_column_nu_fission'),
    'axes of a kernel': ('time', put('axes/A', ['dest', 'time_bin', 'born']), [LIST], 'axes of A'),
    'families': ('small', put('delayed_families', 3), ['layout'], 'shape (3, 6, 6, 2), expected (3, 6, 6, 3)'),
    'no families': ('small', put('delayed_families', None), [LIST], 'delayed_families is null'),
    'too many families': ('small', put('delayed_families', 9), ['layout'], 'not an integer 1..8'),
    'bins of a mesh': ('small', put('meshes/A/n_bins', 7), ['layout'], 'n_bins 7 is not 6'),
    'corner of a mesh': ('small', put('meshes/A/upper_right', [1.0, 2.0, 6.0]), ['layout'], 'mesh_upper_right'),
    'mesh of a kernel': ('time', put('mesh_key', 'R1'), [LIST], "mesh_key 'R1' is none of the meshes ['A']"),
    'name of a mesh': ('eigenvalue', put('meshes/R1/key', 'A'), [LIST], "mesh 'R1' without its key or its prefix"),
    'one prefix for two meshes': ('eigenvalue', put('meshes/R1/prefix', ''), [LIST], 'share the prefix'),
}


@pytest.mark.parametrize('name', CHANGES)
def test_a_changed_export_is_refused_by_the_check_of_that_name(good, tmp_path, name):
    source, edit, checks, words = CHANGES[name]
    got = refusals(changed(getattr(good, source)[0], tmp_path / 'x', edit))
    assert sorted(got) == sorted(checks), got
    assert words in got[checks[0]], got


def test_another_version_or_kind_is_refused(good, tmp_path):
    for i, (edit, words) in enumerate((
            (put('version', 2), 'version 2: this package reads version 1'),
            (put('version', True), 'version True: this package reads version 1'),
            (drop('version'), 'version None'), (put('kind', 'eigenvalues'), "unknown kind 'eigenvalues'"),
            (put('kind', None), 'unknown kind None'), (put('kind', 'multigroup-'), "unknown kind 'multigroup-'"),
            (put('kind', 'multigroup-multigroup-eigenvalue'), 'unknown kind'))):
        path = changed(good.small[0], tmp_path / str(i), edit)
        with pytest.raises(TFMDataError, match=words) as exc:
            tfm.open_artifact(path, strict=False)
        assert exc.value.record.refusals == [LIST]


def test_the_sha256_of_the_arrays_is_compared(good, tmp_path):
    source, name = good.eigenvalue[0], NPZ['eigenvalue']
    other = refusals(changed(source, tmp_path / 'a', scale('inverse_velocity_mean', MORE), renew=False))
    assert set(other) == {'integrity'} and 'differs from the manifest' in other['integrity']
    more = lambda m, a: m['artifacts_sha256'].update({'more.npz': 'ab'})
    for i, edit in enumerate((more, put('artifacts_sha256', {}), drop('artifacts_sha256'))):
        path = tmp_path / str(i)
        shutil.copytree(source, path)
        manifest = json.loads((path / 'manifest.json').read_text())
        edit(manifest, None)
        (path / 'manifest.json').write_text(json.dumps(manifest))
        got = refusals(path)
        assert set(got) == {'integrity'} and f'not {name} alone' in got['integrity']
    pin = hash_of((source / name).read_bytes())
    assert refusals(source, pin=pin) == {}
    assert 'differs from the pin' in refusals(source, pin='0' * 64)['integrity']
    (path / name).unlink()
    assert 'integrity' in refusals(path)


def test_input_files_beside_the_export_are_those_of_the_run(good, tmp_path):
    """In the directory of the export every file with the name of an input counts; in the directory above only when one
    of the files there is that of the run."""
    run = tmp_path / 'run'
    shutil.copytree(good.time[0].parent, run)
    assert refusals(run / 'export') == {}
    (run / 'source.h5').write_bytes(b'other sites')
    got = refusals(run / 'export')
    assert set(got) == {CHAIN} and 'source.h5 is not the file of the run' in got[CHAIN]
    for name in ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml'):
        (run / name).write_text('of another run')
    ds = tfm.open_artifact(run / 'export')
    assert ds.provenance['chain_verified'] is False                  # nothing above belongs to it
    shutil.copy(run / 'source.h5', run / 'export')
    assert 'export/source.h5 is not the file' in refusals(run / 'export')[CHAIN]
    (run / 'export' / 'source.h5').write_bytes(b'sites')
    ds = tfm.open_artifact(run / 'export')
    assert ds.checks.checks[CHAIN]['values']['input_files_compared'] == {'export': ['source.h5']}
    assert ds.provenance['chain_verified'] is False                  # four inputs were not seen


def test_limits_of_the_sums(good, tmp_path, h5):
    """1e-9 for sums over events, 1e-12 for a kernel over its time bins, 1e-9 there with multigroup data, and a last
    bit for a sum that another processor may round otherwise."""
    for i, (rel, refused) in enumerate(((0.5e-9, False), (2e-9, True))):
        got = refusals(changed(good.eigenvalue[0], tmp_path / f'a{i}', scale('nu_fission_rowmom_mean', 1 + rel)))
        assert (ARRAYS in got) == refused
        got = refusals(changed(good.eigenvalue[0], tmp_path / f'b{i}', put('sum_checks_max_rel/bt_nu_fission', rel)))
        assert ('exporter_self_checks' in got) == refused
    path = one_speed(tmp_path, 6, 'fixed-source')
    scaled = lambda rel: scale('A_mean', 1 + rel)
    assert refusals(changed(path, tmp_path / 'm1', scaled(1e-10))) == {}
    assert set(refusals(changed(path, tmp_path / 'm2', scaled(2e-9)))) == {'kernel_containment'}
    assert set(refusals(changed(good.time[0], tmp_path / 'c', scaled(1e-10)))) == {'kernel_containment'}
    share = 'born_type_statistics/A/delayed_birth_fraction'
    listed = read(good.eigenvalue[0])[0]['born_type_statistics']['A']['delayed_birth_fraction']
    assert refusals(changed(good.eigenvalue[0], tmp_path / 'd', put(share, float(np.nextafter(listed, 1))))) == {}
    assert set(refusals(changed(good.eigenvalue[0], tmp_path / 'e', put(share, listed * (1 + 1e-12))))) == {DERIVED}


# ------------------------------------------------------- what is not recorded

def test_a_build_that_is_not_recorded_is_a_warning_and_no_set(tmp_path, h5):
    """One export opens and says what is missing; several cannot be shown to come from one build."""
    for seed in (1, 2, 3):
        triga(tmp_path, seed, '--cross-sections', build(tmp_path)[3], small=True)
    sets = [tfm.open_artifact(tmp_path / f'small{s}' / 'export') for s in (1, 2, 3)]
    check = sets[0].checks.checks[CHAIN]
    assert sets[0].checks.warnings == [CHAIN] and check['status'] == 'warn'
    assert check['detail'] == 'not recorded: commit, library_sha256 (options of the exporter)'
    with pytest.raises(TFMDataError, match='does not say which one ran') as exc:
        tfm.check_replicas(sets)
    assert exc.value.record.refusals == ['compatibility_build']


def test_each_missing_part_of_the_build_is_named(good, tmp_path, h5):
    for i, (key, name) in enumerate((('commit', 'commit'), ('library_sha256', 'library_sha256'),
                                     ('cross_sections_sha256', 'cross_sections_sha256'))):
        ds = tfm.open_artifact(changed(good.time[0], tmp_path / str(i), put(f'openmc/{key}', None)))
        assert ds.checks.warnings == [CHAIN] and f'not recorded: {name} (' in ds.checks.checks[CHAIN]['detail']
    ds = tfm.open_artifact(one_speed(tmp_path, 5))              # a multigroup run reads no index of nuclear data
    assert ds.checks.checks[CHAIN]['detail'].startswith('not recorded: commit, library_sha256 (')


# ---------------------------------------------------------------------- sets

once = functools.lru_cache(maxsize=None)(tfm.open_artifact)      # a set only reads its exports


def opened(paths, tmp_path, edit=None, which=-1):
    """The exports, one of them changed."""
    paths = list(paths)
    if edit is not None:
        # each export under a name of its own
        name = f'changed-{len(list(tmp_path.iterdir()))}'
        paths[which] = changed(paths[which], tmp_path / name / 'export', edit)
    return [once(p) for p in paths]


def why(function, *args, **kw):
    """The checks of a set that refuse it, with their words; {} when it is accepted."""
    try:
        function(*args, **kw)
    except TFMDataError as exc:
        return {k: exc.record.checks[k]['detail'] for k in exc.record.refusals}
    return {}


def test_runs_of_one_model_and_one_build_are_a_set(good, tmp_path):
    record = tfm.check_replicas(opened(good.eigenvalue, tmp_path))
    assert not record.refused and record.warnings == []
    assert record.checks['compatibility_build']['values']['mode'] == 'equal'
    assert record.status('replica_inputs') == record.status('compatibility_deck_sha256') == 'pass'
    # a build that prints no commit is known by its library
    sets = [tfm.open_artifact(changed(p, tmp_path / str(i), put('openmc/commit', None)))
            for i, p in enumerate(good.small)]
    assert why(tfm.check_replicas, sets) == {}


@pytest.mark.parametrize('edit, check, words', [
    (put('openmc/commit', 'abcdef012'), 'compatibility_build', 'more than one OpenMC build'),
    (put('openmc/library_sha256', '1' * 64), 'compatibility_build', 'more than one OpenMC build'),
    (put('openmc/library_sha256', None), 'compatibility_build', 'does not say which one ran'),
    (put('openmc/cross_sections_sha256', '1' * 64), 'compatibility_cross_sections_sha256', 'differs across inputs'),
    (put('inputs_sha256/geometry.xml', '1' * 64), 'compatibility_deck_sha256', 'differs across inputs'),
    (put('inputs_sha256/materials.xml', '1' * 64), 'compatibility_deck_sha256', 'differs across inputs'),
    (put('inputs_sha256/tallies.xml', '1' * 64), 'replica_inputs', 'tallies.xml differ'),
    (drop('inputs_sha256/tallies.xml'), 'replica_inputs', 'tallies.xml differ'),
    (put('model', 'another'), 'replica_inputs', 'model differ'),
    (put('summary/cells', 6), 'replica_inputs', 'summary.cells differ'),
    (put('summary/materials', 4), 'replica_inputs', 'summary.materials differ'),
    (put(f'{META}/openmc_version', [0, 16, 2]), 'replica_inputs', 'openmc_version differ'),
    (put('model_parts_sha256/geometry', '1' * 64), 'compatibility_deck_sha256', None),
    (put('ifp_generations', 5), 'replica_inputs', 'ifp_generations differ'),
    (put(f'{META}/secondary_birth_inheritance', True), 'replica_inputs', 'secondary_birth_inheritance differ'),
    (put(f'{META}/seed', 1), 'replica_independence', 'seeds not distinct'),
    (put('statepoint/sha256', None), 'inputs', ''),
    (both(put(f'{META}/n_particles', 1000), put('histories', 4000)), 'replica_independence', 'budgets differ'),
    (both(put('meshes/A/upper_right', [1.0, 2.0, 6.0]), assign('mesh_upper_right', 2, 6.0)), 'compatibility_mesh',
     'meshes differ'),
], ids=['commit', 'library', 'library unknown', 'nuclear data', 'geometry', 'materials', 'tallies', 'tallies unknown',
        'model', 'cells', 'materials count', 'OpenMC version', 'elements beside the files', 'generations',
        'birth inheritance', 'seed', 'state point', 'budget', 'mesh'])
def test_unlike_runs_are_no_set(good, tmp_path, edit, check, words):
    if check == 'inputs':                   # refused already when it is opened
        with pytest.raises(TFMDataError, match='not a sha256'):
            opened(good.small, tmp_path, edit)
        return
    got = why(tfm.check_replicas, opened(good.small, tmp_path, edit))
    if words is None:                       # separate files decide while every export names them
        assert got == {}
        return
    assert set(got) == {check} and words in got[check], got


def test_one_state_point_counts_once(good, tmp_path):
    first = read(good.small[0])[0]['statepoint']['sha256']
    got = why(tfm.check_replicas, opened(good.small, tmp_path, put('statepoint/sha256', first)))
    assert set(got) == {'replica_independence'} and 'statepoint' in got['replica_independence']


def test_volumes_of_a_set_agree(good, tmp_path):
    got = why(tfm.check_replicas, opened(good.msre, tmp_path, put('volumes/sha256', '1' * 64)))
    assert set(got) == {'replica_inputs'} and 'volumes differ' in got['replica_inputs']


def test_the_cross_sections_of_multigroup_runs_agree(tmp_path, h5):
    sets = [tfm.open_artifact(one_speed(tmp_path, s, 'eigenvalue', *build(tmp_path)[:2])) for s in (1, 2, 3)]
    assert why(tfm.check_replicas, sets) == {}
    got = why(tfm.check_replicas, opened([d.root for d in sets], tmp_path, put('inputs_sha256/mgxs.h5', '1' * 64)))
    assert set(got) == {'compatibility_deck_sha256', 'compatibility_cross_sections_sha256'}


@pytest.mark.parametrize('parts', [True, False, 'geometry'], ids=['with the elements', 'older export', 'geometry only'])
def test_a_run_from_one_input_file_is_compared_by_its_elements(good, tmp_path, parts):
    """model.xml also holds the seed, so its sha256 says nothing about the model: the geometry and the materials in it
    are compared. An export without their sha256 is not verified, and the record says so."""
    def one_file(m, a):
        m['inputs_sha256'] = {'model.xml': hash_of(str(m[META]['seed']))}
        if not parts:
            del m['model_parts_sha256']
        elif parts == 'geometry':
            del m['model_parts_sha256']['materials']
    sets = [tfm.open_artifact(changed(p, tmp_path / str(i), one_file)) for i, p in enumerate(good.small)]
    record = tfm.check_replicas(sets)
    assert record.warnings == ([] if parts is True else ['compatibility_deck_sha256'])
    assert record.status('compatibility_deck_sha256') == ('pass' if parts is True else 'warn')
    assert sets[0].provenance['deck_sha256'] is None and not record.refused


@pytest.mark.parametrize('other', [False, True], ids=['one model', 'files that differ'])
def test_files_that_are_known_to_differ_decide_over_the_elements(good, tmp_path, other):
    """Two runs name files and no elements, three come from model.xml and name the same elements: more exports name
    elements, but a difference between files is not set aside."""
    def made_of(k, files):
        def edit(m, a):
            m[META]['seed'], m['statepoint']['sha256'] = k + 1, str(k) * 64
            if files:
                del m['model_parts_sha256']
                if other and k == 1:
                    m['inputs_sha256']['geometry.xml'] = '1' * 64
            else:
                m['inputs_sha256'] = {'model.xml': str(k) * 64, 'tallies.xml': m['inputs_sha256']['tallies.xml']}
        return edit
    sets = [tfm.open_artifact(changed(good.small[0], tmp_path / str(k), made_of(k, k < 2))) for k in range(5)]
    got = why(tfm.check_replicas, sets)
    assert sorted(got) == (['compatibility_deck_sha256'] if other else []), got


def one_file(text):
    return text


def denser(text):
    assert '<material id="0"/>' in text
    return text.replace('<material id="0"/>', '<material id="0"><density value="2.5" units="g/cm3"/></material>')


@pytest.fixture(scope='module')
def single(good):
    """Two seeds of one model, each from a single model.xml."""
    root = good.root / 'single'
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', H5PY)
        return [triga(root, s, *build(good.root), small=True, single=one_file) for s in (1, 2)]


def third(good, folder, **kw):
    return triga(folder, 3, *build(good.root), small=True, **{'single': one_file, **kw})


def test_seeds_from_single_model_files_are_a_set(good, single, tmp_path, h5):
    paths = [*single, third(good, tmp_path)]
    manifests = [read(p)[0] for p in paths]
    assert len({m['inputs_sha256']['model.xml'] for m in manifests}) == 3        # the seed is in the file
    assert all(list(m['inputs_sha256']) == ['model.xml'] for m in manifests)
    assert manifests[0]['model_parts_sha256'] == manifests[1]['model_parts_sha256'] \
        == manifests[2]['model_parts_sha256']                                   # and in neither of the two elements
    record = tfm.check_replicas([tfm.open_artifact(p) for p in paths])
    assert not record.refused and record.warnings == []
    assert record.status('compatibility_deck_sha256') == record.status('replica_inputs') == 'pass'


DECK_CHECK, BOTH = ['compatibility_deck_sha256'], ['compatibility_deck_sha256', 'replica_inputs']


@pytest.mark.parametrize('other, part, checks', [
    ({'surfaces': {1: [4.0], 2: [0.1, -2.5, 0.3001]}}, 'geometry', DECK_CHECK),
    ({'single': denser}, 'materials', DECK_CHECK),
    ({'cells': range(11, 17)}, 'geometry', BOTH),
    ({'materials': range(4)}, 'materials', BOTH),
    ({'version': [0, 16, 2]}, None, ['replica_inputs']),
], ids=['moved surface', 'another density', 'one more cell', 'one more material', 'another OpenMC'])
def test_a_seed_of_another_model_from_a_single_file_is_refused(good, single, tmp_path, h5, other, part, checks):
    path = third(good, tmp_path, **other)
    ours, theirs = read(single[0])[0]['model_parts_sha256'], read(path)[0]['model_parts_sha256']
    assert {k for k in ('geometry', 'materials') if ours[k] != theirs[k]} == ({part} if part else set())
    got = why(tfm.check_replicas, [once(p) for p in single] + [tfm.open_artifact(path)])
    assert sorted(got) == checks, got


@pytest.mark.parametrize('named', [{}, {'other.xml': '1' * 64}], ids=['no file', 'no input of the model'])
def test_the_chain_is_not_verified_for_a_manifest_that_names_no_input(good, tmp_path, named):
    ds = tfm.open_artifact(changed(good.small[0], tmp_path / 'x', put('inputs_sha256', named)))
    assert ds.provenance['chain_verified'] is False and ds.checks.subject['chain_verified'] is False
    assert ds.checks.checks[CHAIN]['values']['chain_verified'] is False


# ------------------------------------------------------------- sums that the exporter did not compare

def test_an_export_without_sums_to_compare_skips_the_check(tmp_path, h5):
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1)
    made.add_all(run, 1, {'nu_fission': ('db', 'nu-fission')}, made.samples_of(*table(production(4, 6))), 1)
    inputs(run)
    path = export(run, 'triga', tmp_path / 'run' / 'export', *build(tmp_path))
    assert read(path)[0]['sum_checks_max_rel'] == {}
    ds = tfm.open_artifact(path)
    assert not ds.checks.refused and ds.checks.status('exporter_self_checks') == 'skip'


# -------------------------------------------------------- salt with the sample basket, on opening and in the exporter

# share of C1 that is changed, and the refusal; salt is 0.5 of the bin there, and the limit is 1e-6
BASKETS = {'just below the salt': (0.5 * (1 - 2e-6), True), 'at the salt': (0.5 * (1 - 5e-7), False),
           'at the bin': (1 + 5e-7, False), 'just above the bin': (1 + 2e-6, True)}


@pytest.mark.parametrize('name', BASKETS)
def test_an_impossible_salt_volume_with_the_basket_is_refused_on_opening(good, tmp_path, name):
    share, bad = BASKETS[name]
    edit = assign('C1_salt_eq_volume_cm3', 2, share * made.COARSE_VOLUME[2])
    got = refusals(changed(good.msre[0], tmp_path / 'x', edit))
    assert sorted(got) == (['cylindrical_mesh'] if bad else []), got
    if bad:
        assert 'below salt_volume_cm3 or above bin_volume_cm3 in the bins [2]' in got['cylindrical_mesh']


@pytest.mark.parametrize('name', BASKETS)
def test_the_exporter_refuses_an_impossible_salt_volume_with_the_basket(tmp_path, h5, capsys, name):
    share, bad = BASKETS[name]
    run = made.Run(tmp_path / 'run').cylinder(1, made.FINE).cylinder(2, made.COARSE)
    sources = made.samples_of(*table(production(1, 12)))
    made.add_all(run, 1, made.MAIN, sources, 1)
    made.add_all(run, 31, made.MAIN, made.samples_of(*made.coarser(*table(production(1, 12)), made.FINE_TO_COARSE)), 2)
    inputs(run)
    run.write()
    eq = 0.75 * made.COARSE_VOLUME
    eq[2] = share * made.COARSE_VOLUME[2]
    file = made.volumes_file(tmp_path / 'v.npz', C1_salt_eq_volume_cm3=eq)
    capsys.readouterr()
    status = made.TOOL.main(run.arguments('msre', tmp_path / 'out', '--volumes', file))
    assert status == (2 if bad else 0) and (tmp_path / 'out').exists() != bad
    if bad:
        assert 'C1_salt_eq_volume_cm3 is below the salt or above' in capsys.readouterr().err


@pytest.mark.parametrize('array', ['C2_salt_volume_cm3', 'C2_salt_eq_volume_cm3', 'C2_bin_volume_cm3'])
@pytest.mark.parametrize('who', ['every kernel', 'one export'])
def test_the_volumes_of_kernels_and_exports_are_compared(good, tmp_path, array, who):
    """The same sha256 of the volume file, but other numbers: 1e-9 is refused and 1e-13 is not."""
    for i, (rel, bad) in enumerate(((1e-9, True), (1e-13, False))):
        def edit(m, a):
            a[array][3] *= 1 + rel
            if array == 'C2_salt_volume_cm3':             # the basket never holds less than the salt
                a['C2_salt_eq_volume_cm3'][3] = max(a['C2_salt_eq_volume_cm3'][3], a[array][3])
        kernels, replicas = list(good.columns), list(good.msre)
        for k, path in enumerate(kernels if who == 'every kernel' else replicas[-1:]):
            out = changed(path, tmp_path / f'{i}-{k}' / 'export', edit)
            if who == 'every kernel':
                kernels[k] = out
            else:
                replicas[-1] = out
        got = why(bind_columns, [once(p) for p in kernels], [once(p) for p in replicas])
        assert sorted(got) == (['delayed_columns_data'] if bad else []), (rel, got)
        if bad:
            assert f'{array} of ' in got['delayed_columns_data'] and 'is not that of' in got['delayed_columns_data']


# ------------------------------------------------------------------- kernels

def test_time_kernels_are_bound_to_the_runs(good, tmp_path):
    replicas = opened(good.eigenvalue, tmp_path)
    kernels = opened(good.time, tmp_path)
    one = tfm.bind_fixed_source(kernels[0], replicas)
    assert not one.record.refused and max(one.no_kernel_share.values()) == 0
    several = validate.bind_fixed_source_set(kernels, replicas)
    assert several.record.status('kernel_set_source') == 'pass' and len(several.members) == 3
    assert np.allclose(several.kernel.load('nu_fission_mom', 'A'),
                       sum(k.load('nu_fission_mom', 'A') for k in kernels) / 3, rtol=1e-15, atol=0)


@pytest.mark.parametrize('edit, check, words', [
    (put('openmc/commit', 'abcdef012'), 'compatibility_build', 'more than one OpenMC build'),
    (put('openmc/library_sha256', None), 'compatibility_build', 'does not say which one ran'),
    (put('openmc/cross_sections_sha256', '1' * 64), 'compatibility_cross_sections_sha256', 'differs'),
    (put('inputs_sha256/materials.xml', '1' * 64), 'compatibility_deck_sha256', 'differs'),
    (put('model', 'another'), 'kernel_model', 'model differ'),
    (put('summary/cells', 6), 'kernel_model', 'summary.cells differ'),
    (put('summary/materials', 4), 'kernel_model', 'summary.materials differ')],
    ids=['build', 'build unknown', 'nuclear data', 'materials', 'model', 'cells', 'materials count'])
def test_a_time_kernel_of_another_model_or_build_is_not_bound(good, tmp_path, edit, check, words):
    kernel, = opened(good.time[:1], tmp_path, edit)
    got = why(tfm.bind_fixed_source, kernel, opened(good.small, tmp_path))
    assert set(got) == {check} and words in got[check], got


@pytest.mark.parametrize('edit, check', [
    (put('inputs_sha256/source.h5', '1' * 64), 'kernel_set_source'),
    (drop('inputs_sha256/source.h5'), 'kernel_set_source'),
    (put('inputs_sha256/tallies.xml', '1' * 64), 'kernel_set_tally_layout'),
    (put('openmc/library_sha256', '1' * 64), 'kernel_set_build'),
    (put('openmc/library_sha256', None), 'kernel_set_build'),
    (both(put(f'{META}/n_particles', 1000), put('histories', 4000)), 'kernel_set_histories'),
    (put(f'{META}/seed', 11), 'kernel_set_distinct')],
    ids=['source', 'source unknown', 'tallies', 'library', 'library unknown', 'histories', 'seed'])
def test_unlike_time_kernels_are_no_set(good, tmp_path, edit, check):
    got = why(validate.bind_fixed_source_set, opened(good.time, tmp_path, edit), opened(good.small, tmp_path))
    assert set(got) == {check}, got


def test_time_kernels_on_sources_of_their_own_are_pinned(good, tmp_path):
    kernels = [tfm.open_artifact(changed(p, tmp_path / str(i), put('inputs_sha256/source.h5', str(i) * 64)))
               for i, p in enumerate(good.time)]
    replicas, pins = opened(good.small, tmp_path), {f'k{i}': str(i) * 64 for i in range(3)}
    bind = lambda **kw: why(validate.bind_fixed_source_set, kernels, replicas, ids=list(pins), **kw)
    assert set(bind()) == {'kernel_set_source'}
    assert bind(sources='independent', source_pins=pins) == {}
    got = bind(sources='independent', source_pins={**pins, 'k1': '9' * 64})
    assert set(got) == {'kernel_set_source'} and 'differs from its pin' in got['kernel_set_source']


# ------------------------------------------------- one column per source bin

def bind_columns(kernels, replicas, mesh='C2'):
    return validate.bind_delayed_columns(kernels, replicas, mesh=mesh, ids=[f'k{i}' for i in range(len(kernels))])


def test_columns_are_bound_to_the_runs(good, tmp_path):
    kernels, replicas = opened(good.columns, tmp_path), opened(good.msre, tmp_path)
    out = bind_columns(kernels, replicas)
    share = np.array([SOURCES.get(b, 0) for b in range(12)]) / 64
    per_birth = [np.divide(read(p)[1]['C2_nu_fission_mean'], share, out=np.zeros((12, 12)), where=share > 0)
                 for p in good.columns]
    np.testing.assert_allclose(out.columns.columns.sum(axis=0), sum(per_birth) / 2, rtol=1e-14)
    assert out.columns.bins.tolist() == sorted(SOURCES) and out.source_mesh == 'C2'
    # on the coarse mesh the columns of the source bins are averaged with their fuel volumes
    coarse = bind_columns(kernels, replicas, 'C1').columns.columns.sum(axis=0)
    fuel = 0.25 * made.FINE_VOLUME
    inside = [b for b in SOURCES if made.FINE_TO_COARSE[b] == 2]
    into = sum(sum(per_birth)[[d for d in range(12) if made.FINE_TO_COARSE[d] == 1], b].sum() / 2 * fuel[b]
               for b in inside if b != 7) + sum(per_birth)[[2, 5], 7].sum() / 2 * fuel[7]
    assert coarse[1, 2] == pytest.approx(into / sum(fuel[b] for b in inside), rel=1e-13)


@pytest.mark.parametrize('edit, check, words', [
    (put('openmc/library_sha256', '1' * 64), 'delayed_columns_build', 'more than one OpenMC build'),
    (put('openmc/commit', 'abcdef012'), 'delayed_columns_build', 'more than one OpenMC build'),
    (put('openmc/library_sha256', None), 'delayed_columns_build', 'does not say which one ran'),
    (put(f'{META}/secondary_birth_inheritance', False), 'delayed_columns_opt_in', "['k1']"),
    (put(f'{META}/secondary_birth_inheritance', None), 'delayed_columns_opt_in', "['k1']"),
    (put('inputs_sha256/geometry.xml', '1' * 64), 'delayed_columns_data', 'k1: deck_sha256'),
    (put('openmc/cross_sections_sha256', '1' * 64), 'delayed_columns_data', 'k1: cross_sections_sha256'),
    (put('openmc/cross_sections_sha256', None), 'delayed_columns_data', 'k1: cross_sections_sha256 None'),
    (put('volumes/sha256', '1' * 64), 'delayed_columns_data', 'k1: volumes_sha256'),
    (put('model', 'another'), 'delayed_columns_data', 'k1: model another'),
    (put(f'{META}/seed', 21), 'delayed_columns_independence', 'seeds not distinct'),
    (put('inputs_sha256/tallies.xml', '1' * 64), 'delayed_columns_independence', 'tally layouts differ'),
], ids=['library', 'commit', 'build unknown', 'option off', 'option unknown', 'geometry', 'nuclear data',
        'nuclear data unknown', 'volumes', 'model', 'seed', 'tallies'])
def test_columns_of_another_model_or_build_are_not_bound(good, tmp_path, edit, check, words):
    got = why(bind_columns, opened(good.columns, tmp_path, edit), opened(good.msre, tmp_path))
    assert set(got) == {check} and words in got[check], got


def test_columns_need_known_nuclear_data_even_when_no_run_names_them(good, tmp_path):
    edit = put('openmc/cross_sections_sha256', None)
    kernels, replicas = ([tfm.open_artifact(changed(p, tmp_path / p.parent.name, edit)) for p in paths]
                         for paths in (good.columns, good.msre))
    got = why(bind_columns, kernels, replicas)
    assert set(got) == {'delayed_columns_data'} and 'cross_sections_sha256 None' in got['delayed_columns_data']


def test_columns_and_runs_of_two_known_builds_are_not_bound(good, tmp_path):
    kernels = [tfm.open_artifact(changed(p, tmp_path / str(i), put('openmc/library_sha256', '1' * 64)))
               for i, p in enumerate(good.columns)]
    assert set(why(bind_columns, kernels, opened(good.msre, tmp_path))) == {'delayed_columns_build'}


def test_columns_from_unlike_sources_are_no_set(good, tmp_path, h5):
    other = tfm.open_artifact(columns(tmp_path, 23, *build(good.root), strengths={**SOURCES, 0: 4, 9: 8}))
    pair = [tfm.open_artifact(good.columns[0]), other]
    got = why(bind_columns, pair, opened(good.msre, tmp_path))
    assert set(got) == {'delayed_columns_independence'}, got
    assert 'the source shares of the bins differ' in got['delayed_columns_independence']


def test_every_bin_with_births_needs_a_column(good, tmp_path, h5):
    few = {b: s for b, s in SOURCES.items() if b != 9} | {8: 12}
    kernel = tfm.open_artifact(columns(good.root, 24, strengths=few))
    got = why(bind_columns, [kernel], opened(good.msre, tmp_path))
    assert set(got) == {'delayed_columns_coverage'}


def without(name, *also):
    """Leave a tally out, and with it its axes."""
    def edit(manifest, arrays):
        for x in (name, *also):
            for k in [k for k in arrays if k in (x, f'{x}_mean', f'{x}_std')]:
                del arrays[k], manifest['arrays'][k]
            manifest['axes'].pop(x, None)
    return edit


@pytest.mark.parametrize('name, mesh, coarse', [
    ('prompt_nu_fission_mom', 'C2', False), ('delayed_nu_fission_mom', 'C2', False),
    ('nu_fission_mom', 'C2', False), ('delayed_nu_fission', 'C2', False),
    ('salt_eq_volume_cm3', 'C2', True)])
def test_columns_name_the_array_that_they_lack(good, tmp_path, name, mesh, coarse):
    """A sentence, not an error of the program, when a run did not tally what the columns need."""
    kernel, = opened(good.columns[:1], tmp_path, without(f'{mesh}_{name}'))
    replicas = opened(good.msre, tmp_path)
    got = why(bind_columns, [kernel], replicas, 'C1' if coarse else 'C2')
    assert set(got) == {'delayed_columns_inputs'}
    assert f'k0 lacks {name.removesuffix("_cm3")} on mesh {mesh}' in got['delayed_columns_inputs']
    if coarse:                               # not needed on the mesh of the sources
        assert why(bind_columns, [kernel], replicas) == {}


def test_runs_without_births_by_type_or_fuel_salt_take_no_columns(good, tmp_path):
    kernels = opened(good.columns, tmp_path)
    got = why(bind_columns, kernels, opened(good.small, tmp_path), 'C2')
    assert 'delayed_columns_inputs' in got and 'fuel salt' in got['delayed_columns_inputs']
    names = [f'C2_bt_{x}' for x in ('delayed_nu_fission', 'nu_fission', 'prompt_nu_fission', 'birth_fraction',
                                    'transfer_nu_fission', 'column_status', 'column_rel_error')]
    edit = both(without(*names), drop('born_type_statistics/C2'))
    got = why(bind_columns, kernels, opened(good.msre, tmp_path, edit, 0))
    assert 'lacks bt_delayed_nu_fission on mesh C2' in got['delayed_columns_inputs']


# ------------------------------------------------------- cases and commands

def pinned(paths, name):
    return [{'id': f'{name}{i}', 'path': str(p), 'sha256': hash_of(next(p.glob('*.npz')).read_bytes())}
            for i, p in enumerate(paths)]


def case_file(folder, mesh, replicas, operator, **source):
    """A case of ``run_tfm`` on exports: five frequencies, two modes, two detectors."""
    case = {'name': 'made_up', 'description': 'exports of made-up runs',
            'source': {'kind': 'exports', 'mesh': mesh, 'replicas': pinned(replicas, 'seed'), **source},
            'frequency': {'unit': 'rad/s', 'min': 0.1, 'max': 1000.0, 'n_points': 5, 'spacing': 'log'},
            'operator': {'grouping': 'pooled', 'normalization': 'critical', 'delayed_kernel': 'element',
                         'shape_source': 'pooled', **operator},
            'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
            'detectors': [{'id': 'births', 'kind': 'births'}, {'id': 'production', 'kind': 'production'}],
            'verification': {'max_backward_error': 1e-12},
            'reporting': {'statistics': {'pooled_estimate': True, 'loo': True, 'band': {'k_stat': 2.0,
                                         'pooled_bias_above_rad_s': 1000.0}}},
            'outputs': {'dir': '00runs/made_up', 'format': 'npz'}}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'case.yaml'
    path.write_text(yaml.safe_dump(case, sort_keys=False))
    return path


def kernel_arrays(folder):
    npz, = folder.glob('*.npz')
    with np.load(npz) as z:
        return {k: z[k] for k in z.files}


def time_case(folder, good):
    return case_file(folder, 'A', good.small, {'kernel_policy': 'binned_moment>two_moment'},
                     fixed_source={'id': 'kernels', 'mesh': 'A', 'kernel_term': 'jackknife',
                                   'replicas': pinned(good.time, 'time')})


def test_a_build_record_is_refused_where_no_module_reads_it(good, tmp_path, monkeypatch):
    """``source.cluster_build_record`` without the optional module: the case is refused whatever sha256 it gives, and the
    message says what to do; without the key the case is read. With a module, a record of another sha256 is refused."""
    path = time_case(tmp_path / 'case', good)
    case = yaml.safe_load(path.read_text())
    record = tmp_path / 'build.json'
    record.write_text('{}')
    monkeypatch.setattr(readers, 'build_record_pin', lambda: None)
    assert config.load_tfm_case(path)
    for sha in (hash_of(record.read_bytes()), '0' * 64):
        case['source']['cluster_build_record'] = {'path': str(record), 'sha256': sha}
        path.write_text(yaml.safe_dump(case, sort_keys=False))
        with pytest.raises(config.ConfigError, match='optional module that is not part of this installation: leave it out'):
            config.load_tfm_case(path)
    assert run_tfm.main([str(path), '--output-dir', str(tmp_path / 'out')]) == 2
    monkeypatch.setattr(readers, 'build_record_pin', lambda: '1' * 64)
    with pytest.raises(config.ConfigError, match=f'sha256 {"0" * 64} is not the pinned cluster build record {"1" * 64}'):
        config.load_tfm_case(path)
    case['source']['cluster_build_record']['sha256'] = '1' * 64
    path.write_text(yaml.safe_dump(case, sort_keys=False))
    assert config.load_tfm_case(path)


def salt_case(folder, good):
    return case_file(folder, 'C2', good.msre, {'kernel_policy': 'two_moment', 'delayed_columns': {
        'id': 'columns', 'replicas': pinned(good.columns, 'columns')}})


def test_cases_run_on_the_exports(good, tmp_path):
    """Kernels of three runs with those of the time bins or with the columns of the source bins."""
    for name, case, label in (('time', time_case, 'solid_fuel'), ('salt', salt_case, 'msr_static_fuel')):
        out = tmp_path / name / 'out'
        assert run_tfm.main([str(case(tmp_path / name, good)), '--output-dir', str(out)]) == 0
        manifest = json.loads((out / 'manifest.json').read_text())
        assert f'{label}_workflow_verification' in json.dumps(manifest)
        assert all(np.isfinite(v).all() for v in kernel_arrays(out).values() if v.dtype.kind in 'fc')


def test_a_case_with_an_unlike_run_ends_with_2(good, tmp_path, capsys):
    odd = changed(good.small[2], tmp_path / 'odd' / 'export', put('openmc/commit', 'abcdef012'))
    case = case_file(tmp_path / 'case', 'A', [*good.small[:2], odd], {'kernel_policy': 'two_moment'})
    assert run_tfm.main([str(case), '--output-dir', str(tmp_path / 'out')]) == 2
    assert 'more than one OpenMC build' in capsys.readouterr().err


def flow_case(folder, root, export_volumes):
    """A case with the salt at rest: its volumes come from a record that pins the file ``export_volumes``."""
    folder.mkdir(parents=True)
    path = folder / 'volumes.npz'
    shutil.copy(export_volumes, path)
    record = {'kind': run_tfm.VOLUME_RECORD_KIND, 'phase': readers.VOLUME_RECORD_PHASE, 'pass': True,
              'volumes_npz': {'name': path.name, 'sha256': hash_of(path.read_bytes())}}
    (folder / 'volume_record.json').write_text(json.dumps(record))
    flow = {'volume_record': {'path': str(folder), 'sha256': hash_of((folder / 'volume_record.json').read_bytes())},
            'network': {'kind': 'stagnant'}}
    replicas = [root / f'msre{seed}' / 'export' for seed in (1, 2, 3)]
    return case_file(folder, 'C2', replicas, {'kernel_policy': 'two_moment', 'flow': flow})


def test_a_flow_case_takes_the_volumes_of_the_exports(good, tmp_path, h5, capsys):
    """One file of volumes serves the exporter and the flow case when it has the names of both."""
    salt = 0.25 * made.FINE_VOLUME
    salt[1], salt[5] = 0.0, 0.0
    names = {'C2_salt_volume_cm3': salt, 'C2_V11': salt, 'C2_V_salt_eq': salt, 'C2_bin_volume': made.FINE_VOLUME,
             'C2_r_edges': np.array([0.0, 1.0, 2.0, 4.0]), 'C2_z_edges': np.array([0.0, 1.0, 3.0, 4.0, 8.0])}
    made.volumes_file(tmp_path / 'volumes.npz', **names)
    for seed in (1, 2, 3):
        msre(tmp_path, seed)
    case = flow_case(tmp_path / 'case', tmp_path, tmp_path / 'volumes.npz')
    assert run_tfm.main([str(case), '--output-dir', str(tmp_path / 'out')]) == 0
    capsys.readouterr()
    # another file of volumes, though its numbers are the same
    with np.load(tmp_path / 'volumes.npz') as z:
        np.savez(tmp_path / 'other.npz', note=np.zeros(1), **z)
    case = flow_case(tmp_path / 'other', tmp_path, tmp_path / 'other.npz')
    assert run_tfm.main([str(case), '--output-dir', str(tmp_path / 'no')]) == 2
    assert 'mismatched volume pin' in capsys.readouterr().err


# ------------------------------------------------- flow with the volumes of the exports

LOOP = [{'from': 'up', 'to': 'out', 'fraction': 1.0}, {'from': 'out', 'to': 'loop', 'fraction': 1.0},
        {'from': 'loop', 'to': 'up', 'fraction': 1.0}]
MOVING = {'C2': {'kind': 'explicit', 'connections': LOOP, 'loop': {'time_s': 3.0, 'return_fraction': 0.75},
                 'regions': [{'id': 'up', 'kind': 'plug', 'bins': [0, 3, 6, 9], 'times_s': [1.0, 2.0, 1.5, 0.5]},
                             {'id': 'out', 'kind': 'mixed', 'bins': [2, 4, 7, 8, 10, 11], 'residence_s': 4.0}]},
          'C1': {'kind': 'explicit', 'connections': LOOP, 'loop': {'time_s': 2.0, 'return_fraction': 1.0},
                 'regions': [{'id': 'up', 'kind': 'plug', 'bins': [0, 2], 'times_s': [3.0, 2.0]},
                             {'id': 'out', 'kind': 'mixed', 'bins': [1, 3], 'residence_s': 4.0}]}}
AT_REST = {'kind': 'stagnant'}
VESSEL = {'kind': 'msre', 'tau_core_s': 8.0, 'tau_circuit_s': 25.0}
NO_FUEL = {1: 1e-9, 5: 1e-10}        # salt over bin volume in the bins without production: at the limit, and below it
BASKET = {6: 0.375}                  # salt over bin volume with the sample basket; 0.25 without it
FEW = 5e-7                           # the same in bin 7: fuel, though little of it


def salt_volumes():
    """Salt per bin of the fine mesh, without and with the sample basket."""
    share = np.full(12, 0.25)
    share[7] = FEW
    for b, x in NO_FUEL.items():
        share[b] = x
    salt = share * made.FINE_VOLUME
    with_basket = salt.copy()
    for b, x in BASKET.items():
        with_basket[b] = x * made.FINE_VOLUME[b]
    return salt, with_basket


def names_of_both(**change):
    """One file of volumes with the names that the exporter reads and those of a record of volumes."""
    salt, basket = salt_volumes()
    coarse = made.COARSE_VOLUME
    names = {'C2_salt_volume_cm3': salt, 'C2_salt_eq_volume_cm3': basket}
    for mesh, bins, v11, eq, edges in (('C2', made.FINE_VOLUME, salt, basket, made.FINE),
                                       ('C1', coarse, 0.5 * coarse, 0.75 * coarse, made.COARSE)):
        names |= {f'{mesh}_bin_volume': bins, f'{mesh}_V11': v11, f'{mesh}_V_salt_eq': eq,
                  f'{mesh}_r_edges': np.array(edges['r']), f'{mesh}_z_edges': np.array(edges['z'])}
    return names | change


def salty(root, **change):
    """Three runs with fuel salt, exported with one file of volumes."""
    root.mkdir(parents=True, exist_ok=True)
    made.volumes_file(root / 'volumes.npz', **names_of_both(**change))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', H5PY)
        return types.SimpleNamespace(root=root, runs=[msre(root, s) for s in (1, 2, 3)])


@pytest.fixture(scope='module')
def salt(tmp_path_factory):
    return salty(tmp_path_factory.mktemp('salt'))


def record_of(folder, file):
    """The flow key ``volume_record`` for a record beside a copy of ``file``."""
    folder.mkdir(parents=True)
    shutil.copy(file, folder / 'volumes.npz')
    record = {'kind': run_tfm.VOLUME_RECORD_KIND, 'phase': readers.VOLUME_RECORD_PHASE, 'pass': True,
              'volumes_npz': {'name': 'volumes.npz', 'sha256': hash_of((folder / 'volumes.npz').read_bytes())}}
    (folder / 'volume_record.json').write_text(json.dumps(record))
    return {'path': str(folder), 'sha256': hash_of((folder / 'volume_record.json').read_bytes())}


def moving_case(folder, runs, network=None, *, variants=None, coarse=None, record=None, recorded=()):
    """A case with moving salt; ``recorded``: the operators whose flow names the record of volumes."""
    def spec(who, net):
        return {**({'volume_record': record} if who in recorded else {}), 'network': net}
    path = case_file(folder, 'C2', runs, {'kernel_policy': 'two_moment',
                                          'flow': spec('primary', network or MOVING['C2'])})
    case = yaml.safe_load(path.read_text())
    if variants:
        case['variants'] = [{'id': k, 'flow': spec(k, v)} for k, v in variants.items()]
    if coarse:
        case['reporting']['cross_mesh'] = {'id': 'coarse', 'mesh': 'C1', 'modes': ['nu'], 'detectors': ['births'],
                                           'operator': {'kernel_policy': 'two_moment',
                                                        'flow': spec('cross_mesh', coarse)}}
    path.write_text(yaml.safe_dump(case, sort_keys=False))
    return path


def run_case(path, out):
    assert run_tfm.main([str(path), '--output-dir', str(out)]) == 0
    return json.loads((out / 'manifest.json').read_text()), kernel_arrays(out)


def not_run(path, out, capsys):
    """The words with which a case ends, with exit status 2 and nothing written as a result."""
    capsys.readouterr()
    assert run_tfm.main([str(path), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists()
    return capsys.readouterr().err


def unlike(a, b):
    """Names of the arrays that are not the same, bit for bit."""
    assert set(a) == set(b)
    return {k for k in a if a[k].dtype != b[k].dtype or a[k].tobytes() != b[k].tobytes()}


def test_flow_with_the_volumes_of_the_exports_or_of_a_record(salt, tmp_path):
    """The same volumes from both places give the same kernels on both meshes, bit for bit, and the output says where
    they came from."""
    what = dict(variants={'rest': AT_REST}, coarse=MOVING['C1'])
    record = record_of(tmp_path / 'record', salt.root / 'volumes.npz')
    everyone = ('primary', 'rest', 'cross_mesh')
    old, a = run_case(moving_case(tmp_path / 'a', salt.runs, record=record, recorded=everyone, **what),
                      tmp_path / 'out-a')
    new, b = run_case(moving_case(tmp_path / 'b', salt.runs, **what), tmp_path / 'out-b')
    assert np.abs(a['K'] - a['K_variant_rest']).max() > 1e-3 * np.abs(a['K']).max()         # the salt moves
    assert unlike(a, b) <= {'source_sha256', 'case_sha256', 'physics_sha256'}

    of_old, of_new = old['inputs']['flow'], new['inputs']['flow']
    assert set(of_new) - set(of_old) == {'volumes_from_exports'} and set(of_old) <= set(of_new)
    assert list(of_old['volume_records']) == [record['sha256']] and of_new['volume_records'] == {}
    assert of_new['networks'] == of_old['networks']
    assert 'record' in of_old['volume_rule'] and 'record' not in of_new['volume_rule']
    assert 'salt_eq_volume_cm3 of the exports' in of_new['volume_rule']
    file = {'file': 'volumes.npz', 'sha256': hash_of((salt.root / 'volumes.npz').read_bytes())}
    arrays = ['bin_volume', 'salt_volume', 'salt_eq_volume', 'fueled_bins']
    assert of_new['volumes_from_exports'] == {
        'operators': list(everyone), 'rule': of_new['volume_rule'],
        'meshes': {m: {'arrays': arrays, 'volumes_file': file} for m in ('C2', 'C1')},
        'replicas': {r['label']: hash_of((p / NPZ['eigenvalue']).read_bytes())
                     for r, p in zip(new['replicas'], salt.runs)}}
    assert new['flow']['volume_rule'] == of_new['volume_rule'] and old['flow']['volume_rule'] == of_old['volume_rule']
    for who in everyone:
        x, y = old['flow']['networks'][who], new['flow']['networks'][who]
        assert set(x) - set(y) == {'volume_record'} and set(y) - set(x) == {'volumes_from'}
        assert y['volumes_from'] == 'exports' and x['volume_record']['sha256'] == record['sha256']
        assert x['network'] == y['network']


def test_the_volumes_of_a_flow_network(salt, tmp_path):
    """Salt with the basket where it is above 1e-9 of the bin, nothing in the other bins; the totals of the output."""
    plain, basket = salt_volumes()
    fuel = [b for b in range(12) if b not in NO_FUEL]
    ds = tfm.open_artifact(salt.runs[0])
    volumes = run_tfm._export_volumes([ds], 'C2')
    network, info = run_tfm._flow_network({'network': AT_REST}, volumes, ds, 'C2', 'primary')
    want = np.zeros(12)
    want[fuel] = basket[fuel]
    assert np.asarray(network.volumes).tolist() == want.tolist() and network.record()['regions'][0]['bins'] == fuel
    got, total = info['volumes'], math.fsum(basket[fuel])
    assert got['n_fueled'] == 10 and got['n_bins'] == 12 and got['fueled_tau'] == 1e-9
    assert got['near_threshold_bins'] == [7] and got['fueled_equals_export_fueled_bins'] is True
    assert got['salt_eq_total_cm3'] == pytest.approx(total, rel=1e-14)
    assert got['salt_total_cm3'] == pytest.approx(math.fsum(plain[fuel]), rel=1e-14)
    assert got['basket_salt_share'] == pytest.approx(0.125 * made.FINE_VOLUME[6] / total, rel=1e-12)


def test_one_description_of_a_network_on_two_meshes(salt, tmp_path):
    """Salt at rest on the mesh of the case and on the coarse mesh: a network of its own for each."""
    out = run_case(moving_case(tmp_path / 'case', salt.runs, AT_REST, coarse=AT_REST), tmp_path / 'out')[0]
    networks = out['flow']['networks']
    assert [(networks[who]['mesh'], networks[who]['volumes']['n_bins']) for who in ('primary', 'cross_mesh')] == [
        ('C2', 12), ('C1', 4)]


def test_one_case_may_take_volumes_from_both_places(salt, tmp_path):
    """A network with a record and the same network without one are two entries with their own origin."""
    record = record_of(tmp_path / 'record', salt.root / 'volumes.npz')
    for i, (with_record, without) in enumerate((('primary', 'again'), ('again', 'primary'))):
        out, arrays = run_case(moving_case(tmp_path / f'case{i}', salt.runs, variants={'again': MOVING['C2']},
                                           record=record, recorded=[with_record]), tmp_path / f'out{i}')
        assert arrays['K'].tobytes() == arrays['K_variant_again'].tobytes()
        given = out['inputs']['flow']
        assert list(given['volume_records']) == [record['sha256']]
        assert given['volumes_from_exports']['operators'] == [without]
        assert 'record' in given['volume_rule']
        networks = out['flow']['networks']
        assert networks[with_record]['volume_record']['sha256'] == record['sha256']
        assert 'volumes_from' not in networks[with_record] and 'volume_record' not in networks[without]
        assert networks[without]['volumes_from'] == 'exports'
        assert networks[with_record]['volumes']['rule'] != networks[without]['volumes']['rule']


def test_a_record_is_read_where_a_case_names_one(tmp_path):
    """The file has other volumes under the names of the record than under those of the exporter."""
    twice = salt_volumes()[1] * np.where(np.arange(12) == 9, 2.0, 1.0)
    root = salty(tmp_path / 'salt', C2_V_salt_eq=twice)
    record = record_of(tmp_path / 'record', root.root / 'volumes.npz')
    totals = {}
    for name, recorded in (('record', ['primary']), ('exports', [])):
        path = moving_case(tmp_path / name, root.runs, AT_REST, record=record, recorded=recorded)
        totals[name] = run_case(path, tmp_path / f'out-{name}')[0]['flow']['networks']['primary']['volumes']
    more = totals['record']['salt_eq_total_cm3'] - totals['exports']['salt_eq_total_cm3']
    assert more == pytest.approx(0.25 * made.FINE_VOLUME[9], rel=1e-12)


def loaded(path):
    """The case as the loader resolves it; the loader opens no export, so its runs need not exist."""
    case = yaml.safe_load(path.read_text())
    case['source']['replicas'] = [{'id': x, 'path': 'nowhere', 'sha256': x * 64} for x in 'ab']
    path.write_text(yaml.safe_dump(case))
    return config.load_tfm_case(path)


def test_the_resolved_flow_without_a_record(tmp_path):
    """Nothing stands for the missing record in the resolved case; the places without one are listed for the run."""
    record = {'path': 'volumes', 'sha256': 'A' * 64}

    def load(name, **kw):
        return loaded(moving_case(tmp_path / name, [], record=record, coarse=MOVING['C1'],
                                  variants={'rest': AT_REST, 'again': MOVING['C2']}, **kw))

    full = load('all', recorded=('primary', 'rest', 'again', 'cross_mesh'))
    assert 'flow_without_volume_record' not in full
    assert set(full['flow_volume_records']) == {'primary', 'rest', 'again', 'cross_mesh'}
    none = load('none')
    assert none['operator']['flow'] == {'network': full['operator']['flow']['network']}
    assert none['variants'][0]['flow'] == {'network': AT_REST} and none['flow_volume_records'] == {}
    coarse = none['reporting']['cross_mesh']['operator']['flow']
    assert coarse == {'network': full['reporting']['cross_mesh']['operator']['flow']['network']}
    assert none['flow_without_volume_record'] == [
        '$.operator.flow', '$.reporting.cross_mesh.operator.flow', '$.variants[0].flow', '$.variants[1].flow']
    some = load('some', recorded=('primary', 'again'))
    assert some['flow_without_volume_record'] == ['$.reporting.cross_mesh.operator.flow', '$.variants[0].flow']
    assert set(some['flow_volume_records']) == {'primary', 'again'}
    # the origin of the volumes and the network are physics
    assert len({c['physics_sha256'] for c in (full, none, some)}) == 3
    slower = {**MOVING['C2'], 'loop': {'time_s': 4.0, 'return_fraction': 0.75}}
    assert load('slower', network=slower)['physics_sha256'] != none['physics_sha256']


@pytest.mark.parametrize('record, words', [
    ({'sha256': '1' * 64}, "'path' is a required property"), ({'path': 'x'}, "'sha256' is a required property"),
    (None, 'None is not of type'), ({'path': 'x', 'sha256': '1' * 63}, 'does not match'),
], ids=['no path', 'no sha256', 'null', 'short sha256'])
def test_a_record_that_is_named_must_be_complete(tmp_path, record, words):
    with pytest.raises(config.ConfigError, match='volume_record') as e:
        loaded(moving_case(tmp_path / 'case', [], record=record, recorded=['primary']))
    assert words in str(e.value)


class Stand:
    """An export as :meth:`flow_volumes` sees it: arrays by name for one mesh, a manifest, and the mesh."""

    def __init__(self, arrays, label='one', dims=(3, 1, 4), mark=True, rules=openmc_export.OpenMCRules):
        self.arrays, self.label, self.producer = arrays, label, types.SimpleNamespace(rules=rules())
        self.meshes = {'C2': types.SimpleNamespace(dims=dims)}
        self.manifest = {'meshes': {'C2': {} if mark is None else {'as_defined': mark}},
                         'volumes': {'file': 'v.npz', 'sha256': '1' * 64, 'arrays': 'words'}}

    def has(self, name, mesh):
        return mesh == 'C2' and name in self.arrays

    def load(self, name, mesh, what=None):
        return self.arrays[name]


def four(**change):
    """The arrays of a :class:`Stand`: twelve bins of 1 cm3, eleven of them with salt."""
    salt = np.full(12, 0.25)
    salt[1] = 0.0
    out = {'bin_volume': np.ones(12), 'salt_volume': salt, 'salt_eq_volume': salt.copy(),
           'fueled_bins': (salt > 0).astype(np.int8)}
    for name, (index, value) in change.items():
        out[name] = np.array(out[name], dtype=float)
        out[name][index] = value
    return out


def test_replicas_have_the_same_volumes(salt, tmp_path, capsys):
    """Any array, any later run, by one last bit; for the mesh of the case and for the coarse mesh."""
    good = Stand(four())
    assert run_tfm._export_volumes([good, Stand(four()), Stand(four())], 'C2')['arrays']['salt_volume'][0] == 0.25
    for name, value in (('bin_volume', np.nextafter(1.0, 2.0)), ('salt_volume', np.nextafter(0.25, 0.0)),
                        ('salt_eq_volume', np.nextafter(0.25, 1.0)), ('fueled_bins', 0)):
        for place in (1, 2):
            sets = [Stand(four(), label=f'run{i}') for i in range(3)]
            sets[place] = Stand(four(**{name: (3, value)}), label=f'run{place}')
            with pytest.raises(config.ConfigError) as e:
                run_tfm._export_volumes(sets, 'C2')
            assert str(e.value) == (f'run{place}: {name} on mesh C2 differ from those of run0: replicas of one set '
                                    'hold the same volumes')
    # in a run: exports whose volumes differ under one sha256 of the file
    for mesh, bin_ in (('C2', 6), ('C1', 1)):
        odd = changed(salt.runs[2], tmp_path / mesh / 'export', scale(f'{mesh}_salt_eq_volume_cm3', 1 + 2 ** -52, bin_))
        path = moving_case(tmp_path / f'case-{mesh}', [*salt.runs[:2], odd], coarse=MOVING['C1'])
        assert f'salt_eq_volume on mesh {mesh} differ from those of' in not_run(path, tmp_path / f'no-{mesh}', capsys)
        if mesh == 'C1':                       # without the coarse mesh nothing asks for its volumes
            run_case(moving_case(tmp_path / 'fine', [*salt.runs[:2], odd]), tmp_path / 'yes')


def test_fuel_in_the_basket_alone_is_no_fuel_of_the_exports(tmp_path, capsys):
    """The exporter marks the bins with fuel by the salt without the basket."""
    basket = salt_volumes()[1]
    basket[[1, 5]] = 0.5 * made.FINE_VOLUME[[1, 5]]
    root = salty(tmp_path / 'salt', C2_salt_eq_volume_cm3=basket)
    words = not_run(moving_case(tmp_path / 'case', root.runs), tmp_path / 'out', capsys)
    assert 'are not the fueled_bins of the export: they differ in the bins [1, 5]' in words


@pytest.mark.parametrize('name', ['bin_volume', 'salt_volume', 'salt_eq_volume', 'fueled_bins'])
def test_a_flow_network_needs_four_arrays_of_the_exports(name):
    arrays = four()
    del arrays[name]
    with pytest.raises(TFMDataError) as e:
        run_tfm._export_volumes([Stand(arrays)], 'C2')
    word = name if name == 'fueled_bins' else f'{name}_cm3'
    assert f'one: the export has no {word} on mesh C2;' in str(e.value)
    assert 'file of --volumes that holds C2_salt_eq_volume_cm3' in str(e.value)


def test_exports_without_the_salt_of_the_basket_run_no_flow_case(tmp_path, capsys):
    root = salty(tmp_path / 'salt', C2_salt_eq_volume_cm3=None)
    words = not_run(moving_case(tmp_path / 'case', root.runs), tmp_path / 'out', capsys)
    assert 'the export has no salt_eq_volume_cm3 on mesh C2' in words and 'Traceback' not in words


def test_salt_with_the_basket_lies_between_the_salt_and_the_bin():
    def ask(value):
        return run_tfm._export_volumes([Stand(four(salt_eq_volume=(3, value)))], 'C2')
    for value in (0.25, 1.0, 1 + 1e-6, 1 + 9e-7):         # the volumes of a file agree with a mesh to 1e-6
        assert ask(value)['arrays']['salt_eq_volume'][3] == value
    for value in (np.nextafter(0.25, 0.0), 0.0, np.nextafter(1 + 1e-6, 2.0), 1.1, np.inf):
        with pytest.raises(TFMDataError, match=r'below salt_volume_cm3 or above bin_volume_cm3 in the bins \[3\] of '
                                               'mesh C2'):
            ask(value)


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('name', ['bin_volume', 'salt_volume', 'salt_eq_volume'])
def test_volumes_that_are_not_finite_are_refused(name, value):
    """A NaN is above no limit, so that the bin would count as one without salt."""
    arrays = four(**{name: ([3, 8], value)})
    with pytest.raises(config.ConfigError) as e:
        run_tfm._network_volumes(arrays['salt_eq_volume'], arrays['bin_volume'], arrays['salt_volume'], 'the source')
    assert str(e.value) == 'the source: salt or bin volumes that are not finite in the bins [3, 8]'
    if np.isnan(value):                 # no comparison of the reader finds it
        ds = Stand(arrays)
        with pytest.raises(config.ConfigError, match=r'one: mesh C2: .* not finite in the bins \[3, 8\]'):
            run_tfm._flow_network({'network': AT_REST}, run_tfm._export_volumes([ds], 'C2'), ds, 'C2', 'primary')


@pytest.mark.parametrize('name', ['V_salt_eq', 'V11', 'bin_volume'])
def test_a_record_with_a_volume_that_is_not_finite_is_refused(tmp_path, capsys, name):
    values = np.array(names_of_both()[f'C2_{name}'])
    values[4] = np.nan
    root = salty(tmp_path / 'salt', **{f'C2_{name}': values})
    record = record_of(tmp_path / 'record', root.root / 'volumes.npz')
    words = not_run(moving_case(tmp_path / 'case', root.runs, record=record, recorded=['primary']), tmp_path / 'out',
                    capsys)
    assert 'mesh C2: salt or bin volumes that are not finite in the bins [4]' in words and 'volume record' in words


def vessel(dims=(12, 1, 28), mark=True):
    """The larger mesh of the vessel: ten rings, the can without salt between the layers of the ends, the downcomer."""
    bins = 12 * 28
    ring, layer = np.arange(bins) % 12, np.arange(bins) // 12
    salt = 0.25 + ring / 64 + layer / 128
    salt[(ring == 10) & (layer >= 4) & (layer < 24)] = 0.0
    return Stand({'bin_volume': np.ones(bins), 'salt_volume': salt, 'salt_eq_volume': salt,
                  'fueled_bins': (salt > 0).astype(np.int8)}, dims=dims, mark=mark), salt.reshape(28, 12)


def vessel_network(ds, **more):
    spec = {'network': {'kind': 'msre', 'heads': 'mixed', 'return_fraction': 1.0, 'tau_circuit_s': 50.0, **more}}
    return run_tfm._flow_network(spec, run_tfm._export_volumes([ds], 'C2'), ds, 'C2', 'primary')


def test_the_network_of_the_vessel_from_the_volumes_of_the_exports():
    ds, salt = vessel()
    core = float(salt[4:24, :10].sum())
    for given in ({'tau_core_s': 8.0}, {'flow_rate_cm3_s': core / 8.0}):
        network, info = vessel_network(ds, **given)
        meta = info['network']['meta']
        assert meta['volume_core_cm3'] == pytest.approx(core, rel=1e-13)
        assert meta['flow_rate_cm3_s'] == pytest.approx(core / 8.0, rel=1e-13)
        for name, volume in (('downcomer', salt[4:24, 11]), ('lower_head', salt[:4]), ('upper_head', salt[24:])):
            assert meta[f'tau_{name}_s'] == pytest.approx(float(volume.sum()) * 8.0 / core, rel=1e-12), name
        assert info['volumes_from'] == 'exports' and network.n_bins == 336


@pytest.mark.parametrize('dims, mark', [((28, 1, 12), True), ((11, 1, 28), True), ((12, 1, 27), True),
                                        ((12, 2, 28), True), ((12, 1, 28), False), ((12, 1, 28), None),
                                        ((12, 1, 28), 'yes')],
                         ids=['exchanged', 'rings', 'layers', 'sectors', 'another mesh', 'no mark', 'a word'])
def test_the_network_of_the_vessel_needs_its_mesh(dims, mark):
    with pytest.raises(config.ConfigError, match='is not the mesh of the msre network layout'):
        vessel_network(vessel(dims, mark)[0], tau_core_s=8.0)


def test_a_small_mesh_is_not_that_of_the_vessel(salt, tmp_path, capsys):
    words = not_run(moving_case(tmp_path / 'case', salt.runs, VESSEL), tmp_path / 'out', capsys)
    assert 'mesh C2 with (nr, nphi, nz) = (3, 1, 4)' in words and 'is not the mesh of the msre network' in words


def test_no_flow_without_fuel_salt_and_no_volumes_in_other_forms(good, tmp_path, capsys):
    """Precursors in solid fuel do not move; a form of export that carries no volumes says so by default."""
    path = case_file(tmp_path / 'solid', 'A', good.small, {'kernel_policy': 'two_moment',
                                                                'flow': {'network': AT_REST}})
    assert 'operator.flow needs fuel-salt' in not_run(path, tmp_path / 'out', capsys)
    assert readers.Rules.carries_flow_volumes is False and openmc_export.OpenMCRules.carries_flow_volumes is True
    with pytest.raises(NotImplementedError):
        readers.Rules().flow_volumes(None, 'C2')


def test_the_check_command(good, tmp_path):
    args = [*map(str, good.eigenvalue), '--replica-set', '--fixed-source', str(good.time[0]), '--output-dir']
    assert validate.main([*args, str(tmp_path / 'out')]) == 0
    record = json.loads((tmp_path / 'out' / 'check_record.json').read_text())
    assert record['refused'] is False and record['fixed_source_binding']['refused'] is False
    odd = changed(good.eigenvalue[2], tmp_path / 'odd' / 'export', put('histories', 1))
    assert validate.main([str(odd), '--output-dir', str(tmp_path / 'no')]) == 2


# ------------------------------------------------- a manifest of another form

def other_form(folder):
    """An export with a manifest of a form that no tool of the package writes."""
    folder.mkdir()
    np.savez(folder / 'matrices.npz', nu_fission_mean=np.eye(2))
    (folder / 'manifest.json').write_text(json.dumps({
        'phase': 'before', 'kind': 'eigenvalue export', 'artifact_schema_version': 1,
        'artifacts_sha256': {'matrices.npz': hash_of((folder / 'matrices.npz').read_bytes())}}))
    return folder


def test_an_export_of_another_form_ends_with_2(good, tmp_path, capsys):
    """With no further producer registered, the check command and a case refuse it, and the check names the tool that
    writes the exports that are read."""
    if tfm.PRODUCERS:
        pytest.skip('this installation registers further producers')
    old = other_form(tmp_path / 'old')
    assert validate.main([str(old), '--output-dir', str(tmp_path / 'out')]) == 2
    record = json.loads((tmp_path / 'out' / 'check_record.json').read_text())
    assert record['artifacts'][0]['refusals'] == [LIST]
    assert ('this package reads the exports of tools/tfm_openmc.py (manifest key "producer": "openmc-tfm")'
            in record['artifacts'][0]['checks'][LIST]['detail'])
    case = case_file(tmp_path / 'case', 'A', [old] + good.small[:2], {'kernel_policy': 'two_moment'})
    assert 'unknown producer' in not_run(case, tmp_path / 'ran', capsys)


# ------------------------------------------------------------- damaged exports

def refused_everywhere(path, tmp_path, capsys):
    """{check: words} of a damaged export: refused when opened, with and without ``strict``, and by the command."""
    with pytest.raises(TFMDataError):
        tfm.open_artifact(path)
    got = refusals(path)                                 # strict=False: a record, never an error of the program
    assert got and all(got.values())
    capsys.readouterr()
    assert validate.main([str(path), '--output-dir', str(tmp_path / 'checked')]) == 2
    return got


FORM = 'a value of the export is not of the type or size that is needed here'
# name: (good export, change, a check that refuses it, its words)
DAMAGED = {
    'columns without nu_fission': ('columns', without('C2_nu_fission'), ARRAYS,
                                   'column_nu_fission is there, but not nu_fission'),
    'born statistics a list': ('small', put('born_type_statistics', []), DERIVED, 'born_type_statistics'),
    'born statistics of a mesh a number': ('small', put('born_type_statistics/A', 3), DERIVED,
                                           'born_type_statistics'),
    'state point a text': ('small', put('statepoint', 'x'), CHAIN, 'statepoint'),
    'inputs a list': ('small', put('inputs_sha256', ['geometry.xml']), CHAIN, 'inputs_sha256'),
    'commit a number': ('time', put('openmc/commit', 5), CHAIN, 'openmc.commit 5 is not a text'),
    'commit a list': ('small', put('openmc/commit', ['abc']), CHAIN, 'is not a text'),
    'producer a list': ('time', put('producer', ['openmc-tfm']), LIST, 'producer'),
    'producer key a list': ('time', both(drop('producer'), put('phase', ['P1'])), LIST, 'unknown producer'),
    'kind a list': ('time', put('kind', ['eigenvalue']), LIST, 'kind'),
    'a mesh that is null': ('time', put('meshes/A', None), 'fixed_strings', FORM),
    'a number too large': ('columns', put('histories', 10 ** 400), DERIVED, FORM),
}


@pytest.mark.parametrize('name', DAMAGED)
def test_a_damaged_manifest_or_array_list_is_a_refusal(good, tmp_path, capsys, name):
    source, edit, check, words = DAMAGED[name]
    got = refused_everywhere(changed(getattr(good, source)[0], tmp_path / 'x', edit), tmp_path, capsys)
    assert check in got and words in got[check], got


def test_json_that_is_too_deep_is_a_refusal(good, tmp_path, capsys):
    path = changed(good.time[0], tmp_path / 'x', lambda m, a: None)
    (path / 'manifest.json').write_text('{"producer": ' + '[' * 100000 + ']' * 100000 + '}')
    for strict in (True, False):
        with pytest.raises(TFMDataError, match='unreadable manifest'):
            tfm.open_artifact(path, strict=strict)
    capsys.readouterr()
    assert validate.main([str(path), '--output-dir', str(tmp_path / 'checked')]) == 2


@pytest.mark.parametrize('how', ['text', 'cut short', 'damaged data', 'marked as encrypted'])
def test_a_broken_npz_is_a_refusal(good, tmp_path, capsys, how):
    path = changed(good.time[0], tmp_path / 'x', lambda m, a: None)
    npz = path / NPZ['fixed-source']
    manifest, arrays = read(path)
    if how == 'damaged data':                            # compressed, then other bytes inside the first member
        np.savez_compressed(npz, **arrays)
        data = bytearray(npz.read_bytes())
        start = 30 + int.from_bytes(data[26:28], 'little') + int.from_bytes(data[28:30], 'little')
        data[start:start + 8] = b'\xff' * 8
    elif how == 'marked as encrypted':                   # the flag of the first member, in both places
        data = bytearray(npz.read_bytes())
        data[6] |= 1
        data[data.index(b'PK\x01\x02') + 8] |= 1
    else:
        data = b'no zip file' if how == 'text' else npz.read_bytes()[:200]
    npz.write_bytes(bytes(data))
    manifest['artifacts_sha256'] = {npz.name: hash_of(bytes(data))}
    (path / 'manifest.json').write_text(json.dumps(manifest))
    refused_everywhere(path, tmp_path, capsys)


@pytest.mark.parametrize('error', [AttributeError, OverflowError, TypeError])
@pytest.mark.parametrize('method, check', [('self_checks', 'exporter_self_checks'), ('provenance', 'provenance'),
                                           ('chain_checks', 'provenance_chain')])
def test_an_error_of_form_in_any_step_is_a_refusal(good, tmp_path, capsys, monkeypatch, method, check, error):
    def broken(*args):
        raise error('something else')
    monkeypatch.setattr(openmc_export.OpenMCRules, method, broken)
    got = refused_everywhere(good.time[0], tmp_path, capsys)
    assert set(got) == {check} and FORM in got[check] and 'something else' in got[check]


# --------------------------------------------------- what the exporter states about the source

STRENGTH = {'total': 5.0, 'sources': 2, 'tallies_divided_by': 5.0}


@pytest.mark.parametrize('kind', ['time', 'columns'])
@pytest.mark.parametrize('given, ok', [
    (STRENGTH, True), ({**STRENGTH, 'total': 0.5, 'tallies_divided_by': 0.5}, True),
    ({**STRENGTH, 'materials': [3]}, True), ({'total': 1.0, 'sources': 0, 'tallies_divided_by': 1.0}, True),
    ({'total': 1 + 2.0 ** -51, 'sources': 2, 'tallies_divided_by': 1.0}, True),
    ({'total': 1 + 2.0 ** -50, 'sources': 2, 'tallies_divided_by': 1.0}, False),
    ({**STRENGTH, 'tallies_divided_by': 1.0}, False), ({**STRENGTH, 'tallies_divided_by': 0.2}, False),
    ({**STRENGTH, 'total': 0.0, 'tallies_divided_by': 0.0}, False), ({**STRENGTH, 'total': None}, False),
    ({**STRENGTH, 'total': -5.0, 'tallies_divided_by': -5.0}, False), ({**STRENGTH, 'sources': -1}, False),
    ({'total': True, 'sources': 1, 'tallies_divided_by': True}, False),
    ({'total': math.inf, 'sources': 1, 'tallies_divided_by': math.inf}, False),
    ({'total': 5.0, 'sources': 2}, False), ('5.0', False)],
    ids=['5', '0.5', 'in materials', 'default source', 'roundoff', 'above the roundoff', 'not divided', 'multiplied',
         'zero', 'null', 'negative', 'negative number', 'bool', 'infinite', 'not said', 'a text'])
def test_the_tallies_were_divided_by_the_strength_of_the_source(good, tmp_path, kind, given, ok):
    got = refusals(changed(getattr(good, kind)[0], tmp_path / 'x', put('source_strength', given)))
    assert set(got) == (set() if ok else {CHAIN}), got
    assert ok or 'source_strength' in got[CHAIN]


def test_only_runs_with_a_source_have_a_strength(good, tmp_path):
    assert 'source_strength' not in read(good.eigenvalue[0])[0]
    for kind in ('time', 'columns'):
        given = read(getattr(good, kind)[0])[0]['source_strength']
        assert given['tallies_divided_by'] == 1.0 and given['total'] == pytest.approx(1.0, abs=1e-14)


# entries that a manifest may lack
OPTIONAL_ENTRIES = ('source_strength', 'sum_checks_not_compared', 'production_outside_mesh')


def without_entries(*sums):
    """An export whose manifest lacks the entries above and names only the sums ``sums`` as compared."""
    def edit(manifest, arrays):
        for k in OPTIONAL_ENTRIES:
            manifest.pop(k, None)
        manifest['sum_checks_max_rel'] = {k: 0.0 for k in sums}
    return edit


def test_exports_without_the_optional_entries_open(good, tmp_path):
    for i, (kind, sums) in enumerate((('eigenvalue', ('bt_nu_fission',)), ('msre', ('C2_bt_nu_fission',)),
                                      ('time', ('A_over_time_against_M0',)), ('columns', ('C2_column_sum',)))):
        ds = tfm.open_artifact(changed(getattr(good, kind)[0], tmp_path / str(i), without_entries(*sums)))
        assert not ds.checks.refused
        if kind in ('eigenvalue', 'msre'):
            assert ds.checks.warnings == []
        else:
            assert ds.checks.warnings == [CHAIN]
            assert 'does not say the strength of the sources' in ds.checks.checks[CHAIN]['detail']


def only(tmp_path, wanted, more=None):
    """An eigenvalue run on one mesh of 6 bins with the tallies ``wanted`` and those that ``more`` adds."""
    source = made.samples_of(*table(production(4, 6)))
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1)
    made.add_all(run, 1, wanted, source, 1)
    if more is not None:
        more(run, source)
    inputs(run)
    return export(run, 'triga', run.folder / 'export', *build(tmp_path))


def test_sums_that_the_manifest_does_not_name_may_be_missing(tmp_path, h5):
    """A manifest without the optional entries may name no sums, if the run has no arrays by birth
    type. A manifest with those entries names the rows and the whole, and without the sums its
    record is damaged."""
    wanted = {k: (made.MAIN | made.ROWS)[k] for k in ('nu_fission_mom', 'nu_fission_rowmom')}
    path = only(tmp_path, wanted, more=lambda run, s: run.tally(9, '', {'nu-fission': s('nu-fission', '')}))
    assert set(read(path)[0]['sum_checks_max_rel']) == {'nu_fission_rowmom', 'all_bins_against_no_mesh'}
    assert tfm.open_artifact(path).checks.warnings == []
    assert refusals(changed(path, tmp_path / 'bare', without_entries())) == {}
    got = refusals(changed(path, tmp_path / 'damaged', put('sum_checks_max_rel', {})))
    assert set(got) == {'exporter_self_checks'} and 'sum_checks_max_rel is empty' in got['exporter_self_checks']
    # the reader compares them in both
    got = refusals(changed(path, tmp_path / 'wrong', both(without_entries(), scale('nu_fission_global_mean', LESS))))
    assert set(got) == {ARRAYS}


# ------------------------------------------------------------------ meshes with some tallies only

def series_run(tmp_path, second, change=None):
    """A run of the series: mesh A with everything, mesh Ap with the tallies ``second``."""
    x = production(3, 12)
    if change:
        x = change(x.copy())
    fine = table(x)
    a, ap = made.samples_of(*made.coarser(*fine, [i // 2 for i in range(12)])), made.samples_of(*fine)
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1).box(4, 2, 3, 2)
    made.add_all(run, 1, made.MAIN | made.BORN | made.BORN_ROWS, a, 1)
    second(run, ap)
    inputs(run)
    return export(run, 'triga', tmp_path / 'run' / 'export', *build(tmp_path))


def test_a_mesh_of_the_series_without_moments_opens(tmp_path, h5):
    """Its position stands under its own name only, and that of the other mesh is not taken for it."""
    path = series_run(tmp_path, lambda run, s: made.add_all(run, 31, made.BORN | made.WITHOUT_MOMENTS, s, 4))
    ds = tfm.open_artifact(path)
    _, arrays = read(path)
    assert not ds.checks.refused and ds.checks.warnings == [] and 'ap_mesh_dims' not in arrays
    assert ds.producer.born_type and tfm.require_kinetics(ds) is None
    for mesh, name in (('A', 'ms_a_'), ('Ap', 'ms_ap_')):
        assert np.array_equal(ds.load('bt_birth_fraction', mesh, 'value'), arrays[name + 'bt_birth_fraction'])
        assert ds.load('bt_transfer_nu_fission', mesh, 'value').shape == arrays[name + 'bt_nu_fission_mean'].shape
    for name in ('mesh_dims', 'ms_ap_mesh_dims'):
        got = refusals(changed(path, tmp_path / name, assign(name, 0, 4)))
        assert got and all(name in words for words in got.values()), got


@pytest.mark.parametrize('case', ['rows', 'birth types', 'track lengths'])
def test_a_mesh_without_the_production_matrix(tmp_path, h5, case):
    """Rows alone cannot show a transposed matrix, which is said and is no error. The sum over the birth types and the
    track lengths can."""
    wanted = {'rows': made.BORN_ROWS, 'birth types': {'bt_nu_fission': made.BORN['bt_nu_fission']}}

    def second(run, s):
        if case == 'track lengths':
            run.tally(31, 'bd', {'nu-fission': s('nu-fission', 'db')}, mesh=4, estimator='tracklength')
        else:
            made.add_all(run, 31, wanted[case], s, 4)

    def few_births(x):              # bin 3 of the fine mesh makes little, but its neutrons make as much as others'
        x[:, :, 3] /= 64
        x[:, :, 2] /= 64            # the other half of the coarse bin, whose column would else hide it
        return x
    ds = tfm.open_artifact(series_run(tmp_path / 'good', second))
    values = ds.checks.checks['transposition']['values']
    assert not ds.checks.refused and ('not_judged' in values['Ap']) == (case == 'rows') and 'judged' in values['A']
    if case == 'rows':
        assert 'Ap: not judged' in ds.checks.checks['transposition']['detail']
    else:
        assert values['Ap']['judged']['production_per_birth']['n_judged_columns'] == 12
        got = refusals(series_run(tmp_path / 'odd', second, few_births))
        assert set(got) == {'transposition'} and 'Ap: ' in got['transposition'], got


def test_an_array_without_its_partner_is_noted(tmp_path, h5):
    """Moments by birth type, but none for all births, and no prompt production by birth type without moments: there is
    nothing to compare them with, which is no error of the run."""
    path = only(tmp_path, made.BORN_MOMENTS | {k: v for k, v in made.BORN.items() if 'prompt' not in k})
    ds = tfm.open_artifact(path)
    words = ds.checks.checks['born_type_consistency']['detail']
    assert not ds.checks.refused
    assert 'A: bt_nu_fission_mom without nu_fission_mom to check it against' in words
    assert 'A: bt_prompt_nu_fission_mom without bt_prompt_nu_fission to check its moment 0 against' in words


# ----------------------------------------------------------------------------- estimators

def estimated(run, first, wanted, source, mesh, estimator):
    before = set(run.tallies)
    made.add_all(run, first, wanted, source, mesh)
    for number in set(run.tallies) - before:
        run.tallies[number]['estimator'] = estimator


def mixed(tmp_path):
    """Three sets of tallies from three sets of histories, as three estimators would give them."""
    one, two, three = (made.samples_of(*table(production(s, 6))) for s in (4, 5, 6))
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1)
    estimated(run, 1, made.MAIN | {'nu_fission_rowmom': made.ROWS['nu_fission_rowmom']}, one, 1, 'collision')
    estimated(run, 11, made.BORN, two, 1, 'tracklength')
    estimated(run, 21, made.BORN_MOMENTS | {'delayed_nu_fission_rowmom': made.ROWS['delayed_nu_fission_rowmom']}, three,
              1, 'analog')
    run.tally(40, '', {'nu-fission': one('nu-fission', '')})
    inputs(run)
    return export(run, 'triga', tmp_path / 'run' / 'export', *build(tmp_path))


def test_sums_of_two_estimators_are_listed_and_not_compared(tmp_path, h5):
    path = mixed(tmp_path)
    ds = tfm.open_artifact(path)
    assert not ds.checks.refused and ds.checks.warnings == []
    values = ds.checks.checks[ARRAYS]['values']
    assert values['sums_not_compared']['A.bt_nu_fission'] == \
        'bt_nu_fission (tracklength) and nu_fission_mom (collision) not compared: different estimators'
    assert {'A.bt_delayed_nu_fission', 'A.bt_nu_fission_mom_2', 'A.bt_nu_fission_mom_0_type_2',
            'A.delayed_nu_fission_rowmom'} <= set(values['sums_not_compared'])
    assert set(values['sums_rel_absmax']) == {'A.all_bins_against_no_mesh', 'A.nu_fission_rowmom',
                                              'A.nu_fission_rowmom_1', 'A.nu_fission_rowmom_2'}
    words = ds.checks.checks['born_type_consistency']['detail']
    for pair in ('bt_nu_fission (tracklength) and nu_fission_mom (collision)',
                 'bt_nu_fission_mom (analog) and nu_fission_mom (collision)',
                 'bt_nu_fission_mom (analog) and bt_nu_fission (tracklength)'):
        assert f'{pair} not compared: different estimators' in words

    def one_estimator(m, a):
        for t in m['tallies'].values():
            t['estimator'] = 'collision'
    # the same arrays, said to be from one estimator, do not agree
    got = refusals(changed(path, tmp_path / 'x', one_estimator))
    assert {ARRAYS, 'born_type_consistency'} <= set(got) and 'A.bt_nu_fission' in got[ARRAYS]


def test_a_time_kernel_of_two_estimators_is_refused_on_opening(good, tmp_path):
    got = refusals(changed(good.time[0], tmp_path / 'x', put('tallies/3/estimator', 'tracklength')))
    assert set(got) == {ARRAYS} and 'have different estimators (collision, tracklength)' in got[ARRAYS]


def test_nested_meshes_of_two_estimators_are_not_compared(tmp_path, h5):
    """The birth types on the coarse mesh by track lengths, all else by collisions."""
    fine, other = (table(production(s, 12, EMPTY)) for s in (1, 2))
    source = made.samples_of(*fine)
    run = made.Run(tmp_path / 'run').cylinder(1, made.FINE).cylinder(2, made.COARSE)
    estimated(run, 1, made.MAIN | made.BORN, source, 1, 'collision')
    estimated(run, 31, made.MAIN, made.samples_of(*made.coarser(*fine, made.FINE_TO_COARSE)), 2, 'collision')
    estimated(run, 41, made.BORN, made.samples_of(*made.coarser(*other, made.FINE_TO_COARSE)), 2, 'tracklength')
    run.tally(70, '', {'nu-fission': source('nu-fission', '')})
    inputs(run)
    path = export(run, 'msre', run.folder / 'export', *volumes(tmp_path), *build(tmp_path))
    ds = tfm.open_artifact(path)
    assert not ds.checks.refused, ds.checks.refusals
    identities = ds.checks.checks['mesh_identities']
    assert 'C2_bt_nu_fission (collision) and C1_bt_nu_fission (tracklength) not compared' in identities['detail']
    values = identities['values']
    assert set(values['b']) == {f'C1_in_C2.{k}' for k in made.MAIN} and max(values['b'].values()) < 1e-14
    assert set(values['a']) == {'C2'} and set(values['c']) == {'C2.bt_nu_fission', 'C2.bt_prompt_nu_fission'}

    def one_estimator(m, a):
        for t in m['tallies'].values():
            t['estimator'] = 'collision'
    got = refusals(changed(path, tmp_path / 'x', one_estimator))
    assert '(b) bt_nu_fission: C2 aggregated over the C1 bins differs' in got['mesh_identities']
    assert '(c) C1' in got['mesh_identities']


# --------------------------------------------------------------- production outside the mesh

OUTSIDE = 'the bins of the mesh lack a share of the production'


def leaking(tmp_path, families=2, delayed=True, last=1.0):
    """Eight bins, a mesh on six of them: the last two and what is born there are outside. The share of the neutrons
    born outside depends on their type. The last family has ``last`` times the production in the bins outside."""
    x = production(6, 8, families=families)
    x[:, :, :, 6:] *= np.array([1.0, 1.5, 0.5])[:families + 1, None, None, None]
    prompt, late = table(x, families)
    late[:, :, :, 6:, :, -1] *= last
    whole, rows = made.samples_of(prompt, late), made.samples_of(*(y[:, :, :, :6] for y in (prompt, late)))
    inside = made.samples_of(*(y[:, :, :, :6, :6] for y in (prompt, late)))
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1)
    for first, wanted, source in ((1, made.MAIN | made.BORN, inside), (21, made.ROWS | made.BORN_ROWS, rows)):
        made.add_all(run, first, {k: v for k, v in wanted.items() if delayed or 'delayed' not in k}, source, 1)
    run.tally(70, '', {'nu-fission': whole('nu-fission', '')})
    if delayed:
        d = whole('delayed-nu-fission', 'f')
        run.tally(80, 'f', {'delayed-nu-fission': d, 'decay-rate': ('f', d[1] * np.array([0.125, 2.0])[:families])})
    inputs(run)
    return export(run, 'triga', run.folder / 'export', *build(tmp_path)), x.mean(axis=0).sum(axis=-1)


@pytest.mark.parametrize('families, delayed', [(2, True), (1, True), (2, False)],
                         ids=['equal shares per family', 'one family', 'no delayed production'])
def test_production_outside_the_mesh_is_a_warning_with_its_share(tmp_path, h5, families, delayed):
    path, x = leaking(tmp_path, families, delayed)
    ds = tfm.open_artifact(path)
    assert not ds.checks.refused and ds.checks.warnings == [ARRAYS] and OUTSIDE in ds.checks.checks[ARRAYS]['detail']
    inside, row = x[:, :6, :6].sum(axis=(1, 2)), x[:, :6].sum(axis=(1, 2))              # by birth type
    all_bins, rows, by_type = 1 - inside.sum() / x.sum(), 1 - inside.sum() / row.sum(), 1 - inside / row
    assert min(all_bins, rows) > 0.05 and np.ptp(by_type) > 0.05
    # a bin makes the same share of delayed neutrons as every other one, so theirs are the same numbers
    values = ds.checks.checks[ARRAYS]['values']
    scores = ('', 'prompt_', 'delayed_') if delayed else ('', 'prompt_')
    assert {k: v for k, v in values['production_outside_mesh'].items() if not k.endswith(('rowmom_1', 'rowmom_2'))} == \
        pytest.approx({'A.all_bins_against_no_mesh': all_bins,
                       **({'A.delayed_all_bins_against_no_mesh': all_bins} if delayed else {}),
                       **{f'A.{s}nu_fission_rowmom': rows for s in scores},
                       **{f'A.bt_{s}nu_fission_against_row': rows for s in scores},
                       **{f'A.bt_{s}nu_fission_rowmom_0_type_{t}': by_type[t]
                          for s in ('', 'prompt_') for t in range(families + 1)}}, rel=1e-12)
    assert max(values['sums_rel_absmax'].values()) < 1e-14


PERMUTED = '(family axis permuted?'
SMALL_MESH = ' Or the mesh does not hold the whole core: up to '


def family_messages(got):
    return [x for words in got.values() for x in words.split('; ') if x.startswith('family order')]


def test_families_of_different_shares_are_refused_with_both_causes(tmp_path, h5):
    """A right run too: 1/128 more of the last family in the bins outside, where nearly 2/5 of the delayed neutrons are
    made or born. That is the largest of the shares, and the one the message names. The limit for the families is
    1e-3: with 3/1024 more, a little below it, the run opens with the warning."""
    ds = tfm.open_artifact(leaking(tmp_path / 'less', last=1 + 3 / 1024)[0])
    listed = ds.checks.checks[DERIVED]['values']['family_order'].values()
    spreads = [v['spread'] for v in listed if 'spread' in v]
    assert ds.checks.warnings == [ARRAYS] and 7e-4 < min(spreads) and max(spreads) < 9e-4
    path, x = leaking(tmp_path / 'more', last=1 + 1 / 128)
    got = refusals(path)
    messages = family_messages(got)
    first, last = SHARES[2][1:]
    share = 1 - (first + last) * x[:, :6, :6].sum() / (first * x.sum() + last * (x.sum() + x[:, 6:].sum() / 128))
    assert f'{share:.3g}' != f'{1 - x[:, :6, :6].sum() / x.sum():.3g}'
    assert messages and all(f'{PERMUTED}{SMALL_MESH}{share:.3g} of the production' in m for m in messages)
    # nothing but the families is refused
    assert set(got) <= {DERIVED, 'born_type_consistency'}
    assert '; '.join(got.values()).count('spreads by') == len(messages)
    for words in got.values():
        assert all(part.startswith('family order') for part in words.split('; ')), words


def test_exchanged_families_of_a_mesh_around_the_core_have_one_cause(good, tmp_path):
    """Also with a production in the whole model that is above the bins by less than the limit of the sums, 1e-9."""
    def edit(manifest, arrays):
        arrays['delayed_nu_fission_mom_mean'] = arrays['delayed_nu_fission_mom_mean'][..., ::-1]
        arrays['nu_fission_global_mean'] *= 1 + 5e-10
    got = refusals(changed(good.small[0], tmp_path / 'x', edit))
    messages = family_messages(got)
    assert messages and all(m.endswith(PERMUTED + ')') for m in messages), got


def between_types(name, share, moment=0):
    """Production of type 1 counted as that of type 2: ``share`` of it, in one bin or matrix element."""
    def edit(manifest, arrays):
        a = arrays[f'{name}_mean']
        index = (moment, 1) + (1,) * (a.ndim - 3)
        a[(2, *index)] += share * a[(1, *index)]
        a[(1, *index)] *= 1 - share
    return edit


@pytest.mark.parametrize('score', ['', 'prompt_'])
def test_a_birth_type_moved_to_another_one_is_refused(tmp_path, h5, score):
    """The sums over the types are right, so only the comparison type by type can show it. A row moment may be above
    its bins, as for a mesh of part of the core, and not below; the moments of a matrix may be neither."""
    path = only(tmp_path, made.MAIN | made.BORN | made.ROWS | made.BORN_ROWS | made.BORN_MOMENTS)
    assert refusals(path) == {}
    name = f'bt_{score}nu_fission_rowmom'
    for share, low, high in ((MORE - 1, 1, 2), (1 - MORE, 2, 1)):
        got = refusals(changed(path, tmp_path / f'r{low}', between_types(name, share)))
        assert set(got) == {ARRAYS} and f'A.{name}_0_type_{low}: the sum' in got[ARRAYS], got
        assert f'{name}_0_type_{high}: the sum' not in got[ARRAYS]
    name = f'bt_{score}nu_fission_mom'
    got = refusals(changed(path, tmp_path / 'm', between_types(name, MORE - 1)))
    for t in (1, 2):
        assert f'A.{name}_0_type_{t}: the sums differ' in got[ARRAYS], got


def lower(name, moment, share):
    """One bin of a tally of rows loses ``share`` of the largest value of its moment."""
    def edit(manifest, arrays):
        a = arrays[name]
        a[moment, 0] -= share * a[moment].max()
    return edit


@pytest.mark.parametrize('name', ['nu_fission_rowmom', 'prompt_nu_fission_rowmom', 'delayed_nu_fission_rowmom'])
@pytest.mark.parametrize('moment', [0, 1, 2])
def test_more_in_the_bins_than_in_the_rows_is_refused(tmp_path, h5, name, moment):
    """The limit is 1e-9 of the largest value, for each moment and score; one bin decides."""
    path = only(tmp_path, made.MAIN | made.ROWS)
    what = f'A.{name}' + (f'_{moment}' if moment else '')
    for i, (share, bad) in enumerate(((2e-9, True), (0.5e-9, False), (-1e-3, False))):
        out = changed(path, tmp_path / str(i), lower(name + '_mean', moment, share))
        got = refusals(out)
        assert (f'{what}: the sum over the bins exceeds the whole by' in got.get(ARRAYS, '')) == bad, got
        if share < 0:                    # more births outside: no refusal, but a warning
            ds = tfm.open_artifact(out)
            assert ds.checks.warnings == [ARRAYS] and f'{what} ' in ds.checks.checks[ARRAYS]['detail']


def test_production_outside_the_two_meshes_of_the_vessel(good, tmp_path):
    """More production without a mesh than in the bins: a warning, and the check of the two meshes takes it so too."""
    out = changed(good.msre[0], tmp_path / 'x', scale('nu_fission_global_mean', 1.25))
    ds = tfm.open_artifact(out)
    assert not ds.checks.refused and ds.checks.warnings == [ARRAYS]
    got = ds.checks.checks[ARRAYS]['values']['production_outside_mesh']
    assert got['C2.all_bins_against_no_mesh'] == pytest.approx(0.2, rel=1e-12) == got['C1.all_bins_against_no_mesh']
    assert ds.checks.checks['mesh_identities']['values']['a'] == {'C2': 0.0, 'C1': 0.0}
    got = refusals(changed(good.msre[0], tmp_path / 'y', scale('nu_fission_global_mean', LESS)))
    assert set(got) == {ARRAYS, 'mesh_identities'} and '(a) C2' in got['mesh_identities']


@pytest.mark.parametrize('moment', [0, 1, 2])
def test_production_outside_the_mesh_of_a_time_kernel(good, tmp_path, moment):
    """Every moment of the whole by itself, with its time bins."""
    def whole(factor):
        edits = [scale('global_moments_mean', factor, moment), scale('time_bin_moments_B_mean', factor, moment)]
        return both(*edits, *([scale('hist_B_mean', factor)] if moment == 0 else []))
    name = f'M_{moment}_all_bins_against_global_moments'
    got = refusals(changed(good.time[0], tmp_path / 'x', whole(LESS)))
    assert f'{name}: the sum over the bins exceeds the whole by 1e-06' in got[ARRAYS]
    ds = tfm.open_artifact(changed(good.time[0], tmp_path / 'y', whole(1 + 1e-6)), strict=False)
    check = ds.checks.checks[ARRAYS]
    assert check['status'] == 'warn' and f'{name} 1e-06' in check['detail']
    assert check['values']['production_outside_mesh'][name] == pytest.approx(1e-6, rel=1e-5)


def test_columns_that_make_fission_outside_the_mesh(good, tmp_path):
    def more(m, a):                       # the columns count fissions outside the mesh too
        for q in ('C2_', 'C1_'):
            a[q + 'column_nu_fission_mean'] *= 1.25
            a[q + 'column_rel_error'] = np.where(a[q + 'column_rel_error'] < 0, -1.0, a[q + 'column_rel_error'] / 1.25)
        a['nu_fission_global_mean'] *= 1.25
    ds = tfm.open_artifact(changed(good.columns[0], tmp_path / 'x', more))
    got = ds.checks.checks[ARRAYS]['values']['production_outside_mesh']
    assert not ds.checks.refused and ds.checks.warnings == [ARRAYS]
    assert got == pytest.approx({'C2.column_nu_fission': 0.2, 'C1.column_nu_fission': 0.2,
                                 'C2.all_bins_against_no_mesh': 0.0, 'C1.all_bins_against_no_mesh': 0.0}, abs=1e-12)


# --------------------------------------------- moments that are too small for the time bins

CAUSE = 'did not set secondary_birth_inheritance'


@pytest.mark.parametrize('stated', [None, False, True])
def test_the_reason_of_moments_that_are_too_small_is_given(good, tmp_path, stated):
    """A neutron from (n,2n) starts its clock at 0 again, which makes the moments of its fissions smaller than the time
    bins allow. The option rules this out, and moments that are too large have another reason."""
    for name, factor in (('small', 0.25), ('large', 4.0)):
        for moment in (1, 2):
            out = changed(good.time[0], tmp_path / f'{name}{moment}', both(
                put(f'{META}/secondary_birth_inheritance', stated),
                scale('M_mean', factor, (moment, 2, 3)), scale('M_std', factor, (moment, 2, 3))))
            words = refusals(out)['kernel_containment']
            assert 'per element: moment containment violated' in words
            assert (CAUSE in words) is (name == 'small' and stated is not True), (name, moment)


# ------------------------------------------------------------- a sum needs two arrays of one kind

def nameless(*numbers):
    """The manifest does not name the estimators of these tallies, or of none."""
    def edit(manifest, arrays):
        for number, tally in manifest['tallies'].items():
            if not numbers or int(number) in numbers:
                del tally['estimator']
    return edit


def rates_of(run, source):
    run.tally(70, '', {'nu-fission': source('nu-fission', '')})
    rates(run, source, 4)


NOTE = 'not compared, because the manifest does not name the estimators of both: '
ROW_SUMS = [f'A.{score}nu_fission_rowmom_{n}' for score in ('', 'prompt_', 'delayed_') for n in (1, 2)]


@pytest.fixture(scope='module')
def with_rows(tmp_path_factory):
    """An eigenvalue run: the matrices are tallies 1 and 2 and those by birth type, the rows and what has no mesh are
    tallies of their own. Returns the export and the numbers of the tallies of the rows and of those without a mesh."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', H5PY)
        path = only(tmp_path_factory.mktemp('rows'), made.MAIN | made.BORN | made.ROWS, rates_of)
    tallies = read(path)[0]['tallies']
    of = lambda word: [int(k) for k, v in tallies.items() if any(word in a for a in v['arrays'])]
    return path, of('rowmom'), of('_global')


@pytest.mark.parametrize('who', ['no estimator', 'no tally', 'the parts only', 'the wholes only'])
def test_sums_without_two_named_estimators_are_noted(with_rows, tmp_path, who):
    """The first exporter wrote no estimators that a sum could rely on, and two estimators give two results. So the sums
    that were not compared from the start are listed and not judged, and the others are judged as ever."""
    path, rows, whole = with_rows
    parts = sorted({int(k) for k in read(path)[0]['tallies']} - set(rows) - set(whole))
    unnamed = {'no estimator': nameless(), 'no tally': put('tallies', {}), 'the parts only': nameless(*rows, *whole),
               'the wholes only': nameless(*parts)}[who]
    wrong = both(scale('delayed_nu_fission_global_mean', LESS), scale('decay_rate_mean', LESS),
                 *(scale(f'{score}nu_fission_rowmom_mean', LESS, [1, 2]) for score in ('', 'prompt_', 'delayed_')))
    ds = tfm.open_artifact(changed(path, tmp_path / 'x', both(unnamed, wrong)))
    check = ds.checks.checks[ARRAYS]
    assert ds.checks.warnings == [] and check['status'] == 'pass'
    left_out = check['values']['sums_not_compared']
    assert set(left_out) == {'A.delayed_all_bins_against_no_mesh', *ROW_SUMS}
    assert left_out['A.nu_fission_rowmom_2'] == ('nu_fission_mom and nu_fission_rowmom not compared: the manifest does '
                                                 'not name the estimators of both')
    note, = [x for x in check['detail'].split('; ') if x.startswith(NOTE)]
    assert set(note.removeprefix(NOTE).split(', ')) == set(left_out)
    assert {'A.nu_fission_rowmom', 'A.all_bins_against_no_mesh', 'A.bt_nu_fission'} <= \
        set(check['values']['sums_rel_absmax'])
    # what was compared from the start still is
    for name, index, what in (('nu_fission_global_mean', ..., 'A.all_bins_against_no_mesh'),
                              ('nu_fission_rowmom_mean', 0, 'A.nu_fission_rowmom')):
        got = refusals(changed(path, tmp_path / name, both(unnamed, scale(name, LESS, index))))
        assert set(got) == {ARRAYS} and f'{what}: the sum over the bins exceeds' in got[ARRAYS], got


def test_the_same_sums_with_equal_names_are_judged(with_rows, tmp_path):
    path, _, _ = with_rows
    ds = tfm.open_artifact(path)
    values = ds.checks.checks[ARRAYS]['values']
    assert 'sums_not_compared' not in values
    assert {'A.delayed_all_bins_against_no_mesh', *ROW_SUMS} <= set(values['sums_rel_absmax'])
    got = refusals(changed(path, tmp_path / 'd', both(scale('delayed_nu_fission_global_mean', LESS),
                                                      scale('decay_rate_mean', LESS))))
    assert set(got) == {ARRAYS} and 'A.delayed_all_bins_against_no_mesh: the sum over the bins exceeds' in got[ARRAYS]
    for what in ROW_SUMS:
        name, n = what.removeprefix('A.')[:-2] + '_mean', int(what[-1])
        got = refusals(changed(path, tmp_path / what, scale(name, LESS, n)))
        assert set(got) == {ARRAYS} and f'{what}: the sum over the bins exceeds' in got[ARRAYS], got


def tracks(run, source, axes='bd'):
    run.tally(60, axes, {'nu-fission': source('nu-fission', 'db')}, mesh=1)
    run.tallies[60]['estimator'] = 'tracklength'


@pytest.mark.parametrize('case, what', [
    ('moments', 'all_bins_against_no_mesh'), ('no moments', 'all_bins_against_no_mesh'),
    ('moments by birth type', 'all_bins_against_no_mesh'),
    ('track lengths', 'all_bins_against_no_mesh'), ('birth types and track lengths', 'bt_nu_fission')])
def test_other_sums_that_need_two_names(tmp_path, h5, case, what):
    """The only pair that the run has for a sum was not compared by the first reader."""
    def more(run, source):
        if case != 'birth types and track lengths':
            run.tally(70, '', {'nu-fission': source('nu-fission', '')})
        if 'track lengths' in case:
            tracks(run, source)
            for tally in run.tallies.values():
                tally['estimator'] = 'tracklength'
    wanted = {'moments': made.MAIN, 'no moments': {'nu_fission': made.WITHOUT_MOMENTS['nu_fission']},
              'moments by birth type': made.BORN_MOMENTS, 'track lengths': {},
              'birth types and track lengths': {'bt_nu_fission': made.BORN['bt_nu_fission']}}[case]
    path = only(tmp_path, wanted, more)
    wrong = scale('nu_fission_tl_mean' if 'birth types' in case and 'track' in case else 'nu_fission_global_mean', LESS)
    ds = tfm.open_artifact(changed(path, tmp_path / 'x', both(nameless(), wrong)))
    assert f'A.{what}' in ds.checks.checks[ARRAYS]['values']['sums_not_compared']
    assert NOTE + f'A.{what}' in ds.checks.checks[ARRAYS]['detail']
    got = refusals(changed(path, tmp_path / 'y', wrong))
    assert ARRAYS in got and f'A.{what}: ' in got[ARRAYS], got


def test_the_moments_of_the_absorption_need_two_names(good, tmp_path):
    """An eigenvalue export with the moments of the absorption, which another program may add to it."""
    def more(m, a, factor=MORE):
        for end in ('mean', 'std'):
            x = factor * a[f'absorption_{end}'] * np.array([1.0, 1e-3, 1.5e-6])[:, None, None]
            a[f'absorption_mom_{end}'], m['arrays'][f'absorption_mom_{end}'] = x, {'shape': list(x.shape),
                                                                                  'dtype': 'float64'}
        m['axes']['absorption_mom'] = m['axes']['nu_fission_mom']
        m['tallies']['73'] = {**m['tallies']['71'], 'arrays': ['absorption_mom']}
    ds = tfm.open_artifact(changed(good.eigenvalue[0], tmp_path / 'x', both(more, nameless(73))))
    assert 'A.absorption_moment_0' in ds.checks.checks[ARRAYS]['values']['sums_not_compared']
    got = refusals(changed(good.eigenvalue[0], tmp_path / 'y', more))
    assert set(got) == {ARRAYS} and 'A.absorption_moment_0: the sums differ by 1e-06' in got[ARRAYS]


def test_a_column_kernel_without_names_has_its_sums_judged(good, tmp_path):
    """Its sums were compared from the start, that of the absorption too."""
    for i, (name, what) in enumerate((('C2_absorption_mean', 'C2.absorption_moment_0'),
                                      ('nu_fission_global_mean', 'C2.all_bins_against_no_mesh'),
                                      ('C2_nu_fission_mean', 'C2.column_nu_fission'))):
        factor = MORE if name.startswith('C2_nu') else LESS
        got = refusals(changed(good.columns[0], tmp_path / str(i), both(nameless(), scale(name, factor))))
        assert ARRAYS in got and f'{what}: ' in got[ARRAYS], got


@pytest.mark.parametrize('unnamed', [(), (2,), (4,)], ids=['no name', 'whole only', 'bins only'])
def test_the_moments_of_a_time_kernel_without_names(good, tmp_path, unnamed):
    """The moments of the bins against those without a mesh; the time bins and the moments without a mesh are judged."""
    lower = both(*(scale(name, LESS, [1, 2]) for name in ('global_moments_mean', 'time_bin_moments_B_mean')))
    ds = tfm.open_artifact(changed(good.time[0], tmp_path / 'x', both(nameless(*unnamed), lower)))
    check = ds.checks.checks[ARRAYS]
    names = [f'M_{n}_all_bins_against_global_moments' for n in range(3)]
    assert ds.checks.warnings == [] and list(check['values']['sums_not_compared']) == names
    assert NOTE + ', '.join(names) in check['detail'] and 'different estimators' not in check['detail']
    named = refusals(changed(good.time[0], tmp_path / 'named', lower))
    assert set(named) == {ARRAYS}
    for n in (1, 2):
        assert f'{names[n]}: the sum over the bins exceeds' in named[ARRAYS]
        got = refusals(changed(good.time[0], tmp_path / f'global{n}', both(
            nameless(*unnamed), scale('global_moments_mean', LESS, n))))
        assert set(got) == {ARRAYS} and f'time_bin_moments_B_{n}_against_global_moments' in got[ARRAYS]


def two_estimators(folder, case):
    """The production by family without a mesh, or all that is not by birth bin, from other events than the matrices,
    as an analog tally has them."""
    one, two = (made.samples_of(*table(production(s, 6))) for s in (5, 4))
    run = made.Run(folder / 'run').box(1, 3, 2, 1)
    if case == 'families':
        estimated(run, 1, made.MAIN | made.BORN, one, 1, 'collision')
        run.tally(70, '', {'nu-fission': one('nu-fission', '')})
    else:
        estimated(run, 1, made.MAIN, one, 1, 'collision')
        estimated(run, 21, made.ROWS, two, 1, 'analog')
        run.tally(70, '', {'nu-fission': two('nu-fission', '')})
        run.tallies[70]['estimator'] = 'analog'
    rates(run, two, 4)
    run.tallies[80]['estimator'] = 'analog'
    inputs(run)
    return export(run, 'triga', run.folder / 'export', *build(folder))


@pytest.mark.parametrize('case, sums', [
    ('families', ['A.delayed_all_bins_against_no_mesh']),
    ('rows', ['A.all_bins_against_no_mesh', 'A.delayed_all_bins_against_no_mesh', 'A.nu_fission_rowmom',
              'A.prompt_nu_fission_rowmom', 'A.delayed_nu_fission_rowmom', *ROW_SUMS])])
def test_an_export_of_two_estimators_without_the_optional_entries_opens(tmp_path, h5, case, sums):
    """A manifest without the optional entries names the sums of the arrays by birth type only,
    with the matrices and with what has no mesh. It names the estimators."""
    path = two_estimators(tmp_path, case)
    before = without_entries(*(('bt_nu_fission', 'all_bins_against_no_mesh') if case == 'families' else ()))
    for source in (path, changed(path, tmp_path / 'bare', before)):
        ds = tfm.open_artifact(source)
        check = ds.checks.checks[ARRAYS]
        assert not ds.checks.refused and ds.checks.warnings == []
        assert set(check['values']['sums_not_compared']) == set(sums) and NOTE not in check['detail']
        assert all(x.endswith('(analog) not compared: different estimators')
                   for x in check['values']['sums_not_compared'].values())

    def one_name(m, a):
        for tally in m['tallies'].values():
            tally['estimator'] = 'collision'
    if case == 'rows':                    # the same arrays, said to be from one estimator, do not agree
        got = refusals(changed(path, tmp_path / 'x', both(before, one_name)))
        assert set(got) == {ARRAYS} and 'A.nu_fission_rowmom_1: ' in got[ARRAYS]


def test_columns_of_two_estimators_are_not_judged_by_unnamed_moments(good, tmp_path):
    """The matrix has another estimator than its column sums; the moments, whose name is missing, do not stand in."""
    def edit(m, a):
        for tally in m['tallies'].values():
            if 'C2_nu_fission' in tally['arrays']:
                tally['estimator'] = 'tracklength'
            elif 'C2_nu_fission_mom' in tally['arrays']:
                del tally['estimator']
    before, after = (tfm.open_artifact(x).checks.checks[ARRAYS]['values'] for x in (
        good.columns[0], changed(good.columns[0], tmp_path / 'x', edit)))
    assert 'C2.column_nu_fission' in before['sums_rel_absmax'] and 'sums_not_compared' not in before
    assert after['sums_not_compared']['C2.column_nu_fission'].endswith('different estimators')


# ------------------------------------------------- a time kernel whose source is not the converged one

CAUSES = ('two possible causes: the matrix is transposed, or the source of the run is far from the converged fission '
          'source')


def lopsided(strong=63 / 64, strength=1.0):
    """Production [batch, dest, born, step of time] of a small core, where a neutron makes about the same in every bin,
    with nearly all of the source in the last one. Built column by column, so its orientation is known."""
    share = np.full(6, (1 - strong) / 5)
    share[-1] = strong
    per_birth = 24 + np.random.default_rng(7).integers(-1, 2, (made.BATCHES, 6, 6))
    return strength * (per_birth / 192 * share)[..., None] * np.full(TICKS, 1 / TICKS)


def test_a_right_time_kernel_with_the_source_in_one_bin_opens(tmp_path, h5):
    """Its production is spread over all bins and says nothing about the births, so the bin of the source seems to make
    more than 3 neutrons per birth. The same from a transposed matrix: the warning names both causes."""
    x = lopsided()
    made_per_birth = x.mean(axis=0).sum(axis=(0, 2))[-1] / (63 / 64)
    assert 0.6 < made_per_birth < 0.9                                              # what one source neutron makes
    for seed, y in ((14, x), (15, x.swapaxes(1, 2))):             # as it is, and transposed
        ds = tfm.open_artifact(time_kernel(tmp_path, seed, x=y))
        check = ds.checks.checks['transposition']
        assert not ds.checks.refused and ds.checks.warnings == ['transposition'] and check['status'] == 'warn'
        assert CAUSES in check['detail'] and 'A: not refused' in check['detail'], seed
        assert 'production per birth > 3.0 (transposed matrix?)' in check['detail']
        assert check['values']['A']['production_per_birth_max'] > 3


def test_a_time_kernel_without_a_column_that_can_be_judged_opens(good, tmp_path):
    """Too few histories for any column: a warning, which does not speak of causes, since nothing was found."""
    out = changed(good.time[0], tmp_path / 'x', lambda m, a: a.update(M_std=np.maximum(a['M_std'], 2 * a['M_mean'])))
    ds = tfm.open_artifact(out)
    check = ds.checks.checks['transposition']
    assert not ds.checks.refused and 'transposition' in ds.checks.warnings and check['status'] == 'warn'
    assert 'cannot judge it' in check['detail'] and 'possible causes' not in check['detail']
    assert check['values']['A']['judged']['production_per_birth']['n_judged_columns'] == 0


def test_a_time_kernel_without_production_is_refused(good, tmp_path):
    def nothing(m, a):
        for name in a:
            if name.endswith(('_mean', '_std')):
                a[name] = 0 * a[name]
    got = refusals(changed(good.time[0], tmp_path / 'x', nothing))
    assert 'total production is not positive' in got['transposition']


def test_other_exports_with_too_much_per_birth_are_refused(good, tmp_path, h5):
    """The same matrix from an eigenvalue run, whose births follow its production, and columns whose source is known."""
    x = lopsided()
    source = made.samples_of(*table(x[:, None] * SHARES[2][:, None, None, None]))
    run = made.Run(tmp_path / 'run').box(1, 3, 2, 1)
    made.add_all(run, 1, made.MAIN | made.BORN, source, 1)
    inputs(run)
    got = refusals(export(run, 'triga', tmp_path / 'run' / 'export', *build(tmp_path)))
    assert set(got) == {'transposition'} and 'production per birth > 3.0' in got['transposition']
    assert 'possible causes' not in got['transposition']
    few = changed(good.small[0], tmp_path / 'few', lambda m, a: a.update(
        nu_fission_mom_std=np.maximum(a['nu_fission_mom_std'], 2 * a['nu_fission_mom_mean'])))
    assert 'cannot judge it' in refusals(few)['transposition']
    got = refusals(columns(tmp_path, 25, *build(tmp_path), times=8))
    assert set(got) == {'transposition'} and 'source columns judged' in got['transposition'], got


# ------------------------------------------------------------- moments of time that are 0

no_warning = pytest.mark.filterwarnings('error::RuntimeWarning')
WHY_ZERO = 'a first or second moment of 0 says that all production is at time 0'


def born_and_made_at_once(which):
    """(production [batch, dest, born, step], elements whose fissions all happen at time 0): one of them, or all."""
    x = production(11, 12).sum(axis=1).reshape(made.BATCHES, 6, 2, 6, 2, TICKS).sum(axis=(2, 4))
    mask = np.zeros((6, 6), bool)
    mask[(2, 3) if which == 'one element' else ...] = True
    x[:, mask, 0] = x[:, mask].sum(axis=-1)
    x[:, mask, 1:] = 0
    return x, mask


@pytest.fixture(scope='module', params=['one element', 'all'])
def at_once(request, tmp_path_factory):
    x, mask = born_and_made_at_once(request.param)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, 'h5py', H5PY)
        return request.param, time_kernel(tmp_path_factory.mktemp('at-once'), 31, x=x, at_birth=mask)


@no_warning
def test_production_at_time_0_has_moments_of_0(at_once):
    """The upper limits of the first time bin are above the moments, and the lower ones are met exactly."""
    which, path = at_once
    _, a = read(path)
    assert a['A_mean'][2, 3, 0] == a['M_mean'][0, 2, 3] > 0 == a['M_mean'][1, 2, 3] == a['M_mean'][2, 2, 3]
    ds = tfm.open_artifact(path)
    values = ds.checks.checks['kernel_containment']['values']
    assert not ds.checks.refused and ds.checks.warnings == []
    assert values['per_element_edges_A']['worst_violation_rel'] == 0.0
    if which == 'all':
        assert (a['global_moments_mean'][1:] == 0).all() and a['global_moments_mean'][0] > 0
        for v in values.values():
            assert [float(v[k]) for k in BOUNDS] == [0.0, -math.inf, 0.0, -math.inf] and v['worst_violation_rel'] == 0.0


BOUNDS = ('M1_below_lower_max_rel', 'M1_above_upper_max_rel', 'M2_below_lower_max_rel', 'M2_above_upper_max_rel')


@no_warning
def test_moments_of_0_with_production_in_a_later_bin_are_refused(at_once, tmp_path):
    """The same moments, and a part of the production one time bin later: per element, and in all."""
    which, path = at_once

    def later(m, a):
        for end in ('mean', 'std'):
            a[f'A_{end}'][2, 3, 1] = a[f'A_{end}'][2, 3, 0] = a[f'A_{end}'][2, 3, 0] / 2
    words = refusals(changed(path, tmp_path / 'x', later))['kernel_containment']
    assert words.startswith('per element: moment containment violated by inf (') and WHY_ZERO in words
    assert 'global: ' not in words
    if which == 'all':
        def later_in_all(m, a):
            a['hist_B_mean'][:2] = a['hist_B_mean'][0] / 2
        words = refusals(changed(path, tmp_path / 'y', later_in_all))['kernel_containment']
        assert words.startswith('global: moment containment violated by inf (') and WHY_ZERO in words


# time bins, M0, M1, and M2 of an element that obeys its limits (times 0.5 and 1.5), and of one at time 0
LIMITS = [0.0, 1.0, 2.0]
NORMAL, AT_0 = ([1.0, 1.0], 2.0, 2.0, 2.5), ([2.0, 0.0], 2.0, 0.0, 0.0)


def limits_of(*elements):
    a, m0, m1, m2 = (np.array(x) for x in zip(*elements))
    return validate.containment(a, LIMITS, m0, m1, m2)


@no_warning
@pytest.mark.parametrize('beside', [(), (NORMAL,), (AT_0,), (([0.0, 0.0], 0.0, 0.0, 0.0),)],
                         ids=['alone', 'beside a normal element', 'beside one at time 0', 'beside an empty one'])
def test_one_moment_of_0_alone_is_an_infinite_violation(beside):
    """Times are not negative, so both moments are 0 or none is, whatever the time bins say."""
    for bins in ([2.0, 0.0], [1.0, 1.0]):
        low1, low2 = (limits_of(*beside, (bins, 2.0, *moments))
                      for moments in ((0.0, 1.0), (1.0, 0.0)))
        assert low1['M1_below_lower_max_rel'] == low2['M2_below_lower_max_rel'] == math.inf
        assert low1['M2_below_lower_max_rel'] <= 0 and low2['M1_below_lower_max_rel'] <= 0
        assert all(v[k] <= 0 for v in (low1, low2) for k in BOUNDS if 'above' in k)
        for v in (low1, low2):
            assert v['worst_violation_rel'] == math.inf and v['sum_A_vs_M0_max_rel'] == 0.0
            assert WHY_ZERO in validate._violation(v) and 'violated by inf' in validate._violation(v)
    good = limits_of(*beside, NORMAL)
    assert good['worst_violation_rel'] <= 0 and WHY_ZERO not in validate._violation(good)


@no_warning
def test_an_element_without_production_does_not_enter_the_limits():
    alone, beside = limits_of(NORMAL), limits_of(([0.0, 0.0], 0.0, 0.0, 0.0), NORMAL)
    strict = limits_of(([0.0, 0.0], 0.0, 0.0, 0.0))
    assert alone == beside and alone['n_nonzero'] == 1 and max(alone[k] for k in BOUNDS) < 0
    assert [strict[k] for k in BOUNDS] == [-math.inf] * 4


@no_warning
def test_an_ordinary_violation_has_no_word_about_0():
    v = limits_of(([1.0, 1.0], 2.0, 0.5, 2.5))                   # at least 1 of the first moment
    assert v['M1_below_lower_max_rel'] == 1.0
    assert validate._violation(v) == 'moment containment violated by 1'


@no_warning
@pytest.mark.parametrize('array, index, name', [
    ('M_mean', (2, 2, 3), 'per element'), ('M_mean', (1, 2, 3), 'per element'),
    ('global_moments_mean', 2, 'global'), ('global_moments_mean', 1, 'global')])
def test_an_export_with_one_moment_of_0_is_refused(good, tmp_path, array, index, name):
    words = refusals(changed(good.time[0], tmp_path / 'x', assign(array, index, 0.0)))['kernel_containment']
    assert f'{name}: moment containment violated by inf (' in words and WHY_ZERO in words


@no_warning
@pytest.mark.parametrize('beside', [(), (NORMAL,), (AT_0,)],
                         ids=['alone', 'beside a normal element', 'beside one at time 0'])
@pytest.mark.parametrize('element', [NORMAL, AT_0], ids=['normal', 'at time 0'])
@pytest.mark.parametrize('place', ['A, first bin', 'A, second bin', 'M0', 'M1', 'M2'])
def test_nan_never_passes_the_limits(beside, element, place):
    """In an element with moments above 0, or beside a moment of 0 in the same element."""
    bins, *moments = [list(element[0]), *element[1:]]
    if place[0] == 'A':
        bins['first' not in place] = math.nan
    else:
        moments[int(place[1])] = math.nan
    v = limits_of(*beside, (bins, *moments))
    if place != 'M0':                                      # M0 is in the sum only
        names = [k for k in BOUNDS if place[0] == 'A' or k.startswith(place)]
        assert all(math.isnan(v[k]) for k in names) and math.isnan(v['worst_violation_rel'])
    if place[1] not in '12':
        assert math.isnan(v['sum_A_vs_M0_max_rel'])


@no_warning
@pytest.mark.parametrize('order', [1, 2])
def test_an_infinite_moment_never_passes_the_limits(order):
    element = list(NORMAL)
    element[order + 1] = math.inf
    assert not limits_of(NORMAL, element)['worst_violation_rel'] <= 1e-10


@no_warning
def test_a_pooled_kernel_is_refused_with_the_same_words(good, tmp_path, monkeypatch):
    """Kernels that pass one by one pass together, and a file that changes after it was opened is not read. So the
    moments are changed in the pooled kernel itself."""
    kernels, replicas = opened(good.time, tmp_path), opened(good.small, tmp_path)
    assert why(validate.bind_fixed_source_set, kernels, replicas) == {}

    class Changed(validate.PooledKernel):
        def load(self, name, *args, **kw):
            out = np.array(super().load(name, *args, **kw))
            if name == 'nu_fission_mom':
                out[1:, 2, 3] = 0.0
            elif name == 'nu_fission_mom_global':
                out[2] = 0.0
            return out
    monkeypatch.setattr(validate, 'PooledKernel', Changed)
    got = why(validate.bind_fixed_source_set, kernels, replicas)
    assert set(got) == {'pooled_kernel_containment'}
    words = got['pooled_kernel_containment']
    for name in ('per element', 'global'):
        assert f'{name}: moment containment violated by inf ({WHY_ZERO}' in words


@no_warning
def test_divisions_by_0_in_other_checks_are_refusals_without_a_warning(good, tmp_path):
    """A family without delayed production, and a bin without a volume."""
    got = refusals(changed(good.small[0], tmp_path / 'x', both(assign('delayed_nu_fission_global_mean', 1, 0.0),
                                                                assign('decay_rate_mean', 1, 0.0))))
    assert 'decay_constant_per_s differs' in got[DERIVED]
    for salt in (0.0, 1.0):
        got = refusals(changed(good.msre[0], tmp_path / f'v{salt}', both(
            assign('C2_bin_volume_cm3', 1, 0.0), assign('C2_salt_volume_cm3', 1, salt))))
        assert 'C2: bin volumes differ' in got['cylindrical_mesh']
