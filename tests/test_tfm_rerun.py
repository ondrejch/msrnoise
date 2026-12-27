"""Repeating the OpenMC runs of the transient fission matrices (``tools/tfm_rerun.py``).

No transport, no nuclear data, and no ``openmc`` package. A small script written by the tests stands in for the
executable: it answers ``--version`` and writes, in the run directory, files with the names of OpenMC's results. For
the one-speed box it writes, with ``h5py``, a state point that holds the exact values of the box, so that the real
exporter and the comparison work on it. Source sites are small made-up tables, and what the step ``source`` takes
from them is worked out here from the rule in words. ``INPUTS_OF_OUR_RUNS`` holds the sha256 of the input files of
one run of every set; the values are those of the files that our runs were made with.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip('h5py')

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('tfm_rerun_under_test', ROOT / 'tools' / 'tfm_rerun.py')
RR = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = RR          # dataclasses look the module up while it is being made
_spec.loader.exec_module(RR)

CFG = RR.read_config()
SETS = RR.run_sets(CFG)
BASKET = 0.1292957219416082
SITE = np.dtype([('E', 'f8'), ('time', 'f8'), ('wgt', 'f8'), ('delayed_group', 'i4')])

STAND_IN = r'''
import importlib.util, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path
if '--version' in sys.argv:
    print('OpenMC version 0.16.0\nCommit hash: ' + os.environ.get('FAKE_COMMIT', '407ddfefc0'))
    sys.exit(0)
with open(os.environ['FAKE_CALLS'], 'a') as f:
    f.write(os.getcwd() + ' ' + ' '.join(sys.argv[1:]) + ' ' + os.environ.get('OPENMC_CROSS_SECTIONS', '-') + '\n')
mode = os.environ.get('FAKE_MODE', 'ok')
if 'FAKE_FAIL' in os.environ and os.environ['FAKE_FAIL'] in os.getcwd():
    sys.exit(4)
if mode == 'nothing':
    print(sorted(os.listdir()))
    sys.exit(0)
if mode == 'wait':
    import time
    end = time.monotonic() + 60
    while not os.path.exists(os.environ['FAKE_GO']) and time.monotonic() < end:
        time.sleep(0.02)
s = ET.parse('settings.xml').getroot()
batches = int(s.findtext('batches'))
if s.findtext('energy_mode') == 'multi-group' and s.findtext('run_mode') == 'eigenvalue':
    import numpy as np
    spec = importlib.util.spec_from_file_location('made_up', os.environ['FAKE_HELPERS'])
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    g, m = ET.parse('geometry.xml').getroot(), ET.parse('materials.xml').getroot()
    run = T.Run(Path('.'), energy_mode='multi-group', n_particles=int(s.findtext('particles')),
                seed=int(s.findtext('seed')), cells=[int(x.get('id')) for x in g.findall('cell')],
                surfaces={int(x.get('id')): [float(v) for v in x.get('coeffs').split()] for x in g.findall('surface')},
                materials=[int(x.get('id')) for x in m.findall('material')])
    run.box(1, 1, 1, 1)
    life = 1 / (2.2e5 * 0.01)
    scale = float(os.environ.get('FAKE_PRODUCTION', '1'))
    moments = np.tile(np.array([scale, life, 2 * life ** 2])[None, :, None, None], (run.batches, 1, 1, 1))
    types_ = np.tile(np.array([0.9936, 0.0064])[None, :, None, None] * scale, (run.batches, 1, 1, 1))
    run.tally(1, 'mdb', {'nu-fission': ('mdb', moments)}, mesh=1)
    run.tally(2, 'tdb', {'nu-fission': ('tdb', types_)}, mesh=1)
    run.write()
    os.rename('statepoint.7.h5', f'statepoint.{batches}.h5')
else:
    Path(f'statepoint.{batches}.h5').write_bytes(b'state point' + os.environb.get(b'FAKE_RESULT', b''))
    Path('summary.h5').write_bytes(b'summary')
if mode == 'no-summary':
    os.remove('summary.h5')
if mode == 'no-statepoint':
    os.remove(f'statepoint.{batches}.h5')
sys.exit(3 if mode == 'fail' else 0)
'''


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in [k for k in os.environ if k.startswith(('GIT_', 'FAKE_'))] + ['OPENMC_CROSS_SECTIONS']:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def openmc(tmp_path, monkeypatch):
    """The stand-in executable; ``openmc.calls()`` gives one line per run that it made."""
    path, log = tmp_path / 'bin' / 'openmc', tmp_path / 'calls.log'
    path.parent.mkdir()
    path.write_text(f'#!{sys.executable}\n{STAND_IN}')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv('FAKE_CALLS', str(log))
    monkeypatch.setenv('FAKE_HELPERS', str(ROOT / 'tests' / 'test_tfm_openmc_export.py'))
    return types.SimpleNamespace(path=path, calls=lambda: log.read_text().splitlines() if log.is_file() else [])


@pytest.fixture
def data(tmp_path, monkeypatch):
    """OPENMC_CROSS_SECTIONS names a file that is there."""
    path = tmp_path / 'data' / 'cross_sections.xml'
    path.parent.mkdir()
    path.write_text('<cross_sections/>')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(path))
    return path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def call(work, step, *args):
    return RR.main([step, '--work', str(work), *map(str, args)])


def sites(path, rows):
    """A file with source sites; rows of (E, time, weight, delayed group)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f['source_bank'] = np.array(rows, dtype=SITE)


def read(path):
    with h5py.File(path, 'r') as f:
        return f['source_bank'][()]


def finished(work, set_path, seed, banks=None):
    """A run that is recorded as finished, with the source sites of some batches."""
    d = RR.run_dir(work, SETS[set_path], seed)
    d.mkdir(parents=True, exist_ok=True)
    (d / 'run.json').write_text('{}')
    for name, rows in (banks or {}).items():
        sites(d / name, rows)
    return d


# ---------------------------------------------------------------------- plan

def test_plan_totals_and_groups_are_those_of_the_listed_numbers(tmp_path, capsys):
    rows = RR.plan_rows(RR.select(SETS, None, None))
    assert sum(r['runs'] for r in rows) == 193
    assert round(sum(r['thread_hours'] for r in rows)) == 2512
    listed = json.loads((ROOT / 'configs' / 'tfm' / 'paper_numbers.json').read_text())['run_groups']
    assert sorted(CFG['groups']) == sorted(listed)
    assert RR.main(['plan']) == 0
    out = capsys.readouterr().out
    total = next(line for line in out.splitlines() if line.startswith('all '))
    assert total.split()[1] == '193' and round(float(total.split()[-1])) == 2512
    assert '(8.7 days) on 12 threads' in out and list(tmp_path.iterdir()) == []


def test_plan_follows_seeds_and_scale():
    """triga: sixty runs, 125.1 hours on 12 threads, 100 batches of 1e5 active histories."""
    def row(seeds, scale=1.0):
        return RR.plan_rows(RR.select(SETS, ['triga'], RR.parse_seeds(seeds)), scale)[0]
    assert (row(None)['runs'], row(None)['histories']) == (60, 10_000_000)
    assert row(None)['thread_hours'] == pytest.approx(125.1 * 12)
    assert (row('1-15')['runs'], row('1-15')['thread_hours']) == (15, pytest.approx(125.1 * 12 / 4))
    assert row('1-15', 0.1)['hours'] == pytest.approx(125.1 / 40)
    assert row('1-15', 0.1)['histories'] == 1_000_000 and row(None, 0.1)['kept_gb'] == pytest.approx(60 * 0.15)


@pytest.mark.parametrize('args', [['--groups', 'none'], ['--seeds', '4-1'], ['--seeds', 'x'], ['--seeds', '5000'],
                                  ['--scale', '0'], ['--threads', '0']])
def test_invalid_input_ends_with_2(capsys, args):
    assert RR.main(['plan', *args]) == 2
    assert capsys.readouterr().err.startswith('tfm_rerun: ')


def test_plan_adds_the_disk_space_and_marks_what_is_estimated(capsys):
    """triga: 60 x 0.15 GB kept and 60 x 2.05 GB of state points; one-speed: 20 x 0.01 GB of each."""
    assert RR.main(['plan', '--groups', 'triga']) == 0
    out = capsys.readouterr().out
    assert 'disk: 9.0 GB with export --delete-statepoint, 132.0 GB with all statepoints' in out and '*' not in out
    assert 'one build is enough for all groups, commit 407ddfefc' in out
    assert RR.main(['plan', '--groups', 'one-speed']) == 0
    assert '0.2 GB with export --delete-statepoint, 0.4 GB with all statepoints' in capsys.readouterr().out
    assert RR.main(['plan', '--groups', 'triga', 'triga-single-replica']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [' 4.5*' in line for line in lines[1:3]] == [False, True]
    assert next(line for line in lines if line.startswith('hours: ')).endswith('; * estimated')


@pytest.mark.parametrize('seeds, text', [('1,3,5000-5002', 'has the seeds 5000-5002'), ('61', 'has the seeds 61'),
                                         ('1-1000000', 'no seed is larger than 999999')])
def test_a_seed_that_no_group_has_is_refused(tmp_path, capsys, seeds, text):
    for step in (['plan'], ['generate', '--work', str(tmp_path / 'work')]):
        assert RR.main([*step, '--groups', 'triga', 'msre', '--seeds', seeds]) == 2
        assert text in capsys.readouterr().err
    assert not (tmp_path / 'work').exists()


def test_each_group_takes_those_of_the_seeds_that_it_has(tmp_path):
    assert call(tmp_path, 'generate', '--groups', 'triga', 'triga-fixed-source', '--seeds', '2,801') == 0
    assert sorted(str(p.parent.relative_to(tmp_path)) for p in tmp_path.rglob('generated.json')) == [
        'triga-fixed-source/seed801', 'triga/seed002']
    assert call(tmp_path, 'generate', '--groups', 'triga', 'msre-second-salt', '--seeds', '7') == 2
    assert not (tmp_path / 'triga' / 'seed007').exists()


@pytest.mark.parametrize('status', [0, 1, 2])
@pytest.mark.parametrize('options', [['--work', 'w', '--out', 'o', '--write-expected', 'e.json'], ['--help'], []],
                         ids=['options', 'help', 'none'])
def test_numbers_passes_its_options_and_the_status_on(monkeypatch, capsys, status, options):
    """Everything after ``numbers`` belongs to the comparison, --help too; its exit status is that of the step."""
    calls = []
    monkeypatch.setattr(RR, 'subprocess', types.SimpleNamespace(
        run=lambda command, **kw: calls.append(command) or types.SimpleNamespace(returncode=status)))
    assert RR.main(['numbers', *options]) == status
    assert calls == [[sys.executable, str(ROOT / 'scripts' / 'tfm_paper_numbers.py'), *options]]
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize('status', [-9, 3, 137])
def test_numbers_that_was_ended_is_not_a_result(monkeypatch, capsys, status):
    monkeypatch.setattr(RR, 'subprocess', types.SimpleNamespace(
        run=lambda command, **kw: types.SimpleNamespace(returncode=status)))
    assert RR.main(['numbers']) == 2
    assert capsys.readouterr().err == f'tfm_rerun: the comparison was ended (status {status})\n'


def test_numbers_without_its_program(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(RR, 'NUMBERS', tmp_path / 'scripts' / 'none.py')
    assert RR.main(['numbers', '--work', str(tmp_path)]) == 2
    assert capsys.readouterr().err == ('tfm_rerun: the program of the comparison is missing: '
                                       f'{tmp_path / "scripts" / "none.py"}\n')


def test_numbers_of_a_directory_that_is_missing(tmp_path):
    """The real program, called as a user calls it: one line and status 2, no traceback, and nothing written."""
    done = subprocess.run([sys.executable, str(ROOT / 'tools' / 'tfm_rerun.py'), 'numbers', '--work', str(tmp_path / 'work'),
                           '--out', str(tmp_path / 'out')], capture_output=True, text=True,
                          env={k: v for k, v in os.environ.items() if not k.startswith('GIT_')})
    assert done.returncode == 2 and 'Traceback' not in done.stderr and len(done.stderr.splitlines()) == 1
    assert str(tmp_path / 'work') in done.stderr and list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------ generate

def settings_of(d):
    root = ET.parse(d / 'settings.xml').getroot()
    return root, {x.tag: (x.text or '').strip() for x in root}


def test_generate_copies_the_inputs_and_writes_the_settings(tmp_path):
    assert call(tmp_path, 'generate', '--groups', 'triga', 'msre', '--seeds', '3') == 0
    d = tmp_path / 'triga' / 'seed003'
    deck = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
    for name, src in (('geometry.xml', deck / 'geometry.xml'), ('materials.xml', deck / 'materials.xml'),
                      ('tallies.xml', ROOT / 'reactors' / 'tfm_inputs' / 'tallies' / 'triga.xml')):
        assert (d / name).read_bytes() == src.read_bytes()
    root, s = settings_of(d)
    assert (s['particles'], s['batches'], s['inactive'], s['seed']) == ('100000', '150', '50', '3')
    assert [x.tag for x in root][-5:] == ['ifp_n_generation', 'seed', 'source_point', 'output',
                                          'secondary_birth_inheritance']
    assert root.findtext('source_point/batches').split() == [str(n) for n in range(60, 151, 10)]
    assert root.findtext('source_point/separate') == 'true' and root.findtext('secondary_birth_inheritance') == 'true'
    root, _ = settings_of(tmp_path / 'msre' / 'seed003')
    assert root.find('mesh').get('id') == '100' and root.findtext('mesh/dimension') == '16 16 22'
    record = json.loads((d / 'generated.json').read_text())
    assert record['seed'] == 3 and record['inputs_sha256']['settings.xml'] == sha(d / 'settings.xml')


# First 16 digits of the sha256: geometry.xml and materials.xml of the models, then for every set of runs its seeds, its
# model, and settings.xml (of the last seed) and tallies.xml. A change here means that a reader repeats another run.
MODELS = {
    'triga': ('b849d8b85592740b', 'ede8507b2400dbd7'),
    'msre': ('da7856185cd9fed0', '6113a3ca96d0b051'),
    'msre-second-salt': ('da7856185cd9fed0', 'fcd663ab63b985a2'),
    'box': ('594855806baa005a', '3574ec111fd813e0'),
    'slab': ('b8a07c4b27356584', '3574ec111fd813e0')}
INPUTS_OF_OUR_RUNS = {
    'triga': (1, 60, 'triga', '401af61e10276422', 'f6fb770d2d4ae5e2'),
    'msre': (1, 60, 'msre', '689421b269bd1efe', '73999f04d6ea8a3a'),
    'triga-fixed-source': (801, 804, 'triga', '3f68179c10706bd3', '169de19b33816b48'),
    'triga-random-sites': (831, 838, 'triga', '882be63aedf921c8', '169de19b33816b48'),
    'triga-mesh-series/mesh-r2': (1, 5, 'triga', '68a533227b0371e4', 'eead4a07c2d4e6e7'),
    'triga-mesh-series/birth-types': (1, 5, 'triga', '68a533227b0371e4', '274067e776a27614'),
    'triga-five-generations': (21, 32, 'triga', '63a26cf525886c49', 'f01457ab284991d8'),
    'msre-second-salt': (1, 5, 'msre-second-salt', '0e7036c9ad118abd', '7b4020f28e9acddf'),
    'msre-columns-and-time-bins/columns': (801, 802, 'msre', '7a233fa7362c3580', 'f0dd722c2dd41adb'),
    'msre-columns-and-time-bins/columns-second-salt':
        (801, 802, 'msre-second-salt', '7a233fa7362c3580', 'f0dd722c2dd41adb'),
    'msre-columns-and-time-bins/time-bins': (901, 902, 'msre-second-salt', 'de48be6b7a0e23fe', '9ce59ddc72b82fb7'),
    'one-speed/box': (1, 10, 'box', '7c925a04c0119336', 'f5f7964ae043da27'),
    'one-speed/slab': (1, 10, 'slab', '656a3cc509f3e5f2', '7581e47da57a6aad'),
    'diffusion-cross-sections': (2101, 2105, 'triga', 'a253956aab91c4d7', 'c967ee69c8fbc0e7'),
    'triga-single-replica': (1, 1, 'triga', 'e2c3f1721ab62639', '365aed689c0b8e83'),
    'triga-earlier-fixed-source': (701, 702, 'triga', '63abd2b737b84e5a', '169de19b33816b48'),
    'example-box': (1, 3, 'box', '5b818cc83b1a5cb0', 'f5f7964ae043da27'),
    'example-triga': (1, 3, 'triga', '4fe6376b028800fe', '190309311e2c5c4a')}


def test_every_set_has_the_inputs_of_our_runs(tmp_path):
    """The settings of the two column sets hold a source; here it has the energies 1e5 to 5e5 eV with equal weights,
    which five made-up seeds give."""
    sets = {**SETS, **RR.run_sets(CFG, example=True)}
    assert {p: (s.seeds[0], s.seeds[-1]) for p, s in sets.items()} == {p: x[:2] for p, x in INPUTS_OF_OUR_RUNS.items()}
    assert all(s.seeds == list(range(s.seeds[0], s.seeds[-1] + 1)) for s in sets.values())
    for s in sets.values():
        RR.generate_one(CFG, tmp_path, s, s.seeds[-1], 1.0)
    for origin in ('msre', 'msre-second-salt'):
        origin_runs(tmp_path, origin, range(1, 6), 150, lambda seed, batch: [(1e5 * seed, 1.0, 1.0, 1)])
    digits = lambda p: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()[:16]
    for path, (_, last, model, *own) in INPUTS_OF_OUR_RUNS.items():
        if '/columns' in path:
            RR.source_one(CFG, tmp_path, sets, sets[path], last, False)
        d = RR.run_dir(tmp_path, sets[path], last)
        got = [digits(d / f'{n}.xml') for n in ('geometry', 'materials', 'settings', 'tallies')]
        assert got == [*MODELS[model], *own], path
        assert (d / 'mgxs.h5').is_file() == (model in ('box', 'slab')), path


def test_every_fixed_source_run_starts_from_the_listed_seeds():
    """(set, batch, sites) and the first seed of the five for each run."""
    five = {p: {n: r['seeds'] for n, r in SETS[p].spec['source'].get('runs', {}).items()} for p in SETS
            if 'source' in SETS[p].spec}
    assert all(seeds == list(range(seeds[0], seeds[0] + 5)) for runs in five.values() for seeds in runs.values())
    assert {p: {n: seeds[0] for n, seeds in runs.items()} for p, runs in five.items()} == {
        'triga-fixed-source': {801: 1, 802: 6, 803: 11, 804: 16},
        'triga-random-sites': {831: 1, 832: 1, 833: 6, 834: 6, 835: 11, 836: 11, 837: 16, 838: 16},
        'triga-earlier-fixed-source': {701: 1, 702: 1}, 'msre-columns-and-time-bins/time-bins': {901: 1, 902: 1},
        'msre-columns-and-time-bins/columns': {}, 'msre-columns-and-time-bins/columns-second-salt': {}}
    source = lambda p: SETS[p].spec['source']
    assert {p: (source(p)['from'], source(p).get('born')) for p in five} == {
        'triga-fixed-source': ('triga', 'prompt'), 'triga-random-sites': ('triga', 'any'),
        'triga-earlier-fixed-source': ('triga-mesh-series/birth-types', 'any'),
        'msre-columns-and-time-bins/time-bins': ('msre-second-salt', 'any'),
        'msre-columns-and-time-bins/columns': ('msre', None),
        'msre-columns-and-time-bins/columns-second-salt': ('msre-second-salt', None)}
    keys = ('seeds', 'batch', 'salt_material', 'basket_material')
    for p in ('columns', 'columns-second-salt'):
        assert [source(f'msre-columns-and-time-bins/{p}')[k] for k in keys] == [[1, 2, 3, 4, 5], 150, 11, 32]
    for p in ('triga-fixed-source', 'triga-earlier-fixed-source', 'msre-columns-and-time-bins/time-bins'):
        assert {r['batch'] for r in source(p)['runs'].values()} == {150} and 'sites_per_seed' not in source(p)


def test_generate_of_the_one_speed_box(tmp_path):
    """The deck's settings with the numbers of the run, and the cross sections of D = 1, sigma_a = 0.01."""
    assert call(tmp_path, 'generate', '--groups', 'one-speed/box', '--seeds', '7', '--scale', '0.1') == 0
    d = tmp_path / 'one-speed' / 'box' / 'seed007'
    deck = (ROOT / 'reactors' / 'tfm_inputs' / 'one_speed_box' / 'settings.xml').read_text()
    assert (d / 'settings.xml').read_text() == deck.replace('<particles>100000<', '<particles>10000<').replace(
        '<seed>1<', '<seed>7<')
    with h5py.File(d / 'mgxs.h5', 'r') as f:
        x = f['msr_1g_baseline/294K']
        for name, value in {'total': 1 / 3, 'absorption': 0.01, 'prompt-nu-fission': 0.009936,
                            'delayed-nu-fission': 6.4e-5, 'decay-rate': 0.0784, 'inverse-velocity': 1 / 2.2e5,
                            'scatter_data/scatter_matrix': 1 / 3 - 0.01}.items():
            assert np.ravel(x[name][()]) == pytest.approx([value], rel=1e-12), name


def test_generate_scales_the_particles_only_and_never_overwrites(tmp_path, capsys):
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1', '--scale', '0.1') == 0
    d = tmp_path / 'triga' / 'seed001'
    _, s = settings_of(d)
    assert (s['particles'], s['batches'], s['inactive']) == ('10000', '150', '50')
    (d / 'materials.xml').write_text('changed by hand')
    capsys.readouterr()
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1', '--scale', '0.1') == 0
    assert capsys.readouterr().out.strip() == 'triga seed 1: there'
    assert (d / 'materials.xml').read_text() == 'changed by hand'
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1') == 2
    assert '10000 histories per batch, not 100000' in capsys.readouterr().err
    assert settings_of(d)[1]['particles'] == '10000'
    # a run that this program did not generate
    other = tmp_path / 'triga' / 'seed002'
    other.mkdir()
    (other / 'run.json').write_text('{}')
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '2') == 2
    assert [p.name for p in other.iterdir()] == ['run.json']


# ----------------------------------------------------------------------- run

BOX = ('--groups', 'one-speed/box', '--seeds', '1')


def test_run_finished_cut_off_and_changed(tmp_path, openmc, capsys, monkeypatch):
    monkeypatch.setenv('FAKE_COMMIT', 'abcdef0123')          # not a commit that the list names
    work = tmp_path / 'work'
    d = work / 'one-speed' / 'box' / 'seed001'
    run = lambda: call(work, 'run', *BOX, '--openmc', openmc.path, '--threads', '3')
    assert run() == 3 and 'no run is generated' in capsys.readouterr().err          # asked for, and not there
    assert openmc.calls() == []
    assert call(work, 'generate', *BOX, '--scale', '0.01') == 0
    d.joinpath('statepoint.120.h5').write_bytes(b'left by a run that was cut off')
    assert run() == 0 and len(openmc.calls()) == 1
    assert openmc.calls()[0].startswith(f'{d} -s 3 ')
    record = json.loads((d / 'run.json').read_text())
    assert record['threads'] == 3 and record['statepoint'] == 'statepoint.120.h5'
    assert record['openmc_sha256'] == sha(openmc.path) and record['commit'] == 'abcdef0123'
    assert f'ours was {SETS["one-speed/box"].spec["commit"]}' in capsys.readouterr().out
    assert run() == 0 and len(openmc.calls()) == 1
    d.joinpath('settings.xml').write_text('<settings/>')
    assert run() == 2 and 'settings.xml changed' in capsys.readouterr().err


@pytest.mark.parametrize('step', ['run', 'source', 'export'])
def test_a_stray_model_xml_is_refused_before_anything_is_done(tmp_path, openmc, monkeypatch, capsys, step):
    """OpenMC would run model.xml in place of the files that the step generate wrote."""
    tool = FakeExporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    if step == 'run':
        args = (*BOX, '--openmc', openmc.path)
        assert call(tmp_path, 'generate', *BOX, '--scale', '0.01') == 0
        d = tmp_path / 'one-speed' / 'box' / 'seed001'
    elif step == 'source':
        args = ('--groups', 'triga-fixed-source', '--seeds', '801')
        assert call(tmp_path, 'generate', *args) == 0
        origin_runs(tmp_path, 'triga', range(1, 6), 150, prompt_mix)
        d = tmp_path / 'triga-fixed-source' / 'seed801'
    else:
        args = ('--groups', 'msre', '--seeds', '1', '--delete-statepoint')
        d = ran(tmp_path, openmc, 'msre', 1, 'statepoint.150.h5')
    (d / 'model.xml').write_text('<model/>')
    before = sorted(p.name for p in d.iterdir())
    capsys.readouterr()
    assert call(tmp_path, step, *args) == 2
    assert 'model.xml is not of this program' in capsys.readouterr().err
    assert openmc.calls() == [] and tool.calls == [] and sorted(p.name for p in d.iterdir()) == before


@pytest.mark.parametrize('mode', ['fail', 'no-summary', 'no-statepoint'])
def test_a_run_that_fails_ends_with_1_and_is_not_recorded(tmp_path, openmc, monkeypatch, capsys, mode):
    assert call(tmp_path / 'work', 'generate', *BOX, '--scale', '0.01') == 0
    monkeypatch.setenv('FAKE_MODE', mode)
    assert call(tmp_path / 'work', 'run', *BOX, '--openmc', openmc.path) == 1
    assert 'openmc.log' in capsys.readouterr().err
    assert not (tmp_path / 'work' / 'one-speed' / 'box' / 'seed001' / 'run.json').exists()


def test_run_needs_an_executable_and_the_nuclear_data(tmp_path, openmc, capsys, monkeypatch):
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1') == 0
    args = ('run', '--groups', 'triga', '--openmc')
    assert call(tmp_path, *args, tmp_path / 'none') == 2
    assert call(tmp_path, *args, openmc.path) == 2
    assert 'OPENMC_CROSS_SECTIONS' in capsys.readouterr().err and openmc.calls() == []
    data = tmp_path / 'cross_sections.xml'
    data.write_text('<cross_sections/>')
    other = tmp_path / 'other.xml'
    other.write_text('<cross_sections/>')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(other))           # the option comes before the variable
    assert call(tmp_path, *args, openmc.path, '--cross-sections', data) == 0
    assert openmc.calls()[0].endswith(f' {data}')
    assert json.loads((tmp_path / 'triga' / 'seed001' / 'run.json').read_text())['cross_sections'] == str(data)


LIBRARY_NOTE = 'is not the cross_sections.xml of our runs (sha256); configs/tfm/rerun.yaml says which library that is'


def config_for(library, path):
    """The list of the runs, with the sha256 of ``library`` as that of our nuclear data."""
    text, ours = RR.CONFIG.read_text(), CFG['openmc']['cross_sections_sha256']
    assert text.count(ours) == 1
    path.write_text(text.replace(ours, sha(library)))
    return path


def notes(capsys):
    """The lines on another library, whole."""
    out = capsys.readouterr()
    assert LIBRARY_NOTE not in out.err
    return [x for x in out.out.splitlines() if 'cross_sections.xml of our runs' in x]


def test_another_library_is_noted_before_a_run_and_never_refused(tmp_path, openmc, data, capsys):
    """Once for all runs of a call; not when all of them are there, for then nothing is computed with it."""
    assert CFG['openmc']['cross_sections_sha256'] == '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'
    work = tmp_path / 'work'
    assert call(work, 'generate', '--groups', 'triga', '--seeds', '1-3') == 0
    capsys.readouterr()
    args = ('--groups', 'triga', '--seeds')
    assert run_triga(work, openmc, *args, '1-2') == 0
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert out.err == '' and lines.count(f'note: {data} {LIBRARY_NOTE}') == 1 == out.out.count(LIBRARY_NOTE)
    first = next(i for i, x in enumerate(lines) if x.startswith('triga seed 1'))
    assert lines.index(f'note: {data} {LIBRARY_NOTE}') < first and len(openmc.calls()) == 2
    assert run_triga(work, openmc, *args, '1-2') == 0 and notes(capsys) == [] and len(openmc.calls()) == 2
    assert run_triga(work, openmc, *args, '1-3') == 0                  # one of the three is still to be computed
    assert len(notes(capsys)) == 1 and len(openmc.calls()) == 3


def test_our_library_gives_no_note_and_the_option_comes_first(tmp_path, openmc, data, monkeypatch, capsys):
    ours = tmp_path / 'ours.xml'
    ours.write_text('<cross_sections><library/></cross_sections>')
    config = config_for(ours, tmp_path / 'runs.yaml')
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1-3', '--config', config) == 0
    args = ('--groups', 'triga', '--config', config, '--seeds')
    capsys.readouterr()
    assert run_triga(tmp_path, openmc, *args, '1', '--cross-sections', ours) == 0       # the variable names ``data``
    assert notes(capsys) == []
    assert run_triga(tmp_path, openmc, *args, '2') == 0
    assert notes(capsys) == [f'note: {data} {LIBRARY_NOTE}']
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(ours))
    assert run_triga(tmp_path, openmc, *args, '3', '--cross-sections', data) == 0
    assert notes(capsys) == [f'note: {data} {LIBRARY_NOTE}'] and len(openmc.calls()) == 3


def test_one_speed_runs_have_no_note_on_the_library(tmp_path, openmc, data, capsys):
    assert call(tmp_path, 'generate', *BOX, '--scale', '0.01') == 0
    capsys.readouterr()
    assert call(tmp_path, 'run', *BOX, '--openmc', openmc.path) == 0
    assert notes(capsys) == []
    assert call(tmp_path / 'example', 'example', '--part', 'box', '--openmc', openmc.path, '--threads', '1') == 0
    assert notes(capsys) == [] and len(openmc.calls()) == 4


def test_the_library_is_noted_only_for_a_reactor_run_that_starts(tmp_path, openmc, data, capsys):
    """Not for a one-speed run beside a finished TRIGA run, nor for a run whose source is missing."""
    generate = lambda group, seed: call(tmp_path, 'generate', '--groups', group, '--seeds', seed, '--scale', '0.01')
    assert generate('triga', '1') == 0 and run_triga(tmp_path, openmc) == 0
    assert generate('one-speed/box', '1') == 0
    capsys.readouterr()
    assert run_triga(tmp_path, openmc) == 0 and notes(capsys) == [] and len(openmc.calls()) == 2
    assert generate('triga-fixed-source', '801') == 0
    capsys.readouterr()
    assert run_triga(tmp_path, openmc, '--groups', 'triga-fixed-source') == 3 and notes(capsys) == []
    assert run_triga(tmp_path, openmc) == 3 and notes(capsys) == [] and len(openmc.calls()) == 2
    assert generate('one-speed/box', '2') == generate('triga', '2') == 0          # one of each kind is pending
    capsys.readouterr()
    assert run_triga(tmp_path, openmc) == 3 and len(openmc.calls()) == 4
    assert notes(capsys) == [f'note: {data} {LIBRARY_NOTE}']


@pytest.mark.parametrize('by', ['option', 'variable'])
def test_a_missing_library_is_an_error_and_no_note(tmp_path, openmc, data, monkeypatch, capsys, by):
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1') == 0
    gone, args = tmp_path / 'gone.xml', ('--groups', 'triga')
    if by == 'option':
        args += ('--cross-sections', gone)
    else:
        monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(gone))
    capsys.readouterr()
    assert run_triga(tmp_path, openmc, *args) == 2
    out = capsys.readouterr()
    assert 'set OPENMC_CROSS_SECTIONS, or --cross-sections' in out.err and 'our runs (sha256)' not in out.out
    assert openmc.calls() == []


def test_a_fixed_source_run_waits_for_its_source(tmp_path, openmc, capsys):
    args = ('--groups', 'triga-fixed-source', '--seeds', '801')
    assert call(tmp_path, 'generate', *args) == 0
    data = tmp_path / 'cross_sections.xml'
    data.write_text('<cross_sections/>')
    assert call(tmp_path, 'run', *args, '--openmc', openmc.path, '--cross-sections', data) == 3
    out = capsys.readouterr()
    assert 'triga-fixed-source seed 801: not run, its source is missing (step source)' in out.out
    assert 'without a source (step source): triga-fixed-source seed 801' in out.err and openmc.calls() == []
    # another run goes on, and the one that waits is still named
    assert call(tmp_path, 'generate', '--groups', 'triga', '--seeds', '1') == 0
    assert call(tmp_path, 'run', '--openmc', openmc.path, '--cross-sections', data) == 3
    assert 'without a source (step source): triga-fixed-source seed 801' in capsys.readouterr().err
    assert len(openmc.calls()) == 1 and (tmp_path / 'triga' / 'seed001' / 'run.json').is_file()
    with pytest.raises(RR.RerunError, match='no source.h5'):
        RR.run_one(tmp_path, SETS['triga-fixed-source'], 801, openmc.path, 1, dict(os.environ), {})
    assert len(openmc.calls()) == 1


def test_a_finished_run_does_not_wait_for_its_source(tmp_path, openmc, data, capsys):
    """Its record is enough: without source.json it is there, and only the run that has not been done is waiting."""
    args = ('--groups', 'triga-fixed-source', '--seeds')
    assert call(tmp_path, 'generate', *args, '801-802') == 0
    d = finished(tmp_path, 'triga-fixed-source', 801)
    assert not (d / 'source.json').exists()
    before = files_of(d)
    assert run_triga(tmp_path, openmc, *args, '801') == 0
    out = capsys.readouterr()
    assert 'triga-fixed-source seed 801: there\n' in out.out and 'source is missing' not in out.out and out.err == ''
    assert run_triga(tmp_path, openmc, *args, '801-802') == 3
    out = capsys.readouterr()
    assert out.err == 'tfm_rerun: missing: without a source (step source): triga-fixed-source seed 802\n'
    assert 'seed 801: there\n' in out.out and openmc.calls() == [] and files_of(d) == before


def run_triga(work, openmc, *args, step='run'):
    return call(work, step, *args, *(('--openmc', openmc.path, '--threads', '1') if step == 'run' else ()))


@pytest.mark.parametrize('step', ['run', 'export'])
def test_runs_that_are_not_generated_are_named(tmp_path, openmc, data, monkeypatch, capsys, step):
    monkeypatch.setattr(RR, 'exporter', lambda tool=FakeExporter(): tool)
    work = tmp_path / 'work'
    do = lambda *args: run_triga(work, openmc, *args, step=step)
    assert do('--groups', 'triga') == 3
    assert f'no run is generated in {work}; not generated: any run of triga' in capsys.readouterr().err
    assert call(work, 'generate', '--groups', 'triga', '--seeds', '1-2') == 0
    assert call(work, 'generate', '--groups', 'msre', '--seeds', '1') == 0
    if step == 'export':
        assert run_triga(work, openmc, '--groups', 'triga', '--seeds', '1') == 0
        capsys.readouterr()
        assert do('--groups', 'triga', '--seeds', '1-2') == 3
        assert capsys.readouterr().err == 'tfm_rerun: missing: not run yet: triga seed 2\n'
        assert (work / 'triga' / 'seed001' / 'export' / 'manifest.json').is_file()
        assert run_triga(work, openmc) == 0
    capsys.readouterr()
    # the groups alone, or nothing: some seeds are enough, and a note tells how many
    assert do('--groups', 'triga', 'msre') == 0
    out = capsys.readouterr()
    assert out.err == '' and 'note: triga: 2 of its 60 runs are generated' in out.out
    assert 'note: msre: 1 of its 60 runs are generated' in out.out
    assert do() == 0 and 'note:' not in capsys.readouterr().out
    # a group without any run
    assert do('--groups', 'triga', 'one-speed') == 3
    assert capsys.readouterr().err == 'tfm_rerun: missing: not generated: any run of one-speed\n'
    # seeds: each of them in the groups named, or in every group that has a run
    assert do('--groups', 'triga', '--seeds', '1-4,7') == 3
    assert capsys.readouterr().err == 'tfm_rerun: missing: not generated: triga seeds 3, 4, 7\n'
    assert do('--seeds', '1-3,801') == 3
    assert capsys.readouterr().err == ('tfm_rerun: missing: not generated: triga seed 3, msre seeds 2, 3, '
                                       'seeds 801 of any group\n')
    assert do('--groups', 'triga', '--seeds', '1,61') == 2


def test_a_failed_run_is_told_before_what_is_missing(tmp_path, openmc, data, monkeypatch, capsys):
    """Five of the seeds 1 to 6 are generated and 4 is finished: 1 runs, 2 fails, and 3 and 5 are not started."""
    work, args = tmp_path / 'work', ('--groups', 'triga', '--seeds')
    assert call(work, 'generate', *args, '1-5') == 0 and run_triga(work, openmc, *args, '4') == 0
    monkeypatch.setenv('FAKE_FAIL', 'seed002')
    capsys.readouterr()
    assert run_triga(work, openmc, *args, '1-6') == 1
    err = capsys.readouterr().err
    assert f'{work / "triga" / "seed002"}: OpenMC ended with status 4; see openmc.log there' in err
    assert '; 2 not started after it: triga seeds 3, 5; not generated: triga seed 6\n' in err
    assert [Path(c.split(' -s ')[0]).name for c in openmc.calls()] == ['seed004', 'seed001', 'seed002']
    assert sorted(p.parent.name for p in work.rglob('run.json')) == ['seed001', 'seed004']


def test_old_results_are_deleted_before_a_run_and_the_source_is_kept(tmp_path, openmc, data, monkeypatch, capsys):
    """The executable ends with 0 and writes nothing but the names of the files that it finds."""
    args = ('--groups', 'triga-fixed-source', '--seeds', '801')
    assert call(tmp_path, 'generate', *args) == 0
    origin_runs(tmp_path, 'triga', range(1, 6), 150, prompt_mix)
    assert call(tmp_path, 'source', *args) == 0
    d = tmp_path / 'triga-fixed-source' / 'seed801'
    before = sha(d / 'source.h5')
    old = ['statepoint.200.h5', 'statepoint.100.h5', 'source.100.h5', 'bank.100.h5', 'summary.h5', 'tallies.out']
    for name in old:
        (d / name).write_bytes(b'of an earlier attempt')
    monkeypatch.setenv('FAKE_MODE', 'nothing')
    assert run_triga(tmp_path, openmc, *args) == 1
    assert 'OpenMC ended with status 0 but wrote no results' in capsys.readouterr().err
    seen = (d / 'openmc.log').read_text()
    assert "'source.h5'" in seen and not [name for name in old if f"'{name}'" in seen]
    assert not (d / 'run.json').exists() and sha(d / 'source.h5') == before


def test_a_run_stays_locked_while_openmc_goes_on(tmp_path, openmc, data, monkeypatch, capsys):
    """This program is killed; OpenMC goes on, and a second run leaves it alone until it has ended."""
    fcntl = pytest.importorskip('fcntl')
    work, args, go = tmp_path / 'work', ('--groups', 'triga', '--seeds', '1'), tmp_path / 'go'
    d = work / 'triga' / 'seed001'
    assert call(work, 'generate', *args) == 0
    tool = subprocess.Popen([sys.executable, str(ROOT / 'tools' / 'tfm_rerun.py'), 'run', '--work', str(work), *args,
                             '--openmc', str(openmc.path), '--threads', '1'], stdout=subprocess.DEVNULL,
                            env={**os.environ, 'FAKE_MODE': 'wait', 'FAKE_GO': str(go)})
    end = time.monotonic() + 50
    try:
        while not openmc.calls() and tool.poll() is None and time.monotonic() < end:
            time.sleep(0.02)
        tool.kill()
        tool.wait(timeout=30)
        assert len(openmc.calls()) == 1
        (d / 'summary.h5').write_bytes(b'of the run that goes on')
        assert run_triga(work, openmc, *args) == 3
        out = capsys.readouterr()
        assert out.err == 'tfm_rerun: missing: running in another process: triga seed 1\n'
        assert len(openmc.calls()) == 1 and (d / 'summary.h5').read_bytes() == b'of the run that goes on'
    finally:
        go.touch()
    with open(d / 'run.lock', 'a') as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                assert time.monotonic() < end
                time.sleep(0.02)
    # nobody recorded that run, so it is made again
    assert (d / 'statepoint.150.h5').is_file() and not (d / 'run.json').exists()
    assert run_triga(work, openmc, *args) == 0 and len(openmc.calls()) == 2


def test_a_locked_run_does_not_stop_the_others(tmp_path, openmc, data, capsys):
    fcntl = pytest.importorskip('fcntl')
    args = ('--groups', 'triga', '--seeds', '1-3')
    assert call(tmp_path, 'generate', *args) == 0
    with open(tmp_path / 'triga' / 'seed002' / 'run.lock', 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert run_triga(tmp_path, openmc, *args) == 3
        assert capsys.readouterr().err.endswith('missing: running in another process: triga seed 2\n')
        assert len(openmc.calls()) == 2
    assert run_triga(tmp_path, openmc, *args) == 0 and len(openmc.calls()) == 3


def test_a_run_that_has_just_been_finished_and_a_disk_without_locks(tmp_path, openmc, data, monkeypatch, capsys):
    fcntl = pytest.importorskip('fcntl')
    args = ('--groups', 'triga', '--seeds')
    assert call(tmp_path, 'generate', *args, '1-2') == 0
    d = tmp_path / 'triga' / 'seed001'

    def other_process(*_):          # it held the lock, and it has recorded its run when the lock is free
        (d / 'statepoint.150.h5').write_bytes(b'results')
        (d / 'run.json').write_text('{}')
    monkeypatch.setattr(fcntl, 'flock', other_process)
    capsys.readouterr()
    assert run_triga(tmp_path, openmc, *args, '1') == 0 and openmc.calls() == []
    assert (d / 'statepoint.150.h5').read_bytes() == b'results'
    assert 'triga seed 1: there' in capsys.readouterr().out

    def no_locks(*_):
        raise OSError(95, 'not supported')
    monkeypatch.setattr(fcntl, 'flock', no_locks)
    assert run_triga(tmp_path, openmc, *args, '2') == 0 and len(openmc.calls()) == 1
    assert 'cannot be locked' in capsys.readouterr().out


def test_the_note_on_the_build(tmp_path, openmc, data, monkeypatch, capsys):
    """triga was run with 407ddfefc and one-speed with 93628b560; one build of the first is right for both."""
    assert call(tmp_path, 'generate', '--groups', 'triga', 'one-speed/slab', '--seeds', '1') == 0

    def notes(commit, group):
        monkeypatch.setenv('FAKE_COMMIT', commit)
        capsys.readouterr()
        assert run_triga(tmp_path, openmc, '--groups', group, '--seeds', '1') == 0
        return [x for x in capsys.readouterr().out.splitlines() if x.startswith(('note: commit', 'note: this OpenMC'))]
    assert notes('407ddfefc6eb', 'triga') == []
    assert notes('407ddfefc6eb', 'one-speed/slab') == [
        'note: commit 93628b560 made our runs of one-speed/slab; your build of 407ddfefc is right for them too']
    note, = notes('93628b560aaa', 'triga')
    assert 'this OpenMC prints commit 93628b560aaa; ours was 407ddfefc for triga' in note
    assert note.endswith('One build is enough for all groups: commit 407ddfefc')
    assert notes('93628b560aaa', 'one-speed/slab') == []


@pytest.mark.parametrize('text, says', [
    ('[1, 2]', 'no '), ('{"particles_per_batch": 100000}', 'no inputs_sha256'), ('{"seed"', '')],
    ids=['list', 'keys', 'cut-off'])
def test_a_damaged_record_is_named(tmp_path, openmc, data, capsys, text, says):
    args = ('--groups', 'triga', '--seeds', '1')
    assert call(tmp_path, 'generate', *args) == 0
    path = tmp_path / 'triga' / 'seed001' / 'generated.json'
    path.write_text(text)
    capsys.readouterr()
    assert run_triga(tmp_path, openmc, *args) == 2
    assert f'{path} is damaged: {says}' in capsys.readouterr().err and openmc.calls() == []
    if says != 'no inputs_sha256':          # generate needs the histories only
        assert call(tmp_path, 'generate', *args) == 2 and f'{path} is damaged' in capsys.readouterr().err


# -------------------------------------------------------------------- source

def origin_runs(work, set_path, seeds, batch, rows_of):
    for seed in seeds:
        finished(work, set_path, seed, {f'source.{batch}.h5': rows_of(seed, batch)})


def prompt_mix(seed, batch):
    """Four sites; the second is born delayed. E names seed, batch, and position."""
    return [(1000 * seed + batch + j / 10, 5.0, 1.0, int(j == 1)) for j in range(4)]


def test_source_joins_the_prompt_sites_in_the_order_of_the_seeds(tmp_path, capsys):
    args = ('--groups', 'triga-fixed-source', '--seeds', '801')
    assert call(tmp_path, 'generate', *args) == 0
    d = tmp_path / 'triga-fixed-source' / 'seed801'
    assert not (d / 'source.h5').exists() and ET.parse(d / 'settings.xml').getroot().findtext(
        'run_mode') == 'fixed source'
    origin_runs(tmp_path, 'triga', [5, 3, 1, 4], 150, prompt_mix)
    two = finished(tmp_path, 'triga', 2)           # finished, but without the sites of the batch

    def waits():
        assert call(tmp_path, 'source', *args) == 3
        out = capsys.readouterr()
        assert 'triga-fixed-source seed 801: waits for triga seeds 2\n' in out.out
        assert 'waiting for other runs: triga-fixed-source seed 801;' in out.err and not (d / 'source.h5').exists()
    waits()
    sites(two / 'statepoint.150.h5', prompt_mix(2, 150))
    (two / 'run.json').unlink()                    # the sites are there, but the run has not ended
    waits()
    (two / 'run.json').write_text('{}')
    assert call(tmp_path, 'source', *args) == 0
    got = read(d / 'source.h5')
    assert got['E'].tolist() == [1000 * s + 150 + j / 10 for s in (1, 2, 3, 4, 5) for j in (0, 2, 3)]
    assert got['time'].tolist() == [0.0] * 15 and got['delayed_group'].tolist() == [0] * 15
    assert got['wgt'].tolist() == [1.0] * 15
    with h5py.File(d / 'source.h5', 'r') as f:
        assert f.attrs['filetype'] == b'source' and f.attrs['version'].tolist() == [18, 2]
    record = json.loads((d / 'source.json').read_text())
    assert record['sites'] == 15 and record['batch'] == 150 and record['seeds_missing'] == []
    assert json.loads((d / 'generated.json').read_text())['inputs_sha256']['source.h5'] == sha(d / 'source.h5')
    before = sha(d / 'source.h5')
    assert call(tmp_path, 'source', *args) == 0 and sha(d / 'source.h5') == before


def test_source_counts_the_named_groups_that_have_run(tmp_path, capsys):
    """A group that only gives its sites may be named too; it is missing only if it has no run, or not the seed."""
    source = lambda *args: (call(tmp_path, 'source', '--groups', *args), capsys.readouterr().err)
    assert call(tmp_path, 'generate', '--groups', 'triga', 'triga-fixed-source', '--seeds', '1-5,801') == 0
    origin_runs(tmp_path, 'triga', range(1, 6), 150, prompt_mix)
    for _ in range(2):          # written, and there
        assert source('triga', 'triga-fixed-source') == (0, '')
    assert (tmp_path / 'triga-fixed-source' / 'seed801' / 'source.h5').is_file()
    assert source('triga', 'triga-fixed-source', '--seeds', '1-5,801') == (0, '')
    assert source('triga', 'msre', 'triga-fixed-source') == (3, 'tfm_rerun: missing: not generated: any run of msre\n')
    assert source('triga', 'triga-fixed-source', '--seeds', '4-7,801,802') == (
        3, 'tfm_rerun: missing: not generated: triga seeds 6, 7, triga-fixed-source seed 802\n')
    assert source('triga')[0] == 2          # none of its runs starts from other runs


def test_source_with_fewer_seeds_only_with_partial(tmp_path, capsys):
    args = ('--groups', 'triga-fixed-source', '--seeds', '802')
    d = tmp_path / 'triga-fixed-source' / 'seed802'
    assert call(tmp_path, 'source', *args) == 3
    assert 'not generated: triga-fixed-source seed 802' in capsys.readouterr().err
    assert call(tmp_path, 'generate', *args) == 0
    assert call(tmp_path, 'source', *args, '--partial') == 3          # not one seed is there
    origin_runs(tmp_path, 'triga', [9, 7], 150, prompt_mix)
    assert call(tmp_path, 'source', *args) == 3 and not (d / 'source.h5').exists()
    assert 'waits for triga seeds 6, 8, 10' in capsys.readouterr().out
    assert call(tmp_path, 'source', *args, '--partial') == 0
    assert read(d / 'source.h5')['E'][[0, -1]].tolist() == [7150.0, 9150.3]
    assert json.loads((d / 'source.json').read_text())['seeds_missing'] == [6, 8, 10]


def test_a_partial_source_is_named_in_every_later_step(tmp_path, openmc, data, monkeypatch, capsys):
    """Also after the missing seeds have run, and also for an export that was written before."""
    monkeypatch.setattr(RR, 'exporter', lambda tool=FakeExporter(): tool)
    args = ('--groups', 'triga-fixed-source', '--seeds')
    mark = 'PARTIAL source, without triga seeds 1, 4, 5'
    assert call(tmp_path, 'generate', *args, '801,802') == 0
    origin_runs(tmp_path, 'triga', [2, 3, *range(6, 11)], 150, prompt_mix)
    assert call(tmp_path, 'source', *args, '801,802', '--partial') == 0
    origin_runs(tmp_path, 'triga', [1, 4, 5], 150, prompt_mix)
    d, whole = (tmp_path / 'triga-fixed-source' / f'seed{n}' for n in (801, 802))
    capsys.readouterr()

    def lines(step, *more):
        assert run_triga(tmp_path, openmc, *args, '801,802', *more, step=step) == 0
        out = capsys.readouterr().out.splitlines()
        assert not [line for line in out if '802' in line and 'PARTIAL' in line]
        return next(line for line in out if line.startswith('triga-fixed-source seed 801: '))
    before = sha(d / 'source.h5')
    assert lines('source').endswith(f'there; {mark}; for all seeds delete {d} and repeat from the step generate on')
    assert sha(d / 'source.h5') == before
    assert lines('generate').endswith(f'there; {mark}')
    assert 'running, log in' in (first := lines('run')) and first.endswith(mark)
    assert lines('run').endswith(f'there; {mark}')
    assert lines('export').endswith(f'2 written; {mark}')
    want = {'from': 'triga', 'seeds_used': [2, 3], 'seeds_missing': [1, 4, 5]}
    for name in ('export_A', 'export_R1'):
        assert want.items() <= json.loads((d / name / 'partial_source.json').read_text()).items()
        assert not (whole / name / 'partial_source.json').exists()
    (d / 'export_A' / 'partial_source.json').unlink()
    assert lines('export', '--delete-statepoint').endswith(f'there; {mark}, statepoint deleted')
    assert want.items() <= json.loads((d / 'export_A' / 'partial_source.json').read_text()).items()


def test_random_sites_of_each_file(tmp_path):
    """Site j of a file is taken if the sha256 of 'draw:sha256 of the file:j' is one of the smallest."""
    cfg = copy.deepcopy(CFG)
    cfg['groups']['triga-random-sites']['source']['sites_per_seed'] = 3
    sets = RR.run_sets(cfg)
    s = sets['triga-random-sites']
    for seed in (831, 832):
        RR.generate_one(cfg, tmp_path, s, seed, 1.0)
    rows = lambda seed, batch: [(1000 * seed + batch + j / 100, 2.0, 1.0, j % 2) for j in range(8)]
    for seed in range(1, 6):
        finished(tmp_path, 'triga', seed, {f'source.{b}.h5': rows(seed, b) for b in (130, 150)})
    for seed, batch, draw in ((831, 150, 901), (832, 130, 902)):
        assert RR.source_one(cfg, tmp_path, sets, s, seed, False) == '15 sites'
        want = []
        for origin in range(1, 6):
            h = sha(tmp_path / 'triga' / f'seed{origin:03d}' / f'source.{batch}.h5')
            keys = {j: hashlib.sha256(f'{draw}:{h}:{j}'.encode()).hexdigest() for j in range(8)}
            want += [rows(origin, batch)[j][0] for j in sorted(sorted(keys, key=keys.get)[:3])]
        got = read(RR.run_dir(tmp_path, s, seed) / 'source.h5')
        assert got['E'].tolist() == want and not got['time'].any()
    assert 1 in got['delayed_group']          # born prompt or delayed: all are taken


def test_random_sites_runs_take_the_listed_batches_and_draws():
    spec = SETS['triga-random-sites'].spec
    assert spec['source']['sites_per_seed'] == 10000 and spec['source']['born'] == 'any'
    runs = spec['source']['runs']
    assert [(runs[n]['seeds'][0], runs[n]['batch'], runs[n]['draw']) for n in range(831, 839)] == [
        (1, 150, 901), (1, 130, 902), (6, 150, 903), (6, 130, 904), (11, 150, 905), (11, 130, 906),
        (16, 150, 907), (16, 130, 908)]
    assert RR.random_sites(5, 5, 1, 'x').tolist() == [0, 1, 2, 3, 4]
    with pytest.raises(RR.RerunError):
        RR.random_sites(5, 6, 1, 'x')


def test_column_sources_are_uniform_in_the_salt_of_each_bin(tmp_path):
    args = ('--groups', 'msre-columns-and-time-bins/columns', '--seeds', '801')
    assert call(tmp_path, 'generate', *args) == 0
    d = tmp_path / 'msre-columns-and-time-bins' / 'columns' / 'seed801'
    assert not (d / 'settings.xml').exists()
    for seed in range(1, 6):          # one prompt site, two delayed ones of weight 1 and seed
        finished(tmp_path, 'msre', seed, {'statepoint.150.h5': [
            (9e6, 1.0, 1.0, 0), (100.0 * seed, 1.0, 1.0, 1), (100.0 * seed + 1, 1.0, float(seed), 6)]})
    assert call(tmp_path, 'source', *args) == 0
    root = ET.parse(d / 'settings.xml').getroot()
    assert root.findtext('run_mode') == 'fixed source' and root.findtext('seed') == '801'
    assert root.findtext('create_fission_neutrons') == 'false' and root.findtext('inactive') is None
    spectra = {x.findtext('energy/parameters') for x in root.findall('source')}
    values = [float(v) for v in spectra.pop().split()]
    assert not spectra
    assert values[:10] == [e for seed in range(1, 6) for e in (100.0 * seed, 100.0 * seed + 1)]
    assert values[10:] == pytest.approx([w / 20 for seed in range(1, 6) for w in (1, seed)], rel=1e-14)
    with open(ROOT / 'reactors' / 'tfm_inputs' / 'msre_salt_volumes.csv') as f:
        table = [r for r in csv.DictReader(f) if r['mesh'] == 'C2']
    full = [r for r in table if float(r['salt_volume_cm3']) > 0 or float(r['basket_volume_cm3']) > 0]
    assert len(full) == 298
    sources = iter(root.findall('source'))
    for r in full:
        salt, basket = float(r['salt_volume_cm3']), float(r['basket_volume_cm3'])
        parts = [(11, salt)] + ([(32, BASKET * basket)] if basket > 0 else [])
        for material, volume in parts:
            x = next(sources)
            assert int(x.findtext('constraints/domain_ids')) == material
            assert float(x.get('strength')) == pytest.approx(volume / (salt + BASKET * basket) / 298, rel=1e-13)
            assert x.find('space/r').get('parameters').split()[:2] == [r['r_lower_cm'], r['r_upper_cm']]
            assert x.find('space/z').get('parameters').split() == [r['z_lower_cm'], r['z_upper_cm']]
    assert next(sources, None) is None
    assert any(float(r['basket_volume_cm3']) > 0 for r in full)


# ------------------------------------------------------------------- volumes

def test_volumes(tmp_path, capsys, monkeypatch):
    assert call(tmp_path, 'volumes') == 0 and call(tmp_path, 'volumes') == 0
    with open(ROOT / 'reactors' / 'tfm_inputs' / 'msre_salt_volumes.csv') as f:
        table = list(csv.DictReader(f))
    with np.load(tmp_path / 'msre_volumes.npz') as z:
        arrays = dict(z)
    for mesh, n in (('C2', 336), ('C1', 98)):
        rows = [r for r in table if r['mesh'] == mesh]
        column = lambda k: np.array([float(r[k]) for r in rows])
        assert len(rows) == n
        np.testing.assert_array_equal(arrays[f'{mesh}_bin_volume_cm3'], column('bin_volume_cm3'))
        np.testing.assert_array_equal(arrays[f'{mesh}_salt_volume_cm3'], column('salt_volume_cm3'))
        np.testing.assert_allclose(arrays[f'{mesh}_salt_eq_volume_cm3'],
                                   column('salt_volume_cm3') + BASKET * column('basket_volume_cm3'), rtol=1e-14)
    np.savez(tmp_path / 'msre_volumes.npz', **{**arrays, 'C1_salt_volume_cm3': arrays['C1_salt_volume_cm3'] * 2})
    assert call(tmp_path, 'volumes') == 2 and 'other volumes' in capsys.readouterr().err
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setitem(sys.modules, 'openmc.lib', None)
    assert call(tmp_path / 'b', 'volumes', '--recompute') == 2


FAKE_LIB = '''
import os
import numpy as np
def init():
    if os.environ.get('FAKE_LIB') == 'dies':
        os._exit(255)
def finalize():
    pass
class CylindricalMesh:
    def set_grid(self, r, phi, z):
        assert (len(r), len(phi), len(z)) == (13, 2, 29) and list(r) == sorted(r) and list(z) == sorted(z)
    def material_volumes(self, n_samples, max_materials):
        assert n_samples == 1000
        with np.load(os.environ['FAKE_VOLUMES']) as v:
            return {11: v['salt'], 32: v['basket']}
'''


def test_volumes_by_ray_tracing_in_a_process_of_their_own(tmp_path, monkeypatch, capsys):
    """A small package stands in for ``openmc.lib``. OpenMC ends the process that calls it after an error."""
    package = tmp_path / 'lib' / 'openmc'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'lib.py').write_text(FAKE_LIB)
    monkeypatch.setenv('PYTHONPATH', str(package.parent))
    for name in ('openmc', 'openmc.lib'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    v, traced = RR.salt_table('C2'), tmp_path / 'made_up.npz'
    monkeypatch.setenv('FAKE_VOLUMES', str(traced))
    for factor, status in ((1.001, 0), (1.01, 1)):          # all salt together may differ by 0.3 %
        np.savez(traced, salt=v['salt_volume_cm3'] * factor, basket=v['basket_volume_cm3'])
        assert call(tmp_path / 'work', 'volumes', '--recompute', '--rays', '1000') == status
        result = json.loads((tmp_path / 'work' / 'msre_volumes_check' / 'comparison.json').read_text())
        assert result['salt']['pass'] == (status == 0) and result['basket']['pass']
        assert result['salt']['total_relative'] == pytest.approx(factor - 1, rel=1e-6)
    monkeypatch.setenv('FAKE_LIB', 'dies')
    capsys.readouterr()
    assert call(tmp_path / 'work', 'volumes', '--recompute', '--rays', '1000') == 2
    err = capsys.readouterr().err
    assert 'status 255' in err and str(tmp_path / 'work' / 'msre_volumes_check' / 'openmc.log') in err
    assert 'OPENMC_CROSS_SECTIONS' in err


def test_ray_traced_volumes_are_judged():
    table = {'bin_volume_cm3': np.array([100.0, 100.0]), 'salt_volume_cm3': np.array([50.0, 50.0]),
             'basket_volume_cm3': np.array([10.0, 10.0])}
    traced = lambda a, b: RR.compare_volumes({'salt': np.array(a), 'basket': np.array(b)}, table)
    assert traced([50.2, 50.0], [10.0, 10.0])[1]                   # total 0.2 %, bin 0.2 % of its volume
    out, ok = traced([50.4, 50.0], [10.0, 10.0])
    assert not ok and out['salt']['total_relative'] == pytest.approx(0.004) and out['basket']['pass']
    out, ok = traced([51.1, 48.9], [10.0, 10.0])
    assert not ok and out['salt']['worst_bin_share_of_bin'] == pytest.approx(0.011)


# -------------------------------------------------------------------- export

class FakeExporter:
    MANIFEST = 'manifest.json'

    class ExportError(Exception):
        pass

    def __init__(self, fails=False):
        self.fails, self.calls = fails, []
        self.first = self.last = lambda statepoint, out: None          # what else happens to the files meanwhile

    def export(self, statepoint, summary, model, out, **options):
        assert statepoint.is_file()
        self.calls.append((model, out, options))
        if self.fails:
            raise self.ExportError('no matrices')
        self.first(statepoint, out)
        digest = sha(statepoint)
        out.mkdir()
        (out / 'matrices.npz').write_bytes(f'{out.name} of {digest}'.encode())
        (out / self.MANIFEST).write_text(json.dumps({'statepoint': {'file': statepoint.name, 'sha256': digest},
                                                     'artifacts_sha256': {'matrices.npz': sha(out / 'matrices.npz')}}))
        self.last(statepoint, out)


def ran(work, openmc, set_path, seed, *files):
    """A run as the steps generate and run leave it, with the named result files."""
    s = SETS[set_path]
    RR.generate_one(CFG, work, s, seed, 1.0)
    d = RR.run_dir(work, s, seed)
    (d / 'run.json').write_text(json.dumps({'openmc': str(openmc.path), 'openmc_sha256': sha(openmc.path),
                                            'cross_sections': None}))
    for name in (*files, 'summary.h5'):
        if name.startswith(('source.', 'statepoint.')):
            sites(d / name, [(float(len(name)), 0.0, 1.0, 0)])
        else:
            (d / name).write_bytes(b'x')
    return d


def results(d):
    return sorted(p.name for p in d.glob('*.h5') if p.name.startswith(('statepoint', 'source', 'bank')))


def test_export_deletes_after_success_and_keeps_the_sites_needed_later(tmp_path, openmc, monkeypatch, capsys):
    tool = FakeExporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    work = tmp_path / 'work'
    a = ran(work, openmc, 'triga', 1, 'statepoint.150.h5', 'source.060.h5', 'source.130.h5', 'source.150.h5')
    b = ran(work, openmc, 'msre', 1, 'statepoint.150.h5')
    c = ran(work, openmc, 'msre', 6, 'statepoint.150.h5')           # no later run starts from seed 6
    args = ('export', '--groups', 'triga', 'msre')
    assert call(work, *args, '--seeds', '1,6') == 3             # seed 6 of triga is asked for and not generated
    assert capsys.readouterr().err == 'tfm_rerun: missing: not generated: triga seed 6\n'
    assert results(b) == ['statepoint.150.h5'] and len(tool.calls) == 3          # the others are written
    assert call(work, *args) == 0
    assert call(work, *args, '--delete-statepoint') == 0 and len(tool.calls) == 3
    assert results(a) == ['source.130.h5', 'source.150.h5']
    assert results(b) == ['bank.150.h5'] and results(c) == []
    assert read(b / 'bank.150.h5')['E'].tolist() == [float(len('statepoint.150.h5'))]
    capsys.readouterr()
    assert call(work, *args, '--delete-statepoint') == 0
    assert 'there' in capsys.readouterr().out and results(b) == ['bank.150.h5']


def test_export_keeps_the_statepoint_when_it_fails_or_is_another_programs(tmp_path, openmc, monkeypatch, capsys):
    tool = FakeExporter(fails=True)
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    a = ran(tmp_path / 'work', openmc, 'msre', 1, 'statepoint.150.h5')
    b = ran(tmp_path / 'work', openmc, 'msre', 2, 'statepoint.150.h5')
    c = ran(tmp_path / 'work', openmc, 'diffusion-cross-sections', 2101, 'statepoint.150.h5')
    assert call(tmp_path / 'work', 'export', '--groups', 'msre', '--delete-statepoint') == 1
    assert capsys.readouterr().err == 'tfm_rerun: no export of msre seeds 1, 2\n' and len(tool.calls) == 2
    assert results(a) == results(b) == ['statepoint.150.h5']
    assert call(tmp_path / 'work', 'export', '--groups', 'diffusion-cross-sections', '--delete-statepoint') == 0
    assert results(c) == ['statepoint.150.h5'] and len(tool.calls) == 2
    assert call(tmp_path / 'work', 'export', '--groups', 'triga') == 3
    assert 'not generated: any run of triga' in capsys.readouterr().err


def test_a_statepoint_without_usable_sites_is_not_deleted(tmp_path, openmc, monkeypatch, capsys):
    """The sites are needed later: they are read before anything is deleted, and only this run fails. The file of seed 1
    is damaged after its export, those of 2, 3, and 5 hold no sites that can be read, though the exporter took them."""
    tool, args = FakeExporter(), ('export', '--groups', 'msre', '--delete-statepoint')
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    d = {n: ran(tmp_path, openmc, 'msre', n, 'statepoint.150.h5') for n in range(1, 8)}
    state = {n: d[n] / 'statepoint.150.h5' for n in d}
    whole = state[2].read_bytes()
    state[2].write_bytes(whole[:len(whole) // 2])
    with h5py.File(state[3], 'w') as f:
        f.create_group('source_bank')
    with h5py.File(state[5], 'w') as f:
        f['other'] = 1
    assert call(tmp_path, 'export', '--groups', 'msre') == 0 and len(tool.calls) == 7
    state[1].write_bytes(b'not HDF5')
    (d[6] / 'run.json').write_text('{"openmc"')
    kept = {n: sha(state[n]) for n in (1, 2, 3, 5, 6)}
    capsys.readouterr()
    assert call(tmp_path, *args) == 1
    out = capsys.readouterr()
    assert out.err == 'tfm_rerun: failed after the export was written: msre seeds 1-3, 5, 6\n'
    for n in kept:
        line = next(x for x in out.out.splitlines() if x.startswith(f'msre seed {n}: FAILED: '))
        assert str(d[6] / 'run.json' if n == 6 else state[n]) in line
        assert sha(state[n]) == kept[n] and results(d[n]) == ['statepoint.150.h5']
        assert (d[n] / 'export' / 'manifest.json').is_file()
    assert results(d[4]) == ['bank.150.h5'] and results(d[7]) == [] and len(tool.calls) == 7
    # sites of a batch in a file of their own, which is gone
    a = ran(tmp_path, openmc, 'triga', 1, 'statepoint.150.h5', 'source.150.h5')
    b = ran(tmp_path, openmc, 'triga', 2, 'statepoint.150.h5', 'source.150.h5', 'source.130.h5')
    assert call(tmp_path, 'export', '--groups', 'triga', '--delete-statepoint') == 1
    assert 'the source sites of batch 130 are needed' in capsys.readouterr().out
    assert results(a) == ['source.150.h5', 'statepoint.150.h5'] and results(b) == ['source.130.h5', 'source.150.h5']


def test_the_statepoint_stays_until_its_sites_are_written(tmp_path, openmc, monkeypatch, capsys):
    """The disk is full while ``bank.150.h5`` is written. With room again, the same command does the rest."""
    monkeypatch.setattr(RR, 'exporter', lambda tool=FakeExporter(): tool)
    d = ran(tmp_path, openmc, 'msre', 1, 'statepoint.150.h5')
    args = ('export', '--groups', 'msre', '--delete-statepoint')
    before, replace = sha(d / 'statepoint.150.h5'), os.replace

    def full(old, new):
        assert (d / 'statepoint.150.h5').is_file()
        if Path(new).name == 'bank.150.h5':
            raise OSError(28, 'No space left on device')
        replace(old, new)
    with monkeypatch.context() as m:
        m.setattr(os, 'replace', full)
        assert call(tmp_path, *args) == 2
    assert 'No space left on device' in capsys.readouterr().err
    assert results(d) == ['statepoint.150.h5'] and sha(d / 'statepoint.150.h5') == before
    assert call(tmp_path, *args) == 0 and results(d) == ['bank.150.h5']
    assert read(d / 'bank.150.h5')['E'].tolist() == [float(len('statepoint.150.h5'))]


def files_of(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in d.rglob('*') if p.is_file()}


@pytest.mark.parametrize('delete', [(), ('--delete-statepoint',)], ids=['keep', 'delete'])
def test_an_export_of_another_run_or_without_its_files_is_left_alone(tmp_path, openmc, monkeypatch, capsys, delete):
    """Runs with one export (21 to 27) and with two (801 to 804). Each that is wrong fails alone, and its files stay."""
    tool = FakeExporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    one = {n: ran(tmp_path, openmc, 'triga', n, 'statepoint.150.h5') for n in range(21, 28)}
    two = {n: ran(tmp_path, openmc, 'triga-fixed-source', n, 'statepoint.200.h5') for n in range(801, 805)}
    args = ('export', '--groups', 'triga', 'triga-fixed-source')
    assert call(tmp_path, *args) == 0 and len(tool.calls) == 7 + 8
    repeated = lambda path: sites(path, [(7.0, 0.0, 1.0, 0)])
    repeated(one[21] / 'statepoint.150.h5')
    (one[22] / 'export' / 'matrices.npz').unlink()
    (one[23] / 'export' / 'matrices.npz').write_bytes(b'changed')
    (one[25] / 'export' / 'manifest.json').write_text('{}')
    for n in (26, 27):          # deleted after the export, as usual; the export of 26 is then lost
        (one[n] / 'statepoint.150.h5').unlink()
    (one[26] / 'export' / 'matrices.npz').unlink()
    manifest = two[801] / 'export_R1' / 'manifest.json'
    record = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**record, 'statepoint': {'sha256': '0' * 64}}))
    (two[802] / 'export_R1' / 'matrices.npz').write_bytes(b'changed')
    repeated(two[803] / 'statepoint.200.h5')
    shutil.rmtree(two[803] / 'export_A')
    for d in two.values():
        (d / 'source.json').write_text(json.dumps({'from': 'triga', 'files': {'1': {}}, 'seeds_missing': [2]}))
    wrong = {n: d for n, d in {**one, **two}.items() if n not in (24, 27, 804)}
    was = {n: files_of(d) for n, d in wrong.items()}
    capsys.readouterr()
    assert call(tmp_path, *args, *delete) == 1
    out = capsys.readouterr()
    assert out.err == ('tfm_rerun: no export of triga-fixed-source seed 803; failed after the export was written: '
                       'triga seeds 21-23, 25, 26, triga-fixed-source seeds 801, 802\n')
    assert {n: files_of(d) for n, d in wrong.items()} == was and len(tool.calls) == 15
    lines = {n: next(x for x in out.out.splitlines() if f' seed {n}: ' in x) for n in {**one, **two}}
    for n, d in wrong.items():
        name = 'export' if n < 800 else 'export_R1'
        assert f'FAILED: {d / name}: ' in lines[n] and 'export_A' not in lines[n]
        assert f'{"D" if n in (22, 23, 25, 802) else "d"}elete {d / "run.json" if n == 26 else d / name}' in lines[n]
    assert ': there' in lines[24] and ': there' in lines[27] and ': there; PARTIAL' in lines[804]
    assert (one[24] / 'statepoint.150.h5').exists() == (two[804] / 'statepoint.200.h5').exists() == (not delete)
    assert all((two[804] / f'export_{m}' / 'partial_source.json').is_file() for m in ('A', 'R1'))


@pytest.mark.parametrize('change', ['statepoint', 'npz'])
def test_a_new_export_is_checked_before_its_statepoint_is_deleted(tmp_path, openmc, monkeypatch, capsys, change):
    """The state point changes before the exporter reads it, or the written file is not what the manifest says."""
    tool = FakeExporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    d = {n: ran(tmp_path, openmc, 'triga', n, 'statepoint.150.h5') for n in (21, 22)}
    if change == 'npz':
        tool.last = lambda _, out: out.parent == d[21] and (out / 'matrices.npz').write_bytes(b'cut off')
    else:
        tool.first = lambda statepoint, out: out.parent == d[21] and statepoint.write_bytes(b'other')
    assert call(tmp_path, 'export', '--groups', 'triga', '--delete-statepoint') == 1
    assert capsys.readouterr().err == 'tfm_rerun: failed after the export was written: triga seed 21\n'
    assert results(d[21]) == ['statepoint.150.h5'] and results(d[22]) == []


def test_repeating_a_finished_run(tmp_path, openmc, data, monkeypatch, capsys):
    """Without ``run.json`` and the export directories a run is made again. With an old export beside it, it fails."""
    tool, work = FakeExporter(), tmp_path / 'work with spaces'
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    args, d = ('--groups', 'triga', '--seeds', '21,22'), work / 'triga' / 'seed021'
    export = lambda *more: (call(work, 'export', *args, *more), capsys.readouterr())
    assert call(work, 'generate', *args) == 0 and run_triga(work, openmc, *args) == 0
    assert export()[0] == 0
    first = (d / 'export' / 'matrices.npz').read_bytes()
    monkeypatch.setenv('FAKE_RESULT', ' of the second run')
    (d / 'run.json').unlink()
    assert run_triga(work, openmc, *args) == 0 and len(openmc.calls()) == 3
    capsys.readouterr()
    status, out = export('--delete-statepoint')
    assert status == 1 and str(d / 'export') in out.out and str(d / 'run.json') in out.out
    assert (d / 'statepoint.150.h5').is_file() and (d / 'export' / 'matrices.npz').read_bytes() == first
    assert not (work / 'triga' / 'seed022' / 'statepoint.150.h5').exists()
    # as the text at the top of the program says
    monkeypatch.setenv('FAKE_RESULT', ' of the third run')
    (d / 'run.json').unlink()
    for old in d.glob('export*'):
        shutil.rmtree(old)
    assert run_triga(work, openmc, *args) == 0 and len(openmc.calls()) == 4
    third = sha(d / 'statepoint.150.h5')
    assert third == hashlib.sha256(b'state point of the third run').hexdigest()
    assert export('--delete-statepoint')[0] == 0 and not (d / 'statepoint.150.h5').exists()
    assert json.loads((d / 'export' / 'manifest.json').read_text())['statepoint']['sha256'] == third
    assert export('--delete-statepoint')[0] == 0


@pytest.mark.parametrize('delete', [(), ('--delete-statepoint',)], ids=['keep', 'delete'])
def test_a_missing_statepoint_or_a_damaged_record_stops_its_own_export_only(tmp_path, openmc, monkeypatch, capsys,
                                                                            delete):
    tool = FakeExporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    d = {n: ran(tmp_path, openmc, 'msre', n, 'statepoint.150.h5') for n in range(1, 5)}
    (d[1] / 'statepoint.150.h5').unlink()
    (d[2] / 'run.json').write_text('{')
    (d[3] / 'run.json').write_text('[]')
    capsys.readouterr()
    assert call(tmp_path, 'export', '--groups', 'msre', '--seeds', '1-5', *delete) == 1
    out = capsys.readouterr()
    assert out.err == 'tfm_rerun: no export of msre seeds 1-3; not generated: msre seed 5\n'
    lines = [x for x in out.out.splitlines() if ': FAILED: ' in x]
    assert [str(p) in x for p, x in zip((d[1] / 'statepoint.150.h5', d[2] / 'run.json', d[3] / 'run.json'), lines,
                                        strict=True)] == [True] * 3
    assert [out.parent for _, out, _ in tool.calls] == [d[4]]
    assert results(d[2]) == results(d[3]) == ['statepoint.150.h5']


@pytest.mark.parametrize('damage', ['not a zip file', 'other volumes'])
def test_a_damaged_file_of_all_runs_stops_the_export(tmp_path, openmc, monkeypatch, capsys, damage):
    """The volumes belong to every run of the MSRE, so no run is told to have failed."""
    tool, path = FakeExporter(), tmp_path / 'msre_volumes.npz'
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    d = [ran(tmp_path, openmc, 'msre', n, 'statepoint.150.h5') for n in (1, 2)]
    if damage == 'other volumes':
        np.savez(path, C2_bin_volume_cm3=np.ones(336))
    else:
        path.write_bytes(b'junk')
    capsys.readouterr()
    assert call(tmp_path, 'export', '--groups', 'msre', '--delete-statepoint') == 2
    out = capsys.readouterr()
    assert str(path) in out.err and 'FAILED' not in out.out and tool.calls == []
    assert all(results(x) == ['statepoint.150.h5'] for x in d)


def test_a_damaged_file_stops_its_own_export_only(tmp_path, openmc, capsys):
    """The exporter of the program on five runs of the box: 2 to 4 are damaged in three ways, 6 is not generated."""
    args = ('--groups', 'one-speed/box', '--seeds')
    assert call(tmp_path, 'generate', *args, '1-5', '--scale', '0.01') == 0
    assert call(tmp_path, 'run', *args, '1-5', '--openmc', openmc.path) == 0
    d = {n: tmp_path / 'one-speed' / 'box' / f'seed00{n}' for n in range(1, 6)}
    whole = (d[2] / 'statepoint.120.h5').read_bytes()
    (d[2] / 'statepoint.120.h5').write_bytes(b'not HDF5')
    (d[3] / 'summary.h5').write_bytes(b'')
    (d[4] / 'statepoint.120.h5').write_bytes(whole[:len(whole) // 2])
    capsys.readouterr()
    assert call(tmp_path, 'export', *args, '1-6', '--delete-statepoint') == 1
    out = capsys.readouterr()
    assert out.err.endswith('tfm_rerun: no export of one-speed/box seeds 2-4; not generated: one-speed/box seed 6\n')
    line = {n: next(x for x in out.out.splitlines() if x.startswith(f'one-speed/box seed {n}: ')) for n in d}
    assert f'FAILED: {d[2]}: statepoint.120.h5 cannot be read: ' in line[2]
    assert f'FAILED: {d[3]}: summary.h5 cannot be read: ' in line[3]
    assert f'FAILED: {d[4]}: ' in line[4] and 'statepoint.120.h5' in line[4]
    for n in (2, 3, 4):
        assert f'to repeat the run, delete {d[n] / "run.json"} and every export directory' in line[n]
    for n in d:
        good = n in (1, 5)
        assert (d[n] / 'export' / 'manifest.json').is_file() == good
        assert (d[n] / 'statepoint.120.h5').is_file() != good
    (d[2] / 'statepoint.120.h5').write_bytes(whole)
    assert call(tmp_path, 'export', *args, '1-2') == 0


def test_export_passes_meshes_volumes_and_the_build(tmp_path, openmc, monkeypatch, capsys):
    tool = FakeExporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    ran(tmp_path, openmc, 'msre', 1, 'statepoint.150.h5')
    ran(tmp_path, openmc, 'triga-fixed-source', 801, 'statepoint.200.h5')
    assert call(tmp_path, 'export', '--groups', 'msre', 'triga-fixed-source') == 0
    by_name = {out.name: (model, o) for model, out, o in tool.calls}
    assert sorted(by_name) == ['export', 'export_A', 'export_R1']
    assert by_name['export'][1]['volumes'] == tmp_path / 'msre_volumes.npz' and by_name['export'][1]['mesh'] is None
    assert by_name['export_R1'][1]['mesh'] == 'R1' and by_name['export_R1'][1]['volumes'] is None
    assert by_name['export_A'][1]['openmc'] == openmc.path
    ran(tmp_path, openmc, 'msre', 2, 'statepoint.150.h5')
    openmc.path.write_text(openmc.path.read_text() + '# another build\n')
    assert call(tmp_path, 'export', '--groups', 'msre', '--seeds', '2') == 0
    assert tool.calls[-1][2]['openmc'] is None and 'does not name a build' in capsys.readouterr().out


# ------------------------------------------------------------------ evaluate

def exports(work, set_path, seed, name='export', **other):
    """A finished export: a manifest and the file that it names."""
    d = RR.run_dir(work, SETS[set_path], seed) / name
    d.mkdir(parents=True)
    npz = d / 'matrices.npz'
    npz.write_bytes(f'{set_path} {seed} {name}'.encode())
    fixed = 'source' in SETS[set_path].spec
    manifest = {'producer': 'openmc-tfm', 'version': 1, 'kind': 'eigenvalue', 'artifacts_sha256': {npz.name: sha(npz)},
                'inputs_sha256': {'geometry.xml': 'g', 'materials.xml': 'm', 'tallies.xml': 't',
                                  **({'source.h5': hashlib.sha256(b'%d' % seed).hexdigest()} if fixed else {})},
                'histories': other.get('histories', 1000),
                'openmc': {'commit': other.get('commit', 'c'), 'library_sha256': other.get('library', 'l'),
                           'cross_sections_sha256': other.get('data', 'x')}}
    (d / 'manifest.json').write_text(json.dumps(manifest))
    return sha(npz)


@pytest.fixture
def run_tfm(monkeypatch):
    """Stands for msrnoise; ``status`` gives the exit status for the name of a case."""
    state = types.SimpleNamespace(calls=[], status=lambda name: 0)

    def fake(command, env=None, **_):
        case = Path(command[command.index('--output-dir') - 1])
        state.calls.append((command, env))
        return types.SimpleNamespace(returncode=state.status(case.parent.name))
    monkeypatch.setattr(RR, 'subprocess', types.SimpleNamespace(run=fake))
    return state


def case_of(work, name):
    from msrnoise.config import load_tfm_case
    import yaml
    path = work / 'evaluate' / name / 'case.yaml'
    load_tfm_case(path)
    return yaml.safe_load(path.read_text()), path.parent


def pinned(case_dir, entries):
    """The paths of a case, checked against their sha256."""
    for x in entries:
        assert sha(case_dir / x['path'] / 'matrices.npz') == x['sha256']
    return [Path(x['path']).parts[-3:] for x in entries]


def triga_exports(work, kernels):
    for seed in (1, 2, 3):
        exports(work, 'triga', seed)
    for seed in kernels:
        for mesh in ('A', 'R1'):
            exports(work, 'triga-fixed-source', seed, f'export_{mesh}')


def test_evaluate_writes_the_cases_with_the_kernels_of_each_mesh(tmp_path, run_tfm, capsys):
    triga_exports(tmp_path, (801, 802, 803, 804))
    assert call(tmp_path, 'evaluate', '--cases', 'triga_A', 'triga_R1', '--threads', '5') == 0
    for name, mesh in (('triga_A', 'A'), ('triga_R1', 'R1')):
        case, d = case_of(tmp_path, f'{name}-3-seeds')
        assert case['threads'] == 5 and case['source']['mesh'] == mesh
        assert pinned(d, case['source']['replicas']) == [('triga', f'seed00{n}', 'export') for n in (1, 2, 3)]
        fixed = case['source']['fixed_source']
        assert (fixed['sources'], fixed['kernel_term']) == ('independent', 'jackknife')
        assert pinned(d, fixed['replicas']) == [('triga-fixed-source', f'seed{n}', f'export_{mesh}')
                                                for n in (801, 802, 803, 804)]
        assert fixed['source_sha256'] == {f'seed{n}_{mesh}': hashlib.sha256(b'%d' % n).hexdigest() for n in (801, 802, 803, 804)}
        assert case['operator']['kernel_policy'] == 'binned_moment>two_moment'
    cross = case['reporting']['cross_mesh']['fixed_source']
    assert {p[2] for p in pinned(d, cross['replicas'])} == {'export_A'}
    command, env = run_tfm.calls[0]
    assert command[1:3] == ['-m', 'msrnoise.workflows.run_tfm'] and env['OMP_NUM_THREADS'] == '5'
    capsys.readouterr()
    other = ('evaluate', '--cases', 'triga_A', '--threads', '6')
    old = tmp_path / 'evaluate' / 'triga_A-3-seeds'
    assert call(tmp_path, *other) == 2
    assert capsys.readouterr().err == (f'tfm_rerun: {old} holds a case with other exports or threads; '
                                       'delete it, and the case is computed again\n')
    shutil.rmtree(old)
    assert call(tmp_path, *other) == 0 and case_of(tmp_path, old.name)[0]['threads'] == 6


def test_evaluate_with_two_kernels_and_without(tmp_path, run_tfm, capsys):
    triga_exports(tmp_path, (801, 802))
    assert call(tmp_path, 'evaluate', '--cases', 'triga_A') == 0
    assert 'fewer than three' in capsys.readouterr().out
    case, d = case_of(tmp_path, 'triga_A-3-seeds')
    fixed = case['source']['fixed_source']
    assert 'replicas' not in fixed and 'kernel_term' not in fixed
    assert pinned(d, [fixed]) == [('triga-fixed-source', 'seed801', 'export_A')]
    work = tmp_path / 'none'
    triga_exports(work, ())
    assert call(work, 'evaluate', '--cases', 'triga_A', 'triga_R1') == 0
    assert 'from the moments' in capsys.readouterr().out
    for name in ('triga_A', 'triga_R1'):
        case, _ = case_of(work, f'{name}-3-seeds')
        assert 'fixed_source' not in case['source'] and case['operator']['kernel_policy'] == 'two_moment'
        assert not [v for v in case['variants'] if 'binned' in v.get('kernel_policy', '')]
        left = {v['id'] for v in case['variants']}
        assert all(x['variants'] and set(x['variants']) <= left for x in case['reporting']['systematics'])
    cross = case['reporting']['cross_mesh']
    assert 'fixed_source' not in cross and cross['operator']['kernel_policy'] == 'two_moment'


@pytest.mark.parametrize('kernels, partial, named', [
    ((801, 802), (802,), ()), ((801, 802), (801,), (801,)), ((801, 802, 803), (802, 803), (802, 803)),
    ((801, 802, 803), (), ())])
def test_evaluate_names_the_partial_sources_that_it_uses(tmp_path, run_tfm, capsys, kernels, partial, named):
    """Of two fixed-source runs only the first is used, of three all."""
    triga_exports(tmp_path, kernels)
    for seed in kernels:
        (tmp_path / 'triga-fixed-source' / f'seed{seed}' / 'source.json').write_text(json.dumps(
            {'from': 'triga', 'files': {'2': {}, '1': {}}, 'seeds_missing': [3, 5] if seed in partial else []}))
    path = tmp_path / 'evaluate' / 'triga_A-3-seeds' / 'partial_source.json'
    want = [f'note: triga_A: the source of triga-fixed-source seed {n} is PARTIAL, without triga seeds 3, 5'
            for n in named]
    for _ in range(2):          # also when the case is there already
        assert call(tmp_path, 'evaluate', '--cases', 'triga_A') == 0
        assert [line for line in capsys.readouterr().out.splitlines() if 'PARTIAL' in line] == want
        assert path.is_file() == bool(named)
    if named:
        kept = json.loads(path.read_text())
        assert list(kept) == [f'triga-fixed-source seed {n}' for n in named]
        assert all(x['seeds_used'] == [1, 2] and x['seeds_missing'] == [3, 5] for x in kept.values())


def test_evaluate_passes_on_a_failed_check_and_a_refusal(tmp_path, run_tfm, capsys):
    for seed in (1, 2, 3):
        exports(tmp_path, 'msre', seed)
    run_tfm.status = lambda name: 1 if name.startswith('msre_C1') else 0
    args = ('evaluate', '--cases', 'msre_C1', 'msre_C2')
    assert call(tmp_path, *args) == 1 and len(run_tfm.calls) == 2
    assert 'checks failed in msre_C1' in capsys.readouterr().err
    case, _ = case_of(tmp_path, 'msre_C2-3-seeds')
    assert 'fixed_source' not in case['source']
    assert call(tmp_path, 'evaluate', '--cases', 'none') == 2


@pytest.mark.parametrize('status, says', [(2, 'msrnoise refused the case'), (-9, 'msrnoise ended with status -9 on the case'),
                                          (3, 'msrnoise ended with status 3 on the case')])
@pytest.mark.parametrize('kernels', [(801,), ()])
def test_evaluate_goes_on_after_a_case_without_results(tmp_path, run_tfm, capsys, kernels, status, says):
    """The status is 1, not that of invalid input, and the cases after it run. What to do about production without a kernel is said
    only of a refusal, and only of a case that takes its kernels from fixed-source runs."""
    triga_exports(tmp_path, kernels)
    for seed in (1, 2, 3):
        exports(tmp_path, 'msre', seed)
    run_tfm.status = lambda name: 0 if name.startswith('triga_R1') else status
    assert call(tmp_path, 'evaluate', '--cases', 'triga_A', 'msre_C1', 'triga_R1') == 1
    out = capsys.readouterr()
    assert [Path(command[command.index('--output-dir') - 1]).parent.name for command, _ in run_tfm.calls] == [
        f'{x}-3-seeds' for x in ('triga_A', 'msre_C1', 'triga_R1')]
    assert out.err == 'tfm_rerun: checks failed in triga_A, msre_C1\n' and 'triga_R1: written to ' in out.out
    triga, msre = (line for line in out.out.splitlines() if line.startswith('FAILED: '))
    assert triga.startswith(f'FAILED: triga_A: {says} ') and msre.startswith(f'FAILED: msre_C1: {says} ')
    advice = 'too much of the production is without a fixed-source kernel (limit 0.1 %)'
    assert (advice in triga) is (status == 2 and bool(kernels)) and out.out.count(advice) == (advice in triga)


def test_a_case_that_failed_a_check_is_not_there(tmp_path, run_tfm, capsys):
    """Its results stay as they are and are not computed again, and the exit status is 1 each time. A case that passed,
    or whose results do not say, is there."""
    for seed in (1, 2, 3):
        exports(tmp_path, 'msre', seed)
    args = ('evaluate', '--cases', 'msre_C1', 'msre_C2')
    run_tfm.status = lambda name: int(name.startswith('msre_C1'))
    assert call(tmp_path, *args) == 1 and len(run_tfm.calls) == 2
    capsys.readouterr()
    stored = {}
    for name, manifest in (('msre_C1', {'verification_passed': False}), ('msre_C2', {'verification_passed': True})):
        stored[name] = tmp_path / 'evaluate' / f'{name}-3-seeds' / 'result' / 'manifest.json'
        stored[name].parent.mkdir()
        stored[name].write_text(json.dumps(manifest))
    before = {p: p.read_bytes() for p in (tmp_path / 'evaluate').rglob('*') if p.is_file()}
    run_tfm.status = lambda name: 0
    for _ in range(2):
        assert call(tmp_path, *args) == 1 and len(run_tfm.calls) == 2
        out, err = capsys.readouterr()
        assert err == 'tfm_rerun: checks failed in msre_C1\n' and 'msre_C2: there\n' in out and 'msre_C1: there' not in out
        failed = stored['msre_C1'].parent
        assert f'the results are in {failed}. To compute them again, delete {failed.parent}\n' in out
    assert {p: p.read_bytes() for p in (tmp_path / 'evaluate').rglob('*') if p.is_file()} == before
    stored['msre_C1'].write_text('{}')
    assert call(tmp_path, *args) == 0 and 'msre_C1: there\n' in capsys.readouterr().out and len(run_tfm.calls) == 2
    # the advice holds: without its directory the case is computed again
    stored['msre_C1'].write_text(json.dumps({'verification_passed': False}))
    shutil.rmtree(stored['msre_C1'].parents[1])
    assert call(tmp_path, *args) == 0 and len(run_tfm.calls) == 3


@pytest.mark.parametrize('other, name', [({'histories': 100}, 'histories'), ({'commit': 'd'}, 'commit'),
                                         ({'library': 'm'}, 'library'), ({'data': 'y'}, 'data')],
                         ids=['scale', 'commit', 'library', 'nuclear-data'])
def test_evaluate_does_not_pool_unlike_runs(tmp_path, run_tfm, capsys, other, name):
    for seed in (1, 2, 3):
        exports(tmp_path, 'msre', seed, **(other if seed == 3 else {}))
    assert call(tmp_path, 'evaluate', '--cases', 'msre_C2') == 2
    err = capsys.readouterr().err
    assert f'differ in {name}; they are not runs of one kind' in err and run_tfm.calls == []


def test_evaluate_names_the_seeds_without_an_export(tmp_path, run_tfm, capsys):
    """The case is computed from the others. A seed that the group does not have is refused before that."""
    triga_exports(tmp_path, (801, 802, 803))
    for seed in (1, 2, 4):
        exports(tmp_path, 'msre', seed)
    evaluate = lambda *args: (call(tmp_path, 'evaluate', '--cases', *args), capsys.readouterr().err)
    for seeds, text in (('1-3,900', '900'), ('1-3,61,801', '61, 801')):
        status, err = evaluate('triga_A', 'triga_R1', '--seeds', seeds)
        assert status == 2 and f'has the seeds {text}\n' in err
    assert run_tfm.calls == [] and not (tmp_path / 'evaluate').exists()
    for seeds in ((), ('--seeds', '1-3')):
        assert evaluate('triga_A', *seeds) == (0, '')
    for _ in range(2):          # also when the case is there already
        assert evaluate('triga_A', '--seeds', '1-4') == (
            3, 'tfm_rerun: missing: triga_A was computed without triga seed 4, which has no export\n')
        case, d = case_of(tmp_path, 'triga_A-3-seeds')
        assert pinned(d, case['source']['replicas']) == [('triga', f'seed00{n}', 'export') for n in (1, 2, 3)]
        (d / 'result').mkdir(exist_ok=True)
        (d / 'result' / 'manifest.json').write_text('{}')
    assert evaluate('triga_R1', 'msre_C2', '--seeds', '1-5') == (
        3, 'tfm_rerun: missing: triga_R1 was computed without triga seeds 4, 5, which have no export; '
           'msre_C2 was computed without msre seeds 3, 5, which have no export\n')
    run_tfm.status = lambda name: int(name.startswith('msre_C1'))
    assert evaluate('msre_C1', 'msre_C2', '--seeds', '1-4') == (
        1, 'tfm_rerun: checks failed in msre_C1; msre_C1 was computed without msre seed 3, which has no export; '
           'msre_C2 was computed without msre seed 3, which has no export\n')


def test_evaluate_needs_three_seeds_and_unchanged_exports(tmp_path, run_tfm, capsys):
    for seed in (1, 2, 3):
        exports(tmp_path, 'msre', seed)
    assert call(tmp_path, 'evaluate', '--cases', 'msre_C2', 'msre_C1', '--seeds', '1-2') == 2
    assert capsys.readouterr().err == ('tfm_rerun: msre_C2: the statistics of a kernel need at least three seeds; '
                                       '2 exported; not started after it: msre_C1\n')
    (tmp_path / 'msre' / 'seed002' / 'export' / 'matrices.npz').write_bytes(b'other')
    assert call(tmp_path, 'evaluate', '--cases', 'msre_C2') == 2
    assert 'manifest names' in capsys.readouterr().err and run_tfm.calls == []


@pytest.mark.parametrize('there', [True, False], ids=['statepoint', 'no-statepoint'])
@pytest.mark.parametrize('run, name, statepoint', [
    ('triga/seed002', 'export', 'statepoint.150.h5'), ('triga-fixed-source/seed802', 'export_R1', 'statepoint.200.h5')],
    ids=['eigenvalue', 'fixed-source'])
def test_evaluate_says_what_to_do_about_a_damaged_export(tmp_path, run_tfm, monkeypatch, capsys, run, name, statepoint,
                                                         there):
    """Another export is written from the statepoint; without it the run has to be repeated."""
    monkeypatch.setattr(RR, 'read_config', lambda path: CFG)          # read once, for the time that it takes
    triga_exports(tmp_path, (801, 802, 803))
    d = tmp_path / run / name
    manifest, npz = d / 'manifest.json', d / 'matrices.npz'
    if there:
        (d.parent / statepoint).write_bytes(b'results')
    todo = (f'; delete {d} and call export again\n' if there else '; the statepoint is gone; to repeat the run, delete '
            f'{d.parent / "run.json"} and every export directory beside it\n')
    text, matrices = manifest.read_text(), npz.read_bytes()
    whole = json.loads(text)

    def refused(file, what):
        assert call(tmp_path, 'evaluate', '--cases', 'triga_A') == 2, what
        err = capsys.readouterr().err
        assert err.startswith(f'tfm_rerun: {file} is ') and err.endswith(todo), (what, err)
        assert err.count('\n') == 1 and run_tfm.calls == [] and not (tmp_path / 'evaluate').exists()
    damaged = {'half a file': text[:len(text) // 2], 'an empty record': json.dumps({**whole, 'openmc': {}})}
    if there:          # the advice does not depend on the kind of damage
        damaged |= {'no JSON': 'matrices', 'a list': '[1]',
                    'no key': json.dumps({k: v for k, v in whole.items() if k != 'openmc'}),
                    'text for a record': json.dumps({**whole, 'openmc': 'c'}),
                    'a list for a record': json.dumps({**whole, 'inputs_sha256': []}),
                    'no file named': json.dumps({**whole, 'artifacts_sha256': {}})}
    for what, bad in damaged.items():
        manifest.write_text(bad)
        refused(manifest, what)
    manifest.write_text(text)
    npz.write_bytes(b'other')
    refused(npz, 'changed')
    npz.unlink()
    refused(npz, 'gone')
    npz.write_bytes(matrices)
    assert call(tmp_path, 'evaluate', '--cases', 'triga_A') == 0


def test_the_package_opens_the_exports(tmp_path, openmc, capsys):
    """The exports that this script makes are those that the package reads; three of them are one set."""
    from msrnoise import tfm
    assert call(tmp_path, 'example', '--part', 'box', '--openmc', openmc.path, '--threads', '1') == 0
    capsys.readouterr()
    exports = [tfm.open_artifact(p.parent) for p in sorted(tmp_path.glob('example-box/*/export/manifest.json'))]
    assert [ds.checks.refusals for ds in exports] == [[]] * 3
    assert len({ds.provenance['seed'] for ds in exports}) == 3
    assert not tfm.check_replicas(exports).refused


# ------------------------------------------------------------------- example

def test_example_on_the_box(tmp_path, openmc, capsys):
    work = tmp_path / 'work'
    assert call(work, 'example', '--part', 'box', '--openmc', openmc.path, '--threads', '1') == 0
    out = capsys.readouterr().out
    assert [x for x in out.splitlines() if x.startswith('example:')] == [BOX_END] and 'triga' not in out
    assert len(openmc.calls()) == 3
    rows = {r['value']: r for r in json.loads((work / 'example-box' / 'comparison.json').read_text())}
    exact = {'production': 1.0, 'mean_time': 1 / 2200, 'second_moment': 2 / 2200 ** 2, 'delayed_born_share': 0.0064}
    for name, value in exact.items():
        assert rows[name]['exact'] == pytest.approx(value, rel=1e-12) and rows[name]['pass']
        assert rows[name]['computed'] == pytest.approx(value, rel=1e-12)
    assert not list(work.glob('example-box/*/statepoint.*'))
    assert len(list(work.glob('example-box/*/export/manifest.json'))) == 3


def test_example_reports_a_box_that_differs(tmp_path, openmc, capsys, monkeypatch):
    monkeypatch.setenv('FAKE_PRODUCTION', '1.01')
    assert call(tmp_path / 'work', 'example', '--part', 'box', '--openmc', openmc.path) == 1
    out = capsys.readouterr()
    assert 'OUTSIDE' in out.out and 'differs from the exact values' in out.err and 'example:' not in out.out


# births, delayed births, and sum of the generation times of three runs, worked out for k = 1 -+ 0.0173, delayed
# fractions of 0.006, 0.007, and 0.0095, and generation times of 4.5e-5, 5e-5, and 6.1e-5 s
TRIGA_RUNS = [{'k_combined_mean': k, 'ifp_denom_mean': n, 'ifp_beta_num_mean': beta * n,
               'ifp_time_num_mean': time_ * n * k}
              for k, n, beta, time_ in ((0.9827, 0.5, 0.006, 4.5e-5), (1.0, 1.0, 0.007, 5e-5),
                                        (1.0173, 4.0, 0.0095, 6.1e-5))]
TRIGA_MEANS = {'k': ('1', '0.01'), 'delayed fraction': ('0.0075', '0.001'),
               'generation time, s': ('5.2e-05', '5e-06')}         # mean and standard error of the mean, as printed


@pytest.fixture
def triga_example(tmp_path, openmc, data, monkeypatch):
    """The step ``example`` with made-up exports of the TRIGA; those of the box are real. ``evaluated`` holds the
    calls of ``evaluate``, which ``fails`` makes end with a failed check."""
    real, state = RR.exporter(), types.SimpleNamespace(evaluated=[], fails=False)

    class Exporter(FakeExporter):
        MANIFEST, FILES, ExportError = real.MANIFEST, real.FILES, real.ExportError

        def export(self, statepoint, summary, model, out, **options):
            if model != 'triga':
                return real.export(statepoint, summary, model, out, **options)
            npz = out / real.FILES['eigenvalue']
            out.mkdir()
            np.savez(npz, **TRIGA_RUNS[len(self.calls)])
            self.calls.append(out)
            (out / real.MANIFEST).write_text(json.dumps({
                'statepoint': {'file': statepoint.name, 'sha256': sha(statepoint)}, 'histories': 100000,
                'artifacts_sha256': {npz.name: sha(npz)}, 'inputs_sha256': {},
                'openmc': {'commit': 'c', 'library_sha256': 'l', 'cross_sections_sha256': 'x'}}))

    def evaluate(cfg, work, sets, cases, *_):
        state.evaluated.append(list(cases))
        if state.fails:
            raise RR.FailedCheck('checks failed in example_triga_A')
    tool = Exporter()
    monkeypatch.setattr(RR, 'exporter', lambda: tool)
    monkeypatch.setattr(RR, 'evaluate', evaluate)
    args = ('--openmc', openmc.path, '--threads', '1', '--part')
    state.run = lambda part: call(tmp_path / 'work', 'example', *args, part)
    return state


def triga_lines(out):
    """{name: (mean, standard error, value of our long runs)}, as printed."""
    rows = [re.fullmatch(r'triga (.+?) +computed (\S+) \+- (\S+)  our long runs (\S+)', x)
            for x in out.splitlines() if 'our long runs' in x]
    return {r[1]: r.groups()[1:] for r in rows}


BOX_END = 'example: everything agrees with the exact values of the box'
TRIGA_END = ('example: the kernels of the TRIGA are computed and pass the checks of msrnoise; its k, delayed fraction, '
             'and generation time are printed for comparison, not checked')


@pytest.mark.parametrize('expected', ['of the package', 'made up'])
def test_example_shows_the_triga_beside_our_long_runs(tmp_path, triga_example, monkeypatch, capsys, expected):
    """k, delayed fraction, and generation time are means over the runs of each run's own ratio. Values far from ours
    change neither the status nor a word: three short runs are no check."""
    ours = {'k': '0.9946', 'delayed fraction': '0.007162', 'generation time, s': '5.132e-05'}
    if expected == 'made up':              # every value of the file another one, so that a wrong name shows
        listed = json.loads(RR.EXPECTED.read_text())
        for i, r in enumerate(listed['values']):
            r['value'] = 1000 + i
        place = {r['id']: str(r['value']) for r in listed['values']}
        ours = dict(zip(ours, (place['triga.k'], place['beta.ifp.triga'], place['time.ifp.triga'])))
        monkeypatch.setattr(RR, 'EXPECTED', tmp_path / 'expected.json')
        RR.EXPECTED.write_text(json.dumps(listed))
    assert triga_example.run('triga') == 0
    out = capsys.readouterr()
    assert triga_lines(out.out) == {name: (*TRIGA_MEANS[name], ours[name]) for name in ours} and out.err == ''
    assert triga_example.evaluated == [['example_triga_A']]
    assert [x for x in out.out.splitlines() if x.startswith('example:')] == [TRIGA_END]
    assert not re.search('agree|inside|OUTSIDE|limit', out.out.split('triga k', 1)[1])


def test_example_of_both_parts_ends_with_a_line_for_each(triga_example, capsys):
    assert triga_example.run('all') == 0
    out = capsys.readouterr().out
    assert out.splitlines()[-2:] == [BOX_END, TRIGA_END] and len(triga_lines(out)) == 3


@pytest.mark.parametrize('part', ['box', 'triga'])
def test_example_with_a_failed_check_shows_the_values_and_has_no_end_line(triga_example, monkeypatch, capsys, part):
    if part == 'box':
        monkeypatch.setenv('FAKE_PRODUCTION', '1.01')
    triga_example.fails = part == 'triga'
    assert triga_example.run('all') == 1
    out = capsys.readouterr()
    assert len(triga_lines(out.out)) == 3 and 'example:' not in out.out
    assert ('the box differs' in out.err) is (part == 'box')
    assert ('checks failed in example_triga_A' in out.err) is (part == 'triga')


@pytest.mark.parametrize('body,already', [
    ('', False), ('', True), ('sys.path.insert(0, MARK)\n', False), ('sys.path.insert(0, MARK)\n', True),
    ('sys.path.insert(0, MARK)\nraise ImportError("no export")\n', False), ('raise ImportError("no export")\n', False)])
def test_exporter_leaves_the_module_path_as_it_was(tmp_path, monkeypatch, body, already):
    """Also when the import puts another entry first: that entry stays, ours goes."""
    (tmp_path / 'tools').mkdir()
    mark, here = str(tmp_path / 'other'), str(tmp_path / 'tools')
    (tmp_path / 'tools' / 'tfm_openmc.py').write_text(f'import sys\nMARK = {mark!r}\n{body}')
    monkeypatch.setattr(RR, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'path', list(sys.path) + ([here] if already else []))
    monkeypatch.setitem(sys.modules, 'tfm_openmc', None)        # put back, or taken out, after the test
    del sys.modules['tfm_openmc']
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    before = list(sys.path)
    if 'raise' in body:
        with pytest.raises(ImportError, match='no export'):
            RR.exporter()
    else:
        assert RR.exporter().MARK == mark
    assert sys.path == ([mark] if 'insert' in body else []) + before
