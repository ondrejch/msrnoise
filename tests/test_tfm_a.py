"""TFM-A (tools/tfm_a.py): artifact layout, provenance and append-only
behavior of the statepoint -> matrix export, plus generator validity.

Expected values are built from OpenMC's conventions, independently of the
exporter: RegularMesh flat bin d = ix + nx*(iy + ny*iz) (x fastest) and
tally filter bins with the FIRST filter SLOWEST. Payloads encode their own
indices, on a non-cubic 3x2x2 mesh, so any axis permutation shows.

The export tests run without openmc and h5py (CI installs neither): the
statepoint is an injected StatePoint-like object, the HDF5 copy is skipped
(write_h5=False), both modules are blocked in sys.modules, and the OpenMC
executable is a fake script printing a known --version banner. Its mtime is
set before the synthetic statepoint's date_and_time (the --openmc-binary
mtime heuristic refuses a newer build). Run without arguments, as `tfm_a run`
invokes it, the fake logs its working directory and $OPENMC_CROSS_SECTIONS
and writes placeholder statepoint files, so `run` and `export --run-info`
(the regeneration recipe) are driven end to end. A fake `ldd` on PATH stands
in for the libopenmc the executable loads. Only the generator, IDWarning and
HDF5-copy tests need openmc / h5py.
"""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import types
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
DECK_SHA256 = 'ed421e664cd31355eeccb975fb71e49eff4dff567c2d3168de270955aac4a6fa'

_spec = importlib.util.spec_from_file_location('tfm_a', ROOT / 'tools' / 'tfm_a.py')
tfm_a = importlib.util.module_from_spec(_spec)
sys.modules.setdefault('tfm_a', tfm_a)
_spec.loader.exec_module(tfm_a)

NX, NY, NZ = 3, 2, 2               # non-cubic, nz > 1, nx != ny
N = NX * NY * NZ
NF = 6                             # delayed families
LL, UR = [-90.0, -90.0, -40.0], [90.0, 90.0, 40.0]
SP_VERSION = (0, 16, 1)
FILE_VERSION = (18, 2)
SP_DATE = '2026-10-01 21:43:59'            # synthetic statepoint date_and_time (naive local)
BUILD_TIME = datetime(2026, 9, 30, 12, 0, 0)  # fake build mtime: predates SP_DATE
INPUTS = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml')
RUN_INFO, RUN_LOG = 'tfm_a_run_info.json', 'openmc_run.log'
COMMIT = '342a2736dd46fbecc03d41694d7c3652796cf701'
BANNER = f"""OpenMC version 0.16.1-dev50
Commit hash: {COMMIT}
Copyright (c) 2011-2026 MIT, UChicago Argonne LLC, and contributors
MIT/X license at <https://docs.openmc.org/en/latest/license.html>
Build type:            RelWithDebInfo
MPI enabled:           no"""
BANNER_0153 = """OpenMC version 0.15.3
Commit hash: 27e38e894697bb32a1dac7848d2618818b6b8daf
Build type:            RelWithDebInfo"""


# ------------------------------------------- OpenMC conventions (independent)

def flat_bin(ix, iy, iz, nx=NX, ny=NY):
    """OpenMC RegularMesh flat bin, x fastest."""
    return ix + nx * (iy + ny * iz)


def cell_of(d, nx=NX, ny=NY):
    return d % nx, (d // nx) % ny, d // (nx * ny)


def label(ix, iy, iz):
    """Distinct value per mesh cell that spells out its indices."""
    return 1.0 + ix + 10.0 * iy + 100.0 * iz


def nu_value(b, d):          # [MeshBorn b, Mesh d]: carries the dest-cell label
    return 1000.0 * (b + 1) + label(*cell_of(d))


def delayed_value(b, d, f):  # [MeshBorn b, Mesh d, DelayedGroup f]
    return 1.0e5 * (b + 1) + 100.0 * d + f


def two_filter_payload(value):
    """OpenMC flat order for [MeshBorn, Mesh]: bin k = b*N + d."""
    out = np.empty(N * N)
    for b in range(N):
        for d in range(N):
            out[b * N + d] = value(b, d)
    return out


def three_filter_payload(value):
    """OpenMC flat order for [MeshBorn, Mesh, DelayedGroup]: k = (b*N + d)*NF + f."""
    out = np.empty(N * N * NF)
    for b in range(N):
        for d in range(N):
            for f in range(NF):
                out[(b * N + d) * NF + f] = value(b, d, f)
    return out


def inverse_velocity_payload():
    """OpenMC flat order for [Mesh]: bin d = flat_bin(ix, iy, iz)."""
    out = np.empty(N)
    for iz in range(NZ):
        for iy in range(NY):
            for ix in range(NX):
                out[flat_bin(ix, iy, iz)] = label(ix, iy, iz)
    return out


# ------------------------------------------------------ StatePoint stand-ins
# Class names matter: the exporter checks type(obj).__name__.

class RegularMesh:
    def __init__(self, dims=(NX, NY, NZ), lower_left=LL, upper_right=UR):
        self.dimension = tuple(dims)
        self.lower_left = list(lower_left)
        self.upper_right = list(upper_right)


class MeshBornFilter:
    def __init__(self, mesh, num_bins=None):
        self.mesh = mesh
        self.num_bins = int(np.prod(mesh.dimension)) if num_bins is None else num_bins


class MeshFilter(MeshBornFilter):
    pass


class DelayedGroupFilter:
    def __init__(self, bins=tuple(range(1, NF + 1))):
        self.bins = list(bins)
        self.num_bins = len(self.bins)


class FakeTally:
    def __init__(self, filters, score, mean):
        self.filters = filters
        self.scores = [score]
        # OpenMC shape: (filter bins, nuclides, scores)
        self.mean = np.asarray(mean, dtype=float).reshape(-1, 1, 1)
        self.std_dev = (0.5 + 0.01 * np.asarray(mean, dtype=float)).reshape(-1, 1, 1)


class FakeStatePoint:
    def __init__(self, tallies, version=SP_VERSION, **meta):
        self._tallies = tallies
        self.seed = np.int64(meta.get('seed', 20261001))
        self.n_particles = np.int64(meta.get('n_particles', 10000))
        self.n_batches = np.int32(meta.get('n_batches', 150))
        self.n_inactive = np.int32(meta.get('n_inactive', 50))
        self.n_realizations = np.int32(meta.get('n_realizations', 100))
        self.date_and_time = SP_DATE
        self.version = tuple(np.int32(x) for x in version)
        self._f = types.SimpleNamespace(attrs={'version': np.array(FILE_VERSION, dtype=np.int32)})

    def get_tally(self, id):
        return self._tallies[id]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def payload():
    """Raw OpenMC-ordered tally means per score (name -> flat vector)."""
    return {
        'nu_fission': two_filter_payload(nu_value),
        'prompt_nu_fission': two_filter_payload(lambda b, d: nu_value(b, d) + 0.25),
        'absorption': two_filter_payload(lambda b, d: nu_value(b, d) + 0.5),
        'delayed_nu_fission': three_filter_payload(delayed_value),
        'inverse_velocity': inverse_velocity_payload(),
    }


def fake_statepoint(raw=None, mesh=None, drop=(), **kw):
    raw = payload() if raw is None else raw
    mesh = RegularMesh() if mesh is None else mesh
    born, dest, dg = MeshBornFilter(mesh), MeshFilter(mesh), DelayedGroupFilter()
    tallies = {
        1: FakeTally([born, dest], 'nu-fission', raw['nu_fission']),
        2: FakeTally([born, dest], 'prompt-nu-fission', raw['prompt_nu_fission']),
        3: FakeTally([born, dest, dg], 'delayed-nu-fission', raw['delayed_nu_fission']),
        4: FakeTally([born, dest], 'absorption', raw['absorption']),
        5: FakeTally([dest], 'inverse-velocity', raw['inverse_velocity']),
    }
    for tid in drop:
        del tallies[tid]
    return FakeStatePoint(tallies, **kw)


# --------------------------------------------------------- run-directory kit

def set_mtime(path, when: datetime):
    """Set atime/mtime of path to the naive local time `when`."""
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def fake_openmc(tmp_path, banner=BANNER, rc=0, name='openmc', mtime=BUILD_TIME,
                run_rc=0, writes=('statepoint.150.h5',)):
    """Fake OpenMC executable. `--version` prints `banner` and exits rc. With
    no arguments (a run, as `tfm_a run` invokes it) it prints its physical
    working directory and $OPENMC_CROSS_SECTIONS, writes a placeholder file
    per name in `writes` into the working directory, and exits run_rc. Any
    other invocation exits 3. Its mtime is set to `mtime` (default
    BUILD_TIME, before the synthetic statepoint's date_and_time)."""
    path = tmp_path / 'bin' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['#!/bin/sh',
             'if [ "$1" = "--version" ]; then',
             f"cat <<'EOF'\n{banner}\nEOF",
             f'exit {rc}',
             'fi',
             'if [ "$#" -ne 0 ]; then echo "unexpected: $*" >&2; exit 3; fi',
             'echo "cwd=$(pwd -P)"',
             'echo "OPENMC_CROSS_SECTIONS=$OPENMC_CROSS_SECTIONS"']
    lines += [f"echo 'synthetic {sp} written by {name}' > '{sp}'" for sp in writes]
    lines.append(f'exit {run_rc}')
    path.write_text('\n'.join(lines) + '\n')
    path.chmod(0o755)
    if mtime is not None:
        set_mtime(path, mtime)
    return path


def fake_ldd(tmp_path, monkeypatch, lib):
    """Put an `ldd` first on PATH that reports `lib` as the libopenmc of any
    executable (glibc ldd output format)."""
    d = tmp_path / 'ldd-bin'
    d.mkdir(exist_ok=True)
    ldd = d / 'ldd'
    ldd.write_text('#!/bin/sh\n'
                   "printf '\\tlinux-vdso.so.1 (0x00007ffd5a3f2000)\\n'\n"
                   f"printf '\\tlibopenmc.so => %s (0x00007f1c2a000000)\\n' '{lib}'\n"
                   "printf '\\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f1c29c00000)\\n'\n")
    ldd.chmod(0o755)
    monkeypatch.setenv('PATH', f'{d}{os.pathsep}{os.environ.get("PATH", "")}')
    return ldd


def snapshot(directory):
    """{name: bytes} of the files in directory."""
    return {p.name: p.read_bytes() for p in sorted(Path(directory).iterdir()) if p.is_file()}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def kit(tmp_path, monkeypatch):
    """Run dir with inputs + a placeholder statepoint file, a generate-style
    mesh spec next to tallies.xml, a deck, a cross-section index, and a
    fake executable. The OpenMC clone lookup is pointed at a missing path."""
    monkeypatch.setattr(tfm_a, 'OPENMC_CLONE', tmp_path / 'no-openmc-clone')
    deck = tmp_path / 'deck'
    deck.mkdir()
    (deck / 'geometry.xml').write_text('<geometry/>\n')
    (deck / 'materials.xml').write_text('<materials/>\n')
    (deck / 'settings.xml').write_text('<settings><particles>10</particles></settings>\n')
    gen = tmp_path / 'gen'
    gen.mkdir()
    (gen / 'tallies.xml').write_text('<tallies/>\n')
    spec = {'mesh': {'type': 'regular', 'dims': [NX, NY, NZ], 'lower_left': LL,
                     'upper_right': UR},
            'scores': {name: {'tally_id': tid, 'filters': list(kinds)}
                       for name, (tid, kinds) in {
                           'nu_fission': (1, ('MeshBornFilter', 'MeshFilter')),
                           'prompt_nu_fission': (2, ('MeshBornFilter', 'MeshFilter')),
                           'delayed_nu_fission': (3, ('MeshBornFilter', 'MeshFilter',
                                                      'DelayedGroupFilter')),
                           'absorption': (4, ('MeshBornFilter', 'MeshFilter')),
                           'inverse_velocity': (5, ('MeshFilter',))}.items()},
            'delayed_families': NF, 'deck_dir': str(deck),
            'deck_sha256': tfm_a.deck_sha256(deck)}
    spec_path = gen / 'tfm_a_mesh.json'
    spec_path.write_text(json.dumps(spec))
    run = tmp_path / 'run'
    run.mkdir()
    for name in ('geometry.xml', 'materials.xml'):
        (run / name).write_bytes((deck / name).read_bytes())
    (run / 'settings.xml').write_text('<settings><particles>10000</particles></settings>\n')
    (run / 'tallies.xml').write_bytes((gen / 'tallies.xml').read_bytes())
    sp_path = run / 'statepoint.150.h5'
    sp_path.write_bytes(b'placeholder: the StatePoint object is injected\n')
    xs = tmp_path / 'xs' / 'cross_sections.xml'
    xs.parent.mkdir()
    xs.write_text('<cross_sections/>\n')
    return types.SimpleNamespace(tmp=tmp_path, deck=deck, spec_path=spec_path, spec=spec,
                                 run=run, sp_path=sp_path, xs=xs, binary=fake_openmc(tmp_path))


def fresh_run_dir(kit, name='run_fresh'):
    """Run directory holding the kit's four OpenMC inputs and no run outputs."""
    d = kit.tmp / name
    d.mkdir()
    for n in INPUTS:
        (d / n).write_bytes((kit.run / n).read_bytes())
    return d


@pytest.fixture
def no_openmc_h5py(monkeypatch):
    """Make `import openmc` and `import h5py` fail, as in CI."""
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setitem(sys.modules, 'h5py', None)


def export(kit, out, statepoint=None, **kw):
    kw.setdefault('openmc_binary', kit.binary)
    kw.setdefault('cross_sections', kit.xs)
    return tfm_a.export(kit.sp_path, kit.spec_path, out,
                        statepoint=fake_statepoint() if statepoint is None else statepoint,
                        write_h5=kw.pop('write_h5', False), **kw)


def export_run_info(kit, sp_path, record, out, statepoint=None, **kw):
    """export(run_info=record) of sp_path with an injected StatePoint."""
    return tfm_a.export(sp_path, kit.spec_path, out, run_info=record,
                        statepoint=fake_statepoint() if statepoint is None else statepoint,
                        write_h5=False, **kw)


# ======================================================= layout / orientation

def test_inverse_velocity_layout_flat_dest_and_xyz_view(kit, no_openmc_h5py):
    """inverse_velocity_mean is the flat [dest] vector in OpenMC bin order;
    the *_xyz view satisfies view[ix, iy, iz] == label(ix, iy, iz)."""
    out = kit.tmp / 'out'
    export(kit, out)
    z = np.load(out / 'tfm_a_matrices.npz')
    flat = z['inverse_velocity_mean']
    assert flat.shape == (N,)
    for d in range(N):
        assert flat[d] == label(*cell_of(d)), d
    view = z['inverse_velocity_mean_xyz']
    assert view.shape == (NX, NY, NZ)
    for ix in range(NX):
        for iy in range(NY):
            for iz in range(NZ):
                assert view[ix, iy, iz] == label(ix, iy, iz), (ix, iy, iz)
                assert flat[flat_bin(ix, iy, iz)] == label(ix, iy, iz)
    sd = z['inverse_velocity_std_dev']
    for d in range(N):
        assert sd[d] == 0.5 + 0.01 * label(*cell_of(d))
    assert z['inverse_velocity_std_dev_xyz'][2, 1, 1] == 0.5 + 0.01 * label(2, 1, 1)
    # Same dest axis as the matrices: nu_fission_mean[d, b] carries label(d).
    nu = z['nu_fission_mean']
    for d in range(N):
        for b in range(N):
            assert nu[d, b] - 1000.0 * (b + 1) == flat[d]
    np.testing.assert_array_equal(z['mesh_dims'], [NX, NY, NZ])


def test_two_and_three_filter_orientation(kit, no_openmc_h5py):
    """[MeshBorn, Mesh] -> (dest, born); [MeshBorn, Mesh, DelayedGroup] ->
    (dest, born, family 0..5), from first-filter-slowest flat bins."""
    out = kit.tmp / 'out'
    export(kit, out)
    z = np.load(out / 'tfm_a_matrices.npz')
    for key, offset in (('nu_fission', 0.0), ('prompt_nu_fission', 0.25), ('absorption', 0.5)):
        m, s = z[f'{key}_mean'], z[f'{key}_std_dev']
        assert m.shape == s.shape == (N, N)
        for d in range(N):
            for b in range(N):
                assert m[d, b] == nu_value(b, d) + offset, (key, d, b)
                assert s[d, b] == 0.5 + 0.01 * (nu_value(b, d) + offset)
    m = z['delayed_nu_fission_mean']
    assert m.shape == z['delayed_nu_fission_std_dev'].shape == (N, N, NF)
    for d in range(N):
        for b in range(N):
            for f in range(NF):
                assert m[d, b, f] == delayed_value(b, d, f), (d, b, f)
    assert z['delayed_nu_fission_std_dev'][4, 7, 5] == 0.5 + 0.01 * delayed_value(7, 4, 5)


def test_statepoint_mapping_check_detects_scrambled_layout(kit, no_openmc_h5py):
    """The manifest's statepoint-mapping check compares exported arrays with
    the raw OpenMC tally order: 0 for the export, nonzero for the old
    C-order inverse-velocity layout or a born/dest transpose."""
    out = kit.tmp / 'out'
    export(kit, out)
    with np.load(out / 'tfm_a_matrices.npz') as z:
        arrays = {k: z[k] for k in z.files}
    raw = {k: (v, 0.5 + 0.01 * v) for k, v in payload().items()}
    dims = (NX, NY, NZ)
    ok = tfm_a.statepoint_mapping_check(arrays, raw, dims)
    assert ok and all(v == 0.0 for v in ok.values())
    bad = dict(arrays, inverse_velocity_mean_xyz=raw['inverse_velocity'][0].reshape(dims))
    assert tfm_a.statepoint_mapping_check(bad, raw, dims)['inverse_velocity_mean_xyz'] > 0
    bad = dict(arrays, nu_fission_mean=arrays['nu_fission_mean'].T.copy())
    assert tfm_a.statepoint_mapping_check(bad, raw, dims)['nu_fission_mean'] > 0
    bad = dict(arrays, delayed_nu_fission_mean=arrays['delayed_nu_fission_mean']
               .transpose(1, 0, 2).copy())
    assert tfm_a.statepoint_mapping_check(bad, raw, dims)['delayed_nu_fission_mean'] > 0
    # The old exporter's flat view of the C-order array (ravel order 'F').
    bad = dict(arrays, inverse_velocity_mean=raw['inverse_velocity'][0].reshape(dims)
               .ravel(order='F'))
    assert tfm_a.statepoint_mapping_check(bad, raw, dims)['inverse_velocity_mean'] > 0


def test_export_rejects_mesh_or_filter_mismatch(kit, no_openmc_h5py):
    """The statepoint's mesh and bins must match the spec; an axis-permuted
    mesh with the same bin count (2x3x2) is rejected, as is a [Mesh]
    filter with the wrong bin count or a wrong filter set."""
    with pytest.raises(ValueError, match='mesh differs'):
        export(kit, kit.tmp / 'o1', fake_statepoint(mesh=RegularMesh(dims=(NY, NX, NZ))))
    with pytest.raises(ValueError, match='mesh differs'):
        export(kit, kit.tmp / 'o2', fake_statepoint(mesh=RegularMesh(upper_right=[90., 90., 41.])))
    sp = fake_statepoint()
    sp._tallies[5].filters = [MeshFilter(RegularMesh(), num_bins=N - 1)]
    with pytest.raises(ValueError, match='bins'):
        export(kit, kit.tmp / 'o3', sp)
    sp = fake_statepoint()
    sp._tallies[5].filters = [MeshBornFilter(RegularMesh()), MeshFilter(RegularMesh())]
    with pytest.raises(ValueError, match='filters'):
        export(kit, kit.tmp / 'o4', sp)
    raw = payload()
    raw['absorption'][3] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        export(kit, kit.tmp / 'o5', fake_statepoint(raw))
    for d in ('o1', 'o2', 'o3', 'o4', 'o5'):
        assert not (kit.tmp / d / 'manifest.json').exists()
        assert not (kit.tmp / d / 'tfm_a_matrices.npz').exists()


# ======================================================== CI-runnable export

def test_export_without_openmc_or_h5py_manifest(kit, no_openmc_h5py):
    out = kit.tmp / 'out'
    manifest_path = export(kit, out)
    assert manifest_path == out / 'manifest.json'
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'tfm_a_matrices.npz']
    man = json.loads(manifest_path.read_text())
    z = np.load(out / 'tfm_a_matrices.npz')

    assert man['artifact_schema_version'] == 2
    assert man['phase'] == 'TFM-A'
    datetime.fromisoformat(man['generation_date'])

    # Renamed generation-time quantity: unweighted ell/k, not Lambda_eff.
    raw = payload()
    expected = raw['inverse_velocity'].sum() / raw['nu_fission'].sum()
    assert 'lambda_p_estimate_s' not in z.files
    assert float(z['generation_time_unweighted_s']) == pytest.approx(expected, rel=1e-15)
    ta = man['time_approximation']
    assert 'lambda_p_estimate_s' not in ta and 'bound' not in ta
    assert ta['generation_time_unweighted_s'] == pytest.approx(expected, rel=1e-15)
    assert ta['is_lambda_eff'] is False
    assert 'not Lambda_eff' in ta['note'] and 'TFM-B P2' in ta['note']

    # Statepoint-mapping check covers every exported tally array, exactly 0.
    mapping = man['statepoint_mapping_check']['max_abs_diff']
    tally_keys = set(z.files) - {'generation_time_unweighted_s', 'mesh_dims'}
    assert set(mapping) == tally_keys
    assert len(tally_keys) == 12
    assert all(v == 0.0 for v in mapping.values())
    assert man['round_trip']['npz_max_abs_diff'] == 0.0
    assert 'h5_max_abs_diff' not in man['round_trip']
    assert man['artifacts_sha256'] == {'tfm_a_matrices.npz': sha(out / 'tfm_a_matrices.npz')}

    # Provenance and run metadata.
    assert man['statepoint_sha256'] == sha(kit.sp_path)
    assert man['statepoint_metadata'] == {
        'seed': 20261001, 'n_particles': 10000, 'n_batches': 150, 'n_inactive': 50,
        'n_realizations': 100, 'date_and_time': '2026-10-01 21:43:59',
        'openmc_version': [0, 16, 1], 'file_version': [18, 2]}
    assert man['run_inputs_sha256'] == {n: sha(kit.run / n) for n in (
        'geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml')}
    assert man['run_inputs_match_generation'] == {
        'geometry.xml': True, 'materials.xml': True, 'settings.xml': False,
        'tallies.xml': True}
    assert man['run_info'] is None
    b = man['openmc_run_binary']
    assert b['path'] == str(kit.binary)
    assert b['version'] == [0, 16, 1]
    assert b['version_string'] == '0.16.1-dev50'   # full printed version, -devNN kept
    assert b['commit_hash_printed'] == COMMIT
    assert b['sha256'] == sha(kit.binary)
    assert b['mtime_local'] == BUILD_TIME.isoformat()
    # --openmc-binary is asserted by the caller, not bound to the run.
    assert b['binding'] == 'asserted at export'
    assert 'asserted by the caller' in b['source']
    assert '--run-info' in b['binding_note']
    mc = b['mtime_check']
    assert mc['passed'] is True and mc['newer_than_statepoint'] == []
    assert mc['statepoint_date_and_time'] == SP_DATE
    assert mc['mtimes_local'] == {'executable': BUILD_TIME.isoformat()}  # no libopenmc
    assert mc['heuristic'] and mc['limits'] and 'local time' in mc['clock']
    # Exporter identity: this tools/tfm_a.py.
    ex = man['exporter']
    assert ex['path'] == str((ROOT / 'tools' / 'tfm_a.py').resolve())
    assert ex['sha256'] == sha(ROOT / 'tools' / 'tfm_a.py')
    assert set(ex) == {'path', 'sha256', 'repo', 'repo_head', 'repo_dirty', 'repo_dirty_scope',
                       'repo_unavailable_reason'}
    assert man['cross_sections']['path'] == str(kit.xs)
    assert man['cross_sections']['sha256'] == sha(kit.xs)
    assert man['openmc_clone_at_export']['available'] is False
    assert 'export-time context only' in man['openmc_clone_at_export']['scope']
    assert man['deck_sha256'] == kit.spec['deck_sha256']
    assert man['mesh_spec']['sha256'] == sha(kit.spec_path)
    assert man['mesh_binning'] == {'type': 'regular', 'dims': [NX, NY, NZ], 'lower_left': LL,
                                   'upper_right': UR, 'checked_against_statepoint': True}
    assert man['group_structure'] == {'energy': 'single', 'delayed_families': NF}
    assert 'per total source neutron' in man['normalization_basis']
    o = man['orientation']
    assert 'd = ix + nx*(iy + ny*iz)' in o['flat_mesh_bin_index']
    assert o['fission_matrix'] == 'rows=destination bin, cols=birth bin'
    assert "order='F'" in o['inverse_velocity_xyz']


def test_export_is_append_only(kit, no_openmc_h5py):
    out = kit.tmp / 'out'
    export(kit, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError, match='append-only'):
        export(kit, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    # A directory holding only a data file (no manifest) is refused too.
    partial = kit.tmp / 'partial'
    partial.mkdir()
    (partial / 'tfm_a_matrices.npz').write_bytes(b'stale')
    with pytest.raises(FileExistsError):
        export(kit, partial)
    assert (partial / 'tfm_a_matrices.npz').read_bytes() == b'stale'
    assert not (partial / 'manifest.json').exists()


def _stub_openmc(monkeypatch, statepoint):
    """Stub `openmc` module whose StatePoint returns `statepoint`."""
    calls = []
    stub = types.ModuleType('openmc')

    def StatePoint(path, autolink=True):
        calls.append((path, autolink))
        return statepoint
    stub.StatePoint = StatePoint
    monkeypatch.setitem(sys.modules, 'openmc', stub)
    monkeypatch.setitem(sys.modules, 'h5py', None)
    return calls


def _cli_export(kit, out, *extra, binary=None):
    return tfm_a.main(['export', '--statepoint', str(kit.sp_path), '--mesh-spec',
                       str(kit.spec_path), '--out-dir', str(out), '--openmc-binary',
                       str(kit.binary if binary is None else binary), '--cross-sections',
                       str(kit.xs), '--no-h5', *extra])


def test_cli_export_exit_codes(kit, monkeypatch, capsys):
    """CLI: success 0; second export into the same directory 2
    (FileExistsError, outputs untouched); missing tally 2, no manifest."""
    calls = _stub_openmc(monkeypatch, fake_statepoint())
    out = kit.tmp / 'out'
    assert _cli_export(kit, out) == 0
    assert calls == [(str(kit.sp_path), False)]
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    capsys.readouterr()
    assert _cli_export(kit, out) == 2
    assert 'FileExistsError' in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before

    _stub_openmc(monkeypatch, fake_statepoint(drop=(5,)))
    out2 = kit.tmp / 'out2'
    assert _cli_export(kit, out2) == 2
    assert 'tfm_a failed' in capsys.readouterr().err
    assert not (out2 / 'manifest.json').exists()
    # Neither or both of --openmc-binary / --run-info: argparse exit 2.
    for argv in (['export', '--statepoint', str(kit.sp_path), '--mesh-spec',
                  str(kit.spec_path), '--out-dir', str(kit.tmp / 'o3')],
                 ['export', '--statepoint', str(kit.sp_path), '--mesh-spec',
                  str(kit.spec_path), '--out-dir', str(kit.tmp / 'o3'),
                  '--openmc-binary', str(kit.binary), '--run-info', 'x.json']):
        with pytest.raises(SystemExit) as exc:
            tfm_a.main(argv)
        assert exc.value.code == 2


def test_generate_is_append_only(tmp_path, no_openmc_h5py, capsys):
    out = tmp_path / 'gen'
    out.mkdir()
    (out / 'tallies.xml').write_text('<tallies>kept</tallies>')
    with pytest.raises(FileExistsError):
        tfm_a.generate(DECK, out, NX, NY, NZ)
    assert tfm_a.main(['generate', '--deck-dir', str(DECK), '--out-dir', str(out)]) == 2
    assert 'FileExistsError' in capsys.readouterr().err
    assert (out / 'tallies.xml').read_text() == '<tallies>kept</tallies>'
    assert not (out / 'tfm_a_mesh.json').exists()


def test_export_h5_copy_matches_npz(kit):
    h5py = pytest.importorskip('h5py')
    out = kit.tmp / 'out'
    man = json.loads(export(kit, out, write_h5=True).read_text())
    z = np.load(out / 'tfm_a_matrices.npz')
    with h5py.File(out / 'tfm_a_matrices.h5', 'r') as hf:
        assert set(hf) == set(z.files)
        for k in z.files:
            np.testing.assert_array_equal(hf[k][()], z[k])
    assert man['round_trip']['h5_max_abs_diff'] == 0.0
    assert man['artifacts_sha256'] == {'tfm_a_matrices.npz': sha(out / 'tfm_a_matrices.npz'),
                                       'tfm_a_matrices.h5': sha(out / 'tfm_a_matrices.h5')}


# ================================================================ provenance

def test_binary_provenance_parses_fake_version_banner(tmp_path):
    exe = fake_openmc(tmp_path)
    p = tfm_a.binary_provenance(exe)
    assert p['path'] == str(exe)
    assert p['resolved'] == str(exe.resolve())
    assert p['version'] == [0, 16, 1]
    assert p['version_string'] == '0.16.1-dev50'
    assert p['mtime_local'] == BUILD_TIME.isoformat()
    assert p['commit_hash_printed'] == COMMIT
    assert p['sha256'] == sha(exe)
    assert p['version_output'] == BANNER
    assert p['libopenmc'] is None  # a shell script loads no libopenmc
    # A symlink is recorded as given and resolved to the hashed target.
    link = tmp_path / 'openmc-link'
    link.symlink_to(exe)
    q = tfm_a.binary_provenance(link)
    assert q['path'] == str(link) and q['resolved'] == str(exe.resolve())
    assert q['sha256'] == sha(exe)
    # A release build prints no suffix.
    r = tfm_a.binary_provenance(fake_openmc(tmp_path, banner=BANNER_0153, name='openmc-0.15.3'))
    assert r['version'] == [0, 15, 3] and r['version_string'] == '0.15.3'


def test_binary_provenance_rejects_non_openmc(tmp_path):
    with pytest.raises(ValueError, match='not found'):
        tfm_a.binary_provenance(tmp_path / 'missing-openmc')
    with pytest.raises(ValueError, match='does not report'):
        tfm_a.binary_provenance(fake_openmc(tmp_path, banner='hello world', name='notomc'))
    with pytest.raises(ValueError, match='does not report'):
        tfm_a.binary_provenance(fake_openmc(tmp_path, rc=1, name='failing'))


def test_export_refuses_binary_statepoint_version_mismatch(kit, no_openmc_h5py):
    old = fake_openmc(kit.tmp, banner=BANNER_0153, name='openmc-0.15.3')
    out = kit.tmp / 'out'
    with pytest.raises(ValueError, match=r'is OpenMC \[0, 15, 3\] but the statepoint was '
                                         r'written by OpenMC \[0, 16, 1\]'):
        export(kit, out, openmc_binary=old)
    assert not out.exists() or not any(out.iterdir())
    # The matching binary is accepted for the same statepoint.
    export(kit, out)
    assert (out / 'manifest.json').exists()


def test_export_requires_explicit_binary_and_library(kit, no_openmc_h5py, monkeypatch):
    with pytest.raises(ValueError, match='exactly one'):
        tfm_a.export(kit.sp_path, kit.spec_path, kit.tmp / 'o', statepoint=fake_statepoint(),
                     write_h5=False)
    with pytest.raises(ValueError, match='exactly one'):
        export(kit, kit.tmp / 'o', run_info=kit.tmp / 'run_info.json')
    monkeypatch.delenv('OPENMC_CROSS_SECTIONS', raising=False)
    with pytest.raises(ValueError, match='cross-section library unknown'):
        export(kit, kit.tmp / 'o', cross_sections=None)
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(kit.xs))
    man = json.loads(export(kit, kit.tmp / 'o', cross_sections=None).read_text())
    assert man['cross_sections']['sha256'] == sha(kit.xs)


def _git_env():
    """os.environ without any GIT_* key, for the git processes these tests
    start: an inherited GIT_DIR (or GIT_WORK_TREE, GIT_INDEX_FILE,
    GIT_OBJECT_DIRECTORY) must not redirect a fixture repository's commits
    into another repository (TASK-20261007-03 item 1; the 2026-10-06
    incident)."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _drop_git_environ(monkeypatch):
    """Remove every inherited GIT_* variable from os.environ for the test's
    duration, so the code under test (the tools run git with os.environ)
    sees only the fixture repositories."""
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key)


def test_openmc_clone_context(tmp_path, monkeypatch):
    _drop_git_environ(monkeypatch)
    assert tfm_a.openmc_clone_context(tmp_path / 'nothing') == {
        'path': str(tmp_path / 'nothing'), 'available': False}
    repo = tmp_path / 'clone'
    repo.mkdir()
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
           '-c', 'commit.gpgsign=false']
    try:
        subprocess.run([*git, 'init', '-q', '-b', 'tfm-tallies'], check=True, env=_git_env())
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('git not usable')
    (repo / 'f.txt').write_text('a\n')
    subprocess.run([*git, 'add', 'f.txt'], check=True, env=_git_env())
    subprocess.run([*git, 'commit', '-q', '-m', 'c'], check=True, env=_git_env())
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                          text=True, env=_git_env()).stdout.strip()
    ctx = tfm_a.openmc_clone_context(repo)
    assert ctx == {'path': str(repo), 'available': True, 'head': head,
                   'branch': 'tfm-tallies', 'dirty_tracked': False}
    (repo / 'untracked.txt').write_text('u\n')
    assert tfm_a.openmc_clone_context(repo)['dirty_tracked'] is False
    (repo / 'f.txt').write_text('b\n')
    assert tfm_a.openmc_clone_context(repo)['dirty_tracked'] is True


# ================================ run + export --run-info (regeneration recipe)

@pytest.fixture
def decoy_xs(kit, monkeypatch):
    """$OPENMC_CROSS_SECTIONS set to a decoy library that must not be used."""
    decoy = kit.tmp / 'decoy' / 'cross_sections.xml'
    decoy.parent.mkdir()
    decoy.write_text('<cross_sections>decoy</cross_sections>\n')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(decoy))
    return decoy


def test_run_records_binary_library_inputs_and_statepoints(kit, decoy_xs):
    """`run` executes the given binary in the run dir with OPENMC_CROSS_SECTIONS
    set to the given library (not the inherited one), and records the binary,
    library, inputs and every statepoint it wrote; a rerun is refused."""
    exe = fake_openmc(kit.tmp, name='openmc-run', writes=('statepoint.100.h5',
                                                          'statepoint.150.h5'))
    run_dir = fresh_run_dir(kit)
    record = tfm_a.run(run_dir, exe, kit.xs)
    assert record == run_dir.resolve() / RUN_INFO
    info = json.loads(record.read_text())
    assert info['tool'] == 'tfm_a run'
    assert info['returncode'] == 0
    assert info['run_dir'] == str(run_dir.resolve())
    assert info['command'] == [str(exe)]
    b = info['openmc_binary']
    assert b['path'] == str(exe) and b['resolved'] == str(exe.resolve())
    assert b['sha256'] == sha(exe)
    assert b['version'] == [0, 16, 1] and b['version_string'] == '0.16.1-dev50'
    assert b['commit_hash_printed'] == COMMIT and b['version_output'] == BANNER
    assert b['mtime_local'] == BUILD_TIME.isoformat()
    assert info['cross_sections'] == {'path': str(kit.xs), 'resolved': str(kit.xs.resolve()),
                                      'sha256': sha(kit.xs)}
    assert info['inputs_sha256'] == {n: sha(run_dir / n) for n in INPUTS}
    assert info['statepoints_sha256'] == {n: sha(run_dir / n) for n in (
        'statepoint.100.h5', 'statepoint.150.h5')}
    assert info['openmc_clone_at_run'] == {'path': str(kit.tmp / 'no-openmc-clone'),
                                           'available': False}
    assert datetime.fromisoformat(info['started']) <= datetime.fromisoformat(info['finished'])
    # OpenMC saw the run dir as cwd and the given library, never the decoy.
    log = (run_dir / RUN_LOG).read_text()
    assert f'cwd={run_dir.resolve()}\n' in log
    assert f'OPENMC_CROSS_SECTIONS={kit.xs}\n' in log
    assert str(decoy_xs) not in log
    # Record written atomically (no .tmp left); nothing else appeared.
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(
        [*INPUTS, RUN_LOG, RUN_INFO, 'statepoint.100.h5', 'statepoint.150.h5'])
    # Append-only: a second run into the same directory is refused before
    # OpenMC starts (the log is not truncated) and changes nothing.
    before = snapshot(run_dir)
    with pytest.raises(FileExistsError, match='append-only'):
        tfm_a.run(run_dir, exe, kit.xs)
    assert snapshot(run_dir) == before


def test_run_library_defaults_to_environment(kit, monkeypatch):
    run_dir = fresh_run_dir(kit)
    monkeypatch.delenv('OPENMC_CROSS_SECTIONS', raising=False)
    with pytest.raises(ValueError, match='cross-section library unknown'):
        tfm_a.run(run_dir, kit.binary)
    assert sorted(p.name for p in run_dir.iterdir()) == sorted(INPUTS)  # OpenMC never ran
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(kit.xs))
    info = json.loads(tfm_a.run(run_dir, kit.binary).read_text())
    assert info['cross_sections']['path'] == str(kit.xs)
    assert info['cross_sections']['sha256'] == sha(kit.xs)
    assert f'OPENMC_CROSS_SECTIONS={kit.xs}\n' in (run_dir / RUN_LOG).read_text()


@pytest.mark.parametrize('existing', ['statepoint.150.h5', 'statepoint.10.h5', RUN_INFO,
                                      RUN_LOG, 'summary.h5', 'tallies.out'])
def test_run_refuses_directory_with_run_outputs(kit, existing):
    run_dir = fresh_run_dir(kit)
    (run_dir / existing).write_bytes(b'output of an earlier run\n')
    before = snapshot(run_dir)
    with pytest.raises(FileExistsError, match=f'already holds run outputs .*{existing}'):
        tfm_a.run(run_dir, kit.binary, kit.xs)
    assert snapshot(run_dir) == before


def test_run_failure_is_recorded_and_exits_2(kit, capsys):
    """A failing OpenMC run is recorded (returncode, no statepoints) and raises
    RuntimeError; the CLI exits 2. Neither record exports a statepoint."""
    crash = fake_openmc(kit.tmp, name='openmc-crash', run_rc=5, writes=())
    run_dir = fresh_run_dir(kit, 'run_crash')
    with pytest.raises(RuntimeError, match='OpenMC exited with 5 and 0 statepoint'):
        tfm_a.run(run_dir, crash, kit.xs)
    info = json.loads((run_dir / RUN_INFO).read_text())
    assert info['tool'] == 'tfm_a run' and info['returncode'] == 5
    assert info['statepoints_sha256'] == {}
    assert info['openmc_binary']['sha256'] == sha(crash)
    assert info['inputs_sha256'] == {n: sha(run_dir / n) for n in INPUTS}

    cli_dir = fresh_run_dir(kit, 'run_crash_cli')
    capsys.readouterr()
    assert tfm_a.main(['run', '--openmc-binary', str(crash), '--run-dir', str(cli_dir),
                       '--cross-sections', str(kit.xs)]) == 2
    err = capsys.readouterr().err
    assert 'tfm_a failed: RuntimeError' in err and 'exited with 5' in err
    assert json.loads((cli_dir / RUN_INFO).read_text())['returncode'] == 5

    # A statepoint written before a non-zero exit is recorded, but the
    # record is not that of a successful run: export refuses it.
    late = fake_openmc(kit.tmp, name='openmc-late-crash', run_rc=7)
    late_dir = fresh_run_dir(kit, 'run_late_crash')
    with pytest.raises(RuntimeError, match='OpenMC exited with 7 and 1 statepoint'):
        tfm_a.run(late_dir, late, kit.xs)
    info = json.loads((late_dir / RUN_INFO).read_text())
    assert info['returncode'] == 7
    assert info['statepoints_sha256'] == {'statepoint.150.h5': sha(late_dir / 'statepoint.150.h5')}
    out = kit.tmp / 'out_late_crash'
    with pytest.raises(ValueError, match='not the record of a successful tfm_a run'):
        export_run_info(kit, late_dir / 'statepoint.150.h5', late_dir / RUN_INFO, out)
    assert not out.exists()

    # rc 0 without a statepoint is a failed run too; a statepoint that
    # appears afterwards is not the run's.
    empty = fake_openmc(kit.tmp, name='openmc-no-output', writes=())
    empty_dir = fresh_run_dir(kit, 'run_no_output')
    with pytest.raises(RuntimeError, match='OpenMC exited with 0 and 0 statepoint'):
        tfm_a.run(empty_dir, empty, kit.xs)
    assert json.loads((empty_dir / RUN_INFO).read_text())['statepoints_sha256'] == {}
    (empty_dir / 'statepoint.150.h5').write_bytes(b'appeared after the run\n')
    out = kit.tmp / 'out_no_output'
    with pytest.raises(ValueError, match='is not a statepoint recorded in'):
        export_run_info(kit, empty_dir / 'statepoint.150.h5', empty_dir / RUN_INFO, out)
    assert not out.exists()


def test_export_run_info_binds_binary_recorded_at_run_time(kit, no_openmc_h5py, decoy_xs):
    """export --run-info takes binary and library from the run record (not
    from $OPENMC_CROSS_SECTIONS), labels the binding "recorded at run time",
    and is not subject to the --openmc-binary mtime heuristic: a rebuild
    after the run does not unbind the recorded binary."""
    run_dir = fresh_run_dir(kit)
    record = tfm_a.run(run_dir, kit.binary, kit.xs)
    info = json.loads(record.read_text())
    sp_path = run_dir / 'statepoint.150.h5'
    rebuilt = datetime(2026, 10, 2, 8, 32, 0)          # after SP_DATE
    set_mtime(kit.binary, rebuilt)

    out = kit.tmp / 'out'
    man = json.loads(export_run_info(kit, sp_path, record, out).read_text())
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'tfm_a_matrices.npz']
    assert man['run_info'] == {'path': str(record.resolve()), 'sha256': sha(record)}
    assert man['statepoint_sha256'] == sha(sp_path) == info['statepoints_sha256'][
        'statepoint.150.h5']
    assert man['run_inputs_sha256'] == info['inputs_sha256']
    b = man['openmc_run_binary']
    assert b['binding'] == 'recorded at run time'
    assert b['source'] == 'recorded at run time by tfm_a run'
    assert '--run-info' in b['binding_note']
    assert 'mtime_check' not in b
    assert {k: v for k, v in b.items() if k not in ('binding', 'binding_note', 'source')} == \
        info['openmc_binary']
    assert b['mtime_local'] == BUILD_TIME.isoformat()  # as recorded, not the rebuild
    xs = man['cross_sections']
    assert {k: v for k, v in xs.items() if k != 'source'} == info['cross_sections']
    assert xs['path'] == str(kit.xs) and xs['sha256'] == sha(kit.xs)
    assert xs['source'].startswith('run time')
    assert man['statepoint_metadata']['date_and_time'] == SP_DATE

    # The same statepoint attributed to the rebuilt binary via
    # --openmc-binary is refused by the mtime heuristic.
    out2 = kit.tmp / 'out2'
    with pytest.raises(ValueError, match='executable mtime 2026-10-02T08:32:00 is later'):
        tfm_a.export(sp_path, kit.spec_path, out2, openmc_binary=kit.binary,
                     cross_sections=kit.xs, statepoint=fake_statepoint(), write_h5=False)
    assert not out2.exists()


@pytest.mark.parametrize('tamper, match', [
    ('settings.xml', 'differ from those in'),
    ('tallies.xml', 'differ from those in'),
    ('statepoint', 'is not a statepoint recorded in'),
    ('returncode', 'not the record of a successful tfm_a run'),
    ('tool', 'not the record of a successful tfm_a run'),
    ('version', r'is OpenMC \[0, 15, 3\] but the statepoint was written by OpenMC \[0, 16, 1\]'),
    ('cross_sections', 'conflicts with --run-info'),
])
def test_export_run_info_refusals(kit, no_openmc_h5py, tamper, match):
    """Each way a run record can fail to bind the statepoint is refused, with
    no output written."""
    exe = fake_openmc(kit.tmp, banner=BANNER_0153, name='openmc-0.15.3') \
        if tamper == 'version' else kit.binary
    run_dir = fresh_run_dir(kit)
    record = tfm_a.run(run_dir, exe, kit.xs)
    sp_path, kw = run_dir / 'statepoint.150.h5', {}
    if tamper.endswith('.xml'):                      # input changed after the run
        (run_dir / tamper).write_text((run_dir / tamper).read_text() + '<!-- edited -->\n')
    elif tamper == 'statepoint':                     # statepoint replaced after the run
        sp_path.write_bytes(b'a statepoint from another run\n')
    elif tamper in ('returncode', 'tool'):
        info = json.loads(record.read_text())
        info[tamper] = 1 if tamper == 'returncode' else 'hand-written'
        record.write_text(json.dumps(info))
    elif tamper == 'cross_sections':
        kw['cross_sections'] = kit.xs
    out = kit.tmp / 'out'
    with pytest.raises(ValueError, match=match):
        export_run_info(kit, sp_path, record, out, **kw)
    assert not out.exists() or not any(out.iterdir())


def test_cli_run_then_export_run_info(kit, monkeypatch, capsys):
    """The documented regeneration recipe through the CLI: `run` (library from
    $OPENMC_CROSS_SECTIONS), then `export --run-info`; --cross-sections with
    --run-info exits 2 and writes nothing."""
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(kit.xs))
    run_dir = fresh_run_dir(kit)
    assert tfm_a.main(['run', '--openmc-binary', str(kit.binary), '--run-dir',
                       str(run_dir)]) == 0
    record = run_dir / RUN_INFO
    assert f'wrote {record.resolve()}' in capsys.readouterr().out
    sp_path = run_dir / 'statepoint.150.h5'
    calls = _stub_openmc(monkeypatch, fake_statepoint())
    argv = ['export', '--statepoint', str(sp_path), '--mesh-spec', str(kit.spec_path),
            '--run-info', str(record), '--no-h5']
    out = kit.tmp / 'export'
    assert tfm_a.main([*argv, '--out-dir', str(out)]) == 0
    assert calls == [(str(sp_path), False)]
    man = json.loads((out / 'manifest.json').read_text())
    assert man['openmc_run_binary']['binding'] == 'recorded at run time'
    assert man['openmc_run_binary']['sha256'] == sha(kit.binary)
    assert man['run_info']['sha256'] == sha(record)
    assert man['cross_sections']['sha256'] == sha(kit.xs)

    out2 = kit.tmp / 'export2'
    capsys.readouterr()
    assert tfm_a.main([*argv, '--out-dir', str(out2), '--cross-sections', str(kit.xs)]) == 2
    assert 'conflicts with --run-info' in capsys.readouterr().err
    assert not out2.exists()


# ============================================ --openmc-binary mtime heuristic

def test_export_refuses_executable_newer_than_statepoint(kit, no_openmc_h5py, monkeypatch,
                                                         capsys):
    """An executable modified after the statepoint's date_and_time cannot have
    written it: ValueError / CLI exit 2, nothing written. The comparison is in
    whole local seconds: a build in the statepoint's own second passes."""
    newer = fake_openmc(kit.tmp, name='openmc-rebuilt', mtime=datetime(2026, 10, 1, 21, 44, 0))
    out = kit.tmp / 'out'
    with pytest.raises(ValueError, match=r'executable mtime 2026-10-01T21:44:00 is later than '
                                         r'the statepoint date_and_time 2026-10-01 21:43:59'):
        export(kit, out, openmc_binary=newer)
    assert not out.exists()

    _stub_openmc(monkeypatch, fake_statepoint())
    out_cli = kit.tmp / 'out_cli'
    capsys.readouterr()
    assert _cli_export(kit, out_cli, binary=newer) == 2
    err = capsys.readouterr().err
    assert 'tfm_a failed: ValueError' in err and 'cannot be the build' in err
    assert not out_cli.exists()

    monkeypatch.setitem(sys.modules, 'openmc', None)
    same_second = fake_openmc(kit.tmp, name='openmc-same-second',
                              mtime=datetime(2026, 10, 1, 21, 43, 59, 900000))
    man = json.loads(export(kit, kit.tmp / 'out_same', openmc_binary=same_second).read_text())
    mc = man['openmc_run_binary']['mtime_check']
    assert mc['passed'] is True and mc['newer_than_statepoint'] == []
    assert mc['mtimes_local']['executable'].startswith('2026-10-01T21:43:59')


def test_export_refuses_libopenmc_newer_than_statepoint(kit, monkeypatch, no_openmc_h5py):
    """The libopenmc the executable loads (ldd) is hashed and checked too: a
    library rebuilt after the run refuses an older executable."""
    lib = kit.tmp / 'lib' / 'libopenmc.so'
    lib.parent.mkdir()
    lib.write_bytes(b'\x7fELF placeholder libopenmc\n')
    fake_ldd(kit.tmp, monkeypatch, lib)
    set_mtime(lib, datetime(2026, 10, 2, 8, 32, 0))     # rebuilt the morning after
    out = kit.tmp / 'out'
    with pytest.raises(ValueError, match=r'/bin/openmc: libopenmc mtime 2026-10-02T08:32:00 is later '
                                         r'than the statepoint date_and_time'):
        export(kit, out)
    assert not out.exists()

    set_mtime(lib, datetime(2026, 9, 30, 12, 0, 5))     # library predates the statepoint
    man = json.loads(export(kit, out).read_text())
    b = man['openmc_run_binary']
    assert b['libopenmc'] == {'path': str(lib.resolve()), 'sha256': sha(lib),
                              'mtime_local': '2026-09-30T12:00:05'}
    assert b['mtime_check']['mtimes_local'] == {'executable': BUILD_TIME.isoformat(),
                                                'libopenmc': '2026-09-30T12:00:05'}
    assert b['mtime_check']['passed'] is True


def test_export_libopenmc_mtime_refusal_with_spaces_in_the_paths(kit, monkeypatch,
                                                                 no_openmc_h5py, capsys):
    """REV-525c935-01: an executable and a libopenmc under directories with
    spaces. A library rebuilt after the run is refused (ValueError, CLI exit
    2, nothing written); a library that predates the statepoint passes, and
    the manifest records its whole path. Until 56c4ec4 the path was cut at
    the first blank, the record was None, and the export passed."""
    build = kit.tmp / 'open  mc build'
    exe = fake_openmc(build)                            # build/bin/openmc, BUILD_TIME
    lib = build / 'lib dir' / 'libopenmc.so'
    lib.parent.mkdir()
    lib.write_bytes(b'\x7fELF placeholder libopenmc, spaced build\n')
    fake_ldd(kit.tmp, monkeypatch, lib)
    set_mtime(lib, datetime(2026, 10, 2, 8, 32, 0))     # rebuilt the morning after
    out = kit.tmp / 'out'
    with pytest.raises(ValueError, match=re.escape(
            f'{exe}: libopenmc mtime 2026-10-02T08:32:00 is later than the statepoint '
            f'date_and_time {SP_DATE} (both local time), so it cannot be the build')):
        export(kit, out, openmc_binary=exe)
    assert not out.exists()

    _stub_openmc(monkeypatch, fake_statepoint())
    out_cli = kit.tmp / 'out_cli'
    capsys.readouterr()
    assert _cli_export(kit, out_cli, binary=exe) == 2
    err = capsys.readouterr().err
    assert f'tfm_a failed: ValueError: {exe}: libopenmc mtime 2026-10-02T08:32:00' in err
    assert not out_cli.exists()

    monkeypatch.setitem(sys.modules, 'openmc', None)
    set_mtime(lib, datetime(2026, 9, 30, 12, 0, 5))     # library predates the statepoint
    man = json.loads(export(kit, out, openmc_binary=exe).read_text())
    b = man['openmc_run_binary']
    assert b['path'] == str(exe) and b['sha256'] == sha(exe)
    assert b['libopenmc'] == {'path': str(lib.resolve()), 'sha256': sha(lib),
                              'mtime_local': '2026-09-30T12:00:05'}
    assert b['mtime_check']['mtimes_local'] == {'executable': BUILD_TIME.isoformat(),
                                                'libopenmc': '2026-09-30T12:00:05'}
    assert b['mtime_check']['newer_than_statepoint'] == []
    assert b['mtime_check']['passed'] is True


def test_binary_mtime_check_record(tmp_path):
    """binary_mtime_check names every file newer than the statepoint, converts
    an aware date_and_time to local time, and rejects a non-timestamp."""
    exe = fake_openmc(tmp_path, mtime=datetime(2026, 10, 1, 21, 44, 1))
    rec = tfm_a.binary_provenance(exe)
    lib = {'path': str(tmp_path / 'libopenmc.so'), 'sha256': '0' * 64,
           'mtime_local': '2026-10-02T08:32:00'}
    c = tfm_a.binary_mtime_check(dict(rec, libopenmc=lib), SP_DATE)
    assert c['passed'] is False
    assert c['newer_than_statepoint'] == ['executable', 'libopenmc']
    assert c['mtimes_local'] == {'executable': '2026-10-01T21:44:01',
                                 'libopenmc': '2026-10-02T08:32:00'}
    assert c['statepoint_date_and_time'] == SP_DATE
    assert tfm_a.binary_mtime_check(rec, '2026-10-01 21:44:01')['passed'] is True
    # An aware timestamp is compared in local time: one second either side.
    # Two offsets, so at least one differs from the host's local offset.
    for tz in (timezone.utc, timezone(timedelta(hours=5, minutes=30))):
        written = datetime(2026, 10, 1, 12, 0, 0, tzinfo=tz)
        os.utime(exe, (written.timestamp() - 1, written.timestamp() - 1))
        assert tfm_a.binary_mtime_check(tfm_a.binary_provenance(exe),
                                        written.isoformat())['passed'], tz
        os.utime(exe, (written.timestamp() + 1, written.timestamp() + 1))
        assert not tfm_a.binary_mtime_check(tfm_a.binary_provenance(exe),
                                            written.isoformat())['passed'], tz
    with pytest.raises(ValueError, match='not a timestamp'):
        tfm_a.binary_mtime_check(rec, 'Thu Oct  1 21:43:59 2026')


# ========================================================= exporter identity

def _git_init(repo):
    git = ['git', '-C', str(repo), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
           '-c', 'commit.gpgsign=false']
    try:
        subprocess.run([*git, 'init', '-q'], check=True, env=_git_env())
    except (OSError, subprocess.CalledProcessError):
        pytest.skip('git not usable')
    return git


def test_exporter_identity_in_git_repo(kit, monkeypatch, no_openmc_h5py):
    """A checkout holding the exporter: path and sha256 of the file, repo
    root, HEAD and tracked-file dirtiness; the manifest carries the same."""
    _drop_git_environ(monkeypatch)
    repo = kit.tmp / 'checkout'
    (repo / 'tools').mkdir(parents=True)
    copy = repo / 'tools' / 'tfm_a.py'
    copy.write_bytes((ROOT / 'tools' / 'tfm_a.py').read_bytes())
    git = _git_init(repo)
    subprocess.run([*git, 'add', 'tools/tfm_a.py'], check=True, env=_git_env())
    subprocess.run([*git, 'commit', '-q', '-m', 'exporter'], check=True, env=_git_env())
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], check=True, capture_output=True,
                          text=True, env=_git_env()).stdout.strip()
    monkeypatch.setattr(tfm_a, '__file__', str(copy))
    ident = tfm_a.exporter_identity()
    assert ident == {'path': str(copy.resolve()), 'sha256': sha(copy),
                     'repo': str(repo.resolve()), 'repo_head': head, 'repo_dirty': False,
                     'repo_dirty_scope': ident['repo_dirty_scope'],
                     'repo_unavailable_reason': None}
    assert 'tracked' in ident['repo_dirty_scope']
    man = json.loads(export(kit, kit.tmp / 'out').read_text())
    assert man['exporter'] == ident
    (repo / 'scratch.txt').write_text('untracked\n')
    assert tfm_a.exporter_identity()['repo_dirty'] is False
    copy.write_text(copy.read_text() + '# local edit\n')
    edited = tfm_a.exporter_identity()
    assert edited['repo_dirty'] is True and edited['repo_head'] == head
    assert edited['sha256'] == sha(copy) != ident['sha256']


def test_exporter_identity_outside_git_repo(tmp_path, monkeypatch):
    """Outside a repository, or without git, the repo fields are None and the
    reason is recorded; the file hash is still taken."""
    lone = tmp_path / 'lone'
    lone.mkdir()
    copy = lone / 'tfm_a.py'
    copy.write_bytes((ROOT / 'tools' / 'tfm_a.py').read_bytes())
    monkeypatch.setattr(tfm_a, '__file__', str(copy))
    _drop_git_environ(monkeypatch)          # before the deliberate ceiling below
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))  # tmp_path is inside this repo
    monkeypatch.setenv('LC_ALL', 'C')
    ident = tfm_a.exporter_identity()
    assert ident['path'] == str(copy.resolve()) and ident['sha256'] == sha(copy)
    assert (ident['repo'], ident['repo_head'], ident['repo_dirty']) == (None, None, None)
    reason = ident['repo_unavailable_reason']
    assert isinstance(reason, str) and reason
    if shutil.which('git') is not None:
        assert 'not a git repository' in reason
    json.dumps(ident, allow_nan=False)
    monkeypatch.setenv('PATH', str(tmp_path / 'empty-path'))
    ident = tfm_a.exporter_identity()
    assert ident['sha256'] == sha(copy)
    assert (ident['repo'], ident['repo_head'], ident['repo_dirty']) == (None, None, None)
    assert ident['repo_unavailable_reason'].startswith('git not runnable')


# ======================================================= statepoint metadata

def test_statepoint_metadata_from_synthetic_object():
    sp = fake_statepoint(seed=7, n_particles=2000, n_batches=40, n_inactive=15,
                         n_realizations=25)
    meta = tfm_a.statepoint_metadata(sp)
    assert meta == {'seed': 7, 'n_particles': 2000, 'n_batches': 40, 'n_inactive': 15,
                    'n_realizations': 25, 'date_and_time': '2026-10-01 21:43:59',
                    'openmc_version': [0, 16, 1], 'file_version': [18, 2]}
    assert all(type(meta[k]) is int for k in ('seed', 'n_particles', 'n_batches',
                                              'n_inactive', 'n_realizations'))
    json.dumps(meta, allow_nan=False)
    # A fixed-source statepoint has no n_inactive: fail, never return {}.
    del sp.n_inactive
    with pytest.raises(ValueError, match='eigenvalue statepoint'):
        tfm_a.statepoint_metadata(sp)


# ================================================================ deck hash

def _top_level_deck_hash(deck):
    """The original (top-level files only) deck hash definition."""
    h = hashlib.sha256()
    for p in sorted(deck.iterdir()):
        if p.is_file():
            h.update(p.name.encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


def test_deck_sha256_real_deck_hash_unchanged():
    assert tfm_a.deck_sha256(DECK) == DECK_SHA256
    assert _top_level_deck_hash(DECK) == DECK_SHA256


def test_deck_sha256_recursive_and_flat_compatible(tmp_path):
    deck = tmp_path / 'deck'
    deck.mkdir()
    (deck / 'geometry.xml').write_text('<geometry/>')
    (deck / 'settings.xml').write_text('<settings/>')
    flat = tfm_a.deck_sha256(deck)
    assert flat == _top_level_deck_hash(deck) == tfm_a.deck_sha256(deck)
    (deck / 'inc').mkdir()
    (deck / 'inc' / 'lattice.xml').write_text('<lattice>1</lattice>')
    nested = tfm_a.deck_sha256(deck)
    assert nested != flat
    (deck / 'inc' / 'lattice.xml').write_text('<lattice>2</lattice>')
    changed = tfm_a.deck_sha256(deck)
    assert changed not in (flat, nested)
    (deck / 'inc' / 'lattice.xml').rename(deck / 'inc' / 'lattice2.xml')
    assert tfm_a.deck_sha256(deck) not in (flat, nested, changed)
    with pytest.raises(ValueError):
        tfm_a.deck_sha256(tmp_path / 'missing')


# ============================================== generator (needs openmc)

def test_generate_emits_valid_tallies_xml(tmp_path):
    pytest.importorskip('openmc')
    deck_before = {p.relative_to(DECK): p.read_bytes() for p in DECK.rglob('*') if p.is_file()}
    out = tfm_a.generate(DECK, tmp_path / 'out', 4, 2, 1)
    assert {p.relative_to(DECK): p.read_bytes()
            for p in DECK.rglob('*') if p.is_file()} == deck_before

    root = ET.parse(out).getroot()
    assert root.tag == 'tallies'
    filters = {f.get('type'): f for f in root.iter('filter')}
    assert {'meshborn', 'mesh', 'delayedgroup'} <= set(filters)
    assert filters['delayedgroup'].findtext('bins').split() == ['1', '2', '3', '4', '5', '6']
    scores = {t.get('name'): t.findtext('scores') for t in root.iter('tally')}
    assert scores == {'nu_fission': 'nu-fission', 'prompt_nu_fission': 'prompt-nu-fission',
                      'delayed_nu_fission': 'delayed-nu-fission', 'absorption': 'absorption',
                      'inverse_velocity': 'inverse-velocity'}
    by_name = {t.get('name'): t for t in root.iter('tally')}
    assert by_name['nu_fission'].findtext('filters').split() == ['1', '2']
    assert by_name['delayed_nu_fission'].findtext('filters').split() == ['1', '2', '3']
    assert by_name['absorption'].findtext('filters').split() == ['1', '2']
    assert by_name['inverse_velocity'].findtext('filters').split() == ['2']

    spec = json.loads((tmp_path / 'out' / 'tfm_a_mesh.json').read_text())
    assert spec['mesh']['dims'] == [4, 2, 1]
    assert spec['delayed_families'] == 6
    assert spec['deck_sha256'] == DECK_SHA256
    with pytest.raises(FileExistsError):
        tfm_a.generate(DECK, tmp_path / 'out', 4, 2, 1)


def test_build_tallies_raises_no_idwarning():
    openmc = pytest.importorskip('openmc')
    from openmc.mixin import IDWarning
    # IDs left in the registry by earlier user code must not trigger it.
    openmc.reset_auto_ids()
    used = openmc.RegularMesh(mesh_id=1)
    used.dimension, used.lower_left, used.upper_right = (2, 2, 2), LL, UR
    openmc.MeshFilter(used, filter_id=2)
    openmc.Tally(tally_id=3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter('always')
        mesh, tallies = tfm_a.build_tallies(NX, NY, NZ)
        tfm_a.build_tallies(NX, NY, NZ)
    assert [str(w.message) for w in rec if issubclass(w.category, IDWarning)] == []
    assert mesh.id == 1 and tuple(mesh.dimension) == (NX, NY, NZ)
    assert [t.id for t in tallies] == [1, 2, 3, 4, 5]
    assert [[f.id for f in t.filters] for t in tallies] == [[1, 2], [1, 2], [1, 2, 3], [1, 2], [2]]
    openmc.reset_auto_ids()
