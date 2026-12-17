"""TFM-A: stock-tally generation, OpenMC run with provenance, and
statepoint -> matrix export.

Subcommands:
  generate : emit meshes/filters/tallies into tallies.xml plus the mesh spec
             tfm_a_mesh.json (no deck edits)
  run      : run a given OpenMC executable in a prepared run directory (deck
             XML + tallies.xml) with OPENMC_CROSS_SECTIONS set, recording the
             binary, library, inputs and statepoints in tfm_a_run_info.json
  export   : statepoint.h5 -> fission/absorption matrices (npz + hdf5) plus
             manifest.json with provenance

Provenance: the producing binary is never assumed. export takes it explicitly,
either as --run-info (tfm_a_run_info.json written by `run`; the binary is
"recorded at run time", and this is the only path that ties a binary to a run)
or as --openmc-binary (probed with --version at export time; "asserted at
export" by the caller). Either way export fails unless the binary's release
triple equals the statepoint's openmc_version attribute. That check only
separates releases: every develop build of a release reports the same x.y.z,
and the statepoint records no build identifier. The full printed version
(e.g. 0.16.1-dev52) and the printed commit hash are recorded, but the
statepoint cannot be checked against them.

--openmc-binary mtime heuristic: export also refuses (exit 2) when the
executable, or the libopenmc it loads (resolved with ldd at export time), has
an mtime later than the statepoint's date_and_time. A file modified after the
statepoint was written cannot be the build that wrote it. OpenMC stamps
date_and_time with the local wall-clock time at which it wrote the statepoint
(whole seconds, no time zone). The mtimes are read as naive local time on the
exporting host and truncated to whole seconds. Limits:
  - The check is one-sided. An earlier mtime does not prove that the binary
    wrote the statepoint: another build, a rebuild before the run, or a binary
    whose mtime was preserved or set back all pass.
  - A copy or reinstall that resets the mtime of an identical build is
    refused. Either restore its mtime, or regenerate with `run` and export with
    --run-info.
  - It assumes the run host and the exporting host share a local time zone and
    a clock. Another zone or clock skew on a shared filesystem shifts the
    comparison.
  - A fall-back DST transition breaks it. Each side is naive local time at
    the UTC offset of its own instant (the mtime through
    datetime.fromtimestamp, date_and_time at write time), so a DST change
    between the run and the export has no effect. But naive local time is
    not monotonic across a fall-back transition: when the build and the
    statepoint write both fall in the repeated hour, a build up to an hour
    after the run can pass, and one up to an hour before it can be refused.
  - The libopenmc checked is the one the loader resolves at export time, which
    is not necessarily the one loaded at run time.
--run-info is not subject to the check: the run record binds the binary.

The cross-section library is --cross-sections (default
$OPENMC_CROSS_SECTIONS), asserted at export; with --run-info it is the library
`run` gave OpenMC. Run metadata come from the statepoint, the statepoint and
the run inputs next to it are hashed, and the mesh is checked against the
statepoint's mesh filters. The OpenMC clone state is export-time context only.
The manifest also identifies the exporter: the sha256 of this file and the
HEAD and tracked-file dirtiness of the git repository that holds it.

Artifact layout (artifact_schema_version 2): OpenMC active-batch tally means
per total source neutron. Mesh bins use OpenMC's flat RegularMesh index
d = ix + nx*(iy + ny*iz) (x fastest) on every mesh axis:
  {nu_fission,prompt_nu_fission,absorption}_{mean,std_dev}  (dest, born)
  delayed_nu_fission_{mean,std_dev}     (dest, born, family); 1..6 -> 0..5
  inverse_velocity_{mean,std_dev}       (dest,) [s]
  inverse_velocity_{mean,std_dev}_xyz   [ix, iy, iz] = reshape(order='F')
  generation_time_unweighted_s          sum(inverse velocity)/sum(nu-fission)
                                        [s]: unweighted, mesh-restricted ell/k,
                                        NOT Lambda_eff
  mesh_dims                             [nx, ny, nz]

Outputs are append-only (existing outputs are refused with FileExistsError);
the manifest is written last and atomically (completion marker). Any failure
exits with code 2.
"""
from __future__ import annotations
import argparse, json, os, platform, subprocess, sys
from datetime import datetime
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:   # tools/ (shared helpers)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import tfm_provenance as P  # noqa: E402

ARTIFACT_SCHEMA_VERSION = 2
MESH_DEFAULT_BOUNDS = ((-90.0, -90.0, -40.0), (90.0, 90.0, 40.0))
MESH_DEFAULT_DIMS = (8, 8, 4)
DELAYED_FAMILIES = 6
# name -> (tally id, filters in OpenMC order (first filter slowest), score)
TALLIES = {
    'nu_fission': (1, ('MeshBornFilter', 'MeshFilter'), 'nu-fission'),
    'prompt_nu_fission': (2, ('MeshBornFilter', 'MeshFilter'), 'prompt-nu-fission'),
    'delayed_nu_fission': (3, ('MeshBornFilter', 'MeshFilter', 'DelayedGroupFilter'),
                           'delayed-nu-fission'),
    'absorption': (4, ('MeshBornFilter', 'MeshFilter'), 'absorption'),
    'inverse_velocity': (5, ('MeshFilter',), 'inverse-velocity'),
}
FLAT_INDEX = 'd = ix + nx*(iy + ny*iz), 0-based (OpenMC RegularMesh bin order, x fastest)'
RUN_INPUTS = P.RUN_INPUTS
RUN_INFO, RUN_LOG = 'tfm_a_run_info.json', 'openmc_run.log'
NPZ, H5, MANIFEST = 'tfm_a_matrices.npz', 'tfm_a_matrices.h5', 'manifest.json'
OPENMC_CLONE = P.OPENMC_CLONE
BINDING_NOTE = ('only --run-info (a tfm_a run record) ties a binary to a run; --openmc-binary '
                'is asserted at export by the caller and checked only by the release triple '
                '(every develop build of a release shares it) and the mtime heuristic')
MTIME_HEURISTIC = ('refused when the executable or its libopenmc has an mtime later than the '
                   'statepoint date_and_time: a file modified after the statepoint was written '
                   'cannot be the build that wrote it. date_and_time is OpenMC\'s local '
                   'wall-clock write time (whole seconds); mtimes are naive local time on the '
                   'exporting host, truncated to whole seconds')
MTIME_LIMITS = ('one-sided: an earlier mtime does not prove that this binary wrote the '
                'statepoint (another build, a rebuild before the run, or a preserved or reset '
                'mtime pass); a copy or reinstall that resets the mtime of an identical build '
                'is refused; assumes the run and export hosts share local time zone and clock '
                '(another zone or clock skew shifts the comparison); naive local time is not '
                'monotonic across a fall-back DST transition: when the build and the statepoint '
                'write both fall in the repeated hour, a build up to an hour after the run can '
                'pass and one up to an hour before it can be refused (a DST change between the '
                'run and the export has no effect); libopenmc is the one ldd resolves at export '
                'time')


# Shared provenance / append-only I/O helpers (one definition for TFM-A and
# TFM-B, tools/tfm_provenance.py); re-exported under the historical names.
_sha256 = P.sha256
_now = P.now
_mtime_local = P.mtime_local
_git = P.git
_refuse_existing = P.refuse_existing
deck_sha256 = P.deck_sha256
python_package = P.python_package
binary_provenance = P.binary_provenance
_libopenmc = P.libopenmc
cross_section_library = P.cross_section_library
_max_abs_diff = P.max_abs_diff


def _write_atomic(path: Path, text: str) -> None:
    P.write_atomic(path, text, suffix='.tmp')


# ------------------------------------------------------------------ provenance

def openmc_clone_context(clone=None) -> dict:
    """HEAD, branch and tracked-file dirtiness of the OpenMC clone (read-only
    git queries; default OPENMC_CLONE). Context only: it does not identify the
    build that produced a statepoint."""
    return P.openmc_clone_context(clone or OPENMC_CLONE)


def exporter_identity() -> dict:
    """This exporter: path and sha256 of this file (__file__ at call time), and
    the HEAD and tracked-file dirtiness of the git repository holding it."""
    return P.exporter_identity(__file__)


def binary_mtime_check(binary: dict, date_and_time) -> dict:
    """Compare the mtimes of the executable and its libopenmc (from a
    binary_provenance record) with the statepoint date_and_time, both as
    naive local time at whole-second resolution. Returns the record;
    'passed' is False when either file is newer than the statepoint, so it
    cannot be the build that wrote it. See the module docstring for the
    limits of this one-sided heuristic."""
    try:
        written = datetime.fromisoformat(str(date_and_time))
    except ValueError as exc:
        raise ValueError(f'statepoint date_and_time {date_and_time!r} is not a timestamp') from exc
    if written.tzinfo is not None:
        written = written.astimezone().replace(tzinfo=None)
    files = {'executable': binary}
    if binary.get('libopenmc'):
        files['libopenmc'] = binary['libopenmc']
    mtimes = {k: rec.get('mtime_local') or _mtime_local(rec.get('resolved', rec['path']))
              for k, rec in files.items()}
    newer = [k for k, t in mtimes.items()
             if datetime.fromisoformat(t).replace(microsecond=0) > written]
    return {'statepoint_date_and_time': written.isoformat(sep=' '),
            'clock': ('naive local time of the exporting host (UTC offset '
                      f'{written.astimezone().strftime("%z")} at the statepoint date)'),
            'mtimes_local': mtimes, 'newer_than_statepoint': newer, 'passed': not newer,
            'heuristic': MTIME_HEURISTIC, 'limits': MTIME_LIMITS}


def run_inputs(run_dir: Path) -> dict:
    """sha256 of the OpenMC input files in run_dir (all required)."""
    missing = [n for n in RUN_INPUTS if not (run_dir / n).is_file()]
    if missing:
        raise ValueError(f'OpenMC inputs missing in {run_dir}: {", ".join(missing)}')
    return {n: _sha256(run_dir / n) for n in RUN_INPUTS}


def _inputs_match_generation(inputs: dict, spec: dict, spec_path: Path) -> dict:
    """Per run input: byte-identical to its generate-time source (the deck
    file, or the tallies.xml next to the mesh spec)? None if that is missing."""
    deck = Path(spec['deck_dir']) if spec.get('deck_dir') else None
    src = {n: deck / n if deck else None for n in RUN_INPUTS[:3]}
    src['tallies.xml'] = spec_path.parent / 'tallies.xml'
    return {n: _sha256(p) == inputs[n] if p is not None and p.is_file() else None
            for n, p in src.items()}


# --------------------------------------------------------------- statepoint

def statepoint_metadata(sp) -> dict:
    """Run metadata read from the statepoint itself; raises ValueError when an
    item is missing (TFM-A needs an eigenvalue statepoint)."""
    try:
        meta = {k: int(getattr(sp, k)) for k in
                ('seed', 'n_particles', 'n_batches', 'n_inactive', 'n_realizations')}
        meta['date_and_time'] = str(sp.date_and_time)
        meta['openmc_version'] = [int(x) for x in sp.version]
        meta['file_version'] = [int(x) for x in sp._f.attrs['version']]
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f'statepoint run metadata unavailable ({exc}); TFM-A needs an '
                         'eigenvalue statepoint') from exc
    return meta


def _mesh_matches(mesh, dims, ll, ur) -> bool:
    return (type(mesh).__name__ == 'RegularMesh'
            and [int(x) for x in mesh.dimension] == list(dims)
            and np.allclose(mesh.lower_left, ll, rtol=1e-12, atol=0)
            and np.allclose(mesh.upper_right, ur, rtol=1e-12, atol=0))


def _read_tallies(sp, spec: dict, dims, ll, ur) -> dict:
    """Raw OpenMC (mean, std_dev) per score, flat in filter-bin order (first
    filter slowest), after checking each tally's filters, bins, mesh and score
    against the TFM-A layout and the mesh spec."""
    n = int(np.prod(dims))
    raw = {}
    for name, (_, kinds, score) in TALLIES.items():
        tid = int(spec['scores'][name]['tally_id'])
        what = f'tally {tid} ({name})'
        tally = sp.get_tally(id=tid)
        got = tuple(type(f).__name__ for f in tally.filters)
        if got != kinds or [str(s) for s in tally.scores] != [score]:
            raise ValueError(f'{what}: filters {got}, scores {list(tally.scores)}; '
                             f'expected {kinds}, [{score!r}]')
        for f in tally.filters:
            if type(f).__name__ == 'DelayedGroupFilter':
                if f.num_bins != DELAYED_FAMILIES or \
                        [int(b) for b in f.bins] != list(range(1, DELAYED_FAMILIES + 1)):
                    raise ValueError(f'{what}: delayed-group bins {list(f.bins)}, '
                                     f'expected 1..{DELAYED_FAMILIES}')
            elif f.num_bins != n:
                raise ValueError(f'{what}: {type(f).__name__} has {f.num_bins} bins, the mesh '
                                 f'spec {list(dims)} has {n}')
            elif not _mesh_matches(f.mesh, dims, ll, ur):
                raise ValueError(f'{what}: {type(f).__name__} mesh differs from the mesh spec '
                                 f'(regular {list(dims)}, {ll} to {ur})')
        mean = np.asarray(tally.mean, dtype=float).ravel()
        std = np.asarray(tally.std_dev, dtype=float).ravel()
        size = int(np.prod([f.num_bins for f in tally.filters]))
        if mean.size != size or std.size != size:
            raise ValueError(f'{what}: {mean.size} values for {size} filter bins')
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise ValueError(f'{what}: non-finite values')
        raw[name] = (mean, std)
    return raw


def _arrays(raw: dict, dims) -> dict:
    """OpenMC flat order (first filter slowest) -> exported arrays: (dest, born),
    (dest, born, family), and the flat (dest,) inverse velocity plus its
    [ix, iy, iz] view."""
    n = int(np.prod(dims))
    out = {}
    for name, (mean, std) in raw.items():
        nf = len(TALLIES[name][1])
        for stat, v in (('mean', mean), ('std_dev', std)):
            key = f'{name}_{stat}'
            if nf == 2:
                out[key] = v.reshape(n, n).T.copy()
            elif nf == 3:
                out[key] = v.reshape(n, n, DELAYED_FAMILIES).transpose(1, 0, 2).copy()
            else:
                out[key] = v.copy()
                out[key + '_xyz'] = v.reshape(dims, order='F').copy()
    return out


def statepoint_mapping_check(arrays: dict, raw: dict, dims) -> dict:
    """Max |raw - rebuilt| per exported key: the flat OpenMC tally ordering is
    rebuilt from the exported arrays with explicit index formulas of the
    documented convention (bin b*n + d for [MeshBorn, Mesh], (b*n + d)*6 + f
    with DelayedGroup, d = ix + nx*(iy + ny*iz)), independently of the
    reshapes that built them. Exactly 0 for a correct export."""
    nx, ny, nz = dims
    n, nf = nx * ny * nz, DELAYED_FAMILIES
    d, b = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')  # [dest, born]
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    index = {2: {'': b * n + d},
             3: {'': (b[..., None] * n + d[..., None]) * nf + np.arange(nf)},
             1: {'': np.arange(n), '_xyz': ix + nx * (iy + ny * iz)}}
    diffs = {}
    for name, (mean, std) in raw.items():
        for stat, flat in (('mean', mean), ('std_dev', std)):
            for suffix, idx in index[len(TALLIES[name][1])].items():
                key = f'{name}_{stat}{suffix}'
                if np.shape(arrays[key]) != idx.shape:
                    raise ValueError(f'{key}: shape {np.shape(arrays[key])}, expected {idx.shape}')
                rebuilt = np.full(flat.shape, np.nan)
                rebuilt[idx] = arrays[key]
                diffs[key] = float(np.max(np.abs(rebuilt - flat)))
    return diffs


# ------------------------------------------------------------ generate / run

def build_tallies(nx, ny, nz, bounds=MESH_DEFAULT_BOUNDS):
    """TFM-A mesh (id 1), filters (1 MeshBorn, 2 Mesh, 3 DelayedGroup) and
    tallies (ids 1-5) with explicit IDs at construction. Resets OpenMC's ID
    registry first, so no IDWarning is raised, also on repeated calls."""
    import openmc
    openmc.reset_auto_ids()
    mesh = openmc.RegularMesh(mesh_id=1, name='tfm_mesh')
    mesh.dimension = (nx, ny, nz)
    mesh.lower_left = bounds[0]
    mesh.upper_right = bounds[1]
    filters = {'MeshBornFilter': openmc.MeshBornFilter(mesh, filter_id=1),
               'MeshFilter': openmc.MeshFilter(mesh, filter_id=2),
               'DelayedGroupFilter': openmc.DelayedGroupFilter(
                   list(range(1, DELAYED_FAMILIES + 1)), filter_id=3)}
    tallies = openmc.Tallies()
    for name, (tid, kinds, score) in TALLIES.items():
        tallies.append(openmc.Tally(tally_id=tid, name=name, scores=[score],
                                    filters=[filters[k] for k in kinds]))
    return mesh, tallies


DECK_INPUTS = ('geometry.xml', 'materials.xml', 'settings.xml')


def generate(deck_dir, out_dir, nx, ny, nz, bounds=MESH_DEFAULT_BOUNDS):
    """Write tallies.xml, then tfm_a_mesh.json (atomically, last); existing
    outputs are refused. The deck is only read; a deck directory without
    geometry.xml, materials.xml and settings.xml is refused."""
    out_dir = Path(out_dir)
    missing = [n for n in DECK_INPUTS if not (Path(deck_dir) / n).is_file()]
    if missing:
        raise ValueError(f'deck directory {deck_dir} lacks {", ".join(missing)}')
    _refuse_existing(out_dir, ('tallies.xml', 'tfm_a_mesh.json'))
    spec = {
        'mesh': {'type': 'regular', 'dims': [nx, ny, nz],
                 'lower_left': list(bounds[0]), 'upper_right': list(bounds[1])},
        'scores': {name: {'tally_id': tid, 'filters': list(kinds)}
                   for name, (tid, kinds, _) in TALLIES.items()},
        'delayed_families': DELAYED_FAMILIES,
        'deck_dir': str(Path(deck_dir).resolve()),
        'deck_sha256': deck_sha256(Path(deck_dir))}
    _, tallies = build_tallies(nx, ny, nz, bounds)
    out_dir.mkdir(parents=True, exist_ok=True)
    tallies.export_to_xml(str(out_dir / 'tallies.xml'))
    _write_atomic(out_dir / 'tfm_a_mesh.json', json.dumps(spec, indent=2) + '\n')
    return out_dir / 'tallies.xml'


def run(run_dir, openmc_binary, cross_sections=None) -> Path:
    """Run `openmc_binary` in run_dir (geometry/materials/settings/tallies.xml
    prepared by the caller) with OPENMC_CROSS_SECTIONS set to the library, and
    write tfm_a_run_info.json last. A directory holding run outputs is
    refused; a failed run is recorded and raises RuntimeError."""
    run_dir = Path(run_dir).resolve()
    binary = binary_provenance(openmc_binary)
    inputs = run_inputs(run_dir)
    xs = cross_section_library(cross_sections, run_dir)
    old = sorted(p.name for p in run_dir.iterdir() if p.name.startswith('statepoint.')
                 or p.name in (RUN_INFO, RUN_LOG, 'summary.h5', 'tallies.out'))
    if old:
        raise FileExistsError(f'{run_dir} already holds run outputs ({", ".join(old)}); '
                              'outputs are append-only, use a fresh run directory')
    started = _now()
    with open(run_dir / RUN_LOG, 'w') as log:
        rc = subprocess.run([binary['path']], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, OPENMC_CROSS_SECTIONS=xs['path'])).returncode
    info = {'tool': 'tfm_a run', 'run_dir': str(run_dir), 'command': [binary['path']],
            'returncode': rc, 'started': started, 'finished': _now(),
            'host': platform.node(), 'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'openmc_binary': binary, 'cross_sections': xs, 'inputs_sha256': inputs,
            'statepoints_sha256': {p.name: _sha256(p)
                                   for p in sorted(run_dir.glob('statepoint.*.h5'))},
            'openmc_clone_at_run': openmc_clone_context()}
    _write_atomic(run_dir / RUN_INFO, json.dumps(info, indent=2, sort_keys=True) + '\n')
    if rc != 0 or not info['statepoints_sha256']:
        raise RuntimeError(f'OpenMC exited with {rc} and {len(info["statepoints_sha256"])} '
                           f'statepoint(s); see {run_dir / RUN_LOG}')
    return run_dir / RUN_INFO


# -------------------------------------------------------------------- export

def export(statepoint_path, mesh_spec_path, out_dir, openmc_binary=None, run_info=None,
           cross_sections=None, statepoint=None, write_h5=True):
    """Export a TFM-A statepoint into out_dir; returns the manifest path.

    Exactly one of openmc_binary (the executable that wrote the statepoint)
    or run_info (tfm_a_run_info.json from `run`) is required; its OpenMC
    version must equal the statepoint's. With openmc_binary, neither the
    executable nor its libopenmc may have an mtime later than the statepoint
    date_and_time (binary_mtime_check). cross_sections: library index
    (default $OPENMC_CROSS_SECTIONS; not with run_info). The statepoint file
    and the run inputs next to it must exist (they are hashed).

    Without openmc/h5py (testing): pass write_h5=False and statepoint, a
    StatePoint-like object used instead of opening the file, with attributes
    seed, n_particles, n_batches, n_inactive, n_realizations, date_and_time,
    version (3 ints), _f.attrs['version'] (file format) and get_tally(id=...)
    returning tallies with filters, scores, mean and std_dev (OpenMC flat
    order, first filter slowest). Filters are classes named MeshBornFilter /
    MeshFilter (num_bins; mesh: a class named RegularMesh with dimension,
    lower_left, upper_right) or DelayedGroupFilter (num_bins, bins)."""
    sp_path, out_dir, spec_path = Path(statepoint_path), Path(out_dir), Path(mesh_spec_path)
    if (openmc_binary is None) == (run_info is None):
        raise ValueError('pass exactly one of --openmc-binary or --run-info: the binary that '
                         'produced the statepoint is never assumed')
    if run_info is not None and cross_sections is not None:
        raise ValueError('--cross-sections conflicts with --run-info, which records the '
                         'library of the run')
    _refuse_existing(out_dir, (NPZ, H5, MANIFEST))
    spec = json.loads(spec_path.read_text())
    dims = tuple(int(x) for x in spec['mesh']['dims'])
    ll = [float(x) for x in spec['mesh']['lower_left']]
    ur = [float(x) for x in spec['mesh']['upper_right']]
    sp_sha, run_dir = _sha256(sp_path), sp_path.parent
    inputs = run_inputs(run_dir)
    # provenance before importing openmc, whose config rewrites $OPENMC_CROSS_SECTIONS
    if run_info is None:
        run_record = None
        xs = dict(cross_section_library(cross_sections, run_dir), source=(
            'asserted at export (--cross-sections or $OPENMC_CROSS_SECTIONS); the '
            'statepoint does not record the library'))
        binary = dict(binary_provenance(openmc_binary), source=(
            'export-time probe of --openmc-binary, asserted by the caller to be the '
            'executable that wrote the statepoint'), binding='asserted at export',
            binding_note=BINDING_NOTE)
    else:
        info = json.loads(Path(run_info).read_text())
        if info.get('tool') != 'tfm_a run' or info.get('returncode') != 0:
            raise ValueError(f'{run_info} is not the record of a successful tfm_a run')
        if sp_sha not in info['statepoints_sha256'].values():
            raise ValueError(f'{sp_path} is not a statepoint recorded in {run_info}')
        if info['inputs_sha256'] != inputs:
            raise ValueError(f'the inputs next to {sp_path} differ from those in {run_info}')
        run_record = {'path': str(Path(run_info).resolve()), 'sha256': _sha256(run_info)}
        binary = dict(info['openmc_binary'], source='recorded at run time by tfm_a run',
                      binding='recorded at run time', binding_note=BINDING_NOTE)
        xs = dict(info['cross_sections'],
                  source='run time: OPENMC_CROSS_SECTIONS set by tfm_a run')
    if write_h5:
        import h5py
    if statepoint is None:
        import openmc
        with openmc.StatePoint(str(sp_path), autolink=False) as sp:
            meta, raw = statepoint_metadata(sp), _read_tallies(sp, spec, dims, ll, ur)
    else:
        meta, raw = statepoint_metadata(statepoint), _read_tallies(statepoint, spec, dims, ll, ur)
    if binary['version'] != meta['openmc_version']:
        raise ValueError(f'{binary["path"]} is OpenMC {binary["version"]} but the statepoint '
                         f'was written by OpenMC {meta["openmc_version"]}; pass the binary '
                         'that produced it')
    if run_info is None:
        check = binary_mtime_check(binary, meta['date_and_time'])
        if not check['passed']:
            late = ', '.join(f'{k} mtime {check["mtimes_local"][k]}'
                             for k in check['newer_than_statepoint'])
            raise ValueError(
                f'{binary["path"]}: {late} is later than the statepoint date_and_time '
                f'{check["statepoint_date_and_time"]} (both local time), so it cannot be the '
                'build that wrote the statepoint; pass that binary, or regenerate with '
                '`tfm_a run` and export with --run-info')
        binary['mtime_check'] = check

    arrays = _arrays(raw, dims)
    nu_total = raw['nu_fission'][0].sum()
    if not nu_total > 0:
        raise ValueError('total nu-fission is not positive')
    gen_time = float(raw['inverse_velocity'][0].sum() / nu_total)
    arrays['generation_time_unweighted_s'] = np.array(gen_time)
    arrays['mesh_dims'] = np.array(dims, dtype=int)

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz, tmp_h5 = out_dir / 'tfm_a_matrices.partial.npz', out_dir / 'tfm_a_matrices.partial.h5'
    try:
        np.savez(tmp_npz, **arrays)
        with np.load(tmp_npz) as z:
            reread = {k: z[k] for k in z.files}
        round_trip = {'npz_max_abs_diff': _max_abs_diff(reread, arrays)}
        digests = {NPZ: _sha256(tmp_npz)}
        if write_h5:
            with h5py.File(tmp_h5, 'w') as hf:
                for k, v in arrays.items():
                    hf.create_dataset(k, data=v)
            with h5py.File(tmp_h5, 'r') as hf:
                round_trip['h5_max_abs_diff'] = _max_abs_diff({k: hf[k][()] for k in hf}, arrays)
            digests[H5] = _sha256(tmp_h5)
        mapping = statepoint_mapping_check(reread, raw, dims)
        if any(v != 0 for v in [*round_trip.values(), *mapping.values()]):
            raise ValueError(f'export checks failed: round trip {round_trip}, statepoint '
                             f'mapping {mapping}')
        manifest = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION,
            'phase': 'TFM-A',
            'generation_date': _now(),
            'exporter': exporter_identity(),
            'statepoint': str(sp_path.resolve()),
            'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta,
            'run_inputs_sha256': inputs,
            'run_inputs_match_generation': _inputs_match_generation(inputs, spec, spec_path),
            'run_info': run_record,
            'openmc_run_binary': binary,
            'cross_sections': xs,
            'openmc_python_package': python_package(),
            'openmc_clone_at_export': dict(openmc_clone_context(), scope=(
                'export-time context only; not the build that produced the statepoint')),
            'deck_sha256': spec.get('deck_sha256'),
            'deck_dir': spec.get('deck_dir'),
            'mesh_spec': {'path': str(spec_path.resolve()), 'sha256': _sha256(spec_path)},
            'mesh_binning': {'type': 'regular', 'dims': list(dims), 'lower_left': ll,
                             'upper_right': ur, 'checked_against_statepoint': True},
            'group_structure': {'energy': 'single', 'delayed_families': DELAYED_FAMILIES},
            'normalization_basis': (
                'per total source neutron (OpenMC active-batch tally means): M[d, b] is '
                'joint over birth bin b and destination bin d, not per neutron born in b; '
                'not per watt'),
            'orientation': {
                'flat_mesh_bin_index': FLAT_INDEX,
                'openmc_tally_order': (
                    'first filter slowest: flat bin b*n + d for [MeshBorn, Mesh], '
                    '(b*n + d)*6 + f for [MeshBorn, Mesh, DelayedGroup], d for [Mesh]; '
                    'n = nx*ny*nz'),
                'fission_matrix': 'rows=destination bin, cols=birth bin',
                'absorption_matrix': 'rows=destination bin, cols=birth bin',
                'delayed_nu_fission': '(destination, birth, family 1..6 -> axis 0..5)',
                'inverse_velocity': "(destination,) flat vector on the matrices' destination axis",
                'inverse_velocity_xyz': ("[ix, iy, iz] = inverse_velocity.reshape((nx, ny, nz), "
                                         "order='F')")},
            'time_approximation': {
                'name': 'unweighted generation time from inverse-velocity and nu-fission moments',
                'generation_time_unweighted_s': gen_time,
                'definition': ('sum of the inverse-velocity tally over the mesh / sum of the '
                               'nu-fission tally over born x dest mesh bins (both per source '
                               'neutron): the non-adjoint-weighted ell/k restricted to the mesh'),
                'is_lambda_eff': False,
                'note': ('not Lambda_eff (adjoint-weighted) and not a bound on it; do not use it '
                         'as Lambda in point kinetics. The quantitative comparison with IFP '
                         'Lambda_eff is TFM-B P2 (TASK-20261001-02).')},
            'statepoint_mapping_check': {
                'max_abs_diff': mapping,
                'method': ('flat OpenMC tally order rebuilt from the re-read npz arrays by the '
                           'documented index formulas and compared with the raw statepoint '
                           'tally means')},
            'round_trip': dict(round_trip, scope='serialization only: re-read files vs the '
                                                 'in-memory arrays'),
            'artifacts_sha256': digests,
        }
        text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n'
        tmp_npz.replace(out_dir / NPZ)
        if write_h5:
            tmp_h5.replace(out_dir / H5)
        _write_atomic(out_dir / MANIFEST, text)  # completion marker, written last
    finally:
        tmp_npz.unlink(missing_ok=True)
        tmp_h5.unlink(missing_ok=True)
    return out_dir / MANIFEST


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='tfm_a', description='TFM-A stock-tally generation, '
                                'OpenMC run with provenance, and statepoint -> matrix export. '
                                'Outputs are append-only; any failure exits with code 2.')
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate', help='write tallies.xml + tfm_a_mesh.json (no deck edits)')
    g.add_argument('--deck-dir', required=True)
    g.add_argument('--out-dir', required=True)
    g.add_argument('--nx', type=int, default=MESH_DEFAULT_DIMS[0])
    g.add_argument('--ny', type=int, default=MESH_DEFAULT_DIMS[1])
    g.add_argument('--nz', type=int, default=MESH_DEFAULT_DIMS[2])
    r = sub.add_parser('run', help=f'run OpenMC in a prepared directory and write {RUN_INFO}')
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (no default)')
    r.add_argument('--run-dir', required=True,
                   help='directory with geometry.xml, materials.xml, settings.xml, tallies.xml')
    r.add_argument('--cross-sections', help='cross_sections.xml given to OpenMC as '
                   'OPENMC_CROSS_SECTIONS (default: $OPENMC_CROSS_SECTIONS)')
    e = sub.add_parser('export', help='statepoint -> matrices (npz + h5) + manifest.json')
    e.add_argument('--statepoint', required=True,
                   help='statepoint.*.h5, next to the run inputs (geometry/materials/'
                        'settings/tallies.xml)')
    e.add_argument('--mesh-spec', required=True, help='tfm_a_mesh.json written by generate')
    e.add_argument('--out-dir', required=True)
    src = e.add_mutually_exclusive_group(required=True)
    src.add_argument('--openmc-binary', help='the OpenMC executable that wrote the statepoint '
                     '(asserted at export; refused if it or its libopenmc has an mtime later '
                     'than the statepoint date_and_time, both local time)')
    src.add_argument('--run-info', help=f'{RUN_INFO} written by `tfm_a run` (the only option '
                     'that ties the binary to the run)')
    e.add_argument('--cross-sections', help='cross_sections.xml the run used (default: '
                   '$OPENMC_CROSS_SECTIONS; not with --run-info)')
    e.add_argument('--no-h5', action='store_true', help='skip the HDF5 copy (npz only)')
    args = p.parse_args(argv)
    try:
        if args.cmd == 'generate':
            out = generate(Path(args.deck_dir), Path(args.out_dir), args.nx, args.ny, args.nz)
        elif args.cmd == 'run':
            out = run(Path(args.run_dir), args.openmc_binary, args.cross_sections)
        else:
            out = export(Path(args.statepoint), Path(args.mesh_spec), Path(args.out_dir),
                         openmc_binary=args.openmc_binary, run_info=args.run_info,
                         cross_sections=args.cross_sections, write_h5=not args.no_h5)
    except Exception as exc:  # any invalid execution exits 2 (argparse errors do too)
        print(f'tfm_a failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
