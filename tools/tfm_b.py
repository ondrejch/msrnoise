"""TFM-B P2: lifetime-moment fission matrices on the TRIGA deck -- run
generation, OpenMC run with provenance, statepoint export, analysis and gates,
the fixed-source time-dependent check and the point-kinetics transient check.

Subcommands:
  generate      eigenvalue run directory: deck geometry/materials copied
                unchanged, settings = deck + <ifp_n_generation> + <seed>,
                tallies.xml (exchange mesh 8x8x4 + gate meshes R1/R2) and
                tfm_b_spec.json (meshes, tally ids, filter order, semantics)
  run           run an OpenMC executable in a prepared directory (cwd), stdout
                and stderr -> run_stdout.log, record -> run_info.json
  export        statepoint -> tfm_b_matrices.npz + .h5 + manifest.json
  analyze       export dirs (seed replicas) -> analysis.json, analysis.md,
                gates.json
  fixed-source-check generate|analyze
                fixed-source time-dependent check (t = 0 source from the
                eigenvalue source bank, create_fission_neutrons = False)
  pk-transient  TFM kinetics vs point kinetics: inhour roots and time domain
  self-test     one-bin identities of the kinetics/alpha code (no data)
  summarize     top-level manifest.json linking a run tree

Conventions (shared with tools/tfm_a.py and docs/TFM_NORMALIZATION_ORIENTATION.md):
  * mesh bins use OpenMC's flat RegularMesh index d = ix + nx*(iy + ny*iz)
    (x fastest, 0-based) on every mesh axis; flat vectors are aligned with the
    matrices' destination axis;
  * OpenMC tally bins are flat with the FIRST filter slowest; every array is
    built by an explicit reshape in filter order and checked by rebuilding
    the flat layout with explicit index formulas;
  * exported matrices are (moment, dest, born[, family]) with moment n = 0, 1,
    2 first (LifetimeMomentFilter bins tau^n; units of the base score x s^n);
  * tallies are per TOTAL source neutron, joint over birth bins:
    M[d, b] = s_b G[d, b]; the fission matrix is G = M diag(1/s) on the bins
    with s_b > 0, s = rowsum(M0)/sum(M0) (stationarity). The dominant
    eigenvalue of M is NOT k;
  * harmonic convention exp(+i omega t): a delay t multiplies by
    exp(-i omega t).

h5py and openmc are imported lazily inside the I/O functions: the numerics
(fission matrix, Perron pair, Lambda/beta/alpha, R statistics, gates, kernel
transforms, inhour roots, kinetics integrators) need only numpy and scipy.
Outputs are append-only (existing outputs are refused); manifests and result
JSON files are written last and atomically. Any failure exits with code 2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:   # tools/ (shared helpers)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import tfm_provenance as P  # noqa: E402

ARTIFACT_SCHEMA_VERSION = 1
PHASE = 'TFM-B P2'
TASK = 'TASK-20261001-02'
DELAYED_FAMILIES = 6
MOMENT_ORDER = 2
N_MOMENTS = MOMENT_ORDER + 1
IFP_N_GENERATION = 10
BUDGET_DEFAULT = {'particles': 10000, 'batches': 150, 'inactive': 50}
BASE_SHA = '3cded0fbe0d6a066c17e74dd818bd19dbbcb10c3'   # clean upstream develop base
OPENMC_CLONE = P.OPENMC_CLONE
# Mirrors src/msrnoise/tfm/readers.py FS_CONVENTION_BINNED (the function binned_transfer_function).
FS_CONVENTION = ('exp(+i omega t); F(omega) = sum_j A_j (exp(-i omega t_j) - exp(-i omega t_{j+1})) / '
                 '(i omega (t_{j+1} - t_j)) / sum_j A_j; midpoint limit exp(-i omega (t_j + t_{j+1}) / 2) '
                 'for |omega (t_{j+1} - t_j)| <= 1e-8')
FLAT_INDEX = 'd = ix + nx*(iy + ny*iz), 0-based (OpenMC RegularMesh bin order, x fastest)'
DECK_SHA_DEFINITION = ('sha256 over every file below the deck dir in sorted relative-path '
                       'order, each adding relpath + NUL + bytes + NUL (tools/tfm_a.py)')
NORMALIZATION = ('per total source neutron (OpenMC active-batch tally means), joint over '
                 'birth bins: M[d, b] = s_b G[d, b]; fission matrix G = M diag(1/s) on bins '
                 'with s_b > 0, s = rowsum(M0_total)/sum(M0_total)')
RUN_INPUTS = P.RUN_INPUTS
SPEC, RUN_INFO, RUN_LOG = 'tfm_b_spec.json', 'run_info.json', 'run_stdout.log'
NPZ, H5, MANIFEST = 'tfm_b_matrices.npz', 'tfm_b_matrices.h5', 'manifest.json'
BYTES_PER_RESULT = 3 * 8   # OpenMC: 3 doubles (value, sum, sum_sq) per (filter bin, score)

# Meshes: key -> (mesh id, role, dims, lower_left, upper_right)
MESHES = {
    'A': (1, 'exchange (TFM-A mesh, decision 5)', (8, 8, 4),
          (-90.0, -90.0, -40.0), (90.0, 90.0, 40.0)),
    'R1': (2, 'gate mesh R1 (addendum D.1): fission-source extent with margin', (10, 10, 10),
           (-26.0, -26.0, -40.0), (26.0, 26.0, 20.0)),
    'R2': (3, 'gate refinement R2 (addendum D.1): same region, refined', (14, 14, 14),
           (-26.0, -26.0, -40.0), (26.0, 26.0, 20.0)),
}
# filter ids: MeshBorn/Mesh per mesh, shared DelayedGroup(1..6) and LifetimeMoment(2)
MESH_FILTER_IDS = {'A': (1, 2), 'R1': (11, 12), 'R2': (21, 22)}
DG_FILTER_ID, LM_FILTER_ID, TIME_A_FILTER_ID, TIME_B_FILTER_ID = 3, 4, 5, 6

# Eigenvalue tallies: name -> (tally id, mesh key or None, filters (OpenMC order,
# first slowest), scores, estimator written to XML (None = OpenMC's choice),
# estimator expected in the statepoint)
EIGEN_TALLIES = {
    'nu_mom': (1, 'A', ('MeshBorn', 'Mesh', 'LifetimeMoment'),
               ('nu-fission', 'prompt-nu-fission'), None, 'collision'),
    'del_mom': (2, 'A', ('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                ('delayed-nu-fission',), None, 'collision'),
    'nu_tl': (3, 'A', ('MeshBorn', 'Mesh'), ('nu-fission',), 'tracklength', 'tracklength'),
    'abs': (4, 'A', ('MeshBorn', 'Mesh'), ('absorption',), 'tracklength', 'tracklength'),
    'inv': (5, 'A', ('Mesh',), ('inverse-velocity',), 'tracklength', 'tracklength'),
    'ifp': (6, None, (), ('ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator'),
            None, 'collision'),
    'ifp_dg': (7, None, ('DelayedGroup',), ('ifp-beta-numerator',), None, 'collision'),
    'decay': (8, None, ('DelayedGroup',), ('delayed-nu-fission', 'decay-rate'),
              'tracklength', 'tracklength'),
    'r1_mom': (11, 'R1', ('MeshBorn', 'Mesh', 'LifetimeMoment'),
               ('nu-fission', 'prompt-nu-fission'), None, 'collision'),
    'r1_del': (12, 'R1', ('MeshBorn', 'Mesh', 'DelayedGroup'), ('delayed-nu-fission',),
               'collision', 'collision'),
    'r2_nu': (21, 'R2', ('MeshBorn', 'Mesh'), ('nu-fission',), 'collision', 'collision'),
    'r2_rowmom': (22, 'R2', ('Mesh', 'LifetimeMoment'), ('nu-fission',), None, 'collision'),
}
TALLY_MESH_SETS = {'A': ('nu_mom', 'del_mom', 'nu_tl', 'abs', 'inv'),
                   'global': ('ifp', 'ifp_dg', 'decay'),
                   'R1': ('r1_mom', 'r1_del'), 'R2': ('r2_nu', 'r2_rowmom')}
SCORE_SEMANTICS = {
    'nu-fission': 'total (prompt + delayed) fission neutron production [neutrons per source '
                  'neutron]',
    'prompt-nu-fission': 'prompt fission neutron production [neutrons per source neutron]',
    'delayed-nu-fission': 'delayed neutron precursor production (per family with '
                          'DelayedGroupFilter) at the fission event [per source neutron]',
    'absorption': 'absorption rate [per source neutron]',
    'inverse-velocity': 'flux-weighted 1/v (track-length estimator) [s per source neutron]',
    'decay-rate': 'sum_i lambda_i x delayed-nu-fission_i (OpenMC tally_scoring.cpp '
                  'SCORE_DECAY_RATE: fission x nu_d,i x decay_rate_i x flux, per family with '
                  'DelayedGroupFilter) [1/s per source neutron]',
    'ifp-time-numerator': 'IFP: lifetime of the ancestor N generations back x weight at '
                          'fission events [s]',
    'ifp-beta-numerator': 'IFP: weight at fission events whose ancestor N generations back '
                          'was a delayed neutron (per family with DelayedGroupFilter)',
    'ifp-denominator': 'IFP: weight at fission events with a full ancestor chain',
    'LifetimeMoment': 'bin n = 0..2 weights the score by tau^n, tau = p.lifetime() [s] since '
                      'the particle was started from its source site (fission site in '
                      'eigenvalue mode; restarts for (n,xn) secondaries and split particles); '
                      'units: score x s^n; forces the collision estimator',
}


# ------------------------------------------------------------------ helpers

# Shared provenance / append-only I/O helpers (one definition for TFM-A and
# TFM-B, tools/tfm_provenance.py); re-exported under the historical names.
_sha256 = P.sha256
_now = P.now
_refuse_existing = P.refuse_existing
_write_atomic = P.write_atomic          # temporary sibling: <name>.partial
deck_sha256 = P.deck_sha256
python_package = P.python_package
cross_section_library = P.cross_section_library   # (path); no run_dir check here
_max_abs_diff = P.max_abs_diff


TOOL_SHA256 = None   # set below: sha256 of this file as imported (the code that ran)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (bytes, np.bytes_)):
        return bytes(o).decode(errors='replace')
    raise TypeError(f'not JSON serializable: {type(o).__name__}')


def _dumps(obj) -> str:
    return json.dumps(_finite(obj), indent=2, sort_keys=True, default=_json_default,
                      allow_nan=False) + '\n'


def _finite(obj):
    """Replace non-finite floats by None (JSON has no NaN/inf); recursive."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _finite(obj.tolist())
    if isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
        return None
    return obj


def _tool_record() -> dict:
    return {'path': str(Path(__file__).resolve()), 'sha256_at_import': TOOL_SHA256}


def openmc_clone_context(clone=None) -> dict:
    """Branch, HEAD, tracked-file dirtiness of the OpenMC clone (default
    OPENMC_CLONE) and whether the develop base BASE_SHA is an ancestor of HEAD
    (read-only git queries)."""
    return P.openmc_clone_context(clone or OPENMC_CLONE, base_sha=BASE_SHA)


def binary_provenance(binary) -> dict:
    """The shared OpenMC executable record (tfm_provenance.binary_provenance,
    identical to TFM-A's: version, version_string, mtime_local, libopenmc with
    mtime_local) plus the UTC mtimes ('mtime', executable and libopenmc) that
    TFM-B run records carried before and that neutrality_evidence compares."""
    rec = P.binary_provenance(binary)
    rec['mtime'] = P.mtime_utc(rec['resolved'])
    if rec['libopenmc']:
        rec['libopenmc']['mtime'] = P.mtime_utc(rec['libopenmc']['path'])
    return rec


def _mesh_spec(key, dims=None, ll=None, ur=None) -> dict:
    mid, role, d0, ll0, ur0 = MESHES[key]
    dims = tuple(int(x) for x in (dims or d0))
    ll = [float(x) for x in (ll or ll0)]
    ur = [float(x) for x in (ur or ur0)]
    over = (list(dims) != list(d0) or ll != list(ll0) or ur != list(ur0))
    if over:
        role = f'OVERRIDDEN (sensitivity run; default {list(d0)}): {role}'
    return {'key': key, 'id': mid, 'role': role, 'type': 'regular', 'dims': list(dims),
            'lower_left': ll, 'upper_right': ur, 'overridden': over,
            'n_bins': int(np.prod(dims)), 'flat_index': FLAT_INDEX}


# ------------------------------------------------------------- generate

def tally_layout(spec: dict) -> dict:
    """Per tally: filter bin counts in OpenMC order, number of results, bytes."""
    meshes = spec['meshes']
    out, total = {}, 0
    for name, t in spec['tallies'].items():
        counts = []
        for f in t['filters']:
            if f['type'] in ('MeshBorn', 'Mesh'):
                counts.append(meshes[f['mesh']]['n_bins'])
            elif f['type'] == 'DelayedGroup':
                counts.append(DELAYED_FAMILIES)
            elif f['type'] == 'LifetimeMoment':
                counts.append(N_MOMENTS)
            elif f['type'] == 'Time':
                counts.append(len(f['edges']) - 1)
            else:
                raise ValueError(f'unknown filter type {f["type"]}')
        n = int(np.prod(counts)) * len(t['scores']) if counts else len(t['scores'])
        out[name] = {'filter_bin_counts': counts, 'n_results': n,
                     'bytes': n * BYTES_PER_RESULT}
        total += n
    return {'per_tally': out, 'n_results': total, 'bytes': total * BYTES_PER_RESULT,
            'note': 'OpenMC holds 3 doubles (value, sum, sum_sq) per (filter bin, score); '
                    'the statepoint stores 2 (sum, sum_sq)'}


def eigen_spec(deck_dir, seed, budget, mesh_keys=('A', 'R1', 'R2'), mesh_overrides=None):
    """The eigenvalue run specification (meshes, tallies, settings additions)."""
    mesh_overrides = mesh_overrides or {}
    meshes = {k: _mesh_spec(k, **mesh_overrides.get(k, {})) for k in mesh_keys}
    names = [n for k in ('A', 'global', 'R1', 'R2') if k == 'global' or k in mesh_keys
             for n in TALLY_MESH_SETS[k]]
    if 'A' not in mesh_keys:
        raise ValueError('the exchange mesh A is required')
    tallies = {}
    for name in names:
        tid, mkey, kinds, scores, est, est_sp = EIGEN_TALLIES[name]
        filters = []
        for kind in kinds:
            if kind in ('MeshBorn', 'Mesh'):
                fid = MESH_FILTER_IDS[mkey][0 if kind == 'MeshBorn' else 1]
                filters.append({'type': kind, 'id': fid, 'mesh': mkey,
                                'n_bins': meshes[mkey]['n_bins']})
            elif kind == 'DelayedGroup':
                filters.append({'type': kind, 'id': DG_FILTER_ID,
                                'bins': list(range(1, DELAYED_FAMILIES + 1))})
            else:
                filters.append({'type': kind, 'id': LM_FILTER_ID, 'order': MOMENT_ORDER})
        tallies[name] = {'id': tid, 'filters': filters, 'scores': list(scores),
                         'estimator_xml': est, 'estimator_expected': est_sp}
    spec = {
        'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
        'kind': 'eigenvalue',
        'deck_dir': str(Path(deck_dir).resolve()), 'deck_sha256': deck_sha256(Path(deck_dir)),
        'deck_sha256_definition': DECK_SHA_DEFINITION,
        'settings_additions': {'ifp_n_generation': IFP_N_GENERATION, 'seed': int(seed),
                               **{k: int(v) for k, v in budget.items()},
                               'output/tallies': 'false (no ASCII tallies.out; output only)'},
        'meshes': meshes, 'tallies': tallies,
        'filter_order': 'OpenMC flat filter bins, first filter slowest; moment bins '
                        '(LifetimeMomentFilter) last where present',
        'score_semantics': SCORE_SEMANTICS,
        'units': {'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
                  'inverse-velocity': 's per source neutron', 'decay-rate': '1/s per source '
                  'neutron', 'mesh coordinates': 'cm'},
        'normalization_basis': NORMALIZATION,
        'orientation': '(moment, dest, born[, family]); flat mesh index ' + FLAT_INDEX,
    }
    spec['tally_memory'] = tally_layout(spec)
    return spec


def build_tallies(spec: dict):
    """OpenMC meshes, filters and tallies for a spec, with the explicit ids of
    the spec. Resets OpenMC's ID registries first (no IDWarning on repeated
    calls)."""
    import openmc
    openmc.reset_auto_ids()
    meshes = {}
    for key, m in spec['meshes'].items():
        mesh = openmc.RegularMesh(mesh_id=m['id'], name=f'tfm_b_{key}')
        mesh.dimension = tuple(m['dims'])
        mesh.lower_left = tuple(m['lower_left'])
        mesh.upper_right = tuple(m['upper_right'])
        meshes[key] = mesh
    made = {}

    def flt(f):
        if f['id'] in made:
            return made[f['id']]
        t = f['type']
        if t == 'MeshBorn':
            obj = openmc.MeshBornFilter(meshes[f['mesh']], filter_id=f['id'])
        elif t == 'Mesh':
            obj = openmc.MeshFilter(meshes[f['mesh']], filter_id=f['id'])
        elif t == 'DelayedGroup':
            obj = openmc.DelayedGroupFilter(list(f['bins']), filter_id=f['id'])
        elif t == 'LifetimeMoment':
            obj = openmc.LifetimeMomentFilter(int(f['order']), filter_id=f['id'])
        elif t == 'Time':
            obj = openmc.TimeFilter(np.asarray(f['edges'], dtype=float), filter_id=f['id'])
        else:
            raise ValueError(f'unknown filter type {t}')
        made[f['id']] = obj
        return obj
    tallies = openmc.Tallies()
    for name, t in spec['tallies'].items():
        tally = openmc.Tally(tally_id=t['id'], name=name)
        tally.filters = [flt(f) for f in t['filters']]
        tally.scores = list(t['scores'])
        if t['estimator_xml'] is not None:
            tally.estimator = t['estimator_xml']
        tallies.append(tally)
    return meshes, tallies


def _write_settings(src: Path, dst: Path, set_values: dict, remove=(), replace=None) -> None:
    """Copy src settings.xml to dst with elements set/added (text values),
    removed, or replaced by given XML elements; everything else is kept."""
    tree = ET.parse(src)
    root = tree.getroot()
    for tag in remove:
        for node in root.findall(tag):
            root.remove(node)
    for tag, element in (replace or {}).items():
        nodes = root.findall(tag)
        if not nodes:
            raise ValueError(f'{src}: no <{tag}> to replace')
        idx = list(root).index(nodes[0])
        for node in nodes:
            root.remove(node)
        root.insert(idx, element)
    for tag, val in set_values.items():
        node = root.find(tag)
        if node is None:
            node = ET.SubElement(root, tag)
        node.text = str(val)
    # no ASCII tallies.out (GB-sized for the R1/R2 matrices; output only, the
    # statepoint keeps every result)
    out = root.find('output')
    if out is None:
        out = ET.SubElement(root, 'output')
    node = out.find('tallies')
    if node is None:
        node = ET.SubElement(out, 'tallies')
    node.text = 'false'
    ET.indent(tree, space='  ')
    tree.write(dst, xml_declaration=True, encoding='UTF-8')


def generate(deck_dir, out_dir, seed, budget=None, mesh_keys=('A', 'R1', 'R2'),
             mesh_overrides=None) -> Path:
    """Write an eigenvalue run directory: geometry.xml/materials.xml copied
    unchanged, settings.xml = deck + ifp_n_generation + seed (+ budget),
    tallies.xml, and tfm_b_spec.json last. Existing outputs are refused."""
    deck_dir, out_dir = Path(deck_dir), Path(out_dir)
    budget = dict(BUDGET_DEFAULT, **(budget or {}))
    _refuse_existing(out_dir, (*RUN_INPUTS, SPEC))
    deck_settings = ET.parse(deck_dir / 'settings.xml').getroot()
    if (deck_settings.findtext('run_mode') or '').strip() != 'eigenvalue':
        raise ValueError(f'{deck_dir}/settings.xml is not an eigenvalue deck')
    for tag in ('ifp_n_generation', 'seed'):
        if deck_settings.find(tag) is not None:
            raise ValueError(f'deck settings already set <{tag}>; refusing to override')
    spec = eigen_spec(deck_dir, seed, budget, mesh_keys, mesh_overrides)
    _, tallies = build_tallies(spec)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck_dir / name, out_dir / name)
        if _sha256(deck_dir / name) != _sha256(out_dir / name):
            raise RuntimeError(f'copy of {name} differs from the deck')
    _write_settings(deck_dir / 'settings.xml', out_dir / 'settings.xml',
                    {'particles': budget['particles'], 'batches': budget['batches'],
                     'inactive': budget['inactive'], 'ifp_n_generation': IFP_N_GENERATION,
                     'seed': int(seed)})
    tallies.export_to_xml(str(out_dir / 'tallies.xml'))
    spec['inputs_sha256'] = {n: _sha256(out_dir / n) for n in RUN_INPUTS}
    spec['generated'] = _now()
    _write_atomic(out_dir / SPEC, _dumps(spec))
    return out_dir / SPEC


# ------------------------------------------------------------------ run

def run(run_dir, openmc_binary, cross_sections=None) -> Path:
    """Run `openmc_binary` with cwd = run_dir; stdout+stderr -> run_stdout.log;
    run_info.json (binary path/sha/version text, exit code, wall time, OMP
    threads, OPENMC_CROSS_SECTIONS, input and statepoint sha256) written last.
    A directory that already holds run outputs is refused."""
    run_dir = Path(run_dir).resolve()
    binary = binary_provenance(openmc_binary)
    missing = [n for n in RUN_INPUTS if not (run_dir / n).is_file()]
    if missing:
        raise ValueError(f'OpenMC inputs missing in {run_dir}: {", ".join(missing)}')
    inputs = {n: _sha256(run_dir / n) for n in RUN_INPUTS}
    extra_inputs = {p.name: _sha256(p) for p in sorted(run_dir.glob('source*.h5'))}
    xs = cross_section_library(cross_sections)
    old = sorted(p.name for p in run_dir.iterdir() if p.name.startswith('statepoint.')
                 or p.name in (RUN_INFO, RUN_LOG, 'summary.h5', 'tallies.out'))
    if old:
        raise FileExistsError(f'{run_dir} already holds run outputs ({", ".join(old)}); '
                              'outputs are append-only, use a fresh run directory')
    clone = openmc_clone_context()
    started, t0 = _now(), time.monotonic()
    env = dict(os.environ, OPENMC_CROSS_SECTIONS=xs['path'])
    with open(run_dir / RUN_LOG, 'w') as log:
        rc = subprocess.run([binary['path']], cwd=run_dir, stdout=log,
                            stderr=subprocess.STDOUT, env=env).returncode
    wall = time.monotonic() - t0
    info = {'tool': 'tfm_b run', 'run_dir': str(run_dir), 'command': [binary['path']],
            'cwd': str(run_dir), 'returncode': rc, 'started': started, 'finished': _now(),
            'wall_time_s': wall, 'host': platform.node(),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'OPENMC_CROSS_SECTIONS': xs['path'], 'cross_sections': xs,
            'openmc_binary': binary, 'inputs_sha256': inputs,
            'extra_inputs_sha256': extra_inputs,
            'statepoints_sha256': {p.name: _sha256(p)
                                   for p in sorted(run_dir.glob('statepoint.*.h5'))},
            'openmc_clone_at_run': clone}
    _write_atomic(run_dir / RUN_INFO, _dumps(info))
    if rc != 0 or not info['statepoints_sha256']:
        raise RuntimeError(f'OpenMC exited with {rc} and {len(info["statepoints_sha256"])} '
                           f'statepoint(s); see {run_dir / RUN_LOG}')
    return run_dir / RUN_INFO


# --------------------------------------------------------------- export
#
# Exported keys (prefix '' = exchange mesh A, 'r1_' = R1, 'r2_' = R2), all
# OpenMC active-batch means (_mean) and standard deviations of the mean (_std)
# per total source neutron:
#   nu_fission_mom, prompt_nu_fission_mom     [3, n, n]      (moment, dest, born)
#   delayed_nu_fission_mom                    [3, n, n, 6]   (moment, dest, born, family)
#   nu_fission_tl, absorption                 [n, n]         track-length (dest, born)
#   inverse_velocity                          [n]            flat dest vector [s]
#   r1_nu_fission_mom, r1_prompt_nu_fission_mom [3, n1, n1]
#   r1_delayed_nu_fission                     [n1, n1, 6]    collision, n = 0 only
#   r2_nu_fission                             [n2, n2]       collision
#   r2_nu_fission_rowmom                      [3, n2]        Mesh x LifetimeMoment (dest)
#   ifp_time_num, ifp_beta_num, ifp_denom     scalars
#   ifp_beta_num_by_family                    [6]
#   delayed_nu_fission_global, decay_rate     [6]            track-length, per family
# Derived (no _mean/_std): birth_fraction [n] = rowsum(M0_total)/sum(M0_total)
# (r1_, r2_ likewise), decay_constant_per_s [6] = decay_rate/delayed_nu_fission
# per family, k_combined_mean/std, mesh_dims / r1_mesh_dims / r2_mesh_dims,
# mesh_lower_left / mesh_upper_right (and r1_/r2_).

# per tally: exported key stem per score, and the axes of the C-order reshape
# of the flat filter bins (filter order, first slowest) -> exported order
_EXPORT_MAP = {
    'nu_mom': ({'nu-fission': 'nu_fission_mom', 'prompt-nu-fission': 'prompt_nu_fission_mom'},
               ('b', 'd', 'm'), ('m', 'd', 'b')),
    'del_mom': ({'delayed-nu-fission': 'delayed_nu_fission_mom'},
                ('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f')),
    'nu_tl': ({'nu-fission': 'nu_fission_tl'}, ('b', 'd'), ('d', 'b')),
    'abs': ({'absorption': 'absorption'}, ('b', 'd'), ('d', 'b')),
    'inv': ({'inverse-velocity': 'inverse_velocity'}, ('d',), ('d',)),
    'ifp': ({'ifp-time-numerator': 'ifp_time_num', 'ifp-beta-numerator': 'ifp_beta_num',
             'ifp-denominator': 'ifp_denom'}, (), ()),
    'ifp_dg': ({'ifp-beta-numerator': 'ifp_beta_num_by_family'}, ('f',), ('f',)),
    'decay': ({'delayed-nu-fission': 'delayed_nu_fission_global', 'decay-rate': 'decay_rate'},
              ('f',), ('f',)),
    'r1_mom': ({'nu-fission': 'r1_nu_fission_mom', 'prompt-nu-fission':
                'r1_prompt_nu_fission_mom'}, ('b', 'd', 'm'), ('m', 'd', 'b')),
    'r1_del': ({'delayed-nu-fission': 'r1_delayed_nu_fission'}, ('b', 'd', 'f'),
               ('d', 'b', 'f')),
    'r2_nu': ({'nu-fission': 'r2_nu_fission'}, ('b', 'd'), ('d', 'b')),
    'r2_rowmom': ({'nu-fission': 'r2_nu_fission_rowmom'}, ('d', 'm'), ('m', 'd')),
}
_PREFIX = {'A': '', 'R1': 'r1_', 'R2': 'r2_'}


def _axis_sizes(tally_spec: dict, meshes: dict) -> dict:
    sizes = {'f': DELAYED_FAMILIES, 'm': N_MOMENTS}
    for f in tally_spec['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            sizes['b' if f['type'] == 'MeshBorn' else 'd'] = meshes[f['mesh']]['n_bins']
    return sizes


def flat_to_array(flat, src_axes, dst_axes, sizes) -> np.ndarray:
    """OpenMC flat filter-bin vector -> array with axes dst_axes. src_axes
    names the filters in OpenMC order (first slowest), so the C-order reshape
    to [sizes[a] for a in src_axes] is the documented layout; the transpose
    then orders the axes as exported. Shapes are asserted."""
    flat = np.asarray(flat, dtype=float).ravel()
    shape = tuple(sizes[a] for a in src_axes)
    if flat.size != int(np.prod(shape)):
        raise ValueError(f'{flat.size} values for filter bins {dict(zip(src_axes, shape))}')
    if not src_axes:
        return flat.reshape(()).copy()
    arr = flat.reshape(shape).transpose([src_axes.index(a) for a in dst_axes]).copy()
    if arr.shape != tuple(sizes[a] for a in dst_axes):
        raise AssertionError('reshape/transpose produced a wrong shape')
    return arr


def flat_index(src_axes, dst_axes, sizes) -> np.ndarray:
    """Explicit OpenMC flat filter-bin index of every element of an exported
    array (axes dst_axes): first filter slowest, e.g. ((b*n + d)*6 + f)*3 + m
    for [MeshBorn, Mesh, DelayedGroup, LifetimeMoment]. Independent of the
    reshape in flat_to_array."""
    if not src_axes:
        return np.zeros((), dtype=np.int64)
    grids = np.meshgrid(*[np.arange(sizes[a]) for a in dst_axes], indexing='ij')
    g = dict(zip(dst_axes, grids))
    idx = np.zeros(grids[0].shape, dtype=np.int64)
    for a in src_axes:
        idx = idx * sizes[a] + g[a]
    return idx


def statepoint_mapping_check(arrays: dict, raw: dict, spec: dict) -> dict:
    """Max |raw flat - rebuilt flat| per exported key, rebuilding OpenMC's flat
    tally layout from the exported arrays with flat_index. 0 when correct."""
    out = {}
    for name, (stems, src, dst) in _EXPORT_MAP.items():
        if name not in spec['tallies']:
            continue
        sizes = _axis_sizes(spec['tallies'][name], spec['meshes'])
        idx = flat_index(src, dst, sizes)
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                flat = raw[name][score][stat]
                rebuilt = np.full(flat.shape, np.nan)
                rebuilt[idx.ravel()] = np.asarray(arrays[f'{stem}_{stat}']).ravel()
                out[f'{stem}_{stat}'] = float(np.max(np.abs(rebuilt - flat)))
    return out


def _check_tally(tally, tspec: dict, spec: dict) -> None:
    """Filters (types, ids, bins, meshes vs the spec), scores and estimator of
    a statepoint tally against the spec; raises ValueError."""
    what = f'tally {tspec["id"]}'
    got = [type(f).__name__ for f in tally.filters]
    want = [f['type'] + 'Filter' for f in tspec['filters']]
    if got != want:
        raise ValueError(f'{what}: filters {got}, expected {want}')
    if [str(s) for s in tally.scores] != list(tspec['scores']):
        raise ValueError(f'{what}: scores {list(tally.scores)}, expected {tspec["scores"]}')
    if str(tally.estimator) != tspec['estimator_expected']:
        raise ValueError(f'{what}: estimator {tally.estimator}, expected '
                         f'{tspec["estimator_expected"]}')
    for f, fs in zip(tally.filters, tspec['filters']):
        if int(f.id) != int(fs['id']):
            raise ValueError(f'{what}: filter id {f.id}, expected {fs["id"]}')
        if fs['type'] in ('MeshBorn', 'Mesh'):
            m = spec['meshes'][fs['mesh']]
            mesh = f.mesh
            if not (type(mesh).__name__ == 'RegularMesh' and int(mesh.id) == m['id']
                    and [int(x) for x in mesh.dimension] == m['dims']
                    and np.allclose(mesh.lower_left, m['lower_left'], rtol=1e-12, atol=0)
                    and np.allclose(mesh.upper_right, m['upper_right'], rtol=1e-12, atol=0)):
                raise ValueError(f'{what}: {fs["type"]} mesh differs from spec mesh {m}')
            if int(f.num_bins) != m['n_bins']:
                raise ValueError(f'{what}: {f.num_bins} mesh bins, spec {m["n_bins"]}')
        elif fs['type'] == 'DelayedGroup':
            if [int(b) for b in f.bins] != list(fs['bins']):
                raise ValueError(f'{what}: delayed groups {list(f.bins)}')
        elif fs['type'] == 'LifetimeMoment':
            if int(f.order) != int(fs['order']) or int(f.num_bins) != int(fs['order']) + 1:
                raise ValueError(f'{what}: lifetime moment order {f.order}')
        elif fs['type'] == 'Time':
            if not np.array_equal(np.asarray(f.values, dtype=float),
                                  np.asarray(fs['edges'], dtype=float)):
                raise ValueError(f'{what}: time edges differ from the spec')


def statepoint_metadata(sp) -> dict:
    meta = {}
    for k in ('seed', 'n_particles', 'n_batches', 'n_realizations'):
        meta[k] = int(getattr(sp, k))
    meta['run_mode'] = str(sp.run_mode)
    if meta['run_mode'] == 'eigenvalue':
        meta['n_inactive'] = int(sp.n_inactive)
        meta['generations_per_batch'] = int(sp.generations_per_batch)
        meta['k_combined'] = [float(sp.keff.n), float(sp.keff.s)]
    meta['date_and_time'] = str(sp.date_and_time)
    meta['openmc_version'] = [int(x) for x in sp.version]
    meta['file_version'] = [int(x) for x in sp._f.attrs['version']]
    meta['attributes_present'] = sorted(str(k) for k in sp._f.attrs.keys())
    meta['git_sha_in_statepoint'] = (str(sp._f.attrs['git_sha1']) if 'git_sha1' in sp._f.attrs
                                     else None)
    return meta


def read_statepoint(sp_path: Path, spec: dict):
    """Metadata, raw flat (mean, std) per tally and score, the h5py reader
    cross-check and the source-bank coverage of the spec meshes."""
    import h5py
    import openmc
    raw, reader = {}, {}
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:
        meta = statepoint_metadata(sp)
        for key, m in spec['meshes'].items():
            mesh = sp.meshes.get(m['id'])
            if mesh is None or [int(x) for x in mesh.dimension] != m['dims'] or not (
                    np.allclose(mesh.lower_left, m['lower_left'], rtol=1e-12, atol=0)
                    and np.allclose(mesh.upper_right, m['upper_right'], rtol=1e-12, atol=0)):
                raise ValueError(f'statepoint mesh {m["id"]} differs from spec mesh {key}')
        for name, t in spec['tallies'].items():
            tally = sp.get_tally(id=t['id'])
            _check_tally(tally, t, spec)
            mean = np.asarray(tally.mean, dtype=float)
            std = np.asarray(tally.std_dev, dtype=float)
            n_fb = int(np.prod([f.num_bins for f in tally.filters])) if tally.filters else 1
            if mean.shape != (n_fb, 1, len(t['scores'])):
                raise ValueError(f'tally {t["id"]}: mean shape {mean.shape}, expected '
                                 f'{(n_fb, 1, len(t["scores"]))}')
            if not (np.isfinite(mean).all() and np.isfinite(std).all()):
                raise ValueError(f'tally {t["id"]}: non-finite values')
            raw[name] = {s: {'mean': mean[:, 0, j].copy(), 'std': std[:, 0, j].copy()}
                         for j, s in enumerate(t['scores'])}
    # independent reader: results = (filter bins, score bins, [sum, sum_sq])
    with h5py.File(sp_path, 'r') as f:
        for name, t in spec['tallies'].items():
            g = f[f'tallies/tally {t["id"]}']
            n = int(g['n_realizations'][()])
            res = g['results'][()]
            mean = res[:, :, 0] / n
            var = np.maximum(res[:, :, 1] / n - mean ** 2, 0.0) / max(n - 1, 1)
            std = np.sqrt(var)
            reader[name] = max(max(float(np.max(np.abs(mean[:, j] - raw[name][s]['mean']))),
                                   float(np.max(np.abs(std[:, j] - raw[name][s]['std']))))
                               for j, s in enumerate(t['scores']))
        bank = f['source_bank'][()] if 'source_bank' in f else None
    coverage = source_bank_coverage(bank, spec['meshes']) if bank is not None else None
    return meta, raw, reader, coverage


def source_bank_coverage(bank, meshes: dict) -> dict:
    """Extents of the final source bank and the number of sites outside each
    mesh (lower_left <= r < upper_right per axis)."""
    r = np.stack([bank['r']['x'], bank['r']['y'], bank['r']['z']], axis=1)
    w = np.asarray(bank['wgt'], dtype=float)
    out = {'n_sites': int(len(r)), 'min': r.min(axis=0).tolist(), 'max': r.max(axis=0).tolist(),
           'delayed_sites': int(np.count_nonzero(np.asarray(bank['delayed_group']) > 0))}
    for key, m in meshes.items():
        inside = np.all((r >= np.asarray(m['lower_left'])) & (r < np.asarray(m['upper_right'])),
                        axis=1)
        out[f'outside_{key}'] = int(np.count_nonzero(~inside))
        out[f'outside_weight_fraction_{key}'] = float(w[~inside].sum() / w.sum())
    return out


def build_arrays(raw: dict, spec: dict) -> dict:
    arrays = {}
    for name, (stems, src, dst) in _EXPORT_MAP.items():
        if name not in spec['tallies']:
            continue
        sizes = _axis_sizes(spec['tallies'][name], spec['meshes'])
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                arrays[f'{stem}_{stat}'] = flat_to_array(raw[name][score][stat], src, dst,
                                                         sizes)
    arrays['birth_fraction'] = birth_fraction(arrays['nu_fission_mom_mean'][0])
    if 'r1_mom' in spec['tallies']:
        arrays['r1_birth_fraction'] = birth_fraction(arrays['r1_nu_fission_mom_mean'][0])
    if 'r2_nu' in spec['tallies']:
        arrays['r2_birth_fraction'] = birth_fraction(arrays['r2_nu_fission_mean'])
    dn, dr = arrays['delayed_nu_fission_global_mean'], arrays['decay_rate_mean']
    if not (np.all(dn > 0) and np.all(dr > 0)):
        raise ValueError('delayed-nu-fission and decay-rate must be positive in every family '
                         'to form decay constants')
    arrays['decay_constant_per_s'] = dr / dn
    for key, m in spec['meshes'].items():
        p = _PREFIX[key]
        arrays[f'{p}mesh_dims'] = np.array(m['dims'], dtype=int)
        arrays[f'{p}mesh_lower_left'] = np.array(m['lower_left'], dtype=float)
        arrays[f'{p}mesh_upper_right'] = np.array(m['upper_right'], dtype=float)
    return arrays


def _settings_value(path: Path, tag: str):
    node = ET.parse(path).getroot().find(tag)
    return None if node is None else (node.text or '').strip()


def _load_run_record(run_dir: Path, statepoint=None):
    """run_info.json + tfm_b_spec.json of a run directory, checked against the
    files present; returns (info, spec, statepoint path, statepoint sha256)."""
    info_path, spec_path = run_dir / RUN_INFO, run_dir / SPEC
    info = json.loads(info_path.read_text())
    if info.get('tool') != 'tfm_b run' or info.get('returncode') != 0:
        raise ValueError(f'{info_path} is not the record of a successful tfm_b run')
    spec = json.loads(spec_path.read_text())
    inputs = {n: _sha256(run_dir / n) for n in RUN_INPUTS}
    if info['inputs_sha256'] != inputs:
        raise ValueError(f'run inputs in {run_dir} changed after the run')
    if spec.get('inputs_sha256') != inputs:
        raise ValueError(f'run inputs in {run_dir} differ from the ones generate wrote')
    if statepoint is None:
        sps = sorted(info['statepoints_sha256'])
        if len(sps) != 1:
            raise ValueError(f'{info_path} records {len(sps)} statepoints; pass --statepoint')
        statepoint = run_dir / sps[0]
    sp_path = Path(statepoint)
    sp_sha = _sha256(sp_path)
    if sp_sha not in info['statepoints_sha256'].values():
        raise ValueError(f'{sp_path} is not a statepoint recorded in {info_path}')
    return info, spec, sp_path, sp_sha


def _save_arrays(out_dir: Path, arrays: dict, write_h5: bool, npz_name=NPZ, h5_name=H5, *,
                 compressed=True):
    """Write npz (+ h5) under partial names, re-read both, return (round-trip
    diffs, reread arrays, digests, finalize callback). The npz is deflated
    (``np.savez_compressed``) unless ``compressed=False`` (``np.savez``)."""
    tmp_npz = out_dir / (npz_name + '.partial.npz')
    tmp_h5 = out_dir / (h5_name + '.partial')
    (np.savez_compressed if compressed else np.savez)(tmp_npz, **arrays)
    with np.load(tmp_npz) as z:
        reread = {k: z[k] for k in z.files}
    rt = {'npz_max_abs_diff': _max_abs_diff(reread, arrays)}
    digests = {npz_name: _sha256(tmp_npz)}
    if write_h5:
        import h5py
        with h5py.File(tmp_h5, 'w') as hf:
            for k, v in arrays.items():
                v = np.asarray(v)
                if v.ndim:
                    hf.create_dataset(k, data=v, compression='gzip', compression_opts=4)
                else:
                    hf.create_dataset(k, data=v)
        with h5py.File(tmp_h5, 'r') as hf:
            rt['h5_max_abs_diff'] = _max_abs_diff({k: hf[k][()] for k in hf}, arrays)
        digests[h5_name] = _sha256(tmp_h5)

    def finalize():
        tmp_npz.replace(out_dir / npz_name)
        if write_h5:
            tmp_h5.replace(out_dir / h5_name)

    def cleanup():
        tmp_npz.unlink(missing_ok=True)
        tmp_h5.unlink(missing_ok=True)
    return rt, reread, digests, finalize, cleanup


def export(run_dir, out_dir, statepoint=None, write_h5=True) -> Path:
    """Export an eigenvalue statepoint of a tfm_b run directory into out_dir
    (tfm_b_matrices.npz/.h5 + manifest.json, written last). The producing
    binary is taken from the run's run_info.json and its version is checked
    against the statepoint's openmc_version attribute."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    _refuse_existing(out_dir, (NPZ, H5, MANIFEST))
    info, spec, sp_path, sp_sha = _load_run_record(run_dir, statepoint)
    if spec.get('kind') != 'eigenvalue':
        raise ValueError(f'{run_dir} is not an eigenvalue tfm_b run')
    clone_now = openmc_clone_context()   # before importing openmc
    meta, raw, reader, coverage = read_statepoint(sp_path, spec)
    binary = info['openmc_binary']
    if binary['version'] != meta['openmc_version']:
        raise ValueError(f'run binary is OpenMC {binary["version"]} but the statepoint was '
                         f'written by {meta["openmc_version"]}')
    if meta['seed'] != spec['settings_additions']['seed']:
        raise ValueError(f'statepoint seed {meta["seed"]} differs from the spec seed')
    for k in ('particles', 'batches', 'inactive'):
        key = 'n_' + k
        if meta[key] != spec['settings_additions'][k]:
            raise ValueError(f'statepoint {key} {meta[key]} differs from the spec')
    ifp_n = _settings_value(run_dir / 'settings.xml', 'ifp_n_generation')
    if reader and max(reader.values()) > 1e-12 * max(
            1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n])):
        raise ValueError(f'openmc and h5py statepoint readers disagree: {reader}')

    arrays = build_arrays(raw, spec)
    arrays['k_combined_mean'] = np.array(meta['k_combined'][0])
    arrays['k_combined_std'] = np.array(meta['k_combined'][1])
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = _save_arrays(out_dir, arrays, write_h5)
    try:
        mapping = statepoint_mapping_check(reread, raw, spec)
        if any(v != 0 for v in [*rt.values(), *mapping.values()]):
            raise ValueError(f'export checks failed: round trip {rt}, mapping {mapping}')
        m0 = arrays['nu_fission_mom_mean'][0]
        manifest = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
            'kind': 'eigenvalue export',
            'generation_date': _now(),
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta,
            'statepoint_source_bank_coverage': coverage,
            'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / RUN_INFO), 'sha256': _sha256(run_dir / RUN_INFO)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec': {'path': str(run_dir / SPEC), 'sha256': _sha256(run_dir / SPEC)},
            'openmc_run_binary': dict(binary, source='recorded at run time by tfm_b run; '
                                      'version checked against the statepoint openmc_version'),
            'openmc_clone_at_run': info.get('openmc_clone_at_run'),
            'openmc_clone_at_export': clone_now,
            'openmc_python_package': python_package(),
            'cross_sections': info['cross_sections'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'deck_sha256_definition': spec['deck_sha256_definition'],
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_inactive',
                                             'n_realizations', 'seed')},
            'ifp_n_generation': None if ifp_n is None else int(ifp_n),
            'meshes': spec['meshes'],
            'mesh_bin_order': FLAT_INDEX,
            'tallies': spec['tallies'],
            'tally_memory': spec['tally_memory'],
            'score_semantics': SCORE_SEMANTICS,
            'units': spec['units'],
            'orientation': {
                'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
                'delayed_moment': '(moment, dest, born, family 1..6 -> axis 0..5)',
                'matrices': '(dest, born)', 'flat_vectors': "(dest,) on the matrices' dest axis",
                'r2_nu_fission_rowmom': '(moment, dest): Mesh x LifetimeMoment, summed over '
                                        'all births',
                'openmc_flat_layout': 'first filter slowest, e.g. ((b*n + d)*6 + f)*3 + m for '
                                      '[MeshBorn, Mesh, DelayedGroup, LifetimeMoment]'},
            'normalization_basis': NORMALIZATION,
            'derived': {
                'birth_fraction': 'rowsum(M0_total)/sum(M0_total) over dest (stationarity); '
                                  'zero outside active bins',
                'decay_constant_per_s': 'decay-rate_i / delayed-nu-fission_i (both tally 8, '
                                        'track-length, same events): production-weighted '
                                        'lambda_i [1/s]',
                'k_combined': 'statepoint k_combined (mean, std)'},
            'quick_values': {
                'k_combined': meta['k_combined'],
                'sum_M0_total_collision': float(m0.sum()),
                'sum_nu_fission_tl': float(arrays['nu_fission_tl_mean'].sum()),
                'n_active_bins_A': int(np.count_nonzero(arrays['birth_fraction'] > 0)),
                'n_active_bins_R1': (int(np.count_nonzero(arrays['r1_birth_fraction'] > 0))
                                     if 'r1_birth_fraction' in arrays else None),
                'n_active_bins_R2': (int(np.count_nonzero(arrays['r2_birth_fraction'] > 0))
                                     if 'r2_birth_fraction' in arrays else None)},
            'statepoint_reader_cross_check': {
                'max_abs_diff': reader,
                'method': 'openmc.StatePoint tally mean/std_dev vs h5py results '
                          '(sum/n, sqrt((sum_sq/n - mean^2)/(n-1)))'},
            'statepoint_mapping_check': {
                'max_abs_diff': mapping,
                'method': 'flat OpenMC tally layout rebuilt from the re-read npz arrays with '
                          'explicit index formulas (first filter slowest) and compared with '
                          'the raw statepoint means/std'},
            'round_trip': dict(rt, scope='serialization only: re-read files vs in-memory '
                                         'arrays'),
            'artifacts_sha256': digests,
        }
        text = _dumps(manifest)
        finalize()
        _write_atomic(out_dir / MANIFEST, text)   # completion marker, written last
    finally:
        cleanup()
    return out_dir / MANIFEST


def load_export(export_dir) -> tuple[dict, dict]:
    """(arrays, manifest) of an export directory (manifest required)."""
    export_dir = Path(export_dir)
    manifest = json.loads((export_dir / MANIFEST).read_text())
    npz = export_dir / NPZ
    if _sha256(npz) != manifest['artifacts_sha256'][NPZ]:
        raise ValueError(f'{npz} does not match its manifest sha256')
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, manifest


# =============================================================== numerics
# Pure numpy/scipy; no OpenMC or h5py. Matrices are (dest, born).

def active_bins(m0_total) -> np.ndarray:
    """Bins with s_b > 0, s = rowsum(M0)/sum(M0) (production per destination
    bin, which equals the birth distribution by stationarity)."""
    row = np.asarray(m0_total, dtype=float).sum(axis=1)
    if not row.sum() > 0:
        raise ValueError('total production is not positive')
    if np.any(row < 0):
        raise ValueError('negative production in a bin')
    return row > 0


def birth_fraction(m0_total) -> np.ndarray:
    """s = rowsum(M0)/sum(M0): the production per destination bin as a
    fraction of the total (the birth distribution, by stationarity). Raises
    ValueError when the total production is not positive."""
    row = np.asarray(m0_total, dtype=float).sum(axis=1)
    tot = row.sum()
    if not tot > 0:
        raise ValueError('total production is not positive')
    return row / tot


def fission_matrix(m, s, active) -> np.ndarray:
    """G = M diag(1/s) restricted to active x active bins (M per total source
    neutron, joint over birth bins; s_b > 0 on active bins)."""
    m = np.asarray(m, dtype=float)
    s = np.asarray(s, dtype=float)
    if np.any(s[active] <= 0):
        raise ValueError('birth fraction must be positive on active bins')
    return m[np.ix_(active, active)] / s[active][None, :]


def dropped_mass_fraction(m0_total, active) -> float:
    """Share of sum(M0) in columns (births) outside the active bins; these
    columns are dropped by the active-bin restriction."""
    m0 = np.asarray(m0_total, dtype=float)
    return float(m0[:, ~active].sum() / m0.sum())


def _positive_vector(v, what) -> np.ndarray:
    v = np.real(np.asarray(v))
    if v.sum() < 0:
        v = -v
    vmax = np.max(np.abs(v))
    if not vmax > 0:
        raise ValueError(f'{what}: zero eigenvector')
    if np.min(v) < -1e-9 * vmax:
        raise ValueError(f'{what}: dominant eigenvector is not non-negative '
                         f'(min/max = {np.min(v) / vmax:.3e})')
    v = np.clip(v, 0.0, None)
    return v / v.sum()


def perron_value(a, v0=None) -> float:
    """Dominant (Perron) eigenvalue of a non-negative square matrix."""
    return perron_pair(a, v0=v0, vectors=False)[0]


def perron_pair(a, v0=None, vectors=True, left_v0=None):
    """Perron root k of a non-negative matrix with its right and left
    eigenvectors (non-negative, each normalized to unit sum). Dense LAPACK for
    n <= 400, else ARPACK (warm start v0 for the right and left_v0 for the left
    problem) verified by its residual, with a dense fallback. ARPACK starts
    from the given vectors or, when None, from the ones vector (never from
    ARPACK's random default), so results are bitwise reproducible at a fixed
    BLAS/OpenMP thread count only: another thread count changes the last
    bits (1 vs 36 threads: up to ~1e-10 relative, 1.3e-10 measured in the
    TFM-B analysis). The ones vector cannot be orthogonal to a non-negative,
    nonzero Perron vector.
    Raises if the root is not real or the vectors change sign."""
    import scipy.linalg
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    if a.shape != (n, n) or np.any(a < 0) or not np.all(np.isfinite(a)):
        raise ValueError('perron_pair needs a finite non-negative square matrix')

    def dense():
        if not vectors:
            w = scipy.linalg.eigvals(a)
            i = int(np.argmax(w.real))
            return w[i], None, None
        w, vl, vr = scipy.linalg.eig(a, left=True, right=True)
        i = int(np.argmax(w.real))
        return w[i], vr[:, i], vl[:, i]

    def start(v):
        """Deterministic ARPACK start: the given vector, else ones."""
        return np.ones(n) if v is None else np.asarray(v, dtype=float).reshape(n)

    def arpack():
        from scipy.sparse.linalg import eigs
        w, vr = eigs(a, k=1, which='LM', v0=start(v0), tol=1e-14, maxiter=20000)
        k = w[0]
        r = vr[:, 0]
        res = np.linalg.norm(a @ r - k * r) / (abs(k) * np.linalg.norm(r))
        if res > 1e-9 or abs(k.imag) > 1e-10 * abs(k):
            raise RuntimeError('ARPACK residual')
        l = None
        if vectors:
            wl, vl = eigs(a.T, k=1, which='LM', v0=start(left_v0), tol=1e-14,
                          maxiter=20000)
            l = vl[:, 0]
            res = np.linalg.norm(a.T @ l - wl[0] * l) / (abs(wl[0]) * np.linalg.norm(l))
            if res > 1e-9 or abs(wl[0] - k) > 1e-9 * abs(k):
                raise RuntimeError('ARPACK residual (left)')
        return k, r, l
    if n <= 400:
        k, r, l = dense()
    else:
        try:
            k, r, l = arpack()
        except Exception:
            k, r, l = dense()
    if abs(k.imag) > 1e-10 * abs(k) or not k.real > 0:
        raise ValueError(f'Perron root is not real positive: {k}')
    if not vectors:
        return float(k.real), None, None
    return float(k.real), _positive_vector(r, 'right'), _positive_vector(l, 'left')


def lambda_tfm(psi, row_m1, row_m0, k) -> float:
    """Importance-weighted generation time (fission-matrix analog of IFP):
    Lambda = psi . rowsum(M1) / (k psi . rowsum(M0)); vectors on active
    destination bins."""
    den = k * float(np.dot(psi, row_m0))
    if not den > 0:
        raise ValueError('Lambda_TFM denominator is not positive')
    return float(np.dot(psi, row_m1)) / den


def lambda_forward(m1_total, m0_total, k) -> float:
    """Unweighted Lambda_fwd = sum(M1)/(k sum(M0)) (no importance)."""
    return float(np.sum(m1_total)) / (k * float(np.sum(m0_total)))


def ifp_kinetics(time_num, beta_num, denom, k_combined) -> dict:
    """OpenMC IFP definitions: Lambda = time_num/(denom k), beta = beta_num/denom."""
    if not (denom > 0 and k_combined > 0):
        raise ValueError('IFP denominator and k must be positive')
    return {'lambda_s': float(time_num / (denom * k_combined)), 'beta': float(beta_num / denom)}


def elementwise_mean_time(m1, m0):
    """T = M1/M0 on elements with M0 > 0 (0 elsewhere) and the mask."""
    m1 = np.asarray(m1, dtype=float)
    m0 = np.asarray(m0, dtype=float)
    nz = m0 > 0
    t = np.zeros_like(m0)
    t[nz] = m1[nz] / m0[nz]
    return t, nz


def prompt_alpha(g0p, tp, nz=None, tol=1e-12) -> dict:
    """Prompt alpha: root of rho_dom(G0p ./ (1 + alpha T_p)) = 1 (elementwise
    exponential kernels; elements with G0p = 0 are excluded). For
    k_p = rho_dom(G0p) < 1 the root is searched in (-0.99/max T_p, 0]; for
    k_p > 1 it is positive. alpha_per_s is None (with the reason) when that
    bracket holds no root.

    Diagnostics: the pole -1/max T_p of the slowest element (the dominant
    eigenvalue of the elementwise-exponential system always lies above it,
    since that system is Metzler with diagonal -1/T_e); the root with the
    bracket extended to (1 - 1e-9) of the pole (pole-pinned if it sits there);
    and the linearized alpha (k_p - 1)/T_imp with
    T_imp = psi^T (G0p o T_p) phi / (k_p psi^T phi), i.e. rho_dom(alpha) ~
    k_p/(1 + alpha T_imp), first-order exact about alpha = 0 and exact in one
    bin (pole-free)."""
    from scipy.optimize import brentq
    g0p = np.asarray(g0p, dtype=float)
    tp = np.asarray(tp, dtype=float)
    nz = (g0p > 0) if nz is None else (nz & (g0p > 0))
    if np.any(tp[nz] <= 0):
        raise ValueError('mean times must be positive on non-zero elements')
    tmax = float(tp[nz].max())

    def f(alpha):
        a = np.zeros_like(g0p)
        a[nz] = g0p[nz] / (1.0 + alpha * tp[nz])
        return perron_value(a) - 1.0
    kp, phi, psi = perron_pair(np.where(nz, g0p, 0.0))
    gt = np.where(nz, g0p * tp, 0.0)
    t_imp = float(psi @ gt @ phi) / (kp * float(psi @ phi))
    iw = np.unravel_index(int(np.argmax(np.where(nz, tp, -1.0))), tp.shape)
    out = {'k_prompt': kp, 'T_max_s': tmax, 'pole_per_s': -1.0 / tmax,
           'n_elements': int(np.count_nonzero(nz)),
           'slowest_element': {'dest_active_index': int(iw[0]), 'born_active_index': int(iw[1]),
                               'T_s': tmax, 'G_share': float(g0p[iw] / g0p[nz].sum())},
           'T_importance_weighted_s': t_imp,
           'alpha_linearized_per_s': (kp - 1.0) / t_imp}
    if kp == 1.0:
        out['alpha_per_s'] = 0.0
        return out
    if kp < 1.0:
        lo = -0.99 / tmax
        flo = f(lo)
        out['bracket'] = [lo, 0.0]
        if flo > 0:
            root = brentq(f, lo, 0.0, xtol=tol * abs(lo), rtol=1e-14, maxiter=200)
            out['alpha_per_s'] = float(root)
            out['residual'] = float(f(root))
        else:
            out.update(alpha_per_s=None, reason=(
                f'rho_dom - 1 = {flo:.3e} <= 0 at the lower bracket -0.99/max(T_p): no root '
                'within (-0.99/max T_p, 0]'))
        lo2 = -(1.0 - 1e-9) / tmax
        if f(lo2) > 0:
            r2 = brentq(f, lo2, 0.0, xtol=tol * abs(lo2), rtol=1e-14, maxiter=400)
            out['root_extended_bracket_per_s'] = float(r2)
            out['root_over_pole'] = float(r2 * tmax * -1.0)
        if out.get('alpha_per_s') is not None:
            out['pole_pinned'] = bool(out['alpha_per_s'] * -tmax > 0.95)
    else:
        hi = 1.0 / float(np.median(tp[nz]))
        while f(hi) > 0:
            hi *= 2.0
            if hi > 1e12:
                raise ValueError('no positive prompt alpha bracket')
        out['bracket'] = [0.0, hi]
        root = brentq(f, 0.0, hi, xtol=tol * hi, rtol=1e-14, maxiter=200)
        out['alpha_per_s'] = float(root)
        out['residual'] = float(f(root))
        out['pole_pinned'] = False
    return out


def alpha_pk(rho, beta, lam) -> float:
    """Point-kinetics prompt alpha (rho - beta)/Lambda."""
    return float((rho - beta) / lam)


def r_statistics(m0, m1, m2, s0, s1, s2, rel_cut=0.05) -> dict:
    """R = M0 M2 / (2 M1^2) globally and per element (R = 1 for a pure
    exponential kernel). Per-element relative errors use uncorrelated
    propagation sqrt(r0^2 + r2^2 + 4 r1^2), an upper bound for the positively
    correlated moments of the same events. Element selections: (a) M0
    relative std < rel_cut; (b) R relative error < rel_cut."""
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))
    s0, s1, s2 = (np.asarray(x, dtype=float) for x in (s0, s1, s2))
    S0, S1, S2 = m0.sum(), m1.sum(), m2.sum()
    if not (S0 > 0 and S1 > 0 and S2 > 0):
        raise ValueError('moments must have positive sums')
    rg = S0 * S2 / (2 * S1 ** 2)
    rel_g = math.sqrt((np.sum(s0 ** 2) / S0 ** 2) + (np.sum(s2 ** 2) / S2 ** 2)
                      + 4 * (np.sum(s1 ** 2) / S1 ** 2))
    ok = (m0 > 0) & (m1 > 0) & (m2 > 0)
    r = np.full(m0.shape, np.nan)
    r[ok] = m0[ok] * m2[ok] / (2 * m1[ok] ** 2)
    r0 = np.where(ok, s0 / np.where(ok, m0, 1), np.inf)
    r1 = np.where(ok, s1 / np.where(ok, m1, 1), np.inf)
    r2 = np.where(ok, s2 / np.where(ok, m2, 1), np.inf)
    rel_r = np.sqrt(r0 ** 2 + r2 ** 2 + 4 * r1 ** 2)

    def dist(sel):
        if not np.any(sel):
            return {'n_elements': 0}
        v, w = r[sel], m0[sel]
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        return {'n_elements': int(sel.sum()), 'production_share': float(w.sum() / S0),
                'median': float(p50), 'p10': float(p10), 'p90': float(p90),
                'min': float(v.min()), 'max': float(v.max()),
                'production_weighted_mean': float(np.sum(v * w) / w.sum()),
                'median_rel_error_upper': float(np.median(rel_r[sel]))}
    return {'R_global': float(rg), 'R_global_rel_error_upper': rel_g,
            'per_element_M0_rel_std_lt_cut': dist(ok & (r0 < rel_cut)),
            'per_element_R_rel_error_lt_cut': dist(ok & (rel_r < rel_cut)),
            'rel_cut': rel_cut,
            'note': 'R = 1 for a pure exponential kernel; R >> 1 indicates a long tail. '
                    'Uncertainties: uncorrelated propagation (upper bound).'}


def elementwise_r(m0, m1, m2) -> np.ndarray:
    """R = M0 M2/(2 M1^2) per element (NaN where a moment is zero)."""
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))
    ok = (m0 > 0) & (m1 > 0) & (m2 > 0)
    r = np.full(m0.shape, np.nan)
    r[ok] = m0[ok] * m2[ok] / (2 * m1[ok] ** 2)
    return r


def replica_elementwise_r(r_list, m0_list, m0_rel_list=None, rel_cut=0.05) -> dict:
    """Per-element R over replicas: the replica sample std of R per element is
    its single-run MC error. Selected: elements valid in every replica with R
    relative error < rel_cut AND M0 tally relative std < rel_cut in every
    replica (an element scored by a single event has R = 0.5 exactly in each
    replica, a degenerate zero spread; the M0 condition excludes it). The
    replica-mean R is summarized; production share from the mean M0."""
    r = np.stack(r_list)
    m0 = np.mean(np.stack(m0_list), axis=0)
    m0_ok = (np.max(np.stack(m0_rel_list), axis=0) < rel_cut if m0_rel_list is not None
             else np.ones(m0.shape, dtype=bool))
    ok = np.all(np.isfinite(r), axis=0)
    if r.shape[0] < 2:
        return {'n_replicas': int(r.shape[0]), 'note': 'needs >= 2 replicas'}
    mean = np.full(ok.shape, np.nan)
    sd = np.full(ok.shape, np.nan)
    mean[ok] = r[:, ok].mean(axis=0)
    sd[ok] = r[:, ok].std(axis=0, ddof=1)
    rel = np.full(ok.shape, np.inf)
    rel[ok] = sd[ok] / mean[ok]
    sel_r = ok & (rel < rel_cut)
    sel = sel_r & m0_ok
    out = {'n_replicas': int(r.shape[0]), 'rel_cut': rel_cut,
           'n_elements_valid_all_replicas': int(ok.sum()),
           'n_selected_R_criterion_only': int(sel_r.sum()),
           'n_selected': int(sel.sum()),
           'selection': 'R replica relative sd < rel_cut and M0 tally relative std < rel_cut '
                        'in every replica'}
    if sel.any():
        v, w = mean[sel], m0[sel]
        p10, p50, p90 = np.percentile(v, [10, 50, 90])
        out.update(production_share=float(w.sum() / m0.sum()), median=float(p50),
                   p10=float(p10), p90=float(p90), min=float(v.min()), max=float(v.max()),
                   production_weighted_mean=float(np.sum(v * w) / w.sum()),
                   median_rel_error=float(np.median(rel[sel])))
    return out


def cross_estimator(m_col, s_col, m_tl, s_tl) -> dict:
    """Collision (LifetimeMoment n = 0) vs track-length nu-fission: global sums
    (sigma from summed bin variances, which ignores inter-bin covariance) and
    the elementwise share within 2 sigma."""
    m_col, s_col, m_tl, s_tl = (np.asarray(x, dtype=float) for x in (m_col, s_col, m_tl, s_tl))
    d = m_col.sum() - m_tl.sum()
    sig = math.sqrt(np.sum(s_col ** 2) + np.sum(s_tl ** 2))
    nz = (m_col > 0) | (m_tl > 0)
    se = np.sqrt(s_col ** 2 + s_tl ** 2)
    within = np.abs(m_col - m_tl) <= 2 * se
    return {'sum_collision': float(m_col.sum()), 'sum_tracklength': float(m_tl.sum()),
            'difference': float(d), 'sigma_bin_sum': sig,
            'z_bin_sum': float(d / sig) if sig > 0 else None,
            'within_2sigma_bin_sum': bool(abs(d) <= 2 * sig),
            'elementwise_share_within_2sigma': float(np.count_nonzero(within & nz)
                                                     / max(np.count_nonzero(nz), 1)),
            'n_elements_nonzero': int(np.count_nonzero(nz))}


def aggregate(values) -> dict:
    """Replica statistics: mean, sample std (= single-run sigma), standard
    error of the mean, count, values. None entries are ignored."""
    v = np.array([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    n = int(v.size)
    if n == 0:
        return {'n': 0, 'values': list(values)}
    sd = float(np.std(v, ddof=1)) if n > 1 else None
    return {'n': n, 'mean': float(v.mean()), 'sd': sd,
            'se': (sd / math.sqrt(n)) if sd is not None else None,
            'values': [None if x is None else float(x) for x in values]}


def two_sigma_test(a, b, sa, sb, k=2.0) -> dict:
    sig = math.sqrt(sa ** 2 + sb ** 2)
    diff = a - b
    return {'difference': diff, 'sigma': sig, 'z': diff / sig if sig > 0 else None,
            'criterion': f'|difference| <= {k:g} sigma', 'pass': bool(abs(diff) <= k * sig)}


# -------------------------------------------------------- mesh quantities

def mesh_operators(arrays: dict, key: str) -> dict:
    """Moment matrices of one mesh from an export: total/prompt M_n (dest,
    born), delayed per family D_i (dest, born, family; n = 0) and row moments.
    R2 carries only M0 (MeshBorn x Mesh) and the Mesh x LifetimeMoment row
    moments."""
    if key == 'A':
        tot, totsd = arrays['nu_fission_mom_mean'], arrays['nu_fission_mom_std']
        out = {'M': tot, 'M_std': totsd,
               'Mp': arrays['prompt_nu_fission_mom_mean'],
               'Mp_std': arrays['prompt_nu_fission_mom_std'],
               'D': arrays['delayed_nu_fission_mom_mean'][0],
               'row': tot.sum(axis=2), 'M0': tot[0]}
    elif key == 'R1':
        tot, totsd = arrays['r1_nu_fission_mom_mean'], arrays['r1_nu_fission_mom_std']
        out = {'M': tot, 'M_std': totsd,
               'Mp': arrays['r1_prompt_nu_fission_mom_mean'],
               'Mp_std': arrays['r1_prompt_nu_fission_mom_std'],
               'D': arrays['r1_delayed_nu_fission_mean'],
               'row': tot.sum(axis=2), 'M0': tot[0]}
    elif key == 'R2':
        out = {'M0': arrays['r2_nu_fission_mean'], 'row': arrays['r2_nu_fission_rowmom_mean']}
    else:
        raise ValueError(f'unknown mesh {key}')
    return out


def mesh_quantities(arrays: dict, key: str, k_combined: float, ifp: dict) -> dict:
    """k_TFM, Perron vectors, Lambda_TFM, Lambda_fwd, beta_TFM (type-blind,
    per family), prompt alpha and R statistics on one mesh."""
    op = mesh_operators(arrays, key)
    m0 = op['M0']
    act = active_bins(m0)
    s = birth_fraction(m0)
    g0 = fission_matrix(m0, s, act)
    k, right, psi = perron_pair(g0, v0=s[act])
    row = op['row'][:, act]           # (moment, active dest), summed over all births
    pre = _PREFIX[key]
    q = {'dims': [int(x) for x in arrays[f'{pre}mesh_dims']],
         'lower_left': [float(x) for x in arrays[f'{pre}mesh_lower_left']],
         'upper_right': [float(x) for x in arrays[f'{pre}mesh_upper_right']],
         'n_bins': int(m0.shape[0]), 'n_active': int(act.sum()),
         'dropped_column_mass_fraction': dropped_mass_fraction(m0, act),
         'k_TFM': k, 'sum_M0': float(m0.sum()),
         'k_TFM_minus_sum_M0_rel': float(k / m0.sum() - 1.0),
         'right_vs_s_max_abs': float(np.max(np.abs(right - s[act]))),
         'lambda_TFM_s': lambda_tfm(psi, row[1], row[0], k),
         'lambda_fwd_s': lambda_forward(row[1], row[0], k),
         'row_m0_vs_matrix_rowsum_max_rel': float(
             np.max(np.abs(op['row'][0] - m0.sum(axis=1))) / m0.sum())}
    q['lambda_TFM_over_IFP'] = q['lambda_TFM_s'] / ifp['lambda_s']
    q['mean_time_global_s'] = float(row[1].sum() / row[0].sum())
    if key == 'R2':
        return q
    d = op['D']                                   # (dest, born, family)
    d_sum = d.sum(axis=2)
    den = float(np.dot(psi, m0[np.ix_(act, act)].sum(axis=1)))
    beta_i = np.array([float(np.dot(psi, d[np.ix_(act, act, [i])][:, :, 0].sum(axis=1))) / den
                       for i in range(DELAYED_FAMILIES)])
    q['beta_TFM_typeblind'] = float(np.dot(psi, d_sum[np.ix_(act, act)].sum(axis=1)) / den)
    q['beta_TFM_by_family'] = beta_i.tolist()
    q['beta_TFM_family_fractions'] = (beta_i / beta_i.sum()).tolist()
    q['beta_TFM_unweighted'] = float(d_sum.sum() / m0.sum())
    q['beta_TFM_over_IFP'] = q['beta_TFM_typeblind'] / ifp['beta']
    mp, mpsd = op['Mp'], op['Mp_std']
    g0p = fission_matrix(mp[0], s, act)
    tp, nz = elementwise_mean_time(mp[1][np.ix_(act, act)], mp[0][np.ix_(act, act)])
    al = prompt_alpha(g0p, tp, nz)
    q['prompt_alpha'] = al
    q['alpha_TFM_per_s'] = al.get('alpha_per_s')
    q['alpha_TFM_linearized_per_s'] = al['alpha_linearized_per_s']
    rho_tfm = 1.0 - 1.0 / k
    q['rho_TFM'] = rho_tfm
    q['alpha_PK_TFM_params_per_s'] = alpha_pk(rho_tfm, q['beta_TFM_typeblind'],
                                              q['lambda_TFM_s'])
    q['R_total'] = r_statistics(op['M'][0], op['M'][1], op['M'][2], op['M_std'][0],
                                op['M_std'][1], op['M_std'][2])
    with np.errstate(divide='ignore', invalid='ignore'):
        m0_rel = np.where(op['M'][0] > 0, op['M_std'][0] / op['M'][0], np.inf)
    q['_R_elem'] = {'total': elementwise_r(op['M'][0], op['M'][1], op['M'][2]),
                    'prompt': elementwise_r(op['Mp'][0], op['Mp'][1], op['Mp'][2]),
                    'M0': op['M'][0], 'M0_rel_std': m0_rel}
    q['R_prompt'] = r_statistics(mp[0], mp[1], mp[2], mpsd[0], mpsd[1], mpsd[2])
    hot = np.unravel_index(int(np.argmax(m0)), m0.shape)
    q['dominant_element'] = {'dest': int(hot[0]), 'born': int(hot[1]),
                             'M0_share': float(m0[hot] / m0.sum()),
                             'T_s': float(op['M'][1][hot] / op['M'][0][hot])}
    return q


def replica_quantities(arrays: dict, manifest: dict) -> dict:
    """All per-replica quantities of the analysis."""
    k_comb = float(arrays['k_combined_mean'])
    ifp = ifp_kinetics(float(arrays['ifp_time_num_mean']), float(arrays['ifp_beta_num_mean']),
                       float(arrays['ifp_denom_mean']), k_comb)
    fam = np.asarray(arrays['ifp_beta_num_by_family_mean'], dtype=float)
    rec = {'seed': int(manifest['statepoint_metadata']['seed']),
           'export': manifest.get('_export_dir'),
           'statepoint_sha256': manifest['statepoint_sha256'],
           'k_combined': k_comb, 'k_combined_std': float(arrays['k_combined_std']),
           'lambda_IFP_s': ifp['lambda_s'], 'beta_IFP': ifp['beta'],
           'ifp_family_fractions': (fam / fam.sum()).tolist(),
           'ifp_beta_by_family_sum_over_total_minus_1': float(
               fam.sum() / float(arrays['ifp_beta_num_mean']) - 1.0),
           'decay_constants_per_s': np.asarray(arrays['decay_constant_per_s']).tolist(),
           'rho_combined': 1.0 - 1.0 / k_comb}
    rec['alpha_PK_IFP_per_s'] = alpha_pk(rec['rho_combined'], ifp['beta'], ifp['lambda_s'])
    inv = float(arrays['inverse_velocity_mean'].sum())
    rec['lambda_p_hat_s'] = inv / float(arrays['nu_fission_tl_mean'].sum())
    rec['cross_estimator_A'] = cross_estimator(arrays['nu_fission_mom_mean'][0],
                                               arrays['nu_fission_mom_std'][0],
                                               arrays['nu_fission_tl_mean'],
                                               arrays['nu_fission_tl_std'])
    rec['meshes'] = {}
    for key in ('A', 'R1', 'R2'):
        if key == 'A' or f'{_PREFIX[key]}mesh_dims' in arrays:
            rec['meshes'][key] = mesh_quantities(arrays, key, k_comb, ifp)
    for key, q in rec['meshes'].items():
        q['lambda_TFM_minus_IFP_s'] = q['lambda_TFM_s'] - ifp['lambda_s']
    return rec


# ---------------------------------------------------------------- analyze

def _agg_path(recs, path):
    """aggregate() of a nested per-replica value (path: tuple of keys)."""
    vals = []
    for r in recs:
        v = r
        for k in path:
            v = None if v is None else v.get(k) if isinstance(v, dict) else None
        vals.append(v)
    return aggregate(vals)


def aggregate_replicas(recs: list) -> dict:
    top = ('k_combined', 'lambda_IFP_s', 'beta_IFP', 'alpha_PK_IFP_per_s', 'lambda_p_hat_s',
           'rho_combined')
    out = {k: _agg_path(recs, (k,)) for k in top}
    out['cross_estimator_A_difference'] = _agg_path(recs, ('cross_estimator_A', 'difference'))
    out['cross_estimator_A_sum_collision'] = _agg_path(recs, ('cross_estimator_A',
                                                              'sum_collision'))
    out['cross_estimator_A_sum_tracklength'] = _agg_path(recs, ('cross_estimator_A',
                                                                'sum_tracklength'))
    per = ('k_TFM', 'lambda_TFM_s', 'lambda_fwd_s', 'lambda_TFM_over_IFP',
           'lambda_TFM_minus_IFP_s', 'beta_TFM_typeblind', 'beta_TFM_over_IFP',
           'alpha_TFM_per_s', 'alpha_TFM_linearized_per_s', 'alpha_PK_TFM_params_per_s',
           'mean_time_global_s', 'n_active')
    out['meshes'] = {}
    keys = sorted({k for r in recs for k in r['meshes']})
    for key in keys:
        d = {q: _agg_path(recs, ('meshes', key, q)) for q in per}
        d['R_total_global'] = _agg_path(recs, ('meshes', key, 'R_total', 'R_global'))
        d['R_prompt_global'] = _agg_path(recs, ('meshes', key, 'R_prompt', 'R_global'))
        d['dominant_element_T_s'] = _agg_path(recs, ('meshes', key, 'dominant_element', 'T_s'))
        d['beta_TFM_minus_IFP'] = aggregate([
            (r['meshes'][key].get('beta_TFM_typeblind') - r['beta_IFP'])
            if key in r['meshes'] and r['meshes'][key].get('beta_TFM_typeblind') is not None
            else None for r in recs])
        d['alpha_TFM_minus_PK_IFP_per_s'] = aggregate([
            (r['meshes'][key]['alpha_TFM_per_s'] - r['alpha_PK_IFP_per_s'])
            if key in r['meshes'] and r['meshes'][key].get('alpha_TFM_per_s') is not None
            else None for r in recs])
        out['meshes'][key] = d
    if 'R1' in keys and 'R2' in keys:
        out['lambda_R2_minus_R1_s'] = aggregate([
            r['meshes']['R2']['lambda_TFM_s'] - r['meshes']['R1']['lambda_TFM_s']
            if 'R1' in r['meshes'] and 'R2' in r['meshes'] else None for r in recs])
    return out


def _sd(agg, what):
    if agg.get('sd') is None:
        raise ValueError(f'{what}: replica spread needs at least two replicas')
    return agg['sd']


# Owner decisions 2026-10-02 (card TASK-20261001-02, "Owner decisions"), applied
# after the P2 r2 / P3 r1 reviews; recorded in every gate they change.
G1_REFINEMENT_REL_LIMIT = 0.01
G1_REFINEMENT_DECISION = ('owner decision 2026-10-02, replaces the 1-sigma rule (post-results '
                          'change of an orchestrator-added sub-criterion; card '
                          'TASK-20261001-02 "Owner decisions" item 1)')
G2_DECISION = ('owner decision 2026-10-02: G2 = point-kinetics alpha from the TFM\'s own '
               'parameters vs alpha_PK(IFP), pooled replicas (replica means, standard errors, '
               '2 sigma); the elementwise-exponential renewal root is a diagnostic (card '
               'TASK-20261001-02 "Owner decisions" item 2)')
G6_DECISION = ('owner decision 2026-10-02: G6 on the pooled replicas (replica means with '
               'standard errors, 2 sigma, batch-replica practice); the seed-1 test is a '
               'diagnostic (card TASK-20261001-02 "Owner decisions" item 3)')


def alpha_pk_tfm_test(recs, beta_of, lambda_of, primary_seed) -> dict:
    """alpha_TFM,PK = (rho - beta_TFM)/Lambda_TFM per replica, rho = 1 - 1/k_combined
    of that replica, vs alpha_PK(IFP) = (rho - beta_IFP)/Lambda_IFP of the same
    replica: |mean_TFM - mean_IFP| <= 2 sqrt(se_TFM^2 + se_IFP^2) over the
    replicas (G2 since the owner decision 2026-10-02). Seed-primary and paired
    values are diagnostics."""
    a_t = [alpha_pk(r['rho_combined'], beta_of(r), lambda_of(r)) for r in recs]
    a_i = [r['alpha_PK_IFP_per_s'] for r in recs]
    at, ai = aggregate(a_t), aggregate(a_i)
    _sd(at, 'alpha_TFM,PK')
    _sd(ai, 'alpha_PK(IFP)')
    t = two_sigma_test(at['mean'], ai['mean'], at['se'], ai['se'])
    pd = aggregate([x - y for x, y in zip(a_t, a_i)])
    ip = [r['seed'] for r in recs].index(primary_seed)
    tp = two_sigma_test(a_t[ip], a_i[ip], at['sd'], ai['sd'])
    return {'value': at['mean'], 'se': at['se'], 'reference': ai['mean'],
            'reference_se': ai['se'], 'difference': t['difference'], 'sigma': t['sigma'],
            'z': t['z'], 'relative_difference': at['mean'] / ai['mean'] - 1.0,
            'pass': t['pass'], 'alpha_TFM_PK_per_replica': at, 'alpha_PK_IFP_per_replica': ai,
            'paired': {'mean': pd.get('mean'), 'se': pd.get('se'),
                       'z': pd['mean'] / pd['se'] if pd.get('se') else None},
            'primary_seed_diagnostic': {'seed': primary_seed, 'value': a_t[ip],
                                        'reference': a_i[ip], 'z': tp['z'], 'pass': tp['pass'],
                                        'note': 'sd = replica sample std (single-run sigma)'}}


def gates(recs: list, agg: dict, primary: dict, neutrality: dict | None,
          fixed_source: dict | None = None) -> dict:
    """G1..G5 of addendum D (P2b brief); sigmas are replica spreads (sample
    std over the seed replicas = single-run sigma) unless stated. Owner
    decisions 2026-10-02: the G1 refinement sub-criterion is a 1 % relative
    limit on R1 -> R2; G2 is alpha_TFM,PK = (rho - beta_TFM)/Lambda_TFM vs
    alpha_PK(IFP) on the pooled replicas (here with the type-blind beta,
    superseded by tools/tfm_b_p3.py), the renewal root a diagnostic."""
    g = {}
    meshes = agg['meshes']
    gate_mesh = 'R1' if 'R1' in meshes else 'A'
    # ---------------- G1 primary: Lambda_TFM(R1) vs Lambda_IFP
    sd_t = _sd(meshes[gate_mesh]['lambda_TFM_s'], 'Lambda_TFM')
    sd_i = _sd(agg['lambda_IFP_s'], 'Lambda_IFP')
    lt, li = primary['meshes'][gate_mesh]['lambda_TFM_s'], primary['lambda_IFP_s']
    prim = two_sigma_test(lt, li, sd_t, sd_i)
    g1 = {'value': lt, 'reference': li, 'sigma': prim['sigma'], 'z': prim['z'],
          'relative_difference': lt / li - 1.0,
          'criterion': f'|Lambda_TFM({gate_mesh}) - Lambda_IFP| <= 2 sqrt(sd_TFM^2 + sd_IFP^2) '
                       f'on seed {primary["seed"]}; sd = replica sample std '
                       f'(R = {len(recs)})',
          'primary_pass': prim['pass'], 'sd_TFM': sd_t, 'sd_IFP': sd_i}
    ref = None
    if 'R2' in meshes and gate_mesh == 'R1':
        l2 = primary['meshes']['R2']['lambda_TFM_s']
        rel = (l2 - lt) / lt
        ref = {'value_R2': l2, 'value_R1': lt, 'difference': l2 - lt, 'relative_change': rel,
               'limit_relative': G1_REFINEMENT_REL_LIMIT,
               'criterion': '|Lambda_TFM(R2) - Lambda_TFM(R1)| / Lambda_TFM(R1) <= 1 % on seed '
                            f'{primary["seed"]} (R1 stays the gate mesh)',
               'decision': G1_REFINEMENT_DECISION,
               'pass': bool(abs(rel) <= G1_REFINEMENT_REL_LIMIT),
               'superseded_1sigma_rule': {
                   'criterion': '|Lambda_TFM(R2) - Lambda_TFM(R1)| <= 1 sigma, sigma = replica '
                                'sd of Lambda_TFM(R1) (single-run sigma of the gated quantity)',
                   'sigma': sd_t, 'pass': bool(abs(l2 - lt) <= sd_t),
                   'note': 'replaced by the 1 % relative limit; reported for traceability'}}
        q1, q2 = primary['meshes']['R1'], primary['meshes']['R2']
        ratios = [a / b for a, b in zip(q2['dims'], q1['dims'])]
        same_region = (q1['lower_left'] == q2['lower_left']
                       and q1['upper_right'] == q2['upper_right'])
        r_ratio = ratios[0] if (same_region and max(ratios) - min(ratios) < 1e-12) else None
    if ref is not None and r_ratio:
        ref['richardson_diagnostic'] = {
            'mesh_ratio': r_ratio,
            'extrapolated_p1_s': l2 + (l2 - lt) / (r_ratio - 1.0),
            'extrapolated_p2_s': l2 + (l2 - lt) / (r_ratio ** 2 - 1.0),
            'note': 'diagnostic only: Lambda_TFM(h -> 0) assuming order p from R1 -> R2 '
                    f'(same region, h ratio {r_ratio:.4g}); compare with Lambda_IFP'}
        ref['richardson_diagnostic']['p2_over_IFP_minus_1'] = (
            ref['richardson_diagnostic']['extrapolated_p2_s'] / li - 1.0)
    if ref is not None:
        pd = agg.get('lambda_R2_minus_R1_s', {})
        if pd.get('se'):
            ref['paired_replica_mean_difference'] = pd['mean']
            ref['paired_replica_mean_relative_change'] = (
                pd['mean'] / meshes['R1']['lambda_TFM_s']['mean'])
            ref['paired_se'] = pd['se']
            ref['paired_z'] = pd['mean'] / pd['se']
            ref['paired_note'] = ('R1 and R2 share histories, so the paired R2 - R1 spread is '
                                  'small; |z| > 2 indicates residual R1 discretization bias')
    g1['refinement_R2_vs_R1'] = ref
    g1['pass'] = bool(prim['pass'] and (ref is None or ref['pass']))
    mt, mi = meshes[gate_mesh]['lambda_TFM_s'], agg['lambda_IFP_s']
    g1['diagnostics'] = {
        'replica_mean_test': dict(two_sigma_test(mt['mean'], mi['mean'], mt['se'], mi['se']),
                                  value=mt['mean'], reference=mi['mean'],
                                  note='replica means with standard errors'),
        'paired_test': None,
        'exchange_mesh_A_bias': {
            'lambda_TFM_A_seed_primary_s': primary['meshes']['A']['lambda_TFM_s'],
            'relative_bias_primary': primary['meshes']['A']['lambda_TFM_s'] / li - 1.0,
            'relative_bias_replica_mean': meshes['A']['lambda_TFM_over_IFP']['mean'] - 1.0,
            'z_vs_sd_IFP': (primary['meshes']['A']['lambda_TFM_s'] - li) / sd_i,
            'note': 'TFM-A 8x8x4 exchange mesh: discretization bias of the importance '
                    'resolution, reported, NOT gated'},
        'per_mesh_ratio_Lambda_TFM_over_IFP': {k: meshes[k]['lambda_TFM_over_IFP']
                                               for k in meshes},
        'context_not_gated': {
            'lambda_fwd_over_IFP_A': primary['meshes']['A']['lambda_fwd_s'] / li,
            'lambda_p_hat_over_IFP': primary['lambda_p_hat_s'] / li,
            'note': 'Lambda_fwd = sum(M1)/(k sum(M0)) (no importance); Lambda_p_hat = '
                    'sum(inverse-velocity)/sum(nu-fission, track-length) = TFM-A ell/k; '
                    'neither is Lambda_eff'}}
    pdiff = meshes[gate_mesh]['lambda_TFM_minus_IFP_s']
    if pdiff.get('se'):
        g1['diagnostics']['paired_test'] = {
            'mean_difference': pdiff['mean'], 'se': pdiff['se'], 'z': pdiff['mean'] / pdiff['se'],
            'criterion': '|mean(Lambda_TFM - Lambda_IFP)| <= 2 se (paired per replica)',
            'pass': bool(abs(pdiff['mean']) <= 2 * pdiff['se'])}
    g1['explanation'] = (
        'Primary gate (decision 6). PASS means the importance-weighted fission-matrix '
        'generation time on the gate mesh agrees with OpenMC IFP within 2 combined '
        'single-run sigmas and the further refinement R2 changes it by at most 1 % '
        'relative (owner decision 2026-10-02; replaces the 1-sigma rule).'
        if g1['pass'] else
        'FAIL: see value/reference/z; the refinement entry and the paired/replica-mean '
        'diagnostics separate a statistical from a systematic (mesh-resolution) cause.')
    g['G1'] = g1
    # ---------------- G2 secondary: alpha (owner decision 2026-10-02)
    a_t = primary['meshes'][gate_mesh].get('alpha_TFM_per_s')
    a_p = primary['alpha_PK_IFP_per_s']
    sd_ap = _sd(agg['alpha_PK_IFP_per_s'], 'alpha_PK')
    rr = {'diagnostic_only': True, 'alpha_PK_IFP_primary_per_s': a_p, 'sd_alpha_PK_IFP': sd_ap,
          'criterion_before_2026_10_02': (
              f'|alpha_TFM({gate_mesh}) - alpha_PK(IFP)| <= 2 sqrt(sd^2 + sd^2) on seed '
              f'{primary["seed"]}, sd = replica spreads; alpha_TFM = elementwise-exponential '
              'renewal root of the prompt operator')}
    sd_at = meshes[gate_mesh]['alpha_TFM_per_s'].get('sd')
    if a_t is None or sd_at is None:
        al = primary['meshes'][gate_mesh]['prompt_alpha']
        rr.update(value=a_t, pass_old_rule=False, pass_note='undetermined', explanation=(
            'undetermined: the elementwise-exponential prompt operator has no root '
            f'in (-0.99/max T_p, 0] on {gate_mesh} for seed {primary["seed"]} '
            f'(max T_p = {al["T_max_s"]:.3e} s, pole {al["pole_per_s"]:.1f} 1/s); the '
            'slowest element bounds the dominant eigenvalue of that model from below, so '
            'the prompt mode expected near alpha_PK lies beyond the pole (pole limitation '
            'of the renewal-root model). See alpha_linearized and the per-mesh diagnostics.'))
        if 'root_extended_bracket_per_s' in al:
            rr['root_extended_bracket_per_s'] = al['root_extended_bracket_per_s']
    else:
        t2 = two_sigma_test(a_t, a_p, sd_at, sd_ap)
        rr.update(value=a_t, sigma=t2['sigma'], z=t2['z'], pass_old_rule=t2['pass'],
                  relative_difference=a_t / a_p - 1.0)
        pinned = primary['meshes'][gate_mesh]['prompt_alpha'].get('pole_pinned')
        rr['pole_pinned'] = pinned
        rr['explanation'] = ('within' if t2['pass'] else 'outside') + (
            ' 2 sigma: renewal-root alpha_TFM vs PK(IFP) total difference' + (
                '; the root sits within 5 % of the slowest-element pole -1/max T_p, i.e. it '
                'is set by that element rather than the bulk' if pinned else ''))

    def pk_test(key):
        return alpha_pk_tfm_test(recs, lambda r: r['meshes'][key]['beta_TFM_typeblind'],
                                 lambda r: r['meshes'][key]['lambda_TFM_s'], primary['seed'])

    g2 = pk_test(gate_mesh)
    g2.update(
        mesh=gate_mesh, beta_TFM='type-blind (P2 definition)',
        criterion=(f'|mean alpha_TFM,PK({gate_mesh}) - mean alpha_PK(IFP)| <= 2 sqrt(se_TFM^2 + '
                   f'se_IFP^2) over R = {len(recs)} replicas; alpha_TFM,PK = (rho - beta_TFM)/'
                   'Lambda_TFM, alpha_PK(IFP) = (rho - beta_IFP)/Lambda_IFP, rho = 1 - '
                   '1/k_combined per replica'),
        decision=G2_DECISION,
        status=('P2 value with the type-blind beta_TFM, superseded: the governing G2 verdict '
                'is the P3 analysis (tools/tfm_b_p3.py analyze: type-resolved pooled beta_eff '
                f'and Lambda_TFM on {gate_mesh})'),
        reference_alpha_PK_IFP_per_s=g2['reference'])
    g2['explanation'] = (
        ('PASS' if g2['pass'] else 'FAIL') + f': alpha_TFM,PK({gate_mesh}) = {g2["value"]:.2f} '
        f'+- {g2["se"]:.2f} 1/s vs alpha_PK(IFP) = {g2["reference"]:.2f} +- '
        f'{g2["reference_se"]:.2f} 1/s (replica means +- se; {g2["relative_difference"]:+.2%}, '
        f'z = {g2["z"]:.2f}); P2 value with the type-blind beta_TFM, superseded by the P3 '
        'type-resolved G2. Renewal-root diagnostic: ' + rr['explanation'])
    g2['other_meshes'] = {k: pk_test(k) for k in meshes if k not in ('R2', gate_mesh)}
    g2['renewal_root_diagnostic'] = rr
    g2['per_mesh'] = {}
    for key in meshes:
        if key == 'R2':
            continue
        q = primary['meshes'][key]
        g2['per_mesh'][key] = {
            'alpha_TFM_per_s': q.get('alpha_TFM_per_s'),
            'alpha_TFM_sd': meshes[key]['alpha_TFM_per_s'].get('sd'),
            'alpha_TFM_linearized_per_s': q.get('alpha_TFM_linearized_per_s'),
            'alpha_PK_TFM_params_per_s': q['alpha_PK_TFM_params_per_s'],
            'alpha_PK_IFP_per_s': a_p,
            'a_TFM_vs_PK_TFM_params_rel': (q['alpha_TFM_per_s'] / q['alpha_PK_TFM_params_per_s']
                                           - 1.0) if q.get('alpha_TFM_per_s') else None,
            'b_beta_TFM_over_IFP': q['beta_TFM_over_IFP'],
            'b_lambda_TFM_over_IFP': q['lambda_TFM_over_IFP'],
            'c_TFM_vs_PK_IFP_rel': (q['alpha_TFM_per_s'] / a_p - 1.0)
            if q.get('alpha_TFM_per_s') else None,
            'linearized_vs_PK_TFM_params_rel': q['alpha_TFM_linearized_per_s']
            / q['alpha_PK_TFM_params_per_s'] - 1.0,
            'prompt_alpha_diagnostics': q['prompt_alpha']}
    g['G2'] = g2
    # ---------------- G3 diagnostic
    g['G3'] = {'diagnostic_only': True, 'pass': None, 'per_mesh': {}}
    for key in meshes:
        if key == 'R2':
            continue
        q = primary['meshes'][key]
        g['G3']['per_mesh'][key] = {
            'R_total_global': meshes[key]['R_total_global'],
            'R_prompt_global': meshes[key]['R_prompt_global'],
            'R_total_global_rel_error_upper_primary': q['R_total']['R_global_rel_error_upper'],
            'per_element_total_primary': {
                'M0_rel_std_lt_5pct': q['R_total']['per_element_M0_rel_std_lt_cut'],
                'R_rel_error_lt_5pct': q['R_total']['per_element_R_rel_error_lt_cut']},
            'per_element_prompt_primary': {
                'M0_rel_std_lt_5pct': q['R_prompt']['per_element_M0_rel_std_lt_cut'],
                'R_rel_error_lt_5pct': q['R_prompt']['per_element_R_rel_error_lt_cut']}}
    g['G3']['explanation'] = ('R = M0 M2/(2 M1^2) is 1 for a pure exponential; R >> 1 '
                              '(long reflector/pool tail) is expected and is never pass/fail. '
                              'The kernel form is chosen from the fixed-source transfer '
                              'function comparison.')
    # ---------------- G5 decision-4 evidence
    g5 = {'per_mesh': {}, 'rule': 'owner decision 4: add DelayedGroupBornFilter in P3 if the '
                                  'pooled type-blind gap exceeds 2 sigma'}
    bi = agg['beta_IFP']
    for key in meshes:
        if key == 'R2':
            continue
        bt = meshes[key]['beta_TFM_typeblind']
        t = two_sigma_test(bt['mean'], bi['mean'], bt['se'], bi['se'])
        pdb = meshes[key]['beta_TFM_minus_IFP']
        g5['per_mesh'][key] = {
            'beta_TFM_mean': bt['mean'], 'beta_TFM_se': bt['se'],
            'beta_IFP_mean': bi['mean'], 'beta_IFP_se': bi['se'],
            'gap': t['difference'], 'relative_gap': bt['mean'] / bi['mean'] - 1.0,
            'sigma_pooled': t['sigma'], 'gap_over_sigma': t['z'],
            'gap_exceeds_2sigma': not t['pass'],
            'paired': {'mean': pdb.get('mean'), 'se': pdb.get('se'),
                       'z': (pdb['mean'] / pdb['se']) if pdb.get('se') else None}}
    dec = g5['per_mesh'][gate_mesh]['gap_exceeds_2sigma']
    g5['decision_mesh'] = gate_mesh
    g5['gap_exceeds_2sigma'] = dec
    g5['pass'] = None
    g5['statement'] = (
        f'Pooled over {len(recs)} replicas on {gate_mesh}: type-blind beta_TFM - beta_IFP = '
        f'{g5["per_mesh"][gate_mesh]["gap"]:.4e} '
        f'({g5["per_mesh"][gate_mesh]["gap_over_sigma"]:.2f} pooled sigma); the gap '
        + ('EXCEEDS 2 sigma -> P3 adds DelayedGroupBornFilter (owner rule).' if dec else
           'does NOT exceed 2 sigma -> by the owner rule P3 does not need '
           'DelayedGroupBornFilter for beta_eff.'))
    g['G5'] = g5
    # ---------------- G4 neutrality
    g['G4'] = neutrality if neutrality is not None else {
        'pass': False, 'explanation': 'no neutrality manifest given'}
    if fixed_source is not None:
        g['fixed_source_check'] = fixed_source
    g['summary'] = {k: g[k].get('pass') for k in ('G1', 'G2', 'G3', 'G4', 'G5')}
    return g


def neutrality_evidence(manifest_path, run_records: list, primary_sp=None,
                        clean_base_sp=None, primary_rec=None) -> dict:
    """G4: the cited neutrality manifest (path, pass, build) checked against
    the build that produced the replica runs, plus (optional) the seed-1
    replica vs the clean develop-base statepoint: final source_bank bitwise
    identical and k_combined, IFP beta and Lambda within 1e-12 relative."""
    out = {'criterion': 'final source_bank bitwise identical to the clean-base reference '
                        'statepoint and k_combined, IFP beta_eff, Lambda_eff within 1e-12 '
                        'relative, with and without new tallies'}
    ok = True
    if manifest_path:
        mp = Path(manifest_path)
        man = json.loads(mp.read_text())
        built = man.get('openmc_clone', {}).get('commit_sha')
        out['manifest'] = {'path': str(mp.resolve()), 'sha256': _sha256(mp),
                           'pass': man.get('pass'), 'build_commit': built,
                           'written': P.mtime_utc(mp)}
        runs = []
        for info in run_records:
            b = info['openmc_binary']
            lib = (b.get('libopenmc') or {})
            same = (b.get('commit_hash_printed') == built
                    and b.get('mtime', '9') <= out['manifest']['written']
                    and lib.get('mtime', '9') <= out['manifest']['written'])
            runs.append({'run_dir': info['run_dir'], 'commit_printed': b.get('commit_hash_printed'),
                         'binary_sha256': b.get('sha256'), 'binary_mtime': b.get('mtime'),
                         'libopenmc_sha256': lib.get('sha256'), 'libopenmc_mtime': lib.get('mtime'),
                         'same_build_as_manifest': same})
            ok &= same
        out['replica_builds'] = runs
        ok &= bool(man.get('pass'))
    else:
        ok = False
        out['manifest'] = None
    if primary_sp and clean_base_sp:
        out['seed1_vs_clean_base'] = compare_with_clean_base(primary_sp, clean_base_sp,
                                                             primary_rec)
        ok &= out['seed1_vs_clean_base']['pass']
    out['pass'] = bool(ok)
    out['explanation'] = ('PASS: the replica runs used the build of the cited neutrality '
                          'manifest (commit printed, binary and libopenmc older than the '
                          'manifest) and that manifest passed' if ok else
                          'FAIL: see manifest/replica_builds/seed1_vs_clean_base')
    return out


def compare_with_clean_base(sp_path, ref_path, rec) -> dict:
    """Source bank bytes and k/IFP values of a run vs the clean-base reference
    statepoint (I/O; h5py imported lazily)."""
    import h5py

    def ifp_values(f):
        for name in f['tallies']:
            if not name.startswith('tally '):
                continue
            g = f['tallies'][name]
            scores = [s.decode() for s in g['score_bins'][()]]
            if 'ifp-denominator' in scores and int(g['n_filters'][()]) == 0:
                n = int(g['n_realizations'][()])
                res = g['results'][()]
                v = {s: float(res[0, j, 0] / n) for j, s in enumerate(scores)}
                return v
        raise ValueError('no unfiltered IFP tally')
    with h5py.File(sp_path, 'r') as a, h5py.File(ref_path, 'r') as b:
        sa, sb = a['source_bank'], b['source_bank']
        bitwise = (sa.dtype == sb.dtype and sa.shape == sb.shape
                   and sa[()].tobytes() == sb[()].tobytes())
        ka, kb = float(a['k_combined'][0]), float(b['k_combined'][0])
        ia, ib = ifp_values(a), ifp_values(b)
    lam = lambda v, k: v['ifp-time-numerator'] / (v['ifp-denominator'] * k)
    bet = lambda v: v['ifp-beta-numerator'] / v['ifp-denominator']
    rel = {'k_combined': abs(ka / kb - 1.0), 'lambda_eff': abs(lam(ia, ka) / lam(ib, kb) - 1.0),
           'beta_eff': abs(bet(ia) / bet(ib) - 1.0)}
    return {'statepoint': str(sp_path), 'reference': str(ref_path),
            'reference_sha256': _sha256(ref_path), 'source_bank_bitwise_identical': bitwise,
            'relative_differences': rel, 'tolerance': 1e-12,
            'pass': bool(bitwise and all(v <= 1e-12 for v in rel.values()))}


def _fmt(x, f='{:.5g}'):
    if x is None:
        return '-'
    if isinstance(x, bool):
        return 'PASS' if x else 'FAIL'
    return f.format(x)


def analysis_markdown(recs, agg, gts, primary_seed=1) -> str:
    L = ['# TFM-B P2 analysis (generated by tools/tfm_b.py analyze)', '',
         f'Replicas: {len(recs)} (seeds {", ".join(str(r["seed"]) for r in recs)}). '
         'sd = replica sample std (single-run sigma), se = sd/sqrt(R).', '',
         '## Per-replica values', '',
         '| seed | k_combined | k_TFM(A) | k_TFM(R1) | Lambda_IFP [s] | Lambda_TFM A | '
         'Lambda_TFM R1 | Lambda_TFM R2 | Lambda_fwd | Lambda_p_hat | beta_IFP | beta_TFM A | '
         'beta_TFM R1 | alpha_TFM A | alpha_TFM R1 | alpha_PK(IFP) | R_total A | R_total R1 |',
         '|' + '---|' * 18]
    for r in recs:
        m = r['meshes']
        g = lambda key, q: m.get(key, {}).get(q)
        rr = lambda key: m.get(key, {}).get('R_total', {}).get('R_global')
        L.append('| ' + ' | '.join([
            str(r['seed']), _fmt(r['k_combined'], '{:.6f}'), _fmt(g('A', 'k_TFM'), '{:.6f}'),
            _fmt(g('R1', 'k_TFM'), '{:.6f}'), _fmt(r['lambda_IFP_s'], '{:.4e}'),
            _fmt(g('A', 'lambda_TFM_s'), '{:.4e}'), _fmt(g('R1', 'lambda_TFM_s'), '{:.4e}'),
            _fmt(g('R2', 'lambda_TFM_s'), '{:.4e}'), _fmt(g('A', 'lambda_fwd_s'), '{:.4e}'),
            _fmt(r['lambda_p_hat_s'], '{:.4e}'), _fmt(r['beta_IFP'], '{:.5f}'),
            _fmt(g('A', 'beta_TFM_typeblind'), '{:.5f}'),
            _fmt(g('R1', 'beta_TFM_typeblind'), '{:.5f}'),
            _fmt(g('A', 'alpha_TFM_per_s'), '{:.1f}'), _fmt(g('R1', 'alpha_TFM_per_s'), '{:.1f}'),
            _fmt(r['alpha_PK_IFP_per_s'], '{:.1f}'), _fmt(rr('A'), '{:.3f}'),
            _fmt(rr('R1'), '{:.3f}')]) + ' |')
    L += ['', '## Replica aggregates', '', '| quantity | mesh | mean | sd | se |', '|---|---|---|---|---|']
    for k in ('k_combined', 'lambda_IFP_s', 'beta_IFP', 'alpha_PK_IFP_per_s', 'lambda_p_hat_s'):
        a = agg[k]
        L.append(f'| {k} | - | {_fmt(a.get("mean"))} | {_fmt(a.get("sd"))} | {_fmt(a.get("se"))} |')
    for key, d in agg['meshes'].items():
        for k, a in d.items():
            if a.get('n'):
                L.append(f'| {k} | {key} | {_fmt(a.get("mean"))} | {_fmt(a.get("sd"))} | '
                         f'{_fmt(a.get("se"))} |')
    L += ['', '## Gates', '', '| gate | value | reference | sigma | criterion | result |',
          '|---|---|---|---|---|---|']
    g1, g2 = gts['G1'], gts['G2']
    L.append(f'| G1 primary | {_fmt(g1["value"])} | {_fmt(g1["reference"])} | {_fmt(g1["sigma"])} '
             f'| {g1["criterion"]} | {_fmt(g1["primary_pass"])} |')
    ref = g1.get('refinement_R2_vs_R1')
    if ref:
        L.append(f'| G1 refinement | {_fmt(ref["value_R2"])} | {_fmt(ref["value_R1"])} | '
                 f'- | {ref["criterion"]}; change {ref["relative_change"]:+.3%} | '
                 f'{_fmt(ref["pass"])} |')
    dm = g1['diagnostics']['replica_mean_test']
    L.append(f'| G1 diag replica-mean | {_fmt(dm["value"])} | {_fmt(dm["reference"])} | '
             f'{_fmt(dm["sigma"])} | {dm["criterion"]} (se) | {_fmt(dm["pass"])} |')
    pt = g1['diagnostics']['paired_test']
    if pt:
        L.append(f'| G1 diag paired | {_fmt(pt["mean_difference"])} | 0 | {_fmt(pt["se"])} | '
                 f'{pt["criterion"]} | {_fmt(pt["pass"])} |')
    L.append(f'| G2 secondary (P2, superseded by P3) | {_fmt(g2.get("value"))} | '
             f'{_fmt(g2["reference_alpha_PK_IFP_per_s"])} | {_fmt(g2.get("sigma"))} | '
             f'{g2["criterion"]} (z = {_fmt(g2.get("z"), "{:.2f}")}) | {_fmt(g2["pass"])} |')
    for key, d in g2.get('other_meshes', {}).items():
        L.append(f'| G2 diag mesh {key} | {_fmt(d["value"])} | {_fmt(d["reference"])} | '
                 f'{_fmt(d["sigma"])} | same criterion (z = {_fmt(d["z"], "{:.2f}")}) | '
                 f'{_fmt(d["pass"])} |')
    rr = g2['renewal_root_diagnostic']
    L.append(f'| G2 diag renewal root | {_fmt(rr.get("value"))} | '
             f'{_fmt(rr["alpha_PK_IFP_primary_per_s"])} | {_fmt(rr.get("sigma"))} | '
             'elementwise-exponential root, diagnostic only | - |')
    for key, d in gts['G3']['per_mesh'].items():
        L.append(f'| G3 diag R_total {key} | {_fmt(d["R_total_global"].get("mean"))} | 1 '
                 f'(exponential) | {_fmt(d["R_total_global"].get("sd"))} | diagnostic only | - |')
    g5 = gts['G5']
    for key, d in g5['per_mesh'].items():
        L.append(f'| G5 beta gap {key} | {_fmt(d["beta_TFM_mean"])} | {_fmt(d["beta_IFP_mean"])} '
                 f'| {_fmt(d["sigma_pooled"])} | gap/sigma = {_fmt(d["gap_over_sigma"])}; '
                 f'> 2 sigma? | {"EXCEEDS" if d["gap_exceeds_2sigma"] else "within"} |')
    L.append(f'| G4 neutrality | - | - | - | {gts["G4"].get("criterion", "")} | '
             f'{_fmt(gts["G4"].get("pass"))} |')
    L += ['', '### Explanations', '', f'- G1: {g1["explanation"]}'
          + (f' Refinement: {ref["decision"]}.' if ref else ''),
          f'- G2: {g2.get("explanation", "")}', f'- G3: {gts["G3"]["explanation"]}',
          f'- G5: {g5["statement"]}', f'- G4: {gts["G4"].get("explanation", "")}', '']
    L += [f'### G2 per mesh (seed {primary_seed} values)', '',
          '| mesh | alpha_TFM | alpha_TFM linearized | alpha_PK(TFM params) | alpha_PK(IFP) | '
          'TFM vs PK(TFM) | beta_TFM/beta_IFP | Lambda_TFM/Lambda_IFP | max T_p [s] | pole [1/s] |',
          '|' + '---|' * 10]
    for key, d in g2['per_mesh'].items():
        pa = d['prompt_alpha_diagnostics']
        L.append('| ' + ' | '.join([key, _fmt(d['alpha_TFM_per_s'], '{:.2f}'),
                                    _fmt(d['alpha_TFM_linearized_per_s'], '{:.2f}'),
                                    _fmt(d['alpha_PK_TFM_params_per_s'], '{:.2f}'),
                                    _fmt(d['alpha_PK_IFP_per_s'], '{:.2f}'),
                                    _fmt(d['a_TFM_vs_PK_TFM_params_rel'], '{:+.4f}'),
                                    _fmt(d['b_beta_TFM_over_IFP'], '{:.4f}'),
                                    _fmt(d['b_lambda_TFM_over_IFP'], '{:.4f}'),
                                    _fmt(pa['T_max_s'], '{:.3e}'),
                                    _fmt(pa['pole_per_s'], '{:.1f}')]) + ' |')
    L.append('')
    ea = g1['diagnostics']['exchange_mesh_A_bias']
    L += ['### Exchange-mesh (8x8x4) discretization bias (not gated)', '',
          f'Lambda_TFM(A)/Lambda_IFP - 1 = {ea["relative_bias_primary"]:+.4f} (seed '
          f'{primary_seed}), replica mean '
          f'{ea["relative_bias_replica_mean"]:+.4f}.', '']
    return '\n'.join(L) + '\n'


def analyze(exports, out_dir, primary_seed=1, neutrality_manifest=None,
            clean_base_statepoint=None, fixed_source=None, with_gates=True) -> Path:
    """Per-replica quantities, replica aggregates and (with_gates) the gates
    G1..G5 -> analysis.json (last), analysis.md, gates.json."""
    out_dir = Path(out_dir)
    _refuse_existing(out_dir, ('analysis.json', 'analysis.md', 'gates.json'))
    recs, mans = [], []
    for e in exports:
        arrays, man = load_export(e)
        man['_export_dir'] = str(Path(e).resolve())
        rec = replica_quantities(arrays, man)
        rec['export_manifest_sha256'] = _sha256(Path(e) / MANIFEST)
        recs.append(rec)
        mans.append(man)
    seeds = [r['seed'] for r in recs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'replicas must have distinct seeds: {seeds}')
    order = np.argsort(seeds)
    recs = [recs[i] for i in order]
    mans = [mans[i] for i in order]
    elem_r = {}
    for key in sorted({k for r in recs for k in r['meshes'] if '_R_elem' in r['meshes'][k]}):
        have = [r['meshes'][key]['_R_elem'] for r in recs if key in r['meshes']]
        elem_r[key] = {kind: replica_elementwise_r([h[kind] for h in have],
                                                   [h['M0'] for h in have],
                                                   [h['M0_rel_std'] for h in have])
                       for kind in ('total', 'prompt')}
    for r in recs:
        for q in r['meshes'].values():
            q.pop('_R_elem', None)
    if primary_seed not in seeds:
        raise ValueError(f'primary seed {primary_seed} not among {seeds}')
    primary = recs[[r['seed'] for r in recs].index(primary_seed)]
    pman = mans[[r['seed'] for r in recs].index(primary_seed)]
    agg = aggregate_replicas(recs)
    if not with_gates:
        result = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE,
                  'task': TASK, 'kind': 'analysis (no gates: sensitivity)',
                  'generation_date': _now(),
                  'exports': [{'dir': m['_export_dir'], 'seed': r['seed'],
                               'manifest_sha256': r['export_manifest_sha256'],
                               'statepoint_sha256': r['statepoint_sha256'],
                               'meshes': m['meshes']} for m, r in zip(mans, recs)],
                  'replicas': recs, 'aggregates': agg, 'per_element_R_replicas': elem_r,
                  'tool': _tool_record()}
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(out_dir / 'analysis.json', _dumps(result))
        return out_dir / 'analysis.json'
    run_infos = [json.loads(Path(m['run_info']['path']).read_text()) for m in mans]
    neutral = neutrality_evidence(neutrality_manifest, run_infos,
                                  primary_sp=pman['statepoint'],
                                  clean_base_sp=clean_base_statepoint, primary_rec=primary)
    fs = None
    if fixed_source:
        fsj = json.loads(Path(fixed_source).read_text())
        fs = {'path': str(Path(fixed_source).resolve()), 'sha256': _sha256(fixed_source),
              'summary': fsj.get('summary')}
    gts = gates(recs, agg, primary, neutral, fs)
    for key, d in elem_r.items():
        if key in gts['G3']['per_mesh']:
            gts['G3']['per_mesh'][key]['per_element_replica_spread'] = d
    result = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
              'kind': 'analysis', 'generation_date': _now(),
              'exports': [{'dir': m['_export_dir'], 'seed': r['seed'],
                           'manifest_sha256': r['export_manifest_sha256'],
                           'statepoint_sha256': r['statepoint_sha256']}
                          for m, r in zip(mans, recs)],
              'primary_seed': primary_seed, 'replicas': recs, 'aggregates': agg,
              'gates_summary': gts['summary'],
              'definitions': {
                  'k_TFM': 'Perron root of G0 = M0 diag(1/s) on active bins (equals sum(M0) '
                           'when s = rowsum(M0)/sum(M0); identity reported)',
                  'lambda_TFM': 'psi_dag . rowsum(M1) / (k_TFM psi_dag . rowsum(M0)), psi_dag '
                                'left Perron vector of G0 (total nu)',
                  'lambda_fwd': 'sum(M1)/(k_TFM sum(M0))',
                  'lambda_IFP': 'ifp-time-numerator/(ifp-denominator k_combined)',
                  'beta_IFP': 'ifp-beta-numerator/ifp-denominator',
                  'lambda_p_hat': 'sum(inverse-velocity)/sum(nu-fission track-length) (A)',
                  'beta_TFM_typeblind': 'psi_dag . rowsum(sum_i D_i) / psi_dag . rowsum(M0)',
                  'alpha_TFM': 'root of rho_dom(G0p ./ (1 + alpha T_p)) = 1, T_p = M1p/M0p '
                               'elementwise, bracket (-0.99/max T_p, 0] or positive side',
                  'alpha_TFM_linearized': '(k_p - 1)/T_imp, T_imp = psi_p^T (G0p o T_p) '
                                          'phi_p/(k_p psi_p^T phi_p) (diagnostic)',
                  'alpha_PK_IFP': '(rho - beta_IFP)/Lambda_IFP, rho = 1 - 1/k_combined',
                  'alpha_PK_TFM_params': '(rho_TFM - beta_TFM)/Lambda_TFM, rho_TFM = 1 - '
                                         '1/k_TFM',
                  'R': 'M0 M2/(2 M1^2) (1 for a pure exponential)',
                  'sigma': 'replica sample std (ddof = 1) = single-run sigma; se = sd/sqrt(R)'},
              'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_dir / 'gates.json', _dumps(gts))
    _write_atomic(out_dir / 'analysis.md', analysis_markdown(recs, agg, gts, primary_seed))
    _write_atomic(out_dir / 'analysis.json', _dumps(result))   # completion marker, last
    return out_dir / 'analysis.json'


# ------------------------------------------------------- fixed-source check

FS_TALLIES = {
    # name -> (id, filters, scores, estimator)
    'fs_time_elem': (31, ('MeshBorn', 'Mesh', 'TimeA'), ('nu-fission',), 'collision'),
    'fs_mom_elem': (32, ('MeshBorn', 'Mesh', 'LifetimeMoment'), ('nu-fission',), 'collision'),
    'fs_time_glob': (33, ('TimeB',), ('nu-fission',), 'collision'),
    'fs_mom_glob': (34, ('LifetimeMoment',), ('nu-fission',), 'collision'),
    'fs_time_mom': (35, ('TimeB', 'LifetimeMoment'), ('nu-fission',), 'collision'),
    'fs_nxn': (36, (), ('(n,2n)', '(n,3n)', '(n,4n)'), 'collision'),
}
_FS_EXPORT = {
    'fs_time_elem': ('A', ('b', 'd', 'j'), ('d', 'b', 'j')),
    'fs_mom_elem': ('M', ('b', 'd', 'm'), ('m', 'd', 'b')),
    'fs_time_glob': ('hB', ('j',), ('j',)),
    'fs_mom_glob': ('Mg', ('m',), ('m',)),
    'fs_time_mom': ('TM', ('j', 'm'), ('m', 'j')),
}


def time_edges(lo_decade: int, hi_decade: int, per_decade: int) -> np.ndarray:
    """[0, 10^lo, ..., 10^hi] with per_decade log-spaced points per decade."""
    n = (hi_decade - lo_decade) * per_decade + 1
    return np.concatenate([[0.0], np.logspace(lo_decade, hi_decade, n)])


def fixed_source_spec(export_manifest: dict, edges_a, edges_b, particles, batches) -> dict:
    mesh = dict(export_manifest['meshes']['A'])
    tallies = {}
    for name, (tid, kinds, scores, est) in FS_TALLIES.items():
        filters = []
        for kind in kinds:
            if kind in ('MeshBorn', 'Mesh'):
                filters.append({'type': kind, 'id': MESH_FILTER_IDS['A'][kind == 'Mesh'],
                                'mesh': 'A', 'n_bins': mesh['n_bins']})
            elif kind == 'LifetimeMoment':
                filters.append({'type': kind, 'id': LM_FILTER_ID, 'order': MOMENT_ORDER})
            else:
                e = edges_a if kind == 'TimeA' else edges_b
                filters.append({'type': 'Time', 'id': TIME_A_FILTER_ID if kind == 'TimeA'
                                else TIME_B_FILTER_ID, 'edges': [float(x) for x in e]})
        tallies[name] = {'id': tid, 'filters': filters, 'scores': list(scores),
                         'estimator_xml': est, 'estimator_expected': est}
    spec = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
            'kind': 'fixed source', 'deck_dir': export_manifest['deck_dir'],
            'deck_sha256': export_manifest['deck_sha256'],
            'deck_sha256_definition': DECK_SHA_DEFINITION,
            'meshes': {'A': mesh}, 'tallies': tallies,
            'settings_changes': {'run_mode': 'fixed source', 'particles': int(particles),
                                 'batches': int(batches), 'inactive': 'removed',
                                 'source': 'file source.h5 (t = 0 sites)',
                                 'create_fission_neutrons': 'false',
                                 'output/tallies': 'false',
                                 'kept': 'deck temperature_* and resonance_scattering'},
            'time_edges': {'A': [float(x) for x in edges_a], 'B': [float(x) for x in edges_b]},
            'score_semantics': SCORE_SEMANTICS,
            'normalization_basis': 'per source particle (fixed source); source = converged '
                                   'eigenvalue fission sites with time = 0, so M[d, b] = s_b '
                                   'G[d, b] as in eigenvalue mode'}
    spec['tally_memory'] = tally_layout(spec)
    return spec


def fixed_source_generate(export_dir, out_dir, particles=100000, batches=20,
                          per_decade_a=10, per_decade_b=40) -> Path:
    """Fixed-source run directory from an eigenvalue export: source.h5 =
    the export statepoint's final source bank with time = 0 and every other
    site field preserved (openmc.write_source_file), deck geometry/materials,
    settings = deck with run_mode 'fixed source', file source,
    create_fission_neutrons false (temperature/resonance settings kept), and
    the collision-estimator tallies of addendum D.4."""
    import h5py
    import openmc
    export_dir, out_dir = Path(export_dir), Path(out_dir)
    _refuse_existing(out_dir, (*RUN_INPUTS, SPEC, 'source.h5'))
    _, man = load_export(export_dir)
    sp_path = Path(man['statepoint'])
    if _sha256(sp_path) != man['statepoint_sha256']:
        raise ValueError(f'{sp_path} changed since the export')
    deck = Path(man['deck_dir'])
    if deck_sha256(deck) != man['deck_sha256']:
        raise ValueError(f'deck {deck} changed since the export')
    ea = time_edges(-8, -1, per_decade_a)
    eb = time_edges(-9, -1, per_decade_b)
    spec = fixed_source_spec(man, ea, eb, particles, batches)
    with h5py.File(sp_path, 'r') as f:
        bank = f['source_bank'][()]
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [openmc.SourceParticle(r=tuple(s['r']), u=tuple(s['u']), E=float(s['E']), time=0.0,
                                   wgt=float(s['wgt']), delayed_group=int(s['delayed_group']),
                                   surf_id=int(s['surf_id']), particle=int(s['particle']))
             for s in bank]
    tmp_src = out_dir / 'source.h5.partial'
    openmc.write_source_file(parts, tmp_src)
    with h5py.File(tmp_src, 'r') as f:
        attrs = {k: (v.tolist() if hasattr(v, 'tolist') else
                     v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        back = f['source_bank'][()]
    if 'version' not in attrs:
        tmp_src.unlink()
        raise ValueError('source.h5 lacks the version attribute')
    same = {fld: bool(np.array_equal(back[fld], bank[fld])) for fld in bank.dtype.names
            if fld != 'time'}
    if not all(same.values()) or np.any(back['time'] != 0.0) or len(back) != len(bank):
        tmp_src.unlink()
        raise ValueError(f'source.h5 does not preserve the bank: {same}')
    for name in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / name, out_dir / name)
    src_el = openmc.FileSource('source.h5').to_xml_element()
    src = ET.fromstring(_xml_tostring(src_el))
    # OpenMC's FileSource resolves the path against the Python cwd; the run
    # executes with cwd = out_dir, so name the file relative to it
    if src.get('file') is not None:
        src.set('file', 'source.h5')
    elif src.find('file') is not None:
        src.find('file').text = 'source.h5'
    else:
        raise ValueError('cannot locate the file name in the FileSource XML element')
    _write_settings(deck / 'settings.xml', out_dir / 'settings.xml',
                    {'run_mode': 'fixed source', 'particles': int(particles),
                     'batches': int(batches), 'create_fission_neutrons': 'false'},
                    remove=('inactive',), replace={'source': src})
    _, tallies = build_tallies(spec)
    tallies.export_to_xml(str(out_dir / 'tallies.xml'))
    tmp_src.replace(out_dir / 'source.h5')
    spec['source_file'] = {'path': str((out_dir / 'source.h5').resolve()),
                           'sha256': _sha256(out_dir / 'source.h5'), 'n_sites': int(len(bank)),
                           'from_statepoint': str(sp_path), 'statepoint_sha256':
                           man['statepoint_sha256'], 'attrs': attrs,
                           'fields_preserved': same, 'time': 'all 0.0',
                           'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0))}
    spec['eigen_export'] = {'dir': str(export_dir.resolve()),
                            'manifest_sha256': _sha256(export_dir / MANIFEST)}
    spec['inputs_sha256'] = {n: _sha256(out_dir / n) for n in RUN_INPUTS}
    spec['generated'] = _now()
    _write_atomic(out_dir / SPEC, _dumps(spec))
    return out_dir / SPEC


def _xml_tostring(el) -> bytes:
    """Serialize an lxml or ElementTree element (OpenMC may use either)."""
    try:
        import lxml.etree as LET
        if isinstance(el, LET._Element):
            return LET.tostring(el)
    except ImportError:
        pass
    return ET.tostring(el)


def binned_transfer_function(counts, edges, omega) -> np.ndarray:
    """F_hat(omega) = sum_j A_j (exp(-i w t_j) - exp(-i w t_j+1)) /
    (i w (t_j+1 - t_j)) / sum_j A_j: the transform (convention exp(+i w t), a
    delay t multiplies by exp(-i w t)) of the histogram with uniform density
    inside each bin. F_hat(0) = 1."""
    a = np.asarray(counts, dtype=float)
    e = np.asarray(edges, dtype=float)
    w = np.asarray(omega, dtype=float)[:, None]
    tot = a.sum()
    if not tot > 0:
        raise ValueError('empty time distribution')
    lo, hi = e[:-1][None, :], e[1:][None, :]
    num = np.exp(-1j * w * lo) - np.exp(-1j * w * hi)
    den = 1j * w * (hi - lo)
    with np.errstate(invalid='ignore', divide='ignore'):
        f = np.where(np.abs(w * (hi - lo)) > 1e-8, num / den,
                     np.exp(-1j * w * 0.5 * (lo + hi)))
    return (f * a[None, :]).sum(axis=1) / tot


def exponential_kernel(omega, m0, m1) -> np.ndarray:
    """1/(1 + i w T), T = M1/M0."""
    return 1.0 / (1.0 + 1j * np.asarray(omega) * (m1 / m0))


def gamma_kernel(omega, m0, m1, m2) -> np.ndarray:
    """Moment-matched gamma (1 + i w theta)^(-kappa): kappa = M1^2/(M0 M2 - M1^2),
    theta = (M0 M2 - M1^2)/(M0 M1)."""
    var = m0 * m2 - m1 ** 2
    if not var > 0:
        raise ValueError('non-positive variance: gamma kernel undefined')
    kappa, theta = m1 ** 2 / var, var / (m0 * m1)
    return (1.0 + 1j * np.asarray(omega) * theta) ** (-kappa)


def kernel_errors(omega, f_hat, f_model) -> dict:
    err = np.abs(f_model - f_hat) / np.abs(f_hat)
    i = int(np.argmax(err))
    return {'max_complex_rel_error': float(err[i]), 'omega_at_max': float(omega[i]),
            'error_at_omega_max_grid': float(err[-1]), 'omega_max_grid': float(omega[-1])}


def containment(a, edges, m0, m1, m2, rtol=1e-10) -> dict:
    """Exact bounds for source-born histories with tau = t in [t_lo, t_hi):
    sum_j A_j t_lo,j <= M1 <= sum_j A_j t_hi,j, the t^2 analogue, and
    sum_j A_j = M0 (rtol). a: (..., n_time); m*: (...). Violations are
    relative to M_n; the worst is reported."""
    a = np.asarray(a, dtype=float)
    e = np.asarray(edges, dtype=float)
    lo, hi = e[:-1], e[1:]
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))
    s0 = a.sum(axis=-1)
    l1, h1 = (a * lo).sum(axis=-1), (a * hi).sum(axis=-1)
    l2, h2 = (a * lo ** 2).sum(axis=-1), (a * hi ** 2).sum(axis=-1)
    nz = m0 > 0
    sc = lambda x: np.where(nz, x, 1.0)
    v = {'sum_A_vs_M0_max_rel': float(np.max(np.abs(s0 - m0)[nz] / m0[nz])) if nz.any() else 0.0,
         'M1_below_lower_max_rel': float(np.max(np.where(nz, (l1 - m1) / sc(m1), -np.inf))),
         'M1_above_upper_max_rel': float(np.max(np.where(nz, (m1 - h1) / sc(m1), -np.inf))),
         'M2_below_lower_max_rel': float(np.max(np.where(nz, (l2 - m2) / sc(m2), -np.inf))),
         'M2_above_upper_max_rel': float(np.max(np.where(nz, (m2 - h2) / sc(m2), -np.inf))),
         'n_nonzero': int(np.count_nonzero(nz)),
         'zero_M0_with_nonzero_A': int(np.count_nonzero(~nz & (s0 != 0)))}
    v['worst_violation_rel'] = max(v['M1_below_lower_max_rel'], v['M1_above_upper_max_rel'],
                                   v['M2_below_lower_max_rel'], v['M2_above_upper_max_rel'])
    v['pass'] = bool(v['sum_A_vs_M0_max_rel'] <= rtol and v['worst_violation_rel'] <= rtol
                     and v['zero_M0_with_nonzero_A'] == 0)
    return v


def fixed_source_analyze(run_dir, exports, out_dir, omega_points=201) -> Path:
    """Containment, eigenvalue consistency and kernel adequacy of a fixed-
    source run; writes fixed_source_kernel.npz (binned reference kernel) and
    fixed_source_check.json (last)."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    _refuse_existing(out_dir, ('fixed_source_check.json', 'fixed_source_kernel.npz',
                               'fixed_source_check.md'))
    info, spec, sp_path, sp_sha = _load_run_record(run_dir)
    if spec.get('kind') != 'fixed source':
        raise ValueError(f'{run_dir} is not a fixed-source tfm_b run')
    meta, raw, reader, _ = read_statepoint(sp_path, spec)
    if info['openmc_binary']['version'] != meta['openmc_version']:
        raise ValueError('run binary version differs from the statepoint')
    ea, eb = np.asarray(spec['time_edges']['A']), np.asarray(spec['time_edges']['B'])
    n = spec['meshes']['A']['n_bins']
    sizes = {'b': n, 'd': n, 'm': N_MOMENTS, 'j': None}
    arr = {}
    for name, (stem, src, dst) in _FS_EXPORT.items():
        sz = dict(sizes, j=(len(ea) - 1) if name == 'fs_time_elem' else (len(eb) - 1))
        for stat in ('mean', 'std'):
            arr[f'{stem}_{stat}'] = flat_to_array(raw[name]['nu-fission'][stat], src, dst, sz)
        idx = flat_index(src, dst, sz)
        for stat in ('mean', 'std'):
            flat = raw[name]['nu-fission'][stat]
            rebuilt = np.full(flat.shape, np.nan)
            rebuilt[idx.ravel()] = arr[f'{stem}_{stat}'].ravel()
            if not np.array_equal(rebuilt, flat):
                raise ValueError(f'{name}: layout mapping check failed')
    nxn = {s: float(raw['fs_nxn'][s]['mean'][0]) for s in FS_TALLIES['fs_nxn'][2]}
    nxn_std = {s: float(raw['fs_nxn'][s]['std'][0]) for s in FS_TALLIES['fs_nxn'][2]}
    A, M, hB, Mg, TM = arr['A_mean'], arr['M_mean'], arr['hB_mean'], arr['Mg_mean'], arr['TM_mean']
    res = {'statepoint': str(sp_path), 'statepoint_sha256': sp_sha, 'statepoint_metadata': meta,
           'run_info': {'path': str(run_dir / RUN_INFO), 'sha256': _sha256(run_dir / RUN_INFO)},
           'openmc_run_binary': info['openmc_binary'], 'spec_sha256': _sha256(run_dir / SPEC),
           'source_file': spec['source_file'], 'reader_cross_check_max_abs_diff': reader}
    histories = meta['n_particles'] * meta['n_batches']
    res['histories'] = histories
    # (1) containment
    res['containment'] = {
        'per_element_edges_A': containment(A, ea, M[0], M[1], M[2]),
        'global_edges_B': containment(hB, eb, Mg[0], Mg[1], Mg[2])}
    lo, hi = eb[:-1], eb[1:]
    tb = {'TM0_vs_hist_max_rel': float(np.max(np.abs(TM[0] - hB)[hB > 0] / hB[hB > 0])),
          'M1_below_lower_max_rel': float(np.max(np.where(hB > 0, (hB * lo - TM[1])
                                                          / np.where(hB > 0, TM[1], 1), -np.inf))),
          'M1_above_upper_max_rel': float(np.max(np.where(hB > 0, (TM[1] - hB * hi)
                                                          / np.where(hB > 0, TM[1], 1), -np.inf))),
          'deficit_below_lower_bound_abs': float(np.sum(np.maximum(hB * lo - TM[1], 0.0))),
          'n_bins_below_lower_bound': int(np.count_nonzero(hB * lo - TM[1] > 1e-12 * np.abs(TM[1]))),
          'note': 'per time bin j: A_j t_lo,j <= sum over events in j of tau <= A_j t_hi,j; '
                  'an (n,xn) secondary has tau < t and can only push M1 below the lower bound'}
    res['containment']['per_time_bin_edges_B'] = tb
    res['containment']['secondaries'] = {
        'reaction_rates_per_source_neutron': nxn, 'std': nxn_std,
        'secondary_neutrons_per_source_neutron': nxn['(n,2n)'] + 2 * nxn['(n,3n)']
        + 3 * nxn['(n,4n)'],
        'note': '(n,xn) secondaries restart p.lifetime() but not p.time(); their production '
                'enters M_n with tau < t'}
    res['containment']['sum_A_over_M0_global_edges_A'] = float(A.sum() / M[0].sum())
    res['containment']['pass'] = bool(res['containment']['per_element_edges_A']['pass']
                                      and res['containment']['global_edges_B']['pass'])
    # (2) eigenvalue consistency
    recs = []
    for e in exports:
        a2, m2 = load_export(e)
        recs.append((int(m2['statepoint_metadata']['seed']), a2))
    recs.sort(key=lambda x: x[0])
    s1 = [a for s, a in recs if s == 1]
    ref = s1[0] if s1 else recs[0][1]
    em0 = ref['nu_fission_mom_mean'][0]
    hot = np.unravel_index(int(np.argmax(em0)), em0.shape)
    eig_glob = [float(a['nu_fission_mom_mean'][1].sum() / a['nu_fission_mom_mean'][0].sum())
                for _, a in recs]
    eig_hot = [float(a['nu_fission_mom_mean'][1][hot] / a['nu_fission_mom_mean'][0][hot])
               for _, a in recs]
    eig_glob2 = [float(a['nu_fission_mom_mean'][2].sum() / a['nu_fission_mom_mean'][0].sum())
                 for _, a in recs]

    def ratio_sigma(n1, s1_, n0, s0_):
        return abs(n1 / n0) * math.sqrt((s1_ / n1) ** 2 + (s0_ / n0) ** 2)
    Ms = arr['M_std']
    t_fs = float(M[1].sum() / M[0].sum())
    t_fs_sig = ratio_sigma(M[1].sum(), math.sqrt(np.sum(Ms[1] ** 2)), M[0].sum(),
                           math.sqrt(np.sum(Ms[0] ** 2)))
    t_fs_hot = float(M[1][hot] / M[0][hot])
    t_fs_hot_sig = ratio_sigma(M[1][hot], Ms[1][hot], M[0][hot], Ms[0][hot])
    ag, ah = aggregate(eig_glob), aggregate(eig_hot)
    cons = {}
    for label, tv, ts, ae in (('global', t_fs, t_fs_sig, ag), ('dominant_element', t_fs_hot,
                                                                t_fs_hot_sig, ah)):
        t_mean = two_sigma_test(tv, ae['mean'], ts, ae['se'])
        t_one = two_sigma_test(tv, ae['values'][0], ts, ae['sd'])
        cons[label] = {'T_fixed_source_s': tv, 'sigma_fixed_source_upper': ts,
                       'T_eigen_replicas': ae, 'vs_replica_mean_se': t_mean,
                       'vs_seed1_sd': t_one}
    cons['dominant_element_index'] = {'dest': int(hot[0]), 'born': int(hot[1]),
                                      'M0_share_eigen_seed1': float(em0[hot] / em0.sum())}
    t2_fs = float(M[2].sum() / M[0].sum())
    t2_sig = ratio_sigma(M[2].sum(), math.sqrt(np.sum(Ms[2] ** 2)), M[0].sum(),
                         math.sqrt(np.sum(Ms[0] ** 2)))
    a2 = aggregate(eig_glob2)
    cons['second_moment_global'] = {
        'fixed_source_M2_over_M0_s2': t2_fs, 'sigma_fixed_source_upper': t2_sig,
        'eigen_replicas_M2_over_M0_s2': a2,
        'vs_replica_mean_se': two_sigma_test(t2_fs, a2['mean'], t2_sig, a2['se']),
        'vs_seed1_sd': two_sigma_test(t2_fs, a2['values'][0], t2_sig, a2['sd']),
        'note': 'diagnostic (not in pass): the second moment weights the long tail'}
    cons['sum_M0_fixed_source'] = float(M[0].sum())
    cons['sum_M0_eigen_replicas'] = aggregate([float(a['nu_fission_mom_mean'][0].sum())
                                               for _, a in recs])
    cons['pass'] = bool(cons['global']['vs_replica_mean_se']['pass']
                        and cons['dominant_element']['vs_replica_mean_se']['pass'])
    cons['note'] = ('fixed-source sigmas: uncorrelated propagation of the M0/M1 tally sigmas '
                    '(upper bound); eigenvalue: replica spread')
    res['eigenvalue_consistency'] = cons
    # (3) kernel adequacy
    omega = np.logspace(-1, 4, int(omega_points))
    fh_g = binned_transfer_function(hB, eb, omega)
    kad = {'omega_grid': {'min': float(omega[0]), 'max': float(omega[-1]), 'n': int(omega.size),
                          'spacing': 'log'},
           'convention': FS_CONVENTION}
    gl = {'exponential': kernel_errors(omega, fh_g, exponential_kernel(omega, Mg[0], Mg[1])),
          'gamma': kernel_errors(omega, fh_g, gamma_kernel(omega, Mg[0], Mg[1], Mg[2])),
          'moments': {'M0': float(Mg[0]), 'T_s': float(Mg[1] / Mg[0]),
                      'R': float(Mg[0] * Mg[2] / (2 * Mg[1] ** 2))}}
    fh_ga = binned_transfer_function(A.sum(axis=(0, 1)), ea, omega)
    gl['binning_error_estimate_edges_A_vs_B'] = float(np.max(np.abs(fh_ga - fh_g) / np.abs(fh_g)))
    kad['global_edges_B'] = gl
    fh_h = binned_transfer_function(A[hot], ea, omega)
    kad['dominant_element_edges_A'] = {
        'index': cons['dominant_element_index'],
        'exponential': kernel_errors(omega, fh_h, exponential_kernel(omega, M[0][hot], M[1][hot])),
        'gamma': kernel_errors(omega, fh_h, gamma_kernel(omega, M[0][hot], M[1][hot], M[2][hot])),
        'moments': {'T_s': float(M[1][hot] / M[0][hot]),
                    'R': float(M[0][hot] * M[2][hot] / (2 * M[1][hot] ** 2))}}
    share = M[0] / M[0].sum()
    big = np.argwhere(share > 0.005)
    rows = []
    for d, b in big:
        fh = binned_transfer_function(A[d, b], ea, omega)
        rows.append({'dest': int(d), 'born': int(b), 'M0_share': float(share[d, b]),
                     'exp_max_err': kernel_errors(omega, fh, exponential_kernel(
                         omega, M[0][d, b], M[1][d, b]))['max_complex_rel_error'],
                     'gamma_max_err': kernel_errors(omega, fh, gamma_kernel(
                         omega, M[0][d, b], M[1][d, b], M[2][d, b]))['max_complex_rel_error']})
    rows.sort(key=lambda r: -r['M0_share'])
    w = np.array([r['M0_share'] for r in rows])
    kad['elements_share_gt_0p5pct'] = {
        'n': len(rows), 'production_share': float(w.sum()),
        'exp_max_err_weighted_mean': float(np.sum(w * [r['exp_max_err'] for r in rows]) / w.sum()),
        'gamma_max_err_weighted_mean': float(np.sum(w * [r['gamma_max_err'] for r in rows])
                                             / w.sum()),
        'rows': rows}
    res['kernel_adequacy'] = kad
    res['summary'] = {
        'containment_pass': res['containment']['pass'],
        'containment_worst_violation_rel_elements': res['containment']['per_element_edges_A'][
            'worst_violation_rel'],
        'sum_A_vs_M0_max_rel_elements': res['containment']['per_element_edges_A'][
            'sum_A_vs_M0_max_rel'],
        'secondary_neutrons_per_source_neutron': res['containment']['secondaries'][
            'secondary_neutrons_per_source_neutron'],
        'eigen_consistency_pass': cons['pass'],
        'T_global_fixed_vs_eigen': [t_fs, ag['mean']],
        'T_dominant_fixed_vs_eigen': [t_fs_hot, ah['mean']],
        'exp_max_err_global': gl['exponential']['max_complex_rel_error'],
        'gamma_max_err_global': gl['gamma']['max_complex_rel_error'],
        'exp_max_err_dominant': kad['dominant_element_edges_A']['exponential'][
            'max_complex_rel_error'],
        'gamma_max_err_dominant': kad['dominant_element_edges_A']['gamma'][
            'max_complex_rel_error']}
    out_dir.mkdir(parents=True, exist_ok=True)
    kern = {'A_mean': A, 'A_std': arr['A_std'], 'edges_A_s': ea, 'M_mean': M, 'M_std': Ms,
            'hist_B_mean': hB, 'hist_B_std': arr['hB_std'], 'edges_B_s': eb,
            'global_moments_mean': Mg, 'global_moments_std': arr['Mg_std'],
            'time_bin_moments_B_mean': TM, 'time_bin_moments_B_std': arr['TM_std'],
            'mesh_dims': np.array(spec['meshes']['A']['dims'])}
    rt, reread, digests, finalize, cleanup = _save_arrays(out_dir, kern, False,
                                                          npz_name='fixed_source_kernel.npz')
    try:
        if rt['npz_max_abs_diff'] != 0:
            raise ValueError('kernel npz round trip failed')
        res['kernel_export'] = {
            'file': 'fixed_source_kernel.npz', 'sha256': digests['fixed_source_kernel.npz'],
            'layout': {'A': '(dest, born, time bin of edges_A_s): nu-fission per source neutron '
                            'produced in time bin [t_j, t_j+1) after birth (t = 0 source)',
                       'M': '(moment, dest, born) LifetimeMoment n = 0..2',
                       'hist_B': '(time bin of edges_B_s,) global',
                       'time_bin_moments_B': '(moment, time bin of edges_B_s)'},
            'flat_mesh_index': FLAT_INDEX, 'round_trip': rt}
        res.update(artifact_schema_version=ARTIFACT_SCHEMA_VERSION, phase=PHASE, task=TASK,
                   kind='fixed-source check', generation_date=_now(),
                   tool=_tool_record(),
                   openmc_python_package=python_package(),
                   eigen_exports=[str(Path(e).resolve()) for e in exports])
        finalize()
        _write_atomic(out_dir / 'fixed_source_check.json', _dumps(res))
    finally:
        cleanup()
    return out_dir / 'fixed_source_check.json'


# ------------------------------------------------------------- kinetics
# TFM kinetics (addendum D.5): prompt production G0p[d, b] with elementwise
# exponential kernels (mean T_p[d, b]), delayed precursor production per
# family G_d,i[d, b] (instantaneous at birth), decay constants lambda_i.
# Normalized critical by k_kin = rho_dom(G0p + sum_i G_d,i); a uniform step
# rho multiplies production by 1/(1 - rho).

def kinetics_operator(g0p, tp, gd, lam) -> dict:
    """Bundle of the TFM kinetics data on active bins: g0p (n, n), tp (n, n)
    (ignored where g0p = 0), gd (6, n, n), lam (6,)."""
    g0p = np.asarray(g0p, dtype=float)
    gd = np.asarray(gd, dtype=float)
    lam = np.asarray(lam, dtype=float)
    nz = g0p > 0
    t = np.where(nz, np.asarray(tp, dtype=float), 1.0)
    if np.any(t[nz] <= 0) or np.any(lam <= 0):
        raise ValueError('mean times and decay constants must be positive')
    k_kin = perron_value(g0p + gd.sum(axis=0))
    return {'g0p': g0p, 't': t, 'nz': nz, 'gd': gd, 'lam': lam, 'n': g0p.shape[0],
            'k_kin': k_kin}


def kinetics_matrix(op, s, rho, k_norm=None) -> np.ndarray:
    """K_rho(s) = [G0p ./ (1 + s T_p) + sum_i G_d,i lambda_i/(lambda_i + s)] /
    (k_norm (1 - rho)), k_norm default k_kin."""
    k_norm = op['k_kin'] if k_norm is None else k_norm
    a = np.where(op['nz'], op['g0p'] / (1.0 + s * op['t']), 0.0)
    a = a + np.tensordot(op['lam'] / (op['lam'] + s), op['gd'], axes=1)
    return a / (k_norm * (1.0 - rho))


def _lam_min_delayed(lam, beta) -> float:
    """Smallest decay constant among the families with beta_i > 0: the pole
    -lambda_i nearest 0 that bounds the negative-rho inhour root (a family
    with beta_i = 0 has no pole). All families if none has beta_i > 0."""
    lam, beta = np.asarray(lam, dtype=float), np.asarray(beta, dtype=float)
    pos = beta > 0
    return float((lam[pos] if pos.any() else lam).min())


def _inhour_bracket(rho, lam_min, g, s_scale):
    """Bracket of the dominant real root of a decreasing g(s) - 1 (TFM) or
    increasing PK residual: negative rho -> (-lam_min, 0), positive -> (0, hi);
    lam_min is the smallest lambda_i among families with beta_i > 0
    (_lam_min_delayed)."""
    from scipy.optimize import brentq
    if rho == 0:
        return 0.0
    if rho < 0:
        lo = -lam_min * (1.0 - 1e-13)
        return brentq(g, lo, 0.0, xtol=1e-15, rtol=1e-13, maxiter=500)
    hi = s_scale
    while np.sign(g(hi)) == np.sign(g(0.0)):
        hi *= 2.0
        if hi > 1e12:
            raise ValueError('no inhour root bracket')
    return brentq(g, 0.0, hi, xtol=1e-15, rtol=1e-13, maxiter=500)


def inhour_tfm(op, rho, k_norm=None) -> float:
    """Dominant real root s of rho_dom(K_rho(s)) = 1."""
    g = lambda s: perron_value(kinetics_matrix(op, s, rho, k_norm)) - 1.0
    tmed = float(np.median(op['t'][op['nz']]))
    lam_min = _lam_min_delayed(op['lam'], op['gd'].sum(axis=(1, 2)))
    return float(_inhour_bracket(rho, lam_min, g, 1.0 / tmed))


def inhour_pk(rho, lam_gen, beta_i, lam) -> float:
    """Root of rho = s Lambda + sum_i beta_i s/(s + lambda_i)."""
    beta_i, lam = np.asarray(beta_i, dtype=float), np.asarray(lam, dtype=float)
    g = lambda s: s * lam_gen + float(np.sum(beta_i * s / (s + lam))) - rho
    return float(_inhour_bracket(rho, _lam_min_delayed(lam, beta_i), g,
                                 max(abs(rho), 1e-6) / lam_gen))


def inhour_one_bin(rho, t, beta_i, lam) -> float:
    """Root of the one-bin TFM inhour rho = s T (1 - beta)/(1 + s T) +
    sum_i beta_i s/(s + lambda_i) (beta = sum beta_i)."""
    beta_i, lam = np.asarray(beta_i, dtype=float), np.asarray(lam, dtype=float)
    b = beta_i.sum()
    g = lambda s: s * t * (1 - b) / (1 + s * t) + float(np.sum(beta_i * s / (s + lam))) - rho
    return float(_inhour_bracket(rho, _lam_min_delayed(lam, beta_i), g,
                                 max(abs(rho), 1e-6) / t))


def one_bin_operator(k, t, beta_i, lam) -> dict:
    """1x1 TFM operator with G0p = k (1 - beta), T, G_d,i = k beta_i."""
    beta_i = np.asarray(beta_i, dtype=float)
    return kinetics_operator([[k * (1 - beta_i.sum())]], [[t]],
                             (k * beta_i)[:, None, None], lam)


def steady_state(op, k_norm=None):
    """Critical steady state of the normalized operator: births x0 (right
    Perron vector of K_0(0) scaled to sum 1), y0 = G0p x0 per element,
    C0_i = G_d,i x0 / lambda_i."""
    k_norm = op['k_kin'] if k_norm is None else k_norm
    k0, x0, _ = perron_pair(op['g0p'] + op['gd'].sum(axis=0))
    if abs(k0 / k_norm - 1.0) > 1e-9:
        raise ValueError(f'k_norm {k_norm} is not the Perron root {k0} of the operator')
    y0 = np.where(op['nz'], op['g0p'] * x0[None, :], 0.0)
    c0 = np.einsum('idb,b->id', op['gd'], x0) / op['lam'][:, None]
    return x0, y0, c0


def _phi_weights(z):
    """w0 = (1 - e^-z)/z - e^-z, w1 = 1 - (1 - e^-z)/z, e = e^-z (exact
    integration of a*exp(-a(h - tau)) against linear interpolation)."""
    z = np.asarray(z, dtype=float)
    e = np.exp(-z)
    small = z < 1e-5
    zz = np.where(small, 1.0, z)
    q = np.where(small, 1 - z / 2 + z * z / 6 - z ** 3 / 24, -np.expm1(-zz) / zz)
    return e, q - e, 1.0 - q


def step_grid(t_end, h0, growth, h_max, t_out) -> np.ndarray:
    """Geometric steps from h0 (factor growth) capped at h_max, merged with
    the output times."""
    ts, t, h = [0.0], 0.0, h0
    while t < t_end:
        t = min(t + h, t_end)
        ts.append(t)
        h = min(h * growth, h_max)
    return np.union1d(np.asarray(ts), np.asarray(t_out))


def integrate_tfm(op, rho, t_out, h0=1e-8, growth=1.01, h_max=None, k_norm=None) -> dict:
    """Time-domain TFM kinetics after a step rho at t = 0 from the critical
    steady state: y' = (G0p x_b - y)/T elementwise, C_i' = G_d,i x - lambda_i
    C_i, x = (sum_b y + sum_i lambda_i C_i)/(k_norm (1 - rho)). Exponential
    time differencing with x linear over each step (exact for the decays;
    second order), x^{n+1} from an n x n linear solve per step. Returns births
    P(t)/P(0-) and prompt production Y(t)/Y(0-) at t_out."""
    import scipy.linalg
    k_norm = op['k_kin'] if k_norm is None else k_norm
    t_out = np.asarray(t_out, dtype=float)
    t_end = float(t_out.max())
    h_max = h_max or t_end / 5000.0
    grid = step_grid(t_end, h0, growth, h_max, t_out)
    x0, y, c = steady_state(op, k_norm)
    kap = k_norm * (1.0 - rho)
    g, tt, nz, gd, lam = op['g0p'], op['t'], op['nz'], op['gd'], op['lam']
    p0, y0s = x0.sum(), y.sum()
    x = (y.sum(axis=1) + (lam[:, None] * c).sum(axis=0)) / kap   # x(0+)
    out_p, out_y = {0.0: x.sum() / p0}, {0.0: y.sum() / y0s}
    n = op['n']
    eye = np.eye(n)
    gd2 = gd.reshape(DELAYED_FAMILIES * n, n)          # (family*dest, born) for gemv
    cache = {'h': None}
    for t0, t1 in zip(grid[:-1], grid[1:]):
        h = t1 - t0
        if cache['h'] is None or abs(h - cache['h']) > 1e-12 * h:
            # step weights and the LU factors depend on h only (reused for equal steps)
            e, w0, w1 = _phi_weights(h / tt)
            el, wl0, wl1 = _phi_weights(lam * h)
            gw0, gw1 = np.where(nz, g * w0, 0.0), np.where(nz, g * w1, 0.0)
            e = np.where(nz, e, 0.0)
            lu = scipy.linalg.lu_factor(kap * eye - gw1 - np.tensordot(wl1, gd, axes=1))
            cache = {'h': h, 'w': (e, gw0, gw1, el, wl0, wl1, lu)}
        e, gw0, gw1, el, wl0, wl1, lu = cache['w']
        pn = (gd2 @ x).reshape(DELAYED_FAMILIES, n)
        y *= e
        y += gw0 * x[None, :]
        r = y.sum(axis=1) + (lam[:, None] * el[:, None] * c + wl0[:, None] * pn).sum(axis=0)
        x1 = scipy.linalg.lu_solve(lu, r)
        y += gw1 * x1[None, :]
        c = (el[:, None] * c + (wl0[:, None] * pn + wl1[:, None]
                                * (gd2 @ x1).reshape(DELAYED_FAMILIES, n)) / lam[:, None])
        x = x1
        out_p[float(t1)] = x.sum() / p0
        out_y[float(t1)] = y.sum() / y0s
    return {'t': t_out, 'P': np.array([out_p[float(t)] for t in t_out]),
            'Y': np.array([out_y[float(t)] for t in t_out]), 'n_steps': int(grid.size - 1),
            'h0': h0, 'growth': growth, 'h_max': h_max}


def exact_tfm(op, rho, t_out, k_norm=None) -> dict:
    """Dense matrix-exponential solution of the same TFM system (state
    y (non-zero elements) and C; x eliminated), for small operators."""
    import scipy.linalg
    k_norm = op['k_kin'] if k_norm is None else k_norm
    n, nz, g, tt, gd, lam = op['n'], op['nz'], op['g0p'], op['t'], op['gd'], op['lam']
    dd, bb = np.nonzero(nz)
    ne = dd.size
    kap = k_norm * (1.0 - rho)
    big = ne + 6 * n
    xmap = np.zeros((n, big))                       # x = xmap @ z
    xmap[dd, np.arange(ne)] = 1.0 / kap
    for i in range(6):
        xmap[np.arange(n), ne + i * n + np.arange(n)] = lam[i] / kap
    a = np.zeros((big, big))
    a[np.arange(ne), np.arange(ne)] = -1.0 / tt[dd, bb]
    a[:ne] += (g[dd, bb] / tt[dd, bb])[:, None] * xmap[bb]
    for i in range(6):
        sl = slice(ne + i * n, ne + (i + 1) * n)
        a[sl, sl] -= lam[i] * np.eye(n)
        a[sl] += gd[i] @ xmap
    x0, y0, c0 = steady_state(op, k_norm)
    z0 = np.concatenate([y0[dd, bb], c0.ravel()])
    p0, ys0 = x0.sum(), y0.sum()
    t_out = np.asarray(t_out, dtype=float)
    ps, yv = [], []
    for t in t_out:
        z = scipy.linalg.expm(a * t) @ z0
        ps.append((xmap @ z).sum() / p0)
        yv.append(z[:ne].sum() / ys0)
    return {'t': t_out, 'P': np.array(ps), 'Y': np.array(yv)}


def pk_time(rho, lam_gen, beta_i, lam, t_out) -> dict:
    """Point kinetics n' = (rho - beta)/Lambda n + sum lambda_i C_i,
    C_i' = beta_i n/Lambda - lambda_i C_i from equilibrium (exact matrix
    exponential). Returns n(t)/n(0) and births ((1-beta) n/Lambda +
    sum lambda_i C_i) normalized."""
    import scipy.linalg
    beta_i, lam = np.asarray(beta_i, dtype=float), np.asarray(lam, dtype=float)
    b = beta_i.sum()
    a = np.zeros((7, 7))
    a[0, 0] = (rho - b) / lam_gen
    a[0, 1:] = lam
    a[1:, 0] = beta_i / lam_gen
    a[1:, 1:] = -np.diag(lam)
    z0 = np.concatenate([[1.0], beta_i / (lam_gen * lam)])
    births = lambda z: (1 - b) * z[0] / lam_gen + float(np.dot(lam, z[1:]))
    b0 = births(z0)
    n_t, b_t = [], []
    for t in np.asarray(t_out, dtype=float):
        z = scipy.linalg.expm(a * t) @ z0
        n_t.append(z[0])
        b_t.append(births(z) / b0)
    return {'n': np.array(n_t), 'births': np.array(b_t)}


def _rel(a, b):
    return float((a - b) / abs(b)) if b != 0 else None


def mesh_kinetics(arrays: dict, key: str) -> dict:
    """Kinetics operator and the TFM-reduced PK parameters of one mesh."""
    op_m = mesh_operators(arrays, key)
    m0 = op_m['M0']
    act = active_bins(m0)
    s = birth_fraction(m0)
    g0 = fission_matrix(m0, s, act)
    k_tfm, _, psi = perron_pair(g0, v0=s[act])
    mp = op_m['Mp']
    g0p = fission_matrix(mp[0], s, act)
    tp, _ = elementwise_mean_time(mp[1][np.ix_(act, act)], mp[0][np.ix_(act, act)])
    gd = np.stack([fission_matrix(op_m['D'][:, :, i], s, act) for i in range(DELAYED_FAMILIES)])
    op = kinetics_operator(g0p, tp, gd, arrays['decay_constant_per_s'])
    row = op_m['row'][:, act]
    lam_tfm = lambda_tfm(psi, row[1], row[0], k_tfm)
    den = float(psi @ m0[np.ix_(act, act)].sum(axis=1))
    beta_i = np.array([float(psi @ op_m['D'][np.ix_(act, act, [i])][:, :, 0].sum(axis=1)) / den
                       for i in range(DELAYED_FAMILIES)])
    return {'op': op, 'k_TFM': k_tfm, 'k_kin': op['k_kin'], 'lambda_TFM_s': lam_tfm,
            'beta_TFM_i': beta_i, 'beta_TFM': float(beta_i.sum()), 'n_active': int(act.sum())}


def ifp_params(arrays: dict) -> dict:
    k = float(arrays['k_combined_mean'])
    ifp = ifp_kinetics(float(arrays['ifp_time_num_mean']), float(arrays['ifp_beta_num_mean']),
                       float(arrays['ifp_denom_mean']), k)
    fam = np.asarray(arrays['ifp_beta_num_by_family_mean'], dtype=float)
    a = fam / fam.sum()
    return {'k_combined': k, 'lambda_s': ifp['lambda_s'], 'beta': ifp['beta'],
            'beta_i': ifp['beta'] * a, 'family_fractions': a,
            'lam': np.asarray(arrays['decay_constant_per_s'], dtype=float)}


def inhour_models(mk: dict, ifp: dict, rho: float) -> dict:
    """Dominant roots of the TFM matrix model, the one-bin TFM with TFM
    parameters (T = k_TFM Lambda_TFM), PK(TFM params), PK(TFM params) with the
    critical-normalized Lambda_c = k_TFM Lambda_TFM, and PK(IFP)."""
    lam = ifp['lam']
    t1 = mk['k_TFM'] * mk['lambda_TFM_s']
    s = {'TFM_matrix': inhour_tfm(mk['op'], rho),
         'TFM_one_bin': inhour_one_bin(rho, t1, mk['beta_TFM_i'], lam),
         'PK_TFM_params': inhour_pk(rho, mk['lambda_TFM_s'], mk['beta_TFM_i'], lam),
         'PK_TFM_params_critical_lambda': inhour_pk(rho, t1, mk['beta_TFM_i'], lam),
         'PK_IFP': inhour_pk(rho, ifp['lambda_s'], ifp['beta_i'], lam)}
    d = {'TFM_vs_PK_TFM [spatial/kernel + model form]': _rel(s['TFM_matrix'], s['PK_TFM_params']),
         'TFM_vs_TFM_one_bin [spatial/kernel]': _rel(s['TFM_matrix'], s['TFM_one_bin']),
         'TFM_one_bin_vs_PK_TFM [model form]': _rel(s['TFM_one_bin'], s['PK_TFM_params']),
         'PK_TFM_critical_lambda_vs_PK_TFM [k normalization of Lambda]':
             _rel(s['PK_TFM_params_critical_lambda'], s['PK_TFM_params']),
         'PK_TFM_vs_PK_IFP [parameters]': _rel(s['PK_TFM_params'], s['PK_IFP']),
         'TFM_vs_PK_IFP [total]': _rel(s['TFM_matrix'], s['PK_IFP'])}
    return {'rho': rho, 'rho_dollars_IFP': rho / ifp['beta'], 'rho_dollars_TFM': rho / mk['beta_TFM'],
            's_per_s': s, 'period_s': {k: (1.0 / v if v else None) for k, v in s.items()},
            'relative_differences': d}


def self_test() -> dict:
    """One-bin identities and integrator checks (raises AssertionError on
    failure): (1) the TFM matrix inhour on a 1x1 operator equals the one-bin
    TFM inhour rho = s T (1-beta)/(1+sT) + sum beta_i s/(s+lambda_i);
    (2) prompt alpha in one bin: (k_p - 1)/T = (rho - beta)/Lambda with
    Lambda = T/k, rho = 1 - 1/k; (3) PK and one-bin TFM differ by the model-
    form term s T/k - (1-beta) s T/(1+sT) at equal s; (4) Lambda_TFM in one bin
    equals T/k; (5) the time integrator vs the matrix exponential (one bin and
    a random 3-bin operator), with second-order convergence; (6) layout
    index formulas; (7) transfer function of a fine exponential histogram and
    the gamma kernel with kappa = 1; (8) containment on synthetic data."""
    rng = np.random.default_rng(20261002)
    rec, ok = {}, True
    lam = np.array([0.0133, 0.0327, 0.1208, 0.3028, 0.8495, 2.853])
    beta_i = 0.0068 * np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])
    k, t = 0.9947, 5.4e-5
    op1 = one_bin_operator(k, t, beta_i, lam)
    worst = 0.0
    for rho_d in (-1.0, -0.5, 0.1, 0.5, 1.2, 3.0):
        rho = rho_d * beta_i.sum()
        a, b = inhour_tfm(op1, rho), inhour_one_bin(rho, t, beta_i, lam)
        worst = max(worst, abs(a / b - 1.0))
    rec['inhour_matrix_vs_one_bin_max_rel'] = worst
    ok &= worst < 1e-9
    al = prompt_alpha(np.array([[k * (1 - beta_i.sum())]]), np.array([[t]]))
    kp = k * (1 - beta_i.sum())
    exact = (kp - 1) / t
    pk = alpha_pk(1 - 1 / k, beta_i.sum(), t / k)
    rec['alpha_one_bin'] = {'root': al['alpha_per_s'], 'k_p_minus_1_over_T': exact,
                            'rho_minus_beta_over_Lambda': pk,
                            'linearized': al['alpha_linearized_per_s']}
    e2 = max(abs(al['alpha_per_s'] / exact - 1), abs(pk / exact - 1),
             abs(al['alpha_linearized_per_s'] / exact - 1))
    rec['alpha_one_bin_max_rel'] = e2
    ok &= e2 < 1e-10
    rho = 2.0 * beta_i.sum()
    s_t = inhour_one_bin(rho, t, beta_i, lam)
    pk_rho = s_t * t / k + float(np.sum(beta_i * s_t / (s_t + lam)))
    term = s_t * t / k - (1 - beta_i.sum()) * s_t * t / (1 + s_t * t)
    rec['model_form_identity_abs'] = abs((pk_rho - rho) - term)
    rec['model_form_term_rel_to_rho_at_2dollar'] = term / rho
    ok &= rec['model_form_identity_abs'] < 1e-14
    lt = lambda_tfm(np.array([1.0]), np.array([k * t]), np.array([k]), k)
    rec['lambda_one_bin_rel'] = abs(lt / (t / k) - 1)
    ok &= rec['lambda_one_bin_rel'] < 1e-14
    tout = np.linspace(0, 0.02, 9)
    ex = exact_tfm(op1, 0.5 * beta_i.sum(), tout)
    errs = []
    for h0, gr, hm in ((1e-8, 1.01, 1e-5), (5e-9, 1.005, 5e-6)):
        it = integrate_tfm(op1, 0.5 * beta_i.sum(), tout, h0=h0, growth=gr, h_max=hm)
        errs.append(float(np.max(np.abs(it['P'] / ex['P'] - 1))))
    rec['integrator_one_bin_max_rel_err'] = errs
    rec['integrator_one_bin_order'] = math.log(errs[0] / errs[1], 2) if errs[1] > 0 else None
    ok &= errs[0] < 1e-5 and rec['integrator_one_bin_order'] > 1.7
    n = 3
    g0p = rng.uniform(0.05, 0.4, (n, n))
    tp = rng.uniform(2e-5, 2e-4, (n, n))
    gd = rng.uniform(0.5, 1.5, (6, n, n)) * (beta_i[:, None, None] / 6 * 3)
    op3 = kinetics_operator(g0p, tp, gd, lam)
    rho = 0.8 * float(gd.sum() / (g0p.sum() + gd.sum()))
    tout = np.linspace(0, 0.05, 6)
    ex3 = exact_tfm(op3, rho, tout)
    it3 = integrate_tfm(op3, rho, tout, h0=1e-8, growth=1.01, h_max=1e-5)
    rec['integrator_3bin_max_rel_err'] = float(np.max(np.abs(it3['P'] / ex3['P'] - 1)))
    ok &= rec['integrator_3bin_max_rel_err'] < 1e-5
    s3 = inhour_tfm(op3, rho)
    rec['inhour_3bin_residual'] = abs(perron_value(kinetics_matrix(op3, s3, rho)) - 1)
    ok &= rec['inhour_3bin_residual'] < 1e-10
    sizes = {'b': 4, 'd': 4, 'f': 6, 'm': 3}
    flat = rng.standard_normal(4 * 4 * 6 * 3)
    arr = flat_to_array(flat, ('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f'), sizes)
    idx = flat_index(('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f'), sizes)
    rec['layout_roundtrip_max_abs'] = float(np.max(np.abs(flat[idx] - arr)))
    ok &= rec['layout_roundtrip_max_abs'] == 0 and abs(arr[2, 1, 3, 4] - flat[((3 * 4 + 1) * 6
                                                                               + 4) * 3 + 2]) == 0
    tt = 1e-4
    edges = np.concatenate([[0.0], np.logspace(-9, -1, 8 * 400 + 1)])
    cnt = np.exp(-edges[:-1] / tt) - np.exp(-edges[1:] / tt)
    om = np.logspace(-1, 4, 50)
    fh = binned_transfer_function(cnt, edges, om)
    rec['binned_exponential_vs_analytic_max_rel'] = float(np.max(np.abs(
        fh - 1 / (1 + 1j * om * tt)) / np.abs(fh)))
    ok &= rec['binned_exponential_vs_analytic_max_rel'] < 1e-3
    rec['gamma_kappa1_vs_exponential_max_abs'] = float(np.max(np.abs(
        gamma_kernel(om, 1.0, tt, 2 * tt ** 2) - exponential_kernel(om, 1.0, tt))))
    ok &= rec['gamma_kappa1_vs_exponential_max_abs'] < 1e-12
    tsamp = rng.exponential(tt, 20000)
    ed = np.concatenate([[0.0], np.logspace(-9, 0, 91)])
    hist = np.histogram(tsamp, ed)[0].astype(float)
    cres = containment(hist, ed, np.array(hist.sum()), np.array(tsamp.sum()),
                       np.array((tsamp ** 2).sum()))
    rec['containment_synthetic'] = cres
    ok &= cres['pass']
    rec['pass'] = bool(ok)
    rec['summary'] = {k_: v for k_, v in rec.items() if not isinstance(v, dict)}
    if not ok:
        raise AssertionError(f'tfm_b self-test failed: {rec}')
    return rec


def pk_transient(export_dir, replica_dirs, out_dir, meshes=('A', 'R1'),
                 steps_dollars=(-1, -0.5, 0.1, 0.3, 0.5, 0.8, 1.2, 2, 3),
                 time_cases=((0.5, 10.0), (2.0, 0.1))) -> Path:
    """Inhour roots and time-domain P(t) of the TFM kinetics model vs point
    kinetics (IFP and TFM-reduced parameters) on each mesh; steps are absolute
    rho = dollars x beta_IFP of the analysed export. Runs self_test() first."""
    out_dir = Path(out_dir)
    _refuse_existing(out_dir, ('pk_transient.json', 'pk_transient.md', 'pk_transient_curves.npz'))
    st = self_test()
    arrays, man = load_export(export_dir)
    ifp = ifp_params(arrays)
    rhos = [float(d) * ifp['beta'] for d in steps_dollars]
    reps = []
    for e in replica_dirs:
        a2, m2 = load_export(e)
        reps.append((int(m2['statepoint_metadata']['seed']), a2, str(Path(e).resolve())))
    reps.sort(key=lambda x: x[0])
    res = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
           'kind': 'pk transient', 'generation_date': _now(),
           'export': {'dir': str(Path(export_dir).resolve()),
                      'manifest_sha256': _sha256(Path(export_dir) / MANIFEST),
                      'seed': man['statepoint_metadata']['seed']},
           'replicas': [{'seed': s, 'dir': d} for s, _, d in reps],
           'self_test': st['summary'],
           'ifp_parameters': {'k_combined': ifp['k_combined'], 'lambda_s': ifp['lambda_s'],
                              'beta': ifp['beta'], 'family_fractions': ifp['family_fractions'],
                              'decay_constants_per_s': ifp['lam']},
           'dollar_definition': 'rho [dk/k] = dollars x beta_IFP of the analysed export',
           'steps_dollars_IFP': list(steps_dollars), 'steps_rho': rhos,
           'model_form': {
               'one_bin_TFM': 'rho = s T (1 - beta)/(1 + s T) + sum_i beta_i s/(s + lambda_i)',
               'PK': 'rho = s Lambda + sum_i beta_i s/(s + lambda_i), Lambda fixed',
               'note': 'with Lambda = T/k the two differ by s T/k - (1 - beta) s T/(1 + s T) '
                       '(order (rho_0, beta, s Lambda) x prompt term) even with identical '
                       'parameters; the prompt alpha (k_p - 1)/T = (rho - beta)/Lambda agrees '
                       'exactly in one bin (self-test)',
               'normalization': 'TFM production divided by k_kin = rho_dom(G0p + sum G_d,i) '
                                '(exactly critical operator); k_TFM = rho_dom(G0) reported',
               'TFM_one_bin_parameters': 'T = k_TFM Lambda_TFM, beta_i = beta_TFM,i'},
           'meshes': {}}
    curves = {}
    for key in meshes:
        mk = mesh_kinetics(arrays, key)
        mrec = {'n_active': mk['n_active'], 'k_TFM': mk['k_TFM'], 'k_kin': mk['k_kin'],
                'k_kin_over_k_TFM_minus_1': mk['k_kin'] / mk['k_TFM'] - 1.0,
                'lambda_TFM_s': mk['lambda_TFM_s'], 'beta_TFM': mk['beta_TFM'],
                'beta_TFM_family_fractions': (mk['beta_TFM_i'] / mk['beta_TFM']).tolist(),
                'inhour': []}
        rep_mk = [(s, mesh_kinetics(a2, key), ifp_params(a2)) for s, a2, _ in reps]
        for rho in rhos:
            r = inhour_models(mk, ifp, rho)
            band = [inhour_models(m2, i2, rho) for _, m2, i2 in rep_mk]
            if band:
                r['replica_band'] = {
                    'seeds': [s for s, _, _ in rep_mk],
                    's_sd': {m: aggregate([b['s_per_s'][m] for b in band])['sd']
                             for m in r['s_per_s']},
                    'rel_diff_sd': {m: aggregate([b['relative_differences'][m] for b in band])[
                        'sd'] for m in r['relative_differences']},
                    'rel_diff_mean': {m: aggregate([b['relative_differences'][m] for b in band])[
                        'mean'] for m in r['relative_differences']}}
            mrec['inhour'].append(r)
        mrec['time_domain'] = []
        for dol, t_end in time_cases:
            rho = dol * ifp['beta']
            t_out = np.concatenate([[0.0], np.logspace(-6, math.log10(t_end), 240)])
            tfm1 = integrate_tfm(mk['op'], rho, t_out, h0=1e-8, growth=1.01,
                                 h_max=t_end / 5000.0)
            tfm2 = integrate_tfm(mk['op'], rho, t_out, h0=5e-9, growth=1.005,
                                 h_max=t_end / 10000.0)
            # second-order scheme (self-test): Richardson combination of h and h/2
            tfm = {'P': (4 * tfm2['P'] - tfm1['P']) / 3, 'Y': (4 * tfm2['Y'] - tfm1['Y']) / 3,
                   'n_steps': tfm1['n_steps'], 'h_max': tfm1['h_max']}
            t1 = mk['k_TFM'] * mk['lambda_TFM_s']
            one = exact_tfm(one_bin_operator(mk['k_TFM'], t1, mk['beta_TFM_i'], ifp['lam']),
                            rho, t_out)
            pkt = pk_time(rho, mk['lambda_TFM_s'], mk['beta_TFM_i'], ifp['lam'], t_out)
            pki = pk_time(rho, ifp['lambda_s'], ifp['beta_i'], ifp['lam'], t_out)
            late = t_out >= 1e-3

            def md(a, b, sel=None):
                sel = np.ones_like(a, dtype=bool) if sel is None else sel
                rd = (a[sel] - b[sel]) / np.abs(b[sel])
                i = int(np.argmax(np.abs(rd)))
                return {'max_abs_rel': float(abs(rd[i])), 'signed_at_max': float(rd[i]),
                        't_at_max_s': float(t_out[sel][i]), 'at_t_end': float(rd[-1])}
            cs = {'dollars_IFP': dol, 'rho': rho, 't_end_s': t_end,
                  'observable': 'TFM births P(t)/P(0-) vs PK n(t)/n(0) (n continuous; TFM '
                                'births jump by 1/(1 - rho) at t = 0+ because the step '
                                'multiplies production at birth); late = t >= 1 ms',
                  'P_t_end': {'TFM_matrix': float(tfm['P'][-1]), 'TFM_one_bin':
                              float(one['P'][-1]), 'PK_TFM_params': float(pkt['n'][-1]),
                              'PK_IFP': float(pki['n'][-1])},
                  'integrator': {'n_steps': tfm1['n_steps'], 'h_max': tfm1['h_max'],
                                 'halved_n_steps': tfm2['n_steps'],
                                 'step_halving_max_rel': float(np.max(np.abs(
                                     tfm1['P'] / tfm2['P'] - 1))),
                                 'richardson_correction_max_rel': float(np.max(np.abs(
                                     tfm['P'] / tfm2['P'] - 1))),
                                 'result': 'Richardson (4 P_h/2 - P_h)/3; its error is well '
                                           'below richardson_correction_max_rel (the error '
                                           'estimate of P_h/2)'},
                  'differences': {
                      'TFM_vs_PK_TFM [spatial/kernel + model form]': md(tfm['P'], pkt['n']),
                      'TFM_vs_PK_TFM late': md(tfm['P'], pkt['n'], late),
                      'TFM_vs_TFM_one_bin [spatial/kernel]': md(tfm['P'], one['P']),
                      'TFM_one_bin_vs_PK_TFM [model form]': md(one['P'], pkt['n']),
                      'TFM_one_bin_vs_PK_TFM late': md(one['P'], pkt['n'], late),
                      'PK_TFM_vs_PK_IFP [parameters]': md(pkt['n'], pki['n']),
                      'TFM_vs_PK_IFP [total]': md(tfm['P'], pki['n']),
                      'TFM_vs_PK_IFP late': md(tfm['P'], pki['n'], late),
                      'TFM_prompt_production_vs_PK_IFP n': md(tfm['Y'], pki['n']),
                      'PK_IFP births vs n': md(pki['births'], pki['n'])}}
            if mk['n_active'] <= 40:
                ex = exact_tfm(mk['op'], rho, t_out[::24])
                cs['integrator']['vs_matrix_exponential_max_rel'] = float(np.max(np.abs(
                    tfm['P'][::24] / ex['P'] - 1)))
                cs['integrator']['halved_vs_matrix_exponential_max_rel'] = float(np.max(np.abs(
                    tfm2['P'][::24] / ex['P'] - 1)))
            tag = f'{key}_{dol:g}dollar'
            curves.update({f'{tag}_t': t_out, f'{tag}_P_TFM': tfm['P'], f'{tag}_Y_TFM': tfm['Y'],
                           f'{tag}_P_TFM_one_bin': one['P'], f'{tag}_n_PK_TFM': pkt['n'],
                           f'{tag}_n_PK_IFP': pki['n']})
            mrec['time_domain'].append(cs)
        res['meshes'][key] = mrec
    bound = {}
    for key, mrec in res['meshes'].items():
        bound[key] = {
            'inhour_TFM_vs_PK_TFM_max_abs_rel': max(abs(r['relative_differences'][
                'TFM_vs_PK_TFM [spatial/kernel + model form]']) for r in mrec['inhour']),
            'inhour_TFM_vs_PK_IFP_max_abs_rel': max(abs(r['relative_differences'][
                'TFM_vs_PK_IFP [total]']) for r in mrec['inhour']),
            'inhour_TFM_vs_PK_IFP_max_band_sd': max(
                (r.get('replica_band', {}).get('rel_diff_sd', {}).get('TFM_vs_PK_IFP [total]')
                 or 0.0) for r in mrec['inhour']),
            'time_TFM_vs_PK_TFM_max_abs_rel': max(c['differences'][
                'TFM_vs_PK_TFM [spatial/kernel + model form]']['max_abs_rel']
                for c in mrec['time_domain']),
            'time_TFM_vs_PK_IFP_max_abs_rel': max(c['differences']['TFM_vs_PK_IFP [total]'][
                'max_abs_rel'] for c in mrec['time_domain']),
            'time_TFM_vs_PK_IFP_late_max_abs_rel': max(c['differences']['TFM_vs_PK_IFP late'][
                'max_abs_rel'] for c in mrec['time_domain'])}
    res['discrepancy_bound'] = bound
    res['tool'] = _tool_record()
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = _save_arrays(out_dir, curves, False,
                                                          npz_name='pk_transient_curves.npz')
    try:
        res['curves'] = {'file': 'pk_transient_curves.npz', 'sha256':
                         digests['pk_transient_curves.npz'], 'round_trip': rt}
        finalize()
        _write_atomic(out_dir / 'pk_transient.md', pk_markdown(res))
        _write_atomic(out_dir / 'pk_transient.json', _dumps(res))
    finally:
        cleanup()
    return out_dir / 'pk_transient.json'


def pk_markdown(res: dict) -> str:
    L = ['# TFM-B P2 point-kinetics transient check (tools/tfm_b.py pk-transient)', '',
         f'Dollar unit: beta_IFP = {res["ifp_parameters"]["beta"]:.6f}; Lambda_IFP = '
         f'{res["ifp_parameters"]["lambda_s"]:.5e} s.', '']
    for key, m in res['meshes'].items():
        L += [f'## Mesh {key} ({m["n_active"]} active bins)', '',
              f'k_TFM = {m["k_TFM"]:.8f}, k_kin = {m["k_kin"]:.8f}, Lambda_TFM = '
              f'{m["lambda_TFM_s"]:.5e} s, beta_TFM = {m["beta_TFM"]:.6f}', '',
              '| $ (IFP) | $ (TFM) | s TFM [1/s] | s TFM 1-bin | s PK(TFM) | s PK(IFP) | '
              'TFM vs PK(TFM) | 1-bin vs PK(TFM) | PK(TFM) vs PK(IFP) | TFM vs PK(IFP) | '
              'band sd (total) |', '|' + '---|' * 11]
        for r in m['inhour']:
            s, d = r['s_per_s'], r['relative_differences']
            band = r.get('replica_band', {}).get('rel_diff_sd', {}).get('TFM_vs_PK_IFP [total]')
            L.append('| ' + ' | '.join([
                f'{r["rho_dollars_IFP"]:+.2f}', f'{r["rho_dollars_TFM"]:+.3f}',
                f'{s["TFM_matrix"]:.5g}', f'{s["TFM_one_bin"]:.5g}', f'{s["PK_TFM_params"]:.5g}',
                f'{s["PK_IFP"]:.5g}',
                f'{d["TFM_vs_PK_TFM [spatial/kernel + model form]"]:+.4f}',
                f'{d["TFM_one_bin_vs_PK_TFM [model form]"]:+.4f}',
                f'{d["PK_TFM_vs_PK_IFP [parameters]"]:+.4f}',
                f'{d["TFM_vs_PK_IFP [total]"]:+.4f}', _fmt(band, '{:.4f}')]) + ' |')
        L += ['', '| case | P(t_end) TFM | PK(TFM) | PK(IFP) | max rel TFM vs PK(TFM) | '
              'late | max rel TFM vs PK(IFP) | late | integrator error est. |', '|' + '---|' * 9]
        for c in m['time_domain']:
            d = c['differences']
            L.append('| ' + ' | '.join([
                f'+{c["dollars_IFP"]:g}$ / {c["t_end_s"]:g} s', f'{c["P_t_end"]["TFM_matrix"]:.5g}',
                f'{c["P_t_end"]["PK_TFM_params"]:.5g}', f'{c["P_t_end"]["PK_IFP"]:.5g}',
                f'{d["TFM_vs_PK_TFM [spatial/kernel + model form]"]["max_abs_rel"]:.4f}',
                f'{d["TFM_vs_PK_TFM late"]["max_abs_rel"]:.4f}',
                f'{d["TFM_vs_PK_IFP [total]"]["max_abs_rel"]:.4f}',
                f'{d["TFM_vs_PK_IFP late"]["max_abs_rel"]:.4f}',
                f'{c["integrator"]["richardson_correction_max_rel"]:.1e}']) + ' |')
        L.append('')
    L += ['## Discrepancy bound', '', '```', json.dumps(_finite(res['discrepancy_bound']),
                                                        indent=2), '```', '']
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------- summarize

def summarize(root, out=None) -> Path:
    """Top-level manifest of a run tree: clone/base sha, python package,
    binary, deck sha256, per-run statepoint sha256, analysis/gate summary,
    fixed-source and pk-transient results (paths + sha256). A missing root or
    a tree with no run_info.json raises ValueError before anything is
    written or created."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'run tree root not found: {root}')
    if next(root.rglob(RUN_INFO), None) is None:
        raise ValueError(f'no {RUN_INFO} below the run tree root: {root}')
    out = Path(out) if out else root / MANIFEST
    _refuse_existing(out.parent, (out.name,))
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = {}
    for info_path in sorted(root.rglob(RUN_INFO)):
        info = json.loads(info_path.read_text())
        spec = json.loads((info_path.parent / SPEC).read_text())
        runs[str(info_path.parent.relative_to(root))] = {
            'kind': spec.get('kind'), 'returncode': info['returncode'],
            'wall_time_s': info.get('wall_time_s'), 'omp_threads': info.get('OMP_NUM_THREADS'),
            'statepoints_sha256': info['statepoints_sha256'],
            'binary_sha256': info['openmc_binary']['sha256'],
            'binary_commit_printed': info['openmc_binary']['commit_hash_printed'],
            'libopenmc_sha256': (info['openmc_binary'].get('libopenmc') or {}).get('sha256'),
            'seed': spec.get('settings_additions', {}).get('seed'),
            'run_info_sha256': _sha256(info_path)}
    exports = {str(p.parent.relative_to(root)): _sha256(p) for p in sorted(root.rglob(MANIFEST))
               if p.parent != root and (p.parent / NPZ).exists()}
    found = {}
    for name in ('analysis.json', 'gates.json', 'fixed_source_check.json', 'pk_transient.json'):
        for p in sorted(root.rglob(name)):
            found.setdefault(name, []).append({'path': str(p.relative_to(root)),
                                               'sha256': _sha256(p)})
    gate_summary = None
    if 'gates.json' in found:
        gate_summary = json.loads((root / found['gates.json'][0]['path']).read_text())['summary']
    info0 = json.loads(next(iter(sorted(root.rglob(RUN_INFO)))).read_text()) if runs else {}
    b = info0.get('openmc_binary', {})
    man = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
           'kind': 'run tree manifest', 'generation_date': _now(), 'root': str(root),
           'openmc_clone': openmc_clone_context(), 'base_sha': BASE_SHA,
           'openmc_python_package': python_package(),
           'openmc_binary': {'path': b.get('path'), 'sha256': b.get('sha256'),
                             'version_output': b.get('version_output'),
                             'commit_hash_printed': b.get('commit_hash_printed'),
                             'libopenmc': b.get('libopenmc')},
           'cross_sections': info0.get('cross_sections'),
           'deck_sha256': json.loads(next(iter(sorted(root.rglob(SPEC)))).read_text())[
               'deck_sha256'] if runs else None,
           'deck_sha256_definition': DECK_SHA_DEFINITION,
           'runs': runs, 'exports_manifest_sha256': exports, 'results': found,
           'gate_summary': gate_summary,
           'tool': _tool_record()}
    for name in ('fixed_source_check.json', 'pk_transient.json'):
        if name in found:
            d = json.loads((root / found[name][0]['path']).read_text())
            man[name.replace('.json', '_summary')] = d.get('summary', d.get('discrepancy_bound'))
    _write_atomic(out, _dumps(man))
    return out


TOOL_SHA256 = _sha256(__file__)


# ================================================================== CLI

def _floats3(v):
    return None if v is None else tuple(float(x) for x in v)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog='tfm_b', description='TFM-B P2 lifetime-moment fission matrices: generate, run, '
        'export, analyze (gates), fixed-source and point-kinetics time-matrix checks. '
        'Outputs are append-only; any failure exits with code 2.')
    sub = p.add_subparsers(dest='cmd', required=True)

    g = sub.add_parser('generate', help='write an eigenvalue run directory + tfm_b_spec.json')
    g.add_argument('--deck-dir', required=True, help='deck with geometry/materials/settings.xml '
                   '(read only)')
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--seed', type=int, required=True, help='OpenMC <seed>')
    g.add_argument('--particles', type=int, default=BUDGET_DEFAULT['particles'])
    g.add_argument('--batches', type=int, default=BUDGET_DEFAULT['batches'])
    g.add_argument('--inactive', type=int, default=BUDGET_DEFAULT['inactive'])
    g.add_argument('--meshes', default='A,R1,R2',
                   help='comma list of meshes to tally: A (exchange, required), R1, R2')
    g.add_argument('--exchange-dims', nargs=3, type=int, metavar=('NX', 'NY', 'NZ'),
                   help='override the exchange-mesh dims (sensitivity runs only)')
    g.add_argument('--exchange-lower-left', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    g.add_argument('--exchange-upper-right', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    g.add_argument('--mesh-override', nargs=10, action='append', default=[],
                   metavar=('KEY', 'NX', 'NY', 'NZ', 'X0', 'Y0', 'Z0', 'X1', 'Y1', 'Z1'),
                   help='override a mesh (A, R1, R2): dims and lower-left/upper-right bounds '
                        '[cm] (sensitivity runs only; repeatable)')

    r = sub.add_parser('run', help=f'run OpenMC in a prepared directory -> {RUN_INFO}')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (no default)')
    r.add_argument('--cross-sections', help='cross_sections.xml (default: '
                   '$OPENMC_CROSS_SECTIONS)')

    e = sub.add_parser('export', help='eigenvalue statepoint -> tfm_b_matrices.npz/.h5 + '
                       'manifest.json')
    e.add_argument('--run-dir', required=True, help='run directory (run_info.json, '
                   'tfm_b_spec.json, statepoint)')
    e.add_argument('--out-dir', required=True)
    e.add_argument('--statepoint', help='statepoint path (default: the one recorded in '
                   'run_info.json)')
    e.add_argument('--no-h5', action='store_true', help='skip the HDF5 copy')

    a = sub.add_parser('analyze', help='export dirs (seed replicas) -> analysis.json/.md, '
                       'gates.json')
    a.add_argument('--exports', nargs='+', required=True, help='export directories')
    a.add_argument('--out-dir', required=True)
    a.add_argument('--primary-seed', type=int, default=1, help='replica gated (default 1)')
    a.add_argument('--neutrality-manifest', help='neutrality manifest for G4')
    a.add_argument('--clean-base-statepoint', help='clean develop-base reference statepoint '
                   'for the extra seed-1 neutrality check of G4')
    a.add_argument('--fixed-source', help='fixed_source_check.json to cite (optional)')
    a.add_argument('--no-gates', action='store_true',
                   help='per-replica values only (sensitivity runs; a single export allowed)')

    f = sub.add_parser('fixed-source-check', help='fixed-source time-dependent check')
    fsub = f.add_subparsers(dest='fs_cmd', required=True)
    fg = fsub.add_parser('generate', help='fixed-source run directory from an eigenvalue '
                         'export (t = 0 source from its source bank)')
    fg.add_argument('--export', required=True, help='eigenvalue export dir (seed 1)')
    fg.add_argument('--out-dir', required=True)
    fg.add_argument('--particles', type=int, default=100000)
    fg.add_argument('--batches', type=int, default=20)
    fg.add_argument('--per-decade-a', type=int, default=10,
                    help='TimeFilter edges A per decade over 1e-8..1e-1 s')
    fg.add_argument('--per-decade-b', type=int, default=40,
                    help='TimeFilter edges B per decade over 1e-9..1e-1 s')
    fa = fsub.add_parser('analyze', help='containment, eigenvalue consistency, kernel '
                         'adequacy')
    fa.add_argument('--run-dir', required=True)
    fa.add_argument('--exports', nargs='+', required=True, help='eigenvalue replica exports')
    fa.add_argument('--out-dir', required=True)
    fa.add_argument('--omega-points', type=int, default=201)

    k = sub.add_parser('pk-transient', help='TFM kinetics vs point kinetics (inhour roots, '
                       'time domain)')
    k.add_argument('--export', required=True, help='export dir analysed (seed 1)')
    k.add_argument('--replicas', nargs='*', default=[], help='replica export dirs for the '
                   'uncertainty band')
    k.add_argument('--out-dir', required=True)
    k.add_argument('--meshes', default='A,R1', help='comma list of meshes (A, R1)')
    k.add_argument('--steps-dollars', default='-1,-0.5,0.1,0.3,0.5,0.8,1.2,2,3')
    k.add_argument('--time-cases', default='0.5:10,2:0.1',
                   help='comma list dollars:t_end_s for the time-domain comparison')

    s = sub.add_parser('self-test', help='verify the one-bin identities of the kinetics code')
    s.add_argument('--out', help='write the self-test record (JSON) here')

    m = sub.add_parser('summarize', help='top-level manifest.json for a run tree')
    m.add_argument('--root', required=True, help='run tree root (analysis_run)')
    m.add_argument('--out', help='manifest path (default <root>/manifest.json)')

    args = p.parse_args(argv)
    try:
        if args.cmd == 'generate':
            over = {}
            if args.exchange_dims or args.exchange_lower_left or args.exchange_upper_right:
                over['A'] = {'dims': args.exchange_dims, 'll': _floats3(args.exchange_lower_left),
                             'ur': _floats3(args.exchange_upper_right)}
            for mo in args.mesh_override:
                if mo[0] not in MESHES:
                    raise ValueError(f'unknown mesh {mo[0]}')
                over[mo[0]] = {'dims': tuple(int(x) for x in mo[1:4]),
                               'll': _floats3(mo[4:7]), 'ur': _floats3(mo[7:10])}
            out = generate(args.deck_dir, args.out_dir, args.seed,
                           {'particles': args.particles, 'batches': args.batches,
                            'inactive': args.inactive},
                           tuple(x.strip() for x in args.meshes.split(',') if x.strip()), over)
        elif args.cmd == 'run':
            out = run(args.run_dir, args.openmc_binary, args.cross_sections)
        elif args.cmd == 'export':
            out = export(args.run_dir, args.out_dir, statepoint=args.statepoint,
                         write_h5=not args.no_h5)
        elif args.cmd == 'analyze':
            out = analyze(args.exports, args.out_dir, primary_seed=args.primary_seed,
                          neutrality_manifest=args.neutrality_manifest,
                          clean_base_statepoint=args.clean_base_statepoint,
                          fixed_source=args.fixed_source, with_gates=not args.no_gates)
        elif args.cmd == 'fixed-source-check':
            if args.fs_cmd == 'generate':
                out = fixed_source_generate(args.export, args.out_dir, args.particles,
                                            args.batches, args.per_decade_a, args.per_decade_b)
            else:
                out = fixed_source_analyze(args.run_dir, args.exports, args.out_dir,
                                           args.omega_points)
        elif args.cmd == 'pk-transient':
            cases = []
            for c in args.time_cases.split(','):
                dol, tend = c.split(':')
                cases.append((float(dol), float(tend)))
            out = pk_transient(args.export, args.replicas, args.out_dir,
                               tuple(x.strip() for x in args.meshes.split(',') if x.strip()),
                               [float(x) for x in args.steps_dollars.split(',')], cases)
        elif args.cmd == 'self-test':
            rec = self_test()
            if args.out:
                _refuse_existing(Path(args.out).parent, (Path(args.out).name,))
                _write_atomic(Path(args.out), _dumps(rec))
            print(json.dumps(_finite(rec['summary']), indent=2, default=_json_default))
            out = args.out or 'self-test passed'
        else:
            out = summarize(args.root, args.out)
    except Exception as exc:  # any invalid execution exits 2 (argparse errors do too)
        print(f'tfm_b failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
