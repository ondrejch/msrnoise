"""Producer registry and file readers of the TFM exports.

An export is an npz with a ``manifest.json``. Two forms are read:

* the public form, written by ``tools/tfm_openmc.py`` from the statepoint of anybody's OpenMC
  build: its manifest carries ``producer: openmc-tfm``, a ``version``, and a ``kind``
  (:mod:`msrnoise.tfm.openmc_export`);
* earlier forms, identified by the (phase, kind, artifact_schema_version) of their manifest and
  listed in :data:`PRODUCERS`, which only an optional module fills; without it such an export is
  refused.

A :class:`Producer` names the files and the role of an export; its :class:`Rules` say how the
fields, the meshes, and the fixed strings of the manifest are found, and what the checks of
:mod:`msrnoise.tfm.validate` do where producers differ. ``h5py`` is imported lazily inside the
HDF5 readers only (the ``[io]`` extra). Nothing here imports ``openmc`` or ``tools/``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .layout import CylindricalMesh, Mesh, TFMDataError, derived, tally

MAX_FAMILIES = 8            # OpenMC MAX_DELAYED_GROUPS
TWO_PI = 2.0 * np.pi

U_PER_SN = 'per source neutron'
U_MOM = 'base score x s^n per source neutron'
FUELED_TAU = 1e-9           # a bin holds fuel when salt volume > FUELED_TAU x bin volume

# Wording of the check records that may differ from producer to producer (Rules.text).
TEXT = {
    'born_type_sum_key': '{mesh}.sum_over_born_type_{k}_rel',
    'born_type_sum_reference': 'the array without born type',
    'judged_by': '',
    'nesting': 'every coarse edge one of the fine doubles',
    'typeblind': ('type-blind operator (no born-type arrays): its delayed fraction is biased; '
                  'pass allow_typeblind=True to use it anyway'),
    'no_time_moments': 'no time moments; kinetics needs lifetime-moment tallies',
    'no_kernel_fallback': ('two_moment kernel from the eigenvalue moments; never a constant '
                           'default'),
    'column_kernels': 'delayed-column kernels',
    'column_replicas': 'delayed columns need exports of a model with fuel salt',
    'fuel_salt_exports': 'exports with fuel salt',
    'column_kernel_term': 'the rule of a fixed-source kernel set, used',
    'parameter_convention': 'as in the gate record',
    'residue_split': 'split by part',
    'no_kernel_share': 'no-kernel share',
    'column_aggregation': (
        'a mesh other than the source mesh: the fuel-volume-weighted aggregation of the '
        'source-mesh per-birth columns and moments over the fueled source bins of each coarse '
        'born bin (weights V[b] / sum over the coarse bin\'s source bins; V = the kernel\'s '
        'salt_eq_volume_cm3), destinations summed by nesting')}


class Rules:
    """What differs between producers, as methods of one object per form of export. The base
    class holds the defaults; ``ctx`` is the state of one :func:`msrnoise.tfm.validate.
    open_artifact` call, ``rec`` the :class:`msrnoise.tfm.validate.CheckRecord` of a set."""

    text = TEXT
    bin_volume_rtol = 1e-14       # stored bin volumes against the volumes of the mesh edges
    salt_volume_rtol = 1e-12      # salt volume <= bin volume x (1 + salt_volume_rtol)
    kernel_source_converged = True   # the source of a time kernel is the converged fission source
    nested_meshes = True          # a cylindrical mesh that is not nested in a finer one is refused

    # -- reading
    def n_families(self, producer, manifest) -> int:
        raise NotImplementedError

    def fixed_source_mesh(self, producer, manifest) -> str:
        raise NotImplementedError

    def field_specs(self, producer, manifest) -> list:
        raise NotImplementedError

    def manifest_meshes(self, producer, manifest, spec=None, npz_dims=None) -> dict:
        raise NotImplementedError

    def fixed_strings(self, producer, manifest, fields) -> dict:
        raise NotImplementedError

    def recorded_npz(self, producer, manifest) -> tuple:
        """(sha256 of the npz that the manifest records, why the record is wrong or None)."""
        shas = manifest.get('artifacts_sha256')
        return (shas.get(producer.npz_name) if isinstance(shas, dict) else None), None

    def nan_allowed(self, producer, manifest) -> dict:
        """{npz key: (manifest path of the exported value, reason)} of the keys that may hold
        NaN where the manifest holds null."""
        return NAN_ALLOWED.get(producer.key, {})

    # -- checks of one export
    def chain_checks(self, ctx) -> tuple:
        """Functions of ``ctx`` that make up the check ``provenance_chain``."""
        return ()

    def extra_checks(self, producer) -> tuple:
        """((check name, function of ctx), ...) recorded after CHECK_ORDER."""
        return ()

    def self_checks(self, ctx) -> None:
        raise NotImplementedError

    def born_type_meshes(self, ctx) -> list:
        raise NotImplementedError

    def derived(self, ctx, acc) -> bool:
        """Derived arrays that only this form has; True when nothing else is to be checked."""
        return False

    def kernel_edges(self, ctx, acc) -> None:
        """Further conditions on the time edges of a fixed-source kernel."""

    def kernel_sum_rtol(self, ctx, acc, rtol: float) -> float:
        """The limit of sum_j A_j = M0 of a fixed-source kernel (``rtol``: the default)."""
        return rtol

    def provenance(self, ctx) -> dict:
        raise NotImplementedError

    # -- checks of a set
    def known_build(self, build: tuple):
        """The build as a value to compare, or None when it is unknown."""
        return list(build) if all(build) else None

    def decks(self, datasets) -> list:
        """One sha256 per export that stands for its model in a set; None when unknown."""
        return [d.provenance.get('deck_sha256') for d in datasets]

    def link_builds(self, rec, datasets, labels, distinct, gate_records) -> None:
        """``compatibility_build`` of a set whose builds differ or are unknown."""
        rec.add('compatibility_build', False,
                values={'mode': 'one_build', 'builds': [list(b) for b in distinct]},
                detail=f'more than one OpenMC build, or an unknown one: '
                       f'{[list(b) for b in distinct]}')

    def replicas(self, rec, datasets) -> None:
        """Further conditions on a replica set."""

    def before_binding(self, rec, kernels, replicas) -> None:
        """Further conditions on fixed-source kernels and the exports they are bound to."""

    def run_inputs(self, ds) -> dict:
        """{input file of the run: sha256} of a fixed-source kernel."""
        return {}

    def source_sha256(self, ds, inputs):
        """sha256 of the source file of a fixed-source kernel; None when unknown."""
        return inputs.get('source.h5')

    # -- delayed-column kernels
    def fuel_salt(self, ds) -> bool:
        """The export is one of a model with fuel salt (volumes per bin)."""
        return False

    def volume_pins(self, ds) -> tuple:
        """(sha256 of the volume record, sha256 of its npz) that the export names; a None is
        something that this form of export does not name."""
        return None, None

    carries_flow_volumes = False  # flow_volumes gives what a flow network needs

    def flow_volumes(self, ds, mesh: str) -> dict:
        """The volumes per bin of ``mesh`` for a flow network, from an export that carries them:
        ``arrays`` (``bin_volume``, ``salt_volume``, ``salt_eq_volume``, ``fueled_bins``),
        ``mesh_as_defined`` (the mesh is the one that its key stands for), and ``source`` (what
        the manifest says of the file of the volumes)."""
        raise NotImplementedError

    def source_mesh(self, manifest) -> str:
        return 'C2'

    def missing_columns(self, ids, kernels, replicas, mesh) -> list:
        """What the exports lack of the arrays that a set of delayed-column kernels needs."""
        return []

    def column_build(self, rec, ids, kernels, replicas) -> None:
        raise NotImplementedError

    def column_opt_in(self, rec, ids, kernels) -> None:
        raise NotImplementedError

    def column_data(self, rec, ids, kernels, replicas) -> None:
        raise NotImplementedError

    def column_sources(self, ids, kernels) -> tuple:
        """(notes, values, {id: tallies.xml sha256}) of a set of delayed-column kernels: what
        is wrong with its sources, and what the record keeps of them."""
        raise NotImplementedError


DEFAULT_RULES = Rules()


def build_record_pin():
    """The sha256 of the one cluster build record that kernels may be bound with; None where
    no such record is known."""
    return None


def rules_of(producer) -> Rules:
    return getattr(producer, 'rules', None) or DEFAULT_RULES


# --------------------------------------------------------------------- registry

@dataclass(frozen=True)
class Producer:
    """A registered TFM exporter (one artifact layout)."""
    phase: str
    kind: str | None
    version: int
    label: str
    role: str                 # 'eigenvalue' or 'fixed_source'
    manifest_name: str
    npz_name: str
    h5_name: str | None
    std_suffix: str
    time_moments: bool
    born_type: bool
    run_tool: str             # run_info 'tool' value of the producing run
    description: str
    spec_name: str = 'tfm_b_spec.json'   # run spec next to run_info (fixed-source chain)
    rules: Rules = field(default=DEFAULT_RULES, compare=False, repr=False)

    @property
    def key(self) -> tuple:
        return (self.phase, self.kind, self.version)

    def to_dict(self) -> dict:
        return {'phase': self.phase, 'kind': self.kind, 'artifact_schema_version': self.version,
                'label': self.label, 'role': self.role, 'time_moments': self.time_moments,
                'born_type': self.born_type}


# Filled by an optional module when it is present.
PRODUCERS: dict = {}              # producer_key -> Producer
REFUSED_PRODUCERS: dict = {}      # producer_key -> why it is refused
NAN_ALLOWED: dict = {}            # producer_key -> {npz key: (manifest path, reason)}
MANIFEST_NAMES = ('manifest.json',)
IDENTITY_ANALYSIS_PHASE = None    # 'phase' of the reference file of verification.identity
VOLUME_RECORD_PHASE = None        # 'phase' of a volume record; None: no such file is read
UNKNOWN_PRODUCER = ('unknown producer {key}: this package reads the exports of '
                    'tools/tfm_openmc.py (manifest key "producer": "openmc-tfm"); write the '
                    'export again from its statepoint with that tool')


def producer_key(manifest: dict) -> tuple:
    """(phase, kind, artifact_schema_version) of a manifest; kind is None when
    absent. An export of tools/tfm_openmc.py: ('openmc-tfm', kind, version)."""
    if not isinstance(manifest, dict):
        raise TFMDataError('manifest is not a JSON object')
    if openmc_export.is_export(manifest):
        return openmc_export.export_key(manifest)
    return (manifest.get('phase'), manifest.get('kind'), manifest.get('artifact_schema_version'))


def lookup_producer(manifest: dict) -> Producer:
    """The producer of a manifest: the one built from the manifest of a tools/tfm_openmc.py
    export, else the registered one. TFMDataError for a refused or unknown producer."""
    if openmc_export.is_export(manifest):
        return openmc_export.producer_of(manifest)
    key = producer_key(manifest)
    if any(isinstance(k, (list, dict)) for k in key):       # no name of a producer
        raise TFMDataError(UNKNOWN_PRODUCER.format(key=key, registered=sorted(map(str, PRODUCERS))))
    if key in REFUSED_PRODUCERS:
        raise TFMDataError(f'producer {key} refused: {REFUSED_PRODUCERS[key]}')
    if key not in PRODUCERS:
        raise TFMDataError(UNKNOWN_PRODUCER.format(
            key=key, registered=sorted(map(str, PRODUCERS))))
    return PRODUCERS[key]


def find_manifest(path) -> Path:
    """Manifest of an artifact: ``path`` itself when it is a file, otherwise
    the first of :data:`MANIFEST_NAMES` in the directory. TFMDataError when none exists."""
    p = Path(path)
    if p.is_file():
        return p
    if not p.is_dir():
        raise TFMDataError(f'{p}: no such artifact directory or manifest file')
    for name in MANIFEST_NAMES:
        if (p / name).is_file():
            return p / name
    raise TFMDataError(f'{p}: manifest missing (none of {list(MANIFEST_NAMES)})')


def read_manifest(path) -> tuple[Path, dict]:
    mpath = find_manifest(path)
    try:
        manifest = json.loads(mpath.read_text())
    except (OSError, ValueError, RecursionError) as exc:
        raise TFMDataError(f'{mpath}: unreadable manifest: {exc}') from exc
    if not isinstance(manifest, dict):
        raise TFMDataError(f'{mpath}: manifest is not a JSON object')
    return mpath, manifest


# ---------------------------------------------------------------------- fields

BT_MOMENT_FIELDS = {'bt_nu_fission_mom': 'nu_fission_mom',
                    'bt_prompt_nu_fission_mom': 'prompt_nu_fission_mom',
                    'bt_delayed_nu_fission_mom': 'delayed_nu_fission_mom'}
BT_MOMENT_DIMS = {'bt_nu_fission_mom': ('born_type', 'moment', 'dest', 'born'),
                  'bt_prompt_nu_fission_mom': ('born_type', 'moment', 'dest', 'born'),
                  'bt_delayed_nu_fission_mom': ('born_type', 'moment', 'dest', 'born', 'family')}


def bt_moment_fields(prefix: str, mesh: str, sfx: str, *, delayed: bool) -> list:
    """The born-type moment tallies of one mesh (born type first, then moment, then
    (dest, born)[, family]): ``bt_nu_fission_mom``, ``bt_prompt_nu_fission_mom`` and, where
    the delayed element moments are tallied, ``bt_delayed_nu_fission_mom``."""
    names = list(BT_MOMENT_FIELDS) if delayed else list(BT_MOMENT_FIELDS)[:2]
    return [tally(name, mesh, BT_MOMENT_DIMS[name], f'{prefix}{name}', U_MOM, sfx)
            for name in names]


def _fields_kernel(producer: Producer, m: str) -> list:
    """Fields of a one-mesh fixed-source kernel with unprefixed keys on mesh ``m``."""
    sfx = producer.std_suffix
    return [tally('nu_fission_time', m, ('dest', 'born', 'time'), 'A', U_PER_SN, sfx),
            tally('nu_fission_mom', m, ('moment', 'dest', 'born'), 'M', U_MOM, sfx),
            tally('nu_fission_time_global', None, ('time_global',), 'hist_B', U_PER_SN, sfx),
            tally('nu_fission_mom_global', None, ('moment',), 'global_moments', U_MOM, sfx),
            tally('nu_fission_time_mom_global', None, ('moment', 'time_global'),
                  'time_bin_moments_B', U_MOM, sfx),
            derived('time_edges', m, ('time_edge',), 'edges_A_s', 's', kind='meta'),
            derived('time_global_edges', None, ('time_global_edge',), 'edges_B_s', 's',
                    kind='meta'),
            derived('mesh_dims', m, ('xyz',), 'mesh_dims', '1', 'int', 'positive', 'meta'),
            derived('mesh_lower_left', m, ('xyz',), 'mesh_lower_left', 'cm', 'f8', 'any', 'meta'),
            derived('mesh_upper_right', m, ('xyz',), 'mesh_upper_right', 'cm', 'f8', 'any',
                    'meta')]


# ---------------------------------------------------------------------- meshes

def _numbers(v, types) -> bool:
    """v is a list of numbers of these types; a bool is not a number."""
    return isinstance(v, list) and all(
        isinstance(x, types) and not isinstance(x, bool) for x in v)


def _mesh_from(key: str, m: dict) -> Mesh:
    """A regular mesh descriptor: dims three positive integers, corners three
    finite numbers each; a string, a bool, or a fractional dimension is
    refused, never converted."""
    try:
        dims, ll, ur = m['dims'], m['lower_left'], m['upper_right']
    except (KeyError, TypeError) as exc:
        raise TFMDataError(f'mesh {key}: malformed descriptor ({exc})') from exc
    if not _numbers(dims, int):
        raise TFMDataError(f'mesh {key}: malformed descriptor (dims {dims!r} are not integers)')
    if not (_numbers(ll, (int, float)) and _numbers(ur, (int, float))):
        raise TFMDataError(f'mesh {key}: malformed descriptor (corners {ll!r}, {ur!r} are not '
                           f'numbers)')
    dims = tuple(dims)
    try:
        ll, ur = tuple(float(x) for x in ll), tuple(float(x) for x in ur)
    except OverflowError as exc:
        raise TFMDataError(f'mesh {key}: malformed descriptor ({exc})') from exc
    if len(dims) != 3 or len(ll) != 3 or len(ur) != 3 or min(dims) < 1 \
            or not all(np.isfinite(ll + ur)) or not all(a < b for a, b in zip(ll, ur)):
        raise TFMDataError(f'mesh {key}: invalid regular mesh {dims} {ll} {ur}')
    return Mesh(key, dims, ll, ur)


def _edges(key: str, m: dict, name: str) -> tuple:
    v = m.get(name)
    if not (isinstance(v, list) and len(v) >= 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
        raise TFMDataError(f'mesh {key}: {name} {v!r} is not a list of at least two numbers')
    e = tuple(float(x) for x in v)
    if not all(np.isfinite(e)) or not all(a < b for a, b in zip(e, e[1:])):
        raise TFMDataError(f'mesh {key}: {name} {list(e)} is not finite and strictly increasing')
    return e


def _cyl_mesh_from(key: str, m: dict) -> CylindricalMesh:
    """A cylindrical mesh descriptor: r, phi and z edges finite and strictly
    increasing, r >= 0, phi within [0, 2 pi], a finite origin; nr, nphi, nz
    and n_bins, when written, consistent with the edges; the flat-index text
    is a fixed string (checked by the validator)."""
    if not isinstance(m, dict) or m.get('type') != 'cylindrical':
        raise TFMDataError(f'mesh {key}: not a cylindrical mesh descriptor')
    r, phi, z = (_edges(key, m, n) for n in ('r_edges', 'phi_edges', 'z_edges'))
    if r[0] < 0.0:
        raise TFMDataError(f'mesh {key}: negative radius {r[0]}')
    if phi[0] < 0.0 or phi[-1] > TWO_PI:
        raise TFMDataError(f'mesh {key}: phi edges {list(phi)} outside [0, 2 pi]')
    o = m.get('origin')
    if not (isinstance(o, list) and len(o) == 3 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)
            for x in o)):
        raise TFMDataError(f'mesh {key}: origin {o!r} is not three finite numbers')
    mesh = CylindricalMesh(key, r, phi, z, tuple(float(x) for x in o))
    got = {'nr': mesh.dims[0], 'nphi': mesh.dims[1], 'nz': mesh.dims[2], 'n_bins': mesh.n_bins}
    bad = {k: m[k] for k in got if k in m and m[k] != got[k]}
    if bad:
        raise TFMDataError(f'mesh {key}: {bad} inconsistent with the edges {got}')
    return mesh


# ---------------------------------------------------- what the producer decides

def n_families(producer: Producer, manifest: dict) -> int:
    """Delayed families of an artifact."""
    return rules_of(producer).n_families(producer, manifest)


def fixed_source_mesh(producer: Producer, manifest: dict) -> str:
    """Mesh key of a fixed-source kernel."""
    return rules_of(producer).fixed_source_mesh(producer, manifest)


def field_specs(producer: Producer, manifest: dict) -> list:
    """Canonical fields of an artifact of this producer."""
    return rules_of(producer).field_specs(producer, manifest)


def manifest_meshes(producer: Producer, manifest: dict, spec: dict | None = None,
                    npz_dims=None) -> dict:
    """Meshes of an artifact by key (``spec``: the verified run specification, ``npz_dims``:
    the npz ``mesh_dims``, for exports whose manifest describes no mesh)."""
    return rules_of(producer).manifest_meshes(producer, manifest, spec=spec, npz_dims=npz_dims)


def fixed_strings(producer: Producer, manifest: dict, fields: list) -> dict:
    """{'<check>': (manifest path tuple, expected value)} per producer; an entry None means
    'this producer writes none' and is recorded as such."""
    return rules_of(producer).fixed_strings(producer, manifest, fields)


def manifest_get(manifest: dict, path: tuple):
    """Value at a key path of a manifest (KeyError when absent)."""
    cur = manifest
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError('.'.join(path))
        cur = cur[k]
    return cur


# --------------------------------------------------------------- file readers

def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def npz_keys(path) -> list:
    with np.load(path, allow_pickle=False) as z:
        return list(z.files)


def read_npz(path, key: str) -> np.ndarray:
    """One array of an npz (only that member is decompressed)."""
    with np.load(path, allow_pickle=False) as z:
        if key not in z.files:
            raise TFMDataError(f'{path}: key {key!r} missing')
        return z[key]


def _h5py():
    try:
        import h5py
    except ImportError as exc:   # pragma: no cover - exercised only without the [io] extra
        raise ImportError('reading the HDF5 copy of a TFM export needs h5py '
                          '(pip install msrnoise[io])') from exc
    return h5py


def h5_keys(path) -> list:
    h5py = _h5py()
    with h5py.File(path, 'r') as f:
        return sorted(f.keys())


def read_h5(path, key: str) -> np.ndarray:
    """One dataset of an HDF5 export (h5py imported lazily)."""
    h5py = _h5py()
    with h5py.File(path, 'r') as f:
        if key not in f:
            raise TFMDataError(f'{path}: key {key!r} missing')
        return np.asarray(f[key][()])


from . import openmc_export  # noqa: E402 - it builds on the names above
