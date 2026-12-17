"""Named axes, meshes and field layouts of the TFM exports (TFM-C P1).

Every array of a TFM-A/B export is described by a :class:`FieldSpec`: a
canonical name, the mesh it lives on (``'A'``, ``'R1'``, ``'R2'``, or
``None`` for global quantities), its named axes, and the producer keys that
hold it per statistic. Canonical statistics are ``'mean'`` and ``'std'``
(the producers' ``_std_dev`` and ``_std`` suffixes both map to ``'std'``);
derived and metadata arrays carry the single statistic ``'value'``.

Axes and their explicit coordinates:

* ``family``: delayed family 1..6 at axis positions 0..5 (OpenMC
  ``DelayedGroupFilter`` order, no re-sorting); 1..C for an export with C
  families (the TFM-C P6 multigroup exports, :func:`family_axis`).
* ``born_type``: 0 = prompt-born, 1..6 (1..C) = born from delayed family
  1..6 (1..C); the position equals the coordinate (unlike ``family``).
* ``moment``: ``LifetimeMoment`` order n = 0..2 (score x tau^n, s^n).
* ``dest``, ``born``: the flat OpenMC ``RegularMesh`` bin index
  ``d = ix + nx*(iy + ny*iz)`` (x fastest) of the field's mesh, or, on a
  :class:`CylindricalMesh` (the TFM-MSRE exports), the OpenMC
  ``CylindricalMesh`` index ``d = ir + nr*(iphi + nphi*iz)`` (r fastest; one
  azimuthal bin: ``d = ir + nr*iz``). Matrices are stored ``(dest, born)``
  exactly as exported and are never re-transposed.
* ``time`` / ``time_global``: time-bin index of the fixed-source histograms;
  the bin edges [s] are carried on the axis.
* ``ix``, ``iy``, ``iz``: the 3-D view of the TFM-A inverse velocity
  (``[ix, iy, iz] = flat.reshape((nx, ny, nz), order='F')``).

Pure numpy; no OpenMC, h5py or ``tools/`` imports.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

N_FAMILIES = 6
N_BORN_TYPES = N_FAMILIES + 1
N_MOMENTS = 3
FLAT_INDEX = 'd = ix + nx*(iy + ny*iz), 0-based (OpenMC RegularMesh bin order, x fastest)'
# OpenMC structured-mesh flat bin ((k-1) n1 + (j-1)) n0 + (i-1), first index fastest
# (src/mesh.cpp at 407ddfefc): for a CylindricalMesh (r, phi, z), r fastest
CYL_FLAT_INDEX = ('d = ir + nr*(iphi + nphi*iz), 0-based (OpenMC CylindricalMesh bin order, '
                  'r fastest; one azimuthal bin: d = ir + nr*iz)')

STATS = ('mean', 'std')
VALUE = 'value'


class TFMDataError(ValueError):
    """A TFM input is refused. ``record`` holds the check record (a
    :class:`msrnoise.tfm.validate.CheckRecord`) when one was built; a CLI
    maps this exception to exit code 2."""

    def __init__(self, message: str, record=None):
        super().__init__(message)
        self.record = record


@dataclass(frozen=True, eq=False)
class Axis:
    """A named axis with explicit coordinates (``coords[position]``)."""
    name: str
    coords: np.ndarray
    description: str = ''
    mesh: str | None = None
    edges: np.ndarray | None = None
    unit: str | None = None

    @property
    def size(self) -> int:
        return int(len(self.coords))

    def position(self, coord) -> int:
        """Axis position of a coordinate value (e.g. family 3 -> 2)."""
        hits = np.flatnonzero(np.asarray(self.coords) == coord)
        if hits.size != 1:
            raise KeyError(f'axis {self.name!r} has no coordinate {coord!r}')
        return int(hits[0])

    def to_dict(self) -> dict:
        d = {'name': self.name, 'size': self.size, 'description': self.description}
        if self.size <= 16:
            d['coords'] = [int(c) for c in self.coords]
        else:
            d['coords'] = f'{int(self.coords[0])}..{int(self.coords[-1])}'
        if self.mesh is not None:
            d['mesh'] = self.mesh
        if self.edges is not None:
            d['edges_n'] = int(len(self.edges))
        if self.unit is not None:
            d['unit'] = self.unit
        return d


FAMILY = Axis('family', np.arange(1, N_FAMILIES + 1),
              'delayed family f = 1..6 at axis position f - 1 (OpenMC DelayedGroupFilter order)')
BORN_TYPE = Axis('born_type', np.arange(N_BORN_TYPES),
                 '0 = prompt-born, i = 1..6 born from delayed family i (position = coordinate)')
MOMENT = Axis('moment', np.arange(N_MOMENTS),
              'LifetimeMoment n = 0..2: score x tau^n, tau = time since birth [s^n]')
FIXED_AXES = {a.name: a for a in (FAMILY, BORN_TYPE, MOMENT)}


def family_axis(n_families: int = N_FAMILIES) -> Axis:
    """The ``family`` axis of an export with ``n_families`` delayed families
    (``FAMILY`` for the 6 of TFM-A/B)."""
    if n_families == N_FAMILIES:
        return FAMILY
    return Axis('family', np.arange(1, n_families + 1),
                f'delayed family f = 1..{n_families} at axis position f - 1 (OpenMC '
                'DelayedGroupFilter order)')


def born_type_axis(n_families: int = N_FAMILIES) -> Axis:
    """The ``born_type`` axis (0 = prompt-born, 1..C) of an export with C
    delayed families (``BORN_TYPE`` for C = 6)."""
    if n_families == N_FAMILIES:
        return BORN_TYPE
    return Axis('born_type', np.arange(n_families + 1),
                f'0 = prompt-born, i = 1..{n_families} born from delayed family i '
                '(position = coordinate)')


def fixed_axes(n_families: int = N_FAMILIES) -> dict:
    """The fixed axes (family, born_type, moment) for C delayed families."""
    return {'family': family_axis(n_families), 'born_type': born_type_axis(n_families),
            'moment': MOMENT}
MESH_AXES = ('dest', 'born')
TIME_AXES = ('time', 'time_global')
TIME_EDGE_AXES = {'time_edge': 'time', 'time_global_edge': 'time_global'}
XYZ_AXES = ('ix', 'iy', 'iz')


@dataclass(frozen=True)
class Mesh:
    """A regular mesh of an export. ``lower_left``/``upper_right`` are None
    when the producer does not record them (then ``sha256`` is None and only
    the dims can be compared)."""
    key: str
    dims: tuple
    lower_left: tuple | None = None
    upper_right: tuple | None = None

    @property
    def n_bins(self) -> int:
        return int(np.prod(self.dims))

    @property
    def sha256(self) -> str | None:
        """sha256 of the canonical JSON of (type, dims, corners, flat index):
        the mesh hash compared across artifacts."""
        if self.lower_left is None or self.upper_right is None:
            return None
        payload = {'type': 'regular', 'dims': [int(x) for x in self.dims],
                   'lower_left': [float(x) for x in self.lower_left],
                   'upper_right': [float(x) for x in self.upper_right],
                   'flat_index': FLAT_INDEX}
        text = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(text.encode()).hexdigest()

    def axis(self, name: str) -> Axis:
        if name not in MESH_AXES:
            raise KeyError(name)
        what = 'destination' if name == 'dest' else 'birth'
        return Axis(name, np.arange(self.n_bins),
                    f'{what} bin: flat mesh index {FLAT_INDEX}', mesh=self.key)

    def xyz_axis(self, name: str) -> Axis:
        i = XYZ_AXES.index(name)
        return Axis(name, np.arange(int(self.dims[i])), f'mesh index along {name[1]}',
                    mesh=self.key)

    def to_dict(self) -> dict:
        return {'key': self.key, 'dims': [int(x) for x in self.dims],
                'lower_left': None if self.lower_left is None else
                [float(x) for x in self.lower_left],
                'upper_right': None if self.upper_right is None else
                [float(x) for x in self.upper_right],
                'n_bins': self.n_bins, 'sha256': self.sha256}


@dataclass(frozen=True)
class CylindricalMesh:
    """A cylindrical (r, phi, z) mesh of an export (OpenMC ``CylindricalMesh``;
    the TFM-MSRE meshes C1 and C2). Edges are the exported doubles, strictly
    increasing; the flat bin index is :data:`CYL_FLAT_INDEX` (r fastest).
    ``dims`` is (nr, nphi, nz). It has no corners (``lower_left`` and
    ``upper_right`` are None) and no ``ix``/``iy``/``iz`` axes."""
    key: str
    r_edges: tuple
    phi_edges: tuple
    z_edges: tuple
    origin: tuple = (0.0, 0.0, 0.0)

    lower_left = None
    upper_right = None
    kind = 'cylindrical'

    @property
    def dims(self) -> tuple:
        return (len(self.r_edges) - 1, len(self.phi_edges) - 1, len(self.z_edges) - 1)

    @property
    def n_bins(self) -> int:
        return int(np.prod(self.dims))

    @property
    def sha256(self) -> str:
        """sha256 of the canonical JSON of (type, edges, origin, flat index)."""
        payload = {'type': 'cylindrical', 'r_edges': [float(x) for x in self.r_edges],
                   'phi_edges': [float(x) for x in self.phi_edges],
                   'z_edges': [float(x) for x in self.z_edges],
                   'origin': [float(x) for x in self.origin], 'flat_index': CYL_FLAT_INDEX}
        text = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(text.encode()).hexdigest()

    def axis(self, name: str) -> Axis:
        if name not in MESH_AXES:
            raise KeyError(name)
        what = 'destination' if name == 'dest' else 'birth'
        return Axis(name, np.arange(self.n_bins),
                    f'{what} bin: flat mesh index {CYL_FLAT_INDEX}', mesh=self.key)

    def xyz_axis(self, name: str) -> Axis:
        raise KeyError(f'cylindrical mesh {self.key}: no axis {name!r} (no ix/iy/iz view)')

    def bin_volumes(self) -> np.ndarray:
        """Geometric bin volumes [cm^3] on the flat index:
        (r_{i+1}^2 - r_i^2)/2 (phi_{j+1} - phi_j)(z_{k+1} - z_k)."""
        r = np.asarray(self.r_edges, dtype=float)
        p = np.asarray(self.phi_edges, dtype=float)
        z = np.asarray(self.z_edges, dtype=float)
        ring = 0.5 * (r[1:] ** 2 - r[:-1] ** 2)
        v = np.diff(z)[:, None, None] * np.diff(p)[None, :, None] * ring[None, None, :]
        return v.ravel()                            # (iz, iphi, ir) C order = CYL_FLAT_INDEX

    def nesting_map(self, coarse: 'CylindricalMesh') -> np.ndarray | None:
        """Flat index of the ``coarse`` bin holding each bin of this mesh, or
        None unless ``coarse`` is nested in this mesh exactly: same origin,
        and every coarse edge (r, phi, z) is one of this mesh's edges (equal
        doubles) with both outer edges shared."""
        if tuple(map(float, coarse.origin)) != tuple(map(float, self.origin)):
            return None
        idx = []
        for fine, crs in ((self.r_edges, coarse.r_edges), (self.phi_edges, coarse.phi_edges),
                          (self.z_edges, coarse.z_edges)):
            f = np.asarray(fine, dtype=float)
            c = np.asarray(crs, dtype=float)
            if c[0] != f[0] or c[-1] != f[-1] or not np.all(np.isin(c, f)):
                return None
            # fine bin i lies in coarse bin j with c[j] <= f[i] < c[j + 1]
            idx.append(np.searchsorted(c, f[:-1], side='right') - 1)
        ir, ip, iz = idx
        nr, nphi = coarse.dims[0], coarse.dims[1]
        m = ir[None, None, :] + nr * (ip[None, :, None] + nphi * iz[:, None, None])
        return m.ravel().astype(np.int64)

    def to_dict(self) -> dict:
        return {'key': self.key, 'type': 'cylindrical', 'dims': [int(x) for x in self.dims],
                'r_edges': [float(x) for x in self.r_edges],
                'phi_edges': [float(x) for x in self.phi_edges],
                'z_edges': [float(x) for x in self.z_edges],
                'origin': [float(x) for x in self.origin], 'n_bins': self.n_bins,
                'flat_index': CYL_FLAT_INDEX, 'sha256': self.sha256}


@dataclass(frozen=True)
class FieldSpec:
    """One canonical field of an export.

    keys: ((canonical statistic, producer npz/h5 key), ...).
    kind: 'tally' (MC means/std), 'derived' (computed by the exporter), or
    'meta' (mesh descriptors, edges).
    dtype: 'f8' (float64), 'int' (any signed integer) or 'i1' (int8).
    sign: value rule applied by the validator: 'nonneg' (to -1e-12 x max),
    'positive', 'relerr' (>= 0 or the -1 sentinel), 'any' (finite only).
    """
    name: str
    mesh: str | None
    dims: tuple
    keys: tuple
    unit: str
    kind: str = 'tally'
    dtype: str = 'f8'
    sign: str = 'nonneg'

    @property
    def stats(self) -> tuple:
        return tuple(s for s, _ in self.keys)

    def key(self, stat: str) -> str:
        for s, k in self.keys:
            if s == stat:
                return k
        raise KeyError(f'field {self.name!r} (mesh {self.mesh}) has no statistic {stat!r}; '
                       f'available: {self.stats}')

    @property
    def ident(self) -> tuple:
        return (self.mesh, self.name)


def tally(name, mesh, dims, key_stem, unit, std_suffix, sign='nonneg') -> FieldSpec:
    """A tally field with mean/std keys ``<stem>_mean`` and ``<stem><std_suffix>``."""
    return FieldSpec(name, mesh, tuple(dims), (('mean', f'{key_stem}_mean'),
                                               ('std', f'{key_stem}{std_suffix}')),
                     unit, 'tally', 'f8', sign)


def derived(name, mesh, dims, key, unit, dtype='f8', sign='nonneg', kind='derived') -> FieldSpec:
    """A single-array field (statistic ``'value'``)."""
    return FieldSpec(name, mesh, tuple(dims), ((VALUE, key),), unit, kind, dtype, sign)


def shape_of(spec: FieldSpec, meshes: dict, time_bins: dict | None = None,
             n_families: int = N_FAMILIES) -> tuple:
    """Expected array shape of a field from its axes (``family`` has
    ``n_families`` positions, ``born_type`` one more)."""
    fixed = fixed_axes(n_families)
    out = []
    for ax in spec.dims:
        if ax in fixed:
            out.append(fixed[ax].size)
        elif ax in MESH_AXES:
            out.append(meshes[spec.mesh].n_bins)
        elif ax in XYZ_AXES:
            out.append(int(meshes[spec.mesh].dims[XYZ_AXES.index(ax)]))
        elif ax in TIME_AXES:
            out.append(int((time_bins or {})[ax]))
        elif ax in TIME_EDGE_AXES:
            out.append(int((time_bins or {})[TIME_EDGE_AXES[ax]]) + 1)
        elif ax == 'xyz':
            out.append(3)
        else:
            raise KeyError(f'unknown axis {ax!r}')
    return tuple(out)
