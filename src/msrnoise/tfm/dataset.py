"""Canonical TFM dataset: named axes, explicit coordinates, lazy per-key
loading and provenance (TFM-C P1).

A :class:`TFMDataset` is built by :func:`msrnoise.tfm.validate.open_artifact`
after every refusal check of the artifact has run; it never holds the
arrays. :meth:`TFMDataset.load` decompresses one producer key per call (the
npz member, or the HDF5 dataset with ``source='h5'``), so peak memory stays
at one array plus the caller's working set. Before each load the file's size
and mtime are compared with the values seen at validation; a changed file is
refused.

Fields are addressed by canonical name and mesh, e.g.
``ds.load('nu_fission_mom', 'R1')`` -> array with axes
``('moment', 'dest', 'born')``. Arrays are returned exactly as exported:
matrices stay ``(dest, born)``, empty columns stay zero, and nothing is
renormalized.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import readers
from .layout import (MESH_AXES, N_FAMILIES, TIME_AXES, TIME_EDGE_AXES, XYZ_AXES, Axis,
                     FieldSpec, TFMDataError, fixed_axes)

XYZ = Axis('xyz', np.arange(3), 'x, y, z component')


class TFMDataset:
    """One validated TFM artifact (see the module docstring)."""

    def __init__(self, *, root, manifest_path, manifest: dict, manifest_sha256: str,
                 producer: readers.Producer, meshes: dict, fields: list, files: dict,
                 time_edges: dict, provenance: dict, record, n_families: int = N_FAMILIES):
        self.root = Path(root)
        self.manifest_path = Path(manifest_path)
        self.manifest = manifest
        self.manifest_sha256 = manifest_sha256
        self.producer = producer
        self.meshes = dict(meshes)
        self._fields = {f.ident: f for f in fields}
        self.files = dict(files)                  # 'npz' / 'h5' -> {'path', 'sha256', ...}
        self.time_edges = dict(time_edges)        # axis name -> edges [s]
        self.provenance = dict(provenance)
        self.checks = record
        self.n_families = int(n_families)          # delayed families C (6 for TFM-A/B)
        self._fixed_axes = fixed_axes(self.n_families)

    # ---------------------------------------------------------------- identity
    @property
    def key(self) -> tuple:
        return self.producer.key

    @property
    def label(self) -> str:
        """Short identifier: producer label, seed and the last two path parts."""
        seed = self.provenance.get('seed')
        where = '/'.join(self.root.parts[-2:])
        return f'{self.producer.label}:seed{seed}:{where}'

    @property
    def seed(self):
        return self.provenance.get('seed')

    @property
    def statepoint_sha256(self):
        return self.provenance.get('statepoint_sha256')

    @property
    def build(self) -> tuple:
        """(libopenmc sha256, printed commit hash) of the producing binary."""
        b = self.provenance.get('build') or {}
        return (b.get('libopenmc_sha256'), b.get('commit_hash_printed'))

    # ------------------------------------------------------------------ fields
    def field_list(self) -> list:
        return list(self._fields.values())

    def has(self, name: str, mesh: str | None = None) -> bool:
        try:
            self.field(name, mesh)
        except KeyError:
            return False
        return True

    def field(self, name: str, mesh: str | None = None) -> FieldSpec:
        """FieldSpec of (mesh, name). With mesh None, a field that exists on
        exactly one mesh (or globally) is returned."""
        if (mesh, name) in self._fields:
            return self._fields[(mesh, name)]
        if mesh is None:
            hits = [f for (m, n), f in self._fields.items() if n == name]
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                raise KeyError(f'field {name!r} exists on meshes '
                               f'{sorted(str(f.mesh) for f in hits)}; pass mesh=')
        raise KeyError(f'{self.producer.label}: no field {name!r} on mesh {mesh}')

    def axis(self, name: str, mesh: str | None = None) -> Axis:
        """The named axis (mesh axes need the field's mesh; ``family`` has the
        artifact's C positions)."""
        if name in self._fixed_axes:
            return self._fixed_axes[name]
        if name in MESH_AXES:
            return self.meshes[mesh].axis(name)
        if name in XYZ_AXES:
            return self.meshes[mesh].xyz_axis(name)
        if name in TIME_AXES:
            e = self.time_edges[name]
            return Axis(name, np.arange(len(e) - 1), 'time bin [edges[j], edges[j+1]) after '
                        'birth [s]', edges=e, unit='s')
        if name in TIME_EDGE_AXES:
            e = self.time_edges[TIME_EDGE_AXES[name]]
            return Axis(name, np.arange(len(e)), 'time bin edge index', unit='s')
        if name == 'xyz':
            return XYZ
        raise KeyError(f'unknown axis {name!r}')

    def axes(self, name: str, mesh: str | None = None) -> tuple:
        f = self.field(name, mesh)
        return tuple(self.axis(a, f.mesh) for a in f.dims)

    def dims(self, name: str, mesh: str | None = None) -> tuple:
        return self.field(name, mesh).dims

    def load(self, name: str, mesh: str | None = None, stat: str | None = None,
             source: str = 'npz') -> np.ndarray:
        """One array, decompressed on demand. stat: 'mean' (default for
        tallies), 'std', or 'value' (derived/meta fields). source 'npz' or
        'h5' (h5py imported lazily)."""
        f = self.field(name, mesh)
        if stat is None:
            stat = f.stats[0]
        key = f.key(stat)
        return self.load_key(key, source)

    def load_key(self, key: str, source: str = 'npz') -> np.ndarray:
        """One producer key (as stored), after the unchanged-file check."""
        if source not in self.files:
            raise TFMDataError(f'{self.root}: no {source} file was validated for this artifact')
        info = self.files[source]
        path = Path(info['path'])
        st = os.stat(path)
        if (st.st_size, st.st_mtime_ns) != (info['size'], info['mtime_ns']):
            raise TFMDataError(f'{path} changed after it was validated')
        if source == 'npz':
            return readers.read_npz(path, key)
        return readers.read_h5(path, key)

    # ----------------------------------------------------------------- summary
    def describe(self) -> dict:
        """JSON-ready description: producer, meshes, fields with axes and
        keys, provenance."""
        out = {'producer': self.producer.to_dict(), 'root': str(self.root),
               'manifest': str(self.manifest_path), 'manifest_sha256': self.manifest_sha256,
               'meshes': {k: m.to_dict() for k, m in self.meshes.items()},
               'fields': [], 'provenance': self.provenance}
        for f in self._fields.values():
            out['fields'].append({'name': f.name, 'mesh': f.mesh, 'dims': list(f.dims),
                                  'keys': {s: k for s, k in f.keys}, 'unit': f.unit,
                                  'kind': f.kind})
        out['axes'] = {a.name: a.to_dict() for a in self._fixed_axes.values()}
        out['n_families'] = self.n_families
        return out

    def __repr__(self) -> str:
        return (f'TFMDataset({self.producer.label}, seed={self.seed}, '
                f'meshes={sorted(self.meshes)}, root={str(self.root)!r})')
