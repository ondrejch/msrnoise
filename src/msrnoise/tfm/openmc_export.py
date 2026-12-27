"""Exports of ``tools/tfm_openmc.py``: anybody's OpenMC run, read from its statepoint.

The manifest of such an export carries ``producer: openmc-tfm``, ``version: 1``, and a ``kind``:
``eigenvalue``, ``fixed-source`` (kernels with time bins on one mesh), or ``fixed-source-columns``
(one column of the matrix per source bin), each with ``multigroup-`` in front for a run with
multigroup cross sections. This module turns the manifest into the fields and meshes of
:mod:`msrnoise.tfm.readers` and holds the checks that belong to this form. It never compares the
OpenMC build with a fixed one: the build is recorded, and the runs of one set must share it.

Checked in ``provenance_chain``:

* producer, version, kind, run mode, and energy mode fit together; ``histories`` is the product of
  the settings of the run; every sha256 has the form of one;
* a null stands only where the exporter writes one for something that it was not told or that the
  run does not have, and no number is NaN or infinite. The standard deviation of ``k_combined`` is
  null exactly when ``k_combined_note`` says why and the npz holds NaN;
* input files of the run that lie beside the export (in its directory, or in the directory above
  when that is the one of the run) have the sha256 that the manifest names, ``source.h5`` of a
  fixed-source run included;
* ``source_strength`` of a fixed-source run: the tallies were divided by the total strength of the
  sources, or it is 1 to roundoff. An export written before this entry existed opens with a warning.

``openmc_arrays`` repeats the sums that hold event by event on the arrays themselves, within the
limit of the exporter (:data:`SUM_RTOL`), and compares the shapes, types, and mesh descriptors
with the manifest. Two arrays are compared only when the manifest names the same estimator for
both; the pairs left out are listed in ``sums_not_compared``. The tallies of a time kernel must
have one estimator. Where only one of the two has a mesh filter, its sum may be smaller: the share
that lies or was born outside the mesh is in ``production_outside_mesh``, with a warning above the
limit; a larger sum is refused. A run may lack any tally: a check without its arrays is noted as
not judged.
``cylindrical_mesh`` also refuses salt with the sample basket below the salt or above the volume of
a bin.

The runs of one set must have the same geometry and materials: by the sha256 of their files or, for
runs from a single model.xml, of the two elements in it. An export without either is not verified;
the numbers of cells and materials and the OpenMC version are compared always.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import replace

import numpy as np

from .layout import (CYL_FLAT_INDEX, FLAT_INDEX, N_FAMILIES, VALUE, TFMDataError, derived, tally)
from .readers import (MAX_FAMILIES, TEXT, U_MOM, U_PER_SN, Producer, Rules, _cyl_mesh_from,
                      _fields_kernel, _mesh_from, sha256_file)

PRODUCER, VERSION = 'openmc-tfm', 1
MULTIGROUP = 'multigroup-'
# kind without 'multigroup-' -> (role, npz file, run mode, normalization of the arrays)
KINDS = {
    'eigenvalue': ('eigenvalue', 'tfm_matrices.npz', 'eigenvalue', (
        'per source neutron (means over the active batches), joint over the birth bins: M[d, b] = '
        's_b G[d, b]; fission matrix G = M diag(1/s) on bins with s_b > 0, s = rowsum(M0)/sum(M0), '
        'M0 the moment 0 of nu-fission')),
    'fixed-source': ('fixed_source', 'tfm_time_kernel.npz', 'fixed source', (
        'per source particle of the fixed-source run: M[d, b] = s_b G[d, b] with s the '
        'distribution of the source particles over the birth bins')),
    'fixed-source-columns': ('delayed_columns', 'tfm_columns.npz', 'fixed source', (
        'per source particle of the fixed-source run: M[d, b] = s_b G[d, b] with s_b = '
        'source_share[b], the share of the source strength in bin b')),
}
CONVENTION = 'exp(+i omega t)'
BORN_TYPE_TEXT = '0 = born prompt, 1 to C = born from delayed family i'
MOMENT_TEXT = 'n = 0, 1, 2: the score times (time since birth)^n'
SUM_RTOL = 1e-9               # sums that hold event by event: the limit of the exporter
VOLUME_RTOL = 1e-6            # given volumes against the mesh, and fuel against bin volume
SHARE_RTOL = 1e-12            # shares of the source: their sum, and those of a coarser mesh
SAME_VOLUME_RTOL = 1e-12      # volumes of a bin in the exports that are used together
SHA256 = re.compile(r'[0-9a-f]{64}')

# Paths of the manifest where null means "not given" or "not in this run"; '*' is any key.
MAY_BE_NULL = (('openmc', '*'), ('delayed_families',), ('ifp_generations',),
               ('statepoint_metadata', 'secondary_birth_inheritance'), ('tallies', '*', 'mesh'))
K_COMBINED = ('statepoint_metadata', 'k_combined')
K_NOTE = ('statepoint_metadata', 'k_combined_note')

D, B, F, T, N = 'dest', 'born', 'family', 'born_type', 'moment'
ABSORPTIONS = 'absorptions x s^m per source neutron'
# name of an array in the npz (without the prefix of its mesh) -> (axes, unit)
MESH_TALLIES = {
    'nu_fission_mom': ((N, D, B), U_MOM), 'prompt_nu_fission_mom': ((N, D, B), U_MOM),
    'delayed_nu_fission_mom': ((N, D, B, F), U_MOM),
    'delayed_nu_fission': ((D, B, F), U_PER_SN), 'nu_fission_tl': ((D, B), U_PER_SN),
    'nu_fission': ((D, B), U_PER_SN), 'prompt_nu_fission': ((D, B), U_PER_SN),
    'absorption': ((D, B), U_PER_SN), 'absorption_mom': ((N, D, B), ABSORPTIONS),
    'inverse_velocity': ((D,), 's per source neutron'),
    'nu_fission_rowmom': ((N, D), U_MOM), 'prompt_nu_fission_rowmom': ((N, D), U_MOM),
    'delayed_nu_fission_rowmom': ((N, D, F), U_MOM), 'column_nu_fission': ((B,), U_PER_SN),
    'bt_nu_fission': ((T, D, B), U_PER_SN), 'bt_prompt_nu_fission': ((T, D, B), U_PER_SN),
    'bt_delayed_nu_fission': ((T, D, B, F), U_PER_SN),
    'bt_nu_fission_rowmom': ((T, N, D), U_MOM), 'bt_prompt_nu_fission_rowmom': ((T, N, D), U_MOM),
    'bt_absorption_mom': ((T, N, D, B), ABSORPTIONS),
    'bt_nu_fission_mom': ((T, N, D, B), U_MOM), 'bt_prompt_nu_fission_mom': ((T, N, D, B), U_MOM),
    'bt_delayed_nu_fission_mom': ((T, N, D, B, F), U_MOM),
}
GLOBAL_TALLIES = {
    'nu_fission_global': ((), U_PER_SN), 'ifp_time_num': ((), 's (IFP numerator)'),
    'ifp_beta_num': ((), U_PER_SN), 'ifp_denom': ((), U_PER_SN),
    'ifp_beta_num_by_family': ((F,), U_PER_SN), 'delayed_nu_fission_global': ((F,), U_PER_SN),
    'decay_rate': ((F,), '1/s per source neutron'), 'k_combined': ((), '1'),
}
# single arrays: name in the npz -> (field, axes, unit, type, rule for the values, kind)
MESH_VALUES = {
    'birth_fraction': ('birth_fraction', (D,), 'fraction of births', 'f8', 'nonneg', 'derived'),
    'bt_birth_fraction': ('bt_birth_fraction', (T, D), 'fraction of all births', 'f8', 'nonneg',
                          'derived'),
    'bt_transfer_nu_fission': ('bt_transfer_nu_fission', (T, D, B), 'neutrons per type-t birth',
                               'f8', 'nonneg', 'derived'),
    'bt_column_status': ('bt_column_status', (T, B), 'status code 0..3', 'i1', 'status',
                         'derived'),
    'bt_column_rel_error': ('bt_column_rel_error', (T, B), '1', 'f8', 'relerr', 'derived'),
    'source_share': ('source_share', (B,), 'fraction of the source strength', 'f8', 'nonneg',
                     'derived'),
    'born_histories': ('born_histories', (B,), 'source histories', 'f8', 'nonneg', 'derived'),
    'source_bins': ('source_bins', (B,), '0/1', 'i1', 'mask', 'meta'),
    'column_rel_error': ('column_rel_error', (B,), '1', 'f8', 'relerr', 'derived'),
    'mesh_dims': ('mesh_dims', ('xyz',), '1', 'int', 'positive', 'meta'),
    'mesh_lower_left': ('mesh_lower_left', ('xyz',), 'cm', 'f8', 'any', 'meta'),
    'mesh_upper_right': ('mesh_upper_right', ('xyz',), 'cm', 'f8', 'any', 'meta'),
    'mesh_origin': ('mesh_origin', ('xyz',), 'cm', 'f8', 'any', 'meta'),
    'bin_volume_cm3': ('bin_volume', (D,), 'cm^3', 'f8', 'positive', 'meta'),
    'salt_volume_cm3': ('salt_volume', (D,), 'cm^3', 'f8', 'nonneg', 'meta'),
    'salt_eq_volume_cm3': ('salt_eq_volume', (D,), 'cm^3', 'f8', 'nonneg', 'meta'),
    'fueled_bins': ('fueled_bins', (D,), '0/1', 'i1', 'mask', 'meta'),
}
GLOBAL_VALUES = {
    'decay_constant_per_s': ('decay_constant', (F,), '1/s', 'f8', 'positive', 'derived')}
COLUMN_FIELDS = ('nu_fission', 'delayed_nu_fission', 'nu_fission_mom', 'prompt_nu_fission_mom',
                 'delayed_nu_fission_mom', 'column_nu_fission', 'source_share', 'born_histories')
FLOW_VOLUMES = ('bin_volume', 'salt_volume', 'salt_eq_volume', 'fueled_bins')
BUILD = ('commit', 'library_sha256', 'cross_sections_sha256')     # what an export should say
DECK = ('geometry.xml', 'materials.xml', 'mgxs.h5')     # inputs that all runs of a model share


# ---------------------------------------------------------------- the manifest

def is_export(manifest) -> bool:
    return isinstance(manifest, dict) and manifest.get('producer') == PRODUCER


def export_key(manifest: dict) -> tuple:
    return (PRODUCER, manifest.get('kind'), manifest.get('version'))


def _split_kind(manifest: dict) -> tuple:
    """(kind without 'multigroup-', multigroup or not)."""
    kind = manifest.get('kind')
    text = kind if isinstance(kind, str) else ''
    return text.removeprefix(MULTIGROUP), text.startswith(MULTIGROUP)


def _object(manifest: dict, *path) -> dict:
    """The JSON object at ``path``; TFMDataError when it is missing."""
    cur = manifest
    for k in path:
        cur = cur.get(k) if isinstance(cur, dict) else None
    if not isinstance(cur, dict):
        raise TFMDataError(f'manifest: {".".join(path)} is missing or not an object')
    return cur


def _part(manifest: dict, key: str) -> dict:
    """The object under ``key``, or {} when there is none."""
    x = manifest.get(key)
    return x if isinstance(x, dict) else {}


def _count(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def producer_of(manifest: dict) -> Producer:
    """The :class:`~msrnoise.tfm.readers.Producer` of one export. It depends on the arrays that the
    run tallied: ``time_moments`` and ``born_type`` say what an operator can be built from."""
    kind, _multigroup = _split_kind(manifest)
    if type(manifest.get('version')) is not int or manifest['version'] != VERSION:
        raise TFMDataError(f'export of tools/tfm_openmc.py, version {manifest.get("version")!r}: '
                           f'this package reads version {VERSION}')
    if kind not in KINDS:
        raise TFMDataError(f'export of tools/tfm_openmc.py: unknown kind '
                           f'{manifest.get("kind")!r}; known: {sorted(KINDS)}, each with or '
                           f'without {MULTIGROUP!r} in front')
    role, npz, _mode, _norm = KINDS[kind]
    names = {f.name for f in _fields(manifest)}
    return replace(TEMPLATE, kind=manifest['kind'], role=role, npz_name=npz,
                   label=f'{PRODUCER}_{manifest["kind"]}_v{VERSION}',
                   time_moments='nu_fission_mom' in names,
                   born_type=role == 'eigenvalue' and 'bt_birth_fraction' in names)


def _mesh_key(manifest: dict) -> str:
    key = manifest.get('mesh_key')
    if not isinstance(key, str) or key not in _object(manifest, 'meshes'):
        raise TFMDataError(f'manifest: mesh_key {key!r} is none of the meshes '
                           f'{sorted(_object(manifest, "meshes"))}')
    return key


def _prefixes(manifest: dict) -> dict:
    """{prefix of array names: mesh}: the prefix of every mesh, and 'ms_<mesh>_' for the arrays
    that a run of a series of meshes keeps apart."""
    out: dict = {}
    for key, m in _object(manifest, 'meshes').items():
        p = m.get('prefix') if isinstance(m, dict) else None
        if not isinstance(p, str) or m.get('key') != key:
            raise TFMDataError(f'manifest: mesh {key!r} without its key or its prefix')
        for q in (p, f'ms_{key.lower()}_'):
            if out.setdefault(q, key) != key:
                raise TFMDataError(f'manifest: the meshes {out[q]} and {key} share the prefix {q!r}')
    return dict(sorted(out.items(), key=lambda kv: -len(kv[0])))      # the longest first


def _field_of(manifest: dict, array: str, prefixes: dict):
    """(order of the array in the tables, the field) of an array of the npz."""
    stem, stat = array, None
    for s in ('_mean', '_std'):
        if array.endswith(s):
            stem, stat = array[:-len(s)], s
    tables = ((None, '', GLOBAL_TALLIES, GLOBAL_VALUES),
              *((mesh, p, MESH_TALLIES, MESH_VALUES) for p, mesh in prefixes.items()))
    for mesh, p, tallies, values in tables:
        if stat is not None and stem.startswith(p) and stem[len(p):] in tallies:
            name = stem[len(p):]
            dims, unit = tallies[name]
            sign = 'positive' if name == 'k_combined' else 'nonneg'
            return list(tallies).index(name), tally(name, mesh, dims, stem, unit, '_std', sign)
        if array.startswith(p) and array[len(p):] in values:
            name, dims, unit, dtype, sign, kind = values[array[len(p):]]
            if p.startswith('ms_') and name.startswith('mesh_'):
                name = f'series_{name}'       # the same descriptors again, beside those arrays
            return 100 + list(values).index(array[len(p):]), derived(name, mesh, dims, array, unit,
                                                                     dtype, sign, kind)
    raise TFMDataError(f'array {array!r} is not one of an export of version {VERSION}')


def _fields(manifest: dict) -> list:
    """The fields of an export, from the arrays that its manifest lists."""
    arrays, axes = _object(manifest, 'arrays'), _object(manifest, 'axes')
    if _split_kind(manifest)[0] == 'fixed-source':
        key = _mesh_key(manifest)
        out = [f for f in _fields_kernel(TEMPLATE, key) if not f.name.startswith('mesh_')]
        for name in MESH_VALUES:
            if name.startswith('mesh_') and name in arrays:
                field, dims, unit, dtype, sign, kind = MESH_VALUES[name]
                out.append(derived(field, key, dims, name, unit, dtype, sign, kind))
    else:
        prefixes, meshes = _prefixes(manifest), list(_object(manifest, 'meshes'))
        found = {}
        for array in arrays:
            order, f = _field_of(manifest, array, prefixes)
            old = found.setdefault(f.ident, (order, f))[1]
            if old != f:
                raise TFMDataError(f'the arrays {old.keys[0][1]!r} and {f.keys[0][1]!r} are both '
                                   f'{f.name} on mesh {f.mesh}')
        place = {None: len(meshes), **{k: i for i, k in enumerate(meshes)}}
        out = [f for _, f in sorted(found.values(), key=lambda x: (place[x[1].mesh], x[0]))]
    families = manifest.get('delayed_families')
    for f in out:
        if (F in f.dims or T in f.dims) and families is None:
            raise TFMDataError(f'{f.name}: delayed families, but delayed_families is null')
        stem = f.keys[0][1].removesuffix('_mean')
        if f.kind == 'tally' and f.name != 'k_combined' or stem in axes:
            want = ['time_bin' if d in ('time', 'time_global') else d for d in f.dims]
            if axes.get(stem) != want:
                raise TFMDataError(f'manifest: axes of {stem} are {axes.get(stem)}, not {want}')
    return out


def _walk(x, path=()):
    """(path, value) of every number and null of a JSON value."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _walk(v, (*path, k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _walk(v, (*path, i))
    elif x is None or isinstance(x, (int, float)):
        yield path, x


def _may_be_null(path: tuple, manifest: dict) -> bool:
    if path == (*K_COMBINED, 1):
        note = _object(manifest, K_NOTE[0]).get(K_NOTE[1])
        return isinstance(note, str) and bool(note.strip())
    return any(len(path) == len(p) and all(a in ('*', b) for a, b in zip(p, path))
               for p in MAY_BE_NULL)


def deck_sha256(manifest: dict):
    """One sha256 for the model: that of the sha256 of geometry.xml, materials.xml, and mgxs.h5.
    None for a run from a single model.xml, which also holds the seed (:func:`parts_sha256`)."""
    used = _part(manifest, 'inputs_sha256')
    part = {n: used[n] for n in DECK if n in used}
    if not {'geometry.xml', 'materials.xml'} <= set(part):
        return None
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()


def parts_sha256(manifest: dict):
    """One sha256 for the geometry and the materials as XML elements, wherever they stand. None
    for an export that does not name both."""
    part = _part(manifest, 'model_parts_sha256')
    if not {'geometry', 'materials'} <= set(part):
        return None
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------- checks of one export

def _check_manifest(ctx) -> None:
    """The manifest agrees with itself (see the module docstring)."""
    acc, m = ctx.acc['provenance_chain'], ctx.manifest
    acc.ran = True
    kind, multigroup = _split_kind(m)
    meta = _object(m, 'statepoint_metadata')
    acc.test(meta.get('run_mode') == KINDS[kind][2],
             f'kind {m["kind"]}, but the run mode is {meta.get("run_mode")!r}')
    mode = 'multi-group' if multigroup else 'continuous-energy'
    acc.test(meta.get('energy_mode') == mode,
             f'kind {m["kind"]}, but the energy mode is {meta.get("energy_mode")!r}')
    sizes = [meta.get(k) for k in ('seed', 'n_particles', 'n_batches', 'n_realizations')]
    sizes.append(meta.get('generations_per_batch', 1))
    if acc.test(all(map(_count, sizes)), f'statepoint_metadata: seed, n_particles, n_batches, '
                f'n_realizations, generations_per_batch {sizes} are not positive integers'):
        want = sizes[1] * sizes[3] * sizes[4]
        acc.test(m.get('histories') == want, f'histories {m.get("histories")!r} is not particles '
                 f'x realizations x generations = {want}')
        acc.test(sizes[3] <= sizes[2], f'{sizes[3]} realizations in {sizes[2]} batches')
    bad = [('.'.join(map(str, p)), v) for p, v in _walk(m)
           if (not _may_be_null(p, m) if v is None else not math.isfinite(v))]
    acc.test(not bad, f'manifest: null, NaN, or infinite where a number is needed: {bad}')
    if kind == 'eigenvalue':
        k = meta.get('k_combined')
        ok = isinstance(k, list) and len(k) == 2
        acc.test(ok, f'k_combined {k!r} is not a mean and a standard deviation')
        acc.test(not ok or (k[1] is None) == ('k_combined_note' in meta),
                 'k_combined_note must stand exactly where the standard deviation is null')
    shas = {('statepoint', 'sha256'): _object(m, 'statepoint').get('sha256'),
            ('summary', 'sha256'): _object(m, 'summary').get('sha256'),
            **{('inputs_sha256', k): v for k, v in _object(m, 'inputs_sha256').items()},
            **{('openmc', k): v for k, v in _object(m, 'openmc').items()
               if k.endswith('_sha256') and v is not None}}
    if 'volumes' in m:
        shas['volumes', 'sha256'] = _object(m, 'volumes').get('sha256')
    if 'model_parts_sha256' in m:
        shas.update({('model_parts_sha256', k): v
                     for k, v in _object(m, 'model_parts_sha256').items()})
    bad = ['.'.join(k) for k, v in shas.items()
           if not (isinstance(v, str) and SHA256.fullmatch(v))]
    acc.test(not bad, f'manifest: not a sha256: {bad}')
    build = acc.values['openmc'] = dict(_object(m, 'openmc'))
    acc.test(isinstance(build.get('commit'), str | None),
             f'manifest: openmc.commit {build.get("commit")!r} is not a text')
    gone = [k for k in BUILD if build.get(k) is None and (k != 'cross_sections_sha256'
                                                          or not multigroup)]
    if gone:
        acc.warn = True
        acc.notes.append(f'not recorded: {", ".join(gone)} (options of the exporter)')
    acc.values['secondary_birth_inheritance'] = meta.get('secondary_birth_inheritance')
    if KINDS[kind][2] == 'fixed source':
        _check_strength(acc, m)


def _check_strength(acc, m) -> None:
    """The total strength of the sources, by which OpenMC multiplies the tallies, was taken out."""
    if 'source_strength' not in m:
        acc.warn = True
        acc.notes.append('the manifest does not say the strength of the sources: '
                         'it is taken as 1')
        return
    given = acc.values['source_strength'] = _object(m, 'source_strength')
    total, n, by = (given.get(k) for k in ('total', 'sources', 'tallies_divided_by'))
    number = all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                 for x in (total, n, by))
    if acc.test(number and total > 0 and n >= 0, f'source_strength {given} is not a positive total '
                f'of a number of sources and what the tallies were divided by'):
        eps = float(np.finfo(float).eps)
        acc.test(by == total or by == 1 and abs(total - 1.0) <= n * eps,
                 f'source_strength: the total is {total!r}, but the tallies were divided by {by!r}')


def _check_run_files(ctx) -> None:
    """Input files of the run beside the export have the sha256 of the manifest. The directory
    above counts as the one of the run when one of its files has."""
    acc, named = ctx.acc['provenance_chain'], _object(ctx.manifest, 'inputs_sha256')
    seen = {}
    for where, folder in (('export', ctx.root), ('above', ctx.root.resolve().parent)):
        here = {n: sha256_file(folder / n) == sha for n, sha in named.items()
                if (folder / n).is_file()}
        if where == 'export' or any(here.values()):
            seen[where] = here
            for n, same in here.items():
                acc.test(same, f'{folder / n} is not the file of the run: its sha256 differs '
                         f'from the manifest')
    acc.values['input_files_compared'] = {k: sorted(v) for k, v in seen.items()}
    found = {n for v in seen.values() for n in v}
    ctx.chain_verified = acc.ok and bool(named) and found == set(named)
    acc.values['chain_verified'] = ctx.chain_verified


def _check_self(ctx) -> None:
    """The sums that the exporter compared, as it recorded them."""
    acc = ctx.acc['exporter_self_checks']
    acc.ran = True
    acc.limits = {'sum_checks_max_rel': SUM_RTOL}
    acc.test(ctx.manifest.get('sum_checks_limit') == SUM_RTOL,
             f'sum_checks_limit {ctx.manifest.get("sum_checks_limit")!r} is not {SUM_RTOL:g}')
    sums = _object(ctx.manifest, 'sum_checks_max_rel')
    acc.values['sum_checks_max_rel'] = sums
    if not sums:                  # _check_arrays refuses it where there was something to compare
        acc.skip_reason = 'the exporter compared no sums'
    bad = {k: v for k, v in sums.items()
           if not (isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= SUM_RTOL)}
    acc.test(not bad, f'sum_checks_max_rel: {bad} above {SUM_RTOL:g}')


def estimator_of(manifest: dict, array: str):
    """The estimator of the tally that gave ``array`` (its name without _mean), None if not named."""
    for t in _part(manifest, 'tallies').values():
        if isinstance(t, dict) and array in (t.get('arrays') or ()):
            return t.get('estimator')
    return None


UNNAMED = 'the manifest does not name the estimators of both'


def shortfall(part, whole) -> tuple:
    """By how much ``part`` exceeds ``whole`` anywhere, over the largest value of ``whole``, and the
    share of the sum of ``whole`` that ``part`` lacks. The scores cannot be negative."""
    part, whole = np.asarray(part, dtype=float), np.asarray(whole, dtype=float)
    top, more = float(np.abs(whole).max()), float((part - whole).max())
    if not top:
        return (0.0 if more == 0 else math.inf), 0.0
    return (float(np.maximum(more / top, 0.0)),
            float((whole.sum() - part.sum()) / whole.sum()))


def _unnamed(ctx, a, b) -> str | None:
    """Why the arrays ``a`` and ``b``, each (name, mesh), are not known to have one estimator."""
    keys = [ctx.field(*x).key('mean').removesuffix('_mean') for x in (a, b)]
    if None not in [estimator_of(ctx.manifest, k) for k in keys]:
        return None
    return f'{keys[0]} and {keys[1]} not compared: {UNNAMED}'


def _sums(ctx, mesh) -> tuple:
    """{what: relative difference} of the sums that hold event by event on one mesh, {what: why} of
    those that do not, because the two arrays have different estimators, and {what: share} of the
    production that the bins lack where only one array has a mesh filter (:func:`shortfall`; the
    difference is then the excess). Where the manifest does not name both estimators, the pairs of
    ``named`` are not compared; the others are, as they always were."""
    from .validate import _has, _other_estimators, _rel_absmax
    out, skipped, outside, held = {}, {}, {}, {}

    def load(name, where):
        if name not in held:
            held[name] = ctx.load(name, where)
        return held[name]

    def compare(what, gots, refs, part=False, named=()):
        """The first pair of (field, function of its mean) that the run tallied with one estimator.
        ``named``: the fields that are compared only if the manifest names both estimators."""
        why = []
        for a, fa in gots:
            for b, fb in refs:
                at = [(x, None if x.endswith('_global') else mesh) for x in (a, b)]
                if not all(_has(ctx, *x) for x in at):
                    continue
                why.append(_other_estimators(ctx, *at)
                           or (_unnamed(ctx, *at) if {a, b} & set(named) else None))
                if why[-1] is None:
                    x, y = fa(load(*at[0])), fb(load(*at[1]))
                    if part:
                        out[f'{mesh}.{what}'], outside[f'{mesh}.{what}'] = shortfall(x, y)
                    else:
                        out[f'{mesh}.{what}'] = _rel_absmax(x, y)
                    return
        if why:
            skipped[f'{mesh}.{what}'] = why[0]

    def same(x):
        return x

    def first(x):
        return x[0]

    def over(*axes):
        return lambda x: x.sum(axis=axes or None)
    for name in ('nu_fission', 'prompt_nu_fission', 'delayed_nu_fission', 'absorption'):
        held.clear()              # the arrays of one score at a time
        mom, row, by_type = f'{name}_mom', f'{name}_rowmom', f'bt_{name}'
        compare(f'{name}_moment_0', [(mom, first)], [(name, same)],
                named=(name,) if name == 'absorption' and ctx.producer.role == 'eigenvalue' else ())
        if name == 'absorption':
            continue
        if name == 'nu_fission' and _has(ctx, 'column_nu_fission', mesh):
            if not _has(ctx, name, mesh):
                raise TFMDataError(f'{mesh}: column_nu_fission is there, but not nu_fission, whose '
                                   f'sum it is')
            compare('column_nu_fission', [(name, over(0)), (mom, lambda x: x[0].sum(axis=0))],
                    [('column_nu_fission', same)], part=True, named=(mom,))
        if name == 'nu_fission':
            compare('all_bins_against_no_mesh', [
                ('column_nu_fission', over()), (by_type, over()), (mom, lambda x: x[0].sum()),
                (name, over()), ('nu_fission_tl', over()),
                (f'{by_type}_mom', lambda x: x[:, 0].sum())], [('nu_fission_global', same)],
                part=True, named=(mom, name, 'nu_fission_tl', f'{by_type}_mom'))
        elif name == 'delayed_nu_fission':
            compare('delayed_all_bins_against_no_mesh', [
                (by_type, over(0, 1, 2)), (name, over(0, 1)),
                (mom, lambda x: x[0].sum(axis=(0, 1)))],
                [('delayed_nu_fission_global', same)], part=True,
                named=('delayed_nu_fission_global',))
        compare(row, [(mom, lambda x: x[0].sum(axis=1)), (name, over(1))], [(row, first)], part=True)
        whole = [(mom, first), (name, same)] + ([('nu_fission_tl', same)] if name == 'nu_fission'
                                                else [])
        compare(by_type, [(by_type, over(0))], whole, named=('nu_fission_tl',))
        compare(f'{by_type}_against_row', [(by_type, over(0, 2))], [(row, first)], part=True)
        for n in range(1, 3):
            compare(f'{row}_{n}', [(mom, lambda x, n=n: x[n].sum(axis=1))],
                    [(row, lambda x, n=n: x[n])], part=True, named=(row,))
        for part, full in ((f'{by_type}_mom', mom), (f'{by_type}_rowmom', row)):
            for n in range(3):
                compare(f'{part}_{n}', [(part, lambda x, n=n: x[:, n].sum(axis=0))],
                        [(full, lambda x, n=n: x[n])])
            if _has(ctx, part, mesh) and _has(ctx, by_type, mesh):        # and type by type
                rows = part.endswith('_rowmom')
                for t in range(ctx.n_families + 1):
                    if rows:              # births outside the mesh are in the row moment only
                        compare(f'{part}_0_type_{t}', [(by_type, lambda x, t=t: x[t].sum(axis=1))],
                                [(part, lambda x, t=t: x[t, 0])], part=True)
                    else:
                        compare(f'{part}_0_type_{t}', [(part, lambda x, t=t: x[t, 0])],
                                [(by_type, lambda x, t=t: x[t])])
    return out, skipped, outside


def _compared_before(ctx, key: str) -> bool:
    """Whether the first exporter, whose manifest does not list the pairs left out, made this sum."""
    from .validate import _has
    mesh, dot, what = key.partition('.')

    def has(*names):
        return any(_has(ctx, n, mesh) for n in names)
    if what == 'all_bins_against_no_mesh':
        return has('bt_nu_fission', 'column_nu_fission')
    if what == 'bt_nu_fission':
        return has('nu_fission', 'nu_fission_mom')
    return not dot or what.startswith('bt_') or what.endswith('_moment_0') \
        or what == 'column_nu_fission'


def _check_arrays(ctx) -> None:
    """``openmc_arrays``: the arrays against the manifest and against one another."""
    acc, m = ctx.acc['openmc_arrays'], ctx.manifest
    acc.ran = True
    acc.limits = {'sums_rel_absmax': SUM_RTOL}
    listed = _object(m, 'arrays')
    for f in ctx.fields:
        for _stat, key in f.keys:
            a = ctx.npz(key)
            want = {'shape': list(a.shape), 'dtype': str(a.dtype)}
            acc.test(listed.get(key) == want, f'{key} is {want}, the manifest says '
                     f'{listed.get(key)}')
    for f in ctx.fields:
        if f.name.startswith('series_mesh_') or (f.name.startswith('mesh_') and f.mesh):
            got = [float(x) for x in ctx.load(f.name, f.mesh, VALUE)]
            attr = {'dims': 'dims', 'lower_left': 'lower_left', 'upper_right': 'upper_right',
                    'origin': 'origin'}[f.name.split('mesh_')[1]]
            want = getattr(ctx.meshes[f.mesh], attr, None)
            acc.test(want is not None and got == [float(x) for x in want],
                     f'{f.keys[0][1]} {got} is not that of mesh {f.mesh} in the manifest')
    sums, skipped, outside = {}, {}, {}
    if ctx.producer.role == 'fixed_source':
        from .validate import _rel_absmax
        used = {str(t['estimator']) for t in _object(m, 'tallies').values()
                if t.get('arrays') and t.get('estimator') is not None}
        acc.test(len(used) < 2, f'the tallies of a time kernel have different estimators '
                 f'({", ".join(sorted(used))}): the time bins and the moments count other events')
        hist, total = ctx.load('nu_fission_time_global', None), ctx.load('nu_fission_mom_global',
                                                                         None)
        sums['hist_B_against_global_moments'] = _rel_absmax(hist.sum(), total[0])
        bins = ctx.load('nu_fission_time_mom_global', None)
        sums['time_bin_moments_B_against_hist_B'] = _rel_absmax(bins[0], hist)
        for n in range(1, bins.shape[0]):
            sums[f'time_bin_moments_B_{n}_against_global_moments'] = _rel_absmax(bins[n].sum(),
                                                                                 total[n])
        mesh = _mesh_key(m)
        why = _unnamed(ctx, ('nu_fission_mom', mesh), ('nu_fission_mom_global', None))
        whole = ctx.load('nu_fission_mom', mesh).sum(axis=(1, 2))
        for n in range(whole.size):
            what = f'M_{n}_all_bins_against_global_moments'
            if why:
                skipped[what] = why
            else:
                sums[what], outside[what] = shortfall(whole[n], total[n])
    else:
        for mesh in ctx.meshes:
            for part, more in zip((sums, skipped, outside), _sums(ctx, mesh)):
                part.update(more)
    acc.values['sums_rel_absmax'] = sums
    if skipped:
        acc.values['sums_not_compared'] = skipped
        unnamed = [k for k, why in skipped.items() if why.endswith(UNNAMED)]
        if unnamed:
            acc.notes.append(f'not compared, because {UNNAMED}: {", ".join(unnamed)}')
    for what, v in sums.items():
        acc.test(v <= SUM_RTOL, f'{what}: the sum over the bins exceeds the whole by {v:.3g}'
                 if what in outside else f'{what}: the sums differ by {v:.3g}')
    acc.values['production_outside_mesh'] = outside
    lost = {k: v for k, v in outside.items() if v > SUM_RTOL}
    if lost:
        acc.warn = True
        acc.notes.append('the bins of the mesh lack a share of the production, which is or was born '
                         'outside, and a fission matrix on this mesh leaves it out: '
                         + ', '.join(f'{k} {v:.3g}' for k, v in lost.items()))
    # the exporter compares all of these; one that did not list the pairs left out compared fewer
    due = [k for k in sums if 'sum_checks_not_compared' in m or _compared_before(ctx, k)]
    if due and m.get('sum_checks_max_rel') == {}:
        ctx.acc['exporter_self_checks'].fail(
            f'sum_checks_max_rel is empty, but the export holds sums that the exporter compares: '
            f'{", ".join(due)}')


def _check_columns(ctx, acc) -> None:
    """Derived arrays of a run with one column per source bin."""
    from .validate import DERIVED_RTOL, _aggregate, _has, _rel_absmax
    m = ctx.manifest
    fine = RULES.source_mesh(m)
    share = np.asarray(ctx.load('source_share', fine, VALUE), dtype=float)
    total = float(share.sum())
    acc.values['source_share_sum'] = total
    acc.test(abs(total - 1.0) <= SHARE_RTOL, f'{fine}: the source shares add up to {total!r}')
    for key, mesh in ctx.meshes.items():
        s = np.asarray(ctx.load('source_share', key, VALUE), dtype=float)
        if key != fine:
            nest = getattr(ctx.meshes[fine], 'nesting_map', lambda _: None)(mesh)
            if not acc.test(nest is not None, f'mesh {key} is not nested in the source mesh '
                            f'{fine}'):
                continue
            r = _rel_absmax(s, _aggregate(share, [0], nest, mesh.n_bins))
            acc.values[f'{key}.source_share_rel'] = r
            acc.test(r <= SHARE_RTOL, f'{key}: source_share is not that of mesh {fine} summed '
                     f'over its bins ({r:.3g})')
        r = _rel_absmax(ctx.load('born_histories', key, VALUE), s * m['histories'])
        acc.values[f'{key}.born_histories_rel'] = r
        acc.test(r <= SHARE_RTOL, f'{key}: born_histories is not source_share x histories '
                 f'({r:.3g})')
        source = s > 0
        acc.test(np.array_equal(ctx.load('source_bins', key, VALUE) == 1, source),
                 f'{key}: source_bins does not mark the bins with source_share > 0')
        column, sd = (ctx.load('column_nu_fission', key, x) for x in ('mean', 'std'))
        want = np.where(column > 0, sd / np.where(column > 0, column, 1.0), -1.0)
        r = _rel_absmax(ctx.load('column_rel_error', key, VALUE), want)
        acc.test(r <= DERIVED_RTOL, f'{key}: column_rel_error differs by {r:.3g}')
        for f in ctx.fields:
            if f.mesh == key and f.kind == 'tally' and B in f.dims:
                a = np.moveaxis(ctx.load(f.name, key), f.dims.index(B), -1).reshape(-1, s.size)
                n = int(np.count_nonzero(np.any(a != 0, axis=0) & ~source))
                acc.test(n == 0, f'{key}: {f.name} has {n} columns without a source')
        if _has(ctx, 'fueled_bins', key):
            n = int(np.count_nonzero(source & (ctx.load('fueled_bins', key, VALUE) != 1)))
            acc.test(n == 0, f'{key}: {n} source bins hold no fuel')
        acc.values[f'{key}.source_bins_without_production'] = \
            np.flatnonzero(source & ~(column > 0)).tolist()


def _check_eigenvalue(ctx, acc) -> None:
    """The k of the npz is that of the manifest, null standing for NaN; the statistics by birth
    type are those of the arrays."""
    from .validate import DERIVED_RTOL
    k = _object(ctx.manifest, 'statepoint_metadata').get('k_combined')
    std = float(ctx.load('k_combined', None, 'std'))
    acc.test(isinstance(k, list) and len(k) == 2
             and (math.isnan(std) if k[1] is None else std == k[1]),
             f'k_combined_std {std!r} is not that of the manifest ({k!r})')
    name = 'born_type_statistics'
    for mesh in _object(ctx.manifest, name) if name in ctx.manifest else ():
        info = _object(ctx.manifest, name, mesh)
        share = float(ctx.load('bt_birth_fraction', mesh, VALUE)[1:].sum())
        status = ctx.load('bt_column_status', mesh, VALUE)
        got = {'delayed_birth_fraction': share,
               'columns_by_status': {str(c): int((status == c).sum()) for c in range(4)}}
        bad = {k: (info.get(k), v) for k, v in got.items() if info.get(k) != v}
        # a sum of floats may round otherwise on another processor
        listed = info.get('delayed_birth_fraction')
        if isinstance(listed, float) and abs(listed - share) <= DERIVED_RTOL * abs(share):
            bad.pop('delayed_birth_fraction', None)
        acc.test(not bad, f'born_type_statistics.{mesh}: {bad} (manifest, arrays)')


def _check_volumes(ctx) -> None:
    """The cylindrical meshes and their volumes; salt with the sample basket is at least the salt
    and at most the bin."""
    from . import validate
    validate._check_cylindrical_mesh(ctx)
    acc = ctx.acc['cylindrical_mesh']
    for f in ctx.fields:
        if f.name != 'salt_eq_volume':
            continue
        eq, salt, whole = (np.asarray(ctx.load(n, f.mesh, VALUE), dtype=float)
                           for n in ('salt_eq_volume', 'salt_volume', 'bin_volume'))
        bad = np.flatnonzero(~((eq >= salt * (1.0 - VOLUME_RTOL))
                               & (eq <= whole * (1.0 + VOLUME_RTOL)))).tolist()
        acc.limits['salt_eq_volume_rel'] = VOLUME_RTOL
        acc.test(not bad, f'{f.mesh}: salt_eq_volume_cm3 is below salt_volume_cm3 or above '
                 f'bin_volume_cm3 in the bins {bad}')


def _other_volumes(named) -> list:
    """What differs between the volumes per bin of the exports ``named`` [(name, dataset)], each
    array against the first export that holds it."""
    first, out = {}, []
    for who, ds in named:
        for f in ds.field_list():
            if f.name not in ('bin_volume', 'salt_volume', 'salt_eq_volume'):
                continue
            a = np.asarray(ds.load(f.name, f.mesh, VALUE), dtype=float)
            ref, b = first.setdefault(f.ident, (who, a))
            if a.shape != b.shape or not np.all(
                    np.abs(a - b) <= SAME_VOLUME_RTOL * np.maximum(np.abs(a), np.abs(b))):
                out.append(f'{f.keys[0][1]} of {who} is not that of {ref}')
    return out


# --------------------------------------------------------------------- the rules

def _model(manifest: dict) -> dict:
    """What every run of one model has in common, beside its input files."""
    size = _part(manifest, 'summary')
    return {'model': manifest.get('model'), 'summary.cells': size.get('cells'),
            'summary.materials': size.get('materials')}


class OpenMCRules(Rules):
    """The rules of an export of tools/tfm_openmc.py."""

    text = dict(TEXT)
    any_tallies = True            # a run tallies what it wants: a missing partner of a sum is no error
    bin_volume_rtol = VOLUME_RTOL
    salt_volume_rtol = VOLUME_RTOL
    kernel_source_converged = False       # a run may have any source, and its export does not hold it
    nested_meshes = False

    # -- reading
    def containment_cause(self, manifest) -> str:
        """What makes the moments of an element smaller than its time bins allow, if known."""
        if _part(manifest, 'statepoint_metadata').get('secondary_birth_inheritance') is True:
            return ''
        return ('. The run did not set secondary_birth_inheritance: neutrons from (n,xn) reactions '
                'then count as born at the reaction and at time 0, but the time bins hold the time '
                'since the source. Repeat the run with the option')

    def share_outside(self, ctx, mesh) -> float:
        """The largest share of the production that is known to be, or to be born, outside the mesh; 0 for none."""
        return max((x for x in _sums(ctx, mesh)[2].values() if x > SUM_RTOL), default=0.0)

    def estimator(self, manifest, array):
        return estimator_of(manifest, array)

    def n_families(self, producer, manifest):
        c = manifest.get('delayed_families')
        if c is None:           # no array has this axis (_fields)
            return N_FAMILIES
        if not (_count(c) and c <= MAX_FAMILIES):
            raise TFMDataError(f'delayed_families {c!r} is not an integer 1..{MAX_FAMILIES}')
        return c

    def fixed_source_mesh(self, producer, manifest):
        return _mesh_key(manifest)

    def field_specs(self, producer, manifest):
        return _fields(manifest)

    def manifest_meshes(self, producer, manifest, spec=None, npz_dims=None):
        out = {}
        for key, m in _object(manifest, 'meshes').items():
            if not isinstance(m, dict):
                raise TFMDataError(f'mesh {key}: not an object')
            out[key] = (_cyl_mesh_from if m.get('type') == 'cylindrical' else _mesh_from)(key, m)
            if m.get('n_bins') != out[key].n_bins:
                raise TFMDataError(f'mesh {key}: n_bins {m.get("n_bins")!r} is not '
                                   f'{out[key].n_bins}')
        return out

    def fixed_strings(self, producer, manifest, fields):
        kinds = {m.get('type') for m in _object(manifest, 'meshes').values()}
        out = {'normalization_basis': (('normalization_basis',),
                                       KINDS[_split_kind(manifest)[0]][3]),
               'convention': (('convention',), CONVENTION),
               'born_type': (('born_type',), BORN_TYPE_TEXT), 'moment': (('moment',), MOMENT_TEXT),
               'mesh_bin_order': (('mesh_bin_order',), CYL_FLAT_INDEX if kinds == {'cylindrical'}
                                  else FLAT_INDEX)}
        for k, m in _object(manifest, 'meshes').items():
            cyl = m.get('type') == 'cylindrical'
            out[f'mesh_type_{k}'] = (('meshes', k, 'type'), 'cylindrical' if cyl else 'regular')
            out[f'flat_index_{k}'] = (('meshes', k, 'flat_index'),
                                      CYL_FLAT_INDEX if cyl else FLAT_INDEX)
        return out

    def recorded_npz(self, producer, manifest):
        shas = manifest.get('artifacts_sha256')
        ok = isinstance(shas, dict) and set(shas) == {producer.npz_name}
        return (shas[producer.npz_name] if ok else None,
                None if ok else f'artifacts_sha256 names {shas!r}, not {producer.npz_name} alone')

    def nan_allowed(self, producer, manifest):
        meta = manifest.get('statepoint_metadata')
        note = meta.get('k_combined_note') if isinstance(meta, dict) else None
        return {'k_combined_std': ((*K_COMBINED, 1), note)} if isinstance(note, str) else {}

    # -- checks of one export
    def chain_checks(self, ctx):
        return (_check_manifest, _check_run_files)

    def extra_checks(self, producer):
        from . import validate
        out = (('openmc_arrays', _check_arrays),)
        if producer.role != 'fixed_source':
            out += (('cylindrical_mesh', _cylindrical(_check_volumes)),
                    ('mesh_identities', _cylindrical(
                        lambda ctx: validate._check_msre_identities(ctx, 'mesh_identities'))))
        return out

    def self_checks(self, ctx):
        _check_self(ctx)

    def born_type_meshes(self, ctx):
        return [f.mesh for f in ctx.fields if f.name == 'bt_birth_fraction']

    def derived(self, ctx, acc):
        if ctx.producer.role == 'delayed_columns':
            _check_columns(ctx, acc)
            return True
        if ctx.producer.role == 'eigenvalue':
            _check_eigenvalue(ctx, acc)
        return False

    def kernel_sum_rtol(self, ctx, acc, rtol):
        # one group: every collision scores the same number, and the roundoff of the sums adds up
        return SUM_RTOL if _split_kind(ctx.manifest)[1] else rtol

    def provenance(self, ctx):
        m = ctx.manifest
        meta, build, used = (_part(m, k) for k in ('statepoint_metadata', 'openmc',
                                                   'inputs_sha256'))
        exe = build.get('executable_sha256')
        library = build.get('library_sha256') or (f'executable:{exe}' if exe else None)
        keys = ['n_particles', 'n_batches', 'n_realizations', 'seed']
        if ctx.producer.role == 'eigenvalue':
            keys += ['n_inactive', 'generations_per_batch']
        return {'statepoint_sha256': _part(m, 'statepoint').get('sha256'),
                'build': {'libopenmc_sha256': library, 'commit_hash_printed': build.get('commit'),
                          'executable_sha256': exe,
                          'note': 'recorded, not judged; the runs of a set must share it'},
                'chain_verified': ctx.chain_verified,
                'deck_sha256': deck_sha256(m),
                'cross_sections_sha256': (used.get('mgxs.h5') if _split_kind(m)[1]
                                          else build.get('cross_sections_sha256')),
                'budget': {k: meta.get(k) for k in keys}, 'seed': meta.get('seed'),
                'meshes': {k: v.sha256 for k, v in ctx.meshes.items()}}

    # -- checks of a set
    def known_build(self, build):
        return list(build) if build[0] else None

    def decks(self, datasets):
        # by files; by elements when more of the exports name these (runs from one model.xml) and no files differ
        files, parts = super().decks(datasets), [parts_sha256(d.manifest) for d in datasets]
        return files if len({*files} - {None}) > 1 else min(files, parts, key=lambda x: x.count(None))

    def link_builds(self, rec, datasets, labels, distinct, gate_records):
        if len(distinct) == 1 and distinct[0][0]:       # the build prints no commit
            rec.add('compatibility_build', True, values={'mode': 'equal',
                                                         'build': list(distinct[0])})
            return
        rec.add('compatibility_build', False,
                values={'mode': 'one_build', 'builds': dict(zip(labels, (list(d.build)
                                                                         for d in datasets)))},
                detail='the runs come from more than one OpenMC build, or an export does not say '
                       'which one ran (tools/tfm_openmc.py records it with --openmc)')

    def _same(self, rec, name, datasets, what) -> None:
        """``what(manifest)`` -> {item: value} is one and the same for all ``datasets``."""
        got = {f'{i}:{d.label}': what(d.manifest) for i, d in enumerate(datasets)}
        first = next(iter(got.values()))
        odd = sorted({k for v in got.values() for k in v if v[k] != first[k]})
        unknown = sorted({k for v in got.values() for k in v if v[k] is None})
        rec.add(name, not odd, values={'per_export': got, 'unknown': unknown},
                detail=f'{", ".join(odd)} differ between the exports' if odd else '')

    def replicas(self, rec, datasets):
        self._same(rec, 'replica_inputs', datasets, lambda m: {
            'tallies.xml': _part(m, 'inputs_sha256').get('tallies.xml'), **_model(m),
            'ifp_generations': m.get('ifp_generations'),
            'secondary_birth_inheritance':
                _part(m, 'statepoint_metadata').get('secondary_birth_inheritance'),
            'statepoint_metadata.openmc_version':
                _part(m, 'statepoint_metadata').get('openmc_version'),
            'volumes': _part(m, 'volumes').get('sha256')})

    def before_binding(self, rec, kernels, replicas):
        self._same(rec, 'kernel_model', [*kernels, *replicas], _model)

    def run_inputs(self, ds):
        return dict(_part(ds.manifest, 'inputs_sha256'))

    # -- delayed-column kernels
    def fuel_salt(self, ds):
        return ds.producer.role == 'eigenvalue' and any(f.name == 'salt_volume'
                                                        for f in ds.field_list())

    def volume_pins(self, ds):       # the file of volumes, not a record about it
        return None, _part(ds.manifest, 'volumes').get('sha256')

    carries_flow_volumes = True

    def flow_volumes(self, ds, mesh):
        lack = [f'{n}_cm3' if n != 'fueled_bins' else n for n in FLOW_VOLUMES
                if not ds.has(n, mesh)]
        if lack:
            raise TFMDataError(f'{ds.label}: the export has no {", ".join(lack)} on mesh {mesh}; '
                               f'a flow network needs them: write the export again with a file '
                               f'of --volumes that holds {mesh}_salt_eq_volume_cm3')
        arrays = {n: np.asarray(ds.load(n, mesh, VALUE), dtype=float) for n in FLOW_VOLUMES}
        salt, salt_eq = arrays['salt_volume'], arrays['salt_eq_volume']
        bad = np.flatnonzero((salt_eq < salt)
                             | (salt_eq > arrays['bin_volume'] * (1.0 + VOLUME_RTOL))).tolist()
        if bad:
            raise TFMDataError(f'{ds.label}: salt_eq_volume_cm3 is below salt_volume_cm3 or above '
                               f'bin_volume_cm3 in the bins {bad} of mesh {mesh}')
        given = _part(ds.manifest, 'volumes')
        return {'arrays': arrays, 'source': {k: given.get(k) for k in ('file', 'sha256')},
                'mesh_as_defined': ds.manifest['meshes'][mesh].get('as_defined') is True}

    def source_mesh(self, manifest):
        meshes = _object(manifest, 'meshes')
        return max(meshes, key=lambda k: _part(meshes, k).get('n_bins') or 0)

    def missing_columns(self, ids, kernels, replicas, mesh):
        fine = self.source_mesh(kernels[0].manifest)
        need = [(kid, k, [(f, fine) for f in COLUMN_FIELDS] + [('born_histories', mesh)]
                 + ([] if mesh == fine else [('salt_eq_volume', fine)]))
                for kid, k in zip(ids, kernels)]
        need += [(r.label, r, [('bt_delayed_nu_fission', mesh)]) for r in replicas]
        out = []
        for who, ds, fields in need:
            lack = [f'{f} on mesh {m}' for f, m in fields if not ds.has(f, m)]
            if lack:
                out.append(f'{who} lacks {", ".join(lack)}')
        return out

    def column_build(self, rec, ids, kernels, replicas):
        got = {**{kid: k.build for kid, k in zip(ids, kernels)}, **{r.label: r.build
                                                                  for r in replicas}}
        ok = len(set(got.values())) == 1 and all(b[0] for b in got.values())
        rec.add('delayed_columns_build', ok, values={k: list(v) for k, v in got.items()},
                detail='' if ok else 'the runs come from more than one OpenMC build, or an export '
                                     'does not say which one ran')

    def column_opt_in(self, rec, ids, kernels):
        got = {kid: _part(k.manifest, 'statepoint_metadata').get('secondary_birth_inheritance')
               for kid, k in zip(ids, kernels)}
        no = [k for k, v in got.items() if v is not True]
        rec.add('delayed_columns_opt_in', not no, values=got,
                detail='' if not no else f'kernels whose secondary neutrons do not inherit the '
                                         f'birth of their parent (secondary_birth_inheritance): '
                                         f'{no}')

    def column_data(self, rec, ids, kernels, replicas):
        got = {name: {'deck_sha256': d.provenance.get('deck_sha256'),
                      'cross_sections_sha256': d.provenance.get('cross_sections_sha256'),
                      'volumes_sha256': _part(d.manifest, 'volumes').get('sha256'),
                      'model': d.manifest.get('model')}
               for name, d in [*zip(ids, kernels), *((r.label, r) for r in replicas)]}
        ref = got[replicas[0].label]
        bad = [f'{who}: {k} {v[k]} is not the {ref[k]} of the exports' for who, v in got.items()
               for k in ref if v[k] != ref[k] or v[k] is None]
        bad += _other_volumes([*((r.label, r) for r in replicas), *zip(ids, kernels)])
        rec.add('delayed_columns_data', not bad, values=got, detail='; '.join(bad[:6]))

    def column_sources(self, ids, kernels):
        mesh = self.source_mesh(kernels[0].manifest)
        share = [np.asarray(k.load('source_share', mesh, VALUE)) for k in kernels]
        notes = [] if all(np.array_equal(s, share[0]) for s in share) else \
            ['the source shares of the bins differ']
        return notes, {'source_shares_equal': not notes, 'energies_of_the_sources': (
            'not in the exports, not compared')}, {
                kid: self.run_inputs(k).get('tallies.xml') for kid, k in zip(ids, kernels)}


def _cylindrical(check):
    """``check`` for an export on cylindrical meshes only."""
    def run(ctx):
        if all(m.get('type') == 'cylindrical' for m in _object(ctx.manifest, 'meshes').values()):
            check(ctx)
    return run


RULES = OpenMCRules()
TEMPLATE = Producer(PRODUCER, None, VERSION, PRODUCER, 'eigenvalue', 'manifest.json',
                    KINDS['eigenvalue'][1], None, '_std', True, False, 'tfm_openmc.py',
                    'export of tools/tfm_openmc.py', rules=RULES)
