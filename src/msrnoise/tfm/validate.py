"""Refusal checks for TFM inputs: one artifact, replica sets, the builds of the runs of a set,
and fixed-source kernel binding.

Every check is reported in a manifest-style :class:`CheckRecord`, passing or
not; a refused input raises :class:`~msrnoise.tfm.layout.TFMDataError`
(a ``ValueError``) carrying the record, which a CLI maps to exit code 2.

Single-artifact checks (:func:`open_artifact`, in record order):

``manifest_present``        manifest file exists and is a JSON object.
``producer_registered``     the producer named by the manifest is known; an unknown or
                            replaced one is refused.
``provenance_chain``        the run_info (and spec / mesh spec) sha256 recorded in
                            the manifest match the files, whose content binds the
                            statepoint, binary, cross sections and inputs. A
                            missing file is a warning (``chain_verified: false``),
                            a mismatch a refusal. A libopenmc sha256, printed
                            commit, cross-section sha256 or deck sha256 that
                            neither side records is a warning (each by itself).
``integrity``               npz (and h5 when read) sha256 equal the manifest and
                            the case pin; no ``*.partial*`` file in the directory.
``fixed_strings``           normalization basis (where the producer writes one),
                            flat-index text, units, orientation.
``exporter_self_checks``    statepoint-mapping and round-trip diffs 0.0; reader
                            cross-check <= 1e-12; sums over the born type against the
                            arrays without it <= 1e-9.
``layout``                  key set, dtype and shape of every array; npz mesh
                            descriptors equal the manifest meshes.
``values``                  finite; means >= -1e-12 x max|mean|; std >= 0;
                            per-field rules (positive, status codes, rel. errors).
                            A NaN in a key that the reader of the export
                            allows (:meth:`.readers.Rules.nan_allowed`) and whose
                            manifest entry is null is a warning with the reader's
                            reason.
``npz_equals_h5``           every key equal in both files (when the h5 is read; NaN
                            equals NaN at the same position); a key missing from,
                            or unreadable in, the h5 fails here (never ``layout``)
                            and the npz scan continues.
``stationarity``            exported birth fractions equal rowsum(M0)/sum(M0)
                            (with born types: the fractions by type) to 1e-14, abs-max relative.
``derived_consistency``     other exported derived arrays equal their recomputation;
                            family order: decay constants strictly increasing
                            and mesh-summed / global delayed production per family
                            constant to 1e-3 (FAMILY_RATIO_SPREAD_MAX).
``born_type_consistency``   sums over born type equal the arrays without it (<= 1e-9).
``transposition``           absorption per birth <= 1.5 and at most 1 % of the
                            judged columns with production per birth > 3; a born
                            column is judged when active and its ratio's relative
                            error (export std, quadrature) is < 0.2; the
                            excluded columns are recorded, and a
                            ratio with no judged column is refused. A warning
                            only for a time kernel whose source may be far from
                            the converged one (``rules.kernel_source_converged``)
``kernel_containment``      fixed-source kernel: sum_j A_j = M0 (1e-12, elementwise
                            relative, or the larger limit of the reader:
                            :meth:`.readers.Rules.kernel_sum_rtol`) and the moment
                            containment bounds (1e-10).
``kinetics_eligibility``    informational: time moments / born types present.

Exports on cylindrical meshes also run ``cylindrical_mesh`` and the identities of
:data:`MSRE_CHECKS`, and a producer may add checks of its own, recorded after the checks above
(:class:`.readers.Rules`; for exports of ``tools/tfm_openmc.py`` see :mod:`.openmc_export`).

Set-level checks: :func:`check_replicas` (independence, compatibility),
:func:`load_gate_record` (records that link two builds; none without an
optional module), :func:`bind_fixed_source`,
:func:`require_kinetics`,
and :func:`bind_fixed_source_set`: a fixed-source kernel
replica set (independent runs of one source, build, mesh, time edges and
tally layout) bound through its :class:`PooledKernel`.
Builds that differ are linked only by pinned passing gate records that
share one neutrality reference (the clean-base statepoint of their verified
neutrality manifests).

Pure numpy; ``h5py`` is imported lazily (``compare_h5=True`` only).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import struct
import sys
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import readers
from .dataset import TFMDataset
from .layout import N_FAMILIES, VALUE, FieldSpec, TFMDataError, shape_of
from .uncertainty import _worst_of

# ------------------------------------------------------------------ thresholds
NEG_MEAN_RTOL = 1e-12          # means >= -1e-12 x max|mean|
STATIONARITY_RTOL = 1e-14      # exported vs recomputed birth fraction (abs-max relative)
DERIVED_RTOL = 1e-14           # other exported derived arrays
BORN_TYPE_SUM_RTOL = 1e-9      # sums over born type vs the arrays without it
BT_MOMENT_SUM_RTOL = 1e-12     # born-type moment sums vs the moment arrays,
                               # per moment order, over that order's abs max
ABS_PER_BIRTH_MAX = 1.5        # transposition physics check (design probes)
PROD_PER_BIRTH_LIMIT = 3.0
BORN_TYPE_BIRTHS_MIN = 30      # expected births below which a born type is not judged
PROD_PER_BIRTH_FRAC_MAX = 0.01
# The transposition check judges a born column only when the relative error of its per-birth ratio is below
# this limit (strict), from the export's own per-bin standard errors (_column_ratio); its
# reach: _check_transposition. A noisy column says nothing about a transposition.
TRANSPOSITION_REL_ERR_MAX = 0.2
KERNEL_SUM_RTOL = 1e-12        # sum_j A_j = M0, elementwise relative
CONTAINMENT_RTOL = 1e-10       # moment bounds
MOMENT_ORDER_RTOL = 1e-10      # M1^2 <= M0 M2 of every moment array (moment_order)
NO_KERNEL_SHARE_MAX = 1e-3     # production share without a fixed-source tally
# Family order (derived_consistency). Per delayed family f, the ratio of the
# mesh-summed to the global delayed production, r_f = sum_(d,b)
# M0_delayed[d, b, f] / delayed_nu_fission_global[f]. The mesh and the
# global tally are separate estimates of the family-f delayed production
# that differ by a per-run common factor near 1 (measured 0.9995 .. 1.0002 on
# the real exports, above 1 on four of the five seeds: r_f is not a share of
# the global production). The rule relies only on that factor being the
# same for every family: spread = max_f r_f / min_f r_f - 1. Measured on the
# 10 real TRIGA exports (meshes A and R1, with and without the born type): 2.3e-6 .. 1.41e-5. The smallest spread any of the 719
# non-identity family permutations of the mesh axis produces on the same
# data is 9.8e-2 (a swap of two families of similar yield; reversal gives a
# factor ~4). 1e-3 sits ~70x above the largest real spread and ~100x below
# the smallest permutation. A mesh that holds only part of the core can fail it: the share of the
# delayed production inside such a mesh depends a little on the family.
FAMILY_RATIO_SPREAD_MAX = 1e-3
CHECK_ORDER = ('manifest_present', 'producer_registered', 'provenance_chain', 'integrity',
               'fixed_strings', 'exporter_self_checks', 'layout', 'values', 'npz_equals_h5',
               'stationarity', 'derived_consistency', 'born_type_consistency', 'transposition',
               'kernel_containment', 'kinetics_eligibility')
# The checks of the exports on cylindrical meshes
# only, recorded after CHECK_ORDER (other producers' records carry none):
# ``cylindrical_mesh``  the npz bin volumes equal the manifest edges' geometric
#                       volumes (DERIVED_RTOL), the fueled-bin mask equals
#                       salt volume > readers.FUELED_TAU x bin volume, salt
#                       volume <= bin volume (1 + SALT_VOLUME_RTOL), and every
#                       pair of meshes is nested exactly (one's edges among the
#                       other's).
# ``msre_identities``   (a) the born-type nu-fission summed over
#                       type, dest and born equals the global collision
#                       nu-fission (MSRE_IDENTITY_RTOL relative); (b) every
#                       tallied mesh array of the finer mesh aggregated over
#                       the coarser one's bins equals it (MSRE_IDENTITY_RTOL of
#                       max|coarse|); (c) the sum over born type of
#                       bt_nu_fission / bt_prompt_nu_fission equals the n = 0
#                       moment (MSRE_IDENTITY_RTOL of max|M0|); (d) outside the
#                       fueled bins exactly 0: birth fractions, the born
#                       columns of every MeshBorn array, the dest rows of every
#                       collision-estimator production array; the dest rows of
#                       the track-length nu_fission_tl at most
#                       MSRE_TL_OUTSIDE_RTOL x max|array| (means;
#                       roundoff, not exactly 0).
MSRE_CHECKS = ('cylindrical_mesh', 'msre_identities')
MSRE_IDENTITY_RTOL = 1e-12        # (a)-(c) above
MSRE_TL_OUTSIDE_RTOL = 1e-12      # (d) above: nu_fission_tl dest rows outside the fueled
#                                   bins, max|.| / max|array|
SALT_VOLUME_RTOL = 1e-12          # salt volume <= bin volume x (1 + 1e-12)


# ---------------------------------------------------------------- check record

def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else repr(x)
    if isinstance(x, Path):
        return str(x)
    return x


class CheckRecord:
    """Ordered check results of one subject (an artifact, a replica set, a
    binding). status: 'pass', 'fail' (a refusal), 'warn', 'skip', 'info'."""

    def __init__(self, subject: dict):
        self.subject = dict(subject)
        self.checks: dict = {}

    def add(self, name: str, ok: bool, *, values=None, limits=None, detail: str = '',
            refusal: bool = True) -> bool:
        status = 'pass' if ok else ('fail' if refusal else 'warn')
        self.checks[name] = {'status': status, 'refusal': bool(refusal and not ok),
                             'detail': detail, 'values': _jsonable(values or {}),
                             'limits': _jsonable(limits or {})}
        return bool(ok)

    def skip(self, name: str, reason: str) -> None:
        self.checks[name] = {'status': 'skip', 'refusal': False, 'detail': reason,
                             'values': {}, 'limits': {}}

    def info(self, name: str, values=None, detail: str = '') -> None:
        self.checks[name] = {'status': 'info', 'refusal': False, 'detail': detail,
                             'values': _jsonable(values or {}), 'limits': {}}

    @property
    def refusals(self) -> list:
        return [k for k, v in self.checks.items() if v['status'] == 'fail']

    @property
    def warnings(self) -> list:
        return [k for k, v in self.checks.items() if v['status'] == 'warn']

    @property
    def refused(self) -> bool:
        return bool(self.refusals)

    def status(self, name: str) -> str | None:
        return self.checks.get(name, {}).get('status')

    def to_dict(self) -> dict:
        return {'subject': _jsonable(self.subject), 'refused': self.refused,
                'refusals': self.refusals, 'warnings': self.warnings,
                'checks': self.checks}

    def raise_if_refused(self, what: str) -> None:
        if self.refused:
            details = '; '.join(f'{k}: {self.checks[k]["detail"]}' for k in self.refusals)
            raise TFMDataError(f'{what} refused ({", ".join(self.refusals)}): {details}', self)


class _Acc:
    """Accumulates one check's outcome across computations."""

    def __init__(self):
        self.ok = True
        self.ran = False
        self.values: dict = {}
        self.limits: dict = {}
        self.notes: list = []
        self.skip_reason = None
        self.warn = False

    def test(self, cond, note: str) -> bool:
        self.ran = True
        if not cond:
            self.ok = False
            self.notes.append(note)
        return bool(cond)

    def fail(self, note: str) -> None:
        self.test(False, note)


def _rel_absmax(got, ref) -> float:
    """max|got - ref| / max|ref| (abs-max denominator; 0 when both vanish)."""
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    num = float(np.max(np.abs(got - ref))) if got.size else 0.0
    den = float(np.max(np.abs(ref))) if ref.size else 0.0
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return num / den


def _rel_part(ctx, part, whole) -> float:
    """:func:`_rel_absmax` of a sum over the bins of a mesh and the tally without that mesh. Where a run
    may have any mesh (``rules.any_tallies``), part of it may lie outside: then only the excess counts."""
    if not getattr(getattr(ctx, 'rules', None), 'any_tallies', False):
        return _rel_absmax(part, whole)
    return _rel_absmax(np.maximum(part, whole), whole)


def _get(d, *path, default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _stamp(path: Path) -> dict:
    st = os.stat(path)
    return {'path': str(path), 'size': st.st_size, 'mtime_ns': st.st_mtime_ns}


# ------------------------------------------------------------- open_artifact

class _Ctx:
    def __init__(self, root, mpath, manifest, producer, pin, compare_h5):
        self.root, self.mpath, self.manifest = root, mpath, manifest
        self.producer, self.pin, self.compare_h5 = producer, pin, compare_h5
        self.acc = {name: _Acc() for name in CHECK_ORDER[2:]}
        self.rules = readers.rules_of(producer)
        self.extra = tuple(self.rules.extra_checks(producer))
        self.acc.update({name: _Acc() for name, _fn in self.extra})
        self.cluster_build_record = None
        self.files: dict = {}
        self.spec = None             # verified spec (FS mesh/deck source)
        self.run_info = None         # verified run record
        self.chain_verified = False
        self.meshes: dict = {}
        self.fields: list = []
        self.time_edges: dict = {}
        self.npz_keys: list = []
        self.n_families = N_FAMILIES     # set from the producer/manifest in layout

    def npz(self, key):
        return readers.read_npz(self.files['npz']['path'], key)

    def field(self, name, mesh):
        for f in self.fields:
            if f.name == name and f.mesh == mesh:
                return f
        raise TFMDataError(f'field {name!r} on mesh {mesh} missing')

    def load(self, name, mesh, stat='mean'):
        return self.npz(self.field(name, mesh).key(stat))


# malformed manifests and damaged files surface as these (RuntimeError: from zipfile)
_FORM_ERRORS = (TypeError, AttributeError, OverflowError)
_DATA_ERRORS = (TFMDataError, ValueError, KeyError, IndexError, OSError, EOFError, RuntimeError,
                zipfile.BadZipFile, zlib.error, struct.error, *_FORM_ERRORS)


def _words(exc) -> str:
    """Why data were refused, from the error that they caused."""
    text = f'{type(exc).__name__}: {exc}'
    return f'a value of the export is not of the type or size that is needed here ({text})' \
        if isinstance(exc, _FORM_ERRORS) else text


def _guard(ctx: _Ctx, name: str, fn) -> None:
    """Run one computation; data errors fail check `name`."""
    try:
        fn(ctx)
    except _DATA_ERRORS as exc:
        ctx.acc[name].fail(_words(exc))


def open_artifact(path, *, pin=None, compare_h5: bool = False,
                  strict: bool = True, cluster_build_record=None) -> TFMDataset:
    """Validate one TFM artifact and return its canonical dataset.

    path: export directory (or its manifest file). pin: the case pin, the
    npz sha256 as a string, or a dict with any of 'npz', 'h5', 'manifest'.
    compare_h5: also hash the h5 copy and compare it key by key with the npz
    (needs h5py). strict: raise TFMDataError on any refusal (default);
    otherwise return the dataset with ``dataset.checks.refused`` set (only
    when the manifest and producer were readable). cluster_build_record:
    path of the build record of a cluster, read only for a kernel that needs
    it (:func:`takes_cluster_path`) and ignored otherwise (the CLI and
    run_tfm refuse one that no opened kernel uses).
    """
    path = Path(path)
    rec = CheckRecord({'path': str(path)})
    try:
        mpath, manifest = readers.read_manifest(path)
    except TFMDataError as exc:
        rec.add('manifest_present', False, detail=str(exc))
        for name in CHECK_ORDER[1:]:
            rec.skip(name, 'manifest missing')
        raise TFMDataError(f'{path}: {exc}', rec) from None
    rec.add('manifest_present', True, values={'manifest': str(mpath)})
    msha = readers.sha256_file(mpath)
    rec.subject.update(manifest=str(mpath), manifest_sha256=msha)
    try:
        producer = readers.lookup_producer(manifest)
    except _DATA_ERRORS as exc:
        why = str(exc) if isinstance(exc, TFMDataError) else _words(exc)
        rec.add('producer_registered', False, values={'key': list(readers.producer_key(manifest))},
                detail=why)
        for name in CHECK_ORDER[2:]:
            rec.skip(name, 'producer not registered')
        raise TFMDataError(f'{path}: {why}', rec) from None
    rec.add('producer_registered', True, values={'key': list(producer.key),
                                                 'label': producer.label})
    rec.subject['producer'] = producer.to_dict()
    ctx = _Ctx(mpath.parent, mpath, manifest, producer, pin, compare_h5)

    ctx.cluster_build_record = cluster_build_record
    _guard(ctx, 'provenance_chain', lambda ctx: [_guard(ctx, 'provenance_chain', fn)
                                                 for fn in ctx.rules.chain_checks(ctx)])
    _guard(ctx, 'integrity', _check_integrity)
    if 'npz' in ctx.files:
        _guard(ctx, 'layout', _setup_fields)
    if ctx.fields:
        _guard(ctx, 'fixed_strings', _check_fixed_strings)
    else:
        ctx.acc['fixed_strings'].skip_reason = 'field list unavailable'
    _guard(ctx, 'exporter_self_checks', ctx.rules.self_checks)
    later = (('stationarity', _check_stationarity), ('derived_consistency', _check_derived),
             ('born_type_consistency', _check_born_types), ('transposition', _check_transposition),
             ('kernel_containment', _check_containment))
    later += ctx.extra
    if 'npz' in ctx.files and ctx.fields:
        _guard(ctx, 'layout', _scan_keys)
        for name, fn in later:
            if ctx.acc['layout'].ok:
                _guard(ctx, name, fn)
            else:
                ctx.acc[name].skip_reason = 'layout check failed'
    else:
        reason = 'npz missing' if 'npz' not in ctx.files else 'field list unavailable'
        for name in ('values', 'npz_equals_h5', *(n for n, _ in later)):
            ctx.acc[name].skip_reason = reason
        if ctx.acc['layout'].ok:
            ctx.acc['layout'].skip_reason = reason
    _kinetics_info(ctx)

    for name in CHECK_ORDER[2:] + tuple(n for n, _ in ctx.extra):
        a = ctx.acc[name]
        if name == 'kinetics_eligibility':
            rec.info(name, a.values, '; '.join(a.notes))
        elif not a.ok:
            rec.add(name, False, values=a.values, limits=a.limits, detail='; '.join(a.notes))
        elif a.skip_reason is not None or not a.ran:
            rec.skip(name, a.skip_reason or 'not applicable to this producer')
        else:
            rec.add(name, not a.warn, values=a.values, limits=a.limits,
                    detail='; '.join(a.notes), refusal=False if a.warn else True)
    rec.subject['chain_verified'] = ctx.chain_verified
    try:
        prov = ctx.rules.provenance(ctx)
    except _DATA_ERRORS as exc:
        prov = {}
        rec.add('provenance', False, detail=_words(exc))
    ds = TFMDataset(root=ctx.root, manifest_path=mpath, manifest=manifest, manifest_sha256=msha,
                    producer=producer, meshes=ctx.meshes, fields=ctx.fields, files=ctx.files,
                    time_edges=ctx.time_edges, provenance=prov, record=rec,
                    n_families=ctx.n_families)
    rec.subject.update(seed=prov.get('seed'), statepoint_sha256=prov.get('statepoint_sha256'))
    if strict:
        rec.raise_if_refused(str(path))
    return ds


_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


# ------------------------------------------------------------------- integrity

def _check_integrity(ctx: _Ctx) -> None:
    acc, m, prod, root = ctx.acc['integrity'], ctx.manifest, ctx.producer, ctx.root
    acc.ran = True
    partial = sorted(p.name for p in root.glob('*.partial*'))
    acc.values['partial_files'] = partial
    acc.test(not partial, f'partial files present: {partial}')
    pin = ctx.pin if isinstance(ctx.pin, dict) else ({'npz': ctx.pin} if ctx.pin else {})
    unknown = set(pin) - {'npz', 'h5', 'manifest'}
    acc.test(not unknown, f'unknown pin keys {sorted(unknown)}')
    if 'manifest' in pin:
        got = readers.sha256_file(ctx.mpath)
        acc.values['manifest_sha256'] = got
        acc.test(got == pin['manifest'], f'manifest sha256 {got} differs from the pin')
    npz = root / prod.npz_name
    expected, wrong = ctx.rules.recorded_npz(prod, m)
    acc.test(wrong is None, wrong)
    if not acc.test(npz.is_file(), f'{npz} missing'):
        return
    # the file is registered even when its sha differs (the record then
    # refuses the artifact); later checks still run as diagnostics
    got = readers.sha256_file(npz)
    ctx.files['npz'] = dict(_stamp(npz), sha256=got)
    acc.values['npz'] = {'path': str(npz), 'sha256': got, 'sha256_manifest': expected}
    acc.test(got == expected, f'npz sha256 {got} differs from the manifest {expected}')
    if 'npz' in pin:
        acc.values['npz']['sha256_pin'] = pin['npz']
        acc.test(got == pin['npz'], f'npz sha256 {got} differs from the pin {pin["npz"]}')
    if not (ctx.compare_h5 or 'h5' in pin):
        acc.values['h5'] = 'not read'
        return
    if prod.h5_name is None:
        acc.values['h5'] = 'producer writes no h5'
        acc.test('h5' not in pin, 'h5 pinned but this producer writes no h5')
        return
    h5 = root / prod.h5_name
    listed = _get(m, 'artifacts_sha256', prod.h5_name)
    if not acc.test(h5.is_file() and bool(listed), f'{h5} missing or not in the manifest'):
        return
    got5 = readers.sha256_file(h5)
    ctx.files['h5'] = dict(_stamp(h5), sha256=got5)
    acc.values['h5'] = {'path': str(h5), 'sha256': got5, 'sha256_manifest': listed}
    acc.test(got5 == listed, f'h5 sha256 {got5} differs from the manifest {listed}')
    if 'h5' in pin:
        acc.values['h5']['sha256_pin'] = pin['h5']
        acc.test(got5 == pin['h5'], f'h5 sha256 {got5} differs from the pin {pin["h5"]}')


# ------------------------------------------------------- fields, fixed strings

def _setup_fields(ctx: _Ctx) -> None:
    prod, m = ctx.producer, ctx.manifest
    ctx.n_families = readers.n_families(prod, m)
    ctx.fields = readers.field_specs(prod, m)
    npz_dims = None
    if prod.role == 'fixed_source' and 'npz' in ctx.files:
        npz_dims = ctx.npz('mesh_dims')
        ctx.time_edges = {'time': np.asarray(ctx.npz('edges_A_s'), dtype=float),
                          'time_global': np.asarray(ctx.npz('edges_B_s'), dtype=float)}
    ctx.meshes = readers.manifest_meshes(prod, m, spec=ctx.spec, npz_dims=npz_dims)


def _check_fixed_strings(ctx: _Ctx) -> None:
    acc = ctx.acc['fixed_strings']
    acc.ran = True
    for name, item in readers.fixed_strings(ctx.producer, ctx.manifest, ctx.fields).items():
        if item is None:
            acc.values[name] = 'not written by this producer'
            continue
        path, want = item
        try:
            got = readers.manifest_get(ctx.manifest, path)
        except KeyError:
            acc.fail(f'{".".join(path)} missing')
            continue
        accepted = want if isinstance(want, tuple) else (want,)
        ok = acc.test(got in accepted,
                      f'{".".join(path)} = {got!r}, expected '
                      + (f'one of {list(accepted)!r}' if isinstance(want, tuple) else repr(want)))
        acc.values[name] = 'equal' if ok else 'differs'


# ---------------------------------------------------- layout, values, npz == h5

def _dtype_ok(spec: FieldSpec, arr: np.ndarray) -> bool:
    if spec.dtype == 'f8':
        return arr.dtype == np.float64
    if spec.dtype == 'i1':
        return arr.dtype == np.int8
    return arr.dtype.kind == 'i'


def _value_rule(spec: FieldSpec, stat: str, arr: np.ndarray, vacc: _Acc, key: str) -> None:
    a = np.asarray(arr)
    if a.dtype.kind == 'f' and not np.all(np.isfinite(a)):
        vacc.fail(f'{key}: non-finite values')
        vacc.values.setdefault('nonfinite_keys', []).append(key)
        return
    if a.size == 0:
        return
    if stat == 'std':
        if not vacc.test(float(a.min()) >= 0.0, f'{key}: negative std {float(a.min())}'):
            vacc.values.setdefault('negative_std_keys', []).append(key)
        return
    rule = spec.sign
    if rule == 'nonneg':
        top = float(np.max(np.abs(a)))
        lo = float(a.min())
        rel = lo / top if top > 0 else 0.0
        worst = vacc.values.get('most_negative_mean_rel', 0.0)
        if rel < worst:
            vacc.values['most_negative_mean_rel'] = rel
            vacc.values['most_negative_mean_key'] = key
        vacc.test(lo >= -NEG_MEAN_RTOL * top, f'{key}: min {lo} < -{NEG_MEAN_RTOL} x max {top}')
    elif rule == 'positive':
        vacc.test(float(a.min()) > 0, f'{key}: not positive (min {float(a.min())})')
    elif rule == 'relerr':
        vacc.test(bool(np.all((a >= 0) | (a == -1.0))), f'{key}: relative error < 0 and != -1')
    elif rule == 'status':
        vacc.test(bool(np.all((a >= 0) & (a <= 3))), f'{key}: status codes outside 0..3')
    elif rule == 'mask':
        vacc.test(bool(np.all((a == 0) | (a == 1))), f'{key}: mask values other than 0 and 1')


def _nan_allowed(ctx: _Ctx, spec: FieldSpec, stat: str, key: str, arr: np.ndarray,
                 vacc: _Acc) -> bool:
    """Value rules of a key that this producer may carry as NaN (``Rules.
    nan_allowed``). Returns False (the ordinary rules then apply and refuse
    the NaN) unless the array holds NaN, no +-inf, and equals the manifest
    record of the exported value (null for NaN, NaN position by position);
    otherwise the NaN is accepted as a 'values' warning carrying the reason
    and the remaining elements get the ordinary rules."""
    entry = ctx.rules.nan_allowed(ctx.producer, ctx.manifest).get(key)
    a = np.asarray(arr)
    if entry is None or a.dtype.kind != 'f' or not np.isnan(a).any():
        return False
    path, reason = entry
    where = '.'.join(map(str, path))
    why = _nan_record_mismatch(ctx.manifest, path, a)
    if why is not None:
        vacc.values.setdefault('nan_allowance_not_met', {})[key] = f'manifest {where}: {why}'
        return False
    vacc.warn = True
    vacc.notes.append(f'{key}: NaN accepted (manifest {where} = null): {reason}')
    vacc.values.setdefault('nan_accepted', {})[key] = {
        'n_nan': int(np.isnan(a).sum()), 'manifest_record': where, 'reason': reason}
    _value_rule(spec, stat, a[~np.isnan(a)], vacc, key)
    return True


def _holds_string(x) -> bool:
    """True when ``x`` is a string or a (nested) list holding one."""
    if isinstance(x, str):
        return True
    return isinstance(x, (list, tuple)) and any(_holds_string(v) for v in x)


def _nan_record_mismatch(manifest: dict, path: tuple, a: np.ndarray) -> str | None:
    """None when ``a`` (holding NaN, no +-inf) equals the manifest value at
    ``path`` (dict keys and list indices; only JSON null is read as NaN), else
    why not. A string record ("nan" and "NaN" included) is not numeric: the
    exporter writes JSON null for a non-finite value."""
    if np.isinf(a).any():
        return 'the npz value holds +-inf (only NaN is allowed)'
    cur = manifest
    for p in path:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        elif isinstance(cur, list) and isinstance(p, int) and -len(cur) <= p < len(cur):
            cur = cur[p]
        else:
            return 'missing'
    if _holds_string(cur):                   # np.asarray(dtype=float) would read 'nan' as NaN
        return f'{cur!r} is not numeric'
    try:
        rec = np.asarray(cur, dtype=float)       # JSON null -> NaN
    except (TypeError, ValueError):
        return f'{cur!r} is not numeric'
    if not (rec.shape == a.shape and np.array_equal(rec, a, equal_nan=True)):
        return f'{cur!r} differs from the npz value'
    return None


def _max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """max |a - b| over equal shapes; NaN against NaN counts 0, NaN against a
    number inf (0 for empty arrays)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if not a.size:
        return 0.0
    with np.errstate(invalid='ignore'):
        d = np.abs(a - b)
    d = np.where((a == b) | (np.isnan(a) & np.isnan(b)), 0.0, d)
    return float(np.max(np.where(np.isnan(d), np.inf, d)))


def _compare_h5_key(ctx: _Ctx, key: str, arr: np.ndarray, h5keys: set) -> None:
    """npz == h5 for one key (NaN equals NaN at the same position: the h5 is
    a copy, and NaN values are judged by ``values``). A key absent from the
    h5 (already reported by the key-set comparison) is not read; an h5 read
    error fails ``npz_equals_h5``, never ``layout`` (the npz layout is
    checked apart)."""
    hacc = ctx.acc['npz_equals_h5']
    if key not in h5keys:
        hacc.values['missing_in_h5'].append(key)
        return
    try:
        other = readers.read_h5(ctx.files['h5']['path'], key)
    except _DATA_ERRORS as exc:
        hacc.fail(f'{key}: h5 read failed ({type(exc).__name__}: {exc})')
        hacc.values['differing_keys'].append(key)
        return
    same = other.shape == arr.shape and other.dtype == arr.dtype \
        and bool(np.array_equal(other, arr, equal_nan=arr.dtype.kind in 'fc'))
    hacc.values['n_keys_compared'] += 1
    if not same:
        hacc.values['differing_keys'].append(key)
        if other.shape == arr.shape and arr.dtype.kind in 'fi':
            hacc.values['max_abs_diff'] = max(hacc.values['max_abs_diff'],
                                              _max_abs_diff(other, arr))
    hacc.test(same, f'{key}: npz and h5 differ')


def _scan_keys(ctx: _Ctx) -> None:
    """Per key (one array in memory at a time): dtype/shape (layout), value
    rules (values) and npz == h5 (when the h5 is read). Every npz key is
    scanned even when the h5 copy lacks keys or cannot be read; those
    failures belong to ``npz_equals_h5`` alone."""
    lacc, vacc, hacc = ctx.acc['layout'], ctx.acc['values'], ctx.acc['npz_equals_h5']
    lacc.ran = vacc.ran = True
    vacc.limits = {'mean_min_over_max_abs': -NEG_MEAN_RTOL, 'std_min': 0.0}
    vacc.values.update(n_arrays=0, most_negative_mean_rel=0.0, most_negative_mean_key=None)
    keys = readers.npz_keys(ctx.files['npz']['path'])
    ctx.npz_keys = keys
    want = {k: (f, s) for f in ctx.fields for s, k in f.keys}
    missing, extra = sorted(set(want) - set(keys)), sorted(set(keys) - set(want))
    lacc.values.update(n_keys=len(keys), missing_keys=missing, unexpected_keys=extra)
    lacc.test(not missing, f'missing keys {missing}')
    lacc.test(not extra, f'unexpected keys {extra}')
    tb = {k: len(v) - 1 for k, v in ctx.time_edges.items()}
    use_h5 = 'h5' in ctx.files
    h5keys: set = set()
    if use_h5:
        hacc.ran = True
        hacc.values.update(n_keys_compared=0, max_abs_diff=0.0, differing_keys=[],
                           missing_in_h5=[])
        try:
            h5keys = set(readers.h5_keys(ctx.files['h5']['path']))
        except _DATA_ERRORS as exc:      # ImportError (no h5py) propagates
            hacc.fail(f'h5 unreadable ({type(exc).__name__}: {exc})')
            use_h5 = False
        else:
            hacc.test(h5keys == set(keys), 'h5 and npz key sets differ: '
                      f'{sorted(h5keys ^ set(keys))}')
    else:
        hacc.skip_reason = ('producer writes no h5' if ctx.producer.h5_name is None
                            else 'h5 not read (compare_h5=False)')
    for key in keys:
        if key not in want:
            continue
        spec, stat = want[key]
        arr = ctx.npz(key)
        exp = shape_of(spec, ctx.meshes, tb, ctx.n_families)
        lacc.test(arr.shape == exp, f'{key}: shape {arr.shape}, expected {exp}')
        lacc.test(_dtype_ok(spec, arr), f'{key}: dtype {arr.dtype}, expected {spec.dtype}')
        if not _nan_allowed(ctx, spec, stat, key, arr, vacc):
            _value_rule(spec, stat, arr, vacc, key)
        vacc.values['n_arrays'] += 1
        if use_h5:
            _compare_h5_key(ctx, key, arr, h5keys)
        del arr
    # mesh descriptors stored in the npz equal the manifest meshes (per-mesh
    # prefixed keys; none for an export of one mesh)
    owner = {f.key(VALUE): f.mesh for f in ctx.fields if f.name == 'mesh_dims'}
    for mk, mesh in ctx.meshes.items():
        p = next((key[:-len('mesh_dims')] for key, m in owner.items() if m == mk), '')
        if p == '' and owner.get('mesh_dims', mk) not in (mk, None):
            continue                # the descriptors without a prefix are those of another mesh
        if f'{p}mesh_dims' in keys:
            got = [int(x) for x in ctx.npz(f'{p}mesh_dims')]
            lacc.test(got == list(mesh.dims), f'{p}mesh_dims {got} != manifest {list(mesh.dims)}')
        for corner, attr in (('lower_left', mesh.lower_left), ('upper_right', mesh.upper_right)):
            k = f'{p}mesh_{corner}'
            if k in keys and attr is not None:
                got = [float(x) for x in ctx.npz(k)]
                lacc.test(got == list(attr), f'{k} {got} != manifest {list(attr)}')
        origin = getattr(mesh, 'origin', None)      # cylindrical meshes only
        if origin is not None and f'{p}mesh_origin' in keys:
            got = [float(x) for x in ctx.npz(f'{p}mesh_origin')]
            lacc.test(got == list(origin), f'{p}mesh_origin {got} != manifest {list(origin)}')
    lacc.values['meshes'] = {k: m.to_dict() for k, m in ctx.meshes.items()}
    if ctx.time_edges:
        lacc.values['time_bins'] = tb


# ------------------------------------------------------------ physics checks

def _fs_mesh(ctx: _Ctx) -> str:
    """Mesh key of a fixed-source kernel."""
    return readers.fixed_source_mesh(ctx.producer, ctx.manifest)


def _has(ctx: _Ctx, name: str, mesh) -> bool:
    return any(f.name == name and f.mesh == mesh for f in ctx.fields)


def _other_estimators(ctx: _Ctx, a: tuple, b: tuple) -> str | None:
    """Why the arrays ``a`` and ``b``, each (name, mesh), hold no sums that agree event by event: the
    manifest names two different estimators for them. None when it names one, or none for an array, and
    for a producer whose exports do not say it (``rules.estimator``): then they are compared."""
    look = getattr(getattr(ctx, 'rules', None), 'estimator', None)
    if look is None:
        return None
    keys = [ctx.field(*x).key('mean').removesuffix('_mean') for x in (a, b)]
    one, other = (look(ctx.manifest, k) for k in keys)
    if one == other or None in (one, other):
        return None
    return f'{keys[0]} ({one}) and {keys[1]} ({other}) not compared: different estimators'


def _birth_fraction(m0) -> np.ndarray:
    row = np.asarray(m0, dtype=float).sum(axis=1)
    tot = row.sum()
    if not tot > 0:
        raise TFMDataError('total production is not positive')
    return row / tot


def _m0(ctx: _Ctx, mesh: str, stat: str = 'mean') -> np.ndarray:
    """Total n = 0 production matrix (dest, born) of a mesh: moment 0 of the
    production moments, or the plain production where a mesh has no moments
    (``stat='std'``: the standard errors of the same tally)."""
    if ctx.producer.role == 'fixed_source':
        mesh = _fs_mesh(ctx)
    if _has(ctx, 'nu_fission', mesh) and not _has(ctx, 'nu_fission_mom', mesh):
        return ctx.load('nu_fission', mesh, stat)
    return ctx.load('nu_fission_mom', mesh, stat)[0]


def _born_reductions(ctx: _Ctx, mesh: str) -> tuple:
    """Reductions of the born-type arrays of one mesh, computed with one
    born-type delayed array in memory: prompt-born production (clipped), the
    birth fractions s[i, d], and the
    sums over born type. Returns (reductions, bt_nu_fission mean)."""
    de = ctx.load('bt_delayed_nu_fission', mesh)                  # (t, d, b, f)
    de_f = de.sum(axis=3)                                         # (t, d, b)
    rows_delayed = de.sum(axis=(0, 2)).T                          # (f, d)
    de_t = de.sum(axis=0)                                         # (d, b, f)
    del de
    nu = ctx.load('bt_nu_fission', mesh)                          # (t, d, b)
    prompt = nu - de_f
    most_negative = float(min(prompt.min(), 0.0))
    row0 = np.clip(prompt, 0.0, None).sum(axis=(0, 2))           # (d,)
    del prompt
    rows = np.vstack([row0[None, :], rows_delayed])               # (i, d)
    tot = rows.sum()
    if not tot > 0:
        raise TFMDataError(f'{mesh}: total born-type production is not positive')
    out = {'s': rows / tot, 'nu_t': nu.sum(axis=0), 'prompt_t': None, 'de_t': de_t,
           'most_negative_prompt': most_negative, 'nu_minus_prompt_minus_delayed_max_rel': None}
    if _has(ctx, 'bt_prompt_nu_fission', mesh):
        pr = ctx.load('bt_prompt_nu_fission', mesh)
        npd = float(np.max(np.abs(nu - pr - de_f)) / np.max(np.abs(nu)))
        out.update(prompt_t=pr.sum(axis=0), nu_minus_prompt_minus_delayed_max_rel=npd)
        del pr
    del de_f
    return out, nu


def _check_stationarity(ctx: _Ctx) -> None:
    acc = ctx.acc['stationarity']
    prod = ctx.producer
    meshes = [m for m in ctx.meshes if _has(ctx, 'birth_fraction', m)]
    if prod.role in ('fixed_source', 'delayed_columns') or not meshes:
        acc.skip_reason = 'no exported birth fraction'
        return
    acc.ran = True
    acc.limits = {'rel_absmax': STATIONARITY_RTOL}
    for mesh in meshes:
        s_rec = _birth_fraction(_m0(ctx, mesh))
        s_exp = ctx.load('birth_fraction', mesh, VALUE)
        r = _rel_absmax(s_exp, s_rec)
        acc.values[f'{mesh}.birth_fraction_rel'] = r
        acc.values[f'{mesh}.n_active'] = int(np.count_nonzero(s_rec > 0))
        acc.test(r <= STATIONARITY_RTOL, f'{mesh}: birth fraction differs from rowsum(M0)/sum(M0) '
                 f'by {r:.3g}')


def _production(ctx: _Ctx, mesh: str):
    """Mean and standard error of the production matrix (dest, born) for the transposition check: the
    one of :func:`_m0`, else the sum over the birth type (standard errors in quadrature), else that of
    the track-length estimator. None when a run that need not tally any of them did not."""
    if ctx.producer.role == 'fixed_source' or not getattr(getattr(ctx, 'rules', None), 'any_tallies', False) \
            or _has(ctx, 'nu_fission', mesh) or _has(ctx, 'nu_fission_mom', mesh):
        return _m0(ctx, mesh), _m0(ctx, mesh, 'std')
    if _has(ctx, 'bt_nu_fission', mesh):
        return (ctx.load('bt_nu_fission', mesh).sum(axis=0),
                _col_quad(ctx.load('bt_nu_fission', mesh, 'std'), 0))
    if _has(ctx, 'nu_fission_tl', mesh):
        return ctx.load('nu_fission_tl', mesh), ctx.load('nu_fission_tl', mesh, 'std')
    return None


def _without_type(ctx: _Ctx, name: str, mesh: str):
    """A production array without born type: moment 0 of its moments, else the plain
    array; None when the export holds neither."""
    if _has(ctx, f'{name}_mom', mesh):
        return ctx.load(f'{name}_mom', mesh)[0]
    return ctx.load(name, mesh) if _has(ctx, name, mesh) else None


def _check_born_types(ctx: _Ctx) -> None:
    """Born-type birth fractions (stationarity), sums over born type against
    the arrays without born type (born_type_consistency) and the per-type
    transfer, column status and column relative error (derived_consistency).
    ``nu_minus_prompt_minus_delayed_max_rel`` (the identity bt_nu - bt_prompt -
    sum_family bt_delayed over max|bt_nu|) is a reading: recorded, never
    judged."""
    prod = ctx.producer
    bacc = ctx.acc['born_type_consistency']
    if not prod.born_type:
        bacc.skip_reason = 'producer has no born-type arrays'
        return
    sacc, dacc = ctx.acc['stationarity'], ctx.acc['derived_consistency']
    bacc.ran = sacc.ran = dacc.ran = True
    bacc.limits = {'rel_absmax': BORN_TYPE_SUM_RTOL}
    text = ctx.rules.text
    for mesh in ctx.rules.born_type_meshes(ctx):
        red, nu = _born_reductions(ctx, mesh)
        s_exp = ctx.load('bt_birth_fraction', mesh, VALUE)
        r = _rel_absmax(s_exp, red['s'])
        s = s_exp     # derived arrays below were built from the exported fractions
        sacc.values[f'{mesh}.bt_birth_fraction_rel'] = r
        sacc.test(r <= STATIONARITY_RTOL, f'{mesh}: bt_birth_fraction differs from the '
                  f'recomputed type-resolved stationarity fractions by {r:.3g}')
        # sums over born type vs the arrays without it (same events, same estimator)
        refs = {k: _without_type(ctx, name, mesh) for k, name in (
            ('nu', 'nu_fission'), ('prompt', 'prompt_nu_fission'),
            ('delayed', 'delayed_nu_fission'))}
        got = {'nu': red['nu_t'], 'prompt': red['prompt_t'], 'delayed': red['de_t']}
        for k in refs:
            if refs[k] is None or got[k] is None:
                continue
            name = {'nu': 'nu_fission', 'prompt': 'prompt_nu_fission', 'delayed': 'delayed_nu_fission'}[k]
            ref = f'{name}_mom' if _has(ctx, f'{name}_mom', mesh) else name
            other = _other_estimators(ctx, (f'bt_{name}', mesh), (ref, mesh))
            if other:
                bacc.notes.append(other)
                continue
            v = _rel_absmax(got[k], refs[k])
            bacc.values[text['born_type_sum_key'].format(mesh=mesh, k=k)] = v
            bacc.test(v <= BORN_TYPE_SUM_RTOL, f'{mesh}: sum over born type of {k} differs '
                      f'from {text["born_type_sum_reference"]} by {v:.3g}')
        ref = 'delayed_nu_fission_mom' if _has(ctx, 'delayed_nu_fission_mom', mesh) else 'delayed_nu_fission'
        if refs['delayed'] is not None and _has(ctx, 'delayed_nu_fission_rowmom', mesh) \
                and not _other_estimators(ctx, (ref, mesh), ('delayed_nu_fission_rowmom', mesh)):
            rm = ctx.load('delayed_nu_fission_rowmom', mesh)[0]
            v = _rel_part(ctx, refs['delayed'].sum(axis=1), rm)
            bacc.values[f'{mesh}.rowmom0_vs_delayed_rowsum_rel'] = v
            bacc.test(v <= BORN_TYPE_SUM_RTOL, f'{mesh}: rowmom n=0 differs from the delayed row '
                      f'sums by {v:.3g}')
        del refs, got
        _check_bt_moment_sums(ctx, bacc, mesh)
        _check_born_type_births(ctx, bacc, mesh, nu, red['s'])
        # family order of the born-type delayed arrays (summed over type)
        if ctx.n_families >= 2 and _has(ctx, 'delayed_nu_fission_global', None):
            _family_ratio(dacc, f'{mesh}.bt_delayed_nu_fission', red['de_t'].sum(axis=(0, 1)),
                          ctx.load('delayed_nu_fission_global', None), _outside(ctx, mesh))
        bacc.values[f'{mesh}.nu_minus_prompt_minus_delayed_max_rel'] = \
            red['nu_minus_prompt_minus_delayed_max_rel']
        bacc.values[f'{mesh}.prompt_births_most_negative_clipped'] = red['most_negative_prompt']
        # derived per-type transfer, column status, column relative error
        with np.errstate(divide='ignore', invalid='ignore'):
            g = np.where((s > 0)[:, None, :], nu / np.where(s > 0, s, 1.0)[:, None, :], 0.0)
        v = _rel_absmax(ctx.load('bt_transfer_nu_fission', mesh, VALUE), g)
        del g
        dacc.values[f'{mesh}.bt_transfer_rel'] = v
        dacc.test(v <= DERIVED_RTOL, f'{mesh}: bt_transfer_nu_fission differs by {v:.3g}')
        colsum = nu.sum(axis=1)
        del nu
        colsd = np.sqrt((ctx.load('bt_nu_fission', mesh, 'std') ** 2).sum(axis=1))
        births, tallied = s > 0, colsum > 0
        status = np.zeros(s.shape, dtype=np.int8)
        status[births & tallied] = 1
        status[births & ~tallied] = 2
        status[~births & tallied] = 3
        st_exp = ctx.load('bt_column_status', mesh, VALUE)
        dacc.test(np.array_equal(st_exp, status), f'{mesh}: bt_column_status differs')
        dacc.values[f'{mesh}.status_counts'] = {str(c): int((status == c).sum()) for c in range(4)}
        rel = np.where(tallied, colsd / np.where(tallied, colsum, 1.0), -1.0)
        v = _rel_absmax(ctx.load('bt_column_rel_error', mesh, VALUE), rel)
        dacc.values[f'{mesh}.bt_column_rel_error_rel'] = v
        dacc.test(v <= DERIVED_RTOL, f'{mesh}: bt_column_rel_error differs by {v:.3g}')


def _active_histories(manifest: dict) -> int | None:
    """Active histories of an eigenvalue export: particles x realizations (those of every run
    of a pooled export) x generations per batch (1 where the statepoint metadata leaves it out).
    None when the manifest does not state them as positive integers."""
    meta = manifest.get('statepoint_metadata')
    meta = meta if isinstance(meta, dict) else {}
    budget = manifest.get('budget')
    budget = budget if isinstance(budget, dict) else meta
    x = (budget.get('n_particles'), budget.get('n_realizations'),
         meta.get('generations_per_batch', 1))
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in x):
        return None
    return math.prod(x)


def _check_born_type_births(ctx: _Ctx, bacc: _Acc, mesh: str, nu, s) -> None:
    """Production per neutron born of type t, ``sum_(d, b) bt_nu_fission[t] / sum_d s[t, d]``.
    A neutron induces at most one fission, so the mean over a type stays below
    PROD_PER_BIRTH_LIMIT. ``s`` counts the births by the type made, so born types whose labels
    are exchanged show here when their shares of the births differ enough (prompt with any
    family). Two families of similar yield do not: no array of an export sees that exchange.

    A type is judged with at least BORN_TYPE_BIRTHS_MIN expected births (its share of the births
    times the active histories that the manifest states; without a stated budget this rule does
    not apply) and a relative error below TRANSPOSITION_REL_ERR_MAX. That error is the one of the
    production, its bins added in quadrature: the births are expected-value scores of every
    fission. It leaves out that one neutron scores in many bins and that the number of neutrons
    born of the type is random, so it depends on the mesh and is too small, by a factor of up to
    2.6 on the finer MSRE mesh at the run sizes used here, where a type has hundreds of births
    or more. With a few births it
    is no bound at all: a valid export could exceed the limit by chance, hence the floor. An
    exchange with a type below the floor is not seen. nu: the mean of bt_nu_fission."""
    births = np.asarray(s, dtype=float).sum(axis=1)
    n = _active_histories(ctx.manifest)
    std = ctx.load('bt_nu_fission', mesh, 'std')
    r = _column_ratio(nu.sum(axis=(1, 2)), _col_quad(std, (1, 2)), births > 0, births,
                      np.zeros_like(births), None if n is None else births * n)
    del std
    bacc.limits['production_per_birth_of_a_born_type'] = PROD_PER_BIRTH_LIMIT
    bacc.values[f'{mesh}.production_per_birth_by_born_type'] = {
        'born_types': r['judged_columns'].tolist(), 'ratio': r['judged'].tolist(),
        'excluded': r['excluded']}
    for t, x in zip(r['judged_columns'], r['judged']):
        bacc.test(x <= PROD_PER_BIRTH_LIMIT, f'{mesh}: born type {t} produces {x:.4g} neutrons per '
                  f'neutron born of it > {PROD_PER_BIRTH_LIMIT} (born types exchanged?)')


def _no_partner(ctx: _Ctx, acc: _Acc, text: str) -> None:
    """An array without the one that it is compared with: refused where a producer always writes both,
    noted where a run may have tallied one of them only (``rules.any_tallies``)."""
    if getattr(getattr(ctx, 'rules', None), 'any_tallies', False):
        acc.notes.append(text)
    else:
        acc.fail(text)


def _check_bt_moment_sums(ctx: _Ctx, bacc: _Acc, mesh: str) -> None:
    """The born-type moment tallies summed over born type reproduce the type-blind moment arrays of the same events, per moment order m:
    ``max|sum_t bt_X[t, m] - X[m]| / max|X[m]| <= BT_MOMENT_SUM_RTOL``. Recorded (values and
    limit) only for exports that carry the arrays; nothing changes for the others."""
    present = [n for n in readers.BT_MOMENT_FIELDS if _has(ctx, n, mesh)]
    if not present:
        return
    bacc.limits['bt_moment_sum_rel_absmax'] = BT_MOMENT_SUM_RTOL
    for name in present:
        ref_name = readers.BT_MOMENT_FIELDS[name]
        if not _has(ctx, ref_name, mesh):
            _no_partner(ctx, bacc, f'{mesh}: {name} without {ref_name} to check it against')
            continue
        other = _other_estimators(ctx, (name, mesh), (ref_name, mesh))
        if other:
            bacc.notes.append(other)
            continue
        got = ctx.load(name, mesh).sum(axis=0)
        ref = ctx.load(ref_name, mesh)
        if got.shape != ref.shape:
            bacc.fail(f'{mesh}: {name} summed over born type has shape {got.shape}, '
                      f'{ref_name} {ref.shape}')
            continue
        for m in range(ref.shape[0]):
            v = _rel_absmax(got[m], ref[m])
            bacc.values[f'{mesh}.{name}_sum_over_born_type_M{m}_rel'] = v
            bacc.test(v <= BT_MOMENT_SUM_RTOL, f'{mesh}: {name} summed over born type differs '
                      f'from {ref_name} (moment {m}) by {v:.3g}')
        del got, ref
    _check_bt_moment0_per_type(ctx, bacc, mesh, present)


def _check_bt_moment0_per_type(ctx: _Ctx, bacc: _Acc, mesh: str, present: list) -> None:
    """Each born type's moment 0 of a born-type moment tally
    against the plain born-type array of the same quantity (``bt_nu_fission_mom[t, 0]``
    against ``bt_nu_fission[t]``, likewise prompt and delayed), per type t:
    ``max|bt_X_mom[t, 0] - bt_X[t]| / max|bt_X[t]| <= BORN_TYPE_SUM_RTOL``. The sums over
    born type cannot see a permutation of the born-type axis; this check can.
    ``bt_absorption_mom`` has no plain per-type array and is recorded as such."""
    bacc.limits['bt_moment_m0_per_type_rel_absmax'] = BORN_TYPE_SUM_RTOL
    for name in present:
        plain = name.removesuffix('_mom')
        if not _has(ctx, plain, mesh):
            _no_partner(ctx, bacc, f'{mesh}: {name} without {plain} to check its moment 0 against')
            continue
        other = _other_estimators(ctx, (name, mesh), (plain, mesh))
        if other:
            bacc.notes.append(other)
            continue
        got = ctx.load(name, mesh)[:, 0]
        ref = ctx.load(plain, mesh)
        if got.shape != ref.shape:
            bacc.fail(f'{mesh}: {name} at moment 0 has shape {got.shape}, {plain} {ref.shape}')
            continue
        for t in range(ref.shape[0]):
            v = _rel_absmax(got[t], ref[t])
            bacc.values[f'{mesh}.{name}_M0_vs_{plain}_type{t}_rel'] = v
            bacc.test(v <= BORN_TYPE_SUM_RTOL, f'{mesh}: {name} at moment 0 differs from '
                      f'{plain} for born type {t} by {v:.3g}')
        del got, ref
    if _has(ctx, 'bt_absorption_mom', mesh):
        bacc.values[f'{mesh}.bt_absorption_mom_per_type_reference'] = \
            'none (no plain per-type absorption array)'


def moment_order(m) -> dict:
    """What every array of moments ``M_n = sum_i w_i t_i^n`` (n = 0, 1, 2 along axis 0) of one
    tally satisfies with scores w_i >= 0 at times t_i >= 0, whatever the time unit: an element
    without score has no moments (M0 = 0 gives M1 = M2 = 0, and M1 = 0 gives M2 = 0), and
    M1^2 <= M0 M2 (Cauchy-Schwarz). A negative M0, which the value rule allows at rounding
    level, counts as zero, and so does a negative M1 or M2: M2 <= 0 with M1 != 0 is an
    infinite excess. Returns the number of elements with a moment above a zero
    one and the largest M1^2/(M0 M2) - 1 (positive = violated; -inf without scores).

    Not seen: M1 and M2 exchanged (M2^2 <= M0 M1 holds for times below 1 s), M1 too small, or
    M1 and M2 in another time unit throughout. An eigenvalue export holds no time scale that
    could tell; a fixed-source kernel has its time edges (:func:`containment`)."""
    m0, m1, m2 = np.asarray(m, dtype=float)
    pos = m0 > 0
    a, b, c = m0[pos], m1[pos], m2[pos]
    with np.errstate(divide='ignore', invalid='ignore'):
        # two factors, so that no product of small moments underflows
        r = np.where(b == 0, -1.0, np.where(c <= 0, np.inf, (b / a) * (b / c) - 1.0))
    above = ((m0 <= 0) & ((m1 != 0) | (m2 != 0))) | ((m1 <= 0) & (m2 != 0))
    return {'moment_above_a_zero_one': int(np.count_nonzero(above)),
            'M1_squared_over_M0_M2_minus_1': float(np.max(r)) if r.size else -math.inf}


def _check_moments(ctx: _Ctx, acc: _Acc) -> None:
    """:func:`moment_order` of every moment array of the export."""
    for f in ctx.fields:
        if 'moment' not in f.dims:
            continue
        v = moment_order(np.moveaxis(ctx.load(f.name, f.mesh), f.dims.index('moment'), 0))
        what = f.name if f.mesh is None else f'{f.mesh}.{f.name}'
        acc.values.setdefault('moment_order', {})[what] = v
        acc.limits.update(moment_above_a_zero_one=0,
                          M1_squared_over_M0_M2_minus_1=MOMENT_ORDER_RTOL)
        n, x = v.values()
        acc.test(n == 0, f'{what}: {n} elements whose lower moment is zero and a higher one is not')
        acc.test(x <= MOMENT_ORDER_RTOL, f'{what}: M1^2 exceeds M0 M2 by {x:.3g} (relative): not '
                 f'the moments of one distribution of times')


def _check_derived(ctx: _Ctx) -> None:
    acc, prod = ctx.acc['derived_consistency'], ctx.producer
    acc.ran = True
    acc.limits = {'rel_absmax': DERIVED_RTOL}
    if ctx.rules.derived(ctx, acc):
        pass
    elif prod.role == 'fixed_source':
        for ax, e in ctx.time_edges.items():
            ok = e.size >= 2 and e[0] == 0.0 and bool(np.all(np.diff(e) > 0)) \
                and bool(np.all(np.isfinite(e)))
            acc.test(ok, f'{ax} edges are not finite, increasing and starting at 0')
        acc.values['time_edges'] = {ax: {'n': int(e.size), 'last_s': float(e[-1])}
                                    for ax, e in ctx.time_edges.items()}
        mk = _fs_mesh(ctx)
        mesh = ctx.meshes[mk]
        got = [int(x) for x in ctx.load('mesh_dims', mk, VALUE)]
        acc.test(got == list(mesh.dims), f'mesh_dims {got} != mesh {list(mesh.dims)}')
        ctx.rules.kernel_edges(ctx, acc)
    else:
        if _has(ctx, 'decay_constant', None):
            lam = ctx.load('decay_constant', None, VALUE)
            glob = ctx.load('delayed_nu_fission_global', None)
            with np.errstate(divide='ignore', invalid='ignore'):      # no production: NaN, which fails
                ref = ctx.load('decay_rate', None) / glob
            r = _rel_absmax(lam, ref)
            acc.values['decay_constant_rel'] = r
            acc.test(r <= DERIVED_RTOL, f'decay_constant_per_s differs from decay-rate / '
                     f'delayed-nu-fission by {r:.3g}')
            _check_family_order(ctx, lam, glob)
        k = float(ctx.load('k_combined', None))
        kq = _get(ctx.manifest, 'statepoint_metadata', 'k_combined')
        acc.test(isinstance(kq, list) and kq and kq[0] == k,
                 'k_combined_mean differs from statepoint_metadata.k_combined')
    _check_moments(ctx, acc)


def _family_ratio(acc: _Acc, what: str, mesh_sums, glob, outside=None) -> None:
    """Family order of one family-resolved mesh array: r_f = mesh_sums[f] /
    glob[f] constant across families to FAMILY_RATIO_SPREAD_MAX (see the
    constant). A family axis permuted against the global arrays (in the mesh
    arrays only, or in the global ones only) spreads r_f by >= 9.8e-2 on
    the real data. A family that is zero on both sides has no ratio and is
    left out; zero on one side only, or in every family, is a failure.
    ``outside()``: the share of the production known to be outside the mesh, for the message."""
    s = np.asarray(mesh_sums, dtype=float)
    g = np.asarray(glob, dtype=float)
    fam = acc.values.setdefault('family_order', {})
    if s.shape != g.shape or s.ndim != 1 or s.size < 2:
        acc.fail(f'family order {what}: {s.shape} family sums against global {g.shape}')
        return
    with np.errstate(divide='ignore', invalid='ignore'):
        r = s / g
    live = (s != 0) | (g != 0)
    q = r[live]
    ok = bool(q.size and np.all(g[live] > 0) and np.all(np.isfinite(q)) and np.all(q > 0))
    spread = float(q.max() / q.min() - 1.0) if ok else math.inf
    fam[what] = {'ratio_to_global': r, 'spread': spread}
    lost = outside() if outside is not None and not spread <= FAMILY_RATIO_SPREAD_MAX else 0.0
    acc.test(spread <= FAMILY_RATIO_SPREAD_MAX,
             f'family order {what}: mesh-summed / global delayed production per family '
             f'spreads by {spread:.3g} > {FAMILY_RATIO_SPREAD_MAX} (family axis permuted?'
             + (f' Or the mesh does not hold the whole core: up to {lost:.3g} of the production is or was '
                'born outside it, and the share inside depends on the family)' if lost else ')'))


def _outside(ctx: _Ctx, mesh: str):
    """A function for the share of the production known to be outside a mesh (``rules.share_outside``);
    None for a producer whose meshes hold the whole core."""
    look = getattr(getattr(ctx, 'rules', None), 'share_outside', None)
    return None if look is None else lambda: look(ctx, mesh)


def _check_family_order(ctx: _Ctx, lam, glob) -> None:
    """Family order of an eigenvalue export (derived_consistency): the
    decay constants strictly increase with the family index (family 1 the
    longest-lived: the delayed-group order of the nuclear data, which the
    DelayedGroupFilter bins follow), and every family-resolved mesh
    array is in the order of the global arrays (_family_ratio). Measured on
    the real exports: 0.0133 .. 2.855 /s, each step >= 2.45x. A family axis
    reversed everywhere keeps
    the ratios constant and fails the decay-constant order; one reversed in
    the mesh arrays only keeps the decay constants increasing and fails the
    ratios. The born-type arrays are checked in _check_born_types."""
    acc = ctx.acc['derived_consistency']
    if ctx.n_families < 2:
        # one family: no family axis to permute
        acc.values.setdefault('family_order', {})['note'] = (
            f'{ctx.n_families} delayed family: family order not applicable')
        return
    acc.limits['family_ratio_spread_max'] = FAMILY_RATIO_SPREAD_MAX
    lam = np.asarray(lam, dtype=float)
    inc = bool(lam.size >= 2 and np.all(np.diff(lam) > 0))
    acc.values.setdefault('family_order', {})['decay_constant'] = {
        'per_s': lam, 'strictly_increasing': inc}
    acc.test(inc, f'family order: decay_constant_per_s is not strictly increasing '
             f'({np.array2string(lam, precision=4)}; family 1 must be the longest-lived)')
    sums = {}
    for mk in ctx.meshes:     # manifest order
        if _has(ctx, 'delayed_nu_fission_mom', mk):
            sums[f'{mk}.delayed_nu_fission_mom'] = \
                ctx.load('delayed_nu_fission_mom', mk)[0].sum(axis=(0, 1))
        if _has(ctx, 'delayed_nu_fission', mk):
            sums[f'{mk}.delayed_nu_fission'] = ctx.load('delayed_nu_fission', mk).sum(axis=(0, 1))
        if _has(ctx, 'delayed_nu_fission_rowmom', mk):
            sums[f'{mk}.delayed_nu_fission_rowmom'] = \
                ctx.load('delayed_nu_fission_rowmom', mk)[0].sum(axis=0)
    for what, s in sums.items():
        _family_ratio(acc, what, s, glob, _outside(ctx, what.rpartition('.')[0]))


def _transposition_mesh(m0, absorption=None) -> dict:
    s = _birth_fraction(m0)
    act = s > 0
    ppb = m0.sum(axis=0)[act] / s[act]
    out = {'n_active_columns': int(act.sum()),
           'production_per_birth_max': float(ppb.max()) if ppb.size else None,
           'production_per_birth_frac_gt_3': float(np.mean(ppb > PROD_PER_BIRTH_LIMIT))
           if ppb.size else 0.0}
    if absorption is not None:
        apb = absorption.sum(axis=0)[act] / s[act]
        out['absorption_per_birth_max'] = float(apb.max()) if apb.size else None
        out['absorption_per_birth_median'] = float(np.median(apb)) if apb.size else None
    return out


def _col_quad(std, axis) -> np.ndarray:
    """sqrt(sum std^2) over `axis`: the standard error of a sum of tally bins
    taken as independent (quadrature)."""
    s = np.asarray(std, dtype=float)
    return np.sqrt(np.sum(s * s, axis=axis))


def _column_ratio(num, num_sigma, act, births, births_rel, expected=None) -> dict:
    """One per-birth ratio of the transposition check over the born columns.

    num: column sums N_j = sum_d X[d, j] (all columns); num_sigma: their
    standard errors sqrt(sum_d std_X[d, j]^2); act: active columns (births >
    0); births: s_j; births_rel: relative error of s_j (sigma_R_j / R_j, R_j
    the row sum of M0; 0 for an exact source share). Ratio r_j = N_j / s_j,
    relative error e_j = sqrt((sigma_N_j / N_j)^2 + births_rel_j^2); column j
    is judged iff active and e_j is finite and e_j < TRANSPOSITION_REL_ERR_MAX
    (N_j = 0 gives a non-finite e_j: excluded). expected: the expected number
    of births of every column; one below BORN_TYPE_BIRTHS_MIN is excluded
    whatever its error (None: no such rule). Returns the judged ratios
    ('judged'), their column indices and the excluded columns' record."""
    num = np.asarray(num, dtype=float)
    idx = np.flatnonzero(act)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = num[idx] / births[idx]
        rel = np.sqrt((np.asarray(num_sigma, dtype=float)[idx] / np.abs(num[idx])) ** 2
                      + np.asarray(births_rel, dtype=float)[idx] ** 2)
    n = np.full(idx.size, np.inf) if expected is None else np.asarray(expected, dtype=float)[idx]
    keep = np.isfinite(rel) & (rel < TRANSPOSITION_REL_ERR_MAX) & (n >= BORN_TYPE_BIRTHS_MIN)
    drop = ~keep
    reason = [(f'expected births {k:.3g} < {BORN_TYPE_BIRTHS_MIN}' if k < BORN_TYPE_BIRTHS_MIN else
               'relative error not finite (zero column sum)' if not math.isfinite(e) else
               f'relative error {e:.3g} >= {TRANSPOSITION_REL_ERR_MAX}')
              for e, k in zip(rel[drop], n[drop])]
    return {'judged': ratio[keep], 'judged_columns': idx[keep],
            'n_active_columns': int(idx.size), 'n_judged_columns': int(keep.sum()),
            'excluded': {'columns': idx[drop].tolist(), 'relative_error': rel[drop].tolist(),
                         'ratio': ratio[drop].tolist(), 'reason': reason}}


def _transposition_values(prod_r: dict, abs_r: dict | None = None,
                          coll_r: dict | None = None) -> dict:
    """The record values of one mesh from the judged columns of each ratio."""
    ppb = prod_r['judged']
    v = {'n_active_columns': prod_r['n_active_columns'],
         'production_per_birth_max': float(ppb.max()) if ppb.size else None,
         'production_per_birth_frac_gt_3': float(np.mean(ppb > PROD_PER_BIRTH_LIMIT))
         if ppb.size else None,
         'judged': {'production_per_birth': {'n_judged_columns': prod_r['n_judged_columns'],
                                             'excluded': prod_r['excluded']}}}
    if abs_r is not None:
        apb = abs_r['judged']
        v['absorption_per_birth_max'] = float(apb.max()) if apb.size else None
        v['absorption_per_birth_median'] = float(np.median(apb)) if apb.size else None
        v['judged']['absorption_per_birth'] = {'n_judged_columns': abs_r['n_judged_columns'],
                                               'excluded': abs_r['excluded']}
    if coll_r is not None:
        c = coll_r['judged']
        v['absorption_collision'] = float(c.max()) if c.size else None
        v['judged']['absorption_collision'] = {'n_judged_columns': coll_r['n_judged_columns'],
                                               'excluded': coll_r['excluded']}
    return v


def _judge_transposition(acc: _Acc, mesh: str, v: dict, what: str) -> None:
    """Tests on the judged columns; a ratio with no judged column is refused."""
    ns = {k: d['n_judged_columns'] for k, d in v['judged'].items()}
    for k, n in ns.items():
        acc.test(n > 0, f'{mesh}: no {what} column of {k} has relative error < '
                        f'{TRANSPOSITION_REL_ERR_MAX} ({v["n_active_columns"]} active): the '
                        f'transposition check cannot judge it')
    if ns['production_per_birth'] > 0:
        acc.test(v['production_per_birth_frac_gt_3'] <= PROD_PER_BIRTH_FRAC_MAX,
                 f'{mesh}: {v["production_per_birth_frac_gt_3"]:.3%} of {what} columns judged '
                 f'({ns["production_per_birth"]} with relative error < '
                 f'{TRANSPOSITION_REL_ERR_MAX}) have production per birth > '
                 f'{PROD_PER_BIRTH_LIMIT} (transposed matrix?)')
    for k, n in (('absorption_per_birth_max', ns.get('absorption_per_birth', 0)),
                 ('absorption_collision', ns.get('absorption_collision', 0))):
        if v.get(k) is not None and n > 0:
            acc.test(v[k] <= ABS_PER_BIRTH_MAX, f'{mesh}: {k} {v[k]:.4g} > '
                     f'{ABS_PER_BIRTH_MAX} (transposed matrix?)')


def _check_transposition(ctx: _Ctx) -> None:
    """Production and absorption per birth of the born columns against absolute limits. A
    transposed matrix fails when a column's sum differs enough from its row sum; a matrix whose
    row and column sums are nearly equal passes in both orientations, and no other array of an
    export separates them once every array is transposed alike."""
    acc, prod = ctx.acc['transposition'], ctx.producer
    acc.ran = True
    acc.limits = {'absorption_per_birth_max': ABS_PER_BIRTH_MAX,
                  'production_per_birth_limit': PROD_PER_BIRTH_LIMIT,
                  'frac_columns_above_limit_max': PROD_PER_BIRTH_FRAC_MAX,
                  'relative_error_max': TRANSPOSITION_REL_ERR_MAX,
                  'judged_column_rule': (
                      'active born column j whose per-birth ratio r_j = sum_d X[d, j] / s_j has '
                      'e_j = sqrt((sigma_N_j / N_j)^2 + (sigma_R_j / R_j)^2) < relative_error_max'
                      f'{ctx.rules.text["judged_by"]}; sigmas: the export std summed in quadrature; R_j = '
                      'sum_b M0[j, b] (an exact source share has no error term)')}
    if prod.role == 'delayed_columns':
        # births are the source shares of the born bins (not rowsum(M0)/sum(M0))
        for mesh in ctx.meshes:
            share = np.asarray(ctx.load('source_share', mesh, VALUE), dtype=float)
            act = share > 0
            zero = np.zeros_like(share)
            nf = ctx.load('nu_fission', mesh)
            pr = _column_ratio(nf.sum(axis=0), _col_quad(ctx.load('nu_fission', mesh, 'std'), 0),
                               act, share, zero)
            del nf
            ar = None
            if _has(ctx, 'absorption', mesh):
                ar = _column_ratio(ctx.load('absorption', mesh).sum(axis=0),
                                   _col_quad(ctx.load('absorption', mesh, 'std'), 0),
                                   act, share, zero)
            v = _transposition_values(pr, ar)
            acc.values[mesh] = v
            _judge_transposition(acc, mesh, v, 'source')
        acc.notes.append('delayed-column kernel: births are the source shares of the born bins')
        return
    # The source share of a time kernel is not known. Without it nothing separates a matrix M from its
    # transpose: with the shares s_b = sum_d M[d, b] / sum(M) either is a kernel that makes sum(M)
    # neutrons per birth in every bin. So the result is a warning unless the source is converged.
    refuse = prod.role != 'fixed_source' \
        or getattr(getattr(ctx, 'rules', None), 'kernel_source_converged', True)
    for mesh in ctx.meshes:
        tallied = _production(ctx, mesh)
        if tallied is None:
            acc.values[mesh] = {'not_judged': 'no production by birth bin on this mesh'}
            acc.notes.append(f'{mesh}: not judged: the export has no production by birth bin on this mesh')
            continue
        m0, m0s = tallied
        del tallied
        s = _birth_fraction(m0)
        act = s > 0
        row = m0.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            births_rel = np.where(act, _col_quad(m0s, 1) / np.abs(row), np.inf)
        pr = _column_ratio(m0.sum(axis=0), _col_quad(m0s, 0), act, s, births_rel)
        del m0, m0s
        ar = cr = None
        if prod.role == 'eigenvalue' and _has(ctx, 'absorption', mesh):
            ar = _column_ratio(ctx.load('absorption', mesh).sum(axis=0),
                               _col_quad(ctx.load('absorption', mesh, 'std'), 0),
                               act, s, births_rel)
        if _has(ctx, 'bt_absorption_mom', mesh):
            # born type first, then dest: the order of the sums fixes their last bits
            abc = ctx.load('bt_absorption_mom', mesh)[:, 0].sum(axis=0).sum(axis=0)
            abcs = _col_quad(ctx.load('bt_absorption_mom', mesh, 'std')[:, 0], (0, 1))
            cr = _column_ratio(abc, abcs, act, s, births_rel)
        v = _transposition_values(pr, ar, cr)
        acc.values[mesh] = v
        found = acc if refuse else _Acc()
        _judge_transposition(found, mesh, v, 'active')
        if not found.ok and not refuse:
            acc.warn = True
            acc.notes += found.notes
            if v['judged']['production_per_birth']['n_judged_columns']:
                acc.notes.append(f'{mesh}: not refused, because there are two possible causes: the matrix is '
                                 'transposed, or the source of the run is far from the converged fission '
                                 'source. The births per bin are taken from the production there, which '
                                 'holds for a converged source only')
    if prod.role == 'fixed_source':
        acc.notes.append('fixed-source run: production per birth only (no absorption tally), '
                         'births from its own rowsum(M0)/sum(M0)')


def containment(a, edges, m0, m1, m2) -> dict:
    """sum_j A_j = M0 and the bounds sum_j A_j t_lo,j <= M1 <= sum_j A_j t_hi,j
    (t^2 alike) for histories born at t = 0.
    Violations are relative to M_n (positive = violated). Where M_n is 0, a bound of 0 is met
    exactly (0), and any other one is violated or met by an infinite amount. Times are not
    negative, so M1 and M2 are 0 together: where only one is, its lower bound is violated by an
    infinite amount. NaN data give NaN."""
    a = np.asarray(a, dtype=float)
    e = np.asarray(edges, dtype=float)
    lo, hi = e[:-1], e[1:]
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))

    def rel(excess, m, other=None):
        """The largest excess / m over the elements with M0 > 0; inf if m is 0 where other is not."""
        zero = m == 0
        with np.errstate(invalid='ignore'):
            r = excess / np.where(nz & ~zero, m, 1.0)
        far = np.where(excess > 0, np.inf, np.where(excess < 0, -np.inf, excess))      # 0 and NaN stay
        if other is not None:
            far = np.where(other > 0, np.inf, far)
        return float(np.max(np.where(nz, np.where(zero, far, r), -np.inf)))
    s0 = a.sum(axis=-1)
    l1, h1 = (a * lo).sum(axis=-1), (a * hi).sum(axis=-1)
    l2, h2 = (a * lo ** 2).sum(axis=-1), (a * hi ** 2).sum(axis=-1)
    nz = (m0 > 0) | np.isnan(m0)
    v = {'sum_A_vs_M0_max_rel': float(np.max(np.abs(s0 - m0)[nz] / m0[nz])) if nz.any() else 0.0,
         'M1_below_lower_max_rel': rel(l1 - m1, m1, m2),
         'M1_above_upper_max_rel': rel(m1 - h1, m1),
         'M2_below_lower_max_rel': rel(l2 - m2, m2, m1),
         'M2_above_upper_max_rel': rel(m2 - h2, m2),
         'n_nonzero': int(np.count_nonzero(nz)),
         'zero_M0_with_nonzero_A': int(np.count_nonzero(~nz & (s0 != 0)))}
    v['worst_violation_rel'] = _worst_of(
        [v['M1_below_lower_max_rel'], v['M1_above_upper_max_rel'],
         v['M2_below_lower_max_rel'], v['M2_above_upper_max_rel']])
    return v


def _violation(v: dict) -> str:
    """The words for the worst violation of :func:`containment`."""
    text = f'moment containment violated by {v["worst_violation_rel"]:.3g}'
    if math.inf in (v['M1_below_lower_max_rel'], v['M2_below_lower_max_rel']):
        text += (' (a first or second moment of 0 says that all production is at time 0, but the '
                 'time bins or the other moment say that it is not)')
    return text


def _check_containment(ctx: _Ctx) -> None:
    acc = ctx.acc['kernel_containment']
    if ctx.producer.role != 'fixed_source':
        acc.skip_reason = 'not a fixed-source kernel'
        return
    acc.ran = True
    tol = ctx.rules.kernel_sum_rtol(ctx, acc, KERNEL_SUM_RTOL)
    acc.limits = {'sum_A_vs_M0_rel': tol, 'bounds_rel': CONTAINMENT_RTOL}
    mk = _fs_mesh(ctx)
    a, m = ctx.load('nu_fission_time', mk), ctx.load('nu_fission_mom', mk)
    el = containment(a, ctx.time_edges['time'], m[0], m[1], m[2])
    del a, m
    hb = ctx.load('nu_fission_time_global', None)
    mg = ctx.load('nu_fission_mom_global', None)
    gl = containment(hb, ctx.time_edges['time_global'], mg[0], mg[1], mg[2])
    acc.values.update(per_element_edges_A=el, global_edges_B=gl)
    known = getattr(getattr(ctx, 'rules', None), 'containment_cause', None)
    cause = known(ctx.manifest) if known else ''        # of moments that are too small
    for what, v in (('per element', el), ('global', gl)):
        acc.test(v['sum_A_vs_M0_max_rel'] <= tol,
                 f'{what}: sum_j A_j differs from M0 by {v["sum_A_vs_M0_max_rel"]:.3g}')
        acc.test(v['worst_violation_rel'] <= CONTAINMENT_RTOL,
                 f'{what}: {_violation(v)}'
                 + (cause if max(v['M1_above_upper_max_rel'], v['M2_above_upper_max_rel'])
                    <= CONTAINMENT_RTOL else ''))
        acc.test(v['zero_M0_with_nonzero_A'] == 0,
                 f'{what}: {v["zero_M0_with_nonzero_A"]} elements with A but no M0')


# ------------------------------------------------- cylindrical meshes, fueled bins

# the tallied mesh arrays that must agree between nested meshes (identity (b))
# and the production arrays among them (identity (d): dest rows outside the
# fueled bins exactly 0, those of the track-length ones in MSRE_TRACKLENGTH at
# most MSRE_TL_OUTSIDE_RTOL x max|array|)
MSRE_TALLIED = ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
                'nu_fission_tl', 'absorption', 'inverse_velocity', 'bt_nu_fission',
                'bt_prompt_nu_fission', 'bt_delayed_nu_fission', 'bt_absorption_mom')
MSRE_PRODUCTION = ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
                   'nu_fission_tl', 'bt_nu_fission', 'bt_prompt_nu_fission',
                   'bt_delayed_nu_fission')
MSRE_TRACKLENGTH = ('nu_fission_tl',)


def _mesh_pairs(ctx: _Ctx) -> list:
    """(fine, coarse) key pairs of every two meshes, fine = more bins."""
    keys = list(ctx.meshes)
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            out.append((a, b) if ctx.meshes[a].n_bins >= ctx.meshes[b].n_bins else (b, a))
    return out


def _check_cylindrical_mesh(ctx: _Ctx) -> None:
    """The ``cylindrical_mesh`` check (see :data:`MSRE_CHECKS`)."""
    acc = ctx.acc['cylindrical_mesh']
    acc.ran = True
    tau, vtol, stol = readers.FUELED_TAU, ctx.rules.bin_volume_rtol, ctx.rules.salt_volume_rtol
    acc.limits = {'bin_volume_rel_absmax': vtol, 'fueled_tau': tau,
                  'salt_over_bin_volume_max': 1.0 + stol}
    for k, mesh in ctx.meshes.items():
        if not _has(ctx, 'bin_volume', k):
            continue
        v = np.asarray(ctx.load('bin_volume', k, VALUE), dtype=float)
        r = _rel_absmax(v, mesh.bin_volumes())
        salt = np.asarray(ctx.load('salt_volume', k, VALUE), dtype=float)
        mask = np.asarray(ctx.load('fueled_bins', k, VALUE))
        want = salt > tau * v
        with np.errstate(divide='ignore', invalid='ignore'):          # a volume of 0 fails below
            over = float(np.max(salt / v)) if v.size else 0.0
        acc.values[k] = {'bin_volume_rel': r, 'n_fueled': int(np.count_nonzero(mask)),
                         'n_bins': int(v.size), 'salt_over_bin_volume_max': over,
                         'mask_equals_threshold': bool(np.array_equal(mask.astype(bool), want))}
        acc.test(r <= vtol, f'{k}: bin volumes differ from the edges\' geometric volumes '
                 f'by {r:.3g} (flat order or edges?)')
        acc.test(bool(np.array_equal(mask.astype(bool), want)),
                 f'{k}: fueled_bins differs from salt_volume > {tau:g} x bin_volume')
        acc.test(over <= 1.0 + stol, f'{k}: salt volume exceeds the bin volume '
                 f'(max ratio {over:.17g})')
    nest = {}
    for fine, coarse in _mesh_pairs(ctx):
        nm = ctx.meshes[fine].nesting_map(ctx.meshes[coarse])
        nest[f'{coarse}_in_{fine}'] = nm is not None
        acc.test(nm is not None or not ctx.rules.nested_meshes,
                 f'mesh {coarse} is not nested exactly in mesh {fine} '
                 f'({ctx.rules.text["nesting"]})')
    acc.values['nesting'] = nest


def _aggregate(arr: np.ndarray, axes, nm: np.ndarray, n_coarse: int) -> np.ndarray:
    """Sum the mesh axes ``axes`` of ``arr`` over the bins of a coarser mesh
    (``nm[i]`` = coarse bin of fine bin i); unbuffered ``np.add.at`` in fine
    index order, no BLAS."""
    out = np.asarray(arr, dtype=float)
    for ax in axes:
        x = np.moveaxis(out, ax, 0)
        acc = np.zeros((n_coarse,) + x.shape[1:])
        np.add.at(acc, nm, x)
        out = np.moveaxis(acc, 0, ax)
    return out


def _check_msre_identities(ctx: _Ctx, name: str = 'msre_identities') -> None:
    """The check ``name`` (see :data:`MSRE_CHECKS`); an identity is judged where
    the export holds its arrays."""
    acc = ctx.acc[name]
    acc.ran = True
    tol = MSRE_IDENTITY_RTOL
    acc.limits = {'a_rel': tol, 'b_rel_absmax': tol, 'c_rel_absmax': tol,
                  'd': 'exactly 0 (births, born columns, collision-estimator dest rows)',
                  'd_tracklength_dest_rows_rel_absmax': MSRE_TL_OUTSIDE_RTOL}
    glob = (float(ctx.load('nu_fission_global', None)) if _has(ctx, 'nu_fission_global', None)
            else None)
    vals = {'a': {}, 'b': {}, 'c': {}, 'd': {}, 'd_tracklength_dest_rows_rel_absmax': {}}
    for k in ctx.meshes:
        bt = ctx.load('bt_nu_fission', k) if _has(ctx, 'bt_nu_fission', k) else None
        other = None if bt is None or glob is None else _other_estimators(
            ctx, ('bt_nu_fission', k), ('nu_fission_global', None))
        if other:
            acc.notes.append(other)
        elif bt is not None and glob is not None:
            a = _rel_part(ctx, bt.sum(), glob)
            vals['a'][k] = a
            acc.test(a <= tol, f'(a) {k}: born-type nu-fission summed over type, dest and born '
                     f'differs from the global collision nu-fission by {a:.3g}')
        for name, ref in (('bt_nu_fission', 'nu_fission_mom'),
                          ('bt_prompt_nu_fission', 'prompt_nu_fission_mom')):
            if not (_has(ctx, name, k) and _has(ctx, ref, k)):
                continue
            other = _other_estimators(ctx, (name, k), (ref, k))
            if other:
                acc.notes.append(other)
                continue
            got = bt if name == 'bt_nu_fission' else ctx.load(name, k)
            c = _rel_absmax(got.sum(axis=0), ctx.load(ref, k)[0])
            vals['c'][f'{k}.{name}'] = c
            acc.test(c <= tol, f'(c) {k}: sum over born type of {name} differs from {ref}[0] '
                     f'by {c:.3g}')
        del bt
        if not _has(ctx, 'fueled_bins', k):
            continue
        off = np.flatnonzero(np.asarray(ctx.load('fueled_bins', k, VALUE)) == 0)
        d = {}
        for name in ('birth_fraction', 'bt_birth_fraction'):
            if not _has(ctx, name, k):
                continue
            arr = ctx.load(name, k, VALUE)
            d[f'{name}.nonzero_outside'] = int(np.count_nonzero(np.take(arr, off, axis=-1)))
        mag, tl = {}, {}
        for f in ctx.fields:
            if f.mesh != k or f.kind != 'tally':
                continue
            arr = ctx.npz(f.key('mean'))
            top = float(np.max(np.abs(arr))) or 1.0
            for ax, what in (('born', 'born_columns'), ('dest', 'dest_rows')):
                if ax not in f.dims or (ax == 'dest' and f.name not in MSRE_PRODUCTION):
                    continue
                sub = np.take(arr, off, axis=f.dims.index(ax))
                n = int(np.count_nonzero(sub))
                d[f'{f.name}.{what}_nonzero_outside'] = n
                if n:
                    mag[f'{f.name}.{what}'] = float(np.max(np.abs(sub))) / top
                if ax == 'dest' and f.name in MSRE_TRACKLENGTH:
                    tl[f.name] = float(np.max(np.abs(sub))) / top if n else 0.0
            del arr
        if mag:
            vals.setdefault('d_magnitude_rel_absmax', {})[k] = mag
        vals['d'][k] = dict(d, n_outside=int(off.size))
        vals['d_tracklength_dest_rows_rel_absmax'][k] = tl
        exact = {f'{n}.dest_rows_nonzero_outside' for n in MSRE_TRACKLENGTH}
        bad = {n: v for n, v in d.items() if v and n not in exact}
        acc.test(not bad, f'(d) {k}: nonzero entries outside the fueled bins: {bad}')
        for n, r in tl.items():
            acc.test(r <= MSRE_TL_OUTSIDE_RTOL, f'(d) {k}: {n} dest rows outside the fueled '
                     f'bins reach {r:.3g} of max|{n}| (limit {MSRE_TL_OUTSIDE_RTOL:g})')
    for fine, coarse in _mesh_pairs(ctx):
        nm = ctx.meshes[fine].nesting_map(ctx.meshes[coarse])
        if nm is None and not ctx.rules.nested_meshes:
            continue
        if nm is None:
            acc.fail(f'(b) {coarse} not nested in {fine}: aggregation identity not evaluable')
            continue
        nc = ctx.meshes[coarse].n_bins
        for name in MSRE_TALLIED:
            if not (_has(ctx, name, fine) and _has(ctx, name, coarse)):
                continue
            other = _other_estimators(ctx, (name, fine), (name, coarse))
            if other:
                acc.notes.append(other)
                continue
            f = ctx.field(name, fine)
            axes = [i for i, ax in enumerate(f.dims) if ax in ('dest', 'born')]
            agg = _aggregate(ctx.npz(f.key('mean')), axes, nm, nc)
            b = _rel_absmax(agg, ctx.load(name, coarse))
            del agg
            vals['b'][f'{coarse}_in_{fine}.{name}'] = b
            acc.test(b <= tol, f'(b) {name}: {fine} aggregated over the {coarse} bins differs '
                     f'from {coarse} by {b:.3g} of max|{coarse}|')
    acc.values.update(vals)


def _kinetics_info(ctx: _Ctx) -> None:
    acc, prod = ctx.acc['kinetics_eligibility'], ctx.producer
    acc.ran = True
    eligible = prod.role == 'eigenvalue' and prod.time_moments
    acc.values = {'time_moments': prod.time_moments, 'born_type': prod.born_type,
                  'eligible': eligible and prod.born_type,
                  'eligible_with_allow_typeblind': eligible}
    if not prod.time_moments:
        acc.notes.append('no time moments: refused for kinetics')
    elif prod.role != 'eigenvalue':
        acc.notes.append('fixed-source kernel: a kernel input, not an operator source')
    elif not prod.born_type:
        acc.notes.append(ctx.rules.text['typeblind'])


def _compatibility(rec: CheckRecord, datasets: list, gate_records=()) -> None:
    """Deck, cross-section and mesh hashes equal; builds equal or linked."""
    labels = [f'{i}:{d.label}' for i, d in enumerate(datasets)]
    # inputs of one form of export share the rules that say how models are compared and how
    # builds may be linked
    rules = {readers.rules_of(d.producer) for d in datasets}
    one = rules.pop() if len(rules) == 1 else readers.DEFAULT_RULES
    for what, vals in (('deck_sha256', one.decks(datasets)),
                       ('cross_sections_sha256',
                        [d.provenance.get('cross_sections_sha256') for d in datasets])):
        known = {v for v in vals if v is not None}
        if len(known) > 1:
            rec.add(f'compatibility_{what}', False, values=dict(zip(labels, vals)),
                    detail=f'{what} differs across inputs')
        else:
            unknown = [lab for lab, v in zip(labels, vals) if v is None]
            rec.add(f'compatibility_{what}', not unknown, values={'value': next(iter(known), None),
                                                                 'unverified': unknown},
                    detail=f'unverified for {unknown}' if unknown else '', refusal=False)
    mesh_keys = sorted({k for d in datasets for k in d.meshes})
    vals, bad, weak = {}, [], []
    for k in mesh_keys:
        ms = [(lab, d.meshes[k]) for lab, d in zip(labels, datasets) if k in d.meshes]
        shas = {m.sha256 for _, m in ms if m.sha256 is not None}
        dims = {tuple(m.dims) for _, m in ms}
        vals[k] = {'sha256': sorted(shas), 'dims': sorted(list(x) for x in dims)}
        if len(shas) > 1 or len(dims) > 1:
            bad.append(k)
        if any(m.sha256 is None for _, m in ms) and len(ms) > 1:
            weak.append(k)
    if bad:
        rec.add('compatibility_mesh', False, values=vals, detail=f'meshes differ: {bad}')
    else:
        # a mesh known by its dims only (fixed-source check without its spec)
        # is unverified, a warning like an unknown deck or cross-section hash
        rec.add('compatibility_mesh', not weak, values=dict(vals, unverified=weak),
                detail=f'mesh corners unverified (dims only) for {weak}' if weak else '',
                refusal=False)
    builds = [d.build for d in datasets]
    distinct = sorted({tuple(b) for b in builds}, key=str)
    if len(distinct) == 1 and all(distinct[0]):
        rec.add('compatibility_build', True, values={'mode': 'equal',
                                                     'build': list(distinct[0])})
        return
    one.link_builds(rec, datasets, labels, distinct, gate_records)


def _inputs_validated(rec: CheckRecord, datasets: list) -> None:
    """Every input passed its own checks (a dataset opened with
    strict=False may carry refusals)."""
    bad = [f'{i}:{d.label}' for i, d in enumerate(datasets) if d.checks.refused]
    rec.add('inputs_validated', not bad, values={'refused_inputs': bad},
            detail=f'inputs refused by their own checks: {bad}' if bad else '')


def check_replicas(datasets: list, *, gate_records=()) -> CheckRecord:
    """Replica set: one producer, distinct seeds and statepoint sha256,
    equal budgets, and compatibility (deck, cross sections, meshes, build).
    Raises TFMDataError on refusal; returns the record."""
    rec = CheckRecord({'kind': 'replica_set', 'members': [d.label for d in datasets]})
    if not datasets:
        rec.add('replica_independence', False, detail='empty replica set')
        rec.raise_if_refused('replica set')
    _inputs_validated(rec, datasets)
    keys = {d.key for d in datasets}
    seeds = [d.seed for d in datasets]
    sps = [d.statepoint_sha256 for d in datasets]
    budgets = [{k: v for k, v in (d.provenance.get('budget') or {}).items() if k != 'seed'}
               for d in datasets]
    notes = []
    pooled = any(d.provenance.get('pooled') for d in datasets)
    if len(keys) != 1:
        notes.append(f'more than one producer: {sorted(map(str, keys))}')
    if pooled:
        # pooled exports are distinct when no run seed and no
        # run statepoint appears in two replicas (the union over the replicas' runs)
        run_seeds = [list(d.provenance.get('run_seeds') or [d.seed]) for d in datasets]
        run_sps = [list(d.provenance.get('run_statepoints_sha256') or [d.statepoint_sha256])
                   for d in datasets]
        flat_s = [x for r in run_seeds for x in r]
        flat_p = [x for r in run_sps for x in r]
        if any(x is None for x in flat_s) or len(set(flat_s)) != len(flat_s):
            notes.append(f'run seeds not distinct across the (pooled) replicas: {run_seeds}')
        if any(x is None for x in flat_p) or len(set(flat_p)) != len(flat_p):
            notes.append('run statepoint sha256 not distinct across the (pooled) replicas')
    else:
        if any(s is None for s in seeds) or len(set(seeds)) != len(seeds):
            notes.append(f'seeds not distinct: {seeds}')
        if any(s is None for s in sps) or len(set(sps)) != len(sps):
            notes.append('statepoint sha256 not distinct')
    if any(b != budgets[0] for b in budgets):
        notes.append(f'budgets differ: {budgets}')
    values = {'producer': [list(k) for k in keys], 'seeds': seeds,
              'statepoint_sha256': sps, 'budget': budgets[0]}
    if pooled:
        values.update(run_seeds=run_seeds, run_statepoints_sha256=run_sps,
                      distinctness='union of the run seeds and run statepoints (pooled exports)')
    rec.add('replica_independence', not notes, values=values, detail='; '.join(notes))
    _compatibility(rec, datasets, gate_records)
    if len(keys) == 1:
        readers.rules_of(datasets[0].producer).replicas(rec, datasets)
    for g in gate_records:
        rec.info(f'gate_record:{g.path}', {'sha256': g.sha256, 'phase': g.phase})
    rec.raise_if_refused('replica set')
    return rec


def require_kinetics(ds: TFMDataset, *, allow_typeblind: bool = False) -> None:
    """Refuse an artifact as a kinetics-operator source: exports without
    time moments and fixed-source kernels always; type-blind exports unless
    allow_typeblind."""
    p = ds.producer
    rec = CheckRecord({'kind': 'kinetics_eligibility', 'artifact': ds.label})
    if not p.time_moments:
        rec.add('kinetics_eligibility', False, detail=f'{p.label}: '
                + readers.rules_of(p).text['no_time_moments'])
    elif p.role != 'eigenvalue':
        rec.add('kinetics_eligibility', False, detail=f'{p.label}: a fixed-source kernel is '
                'not an operator source')
    elif not p.born_type and not allow_typeblind:
        rec.add('kinetics_eligibility', False, detail=f'{p.label}: '
                + readers.rules_of(p).text['typeblind'])
    else:
        rec.add('kinetics_eligibility', True, values={'typeblind': not p.born_type})
    rec.raise_if_refused(ds.label)


@dataclass
class KernelBinding:
    """A fixed-source kernel bound to eigenvalue replicas on one mesh. For a
    kernel replica set (:func:`bind_fixed_source_set`) ``kernel`` is the
    :class:`PooledKernel` (the point kernel), ``members`` holds one binding
    per kernel of the set (each kernel alone, for the per-kernel
    evaluations) and ``member_ids`` their case ids; both are empty for one
    kernel."""
    kernel: TFMDataset
    replicas: list
    record: CheckRecord
    no_kernel_mask: dict = field(default_factory=dict)     # replica label -> (dest, born) bool
    no_kernel_share: dict = field(default_factory=dict)    # replica label -> share
    members: list = field(default_factory=list)            # kernel set: per-kernel bindings
    member_ids: list = field(default_factory=list)         # kernel set: the kernels' case ids
    # born 'prompt': the kernel applies to the prompt-born group only;
    # support_mask: the common support (n, n) of a kernel set (support 'common')
    born: str | None = None
    support_mask: np.ndarray | None = None

    @property
    def is_kernel_set(self) -> bool:
        return bool(self.members)

    def set_options(self, *, born=None, support_mask=None) -> 'KernelBinding':
        """Set the options on this binding and every member binding."""
        for b in [self, *self.members]:
            b.born = born
            b.support_mask = support_mask
        return self


def kernel_support(kernel, mesh: str) -> np.ndarray:
    """The (dest, born) elements a fixed-source kernel samples: histogram mass and
    positive M0 and M1 (the binned forms' eligibility)."""
    a = np.asarray(kernel.load('nu_fission_time', mesh), dtype=float)
    m = np.asarray(kernel.load('nu_fission_mom', mesh), dtype=float)
    return (a.sum(axis=2) > 0) & (m[0] > 0) & (m[1] > 0)


def common_support(kernels: list, mesh: str) -> np.ndarray:
    """The elements sampled by every kernel
    of a set (logical AND of :func:`kernel_support`)."""
    kernels = list(kernels)
    if not kernels:
        raise ValueError('common support of no kernels')
    out = kernel_support(kernels[0], mesh)
    for k in kernels[1:]:
        out = out & kernel_support(k, mesh)
    return out


def _recorded_npz(ds):
    """The npz sha256 that the manifest of ``ds`` records."""
    return readers.rules_of(ds.producer).recorded_npz(ds.producer, ds.manifest)[0]


def bind_fixed_source(kernel: TFMDataset, replicas: list, *, gate_records=(),
                      mesh: str = 'A') -> KernelBinding:
    """Bind a fixed-source kernel to eigenvalue replicas.

    Refused unless: the kernel validated (npz sha256 equal to its manifest,
    containment and sum A = M0 to 1e-12); the replicas are eigenvalue exports
    with time moments on the same mesh (equal mesh hash) and distinct labels
    (the per-replica masks and shares are keyed by label); deck and cross
    sections agree; builds are equal, or linked where the form of export allows
    it (``Rules.link_builds``); and in every replica the share of production in elements with replica
    production but no fixed-source tally is <= 1e-3. Those elements use the
    ``two_moment`` kernel from the eigenvalue moments, never a constant
    default. The K(omega) sensitivity to that fallback needs the kinetics
    operator: the record carries a ``no_kernel_fallback`` info entry marking
    it as not measured, which
    :func:`msrnoise.tfm.frequency.record_fallback_sensitivity` replaces with
    the measured values."""
    rec = CheckRecord({'kind': 'fixed_source_binding', 'kernel': kernel.label,
                       'replicas': [r.label for r in replicas], 'mesh': mesh})
    ok_kind = kernel.producer.role == 'fixed_source' and kernel.has('nu_fission_time', mesh) \
        and bool(replicas) and all(r.producer.role == 'eigenvalue' and r.producer.time_moments
                                   and r.has('nu_fission_mom', mesh) for r in replicas)
    # the per-replica no-kernel mask and share are keyed by label: two
    # replicas with one label (same producer, seed and last two path parts,
    # e.g. a copy) would collide
    labels = [r.label for r in replicas]
    dup = sorted({lab for lab in labels if labels.count(lab) > 1})
    notes = []
    if not ok_kind:
        notes.append('need a fixed-source kernel and eigenvalue replicas with time moments '
                     f'on mesh {mesh}')
    if dup:
        notes.append(f'replica labels not unique {dup}: the no-kernel masks and shares are '
                     'keyed by label; bind distinct artifacts')
    ok_kind = ok_kind and not dup
    rec.add('binding_inputs', ok_kind, values={'kernel': kernel.producer.label,
                                               'replicas': [r.producer.label for r in replicas],
                                               'duplicate_labels': dup},
            detail='; '.join(notes))
    kc = kernel.checks
    ok_k = kc.status('integrity') == 'pass' and kc.status('kernel_containment') == 'pass' \
        and not kc.refused
    rec.add('kernel_validated', ok_k,
            values={'npz_sha256': (kernel.files.get('npz') or {}).get('sha256'),
                    'kernel_export_sha256': _recorded_npz(kernel),
                    'containment': kc.checks.get('kernel_containment', {}).get('values')},
            detail='' if ok_k else f'kernel refused by its own checks {kc.refusals} or its '
                                   'integrity/containment did not pass')
    if not ok_kind:
        rec.raise_if_refused('fixed-source binding')
    _inputs_validated(rec, list(replicas))
    rules = readers.rules_of(kernel.producer)
    rules.before_binding(rec, [kernel], list(replicas))
    _compatibility(rec, [kernel, *replicas], gate_records)
    m0_fs = kernel.load('nu_fission_mom', mesh)[0]
    has_fs = m0_fs > 0
    out = KernelBinding(kernel, list(replicas), rec)
    shares, counts, extra = {}, {}, {}
    for r in replicas:
        m0 = r.load('nu_fission_mom', mesh)[0]
        if m0.shape != m0_fs.shape:
            rec.add('no_kernel_share', False, detail=f'{r.label}: shape {m0.shape} != kernel '
                    f'{m0_fs.shape}')
            rec.raise_if_refused('fixed-source binding')
        miss = (m0 > 0) & ~has_fs
        share = float(m0[miss].sum() / m0.sum())
        out.no_kernel_mask[r.label] = miss
        out.no_kernel_share[r.label] = share
        shares[r.label], counts[r.label] = share, int(miss.sum())
        extra[r.label] = int((has_fs & ~(m0 > 0)).sum())
    worst = _worst_of(shares.values())
    rec.add('no_kernel_share', worst <= NO_KERNEL_SHARE_MAX,
            values={'share': shares, 'n_elements': counts, 'max': worst,
                    'definition': 'sum of replica M0[d, b] over elements with M0 > 0 but no '
                                  'fixed-source M0, over sum(M0) (mesh elements (dest, born))',
                    'fixed_source_elements_without_replica_production': extra},
            limits={'max': NO_KERNEL_SHARE_MAX},
            detail='' if worst <= NO_KERNEL_SHARE_MAX else
            f'production share without a fixed-source kernel {worst:.3g} > {NO_KERNEL_SHARE_MAX}')
    rec.info('no_kernel_fallback', {'policy': rules.text['no_kernel_fallback'],
                                    'k_omega_sensitivity_to_exponential': 'not measured: needs '
                                    'the kinetics operator (msrnoise.tfm.'
                                    'record_fallback_sensitivity)'})
    rec.raise_if_refused('fixed-source binding')
    return out


# --------------------------------------------------------- fixed-source kernel sets

class PooledKernel:
    """The pooled kernel of a fixed-source kernel replica set (
    :func:`bind_fixed_source_set`): the point kernel of the set.

    It stands in for a :class:`~msrnoise.tfm.dataset.TFMDataset` where a
    kernel binding reads one (``load``, ``has``, ``field``, ``time_edges``,
    ``label``, ``files``, ``producer``, ``meshes``, ``build``). A tally
    field's mean is the histories-weighted mean of the kernels' means
    (every export is per source neutron, so it is the pooled tally): with
    equal histories, which the set requires, the plain mean ``sum_k m_k /
    n`` summed in set order. Its std is the combined ``sqrt(sum_k w_k^2
    std_k^2)`` (independent runs). A meta or derived field (time edges, mesh
    descriptors; equal across the set) is the first kernel's. Means are
    computed once and kept read-only; a std is computed on request. It has
    no file of its own (``files`` is empty: the kernels' npz sha256 are
    those of :attr:`members`)."""

    def __init__(self, members, mesh: str, histories, set_id=None):
        self.members = list(members)
        if len(self.members) < 2:
            raise TFMDataError('a pooled kernel needs at least 2 kernels')
        self.mesh = mesh
        self.set_id = set_id
        first = self.members[0]
        self.producer = first.producer
        self.meshes = dict(first.meshes)
        self.time_edges = dict(first.time_edges)
        self.n_families = first.n_families
        self.histories = [float(h) for h in histories]
        total = sum(self.histories)
        if len(self.histories) != len(self.members) or not total > 0:
            raise TFMDataError('pooled kernel: one positive history count per kernel needed')
        self.weights = [h / total for h in self.histories]
        self.equal_histories = len(set(self.histories)) == 1
        self.files = {}
        self.label = 'pooled(' + ','.join(m.label for m in self.members) + ')'
        self.manifest_sha256 = None
        self.provenance = {}
        self._means = {}

    @property
    def build(self) -> tuple:
        return self.members[0].build

    @property
    def seed(self):
        return None

    def has(self, name: str, mesh: str | None = None) -> bool:
        return all(m.has(name, mesh) for m in self.members)

    def field(self, name: str, mesh: str | None = None):
        return self.members[0].field(name, mesh)

    def field_list(self) -> list:
        return self.members[0].field_list()

    def load(self, name: str, mesh: str | None = None, stat: str | None = None,
             source: str = 'npz') -> np.ndarray:
        f = self.field(name, mesh)
        stat = f.stats[0] if stat is None else stat
        if f.kind != 'tally':
            return self.members[0].load(name, mesh, stat, source)
        if stat == 'mean':
            key = (f.ident, source)
            if key not in self._means:
                arr = self._pooled_mean(name, mesh, source)
                arr.flags.writeable = False
                self._means[key] = arr
            return self._means[key]
        if stat == 'std':
            acc = None
            for w, m in zip(self.weights, self.members):
                s = np.asarray(m.load(name, mesh, 'std', source), dtype=float)
                term = (w * s) ** 2
                acc = term if acc is None else acc + term
            return np.sqrt(acc)
        raise KeyError(f'pooled kernel: field {name!r} has no statistic {stat!r}')

    def _pooled_mean(self, name, mesh, source) -> np.ndarray:
        if self.equal_histories:          # the plain mean, summed in set order
            acc = np.array(self.members[0].load(name, mesh, 'mean', source), dtype=float)
            for m in self.members[1:]:
                acc += np.asarray(m.load(name, mesh, 'mean', source), dtype=float)
            acc /= len(self.members)
            return acc
        acc = None
        for w, m in zip(self.weights, self.members):
            term = w * np.asarray(m.load(name, mesh, 'mean', source), dtype=float)
            acc = term if acc is None else acc + term
        return acc

    def describe(self) -> dict:
        return {'kind': 'pooled fixed-source kernel', 'label': self.label, 'mesh': self.mesh,
                'set_id': self.set_id, 'members': [m.label for m in self.members],
                'histories': self.histories, 'weights': self.weights,
                'equal_histories': self.equal_histories,
                'definition': 'tally means: histories-weighted mean of the kernels\' means '
                              '(plain mean sum_k / n for equal histories); std: '
                              'sqrt(sum_k w_k^2 std_k^2); meta fields: the first kernel\'s'}


def _kernel_histories(ds):
    """Histories of a fixed-source kernel run: particles per batch x batches
    of its statepoint budget (None when unknown)."""
    b = ds.provenance.get('budget') or {}
    n, nb = b.get('n_particles'), b.get('n_batches')
    ok = all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in (n, nb))
    return n * nb if ok else None


def _field_layout(ds) -> list:
    return sorted([f.name, str(f.mesh), list(f.dims), [list(k) for k in f.keys], f.kind,
                   f.dtype] for f in ds.field_list())


def _one_value(rec: CheckRecord, name: str, values: dict, what: str, *, distinct=False) -> None:
    """Check that every kernel's value is known and they are all equal
    (``distinct``: pairwise different); a refusal otherwise."""
    vals = list(values.values())
    unknown = [k for k, v in values.items() if v is None]
    notes = []
    if unknown:
        notes.append(f'{what} unknown for {unknown}')
    known = [json.dumps(v, sort_keys=True, default=str) for v in vals if v is not None]
    if distinct and len(set(known)) != len(known):
        notes.append(f'{what} not distinct: {values}')
    if not distinct and len(set(known)) > 1:
        notes.append(f'{what} differs across the kernels: {values}')
    rec.add(name, not notes, values={'per_kernel': values}, detail='; '.join(notes))


def _independent_sources(rec: CheckRecord, values: dict, source_pins) -> None:
    """The ``kernel_set_source`` check of a set of
    kernels on independent sources: every kernel's source sha256 is known and equals
    its pin, and the pins name exactly the set's kernel ids and are pairwise different."""
    pins = {str(k): (None if v is None else str(v).lower())
            for k, v in dict(source_pins or {}).items()}
    notes = []
    unknown = [k for k, v in values.items() if v is None]
    if unknown:
        notes.append(f'source.h5 sha256 unknown for {unknown}')
    missing = [k for k in values if k not in pins]
    extra = sorted(k for k in pins if k not in values)
    if missing:
        notes.append(f'source pins missing for {missing}')
    if extra:
        notes.append(f'source pins name kernels not in the set: {extra}')
    wrong = {k: {'source': v, 'pin': pins[k]} for k, v in values.items()
             if v is not None and k in pins and str(v).lower() != pins[k]}
    if wrong:
        notes.append(f'source.h5 sha256 differs from its pin: {wrong}')
    pv = list(pins.values())
    if len(set(pv)) != len(pv):
        notes.append(f'source pins not pairwise different: {pins}')
    rec.add('kernel_set_source', not notes,
            values={'mode': 'independent', 'per_kernel': values, 'pins': pins},
            detail='; '.join(notes))


def _same_runs(rec: CheckRecord, ids: list, kernels: list, sources: dict, same_runs) -> None:
    """``kernel_set_same_runs``: a cross-mesh set on
    independent sources is the primary set's runs on another mesh: kernel i has the
    statepoint sha256 and source sha256 of primary kernel i."""
    prim = list(same_runs)
    notes = []
    per = {}
    if len(prim) != len(kernels):
        notes.append(f'{len(kernels)} kernels, the primary set has {len(prim)}')
    for i, (kid, k) in enumerate(zip(ids, kernels)):
        if i >= len(prim):
            break
        p = prim[i]
        prules = readers.rules_of(p.producer)
        psrc = prules.source_sha256(p, prules.run_inputs(p))
        per[kid] = {'statepoint_sha256': k.statepoint_sha256,
                    'primary_statepoint_sha256': p.statepoint_sha256,
                    'source_sha256': sources[kid], 'primary_source_sha256': psrc}
        if k.statepoint_sha256 is None or k.statepoint_sha256 != p.statepoint_sha256:
            notes.append(f'{kid}: statepoint sha256 {k.statepoint_sha256} is not primary kernel '
                         f'{i}\'s {p.statepoint_sha256}')
        if sources[kid] is None or sources[kid] != psrc:
            notes.append(f'{kid}: source sha256 {sources[kid]} is not primary kernel {i}\'s '
                         f'{psrc}')
    rec.add('kernel_set_same_runs', not notes, values={'per_kernel': per},
            detail='; '.join(notes))


def bind_fixed_source_set(kernels: list, replicas: list, *, gate_records=(), mesh: str = 'A',
                          ids=None, set_id=None, share_refusal: bool = True,
                          sources: str = 'shared', source_pins=None,
                          same_runs=None) -> KernelBinding:
    """Bind a fixed-source kernel replica set to eigenvalue replicas.

    Refused (TFMDataError) unless:

    * ``kernel_set_inputs``: at least 2 kernels, each a fixed-source kernel
      on ``mesh``; the replicas eigenvalue exports with time moments on the
      mesh; kernel and replica labels unique;
    * ``kernels_validated``: every kernel passes the kernel checks on its
      own (integrity; ``kernel_containment``: sum A = M0 to 1e-12 and the
      moment bounds 1e-10);
    * independence of the kernels: ``kernel_set_distinct`` (distinct seeds
      and statepoint sha256), ``kernel_set_histories`` (equal histories,
      particles x batches, and equal budgets), ``kernel_set_source`` (one
      source.h5 sha256), ``kernel_set_build`` (one build: libopenmc sha256
      and printed commit, equal, not linked), ``kernel_set_mesh`` (one mesh:
      the kernels' mesh descriptors equal), ``kernel_set_time_edges`` (one
      set of time edges, bitwise) and ``kernel_set_tally_layout`` (one
      producer and field layout and one ``tallies.xml`` sha256). An unknown
      value is a refusal: independence must be shown;
    * the replicas validated and compatible with the kernels (deck, cross
      sections, mesh; builds), as :func:`bind_fixed_source`;
    * ``pooled_kernel_containment``: the pooled kernel (:class:`PooledKernel`,
      the point kernel) passes containment (sum A = M0 within the kernels'
      own limit, bounds 1e-10);
    * ``no_kernel_share``: in every replica the production share in elements
      without pooled fixed-source production is <= 1e-3 (the pooled support:
      an element tallied by any kernel); each kernel's own share is recorded
      (``values.per_kernel``), never refused.

    Returns a :class:`KernelBinding` whose ``kernel`` is the pooled kernel
    and whose ``members`` are the per-kernel bindings (each kernel alone,
    its own no-kernel masks and shares; record kind
    ``fixed_source_binding``, no share refusal) for the per-kernel
    evaluations. ids: the kernels' case ids (default their labels).
    share_refusal: False records the pooled
    ``no_kernel_share`` as a warning instead of refusing it (the
    leave-one-out and half pools of the jackknife kernel term, judged like
    the members).

    sources: 'shared' (default; the check
    above, its record unchanged) or 'independent': ``kernel_set_source`` then
    passes only when every kernel's source sha256 is known and equals its
    pin in ``source_pins`` ({kernel id: sha256}), and the pins name exactly
    the set's kernel ids and are pairwise different (record values {mode,
    per_kernel, pins}); every other check runs unchanged. same_runs
    (independent only): the primary set's kernels, in order; the
    ``kernel_set_same_runs`` check then requires kernel i to have primary
    kernel i's statepoint sha256 and source sha256 (a cross-mesh set: the
    same runs on another mesh)."""
    if sources not in ('shared', 'independent'):
        raise ValueError(f"sources must be 'shared' or 'independent', not {sources!r}")
    if sources == 'shared' and (source_pins is not None or same_runs is not None):
        raise TFMDataError('source_pins and same_runs apply to sources independent only')
    if sources == 'independent' and source_pins is None:
        raise TFMDataError('sources independent needs source_pins (one pinned source.h5 '
                           'sha256 per kernel)')
    kernels, replicas = list(kernels), list(replicas)
    ids = [k.label for k in kernels] if ids is None else list(ids)
    pooled_label = 'pooled(' + ','.join(k.label for k in kernels) + ')'
    rec = CheckRecord({'kind': 'fixed_source_kernel_set_binding', 'kernel': pooled_label,
                       'set_id': set_id, 'kernel_ids': ids,
                       'kernels': [k.label for k in kernels],
                       'replicas': [r.label for r in replicas], 'mesh': mesh})
    klabels, rlabels = [k.label for k in kernels], [r.label for r in replicas]
    notes = []
    if len(kernels) < 2:
        notes.append(f'a kernel set needs at least 2 kernels (got {len(kernels)})')
    if len(ids) != len(kernels) or len(set(ids)) != len(ids):
        notes.append(f'kernel ids not unique or not one per kernel: {ids}')
    bad_k = [lab for lab, k in zip(ids, kernels)
             if not (k.producer.role == 'fixed_source' and k.has('nu_fission_time', mesh)
                     and k.has('nu_fission_mom', mesh))]
    if bad_k:
        notes.append(f'not fixed-source kernels on mesh {mesh}: {bad_k}')
    if not replicas or not all(r.producer.role == 'eigenvalue' and r.producer.time_moments
                               and r.has('nu_fission_mom', mesh) for r in replicas):
        notes.append(f'need eigenvalue replicas with time moments on mesh {mesh}')
    for what, labs in (('kernel', klabels), ('replica', rlabels)):
        dup = sorted({lab for lab in labs if labs.count(lab) > 1})
        if dup:
            notes.append(f'{what} labels not unique {dup}: bind distinct artifacts')
    rec.add('kernel_set_inputs', not notes,
            values={'n_kernels': len(kernels), 'kernels': [k.producer.label for k in kernels],
                    'replicas': [r.producer.label for r in replicas]},
            detail='; '.join(notes))
    rec.raise_if_refused('fixed-source kernel set')
    per, bad = {}, []
    for kid, k in zip(ids, kernels):
        kc = k.checks
        ok = kc.status('integrity') == 'pass' and kc.status('kernel_containment') == 'pass' \
            and not kc.refused
        per[kid] = {'npz_sha256': (k.files.get('npz') or {}).get('sha256'),
                    'kernel_export_sha256': _recorded_npz(k),
                    'containment': kc.checks.get('kernel_containment', {}).get('values'),
                    'validated': ok}
        if not ok:
            bad.append(kid)
    rec.add('kernels_validated', not bad, values={'per_kernel': per},
            detail='' if not bad else f'kernels refused by their own checks or whose '
                                      f'integrity/containment did not pass: {bad}')
    rules = readers.rules_of(kernels[0].producer)
    inputs = {kid: readers.rules_of(k.producer).run_inputs(k) for kid, k in zip(ids, kernels)}
    seeds = {kid: k.seed for kid, k in zip(ids, kernels)}
    sps = {kid: k.statepoint_sha256 for kid, k in zip(ids, kernels)}
    dn = []
    for what, vals in (('seeds', seeds), ('statepoint sha256', sps)):
        unknown = [k for k, v in vals.items() if v is None]
        if unknown:
            dn.append(f'{what} unknown for {unknown}')
        known = [v for v in vals.values() if v is not None]
        if len(set(known)) != len(known):
            dn.append(f'{what} not distinct: {vals}')
    rec.add('kernel_set_distinct', not dn, values={'seeds': seeds, 'statepoint_sha256': sps},
            detail='; '.join(dn))
    histories = {kid: _kernel_histories(k) for kid, k in zip(ids, kernels)}
    budgets = {kid: {key: v for key, v in (k.provenance.get('budget') or {}).items()
                     if key != 'seed'} for kid, k in zip(ids, kernels)}
    hn = []
    hv = list(histories.values())
    if any(h is None for h in hv):
        hn.append(f'histories unknown for {[k for k, h in histories.items() if h is None]}')
    elif len(set(hv)) != 1:
        hn.append(f'histories differ: {histories}')
    if any(b != next(iter(budgets.values())) for b in budgets.values()):
        hn.append(f'budgets differ: {budgets}')
    rec.add('kernel_set_histories', not hn,
            values={'histories': histories, 'budgets': budgets,
                    'manifest_histories': {kid: k.manifest.get('histories')
                                           for kid, k in zip(ids, kernels)}},
            detail='; '.join(hn))
    src_vals = {kid: readers.rules_of(k.producer).source_sha256(k, inputs[kid])
                for kid, k in zip(ids, kernels)}
    if sources == 'independent':
        _independent_sources(rec, src_vals, source_pins)
        if same_runs is not None:
            _same_runs(rec, ids, kernels, src_vals, same_runs)
    else:
        _one_value(rec, 'kernel_set_source', src_vals, 'source.h5 sha256')
    _one_value(rec, 'kernel_set_build',
               {kid: readers.rules_of(k.producer).known_build(k.build)
                for kid, k in zip(ids, kernels)},
               'build (libopenmc sha256, printed commit)')
    _one_value(rec, 'kernel_set_mesh',
               {kid: ({'sha256': k.meshes[mesh].sha256, 'dims': list(k.meshes[mesh].dims)}
                      if mesh in k.meshes else None) for kid, k in zip(ids, kernels)},
               f'mesh {mesh}')
    edges = {}
    for kid, k in zip(ids, kernels):
        edges[kid] = {name: np.asarray(e, dtype=float) for name, e in k.time_edges.items()}
    e0 = next(iter(edges.values()))
    te_bad = [kid for kid, e in edges.items()
              if set(e) != set(e0) or any(e[n].shape != e0[n].shape
                                          or not np.array_equal(e[n], e0[n]) for n in e0)]
    rec.add('kernel_set_time_edges', not te_bad,
            values={'axes': sorted(e0), 'n_edges': {n: int(e0[n].size) for n in e0},
                    'differing': te_bad},
            detail='' if not te_bad else f'time edges differ from {ids[0]}\'s: {te_bad}')
    _one_value(rec, 'kernel_set_tally_layout',
               {kid: ({'producer': list(k.producer.key), 'fields': _field_layout(k),
                       'tallies_xml_sha256': inputs[kid]['tallies.xml']}
                      if inputs[kid].get('tallies.xml') else None)
                for kid, k in zip(ids, kernels)},
               'tally layout (producer, field layout, tallies.xml sha256)')
    rec.raise_if_refused('fixed-source kernel set')
    _inputs_validated(rec, replicas)
    rules.before_binding(rec, kernels, replicas)
    _compatibility(rec, [*kernels, *replicas], gate_records)
    rec.raise_if_refused('fixed-source kernel set')
    pooled = PooledKernel(kernels, mesh, [histories[kid] for kid in ids], set_id=set_id)
    tol = KERNEL_SUM_RTOL
    for k in kernels:
        lim = (k.checks.checks.get('kernel_containment', {}).get('limits') or {}).get(
            'sum_A_vs_M0_rel')
        if isinstance(lim, (int, float)) and math.isfinite(lim):
            tol = max(tol, float(lim))
    el = containment(pooled.load('nu_fission_time', mesh), pooled.time_edges['time'],
                     *pooled.load('nu_fission_mom', mesh))
    gl = containment(pooled.load('nu_fission_time_global', None),
                     pooled.time_edges['time_global'],
                     *pooled.load('nu_fission_mom_global', None))
    cn = []
    for what, v in (('per element', el), ('global', gl)):
        if not v['sum_A_vs_M0_max_rel'] <= tol:
            cn.append(f'{what}: sum_j A_j differs from M0 by {v["sum_A_vs_M0_max_rel"]:.3g}')
        if not v['worst_violation_rel'] <= CONTAINMENT_RTOL:
            cn.append(f'{what}: {_violation(v)}')
        if v['zero_M0_with_nonzero_A'] != 0:
            cn.append(f'{what}: {v["zero_M0_with_nonzero_A"]} elements with A but no M0')
    rec.add('pooled_kernel_containment', not cn,
            values={'per_element_edges_A': el, 'global_edges_B': gl,
                    'pooled_kernel': pooled.describe()},
            limits={'sum_A_vs_M0_rel': tol, 'bounds_rel': CONTAINMENT_RTOL},
            detail='; '.join(cn))
    rec.raise_if_refused('fixed-source kernel set')
    m0_pool = pooled.load('nu_fission_mom', mesh)[0]
    m0_rep = {}
    for r in replicas:
        m0 = r.load('nu_fission_mom', mesh)[0]
        if m0.shape != m0_pool.shape:
            rec.add('no_kernel_share', False, detail=f'{r.label}: shape {m0.shape} != kernel '
                    f'{m0_pool.shape}')
            rec.raise_if_refused('fixed-source kernel set')
        m0_rep[r.label] = m0

    def shares_on(support):
        masks, shares, counts, extra = {}, {}, {}, {}
        for lab, m0 in m0_rep.items():
            miss = (m0 > 0) & ~support
            masks[lab] = miss
            shares[lab] = float(m0[miss].sum() / m0.sum())
            counts[lab] = int(miss.sum())
            extra[lab] = int((support & ~(m0 > 0)).sum())
        return masks, shares, counts, extra
    out = KernelBinding(pooled, replicas, rec, member_ids=ids)
    masks, shares, counts, extra = shares_on(m0_pool > 0)
    out.no_kernel_mask.update(masks)
    out.no_kernel_share.update(shares)
    per_kernel = {}
    for kid, k in zip(ids, kernels):
        mrec = CheckRecord({'kind': 'fixed_source_binding', 'kernel': k.label,
                            'replicas': rlabels, 'mesh': mesh, 'member_of_kernel_set': set_id,
                            'kernel_id': kid})
        mm, ms, mc, mx = shares_on(np.asarray(k.load('nu_fission_mom', mesh)[0]) > 0)
        mrec.info('kernel_set_member', {'set_id': set_id, 'kernel_id': kid,
                                        'pooled_kernel': pooled_label},
                  'one kernel of a kernel set, alone (the per-kernel evaluations); the set '
                  'binding\'s checks (fixed_source_kernel_set_binding) cover it')
        mrec.info('no_kernel_share', {'share': ms, 'n_elements': mc, 'max': _worst_of(ms.values()),
                                      'fixed_source_elements_without_replica_production': mx},
                  'this kernel\'s own support: recorded, not refused (the set is judged on '
                  'the pooled support)')
        out.members.append(KernelBinding(k, replicas, mrec, mm, ms))
        per_kernel[kid] = {'share': ms, 'n_elements': mc, 'max': _worst_of(ms.values())}
    worst = _worst_of(shares.values())
    rec.add('no_kernel_share', worst <= NO_KERNEL_SHARE_MAX, refusal=share_refusal,
            values={'share': shares, 'n_elements': counts, 'max': worst,
                    'definition': 'sum of replica M0[d, b] over elements with M0 > 0 but no '
                                  'pooled fixed-source M0 (no kernel of the set tallied them), '
                                  'over sum(M0) (mesh elements (dest, born))',
                    'fixed_source_elements_without_replica_production': extra,
                    'per_kernel': per_kernel,
                    'per_kernel_definition': 'the same share on each kernel\'s own support '
                                             '(recorded, not refused)'},
            limits={'max': NO_KERNEL_SHARE_MAX},
            detail='' if worst <= NO_KERNEL_SHARE_MAX else
            f'production share without a pooled fixed-source kernel {worst:.3g} > '
            f'{NO_KERNEL_SHARE_MAX}')
    rec.info('no_kernel_fallback', {'policy': rules.text['no_kernel_fallback'],
                                    'k_omega_sensitivity_to_exponential': 'not measured: needs '
                                    'the kinetics operator (msrnoise.tfm.'
                                    'record_fallback_sensitivity)'})
    rec.raise_if_refused('fixed-source kernel set')
    return out


# --------------------------------------------------------- delayed-column kernel sets

DC_BINDING_KIND = 'delayed_column_binding'
DC_PER_BIRTH = ('array[..., b] / source_share[b] on the source bins of the kernel (0 '
                'elsewhere)')
DC_POOLED = ('per born bin, the per-birth arrays of the kernels averaged with the weights '
             'born_histories (equal histories: the plain mean, summed in set order); std '
             'sqrt(sum_k w_k^2 std_k^2) (independent runs)')

def per_birth_weights(raw, mask, nm, n_coarse) -> np.ndarray:
    """Weights of an aggregation onto a coarser mesh: ``w[b] = raw[b] /
    sum_{b' in mask, nm[b'] = nm[b]} raw[b']`` on the fine bins of ``mask``,
    0 elsewhere (``nm[b]``: the coarse bin of fine bin b). ValueError when a
    coarse bin's masked weights do not sum to a positive value."""
    raw = np.asarray(raw, dtype=float)
    m = np.asarray(mask, dtype=bool)
    r = np.where(m, raw, 0.0)
    tot = np.zeros(int(n_coarse))
    np.add.at(tot, np.asarray(nm)[m], r[m])
    den = tot[np.asarray(nm)]
    if np.any(m & ~(den > 0)):
        raise ValueError('aggregation weights: a coarse bin has no positive masked weight')
    return np.where(m, r / np.where(m, den, 1.0), 0.0)


def aggregate_per_birth(arr, nm, n_coarse, weights) -> np.ndarray:
    """``out[..., D, B] = sum_{b: nm[b] = B} w[b] sum_{d: nm[d] = D} arr[..., d, b]``:
    per-birth columns (dest, born on the last two axes) of a fine mesh
    aggregated onto a coarser one with born-bin weights ``w`` (e.g.
    :func:`per_birth_weights`); unbuffered ``np.add.at`` in fine index
    order (:func:`_aggregate`), no BLAS."""
    a = np.asarray(arr, dtype=float)
    w = np.asarray(weights, dtype=float)
    if a.ndim < 2 or a.shape[-1] != w.size or a.shape[-2] != w.size:
        raise ValueError('aggregate_per_birth: arr must end in (dest, born) on the fine mesh')
    a = a * w
    return _aggregate(a, [a.ndim - 2, a.ndim - 1], np.asarray(nm), int(n_coarse))


@dataclass
class DelayedColumnBinding:
    """A delayed-column kernel set bound to
    eigenvalue replicas on one mesh (:func:`bind_delayed_columns`).
    ``columns`` is the pooled kernel's :class:`~msrnoise.tfm.operator.
    DelayedColumns` on the mesh (the point columns); ``member_columns`` the
    columns of each kernel alone (a set of at least two; the kernel term);
    ``histories`` the pooled born histories per bin of the mesh."""
    kernels: list
    ids: list
    set_id: str | None
    mesh: str
    replicas: list
    record: CheckRecord
    columns: object = None
    member_columns: list = field(default_factory=list)
    histories: np.ndarray | None = None
    pooled_column_rel_se: np.ndarray | None = None
    source_mesh: str = 'C2'

    @property
    def is_kernel_set(self) -> bool:
        return len(self.kernels) >= 2

    def describe(self) -> dict:
        return {'kind': 'delayed-column kernel set', 'set_id': self.set_id, 'mesh': self.mesh,
                'kernel_ids': list(self.ids), 'kernels': [k.label for k in self.kernels],
                'npz_sha256': [(k.files.get('npz') or {}).get('sha256') for k in self.kernels],
                'n_bins_with_column': int(self.columns.bins.size),
                'per_birth': DC_PER_BIRTH, 'pooled': DC_POOLED,
                'aggregation': (None if self.mesh == self.source_mesh else
                                readers.rules_of(self.kernels[0].producer).text[
                                    'column_aggregation'])}


def _dc_kernel_per_birth(k, mesh: str) -> dict:
    """The per-birth arrays of one delayed-column kernel on ``mesh``
    (:data:`DC_PER_BIRTH`): nu-fission, delayed-nu-fission and the three
    moment arrays, and the column totals with their std."""
    share = np.asarray(k.load('source_share', mesh, VALUE), dtype=float)
    mask = share > 0

    def pb(name, born_axis, stat='mean'):
        a = np.asarray(k.load(name, mesh, stat), dtype=float)
        shape = [1] * a.ndim
        shape[born_axis] = share.size
        sh = share.reshape(shape)
        ok = np.broadcast_to(mask.reshape(shape), a.shape)
        return np.divide(a, sh, out=np.zeros_like(a), where=ok)
    return {'nu': pb('nu_fission', 1), 'delayed': pb('delayed_nu_fission', 1),
            'nu_mom': pb('nu_fission_mom', 2), 'prompt_mom': pb('prompt_nu_fission_mom', 2),
            'delayed_mom': pb('delayed_nu_fission_mom', 2),
            'column': pb('column_nu_fission', 0), 'column_std': pb('column_nu_fission', 0, 'std'),
            'mask': mask, 'share': share,
            'histories': np.asarray(k.load('born_histories', mesh, VALUE), dtype=float)}


def _dc_pool(parts: list, weights) -> dict:
    """The pooled per-birth arrays (:data:`DC_POOLED`). weights None: the
    plain mean in set order; else (n_kernels, n_bins) per born bin."""
    born_axis = {'nu': 1, 'delayed': 1, 'nu_mom': 2, 'prompt_mom': 2, 'delayed_mom': 2,
                 'column': 0}
    out = {}
    for key, ax in born_axis.items():
        if weights is None:
            acc = np.array(parts[0][key], dtype=float)
            for p in parts[1:]:
                acc += p[key]
            acc /= len(parts)
        else:
            acc = None
            for w, p in zip(weights, parts):
                shape = [1] * p[key].ndim
                shape[ax] = w.size
                term = p[key] * np.asarray(w).reshape(shape)
                acc = term if acc is None else acc + term
        out[key] = acc
    w = weights if weights is not None else np.full((len(parts), parts[0]['column'].size),
                                                    1.0 / len(parts))
    out['column_std'] = np.sqrt(sum((wk * p['column_std']) ** 2 for wk, p in zip(w, parts)))
    return out


def _dc_columns(pb: dict, bins, *, label: str, record: dict):
    """:class:`~msrnoise.tfm.operator.DelayedColumns` of per-birth arrays on
    the source mesh."""
    from .operator import DelayedColumns
    return DelayedColumns.from_per_birth(pb['nu'], pb['delayed'], pb['prompt_mom'],
                                         pb['delayed_mom'], pb['nu_mom'], bins, label=label,
                                         record=record)


def _dc_aggregate(cols, nm, n_coarse, weights, bins, *, label: str, record: dict):
    """The columns and moments of source-mesh :class:`DelayedColumns`
    aggregated onto a coarser mesh (text ``column_aggregation``)."""
    from .operator import DelayedColumns
    c = np.stack([aggregate_per_birth(cols.columns[i], nm, n_coarse, weights)
                  for i in range(cols.columns.shape[0])])
    mom = np.stack([aggregate_per_birth(cols.moments[i], nm, n_coarse, weights)
                    for i in range(cols.moments.shape[0])])
    tot = aggregate_per_birth(cols.total_moments, nm, n_coarse, weights)
    return DelayedColumns(c, mom, tot, bins, label=label, record=record)


def bind_delayed_columns(kernels: list, replicas: list, *, mesh: str, ids=None,
                         set_id=None) -> DelayedColumnBinding:
    """Bind a set of delayed-column kernels (one or more independent runs with
    one source per bin) to eigenvalue replicas with fuel salt on ``mesh``.

    Refused (TFMDataError) unless:

    * ``delayed_columns_inputs``: at least one kernel, each a validated kernel
      of this role (not refused by its own checks) holding ``mesh`` and the
      source mesh; the replicas validated eigenvalue exports with fuel salt
      (:meth:`readers.Rules.fuel_salt`; a solid-fuel export is refused) on
      ``mesh``; ids and labels unique; every array that is needed is there;
    * ``delayed_columns_mesh`` (a): every kernel's descriptor of ``mesh``
      (type, edges, origin, dims; :attr:`CylindricalMesh.sha256`) equals every
      replica's, and ``mesh`` is nested in the kernel's source mesh;
    * ``delayed_columns_build`` (b): every kernel and replica names the
      build that ran, and all name the same one (:meth:`readers.Rules.
      column_build`);
    * ``delayed_columns_opt_in`` (c): every kernel's run has the
      birth-inheritance opt-in (``secondary_birth_inheritance`` True and the
      state-point attribute on);
    * ``delayed_columns_families`` (d): the kernels' family count is the
      replicas';
    * ``delayed_columns_coverage`` (e): every bin with eigen delayed-born
      births (delayed production landing in it) in any replica has a column;
    * ``delayed_columns_data`` (f): deck, cross-section index and volume
      record sha256 equal the replicas';
    * ``delayed_columns_independence`` (g, two or more kernels): distinct
      seeds and state-point sha256; equal source tables (bins, materials,
      edges in table order; strengths too unless a kernel is a recorded
      merge), energy arrays, tally layouts (producer, fields, tallies.xml
      sha256) and budgets other than the seed.

    The pooled per-birth arrays (:data:`DC_PER_BIRTH`, :data:`DC_POOLED`)
    give ``columns`` on the source mesh; on another mesh (C1) the
    V_salt_eq-weighted aggregation (:data:`DC_AGGREGATION`). With two or
    more kernels ``member_columns`` holds each kernel's own columns (the
    kernel term). ids: the kernels' case ids (default their labels)."""
    kernels, replicas = list(kernels), list(replicas)
    ids = [k.label for k in kernels] if ids is None else list(ids)
    rules = readers.rules_of(kernels[0].producer) if kernels else readers.DEFAULT_RULES
    text = rules.text
    src_mesh = rules.source_mesh(kernels[0].manifest if kernels else {})
    rec = CheckRecord({'kind': DC_BINDING_KIND, 'set_id': set_id, 'kernel_ids': ids,
                       'kernels': [k.label for k in kernels],
                       'replicas': [r.label for r in replicas], 'mesh': mesh,
                       'source_mesh': src_mesh})
    notes = []
    if not kernels:
        notes.append('no kernel')
    if len(ids) != len(kernels) or len(set(ids)) != len(ids):
        notes.append(f'kernel ids not unique or not one per kernel: {ids}')
    bad_k = [kid for kid, k in zip(ids, kernels)
             if k.producer.role != 'delayed_columns' or k.checks.refused
             or mesh not in k.meshes or src_mesh not in k.meshes]
    if bad_k:
        notes.append(f'not validated {text["column_kernels"]} on meshes {mesh} and '
                     f'{src_mesh}: {bad_k}')
    solid = [r.label for r in replicas if not readers.rules_of(r.producer).fuel_salt(r)]
    if solid:
        notes.append(f'{text["column_replicas"]}; refused on {solid}')
    if not replicas or any(r.checks.refused or mesh not in r.meshes for r in replicas):
        notes.append(f'need validated replicas on mesh {mesh}')
    if not notes:
        notes += rules.missing_columns(ids, kernels, replicas, mesh)
    for what, labs in (('kernel', [k.label for k in kernels]),
                       ('replica', [r.label for r in replicas])):
        dup = sorted({lab for lab in labs if labs.count(lab) > 1})
        if dup:
            notes.append(f'{what} labels not unique {dup}: bind distinct artifacts')
    rec.add('delayed_columns_inputs', not notes,
            values={'n_kernels': len(kernels), 'kernels': [k.producer.label for k in kernels],
                    'replicas': [r.producer.label for r in replicas]},
            detail='; '.join(notes))
    rec.raise_if_refused('delayed-column set')
    # (a) the mesh
    want = {r.label: r.meshes[mesh].sha256 for r in replicas}
    got = {kid: k.meshes[mesh].sha256 for kid, k in zip(ids, kernels)}
    ref = next(iter(want.values()))
    nest = {kid: k.meshes[src_mesh].nesting_map(k.meshes[mesh]) is not None
            for kid, k in zip(ids, kernels)}
    mn = []
    if len(set(want.values())) != 1:
        mn.append(f'the replicas\' mesh {mesh} descriptors differ: {want}')
    bad = [kid for kid, v in got.items() if v != ref]
    if bad:
        mn.append(f'kernels whose mesh {mesh} descriptor (type, edges, origin, dims) differs '
                  f'from the exports\': {bad}')
    if not all(nest.values()):
        mn.append(f'mesh {mesh} is not nested in the kernels\' source mesh {src_mesh}: '
                  f'{[kid for kid, v in nest.items() if not v]}')
    rec.add('delayed_columns_mesh', not mn,
            values={'replicas': want, 'kernels': got, 'nested_in_source_mesh': nest},
            detail='; '.join(mn))
    # (b) the build, (c) the birth-type inheritance of the runs
    rules.column_build(rec, ids, kernels, replicas)
    rules.column_opt_in(rec, ids, kernels)
    # (d) families
    fam = {kid: k.n_families for kid, k in zip(ids, kernels)}
    rfam = {r.label: r.n_families for r in replicas}
    ok = len(set(fam.values()) | set(rfam.values())) == 1
    rec.add('delayed_columns_families', ok, values={'kernels': fam, 'replicas': rfam},
            detail='' if ok else 'the kernels\' delayed family count differs from the exports\'')
    # (f) model, cross sections, volumes
    rules.column_data(rec, ids, kernels, replicas)
    # (g) independence of the kernels
    if len(kernels) >= 2:
        gn = []
        for what, vals in (('seeds', {kid: k.seed for kid, k in zip(ids, kernels)}),
                           ('statepoint sha256',
                            {kid: k.statepoint_sha256 for kid, k in zip(ids, kernels)})):
            v = list(vals.values())
            if any(x is None for x in v) or len(set(v)) != len(v):
                gn.append(f'{what} not distinct (or unknown): {vals}')
        src_notes, src_values, tallies = rules.column_sources(ids, kernels)
        gn += src_notes
        lay = {kid: {'producer': list(k.producer.key), 'fields': _field_layout(k),
                     'tallies_xml_sha256': tallies[kid]} for kid, k in zip(ids, kernels)}
        if len({json.dumps(v, sort_keys=True) for v in lay.values()}) != 1 or \
                any(v['tallies_xml_sha256'] is None for v in lay.values()):
            gn.append('the tally layouts differ (producer, fields or tallies.xml sha256)')
        bud = {kid: {key: v for key, v in (k.provenance.get('budget') or {}).items()
                     if key != 'seed'} for kid, k in zip(ids, kernels)}
        if len({json.dumps(v, sort_keys=True) for v in bud.values()}) != 1:
            gn.append(f'the budgets differ other than the seed: {bud}')
        rec.add('delayed_columns_independence', not gn,
                values=dict(src_values, budget=bud,
                            tallies_xml_sha256={k: v['tallies_xml_sha256']
                                                for k, v in lay.items()}),
                detail='; '.join(gn))
    else:
        rec.skip('delayed_columns_independence', 'one kernel')
    rec.raise_if_refused('delayed-column set')
    # the per-birth arrays, pooled, on the source mesh
    parts = [_dc_kernel_per_birth(k, src_mesh) for k in kernels]
    masks = [p['mask'] for p in parts]
    if any(not np.array_equal(m, masks[0]) for m in masks):
        rec.add('delayed_columns_bins', False, detail='the kernels\' source bins differ')
        rec.raise_if_refused('delayed-column set')
    bins2 = np.flatnonzero(masks[0])
    hist = np.stack([p['histories'] for p in parts])
    equal_h = all(np.array_equal(h, hist[0]) for h in hist)
    weights = None
    if len(parts) > 1 and not equal_h:
        tot = hist.sum(axis=0)
        weights = np.divide(hist, tot, out=np.zeros_like(hist), where=tot > 0)
    pooled = _dc_pool(parts, weights) if len(parts) > 1 else dict(parts[0])
    k0 = kernels[0]
    srec = {'set_id': set_id, 'mesh': mesh, 'kernel_ids': ids,
            'npz_sha256': [(k.files.get('npz') or {}).get('sha256') for k in kernels],
            'equal_histories': bool(equal_h), 'per_birth': DC_PER_BIRTH, 'pooled': DC_POOLED}
    lab = f'{set_id or "delayed_columns"}:{mesh}'
    cols2 = _dc_columns(pooled, bins2, label=lab, record=srec)
    members2 = ([_dc_columns(p, bins2, label=f'{lab}:{kid}', record=dict(srec, kernel_id=kid))
                 for kid, p in zip(ids, parts)] if len(parts) > 1 else [])
    col_rel = np.divide(pooled['column_std'], pooled['column'],
                        out=np.full(pooled['column'].shape, -1.0), where=pooled['column'] > 0)
    if mesh == src_mesh:
        cols, members = cols2, members2
        hist_m = hist.sum(axis=0)
        rel_m = col_rel
    else:
        nm = k0.meshes[src_mesh].nesting_map(k0.meshes[mesh])
        nc = k0.meshes[mesh].n_bins
        v_eq = np.asarray(k0.load('salt_eq_volume', src_mesh, VALUE), dtype=float)
        if any(not np.array_equal(np.asarray(k.load('salt_eq_volume', src_mesh, VALUE)), v_eq)
               for k in kernels[1:]):
            rec.add('delayed_columns_volumes', False,
                    detail=f'the kernels\' {src_mesh} salt_eq_volume_cm3 differ')
            rec.raise_if_refused('delayed-column set')
        w = per_birth_weights(v_eq, masks[0], nm, nc)
        bins_m = np.unique(nm[bins2])
        arec = dict(srec, aggregation=text['column_aggregation'], source_mesh=src_mesh)
        cols = _dc_aggregate(cols2, nm, nc, w, bins_m, label=lab, record=arec)
        members = [_dc_aggregate(mc, nm, nc, w, bins_m, label=f'{lab}:{kid}',
                                 record=dict(arec, kernel_id=kid))
                   for kid, mc in zip(ids, members2)]
        hist_m = np.stack([np.asarray(k.load('born_histories', mesh, VALUE), dtype=float)
                           for k in kernels]).sum(axis=0)
        rel_m = None
        rec.info('delayed_columns_aggregation', {'source_mesh': src_mesh, 'mesh': mesh,
                                                 'n_source_bins': int(bins2.size),
                                                 'n_bins': int(bins_m.size)},
                 text['column_aggregation'])
    # (e) coverage of the eigen delayed-born births
    cov = {}
    for r in replicas:
        de = np.asarray(r.load('bt_delayed_nu_fission', mesh), dtype=float)
        births = np.any(de > 0, axis=(0, 2, 3))
        del de
        lack = np.flatnonzero(births & ~cols.mask)
        cov[r.label] = {'n_bins_with_eigen_delayed_births': int(births.sum()),
                        'without_column': lack.tolist()[:20], 'n_without_column': int(lack.size)}
    no = [lab_ for lab_, v in cov.items() if v['n_without_column']]
    rec.add('delayed_columns_coverage', not no, values=cov,
            detail='' if not no else f'bins with eigen delayed-born births and no column in '
                                     f'{no}')
    rec.subject.update(n_bins_with_column=int(cols.bins.size))
    rec.raise_if_refused('delayed-column set')
    return DelayedColumnBinding(kernels, ids, set_id, mesh, replicas, rec, cols, members, hist_m,
                                rel_m, src_mesh)


# ------------------------------------------------------------- linked builds

def load_gate_record(path, sha256: str, waiver: dict | None = None):
    """A record that links two OpenMC builds: refused here, with a waiver or without. An optional
    module may replace this function."""
    raise TFMDataError(f'{path}: this package reads no gate record; the exports of one set must '
                       'come from one OpenMC build')


def takes_cluster_path(path) -> bool:
    """The fixed-source kernel at ``path`` needs the build record of a cluster (none does
    without an optional module)."""
    return False


# ======================================================================== CLI

class Cli:
    """The parts of the check command that an optional module may extend."""
    description = 'Checks of OpenMC TFM exports'
    record_kind = 'tfm check record'

    def add_options(self, ap) -> None:
        """Further options of the command."""

    def scrubs(self, args, datasets=()) -> bool:
        """Account names and home directories are to be removed from what is written."""
        return False

    def scrub(self, text: str) -> str:
        return text

    def gate_items(self, args) -> list:
        """[(gate record path, sha256)] given on the command line."""
        return []

    def kernel_options(self, args) -> dict:
        """Keyword arguments of :func:`open_artifact` for the fixed-source kernel."""
        return {}

    def finish(self, args, result: dict) -> bool:
        """Add to the record; True refuses the inputs."""
        return False


CLI = Cli()


def _cli_print(text: str, scrub: bool) -> None:
    """A line of the check command on stderr."""
    print(CLI.scrub(text) if scrub else text, file=sys.stderr)


def _rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.writing')
    tmp.write_text(text)
    tmp.replace(path)


_SHA256_HEX = re.compile(r'[0-9a-fA-F]{64}')


def artifact_key(path) -> Path:
    """Identity of the artifact named by an export directory or its manifest
    file: the real path (symlinks, ``..`` and relative spellings resolved) of
    the artifact directory. A file names its directory, as in
    :func:`open_artifact`."""
    p = Path(os.path.realpath(path))
    return p.parent if p.is_file() else p


def _split_pinned(item: str, flag: str) -> tuple:
    """``PATH=SHA256`` -> (PATH, sha256 lower case); ValueError when malformed."""
    path, sep, sha = item.rpartition('=')
    if not sep or not path or not _SHA256_HEX.fullmatch(sha):
        raise ValueError(f'{flag} {item!r}: expected PATH=SHA256 (64 hex digits)')
    return path, sha.lower()


def _resolve_pins(items: list, targets: list) -> dict:
    """{artifact_key: npz sha256} of the ``--pin`` items. ValueError (a usage
    error, exit 2) on a malformed pin, two different pins of one artifact,
    or a pin that names none of ``targets`` (the artifacts and the
    fixed-source kernel): a pin that matches nothing would otherwise be
    silently dropped and the artifact opened unpinned."""
    keys = {artifact_key(t) for t in targets}
    pins: dict = {}
    for item in items:
        path, sha = _split_pinned(item, '--pin')
        key = artifact_key(path)
        if key not in keys:
            raise ValueError(f'--pin {item!r}: {key} is none of the artifacts '
                             f'{sorted(str(k) for k in keys)}')
        if pins.get(key, sha) != sha:
            raise ValueError(f'--pin {item!r}: {key} is pinned twice with different sha256')
        pins[key] = sha
    return pins


def main(argv=None) -> int:
    """``python -m msrnoise.tfm ARTIFACT... --output-dir DIR``:
    run every check, write ``check_record.json`` and ``manifest.json``
    (last) into a fresh directory. Exit 0 when nothing is refused, 2 on any
    refusal or invalid invocation (nothing is written on an invalid
    invocation: a malformed ``--pin``, a pin naming no
    artifact, or ``--compare-h5`` without h5py), and 2 on any other error
    after argument parsing, an unexpected exception included (stderr
    ``python -m msrnoise.tfm: error: <Type>: <message>``; no
    ``manifest.json`` is written)."""
    ap = argparse.ArgumentParser(prog='python -m msrnoise.tfm',
                                 description=CLI.description)
    ap.add_argument('artifacts', nargs='+', help='export directories or manifest files')
    ap.add_argument('--output-dir', required=True, help='fresh output directory')
    ap.add_argument('--compare-h5', action='store_true',
                    help='hash and compare the h5 copy (needs h5py, the [io] extra)')
    ap.add_argument('--pin', action='append', default=[], metavar='ARTIFACT=SHA256',
                    help='npz sha256 pin of an artifact (repeatable). ARTIFACT is its export '
                         'directory or manifest file, in any spelling that resolves to one '
                         'of the artifacts or the --fixed-source kernel; a pin that names '
                         'none of them is a usage error (exit 2)')
    ap.add_argument('--replica-set', action='store_true',
                    help='check the artifacts as one replica set')
    ap.add_argument('--fixed-source', metavar='KERNEL',
                    help='bind this fixed-source kernel to the artifacts, on the kernel\'s '
                         'mesh')
    CLI.add_options(ap)
    args = ap.parse_args(argv)
    try:
        return _check_cli(args, argv)
    except Exception as exc:              # noqa: BLE001 - the documented exits are 0 and 2
        _cli_print(f'python -m msrnoise.tfm: error: {type(exc).__name__}: {exc}',
                   CLI.scrubs(args))
        return 2


def _check_cli(args, argv) -> int:
    """The body of :func:`main` after argument parsing. Any exception it
    raises becomes exit 2 in :func:`main`, before ``manifest.json`` (written
    last) exists."""
    scrub = CLI.scrubs(args)
    out = Path(args.output_dir)
    names = ('check_record.json', 'manifest.json')
    if any((out / n).exists() for n in names):
        _cli_print(f'{out}: outputs exist (append-only)', scrub)
        return 2
    targets = list(args.artifacts) + ([args.fixed_source] if args.fixed_source else [])
    try:
        pins = _resolve_pins(args.pin, targets)
        gate_items = CLI.gate_items(args)
    except ValueError as exc:
        _cli_print(f'python -m msrnoise.tfm: error: {exc}', scrub)
        return 2
    if args.compare_h5:
        try:
            readers._h5py()
        except ImportError as exc:
            _cli_print(f'python -m msrnoise.tfm: error: --compare-h5: {exc}', scrub)
            return 2
    t0 = time.time()
    result = {'argv': list(sys.argv if argv is None else argv), 'artifacts': [],
              'replica_set': None, 'fixed_source_binding': None, 'gate_records': []}
    refused = False
    datasets = []
    for a in args.artifacts:
        try:
            ds = open_artifact(a, pin=pins.get(artifact_key(a)), compare_h5=args.compare_h5)
            datasets.append(ds)
            result['artifacts'].append(dict(ds.checks.to_dict(), dataset=ds.describe()))
        except TFMDataError as exc:
            refused = True
            result['artifacts'].append(exc.record.to_dict() if exc.record is not None
                                       else {'error': str(exc)})
    gates = []
    for g, sha in gate_items:
        try:
            gr = load_gate_record(g, sha)
            gates.append(gr)
            result['gate_records'].append(gr.record.to_dict())
        except TFMDataError as exc:
            refused = True
            result['gate_records'].append(exc.record.to_dict() if exc.record is not None
                                          else {'error': str(exc)})
    if args.replica_set and datasets:
        try:
            result['replica_set'] = check_replicas(datasets, gate_records=gates).to_dict()
        except TFMDataError as exc:
            refused = True
            result['replica_set'] = exc.record.to_dict() if exc.record is not None \
                else {'error': str(exc)}
    if args.fixed_source:
        try:
            kern = open_artifact(args.fixed_source, pin=pins.get(artifact_key(args.fixed_source)),
                                 **CLI.kernel_options(args))
            result['fixed_source_kernel'] = dict(kern.checks.to_dict(), dataset=kern.describe())
            b = bind_fixed_source(kern, datasets, gate_records=gates,
                                  mesh=readers.fixed_source_mesh(kern.producer, kern.manifest))
            result['fixed_source_binding'] = b.record.to_dict()
        except TFMDataError as exc:
            refused = True
            result['fixed_source_binding'] = exc.record.to_dict() if exc.record is not None \
                else {'error': str(exc)}
    refused = CLI.finish(args, result) or refused
    result['refused'] = refused
    result['peak_rss_bytes'] = _rss_bytes()
    result['wall_time_s'] = time.time() - t0
    result['threads'] = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                        'MKL_NUM_THREADS')}
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_jsonable(result), indent=1, sort_keys=False, allow_nan=False) + '\n'
    if scrub or CLI.scrubs(args, datasets):
        text = CLI.scrub(text)
        if not text.endswith('\n'):
            text += '\n'
    _write_atomic(out / 'check_record.json', text)
    man = {'kind': CLI.record_kind, 'refused': refused,
           'check_record_sha256': readers.sha256_file(out / 'check_record.json'),
           'generation_date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    _write_atomic(out / 'manifest.json', json.dumps(man, indent=1) + '\n')
    return 2 if refused else 0


try:                    # an optional module with further readers, not part of every distribution
    import msrnoise.tfm._private_producers          # noqa: F401
except ModuleNotFoundError as _exc:
    if _exc.name != 'msrnoise.tfm._private_producers':
        raise
