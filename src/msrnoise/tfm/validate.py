"""Refusal checks for TFM inputs (TFM-C P1): one artifact, replica sets,
build linkage through TFM-B gate records, and fixed-source kernel binding.

Every check is reported in a manifest-style :class:`CheckRecord`, passing or
not; a refused input raises :class:`~msrnoise.tfm.layout.TFMDataError`
(a ``ValueError``) carrying the record, which a CLI maps to exit code 2.

Single-artifact checks (:func:`open_artifact`, in record order):

``manifest_present``        manifest file exists and is a JSON object.
``producer_registered``     (phase, kind, artifact_schema_version) is registered
                            (TFM-A v1 and unknown triples are refused).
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
                            cross-check <= 1e-12; P3 born-type sums vs P2 <= 1e-9.
``layout``                  key set, dtype and shape of every array; npz mesh
                            descriptors equal the manifest meshes.
``values``                  finite; means >= -1e-12 x max|mean|; std >= 0;
                            per-field rules (positive, status codes, rel. errors).
                            A NaN in a key of ``readers.NAN_ALLOWED`` (MG
                            eigenvalue: ``k_combined_std``; MSRE delayed-columns merge:
                            ``nu_fission_global_std``) whose manifest record
                            is null is a warning with the registry's reason.
``npz_equals_h5``           every key equal in both files (when the h5 is read; NaN
                            equals NaN at the same position); a key missing from,
                            or unreadable in, the h5 fails here (never ``layout``)
                            and the npz scan continues.
``stationarity``            exported birth fractions equal rowsum(M0)/sum(M0)
                            (P3: the born-type fractions) to 1e-14, abs-max relative.
``derived_consistency``     other exported derived arrays equal their recomputation;
                            TFM-B family order: decay constants strictly increasing
                            and mesh-summed / global delayed production per family
                            constant to 1e-3 (FAMILY_RATIO_SPREAD_MAX).
``born_type_consistency``   P3: sums over born type equal the P2 arrays (<= 1e-9).
``transposition``           absorption per birth <= 1.5 and at most 1 % of the
                            judged columns with production per birth > 3; a born
                            column is judged when active and its ratio's relative
                            error (export std, quadrature) is < 0.2 (owner
                            2026-11-24); the excluded columns are recorded, and a
                            ratio with no judged column is refused.
``kernel_containment``      fixed-source kernel: sum_j A_j = M0 (1e-12, elementwise
                            relative; MG kernels: the coherent-roundoff limit
                            MG_SUM_ROUNDOFF_FACTOR n u when larger) and the moment
                            containment bounds (1e-10).
``kinetics_eligibility``    informational: time moments / born types present.

TFM-MSRE exports (cylindrical meshes; card TASK-20261012-04 P2) also run
``cylindrical_mesh`` and ``msre_identities`` (:data:`MSRE_CHECKS`), recorded
after the checks above, and their ``provenance_chain`` requires the named
build of the manifest's ``build_name`` (:data:`readers.TFM_MSRE_BUILDS`;
absent: ``p7b2``), the data of record and the birth-inheritance opt-in
(:func:`_check_msre_chain`). A replica set of MSRE exports must be of one
build (no gate-record link across builds; card P3a PA7).

TFM-MSRE P7 delayed-column kernels (card TASK-20261012-04 P7a, def. D10) run
``cylindrical_mesh`` and ``delayed_column_identities`` (:data:`DC_CHECKS`)
after CHECK_ORDER; their ``provenance_chain`` requires the named build, the
data of record, the opt-in, a fixed-source run with create_fission_neutrons
false, the source table of record (terms on the source-mesh bins, strengths
summing to 1) and source_rejection_fraction 1e-5 (:func:`_check_msre_dc_chain`);
``derived_consistency`` and ``transposition`` read the source shares instead
of birth fractions, and ``stationarity`` does not apply.

TFM-MSRE P10 time-binned kernels (card TASK-20261012-04, addendum 2026-11-11,
A4) are fixed-source kernels on one cylindrical mesh: the fixed-source checks
above (``kernel_containment`` included), and a ``provenance_chain`` that
requires the named build ``necluster`` (:data:`readers.TFM_MSRE_TK_BUILDS`; a
``p7b2`` kernel is refused), the data of record, the opt-in, a fixed-source run
with create_fission_neutrons false and a t = 0 file source
(:func:`_check_msre_tk_chain`). Bound to MSRE eigen exports
(:func:`bind_fixed_source`, :func:`bind_fixed_source_set`) the kernel's
``build_name`` must equal every replica's (``msre_named_build``; no build link).

Set-level checks: :func:`check_replicas` (independence, compatibility),
:func:`load_gate_record` (TFM-B gates_v2, the TFM-C build link and the
TFM-MSRE ``msre_gates_v1`` record), :func:`bind_fixed_source`,
:func:`require_kinetics`,
and (TFM-C P7b3) :func:`bind_fixed_source_set`: a fixed-source kernel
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
import sys
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import readers
from .dataset import TFMDataset
from .layout import VALUE, FieldSpec, TFMDataError, shape_of

# ------------------------------------------------------------------ thresholds
NEG_MEAN_RTOL = 1e-12          # means >= -1e-12 x max|mean|
STATIONARITY_RTOL = 1e-14      # exported vs recomputed birth fraction (abs-max relative)
DERIVED_RTOL = 1e-14           # other exported derived arrays
BORN_TYPE_SUM_RTOL = 1e-9      # P3 sums over born type vs the P2 arrays
BT_MOMENT_SUM_RTOL = 1e-12     # TASK-20261121-03: born-type moment sums vs the moment arrays,
                               # per moment order, over that order's abs max
READER_CROSS_ATOL = 1e-12      # openmc vs h5py statepoint readers (exporter-side record)
ABS_PER_BIRTH_MAX = 1.5        # transposition physics check (design probes)
PROD_PER_BIRTH_LIMIT = 3.0
PROD_PER_BIRTH_FRAC_MAX = 0.01
# Owner 2026-11-24 ('Check ignores noisy bins'; TASK-20261121-03 P3-Mf): the transposition
# check judges a born column only when the relative error of its per-birth ratio is below
# this limit (strict), from the export's own per-bin standard errors (_column_ratio). A
# transposed matrix shows in every well-resolved column. Original: every active column judged.
TRANSPOSITION_REL_ERR_MAX = 0.2
KERNEL_SUM_RTOL = 1e-12        # sum_j A_j = M0, elementwise relative
# TFM-C P6 multigroup (MG) fixed-source kernels only: OpenMC sums each tally
# bin per batch in double precision, and in one-group MG every analog
# collision scores the same increment (w nu Sigma_f / Sigma_t), so roundoff
# adds coherently: the relative error of a batch sum of n scores is bounded
# by n u (u = 2^-53), not ~sqrt(n) u. sum_j A_j and M0 are two such sums
# (the time bins split the same scores), so the MG limit is
# max(KERNEL_SUM_RTOL, MG_SUM_ROUNDOFF_FACTOR n u), n = particles per batch x
# Sigma_t/Sigma_a (the analog collisions per history of a medium without
# leakage; every collision scores the global bin). Measured on the 2026-10-03
# pilot (1e4 per batch, n = 3.3e5, limit 1.5e-10): 1.5e-12 .. 2.2e-12.
# TFM-B kernels keep KERNEL_SUM_RTOL (CE scores vary; 1.7e-14 measured).
MG_SUM_ROUNDOFF_FACTOR = 4.0
UNIT_ROUNDOFF = 2.0 ** -53
CONTAINMENT_RTOL = 1e-10       # moment bounds (tools/tfm_b.py containment rtol)
NO_KERNEL_SHARE_MAX = 1e-3     # production share without a fixed-source tally
# TFM-C P7b4 D5: the build-link record (load_build_link)
BUILD_LINK_KIND = 'tfm_c build link'
BUILD_LINK_PHASE = 'TFM-C P7b'
BUILD_LINK_BUILD_RECORD_SHA256 = '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3'
BUILD_LINK_CLEAN_BASE_SHA256 = 'd8c9a5398f3ef430636a2654b60f8d0be800e3ddb8e466470243fb4adc44b45e'
BUILD_LINK_VERDICT = 'P3/P5 stand'
BUILD_LINK_NEUTRALITY_KIND = 'tfm_c neutrality'
BUILD_LINK_CONVENTION_KIND = 'tfm_c convention measurement'
# Family order (derived_consistency). Per delayed family f, the ratio of the
# mesh-summed to the global delayed production, r_f = sum_(d,b)
# M0_delayed[d, b, f] / delayed_nu_fission_global[f]. The mesh and the
# global tally are separate estimates of the family-f delayed production
# that differ by a per-run common factor near 1 (measured 0.9995 .. 1.0002 on
# the real exports, above 1 on four of the five seeds: r_f is not a share of
# the global production). The rule relies only on that factor being the
# same for every family: spread = max_f r_f / min_f r_f - 1. Measured on the
# 10 real P2/P3 exports (mesh A, R1, P3 R1 rowmom and the P3 born-type arrays
# summed over type): 2.3e-6 .. 1.41e-5. The smallest spread any of the 719
# non-identity family permutations of the mesh axis produces on the same
# data is 9.8e-2 (a swap of two families of similar yield; reversal gives a
# factor ~4). 1e-3 sits ~70x above the largest real spread and ~100x below
# the smallest permutation.
FAMILY_RATIO_SPREAD_MAX = 1e-3
TYPEBLIND_NOTE = ('type-blind operator: its delayed fraction is -8.5 % against IFP (P2 G5); '
                  'pass allow_typeblind=True to use it anyway')
CHECK_ORDER = ('manifest_present', 'producer_registered', 'provenance_chain', 'integrity',
               'fixed_strings', 'exporter_self_checks', 'layout', 'values', 'npz_equals_h5',
               'stationarity', 'derived_consistency', 'born_type_consistency', 'transposition',
               'kernel_containment', 'kinetics_eligibility')
# TASK-20261012-04 P2: the checks of the cylindrical-mesh (TFM-MSRE) exports
# only, recorded after CHECK_ORDER (other producers' records carry none):
# ``cylindrical_mesh``  the npz bin volumes equal the manifest edges' geometric
#                       volumes (DERIVED_RTOL), the fueled-bin mask equals
#                       salt volume > TFM_MSRE_FUELED_TAU x bin volume, salt
#                       volume <= bin volume (1 + SALT_VOLUME_RTOL), and every
#                       pair of meshes is nested exactly (one's edges among the
#                       other's, card def. D2).
# ``msre_identities``   card P2 E3: (a) the born-type nu-fission summed over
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
#                       MSRE_TL_OUTSIDE_RTOL x max|array| (means; owner
#                       2026-10-15, after the pilot results: the original
#                       reading was exact 0 for these rows too).
MSRE_CHECKS = ('cylindrical_mesh', 'msre_identities')
MSRE_IDENTITY_RTOL = 1e-12        # card P2 E3 (a)-(c)
MSRE_TL_OUTSIDE_RTOL = 1e-12      # card P2 E3 (d): nu_fission_tl dest rows outside the fueled
#                                   bins, max|.| / max|array| (owner 2026-10-15, post-results)
SALT_VOLUME_RTOL = 1e-12          # salt volume <= bin volume x (1 + 1e-12)
GATES_MSRE_KIND = 'msre_gates_v1'
GATES_MSRE_PHASE = 'TFM-MSRE P3'
GATES_MSRE_REQUIRED = ('R2_neutrality', 'R3_beta', 'R4_lambda', 'R4_refinement')
# TASK-20261012-04 P3a (PA7, Q25 "gate"): a necluster gate record also needs XB1
# (the replica-mean k against P1 I5 on the P7b2 build, z <= 3) true
GATES_MSRE_REQUIRED_NECLUSTER = GATES_MSRE_REQUIRED + ('XB1_k_vs_I5',)
# TASK-20261012-04 P7a (D10): the checks of the delayed-column kernels only,
# recorded after CHECK_ORDER (other producers' records carry none):
# ``cylindrical_mesh``            as for the TFM-MSRE exports (above);
# ``delayed_column_identities``   P7 DC1: the born support (born bins with a
#                                 nonzero mean in any MeshBorn array) equals the
#                                 source bins exactly (the source table's C2
#                                 bins and their parents on another mesh) and
#                                 lies in the fueled bins; DC2: the nu-fission
#                                 summed over dest and born equals the global
#                                 nu-fission, each column total equals the sum
#                                 of its column (per born bin, relative), each
#                                 moment-0 element equals the plain tally's
#                                 (per element, relative), and every tallied
#                                 array of the finer mesh aggregated over the
#                                 coarser one's bins equals it (of max|coarse|),
#                                 all within DC_IDENTITY_RTOL; DC4 (addendum
#                                 3.5, Q32): M0, M1, M2 >= 0, M1 = M2 = 0 where
#                                 M0 = 0 and M1^2 <= M0 M2 (1 + DC4_CS_RTOL).
DC_CHECKS = ('cylindrical_mesh', 'delayed_column_identities')
DC_IDENTITY_RTOL = 1e-12          # card P7 DC2 (as E3 (a), (b)); addendum 3.4, 3.5
DC4_CS_RTOL = 1e-10               # card P7 addendum 3.5 DC4 (the P7c1 E2 tolerance kept)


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
        self.cylindrical = producer in readers.CYL_PRODUCERS
        if self.cylindrical:
            self.acc.update({name: _Acc() for name in MSRE_CHECKS})
        self.delayed_columns = producer in readers.DC_PRODUCERS
        if self.delayed_columns:
            self.acc.update({name: _Acc() for name in DC_CHECKS})
        self.files: dict = {}
        self.spec = None             # verified spec (FS mesh/deck source)
        self.run_info = None         # verified run record
        self.chain_verified = False
        self.meshes: dict = {}
        self.fields: list = []
        self.time_edges: dict = {}
        self.npz_keys: list = []
        self.n_families = readers.N_FAMILIES     # set from the producer/manifest in layout

    def npz(self, key):
        return readers.read_npz(self.files['npz']['path'], key)

    def field(self, name, mesh):
        for f in self.fields:
            if f.name == name and f.mesh == mesh:
                return f
        raise TFMDataError(f'field {name!r} on mesh {mesh} missing')

    def load(self, name, mesh, stat='mean'):
        return self.npz(self.field(name, mesh).key(stat))


# malformed manifests and damaged files surface as these; anything else is a bug
_DATA_ERRORS = (TFMDataError, ValueError, KeyError, TypeError, IndexError, OSError,
                EOFError, zipfile.BadZipFile, zlib.error)


def _guard(ctx: _Ctx, name: str, fn) -> None:
    """Run one computation; data errors fail check `name`."""
    try:
        fn(ctx)
    except _DATA_ERRORS as exc:
        ctx.acc[name].fail(f'{type(exc).__name__}: {exc}')


def open_artifact(path, *, pin=None, compare_h5: bool = False,
                  strict: bool = True, cluster_build_record=None) -> TFMDataset:
    """Validate one TFM artifact and return its canonical dataset.

    path: export directory (or its manifest file). pin: the case pin, the
    npz sha256 as a string, or a dict with any of 'npz', 'h5', 'manifest'.
    compare_h5: also hash the h5 copy and compare it key by key with the npz
    (needs h5py). strict: raise TFMDataError on any refusal (default);
    otherwise return the dataset with ``dataset.checks.refused`` set (only
    when the manifest and producer were readable). cluster_build_record
    (TASK-20261121-03 P4t): path of the redacted cluster build record, read
    only for a kernel that takes the cluster path (:func:`cluster_kernel`;
    criterion C6, :func:`_check_cluster_build_record`) and ignored otherwise
    (the CLI and run_tfm refuse one that no opened kernel uses).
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
    except TFMDataError as exc:
        rec.add('producer_registered', False, values={'key': list(readers.producer_key(manifest))},
                detail=str(exc))
        for name in CHECK_ORDER[2:]:
            rec.skip(name, 'producer not registered')
        raise TFMDataError(f'{path}: {exc}', rec) from None
    rec.add('producer_registered', True, values={'key': list(producer.key),
                                                 'label': producer.label})
    rec.subject['producer'] = producer.to_dict()
    ctx = _Ctx(mpath.parent, mpath, manifest, producer, pin, compare_h5)

    _guard(ctx, 'provenance_chain', _check_chain)
    if cluster_kernel(producer, manifest):        # TASK-20261121-03 P4t: criterion C6
        ctx.cluster_build_record = cluster_build_record
        _guard(ctx, 'provenance_chain', _check_cluster_build_record)
    _guard(ctx, 'integrity', _check_integrity)
    if 'npz' in ctx.files:
        _guard(ctx, 'layout', _setup_fields)
    if ctx.fields:
        _guard(ctx, 'fixed_strings', _check_fixed_strings)
    else:
        ctx.acc['fixed_strings'].skip_reason = 'field list unavailable'
    _guard(ctx, 'exporter_self_checks', _check_exporter)
    later = (('stationarity', _check_stationarity), ('derived_consistency', _check_derived),
             ('born_type_consistency', _check_born_types), ('transposition', _check_transposition),
             ('kernel_containment', _check_containment))
    if ctx.cylindrical:
        later += (('cylindrical_mesh', _check_cylindrical_mesh),
                  ('msre_identities', _check_msre_identities))
    if ctx.delayed_columns:
        later += (('cylindrical_mesh', _check_cylindrical_mesh),
                  ('delayed_column_identities', _check_dc_identities))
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

    extra = MSRE_CHECKS if ctx.cylindrical else DC_CHECKS if ctx.delayed_columns else ()
    for name in CHECK_ORDER[2:] + extra:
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
    prov = _provenance(ctx)
    ds = TFMDataset(root=ctx.root, manifest_path=mpath, manifest=manifest, manifest_sha256=msha,
                    producer=producer, meshes=ctx.meshes, fields=ctx.fields, files=ctx.files,
                    time_edges=ctx.time_edges, provenance=prov, record=rec,
                    n_families=ctx.n_families)
    rec.subject.update(seed=prov.get('seed'), statepoint_sha256=prov.get('statepoint_sha256'))
    if strict:
        rec.raise_if_refused(str(path))
    return ds


# -------------------------------------------------------------- provenance chain

def _process_account() -> tuple[str, str]:
    """This process's home directory and account name (necluster identity
    scrub). Empty strings when they cannot be read. Never recorded."""
    home = os.path.expanduser('~')
    if not isinstance(home, str) or not home.startswith('/'):
        home = os.environ.get('HOME') or ''
    user = os.environ.get('USER') or os.environ.get('LOGNAME') or ''
    if not user:
        try:
            import getpass
            user = getpass.getuser()
        except OSError:
            user = ''
    return home, user


def scrub_necluster_identity(text: str, *, home: str | None = None,
                             user: str | None = None) -> tuple[str, dict]:
    """Replace a necluster record's account home and account name with ``~``.

    The caller applies it only to necluster records (tnas and pre-P3a records
    are left alone). The home prefix is an absolute path other than ``/``,
    and only when the next character is not a letter or digit, so a longer
    directory that merely shares the prefix is kept. The account name is
    matched case-insensitively, only when no letter or digit touches it, and
    only when it is at least 3 characters (a repository slug included). ``~``
    holds no account-name token, so a second pass replaces nothing. ``home``
    and ``user`` default to this process. The counts are the replacements.
    """
    if not isinstance(text, str):
        raise TypeError(f'scrub_necluster_identity: text is {type(text).__name__}, not str')
    if home is None or user is None:
        found_home, found_user = _process_account()
        if home is None:
            home = found_home
        if user is None:
            user = found_user
    home = home.rstrip('/') if isinstance(home, str) else ''
    n_home = n_user = 0
    if home.startswith('/') and len(home) > 1:
        text, n_home = re.subn(re.escape(home) + r'(?![A-Za-z0-9])', '~', text)
    if isinstance(user, str) and len(user) >= 3:
        pat = re.compile(r'(?<![A-Za-z0-9])' + re.escape(user) + r'(?![A-Za-z0-9])',
                         re.IGNORECASE)
        text, n_user = pat.subn('~', text)
    return text, {'home_paths_replaced': n_home, 'user_names_replaced': n_user}


def _necluster_manifest(manifest) -> bool:
    """True when an export manifest names the run site or the build necluster
    (REV-dce6412-01: the rule of ``tools/tfm_msre.py``'s
    ``_necluster_export_dir``, so a manifest with ``run_site`` removed but
    ``build_name`` necluster counts too). Anything but a dict names none."""
    return isinstance(manifest, dict) and (manifest.get('run_site') == 'necluster'
                                           or manifest.get('build_name') == 'necluster')


def _necluster_subjects(datasets) -> bool:
    """True when an opened artifact's manifest names the necluster run site
    or build (:func:`_necluster_manifest`)."""
    return any(_necluster_manifest(getattr(ds, 'manifest', None)) for ds in datasets)


def _plain_json(path, find=None) -> dict | None:
    """The JSON object a CLI argument names (``find`` maps the argument to the
    file; default :func:`readers.find_manifest`), by a plain read apart from
    opening or verifying it; None when it cannot be read or is not a JSON
    object. Never raises."""
    try:
        obj = json.loads(Path((find or readers.find_manifest)(path)).read_text())
    except Exception:                     # noqa: BLE001 - unreadable: names no site
        return None
    return obj if isinstance(obj, dict) else None


def _gate_record_file(path) -> Path:
    p = Path(path)
    return p / 'manifest.json' if p.is_dir() else p


def _necluster_arguments(args) -> bool:
    """REV-7f893c4-01: True when an argument of the check CLI names a
    necluster subject, read apart from opening it, so that a refused one
    counts too: an artifact or the ``--fixed-source`` kernel whose manifest
    (the export directory's, or the file given) has ``run_site`` or
    ``build_name`` necluster (:func:`_necluster_manifest`), or a
    ``--gate-record`` whose manifest's ``build.name`` is necluster.
    A file that cannot be read names no site. Never raises."""
    try:
        paths = list(getattr(args, 'artifacts', None) or [])
        if getattr(args, 'fixed_source', None):
            paths.append(args.fixed_source)
        for a in paths:
            if _necluster_manifest(_plain_json(a)):
                return True
        for item in getattr(args, 'gate_record', None) or []:
            path = str(item).rpartition('=')[0] or str(item)
            m = _plain_json(path, find=_gate_record_file)
            build = m.get('build') if m is not None else None
            if isinstance(build, dict) and build.get('name') == 'necluster':
                return True
    except Exception:                     # noqa: BLE001 - detection never stops the CLI
        return False
    return False


def _cli_print(text: str, necluster: bool) -> None:
    """A check-CLI line on stderr; for a necluster subject with the account
    home and account name written as ``~`` (:func:`scrub_necluster_identity`)."""
    if necluster:
        text, _ident = scrub_necluster_identity(text)
    print(text, file=sys.stderr)


def _verify_file(acc: _Acc, what: str, path, sha) -> dict | None:
    """Verify a recorded {path, sha256}; returns the parsed JSON (or {} for a
    non-JSON file) when present and matching, None when missing (warning).
    The path is recorded as written; it is opened with ``~`` expanded, so a
    necluster record's scrubbed home path still resolves on the machine
    that wrote it; an absolute path is unchanged."""
    if not path or not sha:
        acc.values[what] = {'recorded': False}
        acc.notes.append(f'{what}: not recorded')
        acc.warn = True
        return None
    shown = Path(path)
    p = shown.expanduser()
    acc.values[what] = {'path': str(shown), 'sha256_recorded': sha}
    if not p.is_file():
        acc.values[what]['present'] = False
        acc.notes.append(f'{what}: {shown} missing (chain not verified)')
        acc.warn = True
        return None
    got = readers.sha256_file(p)
    acc.values[what].update(present=True, sha256=got)
    if not acc.test(got == sha, f'{what}: sha256 {got} differs from the recorded {sha}'):
        return None
    if p.suffix == '.json':
        try:
            return json.loads(p.read_text())
        except ValueError as exc:
            acc.fail(f'{what}: unreadable JSON ({exc})')
            return None
    return {}


def _unrecorded(acc: _Acc, what: str, note: str) -> None:
    """TASK-20261124-02 E2: a provenance field recorded on neither side of a comparison
    (``acc.values['unrecorded']`` lists it); a warning, so ``chain_verified`` is false."""
    acc.values.setdefault('unrecorded', []).append(what)
    acc.notes.append(note)
    acc.warn = True


def _check_chain(ctx: _Ctx) -> None:
    acc, m, prod = ctx.acc['provenance_chain'], ctx.manifest, ctx.producer
    acc.ran = True
    ri = m.get('run_info')
    if prod.role == 'fixed_source' or ri is not None:
        info = _verify_file(acc, 'run_info', _get(ri, 'path'), _get(ri, 'sha256'))
    else:
        acc.values['run_info'] = {'recorded': False}
        acc.notes.append('run_info: not recorded (binary asserted at export)')
        acc.warn = True
        info = None
    if info is not None:
        ctx.run_info = info
        acc.test(info.get('tool') == prod.run_tool,
                 f'run_info: tool {info.get("tool")!r} is not {prod.run_tool!r}')
        acc.test(info.get('returncode') == 0, f'run_info: returncode {info.get("returncode")}')
        sps = list((info.get('statepoints_sha256') or {}).values())
        acc.test(m.get('statepoint_sha256') in sps,
                 'run_info: does not list the manifest statepoint sha256')
        rb, mb = info.get('openmc_binary') or {}, m.get('openmc_run_binary') or {}
        acc.test(_get(rb, 'libopenmc', 'sha256') == _get(mb, 'libopenmc', 'sha256')
                 and rb.get('commit_hash_printed') == mb.get('commit_hash_printed'),
                 'run_info: binary (libopenmc sha256, printed commit) differs from the manifest')
        # TASK-20261124-02 E2 (OQ-3): a field that neither side records verifies nothing:
        # a warning (chain_verified false), not a refusal; one side only stays a failure
        # judged per field (owner 2026-11-24): either half of the build unrecorded on both
        # sides leaves the build unknown
        if _get(rb, 'libopenmc', 'sha256') is None and _get(mb, 'libopenmc', 'sha256') is None:
            _unrecorded(acc, 'libopenmc_sha256', 'run_info: libopenmc sha256 recorded by '
                        'neither the manifest nor the run_info (build unknown)')
        if rb.get('commit_hash_printed') is None and mb.get('commit_hash_printed') is None:
            _unrecorded(acc, 'commit_hash_printed', 'run_info: printed OpenMC commit recorded '
                        'by neither the manifest nor the run_info (build unknown)')
        if (_get(info, 'cross_sections', 'sha256') is None
                and _get(m, 'cross_sections', 'sha256') is None):
            _unrecorded(acc, 'cross_sections', 'run_info: cross-section sha256 recorded by '
                        'neither the manifest nor the run_info')
        elif 'cross_sections' in m:
            acc.test(_get(info, 'cross_sections', 'sha256') == _get(m, 'cross_sections', 'sha256'),
                     'run_info: cross-section sha256 differs from the manifest')
        if 'run_inputs_sha256' in m:
            acc.test(info.get('inputs_sha256') == m.get('run_inputs_sha256'),
                     'run_info: input sha256 differ from the manifest')
    # spec / mesh spec
    if prod.role == 'fixed_source':
        rpath = _get(ri, 'path')
        spath = str(Path(rpath).parent / prod.spec_name) if rpath else None
        spec = _verify_file(acc, 'spec', spath, m.get('spec_sha256'))
        if spec is not None:
            acc.test(spec.get('kind') == 'fixed source',
                     f'spec: kind {spec.get("kind")!r} is not a fixed-source run')
            acc.test(_get(spec, 'source_file', 'statepoint_sha256')
                     == _get(m, 'source_file', 'statepoint_sha256'),
                     'spec: source statepoint differs from the check record')
            ctx.spec = spec
            if spec.get('deck_sha256') is None and m.get('deck_sha256') is None:
                _unrecorded(acc, 'deck', 'spec: deck sha256 recorded by neither the spec nor '
                            'the manifest')
        if prod is readers.TFM_C_CE_FIXED_SOURCE_V2:
            _check_ce_v2(acc, m, spec, info)
        elif prod is readers.TFM_C_CE_FIXED_SOURCE:
            _check_ce_v1(acc, m)
        elif prod in readers.TK_PRODUCERS:
            _check_msre_tk_chain(acc, m, spec, info)
    elif prod is readers.TFM_A_V2:
        ms = _verify_file(acc, 'mesh_spec', _get(m, 'mesh_spec', 'path'),
                          _get(m, 'mesh_spec', 'sha256'))
        if ms is not None:
            mb = m.get('mesh_binning') or {}
            acc.test(_get(ms, 'mesh', 'dims') == mb.get('dims')
                     and _get(ms, 'mesh', 'lower_left') == mb.get('lower_left')
                     and _get(ms, 'mesh', 'upper_right') == mb.get('upper_right'),
                     'mesh_spec: mesh differs from mesh_binning')
    else:
        spec = _verify_file(acc, 'spec', _get(m, 'spec', 'path'), _get(m, 'spec', 'sha256'))
        if spec is not None:
            acc.test(spec.get('deck_sha256') == m.get('deck_sha256'),
                     'spec: deck sha256 differs from the manifest')
            if spec.get('deck_sha256') is None and m.get('deck_sha256') is None:
                _unrecorded(acc, 'deck', 'spec: deck sha256 recorded by neither the spec nor '
                            'the manifest')
            for k, mm in (m.get('meshes') or {}).items():
                sm = _get(spec, 'meshes', k) or {}
                acc.test(all(sm.get(f) == mm.get(f) for f in ('dims', 'lower_left',
                                                                'upper_right')),
                         f'spec: mesh {k} differs from the manifest')
        if prod in readers.CYL_PRODUCERS:
            # TASK-20261121-03 P1b: an export of tally set full-bt comes from a full-bt spec
            bt = m.get('tally_set') == readers.BT_MOMENT_TALLY_SET_MSRE
            _check_msre_chain(acc, m, spec, info,
                              **({'tally_set': readers.BT_MOMENT_TALLY_SET_MSRE,
                                  'spec_what': 'a TFM-MSRE P1b full-bt spec'} if bt else {}))
        elif prod in readers.DC_PRODUCERS:
            _check_msre_dc_chain(acc, m, spec, info)
    if 'pooled_from' in m:            # TASK-20261121-03 A1 item 6: a pooled export
        _check_pooled_from(acc, m)
    ctx.chain_verified = acc.ok and not acc.warn
    acc.values['chain_verified'] = ctx.chain_verified


def pooled_runs(manifest) -> list | None:
    """The runs of a pooled export (manifest ``pooled_from``, TASK-20261121-03 A1 item 6):
    ``[{'seed', 'export_sha256', 'statepoint_sha256'}, ...]``, or None for an export of one
    run (no ``pooled_from``). Raises TFMDataError when the list is malformed: empty, an entry
    without an integer seed or a 64-hex export or statepoint sha256, or a seed or statepoint
    given twice."""
    if not isinstance(manifest, dict) or 'pooled_from' not in manifest:
        return None
    runs = manifest['pooled_from']
    if not isinstance(runs, list) or not runs:
        raise TFMDataError('pooled_from: not a non-empty list of runs')
    out = []
    for i, r in enumerate(runs):
        if not isinstance(r, dict):
            raise TFMDataError(f'pooled_from[{i}]: not a mapping')
        seed = r.get('seed')
        if not (isinstance(seed, int) and not isinstance(seed, bool)):
            raise TFMDataError(f'pooled_from[{i}]: seed {seed!r} is not an integer')
        for k in POOLED_SHA_KEYS:
            v = r.get(k)
            if not (isinstance(v, str) and _SHA256_RE.match(v)):
                raise TFMDataError(f'pooled_from[{i}]: {k} {v!r} is not a 64-hex sha256')
        out.append({'seed': seed, **{k: r[k] for k in POOLED_SHA_KEYS}})
    for k in ('seed', 'statepoint_sha256', 'export_sha256'):
        vals = [r[k] for r in out]
        if len(set(vals)) != len(vals):
            raise TFMDataError(f'pooled_from: {k} repeated within one pooled export: {vals}')
    return out


POOLED_SHA_KEYS = ('export_sha256', 'statepoint_sha256')


def _check_pooled_from(acc: _Acc, m: dict) -> None:
    """The run list of a pooled export (provenance chain): well formed (:func:`pooled_runs`);
    recorded with the run count."""
    try:
        runs = pooled_runs(m)
    except TFMDataError as exc:
        acc.fail(str(exc))
        return
    acc.values['pooled_from'] = {'n_runs': len(runs), 'seeds': [r['seed'] for r in runs],
                                 'statepoint_sha256': [r['statepoint_sha256'] for r in runs],
                                 'export_sha256': [r['export_sha256'] for r in runs]}


_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_CE_V2_FIELDS = ('build_record', 'secondary_birth_inheritance')


def _check_ce_v1(acc: _Acc, m: dict) -> None:
    """TFM-C CE kernel version 1 (part of the provenance chain): the manifest
    carries none of the version-2 fields (:data:`_CE_V2_FIELDS`, key presence).
    A version-2 kernel relabelled ``artifact_schema_version: 1`` would
    otherwise take this path and skip :func:`_check_ce_v2` (REV-095664d-01);
    the version-1 exports of record (p7-r1) carry neither field."""
    found = [k for k in _CE_V2_FIELDS if k in m]
    if found:
        acc.values['version_2_fields'] = found
    acc.test(not found, f'version 1: the manifest carries the version-2 field(s) {found} '
             '(a version-2 kernel labelled artifact_schema_version 1?)')


def _check_ce_v2(acc: _Acc, m: dict, spec, info) -> None:
    """TFM-C CE kernel version 2 (TFM-C P7b4 D1; part of the provenance
    chain): the manifest carries ``build_record`` {path, sha256} (the file,
    when on disk, has that sha256) and ``secondary_birth_inheritance``, a
    bool equal to the statepoint attribute the exporter recorded
    (``statepoint_opt_in_attribute``, > 0 = on); with the run spec verified,
    the spec is a version-2 spec with the same flag and build record, and
    the run's binary (executable, libopenmc sha256, printed commit) is the
    spec's expected build. TASK-20261121-03 P4t: a manifest whose
    ``build_record`` is present and null takes the cluster path
    (:func:`_check_ce_v2_cluster`, C1-C5; C6 in
    :func:`_check_cluster_build_record`) instead of the build-record tests."""
    br = m.get('build_record')
    cluster = _cluster_path(m)
    ok_br = (isinstance(br, dict) and isinstance(br.get('path'), str) and bool(br['path'])
             and isinstance(br.get('sha256'), str) and bool(_SHA256_RE.match(br['sha256'])))
    acc.values['build_record'] = br if isinstance(br, dict) else None
    if cluster:
        _check_ce_v2_cluster(acc, m, spec, info)
    elif acc.test(ok_br, 'version 2: build_record {path, sha256} missing or malformed'):
        p = Path(br['path'])
        acc.values['build_record_present'] = p.is_file()
        if p.is_file():
            got = readers.sha256_file(p)
            acc.test(got == br['sha256'], f'build_record: {p} sha256 {got} differs from the '
                     f'recorded {br["sha256"]}')
    flag = m.get('secondary_birth_inheritance')
    acc.values['secondary_birth_inheritance'] = flag
    acc.test(isinstance(flag, bool),
             f'version 2: secondary_birth_inheritance {flag!r} is not a bool')
    attr = m.get('statepoint_opt_in_attribute')
    val = attr.get('value') if isinstance(attr, dict) else None
    ok_attr = (isinstance(val, int) and not isinstance(val, bool) and isinstance(flag, bool)
               and (val > 0) == flag)
    acc.values['statepoint_opt_in_attribute'] = attr
    acc.test(ok_attr, f'version 2: the recorded statepoint attribute {attr!r} is not the flag '
             f'{flag!r}')
    if spec is not None:
        acc.test(spec.get('artifact_schema_version') == 2, 'spec: not a version-2 spec')
        acc.test(spec.get('secondary_birth_inheritance') is flag and isinstance(flag, bool),
                 'spec: secondary_birth_inheritance differs from the manifest')
        acc.test(cluster or (ok_br and _get(spec, 'expected_build', 'build_record', 'sha256')
                             == br['sha256']),
                 'spec: the build record differs from the manifest')
        if info is not None:
            rb = info.get('openmc_binary') or {}
            got = (rb.get('sha256'), _get(rb, 'libopenmc', 'sha256'), rb.get('commit_hash_printed'))
            want = tuple(_get(spec, 'expected_build', k) for k in
                         ('executable_sha256', 'libopenmc_sha256', 'commit_hash_printed'))
            acc.test(got == want and all(want),
                     f"run_info: the binary {got} is not the spec's expected build {want}")


# ------------------------------------------- cluster kernels (TASK-20261121-03 P4t)

_BUILD_KEYS = ('executable_sha256', 'libopenmc_sha256', 'commit_hash_printed')


def _cluster_path(m) -> bool:
    """TASK-20261121-03 P4t: a CE version-2 manifest takes the cluster path exactly when its
    ``build_record`` key is present and JSON null; absent, ``{}``, ``""``, ``false`` and
    any dict take the build-record path (refused there unless well formed)."""
    return isinstance(m, dict) and 'build_record' in m and m['build_record'] is None


def cluster_kernel(producer, manifest) -> bool:
    """True when an opened kernel takes the cluster path: a TFM-C P7 CE fixed-source kernel
    version 2 whose manifest ``build_record`` is present and null (:func:`_cluster_path`)."""
    return producer is readers.TFM_C_CE_FIXED_SOURCE_V2 and _cluster_path(manifest)


def takes_cluster_path(path) -> bool:
    """:func:`cluster_kernel` of the artifact at ``path`` (export directory or manifest),
    read apart from opening it; False when the manifest or its producer cannot be read.
    Never raises."""
    try:
        _mpath, manifest = readers.read_manifest(Path(path))
        return cluster_kernel(readers.lookup_producer(manifest), manifest)
    except Exception:                     # noqa: BLE001 - unreadable: not a cluster kernel
        return False


def _build_values(d) -> dict:
    """The three build values (executable, libopenmc sha256, printed commit) of a build
    mapping (a spec's ``expected_build``, a build check's ``expected``, a build record)."""
    return {k: (d.get(k) if isinstance(d, dict) else None) for k in _BUILD_KEYS}


def _binary_values(b) -> dict:
    """The three build values of a recorded OpenMC binary (``openmc_run_binary``,
    run_info ``openmc_binary``)."""
    return {'executable_sha256': _get(b, 'sha256'),
            'libopenmc_sha256': _get(b, 'libopenmc', 'sha256'),
            'commit_hash_printed': _get(b, 'commit_hash_printed')}


def _cluster_json(acc: _Acc, what: str, crit: str, path, *, pinned: bool = False,
                  sha=None) -> dict | None:
    """Read one file of a cluster kernel's chain (``what``, criterion ``crit``): a missing
    path or file, a sha256 other than ``sha`` (``pinned``), unreadable JSON or a non-object
    is a refusal. Values under ``acc.values['cluster_path'][what]``."""
    vals = acc.values.setdefault('cluster_path', {})
    if not isinstance(path, (str, Path)) or not str(path):
        vals[what] = {'recorded': False}
        acc.fail(f'cluster kernel ({crit}): {what}: path not recorded')
        return None
    shown = Path(path)
    p = shown.expanduser()
    v = vals[what] = {'path': str(shown)}
    if pinned:
        v['sha256_expected'] = sha
    if not p.is_file():
        v['present'] = False
        acc.fail(f'cluster kernel ({crit}): {what}: {shown} missing (a refusal for a cluster '
                 'kernel)')
        return None
    got = readers.sha256_file(p)
    v.update(present=True, sha256=got)
    if pinned and not acc.test(isinstance(sha, str) and got == sha,
                               f'cluster kernel ({crit}): {what}: {shown} sha256 {got} differs '
                               f'from {sha}'):
        return None
    try:
        obj = json.loads(p.read_text())
    except ValueError as exc:
        acc.fail(f'cluster kernel ({crit}): {what}: unreadable JSON ({exc})')
        return None
    if not acc.test(isinstance(obj, dict), f'cluster kernel ({crit}): {what}: not a JSON object'):
        return None
    return obj


def _check_ce_v2_cluster(acc: _Acc, m: dict, spec, info) -> None:
    """TASK-20261121-03 P4t, criteria C1-C5 of a cluster kernel (``build_record`` present
    and null; part of the provenance chain, each failure a refusal with its own detail).
    C1: the manifest's run binary (executable, libopenmc sha256, printed commit) is
    :data:`readers.TFM_C_NECLUSTER_BUILD`, ``build_check.run.equal`` is true and
    ``build_check.expected_build`` is that build. C2: the run spec is verified (missing is a
    refusal here), its ``expected_build`` is that build with ``build_record`` present and
    null (version 2 and the opt-in flag: :func:`_check_ce_v2`). C3: run_info is verified and
    its binary is that build. C4: the site run record beside run_info.json
    (:data:`readers.TFM_C_FS_SITE_RUN_NAME`) is a necluster run of record whose build check
    is equal to that build, CPU class c01 passed, ``spec_sha256`` the manifest's, and whose
    ``files_sha256`` lists run_info.json and the spec with the manifest's sha256 and a
    statepoint with ``statepoint_sha256``. C5: its env record is present with the recorded
    sha256 and ``python_env.cpu_class.class`` c01. C6: :func:`_check_cluster_build_record`."""
    want = dict(readers.TFM_C_NECLUSTER_BUILD)
    c01 = readers.TFM_C_NECLUSTER_CPU_CLASS
    acc.values.setdefault('cluster_path', {})['build'] = want
    # C1
    got = _binary_values(m.get('openmc_run_binary'))
    acc.test(got == want, f'cluster kernel (C1): the run binary {got} is not the necluster '
             f'build {want}')
    bc = m.get('build_check')
    acc.test(_get(bc, 'run', 'equal') is True,
             'cluster kernel (C1): build_check.run.equal is not true')
    acc.test(_build_values(_get(bc, 'expected_build')) == want,
             'cluster kernel (C1): build_check.expected_build is not the necluster build')
    # C2 (version 2 and secondary_birth_inheritance: _check_ce_v2)
    if acc.test(spec is not None, 'cluster kernel (C2): the run spec is not verified (missing '
                'or differing; a refusal for a cluster kernel)'):
        eb = spec.get('expected_build')
        acc.test(_build_values(eb) == want,
                 'cluster kernel (C2): spec expected_build is not the necluster build')
        acc.test(isinstance(eb, dict) and 'build_record' in eb and eb['build_record'] is None,
                 'cluster kernel (C2): spec expected_build.build_record is not null')
    # C3
    if acc.test(info is not None, 'cluster kernel (C3): run_info is not verified (missing or '
                'differing; a refusal for a cluster kernel)'):
        acc.test(_binary_values(info.get('openmc_binary')) == want,
                 'cluster kernel (C3): the run_info binary is not the necluster build')
    # C4
    rpath = _get(m, 'run_info', 'path')
    spath = (str(Path(rpath).parent / readers.TFM_C_FS_SITE_RUN_NAME)
             if isinstance(rpath, str) and rpath else None)
    site = _cluster_json(acc, 'site_run', 'C4', spath)
    if site is None:
        acc.fail('cluster kernel (C5): env record not checked (no site run record)')
        return
    acc.test(site.get('kind') == readers.TFM_C_FS_SITE_RUN_KIND,
             f'cluster kernel (C4): site run kind {site.get("kind")!r} is not '
             f'{readers.TFM_C_FS_SITE_RUN_KIND!r}')
    acc.test(site.get('site') == readers.TFM_C_NECLUSTER_SITE,
             f'cluster kernel (C4): site run site {site.get("site")!r} is not '
             f'{readers.TFM_C_NECLUSTER_SITE!r}')
    acc.test(site.get('of_record') is True,
             f'cluster kernel (C4): site run of_record {site.get("of_record")!r} is not true')
    sbc = site.get('build_check')
    acc.test(_get(sbc, 'equal') is True and _build_values(_get(sbc, 'expected')) == want,
             'cluster kernel (C4): site run build_check is not equal to the necluster build')
    cc = site.get('cpu_class')
    acc.test(_get(cc, 'class') == c01 and _get(cc, 'pass') is True,
             f'cluster kernel (C4): site run cpu_class {_get(cc, "class")!r} (pass '
             f'{_get(cc, "pass")!r}) is not {c01!r} passed')
    msha = m.get('spec_sha256')
    acc.test(isinstance(msha, str) and site.get('spec_sha256') == msha,
             'cluster kernel (C4): site run spec_sha256 differs from the manifest')
    files = site.get('files_sha256')
    files = files if isinstance(files, dict) else {}
    ri_sha = _get(m, 'run_info', 'sha256')
    acc.test(isinstance(ri_sha, str) and files.get('run_info.json') == ri_sha,
             'cluster kernel (C4): site run files_sha256 run_info.json differs from the manifest')
    spec_name = readers.TFM_C_CE_FIXED_SOURCE_V2.spec_name
    acc.test(isinstance(msha, str) and files.get(spec_name) == msha,
             f'cluster kernel (C4): site run files_sha256 {spec_name} differs from the manifest')
    sp_sha = m.get('statepoint_sha256')
    acc.test(isinstance(sp_sha, str) and any(
        isinstance(k, str) and k.startswith('statepoint.') and k.endswith('.h5') and v == sp_sha
        for k, v in files.items()),
        'cluster kernel (C4): site run files_sha256 lists no statepoint with the manifest '
        'statepoint_sha256')
    # C5
    er = site.get('env_record')
    env = _cluster_json(acc, 'env_record', 'C5', _get(er, 'path'), pinned=True,
                        sha=_get(er, 'sha256'))
    if env is not None:
        cls = _get(env, 'python_env', 'cpu_class', 'class')
        acc.test(cls == c01, f'cluster kernel (C5): env record python_env.cpu_class.class '
                 f'{cls!r} is not {c01!r}')


def _check_cluster_build_record(ctx: _Ctx) -> None:
    """TASK-20261121-03 P4t, criterion C6 of a cluster kernel (part of the provenance chain;
    owner OQ-52 2026-11-24: required): the caller supplies the redacted cluster build record
    (``open_artifact(..., cluster_build_record=)``); refused when absent (the detail names
    the option), when its sha256 is not :data:`readers.TFM_C_NECLUSTER_BUILD_RECORD_SHA256`
    or when its top-level ``executable_sha256``, ``libopenmc_sha256`` and
    ``commit_hash_printed`` are not :data:`readers.TFM_C_NECLUSTER_BUILD`. Recomputes
    ``chain_verified``."""
    acc = ctx.acc['provenance_chain']
    acc.ran = True
    ctx.chain_verified = False
    path = ctx.cluster_build_record
    if path is None:
        acc.values.setdefault('cluster_path', {})['cluster_build_record'] = {'supplied': False}
        acc.fail('cluster kernel (C6): the cluster build record is not supplied '
                 '(python -m msrnoise.tfm --cluster-build-record FILE; open_artifact(..., '
                 'cluster_build_record=FILE); run_tfm source.cluster_build_record)')
    else:
        rec = _cluster_json(acc, 'cluster_build_record', 'C6', path, pinned=True,
                            sha=readers.TFM_C_NECLUSTER_BUILD_RECORD_SHA256)
        if rec is not None:
            got, want = _build_values(rec), dict(readers.TFM_C_NECLUSTER_BUILD)
            acc.test(got == want, f'cluster kernel (C6): the cluster build record values {got} '
                     f'are not the necluster build {want}')
    ctx.chain_verified = acc.ok and not acc.warn
    acc.values['chain_verified'] = ctx.chain_verified


_CYL_MESH_FIELDS = ('type', 'r_edges', 'phi_edges', 'z_edges', 'origin', 'flat_index')


def _msre_named_build(name) -> tuple[dict, str | None]:
    """(three build values, build-record sha256 or None) of a named MSRE
    build: ``p7b2`` reads :data:`readers.TFM_MSRE_BUILD` and
    :data:`readers.TFM_MSRE_BUILD_RECORD_SHA256` (the P2 constants, its
    entry of :data:`readers.TFM_MSRE_BUILDS`), another name its entry; an
    unknown name gives values that match no build."""
    if name == readers.TFM_MSRE_DEFAULT_BUILD:
        return dict(readers.TFM_MSRE_BUILD), readers.TFM_MSRE_BUILD_RECORD_SHA256
    entry = readers.TFM_MSRE_BUILDS.get(name) if isinstance(name, str) else None
    if not entry:
        return {k: None for k in ('executable_sha256', 'libopenmc_sha256',
                                  'commit_hash_printed')}, None
    return dict(entry['build']), entry['build_record_sha256']


def _msre_build_name(name, acc: _Acc | None = None, what: str = 'build_name'):
    """The selected MSRE build name: ``name`` (absent: the default ``p7b2``)
    when it is a key of :data:`readers.TFM_MSRE_BUILDS`, else None (and a
    failed test on ``acc``)."""
    sel = readers.TFM_MSRE_DEFAULT_BUILD if name is None else name
    ok = isinstance(sel, str) and sel in readers.TFM_MSRE_BUILDS
    if acc is not None:
        acc.test(ok, f'{what} {name!r} is not a named build {sorted(readers.TFM_MSRE_BUILDS)}')
    return sel if ok else None


def _check_msre_chain(acc: _Acc, m: dict, spec, info, *, spec_kind: str = 'msre eigen run spec',
                      spec_phase: str = 'TFM-MSRE P2', tally_set: str | None = 'full',
                      spec_what: str = 'a TFM-MSRE P2 full-tally spec',
                      run_kind: str = 'msre eigen run record',
                      run_what: str = 'eigen run record') -> None:
    """TFM-MSRE P2/P3a (part of the provenance chain; card TASK-20261012-04
    D1 as amended 2026-10-18): the named build, the data of record and the
    birth-inheritance opt-in. The build is selected by the manifest's
    ``build_name`` (absent: ``p7b2``, which covers the P2 exports; another
    name is refused) from :data:`readers.TFM_MSRE_BUILDS`. Refused unless
    the manifest's run binary (executable and libopenmc sha256, printed
    commit) is that build; for ``p7b2`` the build record is the P7b2 build
    of record (:data:`readers.TFM_MSRE_BUILD_RECORD_SHA256`; the file, when
    on disk, has that sha256 and names the build), for ``necluster`` the
    manifest's ``build_record`` is present and null; the cross sections are
    :data:`readers.TFM_MSRE_XS_SHA256`, ``secondary_birth_inheritance`` is
    True and the recorded statepoint attribute is on (> 0); with the run
    spec verified: the spec is a TFM-MSRE P2 full-tally spec of the same
    build name (absent: ``p7b2``) whose cylindrical mesh descriptors are the
    manifest's and whose expected build is the selected build; with the run
    record verified: its binary is that build; the eigen run record
    (``run_record`` {path, sha256}; missing: a warning) passed its pre-run
    check on the selected build (``prerun_check.build_of_record``: equal,
    and its ``name`` and ``expected``, where recorded, the selected build's)
    and its preflight. The keyword arguments name the spec and run-record
    kinds (defaults: the P2 eigen run; the P7 delayed-column kernel passes
    its own through :func:`_check_msre_dc_chain`)."""
    name = _msre_build_name(m.get('build_name'), acc)
    if 'build_name' in m:
        acc.values['build_name'] = m.get('build_name')
    want, want_br = _msre_named_build(name)
    br = m.get('build_record')
    if name == 'necluster':
        acc.values['build_record'] = br if isinstance(br, dict) else None
        acc.test('build_record' in m and br is None,
                 f'build_record {br!r}: the necluster build has no build record (null)')
    elif name is not None:
        ok_br = (isinstance(br, dict) and isinstance(br.get('path'), str) and bool(br['path'])
                 and br.get('sha256') == want_br)
        acc.values['build_record'] = br if isinstance(br, dict) else None
        if acc.test(ok_br, f'build_record {br!r} is not the build of record {want_br}'):
            p = Path(br['path'])
            acc.values['build_record_present'] = p.is_file()
            if p.is_file():
                got = readers.sha256_file(p)
                if acc.test(got == br['sha256'], f'build_record: {p} sha256 {got} differs from '
                            f'the recorded {br["sha256"]}'):
                    try:
                        bj = json.loads(p.read_text())
                        s = bj.get('sha256') if isinstance(bj.get('sha256'), dict) else {}
                        named = (s.get('prefix_bin'), s.get('prefix_lib'), bj.get('branch_head'))
                    except (OSError, ValueError, AttributeError) as exc:
                        named = (f'unreadable: {exc}',)
                    acc.test(named == tuple(want[k] for k in ('executable_sha256',
                                                              'libopenmc_sha256',
                                                              'commit_hash_printed')),
                             f'build_record names the build {named}, not {want}')
    rb = m.get('openmc_run_binary') or {}
    got = {'executable_sha256': rb.get('sha256'),
           'libopenmc_sha256': _get(rb, 'libopenmc', 'sha256'),
           'commit_hash_printed': rb.get('commit_hash_printed')}
    acc.values['build'] = got
    acc.test(got == want, f'the run binary {got} is not the build {name!r} {want}')
    xs = _get(m, 'cross_sections', 'sha256')
    acc.values['cross_sections_sha256'] = xs
    acc.test(xs == readers.TFM_MSRE_XS_SHA256, f'cross sections {xs} are not the library of '
             f'record {readers.TFM_MSRE_XS_SHA256}')
    flag = m.get('secondary_birth_inheritance')
    attr = m.get('statepoint_opt_in_attribute')
    val = attr.get('value') if isinstance(attr, dict) else None
    acc.values['secondary_birth_inheritance'] = flag
    acc.values['statepoint_opt_in_attribute'] = attr
    acc.test(flag is True, f'secondary_birth_inheritance {flag!r} is not True (the opt-in of '
             'record)')
    acc.test(isinstance(val, int) and not isinstance(val, bool) and val > 0,
             f'the statepoint attribute secondary_birth_inheritance {attr!r} is missing or off')
    if spec is not None:
        acc.test(spec.get('kind') == spec_kind and spec.get('phase') == spec_phase
                 and (tally_set is None or spec.get('tally_set') == tally_set),
                 f'spec: kind {spec.get("kind")!r}, phase {spec.get("phase")!r}, tally set '
                 f'{spec.get("tally_set")!r} is not {spec_what}')
        sname = spec.get('build_name', readers.TFM_MSRE_DEFAULT_BUILD)
        acc.test(sname == name, f'spec: build_name {sname!r} differs from the manifest\'s '
                 f'{name!r}')
        for k, mm in (m.get('meshes') or {}).items():
            sm = _get(spec, 'meshes', k) or {}
            acc.test(all(sm.get(f) == mm.get(f) for f in _CYL_MESH_FIELDS),
                     f'spec: cylindrical mesh {k} differs from the manifest')
        exp = {k: _get(spec, 'expected_build', k) for k in want}
        acc.test(exp == want, f'spec: the expected build {exp} is not the build {name!r}')
    if info is not None:
        ib = info.get('openmc_binary') or {}
        igot = {'executable_sha256': ib.get('sha256'),
                'libopenmc_sha256': _get(ib, 'libopenmc', 'sha256'),
                'commit_hash_printed': ib.get('commit_hash_printed')}
        acc.test(igot == want, f'run_info: the binary {igot} is not the build {name!r}')
    rr = _verify_file(acc, 'run_record', _get(m, 'run_record', 'path'),
                      _get(m, 'run_record', 'sha256'))
    if rr is not None:
        bor = _get(rr, 'prerun_check', 'build_of_record')
        bor = bor if isinstance(bor, dict) else {}
        acc.test(rr.get('kind') == run_kind
                 and _get(rr, 'prerun_check', 'pass') is True
                 and bor.get('equal') is True
                 and bor.get('name', readers.TFM_MSRE_DEFAULT_BUILD) == name
                 and ('expected' not in bor or bor.get('expected') == want)
                 and _get(rr, 'preflight', 'pass') is True and rr.get('error') is None,
                 f'run_record: not a passing {run_what} (pre-run check on the build '
                 f'{name!r}, preflight, no error)')


DC_SPEC_KIND, DC_RUN_KIND, DC_PHASE = ('msre delayed-column run spec',
                                       'msre delayed-column run record', 'TFM-MSRE P7')


def _dc_terms_problems(terms, meshes: dict) -> list:
    """Why a delayed-column source table is not of the D10 form (empty when
    it is): a non-empty list of term dicts, each on a bin of the source mesh
    with that bin's r and z edges as its edges (equal doubles), a material of
    :data:`readers.TFM_MSRE_DC_MATERIALS`, a positive finite strength, no
    (bin, material) twice; strengths summing to 1 within
    :data:`readers.TFM_MSRE_DC_STRENGTH_SUM_RTOL`."""
    key = readers.TFM_MSRE_DC_SOURCE_MESH
    mm = meshes.get(key) if isinstance(meshes, dict) else None
    if not isinstance(terms, list) or not terms:
        return ['source.terms is not a non-empty list']
    if not isinstance(mm, dict):
        return [f'the source mesh {key} has no descriptor']
    try:
        r, z = list(map(float, mm['r_edges'])), list(map(float, mm['z_edges']))
    except (KeyError, TypeError, ValueError) as exc:
        return [f'source mesh {key}: unreadable edges ({exc})']
    nr = len(r) - 1
    bad, seen, total = [], set(), 0.0
    for i, t in enumerate(terms):
        if not isinstance(t, dict):
            bad.append(f'term {i} is not an object')
            continue
        b, mat, s = t.get('bin'), t.get('material'), t.get('strength')
        if not (isinstance(b, int) and not isinstance(b, bool) and 0 <= b < nr * (len(z) - 1)):
            bad.append(f'term {i}: bin {b!r} not a bin of {key}')
            continue
        ir, iz = b % nr, b // nr
        if [t.get('r_lo'), t.get('r_hi'), t.get('z_lo'), t.get('z_hi')] != \
                [r[ir], r[ir + 1], z[iz], z[iz + 1]]:
            bad.append(f'term {i}: edges differ from bin {b} of {key}')
        if mat not in readers.TFM_MSRE_DC_MATERIALS or isinstance(mat, bool):
            bad.append(f'term {i}: material {mat!r} not one of {readers.TFM_MSRE_DC_MATERIALS}')
        if not (isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s)
                and s > 0):
            bad.append(f'term {i}: strength {s!r} is not positive and finite')
        else:
            total += float(s)
        if (b, mat) in seen:
            bad.append(f'term {i}: bin {b} material {mat} twice')
        seen.add((b, mat))
    if abs(total - 1.0) > readers.TFM_MSRE_DC_STRENGTH_SUM_RTOL:
        bad.append(f'strengths sum to {total!r}, not 1 within '
                   f'{readers.TFM_MSRE_DC_STRENGTH_SUM_RTOL:g}')
    return bad


def _check_msre_dc_chain(acc: _Acc, m: dict, spec, info) -> None:
    """TFM-MSRE P7 delayed-column kernel (part of the provenance chain; card
    TASK-20261012-04 P7 addendum 2026-10-22, 3.2): :func:`_check_msre_chain`
    with the P7 spec and run-record kinds (named build, data of record,
    opt-in, the spec's meshes and expected build, the run record), then: a
    fixed-source run with ``create_fission_neutrons`` False; the source
    table of record (:func:`_dc_terms_problems`) whose canonical sha256
    (:func:`readers.dc_source_table_sha256`) is the recorded one;
    ``source_rejection_fraction`` 1e-5 in the manifest and (with the spec
    verified) the spec's settings and source equal to the manifest's (table
    sha256, energy sha256, the bank record). A merged kernel (DC3, addendum
    3.4) also names its rerun's run_info, spec and run record (verified by
    sha256 when present; missing: a warning) with the seed + 10, the source
    bins equal to the merged bins and the same build."""
    _check_msre_chain(acc, m, spec, info, spec_kind=DC_SPEC_KIND, spec_phase=DC_PHASE,
                      tally_set=None, spec_what='a TFM-MSRE P7 delayed-column run spec',
                      run_kind=DC_RUN_KIND, run_what='delayed-column run record')
    st, src = m.get('settings'), m.get('source')
    st = st if isinstance(st, dict) else {}
    src = src if isinstance(src, dict) else {}
    acc.values['settings'] = {k: st.get(k) for k in ('run_mode', 'create_fission_neutrons',
                                                     'particles', 'batches', 'seed')}
    acc.test(st.get('run_mode') == 'fixed source' and st.get('create_fission_neutrons') is False,
             f'settings: run_mode {st.get("run_mode")!r}, create_fission_neutrons '
             f'{st.get("create_fission_neutrons")!r} (a fixed-source run with fission neutrons '
             'off is required)')
    srf = src.get('source_rejection_fraction')
    acc.values['source_rejection_fraction'] = srf
    acc.test(srf == readers.TFM_MSRE_DC_SOURCE_REJECTION_FRACTION and not isinstance(srf, bool),
             f'source_rejection_fraction {srf!r} is not '
             f'{readers.TFM_MSRE_DC_SOURCE_REJECTION_FRACTION} (Q31)')
    terms = src.get('terms')
    probs = _dc_terms_problems(terms, m.get('meshes'))
    acc.values['source_terms'] = {'n': len(terms) if isinstance(terms, list) else None,
                                  'problems': probs[:10]}
    acc.test(not probs, f'source table: {"; ".join(probs[:5])}')
    if not probs:
        sha = readers.dc_source_table_sha256(terms)
        acc.values['source_table_sha256'] = sha
        acc.test(sha == src.get('table_sha256'), f'source table sha256 {sha} differs from the '
                 f'recorded {src.get("table_sha256")!r}')
    if spec is not None:
        ss, sst = spec.get('source') or {}, spec.get('settings') or {}
        acc.test(all(sst.get(k) == st.get(k) for k in ('run_mode', 'create_fission_neutrons',
                                                         'particles', 'batches', 'seed')),
                 'spec: settings differ from the manifest')
        acc.test(all(ss.get(k) == src.get(k) for k in ('table_sha256', 'energy_sha256',
                                                        'source_rejection_fraction',
                                                        'n_terms', 'mesh')),
                 'spec: the source (table, energies, rejection fraction) differs from the '
                 'manifest')
        acc.test(_get(spec, 'banks', 'sha256') == _get(m, 'banks', 'sha256')
                 and _get(m, 'banks', 'sha256') is not None,
                 'spec: the bank record differs from the manifest')
    mg = m.get('merge')
    if mg is None:
        return
    if not acc.test(isinstance(mg, dict), 'merge: not an object'):
        return
    rerun = mg.get('rerun') if isinstance(mg.get('rerun'), dict) else {}
    rinfo = _verify_file(acc, 'merge_rerun_run_info', _get(rerun, 'run_info', 'path'),
                         _get(rerun, 'run_info', 'sha256'))
    rspec = _verify_file(acc, 'merge_rerun_spec', _get(rerun, 'spec', 'path'),
                         _get(rerun, 'spec', 'sha256'))
    rrec = _verify_file(acc, 'merge_rerun_run_record', _get(rerun, 'run_record', 'path'),
                        _get(rerun, 'run_record', 'sha256'))
    bins = mg.get('bins')
    acc.test(isinstance(bins, list) and bins and all(isinstance(b, int) for b in bins),
             f'merge: bins {bins!r} is not a non-empty list of bins')
    acc.test(rerun.get('seed') == st.get('seed', 0) + 10 if isinstance(st.get('seed'), int)
             else False, f'merge: the rerun seed {rerun.get("seed")!r} is not the seed + 10')
    acc.test(rerun.get('build_name') == m.get('build_name'),
             'merge: the rerun build differs from the kernel\'s')
    if rspec is not None:
        acc.test(rspec.get('kind') == DC_SPEC_KIND and _get(rspec, 'settings', 'seed')
                 == rerun.get('seed') and sorted({t['bin'] for t in
                                                  _get(rspec, 'source', 'terms') or []})
                 == sorted(bins or []), 'merge: the rerun spec is not the rerun of the merged '
                 'bins')
    if rinfo is not None:
        rb = rinfo.get('openmc_binary') or {}
        mb = m.get('openmc_run_binary') or {}
        acc.test(_get(rb, 'libopenmc', 'sha256') == _get(mb, 'libopenmc', 'sha256')
                 and rb.get('commit_hash_printed') == mb.get('commit_hash_printed')
                 and rinfo.get('returncode') == 0,
                 'merge: the rerun binary differs from the kernel\'s or the run failed')
    if rrec is not None:
        acc.test(rrec.get('kind') == DC_RUN_KIND and rrec.get('error') is None
                 and _get(rrec, 'prerun_check', 'pass') is True,
                 'merge: the rerun record is not a passing delayed-column run record')


TK_SPEC_KIND, TK_RUN_KIND, TK_PHASE = ('fixed source', 'msre time-kernel run record',
                                       'TFM-MSRE P10')


def _check_msre_tk_chain(acc: _Acc, m: dict, spec, info) -> None:
    """TFM-MSRE P10 time-binned kernel (part of the provenance chain; card
    TASK-20261012-04, addendum 2026-11-11, A4.2 and A4.4): the manifest's
    ``build_name`` is one of :data:`readers.TFM_MSRE_TK_BUILDS` (``necluster``;
    a kernel naming ``p7b2`` is refused), then :func:`_check_msre_chain` with
    the P10 spec (kind ``fixed source``, phase ``TFM-MSRE P10``) and run-record
    kinds (named build, data of record, opt-in, the spec's meshes and expected
    build, the run record), then: a fixed-source run with
    ``create_fission_neutrons`` False; a file source at t = 0 whose sha256 is
    recorded; and (with the spec verified) the spec's settings and source file
    equal to the manifest's."""
    name = m.get('build_name')
    acc.values['tk_build_name'] = name
    acc.test(isinstance(name, str) and name in readers.TFM_MSRE_TK_BUILDS,
             f'build_name {name!r} is not a build of the P10 kernels '
             f'{list(readers.TFM_MSRE_TK_BUILDS)} (card A4.2)')
    _check_msre_chain(acc, m, spec, info, spec_kind=TK_SPEC_KIND, spec_phase=TK_PHASE,
                      tally_set=None, spec_what='a TFM-MSRE P10 time-kernel run spec',
                      run_kind=TK_RUN_KIND, run_what='time-kernel run record')
    st = m.get('settings') if isinstance(m.get('settings'), dict) else {}
    sf = m.get('source_file') if isinstance(m.get('source_file'), dict) else {}
    acc.values['settings'] = {k: st.get(k) for k in ('run_mode', 'create_fission_neutrons',
                                                     'particles', 'batches', 'seed')}
    acc.test(st.get('run_mode') == 'fixed source' and st.get('create_fission_neutrons') is False,
             f'settings: run_mode {st.get("run_mode")!r}, create_fission_neutrons '
             f'{st.get("create_fission_neutrons")!r} (a fixed-source run with fission neutrons '
             'off is required)')
    acc.values['source_file'] = {k: sf.get(k) for k in ('sha256', 'n_sites', 'time')}
    acc.test(isinstance(sf.get('sha256'), str) and bool(_SHA256_RE.match(sf['sha256']))
             and sf.get('time') == 'all 0.0',
             f'source_file: sha256 {sf.get("sha256")!r}, time {sf.get("time")!r} (a t = 0 file '
             'source with its sha256 is required)')
    if spec is not None:
        sst = spec.get('settings') or {}
        acc.test(all(sst.get(k) == st.get(k) for k in ('run_mode', 'create_fission_neutrons',
                                                         'particles', 'batches', 'seed')),
                 'spec: settings differ from the manifest')
        acc.test(_get(spec, 'source_file', 'sha256') == sf.get('sha256'),
                 'spec: the source file differs from the manifest')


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
    if prod.role == 'fixed_source':
        expected = _get(m, 'kernel_export', 'sha256')
        acc.test(_get(m, 'kernel_export', 'file') == prod.npz_name,
                 f'kernel_export.file is not {prod.npz_name}')
    else:
        expected = _get(m, 'artifacts_sha256', prod.npz_name)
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


# --------------------------------------------------------- exporter self-checks

def _zero_diffs(acc: _Acc, what: str, d) -> None:
    if not acc.test(isinstance(d, dict) and d, f'{what}: missing'):
        return
    bad = {k: v for k, v in d.items() if not (isinstance(v, (int, float)) and v == 0)}
    acc.values[what] = {'n': len(d), 'max': max((abs(v) for v in d.values()
                                                  if isinstance(v, (int, float))), default=None)}
    acc.test(not bad, f'{what}: nonzero {bad}')


def _check_exporter(ctx: _Ctx) -> None:
    acc, m, prod = ctx.acc['exporter_self_checks'], ctx.manifest, ctx.producer
    acc.ran = True
    acc.limits = {'mapping_and_round_trip': 0.0, 'reader_cross_check': READER_CROSS_ATOL,
                  'born_type_sums_vs_P2': BORN_TYPE_SUM_RTOL}
    if prod.role == 'fixed_source':
        _zero_diffs(acc, 'round_trip', _get(m, 'kernel_export', 'round_trip'))
        acc.values['statepoint_mapping'] = 'enforced by the exporter (refuses on mismatch)'
        reader = m.get('reader_cross_check_max_abs_diff')
    else:
        mapping = _get(m, 'statepoint_mapping_check', 'max_abs_diff')
        _zero_diffs(acc, 'statepoint_mapping', mapping)
        rt = {k: v for k, v in (m.get('round_trip') or {}).items() if k != 'scope'}
        _zero_diffs(acc, 'round_trip', rt)
        if isinstance(mapping, dict) and ctx.fields:
            want = {k for f in ctx.fields if f.kind == 'tally' and f.name != 'k_combined'
                    for _, k in f.keys}
            missing = sorted(want - set(mapping))
            acc.values.setdefault('statepoint_mapping', {})['uncovered_tally_keys'] = missing
            acc.test(not missing, f'statepoint mapping check does not cover {missing}')
        reader = _get(m, 'statepoint_reader_cross_check', 'max_abs_diff')
    if prod is not readers.TFM_A_V2:
        if acc.test(isinstance(reader, dict), 'reader cross-check record missing'):
            worst = max((abs(v) for v in reader.values()), default=0.0)
            acc.values['reader_cross_check_max'] = worst
            acc.test(worst <= READER_CROSS_ATOL,
                     f'reader cross-check {worst} > {READER_CROSS_ATOL}')
    if prod.born_type:
        vals = {}
        for key, info in (m.get('born_type') or {}).items():
            checks = (info or {}).get('checks') or {}
            names = [f'sum_over_born_type_vs_P2_{k}_max_rel'
                     for k in ('nu', 'prompt', 'delayed')]
            if key == 'R1':
                names.append('r1_rowmom0_vs_r1_delayed_rowsum_max_rel')
            for n in names:
                v = checks.get(n)
                vals[f'{key}.{n}'] = v
                acc.test(isinstance(v, (int, float)) and v <= BORN_TYPE_SUM_RTOL,
                         f'born_type.{key}.checks.{n} = {v}')
        acc.values['born_type_checks'] = vals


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
    """Value rules of a key that ``readers.NAN_ALLOWED`` lets this producer
    carry as NaN. Returns False (the ordinary rules then apply and refuse
    the NaN) unless the array holds NaN, no +-inf, and equals the manifest
    record of the exported value (null for NaN, NaN position by position);
    otherwise the NaN is accepted as a 'values' warning carrying the reason
    and the remaining elements get the ordinary rules."""
    entry = readers.NAN_ALLOWED.get(ctx.producer.key, {}).get(key)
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
    exporter writes JSON null for a non-finite value (REV-33c6a26-01)."""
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
    # mesh descriptors stored in the npz equal the manifest meshes (TFM-B and
    # MG eigenvalue exports: per-mesh prefixed keys; TFM-A and the
    # fixed-source kernels: mesh_dims)
    for mk, mesh in ctx.meshes.items():
        p = readers.mesh_prefix(ctx.producer, mk)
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
    """Mesh key of a fixed-source kernel ('A' for TFM-B, ``mesh_key`` for MG)."""
    return readers.fixed_source_mesh(ctx.producer, ctx.manifest)


def _has(ctx: _Ctx, name: str, mesh) -> bool:
    return any(f.name == name and f.mesh == mesh for f in ctx.fields)


def _birth_fraction(m0) -> np.ndarray:
    row = np.asarray(m0, dtype=float).sum(axis=1)
    tot = row.sum()
    if not tot > 0:
        raise TFMDataError('total production is not positive')
    return row / tot


def _m0(ctx: _Ctx, mesh: str) -> np.ndarray:
    """Total n = 0 production matrix (dest, born) of a mesh."""
    if ctx.producer is readers.TFM_A_V2:
        return ctx.load('nu_fission', 'A')
    if ctx.producer.role == 'fixed_source':
        return ctx.load('nu_fission_mom', _fs_mesh(ctx))[0]
    if mesh == 'R2':
        return ctx.load('nu_fission', 'R2')
    return ctx.load('nu_fission_mom', mesh)[0]


def _born_reductions(ctx: _Ctx, mesh: str) -> tuple:
    """Reductions of the P3 born-type arrays of one mesh, computed with one
    born-type delayed array in memory: prompt-born production (clipped), the
    birth fractions s[i, d] (as tools/tfm_b_p3.production_by_type), and the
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
    pr = ctx.load('bt_prompt_nu_fission', mesh)
    npd = float(np.max(np.abs(nu - pr - de_f)) / np.max(np.abs(nu)))
    out = {'s': rows / tot, 'nu_t': nu.sum(axis=0), 'prompt_t': pr.sum(axis=0), 'de_t': de_t,
           'most_negative_prompt': most_negative, 'nu_minus_prompt_minus_delayed_max_rel': npd}
    del pr, de_f
    return out, nu


def _check_stationarity(ctx: _Ctx) -> None:
    acc = ctx.acc['stationarity']
    prod = ctx.producer
    if prod is readers.TFM_A_V2 or prod.role in ('fixed_source', 'delayed_columns'):
        acc.skip_reason = 'no exported birth fraction'
        return
    acc.ran = True
    acc.limits = {'rel_absmax': STATIONARITY_RTOL}
    for mesh in ctx.meshes:
        s_rec = _birth_fraction(_m0(ctx, mesh))
        s_exp = ctx.load('birth_fraction', mesh, VALUE)
        r = _rel_absmax(s_exp, s_rec)
        acc.values[f'{mesh}.birth_fraction_rel'] = r
        acc.values[f'{mesh}.n_active'] = int(np.count_nonzero(s_rec > 0))
        acc.test(r <= STATIONARITY_RTOL, f'{mesh}: birth fraction differs from rowsum(M0)/sum(M0) '
                 f'by {r:.3g}')


def _check_born_types(ctx: _Ctx) -> None:
    """P3: born-type birth fractions (stationarity), sums over born type
    against the P2 arrays (born_type_consistency) and the per-type transfer,
    column status and column relative error (derived_consistency).
    ``nu_minus_prompt_minus_delayed_max_rel`` (the identity bt_nu - bt_prompt -
    sum_family bt_delayed over max|bt_nu|) is a reading: recorded, never judged
    (TASK-20261124-02 E3, OQ-4)."""
    prod = ctx.producer
    bacc = ctx.acc['born_type_consistency']
    if not prod.born_type:
        bacc.skip_reason = 'producer has no born-type arrays'
        return
    sacc, dacc = ctx.acc['stationarity'], ctx.acc['derived_consistency']
    bacc.ran = sacc.ran = dacc.ran = True
    bacc.limits = {'rel_absmax': BORN_TYPE_SUM_RTOL}
    for mesh in (ctx.manifest.get('born_type') or {}):
        red, nu = _born_reductions(ctx, mesh)
        s_exp = ctx.load('bt_birth_fraction', mesh, VALUE)
        r = _rel_absmax(s_exp, red['s'])
        s = s_exp     # derived arrays below were built from the exported fractions
        sacc.values[f'{mesh}.bt_birth_fraction_rel'] = r
        sacc.test(r <= STATIONARITY_RTOL, f'{mesh}: bt_birth_fraction differs from the '
                  f'recomputed type-resolved stationarity fractions by {r:.3g}')
        # sums over born type vs the P2 arrays (same events, same estimator)
        refs = {'nu': ctx.load('nu_fission_mom', mesh)[0],
                'prompt': ctx.load('prompt_nu_fission_mom', mesh)[0],
                'delayed': (ctx.load('delayed_nu_fission_mom', mesh)[0]
                            if _has(ctx, 'delayed_nu_fission_mom', mesh)
                            else ctx.load('delayed_nu_fission', mesh))}
        got = {'nu': red['nu_t'], 'prompt': red['prompt_t'], 'delayed': red['de_t']}
        for k in refs:
            v = _rel_absmax(got[k], refs[k])
            bacc.values[f'{mesh}.sum_over_born_type_vs_P2_{k}_rel'] = v
            bacc.test(v <= BORN_TYPE_SUM_RTOL, f'{mesh}: sum over born type of {k} differs '
                      f'from the P2 array by {v:.3g}')
        if _has(ctx, 'delayed_nu_fission_rowmom', mesh):
            rm = ctx.load('delayed_nu_fission_rowmom', mesh)[0]
            v = _rel_absmax(refs['delayed'].sum(axis=1), rm)
            bacc.values[f'{mesh}.rowmom0_vs_delayed_rowsum_rel'] = v
            bacc.test(v <= BORN_TYPE_SUM_RTOL, f'{mesh}: rowmom n=0 differs from the delayed row '
                      f'sums by {v:.3g}')
        del refs, got
        _check_bt_moment_sums(ctx, bacc, mesh)
        # family order of the born-type delayed arrays (summed over type)
        if ctx.n_families >= 2:
            _family_ratio(dacc, f'{mesh}.bt_delayed_nu_fission', red['de_t'].sum(axis=(0, 1)),
                          ctx.load('delayed_nu_fission_global', None))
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


def _check_bt_moment_sums(ctx: _Ctx, bacc: _Acc, mesh: str) -> None:
    """TASK-20261121-03 (P1a/P1b tally sets): the born-type moment tallies summed over born
    type reproduce the type-blind moment arrays of the same events, per moment order m:
    ``max|sum_t bt_X[t, m] - X[m]| / max|X[m]| <= BT_MOMENT_SUM_RTOL``. Recorded (values and
    limit) only for exports that carry the arrays; nothing changes for the others."""
    present = [n for n in readers.BT_MOMENT_FIELDS if _has(ctx, n, mesh)]
    if not present:
        return
    bacc.limits['bt_moment_sum_rel_absmax'] = BT_MOMENT_SUM_RTOL
    for name in present:
        ref_name = readers.BT_MOMENT_FIELDS[name]
        if not _has(ctx, ref_name, mesh):
            bacc.fail(f'{mesh}: {name} without {ref_name} to check it against')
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
    """TASK-20261124-02 E1 (OQ-2): each born type's moment 0 of a born-type moment tally
    against the plain born-type array of the same quantity (``bt_nu_fission_mom[t, 0]``
    against ``bt_nu_fission[t]``, likewise prompt and delayed), per type t:
    ``max|bt_X_mom[t, 0] - bt_X[t]| / max|bt_X[t]| <= BORN_TYPE_SUM_RTOL``. The sums over
    born type cannot see a permutation of the born-type axis; this check can.
    ``bt_absorption_mom`` has no plain per-type array and is recorded as such."""
    bacc.limits['bt_moment_m0_per_type_rel_absmax'] = BORN_TYPE_SUM_RTOL
    for name in present:
        plain = name.removesuffix('_mom')
        if not _has(ctx, plain, mesh):
            bacc.fail(f'{mesh}: {name} without {plain} to check its moment 0 against')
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


def _check_derived(ctx: _Ctx) -> None:
    acc, prod = ctx.acc['derived_consistency'], ctx.producer
    acc.ran = True
    acc.limits = {'rel_absmax': DERIVED_RTOL}
    if prod is readers.TFM_A_V2:
        dims = tuple(int(x) for x in ctx.meshes['A'].dims)
        for stat in ('mean', 'std'):
            flat = ctx.load('inverse_velocity', 'A', stat)
            xyz = ctx.load('inverse_velocity_xyz', 'A', stat)
            acc.test(np.array_equal(xyz, flat.reshape(dims, order='F')),
                     f'inverse_velocity_{stat}_xyz is not the order-F view of the flat vector')
        gt = float(ctx.load('generation_time_unweighted', None, VALUE))
        ref = float(ctx.load('inverse_velocity', 'A').sum() / ctx.load('nu_fission', 'A').sum())
        r = abs(gt - ref) / abs(ref)
        acc.values['generation_time_rel'] = r
        acc.test(r <= DERIVED_RTOL, f'generation_time_unweighted_s differs by {r:.3g}')
        tm = _get(ctx.manifest, 'time_approximation', 'generation_time_unweighted_s')
        acc.test(tm == gt, 'manifest time_approximation differs from the npz value')
        acc.values['family_order'] = ('not checkable: TFM-A writes no family-resolved global '
                                      'or decay arrays (static products only)')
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
        if prod in readers.TK_PRODUCERS:
            _check_tk_edges(ctx, acc)
    elif prod.role == 'delayed_columns':
        _check_dc_derived(ctx, acc)
    else:
        lam = ctx.load('decay_constant', None, VALUE)
        glob = ctx.load('delayed_nu_fission_global', None)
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


def tk_time_edges(lo: int, hi: int, per_decade: int) -> np.ndarray:
    """[0, 10^lo, ..., 10^hi] with per_decade log-spaced points per decade (the
    edges of tools/tfm_b.py time_edges)."""
    return np.concatenate([[0.0], np.logspace(lo, hi, (hi - lo) * per_decade + 1)])


def _check_tk_edges(ctx: _Ctx, acc: _Acc) -> None:
    """TFM-MSRE P10 kernel: its time edges are the P2 edges of
    :data:`readers.TFM_MSRE_TK_TIME_EDGES` (same count; each edge within
    :data:`readers.TFM_MSRE_TK_EDGE_RTOL` relative, 0 exactly)."""
    for ax, (lo, hi, n) in readers.TFM_MSRE_TK_TIME_EDGES.items():
        e = ctx.time_edges.get(ax)
        want = tk_time_edges(lo, hi, n)
        ok = e is not None and e.shape == want.shape and e[0] == 0.0 and bool(
            np.all(np.abs(e[1:] - want[1:]) <= readers.TFM_MSRE_TK_EDGE_RTOL * want[1:]))
        acc.values.setdefault('tk_time_edges', {})[ax] = {
            'expected': f'time_edges({lo}, {hi}, {n})', 'n': None if e is None else int(e.size),
            'equal_within_rtol': ok}
        acc.test(ok, f'{ax} edges are not the P2 edges time_edges({lo}, {hi}, {n}) (card A4.4)')


def _family_ratio(acc: _Acc, what: str, mesh_sums, glob) -> None:
    """Family order of one family-resolved mesh array: r_f = mesh_sums[f] /
    glob[f] constant across families to FAMILY_RATIO_SPREAD_MAX (see the
    constant). A family axis permuted against the global arrays (in the mesh
    arrays only, or in the global ones only) spreads r_f by >= 9.8e-2 on
    the real data."""
    s = np.asarray(mesh_sums, dtype=float)
    g = np.asarray(glob, dtype=float)
    fam = acc.values.setdefault('family_order', {})
    if s.shape != g.shape or s.ndim != 1 or s.size < 2:
        acc.fail(f'family order {what}: {s.shape} family sums against global {g.shape}')
        return
    with np.errstate(divide='ignore', invalid='ignore'):
        r = s / g
    ok = bool(np.all(g > 0) and np.all(np.isfinite(r)) and np.all(r > 0))
    spread = float(r.max() / r.min() - 1.0) if ok else math.inf
    fam[what] = {'ratio_to_global': r, 'spread': spread}
    acc.test(spread <= FAMILY_RATIO_SPREAD_MAX,
             f'family order {what}: mesh-summed / global delayed production per family '
             f'spreads by {spread:.3g} > {FAMILY_RATIO_SPREAD_MAX} (family axis permuted?)')


def _check_family_order(ctx: _Ctx, lam, glob) -> None:
    """Family order of a TFM-B eigenvalue export (derived_consistency): the
    decay constants strictly increase with the family index (family 1 the
    longest-lived: the delayed-group order of the nuclear data, which the
    DelayedGroupFilter bins 1..6 follow), and every family-resolved mesh
    array is in the order of the global arrays (_family_ratio). Measured on
    the real exports: 0.0133 .. 2.855 /s, each step >= 2.45x. A family axis
    reversed everywhere keeps
    the ratios constant and fails the decay-constant order; one reversed in
    the mesh arrays only keeps the decay constants increasing and fails the
    ratios. The P3 born-type arrays are checked in _check_born_types."""
    acc = ctx.acc['derived_consistency']
    if ctx.n_families < 2:
        # one family (TFM-C MG): no family axis to permute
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
    for mk in ctx.meshes:     # manifest order (TFM-B: A, then R1's arrays)
        if _has(ctx, 'delayed_nu_fission_mom', mk):
            sums[f'{mk}.delayed_nu_fission_mom'] = \
                ctx.load('delayed_nu_fission_mom', mk)[0].sum(axis=(0, 1))
        if _has(ctx, 'delayed_nu_fission', mk):
            sums[f'{mk}.delayed_nu_fission'] = ctx.load('delayed_nu_fission', mk).sum(axis=(0, 1))
        if _has(ctx, 'delayed_nu_fission_rowmom', mk):
            sums[f'{mk}.delayed_nu_fission_rowmom'] = \
                ctx.load('delayed_nu_fission_rowmom', mk)[0].sum(axis=0)
    for what, s in sums.items():
        _family_ratio(acc, what, s, glob)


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


def _column_ratio(num, num_sigma, act, births, births_rel) -> dict:
    """One per-birth ratio of the transposition check over the born columns
    (owner 2026-11-24, TASK-20261121-03 P3-Mf).

    num: column sums N_j = sum_d X[d, j] (all columns); num_sigma: their
    standard errors sqrt(sum_d std_X[d, j]^2); act: active columns (births >
    0); births: s_j; births_rel: relative error of s_j (sigma_R_j / R_j, R_j
    the row sum of M0; 0 for an exact source share). Ratio r_j = N_j / s_j,
    relative error e_j = sqrt((sigma_N_j / N_j)^2 + births_rel_j^2); column j
    is judged iff active and e_j is finite and e_j < TRANSPOSITION_REL_ERR_MAX
    (N_j = 0 gives a non-finite e_j: excluded). Returns the judged ratios
    ('judged'), their column indices and the excluded columns' record."""
    num = np.asarray(num, dtype=float)
    idx = np.flatnonzero(act)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = num[idx] / births[idx]
        rel = np.sqrt((np.asarray(num_sigma, dtype=float)[idx] / np.abs(num[idx])) ** 2
                      + np.asarray(births_rel, dtype=float)[idx] ** 2)
    keep = np.isfinite(rel) & (rel < TRANSPOSITION_REL_ERR_MAX)
    drop = ~keep
    reason = [('relative error not finite (zero column sum)' if not math.isfinite(e) else
               f'relative error {e:.3g} >= {TRANSPOSITION_REL_ERR_MAX}') for e in rel[drop]]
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


def _m0_std(ctx: _Ctx, mesh: str) -> np.ndarray:
    """Standard errors of _m0 (the same tally's 'std')."""
    if ctx.producer is readers.TFM_A_V2:
        return ctx.load('nu_fission', 'A', 'std')
    if ctx.producer.role == 'fixed_source':
        return ctx.load('nu_fission_mom', _fs_mesh(ctx), 'std')[0]
    if mesh == 'R2':
        return ctx.load('nu_fission', 'R2', 'std')
    return ctx.load('nu_fission_mom', mesh, 'std')[0]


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
    acc, prod = ctx.acc['transposition'], ctx.producer
    acc.ran = True
    acc.limits = {'absorption_per_birth_max': ABS_PER_BIRTH_MAX,
                  'production_per_birth_limit': PROD_PER_BIRTH_LIMIT,
                  'frac_columns_above_limit_max': PROD_PER_BIRTH_FRAC_MAX,
                  'relative_error_max': TRANSPOSITION_REL_ERR_MAX,
                  'judged_column_rule': (
                      'active born column j whose per-birth ratio r_j = sum_d X[d, j] / s_j has '
                      'e_j = sqrt((sigma_N_j / N_j)^2 + (sigma_R_j / R_j)^2) < relative_error_max '
                      '(owner 2026-11-24); sigmas: the export std summed in quadrature; R_j = '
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
            ab = ctx.load('absorption', mesh)
            ar = _column_ratio(ab.sum(axis=0), _col_quad(ctx.load('absorption', mesh, 'std'), 0),
                               act, share, zero)
            del ab
            v = _transposition_values(pr, ar)
            acc.values[mesh] = v
            _judge_transposition(acc, mesh, v, 'source')
        acc.notes.append('delayed-column kernel: births are the source shares of the born bins')
        return
    for mesh in ctx.meshes:
        m0 = _m0(ctx, mesh)
        m0s = _m0_std(ctx, mesh)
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
            # born type first, then dest: the base's two-step order, so the column sums
            # are bitwise those of the pre-P3-Mf check (REV-8d998b8-02)
            abc = ctx.load('bt_absorption_mom', mesh)[:, 0].sum(axis=0).sum(axis=0)
            abcs = _col_quad(ctx.load('bt_absorption_mom', mesh, 'std')[:, 0], (0, 1))
            cr = _column_ratio(abc, abcs, act, s, births_rel)
        v = _transposition_values(pr, ar, cr)
        acc.values[mesh] = v
        _judge_transposition(acc, mesh, v, 'active')
    if prod.role == 'fixed_source':
        acc.notes.append('fixed-source run: production per birth only (no absorption tally), '
                         'births from its own rowsum(M0)/sum(M0)')


def containment(a, edges, m0, m1, m2) -> dict:
    """sum_j A_j = M0 and the bounds sum_j A_j t_lo,j <= M1 <= sum_j A_j t_hi,j
    (t^2 alike) for histories born at t = 0 (tools/tfm_b.py containment).
    Violations are relative to M_n (positive = violated)."""
    a = np.asarray(a, dtype=float)
    e = np.asarray(edges, dtype=float)
    lo, hi = e[:-1], e[1:]
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))
    s0 = a.sum(axis=-1)
    l1, h1 = (a * lo).sum(axis=-1), (a * hi).sum(axis=-1)
    l2, h2 = (a * lo ** 2).sum(axis=-1), (a * hi ** 2).sum(axis=-1)
    nz = m0 > 0
    sc = lambda x: np.where(nz, x, 1.0)  # noqa: E731
    v = {'sum_A_vs_M0_max_rel': float(np.max(np.abs(s0 - m0)[nz] / m0[nz])) if nz.any() else 0.0,
         'M1_below_lower_max_rel': float(np.max(np.where(nz, (l1 - m1) / sc(m1), -np.inf))),
         'M1_above_upper_max_rel': float(np.max(np.where(nz, (m1 - h1) / sc(m1), -np.inf))),
         'M2_below_lower_max_rel': float(np.max(np.where(nz, (l2 - m2) / sc(m2), -np.inf))),
         'M2_above_upper_max_rel': float(np.max(np.where(nz, (m2 - h2) / sc(m2), -np.inf))),
         'n_nonzero': int(np.count_nonzero(nz)),
         'zero_M0_with_nonzero_A': int(np.count_nonzero(~nz & (s0 != 0)))}
    v['worst_violation_rel'] = max(v['M1_below_lower_max_rel'], v['M1_above_upper_max_rel'],
                                   v['M2_below_lower_max_rel'], v['M2_above_upper_max_rel'])
    return v


def _check_containment(ctx: _Ctx) -> None:
    acc = ctx.acc['kernel_containment']
    if ctx.producer.role != 'fixed_source':
        acc.skip_reason = 'not a fixed-source kernel'
        return
    acc.ran = True
    tol = KERNEL_SUM_RTOL
    if ctx.producer is readers.TFM_C_MG_FIXED_SOURCE:
        bound = _mg_sum_roundoff(ctx)
        acc.values['mg_sum_roundoff'] = bound
        tol = max(KERNEL_SUM_RTOL, bound['limit'])
    acc.limits = {'sum_A_vs_M0_rel': tol, 'bounds_rel': CONTAINMENT_RTOL}
    mk = _fs_mesh(ctx)
    a, m = ctx.load('nu_fission_time', mk), ctx.load('nu_fission_mom', mk)
    el = containment(a, ctx.time_edges['time'], m[0], m[1], m[2])
    del a, m
    hb = ctx.load('nu_fission_time_global', None)
    mg = ctx.load('nu_fission_mom_global', None)
    gl = containment(hb, ctx.time_edges['time_global'], mg[0], mg[1], mg[2])
    acc.values.update(per_element_edges_A=el, global_edges_B=gl)
    for what, v in (('per element', el), ('global', gl)):
        acc.test(v['sum_A_vs_M0_max_rel'] <= tol,
                 f'{what}: sum_j A_j differs from M0 by {v["sum_A_vs_M0_max_rel"]:.3g}')
        acc.test(v['worst_violation_rel'] <= CONTAINMENT_RTOL,
                 f'{what}: moment containment violated by {v["worst_violation_rel"]:.3g}')
        acc.test(v['zero_M0_with_nonzero_A'] == 0,
                 f'{what}: {v["zero_M0_with_nonzero_A"]} elements with A but no M0')


def _mg_sum_roundoff(ctx: _Ctx) -> dict:
    """The coherent-roundoff limit of an MG fixed-source kernel's sum A = M0
    check (see MG_SUM_ROUNDOFF_FACTOR); TFMDataError when the manifest lacks
    the batch size or the cross sections it needs."""
    n_part = _get(ctx.manifest, 'statepoint_metadata', 'n_particles')
    st, sa = _get(ctx.manifest, 'constants', 'sigma_t'), _get(ctx.manifest, 'constants', 'sigma_a')
    ok = all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
             for x in (n_part, st, sa))
    if not ok:
        raise TFMDataError('MG fixed-source kernel: statepoint_metadata.n_particles and '
                           'constants.sigma_t/sigma_a are needed for the roundoff limit')
    n = float(n_part) * float(st) / float(sa)
    return {'scores_per_batch_global': n, 'unit_roundoff': UNIT_ROUNDOFF,
            'factor': MG_SUM_ROUNDOFF_FACTOR, 'limit': MG_SUM_ROUNDOFF_FACTOR * n * UNIT_ROUNDOFF,
            'note': 'one-group MG: identical collision scores make tally roundoff coherent '
                    '(n u per batch sum); n = particles per batch x Sigma_t/Sigma_a'}


# ------------------------------------------------- TFM-MSRE (cylindrical) checks

# the tallied mesh arrays of a TFM-MSRE export (card P2 E3 (b)) and the
# production arrays among them (E3 (d): dest rows outside the fueled bins
# exactly 0, those of the track-length ones in MSRE_TRACKLENGTH at most
# MSRE_TL_OUTSIDE_RTOL x max|array|)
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
    tau = readers.TFM_MSRE_FUELED_TAU
    acc.limits = {'bin_volume_rel_absmax': DERIVED_RTOL, 'fueled_tau': tau,
                  'salt_over_bin_volume_max': 1.0 + SALT_VOLUME_RTOL}
    for k, mesh in ctx.meshes.items():
        v = np.asarray(ctx.load('bin_volume', k, VALUE), dtype=float)
        r = _rel_absmax(v, mesh.bin_volumes())
        salt = np.asarray(ctx.load('salt_volume', k, VALUE), dtype=float)
        mask = np.asarray(ctx.load('fueled_bins', k, VALUE))
        want = salt > tau * v
        over = float(np.max(salt / v)) if v.size else 0.0
        acc.values[k] = {'bin_volume_rel': r, 'n_fueled': int(np.count_nonzero(mask)),
                         'n_bins': int(v.size), 'salt_over_bin_volume_max': over,
                         'mask_equals_threshold': bool(np.array_equal(mask.astype(bool), want))}
        acc.test(r <= DERIVED_RTOL, f'{k}: bin volumes differ from the edges\' geometric volumes '
                 f'by {r:.3g} (flat order or edges?)')
        acc.test(bool(np.array_equal(mask.astype(bool), want)),
                 f'{k}: fueled_bins differs from salt_volume > {tau:g} x bin_volume')
        acc.test(over <= 1.0 + SALT_VOLUME_RTOL, f'{k}: salt volume exceeds the bin volume '
                 f'(max ratio {over:.17g})')
    nest = {}
    for fine, coarse in _mesh_pairs(ctx):
        nm = ctx.meshes[fine].nesting_map(ctx.meshes[coarse])
        nest[f'{coarse}_in_{fine}'] = nm is not None
        acc.test(nm is not None, f'mesh {coarse} is not nested exactly in mesh {fine} '
                 '(every coarse edge one of the fine doubles; card def. D2)')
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


def _check_msre_identities(ctx: _Ctx) -> None:
    """The ``msre_identities`` check, card P2 E3 (see :data:`MSRE_CHECKS`)."""
    acc = ctx.acc['msre_identities']
    acc.ran = True
    tol = MSRE_IDENTITY_RTOL
    acc.limits = {'a_rel': tol, 'b_rel_absmax': tol, 'c_rel_absmax': tol,
                  'd': 'exactly 0 (births, born columns, collision-estimator dest rows)',
                  'd_tracklength_dest_rows_rel_absmax': MSRE_TL_OUTSIDE_RTOL}
    glob = float(ctx.load('nu_fission_global', None))
    vals = {'a': {}, 'b': {}, 'c': {}, 'd': {}, 'd_tracklength_dest_rows_rel_absmax': {}}
    for k in ctx.meshes:
        bt = ctx.load('bt_nu_fission', k)
        a = abs(float(bt.sum()) - glob) / abs(glob) if glob else math.inf
        vals['a'][k] = a
        acc.test(a <= tol, f'(a) {k}: born-type nu-fission summed over type, dest and born '
                 f'differs from the global collision nu-fission by {a:.3g}')
        for name, ref in (('bt_nu_fission', 'nu_fission_mom'),
                          ('bt_prompt_nu_fission', 'prompt_nu_fission_mom')):
            got = bt if name == 'bt_nu_fission' else ctx.load(name, k)
            c = _rel_absmax(got.sum(axis=0), ctx.load(ref, k)[0])
            vals['c'][f'{k}.{name}'] = c
            acc.test(c <= tol, f'(c) {k}: sum over born type of {name} differs from {ref}[0] '
                     f'by {c:.3g}')
        del bt
        off = np.flatnonzero(np.asarray(ctx.load('fueled_bins', k, VALUE)) == 0)
        d = {}
        for name in ('birth_fraction', 'bt_birth_fraction'):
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
        if nm is None:
            acc.fail(f'(b) {coarse} not nested in {fine}: aggregation identity not evaluable')
            continue
        nc = ctx.meshes[coarse].n_bins
        for name in MSRE_TALLIED:
            f = ctx.field(name, fine)
            axes = [i for i, ax in enumerate(f.dims) if ax in ('dest', 'born')]
            agg = _aggregate(ctx.npz(f.key('mean')), axes, nm, nc)
            b = _rel_absmax(agg, ctx.load(name, coarse))
            del agg
            vals['b'][f'{coarse}_in_{fine}.{name}'] = b
            acc.test(b <= tol, f'(b) {name}: {fine} aggregated over the {coarse} bins differs '
                     f'from {coarse} by {b:.3g} of max|{coarse}|')
    acc.values.update(vals)


# ----------------------------------------- TFM-MSRE P7 delayed-column kernels (D10)

DC_PLAIN_OF_MOMENT = (('nu_fission_mom', 'nu_fission'),
                      ('prompt_nu_fission_mom', 'prompt_nu_fission'),
                      ('absorption_mom', 'absorption'),
                      ('delayed_nu_fission_mom', 'delayed_nu_fission'))


def _dc_terms(ctx: _Ctx) -> list:
    terms = _get(ctx.manifest, 'source', 'terms')
    if not isinstance(terms, list) or not terms:
        raise TFMDataError('delayed-column kernel: source.terms missing')
    return terms


def _dc_source_bins(ctx: _Ctx) -> dict:
    """{mesh: source bins}: the source table's bins on the source mesh and
    their parents on every other mesh (which must be nested in it exactly)."""
    key = readers.TFM_MSRE_DC_SOURCE_MESH
    b2 = np.asarray(sorted({int(t['bin']) for t in _dc_terms(ctx)}), dtype=np.int64)
    out = {key: b2}
    for k, mesh in ctx.meshes.items():
        if k == key:
            continue
        nm = ctx.meshes[key].nesting_map(mesh)
        if nm is None:
            raise TFMDataError(f'mesh {k} is not nested exactly in the source mesh {key}')
        out[k] = np.unique(nm[b2])
    return out


def _dc_shares(ctx: _Ctx) -> dict:
    """{mesh: source share per born bin}: the strengths of the source table
    summed per bin of the source mesh over their sum (term order), and their
    sums over the bins of every other mesh (fine-index order)."""
    key = readers.TFM_MSRE_DC_SOURCE_MESH
    src = ctx.meshes[key]
    s = np.zeros(src.n_bins)
    for t in _dc_terms(ctx):
        s[int(t['bin'])] += float(t['strength'])
    s = s / s.sum()
    out = {key: s}
    for k, mesh in ctx.meshes.items():
        if k != key:
            nm = src.nesting_map(mesh)
            if nm is None:
                raise TFMDataError(f'mesh {k} is not nested exactly in the source mesh {key}')
            out[k] = _aggregate(s, [0], nm, mesh.n_bins)
    return out


def _dc_histories(ctx: _Ctx, shares: dict) -> dict:
    """{mesh: expected source histories per born bin}: source share x
    histories (n_particles x n_realizations of the statepoint); a merged
    kernel (manifest ``merge``) takes the rerun's share x histories in its
    merged bins of the source mesh. Other meshes: sums over their bins."""
    key = readers.TFM_MSRE_DC_SOURCE_MESH
    meta = ctx.manifest.get('statepoint_metadata') or {}
    n = int(meta['n_particles']) * int(meta['n_realizations'])
    h = shares[key] * n
    mg = ctx.manifest.get('merge')
    if isinstance(mg, dict):
        rr = mg.get('rerun') or {}
        nr = int(rr['histories'])
        for b, s in (rr.get('source_share_in_rerun') or {}).items():
            h[int(b)] = float(s) * nr
    out = {key: h}
    src = ctx.meshes[key]
    for k, mesh in ctx.meshes.items():
        if k != key:
            out[k] = _aggregate(h, [0], src.nesting_map(mesh), mesh.n_bins)
    return out


def _check_dc_derived(ctx: _Ctx, acc: _Acc) -> None:
    """derived_consistency of a delayed-column kernel: source_share,
    born_histories, source_bins and column_rel_error against their
    recomputation from the source table, the statepoint budget and the
    column tally (DERIVED_RTOL, abs-max relative; the mask exactly); the npz
    mesh_dims equal the meshes."""
    shares = _dc_shares(ctx)
    hist = _dc_histories(ctx, shares)
    bins = _dc_source_bins(ctx)
    for k, mesh in ctx.meshes.items():
        got = [int(x) for x in ctx.load('mesh_dims', k, VALUE)]
        acc.test(got == list(mesh.dims), f'{k}: mesh_dims {got} != mesh {list(mesh.dims)}')
        r = _rel_absmax(ctx.load('source_share', k, VALUE), shares[k])
        acc.values[f'{k}.source_share_rel'] = r
        acc.test(r <= DERIVED_RTOL, f'{k}: source_share differs from the source table by {r:.3g}')
        r = _rel_absmax(ctx.load('born_histories', k, VALUE), hist[k])
        acc.values[f'{k}.born_histories_rel'] = r
        acc.test(r <= DERIVED_RTOL, f'{k}: born_histories differs from share x histories by '
                 f'{r:.3g}')
        want = np.zeros(mesh.n_bins, dtype=np.int8)
        want[bins[k]] = 1
        acc.test(np.array_equal(ctx.load('source_bins', k, VALUE), want),
                 f'{k}: source_bins differs from the source table\'s bins')
        col, sd = ctx.load('column_nu_fission', k), ctx.load('column_nu_fission', k, 'std')
        rel = np.where(col > 0, sd / np.where(col > 0, col, 1.0), -1.0)
        r = _rel_absmax(ctx.load('column_rel_error', k, VALUE), rel)
        acc.values[f'{k}.column_rel_error_rel'] = r
        acc.test(r <= DERIVED_RTOL, f'{k}: column_rel_error differs by {r:.3g}')


def _elem_rel(got: np.ndarray, ref: np.ndarray) -> tuple[float, int]:
    """(max |got - ref| / |ref| over the elements with ref != 0, the number of
    elements with ref == 0 and got != 0)."""
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    nz = ref != 0
    r = float(np.max(np.abs(got[nz] - ref[nz]) / np.abs(ref[nz]))) if nz.any() else 0.0
    return r, int(np.count_nonzero(~nz & (got != 0)))


def _check_dc_identities(ctx: _Ctx) -> None:
    """The ``delayed_column_identities`` check (see :data:`DC_CHECKS`; card
    P7 DC1, DC2, DC4 as amended by the P7 addendum 2026-10-22, 3.4-3.5)."""
    acc = ctx.acc['delayed_column_identities']
    acc.ran = True
    tol = DC_IDENTITY_RTOL
    acc.limits = {'DC1': 'born support == source bins exactly, within the fueled bins',
                  'DC2_sum_vs_global_rel': tol, 'DC2_column_total_rel_per_born_bin': tol,
                  'DC2_moment0_vs_plain_rel_per_element': tol,
                  'DC2_nesting_rel_absmax': tol, 'DC4_cauchy_schwarz_rtol': DC4_CS_RTOL,
                  'DC4': 'M0, M1, M2 >= 0; M1 = M2 = 0 where M0 = 0'}
    bins = _dc_source_bins(ctx)
    glob = float(ctx.load('nu_fission_global', None))
    vals = {'DC1': {}, 'DC2': {'sum_vs_global': {}, 'column_total': {}, 'moment0_vs_plain': {},
                               'nesting': {}}, 'DC4': {}}
    for k, mesh in ctx.meshes.items():
        n = mesh.n_bins
        support = np.zeros(n, dtype=bool)
        for f in ctx.fields:
            if f.mesh != k or f.kind != 'tally' or 'born' not in f.dims:
                continue
            arr = np.moveaxis(ctx.npz(f.key('mean')), f.dims.index('born'), -1)
            support |= np.any(arr.reshape(-1, n) != 0, axis=0)
            del arr
        want = np.zeros(n, dtype=bool)
        want[bins[k]] = True
        fueled = np.asarray(ctx.load('fueled_bins', k, VALUE)) == 1
        vals['DC1'][k] = {'n_support': int(support.sum()), 'n_source_bins': int(want.sum()),
                          'support_not_source': np.flatnonzero(support & ~want).tolist()[:20],
                          'source_not_support': np.flatnonzero(want & ~support).tolist()[:20],
                          'source_bins_outside_fueled': np.flatnonzero(want & ~fueled).tolist()}
        acc.test(np.array_equal(support, want), f'DC1 {k}: the born support '
                 f'({int(support.sum())} bins) is not the {int(want.sum())} source bins')
        acc.test(not np.any(want & ~fueled), f'DC1 {k}: source bins outside the fueled bins')
        nu = ctx.load('nu_fission', k)
        a = abs(float(nu.sum()) - glob) / abs(glob) if glob else math.inf
        vals['DC2']['sum_vs_global'][k] = a
        acc.test(a <= tol, f'DC2 {k}: nu-fission summed over dest and born differs from the '
                 f'global nu-fission by {a:.3g}')
        r, z = _elem_rel(nu.sum(axis=0), ctx.load('column_nu_fission', k))
        vals['DC2']['column_total'][k] = {'max_rel': r, 'nonzero_where_total_0': z}
        acc.test(r <= tol and z == 0, f'DC2 {k}: a column of nu-fission differs from its '
                 f'[MeshBorn] total by {r:.3g} (or {z} sums where the total is 0)')
        del nu
        for mom, plain in DC_PLAIN_OF_MOMENT:
            m = ctx.load(mom, k)
            r, z = _elem_rel(m[0], ctx.load(plain, k))
            vals['DC2']['moment0_vs_plain'][f'{k}.{mom}'] = {'max_rel': r,
                                                             'nonzero_where_plain_0': z}
            acc.test(r <= tol and z == 0, f'DC2 {k}: {mom}[0] differs from {plain} by {r:.3g} '
                     f'per element (or {z} entries where {plain} is 0)')
            m0, m1, m2 = m[0], m[1], m[2]
            neg = float(min(m0.min(), m1.min(), m2.min()))
            zero0 = int(np.count_nonzero((m0 == 0) & ((m1 != 0) | (m2 != 0))))
            pos = (m0 > 0) & (m2 > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(pos, m1 * m1 / np.where(pos, m0 * m2, 1.0), 0.0)
            cs = int(np.count_nonzero(m1 * m1 > m0 * m2 * (1.0 + DC4_CS_RTOL)))
            vals['DC4'][f'{k}.{mom}'] = {'min': neg, 'nonzero_M1_M2_where_M0_0': zero0,
                                         'max_M1sq_over_M0M2': float(ratio.max()) if ratio.size
                                         else 0.0, 'n_cauchy_schwarz_violated': cs}
            acc.test(neg >= 0.0, f'DC4 {k}: {mom} has a negative moment ({neg!r})')
            acc.test(zero0 == 0, f'DC4 {k}: {mom}: {zero0} elements with M0 = 0 and M1 or M2 != 0')
            acc.test(cs == 0, f'DC4 {k}: {mom}: {cs} elements with M1^2 > M0 M2 (1 + '
                     f'{DC4_CS_RTOL:g})')
            del m, m0, m1, m2, ratio
    for fine, coarse in _mesh_pairs(ctx):
        nm = ctx.meshes[fine].nesting_map(ctx.meshes[coarse])
        if nm is None:
            acc.fail(f'DC2 {coarse} not nested in {fine}: aggregation identity not evaluable')
            continue
        nc = ctx.meshes[coarse].n_bins
        for f in ctx.fields:
            if f.mesh != fine or f.kind != 'tally':
                continue
            axes = [i for i, ax in enumerate(f.dims) if ax in ('dest', 'born')]
            agg = _aggregate(ctx.npz(f.key('mean')), axes, nm, nc)
            b = _rel_absmax(agg, ctx.load(f.name, coarse))
            del agg
            vals['DC2']['nesting'][f'{coarse}_in_{fine}.{f.name}'] = b
            acc.test(b <= tol, f'DC2 {f.name}: {fine} aggregated over the {coarse} bins differs '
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
        acc.notes.append(TYPEBLIND_NOTE)


# ------------------------------------------------------------------ provenance

def _provenance(ctx: _Ctx) -> dict:
    m, prod = ctx.manifest, ctx.producer
    rb = m.get('openmc_run_binary') or {}
    out = {'statepoint_sha256': m.get('statepoint_sha256'),
           'build': {'libopenmc_sha256': _get(rb, 'libopenmc', 'sha256'),
                     'commit_hash_printed': rb.get('commit_hash_printed'),
                     'executable_sha256': rb.get('sha256'),
                     'note': 'build = libopenmc sha256 + printed commit; the executable '
                             'sha256 alone does not identify a build'},
           'chain_verified': ctx.chain_verified,
           'context_not_identity': {
               'openmc_clone_head_at_run': _get(m, 'openmc_clone_at_run', 'head')
               or _get(ctx.run_info, 'openmc_clone_at_run', 'head'),
               'openmc_clone_head_at_export': _get(m, 'openmc_clone_at_export', 'head'),
               'note': 'clone HEAD is context only (other tasks move it)'}}
    meta = m.get('statepoint_metadata')
    meta = meta if isinstance(meta, dict) else {}
    if prod.role == 'fixed_source':
        out['deck_sha256'] = _get(ctx.spec, 'deck_sha256')
        out['cross_sections_sha256'] = _get(ctx.run_info, 'cross_sections', 'sha256')
        out['budget'] = {k: meta.get(k) for k in ('n_particles', 'n_batches', 'n_realizations',
                                                  'seed')}
        out['source_statepoint_sha256'] = _get(m, 'source_file', 'statepoint_sha256')
    else:
        out['deck_sha256'] = m.get('deck_sha256')
        out['cross_sections_sha256'] = _get(m, 'cross_sections', 'sha256')
        budget = m.get('budget')
        if not isinstance(budget, dict):
            budget = {k: meta.get(k) for k in ('n_particles', 'n_batches', 'n_inactive',
                                               'n_realizations', 'seed')}
        out['budget'] = dict(budget)
    out['seed'] = out['budget'].get('seed') if out['budget'].get('seed') is not None \
        else meta.get('seed')
    if 'pooled_from' in m:        # TASK-20261121-03 A1 item 6 (checked in provenance_chain)
        try:
            runs = pooled_runs(m)
        except TFMDataError:
            runs = None
        if runs is not None:
            seeds = [r['seed'] for r in runs]
            out['pooled'] = True
            out['run_seeds'] = seeds
            out['run_statepoints_sha256'] = [r['statepoint_sha256'] for r in runs]
            out['seed'] = seeds[0] if len(seeds) == 1 else '+'.join(str(x) for x in seeds)
    out['meshes'] = {k: v.sha256 for k, v in ctx.meshes.items()}
    return out


# ============================================================ set-level checks

@dataclass
class GateRecord:
    """A pinned, verified TFM-B gate record (``gates_v2`` manifest).
    ``waiver`` is the applied gate waiver of an ``msre_gates_v1`` record
    (:func:`load_msre_gate_record`), None when none was given."""
    path: Path
    sha256: str
    phase: str
    kind: str
    gate_summary: dict
    pinned_artifacts: dict          # manifest sha256 -> artifact path
    builds: list                    # [(libopenmc sha256, printed commit)] proven neutral
    record: CheckRecord
    # clean-base statepoint sha256 of the cited neutrality manifest, verified
    # by its sha256; None when that manifest is not available (the record
    # then links no build: see _compatibility)
    neutrality_reference: str | None = None
    neutrality_manifest: dict = field(default_factory=dict)
    # owner 2026-11-22 (TASK-20261012-04 P11c): the opt-in waiver of a failed R4
    # (msre_gates_v1 only); None: no waiver, every required gate passed
    waiver: dict | None = None

    def pins(self, ds: TFMDataset) -> bool:
        return ds.manifest_sha256 in self.pinned_artifacts

    def covers_build(self, build: tuple) -> bool:
        return tuple(build) in {tuple(b) for b in self.builds}


def _read_json(path: Path):
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise TFMDataError(f'{path}: unreadable JSON ({exc})') from exc
    if not isinstance(data, dict):
        raise TFMDataError(f'{path}: not a JSON object')
    return data


_RUNS_PART = '00runs'     # the records' root directory (absolute paths retried by their tail, _locate)


def _locate(recorded: str, base: Path) -> Path:
    """A recorded path: absolute as is when it exists; relative against
    ``base`` and its ancestors (repository-root-relative records such as
    ``00runs/...``), then the working directory, a file first, else a
    directory (an export directory). An absolute path that does not exist
    and has a ``00runs`` component (a record written at another root, e.g.
    restored from an archive) is searched the same way as its tail from
    its first ``00runs`` component; not found, the recorded path is
    returned. The caller verifies the sha256, so the search cannot
    substitute another file."""
    p = Path(recorded)
    rel = p
    if p.is_absolute():
        if p.exists() or _RUNS_PART not in p.parts:
            return p
        rel = Path(*p.parts[p.parts.index(_RUNS_PART):])
    roots = (base, *base.parents, Path.cwd())
    for test in (Path.is_file, Path.is_dir):
        for anc in roots:
            if test(anc / rel):
                return anc / rel
    return p


_COMMIT_RE = re.compile(r'Commit hash:\s*([0-9a-fA-F]{7,40})')


def _neutrality_reference(rec: CheckRecord, neut, builds: list, base: Path):
    """Verify the neutrality manifest that a gate record's neutrality gate
    cites (``manifest: {path, sha256}``) and return its clean-base reference
    (``reference_clean_base.statepoint_sha256``), the statepoint every
    covered build reproduced bitwise. Recorded as
    ``gate_record_neutrality_reference``: pass; warn when the manifest is not
    recorded or not on disk (the record then cannot link builds); warn when
    its binary printed no commit hash (``binary.openmc_v_output``): the
    covered builds' commits were then not checked against it, which the
    record shows, and the clean-base reference still links; fail when its
    sha256 differs, it did not pass, it names no clean-base reference, or
    the commit its binary printed is not the commit of every covered build."""
    name = 'gate_record_neutrality_reference'
    cited = _get(neut, 'manifest') if isinstance(neut, dict) else None
    cited = cited if isinstance(cited, dict) else {}
    vals = {'path': cited.get('path'), 'sha256_recorded': cited.get('sha256'),
            'clean_base_statepoint_sha256': None}
    if neut is None:
        rec.skip(name, 'no neutrality gate')
        return None, vals
    if not cited.get('path') or not cited.get('sha256'):
        rec.add(name, False, values=vals, refusal=False,
                detail='the neutrality gate cites no manifest path and sha256: the record '
                       'cannot link builds')
        return None, vals
    p = _locate(str(cited['path']), base)
    vals['path_resolved'] = str(p)
    if not p.is_file():
        rec.add(name, False, values=vals, refusal=False,
                detail=f'cited neutrality manifest {p} missing: the record cannot link builds')
        return None, vals
    got = readers.sha256_file(p)
    vals['sha256'] = got
    notes, warn_notes = [], []
    nm = None
    if got != cited['sha256']:
        notes.append(f'cited neutrality manifest sha256 {got} differs from the recorded '
                     f'{cited["sha256"]}')
    else:
        try:
            nm = _read_json(p)
        except TFMDataError as exc:
            notes.append(str(exc))
    if nm is not None:
        ref = _get(nm, 'reference_clean_base', 'statepoint_sha256')
        vals['manifest_pass'] = nm.get('pass')
        if nm.get('pass') is not True:
            notes.append('cited neutrality manifest did not pass')
        if isinstance(ref, str) and ref:
            vals['clean_base_statepoint_sha256'] = ref
        else:
            notes.append('cited neutrality manifest names no reference_clean_base.'
                         'statepoint_sha256')
        m = _COMMIT_RE.search(str(_get(nm, 'binary', 'openmc_v_output') or ''))
        commit = m.group(1).lower() if m else None
        vals['commit_printed'] = commit
        vals['commit_checked'] = commit is not None
        if commit is not None:
            same = lambda c: c.startswith(commit) or commit.startswith(c)  # noqa: E731
            other = sorted({str(b[1]) for b in builds if not same(str(b[1]).lower())})
            if other:
                notes.append(f'covered builds printed commits {other}, the neutrality run '
                             f'printed {commit}')
        else:
            warn_notes.append('the cited neutrality manifest prints no commit hash '
                              '(binary.openmc_v_output): the covered builds\' printed commits '
                              'were not checked against it')
    if notes:
        rec.add(name, False, values=vals, detail='; '.join(notes))
    elif warn_notes:
        rec.add(name, False, values=vals, detail='; '.join(warn_notes), refusal=False)
    else:
        rec.add(name, True, values=vals)
    return (vals['clean_base_statepoint_sha256'] if not notes else None), vals


def load_gate_record(path, sha256: str, waiver: dict | None = None) -> GateRecord:
    """Verify a TFM-B gate record (``gates_v2/manifest.json`` or its
    directory) against its pin and return it. Refused unless: the manifest
    sha256 equals ``sha256``; it is a TFM-B ``gates_v2`` record; its
    ``results`` sha256 match the files under ``analysis/``; no gate in
    ``gate_summary`` is false (null = reported only), at least one is true,
    and every value is true, false, or null (any other value, such as 0,
    1, NaN or "false", fails ``gate_record_pass`` with a detail naming the
    key); its neutrality gate (P3 ``neutrality``, P2 ``G4``) passed and lists
    the replica builds it covers; the neutrality manifest it cites, when on
    disk, has that sha256, passed, names its clean-base reference statepoint
    and printed the covered builds' commit (``_neutrality_reference``; a
    manifest not on disk is a warning and leaves the record unable to link
    builds; a manifest that prints no commit is a warning, its commit check
    not made). The record pins artifacts by the sha256 of their manifests
    (``inputs.exports``, ``inputs.fixed_source``). A record of kind
    ``tfm_c build link`` (TFM-C P7b4 D5) is verified by
    :func:`load_build_link` instead, and one of kind ``msre_gates_v1``
    (TASK-20261012-04 D10) by :func:`load_msre_gate_record`.

    ``waiver`` (owner 2026-11-22, TASK-20261012-04 P11c; opt-in, default
    None: behavior unchanged) is the resolved gate waiver of
    :func:`msrnoise.config.load_tfm_case` (``source.gate_records[i].waiver``).
    It is passed on to :func:`load_msre_gate_record` for an ``msre_gates_v1``
    record; given with any other kind (a ``gates_v2`` or build-link record) it
    fails ``gate_record_waiver`` and the record is refused."""
    p = Path(path)
    mpath = p / 'manifest.json' if p.is_dir() else p
    rec = CheckRecord({'kind': 'gate_record', 'path': str(mpath)})
    try:
        m = _read_json(mpath)
    except TFMDataError as exc:
        rec.add('gate_record_present', False, detail=str(exc))
        rec.raise_if_refused(str(mpath))
    if waiver is not None and m.get('kind') != GATES_MSRE_KIND:   # msre_gates_v1 only
        rec.add('gate_record_waiver', False, values={'kind': m.get('kind')},
                detail=f'a gate waiver applies to {GATES_MSRE_KIND} records only')
        rec.raise_if_refused(str(mpath))
    if m.get('kind') == BUILD_LINK_KIND:     # TFM-C P7b4 D5: the build-link record
        return load_build_link(mpath, sha256, m)
    if m.get('kind') == GATES_MSRE_KIND:     # TASK-20261012-04 D10: the MSRE gate record
        return load_msre_gate_record(mpath, sha256, m, waiver=waiver)
    got = readers.sha256_file(mpath)
    rec.add('gate_record_pinned', bool(sha256) and got == sha256,
            values={'sha256': got, 'pin': sha256},
            detail='' if got == sha256 else 'gate record sha256 differs from its pin (or no pin)')
    kind, phase = str(m.get('kind', '')), str(m.get('phase', ''))
    ok_kind = kind.startswith('gates_v2') and phase in ('TFM-B P2', 'TFM-B P3')
    rec.add('gate_record_kind', ok_kind, values={'kind': kind, 'phase': phase},
            detail='' if ok_kind else 'not a TFM-B gates_v2 record')
    results = m.get('results') if isinstance(m.get('results'), dict) else {}
    bad, gates = [], None
    for name, sha in results.items():
        fp = mpath.parent / 'analysis' / name
        if not fp.is_file() or readers.sha256_file(fp) != sha:
            bad.append(name)
        elif name == 'gates.json':
            try:
                gates = _read_json(fp)
            except TFMDataError:
                bad.append(name)
    rec.add('gate_record_results', not bad and gates is not None,
            values={'files': sorted(results), 'mismatched_or_missing': bad},
            detail=f'result files missing or changed: {bad}' if bad else
            ('' if gates is not None else 'gates.json not recorded'))
    summary = m.get('gate_summary') if isinstance(m.get('gate_summary'), dict) else {}
    failed = [k for k, v in summary.items() if v is False]
    passed = [k for k, v in summary.items() if v is True]
    nonbool = [k for k, v in summary.items() if v is not None and not isinstance(v, bool)]
    rec.add('gate_record_pass', not failed and bool(passed) and not nonbool,
            values={'gate_summary': summary},
            detail=(f'failed gates {failed}' if failed else
                    f'gate_summary values other than true, false, or null: {nonbool}' if nonbool
                    else ('' if passed else 'no passing gate')))
    builds, neut = [], None
    for key in ('neutrality', 'G4'):
        if isinstance((gates or {}).get(key), dict) and 'replica_builds' in gates[key]:
            neut = gates[key]
            break
    if neut is not None:
        builds = sorted({(b.get('libopenmc_sha256'), b.get('commit_printed'))
                         for b in neut.get('replica_builds') or [] if isinstance(b, dict)},
                        key=str)
    ok_neut = neut is not None and neut.get('pass') is True and bool(builds) \
        and all(all(b) for b in builds)
    rec.add('gate_record_neutrality', ok_neut,
            values={'builds': [list(b) for b in builds],
                    'manifest': _get(neut, 'manifest', 'sha256')},
            detail='' if ok_neut else 'no passing neutrality gate with replica builds')
    reference, nvals = _neutrality_reference(rec, neut, builds, mpath.parent)
    exports = _get(m, 'inputs', 'exports')
    pinned = {v: k for k, v in exports.items()} if isinstance(exports, dict) else {}
    fsrc = _get(m, 'inputs', 'fixed_source')
    if isinstance(fsrc, dict) and fsrc.get('sha256'):
        pinned[fsrc['sha256']] = fsrc.get('path')
    rec.subject.update(sha256=got, phase=phase, n_pinned=len(pinned),
                       neutrality_reference=reference)
    rec.raise_if_refused(f'gate record {mpath}')
    return GateRecord(mpath, got, phase, kind, summary, pinned, builds, rec,
                      neutrality_reference=reference, neutrality_manifest=nvals)


def _msre_build(b) -> dict:
    b = b if isinstance(b, dict) else {}
    return {'executable_sha256': b.get('executable_sha256'),
            'libopenmc_sha256': b.get('libopenmc_sha256'),
            'commit_hash_printed': b.get('commit_printed')}


MSRE_GATES_WAIVABLE = ('R4_lambda',)       # owner 2026-11-22 (TASK-20261012-04 P11c)


def _msre_waiver_check(waiver: dict, sha256: str, summary: dict) -> tuple:
    """(ok, values, detail) of an opt-in gate waiver (config.load_tfm_case's
    resolved form): it waives exactly R4_lambda, names this record's pin, its
    file (when given) still hashes to its sha256, and R4_lambda is false."""
    notes = []
    if not isinstance(waiver, dict):
        return False, {}, 'the waiver is not a mapping'
    if waiver.get('waives') != list(MSRE_GATES_WAIVABLE):
        notes.append(f'waives {waiver.get("waives")!r}; only {list(MSRE_GATES_WAIVABLE)}')
    if not sha256 or str(waiver.get('gate_record_sha256', '')).lower() != str(sha256).lower():
        notes.append(f'names the gate record {waiver.get("gate_record_sha256")!r}, not this '
                     f'pin {sha256!r}')
    rp = waiver.get('resolved_path')
    if rp is not None:
        fp = Path(rp)
        if not fp.is_file() or readers.sha256_file(fp) != waiver.get('sha256'):
            notes.append(f'the waiver file {rp} differs from its sha256')
    for k in MSRE_GATES_WAIVABLE:
        if summary.get(k) is not False:
            notes.append(f'{k} is {summary.get(k)!r}, not the failed gate a waiver covers')
    vals = {k: waiver.get(k) for k in ('path', 'sha256', 'gate_record_sha256', 'waives')}
    return not notes, vals, '; '.join(notes)


def load_msre_gate_record(path, sha256: str, manifest: dict | None = None,
                          waiver: dict | None = None) -> GateRecord:
    """Verify a TFM-MSRE gate record (kind ``msre_gates_v1``, phase
    ``TFM-MSRE P3``; card TASK-20261012-04 D10; written by ``tools/tfm_msre.py
    eigen analyze``) against its pin and return it. Refused unless: its
    sha256 equals ``sha256``; kind and phase are those; its ``results``
    sha256 match the files under ``analysis/`` and include ``analysis.json``
    and ``gates.json``; no gate in ``gate_summary`` is false, at least one is
    true, every value is true, false, or null (any other value, such as 0,
    1, NaN or "false", fails ``gate_record_pass`` with a detail naming the
    key) and every gate of :data:`GATES_MSRE_REQUIRED` is true (for a
    ``necluster`` record also ``XB1_k_vs_I5``, :data:`GATES_MSRE_REQUIRED_NECLUSTER`);
    the build is selected by the record's ``build.name`` (absent: ``p7b2``,
    the P2 records; another name is refused) from
    :data:`readers.TFM_MSRE_BUILDS`; the R2 neutrality gate in gates.json
    passed and lists the replica builds, every one (and the record's
    ``build``) that build (a replica build that carries a ``name`` names
    it); for ``p7b2`` the build record is the P7b2 record
    (:data:`readers.TFM_MSRE_BUILD_RECORD_SHA256`; when on disk, that file,
    naming that build; not on disk: a warning), for ``necluster`` there is
    no build-record check and ``build_record`` is null;
    and the pinned exports (``inputs.exports``: path -> manifest sha256, at
    least one) are exactly the replicas of ``analysis.json``. A record whose
    ``of_record`` is not true (a trial or pilot record, e.g. a smoke
    neutrality pair) is accepted with a warning (``gate_record_of_record``).
    The record covers its one named build; its neutrality reference is
    the R2 reference statepoint (the run with the IFP tallies only).

    ``waiver`` (owner 2026-11-22, TASK-20261012-04 P11c; opt-in, default
    None: every rule above unchanged): an owner-ruling gate waiver as
    resolved by :func:`msrnoise.config.load_tfm_case`. It waives exactly
    :data:`MSRE_GATES_WAIVABLE` (``R4_lambda``) and only when it names this
    record's pin (``gate_record_sha256``), its file (``resolved_path``, when
    given) still hashes to its ``sha256`` and ``R4_lambda`` is false in
    ``gate_summary`` (:func:`_msre_waiver_check`); the check row
    ``gate_record_waiver`` records it (``caveated`` true) and a failed check
    refuses the record. Applied, R4_lambda leaves the failed and required
    lists of ``gate_record_pass``, the subject records ``waived`` and
    ``caveated``, and the returned :class:`GateRecord` carries the waiver
    (``waiver``, with ``waived``); run_tfm then marks the run caveated."""
    p = Path(path)
    mpath = p / 'manifest.json' if p.is_dir() else p
    rec = CheckRecord({'kind': 'gate_record', 'path': str(mpath)})
    m = manifest
    if m is None:
        try:
            m = _read_json(mpath)
        except TFMDataError as exc:
            rec.add('gate_record_present', False, detail=str(exc))
            rec.raise_if_refused(str(mpath))
    got = readers.sha256_file(mpath)
    rec.add('gate_record_pinned', bool(sha256) and got == sha256,
            values={'sha256': got, 'pin': sha256},
            detail='' if got == sha256 else 'gate record sha256 differs from its pin (or no pin)')
    kind, phase = str(m.get('kind', '')), str(m.get('phase', ''))
    ok_kind = kind == GATES_MSRE_KIND and phase == GATES_MSRE_PHASE
    rec.add('gate_record_kind', ok_kind, values={'kind': kind, 'phase': phase},
            detail='' if ok_kind else f'not a {GATES_MSRE_KIND} record of {GATES_MSRE_PHASE}')
    results = m.get('results') if isinstance(m.get('results'), dict) else {}
    bad, parsed = [], {}
    for name, sha in results.items():
        fp = mpath.parent / 'analysis' / name
        if not fp.is_file() or readers.sha256_file(fp) != sha:
            bad.append(name)
        elif name in ('gates.json', 'analysis.json'):
            try:
                parsed[name] = _read_json(fp)
            except TFMDataError:
                bad.append(name)
    missing = [n for n in ('analysis.json', 'gates.json') if n not in parsed]
    rec.add('gate_record_results', not bad and not missing,
            values={'files': sorted(results), 'mismatched_or_missing': bad + missing},
            detail=f'result files missing or changed: {bad + missing}' if bad or missing else '')
    gates, analysis = parsed.get('gates.json') or {}, parsed.get('analysis.json') or {}
    summary = m.get('gate_summary') if isinstance(m.get('gate_summary'), dict) else {}
    mb = m.get('build') if isinstance(m.get('build'), dict) else {}
    name = _msre_build_name(mb.get('name'))
    required = GATES_MSRE_REQUIRED_NECLUSTER if name == 'necluster' else GATES_MSRE_REQUIRED
    waived = set()
    if waiver is not None:                  # owner 2026-11-22: opt-in, R4_lambda only
        w_ok, w_vals, w_detail = _msre_waiver_check(waiver, sha256, summary)
        if w_ok:
            waived = set(MSRE_GATES_WAIVABLE)
    failed = [k for k, v in summary.items() if v is False and k not in waived]
    passed = [k for k, v in summary.items() if v is True]
    nonbool = [k for k, v in summary.items() if v is not None and not isinstance(v, bool)]
    absent = [k for k in required if summary.get(k) is not True and k not in waived]
    vals = {'gate_summary': summary, 'required': list(required)}
    if 'name' in mb:
        vals['build_name'] = mb.get('name')
    rec.add('gate_record_pass', not failed and bool(passed) and not absent and not nonbool,
            values=vals,
            detail='; '.join(x for x in (f'failed gates {failed}' if failed else '',
                                          '' if passed else 'no passing gate',
                                          f'required gates not true {absent}' if absent else '',
                                          f'gate_summary values other than true, false, or null: '
                                          f'{nonbool}' if nonbool else '')
                             if x))
    if waiver is not None:
        rec.add('gate_record_waiver', w_ok, values=dict(w_vals, caveated=True),
                detail=w_detail)
    want, _ = _msre_named_build(name)
    neut = gates.get('R2_neutrality') if isinstance(gates.get('R2_neutrality'), dict) else None
    raw_builds = [b for b in (neut or {}).get('replica_builds') or []]
    rbuilds = [_msre_build(b) for b in raw_builds]
    record_build = _msre_build(m.get('build'))
    notes = []
    if name is None:
        notes.append(f'the record build name {mb.get("name")!r} is not a named build '
                     f'{sorted(readers.TFM_MSRE_BUILDS)}')
    if neut is None or neut.get('pass') is not True:
        notes.append('no passing R2 neutrality gate in gates.json')
    if not rbuilds:
        notes.append('the neutrality gate lists no replica builds')
    other = [b for b in rbuilds if b != want]
    if other:
        notes.append(f'replica builds {other} are not the build {name!r} {want}')
    misnamed = [b.get('name') for b in raw_builds
                if isinstance(b, dict) and 'name' in b and b.get('name') != name]
    if misnamed:
        notes.append(f'replica builds named {misnamed}, not {name!r}')
    if record_build != want:
        notes.append(f'the record build {record_build} is not the build {name!r} {want}')
    rec.add('gate_record_neutrality', not notes,
            values={'builds': rbuilds, 'record_build': record_build,
                    'reference_statepoint_sha256': (neut or {}).get('reference_statepoint_sha256')},
            detail='; '.join(notes))
    if name == 'necluster':
        brn = m.get('build_record')
        ok = 'build_record' in m and brn is None
        rec.add('gate_record_build_record', ok, values={'recorded': brn, 'build_name': name},
                detail='' if ok else f'build_record {brn!r}: the necluster build has no build '
                                     'record (null)')
    else:
        _msre_gate_build_record(rec, m, mpath, want)
    exports = _get(m, 'inputs', 'exports')
    pinned = {v: k for k, v in exports.items()} if isinstance(exports, dict) else {}
    reps = {r.get('export_manifest_sha256') for r in analysis.get('replicas') or []
            if isinstance(r, dict)}
    ok_pins = bool(pinned) and set(pinned) == reps
    rec.add('gate_record_exports', ok_pins,
            values={'n_pinned': len(pinned), 'n_replicas': len(reps)},
            detail='' if ok_pins else 'inputs.exports is empty or differs from the analysis '
                                      'replicas (export manifest sha256)')
    of_record = m.get('of_record')
    rec.add('gate_record_of_record', of_record is True, values={'of_record': of_record},
            refusal=False,
            detail='' if of_record is True else
            f'the gate record is not of record (of_record: {json.dumps(of_record)}): a trial '
            f'or pilot record, accepted, whose gates do not stand as the {GATES_MSRE_PHASE} '
            f'result')
    reference = (neut or {}).get('reference_statepoint_sha256')
    rec.subject.update(sha256=got, phase=phase, n_pinned=len(pinned),
                       neutrality_reference=reference, of_record=m.get('of_record'))
    if waiver is not None:
        rec.subject.update(waived=sorted(waived), caveated=True)
    rec.raise_if_refused(f'gate record {mpath}')
    build = (want['libopenmc_sha256'], want['commit_hash_printed'])
    return GateRecord(mpath, got, phase, kind, summary, pinned, [build], rec,
                      neutrality_reference=reference,
                      neutrality_manifest={'R2_neutrality': neut},
                      waiver=None if waiver is None else dict(waiver, waived=sorted(waived)))


def _msre_gate_build_record(rec: CheckRecord, m: dict, mpath: Path, want: dict) -> None:
    """The ``p7b2`` MSRE gate record's build record (P2 rule, unchanged): the
    P7b2 record's sha256; when on disk, that file naming the build ``want``;
    not on disk: a warning."""
    br = m.get('build_record') if isinstance(m.get('build_record'), dict) else {}
    notes = []
    if br.get('sha256') != readers.TFM_MSRE_BUILD_RECORD_SHA256:
        notes.append(f'build record sha256 {br.get("sha256")} is not the build of record '
                     f'{readers.TFM_MSRE_BUILD_RECORD_SHA256}')
    bp = _locate(str(br['path']), mpath.parent) if br.get('path') else None
    present = bp is not None and bp.is_file()
    if present:
        if readers.sha256_file(bp) != br.get('sha256'):
            notes.append(f'build record {bp} differs from its recorded sha256')
        else:
            try:
                bj = _read_json(bp)
                bs = bj.get('sha256') if isinstance(bj.get('sha256'), dict) else {}
                named = {'executable_sha256': bs.get('prefix_bin'),
                         'libopenmc_sha256': bs.get('prefix_lib'),
                         'commit_hash_printed': bj.get('branch_head')}
                if named != want:
                    notes.append(f'the build record names the build {named}, not {want}')
            except TFMDataError as exc:
                notes.append(str(exc))
    if notes:
        rec.add('gate_record_build_record', False, values={'recorded': br, 'present': present},
                detail='; '.join(notes))
    elif not present:
        rec.add('gate_record_build_record', False, values={'recorded': br, 'present': present},
                refusal=False, detail='build record not on disk: its contents were not checked '
                                      'against the build')
    else:
        rec.add('gate_record_build_record', True, values={'recorded': br, 'present': present})


def _file_json(recorded, base: Path, sha: str | None):
    """(path, parsed JSON or None, note): a recorded {path, sha256} file,
    located like a recorded path (:func:`_locate`), its sha256 verified."""
    if not recorded or not sha:
        return None, None, 'not recorded (path and sha256)'
    p = _locate(str(recorded), base)
    if p.is_dir():
        p = p / 'manifest.json'
    if not p.is_file():
        return p, None, f'{p} missing'
    got = readers.sha256_file(p)
    if got != sha:
        return p, None, f'{p} sha256 {got} differs from the recorded {sha}'
    try:
        return p, _read_json(p), ''
    except TFMDataError as exc:
        return p, None, str(exc)


def load_build_link(path, sha256: str, manifest: dict | None = None) -> GateRecord:
    """Verify a TFM-C build-link record (kind ``tfm_c build link``, phase
    ``TFM-C P7b``; TFM-C P7b4 D5) against its pin and return it as a
    :class:`GateRecord` that covers the build of record and pins its kernel
    manifests. Refused unless: the record's sha256 equals ``sha256``; the
    build record is the build of record (sha256
    :data:`BUILD_LINK_BUILD_RECORD_SHA256`; when on disk, its file has that
    sha256 and names the record's build; not on disk: a warning); the build
    names its executable and libopenmc sha256 and printed commit; the cited
    D3 neutrality manifest has its recorded sha256, passed (and the record
    says so), is a ``tfm_c neutrality`` manifest whose binary is the record's
    build (libopenmc and executable sha256, the build-record sha256, the
    printed commit read by :func:`_neutrality_reference`) and whose
    clean-base reference is :data:`BUILD_LINK_CLEAN_BASE_SHA256`, as the
    record's ``reference_clean_base`` is; the cited D4 convention record has
    its recorded sha256 and the verdict ``P3/P5 stand`` (in the record and
    in the file); ``secondary_birth_inheritance`` is a bool; and every pinned
    kernel manifest (``kernels``: manifest sha256 -> path, at least one) is
    on disk with that sha256, is a version-2 TFM-C CE kernel, and carries
    the record's build-record sha256, opt-in and build. ``_compatibility``
    then links these kernels with the TFM-B exports of a gates_v2 record
    through the common clean-base reference."""
    p = Path(path)
    mpath = p / 'manifest.json' if p.is_dir() else p
    rec = CheckRecord({'kind': 'build_link', 'path': str(mpath)})
    m = manifest
    if m is None:
        try:
            m = _read_json(mpath)
        except TFMDataError as exc:
            rec.add('build_link_present', False, detail=str(exc))
            rec.raise_if_refused(str(mpath))
    base = mpath.parent
    got = readers.sha256_file(mpath)
    rec.add('build_link_pinned', bool(sha256) and got == sha256,
            values={'sha256': got, 'pin': sha256},
            detail='' if got == sha256 else 'build link sha256 differs from its pin (or no pin)')
    kind, phase = str(m.get('kind', '')), str(m.get('phase', ''))
    ok_kind = kind == BUILD_LINK_KIND and phase == BUILD_LINK_PHASE
    rec.add('build_link_kind', ok_kind, values={'kind': kind, 'phase': phase},
            detail='' if ok_kind else f'not a {BUILD_LINK_KIND!r} record of {BUILD_LINK_PHASE}')
    b = m.get('build') if isinstance(m.get('build'), dict) else {}
    build = (b.get('libopenmc_sha256'), b.get('commit_printed'))
    exe = b.get('executable_sha256')
    ok_build = all(isinstance(x, str) and x for x in (*build, exe))
    rec.add('build_link_build', ok_build, values=b,
            detail='' if ok_build else 'build {libopenmc_sha256, commit_printed, '
                                       'executable_sha256} incomplete')
    # the build record
    br = m.get('build_record') if isinstance(m.get('build_record'), dict) else {}
    notes, vals = [], {'recorded': br, 'required_sha256': BUILD_LINK_BUILD_RECORD_SHA256}
    if br.get('sha256') != BUILD_LINK_BUILD_RECORD_SHA256:
        notes.append(f'build record sha256 {br.get("sha256")} is not the build of record '
                     f'{BUILD_LINK_BUILD_RECORD_SHA256}')
    bp = _locate(str(br['path']), base) if br.get('path') else None
    present = bp is not None and bp.is_file()
    vals['present'] = present
    if present:
        bsha = readers.sha256_file(bp)
        vals['sha256'] = bsha
        if bsha != br.get('sha256'):
            notes.append(f'build record {bp} sha256 {bsha} differs from the recorded '
                         f'{br.get("sha256")}')
        else:
            try:
                bj = _read_json(bp)
                s = bj.get('sha256') if isinstance(bj.get('sha256'), dict) else {}
                named = (s.get('prefix_lib'), bj.get('branch_head'), s.get('prefix_bin'))
                vals['names_build'] = list(named)
                if named != (*build, exe):
                    notes.append(f'the build record names the build {named}, the record '
                                 f'{(*build, exe)}')
            except TFMDataError as exc:
                notes.append(str(exc))
    if notes:
        rec.add('build_link_build_record', False, values=vals, detail='; '.join(notes))
    elif not present:
        rec.add('build_link_build_record', False, values=vals, refusal=False,
                detail='build record not on disk: its contents were not checked against the '
                       'build')
    else:
        rec.add('build_link_build_record', True, values=vals)
    # the D3 neutrality manifest
    nt = m.get('neutrality') if isinstance(m.get('neutrality'), dict) else {}
    ref, nvals = _neutrality_reference(
        rec, {'manifest': {'path': nt.get('path'), 'sha256': nt.get('sha256')}},
        [build] if ok_build else [], base)
    _, nm, why = _file_json(nt.get('path'), base, nt.get('sha256'))
    notes = []
    if nt.get('pass') is not True:
        notes.append('the record does not say the neutrality passed')
    if nm is None:
        notes.append(f'neutrality manifest: {why}')
    else:
        bn = nm.get('binary') if isinstance(nm.get('binary'), dict) else {}
        mc = _COMMIT_RE.search(str(bn.get('openmc_v_output') or ''))
        checks = {'kind': nm.get('kind') == BUILD_LINK_NEUTRALITY_KIND,
                  'pass': nm.get('pass') is True,
                  'libopenmc_sha256': bn.get('libopenmc_sha256') == build[0],
                  'executable_sha256': bn.get('executable_sha256') == exe,
                  'build_record_sha256': bn.get('build_record_sha256') == br.get('sha256'),
                  'commit_printed': mc is not None and isinstance(build[1], str)
                  and mc.group(1).lower() == build[1].lower()}
        notes += [f'neutrality manifest {k} differs from the record' for k, v in checks.items()
                  if not v]
    recorded_ref = _get(m, 'reference_clean_base', 'statepoint_sha256')
    if recorded_ref != BUILD_LINK_CLEAN_BASE_SHA256 or ref != BUILD_LINK_CLEAN_BASE_SHA256:
        notes.append(f'the clean-base reference (record {recorded_ref}, neutrality manifest '
                     f'{ref}) is not {BUILD_LINK_CLEAN_BASE_SHA256}')
    rec.add('build_link_neutrality', not notes,
            values={'recorded': nt, 'reference_recorded': recorded_ref, 'reference': ref,
                    'required_reference': BUILD_LINK_CLEAN_BASE_SHA256},
            detail='; '.join(notes))
    # the D4 convention record
    cv = m.get('convention') if isinstance(m.get('convention'), dict) else {}
    _, cm, why = _file_json(cv.get('path'), base, cv.get('sha256'))
    notes = []
    if cv.get('verdict') != BUILD_LINK_VERDICT:
        notes.append(f'recorded verdict {cv.get("verdict")!r} is not {BUILD_LINK_VERDICT!r}')
    if cm is None:
        notes.append(f'convention record: {why}')
    else:
        if cm.get('kind') != BUILD_LINK_CONVENTION_KIND:
            notes.append(f'convention record kind {cm.get("kind")!r}')
        if cm.get('verdict') != BUILD_LINK_VERDICT:
            notes.append(f'convention record verdict {cm.get("verdict")!r} is not '
                         f'{BUILD_LINK_VERDICT!r}')
    rec.add('build_link_convention', not notes, values={'recorded': cv},
            detail='; '.join(notes))
    flag = m.get('secondary_birth_inheritance')
    rec.add('build_link_opt_in', isinstance(flag, bool),
            values={'secondary_birth_inheritance': flag},
            detail='' if isinstance(flag, bool) else 'secondary_birth_inheritance is not a bool')
    # the pinned kernels
    kern = m.get('kernels')
    pinned, notes, per = {}, [], {}
    if not isinstance(kern, dict) or not kern:
        notes.append('the record pins no kernel manifest')
    else:
        for ksha, kpath in kern.items():
            kp, km, why = _file_json(kpath, base, ksha)
            if km is None:
                notes.append(f'kernel {kpath}: {why}')
                continue
            rb = km.get('openmc_run_binary') or {}
            kbr = km.get('build_record') if isinstance(km.get('build_record'), dict) else {}
            kf = km.get('secondary_birth_inheritance')
            row = {'producer': list(readers.producer_key(km)),
                   'build_record': kbr.get('sha256') == br.get('sha256') and bool(kbr),
                   'opt_in': isinstance(kf, bool) and kf is flag,
                   'build': (_get(rb, 'libopenmc', 'sha256'), rb.get('commit_hash_printed'))
                   == build}
            per[ksha] = row
            if readers.producer_key(km) != readers.TFM_C_CE_FIXED_SOURCE_V2.key:
                notes.append(f'kernel {kp}: producer {readers.producer_key(km)} is not '
                             f'{readers.TFM_C_CE_FIXED_SOURCE_V2.key}')
            if not row['build_record']:
                notes.append(f'kernel {kp}: build_record missing or not the record\'s')
            if not row['opt_in']:
                notes.append(f'kernel {kp}: secondary_birth_inheritance {kf!r} is not the '
                             f'record\'s {flag!r}')
            if not row['build']:
                notes.append(f'kernel {kp}: build differs from the record\'s')
            pinned[ksha] = str(kp.parent if kp.name == 'manifest.json' else kp)
    rec.add('build_link_kernels', not notes, values={'n_kernels': len(per), 'kernels': per},
            detail='; '.join(notes))
    rec.subject.update(sha256=got, phase=phase, n_pinned=len(pinned), neutrality_reference=ref)
    rec.raise_if_refused(f'build link {mpath}')
    return GateRecord(mpath, got, phase, kind, {'neutrality': True, 'convention': True}, pinned,
                      [build], rec, neutrality_reference=ref, neutrality_manifest=nvals)


def _compatibility(rec: CheckRecord, datasets: list, gate_records=()) -> None:
    """Deck, cross-section and mesh hashes equal; builds equal or linked."""
    labels = [f'{i}:{d.label}' for i, d in enumerate(datasets)]
    for what, getter in (('deck_sha256', lambda d: d.provenance.get('deck_sha256')),
                         ('cross_sections_sha256',
                          lambda d: d.provenance.get('cross_sections_sha256'))):
        vals = [getter(d) for d in datasets]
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
    if any(d.producer in readers.CYL_PRODUCERS for d in datasets):
        # TASK-20261012-04 P3a (PA7): MSRE exports of different builds are
        # never linked (a gate record covers one named build)
        rec.add('compatibility_build', False,
                values={'mode': 'msre_one_build', 'builds': [list(b) for b in distinct]},
                detail='MSRE exports of more than one build (or an unknown build): '
                       f'{[list(b) for b in distinct]}; a replica set is of one named build')
        return
    # Each input must be pinned by a passing gate record whose neutrality gate
    # covers its build, and the linking records must share one neutrality
    # reference (the clean-base statepoint every covered build reproduced
    # bitwise, read from the verified neutrality manifests): only then are
    # the builds linked to each other, not each to its own reference.
    links, missing, refs = {}, [], {}
    for lab, d in zip(labels, datasets):
        hit = [g for g in gate_records if g.pins(d) and g.covers_build(d.build)]
        links[lab] = [str(g.path) for g in hit]
        refs[lab] = sorted({g.neutrality_reference for g in hit
                            if g.neutrality_reference is not None})
        if not hit or not all(d.build):
            missing.append(lab)
    linked = [lab for lab in labels if lab not in missing]
    common = sorted(set.intersection(*(set(refs[lab]) for lab in linked))) if linked else []
    unreferenced = [lab for lab in linked if not refs[lab]]
    notes = []
    if missing:
        notes.append('builds differ (libopenmc sha256 + printed commit) and these inputs are '
                     f'not pinned by a passing gate record covering their build: {missing}')
    if unreferenced:
        notes.append('the gate records linking these inputs cite no verified neutrality '
                     f'manifest (clean-base reference unknown): {unreferenced}')
    elif linked and not common:
        notes.append('the linking gate records share no neutrality reference (clean-base '
                     f'statepoint sha256 per input: {refs})')
    rec.add('compatibility_build', not notes,
            values={'mode': 'gate_records', 'builds': [list(b) for b in distinct],
                    'links': links, 'unlinked': missing, 'neutrality_references': refs,
                    'common_neutrality_reference': common[0] if len(common) == 1 else common},
            detail='; '.join(notes) if notes else
            'builds differ; each input is pinned by a passing gate record whose neutrality '
            'gate covers its build, and the linking records share the neutrality reference '
            f'(clean-base statepoint sha256) {common}')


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
        # TASK-20261121-03 A1 item 6: pooled exports are distinct when no run seed and no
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
    for g in gate_records:
        rec.info(f'gate_record:{g.path}', {'sha256': g.sha256, 'phase': g.phase})
    rec.raise_if_refused('replica set')
    return rec


def require_kinetics(ds: TFMDataset, *, allow_typeblind: bool = False) -> None:
    """Refuse an artifact as a kinetics-operator source: TFM-A and
    fixed-source kernels (no eigenvalue time moments) always; type-blind
    exports (TFM-B P2) unless allow_typeblind."""
    p = ds.producer
    rec = CheckRecord({'kind': 'kinetics_eligibility', 'artifact': ds.label})
    if not p.time_moments:
        rec.add('kinetics_eligibility', False, detail=f'{p.label}: no time moments; kinetics '
                'needs lifetime-moment tallies (TFM-A is static products only)')
    elif p.role != 'eigenvalue':
        rec.add('kinetics_eligibility', False, detail=f'{p.label}: a fixed-source kernel is '
                'not an operator source')
    elif not p.born_type and not allow_typeblind:
        rec.add('kinetics_eligibility', False, detail=f'{p.label}: {TYPEBLIND_NOTE}')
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
    # TASK-20261121-03 P1c: 'prompt' = the kernel applies to the prompt-born group only;
    # support_mask: the common support (n, n) of a kernel set (support 'common', SD-1)
    born: str | None = None
    support_mask: np.ndarray | None = None

    @property
    def is_kernel_set(self) -> bool:
        return bool(self.members)

    def set_options(self, *, born=None, support_mask=None) -> 'KernelBinding':
        """Set the P1c options on this binding and every member binding."""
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
    """TASK-20261121-03 P1c (support 'common', SD-1): the elements sampled by every kernel
    of a set (logical AND of :func:`kernel_support`)."""
    kernels = list(kernels)
    if not kernels:
        raise ValueError('common support of no kernels')
    out = kernel_support(kernels[0], mesh)
    for k in kernels[1:]:
        out = out & kernel_support(k, mesh)
    return out


def _tk_named_build(rec: CheckRecord, kernels: list, replicas: list) -> None:
    """TFM-MSRE P10 kernels (card A4.1): every kernel's ``build_name`` is one
    of :data:`readers.TFM_MSRE_TK_BUILDS` and equals every replica's (an MSRE
    eigen export, ``build_name`` absent read as ``p7b2``); no build link. Adds
    the check ``msre_named_build`` only when a kernel is a P10 kernel."""
    tk = [k for k in kernels if k.producer in readers.TK_PRODUCERS]
    if not tk:
        return
    kn = {k.label: k.manifest.get('build_name') for k in kernels}
    rn = {r.label: (r.manifest.get('build_name', readers.TFM_MSRE_DEFAULT_BUILD)
                    if r.producer in readers.CYL_PRODUCERS else None) for r in replicas}
    notes = []
    bad_k = [lab for lab, n in kn.items() if n not in readers.TFM_MSRE_TK_BUILDS]
    if bad_k:
        notes.append(f'kernels not of a P10 build {list(readers.TFM_MSRE_TK_BUILDS)}: {bad_k}')
    if len(kernels) != len(tk):
        notes.append('a P10 kernel bound beside kernels of another producer')
    not_msre = [lab for lab, n in rn.items() if n is None]
    if not_msre:
        notes.append(f'replicas that are not MSRE eigen exports: {not_msre}')
    names = set(kn.values()) | {n for n in rn.values() if n is not None}
    if len(names) > 1:
        notes.append(f'build names differ: kernels {kn}, replicas {rn}')
    rec.add('msre_named_build', not notes, values={'kernels': kn, 'replicas': rn},
            detail='; '.join(notes))


def bind_fixed_source(kernel: TFMDataset, replicas: list, *, gate_records=(),
                      mesh: str = 'A') -> KernelBinding:
    """Bind a fixed-source kernel to eigenvalue replicas.

    Refused unless: the kernel validated (sha equal to ``kernel_export``,
    containment and sum A = M0 to 1e-12); the replicas are eigenvalue exports
    with time moments on the same mesh (equal mesh hash) and distinct labels
    (the per-replica masks and shares are keyed by label); deck and cross
    sections agree; builds are equal or linked by pinned passing gate records
    (a TFM-MSRE P10 kernel: ``msre_named_build``, its build name equal to every
    replica's, no link); and in every replica the share of production in elements with replica
    production but no fixed-source tally is <= 1e-3. Those elements use the
    ``two_moment`` kernel from the eigenvalue moments (P2a), never a constant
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
    # e.g. a copy, or P3 analysis_run/ and reprov/ eig_seed1) would collide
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
                    'kernel_export_sha256': _get(kernel.manifest, 'kernel_export', 'sha256'),
                    'containment': kc.checks.get('kernel_containment', {}).get('values')},
            detail='' if ok_k else f'kernel refused by its own checks {kc.refusals} or its '
                                   'integrity/containment did not pass')
    if not ok_kind:
        rec.raise_if_refused('fixed-source binding')
    _inputs_validated(rec, list(replicas))
    _tk_named_build(rec, [kernel], list(replicas))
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
    worst = max(shares.values())
    rec.add('no_kernel_share', worst <= NO_KERNEL_SHARE_MAX,
            values={'share': shares, 'n_elements': counts, 'max': worst,
                    'definition': 'sum of replica M0[d, b] over elements with M0 > 0 but no '
                                  'fixed-source M0, over sum(M0) (mesh elements (dest, born))',
                    'fixed_source_elements_without_replica_production': extra},
            limits={'max': NO_KERNEL_SHARE_MAX},
            detail='' if worst <= NO_KERNEL_SHARE_MAX else
            f'production share without a fixed-source kernel {worst:.3g} > {NO_KERNEL_SHARE_MAX}')
    rec.info('no_kernel_fallback', {'policy': 'two_moment kernel from the eigenvalue moments '
                                              '(P2a); never a constant default',
                                    'k_omega_sensitivity_to_exponential': 'not measured: needs '
                                    'the kinetics operator (msrnoise.tfm.'
                                    'record_fallback_sensitivity)'})
    rec.raise_if_refused('fixed-source binding')
    return out


# ------------------------------------------------- fixed-source kernel sets (P7b3)

class PooledKernel:
    """The pooled kernel of a fixed-source kernel replica set (TFM-C P7b3,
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


def _kernel_run_info(ds) -> dict | None:
    """The kernel run's run_info, re-read and verified by its manifest
    sha256 (None when not recorded, missing, different or unreadable)."""
    ri = ds.manifest.get('run_info') if isinstance(ds.manifest, dict) else None
    path, sha = _get(ri, 'path'), _get(ri, 'sha256')
    if not path or not sha or not Path(path).is_file():
        return None
    p = Path(path)
    if readers.sha256_file(p) != sha:
        return None
    try:
        info = json.loads(p.read_text())
    except ValueError:
        return None
    return info if isinstance(info, dict) else None


def _kernel_inputs_sha256(ds) -> dict:
    """{run input: sha256} of a fixed-source kernel run: the manifest's
    ``run_inputs_sha256`` (TFM-C kernels), else the verified run_info's
    ``inputs_sha256`` and ``extra_inputs_sha256`` (TFM-B P2: source.h5)."""
    out = {}
    info = _kernel_run_info(ds)
    if info is not None:
        for key in ('extra_inputs_sha256', 'inputs_sha256'):
            if isinstance(info.get(key), dict):
                out.update(info[key])
    if isinstance(ds.manifest.get('run_inputs_sha256'), dict):
        out.update(ds.manifest['run_inputs_sha256'])
    return out


def _kernel_source_sha256(ds, inputs: dict):
    """sha256 of the kernel run's source file (``source_file.sha256``, else the
    run's ``source.h5`` input sha256); None when unknown."""
    return _get(ds.manifest, 'source_file', 'sha256') or inputs.get('source.h5')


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
    """TASK-20261121-03 P5t (owner OQ-55): the ``kernel_set_source`` check of a set of
    kernels on independent sources: A1 every kernel's source sha256 is known and equals
    its pin; A2 the pins name exactly the set's kernel ids and are pairwise different."""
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
    """TASK-20261121-03 P5t (owner OQ-55): ``kernel_set_same_runs``, a cross-mesh set on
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
        psrc = _kernel_source_sha256(p, _kernel_inputs_sha256(p))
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
    """Bind a fixed-source kernel replica set to eigenvalue replicas (TFM-C
    P7b3, owner decisions 2026-10-06 (2)-(4)).

    Refused (TFMDataError) unless:

    * ``kernel_set_inputs``: at least 2 kernels, each a fixed-source kernel
      on ``mesh``; the replicas eigenvalue exports with time moments on the
      mesh; kernel and replica labels unique;
    * ``kernels_validated``: every kernel passes the P1 kernel checks on its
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
      sections, mesh; builds equal or linked by pinned gate records; TFM-MSRE
      P10 kernels: ``msre_named_build``), as :func:`bind_fixed_source`;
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
    share_refusal (TASK-20261121-03 P1c): False records the pooled
    ``no_kernel_share`` as a warning instead of refusing it (the
    leave-one-out and half pools of the jackknife kernel term, judged like
    the members).

    sources (TASK-20261121-03 P5t, owner OQ-55): 'shared' (default; the check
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
                    'kernel_export_sha256': _get(k.manifest, 'kernel_export', 'sha256'),
                    'containment': kc.checks.get('kernel_containment', {}).get('values'),
                    'validated': ok}
        if not ok:
            bad.append(kid)
    rec.add('kernels_validated', not bad, values={'per_kernel': per},
            detail='' if not bad else f'kernels refused by their own checks or whose '
                                      f'integrity/containment did not pass: {bad}')
    inputs = {kid: _kernel_inputs_sha256(k) for kid, k in zip(ids, kernels)}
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
    src_vals = {kid: _kernel_source_sha256(k, inputs[kid]) for kid, k in zip(ids, kernels)}
    if sources == 'independent':        # TASK-20261121-03 P5t (OQ-55)
        _independent_sources(rec, src_vals, source_pins)
        if same_runs is not None:
            _same_runs(rec, ids, kernels, src_vals, same_runs)
    else:
        _one_value(rec, 'kernel_set_source', src_vals, 'source.h5 sha256')
    _one_value(rec, 'kernel_set_build',
               {kid: (list(k.build) if all(k.build) else None) for kid, k in zip(ids, kernels)},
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
    _tk_named_build(rec, kernels, replicas)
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
            cn.append(f'{what}: moment containment violated by {v["worst_violation_rel"]:.3g}')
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
        mrec.info('no_kernel_share', {'share': ms, 'n_elements': mc, 'max': max(ms.values()),
                                      'fixed_source_elements_without_replica_production': mx},
                  'this kernel\'s own support: recorded, not refused (the set is judged on '
                  'the pooled support)')
        out.members.append(KernelBinding(k, replicas, mrec, mm, ms))
        per_kernel[kid] = {'share': ms, 'n_elements': mc, 'max': max(ms.values())}
    worst = max(shares.values())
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
    rec.info('no_kernel_fallback', {'policy': 'two_moment kernel from the eigenvalue moments '
                                              '(P2a); never a constant default',
                                    'k_omega_sensitivity_to_exponential': 'not measured: needs '
                                    'the kinetics operator (msrnoise.tfm.'
                                    'record_fallback_sensitivity)'})
    rec.raise_if_refused('fixed-source kernel set')
    return out


# ---------------------------------- delayed-column kernel sets (TASK-20261012-04 P7b)

DC_BINDING_KIND = 'delayed_column_binding'
DC_PER_BIRTH = ('array[..., b] / source_share[b] on the source bins of the kernel (0 '
                'elsewhere)')
DC_POOLED = ('per born bin, the per-birth arrays of the kernels averaged with the weights '
             'born_histories (equal histories: the plain mean, summed in set order); std '
             'sqrt(sum_k w_k^2 std_k^2) (independent runs)')
DC_AGGREGATION = ('a mesh other than the source mesh (C1): the V_salt_eq-weighted aggregation of '
                  'the source-mesh (C2) per-birth columns and moments over the fueled source '
                  'bins of each coarse born bin (weights V_salt_eq[b] / sum over the coarse bin\'s '
                  'source bins; V_salt_eq = the kernel\'s salt_eq_volume_cm3, V11 + phi_32 V32 '
                  'of the volume record it pins), destinations summed by nesting (owner Q33)')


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
    """A delayed-column kernel set (TFM-MSRE P7 D10 kernels) bound to
    TFM-MSRE eigenvalue replicas on one mesh (:func:`bind_delayed_columns`).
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

    @property
    def is_kernel_set(self) -> bool:
        return len(self.kernels) >= 2

    def describe(self) -> dict:
        return {'kind': 'delayed-column kernel set', 'set_id': self.set_id, 'mesh': self.mesh,
                'kernel_ids': list(self.ids), 'kernels': [k.label for k in self.kernels],
                'npz_sha256': [(k.files.get('npz') or {}).get('sha256') for k in self.kernels],
                'n_bins_with_column': int(self.columns.bins.size),
                'per_birth': DC_PER_BIRTH, 'pooled': DC_POOLED,
                'aggregation': (None if self.mesh == readers.TFM_MSRE_DC_SOURCE_MESH
                                else DC_AGGREGATION)}


def _dc_build_of(m: dict) -> tuple:
    """(name, three values) of a TFM-MSRE manifest's build: ``build_name``
    (absent: the default) and the run binary's executable and libopenmc
    sha256 and printed commit."""
    name = m.get('build_name', readers.TFM_MSRE_DEFAULT_BUILD)
    rb = m.get('openmc_run_binary') or {}
    return name, {'executable_sha256': rb.get('sha256'),
                  'libopenmc_sha256': _get(rb, 'libopenmc', 'sha256'),
                  'commit_hash_printed': rb.get('commit_hash_printed')}


def _dc_terms_geometry(m: dict) -> list:
    """The source table's terms without their strengths (bin, material,
    edges), in table order."""
    return [{k: t.get(k) for k in ('bin', 'material', 'r_lo', 'r_hi', 'z_lo', 'z_hi')}
            for t in (_get(m, 'source', 'terms') or [])]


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
    aggregated onto a coarser mesh (:data:`DC_AGGREGATION`)."""
    from .operator import DelayedColumns
    c = np.stack([aggregate_per_birth(cols.columns[i], nm, n_coarse, weights)
                  for i in range(cols.columns.shape[0])])
    mom = np.stack([aggregate_per_birth(cols.moments[i], nm, n_coarse, weights)
                    for i in range(cols.moments.shape[0])])
    tot = aggregate_per_birth(cols.total_moments, nm, n_coarse, weights)
    return DelayedColumns(c, mom, tot, bins, label=label, record=record)


def bind_delayed_columns(kernels: list, replicas: list, *, mesh: str, ids=None,
                         set_id=None) -> DelayedColumnBinding:
    """Bind a delayed-column kernel set (TFM-MSRE P7 D10 kernels, one or
    more independent runs) to TFM-MSRE eigenvalue replicas on ``mesh`` (card
    TASK-20261012-04 P7b, W3).

    Refused (TFMDataError) unless (W3.4):

    * ``delayed_columns_inputs``: at least one kernel, each a validated D10
      kernel (:data:`readers.DC_PRODUCERS`, not refused by its own checks)
      holding ``mesh`` and the source mesh; the replicas validated TFM-MSRE
      eigenvalue exports (:data:`readers.CYL_PRODUCERS`; a solid-fuel export
      is refused) on ``mesh``; ids and labels unique;
    * ``delayed_columns_mesh`` (a): every kernel's descriptor of ``mesh``
      (type, edges, origin, dims; :attr:`CylindricalMesh.sha256`) equals every
      replica's, and ``mesh`` is nested in the kernel's source mesh;
    * ``delayed_columns_build`` (b): every kernel and replica names a build of
      :data:`readers.TFM_MSRE_BUILDS` whose three values its run binary
      carries, and all name the same build;
    * ``delayed_columns_opt_in`` (c): every kernel's run has the
      birth-inheritance opt-in (``secondary_birth_inheritance`` True and the
      state-point attribute on);
    * ``delayed_columns_families`` (d): the kernels' family count is the
      replicas';
    * ``delayed_columns_coverage`` (e): every bin with eigen delayed-born
      births (delayed production landing in it) in any replica has a column;
    * ``delayed_columns_data`` (f): deck, cross-section index and volume
      record (json and npz) sha256 equal the replicas';
    * ``delayed_columns_independence`` (g, two or more kernels): distinct
      seeds and state-point sha256; equal source tables (bins, materials,
      edges in table order; strengths too unless a kernel records a DC3
      merge), energy arrays, tally layouts (producer, fields, tallies.xml
      sha256) and budgets other than the seed.

    The pooled per-birth arrays (:data:`DC_PER_BIRTH`, :data:`DC_POOLED`)
    give ``columns`` on the source mesh; on another mesh (C1) the
    V_salt_eq-weighted aggregation (:data:`DC_AGGREGATION`). With two or
    more kernels ``member_columns`` holds each kernel's own columns (the
    kernel term). ids: the kernels' case ids (default their labels)."""
    kernels, replicas = list(kernels), list(replicas)
    ids = [k.label for k in kernels] if ids is None else list(ids)
    src_mesh = readers.TFM_MSRE_DC_SOURCE_MESH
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
             if k.producer not in readers.DC_PRODUCERS or k.checks.refused
             or mesh not in k.meshes or src_mesh not in k.meshes]
    if bad_k:
        notes.append(f'not validated TFM-MSRE delayed-column kernels on meshes {mesh} and '
                     f'{src_mesh}: {bad_k}')
    solid = [r.label for r in replicas if r.producer not in readers.CYL_PRODUCERS]
    if solid:
        notes.append(f'delayed columns need fuel-salt (TFM-MSRE eigenvalue) exports; refused on '
                     f'{solid}')
    if not replicas or any(r.checks.refused or mesh not in r.meshes for r in replicas):
        notes.append(f'need validated replicas on mesh {mesh}')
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
    # (b) the build
    builds = {kid: _dc_build_of(k.manifest) for kid, k in zip(ids, kernels)}
    rbuilds = {r.label: _dc_build_of(r.manifest) for r in replicas}
    bn = []
    for who, (name, vals) in list(builds.items()) + list(rbuilds.items()):
        entry = readers.TFM_MSRE_BUILDS.get(name) if isinstance(name, str) else None
        if entry is None:
            bn.append(f'{who}: unknown build name {name!r} (named builds '
                      f'{sorted(readers.TFM_MSRE_BUILDS)})')
        elif vals != entry['build']:
            bn.append(f'{who}: run binary {vals} is not the build {name!r} {entry["build"]}')
    allb = {json.dumps(b, sort_keys=True) for b in list(builds.values()) + list(rbuilds.values())}
    if len(allb) > 1:
        bn.append('the kernels and the exports are not of one named build (name and three '
                  'values): ' + json.dumps({**{k: v[0] for k, v in builds.items()},
                                             **{k: v[0] for k, v in rbuilds.items()}}))
    rec.add('delayed_columns_build', not bn,
            values={'kernels': {k: {'name': v[0], **v[1]} for k, v in builds.items()},
                    'replicas': {k: {'name': v[0], **v[1]} for k, v in rbuilds.items()}},
            detail='; '.join(bn))
    # (c) the opt-in
    opt = {}
    for kid, k in zip(ids, kernels):
        attr = k.manifest.get('statepoint_opt_in_attribute')
        val = attr.get('value') if isinstance(attr, dict) else None
        opt[kid] = {'secondary_birth_inheritance': k.manifest.get('secondary_birth_inheritance'),
                    'statepoint_attribute': val}
    no = [kid for kid, v in opt.items()
          if v['secondary_birth_inheritance'] is not True
          or not (isinstance(v['statepoint_attribute'], int)
                  and not isinstance(v['statepoint_attribute'], bool)
                  and v['statepoint_attribute'] > 0)]
    rec.add('delayed_columns_opt_in', not no, values=opt,
            detail='' if not no else f'kernels whose run lacks the birth-inheritance opt-in '
                                     f'(settings line or state-point attribute): {no}')
    # (d) families
    fam = {kid: k.n_families for kid, k in zip(ids, kernels)}
    rfam = {r.label: r.n_families for r in replicas}
    ok = len(set(fam.values()) | set(rfam.values())) == 1
    rec.add('delayed_columns_families', ok, values={'kernels': fam, 'replicas': rfam},
            detail='' if ok else 'the kernels\' delayed family count differs from the exports\'')
    # (f) deck, cross sections, volume record
    def data_of(m):
        vr = m.get('volume_record') or {}
        return {'deck_sha256': m.get('deck_sha256'),
                'cross_sections_sha256': _get(m, 'cross_sections', 'sha256'),
                'volume_record_sha256': vr.get('sha256'),
                'volume_record_npz_sha256': _get(vr, 'npz', 'sha256')}
    dk = {kid: data_of(k.manifest) for kid, k in zip(ids, kernels)}
    dr = {r.label: data_of(r.manifest) for r in replicas}
    ref = next(iter(dr.values()))
    dn = [f'{who}: {key} {val[key]} differs from the exports\' {ref[key]}'
          for who, val in list(dk.items()) + list(dr.items()) for key in ref
          if val[key] != ref[key] or val[key] is None]
    rec.add('delayed_columns_data', not dn, values={'kernels': dk, 'replicas': dr},
            detail='; '.join(dn[:6]))
    # (g) independence of the kernels
    if len(kernels) >= 2:
        gn = []
        for what, vals in (('seeds', {kid: k.seed for kid, k in zip(ids, kernels)}),
                           ('statepoint sha256',
                            {kid: k.statepoint_sha256 for kid, k in zip(ids, kernels)})):
            v = list(vals.values())
            if any(x is None for x in v) or len(set(v)) != len(v):
                gn.append(f'{what} not distinct (or unknown): {vals}')
        merged = any(isinstance(k.manifest.get('merge'), dict) for k in kernels)
        geo = {kid: _dc_terms_geometry(k.manifest) for kid, k in zip(ids, kernels)}
        if len({json.dumps(v, sort_keys=True) for v in geo.values()}) != 1:
            gn.append('the source tables differ (bins, materials or edges)')
        tab = {kid: _get(k.manifest, 'source', 'table_sha256') for kid, k in zip(ids, kernels)}
        if not merged and (len(set(tab.values())) != 1 or None in tab.values()):
            gn.append(f'the source tables differ in their strengths (no DC3 merge recorded): '
                      f'{tab}')
        en = {kid: _get(k.manifest, 'source', 'energy_sha256') for kid, k in zip(ids, kernels)}
        if len(set(en.values())) != 1 or None in en.values():
            gn.append(f'the source energy arrays differ: {en}')
        lay = {kid: {'producer': list(k.producer.key), 'fields': _field_layout(k),
                     'tallies_xml_sha256': (k.manifest.get('run_inputs_sha256') or {}).get(
                         'tallies.xml')} for kid, k in zip(ids, kernels)}
        if len({json.dumps(v, sort_keys=True) for v in lay.values()}) != 1 or \
                any(v['tallies_xml_sha256'] is None for v in lay.values()):
            gn.append('the tally layouts differ (producer, fields or tallies.xml sha256)')
        bud = {kid: {key: v for key, v in (k.provenance.get('budget') or {}).items()
                     if key != 'seed'} for kid, k in zip(ids, kernels)}
        if len({json.dumps(v, sort_keys=True) for v in bud.values()}) != 1:
            gn.append(f'the budgets differ other than the seed: {bud}')
        rec.add('delayed_columns_independence', not gn,
                values={'table_sha256': tab, 'energy_sha256': en, 'budget': bud,
                        'merged': merged, 'tallies_xml_sha256': {k: v['tallies_xml_sha256']
                                                                 for k, v in lay.items()}},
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
        arec = dict(srec, aggregation=DC_AGGREGATION, source_mesh=src_mesh)
        cols = _dc_aggregate(cols2, nm, nc, w, bins_m, label=lab, record=arec)
        members = [_dc_aggregate(mc, nm, nc, w, bins_m, label=f'{lab}:{kid}',
                                 record=dict(arec, kernel_id=kid))
                   for kid, mc in zip(ids, members2)]
        hist_m = np.stack([np.asarray(k.load('born_histories', mesh, VALUE), dtype=float)
                           for k in kernels]).sum(axis=0)
        rel_m = None
        rec.info('delayed_columns_aggregation', {'source_mesh': src_mesh, 'mesh': mesh,
                                                 'n_source_bins': int(bins2.size),
                                                 'n_bins': int(bins_m.size)}, DC_AGGREGATION)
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
                                rel_m)


# ======================================================================== CLI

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
    run every P1 check, write ``check_record.json`` and ``manifest.json``
    (last) into a fresh directory. Exit 0 when nothing is refused, 2 on any
    refusal or invalid invocation (nothing is written on an invalid
    invocation: a malformed ``--pin`` / ``--gate-record``, a pin naming no
    artifact, or ``--compare-h5`` without h5py), and 2 on any other error
    after argument parsing, an unexpected exception included (stderr
    ``python -m msrnoise.tfm: error: <Type>: <message>``; no
    ``manifest.json`` is written)."""
    ap = argparse.ArgumentParser(prog='python -m msrnoise.tfm',
                                 description='TFM-C P1 refusal checks of TFM-A/B exports')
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
                         'mesh (A for TFM-B, its mesh_key for the TFM-C MG kernels)')
    ap.add_argument('--gate-record', action='append', default=[], metavar='MANIFEST=SHA256',
                    help='pinned TFM-B gate record for build linkage (repeatable)')
    ap.add_argument('--cluster-build-record', metavar='FILE',
                    help='the redacted build record of the cluster build of record (its '
                         'sha256 is pinned in the package): required to bind a '
                         '--fixed-source kernel of that build (a CE version-2 kernel whose '
                         'manifest build_record is null); refused (exit 2, check record '
                         'written) when no opened kernel is one')
    args = ap.parse_args(argv)
    try:
        return _check_cli(args, argv)
    except Exception as exc:              # noqa: BLE001 - the documented exits are 0 and 2
        _cli_print(f'python -m msrnoise.tfm: error: {type(exc).__name__}: {exc}',
                   _necluster_arguments(args))
        return 2


def _check_cli(args, argv) -> int:
    """The body of :func:`main` after argument parsing. Any exception it
    raises becomes exit 2 in :func:`main`, before ``manifest.json`` (written
    last) exists. When an argument names a necluster subject
    (:func:`_necluster_arguments`, refused subjects included) or an opened
    artifact does, the check record and the lines printed on stderr carry
    the account home and account name as ``~``."""
    necluster = _necluster_arguments(args)
    out = Path(args.output_dir)
    names = ('check_record.json', 'manifest.json')
    if any((out / n).exists() for n in names):
        _cli_print(f'{out}: outputs exist (append-only)', necluster)
        return 2
    targets = list(args.artifacts) + ([args.fixed_source] if args.fixed_source else [])
    try:
        pins = _resolve_pins(args.pin, targets)
        gate_items = [_split_pinned(item, '--gate-record') for item in args.gate_record]
    except ValueError as exc:
        _cli_print(f'python -m msrnoise.tfm: error: {exc}', necluster)
        return 2
    if args.compare_h5:
        try:
            readers._h5py()
        except ImportError as exc:
            _cli_print(f'python -m msrnoise.tfm: error: --compare-h5: {exc}', necluster)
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
            result['replica_set'] = exc.record.to_dict()
    if args.fixed_source:
        try:
            kern = open_artifact(args.fixed_source, pin=pins.get(artifact_key(args.fixed_source)),
                                 cluster_build_record=args.cluster_build_record)
            result['fixed_source_kernel'] = dict(kern.checks.to_dict(), dataset=kern.describe())
            b = bind_fixed_source(kern, datasets, gate_records=gates,
                                  mesh=readers.fixed_source_mesh(kern.producer, kern.manifest))
            result['fixed_source_binding'] = b.record.to_dict()
        except TFMDataError as exc:
            refused = True
            result['fixed_source_binding'] = exc.record.to_dict() if exc.record is not None \
                else {'error': str(exc)}
    if args.cluster_build_record is not None:     # TASK-20261121-03 P4t: only when given
        used = bool(args.fixed_source) and takes_cluster_path(args.fixed_source)
        entry = {'path': str(args.cluster_build_record), 'used': used}
        if not used:
            refused = True
            entry['detail'] = ('--cluster-build-record is supplied, but no opened kernel takes '
                               'the cluster path (a --fixed-source CE version-2 kernel whose '
                               'manifest build_record is null)')
        result['cluster_build_record'] = entry
    result['refused'] = refused
    result['peak_rss_bytes'] = _rss_bytes()
    result['wall_time_s'] = time.time() - t0
    result['threads'] = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                        'MKL_NUM_THREADS')}
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_jsonable(result), indent=1, sort_keys=False, allow_nan=False) + '\n'
    if necluster or _necluster_subjects(datasets):
        text, _ident = scrub_necluster_identity(text)
        if not text.endswith('\n'):
            text += '\n'
    _write_atomic(out / 'check_record.json', text)
    man = {'kind': 'tfm-c p1 check record', 'refused': refused,
           'check_record_sha256': readers.sha256_file(out / 'check_record.json'),
           'generation_date': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    _write_atomic(out / 'manifest.json', json.dumps(man, indent=1) + '\n')
    return 2 if refused else 0

