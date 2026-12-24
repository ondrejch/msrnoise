"""Producer registry and low-level readers of the TFM-A/B exports (TFM-C P1).

A producer is identified by the triple ``(phase, kind,
artifact_schema_version)`` of its manifest, because the TFM-B P2 and P3
exporters both write schema version 1 (and TFM-A writes no ``kind``).
Registered producers:

================================================  ==============================================
key                                               artifact
================================================  ==============================================
``('TFM-A', None, 2)``                            ``tools/tfm_a.py export`` (static products only)
``('TFM-B P2', 'eigenvalue export', 1)``          ``tools/tfm_b.py export`` (lifetime moments)
``('TFM-B P3', 'eigenvalue export', 1)``          ``tools/tfm_b_p3.py export`` (born types)
``('TFM-B P2', 'fixed-source check', 1)``         ``tools/tfm_b.py fixed-source-check analyze``
``('TFM-C P6', 'mg eigenvalue export', 1)``       ``tools/tfm_c.py mg-export`` (MG, born types)
``('TFM-C P6', 'mg fixed-source kernel', 1)``     ``tools/tfm_c.py mg-fixed-source export``
``('TFM-C P7', 'ce fixed-source kernel', 1)``     ``tools/tfm_c.py fixed-source export`` (CE)
``('TFM-MSRE P2', 'ce eigenvalue export', 1)``    ``tools/tfm_msre.py eigen export`` (MSRE, CE)
``('TFM-MSRE P7', 'ce delayed-column kernel', 1)``  ``tools/tfm_msre.py delayed-columns export``
``('TFM-MSRE P10', 'ce fixed-source kernel', 1)``  ``tools/tfm_msre.py time-kernels export``
================================================  ==============================================

The TFM-MSRE P2 continuous-energy (CE) eigenvalue export (card
TASK-20261012-04 P2) is the MG export's layout on cylindrical meshes: any
number of meshes keyed ``[A-Z][A-Z0-9]{0,7}`` (C1, C2) with the npz key
prefix ``'<key>_'``, each a :class:`~msrnoise.tfm.layout.CylindricalMesh`
(manifest descriptor ``type: cylindrical`` with its r, phi and z edges, the
origin and the flat-index text :data:`~msrnoise.tfm.layout.CYL_FLAT_INDEX`);
6 delayed families; the IFP tallies of TFM-B and a global collision
nu-fission tally; per mesh the bin volumes, the salt volumes and the fueled
bins of the P1 volume record. It is one of the two named builds of
:data:`TFM_MSRE_BUILDS` (card TASK-20261012-04 P3a), selected by the
manifest's ``build_name`` (absent: ``p7b2``, which covers the P2 exports):
``p7b2``, the P7b2 build of record (its build record and three build
values pinned below), or ``necluster``, the cluster worker build (three
values, no build record; a copy of ``tools/tfm_c.py``'s ``NECLUSTER_BUILD``),
with the cross-section library pinned below and the birth-inheritance
opt-in on.

The TFM-MSRE P7 continuous-energy delayed-column kernel (card
TASK-20261012-04, P7 addendum 2026-10-22, P7a) is one fixed-source run on
deck c2 whose t = 0 source is uniform in the salt of every fueled bin of the
source mesh C2 (one term per bin in material 11 and, in the sample-basket
bins, a second in material 32; equal strength per bin; the energies of the
delayed-born sites of the P3 final banks), with create_fission_neutrons
false and the birth-inheritance opt-in, on the meshes C2 and C1 (prefix
``'<key>_'``, cylindrical descriptors as the P2 export). Its arrays are per
source neutron and joint over (dest, born): ``[MeshBorn, Mesh]`` nu-fission,
prompt-nu-fission and absorption, ``[MeshBorn, Mesh, DelayedGroup]``
delayed-nu-fission, the same with LifetimeMoment(2), ``[MeshBorn]``
nu-fission (the column totals) and the global nu-fission, collision
estimator throughout; per mesh the source share and histories of every born
bin. A per-birth column is ``array[..., b] / source_share[b]``. The run spec
is ``msre_dc_spec.json``; the build is one of :data:`TFM_MSRE_BUILDS`
(``build_name``).

The TFM-MSRE P10 continuous-energy fixed-source time-binned kernel (card
TASK-20261012-04, addendum 2026-11-11, A4) is the TRIGA CE kernel's layout
(unprefixed keys ``A``, ``M``, ``hist_B``, ``global_moments``,
``time_bin_moments_B``, the time edges) on one cylindrical mesh of the MSRE
exports (``mesh_key``, ``C2`` or ``C1``; the cylindrical descriptor of the P2
export, ``mesh_dims`` = (nr, nphi, nz) and ``mesh_origin`` instead of the
regular corners). Its t = 0 source is the union of the final banks of the
five P3 replicas regenerated on the cluster build (``source_file``), with
create_fission_neutrons false and the birth-inheritance opt-in; its run spec
is ``msre_tk_spec.json`` and the build the named build ``necluster`` of
:data:`TFM_MSRE_BUILDS` (:data:`TFM_MSRE_TK_BUILDS`).

TFM-A schema 1 (C-order scrambled inverse velocity) and every unknown triple
are refused with :class:`~msrnoise.tfm.layout.TFMDataError`.

Outside the registry (card TASK-20261202-03 X7): :func:`read_excore_kernel`
reads the X6 MSRE ex-core detector kernel (producer ``excore_kernel_v1`` of
``tools/excore_openmc.py check``, ``excore_kernel.npz`` with its manifest),
pinned by the npz sha256; :mod:`msrnoise.tfm.excore` binds it as a detector.

The TFM-C P7 continuous-energy (CE) fixed-source kernel is the TRIGA
time-binned kernel on one TFM-B mesh (``mesh_key`` ``A`` or ``R1``, the
meshes of the TFM-B P3 exports it binds to), from one fixed-source run whose
t = 0 source is the union of the final banks of TFM-B P3 eigenvalue exports.
Its arrays, layout strings and time edges are those of the TFM-B P2 kernel
(unprefixed keys, as the MG kernel); its run spec is ``tfm_c_ce_spec.json``
and its run tool ``tfm_c fixed-source run``.

The TFM-C P6 multigroup (MG) exports differ from the TFM-B ones in three
ways the registry encodes: any number of meshes, keyed by the campaign
config (``[A-Z][A-Z0-9]{0,7}``, e.g. ``B1``, ``X20``) with the npz key prefix
``'<key>_'`` on every array of that mesh (:func:`mesh_prefix`); C delayed
families from the manifest's ``delayed_families`` (1..8, the OpenMC
``MAX_DELAYED_GROUPS``; :func:`n_families`), so the ``family`` axis has C
positions and ``born_type`` C + 1; and no IFP tallies (OpenMC MG transport
records no IFP lineage). The MG fixed-source kernel carries its mesh key in
``mesh_key`` and the run spec ``tfm_c_mg_spec.json``.

The registry fixes, per producer, the manifest and array file names, the
standard-deviation key suffix, the canonical fields (:class:`FieldSpec`) and
the fixed manifest strings (normalization basis, flat-index text, units,
orientation) that the validator compares. ``h5py`` is imported lazily inside
the HDF5 readers only (the ``[io]`` extra). Nothing here imports ``openmc``
or ``tools/``; the constants below are copies of the strings the exporters
write, so a changed exporter needs a new registry entry.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .layout import (CYL_FLAT_INDEX, FLAT_INDEX, N_FAMILIES, CylindricalMesh, Mesh, TFMDataError,
                     FieldSpec, derived, tally)

# --------------------------------------------------------------- fixed strings
# Copies of the strings the exporters write (tools/tfm_a.py, tools/tfm_b.py,
# tools/tfm_b_p3.py at the commits that produced the 2026-10-02 artifacts).

TFM_A_NORMALIZATION = ('per total source neutron (OpenMC active-batch tally means): M[d, b] is '
                       'joint over birth bin b and destination bin d, not per neutron born in '
                       'b; not per watt')
TFM_A_ORIENTATION = {
    'absorption_matrix': 'rows=destination bin, cols=birth bin',
    'delayed_nu_fission': '(destination, birth, family 1..6 -> axis 0..5)',
    'fission_matrix': 'rows=destination bin, cols=birth bin',
    'flat_mesh_bin_index': FLAT_INDEX,
    'inverse_velocity': "(destination,) flat vector on the matrices' destination axis",
    'inverse_velocity_xyz': "[ix, iy, iz] = inverse_velocity.reshape((nx, ny, nz), order='F')",
    'openmc_tally_order': ('first filter slowest: flat bin b*n + d for [MeshBorn, Mesh], '
                           '(b*n + d)*6 + f for [MeshBorn, Mesh, DelayedGroup], d for [Mesh]; '
                           'n = nx*ny*nz'),
}
TFM_A_GROUP_STRUCTURE = {'delayed_families': 6, 'energy': 'single'}

TFM_B_NORMALIZATION = ('per total source neutron (OpenMC active-batch tally means), joint over '
                       'birth bins: M[d, b] = s_b G[d, b]; fission matrix G = M diag(1/s) on '
                       'bins with s_b > 0, s = rowsum(M0_total)/sum(M0_total)')
TFM_B_P2_ORIENTATION = {
    'delayed_moment': '(moment, dest, born, family 1..6 -> axis 0..5)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'matrices': '(dest, born)',
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'openmc_flat_layout': ('first filter slowest, e.g. ((b*n + d)*6 + f)*3 + m for [MeshBorn, '
                           'Mesh, DelayedGroup, LifetimeMoment]'),
    'r2_nu_fission_rowmom': '(moment, dest): Mesh x LifetimeMoment, summed over all births',
}
TFM_B_UNITS = {
    'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
    'decay-rate': '1/s per source neutron',
    'inverse-velocity': 's per source neutron',
    'mesh coordinates': 'cm',
}
TFM_B_P3_UNITS = dict(TFM_B_UNITS, **{
    'bt_*': 'per total source neutron (base score units)',
    'bt_absorption_mom': 'absorptions x s^m per source neutron',
    'bt_birth_fraction': 'fraction of all births (sum over type and dest = 1)',
    'bt_transfer_nu_fission': 'neutrons produced in dest per type-t birth in born',
})
TFM_B_P3_BORN_TYPE = '0 = prompt-born, 1..6 = born from delayed family i'
TFM_B_P3_P2_ARRAYS = 'as tools/tfm_b.py (moment, dest, born[, family])'
FS_LAYOUT = {
    'A': ('(dest, born, time bin of edges_A_s): nu-fission per source neutron produced in time '
          'bin [t_j, t_j+1) after birth (t = 0 source)'),
    'M': '(moment, dest, born) LifetimeMoment n = 0..2',
    'hist_B': '(time bin of edges_B_s,) global',
    'time_bin_moments_B': '(moment, time bin of edges_B_s)',
}
FS_CONVENTION = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
# tools/tfm_b.py writes the bin-integral sentence (it states what binned_transfer_function
# computes); earlier TFM-B exports carry FS_CONVENTION (a point sample), still accepted.
FS_CONVENTION_BINNED = (
    'exp(+i omega t); F(omega) = sum_j A_j (exp(-i omega t_j) - exp(-i omega t_{j+1})) / '
    '(i omega (t_{j+1} - t_j)) / sum_j A_j; midpoint limit exp(-i omega (t_j + t_{j+1}) / 2) '
    'for |omega (t_{j+1} - t_j)| <= 1e-8')
FS_CONVENTIONS_TFM_B = (FS_CONVENTION, FS_CONVENTION_BINNED)
TFM_B_PREFIX = {'A': '', 'R1': 'r1_', 'R2': 'r2_'}

# Copies of the strings tools/tfm_c.py (TFM-C P6, artifact schema 1) writes.
TFM_C_MG_ORIENTATION = {
    'prefix': "arrays of mesh M carry the npz key prefix 'M_'",
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'delayed_moment': '(moment, dest, born, family 1..C -> axis 0..C-1)',
    'matrices': '(dest, born)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'born_type': '0 = prompt-born, 1..C = born from delayed family i',
    'born_type_arrays': {'bt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_prompt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_delayed_nu_fission': ['born_type', 'dest', 'born', 'family'],
                         'bt_absorption_mom': ['born_type', 'moment', 'dest', 'born'],
                         'bt_birth_fraction': ['born_type', 'dest'],
                         'bt_transfer_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_column_status': ['born_type', 'born'],
                         'bt_column_rel_error': ['born_type', 'born']},
    'global_vectors': '(family,): delayed_nu_fission_global, decay_rate, decay_constant_per_s',
    'openmc_flat_layout': ('first filter slowest, e.g. ((t*n + b)*n + d)*C + f for '
                           '[DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup]'),
}
TFM_C_MG_UNITS = dict(TFM_B_P3_UNITS)
TFM_C_MG_IFP = ('not tallied: OpenMC MG transport records no IFP lineage (physics_mg.cpp '
                'create_fission_sites never calls ifp(); score_general_mg has no IFP score), so '
                'IFP scores would be zero; see the preflight IFP probe')
TFM_C_MG_FS_NORMALIZATION = ('per source particle of the fixed-source run (t = 0 sites of a '
                             'converged eigenvalue bank, total weight = the bank weight): M[d, b] '
                             '= s_b G[d, b] as in eigenvalue mode')
TFM_C_MG_MESH_KEY = re.compile(r'^[A-Z][A-Z0-9]{0,7}$')
# Copies of the strings tools/tfm_c.py fixed-source (TFM-C P7, schema 1) writes.
TFM_C_CE_FS_NORMALIZATION = ('per source particle of the fixed-source run (t = 0 sites: the union '
                             'of the final source banks of the source eigenvalue exports, each '
                             'site with its banked weight, sampled uniformly by the file source): '
                             'M[d, b] = s_b G[d, b] as in eigenvalue mode, s the union-bank birth '
                             'distribution')
TFM_C_CE_ENERGY_MODE = 'continuous-energy'
TFM_C_CE_MESH_KEYS = ('A', 'R1')     # the TFM-B meshes of the P3 exports a CE kernel binds to
MAX_FAMILIES = 8            # OpenMC MAX_DELAYED_GROUPS
# Copies of the strings tools/tfm_msre.py eigen export (TFM-MSRE P2, schema 1)
# writes, and the build and data of record it requires (card TASK-20261012-04
# D1, fact O1, L1).
TFM_MSRE_ORIENTATION = {
    'prefix': "arrays of mesh M carry the npz key prefix 'M_'",
    'mesh': 'cylindrical (r, phi, z); flat bin index ' + CYL_FLAT_INDEX,
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'delayed_moment': '(moment, dest, born, family 1..6 -> axis 0..5)',
    'matrices': '(dest, born)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'born_type': '0 = prompt-born, 1..6 = born from delayed family i',
    'born_type_arrays': {'bt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_prompt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_delayed_nu_fission': ['born_type', 'dest', 'born', 'family'],
                         'bt_absorption_mom': ['born_type', 'moment', 'dest', 'born'],
                         'bt_birth_fraction': ['born_type', 'dest'],
                         'bt_transfer_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_column_status': ['born_type', 'born'],
                         'bt_column_rel_error': ['born_type', 'born']},
    'mesh_vectors': ('(dest,): bin_volume_cm3, salt_volume_cm3 (material 11), fueled_bins '
                     '(1 where salt_volume > 1e-9 bin_volume)'),
    'global_vectors': ('(family,): delayed_nu_fission_global, decay_rate, decay_constant_per_s, '
                       'ifp_beta_num_by_family; scalars: ifp_time_num, ifp_beta_num, ifp_denom, '
                       'nu_fission_global, k_combined'),
    'openmc_flat_layout': ('first filter slowest, e.g. ((t*n + b)*n + d)*6 + f for '
                           '[DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup]'),
}
TFM_MSRE_UNITS = dict(TFM_B_P3_UNITS, **{
    'bin_volume_cm3': 'cm^3', 'salt_volume_cm3': 'cm^3',
    'nu_fission_global': 'per source neutron (collision estimator, no filter)'})
TFM_MSRE_IFP = ('tallied: IFP scores of tools/tfm_b.py (ifp: ifp-time-numerator, '
                'ifp-beta-numerator, ifp-denominator; ifp_dg: DelayedGroup x '
                'ifp-beta-numerator), ifp_n_generation 10')
TFM_MSRE_ENERGY_MODE = 'continuous-energy'
TFM_MSRE_FUELED_TAU = 1e-9          # fueled bin: salt volume > tau x bin volume (def. D2 amended)
TFM_MSRE_BUILD_RECORD_SHA256 = '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3'
TFM_MSRE_BUILD = {   # fact O1: openmc-p7b/ (tfm-tallies-p7b refs/p7b2/build)
    'executable_sha256': 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912',
    'libopenmc_sha256': '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0',
    'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
TFM_MSRE_XS_SHA256 = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'
# TASK-20261012-04 P3a (PA7): the named builds of the MSRE exports and gate
# records, selected by the manifest's ``build_name`` and the gate record's
# ``build.name`` (absent: TFM_MSRE_DEFAULT_BUILD). 'p7b2' is TFM_MSRE_BUILD
# with its build record (P0-P2); 'necluster' is the cluster worker build of
# TASK-20261013-04 P2 (a copy of tools/tfm_c.py NECLUSTER_BUILD: same pinned
# source 407ddfefc built with -march=native on a worker, so a different
# libopenmc and executable sha256; no build record), the build of the MSRE
# runs from P3 on (card addendum 2026-10-18, D1 as amended).
TFM_MSRE_DEFAULT_BUILD = 'p7b2'
TFM_MSRE_BUILDS = {
    'p7b2': {'build': dict(TFM_MSRE_BUILD), 'build_record_sha256': TFM_MSRE_BUILD_RECORD_SHA256},
    'necluster': {'build': {
        'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
        'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
        'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'},
        'build_record_sha256': None}}
# TASK-20261012-04 P7a (D10): copies of the strings tools/tfm_msre.py
# delayed-columns export (schema 1) writes, and the source settings of record
# (P7 addendum 2026-10-22, 3.2; Q31: source_rejection_fraction 1e-5).
TFM_MSRE_DC_NORMALIZATION = (
    'per source particle of the fixed-source run (t = 0 sites uniform in the salt of each '
    'source bin of mesh C2, strength source_share per bin, energies the delayed-born sites of '
    'the P3 final banks): M[d, b] is joint over the birth bin b and the destination bin d; the '
    'per-birth column of b is M[:, b] / source_share[b]')
TFM_MSRE_DC_ORIENTATION = {
    'prefix': "arrays of mesh M carry the npz key prefix 'M_'",
    'mesh': 'cylindrical (r, phi, z); flat bin index ' + CYL_FLAT_INDEX,
    'matrices': '(dest, born)',
    'delayed': '(dest, born, family 1..6 -> axis 0..5)',
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'delayed_moment': '(moment, dest, born, family 1..6 -> axis 0..5)',
    'born_vectors': ('(born,): column_nu_fission ([MeshBorn] x nu-fission), source_share, '
                     'born_histories, source_bins, column_rel_error'),
    'mesh_vectors': ('(dest,): bin_volume_cm3, salt_volume_cm3 (material 11), '
                     'salt_eq_volume_cm3 (V11 + phi_32 V32), fueled_bins (1 where salt_volume '
                     '> 1e-9 bin_volume)'),
    'global': '(): nu_fission_global (collision estimator, no filter)',
    'openmc_flat_layout': ('first filter slowest, e.g. ((b*n + d)*6 + f)*3 + m for [MeshBorn, '
                           'Mesh, DelayedGroup, LifetimeMoment]'),
}
TFM_MSRE_DC_UNITS = {
    'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
    'nu_fission, prompt_nu_fission, delayed_nu_fission, column_nu_fission':
        'neutrons produced per source neutron',
    'absorption': 'absorptions per source neutron',
    'source_share': 'fraction of the source strength (sum 1 over the source bins)',
    'born_histories': 'source histories born in the bin (source_share x histories)',
    'bin_volume_cm3': 'cm^3', 'salt_volume_cm3': 'cm^3', 'salt_eq_volume_cm3': 'cm^3',
    'mesh coordinates': 'cm',
}
TFM_MSRE_DC_SOURCE_MESH = 'C2'
TFM_MSRE_DC_SOURCE_REJECTION_FRACTION = 1e-5
TFM_MSRE_DC_MATERIALS = (11, 32)    # salt, sample-basket mixture (Q20)
TFM_MSRE_DC_STRENGTH_SUM_RTOL = 1e-13
TWO_PI = 2.0 * np.pi
# TASK-20261012-04 P10a (addendum 2026-11-11, A4): copies of the strings
# tools/tfm_msre.py time-kernels export (schema 1) writes; the named builds a
# P10 kernel may carry (A4.2: the cluster build only; a p7b2 kernel is refused)
TFM_MSRE_TK_NORMALIZATION = (
    'per source particle of the fixed-source run (t = 0 sites: the union of the final source '
    'banks of the five P3 replicas regenerated on the necluster build (seed order), each site '
    'with its banked weight, sampled uniformly by the file source): M[d, b] = s_b G[d, b] as in '
    'eigenvalue mode, s the union-bank birth distribution')
TFM_MSRE_TK_LAYOUT = {
    'A': ('(dest, born, time bin of edges_A_s): nu-fission per source neutron produced in time '
          'bin [t_j, t_j+1) after birth (t = 0 source)'),
    'M': '(moment, dest, born) LifetimeMoment n = 0..2',
    'hist_B': '(time bin of edges_B_s,) global',
    'time_bin_moments_B': '(moment, time bin of edges_B_s)',
}
TFM_MSRE_TK_CONVENTION = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
TFM_MSRE_TK_BUILDS = ('necluster',)
# the P2 time edges of a P10 kernel (card A4.4, Q52): [0, logspace(lo, hi, (hi - lo) n + 1)]
# as tools/tfm_b.py time_edges(lo, hi, n); the validator compares within TFM_MSRE_TK_EDGE_RTOL
TFM_MSRE_TK_TIME_EDGES = {'time': (-8, -1, 10), 'time_global': (-9, -1, 40)}
TFM_MSRE_TK_EDGE_RTOL = 1e-14

U_PER_SN = 'per source neutron'
U_MOM = 'base score x s^n per source neutron'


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

    @property
    def key(self) -> tuple:
        return (self.phase, self.kind, self.version)

    def to_dict(self) -> dict:
        return {'phase': self.phase, 'kind': self.kind, 'artifact_schema_version': self.version,
                'label': self.label, 'role': self.role, 'time_moments': self.time_moments,
                'born_type': self.born_type}


TFM_A_V2 = Producer('TFM-A', None, 2, 'tfm_a_v2', 'eigenvalue', 'manifest.json',
                    'tfm_a_matrices.npz', 'tfm_a_matrices.h5', '_std_dev', False, False,
                    'tfm_a run', 'TFM-A static fission/absorption matrices (no time moments)')
TFM_B_P2_EIGEN = Producer('TFM-B P2', 'eigenvalue export', 1, 'tfm_b_p2_eigen_v1', 'eigenvalue',
                          'manifest.json', 'tfm_b_matrices.npz', 'tfm_b_matrices.h5', '_std',
                          True, False, 'tfm_b run',
                          'TFM-B P2 lifetime-moment export (type-blind)')
TFM_B_P3_EIGEN = Producer('TFM-B P3', 'eigenvalue export', 1, 'tfm_b_p3_eigen_v1', 'eigenvalue',
                          'manifest.json', 'tfm_b_matrices.npz', 'tfm_b_matrices.h5', '_std',
                          True, True, 'tfm_b run',
                          'TFM-B P3 born-type export (P2 arrays plus born-type arrays)')
TFM_B_P2_FIXED_SOURCE = Producer('TFM-B P2', 'fixed-source check', 1, 'tfm_b_p2_fixed_source_v1',
                                 'fixed_source', 'fixed_source_check.json',
                                 'fixed_source_kernel.npz', None, '_std', True, False,
                                 'tfm_b run',
                                 'TFM-B P2 fixed-source time-binned kernel (mesh A)')

TFM_C_MG_EIGEN = Producer('TFM-C P6', 'mg eigenvalue export', 1, 'tfm_c_mg_eigen_v1',
                          'eigenvalue', 'manifest.json', 'tfm_c_mg_matrices.npz',
                          'tfm_c_mg_matrices.h5', '_std', True, True, 'tfm_c mg-run',
                          'TFM-C P6 OpenMC multigroup eigenvalue export (moments, born types, '
                          'C families, any mesh keys; no IFP)', 'tfm_c_mg_spec.json')
TFM_C_MG_FIXED_SOURCE = Producer('TFM-C P6', 'mg fixed-source kernel', 1,
                                 'tfm_c_mg_fixed_source_v1', 'fixed_source', 'manifest.json',
                                 'tfm_c_mg_fixed_source_kernel.npz', None, '_std', True, False,
                                 'tfm_c mg-run',
                                 'TFM-C P6 OpenMC multigroup fixed-source time-binned kernel '
                                 '(one mesh)', 'tfm_c_mg_spec.json')
TFM_C_CE_FIXED_SOURCE = Producer('TFM-C P7', 'ce fixed-source kernel', 1,
                                 'tfm_c_ce_fixed_source_v1', 'fixed_source', 'manifest.json',
                                 'tfm_c_ce_fixed_source_kernel.npz', None, '_std', True, False,
                                 'tfm_c fixed-source run',
                                 'TFM-C P7 OpenMC continuous-energy fixed-source time-binned '
                                 'kernel (one TFM-B mesh, A or R1; t = 0 source = the union of '
                                 'TFM-B P3 final banks)', 'tfm_c_ce_spec.json')

# TFM-C P7b4 (card addendum D1): the CE kernel of the build of record
# (tfm-tallies-p7b, refs/p7b2/build 407ddfefc) with the TFM birth-inheritance
# opt-in. Same phase, kind and layout as version 1; its manifest must carry
# build_record {path, sha256} and secondary_birth_inheritance (a bool, equal
# to the statepoint attribute the exporter recorded) (validate._check_chain).
# Version 1 (the p7-r1 kernels) still reads and is refused by containment.
TFM_C_CE_FIXED_SOURCE_V2 = Producer('TFM-C P7', 'ce fixed-source kernel', 2,
                                    'tfm_c_ce_fixed_source_v2', 'fixed_source', 'manifest.json',
                                    'tfm_c_ce_fixed_source_kernel.npz', None, '_std', True,
                                    False, 'tfm_c fixed-source run',
                                    'TFM-C P7 OpenMC continuous-energy fixed-source time-binned '
                                    'kernel of the build of record (tfm-tallies-p7b) with the '
                                    'birth-inheritance opt-in (one TFM-B mesh, A or R1; t = 0 '
                                    'source = the union of TFM-B P3 final banks)',
                                    'tfm_c_ce_spec.json')
CE_PRODUCERS = (TFM_C_CE_FIXED_SOURCE, TFM_C_CE_FIXED_SOURCE_V2)

# TASK-20261121-03 P4t (card A1.9.13): a version-2 CE kernel of the cluster build of record
# (manifest build_record present and null, the cluster path of validate._check_ce_v2).
# TFM_C_NECLUSTER_BUILD is a copy of tools/tfm_c.py NECLUSTER_BUILD (the package never
# imports tools/); TFM_C_NECLUSTER_BUILD_RECORD_SHA256 pins the redacted cluster build
# record (00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2/build_record_necluster/
# build_record.json; tools/mgxs_surrogate.py NECLUSTER_BUILD_RECORD_SHA256), which the caller
# supplies (CLI --cluster-build-record, open_artifact cluster_build_record=, run_tfm
# source.cluster_build_record; owner OQ-52 2026-11-24: required). The site run record,
# written beside run_info.json by tools/tfm_c.py ce_fs_site_run, names the site, the CPU
# class and the env record.
TFM_C_NECLUSTER_BUILD = {
    'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
    'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
    'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
TFM_C_NECLUSTER_BUILD_RECORD_SHA256 = (
    '0474211e22f39eb3e2efd28b3e68d29a897e26de23293fd58fcfe843bf07ca84')
TFM_C_NECLUSTER_SITE = 'necluster'
TFM_C_NECLUSTER_CPU_CLASS = 'c01'
TFM_C_FS_SITE_RUN_NAME = 'tfm_c_fs_site_run.json'
TFM_C_FS_SITE_RUN_KIND = 'fixed-source site run record'

# TASK-20261012-04 P2 (D10): the MSRE CE eigenvalue export on cylindrical meshes
TFM_MSRE_EIGEN = Producer('TFM-MSRE P2', 'ce eigenvalue export', 1, 'tfm_msre_eigen_v1',
                          'eigenvalue', 'manifest.json', 'tfm_msre_matrices.npz',
                          'tfm_msre_matrices.h5', '_std', True, True, 'tfm_b run',
                          'TFM-MSRE P2 OpenMC continuous-energy eigenvalue export of the MSRE '
                          'deck c2 (moments, born types, IFP, cylindrical meshes keyed by the '
                          'tool; build of record with the birth-inheritance opt-in)',
                          'msre_eigen_spec.json')
CYL_PRODUCERS = (TFM_MSRE_EIGEN,)
# TASK-20261012-04 P7a (D10): the MSRE CE delayed-column kernel (role
# 'delayed_columns': a kernel input on cylindrical meshes, not an operator
# source and not one of the eigenvalue CYL_PRODUCERS)
TFM_MSRE_DELAYED_COLUMNS = Producer('TFM-MSRE P7', 'ce delayed-column kernel', 1,
                                    'tfm_msre_delayed_columns_v1', 'delayed_columns',
                                    'manifest.json', 'tfm_msre_delayed_columns.npz', None, '_std',
                                    True, False, 'tfm_b run',
                                    'TFM-MSRE P7 OpenMC continuous-energy delayed-column kernel '
                                    'of the MSRE deck c2 (fixed source uniform in the salt of '
                                    'every fueled C2 bin, delayed-born energies, '
                                    'create_fission_neutrons false, birth-inheritance opt-in; '
                                    'cylindrical meshes C2 and C1)', 'msre_dc_spec.json')
DC_PRODUCERS = (TFM_MSRE_DELAYED_COLUMNS,)
# TASK-20261012-04 P10a (A4): the MSRE CE fixed-source time-binned kernel on
# one cylindrical mesh (role 'fixed_source': bound to the MSRE eigen exports by
# validate.bind_fixed_source / bind_fixed_source_set on its mesh_key)
TFM_MSRE_TIME_KERNEL = Producer('TFM-MSRE P10', 'ce fixed-source kernel', 1,
                                'tfm_msre_time_kernel_v1', 'fixed_source', 'manifest.json',
                                'tfm_msre_time_kernel.npz', None, '_std', True, False,
                                'tfm_b run',
                                'TFM-MSRE P10 OpenMC continuous-energy fixed-source time-binned '
                                'kernel of the MSRE deck c2 (one cylindrical mesh, C2 or C1; t = '
                                '0 source = the union of the regenerated P3 final banks; '
                                'create_fission_neutrons false, birth-inheritance opt-in; '
                                'necluster build)', 'msre_tk_spec.json')
TK_PRODUCERS = (TFM_MSRE_TIME_KERNEL,)

PRODUCERS = {p.key: p for p in (TFM_A_V2, TFM_B_P2_EIGEN, TFM_B_P3_EIGEN,
                                TFM_B_P2_FIXED_SOURCE, TFM_C_MG_EIGEN, TFM_C_MG_FIXED_SOURCE,
                                TFM_C_CE_FIXED_SOURCE, TFM_C_CE_FIXED_SOURCE_V2,
                                TFM_MSRE_EIGEN, TFM_MSRE_DELAYED_COLUMNS,
                                TFM_MSRE_TIME_KERNEL)}
MG_PRODUCERS = (TFM_C_MG_EIGEN, TFM_C_MG_FIXED_SOURCE)
# NaN values a producer may carry: {producer key: {npz key: (manifest path of
# the value the exporter recorded, reason)}}. The validator accepts a NaN in
# such a key only when the manifest records that value as null (JSON's form of
# the non-finite statepoint value), and then as a 'values' WARNING carrying
# the reason, never silently; +-inf, and NaN anywhere else, still refuse.
TFM_C_MG_K_STD_NAN = (
    "OpenMC's combined k std is undefined here: in a one-group MG medium without leakage "
    '(reflective box, analog absorption) every history is absorbed once with its full weight '
    'and scores nu_sigma_f/sigma_a, so the absorption k estimator equals k_inf in every batch '
    '(zero batch variance). openmc_get_keff (eigenvalue.cpp) then takes the three-estimator '
    'branch with a singular covariance: its zero-variance combination is the absorption '
    'estimate with std 0, but the computed covariances of the absorption estimator with the '
    'other two are exactly 0 (std 0, k_combined = k_inf exactly) or +-1 ulp residues (variance '
    'sum S[0] ~ -1e-30, sqrt -> NaN, k_combined = k_inf +- 1e-13). A NaN std here is roundoff '
    'of a zero, not a missing uncertainty; the k estimators and their variances are in the '
    'statepoint global tallies.')
TFM_MSRE_DC_GLOBAL_STD_NAN = (
    'the std of the global nu-fission of a merged delayed-column kernel is not available: the '
    'merge replaces the born columns of the failing set by those of a rerun, the global '
    'nu-fission is a sum over all columns, and the columns are correlated (the same histories '
    'score in every column of a source bin), so neither the original variance patched with the '
    'rerun columns nor a root-sum-square is correct. Rerun the kernel for it.')
NAN_ALLOWED = {
    TFM_C_MG_EIGEN.key: {'k_combined_std': (('statepoint_metadata', 'k_combined', 1),
                                            TFM_C_MG_K_STD_NAN)},
    TFM_MSRE_DELAYED_COLUMNS.key: {'nu_fission_global_std': (
        ('merge', 'nu_fission_global_std'), TFM_MSRE_DC_GLOBAL_STD_NAN)},
}
REFUSED_PRODUCERS = {
    ('TFM-A', None, 1): ('TFM-A artifact schema 1 is superseded (C-order scrambled '
                         'inverse_velocity_mean); re-export with tools/tfm_a.py at schema 2'),
}
MANIFEST_NAMES = ('manifest.json', 'fixed_source_check.json')


def producer_key(manifest: dict) -> tuple:
    """(phase, kind, artifact_schema_version) of a manifest; kind is None when
    absent (TFM-A)."""
    if not isinstance(manifest, dict):
        raise TFMDataError('manifest is not a JSON object')
    return (manifest.get('phase'), manifest.get('kind'), manifest.get('artifact_schema_version'))


def lookup_producer(manifest: dict) -> Producer:
    """The registered producer of a manifest; TFMDataError for TFM-A v1 and
    any unknown (phase, kind, version) triple."""
    key = producer_key(manifest)
    if key in REFUSED_PRODUCERS:
        raise TFMDataError(f'producer {key} refused: {REFUSED_PRODUCERS[key]}')
    if key not in PRODUCERS:
        raise TFMDataError(f'unknown producer {key}; registered: {sorted(map(str, PRODUCERS))}')
    return PRODUCERS[key]


def find_manifest(path) -> Path:
    """Manifest of an artifact: ``path`` itself when it is a file, otherwise
    the first of ``manifest.json`` / ``fixed_source_check.json`` in the
    directory. TFMDataError when none exists."""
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
    except (OSError, ValueError) as exc:
        raise TFMDataError(f'{mpath}: unreadable manifest: {exc}') from exc
    if not isinstance(manifest, dict):
        raise TFMDataError(f'{mpath}: manifest is not a JSON object')
    return mpath, manifest


# ----------------------------------------------------------------- field lists

def _eigen_fields_b(producer: Producer, manifest: dict) -> list:
    """P2/P3 eigenvalue-export fields for the meshes the manifest declares."""
    sfx = producer.std_suffix
    meshes = manifest.get('meshes') or {}
    if 'A' not in meshes:
        raise TFMDataError('TFM-B export without mesh A')
    out = []
    for key in meshes:
        if key not in TFM_B_PREFIX:
            raise TFMDataError(f'TFM-B export declares unknown mesh {key!r}')
        p = TFM_B_PREFIX[key]
        if key == 'A':
            out += [tally('nu_fission_mom', 'A', ('moment', 'dest', 'born'), 'nu_fission_mom',
                          U_MOM, sfx),
                    tally('prompt_nu_fission_mom', 'A', ('moment', 'dest', 'born'),
                          'prompt_nu_fission_mom', U_MOM, sfx),
                    tally('delayed_nu_fission_mom', 'A', ('moment', 'dest', 'born', 'family'),
                          'delayed_nu_fission_mom', U_MOM, sfx),
                    tally('nu_fission_tl', 'A', ('dest', 'born'), 'nu_fission_tl', U_PER_SN, sfx),
                    tally('absorption', 'A', ('dest', 'born'), 'absorption', U_PER_SN, sfx),
                    tally('inverse_velocity', 'A', ('dest',), 'inverse_velocity',
                          's per source neutron', sfx)]
        elif key == 'R1':
            out += [tally('nu_fission_mom', 'R1', ('moment', 'dest', 'born'), 'r1_nu_fission_mom',
                          U_MOM, sfx),
                    tally('prompt_nu_fission_mom', 'R1', ('moment', 'dest', 'born'),
                          'r1_prompt_nu_fission_mom', U_MOM, sfx),
                    tally('delayed_nu_fission', 'R1', ('dest', 'born', 'family'),
                          'r1_delayed_nu_fission', U_PER_SN, sfx)]
        else:
            out += [tally('nu_fission', 'R2', ('dest', 'born'), 'r2_nu_fission', U_PER_SN, sfx),
                    tally('nu_fission_rowmom', 'R2', ('moment', 'dest'), 'r2_nu_fission_rowmom',
                          U_MOM, sfx)]
        out += [derived('birth_fraction', key, ('dest',), f'{p}birth_fraction',
                        'fraction of births (stationarity)'),
                derived('mesh_dims', key, ('xyz',), f'{p}mesh_dims', '1', 'int', 'positive',
                        'meta'),
                derived('mesh_lower_left', key, ('xyz',), f'{p}mesh_lower_left', 'cm', 'f8',
                        'any', 'meta'),
                derived('mesh_upper_right', key, ('xyz',), f'{p}mesh_upper_right', 'cm', 'f8',
                        'any', 'meta')]
    out += [tally('ifp_time_num', None, (), 'ifp_time_num', 's (IFP numerator)', sfx),
            tally('ifp_beta_num', None, (), 'ifp_beta_num', U_PER_SN, sfx),
            tally('ifp_denom', None, (), 'ifp_denom', U_PER_SN, sfx),
            tally('ifp_beta_num_by_family', None, ('family',), 'ifp_beta_num_by_family',
                  U_PER_SN, sfx),
            tally('delayed_nu_fission_global', None, ('family',), 'delayed_nu_fission_global',
                  U_PER_SN, sfx),
            tally('decay_rate', None, ('family',), 'decay_rate', '1/s per source neutron', sfx),
            derived('decay_constant', None, ('family',), 'decay_constant_per_s', '1/s',
                    sign='positive'),
            tally('k_combined', None, (), 'k_combined', '1', '_std', 'positive')]
    if producer.born_type:
        born = manifest.get('born_type') or {}
        for key in born:
            if key not in ('A', 'R1') or key not in meshes:
                raise TFMDataError(f'TFM-B P3 born-type mesh {key!r} not supported')
            p = TFM_B_PREFIX[key]
            out += [tally('bt_nu_fission', key, ('born_type', 'dest', 'born'),
                          f'{p}bt_nu_fission', U_PER_SN, sfx),
                    tally('bt_prompt_nu_fission', key, ('born_type', 'dest', 'born'),
                          f'{p}bt_prompt_nu_fission', U_PER_SN, sfx),
                    tally('bt_delayed_nu_fission', key, ('born_type', 'dest', 'born', 'family'),
                          f'{p}bt_delayed_nu_fission', U_PER_SN, sfx),
                    derived('bt_birth_fraction', key, ('born_type', 'dest'),
                            f'{p}bt_birth_fraction', 'fraction of all births'),
                    derived('bt_transfer_nu_fission', key, ('born_type', 'dest', 'born'),
                            f'{p}bt_transfer_nu_fission', 'neutrons per type-t birth'),
                    derived('bt_column_status', key, ('born_type', 'born'),
                            f'{p}bt_column_status', 'status code 0..3', 'i1', 'status'),
                    derived('bt_column_rel_error', key, ('born_type', 'born'),
                            f'{p}bt_column_rel_error', '1', sign='relerr')]
            if key == 'A':
                out.append(tally('bt_absorption_mom', 'A', ('born_type', 'moment', 'dest', 'born'),
                                 'bt_absorption_mom', 'absorptions x s^m per source neutron', sfx))
            else:
                out.append(tally('delayed_nu_fission_rowmom', 'R1', ('moment', 'dest', 'family'),
                                 'r1_delayed_nu_fission_rowmom', U_MOM, sfx))
            if manifest.get('tally_set') == BT_MOMENT_TALLY_SET_P3:
                out += bt_moment_fields(p, key, sfx, delayed=key == 'A')
        if not born:
            raise TFMDataError('TFM-B P3 export without born-type meshes')
    return out


# TASK-20261121-03 P1a/P1b: born-type-resolved production moments (opt-in tally sets of
# tools/tfm_b_p3.py and tools/tfm_msre.py). An export declares them by its manifest's
# ``tally_set``; without it the field list is the P3 / TFM-MSRE one, unchanged.
BT_MOMENT_TALLY_SET_P3 = 'p3bt'
BT_MOMENT_TALLY_SET_MSRE = 'full-bt'
BT_MOMENT_FIELDS = {'bt_nu_fission_mom': 'nu_fission_mom',
                    'bt_prompt_nu_fission_mom': 'prompt_nu_fission_mom',
                    'bt_delayed_nu_fission_mom': 'delayed_nu_fission_mom'}
BT_MOMENT_DIMS = {'bt_nu_fission_mom': ('born_type', 'moment', 'dest', 'born'),
                  'bt_prompt_nu_fission_mom': ('born_type', 'moment', 'dest', 'born'),
                  'bt_delayed_nu_fission_mom': ('born_type', 'moment', 'dest', 'born', 'family')}


def bt_moment_fields(prefix: str, mesh: str, sfx: str, *, delayed: bool) -> list:
    """The born-type moment tallies of one mesh (born type first, then moment, then
    (dest, born)[, family]): ``bt_nu_fission_mom``, ``bt_prompt_nu_fission_mom`` and, where
    the delayed element moments are tallied (TRIGA A, MSRE), ``bt_delayed_nu_fission_mom``."""
    names = list(BT_MOMENT_FIELDS) if delayed else list(BT_MOMENT_FIELDS)[:2]
    return [tally(name, mesh, BT_MOMENT_DIMS[name], f'{prefix}{name}', U_MOM, sfx)
            for name in names]


def has_bt_moments(manifest: dict) -> bool:
    """Whether an eigenvalue export declares the born-type moment tallies."""
    return isinstance(manifest, dict) and manifest.get('tally_set') in (
        BT_MOMENT_TALLY_SET_P3, BT_MOMENT_TALLY_SET_MSRE)


def _fields_tfm_a(producer: Producer) -> list:
    sfx = producer.std_suffix
    return [tally('nu_fission', 'A', ('dest', 'born'), 'nu_fission', U_PER_SN, sfx),
            tally('prompt_nu_fission', 'A', ('dest', 'born'), 'prompt_nu_fission', U_PER_SN, sfx),
            tally('delayed_nu_fission', 'A', ('dest', 'born', 'family'), 'delayed_nu_fission',
                  U_PER_SN, sfx),
            tally('absorption', 'A', ('dest', 'born'), 'absorption', U_PER_SN, sfx),
            tally('inverse_velocity', 'A', ('dest',), 'inverse_velocity', 's per source neutron',
                  sfx),
            FieldSpec('inverse_velocity_xyz', 'A', ('ix', 'iy', 'iz'),
                      (('mean', 'inverse_velocity_mean_xyz'),
                       ('std', 'inverse_velocity_std_dev_xyz')), 's per source neutron'),
            derived('generation_time_unweighted', None, (), 'generation_time_unweighted_s', 's',
                    sign='positive'),
            derived('mesh_dims', 'A', ('xyz',), 'mesh_dims', '1', 'int', 'positive', 'meta')]


def _fields_fixed_source(producer: Producer) -> list:
    sfx = producer.std_suffix
    return [tally('nu_fission_time', 'A', ('dest', 'born', 'time'), 'A', U_PER_SN, sfx),
            tally('nu_fission_mom', 'A', ('moment', 'dest', 'born'), 'M', U_MOM, sfx),
            tally('nu_fission_time_global', None, ('time_global',), 'hist_B', U_PER_SN, sfx),
            tally('nu_fission_mom_global', None, ('moment',), 'global_moments', U_MOM, sfx),
            tally('nu_fission_time_mom_global', None, ('moment', 'time_global'),
                  'time_bin_moments_B', U_MOM, sfx),
            derived('time_edges', 'A', ('time_edge',), 'edges_A_s', 's', kind='meta'),
            derived('time_global_edges', None, ('time_global_edge',), 'edges_B_s', 's',
                    kind='meta'),
            derived('mesh_dims', 'A', ('xyz',), 'mesh_dims', '1', 'int', 'positive', 'meta')]


def n_families(producer: Producer, manifest: dict) -> int:
    """Delayed families C of an artifact: 6 for TFM-A/B; the manifest's
    ``delayed_families`` (an integer 1..8) for the TFM-C MG producers."""
    if producer not in MG_PRODUCERS:
        return N_FAMILIES
    c = manifest.get('delayed_families') if isinstance(manifest, dict) else None
    if not (isinstance(c, int) and not isinstance(c, bool) and 1 <= c <= MAX_FAMILIES):
        raise TFMDataError(f'{producer.label}: delayed_families {c!r} is not an integer '
                           f'1..{MAX_FAMILIES}')
    return c


def mesh_prefix(producer: Producer, key: str) -> str:
    """npz key prefix of the arrays of mesh ``key``: TFM-B eigenvalue exports
    ``''``/``'r1_'``/``'r2_'`` (A/R1/R2); TFM-C MG eigenvalue exports
    ``'<key>_'``; single-mesh artifacts (TFM-A, fixed-source kernels) none."""
    if producer in (TFM_B_P2_EIGEN, TFM_B_P3_EIGEN):
        return TFM_B_PREFIX[key]
    if producer is TFM_C_MG_EIGEN or producer in CYL_PRODUCERS or producer in DC_PRODUCERS:
        return f'{key}_'
    return ''


def _mg_mesh_keys(manifest: dict) -> list:
    meshes = manifest.get('meshes')
    if not isinstance(meshes, dict) or not meshes:
        raise TFMDataError('TFM-C MG artifact without meshes')
    for key in meshes:
        if not (isinstance(key, str) and TFM_C_MG_MESH_KEY.match(key)) or key in TFM_B_PREFIX:
            raise TFMDataError(f'TFM-C MG mesh key {key!r} does not match '
                               f'{TFM_C_MG_MESH_KEY.pattern} or is a TFM-B mesh name '
                               f'{sorted(TFM_B_PREFIX)}')
    return list(meshes)


def _fields_mg_eigen(producer: Producer, manifest: dict) -> list:
    """TFM-C P6 MG eigenvalue export: per mesh (prefix '<key>_') the P2
    mesh-A tallies and the P3 born-type arrays, plus the global family
    vectors and k (no IFP)."""
    sfx = producer.std_suffix
    keys = _mg_mesh_keys(manifest)
    born = manifest.get('born_type')
    if not isinstance(born, dict) or sorted(born) != sorted(keys):
        raise TFMDataError(f'TFM-C MG export: born_type meshes {sorted(born or {})} differ from '
                           f'the meshes {sorted(keys)}')
    out = []
    for key in keys:
        p = mesh_prefix(producer, key)
        out += [tally('nu_fission_mom', key, ('moment', 'dest', 'born'), f'{p}nu_fission_mom',
                      U_MOM, sfx),
                tally('prompt_nu_fission_mom', key, ('moment', 'dest', 'born'),
                      f'{p}prompt_nu_fission_mom', U_MOM, sfx),
                tally('delayed_nu_fission_mom', key, ('moment', 'dest', 'born', 'family'),
                      f'{p}delayed_nu_fission_mom', U_MOM, sfx),
                tally('nu_fission_tl', key, ('dest', 'born'), f'{p}nu_fission_tl', U_PER_SN,
                      sfx),
                tally('absorption', key, ('dest', 'born'), f'{p}absorption', U_PER_SN, sfx),
                tally('inverse_velocity', key, ('dest',), f'{p}inverse_velocity',
                      's per source neutron', sfx),
                derived('birth_fraction', key, ('dest',), f'{p}birth_fraction',
                        'fraction of births (stationarity)'),
                derived('mesh_dims', key, ('xyz',), f'{p}mesh_dims', '1', 'int', 'positive',
                        'meta'),
                derived('mesh_lower_left', key, ('xyz',), f'{p}mesh_lower_left', 'cm', 'f8',
                        'any', 'meta'),
                derived('mesh_upper_right', key, ('xyz',), f'{p}mesh_upper_right', 'cm', 'f8',
                        'any', 'meta'),
                tally('bt_nu_fission', key, ('born_type', 'dest', 'born'), f'{p}bt_nu_fission',
                      U_PER_SN, sfx),
                tally('bt_prompt_nu_fission', key, ('born_type', 'dest', 'born'),
                      f'{p}bt_prompt_nu_fission', U_PER_SN, sfx),
                tally('bt_delayed_nu_fission', key, ('born_type', 'dest', 'born', 'family'),
                      f'{p}bt_delayed_nu_fission', U_PER_SN, sfx),
                derived('bt_birth_fraction', key, ('born_type', 'dest'), f'{p}bt_birth_fraction',
                        'fraction of all births'),
                derived('bt_transfer_nu_fission', key, ('born_type', 'dest', 'born'),
                        f'{p}bt_transfer_nu_fission', 'neutrons per type-t birth'),
                derived('bt_column_status', key, ('born_type', 'born'), f'{p}bt_column_status',
                        'status code 0..3', 'i1', 'status'),
                derived('bt_column_rel_error', key, ('born_type', 'born'),
                        f'{p}bt_column_rel_error', '1', sign='relerr'),
                tally('bt_absorption_mom', key, ('born_type', 'moment', 'dest', 'born'),
                      f'{p}bt_absorption_mom', 'absorptions x s^m per source neutron', sfx)]
    out += [tally('delayed_nu_fission_global', None, ('family',), 'delayed_nu_fission_global',
                  U_PER_SN, sfx),
            tally('decay_rate', None, ('family',), 'decay_rate', '1/s per source neutron', sfx),
            derived('decay_constant', None, ('family',), 'decay_constant_per_s', '1/s',
                    sign='positive'),
            tally('k_combined', None, (), 'k_combined', '1', '_std', 'positive')]
    return out


def _cyl_mesh_keys(manifest: dict) -> list:
    """Mesh keys of a TFM-MSRE export: ``[A-Z][A-Z0-9]{0,7}``, no TFM-B mesh
    name, every descriptor ``type: cylindrical``."""
    meshes = manifest.get('meshes')
    if not isinstance(meshes, dict) or not meshes:
        raise TFMDataError('TFM-MSRE export without meshes')
    for key, m in meshes.items():
        if not (isinstance(key, str) and TFM_C_MG_MESH_KEY.match(key)) or key in TFM_B_PREFIX:
            raise TFMDataError(f'TFM-MSRE mesh key {key!r} does not match '
                               f'{TFM_C_MG_MESH_KEY.pattern} or is a TFM-B mesh name '
                               f'{sorted(TFM_B_PREFIX)}')
        if not isinstance(m, dict) or m.get('type') != 'cylindrical':
            raise TFMDataError(f'TFM-MSRE mesh {key}: type '
                               f'{(m or {}).get("type") if isinstance(m, dict) else m!r} is not '
                               "'cylindrical'")
    return list(meshes)


def _fields_msre_eigen(producer: Producer, manifest: dict) -> list:
    """TFM-MSRE P2 CE eigenvalue export: per cylindrical mesh (prefix
    '<key>_') the MG per-mesh fields with the cylindrical descriptors
    (``mesh_dims`` = (nr, nphi, nz), ``mesh_origin``) instead of the regular
    corners, and the P1 volume vectors; globally the MG family vectors and
    k, the TFM-B IFP tallies and the collision nu-fission."""
    sfx = producer.std_suffix
    keys = _cyl_mesh_keys(manifest)
    born = manifest.get('born_type')
    if not isinstance(born, dict) or sorted(born) != sorted(keys):
        raise TFMDataError(f'TFM-MSRE export: born_type meshes {sorted(born or {})} differ from '
                           f'the meshes {sorted(keys)}')
    out = []
    for key in keys:
        p = mesh_prefix(producer, key)
        out += [tally('nu_fission_mom', key, ('moment', 'dest', 'born'), f'{p}nu_fission_mom',
                      U_MOM, sfx),
                tally('prompt_nu_fission_mom', key, ('moment', 'dest', 'born'),
                      f'{p}prompt_nu_fission_mom', U_MOM, sfx),
                tally('delayed_nu_fission_mom', key, ('moment', 'dest', 'born', 'family'),
                      f'{p}delayed_nu_fission_mom', U_MOM, sfx),
                tally('nu_fission_tl', key, ('dest', 'born'), f'{p}nu_fission_tl', U_PER_SN,
                      sfx),
                tally('absorption', key, ('dest', 'born'), f'{p}absorption', U_PER_SN, sfx),
                tally('inverse_velocity', key, ('dest',), f'{p}inverse_velocity',
                      's per source neutron', sfx),
                derived('birth_fraction', key, ('dest',), f'{p}birth_fraction',
                        'fraction of births (stationarity)'),
                derived('mesh_dims', key, ('xyz',), f'{p}mesh_dims', '1 ((nr, nphi, nz))', 'int',
                        'positive', 'meta'),
                derived('mesh_origin', key, ('xyz',), f'{p}mesh_origin', 'cm', 'f8', 'any',
                        'meta'),
                derived('bin_volume', key, ('dest',), f'{p}bin_volume_cm3', 'cm^3', 'f8',
                        'positive', 'meta'),
                derived('salt_volume', key, ('dest',), f'{p}salt_volume_cm3', 'cm^3', 'f8',
                        'nonneg', 'meta'),
                derived('fueled_bins', key, ('dest',), f'{p}fueled_bins', '0/1', 'i1', 'mask',
                        'meta'),
                tally('bt_nu_fission', key, ('born_type', 'dest', 'born'), f'{p}bt_nu_fission',
                      U_PER_SN, sfx),
                tally('bt_prompt_nu_fission', key, ('born_type', 'dest', 'born'),
                      f'{p}bt_prompt_nu_fission', U_PER_SN, sfx),
                tally('bt_delayed_nu_fission', key, ('born_type', 'dest', 'born', 'family'),
                      f'{p}bt_delayed_nu_fission', U_PER_SN, sfx),
                derived('bt_birth_fraction', key, ('born_type', 'dest'), f'{p}bt_birth_fraction',
                        'fraction of all births'),
                derived('bt_transfer_nu_fission', key, ('born_type', 'dest', 'born'),
                        f'{p}bt_transfer_nu_fission', 'neutrons per type-t birth'),
                derived('bt_column_status', key, ('born_type', 'born'), f'{p}bt_column_status',
                        'status code 0..3', 'i1', 'status'),
                derived('bt_column_rel_error', key, ('born_type', 'born'),
                        f'{p}bt_column_rel_error', '1', sign='relerr'),
                tally('bt_absorption_mom', key, ('born_type', 'moment', 'dest', 'born'),
                      f'{p}bt_absorption_mom', 'absorptions x s^m per source neutron', sfx)]
        if manifest.get('tally_set') == BT_MOMENT_TALLY_SET_MSRE:
            out += bt_moment_fields(p, key, sfx, delayed=True)
    out += [tally('ifp_time_num', None, (), 'ifp_time_num', 's (IFP numerator)', sfx),
            tally('ifp_beta_num', None, (), 'ifp_beta_num', U_PER_SN, sfx),
            tally('ifp_denom', None, (), 'ifp_denom', U_PER_SN, sfx),
            tally('ifp_beta_num_by_family', None, ('family',), 'ifp_beta_num_by_family',
                  U_PER_SN, sfx),
            tally('nu_fission_global', None, (), 'nu_fission_global', U_PER_SN, sfx),
            tally('delayed_nu_fission_global', None, ('family',), 'delayed_nu_fission_global',
                  U_PER_SN, sfx),
            tally('decay_rate', None, ('family',), 'decay_rate', '1/s per source neutron', sfx),
            derived('decay_constant', None, ('family',), 'decay_constant_per_s', '1/s',
                    sign='positive'),
            tally('k_combined', None, (), 'k_combined', '1', '_std', 'positive')]
    return out


def _dc_mesh_keys(manifest: dict) -> list:
    """Mesh keys of a TFM-MSRE P7 delayed-column kernel: cylindrical
    descriptors as the P2 export (:func:`_cyl_mesh_keys`), the source mesh
    :data:`TFM_MSRE_DC_SOURCE_MESH` among them."""
    try:
        keys = _cyl_mesh_keys(manifest)
    except TFMDataError as exc:
        raise TFMDataError(str(exc).replace('TFM-MSRE export', 'TFM-MSRE delayed-column kernel')
                           ) from None
    if TFM_MSRE_DC_SOURCE_MESH not in keys:
        raise TFMDataError(f'TFM-MSRE delayed-column kernel: the source mesh '
                           f'{TFM_MSRE_DC_SOURCE_MESH} is not among the meshes {keys}')
    return keys


def _fields_msre_dc(producer: Producer, manifest: dict) -> list:
    """TFM-MSRE P7 delayed-column kernel: per cylindrical mesh (prefix
    '<key>_') the joint (dest, born) fixed-source tallies, their lifetime
    moments, the column totals and the born-bin source vectors, the volume
    vectors of the P1 record; globally the collision nu-fission."""
    sfx = producer.std_suffix
    out = []
    for key in _dc_mesh_keys(manifest):
        p = mesh_prefix(producer, key)
        out += [tally('nu_fission', key, ('dest', 'born'), f'{p}nu_fission', U_PER_SN, sfx),
                tally('prompt_nu_fission', key, ('dest', 'born'), f'{p}prompt_nu_fission',
                      U_PER_SN, sfx),
                tally('absorption', key, ('dest', 'born'), f'{p}absorption', U_PER_SN, sfx),
                tally('delayed_nu_fission', key, ('dest', 'born', 'family'),
                      f'{p}delayed_nu_fission', U_PER_SN, sfx),
                tally('nu_fission_mom', key, ('moment', 'dest', 'born'), f'{p}nu_fission_mom',
                      U_MOM, sfx),
                tally('prompt_nu_fission_mom', key, ('moment', 'dest', 'born'),
                      f'{p}prompt_nu_fission_mom', U_MOM, sfx),
                tally('absorption_mom', key, ('moment', 'dest', 'born'), f'{p}absorption_mom',
                      U_MOM, sfx),
                tally('delayed_nu_fission_mom', key, ('moment', 'dest', 'born', 'family'),
                      f'{p}delayed_nu_fission_mom', U_MOM, sfx),
                tally('column_nu_fission', key, ('born',), f'{p}column_nu_fission', U_PER_SN,
                      sfx),
                derived('source_share', key, ('born',), f'{p}source_share',
                        'fraction of the source strength'),
                derived('born_histories', key, ('born',), f'{p}born_histories',
                        'source histories'),
                derived('source_bins', key, ('born',), f'{p}source_bins', '0/1', 'i1', 'mask',
                        'meta'),
                derived('column_rel_error', key, ('born',), f'{p}column_rel_error', '1',
                        sign='relerr'),
                derived('mesh_dims', key, ('xyz',), f'{p}mesh_dims', '1 ((nr, nphi, nz))', 'int',
                        'positive', 'meta'),
                derived('mesh_origin', key, ('xyz',), f'{p}mesh_origin', 'cm', 'f8', 'any',
                        'meta'),
                derived('bin_volume', key, ('dest',), f'{p}bin_volume_cm3', 'cm^3', 'f8',
                        'positive', 'meta'),
                derived('salt_volume', key, ('dest',), f'{p}salt_volume_cm3', 'cm^3', 'f8',
                        'nonneg', 'meta'),
                derived('salt_eq_volume', key, ('dest',), f'{p}salt_eq_volume_cm3', 'cm^3', 'f8',
                        'nonneg', 'meta'),
                derived('fueled_bins', key, ('dest',), f'{p}fueled_bins', '0/1', 'i1', 'mask',
                        'meta')]
    out.append(tally('nu_fission_global', None, (), 'nu_fission_global', U_PER_SN, sfx))
    return out


def mg_fixed_source_mesh(manifest: dict) -> str:
    """Mesh key of a TFM-C MG fixed-source kernel: ``mesh_key``, which must
    be the one mesh its manifest declares."""
    keys = _mg_mesh_keys(manifest)
    key = manifest.get('mesh_key')
    if keys != [key]:
        raise TFMDataError(f'TFM-C MG fixed-source kernel: mesh_key {key!r} is not the one '
                           f'declared mesh {keys}')
    return key


def ce_fixed_source_mesh(manifest: dict) -> str:
    """Mesh key of a TFM-C P7 CE fixed-source kernel: ``mesh_key``, which
    must be the one mesh its manifest declares and a TFM-B mesh of the P3
    exports (``A`` or ``R1``)."""
    meshes = manifest.get('meshes') if isinstance(manifest, dict) else None
    key = manifest.get('mesh_key') if isinstance(manifest, dict) else None
    if not isinstance(meshes, dict) or list(meshes) != [key] or key not in TFM_C_CE_MESH_KEYS:
        raise TFMDataError(f'TFM-C CE fixed-source kernel: mesh_key {key!r} is not the one '
                           f'declared mesh {sorted(meshes or {})} or not one of '
                           f'{list(TFM_C_CE_MESH_KEYS)}')
    return key


def tk_fixed_source_mesh(manifest: dict) -> str:
    """Mesh key of a TFM-MSRE P10 time-binned kernel: ``mesh_key``, which must
    be the one mesh its manifest declares, a cylindrical descriptor whose key
    matches ``[A-Z][A-Z0-9]{0,7}`` (the MSRE export meshes, C2 or C1)."""
    try:
        keys = _cyl_mesh_keys(manifest if isinstance(manifest, dict) else {})
    except TFMDataError as exc:
        raise TFMDataError(str(exc).replace('TFM-MSRE export', 'TFM-MSRE time-binned kernel')
                           ) from None
    key = manifest.get('mesh_key')
    if keys != [key]:
        raise TFMDataError(f'TFM-MSRE time-binned kernel: mesh_key {key!r} is not the one '
                           f'declared mesh {keys}')
    return key


def _fields_msre_time_kernel(producer: Producer, manifest: dict) -> list:
    """TFM-MSRE P10 kernel: the TRIGA CE kernel fields on its cylindrical mesh,
    with ``mesh_dims`` (nr, nphi, nz) and ``mesh_origin`` as meta fields."""
    m = tk_fixed_source_mesh(manifest)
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
            derived('mesh_dims', m, ('xyz',), 'mesh_dims', '1 ((nr, nphi, nz))', 'int',
                    'positive', 'meta'),
            derived('mesh_origin', m, ('xyz',), 'mesh_origin', 'cm', 'f8', 'any', 'meta')]


def _fields_kernel(producer: Producer, m: str) -> list:
    """Fields of a one-mesh fixed-source kernel with unprefixed keys (the
    TFM-C MG and CE kernels) on mesh ``m``."""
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


def _fields_mg_fixed_source(producer: Producer, manifest: dict) -> list:
    return _fields_kernel(producer, mg_fixed_source_mesh(manifest))


def _fields_ce_fixed_source(producer: Producer, manifest: dict) -> list:
    return _fields_kernel(producer, ce_fixed_source_mesh(manifest))


def dc_source_table_sha256(terms) -> str:
    """sha256 of a delayed-column source table (the list of term dicts) as
    canonical JSON (sorted keys, no spaces, shortest float repr): the
    identity the kernel manifest and its run spec record."""
    text = json.dumps(terms, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def fixed_source_mesh(producer: Producer, manifest: dict) -> str:
    """Mesh key of a fixed-source kernel: 'A' (TFM-B P2), the manifest's
    ``mesh_key`` (TFM-C MG; TFM-C CE: A or R1; TFM-MSRE P10: C2 or C1)."""
    if producer is TFM_C_MG_FIXED_SOURCE:
        return mg_fixed_source_mesh(manifest)
    if producer in CE_PRODUCERS:
        return ce_fixed_source_mesh(manifest)
    if producer in TK_PRODUCERS:
        return tk_fixed_source_mesh(manifest)
    return 'A'


def field_specs(producer: Producer, manifest: dict) -> list:
    """Canonical fields of an artifact of this producer (P2/P3 and the MG
    exports: for the meshes its manifest declares)."""
    if producer is TFM_A_V2:
        return _fields_tfm_a(producer)
    if producer is TFM_B_P2_FIXED_SOURCE:
        return _fields_fixed_source(producer)
    if producer is TFM_C_MG_EIGEN:
        return _fields_mg_eigen(producer, manifest)
    if producer in CYL_PRODUCERS:
        return _fields_msre_eigen(producer, manifest)
    if producer in DC_PRODUCERS:
        return _fields_msre_dc(producer, manifest)
    if producer is TFM_C_MG_FIXED_SOURCE:
        return _fields_mg_fixed_source(producer, manifest)
    if producer in CE_PRODUCERS:
        return _fields_ce_fixed_source(producer, manifest)
    if producer in TK_PRODUCERS:
        return _fields_msre_time_kernel(producer, manifest)
    return _eigen_fields_b(producer, manifest)


# ---------------------------------------------------------------------- meshes

def _mesh_from(key: str, m: dict) -> Mesh:
    try:
        dims = tuple(int(x) for x in m['dims'])
        ll = tuple(float(x) for x in m['lower_left'])
        ur = tuple(float(x) for x in m['upper_right'])
    except (KeyError, TypeError, ValueError) as exc:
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


def manifest_meshes(producer: Producer, manifest: dict, spec: dict | None = None,
                    npz_dims=None) -> dict:
    """Meshes of an artifact. TFM-A: ``mesh_binning``; P2/P3 and the MG
    exports: ``meshes``; fixed-source check: mesh A of the run's
    ``tfm_b_spec.json`` (``spec``, verified by the caller), else the npz
    ``mesh_dims`` without corners."""
    if producer is TFM_A_V2:
        return {'A': _mesh_from('A', manifest.get('mesh_binning') or {})}
    if producer is TFM_B_P2_FIXED_SOURCE:
        if spec is not None:
            return {'A': _mesh_from('A', (spec.get('meshes') or {}).get('A') or {})}
        if npz_dims is None:
            raise TFMDataError('fixed-source check: no mesh descriptor available')
        return {'A': Mesh('A', tuple(int(x) for x in npz_dims))}
    if producer in CYL_PRODUCERS or producer in DC_PRODUCERS or producer in TK_PRODUCERS:
        return {k: _cyl_mesh_from(k, v) for k, v in (manifest.get('meshes') or {}).items()}
    return {k: _mesh_from(k, v) for k, v in (manifest.get('meshes') or {}).items()}


# --------------------------------------------------------------- fixed strings

def fixed_strings(producer: Producer, manifest: dict, fields: list) -> dict:
    """{'<check>': (manifest path tuple, expected value)} per producer;
    entries whose expected value is the marker ``None`` mean 'this producer
    writes none' and are recorded as such."""
    if producer is TFM_A_V2:
        return {'normalization_basis': (('normalization_basis',), TFM_A_NORMALIZATION),
                'flat_index': (('orientation', 'flat_mesh_bin_index'), FLAT_INDEX),
                'orientation': (('orientation',), TFM_A_ORIENTATION),
                'group_structure': (('group_structure',), TFM_A_GROUP_STRUCTURE),
                'mesh_type': (('mesh_binning', 'type'), 'regular'),
                'not_lambda_eff': (('time_approximation', 'is_lambda_eff'), False),
                'units': None}
    if producer is TFM_B_P2_FIXED_SOURCE:
        return {'normalization_basis': None,
                'flat_index': (('kernel_export', 'flat_mesh_index'), FLAT_INDEX),
                'kernel_file': (('kernel_export', 'file'), producer.npz_name),
                'units_layout': (('kernel_export', 'layout'), FS_LAYOUT),
                'convention': (('kernel_adequacy', 'convention'), FS_CONVENTIONS_TFM_B)}
    if producer is TFM_C_MG_FIXED_SOURCE:
        key = mg_fixed_source_mesh(manifest)
        return {'normalization_basis': (('normalization_basis',), TFM_C_MG_FS_NORMALIZATION),
                'flat_index': (('kernel_export', 'flat_mesh_index'), FLAT_INDEX),
                'mesh_bin_order': (('mesh_bin_order',), FLAT_INDEX),
                f'flat_index_{key}': (('meshes', key, 'flat_index'), FLAT_INDEX),
                f'mesh_type_{key}': (('meshes', key, 'type'), 'regular'),
                'kernel_file': (('kernel_export', 'file'), producer.npz_name),
                'units_layout': (('kernel_export', 'layout'), FS_LAYOUT),
                'convention': (('convention',), FS_CONVENTION)}
    if producer in CE_PRODUCERS:
        key = ce_fixed_source_mesh(manifest)
        return {'normalization_basis': (('normalization_basis',), TFM_C_CE_FS_NORMALIZATION),
                'energy_mode': (('energy_mode',), TFM_C_CE_ENERGY_MODE),
                'flat_index': (('kernel_export', 'flat_mesh_index'), FLAT_INDEX),
                'mesh_bin_order': (('mesh_bin_order',), FLAT_INDEX),
                f'flat_index_{key}': (('meshes', key, 'flat_index'), FLAT_INDEX),
                f'mesh_type_{key}': (('meshes', key, 'type'), 'regular'),
                'kernel_file': (('kernel_export', 'file'), producer.npz_name),
                'units_layout': (('kernel_export', 'layout'), FS_LAYOUT),
                'convention': (('convention',), FS_CONVENTION)}
    if producer in TK_PRODUCERS:
        key = tk_fixed_source_mesh(manifest)
        return {'normalization_basis': (('normalization_basis',), TFM_MSRE_TK_NORMALIZATION),
                'energy_mode': (('energy_mode',), TFM_MSRE_ENERGY_MODE),
                'flat_index': (('kernel_export', 'flat_mesh_index'), CYL_FLAT_INDEX),
                'mesh_bin_order': (('mesh_bin_order',), CYL_FLAT_INDEX),
                f'flat_index_{key}': (('meshes', key, 'flat_index'), CYL_FLAT_INDEX),
                f'mesh_type_{key}': (('meshes', key, 'type'), 'cylindrical'),
                'kernel_file': (('kernel_export', 'file'), producer.npz_name),
                'units_layout': (('kernel_export', 'layout'), TFM_MSRE_TK_LAYOUT),
                'convention': (('convention',), TFM_MSRE_TK_CONVENTION),
                'run_mode': (('settings', 'run_mode'), 'fixed source')}
    if producer in CYL_PRODUCERS:
        out = {'normalization_basis': (('normalization_basis',), TFM_B_NORMALIZATION),
               'flat_index': (('mesh_bin_order',), CYL_FLAT_INDEX),
               'orientation': (('orientation',), TFM_MSRE_ORIENTATION),
               'units': (('units',), TFM_MSRE_UNITS),
               'ifp': (('ifp',), TFM_MSRE_IFP),
               'energy_mode': (('energy_mode',), TFM_MSRE_ENERGY_MODE),
               'fueled_threshold': (('volume_record', 'fueled_tau'), TFM_MSRE_FUELED_TAU)}
        for k in manifest.get('meshes') or {}:
            out[f'flat_index_{k}'] = (('meshes', k, 'flat_index'), CYL_FLAT_INDEX)
            out[f'mesh_type_{k}'] = (('meshes', k, 'type'), 'cylindrical')
            out[f'prefix_{k}'] = (('meshes', k, 'prefix'), mesh_prefix(producer, k))
        if manifest.get('tally_set') == BT_MOMENT_TALLY_SET_MSRE:
            # TASK-20261121-03 P1b (tools/tfm_msre.py BT_MOM_LAYOUT): the orientation stays
            # the P2 one; the born-type moment layout is the manifest's own key
            out['born_type_moment_arrays'] = (('born_type_moment_arrays', 'arrays'),
                                              {k: list(v) for k, v in BT_MOMENT_DIMS.items()})
        return out
    if producer in DC_PRODUCERS:
        out = {'normalization_basis': (('normalization_basis',), TFM_MSRE_DC_NORMALIZATION),
               'flat_index': (('mesh_bin_order',), CYL_FLAT_INDEX),
               'orientation': (('orientation',), TFM_MSRE_DC_ORIENTATION),
               'units': (('units',), TFM_MSRE_DC_UNITS),
               'energy_mode': (('energy_mode',), TFM_MSRE_ENERGY_MODE),
               'fueled_threshold': (('volume_record', 'fueled_tau'), TFM_MSRE_FUELED_TAU),
               'run_mode': (('settings', 'run_mode'), 'fixed source'),
               'source_mesh': (('source', 'mesh'), TFM_MSRE_DC_SOURCE_MESH),
               'source_rejection_fraction': (('source', 'source_rejection_fraction'),
                                             TFM_MSRE_DC_SOURCE_REJECTION_FRACTION)}
        for k in manifest.get('meshes') or {}:
            out[f'flat_index_{k}'] = (('meshes', k, 'flat_index'), CYL_FLAT_INDEX)
            out[f'mesh_type_{k}'] = (('meshes', k, 'type'), 'cylindrical')
            out[f'prefix_{k}'] = (('meshes', k, 'prefix'), mesh_prefix(producer, k))
        return out
    if producer is TFM_C_MG_EIGEN:
        out = {'normalization_basis': (('normalization_basis',), TFM_B_NORMALIZATION),
               'flat_index': (('mesh_bin_order',), FLAT_INDEX),
               'orientation': (('orientation',), TFM_C_MG_ORIENTATION),
               'units': (('units',), TFM_C_MG_UNITS),
               'ifp': (('ifp',), TFM_C_MG_IFP)}
        for k in manifest.get('meshes') or {}:
            out[f'flat_index_{k}'] = (('meshes', k, 'flat_index'), FLAT_INDEX)
            out[f'mesh_type_{k}'] = (('meshes', k, 'type'), 'regular')
            out[f'prefix_{k}'] = (('meshes', k, 'prefix'), mesh_prefix(producer, k))
        return out
    out = {'normalization_basis': (('normalization_basis',), TFM_B_NORMALIZATION),
           'flat_index': (('mesh_bin_order',), FLAT_INDEX)}
    for k in manifest.get('meshes') or {}:
        out[f'flat_index_{k}'] = (('meshes', k, 'flat_index'), FLAT_INDEX)
        out[f'mesh_type_{k}'] = (('meshes', k, 'type'), 'regular')
    if producer is TFM_B_P2_EIGEN:
        out['orientation'] = (('orientation',), TFM_B_P2_ORIENTATION)
        out['units'] = (('units',), TFM_B_UNITS)
    else:
        out['orientation_born_type'] = (('orientation', 'born_type'), TFM_B_P3_BORN_TYPE)
        out['orientation_p2_arrays'] = (('orientation', 'p2_arrays'), TFM_B_P3_P2_ARRAYS)
        axes = {_stem(f): list(f.dims) for f in fields
                if f.name.startswith('bt_') or f.name == 'delayed_nu_fission_rowmom'}
        out['orientation_axes'] = (('orientation', 'axes'), axes)
        out['units'] = (('units',), TFM_B_P3_UNITS)
    return out


def _stem(f: FieldSpec) -> str:
    """Producer key stem of a field: the mean key without '_mean', or the
    single key of a derived field."""
    if 'mean' in f.stats:
        return f.key('mean')[:-len('_mean')]
    return f.key(f.stats[0])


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


# ------------------------------------------------- ex-core detector kernels (X6)
# TASK-20261202-03 X7: the reader of the X6 MSRE ex-core detector kernel
# (``tools/excore_openmc.py check``, producer ``excore_kernel_v1``). It is not
# a TFM export and not in :data:`PRODUCERS` (its manifest names the producer
# in ``producer`` and carries ``schema_version``, not the
# (phase, kind, artifact_schema_version) triple): :func:`open_artifact
# <msrnoise.tfm.validate.open_artifact>` and the check CLI are unchanged. The
# constants are copies of the strings the exporter writes.

EXCORE_KERNEL_PRODUCER = 'excore_kernel_v1'
EXCORE_KERNEL_KIND = 'excore kernel export'
EXCORE_KERNEL_SCHEMA = 1
EXCORE_KERNEL_MANIFEST = 'manifest.json'
EXCORE_KERNEL_NPZ = 'excore_kernel.npz'
EXCORE_KERNEL_CONVENTION = 'exp(+i omega t); a delay t is a factor exp(-i omega t)'
EXCORE_KERNEL_MESH_KEYS = re.compile(r'^[A-Z][A-Z0-9]{0,7}$')
EXCORE_KERNEL_MESH_ARRAYS = ('A_mean', 'M_mean', 's', 's_zero', 'G', 'r_edges', 'phi_edges',
                             'z_edges', 'mesh_origin', 'mesh_dims')


def read_excore_kernel(path, *, sha256: str) -> dict:
    """Read and check one X6 ex-core detector kernel (producer
    ``excore_kernel_v1``): ``path`` is the kernel directory or its
    ``manifest.json``; ``sha256`` (required) pins ``excore_kernel.npz``.

    Refused (:class:`~msrnoise.tfm.layout.TFMDataError`): another producer,
    kind or schema version, another convention; an npz whose sha256 differs
    from the pin or from the manifest's ``kernel_export.sha256``; a missing
    or malformed array; detector names that are not unique or differ from the
    manifest's; time edges that are not finite, from 0 and strictly
    increasing, or differ from the manifest's ``time_edges_s``; per mesh a
    descriptor that is not cylindrical or differs from the npz edges, origin
    or dims, arrays of the wrong shape, non-finite values, negative ``A``,
    ``M0``, ``M1``, ``M2`` or ``s``, ``s_zero`` other than ``s == 0``, and
    ``G``, ``A`` or ``M0`` nonzero where ``s_zero``; a top-level
    ``mesh_bin_order`` or a per-mesh ``flat_index`` that is missing or not
    :data:`~msrnoise.tfm.layout.CYL_FLAT_INDEX` (``layout`` and
    ``normalization`` are not compared).

    Returns ``{'manifest', 'manifest_path', 'manifest_sha256', 'npz_path',
    'npz_sha256', 'detector_names' (tuple), 'edges' (K + 1,), 'meshes':
    {key: {'mesh': CylindricalMesh, 'A': (D, n, K), 'M': (3, D, n), 's': (n,),
    's_zero': (n,), 'G': (D, n)}}}``, arrays read-only."""
    pin = str(sha256).lower()
    if not re.fullmatch(r'[0-9a-f]{64}', pin):
        raise TFMDataError(f'ex-core kernel: sha256 pin {sha256!r} is not 64 hex digits')
    p = Path(path)
    mpath = p / EXCORE_KERNEL_MANIFEST if p.is_dir() else p
    if not mpath.is_file():
        raise TFMDataError(f'{p}: ex-core kernel manifest missing ({EXCORE_KERNEL_MANIFEST})')
    try:
        raw = mpath.read_bytes()
        man = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise TFMDataError(f'{mpath}: unreadable manifest: {exc}') from exc
    if not isinstance(man, dict):
        raise TFMDataError(f'{mpath}: manifest is not a JSON object')
    got = (man.get('producer'), man.get('kind'), man.get('schema_version'))
    want = (EXCORE_KERNEL_PRODUCER, EXCORE_KERNEL_KIND, EXCORE_KERNEL_SCHEMA)
    if got != want:
        raise TFMDataError(f'{mpath}: producer/kind/schema_version {got} is not the ex-core '
                           f'kernel {want}')
    if man.get('convention') != EXCORE_KERNEL_CONVENTION:
        raise TFMDataError(f'{mpath}: convention {man.get("convention")!r} is not '
                           f'{EXCORE_KERNEL_CONVENTION!r}')
    ke = man.get('kernel_export')
    if not isinstance(ke, dict) or ke.get('file') != EXCORE_KERNEL_NPZ:
        raise TFMDataError(f'{mpath}: kernel_export.file is not {EXCORE_KERNEL_NPZ!r}')
    npz = mpath.parent / EXCORE_KERNEL_NPZ
    if not npz.is_file():
        raise TFMDataError(f'{npz}: missing')
    digest = sha256_file(npz)
    if digest != pin:
        raise TFMDataError(f'{npz}: sha256 {digest} differs from the pin {pin}')
    if ke.get('sha256') != digest:
        raise TFMDataError(f'{npz}: sha256 {digest} differs from the manifest\'s '
                           f'kernel_export.sha256 {ke.get("sha256")!r}')
    order = man.get('mesh_bin_order')
    if not isinstance(order, str) or order != CYL_FLAT_INDEX:
        raise TFMDataError(f'{mpath}: mesh_bin_order {order!r} is not {CYL_FLAT_INDEX!r}')
    mesh_desc = man.get('meshes')
    if not isinstance(mesh_desc, dict) or not mesh_desc:
        raise TFMDataError(f'{mpath}: no meshes')
    for key in mesh_desc:
        if not EXCORE_KERNEL_MESH_KEYS.fullmatch(str(key)):
            raise TFMDataError(f'{mpath}: mesh key {key!r} is not [A-Z][A-Z0-9]{{0,7}}')
        fi = mesh_desc[key].get('flat_index') if isinstance(mesh_desc[key], dict) else None
        if not isinstance(fi, str) or fi != CYL_FLAT_INDEX:
            raise TFMDataError(f'{mpath}: mesh {key}: flat_index {fi!r} is not '
                               f'{CYL_FLAT_INDEX!r}')
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}

    def need(key):
        if key not in arrays:
            raise TFMDataError(f'{npz}: key {key!r} missing')
        return arrays[key]

    def real(key, shape=None, ndim=None):
        a = need(key)
        if a.dtype.kind not in 'fiu' or (ndim is not None and a.ndim != ndim) \
                or (shape is not None and a.shape != shape):
            raise TFMDataError(f'{npz}: {key} has dtype {a.dtype} and shape {a.shape}; '
                               f'expected real {shape if shape is not None else f"{ndim}-D"}')
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise TFMDataError(f'{npz}: {key} is not finite')
        return a

    names_a = need('detector_names')
    if names_a.dtype.kind != 'U' or names_a.ndim != 1 or names_a.size < 1:
        raise TFMDataError(f'{npz}: detector_names must be a nonempty 1-D string array')
    names = tuple(str(x) for x in names_a)
    if len(set(names)) != len(names):
        raise TFMDataError(f'{npz}: detector names {list(names)} are not unique')
    dets = man.get('detectors')
    if not isinstance(dets, list) or [d.get('name') if isinstance(d, dict) else None
                                      for d in dets] != list(names):
        raise TFMDataError(f'{mpath}: manifest detectors differ from the npz detector_names '
                           f'{list(names)}')
    edges = real('edges_s', ndim=1)
    if edges.size < 2 or edges[0] != 0.0 or not np.all(np.diff(edges) > 0):
        raise TFMDataError(f'{npz}: edges_s must start at 0 and increase strictly')
    me = man.get('time_edges_s')
    if not isinstance(me, list) or len(me) != edges.size \
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in me) \
            or not np.array_equal(np.asarray(me, dtype=float), edges):
        raise TFMDataError(f'{npz}: edges_s differ from the manifest\'s time_edges_s')
    nd, nk = len(names), edges.size - 1
    meshes = {}
    for key, desc in mesh_desc.items():
        mesh = _cyl_mesh_from(key, desc)
        pre = f'{key}_'
        for name, val in (('r_edges', mesh.r_edges), ('phi_edges', mesh.phi_edges),
                          ('z_edges', mesh.z_edges), ('mesh_origin', mesh.origin)):
            a = real(pre + name, ndim=1)
            if not np.array_equal(a, np.asarray(val, dtype=float)):
                raise TFMDataError(f'{npz}: {pre}{name} differs from the manifest mesh {key}')
        dims = need(pre + 'mesh_dims')
        if dims.dtype.kind not in 'iu' or tuple(int(x) for x in dims.ravel()) != mesh.dims \
                or dims.shape != (3,):
            raise TFMDataError(f'{npz}: {pre}mesh_dims differ from the mesh {key} dims '
                               f'{mesh.dims}')
        n = mesh.n_bins
        a = real(pre + 'A_mean', (nd, n, nk))
        m = real(pre + 'M_mean', (3, nd, n))
        s = real(pre + 's', (n,))
        g = real(pre + 'G', (nd, n))
        sz = need(pre + 's_zero')
        if sz.dtype != bool or sz.shape != (n,):
            raise TFMDataError(f'{npz}: {pre}s_zero must be a bool array of shape ({n},)')
        if np.any(a < 0) or np.any(m < 0) or np.any(s < 0):
            raise TFMDataError(f'{npz}: mesh {key}: negative A, M0, M1, M2 or s')
        if not np.array_equal(sz, s == 0):
            raise TFMDataError(f'{npz}: {pre}s_zero is not s == 0')
        if np.any(g[:, sz] != 0):
            raise TFMDataError(f'{npz}: {pre}G is nonzero where s_b = 0')
        if np.any(a[:, sz, :] != 0):
            raise TFMDataError(f'{npz}: mesh {key}: {pre}A_mean is nonzero where s_b = 0 '
                               f'(the response there would be dropped)')
        if np.any(m[0][:, sz] != 0):
            raise TFMDataError(f'{npz}: mesh {key}: {pre}M_mean moment 0 is nonzero where '
                               f's_b = 0 (the response there would be dropped)')
        entry = {'mesh': mesh, 'A': a, 'M': m, 's': s, 's_zero': np.array(sz), 'G': g}
        for v in entry.values():
            if isinstance(v, np.ndarray):
                v.flags.writeable = False
        meshes[key] = entry
    edges.flags.writeable = False
    return {'manifest': man, 'manifest_path': str(mpath),
            'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'npz_path': str(npz),
            'npz_sha256': digest, 'detector_names': names, 'edges': edges, 'meshes': meshes}
