"""TFM-C P1 (msrnoise.tfm): readers, canonical dataset and refusal checks.

Card TASK-20261002-02, phase P1. Everything here runs on synthetic exports
written by the helpers below into pytest's tmp_path; nothing is committed as
data, no OpenMC is needed, and h5py is used only by the tests that
``importorskip`` it.

Synthetic exports (one builder per registered producer):

* TFM-A v2, TFM-B P2 eigenvalue v1, TFM-B P3 eigenvalue v1 and the TFM-B P2
  fixed-source check v1, each with its manifest, provenance chain (run_info,
  spec / mesh spec files, sha256-linked), fixed strings and exporter
  self-check records, written as literal copies of what the exporters write
  (tools/tfm_a.py, tools/tfm_b.py, tools/tfm_b_p3.py), not taken from the
  package.
* Non-cubic meshes: A 3x2x2 (12 bins, 7 with births), R1 2x1x3 (6 bins = the
  number of families, so a (dest, born, family) permutation keeps the shape
  and only values catch it; one bin without births), R2 1x2x4 (8 bins).
* Values are physical (rank-one production u_d v_b normalised to unit total,
  so production per birth ~ 1 and absorption per birth ~ 0.98) times an
  index code ``1 + DELTA * code`` that is unique per element and uses the
  axis COORDINATES (family 1..6, born type 0..6, moment 0..2, flat mesh
  index), so the canonical tests evaluate the expected arrays on the
  reader's own axis coordinates.
* Derived arrays (birth fractions, born-type reductions, transfer, column
  status / relative error, decay constants, generation time, the order-F
  inverse-velocity view, the fixed-source histogram and its moments) are
  recomputed here the way the exporters define them.
* The P3 mesh-A data carry one status-2 column (births, no tally: born type
  6 in bin 3) and one status-3 column (tally, no births: no family-5 births
  in bin 6; family 5's other bins carry that share, so every family keeps
  the same mesh-summed / global delayed production ratio), and every
  inactive bin is an empty (all-zero) column.
* Gate records cite a neutrality manifest (path + sha256) that passed and
  names the clean-base statepoint its build reproduced, as the real
  gates_v2 records do.
* Transposed variants (``transpose=('A',)`` etc.) transpose the primary
  (dest, born) data before the derived arrays are built, so only the
  transposition physics check can fire: mesh A has absorbing bins without
  births (absorption per birth of a transposed matrix up to 3.8), R1 and the
  fixed-source kernel have row/column profiles that differ (transposed
  production per birth up to 5.5 and 9.8).

Test groups: package boundaries (sys.modules block in a child process + AST
scan), registry and the fixed-string copies, canonical arrays per producer, a
negative fixture per check (exact refusal sets; a negative mean in every
tally), threshold boundaries, family order (decay-constant order and the
per-family ratio, consistent family permutations), the h5 copy, set-level
checks (independence, compatibility incl. gate-record build linkage through
one verified neutrality reference, fixed-source binding incl. the no-kernel
share limit, dims-only meshes and duplicate labels, require_kinetics) and the
CLI (exit 0/2, fresh directory, manifest last, pins matched by real path,
usage errors that write nothing, --compare-h5 without h5py).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import msrnoise
from msrnoise import tfm
from msrnoise.tfm import validate as tfm_validate

ROOT = Path(__file__).resolve().parents[1]
TFM_SRC = Path(tfm.__file__).resolve().parent
PYPATH = str(Path(msrnoise.__file__).resolve().parents[1])

# ------------------------------------------------------------------ constants
NF, NT, NM = 6, 7, 3
BETA = 0.0065
FAM = np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])          # sums to 1
BETA_F = BETA * FAM
W_T = np.concatenate([[1.0 - BETA], BETA_F])                        # born-type shares
LAM = np.array([0.0125, 0.0318, 0.109, 0.317, 1.35, 8.64])          # 1/s
TM = 5.0e-5                     # moment time scale [s]
TA = 4.0e-5                     # absorption moment time scale [s]
DELTA = 0.05                    # index-code amplitude
EPSP = 3.0e-7                   # prompt score = (1 - EPSP) nu - delayed
ABS_TOTAL = 0.98                # absorption per birth of the pristine data
KEFF = (1.0071, 0.0004)
STD_FRAC = 0.02
STATUS2 = (6, 3)                # (born type, born bin) on A: births, no tally
STATUS3 = (5, 6)                # (born type, bin) on A: tally, no births

BUILD_1 = ('1' * 64, 'a' * 40)  # (libopenmc sha256, printed commit hash)
BUILD_2 = ('2' * 64, 'b' * 40)
EXE_SHA = 'c' * 64              # shared executable sha (does not identify a build)
DECK = 'd' * 64
XS = 'e' * 64
INPUTS = {'geometry.xml': '3' * 64, 'materials.xml': '4' * 64, 'settings.xml': '5' * 64,
          'tallies.xml': '6' * 64}
BUDGET = {'n_batches': 40, 'n_inactive': 10, 'n_particles': 1000, 'n_realizations': 30}

# literal copies of the exporter strings (tools/tfm_a.py, tools/tfm_b.py, tools/tfm_b_p3.py)
FLAT = 'd = ix + nx*(iy + ny*iz), 0-based (OpenMC RegularMesh bin order, x fastest)'
NORM_A = ('per total source neutron (OpenMC active-batch tally means): M[d, b] is joint over '
          'birth bin b and destination bin d, not per neutron born in b; not per watt')
ORIENT_A = {
    'absorption_matrix': 'rows=destination bin, cols=birth bin',
    'delayed_nu_fission': '(destination, birth, family 1..6 -> axis 0..5)',
    'fission_matrix': 'rows=destination bin, cols=birth bin',
    'flat_mesh_bin_index': FLAT,
    'inverse_velocity': "(destination,) flat vector on the matrices' destination axis",
    'inverse_velocity_xyz': "[ix, iy, iz] = inverse_velocity.reshape((nx, ny, nz), order='F')",
    'openmc_tally_order': ('first filter slowest: flat bin b*n + d for [MeshBorn, Mesh], '
                           '(b*n + d)*6 + f for [MeshBorn, Mesh, DelayedGroup], d for [Mesh]; '
                           'n = nx*ny*nz'),
}
NORM_B = ('per total source neutron (OpenMC active-batch tally means), joint over birth bins: '
          'M[d, b] = s_b G[d, b]; fission matrix G = M diag(1/s) on bins with s_b > 0, '
          's = rowsum(M0_total)/sum(M0_total)')
ORIENT_P2 = {
    'delayed_moment': '(moment, dest, born, family 1..6 -> axis 0..5)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'matrices': '(dest, born)',
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'openmc_flat_layout': ('first filter slowest, e.g. ((b*n + d)*6 + f)*3 + m for [MeshBorn, '
                           'Mesh, DelayedGroup, LifetimeMoment]'),
    'r2_nu_fission_rowmom': '(moment, dest): Mesh x LifetimeMoment, summed over all births',
}
UNITS_B = {'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
           'decay-rate': '1/s per source neutron', 'inverse-velocity': 's per source neutron',
           'mesh coordinates': 'cm'}
UNITS_P3 = dict(UNITS_B, **{
    'bt_*': 'per total source neutron (base score units)',
    'bt_absorption_mom': 'absorptions x s^m per source neutron',
    'bt_birth_fraction': 'fraction of all births (sum over type and dest = 1)',
    'bt_transfer_nu_fission': 'neutrons produced in dest per type-t birth in born'})
_BT_AXES = {'bt_birth_fraction': ['born_type', 'dest'],
            'bt_column_rel_error': ['born_type', 'born'],
            'bt_column_status': ['born_type', 'born'],
            'bt_delayed_nu_fission': ['born_type', 'dest', 'born', 'family'],
            'bt_nu_fission': ['born_type', 'dest', 'born'],
            'bt_prompt_nu_fission': ['born_type', 'dest', 'born'],
            'bt_transfer_nu_fission': ['born_type', 'dest', 'born']}
ORIENT_P3 = {
    'axes': dict({'bt_absorption_mom': ['born_type', 'moment', 'dest', 'born'],
                  'r1_delayed_nu_fission_rowmom': ['moment', 'dest', 'family']},
                 **_BT_AXES, **{'r1_' + k: v for k, v in _BT_AXES.items()}),
    'born_type': '0 = prompt-born, 1..6 = born from delayed family i',
    'openmc_flat_layout': ('first filter slowest, e.g. ((t*n + b)*n + d)*6 + f for '
                           '[DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup]'),
    'p2_arrays': 'as tools/tfm_b.py (moment, dest, born[, family])',
}
FS_LAYOUT = {
    'A': ('(dest, born, time bin of edges_A_s): nu-fission per source neutron produced in time '
          'bin [t_j, t_j+1) after birth (t = 0 source)'),
    'M': '(moment, dest, born) LifetimeMoment n = 0..2',
    'hist_B': '(time bin of edges_B_s,) global',
    'time_bin_moments_B': '(moment, time bin of edges_B_s)',
}
FS_CONVENTION = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
EDGES_A = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])                # 5 kernel bins
EDGES_B = np.array([0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])   # 7 global bins

# ------------------------------------------------------------- mesh models

MESHES = {
    'A': {'dims': (3, 2, 2), 'll': (-30.0, -20.0, -10.0), 'ur': (30.0, 20.0, 10.0),
          'u': {0: 4.0, 1: 3.0, 3: 2.0, 4: 1.0, 6: 1.0, 9: 0.5, 10: 0.25}},
    'R1': {'dims': (2, 1, 3), 'll': (-8.0, -4.0, -12.0), 'ur': (8.0, 4.0, 12.0),
           'u': {0: 1.0, 1: 1.0, 2: 1.0, 4: 1.0, 5: 1.0},
           'v': {0: 1.0, 1: 1.0, 2: 1.0, 4: 1.0, 5: 0.15}},
    'R2': {'dims': (1, 2, 4), 'll': (-8.0, -4.0, -12.0), 'ur': (8.0, 4.0, 12.0),
           'u': {1: 1.0, 2: 2.0, 3: 3.0, 5: 3.0, 6: 2.0, 7: 1.0}},
}
# fixed-source run on A: births profile u, column profile v (transposed: up to 9.8)
FS_V = {0: 4.0, 1: 3.0, 3: 2.0, 4: 1.0, 6: 1.0, 9: 0.5, 10: 0.025}
RADIX = 16                      # > every mesh size used with codes (index code radix)


def code(d=0, b=0, f=0, m=0, t=0, j=0):
    """Unique per-element index code in (0, 1] from axis COORDINATES (family
    1..6, born type 0..6, moment 0..2, time bin j, flat mesh indices)."""
    idx = 1 + b + RADIX * (d + RADIX * (f + 8 * (m + 3 * (t + 7 * j))))
    return idx / float(RADIX * RADIX * 8 * 3 * 7 * 8)


class Model:
    """Physical rank-one production C u_d v_b on the active bins of a mesh."""

    def __init__(self, key, spec, v=None):
        self.key = key
        self.dims = tuple(spec['dims'])
        self.ll, self.ur = tuple(spec['ll']), tuple(spec['ur'])
        self.n = int(np.prod(self.dims))
        self.U = np.zeros(self.n)
        self.V = np.zeros(self.n)
        for i, x in spec['u'].items():
            self.U[i] = x
        for i, x in (v or spec.get('v') or spec['u']).items():
            self.V[i] = x
        self.C = 1.0 / (self.U.sum() * self.V.sum())
        self.active = self.U > 0
        # absorption: absorbing in every bin (also those without births)
        a = 1.0 + np.arange(self.n) % 3
        self.A = ABS_TOTAL * a / a.sum()
        self.Q = self.V / self.V.sum()

    def p(self, d, b):
        return self.C * self.U[d] * self.V[b]

    # ---- coordinate formulas (d, b flat indices; f 1..6; t 0..6; m 0..2)
    def nu(self, d, b):
        return self.p(d, b) * (1 + DELTA * code(d=d, b=b))

    def keep_nu(self, t, b):
        if self.key != 'A':
            return 1.0
        return np.where((t == STATUS2[0]) & (b == STATUS2[1]), 0.0, 1.0)

    def keep_de(self, d, f):
        """Mesh A: no family-5 delayed production into bin 6 (the status-3
        column: no type-5 births there). The other bins of that family carry
        the removed share (weight U[6] / sum U), so family 5's mesh total,
        and with it the mesh-summed / global delayed production ratio, stays
        that of the other families (the family-order check): the precursors
        are born elsewhere in the mesh, not lost."""
        if self.key != 'A':
            return 1.0
        f5, d6 = STATUS3
        comp = 1.0 / (1.0 - self.U[d6] / self.U.sum())
        return np.where(f == f5, np.where(d == d6, 0.0, comp), 1.0)

    def bt_nu(self, t, d, b):
        return W_T[t] * self.p(d, b) * (1 + DELTA * code(t=t, d=d, b=b)) * self.keep_nu(t, b)

    def bt_de(self, t, d, b, f):
        return (self.bt_nu(t, d, b) * BETA_F[f - 1] * (1 + DELTA * code(t=t, d=d, b=b, f=f))
                * self.keep_de(d, f))

    def bt_abs(self, t, m, d, b):
        return (W_T[t] * self.A[d] * self.Q[b] * TA ** m
                * (1 + DELTA * code(t=t, m=m, d=d, b=b)) * self.keep_nu(t, b))

    def mom(self, m, d, b):                     # n >= 1 moment rows (any data)
        return self.nu(d, b) * TM ** m * (1 + DELTA * code(m=m, d=d, b=b))

    def delayed_mom(self, m, d, b, f):
        return self.nu(d, b) * BETA_F[f - 1] * TM ** m * (1 + DELTA * code(m=m, d=d, b=b, f=f))

    def prompt_mom(self, m, d, b):
        return (1 - BETA - EPSP) * self.nu(d, b) * TM ** m * (1 + DELTA * code(m=m, d=d, b=b, t=1))

    def delayed(self, d, b, f):
        return self.nu(d, b) * BETA_F[f - 1] * (1 + DELTA * code(d=d, b=b, f=f))

    def absorption(self, d, b):
        return self.A[d] * self.Q[b] * (1 + DELTA * code(d=d, b=b, t=2))

    def nu_tl(self, d, b):
        return self.nu(d, b) * (1 + DELTA * code(d=d, b=b, t=3))

    def inv_velocity(self, d):
        return 1.0e-5 * (1 + code(d=d, t=4))


def grid(*vecs):
    return np.meshgrid(*[np.asarray(v) for v in vecs], indexing='ij')


def evaluate(fn, *vecs):
    return np.asarray(fn(*grid(*vecs)), dtype=float)


T_C, M_C, F_C = np.arange(NT), np.arange(NM), np.arange(1, NF + 1)


def _transpose_db(a, axes):
    """Swap the (dest, born) axes given as positions."""
    return np.swapaxes(a, *axes).copy()


# ------------------------------------------------------------- derived arrays

def birth_fraction(m0):
    row = m0.sum(axis=1)
    return row / row.sum()


def born_type_derived(nu, pr, de, nu_std):
    """bt_birth_fraction, transfer, column status and relative error as
    tools/tfm_b_p3.py defines them (M_0 = nu - sum_f delayed, clipped)."""
    de_f = de.sum(axis=3)
    rows_delayed = de.sum(axis=(0, 2)).T
    row0 = np.clip(nu - de_f, 0.0, None).sum(axis=(0, 2))
    rows = np.vstack([row0[None, :], rows_delayed])
    s = rows / rows.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.where((s > 0)[:, None, :], nu / np.where(s > 0, s, 1.0)[:, None, :], 0.0)
    colsum = nu.sum(axis=1)
    colsd = np.sqrt((nu_std ** 2).sum(axis=1))
    births, tallied = s > 0, colsum > 0
    status = np.zeros(s.shape, dtype=np.int8)
    status[births & tallied] = 1
    status[births & ~tallied] = 2
    status[~births & tallied] = 3
    rel = np.where(tallied, colsd / np.where(tallied, colsum, 1.0), -1.0)
    return s, g, status, rel


def std_of(a):
    return STD_FRAC * np.abs(a)


# ------------------------------------------------------------------ file I/O

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj) -> str:
    Path(path).write_text(json.dumps(obj, indent=1))
    return sha256(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_npz(path, arrays):
    np.savez(path, **arrays)


def save_h5(path, arrays):
    h5py = pytest.importorskip('h5py')
    with h5py.File(path, 'w') as f:
        for k, v in arrays.items():
            f.create_dataset(k, data=v)


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def mesh_record(model):
    return {'dims': list(model.dims), 'flat_index': FLAT, 'key': model.key,
            'lower_left': list(model.ll), 'n_bins': model.n, 'type': 'regular',
            'upper_right': list(model.ur)}


def binary_record(build):
    return {'commit_hash_printed': build[1], 'libopenmc': {'sha256': build[0]},
            'path': '/opt/fake/openmc/bin/openmc', 'sha256': EXE_SHA}


def statepoint_sha(tag, seed):
    return hashlib.sha256(f'{tag}-statepoint-seed{seed}'.encode()).hexdigest()


def _run_info(run_dir, tool, sp_name, sp_sha, build, xs, inputs):
    rec = {'tool': tool, 'returncode': 0, 'statepoints_sha256': {sp_name: sp_sha},
           'openmc_binary': binary_record(build), 'cross_sections': {'sha256': xs},
           'inputs_sha256': dict(inputs), 'openmc_clone_at_run': {'head': 'f' * 40},
           'run_dir': str(run_dir)}
    path = Path(run_dir) / ('tfm_a_run_info.json' if tool == 'tfm_a run' else 'run_info.json')
    return path, write_json(path, rec)


# --------------------------------------------------------------- exporters

class Export:
    """A written synthetic export: directory, manifest path, producer tag and
    the arrays written (producer keys)."""

    def __init__(self, root, manifest, producer, arrays, npz_name, h5_name=None):
        self.root = Path(root)
        self.manifest = Path(manifest)
        self.producer = producer
        self.arrays = arrays
        self.npz = self.root / npz_name
        self.h5 = self.root / h5_name if h5_name else None

    def m(self):
        return read_json(self.manifest)

    @property
    def manifest_sha(self):
        return sha256(self.manifest)

    def edit(self, fn):
        m = self.m()
        fn(m)
        write_json(self.manifest, m)

    def rewrite(self, fn):
        """Mutate the npz arrays and record the new sha in the manifest (only
        the targeted check then fires)."""
        arr = load_npz(self.npz)
        fn(arr)
        save_npz(self.npz, arr)
        self.arrays = arr
        self.rehash()

    def rehash(self):
        m = self.m()
        if self.producer == 'fs':
            m['kernel_export']['sha256'] = sha256(self.npz)
        else:
            m['artifacts_sha256'][self.npz.name] = sha256(self.npz)
            if self.h5 is not None and self.h5.is_file():
                m['artifacts_sha256'][self.h5.name] = sha256(self.h5)
        write_json(self.manifest, m)

    def edit_linked(self, key, fn):
        """Edit a sha-linked JSON (run_info, spec, mesh_spec) and re-link it in
        the manifest (content checks then fire, not the sha)."""
        m = self.m()
        if key == 'spec' and self.producer == 'fs':
            path = Path(m['run_info']['path']).parent / 'tfm_b_spec.json'
        else:
            path = Path(m[key]['path'])
        rec = read_json(path)
        fn(rec)
        sha = write_json(path, rec)
        if key == 'spec' and self.producer == 'fs':
            m['spec_sha256'] = sha
        else:
            m[key]['sha256'] = sha
        write_json(self.manifest, m)


def _eigen_arrays(kind, models, transpose):
    """Producer-key arrays of a P2 ('p2') or P3 ('p3') eigenvalue export."""
    arr, checks = {}, {}
    A, R1 = models['A'], models['R1']
    n = A.n
    d_, b_ = np.arange(n), np.arange(n)
    tp = lambda key, a, axes: _transpose_db(a, axes) if key in transpose else a  # noqa: E731
    mom12 = tp('A', np.stack([evaluate(A.mom, [m], d_, b_)[0] for m in (1, 2)]), (1, 2))
    if kind == 'p3':
        nu = tp('A', evaluate(A.bt_nu, T_C, d_, b_), (1, 2))
        de = tp('A', evaluate(A.bt_de, T_C, d_, b_, F_C), (1, 2))
        pr = (1 - EPSP) * nu - de.sum(axis=3)
        ab = tp('A', evaluate(A.bt_abs, T_C, M_C, d_, b_), (2, 3))
        m0, pr0, de0 = nu.sum(axis=0), pr.sum(axis=0), de.sum(axis=0)
        s, g, status, rel = born_type_derived(nu, pr, de, std_of(nu))
        arr.update(bt_nu_fission_mean=nu, bt_nu_fission_std=std_of(nu),
                   bt_prompt_nu_fission_mean=pr, bt_prompt_nu_fission_std=std_of(pr),
                   bt_delayed_nu_fission_mean=de, bt_delayed_nu_fission_std=std_of(de),
                   bt_absorption_mom_mean=ab, bt_absorption_mom_std=std_of(ab),
                   bt_birth_fraction=s, bt_transfer_nu_fission=g, bt_column_status=status,
                   bt_column_rel_error=rel)
        absorption = ab[:, 0].sum(axis=0) * (1 + DELTA * evaluate(
            lambda d, b: code(d=d, b=b, t=5), d_, b_))
        checks['A'] = {'sum_over_born_type_vs_P2_nu_max_rel': 0.0,
                       'sum_over_born_type_vs_P2_prompt_max_rel': 0.0,
                       'sum_over_born_type_vs_P2_delayed_max_rel': 0.0,
                       'birth_fraction_sum': 1.0}
    else:
        m0 = tp('A', evaluate(A.nu, d_, b_), (0, 1))
        pr0 = tp('A', evaluate(A.prompt_mom, [0], d_, b_)[0], (0, 1))
        de0 = tp('A', evaluate(A.delayed_mom, [0], d_, b_, F_C)[0], (0, 1))
        absorption = tp('A', evaluate(A.absorption, d_, b_), (0, 1))
    pr12 = tp('A', np.stack([evaluate(A.prompt_mom, [m], d_, b_)[0] for m in (1, 2)]), (1, 2))
    de12 = tp('A', np.stack([evaluate(A.delayed_mom, [m], d_, b_, F_C)[0] for m in (1, 2)]),
              (1, 2))
    mom = np.concatenate([m0[None], mom12])
    pmom = np.concatenate([pr0[None], pr12])
    dmom = np.concatenate([de0[None], de12])
    tl = tp('A', evaluate(A.nu_tl, d_, b_), (0, 1))
    inv = evaluate(A.inv_velocity, d_)
    arr.update(nu_fission_mom_mean=mom, nu_fission_mom_std=std_of(mom),
               prompt_nu_fission_mom_mean=pmom, prompt_nu_fission_mom_std=std_of(pmom),
               delayed_nu_fission_mom_mean=dmom, delayed_nu_fission_mom_std=std_of(dmom),
               nu_fission_tl_mean=tl, nu_fission_tl_std=std_of(tl),
               absorption_mean=absorption, absorption_std=std_of(absorption),
               inverse_velocity_mean=inv, inverse_velocity_std=std_of(inv),
               birth_fraction=birth_fraction(m0))
    # R1
    r = np.arange(R1.n)
    rmom12 = tp('R1', np.stack([evaluate(R1.mom, [m], r, r)[0] for m in (1, 2)]), (1, 2))
    if kind == 'p3':
        nu = tp('R1', evaluate(R1.bt_nu, T_C, r, r), (1, 2))
        de = tp('R1', evaluate(R1.bt_de, T_C, r, r, F_C), (1, 2))
        pr = (1 - EPSP) * nu - de.sum(axis=3)
        s, g, status, rel = born_type_derived(nu, pr, de, std_of(nu))
        arr.update(r1_bt_nu_fission_mean=nu, r1_bt_nu_fission_std=std_of(nu),
                   r1_bt_prompt_nu_fission_mean=pr, r1_bt_prompt_nu_fission_std=std_of(pr),
                   r1_bt_delayed_nu_fission_mean=de, r1_bt_delayed_nu_fission_std=std_of(de),
                   r1_bt_birth_fraction=s, r1_bt_transfer_nu_fission=g,
                   r1_bt_column_status=status, r1_bt_column_rel_error=rel)
        rm0, rpr0, rde = nu.sum(axis=0), pr.sum(axis=0), de.sum(axis=0)
        rowmom = np.concatenate([rde.sum(axis=1)[None], np.stack(
            [evaluate(lambda d, f: R1.delayed_mom(m, d, d, f), r, F_C) for m in (1, 2)])])
        arr.update(r1_delayed_nu_fission_rowmom_mean=rowmom,
                   r1_delayed_nu_fission_rowmom_std=std_of(rowmom))
        checks['R1'] = {'sum_over_born_type_vs_P2_nu_max_rel': 0.0,
                        'sum_over_born_type_vs_P2_prompt_max_rel': 0.0,
                        'sum_over_born_type_vs_P2_delayed_max_rel': 0.0,
                        'r1_rowmom0_vs_r1_delayed_rowsum_max_rel': 0.0,
                        'birth_fraction_sum': 1.0}
    else:
        rm0 = tp('R1', evaluate(R1.nu, r, r), (0, 1))
        rpr0 = tp('R1', evaluate(R1.prompt_mom, [0], r, r)[0], (0, 1))
        rde = tp('R1', evaluate(R1.delayed, r, r, F_C), (0, 1))
    rpr12 = tp('R1', np.stack([evaluate(R1.prompt_mom, [m], r, r)[0] for m in (1, 2)]), (1, 2))
    rmom = np.concatenate([rm0[None], rmom12])
    rpmom = np.concatenate([rpr0[None], rpr12])
    arr.update(r1_nu_fission_mom_mean=rmom, r1_nu_fission_mom_std=std_of(rmom),
               r1_prompt_nu_fission_mom_mean=rpmom, r1_prompt_nu_fission_mom_std=std_of(rpmom),
               r1_delayed_nu_fission_mean=rde, r1_delayed_nu_fission_std=std_of(rde),
               r1_birth_fraction=birth_fraction(rm0))
    if kind == 'p2':
        R2 = models['R2']
        q = np.arange(R2.n)
        r2 = tp('R2', evaluate(R2.nu, q, q), (0, 1))
        rowm = np.stack([r2.sum(axis=1) * TM ** m * (1 + DELTA * code(m=m, d=q))
                         for m in range(NM)])
        arr.update(r2_nu_fission_mean=r2, r2_nu_fission_std=std_of(r2),
                   r2_nu_fission_rowmom_mean=rowm, r2_nu_fission_rowmom_std=std_of(rowm),
                   r2_birth_fraction=birth_fraction(r2))
    # globals
    dg = BETA_F * (1 + DELTA * code(f=F_C))
    rate = dg * LAM
    ifp_f = 0.98 * BETA_F
    arr.update(ifp_time_num_mean=np.float64(5.2e-5), ifp_time_num_std=np.float64(1e-7),
               ifp_beta_num_mean=np.float64(ifp_f.sum()), ifp_beta_num_std=np.float64(1e-5),
               ifp_denom_mean=np.float64(1.0), ifp_denom_std=np.float64(1e-3),
               ifp_beta_num_by_family_mean=ifp_f, ifp_beta_num_by_family_std=std_of(ifp_f),
               delayed_nu_fission_global_mean=dg, delayed_nu_fission_global_std=std_of(dg),
               decay_rate_mean=rate, decay_rate_std=std_of(rate),
               decay_constant_per_s=rate / dg,
               k_combined_mean=np.float64(KEFF[0]), k_combined_std=np.float64(KEFF[1]))
    for key, model in models.items():
        if kind == 'p3' and key == 'R2':
            continue
        p = {'A': '', 'R1': 'r1_', 'R2': 'r2_'}[key]
        arr[f'{p}mesh_dims'] = np.array(model.dims, dtype=np.int64)
        arr[f'{p}mesh_lower_left'] = np.array(model.ll, dtype=float)
        arr[f'{p}mesh_upper_right'] = np.array(model.ur, dtype=float)
    return arr, checks


EIGEN_DERIVED = {'birth_fraction', 'r1_birth_fraction', 'r2_birth_fraction',
                 'decay_constant_per_s', 'k_combined_mean', 'k_combined_std'}


def _mapping(arrays, derived=()):
    """statepoint mapping record over every tally key (not the derived/meta
    arrays), all 0.0 as the exporters write it."""
    skip = set(derived) | EIGEN_DERIVED
    return {k: 0.0 for k in arrays if k not in skip and 'mesh_' not in k
            and not k.startswith(('bt_birth', 'bt_transfer', 'bt_column', 'r1_bt_birth',
                                  'r1_bt_transfer', 'r1_bt_column'))}


def make_eigen(tmp, kind, *, name=None, seed=1, build=BUILD_1, deck=DECK, xs=XS,
               budget=None, h5=False, transpose=(), meshes=None) -> Export:
    """Synthetic TFM-B P2 ('p2') or P3 ('p3') eigenvalue export."""
    meshes = meshes or MESHES
    keys = ('A', 'R1', 'R2') if kind == 'p2' else ('A', 'R1')
    models = {k: Model(k, meshes[k]) for k in keys}
    run = Path(tmp) / (name or f'{kind}_seed{seed}')
    exp = run / 'export'
    exp.mkdir(parents=True)
    arrays, checks = _eigen_arrays(kind, models, transpose)
    save_npz(exp / 'tfm_b_matrices.npz', arrays)
    shas = {'tfm_b_matrices.npz': sha256(exp / 'tfm_b_matrices.npz')}
    if h5:
        save_h5(exp / 'tfm_b_matrices.h5', arrays)
        shas['tfm_b_matrices.h5'] = sha256(exp / 'tfm_b_matrices.h5')
    sp = statepoint_sha(kind, seed)
    ri_path, ri_sha = _run_info(run, 'tfm_b run', 'statepoint.40.h5', sp, build, xs, INPUTS)
    spec_meshes = {k: mesh_record(models[k]) for k in keys}
    spec_path = run / 'tfm_b_spec.json'
    spec_sha = write_json(spec_path, {'kind': 'eigenvalue', 'deck_sha256': deck,
                                      'meshes': spec_meshes})
    bud = dict(budget or BUDGET, seed=seed)
    man = {
        'artifact_schema_version': 1, 'phase': 'TFM-B P2' if kind == 'p2' else 'TFM-B P3',
        'kind': 'eigenvalue export', 'artifacts_sha256': shas, 'budget': bud,
        'cross_sections': {'sha256': xs}, 'deck_sha256': deck, 'mesh_bin_order': FLAT,
        'meshes': spec_meshes, 'normalization_basis': NORM_B,
        'orientation': ORIENT_P2 if kind == 'p2' else ORIENT_P3,
        'units': UNITS_B if kind == 'p2' else UNITS_P3,
        'openmc_run_binary': binary_record(build),
        'openmc_clone_at_run': {'head': 'f' * 40}, 'openmc_clone_at_export': {'head': '9' * 40},
        'run_info': {'path': str(ri_path), 'sha256': ri_sha},
        'run_inputs_sha256': dict(INPUTS),
        'spec': {'path': str(spec_path), 'sha256': spec_sha},
        'statepoint_sha256': sp,
        'statepoint_metadata': dict(bud, k_combined=list(KEFF)),
        'statepoint_mapping_check': {'max_abs_diff': _mapping(arrays), 'method': 'synthetic'},
        'statepoint_reader_cross_check': {'max_abs_diff': {'nu_mom': 0.0, 'abs': 0.0}},
        'round_trip': {'h5_max_abs_diff': 0.0, 'npz_max_abs_diff': 0.0},
    }
    if kind == 'p3':
        man['born_type'] = {k: {'checks': v} for k, v in checks.items()}
    mpath = exp / 'manifest.json'
    write_json(mpath, man)
    return Export(exp, mpath, kind, arrays, 'tfm_b_matrices.npz',
                  'tfm_b_matrices.h5' if h5 else None)


def make_tfm_a(tmp, *, name='tfm_a', seed=1, build=BUILD_1, deck=DECK, xs=XS, h5=False,
               transpose=(), version=2) -> Export:
    """Synthetic TFM-A v2 export (static products, std suffix _std_dev)."""
    A = Model('A', MESHES['A'])
    run = Path(tmp) / name
    exp = run / 'export'
    exp.mkdir(parents=True)
    d_ = np.arange(A.n)
    tp = (lambda a: _transpose_db(a, (0, 1))) if 'A' in transpose else (lambda a: a)
    nu = tp(evaluate(A.nu, d_, d_))
    pr = tp(evaluate(A.prompt_mom, [0], d_, d_)[0])
    de = tp(evaluate(A.delayed, d_, d_, F_C))
    ab = tp(evaluate(A.absorption, d_, d_))
    inv = evaluate(A.inv_velocity, d_)
    gen = float(inv.sum() / nu.sum())
    arrays = {'nu_fission_mean': nu, 'nu_fission_std_dev': std_of(nu),
              'prompt_nu_fission_mean': pr, 'prompt_nu_fission_std_dev': std_of(pr),
              'delayed_nu_fission_mean': de, 'delayed_nu_fission_std_dev': std_of(de),
              'absorption_mean': ab, 'absorption_std_dev': std_of(ab),
              'inverse_velocity_mean': inv, 'inverse_velocity_std_dev': std_of(inv),
              'inverse_velocity_mean_xyz': inv.reshape(A.dims, order='F'),
              'inverse_velocity_std_dev_xyz': std_of(inv).reshape(A.dims, order='F'),
              'generation_time_unweighted_s': np.float64(gen),
              'mesh_dims': np.array(A.dims, dtype=np.int64)}
    save_npz(exp / 'tfm_a_matrices.npz', arrays)
    shas = {'tfm_a_matrices.npz': sha256(exp / 'tfm_a_matrices.npz')}
    if h5:
        save_h5(exp / 'tfm_a_matrices.h5', arrays)
        shas['tfm_a_matrices.h5'] = sha256(exp / 'tfm_a_matrices.h5')
    sp = statepoint_sha('tfm_a', seed)
    ri_path, ri_sha = _run_info(run, 'tfm_a run', 'statepoint.40.h5', sp, build, xs, INPUTS)
    mesh = {'type': 'regular', 'dims': list(A.dims), 'lower_left': list(A.ll),
            'upper_right': list(A.ur)}
    ms_path = run / 'tfm_a_mesh.json'
    ms_sha = write_json(ms_path, {'mesh': mesh, 'delayed_families': 6, 'deck_sha256': deck})
    man = {
        'artifact_schema_version': version, 'phase': 'TFM-A', 'artifacts_sha256': shas,
        'cross_sections': {'sha256': xs}, 'deck_sha256': deck,
        'group_structure': {'delayed_families': 6, 'energy': 'single'},
        'mesh_binning': dict(mesh, checked_against_statepoint=True),
        'mesh_spec': {'path': str(ms_path), 'sha256': ms_sha},
        'normalization_basis': NORM_A, 'orientation': ORIENT_A,
        'openmc_run_binary': binary_record(build),
        'openmc_clone_at_export': {'head': '9' * 40},
        'round_trip': {'h5_max_abs_diff': 0.0, 'npz_max_abs_diff': 0.0, 'scope': 'synthetic'},
        'run_info': {'path': str(ri_path), 'sha256': ri_sha},
        'run_inputs_sha256': dict(INPUTS),
        'statepoint_mapping_check': {'max_abs_diff': _mapping(
            arrays, ('generation_time_unweighted_s',)), 'method': 'synthetic'},
        'statepoint_metadata': dict(BUDGET, seed=seed),
        'statepoint_sha256': sp,
        'time_approximation': {'generation_time_unweighted_s': gen, 'is_lambda_eff': False},
    }
    mpath = exp / 'manifest.json'
    write_json(mpath, man)
    return Export(exp, mpath, 'tfm_a', arrays, 'tfm_a_matrices.npz',
                  'tfm_a_matrices.h5' if h5 else None)


def fs_weights(d, b, j):
    """Kernel time weights (before per-element normalisation)."""
    return (1.0 + j) * (1 + DELTA * code(d=d, b=b, j=j))


def make_fs(tmp, *, name='fs', seed=1, build=BUILD_1, deck=DECK, xs=XS, source_seed=1,
            transpose=(), drop=()) -> Export:
    """Synthetic TFM-B P2 fixed-source check (mesh A, no h5). drop: (dest,
    born) elements without a fixed-source tally (M = A = 0 there)."""
    A = Model('A', MESHES['A'], v=FS_V)
    base = Path(tmp) / name
    run = base / 'fixed_source'
    out = base / 'fixed_source_check'
    run.mkdir(parents=True)
    out.mkdir(parents=True)
    d_ = np.arange(A.n)
    j_ = np.arange(len(EDGES_A) - 1)
    m0 = evaluate(A.nu, d_, d_)
    for d, b in drop:
        m0[d, b] = 0.0
    if 'A' in transpose:
        m0 = m0.T.copy()
    w = evaluate(fs_weights, d_, d_, j_)
    w = w / w.sum(axis=2, keepdims=True)
    kern = m0[:, :, None] * w
    lo, hi = EDGES_A[:-1], EDGES_A[1:]
    mid = 0.5 * (lo + hi)
    mom = np.stack([m0, (kern * mid).sum(axis=2), (kern * mid ** 2).sum(axis=2)])
    jb = np.arange(len(EDGES_B) - 1)
    hist = m0.sum() * (1.0 + jb) / (1.0 + jb).sum()
    midb = 0.5 * (EDGES_B[:-1] + EDGES_B[1:])
    tbm = np.stack([hist * midb ** m for m in range(NM)])
    gm = tbm.sum(axis=1)
    arrays = {'A_mean': kern, 'A_std': std_of(kern), 'edges_A_s': EDGES_A.copy(),
              'M_mean': mom, 'M_std': std_of(mom),
              'hist_B_mean': hist, 'hist_B_std': std_of(hist), 'edges_B_s': EDGES_B.copy(),
              'global_moments_mean': gm, 'global_moments_std': std_of(gm),
              'time_bin_moments_B_mean': tbm, 'time_bin_moments_B_std': std_of(tbm),
              'mesh_dims': np.array(A.dims, dtype=np.int64)}
    npz = out / 'fixed_source_kernel.npz'
    save_npz(npz, arrays)
    sp = statepoint_sha('fs', seed)
    src_sp = statepoint_sha('p2', source_seed)
    ri_path, ri_sha = _run_info(run, 'tfm_b run', 'statepoint.20.h5', sp, build, xs, INPUTS)
    spec_sha = write_json(run / 'tfm_b_spec.json', {
        'kind': 'fixed source', 'deck_sha256': deck, 'meshes': {'A': mesh_record(A)},
        'source_file': {'statepoint_sha256': src_sp}})
    man = {
        'artifact_schema_version': 1, 'phase': 'TFM-B P2', 'kind': 'fixed-source check',
        'kernel_export': {'file': 'fixed_source_kernel.npz', 'flat_mesh_index': FLAT,
                          'layout': FS_LAYOUT, 'round_trip': {'npz_max_abs_diff': 0.0},
                          'sha256': sha256(npz)},
        'kernel_adequacy': {'convention': FS_CONVENTION},
        'openmc_run_binary': binary_record(build),
        'reader_cross_check_max_abs_diff': {'fs_mom_elem': 0.0, 'fs_time_elem': 0.0},
        'run_info': {'path': str(ri_path), 'sha256': ri_sha},
        'source_file': {'statepoint_sha256': src_sp},
        'spec_sha256': spec_sha,
        'statepoint_sha256': sp,
        'statepoint_metadata': {'n_particles': 5000, 'n_batches': 10, 'n_realizations': 10,
                                'seed': seed},
    }
    mpath = out / 'fixed_source_check.json'
    write_json(mpath, man)
    return Export(out, mpath, 'fs', arrays, 'fixed_source_kernel.npz')


def make(tmp, producer, **kw) -> Export:
    if producer == 'tfm_a':
        return make_tfm_a(tmp, **kw)
    if producer == 'fs':
        return make_fs(tmp, **kw)
    return make_eigen(tmp, producer, **kw)


CLEAN_BASE = hashlib.sha256(b'clean-base statepoint.150.h5').hexdigest()
OTHER_BASE = hashlib.sha256(b'another clean-base statepoint').hexdigest()


def openmc_v_output(commit):
    """`openmc -v` text as the neutrality manifests record it (binary.openmc_v_output)."""
    return ('OpenMC version 0.16.1-dev53\n' + (f'Commit hash: {commit}\n' if commit else '')
            + 'Copyright (c) 2011-2026 MIT, UChicago Argonne LLC, and contributors\n'
            'Build type:            RelWithDebInfo\n')


def write_gate_record(tmp, phase, *, name='gates_v2', exports=(), fixed_source=None,
                      builds=(BUILD_1,), gate_key=None, passed=True, summary=None,
                      kind='gates_v2 re-analysis (synthetic)', clean_base=CLEAN_BASE,
                      neutrality_edit=None, cite_edit=None):
    """Synthetic TFM-B gates_v2 record: pins export manifests by sha256
    (inputs.exports / inputs.fixed_source) and lists the replica builds its
    neutrality gate (P3 'neutrality', P2 'G4') covers. Returns (path, sha).

    The neutrality gate cites the neutrality manifest of its build ({path,
    sha256}, written in a sibling directory as the real records do): it
    passed, names the clean-base statepoint the build reproduced bitwise
    (``clean_base``) and the commit its binary printed. The commit is
    printed only when the covered builds share one (a synthetic record
    covering builds of two commits prints none). ``neutrality_edit(nm)``
    edits that manifest before it is written; ``cite_edit(cite, path)``
    returns the citation the gate records instead."""
    root = Path(tmp) / name
    (root / 'analysis').mkdir(parents=True)
    gate_key = gate_key or ('neutrality' if phase == 'TFM-B P3' else 'G4')
    commits = {b[1] for b in builds}
    nm = {'pass': True,
          'reference_clean_base': {'statepoint': 'tfm_b_p1/clean_base/statepoint.150.h5',
                                   'statepoint_sha256': clean_base},
          'binary': {'path': '/opt/fake/openmc/bin/openmc',
                     'openmc_v_output': openmc_v_output(
                         next(iter(commits)) if len(commits) == 1 else None)}}
    if neutrality_edit is not None:
        neutrality_edit(nm)
    nm_path = Path(tmp) / f'{name}_neutrality' / 'manifest.json'
    nm_path.parent.mkdir(parents=True)
    cite = {'path': str(nm_path), 'sha256': write_json(nm_path, nm), 'pass': True}
    if cite_edit is not None:
        cite = cite_edit(cite, nm_path)
    gates = {gate_key: {'pass': passed, 'manifest': cite,
                        'replica_builds': [{'libopenmc_sha256': b[0], 'commit_printed': b[1]}
                                           for b in builds]}}
    results = {'gates.json': write_json(root / 'analysis' / 'gates.json', gates),
               'analysis.json': write_json(root / 'analysis' / 'analysis.json', {'x': 1})}
    inputs = {'exports': {str(e.root): e.manifest_sha for e in exports}}
    if fixed_source is not None:
        inputs['fixed_source'] = {'path': str(fixed_source.manifest),
                                  'sha256': fixed_source.manifest_sha}
    man = {'phase': phase, 'kind': kind, 'results': results,
           'gate_summary': summary if summary is not None else {gate_key: passed, 'G9': None},
           'inputs': inputs}
    path = root / 'manifest.json'
    return path, write_json(path, man)



# =========================================================== package boundaries

_STDLIB = set(sys.stdlib_module_names)


class _ImportScan(ast.NodeVisitor):
    def __init__(self):
        self.funcs: list = []
        self.found: list = []          # (module, level, enclosing function or None, lineno)
        self.dynamic: list = []

    def _func(self, node):
        self.funcs.append(node.name)
        self.generic_visit(node)
        self.funcs.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _func

    def visit_Import(self, node):
        for a in node.names:
            self.found.append((a.name, 0, self.funcs[-1] if self.funcs else None, node.lineno))

    def visit_ImportFrom(self, node):
        self.found.append((node.module or '', node.level, self.funcs[-1] if self.funcs else None,
                           node.lineno))

    def visit_Call(self, node):
        f = node.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else '')
        if name in ('__import__', 'import_module'):
            self.dynamic.append((name, node.lineno))
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == 'sys' and node.attr == 'path':
            self.dynamic.append(('sys.path', node.lineno))
        self.generic_visit(node)


def test_package_imports_only_numpy_scipy_and_lazy_h5py_ast_scan():
    """AST scan of src/msrnoise/tfm/: third-party imports are numpy/scipy only;
    h5py appears only inside HDF5 functions (names containing 'h5'); nothing
    imports openmc, tools/ modules or anything else, and nothing imports
    dynamically or edits sys.path."""
    files = sorted(TFM_SRC.rglob('*.py'))
    assert {p.name for p in files} >= {'__init__.py', 'layout.py', 'readers.py', 'dataset.py',
                                       'validate.py'}
    bad, lazy_h5 = [], []
    for path in files:
        scan = _ImportScan()
        scan.visit(ast.parse(path.read_text(), str(path)))
        bad += [f'{path.name}:{ln}: dynamic import / sys.path ({what})'
                for what, ln in scan.dynamic]
        for mod, level, func, ln in scan.found:
            top = mod.split('.')[0]
            where = f'{path.name}:{ln}: {mod or "."} (level {level}, in {func})'
            if level > 0 or top == 'msrnoise':
                continue
            if top == 'h5py':
                if func is not None and 'h5' in func.lower():
                    lazy_h5.append(where)
                else:
                    bad.append(where + ': h5py outside an HDF5 function')
            elif top in ('numpy', 'scipy') or (top in _STDLIB and top not in ('importlib',)):
                continue
            else:
                bad.append(where + ': not numpy/scipy/stdlib')
    assert not bad, bad
    assert lazy_h5, 'expected the lazy h5py import inside the HDF5 reader'


_BLOCKED_CHILD = r'''
import json, sys
sys.modules['openmc'] = None        # any import of these now raises ImportError
sys.modules['h5py'] = None
paths = json.loads(sys.argv[1])
from msrnoise import tfm
from msrnoise.tfm.validate import main
reps = [tfm.open_artifact(p) for p in paths['p3']]
tfm.check_replicas(reps)
tfm.require_kinetics(reps[0])
a = tfm.open_artifact(paths['tfm_a'])
k = tfm.open_artifact(paths['fs'])
tfm.bind_fixed_source(k, reps)
x = reps[0].load('bt_delayed_nu_fission', 'A')
assert x.shape == (7, 12, 12, 6)
assert main([paths['p3'][0], '--output-dir', paths['out']]) == 0
try:
    tfm.open_artifact(paths['fake_h5'], compare_h5=True)
except ImportError as exc:
    assert 'h5py' in str(exc), exc
else:
    raise AssertionError('compare_h5 without h5py did not raise ImportError')
assert sys.modules['openmc'] is None and sys.modules['h5py'] is None
tools = paths['tools']
leaked = sorted(n for n, m in list(sys.modules.items())
                if n.split('.')[0] in ('openmc', 'tfm_a', 'tfm_b', 'tfm_b_p3', 'tfm_provenance')
                and m is not None
                or str(getattr(m, '__file__', '') or '').startswith(tools))
assert not leaked, leaked
print('BLOCKED-OK')
'''


def test_package_works_with_openmc_and_h5py_blocked(tmp_path):
    """In a fresh interpreter with openmc and h5py blocked in sys.modules the
    whole P1 API (open, replica set, binding, require_kinetics, lazy loads,
    CLI) works; only the h5 comparison raises ImportError naming h5py, and
    no tools/ module is ever imported."""
    reps = [make(tmp_path, 'p3', seed=s) for s in (1, 2)]
    a = make(tmp_path, 'tfm_a')
    k = make(tmp_path, 'fs')
    fake = make(tmp_path, 'p2', name='p2_fake_h5')
    (fake.root / 'tfm_b_matrices.h5').write_bytes(b'not hdf5; never parsed')
    fake.edit(lambda m: m['artifacts_sha256'].update(
        {'tfm_b_matrices.h5': sha256(fake.root / 'tfm_b_matrices.h5')}))
    paths = {'p3': [str(e.root) for e in reps], 'tfm_a': str(a.root), 'fs': str(k.root),
             'fake_h5': str(fake.root), 'out': str(tmp_path / 'cli_out'),
             'tools': str(ROOT / 'tools')}
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [PYPATH] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]))
    res = subprocess.run([sys.executable, '-c', _BLOCKED_CHILD, json.dumps(paths)],
                         capture_output=True, text=True, env=env, cwd=str(tmp_path),
                         timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr
    assert 'BLOCKED-OK' in res.stdout


# =================================================================== registry

REGISTERED = {('TFM-A', None, 2), ('TFM-B P2', 'eigenvalue export', 1),
              ('TFM-B P3', 'eigenvalue export', 1), ('TFM-B P2', 'fixed-source check', 1),
              # TFM-C P6 multigroup exports (tools/tfm_c.py; tests/test_tfm_c_p6.py)
              ('TFM-C P6', 'mg eigenvalue export', 1), ('TFM-C P6', 'mg fixed-source kernel', 1),
              # TFM-C P7 continuous-energy fixed-source kernel (tools/tfm_c.py fixed-source
              # export, 702cac3; tests/test_tfm_c_p7b3.py)
              ('TFM-C P7', 'ce fixed-source kernel', 1),
              # its version 2: the kernel of the build of record with the birth-inheritance
              # opt-in (TFM-C P7b4 D1, 095664d; tests/test_tfm_c_p7b4.py)
              ('TFM-C P7', 'ce fixed-source kernel', 2),
              # TASK-20261012-04 P2 (def. D10): the MSRE continuous-energy eigenvalue
              # export on cylindrical meshes (tools/tfm_msre.py eigen export, 1c768df;
              # tests/test_tfm_msre_p2.py)
              ('TFM-MSRE P2', 'ce eigenvalue export', 1),
              # TASK-20261012-04 P7a (def. D10): the MSRE continuous-energy
              # delayed-column kernel (tools/tfm_msre.py delayed-columns export,
              # c36161c; tests/test_tfm_msre_p7.py)
              ('TFM-MSRE P7', 'ce delayed-column kernel', 1),
              # TASK-20261012-04 P10a (addendum 2026-11-11, A4): the MSRE continuous-energy
              # fixed-source time-binned kernel (tools/tfm_msre.py time-kernels export,
              # 0e1b927; tests/test_tfm_msre_p10a.py)
              ('TFM-MSRE P10', 'ce fixed-source kernel', 1)}


def test_registry_keys_and_refused_triples():
    assert set(tfm.PRODUCERS) == REGISTERED
    assert issubclass(tfm.TFMDataError, ValueError)
    for key in REGISTERED:
        man = {'phase': key[0], 'artifact_schema_version': key[2]}
        if key[1] is not None:
            man['kind'] = key[1]
        assert tfm.producer_key(man) == key
        assert tfm.lookup_producer(man).key == key
    # P2 and P3 share schema version 1: the kind/phase split them
    assert tfm.lookup_producer({'phase': 'TFM-B P2', 'kind': 'eigenvalue export',
                                'artifact_schema_version': 1}).born_type is False
    assert tfm.lookup_producer({'phase': 'TFM-B P3', 'kind': 'eigenvalue export',
                                'artifact_schema_version': 1}).born_type is True
    with pytest.raises(tfm.TFMDataError, match='superseded'):
        tfm.lookup_producer({'phase': 'TFM-A', 'artifact_schema_version': 1})
    for man in ({'phase': 'TFM-A', 'artifact_schema_version': 3},
                {'phase': 'TFM-A', 'kind': 'eigenvalue export', 'artifact_schema_version': 2},
                {'phase': 'TFM-B P3', 'kind': 'fixed-source check', 'artifact_schema_version': 1},
                {'phase': 'TFM-B P2', 'kind': 'eigenvalue export', 'artifact_schema_version': 2},
                {'phase': 'TFM-B P4', 'kind': 'eigenvalue export', 'artifact_schema_version': 1},
                {'phase': 'TFM-C P6', 'kind': 'mg eigenvalue export', 'artifact_schema_version': 2},
                {'phase': 'TFM-C P6', 'kind': 'eigenvalue export', 'artifact_schema_version': 1},
                {'phase': 'TFM-C P7', 'kind': 'mg fixed-source kernel',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 3},
                {'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 0},
                {'phase': 'TFM-C P7b4', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 2},
                {'phase': 'TFM-C P6', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-C P7', 'kind': 'fixed-source check', 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P2', 'kind': 'ce eigenvalue export',
                 'artifact_schema_version': 2},
                {'phase': 'TFM-MSRE P2', 'kind': 'eigenvalue export', 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P7', 'kind': 'ce eigenvalue export',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P7', 'kind': 'ce delayed-column kernel',
                 'artifact_schema_version': 2},
                {'phase': 'TFM-MSRE P2', 'kind': 'ce delayed-column kernel',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P7', 'kind': 'delayed-column kernel',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P10', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 2},
                {'phase': 'TFM-MSRE P10', 'kind': 'ce eigenvalue export',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P2', 'kind': 'ce fixed-source kernel',
                 'artifact_schema_version': 1},
                {}):
        with pytest.raises(tfm.TFMDataError, match='unknown producer'):
            tfm.lookup_producer(man)
    with pytest.raises(tfm.TFMDataError):
        tfm.producer_key(['not', 'a', 'dict'])
    files = {k: (p.manifest_name, p.npz_name, p.h5_name, p.std_suffix)
             for k, p in tfm.PRODUCERS.items()}
    assert files == {
        ('TFM-A', None, 2): ('manifest.json', 'tfm_a_matrices.npz', 'tfm_a_matrices.h5',
                             '_std_dev'),
        ('TFM-B P2', 'eigenvalue export', 1): ('manifest.json', 'tfm_b_matrices.npz',
                                               'tfm_b_matrices.h5', '_std'),
        ('TFM-B P3', 'eigenvalue export', 1): ('manifest.json', 'tfm_b_matrices.npz',
                                               'tfm_b_matrices.h5', '_std'),
        ('TFM-B P2', 'fixed-source check', 1): ('fixed_source_check.json',
                                                'fixed_source_kernel.npz', None, '_std'),
        ('TFM-C P6', 'mg eigenvalue export', 1): ('manifest.json', 'tfm_c_mg_matrices.npz',
                                                  'tfm_c_mg_matrices.h5', '_std'),
        ('TFM-C P6', 'mg fixed-source kernel', 1): ('manifest.json',
                                                    'tfm_c_mg_fixed_source_kernel.npz', None,
                                                    '_std'),
        ('TFM-C P7', 'ce fixed-source kernel', 1): ('manifest.json',
                                                    'tfm_c_ce_fixed_source_kernel.npz', None,
                                                    '_std'),
        ('TFM-C P7', 'ce fixed-source kernel', 2): ('manifest.json',
                                                    'tfm_c_ce_fixed_source_kernel.npz', None,
                                                    '_std'),
        ('TFM-MSRE P2', 'ce eigenvalue export', 1): ('manifest.json', 'tfm_msre_matrices.npz',
                                                     'tfm_msre_matrices.h5', '_std'),
        ('TFM-MSRE P7', 'ce delayed-column kernel', 1): ('manifest.json',
                                                         'tfm_msre_delayed_columns.npz', None,
                                                         '_std'),
        ('TFM-MSRE P10', 'ce fixed-source kernel', 1): ('manifest.json',
                                                        'tfm_msre_time_kernel.npz', None,
                                                        '_std')}
    # the CE kernel: a fixed-source time-binned kernel (no born types), its run
    # tool and run spec those of tools/tfm_c.py fixed-source
    ce = tfm.PRODUCERS[('TFM-C P7', 'ce fixed-source kernel', 1)]
    assert (ce.role, ce.time_moments, ce.born_type) == ('fixed_source', True, False)
    assert (ce.run_tool, ce.spec_name) == ('tfm_c fixed-source run', 'tfm_c_ce_spec.json')
    # version 2 (P7b4) is a producer of its own with the same layout and run records
    ce2 = tfm.PRODUCERS[('TFM-C P7', 'ce fixed-source kernel', 2)]
    assert ce2 is not ce
    assert (ce2.role, ce2.time_moments, ce2.born_type) == ('fixed_source', True, False)
    assert (ce2.run_tool, ce2.spec_name) == ('tfm_c fixed-source run', 'tfm_c_ce_spec.json')
    # the MSRE eigenvalue export: born types and time moments, run by tools/tfm_b.py run
    msre = tfm.PRODUCERS[('TFM-MSRE P2', 'ce eigenvalue export', 1)]
    assert (msre.role, msre.time_moments, msre.born_type) == ('eigenvalue', True, True)
    assert (msre.run_tool, msre.spec_name) == ('tfm_b run', 'msre_eigen_spec.json')
    # the MSRE delayed-column kernel (P7a): a kernel input of its own role, with
    # time moments and no born types, run by tools/tfm_b.py run
    dc = tfm.PRODUCERS[('TFM-MSRE P7', 'ce delayed-column kernel', 1)]
    assert (dc.role, dc.time_moments, dc.born_type) == ('delayed_columns', True, False)
    assert (dc.run_tool, dc.spec_name) == ('tfm_b run', 'msre_dc_spec.json')


def _tool(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f'{name}_for_tfm_c',
                                                  ROOT / 'tools' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fixed_string_copies_match_the_exporters_and_these_tests():
    """The package's copies of the exporter strings equal the module
    constants of tools/tfm_a.py and tools/tfm_b.py (tests may import tools/
    by path; the package never does) and the literal copies used here."""
    from msrnoise.tfm import readers
    tb, ta = _tool('tfm_b'), _tool('tfm_a')
    assert readers.FLAT_INDEX == tfm.FLAT_INDEX == tb.FLAT_INDEX == ta.FLAT_INDEX == FLAT
    assert readers.TFM_B_NORMALIZATION == tb.NORMALIZATION == NORM_B
    assert readers.TFM_A_NORMALIZATION == NORM_A
    assert readers.TFM_A_ORIENTATION == ORIENT_A
    assert readers.TFM_B_P2_ORIENTATION == ORIENT_P2
    assert readers.TFM_B_UNITS == UNITS_B and readers.TFM_B_P3_UNITS == UNITS_P3
    assert readers.FS_LAYOUT == FS_LAYOUT and readers.FS_CONVENTION == FS_CONVENTION


# ========================================================== canonical dataset

def _t(name, mesh, axes, stem, sfx='_std'):
    return (name, mesh, tuple(axes), {'mean': stem + '_mean', 'std': stem + sfx})


def _v(name, mesh, axes, key):
    return (name, mesh, tuple(axes), {'value': key})


MDB, DB, DBF = ('moment', 'dest', 'born'), ('dest', 'born'), ('dest', 'born', 'family')
XYZ = ('xyz',)


def _mesh_meta(mesh, p):
    return [_v('birth_fraction', mesh, ('dest',), f'{p}birth_fraction'),
            _v('mesh_dims', mesh, XYZ, f'{p}mesh_dims'),
            _v('mesh_lower_left', mesh, XYZ, f'{p}mesh_lower_left'),
            _v('mesh_upper_right', mesh, XYZ, f'{p}mesh_upper_right')]


_GLOBAL_B = [_t('ifp_time_num', None, (), 'ifp_time_num'),
             _t('ifp_beta_num', None, (), 'ifp_beta_num'),
             _t('ifp_denom', None, (), 'ifp_denom'),
             _t('ifp_beta_num_by_family', None, ('family',), 'ifp_beta_num_by_family'),
             _t('delayed_nu_fission_global', None, ('family',), 'delayed_nu_fission_global'),
             _t('decay_rate', None, ('family',), 'decay_rate'),
             _v('decay_constant', None, ('family',), 'decay_constant_per_s'),
             _t('k_combined', None, (), 'k_combined')]
_A_B = [_t('nu_fission_mom', 'A', MDB, 'nu_fission_mom'),
        _t('prompt_nu_fission_mom', 'A', MDB, 'prompt_nu_fission_mom'),
        _t('delayed_nu_fission_mom', 'A', MDB + ('family',), 'delayed_nu_fission_mom'),
        _t('nu_fission_tl', 'A', DB, 'nu_fission_tl'),
        _t('absorption', 'A', DB, 'absorption'),
        _t('inverse_velocity', 'A', ('dest',), 'inverse_velocity')] + _mesh_meta('A', '')
_R1_B = [_t('nu_fission_mom', 'R1', MDB, 'r1_nu_fission_mom'),
         _t('prompt_nu_fission_mom', 'R1', MDB, 'r1_prompt_nu_fission_mom'),
         _t('delayed_nu_fission', 'R1', DBF, 'r1_delayed_nu_fission')] + _mesh_meta('R1', 'r1_')


def _bt(mesh, p):
    return [_t('bt_nu_fission', mesh, ('born_type',) + DB, f'{p}bt_nu_fission'),
            _t('bt_prompt_nu_fission', mesh, ('born_type',) + DB, f'{p}bt_prompt_nu_fission'),
            _t('bt_delayed_nu_fission', mesh, ('born_type',) + DBF, f'{p}bt_delayed_nu_fission'),
            _v('bt_birth_fraction', mesh, ('born_type', 'dest'), f'{p}bt_birth_fraction'),
            _v('bt_transfer_nu_fission', mesh, ('born_type',) + DB, f'{p}bt_transfer_nu_fission'),
            _v('bt_column_status', mesh, ('born_type', 'born'), f'{p}bt_column_status'),
            _v('bt_column_rel_error', mesh, ('born_type', 'born'), f'{p}bt_column_rel_error')]


CANON = {
    'tfm_a': [_t('nu_fission', 'A', DB, 'nu_fission', '_std_dev'),
              _t('prompt_nu_fission', 'A', DB, 'prompt_nu_fission', '_std_dev'),
              _t('delayed_nu_fission', 'A', DBF, 'delayed_nu_fission', '_std_dev'),
              _t('absorption', 'A', DB, 'absorption', '_std_dev'),
              _t('inverse_velocity', 'A', ('dest',), 'inverse_velocity', '_std_dev'),
              ('inverse_velocity_xyz', 'A', ('ix', 'iy', 'iz'),
               {'mean': 'inverse_velocity_mean_xyz', 'std': 'inverse_velocity_std_dev_xyz'}),
              _v('generation_time_unweighted', None, (), 'generation_time_unweighted_s'),
              _v('mesh_dims', 'A', XYZ, 'mesh_dims')],
    'p2': _A_B + _R1_B + [_t('nu_fission', 'R2', DB, 'r2_nu_fission'),
                          _t('nu_fission_rowmom', 'R2', ('moment', 'dest'),
                             'r2_nu_fission_rowmom')] + _mesh_meta('R2', 'r2_') + _GLOBAL_B,
    'p3': _A_B + _R1_B + _GLOBAL_B + _bt('A', '') + _bt('R1', 'r1_') + [
        _t('bt_absorption_mom', 'A', ('born_type', 'moment', 'dest', 'born'),
           'bt_absorption_mom'),
        _t('delayed_nu_fission_rowmom', 'R1', ('moment', 'dest', 'family'),
           'r1_delayed_nu_fission_rowmom')],
    'fs': [_t('nu_fission_time', 'A', ('dest', 'born', 'time'), 'A'),
           _t('nu_fission_mom', 'A', MDB, 'M'),
           _t('nu_fission_time_global', None, ('time_global',), 'hist_B'),
           _t('nu_fission_mom_global', None, ('moment',), 'global_moments'),
           _t('nu_fission_time_mom_global', None, ('moment', 'time_global'),
              'time_bin_moments_B'),
           _v('time_edges', 'A', ('time_edge',), 'edges_A_s'),
           _v('time_global_edges', None, ('time_global_edge',), 'edges_B_s'),
           _v('mesh_dims', 'A', XYZ, 'mesh_dims')],
}
PRODUCER_OF = {'tfm_a': ('TFM-A', None, 2), 'p2': ('TFM-B P2', 'eigenvalue export', 1),
               'p3': ('TFM-B P3', 'eigenvalue export', 1),
               'fs': ('TFM-B P2', 'fixed-source check', 1)}


@pytest.mark.parametrize('producer', ['tfm_a', 'p2', 'p3', 'fs'])
def test_canonical_fields_keys_axes_and_arrays(tmp_path, producer):
    """Every producer key is read into its canonical (name, mesh) with the
    named axes, both _std_dev and _std map to 'std', and the arrays come back
    exactly as written (no transposition, no renormalisation)."""
    e = make(tmp_path, producer)
    ds = tfm.open_artifact(e.root, pin=sha256(e.npz))
    assert not ds.checks.refused and not ds.checks.warnings
    assert ds.key == PRODUCER_OF[producer]
    assert ds.checks.subject['chain_verified'] is True
    expected = CANON[producer]
    assert {(f.name, f.mesh) for f in ds.field_list()} == {(n, m) for n, m, _, _ in expected}
    raw = load_npz(e.npz)
    assert set(raw) == {k for *_, keys in expected for k in keys.values()}
    for name, mesh, axes, keys in expected:
        assert ds.dims(name, mesh) == axes
        ax = ds.axes(name, mesh)
        assert tuple(a.name for a in ax) == axes
        assert ds.field(name, mesh).stats == tuple(keys)
        for stat, key in keys.items():
            arr = ds.load(name, mesh, stat)
            assert arr.shape == tuple(a.size for a in ax), (name, mesh)
            assert arr.dtype == raw[key].dtype and np.array_equal(arr, raw[key]), (name, mesh, stat)
        assert np.array_equal(ds.load(name, mesh), raw[next(iter(keys.values()))])
    with pytest.raises(KeyError):
        ds.load('no_such_field', 'A')
    with pytest.raises(KeyError):
        ds.load(expected[0][0], expected[0][1], 'variance')


def test_named_axes_and_explicit_coordinates(tmp_path):
    p3 = tfm.open_artifact(make(tmp_path, 'p3').root)
    fam, bt, mom = p3.axis('family'), p3.axis('born_type'), p3.axis('moment')
    assert fam is tfm.FAMILY and bt is tfm.BORN_TYPE and mom is tfm.MOMENT
    assert fam.coords.tolist() == [1, 2, 3, 4, 5, 6]
    assert [fam.position(f) for f in (1, 3, 6)] == [0, 2, 5]
    with pytest.raises(KeyError):
        fam.position(0)
    assert bt.coords.tolist() == list(range(7)) and bt.position(0) == 0 and bt.position(6) == 6
    assert mom.coords.tolist() == [0, 1, 2]
    for mesh, n in (('A', 12), ('R1', 6)):
        for name in ('dest', 'born'):
            a = p3.axis(name, mesh)
            assert a.mesh == mesh and a.coords.tolist() == list(range(n))
    assert {k: m.dims for k, m in p3.meshes.items()} == {'A': (3, 2, 2), 'R1': (2, 1, 3)}
    assert p3.meshes['A'].lower_left == MESHES['A']['ll']
    assert p3.meshes['R1'].upper_right == MESHES['R1']['ur']
    fs = tfm.open_artifact(make(tmp_path, 'fs').root)
    t, tg = fs.axis('time'), fs.axis('time_global')
    assert np.array_equal(t.edges, EDGES_A) and t.size == len(EDGES_A) - 1 and t.unit == 's'
    assert np.array_equal(tg.edges, EDGES_B) and tg.size == len(EDGES_B) - 1
    assert [a.size for a in fs.axes('nu_fission_time', 'A')] == [12, 12, 5]
    assert [a.size for a in fs.axes('nu_fission_time_mom_global')] == [3, 7]
    a = tfm.open_artifact(make(tmp_path, 'tfm_a').root)
    assert [x.size for x in a.axes('inverse_velocity_xyz', 'A')] == [3, 2, 2]


def _coords(ds, name, mesh):
    return [ax.coords for ax in ds.axes(name, mesh)]


def test_index_encoded_values_on_reader_coordinates(tmp_path):
    """Values are index codes of the axis COORDINATES (family 1..6, born
    type 0..6, moment 0..2, flat mesh index d = ix + nx*(iy + ny*iz)):
    evaluating the generating formula on the reader's own axes reproduces
    every loaded array, so a mislabeled axis, a wrong coordinate (e.g.
    family 0..5) or a transposition cannot pass."""
    A, R1 = Model('A', MESHES['A']), Model('R1', MESHES['R1'])
    p3 = tfm.open_artifact(make(tmp_path, 'p3').root)
    for name, fn in (('bt_nu_fission', A.bt_nu), ('bt_delayed_nu_fission', A.bt_de),
                     ('bt_absorption_mom', A.bt_abs)):
        assert np.array_equal(p3.load(name, 'A'), evaluate(fn, *_coords(p3, name, 'A'))), name
    assert np.array_equal(p3.load('bt_delayed_nu_fission', 'R1'),
                          evaluate(R1.bt_de, *_coords(p3, 'bt_delayed_nu_fission', 'R1')))
    p2 = tfm.open_artifact(make(tmp_path, 'p2').root)
    assert np.array_equal(p2.load('delayed_nu_fission_mom', 'A'),
                          evaluate(A.delayed_mom, *_coords(p2, 'delayed_nu_fission_mom', 'A')))
    assert np.array_equal(p2.load('delayed_nu_fission', 'R1'),
                          evaluate(R1.delayed, *_coords(p2, 'delayed_nu_fission', 'R1')))
    m0 = p2.load('nu_fission_mom', 'R1')[0]
    assert np.array_equal(m0, evaluate(R1.nu, *_coords(p2, 'nu_fission_mom', 'R1')[1:]))
    # (dest, born) kept: column 5 of R1 has a small birth-side profile
    assert m0[4, 5] == R1.nu(4, 5) and m0[5, 4] == R1.nu(5, 4) and m0[4, 5] < 0.2 * m0[5, 4]
    a = tfm.open_artifact(make(tmp_path, 'tfm_a').root)
    assert np.array_equal(a.load('delayed_nu_fission', 'A'),
                          evaluate(A.delayed, *_coords(a, 'delayed_nu_fission', 'A')))
    nx, ny, _ = A.dims
    flat = lambda ix, iy, iz: A.inv_velocity(ix + nx * (iy + ny * iz))  # noqa: E731
    assert np.array_equal(a.load('inverse_velocity_xyz', 'A'),
                          evaluate(flat, *_coords(a, 'inverse_velocity_xyz', 'A')))
    fs = tfm.open_artifact(make(tmp_path, 'fs').root)
    F = Model('A', MESHES['A'], v=FS_V)
    d, b, j = _coords(fs, 'nu_fission_time', 'A')
    w = evaluate(fs_weights, d, b, j)
    kern = evaluate(F.nu, d, b)[:, :, None] * (w / w.sum(axis=2, keepdims=True))
    assert np.array_equal(fs.load('nu_fission_time', 'A'), kern)


def test_empty_columns_status_codes_and_no_renormalisation(tmp_path):
    e = make(tmp_path, 'p3')
    ds = tfm.open_artifact(e.root)
    inactive = [i for i in range(12) if i not in MESHES['A']['u']]
    nu = ds.load('bt_nu_fission', 'A')
    m0 = ds.load('nu_fission_mom', 'A')
    assert np.all(nu[:, :, inactive] == 0) and np.all(nu[:, inactive, :] == 0)
    assert np.all(m0[:, :, inactive] == 0)
    assert np.all(ds.load('nu_fission_mom', 'A', 'std')[:, :, inactive] == 0)
    status = ds.load('bt_column_status', 'A')
    s = ds.load('bt_birth_fraction', 'A')
    g = ds.load('bt_transfer_nu_fission', 'A')
    rel = ds.load('bt_column_rel_error', 'A')
    t2, b2 = STATUS2
    t3, b3 = STATUS3
    assert status.dtype == np.int8
    assert status[t2, b2] == 2 and s[t2, b2] > 0 and np.all(nu[t2, :, b2] == 0)
    assert np.all(g[t2, :, b2] == 0) and rel[t2, b2] == -1.0
    assert status[t3, b3] == 3 and s[t3, b3] == 0 and nu[t3, :, b3].sum() > 0
    assert np.all(g[t3, :, b3] == 0)
    assert np.all(status[:, inactive] == 0) and np.all(rel[:, inactive] == -1.0)
    assert np.all(np.isfinite(g))
    counts = ds.checks.checks['derived_consistency']['values']['A.status_counts']
    assert counts == {'0': 35, '1': 47, '2': 1, '3': 1}
    # as exported: fractions sum to one, nothing renormalised by the reader
    assert np.array_equal(s, e.arrays['bt_birth_fraction'])
    assert abs(ds.load('birth_fraction', 'A').sum() - 1.0) < 1e-15
    assert np.array_equal(m0, e.arrays['nu_fission_mom_mean'])


def test_lazy_load_refuses_a_file_changed_after_validation(tmp_path):
    e = make(tmp_path, 'p2')
    ds = tfm.open_artifact(e.root)
    ds.load('absorption', 'A')
    arr = load_npz(e.npz)
    arr['absorption_mean'] = arr['absorption_mean'] * 2.0
    np.savez_compressed(e.npz, **arr)          # size changes, not only the mtime
    with pytest.raises(tfm.TFMDataError, match='changed after it was validated'):
        ds.load('absorption', 'A')
    with pytest.raises(tfm.TFMDataError, match='no h5'):
        ds.load('absorption', 'A', source='h5')


def test_provenance_build_and_context(tmp_path):
    e = make(tmp_path, 'p3', seed=4, build=BUILD_2)
    ds = tfm.open_artifact(e.root)
    assert ds.build == BUILD_2 and ds.seed == 4
    assert ds.statepoint_sha256 == statepoint_sha('p3', 4)
    pv = ds.provenance
    assert pv['deck_sha256'] == DECK and pv['cross_sections_sha256'] == XS
    assert pv['build']['executable_sha256'] == EXE_SHA
    assert pv['context_not_identity']['openmc_clone_head_at_run'] == 'f' * 40
    assert pv['budget'] == dict(BUDGET, seed=4)
    assert pv['meshes']['A'] == ds.meshes['A'].sha256 is not None
    k = tfm.open_artifact(make(tmp_path, 'fs', seed=3, build=BUILD_1).root)
    assert k.build == BUILD_1 and k.seed == 3
    assert k.provenance['deck_sha256'] == DECK and k.provenance['cross_sections_sha256'] == XS
    assert k.meshes['A'].sha256 == ds.meshes['A'].sha256
    a = tfm.open_artifact(make(tmp_path, 'tfm_a', seed=2).root)
    assert a.seed == 2 and a.provenance['budget']['n_particles'] == BUDGET['n_particles']
    json.dumps(ds.describe())
    json.dumps(k.describe())


# ============================================== negative fixtures (one artifact)

def _path_set(m, path, value):
    cur = m
    for k in path[:-1]:
        cur = cur[k]
    if value is _POP:
        del cur[path[-1]]
    else:
        cur[path[-1]] = value


_POP = object()


def M(path, value=_POP):
    """Manifest edit at a dotted key path (value _POP deletes the key)."""
    keys = tuple(path.split('.')) if isinstance(path, str) else tuple(path)
    return lambda e: e.edit(lambda m: _path_set(m, keys, value))


def L(which, path, value=_POP):
    """Content edit of a sha-linked JSON (run_info / spec / mesh_spec), re-linked."""
    keys = tuple(path.split('.')) if isinstance(path, str) else tuple(path)
    return lambda e: e.edit_linked(which, lambda r: _path_set(r, keys, value))


def UNLINKED(which):
    """Edit a linked JSON without re-linking its sha256 in the manifest."""
    def fn(e):
        m = e.m()
        p = (Path(m['run_info']['path']).parent / 'tfm_b_spec.json'
             if (which == 'spec' and e.producer == 'fs') else Path(m[which]['path']))
        rec = read_json(p)
        rec['edited_after_export'] = True
        write_json(p, rec)
    return fn


def R(fn):
    """Array edit (the new npz sha is recorded in the manifest)."""
    return lambda e: e.rewrite(fn)


def _argmax(a):
    return np.unravel_index(int(np.argmax(np.abs(a))), a.shape)


def mul(key, rel, sub=None):
    """Multiply the largest element of arrays[key] (or of arrays[key][sub])."""
    def fn(a):
        x = a[key] if sub is None else a[key][sub]
        x[_argmax(x)] *= 1.0 + rel
    return R(fn)


def put(key, index, value):
    def fn(a):
        a[key][index] = value
    return R(fn)


def astype(key, dtype):
    def fn(a):
        a[key] = a[key].astype(dtype)
    return R(fn)


def touch(name):
    return lambda e: (e.root / name).write_bytes(b'')


def _bump_bt_nu(a):
    m = a['nu_fission_mom_mean']
    m[0][_argmax(m[0])] *= 1.0 + 2e-9
    a['birth_fraction'] = birth_fraction(m[0])


def _bump_bt_birth_fraction(a):
    s = a['bt_birth_fraction']
    s[_argmax(s)] *= 1.0 + 1e-12
    nu = a['bt_nu_fission_mean']
    a['bt_transfer_nu_fission'] = np.where((s > 0)[:, None, :],
                                           nu / np.where(s > 0, s, 1.0)[:, None, :], 0.0)


def _fs_bound(moment, side):
    def fn(a):
        m0 = a['M_mean'][0]
        d, b = _argmax(m0)
        e = a['edges_A_s']
        t = e[1:] if side == 'upper' else e[:-1]
        bound = (a['A_mean'][d, b] * t ** moment).sum()
        a['M_mean'][moment][d, b] = bound * (1.0 + 1e-6 if side == 'upper' else 1.0 - 1e-6)
    return R(fn)


def _fs_global_m1(a):
    hi = a['edges_B_s'][1:]
    a['global_moments_mean'][1] = (a['hist_B_mean'] * hi).sum() * 1.01


def _inactive_a():
    return [i for i in range(12) if i not in MESHES['A']['u']]


def _resave_compressed(e):
    np.savez_compressed(e.npz, **load_npz(e.npz))


def _tfm_a_gen(rel, npz=True):
    def fn(e):
        if npz:
            def f(a):
                a['generation_time_unweighted_s'] = np.float64(
                    a['generation_time_unweighted_s'] * (1.0 + rel))
            e.rewrite(f)
        g = float(load_npz(e.npz)['generation_time_unweighted_s'])
        e.edit(lambda m: m['time_approximation'].update(
            generation_time_unweighted_s=g * (1.0 if npz else 1.0 + rel)))
    return fn


def _k_both(value):
    def fn(e):
        e.rewrite(lambda a: a.update(k_combined_mean=np.float64(value)))
        e.edit(lambda m: m['statepoint_metadata'].update(k_combined=[value, KEFF[1]]))
    return fn


# ---- family order (REV-be3243c-02): consistently permuted family axes. A
# permutation perm puts old family perm[i] at position i (family i + 1).
REVERSED = [5, 4, 3, 2, 1, 0]
SWAP_23 = [0, 2, 1, 3, 4, 5]          # families 2 and 3 (yields 0.219 / 0.196 here)
FAMILY_MESH_STEMS = {
    'p2': ('delayed_nu_fission_mom', 'r1_delayed_nu_fission'),
    'p3': ('delayed_nu_fission_mom', 'r1_delayed_nu_fission', 'bt_delayed_nu_fission',
           'r1_bt_delayed_nu_fission', 'r1_delayed_nu_fission_rowmom')}
FAMILY_GLOBAL_STEMS = ('delayed_nu_fission_global', 'decay_rate', 'ifp_beta_num_by_family',
                       'decay_constant_per_s')
BORN_TYPE_STEMS = ('bt_nu_fission', 'bt_prompt_nu_fission', 'bt_delayed_nu_fission',
                   'bt_birth_fraction', 'bt_transfer_nu_fission', 'bt_column_status',
                   'bt_column_rel_error')


def _take(a, stem, perm, axis):
    """Permute one array (a tally: its mean and std) along `axis`."""
    for k in ((f'{stem}_mean', f'{stem}_std') if f'{stem}_mean' in a else (stem,)):
        a[k] = np.take(a[k], perm, axis=axis)


def _rebuild_born_type_derived(a):
    """The P3 born-type derived arrays recomputed from the (edited) tallies,
    as the exporter derives them (birth fractions from the delayed rows)."""
    for p in ('', 'r1_'):
        s, g, status, rel = born_type_derived(
            a[f'{p}bt_nu_fission_mean'], a[f'{p}bt_prompt_nu_fission_mean'],
            a[f'{p}bt_delayed_nu_fission_mean'], a[f'{p}bt_nu_fission_std'])
        a.update({f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g,
                  f'{p}bt_column_status': status, f'{p}bt_column_rel_error': rel})


def family_permuted(producer, perm, where):
    """A family axis permuted consistently, so that only the family-order
    rules can fire:

    * 'mesh': in the mesh arrays only (an exporter with a mislabelled
      DelayedGroup filter on the mesh tallies; P3: its born-type derived
      arrays rebuilt from those tallies);
    * 'global': in delayed_nu_fission_global only (decay_rate rebuilt from
      the exported, still increasing, decay constants);
    * 'everywhere': mesh, global, decay and IFP arrays and (P3) the born-type
      axis 1..6 with every born-type array: a relabelled export whose only
      flaw is the family order."""
    def fn(a):
        if where in ('mesh', 'everywhere'):
            for stem in FAMILY_MESH_STEMS[producer]:
                _take(a, stem, perm, -1)
        if where == 'global':
            _take(a, 'delayed_nu_fission_global', perm, 0)
            a['decay_rate_mean'] = a['decay_constant_per_s'] * a['delayed_nu_fission_global_mean']
            a['decay_rate_std'] = std_of(a['decay_rate_mean'])
        elif where == 'everywhere':
            for stem in FAMILY_GLOBAL_STEMS:
                _take(a, stem, perm, 0)
            if producer == 'p3':
                tperm = [0] + [1 + i for i in perm]
                for stem in BORN_TYPE_STEMS:
                    _take(a, stem, tperm, 0)
                    _take(a, 'r1_' + stem, tperm, 0)
                _take(a, 'bt_absorption_mom', tperm, 0)
        elif producer == 'p3':
            _rebuild_born_type_derived(a)
    return R(fn)


def _decay_constants_tie(a):
    """Families 2 and 3 with one decay constant (decay rate consistent)."""
    lam = a['decay_constant_per_s']
    lam[2] = lam[1]
    a['decay_rate_mean'][2] = lam[2] * a['delayed_nu_fission_global_mean'][2]
    a['decay_rate_std'] = std_of(a['decay_rate_mean'])


class Case:
    def __init__(self, cid, producer, mutate=None, expect=(), make_kw=None, open_kw=None,
                 match=None, also=()):
        self.id, self.producer, self.mutate = cid, producer, mutate
        self.expect, self.make_kw, self.open_kw = set(expect), make_kw or {}, open_kw
        self.match = match
        self.also = set(also)       # checks that may fire as well (not pinned)


MP, PR, CH, IN = 'manifest_present', 'producer_registered', 'provenance_chain', 'integrity'
FX, EX, LA, VA = 'fixed_strings', 'exporter_self_checks', 'layout', 'values'
H5, ST, DC, BT = 'npz_equals_h5', 'stationarity', 'derived_consistency', 'born_type_consistency'
TR, KC = 'transposition', 'kernel_containment'
INACT = _inactive_a()

CASES = [
    # manifest_present
    Case('no_manifest', 'p3', lambda e: e.manifest.unlink(), {MP}, match='manifest missing'),
    Case('manifest_not_object', 'tfm_a', lambda e: e.manifest.write_text('[1, 2]'), {MP}),
    Case('manifest_unreadable', 'fs', lambda e: e.manifest.write_text('{'), {MP}),
    # producer_registered
    Case('tfm_a_schema_1', 'tfm_a', None, {PR}, make_kw={'version': 1}, match='superseded'),
    Case('unknown_phase', 'p2', M('phase', 'TFM-B P9'), {PR}, match='unknown producer'),
    Case('unknown_kind', 'p3', M('kind', 'eigenvalue export v2'), {PR}),
    Case('unknown_version', 'fs', M('artifact_schema_version', 2), {PR}),
    Case('tfm_a_with_kind', 'tfm_a', M('kind', 'eigenvalue export'), {PR}),
    # provenance_chain (refusals; a missing file is only a warning, tested below)
    Case('run_info_sha', 'p2', UNLINKED('run_info'), {CH}),
    Case('run_info_tool', 'p3', L('run_info', 'tool', 'tfm_b_p3 run'), {CH}),
    Case('run_info_returncode', 'tfm_a', L('run_info', 'returncode', 1), {CH}),
    Case('run_info_statepoint', 'fs', L('run_info', 'statepoints_sha256', {'x.h5': '0' * 64}),
         {CH}),
    Case('run_info_libopenmc', 'p2', L('run_info', 'openmc_binary.libopenmc.sha256',
                                       BUILD_2[0]), {CH}),
    Case('run_info_commit', 'p3', L('run_info', 'openmc_binary.commit_hash_printed',
                                    BUILD_2[1]), {CH}),
    Case('run_info_cross_sections', 'p3', L('run_info', 'cross_sections.sha256', '8' * 64),
         {CH}),
    Case('run_info_inputs', 'tfm_a', L('run_info', ('inputs_sha256', 'settings.xml'), '0' * 64),
         {CH}),
    Case('spec_sha', 'p3', UNLINKED('spec'), {CH}),
    Case('spec_deck', 'p2', L('spec', 'deck_sha256', '8' * 64), {CH}),
    Case('spec_mesh', 'p3', L('spec', 'meshes.R1.lower_left', [-9.0, -4.0, -12.0]), {CH}),
    Case('mesh_spec_mesh', 'tfm_a', L('mesh_spec', 'mesh.dims', [2, 3, 2]), {CH}),
    Case('mesh_spec_sha', 'tfm_a', UNLINKED('mesh_spec'), {CH}),
    Case('fs_spec_kind', 'fs', L('spec', 'kind', 'eigenvalue'), {CH}),
    Case('fs_spec_source', 'fs', L('spec', 'source_file.statepoint_sha256', '0' * 64), {CH}),
    Case('fs_spec_sha', 'fs', UNLINKED('spec'), {CH}),
    # integrity
    Case('npz_bytes', 'p2', _resave_compressed, {IN}),
    Case('npz_pin', 'p3', None, {IN}, open_kw=lambda e: {'pin': '0' * 64}),
    Case('pin_unknown_key', 'tfm_a', None, {IN},
         open_kw=lambda e: {'pin': {'npz': sha256(e.npz), 'zip': 'x'}}),
    Case('pin_manifest', 'fs', None, {IN}, open_kw=lambda e: {'pin': {'manifest': '0' * 64}}),
    Case('partial_npz', 'p3', touch('tfm_b_matrices.npz.partial'), {IN}),
    Case('partial_any', 'fs', touch('fixed_source_kernel.npz.partial-3'), {IN}),
    Case('npz_missing', 'p2', lambda e: e.npz.unlink(), {IN}),
    Case('npz_sha_unrecorded', 'tfm_a', M('artifacts_sha256', {}), {IN}),
    Case('fs_kernel_sha', 'fs', M('kernel_export.sha256', '0' * 64), {IN}),
    Case('fs_kernel_file', 'fs', M('kernel_export.file', 'kernel.npz'), {IN, FX}),
    Case('h5_requested_but_missing', 'p2', None, {IN}, open_kw=lambda e: {'compare_h5': True}),
    Case('h5_pinned_on_fs', 'fs', None, {IN}, open_kw=lambda e: {'pin': {'h5': '0' * 64}}),
    # fixed_strings
    Case('a_normalization', 'tfm_a', M('normalization_basis', NORM_A + ' (per watt)'), {FX}),
    Case('a_flat_index', 'tfm_a', M('orientation.flat_mesh_bin_index',
                                    'd = iz + nz*(iy + ny*ix)'), {FX}),
    Case('a_orientation', 'tfm_a', M('orientation.fission_matrix',
                                     'rows=birth bin, cols=destination bin'), {FX}),
    Case('a_group_structure', 'tfm_a', M('group_structure.energy', 'two-group'), {FX}),
    Case('a_mesh_type', 'tfm_a', M('mesh_binning.type', 'cylindrical'), {FX}),
    Case('a_lambda_eff', 'tfm_a', M('time_approximation.is_lambda_eff', True), {FX}),
    Case('p2_normalization_missing', 'p2', M('normalization_basis'), {FX}),
    Case('p2_bin_order', 'p2', M('mesh_bin_order', 'C order'), {FX}),
    Case('p2_mesh_flat_index', 'p2', M('meshes.R2.flat_index', 'C order'), {FX}),
    Case('p2_mesh_type', 'p2', M('meshes.A.type', 'rectilinear'), {FX}),
    Case('p2_orientation', 'p2', M('orientation.matrices', '(born, dest)'), {FX}),
    Case('p2_units', 'p2', M('units.M_n', 'base score x s^n per watt'), {FX}),
    Case('p3_born_type', 'p3', M('orientation.born_type', '0..5 = families'), {FX}),
    Case('p3_p2_arrays', 'p3', M('orientation.p2_arrays', 'transposed'), {FX}),
    Case('p3_axes', 'p3', M('orientation.axes.bt_nu_fission', ['born_type', 'born', 'dest']),
         {FX}),
    Case('p3_units', 'p3', M('units.bt_birth_fraction', 'per neutron'), {FX}),
    Case('p3_with_p2_units', 'p3', M('units', UNITS_B), {FX}),
    Case('fs_flat_index', 'fs', M('kernel_export.flat_mesh_index', 'C order'), {FX}),
    Case('fs_layout', 'fs', M('kernel_export.layout.A', '(born, dest, time)'), {FX}),
    Case('fs_convention', 'fs', M('kernel_adequacy.convention', 'exp(-i omega t)'), {FX}),
    # exporter_self_checks
    Case('p2_mapping_nonzero', 'p2', M('statepoint_mapping_check.max_abs_diff.absorption_mean',
                                       1e-300), {EX}),
    Case('p3_mapping_uncovered', 'p3',
         M('statepoint_mapping_check.max_abs_diff.r1_bt_nu_fission_std'), {EX}),
    Case('a_mapping_missing', 'tfm_a', M('statepoint_mapping_check'), {EX}),
    Case('p2_round_trip', 'p2', M('round_trip.npz_max_abs_diff', 1e-16), {EX}),
    Case('a_round_trip_h5', 'tfm_a', M('round_trip.h5_max_abs_diff', 2e-17), {EX}),
    Case('p3_reader_cross_check', 'p3',
         M('statepoint_reader_cross_check.max_abs_diff.abs', 2e-12), {EX}),
    Case('p2_reader_cross_check_missing', 'p2', M('statepoint_reader_cross_check'), {EX}),
    Case('p3_born_type_check_A', 'p3',
         M('born_type.A.checks.sum_over_born_type_vs_P2_nu_max_rel', 2e-9), {EX}),
    Case('p3_born_type_check_R1_missing', 'p3',
         M('born_type.R1.checks.r1_rowmom0_vs_r1_delayed_rowsum_max_rel'), {EX}),
    Case('fs_round_trip', 'fs', M('kernel_export.round_trip.npz_max_abs_diff', 1e-18), {EX}),
    Case('fs_round_trip_missing', 'fs', M('kernel_export.round_trip'), {EX}),
    Case('fs_reader_missing', 'fs', M('reader_cross_check_max_abs_diff'), {EX}),
    Case('fs_reader_large', 'fs', M('reader_cross_check_max_abs_diff.fs_time_elem', 1e-11),
         {EX}),
    # layout
    Case('p2_missing_key', 'p2', R(lambda a: a.pop('ifp_denom_std')), {LA}),
    Case('p3_extra_key', 'p3', R(lambda a: a.update(bogus_mean=np.zeros(3))), {LA}),
    Case('a_float32', 'tfm_a', astype('absorption_mean', np.float32), {LA}),
    Case('p3_status_int64', 'p3', astype('bt_column_status', np.int64), {LA}),
    Case('p3_status_float', 'p3', astype('r1_bt_column_status', np.float64), {LA}),
    Case('p2_shape', 'p2', R(lambda a: a.update(
        r2_nu_fission_mean=a['r2_nu_fission_mean'][:, :-1])), {LA}),
    Case('a_xyz_c_shape', 'tfm_a', R(lambda a: a.update(
        inverse_velocity_mean_xyz=a['inverse_velocity_mean'].reshape((2, 2, 3)))), {LA}),
    Case('p3_npz_corner', 'p3', put('r1_mesh_lower_left', 0, -9.0), {LA}),
    Case('p2_npz_dims', 'p2', R(lambda a: a.update(mesh_dims=np.array([2, 3, 2]))), {LA}),
    Case('fs_npz_dims', 'fs', R(lambda a: a.update(mesh_dims=np.array([2, 3, 2]))), {LA}),
    Case('fs_edges_float32', 'fs', astype('edges_A_s', np.float32), {LA}),
    # values
    Case('p2_nan', 'p2', put('inverse_velocity_mean', 0, np.nan), {VA}),
    Case('p3_inf_std', 'p3', put('ifp_beta_num_by_family_std', 2, np.inf), {VA}),
    Case('a_negative_std', 'tfm_a', put('prompt_nu_fission_std_dev', (0, 0), -1e-30), {VA}),
    Case('p2_negative_mean', 'p2', R(lambda a: a['nu_fission_tl_mean'].__setitem__(
        (INACT[0], INACT[1]), -2e-12 * np.abs(a['nu_fission_tl_mean']).max())), {VA}),
    Case('p3_status_code', 'p3', put('bt_column_status', (0, INACT[0]), 4), {VA, DC}),
    Case('p3_relerr', 'p3', put('bt_column_rel_error', (0, INACT[0]), -0.5), {VA, DC}),
    Case('p2_decay_zero', 'p2', put('decay_constant_per_s', 0, 0.0), {VA, DC}),
    Case('p3_k_negative', 'p3', _k_both(-1.0), {VA}),
    Case('fs_nan', 'fs', put('global_moments_std', 1, np.nan), {VA}),
    # stationarity
    Case('p2_birth_fraction_A', 'p2', mul('birth_fraction', 1e-13), {ST}),
    Case('p2_birth_fraction_R2', 'p2', mul('r2_birth_fraction', 1e-13), {ST}),
    Case('p3_birth_fraction_R1', 'p3', mul('r1_birth_fraction', 1e-13), {ST}),
    Case('p3_bt_birth_fraction', 'p3', R(_bump_bt_birth_fraction), {ST}),
    # derived_consistency
    Case('p2_decay_constant', 'p2', mul('decay_constant_per_s', 1e-13), {DC}),
    Case('p3_k_npz', 'p3', R(lambda a: a.update(k_combined_mean=np.float64(1.0072))), {DC}),
    Case('p2_k_manifest', 'p2', M('statepoint_metadata.k_combined', [1.0072, KEFF[1]]), {DC}),
    Case('a_xyz_c_order', 'tfm_a', R(lambda a: a.update(
        inverse_velocity_mean_xyz=a['inverse_velocity_mean'].reshape((3, 2, 2)))), {DC}),
    Case('a_xyz_std_c_order', 'tfm_a', R(lambda a: a.update(
        inverse_velocity_std_dev_xyz=a['inverse_velocity_std_dev'].reshape((3, 2, 2)))), {DC}),
    Case('a_generation_time', 'tfm_a', _tfm_a_gen(1e-12), {DC}),
    Case('a_generation_time_manifest', 'tfm_a', _tfm_a_gen(1e-12, npz=False), {DC}),
    Case('p3_transfer', 'p3', mul('bt_transfer_nu_fission', 1e-12), {DC}),
    Case('p3_status_valid_but_wrong', 'p3', put('r1_bt_column_status', (0, 0), 3), {DC}),
    Case('p3_relerr_value', 'p3', R(lambda a: a['bt_column_rel_error'].__setitem__(
        (0, 0), a['bt_column_rel_error'][0, 0] * (1 + 1e-10))), {DC}),
    Case('fs_edges_start', 'fs', put('edges_A_s', 0, 1e-9), {DC}),
    Case('fs_edges_repeat', 'fs', put('edges_A_s', 2, 1e-6), {DC}),
    Case('fs_global_edges_start', 'fs', put('edges_B_s', 0, 1e-12), {DC}),
    # derived_consistency: family order (REV-be3243c-02)
    Case('p2_family_reversed_in_mesh_arrays', 'p2', family_permuted('p2', REVERSED, 'mesh'), {DC},
         match='family order A.delayed_nu_fission_mom'),
    Case('p2_families_2_3_swapped_in_mesh_arrays', 'p2', family_permuted('p2', SWAP_23, 'mesh'),
         {DC}, match='family order R1.delayed_nu_fission'),
    Case('p2_family_reversed_in_global_only', 'p2', family_permuted('p2', REVERSED, 'global'),
         {DC}, match='family axis permuted'),
    Case('p2_family_reversed_everywhere', 'p2', family_permuted('p2', REVERSED, 'everywhere'),
         {DC}, match='decay_constant_per_s is not strictly increasing'),
    Case('p2_decay_constants_tie', 'p2', R(_decay_constants_tie), {DC},
         match='not strictly increasing'),
    Case('p3_family_reversed_in_mesh_arrays', 'p3', family_permuted('p3', REVERSED, 'mesh'),
         {DC}, match='family order A.bt_delayed_nu_fission'),
    Case('p3_family_and_born_type_reversed_everywhere', 'p3',
         family_permuted('p3', REVERSED, 'everywhere'), {DC}, match='not strictly increasing'),
    # born_type_consistency
    Case('p3_sum_nu', 'p3', R(_bump_bt_nu), {BT}),
    Case('p3_sum_prompt', 'p3', mul('prompt_nu_fission_mom_mean', 2e-9, 0), {BT}),
    Case('p3_sum_delayed', 'p3', mul('delayed_nu_fission_mom_mean', 2e-9, 0), {BT}),
    Case('p3_sum_r1_delayed', 'p3', mul('r1_delayed_nu_fission_mean', 2e-9), {BT}),
    Case('p3_r1_rowmom', 'p3', mul('r1_delayed_nu_fission_rowmom_mean', 2e-9, 0), {BT}),
    # transposition (consistent transposed variants; derived arrays rebuilt)
    Case('a_transposed', 'tfm_a', None, {TR}, make_kw={'transpose': ('A',)},
         match='absorption_per_birth_max'),
    Case('p2_A_transposed', 'p2', None, {TR}, make_kw={'transpose': ('A',)},
         match='absorption_per_birth_max'),
    Case('p2_R1_transposed', 'p2', None, {TR}, make_kw={'transpose': ('R1',)},
         match='production per birth > 3'),
    Case('p3_A_transposed', 'p3', None, {TR}, make_kw={'transpose': ('A',)},
         match='absorption_collision'),
    Case('p3_R1_transposed', 'p3', None, {TR}, make_kw={'transpose': ('R1',)},
         match='R1: 20.000% of active columns'),
    Case('fs_transposed', 'fs', None, {TR}, make_kw={'transpose': ('A',)},
         match='production per birth > 3'),
    # kernel_containment
    Case('fs_sum_A', 'fs', R(lambda a: a['A_mean'].__setitem__(
        _argmax(a['M_mean'][0]), a['A_mean'][_argmax(a['M_mean'][0])] * (1 + 2e-12))), {KC}),
    Case('fs_M1_above', 'fs', _fs_bound(1, 'upper'), {KC}),
    Case('fs_M2_below', 'fs', _fs_bound(2, 'lower'), {KC}),
    Case('fs_A_without_M0', 'fs', put('A_mean', (INACT[0], INACT[1], 0), 1e-20), {KC}),
    Case('fs_global_sum', 'fs', mul('hist_B_mean', 1e-10), {KC}),
    Case('fs_global_M1', 'fs', R(_fs_global_m1), {KC}),
]


@pytest.mark.parametrize('case', CASES, ids=[c.id for c in CASES])
def test_each_check_refuses_its_negative_fixture(tmp_path, case):
    """Each mutation is refused with TFMDataError (a ValueError) and exactly
    the targeted check(s) fail; every check is still reported."""
    e = make(tmp_path, case.producer, **case.make_kw)
    if case.mutate is not None:
        case.mutate(e)
    kw = case.open_kw(e) if case.open_kw else {}
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root, **kw)
    assert isinstance(exc.value, ValueError)
    rec = exc.value.record
    assert set(rec.refusals) == case.expect, rec.to_dict()['checks']
    assert rec.refused and set(rec.checks) == set(tfm.CHECK_ORDER)
    assert list(rec.checks) == list(tfm.CHECK_ORDER)
    for name in case.expect:
        assert rec.status(name) == 'fail' and rec.checks[name]['refusal'] is True
    if case.match:
        assert case.match in str(exc.value)
    json.dumps(rec.to_dict(), allow_nan=False)


def test_every_refusal_check_has_a_negative_fixture():
    fired = set().union(*(c.expect for c in CASES + H5_CASES))
    assert fired == set(tfm.CHECK_ORDER) - {'kinetics_eligibility'}
    for producer in ('tfm_a', 'p2', 'p3', 'fs'):
        assert {IN, FX, EX, LA, VA, TR} <= set().union(
            *(c.expect for c in CASES if c.producer == producer)), producer


def _negative_element(key):
    """One element of arrays[key] set to -2e-12 x max|value| (twice the
    tolerance), at its smallest |value| (an empty element where there is one,
    so no other check moves beyond its tolerance)."""
    def fn(a):
        x = a[key]
        top = float(np.max(np.abs(x)))
        idx = np.unravel_index(int(np.argmin(np.abs(x))), x.shape) if x.ndim else ()
        x[idx] = -2e-12 * top
    return fn


@pytest.mark.parametrize('producer', ['tfm_a', 'p2', 'p3', 'fs'])
def test_every_tally_mean_refuses_a_negative_value(tmp_path, producer):
    """Card: means >= -1e-12 x max|mean| for every tally. Each tally mean the
    fixtures write (the key list comes from this file, not from the
    package's field list; k_combined has its own positive rule), one at a
    time, refuses under 'values' naming that key. The r1 review's surviving
    mutant (the r1_delayed_nu_fission sign rule set to 'any') is killed
    here."""
    keys = sorted(k for k in make(tmp_path / 'ref', producer).arrays
                  if k.endswith('_mean') and k != 'k_combined_mean')
    assert len(keys) == {'tfm_a': 5, 'p2': 17, 'p3': 23, 'fs': 5}[producer], keys
    if producer in ('p2', 'p3'):
        assert 'r1_delayed_nu_fission_mean' in keys
    for key in keys:
        e = make(tmp_path / key, producer)
        e.rewrite(_negative_element(key))
        ds = tfm.open_artifact(e.root, strict=False)
        assert VA in ds.checks.refusals, (key, ds.checks.refusals)
        assert f'{key}: min ' in ds.checks.checks[VA]['detail'], key


def test_non_strict_open_returns_the_refused_dataset(tmp_path):
    e = make(tmp_path, 'p2')
    mul('decay_constant_per_s', 1e-13)(e)
    ds = tfm.open_artifact(e.root, strict=False)
    assert ds.checks.refused and ds.checks.refusals == [DC]
    # manifest / producer failures always raise, even with strict=False
    e.manifest.unlink()
    with pytest.raises(tfm.TFMDataError):
        tfm.open_artifact(e.root, strict=False)


def test_missing_manifest_skips_every_later_check(tmp_path):
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(tmp_path / 'nowhere')
    rec = exc.value.record
    assert rec.refusals == [MP]
    assert all(rec.status(n) == 'skip' for n in tfm.CHECK_ORDER[1:])


@pytest.mark.parametrize('producer,mutate,detail', [
    ('p3', lambda e: Path(e.m()['run_info']['path']).unlink(), 'missing'),
    ('p2', M('run_info'), 'not recorded'),
    ('p2', lambda e: Path(e.m()['spec']['path']).unlink(), 'missing'),
    ('tfm_a', lambda e: Path(e.m()['mesh_spec']['path']).unlink(), 'missing'),
    ('fs', lambda e: Path(e.m()['run_info']['path']).unlink(), 'missing'),
    ('fs', lambda e: [p.unlink() for p in Path(e.m()['run_info']['path']).parent.iterdir()],
     'missing'),
])
def test_missing_provenance_file_is_a_warning_not_a_refusal(tmp_path, producer, mutate, detail):
    """A missing run_info (or spec) leaves chain_verified false and warns;
    it does not refuse (card: 'a warning, not a refusal')."""
    e = make(tmp_path, producer)
    mutate(e)
    ds = tfm.open_artifact(e.root)
    rec = ds.checks
    assert not rec.refused and rec.warnings == [CH] and rec.status(CH) == 'warn'
    assert rec.checks[CH]['refusal'] is False and detail in rec.checks[CH]['detail']
    assert rec.subject['chain_verified'] is False and ds.provenance['chain_verified'] is False
    assert ds.meshes['A'].dims == (3, 2, 2)
    spec_gone = producer == 'fs' and not (Path(e.m()['run_info']['path']).parent
                                          / 'tfm_b_spec.json').exists()
    if spec_gone:             # no spec -> mesh from the npz dims, corners unknown
        assert ds.meshes['A'].sha256 is None and ds.meshes['A'].lower_left is None
    else:
        assert ds.meshes['A'].sha256 is not None


def test_kinetics_eligibility_is_reported_per_producer(tmp_path):
    want = {'tfm_a': (False, False), 'p2': (False, True), 'p3': (True, True),
            'fs': (False, False)}
    for producer, (eligible, typeblind_ok) in want.items():
        rec = tfm.open_artifact(make(tmp_path / producer, producer).root).checks
        info = rec.checks['kinetics_eligibility']
        assert info['status'] == 'info' and info['refusal'] is False
        assert info['values']['eligible'] is eligible
        assert info['values']['eligible_with_allow_typeblind'] is typeblind_ok


# ===================================================================== h5 copy

def H5W(fn):
    """Rewrite only the h5 copy (its new sha recorded in the manifest)."""
    def mutate(e):
        arr = load_npz(e.npz)
        fn(arr)
        save_h5(e.h5, arr)
        e.rehash()
    return mutate


H5_CASES = [
    Case('p3_h5_value', 'p3', H5W(lambda a: a['bt_nu_fission_mean'].__setitem__(
        (0, 0, 0), a['bt_nu_fission_mean'][0, 0, 0] * (1 + 1e-15))), {H5}),
    # a key missing from the h5 fails npz_equals_h5 only (REV-be3243c-06; the
    # npz scan goes on: test_h5_missing_or_unreadable_key_fails_npz_equals_h5_only)
    Case('p2_h5_missing_key', 'p2', H5W(lambda a: a.pop('ifp_denom_std')), {H5}),
    Case('a_h5_dtype', 'tfm_a', H5W(lambda a: a.update(
        absorption_mean=a['absorption_mean'].astype(np.float32))), {H5}),
    Case('p3_h5_sha', 'p3', M(('artifacts_sha256', 'tfm_b_matrices.h5'), '0' * 64), {IN}),
    Case('p2_h5_pin', 'p2', None, {IN}, open_kw=lambda e: {'pin': {'h5': '0' * 64}}),
    Case('a_h5_unlisted', 'tfm_a', M(('artifacts_sha256', 'tfm_a_matrices.h5')), {IN}),
]


@pytest.mark.parametrize('case', H5_CASES, ids=[c.id for c in H5_CASES])
def test_h5_copy_negative_fixtures(tmp_path, case):
    pytest.importorskip('h5py')
    e = make(tmp_path, case.producer, h5=True)
    if case.mutate is not None:
        case.mutate(e)
    kw = dict(case.open_kw(e) if case.open_kw else {}, compare_h5=True)
    with pytest.raises(tfm.TFMDataError) as exc:
        tfm.open_artifact(e.root, **kw)
    got = set(exc.value.record.refusals)
    assert case.expect <= got <= case.expect | case.also, exc.value.record.to_dict()['checks']


@pytest.mark.parametrize('producer', ['tfm_a', 'p2', 'p3'])
def test_h5_copy_equals_npz_and_loads(tmp_path, producer):
    pytest.importorskip('h5py')
    e = make(tmp_path, producer, h5=True)
    ds = tfm.open_artifact(e.root, compare_h5=True,
                           pin={'npz': sha256(e.npz), 'h5': sha256(e.h5),
                                'manifest': e.manifest_sha})
    rec = ds.checks
    assert not rec.refused and rec.status(H5) == 'pass'
    assert rec.checks[H5]['values']['n_keys_compared'] == len(e.arrays)
    for name, mesh, _, keys in CANON[producer]:
        for stat in keys:
            assert np.array_equal(ds.load(name, mesh, stat, source='h5'),
                                  ds.load(name, mesh, stat)), (name, mesh, stat)


def test_h5_not_read_unless_requested(tmp_path):
    e = make(tmp_path, 'p3')
    ds = tfm.open_artifact(e.root)
    assert ds.checks.status(H5) == 'skip' and 'compare_h5=False' in ds.checks.checks[H5]['detail']
    k = tfm.open_artifact(make(tmp_path, 'fs').root, compare_h5=True)
    assert k.checks.status(H5) == 'skip' and 'no h5' in k.checks.checks[H5]['detail']
    assert not k.checks.refused


def _h5_key_as_group(key):
    """The h5 copy with `key` written as an HDF5 group (listed, unreadable
    as an array)."""
    def mutate(e):
        h5py = pytest.importorskip('h5py')
        with h5py.File(e.h5, 'w') as f:
            for k, v in load_npz(e.npz).items():
                if k == key:
                    f.create_group(k)
                else:
                    f.create_dataset(k, data=v)
        e.rehash()
    return mutate


def _h5_not_hdf5(e):
    e.h5.write_bytes(b'not an HDF5 file')
    e.rehash()


@pytest.mark.parametrize('cid,mutate', [
    ('missing_key', H5W(lambda a: a.pop('ifp_denom_std'))),
    ('key_unreadable', _h5_key_as_group('absorption_mean')),
    ('not_hdf5', _h5_not_hdf5),
])
def test_h5_missing_or_unreadable_key_fails_npz_equals_h5_only(tmp_path, cid, mutate):
    """REV-be3243c-06: a key missing from, or unreadable in, the h5 copy (or
    an h5 that is no HDF5 file) fails npz_equals_h5 alone; layout and values
    pass and scan every npz key, and the later checks all run."""
    pytest.importorskip('h5py')
    e = make(tmp_path, 'p2', h5=True)
    mutate(e)
    ds = tfm.open_artifact(e.root, compare_h5=True, strict=False)
    rec = ds.checks
    assert rec.refusals == [H5], rec.to_dict()['checks']
    assert rec.status(IN) == 'pass'
    n = len(load_npz(e.npz))
    assert rec.status(LA) == 'pass' and rec.checks[LA]['values']['n_keys'] == n
    assert rec.status(VA) == 'pass' and rec.checks[VA]['values']['n_arrays'] == n
    for name in (ST, DC, TR):
        assert rec.status(name) == 'pass', name
    h = rec.checks[H5]
    assert h['refusal'] is True
    if cid == 'missing_key':
        assert h['values']['missing_in_h5'] == ['ifp_denom_std']
        assert h['values']['differing_keys'] == [] and h['values']['n_keys_compared'] == n - 1
        assert 'key sets differ' in h['detail']
    elif cid == 'key_unreadable':
        assert h['values']['missing_in_h5'] == []
        assert h['values']['differing_keys'] == ['absorption_mean']
        assert h['values']['n_keys_compared'] == n - 1
        assert 'absorption_mean: h5 read failed' in h['detail']
    else:
        assert 'h5 unreadable' in h['detail']


# ======================================================== threshold boundaries

def _scale_absorption(target):
    """Scale the absorption tally so its largest absorption per birth on
    active columns equals target (computed here, independently)."""
    def fn(a):
        m0 = a['nu_fission_mom_mean'][0] if 'nu_fission_mom_mean' in a else a['nu_fission_mean']
        s = birth_fraction(m0)
        act = s > 0
        key = 'absorption_mean'
        apb = a[key].sum(axis=0)[act] / s[act]
        a[key] = a[key] * (target / apb.max())
    return R(fn)


def family_ratios(a):
    """Per family: mesh-A delayed production (n = 0, summed over dest and
    born) over the global delayed production (computed here)."""
    return (a['delayed_nu_fission_mom_mean'][0].sum(axis=(0, 1))
            / a['delayed_nu_fission_global_mean'])


def _family_spread(target):
    """Scale the family with the largest mesh-A ratio (all moments, mean and
    std) so the per-family ratios spread by exactly `target` (max/min - 1)."""
    def fn(a):
        r = family_ratios(a)
        k = int(np.argmax(r))
        c = r.min() * (1.0 + target) / r[k]
        for key in ('delayed_nu_fission_mom_mean', 'delayed_nu_fission_mom_std'):
            a[key][..., k] *= c
    return R(fn)


def _hot_r2(k):
    u = {i: 1.0 for i in range(200)}
    v = {i: (3.5 if i < k else 1.0) for i in range(200)}
    return dict(MESHES, R2={'dims': (10, 5, 4), 'll': (-8.0, -4.0, -12.0),
                            'ur': (8.0, 4.0, 12.0), 'u': u, 'v': v})


BOUNDARIES = [
    # (id, producer, make kw, mutation, check, refused)
    ('reader_cross_check_at_1e-12', 'p3', {},
     M('statepoint_reader_cross_check.max_abs_diff.abs', 1e-12), EX, False),
    ('born_type_record_at_1e-9', 'p3', {},
     M('born_type.A.checks.sum_over_born_type_vs_P2_nu_max_rel', 1e-9), EX, False),
    ('negative_mean_half_tolerance', 'p2', {}, R(lambda a: a['nu_fission_tl_mean'].__setitem__(
        (INACT[0], INACT[1]), -0.5e-12 * np.abs(a['nu_fission_tl_mean']).max())), VA, False),
    ('negative_mean_twice_tolerance', 'p2', {}, R(lambda a: a['nu_fission_tl_mean'].__setitem__(
        (INACT[0], INACT[1]), -2e-12 * np.abs(a['nu_fission_tl_mean']).max())), VA, True),
    ('stationarity_5e-15', 'p2', {}, mul('birth_fraction', 5e-15), ST, False),
    ('stationarity_2e-14', 'p2', {}, mul('birth_fraction', 2e-14), ST, True),
    ('born_type_sum_0.5e-9', 'p3', {}, mul('prompt_nu_fission_mom_mean', 0.5e-9, 0), BT, False),
    ('born_type_sum_2e-9', 'p3', {}, mul('prompt_nu_fission_mom_mean', 2e-9, 0), BT, True),
    ('kernel_sum_5e-13', 'fs', {}, R(lambda a: a['A_mean'].__setitem__(
        _argmax(a['M_mean'][0]), a['A_mean'][_argmax(a['M_mean'][0])] * (1 + 5e-13))), KC, False),
    ('kernel_sum_2e-12', 'fs', {}, R(lambda a: a['A_mean'].__setitem__(
        _argmax(a['M_mean'][0]), a['A_mean'][_argmax(a['M_mean'][0])] * (1 + 2e-12))), KC, True),
    ('absorption_per_birth_1.4985', 'p2', {}, _scale_absorption(1.5 * (1 - 1e-3)), TR, False),
    ('absorption_per_birth_1.5015', 'p2', {}, _scale_absorption(1.5 * (1 + 1e-3)), TR, True),
    ('tfm_a_absorption_1.4985', 'tfm_a', {}, _scale_absorption(1.5 * (1 - 1e-3)), TR, False),
    ('tfm_a_absorption_1.5015', 'tfm_a', {}, _scale_absorption(1.5 * (1 + 1e-3)), TR, True),
    ('ppb_gt_3_in_1.0pct_of_columns', 'p2', {'meshes': _hot_r2(2)}, None, TR, False),
    ('ppb_gt_3_in_1.5pct_of_columns', 'p2', {'meshes': _hot_r2(3)}, None, TR, True),
    ('family_ratio_spread_0.999e-3', 'p2', {}, _family_spread(0.999e-3), DC, False),
    ('family_ratio_spread_1.001e-3', 'p2', {}, _family_spread(1.001e-3), DC, True),
]


@pytest.mark.parametrize('cid,producer,make_kw,mutate,check,refused', BOUNDARIES,
                         ids=[b[0] for b in BOUNDARIES])
def test_threshold_boundaries(tmp_path, cid, producer, make_kw, mutate, check, refused):
    """Each threshold passes just inside and refuses just outside (absorption
    per birth 1.5; production per birth > 3 in at most 1 % of 200 active
    columns; the 1e-14 / 1e-12 / 1e-9 tolerances; negative means; the 1e-3
    family-ratio spread)."""
    e = make(tmp_path, producer, **make_kw)
    if mutate is not None:
        mutate(e)
    ds = tfm.open_artifact(e.root, strict=False)
    if refused:
        assert ds.checks.refusals == [check], ds.checks.to_dict()['checks'][check]
    else:
        assert not ds.checks.refused and ds.checks.status(check) == 'pass', \
            ds.checks.to_dict()['checks'][check]
    if cid.startswith('ppb'):
        v = ds.checks.checks[TR]['values']['R2']
        assert v['n_active_columns'] == 200
        assert v['production_per_birth_frac_gt_3'] == (0.015 if refused else 0.01)
    if 'absorption' in cid:
        got = ds.checks.checks[TR]['values']['A']['absorption_per_birth_max']
        assert got == pytest.approx(1.5 * (1 + (1e-3 if refused else -1e-3)), rel=1e-12)
    if cid.startswith('family'):
        fam = ds.checks.checks[DC]['values']['family_order']
        want = 1.001e-3 if refused else 0.999e-3
        assert fam['A.delayed_nu_fission_mom']['spread'] == pytest.approx(want, rel=1e-9)
        assert fam['R1.delayed_nu_fission']['spread'] < 1e-6
        assert ds.checks.checks[DC]['limits']['family_ratio_spread_max'] == 1e-3


# ============================================== family order (REV-be3243c-02)

RATIO_KEYS = {
    'p2': {'A.delayed_nu_fission_mom', 'R1.delayed_nu_fission'},
    'p3': {'A.delayed_nu_fission_mom', 'R1.delayed_nu_fission', 'R1.delayed_nu_fission_rowmom',
           'A.bt_delayed_nu_fission', 'R1.bt_delayed_nu_fission'}}


@pytest.mark.parametrize('producer', ['tfm_a', 'p2', 'p3', 'fs'])
def test_family_order_is_recorded_on_clean_exports(tmp_path, producer):
    """TFM-B eigenvalue exports record, under derived_consistency, the decay
    constants (strictly increasing) and per family-resolved mesh array the
    mesh-summed / global delayed-production ratio spread (P2: A and R1; P3:
    also the R1 row moments and both born-type arrays summed over type),
    all far below the 1e-3 limit on these fixtures; TFM-A records that it
    cannot be checked; the fixed-source kernel has no family axis."""
    ds = tfm.open_artifact(make(tmp_path, producer).root)
    assert not ds.checks.refused and ds.checks.status(DC) == 'pass'
    dc = ds.checks.checks[DC]
    if producer == 'tfm_a':
        assert dc['values']['family_order'].startswith('not checkable')
        return
    if producer == 'fs':
        assert 'family_order' not in dc['values']
        return
    fam = dc['values']['family_order']
    assert dc['limits']['family_ratio_spread_max'] == 1e-3
    assert set(fam) == RATIO_KEYS[producer] | {'decay_constant'}
    assert fam['decay_constant']['strictly_increasing'] is True
    assert fam['decay_constant']['per_s'] == pytest.approx(LAM, rel=1e-14)
    for k in RATIO_KEYS[producer]:
        assert 0.0 <= fam[k]['spread'] < 1e-5, (k, fam[k])
        assert len(fam[k]['ratio_to_global']) == NF


FAMILY_RULES = [
    # (id, producer, perm, where, ratio keys over the limit, decay constants increasing)
    ('p2_mesh_reversed', 'p2', REVERSED, 'mesh', RATIO_KEYS['p2'], True),
    ('p2_mesh_2_3_swapped', 'p2', SWAP_23, 'mesh', RATIO_KEYS['p2'], True),
    ('p2_global_reversed', 'p2', REVERSED, 'global', RATIO_KEYS['p2'], True),
    ('p2_reversed_everywhere', 'p2', REVERSED, 'everywhere', set(), False),
    ('p2_2_3_swapped_everywhere', 'p2', SWAP_23, 'everywhere', set(), False),
    ('p3_mesh_reversed', 'p3', REVERSED, 'mesh', RATIO_KEYS['p3'], True),
    ('p3_mesh_2_3_swapped', 'p3', SWAP_23, 'mesh', RATIO_KEYS['p3'], True),
    ('p3_reversed_everywhere', 'p3', REVERSED, 'everywhere', set(), False),
]


@pytest.mark.parametrize('cid,producer,perm,where,bad,increasing', FAMILY_RULES,
                         ids=[f[0] for f in FAMILY_RULES])
def test_family_permutations_are_refused_by_the_rule_that_sees_them(tmp_path, cid, producer,
                                                                    perm, where, bad, increasing):
    """A family axis permuted against the global arrays (mesh arrays only, or
    the global array only) spreads every mesh ratio far beyond 1e-3; one
    permuted everywhere keeps the ratios and breaks the decay-constant
    order. Either way derived_consistency alone refuses the export. The
    spread of a mesh-only permutation is recomputed here from the arrays."""
    e = make(tmp_path, producer)
    before = family_ratios(e.arrays)
    family_permuted(producer, perm, where)(e)
    ds = tfm.open_artifact(e.root, strict=False)
    assert ds.checks.refusals == [DC], ds.checks.to_dict()['checks'][DC]
    fam = ds.checks.checks[DC]['values']['family_order']
    assert fam['decay_constant']['strictly_increasing'] is increasing
    assert set(fam) == RATIO_KEYS[producer] | {'decay_constant'}
    assert {k for k in RATIO_KEYS[producer] if fam[k]['spread'] > 1e-3} == bad
    for k in bad:
        assert fam[k]['spread'] > 0.1, (k, fam[k]['spread'])      # >= 100x the limit
    if where == 'mesh':
        r = family_ratios(e.arrays)
        assert np.allclose(r * e.arrays['delayed_nu_fission_global_mean'],
                           (before * e.arrays['delayed_nu_fission_global_mean'])[perm], rtol=1e-13)
        assert fam['A.delayed_nu_fission_mom']['spread'] == pytest.approx(
            r.max() / r.min() - 1.0, rel=1e-12)


# ============================================================ set-level checks

def opened(*exports, **kw):
    return [tfm.open_artifact(e.root, **kw) for e in exports]


def set_refusals(fn):
    with pytest.raises(tfm.TFMDataError) as exc:
        fn()
    assert isinstance(exc.value, ValueError)
    return set(exc.value.record.refusals), exc.value.record


def test_replica_set_independence_and_compatibility_pass(tmp_path):
    reps = opened(*(make(tmp_path, 'p3', seed=s) for s in (1, 2, 3)))
    rec = tfm.check_replicas(reps)
    assert not rec.refused and not rec.warnings
    v = rec.checks['replica_independence']['values']
    assert v['seeds'] == [1, 2, 3] and v['budget'] == BUDGET
    assert v['statepoint_sha256'] == [statepoint_sha('p3', s) for s in (1, 2, 3)]
    assert rec.checks['compatibility_build']['values'] == {'mode': 'equal',
                                                           'build': list(BUILD_1)}
    for name in ('compatibility_deck_sha256', 'compatibility_cross_sections_sha256',
                 'compatibility_mesh', 'inputs_validated'):
        assert rec.status(name) == 'pass', name
    p2 = opened(*(make(tmp_path, 'p2', seed=s) for s in (1, 2)))
    assert not tfm.check_replicas(p2).refused


def _second(tmp, **kw):
    first = make(tmp, 'p3', seed=1)
    return first, make(tmp, 'p3', **dict({'seed': 2}, **kw))


def _dup_seed(tmp):
    a, b = _second(tmp)
    b.edit(lambda m: (m['budget'].update(seed=1), m['statepoint_metadata'].update(seed=1)))
    return a, b


def _dup_statepoint(tmp):
    a, b = _second(tmp)
    sp1 = a.m()['statepoint_sha256']
    b.edit_linked('run_info', lambda r: r.update(statepoints_sha256={'statepoint.40.h5': sp1}))
    b.edit(lambda m: m.update(statepoint_sha256=sp1))
    return a, b


def _mixed(tmp):
    return make(tmp, 'p2', seed=1), make(tmp, 'p3', seed=2)


def _mesh_variant(**r1):
    return dict(MESHES, R1=dict(MESHES['R1'], **r1))


REPLICA_REFUSALS = [
    ('duplicate_seed', _dup_seed, {'replica_independence'}, 'seeds not distinct'),
    ('duplicate_statepoint', _dup_statepoint, {'replica_independence'},
     'statepoint sha256 not distinct'),
    ('unequal_budget', lambda t: _second(t, budget=dict(BUDGET, n_particles=2000)),
     {'replica_independence'}, 'budgets differ'),
    ('mixed_producers', _mixed, {'replica_independence'}, 'more than one producer'),
    ('deck_differs', lambda t: _second(t, deck='8' * 64), {'compatibility_deck_sha256'}, ''),
    ('cross_sections_differ', lambda t: _second(t, xs='8' * 64),
     {'compatibility_cross_sections_sha256'}, ''),
    ('mesh_corner_differs', lambda t: _second(t, meshes=_mesh_variant(ll=(-9.0, -4.0, -12.0))),
     {'compatibility_mesh'}, 'meshes differ'),
    ('mesh_dims_differ', lambda t: _second(t, meshes=_mesh_variant(dims=(1, 2, 3))),
     {'compatibility_mesh'}, 'meshes differ'),
    ('builds_differ_unlinked', lambda t: _second(t, build=BUILD_2), {'compatibility_build'},
     'not pinned by a passing gate record'),
]


@pytest.mark.parametrize('cid,build,expect,detail', REPLICA_REFUSALS,
                         ids=[r[0] for r in REPLICA_REFUSALS])
def test_replica_set_refusals(tmp_path, cid, build, expect, detail):
    reps = opened(*build(tmp_path))
    got, rec = set_refusals(lambda: tfm.check_replicas(reps))
    assert got == expect, rec.to_dict()['checks']
    assert all(detail in rec.checks[k]['detail'] for k in expect)


def test_replica_set_refuses_empty_and_refused_inputs(tmp_path):
    got, _ = set_refusals(lambda: tfm.check_replicas([]))
    assert got == {'replica_independence'}
    a = make(tmp_path, 'p3', seed=1)
    b = make(tmp_path, 'p3', seed=2)
    mul('decay_constant_per_s', 1e-13)(b)
    reps = [tfm.open_artifact(a.root), tfm.open_artifact(b.root, strict=False)]
    got, _ = set_refusals(lambda: tfm.check_replicas(reps))
    assert got == {'inputs_validated'}


def test_unknown_deck_is_a_warning_not_a_refusal(tmp_path):
    a, b = _second(tmp_path)
    b.edit_linked('spec', lambda r: r.pop('deck_sha256'))
    b.edit(lambda m: m.pop('deck_sha256'))
    rec = tfm.check_replicas(opened(a, b))
    assert not rec.refused and rec.warnings == ['compatibility_deck_sha256']
    assert rec.checks['compatibility_deck_sha256']['values']['unverified'] == \
        ['1:' + tfm.open_artifact(b.root).label]


def test_builds_linked_only_through_pinned_gate_records(tmp_path):
    """Replicas of two builds are compatible only when each is pinned (by
    manifest sha256) by a passing gate record whose neutrality gate covers
    its build; the executable sha alone (shared here) never links them."""
    a = make(tmp_path, 'p3', seed=1, build=BUILD_1)
    b = make(tmp_path, 'p3', seed=2, build=BUILD_2)
    reps = opened(a, b)
    assert reps[0].provenance['build']['executable_sha256'] == \
        reps[1].provenance['build']['executable_sha256']
    both = tfm.load_gate_record(*write_gate_record(tmp_path, 'TFM-B P3', name='g_both',
                                                   exports=(a, b), builds=(BUILD_1, BUILD_2)))
    rec = tfm.check_replicas(reps, gate_records=[both])
    v = rec.checks['compatibility_build']['values']
    assert v['mode'] == 'gate_records' and v['unlinked'] == []
    assert all(links == [str(both.path)] for links in v['links'].values())
    split = [tfm.load_gate_record(*write_gate_record(tmp_path, 'TFM-B P3', name=f'g{i}',
                                                     exports=(e,), builds=(bd,)))
             for i, (e, bd) in enumerate(((a, BUILD_1), (b, BUILD_2)))]
    assert not tfm.check_replicas(reps, gate_records=split).refused
    one_build = tfm.load_gate_record(*write_gate_record(
        tmp_path, 'TFM-B P3', name='g_one_build', exports=(a, b), builds=(BUILD_1,)))
    one_pin = tfm.load_gate_record(*write_gate_record(
        tmp_path, 'TFM-B P3', name='g_one_pin', exports=(a,), builds=(BUILD_1, BUILD_2)))
    for gates in ([], [one_build], [one_pin], [split[0]]):
        got, rec = set_refusals(lambda: tfm.check_replicas(reps, gate_records=gates))
        assert got == {'compatibility_build'}
        want = [f'{i}:{r.label}' for i, r in enumerate(reps)] if not gates else \
            ['1:' + reps[1].label]
        assert rec.checks['compatibility_build']['values']['unlinked'] == want
    # an artifact edited after the gate record pinned it is no longer linked
    b.edit(lambda m: m.update(note='edited after pinning'))
    reps2 = opened(a, b)
    got, _ = set_refusals(lambda: tfm.check_replicas(reps2, gate_records=[both]))
    assert got == {'compatibility_build'}


# ---------------------------------------------------------------- gate records

def _gate_result_changed(tmp):
    path, sha = write_gate_record(tmp, 'TFM-B P3', exports=(), builds=(BUILD_1,))
    (path.parent / 'analysis' / 'analysis.json').write_text('{"x": 2}')
    return path, sha


def _gate_unrecorded(tmp):
    path, _ = write_gate_record(tmp, 'TFM-B P3', builds=(BUILD_1,))
    m = read_json(path)
    m['results'].pop('gates.json')
    return path, write_json(path, m)


GATE_REFUSALS = [
    ('wrong_pin', lambda t: (write_gate_record(t, 'TFM-B P3')[0], '0' * 64),
     {'gate_record_pinned'}),
    ('no_pin', lambda t: (write_gate_record(t, 'TFM-B P3')[0], ''), {'gate_record_pinned'}),
    ('wrong_kind', lambda t: write_gate_record(t, 'TFM-B P3', kind='gates_v1 analysis'),
     {'gate_record_kind'}),
    ('wrong_phase', lambda t: write_gate_record(t, 'TFM-A', gate_key='neutrality'),
     {'gate_record_kind'}),
    ('result_changed', _gate_result_changed, {'gate_record_results'}),
    ('gates_json_unrecorded', _gate_unrecorded, {'gate_record_results', 'gate_record_neutrality'}),
    ('a_failed_gate', lambda t: write_gate_record(t, 'TFM-B P3',
                                                  summary={'neutrality': True, 'G6': False}),
     {'gate_record_pass'}),
    ('no_passing_gate', lambda t: write_gate_record(t, 'TFM-B P2', summary={'G3': None}),
     {'gate_record_pass'}),
    ('neutrality_failed', lambda t: write_gate_record(t, 'TFM-B P3', passed=False,
                                                      summary={'G2': True}),
     {'gate_record_neutrality'}),
    ('neutrality_under_other_key', lambda t: write_gate_record(t, 'TFM-B P3', gate_key='G7'),
     {'gate_record_neutrality'}),
    ('no_replica_builds', lambda t: write_gate_record(t, 'TFM-B P2', builds=()),
     {'gate_record_neutrality'}),
    ('build_without_commit', lambda t: write_gate_record(t, 'TFM-B P2',
                                                         builds=((BUILD_1[0], None),)),
     {'gate_record_neutrality'}),
    ('missing', lambda t: (Path(t) / 'nowhere' / 'manifest.json', '0' * 64),
     {'gate_record_present'}),
]


@pytest.mark.parametrize('cid,build,expect', GATE_REFUSALS, ids=[g[0] for g in GATE_REFUSALS])
def test_gate_record_refusals(tmp_path, cid, build, expect):
    path, sha = build(tmp_path)
    got, rec = set_refusals(lambda: tfm.load_gate_record(path, sha))
    assert got == expect, rec.to_dict()['checks']


@pytest.mark.parametrize('phase', ['TFM-B P2', 'TFM-B P3'])
def test_gate_record_pass_pins_and_covers(tmp_path, phase):
    e = make(tmp_path, 'p3' if phase == 'TFM-B P3' else 'p2')
    k = make(tmp_path, 'fs')
    path, sha = write_gate_record(tmp_path, phase, exports=(e,), fixed_source=k,
                                  builds=(BUILD_2, BUILD_1))
    g = tfm.load_gate_record(path.parent, sha)          # directory or manifest path
    assert isinstance(g, tfm.GateRecord) and not g.record.refused
    assert g.sha256 == sha and g.phase == phase
    assert g.pins(tfm.open_artifact(e.root)) and g.pins(tfm.open_artifact(k.root))
    assert g.covers_build(BUILD_1) and g.covers_build(BUILD_2)
    assert not g.covers_build(('9' * 64, BUILD_1[1]))
    assert not g.pins(tfm.open_artifact(make(tmp_path, 'p3', seed=9).root))


# ------------------------ gate records: the cited neutrality manifest (REV-be3243c-03)

def _cite(**kw):
    """cite_edit: set (or, with None, drop) fields of the gate's citation."""
    def fn(cite, path):
        out = dict(cite)
        for k, v in kw.items():
            if v is None:
                out.pop(k, None)
            else:
                out[k] = v
        return out
    return fn


def _cite_missing(cite, path):
    path.unlink()
    return cite


def _cite_unreadable(cite, path):
    path.write_text('{"pass": true, ')
    return dict(cite, sha256=sha256(path))


@pytest.mark.parametrize('spelling', ['absolute', 'relative_to_an_ancestor'])
def test_gate_record_verifies_the_neutrality_manifest_it_cites(tmp_path, spelling):
    """The neutrality manifest a gate record cites is read and verified: its
    sha256, pass, clean-base reference statepoint and the commit its binary
    printed (the covered build's). A relative citation resolves against the
    record's directory and its ancestors (repository-root-relative paths)."""
    kw = {}
    if spelling == 'relative_to_an_ancestor':
        kw['cite_edit'] = lambda c, p: dict(c, path=os.path.relpath(p, tmp_path))
    path, sha = write_gate_record(tmp_path, 'TFM-B P2', builds=(BUILD_1,), **kw)
    g = tfm.load_gate_record(path, sha)
    assert not g.record.refused and not g.record.warnings
    chk = g.record.checks['gate_record_neutrality_reference']
    nm_path = tmp_path / 'gates_v2_neutrality' / 'manifest.json'
    assert chk['status'] == 'pass' and chk['refusal'] is False
    assert Path(chk['values']['path_resolved']).resolve() == nm_path.resolve()
    assert chk['values']['sha256'] == chk['values']['sha256_recorded'] == sha256(nm_path)
    assert chk['values']['clean_base_statepoint_sha256'] == CLEAN_BASE
    assert chk['values']['commit_printed'] == BUILD_1[1]
    assert g.neutrality_reference == CLEAN_BASE == g.record.subject['neutrality_reference']


NEUTRALITY_WARNINGS = [
    ('no_path', {'cite_edit': _cite(path=None)}, 'cites no manifest path'),
    ('no_sha256', {'cite_edit': _cite(sha256=None)}, 'cites no manifest path and sha256'),
    ('file_missing', {'cite_edit': _cite_missing}, 'missing'),
]


@pytest.mark.parametrize('cid,kw,detail', NEUTRALITY_WARNINGS,
                         ids=[w[0] for w in NEUTRALITY_WARNINGS])
def test_gate_record_without_its_neutrality_manifest_warns_and_links_no_build(tmp_path, cid, kw,
                                                                              detail):
    """A neutrality manifest not cited (path and sha256) or not on disk is a
    warning: the record loads, but its clean-base reference is unknown, so
    it links no build (builds that differ stay incompatible); equal builds
    need no link."""
    a = make(tmp_path, 'p3', seed=1, build=BUILD_1)
    b = make(tmp_path, 'p3', seed=2, build=BUILD_2)
    g1 = tfm.load_gate_record(*write_gate_record(tmp_path, 'TFM-B P3', name='g1', exports=(a,),
                                                 builds=(BUILD_1,)))
    g2 = tfm.load_gate_record(*write_gate_record(tmp_path, 'TFM-B P3', name='g2', exports=(b,),
                                                 builds=(BUILD_2,), **kw))
    assert not g2.record.refused and g2.record.warnings == ['gate_record_neutrality_reference']
    chk = g2.record.checks['gate_record_neutrality_reference']
    assert chk['status'] == 'warn' and chk['refusal'] is False and detail in chk['detail']
    assert 'cannot link builds' in chk['detail']
    assert g2.neutrality_reference is None and g2.record.subject['neutrality_reference'] is None
    reps = opened(a, b)
    got, rec = set_refusals(lambda: tfm.check_replicas(reps, gate_records=[g1, g2]))
    assert got == {'compatibility_build'}
    cb = rec.checks['compatibility_build']
    assert 'cite no verified neutrality manifest' in cb['detail'] and '1:' in cb['detail']
    assert cb['values']['unlinked'] == []          # pinned and covered, but unreferenced
    assert cb['values']['neutrality_references'] == {f'0:{reps[0].label}': [CLEAN_BASE],
                                                     f'1:{reps[1].label}': []}
    c = make(tmp_path, 'p3', seed=3, build=BUILD_2)
    assert not tfm.check_replicas(opened(b, c), gate_records=[g2]).refused


NEUTRALITY_REFUSALS = [
    ('sha256_mismatch', {'cite_edit': _cite(sha256='0' * 64)}, 'differs from the recorded'),
    ('manifest_not_passed', {'neutrality_edit': lambda nm: nm.update({'pass': False})},
     'did not pass'),
    ('no_clean_base_reference', {'neutrality_edit': lambda nm: nm.pop('reference_clean_base')},
     'names no reference_clean_base'),
    ('other_commit', {'neutrality_edit': lambda nm: nm['binary'].update(
        openmc_v_output=openmc_v_output('c' * 40))}, 'printed commits'),
    ('unreadable_json', {'cite_edit': _cite_unreadable}, 'unreadable JSON'),
]


@pytest.mark.parametrize('cid,kw,detail', NEUTRALITY_REFUSALS,
                         ids=[r[0] for r in NEUTRALITY_REFUSALS])
def test_gate_record_refuses_a_contradicting_neutrality_manifest(tmp_path, cid, kw, detail):
    """A cited neutrality manifest that is on disk but has another sha256,
    did not pass, names no clean-base reference, was run by another commit
    than the covered build printed, or is not JSON refuses the gate record."""
    path, sha = write_gate_record(tmp_path, 'TFM-B P3', builds=(BUILD_1,), **kw)
    got, rec = set_refusals(lambda: tfm.load_gate_record(path, sha))
    assert got == {'gate_record_neutrality_reference'}, rec.to_dict()['checks']
    assert detail in rec.checks['gate_record_neutrality_reference']['detail']


def test_differing_builds_link_only_through_one_shared_neutrality_reference(tmp_path):
    """Builds that differ are linked only when the gate records linking the
    inputs share one clean-base reference (the statepoint each covered build
    reproduced bitwise): records of two references link nothing; one
    reference common to every input suffices."""
    a = make(tmp_path, 'p3', seed=1, build=BUILD_1)
    b = make(tmp_path, 'p3', seed=2, build=BUILD_2)
    reps = opened(a, b)
    labs = [f'{i}:{r.label}' for i, r in enumerate(reps)]

    def gate(name, exports, builds, base):
        return tfm.load_gate_record(*write_gate_record(
            tmp_path, 'TFM-B P3', name=name, exports=exports, builds=builds, clean_base=base))
    g1 = gate('g1', (a,), (BUILD_1,), CLEAN_BASE)
    g2_same = gate('g2_same', (b,), (BUILD_2,), CLEAN_BASE)
    g2_other = gate('g2_other', (b,), (BUILD_2,), OTHER_BASE)
    rec = tfm.check_replicas(reps, gate_records=[g1, g2_same])
    v = rec.checks['compatibility_build']['values']
    assert v['mode'] == 'gate_records' and v['common_neutrality_reference'] == CLEAN_BASE
    assert v['neutrality_references'] == {labs[0]: [CLEAN_BASE], labs[1]: [CLEAN_BASE]}
    got, rec = set_refusals(lambda: tfm.check_replicas(reps, gate_records=[g1, g2_other]))
    assert got == {'compatibility_build'}
    cb = rec.checks['compatibility_build']
    assert 'share no neutrality reference' in cb['detail'] and cb['values']['unlinked'] == []
    assert cb['values']['neutrality_references'] == {labs[0]: [CLEAN_BASE], labs[1]: [OTHER_BASE]}
    assert cb['values']['common_neutrality_reference'] == []
    # a reference common to all inputs links them, although input 0 also has another
    both = gate('both_other', (a, b), (BUILD_1, BUILD_2), OTHER_BASE)
    v = tfm.check_replicas(reps, gate_records=[g1, both]).checks['compatibility_build']['values']
    assert v['common_neutrality_reference'] == OTHER_BASE
    assert v['neutrality_references'] == {labs[0]: sorted([CLEAN_BASE, OTHER_BASE]),
                                          labs[1]: [OTHER_BASE]}


def test_fixed_source_binding_needs_one_neutrality_reference_across_builds(tmp_path):
    """The real P3-replicas + P2-kernel configuration: the P2 and P3 gate
    records bind the builds only when their neutrality manifests name the
    same clean base."""
    reps = [make(tmp_path, 'p3', seed=s, build=BUILD_2) for s in (1, 2)]
    k = make(tmp_path, 'fs', build=BUILD_1)
    kernel, rds = tfm.open_artifact(k.root), opened(*reps)
    g3 = tfm.load_gate_record(*write_gate_record(tmp_path, 'TFM-B P3', name='g3', exports=reps,
                                                 builds=(BUILD_2,)))
    for base, refused in ((CLEAN_BASE, False), (OTHER_BASE, True)):
        g2 = tfm.load_gate_record(*write_gate_record(
            tmp_path, 'TFM-B P2', name=f'g2_{base[:6]}', fixed_source=k, builds=(BUILD_1,),
            clean_base=base))
        if not refused:
            b = tfm.bind_fixed_source(kernel, rds, gate_records=[g2, g3])
            assert b.record.checks['compatibility_build']['values'][
                'common_neutrality_reference'] == CLEAN_BASE
            continue
        got, rec = set_refusals(lambda: tfm.bind_fixed_source(kernel, rds, gate_records=[g2, g3]))
        assert got == {'compatibility_build'}
        assert 'share no neutrality reference' in rec.checks['compatibility_build']['detail']


# ------------------------------------------------------- fixed-source binding

def _binding_world(tmp, n=3):
    """The real configuration: P3 replicas (build 2) and a P2 fixed-source
    kernel (build 1), linked only through the P2 and P3 gate records."""
    reps = [make(tmp, 'p3', seed=s, build=BUILD_2) for s in range(1, n + 1)]
    k = make(tmp, 'fs', build=BUILD_1)
    g2 = write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=k, builds=(BUILD_1,))
    g3 = write_gate_record(tmp, 'TFM-B P3', name='g3', exports=reps, builds=(BUILD_2,))
    return reps, k, g2, g3


def test_fixed_source_binding_cross_build_through_gate_records(tmp_path):
    reps, k, g2, g3 = _binding_world(tmp_path)
    kernel, rds = tfm.open_artifact(k.root), opened(*reps)
    gates = [tfm.load_gate_record(*g2), tfm.load_gate_record(*g3)]
    b = tfm.bind_fixed_source(kernel, rds, gate_records=gates)
    assert isinstance(b, tfm.KernelBinding) and not b.record.refused
    rec = b.record
    assert rec.checks['compatibility_build']['values']['mode'] == 'gate_records'
    assert rec.status('kernel_validated') == 'pass'
    assert rec.checks['kernel_validated']['values']['npz_sha256'] == \
        k.m()['kernel_export']['sha256'] == sha256(k.npz)
    v = rec.checks['no_kernel_share']['values']
    assert v['max'] == 0.0 and set(v['n_elements'].values()) == {0}
    assert rec.checks['no_kernel_share']['limits'] == {'max': 1e-3}
    info = rec.checks['no_kernel_fallback']
    assert info['status'] == 'info' and 'two_moment' in info['values']['policy']
    assert 'never a constant' in info['values']['policy']
    assert set(b.no_kernel_share) == {r.label for r in rds}
    assert all(not m.any() for m in b.no_kernel_mask.values())
    for gs in ([], gates[1:], [gates[0]]):
        got, rec = set_refusals(lambda: tfm.bind_fixed_source(kernel, rds, gate_records=gs))
        assert got == {'compatibility_build'}, rec.to_dict()['checks']
    wrong = tfm.load_gate_record(*write_gate_record(tmp_path, 'TFM-B P2', name='g2_wrong_build',
                                                    fixed_source=k, builds=(BUILD_2,)))
    got, _ = set_refusals(lambda: tfm.bind_fixed_source(kernel, rds,
                                                        gate_records=[wrong, gates[1]]))
    assert got == {'compatibility_build'}


def test_fixed_source_binding_same_build_needs_no_gate_record(tmp_path):
    reps = opened(*(make(tmp_path, 'p2', seed=s) for s in (1, 2)))
    b = tfm.bind_fixed_source(tfm.open_artifact(make(tmp_path, 'fs').root), reps)
    assert b.record.checks['compatibility_build']['values']['mode'] == 'equal'


def _drop_sets(m0):
    """Smallest-first element prefixes of the replica M0 whose share is just
    below and just above the 1e-3 limit (computed here)."""
    tot = m0.sum()
    order = [tuple(int(x) for x in np.unravel_index(i, m0.shape)) for i in np.argsort(m0, None)
             if m0.flat[i] > 0]
    below, cum = [], 0.0
    for el in order:
        if cum + m0[el] / tot > 1e-3:
            return below, below + [el]
        below.append(el)
        cum += m0[el] / tot
    raise AssertionError('no crossing')


@pytest.mark.parametrize('side', ['below', 'above'])
def test_no_kernel_share_limit(tmp_path, side):
    """Elements with replica production but no fixed-source tally: their
    production share is recorded per replica and refused above 1e-3."""
    rep = make(tmp_path, 'p2', seed=1)
    m0 = rep.arrays['nu_fission_mom_mean'][0]
    below, above = _drop_sets(m0)
    drop = below if side == 'below' else above
    assert drop
    share = sum(m0[el] for el in drop) / m0.sum()
    assert (share <= 1e-3) == (side == 'below')
    k = make(tmp_path, 'fs', drop=drop)
    kernel, reps = tfm.open_artifact(k.root), opened(rep, make(tmp_path, 'p2', seed=2))
    if side == 'below':
        b = tfm.bind_fixed_source(kernel, reps)
        rec = b.record
        mask = b.no_kernel_mask[reps[0].label]
        assert {tuple(int(x) for x in i) for i in np.argwhere(mask)} == set(drop)
        assert b.no_kernel_share[reps[0].label] == pytest.approx(share, rel=1e-12)
    else:
        got, rec = set_refusals(lambda: tfm.bind_fixed_source(kernel, reps))
        assert got == {'no_kernel_share'}
    v = rec.checks['no_kernel_share']['values']
    assert v['max'] == pytest.approx(share, rel=1e-12)
    assert set(v['n_elements'].values()) == {len(drop)}
    assert set(v['fixed_source_elements_without_replica_production'].values()) == {0}


def test_no_kernel_share_counts_kernel_only_elements_separately(tmp_path):
    """Fixed-source elements without replica production are recorded, not
    counted in the share."""
    rep = make(tmp_path, 'p2', seed=1)
    m0 = rep.arrays['nu_fission_mom_mean'][0]
    el = tuple(int(x) for x in np.unravel_index(int(np.argmax(m0)), m0.shape))

    def zero(a):
        for key in ('nu_fission_mom_mean', 'prompt_nu_fission_mom_mean'):
            a[key][:, el[0], el[1]] = 0.0
        a['delayed_nu_fission_mom_mean'][:, el[0], el[1], :] = 0.0
        a['birth_fraction'] = birth_fraction(a['nu_fission_mom_mean'][0])
    rep.rewrite(zero)
    b = tfm.bind_fixed_source(tfm.open_artifact(make(tmp_path, 'fs').root), opened(rep))
    v = b.record.checks['no_kernel_share']['values']
    assert v['max'] == 0.0
    assert set(v['fixed_source_elements_without_replica_production'].values()) == {1}


def _refused_kernel(tmp):
    k = make(tmp, 'fs')
    mul('hist_B_mean', 1e-10)(k)
    return tfm.open_artifact(k.root, strict=False)


def _kernel_bad_sha(tmp):
    k = make(tmp, 'fs')
    M('kernel_export.sha256', '0' * 64)(k)
    return tfm.open_artifact(k.root, strict=False)


def _kernel_corner(tmp):
    k = make(tmp, 'fs')
    L('spec', 'meshes.A.lower_left', [-31.0, -20.0, -10.0])(k)
    return tfm.open_artifact(k.root)


BINDING_REFUSALS = [
    ('mesh_R1', lambda t: tfm.open_artifact(make(t, 'fs').root), 'p2', {'mesh': 'R1'},
     {'binding_inputs'}),
    ('kernel_is_eigen', lambda t: tfm.open_artifact(make(t, 'p2', seed=9).root), 'p2', {},
     {'binding_inputs', 'kernel_validated'}),
    ('replicas_tfm_a', lambda t: tfm.open_artifact(make(t, 'fs').root), 'tfm_a', {},
     {'binding_inputs'}),
    ('no_replicas', lambda t: tfm.open_artifact(make(t, 'fs').root), None, {},
     {'binding_inputs'}),
    ('kernel_containment_refused', _refused_kernel, 'p2', {}, {'kernel_validated'}),
    ('kernel_sha_not_kernel_export', _kernel_bad_sha, 'p2', {}, {'kernel_validated'}),
    ('kernel_mesh_corner', _kernel_corner, 'p2', {}, {'compatibility_mesh'}),
    ('kernel_deck', lambda t: tfm.open_artifact(make(t, 'fs', deck='8' * 64).root), 'p2', {},
     {'compatibility_deck_sha256'}),
    ('kernel_cross_sections', lambda t: tfm.open_artifact(make(t, 'fs', xs='8' * 64).root),
     'p2', {}, {'compatibility_cross_sections_sha256'}),
]


@pytest.mark.parametrize('cid,kernel,replica,kw,expect', BINDING_REFUSALS,
                         ids=[b[0] for b in BINDING_REFUSALS])
def test_fixed_source_binding_refusals(tmp_path, cid, kernel, replica, kw, expect):
    kern = kernel(tmp_path)
    reps = [] if replica is None else opened(make(tmp_path, replica))
    got, rec = set_refusals(lambda: tfm.bind_fixed_source(kern, reps, **kw))
    assert got == expect, rec.to_dict()['checks']


def test_fixed_source_binding_refuses_a_refused_replica(tmp_path):
    rep = make(tmp_path, 'p2')
    mul('birth_fraction', 1e-13)(rep)
    reps = [tfm.open_artifact(rep.root, strict=False)]
    got, _ = set_refusals(lambda: tfm.bind_fixed_source(
        tfm.open_artifact(make(tmp_path, 'fs').root), reps))
    assert got == {'inputs_validated'}


def _kernel_without_spec(tmp, dims=None):
    """A fixed-source check whose run_info and tfm_b_spec.json are gone: its
    mesh is known from the npz mesh_dims only (no corners, no mesh hash)."""
    k = make(tmp, 'fs')
    if dims is not None:
        k.rewrite(lambda a: a.update(mesh_dims=np.array(dims, dtype=np.int64)))
    for p in Path(k.m()['run_info']['path']).parent.iterdir():
        p.unlink()
    return k


def test_fixed_source_mesh_known_by_dims_only_is_a_warning(tmp_path):
    """REV-be3243c-07: a kernel mesh compared on its dims only is recorded
    as a warning (unverified), like the deck and cross sections the missing
    provenance leaves unknown, not as a pass; dims that differ still refuse."""
    kernel = tfm.open_artifact(_kernel_without_spec(tmp_path).root)
    assert kernel.meshes['A'].sha256 is None and kernel.checks.warnings == [CH]
    b = tfm.bind_fixed_source(kernel, opened(make(tmp_path, 'p2', seed=1)))
    rec = b.record
    assert not rec.refused
    assert set(rec.warnings) == {'compatibility_mesh', 'compatibility_deck_sha256',
                                 'compatibility_cross_sections_sha256'}
    m = rec.checks['compatibility_mesh']
    assert m['status'] == 'warn' and m['refusal'] is False
    assert m['values']['unverified'] == ['A'] and 'dims only' in m['detail']
    other = tfm.open_artifact(_kernel_without_spec(tmp_path / 'k2', dims=(2, 3, 2)).root)
    assert other.meshes['A'].dims == (2, 3, 2) and not other.checks.refused
    got, rec = set_refusals(lambda: tfm.bind_fixed_source(
        other, opened(make(tmp_path / 'r2', 'p2', seed=1))))
    assert got == {'compatibility_mesh'}
    assert 'meshes differ' in rec.checks['compatibility_mesh']['detail']


def test_fixed_source_binding_refuses_duplicate_replica_labels(tmp_path):
    """REV-be3243c-09: the no-kernel masks and shares are keyed by replica
    label (producer, seed, last two path parts), so two replicas with one
    label (the real P3 analysis_run/ and reprov/ eig_seed1, or one dataset
    twice) are refused under binding_inputs instead of sharing an entry."""
    a = make(tmp_path / 'analysis_run', 'p2', seed=1)
    b = make(tmp_path / 'reprov', 'p2', seed=1)
    kernel = tfm.open_artifact(make(tmp_path, 'fs').root)
    ra, rb = opened(a, b)
    assert ra.label == rb.label and ra.root != rb.root
    for reps in ([ra, rb], [ra, ra]):
        got, rec = set_refusals(lambda: tfm.bind_fixed_source(kernel, reps))
        assert got == {'binding_inputs'}, rec.to_dict()['checks']
        chk = rec.checks['binding_inputs']
        assert chk['values']['duplicate_labels'] == [ra.label] and 'not unique' in chk['detail']
    ok = tfm.bind_fixed_source(kernel, opened(a, make(tmp_path, 'p2', seed=2)))
    assert len(ok.no_kernel_share) == len(ok.no_kernel_mask) == 2
    assert ok.record.checks['binding_inputs']['values']['duplicate_labels'] == []


# ----------------------------------------------------------- require_kinetics

def test_require_kinetics(tmp_path):
    p3 = tfm.open_artifact(make(tmp_path, 'p3').root)
    assert tfm.require_kinetics(p3) is None
    p2 = tfm.open_artifact(make(tmp_path, 'p2').root)
    with pytest.raises(tfm.TFMDataError, match='-8.5 %') as exc:
        tfm.require_kinetics(p2)
    assert exc.value.record.refusals == ['kinetics_eligibility']
    assert tfm.require_kinetics(p2, allow_typeblind=True) is None
    for producer, match in (('tfm_a', 'no time moments'), ('fs', 'fixed-source kernel')):
        ds = tfm.open_artifact(make(tmp_path, producer).root)
        for allow in (False, True):
            with pytest.raises(tfm.TFMDataError, match=match):
                tfm.require_kinetics(ds, allow_typeblind=allow)


# ========================================================================= CLI

def cli(*args):
    return tfm_validate.main([str(a) for a in args])


def _outputs(out):
    return {p.name: p.read_bytes() for p in sorted(Path(out).iterdir())}


def test_cli_exit_0_writes_check_record_then_manifest_last(tmp_path, monkeypatch):
    e = make(tmp_path, 'p3')
    out = tmp_path / 'out'
    order, real = [], tfm_validate._write_atomic

    def spy(path, text):
        order.append(Path(path).name)
        real(path, text)
    monkeypatch.setattr(tfm_validate, '_write_atomic', spy)
    assert cli(e.root, '--output-dir', out, '--pin', f'{e.root}={sha256(e.npz)}') == 0
    assert order == ['check_record.json', 'manifest.json']
    assert sorted(_outputs(out)) == ['check_record.json', 'manifest.json']     # no .writing
    man = read_json(out / 'manifest.json')
    assert man['refused'] is False and man['kind'] == 'tfm-c p1 check record'
    assert man['check_record_sha256'] == sha256(out / 'check_record.json')
    rec = read_json(out / 'check_record.json')
    assert rec['refused'] is False and len(rec['artifacts']) == 1
    art = rec['artifacts'][0]
    assert art['refused'] is False and list(art['checks']) == list(tfm.CHECK_ORDER)
    assert art['checks']['integrity']['values']['npz']['sha256_pin'] == sha256(e.npz)
    assert art['dataset']['producer']['label'] == 'tfm_b_p3_eigen_v1'
    assert rec['peak_rss_bytes'] > 0 and set(rec['threads']) == {
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'}


def test_cli_exit_2_on_refusal_and_records_every_input(tmp_path):
    good = make(tmp_path, 'p2', seed=1)
    bad = make(tmp_path, 'p2', seed=2)
    mul('decay_constant_per_s', 1e-13)(bad)
    out = tmp_path / 'out'
    assert cli(good.root, bad.root, '--output-dir', out) == 2
    assert read_json(out / 'manifest.json')['refused'] is True
    rec = read_json(out / 'check_record.json')
    assert [a['refused'] for a in rec['artifacts']] == [False, True]
    assert rec['artifacts'][1]['refusals'] == [DC]
    out2 = tmp_path / 'out2'
    assert cli(good.root, '--output-dir', out2, '--pin', f'{good.root}={"0" * 64}') == 2
    assert read_json(out2 / 'check_record.json')['artifacts'][0]['refusals'] == [IN]
    out3 = tmp_path / 'out3'
    assert cli(tmp_path / 'nowhere', '--output-dir', out3) == 2
    assert read_json(out3 / 'check_record.json')['artifacts'][0]['refusals'] == [MP]


@pytest.mark.parametrize('existing', ['check_record.json', 'manifest.json', 'both'])
def test_cli_refuses_an_existing_output_and_leaves_it_untouched(tmp_path, existing):
    e = make(tmp_path, 'tfm_a')
    out = tmp_path / 'out'
    assert cli(e.root, '--output-dir', out) == 0
    if existing != 'both':
        other = 'manifest.json' if existing == 'check_record.json' else 'check_record.json'
        (out / other).unlink()
    before = _outputs(out)
    assert cli(e.root, '--output-dir', out) == 2
    assert _outputs(out) == before


def test_cli_invalid_invocation_exits_2_and_writes_nothing(tmp_path):
    e = make(tmp_path, 'p2')
    out = tmp_path / 'out'
    for args in (('--output-dir', out), (e.root,), (e.root, '--output-dir', out, '--bogus')):
        with pytest.raises(SystemExit) as exc:
            cli(*args)
        assert exc.value.code == 2
    assert not out.exists()


def test_cli_replica_set_and_fixed_source_binding(tmp_path):
    reps, k, g2, g3 = _binding_world(tmp_path, n=2)
    roots = [r.root for r in reps]
    gate_args = ['--gate-record', f'{g2[0]}={g2[1]}', '--gate-record', f'{g3[0]}={g3[1]}']
    out = tmp_path / 'ok'
    assert cli(*roots, '--replica-set', '--fixed-source', k.root, *gate_args,
               '--output-dir', out) == 0
    rec = read_json(out / 'check_record.json')
    assert rec['replica_set']['refused'] is False
    assert rec['fixed_source_binding']['refused'] is False
    assert len(rec['gate_records']) == 2 and rec['fixed_source_kernel']['refused'] is False
    out = tmp_path / 'no_gates'
    assert cli(*roots, '--replica-set', '--fixed-source', k.root, '--output-dir', out) == 2
    rec = read_json(out / 'check_record.json')
    assert rec['fixed_source_binding']['refusals'] == ['compatibility_build']
    out = tmp_path / 'bad_gate_pin'
    assert cli(*roots, '--fixed-source', k.root, '--gate-record', f'{g2[0]}={"0" * 64}',
               '--gate-record', f'{g3[0]}={g3[1]}', '--output-dir', out) == 2
    assert read_json(out / 'check_record.json')['gate_records'][0]['refusals'] == \
        ['gate_record_pinned']
    a, b = _dup_seed(tmp_path / 'dup')
    out = tmp_path / 'dup_out'
    assert cli(a.root, b.root, '--replica-set', '--output-dir', out) == 2
    assert read_json(out / 'check_record.json')['replica_set']['refusals'] == \
        ['replica_independence']


def test_cli_compare_h5(tmp_path):
    pytest.importorskip('h5py')
    e = make(tmp_path, 'p3', h5=True)
    out = tmp_path / 'out'
    assert cli(e.root, '--compare-h5', '--output-dir', out) == 0
    art = read_json(out / 'check_record.json')['artifacts'][0]
    assert art['checks'][H5]['status'] == 'pass'


def test_python_dash_m_entry_point_exit_codes(tmp_path):
    """The real entry point `python -m msrnoise.tfm`: 0 on a clean export,
    2 on a refused one, manifest written in both cases."""
    good = make(tmp_path, 'fs')
    bad = make(tmp_path, 'p3')
    mul('r1_birth_fraction', 1e-13)(bad)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [PYPATH] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]))
    for root, code in ((good.root, 0), (bad.root, 2)):
        out = tmp_path / f'out{code}'
        res = subprocess.run([sys.executable, '-m', 'msrnoise.tfm', str(root), '--output-dir',
                              str(out)], capture_output=True, text=True, env=env,
                             cwd=str(tmp_path), timeout=120)
        assert res.returncode == code, res.stdout + res.stderr
        assert read_json(out / 'manifest.json')['refused'] is (code == 2)


# ------------------------------------------------- CLI pins (REV-be3243c-01)

def _symlink(target, link):
    os.symlink(target, link)
    return str(link)


# (spelling of the artifact on the command line, spelling of its --pin), from cwd
PIN_SPELLINGS = {
    'absolute_directory': (lambda e, cwd: os.path.relpath(e.root, cwd),
                           lambda e, cwd: str(e.root)),
    'absolute_manifest_file': (lambda e, cwd: os.path.relpath(e.root, cwd),
                               lambda e, cwd: str(e.manifest)),
    'relative_manifest_file': (lambda e, cwd: str(e.root),
                               lambda e, cwd: os.path.relpath(e.manifest, cwd)),
    'dotdot': (lambda e, cwd: str(e.root),
               lambda e, cwd: os.path.join(os.path.relpath(e.root, cwd), '..', e.root.name)),
    'trailing_slash': (lambda e, cwd: str(e.root),
                       lambda e, cwd: os.path.relpath(e.root, cwd) + os.sep),
    'symlink': (lambda e, cwd: str(e.root),
                lambda e, cwd: _symlink(e.root, cwd / 'link_to_export')),
    'artifact_as_manifest_file': (lambda e, cwd: str(e.manifest),
                                  lambda e, cwd: str(e.root)),
}


@pytest.mark.parametrize('spelling', list(PIN_SPELLINGS))
def test_cli_pin_names_the_artifact_in_any_spelling(tmp_path, monkeypatch, spelling):
    """A --pin is matched to its artifact by the real path of the artifact
    directory (a manifest file names its directory): every spelling of the
    same artifact applies the pin. A wrong sha then refuses the artifact
    (integrity, the pin recorded), the right one passes with it recorded."""
    e = make(tmp_path, 'p3')
    monkeypatch.chdir(tmp_path)
    arg_of, pin_of = PIN_SPELLINGS[spelling]
    arg, pin = arg_of(e, tmp_path), pin_of(e, tmp_path)
    assert arg != pin
    bad, good = tmp_path / 'bad', tmp_path / 'good'
    assert cli(arg, '--output-dir', bad, '--pin', f'{pin}={"0" * 64}') == 2
    art = read_json(bad / 'check_record.json')['artifacts'][0]
    assert art['refusals'] == [IN]
    assert art['checks'][IN]['values']['npz']['sha256_pin'] == '0' * 64
    sha = sha256(e.npz)
    assert cli(arg, '--output-dir', good, '--pin', f'{pin}={sha}') == 0
    art = read_json(good / 'check_record.json')['artifacts'][0]
    assert art['checks'][IN]['values']['npz']['sha256_pin'] == sha


@pytest.mark.parametrize('spelling', ['directory', 'manifest_file'])
def test_cli_pin_on_the_fixed_source_kernel(tmp_path, spelling):
    """The --fixed-source kernel is a pin target like the artifacts: a pin
    naming it (directory or fixed_source_check.json) is applied to the
    kernel and to nothing else."""
    rep = make(tmp_path, 'p2', seed=1)
    k = make(tmp_path, 'fs')
    pin = k.root if spelling == 'directory' else k.manifest
    out = tmp_path / 'bad'
    assert cli(rep.root, '--fixed-source', k.root, '--pin', f'{pin}={"0" * 64}',
               '--output-dir', out) == 2
    rec = read_json(out / 'check_record.json')
    assert rec['artifacts'][0]['refused'] is False
    assert 'sha256_pin' not in rec['artifacts'][0]['checks'][IN]['values']['npz']
    kern = rec['fixed_source_binding']             # the kernel's own record: refused at open
    assert kern['refusals'] == [IN]
    assert kern['checks'][IN]['values']['npz']['sha256_pin'] == '0' * 64
    out = tmp_path / 'good'
    sha = sha256(k.npz)
    assert cli(rep.root, '--fixed-source', k.root, '--pin', f'{pin}={sha}',
               '--output-dir', out) == 0
    rec = read_json(out / 'check_record.json')
    assert rec['fixed_source_kernel']['checks'][IN]['values']['npz']['sha256_pin'] == sha


class _PinWorld:
    def __init__(self, tmp):
        self.e = make(tmp, 'p2', seed=1)
        self.other = make(tmp, 'p2', seed=2)          # a real export not on the command line
        self.gate, self.gate_sha = write_gate_record(tmp, 'TFM-B P2', exports=(self.e,))
        self.sha = sha256(self.e.npz)


PIN_USAGE_ERRORS = {
    'pin_without_equals': lambda w: ['--pin', w.sha],
    'pin_with_empty_path': lambda w: ['--pin', f'={w.sha}'],
    'pin_with_empty_sha': lambda w: ['--pin', f'{w.e.root}='],
    'pin_short_sha': lambda w: ['--pin', f'{w.e.root}={w.sha[:40]}'],
    'pin_65_digit_sha': lambda w: ['--pin', f'{w.e.root}={w.sha}0'],
    'pin_non_hex_sha': lambda w: ['--pin', f'{w.e.root}={"g" * 64}'],
    'pin_misspelled_path': lambda w: ['--pin', f'{w.e.root}x={w.sha}'],
    'pin_names_the_run_directory': lambda w: ['--pin', f'{w.e.root.parent}={w.sha}'],
    'pin_names_another_export': lambda w: ['--pin', f'{w.other.root}={w.sha}'],
    'conflicting_pins': lambda w: ['--pin', f'{w.e.root}={w.sha}',
                                   '--pin', f'{w.e.manifest}={"0" * 64}'],
    'gate_record_without_equals': lambda w: ['--gate-record', str(w.gate)],
    'gate_record_short_sha': lambda w: ['--gate-record', f'{w.gate}={w.gate_sha[:12]}'],
}


@pytest.mark.parametrize('cid', list(PIN_USAGE_ERRORS))
def test_cli_malformed_unmatched_or_conflicting_pins_exit_2_and_write_nothing(tmp_path, capsys,
                                                                              cid):
    """A --pin / --gate-record that is not PATH=<64 hex digits>, a pin that
    names none of the artifacts (or the kernel), or two different pins of
    one artifact is a usage error: exit 2 before anything is checked or
    written (a pin that silently matched nothing opened the artifact
    unpinned)."""
    w = _PinWorld(tmp_path)
    out = tmp_path / 'out'
    assert cli(w.e.root, '--output-dir', out, *PIN_USAGE_ERRORS[cid](w)) == 2
    assert not out.exists()
    assert 'error' in capsys.readouterr().err


def test_cli_one_pin_given_in_two_spellings_is_not_a_conflict(tmp_path):
    w = _PinWorld(tmp_path)
    out = tmp_path / 'out'
    assert cli(w.e.root, '--output-dir', out, '--pin', f'{w.e.root}={w.sha}',
               '--pin', f'{w.e.manifest}={w.sha}') == 0
    art = read_json(out / 'check_record.json')['artifacts'][0]
    assert art['checks'][IN]['values']['npz']['sha256_pin'] == w.sha


# ------------------------------------- --compare-h5 without h5py (REV-be3243c-08)

_NO_H5PY_MAIN = r'''
import json, runpy, sys
sys.modules['h5py'] = None          # any import of h5py now raises ImportError
sys.argv = ['msrnoise.tfm'] + json.loads(sys.argv[1])
runpy.run_module('msrnoise.tfm', run_name='__main__')
'''


def test_cli_compare_h5_without_h5py_exits_2_and_writes_nothing(tmp_path):
    """`python -m msrnoise.tfm ... --compare-h5` without h5py (the [io]
    extra) is a usage error: exit 2 with a message naming h5py, no
    traceback, nothing written. Without --compare-h5 the same export checks
    (exit 0)."""
    e = make(tmp_path, 'tfm_a')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [PYPATH] + [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]))

    def run(*args):
        return subprocess.run([sys.executable, '-c', _NO_H5PY_MAIN, json.dumps(list(args))],
                              capture_output=True, text=True, env=env, cwd=str(tmp_path),
                              timeout=120)
    out = tmp_path / 'out'
    res = run(str(e.root), '--compare-h5', '--output-dir', str(out))
    assert res.returncode == 2, res.stdout + res.stderr
    assert 'h5py' in res.stderr and 'Traceback' not in res.stderr
    assert not out.exists()
    res = run(str(e.root), '--output-dir', str(out))
    assert res.returncode == 0, res.stdout + res.stderr
    assert read_json(out / 'manifest.json')['refused'] is False
