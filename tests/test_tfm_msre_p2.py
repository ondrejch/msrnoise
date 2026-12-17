"""TASK-20261012-04 P2: the MSRE eigenvalue TFM tool (``tools/tfm_msre.py
eigen generate|run|export|analyze``), its readers (the ``cylindrical`` mesh
descriptor of ``msrnoise.tfm.layout``, the producer ``('TFM-MSRE P2', 'ce
eigenvalue export', 1)`` of ``msrnoise.tfm.readers``, the checks
``cylindrical_mesh`` and ``msre_identities`` and the gate record
``msre_gates_v1`` of ``msrnoise.tfm.validate``) and the pilot records.

References are the test author's own:

- geometry: cylindrical bin volumes (r_{i+1}^2 - r_i^2)/2 dphi dz by an
  explicit loop on the flat index d = ir + nr*(iphi + nphi*iz) (card O3),
  the nesting map of a coarse mesh in a fine one by the bin centres (not by
  the edges), aggregation by explicit slices (no BLAS);
- a synthetic two-mesh export (meshes 'C2', 4 x 2 x 3 bins with two
  azimuthal bins, and 'C1', 3 x 1 x 2 bins, nested; one salt-free ring in
  both, like the can of def. D2): every tallied array written in the
  export orientation (dest, born) from closed-form element values, the
  coarse arrays aggregated from the fine ones, the derived arrays (birth
  fractions, born-type fractions, transfers, column status and relative
  error, decay constants) recomputed here from their definitions, the
  manifest written as a literal copy of what the exporter writes (fixed
  strings from the tool, whose equality with the readers' copies is tested);
- the OpenMC flat tally layout (first filter slowest) by an explicit index
  formula, so ``eigen export`` can run on synthetic raw tallies (the
  statepoint reader stubbed) and its arrays are compared with the model;
- the card's numbers: def. D2 (meshes), D10 (producer, gate record kind and
  phase), E3 (1e-12, and the owner's post-results reading of (d), 2026-10-15:
  births, born columns and collision-estimator production rows of bins
  without salt exactly 0, the track-length nu_fission_tl rows there
  <= 1e-12 x max|array|), E7 (budgets, T3 <= 10 h), E8 (8e9 B), the 1.5 h
  cap.

What is checked:

1. Layout and readers: CylindricalMesh volumes, hash, axes and nesting;
   descriptor refusals (non-increasing or non-finite edges, r < 0, phi
   outside [0, 2 pi], origin, inconsistent counts); the producer registry
   entry; the fixed-string copies (tool, readers, layout, this module).
2. The validator on the synthetic export: no refusal and no warning; every
   check an MG eigenvalue export runs also runs here (E2), plus the two
   MSRE checks, which no other producer's record carries; E3 (a)-(d) at
   and around their limits (each identity refused at 1e-10, (a) accepted
   at +-5e-13 beside the model's 1.7e-14; (d) per array kind; the
   track-length ratio exactly 1e-12 accepted, the next double and 1e-9
   refused; abs-max denominators); the E5 data mutants D1
   (transposed), D2 (permuted r grid), D3 (z-fastest flat order and the
   flat-index text), D4 (opt-in attribute missing or 0), D5 (another build)
   and D6 (track-length rows at 1e-9) refused, through the API and the CLI
   (exit 2); the provenance chain's build, library, opt-in, spec and run
   record checks one at a time; the fueled mask at its threshold; replica
   sets.
3. The tool: the meshes and their ids, the tally sets ('full', 'ifp'), the
   budgets and of_record, generate's refusals, the run's pins with stub
   binaries (E1: executable, library, printed commit, cross sections,
   threads; the build of record even when the spec names another build),
   the cap gate, the export on synthetic raw tallies (arrays equal the
   model, the opt-in, build and volume refusals, E4 npz == h5), the E3
   function ``identities``, the volume-record loader at the fueled
   threshold, analyze's gate logic (R3/R4 on standard errors, R4's 1 %
   limit, R6's max bound) on controlled replica values, its gate record
   accepted by ``validate.load_gate_record``, the R2 neutrality gate on
   small fake statepoints, and ``load_msre_gate_record``'s refusals.
4. Real data (skip without ``00runs/tfm_msre/2026-10-15/p2-r1``, before any
   path is built; found in this checkout, the main worktree of a linked one
   or ``MSRNOISE_MSRE_P2_RUNS``): both pilot exports open with no refusal,
   npz == h5 (E4), the replica set and the CLI exit 0 (E2), E3 re-derived
   with this module's code, the pins in the run records (E1), E7 and E8 and
   the 1.5 h cap from the records, the volume vectors against the P1 volume
   record, and the E5 mutants D1-D6 on copies of a pilot export (exit 2).
   With ``MSRNOISE_MSRE_P2_FULL=1`` (owl, about 1 min a seed): the pilot
   statepoints are exported again with the committed tool and compared with
   the exports of record array by array, and the pilot run directory is
   generated again (needs ``openmc``) with inputs equal to the records'.

Since card P3a (addendum 2026-10-18; its own tests in
``tests/test_tfm_msre_p3a.py``) these P2 tests are on the p7b2 build and the
site tnas: ``eigen run`` takes ``--site tnas`` (ldd stubbed), the pre-run
check records the build name, the neutrality and production budgets are of
record on the necluster build only, the gate summary carries
``XB1_k_vs_I5`` (the stand-in baseline record holds I5), and R2 reads both
runs on one host with equal runtime libraries.

What needs what: the default tests need numpy only (the tool imports
without openmc and h5py); the h5 round trips need ``h5py``; generate's
tally file needs ``openmc`` (else ``build_eigen_tallies`` is stubbed).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import layout, readers
from msrnoise.tfm import validate as V

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'tfm_msre.py'
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
HAVE_H5PY = importlib.util.find_spec('h5py') is not None
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
FULL = os.environ.get('MSRNOISE_MSRE_P2_FULL') == '1'
RUNS_ENV = 'MSRNOISE_MSRE_P2_RUNS'

needs_h5py = pytest.mark.skipif(not HAVE_H5PY, reason='h5py is not importable (CI venv)')
needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable (CI venv)')
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P2_FULL=1: re-export the pilot '
                          'statepoints and regenerate the pilot run directory')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')


def _load_tool():
    spec = importlib.util.spec_from_file_location('_tfm_msre_p2_under_test', TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TM = _load_tool()


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The code under test runs git (tool records, code snapshots): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj) -> str:
    Path(path).write_text(json.dumps(obj, indent=1))
    return sha256(path)


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ card values

# card O3 / def. D2: the OpenMC CylindricalMesh flat index, r fastest
CYL_FLAT = ('d = ir + nr*(iphi + nphi*iz), 0-based (OpenMC CylindricalMesh bin order, '
            'r fastest; one azimuthal bin: d = ir + nr*iz)')
PRODUCER = ('TFM-MSRE P2', 'ce eigenvalue export', 1)          # def. D10
GATES_KIND, GATES_PHASE = 'msre_gates_v1', 'TFM-MSRE P3'         # def. D10
E3_RTOL = 1e-12                    # E3 (a)-(c)
E3_TL_RTOL = 1e-12                 # E3 (d), owner 2026-10-15: track-length rows
FUELED_TAU = 1e-9                  # def. D2 as amended (2026-10-14)
# def. D1 and the execution record of 2026-10-15 (prefixes; full values are
# the readers', checked against these and against the build record on disk)
CARD_BUILD_PREFIX = {'executable_sha256': 'fedd2d93', 'libopenmc_sha256': '5bf20918',
                     'commit_hash_printed': '407ddfefce'}
CARD_XS_PREFIX, CARD_BUILD_RECORD_PREFIX = '2789cb61', '8356a9ce'
E7_BUDGET = {'particles': 100000, 'batches': 30, 'inactive': 10}  # card E7
E7_SEEDS = (901, 902)
E7_T3_LIMIT_S = 10 * 3600.0
E8_RSS_LIMIT = 8e9
P2_CAP_S = 1.5 * 3600.0
# def. D2 (C2's doubles; C1 takes C2's at every shared position)
C2_R = [0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.485, 71.12, 73.66]
C2_Z = ([-25.0, -18.75, -12.5, -6.25, 0.0] + [170.027 * j / 20 for j in range(1, 20)]
        + [170.027, 176.27025, 182.5135, 188.75675, 195.0])
C1_R = [0.0, 14.0, 28.0, 42.0, 56.0, 70.485, 71.12, 73.66]
C1_Z = [-25.0, -12.5, 0.0] + [170.027 * j / 20 for j in range(2, 20, 2)] + [170.027, 182.5135,
                                                                          195.0]
BUILD = dict(readers.TFM_MSRE_BUILD)           # full values (checked against the card prefixes)
XS = readers.TFM_MSRE_XS_SHA256
BUILD_RECORD_SHA = readers.TFM_MSRE_BUILD_RECORD_SHA256
TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------ own geometry

class Cyl:
    """A cylindrical mesh of this module: edges, flat index (r fastest),
    volumes by an explicit loop, bin centres."""

    def __init__(self, key, r, phi, z, origin=(0.0, 0.0, 0.0), mid=1):
        self.key = key
        self.r, self.phi, self.z = ([float(x) for x in e] for e in (r, phi, z))
        self.origin = [float(x) for x in origin]
        self.nr, self.nphi, self.nz = len(self.r) - 1, len(self.phi) - 1, len(self.z) - 1
        self.n = self.nr * self.nphi * self.nz
        self.mid = mid

    def flat(self, ir, ip, iz):
        return ir + self.nr * (ip + self.nphi * iz)

    def indices(self):
        """(ir, iphi, iz) of every flat bin d, by inverting the formula."""
        out = np.empty((self.n, 3), dtype=int)
        for iz in range(self.nz):
            for ip in range(self.nphi):
                for ir in range(self.nr):
                    out[self.flat(ir, ip, iz)] = (ir, ip, iz)
        return out

    def volumes(self) -> np.ndarray:
        v = np.empty(self.n)
        for d, (ir, ip, iz) in enumerate(self.indices()):
            v[d] = (0.5 * (self.r[ir + 1] ** 2 - self.r[ir] ** 2)
                    * (self.phi[ip + 1] - self.phi[ip]) * (self.z[iz + 1] - self.z[iz]))
        return v

    def centres(self) -> np.ndarray:
        out = np.empty((self.n, 3))
        for d, (ir, ip, iz) in enumerate(self.indices()):
            out[d] = (0.5 * (self.r[ir] + self.r[ir + 1]), 0.5 * (self.phi[ip] + self.phi[ip + 1]),
                      0.5 * (self.z[iz] + self.z[iz + 1]))
        return out

    def locate(self, c) -> int:
        """Flat bin holding the point c = (r, phi, z) (linear scan of the edges)."""
        idx = []
        for x, e in zip(c, (self.r, self.phi, self.z)):
            hit = [i for i in range(len(e) - 1) if e[i] <= x < e[i + 1]]
            assert len(hit) == 1, (x, e)
            idx.append(hit[0])
        return self.flat(*idx)

    def descriptor(self) -> dict:
        """The run/export mesh descriptor the tool writes (eigen_mesh_specs)."""
        return {'key': self.key, 'id': self.mid, 'type': 'cylindrical', 'role': 'synthetic',
                'origin': list(self.origin), 'r_edges': list(self.r),
                'phi_edges': list(self.phi), 'z_edges': list(self.z), 'nr': self.nr,
                'nphi': self.nphi, 'nz': self.nz, 'n_bins': self.n, 'flat_index': CYL_FLAT,
                'prefix': f'{self.key}_',
                'filter_ids': {'MeshBorn': 10 * self.mid + 1, 'Mesh': 10 * self.mid + 2},
                'tally_id_base': 100 * self.mid}


def own_nesting(fine: Cyl, coarse: Cyl) -> np.ndarray:
    """Coarse bin of each fine bin, by the fine bin's centre."""
    return np.array([coarse.locate(c) for c in fine.centres()], dtype=np.int64)


def aggregate(arr, axes, nm, n_coarse) -> np.ndarray:
    """Sum the axes ``axes`` of arr over the coarse bins (explicit slices)."""
    out = np.asarray(arr, dtype=float)
    for ax in axes:
        parts = [np.take(out, np.flatnonzero(nm == c), axis=ax).sum(axis=ax)
                 for c in range(n_coarse)]
        out = np.stack(parts, axis=ax)
    return out


# synthetic meshes: C2 (fine, two azimuthal bins) and C1 (coarse) nested;
# ring 2 of C2 = ring 1 of C1 is salt-free (the can of def. D2)
def mesh_pair():
    fine = Cyl('C2', [0.0, 1.0, 2.0, 2.5, 3.0], [0.0, math.pi, TWO_PI], [-1.0, 0.0, 1.0, 2.0],
               mid=1)
    coarse = Cyl('C1', [0.0, 2.0, 2.5, 3.0], [0.0, TWO_PI], [-1.0, 1.0, 2.0], mid=2)
    return fine, coarse


CAN_RING = {'C2': 2, 'C1': 1}

# ------------------------------------------------------------------ the model

N_FAM = 6
FAM_BETA = np.array([2.1e-4, 1.4e-3, 1.3e-3, 2.6e-3, 7.6e-4, 2.8e-4])
FAM_LAMBDA = np.array([0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87])
K_MODEL, T1, TA, ABS_TOTAL, DELTA = 0.99, 3.0e-4, 2.5e-4, 0.98, 1e-3
TL_OUTSIDE = 1.3e-15               # track-length rows of salt-free bins (the pilot: 1.29e-15)
GLOBAL_REL = 1.7e-14               # collision global vs the mesh sum (the pilot: 1.7e-14)
KEFF = (0.99112, 8.1e-4)
STD_FRAC = 0.01
STEMS = {   # exported per-mesh tally stems and axes (orientation of the card / TFM-C)
    'nu_fission_mom': ('m', 'd', 'b'), 'prompt_nu_fission_mom': ('m', 'd', 'b'),
    'delayed_nu_fission_mom': ('m', 'd', 'b', 'f'), 'nu_fission_tl': ('d', 'b'),
    'absorption': ('d', 'b'), 'inverse_velocity': ('d',),
    'bt_nu_fission': ('t', 'd', 'b'), 'bt_prompt_nu_fission': ('t', 'd', 'b'),
    'bt_delayed_nu_fission': ('t', 'd', 'b', 'f'), 'bt_absorption_mom': ('t', 'm', 'd', 'b')}
PRODUCTION_STEMS = ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
                    'nu_fission_tl', 'bt_nu_fission', 'bt_prompt_nu_fission',
                    'bt_delayed_nu_fission')
BORN_STEMS = tuple(s for s, ax in STEMS.items() if 'b' in ax)


def code(n, t=0, m=0, salt=0.0):
    """Unique index code in (0, 1] per (t, m, d, b) element of an (n, n) block."""
    d, b = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    return (1 + b + n * (d + n * (t + 10 * m)) + salt) / float(n * n * 10 * 4)


def fine_tallies(F: Cyl, seed: int = 901) -> dict:
    """Tallied means of mesh C2 in the export orientation (no prefix)."""
    n = F.n
    ir, ip, iz = F.indices().T
    fueled = ir != CAN_RING[F.key]
    u = np.where(fueled, 1.0 + 0.3 * ir + 0.2 * iz + 0.1 * ip, 0.0)
    sh = u / u.sum()
    salt = 0.37 * (seed - 900)              # replicas differ in the last element digits
    W = np.concatenate([[1.0 - FAM_BETA.sum()], FAM_BETA])
    BF = FAM_BETA * (1.0 + 0.01 * np.arange(1, N_FAM + 1))
    nu = np.stack([K_MODEL * W[t] * np.outer(sh, sh) * (1 + DELTA * code(n, t, 0, salt))
                   for t in range(N_FAM + 1)])                                  # (t, d, b)
    de = nu[..., None] * BF                                                     # (t, d, b, f)
    pr = nu - de.sum(axis=3)
    m0, pr0, de0 = nu.sum(axis=0), pr.sum(axis=0), de.sum(axis=0)
    c1, c2 = (1 + DELTA * code(n, 8, 1, salt)), (1 + DELTA * code(n, 8, 2, salt))
    mom = np.stack([m0, m0 * T1 * c1, m0 * 2 * T1 ** 2 * c2])
    pmom = np.stack([pr0, pr0 * T1 * c1, pr0 * 2 * T1 ** 2 * c2])
    dmom = np.stack([de0, de0 * 1.3 * T1 * c1[..., None], de0 * 3 * T1 ** 2 * c2[..., None]])
    tl = m0 * (1 + DELTA * code(n, 7, 0, salt))
    top = float(tl.max())
    out_rows = np.flatnonzero(~fueled)
    for k, d in enumerate(out_rows):     # roundoff-sized track-length rows outside the salt
        tl[d] = np.where(fueled, TL_OUTSIDE * top * (0.5 + 0.5 * sh / sh.max())
                         * (1.0 - 0.01 * k), 0.0)
    a = 1.0 + np.arange(n) % 3                       # every bin absorbs (the can included)
    ab = ABS_TOTAL * np.outer(a / a.sum(), sh) * (1 + DELTA * code(n, 9, 0, salt))
    bt_ab = np.stack([np.stack([W[t] * ab * TA ** m * (1 + DELTA * code(n, t, m + 1, salt))
                                for m in range(3)]) for t in range(N_FAM + 1)])  # (t, m, d, b)
    inv = 1.0e-5 * (1.0 + np.arange(n) / n + 0.01 * (seed - 900))
    return {'nu_fission_mom': mom, 'prompt_nu_fission_mom': pmom,
            'delayed_nu_fission_mom': dmom, 'nu_fission_tl': tl, 'absorption': ab,
            'inverse_velocity': inv, 'bt_nu_fission': nu, 'bt_prompt_nu_fission': pr,
            'bt_delayed_nu_fission': de, 'bt_absorption_mom': bt_ab}


def coarse_tallies(fine: dict, F: Cyl, Cc: Cyl) -> dict:
    nm = own_nesting(F, Cc)
    return {s: aggregate(v, [i for i, x in enumerate(STEMS[s]) if x in 'db'], nm, Cc.n)
            for s, v in fine.items()}


def salt_volumes(M: Cyl) -> np.ndarray:
    ir, ip, iz = M.indices().T
    frac = np.where(ir != CAN_RING[M.key], 0.5 + 0.02 * ir + 0.01 * iz + 0.005 * ip, 0.0)
    return frac * M.volumes()


def born_type_derived(nu, de, nu_std):
    """bt_birth_fraction s[i, d] (i = 0: nu - sum_f delayed, clipped at 0;
    i >= 1: delayed family i), G^(t) = M^(t)/s^(t)[born], column status and
    relative error (card orientation 12.7; tools/tfm_c born_derived)."""
    de_f = de.sum(axis=3)
    rows = np.vstack([np.clip(nu - de_f, 0.0, None).sum(axis=(0, 2))[None, :],
                      de.sum(axis=(0, 2)).T])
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


def mesh_arrays(M: Cyl, t: dict, salt=None) -> dict:
    """Producer keys of one mesh: tallies (mean, std) and derived/meta arrays."""
    p = f'{M.key}_'
    out = {}
    for stem, v in t.items():
        out[f'{p}{stem}_mean'], out[f'{p}{stem}_std'] = v, std_of(v)
    m0 = t['nu_fission_mom'][0]
    out[f'{p}birth_fraction'] = m0.sum(axis=1) / m0.sum()
    s, g, st, rel = born_type_derived(t['bt_nu_fission'], t['bt_delayed_nu_fission'],
                                      out[f'{p}bt_nu_fission_std'])
    out.update({f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g,
                f'{p}bt_column_status': st, f'{p}bt_column_rel_error': rel})
    vol = M.volumes()
    salt = salt_volumes(M) if salt is None else salt
    out[f'{p}mesh_dims'] = np.array([M.nr, M.nphi, M.nz], dtype=np.int64)
    out[f'{p}mesh_origin'] = np.array(M.origin, dtype=float)
    out[f'{p}bin_volume_cm3'] = vol
    out[f'{p}salt_volume_cm3'] = salt
    out[f'{p}fueled_bins'] = (salt > FUELED_TAU * vol).astype(np.int8)
    return out


def global_arrays(fine: dict, seed: int = 901) -> dict:
    dsum = fine['delayed_nu_fission_mom'][0].sum(axis=(0, 1))
    dg = dsum * 0.9997
    rate = dg * FAM_LAMBDA
    glob = float(fine['bt_nu_fission'].sum()) * (1.0 + GLOBAL_REL)
    beta = 0.00655 * (1 + 1e-3 * (seed - 900))
    den = 0.97
    fam = beta * den * FAM_BETA / FAM_BETA.sum()
    out = {'delayed_nu_fission_global_mean': dg, 'delayed_nu_fission_global_std': std_of(dg),
           'decay_rate_mean': rate, 'decay_rate_std': std_of(rate),
           'decay_constant_per_s': rate / dg,
           'nu_fission_global_mean': np.float64(glob), 'nu_fission_global_std': np.float64(
               glob * 1e-3),
           'ifp_time_num_mean': np.float64(3.2e-4 * den * KEFF[0]),
           'ifp_time_num_std': np.float64(1e-7),
           'ifp_beta_num_mean': np.float64(beta * den), 'ifp_beta_num_std': np.float64(1e-6),
           'ifp_denom_mean': np.float64(den), 'ifp_denom_std': np.float64(1e-3),
           'ifp_beta_num_by_family_mean': fam, 'ifp_beta_num_by_family_std': std_of(fam),
           'k_combined_mean': np.float64(KEFF[0]), 'k_combined_std': np.float64(KEFF[1])}
    return out


def model(seed=901):
    """(meshes, tallies per mesh, all producer-key arrays) of one replica."""
    F, Cc = mesh_pair()
    tf = fine_tallies(F, seed)
    tc = coarse_tallies(tf, F, Cc)
    sf = salt_volumes(F)
    sc = aggregate(sf, [0], own_nesting(F, Cc), Cc.n)
    arrays = {**mesh_arrays(F, tf, sf), **mesh_arrays(Cc, tc, sc), **global_arrays(tf, seed)}
    return {'C2': F, 'C1': Cc}, {'C2': tf, 'C1': tc}, arrays


# ------------------------------------------------------------------ the export writer

DECK_SHA = 'd' * 64
INPUTS = {n: hashlib.sha256(n.encode()).hexdigest() for n in
          ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml')}
BUDGET = {'n_particles': 100000, 'n_batches': 30, 'n_inactive': 10, 'n_realizations': 20}


def binary_record(build=None) -> dict:
    b = dict(BUILD, **(build or {}))
    return {'sha256': b['executable_sha256'], 'libopenmc': {'sha256': b['libopenmc_sha256']},
            'commit_hash_printed': b['commit_hash_printed'],
            'path': '/opt/fake/openmc-p7b/bin/openmc', 'version': [0, 16, 1]}


def born_type_checks(arrays: dict, keys) -> dict:
    out = {}
    for k in keys:
        p = f'{k}_'
        chk = {}
        for name, bt, ref in (('nu', 'bt_nu_fission', 'nu_fission_mom'),
                              ('prompt', 'bt_prompt_nu_fission', 'prompt_nu_fission_mom'),
                              ('delayed', 'bt_delayed_nu_fission', 'delayed_nu_fission_mom')):
            got = arrays[f'{p}{bt}_mean'].sum(axis=0)
            want = arrays[f'{p}{ref}_mean'][0]
            chk[f'sum_over_born_type_vs_P2_{name}_max_rel'] = float(
                np.max(np.abs(got - want)) / np.max(np.abs(want)))
        out[k] = {'checks': chk}
    return out


class Export:
    """A written synthetic TFM-MSRE P2 export: export directory, run
    directory (run_info, spec, run record), manifest, npz (and h5)."""

    def __init__(self, root: Path, run_dir: Path, arrays: dict, meshes: dict):
        self.root, self.run_dir, self.arrays, self.meshes = root, run_dir, arrays, meshes
        self.manifest = root / 'manifest.json'
        self.npz = root / 'tfm_msre_matrices.npz'
        self.h5 = root / 'tfm_msre_matrices.h5'

    def m(self) -> dict:
        return json.loads(self.manifest.read_text())

    def edit(self, fn) -> None:
        m = self.m()
        fn(m)
        write_json(self.manifest, m)

    def rewrite(self, fn, h5=False) -> None:
        """Mutate the npz arrays and record the new sha256 (content checks then
        fire). Never writes through a link: a record of record stays intact."""
        for p in (self.npz, self.h5):
            assert not p.is_symlink() and (not p.exists() or p.stat().st_nlink == 1), p
        a = load_npz(self.npz)
        fn(a)
        np.savez(self.npz, **a)
        self.arrays = a
        shas = {self.npz.name: sha256(self.npz)}
        if h5 or self.h5.is_file():
            write_h5(self.h5, a)
            shas[self.h5.name] = sha256(self.h5)
        self.edit(lambda m: m['artifacts_sha256'].update(shas))

    def edit_run_file(self, name: str, fn, link: str | None) -> None:
        """Edit a run-directory JSON file and record its new sha256 under
        manifest[link] (None: leave the manifest's sha256, a mismatch)."""
        p = self.run_dir / name
        d = json.loads(p.read_text())
        fn(d)
        sha = write_json(p, d)
        if link:
            self.edit(lambda m: m[link].update(sha256=sha))

    def open(self, **kw):
        return tfm.open_artifact(self.root, **kw)

    def record(self, **kw):
        return tfm.open_artifact(self.root, strict=False, **kw).checks


def write_h5(path: Path, arrays: dict) -> None:
    import h5py
    with h5py.File(path, 'w') as f:
        for k, v in arrays.items():
            f.create_dataset(k, data=v)


def make_export(tmp, *, seed=901, name=None, arrays=None, h5=False, build=None,
                run_info_build=None, spec_build=None) -> Export:
    """Write a synthetic TFM-MSRE P2 export (and its run directory) under tmp."""
    meshes, _, model_arrays = model(seed)
    arrays = model_arrays if arrays is None else arrays
    base = Path(tmp) / (name or f'msre_seed{seed}')
    run, exp = base / 'run', base / 'export'
    run.mkdir(parents=True)
    exp.mkdir(parents=True)
    np.savez(exp / 'tfm_msre_matrices.npz', **arrays)
    shas = {'tfm_msre_matrices.npz': sha256(exp / 'tfm_msre_matrices.npz')}
    if h5:
        write_h5(exp / 'tfm_msre_matrices.h5', arrays)
        shas['tfm_msre_matrices.h5'] = sha256(exp / 'tfm_msre_matrices.h5')
    sp = hashlib.sha256(f'msre-statepoint-seed{seed}-{name}'.encode()).hexdigest()
    desc = {k: M.descriptor() for k, M in meshes.items()}
    ri_sha = write_json(run / 'run_info.json', {
        'tool': 'tfm_b run', 'returncode': 0, 'statepoints_sha256': {'statepoint.30.h5': sp},
        'openmc_binary': binary_record(run_info_build or build), 'cross_sections': {
            'sha256': XS}, 'inputs_sha256': dict(INPUTS), 'run_dir': str(run)})
    spec_sha = write_json(run / 'msre_eigen_spec.json', {
        'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'tally_set': 'full',
        'deck_sha256': DECK_SHA, 'meshes': desc,
        'expected_build': dict(BUILD, **(spec_build or build or {}))})
    rr_sha = write_json(run / 'msre_eigen_run.json', {
        'kind': 'msre eigen run record', 'phase': 'TFM-MSRE P2',
        'prerun_check': {'pass': True, 'build_of_record': {'equal': True}},
        'preflight': {'pass': True}, 'error': None})
    tallied = [k for k in arrays if k.endswith(('_mean', '_std')) and not k.startswith('k_comb')]
    man = {
        'artifact_schema_version': 1, 'phase': 'TFM-MSRE P2', 'task': 'TASK-20261012-04',
        'kind': 'ce eigenvalue export', 'artifacts_sha256': shas,
        'statepoint_sha256': sp, 'statepoint_metadata': dict(BUDGET, seed=seed,
                                                             k_combined=list(KEFF)),
        'budget': dict(BUDGET, seed=seed), 'budget_name': 'pilot', 'of_record': True,
        'run_info': {'path': str(run / 'run_info.json'), 'sha256': ri_sha},
        'run_record': {'path': str(run / 'msre_eigen_run.json'), 'sha256': rr_sha},
        'spec': {'path': str(run / 'msre_eigen_spec.json'), 'sha256': spec_sha},
        'run_inputs_sha256': dict(INPUTS), 'openmc_run_binary': binary_record(build),
        'cross_sections': {'sha256': XS}, 'energy_mode': 'continuous-energy',
        'build_record': {'path': str(base / 'no_such_build_record.json'),
                         'sha256': BUILD_RECORD_SHA},
        'secondary_birth_inheritance': True,
        'statepoint_opt_in_attribute': {'dtype': 'int8', 'on': True, 'value': 1},
        'deck_sha256': DECK_SHA, 'delayed_families': N_FAM, 'meshes': desc,
        'mesh_bin_order': CYL_FLAT, 'normalization_basis': TM.B.NORMALIZATION,
        'orientation': TM.EXPORT_ORIENTATION, 'units': TM.EXPORT_UNITS, 'ifp': TM.EXPORT_IFP,
        'volume_record': {'path': 'synthetic', 'sha256': 'v' * 64, 'fueled_tau': FUELED_TAU},
        'born_type': born_type_checks(arrays, meshes),
        'statepoint_mapping_check': {'max_abs_diff': {k: 0.0 for k in tallied},
                                     'method': 'synthetic'},
        'statepoint_reader_cross_check': {'max_abs_diff': {'C2_nu_mom': 0.0, 'C1_nu_mom': 0.0}},
        'round_trip': {'npz_max_abs_diff': 0.0, 'h5_max_abs_diff': 0.0, 'scope': 'synthetic'}}
    write_json(exp / 'manifest.json', man)
    return Export(exp, run, arrays, meshes)


# ------------------------------------------------------- the tool's export on raw tallies

# OpenMC filter -> axis letter, and per tally suffix the score -> exported stem
# (the export orientation of the card / TFM-C ORIENTATION, written out here)
FILTER_AXIS = {'MeshBorn': 'b', 'Mesh': 'd', 'DelayedGroup': 'f', 'DelayedGroupBorn': 't',
               'LifetimeMoment': 'm'}
SCORE_STEM = {
    'nu_mom': {'nu-fission': 'nu_fission_mom', 'prompt-nu-fission': 'prompt_nu_fission_mom'},
    'del_mom': {'delayed-nu-fission': 'delayed_nu_fission_mom'},
    'nu_tl': {'nu-fission': 'nu_fission_tl'}, 'abs': {'absorption': 'absorption'},
    'inv': {'inverse-velocity': 'inverse_velocity'},
    'bt_nu': {'nu-fission': 'bt_nu_fission', 'prompt-nu-fission': 'bt_prompt_nu_fission'},
    'bt_del': {'delayed-nu-fission': 'bt_delayed_nu_fission'},
    'bt_abs': {'absorption': 'bt_absorption_mom'},
    'decay': {'delayed-nu-fission': 'delayed_nu_fission_global', 'decay-rate': 'decay_rate'},
    'ifp': {'ifp-time-numerator': 'ifp_time_num', 'ifp-beta-numerator': 'ifp_beta_num',
            'ifp-denominator': 'ifp_denom'},
    'ifp_dg': {'ifp-beta-numerator': 'ifp_beta_num_by_family'},
    'nu_glob': {'nu-fission': 'nu_fission_global'}}
GLOBAL_AXES = {'delayed_nu_fission_global': ('f',), 'decay_rate': ('f',),
               'ifp_beta_num_by_family': ('f',), 'ifp_time_num': (), 'ifp_beta_num': (),
               'ifp_denom': (), 'nu_fission_global': ()}


def openmc_flat(truth, truth_axes, filters, sizes) -> np.ndarray:
    """The OpenMC flat filter-bin vector of an array: index ((i1 n2 + i2) n3
    + i3) ... over the filters in tally order (first slowest)."""
    names = [FILTER_AXIS[f['type']] for f in filters]
    n = [sizes[a] for a in names]
    total = int(np.prod(n)) if n else 1
    if not n:
        return np.asarray(truth, dtype=float).reshape(1).copy()
    grid = np.indices(n).reshape(len(n), -1)
    idx = np.zeros(total, dtype=np.int64)
    for k in range(len(n)):
        idx = idx * n[k] + grid[k]
    flat = np.full(total, np.nan)
    flat[idx] = np.asarray(truth)[tuple(grid[names.index(a)] for a in truth_axes)]
    assert np.isfinite(flat).all()
    return flat


def raw_tallies(arrays: dict, tallies: dict, desc: dict) -> dict:
    """raw[tally][score] = {'mean', 'std'} flat vectors, as read_statepoint_cyl returns."""
    raw = {}
    for name, t in tallies.items():
        sizes = {'t': N_FAM + 1, 'f': N_FAM, 'm': 3}
        if t['mesh'] is not None:
            sizes['d'] = sizes['b'] = desc[t['mesh']]['n_bins']
        raw[name] = {}
        for score, stem in SCORE_STEM[t['suffix']].items():
            p = f'{t["mesh"]}_' if t['mesh'] is not None else ''
            axes = STEMS[stem] if t['mesh'] is not None else GLOBAL_AXES[stem]
            raw[name][score] = {s: openmc_flat(arrays[f'{p}{stem}_{s}'], axes, t['filters'],
                                               sizes) for s in ('mean', 'std')}
    return raw


def write_volume_record(d: Path, meshes: dict, arrays: dict, monkeypatch, salt=None) -> Path:
    """A P1-style volume record (volume_record.json + volumes.npz) of the
    synthetic meshes, made the record of record (the tool's pins patched)."""
    d.mkdir(parents=True)
    z = {}
    for k, M in meshes.items():
        z[f'{k}_r_edges'] = np.array(M.r)
        z[f'{k}_phi_edges'] = np.array(M.phi)
        z[f'{k}_z_edges'] = np.array(M.z)
        vb = arrays[f'{k}_bin_volume_cm3']
        v11 = arrays[f'{k}_salt_volume_cm3'] if salt is None else salt[k]
        z[f'{k}_bin_volume'] = vb
        z[f'{k}_V11'] = v11
        z[f'{k}_fueled'] = v11 > FUELED_TAU * vb
    np.savez(d / TM.VOLUME_NPZ, **z)
    write_json(d / TM.VOLUME_JSON, {'kind': 'msre volume record', 'phase': 'TFM-MSRE P1',
                                    'pass': True})
    monkeypatch.setattr(TM, 'VOLUME_PINS', {TM.VOLUME_JSON: sha256(d / TM.VOLUME_JSON),
                                            TM.VOLUME_NPZ: sha256(d / TM.VOLUME_NPZ)})
    return d


def write_fake_statepoint(path: Path, opt_in=1, seed=901) -> None:
    """A stand-in statepoint: an h5 file with the opt-in root attribute (h5py),
    or plain bytes (the attribute reader is then stubbed); distinct per seed."""
    if HAVE_H5PY:
        import h5py
        with h5py.File(path, 'w') as f:
            f.attrs['seed'] = np.int64(seed)
            if opt_in is not None:
                f.attrs['secondary_birth_inheritance'] = np.int8(opt_in)
    else:
        path.write_bytes(f'fake statepoint {opt_in} {seed}'.encode())


_TOOL_RUNS: dict = {}


def _stub_read_statepoint(sp_path, spec):
    """read_statepoint_cyl's stand-in: the raw tallies of the ToolRun that
    owns this statepoint."""
    r = _TOOL_RUNS[str(Path(sp_path).resolve())]
    return (copy.deepcopy(r.meta), copy.deepcopy(r.raw), dict(r.reader), {'n_sites': 100})


class ToolRun:
    """A synthetic eigen run directory for ``eigen export``: inputs, a
    stand-in statepoint, run_info / spec / run record, a volume record, and
    the raw tallies the stubbed statepoint reader returns."""

    def __init__(self, tmp: Path, monkeypatch, seed=901, opt_in=1, binary=None, xs=XS,
                 volume_salt=None, arrays=None, name=None):
        self.meshes, _, model_arrays = model(seed)
        self.arrays = model_arrays if arrays is None else arrays
        self.seed = seed
        base = Path(tmp) / (name or f'tool_seed{seed}')
        self.run = base / 'run'
        self.run.mkdir(parents=True)
        self.out = base / 'export'
        self.vol = write_volume_record(base / 'volumes', self.meshes, self.arrays, monkeypatch,
                                       volume_salt)
        for n in TM.P.RUN_INPUTS:
            (self.run / n).write_text(f'<{n.split(".")[0]} synthetic="{seed}"/>\n')
        inputs = {n: sha256(self.run / n) for n in TM.P.RUN_INPUTS}
        sp = self.run / 'statepoint.30.h5'
        write_fake_statepoint(sp, opt_in, seed)
        if not HAVE_H5PY:
            att = None if opt_in is None else {'value': int(opt_in), 'dtype': 'int8',
                                               'on': int(opt_in) > 0}
            monkeypatch.setattr(TM.C, 'statepoint_opt_in', lambda p: att)
            orig = TM.B._save_arrays
            monkeypatch.setattr(TM.B, '_save_arrays', lambda out, a, h5, **kw: orig(
                out, a, False, **kw))
        self.desc = {k: M.descriptor() for k, M in self.meshes.items()}
        tallies = TM.eigen_tallies(self.desc, 'full')
        vol = {'path': str(self.vol / TM.VOLUME_JSON), 'sha256': sha256(self.vol / TM.VOLUME_JSON),
               'npz': {'path': str(self.vol / TM.VOLUME_NPZ),
                       'sha256': sha256(self.vol / TM.VOLUME_NPZ)}, 'fueled_tau': FUELED_TAU}
        self.spec = {
            'kind': 'msre eigen run spec', 'task': 'TASK-20261012-04', 'phase': 'TFM-MSRE P2',
            'artifact_schema_version': 1, 'tally_set': 'full', 'delayed_families': N_FAM,
            'meshes': self.desc, 'tallies': tallies, 'mesh_bin_order': CYL_FLAT,
            'score_semantics': TM.C.SCORE_SEMANTICS,
            'settings': {'run_mode': 'eigenvalue', 'energy_mode': 'continuous-energy',
                         'particles': BUDGET['n_particles'], 'batches': BUDGET['n_batches'],
                         'inactive': BUDGET['n_inactive'], 'seed': seed,
                         'ifp_n_generation': 10},
            'deck_dir': str(base / 'deck'), 'deck_sha256': DECK_SHA,
            'deck_sha256_definition': 'synthetic',
            'deck': {'path': str(base / 'deck'), 'sha256_equal_pins': True,
                     'files': {n: {'sha256': hashlib.sha256(n.encode()).hexdigest()}
                               for n in TM.DECK_FILES}},
            'expected_build': dict(BUILD),
            'build_record': {'path': str(base / 'no_such_build_record.json'),
                             'sha256': BUILD_RECORD_SHA},
            'volume_record': vol, 'budget_name': 'pilot', 'of_record': True,
            'budget': {'particles': BUDGET['n_particles'], 'batches': BUDGET['n_batches'],
                       'inactive': BUDGET['n_inactive']},
            'inputs_sha256': inputs,
            'tally_memory': TM.C.tally_layout({'meshes': self.desc, 'tallies': tallies})}
        write_json(self.run / TM.EIGEN_SPEC_JSON, self.spec)
        write_json(self.run / 'run_info.json', {
            'tool': 'tfm_b run', 'returncode': 0, 'inputs_sha256': inputs,
            'statepoints_sha256': {sp.name: sha256(sp)},
            'openmc_binary': binary_record(binary), 'cross_sections': {'sha256': xs,
                                                                       'path': '/x.xml'},
            'OMP_NUM_THREADS': '12', 'wall_time_s': 650.0})
        write_json(self.run / TM.EIGEN_RUN_JSON, {
            'kind': 'msre eigen run record', 'phase': 'TFM-MSRE P2', 'budget_name': 'pilot',
            'prerun_check': {'pass': True, 'build_of_record': {'equal': True}},
            'preflight': {'pass': True}, 'error': None, 'host': {'hostname': 'synthetic'},
            'peak_rss_children_bytes': 1.2e9,
            'log': {'rates_particles_per_s': {'active': 3500.0, 'inactive': 12000.0}}})
        self.raw = raw_tallies(self.arrays, tallies, self.desc)
        meta = {'seed': seed, 'n_particles': BUDGET['n_particles'],
                'n_batches': BUDGET['n_batches'], 'n_inactive': BUDGET['n_inactive'],
                'n_realizations': BUDGET['n_realizations'], 'generations_per_batch': 1,
                'run_mode': 'eigenvalue', 'k_combined': list(KEFF),
                'openmc_version': [0, 16, 1], 'energy_mode': 'continuous-energy',
                'runtime_s': {'active batches': 560.0, 'inactive batches': 82.0}}
        self.meta = meta
        self.reader = {n: 0.0 for n in tallies}
        _TOOL_RUNS[str(sp.resolve())] = self
        monkeypatch.setattr(TM, 'read_statepoint_cyl', _stub_read_statepoint)

    def export(self, capsys=None) -> int:
        return TM.main(['eigen', 'export', '--run-dir', str(self.run), '--out-dir',
                        str(self.out), '--volumes', str(self.vol)])


# ================================================================ tests: the export

TALLY_KEYS_EXACT = tuple(f'{k}_{s}_{st}' for k in ('C2', 'C1') for s in STEMS
                         for st in ('mean', 'std'))


def test_tool_export_on_raw_tallies_equals_the_model(tmp_path, monkeypatch, capsys):
    """``eigen export`` on raw tallies in the OpenMC flat layout (statepoint
    reader stubbed): every tallied array equals the model in the export
    orientation (dest, born) bitwise, every derived array its own
    recomputation (abs-max relative <= 1e-14), the volume vectors the P1
    record, and the manifest names the producer, the cylindrical meshes,
    the build record, the opt-in and its attribute (MT10, MT9)."""
    run = ToolRun(tmp_path, monkeypatch)
    assert run.export() == 0, capsys.readouterr().err
    got = load_npz(run.out / 'tfm_msre_matrices.npz')
    want = run.arrays
    assert set(got) == set(want)
    for k in TALLY_KEYS_EXACT:
        assert got[k].shape == want[k].shape and np.array_equal(got[k], want[k]), k
    for k in want:
        if k in TALLY_KEYS_EXACT:
            continue
        g, w = np.asarray(got[k]), np.asarray(want[k])
        assert g.shape == w.shape, k
        if w.dtype.kind in 'iu' or g.dtype.kind in 'iu':
            assert np.array_equal(g, w) and g.dtype == w.dtype, k
        else:
            den = float(np.max(np.abs(w))) or 1.0
            assert float(np.max(np.abs(g - w))) / den <= 1e-14, k
    m = json.loads((run.out / 'manifest.json').read_text())
    assert (m['phase'], m['kind'], m['artifact_schema_version']) == PRODUCER
    assert m['mesh_bin_order'] == CYL_FLAT
    for k, M in run.meshes.items():
        d = m['meshes'][k]
        assert (d['type'], d['flat_index'], d['prefix'], d['n_bins']) == (
            'cylindrical', CYL_FLAT, f'{k}_', M.n)
        assert (d['r_edges'], d['phi_edges'], d['z_edges'], d['origin']) == (
            M.r, M.phi, M.z, M.origin)
    assert m['build_record']['sha256'] == BUILD_RECORD_SHA
    assert m['secondary_birth_inheritance'] is True
    assert m['statepoint_opt_in_attribute']['value'] == 1
    assert m['volume_record']['fueled_tau'] == FUELED_TAU
    assert m['volume_record']['sha256'] == sha256(run.vol / TM.VOLUME_JSON)


# ================================================================ tests: constants, registry

def test_flat_index_text_is_one_string_everywhere():
    """CYL_FLAT_INDEX (card O3) in layout, readers, the package namespace and
    the tool's copy (MV5's string), r fastest, then phi, then z."""
    assert layout.CYL_FLAT_INDEX == CYL_FLAT
    assert readers.CYL_FLAT_INDEX == CYL_FLAT and tfm.CYL_FLAT_INDEX == CYL_FLAT
    assert TM.CYL_FLAT_INDEX == CYL_FLAT
    assert tfm.CylindricalMesh is layout.CylindricalMesh
    assert 'CylindricalMesh' in tfm.__all__ and 'CYL_FLAT_INDEX' in tfm.__all__
    assert TM.EXPORT_ORIENTATION['mesh'] == 'cylindrical (r, phi, z); flat bin index ' + CYL_FLAT


def test_tool_fixed_strings_equal_the_readers_copies():
    """What the exporter writes is what the validator expects (fixed
    strings): orientation, units, IFP note, energy mode, the normalization
    basis, the fueled threshold."""
    assert TM.EXPORT_ORIENTATION == readers.TFM_MSRE_ORIENTATION
    assert TM.EXPORT_UNITS == readers.TFM_MSRE_UNITS
    assert TM.EXPORT_IFP == readers.TFM_MSRE_IFP
    assert TM.ENERGY_MODE == readers.TFM_MSRE_ENERGY_MODE == 'continuous-energy'
    assert TM.B.NORMALIZATION == readers.TFM_B_NORMALIZATION
    assert TM.FUELED_TAU == readers.TFM_MSRE_FUELED_TAU == TM.TAU == FUELED_TAU
    assert TM.EXPORT_UNITS['bin_volume_cm3'] == TM.EXPORT_UNITS['salt_volume_cm3'] == 'cm^3'
    assert 'collision' in TM.EXPORT_UNITS['nu_fission_global']


def test_build_and_data_pins_are_the_cards():
    """Def. D1: the build record 8356a9ce..., ENDF/B-VII.1 2789cb61...; the
    build of record exe fedd2d93, libopenmc 5bf20918, commit 407ddfefce
    (execution record 2026-10-15); one value in the readers, the tool and
    the TFM-C tools of record."""
    for k, pre in CARD_BUILD_PREFIX.items():
        v = readers.TFM_MSRE_BUILD[k]
        n = 40 if k == 'commit_hash_printed' else 64
        assert v.startswith(pre) and len(v) == n and int(v, 16) >= 0, k
    assert TM.BUILD_OF_RECORD == readers.TFM_MSRE_BUILD
    assert XS.startswith(CARD_XS_PREFIX) and XS == TM.C.XS_SHA256
    assert BUILD_RECORD_SHA.startswith(CARD_BUILD_RECORD_PREFIX)
    assert BUILD_RECORD_SHA == TM.C.BUILD_RECORD_SHA256 == V.BUILD_LINK_BUILD_RECORD_SHA256
    assert set(readers.TFM_MSRE_BUILD) == set(TM.C.BUILD_KEYS)


def test_identity_tolerances_are_the_cards():
    """E3 (a)-(c) 1e-12; (d) track-length rows 1e-12 of max|array| (owner,
    2026-10-15); the same in the validator and the tool (MV9, MV20, MT21)."""
    assert V.MSRE_IDENTITY_RTOL == E3_RTOL and TM.IDENTITY_RTOL == E3_RTOL
    assert V.MSRE_TL_OUTSIDE_RTOL == E3_TL_RTOL and TM.TL_OUTSIDE_RTOL == E3_TL_RTOL
    assert V.MSRE_TRACKLENGTH == TM.TRACKLENGTH == ('nu_fission_tl',)
    assert set(V.MSRE_TALLIED) == set(TM.TALLIED) == set(STEMS)
    assert set(V.MSRE_PRODUCTION) == set(TM.PRODUCTION) == set(PRODUCTION_STEMS)
    assert V.MSRE_CHECKS == ('cylindrical_mesh', 'msre_identities')
    assert (V.GATES_MSRE_KIND, V.GATES_MSRE_PHASE) == (GATES_KIND, GATES_PHASE)
    assert (TM.KIND_GATES, TM.PHASE_GATES) == (GATES_KIND, GATES_PHASE)


def test_producer_registry_entry():
    """Def. D10: the producer, its files, born types and time moments, the
    run tool (tools/tfm_b.py run) and run spec; its npz prefix is '<key>_'
    (MV16); neighbouring triples are refused."""
    p = tfm.PRODUCERS[PRODUCER]
    assert p is readers.TFM_MSRE_EIGEN and readers.CYL_PRODUCERS == (p,)
    assert (p.manifest_name, p.npz_name, p.h5_name, p.std_suffix) == (
        'manifest.json', 'tfm_msre_matrices.npz', 'tfm_msre_matrices.h5', '_std')
    assert (p.role, p.time_moments, p.born_type, p.run_tool, p.spec_name) == (
        'eigenvalue', True, True, 'tfm_b run', 'msre_eigen_spec.json')
    assert (TM.EXPORT_NPZ, TM.EXPORT_H5, TM.EIGEN_SPEC_JSON) == (
        p.npz_name, p.h5_name, p.spec_name)
    assert (TM.PHASE_P2, TM.KIND_EIGEN_EXPORT, TM.ARTIFACT_SCHEMA_VERSION) == PRODUCER
    for k in ('C2', 'C1', 'X9'):
        assert readers.mesh_prefix(p, k) == f'{k}_'
    for man in ({'phase': 'TFM-MSRE P2', 'kind': 'ce eigenvalue export',
                 'artifact_schema_version': 2},
                {'phase': 'TFM-MSRE P3', 'kind': 'ce eigenvalue export',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P2', 'kind': 'eigenvalue export',
                 'artifact_schema_version': 1},
                {'phase': 'TFM-MSRE P2', 'kind': 'mg eigenvalue export',
                 'artifact_schema_version': 1}):
        with pytest.raises(tfm.TFMDataError, match='unknown producer'):
            tfm.lookup_producer(man)


# ================================================================ tests: CylindricalMesh

def _cm(M: Cyl) -> layout.CylindricalMesh:
    return layout.CylindricalMesh(M.key, tuple(M.r), tuple(M.phi), tuple(M.z), tuple(M.origin))


def test_cylindrical_mesh_volumes_follow_the_flat_index():
    """bin_volumes against the explicit loop on d = ir + nr*(iphi + nphi*iz)
    on uneven edges with three azimuthal bins (a mesh with r slowest, or phi
    and z swapped, gives other volumes; MV1); the total is the cylinder's."""
    M = Cyl('Q1', [0.0, 0.5, 2.0, 2.25], [0.0, 1.0, 2.5, TWO_PI], [-3.0, -1.0, 4.0, 4.5])
    c = _cm(M)
    assert c.dims == (3, 3, 3) and c.n_bins == 27 and c.kind == 'cylindrical'
    v = c.bin_volumes()
    w = M.volumes()
    assert v.shape == (27,)
    assert float(np.max(np.abs(v - w))) <= 4e-16 * float(np.max(w))
    assert math.isclose(v.sum(), math.pi * 2.25 ** 2 * 7.5, rel_tol=1e-14)
    # r slowest and z fastest really differ on this mesh
    other = np.array([w[M.flat(ir, ip, iz)] for ir in range(3) for ip in range(3)
                      for iz in range(3)])
    assert float(np.max(np.abs(other - w))) > 0.1 * float(np.max(w))
    assert c.lower_left is None and c.upper_right is None
    ax = c.axis('dest')
    assert np.array_equal(ax.coords, np.arange(27)) and CYL_FLAT in ax.description
    assert c.axis('born').mesh == 'Q1'
    with pytest.raises(KeyError):
        c.axis('ix')
    with pytest.raises(KeyError):
        c.xyz_axis('iz')
    d = c.to_dict()
    assert (d['type'], d['dims'], d['n_bins'], d['flat_index'], d['sha256']) == (
        'cylindrical', [3, 3, 3], 27, CYL_FLAT, c.sha256)


def test_cylindrical_mesh_hash_names_every_edge_and_the_origin():
    """The mesh hash compared across replicas: equal descriptors hash equal,
    any edge (one ulp), the origin or the phi grid changes it; it is the
    sha256 of the canonical JSON of (type, edges, origin, flat index)."""
    F, _ = mesh_pair()
    base = _cm(F)
    assert base.sha256 == _cm(mesh_pair()[0]).sha256
    payload = {'type': 'cylindrical', 'r_edges': F.r, 'phi_edges': F.phi, 'z_edges': F.z,
               'origin': F.origin, 'flat_index': CYL_FLAT}
    text = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    assert base.sha256 == hashlib.sha256(text.encode()).hexdigest()
    variants = []
    for name in ('r', 'phi', 'z'):
        e = list(getattr(F, name))
        e[1] = float(np.nextafter(e[1], np.inf))
        kw = {'r': F.r, 'phi': F.phi, 'z': F.z, name: e}
        variants.append(Cyl('C2', kw['r'], kw['phi'], kw['z']))
    variants.append(Cyl('C2', F.r, F.phi, F.z, origin=(0.0, 0.0, 1e-9)))
    shas = {_cm(v).sha256 for v in variants}
    assert len(shas) == 4 and base.sha256 not in shas


def test_nesting_map_against_bin_centres():
    """nesting_map (validator, tool) equals the map by the fine bins' centres
    on the synthetic pair (two azimuthal bins) and on the card's C2/C1; a
    coarse edge one ulp off a fine edge, another origin, an outer edge not
    shared, or coarse phi edges not among the fine ones give None (validator)
    or a refusal (tool) (MV2, MT20)."""
    F, Cc = mesh_pair()
    want = own_nesting(F, Cc)
    assert np.array_equal(_cm(F).nesting_map(_cm(Cc)), want)
    assert np.array_equal(TM.nesting_map(F.descriptor(), Cc.descriptor()), want)
    specs = TM.eigen_mesh_specs()
    c2 = Cyl('C2', specs['C2']['r_edges'], specs['C2']['phi_edges'], specs['C2']['z_edges'])
    c1 = Cyl('C1', specs['C1']['r_edges'], specs['C1']['phi_edges'], specs['C1']['z_edges'])
    want = own_nesting(c2, c1)
    assert np.array_equal(_cm(c2).nesting_map(_cm(c1)), want)
    assert np.array_equal(TM.nesting_map(specs['C2'], specs['C1']), want)
    # per C1 bin: 2 C2 rings x 2 C2 layers, the can and the downcomer 1 ring x 2 layers
    assert np.bincount(want, minlength=98).tolist() == [4, 4, 4, 4, 4, 2, 2] * 14
    bad = []
    r = list(Cc.r)
    r[1] = float(np.nextafter(r[1], np.inf))
    bad.append(Cyl('C1', r, Cc.phi, Cc.z))
    bad.append(Cyl('C1', Cc.r, Cc.phi, Cc.z, origin=(0.0, 1e-12, 0.0)))
    bad.append(Cyl('C1', Cc.r[:-1], Cc.phi, Cc.z))                  # r max not shared
    bad.append(Cyl('C1', Cc.r, [0.0, 1.0, TWO_PI], Cc.z))           # 1.0 is no C2 phi edge
    for b in bad:
        assert _cm(F).nesting_map(_cm(b)) is None
    for b in bad[:1] + bad[2:]:
        with pytest.raises(ValueError):
            TM.nesting_map(F.descriptor(), b.descriptor())


def _desc_manifest(**over) -> dict:
    F, _ = mesh_pair()
    d = F.descriptor()
    d.update(over)
    return {'meshes': {'C2': d}}


@pytest.mark.parametrize('over,why', [
    ({'r_edges': [0.0, 2.0, 1.0, 2.5, 3.0]}, 'strictly increasing'),        # MV3, D2
    ({'r_edges': [0.0, 1.0, 1.0, 2.5, 3.0]}, 'strictly increasing'),
    ({'z_edges': [-1.0, 0.0, float('nan'), 2.0]}, 'strictly increasing'),
    ({'r_edges': [-0.5, 1.0, 2.0, 2.5, 3.0]}, 'negative radius'),
    ({'phi_edges': [0.0, math.pi, 7.0]}, r'outside \[0, 2 pi\]'),            # MV4
    ({'phi_edges': [-0.1, math.pi, TWO_PI]}, r'outside \[0, 2 pi\]'),
    ({'origin': [0.0, 0.0]}, 'three finite numbers'),
    ({'origin': [0.0, 0.0, float('inf')]}, 'three finite numbers'),
    ({'origin': [0.0, True, 0.0]}, 'three finite numbers'),
    ({'r_edges': [0.0, '1.0', 2.0, 2.5, 3.0]}, 'list of at least two numbers'),
    ({'z_edges': [1.0]}, 'list of at least two numbers'),
    ({'nr': 5}, 'inconsistent'), ({'n_bins': 23}, 'inconsistent'), ({'nphi': 1}, 'inconsistent'),
    ({'type': 'regular'}, 'not a cylindrical'),
])
def test_cylindrical_descriptor_refusals(over, why):
    with pytest.raises(tfm.TFMDataError, match=why):
        readers.manifest_meshes(readers.TFM_MSRE_EIGEN, _desc_manifest(**over))


def test_cylindrical_descriptor_reads_the_doubles():
    F, _ = mesh_pair()
    m = readers.manifest_meshes(readers.TFM_MSRE_EIGEN, _desc_manifest())['C2']
    assert isinstance(m, layout.CylindricalMesh)
    assert (list(m.r_edges), list(m.phi_edges), list(m.z_edges), list(m.origin)) == (
        F.r, F.phi, F.z, F.origin)
    assert m.dims == (4, 2, 3) and m.n_bins == 24


# ================================================================ tests: the validator

def rebuild_derived(a: dict, key: str) -> None:
    """Recompute one mesh's derived arrays from its (mutated) tallies, so a
    mutation reaches only the checks that read the tallies."""
    p = f'{key}_'
    m0 = a[f'{p}nu_fission_mom_mean'][0]
    a[f'{p}birth_fraction'] = m0.sum(axis=1) / m0.sum()
    s, g, st, rel = born_type_derived(a[f'{p}bt_nu_fission_mean'],
                                      a[f'{p}bt_delayed_nu_fission_mean'],
                                      a[f'{p}bt_nu_fission_std'])
    a.update({f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g,
              f'{p}bt_column_status': st, f'{p}bt_column_rel_error': rel})


def outside(key: str) -> np.ndarray:
    """Flat bins without salt of a synthetic mesh (the can ring)."""
    M = mesh_pair()[0 if key == 'C2' else 1]
    return np.flatnonzero(M.indices()[:, 0] == CAN_RING[key])


def inside(key: str) -> np.ndarray:
    M = mesh_pair()[0 if key == 'C2' else 1]
    return np.flatnonzero(M.indices()[:, 0] != CAN_RING[key])


def _load_mg_helpers():
    spec = importlib.util.spec_from_file_location('_tfm_c_p6_for_msre_p2',
                                                  ROOT / 'tests' / 'test_tfm_c_p6.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_synthetic_export_opens_with_every_check_passing(tmp_path):
    """The synthetic export opens with no refusal and no warning, chain
    verified; every single-artifact check an MG eigenvalue export passes
    (the TFM-C P6 synthetic export) also passes here (E2), and so do the two
    MSRE checks; the record carries E3's values: (a) the global offset of
    the model (1.7e-14), (b) <= 1e-15, the track-length rows of the salt-free
    ring at 1.3e-15 of max|array|, every other (d) count 0."""
    e = make_export(tmp_path)
    ds = e.open()
    rec = ds.checks
    assert not rec.refused and not rec.warnings, rec.to_dict()
    assert ds.provenance['chain_verified'] is True
    passed = {k for k, v in rec.checks.items() if v['status'] == 'pass'}
    mg = _load_mg_helpers().make_mg_eigen(tmp_path / 'mg', C=3)
    mg_rec = tfm.open_artifact(mg.root).checks
    mg_passed = {k for k, v in mg_rec.checks.items() if v['status'] == 'pass'}
    assert mg_passed <= passed
    assert passed - mg_passed == {'cylindrical_mesh', 'msre_identities'}
    assert list(rec.checks) == ['manifest_present', 'producer_registered',
                                *V.CHECK_ORDER[2:], *V.MSRE_CHECKS]
    v = rec.checks['msre_identities']['values']
    for k in ('C2', 'C1'):
        assert abs(v['a'][k] - GLOBAL_REL) <= 1e-15
        tl = v['d_tracklength_dest_rows_rel_absmax'][k]['nu_fission_tl']
        assert 1e-16 < tl <= 1e-14            # roundoff-sized, far below the 1e-12 limit
        d = v['d'][k]
        assert d['n_outside'] == outside(k).size
        assert d['nu_fission_tl.dest_rows_nonzero_outside'] > 0
        assert all(n == 0 for name, n in d.items()
                   if name not in ('n_outside', 'nu_fission_tl.dest_rows_nonzero_outside'))
        for name in BORN_STEMS:
            assert d[f'{name}.born_columns_nonzero_outside'] == 0
        for name in PRODUCTION_STEMS:
            assert f'{name}.dest_rows_nonzero_outside' in d
        assert 'absorption.dest_rows_nonzero_outside' not in d       # not a production array
    assert abs(v['d_tracklength_dest_rows_rel_absmax']['C2']['nu_fission_tl'] - TL_OUTSIDE) \
        <= 1e-17
    assert max(v['b'].values()) <= 1e-15 and len(v['b']) == len(STEMS)
    assert max(v['c'].values()) <= 1e-15 and len(v['c']) == 4
    cm = rec.checks['cylindrical_mesh']['values']
    assert cm['nesting'] == {'C1_in_C2': True}
    assert cm['C2']['n_fueled'] == 18 and cm['C1']['n_fueled'] == 4
    assert cm['C2']['bin_volume_rel'] <= 1e-15
    assert set(ds.meshes) == {'C2', 'C1'}
    assert all(isinstance(m, layout.CylindricalMesh) for m in ds.meshes.values())
    assert ds.meshes['C2'].dims == (4, 2, 3) and ds.n_families == N_FAM
    assert np.array_equal(ds.load('bt_delayed_nu_fission', 'C2'),
                          e.arrays['C2_bt_delayed_nu_fission_mean'])
    assert ds.load('fueled_bins', 'C1', 'value').dtype == np.int8
    tfm.require_kinetics(ds)
    assert ds.provenance['meshes'] == {k: _cm(M).sha256 for k, M in e.meshes.items()}


def test_other_producers_records_carry_no_msre_checks(tmp_path):
    """MV15: the MSRE checks run for the cylindrical producer only; an MG
    eigenvalue export's record is CHECK_ORDER exactly."""
    mg = _load_mg_helpers().make_mg_eigen(tmp_path / 'mg', C=1)
    rec = tfm.open_artifact(mg.root).checks
    assert list(rec.checks) == ['manifest_present', 'producer_registered', *V.CHECK_ORDER[2:]]


@needs_h5py
def test_synthetic_h5_copy_and_a_differing_h5(tmp_path):
    e = make_export(tmp_path, h5=True)
    assert e.open(compare_h5=True).checks.status('npz_equals_h5') == 'pass'
    a = load_npz(e.npz)
    a['C2_nu_fission_tl_mean'] = a['C2_nu_fission_tl_mean'].copy()
    a['C2_nu_fission_tl_mean'][0, 0] *= 1 + 1e-15
    write_h5(e.h5, a)
    e.edit(lambda m: m['artifacts_sha256'].update({e.h5.name: sha256(e.h5)}))
    rec = e.record(compare_h5=True)
    assert rec.refusals == ['npz_equals_h5']


def test_replica_set_and_the_cli(tmp_path, capsys):
    """Two seeds form a replica set (API and CLI, exit 0, check record with
    no refusal); one seed twice, or another budget, does not (exit 2)."""
    a, b = make_export(tmp_path, seed=901), make_export(tmp_path, seed=902)
    rs = tfm.check_replicas([a.open(), b.open()])
    assert not rs.refused
    assert rs.checks['compatibility_mesh']['status'] == 'pass'
    assert rs.checks['compatibility_build']['values']['mode'] == 'equal'
    out = tmp_path / 'cli'
    assert V.main([str(a.root), str(b.root), '--replica-set', '--output-dir', str(out)]) == 0
    rec = json.loads((out / 'check_record.json').read_text())
    assert (out / 'manifest.json').is_file() and json.dumps(rec).count('"refused": true') == 0
    c = make_export(tmp_path, seed=902, name='copy902')
    with pytest.raises(tfm.TFMDataError, match='seeds not distinct'):
        tfm.check_replicas([b.open(), c.open()])
    d = make_export(tmp_path, seed=903)
    d.edit(lambda m: m['budget'].update(n_particles=50000))
    with pytest.raises(tfm.TFMDataError, match='budgets differ'):
        tfm.check_replicas([a.open(), d.open()])
    assert V.main([str(a.root), str(c.root), str(b.root), '--replica-set', '--output-dir',
                   str(tmp_path / 'cli2')]) == 2
    capsys.readouterr()


def _ident(rec) -> dict:
    return rec.checks['msre_identities']['values']


@pytest.mark.parametrize('rel,refused', [(1e-10, True), (-1e-10, True), (5e-13, False),
                                         (-5e-13, False)])
def test_e3a_global_collision_nu_fission(tmp_path, rel, refused):
    """E3 (a): the born-type nu-fission summed over type, dest and born
    against the global collision nu-fission, 1e-12 relative (the model sits
    at 1.7e-14; 1e-10 is refused, not by a 1e-9 limit: MV9)."""
    e = make_export(tmp_path)
    e.rewrite(lambda a: a.update(nu_fission_global_mean=np.float64(
        float(a['nu_fission_global_mean']) * (1 + rel))))
    rec = e.record()
    assert rec.refusals == (['msre_identities'] if refused else [])
    assert all(_ident(rec)['a'][k] > E3_RTOL for k in ('C2', 'C1')) is refused


@pytest.mark.parametrize('stem', list(STEMS))
def test_e3b_every_tallied_array_aggregates(tmp_path, stem):
    """E3 (b): every tallied C2 array aggregated over the C1 bins equals C1
    within 1e-12 of max|C1|; one C1 element off by 1e-10 x max|C1| is refused
    by (b) for that array (the derived arrays rebuilt, so nothing else
    reads it), for arrays with a dest axis only or a born axis too (MV9,
    MV11)."""
    e = make_export(tmp_path)
    key = f'C1_{stem}_mean'

    def mut(a):
        x = a[key].copy()
        j = inside('C1')[0]
        idx = tuple(j if ax in 'db' else (1 if ax == 'm' else 0) for ax in STEMS[stem])
        x[idx] += 1e-10 * float(np.max(np.abs(x)))
        a[key] = x
        rebuild_derived(a, 'C1')
    e.rewrite(mut)
    rec = e.record()
    assert 'msre_identities' in rec.refusals
    b = _ident(rec)['b']
    assert b[f'C1_in_C2.{stem}'] > E3_RTOL
    assert all(v <= 1e-15 for k, v in b.items() if k != f'C1_in_C2.{stem}')
    assert f'(b) {stem}' in rec.checks['msre_identities']['detail']


@pytest.mark.parametrize('stem,ref', [('bt_nu_fission', 'nu_fission_mom'),
                                      ('bt_prompt_nu_fission', 'prompt_nu_fission_mom')])
def test_e3c_sum_over_born_type(tmp_path, stem, ref):
    """E3 (c): the sum over born type of bt_nu_fission and of
    bt_prompt_nu_fission against the n = 0 moment, 1e-12 of max|M0|; 1e-10
    on one C2 element is refused by (c) (born_type_consistency's 1e-9 does
    not see it)."""
    e = make_export(tmp_path)

    def mut(a):
        x = a[f'C2_{stem}_mean'].copy()
        j = inside('C2')[0]
        x[0, j, j] += 1e-10 * float(np.max(np.abs(a[f'C2_{ref}_mean'][0])))
        a[f'C2_{stem}_mean'] = x
        rebuild_derived(a, 'C2')
    e.rewrite(mut)
    rec = e.record()
    c = _ident(rec)['c']
    assert c[f'C2.{stem}'] > E3_RTOL
    assert 'msre_identities' in rec.refusals and 'born_type_consistency' not in rec.refusals


def _d_cases():
    out = []
    for stem in BORN_STEMS:
        out.append((stem, 'born', 1e-15))
    for stem in PRODUCTION_STEMS:
        if stem != 'nu_fission_tl':
            out.append((stem, 'dest', 1e-15))
    out += [('birth_fraction', 'dest', 1e-16), ('bt_birth_fraction', 'dest', 1e-16)]
    return out


def _put_outside(a: dict, key: str, stem: str, axis: str, rel: float) -> None:
    """One element of a mesh array at a bin without salt (on ``axis``) set to
    rel x max|array|; the other mesh index at a salted bin; moments n = 1 for
    the dest rows of moment arrays (the birth fractions read n = 0 only)."""
    o, i = outside(key)[0], inside(key)[0]
    if stem in ('birth_fraction', 'bt_birth_fraction'):
        k = f'{key}_{stem}'
        x = a[k].copy()
        if stem == 'birth_fraction':
            x[o] = rel
        else:
            x[1, o] = rel
            st = a[f'{key}_bt_column_status'].copy()
            st[1, o] = 2                       # births, nothing tallied (the derived rule)
            a[f'{key}_bt_column_status'] = st
        a[k] = x
        return
    k = f'{key}_{stem}_mean'
    x = a[k].copy()
    ax = STEMS[stem]
    idx = []
    for name in ax:
        if name == 'd':
            idx.append(o if axis == 'dest' else i)
        elif name == 'b':
            idx.append(o if axis == 'born' else i)
        elif name == 'm':
            idx.append(1 if axis == 'dest' else 0)
        else:
            idx.append(1)
    top = float(np.max(np.abs(x)))
    x[tuple(idx)] = rel * top
    a[k] = x
    rebuild_derived(a, key)


@pytest.mark.parametrize('stem,axis,rel', _d_cases())
def test_e3d_exact_zero_outside_the_salt(tmp_path, stem, axis, rel):
    """E3 (d), owner reading 2026-10-15: births, the born columns of every
    MeshBorn array (absorption and track-length nu-fission included) and the
    dest rows of every collision-estimator production array are exactly 0
    in bins without salt; one element at 1e-15 of max|array| (1e-16 for the
    birth fractions) is refused by msre_identities alone (MV10, MV22, MV23)."""
    e = make_export(tmp_path)
    e.rewrite(lambda a: _put_outside(a, 'C2', stem, axis, rel))
    rec = e.record()
    assert rec.refusals == ['msre_identities'], rec.to_dict()['refusals']
    d = _ident(rec)['d']['C2']
    name = (f'{stem}.nonzero_outside' if 'birth_fraction' in stem
            else f'{stem}.{"born_columns" if axis == "born" else "dest_rows"}_nonzero_outside')
    assert d[name] == 1


@pytest.mark.parametrize('rel,refused', [(1e-15, False), (1e-13, False), (1e-9, True),
                                         (1e-11, True)])
def test_e3d_tracklength_rows_by_magnitude(tmp_path, rel, refused):
    """E3 (d), owner 2026-10-15: the track-length nu_fission_tl dest rows of
    bins without salt are judged by max|row entries| / max|array| <= 1e-12
    (the pilot: 1.29e-15); 1e-9 (D6) and 1e-11 are refused (MV20), 1e-13 and
    1e-15 accepted (MV21: not exact 0)."""
    e = make_export(tmp_path)

    def mut(a):
        x = a['C2_nu_fission_tl_mean'].copy()
        x[outside('C2')] = 0.0
        x[outside('C2')[0], inside('C2')[0]] = rel * float(np.max(np.abs(x)))
        a['C2_nu_fission_tl_mean'] = x
    e.rewrite(mut)
    rec = e.record()
    assert rec.refusals == (['msre_identities'] if refused else [])
    r = _ident(rec)['d_tracklength_dest_rows_rel_absmax']['C2']['nu_fission_tl']
    assert math.isclose(r, rel, rel_tol=1e-12)


def _tl_with_max_one(a: dict) -> tuple:
    """C2 track-length array scaled so that its largest |entry| is exactly
    1.0 (a power-of-two scale: every ratio then is exact), its rows outside
    the salt zeroed; C1 rebuilt from it."""
    x = a['C2_nu_fission_tl_mean'].copy()
    x[outside('C2')] = 0.0
    top = float(np.max(np.abs(x)))
    scale = 2.0 ** -math.ceil(math.log2(top))
    x *= scale
    j = np.unravel_index(int(np.argmax(np.abs(x))), x.shape)
    x[j] = 1.0
    return x, scale


@pytest.mark.parametrize('value,refused', [(1e-12, False),
                                           (float(np.nextafter(1e-12, 1.0)), True)])
def test_e3d_tracklength_limit_is_inclusive(tmp_path, value, refused):
    """The track-length ratio exactly 1e-12 passes, the next double above it
    does not (MV25). Exact: max|array| is 1.0, so the ratio is the entry
    itself (no rounding, no BLAS)."""
    e = make_export(tmp_path)
    F, Cc = mesh_pair()

    def mut(a):
        x, scale = _tl_with_max_one(a)
        x[outside('C2')[0], inside('C2')[0]] = value
        a['C2_nu_fission_tl_mean'] = x
        a['C2_nu_fission_tl_std'] = std_of(x)
        a['C1_nu_fission_tl_mean'] = aggregate(x, [0, 1], own_nesting(F, Cc), Cc.n)
        a['C1_nu_fission_tl_std'] = std_of(a['C1_nu_fission_tl_mean'])
    e.rewrite(mut)
    rec = e.record()
    v = _ident(rec)['d_tracklength_dest_rows_rel_absmax']
    assert v['C2']['nu_fission_tl'] == value
    assert v['C1']['nu_fission_tl'] < 1e-12
    assert rec.refusals == (['msre_identities'] if refused else [])


def test_e3d_tracklength_ratio_has_an_absmax_denominator(tmp_path):
    """The track-length ratio's denominator is max|array|, not the signed
    maximum (MV24): with one dominant negative entry (refused by 'values')
    and a row entry outside at 1e-13 of it, (d) holds; a signed maximum
    (1e-3 of it) would put the ratio at 1e-10."""
    e = make_export(tmp_path)
    F, Cc = mesh_pair()

    def mut(a):
        x, _ = _tl_with_max_one(a)
        x *= 1e-3
        i = inside('C2')
        x[i[1], i[1]] = -1.0
        x[outside('C2')[0], i[0]] = 1e-13
        a['C2_nu_fission_tl_mean'] = x
        a['C2_nu_fission_tl_std'] = std_of(x)
        a['C1_nu_fission_tl_mean'] = aggregate(x, [0, 1], own_nesting(F, Cc), Cc.n)
        a['C1_nu_fission_tl_std'] = std_of(a['C1_nu_fission_tl_mean'])
    e.rewrite(mut)
    rec = e.record()
    assert 'values' in rec.refusals
    assert rec.status('msre_identities') == 'pass'
    assert _ident(rec)['d_tracklength_dest_rows_rel_absmax']['C2']['nu_fission_tl'] == 1e-13


# ------------------------------------------------------------------ E5 data mutants

DERIVED_DIMS = {'birth_fraction': ('d',), 'bin_volume_cm3': ('d',), 'salt_volume_cm3': ('d',),
                'fueled_bins': ('d',), 'bt_birth_fraction': ('t', 'd'),
                'bt_transfer_nu_fission': ('t', 'd', 'b'), 'bt_column_status': ('t', 'b'),
                'bt_column_rel_error': ('t', 'b')}


def mesh_key_dims(key: str, k: str):
    """Axes of producer key k of mesh ``key`` (None: not a binned array)."""
    p = f'{key}_'
    if not k.startswith(p):
        return None
    rest = k[len(p):]
    for stem, ax in STEMS.items():
        if rest in (f'{stem}_mean', f'{stem}_std'):
            return ax
    return DERIVED_DIMS.get(rest)


def permute_bins(a: dict, key: str, perm) -> None:
    """Array position p holds the bin perm[p] (every dest and born axis)."""
    for k in list(a):
        ax = mesh_key_dims(key, k)
        if ax is None:
            continue
        x = a[k]
        for i, name in enumerate(ax):
            if name in 'db':
                x = np.take(x, perm, axis=i)
        a[k] = x


def transpose_matrices(a: dict, keys) -> None:
    """D1: every (dest, born) pair of axes swapped (the tallies), the derived
    arrays then rebuilt from them (a consistent transposed export)."""
    for key in keys:
        for stem, ax in STEMS.items():
            if 'd' in ax and 'b' in ax:
                for st in ('mean', 'std'):
                    k = f'{key}_{stem}_{st}'
                    a[k] = np.swapaxes(a[k], ax.index('d'), ax.index('b')).copy()
        rebuild_derived(a, key)


def ring_swap_perm(nr, nphi, nz, r0=0, r1=1) -> np.ndarray:
    """D2: rings r0 and r1 swapped (a permuted r grid)."""
    out = []
    for iz in range(nz):
        for ip in range(nphi):
            for ir in range(nr):
                j = {r0: r1, r1: r0}.get(ir, ir)
                out.append(j + nr * (ip + nphi * iz))
    return np.array(out)


def z_fastest_perm(nr, nphi, nz) -> np.ndarray:
    """D3: position p = iz + nz*(iphi + nphi*ir) holds bin (ir, iphi, iz)."""
    perm = np.empty(nr * nphi * nz, dtype=int)
    for ir in range(nr):
        for ip in range(nphi):
            for iz in range(nz):
                perm[iz + nz * (ip + nphi * ir)] = ir + nr * (ip + nphi * iz)
    return perm


OTHER_BUILD = {'executable_sha256': 'e' * 64, 'libopenmc_sha256': '1' * 64,
               'commit_hash_printed': '1f95c65b97d0fc14cfaf0b358ad8058e56f84bd8'}


def _dims_of(m, key):
    d = m['meshes'][key]
    return len(d['r_edges']) - 1, len(d['phi_edges']) - 1, len(d['z_edges']) - 1


def apply_mutant(e: Export, name: str) -> None:
    """The card's E5 mutants (and D6) on an export (synthetic or a pilot copy)."""
    m = e.m()
    keys = list(m['meshes'])
    if name == 'D1 transposed':
        e.rewrite(lambda a: transpose_matrices(a, keys))
    elif name == 'D2 permuted r edges':
        def f(mm):
            r = mm['meshes'][keys[0]]['r_edges']
            r[1], r[2] = r[2], r[1]
        e.edit(f)
        e.edit_run_file(e.spec_name(), lambda s: f(s), 'spec')
    elif name == 'D2 permuted r grid':
        e.rewrite(lambda a: permute_bins(a, keys[0], ring_swap_perm(*_dims_of(m, keys[0]))))
    elif name == 'D3 z-fastest flat order':
        e.rewrite(lambda a: permute_bins(a, keys[0], z_fastest_perm(*_dims_of(m, keys[0]))))
    elif name == 'D3 flat-index text':
        e.edit(lambda mm: mm.update(mesh_bin_order='d = iz + nz*(iphi + nphi*ir), 0-based'))
    elif name == 'D3 mesh flat-index text':           # in the manifest and the spec alike
        def f(mm):
            mm['meshes'][keys[0]]['flat_index'] = 'd = iz + nz*(iphi + nphi*ir), 0-based'
        e.edit(f)
        e.edit_run_file(e.spec_name(), f, 'spec')
    elif name == 'D4 opt-in attribute missing':
        e.edit(lambda mm: mm.pop('statepoint_opt_in_attribute'))
    elif name == 'D4 opt-in attribute 0':
        e.edit(lambda mm: mm['statepoint_opt_in_attribute'].update(value=0, on=False))
    elif name == 'D4 opt-in flag off':
        e.edit(lambda mm: mm.update(secondary_birth_inheritance=False))
    elif name == 'D5 another build':
        e.edit(lambda mm: mm.update(openmc_run_binary=binary_record(OTHER_BUILD)))
        e.edit_run_file('run_info.json', lambda ri: ri.update(
            openmc_binary=binary_record(OTHER_BUILD)), 'run_info')
        e.edit_run_file(e.spec_name(), lambda s: s.update(expected_build=dict(OTHER_BUILD)),
                        'spec')
    elif name == 'D6 track-length rows 1e-9':
        def f(a):
            k = f'{keys[0]}_nu_fission_tl_mean'
            x = a[k].copy()
            off = np.flatnonzero(a[f'{keys[0]}_fueled_bins'] == 0)
            on = np.flatnonzero(a[f'{keys[0]}_fueled_bins'] == 1)
            x[off[0], on[0]] = 1e-9 * float(np.max(np.abs(x)))
            a[k] = x
        e.rewrite(f)
    else:
        raise KeyError(name)


Export.spec_name = lambda self: Path(self.m()['spec']['path']).name

E5_MUTANTS = {   # mutant -> a check that must refuse it
    'D1 transposed': {'msre_identities', 'transposition'},
    'D2 permuted r edges': {'layout'},
    'D2 permuted r grid': {'cylindrical_mesh'},
    'D3 z-fastest flat order': {'cylindrical_mesh'},
    'D3 flat-index text': {'fixed_strings'},
    'D3 mesh flat-index text': {'fixed_strings'},          # alone: the spec agrees (MV5)
    'D4 opt-in attribute missing': {'provenance_chain'},
    'D4 opt-in attribute 0': {'provenance_chain'},
    'D4 opt-in flag off': {'provenance_chain'},
    'D5 another build': {'provenance_chain'},
    'D6 track-length rows 1e-9': {'msre_identities'},
}


@pytest.mark.parametrize('name', list(E5_MUTANTS))
def test_e5_mutants_are_refused(tmp_path, capsys, name):
    """Card E5 (and D6): each mutant of a valid export is refused, by the
    check that sees it, and the CLI exits 2."""
    e = make_export(tmp_path)
    apply_mutant(e, name)
    rec = e.record()
    assert set(rec.refusals) & E5_MUTANTS[name], rec.refusals
    if name.startswith(('D3 flat', 'D3 mesh', 'D4', 'D5', 'D6', 'D2 permuted r grid')):
        assert set(rec.refusals) <= E5_MUTANTS[name], rec.refusals
    with pytest.raises(tfm.TFMDataError, match='refused'):
        e.open()
    assert V.main([str(e.root), '--output-dir', str(tmp_path / 'cli')]) == 2
    capsys.readouterr()


# ------------------------------------------------------------------ provenance chain

def _drop(e: Export, name: str) -> None:
    (e.run_dir / name).unlink()


CHAIN_MUTANTS = {
    # the manifest's binary alone (run_info and spec absent: their checks only warn) (MV7)
    'manifest executable other': lambda e: (
        _drop(e, 'run_info.json'), _drop(e, 'msre_eigen_spec.json'),
        e.edit(lambda m: m['openmc_run_binary'].update(sha256='e' * 64))),
    'manifest libopenmc other': lambda e: (
        _drop(e, 'run_info.json'), _drop(e, 'msre_eigen_spec.json'),
        e.edit(lambda m: m['openmc_run_binary']['libopenmc'].update(sha256='1' * 64))),
    'manifest commit other': lambda e: (
        _drop(e, 'run_info.json'), _drop(e, 'msre_eigen_spec.json'),
        e.edit(lambda m: m['openmc_run_binary'].update(commit_hash_printed='0' * 40))),
    # run_info's executable alone (the generic check compares libopenmc and commit only)
    'run_info executable other': lambda e: e.edit_run_file(
        'run_info.json', lambda ri: ri['openmc_binary'].update(sha256='e' * 64), 'run_info'),
    'spec expected build other': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s.update(expected_build=dict(OTHER_BUILD)), 'spec'),
    # cross sections other in the manifest and run_info alike (MV8)
    'cross sections other': lambda e: (
        e.edit(lambda m: m['cross_sections'].update(sha256='f' * 64)),
        e.edit_run_file('run_info.json', lambda ri: ri['cross_sections'].update(
            sha256='f' * 64), 'run_info')),
    'build record sha other': lambda e: e.edit(lambda m: m['build_record'].update(
        sha256='8' * 64)),
    'build record malformed': lambda e: e.edit(lambda m: m.update(build_record='x')),
    'opt-in attribute a bool': lambda e: e.edit(
        lambda m: m['statepoint_opt_in_attribute'].update(value=True)),
    'opt-in attribute without value': lambda e: e.edit(
        lambda m: m.update(statepoint_opt_in_attribute={'on': True})),
    'opt-in flag missing': lambda e: e.edit(lambda m: m.pop('secondary_birth_inheritance')),
    'opt-in flag a string': lambda e: e.edit(
        lambda m: m.update(secondary_birth_inheritance='true')),
    'spec kind other': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s.update(kind='msre baseline run spec'), 'spec'),
    'spec phase other': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s.update(phase='TFM-MSRE P3'), 'spec'),
    'spec tally set ifp': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s.update(tally_set='ifp'), 'spec'),
    # the spec's cylindrical descriptor differs from the manifest's (MV19)
    'spec r edges other': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s['meshes']['C2'].update(
            r_edges=[0.0, 1.0, 2.0, 2.5, 3.5]), 'spec'),
    'spec origin other': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s['meshes']['C1'].update(origin=[0.0, 0.0, 1.0]),
        'spec'),
    'spec deck other': lambda e: e.edit_run_file(
        'msre_eigen_spec.json', lambda s: s.update(deck_sha256='0' * 64), 'spec'),
    'run record prerun fails': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r['prerun_check'].update(**{'pass': False}),
        'run_record'),
    'run record not the build of record': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r['prerun_check'].update(
            build_of_record={'equal': False}), 'run_record'),
    'run record preflight fails': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r['preflight'].update(**{'pass': False}),
        'run_record'),
    'run record error': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r.update(error='RuntimeError: x'), 'run_record'),
    'run record kind other': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r.update(kind='msre baseline run'),
        'run_record'),
    'run record changed after export': lambda e: e.edit_run_file(
        'msre_eigen_run.json', lambda r: r.update(note='edited'), None),
}


@pytest.mark.parametrize('name', list(CHAIN_MUTANTS))
def test_provenance_chain_refusals(tmp_path, name):
    """Each one-at-a-time chain mutant is refused by provenance_chain alone:
    the build of record in the manifest, run_info and spec, the library of
    record, the build record pin, the opt-in flag and its statepoint
    attribute, the spec (kind, phase, full tally set, cylindrical
    descriptors, deck), the eigen run record (MV6-MV8, MV19)."""
    e = make_export(tmp_path)
    CHAIN_MUTANTS[name](e)
    rec = e.record()
    assert rec.refusals == ['provenance_chain'], rec.refusals


def test_provenance_chain_missing_files_warn(tmp_path):
    """A missing run_info, spec or run record leaves the chain unverified (a
    warning), not refused; the build record not on disk is no warning."""
    for f in ('run_info.json', 'msre_eigen_spec.json', 'msre_eigen_run.json'):
        e = make_export(tmp_path, name=f)
        _drop(e, f)
        ds = e.open()
        assert ds.checks.warnings == ['provenance_chain'] and not ds.checks.refused
        assert ds.provenance['chain_verified'] is False
    e = make_export(tmp_path, name='rr_unrecorded')
    e.edit(lambda m: m.pop('run_record'))
    assert e.open().checks.warnings == ['provenance_chain']


def _write_build_record(path: Path, build: dict) -> str:
    return write_json(path, {'sha256': {'prefix_bin': build['executable_sha256'],
                                        'prefix_lib': build['libopenmc_sha256']},
                             'branch_head': build['commit_hash_printed']})


@pytest.mark.parametrize('names_build,ok', [(True, True), (False, False)])
def test_build_record_on_disk_must_name_the_build(tmp_path, monkeypatch, names_build, ok):
    """With the build record on disk (its sha256 the pin, patched to this
    stand-in), the record must name the build of record: prefix_bin,
    prefix_lib and branch_head."""
    e = make_export(tmp_path)
    br = tmp_path / 'build_record.json'
    sha = _write_build_record(br, BUILD if names_build else OTHER_BUILD)
    monkeypatch.setattr(readers, 'TFM_MSRE_BUILD_RECORD_SHA256', sha)
    e.edit(lambda m: m.update(build_record={'path': str(br), 'sha256': sha}))
    rec = e.record()
    assert rec.refusals == ([] if ok else ['provenance_chain'])
    assert rec.checks['provenance_chain']['values']['build_record_present'] is True
    br.write_text(br.read_text() + ' ')             # on disk but changed: refused
    assert e.record().refusals == ['provenance_chain']


# ------------------------------------------------------------------ meshes and volumes

def test_fueled_mask_at_its_threshold(tmp_path):
    """Def. D2 as amended: a bin is fueled when V_salt > 1e-9 V_bin. A
    salt-free bin given exactly 1e-9 V_bin stays unfueled (mask 0 accepted,
    mask 1 refused); 1.0000001e-9 V_bin is fueled (mask 0 refused) (MV12)."""
    o = outside('C2')[0]

    def salt(factor, mask):
        def f(a):
            s = a['C2_salt_volume_cm3'].copy()
            s[o] = FUELED_TAU * a['C2_bin_volume_cm3'][o] * factor
            a['C2_salt_volume_cm3'] = s
            fb = a['C2_fueled_bins'].copy()
            fb[o] = mask
            a['C2_fueled_bins'] = fb
        return f
    for i, (factor, mask, ok) in enumerate(((1.0, 0, True), (1.0, 1, False),
                                            (1.0000001, 1, True), (1.0000001, 0, False))):
        e = make_export(tmp_path, name=f'tau{i}')
        e.rewrite(salt(factor, mask))
        rec = e.record()
        assert rec.refusals == ([] if ok else ['cylindrical_mesh']), (factor, mask)
        assert bool(e.arrays['C2_salt_volume_cm3'][o] > FUELED_TAU
                    * e.arrays['C2_bin_volume_cm3'][o]) is (factor > 1)


@pytest.mark.parametrize('factor,ok', [(1.0, True), (1.0 + 1e-13, True), (1.0 + 1e-9, False),
                                       (1.5, False)])
def test_salt_volume_at_most_the_bin_volume(tmp_path, factor, ok):
    """V_salt <= V_bin (1 + 1e-12) (MV13)."""
    e = make_export(tmp_path)
    j = inside('C2')[0]

    def f(a):
        s = a['C2_salt_volume_cm3'].copy()
        s[j] = a['C2_bin_volume_cm3'][j] * factor
        a['C2_salt_volume_cm3'] = s
    e.rewrite(f)
    assert e.record().refusals == ([] if ok else ['cylindrical_mesh'])


@pytest.mark.parametrize('rel,ok', [(1e-15, True), (1e-12, False)])
def test_bin_volumes_are_the_edges_volumes(tmp_path, rel, ok):
    """The npz bin volumes equal the manifest edges' volumes to 1e-14."""
    e = make_export(tmp_path)

    def f(a):
        v = a['C1_bin_volume_cm3'].copy()
        v[0] *= 1 + rel
        a['C1_bin_volume_cm3'] = v
    e.rewrite(f)
    assert e.record().refusals == ([] if ok else ['cylindrical_mesh'])


def test_meshes_not_nested_exactly_are_refused(tmp_path):
    """A C1 edge one ulp off C2's double (manifest and spec alike, the data
    aggregated by the bins' centres as before): no exact nesting, so the
    aggregation identity cannot be evaluated; both MSRE checks refuse (MV2)."""
    e = make_export(tmp_path)

    def f(m):
        r = m['meshes']['C1']['r_edges']
        r[1] = float(np.nextafter(r[1], np.inf))
    e.edit(f)
    e.edit_run_file('msre_eigen_spec.json', f, 'spec')
    vol = Cyl('C1', e.m()['meshes']['C1']['r_edges'], [0.0, TWO_PI], [-1.0, 1.0, 2.0]).volumes()
    e.rewrite(lambda a: a.update(C1_bin_volume_cm3=vol))
    rec = e.record()
    assert set(rec.refusals) == {'cylindrical_mesh', 'msre_identities'}
    assert rec.checks['cylindrical_mesh']['values']['nesting'] == {'C1_in_C2': False}
    assert 'not evaluable' in rec.checks['msre_identities']['detail']


def test_npz_mesh_descriptors_equal_the_manifest(tmp_path):
    """The npz mesh_dims and mesh_origin equal the manifest's (layout; MV17)."""
    for name, upd in (('origin', {'C2_mesh_origin': np.array([0.0, 0.0, 1.0])}),
                      ('dims', {'C1_mesh_dims': np.array([3, 2, 1], dtype=np.int64)})):
        e = make_export(tmp_path, name=name)
        e.rewrite(lambda a: a.update(upd))
        assert e.record().refusals == ['layout'], name


def test_fueled_mask_values_are_zero_or_one(tmp_path):
    """fueled_bins holds 0/1 only (the 'mask' value rule; MV18): a 2 on a
    fueled bin passes every other check and is refused by 'values'."""
    e = make_export(tmp_path)

    def f(a):
        fb = a['C2_fueled_bins'].copy()
        fb[inside('C2')[0]] = 2
        a['C2_fueled_bins'] = fb
    e.rewrite(f)
    assert e.record().refusals == ['values']


@pytest.mark.parametrize('what', ['mesh key A', 'lowercase key', 'born_type meshes',
                                  'regular type', 'no meshes', 'int8 dims'])
def test_mesh_keys_and_descriptors_refused(tmp_path, what):
    e = make_export(tmp_path)

    def rename(m, new):
        m['meshes'][new] = m['meshes'].pop('C1')
        m['born_type'][new] = m['born_type'].pop('C1')
    if what == 'mesh key A':
        e.edit(lambda m: rename(m, 'A'))
    elif what == 'lowercase key':
        e.edit(lambda m: rename(m, 'c1'))
    elif what == 'born_type meshes':
        e.edit(lambda m: m['born_type'].pop('C1'))
    elif what == 'regular type':
        e.edit(lambda m: m['meshes']['C1'].update(type='regular'))
    elif what == 'no meshes':
        e.edit(lambda m: m.update(meshes={}))
    else:
        e.rewrite(lambda a: a.update(C2_mesh_dims=np.array([4, 2, 3], dtype=np.float64)))
    assert e.record().refused


# ================================================================ tests: the tool

def test_eigen_meshes_are_the_cards():
    """Def. D2: C2 and C1 edges as the card's doubles, C1's every edge one of
    C2's doubles (MT4: the tool builds them from C2's arrays; 17.0027*j would
    differ in the last bits for j = 1, 2, 4, 5, 7, 8, 9), one azimuthal bin,
    origin 0, 336 and 98 bins; mesh ids, filter ids and tally id bases
    distinct per mesh (MT3)."""
    s = TM.eigen_mesh_specs()
    assert list(s) == ['C2', 'C1']
    assert s['C2']['r_edges'] == C2_R and s['C2']['z_edges'] == C2_Z
    assert s['C1']['r_edges'] == C1_R and s['C1']['z_edges'] == C1_Z
    assert set(C1_R) <= set(C2_R) and set(C1_Z) <= set(C2_Z)
    assert any(17.0027 * j != C2_Z[4 + 2 * j] for j in range(1, 10))
    for k, (nr, nz) in (('C2', (12, 28)), ('C1', (7, 14))):
        d = s[k]
        assert (d['nr'], d['nphi'], d['nz'], d['n_bins']) == (nr, 1, nz, nr * nz)
        assert d['phi_edges'] == [0.0, TWO_PI] and d['origin'] == [0.0, 0.0, 0.0]
        assert (d['type'], d['flat_index'], d['prefix'], d['key']) == (
            'cylindrical', CYL_FLAT, f'{k}_', k)
    # the ids of the pilot's tallies.xml (p2-r1): mesh 1 = C2, filters 11/12 and tallies 1xx;
    # mesh 2 = C1, filters 21/22 and tallies 2xx
    assert (s['C2']['id'], s['C1']['id']) == (1, 2)
    assert s['C2']['filter_ids'] == {'MeshBorn': 11, 'Mesh': 12}
    assert s['C1']['filter_ids'] == {'MeshBorn': 21, 'Mesh': 22}
    assert (s['C2']['tally_id_base'], s['C1']['tally_id_base']) == (100, 200)
    vol = _cm(Cyl('C2', C2_R, [0.0, TWO_PI], C2_Z)).bin_volumes()
    assert math.isclose(vol.sum(), math.pi * 73.66 ** 2 * 220.0, rel_tol=1e-13)


MESH_TALLY_FILTERS = {   # TFM-C MG campaign set (card P2): filters (axes) and scores
    'nu_mom': (('b', 'd', 'm'), ['nu-fission', 'prompt-nu-fission'], 'collision'),
    'del_mom': (('b', 'd', 'f', 'm'), ['delayed-nu-fission'], 'collision'),
    'nu_tl': (('b', 'd'), ['nu-fission'], 'tracklength'),
    'abs': (('b', 'd'), ['absorption'], 'tracklength'),
    'inv': (('d',), ['inverse-velocity'], 'tracklength'),
    'bt_nu': (('t', 'b', 'd'), ['nu-fission', 'prompt-nu-fission'], 'collision'),
    'bt_del': (('t', 'b', 'd', 'f'), ['delayed-nu-fission'], 'collision'),
    'bt_abs': (('t', 'b', 'd', 'm'), ['absorption'], 'collision')}


def _check_tally(t, axes, scores, est, mesh=None):
    assert [FILTER_AXIS[f['type']] for f in t['filters']] == list(axes)
    assert t['scores'] == scores and t['estimator_expected'] == est and t['mesh'] == mesh
    for f in t['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            assert f['mesh'] == mesh
        elif f['type'] == 'DelayedGroup':
            assert f['bins'] == list(range(1, 7))
        elif f['type'] == 'DelayedGroupBorn':
            assert f['bins'] == list(range(0, 7))
        elif f['type'] == 'LifetimeMoment':
            assert f['order'] == 2


def test_eigen_tally_sets():
    """Card P2: per mesh C2, C1 the MG campaign set with C = 6, the global
    decay tally, a global collision-estimator nu-fission tally (no filter),
    the IFP tallies of tools/tfm_b.py; the 'ifp' set (P3 R2's reference run)
    holds the two IFP tallies only, defined as in 'full' (MT1, MT2, MT3)."""
    s = TM.eigen_mesh_specs()
    full = TM.eigen_tallies(s, 'full')
    assert set(full) == {f'{k}_{x}' for k in s for x in MESH_TALLY_FILTERS} | {
        'decay', 'ifp', 'ifp_dg', 'nu_glob'}
    ids = [t['id'] for t in full.values()]
    assert len(set(ids)) == len(ids)
    for k in s:
        for x, (axes, scores, est) in MESH_TALLY_FILTERS.items():
            t = full[f'{k}_{x}']
            _check_tally(t, axes, scores, est, mesh=k)
            for f in t['filters']:
                if f['type'] in ('MeshBorn', 'Mesh'):
                    assert f['id'] == s[k]['filter_ids'][f['type']]
                    assert f['n_bins'] == s[k]['n_bins']
    _check_tally(full['nu_glob'], (), ['nu-fission'], 'collision')
    assert full['nu_glob']['estimator_xml'] == 'collision'
    _check_tally(full['decay'], ('f',), ['delayed-nu-fission', 'decay-rate'], 'tracklength')
    _check_tally(full['ifp'], (), ['ifp-time-numerator', 'ifp-beta-numerator',
                                   'ifp-denominator'], full['ifp']['estimator_expected'])
    _check_tally(full['ifp_dg'], ('f',), ['ifp-beta-numerator'],
                 full['ifp_dg']['estimator_expected'])
    ifp = TM.eigen_tallies(s, 'ifp')
    assert set(ifp) == {'ifp', 'ifp_dg'}
    assert ifp == {k: full[k] for k in ifp}
    with pytest.raises(ValueError, match='tally set'):
        TM.eigen_tallies(s, 'mesh-only')


def test_budgets_and_limits_are_the_cards():
    """E7: the pilot 1e5 x 30 with 10 inactive, seeds 901 and 902; P3's
    production I + 100 batches with I = 50 inactive (P1 I5 (iii)); E7's 10 h,
    E8's 8e9 B, the 1.5 h tnas cap (MT8)."""
    assert TM.EIGEN_BUDGETS['pilot'] == E7_BUDGET and TM.PILOT_SEEDS == E7_SEEDS
    prod = TM.EIGEN_BUDGETS['production']
    assert TM.P3_INACTIVE == 50
    assert prod == {'particles': 100000, 'batches': TM.P3_INACTIVE + 100,
                    'inactive': TM.P3_INACTIVE}
    assert TM.PRODUCTION_SEEDS == (1, 2, 3, 4, 5)
    assert TM.E7_T3_LIMIT_S == E7_T3_LIMIT_S and TM.E8_RSS_LIMIT == E8_RSS_LIMIT
    assert TM.P2_CAP_S == P2_CAP_S
    assert all(b['inactive'] >= 10 and b['batches'] > b['inactive']
               for b in TM.EIGEN_BUDGETS.values())
    assert TM.RUN_THREADS == '12' and TM.B.IFP_N_GENERATION == 10


# ------------------------------------------------------------------ eigen generate

class _StubTallies:
    def export_to_xml(self, path):
        Path(path).write_text('<tallies/>\n')


def _generate_harness(monkeypatch, tmp: Path, *, build=None, stub_tallies=None,
                      baseline_inactive=None):
    """Stubs for what generate reads from 00runs: the build record (its pins),
    the P1 volume record, the P1 baseline record; and, without openmc, the
    tally objects."""
    monkeypatch.setattr(TM.C, 'build_record_pins', lambda p: dict(
        build or BUILD, build_record={'path': str(p), 'sha256': BUILD_RECORD_SHA}))
    vol = {'path': 'synthetic/volume_record.json', 'sha256': 'a' * 64,
           'npz': {'path': 'synthetic/volumes.npz', 'sha256': 'b' * 64}, 'fueled_tau': 1e-9}
    monkeypatch.setattr(TM, 'load_volume_record', lambda *a, **k: dict(vol, meshes={}))
    if stub_tallies if stub_tallies is not None else not HAVE_OPENMC:
        monkeypatch.setattr(TM, 'build_eigen_tallies', lambda spec: (None, _StubTallies()))
    if baseline_inactive is not None:
        p = tmp / 'baseline_record.json'
        sha = write_json(p, {'verdicts': {'I5_iii_P3_inactive': baseline_inactive}})
        monkeypatch.setattr(TM, 'BASELINE_SHA256', sha)
        return p
    return None


def _gen(out, *args):
    """eigen generate on deck c2; the p7b2 build (the default) takes the stub
    build record, --build necluster takes none (card P3a PA1: a
    --build-record beside it is refused)."""
    br = [] if 'necluster' in args else ['--build-record', str(out.parent / 'build_record.json')]
    return TM.main(['eigen', 'generate', '--deck', str(C2_DECK), '--out-dir', str(out), *br,
                    *args])


def test_generate_pilot_run_directory(tmp_path, monkeypatch):
    """The pilot run directory (seed 901): deck c2's geometry and materials
    byte for byte, settings with the E7 budget, the seed, ifp_n_generation
    10, the entropy mesh D3 and the opt-in line once; the spec of record
    with the meshes, the full tally set, the build of record and the volume
    record."""
    import xml.etree.ElementTree as ET
    _generate_harness(monkeypatch, tmp_path)
    out = tmp_path / 'pilot901'
    assert _gen(out, '--budget', 'pilot', '--seed', '901') == 0
    for n in ('geometry.xml', 'materials.xml'):
        assert (out / n).read_bytes() == (C2_DECK / n).read_bytes()
    root = ET.parse(out / 'settings.xml').getroot()
    got = {t: root.findtext(t) for t in ('particles', 'batches', 'inactive', 'seed',
                                         'ifp_n_generation', 'secondary_birth_inheritance',
                                         'entropy_mesh')}
    assert got == {'particles': '100000', 'batches': '30', 'inactive': '10', 'seed': '901',
                   'ifp_n_generation': '10', 'secondary_birth_inheritance': 'true',
                   'entropy_mesh': '100'}
    assert len(root.findall('secondary_birth_inheritance')) == 1
    mesh = root.find('mesh')
    assert (mesh.findtext('dimension'), mesh.findtext('lower_left'),
            mesh.findtext('upper_right')) == ('16 16 22', '-73.66 -73.66 -25.0',
                                              '73.66 73.66 195.0')
    spec = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
    assert (spec['kind'], spec['phase'], spec['tally_set']) == (
        'msre eigen run spec', 'TFM-MSRE P2', 'full')
    assert spec['of_record'] is True and spec['budget'] == E7_BUDGET
    assert spec['settings']['seed'] == 901 and spec['settings']['ifp_n_generation'] == 10
    assert spec['meshes'] == TM.eigen_mesh_specs()
    assert spec['tallies'] == TM.eigen_tallies(TM.eigen_mesh_specs(), 'full')
    assert spec['expected_build'] == BUILD and spec['build_name'] == 'p7b2'
    assert spec['build_record']['sha256'] == BUILD_RECORD_SHA
    assert spec['volume_record']['fueled_tau'] == 1e-9
    assert spec['inputs_sha256'] == {n: sha256(out / n) for n in TM.P.RUN_INPUTS}
    assert spec['mesh_bin_order'] == CYL_FLAT


@pytest.mark.parametrize('args,of_record', [
    (['--budget', 'pilot', '--seed', '902'], True),
    (['--budget', 'pilot', '--seed', '903'], False),
    (['--budget', 'pilot', '--seed', '901', '--particles', '50000'], False),
    (['--budget', 'pilot', '--seed', '901', '--batches', '31'], False),
    (['--budget', 'pilot', '--seed', '901', '--inactive', '11'], False),
    (['--budget', 'pilot', '--seed', '901', '--tallies', 'ifp'], False),
    (['--budget', 'pilot', '--seed', '901', '--build', 'necluster'], False),
    (['--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp', '--build', 'necluster'], True),
    (['--budget', 'neutrality', '--seed', '1', '--build', 'necluster'], True),
    (['--budget', 'neutrality', '--seed', '1', '--tallies', 'ifp'], False),
    (['--budget', 'neutrality', '--seed', '1'], False),
    (['--budget', 'neutrality', '--seed', '2', '--build', 'necluster'], False)])
def test_generate_of_record(tmp_path, monkeypatch, args, of_record):
    """of_record only at a budget's own values, seeds and tally set (MT8)
    and, since card P3a PA1 (owner, 2026-10-18), on the budget's build of
    record: the pilot on p7b2 (P2's records), the neutrality pair (and the
    production replicas) on necluster only; the 'ifp' set has no meshes and
    no volume record."""
    _generate_harness(monkeypatch, tmp_path, stub_tallies=True)
    out = tmp_path / 'run'
    assert _gen(out, *args) == 0
    spec = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
    assert spec['of_record'] is of_record
    if '--tallies' in args:
        assert spec['tally_set'] == 'ifp' and spec['meshes'] == {}
        assert set(spec['tallies']) == {'ifp', 'ifp_dg'} and spec['volume_record'] is None


@pytest.mark.parametrize('args,why', [
    (['--budget', 'pilot', '--seed', '901', '--inactive', '9'], 'ifp_n_generation'),
    (['--budget', 'pilot', '--seed', '901', '--batches', '10'], 'batches must exceed'),
    (['--budget', 'pilot', '--seed', '901', '--batches', '9'], 'batches must exceed')])
def test_generate_refuses_bad_budgets(tmp_path, monkeypatch, capsys, args, why):
    _generate_harness(monkeypatch, tmp_path, stub_tallies=True)
    out = tmp_path / 'run'
    assert _gen(out, *args) == 2
    assert why in capsys.readouterr().err and not out.exists()


def test_generate_refuses_another_build_and_deck(tmp_path, monkeypatch, capsys):
    _generate_harness(monkeypatch, tmp_path, build=OTHER_BUILD, stub_tallies=True)
    out = tmp_path / 'run'
    assert _gen(out, '--budget', 'pilot', '--seed', '901') == 2
    assert 'not the build of record' in capsys.readouterr().err and not out.exists()
    _generate_harness(monkeypatch, tmp_path, stub_tallies=True)
    deck = tmp_path / 'deck'
    shutil.copytree(C2_DECK, deck)
    (deck / 'settings.xml').write_text((deck / 'settings.xml').read_text() + '\n')
    assert TM.main(['eigen', 'generate', '--deck', str(deck), '--out-dir', str(out),
                    '--budget', 'pilot', '--seed', '901']) == 2
    assert 'not the deck of record' in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize('inactive,ok,build', [(50, True, 'necluster'), (100, False, 'necluster'),
                                               (50, True, 'p7b2'), (100, False, 'p7b2')])
def test_generate_production_reads_p1_inactive(tmp_path, monkeypatch, capsys, inactive, ok,
                                               build):
    """Production budgets take I from P1 I5 (iii): a baseline record giving
    another number of inactive batches is refused (MT8), on either build;
    the production spec is of record on the necluster build only (card P3a
    PA1)."""
    p = _generate_harness(monkeypatch, tmp_path, stub_tallies=True, baseline_inactive=inactive)
    out = tmp_path / 'prod'
    rc = _gen(out, '--budget', 'production', '--seed', '3', '--baseline-record', str(p),
              '--build', build)
    assert rc == (0 if ok else 2), capsys.readouterr().err
    if ok:
        spec = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
        assert spec['baseline_record']['I5_iii_P3_inactive'] == 50
        assert spec['budget']['inactive'] == 50
        assert spec['of_record'] is (build == 'necluster') and spec['build_name'] == build


@needs_openmc
def test_generate_tally_file(tmp_path, monkeypatch):
    """With openmc: tallies.xml holds the two cylindrical meshes with the
    card's grids (as written, read back as doubles), the filters and the 20
    tallies of the full set."""
    import xml.etree.ElementTree as ET
    _generate_harness(monkeypatch, tmp_path, stub_tallies=False)
    out = tmp_path / 'pilot'
    assert _gen(out, '--budget', 'pilot', '--seed', '901') == 0
    root = ET.parse(out / 'tallies.xml').getroot()
    meshes = {m.get('id'): m for m in root.findall('mesh')}
    assert set(meshes) == {'1', '2'}
    for mid, r, z in (('1', C2_R, C2_Z), ('2', C1_R, C1_Z)):
        m = meshes[mid]
        assert m.get('type') == 'cylindrical'
        assert [float(x) for x in m.findtext('r_grid').split()] == r
        assert [float(x) for x in m.findtext('z_grid').split()] == z
        assert [float(x) for x in m.findtext('phi_grid').split()] == [0.0, TWO_PI]
    full = TM.eigen_tallies(TM.eigen_mesh_specs(), 'full')
    tallies = {int(t.get('id')): t for t in root.findall('tally')}
    assert set(tallies) == {t['id'] for t in full.values()}
    for name, t in full.items():
        x = tallies[t['id']]
        assert x.get('name') == name and x.findtext('scores').split() == t['scores']
        assert [int(i) for i in (x.findtext('filters') or '').split()] == [
            f['id'] for f in t['filters']]
        if t['estimator_xml']:
            assert x.findtext('estimator') == t['estimator_xml']


# ------------------------------------------------------------------ eigen run (E1)

def _run_dir(tmp: Path, *, expected=None, budget=None) -> Path:
    d = tmp / 'eig'
    d.mkdir(parents=True)
    for n in TM.P.RUN_INPUTS:
        (d / n).write_text(f'<{n.split(".")[0]}/>\n')
    write_json(d / TM.EIGEN_SPEC_JSON, {
        'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'budget_name': 'pilot',
        'tally_set': 'full', 'of_record': True, 'expected_build': dict(expected or BUILD),
        'budget': dict(budget or E7_BUDGET),
        'inputs_sha256': {n: sha256(d / n) for n in TM.P.RUN_INPUTS}})
    return d


#: what runtime_libraries returns in these tests (ldd stubbed; the real
#: function is tested in tests/test_tfm_msre_p3a.py on a stand-in ldd)
STUB_LIBS = {'executable': '/opt/fake/openmc-p7b/bin/openmc', 'method': 'stub', 'returncode': 0,
             'stderr': None, 'libraries': [{'name': 'libopenmc.so', 'path': '/opt/fake/lib/'
                                            'libopenmc.so', 'resolved': '/opt/fake/lib/'
                                            'libopenmc.so', 'sha256': 'c' * 64}],
             'n_libraries': 1, 'without_path': [], 'not_found': [], 'ok': True}


def _run_harness(tmp, monkeypatch, *, binary=None, xs_sha=XS, omp='12', blas='12',
                 expected=None, pf_pass=True, extra=(), exe='/opt/fake/openmc-p7b/bin/openmc',
                 mutate=None, site=('--site', 'tnas')):
    """eigen run with stub binaries: what B.binary_provenance would hash
    (executable, libopenmc, printed commit) and the cross-section index the
    environment names; the runtime libraries (ldd), preflight, the data-file
    hashes and the OpenMC run itself stubbed and recorded. Since card P3a
    (PA2) --site is required: these P2 tests run at the site tnas."""
    d = _run_dir(tmp, expected=expected)
    if mutate:
        mutate(d)
    calls = {'preflight': 0, 'run': 0}
    monkeypatch.setenv('OMP_NUM_THREADS', omp)
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', blas)
    monkeypatch.setattr(TM.C.B, 'binary_provenance', lambda b: binary_record(binary))
    monkeypatch.setattr(TM.C.P, 'cross_section_library', lambda path, run_dir=None: {
        'path': '/opt/fake/cross_sections.xml', 'resolved': '/opt/fake/cross_sections.xml',
        'sha256': xs_sha})
    monkeypatch.setattr(TM, 'runtime_libraries', lambda exe: copy.deepcopy(STUB_LIBS))

    def pf(*a, **k):
        calls['preflight'] += 1
        return {'pass': pf_pass, 'ci_job': False}
    monkeypatch.setattr(TM, 'preflight', pf)
    monkeypatch.setattr(TM, 'data_files_hash', lambda *a: {'files_sha256': {}})
    monkeypatch.setattr(TM.B, 'run', lambda *a, **k: calls.__setitem__('run', calls['run'] + 1))
    rc = TM.main(['eigen', 'run', '--run-dir', str(d), '--openmc-binary', exe,
                  '--preflight-wait-s', '0', *site, *extra])
    rec = json.loads((d / TM.EIGEN_RUN_JSON).read_text()) if (
        d / TM.EIGEN_RUN_JSON).is_file() else None
    return rc, calls, rec, sorted(d.glob('refused-*.json')), d


def test_run_on_the_build_of_record(tmp_path, monkeypatch):
    """The stub build of record, its library and 12 threads pass the pre-run
    check; the run is started once after the preflight and recorded."""
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch)
    assert rc == 0 and calls == {'preflight': 1, 'run': 1} and refused == []
    chk = rec['prerun_check']
    # card P3a PA2: the key build_of_record keeps {name, expected, equal}; a spec
    # without build_name is the p7b2 build (the P2 specs)
    assert chk['pass'] and chk['build_of_record'] == {'name': 'p7b2', 'expected': BUILD,
                                                      'equal': True}
    assert chk['cross_sections_expected_sha256'] == XS and rec['error'] is None
    assert (rec['kind'], rec['phase']) == ('msre eigen run record', 'TFM-MSRE P2')
    assert (rec['site'], rec['site_label'], rec['build_name']) == ('tnas', 'tnas', 'p7b2')
    assert rec['runtime_libraries'] == STUB_LIBS


@pytest.mark.parametrize('what', ['executable', 'libopenmc', 'commit', 'cross sections',
                                  'OMP threads', 'OpenBLAS threads', 'relative path'])
def test_run_refuses_another_build_library_or_threads(tmp_path, monkeypatch, capsys, what):
    """E1 (stubs): another executable, libopenmc or printed commit, another
    cross-section library, threads other than 12, or a relative executable
    path: exit 2 before the preflight and the run, no run record (MT6,
    MT7)."""
    kw = {'executable': {'binary': {'executable_sha256': 'e' * 64}},
          'libopenmc': {'binary': {'libopenmc_sha256': '1' * 64}},
          'commit': {'binary': {'commit_hash_printed': '0' * 40}},
          'cross sections': {'xs_sha': 'f' * 64},
          'OMP threads': {'omp': '6'}, 'OpenBLAS threads': {'blas': '6'},
          'relative path': {'exe': 'openmc'}}[what]
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch, **kw)
    assert rc == 2 and calls == {'preflight': 0, 'run': 0} and rec is None and refused == []
    capsys.readouterr()


def test_run_refuses_a_spec_naming_another_build(tmp_path, monkeypatch, capsys):
    """A spec that names another build, run with that build: the pre-run
    check against the spec alone would pass; the tool still refuses it
    (a named build only, here the spec's default p7b2; MT5; card P3a PA2)."""
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch, binary=OTHER_BUILD,
                                              expected=OTHER_BUILD)
    assert rc == 2 and calls == {'preflight': 0, 'run': 0} and rec is None
    assert "not the named build 'p7b2'" in capsys.readouterr().err


def test_run_refusals_before_the_binary(tmp_path, monkeypatch, capsys):
    """Changed inputs and an existing run record (append-only) are refused."""
    def touch_inputs(d):
        (d / 'tallies.xml').write_text('<tallies changed="1"/>\n')
    rc, calls, *_ = _run_harness(tmp_path / 'a', monkeypatch, mutate=touch_inputs)
    assert rc == 2 and calls['run'] == 0
    rc, calls, *_ = _run_harness(tmp_path / 'b', monkeypatch, mutate=lambda d: write_json(
        d / TM.EIGEN_RUN_JSON, {}))
    assert rc == 2 and calls['run'] == 0
    capsys.readouterr()


def test_run_preflight_not_clear_is_exit_3(tmp_path, monkeypatch, capsys):
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch, pf_pass=False)
    assert rc == 3 and calls == {'preflight': 1, 'run': 0} and len(refused) == 1
    assert json.loads(refused[0].read_text())['refused'] == 'preflight'
    capsys.readouterr()


def _rates_dir(tmp: Path, rates=(12000.0, 3500.0)) -> Path:
    d = tmp / 'earlier'
    d.mkdir(parents=True)
    (d / TM.B.RUN_LOG).write_text(
        f' Calculation Rate (inactive)   =  {rates[0]} particles/second\n'
        f' Calculation Rate (active)     =  {rates[1]} particles/second\n')
    return d


@pytest.mark.parametrize('prior,cap,ok', [(0.0, 1000.0, True), (500.0, 1000.0, False),
                                          (5000.0, 5400.0, False), (0.0, 5400.0, True)])
def test_run_cap_gate(tmp_path, monkeypatch, capsys, prior, cap, ok):
    """The cap gate: not started (exit 3, a refusal record, no preflight and
    no run) when the site's worker time so far (here tnas, card P3a PA2)
    plus this run's projection from an earlier run's rates exceeds the cap;
    the projection is the inactive histories at the inactive rate plus the
    active ones at the active rate (MT19)."""
    earlier = _rates_dir(tmp_path)
    want = 1e5 * 10 / 12000.0 + 1e5 * 20 / 3500.0          # 654.76 s for the pilot budget
    rc, calls, rec, refused, d = _run_harness(
        tmp_path, monkeypatch, extra=['--cap-s', str(cap), '--prior-wall-s', str(prior),
                                      '--project-from', str(earlier)])
    if ok:
        assert rc == 0 and calls == {'preflight': 1, 'run': 1}
        g = rec['cap_gate']
    else:
        assert rc == 3 and calls == {'preflight': 0, 'run': 0} and len(refused) == 1
        g = json.loads(refused[0].read_text())['cap_gate']
        assert json.loads(refused[0].read_text())['refused'] == 'cap gate'
    assert math.isclose(g['projection_s'], want, rel_tol=1e-14)
    assert g['pass'] is ok and (prior + want <= cap) is ok
    assert g['site'] == 'tnas' and 'the tnas worker time' in g['rule']
    capsys.readouterr()


# ------------------------------------------------------------------ the tool's E3 function

def _tool_ident(arrays):
    meshes, _, _ = model()
    return TM.identities(arrays, {k: M.descriptor() for k, M in meshes.items()})


def test_tool_identities_on_the_model():
    """tools/tfm_msre.identities on the model: all four pass; (a) is the
    model's offset, (d)'s counts are 0 but for the track-length rows, judged
    by magnitude (1.3e-15 of max|array|)."""
    _, _, a = model()
    r = _tool_ident(a)
    assert r['pass'] == {'a': True, 'b': True, 'c': True, 'd': True, 'all': True}
    assert all(abs(v - GLOBAL_REL) <= 1e-15 for v in r['a'].values())
    assert abs(r['d_tracklength']['C2.nu_fission_tl'] - TL_OUTSIDE) <= 1e-17
    assert r['max']['d'] == 0 and r['limits']['d_tracklength'] == E3_TL_RTOL
    assert r['d_groups']['dest_rows_tracklength'] > 0
    assert r['d_groups']['births'] == r['d_groups']['born_columns'] == 0
    assert r['d_groups']['dest_rows_collision'] == 0
    assert set(r['b']) == {f'C1_in_C2.{s}' for s in STEMS}


def _mutated(fn, coarse_from_fine=False):
    """Model arrays after fn; with coarse_from_fine, every C1 tally then
    aggregated again from C2 (a change in C2 alone reaches (c)/(d), not (b))."""
    _, _, a = model()
    a = {k: np.array(v, copy=True) for k, v in a.items()}
    fn(a)
    if coarse_from_fine:
        F, Cc = mesh_pair()
        nm = own_nesting(F, Cc)
        for stem, ax in STEMS.items():
            a[f'C1_{stem}_mean'] = aggregate(a[f'C2_{stem}_mean'],
                                             [i for i, x in enumerate(ax) if x in 'db'], nm,
                                             Cc.n)
    return a


@pytest.mark.parametrize('case,fails', [
    ('a global 1e-10', 'a'), ('b C1 absorption', 'b'), ('b C1 inverse velocity', 'b'),
    ('b C1 bt_delayed', 'b'), ('c bt_nu', 'c'), ('c bt_prompt', 'c'),
    ('d birth fraction', 'd'), ('d bt birth fraction', 'd'), ('d absorption born column', 'd'),
    ('d bt_absorption born column', 'd'), ('d tl born column', 'd'),
    ('d collision dest row', 'd'), ('d delayed dest row', 'd'), ('d tl rows 1e-9', 'd'),
    ('d tl rows next above 1e-12', 'd'), ('d tl rows at 1e-12', None), ('d tl rows 1e-13', None)])
def test_tool_identities_refusals(case, fails):
    """The tool's E3 function fails exactly the identity a mutation breaks:
    (a) at 1e-10, (b) per array, (c) for bt_nu_fission and for
    bt_prompt_nu_fission, (d) births, born columns of any MeshBorn array
    (absorption and track-length included), collision dest rows at 1e-15,
    track-length rows above 1e-12 of max|array| (limit inclusive) (MT12,
    MT21)."""
    o, i = outside('C2')[0], inside('C2')[0]
    oc, ic = outside('C1')[0], inside('C1')[0]

    def f(a):
        if case == 'a global 1e-10':
            a['nu_fission_global_mean'] = a['nu_fission_global_mean'] * (1 + 1e-10)
        elif case.startswith('b C1'):
            stem = {'absorption': 'absorption', 'inverse velocity': 'inverse_velocity',
                    'bt_delayed': 'bt_delayed_nu_fission'}[case[5:]]
            x = a[f'C1_{stem}_mean']
            idx = tuple(ic if ax in 'db' else 0 for ax in STEMS[stem])
            x[idx] += 1e-10 * np.abs(x).max()
        elif case == 'c bt_nu':
            a['C2_bt_nu_fission_mean'][0, i, i] += 1e-10 * a['C2_nu_fission_mom_mean'][0].max()
        elif case == 'c bt_prompt':
            a['C2_bt_prompt_nu_fission_mean'][0, i, i] += 1e-10 * a[
                'C2_prompt_nu_fission_mom_mean'][0].max()
        elif case == 'd birth fraction':
            a['C2_birth_fraction'][o] = 1e-16
        elif case == 'd bt birth fraction':
            a['C2_bt_birth_fraction'][3, o] = 1e-16
        elif case == 'd absorption born column':
            a['C2_absorption_mean'][i, o] = 1e-15 * a['C2_absorption_mean'].max()
        elif case == 'd bt_absorption born column':
            a['C2_bt_absorption_mom_mean'][2, 1, i, o] = 1e-15
        elif case == 'd tl born column':
            a['C2_nu_fission_tl_mean'][i, o] = 1e-15 * a['C2_nu_fission_tl_mean'].max()
        elif case == 'd collision dest row':
            a['C2_nu_fission_mom_mean'][2, o, i] = 1e-15 * a['C2_nu_fission_mom_mean'].max()
        elif case == 'd delayed dest row':
            a['C2_bt_delayed_nu_fission_mean'][4, o, i, 5] = 1e-15
        else:
            x, _ = _tl_with_max_one(a)
            v = {'d tl rows 1e-9': 1e-9, 'd tl rows next above 1e-12': float(
                np.nextafter(1e-12, 1.0)), 'd tl rows at 1e-12': 1e-12,
                'd tl rows 1e-13': 1e-13}[case]
            x[o, i] = v
            a['C2_nu_fission_tl_mean'] = x
    r = _tool_ident(_mutated(f, coarse_from_fine=not case.startswith(('a ', 'b '))))
    for k in 'abcd':
        assert r['pass'][k] is (k != fails), (case, k, r['pass'])
    assert r['pass']['all'] is (fails is None)


def test_tool_identities_use_absmax_denominators():
    """(b) and (c) relative to max|reference| (MT13): with every tallied
    array negated (the identities hold as before) and 1e-10 discrepancies,
    abs-max ratios fail. The inverse velocity has no zero entry, so a signed
    maximum there is negative and its ratio would pass; the production
    arrays hold zeros (the salt-free bins), where a signed maximum is 0."""
    def f(a):
        for k in list(a):
            if any(k == f'{m}_{s}_mean' for m in ('C1', 'C2') for s in STEMS):
                a[k] = -a[k]
        a['nu_fission_global_mean'] = -a['nu_fission_global_mean']
        i = inside('C2')[0]
        a['C2_bt_nu_fission_mean'][0, i, i] -= 1e-10 * np.abs(
            a['C2_nu_fission_mom_mean'][0]).max()
        inv = a['C1_inverse_velocity_mean']
        assert np.all(inv < 0)
        inv[0] -= 1e-10 * np.abs(inv).max()
    r = _tool_ident(_mutated(f))
    assert r['pass']['b'] is False and r['b']['C1_in_C2.inverse_velocity'] > E3_RTOL
    assert all(v <= 1e-15 for k, v in r['b'].items() if k != 'C1_in_C2.inverse_velocity'
               and k != 'C1_in_C2.bt_nu_fission' and k != 'C1_in_C2.nu_fission_mom')
    assert r['pass']['c'] is False and r['c']['C2.bt_nu_fission'] > E3_RTOL
    assert r['pass']['a'] is True


# ------------------------------------------------------------------ eigen export

def test_tool_export_is_accepted_by_the_validator(tmp_path, monkeypatch, capsys):
    """The tool's export of the raw tallies opens with no refusal and no
    warning (h5 copy compared when h5py is present: E4), its identities
    pass, and two seeds form a replica set through the CLI (E2)."""
    runs = [ToolRun(tmp_path, monkeypatch, seed=s) for s in (901, 902)]
    for r in runs:
        assert r.export() == 0, capsys.readouterr().err
    for r in runs:
        ds = tfm.open_artifact(r.out, compare_h5=HAVE_H5PY)
        assert not ds.checks.refused and not ds.checks.warnings, ds.checks.to_dict()
        assert ds.provenance['chain_verified'] is True
        m = json.loads((r.out / 'manifest.json').read_text())
        assert m['identities']['pass'] == {'a': True, 'b': True, 'c': True, 'd': True,
                                           'all': True}
        if HAVE_H5PY:
            assert ds.checks.status('npz_equals_h5') == 'pass'
            assert m['round_trip']['h5_max_abs_diff'] == 0.0
    out = tmp_path / 'cli'
    assert V.main([str(r.out) for r in runs] + ['--replica-set', '--output-dir', str(out)]) == 0
    capsys.readouterr()


@needs_h5py
def test_tool_export_npz_equals_h5(tmp_path, monkeypatch, capsys):
    """E4: every key of the h5 copy equals the npz bitwise (dtype, shape,
    values)."""
    import h5py
    r = ToolRun(tmp_path, monkeypatch)
    assert r.export() == 0, capsys.readouterr().err
    a = load_npz(r.out / 'tfm_msre_matrices.npz')
    with h5py.File(r.out / 'tfm_msre_matrices.h5', 'r') as f:
        assert set(f) == set(a)
        for k, v in a.items():
            h = f[k][()]
            assert np.asarray(h).dtype == v.dtype and np.array_equal(h, v), k


@pytest.mark.parametrize('what,why', [
    ('opt-in missing', 'secondary_birth_inheritance'), ('opt-in off', 'secondary_birth'),
    ('other binary', 'not the build of record'), ('other cross sections', 'library of record'),
    ('volume record other', 'differs from the one the spec names'),
    ('reader disagree', 'readers disagree'), ('seed differs', 'seed differs'),
    ('ifp tally set', 'not exported'), ('energy mode', 'energy mode')])
def test_tool_export_refusals(tmp_path, monkeypatch, capsys, what, why):
    """eigen export refuses (exit 2, nothing exported): the statepoint opt-in
    attribute missing or off (MT11), another run binary, another library,
    a volume record other than the spec's, readers disagreeing beyond
    1e-12, a seed or energy mode other than the spec's, the IFP-only run."""
    kw = {'opt-in missing': {'opt_in': None}, 'opt-in off': {'opt_in': 0},
          'other binary': {'binary': OTHER_BUILD}, 'other cross sections': {'xs': 'f' * 64}}
    r = ToolRun(tmp_path, monkeypatch, **kw.get(what, {}))
    if what == 'volume record other':
        sp = json.loads((r.run / TM.EIGEN_SPEC_JSON).read_text())
        sp['volume_record']['sha256'] = '0' * 64
        write_json(r.run / TM.EIGEN_SPEC_JSON, sp)
    elif what == 'reader disagree':
        r.reader['C2_nu_mom'] = 1e-9
    elif what == 'seed differs':
        r.meta['seed'] = 902
    elif what == 'energy mode':
        r.meta['energy_mode'] = 'multi-group'
    elif what == 'ifp tally set':
        sp = json.loads((r.run / TM.EIGEN_SPEC_JSON).read_text())
        sp['tally_set'] = 'ifp'
        write_json(r.run / TM.EIGEN_SPEC_JSON, sp)
    assert r.export() == 2
    assert why in capsys.readouterr().err
    assert not (r.out / 'manifest.json').exists()


@pytest.mark.parametrize('factor,fueled', [(1.0, 0), (0.5, 0), (1.0000001, 1)])
def test_volume_record_loader_at_the_fueled_threshold(tmp_path, monkeypatch, capsys, factor,
                                                      fueled):
    """The export takes the fueled bins from the P1 volume record: V11 >
    1e-9 V_bin, so a bin with 0 < V11 <= 1e-9 V_bin is not fueled (MT9:
    V11 > 0 would make it fueled), and the export (production there 0)
    still validates."""
    meshes, _, a = model()
    salt = {k: a[f'{k}_salt_volume_cm3'].copy() for k in meshes}
    o = outside('C2')[0]
    salt['C2'][o] = FUELED_TAU * a['C2_bin_volume_cm3'][o] * factor
    a['C2_salt_volume_cm3'] = salt['C2']
    a['C2_fueled_bins'] = (salt['C2'] > FUELED_TAU * a['C2_bin_volume_cm3']).astype(np.int8)
    assert a['C2_fueled_bins'][o] == fueled
    r = ToolRun(tmp_path, monkeypatch, arrays=a, volume_salt=salt)
    vol = TM.load_volume_record(r.vol, r.desc)
    assert vol['meshes']['C2']['fueled_bins'][o] == fueled
    assert vol['meshes']['C2']['fueled_bins'].dtype == np.int8
    assert r.export() == 0, capsys.readouterr().err
    got = load_npz(r.out / 'tfm_msre_matrices.npz')
    assert got['C2_fueled_bins'][o] == fueled
    assert not tfm.open_artifact(r.out).checks.refused


def test_volume_record_loader_refusals(tmp_path, monkeypatch):
    """The volume record of record only (its sha256 pinned), its mesh edges
    the mesh's, its fueled mask V11 > 1e-9 V_bin."""
    meshes, _, a = model()
    r = ToolRun(tmp_path, monkeypatch)
    monkeypatch.setattr(TM, 'VOLUME_PINS', {TM.VOLUME_JSON: '0' * 64, TM.VOLUME_NPZ: '0' * 64})
    with pytest.raises(ValueError, match='not the volume record of record'):
        TM.load_volume_record(r.vol, r.desc)
    other = {k: dict(v) for k, v in r.desc.items()}
    other['C1'] = dict(other['C1'], z_edges=[-1.0, 0.0, 2.0])
    d2 = write_volume_record(tmp_path / 'v2', meshes, a, monkeypatch)
    with pytest.raises(ValueError, match='differs from the mesh'):
        TM.load_volume_record(d2, other)
    z = load_npz(d2 / TM.VOLUME_NPZ)
    z['C2_fueled'] = z['C2_fueled'].copy()
    z['C2_fueled'][outside('C2')[0]] = True
    np.savez(d2 / TM.VOLUME_NPZ, **z)
    monkeypatch.setattr(TM, 'VOLUME_PINS', {TM.VOLUME_JSON: sha256(d2 / TM.VOLUME_JSON),
                                            TM.VOLUME_NPZ: sha256(d2 / TM.VOLUME_NPZ)})
    with pytest.raises(ValueError, match='fueled differs'):
        TM.load_volume_record(d2, r.desc)


# ------------------------------------------------------------------ eigen analyze

def test_replica_record_on_the_synthetic_export(tmp_path):
    """replica_record (tools/tfm_b_p3 and msrnoise.tfm unchanged) on a
    synthetic export: the IFP parameters as the card's definitions (beta =
    beta numerator / denominator, Lambda = time numerator / (denominator k),
    families by the IFP family split), the decay constants, the P3
    parameters of both meshes and all three groupings, the fueled-bin
    count; the analysis views read the delayed moments from
    delayed_nu_fission_mom (MT17)."""
    e = make_export(tmp_path)
    ds = e.open()
    a = e.arrays
    r = TM.replica_record(ds, BUDGET['n_particles'] * BUDGET['n_realizations'])
    den, num = float(a['ifp_denom_mean']), float(a['ifp_beta_num_mean'])
    assert r['beta_IFP'] == num / den
    assert r['lambda_IFP_s'] == float(a['ifp_time_num_mean']) / (den * KEFF[0])
    fam = a['ifp_beta_num_by_family_mean']
    assert np.allclose(r['beta_IFP_by_family'], num / den * fam / fam.sum(), rtol=1e-15,
                       atol=0)
    assert np.allclose(r['decay_constants_per_s'], FAM_LAMBDA, rtol=1e-15, atol=0)
    assert r['k_combined'] == KEFF[0] and r['seed'] == 901
    assert r['export_manifest_sha256'] == sha256(e.manifest)
    for k, nf in (('C2', 18), ('C1', 4)):
        assert set(r['resolved'][k]) >= {'pooled', 'family', 'blind'}
        for g in ('pooled', 'family', 'blind'):
            q = r['resolved'][k][g]
            assert all(math.isfinite(q[x]) for x in ('beta', 'lambda_s', 'k'))
            assert abs(q['k'] / K_MODEL - 1) < 1e-3          # rank-one model: k = K_MODEL
        assert r['delayed_born_births_per_fueled_bin'][k]['n_fueled'] == nf
    view = TM._view(TM._export_arrays(ds, ['C2']), 'C2_')
    assert set(view) == {'bt_nu_fission_mean', 'bt_nu_fission_std',
                         'bt_delayed_nu_fission_mean', 'nu_fission_mom_mean',
                         'delayed_nu_fission_mom_mean'}
    for k, v in view.items():
        assert np.array_equal(v, a[f'C2_{k}']), k
    assert view['delayed_nu_fission_mom_mean'].shape == (3, 24, 24, 6)


def _stub_record(ds, values: dict) -> dict:
    """A replica record with controlled parameters (per seed)."""
    v = values[ds.seed]
    res = {}
    for k in ('C2', 'C1'):
        res[k] = {g: {'beta': v[f'beta_{k}'], 'lambda_s': v[f'lambda_{k}'], 'k': 0.99,
                      'k_over_sum_production_minus_1': 0.0,
                      'importance_ratio_delayed_over_prompt': 0.97,
                      'beta_by_family': list(v[f'beta_{k}'] * FAM_BETA / FAM_BETA.sum())}
                  for g in ('pooled', 'family', 'blind')}
    return {'seed': ds.seed, 'export': str(Path(ds.root).resolve()),
            'export_manifest_sha256': ds.manifest_sha256,
            'statepoint_sha256': ds.statepoint_sha256, 'k_combined': 0.9911,
            'k_combined_std': 8e-4, 'lambda_IFP_s': v['lambda_IFP'], 'beta_IFP': v['beta_IFP'],
            'beta_IFP_by_family': list(v['beta_IFP'] * FAM_BETA / FAM_BETA.sum()),
            'resolved': res, 'column_statistics': {}, 'delayed_born_births_per_fueled_bin': {},
            'budget': ds.provenance.get('budget'), 'wp5_C2': {'k_p': v['k_p']}}


def _stats(x):
    x = np.asarray(x, dtype=float)
    sd = float(np.std(x, ddof=1))
    return float(x.mean()), sd, sd / math.sqrt(x.size)


def _values(z_beta, z_lambda, refine, kp=(0.9846, 0.9850)):
    """Two replicas whose R3 z (on standard errors) is z_beta, R4's z_lambda,
    and Lambda_C2/Lambda_C1 = refine."""
    bI, lI = (0.00650, 0.00660), (3.20e-4, 3.22e-4)
    hb, hl = 5e-5, 1e-6                  # replica half-spreads of the TFM values
    sb = math.hypot(_stats(bI)[2], hb)   # se(TFM) = h for two values h apart from the mean
    sl = math.hypot(_stats(lI)[2], hl)
    mb = _stats(bI)[0] + z_beta * sb
    ml = _stats(lI)[0] + z_lambda * sl
    out = {}
    for i, seed in enumerate((901, 902)):
        sgn = -1 if i == 0 else 1
        out[seed] = {'beta_IFP': bI[i], 'lambda_IFP': lI[i], 'beta_C2': mb + sgn * hb,
                     'beta_C1': mb + sgn * hb, 'lambda_C2': ml + sgn * hl,
                     'lambda_C1': (ml + sgn * hl) / refine, 'k_p': kp[i]}
    return out


#: P1 I5 of the baseline record (card addendum 2026-10-18, Z8; tnas, P7b2):
#: k_combined (mean, sd), IFP beta_eff and Lambda_eff [s] with their
#: first-order sd, as the stand-in record holds them (XB1, XB2 read them
#: since card P3a PA6)
I5_CARD = {'k_combined': [0.99136147, 1.5363e-4], 'beta_eff': 0.0068828,
           'lambda_eff_s': 3.21822e-4,
           'ifp_sd_first_order': {'beta_eff': 6.04e-5, 'lambda_eff_s': 2.00e-7}}


def stub_baseline_record(i6_k_p, i5=None, build=None) -> dict:
    """A stand-in P1 baseline record: I6's prompt k (mean, sd) and the I5
    values (default I5_CARD), both with the P7b2 build in their pins."""
    pins = {'build': {'got': dict(build or BUILD), 'equal': True}}
    return {'I6': {'k_p': list(i6_k_p), 'values': {'pins': pins}},
            'I5': {'values': dict(copy.deepcopy(i5 or I5_CARD), pins=pins)}}


def _analyze(tmp, monkeypatch, values, *, neutrality=True, baseline=None, out='gates'):
    exps = [make_export(tmp, seed=s) for s in (901, 902)]
    monkeypatch.setattr(TM, 'replica_record', lambda ds, n: _stub_record(ds, values))
    monkeypatch.setattr(TM.C, 'build_record_pins', lambda p: dict(
        BUILD, build_record={'path': str(Path(tmp) / 'no_build_record.json'),
                             'sha256': BUILD_RECORD_SHA}))

    def neut(a, b, replica_builds):
        rb = [{'executable_sha256': BUILD['executable_sha256'],
               'libopenmc_sha256': BUILD['libopenmc_sha256'],
               'commit_printed': BUILD['commit_hash_printed'], 'what': w}
              for w in ('a', 'b', *[x['export'] for x in replica_builds])]
        return {'pass': True, 'replica_builds': rb, 'reference_statepoint_sha256': 'r' * 64,
                'relative_differences': {'k_combined': 0.0}, 'of_record': False}
    monkeypatch.setattr(TM, 'neutrality_gate', neut)
    argv = ['eigen', 'analyze', *[str(e.root) for e in exps], '--out-dir', str(tmp / out)]
    if neutrality:
        argv += ['--neutrality', str(tmp / 'run_a'), str(tmp / 'run_b')]
    if baseline is not None:
        p = Path(tmp) / 'baseline_record.json'
        sha = write_json(p, stub_baseline_record(i6_k_p=baseline))
        monkeypatch.setattr(TM, 'BASELINE_SHA256', sha)
        argv += ['--baseline-record', str(p)]
    rc = TM.main(argv)
    d = tmp / out
    gates = json.loads((d / 'analysis' / 'gates.json').read_text()) if rc == 0 else None
    return rc, d, gates, exps


@pytest.mark.parametrize('z', [1.0, 2.5])
def test_analyze_r3_r4_z_on_standard_errors(tmp_path, monkeypatch, capsys, z):
    """P3 R3 and R4 (card P2 'the gates of P3'): z = |mean_TFM - mean_IFP| /
    sqrt(se_TFM^2 + se_IFP^2), se = sd/sqrt(R), pass iff z <= 2; at z = 2.5
    on standard errors the gate fails (on standard deviations it would be
    1.77 and pass: MT14)."""
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(z, z, 1.004))
    assert rc == 0, capsys.readouterr().err
    vals = _values(z, z, 1.004)
    for gate, key, ifp in (('R3_beta', 'beta_C2', 'beta_IFP'),
                           ('R4_lambda', 'lambda_C2', 'lambda_IFP')):
        mt, _, st = _stats([vals[s][key] for s in (901, 902)])
        mi, _, si = _stats([vals[s][ifp] for s in (901, 902)])
        want = abs(mt - mi) / math.hypot(st, si)
        assert math.isclose(want, z, rel_tol=1e-9)
        assert math.isclose(g[gate]['z_abs'], want, rel_tol=1e-12)
        assert g[gate]['pass'] is (z <= 2.0)
        assert (g[gate]['mesh'], g[gate]['grouping']) == ('C2', 'pooled')
    m = json.loads((d / 'manifest.json').read_text())
    assert m['gate_summary']['R3_beta'] is (z <= 2.0)
    capsys.readouterr()


@pytest.mark.parametrize('refine,ok', [(1.004, True), (1.05, False), (0.95, False)])
def test_analyze_r4_refinement_limit(tmp_path, monkeypatch, capsys, refine, ok):
    """P3 R4: |Lambda_TFM(C2)/Lambda_TFM(C1) - 1| <= 1 % (replica means); 5 %
    fails (a 10 % limit would pass it: MT14)."""
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, refine))
    assert rc == 0
    vals = _values(1.0, 1.0, refine)
    c2 = _stats([vals[s]['lambda_C2'] for s in (901, 902)])[0]
    c1 = _stats([vals[s]['lambda_C1'] for s in (901, 902)])[0]
    want = abs(c2 / c1 - 1)
    r = g['R4_refinement']
    assert math.isclose(r['value'], want, rel_tol=1e-12) and r['limit'] == 0.01
    assert r['pass'] is ok
    capsys.readouterr()


@pytest.mark.parametrize('kp_i6,consistent', [(0.9842, True), (0.9838, False)])
def test_analyze_r6_bound_is_the_max(tmp_path, monkeypatch, capsys, kp_i6, consistent):
    """P3 R6 (reported): |k_p,TFM - k_p,I6| <= max(3 sd_comb, 3e-4), sd_comb =
    sqrt(se_TFM^2 + sd_I6^2): here 3 sd_comb = 8.9e-4, so a difference of
    6e-4 is consistent (a min(...) bound of 3e-4 would not: MT15) and 1e-3
    is not."""
    sd_i6 = 2.2e-4
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004),
                           baseline=(kp_i6, sd_i6))
    assert rc == 0, capsys.readouterr().err
    m, _, se = _stats([0.9846, 0.9850])
    sd_comb = math.hypot(se, sd_i6)
    bound = max(3 * sd_comb, 3e-4)
    r = g['R6_prompt_k']
    assert math.isclose(r['sd_comb'], sd_comb, rel_tol=1e-12)
    assert math.isclose(r['bound'], bound, rel_tol=1e-12) and bound > 3e-4
    assert math.isclose(r['difference'], m - kp_i6, rel_tol=1e-9)
    assert (r['reading'] == 'consistent') is consistent and r['pass'] is None
    assert (abs(m - kp_i6) <= bound) is consistent
    capsys.readouterr()


def test_analyze_gate_record_is_accepted(tmp_path, monkeypatch, capsys):
    """With R2 passing and R3/R4 within their limits, the gate record
    (analysis/{analysis.json, analysis.md, gates.json} + manifest.json, kind
    msre_gates_v1, phase TFM-MSRE P3) is accepted by validate.load_gate_record
    against its sha256; it pins the replica exports by their manifests'
    sha256 and covers the build of record (MT18). The record is a trial
    (pilot budgets, a smoke neutrality pair: of_record false), accepted
    with the warning gate_record_of_record (REV-1c768df-01) beside the
    build record's (not on disk)."""
    rc, d, g, exps = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004))
    assert rc == 0, capsys.readouterr().err
    m = json.loads((d / 'manifest.json').read_text())
    assert (m['kind'], m['phase']) == (GATES_KIND, GATES_PHASE)
    assert set(m['results']) == {'analysis.json', 'analysis.md', 'gates.json'}
    assert m['inputs']['exports'] == {str(e.root.resolve()): sha256(e.manifest) for e in exps}
    # card P3a PA6: the summary gains XB1_k_vs_I5 (not evaluated without a
    # baseline record: None, which a p7b2 record does not require)
    assert m['gate_summary'] == {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True,
                                 'R4_refinement': True, 'R5_k': None, 'R6_prompt_k': None,
                                 'XB1_k_vs_I5': None}
    assert m['of_record'] is False
    assert m['build'] == {'name': 'p7b2', 'executable_sha256': BUILD['executable_sha256'],
                          'libopenmc_sha256': BUILD['libopenmc_sha256'],
                          'commit_printed': BUILD['commit_hash_printed']}
    gr = V.load_gate_record(d, sha256(d / 'manifest.json'))
    assert (gr.kind, gr.phase) == (GATES_KIND, GATES_PHASE)
    assert gr.pinned_artifacts == {sha256(e.manifest): str(e.root.resolve()) for e in exps}
    assert gr.covers_build((BUILD['libopenmc_sha256'], BUILD['commit_hash_printed']))
    assert all(gr.pins(e.open()) for e in exps)
    assert gr.record.refusals == []
    assert gr.record.warnings == ['gate_record_build_record', 'gate_record_of_record']
    chk = gr.record.checks['gate_record_of_record']
    assert chk['status'] == 'warn' and chk['refusal'] is False
    assert chk['values'] == {'of_record': False}
    assert gr.record.subject['of_record'] is False
    capsys.readouterr()


def test_analyze_without_r2_is_not_a_passing_gate_record(tmp_path, monkeypatch, capsys):
    """Without the neutrality pair, R2 is not evaluated: the record is
    written (exit 0) but refused as a gate record (R2 is required)."""
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004), neutrality=False)
    assert rc == 0 and g['R2_neutrality']['pass'] is None
    with pytest.raises(tfm.TFMDataError, match='gate_record_pass'):
        V.load_gate_record(d, sha256(d / 'manifest.json'))
    capsys.readouterr()


@pytest.mark.parametrize('values,gate', [(_values(2.5, 1.0, 1.004), 'R3_beta'),
                                         (_values(1.0, 2.5, 1.004), 'R4_lambda'),
                                         (_values(1.0, 1.0, 1.05), 'R4_refinement')])
def test_analyze_failed_gate_refuses_the_record(tmp_path, monkeypatch, capsys, values, gate):
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, values)
    assert rc == 0 and g[gate]['pass'] is False
    with pytest.raises(tfm.TFMDataError, match='gate_record_pass'):
        V.load_gate_record(d, sha256(d / 'manifest.json'))
    capsys.readouterr()


# ------------------------------------------------------------------ the gate record

def _edit_gate_record(d: Path, man=None, gates=None, analysis=None, relink=True) -> str:
    """Edit a gate record's result files and manifest; re-record the result
    sha256 (relink) and return the manifest's new sha256 (its pin)."""
    for name, fn in (('gates.json', gates), ('analysis.json', analysis)):
        if fn is not None:
            p = d / 'analysis' / name
            obj = json.loads(p.read_text())
            fn(obj)
            write_json(p, obj)
    m = json.loads((d / 'manifest.json').read_text())
    if relink:
        for n in list(m['results']):
            if (d / 'analysis' / n).is_file():
                m['results'][n] = sha256(d / 'analysis' / n)
    if man is not None:
        man(m)
    return write_json(d / 'manifest.json', m)


def _other_rb(g):
    g['R2_neutrality']['replica_builds'][-1]['libopenmc_sha256'] = '1' * 64


GATE_MUTANTS = {   # mutant -> the record check that refuses it (MV14, MT18)
    'R3 failed': (dict(man=lambda m: m['gate_summary'].update(R3_beta=False)),
                  'gate_record_pass'),
    'R4 refinement missing': (dict(man=lambda m: m['gate_summary'].pop('R4_refinement')),
                              'gate_record_pass'),
    'R2 not evaluated': (dict(man=lambda m: m['gate_summary'].update(R2_neutrality=None)),
                         'gate_record_pass'),
    'R2 failed in gates.json': (dict(gates=lambda g: g['R2_neutrality'].update(
        **{'pass': False})), 'gate_record_neutrality'),
    'R2 lists no replica builds': (dict(gates=lambda g: g['R2_neutrality'].update(
        replica_builds=[])), 'gate_record_neutrality'),
    'a replica build other': (dict(gates=_other_rb), 'gate_record_neutrality'),
    'the record build other': (dict(man=lambda m: m['build'].update(commit_printed='0' * 40)),
                               'gate_record_neutrality'),
    'exports keyed sha to path': (dict(man=lambda m: m['inputs'].update(
        exports={v: k for k, v in m['inputs']['exports'].items()})), 'gate_record_exports'),
    'an export pin other': (dict(man=lambda m: m['inputs']['exports'].update(
        {next(iter(m['inputs']['exports'])): '0' * 64})), 'gate_record_exports'),
    'no exports pinned': (dict(man=lambda m: m['inputs'].update(exports={})),
                          'gate_record_exports'),
    'results without gates.json': (dict(man=lambda m: m['results'].pop('gates.json')),
                                   'gate_record_results'),
    'results without analysis.json': (dict(man=lambda m: m['results'].pop('analysis.json')),
                                      'gate_record_results'),
    'a result changed after recording': (dict(gates=lambda g: g.update(note='edited'),
                                              relink=False), 'gate_record_results'),
    'build record pin other': (dict(man=lambda m: m['build_record'].update(sha256='8' * 64)),
                               'gate_record_build_record'),
    'phase other': (dict(man=lambda m: m.update(phase='TFM-MSRE P2')), 'gate_record_kind'),
}


@pytest.mark.parametrize('name', list(GATE_MUTANTS))
def test_gate_record_refusals(tmp_path, monkeypatch, capsys, name):
    """Each mutant is refused by its check. Every check runs before the
    raise, so the refused record's check record (what the check CLI writes)
    still holds the of_record warning of the analyze stub's trial record
    (of_record false; REV-e5c5f48-01, mutant VO7)."""
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004))
    assert rc == 0
    kw, check = GATE_MUTANTS[name]
    sha = _edit_gate_record(d, **kw)
    with pytest.raises(tfm.TFMDataError) as exc:
        V.load_gate_record(d, sha)
    rec = exc.value.record
    assert check in rec.refusals, rec.refusals
    assert 'gate_record_of_record' not in rec.refusals
    assert 'gate_record_of_record' in rec.warnings, rec.warnings
    chk = rec.to_dict()['checks']['gate_record_of_record']
    assert chk['status'] == 'warn' and chk['refusal'] is False
    assert chk['values'] == {'of_record': False}
    capsys.readouterr()


def _drop_first_pin(m):
    m['inputs']['exports'].pop(next(iter(m['inputs']['exports'])))


def _add_unpinned_replica(a):
    extra = copy.deepcopy(a['replicas'][0])
    extra.update(seed=903, export_manifest_sha256='a' * 64)
    a['replicas'].append(extra)


PIN_SET_MUTANTS = {   # mutant -> (edit, n_pinned, n_replicas); REV-29a479a-01
    # a replica of analysis.json that the record does not pin (pins a strict subset: VM10)
    'a pin dropped': (dict(man=_drop_first_pin), 1, 2),
    'a replica the record does not pin': (dict(analysis=_add_unpinned_replica), 2, 3),
    # a pin that is no replica of analysis.json (pins a strict superset)
    'a pin added': (dict(man=lambda m: m['inputs']['exports'].update(
        {'/elsewhere/seed903': 'b' * 64})), 3, 2),
    'a replica dropped from the analysis': (dict(analysis=lambda a: a['replicas'].pop()), 2, 1),
    # equal empty sets: still refused, at least one export must be pinned
    'no pin and no replica': (dict(analysis=lambda a: a.update(replicas=[]),
                                   man=lambda m: m['inputs'].update(exports={})), 0, 0),
}


@pytest.mark.parametrize('name', list(PIN_SET_MUTANTS))
def test_gate_record_pins_exactly_the_analysis_replicas(tmp_path, monkeypatch, capsys, name):
    """load_msre_gate_record: the pinned exports (inputs.exports, by manifest
    sha256) are exactly the replicas of analysis.json, at least one. A
    replica the record does not pin, a pin that is no replica, and an empty
    pin set beside an empty replica list are each refused by
    gate_record_exports and by no other check (the edits re-record the
    result sha256 and re-pin the manifest). Warnings are not judged here."""
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004))
    assert rc == 0
    kw, n_pinned, n_reps = PIN_SET_MUTANTS[name]
    sha = _edit_gate_record(d, **kw)
    with pytest.raises(tfm.TFMDataError) as exc:
        V.load_gate_record(d, sha)
    rec = exc.value.record
    assert rec.refusals == ['gate_record_exports'], rec.refusals
    vals = rec.checks['gate_record_exports']['values']
    assert (vals['n_pinned'], vals['n_replicas']) == (n_pinned, n_reps)
    capsys.readouterr()


_ABSENT = object()


@pytest.mark.parametrize('value', [True, False, _ABSENT, None, 'false', 'true', 1, 0],
                         ids=['true', 'false', 'absent', 'null', 'str-false', 'str-true', 'one',
                              'zero'])
def test_gate_record_of_record_warning(tmp_path, monkeypatch, capsys, value):
    """gate_record_of_record (REV-1c768df-01): the record is accepted
    whatever its of_record, and only the JSON boolean true passes the check;
    false, absent, null, the strings "false" and "true", 1 and 0 each give
    the warning (never a refusal). The manifest is edited and re-pinned;
    the build record is not on disk, so its warning stays."""
    rc, d, g, exps = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004))
    assert rc == 0

    def edit(m):
        if value is _ABSENT:
            m.pop('of_record')
        else:
            m['of_record'] = value
    sha = _edit_gate_record(d, man=edit)
    ok = value is True
    gr = V.load_gate_record(d, sha)
    assert gr.record.refusals == []
    chk = gr.record.checks['gate_record_of_record']
    assert chk['status'] == ('pass' if ok else 'warn') and chk['refusal'] is False
    assert chk['values'] == {'of_record': None if value is _ABSENT else value}
    assert gr.record.warnings == ['gate_record_build_record'] + ([] if ok else
                                                                 ['gate_record_of_record'])
    assert gr.pinned_artifacts == {sha256(e.manifest): str(e.root.resolve()) for e in exps}
    capsys.readouterr()


def test_gate_record_pin_set_is_unordered(tmp_path, monkeypatch, capsys):
    """The pins and the replicas compare as sets: analysis.json's replicas
    in reverse order (the pins keep theirs) still load, pinning every
    export; a comparison of the two in order would refuse it."""
    rc, d, g, exps = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004))
    assert rc == 0
    a0 = json.loads((d / 'analysis' / 'analysis.json').read_text())
    order = [r['export_manifest_sha256'] for r in a0['replicas']]
    assert order == [sha256(e.manifest) for e in exps]        # the edit below reorders
    sha = _edit_gate_record(d, analysis=lambda a: a['replicas'].reverse())
    gr = V.load_gate_record(d, sha)
    assert gr.record.status('gate_record_exports') == 'pass'
    assert gr.record.refusals == []
    assert gr.pinned_artifacts == {sha256(e.manifest): str(e.root.resolve()) for e in exps}
    capsys.readouterr()


def test_gate_record_pin_and_build_record_on_disk(tmp_path, monkeypatch, capsys):
    """The record's own pin; the build record, when on disk (its sha256 the
    pin, patched to this stand-in), must name the build of record."""
    rc, d, g, _ = _analyze(tmp_path, monkeypatch, _values(1.0, 1.0, 1.004))
    assert rc == 0
    with pytest.raises(tfm.TFMDataError, match='gate_record_pinned'):
        V.load_gate_record(d, '0' * 64)
    for build, ok in ((BUILD, True), (OTHER_BUILD, False)):
        br = tmp_path / f'br_{ok}.json'
        bsha = _write_build_record(br, build)
        monkeypatch.setattr(readers, 'TFM_MSRE_BUILD_RECORD_SHA256', bsha)
        sha = _edit_gate_record(d, man=lambda m: m.update(
            build_record={'path': str(br), 'sha256': bsha}))
        if ok:
            gr = V.load_gate_record(d, sha)
            assert gr.record.status('gate_record_build_record') == 'pass'
        else:
            with pytest.raises(tfm.TFMDataError, match='gate_record_build_record'):
                V.load_gate_record(d, sha)
    capsys.readouterr()


# ------------------------------------------------------------------ R2 neutrality

BANK_DT = np.dtype([('r', [('x', '<f8'), ('y', '<f8'), ('z', '<f8')]), ('wgt', '<f8'),
                    ('delayed_group', '<i4')])


def _bank(n=5, shift=0.0, dt=BANK_DT):
    b = np.zeros(n, dtype=dt)
    b['r']['x'] = np.arange(n) * 1.5 + shift
    b['r']['z'] = np.arange(n) * 3.0
    b['wgt'] = 1.0
    return b


def _fake_sp(path: Path, bank, k=0.99112, ifp=(3.1e-4, 6.4e-3, 0.97), n=20, opt_in=1):
    import h5py
    with h5py.File(path, 'w') as f:
        f.attrs['secondary_birth_inheritance'] = np.int8(opt_in)
        f.create_dataset('source_bank', data=bank)
        f.create_dataset('k_combined', data=np.array([k, 8e-4]))
        g = f.create_group('tallies').create_group('tally 6')
        g.create_dataset('n_filters', data=np.int32(0))
        g.create_dataset('score_bins', data=np.array([b'ifp-time-numerator',
                                                      b'ifp-beta-numerator',
                                                      b'ifp-denominator']))
        g.create_dataset('n_realizations', data=np.int32(n))
        res = np.zeros((1, 3, 3))
        res[0, :, 0] = np.array(ifp) * n
        g.create_dataset('results', data=res)


def _neutrality_run(d: Path, tally_set: str, bank, *, build=None, settings='<settings/>',
                    budget_name='neutrality', **sp_kw) -> Path:
    d.mkdir(parents=True)
    for n in TM.P.RUN_INPUTS:
        (d / n).write_text(settings if n == 'settings.xml' else
                           (f'<tallies set="{tally_set}"/>' if n == 'tallies.xml'
                            else f'<{n.split(".")[0]}/>'))
    inputs = {n: sha256(d / n) for n in TM.P.RUN_INPUTS}
    sp = d / 'statepoint.20.h5'
    _fake_sp(sp, bank, **sp_kw)
    write_json(d / TM.EIGEN_SPEC_JSON, {
        'kind': 'msre eigen run spec', 'phase': 'TFM-MSRE P2', 'tally_set': tally_set,
        'budget': {'particles': 20000, 'batches': 20, 'inactive': 10},
        'settings': {'seed': 1}, 'inputs_sha256': inputs, 'budget_name': budget_name,
        'of_record': True})
    write_json(d / 'run_info.json', {'tool': 'tfm_b run', 'returncode': 0,
                                     'inputs_sha256': inputs,
                                     'statepoints_sha256': {sp.name: sha256(sp)},
                                     'openmc_binary': binary_record(build)})
    # since card P3a (PA6) R2 needs both runs on one host with equal runtime
    # libraries: the P2 pair here ran on tnas with the stub library list
    write_json(d / TM.EIGEN_RUN_JSON, {'kind': 'msre eigen run record',
                                       'prerun_check': {'pass': True},
                                       'preflight': {'pass': True}, 'error': None,
                                       'site': 'tnas', 'site_label': 'tnas',
                                       'host': {'hostname': 'tnas'},
                                       'runtime_libraries': copy.deepcopy(STUB_LIBS)})
    return d


NEUTRALITY_CASES = {   # case -> (run a kwargs, run b kwargs, replica build, passes)
    'equal': ({}, {}, None, True),
    'k 1e-13 apart': ({}, {'k': 0.99112 * (1 + 1e-13)}, None, True),
    'k 1e-9 apart': ({}, {'k': 0.99112 * (1 + 1e-9)}, None, False),
    'beta 1e-9 apart': ({}, {'ifp': (3.1e-4, 6.4e-3 * (1 + 1e-9), 0.97)}, None, False),
    'Lambda 1e-9 apart': ({}, {'ifp': (3.1e-4 * (1 + 1e-9), 6.4e-3, 0.97)}, None, False),
    'bank bytes differ': ({}, {'bank': 'shifted'}, None, False),
    'bank dtype differs': ({}, {'bank': 'other dtype'}, None, False),
    'tally sets swapped': ({'tally_set': 'ifp'}, {'tally_set': 'full'}, None, False),
    'settings differ': ({}, {'settings': '<settings seed="2"/>'}, None, False),
    'run b another build': ({}, {'build': OTHER_BUILD}, None, False),
    'a replica another build': ({}, {}, OTHER_BUILD, False),
}


@needs_h5py
@pytest.mark.parametrize('case', list(NEUTRALITY_CASES))
def test_neutrality_gate(tmp_path, case):
    """P3 R2 (MG4) on small fake statepoints: (a) the full tally set, (b) the
    IFP tallies only, same inputs but tallies.xml; source banks bitwise
    equal (dtype and bytes), k_combined, IFP beta_eff and Lambda_eff within
    1e-12 relative (1e-9 apart fails: an rtol of 1e-6 would pass it), every
    run and replica on the build of record (MT16), both runs on one host
    with equal runtime libraries (card P3a PA6; the host cases are in
    tests/test_tfm_msre_p3a.py)."""
    ka, kb, rep, ok = NEUTRALITY_CASES[case]
    ka, kb = dict(ka), dict(kb)
    banks = {'shifted': _bank(shift=1e-12),
             'other dtype': _bank(dt=np.dtype([('r', [('x', '<f8'), ('y', '<f8'),
                                                      ('z', '<f8')]), ('wgt', '<f8'),
                                               ('delayed_group', '<i8')]))}
    a = _neutrality_run(tmp_path / 'a', ka.pop('tally_set', 'full'),
                        banks.get(ka.pop('bank', None), _bank()), **ka)
    b = _neutrality_run(tmp_path / 'b', kb.pop('tally_set', 'ifp'),
                        banks.get(kb.pop('bank', None), _bank()), **kb)
    g = TM.neutrality_gate(a, b, [{'binary': binary_record(rep), 'export': 'replica'}])
    assert g['pass'] is ok, g
    assert g['rtol'] == 1e-12
    if case == 'bank bytes differ':
        assert g['bank']['descr_equal'] and not g['bank']['bytes_equal']
    if ok:
        assert g['reference_statepoint_sha256'] == sha256(b / 'statepoint.20.h5')
        assert g['of_record'] is True and g['tally_sets'] == ['full', 'ifp']
        assert len(g['replica_builds']) == 3
        assert g['same_host'] is True and g['build_name'] == 'p7b2'
        assert [b['name'] for b in g['replica_builds']] == ['p7b2'] * 3


# ================================================================ real data: the pilot records

_MARKER = Path('tfm_msre') / '2026-10-15' / 'p2-r1' / 'exports' / 'seed901' / 'manifest.json'


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs directory holding the P2 pilot records: MSRNOISE_MSRE_P2_RUNS
    if set, else 00runs of this checkout or of the main worktree of a linked
    one (git rev-parse --git-common-dir, without any GIT_* variable)."""
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT / '00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT / common).resolve().parent
                cands.append(main / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_file(c / _MARKER):
            return c
    return None


def _record_intact(d: dict) -> None:
    for s, root in d['exports'].items():
        m = json.loads((root / 'manifest.json').read_text())
        for n, want in m['artifacts_sha256'].items():
            assert sha256(root / n) == want, f'{root / n} changed'


@pytest.fixture(scope='module')
def pilot():
    base = _runs_root()
    if base is None:
        pytest.skip('the P2 pilot records (00runs/tfm_msre/2026-10-15/p2-r1) are absent '
                    'or unreadable')
    p2 = base / 'tfm_msre' / '2026-10-15' / 'p2-r1'
    d = {'base': base, 'p2': p2,
         'exports': {s: p2 / 'exports' / f'seed{s}' for s in E7_SEEDS},
         'runs': {s: p2 / f'eig_seed{s}' for s in E7_SEEDS},
         'volumes': base / 'tfm_msre' / '2026-10-14' / 'p1-r2' / 'volumes',
         'baseline': base / 'tfm_msre' / '2026-10-14' / 'p1-r1' / 'baseline'
                     / 'baseline_record.json',
         'build_record': base / 'tfm_c' / '2026-10-08' / 'p7b2-build' / 'build_record.json'}
    for s in E7_SEEDS:
        if not readable_file(d['exports'][s] / 'manifest.json') or \
                not readable_dir(d['runs'][s]):
            pytest.skip(f'the pilot export or run directory of seed {s} is absent or unreadable')
    yield d
    _record_intact(d)                  # nothing here writes into the records of record


def _own_mesh(desc: dict) -> Cyl:
    return Cyl(desc['key'], desc['r_edges'], desc['phi_edges'], desc['z_edges'],
               desc['origin'])


@needs_h5py
def test_pilot_exports_open_and_npz_equals_h5(pilot):
    """Both pilot exports open with no refusal and no warning, the h5 copy
    compared key by key (E2, E4); the chain is verified with the build
    record on disk; the build is the build of record."""
    for s, root in pilot['exports'].items():
        ds = tfm.open_artifact(root, compare_h5=True)
        rec = ds.checks
        assert not rec.refused and not rec.warnings, (s, rec.refusals, rec.warnings)
        assert rec.status('npz_equals_h5') == 'pass'
        assert rec.checks['npz_equals_h5']['values']['n_keys_compared'] == 77
        assert ds.provenance['chain_verified'] is True
        assert rec.checks['provenance_chain']['values']['build_record_present'] is \
            pilot['build_record'].is_file()
        assert ds.key == PRODUCER and ds.seed == s
        assert ds.build == (BUILD['libopenmc_sha256'], BUILD['commit_hash_printed'])
        assert {k: m.dims for k, m in ds.meshes.items()} == {'C2': (12, 1, 28),
                                                             'C1': (7, 1, 14)}


def test_pilot_replica_set_cli(pilot, tmp_path):
    """E2: python -m msrnoise.tfm <pilot exports> --replica-set --output-dir
    exits 0 with no refusal (a subprocess on this tree's source)."""
    out = tmp_path / 'check'
    env = dict(_clean_env(), PYTHONPATH=os.pathsep.join(
        [str(ROOT / 'src'), *([os.environ['PYTHONPATH']] if os.environ.get('PYTHONPATH')
                              else [])]))
    p = subprocess.run([sys.executable, '-m', 'msrnoise.tfm',
                        *[str(pilot['exports'][s]) for s in E7_SEEDS], '--replica-set',
                        '--output-dir', str(out)], capture_output=True, text=True, env=env,
                       timeout=600, cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr
    rec = json.loads((out / 'check_record.json').read_text())
    text = json.dumps(rec)
    assert '"refused": true' not in text and (out / 'manifest.json').is_file()


def test_pilot_e3_with_own_code(pilot):
    """E3 on each pilot export with this module's code (nesting by bin
    centres, aggregation by slices): (a) <= 1e-12 relative, (b) every tallied
    array <= 1e-12 of max|C1|, (c) <= 1e-12 of max|M0|; (d) as the owner
    read it on 2026-10-15: births, every MeshBorn array's born columns and
    every collision production array's dest rows of the bins without salt
    exactly 0, the track-length dest rows there nonzero but <= 1e-12 of
    max|array| (measured 1.29e-15); the bins without salt are 38 of C2 (the
    20 can bins among them, V11 exactly 0) and 14 of C1."""
    worst_tl = 0.0
    for s, root in pilot['exports'].items():
        m = json.loads((root / 'manifest.json').read_text())
        a = load_npz(root / 'tfm_msre_matrices.npz')
        F, Cc = _own_mesh(m['meshes']['C2']), _own_mesh(m['meshes']['C1'])
        glob = float(a['nu_fission_global_mean'])
        for k in ('C2', 'C1'):
            assert abs(float(a[f'{k}_bt_nu_fission_mean'].sum()) - glob) / abs(glob) <= E3_RTOL
            for bt, ref in (('bt_nu_fission', 'nu_fission_mom'),
                            ('bt_prompt_nu_fission', 'prompt_nu_fission_mom')):
                r0 = a[f'{k}_{ref}_mean'][0]
                assert float(np.max(np.abs(a[f'{k}_{bt}_mean'].sum(axis=0) - r0))) <= \
                    E3_RTOL * float(np.max(np.abs(r0)))
        nm = own_nesting(F, Cc)
        for stem, ax in STEMS.items():
            agg = aggregate(a[f'C2_{stem}_mean'], [i for i, x in enumerate(ax) if x in 'db'],
                            nm, Cc.n)
            c1 = a[f'C1_{stem}_mean']
            assert float(np.max(np.abs(agg - c1))) <= E3_RTOL * float(np.max(np.abs(c1))), stem
        for k, M, n_out in (('C2', F, 38), ('C1', Cc, 14)):
            vol, salt = a[f'{k}_bin_volume_cm3'], a[f'{k}_salt_volume_cm3']
            off = np.flatnonzero(~(salt > FUELED_TAU * vol))
            assert off.size == n_out
            assert np.array_equal(a[f'{k}_fueled_bins'], (salt > FUELED_TAU * vol).astype(
                np.int8))
            ir, _, iz = M.indices().T
            can = np.flatnonzero((ir == (10 if k == 'C2' else 5))
                                 & (iz >= (4 if k == 'C2' else 2))
                                 & (iz <= (23 if k == 'C2' else 11)))
            assert can.size == (20 if k == 'C2' else 10) and np.all(salt[can] == 0.0)
            assert set(can) <= set(off)
            assert not np.any(a[f'{k}_birth_fraction'][off])
            assert not np.any(a[f'{k}_bt_birth_fraction'][:, off])
            for stem, ax in STEMS.items():
                x = a[f'{k}_{stem}_mean']
                if 'b' in ax:
                    assert not np.any(np.take(x, off, axis=ax.index('b'))), (k, stem)
                if stem in PRODUCTION_STEMS:
                    rows = np.take(x, off, axis=ax.index('d'))
                    if stem == 'nu_fission_tl':
                        r = float(np.max(np.abs(rows))) / float(np.max(np.abs(x)))
                        assert 0.0 < r <= E3_TL_RTOL, (k, r)
                        worst_tl = max(worst_tl, r)
                    else:
                        assert not np.any(rows), (k, stem)
    assert 1e-16 < worst_tl <= 1.3e-15


def test_pilot_volume_vectors_are_the_p1_record(pilot):
    """The exported bin volumes, salt volumes and fueled bins are the P1
    volume record's (bitwise), and the bin volumes the edges' geometric
    volumes (1e-14); the manifest names that record."""
    vol = pilot['volumes']
    if not readable_file(vol / 'volumes.npz'):
        pytest.skip('the P1 volume record is absent or unreadable')
    z = load_npz(vol / 'volumes.npz')
    for s, root in pilot['exports'].items():
        m = json.loads((root / 'manifest.json').read_text())
        assert m['volume_record']['sha256'] == sha256(vol / 'volume_record.json')
        assert m['volume_record']['npz']['sha256'] == sha256(vol / 'volumes.npz')
        a = load_npz(root / 'tfm_msre_matrices.npz')
        for k in ('C2', 'C1'):
            assert np.array_equal(a[f'{k}_bin_volume_cm3'], z[f'{k}_bin_volume'])
            assert np.array_equal(a[f'{k}_salt_volume_cm3'], z[f'{k}_V11'])
            assert np.array_equal(a[f'{k}_fueled_bins'].astype(bool), z[f'{k}_fueled'])
            own = _own_mesh(m['meshes'][k]).volumes()
            assert float(np.max(np.abs(own - a[f'{k}_bin_volume_cm3']))) <= 1e-14 * float(
                own.max())
            assert list(z[f'{k}_r_edges']) == m['meshes'][k]['r_edges']
            assert list(z[f'{k}_z_edges']) == m['meshes'][k]['z_edges']


def test_pilot_run_records_pin_the_build_and_data(pilot):
    """E1 on the records: each pilot run is the build of record (run_info,
    the pre-run check, the build record on disk naming it), the library of
    record, 12 threads, on tnas, the E7 budget and seed, of record; the
    statepoint carries the opt-in attribute on (when h5py)."""
    br = pilot['build_record']
    if br.is_file():
        assert sha256(br) == BUILD_RECORD_SHA
        b = json.loads(br.read_text())
        assert (b['sha256']['prefix_bin'], b['sha256']['prefix_lib'], b['branch_head']) == (
            BUILD['executable_sha256'], BUILD['libopenmc_sha256'],
            BUILD['commit_hash_printed'])
    for s, run in pilot['runs'].items():
        ri = json.loads((run / 'run_info.json').read_text())
        rr = json.loads((run / TM.EIGEN_RUN_JSON).read_text())
        sp = json.loads((run / TM.EIGEN_SPEC_JSON).read_text())
        assert TM.C.binary_values(ri['openmc_binary']) == BUILD
        assert ri['cross_sections']['sha256'] == XS and ri['returncode'] == 0
        assert ri['OMP_NUM_THREADS'] == '12'
        chk = rr['prerun_check']
        assert chk['pass'] and chk['build_of_record']['equal']
        assert chk['build']['got'] == BUILD and chk['OMP_NUM_THREADS'] == '12'
        assert rr['host']['hostname'] == 'tnas' and rr['host']['OPENBLAS_NUM_THREADS'] == '12'
        assert rr['preflight']['pass'] and rr['error'] is None
        assert sp['budget'] == E7_BUDGET and sp['settings']['seed'] == s
        assert sp['budget_name'] == 'pilot' and sp['of_record'] is True
        assert sp['expected_build'] == BUILD and set(sp['meshes']) == {'C2', 'C1'}
        assert sp['tally_set'] == 'full'
        man = json.loads((pilot['exports'][s] / 'manifest.json').read_text())
        assert man['statepoint_sha256'] in ri['statepoints_sha256'].values()
        assert man['secondary_birth_inheritance'] is True
        assert man['statepoint_opt_in_attribute']['value'] == 1
        sps = [run / n for n in ri['statepoints_sha256']]
        if HAVE_H5PY and all(p.is_file() for p in sps):
            import h5py
            with h5py.File(sps[0], 'r') as f:
                assert int(np.asarray(f.attrs['secondary_birth_inheritance']).item()) == 1


def test_pilot_cost_e7_e8_and_the_cap(pilot):
    """E7: T3 = 5 x 1e5 x (I + 100) / r_p <= 10 h, I = 50 (P1 I5 (iii)) and
    r_p the pilot's active rate (the slower seed and the mean); E8: peak RSS
    <= 8e9 B; the pilot's tnas run walls within the 1.5 h cap."""
    inactive = TM.P3_INACTIVE
    if pilot['baseline'].is_file():
        inactive = json.loads(pilot['baseline'].read_text())['verdicts']['I5_iii_P3_inactive']
    assert inactive == 50
    rates, walls = [], []
    for s, run in pilot['runs'].items():
        rr = json.loads((run / TM.EIGEN_RUN_JSON).read_text())
        ri = json.loads((run / 'run_info.json').read_text())
        man = json.loads((pilot['exports'][s] / 'manifest.json').read_text())
        r_log = rr['log']['rates_particles_per_s']['active']
        r_meta = man['histories_active'] / man['run_active_time_s']
        assert abs(r_log / r_meta - 1) < 1e-3          # the log's rate is active histories/s
        assert man['histories_active'] == 100000 * 20
        rates.append(r_log)
        walls.append(ri['wall_time_s'])
        assert rr['peak_rss_children_bytes'] <= E8_RSS_LIMIT
    for r_p in (min(rates), sum(rates) / len(rates)):
        t3 = 5 * 1e5 * (inactive + 100) / r_p
        assert t3 <= E7_T3_LIMIT_S
        assert 5.0 * 3600 < t3 < 6.5 * 3600            # 5.94 h at the mean rate, 6.05 h slower
    assert sum(walls) <= P2_CAP_S


@pytest.fixture
def pilot_copy(pilot, tmp_path):
    """A copy of the seed-901 export's manifest and npz (a real copy, never
    a link; the h5 is not copied, so these checks read the npz only) and of
    its run directory's three JSON records, the manifest pointing at the
    copies."""
    src = pilot['exports'][901]
    root, run = tmp_path / 'export', tmp_path / 'run'
    root.mkdir()
    run.mkdir()
    shutil.copyfile(src / 'tfm_msre_matrices.npz', root / 'tfm_msre_matrices.npz')
    m = json.loads((src / 'manifest.json').read_text())
    for key, name in (('run_info', 'run_info.json'), ('spec', TM.EIGEN_SPEC_JSON),
                      ('run_record', TM.EIGEN_RUN_JSON)):
        shutil.copyfile(Path(m[key]['path']), run / name)
        assert sha256(run / name) == m[key]['sha256']
        m[key]['path'] = str(run / name)
    write_json(root / 'manifest.json', m)
    yield Export(root, run, None, None)
    for p in root.iterdir():
        p.unlink()


def _cli_refusals(path: Path, out: Path) -> tuple:
    rc = V.main([str(path), '--output-dir', str(out)])
    rec = json.loads((out / 'check_record.json').read_text())
    return rc, rec['artifacts'][0]['refusals'], rec['artifacts'][0]['warnings']


def test_pilot_copy_opens_clean(pilot_copy, tmp_path, capsys):
    assert _cli_refusals(pilot_copy.root, tmp_path / 'cli') == (0, [], [])
    capsys.readouterr()


@pytest.mark.parametrize('name', list(E5_MUTANTS))
def test_pilot_e5_mutants_are_refused(pilot_copy, tmp_path, capsys, name):
    """Card E5 (and D6) on a copy of a pilot export: python -m msrnoise.tfm
    exits 2, refused by the check that sees the mutant."""
    apply_mutant(pilot_copy, name)
    rc, refusals, _ = _cli_refusals(pilot_copy.root, tmp_path / 'cli')
    assert rc == 2 and set(refusals) & E5_MUTANTS[name], refusals
    capsys.readouterr()


@needs_openmc
def test_pilot_run_directory_regenerates(pilot, tmp_path, capsys):
    """eigen generate --budget pilot --seed 901 with the build record and the
    P1 volume record of record reproduces the pilot's inputs (geometry,
    materials, settings, tallies: sha256 equal) and its spec's meshes,
    tallies, budget and pins."""
    if not (readable_file(pilot['build_record'])
            and readable_file(pilot['volumes'] / 'volumes.npz')):
        pytest.skip('the build record or the P1 volume record is absent or unreadable')
    for s, run in pilot['runs'].items():
        out = tmp_path / f'gen{s}'
        assert TM.main(['eigen', 'generate', '--budget', 'pilot', '--seed', str(s),
                        '--deck', str(C2_DECK), '--out-dir', str(out),
                        '--build-record', str(pilot['build_record']),
                        '--volumes', str(pilot['volumes'])]) == 0, capsys.readouterr().err
        new = json.loads((out / TM.EIGEN_SPEC_JSON).read_text())
        rec = json.loads((run / TM.EIGEN_SPEC_JSON).read_text())
        assert new['inputs_sha256'] == rec['inputs_sha256']
        for k in ('meshes', 'tallies', 'budget', 'settings', 'expected_build', 'of_record',
                  'tally_set', 'deck_sha256', 'tally_memory', 'mesh_bin_order'):
            assert new[k] == rec[k], k
        assert new['volume_record']['sha256'] == rec['volume_record']['sha256']
        assert new['build_record']['sha256'] == rec['build_record']['sha256'] == BUILD_RECORD_SHA
    capsys.readouterr()


_RE_EXPORT_SAME = ('statepoint_sha256', 'statepoint_metadata', 'meshes', 'mesh_bin_order',
                   'tallies', 'budget', 'build_record', 'secondary_birth_inheritance',
                   'statepoint_opt_in_attribute', 'cross_sections', 'deck_sha256', 'units',
                   'orientation', 'ifp', 'normalization_basis', 'born_type',
                   'statepoint_mapping_check', 'statepoint_reader_cross_check')


@full
@needs_openmc
@needs_h5py
def test_pilot_statepoints_export_again_bitwise(pilot, tmp_path, capsys):
    """MSRNOISE_MSRE_P2_FULL=1: eigen export of each pilot statepoint with the
    committed tool gives every npz array of the export of record bitwise
    (the reading of the OpenMC tallies, the orientation, the derived arrays,
    the volume vectors: MT3, MT9, MT10 on the deck) and the same manifest
    fields bar timing, paths and tool records; the export of record's
    identities block predates the owner's reading of (d) (2026-10-15)."""
    for s, run in pilot['runs'].items():
        out = tmp_path / f'export{s}'
        assert TM.main(['eigen', 'export', '--run-dir', str(run), '--out-dir', str(out),
                        '--volumes', str(pilot['volumes'])]) == 0, capsys.readouterr().err
        new = load_npz(out / 'tfm_msre_matrices.npz')
        old = load_npz(pilot['exports'][s] / 'tfm_msre_matrices.npz')
        assert set(new) == set(old)
        for k in old:
            assert new[k].dtype == old[k].dtype and np.array_equal(new[k], old[k]), k
        del new, old
        mn = json.loads((out / 'manifest.json').read_text())
        mo = json.loads((pilot['exports'][s] / 'manifest.json').read_text())
        for k in _RE_EXPORT_SAME:
            assert mn[k] == mo[k], k
        assert mn['identities']['pass'] == {'a': True, 'b': True, 'c': True, 'd': True,
                                            'all': True}
        assert mn['identities']['max']['d_tracklength'] <= E3_TL_RTOL
        assert not tfm.open_artifact(out, compare_h5=True).checks.refused
    capsys.readouterr()
