"""TASK-20261012-04 P7b (card, P7 addendum 2026-10-22, section 4): replaced
delayed-born columns in the case workflow, ``operator.delayed_columns`` of
``msrnoise.workflows.run_tfm`` (schema and loader rules in
``msrnoise.config.load_tfm_case``, the binding
``msrnoise.tfm.validate.bind_delayed_columns``, the operator
``TFMOperator.from_arrays(..., delayed_columns=)``), criteria W3.1-W3.8.

References are the test author's own:

* **A synthetic world of this module.** The P7a test module's meshes (C2
  4 x 1 x 3, C1 3 x 1 x 2, nested; ``test_tfm_msre_p7.F2/F1``) with salt of
  this module: C2 bins 0, 1, 3, 4, 5, 8, 9 fueled (bin 8 a head bin with
  3e-4 of its volume, bins 4 and 5 the basket), the can ring 2 without salt,
  bin 11 without salt, and bin 7 with salt at 0.5e-9 of its volume (salt,
  not fueled) in C1 bin 2 beside fueled bin 3, so that a weight over every
  sub-bin differs from one over the fueled sub-bins. A P1-style volume
  record of this world (the tool's pins and counts patched to it), P2-style
  eigenvalue exports written here on these meshes (born-type production in
  the fueled bins only, ``test_tfm_msre_p2``'s code functions; one export
  without delayed-born births in bin B_STAR = 9), and D10 delayed-column
  kernels whose per-birth arrays are this module's (types, families, time
  moments with c2 in {0, 0.35, 1, 2.5} per element, one element whose own
  moments fall back to the total moments, an optional prompt score off
  nu - delayed and an optional element with nu < delayed), laid out by the
  P7a tool's ``delayed-columns export`` (and ``merge``) from raw tallies
  (``test_tfm_msre_p7.DCRun``) with this module's source tables.
* **Own operator arithmetic** (numpy, no msrnoise): production by type,
  birth fractions, the pooled grouping's eigen columns ``G_i^(h) = sum_{j
  in h} prod[i, j]/s_h``, the replaced columns (tally / source share; type
  0 = nu - sum of the families, clipped at 0), the state set, K0, its
  Perron pair (``numpy.linalg.eig``), beta_f^op = psi^T G_f x0/k, Lambda_c^op
  = psi^T (sum_i G_i o T_i) x0/k with T = M1/M0 of the moments each element
  uses, the P3 convention's beta (rows weighted by the eigen birth fraction
  of the replaced column's bin), the steady shares, and the C1
  aggregation (explicit loops; weights V_salt_eq over the fueled source
  sub-bins, destinations summed by nesting).
* **Own time kernels**: exponential ``1/(1 + sT)``, gamma
  ``(1 + sTc2)^(-1/c2)``, the balanced-means H2 for c2 >= 1, the pure delay
  for |c2| <= 64 eps, from M1/M0 and M0 M2/M1^2 - 1.
* **Library pieces as references only where verified earlier**:
  ``tfm.build_operator`` + ``tfm.solve`` without the key (P4/P5-verified)
  and ``TFMOperator.from_arrays`` with this module's own
  ``DelayedColumns`` for kernel-term and cross-mesh references.

What is checked (criteria of card 4.3):

1. W3.1 self-replacement: a kernel written here whose per-birth
   delayed-born columns are the export's eigen G_i^(1) and whose moments are
   the export's scaled per element, bound against unbound through the CLI
   in P4's configuration (pooled, critical, two_moment and the exponential
   and gamma variants, element) with P4-style modes and detectors at P4's
   61 omega: max|dK| <= 1e-12 max|K| per (detector, mode), |dk|/k <= 1e-13,
   |d beta^op|/beta^op <= 1e-12, the P3 convention too; a variant with
   ``delayed_columns: null`` equals the unbound primary bit for bit; and in
   the library with pooled shapes (a kernel built with the pool's c2; the
   loader refuses pooled shapes with one replica). The card's "synthetic
   three-bin exports set" is read as this module's world (12 C2 bins,
   seven fueled), a superset. Real data (skip without ``00runs/``): the P3
   seed-1 export on C2 (own shapes; pooled shapes opt-in).
2. W3.2 state set and shares: the delayed-born state at B_STAR, its K0
   column against the own per-birth column (1e-14 per entry), the recorded
   replaced-state and new-state birth shares against the own Perron vector
   (1e-14), the refusal of eigen delayed-born births without a column, the
   type-0 rule (nu - delayed, clipped; not the prompt score).
3. W3.3 kernels and C1: replaced elements' kernel values at the 61 omega
   against the own kernels (1e-13 per element) for the three forms, own
   and pooled shapes, the total-moment fallback and a refused element; C1:
   the share-weighted aggregation reproduces the kernel's raw C1 per-birth
   columns (1e-12), the binding's V_salt_eq aggregation equals the own
   (1e-14), columns and moments.
4. W3.4 refusals (a)-(j) one at a time through the loader (ConfigError),
   the binding (TFMDataError, by check name) and the CLI (exit 2),
   including the judgment calls (fixed-source binding, reporting.wp5,
   absorption modes and detectors, a variant adding the key, an
   instantaneous or exact policy, one set id one set).
5. W3.5 kernel term: pooled = mean (1e-15), histories-weighted with a DC3
   merge, sd in quadrature; se_ker = |Kbar_1 - Kbar_2|/2 (1e-14 of
   max|Kbar|), the half-width k_stat sqrt(se_rep^2 + se_ker^2) + sys
   (1e-14), the per-kernel K, k and beta^op against own solves.
6. W3.6 identity: the V6 rows of a case with the key equal those of the
   case without it bit for bit; the replaced-column gates' recorded
   residues are the bound operators' (own beta^op, Lambda_c^op), the gates
   decide at their limits; the backward_error gate covers the eigen twin,
   the replaced-column, per-kernel and cross-mesh solves.
7. W3.7 flow: with an explicit network that carries precursors into
   B_STAR, the no-column share is exactly 0 on C2 and C1 and FL1 holds
   within 1e-13; the flowing kernels equal the library with own columns;
   the stagnant network with the set gives the static case with the set.
8. W3.8 unchanged: cases without the key against the P7b base commit
   18e6be9 (``git archive`` of its ``src/``, subprocess), npz bit for bit
   but ``source_sha256``, gates and hashes; skipped where the commit is
   absent (depth-1 CI). The P4 and TRIGA reruns of record are the
   verifier's (card 4.4) and are not repeated here.

The default tests need numpy and the P7a tool (``tools/tfm_msre.py``); no
``00runs/``, no openmc, no h5py (the P7a module's stand-ins). Real-data
tests skip without the P3 exports of record
(``00runs/msre-p3-r1-exports-full``, opened with P4's pins) of
``MSRNOISE_MSRE_P7B_RUNS``, this checkout, or the main worktree of a linked
one: W3.1 (ii) on seed 1 (about 35 s), W3.3 on the P7a set of record
(``msre-p7a-r1-exports/seed801``, ``seed802``: the raw C1 per-birth columns
by share weights, the binding's C1 columns by the P1 record's V_salt_eq) and
W3.7's gated part with N0 on C2 and C1. ``MSRNOISE_MSRE_P7B_FULL=1`` adds
W3.1 (ii) with the five exports' pooled shapes and W3.7's reported
stagnant-against-static values on C2 (printed; measured 3.7e-15 and 0 on
owl's native kernel).
"""
from __future__ import annotations

import copy
import functools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, tfm
from msrnoise.tfm import readers
from msrnoise.tfm import validate as V
from msrnoise.tfm.layout import TFMDataError
from msrnoise.tfm.operator import DelayedColumns, build_operator, moment_set, pool_moment_sets
from msrnoise.workflows import run_tfm

import test_tfm_c_p1 as TB
import test_tfm_flow_cases as TF
import test_tfm_msre_p2 as P2T
import test_tfm_msre_p7 as P7T
from p8a_refine import gate_verdicts, run_tfm_argv, u2_arrays
from path_probe import readable_dir, readable_file

TM = P2T.TM
ROOT = Path(__file__).resolve().parents[1]
PKG = Path(msrnoise.__file__).resolve().parent
BASE_COMMIT = '18e6be9'                  # P7b's base (master at the P7b dispatch)
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

sha256, write_json, load_npz = P2T.sha256, P2T.write_json, P2T.load_npz
write_case, manifest = TF.write_case, TF.manifest

# ------------------------------------------------------------------ card values
W31_K_REL, W31_DK, W31_DBETA = 1e-12, 1e-13, 1e-12          # W3.1
W32_COL, W32_SHARE = 1e-14, 1e-14                            # W3.2
W33_KER, W33_RAW_C1, W33_OWN_C1 = 1e-13, 1e-12, 1e-14        # W3.3
W35_POOL, W35_SEKER, W35_HALF = 1e-15, 1e-14, 1e-14          # W3.5
W37_FL1 = 1e-13                                              # W3.7 (FL1)
F0_THRESHOLD = 1e-13                                         # P8 F0 (W3.7 reported)
RESIDUE_DEFAULTS = {'h': 1e-8, 'delay_rtol': 1e-12, 'flight_rtol': 1e-10}
TAU_K = 64.0 * np.finfo(float).eps                           # two_moment's tau (tallied)
N_FAM = 6
PHI_32 = P7T.PHI_32
FUELED_TAU = 1e-9
NB = dict(P7T.NB)                                            # the necluster build (Z1)
BUILD = dict(P2T.BUILD)                                      # the p7b2 build (O1)
OMEGA_P4 = {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+4, 'n_points': 61, 'spacing': 'log'}
OMEGA_SHORT = {'unit': 'rad/s', 'min': 1.0e-2, 'max': 1.0e+3, 'n_points': 7, 'spacing': 'log'}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The tool and run_tfm run git (records, code snapshots): no inherited
    GIT_* variable may reach them."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


# ================================================================ the synthetic world

F2, F1, NM = P7T.F2, P7T.F1, P7T.NM
N2, N1 = F2.n, F1.n
SLIVER = 7                     # C2 (ir 3, iz 1): salt at 0.5e-9 of its volume, not fueled
B_STAR = 9                     # C2 (ir 1, iz 2): no eigen delayed-born births (W3.2)
F11 = {(0, 0): 0.9, (0, 1): 0.9, (0, 2): 3e-4, (1, 0): 0.8, (1, 1): 0.8, (1, 2): 0.8,
       (3, 0): 0.5, (3, 1): 0.5e-9}
F32 = {(0, 1): 0.05, (1, 1): 0.05}
VB2 = F2.volumes()
V11_2 = np.array([F11.get((d % F2.nr, d // F2.nr), 0.0) for d in range(N2)]) * VB2
V32_2 = np.array([F32.get((d % F2.nr, d // F2.nr), 0.0) for d in range(N2)]) * VB2
VEQ2 = V11_2 + PHI_32 * V32_2
VB1 = F1.volumes()
V11_1 = P2T.aggregate(V11_2, [0], NM, N1)
V32_1 = P2T.aggregate(V32_2, [0], NM, N1)
VEQ1 = V11_1 + PHI_32 * V32_1
FUELED = [d for d in range(N2) if V11_2[d] > FUELED_TAU * VB2[d]]
FUEL = np.zeros(N2, dtype=bool)
FUEL[FUELED] = True
BASKET = [d for d in range(N2) if V32_2[d] > 0]
SRC1 = sorted({int(NM[b]) for b in FUELED})
assert (FUELED, BASKET, SRC1) == ([0, 1, 3, 4, 5, 8, 9], [4, 5], [0, 2, 3])
assert 0 < VEQ2[SLIVER] <= FUELED_TAU * VB2[SLIVER] and NM[SLIVER] == NM[3] == 2
REGIONS = [{'id': 'lower', 'bin_range': [0, 4]}, {'id': 'core', 'bin_range': [4, 8]},
           {'id': 'upper', 'bin_range': [8, 12]}]
REGION_BINS = {'lower': list(range(0, 4)), 'core': list(range(4, 8)), 'upper': list(range(8, 12))}
MODES = [{'id': 'nu', 'kind': 'production_scaling'},
         {'id': 'nu_lower', 'kind': 'production_scaling', 'region': 'lower'},
         {'id': 'nu_core', 'kind': 'production_scaling', 'region': 'core'},
         {'id': 'nu_upper', 'kind': 'production_scaling', 'region': 'upper'},
         {'id': 'src', 'kind': 'source'}]
DETS = [{'id': 'births', 'kind': 'births'}, {'id': 'production', 'kind': 'production'},
        {'id': 'production_lower', 'kind': 'production', 'region': 'lower'},
        {'id': 'production_core', 'kind': 'production', 'region': 'core'},
        {'id': 'production_upper', 'kind': 'production', 'region': 'upper'}]
ADDITIVITY = {'partitions': [{'total': 'nu', 'parts': ['nu_lower', 'nu_core', 'nu_upper']}]}
P4_OPERATOR = {'grouping': 'pooled', 'normalization': 'critical', 'kernel_policy': 'two_moment',
               'delayed_kernel': 'element'}


def write_volume_record(d: Path, mp) -> Path:
    """A P1-style volume record of this world in the format both the tool
    (``load_volume_record``, ``_dc_volumes``) and run_tfm's flow loader read:
    per mesh the edges, bin volumes, V11, V32, V_salt_eq and the fueled mask
    (V11 > 1e-9 V_bin); the json's kind, phase, pass, the npz name and
    sha256, the fueled bins and the mesh dims. The tool's pins and counts
    are patched to it."""
    d.mkdir(parents=True)
    z, fueled = {}, {}
    for k, M, vb, v11, v32, veq in (('C2', F2, VB2, V11_2, V32_2, VEQ2),
                                    ('C1', F1, VB1, V11_1, V32_1, VEQ1)):
        fu = v11 > FUELED_TAU * vb
        z.update({f'{k}_r_edges': np.array(M.r), f'{k}_phi_edges': np.array(M.phi),
                  f'{k}_z_edges': np.array(M.z), f'{k}_bin_volume': vb, f'{k}_V11': v11,
                  f'{k}_V32': v32, f'{k}_V_salt_eq': veq, f'{k}_fueled': fu})
        fueled[k] = np.flatnonzero(fu).tolist()
    np.savez(d / TM.VOLUME_NPZ, **z)
    rec = {'kind': 'msre volume record', 'phase': 'TFM-MSRE P1', 'pass': True,
           'volumes_npz': {'name': TM.VOLUME_NPZ, 'sha256': sha256(d / TM.VOLUME_NPZ)},
           'fueled_bins': fueled, 'meshes': {'C2': {'nr': F2.nr, 'nz': F2.nz},
                                             'C1': {'nr': F1.nr, 'nz': F1.nz}}}
    write_json(d / TM.VOLUME_JSON, rec)
    mp.setattr(TM, 'VOLUME_PINS', {TM.VOLUME_JSON: sha256(d / TM.VOLUME_JSON),
                                   TM.VOLUME_NPZ: sha256(d / TM.VOLUME_NPZ)})
    return d


class World(P7T.World):
    """The P7a test world's tool patches (meshes, edges, bank record, the
    statepoint reader stand-in) with this module's volume record and source
    counts."""

    def __init__(self, tmp: Path, mp):
        super().__init__(tmp, mp)
        shutil.rmtree(self.vol)
        self.vol = write_volume_record(self.tmp / 'volumes', mp)
        mp.setattr(TM, 'DC_N_SOURCE_BINS', len(FUELED))
        mp.setattr(TM, 'DC_N_BASKET_BINS', len(BASKET))
        mp.setattr(P2T, 'mesh_pair', lambda: (F2, F1))      # the eigen exports' meshes

    def vol_record(self) -> dict:
        return {'path': str(self.vol / TM.VOLUME_JSON),
                'sha256': sha256(self.vol / TM.VOLUME_JSON),
                'npz': {'path': str(self.vol / TM.VOLUME_NPZ),
                        'sha256': sha256(self.vol / TM.VOLUME_NPZ)}, 'fueled_tau': FUELED_TAU}


def own_terms(bins=None, *, strengths=None, drop=()) -> list:
    """The source table of addendum 3.2 on this world: per bin (default
    every fueled bin), in bin order, a material-11 term and in a basket bin a
    material-32 term; 1/n per bin split V11 : phi_32 V32 (or the per-bin
    ``strengths``, normalized); ``drop`` removes (bin, material) terms and
    renormalizes."""
    bins = FUELED if bins is None else sorted(set(int(b) for b in bins))
    wb = {b: 1.0 / len(bins) for b in bins} if strengths is None else \
        {b: float(strengths[b]) for b in bins}
    out = []
    for b in bins:
        ir, iz = b % F2.nr, b // F2.nr
        v11, v32, veq, vb = (float(x[b]) for x in (V11_2, V32_2, VEQ2, VB2))
        w = wb[b]
        parts = ([(11, v11, w * v11 / veq), (32, v32, w * (PHI_32 * v32) / veq)] if v32 > 0
                 else [(11, v11, w)])
        for mat, vm, s in parts:
            if (b, mat) in drop:
                continue
            out.append({'bin': b, 'ir': ir, 'iz': iz, 'material': mat, 'r_lo': F2.r[ir],
                        'r_hi': F2.r[ir + 1], 'z_lo': F2.z[iz], 'z_hi': F2.z[iz + 1],
                        'strength': s, 'volume_cm3': vm, 'f': vm / vb, 'expected_trials': vb / vm})
    tot = sum(t['strength'] for t in out)
    for t in out:
        t['strength'] = t['strength'] / tot
    return out


def own_shares(terms) -> np.ndarray:
    s = np.zeros(N2)
    for t in terms:
        s[t['bin']] += t['strength']
    return s / s.sum()


# ------------------------------------------------------------------ eigenvalue exports

def eigen_tallies(seed: int, no_delayed=(), no_births=()) -> dict:
    """C2 tallies of one synthetic eigenvalue replica in the export
    orientation (test_tfm_msre_p2's code functions and constants): born-type
    production into and from the fueled bins only, outer-product births
    shaped by ring and layer; bins of ``no_delayed`` receive no delayed
    production and give no birth of a delayed type (their born-type >= 1
    columns are zero), so they carry prompt-born births only; bins of
    ``no_births`` (fueled) receive and give no production at all."""
    n = N2
    ir, ip, iz = F2.indices().T
    u = np.where(FUEL, 1.0 + 0.3 * ir + 0.2 * iz + 0.05 * (seed - 900), 0.0)
    u[list(no_births)] = 0.0
    sh = u / u.sum()
    salt = 0.37 * (seed - 900)
    fb = P2T.FAM_BETA
    W = np.concatenate([[1.0 - fb.sum()], fb])
    bf = fb * (1.0 + 0.01 * np.arange(1, N_FAM + 1))
    code, dl = P2T.code, P2T.DELTA
    nu = np.stack([P2T.K_MODEL * W[t] * np.outer(sh, sh) * (1 + dl * code(n, t, 0, salt))
                   for t in range(N_FAM + 1)])
    de = nu[..., None] * bf
    for b in no_delayed:
        de[:, b] = 0.0
        nu[1:, :, b] = 0.0
        de[1:, :, b] = 0.0
    pr = nu - de.sum(axis=3)
    m0, pr0, de0 = nu.sum(axis=0), pr.sum(axis=0), de.sum(axis=0)
    c1, c2 = (1 + dl * code(n, 8, 1, salt)), (1 + dl * code(n, 8, 2, salt))
    t1 = P2T.T1
    mom = np.stack([m0, m0 * t1 * c1, m0 * 2 * t1 ** 2 * c2])
    pmom = np.stack([pr0, pr0 * t1 * c1, pr0 * 2 * t1 ** 2 * c2])
    dmom = np.stack([de0, de0 * 1.3 * t1 * c1[..., None], de0 * 3 * t1 ** 2 * c2[..., None]])
    tl = m0 * (1 + dl * code(n, 7, 0, salt))
    a = 1.0 + np.arange(n) % 3
    ab = P2T.ABS_TOTAL * np.outer(a / a.sum(), sh) * (1 + dl * code(n, 9, 0, salt))
    bt_ab = np.stack([np.stack([W[t] * ab * P2T.TA ** m * (1 + dl * code(n, t, m + 1, salt))
                                for m in range(3)]) for t in range(N_FAM + 1)])
    for b in no_delayed:
        bt_ab[1:, :, :, b] = 0.0
    inv = 1.0e-5 * (1.0 + np.arange(n) / n + 0.01 * (seed - 900))
    return {'nu_fission_mom': mom, 'prompt_nu_fission_mom': pmom,
            'delayed_nu_fission_mom': dmom, 'nu_fission_tl': tl, 'absorption': ab,
            'inverse_velocity': inv, 'bt_nu_fission': nu, 'bt_prompt_nu_fission': pr,
            'bt_delayed_nu_fission': de, 'bt_absorption_mom': bt_ab}


def eigen_arrays(seed: int, no_delayed=(), no_births=()) -> dict:
    tf = eigen_tallies(seed, no_delayed, no_births)
    tc = P2T.coarse_tallies(tf, F2, F1)
    return {**P2T.mesh_arrays(F2, tf, V11_2), **P2T.mesh_arrays(F1, tc, V11_1),
            **P2T.global_arrays(tf, seed)}


TIME_SCALES = {902: 1.3, 903: 0.85}      # per replica: M1 x f, M2 x f^2 (P6's; own c2 kept)


def write_export(world, seed: int, *, no_delayed=(), build='p7b2', name=None, origin=None,
                 vol_record=True, time_scale=None, no_births=()) -> P2T.Export:
    """A synthetic TFM-MSRE P2 export of this world (test_tfm_msre_p2's
    writer on this module's meshes and arrays), its volume record pinned in
    the manifest; ``build`` 'necluster' writes the cluster build's chain
    (build_name, no build record, the three values in the manifest, the run
    binary, the spec and the run record); ``origin`` shifts both meshes'
    origin (another mesh descriptor); ``time_scale`` f scales every element's
    time moments (M1 x f, M2 x f^2: the means move, c2 stays, so the pooled
    shapes differ from each replica's own)."""
    if origin is not None:
        f2 = P2T.Cyl('C2', F2.r, F2.phi, F2.z, origin=origin, mid=1)
        f1 = P2T.Cyl('C1', F1.r, F1.phi, F1.z, origin=origin, mid=2)
        world.mp.setattr(P2T, 'mesh_pair', lambda: (f2, f1))
    arrays = eigen_arrays(seed, no_delayed, no_births)
    if origin is not None:
        for k in ('C2', 'C1'):
            arrays[f'{k}_mesh_origin'] = np.array(origin, dtype=float)
    if time_scale is not None:
        f = float(time_scale)
        for mk in ('C2', 'C1'):
            for stem in ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom'):
                for st in ('mean', 'std'):
                    a = np.array(arrays[f'{mk}_{stem}_{st}'])
                    a[1] = a[1] * f
                    a[2] = a[2] * f * f
                    arrays[f'{mk}_{stem}_{st}'] = a
    nc = build == 'necluster'
    e = P2T.make_export(world.tmp, seed=seed, arrays=arrays, name=name,
                        build=NB if nc else None, spec_build=NB if nc else None)
    if origin is not None:
        world.mp.setattr(P2T, 'mesh_pair', lambda: (F2, F1))
    edits = {}
    if vol_record:
        edits['volume_record'] = world.vol_record()
    if nc:
        edits.update(build_name='necluster', build_record=None)
    e.edit(lambda m: m.update(edits))
    if nc:
        e.edit_run_file('msre_eigen_spec.json', lambda s: s.update(build_name='necluster'), 'spec')
        e.edit_run_file('msre_eigen_run.json', lambda r: r['prerun_check']['build_of_record']
                        .update(name='necluster', expected=dict(NB)), 'run_record')
    return e


# ------------------------------------------------------------------ delayed-column kernels

C2_SET = (0.0, 0.35, 1.0, 2.5)          # c2 per element: delay, gamma, the H2 edge, H2
FALLBACK = (2, 1, 3)                    # (family, dest, born): own M1 = M2 = 0 -> total moments


def _mom(m0, t, c2):
    return np.stack([m0, m0 * t, m0 * t * t * (1.0 + c2)])


def kernel_model(var: int = 0, *, bins=None, scale=1.0, prompt_factor=1.0, negative=None,
                 fallback=True, refused=None) -> dict:
    """Per-birth C2 arrays of a synthetic delayed-column kernel (dest, born;
    born bins ``bins``, default every fueled bin; zero elsewhere):
    production into the fueled bins, six families, the prompt score
    (nu - delayed) x ``prompt_factor``, absorption, and time moments with
    per-element mean T and c2 cycling over C2_SET (M0 = the plain score,
    M1 = M0 T, M2 = M0 T^2 (1 + c2)); ``fallback`` gives element FALLBACK
    own M1 = M2 = 0 (the total moments then serve); ``negative`` (dest,
    born) puts the families above nu there (nu - delayed < 0, clipped);
    ``refused`` (family, dest, born) gives c2 = -5e-11 (inside DC4's 1e-10,
    below two_moment's -tau)."""
    n = N2
    born = np.zeros(n, dtype=bool)
    born[FUELED if bins is None else list(bins)] = True
    d_, b_ = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    g = np.where(FUEL, 1.0 + 0.25 * (np.arange(n) % 4) + 0.1 * (np.arange(n) // 4), 0.0)
    g = g / g.sum()
    nu = (0.97 * scale * g[:, None] * (1.0 + 0.06 * ((3 * d_ + b_ + var) % 5))
          * born[None, :] * FUEL[:, None])
    bf = P2T.FAM_BETA * (1.0 + 0.02 * np.arange(N_FAM)) * (1.0 + 0.1 * var)
    de = nu[..., None] * bf[None, None, :] * (1.0 + 0.03 * ((d_[..., None] + 2 * b_[..., None]
                                                              + np.arange(N_FAM)) % 3))
    if negative is not None:
        d0, b0 = negative
        de[d0, b0] = nu[d0, b0] * 0.5          # families sum to 3 x nu at this element
    pr = (nu - de.sum(axis=2)) * prompt_factor
    pr = np.where(pr > 0, pr, 0.0)
    a = 1.0 + np.arange(n) % 3
    ab = 0.6 * (a / a.sum())[:, None] * (1.0 + 0.02 * (b_ % 3)) * born[None, :]
    t0 = 1.1e-3 * (1.0 + 0.2 * ((d_ + b_) % 3) + 0.05 * var)
    c2i = [np.asarray(C2_SET)[(d_ + 2 * b_ + i + var) % 4] for i in range(N_FAM + 1)]
    pmom = _mom(pr, t0, c2i[0])
    dmom = np.stack([_mom(de[..., f], t0 * (1.0 + 0.04 * (f + 1)), c2i[f + 1])
                     for f in range(N_FAM)], axis=-1)
    if fallback:
        f, d0, b0 = FALLBACK
        dmom[1:, d0, b0, f - 1] = 0.0
    if refused is not None:
        f, d0, b0 = refused
        m0, m1 = dmom[0, d0, b0, f - 1], dmom[1, d0, b0, f - 1]
        dmom[2, d0, b0, f - 1] = m1 * m1 / m0 * (1.0 - 5e-11)
    nmom = _mom(nu, 0.9e-3 * (1.0 + 0.1 * ((d_ + b_) % 2)), 0.5)
    amom = _mom(ab, 2.0e-4 * (1.0 + 0.1 * (d_ % 2)), 0.2)
    return {'nu_fission': nu, 'prompt_nu_fission': pr, 'absorption': ab, 'delayed_nu_fission': de,
            'nu_fission_mom': nmom, 'prompt_nu_fission_mom': pmom, 'absorption_mom': amom,
            'delayed_nu_fission_mom': dmom}


def self_model(exp_arrays: dict) -> dict:
    """W3.1: the per-birth arrays of a kernel whose delayed-born columns are
    the export's eigen G_i^(1) (every type, own arithmetic) and whose
    moments are the export's element moments scaled per element (M0 the
    column, M1/M0 and M2/M0 the export's)."""
    nu_bt = exp_arrays['C2_bt_nu_fission_mean']
    de_bt = exp_arrays['C2_bt_delayed_nu_fission_mean']
    prod = own_prod(nu_bt, de_bt)
    s = own_births(prod)
    g1 = own_columns(prod, s, 1)                      # (C + 1, n, n)
    nu = g1.sum(axis=0)
    de = np.moveaxis(g1[1:], 0, -1)

    def scaled(m, col):
        out = np.zeros((3,) + col.shape)
        ok = (m[0] > 0) & (col > 0)
        out[0] = col
        for k in (1, 2):
            out[k] = np.where(ok, col * np.where(ok, m[k] / np.where(ok, m[0], 1.0), 0.0), 0.0)
        return out
    pm = exp_arrays['C2_prompt_nu_fission_mom_mean']
    dm = exp_arrays['C2_delayed_nu_fission_mom_mean']
    tm = exp_arrays['C2_nu_fission_mom_mean']
    dmom = np.stack([scaled(dm[..., f], g1[f + 1]) for f in range(N_FAM)], axis=-1)
    ab = 0.6 * nu / max(float(nu.sum(axis=0).max()), 1e-300)
    return {'nu_fission': nu, 'prompt_nu_fission': g1[0], 'absorption': ab,
            'delayed_nu_fission': de, 'nu_fission_mom': scaled(tm, nu),
            'prompt_nu_fission_mom': scaled(pm, g1[0]),
            'absorption_mom': _mom(ab, 2.0e-4, 0.2), 'delayed_nu_fission_mom': dmom}


BORN_AXIS = {'nu_fission': 1, 'prompt_nu_fission': 1, 'absorption': 1, 'delayed_nu_fission': 1,
             'nu_fission_mom': 2, 'prompt_nu_fission_mom': 2, 'absorption_mom': 2,
             'delayed_nu_fission_mom': 2}


def _per_source_neutron(pb: dict, share) -> dict:
    out = {}
    for k, a in pb.items():
        shape = [1] * a.ndim
        shape[BORN_AXIS[k]] = share.size
        out[k] = a * share.reshape(shape)
    out['column_nu_fission'] = out['nu_fission'].sum(axis=0)
    return out


def _common_inputs(r) -> None:
    """Run inputs equal for every kernel of this module (P7's stand-ins
    carry the run name): one tally layout, re-pinned in the spec and
    run_info."""
    for n in TM.P.RUN_INPUTS:
        (r.run / n).write_text(f'<{n.split(".")[0]} synthetic="p7b"/>\n')
    inputs = {n: sha256(r.run / n) for n in TM.P.RUN_INPUTS}
    for fname in (TM.DC_SPEC_JSON, 'run_info.json'):
        d = json.loads((r.run / fname).read_text())
        d['inputs_sha256'] = inputs
        write_json(r.run / fname, d)
    r.spec['inputs_sha256'] = inputs


def write_kernel(world, name: str, seed: int, pb: dict, *, terms=None, build='p7b2',
                 col_std=None, particles=1000, batches=10, rerun=None, budget_name='production',
                 opt_in=1, spec_edit=None, statepoint_of=None, common_inputs=True,
                 expect_rc=0) -> P7T.Kernel:
    """A D10 kernel with the per-birth C2 arrays ``pb`` (this module's), run
    through the P7a tool's export (P7's DCRun stand-ins): per source neutron
    = per birth x the source share of ``terms`` (own arithmetic), column
    totals the sums over dest, C1 by aggregation (P7's assemble), stds 1 %
    (``col_std`` the column totals' relative std per born bin). ``build``
    p7b2 (the build record stubbed by its sha256) or necluster;
    ``statepoint_of`` another DCRun whose state point bytes this run
    reuses (a shared state point)."""
    terms = own_terms() if terms is None else terms
    share = own_shares(terms)
    sn = _per_source_neutron(pb, share)

    def edit_c2(c2):
        c2.clear()
        c2.update(sn)
    p7 = build == 'p7b2'
    br = {'path': str(world.tmp / 'no_build_record.json'), 'sha256': P2T.BUILD_RECORD_SHA}

    def spec_fn(s):
        if p7:
            s.update(build_name='p7b2', expected_build=dict(BUILD), build_record=br)
        if spec_edit:
            spec_edit(s)

    def run_fn(rr):
        if p7:
            rr['prerun_check']['build_of_record'] = {'name': 'p7b2', 'expected': dict(BUILD),
                                                     'equal': True}
    r = P7T.DCRun(world, name=name, seed=seed, terms=terms, edit_c2=edit_c2,
                  binary=BUILD if p7 else NB, col_std=col_std, particles=particles,
                  batches=batches, rerun=rerun, budget_name=budget_name, opt_in=opt_in,
                  spec_edit=spec_fn, run_edit=run_fn)
    if common_inputs:
        _common_inputs(r)
    if statepoint_of is not None:
        sp = next(r.run.glob('statepoint.*.h5'))
        src = next(statepoint_of.run.glob('statepoint.*.h5'))
        sp.write_bytes(src.read_bytes())
        info = json.loads((r.run / 'run_info.json').read_text())
        info['statepoints_sha256'] = {sp.name: sha256(sp)}
        write_json(r.run / 'run_info.json', info)
    rc = r.export()
    assert rc == expect_rc, name
    k = r.kernel()
    k.run, k.terms, k.share, k.pb = r, terms, share, pb
    return k


def kernel_pin(k, kid: str) -> dict:
    return {'id': kid, 'path': str(k.root), 'sha256': sha256(k.npz)}


# ================================================================ own arithmetic

def own_prod(nu_bt, de_bt) -> np.ndarray:
    """prod[i, j, d, b]: type-i production in d by type-j births in b (type
    0 nu - sum_f delayed clipped at 0, type f family f)."""
    nu, de = np.asarray(nu_bt, dtype=float), np.asarray(de_bt, dtype=float)
    out = np.empty((N_FAM + 1,) + nu.shape)
    out[0] = np.clip(nu - de.sum(axis=3), 0.0, None)
    for i in range(1, N_FAM + 1):
        out[i] = de[..., i - 1]
    return out


def own_births(prod) -> np.ndarray:
    row = prod.sum(axis=(1, 3))
    return row / row.sum()


GROUPS = ([0], list(range(1, N_FAM + 1)))


def own_columns(prod, s, h: int) -> np.ndarray:
    """G_i^(h)[d, b] = sum_{j in h} prod[i, j, d, b] / s_h[b] (0 where s_h = 0)."""
    sh = s[GROUPS[h]].sum(axis=0)
    g = prod[:, GROUPS[h]].sum(axis=1)
    out = np.zeros_like(g)
    m = sh > 0
    out[..., m] = g[..., m] / sh[m]
    return out


def own_per_birth(k, mesh='C2') -> dict:
    """Per-birth arrays of a written kernel from its npz (own division by
    its source share on the born axis; zero outside the source bins) and the
    columns of the card (type 0 = nu - sum of the families, clipped at 0)."""
    a = load_npz(k.npz)
    share = np.asarray(a[f'{mesh}_source_share'], dtype=float)
    m = share > 0
    out = {}
    for stem, ax in BORN_AXIS.items():
        arr = np.asarray(a[f'{mesh}_{stem}_mean'], dtype=float)
        x = np.moveaxis(arr, ax, -1).copy()
        x[..., m] = x[..., m] / share[m]
        x[..., ~m] = 0.0
        out[stem] = np.moveaxis(x, -1, ax)
    out['column_std'] = np.where(m, a[f'{mesh}_column_nu_fission_std'] / np.where(m, share, 1.0),
                                 0.0)
    out['column'] = np.where(m, a[f'{mesh}_column_nu_fission_mean'] / np.where(m, share, 1.0),
                             0.0)
    out['share'], out['mask'] = share, m
    out['histories'] = np.asarray(a[f'{mesh}_born_histories'], dtype=float)
    out['cols'] = own_card_columns(out)
    return out


def own_card_columns(pb: dict) -> dict:
    """{'cols' (C + 1, n, n), 'mom' (C + 1, 3, n, n), 'tot' (3, n, n)} of
    per-birth arrays: type 0 nu - sum of the families clipped at 0 with the
    prompt moments, type f the family with its moments."""
    nu, de = pb['nu_fission'], pb['delayed_nu_fission']
    cols = np.empty((N_FAM + 1,) + nu.shape)
    cols[0] = np.clip(nu - de.sum(axis=2), 0.0, None)
    mom = np.empty((N_FAM + 1, 3) + nu.shape)
    mom[0] = pb['prompt_nu_fission_mom']
    for f in range(N_FAM):
        cols[f + 1] = de[..., f]
        mom[f + 1] = pb['delayed_nu_fission_mom'][..., f]
    return {'cols': cols, 'mom': mom, 'tot': np.array(pb['nu_fission_mom'])}


def own_aggregate(arr, veq, mask) -> np.ndarray:
    """C1 per-birth arrays (dest, born on the last two axes) of C2 ones:
    out[..., D, B] = sum over the masked C2 sub-bins b of B of V[b]/sum V
    x sum over the C2 dests d of D (explicit loops)."""
    a = np.asarray(arr, dtype=float)
    out = np.zeros(a.shape[:-2] + (N1, N1))
    for B in range(N1):
        subs = [b for b in range(N2) if NM[b] == B and mask[b]]
        if not subs:
            continue
        tot = sum(float(veq[b]) for b in subs)
        for b in subs:
            w = float(veq[b]) / tot
            for d in range(N2):
                out[..., NM[d], B] += w * a[..., d, b]
    return out


def own_moments_by_type(e_arrays, mesh='C2'):
    """(C + 1, 3, n, n) eigen element moments per production type (prompt;
    families) and the total moments, of an export's arrays."""
    p = f'{mesh}_'
    pm = e_arrays[f'{p}prompt_nu_fission_mom_mean']
    dm = e_arrays[f'{p}delayed_nu_fission_mom_mean']
    mom = np.stack([pm] + [dm[..., f] for f in range(N_FAM)])
    return mom, np.asarray(e_arrays[f'{p}nu_fission_mom_mean'])


def own_means(mom, tot) -> np.ndarray:
    """T = M1/M0 per (type, d, b), the total moments where the type's own
    lack a positive M0 and M1."""
    ok = (mom[:, 0] > 0) & (mom[:, 1] > 0)
    m0 = np.where(ok, mom[:, 0], tot[None, 0])
    m1 = np.where(ok, mom[:, 1], tot[None, 1])
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(m0 > 0, m1 / np.where(m0 > 0, m0, 1.0), 0.0)


class OwnOp:
    """The pooled-grouping operator of an export's born-type arrays, the
    delayed-born columns replaced by ``cols`` (C + 1, n, n) on the bins of
    ``col_mask`` (None: eigen columns), own numpy. States (g, d) group-major,
    bins ascending; K0, k, x0 (sum 1), psi (psi^T x0 = 1), beta_f^op,
    Lambda_c^op with the means ``T0`` (eigen elements) and ``T1`` (replaced
    elements), the P3 beta and the steady shares."""

    def __init__(self, e_arrays, cols=None, col_mask=None, T_eig=None, T_rep=None, mesh='C2',
                 normalization='critical'):
        p = f'{mesh}_'
        prod = own_prod(e_arrays[f'{p}bt_nu_fission_mean'],
                        e_arrays[f'{p}bt_delayed_nu_fission_mean'])
        n = prod.shape[2]
        s = own_births(prod)
        sg = [s[GROUPS[0]].sum(axis=0), s[GROUPS[1]].sum(axis=0)]
        act = [sg[0] > 0, sg[1] > 0 if cols is None else np.asarray(col_mask, dtype=bool)]
        self.eigen_delayed = sg[1] > 0
        G = [own_columns(prod, s, 0), own_columns(prod, s, 1) if cols is None else cols]
        self.states = [(g, d) for g in range(2) for d in range(n) if act[g][d]]
        pos = {st: k for k, st in enumerate(self.states)}
        nst = len(self.states)
        gmap = [0] + [1] * N_FAM
        self.Gs = np.zeros((N_FAM + 1, nst, nst))
        self.Ts = np.zeros((N_FAM + 1, nst, nst))
        Tm = [T_eig, T_rep if cols is not None else T_eig]
        for i in range(N_FAM + 1):
            for (h, b), c in pos.items():
                for d in range(n):
                    r = pos.get((gmap[i], d))
                    if r is None:
                        continue
                    self.Gs[i, r, c] = G[h][i, d, b]
                    if Tm[h] is not None:
                        self.Ts[i, r, c] = Tm[h][i, d, b]
        k0 = self.Gs.sum(axis=0)
        w, vr = np.linalg.eig(k0)
        j = int(np.argmax(w.real))
        self.k = float(w[j].real)
        x0 = np.abs(vr[:, j].real)
        self.x0 = x0 / x0.sum()
        wl, vl = np.linalg.eig(k0.T)
        jl = int(np.argmax(wl.real))
        psi = np.abs(vl[:, jl].real)
        self.psi = psi / float(psi @ self.x0)
        self.K0 = k0
        kn = self.k if normalization == 'critical' else 1.0
        self.beta = np.array([float(self.psi @ self.Gs[f] @ self.x0) / self.k
                              for f in range(1, N_FAM + 1)])
        self.lambda_c = float(self.psi @ (self.Gs * self.Ts).sum(axis=0) @ self.x0) / self.k
        self.kn = kn
        # P3 convention: production rows over the active columns (replaced
        # columns weighted by the eigen birth fraction of their bin)
        rows = np.zeros((N_FAM + 1, n))
        for i in range(N_FAM + 1):
            for h in range(2):
                for b in range(n):
                    if not act[h][b]:
                        continue
                    if h == 1 and cols is not None:
                        rows[i] += cols[i, :, b] * sg[1][b]
                    else:
                        rows[i] += prod[i, GROUPS[h]][:, :, b].sum(axis=0)
        wpsi = np.zeros((N_FAM + 1, n))
        for i in range(N_FAM + 1):
            for d in range(n):
                r = pos.get((gmap[i], d))
                if r is not None:
                    wpsi[i, d] = self.psi[r]
        num = (wpsi * rows).sum(axis=1)
        self.beta_p3 = num[1:] / num.sum()
        dl = [k for k, (g, _) in enumerate(self.states) if g == 1]
        new = [k for k, (g, d) in enumerate(self.states) if g == 1 and not self.eigen_delayed[d]]
        self.replaced_share = float(self.x0[dl].sum())
        self.new_share = float(self.x0[new].sum())
        self.prod, self.s = prod, s

    def column(self, g: int, b: int) -> np.ndarray:
        return self.K0[:, self.states.index((g, b))]


# ------------------------------------------------------------------ own time kernels

def own_F(form: str, m0, m1, m2, s) -> np.ndarray:
    """F(s) of the kernel ``form`` per element from its moments (module
    docstring); refused elements (c2 < -tau) NaN."""
    m0, m1, m2 = (np.asarray(x, dtype=float) for x in (m0, m1, m2))
    T = m1 / m0
    s = complex(s)
    if form == 'exponential':
        return 1.0 / (1.0 + s * T)
    c2 = m0 * m2 / (m1 * m1) - 1.0
    out = np.full(T.shape, np.nan + 0j)
    delay = np.abs(c2) <= TAU_K
    h2 = (c2 >= 1.0) & (form == 'two_moment') & ~delay
    gam = (c2 > TAU_K) & ~h2
    out[delay] = np.exp(-s * T[delay])
    out[gam] = np.exp(-np.log(1.0 + s * T[gam] * c2[gam]) / c2[gam])
    r = np.sqrt((c2[h2] - 1.0) / (c2[h2] + 1.0))
    p1 = 0.5 * (1.0 + r)
    p2 = 1.0 - p1
    t1, t2 = T[h2] / (2.0 * p1), T[h2] / (2.0 * p2)
    out[h2] = p1 / (1.0 + s * t1) + p2 / (1.0 + s * t2)
    return out


def own_omega(spec=OMEGA_P4) -> np.ndarray:
    return np.logspace(math.log10(spec['min']), math.log10(spec['max']), spec['n_points'])


def _rel(got, ref) -> float:
    got, ref = np.asarray(got), np.asarray(ref)
    den = float(np.max(np.abs(ref)))
    return float(np.max(np.abs(got - ref))) / den if den else float(np.max(np.abs(got)))


def _per_obs_rel(got, ref) -> float:
    """max over (detector, mode) of max_omega |dK| / max_omega |K|."""
    got, ref = np.asarray(got), np.asarray(ref)
    num = np.abs(got - ref).max(axis=-3)
    den = np.abs(ref).max(axis=-3)
    return float(np.max(num / den))


def own_modes_dets(mode_ids=None, det_ids=None):
    """Mode and detector objects of MODES / DETS (library classes, own
    regions)."""
    modes, dets = [], []
    for m in MODES:
        if mode_ids is not None and m['id'] not in mode_ids:
            continue
        cells = REGION_BINS.get(m.get('region'))
        modes.append(tfm.SourceMode(region=cells) if m['kind'] == 'source'
                     else tfm.ProductionScalingMode(region=cells))
    for d in DETS:
        if det_ids is not None and d['id'] not in det_ids:
            continue
        dets.append(tfm.Detector(d['kind'], region=REGION_BINS.get(d.get('region'))))
    return modes, dets


def own_dc(pbs, weights=None, mesh='C2') -> DelayedColumns:
    """This module's DelayedColumns of one kernel's per-birth arrays (or the
    pool of several: plain mean, or per-bin ``weights``), on C2 or
    aggregated onto C1 with own loops; zero outside the source bins."""
    keys = ('nu_fission', 'delayed_nu_fission', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
            'nu_fission_mom')
    pool = {}
    for key in keys:
        ax = BORN_AXIS[key]
        if weights is None:
            pool[key] = sum(p[key] for p in pbs) / len(pbs)
        else:
            acc = 0.0
            for w, p in zip(weights, pbs):
                shape = [1] * p[key].ndim
                shape[ax] = w.size
                acc = acc + p[key] * w.reshape(shape)
            pool[key] = acc
    mask = pbs[0]['mask']
    cc = own_card_columns(pool)
    cols, mom, tot = cc['cols'], cc['mom'], cc['tot']
    bins = np.flatnonzero(mask)
    if mesh == 'C1':
        cols = own_aggregate(cols, VEQ2, mask)
        mom = own_aggregate(mom, VEQ2, mask)
        tot = own_aggregate(tot, VEQ2, mask)
        bins = np.array(sorted({int(NM[b]) for b in bins}))
    return DelayedColumns(cols, mom, tot, bins, label=f'own:{mesh}')


# ================================================================ W3.4: the loader (no files)

KPIN = [{'id': 'k1', 'path': 'kern/k1', 'sha256': 'a' * 64},
        {'id': 'k2', 'path': 'kern/k2', 'sha256': 'b' * 64}]
OTHER_PIN = [{'id': 'k3', 'path': 'kern/k3', 'sha256': 'c' * 64}]


def dc_spec(sid='dcset', pins=None, **kw) -> dict:
    return dict({'id': sid, 'replicas': copy.deepcopy(KPIN if pins is None else pins)}, **kw)


def load_dict(*, key=True) -> dict:
    """An exports case for the loader (it reads no pinned file)."""
    c = {'name': 'p7b_load', 'source': {'kind': 'exports', 'mesh': 'C2', 'replicas': [
        {'id': 'r1', 'path': 'r1', 'sha256': '0' * 64},
        {'id': 'r2', 'path': 'r2', 'sha256': '1' * 64}]},
        'frequency': dict(OMEGA_SHORT), 'operator': {'grouping': 'pooled'},
        'regions': copy.deepcopy(REGIONS),
        'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
        'detectors': [{'id': 'b', 'kind': 'births'}, {'id': 'p', 'kind': 'production'}],
        'outputs': {'format': 'npz', 'dir': 'unused'}}
    if key:
        c['operator']['delayed_columns'] = dc_spec()
    return c


def _cm(op=None, **kw) -> dict:
    return dict({'id': 'cm', 'mesh': 'C1', 'modes': ['nu'], 'detectors': ['b'],
                 'operator': op if op is not None else {'delayed_columns': dc_spec()}}, **kw)


def _load(tmp, c) -> dict:
    return config.load_tfm_case(write_case(Path(tmp) / 'case.yaml', c))


def _mf_dict() -> dict:
    return TF._v9_dict()


def _e(fn):
    """An edit of load_dict()."""
    def make():
        c = load_dict()
        fn(c)
        return c
    return make


def _edit_mf(fn):
    def make():
        c = _mf_dict()
        fn(c)
        return c
    return make


FS_PIN = {'id': 'fs', 'path': 'fs', 'sha256': '2' * 64}
# REV-aa9f779-01 (owner 2026-10-23, option A): the loader's message, naming the fix
DK_REFUSAL = re.escape("delayed_kernel 'instantaneous' is refused with delayed_columns (the "
                       "replaced columns take their own moment kernels, owner Q34): set "
                       "delayed_kernel: element, or give the operator delayed_columns: null "
                       "(a variant) for eigen columns")
WP5 = copy.deepcopy(TF.WP5)

LOADER_REFUSALS = [
    # (h) grouping and kernel policy with the key
    ('family', _e(lambda c: c['operator'].update(grouping='family')),
     r"operator: delayed_columns replace the delayed-born columns of the pooled grouping only "
     r"\(owner Q35\); grouping 'family' is refused"),
    ('blind', _e(lambda c: c['operator'].update(grouping='blind')),
     r"grouping 'blind' is refused"),
    ('variant_family_inherits', _e(lambda c: c.update(variants=[{'id': 'v',
                                                                 'grouping': 'family'}])),
     r"variant v: delayed_columns replace .* grouping 'family' is refused"),
    ('variant_blind_inherits', _e(lambda c: c.update(variants=[{'id': 'v', 'grouping': 'blind'}])),
     r"variant v: .* grouping 'blind' is refused"),
    ('variant_family_own_set', _e(lambda c: c.update(variants=[
        {'id': 'v', 'grouping': 'family', 'delayed_columns': dc_spec('dc2', OTHER_PIN)}])),
     r"variant v: .* grouping 'family' is refused"),
    ('cross_mesh_family', _e(lambda c: c.update(reporting={'cross_mesh': _cm(
        {'grouping': 'family', 'delayed_columns': dc_spec()})})),
     r"reporting\.cross_mesh: .* grouping 'family' is refused"),
    ('binned_policy', _e(lambda c: c['operator'].update(kernel_policy='binned_moment>two_moment')),
     r"binned kernel policy 'binned_moment>two_moment' is refused with delayed_columns"),
    ('binned_shift', _e(lambda c: c['operator'].update(kernel_policy='binned_shift')),
     r'binned kernel policy'),
    ('variant_binned', _e(lambda c: c.update(variants=[{'id': 'v', 'kernel_policy': 'binned'}])),
     r'variant v: a binned kernel policy'),
    ('instantaneous_policy', _e(lambda c: c['operator'].update(kernel_policy='instantaneous')),
     r"the kernel policy must use the eigenvalue-moment forms .* \(got 'instantaneous'\)"),
    ('two_moment_then_instantaneous',
     _e(lambda c: c['operator'].update(kernel_policy='two_moment>instantaneous')),
     r'eigenvalue-moment forms'),
    ('exact_policy', _e(lambda c: c['operator'].update(kernel_policy='exact')),
     r"the kernel policy must use the eigenvalue-moment forms .* \(got 'exact'\)"),
    # REV-aa9f779-01 (owner option A): delayed_kernel instantaneous with the key
    ('delayed_kernel_instantaneous', _e(lambda c: c['operator'].update(
        delayed_kernel='instantaneous')), '^operator: ' + DK_REFUSAL + '$'),
    ('variant_delayed_kernel_instantaneous_inherits', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_kernel': 'instantaneous'}])), '^variant v: ' + DK_REFUSAL + '$'),
    ('variant_delayed_kernel_instantaneous_own_set', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_kernel': 'instantaneous',
         'delayed_columns': dc_spec('dc2', OTHER_PIN)}])), '^variant v: ' + DK_REFUSAL + '$'),
    ('cross_mesh_delayed_kernel_instantaneous', _e(lambda c: c.update(reporting={
        'cross_mesh': _cm({'delayed_kernel': 'instantaneous', 'delayed_columns': dc_spec()})})),
     r'^reporting\.cross_mesh: ' + DK_REFUSAL + '$'),
    # (i) manufactured source, solid fuel at run time (below), cross mesh exactly when
    ('manufactured', _edit_mf(lambda c: c['operator'].update(delayed_columns=dc_spec())),
     r'delayed_columns applies to exports sources only .* refused on a manufactured source'),
    ('manufactured_variant', _edit_mf(lambda c: c['variants'][0].update(
        delayed_columns=dc_spec())), r'exports sources only'),
    ('manufactured_variant_null', _edit_mf(lambda c: c['variants'][0].update(
        delayed_columns=None)), r'exports sources only'),
    ('cross_mesh_set_without_the_primary', lambda: dict(load_dict(key=False), reporting={
        'cross_mesh': _cm()}),
     r'the cross-mesh operator binds a delayed-column set exactly when the primary does'),
    ('primary_set_without_the_cross_mesh', _e(lambda c: c.update(reporting={
        'cross_mesh': _cm({})})),
     r'binds a delayed-column set exactly when the primary does'),
    ('primary_set_cross_mesh_null', _e(lambda c: c.update(reporting={
        'cross_mesh': _cm({'delayed_columns': None})})),
     r"cross_mesh\.operator\.delayed_columns: None is not of type 'object'"),
    # (a) a mesh other than the operator's
    ('mesh_other', _e(lambda c: c['operator']['delayed_columns'].update(mesh='C1')),
     r"operator\.delayed_columns: mesh 'C1' is not the operator's mesh 'C2'"),
    ('variant_mesh_other', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_columns': dc_spec('dc2', OTHER_PIN, mesh='C1')}])),
     r"variant v\.delayed_columns: mesh 'C1' is not the operator's mesh 'C2'"),
    ('cross_mesh_mesh_other', _e(lambda c: c.update(reporting={
        'cross_mesh': _cm({'delayed_columns': dc_spec(mesh='C2')})})),
     r"reporting\.cross_mesh\.operator\.delayed_columns: mesh 'C2' is not the operator's mesh "
     r"'C1'"),
    # a variant may not add the key; the cross mesh's variant rule
    ('variant_adds_the_key', lambda: dict(load_dict(key=False), variants=[
        {'id': 'v', 'delayed_columns': dc_spec()}]),
     r'variant v: delayed_columns is set on the operator block \(the primary\); a variant may '
     r'replace it or set it to null \(eigen columns\), not add it'),
    ('variant_adds_null', lambda: dict(load_dict(key=False), variants=[
        {'id': 'v', 'delayed_columns': None}]), r'variant v: delayed_columns is set on the'),
    # judgment calls: fixed source, WP5, absorption
    ('fixed_source', _e(lambda c: (c['source'].update(fixed_source=dict(FS_PIN)),
                                   c['operator'].update(kernel_policy='two_moment'))),
     r'operator\.delayed_columns with a fixed-source binding is not supported'),
    ('fixed_source_binned', _e(lambda c: c['source'].update(fixed_source=dict(FS_PIN))),
     r"binned kernel policy 'binned_moment>two_moment' is refused with delayed_columns"),
    ('cross_mesh_fixed_source', _e(lambda c: c.update(reporting={'cross_mesh': _cm(
        fixed_source=dict(FS_PIN))})), r'fixed-source binding is not supported'),
    ('wp5', _e(lambda c: c.update(reporting={'wp5': copy.deepcopy(WP5)})),
     r'reporting\.wp5 is refused with operator\.delayed_columns'),
    ('absorption_mode', _e(lambda c: c['modes'].append({'id': 'ab', 'kind': 'absorption'})),
     r'ab: absorption modes and detectors are refused with operator\.delayed_columns'),
    ('absorption_detector', _e(lambda c: c['detectors'].append({'id': 'ad',
                                                                'kind': 'absorption'})),
     r'ad: absorption modes and detectors are refused'),
    # one set id names one set (C7)
    ('same_id_other_kernels_variant', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_columns': dc_spec('dcset', OTHER_PIN)}])),
     r"variant v\.delayed_columns: delayed-column set id 'dcset' is given twice with different "
     r"kernels; one id names one set"),
    ('same_id_reordered_kernels_variant', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_columns': dc_spec('dcset', KPIN[::-1])}])),
     r"set id 'dcset' is given twice with different kernels"),
    ('same_id_other_kernels_cross', _e(lambda c: c.update(reporting={'cross_mesh': _cm(
        {'delayed_columns': dc_spec('dcset', OTHER_PIN)})})),
     r"reporting\.cross_mesh\.operator\.delayed_columns: delayed-column set id 'dcset' is given "
     r"twice"),
    # (j) one id namespace and one file per sha256 (C6)
    ('kernel_id_is_a_replica_id', _e(lambda c: c['operator']['delayed_columns']['replicas'][0]
                                     .update(id='r1')), r'duplicate input id: r1'),
    ('set_id_is_a_replica_id', _e(lambda c: c['operator']['delayed_columns'].update(id='r2')),
     r'duplicate input id: r2'),
    ('kernel_id_twice', _e(lambda c: c['operator']['delayed_columns']['replicas'][1]
                           .update(id='k1')), r'duplicate input id: k1'),
    ('kernel_sha_is_a_replica_sha', _e(lambda c: c['operator']['delayed_columns']['replicas'][0]
                                       .update(sha256='0' * 64)),
     r'inputs r1 and k1 pin the same sha256'),
    ('kernel_sha_twice', _e(lambda c: c['operator']['delayed_columns']['replicas'][1]
                            .update(sha256='A' * 64)), r'inputs k1 and k2 pin the same sha256'),
    ('kernel_sha_is_a_gate_sha', _e(lambda c: c['source'].update(gate_records=[
        {'id': 'g', 'path': 'g', 'sha256': 'B' * 64}])), r'pin the same sha256 b{64}'),
    ('kernel_id_is_a_gate_id', _e(lambda c: c['source'].update(gate_records=[
        {'id': 'k2', 'path': 'g', 'sha256': 'e' * 64}])), r'duplicate input id: k2'),
    ('set_id_is_a_kernel_id', _e(lambda c: c['operator']['delayed_columns'].update(id='k1')),
     r'duplicate input id: k1'),
    ('two_sets_share_a_kernel', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_columns': dc_spec('dc2', [KPIN[0]])}])),
     r'duplicate input id: k1'),
    ('second_set_kernel_sha_reused', _e(lambda c: c.update(variants=[
        {'id': 'v', 'delayed_columns': dc_spec('dc2', [dict(KPIN[0], id='k9')])}])),
     r'inputs k1 and k9 pin the same sha256'),
    # the schema
    ('no_set_id', _e(lambda c: c['operator']['delayed_columns'].pop('id')),
     r"'id' is a required property"),
    ('no_kernels', _e(lambda c: c['operator']['delayed_columns'].pop('replicas')),
     r"'replicas' is a required property"),
    ('empty_kernels', _e(lambda c: c['operator']['delayed_columns'].update(replicas=[])),
     r'replicas: \[\] should be non-empty'),
    ('unknown_key', _e(lambda c: c['operator']['delayed_columns'].update(path='dc')),
     r"'path' was unexpected"),
    ('kernel_sha_not_hex', _e(lambda c: c['operator']['delayed_columns']['replicas'][0]
                              .update(sha256='z' * 64)), r'does not match'),
    ('kernel_without_sha', _e(lambda c: c['operator']['delayed_columns']['replicas'][0]
                              .pop('sha256')), r"'sha256' is a required property"),
]


@pytest.mark.parametrize('rid, make, match', LOADER_REFUSALS, ids=[r[0] for r in LOADER_REFUSALS])
def test_w34_loader_refusals(tmp_path, rid, make, match):
    """W3.4 at load time (config.load_tfm_case, ConfigError): (h) grouping
    family or blind and binned (or non-moment: instantaneous, exact) kernel
    policies with the key, on the primary, an inheriting or replacing
    variant and the cross mesh; delayed_kernel instantaneous with the key
    there too (owner 2026-10-23, REV-aa9f779-01: the message names the fix,
    element or a variant's null); (i) a manufactured source (primary, variant,
    even a null variant) and a cross-mesh set exactly when the primary has
    one; (a) a mesh other than the operator's (primary, variant, cross
    mesh); a variant adding the key (or null) to a primary without it;
    the judgment calls (a fixed-source binding on the source or the cross
    mesh, reporting.wp5, absorption modes and detectors); one set id one
    set (C7: other or reordered kernels under the primary's id, on a
    variant or the cross mesh); (j) one id namespace and one file per
    sha256 across replicas, gate records, set ids
    and kernels (C6); the schema. Each differs from an accepted case in
    that item only."""
    with pytest.raises(config.ConfigError, match=match):
        _load(tmp_path, make())


def test_w34_loader_accepts_the_neighbours(tmp_path):
    """The accepted neighbours of the refusals: a variant with null and
    grouping family or blind, or delayed_kernel instantaneous; a variant
    replacing the set with another id; a variant repeating the primary's
    set (same id, same kernels); the cross
    mesh repeating it on C1; a two-moment, gamma or exponential policy; and
    upper-case pins read as lower case."""
    c = load_dict()
    c['operator']['delayed_columns']['replicas'][0]['sha256'] = 'A' * 64
    c['variants'] = [{'id': 'fam', 'grouping': 'family', 'delayed_columns': None},
                     {'id': 'bl', 'grouping': 'blind', 'delayed_columns': None},
                     {'id': 'inst', 'delayed_kernel': 'instantaneous', 'delayed_columns': None},
                     {'id': 'rep', 'delayed_columns': dc_spec('dc2', OTHER_PIN)},
                     {'id': 'same', 'delayed_columns': dc_spec()},
                     {'id': 'gam', 'kernel_policy': 'gamma'},
                     {'id': 'exp', 'kernel_policy': 'exponential'}]
    c['reporting'] = {'cross_mesh': _cm()}
    case = _load(tmp_path, c)
    assert case['operator']['delayed_columns']['replicas'][0]['sha256'] == 'a' * 64
    v = {x['id']: x for x in case['variants']}
    assert v['fam']['delayed_columns'] is None and v['bl']['delayed_columns'] is None
    assert v['inst']['delayed_columns'] is None and v['inst']['delayed_kernel'] == 'instantaneous'
    assert case['operator']['delayed_kernel'] == 'element'
    assert v['rep']['delayed_columns']['id'] == 'dc2'
    assert v['same']['delayed_columns'] == case['operator']['delayed_columns']
    assert v['gam']['delayed_columns'] == case['operator']['delayed_columns']
    assert sorted(case['delayed_columns_sets']) == ['dc2', 'dcset']


def test_w34_loader_resolves_the_key(tmp_path):
    """The resolved key: the mesh defaults to the operator's (source.mesh;
    the cross mesh's for the cross-mesh operator), the kernels in set order
    with their sha256 in lower case and their paths as given; a variant
    inherits the primary's set, replaces it, or gets None (eigen columns,
    C10); delayed_columns_sets holds each set once by id with the kernels'
    paths resolved against the case file; nothing else gains the key."""
    c = load_dict()
    c['operator']['delayed_columns']['replicas'][1]['sha256'] = 'B' * 64
    c['variants'] = [{'id': 'inh', 'kernel_policy': 'gamma'},
                     {'id': 'eig', 'delayed_columns': None},
                     {'id': 'rep', 'delayed_columns': dc_spec('dc2', OTHER_PIN)}]
    c['reporting'] = {'cross_mesh': _cm()}
    case = _load(tmp_path, c)
    want = {'id': 'dcset', 'mesh': 'C2',
            'replicas': [{'id': 'k1', 'path': 'kern/k1', 'sha256': 'a' * 64},
                         {'id': 'k2', 'path': 'kern/k2', 'sha256': 'b' * 64}]}
    assert case['operator']['delayed_columns'] == want
    v = {x['id']: x for x in case['variants']}
    assert v['inh']['delayed_columns'] == want
    assert v['eig']['delayed_columns'] is None
    assert v['rep']['delayed_columns'] == {'id': 'dc2', 'mesh': 'C2',
                                           'replicas': copy.deepcopy(OTHER_PIN)}
    cop = case['reporting']['cross_mesh']['operator']
    assert cop['delayed_columns'] == dict(want, mesh='C1')
    sets = case['delayed_columns_sets']
    assert sorted(sets) == ['dc2', 'dcset']
    anchor = (tmp_path / 'case.yaml').resolve().parent
    assert [k['resolved_path'] for k in sets['dcset']['kernels']] == \
        [str((anchor / 'kern' / f'k{i}').resolve()) for i in (1, 2)]
    assert [k['id'] for k in sets['dcset']['kernels']] == ['k1', 'k2']
    assert [k['sha256'] for k in sets['dcset']['kernels']] == ['a' * 64, 'b' * 64]


def _find_key(obj, key) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(_find_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_find_key(v, key) for v in obj)
    return False


def test_w34_case_without_the_key_gains_nothing(tmp_path):
    """C9: a case without the key (static, with variants and a cross mesh)
    resolves with no delayed_columns anywhere (operator, variants, cross-mesh
    operator, resolved config) and no delayed_columns_sets; its hashes do
    not depend on the key's code path (equal to the base commit's, W3.8)."""
    c = load_dict(key=False)
    c['variants'] = [{'id': 'fam', 'grouping': 'family'}]
    c['reporting'] = {'cross_mesh': _cm({})}
    case = _load(tmp_path, c)
    assert not _find_key({k: v for k, v in case.items() if k != 'source_path'},
                         'delayed_columns')
    assert 'delayed_columns_sets' not in case


def _phys(tmp, edit, name='p') -> tuple:
    c = load_dict()
    edit(c)
    case = config.load_tfm_case(write_case(Path(tmp) / name / 'case.yaml', c))
    return case['physics_sha256'], case['sha256']


def test_w34_physics_hash_holds_the_kernels_in_set_order_with_the_mesh(tmp_path):
    """C8 (the P7b3 rule): physics_sha256 holds a set as its kernels' sha256
    in set order with the mesh: other paths, kernel ids or set id leave it
    (case_sha256 changes), another kernel sha256 or the reversed order change
    it, and the case without the key hashes otherwise; a variant's null and
    its replacement set enter it too."""
    base, cbase = _phys(tmp_path, lambda c: None, 'base')
    paths, cpaths = _phys(tmp_path, lambda c: [k.update(path=f'elsewhere/{k["id"]}')
                                               for k in c['operator']['delayed_columns']
                                               ['replicas']], 'paths')
    ids, _ = _phys(tmp_path, lambda c: [k.update(id=f'x{k["id"]}') for k in
                                        c['operator']['delayed_columns']['replicas']], 'ids')
    sid, _ = _phys(tmp_path, lambda c: c['operator']['delayed_columns'].update(id='other'), 'sid')
    order, _ = _phys(tmp_path, lambda c: c['operator']['delayed_columns'].update(
        replicas=c['operator']['delayed_columns']['replicas'][::-1]), 'order')
    other, _ = _phys(tmp_path, lambda c: c['operator']['delayed_columns']['replicas'][1].update(
        sha256='d' * 64), 'other')
    none, _ = _phys(tmp_path, lambda c: c['operator'].pop('delayed_columns'), 'none')
    upper, _ = _phys(tmp_path, lambda c: c['operator']['delayed_columns']['replicas'][0].update(
        sha256='A' * 64), 'upper')
    assert paths == base == ids == sid == upper and cpaths != cbase
    assert len({base, order, other, none}) == 4
    v_null, _ = _phys(tmp_path, lambda c: c.update(variants=[{'id': 'v',
                                                              'delayed_columns': None}]), 'vn')
    v_inh, _ = _phys(tmp_path, lambda c: c.update(variants=[{'id': 'v'}]), 'vi')
    v_rep, _ = _phys(tmp_path, lambda c: c.update(variants=[{'id': 'v', 'delayed_columns':
                                                             dc_spec('dc2', OTHER_PIN)}]), 'vr')
    assert len({v_null, v_inh, v_rep}) == 3


def test_w34_loader_refusal_exits_2_through_the_cli(tmp_path, capsys):
    """A loader refusal (grouping family with the key) exits 2 with its
    message and writes nothing."""
    c = load_dict()
    c['operator']['grouping'] = 'family'
    out = tmp_path / 'out'
    assert run_tfm.main([str(write_case(tmp_path / 'case.yaml', c)), '--output-dir',
                         str(out)]) == 2
    assert 'pooled grouping only' in capsys.readouterr().err
    assert not out.exists()


# ================================================================ the module's world

X_RERUN = 9                      # the DC3 rerun bin of the merged kernel (5 % column se)
NEG = (3, 5)                     # kernel a: families above nu at (dest, born) (type 0 clipped)


@pytest.fixture(scope='module')
def xw(tmp_path_factory):
    """The world, its exports (901-903 p7b2; 904 without delayed-born births
    in B_STAR; 921 on the necluster build), the gate record of 901-903, and
    the kernels: a (seed 801, prompt score 7 % above nu - delayed, element
    NEG with nu < delayed), b (802, column std 2 %), self (805, the
    self-replacement of 901), nc (807, the necluster build), and the DC3
    merge of 'morig' (801, bin X_RERUN at 5 %) with its rerun (811)."""
    tmp = tmp_path_factory.mktemp('p7b_world')
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        w = World(tmp, mp)
        exps = {s: write_export(w, s, time_scale=TIME_SCALES.get(s)) for s in (901, 902, 903)}
        exps[904] = write_export(w, 904, no_delayed=(B_STAR,))
        exps[921] = write_export(w, 921, build='necluster')
        gate = TF.write_gate_record(tmp, [exps[s] for s in (901, 902, 903)], mp)
        ks = {'a': write_kernel(w, 'ka', 801, kernel_model(0, prompt_factor=1.07, negative=NEG)),
              'b': write_kernel(w, 'kb', 802, kernel_model(1), col_std=np.full(N2, 0.02)),
              'self': write_kernel(w, 'kself', 805, self_model(exps[901].arrays)),
              'nc': write_kernel(w, 'knc', 807, kernel_model(2), build='necluster')}
        cs = np.full(N2, 0.01)
        cs[X_RERUN] = 0.05
        ks['morig'] = write_kernel(w, 'morig', 801, kernel_model(3), col_std=cs)
        ks['mrerun'] = write_kernel(w, 'mrerun', 811, kernel_model(3, bins=[X_RERUN], scale=1.02),
                                    terms=own_terms([X_RERUN]), particles=4000,
                                    rerun={'of_seed': 801, 'bins': [X_RERUN]},
                                    budget_name='rerun')
        out = tmp / 'merged'
        assert TM.main(['delayed-columns', 'merge', '--original', str(ks['morig'].root),
                        '--rerun', str(ks['mrerun'].root), '--out-dir', str(out),
                        '--volumes', str(w.vol)]) == 0
        ks['merged'] = P7T.Kernel(out)
        yield {'world': w, 'tmp': tmp, 'exps': exps, 'gate': gate, 'ks': ks, 'mp': mp,
               'ds': {s: e.open() for s, e in exps.items()},
               'kds': {k: v.open() for k, v in ks.items()},
               'pb': {k: own_per_birth(v) for k, v in ks.items()}}


def test_world_artifacts_open_and_the_card_numbers(xw):
    """The synthetic artifacts open with no refusal; the kernels' source
    bins are the fueled bins (the rerun: X_RERUN), the merged kernel records
    its merge, its rerun bin's histories and DC3; the card's constants (P4's
    61 omega, 1e-2..1e4 rad/s; the residue defaults) are the library's."""
    for k, ds in xw['kds'].items():
        assert ds.producer in readers.DC_PRODUCERS and not ds.checks.refused, k
    for s, ds in xw['ds'].items():
        assert ds.producer in readers.CYL_PRODUCERS and not ds.checks.refused, s
    pb = xw['pb']
    for k in ('a', 'b', 'self', 'nc', 'morig', 'merged'):
        assert np.flatnonzero(pb[k]['mask']).tolist() == FUELED, k
    assert np.flatnonzero(pb['mrerun']['mask']).tolist() == [X_RERUN]
    m = xw['ks']['merged'].m()
    assert m['merge']['bins'] == [X_RERUN] and m['dc_checks']['pass']['DC3'] is True
    h = pb['merged']['histories']
    assert h[X_RERUN] == 40000.0 and h[0] == pytest.approx(10000.0 / 7, rel=1e-15)
    assert config.TFM_RESIDUE_DEFAULTS == RESIDUE_DEFAULTS
    assert readers.TFM_MSRE_DC_SOURCE_MESH == 'C2'
    np.testing.assert_array_equal(own_omega(), np.logspace(-2.0, 4.0, 61))


# ================================================================ W3.4: the binding

BIND_CHECKS = ['delayed_columns_inputs', 'delayed_columns_mesh', 'delayed_columns_build',
               'delayed_columns_opt_in', 'delayed_columns_families', 'delayed_columns_data',
               'delayed_columns_independence', 'delayed_columns_coverage']


def _bind(kds, dss, mesh='C2', **kw):
    return V.bind_delayed_columns(list(kds), list(dss), mesh=mesh, **kw)


def _refused(kds, dss, check, match, mesh='C2'):
    """The binding refuses (TFMDataError) by ``check`` whose detail matches."""
    with pytest.raises(TFMDataError) as ei:
        _bind(kds, dss, mesh)
    rec = ei.value.record
    assert rec is not None and check in rec.refusals, (rec.refusals if rec else None)
    import re
    assert re.search(match, rec.checks[check]['detail']), rec.checks[check]['detail']
    return rec


def _three(xw):
    return [xw['ds'][s] for s in (901, 902, 903)]


def test_w34_binding_accepts_a_set_and_records_it(xw):
    """A two-kernel set on the three replicas binds on C2 and C1: every
    check passes (independence with two kernels), the columns cover the
    fueled bins (C1: their parents), the member columns are the kernels',
    the histories the sums of the kernels' born histories; one kernel skips
    the independence check."""
    k = xw['kds']
    b = _bind([k['a'], k['b']], _three(xw), ids=['k1', 'k2'], set_id='dcset')
    assert [n for n in BIND_CHECKS if b.record.checks[n]['status'] != 'pass'] == []
    assert b.is_kernel_set and b.ids == ['k1', 'k2'] and b.set_id == 'dcset'
    assert b.columns.bins.tolist() == FUELED and len(b.member_columns) == 2
    pa, pbb = xw['pb']['a'], xw['pb']['b']
    np.testing.assert_array_equal(b.histories, pa['histories'] + pbb['histories'])
    d = b.describe()
    assert d['kernel_ids'] == ['k1', 'k2'] and d['aggregation'] is None
    assert d['npz_sha256'] == [sha256(xw['ks']['a'].npz), sha256(xw['ks']['b'].npz)]
    b1 = _bind([k['a'], k['b']], _three(xw), mesh='C1')
    assert b1.columns.bins.tolist() == SRC1 and b1.describe()['aggregation'] == V.DC_AGGREGATION
    h1 = sum(load_npz(xw['ks'][x].npz)['C1_born_histories'] for x in ('a', 'b'))
    np.testing.assert_array_equal(b1.histories, h1)
    one = _bind([k['a']], _three(xw))
    assert one.record.checks['delayed_columns_independence']['status'] == 'skip'
    assert not one.is_kernel_set and one.member_columns == []


def test_w34_binding_mesh_descriptor(xw):
    """(a) exports whose mesh descriptor differs (the origin of both meshes
    moved by 0.5 cm in z; every other check passes) are refused by
    delayed_columns_mesh, on C2 and on C1."""
    e = write_export(xw['world'], 931, origin=(0.0, 0.0, 0.5))
    ds = e.open()
    assert not ds.checks.refused
    for mesh in ('C2', 'C1'):
        rec = _refused([xw['kds']['a']], [ds], 'delayed_columns_mesh',
                       r'descriptor \(type, edges, origin, dims\) differs from the exports',
                       mesh)
        assert rec.refusals == ['delayed_columns_mesh']


def test_w34_binding_build_p7b2_and_necluster(xw):
    """(b) a necluster kernel on p7b2 exports and a p7b2 kernel on
    necluster exports are refused (one named build), as is a set whose
    kernels differ in build; a necluster kernel on necluster exports binds."""
    k, d = xw['kds'], xw['ds']
    for kern, rep in ((k['nc'], d[901]), (k['a'], d[921])):
        rec = _refused([kern], [rep], 'delayed_columns_build', r'not of one named build')
        assert rec.refusals == ['delayed_columns_build']
    rec = _refused([k['a'], k['nc']], [d[901]], 'delayed_columns_build', r'not of one named build')
    assert 'delayed_columns_build' in rec.refusals
    ok = _bind([k['nc']], [d[921]])
    assert ok.record.checks['delayed_columns_build']['status'] == 'pass'


def _with_manifest(ds, fn):
    """A shallow copy of a dataset whose manifest is edited in memory."""
    c = copy.copy(ds)
    c.manifest = copy.deepcopy(ds.manifest)
    fn(c.manifest)
    return c


def test_w34_binding_build_values_not_only_the_name(xw):
    """(b) the three values, not only the name: a replica naming p7b2 whose
    run binary carries another libopenmc sha256 (in memory: the record as a
    registry change would leave it) is refused; an unknown build name too."""
    k, d = xw['kds'], xw['ds']
    rep = _with_manifest(d[901], lambda m: m['openmc_run_binary']['libopenmc'].update(
        sha256='3' * 64))
    _refused([k['a']], [rep], 'delayed_columns_build', r"is not the build 'p7b2'")
    kern = _with_manifest(k['a'], lambda m: m.update(build_name='p7b3'))
    _refused([kern], [d[901]], 'delayed_columns_build', r"unknown build name 'p7b3'")


@pytest.mark.parametrize('edit, why', [
    (lambda m: m.update(secondary_birth_inheritance=False), 'settings line'),
    (lambda m: m['statepoint_opt_in_attribute'].update(value=0), 'state-point attribute off'),
    (lambda m: m.update(statepoint_opt_in_attribute=None), 'state-point attribute missing')],
    ids=['settings', 'attribute_off', 'attribute_missing'])
def test_w34_binding_opt_in(xw, edit, why):
    """(c) a kernel whose run lacks the opt-in, by its settings line or its
    state-point attribute (in memory: the validator refuses such a kernel
    on disk, below through the CLI), is refused by delayed_columns_opt_in."""
    kern = _with_manifest(xw['kds']['a'], edit)
    rec = _refused([kern], [xw['ds'][901]], 'delayed_columns_opt_in',
                   r'lacks the birth-inheritance opt-in')
    assert rec.refusals == ['delayed_columns_opt_in'], why


def test_w34_binding_family_count(xw):
    """(d) a kernel with another family count than the exports' (5, in
    memory) is refused by delayed_columns_families."""
    kern = copy.copy(xw['kds']['a'])
    kern.n_families = 5
    rec = _refused([kern], [xw['ds'][901]], 'delayed_columns_families',
                   r"family count differs from the exports")
    assert rec.refusals == ['delayed_columns_families']


def test_w34_binding_coverage(xw):
    """(e) a kernel without a column at bin 3 (its source bins all fueled
    bins but 3) is refused on a replica with eigen delayed-born births in
    bin 3, also when only one of the bound replicas has them; it binds on a
    replica without delayed-born births there, on C2 and C1."""
    w = xw['world']
    sub = [b for b in FUELED if b != 3]
    kern = write_kernel(w, 'ksub', 841, kernel_model(4, bins=sub), terms=own_terms(sub)).open()
    e3 = write_export(w, 941, no_delayed=(3,)).open()
    rec = _refused([kern], [xw['ds'][901]], 'delayed_columns_coverage',
                   r'bins with eigen delayed-born births and no column')
    assert rec.checks['delayed_columns_coverage']['values'][xw['ds'][901].label][
        'without_column'] == [3]
    rec = _refused([kern], [e3, xw['ds'][902]], 'delayed_columns_coverage', xw['ds'][902].label
                   .replace('.', r'\.'))
    v = rec.checks['delayed_columns_coverage']['values']
    assert v[e3.label]['n_without_column'] == 0 and v[xw['ds'][902].label]['without_column'] == [3]
    for mesh in ('C2', 'C1'):
        b = _bind([kern], [e3], mesh)
        assert b.record.checks['delayed_columns_coverage']['status'] == 'pass', mesh
    assert _bind([kern], [e3], 'C1').columns.bins.tolist() == [0, 3]


def _fresh_export(xw, seed, fn=None, run_file=None):
    """A copy of export ``seed`` (its manifest edited by fn; run_file:
    (name, fn, link) of its run directory)."""
    e = xw['exps'][seed]
    root = xw['tmp'] / f'copy_{seed}_{len(list(xw["tmp"].glob("copy_*")))}' / 'export'
    shutil.copytree(e.root, root)
    run = root.parent / 'run'
    shutil.copytree(e.run_dir, run)
    c = P2T.Export(root, run, e.arrays, e.meshes)

    def relink(m):
        for link, name in (('run_info', 'run_info.json'), ('spec', 'msre_eigen_spec.json'),
                           ('run_record', 'msre_eigen_run.json')):
            m[link]['path'] = str(run / name)
    c.edit(relink)
    if fn is not None:
        c.edit(fn)
    if run_file is not None:
        c.edit_run_file(*run_file)
    return c


@pytest.mark.parametrize('what', ['deck', 'xs', 'volume_json', 'volume_npz', 'volume_missing'])
def test_w34_binding_deck_xs_and_volume_record(xw, what):
    """(f) the deck, cross-section index and volume record (json and npz)
    sha256 must equal the exports': an export copy whose manifest records
    another volume record (json or npz sha256, or none) opens and is
    refused; another deck or index (in memory on the replica: the validator
    pins the index, and the deck is the spec's) is refused, each by
    delayed_columns_data naming the key."""
    key = {'deck': 'deck_sha256', 'xs': 'cross_sections_sha256',
           'volume_json': 'volume_record_sha256', 'volume_npz': 'volume_record_npz_sha256',
           'volume_missing': 'volume_record_sha256'}[what]
    if what == 'deck':
        rep = _with_manifest(xw['ds'][901], lambda m: m.update(deck_sha256='e' * 64))
    elif what == 'xs':
        rep = _with_manifest(xw['ds'][901], lambda m: m['cross_sections'].update(sha256='f' * 64))
    else:
        def fn(m):
            if what == 'volume_json':
                m['volume_record']['sha256'] = '9' * 64
            elif what == 'volume_npz':
                m['volume_record']['npz']['sha256'] = '8' * 64
            else:
                m['volume_record'] = {'fueled_tau': FUELED_TAU}
        rep = _fresh_export(xw, 901, fn).open()
        assert not rep.checks.refused
    rec = _refused([xw['kds']['a']], [rep], 'delayed_columns_data', key)
    assert rec.refusals == ['delayed_columns_data']


def _independence(xw, kern, match):
    rec = _refused([xw['kds']['a'], kern], [xw['ds'][901]], 'delayed_columns_independence',
                   match)
    return rec


def test_w34_binding_independence_seed_and_statepoint(xw):
    """(g) kernels sharing a seed, or a state point (another seed whose run
    left the same state-point bytes), are refused; two seeds bind (the
    budget compared without the seed, B15)."""
    w = xw['world']
    same_seed = write_kernel(w, 'kseed', 801, kernel_model(5)).open()
    rec = _independence(xw, same_seed, r'seeds not distinct')
    assert rec.refusals == ['delayed_columns_independence']
    shared = write_kernel(w, 'ksp', 806, kernel_model(5), statepoint_of=xw['ks']['a'].run).open()
    assert shared.statepoint_sha256 == xw['kds']['a'].statepoint_sha256
    _independence(xw, shared, r'statepoint sha256 not distinct')
    ok = _bind([xw['kds']['a'], xw['kds']['b']], [xw['ds'][901]])
    assert ok.record.checks['delayed_columns_independence']['values']['budget'] == {
        x: {'n_particles': 1000, 'n_batches': 10, 'n_realizations': 10} for x in ok.ids}


def test_w34_binding_independence_source_table(xw):
    """(g) the source table: other bins (a kernel without bin 3's terms) or
    other strengths (per-bin strengths not equal) without a DC3 merge are
    refused; with a recorded merge in the set other strengths bind, other
    terms (the basket term of bin 4 dropped, the same bins) are refused."""
    w = xw['world']
    sub = [b for b in FUELED if b != 3]
    k_sub = write_kernel(w, 'ksub2', 842, kernel_model(4, bins=sub), terms=own_terms(sub)).open()
    _independence(xw, k_sub, r'the source tables differ \(bins, materials or edges\)')
    st = {b: 1.0 + 0.01 * b for b in FUELED}
    k_str = write_kernel(w, 'kstr', 843, kernel_model(6), terms=own_terms(strengths=st)).open()
    _independence(xw, k_str, r'differ in their strengths \(no DC3 merge recorded\)')
    merged = xw['kds']['merged']
    ok = _bind([merged, k_str], [xw['ds'][901]])
    assert ok.record.checks['delayed_columns_independence']['values']['merged'] is True
    k_nob = write_kernel(w, 'knob', 844, kernel_model(6), terms=own_terms(drop={(4, 32)})).open()
    rec = _refused([merged, k_nob], [xw['ds'][901]], 'delayed_columns_independence',
                   r'the source tables differ \(bins, materials or edges\)')
    assert 'strengths' not in rec.checks['delayed_columns_independence']['detail']


def test_w34_binding_independence_energy_layout_budget(xw):
    """(g) another source energy array, another tally layout (tallies.xml)
    or another budget (2000 particles) is refused."""
    w = xw['world']
    k_en = write_kernel(w, 'ken', 851, kernel_model(7), spec_edit=lambda s: s['source'].update(
        energy_sha256='0' * 64)).open()
    _independence(xw, k_en, r'the source energy arrays differ')
    k_tl = write_kernel(w, 'ktl', 852, kernel_model(7), common_inputs=False).open()
    _independence(xw, k_tl, r'the tally layouts differ')
    k_bud = write_kernel(w, 'kbud', 853, kernel_model(7), particles=2000).open()
    _independence(xw, k_bud, r'the budgets differ other than the seed')


def test_w34_binding_inputs(xw, tmp_path):
    """(i) a solid-fuel (TRIGA TFM-B P3) export, an eigenvalue export in the
    kernels' place, no kernel, and repeated kernel ids are refused by
    delayed_columns_inputs."""
    triga = tfm.open_artifact(TB.make(tmp_path, 'p3', seed=1, build=TB.BUILD_2).root)
    k = xw['kds']
    _refused([k['a']], [triga], 'delayed_columns_inputs', r'need fuel-salt .* refused on')
    _refused([xw['ds'][902]], [xw['ds'][901]], 'delayed_columns_inputs',
             r'not validated TFM-MSRE delayed-column kernels')
    _refused([], [xw['ds'][901]], 'delayed_columns_inputs', r'no kernel')
    with pytest.raises(TFMDataError) as ei:
        V.bind_delayed_columns([k['a'], k['b']], [xw['ds'][901]], mesh='C2', ids=['k', 'k'])
    assert 'kernel ids not unique' in ei.value.record.checks['delayed_columns_inputs']['detail']


# ================================================================ W3.2: state set and shares

def _cols_of(pb):
    c = pb['cols']
    return c['cols'], c['mom'], c['tot']


def _own_T(xw, seed, pb=None):
    """(T eigen (C + 1, n, n) of export ``seed``, T replaced of per-birth
    arrays pb or None)."""
    mom, tot = own_moments_by_type(xw['exps'][seed].arrays)
    t_eig = own_means(mom, tot)
    if pb is None:
        return t_eig, None
    _, kmom, ktot = _cols_of(pb)
    return t_eig, own_means(kmom, ktot)


def _op(xw, seed, cols, mesh='C2', **kw):
    kw = dict(dict(P4_OPERATOR), **kw)
    return build_operator(xw['ds'][seed], mesh, delayed_columns=cols, **kw)


def test_w32_state_at_b_star_and_its_k0_column(xw):
    """W3.2: on the export without delayed-born births in B_STAR, kernel a
    (a column there): the operator has a delayed-born state at B_STAR (and
    at every fueled bin: 7 prompt-born and 7 delayed-born states); its K0
    column equals the own per-birth column within 1e-14 per entry, the
    prompt rows (type 0 = nu - sum of the families, clipped; not the prompt
    score, 7 % above it) included, and so does every column of K0 against
    the own operator (eigen prompt-born columns, replaced delayed-born ones;
    normalization none)."""
    b = _bind([xw['kds']['a']], [xw['ds'][904]])
    op = _op(xw, 904, b.columns, normalization='none')
    assert op.idx[1].tolist() == FUELED and op.idx[0].tolist() == FUELED
    assert B_STAR in op.idx[1] and op.n_states == 14
    cols = xw['pb']['a']['cols']['cols']
    own = OwnOp(xw['exps'][904].arrays, cols, xw['pb']['a']['mask'])
    assert own.states == [(int(g), int(d)) for g, d in zip(op.state_group, op.state_bin)]
    k0 = np.asarray(op.K0())
    j = int(op.off[1]) + op.idx[1].tolist().index(B_STAR)
    got, want = k0[:, j], own.column(1, B_STAR)
    assert np.all(np.abs(got - want) <= W32_COL * np.abs(want)), (got, want)
    assert np.all((got == 0) == (want == 0))
    pr = xw['pb']['a']['prompt_nu_fission']
    rows0 = [r for r, (g, d) in enumerate(own.states) if g == 0]
    score = np.array([pr[own.states[r][1], B_STAR] for r in rows0])
    assert np.max(np.abs(got[rows0] / score - 1.0)) > 0.06          # not the prompt score
    rel = np.abs(k0 - own.K0) / np.where(own.K0 != 0, np.abs(own.K0), 1.0)
    assert float(rel.max()) <= W32_COL and np.array_equal(k0 == 0, own.K0 == 0)
    assert cols[0, NEG[0], NEG[1]] == 0.0                            # clipped at 0


def test_w32_recorded_shares_against_the_own_perron_vector(xw):
    """W3.2: the recorded replaced-state birth share (sum of x0 over the
    delayed-born states, sum x0 = 1) and new-state share (x0 at B_STAR, the
    one state the eigen operator lacks) equal the own Perron vector's sums
    within 1e-14; the operator's x0 is the own one."""
    b = _bind([xw['kds']['a']], [xw['ds'][904]])
    op = _op(xw, 904, b.columns)
    own = OwnOp(xw['exps'][904].arrays, xw['pb']['a']['cols']['cols'], xw['pb']['a']['mask'])
    rec = op.record()['delayed_columns']
    assert abs(rec['replaced_state_birth_share'] - own.replaced_share) <= W32_SHARE
    assert abs(rec['new_state_birth_share'] - own.new_share) <= W32_SHARE
    assert rec['n_new_states'] == 1 and rec['new_state_bins'] == [B_STAR]
    assert rec['n_replaced_states'] == len(FUELED)
    assert 0 < own.new_share < own.replaced_share < 0.05
    assert float(np.max(np.abs(np.asarray(op.x0) - own.x0))) <= 1e-14
    assert abs(op.k / own.k - 1.0) <= 1e-13


def test_w32_eigen_delayed_births_without_a_column_are_refused(xw):
    """W3.2 / (e) in the operator: columns without bin 3 on export 901
    (eigen delayed-born births in 3) are refused (TFMDataError naming the
    bin); on the export without delayed-born births in 3 they build."""
    sub = [b for b in FUELED if b != 3]
    pb = copy.deepcopy(xw['pb']['a'])
    pb['mask'] = np.isin(np.arange(N2), sub)
    for k in BORN_AXIS:
        x = np.moveaxis(pb[k], BORN_AXIS[k], -1)
        x[..., 3] = 0.0
    cols = own_dc([pb])
    with pytest.raises(TFMDataError, match=r'1 bins with eigen delayed-born births have no '
                                           r'column \[3\]'):
        _op(xw, 901, cols)
    e3 = write_export(xw['world'], 942, no_delayed=(3,))
    op = build_operator(e3.open(), 'C2', delayed_columns=cols, **P4_OPERATOR)
    assert 3 not in op.idx[1] and 3 in op.idx[0]


def test_w32_parameters_against_the_own_operator(xw):
    """beta_f^op = psi^T G_f x0/k and Lambda_c^op = psi^T (sum_i G_i o T_i)
    x0/k (T the declared means: the replaced elements' own moments, the
    total moments at FALLBACK) within 1e-12 of the own operator's, and the
    P3 convention's beta with the replaced columns weighted by the eigen
    birth fraction of their bin within 1e-13; the record names the set."""
    b = _bind([xw['kds']['a']], [xw['ds'][904]], set_id='sa')
    op = _op(xw, 904, b.columns)
    t_eig, t_rep = _own_T(xw, 904, xw['pb']['a'])
    own = OwnOp(xw['exps'][904].arrays, xw['pb']['a']['cols']['cols'], xw['pb']['a']['mask'],
                T_eig=t_eig, T_rep=t_rep)
    par = op.parameters()
    beta = np.array(par['operator']['beta_by_family'])
    assert np.max(np.abs(beta / own.beta - 1.0)) <= 1e-12
    assert abs(par['operator']['Lambda_c_s'] / own.lambda_c - 1.0) <= 1e-12
    p3 = np.array(par['p3']['beta_by_family'])
    assert np.max(np.abs(p3 / own.beta_p3 - 1.0)) <= 1e-13
    rec = op.record()['delayed_columns']
    assert rec['label'] == 'sa:C2' and rec['source']['set_id'] == 'sa'
    assert rec['n_bins_with_column'] == len(FUELED)


def test_w32_no_absorption_with_replaced_columns(xw):
    """Absorption data are not carried on an operator with replaced columns
    (the export's born-type absorption moments make op.absorption on the
    eigen operator, none with the key), so the absorption mode is refused
    there."""
    b = _bind([xw['kds']['a']], [xw['ds'][901]])
    plain = _op(xw, 901, None)
    op = _op(xw, 901, b.columns)
    assert plain.absorption is not None and op.absorption is None
    omega = own_omega(OMEGA_SHORT)
    with pytest.raises((ValueError, TFMDataError), match='absorption'):
        tfm.solve(op, omega, [tfm.AbsorptionMode()])
    with pytest.raises((ValueError, TFMDataError), match='absorption'):
        tfm.solve(op, omega, None, [tfm.Detector('absorption')])


@pytest.mark.parametrize('kw, exc, match', [
    ({'grouping': 'family'}, TFMDataError, r'pooled grouping only'),
    ({'grouping': 'blind'}, TFMDataError, r'pooled grouping only'),
    ({'kernel_policy': 'instantaneous'}, ValueError, r'eigenvalue-moment forms'),
    ({'kernel_policy': 'two_moment>instantaneous'}, ValueError, r'eigenvalue-moment forms')],
    ids=['family', 'blind', 'instantaneous', 'two_moment_then_instantaneous'])
def test_w34_operator_refusals(xw, kw, exc, match):
    """The operator refuses replaced columns with another grouping or a
    policy with a non-moment form (the loader refuses them first)."""
    b = _bind([xw['kds']['a']], [xw['ds'][901]])
    with pytest.raises(exc, match=match):
        _op(xw, 901, b.columns, **kw)


# ================================================================ W3.3: kernels and C1

def _replaced_values(op, s):
    """{type i: (elements (d n + b), F(s))} of the replaced elements."""
    nn = op.n_bins * op.n_bins
    out = {}
    for b in op.blocks:
        r = b.uelem >= nn
        if r.any():
            out[b.i] = (b.uelem[r] - nn, np.asarray(b.kernel.F(s))[r], b.form_of[r],
                        b.moment_fallback[r])
    return out


@pytest.mark.parametrize('policy', ['two_moment', 'gamma', 'exponential'])
@pytest.mark.parametrize('shapes', ['own', 'pooled'])
def test_w33_replaced_kernel_values_against_the_own_kernels(xw, policy, shapes):
    """W3.3: every replaced element's kernel value at P4's 61 omega equals
    the own kernel of the policy's form from kernel a's own moments of that
    element (M1/M0 and M0 M2/M1^2 - 1; the total moments at FALLBACK, its
    fallback flag set), within 1e-13 relative per element, whatever the
    shape source (pooled: the three replicas' pooled moments, whose c2 the
    eigen elements take); the branches delay, gamma and H2 all occur."""
    b = _bind([xw['kds']['a']], [xw['ds'][901]])
    sm = None if shapes == 'own' else pool_moment_sets([moment_set(xw['ds'][s], 'C2')
                                                        for s in (901, 902, 903)])
    op = _op(xw, 901, b.columns, kernel_policy=policy, shape_moments=sm)
    _, kmom, ktot = _cols_of(xw['pb']['a'])
    worst, seen_fb, n_el = 0.0, 0, 0
    for w in own_omega():
        s = 1j * w
        for i, (el, val, form, fb) in _replaced_values(op, s).items():
            d, bb = np.divmod(el, N2)
            m = kmom[i][:, d, bb]
            miss = ~((m[0] > 0) & (m[1] > 0))
            m = np.where(miss[None, :], ktot[:, d, bb], m)
            ref = own_F(policy, m[0], m[1], m[2], s)
            assert np.all(np.isfinite(ref))
            worst = max(worst, float(np.max(np.abs(val - ref) / np.abs(ref))))
            assert set(form) == {policy}
            assert np.array_equal(fb, miss)
            seen_fb += int(miss.sum())
            n_el += el.size
    assert worst <= W33_KER, worst
    assert seen_fb == len(own_omega()) and n_el > 7 * 40 * len(own_omega())
    c2 = kmom[:, 0] * kmom[:, 2] / np.where(kmom[:, 1] > 0, kmom[:, 1] ** 2, 1.0) - 1.0
    used = c2[xw['pb']['a']['cols']['cols'] > 0]
    assert {round(float(x), 6) for x in used} >= {0.0, 0.35, 1.0, 2.5}


def test_w33_replaced_kernels_differ_from_the_eigen_ones(xw):
    """The replaced elements' own kernels are not the eigen elements' of the
    same (type, dest, born): kernel a's means are 1.1e-3 s and more against
    the export's 3e-4 s."""
    b = _bind([xw['kds']['a']], [xw['ds'][901]])
    op = _op(xw, 901, b.columns)
    t_eig, t_rep = _own_T(xw, 901, xw['pb']['a'])
    nn = N2 * N2
    for blk in op.blocks:
        r = blk.uelem >= nn
        el = blk.uelem[r] - nn
        d, bb = np.divmod(el, N2)
        mean = np.asarray(blk.kernel.mean)[r]
        np.testing.assert_allclose(mean, t_rep[blk.i][d, bb], rtol=1e-14)
        assert np.min(mean / t_eig[blk.i][d, bb]) > 2.0


def test_w33_a_refused_element_is_refused(xw):
    """An element with c2 = -5e-11 (inside DC4's Cauchy-Schwarz 1e-10, below
    two_moment's -64 eps) is refused by the operator with the two_moment
    and gamma forms (TFMDataError naming the replaced elements) and taken
    by the exponential form."""
    k = write_kernel(xw['world'], 'kref', 861, kernel_model(0, refused=(3, 0, 1))).open()
    b = _bind([k], [xw['ds'][901]])
    for policy in ('two_moment', 'gamma'):
        with pytest.raises(TFMDataError, match=r'replaced delayed-born elements refused'):
            _op(xw, 901, b.columns, kernel_policy=policy)
    _op(xw, 901, b.columns, kernel_policy='exponential')


AGG_KEYS = ('nu_fission', 'prompt_nu_fission', 'absorption', 'delayed_nu_fission',
            'nu_fission_mom', 'prompt_nu_fission_mom', 'absorption_mom', 'delayed_nu_fission_mom')


def _last2(a, ax):
    """The array with (dest, born) (axes ax - 1, ax) moved to the last two axes."""
    return np.moveaxis(a, (ax - 1, ax), (-2, -1))


def test_w33_c1_share_weights_reproduce_the_raw_c1_columns(xw):
    """W3.3 (DC2 (b) in per-birth form): the C2 per-birth arrays of kernels
    a and merged aggregated onto C1 with the source shares as weights
    (msrnoise.tfm.validate.per_birth_weights and aggregate_per_birth, and
    the own loops) reproduce the kernels' raw C1 per-birth arrays (C1 tally
    / C1 share) within 1e-12 x max|array|; with V_salt_eq weights they do
    not (the shares are equal per C2 bin, the salt is not)."""
    for kk in ('a', 'merged'):
        pb2, pb1 = xw['pb'][kk], own_per_birth(xw['ks'][kk], 'C1')
        share2 = pb2['share']          # merged: the original's (per-birth values kept)
        w = V.per_birth_weights(share2, pb2['mask'], NM, N1)
        for key in AGG_KEYS:
            ax = BORN_AXIS[key]
            a2, a1 = _last2(pb2[key], ax), _last2(pb1[key], ax)
            lib = V.aggregate_per_birth(a2, NM, N1, w)
            own = own_aggregate(a2, share2, pb2['mask'])
            assert _rel(lib, a1) <= W33_RAW_C1, (kk, key)
            assert _rel(own, a1) <= W33_RAW_C1, (kk, key)
            salt = own_aggregate(a2, VEQ2, pb2['mask'])
            assert _rel(salt, a1) > 1e-6, (kk, key)


def test_w33_c1_binding_is_the_salt_weighted_aggregation(xw):
    """W3.3 / Q33: the binding's C1 columns, moments and total moments are
    the own V_salt_eq-weighted aggregation of the pooled C2 per-birth
    columns over each C1 bin's fueled source sub-bins (the sliver bin 7,
    salt below the threshold, has no weight in C1 bin 2), destinations
    summed by nesting, within 1e-14 x max|array|; one kernel and a set of
    two (pooled first, then aggregated); the C1 operator has the C1 states."""
    for keys in (('a',), ('a', 'b')):
        b1 = _bind([xw['kds'][k] for k in keys], [xw['ds'][901]], mesh='C1')
        own = own_dc([xw['pb'][k] for k in keys], mesh='C1')
        assert b1.columns.bins.tolist() == own.bins.tolist() == SRC1
        for attr in ('columns', 'moments', 'total_moments'):
            assert _rel(getattr(b1.columns, attr), getattr(own, attr)) <= W33_OWN_C1, (keys, attr)
        op = build_operator(xw['ds'][901], 'C1', delayed_columns=b1.columns, **P4_OPERATOR)
        assert op.idx[1].tolist() == SRC1
    cols = xw['pb']['a']['cols']['cols']
    m = xw['pb']['a']['mask']
    w_all = np.where(NM == 2, VEQ2, 0.0)
    w_all = w_all / w_all.sum()
    every = np.zeros_like(b1.columns.columns[:, :, 2])
    for b in (3, SLIVER):
        for d in range(N2):
            every[:, NM[d]] += w_all[b] * cols[:, d, b]
    got = _bind([xw['kds']['a']], [xw['ds'][901]], mesh='C1').columns.columns[:, :, 2]
    assert _rel(every, got) > 1e-10 and m[3] and not m[SLIVER]


# ================================================================ W3.5: the pooled kernel

def test_w35_pooled_kernel_is_the_mean(xw):
    """W3.5: the pooled columns, moments and total moments of kernels a and
    b (equal histories) are the own plain mean of their per-birth arrays
    (type 0 formed after pooling) within 1e-15 x max|array|; the member
    columns are each kernel's own."""
    b = _bind([xw['kds']['a'], xw['kds']['b']], [xw['ds'][901]])
    own = own_dc([xw['pb']['a'], xw['pb']['b']])
    for attr in ('columns', 'moments', 'total_moments'):
        assert _rel(getattr(b.columns, attr), getattr(own, attr)) <= W35_POOL, attr
    for mc, kk in zip(b.member_columns, ('a', 'b')):
        o = own_dc([xw['pb'][kk]])
        for attr in ('columns', 'moments', 'total_moments'):
            assert _rel(getattr(mc, attr), getattr(o, attr)) <= W35_POOL, (kk, attr)
    assert _rel(b.columns.columns, own_dc([xw['pb']['a']]).columns) > 1e-3


def test_w35_pooled_kernel_with_a_merge_weights_the_histories(xw):
    """W3.5 / 4.2: with the DC3-merged kernel (bin X_RERUN: 40000 rerun
    histories against 10000/7) the pooled per-birth arrays are the
    histories-weighted mean per born bin (the plain mean elsewhere) within
    1e-15 x max|array|, not the plain mean at X_RERUN; the binding records
    unequal histories."""
    pm, pbb = xw['pb']['merged'], xw['pb']['b']
    b = _bind([xw['kds']['merged'], xw['kds']['b']], [xw['ds'][901]])
    h = np.stack([pm['histories'], pbb['histories']])
    tot = h.sum(axis=0)
    w = np.divide(h, tot, out=np.zeros_like(h), where=tot > 0)
    own = own_dc([pm, pbb], weights=list(w))
    plain = own_dc([pm, pbb])
    for attr in ('columns', 'moments', 'total_moments'):
        assert _rel(getattr(b.columns, attr), getattr(own, attr)) <= W35_POOL, attr
    assert _rel(b.columns.columns[:, :, X_RERUN], plain.columns[:, :, X_RERUN]) > 1e-3
    assert b.columns.record['equal_histories'] is False
    assert abs(w[0, X_RERUN] - 40000.0 / (40000.0 + 10000.0 / 7)) <= 1e-15


def test_w35_pooled_column_se_in_quadrature(xw):
    """The pooled column's standard error per born bin is
    sqrt(sum_k w_k^2 sd_k^2) of the kernels' per-birth column sds (1 % and
    2 %), relative to the pooled column, within 1e-14; not the linear sum."""
    pa, pbb = xw['pb']['a'], xw['pb']['b']
    b = _bind([xw['kds']['a'], xw['kds']['b']], [xw['ds'][901]])
    m = pa['mask']
    sd = np.sqrt((0.5 * pa['column_std'][m]) ** 2 + (0.5 * pbb['column_std'][m]) ** 2)
    col = 0.5 * (pa['column'][m] + pbb['column'][m])
    got = np.asarray(b.pooled_column_rel_se)
    np.testing.assert_allclose(got[m], sd / col, rtol=1e-14)
    lin = (0.5 * pa['column_std'][m] + 0.5 * pbb['column_std'][m]) / col
    assert np.min(lin / got[m]) > 1.2
    assert np.all(got[~m] == -1.0)


# ================================================================ the CLI cases

def _src(xw, seeds, identity=True) -> dict:
    src = {'kind': 'exports', 'mesh': 'C2',
           'replicas': [{'id': f'r{s}', 'path': str(xw['exps'][s].root),
                         'sha256': sha256(xw['exps'][s].npz)} for s in seeds]}
    if identity:
        src['gate_records'] = [{'id': 'g', 'path': str(xw['gate']['path']),
                                'sha256': xw['gate']['sha256']}]
    return src


def dc_case(xw, seeds, *, kernels=None, set_id='dcset', variants=(), identity=False,
            statistics=False, cross=False, omega=OMEGA_P4, name='p7b', flow=None,
            cross_flow=None, operator=None) -> dict:
    """A static (or flowing) exports case of this world: P4's operator
    configuration, MODES and DETS on REGIONS, the set ``kernels`` ({id:
    Kernel}) or none, optional identity (the gate record, additivity),
    statistics with P4's band, and the cross mesh C1 (with the set when the
    primary has it)."""
    dc = None if kernels is None else {'id': set_id, 'replicas': [kernel_pin(k, kid) for kid, k
                                                                  in kernels.items()]}
    op = dict(P4_OPERATOR, **(operator or {}))
    if dc is not None:
        op['delayed_columns'] = dc
    if flow is not None:
        op['flow'] = flow
    c = {'name': name, 'source': _src(xw, seeds, identity), 'frequency': dict(omega),
         'operator': op, 'variants': copy.deepcopy(list(variants)),
         'regions': copy.deepcopy(REGIONS), 'modes': copy.deepcopy(MODES),
         'detectors': copy.deepcopy(DETS), 'outputs': {'format': 'npz', 'dir': 'unused'}}
    if not c['variants']:
        c.pop('variants')
    if identity:
        c['verification'] = {'identity': {'gate_record': 'g',
                                          'additivity': copy.deepcopy(ADDITIVITY)}}
    rep = {}
    if statistics:
        rep['statistics'] = {'pooled_estimate': True, 'loo': True,
                             'band': {'k_stat': 2.0, 'pooled_bias_above_rad_s': 1.0e+2}}
    if cross:
        cop = {} if dc is None else {'delayed_columns': copy.deepcopy(dc)}
        if cross_flow is not None:
            cop['flow'] = cross_flow
        rep['cross_mesh'] = {'id': 'C1x', 'mesh': 'C1', 'modes': ['nu', 'src'],
                             'detectors': ['births', 'production'], 'operator': cop}
    if rep:
        c['reporting'] = rep
    return c


def run_case(case, d: Path) -> dict:
    p = write_case(Path(d) / 'case.yaml', case)
    out = Path(d) / 'out'
    rc = run_tfm.main([str(p), '--output-dir', str(out)])
    res = {'rc': rc, 'out': out, 'case_path': p}
    if (out / 'manifest.json').is_file():
        res.update(m=manifest(out), z=load_npz(out / 'tfm_kernel.npz'))
    return res


V3 = [{'id': 'fam', 'grouping': 'family'}, {'id': 'gam', 'kernel_policy': 'gamma'}]
V3_DC = [{'id': 'fam', 'grouping': 'family', 'delayed_columns': None},
         {'id': 'gam', 'kernel_policy': 'gamma'}]
V1 = [{'id': 'exponential', 'kernel_policy': 'exponential'},
      {'id': 'gamma', 'kernel_policy': 'gamma'}]


@pytest.fixture(scope='module')
def runs(xw, tmp_path_factory):
    """U1/B1: replica 901 at P4's 61 omega without the key and with the
    self-replacement kernel (variants exponential and gamma; B1 also 'eig',
    delayed_columns null); U3/B3: replicas 901-903 with identity,
    statistics (P4's band) and the cross mesh C1, variants family (B3:
    null) and gamma, B3 with the set (a, b); S1: replica 904 with kernel a and
    a variant 'alt' replacing the set by kernel b (set dc2)."""
    tmp = tmp_path_factory.mktemp('p7b_runs')
    ks = xw['ks']
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['U1'] = run_case(dc_case(xw, [901], variants=V1, name='p7b_u1'), tmp / 'U1')
        out['B1'] = run_case(dc_case(xw, [901], kernels={'kself': ks['self']},
                                     variants=V1 + [{'id': 'eig', 'delayed_columns': None}],
                                     name='p7b_b1'), tmp / 'B1')
        out['U3'] = run_case(dc_case(xw, [901, 902, 903], variants=V3, identity=True,
                                     statistics=True, cross=True, name='p7b_3'), tmp / 'U3')
        out['B3'] = run_case(dc_case(xw, [901, 902, 903], kernels={'k1': ks['a'], 'k2': ks['b']},
                                     variants=V3_DC, identity=True, statistics=True, cross=True,
                                     name='p7b_3'), tmp / 'B3')
        alt = {'id': 'alt', 'delayed_columns': {'id': 'dc2',
                                                'replicas': [kernel_pin(ks['b'], 'k2')]}}
        out['S1'] = run_case(dc_case(xw, [904], kernels={'k1': ks['a']}, omega=OMEGA_SHORT,
                                     variants=[alt], name='p7b_s1'), tmp / 'S1')
    return out


def _sfx(label):
    return '' if label == 'primary' else f'_variant_{label}'


def _par(r, label, j=0):
    return r['m']['operators'][label]['per_replica'][j]['parameters']


def test_runs_exit_0(runs):
    for key, r in runs.items():
        assert r['rc'] == 0, key
        assert r['m']['verification_passed'] is True, key


def test_w31_self_replacement_through_the_cli(runs):
    """W3.1 (i): the kernel whose per-birth columns are replica 901's eigen
    G_i^(1) and whose moments are its own scaled per element, bound against
    unbound in P4's configuration (two_moment primary; exponential and gamma
    variants) at P4's 61 omega: max|dK| <= 1e-12 max|K| per (detector,
    mode), |dk|/k <= 1e-13, |d beta^op|/beta^op <= 1e-12 (per family too),
    the P3 convention's beta and Lambda_c^op within 1e-12; the variant with
    delayed_columns null is the unbound primary bit for bit (C10)."""
    u, b = runs['U1'], runs['B1']
    for label in ('primary', 'exponential', 'gamma'):
        ku, kb = u['z']['K' + _sfx(label)], b['z']['K' + _sfx(label)]
        assert kb.shape == ku.shape == (1, 61, len(DETS), len(MODES))
        assert _per_obs_rel(kb, ku) <= W31_K_REL, label
        pu, pbb = _par(u, label), _par(b, label)
        bu, bb = np.array(pu['operator']['beta_by_family']), np.array(pbb['operator']
                                                                       ['beta_by_family'])
        assert np.max(np.abs(bb / bu - 1.0)) <= W31_DBETA, label
        assert abs(pbb['operator']['beta'] / pu['operator']['beta'] - 1.0) <= W31_DBETA
        assert abs(pbb['operator']['Lambda_c_s'] / pu['operator']['Lambda_c_s'] - 1.0) <= 1e-12
        assert abs(pbb['p3']['beta'] / pu['p3']['beta'] - 1.0) <= 1e-12, label
        k_u = u['m']['operators'][label]['per_replica'][0]['k']
        k_b = b['m']['operators'][label]['per_replica'][0]['k']
        assert abs(k_b / k_u - 1.0) <= W31_DK, label
    assert abs(b['z']['k'][0] / u['z']['k'][0] - 1.0) <= W31_DK
    assert np.array_equal(b['z']['K_variant_eig'], u['z']['K'])
    assert b['m']['operators']['eig']['config']['delayed_columns'] is None
    rec = b['m']['operators']['primary']['per_replica'][0]['record']['delayed_columns']
    assert rec['n_new_states'] == 0 and rec['n_replaced_states'] == len(FUELED)
    assert 0 < rec['replaced_eigen_production_share'] < 0.01


def _pooled_shape_columns(xw, seed, pool):
    """The self-replacement columns of export ``seed`` with the pooled
    shapes: each element's own mean M1/M0 and the pool's c2 (M2 = M0 T^2
    (1 + c2_pool)), so that the bound operator with the pooled shapes
    reproduces the unbound one."""
    pb = self_model(xw['exps'][seed].arrays)
    for key, i_of in (('prompt_nu_fission_mom', None), ('delayed_nu_fission_mom', 'f')):
        m = pb[key]
        for f in (range(N_FAM) if i_of else [None]):
            mm = m if f is None else m[..., f]
            sm = pool.prompt if f is None else pool.delayed[..., f]
            ok = (mm[0] > 0) & (sm[0] > 0) & (sm[1] > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                c2 = np.where(ok, sm[0] * sm[2] / np.where(ok, sm[1] ** 2, 1.0) - 1.0, 0.0)
                t = np.where(ok, mm[1] / np.where(ok, mm[0], 1.0), 0.0)
            mm[2] = np.where(ok, mm[0] * t * t * (1.0 + c2), mm[2])
    pb['mask'] = FUEL.copy()
    return own_dc([pb])


@pytest.mark.parametrize('policy', ['two_moment', 'gamma'])
def test_w31_self_replacement_with_pooled_shapes(xw, policy):
    """W3.1 with shape_source pooled (the three replicas' pool as shapes of
    replica 901's operator): a self-replacement kernel carrying 901's means
    and the pool's c2 reproduces the unbound operator at the 61 omega (K
    within 1e-12 per (detector, mode), k 1e-13, beta^op 1e-12); kernel a's
    own c2 there would not (the replaced elements ignore the shape source)."""
    pool = pool_moment_sets([moment_set(xw['ds'][s], 'C2') for s in (901, 902, 903)])
    cols = _pooled_shape_columns(xw, 901, pool)
    modes, dets = own_modes_dets()
    w = own_omega()
    kw = dict(P4_OPERATOR, kernel_policy=policy)
    un = build_operator(xw['ds'][901], 'C2', shape_moments=pool, **kw)
    bo = build_operator(xw['ds'][901], 'C2', shape_moments=pool, delayed_columns=cols, **kw)
    ku, kb = tfm.solve(un, w, modes, dets).K, tfm.solve(bo, w, modes, dets).K
    assert _per_obs_rel(kb, ku) <= W31_K_REL
    assert abs(bo.k / un.k - 1.0) <= W31_DK
    bu = np.array(un.parameters()['operator']['beta_by_family'])
    bb = np.array(bo.parameters()['operator']['beta_by_family'])
    assert np.max(np.abs(bb / bu - 1.0)) <= W31_DBETA
    own_c2 = own_dc([dict(self_model(xw['exps'][901].arrays), mask=FUEL.copy())])
    ko = tfm.solve(build_operator(xw['ds'][901], 'C2', shape_moments=pool,
                                  delayed_columns=own_c2, **kw), w, modes, dets).K
    assert _per_obs_rel(ko, ku) > 1e-10


def test_w32_shares_through_the_cli(runs, xw):
    """W3.2 through the CLI: replica 904 with kernel a records the
    replaced-state and new-state birth shares (npz delayed_columns_*) equal
    to the own Perron vector's within 1e-14, the new state at B_STAR."""
    r = runs['S1']
    own = OwnOp(xw['exps'][904].arrays, xw['pb']['a']['cols']['cols'], xw['pb']['a']['mask'])
    z = r['z']
    assert abs(float(z['delayed_columns_replaced_state_birth_share'][0]) - own.replaced_share) \
        <= W32_SHARE
    assert abs(float(z['delayed_columns_new_state_birth_share'][0]) - own.new_share) <= W32_SHARE
    rec = r['m']['operators']['primary']['per_replica'][0]['record']['delayed_columns']
    assert rec['new_state_bins'] == [B_STAR]
    assert r['m']['delayed_columns']['per_operator']['primary'][0]['n_new_states'] == 1


def test_w34_variant_replacing_the_set_through_the_cli(runs, xw):
    """A variant that replaces the primary's set (another id, kernel b) runs
    with its own set's columns: its kernels are the library's with kernel
    b's own columns (1e-12 of max|K|), not the primary's; the manifest names
    each operator's set and the npz carries the variant's records."""
    r = runs['S1']
    z = r['z']
    modes, dets = own_modes_dets()
    op = build_operator(xw['ds'][904], 'C2', delayed_columns=own_dc([xw['pb']['b']]),
                        **P4_OPERATOR)
    k = tfm.solve(op, z['omega'], modes, dets).K
    assert _rel(z['K_variant_alt'][0], k) <= 1e-12
    assert _rel(z['K_variant_alt'], z['K']) > 1e-6
    ops = r['m']['delayed_columns']['operators']
    assert ops['primary'] == {'set_id': 'dcset', 'mesh': 'C2'}
    assert ops['alt'] == {'set_id': 'dc2', 'mesh': 'C2'}
    assert 'delayed_columns_replaced_state_birth_share_variant_alt' in z
    assert sorted(r['m']['inputs']['delayed_columns']) == ['dc2', 'dcset']


def _own_K(xw, seed, cols, omega, **kw):
    modes, dets = own_modes_dets()
    op = build_operator(xw['ds'][seed], 'C2', delayed_columns=cols, **dict(P4_OPERATOR, **kw))
    return tfm.solve(op, omega, modes, dets).K


def test_w35_kernel_term_through_the_cli(runs, xw):
    """W3.5: the per-kernel solves (npz kernel_set_K) are the library's with
    each kernel's own columns (this module's) within 1e-12 of max|K|, the
    primary's with the pooled ones; Kbar the replica means; se_ker =
    |Kbar_1 - Kbar_2|/2 within 1e-14 x max|Kbar|; the half-width
    2 sqrt(se_rep^2 + se_ker^2) + |pooled - mean| (above 100 rad/s) within
    1e-14 of itself; the kernel term is not zero."""
    r = runs['B3']
    z = r['z']
    w = z['omega']
    seeds = (901, 902, 903)
    own = {kk: np.array([_own_K(xw, s, own_dc([xw['pb'][kk]]), w) for s in seeds])
           for kk in ('a', 'b')}
    assert z['kernel_set_K'].shape == (2, 3, 61, len(DETS), len(MODES))
    assert list(z['kernel_set_ids']) == ['k1', 'k2']
    for j, kk in enumerate(('a', 'b')):
        assert _rel(z['kernel_set_K'][j], own[kk]) <= 1e-12, kk
    pooled = np.array([_own_K(xw, s, own_dc([xw['pb']['a'], xw['pb']['b']]), w) for s in seeds])
    assert _rel(z['K'], pooled) <= 1e-12
    kbar = np.array([own['a'].mean(axis=0), own['b'].mean(axis=0)])
    np.testing.assert_allclose(z['stats_band_kernel_K_mean'], z['kernel_set_K'].mean(axis=1),
                               rtol=0, atol=1e-15 * np.abs(kbar).max())
    se_ker = np.abs(kbar[0] - kbar[1]) / 2.0
    assert float(np.max(np.abs(z['stats_band_se_ker'] - se_ker))) <= W35_SEKER * np.abs(kbar).max()
    assert float(np.min(se_ker)) > 0.0
    stat = 2.0 * np.sqrt(z['stats_K_se'] ** 2 + z['stats_band_se_ker'] ** 2)
    sys_ = np.where((w > 1.0e+2)[:, None, None], np.abs(z['stats_K_pooled'] - z['stats_K_mean']),
                    0.0)
    half = stat + sys_
    assert float(np.max(np.abs(z['stats_band_half_width'] - half) / half)) <= W35_HALF
    assert float(np.max(np.abs(z['stats_band_stat_half_width'] - stat) / stat)) <= W35_HALF
    p5 = 2.0 * z['stats_K_se'] + sys_
    assert float(np.max(z['stats_band_half_width'] / p5)) > 1.0 + 1e-6
    kt = r['m']['reporting']['statistics']['band']['kernel_term']
    assert kt['kernel_ids'] == ['k1', 'k2'] and kt['set_id'] == 'dcset'
    assert kt['kernel_combination'] == 'quadrature'


def _own_ops(xw, seeds, cols_of):
    out = []
    for s in seeds:
        t_eig, _ = _own_T(xw, s)
        cols = cols_of()
        mom, tot = cols.moments, cols.total_moments
        out.append(OwnOp(xw['exps'][s].arrays, np.asarray(cols.columns),
                         np.asarray(cols.mask), T_eig=t_eig,
                         T_rep=own_means(np.asarray(mom), np.asarray(tot))))
    return out


def test_w35_per_kernel_and_primary_records_against_the_own_operator(runs, xw):
    """W3.5 / DC6b's record: per kernel and replica the recorded k,
    beta^op and Lambda_c^op equal the own operator's with that kernel's
    columns (k 1e-13, the others 1e-12), and the primary's per replica the
    own operator's with the pooled columns."""
    m = runs['B3']['m']
    seeds = (901, 902, 903)
    for kid, kk in (('k1', 'a'), ('k2', 'b')):
        rows = m['delayed_columns']['kernel_set']['per_kernel'][kid]['per_replica']
        own = _own_ops(xw, seeds, lambda kk=kk: own_dc([xw['pb'][kk]]))
        for row, o in zip(rows, own):
            assert abs(row['k'] / o.k - 1.0) <= 1e-13, kid
            assert abs(row['beta_op'] / o.beta.sum() - 1.0) <= 1e-12, kid
            assert abs(row['Lambda_c_op_s'] / o.lambda_c - 1.0) <= 1e-12, kid
            assert abs(row['replaced_state_birth_share'] - o.replaced_share) <= 1e-14
    own = _own_ops(xw, seeds, lambda: own_dc([xw['pb']['a'], xw['pb']['b']]))
    for j, o in enumerate(own):
        p = _par(runs['B3'], 'primary', j)['operator']
        assert abs(p['beta'] / o.beta.sum() - 1.0) <= 1e-12
        assert abs(p['Lambda_c_s'] / o.lambda_c - 1.0) <= 1e-12
        assert abs(runs['B3']['z']['k'][j] / o.k - 1.0) <= 1e-13


V6_GATES = ('identity_k', 'identity_parameters', 'residue_delay', 'residue_flight', 'additivity')


def test_w36_v6_rows_equal_the_case_without_the_key_bit_for_bit(runs):
    """W3.6: with the key the V6 identity gates and rows (npz
    eigen_columns_K, _k and _backward_error per label; reporting
    eigen_columns.identity) equal those of the same case without the key
    (its K, k, backward_error and reporting.identity) bit for bit, every
    label (the family variant's eigen columns included); the case's own
    kernels differ (the replaced columns are in use)."""
    u, b = runs['U3'], runs['B3']
    for label in ('primary', 'fam', 'gam'):
        sx = _sfx(label)
        assert np.array_equal(b['z']['eigen_columns_K' + sx], u['z']['K' + sx]), label
        assert np.array_equal(b['z']['eigen_columns_backward_error' + sx],
                              u['z']['backward_error' + sx]), label
    assert np.array_equal(b['z']['eigen_columns_k'], u['z']['k'])
    gu, gb = u['m']['verification']['gates'], b['m']['verification']['gates']
    for g in V6_GATES:
        assert gb[g] == gu[g], g
    assert b['m']['reporting']['eigen_columns']['identity'] == u['m']['reporting']['identity']
    assert np.array_equal(b['z']['K_variant_fam'], u['z']['K_variant_fam'])
    assert _rel(b['z']['K'], u['z']['K']) > 1e-6
    assert _rel(b['z']['K_variant_gam'], u['z']['K_variant_gam']) > 1e-6


def test_w36_replaced_column_gates_are_the_bound_operators(runs, xw):
    """W3.6: delayed_columns_residue_delay and _flight cover exactly the
    labels with replaced columns (primary, gam; not the null variant) and
    every replica, at the default limits (1e-12, 1e-10; h 1e-8); the
    analytic parts they compare are the bound operators' own (Lambda_c^op
    and sum_f beta_f^op/lambda_f of the own operator with the pooled columns,
    within 1e-12), not the eigen operators'; additivity over the same
    labels at the identity's limit."""
    m = runs['B3']['m']
    g = m['verification']['gates']
    for name, lim in (('delayed_columns_residue_delay', RESIDUE_DEFAULTS['delay_rtol']),
                      ('delayed_columns_residue_flight', RESIDUE_DEFAULTS['flight_rtol'])):
        assert g[name]['operators'] == ['primary', 'gam'] and g[name]['limit'] == lim
        assert g[name]['h_rad_s'] == RESIDUE_DEFAULTS['h']
        assert g[name]['pass'] is True and g[name]['pass'] == (g[name]['max'] <= lim)
        assert sorted(g[name]['per_operator']) == ['gam', 'primary']
    ga = g['delayed_columns_additivity']
    assert ga['operators'] == ['primary', 'gam'] and ga['limit'] == g['additivity']['limit']
    rows = m['reporting']['delayed_columns_checks']
    lam = np.asarray(xw['exps'][901].arrays['decay_constant_per_s'])
    own = _own_ops(xw, (901, 902, 903), lambda: own_dc([xw['pb']['a'], xw['pb']['b']]))
    eig = [OwnOp(xw['exps'][s].arrays, T_eig=_own_T(xw, s)[0]) for s in (901, 902, 903)]
    labels = [xw['ds'][s].label for s in (901, 902, 903)]
    for lab, o, e in zip(labels, own, eig):
        an = rows['primary'][lab]['dc_residue']['analytic']
        assert rows['primary'][lab]['replaced'] is True
        assert abs(an['flight_part_s'] / o.lambda_c - 1.0) <= 1e-12
        assert abs(an['delay_part_s'] / float(np.sum(o.beta / lam)) - 1.0) <= 1e-12
        assert abs(an['flight_part_s'] / e.lambda_c - 1.0) > 1e-4
        assert rows['fam'][lab]['replaced'] is False


def _light_case(xw, **kw):
    return dc_case(xw, [901, 902, 903], kernels={'k1': xw['ks']['a'], 'k2': xw['ks']['b']},
                   variants=[{'id': 'fam', 'grouping': 'family', 'delayed_columns': None}],
                   identity=True, cross=True, omega=OMEGA_SHORT, name='p7b_light', **kw)


@pytest.mark.parametrize('part, eps, passes', [('delay', 3e-12, False), ('delay', 3e-13, True),
                                               ('flight', 3e-10, False), ('flight', 3e-11, True)])
def test_w36_residue_gates_decide_at_their_limits(xw, tmp_path, monkeypatch, part, eps, passes):
    """The replaced-column residue gates decide at their limits: with the
    bound operators' relative residue part set to eps (the verification's
    complex step wrapped for operators with replaced columns only), 3x the
    limit fails (exit 1) and 1/3 of it passes, pass == (max <= limit); the
    eigen twin's residue gates are untouched and pass."""
    from msrnoise.tfm import verification as vf
    real = vf.complex_step_residue

    def wrapped(op, *a, **kw):
        out = real(op, *a, **kw)
        if getattr(op, 'delayed_columns', None) is not None:
            out = dict(out, **{f'{part}_rel': eps})
        return out
    monkeypatch.setattr(vf, 'complex_step_residue', wrapped)
    r = run_case(_light_case(xw), tmp_path)
    assert r['rc'] == (0 if passes else 1)
    g = r['m']['verification']['gates']
    gate = g[f'delayed_columns_residue_{part}']
    assert gate['max'] == eps and gate['pass'] is passes
    assert gate['pass'] == (gate['max'] <= gate['limit'])
    assert g[f'residue_{part}']['pass'] is True and g[f'residue_{part}']['max'] != eps


@pytest.mark.parametrize('eps, passes', [(3e-13, False), (3e-14, True)])
def test_w36_additivity_gate_decides_at_its_limit(xw, tmp_path, monkeypatch, eps, passes):
    """delayed_columns_additivity on the bound operators' kernels: the total
    mode 'nu' scaled by 1 + eps on operators with replaced columns (tfm.solve
    wrapped) fails at 3e-13 and passes at 3e-14 (limit 1e-13); the twin's
    additivity passes."""
    from msrnoise.tfm import frequency
    real = frequency.solve
    assert MODES[0]['id'] == 'nu'

    def wrapped(op, *a, **kw):
        resp = real(op, *a, **kw)
        if getattr(op, 'delayed_columns', None) is not None:
            k = np.array(resp.K, copy=True)
            k[..., 0] = k[..., 0] * (1.0 + eps)
            resp.K = k
        return resp
    monkeypatch.setattr(frequency, 'solve', wrapped)
    monkeypatch.setattr(tfm, 'solve', wrapped)
    r = run_case(_light_case(xw), tmp_path)
    assert r['rc'] == (0 if passes else 1)
    g = r['m']['verification']['gates']
    ga = g['delayed_columns_additivity']
    assert ga['max'] == pytest.approx(eps, rel=0.05) and ga['pass'] is passes
    assert g['additivity']['pass'] is True and g['additivity']['max'] < 1e-14


@pytest.mark.parametrize('which', ['eigen_twin', 'replaced', 'per_kernel', 'cross_mesh'])
def test_w36_backward_error_gate_covers_every_solve(xw, tmp_path, monkeypatch, which):
    """The backward_error gate covers the eigen twin's solves, the
    replaced-column operators', the per-kernel primaries' and the cross
    mesh's: with one class's backward errors set to 1e-6 (tfm.solve wrapped)
    the gate fails with max 1e-6 (exit 1)."""
    from msrnoise.tfm import frequency
    real = frequency.solve
    seen = set()

    def cls(op):
        dc = getattr(op, 'delayed_columns', None)
        if op.n_bins == N1:
            return 'cross_mesh'
        if dc is None:
            return 'eigen_twin'
        return 'per_kernel' if dc.label.count(':') == 2 else 'replaced'

    def wrapped(op, *a, **kw):
        resp = real(op, *a, **kw)
        c = cls(op)
        seen.add(c)
        if c == which:
            resp.backward_error = np.full_like(np.asarray(resp.backward_error), 1e-6)
        return resp
    monkeypatch.setattr(frequency, 'solve', wrapped)
    monkeypatch.setattr(tfm, 'solve', wrapped)
    r = run_case(_light_case(xw), tmp_path)
    assert seen == {'eigen_twin', 'replaced', 'per_kernel', 'cross_mesh'}
    assert r['rc'] == 1
    be = r['m']['verification']['gates']['backward_error']
    assert be['pass'] is False and be['max'] == 1e-6


def test_w35_cross_mesh_binds_the_c1_aggregation(runs, xw):
    """W3.3 / W5 on the CLI: the cross-mesh kernels of the case with the set
    are the library's on C1 with the own salt-weighted aggregation of the
    pooled C2 columns (1e-12 of max|K|), not with the eigen columns."""
    z, zu = runs['B3']['z'], runs['U3']['z']
    modes, dets = own_modes_dets(['nu', 'src'], ['births', 'production'])
    cols = own_dc([xw['pb']['a'], xw['pb']['b']], mesh='C1')
    own = []
    for s in (901, 902, 903):
        op = build_operator(xw['ds'][s], 'C1', delayed_columns=cols, **P4_OPERATOR)
        own.append(tfm.solve(op, z['omega'], modes, dets).K)
    assert _rel(z['cross_mesh_K'], np.array(own)) <= 1e-12
    assert _rel(z['cross_mesh_K'], zu['cross_mesh_K']) > 1e-6


# ================================================================ W3.4 through the CLI

def _cli_refused(case, d: Path, capsys, match):
    p = write_case(Path(d) / 'case.yaml', case)
    out = Path(d) / 'out'
    assert run_tfm.main([str(p), '--output-dir', str(out)]) == 2
    err = capsys.readouterr().err
    import re
    assert re.search(match, err), err
    assert not (out / 'manifest.json').exists()
    return err


def test_w34_binding_refusals_exit_2_through_the_cli(xw, tmp_path, capsys):
    """Binding refusals through the CLI exit 2 with the check's message and
    publish nothing: a p7b2 set on necluster exports, a necluster set on
    p7b2 exports, a kernel set sharing a seed, a kernel without a column at
    a bin with eigen delayed-born births."""
    w, ks = xw['world'], xw['ks']
    nc = copy.deepcopy(dc_case(xw, [901], kernels={'k1': ks['a']}, omega=OMEGA_SHORT))
    nc['source']['replicas'] = [{'id': 'r921', 'path': str(xw['exps'][921].root),
                                 'sha256': sha256(xw['exps'][921].npz)}]
    _cli_refused(nc, tmp_path / 'p7b2_on_nc', capsys, r'delayed_columns_build')
    _cli_refused(dc_case(xw, [901], kernels={'k1': ks['nc']}, omega=OMEGA_SHORT),
                 tmp_path / 'nc_on_p7b2', capsys, r'not of one named build')
    same = write_kernel(w, 'kseed_cli', 801, kernel_model(8))
    _cli_refused(dc_case(xw, [901], kernels={'k1': ks['a'], 'k2': same}, omega=OMEGA_SHORT),
                 tmp_path / 'seed', capsys, r'seeds not distinct')
    sub = [b for b in FUELED if b != 3]
    ksub = write_kernel(w, 'ksub_cli', 871, kernel_model(4, bins=sub), terms=own_terms(sub))
    _cli_refused(dc_case(xw, [901], kernels={'k1': ksub}, omega=OMEGA_SHORT), tmp_path / 'cov',
                 capsys, r'delayed_columns_coverage')


def test_w34_kernel_without_the_opt_in_on_disk_exits_2(xw, tmp_path, capsys):
    """(c) on disk: a kernel whose manifest says the run had no opt-in
    (secondary_birth_inheritance false) is refused when it is opened (its
    provenance chain; exit 2)."""
    k = xw['ks']['b']
    root = tmp_path / 'k_no_opt_in'
    shutil.copytree(k.root, root)
    kk = P7T.Kernel(root)
    kk.edit(lambda m: m.update(secondary_birth_inheritance=False))
    assert 'provenance_chain' in kk.record().refusals
    _cli_refused(dc_case(xw, [901], kernels={'k1': kk}, omega=OMEGA_SHORT), tmp_path / 'c',
                 capsys, r'secondary_birth_inheritance')


def test_w34_refused_element_exits_2_through_the_cli(xw, tmp_path, capsys):
    """A kernel element refused by the two_moment kernel (c2 = -5e-11) makes
    the case exit 2 naming the replaced elements."""
    k = write_kernel(xw['world'], 'kref_cli', 862, kernel_model(0, refused=(3, 0, 1)))
    _cli_refused(dc_case(xw, [901], kernels={'k1': k}, omega=OMEGA_SHORT), tmp_path,
                 capsys, r'replaced delayed-born elements refused')


def test_w34_solid_fuel_export_is_refused_before_the_kernels_are_bound(xw, tmp_path,
                                                                       monkeypatch):
    """(i) the key on a TFM-B P3 (TRIGA, solid-fuel) export: ConfigError
    naming the TFM-MSRE requirement before any kernel is bound (the binding
    is never reached; its own solid-fuel refusal is tested above), exit 2."""
    e = TB.make(tmp_path, 'p3', seed=1, build=TB.BUILD_2)
    c = dc_case(xw, [901], kernels={'k1': xw['ks']['a']}, omega=OMEGA_SHORT)
    c['source'] = {'kind': 'exports', 'mesh': 'A',
                   'replicas': [{'id': 'r1', 'path': str(e.root), 'sha256': sha256(e.npz)}]}
    c['modes'] = [m for m in c['modes'] if 'region' not in m]
    c['detectors'] = [d for d in c['detectors'] if 'region' not in d]
    c.pop('regions')
    calls = []
    real = V.bind_delayed_columns
    monkeypatch.setattr(V, 'bind_delayed_columns', lambda *a, **kw: calls.append(1) or
                        real(*a, **kw))
    p = write_case(tmp_path / 'case.yaml', c)
    with pytest.raises(config.ConfigError, match=r'operator\.delayed_columns needs fuel-salt '
                                                 r'\(TFM-MSRE\) exports; refused on'):
        run_tfm.run(p)
    assert calls == []
    assert run_tfm.main([str(p), '--output-dir', str(tmp_path / 'out')]) == 2


# ================================================================ W3.7: with flow

def net_c2() -> dict:
    """An explicit network on this world's fueled C2 bins: plug channels up
    rings 0 and 1 (the latter ends in B_STAR, so precursors made below
    emit there), a mixed downcomer bin 3, the loop 3 s with r = 0.9."""
    return {'kind': 'explicit',
            'regions': [{'id': 'r0', 'kind': 'plug', 'bins': [0, 4, 8], 'times_s': [0.4, 0.5, 0.6]},
                        {'id': 'r1', 'kind': 'plug', 'bins': [1, 5, 9],
                         'times_s': [0.45, 0.55, 0.65]},
                        {'id': 'dc', 'kind': 'mixed', 'bins': [3], 'residence_s': 0.8}],
            'connections': [{'from': 'r0', 'to': 'loop', 'fraction': 1.0},
                            {'from': 'r1', 'to': 'loop', 'fraction': 1.0},
                            {'from': 'loop', 'to': 'dc', 'fraction': 1.0},
                            {'from': 'dc', 'to': 'r0', 'fraction': 0.5},
                            {'from': 'dc', 'to': 'r1', 'fraction': 0.5}],
            'loop': {'time_s': 3.0, 'return_fraction': 0.9}}


def net_c1() -> dict:
    """An explicit network on the fueled C1 bins 0, 2, 3."""
    return {'kind': 'explicit',
            'regions': [{'id': 'core', 'kind': 'plug', 'bins': [0, 3], 'times_s': [1.0, 1.2]},
                        {'id': 'dc', 'kind': 'plug', 'bins': [2], 'times_s': [0.7]}],
            'connections': [{'from': 'core', 'to': 'loop', 'fraction': 1.0},
                            {'from': 'loop', 'to': 'dc', 'fraction': 1.0},
                            {'from': 'dc', 'to': 'core', 'fraction': 1.0}],
            'loop': {'time_s': 2.0, 'return_fraction': 0.95}}


def _flow(xw, net) -> dict:
    vj = xw['world'].vol / TM.VOLUME_JSON
    return {'volume_record': {'path': str(vj), 'sha256': sha256(vj)}, 'network': net}


def own_network(net, mesh='C2'):
    """The FlowNetwork of an explicit spec on this world's V_salt_eq of the
    fueled bins (own volumes; loop return fraction default 1)."""
    from msrnoise.tfm import flow as tflow
    vse, vb = (VEQ2, VB2) if mesh == 'C2' else (VEQ1, VB1)
    vol = np.where(vse > FUELED_TAU * vb, vse, 0.0)
    if net['kind'] == 'stagnant':
        return tflow.FlowNetwork(vol.size, [{'id': 's', 'kind': 'stagnant',
                                             'bins': np.flatnonzero(vol > 0).tolist()}],
                                 volumes=vol)
    loop = dict({'return_fraction': 1.0}, **net['loop'])
    return tflow.FlowNetwork(vol.size, net['regions'], net['connections'], loop, volumes=vol)


def _c1_case(case):
    case['source']['mesh'] = 'C1'
    case['modes'] = [m for m in case['modes'] if 'region' not in m]
    case['detectors'] = [d for d in case['detectors'] if 'region' not in d]
    case.pop('regions')
    return case


@pytest.fixture(scope='module')
def fruns(xw, tmp_path_factory):
    """F2: replica 904 with kernel a and net_c2 (P4's 61 omega); F2u: the same
    without the key; FC1: on C1 with net_c1; FST and S: replica 901 with
    kernel a, the stagnant network and static fuel."""
    tmp = tmp_path_factory.mktemp('p7b_flow')
    ka = {'k1': xw['ks']['a']}
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['F2'] = run_case(dc_case(xw, [904], kernels=ka, flow=_flow(xw, net_c2()),
                                     name='p7b_f2'), tmp / 'F2')
        out['F2u'] = run_case(dc_case(xw, [904], flow=_flow(xw, net_c2()), name='p7b_f2u',
                                      omega=OMEGA_SHORT), tmp / 'F2u')
        out['FC1'] = run_case(_c1_case(dc_case(xw, [904], kernels=ka, flow=_flow(xw, net_c1()),
                                               name='p7b_fc1')), tmp / 'FC1')
        out['FST'] = run_case(dc_case(xw, [901], kernels=ka, flow=_flow(xw, {'kind': 'stagnant'}),
                                      name='p7b_st'), tmp / 'FST')
        out['S'] = run_case(dc_case(xw, [901], kernels=ka, name='p7b_st'), tmp / 'S')
    return out


def test_w37_no_column_share_is_0_and_fl1_holds(fruns):
    """W3.7 (gated): with the set the flowing operators on C2 (precursors
    carried into B_STAR, which has a delayed-born state only through the
    set) and on C1 have no-column share exactly 0 and FL1 within 1e-13; the
    same C2 case without the key drops the emission into B_STAR (share > 0,
    or refused above 1e-3)."""
    for key in ('F2', 'FC1'):
        r = fruns[key]
        assert r['rc'] == 0, key
        z = r['z']
        assert z['flow_no_column_share'][0] == 0.0, key
        assert z['flow_conservation_max_abs_defect'][0] <= W37_FL1, key
        assert r['m']['applicability'] == 'msr_flowing_fuel_model'
        assert 'delayed_columns' in r['m'] and r['m']['delayed_columns']['per_operator']['primary']
    u = fruns['F2u']
    if u['rc'] == 0:
        assert u['z']['flow_no_column_share'][0] > 0.0
    else:
        assert u['rc'] == 2


def test_w37_flowing_kernels_equal_the_library_with_own_columns(fruns, xw):
    """The flowing kernels with the set (C2 and C1) are the library's
    build_operator(flow=own network, delayed_columns=own columns) + solve
    within 1e-12 of max|K|; the case's flow record's k_flow is its k."""
    for key, mesh, net in (('F2', 'C2', net_c2()), ('FC1', 'C1', net_c1())):
        z = fruns[key]['z']
        mids = None if mesh == 'C2' else ['nu', 'src']
        dids = None if mesh == 'C2' else ['births', 'production']
        modes, dets = own_modes_dets(mids, dids)
        op = build_operator(xw['ds'][904], mesh, flow=own_network(net, mesh),
                            delayed_columns=own_dc([xw['pb']['a']], mesh=mesh), **P4_OPERATOR)
        k = tfm.solve(op, z['omega'], modes, dets).K
        assert _rel(z['K'][0], k) <= 1e-12, key
        assert abs(z['flow_k_flow'][0] / op.k - 1.0) <= 1e-13, key


def test_w37_stagnant_network_with_the_set_is_the_static_case(fruns):
    """W3.7 (reported on the real set; asserted here on the synthetic one):
    the stagnant network with the set against the static operator with the
    set, max|dK| / max|K| per (detector, mode) over the 61 omega and |dk|/k
    both within P8 F0's 1e-13."""
    f, s = fruns['FST'], fruns['S']
    assert f['rc'] == s['rc'] == 0
    assert _per_obs_rel(f['z']['K'], s['z']['K']) <= F0_THRESHOLD
    assert abs(f['z']['flow_k_flow'][0] / s['z']['k'][0] - 1.0) <= F0_THRESHOLD
    assert f['z']['flow_no_column_share'][0] == 0.0


# ================================================================ W3.8: the base commit

def _base_src(dest: Path):
    """BASE_COMMIT's src/ exported into dest (git archive, no GIT_*), or
    None when git or the commit is unavailable."""
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=_clean_env())
        if p.returncode != 0:
            return None
        tar = dest / 'base.tar'
        with open(tar, 'wb') as fh:
            p = subprocess.run(['git', '-C', str(ROOT), 'archive', BASE_COMMIT, 'src'],
                               stdout=fh, timeout=120, env=_clean_env())
        if p.returncode != 0:
            return None
    except (OSError, subprocess.SubprocessError):
        return None
    with tarfile.open(tar) as t:
        t.extractall(dest / 'base', filter='data')
    return dest / 'base' / 'src'


def _run_in(src: Path, case: Path, out: Path, refine: bool = True):
    """run_tfm by the package at src in a child; refine=False: this tree
    with the P8a Perron refinement switched off (p8a_refine)."""
    return subprocess.run(run_tfm_argv(refine) + [str(case), '--output-dir', str(out)],
                          cwd=str(out.parent),
                          env=_clean_env(PYTHONPATH=str(src), OMP_NUM_THREADS='1',
                                         OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                          capture_output=True, text=True, timeout=900)


def test_w38_cases_without_the_key_bit_for_bit_against_the_base(xw, tmp_path):
    """W3.8: cases without the key (the static three-replica case with the
    identity gates, statistics, the cross mesh and two variants; a flowing
    case; V5) run with this tree's src and with the base commit's (18e6be9),
    each in a subprocess with one thread: npz arrays equal bit for bit
    except source_sha256, the same gate records, case and physics hashes.

    Retargeted at TASK-20261012-04 P8a (Q40): 'tip' is this tree with P8a's
    Perron refinement switched off (p8a_refine), held to the claim above
    bit for bit; this tree as shipped ('refined') is held to the card's U2
    bounds against it (K-relative <= 5e-12, backward errors <= 1e-12, k,
    the flowing k and the parameters within 1e-12, drho_circ within 1e-9
    pcm, non-float arrays bitwise), with the same gate verdicts and
    hashes."""
    base = _base_src(tmp_path)
    if base is None:
        pytest.skip(f'{BASE_COMMIT} is not in this checkout (e.g. a depth-1 clone)')
    static = write_case(tmp_path / 'static' / 'case.yaml',
                        dc_case(xw, [901, 902, 903], variants=V3, identity=True, statistics=True,
                                cross=True, omega=OMEGA_SHORT, name='p7b_w38'))
    flowing = write_case(tmp_path / 'flowing' / 'case.yaml',
                         dc_case(xw, [901], flow=_flow(xw, net_c2()), omega=OMEGA_SHORT,
                                 name='p7b_w38f'))
    for name, path in (('static', static), ('flowing', flowing), ('v5', TF.CASE_V5)):
        res = {}
        for tree, src, refine in (('tip', PKG.parent, False), ('base', base, True),
                                  ('refined', PKG.parent, True)):
            out = tmp_path / f'{name}_{tree}'
            p = _run_in(src, path, out, refine)
            assert p.returncode == 0, (name, tree, p.stderr[-2000:])
            res[tree] = (load_npz(out / 'tfm_kernel.npz'), manifest(out))
        (zt, mt), (zb, mb) = res['tip'], res['base']
        zr, mr = res['refined']
        u2_arrays(zr, zt, n_omega=zt['omega'].size)
        assert gate_verdicts(mr) == gate_verdicts(mt) and \
            (mr['case_sha256'], mr['physics_sha256']) == (mt['case_sha256'], mt['physics_sha256'])
        assert set(zt) == set(zb), name
        for k in zt:
            if k != 'source_sha256':
                assert np.array_equal(zt[k], zb[k]), (name, k)
        assert mt['verification']['gates'] == mb['verification']['gates'], name
        assert mt['case_sha256'] == mb['case_sha256'], name
        assert mt['physics_sha256'] == mb['physics_sha256'], name
        assert 'delayed_columns' not in mt, name


# ================================================================ REV-aa9f779-01: instantaneous

def test_w34_delayed_kernel_instantaneous_exits_2_through_the_cli(xw, tmp_path, capsys):
    """REV-aa9f779-01 (owner option A): the key with delayed_kernel
    instantaneous on the primary, an inheriting variant or the cross mesh
    exits 2 at load with the message naming the fix, and writes nothing."""
    ka = {'k1': xw['ks']['a']}
    edits = {'primary': lambda c: c['operator'].update(delayed_kernel='instantaneous'),
             'variant': lambda c: c.update(variants=[{'id': 'v',
                                                      'delayed_kernel': 'instantaneous'}]),
             'cross_mesh': lambda c: c['reporting']['cross_mesh']['operator'].update(
                 delayed_kernel='instantaneous')}
    for where, fn in edits.items():
        c = dc_case(xw, [901, 902, 903], kernels=ka, cross=True, omega=OMEGA_SHORT)
        fn(c)
        err = _cli_refused(c, tmp_path / where, capsys,
                           r"delayed_kernel 'instantaneous' is refused with delayed_columns")
        assert 'set delayed_kernel: element, or give the operator delayed_columns: null' in err
        assert not (tmp_path / where / 'out').exists()


def test_w34_delayed_kernel_instantaneous_refused_in_from_arrays(xw):
    """REV-aa9f779-01 in the operator: TFMOperator.from_arrays (and
    build_operator) with replaced columns and delayed_kernel instantaneous
    raise TFMDataError naming element; with eigen columns, and with the key
    and delayed_kernel element, they build."""
    from msrnoise.tfm.operator import DATA_INPUTS, TFMOperator, operator_inputs
    b = _bind([xw['kds']['a']], [xw['ds'][901]])
    inp = operator_inputs(xw['ds'][901], 'C2')
    kw = dict(P4_OPERATOR, delayed_kernel='instantaneous')
    msg = (r"^delayed_kernel 'instantaneous' is refused with delayed_columns \(the replaced "
           r"columns take their own moment kernels, owner Q34\): use delayed_kernel='element'$")
    with pytest.raises(TFMDataError, match=msg):
        TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, delayed_columns=b.columns,
                                **kw)
    with pytest.raises(TFMDataError, match=msg):
        build_operator(xw['ds'][901], 'C2', delayed_columns=b.columns, **kw)
    plain = TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, **kw)
    assert plain.delayed_kernel == 'instantaneous' and plain.delayed_columns is None
    op = TFMOperator.from_arrays(**{k: inp[k] for k in DATA_INPUTS}, delayed_columns=b.columns,
                                 **P4_OPERATOR)
    assert op.delayed_kernel == 'element'


def test_w34_null_variant_with_instantaneous_runs_on_eigen_columns(xw, tmp_path):
    """A variant with delayed_columns null and delayed_kernel instantaneous
    loads and runs beside the primary's set (exit 0): its kernels are the
    library's eigen-column operator with the instantaneous delayed kernel,
    bit for bit up to 1e-15 of max|K|, and it has no delayed-column record."""
    c = dc_case(xw, [901], kernels={'k1': xw['ks']['a']}, omega=OMEGA_SHORT,
                variants=[{'id': 'inst', 'delayed_columns': None,
                           'delayed_kernel': 'instantaneous'}], name='p7b_inst')
    r = run_case(c, tmp_path)
    assert r['rc'] == 0
    z = r['z']
    modes, dets = own_modes_dets()
    op = build_operator(xw['ds'][901], 'C2', **dict(P4_OPERATOR, delayed_kernel='instantaneous'))
    assert _rel(z['K_variant_inst'][0], tfm.solve(op, z['omega'], modes, dets).K) <= 1e-15
    assert r['m']['delayed_columns']['operators']['inst'] is None
    assert 'delayed_columns_replaced_state_birth_share_variant_inst' not in z
    assert _rel(z['K_variant_inst'], z['K']) > 1e-6


# ================================================================ REV-8f79bc2-01: four paths

Z_BIN = 8                        # a fueled bin without eigen births (no production at all)


def test_w35_kernel_term_with_pooled_shapes(xw, tmp_path):
    """REV-8f79bc2-01 (2): with shape_source pooled (P4's and P8's
    configuration) the per-kernel primaries take the same pooled shapes as
    the primary: kernel_set_K per kernel and replica equals the library with
    that kernel's own columns and the three replicas' pooled moments as
    shapes within 1e-12 of max|K|, the primary's K the pooled columns with
    them; the replicas' own shapes would move them by more than 1e-8."""
    seeds = (901, 902, 903)
    case = dc_case(xw, list(seeds), kernels={'k1': xw['ks']['a'], 'k2': xw['ks']['b']},
                   statistics=True, operator={'shape_source': 'pooled'}, name='p7b_pooled_kset')
    r = run_case(case, tmp_path)
    assert r['rc'] == 0
    z = r['z']
    assert r['m']['operators']['primary']['config']['shape_source'] == 'pooled'
    pool = pool_moment_sets([moment_set(xw['ds'][s], 'C2') for s in seeds])
    w = z['omega']
    for j, kk in enumerate(('a', 'b')):
        cols = own_dc([xw['pb'][kk]])
        pooled = np.array([_own_K(xw, s, cols, w, shape_moments=pool) for s in seeds])
        own = np.array([_own_K(xw, s, cols, w) for s in seeds])
        assert _rel(z['kernel_set_K'][j], pooled) <= 1e-12, kk
        assert _rel(own, pooled) > 1e-8, kk
    cols = own_dc([xw['pb']['a'], xw['pb']['b']])
    k = np.array([_own_K(xw, s, cols, w, shape_moments=pool) for s in seeds])
    assert _rel(z['K'], k) <= 1e-12
    kbar = z['kernel_set_K'].mean(axis=1)
    assert float(np.max(np.abs(z['stats_band_se_ker'] - np.abs(kbar[0] - kbar[1]) / 2.0))) \
        <= W35_SEKER * np.abs(kbar).max()


def _own_status_counts(own, cols, prod, s):
    """{name: count} of the column status per (group, bin): sampled (a state
    with production), empty (a state without), dropped (production without
    a state); the replaced group's column sums are the columns' over every
    destination and type."""
    n = prod.shape[2]
    st = {(g, d) for g, d in own.states}
    colsum = [prod[:, 0].sum(axis=(0, 1)), cols.sum(axis=(0, 1))]
    out = {'none': 0, 'sampled': 0, 'empty': 0, 'dropped': 0}
    for g in range(2):
        for b in range(n):
            a, c = (g, b) in st, colsum[g][b] > 0
            out['sampled' if a and c else 'empty' if a else 'dropped' if c else 'none'] += 1
    return out


def test_w32_dropped_share_and_column_status_of_the_replaced_columns(xw):
    """REV-8f79bc2-01 (3): on an export whose fueled bin Z_BIN has no eigen
    births (no prompt-born state there), kernel a's columns give it a
    delayed-born state (a new state) and produce prompt neutrons into it,
    which have no state of their receiving group: the recorded
    dropped_replaced_production_share equals the own share of the replaced
    columns' steady production landing in bins without a state of its
    receiving group (1e-14), and is not 0; replaced_eigen_production_share
    is the own eigen production by delayed-born births over the total; the
    column status counts are the own ones (the replaced columns sampled)."""
    e = write_export(xw['world'], 951, no_births=(Z_BIN,)).open()
    arr = load_npz(e.files['npz']['path'])
    b = _bind([xw['kds']['a']], [e])
    op = build_operator(e, 'C2', delayed_columns=b.columns, **P4_OPERATOR)
    cols = xw['pb']['a']['cols']['cols']
    own = OwnOp(arr, cols, xw['pb']['a']['mask'])
    assert (1, Z_BIN) in own.states and (0, Z_BIN) not in own.states
    rec = op.record()
    dc = rec['delayed_columns']
    x = {st: own.x0[k] for k, st in enumerate(own.states)}
    made = dropped = 0.0
    for i in range(N_FAM + 1):
        g = 0 if i == 0 else 1
        y = sum(cols[i][:, bb] * x[(1, bb)] for bb in FUELED)
        made += float(y.sum())
        dropped += float(sum(y[d] for d in range(N2) if (g, d) not in x))
    assert dropped > 0.0
    assert abs(dc['dropped_replaced_production_share'] - dropped / made) <= W32_SHARE
    assert dc['new_state_bins'] == [Z_BIN]
    prod = own.prod
    assert abs(dc['replaced_eigen_production_share'] - prod[:, 1:].sum() / prod.sum()) <= 1e-15
    assert rec['column_status_counts'] == _own_status_counts(own, cols, prod, own.s)
    assert rec['column_status_counts']['sampled'] == 2 * len(FUELED) - 1


def test_w33_unequal_source_shares_divide_by_the_born_bin(xw):
    """REV-8f79bc2-01 (4): a kernel with unequal per-bin strengths (shares
    1 + 0.01 b, normalized) bound alone: its columns, moments and total
    moments are the own per-birth arrays divided by the born bin's share
    (C2 within 1e-15 x max|array|; C1 the own salt-weighted aggregation,
    1e-14); a division by the destination bin's share differs."""
    st = {b: 1.0 + 0.01 * b for b in FUELED}
    k = write_kernel(xw['world'], 'kstr_b', 845, kernel_model(6), terms=own_terms(strengths=st))
    pb = own_per_birth(k)
    sh = pb['share'][pb['mask']]
    assert np.max(sh) / np.min(sh) > 1.05
    b = _bind([k.open()], [xw['ds'][901]])
    own = own_dc([pb])
    for attr in ('columns', 'moments', 'total_moments'):
        assert _rel(getattr(b.columns, attr), getattr(own, attr)) <= W35_POOL, attr
    a = load_npz(k.npz)
    raw = np.asarray(a['C2_delayed_nu_fission_mean'], dtype=float)
    share = pb['share']
    by_dest = np.zeros_like(raw)
    by_dest[:, pb['mask']] = raw[:, pb['mask']] / np.where(share > 0, share, 1.0)[:, None, None]
    assert _rel(np.moveaxis(by_dest, -1, 0)[:, :, pb['mask']],
                b.columns.columns[1:][:, :, pb['mask']]) > 1e-3
    b1 = _bind([k.open()], [xw['ds'][901]], mesh='C1')
    own1 = own_dc([pb], mesh='C1')
    for attr in ('columns', 'moments', 'total_moments'):
        assert _rel(getattr(b1.columns, attr), getattr(own1, attr)) <= W33_OWN_C1, attr


# ================================================================ real data (00runs)

RUNS_ENV = 'MSRNOISE_MSRE_P7B_RUNS'
FULL = os.environ.get('MSRNOISE_MSRE_P7B_FULL') == '1'
P3_REL = 'msre-p3-r1-exports-full'
P7A_KERNELS = ('msre-p7a-r1-exports/seed801', 'msre-p7a-r1-exports/seed802')
P1_VOLUMES = Path('tfm_msre') / '2026-10-14' / 'p1-r2' / 'volumes'
CASE_C2 = ROOT / 'configs' / 'tfm' / 'msre_c2_C2.yaml'


@functools.lru_cache(maxsize=None)
def _real_root():
    """00runs of MSRNOISE_MSRE_P7B_RUNS, this checkout, or the main worktree
    of a linked one (git rev-parse --git-common-dir, no GIT_*) holding the
    P3 exports of record, or None."""
    cands = [Path(os.environ[RUNS_ENV])] if os.environ.get(RUNS_ENV) else []
    cands.append(ROOT / '00runs')
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent
                         / '00runs')
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / P3_REL / 'seed1' / 'tfm_msre_matrices.npz'):
            return c
    return None


def _need(*rels) -> Path:
    root = _real_root()
    if root is None:
        pytest.skip(f'the P3 exports of record ({P3_REL}) are absent or unreadable (CI)')
    for rel in rels:
        if not (readable_file(root / rel) or readable_dir(root / rel)):
            pytest.skip(f'{rel} is absent')
    return root


@functools.lru_cache(maxsize=None)
def _p4_case() -> dict:
    return yaml.safe_load(CASE_C2.read_text())


def _real_export(seed: int):
    """The P3 export of record ``seed`` opened with the P4 case's npz pin."""
    root = _need(f'{P3_REL}/seed{seed}')
    pin = {r['id']: r['sha256'] for r in _p4_case()['source']['replicas']}[f'seed{seed}']
    return tfm.open_artifact(root / P3_REL / f'seed{seed}', pin=pin)


def _p4_modes_dets():
    """P4's C2 modes and detectors (library classes) on its regions."""
    c = _p4_case()
    regions = {}
    for r in c['regions']:
        regions[r['id']] = list(r['bins']) if 'bins' in r else list(range(*r['bin_range']))
    modes = [tfm.SourceMode(region=regions.get(m.get('region'))) if m['kind'] == 'source'
             else tfm.ProductionScalingMode(region=regions.get(m.get('region')))
             for m in c['modes']]
    dets = [tfm.Detector(d['kind'], region=regions.get(d.get('region'))) for d in c['detectors']]
    return modes, dets


def _real_self_columns(ds, pool=None) -> DelayedColumns:
    """The self-replacement columns of a real export on C2 (own arithmetic,
    self_model on its arrays); with ``pool`` the moments carry its c2."""
    a = {k: np.asarray(ds.load(k.replace('C2_', '').replace('_mean', ''), 'C2'))
         for k in ('C2_bt_nu_fission_mean', 'C2_bt_delayed_nu_fission_mean',
                   'C2_prompt_nu_fission_mom_mean', 'C2_delayed_nu_fission_mom_mean',
                   'C2_nu_fission_mom_mean')}
    pb = self_model(a)
    if pool is not None:
        for key in ('prompt_nu_fission_mom', 'delayed_nu_fission_mom'):
            m = pb[key]
            for f in (range(N_FAM) if key.startswith('delayed') else [None]):
                mm = m if f is None else m[..., f]
                sm = pool.prompt if f is None else pool.delayed[..., f]
                ok = (mm[0] > 0) & (sm[0] > 0) & (sm[1] > 0)
                with np.errstate(divide='ignore', invalid='ignore'):
                    c2 = np.where(ok, sm[0] * sm[2] / np.where(ok, sm[1] ** 2, 1.0) - 1.0, 0.0)
                    t = np.where(ok, mm[1] / np.where(ok, mm[0], 1.0), 0.0)
                mm[2] = np.where(ok, mm[0] * t * t * (1.0 + c2), mm[2])
    # the columns of every bin with eigen delayed-born births (s_1 > 0), the empty
    # ones included (status 2: births, no tallied production; e.g. head bins)
    s = own_births(own_prod(a['C2_bt_nu_fission_mean'], a['C2_bt_delayed_nu_fission_mean']))
    mask = s[1:].sum(axis=0) > 0
    pb['mask'] = mask
    cc = own_card_columns(pb)
    return DelayedColumns(cc['cols'], cc['mom'], cc['tot'], np.flatnonzero(mask),
                          label='own:real-self')


def _real_self_check(ds, cols, shapes=None):
    modes, dets = _p4_modes_dets()
    w = own_omega()
    un = build_operator(ds, 'C2', shape_moments=shapes, **P4_OPERATOR)
    bo = build_operator(ds, 'C2', shape_moments=shapes, delayed_columns=cols, **P4_OPERATOR)
    ku, kb = tfm.solve(un, w, modes, dets).K, tfm.solve(bo, w, modes, dets).K
    assert kb.shape == (61, len(dets), len(modes))
    assert _per_obs_rel(kb, ku) <= W31_K_REL
    assert abs(bo.k / un.k - 1.0) <= W31_DK
    bu = np.array(un.parameters()['operator']['beta_by_family'])
    bb = np.array(bo.parameters()['operator']['beta_by_family'])
    assert np.max(np.abs(bb / bu - 1.0)) <= W31_DBETA
    assert abs(bo.parameters()['operator']['beta'] / un.parameters()['operator']['beta']
               - 1.0) <= W31_DBETA
    return bo


def test_real_w31_self_replacement_on_the_p3_seed1_export():
    """W3.1 (ii): the P3 seed-1 export of record on C2 (P4's pin), its own
    eigen G_i^(1) as replaced columns with its moments scaled per element
    (own arithmetic), against the unbound operator in P4's configuration
    (pooled, critical, two_moment, element, own shapes) with P4's eight
    modes and eight detectors at P4's 61 omega: max|dK| <= 1e-12 max|K| per
    (detector, mode), |dk|/k <= 1e-13, |d beta^op|/beta^op <= 1e-12; the
    delayed-born states are the eigen ones (every bin with eigen delayed-born
    births, the empty columns of the head bins included: no new state)."""
    ds = _real_export(1)
    cols = _real_self_columns(ds)
    bo = _real_self_check(ds, cols)
    assert bo.idx[1].size == cols.bins.size and bo.record()['delayed_columns'][
        'n_new_states'] == 0


@pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_MSRE_P7B_FULL=1 (five P3 exports)')
def test_real_w31_self_replacement_with_the_pooled_shapes():
    """W3.1 (ii) with shape_source pooled: the five P3 exports' pooled
    moments as shapes of seed 1's operator, the self-replacement kernel
    carrying seed 1's means and the pool's c2 (opt-in)."""
    dss = [_real_export(s) for s in range(1, 6)]
    pool = pool_moment_sets([moment_set(d, 'C2') for d in dss])
    _real_self_check(dss[0], _real_self_columns(dss[0], pool), shapes=pool)


def _real_kernels():
    root = _need(*P7A_KERNELS, str(P1_VOLUMES / 'volume_record.json'))
    ks = [tfm.open_artifact(root / rel) for rel in P7A_KERNELS]
    for k in ks:
        assert k.producer in readers.DC_PRODUCERS and k.manifest['build_name'] == 'necluster'
    return ks


def _own_aggregate_matrix(a, veq, mask, nm, n1):
    """The own aggregation with matrices: out = A a W, A[D, d] = 1 where
    nm[d] = D, W[b, B] = V[b] / sum of V over the masked sub-bins of B."""
    n2 = nm.size
    A = np.zeros((n1, n2))
    A[nm, np.arange(n2)] = 1.0
    W = np.zeros((n2, n1))
    for B in range(n1):
        subs = np.flatnonzero((nm == B) & mask)
        if subs.size:
            W[subs, B] = veq[subs] / veq[subs].sum()
    return np.einsum('Dd,...db,bB->...DB', A, np.asarray(a, dtype=float), W)


def test_real_w33_c1_aggregation_of_the_p7a_set():
    """W3.3 on the P7a set of record: per kernel the share-weighted
    aggregation of its C2 per-birth arrays reproduces its raw C1 per-birth
    arrays within 1e-12 x max|array| (DC2 (b) in per-birth form); the
    binding's C1 columns, moments and total moments on the P3 seed-1 export
    are the own V_salt_eq aggregation of the pooled C2 per-birth columns
    (V_salt_eq of the P1 volume record, equal to the kernels' own) within
    1e-14 x max|array|; the C1 states are the 84 fueled C1 bins."""
    root = _real_root()
    ks = _real_kernels()
    ds = _real_export(1)
    with np.load(root / P1_VOLUMES / 'volumes.npz') as z:
        veq = np.asarray(z['C2_V_salt_eq'], dtype=float)
    nm = ds.meshes['C2'].nesting_map(ds.meshes['C1'])
    n1 = ds.meshes['C1'].n_bins
    pbs = []
    for k in ks:
        assert np.array_equal(np.asarray(k.load('salt_eq_volume', 'C2', 'value')), veq)
        share2 = np.asarray(k.load('source_share', 'C2', 'value'))
        share1 = np.asarray(k.load('source_share', 'C1', 'value'))
        m2, m1 = share2 > 0, share1 > 0
        assert m2.sum() == P7T.N_SOURCE_REAL and m1.sum() == P7T.N_C1_SOURCE_REAL
        pb = {}
        for stem, ax in BORN_AXIS.items():
            a2 = _last2(np.asarray(k.load(stem, 'C2'), dtype=float), ax)
            a1 = _last2(np.asarray(k.load(stem, 'C1'), dtype=float), ax)
            p2 = np.where(m2, a2 / np.where(m2, share2, 1.0), 0.0)
            p1 = np.where(m1, a1 / np.where(m1, share1, 1.0), 0.0)
            agg = _own_aggregate_matrix(p2, share2, m2, nm, n1)
            assert _rel(agg, p1) <= W33_RAW_C1, stem
            pb[stem] = np.moveaxis(p2, (-2, -1), (ax - 1, ax))
        pb['mask'] = m2
        pbs.append(pb)
    b1 = V.bind_delayed_columns(ks, [ds], mesh='C1')
    pool = {key: (pbs[0][key] + pbs[1][key]) / 2.0 for key in BORN_AXIS}
    cc = own_card_columns(pool)
    for attr, arr in (('columns', cc['cols']), ('moments', cc['mom']),
                      ('total_moments', cc['tot'])):
        own = _own_aggregate_matrix(arr, veq, pbs[0]['mask'], nm, n1)
        assert _rel(getattr(b1.columns, attr), own) <= W33_OWN_C1, attr
    assert b1.columns.bins.size == P7T.N_C1_SOURCE_REAL


def _real_n0(ds, mesh):
    root = _real_root()
    vj = root / P1_VOLUMES / 'volume_record.json'
    vr = run_tfm._load_volume_record(vj, sha256(vj))
    spec = {'network': dict(TF.MSRE_NET, heads='mixed', return_fraction=1.0)}
    net, _ = run_tfm._flow_network(spec, vr, ds, mesh, 'primary')
    return net


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_real_w37_n0_with_the_p7a_set(mesh):
    """W3.7 (gated part) on the records: N0 (P6's msre network, heads mixed)
    on the P3 seed-1 export with the P7a set bound on the mesh: the
    no-column share is exactly 0 and FL1 holds within 1e-13."""
    ks = _real_kernels()
    ds = _real_export(1)
    b = V.bind_delayed_columns(ks, [ds], mesh=mesh)
    op = build_operator(ds, mesh, flow=_real_n0(ds, mesh), delayed_columns=b.columns,
                        **P4_OPERATOR)
    fr = op.record()['flow']
    assert fr['no_column_share'] == 0.0
    assert fr['conservation_max_abs_defect'] <= W37_FL1


@pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_MSRE_P7B_FULL=1 (reported F0 values)')
def test_real_w37_reported_stagnant_against_static_with_the_set():
    """W3.7 (reported, read against P8 F0's 1e-13; opt-in): on C2 with the
    P7a set, the stagnant network against the static operator on the P3
    seed-1 export: max|dK|/max|K| per (detector, mode) over the 61 omega and
    |dk|/k, printed; above 1e-13 the orchestrator names it to the owner."""
    ks = _real_kernels()
    ds = _real_export(1)
    b = V.bind_delayed_columns(ks, [ds], mesh='C2')
    modes, dets = _p4_modes_dets()
    w = own_omega()
    from msrnoise.tfm import flow as tflow
    fueled = b.columns.bins
    root = _real_root()
    with np.load(root / P1_VOLUMES / 'volumes.npz') as z:
        vse, vb = np.asarray(z['C2_V_salt_eq']), np.asarray(z['C2_bin_volume'])
    vol = np.where(vse > FUELED_TAU * vb, vse, 0.0)
    net = tflow.stagnant_network(vol.size, np.flatnonzero(vol > 0), volumes=vol)
    st = build_operator(ds, 'C2', delayed_columns=b.columns, **P4_OPERATOR)
    fl = build_operator(ds, 'C2', delayed_columns=b.columns, flow=net, **P4_OPERATOR)
    ks_, kf = tfm.solve(st, w, modes, dets).K, tfm.solve(fl, w, modes, dets).K
    dk = abs(fl.k / st.k - 1.0)
    print(f'W3.7 reported: max|dK|/max|K| = {_per_obs_rel(kf, ks_):.3e}, |dk|/k = {dk:.3e}, '
          f'{fueled.size} column bins')
    assert np.all(np.isfinite(kf))
