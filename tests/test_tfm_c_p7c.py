"""TFM-C P7c1: the P7 rerun on tnas with the build of record (paired with
p7-r1), the build link and the P1 binding checks. P7c1 made no code commit:
what is under test is its run tree ``00runs/tfm_c/2026-10-09/p7c-r1/``
(``evidence/sha256sums.txt`` 525e8dd0..., 115 files) beside p7-r1
(``00runs/tfm_c/2026-10-06/p7-r1/``, list 278f6788..., 53 files).

Card TASK-20261002-02, section P7c and its "P7c addendum" of 2026-10-09
(which governs where the two differ), with the owner's post-results E4
decision of 2026-10-10 ("Reclassify R1 rows as monotone"): on mesh R1 the
two MeshBorn rows ``A_mean.sum(axis=1)`` and ``M_mean[0].sum(axis=1)`` of
the production kernels move from class E to class M, plus an accounting row
(the rise equals p7-r1's out-of-mesh deficit within 1e-12 of the global M0,
and the new deficit is <= 1e-12); the original class-E values are kept as
history; every other E4 row stays as preregistered. Every expected value is
derived here from the card and the exports with independent numpy, never
from the tools:

* **Classes** (addendum, as in P7b4): E = max|new - old| / max|old| <=
  1e-12 (abs-max denominators); M = new >= old - 1e-12 max|old|
  elementwise; bitwise = equal dtype, shape and bytes; R = recorded only.
* **E1**: sum_j A[d, b, j] = M0[d, b] elementwise (relative to the element;
  an element with M0 = 0 must have no A), and sum_j hist_B = global M0, each
  <= 1e-12, on the four production kernels and both pilot exports; the
  manifest's ``containment`` fields too.
* **E2**: the time-bin bounds sum_j A t_lo^n <= M_n <= sum_j A t_hi^n
  (n = 1, 2) per element, globally on edges_B and per time bin of edges_B
  (M1 of bin j between hist_j t_lo and hist_j t_hi), each relative to its
  own bound, <= 1e-10 with no exemption; the manifest fields and the P1
  ``kernel_containment`` check. Power: the same rule refuses p7-r1's R1
  kernels (the histories that failed at 0.176 / 0.578 there).
* **E3**: the no-kernel share recomputed from the five reprov eigenvalue
  exports (bound to the kernel manifest by their npz sha256): the replica
  M0 in elements with no fixed-source M0, over the replica's sum, <= 1e-3;
  equal to the P1 record's per replica.
* **E4** (each production kernel against p7-r1's of the same seed and mesh;
  the pilot R1 export against p7-r1's pilot): hist_B E; A and M0 summed over
  MeshBorn E (R1 production: M plus the accounting rows, for the A and the
  M0 sums alike); M1, M2 summed over MeshBorn M; global M0 E, M1 and M2 M;
  the per-time-bin moments n = 0 E, n = 1, 2 M; the edges and the mesh
  bitwise; the (n,2n), (n,3n) rates and the secondaries per source neutron
  E, (n,4n) exactly 0.0; every ``*_std`` recorded only. Every npz key is
  in exactly one of these classes. The R1 rows' class-E history (5.26e-6 /
  2.58e-5 and 1.62e-6 / 3.56e-6) is recomputed and must fail class E.
* **E6** (a) ``build-link`` rerun from the records (exit 0, the line
  "build link verified: 4 kernels, reference d8c9a539...", the same record
  but its date and tool) and ``load_gate_record`` of the record of record;
  (b) its fields, the kernels exactly the four production manifests by
  their sha256 and no pilot; (c) the D3 and D4 records read directly;
  (d) the four kernel manifests; (e) the P1 binding records; (f) the
  negative control refused on ``compatibility_build`` only.
* **E10** ``changes_vs_p7_r1.json``: builds, conventions, the input sha256
  and the settings.xml diff (difflib here), the tool code (the snapshot
  list against ``git archive b08d278 tools src``), the E1-E5 values against
  the ones derived here, P1 old vs new from both trees' records, the p7-r1
  history; the evidence gate records' verdicts.
* **Data mutants** (addendum DM1-DM10 and own ones), applied in memory to
  the loaded real records; synthetic stand-ins of the same mutants run in
  CI. DM2 as written (global M1 x (1 - 1e-11)) survives: the real clock
  rise of the global M1 is +7.3e-9 relative, so the mutated record still
  satisfies class M; DM2a (M1 1e-11 below p7-r1's) is killed. DM1 is killed
  on the class-E rows (mesh A, the pilot); on R1 production a 1e-11
  increase is what the owner's class M plus accounting admits (killed as a
  decrease, or as a rise beyond the deficit).

Real-data tests skip before building any path when ``00runs/`` is absent
(this checkout, or the main worktree of a linked one found by ``git
rev-parse --git-common-dir``, the P5/P7b4 rule). ``MSRNOISE_P7C1_FULL=1``
adds the statepoint hashes of both trees and the P1 CLI reruns (about 3
min). Every git spawn runs without any ``GIT_*`` variable. No transport.
"""
from __future__ import annotations

import copy
import difflib
import functools
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable, readable_file

ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_P7C1_FULL') == '1'


def _git_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ------------------------------------------------------------------ card literals
# (from the card's P7c section, its addendum H-1..H-8, and the 2026-10-10
# execution record; the full sha256 values extend the card's prefixes)
TREE_LIST_SHA = '525e8dd0bd6a33158e3e84ba5783df49b3259de0b37e3a5e33ea561f599706a6'
TREE_N_FILES = 115
P7R1_LIST_SHA = '278f6788f992bd4cb0d05e074d1d5040d801c462ee5834cc89bcc129486d063e'
P7R1_N_FILES = 53
BUILD_RECORD_SHA = '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3'
NEW_EXE = 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912'
NEW_LIB = '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0'
NEW_COMMIT = '407ddfefce3481d4d01a5942cf485b054f4d7978'
P3_EXE = 'c9cf7cfe23aafcb2fc6239b62135c3875842d469981c73d87fe7f4dea0490d44'
P3_LIB = 'd02cc69bd8b854b70ea50453c16c3afe92f01b2079c4afc120a29c41cf7724b7'
P3_COMMIT = '1f95c65b97d0fc14cfaf0b358ad8058e56f84bd8'
CLEAN_BASE_SHA = 'd8c9a5398f3ef430636a2654b60f8d0be800e3ddb8e466470243fb4adc44b45e'
D3_SHA = 'bb97be3bd8b0c42d471ba69e4bd2ef999dd58fe5a27ae7f63fb69eb33a3723e9'
D4_SHA = '1d8ffaacd22978012b62a50e2566bcc8a987b73800b9af95904b7380da6af6e8'
N2_SHA = '6b8ef3e8a1935c2982ecaa9a8ee5e077203a72ebadd522282780beb5460b3e7e'
X0_SHA = '02a777d5f72c6d877d461d0c95ee6b2fb9d628359c727a4107575693e3d84871'
G3_SHA = 'c2865f0e312fc25fe93f3d0eb7ba3433fc07561466ad3ca664a72e9244ed9dbc'
LINK_SHA = '4827a482d27b1ac5b5bd5d859c3d9fefde5a6c01236163f52b79e031757861a4'
CHANGES_SHA = '48a9f3c84af88b7f476c06d9563b9ae5aec604386b2b9972264b7c5f0898f1f6'
XS_SHA = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'
OPT_LINE = '  <secondary_birth_inheritance>true</secondary_birth_inheritance>'
# H-3: inputs equal to p7-r1's, settings.xml p7-r1's plus OPT_LINE
SAME_INPUTS = {
    'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
    'source.h5': '81caf3b3c371be27b10c054528b90ca9c67bd383063f958b20fe47b2cf30cfcd',
    'tallies.xml': '169de19b33816b4887899098a3f5551033221d837e3938e096195da99c0a6350'}
NEW_SETTINGS = {
    'pilot': 'dfa8e81e20f9d4859936d0b3ee15d2a7477a251d6b5d508cbed3d27510999ff2',
    'fs_seed701': '7946e7f73cfc2afa888ef8b3f03604d52272a360b343b9c6ae9641af180a9dbc',
    'fs_seed702': '63abd2b737b84e5ab8ddaf826341a13ebf19c37dac3190dda780893d2ee377d8'}
# H-1: the tool code at b08d278 (the snapshot P7c1 ran) and p7-r1's
NEW_CODE = {
    'tools/tfm_c.py': '05d6f76c485548d9909b4875f999e2c9c4c7af057469207295574b7b33a322f7',
    'tools/tfm_b.py': 'af671bff3af2e54e908b7358ba0d1225a91697a622649e248cbb1e758ec211a6',
    'tools/tfm_b_p3.py': '7c8a466aa4272edd983f72fbad6bec97ed335fb53ba2efef5b32f51c0740b4ac',
    'tools/tfm_provenance.py': 'fd205a5573b25c6936bc96d53681bf2ef885ca162ff4f0411bffdf732ea02736',
    'src/msrnoise/tfm/validate.py': 'b023396de952f2545800c711ea2f52f6f0570ec5b7b05429fd1420a20cacef23',
    'src/msrnoise/tfm/readers.py': 'd68d835db2bc4eb1b9e500f86ae5c7d9a664b04a13f5f66f47387ba8e7627017'}
OLD_CODE = {
    'tools/tfm_c.py': '96d792f105440042eb95f4b2f2f6ab83347e1abf2fa4119f12dbb5a280b42c07',
    'src/msrnoise/tfm/readers.py': 'c6908556833fead31d1959c1ac37d30a2e45f1e0ceb2337e04caef3ad140f4f4'}
SNAPSHOT_BASE = 'b08d278'
SNAPSHOT_N_FILES = 58
# p7-r1 kernel npz (H-8), per seed and mesh
OLD_NPZ_PREFIX = {('701', 'A'): 'dc365891', ('701', 'R1'): '0e57bfda',
                  ('702', 'A'): '55554175', ('702', 'R1'): '10c69204'}
HISTORIES = {'pilot': 2_000_000, 'fs_seed701': 43_600_000, 'fs_seed702': 43_600_000}
SEEDS = {'pilot': 700, 'fs_seed701': 701, 'fs_seed702': 702}

LIM_E = 1e-12          # class E, class M, E1, the accounting rows
LIM_BOUND = 1e-10      # E2
LIM_SHARE = 1e-3       # E3
PILOT_CAP_S = 2 * 3.2 * 3600
RSS_CAP = 8e9
NPZ = 'tfm_c_ce_fixed_source_kernel.npz'
NPZ_KEYS = frozenset({
    'A_mean', 'A_std', 'M_mean', 'M_std', 'global_moments_mean', 'global_moments_std',
    'hist_B_mean', 'hist_B_std', 'time_bin_moments_B_mean', 'time_bin_moments_B_std',
    'edges_A_s', 'edges_B_s', 'mesh_dims', 'mesh_lower_left', 'mesh_upper_right'})
BITWISE_KEYS = ('edges_A_s', 'edges_B_s', 'mesh_dims', 'mesh_lower_left', 'mesh_upper_right')
STD_KEYS = frozenset(k for k in NPZ_KEYS if k.endswith('_std'))
# the npz keys that E4 gates (through the rows below) and the ones it records
GATED_KEYS = frozenset({'A_mean', 'M_mean', 'hist_B_mean', 'global_moments_mean',
                        'time_bin_moments_B_mean', *BITWISE_KEYS})
RECLASSIFIED = ('A_mean.sum(axis=1)', 'M_mean[0].sum(axis=1)')
# the production kernels (seed, mesh) and the exports E1/E2 judge
PRODUCTION = (('701', 'A'), ('701', 'R1'), ('702', 'A'), ('702', 'R1'))
E12_EXPORTS = PRODUCTION + (('pilot', 'A'), ('pilot', 'R1'))


# =========================================================== independent gates
# Pure numpy on reductions of the kernel npz; the real-data tests and the
# synthetic CI tests below run the same functions.

def reduce_kernel(arrs, *, bounds=True):
    """The reductions of one kernel export that E1-E4 judge. ``arrs`` is an
    npz mapping (lazy or a dict). A (d, b, j), M (n, d, b)."""
    keys = frozenset(arrs.files if hasattr(arrs, 'files') else arrs.keys())
    A = np.asarray(arrs['A_mean'], dtype=np.float64)
    M = np.array(arrs['M_mean'], dtype=np.float64)
    eA = np.array(arrs['edges_A_s'])
    red = {
        'keys': keys,
        'A_b': A.sum(axis=1),                 # summed over MeshBorn: (dest, time)
        'A_j': A.sum(axis=2),                 # summed over time: (dest, born)
        'A_tot': float(A.sum()),
        'M': M, 'M_b': M.sum(axis=2), 'M0_tot': float(M[0].sum()),
        'hist': np.array(arrs['hist_B_mean']), 'glob': np.array(arrs['global_moments_mean']),
        'tbm': np.array(arrs['time_bin_moments_B_mean']),
        'edges_A_s': eA, 'edges_B_s': np.array(arrs['edges_B_s']),
        'mesh_dims': np.array(arrs['mesh_dims']),
        'mesh_lower_left': np.array(arrs['mesh_lower_left']),
        'mesh_upper_right': np.array(arrs['mesh_upper_right'])}
    lo, hi = eA[:-1], eA[1:]
    if bounds:
        red.update(L1=A @ lo, U1=A @ hi, L2=A @ (lo * lo), U2=A @ (hi * hi))
    d_star = int(np.argmax(M[0].sum(axis=1)))           # the most productive dest
    red['d_star'], red['slab'] = d_star, np.array(A[d_star])
    return red


def e1_values(red):
    S, M0 = red['A_j'], red['M'][0]
    nz = M0 != 0
    per = float((np.abs(S[nz] - M0[nz]) / np.abs(M0[nz])).max()) if nz.any() else 0.0
    zero_bad = int(np.count_nonzero(S[~nz]))
    G0 = red['glob'][0]
    glob = float(abs(red['hist'].sum() - G0) / abs(G0))
    return {'per_element': per, 'zero_M0_with_A': zero_bad, 'global_B': glob,
            'pass': per <= LIM_E and glob <= LIM_E and zero_bad == 0}


def _bound_excess(lower, upper, m, active):
    """Worst relative excess of m beyond [lower, upper] over the active
    entries: (lower - m)/lower where lower > 0, (m - upper)/upper; where
    lower == 0 a negative m counts. Also counts the active entries outside
    the bounds by more than LIM_BOUND, and inactive ones with m != 0."""
    lo_pos = active & (lower > 0)
    below = (lower[lo_pos] - m[lo_pos]) / lower[lo_pos]
    above = (m[active] - upper[active]) / upper[active]
    neg_at_zero = int(np.count_nonzero(m[active & (lower == 0)] < 0))
    n_out = int(np.count_nonzero(below > LIM_BOUND) + np.count_nonzero(above > LIM_BOUND))
    stray = int(np.count_nonzero(m[~active]))
    return (float(below.max()) if below.size else -np.inf,
            float(above.max()) if above.size else -np.inf, neg_at_zero + n_out, stray)


def e2_values(red):
    S = red['A_j']
    act = S > 0
    out = {}
    for n, (L, U) in ((1, ('L1', 'U1')), (2, ('L2', 'U2'))):
        b, a, nbad, stray = _bound_excess(red[L], red[U], red['M'][n], act)
        out[f'elem_M{n}_below'], out[f'elem_M{n}_above'] = b, a
        out[f'elem_M{n}_n_bad'], out[f'elem_M{n}_stray'] = nbad, stray
    h, eB, g = red['hist'], red['edges_B_s'], red['glob']
    lo, hi = eB[:-1], eB[1:]
    for n in (1, 2):
        L, U = float(h @ lo ** n), float(h @ hi ** n)
        out[f'glob_M{n}_below'] = (L - g[n]) / L
        out[f'glob_M{n}_above'] = (g[n] - U) / U
    T1 = red['tbm'][1]
    b, a, nbad, stray = _bound_excess(h * lo, h * hi, T1, h > 0)
    out['tbin_M1_below'], out['tbin_M1_above'] = b, a
    out['tbin_n_bad'], out['tbin_stray'] = nbad, stray
    worst = max(v for k, v in out.items() if k.endswith(('_below', '_above')))
    counts = sum(v for k, v in out.items() if k.endswith(('_n_bad', '_stray')))
    out['worst'], out['counts'] = worst, counts
    out['pass'] = worst <= LIM_BOUND and counts == 0
    return out


def class_e(new, old):
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    if new.shape != old.shape:
        return {'class': 'E', 'value': np.inf, 'pass': False}
    den = float(np.abs(old).max()) if old.size else 0.0
    if den == 0.0:
        v = 0.0 if np.array_equal(new, old) else np.inf
    else:
        v = float(np.abs(new - old).max()) / den
    return {'class': 'E', 'value': v, 'pass': v <= LIM_E}


def class_m(new, old):
    new, old = np.asarray(new, dtype=np.float64), np.asarray(old, dtype=np.float64)
    if new.shape != old.shape:
        return {'class': 'M', 'value': -np.inf, 'pass': False}
    den = float(np.abs(old).max())
    viol = int(np.count_nonzero(new < old - LIM_E * den))
    rel = (new - old) / den if den > 0 else np.where(new == old, 0.0, -np.inf)
    return {'class': 'M', 'value': float(rel.min()), 'max_rel': float(rel.max()),
            'n_violations': viol, 'pass': viol == 0}


def bitwise(a, b):
    a, b = np.asarray(a), np.asarray(b)
    ok = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return {'class': 'bitwise', 'pass': bool(ok)}


def accounting(new, old, total):
    """The owner's accounting row for the out-of-mesh born deficit, on the
    A or the M0 total: rise = (S_new - S_old)/G0_old equals p7-r1's deficit
    1 - S_old/G0_old within LIM_E, and the new deficit 1 - S_new/G0_new is
    within LIM_E of 0."""
    g_old, g_new = old['glob'][0], new['glob'][0]
    rise = (new[total] - old[total]) / g_old
    d_old = 1.0 - old[total] / g_old
    d_new = 1.0 - new[total] / g_new
    return {'class': 'accounting', 'rise': rise, 'deficit_old': d_old, 'deficit_new': d_new,
            'value': max(abs(rise - d_old), abs(d_new)),
            'pass': abs(rise - d_old) <= LIM_E and abs(d_new) <= LIM_E}


def e4_rows(new, old, *, r1_production):
    """E4 under the owner's reading: the two MeshBorn rows of an R1
    production kernel are class M plus the accounting rows; every other
    row as preregistered."""
    meshborn = class_m if r1_production else class_e
    rows = {
        'hist_B_mean': class_e(new['hist'], old['hist']),
        'A_mean.sum(axis=1)': meshborn(new['A_b'], old['A_b']),
        'M_mean[0].sum(axis=1)': meshborn(new['M_b'][0], old['M_b'][0]),
        'M_mean[1].sum(axis=1)': class_m(new['M_b'][1], old['M_b'][1]),
        'M_mean[2].sum(axis=1)': class_m(new['M_b'][2], old['M_b'][2]),
        'global_moments_mean[0]': class_e(new['glob'][:1], old['glob'][:1]),
        'global_moments_mean[1]': class_m(new['glob'][1:2], old['glob'][1:2]),
        'global_moments_mean[2]': class_m(new['glob'][2:3], old['glob'][2:3]),
        'time_bin_moments_B_mean[0]': class_e(new['tbm'][0], old['tbm'][0]),
        'time_bin_moments_B_mean[1]': class_m(new['tbm'][1], old['tbm'][1]),
        'time_bin_moments_B_mean[2]': class_m(new['tbm'][2], old['tbm'][2])}
    for k in BITWISE_KEYS:
        rows[k] = bitwise(new[k], old[k])
    if r1_production:
        rows['accounting A'] = accounting(new, old, 'A_tot')
        rows['accounting M0'] = accounting(new, old, 'M0_tot')
    return rows


def failed_rows(rows):
    return sorted(k for k, r in rows.items() if not r['pass'])


def e4_secondaries(new_m, old_m):
    """The scalars of E4 from the two manifests: (n,2n), (n,3n) and the
    secondaries per source neutron class E, (n,4n) exactly 0.0 in both."""
    rn, ro = (m['secondaries']['reaction_rates_per_source_neutron'] for m in (new_m, old_m))
    rows = {k: class_e([rn[k]], [ro[k]]) for k in ('(n,2n)', '(n,3n)')}
    rows['(n,4n)'] = {'class': 'exact 0.0',
                      'pass': rn['(n,4n)'] == 0.0 and ro['(n,4n)'] == 0.0}
    rows['secondaries'] = class_e([new_m['secondaries']['secondary_neutrons_per_source_neutron']],
                                  [old_m['secondaries']['secondary_neutrons_per_source_neutron']])
    return rows


def no_kernel_share(rep_m0, kernel_m0):
    """The replica production share in elements without fixed-source M0."""
    mask = (rep_m0 > 0) & (kernel_m0 <= 0)
    return float(rep_m0[mask].sum() / rep_m0.sum()), int(mask.sum())


def e3_pass(shares):
    """E3: the share of EVERY replica (seed) is <= 1e-3: judged on the
    largest share, never on a mean over the seeds."""
    return max(shares) <= LIM_SHARE


def born_share(new, old):
    return float(np.abs(new['A_j'] - old['A_j']).sum() / (2.0 * old['A_j'].sum()))


def _with(red, **changes):
    """A shallow copy of a reduction with some entries replaced (the cached
    reductions are never mutated)."""
    out = dict(red)
    out.update(changes)
    return out


# ======================================================== synthetic (CI) checks
# Synthetic kernels with the export's 15 keys; tau = t for every event (the
# inherited clock), so M_n = sum_j A_j tau_j^n with tau_j inside bin j.

def _synthetic(seed=0, *, dests=3, borns=4):
    rng = np.random.default_rng(seed)
    eA = np.array([0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4])
    nb = eA.size - 1
    A = rng.uniform(0.1, 1.0, (dests, borns, nb)) * np.array([1.0, 3.0, 2.0, 0.5, 0.1])
    A[0, 1] = 0.0                                        # an element without production
    tau = eA[:-1] + rng.uniform(0.2, 0.8, nb) * np.diff(eA)
    M = np.stack([A.sum(axis=2), A @ tau, A @ tau ** 2])
    hist = A.sum(axis=(0, 1))
    glob = np.array([M[0].sum(), M[1].sum(), M[2].sum()])
    tbm = np.stack([hist, hist * tau, hist * tau ** 2])
    arrs = {'A_mean': A, 'M_mean': M, 'hist_B_mean': hist, 'global_moments_mean': glob,
            'time_bin_moments_B_mean': tbm, 'edges_A_s': eA, 'edges_B_s': eA.copy(),
            'mesh_dims': np.array([dests, 1, 1], dtype=np.int64),
            'mesh_lower_left': np.array([-1.0, -1.0, -1.0]),
            'mesh_upper_right': np.array([1.0, 1.0, 1.0])}
    for k in list(arrs):
        if k in ('A_mean', 'M_mean', 'hist_B_mean', 'global_moments_mean',
                 'time_bin_moments_B_mean'):
            arrs[k.replace('_mean', '_std')] = 0.01 * np.abs(arrs[k])
    return arrs


def _synthetic_pair(*, out_of_mesh=0.0, clk=1e-9):
    """(new, old): old is new with ``out_of_mesh`` of the global production
    missing from one born element (copies born outside the mesh) and the
    moments n >= 1 lower by ``clk`` (the clock restart)."""
    new = _synthetic()
    old = copy.deepcopy(new)
    for k in ('M_mean', 'global_moments_mean', 'time_bin_moments_B_mean'):
        old[k][1:] = old[k][1:] / (1.0 + clk)
    if out_of_mesh:
        g0 = new['global_moments_mean'][0]
        cut = out_of_mesh * g0
        a = old['A_mean'][1, 2]
        frac = cut / a.sum()
        old['A_mean'][1, 2] = a * (1.0 - frac)
        old['M_mean'][:, 1, 2] = old['M_mean'][:, 1, 2] * (1.0 - frac)
    return reduce_kernel(new), reduce_kernel(old), new


def test_synthetic_gates_pass_on_consistent_kernels():
    new, old, _ = _synthetic_pair()
    assert e1_values(new)['pass'] and e2_values(new)['pass']
    rows = e4_rows(new, old, r1_production=False)
    assert failed_rows(rows) == []
    # the clock rise is visible in the M rows and admitted by class M
    assert rows['global_moments_mean[1]']['value'] > 0
    assert rows['time_bin_moments_B_mean[1]']['max_rel'] > 0


def test_synthetic_classes():
    """E judges max|new - old| against max|old| (abs-max, also for an
    all-negative reference); M fails a decrease beyond 1e-12 max|old| and
    passes any increase; bitwise sees one ulp and a dtype change."""
    old = np.array([-4.0, -1.0, -2.0])
    assert class_e(old * (1 + 2e-13), old)['pass']
    assert class_e(old + np.array([0.0, 3e-12, 0.0]), old)['pass']        # 7.5e-13 of max|old|
    assert not class_e(old + np.array([0.0, 6e-12, 0.0]), old)['pass']    # 1.5e-12
    assert class_m(old + 1.0, old)['pass']
    assert class_m(old - np.array([0.0, 3e-12, 0.0]), old)['pass']        # 3e-12 < 1e-12 x 4
    assert not class_m(old - np.array([0.0, 5e-12, 0.0]), old)['pass']
    e = np.array([0.0, 1e-8, 1e-7])
    assert bitwise(e, e.copy())['pass']
    assert not bitwise(e, np.nextafter(e, 1.0))['pass']
    assert not bitwise(e, e.astype(np.float32))['pass']


def test_synthetic_mutants_dm1_to_dm6_and_dm10():
    """The addendum's data mutants on the synthetic kernel (class E rows)."""
    new, old, arrs = _synthetic_pair()
    base = e4_rows(new, old, r1_production=False)
    assert failed_rows(base) == []
    # DM1: one element of A summed over MeshBorn x (1 + 1e-11) (the largest)
    i = np.unravel_index(np.argmax(new['A_b']), new['A_b'].shape)
    a_b = new['A_b'].copy()
    a_b[i] *= 1 + 1e-11
    assert failed_rows(e4_rows(_with(new, A_b=a_b), old, r1_production=False)) == [
        'A_mean.sum(axis=1)']
    # DM2a: the global M1 1e-11 below the old one: class M fails
    g = new['glob'].copy()
    g[1] = old['glob'][1] * (1 - 1e-11)
    assert failed_rows(e4_rows(_with(new, glob=g), old, r1_production=False)) == [
        'global_moments_mean[1]']
    # DM3: two born bins swapped in one dest: the MeshBorn sum is invariant
    A = arrs['A_mean'].copy()
    A[2, [0, 3]] = A[2, [3, 0]]
    m3 = reduce_kernel(dict(arrs, A_mean=A))
    assert failed_rows(e4_rows(m3, old, r1_production=False)) == []
    assert not class_e(m3['A_j'], new['A_j'])['pass']           # the born axis did change
    # DM4: one hist_B bin x (1 + 1e-11) (the largest)
    h = new['hist'].copy()
    h[np.argmax(h)] *= 1 + 1e-11
    assert failed_rows(e4_rows(_with(new, hist=h), old, r1_production=False)) == [
        'hist_B_mean']
    # DM5: one element's M1 at (1 - 1e-9) x its lower bound: E2 fails
    M = new['M'].copy()
    M[1, 2, 3] = (1 - 1e-9) * new['L1'][2, 3]
    assert not e2_values(_with(new, M=M))['pass']
    # DM6: one element's M0 off by 1e-11 relative: E1 fails
    M = new['M'].copy()
    M[0, 1, 1] *= 1 + 1e-11
    assert not e1_values(_with(new, M=M))['pass']
    # DM10: every std x (1 + 1e-9): E4 unchanged
    mut = {k: (v * (1 + 1e-9) if k in STD_KEYS else v) for k, v in arrs.items()}
    assert e4_rows(reduce_kernel(mut), old, r1_production=False) == base


def test_synthetic_r1_reclassification_and_accounting():
    """The owner's reading on an R1-like pair: the out-of-mesh copies make
    the MeshBorn sums rise (class E fails, class M passes) by exactly the
    old deficit; a rise beyond the deficit or a decrease fails."""
    new, old, _ = _synthetic_pair(out_of_mesh=2e-8)
    pre = e4_rows(new, old, r1_production=False)
    assert failed_rows(pre) == list(sorted(RECLASSIFIED))          # class E history fails
    rows = e4_rows(new, old, r1_production=True)
    assert failed_rows(rows) == []
    acc = rows['accounting A']
    assert acc['deficit_old'] == pytest.approx(2e-8, rel=1e-6)
    assert abs(acc['rise'] - acc['deficit_old']) <= LIM_E and abs(acc['deficit_new']) <= LIM_E
    # a rise beyond the deficit (1e-9 of G0 more in one element): accounting fails, M passes
    extra = 1e-9 * new['glob'][0]
    a_b = new['A_b'].copy()
    a_b[0, 0] += extra
    m = _with(new, A_b=a_b, A_tot=new['A_tot'] + extra)
    bad = e4_rows(m, old, r1_production=True)
    assert failed_rows(bad) == ['accounting A']
    # a decrease of one MeshBorn element: class M fails
    i = np.unravel_index(np.argmax(old['A_b']), old['A_b'].shape)
    a_b = new['A_b'].copy()
    a_b[i] = old['A_b'][i] * (1 - 1e-11)
    assert 'A_mean.sum(axis=1)' in failed_rows(e4_rows(_with(new, A_b=a_b), old,
                                                       r1_production=True))


def test_synthetic_no_kernel_share():
    rep = np.array([[1.0, 2.0], [3.0, 4.0]])
    ker = np.array([[1.0, 0.0], [0.0, 5.0]])
    assert no_kernel_share(rep, ker) == (pytest.approx(0.5), 2)
    assert no_kernel_share(rep, np.ones_like(rep)) == (0.0, 0)


def test_synthetic_e3_judges_the_largest_share_of_the_seeds():
    """REV-4c27ff2-03 (GM10): a seed-dependent share. Five replicas, one of
    them 1.5e-3 above the limit and the others 1e-4: the mean (3.8e-4)
    passes, E3 does not; all at 9.9e-4 passes; the shares come from
    no_kernel_share on per-seed replica productions."""
    ker = np.array([[1.0, 0.0], [1.0, 1.0]])
    reps = [np.array([[1.0 - f, f], [0.0, 0.0]]) for f in (1.5e-3, 1e-4, 1e-4, 1e-4, 1e-4)]
    shares = [no_kernel_share(r, ker)[0] for r in reps]
    assert shares[0] == pytest.approx(1.5e-3, rel=1e-12)
    assert float(np.mean(shares)) <= LIM_SHARE
    assert e3_pass(shares) is False
    assert e3_pass([9.9e-4] * 5) is True and e3_pass([LIM_SHARE] * 5) is True


def test_synthetic_e2_counts_fail_without_a_bound_excess():
    """REV-4c27ff2-03 (GM6): E2 fails on its counts alone, with every
    relative excess inside the bounds: (i) a stray moment, M1 != 0 on an
    element without production (A = 0); (ii) a negative M1 where the lower
    bound is 0 (all of an element's A in the first bin, which starts at
    t = 0). The consistent kernel passes with zero counts."""
    arrs = _synthetic()
    base = e2_values(reduce_kernel(arrs))
    assert base['pass'] and base['counts'] == 0
    # (i) stray: element (0, 1) has A = 0 everywhere; give it a tiny M1
    M = arrs['M_mean'].copy()
    assert arrs['A_mean'][0, 1].sum() == 0.0 and M[1, 0, 1] == 0.0
    M[1, 0, 1] = 1e-30
    v = e2_values(reduce_kernel(dict(arrs, M_mean=M)))
    assert v['worst'] <= LIM_BOUND and v['elem_M1_stray'] == 1 and v['counts'] == 1
    assert v['pass'] is False
    # (ii) negative at a zero lower bound: element (2, 0) has A only in bin 0
    A, M = arrs['A_mean'].copy(), arrs['M_mean'].copy()
    A[2, 0, 1:] = 0.0
    M[:, 2, 0] = [A[2, 0].sum(), -1e-30, A[2, 0, 0] * 1e-18]
    v = e2_values(reduce_kernel(dict(arrs, A_mean=A, M_mean=M)))
    assert reduce_kernel(dict(arrs, A_mean=A))['L1'][2, 0] == 0.0
    assert v['worst'] <= LIM_BOUND and v['elem_M1_n_bad'] == 1 and v['counts'] == 1
    assert v['pass'] is False


# ================================================================ real data

def _real_root():
    """The repository root holding 00runs: this checkout, or the main
    worktree of a linked one (git rev-parse --git-common-dir, the P5/P7b4
    rule; git runs without any GIT_* variable)."""
    cands = [ROOT]
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_git_env())
        if p.returncode == 0:
            common = Path(p.stdout.strip())
            cands.append((common if common.is_absolute() else ROOT / common).resolve().parent)
    except (OSError, subprocess.SubprocessError):
        pass
    for c in cands:
        if readable_file(c / '00runs' / 'tfm_c' / '2026-10-09' / 'p7c-r1' / 'evidence'
                         / 'sha256sums.txt'):
            return c
    return None


# the real-data roots (None: every real-data test skips before building a path; CI)
REAL = _real_root()
TREE = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-09' / 'p7c-r1'
P7R1 = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-06' / 'p7-r1'
REPROV = None if REAL is None else REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'reprov'
RECORDS = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-09' / 'p7b4-r1' / 'records'
BUILD_RECORD = None if REAL is None else (REAL / '00runs' / 'tfm_c' / '2026-10-08' / 'p7b2-build'
                                          / 'build_record.json')
GATES_V2 = None if REAL is None else (REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'gates_v2'
                                      / 'manifest.json')

real = pytest.mark.skipif(REAL is None, reason='real P7c1 run tree not present or unreadable '
                                               '(00runs: 00runs/tfm_c/2026-10-09/p7c-r1)')
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_P7C1_FULL=1: statepoint hashes and the '
                                           'P1 CLI reruns (about 3 min)')


def _need(*paths):
    if REAL is None or not all(p is not None and readable(p) for p in paths):
        pytest.skip('real P7c1 run records not present or unreadable (00runs)')


@functools.lru_cache(maxsize=None)
def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_file(path) -> str:
    return _sha(str(Path(path).resolve()))


def _at_real(p):
    """A recorded path (absolute on the run host, or relative to the
    repository root) under this checkout's real-data root."""
    return REAL / _rel00(p)


def read_json(path):
    return json.loads(Path(path).read_text())


def _list(root):
    out = {}
    for line in (Path(root) / 'evidence' / 'sha256sums.txt').read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        out[name[2:] if name.startswith('./') else name] = sha
    return out


@functools.lru_cache(maxsize=None)
def tree_list():
    _need(TREE)
    return _list(TREE)


@functools.lru_cache(maxsize=None)
def p7r1_list():
    _need(P7R1)
    return _list(P7R1)


def bound(path):
    """A file of either tree, verified against its tree's sha256 list."""
    path = Path(path)
    for root, lst in ((TREE, tree_list), (P7R1, p7r1_list)):
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            continue
        listed = lst().get(rel)
        assert listed is not None, f'{rel} is not in the sha256 list of {root}'
        assert sha_file(path) == listed, f'{path} differs from its sha256 list'
        return path
    raise AssertionError(f'{path} is in neither run tree')


def _run_dir(which, run):
    return (TREE if which == 'new' else P7R1) / run / 'run'


def _export(which, seed, mesh):
    run = 'pilot' if seed == 'pilot' else f'fs_seed{seed}'
    return (TREE if which == 'new' else P7R1) / run / f'export_{mesh}'


def manifest(which, seed, mesh):
    _need(TREE, P7R1)
    return read_json(bound(_export(which, seed, mesh) / 'manifest.json'))


@functools.lru_cache(maxsize=None)
def red(which, seed, mesh):
    """The reduction of one export (cached; never mutated by a test)."""
    _need(TREE, P7R1)
    p = bound(_export(which, seed, mesh) / NPZ)
    with np.load(p, allow_pickle=False) as z:
        return reduce_kernel(z, bounds=(which == 'new'))


def _rel00(p):
    """A path from its last ``00runs/`` on (REV-4c27ff2-01: the last, so a
    workspace that itself lies under 00runs/, e.g. a clone in 00runs/tmp with
    a symlinked 00runs, compares like the main checkout)."""
    s = str(p)
    i = s.rfind('00runs/')
    return s[i:] if i >= 0 else s


def _p1(name):
    _need(TREE)
    d = TREE / 'p1_checks' / name
    m = read_json(bound(d / 'manifest.json'))
    rec_path = bound(d / 'check_record.json')
    assert m['check_record_sha256'] == sha_file(rec_path)
    return m, read_json(rec_path)


# ------------------------------------------------------------ the run trees

@real
def test_run_tree_list_of_record():
    """The run tree's list is the one of record (525e8dd0..., 115 files);
    every listed file but the three statepoints hashes as listed (those are
    the FULL test), and each statepoint's listed sha256 is the one its
    run_info and its kernel manifests record."""
    _need(TREE)
    lst_path = TREE / 'evidence' / 'sha256sums.txt'
    assert sha_file(lst_path) == TREE_LIST_SHA
    lst = tree_list()
    assert len(lst) == TREE_N_FILES and len(set(lst)) == TREE_N_FILES
    bad = [n for n, s in lst.items() if '/statepoint.' not in n and sha_file(TREE / n) != s]
    assert bad == []
    for run, sp in (('pilot', 'statepoint.20.h5'), ('fs_seed701', 'statepoint.218.h5'),
                    ('fs_seed702', 'statepoint.218.h5')):
        listed = lst[f'{run}/run/{sp}']
        ri = read_json(bound(TREE / run / 'run' / 'run_info.json'))
        assert ri['statepoints_sha256'] == {sp: listed}
        for mesh in ('A', 'R1'):
            assert manifest('new', 'pilot' if run == 'pilot' else run[-3:], mesh)[
                'statepoint_sha256'] == listed
    # the records named by the dispatch and the card are in the list
    for n in ('changes_vs_p7_r1.json', 'build_link/manifest.json',
              'evidence/gates_production_r2.json', 'evidence/gates_e4_r2.json',
              'evidence/gates_e6_r2.json', 'evidence/p7r1_history.json'):
        assert n in lst
    assert lst['changes_vs_p7_r1.json'] == CHANGES_SHA
    assert lst['build_link/manifest.json'] == LINK_SHA


@real
def test_p7r1_tree_unchanged():
    """p7-r1 is never modified: its list is 278f6788... with 53 files, and
    every listed file but the statepoints hashes as listed."""
    _need(P7R1)
    assert sha_file(P7R1 / 'evidence' / 'sha256sums.txt') == P7R1_LIST_SHA
    lst = p7r1_list()
    assert len(lst) == P7R1_N_FILES
    assert [n for n, s in lst.items() if '/statepoint.' not in n
            and sha_file(P7R1 / n) != s] == []
    for (seed, mesh), pre in OLD_NPZ_PREFIX.items():
        assert lst[f'fs_seed{seed}/export_{mesh}/{NPZ}'].startswith(pre)


@real
@full
def test_full_statepoints_hash_as_listed():
    _need(TREE, P7R1)
    for root, lst in ((TREE, tree_list()), (P7R1, p7r1_list())):
        sps = {n: s for n, s in lst.items() if '/statepoint.' in n}
        assert len(sps) == 3
        assert {n: sha_file(root / n) for n in sps} == sps


@real
@pytest.mark.parametrize('run', ['pilot', 'fs_seed701', 'fs_seed702'])
def test_run_records_tnas_12_threads_build_of_record(run):
    """Every run record says tnas, 12 threads, the build of record (the
    three pins, ``build_check.equal`` and spec version 2), the ENDF/B-VII.1
    cross sections, returncode 0 and the budget; the spec holds the opt-in
    and the expected build."""
    _need(TREE)
    ri = read_json(bound(_run_dir('new', run) / 'run_info.json'))
    spec = read_json(bound(_run_dir('new', run) / 'tfm_c_ce_spec.json'))
    assert ri['returncode'] == 0 and ri['host'] == 'tnas' and ri['OMP_NUM_THREADS'] == '12'
    assert ri['host_record_start']['hostname'] == 'tnas'
    pins = {'executable_sha256': NEW_EXE, 'libopenmc_sha256': NEW_LIB,
            'commit_hash_printed': NEW_COMMIT}
    bc = ri['build_check']
    assert bc['equal'] is True and bc['spec_version'] == 2
    assert {k: bc['got'][k] for k in pins} == pins == {k: bc['expected'][k] for k in pins}
    ob = ri['openmc_binary']
    assert (ob['sha256'], ob['libopenmc']['sha256'], ob['commit_hash_printed']) == (
        NEW_EXE, NEW_LIB, NEW_COMMIT)
    assert ob['path'].endswith('/openmc-p7b/bin/openmc')
    assert NEW_COMMIT in ob['version_output']
    assert ri['cross_sections']['sha256'] == XS_SHA
    assert ri['cross_sections']['path'] == '/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml'
    assert ri['histories_total'] == HISTORIES[run]
    assert ri['inputs_sha256'] == dict(SAME_INPUTS, **{'settings.xml': NEW_SETTINGS[run]})
    assert spec['artifact_schema_version'] == 2 and spec['secondary_birth_inheritance'] is True
    assert spec['budget']['histories_total'] == HISTORIES[run]
    eb = spec['expected_build']
    assert {k: eb[k] for k in pins} == pins and eb['build_record']['sha256'] == BUILD_RECORD_SHA
    assert spec['settings_opt_in']['element'] == 'secondary_birth_inheritance'


@real
def test_pilot_projection_and_memory():
    """The pilot rule: 2 x 4.36e7 histories at the pilot's rate project at
    most 6.4 h, and its peak RSS is at most 8 GB."""
    _need(TREE)
    ri = read_json(bound(_run_dir('new', 'pilot') / 'run_info.json'))
    projected = 2 * HISTORIES['fs_seed701'] / ri['histories_per_s_wall']
    assert projected <= PILOT_CAP_S                     # 2.84 h
    assert ri['histories_per_s_wall'] == pytest.approx(
        HISTORIES['pilot'] / ri['wall_time_s'], rel=1e-2)
    assert ri['peak_rss_children_bytes'] <= RSS_CAP


# ---------------------------------------------------------------- inputs (H-3)

def _settings_diff(run):
    old = (_run_dir('old', run) / 'settings.xml').read_text().splitlines()
    new = (_run_dir('new', run) / 'settings.xml').read_text().splitlines()
    d = list(difflib.unified_diff(old, new, lineterm='', n=0))
    added = [x for x in d[2:] if x.startswith('+')]
    removed = [x for x in d[2:] if x.startswith('-')]
    return old, new, added, removed


@real
@pytest.mark.parametrize('run', ['pilot', 'fs_seed701', 'fs_seed702'])
def test_generated_inputs_paired_with_p7r1(run):
    """geometry, materials, source.h5 and tallies.xml are byte-equal to
    p7-r1's and to H-3's sha256; settings.xml is p7-r1's plus exactly one
    line, the opt-in, before ``</settings>``; E10 records the same."""
    _need(TREE, P7R1)
    for f, sha in SAME_INPUTS.items():
        assert sha_file(bound(_run_dir('new', run) / f)) == sha
        assert sha_file(bound(_run_dir('old', run) / f)) == sha
    assert sha_file(bound(_run_dir('new', run) / 'settings.xml')) == NEW_SETTINGS[run]
    old, new, added, removed = _settings_diff(run)
    assert added == ['+' + OPT_LINE] and removed == []
    assert new == old[:-1] + [OPT_LINE, '</settings>'] and old[-1] == '</settings>'
    rec = read_json(bound(TREE / 'changes_vs_p7_r1.json'))['inputs_sha256'][run]
    files = list(SAME_INPUTS) + ['settings.xml']
    assert rec['old'] == {f: sha_file(_run_dir('old', run) / f) for f in files}
    assert rec['new'] == {f: sha_file(_run_dir('new', run) / f) for f in files}
    assert rec['equal_except_settings'] == {f: True for f in SAME_INPUTS}
    assert rec['settings_xml_added_lines'] == added
    assert rec['settings_xml_removed_lines'] == removed


# ------------------------------------------------------------------- E1, E2

def _p1_name(seed, mesh):
    return f'{seed}_{mesh}'


@real
@pytest.mark.parametrize('seed,mesh', E12_EXPORTS)
def test_e1_sum_A_equals_M0(seed, mesh):
    v = e1_values(red('new', seed, mesh))
    assert v['zero_M0_with_A'] == 0
    assert v['per_element'] <= LIM_E and v['global_B'] <= LIM_E      # 2e-15 .. 1.3e-14
    c = manifest('new', seed, mesh)['containment']
    assert c['sum_A_vs_M0_le_1e-12'] is True
    for k in ('per_element_edges_A', 'global_edges_B'):
        assert c[k]['sum_A_vs_M0_max_rel'] <= LIM_E


@real
@pytest.mark.parametrize('seed,mesh', E12_EXPORTS)
def test_e2_time_bin_bounds_no_exemption(seed, mesh):
    """E2 recomputed: every element, the global edges_B moments and every
    time bin of edges_B inside its bounds (each worst value well inside:
    <= -1e-6); the manifest fields and the P1 kernel_containment check."""
    v = e2_values(red('new', seed, mesh))
    assert v['pass'] and v['counts'] == 0
    assert v['worst'] <= -1e-6                      # R1 701: -5.6e-6; the prediction <= 1e-12
    c = manifest('new', seed, mesh)['containment']
    for k in ('per_element_edges_A', 'global_edges_B'):
        assert c[k]['worst_violation_rel'] <= LIM_BOUND and c[k]['zero_M0_with_nonzero_A'] == 0
        assert c[k]['pass'] is True
    tb = c['per_time_bin_edges_B']
    assert tb['M1_below_lower_max_rel'] <= LIM_BOUND and tb['M1_above_upper_max_rel'] <= LIM_BOUND
    assert tb['n_bins_below_lower_bound'] == 0
    _, rec = _p1(_p1_name(seed, mesh))
    if seed == 'pilot':                     # a kernel-only check: the export is the artifact
        (art,) = rec['artifacts']
        assert _rel00(art['subject']['path']) == _rel00(_export('new', seed, mesh))
        kc = art['checks']['kernel_containment']
    else:
        kc = rec['fixed_source_kernel']['checks']['kernel_containment']
    assert kc['status'] == 'pass' and kc['limits']['bounds_rel'] == LIM_BOUND
    assert kc['limits']['sum_A_vs_M0_rel'] == LIM_E


@real
@pytest.mark.parametrize('seed,mesh', PRODUCTION)
def test_e2_power_the_same_histories_failed_at_p7r1(seed, mesh):
    """The paired p7-r1 kernels: E2 recomputed here refuses both R1 kernels
    (a restarted clock puts M1 below its lower bound) and passes both A
    kernels, as p7-r1's P1 checks did (R1 refused on kernel_containment,
    0.176 / 0.578)."""
    old = red('old', seed, mesh)
    with np.load(bound(_export('old', seed, mesh) / NPZ)) as z:
        A = z['A_mean']
        e = z['edges_A_s']
        old_b = _with(old, L1=A @ e[:-1], U1=A @ e[1:], L2=A @ e[:-1] ** 2, U2=A @ e[1:] ** 2)
    v = e2_values(old_b)
    m = manifest('old', seed, mesh)['containment']['per_element_edges_A']['worst_violation_rel']
    if mesh == 'R1':
        assert not v['pass'] and v['elem_M1_below'] > 1e-2 and m > 0.1
    else:
        assert v['pass'] and m < 0


# ------------------------------------------------------------------------- E3

@functools.lru_cache(maxsize=None)
def replica_m0(mesh):
    """M0 of the five reprov eigenvalue exports on a mesh, each bound to the
    sha256 the kernel manifest records for it."""
    _need(REPROV, TREE)
    src = {Path(e['dir']).parent.name: e
           for e in manifest('new', '701', mesh)['source_exports']}
    out = {}
    for s in range(1, 6):
        p = REPROV / f'eig_seed{s}' / 'export' / 'tfm_b_matrices.npz'
        assert sha_file(p) == src[f'eig_seed{s}']['npz_sha256']
        with np.load(p) as z:
            out[s] = np.array(z['r1_nu_fission_mom_mean' if mesh == 'R1'
                                else 'nu_fission_mom_mean'][0])
    return out


@real
def test_pilot_share_and_coverage_reported():
    """E3 does not apply to the pilot (2e6 histories): its R1 share is
    recomputed here (about 1.08e-2, as p7-r1's pilot) and equals the
    coverage record's measured share per replica; that record is the
    preflight run with the P7c pilot (N_required beside p7-r1's 4.344e7),
    reported only."""
    _need(TREE, P7R1)
    cov = read_json(bound(TREE / 'coverage_R1' / 'coverage.json'))
    old = read_json(bound(P7R1 / 'coverage_R1' / 'coverage.json'))
    assert cov['kind'] == old['kind'] == 'ce fixed-source coverage preflight'
    assert cov['mesh_key'] == 'R1' and cov['target'] == LIM_SHARE
    assert _rel00(cov['pilot']['dir']) == _rel00(_export('new', 'pilot', 'R1'))
    assert cov['pilot']['manifest_sha256'] == sha_file(_export('new', 'pilot', 'R1')
                                                       / 'manifest.json')
    assert cov['pilot']['histories'] == HISTORIES['pilot']
    k0 = red('new', 'pilot', 'R1')['M'][0]
    for s, m0 in replica_m0('R1').items():
        share, n = no_kernel_share(m0, k0)
        assert 5e-3 < share < 2e-2
        assert cov['pilot']['measured'][str(s)]['share'] == pytest.approx(share, rel=1e-12)
        assert cov['pilot']['measured'][str(s)]['n_elements'] == n
    assert old['projection']['histories_required'] == pytest.approx(4.344e7, rel=1e-3)
    assert cov['projection']['histories_required'] == pytest.approx(4.344e7, rel=2e-2)


@real
@pytest.mark.parametrize('seed,mesh', PRODUCTION)
def test_e3_no_kernel_share(seed, mesh):
    """The share recomputed from the replicas equals the P1 record's per
    replica and the manifest preview's, and is <= 1e-3 (R1 6.36e-4 /
    6.51e-4, A <= 4.5e-7); the P1 no_kernel_share check passes at 1e-3."""
    k0 = red('new', seed, mesh)['M'][0]
    mine = {s: no_kernel_share(m0, k0) for s, m0 in replica_m0(mesh).items()}
    assert e3_pass([v[0] for v in mine.values()])
    if mesh == 'R1':
        assert min(v[0] for v in mine.values()) > 5e-4            # the R1 core-edge share
    prev = manifest('new', seed, mesh)['no_kernel_share_preview']
    assert prev['limit'] == LIM_SHARE and prev['max'] <= LIM_SHARE
    _, rec = _p1(_p1_name(seed, mesh))
    nk = rec['fixed_source_binding']['checks']['no_kernel_share']
    assert nk['status'] == 'pass' and nk['limits']['max'] == LIM_SHARE
    for s, (share, n) in mine.items():
        key = [k for k in nk['values']['share'] if f':seed{s}:' in k]
        assert len(key) == 1
        assert nk['values']['share'][key[0]] == pytest.approx(share, rel=1e-12, abs=1e-300)
        assert nk['values']['n_elements'][key[0]] == n
        assert prev['per_source_export_seed'][str(s)]['share'] == pytest.approx(
            share, rel=1e-12, abs=1e-300)
    assert nk['values']['max'] == pytest.approx(max(v[0] for v in mine.values()), rel=1e-12)


# ------------------------------------------------------------------------- E4

E4_PAIRS = PRODUCTION + (('pilot', 'R1'),)


def _r1_production(seed, mesh):
    return mesh == 'R1' and seed != 'pilot'


@real
@pytest.mark.parametrize('seed,mesh', E4_PAIRS)
def test_e4_paired_with_p7r1(seed, mesh):
    """Every E4 row under the owner's reading passes, far from its limit:
    the E rows <= 1e-14, the M rows' worst decrease >= -1e-14 of max|old|,
    the accounting rows (R1 production) <= 1e-13; the edges and the mesh
    bitwise. The pilot stays class E (it passed so before production)."""
    new, old = red('new', seed, mesh), red('old', seed, mesh)
    rows = e4_rows(new, old, r1_production=_r1_production(seed, mesh))
    assert failed_rows(rows) == []
    for k, r in rows.items():
        if r['class'] == 'E':
            assert r['value'] <= 1e-14, k
        elif r['class'] == 'M':
            assert r['value'] >= -1e-14, k
        elif r['class'] == 'accounting':
            assert r['value'] <= 1e-13, k
    # the clock rises of M1 and M2 (CLK, recorded) are positive and small
    for k in ('global_moments_mean[1]', 'global_moments_mean[2]'):
        assert 1e-10 < rows[k]['value'] < 1e-7
    # the pilot (2e6 histories) has no out-of-mesh copy: the accounting holds there too
    if mesh == 'R1' and seed == 'pilot':
        assert accounting(new, old, 'A_tot')['pass'] and accounting(new, old, 'M0_tot')['pass']


@real
@pytest.mark.parametrize('seed,mesh', E4_PAIRS)
def test_e4_secondaries(seed, mesh):
    nm, om = manifest('new', seed, mesh), manifest('old', seed, mesh)
    rows = e4_secondaries(nm, om)
    assert failed_rows(rows) == []
    for m in (nm, om):
        r = m['secondaries']['reaction_rates_per_source_neutron']
        assert m['secondaries']['secondary_neutrons_per_source_neutron'] == pytest.approx(
            r['(n,2n)'] + 2 * r['(n,3n)'] + 3 * r['(n,4n)'], rel=1e-14)
    card = {'701': 2.5998e-4, '702': 2.5936e-4}
    if seed in card:
        assert nm['secondaries']['secondary_neutrons_per_source_neutron'] == pytest.approx(
            card[seed], rel=5e-5)


@real
@pytest.mark.parametrize('seed', ['701', '702'])
def test_e4_r1_preregistered_class_e_is_history(seed):
    """The two R1 MeshBorn rows fail the preregistered class E (the values
    the owner saw: 5.26e-6 / 2.58e-5 and 1.62e-6 / 3.56e-6); their rise is
    p7-r1's out-of-mesh deficit (1.097e-8 / 3.847e-8 of M0) to 1e-12; the
    E10 record keeps the class-E values, class and outcome, and names the
    two rows on R1 only; mesh A keeps class E on every row."""
    new, old = red('new', seed, 'R1'), red('old', seed, 'R1')
    pre = e4_rows(new, old, r1_production=False)
    assert failed_rows(pre) == sorted(RECLASSIFIED)
    owner = {'701': (5.26e-6, 1.62e-6), '702': (2.58e-5, 3.56e-6)}[seed]
    assert pre['A_mean.sum(axis=1)']['value'] == pytest.approx(owner[0], rel=5e-3)
    assert pre['M_mean[0].sum(axis=1)']['value'] == pytest.approx(owner[1], rel=5e-3)
    acc = accounting(new, old, 'A_tot')
    deficit = {'701': 1.097e-8, '702': 3.847e-8}[seed]
    assert acc['deficit_old'] == pytest.approx(deficit, rel=1e-3)
    assert acc['rise'] / acc['deficit_old'] == pytest.approx(1.0, abs=1e-5)
    rec = read_json(bound(TREE / 'changes_vs_p7_r1.json'))['post_results_reclassification']
    assert rec['mesh'] == 'R1' and rec['rows'] == list(RECLASSIFIED)
    assert set(rec['per_kernel']) == {'701_R1', '702_R1'}
    hist = rec['per_kernel'][f'{seed}_R1']['history_class_E']
    for row in RECLASSIFIED:
        h = hist[row]
        assert (h['class'], h['limit'], h['pass']) == ('E', LIM_E, False)
        assert h['value'] == pytest.approx(pre[row]['value'], rel=1e-9)
        cm = rec['per_kernel'][f'{seed}_R1']['class_M'][row]
        assert (cm['class'], cm['reclassified_from'], cm['pass']) == ('M', 'E', True)
    # REV-4c27ff2-02: the first evaluation's record (the preregistered class E
    # outcome the owner saw) is the tree's evidence/gates_production.json: its
    # sha256 is the listed one, and its two R1 rows fail class E at these values
    first = rec['first_evaluation']
    assert _rel00(first['record']).endswith('/evidence/gates_production.json')
    assert first['sha256'] == tree_list()['evidence/gates_production.json']
    g1 = read_json(bound(TREE / 'evidence' / 'gates_production.json'))
    assert g1['pass'] is False and f"{seed}_R1: ['E3', 'E4']" in g1['failed']
    for row in RECLASSIFIED:
        h = g1['kernels'][f'{seed}_R1']['E4']['gated'][row]
        assert (h['class'], h['limit'], h['pass']) == ('E', LIM_E, False)
        assert h['value'] == pytest.approx(pre[row]['value'], rel=1e-9)
        assert g1['kernels'][f'{seed}_A']['E4']['gated'][row]['pass'] is True
    e4 = read_json(bound(TREE / 'changes_vs_p7_r1.json'))['e4']
    for row in RECLASSIFIED:
        assert e4[f'{seed}_A']['E4_gated'][row]['class'] == 'E'
        assert 'reclassified_from' not in e4[f'{seed}_A']['E4_gated'][row]
        assert e4['pilot_R1_vs_p7r1_pilot']['E4_gated'][row]['class'] == 'E'


@real
@pytest.mark.parametrize('seed,mesh', E4_PAIRS)
def test_e4_every_npz_key_classified(seed, mesh):
    """Every npz key of both exports is gated by an E4 row or recorded (a
    std); none is left out."""
    for which in ('new', 'old'):
        keys = red(which, seed, mesh)['keys']
        assert keys == NPZ_KEYS
    assert GATED_KEYS | STD_KEYS == NPZ_KEYS and not GATED_KEYS & STD_KEYS


# ------------------------------------------------------------------------- E6

def _kernel_manifest_shas():
    return {sha_file(bound(_export('new', s, m) / 'manifest.json')): _export('new', s, m)
            for s, m in PRODUCTION}


def _pilot_manifest_shas():
    return {sha_file(bound(_export('new', 'pilot', m) / 'manifest.json')) for m in ('A', 'R1')}


def e6b_failures(link, kernels, pilots):
    """E6 (b) on a build-link record: the fields of record, and the kernels
    exactly the four production manifests by their sha256, no pilot."""
    f = []
    want = {'kind': 'tfm_c build link', 'phase': 'TFM-C P7b',
            'secondary_birth_inheritance': True}
    f += [k for k, v in want.items() if link.get(k) != v]
    if link.get('build_record', {}).get('sha256') != BUILD_RECORD_SHA:
        f.append('build_record')
    if link.get('build') != {'libopenmc_sha256': NEW_LIB, 'commit_printed': NEW_COMMIT,
                             'executable_sha256': NEW_EXE}:
        f.append('build')
    n = link.get('neutrality', {})
    if (n.get('sha256'), n.get('pass')) != (D3_SHA, True):
        f.append('neutrality')
    if link.get('reference_clean_base', {}).get('statepoint_sha256') != CLEAN_BASE_SHA:
        f.append('reference_clean_base')
    c = link.get('convention', {})
    if (c.get('sha256'), c.get('verdict')) != (D4_SHA, 'P3/P5 stand'):
        f.append('convention')
    ks = link.get('kernels', {})
    if set(ks) != set(kernels):
        f.append('kernels')
    elif any(_rel00(ks[k]) != _rel00(v) for k, v in kernels.items()):
        f.append('kernel paths')
    if set(ks) & set(pilots):
        f.append('pilot pinned')
    return f


def e6c_failures(d3, d4):
    f = []
    if d3.get('pass') is not True or d3.get('kind') != 'tfm_c neutrality':
        f.append('D3 pass')
    checks = {
        'D4 kind': d4.get('kind') == 'tfm_c convention measurement',
        'D4 verdict': d4.get('verdict') == 'P3/P5 stand',
        'D4 failed': d4.get('failed') == [],
        'D4 n0': d4.get('n0', {}).get('pass') is True,
        'D4 neutrality': (d4.get('neutrality', {}).get('pass'),
                          d4.get('neutrality', {}).get('sha256')) == (True, D3_SHA),
        'D4 n2': (d4.get('n2_classification', {}).get('pass'),
                  d4.get('n2_classification', {}).get('sha256'),
                  d4.get('n2_classification', {}).get('failed')) == (True, N2_SHA, []),
        'D4 x0': (d4.get('x0', {}).get('reading'), d4.get('x0', {}).get('sha256')) == (
            'bitwise', X0_SHA),
        'D4 p1 on': d4.get('p1_checks', {}).get('on', {}).get('pass') is True
                    and d4['p1_checks']['on'].get('n_refusals') == 0}
    return f + [k for k, ok in checks.items() if not ok]


def e6d_failures(m):
    f = []
    want = {'artifact_schema_version': 2, 'phase': 'TFM-C P7', 'kind': 'ce fixed-source kernel',
            'secondary_birth_inheritance': True, 'omp_num_threads': '12'}
    f += [k for k, v in want.items() if m.get(k) != v]
    if m.get('build_record', {}).get('sha256') != BUILD_RECORD_SHA:
        f.append('build_record')
    a = m.get('statepoint_opt_in_attribute', {})
    if (a.get('value'), a.get('on')) != (1, True):
        f.append('statepoint_opt_in_attribute')
    run = m.get('build_check', {}).get('run', {})
    if (run.get('equal'), run.get('spec_version')) != (True, 2):
        f.append('build_check.run')
    b = m.get('openmc_run_binary', {})
    if (b.get('sha256'), b.get('libopenmc', {}).get('sha256'),
            b.get('commit_hash_printed')) != (NEW_EXE, NEW_LIB, NEW_COMMIT):
        f.append('openmc_run_binary')
    if m.get('run_host', {}).get('hostname') != 'tnas':
        f.append('run_host')
    return f


def _all_pass(checks):
    return {k: v['status'] for k, v in checks.items()
            if v['status'] not in ('pass', 'skip', 'info') or v['refusal']}


def e6e_failures(m, rec, seed, mesh):
    f = []
    if m.get('refused') is not False or rec.get('refused') is not False:
        f.append('refused')
    k = rec['fixed_source_kernel']
    if k['refused'] or _all_pass(k['checks']) or k['checks']['kernel_containment']['status'] != 'pass':
        f.append('fixed_source_kernel')
    b = rec['fixed_source_binding']
    if b['refused'] or _all_pass(b['checks']):
        f.append('fixed_source_binding')
    for name in ('kernel_validated', 'no_kernel_share'):
        if b['checks'].get(name, {}).get('status') != 'pass':
            f.append(name)
    if b['checks'].get('no_kernel_fallback', {}).get('status') not in ('pass', 'info'):
        f.append('no_kernel_fallback')
    cb = b['checks']['compatibility_build']
    if (cb['status'], cb['values'].get('mode'), cb['values'].get('common_neutrality_reference')) != (
            'pass', 'gate_records', CLEAN_BASE_SHA):
        f.append('compatibility_build')
    links = cb['values'].get('links', {})
    run = 'pilot' if seed == 'pilot' else f'fs_seed{seed}'
    kern = [x for x in links if x.startswith('0:') and x.endswith(f'{run}/export_{mesh}')]
    reps = [x for x in links if not x.startswith('0:')]
    if (len(kern) != 1 or [_rel00(p) for p in links[kern[0]]]
            != ['00runs/tfm_c/2026-10-09/p7c-r1/build_link/manifest.json']):
        f.append('links kernel')
    if (len(reps) != 5 or len(links) != 6 or any(
            [_rel00(p) for p in links[x]] != ['00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json']
            for x in reps)):
        f.append('links replicas')
    gr = rec.get('gate_records', [])
    got = sorted((_rel00(g['subject']['path']), g['subject']['sha256'], g['refused'],
                  len(g['refusals'])) for g in gr)
    if got != sorted([('00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json', G3_SHA, False, 0),
                      ('00runs/tfm_c/2026-10-09/p7c-r1/build_link/manifest.json', LINK_SHA,
                       False, 0)]):
        f.append('gate_records')
    return f


def e6f_failures(m, rec):
    f = []
    if m.get('refused') is not True or rec.get('refused') is not True:
        f.append('not refused')
    b = rec['fixed_source_binding']
    if b['refusals'] != ['compatibility_build']:
        f.append('binding refusals')
    cb = b['checks']['compatibility_build']
    if (cb['status'], cb['refusal']) != ('fail', True):
        f.append('compatibility_build')
    if [k for k, v in b['checks'].items() if k != 'compatibility_build' and v['refusal']]:
        f.append('other refusal')
    if rec['fixed_source_kernel']['refused'] or rec['replica_set']['refused']:
        f.append('kernel or replicas refused')
    if [_rel00(g['subject']['path']) for g in rec['gate_records']] != [
            '00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json']:
        f.append('gate_records')
    return f


@real
def test_e6a_build_link_rerun_reproduces_the_record(tmp_path):
    """``build-link`` over the same records and kernels exits 0, prints
    "build link verified: 4 kernels, reference d8c9a539...", and writes the
    record of record but for its date and tool, and for the form of its 8
    paths (build record, neutrality, convention, clean-base statepoint, 4
    kernels): since DM7b (TASK-20261202-05, owner 2026-12-09 "store relative
    paths") the tool stores ``00runs/...`` when its output lies in the cited
    records' tree, the record of record holds them absolute; compared by
    their ``00runs/`` tail."""
    _need(TREE, RECORDS, BUILD_RECORD)
    real_link = read_json(bound(TREE / 'build_link' / 'manifest.json'))
    out = tmp_path / 'link'
    cmd = [sys.executable, str(ROOT / 'tools' / 'tfm_c.py'), 'build-link',
           '--build-record', str(BUILD_RECORD), '--neutrality', str(RECORDS / 'neutrality'),
           '--convention', str(RECORDS / 'convention'), '--birth-inheritance', 'on',
           '--kernels', *[str(_export('new', s, m)) for s, m in PRODUCTION],
           '--out-dir', str(out)]
    env = dict(_git_env(), PYTHONPATH=str(ROOT / 'src'))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert f'build link verified: 4 kernels, reference {CLEAN_BASE_SHA}' in p.stdout
    mine = read_json(out / 'manifest.json')
    drop = ('generated', 'tool')

    def paths_out(link):
        """(the record without its 8 path fields, those fields)."""
        r = copy.deepcopy({k: v for k, v in link.items() if k not in drop})
        ps = {'build_record': r['build_record'].pop('path'),
              'neutrality': r['neutrality'].pop('path'),
              'convention': r['convention'].pop('path'),
              'statepoint': r['reference_clean_base'].pop('statepoint')}
        ps.update({f'kernel:{k}': v for k, v in r.pop('kernels').items()})
        return r, ps

    rest_mine, p_mine = paths_out(mine)
    rest_real, p_real = paths_out(real_link)
    assert rest_mine == rest_real
    assert set(mine) == set(real_link)
    assert set(p_mine) == set(p_real) and len(p_real) == 8
    # the record of record: absolute; the rerun: relative inside the cited tree, else absolute
    root = (REAL / '00runs').resolve().parent
    inside = '00runs' not in root.parts and out.resolve().is_relative_to(root)
    for k, v in p_real.items():
        assert Path(v).is_absolute(), (k, v)
        assert _rel00(p_mine[k]) == _rel00(v), (k, p_mine[k], v)
        if inside:
            assert not Path(p_mine[k]).is_absolute() and p_mine[k].startswith('00runs/'), k
            assert (root / p_mine[k]).resolve() == (REAL / _rel00(v)).resolve(), k
        elif '00runs' not in root.parts:
            assert p_mine[k] == str((REAL / _rel00(v)).resolve()), k
    g = validate_load(out / 'manifest.json')
    assert not g.record.refused and g.record.warnings == []
    assert set(g.pinned_artifacts) == set(_kernel_manifest_shas())


def validate_load(path):
    from msrnoise.tfm import validate
    return validate.load_gate_record(path, sha_file(path))


@real
def test_e6a_load_gate_record_accepts_the_record():
    _need(TREE)
    from msrnoise.tfm import validate
    p = bound(TREE / 'build_link' / 'manifest.json')
    assert sha_file(p) == LINK_SHA
    g = validate.load_gate_record(p, LINK_SHA)
    assert g.kind == 'tfm_c build link' and g.phase == 'TFM-C P7b'
    assert not g.record.refused and g.record.warnings == []
    assert g.neutrality_reference == CLEAN_BASE_SHA
    assert [tuple(b) for b in g.builds] == [(NEW_LIB, NEW_COMMIT)]
    assert set(g.pinned_artifacts) == set(_kernel_manifest_shas())


@real
def test_e6b_build_link_fields():
    _need(TREE)
    link = read_json(bound(TREE / 'build_link' / 'manifest.json'))
    assert e6b_failures(link, _kernel_manifest_shas(), _pilot_manifest_shas()) == []
    # the records it cites, by their path, hash as cited
    assert sha_file(_at_real(link['build_record']['path'])) == BUILD_RECORD_SHA
    assert sha_file(_at_real(link['neutrality']['path'])) == D3_SHA
    assert sha_file(_at_real(link['convention']['path'])) == D4_SHA


@real
def test_e6c_cited_records_read_directly():
    _need(RECORDS)
    d3p, d4p = RECORDS / 'neutrality' / 'manifest.json', RECORDS / 'convention' / 'manifest.json'
    assert sha_file(d3p) == D3_SHA and sha_file(d4p) == D4_SHA
    d3, d4 = read_json(d3p), read_json(d4p)
    assert e6c_failures(d3, d4) == []
    assert d3['reference_clean_base']['statepoint_sha256'] == CLEAN_BASE_SHA
    assert sha_file(RECORDS / 'classification_r2' / 'classification.json') == N2_SHA
    assert sha_file(RECORDS / 'x0' / 'x0.json') == X0_SHA


@real
@pytest.mark.parametrize('seed,mesh', PRODUCTION)
def test_e6d_kernel_manifests(seed, mesh):
    m = manifest('new', seed, mesh)
    assert e6d_failures(m) == []
    assert m['histories'] == HISTORIES[f'fs_seed{seed}']
    assert m['statepoint_metadata']['seed'] == int(seed) and m['mesh_key'] == mesh
    assert m['kernel_export']['sha256'] == sha_file(_export('new', seed, mesh) / NPZ)
    assert m['run_info']['sha256'] == sha_file(_run_dir('new', f'fs_seed{seed}') / 'run_info.json')


@real
@pytest.mark.parametrize('seed,mesh', PRODUCTION)
def test_e6e_p1_binding_records(seed, mesh):
    m, rec = _p1(_p1_name(seed, mesh))
    assert e6e_failures(m, rec, seed, mesh) == []
    # the check was run on the reprov exports with this kernel and both pins
    argv = rec['argv']
    assert [_rel00(a) for a in argv[1:6]] == [
        f'00runs/tfm_b_p3/2026-10-02/reprov/eig_seed{s}/export' for s in range(1, 6)]
    assert '--replica-set' in argv
    assert _rel00(argv[argv.index('--fixed-source') + 1]) == _rel00(_export('new', seed, mesh))
    pins = [argv[i + 1] for i, a in enumerate(argv) if a == '--gate-record']
    assert sorted(x.split('=')[1] for x in pins) == sorted([G3_SHA, LINK_SHA])
    sub = rec['fixed_source_kernel']['subject']
    assert sub['manifest_sha256'] == sha_file(_export('new', seed, mesh) / 'manifest.json')
    assert sub['seed'] == int(seed)


@real
def test_e6f_negative_control_refused_on_compatibility_build():
    m, rec = _p1('control_without_link')
    assert e6f_failures(m, rec) == []
    argv = rec['argv']
    assert _rel00(argv[argv.index('--fixed-source') + 1]) == _rel00(_export('new', '701', 'R1'))
    assert [_rel00(argv[i + 1]) for i, a in enumerate(argv) if a == '--gate-record'] == [
        f'00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json={G3_SHA}']
    assert rec['fixed_source_binding']['checks']['compatibility_build']['values']['unlinked'] == [
        '0:tfm_c_ce_fixed_source_v2:seed701:fs_seed701/export_R1']


def _p1_cli(tmp_path, kernel, pins):
    exports = [str(REPROV / f'eig_seed{s}' / 'export') for s in range(1, 6)]
    cmd = [sys.executable, '-m', 'msrnoise.tfm', *exports, '--replica-set',
           '--fixed-source', str(kernel)]
    for path, sha in pins:
        cmd += ['--gate-record', f'{path}={sha}']
    out = tmp_path / 'p1'
    cmd += ['--output-dir', str(out)]
    env = dict(_git_env(), PYTHONPATH=str(ROOT / 'src'))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env, cwd=REAL)
    return p, read_json(out / 'manifest.json'), read_json(out / 'check_record.json')


def _statuses(rec):
    """Check statuses per part; a gate-record check is named by its path as
    given on the command line, compared from 00runs/ on."""
    def name(k):
        return 'gate_record:' + _rel00(k.split(':', 1)[1]) if k.startswith('gate_record:') else k
    return {part: {name(k): v['status'] for k, v in rec[part]['checks'].items()}
            for part in ('replica_set', 'fixed_source_binding', 'fixed_source_kernel')}


@real
@full
@pytest.mark.parametrize('seed,mesh', PRODUCTION)
def test_full_e6e_p1_binding_rerun(tmp_path, seed, mesh):
    _need(REPROV, GATES_V2, TREE)
    p, m, rec = _p1_cli(tmp_path, _export('new', seed, mesh),
                        [(GATES_V2, G3_SHA), (TREE / 'build_link' / 'manifest.json', LINK_SHA)])
    assert p.returncode == 0, p.stdout + p.stderr
    assert m['refused'] is False
    _, real_rec = _p1(_p1_name(seed, mesh))
    assert _statuses(rec) == _statuses(real_rec)
    cb = rec['fixed_source_binding']['checks']['compatibility_build']['values']
    assert cb['mode'] == 'gate_records' and cb['common_neutrality_reference'] == CLEAN_BASE_SHA
    assert rec['fixed_source_binding']['checks']['no_kernel_share']['values']['max'] == (
        real_rec['fixed_source_binding']['checks']['no_kernel_share']['values']['max'])


@real
@full
def test_full_e6f_negative_control_rerun(tmp_path):
    _need(REPROV, GATES_V2, TREE)
    p, m, rec = _p1_cli(tmp_path, _export('new', '701', 'R1'), [(GATES_V2, G3_SHA)])
    assert p.returncode == 2
    assert m['refused'] is True
    assert rec['fixed_source_binding']['refusals'] == ['compatibility_build']
    _, real_rec = _p1('control_without_link')
    assert _statuses(rec) == _statuses(real_rec)


# ------------------------------------------------------------------------ E10

def changes():
    _need(TREE)
    c = read_json(bound(TREE / 'changes_vs_p7_r1.json'))
    assert (c['kind'], c['task'], c['phase']) == (
        'tfm_c P7c1 changes vs p7-r1', 'TASK-20261002-02', 'P7c1')
    return c


@real
def test_e10_builds_and_conventions():
    c = changes()
    old, new = c['builds']['old'], c['builds']['new']
    assert (old['executable_sha256'], old['libopenmc_sha256'], old['commit_hash_printed']) == (
        P3_EXE, P3_LIB, P3_COMMIT)
    assert (new['executable_sha256'], new['libopenmc_sha256'], new['commit_hash_printed']) == (
        NEW_EXE, NEW_LIB, NEW_COMMIT)
    assert new['build_record']['sha256'] == BUILD_RECORD_SHA
    # the old build is p7-r1's, as its own run records say
    for run in ('pilot', 'fs_seed701', 'fs_seed702'):
        ob = read_json(bound(_run_dir('old', run) / 'run_info.json'))['openmc_binary']
        assert (ob['sha256'], ob['libopenmc']['sha256'], ob['commit_hash_printed']) == (
            P3_EXE, P3_LIB, P3_COMMIT)
    conv = c['conventions']
    assert {'old', 'new', 'statepoint_opt_in_attribute'} <= set(conv)
    for mesh in ('A', 'R1'):
        assert conv['statepoint_opt_in_attribute'][mesh] == {'dtype': 'int8', 'on': True,
                                                              'value': 1}
    for s, mesh in E12_EXPORTS:
        assert manifest('new', s, mesh)['statepoint_opt_in_attribute']['value'] == 1
    assert 'secondary_birth_inheritance' in conv['new'] and 'restart' in conv['old']


def _git_archive_hashes(rev):
    p = subprocess.run(['git', '-C', str(ROOT), 'archive', rev, 'tools', 'src'],
                       capture_output=True, timeout=120, env=_git_env())
    if p.returncode != 0:
        pytest.skip(f'git archive {rev} unavailable here ({p.stderr[:200]!r})')
    out = {}
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as t:
        for mem in t.getmembers():
            if mem.isfile():
                out[mem.name] = hashlib.sha256(t.extractfile(mem).read()).hexdigest()
    return out


@real
def test_e10_tool_code_and_the_snapshot():
    """The tool code of record: p7-r1's (96d792f1..., c6908556..., its
    code-a list) and the snapshot's H-1 values; the snapshot list (58
    files, its sha256 as recorded) is exactly ``git archive b08d278 tools
    src``."""
    c = changes()['tool_code_sha256']
    assert {k: c['old'][k] for k in OLD_CODE} == OLD_CODE
    code_a = {n[2:]: s for s, n in (line.split(maxsplit=1) for line in bound(
        P7R1 / 'evidence' / 'code-a.sha256').read_text().splitlines())}
    assert {k: code_a[k] for k in OLD_CODE} == OLD_CODE
    assert {k: c['new'][k] for k in NEW_CODE} == NEW_CODE
    snap = c['new_snapshot']
    assert snap['base'].startswith(SNAPSHOT_BASE) and snap['n_files'] == SNAPSHOT_N_FILES
    lst_path = bound(TREE / 'evidence' / 'code.sha256')
    assert sha_file(lst_path) == snap['list_sha256']
    lst = {n[2:]: s for s, n in (line.split(maxsplit=1)
                                 for line in lst_path.read_text().splitlines())}
    assert len(lst) == SNAPSHOT_N_FILES
    assert {k: lst[k] for k in NEW_CODE} == NEW_CODE
    assert _git_archive_hashes(SNAPSHOT_BASE) == lst
    # every manifest of the tree was written by that tool
    for s, mesh in E12_EXPORTS:
        assert manifest('new', s, mesh)['tool']['sha256_at_import'] == NEW_CODE['tools/tfm_c.py']


def _e4_key(seed, mesh):
    return 'pilot_R1_vs_p7r1_pilot' if seed == 'pilot' else f'{seed}_{mesh}'


@real
@pytest.mark.parametrize('seed,mesh', E4_PAIRS)
def test_e10_e4_values_against_the_ones_derived_here(seed, mesh):
    """The ``e4`` block of E10, kernel by kernel: the npz and manifest
    sha256, the E1-E3 values as their manifests and P1 records give them,
    every gated E4 row with the owner's class and outcome (values equal to
    the ones derived here where they are not roundoff), the accounting
    rows, the recorded std, BORN and CLK values, and E5 (recorded only)."""
    e = changes()['e4'][_e4_key(seed, mesh)]
    nm, om = manifest('new', seed, mesh), manifest('old', seed, mesh)
    new, old = red('new', seed, mesh), red('old', seed, mesh)
    rows = e4_rows(new, old, r1_production=_r1_production(seed, mesh))
    sec = e4_secondaries(nm, om)
    g = e['E4_gated']
    for k, r in {**rows, **sec}.items():
        if k.startswith('accounting'):
            continue
        rk = 'secondary_neutrons_per_source_neutron' if k == 'secondaries' else k
        assert g[rk]['pass'] is True and r['pass'] is True, k
        assert g[rk]['class'] == r['class'], k
        if r['class'] == 'M' and r['max_rel'] > 1e-12:
            assert g[rk]['max_rel_change'] == pytest.approx(r['max_rel'], rel=1e-6), k
    if _r1_production(seed, mesh):
        acc = g['accounting_out_of_mesh_born']
        mine = rows['accounting A']
        assert acc['pass'] is True
        assert acc['rise_equals_old_deficit']['rise'] == pytest.approx(mine['rise'], rel=1e-5)
        assert acc['rise_equals_old_deficit']['deficit_old'] == pytest.approx(
            mine['deficit_old'], rel=1e-5)
        assert acc['rise_equals_old_deficit']['abs_rise_minus_deficit_old'] <= LIM_E
        assert abs(acc['new_deficit']['deficit_new']) <= LIM_E
    else:
        assert 'accounting_out_of_mesh_born' not in g
    if seed != 'pilot':                     # the pilot rule gates; the std are recorded for production
        assert set(e['E4_recorded_std']) == STD_KEYS
        assert all(v['class'] == 'R' for v in e['E4_recorded_std'].values())
    assert e['E4_recorded_BORN']['value'] == pytest.approx(born_share(new, old), rel=1e-9)
    clk = e['E4_recorded_CLK']['global']
    for n in (1, 2):
        mine = new['glob'][n] / old['glob'][n] - 1.0
        assert clk[f'global_moments_mean[{n}]'] == pytest.approx(mine, rel=1e-6)
    if seed == 'pilot':
        for m in ('A', 'R1'):
            e12 = e['E1_E2'][m]['E1']
            mm = manifest('new', 'pilot', m)['containment']
            assert e12['per_element_edges_A.sum_A_vs_M0_max_rel'] == mm['per_element_edges_A'][
                'sum_A_vs_M0_max_rel'] and e12['pass'] is True
        return
    assert (e['npz_sha256'], e['manifest_sha256']) == (
        sha_file(_export('new', seed, mesh) / NPZ),
        sha_file(_export('new', seed, mesh) / 'manifest.json'))
    c = nm['containment']
    assert e['E1']['per_element_edges_A.sum_A_vs_M0_max_rel'] == c['per_element_edges_A'][
        'sum_A_vs_M0_max_rel'] and e['E1']['pass'] is True
    assert e['E2']['values']['per_element_edges_A.worst_violation_rel'] == c[
        'per_element_edges_A']['worst_violation_rel'] and e['E2']['pass'] is True
    assert e['E2']['p1_kernel_containment_status'] == 'pass'
    assert e['E3']['no_kernel_share_preview.max'] == nm['no_kernel_share_preview']['max']
    assert e['E3']['p7_r1'] == om['no_kernel_share_preview']['max'] and e['E3']['pass'] is True
    z_new, z_old = nm['eigenvalue_consistency']['z'], om['eigenvalue_consistency']['z']
    assert e['E5']['new'] == z_new and e['E5']['old'] == z_old and e['E5']['gated'] is False
    assert e['E5']['within_0.05_of_p7_r1'] == {k: abs(z_new[k] - z_old[k]) <= 0.05 for k in z_new}


@real
def test_e10_p1_old_vs_new():
    """p7-r1: A passed, R1 refused on kernel_containment (0.176 / 0.578);
    P7c1: every binding check passes (the records of both trees)."""
    p = changes()['p1_old_vs_new']
    for seed, mesh in PRODUCTION:
        k = f'{seed}_{mesh}'
        orec = read_json(bound(P7R1 / 'p1_checks' / f'seed{seed}_{mesh}' / 'check_record.json'))
        o = p['old'][k]
        assert o['refused'] is orec['refused'] is (mesh == 'R1')
        assert o['binding_refusals'] == orec['fixed_source_binding']['refusals'] == (
            ['kernel_containment'] if mesh == 'R1' else [])
        assert o['worst_violation_rel'] == manifest('old', seed, mesh)['containment'][
            'per_element_edges_A']['worst_violation_rel']
        n = p['new'][k]
        _, nrec = _p1(_p1_name(seed, mesh))
        assert n['refused'] is nrec['refused'] is False
        assert n['compatibility_build_mode'] == 'gate_records'
        assert n['fixed_source_binding_statuses'] == {
            c: v['status'] for c, v in nrec['fixed_source_binding']['checks'].items()}
        assert n['fixed_source_kernel_statuses'] == {
            c: v['status'] for c, v in nrec['fixed_source_kernel']['checks'].items()}
    assert p['old']['701_R1']['worst_violation_rel'] == pytest.approx(0.176, abs=5e-4)
    assert p['old']['702_R1']['worst_violation_rel'] == pytest.approx(0.578, abs=5e-4)


@real
def test_e10_p7r1_history_and_the_gate_records():
    """The p7-r1 history (53/53 at the start, at the stop and at the end,
    the list 278f6788...); the evidence gate records pass with no failed
    item, E4 and E6 at their revisions; the post-results reclassification
    is recorded with the owner's decision."""
    c = changes()
    h = c['p7_r1_history']
    assert h['list_sha256'] == h['list_sha256_expected'] == P7R1_LIST_SHA
    assert h['n_entries'] == P7R1_N_FILES and h['unchanged'] is True
    for when in ('start', 'at_stop', 'end'):
        assert (h[when]['n_ok'], h[when]['n_lines'], h[when]['not_ok'], h[when]['returncode']) == (
            P7R1_N_FILES, P7R1_N_FILES, [], 0)
    assert read_json(bound(TREE / 'evidence' / 'p7r1_history.json')) == h
    assert c['gate_verdicts'] == {'pilot': True, 'E1-E5 production': True, 'E6': True,
                                  'E6_items': {x: True for x in 'abcdef'}}
    for name in ('gates_production_r2', 'gates_e4_r2', 'gates_e6_r2'):
        g = read_json(bound(TREE / 'evidence' / f'{name}.json'))
        assert g['pass'] is True and g['failed'] == [], name
    e4 = read_json(bound(TREE / 'evidence' / 'gates_e4_r2.json'))['kernels']
    assert set(e4) == {f'{s}_{m}' for s, m in PRODUCTION}
    for k, v in e4.items():
        assert v['pass'] is True and v['npz_keys_not_covered'] == []
        for row in RECLASSIFIED:
            assert v['gated'][row]['class'] == ('M' if k.endswith('R1') else 'E')
    e6 = read_json(bound(TREE / 'evidence' / 'gates_e6_r2.json'))
    assert all(e6[x]['pass'] is True for x in 'abcdef')
    assert e6['a']['printed'] == [f'build link verified: 4 kernels, reference {CLEAN_BASE_SHA}']
    assert (e6['f']['exit_code'], e6['f']['binding_refusals']) == (2, ['compatibility_build'])
    r = c['post_results_reclassification']
    assert 'Reclassify R1 rows as monotone' in r['decision'] and r['class_from'].startswith('E')


# ===================================================== data mutants (real data)
# Each mutant is applied in memory to a loaded real record; the test asserts
# the gate it targets fails (or, for a control, still passes).

@real
@pytest.mark.parametrize('seed,mesh', [('701', 'A'), ('702', 'A'), ('pilot', 'R1'),
                                       ('701', 'R1'), ('702', 'R1')])
def test_dm1_one_meshborn_element(seed, mesh):
    """DM1: one element of A_mean.sum(axis=1) x (1 + 1e-11), the largest.
    Killed where the row is class E (mesh A, the pilot); on R1 production
    the owner's class M plus accounting admits it (the rise it adds, 1e-11
    of an element of 3.6e-4, is 4e-15 of M0): survives by the
    reclassification; there a decrease, or a rise beyond the deficit, is
    killed (own mutants DM1b, DM1c)."""
    new, old = red('new', seed, mesh), red('old', seed, mesh)
    r1p = _r1_production(seed, mesh)
    a_b = new['A_b'].copy()
    i = np.unravel_index(np.argmax(old['A_b']), a_b.shape)
    a_b[i] *= 1 + 1e-11
    m = _with(new, A_b=a_b, A_tot=new['A_tot'] + float(new['A_b'][i]) * 1e-11)
    got = failed_rows(e4_rows(m, old, r1_production=r1p))
    assert got == ([] if r1p else ['A_mean.sum(axis=1)'])
    if r1p:
        # DM1b: the same element 1e-11 below p7-r1's: class M fails
        a_b = new['A_b'].copy()
        a_b[i] = old['A_b'][i] * (1 - 1e-11)
        assert failed_rows(e4_rows(_with(new, A_b=a_b), old, r1_production=True)) == [
            'A_mean.sum(axis=1)']
        # DM1c: a rise beyond p7-r1's deficit (+1e-10 of G0 in that element): accounting fails
        extra = 1e-10 * new['glob'][0]
        a_b = new['A_b'].copy()
        a_b[i] += extra
        assert failed_rows(e4_rows(_with(new, A_b=a_b, A_tot=new['A_tot'] + extra), old,
                                   r1_production=True)) == ['accounting A']


@real
@pytest.mark.parametrize('seed,mesh', [('701', 'A'), ('702', 'R1')])
def test_dm2_global_m1(seed, mesh):
    """DM2 as written (global M1 x (1 - 1e-11)) SURVIVES, equivalent under
    class M: the real clock rise of the global M1 over p7-r1 is +7.3e-9 /
    +7.4e-9 relative, so the mutated M1 is still above the old one and the
    preregistered rule passes it. DM2a (M1 1e-11 below p7-r1's) and DM2b
    (M2 likewise) are killed."""
    new, old = red('new', seed, mesh), red('old', seed, mesh)
    r1p = _r1_production(seed, mesh)
    g = new['glob'].copy()
    g[1] *= 1 - 1e-11
    assert failed_rows(e4_rows(_with(new, glob=g), old, r1_production=r1p)) == []
    assert (new['glob'][1] - old['glob'][1]) / old['glob'][1] > 7e-9
    for n in (1, 2):
        g = new['glob'].copy()
        g[n] = old['glob'][n] * (1 - 1e-11)
        assert failed_rows(e4_rows(_with(new, glob=g), old, r1_production=r1p)) == [
            f'global_moments_mean[{n}]']


@real
@pytest.mark.parametrize('seed,mesh', [('701', 'A'), ('701', 'R1')])
def test_dm3_born_bins_swapped_control(seed, mesh):
    """DM3 (control): two born bins of A_mean swapped in the most
    productive dest: E4 passes, because it sums over MeshBorn, although the
    born-resolved array moved by far more than 1e-12."""
    new, old = red('new', seed, mesh), red('old', seed, mesh)
    d, slab = new['d_star'], new['slab'].copy()
    prod = slab.sum(axis=1)
    b1, b2 = int(np.argmax(prod)), int(np.argmin(prod))
    slab[[b1, b2]] = slab[[b2, b1]]
    a_b = new['A_b'].copy()
    a_b[d] = slab.sum(axis=0)
    a_j = new['A_j'].copy()
    a_j[d] = slab.sum(axis=1)
    m = _with(new, A_b=a_b, A_j=a_j)
    assert failed_rows(e4_rows(m, old, r1_production=_r1_production(seed, mesh))) == []
    assert class_e(m['A_j'], new['A_j'])['value'] > 1e-6


@real
@pytest.mark.parametrize('seed,mesh', [('701', 'A'), ('702', 'R1'), ('pilot', 'R1')])
def test_dm4_one_hist_bin(seed, mesh):
    """DM4: the largest hist_B bin x (1 + 1e-11): class E fails. (Class E
    judges against max|old|: the same change in a bin below about 0.1 of
    the maximum is under 1e-12 by design.)"""
    new, old = red('new', seed, mesh), red('old', seed, mesh)
    h = new['hist'].copy()
    h[np.argmax(h)] *= 1 + 1e-11
    assert failed_rows(e4_rows(_with(new, hist=h), old,
                               r1_production=_r1_production(seed, mesh))) == ['hist_B_mean']


@real
@pytest.mark.parametrize('seed,mesh', [('701', 'R1'), ('702', 'A'), ('pilot', 'A')])
def test_dm5_one_element_m1_below_its_lower_bound(seed, mesh):
    """DM5: one element's M1 set to (1 - 1e-9) x its lower bound
    sum_j A t_lo: E2 fails (and only through that element). Own DM5b: one
    element's M2 at (1 + 1e-9) x its upper bound fails too."""
    new = red('new', seed, mesh)
    d, b = np.unravel_index(np.argmax(new['L1']), new['L1'].shape)
    M = new['M'].copy()
    M[1, d, b] = (1 - 1e-9) * new['L1'][d, b]
    v = e2_values(_with(new, M=M))
    assert not v['pass'] and v['elem_M1_below'] == pytest.approx(1e-9, rel=1e-3)
    M = new['M'].copy()
    M[2, d, b] = (1 + 1e-9) * new['U2'][d, b]
    assert not e2_values(_with(new, M=M))['pass']


@real
@pytest.mark.parametrize('seed,mesh', [('702', 'R1'), ('701', 'A'), ('pilot', 'R1')])
def test_dm6_one_element_m0_off(seed, mesh):
    """DM6: one element's M0 off by 1e-11 relative (a small element, not the
    largest: the rule is elementwise): E1 fails."""
    new = red('new', seed, mesh)
    M0 = new['M'][0]
    nz = np.flatnonzero(M0 > 0)
    k = nz[np.argsort(M0.ravel()[nz])[nz.size // 10]]           # the 10th percentile
    M = new['M'].copy()
    M[0].flat[k] *= 1 + 1e-11
    v = e1_values(_with(new, M=M))
    assert not v['pass'] and v['per_element'] == pytest.approx(1e-11, rel=1e-2)


@real
@pytest.mark.parametrize('variant', ['flag_false', 'attribute_0', 'version_1', 'other_host'])
def test_dm7_kernel_manifest(variant):
    """DM7: a kernel manifest with secondary_birth_inheritance false, or the
    statepoint attribute 0: E6 (d) fails. Own: a relabelled version 1
    (REV-095664d-01) and another host fail too."""
    m = copy.deepcopy(manifest('new', '701', 'R1'))
    if variant == 'flag_false':
        m['secondary_birth_inheritance'] = False
    elif variant == 'attribute_0':
        m['statepoint_opt_in_attribute']['value'] = 0
    elif variant == 'version_1':
        m['artifact_schema_version'] = 1
    else:
        m['run_host']['hostname'] = 'owl'
    assert e6d_failures(m) != []


@real
@pytest.mark.parametrize('variant', ['add_pilot', 'drop_one', 'other_d4'])
def test_dm8_build_link_kernels(variant):
    """DM8: a build link that adds the pilot kernel or drops a production
    kernel: E6 (b) fails. Own: a link citing another D4 record."""
    link = copy.deepcopy(read_json(bound(TREE / 'build_link' / 'manifest.json')))
    pilots = _pilot_manifest_shas()
    if variant == 'add_pilot':
        link['kernels'][sorted(pilots)[0]] = str(_export('new', 'pilot', 'R1'))
    elif variant == 'drop_one':
        link['kernels'].pop(sorted(link['kernels'])[0])
    else:
        link['convention']['sha256'] = '0' * 64
    assert e6b_failures(link, _kernel_manifest_shas(), pilots) != []


@real
@pytest.mark.parametrize('field', ['n2_pass', 'failed', 'x0_reading', 'verdict', 'd3_pass'])
def test_dm9_cited_records(field):
    """DM9: a D4 copy with n2_classification.pass false: E6 (c) fails. Own:
    a non-empty failed list, another X0 reading, the verdict "rerun", a D3
    that did not pass."""
    _need(RECORDS)
    d3 = read_json(RECORDS / 'neutrality' / 'manifest.json')
    d4 = read_json(RECORDS / 'convention' / 'manifest.json')
    if field == 'n2_pass':
        d4['n2_classification']['pass'] = False
    elif field == 'failed':
        d4['failed'] = ['N3']
    elif field == 'x0_reading':
        d4['x0']['reading'] = 'E'
    elif field == 'verdict':
        d4['verdict'] = 'rerun'
    else:
        d3['pass'] = False
    assert e6c_failures(d3, d4) != []


@real
def test_dm10_std_scaled_control():
    """DM10 (control): every *_std x (1 + 1e-9) leaves every E4 row of the
    A kernels bitwise the same (std recorded only), while a class-E
    comparison of the std themselves would fail."""
    for seed in ('701', '702'):
        with np.load(bound(_export('new', seed, 'A') / NPZ)) as z:
            arrs = {k: z[k] for k in z.files}
        old = red('old', seed, 'A')
        base = e4_rows(reduce_kernel(arrs), old, r1_production=False)
        mut = {k: (v * (1 + 1e-9) if k in STD_KEYS else v) for k, v in arrs.items()}
        assert e4_rows(reduce_kernel(mut), old, r1_production=False) == base
        assert failed_rows(base) == []
        assert not class_e(mut['M_std'], arrs['M_std'])['pass']


@real
@pytest.mark.parametrize('variant', ['M0_global_up', 'tbm1_down', 'edges_ulp', 'mesh_ll',
                                     'n4n', 'secondaries'])
def test_own_e4_mutants(variant):
    """Own E4 mutants on 702 R1 (the reclassified kernel): the global M0
    x (1 + 1e-11) (E, not M); one per-time-bin M1 1e-11 below p7-r1's; an
    edge one ulp off; a mesh corner moved; a (n,4n) rate 1e-300; the
    secondaries x (1 + 1e-11)."""
    new, old = red('new', '702', 'R1'), red('old', '702', 'R1')
    nm, om = manifest('new', '702', 'R1'), manifest('old', '702', 'R1')
    if variant in ('n4n', 'secondaries'):
        nm = copy.deepcopy(nm)
        if variant == 'n4n':
            nm['secondaries']['reaction_rates_per_source_neutron']['(n,4n)'] = 1e-300
            want = ['(n,4n)']
        else:
            nm['secondaries']['secondary_neutrons_per_source_neutron'] *= 1 + 1e-11
            want = ['secondaries']
        assert failed_rows(e4_secondaries(nm, om)) == want
        return
    if variant == 'M0_global_up':
        g = new['glob'].copy()
        g[0] *= 1 + 1e-11
        m, want = _with(new, glob=g), ['global_moments_mean[0]']
    elif variant == 'tbm1_down':
        t = new['tbm'].copy()
        j = int(np.argmax(old['tbm'][1]))
        t[1, j] = old['tbm'][1, j] * (1 - 1e-11)
        m, want = _with(new, tbm=t), ['time_bin_moments_B_mean[1]']
    elif variant == 'edges_ulp':
        e = new['edges_A_s'].copy()
        e[5] = np.nextafter(e[5], 1.0)
        m, want = _with(new, edges_A_s=e), ['edges_A_s']
    else:
        ll = new['mesh_lower_left'].copy()
        ll[2] -= 1.0
        m, want = _with(new, mesh_lower_left=ll), ['mesh_lower_left']
    rows = e4_rows(m, old, r1_production=True)
    assert [k for k in failed_rows(rows) if not k.startswith('accounting')] == want


@real
def test_own_e3_mutant_kernel_hole():
    """Own E3 mutant: the 701 R1 kernel with no M0 in the replica-3
    elements that carry the most production, until their share exceeds
    1e-3: E3 fails."""
    k0 = red('new', '701', 'R1')['M'][0].copy()
    rep = replica_m0('R1')[3]
    share0, _ = no_kernel_share(rep, k0)
    order = np.argsort(rep.ravel())[::-1]
    cum = np.cumsum(rep.ravel()[order]) / rep.sum()
    n = int(np.searchsorted(cum, 1e-3 - share0)) + 1
    k0.flat[order[:n]] = 0.0
    assert no_kernel_share(rep, k0)[0] > LIM_SHARE


@real
@pytest.mark.parametrize('variant', ['mode_equal', 'no_link', 'containment_fail', 'share_fail'])
def test_own_e6e_mutants(variant):
    """Own E6 (e) mutants on the 702 R1 P1 record: compatibility by equal
    builds, a kernel without the build link, a failed kernel_containment or
    no_kernel_share."""
    m, rec = _p1('702_R1')
    rec = copy.deepcopy(rec)
    b = rec['fixed_source_binding']['checks']
    if variant == 'mode_equal':
        b['compatibility_build']['values']['mode'] = 'equal'
    elif variant == 'no_link':
        k = [x for x in b['compatibility_build']['values']['links'] if x.startswith('0:')][0]
        b['compatibility_build']['values']['links'][k] = []
    elif variant == 'containment_fail':
        rec['fixed_source_kernel']['checks']['kernel_containment']['status'] = 'fail'
    else:
        b['no_kernel_share']['status'] = 'fail'
    assert e6e_failures(m, rec, '702', 'R1') != []


@real
@pytest.mark.parametrize('variant', ['not_refused', 'other_refusal', 'with_link'])
def test_own_e6f_mutants(variant):
    """Own E6 (f) mutants: a control that was not refused, one refused on
    another check as well, one that carried the build link."""
    m, rec = _p1('control_without_link')
    m, rec = copy.deepcopy(m), copy.deepcopy(rec)
    if variant == 'not_refused':
        m['refused'] = rec['refused'] = False
    elif variant == 'other_refusal':
        rec['fixed_source_binding']['refusals'].append('no_kernel_share')
        rec['fixed_source_binding']['checks']['no_kernel_share']['refusal'] = True
    else:
        rec['gate_records'].append(copy.deepcopy(rec['gate_records'][0]))
        rec['gate_records'][-1]['subject']['path'] = (
            '00runs/tfm_c/2026-10-09/p7c-r1/build_link/manifest.json')
    assert e6f_failures(m, rec) != []
