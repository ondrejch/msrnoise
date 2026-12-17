"""TFM-B P3: born-type-resolved fission matrices (DelayedGroupBornFilter) on the
TRIGA deck -- run generation, statepoint export, the type-resolved analysis with
gate G6, and the point-kinetics transient re-run with the type-resolved
operator. Builds on tools/tfm_b.py (P2), which it imports and never modifies.

Subcommands:
  generate      eigenvalue run directory: the P2 tallies of tfm_b.py on the
                exchange mesh A and the gate mesh R1 (R2 omitted) plus the P3
                born-type tallies below; tfm_b_spec.json (meshes, tally ids,
                filter order, semantics, tally memory)
  run           tfm_b.py run (same run_info.json) + peak child RSS ->
                run_memory.json
  export        statepoint -> tfm_b_matrices.npz/.h5 + manifest.json: every P2
                array (tfm_b.build_arrays) plus the born-type arrays, birth
                fractions, per-birth transfers and column statistics
  analyze       exports (seed replicas) -> analysis.json/.md, gates.json (G6, G2)
  pk-transient  type-blind and type-resolved TFM kinetics vs point kinetics
                (inhour roots on every mesh; time domain on --time-domain-meshes,
                default A only, for compute cost)
  self-test     closed-form checks of the type-resolved numerics (no data)
  summarize     top-level manifest.json of a run tree
  pool-exports  (TASK-20261121-03 P1d) exports of runs of one budget and build -> one pooled
                export (pooled_from)
  ms-analyze    (P1d) mesh-series exports -> ms_analysis.json

P3 tallies (OpenMC filter order, first filter slowest; collision estimator):
  bt_nu, r1_bt_nu     [DelayedGroupBorn(0..6), MeshBorn, Mesh] x [nu-fission,
                      prompt-nu-fission]
  bt_del, r1_bt_del   [DelayedGroupBorn(0..6), MeshBorn, Mesh, DelayedGroup(1..6)]
                      x delayed-nu-fission
  bt_abs              [DelayedGroupBorn(0..6), MeshBorn, Mesh, LifetimeMoment(2)]
                      x absorption (mesh A)
  r1_del_rowmom       [Mesh, DelayedGroup(1..6), LifetimeMoment(2)] x
                      delayed-nu-fission (R1 per-family time-moment rows for the
                      type-resolved Lambda; A has them in the P2 del_mom tally)
Opt-in (TASK-20261121-03 P1a; the defaults write the P3 inputs and spec unchanged):
  generate --tally-set p3bt   adds the born-type MOMENT tallies (ids 51, 52, 61)
    bt_mom, r1_bt_mom  [DelayedGroupBorn(0..6), MeshBorn, Mesh, LifetimeMoment(2)] x
                       [nu-fission, prompt-nu-fission]  (A; R1)
    bt_del_mom         [DelayedGroupBorn(0..6), MeshBorn, Mesh, DelayedGroup(1..6),
                       LifetimeMoment(2)] x delayed-nu-fission  (A)
    exported (born_type, moment, dest, born[, family]) as bt_nu_fission_mom,
    bt_prompt_nu_fission_mom, bt_delayed_nu_fission_mom, r1_bt_nu_fission_mom,
    r1_bt_prompt_nu_fission_mom (_mean, _std); the export records their born-type sums
    against nu_mom, del_mom, r1_mom (bt_moment_sum_check, 1e-12 of each order's abs max)
  generate --source-points    separate source points (source.<b>.h5) at batches
    inactive+10, +20, ..., the last; run records their sha256 (run_memory.json), and the
    export copies them to source_points/ and names the last one the final bank (OpenMC
    then writes no source bank into the statepoint)

Opt-in (TASK-20261121-03 P1d): generate --tally-set ms | ms-r3blind, the mesh series A, A' (key
  Ap, 12x12x6 on A's box), R1, R2, R3 (20^3 on R1's box) on the P2 base tallies (no P3 born-type
  tally): per mesh ms_bt_<k> [DelayedGroupBorn, MeshBorn, Mesh] x [nu-fission,
  prompt-nu-fission], ms_btrow_<k> [DelayedGroupBorn, Mesh, LifetimeMoment(2)] x the same, and
  the type-blind rows ms_row_<k> [Mesh, LifetimeMoment(2)]; ms-r3blind puts [MeshBorn, Mesh] x
  nu-fission on R3 instead of its born-type tallies. Arrays ms_a_, ms_ap_, ms_r1_, ms_r2_, ms_r3_
  (bt_nu_fission (t, d, b), bt_nu_fission_rowmom (t, m, d), nu_fission_rowmom (m, d), prompt
  likewise); the export records ms_moment_sum_check (D-3).

Born type t (axis 'born_type'): 0 = born prompt, t = 1..6 = emitted by a
precursor of delayed family t (bin = ParticleData::delayed_group_born(), set
from the source site in Particle::from_source). (n,xn) secondaries and
weight-window splits restart as born prompt (clone limitation, as MeshBorn).

Type-resolved operator (derivation; matrices (dest, born)):
  * M_i^(j)[d, b] = production of type-i births in d by type-j births in b, per
    total source neutron. Type i = 1..6 is delayed-nu-fission of family i; type
    0 is nu-fission - sum_f delayed-nu-fission_f (OpenMC banks a site as delayed
    with probability nu_d/nu_t, so prompt-born sites follow nu_t - nu_d; the
    prompt-nu-fission score differs from it by ~4e-8 relative, reported).
  * Stationarity: in eigenvalue mode the type-i births of generation g+1 in d
    are the type-i sites banked by generation g in d (prompt-born from prompt
    production, family-i-born from family-i delayed production), renormalized
    to one source neutron, so s^(i)_d = sum_{j,b} M_i^(j)[d, b] / sum(M)
    (sum over i, d of s = 1). The tallies are joint over the birth bin and type:
    M^(j)[:, b] = s^(j)_b G^(j)[:, b], so the per-birth transfer is
    G^(j) = M^(j) diag(1/s^(j)) on the columns with s^(j)_b > 0.
  * K[i<-j] = M_i^(j) diag(1/s^(j)); s is an exact right eigenvector of K with
    eigenvalue sum(M) (= k within statistics); the left (Perron) vector psi^(i)_d
    is the importance of a type-i birth in d.
  * beta_eff,TFM = sum_{i>=1} psi^(i).P^(i) / sum_{i>=0} psi^(i).P^(i), P^(i)_d =
    sum_{j,b} M_i^(j)[d, b] (importance-weighted delayed / total production);
    beta_i the family terms. Lambda_TFM = sum_i psi^(i).R1^(i) / (k sum_i
    psi^(i).R0^(i)) with R_n^(i) the time-moment rows of type-i production (P2
    LifetimeMoment tallies; type-0 row = total - delayed rows).
  * Groupings of the born types: 'family' (7 types), 'pooled' (prompt-born,
    delayed-born pooled over families: the G6 primary per addendum E), 'blind'
    (one type: reproduces the P2 type-blind operator, a consistency check).
  * Columns: 'sampled' (s > 0, tallied production > 0), 'empty' (s > 0 but no
    tallied production: no history of that type born there produced anything),
    'dropped' (tallied production but s = 0: births not from fission production,
    e.g. (n,xn) secondaries; dropped as in P2), 'none'. Empty columns are kept
    at zero, never filled: s^(j)_b comes from the well-sampled production rows,
    so each column M^(j)[:, b]/s^(j)_b is an unbiased estimate even when the
    expected number of type-j histories born in b is << 1 (most delayed-family
    columns on R1); a zero column is a legitimate realization and the sampled
    columns carry the compensating 1/s weight. Filling empty columns with a
    pooled transfer double counts (a test on a 6e4-history run gave +53 % on
    pooled and +120 % on family beta). beta uses the importance of the products
    of the delayed-born histories (sum over columns), which is linear in the
    columns; the coarse mesh A (well-sampled columns) is the cross-check.

Matrices are (dest, born) on OpenMC's flat mesh index (tfm_b.FLAT_INDEX); the
born-type arrays put born_type first (axes recorded in the manifest).
Outputs are append-only; manifests/result JSON are written last. Any failure
exits with code 2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tfm_b as B  # noqa: E402
import tfm_provenance as P  # noqa: E402  (shared provenance / I/O helpers)

PHASE = 'TFM-B P3'
NF = B.DELAYED_FAMILIES
BORN_TYPES = NF + 1                       # 0 = prompt-born, 1..6 = family
DGB_FILTER_ID = 7
DGB_BINS = list(range(BORN_TYPES))
P2_MESHES = ('A', 'R1')                   # P2 tallies kept (R2 not needed in P3)
# name -> (tally id, mesh, filters, scores, estimator in XML, estimator expected)
P3_TALLIES = {
    'bt_nu': (31, 'A', ('DelayedGroupBorn', 'MeshBorn', 'Mesh'),
              ('nu-fission', 'prompt-nu-fission'), 'collision', 'collision'),
    'bt_del': (32, 'A', ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup'),
               ('delayed-nu-fission',), 'collision', 'collision'),
    'bt_abs': (33, 'A', ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'),
               ('absorption',), None, 'collision'),
    'r1_bt_nu': (41, 'R1', ('DelayedGroupBorn', 'MeshBorn', 'Mesh'),
                 ('nu-fission', 'prompt-nu-fission'), 'collision', 'collision'),
    'r1_bt_del': (42, 'R1', ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup'),
                  ('delayed-nu-fission',), 'collision', 'collision'),
    'r1_del_rowmom': (43, 'R1', ('Mesh', 'DelayedGroup', 'LifetimeMoment'),
                      ('delayed-nu-fission',), None, 'collision'),
}
P3_SETS = {'A': ('bt_nu', 'bt_del', 'bt_abs'), 'R1': ('r1_bt_nu', 'r1_bt_del', 'r1_del_rowmom')}
# exported stem per score; axes of the flat filter bins (OpenMC order) -> exported axes
# (t = born type, b = born mesh bin, d = dest mesh bin, f = family, m = moment)
P3_EXPORT_MAP = {
    'bt_nu': ({'nu-fission': 'bt_nu_fission', 'prompt-nu-fission': 'bt_prompt_nu_fission'},
              ('t', 'b', 'd'), ('t', 'd', 'b')),
    'bt_del': ({'delayed-nu-fission': 'bt_delayed_nu_fission'},
               ('t', 'b', 'd', 'f'), ('t', 'd', 'b', 'f')),
    'bt_abs': ({'absorption': 'bt_absorption_mom'}, ('t', 'b', 'd', 'm'), ('t', 'm', 'd', 'b')),
    'r1_bt_nu': ({'nu-fission': 'r1_bt_nu_fission',
                  'prompt-nu-fission': 'r1_bt_prompt_nu_fission'},
                 ('t', 'b', 'd'), ('t', 'd', 'b')),
    'r1_bt_del': ({'delayed-nu-fission': 'r1_bt_delayed_nu_fission'},
                  ('t', 'b', 'd', 'f'), ('t', 'd', 'b', 'f')),
    'r1_del_rowmom': ({'delayed-nu-fission': 'r1_delayed_nu_fission_rowmom'},
                      ('d', 'f', 'm'), ('m', 'd', 'f')),
}
AXIS_NAMES = {'t': 'born_type', 'b': 'born', 'd': 'dest', 'f': 'family', 'm': 'moment'}
STATUS_CODES = {0: 'none (no births, no tallied production)',
                1: 'sampled (births s > 0 and tallied production > 0)',
                2: 'empty (births s > 0 but no tallied production)',
                3: 'dropped (tallied production but s = 0: births not from fission '
                   'production, e.g. (n,xn) secondaries)'}
GROUPINGS = {'family': [[t] for t in range(BORN_TYPES)],
             'pooled': [[0], list(range(1, BORN_TYPES))],
             'blind': [list(range(BORN_TYPES))]}
P3_SEMANTICS = {
    'DelayedGroupBorn': 'bin t = birth delayed group of the scoring particle: 0 = born prompt '
                        '(also (n,xn) secondaries and weight-window splits), t = 1..6 = emitted '
                        'by a precursor of family t; constant along a history',
    'bt_absorption_mom': 'absorption rate in dest d (collision estimator) by neutrons born in '
                         'b with born type t, weighted by tau^m (tau = time since birth); per '
                         'total source neutron. For interpolation models: absorption per '
                         'type-t birth = A_m^(t) diag(1/s^(t)) (same normalization as the '
                         'production transfer); A_1/A_0 elementwise = mean time from birth to '
                         'absorption [s], A_2/A_0 its second moment [s^2]; summing over t '
                         'gives the type-blind absorption matrix (collision estimator, vs the '
                         'P2 track-length absorption). No interpolation model here (TFM-C/WP5).',
}
# TASK-20261121-03 P1a (paper H, item 2): opt-in born-type-resolved production MOMENTS
# (--tally-set p3bt; the default p3 writes exactly the tallies above). Ids chosen free
# (no P2/P3 tally uses 51, 52, 61); the filters are the P2/P3 filter objects (same ids), so
# p3bt adds <tally> elements only. Collision estimator, as nu_mom, del_mom and r1_mom, whose
# events they partition by born type.
TALLY_SETS = ('p3', 'p3bt')
BT_TALLIES = {
    'bt_mom': (51, 'A', ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'),
               ('nu-fission', 'prompt-nu-fission'), 'collision', 'collision'),
    'bt_del_mom': (52, 'A', ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup',
                             'LifetimeMoment'), ('delayed-nu-fission',), 'collision', 'collision'),
    'r1_bt_mom': (61, 'R1', ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'),
                  ('nu-fission', 'prompt-nu-fission'), 'collision', 'collision'),
}
BT_SETS = {'A': ('bt_mom', 'bt_del_mom'), 'R1': ('r1_bt_mom',)}
# exported arrays: born_type first, then moment, then (dest, born), family last
BT_EXPORT_MAP = {
    'bt_mom': ({'nu-fission': 'bt_nu_fission_mom',
                'prompt-nu-fission': 'bt_prompt_nu_fission_mom'},
               ('t', 'b', 'd', 'm'), ('t', 'm', 'd', 'b')),
    'bt_del_mom': ({'delayed-nu-fission': 'bt_delayed_nu_fission_mom'},
                   ('t', 'b', 'd', 'f', 'm'), ('t', 'm', 'd', 'b', 'f')),
    'r1_bt_mom': ({'nu-fission': 'r1_bt_nu_fission_mom',
                   'prompt-nu-fission': 'r1_bt_prompt_nu_fission_mom'},
                  ('t', 'b', 'd', 'm'), ('t', 'm', 'd', 'b')),
}
# the type-blind P2 array each born-type array sums to over born_type (same events)
BT_SUM_REFERENCE = {'bt_nu_fission_mom': 'nu_fission_mom',
                    'bt_prompt_nu_fission_mom': 'prompt_nu_fission_mom',
                    'bt_delayed_nu_fission_mom': 'delayed_nu_fission_mom',
                    'r1_bt_nu_fission_mom': 'r1_nu_fission_mom',
                    'r1_bt_prompt_nu_fission_mom': 'r1_prompt_nu_fission_mom'}
BT_SUM_RTOL = 1e-12       # card TASK-20261121-03 P1a T-3, P2 N-T2, P3 R-1
BT_SEMANTICS = {
    'bt_nu_fission_mom': 'nu-fission in dest d by neutrons born in b with born type t, weighted '
                         'by tau^m (tau = time since birth); per total source neutron; the sum '
                         'over t is nu_fission_mom (r1_: r1_nu_fission_mom)',
    'bt_delayed_nu_fission_mom': 'delayed-nu-fission of family f in dest d by neutrons born in b '
                                 'with born type t, weighted by tau^m; the sum over t is '
                                 'delayed_nu_fission_mom',
}
# TASK-20261121-03 P1d (paper H, A1 item 2): opt-in mesh-series tally sets ms and ms-r3blind.
# Base: the P2 tallies on A, R1 and the global IFP/decay tallies (IFP on), no P3 born-type
# tally. Meshes A, A' (key 'Ap': 12x12x6 on A's box), R1, R2 (tools/tfm_b.py's), R3 (20^3 on R1's
# box). Per mesh: the type-resolved M0 (card F18), the type-resolved row moments, and a
# type-blind row-moment tally of the same events (small; the D-3 reference on every mesh).
# ms-r3blind replaces R3's type-resolved tallies by [MeshBorn, Mesh] x nu-fission (P2's r2_nu).
MS_TALLY_SETS = ('ms', 'ms-r3blind')
ALL_TALLY_SETS = TALLY_SETS + MS_TALLY_SETS     # TALLY_SETS stays P1a's (p3, p3bt)
MS_MESH_KEYS = ('A', 'Ap', 'R1', 'R2', 'R3')
MS_MESH_LABEL = {'A': 'A', 'Ap': "A'", 'R1': 'R1', 'R2': 'R2', 'R3': 'R3'}
MS_PREFIX = {'A': 'ms_a_', 'Ap': 'ms_ap_', 'R1': 'ms_r1_', 'R2': 'ms_r2_', 'R3': 'ms_r3_'}
# new meshes: key -> (mesh id, role, dims, lower_left, upper_right); A, R1, R2 are tools/tfm_b's
MS_NEW_MESHES = {
    'Ap': (4, "mesh series A' (TASK-20261121-03 A1): 12 x 12 x 6 on mesh A's box", (12, 12, 6),
           B.MESHES['A'][3], B.MESHES['A'][4]),
    'R3': (5, 'mesh series R3 (TASK-20261121-03 A1): 20 x 20 x 20 on mesh R1\'s box',
           (20, 20, 20), B.MESHES['R1'][3], B.MESHES['R1'][4]),
}
MS_MESH_FILTER_IDS = dict(B.MESH_FILTER_IDS, Ap=(31, 32), R3=(51, 52))


def ms_tallies(tally_set: str) -> dict:
    """name -> (tally id, mesh, filters, scores, estimator in XML, estimator expected) of a
    mesh-series tally set, in XML order (per mesh: ms_bt, ms_btrow, ms_row)."""
    if tally_set not in MS_TALLY_SETS:
        raise ValueError(f'{tally_set!r} is not a mesh-series tally set {MS_TALLY_SETS}')
    out = {}
    for i, k in enumerate(MS_MESH_KEYS):
        if tally_set == 'ms-r3blind' and k == 'R3':
            out['ms_nu_R3'] = (76, k, ('MeshBorn', 'Mesh'), ('nu-fission',), 'collision',
                               'collision')
        else:
            out[f'ms_bt_{k}'] = (71 + i, k, ('DelayedGroupBorn', 'MeshBorn', 'Mesh'),
                                 ('nu-fission', 'prompt-nu-fission'), 'collision', 'collision')
            out[f'ms_btrow_{k}'] = (81 + i, k, ('DelayedGroupBorn', 'Mesh', 'LifetimeMoment'),
                                    ('nu-fission', 'prompt-nu-fission'), 'collision',
                                    'collision')
        out[f'ms_row_{k}'] = (91 + i, k, ('Mesh', 'LifetimeMoment'),
                              ('nu-fission', 'prompt-nu-fission'), 'collision', 'collision')
    return out


MS_ALL_TALLIES = {**ms_tallies('ms'), **ms_tallies('ms-r3blind')}


def _ms_map(name: str):
    """(stems, OpenMC axes, exported axes) of a mesh-series tally."""
    kind, k = name.rsplit('_', 1)
    p = MS_PREFIX[k]
    if kind == 'ms_bt':
        return ({'nu-fission': f'{p}bt_nu_fission', 'prompt-nu-fission':
                 f'{p}bt_prompt_nu_fission'}, ('t', 'b', 'd'), ('t', 'd', 'b'))
    if kind == 'ms_btrow':
        return ({'nu-fission': f'{p}bt_nu_fission_rowmom', 'prompt-nu-fission':
                 f'{p}bt_prompt_nu_fission_rowmom'}, ('t', 'd', 'm'), ('t', 'm', 'd'))
    if kind == 'ms_row':
        return ({'nu-fission': f'{p}nu_fission_rowmom', 'prompt-nu-fission':
                 f'{p}prompt_nu_fission_rowmom'}, ('d', 'm'), ('m', 'd'))
    if kind == 'ms_nu':
        return ({'nu-fission': f'{p}nu_fission'}, ('b', 'd'), ('d', 'b'))
    raise ValueError(f'unknown mesh-series tally {name}')


MS_EXPORT_MAP = {n: _ms_map(n) for n in MS_ALL_TALLIES}
MS_SUM_RTOL = BT_SUM_RTOL     # card P1d D-3 (the T-3 rule)
MS_SEMANTICS = {
    'ms_bt_nu_fission': 'mesh series (ms_<mesh>_ prefix): nu-fission in dest d by neutrons born '
                        'in b with born type t (M0, collision); per total source neutron',
    'ms_bt_nu_fission_rowmom': 'nu-fission in dest d by neutrons of born type t born anywhere, '
                               'weighted by tau^m (no MeshBorn filter)',
    'ms_nu_fission_rowmom': 'type-blind nu-fission in dest d weighted by tau^m (no MeshBorn '
                            'filter): the same events as the sum over t of the bt rowmom',
}
# REV-1acb8d6-02: the export's peak resident memory (ms sets; the default and p3bt specs keep
# their keys). Calibrated, not proven: per-process export peaks of the verifier's c01 smoke (job
# 20261122T184008Z-282de6d3, 00runs/tfm_c-h-p1d-vsmoke2-2026-11-22): p3bt 8.675e9 B, ms-r3blind
# 15.25e9 B, ms 93.15e9 B. Model: every result held about twice by the statepoint readers
# (EXPORT_B_PER_RESULT) plus the largest tally read in full by both readers at once
# (EXPORT_B_PER_LARGEST_RESULT) plus a fixed EXPORT_BASE_BYTES; the rounded-up coefficients give
# 9.43e9, 16.4e9 and 99.7e9 B on those three sets (7-9 % above the measured peaks).
EXPORT_B_PER_RESULT = 24
EXPORT_B_PER_LARGEST_RESULT = 80
EXPORT_BASE_BYTES = 3_000_000_000
EXPORT_CALIBRATION = {'job': '20261122T184008Z-282de6d3',
                      'record': '00runs/tfm_c-h-p1d-vsmoke2-2026-11-22/outputs/vsmoke.json',
                      'site': 'necluster worker 9 (c01)',
                      'measured_export_peak_bytes': {'p3bt': 8_675_131_392,
                                                     'ms-r3blind': 15_254_507_520,
                                                     'ms': 93_151_870_976}}
# Node memory the card names (F16: c01 MemTotal 262,989,064 kB); a later site adds its value.
NODE_MEMORY_BYTES = {'necluster': 262_989_064 * 1024}


def export_memory_estimate(tally_memory: dict) -> dict:
    """The export's peak resident memory estimate of a spec's tallies (REV-1acb8d6-02): N_all x
    24 B + N_largest x 80 B + 3e9 B, with the concurrent exports that fit each named node."""
    pt = tally_memory['per_tally']
    n_all = int(tally_memory['n_results'])
    big = max(pt, key=lambda k: pt[k]['n_results'])
    n_big = int(pt[big]['n_results'])
    est = (EXPORT_B_PER_RESULT * n_all + EXPORT_B_PER_LARGEST_RESULT * n_big
           + EXPORT_BASE_BYTES)
    return {'bytes': est, 'n_results': n_all, 'largest_tally': big, 'largest_n_results': n_big,
            'formula': f'{EXPORT_B_PER_RESULT} B x n_results + {EXPORT_B_PER_LARGEST_RESULT} B x '
                       f'n_results(largest tally) + {EXPORT_BASE_BYTES:.0e} B',
            'calibration': EXPORT_CALIBRATION,
            'node_memory_bytes': dict(NODE_MEMORY_BYTES),
            'fits_node': {k: bool(est <= v) for k, v in NODE_MEMORY_BYTES.items()},
            'concurrent_exports_per_node': {k: int(v // est) for k, v in NODE_MEMORY_BYTES.items()},
            'note': 'an estimate calibrated on three measured per-process peaks, not a bound; '
                    'the run itself peaks near 1.05 x the tally memory (ms on c01 and TACC)'}


MS_GROUPINGS = ('pooled', 'blind')
MS_STEPS = (('A', 'Ap'), ('R1', 'R2'), ('R2', 'R3'))
MS_QUANTITIES = ('beta_resolved', 'beta_blind', 'lambda_resolved', 'lambda_blind')
MS_RICHARDSON_ORDERS = (1, 2)
MS_CONVERGED_REL = 0.0025     # card P3m MS-3: |step R2->R3| <= 0.25 % of Q
OUT_MS = 'ms_analysis.json'
POOL_MEAN_RULE = ('mean = (x_1 + ... + x_m) / m in seed order (accumulator starts at x_1), '
                  'std = sqrt(s_1^2 + ... + s_m^2) / m, per OpenMC flat tally bin; k_combined '
                  'the mean of the runs\' with sigma sqrt(sum sigma_i^2) / m')

# Opt-in source points (--source-points): one file per listed batch, separate from the
# statepoint. OpenMC (simulation.cpp, finalize_batch at 407ddfefc) then writes no source bank
# into the statepoint: the final bank is the last source-point file.
SOURCE_POINT_STEP = 10
SOURCE_POINTS_DIR = 'source_points'
OUT_ANALYSIS = ('analysis.json', 'analysis.md', 'gates.json')
OUT_PK = ('pk_transient.json', 'pk_transient.md', 'pk_transient_curves.npz')


def _tool_record() -> dict:
    return {'path': str(Path(__file__).resolve()), 'sha256_at_import': TOOL_SHA256,
            'tfm_b': B._tool_record()}


# ------------------------------------------------------------- generate

def _filter_bins(f: dict, meshes: dict) -> int:
    if f['type'] == 'DelayedGroupBorn':
        return len(f['bins'])
    if f['type'] in ('MeshBorn', 'Mesh'):
        return meshes[f['mesh']]['n_bins']
    return {'DelayedGroup': NF, 'LifetimeMoment': B.N_MOMENTS}[f['type']]


def tally_layout(spec: dict) -> dict:
    """tfm_b.tally_layout with DelayedGroupBorn filters: results and bytes per tally."""
    out, total = {}, 0
    for name, t in spec['tallies'].items():
        counts = [_filter_bins(f, spec['meshes']) for f in t['filters']]
        n = int(np.prod(counts)) * len(t['scores']) if counts else len(t['scores'])
        out[name] = {'filter_bin_counts': counts, 'n_results': n,
                     'bytes': n * B.BYTES_PER_RESULT}
        total += n
    p3 = sum(out[n]['n_results'] for n in out if n in P3_TALLIES)
    rec = {'per_tally': out, 'n_results': total, 'bytes': total * B.BYTES_PER_RESULT,
           'p3_n_results': p3, 'p3_bytes': p3 * B.BYTES_PER_RESULT,
           'statepoint_bytes_estimate': total * 16,
           'note': 'OpenMC holds 3 doubles (value, sum, sum_sq) per (filter bin, score); '
                   'the statepoint stores 2 (sum, sum_sq)'}
    bt = [n for n in out if n in BT_TALLIES]
    if bt:      # p3bt only: the default record keeps its keys
        nbt = sum(out[n]['n_results'] for n in bt)
        rec.update(bt_n_results=nbt, bt_bytes=nbt * B.BYTES_PER_RESULT,
                   bt_tallies=bt,
                   bt_formula='sum over the p3bt tallies of 7 born types x n_born x n_dest x '
                              '[6 families] x 3 moments x scores x 24 B (card TASK-20261121-03 '
                              'F3)')
    ms = [n for n in out if n in MS_ALL_TALLIES]
    if ms:      # ms, ms-r3blind only (TASK-20261121-03 P1d)
        nms = sum(out[n]['n_results'] for n in ms)
        f18 = {}
        for n in ms:
            if n.startswith('ms_bt_'):
                k = n.rsplit('_', 1)[1]
                nb = spec['meshes'][k]['n_bins']
                f18[k] = {'label': MS_MESH_LABEL[k], 'n_bins': nb,
                          'bytes': out[n]['bytes'],
                          'formula_bytes': BORN_TYPES * nb * nb * 2 * B.BYTES_PER_RESULT}
        rec.update(ms_n_results=nms, ms_bytes=nms * B.BYTES_PER_RESULT, ms_tallies=ms,
                   f18_type_resolved_m0=f18, export_peak_estimate=export_memory_estimate(rec),
                   f18_formula='[DelayedGroupBorn(0..6), MeshBorn, Mesh] x [nu-fission, '
                               'prompt-nu-fission]: 7 n^2 x 2 x 24 B per mesh (card '
                               'TASK-20261121-03 F18)')
    return rec


def source_point_batches(budget: dict) -> list:
    """Opt-in source points: every SOURCE_POINT_STEP-th batch after the inactive ones, the
    last batch always included (default budget 150/50: 60, 70, ..., 150)."""
    b = dict(B.BUDGET_DEFAULT, **(budget or {}))
    out = list(range(int(b['inactive']) + SOURCE_POINT_STEP, int(b['batches']) + 1,
                     SOURCE_POINT_STEP))
    if not out or out[-1] != int(b['batches']):
        out.append(int(b['batches']))
    return out


def source_point_files(batches, n_batches: int) -> list:
    """OpenMC's names of separate source points: source.<batch zero padded to the width of
    n_batches>.h5 (simulation.cpp: "{0}source.{1:0{2}}", w = digits of n_max_batches)."""
    w = len(str(int(n_batches)))
    return [f'source.{int(b):0{w}d}.h5' for b in batches]


def eigen_spec(deck_dir, seed, budget, born_meshes=P2_MESHES, tally_set='p3',
               source_points=False) -> dict:
    """P2 spec (tfm_b.eigen_spec on A and R1) + the P3 born-type tallies; tally_set 'p3bt'
    adds the born-type moment tallies (BT_TALLIES) after them, source_points the source-point
    record (TASK-20261121-03 P1a). The defaults give the P3 spec unchanged."""
    if tally_set not in ALL_TALLY_SETS:
        raise ValueError(f'tally set {tally_set!r}: choose {ALL_TALLY_SETS}')
    ms = tally_set in MS_TALLY_SETS
    if ms and tuple(born_meshes) != P2_MESHES:
        raise ValueError(f'tally set {tally_set} has no P3 born-type tallies: leave '
                         f'--born-meshes at its default')
    spec = B.eigen_spec(deck_dir, seed, budget, mesh_keys=P2_MESHES)
    if ms:          # TASK-20261121-03 P1d: no P3 born-type tallies, the mesh-series ones
        for k in MS_MESH_KEYS:
            if k not in spec['meshes']:
                spec['meshes'][k] = _ms_mesh_spec(k)
        rows = list(ms_tallies(tally_set).items())
    else:
        rows = [(name, P3_TALLIES[name]) for key in born_meshes for name in P3_SETS[key]]
    if tally_set == 'p3bt':
        rows += [(name, BT_TALLIES[name]) for key in born_meshes for name in BT_SETS[key]]
    fids = MS_MESH_FILTER_IDS if ms else B.MESH_FILTER_IDS
    for name, row in rows:
        tid, mkey, kinds, scores, est, est_sp = row
        filters = []
        for kind in kinds:
            if kind == 'DelayedGroupBorn':
                filters.append({'type': kind, 'id': DGB_FILTER_ID, 'bins': DGB_BINS})
            elif kind in ('MeshBorn', 'Mesh'):
                fid = fids[mkey][0 if kind == 'MeshBorn' else 1]
                filters.append({'type': kind, 'id': fid, 'mesh': mkey,
                                'n_bins': spec['meshes'][mkey]['n_bins']})
            elif kind == 'DelayedGroup':
                filters.append({'type': kind, 'id': B.DG_FILTER_ID,
                                'bins': list(range(1, NF + 1))})
            else:
                filters.append({'type': kind, 'id': B.LM_FILTER_ID, 'order': B.MOMENT_ORDER})
        spec['tallies'][name] = {'id': tid, 'filters': filters, 'scores': list(scores),
                                 'estimator_xml': est, 'estimator_expected': est_sp}
    spec['phase'] = PHASE
    spec['born_meshes'] = [] if ms else list(born_meshes)
    spec['score_semantics'] = (dict(B.SCORE_SEMANTICS, **P3_SEMANTICS) if not ms else
                               dict(B.SCORE_SEMANTICS,
                                    DelayedGroupBorn=P3_SEMANTICS['DelayedGroupBorn'],
                                    **MS_SEMANTICS))
    spec['born_type_axis'] = '0 = prompt-born, 1..6 = born from delayed family i'
    spec['filter_order'] = ('OpenMC flat filter bins, first filter slowest; DelayedGroupBorn '
                            'first, LifetimeMoment last where present')
    if tally_set == 'p3bt':      # opt-in keys only: the default spec keeps its keys
        spec['tally_set'] = tally_set
        spec['score_semantics'].update(BT_SEMANTICS)
    if ms:           # TASK-20261121-03 P1d: opt-in keys only
        spec['tally_set'] = tally_set
        spec['ms'] = ms_record(tally_set)
    if source_points:
        b = dict(B.BUDGET_DEFAULT, **(budget or {}))
        batches = source_point_batches(b)
        files = source_point_files(batches, b['batches'])
        spec['source_points'] = {
            'batches': batches, 'separate': True, 'files': files, 'final_bank_file': files[-1],
            'final_bank_batch': batches[-1], 'step': SOURCE_POINT_STEP,
            'element': '<source_point><batches>...</batches><separate>true</separate>'
                       '</source_point>',
            'note': 'with separate source points OpenMC writes no source bank into the '
                    'statepoint (simulation.cpp, 407ddfefc): the final bank is the last '
                    'source-point file; the statepoint batches are unchanged (one statepoint)'}
    spec['tally_memory'] = tally_layout(spec)
    return spec


def _ms_mesh_spec(key: str) -> dict:
    """A mesh-series mesh: tools/tfm_b's for A, R1, R2; MS_NEW_MESHES for Ap (A') and R3
    (the tfm_b._mesh_spec record layout)."""
    if key in B.MESHES:
        return B._mesh_spec(key)
    mid, role, dims, ll, ur = MS_NEW_MESHES[key]
    return {'key': key, 'id': mid, 'role': role, 'type': 'regular', 'dims': list(dims),
            'lower_left': [float(x) for x in ll], 'upper_right': [float(x) for x in ur],
            'overridden': False, 'n_bins': int(np.prod(dims)), 'flat_index': B.FLAT_INDEX}


def ms_record(tally_set: str) -> dict:
    """The spec's mesh-series block (TASK-20261121-03 P1d item 3)."""
    return {
        'tally_set': tally_set, 'meshes': list(MS_MESH_KEYS), 'labels': MS_MESH_LABEL,
        'array_prefix': MS_PREFIX,
        'tallies': {n: {'id': r[0], 'mesh': r[1], 'filters': list(r[2]), 'scores': list(r[3])}
                    for n, r in ms_tallies(tally_set).items()},
        'base': 'the P2 tallies on A and R1 and the global ifp, ifp_dg, decay tallies (IFP on, '
                'ifp_n_generation 10); no P3 born-type tally',
        'type_blind_rows': 'ms_row_<mesh> [Mesh, LifetimeMoment(2)] x [nu-fission, '
                           'prompt-nu-fission]: the same events as the sum over born type of '
                           'ms_btrow_<mesh> (the D-3 reference on every mesh; implementer\'s '
                           'addition, tally memory n x 3 x 2 x 24 B)',
        'r3blind': ('R3 carries [MeshBorn, Mesh] x nu-fission (as P2\'s r2_nu) and the type-blind '
                    'rows (as P2\'s r2_rowmom, with prompt-nu-fission added), no born type'
                    if tally_set == 'ms-r3blind' else None),
        'sum_check': 'ms_moment_sum_check: sum over born type of the bt rowmom against the '
                     'type-blind rowmom on every mesh, and of ms_<A, R1> bt M0 against '
                     'nu_fission_mom[0], r1_nu_fission_mom[0] (and prompt), per moment order, '
                     f'<= {MS_SUM_RTOL:g} of the reference order\'s abs max'}


def build_tallies(spec: dict):
    """OpenMC tallies of a P3 spec: tfm_b.build_tallies on the P2 tallies, then
    the P3 tallies reusing those filter objects (same ids) + DelayedGroupBorn."""
    import openmc
    own = {**P3_TALLIES, **BT_TALLIES, **MS_ALL_TALLIES}
    p2 = dict(spec, tallies={n: t for n, t in spec['tallies'].items() if n not in own})
    meshes, tallies = B.build_tallies(p2)
    made = {f.id: f for t in tallies for f in t.filters}
    made[DGB_FILTER_ID] = openmc.DelayedGroupBornFilter(DGB_BINS, filter_id=DGB_FILTER_ID)

    def flt(f):     # the mesh-series meshes Ap, R2, R3 need filters the P2 tallies do not make
        if f['id'] not in made:
            kind = f['type']
            if kind == 'MeshBorn':
                made[f['id']] = openmc.MeshBornFilter(meshes[f['mesh']], filter_id=f['id'])
            elif kind == 'Mesh':
                made[f['id']] = openmc.MeshFilter(meshes[f['mesh']], filter_id=f['id'])
            else:
                raise ValueError(f'filter {f} is not made by the P2 tallies')
        return made[f['id']]
    for name, t in spec['tallies'].items():
        if name not in own:
            continue
        tally = openmc.Tally(tally_id=t['id'], name=name)
        tally.filters = [flt(f) for f in t['filters']]
        tally.scores = list(t['scores'])
        if t['estimator_xml'] is not None:
            tally.estimator = t['estimator_xml']
        tallies.append(tally)
    return meshes, tallies


def source_point_element(batches) -> ET.Element:
    """<source_point><batches>b1 b2 ...</batches><separate>true</separate></source_point>."""
    el = ET.Element('source_point')
    ET.SubElement(el, 'batches').text = ' '.join(str(int(b)) for b in batches)
    ET.SubElement(el, 'separate').text = 'true'
    return el


def add_source_points(path: Path, batches) -> dict:
    """Insert the source_point element into a settings.xml that tfm_b._write_settings wrote
    (before <output>, else last), re-serialized as that writer does; refused unless the new
    file is the old one plus inserted lines only, those lines being the element."""
    import difflib
    path = Path(path)
    old = path.read_bytes()
    tree = ET.parse(path)
    root = tree.getroot()
    if root.find('source_point') is not None:
        raise ValueError(f'{path}: <source_point> already present')
    kids = list(root)
    out = root.find('output')
    root.insert(kids.index(out) if out is not None else len(kids), source_point_element(batches))
    ET.indent(tree, space='  ')
    tmp = path.with_name(path.name + '.partial')
    tree.write(tmp, xml_declaration=True, encoding='UTF-8')
    new = tmp.read_bytes()
    a, b = old.decode().splitlines(keepends=True), new.decode().splitlines(keepends=True)
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != 'equal']
    ok = False
    if len(ops) == 1 and ops[0][0] == 'insert':
        added = ET.fromstring(''.join(b[ops[0][3]:ops[0][4]]))
        for e in added.iter():
            e.text = (e.text or '').strip() or None
            e.tail = None
        ok = ET.tostring(added) == ET.tostring(source_point_element(batches))
    if not ok:
        tmp.unlink()
        raise ValueError(f'{path}: adding <source_point> changes more than the inserted element: '
                         f'{ops}')
    tmp.replace(path)
    return {'inserted_lines': [ln.rstrip('\n') for ln in b[ops[0][3]:ops[0][4]]],
            'rule': 'the settings written by tfm_b._write_settings plus these inserted lines '
                    'only (difflib: one insertion, no other change)'}


def generate(deck_dir, out_dir, seed, budget=None, born_meshes=P2_MESHES, tally_set='p3',
             source_points=False, inject=None) -> Path:
    """Run directory as tfm_b.generate (geometry/materials copied, settings =
    deck + ifp_n_generation + seed + budget) with the P3 spec and tallies.
    TASK-20261121-03 P1a opt-ins: tally_set 'p3bt' (the born-type moment tallies) and
    source_points (separate source points, spec['source_points']); the defaults write the
    P3 inputs and spec unchanged. TASK-20261207-02 E4a opt-in: inject = {'set': 'i3',
    'cross_sections': PATH[, 'wd': {...}]} adds the injection tallies on R1 (triga_inject_block)
    after every base tally, recorded in spec['inject_tallies']; without it nothing changes."""
    deck_dir, out_dir = Path(deck_dir), Path(out_dir)
    budget = dict(B.BUDGET_DEFAULT, **(budget or {}))
    P.refuse_existing(out_dir, (*B.RUN_INPUTS, B.SPEC))
    deck_settings = ET.parse(deck_dir / 'settings.xml').getroot()
    if (deck_settings.findtext('run_mode') or '').strip() != 'eigenvalue':
        raise ValueError(f'{deck_dir}/settings.xml is not an eigenvalue deck')
    for tag in ('ifp_n_generation', 'seed'):
        if deck_settings.find(tag) is not None:
            raise ValueError(f'deck settings already set <{tag}>; refusing to override')
    spec = eigen_spec(deck_dir, seed, budget, born_meshes, tally_set, source_points)
    est = spec['tally_memory'].get('export_peak_estimate')
    if est and not all(est['fits_node'].values()):     # ms sets only (REV-1acb8d6-02)
        print(f'tfm_b_p3 warning: the export memory estimate {est["bytes"]:.3e} B exceeds the '
              f'node memory {est["node_memory_bytes"]}', file=sys.stderr)
    _, tallies = build_tallies(spec)
    if inject is not None:          # TASK-20261207-02 E4a (opt-in): appended after the base
        block = triga_inject_block(deck_dir, spec, inject)
        for t in build_inject_tallies(block, inject_made_filters(tallies)):
            tallies.append(t)
        spec['inject_tallies'] = block
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck_dir / name, out_dir / name)
        if P.sha256(deck_dir / name) != P.sha256(out_dir / name):
            raise RuntimeError(f'copy of {name} differs from the deck')
    B._write_settings(deck_dir / 'settings.xml', out_dir / 'settings.xml',
                      {'particles': budget['particles'], 'batches': budget['batches'],
                       'inactive': budget['inactive'], 'ifp_n_generation': B.IFP_N_GENERATION,
                       'seed': int(seed)})
    if source_points:
        spec['source_points']['settings_insert'] = add_source_points(
            out_dir / 'settings.xml', spec['source_points']['batches'])
    tallies.export_to_xml(str(out_dir / 'tallies.xml'))
    spec['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in B.RUN_INPUTS}
    spec['generated'] = P.now()
    spec['tool'] = _tool_record()
    P.write_atomic(out_dir / B.SPEC, B._dumps(spec))
    return out_dir / B.SPEC


def run(run_dir, openmc_binary, cross_sections=None) -> Path:
    """tfm_b.run, then (only after a successful run) the peak resident set
    size of the OpenMC child -> run_memory.json (measured tally memory
    evidence). A failed run raises tfm_b.run's exception unchanged and writes
    no run_memory.json."""
    mem = Path(run_dir) / 'run_memory.json'
    if mem.exists():
        raise FileExistsError(f'{mem} exists')
    sp_spec = json.loads((Path(run_dir) / B.SPEC).read_text()).get('source_points')
    if sp_spec:     # opt-in source points: none may exist before the run (append-only)
        old = sorted(p.name for p in Path(run_dir).glob('source*.h5'))
        if old:
            raise FileExistsError(f'{run_dir} already holds source files {old}')
    self_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out = B.run(run_dir, openmc_binary, cross_sections)
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    unit, scale = ('bytes', 1) if sys.platform == 'darwin' else ('KiB', 1024)
    spec = json.loads((Path(run_dir) / B.SPEC).read_text())
    rec = {
        'peak_rss_children_bytes': raw * scale,
        'ru_maxrss_raw': raw, 'ru_maxrss_unit': unit, 'platform': sys.platform,
        'method': 'resource.getrusage(RUSAGE_CHILDREN).ru_maxrss after the OpenMC child '
                  'exited (max over the children of this process: the openmc run and the '
                  '--version probe); unit KiB on Linux, bytes on macOS. Caveat (REV-1acb8d6-03): '
                  'on Linux a child forked from this process starts its high-water mark at this '
                  'process\'s resident size, so the value is at least the caller\'s own peak at '
                  'the fork (ru_maxrss_self_at_run_start_bytes); it is the OpenMC run\'s peak only '
                  'when that is smaller, e.g. a fresh tfm_b_p3.py run process',
        'ru_maxrss_self_at_run_start_bytes': self_before * scale,
        'tally_memory_estimate_bytes': spec['tally_memory']['bytes'],
        'p3_tally_memory_estimate_bytes': spec['tally_memory'].get('p3_bytes')}
    missing = []
    if sp_spec:
        rec['bt_tally_memory_estimate_bytes'] = spec['tally_memory'].get('bt_bytes')
        rec['source_points'] = source_points_record(Path(run_dir), sp_spec)
        missing = rec['source_points']['missing']
    P.write_atomic(mem, B._dumps(rec))
    if missing:
        raise RuntimeError(f'{run_dir}: source points missing after the run: {missing}')
    return out


def source_points_record(run_dir: Path, sp_spec: dict) -> dict:
    """The run's separate source points: sha256 of each expected file, the missing ones,
    unexpected source*.h5 files, the statepoint count and whether the statepoint holds a
    source bank (it does not with separate source points)."""
    import h5py
    files = {n: P.sha256(run_dir / n) for n in sp_spec['files'] if (run_dir / n).is_file()}
    extra = sorted(p.name for p in run_dir.glob('source*.h5') if p.name not in sp_spec['files'])
    sps = sorted(p.name for p in run_dir.glob('statepoint.*.h5'))
    banks = {}
    for n in sps:
        with h5py.File(run_dir / n, 'r') as f:
            banks[n] = 'source_bank' in f
    return {'files_sha256': files, 'expected': list(sp_spec['files']),
            'missing': [n for n in sp_spec['files'] if n not in files], 'unexpected': extra,
            'final_bank_file': sp_spec['final_bank_file'], 'statepoints': sps,
            'statepoint_holds_source_bank': banks}


# --------------------------------------------------------------- export

def _sizes(tspec: dict, meshes: dict) -> dict:
    return dict(B._axis_sizes(tspec, meshes), t=BORN_TYPES)


def _export_maps(spec: dict) -> dict:
    """P3_EXPORT_MAP, plus BT_EXPORT_MAP after it when the spec holds p3bt tallies, plus
    MS_EXPORT_MAP when it holds mesh-series tallies (TASK-20261121-03 P1d)."""
    if any(n in spec['tallies'] for n in MS_ALL_TALLIES):
        return {**P3_EXPORT_MAP, **MS_EXPORT_MAP}
    if any(n in spec['tallies'] for n in BT_TALLIES):
        return {**P3_EXPORT_MAP, **BT_EXPORT_MAP}
    return P3_EXPORT_MAP


def _p2_view(spec: dict) -> dict:
    """The spec as tools/tfm_b.build_arrays reads it: unchanged for the P3 sets; a mesh-series
    spec shows only the P2 meshes A, R1 (the other meshes' arrays carry the ms_ prefixes)."""
    if spec.get('tally_set') in MS_TALLY_SETS:
        return dict(spec, meshes={k: v for k, v in spec['meshes'].items() if k in P2_MESHES})
    return spec


def ms_mesh_arrays(spec: dict) -> dict:
    """ms_<mesh>_mesh_dims, _lower_left, _upper_right of the mesh-series meshes."""
    out = {}
    for k in MS_MESH_KEYS:
        m, p = spec['meshes'][k], MS_PREFIX[k]
        out[f'{p}mesh_dims'] = np.array(m['dims'], dtype=int)
        out[f'{p}mesh_lower_left'] = np.array(m['lower_left'], dtype=float)
        out[f'{p}mesh_upper_right'] = np.array(m['upper_right'], dtype=float)
    return out


def p3_arrays(raw: dict, spec: dict) -> dict:
    arrays = {}
    for name, (stems, src, dst) in _export_maps(spec).items():
        if name not in spec['tallies']:
            continue
        sizes = _sizes(spec['tallies'][name], spec['meshes'])
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                arrays[f'{stem}_{stat}'] = B.flat_to_array(raw[name][score][stat], src, dst,
                                                           sizes)
    return arrays


def p3_mapping_check(arrays: dict, raw: dict, spec: dict) -> dict:
    """Max |raw flat - flat rebuilt with tfm_b.flat_index| per P3 key (0 when correct)."""
    out = {}
    for name, (stems, src, dst) in _export_maps(spec).items():
        if name not in spec['tallies']:
            continue
        idx = B.flat_index(src, dst, _sizes(spec['tallies'][name], spec['meshes'])).ravel()
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                flat = raw[name][score][stat]
                rebuilt = np.full(flat.shape, np.nan)
                rebuilt[idx] = np.asarray(arrays[f'{stem}_{stat}']).ravel()
                out[f'{stem}_{stat}'] = float(np.max(np.abs(rebuilt - flat)))
    return out


def bt_moment_sum_check(arrays: dict, rtol: float = BT_SUM_RTOL) -> dict:
    """T-3 / N-T2 / R-1 (TASK-20261121-03): the sum over born type of each born-type moment
    array against the type-blind P2 array of the same events, per moment order m:
    max_{d,b[,f]} |sum_t X[t, m] - Y[m]| / max |Y[m]| (abs-max denominator of that order);
    pass when every order of every array is <= rtol. Only the arrays present are checked."""
    out = {}
    for stem, ref in BT_SUM_REFERENCE.items():
        if f'{stem}_mean' not in arrays:
            continue
        got = np.asarray(arrays[f'{stem}_mean'], dtype=float).sum(axis=0)
        want = np.asarray(arrays[f'{ref}_mean'], dtype=float)
        if got.shape != want.shape:
            raise ValueError(f'{stem}: born-type sum shape {got.shape} differs from {ref} '
                             f'{want.shape}')
        rel = []
        for m in range(want.shape[0]):
            den = float(np.max(np.abs(want[m])))
            num = float(np.max(np.abs(got[m] - want[m])))
            rel.append(num / den if den > 0 else (0.0 if num == 0 else math.inf))
        out[stem] = {'reference': ref, 'max_rel_by_moment': rel, 'max_rel': max(rel),
                     'pass': bool(max(rel) <= rtol)}
    return {'arrays': out, 'rtol': rtol, 'pass': bool(out) and all(v['pass'] for v in out.values()),
            'max_rel': max((v['max_rel'] for v in out.values()), default=None),
            'definition': 'per moment order m: max |sum over born_type of X[:, m] - Y[m]| / '
                          'max |Y[m]|; Y the type-blind array of the same events (collision)'}


def _sum_rel(got, want) -> list:
    """Per moment order (first axis): max |got - want| / max |want| (abs-max denominator)."""
    rel = []
    for m in range(want.shape[0]):
        den = float(np.max(np.abs(want[m])))
        num = float(np.max(np.abs(got[m] - want[m])))
        rel.append(num / den if den > 0 else (0.0 if num == 0 else math.inf))
    return rel


def ms_moment_sum_check(arrays: dict, spec: dict, rtol: float = MS_SUM_RTOL) -> dict:
    """D-3 (TASK-20261121-03 P1d): the born-type sums of the mesh-series arrays against
    type-blind arrays of the same events, per moment order m, max |sum_t X - Y| / max |Y[m]|:
    (i) every mesh with born-type rows: ms_<p>bt_<score>_rowmom against ms_<p><score>_rowmom;
    (ii) A and R1: ms_<p>bt_<score> (M0) against nu_fission_mom[0] / r1_nu_fission_mom[0] (and
    prompt). Reported, not judged: the share of the row production of births outside the
    mesh (sum_t sum_b M0 against the type-resolved row at m = 0)."""
    judged, outside = {}, {}
    ref0 = {'A': '', 'R1': 'r1_'}
    for k in MS_MESH_KEYS:
        p = MS_PREFIX[k]
        if f'{p}bt_nu_fission_rowmom_mean' not in arrays:
            continue
        for sc in ('nu_fission', 'prompt_nu_fission'):
            got = np.asarray(arrays[f'{p}bt_{sc}_rowmom_mean'], dtype=float).sum(axis=0)
            want = np.asarray(arrays[f'{p}{sc}_rowmom_mean'], dtype=float)
            if got.shape != want.shape:
                raise ValueError(f'{p}bt_{sc}_rowmom: born-type sum shape {got.shape} differs '
                                 f'from {want.shape}')
            rel = _sum_rel(got, want)
            judged[f'{p}bt_{sc}_rowmom'] = {'reference': f'{p}{sc}_rowmom',
                                            'max_rel_by_moment': rel, 'max_rel': max(rel),
                                            'pass': bool(max(rel) <= rtol)}
            if k in ref0:
                got0 = np.asarray(arrays[f'{p}bt_{sc}_mean'], dtype=float).sum(axis=0)[None]
                want0 = np.asarray(arrays[f'{ref0[k]}{sc}_mom_mean'], dtype=float)[:1]
                rel0 = _sum_rel(got0, want0)
                judged[f'{p}bt_{sc}'] = {'reference': f'{ref0[k]}{sc}_mom[0]',
                                         'max_rel_by_moment': rel0, 'max_rel': max(rel0),
                                         'pass': bool(max(rel0) <= rtol)}
            m0 = np.asarray(arrays[f'{p}bt_{sc}_mean'], dtype=float).sum(axis=(0, 2))
            row0 = np.asarray(arrays[f'{p}bt_{sc}_rowmom_mean'], dtype=float)[:, 0].sum(axis=0)
            outside[f'{p}{sc}'] = {
                'row_minus_matrix_share': float((row0.sum() - m0.sum()) / row0.sum())
                if row0.sum() > 0 else None,
                'max_abs_row_minus_matrix_over_row_absmax': float(
                    np.max(np.abs(row0 - m0)) / np.max(np.abs(row0))) if row0.any() else None}
    return {'arrays': judged, 'rtol': rtol,
            'pass': bool(judged) and all(v['pass'] for v in judged.values()),
            'max_rel': max((v['max_rel'] for v in judged.values()), default=None),
            'births_outside_mesh_reported': outside,
            'definition': 'per moment order m: max |sum over born_type of X[:, m] - Y[m]| / '
                          'max |Y[m]|; Y a type-blind array of the same events (collision): '
                          'the ms_<mesh>_ type-blind rows on every mesh, nu_fission_mom[0] and '
                          'r1_nu_fission_mom[0] (and prompt) for the A and R1 matrices'}


def production_by_type(arrays: dict, key: str):
    """prod[i, j, d, b] = production of type-i births in d by type-j births in
    b (per source neutron; type 0 = nu-fission - sum_f delayed, i >= 1 =
    delayed family i), stationarity birth fractions s[i, d] and the most
    negative raw prompt element (clipped to 0)."""
    p = B._PREFIX[key]
    nu = np.asarray(arrays[f'{p}bt_nu_fission_mean'], dtype=float)           # (t, d, b)
    de = np.asarray(arrays[f'{p}bt_delayed_nu_fission_mean'], dtype=float)    # (t, d, b, f)
    n = nu.shape[1]
    prod = np.empty((BORN_TYPES, BORN_TYPES, n, n))
    prompt = nu - de.sum(axis=3)
    prod[0] = np.clip(prompt, 0.0, None)
    for i in range(1, BORN_TYPES):
        prod[i] = de[..., i - 1]
    row = prod.sum(axis=(1, 3))                                             # (i, d)
    if not row.sum() > 0:
        raise ValueError(f'{key}: total born-type production is not positive')
    return prod, row / row.sum(), float(min(prompt.min(), 0.0))


def column_statistics(nu, nu_std, s, n_histories) -> tuple[dict, np.ndarray, np.ndarray]:
    """Per born type: births, expected histories, column status counts, empty
    and dropped shares, production per birth and relative errors (column sums
    from bin variances, no covariance). Returns (stats, status, column rel err)."""
    colsum = nu.sum(axis=1)                                                  # (t, b)
    colsd = np.sqrt((nu_std ** 2).sum(axis=1))
    births, tallied = s > 0, colsum > 0
    status = np.zeros(s.shape, dtype=np.int8)
    status[births & tallied] = 1
    status[births & ~tallied] = 2
    status[~births & tallied] = 3
    rel = np.where(tallied, colsd / np.where(tallied, colsum, 1.0), -1.0)
    stats = {}
    for t in range(BORN_TYPES):
        st, sm = s[t], status[t] == 1
        share = float(st.sum())
        hist = st * n_histories
        r = rel[t][sm]
        w = st[sm]
        o = np.argsort(r)
        wmed = float(r[o][np.searchsorted(np.cumsum(w[o]), 0.5 * w.sum())]) if r.size else None
        stats[str(t)] = {
            'born_type': 'prompt-born' if t == 0 else f'family {t}',
            'birth_share': share, 'expected_histories': float(share * n_histories),
            'n_columns_with_births': int(births[t].sum()), 'n_sampled': int(sm.sum()),
            'n_empty': int((status[t] == 2).sum()), 'n_dropped': int((status[t] == 3).sum()),
            'birth_share_in_empty_columns': float(st[status[t] == 2].sum() / share) if share
            else None,
            'dropped_production_fraction': float(colsum[t][status[t] == 3].sum()
                                                 / colsum[t].sum()) if colsum[t].sum() else None,
            'production_per_birth': float(colsum[t][births[t]].sum() / share) if share else None,
            'total_production_rel_error_no_cov': float(np.sqrt((nu_std[t] ** 2).sum())
                                                       / colsum[t].sum()) if colsum[t].sum()
            else None,
            'column_rel_error_birth_weighted_median': wmed,
            'birth_share_in_columns_rel_error_lt_10pct': float(w[r < 0.1].sum() / share)
            if share else None,
            'expected_histories_per_sampled_column_median': float(np.median(hist[sm]))
            if sm.any() else None}
    return stats, status, rel


def born_derived(arrays: dict, key: str, n_histories: int) -> tuple[dict, dict]:
    """Derived arrays (birth fractions, per-birth transfer, column status and
    relative errors) and checks/statistics of one mesh."""
    p = B._PREFIX[key]
    prod, s, neg = production_by_type(arrays, key)
    nu = arrays[f'{p}bt_nu_fission_mean']
    stats, status, rel = column_statistics(nu, arrays[f'{p}bt_nu_fission_std'], s, n_histories)
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.where((s > 0)[:, None, :], nu / np.where(s > 0, s, 1.0)[:, None, :], 0.0)
    derived = {f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g,
               f'{p}bt_column_status': status, f'{p}bt_column_rel_error': rel}
    # same events, same (collision) estimator as the P2 tallies: sums over born type
    if key == 'A':
        ref = {'nu': arrays['nu_fission_mom_mean'][0], 'prompt':
               arrays['prompt_nu_fission_mom_mean'][0],
               'delayed': arrays['delayed_nu_fission_mom_mean'][0]}
    else:
        ref = {'nu': arrays['r1_nu_fission_mom_mean'][0],
               'prompt': arrays['r1_prompt_nu_fission_mom_mean'][0],
               'delayed': arrays['r1_delayed_nu_fission_mean']}
    got = {'nu': nu.sum(axis=0), 'prompt': arrays[f'{p}bt_prompt_nu_fission_mean'].sum(axis=0),
           'delayed': arrays[f'{p}bt_delayed_nu_fission_mean'].sum(axis=0)}
    checks = {f'sum_over_born_type_vs_P2_{k}_max_rel': float(
        np.max(np.abs(got[k] - ref[k])) / np.max(np.abs(ref[k]))) for k in ref}
    de = arrays[f'{p}bt_delayed_nu_fission_mean'].sum(axis=3)
    checks['nu_minus_prompt_minus_delayed_max_rel'] = float(
        np.max(np.abs(nu - arrays[f'{p}bt_prompt_nu_fission_mean'] - de)) / np.max(nu))
    checks['prompt_births_most_negative_clipped'] = neg
    checks['birth_fraction_sum'] = float(s.sum())
    if key == 'R1':
        rm = arrays['r1_delayed_nu_fission_rowmom_mean'][0]
        checks['r1_rowmom0_vs_r1_delayed_rowsum_max_rel'] = float(
            np.max(np.abs(rm - arrays['r1_delayed_nu_fission_mean'].sum(axis=1)))
            / np.max(np.abs(rm)))
    bad = {k: v for k, v in checks.items() if k.startswith(('sum_over', 'r1_rowmom0'))
           and not v <= 1e-9}
    if bad:
        raise ValueError(f'{key}: born-type tallies inconsistent with the P2 tallies: {bad}')
    info = {'checks': checks, 'column_statistics': stats,
            'delayed_born_birth_share': float(s[1:].sum()),
            'k_sum_production': float(prod.sum())}
    if key == 'A' and 'bt_absorption_mom_mean' in arrays:
        a = arrays['bt_absorption_mom_mean']                                 # (t, m, d, b)
        tot = a[:, 0].sum(axis=(1, 2))
        info['absorption'] = {
            'per_birth_by_type': (tot / np.where(s.sum(axis=1) > 0, s.sum(axis=1), np.nan)
                                  ).tolist(),
            'mean_time_to_absorption_by_type_s': (a[:, 1].sum(axis=(1, 2)) / tot).tolist(),
            'sum_collision_over_P2_tracklength': float(tot.sum()
                                                       / arrays['absorption_mean'].sum())}
    return derived, info


def _mem_available() -> int | None:
    try:
        for ln in Path('/proc/meminfo').read_text().splitlines():
            if ln.startswith('MemAvailable:'):
                return int(ln.split()[1]) * 1024
    except OSError:
        return None
    return None


def _warn_export_memory(spec: dict) -> None:
    """REV-1acb8d6-02: a warning on stderr when the spec's export memory estimate (ms sets) is
    above this host's MemAvailable (other exports or runs share the node)."""
    est = (spec.get('tally_memory') or {}).get('export_peak_estimate')
    avail = _mem_available() if est else None
    if est and avail is not None and est['bytes'] > avail:
        print(f'tfm_b_p3 warning: the export memory estimate {est["bytes"]:.3e} B is above '
              f'MemAvailable {avail:.3e} B on this host', file=sys.stderr)


def _arrays_from_raw(raw: dict, spec: dict, k_combined, n_hist: int):
    """The export's arrays from the raw flat tally means and standard deviations: the P2
    arrays (tools/tfm_b.build_arrays), the P3/p3bt/ms arrays, k_combined (mean, std), the
    born-type derived arrays per born mesh, and the born-type sum check of the opt-in sets.
    Shared by export and pool-exports (TASK-20261121-03 P1d), so a pooled export's derived
    arrays come from the export's own code. Returns (arrays, born, sum check or None)."""
    arrays = B.build_arrays(raw, _p2_view(spec))
    arrays.update(p3_arrays(raw, spec))
    ms = spec.get('tally_set') in MS_TALLY_SETS
    if ms:
        arrays.update(ms_mesh_arrays(spec))
    arrays['k_combined_mean'] = np.array(k_combined[0])
    arrays['k_combined_std'] = np.array(k_combined[1])
    born = {}
    for key in spec['born_meshes']:
        der, born[key] = born_derived(arrays, key, n_hist)
        arrays.update(der)
    check = (bt_moment_sum_check(arrays) if spec.get('tally_set') == 'p3bt' else
             ms_moment_sum_check(arrays, spec) if ms else None)
    return arrays, born, check


def export(run_dir, out_dir, statepoint=None, write_h5=True) -> Path:
    """Export a P3 run directory (as tfm_b.export, plus the P3 arrays/derived
    quantities); manifest.json written last."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (B.NPZ, B.H5, B.MANIFEST))
    info, spec, sp_path, sp_sha = B._load_run_record(run_dir, statepoint)
    if spec.get('kind') != 'eigenvalue' or spec.get('phase') != PHASE:
        raise ValueError(f'{run_dir} is not a {PHASE} eigenvalue run')
    sp_rec = _source_points_for_export(run_dir, spec, out_dir)   # None without the opt-in
    _warn_export_memory(spec)                                    # ms sets only (P1d)
    clone_now = B.openmc_clone_context()
    meta, raw, reader, coverage = B.read_statepoint(sp_path, spec)
    import openmc
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:   # DelayedGroupBorn bins
        for name in spec['tallies']:
            if name in P3_TALLIES or name in BT_TALLIES or name in MS_ALL_TALLIES:
                f = sp.get_tally(id=spec['tallies'][name]['id']).filters[0]
                if (type(f).__name__ == 'DelayedGroupBornFilter'
                        and [int(x) for x in f.bins] != DGB_BINS):
                    raise ValueError(f'tally {name}: DelayedGroupBorn bins {list(f.bins)}')
    binary = info['openmc_binary']
    if binary['version'] != meta['openmc_version']:
        raise ValueError(f'run binary is OpenMC {binary["version"]}, statepoint '
                         f'{meta["openmc_version"]}')
    if meta['seed'] != spec['settings_additions']['seed']:
        raise ValueError('statepoint seed differs from the spec seed')
    for k in ('particles', 'batches', 'inactive'):
        if meta['n_' + k] != spec['settings_additions'][k]:
            raise ValueError(f'statepoint n_{k} differs from the spec')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    if reader and max(reader.values()) > 1e-12 * scale:
        raise ValueError(f'openmc and h5py statepoint readers disagree: {reader}')
    n_hist = meta['n_particles'] * meta['n_realizations'] * meta['generations_per_batch']
    arrays, born, bt_check = _arrays_from_raw(raw, spec, meta['k_combined'], n_hist)
    inj_rec = None
    if spec.get('inject_tallies'):      # TASK-20261207-02 E4a (opt-in): extra arrays only
        inj, inj_rec = inject_arrays(sp_path, spec['inject_tallies'])
        clash = sorted(set(inj) & set(arrays))
        if clash:
            raise ValueError(f'inject arrays collide with base arrays: {clash}')
        arrays.update(inj)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sp_rec is not None:
        sp_rec = _copy_source_points(run_dir, out_dir, sp_rec, spec['meshes'])
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, write_h5)
    try:
        mapping = B.statepoint_mapping_check(reread, raw, spec)
        mapping.update(p3_mapping_check(reread, raw, spec))
        if any(v != 0 for v in [*rt.values(), *mapping.values()]):
            raise ValueError(f'export checks failed: round trip {rt}, mapping {mapping}')
        axes = {stem: [AXIS_NAMES[a] for a in dst] for name, (stems, _, dst)
                in _export_maps(spec).items() if name in spec['tallies']
                for stem in stems.values()}
        for key in spec['born_meshes']:
            p = B._PREFIX[key]
            axes.update({f'{p}bt_birth_fraction': ['born_type', 'dest'],
                         f'{p}bt_transfer_nu_fission': ['born_type', 'dest', 'born'],
                         f'{p}bt_column_status': ['born_type', 'born'],
                         f'{p}bt_column_rel_error': ['born_type', 'born']})
        bank_cov = coverage if sp_rec is None else (coverage or sp_rec['final_bank']['coverage'])
        bank_delayed = (bank_cov['delayed_sites'] / bank_cov['n_sites']) if bank_cov else None
        manifest = {
            'artifact_schema_version': B.ARTIFACT_SCHEMA_VERSION, 'phase': PHASE,
            'task': B.TASK, 'kind': 'eigenvalue export', 'generation_date': P.now(),
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'statepoint_source_bank_coverage': coverage,
            'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / B.RUN_INFO),
                         'sha256': P.sha256(run_dir / B.RUN_INFO)},
            'run_memory': (json.loads((run_dir / 'run_memory.json').read_text())
                           if (run_dir / 'run_memory.json').is_file() else None),
            'run_inputs_sha256': info['inputs_sha256'],
            'spec': {'path': str(run_dir / B.SPEC), 'sha256': P.sha256(run_dir / B.SPEC)},
            'openmc_run_binary': binary, 'openmc_clone_at_run': info.get('openmc_clone_at_run'),
            'openmc_clone_at_export': clone_now, 'openmc_python_package': P.python_package(),
            'cross_sections': info['cross_sections'], 'omp_num_threads': info.get(
                'OMP_NUM_THREADS'),
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'deck_sha256_definition': spec['deck_sha256_definition'],
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_inactive',
                                             'n_realizations', 'seed')},
            'ifp_n_generation': int(B._settings_value(run_dir / 'settings.xml',
                                                      'ifp_n_generation')),
            'meshes': spec['meshes'], 'mesh_bin_order': B.FLAT_INDEX,
            'tallies': spec['tallies'], 'tally_memory': spec['tally_memory'],
            'score_semantics': spec['score_semantics'], 'units': dict(
                spec['units'], **{'bt_*': 'per total source neutron (base score units)',
                                  'bt_absorption_mom': 'absorptions x s^m per source neutron',
                                  'bt_transfer_nu_fission': 'neutrons produced in dest per '
                                  'type-t birth in born', 'bt_birth_fraction': 'fraction of '
                                  'all births (sum over type and dest = 1)'}),
            'normalization_basis': B.NORMALIZATION,
            'orientation': {'p2_arrays': 'as tools/tfm_b.py (moment, dest, born[, family])',
                            'axes': axes,
                            'born_type': '0 = prompt-born, 1..6 = born from delayed family i',
                            'openmc_flat_layout': 'first filter slowest, e.g. ((t*n + b)*n + '
                                                  'd)*6 + f for [DelayedGroupBorn, MeshBorn, '
                                                  'Mesh, DelayedGroup]'},
            'derived': {
                'bt_birth_fraction': 's^(i)_d = sum_{j,b} M_i^(j)[d,b] / sum(M), M_0 = '
                                     'nu-fission - sum_f delayed-nu-fission_f (prompt-born '
                                     'sites), M_i = delayed-nu-fission family i (stationarity: '
                                     'type-i births of the next generation are the type-i '
                                     'sites banked by this one)',
                'bt_transfer_nu_fission': 'G^(t) = M^(t) diag(1/s^(t)) (nu-fission per type-t '
                                          'birth) on columns with s^(t) > 0, 0 elsewhere',
                'bt_column_status': STATUS_CODES,
                'bt_column_rel_error': 'sqrt(sum_d std^2)/sum_d mean of the nu-fission '
                                       'column (no covariance); -1 where nothing tallied',
                'expected_histories': 's^(t)_b x n_particles x n_realizations'},
            'born_type': {key: born[key] for key in born},
            'source_bank_delayed_site_fraction': bank_delayed,
            'quick_values': {'k_combined': meta['k_combined'],
                             'delayed_born_birth_share': {k: born[k]['delayed_born_birth_share']
                                                          for k in born}},
            'statepoint_reader_cross_check': {'max_abs_diff': reader},
            'statepoint_mapping_check': {'max_abs_diff': mapping,
                                         'method': 'flat OpenMC layout rebuilt from the re-read '
                                                   'arrays with explicit index formulas'},
            'round_trip': rt, 'artifacts_sha256': digests, 'tool': _tool_record()}
        if spec.get('tally_set') == 'p3bt':      # opt-in keys only (TASK-20261121-03 P1a)
            manifest['tally_set'] = 'p3bt'
            manifest['bt_moment_sum_check'] = bt_check
        if spec.get('tally_set') in MS_TALLY_SETS:      # opt-in keys only (P1d)
            manifest['tally_set'] = spec['tally_set']
            manifest['ms'] = spec['ms']
            manifest['ms_moment_sum_check'] = bt_check
        if inj_rec is not None:           # TASK-20261207-02 E4a: opt-in key only
            manifest['inject_tallies'] = dict(inj_rec, block_card=spec['inject_tallies']['card'],
                                              set=spec['inject_tallies']['set'],
                                              tally_set_wd=spec['inject_tallies']['tally_set_wd'])
            if spec.get('wd_deck') is not None:
                manifest['wd_deck'] = spec['wd_deck']
        if sp_rec is not None:
            manifest['source_points'] = sp_rec['source_points']
            manifest['final_bank'] = sp_rec['final_bank']
            manifest['source_bank_delayed_site_fraction_source'] = sp_rec['final_bank']['file']
        text = B._dumps(manifest)
        finalize()
        P.write_atomic(out_dir / B.MANIFEST, text)
    finally:
        cleanup()
    return out_dir / B.MANIFEST


def _source_points_for_export(run_dir: Path, spec: dict, out_dir: Path) -> dict | None:
    """Opt-in source points of a run: the run record (run_memory.json source_points) and
    every file's sha256 now against it; None for a run without the opt-in."""
    sp_spec = spec.get('source_points')
    if not sp_spec:
        return None
    if (Path(out_dir) / SOURCE_POINTS_DIR).exists():
        raise FileExistsError(f'{Path(out_dir) / SOURCE_POINTS_DIR} exists; outputs are '
                              'append-only')
    mem = json.loads((run_dir / 'run_memory.json').read_text())
    rec = mem.get('source_points') or {}
    if rec.get('missing') or rec.get('expected') != sp_spec['files']:
        raise ValueError(f'{run_dir}: the run record lacks source points: {rec}')
    now = {n: P.sha256(run_dir / n) for n in sp_spec['files']}
    if now != rec['files_sha256']:
        raise ValueError(f'{run_dir}: source points differ from the run record')
    return {'spec': sp_spec, 'run_record': rec}


def _copy_source_points(run_dir: Path, out_dir: Path, sp: dict, meshes: dict) -> dict:
    """Copy the source points into out_dir/source_points/ (sha256 checked after the copy)
    and describe the final bank (the last file): its sha256, site count, delayed sites and
    coverage of the spec meshes."""
    import h5py
    d = Path(out_dir) / SOURCE_POINTS_DIR
    d.mkdir()
    files = {}
    for n, sha in sp['run_record']['files_sha256'].items():
        tmp = d / (n + '.partial')
        shutil.copyfile(run_dir / n, tmp)
        if P.sha256(tmp) != sha:
            tmp.unlink()
            raise ValueError(f'copy of {n} differs from the run record')
        tmp.replace(d / n)
        files[n] = sha
    last = sp['spec']['final_bank_file']
    with h5py.File(d / last, 'r') as f:
        bank = f['source_bank'][()]
    cov = B.source_bank_coverage(bank, meshes)
    return {'source_points': {'dir': SOURCE_POINTS_DIR, 'files_sha256': files,
                              'batches': sp['spec']['batches'],
                              'note': 'copies of the run directory\'s separate source points '
                                      '(sha256 equal to the run record)'},
            'final_bank': {'file': f'{SOURCE_POINTS_DIR}/{last}', 'sha256': files[last],
                           'batch': sp['spec']['final_bank_batch'], 'n_sites': int(len(bank)),
                           'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
                           'dtype_descr': str(bank.dtype.descr), 'coverage': cov,
                           'note': 'with separate source points the statepoint holds no '
                                   'source bank: this file is the final bank'}}


# =============================================================== numerics
# Pure numpy/scipy (tfm_b numerics); matrices (dest, born).

def moment_rows(arrays: dict, key: str) -> np.ndarray:
    """rows[m, i, d]: time-moment m rows (summed over all births) of type-i
    production in d: type 0 = total - delayed, type i = delayed family i
    (A: P2 nu_mom/del_mom; R1: P2 r1_mom + P3 r1_del_rowmom)."""
    if key == 'A':
        tot = arrays['nu_fission_mom_mean'].sum(axis=2)                    # (m, d)
        dl = arrays['delayed_nu_fission_mom_mean'].sum(axis=2)             # (m, d, f)
    elif key == 'R1':
        tot = arrays['r1_nu_fission_mom_mean'].sum(axis=2)
        dl = arrays['r1_delayed_nu_fission_rowmom_mean']
    else:
        raise ValueError(f'no born-type rows for mesh {key}')
    rows = np.empty((tot.shape[0], BORN_TYPES, tot.shape[1]))
    rows[:, 0] = tot - dl.sum(axis=2)
    rows[:, 1:] = dl.transpose(0, 2, 1)
    return rows


def grouped_operator(prod, s, groups) -> dict:
    """Multi-type generation operator of a grouping of the born types:
    K[g<-h][d, b] = sum_{j in h} sum_{i in g} prod[i, j, d, b] / s_h[b] on the
    states (g, d) with s_g[d] > 0, s_g = sum_{j in g} s^(j). Column status per
    (h, b) as STATUS_CODES; empty columns stay zero (see the module doc)."""
    ng, n = len(groups), s.shape[1]
    if [list(g) for g in groups] == GROUPINGS['family']:
        pg = prod
    else:
        pg = np.stack([np.stack([prod[np.ix_(gi, hj)].sum(axis=(0, 1)) for hj in groups])
                       for gi in groups])
    gmap = np.empty(BORN_TYPES, dtype=int)
    for g, members in enumerate(groups):
        gmap[members] = g
    sg = np.stack([s[m].sum(axis=0) for m in groups])
    act = sg > 0
    colsum = pg.sum(axis=(0, 2))                                            # (h, b)
    status = np.zeros((ng, n), dtype=np.int8)
    status[act & (colsum > 0)] = 1
    status[act & ~(colsum > 0)] = 2
    status[~act & (colsum > 0)] = 3
    idx = [np.flatnonzero(act[g]) for g in range(ng)]
    off = np.concatenate([[0], np.cumsum([len(i) for i in idx])]).astype(int)
    k = np.zeros((off[-1], off[-1]))
    for g in range(ng):
        for h in range(ng):
            k[off[g]:off[g + 1], off[h]:off[h + 1]] = (pg[g, h][np.ix_(idx[g], idx[h])]
                                                       / sg[h][idx[h]][None, :])
    return {'K': k, 'groups': [list(g) for g in groups], 'gmap': gmap, 'sg': sg, 'act': act,
            'idx': idx, 'off': off, 'status': status, 'n_states': int(off[-1])}


def resolved_parameters(op: dict, prod, rows) -> dict:
    """Perron pair of K; beta_eff and family betas (importance-weighted
    production of each birth type over the active columns), the importance
    ratio of family-i to prompt births, Lambda_TFM (type-resolved rows)."""
    ng, n = op['sg'].shape
    sv = np.concatenate([op['sg'][g][op['idx'][g]] for g in range(ng)])
    k, right, left = B.perron_pair(op['K'], v0=sv)
    psi = np.zeros((ng, n))
    for g in range(ng):
        psi[g][op['idx'][g]] = left[op['off'][g]:op['off'][g + 1]]
    cols = op['act'][op['gmap']]                                             # (j, b)
    p_rows = np.einsum('ijdb,jb->id', prod, cols.astype(float))             # (i, d)
    w = psi[op['gmap']]                                                      # (i, d)
    num = (w * p_rows).sum(axis=1)
    beta_i = num[1:] / num.sum()
    lam = float((w * rows[1]).sum() / (k * (w * rows[0]).sum()))
    mean_imp = num / p_rows.sum(axis=1)
    return {'k': k, 'n_states': op['n_states'], 'grouping': op['groups'],
            'k_over_sum_production_minus_1': float(k / prod.sum() - 1.0),
            'right_vs_birth_fraction_max_abs': float(np.max(np.abs(right - sv / sv.sum()))),
            'beta': float(beta_i.sum()), 'beta_by_family': beta_i.tolist(),
            'beta_family_fractions': (beta_i / beta_i.sum()).tolist(),
            'beta_unweighted': float(p_rows[1:].sum() / p_rows.sum()),
            'importance_ratio_family_over_prompt': (mean_imp[1:] / mean_imp[0]).tolist(),
            'importance_ratio_delayed_over_prompt': float(
                (num[1:].sum() / p_rows[1:].sum()) / mean_imp[0]),
            'lambda_s': lam,
            'column_status_counts': {str(c): int((op['status'] == c).sum()) for c in range(4)}}


def _ratio(a, b):
    return float(a) / float(b) if b else None


def resolved_mesh(arrays: dict, key: str, ifp_beta: float, ifp_lambda: float,
                  ifp_beta_i) -> dict:
    """Every grouping of one mesh ('blind' reproduces the P2 type-blind values)."""
    prod, s, _ = production_by_type(arrays, key)
    rows = moment_rows(arrays, key)
    out = {}
    for name, groups in GROUPINGS.items():
        q = resolved_parameters(grouped_operator(prod, s, groups), prod, rows)
        q['beta_over_IFP'] = q['beta'] / ifp_beta
        q['lambda_over_IFP'] = q['lambda_s'] / ifp_lambda
        q['beta_by_family_over_IFP'] = [_ratio(a, b) for a, b in
                                        zip(q['beta_by_family'], ifp_beta_i)]
        out[name] = q
    out['production_per_birth_by_type'] = (prod.sum(axis=(0, 2)).sum(axis=1)
                                           / s.sum(axis=1)).tolist()
    return out


def self_test() -> dict:
    """Closed forms (one bin, 7 types): K recovered from M = G diag(sigma) with
    sigma the right Perron vector of G; beta = sum_{i>=1} psi_i sigma_i /
    psi.sigma vs a dense eigensolve; pooling exact when the delayed-born
    columns coincide; one type = unweighted delayed fraction when all columns
    coincide."""
    import scipy.linalg
    rng = np.random.default_rng(12345)
    res = {}

    def one(gm, rows=None):
        w, vl, vr = scipy.linalg.eig(gm, left=True, right=True)
        i = int(np.argmax(w.real))
        sig, psi = np.abs(vr[:, i].real), np.abs(vl[:, i].real)
        sig /= sig.sum()
        prod = (gm * sig[None, :])[:, :, None, None]
        s = prod.sum(axis=(1, 3))
        s = s / s.sum()
        rows = np.ones((3, BORN_TYPES, 1)) if rows is None else rows
        out = {name: resolved_parameters(grouped_operator(prod, s, g), prod, rows)
               for name, g in GROUPINGS.items()}
        return out, sig, psi, float(w[i].real)
    gm = rng.uniform(0.0, 1.0, (BORN_TYPES, BORN_TYPES))
    gm[0] *= 100.0
    out, sig, psi, kk = one(gm)
    beta_ref = float((psi[1:] * sig[1:]).sum() / (psi * sig).sum())
    res['family_beta_vs_dense'] = abs(out['family']['beta'] / beta_ref - 1)
    res['family_k_vs_dense'] = abs(out['family']['k'] / kk - 1)
    gm2 = gm.copy()
    gm2[:, 2:] = gm2[:, [1]]
    out2, sig2, psi2, _ = one(gm2)
    res['pooled_vs_family_identical_delayed_columns'] = abs(out2['pooled']['beta']
                                                            / out2['family']['beta'] - 1)
    gm3 = np.repeat(gm[:, [0]], BORN_TYPES, axis=1)
    out3, sig3, _, _ = one(gm3)
    res['blind_vs_unweighted_identical_columns'] = abs(out3['blind']['beta']
                                                       / float(sig3[1:].sum()) - 1)
    res['family_vs_unweighted_identical_columns'] = abs(out3['family']['beta']
                                                        / float(sig3[1:].sum()) - 1)
    ok = all(v < 1e-10 for v in res.values())
    if not ok:
        raise AssertionError(f'tfm_b_p3 self-test failed: {res}')
    return {'summary': {'pass': ok, 'max_rel_error': max(res.values())}, 'checks': res}


# -------------------------------------------------------------- analyze

def replica_record(arrays: dict, manifest: dict) -> dict:
    """tfm_b.replica_quantities (type-blind P2 quantities) + type-resolved."""
    rec = B.replica_quantities(arrays, manifest)
    for q in rec['meshes'].values():
        q.pop('_R_elem', None)
    fam = np.asarray(arrays['ifp_beta_num_by_family_mean'], dtype=float)
    rec['beta_IFP_by_family'] = (rec['beta_IFP'] * fam / fam.sum()).tolist()
    rec['resolved'] = {key: resolved_mesh(arrays, key, rec['beta_IFP'], rec['lambda_IFP_s'],
                                          rec['beta_IFP_by_family'])
                       for key in manifest['born_type']}
    rec['column_statistics'] = {key: manifest['born_type'][key]['column_statistics']
                                for key in manifest['born_type']}
    for key, r in rec['resolved'].items():
        blind = rec['meshes'][key]
        r['blind_vs_P2_typeblind_beta_rel'] = r['blind']['beta'] / blind[
            'beta_TFM_typeblind'] - 1.0
        r['blind_vs_P2_lambda_rel'] = r['blind']['lambda_s'] / blind['lambda_TFM_s'] - 1
    return rec


def _variants(recs):
    return sorted({(key, v) for r in recs for key, d in r['resolved'].items() for v in d
                   if isinstance(d[v], dict) and 'beta' in d[v]})


def aggregate_p3(recs: list) -> dict:
    agg = B.aggregate_replicas(recs)
    agg['beta_IFP_by_family'] = [B.aggregate([r['beta_IFP_by_family'][i] for r in recs])
                                 for i in range(NF)]
    res = {}
    for key, v in _variants(recs):
        have = [r['resolved'][key][v] for r in recs]
        d = {q: B.aggregate([h[q] for h in have]) for q in
             ('beta', 'lambda_s', 'k', 'beta_over_IFP', 'lambda_over_IFP',
              'importance_ratio_delayed_over_prompt', 'beta_unweighted')}
        d['beta_by_family'] = [B.aggregate([h['beta_by_family'][i] for h in have])
                               for i in range(NF)]
        d['importance_ratio_family_over_prompt'] = [B.aggregate(
            [h['importance_ratio_family_over_prompt'][i] for h in have]) for i in range(NF)]
        d['beta_minus_IFP'] = B.aggregate([h['beta'] - r['beta_IFP']
                                           for h, r in zip(have, recs)])
        d['lambda_minus_blind_s'] = B.aggregate([h['lambda_s'] - r['meshes'][key]['lambda_TFM_s']
                                                 for h, r in zip(have, recs)])
        res.setdefault(key, {})[v] = d
    for key in res:
        res[key]['production_per_birth_by_type'] = [B.aggregate(
            [r['resolved'][key]['production_per_birth_by_type'][t] for r in recs])
            for t in range(BORN_TYPES)]
        res[key]['column_statistics'] = {t: {q: B.aggregate(
            [r['column_statistics'][key][t][q] for r in recs]) for q in
            ('expected_histories', 'n_sampled', 'n_empty', 'birth_share_in_empty_columns',
             'production_per_birth', 'total_production_rel_error_no_cov',
             'column_rel_error_birth_weighted_median')} for t in map(str, range(BORN_TYPES))}
    agg['resolved'] = res
    return agg


def gate_g6(recs, agg, primary, gate_mesh, variant='pooled') -> dict:
    """G6 (P3 primary; owner decision 2026-10-02): pooled replicas,
    |mean beta_TFM,resolved - mean beta_IFP| <= 2 sqrt(se1^2 + se2^2) (replica
    means, standard errors). Diagnostics: the seed-primary test (sd = replica
    sample std, the pre-decision rule), paired differences, every mesh/variant,
    families, Lambda."""
    a = agg['resolved'][gate_mesh][variant]['beta']
    ai = agg['beta_IFP']
    sd_t = B._sd(a, 'beta_TFM resolved')
    sd_i = B._sd(ai, 'beta_IFP')
    t = B.two_sigma_test(a['mean'], ai['mean'], a['se'], ai['se'])
    bt, bi = primary['resolved'][gate_mesh][variant]['beta'], primary['beta_IFP']
    tp = B.two_sigma_test(bt, bi, sd_t, sd_i)
    g = {'mesh': gate_mesh, 'variant': variant, 'value': a['mean'], 'se': a['se'],
         'reference': ai['mean'], 'reference_se': ai['se'],
         'difference': t['difference'], 'sigma': t['sigma'], 'z': t['z'],
         'relative_difference': a['mean'] / ai['mean'] - 1.0, 'n_replicas': a['n'],
         'pass': t['pass'],
         'criterion': f'|mean beta_TFM,resolved({gate_mesh}, {variant}) - mean beta_IFP| <= '
                      f'2 sqrt(se_TFM^2 + se_IFP^2) over R = {len(recs)} replicas (replica '
                      'means, se = sd/sqrt(R))',
         'decision': B.G6_DECISION,
         'primary_seed_diagnostic': {
             'seed': primary['seed'], 'value': bt, 'reference': bi,
             'difference': tp['difference'], 'sigma': tp['sigma'], 'z': tp['z'],
             'relative_difference': bt / bi - 1.0, 'sd_TFM': sd_t, 'sd_IFP': sd_i,
             'pass': tp['pass'],
             'criterion': f'|beta_TFM,resolved({gate_mesh}, {variant}) - beta_IFP| <= 2 '
                          f'sqrt(sd_TFM^2 + sd_IFP^2) on seed {primary["seed"]}; sd = replica '
                          f'sample std (R = {len(recs)}) (G6 rule before 2026-10-02)'}}
    diag = {}
    for key, v in _variants(recs):
        a = agg['resolved'][key][v]
        pm = B.two_sigma_test(a['beta']['mean'], agg['beta_IFP']['mean'], a['beta']['se'],
                              agg['beta_IFP']['se'])
        pd = a['beta_minus_IFP']
        prim = B.two_sigma_test(primary['resolved'][key][v]['beta'], bi, a['beta']['sd'], sd_i)
        diag[f'{key}/{v}'] = {
            'primary_seed': {'value': primary['resolved'][key][v]['beta'], 'z': prim['z'],
                             'pass': prim['pass']},
            'replica_mean': {'value': a['beta']['mean'], 'se': a['beta']['se'],
                             'reference': agg['beta_IFP']['mean'],
                             'reference_se': agg['beta_IFP']['se'], 'z': pm['z'],
                             'relative_difference': a['beta']['mean'] / agg['beta_IFP']['mean']
                             - 1.0, 'pass': pm['pass']},
            'paired': {'mean': pd.get('mean'), 'se': pd.get('se'),
                       'z': pd['mean'] / pd['se'] if pd.get('se') else None}}
    g['diagnostics'] = diag
    blind = agg['meshes'][gate_mesh]['beta_TFM_typeblind']
    g['typeblind_same_runs'] = {
        'replica_mean': blind['mean'], 'se': blind['se'],
        'relative_to_IFP': blind['mean'] / agg['beta_IFP']['mean'] - 1.0,
        'primary_seed': primary['meshes'][gate_mesh]['beta_TFM_typeblind']}
    fam = agg['resolved'][gate_mesh][variant]['beta_by_family']
    g['families'] = [{'family': i + 1, 'beta_TFM_mean': fam[i]['mean'], 'beta_TFM_se': fam[i]['se'],
                      'beta_IFP_mean': agg['beta_IFP_by_family'][i]['mean'],
                      'beta_IFP_se': agg['beta_IFP_by_family'][i]['se'],
                      'ratio': _ratio(fam[i]['mean'], agg['beta_IFP_by_family'][i]['mean']),
                      'z': B.two_sigma_test(fam[i]['mean'], agg['beta_IFP_by_family'][i]['mean'],
                                            fam[i]['se'], agg['beta_IFP_by_family'][i]['se'])['z']}
                     for i in range(NF)]
    pd = g['primary_seed_diagnostic']
    g['explanation'] = (
        ('PASS: ' if g['pass'] else 'FAIL: ') + f'type-resolved beta_TFM = {g["value"]:.6f} +- '
        f'{g["se"]:.6f} vs IFP {g["reference"]:.6f} +- {g["reference_se"]:.6f} (replica means '
        f'+- se, R = {len(recs)}; {g["relative_difference"]:+.2%}, z = '
        f'{B._fmt(g["z"], "{:.2f}")}); seed-{pd["seed"]} diagnostic {pd["value"]:.6f} vs '
        f'{pd["reference"]:.6f} ({pd["relative_difference"]:+.2%}, z = '
        f'{B._fmt(pd["z"], "{:.2f}")}); type-blind on the same runs '
        f'{blind["mean"] / agg["beta_IFP"]["mean"] - 1:+.2%} (replica means). Not tuned.')
    return g


def gate_g2(recs, primary, gate_mesh, variant='pooled') -> dict:
    """G2 (owner decision 2026-10-02; governing verdict): alpha_TFM,PK = (rho -
    beta_eff,TFM)/Lambda_TFM with the type-resolved beta_eff and Lambda_TFM
    ('pooled' grouping, gate mesh), rho = 1 - 1/k_combined, vs alpha_PK(IFP) =
    (rho - beta_IFP)/Lambda_IFP on the pooled replicas (tfm_b.alpha_pk_tfm_test).
    Diagnostics: the other meshes, the type-blind P2 definition and the
    elementwise-exponential renewal root (pole limitation)."""
    def test(key, blind=False):
        if blind:
            return B.alpha_pk_tfm_test(recs, lambda r: r['meshes'][key]['beta_TFM_typeblind'],
                                       lambda r: r['meshes'][key]['lambda_TFM_s'],
                                       primary['seed'])
        return B.alpha_pk_tfm_test(recs, lambda r: r['resolved'][key][variant]['beta'],
                                   lambda r: r['resolved'][key][variant]['lambda_s'],
                                   primary['seed'])

    g = test(gate_mesh)
    g.update(mesh=gate_mesh, variant=variant,
             criterion=(f'|mean alpha_TFM,PK({gate_mesh}, {variant}) - mean alpha_PK(IFP)| <= 2 '
                        f'sqrt(se_TFM^2 + se_IFP^2) over R = {len(recs)} replicas; '
                        'alpha_TFM,PK = (rho - beta_eff,TFM)/Lambda_TFM (type-resolved), '
                        'alpha_PK(IFP) = (rho - beta_IFP)/Lambda_IFP, rho = 1 - 1/k_combined per '
                        'replica'),
             decision=B.G2_DECISION,
             status='governing G2 verdict (supersedes the P2 type-blind value)',
             lambda_note=('Lambda_TFM is the type-resolved Lambda of the same grouping; the '
                          'type-blind Lambda_TFM differs by ~1e-6 relative (lambda_check)'))
    keys = sorted({k for r in recs for k in r['resolved']})
    g['other_meshes'] = {k: test(k) for k in keys if k != gate_mesh}
    g['typeblind_P2_definition'] = {k: test(k, blind=True) for k in keys}
    rr = {}
    for k in keys:
        al = primary['meshes'][k]['prompt_alpha']
        rr[k] = {'alpha_TFM_renewal_root_per_s': al.get('alpha_per_s'),
                 'alpha_linearized_per_s': al.get('alpha_linearized_per_s'),
                 'T_max_s': al.get('T_max_s'), 'pole_per_s': al.get('pole_per_s'),
                 'root_extended_bracket_per_s': al.get('root_extended_bracket_per_s'),
                 'pole_pinned': al.get('pole_pinned'), 'reason': al.get('reason')}
    g['renewal_root_diagnostic'] = {
        'diagnostic_only': True, 'seed': primary['seed'], 'per_mesh': rr,
        'note': ('elementwise-exponential renewal root of the prompt operator (the G2 '
                 'definition before 2026-10-02): the slowest element bounds the dominant '
                 'eigenvalue of that model from below (pole -1/max T_p), so on fine meshes '
                 'the prompt mode near alpha_PK lies beyond the pole and no root exists')}
    pb = g['typeblind_P2_definition'][gate_mesh]
    g['explanation'] = (
        ('PASS' if g['pass'] else 'FAIL') + f': alpha_TFM,PK({gate_mesh}, type-resolved) = '
        f'{g["value"]:.2f} +- {g["se"]:.2f} 1/s vs alpha_PK(IFP) = {g["reference"]:.2f} +- '
        f'{g["reference_se"]:.2f} 1/s (replica means +- se; {g["relative_difference"]:+.2%}, '
        f'z = {B._fmt(g["z"], "{:.2f}")}); type-blind P2 definition {pb["value"]:.2f} 1/s '
        f'(z = {B._fmt(pb["z"], "{:.2f}")}).')
    return g


def lambda_check(agg, primary, gate_mesh, variant='pooled') -> dict:
    """Lambda_TFM with the type-resolved importance vs type-blind (P2 definition)
    and vs IFP (G1 criterion re-evaluated; diagnostic in P3)."""
    a = agg['resolved'][gate_mesh][variant]
    lr, lb = primary['resolved'][gate_mesh][variant]['lambda_s'], primary['meshes'][gate_mesh][
        'lambda_TFM_s']
    li = primary['lambda_IFP_s']
    t = B.two_sigma_test(lr, li, B._sd(a['lambda_s'], 'Lambda'), B._sd(agg['lambda_IFP_s'], 'L'))
    pd = a['lambda_minus_blind_s']
    return {'mesh': gate_mesh, 'variant': variant, 'resolved_s': lr, 'blind_s': lb, 'IFP_s': li,
            'resolved_over_blind_minus_1': lr / lb - 1.0, 'resolved_over_IFP_minus_1': lr / li - 1,
            'vs_IFP_z': t['z'], 'vs_IFP_pass_2sigma': t['pass'],
            'paired_resolved_minus_blind': {'mean': pd.get('mean'), 'se': pd.get('se')},
            'replica_mean_resolved_s': a['lambda_s']['mean'],
            'replica_mean_blind_s': agg['meshes'][gate_mesh]['lambda_TFM_s']['mean']}


def analysis_markdown(recs, agg, gts, gate_mesh) -> str:
    f = B._fmt
    v = 'pooled'
    L = ['# TFM-B P3 type-resolved analysis (tools/tfm_b_p3.py analyze)', '',
         f'Gate mesh {gate_mesh}; G6 grouping {v} (prompt-born / delayed-born pooled).',
         '', '| seed | k_comb | beta_IFP | beta_TFM blind | beta_TFM resolved (pooled) | '
         'beta_TFM resolved (family) | Lambda_TFM blind [s] | Lambda_TFM resolved [s] | '
         'Lambda_IFP [s] |', '|' + '---|' * 9]
    for r in recs:
        q, rr = r['meshes'][gate_mesh], r['resolved'][gate_mesh]
        L.append(f'| {r["seed"]} | {f(r["k_combined"], "{:.5f}")} | {f(r["beta_IFP"], "{:.6f}")} | '
                 f'{f(q["beta_TFM_typeblind"], "{:.6f}")} | {f(rr[v]["beta"], "{:.6f}")} | '
                 f'{f(rr["family"]["beta"], "{:.6f}")} | {f(q["lambda_TFM_s"], "{:.5e}")} | '
                 f'{f(rr[v]["lambda_s"], "{:.5e}")} | {f(r["lambda_IFP_s"], "{:.5e}")} |')
    L += ['', f'Per-family resolved beta_i ({gate_mesh}, {v}) vs IFP family split:', '',
          '| seed | ' + ' | '.join(f'b{i + 1} TFM / IFP' for i in range(NF)) + ' |',
          '|' + '---|' * (NF + 1)]
    for r in recs:
        bi, ii = r['resolved'][gate_mesh][v]['beta_by_family'], r['beta_IFP_by_family']
        L.append(f'| {r["seed"]} | ' + ' | '.join(f'{bi[i]:.3e} / {ii[i]:.3e}' for i in range(NF))
                 + ' |')
    g6 = gts['G6']
    L += ['', f'**G6**: {g6["explanation"]}', '', '| variant | primary z | replica-mean rel | '
          'replica-mean z | paired z |', '|---|---|---|---|---|']
    for name, d in g6['diagnostics'].items():
        L.append(f'| {name} | {f(d["primary_seed"]["z"], "{:.2f}")} | '
                 f'{f(d["replica_mean"]["relative_difference"], "{:+.3%}")} | '
                 f'{f(d["replica_mean"]["z"], "{:.2f}")} | {f(d["paired"]["z"], "{:.2f}")} |')
    g2 = gts['G2']
    L += ['', f'**G2**: {g2["explanation"]}', '', '| mesh | definition | alpha_TFM,PK [1/s] | se | '
          'alpha_PK(IFP) [1/s] | se | z | result |', '|---|---|---|---|---|---|---|---|']
    rows = [(gate_mesh, 'type-resolved (gate)', g2)]
    rows += [(k, 'type-resolved', d) for k, d in g2['other_meshes'].items()]
    rows += [(k, 'type-blind (P2)', d) for k, d in g2['typeblind_P2_definition'].items()]
    for key, name, d in rows:
        L.append(f'| {key} | {name} | {f(d["value"], "{:.2f}")} | {f(d["se"], "{:.2f}")} | '
                 f'{f(d["reference"], "{:.2f}")} | {f(d["reference_se"], "{:.2f}")} | '
                 f'{f(d["z"], "{:.2f}")} | {f(d["pass"])} |')
    lc = gts['lambda_check']
    L += ['', f'Lambda_TFM({gate_mesh}) resolved/blind - 1 = {lc["resolved_over_blind_minus_1"]:+.3e} '
          f'(primary seed); resolved/IFP - 1 = {lc["resolved_over_IFP_minus_1"]:+.3%}, z = '
          f'{f(lc["vs_IFP_z"], "{:.2f}")}.', '', 'Delayed-born column statistics (replica means):',
          '', '| mesh | type | expected histories | sampled cols | empty cols | births in empty '
          'cols | production/birth | total rel err |', '|---|---|---|---|---|---|---|---|']
    for key, d in agg['resolved'].items():
        for t, c in d['column_statistics'].items():
            L.append(f'| {key} | {t} | {f(c["expected_histories"].get("mean"), "{:.0f}")} | '
                     f'{f(c["n_sampled"].get("mean"), "{:.0f}")} | '
                     f'{f(c["n_empty"].get("mean"), "{:.0f}")} | '
                     f'{f(c["birth_share_in_empty_columns"].get("mean"), "{:.3f}")} | '
                     f'{f(c["production_per_birth"].get("mean"), "{:.4f}")} | '
                     f'{f(c["total_production_rel_error_no_cov"].get("mean"), "{:.4f}")} |')
    return '\n'.join(L) + '\n'


def _run_info_of(man: dict) -> dict:
    """A replica's run_info, read under the home directory (backlog:652)."""
    return json.loads(Path(man['run_info']['path']).expanduser().read_text())


def analyze(exports, out_dir, primary_seed=1, neutrality_manifest=None, p2_gates=None) -> Path:
    """Per-replica type-blind (tfm_b) and type-resolved quantities, aggregates,
    G6, G2 and the Lambda check -> analysis.json (last), analysis.md, gates.json."""
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, OUT_ANALYSIS)
    st = self_test()
    recs, mans = [], []
    for e in exports:
        arrays, man = B.load_export(e)
        if man.get('phase') != PHASE:
            raise ValueError(f'{e} is not a {PHASE} export')
        man['_export_dir'] = str(Path(e).resolve())
        rec = replica_record(arrays, man)
        rec['export_manifest_sha256'] = P.sha256(Path(e) / B.MANIFEST)
        recs.append(rec)
        mans.append(man)
        del arrays
    seeds = [r['seed'] for r in recs]
    if len(set(seeds)) != len(seeds) or primary_seed not in seeds:
        raise ValueError(f'replicas need distinct seeds including {primary_seed}: {seeds}')
    order = np.argsort(seeds)
    recs, mans = [recs[i] for i in order], [mans[i] for i in order]
    primary = recs[[r['seed'] for r in recs].index(primary_seed)]
    agg = aggregate_p3(recs)
    gate_mesh = 'R1' if all('R1' in r['resolved'] for r in recs) else 'A'
    run_infos = [_run_info_of(m) for m in mans]
    gts = {'G6': gate_g6(recs, agg, primary, gate_mesh),
           'G2': gate_g2(recs, primary, gate_mesh),
           'lambda_check': lambda_check(agg, primary, gate_mesh),
           'neutrality': B.neutrality_evidence(neutrality_manifest, run_infos)}
    if p2_gates:
        p2 = json.loads(Path(p2_gates).read_text())
        gts['p2_reference'] = {'path': str(Path(p2_gates).resolve()), 'sha256': P.sha256(p2_gates),
                               'G5_per_mesh': p2['G5']['per_mesh'],
                               'G1_value_s': p2['G1']['value'], 'G1_reference_s': p2['G1'][
                                   'reference']}
    gts['summary'] = {'G6': gts['G6']['pass'], 'G2': gts['G2']['pass'],
                      'neutrality': gts['neutrality']['pass'],
                      'lambda_resolved_vs_IFP_2sigma': gts['lambda_check']['vs_IFP_pass_2sigma']}
    result = {'artifact_schema_version': B.ARTIFACT_SCHEMA_VERSION, 'phase': PHASE,
              'task': B.TASK, 'kind': 'analysis', 'generation_date': P.now(),
              'exports': [{'dir': m['_export_dir'], 'seed': r['seed'],
                           'manifest_sha256': r['export_manifest_sha256'],
                           'statepoint_sha256': r['statepoint_sha256']}
                          for m, r in zip(mans, recs)],
              'primary_seed': primary_seed, 'gate_mesh': gate_mesh, 'self_test': st['summary'],
              'replicas': recs, 'aggregates': agg, 'gates_summary': gts['summary'],
              'definitions': {
                  'beta_TFM_resolved': 'sum_{i>=1} psi^(g(i)).P^(i) / sum_i psi^(g(i)).P^(i); '
                                       'psi left Perron vector of the grouped K; P^(i) type-i '
                                       'production rows over the active columns',
                  'beta_TFM_typeblind': 'tools/tfm_b.py (P2): psi.rowsum(D)/psi.rowsum(M0)',
                  'lambda_TFM_resolved': 'sum_i psi^(g(i)).R1^(i) / (k sum_i psi^(g(i)).R0^(i))',
                  'groupings': GROUPINGS,
                  'empty_columns': 'kept at zero (unbiased per-column estimate; see the '
                                   'tools/tfm_b_p3.py module doc)',
                  'importance_ratio': '(psi.P^(i)/sum P^(i)) / (psi.P^(0)/sum P^(0)): mean '
                                      'importance of a family-i birth over a prompt birth',
                  'beta_IFP_by_family': 'beta_IFP x ifp-beta-numerator_i / sum_i (tally 7)',
                  'sigma': 'replica sample std (ddof = 1) = single-run sigma; se = sd/sqrt(R)'},
              'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / 'gates.json', B._dumps(gts))
    P.write_atomic(out_dir / 'analysis.md', analysis_markdown(recs, agg, gts, gate_mesh))
    P.write_atomic(out_dir / 'analysis.json', B._dumps(result))
    return out_dir / 'analysis.json'


# --------------------------------------------------------- pk transient

def resolved_kinetics(arrays: dict, key: str, grouping='pooled') -> dict:
    """Type-resolved TFM kinetics embedded in the tfm_b.kinetics_operator form
    on the grouped states (raw columns): prompt rows g0p[(g(0), d), (h, b)] =
    sum_{j in h} prod[0, j, d, b]/s_h[b] with the type-blind elementwise prompt
    mean time T_p[d, b] (P2 moments; time moments are not born-type resolved),
    delayed rows gd_i[(g(i), d), (h, b)] = sum_{j in h} prod[i, j, d, b]/s_h[b].
    'blind' reproduces tfm_b.mesh_kinetics (prompt = nu - delayed instead of the
    prompt-nu-fission score). Returns the mesh_kinetics-style dict."""
    prod, s, _ = production_by_type(arrays, key)
    op = grouped_operator(prod, s, GROUPINGS[grouping])
    q = resolved_parameters(op, prod, moment_rows(arrays, key))
    mp = (B.mesh_operators(arrays, key))['Mp']
    tp, _ = B.elementwise_mean_time(mp[1], mp[0])                           # (d, b)
    n_st, off, idx, groups, gmap = op['n_states'], op['off'], op['idx'], op['groups'], op['gmap']
    g0p, tt, gd = np.zeros((n_st, n_st)), np.ones((n_st, n_st)), np.zeros((NF, n_st, n_st))
    for h, members in enumerate(groups):
        cols, b, den = slice(off[h], off[h + 1]), idx[h], op['sg'][h][idx[h]][None, :]
        for i in range(BORN_TYPES):
            g = gmap[i]
            blk = prod[i, members].sum(axis=0)[np.ix_(idx[g], b)] / den
            rows = slice(off[g], off[g + 1])
            if i == 0:
                g0p[rows, cols] = blk
                tt[rows, cols] = tp[np.ix_(idx[g], b)]
            else:
                gd[i - 1][rows, cols] = blk
    kop = B.kinetics_operator(g0p, tt, gd, arrays['decay_constant_per_s'])
    return {'op': kop, 'k_TFM': q['k'], 'k_kin': kop['k_kin'], 'lambda_TFM_s': q['lambda_s'],
            'beta_TFM_i': np.asarray(q['beta_by_family']), 'beta_TFM': q['beta'],
            'n_active': n_st, 'grouping': grouping}


def _time_case(mk, ifp, rho, t_end):
    """P2 time-domain protocol (Richardson of h and h/2) for one model."""
    t_out = np.concatenate([[0.0], np.logspace(-6, math.log10(t_end), 240)])
    t1 = B.integrate_tfm(mk['op'], rho, t_out, h0=1e-8, growth=1.01, h_max=t_end / 5000.0)
    t2 = B.integrate_tfm(mk['op'], rho, t_out, h0=5e-9, growth=1.005, h_max=t_end / 10000.0)
    p = (4 * t2['P'] - t1['P']) / 3
    pkt = B.pk_time(rho, mk['lambda_TFM_s'], mk['beta_TFM_i'], ifp['lam'], t_out)['n']
    pki = B.pk_time(rho, ifp['lambda_s'], ifp['beta_i'], ifp['lam'], t_out)['n']
    late = t_out >= 1e-3

    def md(a, b, sel):
        rd = (a[sel] - b[sel]) / np.abs(b[sel])
        i = int(np.argmax(np.abs(rd)))
        return {'max_abs_rel': float(abs(rd[i])), 'signed_at_max': float(rd[i]),
                't_at_max_s': float(t_out[sel][i]), 'at_t_end': float(rd[-1])}
    every = np.ones_like(late)
    rec = {'P_t_end': {'TFM_matrix': float(p[-1]), 'PK_TFM_params': float(pkt[-1]),
                       'PK_IFP': float(pki[-1])},
           'integrator': {'n_steps': t1['n_steps'], 'richardson_correction_max_rel': float(
               np.max(np.abs(p / t2['P'] - 1)))},
           'differences': {'TFM_vs_PK_TFM [spatial/kernel + model form]': md(p, pkt, every),
                           'TFM_vs_PK_IFP [total]': md(p, pki, every),
                           'TFM_vs_PK_IFP late': md(p, pki, late),
                           'PK_TFM_vs_PK_IFP [parameters]': md(pkt, pki, every)}}
    if mk['n_active'] <= 60:
        ex = B.exact_tfm(mk['op'], rho, t_out[::24])
        rec['integrator']['vs_matrix_exponential_max_rel'] = float(np.max(np.abs(
            p[::24] / ex['P'] - 1)))
    return rec, {'t': t_out, 'P_TFM': p, 'n_PK_TFM': pkt, 'n_PK_IFP': pki}


def pk_transient(export_dir, replica_dirs, out_dir, meshes=P2_MESHES,
                 steps_dollars=(-1, -0.5, 0.1, 0.3, 0.5, 0.8, 1.2, 2, 3),
                 time_cases=((0.5, 10.0), (2.0, 0.1)), p2_pk=None,
                 time_domain_meshes=('A',), *, npz_uncompressed=False) -> Path:
    """P2 pk-transient comparison re-run on the P3 exports with the type-blind
    TFM model (before, tfm_b.mesh_kinetics) and the type-resolved pooled model
    (after): inhour roots for the steps (rho = dollars x beta_IFP) with replica
    bands on every mesh, time-domain P(t) on time_domain_meshes only (default
    A: the Richardson integration of the refined R1 resolved operator, 1254
    states, costs > 35 min and P2 showed the time-domain differences are the
    inhour-root differences compounded), and the change of TFM vs PK(IFP).
    npz_uncompressed=True writes pk_transient_curves.npz with np.savez (stored
    members, as the gateway's numeric-output rule takes) and records
    curves.compressed false; the default (deflated, no such key) is unchanged."""
    if not set(time_domain_meshes) <= set(meshes):
        raise ValueError(f'time-domain meshes {time_domain_meshes} not among {meshes}')
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, OUT_PK)
    st, st3 = B.self_test(), self_test()
    arrays, man = B.load_export(export_dir)
    ifp = B.ifp_params(arrays)
    rhos = [float(d) * ifp['beta'] for d in steps_dollars]
    models = {key: {'blind': B.mesh_kinetics(arrays, key),
                    'resolved': resolved_kinetics(arrays, key),
                    'blind_embedding': resolved_kinetics(arrays, key, 'blind')}
              for key in meshes}
    del arrays
    reps = []
    for e in replica_dirs:
        a2, m2 = B.load_export(e)
        reps.append((int(m2['statepoint_metadata']['seed']), B.ifp_params(a2),
                     {key: {'blind': B.mesh_kinetics(a2, key),
                            'resolved': resolved_kinetics(a2, key)} for key in meshes}))
        del a2
    reps.sort(key=lambda x: x[0])
    res = {'artifact_schema_version': B.ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': B.TASK,
           'kind': 'pk transient (type-blind vs type-resolved)', 'generation_date': P.now(),
           'export': {'dir': str(Path(export_dir).resolve()),
                      'manifest_sha256': P.sha256(Path(export_dir) / B.MANIFEST),
                      'seed': man['statepoint_metadata']['seed']},
           'replicas': [{'seed': s} for s, _, _ in reps],
           'self_test': {'tfm_b': st['summary'], 'tfm_b_p3': st3['summary']},
           'ifp_parameters': {k: ifp[k] for k in ('k_combined', 'lambda_s', 'beta',
                                                   'family_fractions', 'lam')},
           'steps_dollars_IFP': list(steps_dollars), 'steps_rho': rhos,
           'models': {'blind': 'tfm_b.mesh_kinetics (P2 type-blind operator)',
                      'resolved': 'resolved_kinetics(grouping=pooled): prompt-born / '
                                  'delayed-born states, raw columns; prompt time kernel '
                                  'elementwise exponential with the type-blind T_p',
                      'PK_TFM_params': 'PK with the model\'s own (beta_i, Lambda)',
                      'PK_IFP': 'PK with IFP beta, family split and Lambda'},
           'time_domain_meshes': list(time_domain_meshes),
           'time_domain_skipped': {
               key: 'skipped for compute cost (owner: no compute beyond what the gates need): '
                    'the Richardson h, h/2 integration of the refined operator is the '
                    'dominant cost; P2 showed the time-domain differences are the inhour '
                    'root differences compounded, and the inhour comparison (all steps, '
                    'replica bands) is reported on this mesh'
               for key in meshes if key not in time_domain_meshes},
           'meshes': {}}
    curves = {}
    for key in meshes:
        mrec = {'models': {}, 'inhour': [], 'time_domain': []}
        for name, mk in models[key].items():
            mrec['models'][name] = {'n_states': mk['n_active'], 'k_TFM': mk['k_TFM'],
                                    'k_kin': mk['k_kin'], 'lambda_TFM_s': mk['lambda_TFM_s'],
                                    'beta_TFM': mk['beta_TFM'],
                                    'beta_TFM_over_IFP': mk['beta_TFM'] / ifp['beta']}
        for dol, rho in zip(steps_dollars, rhos):
            r = {'dollars_IFP': dol, 'rho': rho}
            for name in ('blind', 'resolved'):
                r[name] = B.inhour_models(models[key][name], ifp, rho)
                band = [B.inhour_models(m[key][name], i2, rho) for _, i2, m in reps]
                if band:
                    r[name]['replica_band'] = {
                        m: B.aggregate([b['relative_differences'][m] for b in band])
                        for m in r[name]['relative_differences']}
            r['blind_embedding_vs_tfm_b_root_rel'] = B._rel(
                B.inhour_tfm(models[key]['blind_embedding']['op'], rho),
                r['blind']['s_per_s']['TFM_matrix'])
            tot = 'TFM_vs_PK_IFP [total]'
            before, after = (r['blind']['relative_differences'][tot],
                             r['resolved']['relative_differences'][tot])
            r['change_TFM_vs_PK_IFP'] = {'before_blind': before, 'after_resolved': after,
                                         'abs_reduction': abs(before) - abs(after)}
            mrec['inhour'].append(r)
        for dol, t_end in (time_cases if key in time_domain_meshes else ()):
            rho = dol * ifp['beta']
            case = {'dollars_IFP': dol, 'rho': rho, 't_end_s': t_end}
            for name in ('blind', 'resolved'):
                case[name], cv = _time_case(models[key][name], ifp, rho, t_end)
                tag = f'{key}_{dol:g}dollar_{name}'
                curves.update({f'{tag}_{k}': v for k, v in cv.items()})
            mrec['time_domain'].append(case)
        mrec['summary'] = {
            'inhour_TFM_vs_PK_IFP_max_abs_rel': {n: max(abs(r[n]['relative_differences'][
                'TFM_vs_PK_IFP [total]']) for r in mrec['inhour']) for n in ('blind', 'resolved')},
            'inhour_TFM_vs_PK_TFM_max_abs_rel': {n: max(abs(r[n]['relative_differences'][
                'TFM_vs_PK_TFM [spatial/kernel + model form]']) for r in mrec['inhour'])
                for n in ('blind', 'resolved')},
            'time_TFM_vs_PK_IFP_max_abs_rel': {n: max(c[n]['differences']['TFM_vs_PK_IFP [total]'][
                'max_abs_rel'] for c in mrec['time_domain']) for n in ('blind', 'resolved')}
            if mrec['time_domain'] else 'skipped (see time_domain_skipped)',
            'blind_embedding_vs_tfm_b_max_abs_rel': max(abs(r['blind_embedding_vs_tfm_b_root_rel'])
                                                        for r in mrec['inhour'])}
        res['meshes'][key] = mrec
        del models[key]['blind_embedding']
    if p2_pk:
        p2 = json.loads(Path(p2_pk).read_text())
        res['p2_reference'] = {'path': str(Path(p2_pk).resolve()), 'sha256': P.sha256(p2_pk),
                               'discrepancy_bound': p2.get('discrepancy_bound')}
    res['summary'] = {k: v['summary'] for k, v in res['meshes'].items()}
    res['tool'] = _tool_record()
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, _, digests, finalize, cleanup = B._save_arrays(out_dir, curves, False,
                                                      npz_name='pk_transient_curves.npz',
                                                      compressed=not npz_uncompressed)
    try:
        res['curves'] = {'file': 'pk_transient_curves.npz',
                         'sha256': digests['pk_transient_curves.npz'], 'round_trip': rt}
        if npz_uncompressed:
            res['curves']['compressed'] = False
        finalize()
        P.write_atomic(out_dir / 'pk_transient.md', pk_markdown(res))
        P.write_atomic(out_dir / 'pk_transient.json', B._dumps(res))
    finally:
        cleanup()
    return out_dir / 'pk_transient.json'


def pk_markdown(res: dict) -> str:
    L = ['# TFM-B P3 point-kinetics transient: type-blind (before) vs type-resolved (after)', '',
         f'beta_IFP = {res["ifp_parameters"]["beta"]:.6f}, Lambda_IFP = '
         f'{res["ifp_parameters"]["lambda_s"]:.5e} s (seed {res["export"]["seed"]}).', '']
    for key, m in res['meshes'].items():
        L += [f'## mesh {key}', '', '| model | states | beta_TFM | beta/IFP | Lambda_TFM [s] |',
              '|---|---|---|---|---|']
        for n, d in m['models'].items():
            L.append(f'| {n} | {d["n_states"]} | {d["beta_TFM"]:.6f} | {d["beta_TFM_over_IFP"]:.4f}'
                     f' | {d["lambda_TFM_s"]:.5e} |')
        L += ['', '| step [$] | TFM blind vs PK(IFP) | TFM resolved vs PK(IFP) | band sd (resolved)'
              ' | TFM resolved vs PK(own) |', '|---|---|---|---|---|']
        for r in m['inhour']:
            c = r['change_TFM_vs_PK_IFP']
            band = r['resolved'].get('replica_band', {}).get('TFM_vs_PK_IFP [total]', {})
            L.append(f'| {r["dollars_IFP"]:g} | {c["before_blind"]:+.4%} | {c["after_resolved"]:+.4%}'
                     f' | {B._fmt(band.get("sd"), "{:.4%}")} | '
                     f'{r["resolved"]["relative_differences"]["TFM_vs_PK_TFM [spatial/kernel + model form]"]:+.4%} |')
        L += ['', '| time case | blind max rel vs PK(IFP) | resolved max rel vs PK(IFP) | resolved '
              'late |', '|---|---|---|---|']
        for c in m['time_domain']:
            L.append(f'| {c["dollars_IFP"]:g}$ to {c["t_end_s"]:g} s | '
                     f'{c["blind"]["differences"]["TFM_vs_PK_IFP [total]"]["max_abs_rel"]:.4%} | '
                     f'{c["resolved"]["differences"]["TFM_vs_PK_IFP [total]"]["max_abs_rel"]:.4%} | '
                     f'{c["resolved"]["differences"]["TFM_vs_PK_IFP late"]["max_abs_rel"]:.4%} |')
        if key in res['time_domain_skipped']:
            L.append(f'Time domain on {key}: {res["time_domain_skipped"][key]}.')
        L.append('')
    return '\n'.join(L) + '\n'


def summarize(root, out=None) -> Path:
    """tfm_b.summarize (runs, exports, results) relabelled for P3, plus the
    P3 gate summary, tally memory and measured peak RSS per run."""
    root = Path(root).resolve()
    out = Path(out) if out else root / B.MANIFEST
    P.refuse_existing(out.parent, (out.name,))
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        man = json.loads(B.summarize(root, Path(tmp) / 'manifest.json').read_text())
    man.update(phase=PHASE, tool=_tool_record(), summarized_by='tools/tfm_b_p3.py summarize '
               '(tools/tfm_b.py summarize + P3 fields)')
    for rel, r in man['runs'].items():
        rm = root / rel / 'run_memory.json'
        spec = json.loads((root / rel / B.SPEC).read_text())
        r['tally_memory_bytes'] = spec['tally_memory']['bytes']
        r['peak_rss_bytes'] = json.loads(rm.read_text())['peak_rss_children_bytes'] if \
            rm.is_file() else None
    g = sorted(root.rglob('gates.json'))
    man['gate_summary'] = json.loads(g[0].read_text())['summary'] if g else None
    P.write_atomic(out, B._dumps(man))
    return out


# ================================================= pool-exports, ms-analyze (TASK-20261121-03 P1d)

POOL_KIND = 'pooled eigenvalue export'
POOL_EQUAL_FIELDS = ('phase', 'kind', 'tallies', 'meshes', 'tally_set', 'deck_sha256',
                     'ifp_n_generation', 'mesh_bin_order')


def _manifest_spec(man: dict) -> dict:
    """The spec fields an export manifest carries that _arrays_from_raw and the flat maps need
    (tallies, meshes, born meshes, tally set, ms block)."""
    spec = {'tallies': man['tallies'], 'meshes': man['meshes'],
            'born_meshes': list(man.get('born_type') or {})}
    if man.get('tally_set'):
        spec['tally_set'] = man['tally_set']
    if man.get('ms'):
        spec['ms'] = man['ms']
    return spec


def _flat_maps(spec: dict) -> dict:
    """Every tally of a spec -> (stems, OpenMC axes, exported axes); raises when a tally has no
    export map (pooling would drop it)."""
    maps = {**B._EXPORT_MAP, **_export_maps(spec)}
    missing = [n for n in spec['tallies'] if n not in maps]
    if missing:
        raise ValueError(f'tallies without an export map: {missing}')
    return {n: maps[n] for n in spec['tallies']}


def raw_from_arrays(arrays, spec: dict) -> dict:
    """The raw flat tally vectors (mean, std per tally and score, OpenMC flat filter-bin order)
    rebuilt from exported arrays by the explicit flat index (tfm_b.flat_index): the inverse of
    the export's reshape, exact (a permutation)."""
    raw = {}
    for name, (stems, src, dst) in _flat_maps(spec).items():
        sizes = _sizes(spec['tallies'][name], spec['meshes'])
        idx = B.flat_index(src, dst, sizes).ravel()
        raw[name] = {}
        for score, stem in stems.items():
            raw[name][score] = {}
            for stat in ('mean', 'std'):
                a = np.asarray(arrays[f'{stem}_{stat}'], dtype=float).ravel()
                if a.size != idx.size:
                    raise ValueError(f'{stem}_{stat}: {a.size} values, {idx.size} bins')
                flat = np.empty(idx.size)
                flat[idx] = a
                raw[name][score][stat] = flat
    return raw


def _run_build(man: dict) -> dict:
    rb = man.get('openmc_run_binary') or {}
    return {'executable_sha256': rb.get('sha256'),
            'libopenmc_sha256': (rb.get('libopenmc') or {}).get('sha256'),
            'commit_hash_printed': rb.get('commit_hash_printed')}


def _load_run_export(d: Path) -> dict:
    d = Path(d).resolve()
    man_path = d / B.MANIFEST
    man = json.loads(man_path.read_text())
    if man.get('phase') != PHASE or man.get('kind') != 'eigenvalue export':
        raise ValueError(f'{d}: not a {PHASE} eigenvalue export (phase {man.get("phase")!r}, '
                         f'kind {man.get("kind")!r})')
    if 'pooled_from' in man:
        raise ValueError(f'{d}: already a pooled export; pool the runs\' own exports')
    npz = d / B.NPZ
    npz_sha = P.sha256(npz)
    if npz_sha != man['artifacts_sha256'][B.NPZ]:
        raise ValueError(f'{npz} differs from its manifest sha256')
    rep = d / 'tfm_c_replica_export.json'
    rrec = json.loads(rep.read_text()) if rep.is_file() else None
    return {'dir': d, 'manifest': man, 'manifest_sha256': P.sha256(man_path),
            'npz': npz, 'npz_sha256': npz_sha, 'seed': int(man['statepoint_metadata']['seed']),
            'statepoint_sha256': man['statepoint_sha256'], 'build': _run_build(man),
            'replica_record': rrec}


def _npz_shapes(path) -> dict:
    """{array name: (shape, dtype str)} of an npz from the .npy headers only (no decompression
    of the data)."""
    import zipfile
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            with zf.open(name) as f:
                version = np.lib.format.read_magic(f)
                rd = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
                shape, _fortran, dtype = rd(f)
            out[name[:-4] if name.endswith('.npy') else name] = (tuple(shape), dtype.str)
    return out


def _birth_inheritance(r: dict) -> dict:
    """REV-1acb8d6-04: a run's secondary birth inheritance from every record that names it:
    the statepoint attribute (absent from attributes_present: 'none', the P3 build; present:
    its value from the pinned statepoint when the file is here), the run spec's settings_opt_in
    (when the spec file is here with its sha256) and the tools/tfm_c.py replica record. The
    sources present must agree; value None when none is available."""
    import h5py
    m = r['manifest']
    seen = {}
    attrs = (m.get('statepoint_metadata') or {}).get('attributes_present') or []
    if 'secondary_birth_inheritance' not in attrs:
        seen['statepoint_attributes_present'] = 'none'
    else:
        sp = Path(str(m.get('statepoint') or '')).expanduser()
        if sp.is_file():
            with h5py.File(sp, 'r') as f:
                if 'secondary_birth_inheritance' in f.attrs:
                    v = int(np.asarray(f.attrs['secondary_birth_inheritance']).item())
                    seen['statepoint_attribute'] = 'on' if v > 0 else 'off'
    sp_rec = m.get('spec') or {}
    spec = Path(str(sp_rec.get('path') or '')).expanduser()
    if spec.is_file() and P.sha256(spec) == sp_rec.get('sha256'):
        opt = json.loads(spec.read_text()).get('settings_opt_in') or {}
        if opt.get('birth_inheritance') in ('on', 'off'):
            seen['spec_settings_opt_in'] = opt['birth_inheritance']
    rr = r.get('replica_record') or {}
    if rr.get('birth_inheritance') in ('on', 'off'):
        seen['replica_record'] = rr['birth_inheritance']
    vals = set(seen.values())
    if len(vals) > 1:
        raise ValueError(f'{r["dir"]}: the records disagree on birth inheritance: {seen}')
    return {'value': vals.pop() if vals else None, 'sources': seen}


def pool_check(runs: list) -> dict:
    """The pooling preconditions (card P1d item 2): equal budgets and one build, the same
    tallies, meshes, deck, library, IFP generations and tally set; distinct seeds, statepoints
    and exports; one replica-record setting (birth inheritance, build name, tally set) when
    the runs carry tools/tfm_c.py replica records. Raises ValueError (exit 2)."""
    first = runs[0]['manifest']
    budget = ('n_particles', 'n_batches', 'n_inactive', 'n_realizations')
    for r in runs:
        if r['manifest']['statepoint_metadata'].get('generations_per_batch') is None:
            raise ValueError(f'{r["dir"]}: statepoint metadata lacks generations_per_batch '
                             '(equal budgets required)')
    for r in runs[1:]:
        m = r['manifest']
        for f in POOL_EQUAL_FIELDS:
            if m.get(f) != first.get(f):
                raise ValueError(f'{r["dir"]}: {f} differs from {runs[0]["dir"]}')
        for k in budget:
            if m['budget'][k] != first['budget'][k]:
                raise ValueError(f'{r["dir"]}: budget {k} {m["budget"][k]} differs from '
                                 f'{first["budget"][k]} (equal budgets required)')
        # REV-1acb8d6-02: pool_exports weights the histories by generations_per_batch while
        # pool_raw weights every run 1/m, so it must be equal too (statepoint metadata; the
        # export's budget block does not carry it).
        g, g0 = (x['statepoint_metadata'].get('generations_per_batch') for x in (m, first))
        if int(g) != int(g0):
            raise ValueError(f'{r["dir"]}: budget generations_per_batch {g} differs from {g0} '
                             '(equal budgets required)')
        if m['cross_sections']['sha256'] != first['cross_sections']['sha256']:
            raise ValueError(f'{r["dir"]}: cross-section library differs')
        if r['build'] != runs[0]['build']:
            raise ValueError(f'{r["dir"]}: build {r["build"]} differs from {runs[0]["build"]} '
                             '(one build required)')
    if not all(runs[0]['build'].values()):
        raise ValueError(f'{runs[0]["dir"]}: the export names no build {runs[0]["build"]}')
    for what in ('seed', 'statepoint_sha256', 'manifest_sha256', 'npz_sha256'):
        vals = [r[what] for r in runs]
        if len(set(vals)) != len(vals):
            raise ValueError(f'{what} not distinct over the runs: {vals}')
    recs = [r['replica_record'] for r in runs]
    if any(x is not None for x in recs):
        if any(x is None for x in recs):
            raise ValueError('some runs carry a tools/tfm_c.py replica record and some do not')
        keys = ('birth_inheritance', 'build_name', 'tally_set', 'production_settings')
        for r, x in zip(runs[1:], recs[1:]):
            if {k: x.get(k) for k in keys} != {k: recs[0].get(k) for k in keys}:
                raise ValueError(f'{r["dir"]}: replica record {[x.get(k) for k in keys]} differs '
                                 f'from {[recs[0].get(k) for k in keys]}')
    bi = [_birth_inheritance(r) for r in runs]
    vals = [b['value'] for b in bi]
    if any(v is None for v in vals):
        bad = [str(r['dir']) for r, v in zip(runs, vals) if v is None]
        raise ValueError(f'birth inheritance not established for {bad}: pool exports whose run '
                         'records (tfm_c replica record, statepoint or spec) name it')
    if len(set(vals)) != 1:
        raise ValueError(f'birth inheritance differs over the runs: {vals}')
    return {'pass': True, 'budget': dict({k: first['budget'][k] for k in budget},
                                         generations_per_batch=int(
                                             first['statepoint_metadata']
                                             ['generations_per_batch'])),
            'build': runs[0]['build'], 'n_runs': len(runs),
            'birth_inheritance': {'value': vals[0], 'per_run': bi},
            'rule': 'equal phase, kind, tallies, meshes, tally set, deck, IFP generations, '
                    'cross-section library, budget (particles, batches, inactive, '
                    'realizations, generations per batch) and build (executable, libopenmc, printed commit); distinct '
                    'seeds, statepoints and exports'}


def _max_reader(runs: list) -> dict:
    """Per tally, the largest statepoint reader cross-check of the runs' exports."""
    out = {}
    for r in runs:
        d = (r['manifest'].get('statepoint_reader_cross_check') or {}).get('max_abs_diff')
        if not isinstance(d, dict):
            raise ValueError(f'{r["dir"]}: no statepoint reader cross-check record')
        for k, v in d.items():
            out[k] = max(out.get(k, 0.0), float(v))
    return out


def pool_raw(runs: list, spec: dict) -> dict:
    """Pooled raw flat vectors: mean = (x_1 + ... + x_m)/m, std = sqrt(s_1^2 + ... + s_m^2)/m,
    in the runs' order (seed order); the accumulators start at the first run's values, so one
    run pools to itself bit for bit."""
    acc_m, acc_q = None, None
    for r in runs:
        with np.load(r['npz']) as z:
            raw = raw_from_arrays(z, spec)
        if acc_m is None:
            acc_m = {n: {s: v['mean'].copy() for s, v in d.items()} for n, d in raw.items()}
            acc_q = {n: {s: v['std'] * v['std'] for s, v in d.items()} for n, d in raw.items()}
        else:
            for n, d in raw.items():
                for s, v in d.items():
                    acc_m[n][s] += v['mean']
                    acc_q[n][s] += v['std'] * v['std']
        del raw
    m = float(len(runs))
    return {n: {s: {'mean': acc_m[n][s] / m, 'std': np.sqrt(acc_q[n][s]) / m} for s in acc_m[n]}
            for n in acc_m}


def pool_exports(exports, out_dir, write_h5=True) -> Path:
    """pool-exports (card TASK-20261121-03 P1d item 2): pool the exports of m runs of one budget
    and one build into one export. Tally-level means averaged and std = sqrt(sum s_i^2)/m on the
    OpenMC flat bins (rebuilt from each npz by the explicit flat index); every derived array
    recomputed from the pooled tallies by the export's own code (_arrays_from_raw), so IFP comes
    from the pooled numerators and denominator; k_combined the mean of the runs' with sigma
    sqrt(sum sigma_i^2)/m. The manifest is the first run's (provenance chain: its run_info,
    spec and statepoint) with pooled_from [{seed, export_sha256, statepoint_sha256}] (P1c item
    6; export_sha256 = sha256 of the run export's manifest.json) and the per-run record under
    'pooled'; the runs' final banks and source points stay with the runs. manifest.json last."""
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (B.NPZ, B.H5, B.MANIFEST))
    runs = sorted((_load_run_export(Path(e)) for e in exports), key=lambda r: r['seed'])
    if not runs:
        raise ValueError('no exports to pool')
    chk = pool_check(runs)
    man0 = runs[0]['manifest']
    spec = _manifest_spec(man0)
    keys0 = None
    for r in runs:
        ks = _npz_shapes(r['npz'])
        if keys0 is None:
            keys0 = ks
        elif ks != keys0:
            raise ValueError(f'{r["dir"]}: npz arrays {sorted(set(ks) ^ set(keys0))} or shapes '
                             'differ from the first run\'s')
    raw = pool_raw(runs, spec)
    ks = [float(r['manifest']['statepoint_metadata']['k_combined'][0]) for r in runs]
    ss = [float(r['manifest']['statepoint_metadata']['k_combined'][1]) for r in runs]
    k_acc, q_acc = ks[0], ss[0] * ss[0]
    for k, s in zip(ks[1:], ss[1:]):
        k_acc += k
        q_acc += s * s
    m = len(runs)
    k_pool = [k_acc / m, math.sqrt(q_acc) / m]
    metas = [r['manifest']['statepoint_metadata'] for r in runs]
    n_hist = sum(int(x['n_particles']) * int(x['n_realizations'])
                 * int(x['generations_per_batch']) for x in metas)
    arrays, born, check = _arrays_from_raw(raw, spec, k_pool, n_hist)
    if set(arrays) != set(keys0):
        raise ValueError(f'pooled arrays {sorted(set(arrays) ^ set(keys0))} differ from the '
                         'runs\' arrays')
    const = [k for k in arrays if k.endswith(('mesh_dims', 'mesh_lower_left',
                                              'mesh_upper_right'))]
    with np.load(runs[0]['npz']) as z:
        bad = [k for k in const if not np.array_equal(z[k], arrays[k])]
    if bad:
        raise ValueError(f'pooled mesh arrays differ from the runs\': {bad}')
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, write_h5)
    try:
        view = _p2_view(spec)
        mapping = B.statepoint_mapping_check(reread, raw, view)
        mapping.update(p3_mapping_check(reread, raw, spec))
        if any(v != 0 for v in [*rt.values(), *mapping.values()]):
            raise ValueError(f'pooled export checks failed: round trip {rt}, mapping {mapping}')
        manifest = json.loads(json.dumps(man0))
        for k in ('final_bank', 'source_points', 'source_bank_delayed_site_fraction_source'):
            manifest.pop(k, None)
        meta = dict(man0['statepoint_metadata'], k_combined=k_pool,
                    n_realizations=int(sum(int(x['n_realizations']) for x in metas)))
        manifest.update({
            'generation_date': P.now(), 'statepoint_metadata': meta,
            'budget': dict(man0['budget'], n_realizations=meta['n_realizations'], n_runs=m),
            'born_type': born,
            'quick_values': {'k_combined': k_pool, 'delayed_born_birth_share':
                             {k: born[k]['delayed_born_birth_share'] for k in born}},
            'statepoint_reader_cross_check': {
                'max_abs_diff': _max_reader(runs),
                'note': 'pooled export: per tally the largest reader cross-check of the runs\' '
                        'exports (each run\'s openmc against h5py statepoint read)'},
            'statepoint_mapping_check': {'max_abs_diff': mapping,
                                         'method': 'flat layout of the pooled tallies rebuilt '
                                                   'from the re-read arrays with explicit index '
                                                   'formulas'},
            'round_trip': rt, 'artifacts_sha256': digests, 'tool': _tool_record(),
            'pooled_from': [{'seed': r['seed'], 'export_sha256': r['manifest_sha256'],
                             'statepoint_sha256': r['statepoint_sha256']} for r in runs],
            'pooled': {
                'kind': POOL_KIND, 'n_runs': m, 'rule': POOL_MEAN_RULE, 'check': chk,
                'histories_total': n_hist,
                'derived': 'every derived array (birth fractions, decay constants, born-type '
                           'transfers and column statistics) recomputed from the pooled tallies '
                           'by tools/tfm_b_p3.py _arrays_from_raw; IFP values follow from the '
                           'pooled ifp_* numerators and denominator',
                'provenance': 'top-level statepoint, run_info, spec, binary, source-bank '
                              'coverage and run_memory are the first run\'s (seed order); per '
                              'run below',
                'runs': [{'seed': r['seed'], 'export_dir': str(r['dir']),
                          'export_manifest_sha256': r['manifest_sha256'],
                          'npz_sha256': r['npz_sha256'],
                          'statepoint_sha256': r['statepoint_sha256'],
                          'k_combined': r['manifest']['statepoint_metadata']['k_combined'],
                          'n_realizations': r['manifest']['statepoint_metadata']['n_realizations'],
                          'final_bank': r['manifest'].get('final_bank'),
                          'source_points': r['manifest'].get('source_points'),
                          'replica_record': r['replica_record'] and {
                              k: r['replica_record'].get(k) for k in
                              ('birth_inheritance', 'build_name', 'tally_set', 'site',
                               'site_label', 'production_settings')}}
                         for r in runs]}})
        if spec.get('tally_set') == 'p3bt':
            manifest['bt_moment_sum_check'] = check
        elif spec.get('tally_set') in MS_TALLY_SETS:
            manifest['ms_moment_sum_check'] = check
        text = B._dumps(manifest)
        finalize()
        P.write_atomic(out_dir / B.MANIFEST, text)
    finally:
        cleanup()
    return out_dir / B.MANIFEST


def _ms_blocks(nu_t, pr_t):
    """Mesh-series production blocks pg[g, h] (dest, born): production type g (0 prompt =
    prompt-nu-fission, 1 delayed = nu-fission - prompt-nu-fission, clipped at 0) by born group h
    (0 prompt-born t = 0, 1 delayed-born t = 1..6); and the most negative raw delayed element."""
    nu_t = np.asarray(nu_t, dtype=float)
    pr_t = np.asarray(pr_t, dtype=float)
    dl = nu_t - pr_t
    neg = float(min(dl.min(), 0.0))
    np.clip(dl, 0.0, None, out=dl)
    n = nu_t.shape[1]
    pg = np.empty((2, 2, n, n))
    pg[0, 0] = pr_t[0]
    pg[0, 1] = pr_t[1:].sum(axis=0)
    pg[1, 0] = dl[0]
    pg[1, 1] = dl[1:].sum(axis=0)
    return pg, neg


def ms_parameters(pg, rows, grouping: str) -> dict:
    """k, beta and Lambda of one mesh-series mesh (the P3 formulas of grouped_operator and
    resolved_parameters, written for two production types): grouping 'pooled' (states
    (prompt-born, delayed-born) x dest; production type g births born group g) or 'blind' (one
    born group). rows[m, g, d] are the time-moment rows of production type g (summed over every
    birth). beta = sum over delayed production of psi_g p_g / sum psi_g p_g on the active
    columns; Lambda = psi.R1 / (k psi.R0)."""
    if grouping == 'pooled':
        blk = pg
    elif grouping == 'blind':
        blk = pg.sum(axis=1, keepdims=True)          # (2 production types, 1 group, d, b)
    else:
        raise ValueError(f'grouping {grouping!r}: choose {MS_GROUPINGS}')
    ng = blk.shape[1]
    tot = float(blk.sum())
    if not tot > 0:
        raise ValueError('total production is not positive')
    gmap = np.array([0, 1]) if ng == 2 else np.array([0, 0])     # production type -> state group
    rowsum = blk.sum(axis=(1, 3))                                # (production type, d)
    sg = np.stack([rowsum[gmap == g].sum(axis=0) for g in range(ng)]) / tot
    act = sg > 0
    colsum = blk.sum(axis=(0, 2))                                # (h, b)
    status = np.zeros(act.shape, dtype=np.int8)
    status[act & (colsum > 0)] = 1
    status[act & ~(colsum > 0)] = 2
    status[~act & (colsum > 0)] = 3
    idx = [np.flatnonzero(act[g]) for g in range(ng)]
    off = np.concatenate([[0], np.cumsum([len(i) for i in idx])]).astype(int)
    kmat = np.zeros((off[-1], off[-1]))
    for g in range(ng):
        for h in range(ng):
            blk_gh = blk[gmap == g, h].sum(axis=0)
            kmat[off[g]:off[g + 1], off[h]:off[h + 1]] = (blk_gh[np.ix_(idx[g], idx[h])]
                                                          / sg[h][idx[h]][None, :])
    sv = np.concatenate([sg[g][idx[g]] for g in range(ng)])
    k, right, left = B.perron_pair(kmat, v0=sv)
    psi = np.zeros(sg.shape)
    for g in range(ng):
        psi[g][idx[g]] = left[off[g]:off[g + 1]]
    p_rows = np.einsum('ghdb,hb->gd', blk, act.astype(float))     # (production type, d)
    w = psi[gmap]
    num = (w * p_rows).sum(axis=1)
    lam = float((w * rows[1]).sum() / (k * (w * rows[0]).sum()))
    return {'k': float(k), 'beta': float(num[1] / num.sum()), 'lambda_s': lam,
            'n_states': int(off[-1]), 'beta_unweighted': float(p_rows[1].sum() / p_rows.sum()),
            'k_over_sum_production_minus_1': float(k / tot - 1.0),
            'right_vs_birth_fraction_max_abs': float(np.max(np.abs(right - sv / sv.sum()))),
            'column_status_counts': {str(c): int((status == c).sum()) for c in range(4)}}


def _ms_rows(nu_r, pr_r):
    """rows[m, g, d] by production type from the born-type rows (t, m, d): prompt, delayed."""
    nu = np.asarray(nu_r, dtype=float).sum(axis=0)
    pr = np.asarray(pr_r, dtype=float).sum(axis=0)
    return np.stack([pr, nu - pr], axis=1)


def ms_mesh_quantities(z, key: str) -> dict:
    """One mesh of a mesh-series export: pooled (type-resolved) and blind k, beta, Lambda; for
    the type-blind R3 of ms-r3blind only the blind k and Lambda (P2's R2 quantities)."""
    p = MS_PREFIX[key]
    rec = {'label': MS_MESH_LABEL[key], 'dims': [int(x) for x in z[f'{p}mesh_dims']]}
    if f'{p}bt_nu_fission_mean' in z:
        pg, neg = _ms_blocks(z[f'{p}bt_nu_fission_mean'], z[f'{p}bt_prompt_nu_fission_mean'])
        rows = _ms_rows(z[f'{p}bt_nu_fission_rowmom_mean'],
                        z[f'{p}bt_prompt_nu_fission_rowmom_mean'])
        rec['type_resolved'] = True
        rec['delayed_most_negative_clipped'] = neg
        for g in MS_GROUPINGS:
            rec[g] = ms_parameters(pg, rows, g)
        del pg
        rec['beta_resolved'] = rec['pooled']['beta']
        rec['beta_blind'] = rec['blind']['beta']
        rec['lambda_resolved'] = rec['pooled']['lambda_s']
        rec['lambda_blind'] = rec['blind']['lambda_s']
    else:
        m0 = np.asarray(z[f'{p}nu_fission_mean'], dtype=float)
        row = np.asarray(z[f'{p}nu_fission_rowmom_mean'], dtype=float)
        act = B.active_bins(m0)
        s = B.birth_fraction(m0)
        k, _, psi = B.perron_pair(B.fission_matrix(m0, s, act), v0=s[act])
        rec['type_resolved'] = False
        rec['blind'] = {'k': float(k), 'lambda_s': B.lambda_tfm(psi, row[1][act], row[0][act], k),
                        'n_states': int(act.sum())}
        rec['beta_resolved'] = rec['beta_blind'] = rec['lambda_resolved'] = None
        rec['lambda_blind'] = rec['blind']['lambda_s']
        rec['note'] = 'type-blind mesh (ms-r3blind): no born type, no prompt score: beta not ' \
                      'available; k and Lambda from [MeshBorn, Mesh] x nu-fission and the rows'
    return rec


def _ms_steps(meshes: dict) -> dict:
    out = {}
    for a, b in MS_STEPS:
        d = {}
        for q in MS_QUANTITIES:
            x, y = meshes[a].get(q), meshes[b].get(q)
            d[q] = {'step': None if x is None or y is None else y - x,
                    'rel': None if x is None or y is None else y / x - 1.0}
        out[f'{MS_MESH_LABEL[a]}->{MS_MESH_LABEL[b]}'] = d
    return out


def ms_export_record(export_dir) -> dict:
    """Per-export mesh-series quantities (ms-analyze)."""
    arrays_path = Path(export_dir).resolve()
    man = json.loads((arrays_path / B.MANIFEST).read_text())
    if man.get('tally_set') not in MS_TALLY_SETS:
        raise ValueError(f'{arrays_path}: tally set {man.get("tally_set")!r} is not a mesh '
                         f'series {MS_TALLY_SETS}')
    npz = arrays_path / B.NPZ
    npz_sha = P.sha256(npz)
    if npz_sha != man['artifacts_sha256'][B.NPZ]:
        raise ValueError(f'{npz} differs from its manifest sha256')
    with np.load(npz) as z:
        k = float(z['k_combined_mean'])
        ifp = B.ifp_kinetics(float(z['ifp_time_num_mean']), float(z['ifp_beta_num_mean']),
                             float(z['ifp_denom_mean']), k)
        meshes = {key: ms_mesh_quantities(z, key) for key in MS_MESH_KEYS}
    pf = man.get('pooled_from')
    chk = man.get('ms_moment_sum_check') or {}
    return {'export': str(arrays_path), 'manifest_sha256': P.sha256(arrays_path / B.MANIFEST),
            'npz_sha256': npz_sha, 'tally_set': man['tally_set'],
            'seed': int(man['statepoint_metadata']['seed']),
            'run_seeds': [r['seed'] for r in pf] if pf else
            [int(man['statepoint_metadata']['seed'])],
            'k_combined': man['statepoint_metadata']['k_combined'],
            'ifp': {'beta': ifp['beta'], 'lambda_s': ifp['lambda_s']},
            'ms_moment_sum_check': {'pass': chk.get('pass'), 'max_rel': chk.get('max_rel')},
            'meshes': meshes, 'steps': _ms_steps(meshes)}


def _ms_reading(e, se) -> str | None:
    if e is None or se is None:
        return None
    if abs(e) <= 2 * se:
        return 'consistent with IFP'
    if abs(e) > 3 * se:
        return 'differs'
    return 'marginal'


def ms_aggregate(recs: list, ifp_ref: dict | None) -> dict:
    """Replica statistics of the mesh-series quantities (n >= 2 exports): per mesh and Q the
    mean, sd, se; the paired steps (per-replica differences: mean, se, z); with the IFP
    reference (card P3m: the 20-replica P3 IFP means) E(m) = Qbar/IFPbar - 1 with se_E from the
    two independent se and the reading word, MS-3 (converged at R3), MS-4 (E(R1) - E(R3),
    paired), MS-5 (Richardson from R2, R3, orders 1 and 2; diagnostic)."""
    agg = {'n': len(recs), 'ifp_series': {q: B.aggregate([r['ifp'][q] for r in recs])
                                          for q in ('beta', 'lambda_s')},
           'meshes': {}, 'steps': {}}
    for key in MS_MESH_KEYS:
        agg['meshes'][key] = {q: B.aggregate([r['meshes'][key][q] for r in recs])
                              for q in MS_QUANTITIES}
    for name in recs[0]['steps']:
        d = {}
        for q in MS_QUANTITIES:
            a = B.aggregate([r['steps'][name][q]['step'] for r in recs])
            if a.get('se'):
                a['z'] = a['mean'] / a['se']
            d[q] = a
        agg['steps'][name] = d
    if not ifp_ref:
        return agg
    ref = {'beta': ifp_ref['beta'], 'lambda': ifp_ref['lambda_s']}
    e_tab = {}
    for key in MS_MESH_KEYS:
        e_tab[key] = {}
        for q in MS_QUANTITIES:
            a = agg['meshes'][key][q]
            r = ref['beta' if q.startswith('beta') else 'lambda']
            if not a.get('n') or a.get('se') is None:
                e_tab[key][q] = None
                continue
            e = a['mean'] / r['mean'] - 1.0
            se = math.sqrt((a['se'] / r['mean']) ** 2
                           + (a['mean'] * r['se'] / r['mean'] ** 2) ** 2)
            e_tab[key][q] = {'E': e, 'se_E': se, 'reading': _ms_reading(e, se)}
    agg['E'] = e_tab
    st = agg['steps']['R2->R3']
    ms3 = {}
    for q in MS_QUANTITIES:
        a, qq = st[q], agg['meshes']['R3'][q]
        if not a.get('n') or a.get('se') is None or not qq.get('n'):
            ms3[q] = None
            continue
        ok = bool(abs(a['mean']) <= 2 * a['se'] and abs(a['mean']) <= MS_CONVERGED_REL
                  * abs(qq['mean']))
        ms3[q] = {'step_mean': a['mean'], 'paired_se': a['se'], 'Q_R3_mean': qq['mean'],
                  'converged_at_R3': ok}
    agg['MS3'] = {'per_quantity': ms3, 'rule': '|mean step R2->R3| <= 2 paired se and <= '
                  f'{MS_CONVERGED_REL:g} |mean Q(R3)|'}
    ms4 = {}
    for q in MS_QUANTITIES:
        r = ref['beta' if q.startswith('beta') else 'lambda']
        vals = [None if x['meshes']['R1'][q] is None or x['meshes']['R3'][q] is None else
                (x['meshes']['R1'][q] - x['meshes']['R3'][q]) / r['mean'] for x in recs]
        ms4[q] = B.aggregate(vals)
    agg['MS4'] = {'per_quantity': ms4, 'definition': 'E(R1) - E(R3) = (Q(R1) - Q(R3))/IFPbar per '
                  'replica, paired mean and se'}
    ratio = MS_NEW_MESHES['R3'][2][0] / B.MESHES['R2'][2][0]       # h(R2)/h(R3) = 20/14
    ms5 = {}
    for q in MS_QUANTITIES:
        a2, a3 = agg['meshes']['R2'][q], agg['meshes']['R3'][q]
        if not a2.get('n') or not a3.get('n'):
            ms5[q] = None
            continue
        ms5[q] = {f'p{p}': a3['mean'] + (a3['mean'] - a2['mean']) / (ratio ** p - 1.0)
                  for p in MS_RICHARDSON_ORDERS}
    agg['MS5'] = {'per_quantity': ms5, 'h_ratio_R2_over_R3': ratio,
                  'definition': 'Q_inf = Q(R3) + (Q(R3) - Q(R2)) / (r^p - 1), r = h(R2)/h(R3); '
                                'diagnostic'}
    agg['ifp_reference'] = ifp_ref
    return agg


def ms_analyze(exports, out_dir, ifp_reference=None) -> Path:
    """ms-analyze (card P1d item 3): per mesh-series export, per mesh beta (resolved with the
    pooled grouping; blind) and Lambda (resolved; blind), k, the series' own IFP and the paired
    mesh steps A->A', R1->R2, R2->R3; with two or more exports the replica statistics, and with
    --ifp-reference the card P3m quantities E(m), MS-3, MS-4, MS-5 -> ms_analysis.json."""
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (OUT_MS,))
    recs = [ms_export_record(e) for e in exports]
    seeds = [s for r in recs for s in r['run_seeds']]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f'run seeds not distinct over the exports: {seeds}')
    ref = None
    if ifp_reference:
        rp = Path(ifp_reference).resolve()
        ref = json.loads(rp.read_text())
        for q in ('beta', 'lambda_s'):
            if not (isinstance(ref.get(q), dict) and ref[q].get('mean') and
                    ref[q].get('se') is not None):
                raise ValueError(f'{rp}: {q}: {{mean, se}} required')
        ref = dict(ref, path=str(rp), sha256=P.sha256(rp))
    rep = {'artifact_schema_version': 1, 'phase': PHASE, 'task': 'TASK-20261121-03',
           'kind': 'mesh-series analysis (P1d ms-analyze)', 'generated': P.now(),
           'exports': recs, 'mesh_keys': list(MS_MESH_KEYS), 'labels': MS_MESH_LABEL,
           'definitions': {
               'production': 'prompt = prompt-nu-fission, delayed = nu-fission - '
                             'prompt-nu-fission (clipped at 0; the P3 analysis takes prompt = '
                             'nu-fission - delayed-nu-fission, ~4e-8 relative apart)',
               'beta_resolved': 'pooled grouping (prompt-born, delayed-born) of the type-resolved '
                                'M0: psi-weighted delayed over total production (tools/tfm_b_p3.py '
                                'resolved_parameters)',
               'beta_blind': 'one born group (the type-blind operator), same weighting',
               'lambda_resolved, lambda_blind': 'psi.R1 / (k psi.R0), R_m the rows of each '
                                                'production type from the born-type rows (no '
                                                'MeshBorn filter), psi of the grouping',
               'steps': 'Q(second mesh) - Q(first mesh) per export; rel = ratio - 1'},
           'all_sum_checks_pass': all(r['ms_moment_sum_check']['pass'] for r in recs),
           'aggregate': ms_aggregate(recs, ref) if len(recs) >= 2 else None,
           'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / OUT_MS, B._dumps(rep))
    return out_dir / OUT_MS


TOOL_SHA256 = P.sha256(__file__)


# ===================================== TASK-20261207-02 E4a: injection tallies (opt-in only)
# Card E4 items 2 and R-1, R-2, R-9. The tallies live in the spec block 'inject_tallies', never in
# spec['tallies'], so every base path (generate, export, the replica checks) reads the base tallies
# exactly as before; generate and export add them only when the block is present.
E4_TASK, E4_PHASE = 'TASK-20261207-02', 'E4a'
INJECT_SETS = ('i3',)
INJECT_EDGES = {'i3': (1.0e-5, 6.25e-1, 1.0e+5, 2.0e+7),     # card E4: group structure i3
                'i2': (1.0e-5, 6.25e-1, 2.0e+7)}               # i2 merges the upper two groups
INJECT_SPECTRUM_BINS = 50          # equal-lethargy bins per i3 group (card E4 item 2)
INJECT_ID_BASE = 9001              # new tally and filter ids 9001.. (base ids stay below 1000)
ABSORBER_NUCLIDE = 'B10'
LIB_T_ALONE_K = 1.0                # R-2: a library temperature within 1 K is taken alone
WD_SET = 'wd'                      # R-9: the derivative tally set
TRIGA_ABSORBERS = {4672: 1.0, 4694: 1.0, 4716: 1.0}   # card F35: the three Fuel materials
TRIGA_ABSORBER_T_K = 293.6
INJECT_EXPECTED_ESTIMATOR = {'flux': 'tracklength', 'absorption': 'tracklength'}
# OpenMC 407ddfefc include/openmc/constants.h (ReactionType) and src/endf.cpp is_disappearance,
# is_fission: the reactions whose non-redundant cross sections Nuclide::create_derived adds to
# XS_ABSORPTION
_MT_FISSION = (18, 19, 20, 21, 38)
_MT_DISAPPEAR_EXTRA = (155, 182, 191, 192, 193, 197)


def mt_absorbs(mt: int) -> bool:
    """OpenMC's absorption: is_disappearance(mt) or is_fission(mt) (src/endf.cpp, 407ddfefc)."""
    mt = int(mt)
    return (101 <= mt <= 117 or 600 <= mt <= 849 or mt in _MT_DISAPPEAR_EXTRA
            or mt in _MT_FISSION)


def spectrum_edges(edges, n=INJECT_SPECTRUM_BINS) -> np.ndarray:
    """n equal-lethargy bins inside each group of edges; shared edges exactly the group edges."""
    e = [float(x) for x in edges]
    out = [e[0]]
    for lo, hi in zip(e[:-1], e[1:]):
        g = np.geomspace(lo, hi, n + 1)
        g[0], g[-1] = lo, hi
        out.extend(float(x) for x in g[1:])
    arr = np.asarray(out, dtype=float)
    if not np.all(np.diff(arr) > 0):
        raise ValueError('spectrum edges are not strictly increasing')
    return arr


def xs_library_entry(xs_xml, nuclide=ABSORBER_NUCLIDE) -> dict:
    """The neutron library file of a nuclide in a cross_sections.xml (path relative to the
    file's directory or its <directory> element), with both sha256."""
    xs_xml = Path(xs_xml).resolve()
    root = ET.parse(xs_xml).getroot()
    base = xs_xml.parent
    d = root.findtext('directory')
    if d:
        base = (base / d.strip()).resolve()
    hits = [e for e in root.findall('library') if e.get('type') == 'neutron'
            and nuclide in (e.get('materials') or '').split()]
    if len(hits) != 1:
        raise ValueError(f'{xs_xml}: {len(hits)} neutron libraries for {nuclide}')
    path = (base / hits[0].get('path')).resolve()
    return {'cross_sections': str(xs_xml), 'cross_sections_sha256': P.sha256(xs_xml),
            'nuclide': nuclide, 'path': str(path), 'sha256': P.sha256(path)}


def _absorption_on_grid(nuc, tkey: str) -> tuple[np.ndarray, np.ndarray, list]:
    """OpenMC's absorption on the grid of temperature tkey: the index-wise sum of every
    non-redundant reaction cross section with mt_absorbs (Nuclide::create_derived)."""
    e = np.asarray(nuc.energy[tkey], dtype=float)
    a = np.zeros_like(e)
    used = []
    for mt in sorted(nuc.reactions):
        rx = nuc.reactions[mt]
        if rx.redundant or not mt_absorbs(mt) or tkey not in rx.xs:
            continue
        xs = rx.xs[tkey]
        j = int(getattr(xs, '_threshold_idx', 0))
        y = np.asarray(xs.y, dtype=float)
        a[j:j + len(y)] += y
        used.append(int(mt))
    return e, a, used


def b10_absorption_table(xs_xml, temperature_k: float, nuclide=ABSORBER_NUCLIDE) -> dict:
    """R-2: OpenMC's absorption of the nuclide from the run's library at temperature_k, linear in
    temperature between the two bracketing library temperatures (one taken alone within 1 K), on
    the union of their energy grids, linear-linear."""
    import openmc.data
    lib = xs_library_entry(xs_xml, nuclide)
    nuc = openmc.data.IncidentNeutron.from_hdf5(lib['path'])
    temps = sorted(nuc.temperatures, key=lambda k: float(k.rstrip('K')))
    tv = [float(k.rstrip('K')) for k in temps]
    t = float(temperature_k)
    near = [k for k, v in zip(temps, tv) if abs(v - t) <= LIB_T_ALONE_K]
    if near:
        use, w = [near[0]], [1.0]
    else:
        lo = [i for i, v in enumerate(tv) if v < t]
        hi = [i for i, v in enumerate(tv) if v > t]
        if not lo or not hi:
            raise ValueError(f'{nuclide}: {t} K is outside the library temperatures {tv}')
        i, j = lo[-1], hi[0]
        f = (t - tv[i]) / (tv[j] - tv[i])
        use, w = [temps[i], temps[j]], [1.0 - f, f]
    grids, vals, mts = [], [], {}
    for k in use:
        e, a, used = _absorption_on_grid(nuc, k)
        grids.append(e)
        vals.append(a)
        mts[k] = used
    energy = np.unique(np.concatenate(grids))
    y = np.zeros_like(energy)
    for e, v, wk in zip(grids, vals, w):
        y = y + wk * np.interp(energy, e, v)
    return {'energy': energy, 'y': y, 'library': lib, 'temperature_k': t,
            'library_temperatures': use, 'weights': w, 'reactions': mts,
            'rule': ('absorption = sum of non-redundant reaction xs with OpenMC is_disappearance or '
                     'is_fission (src/endf.cpp, Nuclide::create_derived, 407ddfefc), per library '
                     'temperature on its grid; union grid, linear-linear; linear in temperature '
                     'between the bracketing library temperatures (one within 1 K taken alone)')}


def inject_block(*, reactor: str, mesh_key: str, base_filter_ids: dict, n_bins: int,
                 absorbers: dict, temperature_k: float, xs_xml, bt_abs: bool,
                 wd: dict | None = None, inject_set: str = 'i3') -> dict:
    """The spec block of the injection tallies (card E4 item 2, R-1, R-2; with wd, R-9).
    base_filter_ids: the ids of the base's DelayedGroupBorn, MeshBorn, Mesh and LifetimeMoment
    filters of mesh_key (reused, same objects); absorbers: material id -> B-10 weight (1, or
    PHI_32 for MSRE material 32)."""
    if inject_set not in INJECT_SETS:
        raise ValueError(f'--inject-tallies {inject_set!r}: choose {INJECT_SETS}')
    table = b10_absorption_table(xs_xml, temperature_k)
    mids = [int(m) for m in absorbers]
    nid = iter(range(INJECT_ID_BASE, INJECT_ID_BASE + 1000))
    fmat = {'type': 'Material', 'id': next(nid), 'bins': mids}
    fgrp = {'type': 'Energy', 'id': next(nid), 'edges': list(INJECT_EDGES[inject_set])}
    fspc = {'type': 'Energy', 'id': next(nid),
            'edges': spectrum_edges(INJECT_EDGES[inject_set]).tolist()}
    feff = {'type': 'EnergyFunction', 'id': next(nid), 'energy': table['energy'].tolist(),
            'y': table['y'].tolist(), 'interpolation': 'linear-linear'}
    ref = {k: {'type': k, 'id': int(base_filter_ids[k]), 'reused': True}
           for k in ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment')}
    tid = iter(range(INJECT_ID_BASE, INJECT_ID_BASE + 1000))
    tallies = {}
    if bt_abs:
        tallies[f'inj_{mesh_key.lower()}_bt_abs'] = {
            'id': next(tid), 'filters': [ref['DelayedGroupBorn'], ref['MeshBorn'], ref['Mesh'],
                                         ref['LifetimeMoment']],
            'scores': ['absorption'], 'nuclides': None, 'estimator': None,
            'estimator_expected': 'collision', 'derivative': None,
            'export': {'stem': f'{mesh_key.lower()}_bt_absorption_mom',
                       'src': ['t', 'b', 'd', 'm'], 'dst': ['t', 'm', 'd', 'b']}}
    tallies['inj_rate'] = {
        'id': next(tid), 'filters': [fmat, ref['Mesh'], fgrp, feff], 'scores': ['flux'],
        'nuclides': None, 'estimator': 'tracklength', 'estimator_expected': 'tracklength',
        'derivative': None, 'export': {'stem': 'inj_rate', 'src': ['c', 'd', 'g', 'x'],
                                       'dst': ['c', 'd', 'g']}}
    tallies['inj_spec'] = {
        'id': next(tid), 'filters': [fmat, ref['Mesh'], fspc, feff], 'scores': ['flux'],
        'nuclides': None, 'estimator': 'tracklength', 'estimator_expected': 'tracklength',
        'derivative': None, 'export': {'stem': 'inj_spec', 'src': ['c', 'd', 'e', 'x'],
                                       'dst': ['c', 'd', 'e']}}
    derivs = {}
    if wd is not None:
        for i, m in enumerate(mids, start=1):
            derivs[str(i)] = {'id': i, 'variable': 'nuclide_density', 'material': m,
                              'nuclide': ABSORBER_NUCLIDE}
            tallies[f'wd_dk_{m}'] = {
                'id': next(tid), 'filters': [ref['DelayedGroupBorn'], ref['MeshBorn'],
                                             ref['Mesh']],
                'scores': ['nu-fission'], 'nuclides': None, 'estimator': 'collision',
                'estimator_expected': 'collision', 'derivative': i,
                'export': {'stem': f'wd_dk_{m}', 'src': ['t', 'b', 'd'], 'dst': ['t', 'd', 'b']}}
            tallies[f'wd_dkg_{m}'] = {
                'id': next(tid), 'filters': [], 'scores': ['nu-fission'], 'nuclides': None,
                'estimator': 'collision', 'estimator_expected': 'collision', 'derivative': i,
                'export': {'stem': f'wd_dkg_{m}', 'src': [], 'dst': []}}
        tallies['wd_nxn'] = {
            'id': next(tid), 'filters': [], 'scores': ['nu-fission', '(n,2n)', '(n,3n)'],
            'nuclides': None, 'estimator': 'collision', 'estimator_expected': 'collision',
            'derivative': None, 'export': {'stem': 'wd_nxn', 'src': [], 'dst': []}}
        tallies['wd_vr'] = {
            'id': next(tid), 'filters': [fmat, ref['Mesh'], fgrp], 'scores': ['absorption'],
            'nuclides': [ABSORBER_NUCLIDE], 'estimator': 'tracklength',
            'estimator_expected': 'tracklength', 'derivative': None,
            'export': {'stem': 'wd_vr', 'src': ['c', 'd', 'g'], 'dst': ['c', 'd', 'g']}}
    block = {
        'card': f'{E4_TASK} {E4_PHASE}', 'set': inject_set, 'reactor': reactor,
        'mesh': mesh_key, 'n_bins': int(n_bins), 'tally_set_wd': wd is not None,
        'absorbers': {'material_ids': mids, 'weights': [float(absorbers[m]) for m in absorbers],
                      'temperature_k': float(temperature_k), 'nuclide': ABSORBER_NUCLIDE},
        'edges_eV': list(INJECT_EDGES[inject_set]),
        'spectrum_bins_per_group': INJECT_SPECTRUM_BINS,
        'b10_table': {'library': table['library'], 'temperature_k': table['temperature_k'],
                      'library_temperatures': table['library_temperatures'],
                      'weights': table['weights'], 'reactions': table['reactions'],
                      'n_points': int(len(table['energy'])), 'rule': table['rule'],
                      'filter_id': feff['id']},
        'new_filters': [fmat, fgrp, fspc, feff], 'reused_filters': list(ref.values()),
        'derivatives': derivs, 'tallies': tallies,
        'axes': {'t': 'born_type 0..6', 'b': 'born bin', 'd': 'dest bin',
                 'm': 'LifetimeMoment 0..2', 'c': 'absorber material (block order)',
                 'g': f'{inject_set} group (low to high energy)',
                 'e': 'spectrum bin (low to high energy)', 'x': 'EnergyFunction (one bin)'},
        'semantics': {
            'inj_rate': 'per absorber material c, dest bin d and group g: integral of '
                        'sigma_a,B10(E) phi(E) over the material in the bin (track-length), '
                        'per source neutron of the eigen run [b cm per source neutron]: times '
                        'the B-10 atom density [atoms/(b cm)] it is the absorption rate',
            'inj_spec': 'as inj_rate on 50 equal-lethargy bins per group (injection spectra)',
            'bt_absorption_mom': 'as tools/tfm_b_p3 bt_absorption_mom on this mesh',
            'wd_dk': 'd/dN_B10(material m) of [DelayedGroupBorn, MeshBorn, Mesh] nu-fission '
                     '(collision; OpenMC TallyDerivative nuclide_density, reset at source sites)',
            'wd_dkg': 'the same derivative of the unfiltered nu-fission (identity check)',
            'wd_nxn': 'global nu-fission, (n,2n), (n,3n) rates (no derivative)',
            'wd_vr': 'B-10 absorption by the nuclide tally [Material, Mesh, Energy(i3)] '
                     '(track-length; V-R)'}}
    if wd is not None:
        block['wd'] = dict(wd)
    block['tally_memory'] = inject_tally_memory(block)
    return block


def material_temperatures(materials_xml, ids) -> dict:
    root = ET.parse(materials_xml).getroot()
    out = {}
    for m in root.findall('material'):
        if int(m.get('id')) in ids:
            out[int(m.get('id'))] = float(m.get('temperature')) if m.get('temperature') else None
    return out


def triga_inject_block(deck_dir, spec: dict, inject: dict) -> dict:
    """The TRIGA block on mesh R1: the R1 born-type absorption moments (card E4 item 2; R1 has
    none, F24) and the R-1 rate and spectrum tallies over the three Fuel materials (F35)."""
    if 'r1_bt_nu' not in spec['tallies']:
        raise ValueError('the injection tallies need the R1 born-type tallies (--born-meshes A,R1)')
    temps = material_temperatures(Path(deck_dir) / 'materials.xml', set(TRIGA_ABSORBERS))
    if temps != {m: TRIGA_ABSORBER_T_K for m in TRIGA_ABSORBERS}:
        raise ValueError(f'absorber materials {sorted(TRIGA_ABSORBERS)} at {temps}, not all at '
                         f'{TRIGA_ABSORBER_T_K} K (card F35)')
    f = {x['type']: x['id'] for x in spec['tallies']['r1_bt_nu']['filters']}
    ids = {'DelayedGroupBorn': f['DelayedGroupBorn'], 'MeshBorn': f['MeshBorn'],
           'Mesh': f['Mesh'], 'LifetimeMoment': B.LM_FILTER_ID}
    return inject_block(reactor='TRIGA', mesh_key='R1', base_filter_ids=ids,
                        n_bins=spec['meshes']['R1']['n_bins'], absorbers=dict(TRIGA_ABSORBERS),
                        temperature_k=TRIGA_ABSORBER_T_K, xs_xml=inject['cross_sections'],
                        bt_abs=True, wd=inject.get('wd'), inject_set=inject['set'])


def _inject_filter_bins(f: dict, n_bins: int) -> int:
    t = f['type']
    if t == 'DelayedGroupBorn':
        return BORN_TYPES
    if t in ('MeshBorn', 'Mesh'):
        return int(n_bins)
    if t == 'LifetimeMoment':
        return B.N_MOMENTS
    if t == 'Material':
        return len(f['bins'])
    if t == 'Energy':
        return len(f['edges']) - 1
    if t == 'EnergyFunction':
        return 1
    raise ValueError(f'unknown filter type {t}')


def inject_tally_memory(block: dict) -> dict:
    per = {}
    for name, t in block['tallies'].items():
        counts = [_inject_filter_bins(f, block['n_bins']) for f in t['filters']]
        n = int(np.prod(counts)) * len(t['scores']) * len(t['nuclides'] or [1])
        per[name] = {'filter_bin_counts': counts, 'n_results': n, 'bytes': n * B.BYTES_PER_RESULT}
    tot = sum(v['n_results'] for v in per.values())
    return {'per_tally': per, 'n_results': tot, 'bytes': tot * B.BYTES_PER_RESULT}


def build_inject_tallies(block: dict, made: dict):
    """openmc Tally objects of the block; made: the base filters by id (reused objects)."""
    import openmc
    filt = {}
    for f in block['new_filters']:
        if f['id'] in made:
            raise ValueError(f'new filter id {f["id"]} is a base filter id')
        if f['type'] == 'Material':
            filt[f['id']] = openmc.MaterialFilter(list(f['bins']), filter_id=f['id'])
        elif f['type'] == 'Energy':
            filt[f['id']] = openmc.EnergyFilter(np.asarray(f['edges'], dtype=float),
                                                filter_id=f['id'])
        elif f['type'] == 'EnergyFunction':
            filt[f['id']] = openmc.EnergyFunctionFilter(
                np.asarray(f['energy'], dtype=float), np.asarray(f['y'], dtype=float),
                interpolation=f['interpolation'], filter_id=f['id'])
        else:
            raise ValueError(f'unknown new filter {f}')
    for f in block['reused_filters']:
        obj = made.get(f['id'])
        if obj is None or type(obj).__name__ != f['type'] + 'Filter':
            raise ValueError(f'base filter {f} is not among the base tallies\' filters')
        filt[f['id']] = obj
    derivs = {}
    for d in block['derivatives'].values():
        derivs[d['id']] = openmc.TallyDerivative(derivative_id=d['id'], variable=d['variable'],
                                                 material=d['material'], nuclide=d['nuclide'])
    out = []
    for name, t in block['tallies'].items():
        tally = openmc.Tally(tally_id=t['id'], name=name)
        tally.filters = [filt[f['id']] for f in t['filters']]
        tally.scores = list(t['scores'])
        if t['nuclides']:
            tally.nuclides = list(t['nuclides'])
        if t['estimator'] is not None:
            tally.estimator = t['estimator']
        if t['derivative'] is not None:
            tally.derivative = derivs[t['derivative']]
        out.append(tally)
    return out


def inject_made_filters(tallies) -> dict:
    return {int(f.id): f for t in tallies for f in t.filters}


def _check_inject_tally(tally, t: dict, block: dict) -> None:
    what = f'inject tally {t["id"]} ({tally.name})'
    got = [type(f).__name__ for f in tally.filters]
    want = [f['type'] + 'Filter' for f in t['filters']]
    if got != want:
        raise ValueError(f'{what}: filters {got}, expected {want}')
    if [int(f.id) for f in tally.filters] != [int(f['id']) for f in t['filters']]:
        raise ValueError(f'{what}: filter ids differ from the block')
    if [str(s) for s in tally.scores] != list(t['scores']):
        raise ValueError(f'{what}: scores {list(tally.scores)}')
    if str(tally.estimator) != t['estimator_expected']:
        raise ValueError(f'{what}: estimator {tally.estimator}, expected '
                         f'{t["estimator_expected"]}')
    nucs = [str(n) for n in tally.nuclides]
    if nucs != (list(t['nuclides']) if t['nuclides'] else ['total']):
        raise ValueError(f'{what}: nuclides {nucs}')
    for f, fs in zip(tally.filters, t['filters']):
        if fs['type'] == 'Material' and [int(b) for b in f.bins] != list(fs['bins']):
            raise ValueError(f'{what}: material bins {list(f.bins)}')
        if fs['type'] == 'Energy' and not np.array_equal(np.asarray(f.values, dtype=float),
                                                         np.asarray(fs['edges'], dtype=float)):
            raise ValueError(f'{what}: energy edges differ from the block')
        if fs['type'] == 'EnergyFunction' and not (
                np.array_equal(np.asarray(f.energy, dtype=float),
                               np.asarray(fs['energy'], dtype=float))
                and np.array_equal(np.asarray(f.y, dtype=float), np.asarray(fs['y'], dtype=float))):
            raise ValueError(f'{what}: energy function table differs from the block')
        if fs['type'] in ('MeshBorn', 'Mesh') and int(f.num_bins) != int(block['n_bins']):
            raise ValueError(f'{what}: {f.num_bins} mesh bins, block {block["n_bins"]}')


def inject_arrays(sp_path, block: dict) -> tuple[dict, dict]:
    """The block's tallies from a statepoint (openmc reader, cross-checked by h5py) as export
    arrays <stem>_mean, <stem>_std (axes block['tallies'][n]['export']['dst']), plus the
    block's edges, materials and B-10 table; returns (arrays, record)."""
    import h5py
    import openmc
    arrays, rec, raw = {}, {'tallies': {}}, {}
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:
        for name, t in block['tallies'].items():
            tally = sp.get_tally(id=t['id'])
            _check_inject_tally(tally, t, block)
            mean = np.asarray(tally.mean, dtype=float)
            std = np.asarray(tally.std_dev, dtype=float)
            if not (np.isfinite(mean).all() and np.isfinite(std).all()):
                raise ValueError(f'inject tally {t["id"]}: non-finite values')
            raw[name] = (mean, std)
    reader = {}
    with h5py.File(sp_path, 'r') as f:
        for name, t in block['tallies'].items():
            g = f[f'tallies/tally {t["id"]}']
            n = int(g['n_realizations'][()])
            res = g['results'][()]
            m = res[:, :, 0] / n
            s = np.sqrt(np.maximum(res[:, :, 1] / n - m ** 2, 0.0) / max(n - 1, 1))
            mean, std = raw[name]
            reader[name] = max(float(np.max(np.abs(m - mean.reshape(m.shape)))),
                               float(np.max(np.abs(s - std.reshape(s.shape)))))
    scale = max(1.0, max(float(np.max(np.abs(v[0]))) for v in raw.values()))
    if max(reader.values()) > 1e-12 * scale:
        raise ValueError(f'openmc and h5py statepoint readers disagree on inject tallies: {reader}')
    for name, t in block['tallies'].items():
        mean, std = raw[name]
        counts = [_inject_filter_bins(f, block['n_bins']) for f in t['filters']]
        ns = len(t['scores'])
        ex = t['export']
        for stat, v in (('mean', mean), ('std', std)):
            if ns > 1:          # global multi-score tallies: (scores,)
                arrays[f'{ex["stem"]}_{stat}'] = v.reshape(ns).copy()
                continue
            flat = v.reshape(-1)
            if not counts:
                arrays[f'{ex["stem"]}_{stat}'] = np.array(flat[0])
                continue
            a = flat.reshape(counts)
            src = ex['src']
            keep = [i for i, ax in enumerate(src) if ax != 'x']
            a = a.reshape([counts[i] for i in keep])
            src_k = [src[i] for i in keep]
            a = np.transpose(a, [src_k.index(ax) for ax in ex['dst']])
            arrays[f'{ex["stem"]}_{stat}'] = np.ascontiguousarray(a)
        rec['tallies'][name] = {'id': t['id'], 'stem': ex['stem'], 'axes': ex['dst'],
                                'scores': t['scores'], 'filter_bin_counts': counts}
    arrays['inj_edges_eV'] = np.asarray(block['edges_eV'], dtype=float)
    spc = next(f for f in block['new_filters'] if f['type'] == 'Energy'
               and len(f['edges']) > len(block['edges_eV']))
    arrays['inj_spectrum_edges_eV'] = np.asarray(spc['edges'], dtype=float)
    arrays['inj_material_ids'] = np.asarray(block['absorbers']['material_ids'], dtype=int)
    arrays['inj_material_weights'] = np.asarray(block['absorbers']['weights'], dtype=float)
    feff = next(f for f in block['new_filters'] if f['type'] == 'EnergyFunction')
    arrays['inj_b10_energy_eV'] = np.asarray(feff['energy'], dtype=float)
    arrays['inj_b10_absorption_b'] = np.asarray(feff['y'], dtype=float)
    rec['reader_cross_check_max_abs_diff'] = reader
    return arrays, rec


# ================================================================== CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog='tfm_b_p3', description='TFM-B P3 born-type-resolved fission matrices '
        '(DelayedGroupBornFilter): generate, run, export, analyze (G6, G2), pk-transient. '
        'Builds on tools/tfm_b.py. Outputs are append-only; any failure exits with code 2.')
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate', help='eigenvalue run directory (P2 tallies on A, R1 + P3 '
                       'born-type tallies) + tfm_b_spec.json')
    g.add_argument('--deck-dir', required=True)
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--seed', type=int, required=True)
    g.add_argument('--particles', type=int, default=B.BUDGET_DEFAULT['particles'])
    g.add_argument('--batches', type=int, default=B.BUDGET_DEFAULT['batches'])
    g.add_argument('--inactive', type=int, default=B.BUDGET_DEFAULT['inactive'])
    g.add_argument('--born-meshes', default='A,R1', help='meshes with the born-type tallies '
                   '(A required; R1 optional, e.g. to reduce tally memory)')
    g.add_argument('--tally-set', choices=ALL_TALLY_SETS, default='p3',
                   help='p3 (default: the P3 tallies, inputs and spec unchanged) or p3bt (adds '
                        'the born-type moment tallies bt_mom, bt_del_mom on A and r1_bt_mom on '
                        'R1; TASK-20261121-03 P1a); ms (P1d: the mesh series A, A\', R1, R2, R3 '
                        'with type-resolved M0 and rows, on the P2 base tallies, no P3 '
                        'born-type tallies) or ms-r3blind (ms with R3 type-blind)')
    g.add_argument('--source-points', action='store_true',
                   help='opt-in: separate source points every 10 batches after the inactive '
                        'ones and at the last batch (default budget: 60, 70, ..., 150); the '
                        'statepoint then holds no source bank (the last file is the final bank)')
    r = sub.add_parser('run', help='tfm_b run + run_memory.json')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True)
    r.add_argument('--cross-sections')
    e = sub.add_parser('export', help='statepoint -> tfm_b_matrices.npz/.h5 + manifest.json')
    e.add_argument('--run-dir', required=True)
    e.add_argument('--out-dir', required=True)
    e.add_argument('--statepoint')
    e.add_argument('--no-h5', action='store_true')
    a = sub.add_parser('analyze', help='exports -> analysis.json/.md, gates.json (G6, G2)')
    a.add_argument('--exports', nargs='+', required=True)
    a.add_argument('--out-dir', required=True)
    a.add_argument('--primary-seed', type=int, default=1)
    a.add_argument('--neutrality-manifest', help='P3a neutrality manifest (cited, build '
                   'checked against the replica runs)')
    a.add_argument('--p2-gates', help='P2 gates.json to cite (type-blind G5, G1 values)')
    k = sub.add_parser('pk-transient', help='type-blind and type-resolved TFM kinetics vs PK')
    k.add_argument('--export', required=True)
    k.add_argument('--replicas', nargs='*', default=[])
    k.add_argument('--out-dir', required=True)
    k.add_argument('--meshes', default='A,R1')
    k.add_argument('--steps-dollars', default='-1,-0.5,0.1,0.3,0.5,0.8,1.2,2,3')
    k.add_argument('--time-cases', default='0.5:10,2:0.1')
    k.add_argument('--p2-pk', help='P2 pk_transient.json to cite (before values)')
    k.add_argument('--time-domain-meshes', default='A', help='meshes with the time-domain '
                   'P(t) cases (default A; inhour roots run on every --meshes entry)')
    k.add_argument('--npz-uncompressed', action='store_true',
                   help='write pk_transient_curves.npz uncompressed (np.savez, stored '
                        'members, accepted by the gateway as a numeric output) and record '
                        'curves.compressed false in pk_transient.json; default: deflated, '
                        'outputs unchanged')
    po = sub.add_parser('pool-exports', help='TASK-20261121-03 P1d: pool the exports of runs of '
                        'one budget and one build into one export (tally means averaged, '
                        'std = sqrt(sum s^2)/m, derived arrays and IFP recomputed, pooled_from)')
    po.add_argument('--runs', nargs='+', required=True, help='the export directory of each run')
    po.add_argument('--out', required=True, help='fresh output directory')
    po.add_argument('--no-h5', action='store_true')
    ma = sub.add_parser('ms-analyze', help='TASK-20261121-03 P1d: mesh-series exports -> '
                        f'{OUT_MS} (per mesh beta and Lambda, resolved and blind; mesh steps)')
    ma.add_argument('--exports', nargs='+', required=True)
    ma.add_argument('--out-dir', required=True)
    ma.add_argument('--ifp-reference', help='JSON {beta: {mean, se}, lambda_s: {mean, se}} (card '
                    'P3m: the 20-replica P3 IFP means) for E(m) and MS-3..MS-5')
    s = sub.add_parser('self-test', help='closed-form checks of the type-resolved numerics')
    s.add_argument('--out')
    m = sub.add_parser('summarize', help='top-level manifest.json for a run tree')
    m.add_argument('--root', required=True)
    m.add_argument('--out')
    args = p.parse_args(argv)
    try:
        meshes = lambda v: tuple(x.strip() for x in v.split(',') if x.strip())  # noqa: E731
        if args.cmd == 'generate':
            bm = meshes(args.born_meshes)
            if 'A' not in bm or not set(bm) <= set(P2_MESHES):
                raise ValueError(f'--born-meshes must contain A and only A/R1: {bm}')
            out = generate(args.deck_dir, args.out_dir, args.seed,
                           {'particles': args.particles, 'batches': args.batches,
                            'inactive': args.inactive}, bm, args.tally_set,
                           args.source_points)
        elif args.cmd == 'run':
            out = run(args.run_dir, args.openmc_binary, args.cross_sections)
        elif args.cmd == 'export':
            out = export(args.run_dir, args.out_dir, args.statepoint, not args.no_h5)
        elif args.cmd == 'analyze':
            out = analyze(args.exports, args.out_dir, args.primary_seed,
                          args.neutrality_manifest, args.p2_gates)
        elif args.cmd == 'pk-transient':
            cases = [tuple(float(x) for x in c.split(':')) for c in args.time_cases.split(',')]
            out = pk_transient(args.export, args.replicas, args.out_dir, meshes(args.meshes),
                               [float(x) for x in args.steps_dollars.split(',')], cases,
                               args.p2_pk, meshes(args.time_domain_meshes),
                               npz_uncompressed=args.npz_uncompressed)
        elif args.cmd == 'pool-exports':
            out = pool_exports(args.runs, args.out, not args.no_h5)
        elif args.cmd == 'ms-analyze':
            out = ms_analyze(args.exports, args.out_dir, args.ifp_reference)
        elif args.cmd == 'self-test':
            rec = self_test()
            if args.out:
                P.refuse_existing(Path(args.out).parent, (Path(args.out).name,))
                P.write_atomic(Path(args.out), B._dumps(rec))
            print(B._dumps(rec['summary']))
            out = args.out or 'self-test passed'
        else:
            out = summarize(args.root, args.out)
    except Exception as exc:  # any invalid execution exits 2 (argparse errors do too)
        print(f'tfm_b_p3 failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 2
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
