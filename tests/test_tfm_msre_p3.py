"""TASK-20261012-04 P3 (card section "P3", amended by the addendum of
2026-10-18, section 4 "P3 as amended"): the production eigenvalue runs of
deck c2 on the necluster build of record, the neutrality pair, the gate
record ``msre_gates_v1`` and the cluster caps. Runs only: no code changed.

The run of record and its owl copies (all gitignored, under ``00runs/``):
``tfm_msre/2026-10-20/p3-r1/`` (gate record, owl E2 records, owl sha256
check, the generated run directories), ``msre-p3-r1-exports-full/`` (the
five exports; the owner's 96 MB sync-back of 2026-10-20), and
``msre-p3-r1-{runs,meta,pair}/``. They are bound here by the sha256 of the
cluster's ``SHA256SUMS`` (every file of the cluster run tree, written after
the last export), by the gate record manifest's sha256, and by the code
snapshot: ``git archive f76e7c5`` reproduces the snapshot tar the cluster
ran, byte for byte.

References are the test author's own, never the gate record's numbers:

- the card: P3 R1-R8, XB1-XB2, CG1-CG4, SH1-SH6, DX1-DX3 (addendum
  2026-10-18, sections 4-6), facts Z1 (the necluster build), Z6 (the
  interpreter), Z8 (P1's I5 and I6), X6 (P0 DT2 on c2), defs D2 (fueled
  bins), D4 (replica statistics), D10;
- the definitions of the P3 convention in ``docs/TFM_NORMALIZATION_
  ORIENTATION.md`` 10.3, 11.2, 11.5 and 12.4 and ``docs/TRIGA_OPENMC_TFM.md``
  ("Type-resolved operator and groupings"), and of k_p in 12.9
  (``rho(A_pp)``), implemented here with numpy alone (``production_by_type``,
  ``p3_parameters``, ``prompt_k``): the born-type production matrices from
  ``M_bt_nu`` and ``M_bt_del``, the grouped operator with its left Perron
  vector by ``numpy.linalg.eig``, the moment rows from ``M_nu_mom`` and
  ``M_del_mom``; no ``tools/`` module and no ``msrnoise.tfm`` function
  computes a gate value here;
- the statepoints of the neutrality pair read with h5py (banks, k_combined,
  the unfiltered IFP tally), the OpenMC logs (the calculation rates), the
  ``run_info.json`` walls and the run records.

What is checked (real data; every test skips when the records are absent
or unreadable, through ``tests/path_probe.py``):

1. R1, the sha256 list: ``SHA256SUMS`` (613 entries) by its pinned sha256;
   every listed file brought to owl verifies; absent are only the five
   replica state points and summaries (SB4) and the 26.6 MB snapshot tar,
   which ``git archive f76e7c5`` regenerates bitwise; the tree entries are
   the commit's 369 files; the list covers the five exports, their E2
   records, the replica-set E2 and the lease log ending with the last job,
   so it was written after the last export (MP7).
2. R1, E2 to E4: the replica-set check rerun on owl (CLI, this tree's
   ``src``): no refusal, and against the cluster's record of record only
   ``provenance_chain`` differs (pass -> warn, the three chain files
   "missing (chain not verified)"); with the manifests relinked to the owl
   copies the chain verifies; E3 (a)-(d) by this module's own nesting and
   sums; E4 npz against h5 bitwise.
3. The run records: budgets, seeds, tally sets, the named build (Z1),
   sites by worker index, preflights, threads, DX1 (the 80 data files and
   the library index equal I5's), DX2 (the run inputs equal the generated
   ones, the deck c2 files equal f76e7c5's blobs, and ``eigen generate``
   regenerates the seven run directories' inputs), DX3, E8, the log errors.
4. E1 under the owner's reading of 2026-10-20 (MP6), from each worker's
   comparison record, field by field with this module's rule.
5. R2 from the two state points; R3, R4, R5, R6, R7 and XB1, XB2 from the
   five exports and the P1/P0/P2 records; R8 through
   ``validate.load_gate_record`` of this tree.
6. CG1 to CG4 from the run (a) log and the walls; CG2 per replica from the
   run-record times (MP2, MP3); SH2, SH4, SH5 from the lease log.
7. Each listed mutant applied to the record of record is caught by the
   check it targets (data mutants), and on synthetic records in CI.

Mutants (P3 implementer MP1-MP7 and the test author's TA1-TA12): see
``RECORD_MUTANTS`` and the synthetic tests at the end. MP2 (iii) (the
16 h threshold read per worker) and MP5 (DX1 against the P2 pilot record)
cannot change any value of record: T_proj = 4.70 h is below 16 h on either
reading, and the P2 pilot's run record holds the same 80 data-file hashes
and index as I5 (asserted). Both are killed on synthetic records.

Opt-in (``MSRNOISE_MSRE_P3_FULL=1``): ``eigen analyze`` rerun from this
tree on the owl copies gives the gate record of record (every number within
1e-9 relative, the floats in the summary strings included, every reading
equal; the roundoff-only k/sum M - 1 leaves within 1e-13 of their terms'
scale 1, so that it holds on the native and the Haswell kernel), and the
family grouping re-derived. The comparison's rules run in CI on a synthetic
record (mutants RC1-RC8).
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tarfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'tfm_msre.py'
C2_DECK = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
RECORDS_ENV = 'MSRNOISE_MSRE_P3_RECORDS'
FULL = os.environ.get('MSRNOISE_MSRE_P3_FULL') == '1'
HAVE_H5PY = importlib.util.find_spec('h5py') is not None

needs_h5py = pytest.mark.skipif(not HAVE_H5PY, reason='h5py is not importable (CI venv)')
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_MSRE_P3_FULL=1: rerun eigen analyze '
                          'from this tree and the family grouping')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')

# ------------------------------------------------------------------ card values

#: the commit the cluster ran (card execution record 2026-10-20; the code
#: snapshot tar is git archive of it) and the git that wrote that tar on owl
CODE_SHA = 'f76e7c598a87730020dc37ef86770361b1bca863'
SNAPSHOT_GIT = 'git version 2.43.0'
SNAPSHOT_TAR_SHA = '04c8401ea9c7e7239a49efbd33e307ba46487baac94ae598a3a2d9647fd2dbb0'
# fact Z1: the necluster build of record (full values)
NB = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
      'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
      'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
# fact O1 (I5 and I6 ran it on tnas): the P7b2 build
O1 = {'executable_sha256': 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912',
      'libopenmc_sha256': '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0',
      'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
XS = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'   # def. D1, Q2
CPU_MODEL = 'AMD EPYC 7543P 32-Core Processor'                           # PA4, E1
LOAD_MAX = 32.0                                                          # PA4
# 4.2: the budgets of record (tools budget names production and neutrality)
SEEDS = (1, 2, 3, 4, 5)
PRODUCTION = {'particles': 100000, 'batches': 150, 'inactive': 50}
NEUTRALITY = {'particles': 20000, 'batches': 20, 'inactive': 10}
N_HIST = 100000 * 100                    # active histories per replica (n_particles x 100)
# 4.3 and the original P3 criteria
R2_RTOL = 1e-12
Z_LIMIT = 2.0                            # R3, R4
REFINEMENT_LIMIT = 0.01                  # R4
R6_FLOOR, R6_SIGMAS = 3e-4, 3.0          # R6
XB1_CONSISTENT, XB1_LIMIT = 2.0, 3.0     # XB1 (Q25: gated at 3)
# 4.5: the caps
CG1_LIMIT_S = 16 * 3600.0
CAP_FACTOR, CAP_MAX_S = 1.25, 20 * 3600.0
CG4_WINDOW_S = 24 * 3600.0
P3_DISPATCH_DATE = '2026-10-20'          # card execution record, "P3 dispatched"
E8_RSS_LIMIT = 8e9
E3_RTOL = 1e-12                          # P2 E3 (a)-(c) and the (d) track-length rule
FUELED_TAU = 1e-9                        # def. D2 as amended (2026-10-14)
# Z6, DX3: the interpreter of owl's .venv
DX3 = {'numpy': '2.5.3', 'scipy': '1.18.1', 'h5py': '3.16.0',
       'openmc': '0.16.1.dev53+g1f95c65b9'}
# the E1 record (TASK-20261013-04 P1 verifier; fact Z5) and the reading of
# 2026-10-20 (card 4.1 dispatch facts; docs "Decisions of the owner")
E1_SHA = 'e0f676f4167ca085ce925df40a541330d949d5267afb7be904102e62e548b837'
GCC_FIELDS = ('compiler.gcc_first_line', 'compiler.cc_first_line')
GCC_OLD, GCC_NEW = '(Red Hat 11.5.0-15)', '(Red Hat 11.5.0-16)'
E1_FIELDS = frozenset({
    'cmake.first_line', 'compiler.cc_first_line', 'compiler.gcc_first_line', 'cpu.avx512',
    'cpu.cores_per_socket', 'cpu.cpu_count', 'cpu.lscpu_available', 'cpu.model_name',
    'cpu.sockets', 'cpu.threads_per_core', 'mpi.limit', 'mpi.mpirun', 'mpi.np1.ok',
    'mpi.np1.returncode', 'mpi.oversubscribe_supported', 'mpi.oversubscribed_np2.ok',
    'mpi.oversubscribed_np2.returncode', 'mpi.version', 'python.report'})
# Z8 (P1 record of record, read for its exact doubles) and X6 (card values)
BASELINE_SHA = '5b9002c601abc6a60b72380779a73b0c73c796841a850a0ee5d56a3c94a62f3f'
I5_CARD = {'k': (0.99136147, 1.5363e-4), 'beta': (0.0068828, 6.04e-5),
           'lambda': (3.21822e-4, 2.00e-7)}
I6_CARD = (0.98463880, 0.00022002)
X6_CARD = (0.9907012, 0.0002877)
X6_SHA = '5cc8d482b6248eb56db712466f5f5140be94f94b247a52e6053a963f6ff5772e'
P2_PILOT_SHA = {901: '062a0b616db72103294561f5a62f3ed0a6370a5bf0b2f4f8c6c1a60cff33b185',
                902: 'c52682fecbd9ba71bf480841724069b2e577e61da9428dc189bc8b2728c6195b'}
VOLUME_SHA = {
    'volume_record.json': '42bc9860225fdc93c56be8477726eae4a50dbf58cca7b385d6263f526f1dd1f2',
    'volumes.npz': 'ace9bbc0e3181c3ce532b1b066ce4001d8ec6b366ae1b1c6bab3f908693f27b5'}

# ------------------------------------------------------------------ the run tree of record

P3_REL = Path('tfm_msre') / '2026-10-20' / 'p3-r1'
#: the owl copies of the cluster run root's top directories (SB1-SB3; the
#: exports from the owner's 96 MB sync-back)
OWL_TOP = {'exports': 'msre-p3-r1-exports-full', 'meta': 'msre-p3-r1-meta',
           'pair': 'msre-p3-r1-pair', 'runs': 'msre-p3-r1-runs'}
SHA256SUMS_SHA = '9d5d2ba7203e0055d9d5ec3557690954ef81e6560dd6a3f3a47d4837c9a1b122'
SHA256SUMS_COUNTS = {'exports': 15, 'meta': 136, 'pair': 20, 'runs': 50, 'tree': 392}
GATE_MANIFEST_SHA = 'd677a5d52eadc3a8b42972626a41dc9f8a2836d041e81a18038eb11d8afbab8c'
EXPORT_MANIFEST_SHA = {1: '3270ce62a647bf3a4f559bb0f08db014499b5391b22c9611b8e132907e73ccba',
                       2: 'c05502e532c4111cac32809c01525f54ed3b1a5ada4068f302339a07e00fc7de',
                       3: '223d5b56172a5f5e628c21d655e763747c3968e36800156950e0f304c3b1b8bf',
                       4: '26a9f9ec81726f1394cb374270761a43b3fbdb6de5e0c08683136d713a0decf8',
                       5: '1fc0e12ee29b7c8b969ff3b98615a1a3ddcc33967f53dc202d731811f0464b2e'}
PAIR_STATEPOINT_SHA = {'a': '083f1f09b0fe10a0aec4ed75e624661876ffe9f7a51ef44e933fe61d74bb2ae4',
                       'b': '04c75ffb3927bccc46b35105264991e695cfe823bf1e2bc9179bbcfcb5d2cf43'}
#: the owl-side records of the run (rerun E2 on the synced copies, the owl
#: sha256 check), pinned as written
OWL_RECORD_SHA = {
    'e2_owl/check_record.json': '1f1b9c8e00cfb731b872d8f74a6846cc0086f8f1a893be2f421a26802da9f62e',
    'e2_owl_h5/check_record.json':
        '090473376f7d6c329a95c6ae5068b47a72595cbae8b002cff7d38d7d4184ef11',
    'sha256_check/sha256_check.json':
        '375a70e76fd1841998ddb89970b42b8c34aeb64604b1b2c9524c0e6fc09af64d'}
#: files of the list that stay on the cluster (SB4) or are regenerated on
#: owl (the snapshot tar, 26.6 MB, above the 3m cap of SB1)
STAY = frozenset([f'runs/seed{s}/{n}' for s in SEEDS for n in ('statepoint.150.h5', 'summary.h5')]
                 + ['meta/inputs/f76e7c5.tar'])
#: the only error lines the OpenMC logs hold (Open MPI's PMIx shared-memory
#: store under the cluster account; the P3a smoke had the same two)
PMIX_ERROR = re.compile(r'\[necluster worker \d:\d+\] PMIX ERROR: NO-PERMISSIONS in file '
                        r'dstore_base\.c at line (237|246)')

#: gate values of record, re-derived by this module (exact doubles of
#: gates.json at d677a5d5...; compared below with this module's numbers)
GATE_VALUES = {
    'R2.k_combined': 3.397282455352979e-14, 'R2.lambda_eff_s': 3.441691376337985e-14,
    'R2.beta_eff': 0.0,
    'R3.z': 0.4048985733585635, 'R3.C1.z': 0.409494505358747,
    'R4.z': 0.6818240513788483, 'R4.refinement': 0.00142669044828736,
    'R5.z': -0.5728792593648867,
    'R6.difference': -0.0008053864184941473, 'R6.bound': 0.0009962915868202186,
    'XB1.z': 2.1522751776638427,
    'XB2.beta': 0.30587826357556636, 'XB2.lambda': 0.20937670906719047,
    'XB2.X6': 0.37288230403944633, 'XB2.901': 0.3448584035160736,
    'XB2.902': 1.0777571688996255,
    'CG1.T_proj_s': 16910.73985089876, 'CG1.P_rep_s': 3357.974258484975,
    'CG1.C_s': 21138.424813623453,
}

# ------------------------------------------------------------------ helpers


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """Code that runs git (the tool, the snapshot check) gets no GIT_*."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256_file(path) -> str:
    st = os.stat(path)
    return _sha256_cached(str(Path(path).resolve()), st.st_size, st.st_mtime_ns, st.st_ino)


@lru_cache(maxsize=None)
def _sha256_cached(path: str, size: int, mtime_ns: int, ino: int) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def utc(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00'))


def close(a, b, rtol, what=''):
    """|a - b| <= rtol |b| (b the own value), with a message."""
    assert abs(a - b) <= rtol * abs(b), f'{what}: record {a!r} vs own {b!r}'


def replica_stats(values) -> dict:
    """Def. D4: mean, sd (ddof 1), se = sd/sqrt(R), by the statistics module."""
    v = [float(x) for x in values]
    sd = statistics.stdev(v)
    return {'mean': statistics.fmean(v), 'sd': sd, 'se': sd / math.sqrt(len(v)), 'n': len(v)}


def z_two(m1, se1, m2, se2) -> tuple:
    """(difference m1 - m2, sigma, z = difference/sigma)."""
    d = m1 - m2
    s = math.sqrt(se1 ** 2 + se2 ** 2)
    return d, s, d / s


# ------------------------------------------------------------------ own P3 convention

#: born types 0 = prompt-born, 1..6 = delayed family i (orientation 11.1)
N_TYPES = 7
GROUPINGS = {'blind': ((0, 1, 2, 3, 4, 5, 6),), 'pooled': ((0,), (1, 2, 3, 4, 5, 6)),
             'family': tuple((t,) for t in range(N_TYPES))}


def production_by_type(nu, de) -> np.ndarray:
    """M[i, j, d, b]: type-i births in bin d produced by type-j births in b
    per total source neutron (orientation 11.2): i = 0 is nu-fission minus
    the delayed families, i >= 1 the family-i delayed-nu-fission; nu is
    M_bt_nu (j, d, b), de is M_bt_del (j, d, b, f)."""
    out = np.empty((de.shape[-1] + 1,) + nu.shape)
    out[0] = nu - de.sum(axis=-1)
    out[1:] = np.moveaxis(de, -1, 0)
    return out


def moment_rows(nu_mom, del_mom) -> np.ndarray:
    """R[i, n, d]: moment n of type-i production in d summed over all
    births (11.5): families from M_del_mom, type 0 the total less them."""
    dl = del_mom.sum(axis=2)                                  # (n, d, f)
    out = np.empty((dl.shape[-1] + 1,) + nu_mom.shape[:2])
    out[1:] = np.moveaxis(dl, -1, 0)
    out[0] = nu_mom.sum(axis=2) - dl.sum(axis=-1)
    return out


def perron_left(K: np.ndarray) -> tuple:
    """(k, psi): the dominant eigenvalue of K and its left eigenvector,
    scaled to max 1 (numpy.linalg.eig of K^T)."""
    w, vl = np.linalg.eig(K.T)
    i = int(np.argmax(w.real))
    assert w[i].imag == 0.0
    v = vl[:, i].real
    v = v / v[np.argmax(np.abs(v))]
    assert v.min() >= -1e-10, v.min()
    return float(w[i].real), v


def birth_fractions(M) -> np.ndarray:
    """s[i, d] = sum_{j,b} M_i^(j)[d, b] / sum(M) (stationarity, 11.2)."""
    return M.sum(axis=(1, 3)) / M.sum()


def p3_parameters(M, R, grouping: str) -> dict:
    """The P3 convention on one mesh and grouping (10.3, 11.5, 12.4):
    K[g <- h] = (sum_{i in g, j in h} M_i^(j)) diag(1/s^(h)) on the bins with
    s^(h) > 0; psi its left Perron vector; beta over the active columns,
    birth-fraction weighted; Lambda from the moment rows of all births,
    divided by k; importance ratios weighted by the births."""
    groups = GROUPINGS[grouping]
    n = M.shape[-1]
    total = M.sum()
    s = birth_fractions(M)
    sg = np.array([s[list(g)].sum(axis=0) for g in groups])
    active = [np.flatnonzero(sg[h] > 0) for h in range(len(groups))]
    blocks = [[M[np.ix_(list(gi), list(gj))].sum(axis=(0, 1))[np.ix_(active[a], active[b])]
               / sg[b][active[b]] for b, gj in enumerate(groups)] for a, gi in enumerate(groups)]
    k, psi = perron_left(np.block(blocks))
    imp, off = [], 0
    for h in range(len(groups)):
        v = np.zeros(n)
        v[active[h]] = psi[off:off + active[h].size]
        off += active[h].size
        imp.append(v)
    gof = {t: g for g, ts in enumerate(groups) for t in ts}
    prod = np.zeros((M.shape[0], n))
    for h, gj in enumerate(groups):
        prod += M[:, list(gj)][..., active[h]].sum(axis=(1, 3))
    w = np.array([imp[gof[i]] @ prod[i] for i in range(M.shape[0])])
    lam = (sum(imp[gof[i]] @ R[i, 1] for i in range(M.shape[0]))
           / (k * sum(imp[gof[i]] @ R[i, 0] for i in range(M.shape[0]))))
    mean_imp = [imp[gof[i]] @ s[i] / s[i].sum() if s[i].sum() > 0 else math.nan
                for i in range(M.shape[0])]
    mean_delayed = sum(imp[gof[i]] @ s[i] for i in range(1, M.shape[0])) / s[1:].sum()
    unweighted = (imp[gof[1]][active[gof[1]]].mean() / imp[gof[0]][active[gof[0]]].mean())
    return {'k': k, 'beta': float(w[1:].sum() / w.sum()),
            'beta_by_family': [float(x) for x in w[1:] / w.sum()],
            'lambda_s': float(lam), 'n_states': int(off),
            'k_over_sum_production_minus_1': k / total - 1.0,
            'importance_ratio_delayed_over_prompt': float(mean_delayed / mean_imp[0]),
            'importance_ratio_family_over_prompt': [float(x / mean_imp[0]) for x in mean_imp[1:]],
            'importance_ratio_unweighted': float(unweighted)}


def prompt_k(M) -> float:
    """k_p = rho(A_pp) (12.9): prompt production by prompt-born births per
    prompt-born birth, on the bins with prompt-born births."""
    s0 = birth_fractions(M)[0]
    act = np.flatnonzero(s0 > 0)
    app = M[0, 0][np.ix_(act, act)] / s0[act]
    return float(np.max(np.linalg.eigvals(app).real))


def weighted_median(x, w) -> float:
    """The smallest value whose cumulative weight reaches half the total."""
    o = np.argsort(x, kind='stable')
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def column_statistics(nu, nu_std, M, n_hist) -> dict:
    """R7 per born type (11.2): status 1 sampled (births and production), 2
    empty (births, no production), 3 dropped (production, no births), 0
    none; the column relative error sqrt(sum_d std^2)/sum_d mean (-1 where
    nothing was tallied); shares, expected histories and medians."""
    s = birth_fractions(M)
    out = {}
    for t in range(nu.shape[0]):
        col = nu[t].sum(axis=0)
        births, prod = s[t] > 0, col > 0
        status = np.select([births & prod, births, prod], [1, 2, 3], 0).astype(np.int8)
        rel = np.full(col.shape, -1.0)
        rel[prod] = np.sqrt((nu_std[t] ** 2).sum(axis=0))[prod] / col[prod]
        w, samp = s[t], status == 1
        if not births.any():                       # a born type without births
            out[t] = {'status': status, 'rel': rel, 'n_columns_with_births': 0,
                      'n_dropped': int((status == 3).sum())}
            continue
        out[t] = {
            'status': status, 'rel': rel, 'n_sampled': int(samp.sum()),
            'n_empty': int((status == 2).sum()), 'n_dropped': int((status == 3).sum()),
            'n_columns_with_births': int(births.sum()), 'birth_share': float(w.sum()),
            'birth_share_in_empty_columns': float(w[status == 2].sum() / w.sum()),
            'expected_histories': float(w.sum() * n_hist),
            'expected_histories_per_sampled_column_median': float(np.median(w[samp] * n_hist)),
            'column_rel_error_birth_weighted_median': weighted_median(rel[samp], w[samp]),
            'birth_share_in_columns_rel_error_lt_10pct':
                float(w[samp & (rel < 0.1)].sum() / w.sum()),
            'production_per_birth': float(nu[t].sum() / w.sum()),
            'total_production_rel_error_no_cov': float(np.sqrt((nu_std[t] ** 2).sum())
                                                       / nu[t].sum()),
            'dropped_production_fraction': float(col[status == 3].sum() / col.sum())}
    return out


def delayed_births_per_fueled_bin(M, fueled, n_hist) -> dict:
    x = birth_fractions(M)[1:].sum(axis=0)[fueled] * n_hist
    return {'max': float(x.max()), 'median': float(np.median(x)), 'min': float(x.min()),
            'n_below_1': int((x < 1).sum()), 'n_fueled': int(fueled.sum())}


# ------------------------------------------------------------------ own E3

#: per-mesh tallied arrays and their axes (orientation 10.1, 11.1): m moment,
#: d dest, b born, f family, t born type
MESH_STEMS = {
    'nu_fission_mom': 'mdb', 'prompt_nu_fission_mom': 'mdb', 'delayed_nu_fission_mom': 'mdbf',
    'nu_fission_tl': 'db', 'absorption': 'db', 'inverse_velocity': 'd',
    'bt_nu_fission': 'tdb', 'bt_prompt_nu_fission': 'tdb', 'bt_delayed_nu_fission': 'tdbf',
    'bt_absorption_mom': 'tmdb'}
#: collision-estimator production arrays: no dest row outside the salt
COLLISION_PRODUCTION = ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
                        'bt_nu_fission', 'bt_prompt_nu_fission', 'bt_delayed_nu_fission')


def coarse_of_fine(fine: dict, coarse: dict) -> np.ndarray:
    """C1 bin of every C2 bin by its centre (one azimuthal bin, r fastest)."""
    rf, zf = np.asarray(fine['r_edges']), np.asarray(fine['z_edges'])
    rc, zc = np.asarray(coarse['r_edges']), np.asarray(coarse['z_edges'])
    ir = np.searchsorted(rc, 0.5 * (rf[:-1] + rf[1:]), side='right') - 1
    iz = np.searchsorted(zc, 0.5 * (zf[:-1] + zf[1:]), side='right') - 1
    assert (ir >= 0).all() and (ir < rc.size - 1).all() and (iz >= 0).all()
    return (ir[None, :] + coarse['nr'] * iz[:, None]).ravel()       # d = ir + nr*iz


def aggregate(x, axes: str, cmap: np.ndarray, n_coarse: int) -> np.ndarray:
    P = np.zeros((n_coarse, cmap.size))
    P[cmap, np.arange(cmap.size)] = 1.0
    for ax, name in enumerate(axes):
        if name in 'db':
            x = np.moveaxis(np.tensordot(P, x, axes=([1], [ax])), 0, ax)
    return x


def e3_values(a: dict, manifest: dict) -> dict:
    """E3 (a)-(d) of one export with this module's code."""
    out = {'a': {}, 'b': {}, 'c': {}, 'd': {}, 'd_tl': {}}
    g = float(a['nu_fission_global_mean'])
    for k in ('C2', 'C1'):
        out['a'][k] = abs(float(a[f'{k}_bt_nu_fission_mean'].sum()) - g) / abs(g)
    cmap = coarse_of_fine(manifest['meshes']['C2'], manifest['meshes']['C1'])
    n1 = manifest['meshes']['C1']['n_bins']
    for stem, axes in MESH_STEMS.items():
        c1 = a[f'C1_{stem}_mean']
        agg = aggregate(a[f'C2_{stem}_mean'], axes, cmap, n1)
        out['b'][stem] = float(np.abs(agg - c1).max() / np.abs(c1).max())
    for k in ('C2', 'C1'):
        for x, ref in (('bt_nu_fission', 'nu_fission_mom'),
                       ('bt_prompt_nu_fission', 'prompt_nu_fission_mom'),
                       ('bt_delayed_nu_fission', 'delayed_nu_fission_mom')):
            r = a[f'{k}_{ref}_mean'][0]
            out['c'][f'{k}.{x}'] = float(np.abs(a[f'{k}_{x}_mean'].sum(axis=0) - r).max()
                                         / np.abs(r).max())
        fueled = a[f'{k}_salt_volume_cm3'] > FUELED_TAU * a[f'{k}_bin_volume_cm3']
        off = np.flatnonzero(~fueled)
        n = {'fueled_bins_equal': bool(np.array_equal(fueled, a[f'{k}_fueled_bins'] == 1)),
             'n_outside': int(off.size),
             'birth_fraction': int(np.count_nonzero(a[f'{k}_birth_fraction'][off])),
             'bt_birth_fraction': int(np.count_nonzero(a[f'{k}_bt_birth_fraction'][:, off]))}
        for stem, axes in MESH_STEMS.items():
            x = a[f'{k}_{stem}_mean']
            if 'b' in axes:
                n[f'{stem}.born'] = int(np.count_nonzero(np.take(x, off, axis=axes.index('b'))))
            if stem in COLLISION_PRODUCTION:
                n[f'{stem}.dest'] = int(np.count_nonzero(np.take(x, off, axis=axes.index('d'))))
        out['d'][k] = n
        tl = a[f'{k}_nu_fission_tl_mean']
        out['d_tl'][k] = float(np.abs(tl[off]).max() / np.abs(tl).max())
    return out


def e3_pass(v: dict) -> bool:
    counts = [c for d in v['d'].values() for key, c in d.items()
              if key not in ('n_outside', 'fueled_bins_equal')]
    return (max(v['a'].values()) <= E3_RTOL and max(v['b'].values()) <= E3_RTOL
            and max(v['c'].values()) <= E3_RTOL and max(v['d_tl'].values()) <= E3_RTOL
            and not any(counts) and all(d['fueled_bins_equal'] for d in v['d'].values()))


# ------------------------------------------------------------------ own caps and reading rules

RATE_RE = re.compile(r'Calculation Rate \((inactive|active)\)\s*=\s*([0-9.eE+-]+) '
                     r'particles/second')


def log_rates(text: str) -> dict:
    """The two calculation rates of an OpenMC log (particles/s)."""
    found = dict((k, float(v)) for k, v in RATE_RE.findall(text))
    assert set(found) == {'inactive', 'active'}, found
    return found


def cg1(rates_a: dict, wall_a: float, wall_b: float) -> dict:
    """4.5: P_rep = 1e5 x 50/r_in(a) + 1e5 x 100/r_act(a); T_proj = W(a) +
    W(b) + 5 P_rep (total worker time); proceed iff T_proj <= 16 h;
    C = min(1.25 T_proj, 20 h)."""
    p = 1e5 * 50 / rates_a['inactive'] + 1e5 * 100 / rates_a['active']
    t = wall_a + wall_b + 5 * p
    return {'P_rep_s': p, 'T_proj_s': t, 'proceed': t <= CG1_LIMIT_S,
            'C_s': min(CAP_FACTOR * t, CAP_MAX_S)}


def cg2_prior(seed: int, runs: dict, wall_pair: float, p_rep: float) -> float:
    """4.5 CG2: W_committed at the start of replica ``seed`` = the walls of
    the finished P3 runs (the pair and every replica whose run ended
    before) plus P_rep for each replica running at that moment. ``runs``
    maps seed -> (start, end, wall)."""
    t0 = runs[seed][0]
    w = wall_pair
    for q, (s, e, wall) in sorted(runs.items()):
        if q == seed:
            continue
        if e <= t0:
            w += wall
        elif s <= t0:
            w += p_rep
    return w


def i5_data_files(path) -> dict:
    """DX1's reference: I5's data files, from the P1 baseline record of
    record only (its sha256, fact Z8); any other record is refused."""
    assert sha256_file(path) == BASELINE_SHA, f'{path} is not the P1 baseline record of record'
    return read_json(path)['I5']['values']['data_files']


def e1_field_matches(field: str, e1, worker) -> bool:
    """The E1 reading of 2026-10-20: every compared field equal, except the
    gcc and cc first lines, which may differ by exactly (Red Hat
    11.5.0-15) -> (Red Hat 11.5.0-16)."""
    if e1 == worker:
        return True
    return (field in GCC_FIELDS and isinstance(e1, str) and isinstance(worker, str)
            and e1.count(GCC_OLD) == 1 and worker == e1.replace(GCC_OLD, GCC_NEW))


def xb1(ks, k_ref, sd_ref) -> dict:
    """XB1: z = |kbar - k_I5| / sqrt(se_P3^2 + sd_I5^2), se_P3 = sd (ddof 1)/
    sqrt(R); z <= 2 consistent, 2 < z <= 3 recorded, z > 3 false."""
    st = replica_stats(ks)
    d, s, z = z_two(st['mean'], st['se'], k_ref, sd_ref)
    return {'k_P3_mean': st['mean'], 'se_P3': st['se'], 'difference': d, 'sigma': s,
            'z': abs(z), 'pass': abs(z) <= XB1_LIMIT,
            'band': ('consistent' if abs(z) <= XB1_CONSISTENT else
                     'recorded' if abs(z) <= XB1_LIMIT else 'stop')}


def lease_walk(events: list) -> dict:
    """SH2/SH4 from the lease log in file order: no worker taken twice, no
    release of a lease not held; the largest number held at once."""
    held, most, order = set(), 0, []
    for e in events:
        w = e['worker_index']
        if e['event'] == 'taken':
            assert w not in held, ('taken twice', e)
            held.add(w)
            most = max(most, len(held))
            order.append((w, e['job']))
        else:
            assert e['event'] == 'released' and w in held, ('release without lease', e)
            held.discard(w)
    return {'max_held': most, 'held_at_end': sorted(held), 'taken': order}


def parse_sha256sums(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        assert m, line
        assert m.group(2) not in out, m.group(2)
        out[m.group(2)] = m.group(1)
    return out


def check_sha256sums(entries: dict, owl_path, *, export_seeds=SEEDS, stay=STAY) -> dict:
    """R1's sha256 list (and MP7): every listed file present on owl verifies;
    absent only ``stay``; the list holds each export's three files, the E2
    records of each export and of the replica set, and the lease log,
    which must equal the owl copy and end with the release of the last job
    (the replica-set E2), so the list was written after the last export."""
    verified, absent = 0, []
    for rel, want in sorted(entries.items()):
        if rel.startswith('tree/'):
            continue
        p = owl_path(rel)
        if p is not None and readable_file(p):
            assert sha256_file(p) == want, rel
            verified += 1
        else:
            absent.append(rel)
    assert set(absent) <= set(stay), sorted(set(absent) - set(stay))
    for s in export_seeds:
        for n in ('manifest.json', 'tfm_msre_matrices.npz', 'tfm_msre_matrices.h5'):
            assert f'exports/seed{s}/{n}' in entries, (s, n)
        assert f'meta/checks/e2_seed{s}/check_record.json' in entries, s
    for n in ('e2_replica_set', 'e2_replica_set_h5'):
        assert f'meta/checks/{n}/check_record.json' in entries, n
    assert 'meta/leases.jsonl' in entries
    lp = owl_path('meta/leases.jsonl')
    assert lp is not None and sha256_file(lp) == entries['meta/leases.jsonl']
    last = json.loads(Path(lp).read_text().splitlines()[-1])
    assert last['event'] == 'released' and last['job'] == 'e2set', last
    assert any(r.startswith('meta/env/') for r in entries)
    assert any(r.startswith('meta/inputs/') for r in entries)
    return {'verified': verified, 'absent': absent}


# ================================================================ synthetic (CI)

def test_own_p3_parameters_on_a_closed_form_one_bin_operator():
    """p3_parameters on one bin, pooled: prompt-born births produce p0
    prompt and q delayed births each, delayed-born births r and u, so
    K = [[p0, r], [q, u]] per birth, k its Perron root (the 2x2 quadratic),
    the births (s_p, s_d) its right vector and psi_d/psi_p = (k - p0)/q its
    left one; beta, Lambda, the family split and the importance ratio of
    11.5 by hand; blind and k_p = p0 too."""
    p0, q, r, u = 0.95, 0.007, 0.8, 0.05          # per-birth productions
    k = 0.5 * (p0 + u + math.sqrt((p0 - u) ** 2 + 4 * q * r))
    # right Perron vector: births (s_p, s_d) with s_d/s_p = q/(k - u)
    sp, sd_ = 1.0, q / (k - u)
    tot = sp + sd_
    sp, sd_ = sp / tot, sd_ / tot
    # per total source neutron: M_i^(j) = (per-birth production) x s_j;
    # delayed production split over families 1 and 3 by 0.4 / 0.6 (prompt-
    # born) and 0.7 / 0.3 (delayed-born, all born as family 2)
    nu = np.zeros((N_TYPES, 1, 1))
    de = np.zeros((N_TYPES, 1, 1, 6))
    nu[0, 0, 0] = (p0 + q) * sp
    de[0, 0, 0, 0], de[0, 0, 0, 2] = 0.4 * q * sp, 0.6 * q * sp
    nu[2, 0, 0] = (r + u) * sd_
    de[2, 0, 0, 0], de[2, 0, 0, 2] = 0.7 * u * sd_, 0.3 * u * sd_
    M = production_by_type(nu, de)
    # moment rows: time moments of prompt production 2e-4 s and delayed 1e-3 s per birth
    tp, td = 2.0e-4, 1.0e-3
    nu_mom = np.zeros((3, 1, 1))
    del_mom = np.zeros((3, 1, 1, 6))
    nu_mom[0, 0, 0] = M[0].sum() + M[1:].sum()
    del_mom[0, 0, 0, :] = M[1:, :, 0, 0].sum(axis=1)
    nu_mom[1, 0, 0] = tp * M[0].sum() + td * M[1:].sum()
    del_mom[1, 0, 0, :] = td * M[1:, :, 0, 0].sum(axis=1)
    R = moment_rows(nu_mom, del_mom)
    p = p3_parameters(M, R, 'pooled')
    # left eigenvector of K = [[p0, r], [q, u]]: psi K = k psi -> psi_d/psi_p = (k - p0)/q
    psi_p, psi_d = 1.0, (k - p0) / q
    prod_p = psi_p * (p0 * sp + r * sd_)       # prompt production rows, importance-weighted
    prod_d = psi_d * (q * sp + u * sd_)
    beta = prod_d / (prod_p + prod_d)
    lam = (psi_p * tp * (p0 * sp + r * sd_) + psi_d * td * (q * sp + u * sd_)) / (
        k * (prod_p + prod_d))
    assert p['n_states'] == 2
    assert math.isclose(p['k'], k, rel_tol=1e-13)
    assert math.isclose(p['beta'], beta, rel_tol=1e-12)
    assert math.isclose(p['lambda_s'], lam, rel_tol=1e-12)
    fam = [0.4 * q * sp + 0.7 * u * sd_, 0.0, 0.6 * q * sp + 0.3 * u * sd_, 0.0, 0.0, 0.0]
    for x, y in zip(p['beta_by_family'], fam):
        assert math.isclose(x, psi_d * y / (prod_p + prod_d), rel_tol=1e-12, abs_tol=1e-300)
    assert math.isclose(p['importance_ratio_delayed_over_prompt'], psi_d / psi_p, rel_tol=1e-12)
    assert abs(p['k_over_sum_production_minus_1']) < 1e-14      # k = sum M: s is stationary
    # blind: one importance, beta = the unweighted delayed fraction
    b = p3_parameters(M, R, 'blind')
    assert math.isclose(b['beta'], M[1:].sum() / M.sum(), rel_tol=1e-12)
    assert math.isclose(b['k'], M.sum(), rel_tol=1e-13)
    # k_p = rho(A_pp) = p0
    assert math.isclose(prompt_k(M), p0, rel_tol=1e-13)


def test_own_parameters_ignore_bins_without_births_and_keep_empty_columns():
    """Two bins; bin 1 holds no prompt-born births: its prompt-born column
    is not a state (no 1/s), and an empty delayed column (births, no
    production) stays a zero column: removing its births changes k."""
    nu = np.zeros((N_TYPES, 2, 2))
    de = np.zeros((N_TYPES, 2, 2, 6))
    nu[0, :, 0] = [0.9, 0.05]           # prompt-born in bin 0 only
    de[0, 0, 0, 1], de[0, 1, 0, 1] = 0.004, 0.002
    nu[2, 0, 1] = 0.003                 # family-2-born in bin 1 produce in bin 0
    M = production_by_type(nu, de)
    s = birth_fractions(M)
    assert s[0, 1] > 0 and s[2, 0] > 0      # prompt births in bin 1 (from row 1), delayed in 0
    R = moment_rows(np.stack([nu.sum(axis=0)] * 3), np.stack([de.sum(axis=0)] * 3))
    p = p3_parameters(M, R, 'pooled')
    # states: prompt-born in bins {0, 1}, delayed-born in bins {0, 1}
    assert p['n_states'] == 4
    st = column_statistics(nu, np.zeros_like(nu), M, 10.0)
    assert st[0]['status'].tolist() == [1, 2]        # bin 1 prompt-born: births, no production
    assert st[2]['status'].tolist() == [2, 1]
    assert st[0]['n_empty'] == 1 and st[0]['birth_share_in_empty_columns'] > 0


@pytest.mark.parametrize('ks,kref,sdref', [
    ((1.0, 1.0, 1.0, 1.0, 3.0), 1.0, 0.1),          # mean 1.4, sd sqrt(0.8) = 0.894
    ((0.99, 0.991, 0.992, 0.989, 0.9905), 0.9913, 1.5e-4)])
def test_xb1_by_hand(ks, kref, sdref):
    """XB1 by hand: mean, sd with ddof 1 by explicit sums, se = sd/sqrt(5)."""
    n = len(ks)
    m = sum(ks) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in ks) / (n - 1))
    z = abs(m - kref) / math.sqrt((sd / math.sqrt(n)) ** 2 + sdref ** 2)
    assert math.isclose(xb1(ks, kref, sdref)['z'], z, rel_tol=1e-12)


def test_xb1_bands_at_the_thresholds():
    """z = 2 is consistent, the next double above is recorded; z = 3 passes
    (recorded), the next double above is a stop (pass false). Dyadic data:
    replicas (0, 0, 0, 0, 0) make se = 0, so z = |kbar - k_ref|/sd_ref
    exactly."""
    zero = (0.0,) * 5
    assert xb1(zero, 2.0, 1.0)['band'] == 'consistent'
    assert xb1(zero, math.nextafter(2.0, 3.0), 1.0)['band'] == 'recorded'
    r = xb1(zero, 3.0, 1.0)
    assert r['band'] == 'recorded' and r['pass'] is True
    r = xb1(zero, math.nextafter(3.0, 4.0), 1.0)
    assert r['band'] == 'stop' and r['pass'] is False


def test_cg1_and_cg2_by_hand():
    """CG1 at the card's planning rates (tnas row of 4.5: 12074 and 3506
    /s; the pair 0.04 h) and CG2 on a three-replica timeline: a replica
    running at a start adds P_rep, a finished one its wall."""
    c = cg1({'inactive': 12074.0, 'active': 3506.0}, 72.0, 72.0)
    assert math.isclose(c['P_rep_s'], 5e6 / 12074 + 1e7 / 3506, rel_tol=1e-15)
    assert math.isclose(c['T_proj_s'] / 3600, 4.6, abs_tol=0.05)       # card: 4.6 h
    assert c['proceed'] and c['C_s'] == CAP_FACTOR * c['T_proj_s']
    big = cg1({'inactive': 100.0, 'active': 100.0}, 0.0, 0.0)
    assert not big['proceed'] and big['C_s'] == CAP_MAX_S
    # MP2 (iii): 18 h of projected worker time is a stop, though three
    # workers would each carry only 6 h of wall
    per = cg1({'inactive': 1e5 * 50 / 3600.0, 'active': 1e5 * 100 / (2.6 * 3600.0)}, 0.0, 0.0)
    assert math.isclose(per['T_proj_s'], 18 * 3600.0, rel_tol=1e-12)
    assert per['proceed'] is False and per['T_proj_s'] / 3 <= CG1_LIMIT_S
    runs = {1: (0.0, 100.0, 90.0), 2: (10.0, 120.0, 105.0), 3: (110.0, 300.0, 180.0)}
    assert cg2_prior(1, runs, 5.0, 50.0) == 5.0
    assert cg2_prior(2, runs, 5.0, 50.0) == 55.0                 # replica 1 running
    assert cg2_prior(3, runs, 5.0, 50.0) == 5.0 + 90.0 + 50.0    # 1 finished, 2 running


def test_e1_reading_rule():
    """MP6: the gcc and cc first lines may move -15 -> -16 only; any other
    difference, another version, the reverse move, or the same move in
    another field does not match."""
    e1 = 'gcc (GCC) 11.5.0 20240719 (Red Hat 11.5.0-15)'
    assert e1_field_matches('compiler.gcc_first_line', e1, e1)
    assert e1_field_matches('compiler.gcc_first_line', e1, e1.replace('-15)', '-16)'))
    assert e1_field_matches('compiler.cc_first_line', e1.replace('gcc', 'cc', 1),
                            e1.replace('gcc', 'cc', 1).replace('-15)', '-16)'))
    assert not e1_field_matches('compiler.gcc_first_line', e1, e1.replace('-15)', '-17)'))
    assert not e1_field_matches('compiler.gcc_first_line', e1.replace('-15)', '-16)'), e1)
    assert not e1_field_matches('compiler.gcc_first_line', e1,
                                e1.replace('-15)', '-16)').replace('20240719', '20240720'))
    assert not e1_field_matches('cmake.first_line', e1, e1.replace('-15)', '-16)'))
    assert not e1_field_matches('cpu.cpu_count', 64, 63)


def test_dx1_reference_is_the_p1_baseline_record_only(tmp_path):
    """MP5: DX1 reads I5's data files from the P1 baseline record of record
    (by its sha256); another record (the P2 pilot's run record, or an edited
    baseline) is refused before any comparison."""
    other = tmp_path / 'msre_eigen_run.json'
    other.write_text(json.dumps({'I5': {'values': {'data_files': {'files_sha256': {}}}}}))
    with pytest.raises(AssertionError, match='not the P1 baseline record'):
        i5_data_files(other)


def test_lease_walk():
    ev = [{'event': 'taken', 'worker_index': 0, 'job': 'a'},
          {'event': 'taken', 'worker_index': 1, 'job': 'b'},
          {'event': 'released', 'worker_index': 0, 'job': 'a'},
          {'event': 'taken', 'worker_index': 0, 'job': 'c'}]
    assert lease_walk(ev)['max_held'] == 2
    with pytest.raises(AssertionError):
        lease_walk(ev + [{'event': 'taken', 'worker_index': 1, 'job': 'd'}])
    with pytest.raises(AssertionError):
        lease_walk([{'event': 'released', 'worker_index': 3, 'job': 'x'}])


def _fake_tree(tmp: Path, *, late_export=False, drop_meta=False, stale_lease=False) -> tuple:
    """A cluster run tree in miniature and its SHA256SUMS: one export, its E2
    record, the replica-set E2, env and inputs, the lease log ending with
    the replica-set E2. late_export: the list was written before the export
    and its E2 existed (MP7); drop_meta: meta/ not listed; stale_lease: the
    lease log grew after the list."""
    files = {'exports/seed1/manifest.json': b'{}', 'exports/seed1/tfm_msre_matrices.npz': b'n',
             'exports/seed1/tfm_msre_matrices.h5': b'h',
             'meta/checks/e2_seed1/check_record.json': b'{}',
             'meta/checks/e2_replica_set/check_record.json': b'{}',
             'meta/checks/e2_replica_set_h5/check_record.json': b'{}',
             'meta/env/worker0_vs_E1.json': b'{}', 'meta/inputs/baseline_record.json': b'{}',
             'meta/leases.jsonl': (b'{"event": "taken", "worker_index": 2, "job": "replica-set"}\n'
                                   b'{"event": "released", "worker_index": 2, "job": "e2set"}\n')}
    listed = dict(files)
    if late_export:
        for k in [k for k in listed if 'seed1' in k]:
            del listed[k]
    if drop_meta:
        listed = {k: v for k, v in listed.items() if not k.startswith('meta/')}
    for rel, data in files.items():
        p = tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    entries = {rel: sha256_bytes(data) for rel, data in listed.items()}
    if stale_lease:
        (tmp / 'meta/leases.jsonl').write_bytes(
            files['meta/leases.jsonl'] + b'{"event": "taken", "worker_index": 1, "job": "x"}\n')
    return entries, (lambda rel: tmp / rel)


def test_sha256sums_check_and_mp7(tmp_path):
    """MP7 on a miniature tree: the list of record passes; written before
    the last export (its files and E2 record unlisted), without meta/, or
    with a lease log that grew afterwards, it is refused."""
    for i, kw in enumerate(({}, {'late_export': True}, {'drop_meta': True},
                            {'stale_lease': True})):
        d = tmp_path / str(i)
        entries, owl = _fake_tree(d, **kw)
        if not kw:
            assert check_sha256sums(entries, owl, export_seeds=(1,))['verified'] == len(entries)
        else:
            with pytest.raises(AssertionError):
                check_sha256sums(entries, owl, export_seeds=(1,))


# ================================================================ real data

def _git_main_runs() -> Path | None:
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    common = Path(p.stdout.strip())
    return (common if common.is_absolute() else ROOT / common).resolve().parent / '00runs'


_MARKER = P3_REL / 'gate_record' / 'manifest.json'


@lru_cache(maxsize=None)
def _records_root() -> Path | None:
    """The 00runs directory holding the P3 run of record: MSRNOISE_MSRE_P3_RECORDS
    if set, else 00runs of this checkout or of the main worktree of a linked
    one (git rev-parse --git-common-dir, without GIT_*)."""
    if os.environ.get(RECORDS_ENV):
        cands = [Path(os.environ[RECORDS_ENV])]
    else:
        cands = [ROOT / '00runs', _git_main_runs()]
    for c in cands:
        if c is not None and readable_file(c / _MARKER):
            return c
    return None


#: the files every real-data test reads (relative to the 00runs root)
_NEEDED = (
    [P3_REL / 'gate_record' / n for n in ('manifest.json', 'analysis/gates.json',
                                         'analysis/analysis.json', 'analysis/analysis.md')]
    + [P3_REL / r for r in OWL_RECORD_SHA]
    + [Path(OWL_TOP['meta']) / r for r in ('checks/SHA256SUMS', 'checks/cg1.json', 'leases.jsonl',
                                          'inputs/baseline_record.json')]
    + [Path(OWL_TOP['exports']) / f'seed{s}' / n for s in SEEDS
       for n in ('manifest.json', 'tfm_msre_matrices.npz')]
    + [Path(OWL_TOP['runs']) / f'seed{s}' / n for s in SEEDS
       for n in ('msre_eigen_run.json', 'msre_eigen_spec.json', 'run_info.json', 'run_stdout.log')]
    + [Path(OWL_TOP['pair']) / lab / n for lab in 'ab'
       for n in ('msre_eigen_run.json', 'msre_eigen_spec.json', 'run_info.json',
                 'run_stdout.log')])


@pytest.fixture(scope='module')
def p3():
    base = _records_root()
    if base is None:
        pytest.skip('the P3 run of record (00runs/tfm_msre/2026-10-20/p3-r1) is absent or '
                    'unreadable')
    for rel in _NEEDED:
        if not readable_file(base / rel):
            pytest.skip(f'the P3 record {rel} is absent or unreadable')
    top = {k: base / v for k, v in OWL_TOP.items()}
    gr = base / P3_REL / 'gate_record'
    d = {'base': base, 'p3': base / P3_REL, 'top': top, 'gate_dir': gr,
         'gates': read_json(gr / 'analysis' / 'gates.json'),
         'analysis': read_json(gr / 'analysis' / 'analysis.json'),
         'gate_manifest': read_json(gr / 'manifest.json'),
         'sums_text': (top['meta'] / 'checks' / 'SHA256SUMS').read_text(),
         'cg1': read_json(top['meta'] / 'checks' / 'cg1.json'),
         'leases': [json.loads(x) for x in
                    (top['meta'] / 'leases.jsonl').read_text().splitlines()],
         'baseline': read_json(top['meta'] / 'inputs' / 'baseline_record.json'),
         'exports': {s: top['exports'] / f'seed{s}' for s in SEEDS},
         'manifests': {s: read_json(top['exports'] / f'seed{s}' / 'manifest.json') for s in SEEDS},
         'runs': {}}
    for key, rd in [(s, top['runs'] / f'seed{s}') for s in SEEDS] + [
            (lab, top['pair'] / lab) for lab in 'ab']:
        d['runs'][key] = {'dir': rd, 'record': read_json(rd / 'msre_eigen_run.json'),
                          'spec': read_json(rd / 'msre_eigen_spec.json'),
                          'info': read_json(rd / 'run_info.json'),
                          'log': (rd / 'run_stdout.log').read_text()}
    d['sums'] = parse_sha256sums(d['sums_text'])
    yield d


def owl_path_of(p3: dict):
    """Map a SHA256SUMS path (cluster run root) to its owl copy, or None."""
    def f(rel: str):
        top, rest = rel.split('/', 1)
        return p3['top'][top] / rest if top in p3['top'] else None
    return f


def _load(path: Path, keys=None) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in (z.files if keys is None else keys)}


@pytest.fixture(scope='module')
def own(p3):
    """Every replica's values by this module's code, one export in memory
    at a time: the P3-convention parameters (C2 and C1; pooled and blind),
    k_p on C2, the column statistics, the delayed-born births per fueled
    bin, E3 (a)-(d), and the IFP and k_combined values of the export."""
    out = {}
    for s in SEEDS:
        a = _load(p3['exports'][s] / 'tfm_msre_matrices.npz')
        r = {'k_combined': float(a['k_combined_mean']),
             'beta_IFP': float(a['ifp_beta_num_mean']) / float(a['ifp_denom_mean']),
             'lambda_IFP_s': float(a['ifp_time_num_mean']) / (
                 float(a['ifp_denom_mean']) * float(a['k_combined_mean'])),
             'beta_IFP_family_fractions': (a['ifp_beta_num_by_family_mean']
                                           / a['ifp_beta_num_by_family_mean'].sum()).tolist(),
             'resolved': {}, 'columns': {}, 'births': {}}
        r['beta_IFP_by_family'] = [r['beta_IFP'] * x for x in r['beta_IFP_family_fractions']]
        for mesh in ('C2', 'C1'):
            M = production_by_type(a[f'{mesh}_bt_nu_fission_mean'],
                                   a[f'{mesh}_bt_delayed_nu_fission_mean'])
            R = moment_rows(a[f'{mesh}_nu_fission_mom_mean'],
                            a[f'{mesh}_delayed_nu_fission_mom_mean'])
            groups = ('pooled', 'blind', 'family') if FULL else ('pooled', 'blind')
            r['resolved'][mesh] = {g: p3_parameters(M, R, g) for g in groups}
            if mesh == 'C2':
                r['k_p'] = prompt_k(M)
            r['columns'][mesh] = column_statistics(a[f'{mesh}_bt_nu_fission_mean'],
                                                   a[f'{mesh}_bt_nu_fission_std'], M, N_HIST)
            r['columns'][mesh]['export_status'] = a[f'{mesh}_bt_column_status']
            r['columns'][mesh]['export_rel'] = a[f'{mesh}_bt_column_rel_error']
            r['bt_birth_fraction_diff'] = max(r.get('bt_birth_fraction_diff', 0.0), float(
                np.abs(birth_fractions(M) - a[f'{mesh}_bt_birth_fraction']).max()))
            r['births'][mesh] = delayed_births_per_fueled_bin(
                M, a[f'{mesh}_fueled_bins'] == 1, N_HIST)
            del M, R
        r['e3'] = e3_values(a, p3['manifests'][s])
        r['salt'] = {m: a[f'{m}_salt_volume_cm3'] for m in ('C2', 'C1')}
        r['bin_volume'] = {m: a[f'{m}_bin_volume_cm3'] for m in ('C2', 'C1')}
        out[s] = r
        del a
    return out


# ---------------------------------------------------------------- R1: the sha256 list

def test_r1_sha256_list_verifies_on_owl(p3):
    """R1: the cluster's SHA256SUMS (pinned) lists 613 files by top
    directory; every one brought to owl verifies; absent are only the five
    replica state points and summaries (SB4) and the snapshot tar (above
    SB1's cap, regenerated in the next test); MP7: the list holds every
    export, the E2 records and the lease log that ends with the last job;
    the owl copies hold nothing unlisted but SHA256SUMS itself."""
    assert sha256_file(p3['top']['meta'] / 'checks' / 'SHA256SUMS') == SHA256SUMS_SHA
    sums = p3['sums']
    counts = {}
    for rel in sums:
        counts[rel.split('/', 1)[0]] = counts.get(rel.split('/', 1)[0], 0) + 1
    assert counts == SHA256SUMS_COUNTS
    res = check_sha256sums(sums, owl_path_of(p3))
    assert sorted(res['absent']) == sorted(STAY)
    assert res['verified'] == len(sums) - SHA256SUMS_COUNTS['tree'] - len(STAY) == 210
    for top, d in p3['top'].items():
        on_owl = {f'{top}/{p.relative_to(d).as_posix()}' for p in d.rglob('*') if p.is_file()}
        assert on_owl - set(sums) == ({'meta/checks/SHA256SUMS'} if top == 'meta' else set())
    # the gate record and the owl-side records, pinned
    gm = p3['gate_dir'] / 'manifest.json'
    assert sha256_file(gm) == GATE_MANIFEST_SHA
    for name, want in p3['gate_manifest']['results'].items():
        assert sha256_file(p3['gate_dir'] / 'analysis' / name) == want, name
    for rel, want in OWL_RECORD_SHA.items():
        assert sha256_file(p3['p3'] / rel) == want, rel
    for s in SEEDS:
        man = p3['exports'][s] / 'manifest.json'
        assert sha256_file(man) == EXPORT_MANIFEST_SHA[s]
        assert sums[f'exports/seed{s}/manifest.json'] == EXPORT_MANIFEST_SHA[s]
        for n, want in p3['manifests'][s]['artifacts_sha256'].items():
            assert sums[f'exports/seed{s}/{n}'] == want, (s, n)
    exp = {f'~/git/noisedt-sim/00runs/{OWL_TOP["exports"]}/seed{s}': EXPORT_MANIFEST_SHA[s]
           for s in SEEDS}
    assert p3['gate_manifest']['inputs']['exports'] == exp
    assert p3['gate_manifest']['inputs']['baseline_record']['sha256'] == BASELINE_SHA
    assert sha256_file(p3['top']['meta'] / 'inputs' / 'baseline_record.json') == BASELINE_SHA
    for n, want in VOLUME_SHA.items():
        assert sums[f'meta/inputs/volumes/{n}'] == want


@lru_cache(maxsize=None)
def _snapshot() -> tuple | None:
    """(tar bytes, git --version) of git archive CODE_SHA, or None."""
    try:
        v = subprocess.run(['git', '--version'], capture_output=True, text=True, timeout=30,
                           env=_clean_env())
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', CODE_SHA],
                           capture_output=True, timeout=300, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0 or v.returncode != 0:
        return None
    return p.stdout, v.stdout.strip()


@lru_cache(maxsize=None)
def _snapshot_files() -> dict | None:
    snap = _snapshot()
    if snap is None:
        return None
    out = {}
    with tarfile.open(fileobj=io.BytesIO(snap[0])) as t:
        for m in t.getmembers():
            if m.isfile():
                out[m.name] = sha256_bytes(t.extractfile(m).read())
    return out


def test_r1_code_snapshot_is_the_commit(p3):
    """The tree the cluster ran is f76e7c5: the SHA256SUMS tree entries
    (without the 23 __pycache__ files the run wrote) are the commit's 369
    files with their blob contents' sha256; the snapshot tar of meta/inputs
    is git archive of the commit byte for byte (on the git that wrote it);
    the exports' code snapshots and every record's tool hashes are
    the commit's files."""
    files = _snapshot_files()
    if files is None:
        pytest.skip(f'git archive {CODE_SHA[:7]} is not available in this checkout')
    tree = {r[len('tree/'):]: h for r, h in p3['sums'].items() if r.startswith('tree/')}
    pyc = {r for r in tree if '/__pycache__/' in r}
    assert len(pyc) == 23 and all(r.endswith('.cpython-312.pyc') for r in pyc)
    assert {r: h for r, h in tree.items() if r not in pyc} == files
    assert len(files) == 369
    tar, gitv = _snapshot()
    if gitv == SNAPSHOT_GIT:
        assert sha256_bytes(tar) == SNAPSHOT_TAR_SHA == p3['sums']['meta/inputs/f76e7c5.tar']
    for s in SEEDS:
        snap = p3['manifests'][s]['code_snapshot_at_export']['files']
        assert len(snap) == 76 and all(files[f] == h for f, h in snap.items()), s
    for name, h in p3['gate_manifest']['tool']['tools_sha256'].items():
        assert files[f'tools/{name}'] == h, name
    for key, run in p3['runs'].items():
        for name, h in run['record']['tool']['tools_sha256'].items():
            assert files[f'tools/{name}'] == h, (key, name)


# ---------------------------------------------------------------- run records

def _label(rec) -> int:
    m = re.fullmatch(r'necluster worker (\d+)', rec['site_label'])
    assert m, rec['site_label']
    return int(m.group(1))


def test_run_records_of_record(p3):
    """Every run: spec (named build Z1, no build record, budget of record,
    seed, tally set, settings, the library pin), run record (site and
    label by worker index, the pre-run check on Z1, 12 threads, the cluster
    preflight PA4, the runtime libraries with libopenmc, no error, of
    record), run_info (exit 0, the inputs of the spec, the binary Z1), E8
    (peak RSS), DX3 (the interpreter), the log (no lost particle, errors
    only the two PMIx lines), and the replicas' export manifests (their
    chain files and the k_combined of their state points)."""
    i5_files = i5_data_files(p3['top']['meta'] / 'inputs' / 'baseline_record.json')
    assert i5_files == p3['baseline']['I5']['values']['data_files']
    for key, run in p3['runs'].items():
        rec, spec, info = run['record'], run['spec'], run['info']
        pair = key in ('a', 'b')
        assert spec['build_name'] == rec['build_name'] == 'necluster'
        assert spec['expected_build'] == NB and spec['build_record'] is None
        assert spec['of_record'] is True and rec['of_record'] is True
        budget = NEUTRALITY if pair else PRODUCTION
        assert spec['budget'] == budget and spec['budget_name'] == (
            'neutrality' if pair else 'production')
        st = spec['settings']
        assert (st['particles'], st['batches'], st['inactive']) == tuple(budget.values())
        assert st['seed'] == (1 if pair else key) and st['ifp_n_generation'] == 10
        assert spec['tally_set'] == rec['tally_set'] == ('ifp' if key == 'b' else 'full')
        assert spec['cross_sections_expected_sha256'] == XS
        assert rec['site'] == 'necluster' and rec['worker_index'] == _label(rec)
        assert rec['host']['hostname'] == rec['site_label'] == info['host']
        pc = rec['prerun_check']
        assert pc['pass'] is True and pc['build']['got'] == NB
        assert pc['build_of_record'] == {'name': 'necluster', 'expected': NB, 'equal': True}
        assert pc['cross_sections']['sha256'] == XS and pc['OMP_NUM_THREADS'] == '12'
        assert rec['host']['OMP_NUM_THREADS'] == rec['host']['OPENBLAS_NUM_THREADS'] == '12'
        pf = rec['preflight']
        assert pf['pass'] is True and pf['site'] == 'necluster'
        assert pf['load1'] <= LOAD_MAX and pf['load_max'] == LOAD_MAX
        assert pf['cpu_model'] == pf['cpu_model_expected'] == CPU_MODEL
        assert pf['openmc_processes'] == 0
        assert all(p['host'] == rec['site_label'] for p in pf['polls'])
        libs = rec['runtime_libraries']
        assert libs['ok'] is True and libs['n_libraries'] == 20 and not libs['not_found']
        lo = [x for x in libs['libraries'] if x['name'] == 'libopenmc.so']
        assert len(lo) == 1 and lo[0]['sha256'] == NB['libopenmc_sha256']
        assert rec['error'] is None
        assert rec['peak_rss_children_bytes'] <= E8_RSS_LIMIT
        assert rec['interpreter']['packages'] == DX3 and rec['interpreter']['python'] == '3.12.15'
        assert rec['log']['n_lost_lines'] == 0 and rec['log']['lost_lines'] == []
        assert all(PMIX_ERROR.fullmatch(x) for x in rec['log']['errors']), rec['log']['errors']
        assert info['returncode'] == 0 and info['wall_time_s'] > 0
        assert info['inputs_sha256'] == spec['inputs_sha256']
        assert {k: info['openmc_binary'][k] for k in ('sha256', 'commit_hash_printed')} == {
            'sha256': NB['executable_sha256'], 'commit_hash_printed': NB['commit_hash_printed']}
        assert info['openmc_binary']['libopenmc']['sha256'] == NB['libopenmc_sha256']
        assert info['cross_sections']['sha256'] == XS
        assert info['OMP_NUM_THREADS'] == '12'
        # DX1: the library index and the 80 data files as I5's record holds them
        df = rec['data_files']
        assert df['complete'] is True and df['library_sha256'] == XS == i5_files['library_sha256']
        assert len(df['files_sha256']) == 80 and df['files_sha256'] == i5_files['files_sha256']
        for n in ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml'):
            assert sha256_file(run['dir'] / n) == spec['inputs_sha256'][n], (key, n)
    for s in SEEDS:
        man, rec = p3['manifests'][s], p3['runs'][s]['record']
        assert (man['build_name'], man['run_site'], man['build_record']) == (
            'necluster', 'necluster', None)
        assert man['run_site_label'] == rec['site_label'] and man['of_record'] is True
        assert man['budget'] == {'n_batches': 150, 'n_inactive': 50, 'n_particles': 100000,
                                 'n_realizations': 100, 'seed': s}
        for k, n in (('run_info', 'run_info.json'), ('spec', 'msre_eigen_spec.json'),
                     ('run_record', 'msre_eigen_run.json')):
            assert man[k]['sha256'] == sha256_file(p3['runs'][s]['dir'] / n), (s, k)
        assert man['statepoint_sha256'] == p3['runs'][s]['info']['statepoints_sha256'][
            'statepoint.150.h5']
        assert man['run_wall_time_s'] == p3['runs'][s]['info']['wall_time_s']
        assert man['identities']['pass']['all'] is True
        assert man['statepoint_opt_in_attribute'] == {'dtype': 'int8', 'on': True, 'value': 1}
    # the pair's state points on owl are the ones its run_info names
    for lab in 'ab':
        info = p3['runs'][lab]['info']
        sp = p3['top']['pair'] / lab / 'statepoint.20.h5'
        if readable_file(sp):
            assert sha256_file(sp) == info['statepoints_sha256']['statepoint.20.h5'] == \
                PAIR_STATEPOINT_SHA[lab]


def test_dx2_generated_inputs_and_deck_c2(p3):
    """DX2: the owl-generated run directories equal the runs' inputs byte
    for byte (and the specs), and the deck c2 files the specs name are the
    blobs of f76e7c5 (sha256 and blob id)."""
    gen = p3['p3'] / 'generated'
    names = {**{s: f'seed{s}' for s in SEEDS}, 'a': 'pair_a', 'b': 'pair_b'}
    for key, run in p3['runs'].items():
        g = gen / names[key]
        if not readable_dir(g):
            pytest.skip(f'the generated directory {names[key]} is absent or unreadable')
        for n in ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml',
                  'msre_eigen_spec.json'):
            assert sha256_file(g / n) == sha256_file(run['dir'] / n), (key, n)
    files = _snapshot_files()
    if files is None:
        pytest.skip(f'git archive {CODE_SHA[:7]} is not available in this checkout')
    try:
        ls = subprocess.run(['git', '-C', str(ROOT), 'ls-tree', CODE_SHA,
                             'reactors/MSRE-OpenMC_c2/'], capture_output=True, text=True,
                            timeout=60, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        pytest.skip('git ls-tree is not available')
    blobs = {Path(line.split('\t')[1]).name: line.split()[2] for line in ls.stdout.splitlines()}
    for key, run in p3['runs'].items():
        deck = run['spec']['deck']['files']
        assert len(deck) == 5
        for n, v in deck.items():
            assert v['sha256'] == files[f'reactors/MSRE-OpenMC_c2/{n}'], (key, n)
            assert v['blob'] == blobs[n], (key, n)
        for n in ('geometry.xml', 'materials.xml'):
            assert run['spec']['inputs_sha256'][n] == deck[n]['sha256']


def test_dx2_eigen_generate_regenerates_the_run_inputs(p3, tmp_path):
    """DX2: eigen generate of this tree (--build necluster, the P1 volume
    and baseline records the runs used, deck c2 of this tree) writes the
    seven run directories' four inputs byte for byte and their specs'
    meshes, tallies, budgets, settings, pins and deck hash."""
    vol = p3['top']['meta'] / 'inputs' / 'volumes'
    bl = p3['top']['meta'] / 'inputs' / 'baseline_record.json'
    if not (readable_file(vol / 'volumes.npz') and readable_file(vol / 'volume_record.json')):
        pytest.skip('the P1 volume record copy is absent or unreadable')
    env = {**_clean_env(), 'PYTHONPATH': str(ROOT / 'src')}
    for key, run in p3['runs'].items():
        out = tmp_path / f'gen_{key}'
        budget = 'neutrality' if key in ('a', 'b') else 'production'
        seed = 1 if key in ('a', 'b') else key
        cmd = [sys.executable, str(TOOL), 'eigen', 'generate', '--budget', budget, '--seed',
               str(seed), '--tallies', 'ifp' if key == 'b' else 'full', '--build', 'necluster',
               '--deck', str(C2_DECK), '--out-dir', str(out), '--volumes', str(vol),
               '--baseline-record', str(bl)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, env=env,
                           cwd=str(tmp_path))
        assert p.returncode == 0, p.stderr
        new = read_json(out / 'msre_eigen_spec.json')
        old = run['spec']
        assert new['inputs_sha256'] == old['inputs_sha256'], key
        for k in ('meshes', 'tallies', 'budget', 'settings', 'expected_build', 'of_record',
                  'tally_set', 'deck_sha256', 'tally_memory', 'mesh_bin_order', 'build_name',
                  'build_record', 'cross_sections_expected_sha256'):
            assert new[k] == old[k], (key, k)
        for n in ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml'):
            assert sha256_file(out / n) == sha256_file(run['dir'] / n), (key, n)


# ---------------------------------------------------------------- E1 (MP6)

def test_e1_reading_on_every_worker_used(p3):
    """E1 under the reading of 2026-10-20 (MP6): for each worker used (0-5;
    2 for the replica-set E2 only) the comparison record holds the E1
    record's sha256 (fact Z5) and the 19 compared fields; each field's
    equal and match flags are this module's rule; the CPU flags are a
    superset; the record matches; every run on that worker carries that
    env record's sha256 and host_equal; every run has the same 20 runtime
    libraries (path, resolved path, sha256)."""
    env = p3['top']['meta'] / 'env'
    used = sorted({run['record']['worker_index'] for run in p3['runs'].values()} | {2})
    assert used == [0, 1, 2, 3, 4, 5]
    for k in used:
        p = env / f'worker{k}_vs_E1.json'
        if not readable_file(p):
            pytest.skip(f'the E1 comparison of worker {k} is absent or unreadable')
        c = read_json(p)
        assert c['e1_record_sha256'] == E1_SHA and c['env_gate'] == 'E1'
        assert set(c['fields']) == E1_FIELDS
        for name, f in c['fields'].items():
            assert f['equal'] is (f['E1'] == f['worker']), (k, name)
            assert f['match'] is e1_field_matches(name, f['E1'], f['worker']), (k, name)
        assert c['cpu_flags']['missing'] == [] and c['cpu_flags']['superset'] is True
        assert set(c['cpu_flags']['extra']) <= {'user_shstk', 'xtopology'}
        assert c['match'] is True and all(f['match'] for f in c['fields'].values())
        assert {'memory', 'host'} <= set(c['not_compared'])
        assert GCC_OLD in c['reading'] and GCC_NEW in c['reading']
        sha_file = (env / f'worker{k}_env_record.sha256').read_text().split()[0]
        assert sha_file == c['env_record_sha256']
        for key, run in p3['runs'].items():
            if run['record']['worker_index'] == k:
                er = run['record']['env_record']
                assert er['sha256'] == c['env_record_sha256'] and er['host_equal'] is True
                assert er['gate'] == 'E1'
    libs = [tuple((x['name'], x['path'], x['resolved'], x['sha256'])
                  for x in run['record']['runtime_libraries']['libraries'])
            for run in p3['runs'].values()]
    assert len(set(libs)) == 1 and len(libs[0]) == 20


# ---------------------------------------------------------------- R1: E2-E4

def _statuses(art: dict) -> dict:
    return {k: v['status'] for k, v in art['checks'].items()}


def test_r1_e2_of_record_on_the_cluster(p3):
    """R1 as amended: E2 of record on the cluster, per export right after
    its run and for the replica set: no refusal, no warning, the chain
    verified."""
    checks = p3['top']['meta'] / 'checks'
    for name in [f'e2_seed{s}' for s in SEEDS] + ['e2_replica_set', 'e2_replica_set_h5']:
        p = checks / name / 'check_record.json'
        if not readable_file(p):
            pytest.skip(f'the cluster E2 record {name} is absent or unreadable')
        r = read_json(p)
        assert r['refused'] is False, name
        for art in r['artifacts']:
            assert art['refusals'] == [] and art['warnings'] == [], (name, art['subject'])
            assert art['checks']['provenance_chain']['values']['chain_verified'] is True
            assert all(v != 'refuse' for v in _statuses(art).values())
        if r['replica_set'] is not None:
            assert r['replica_set']['refusals'] == [] and r['replica_set']['warnings'] == []
    cl = read_json(checks / 'e2_replica_set_h5' / 'check_record.json')
    assert all(_statuses(a)['npz_equals_h5'] == 'pass' for a in cl['artifacts'])


def _assert_owl_like_cluster(owl: dict, cluster: dict) -> None:
    """Nothing differs but provenance_chain: pass -> warn, the three chain
    files read missing (chain not verified)."""
    assert owl['refused'] is False
    assert len(owl['artifacts']) == len(cluster['artifacts']) == 5
    for o, c in zip(owl['artifacts'], cluster['artifacts']):
        so, sc = _statuses(o), _statuses(c)
        assert set(so) == set(sc)
        assert {k for k in so if so[k] != sc[k]} == {'provenance_chain'}
        assert (sc['provenance_chain'], so['provenance_chain']) == ('pass', 'warn')
        assert o['refusals'] == [] and o['warnings'] == ['provenance_chain']
        det = o['checks']['provenance_chain']['detail']
        parts = det.split('; ')
        assert len(parts) == 3 and all(x.endswith('missing (chain not verified)') for x in parts)
        assert [x.split(':')[0] for x in parts] == ['run_info', 'spec', 'run_record']
        assert o['subject']['manifest_sha256'] == c['subject']['manifest_sha256']
    assert _statuses(owl['replica_set']) == _statuses(cluster['replica_set'])
    assert owl['replica_set']['refusals'] == [] and owl['replica_set']['warnings'] == []


def test_r1_e2_rerun_on_owl_differs_only_in_the_chain(p3, tmp_path):
    """R1 as amended: python -m msrnoise.tfm --replica-set (this tree's
    src) on the five owl copies exits 0 with no refusal, and nothing in the
    check outcomes differs from the cluster's E2 of record but the chain
    files read missing; so does the owl record of record."""
    cluster = read_json(p3['top']['meta'] / 'checks' / 'e2_replica_set' / 'check_record.json')
    _assert_owl_like_cluster(read_json(p3['p3'] / 'e2_owl' / 'check_record.json'), cluster)
    cl_h5 = read_json(p3['top']['meta'] / 'checks' / 'e2_replica_set_h5' / 'check_record.json')
    _assert_owl_like_cluster(read_json(p3['p3'] / 'e2_owl_h5' / 'check_record.json'), cl_h5)
    out = tmp_path / 'e2'
    env = {**_clean_env(), 'PYTHONPATH': str(ROOT / 'src')}
    cmd = [sys.executable, '-m', 'msrnoise.tfm'] + [str(p3['exports'][s]) for s in SEEDS] + [
        '--replica-set', '--output-dir', str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env,
                       cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr[-3000:]
    _assert_owl_like_cluster(read_json(out / 'check_record.json'), cluster)


def _relinked(p3: dict, s: int, tmp: Path) -> Path:
    src = p3['exports'][s]
    out = tmp / f'seed{s}'
    out.mkdir()
    m = copy.deepcopy(p3['manifests'][s])
    for n in m['artifacts_sha256']:
        os.symlink(src / n, out / n)                # read only: the record is never written
    for key, n in (('run_info', 'run_info.json'), ('spec', 'msre_eigen_spec.json'),
                   ('run_record', 'msre_eigen_run.json')):
        p = p3['runs'][s]['dir'] / n
        assert sha256_file(p) == m[key]['sha256'], (s, key)
        m[key]['path'] = str(p)
    (out / 'manifest.json').write_text(json.dumps(m, indent=1))
    return out


def test_r1_e2_relinked_chain_verifies_on_owl(p3, tmp_path):
    """With each manifest's chain paths relinked to the owl copies of its
    run records (sha256 unchanged), every export opens on owl with no
    refusal and no warning, the chain verified on the build Z1, and every
    check's status is the cluster's."""
    from msrnoise import tfm
    cluster = read_json(p3['top']['meta'] / 'checks' / 'e2_replica_set' / 'check_record.json')
    for s, c in zip(SEEDS, cluster['artifacts']):
        ds = tfm.open_artifact(_relinked(p3, s, tmp_path), strict=False)
        rec = ds.checks.to_dict()
        assert ds.checks.refusals == [] and ds.checks.warnings == [], rec
        assert ds.provenance['chain_verified'] is True
        assert ds.build == (NB['libopenmc_sha256'], NB['commit_hash_printed'])
        assert {k: v['status'] for k, v in rec['checks'].items()} == _statuses(c)


def test_r1_e3_identities_with_own_code(p3, own):
    """R1, E3 on each export by this module's code: (a) the born-type
    nu-fission sum equals the global collision nu-fission, both meshes; (b)
    every tallied C2 array aggregated over C1 bins (bin centres) equals C1;
    (c) the born-type sums equal the type-blind moment-0 arrays (nu, prompt
    and delayed); all within 1e-12 relative to max|.|; (d) births, born
    columns and collision production rows of the bins without salt exactly
    zero, the track-length rows within 1e-12 of max|.|; the fueled bins of
    D2 are the export's (298 of 336 and 84 of 98)."""
    for s in SEEDS:
        v = own[s]['e3']
        assert set(v['b']) == set(MESH_STEMS)
        assert e3_pass(v), (s, v)
        assert v['d']['C2']['n_outside'] == 336 - 298 and v['d']['C1']['n_outside'] == 98 - 84
        assert p3['manifests'][s]['identities']['pass']['all'] is True
        # the largest own value lies far inside the limit (report)
        worst = max(max(v['a'].values()), max(v['b'].values()), max(v['c'].values()),
                    max(v['d_tl'].values()))
        assert worst < 1e-13, (s, worst)


def test_r1_e3_covers_every_tallied_mesh_array(p3):
    """(b) aggregates every per-mesh tallied mean the export holds."""
    with np.load(p3['exports'][1] / 'tfm_msre_matrices.npz') as z:
        keys = set(z.files)
    tallied = {k[3:-5] for k in keys if k.startswith('C2_') and k.endswith('_mean')}
    assert tallied == set(MESH_STEMS)


def test_r1_salt_volumes_are_the_p1_record(p3, own):
    """D2: the exports' salt and bin volumes are the P1 volume record's
    (V11 and bin_volume) bitwise."""
    vol = p3['top']['meta'] / 'inputs' / 'volumes' / 'volumes.npz'
    if not readable_file(vol):
        pytest.skip('the P1 volume record copy is absent or unreadable')
    assert sha256_file(vol) == VOLUME_SHA['volumes.npz']
    v = _load(vol)
    for s in SEEDS:
        for m in ('C2', 'C1'):
            assert np.array_equal(own[s]['salt'][m], v[f'{m}_V11'])
            assert np.array_equal(own[s]['bin_volume'][m], v[f'{m}_bin_volume'])


@needs_h5py
def test_r1_e4_npz_equals_h5(p3):
    """R1, E4: every npz array equals its h5 dataset bitwise (dtype, shape,
    values), and the two files hold the same keys."""
    import h5py
    for s in SEEDS:
        h5p = p3['exports'][s] / 'tfm_msre_matrices.h5'
        if not readable_file(h5p):
            pytest.skip(f'the h5 copy of seed {s} is absent or unreadable')
        with np.load(p3['exports'][s] / 'tfm_msre_matrices.npz') as z, h5py.File(h5p, 'r') as f:
            assert set(z.files) == set(f.keys())
            for k in z.files:
                x, y = z[k], f[k][()]
                assert x.dtype == y.dtype and x.shape == y.shape, (s, k)
                assert x.tobytes() == np.ascontiguousarray(y).tobytes(), (s, k)


# ---------------------------------------------------------------- R2

def _statepoint_values(path: Path) -> dict:
    import h5py
    with h5py.File(path, 'r') as f:
        k = f['k_combined'][()]
        bank = f['source_bank'][()]
        ifp = None
        for name in f['tallies']:
            g = f['tallies'][name]
            if not name.startswith('tally ') or int(g['n_filters'][()]) != 0:
                continue
            scores = [x.decode() for x in g['score_bins'][()]]
            if 'ifp-denominator' in scores:
                n = int(g['n_realizations'][()])
                res = g['results'][()]
                ifp = {sc: float(res[0, j, 0]) / n for j, sc in enumerate(scores)}
        attr = int(f.attrs['secondary_birth_inheritance'])
    beta = ifp['ifp-beta-numerator'] / ifp['ifp-denominator']
    lam = ifp['ifp-time-numerator'] / (ifp['ifp-denominator'] * float(k[0]))
    return {'k_combined': [float(k[0]), float(k[1])], 'beta_eff': beta, 'lambda_eff_s': lam,
            'bank_bytes': bank.tobytes(), 'bank_descr': bank.dtype.descr, 'n_sites': bank.size,
            'opt_in': attr}


def r2_own(p3) -> dict:
    sp = {lab: p3['top']['pair'] / lab / 'statepoint.20.h5' for lab in 'ab'}
    for lab, p in sp.items():
        if not readable_file(p):
            pytest.skip(f'the neutrality state point ({lab}) is absent or unreadable')
    v = {lab: _statepoint_values(p) for lab, p in sp.items()}
    x = {lab: {'k_combined': v[lab]['k_combined'][0], 'beta_eff': v[lab]['beta_eff'],
               'lambda_eff_s': v[lab]['lambda_eff_s']} for lab in 'ab'}
    rel = {q: abs(x['a'][q] - x['b'][q]) / abs(x['b'][q]) for q in x['a']}
    return {'values': v, 'rel': rel, 'sha': {lab: sha256_file(p) for lab, p in sp.items()}}


def check_r2(rec: dict, mine: dict, runs: dict) -> None:
    """R2 of record against this module's: values of (a) and (b) from
    their own state points (pinned), the relative differences and the
    1e-12 decision, banks, the same worker, same inputs but tallies."""
    for lab in 'ab':
        v = mine['values'][lab]
        rv = rec['values'][lab]
        assert rv['k_combined'] == v['k_combined'], lab
        close(rv['beta_eff'], v['beta_eff'], 1e-15, f'beta {lab}')
        close(rv['lambda_eff_s'], v['lambda_eff_s'], 1e-15, f'lambda {lab}')
        assert (rec['runs'][lab]['statepoint_sha256'] == mine['sha'][lab]
                == PAIR_STATEPOINT_SHA[lab])
    assert rec['reference_statepoint_sha256'] == mine['sha']['b']
    for q, r in mine['rel'].items():
        rr = rec['relative_differences'][q]
        assert abs(rr - r) <= 2.3e-16, (q, rr, r)
        assert r <= R2_RTOL
    assert rec['pass'] is True and rec['rtol'] == R2_RTOL
    va, vb = mine['values']['a'], mine['values']['b']
    assert va['bank_bytes'] == vb['bank_bytes'] and va['bank_descr'] == vb['bank_descr']
    assert rec['bank'] == {'bytes_equal': True, 'descr_equal': True,
                           'n_sites': [va['n_sites'], vb['n_sites']]}
    assert va['n_sites'] == vb['n_sites'] == NEUTRALITY['particles']
    assert va['opt_in'] == vb['opt_in'] == 1
    ra, rb = runs['a'], runs['b']
    assert ra['record']['worker_index'] == rb['record']['worker_index']
    assert rec['runs']['a']['site_label'] == rec['runs']['b']['site_label'] == ra['record'][
        'site_label']
    ia, ib = ra['info']['inputs_sha256'], rb['info']['inputs_sha256']
    assert {n for n in ia if ia[n] != ib[n]} == {'tallies.xml'}
    assert rec['same_inputs_but_tallies'] is True and rec['tally_sets'] == ['full', 'ifp']
    assert rec['same_host'] is True and rec['same_host_detail']['runtime_libraries_equal'] is True
    assert ra['record']['runtime_libraries']['libraries'] == rb['record']['runtime_libraries'][
        'libraries']
    assert ra['record']['env_record']['sha256'] == rb['record']['env_record']['sha256']


@needs_h5py
def test_r2_neutrality_rederived_from_the_pair(p3):
    """R2 (MG4) from the two state points read here: banks bitwise equal
    (20000 sites), k_combined, IFP beta_eff and Lambda_eff within 1e-12
    relative (3.40e-14, 0, 3.44e-14), (a) and (b) on one worker,
    sequential, with equal runtime libraries; the record holds these."""
    mine = r2_own(p3)
    check_r2(p3['gates']['R2_neutrality'], mine, p3['runs'])
    # the record takes |a/b - 1|, this module |a - b|/|b|: equal to one
    # rounding of a/b (2.5e-17 measured on k), far below the 1e-12 limit
    for q in ('k_combined', 'lambda_eff_s'):
        assert abs(GATE_VALUES[f'R2.{q}'] - mine['rel'][q]) <= 2.3e-16, q
    assert mine['rel']['beta_eff'] == GATE_VALUES['R2.beta_eff'] == 0.0
    ta, tb = p3['runs']['a']['record'], p3['runs']['b']['record']
    assert utc(ta['finished']) <= utc(tb['started'])          # sequential, (a) then (b)


# ---------------------------------------------------------------- parameters and R3-R7

def test_p3_parameters_rederived(p3, own):
    """Every replica, mesh (C2, C1) and grouping (pooled, blind): k (Perron
    root), beta, beta by family, Lambda_TFM, the state count, k/sum M - 1
    and the importance ratios of the record equal this module's within
    1e-10 relative (measured: <= 6.2e-15); the IFP values and k_combined of
    the record are the exports'; k_p on C2 within 1e-10 (measured 4e-15)."""
    for rep in p3['analysis']['replicas']:
        s = rep['seed']
        o = own[s]
        assert rep['export_manifest_sha256'] == EXPORT_MANIFEST_SHA[s]
        assert rep['k_combined'] == o['k_combined']
        close(rep['beta_IFP'], o['beta_IFP'], 1e-14, 'beta_IFP')
        close(rep['lambda_IFP_s'], o['lambda_IFP_s'], 1e-14, 'lambda_IFP')
        for x, y in zip(rep['beta_IFP_by_family'], o['beta_IFP_by_family']):
            close(x, y, 1e-13, 'beta_IFP by family')
        for mesh in ('C2', 'C1'):
            for g, mine in o['resolved'][mesh].items():
                r = rep['resolved'][mesh][g]
                assert r['n_states'] == mine['n_states'], (s, mesh, g)
                for q in ('k', 'beta', 'lambda_s', 'importance_ratio_delayed_over_prompt'):
                    close(r[q], mine[q], 1e-10, f'{s} {mesh} {g} {q}')
                for x, y in zip(r['beta_by_family'], mine['beta_by_family']):
                    close(x, y, 1e-10, f'{s} {mesh} {g} beta_f')
                for x, y in zip(r['importance_ratio_family_over_prompt'],
                                mine['importance_ratio_family_over_prompt']):
                    close(x, y, 1e-10, f'{s} {mesh} {g} ratio_f')
                assert abs(r['k_over_sum_production_minus_1']) <= 1e-13
                assert abs(mine['k_over_sum_production_minus_1']) <= 1e-13
        close(rep['wp5_C2']['k_p'], o['k_p'], 1e-10, f'{s} k_p')
        assert o['bt_birth_fraction_diff'] <= 1e-17


def _agg(own, f) -> dict:
    return replica_stats([f(own[s]) for s in SEEDS])


def own_gates(p3, own) -> dict:
    """R3, R4, R5, R6, XB1, XB2 from this module's replica values."""
    pooled = lambda mesh, q: (lambda o: o['resolved'][mesh]['pooled'][q])
    bl = p3['baseline']
    out = {}
    b_ifp, l_ifp = _agg(own, lambda o: o['beta_IFP']), _agg(own, lambda o: o['lambda_IFP_s'])
    kc = _agg(own, lambda o: o['k_combined'])
    for mesh in ('C2', 'C1'):
        bt = _agg(own, pooled(mesh, 'beta'))
        out[f'R3.{mesh}'] = z_two(bt['mean'], bt['se'], b_ifp['mean'], b_ifp['se'])
    lt2, lt1 = _agg(own, pooled('C2', 'lambda_s')), _agg(own, pooled('C1', 'lambda_s'))
    out['R4'] = z_two(lt2['mean'], lt2['se'], l_ifp['mean'], l_ifp['se'])
    out['R4.refinement'] = abs(lt2['mean'] / lt1['mean'] - 1.0)
    kt = _agg(own, pooled('C2', 'k'))
    out['R5'] = z_two(kt['mean'], kt['se'], kc['mean'], kc['se'])
    kp = _agg(own, lambda o: o['k_p'])
    kp6, sd6 = bl['I6']['k_p']
    sd_comb = math.sqrt(kp['se'] ** 2 + sd6 ** 2)
    out['R6'] = {'difference': kp['mean'] - kp6, 'sd_comb': sd_comb, 'mean': kp['mean'],
                 'se': kp['se'], 'bound': max(R6_SIGMAS * sd_comb, R6_FLOOR)}
    k5, sd5 = bl['I5']['values']['k_combined']
    out['XB1'] = xb1([own[s]['k_combined'] for s in SEEDS], k5, sd5)
    i5 = bl['I5']['values']
    out['XB2.beta'] = z_two(b_ifp['mean'], b_ifp['se'], i5['beta_eff'],
                            i5['ifp_sd_first_order']['beta_eff'])
    out['XB2.lambda'] = z_two(l_ifp['mean'], l_ifp['se'], i5['lambda_eff_s'],
                              i5['ifp_sd_first_order']['lambda_eff_s'])
    out['XB2.X6'] = z_two(kc['mean'], kc['se'], *X6_CARD)
    out['stats'] = {'beta_IFP': b_ifp, 'lambda_IFP': l_ifp, 'k_combined': kc, 'k_C2': kt,
                    'lambda_C2': lt2, 'lambda_C1': lt1, 'k_p': kp}
    return out


def test_r3_r4_r5_rederived(p3, own):
    """R3 (beta, C2 pooled; C1 reported), R4 (Lambda and the C2/C1
    refinement) and R5 (k, reported; k/sum M - 1) on replica means with
    se = sd (ddof 1)/sqrt(5): the record's differences, sigmas, z and
    decisions are this module's; z = 0.405, 0.682 against 2, refinement
    0.143 % against 1 %."""
    g, o = p3['gates'], own_gates(p3, own)
    for key, rec in (('R3.C2', g['R3_beta']), ('R3.C1', g['R3_beta']['C1_reported'])):
        d, s, z = o[key]
        close(rec['difference'], d, 1e-9, key)
        close(rec['sigma'], s, 1e-12, key)
        close(rec['z'], abs(z), 1e-9, key)
        assert rec['pass'] is (abs(z) <= Z_LIMIT) is True
    close(GATE_VALUES['R3.z'], abs(o['R3.C2'][2]), 1e-9, 'R3 pinned')
    close(GATE_VALUES['R3.C1.z'], abs(o['R3.C1'][2]), 1e-9, 'R3 C1 pinned')
    assert (g['R3_beta']['mesh'], g['R3_beta']['grouping']) == ('C2', 'pooled')
    d, s, z = o['R4']
    r4 = g['R4_lambda']
    close(r4['difference'], d, 1e-9, 'R4')
    close(r4['sigma'], s, 1e-12, 'R4')
    close(r4['z'], abs(z), 1e-9, 'R4')
    assert r4['pass'] is (abs(z) <= Z_LIMIT) is True
    close(GATE_VALUES['R4.z'], abs(z), 1e-9, 'R4 pinned')
    rf = g['R4_refinement']
    close(rf['value'], o['R4.refinement'], 1e-9, 'R4 refinement')
    close(GATE_VALUES['R4.refinement'], o['R4.refinement'], 1e-9, 'R4 refinement pinned')
    assert rf['limit'] == REFINEMENT_LIMIT and rf['pass'] is (o['R4.refinement'] <= 0.01) is True
    d, s, z = o['R5']
    r5 = g['R5_k']
    close(r5['difference'], d, 1e-9, 'R5')
    close(r5['z'], z, 1e-9, 'R5 signed')
    close(GATE_VALUES['R5.z'], z, 1e-9, 'R5 pinned')
    assert r5['pass'] is None and r5['reported'] is True
    km = r5['k_over_sum_M_minus_1']
    assert km['n'] == 5 and max(abs(x) for x in km['values']) <= 1e-13
    # the aggregates of record are the replica statistics of the replicas of record
    agg = p3['analysis']['aggregates']
    for name, key in (('beta_IFP', 'beta_IFP'), ('lambda_IFP_s', 'lambda_IFP'),
                      ('k_combined', 'k_combined'), ('k_p_C2', 'k_p')):
        for q in ('mean', 'sd', 'se'):
            close(agg[name][q], o['stats'][key][q], 1e-9, f'{name} {q}')


def test_r6_prompt_k_rederived(p3, own):
    """R6: k_p of the TFM (rho of the prompt-to-prompt block, C2 pooled,
    replica mean) against I6's k_p: |difference| <= max(3 sd_comb, 3e-4),
    sd_comb = sqrt(se_TFM^2 + sd_I6^2); -8.05e-4 within 9.96e-4,
    consistent (reported); the two sides' builds and sites."""
    r6, o = p3['gates']['R6_prompt_k'], own_gates(p3, own)['R6']
    k6, sd6 = p3['baseline']['I6']['k_p']
    assert (r6['k_p_I6'], r6['k_p_I6_sd']) == (k6, sd6)
    assert abs(k6 - I6_CARD[0]) < 5e-9 and abs(sd6 - I6_CARD[1]) < 5e-9
    close(r6['k_p_TFM_C2_mean'], o['mean'], 1e-12, 'k_p mean')
    close(r6['k_p_TFM_C2_se'], o['se'], 1e-9, 'k_p se')
    close(r6['difference'], o['difference'], 1e-9, 'R6 difference')
    close(r6['sd_comb'], o['sd_comb'], 1e-12, 'R6 sd_comb')
    close(r6['bound'], o['bound'], 1e-12, 'R6 bound')
    close(GATE_VALUES['R6.difference'], o['difference'], 1e-9, 'R6 pinned')
    close(GATE_VALUES['R6.bound'], o['bound'], 1e-9, 'R6 bound pinned')
    assert r6['reading'] == ('consistent' if abs(o['difference']) <= o['bound'] else '') == \
        'consistent'
    assert r6['pass'] is None and r6['cross_build'] is True
    assert r6['sides']['I6'] == {'build': dict(O1, name='p7b2'), 'sites': ['tnas']}
    sites = sorted({p3['runs'][s]['record']['site_label'] for s in SEEDS})
    assert r6['sides']['TFM'] == {'build': dict(NB, name='necluster'), 'sites': sites}


def test_r7_reported_values_rederived(p3, own):
    """R7 (reported): family beta (C2 pooled) against IFP, the delayed/
    prompt importance ratio, the column statistics per born type and mesh
    (empty and dropped columns, births in them, medians, errors) and the
    delayed-born births per fueled bin, against this module's values; the
    exports' column status and relative-error arrays are this module's."""
    r7 = p3['gates']['R7_reported']
    fam = r7['family_beta_C2_pooled_vs_IFP']
    for f in range(6):
        t = replica_stats([own[s]['resolved']['C2']['pooled']['beta_by_family'][f] for s in SEEDS])
        i = replica_stats([own[s]['beta_IFP_by_family'][f] for s in SEEDS])
        assert fam[f]['family'] == f + 1
        close(fam[f]['TFM_mean'], t['mean'], 1e-10, f'TFM family {f + 1}')
        close(fam[f]['IFP_mean'], i['mean'], 1e-12, f'IFP family {f + 1}')
    for mesh in ('C2', 'C1'):
        ir = replica_stats([own[s]['resolved'][mesh]['pooled'][
            'importance_ratio_delayed_over_prompt'] for s in SEEDS])
        rec = r7['importance_ratio_delayed_over_prompt'][mesh]
        close(rec['mean'], ir['mean'], 1e-10, f'{mesh} importance ratio')
        close(rec['sd'], ir['sd'], 1e-7, f'{mesh} importance ratio sd')
    for s in SEEDS:
        for mesh in ('C2', 'C1'):
            cs = own[s]['columns'][mesh]
            rec = r7['column_statistics'][str(s)][mesh]
            st = np.stack([cs[t]['status'] for t in range(N_TYPES)])
            assert np.array_equal(st, cs['export_status']), (s, mesh)
            assert np.array_equal(np.stack([cs[t]['rel'] for t in range(N_TYPES)]),
                                  cs['export_rel']), (s, mesh)
            for t in range(N_TYPES):
                r, m = rec[str(t)], cs[t]
                assert r['born_type'] == ('prompt-born' if t == 0 else f'family {t}')
                for q in ('n_sampled', 'n_empty', 'n_dropped', 'n_columns_with_births'):
                    assert r[q] == m[q], (s, mesh, t, q)
                for q in ('birth_share', 'birth_share_in_empty_columns', 'expected_histories',
                          'expected_histories_per_sampled_column_median',
                          'column_rel_error_birth_weighted_median',
                          'birth_share_in_columns_rel_error_lt_10pct', 'production_per_birth',
                          'total_production_rel_error_no_cov', 'dropped_production_fraction'):
                    if m[q] == 0.0:
                        assert r[q] == 0.0, (s, mesh, t, q)
                    else:
                        close(r[q], m[q], 1e-12, f'{s} {mesh} {t} {q}')
            b, rb = own[s]['births'][mesh], r7['delayed_born_births_per_fueled_bin'][str(s)][mesh]
            for q in ('n_below_1', 'n_fueled'):
                assert rb[q] == b[q], (s, mesh, q)
            for q in ('max', 'median', 'min'):
                close(rb[q], b[q], 1e-12, f'{s} {mesh} births {q}')
        nf = (own[s]['births']['C2']['n_fueled'], own[s]['births']['C1']['n_fueled'])
        assert nf == (298, 84)
        # no dropped (status-3) column anywhere: beta's active-column rule drops nothing
        assert all(own[s]['columns'][m][t]['n_dropped'] == 0 for m in ('C2', 'C1')
                   for t in range(N_TYPES))


def test_xb1_xb2_rederived(p3, own):
    """XB1 (gated, Q25) and XB2 (reported): kbar 0.990830 against I5
    0.991361 +- 1.5363e-4 (the P1 record's doubles), se_P3 1.93e-4,
    z = 2.152: recorded (2 < z <= 3), pass, with the preregistered
    hypotheses; beta_IFP and Lambda_IFP against I5's first-order sd, k
    against X6 and the two P2 pilot replicas."""
    o = own_gates(p3, own)
    x, rec = o['XB1'], p3['gates']['XB1_k_vs_I5']
    k5, sd5 = p3['baseline']['I5']['values']['k_combined']
    assert abs(k5 - I5_CARD['k'][0]) < 5e-9 and abs(sd5 - I5_CARD['k'][1]) < 5e-9
    assert (rec['k_I5'], rec['sd_I5'], rec['n_replicas']) == (k5, sd5, 5)
    close(rec['k_P3_mean'], x['k_P3_mean'], 1e-14, 'kbar')
    close(rec['se_P3'], x['se_P3'], 1e-10, 'se_P3')
    close(rec['difference'], x['difference'], 1e-10, 'XB1 difference')
    close(rec['sigma'], x['sigma'], 1e-12, 'XB1 sigma')
    close(rec['z'], x['z'], 1e-10, 'XB1 z')
    close(GATE_VALUES['XB1.z'], x['z'], 1e-10, 'XB1 pinned')
    assert x['band'] == 'recorded' and rec['pass'] is x['pass'] is True
    assert rec['reading'].startswith('recorded (2 < z <= 3)')
    assert 'statistics' in rec['reading'] and 'build' in rec['reading']
    assert (rec['consistent_at'], rec['limit'], rec['evaluated']) == (2.0, 3.0, True)
    assert rec['sides']['I5'] == {'build': dict(O1, name='p7b2'), 'sites': ['tnas']}
    sites = sorted({p3['runs'][s]['record']['site_label'] for s in SEEDS})
    assert rec['sides']['P3'] == {'build': dict(NB, name='necluster'), 'sites': sites}
    xb2, i5 = p3['gates']['XB2_reported'], p3['baseline']['I5']['values']
    for key, name, ref, sd in (('XB2.beta', 'beta_IFP_vs_I5', i5['beta_eff'],
                                i5['ifp_sd_first_order']['beta_eff']),
                               ('XB2.lambda', 'lambda_IFP_vs_I5', i5['lambda_eff_s'],
                                i5['ifp_sd_first_order']['lambda_eff_s']),
                               ('XB2.X6', 'k_vs_X6', X6_CARD[0], X6_CARD[1])):
        d, s, z = o[key]
        r = xb2[name]
        assert (r['ref'], r['sd_ref']) == (ref, sd), name
        close(r['difference'], d, 1e-9, name)
        close(r['sigma'], s, 1e-12, name)
        close(r['z'], abs(z), 1e-9, name)
        close(GATE_VALUES[key], abs(z), 1e-9, f'{name} pinned')
    assert abs(i5['beta_eff'] - I5_CARD['beta'][0]) < 5e-8
    assert abs(i5['lambda_eff_s'] - I5_CARD['lambda'][0]) < 5e-10
    assert xb2['pass'] is None and xb2['reported'] is True
    kc = o['stats']['k_combined']
    x6 = p3['base'] / 'tfm_msre' / '2026-10-13' / 'p0-r2' / 'dt_record-r2' / 'dt_record.json'
    if readable_file(x6):
        assert sha256_file(x6) == X6_SHA
        kx, sx = read_json(x6)['DT2_c2']['k_combined']
        # the record takes X6 at the card's seven digits; the record's doubles move z by < 1e-4
        assert abs(kx - X6_CARD[0]) < 1e-8 and abs(sx - X6_CARD[1]) < 1e-6
        assert abs(abs(z_two(kc['mean'], kc['se'], kx, sx)[2]) - abs(o['XB2.X6'][2])) < 1e-4
    for s in (901, 902):
        r = xb2['k_vs_P2_pilot'][str(s)]
        assert r['manifest_sha256'] == P2_PILOT_SHA[s]
        man = p3['base'] / 'tfm_msre' / '2026-10-15' / 'p2-r1' / 'exports' / f'seed{s}' / \
            'manifest.json'
        if readable_file(man):
            assert sha256_file(man) == P2_PILOT_SHA[s]
            assert [r['ref'], r['sd_ref']] == read_json(man)['statepoint_metadata']['k_combined']
        d, sg, z = z_two(kc['mean'], kc['se'], r['ref'], r['sd_ref'])
        close(r['z'], abs(z), 1e-9, f'pilot {s}')
        close(GATE_VALUES[f'XB2.{s}'], abs(z), 1e-9, f'pilot {s} pinned')


def test_mp5_i5_and_p2_pilot_data_files_are_equal(p3):
    """MP5 is equivalent on the data of record: the P2 pilot's run record
    (seed 901, tnas) holds the same library index and 80 data-file hashes
    as I5's record, so DX1 against either reads the same; the reference of
    this module is I5's (by the baseline record's sha256)."""
    pilot = (p3['base'] / 'tfm_msre' / '2026-10-15' / 'p2-r1' / 'eig_seed901'
             / 'msre_eigen_run.json')
    if not readable_file(pilot):
        pytest.skip('the P2 pilot run record is absent or unreadable')
    i5 = p3['baseline']['I5']['values']['data_files']
    pf = read_json(pilot)['data_files']
    assert pf['files_sha256'] == i5['files_sha256']
    assert pf['library_sha256'] == i5['library_sha256']


def test_r8_gate_record_accepted_by_this_tree(p3):
    """R8: written on owl by eigen analyze and accepted there by this
    tree's validate.load_gate_record: no refusal, no warning, the summary,
    the build Z1, the five pinned exports, the neutrality reference (b)."""
    import msrnoise
    from msrnoise.tfm import validate as V
    assert Path(msrnoise.__file__).resolve().is_relative_to((ROOT / 'src').resolve()), (
        f'msrnoise is imported from {msrnoise.__file__}, not this tree (set PYTHONPATH)')
    gm = p3['gate_manifest']
    for path in list(gm['inputs']['exports']) + gm['inputs']['neutrality']:
        if not readable_dir(Path(path).expanduser()):
            pytest.skip(f'the gate record names {path}, absent or unreadable here')
    gr = V.load_gate_record(p3['gate_dir'], GATE_MANIFEST_SHA)
    rec = gr.record.to_dict()
    assert rec['refusals'] == [] and rec['warnings'] == []
    assert all(v['status'] == 'pass' for v in rec['checks'].values()), rec['checks']
    want = {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True, 'R4_refinement': True,
            'R5_k': None, 'R6_prompt_k': None, 'XB1_k_vs_I5': True}
    assert gr.gate_summary == want == p3['gates']['summary'] == gm['gate_summary']
    assert gr.builds == [(NB['libopenmc_sha256'], NB['commit_hash_printed'])]
    assert gr.neutrality_reference == PAIR_STATEPOINT_SHA['b']
    assert set(gr.pinned_artifacts) == set(EXPORT_MANIFEST_SHA.values())
    assert (gm['kind'], gm['phase'], gm['of_record'], gm['build_record']) == (
        'msre_gates_v1', 'TFM-MSRE P3', True, None)
    assert gm['build'] == {'name': 'necluster', 'executable_sha256': NB['executable_sha256'],
                           'libopenmc_sha256': NB['libopenmc_sha256'],
                           'commit_printed': NB['commit_hash_printed']}


# ---------------------------------------------------------------- CG1-CG4, SH

def own_caps(p3) -> dict:
    ra, rb = p3['runs']['a'], p3['runs']['b']
    rates = log_rates(ra['log'])
    c = cg1(rates, ra['info']['wall_time_s'], rb['info']['wall_time_s'])
    runs = {s: (utc(p3['runs'][s]['record']['started']), utc(p3['runs'][s]['record']['finished']),
                p3['runs'][s]['info']['wall_time_s']) for s in SEEDS}
    pair_wall = ra['info']['wall_time_s'] + rb['info']['wall_time_s']
    c['prior'] = {s: cg2_prior(s, runs, pair_wall, c['P_rep_s']) for s in SEEDS}
    c['rates'] = rates
    c['W_tot'] = pair_wall + sum(r[2] for r in runs.values())
    c['ratio'] = {s: runs[s][2] / c['P_rep_s'] for s in SEEDS}
    return c


def check_cg1(rec: dict, c: dict, p3) -> None:
    assert rec['rates_a_particles_per_s'] == c['rates']
    assert rec['wall_time_s'] == {lab: p3['runs'][lab]['info']['wall_time_s'] for lab in 'ab'}
    close(rec['P_rep_s'], c['P_rep_s'], 1e-12, 'P_rep')
    close(rec['T_proj_s'], c['T_proj_s'], 1e-12, 'T_proj')
    close(rec['C_s'], c['C_s'], 1e-12, 'C')
    assert rec['threshold_s'] == CG1_LIMIT_S
    assert rec['proceed'] is c['proceed'] is True
    close(rec['T_proj_h'], c['T_proj_s'] / 3600, 1e-12, 'T_proj h')


def check_cg2(p3, c: dict, args: dict) -> None:
    """Each replica's cap gate (run record and the dispatched arguments)
    against this module's C, P_rep and W_committed."""
    for s in SEEDS:
        cap = p3['runs'][s]['record']['cap_gate']
        a = args[s]
        assert a['seed'] == s and a['worker_index'] == p3['runs'][s]['record']['worker_index']
        close(a['cap_s'], c['C_s'], 1e-12, f'C seed {s}')
        assert cap['cap_s'] == a['cap_s'] and cap['prior_wall_s'] == a['prior_wall_s']
        assert abs(a['prior_wall_s'] - c['prior'][s]) <= 1e-6, (s, a['prior_wall_s'],
                                                                 c['prior'][s])
        close(cap['projection_s'], c['P_rep_s'], 1e-12, f'P_rep seed {s}')
        assert cap['pass'] is True and cap['prior_wall_s'] + cap['projection_s'] <= cap['cap_s']
        assert cap['projected_from'].endswith('/pair/a')


def _cg2_args(p3) -> dict:
    out = {}
    for s in SEEDS:
        p = p3['top']['meta'] / 'jobs' / f'seed{s}' / 'cg2_args.json'
        if not readable_file(p):
            pytest.skip(f'the CG2 arguments of seed {s} are absent or unreadable')
        out[s] = read_json(p)
    return out


def test_cg1_to_cg4_rederived(p3):
    """CG1 from run (a)'s log rates (20729.3 and 3208.45 /s) and the two
    walls: P_rep 3357.97 s, T_proj 16910.7 s = 4.70 h <= 16 h, proceed,
    C = 1.25 T_proj = 21138.4 s; CG2 before each replica (prior walls of
    the finished runs plus P_rep for each running replica, the projection
    from run (a), C) passes; CG3 W_tot 20504.4 s within C, W/P_rep per
    replica; CG4 both calendar windows far inside 24 h."""
    c = own_caps(p3)
    check_cg1(p3['cg1']['CG1'], c, p3)
    for k in ('T_proj_s', 'P_rep_s', 'C_s'):
        close(GATE_VALUES[f'CG1.{k}'], c[k], 1e-12, k)
    check_cg2(p3, c, _cg2_args(p3))
    # CG3 (reported): every run started inside the cap; the total within C here
    assert c['W_tot'] <= c['C_s']
    assert math.isclose(c['W_tot'], 20504.4, abs_tol=0.05)
    for s, want in zip(SEEDS, (0.945, 0.996, 1.521, 0.978, 1.630)):   # docs: 0.945 ... 1.63
        assert abs(c['ratio'][s] - want) < 1e-3, (s, c['ratio'][s])
    for s in SEEDS:
        rec = p3['runs'][s]['record']
        assert rec['preflight']['n_polls'] >= 1 and len(rec['loadavg_end']) == 3
    # CG4: dispatch (the card's date) to the start of run (a); (a) to the end of seed 5
    t_a = utc(p3['runs']['a']['record']['started'])
    assert t_a.date().isoformat() == P3_DISPATCH_DATE
    assert (t_a - utc(P3_DISPATCH_DATE + 'T00:00:00+00:00')).total_seconds() < CG4_WINDOW_S
    end = max(utc(p3['runs'][s]['record']['finished']) for s in SEEDS)
    assert end == utc(p3['runs'][5]['record']['finished'])
    assert 0 < (end - t_a).total_seconds() <= CG4_WINDOW_S
    assert abs((end - t_a).total_seconds() - 10239.8) < 1.0            # 2 h 50 min 40 s
    assert all(utc(p3['runs'][s]['info']['started']) >= t_a for s in SEEDS)
    # DX1 of the pair as the cluster check recorded it
    for lab in 'ab':
        dx = p3['cg1']['DX1'][lab]
        assert dx == {'complete': True, 'files_equal_I5': True, 'index_equal_I5': True,
                      'library_sha256': XS, 'n_files': 80, 'n_files_I5': 80}


def test_worker_use_from_the_lease_log(p3):
    """SH2 (one job of ours per worker), SH4 (at most three MSRE workers
    at once), SH5 (the pair on one worker, the replicas taken in seed
    order), every lease released, each run on the worker its lease names;
    the job markers report exit 0 for every step."""
    w = lease_walk(p3['leases'])
    assert w['max_held'] <= 3 and w['held_at_end'] == []
    jobs = [j for _, j in w['taken']]
    reps = [j for j in jobs if re.fullmatch(r'replica seed\d', j)]
    real = {}
    for wi, j in w['taken']:
        if re.fullmatch(r'replica seed\d', j):
            real[int(j[-1])] = wi                   # the last lease taken for that seed
    assert [int(j[-1]) for j in reps if j != 'replica seed1'] == [2, 3, 4, 5]
    for s in SEEDS:
        assert real[s] == p3['runs'][s]['record']['worker_index'], s
    pair = [wi for wi, j in w['taken'] if j.startswith('neutrality pair')]
    assert pair == [p3['runs']['a']['record']['worker_index']] == [
        p3['runs']['b']['record']['worker_index']]
    for name in [f'seed{s}' for s in SEEDS] + ['pair', 'e2set']:
        p = p3['top']['meta'] / 'jobs' / name / 'exit_codes.txt'
        if not readable_file(p):
            pytest.skip(f'the job record {name} is absent or unreadable')
        codes = [line.split() for line in p.read_text().splitlines() if line.strip()]
        assert codes and all(c[-1] == '0' for c in codes), (name, codes)


# ================================================================ mutants on the record

def _mut_xb1_se_sd(rec, p3, own):            # MP1 (i): se = sd (no /sqrt 5)
    st = replica_stats([own[s]['k_combined'] for s in SEEDS])
    k5, sd5 = p3['baseline']['I5']['values']['k_combined']
    rec['XB1_k_vs_I5']['z'] = abs(st['mean'] - k5) / math.sqrt(st['sd'] ** 2 + sd5 ** 2)
    return 'xb1'


def _mut_xb1_no_sd_i5(rec, p3, own):         # MP1 (ii): sd_I5 dropped
    st = replica_stats([own[s]['k_combined'] for s in SEEDS])
    k5 = p3['baseline']['I5']['values']['k_combined'][0]
    rec['XB1_k_vs_I5']['z'] = abs(st['mean'] - k5) / st['se']
    return 'xb1'


def _mut_xb1_i6(rec, p3, own):               # MP1 (iii): I6 in place of I5
    k6, sd6 = p3['baseline']['I6']['k_p']
    x = xb1([own[s]['k_combined'] for s in SEEDS], k6, sd6)
    rec['XB1_k_vs_I5'].update(k_I5=k6, sd_I5=sd6, z=x['z'], difference=x['difference'])
    return 'xb1'


def _mut_cg1_no_pair_walls(rec, p3, own):    # MP2 (i): T_proj without W(a) + W(b)
    c = rec['_cg1']['CG1']
    c['T_proj_s'] = 5 * c['P_rep_s']
    c['C_s'] = min(CAP_FACTOR * c['T_proj_s'], CAP_MAX_S)
    return 'cg1'


def _mut_cg1_rates_b(rec, p3, own):          # MP2 (ii): P_rep from run (b)'s rates
    rb = log_rates(p3['runs']['b']['log'])
    c = rec['_cg1']['CG1']
    c['rates_a_particles_per_s'] = rb
    c['P_rep_s'] = 1e5 * 50 / rb['inactive'] + 1e5 * 100 / rb['active']
    return 'cg1'


def _mut_cg2_no_running(rec, p3, own):       # MP3: Wc without the running replicas' P_rep
    for s in SEEDS:
        runs = {q: (utc(p3['runs'][q]['record']['started']),
                    utc(p3['runs'][q]['record']['finished']), p3['runs'][q]['info']['wall_time_s'])
                for q in SEEDS}
        pw = p3['runs']['a']['info']['wall_time_s'] + p3['runs']['b']['info']['wall_time_s']
        w = cg2_prior(s, runs, pw, 0.0)
        rec['_cg2'][s]['prior_wall_s'] = w
        rec['_runs'][s]['record']['cap_gate']['prior_wall_s'] = w
    return 'cg2'


def _mut_r2_replica(rec, p3, own):           # MP4: (a) against a replica instead of (b)
    r = rec['R2_neutrality']
    k1 = own[1]['k_combined']
    r['values']['b'] = {'k_combined': [k1, p3['manifests'][1]['statepoint_metadata'][
        'k_combined'][1]], 'beta_eff': own[1]['beta_IFP'], 'lambda_eff_s': own[1]['lambda_IFP_s']}
    r['relative_differences']['k_combined'] = abs(r['values']['a']['k_combined'][0] - k1) / k1
    r['runs']['b']['statepoint_sha256'] = p3['manifests'][1]['statepoint_sha256']
    return 'r2'


def _mut_r3_sd(rec, p3, own):                # TA1: R3 sigma from sd, not se
    o = own_gates(p3, own)['stats']
    bt = replica_stats([own[s]['resolved']['C2']['pooled']['beta'] for s in SEEDS])
    rec['R3_beta']['sigma'] = math.sqrt(bt['sd'] ** 2 + o['beta_IFP']['sd'] ** 2)
    return 'r3'


def _mut_r3_c1(rec, p3, own):                # TA2: R3 gated on C1 instead of C2
    rec['R3_beta']['z'] = rec['R3_beta']['C1_reported']['z']
    rec['R3_beta']['difference'] = rec['R3_beta']['C1_reported']['difference']
    return 'r3'


def _mut_lambda_ifp_no_k(rec, p3, own):      # TA3: Lambda_IFP without 1/k_combined
    for rep in rec['_analysis']['replicas']:
        rep['lambda_IFP_s'] = rep['lambda_IFP_s'] * rep['k_combined']
    return 'params'


def _mut_kp_full(rec, p3, own):              # TA4: k_p from the whole pooled operator
    for rep in rec['_analysis']['replicas']:
        rep['wp5_C2']['k_p'] = rep['resolved']['C2']['pooled']['k']
    return 'params'


def _mut_beta_blind(rec, p3, own):           # TA5: beta from the blind (type-blind) operator
    for rep in rec['_analysis']['replicas']:
        rep['resolved']['C2']['pooled']['beta'] = rep['resolved']['C2']['blind']['beta']
    return 'params'


def _mut_refinement_swapped(rec, p3, own):   # TA6: |C1/C2 - 1| instead of |C2/C1 - 1|
    o = own_gates(p3, own)['stats']
    rec['R4_refinement']['value'] = abs(o['lambda_C1']['mean'] / o['lambda_C2']['mean'] - 1)
    return 'r4'


def _mut_xb1_ddof0(rec, p3, own):            # TA7: XB1 se with ddof 0
    ks = np.array([own[s]['k_combined'] for s in SEEDS])
    k5, sd5 = p3['baseline']['I5']['values']['k_combined']
    se = ks.std(ddof=0) / math.sqrt(5)
    rec['XB1_k_vs_I5']['z'] = abs(ks.mean() - k5) / math.sqrt(se ** 2 + sd5 ** 2)
    return 'xb1'


def _mut_r6_sd(rec, p3, own):                # TA8: R6 sd_comb with the replica sd, not se
    kp = replica_stats([own[s]['k_p'] for s in SEEDS])
    sd6 = p3['baseline']['I6']['k_p'][1]
    rec['R6_prompt_k']['sd_comb'] = math.sqrt(kp['sd'] ** 2 + sd6 ** 2)
    rec['R6_prompt_k']['bound'] = max(3 * rec['R6_prompt_k']['sd_comb'], R6_FLOOR)
    return 'r6'


def _mut_births_all_bins(rec, p3, own):      # TA9: births per bin over all bins, not fueled
    for s in SEEDS:
        rec['R7_reported']['delayed_born_births_per_fueled_bin'][str(s)]['C2']['min'] = 0.0
        rec['R7_reported']['delayed_born_births_per_fueled_bin'][str(s)]['C2']['n_fueled'] = 336
    return 'r7'


def _mut_importance_unweighted(rec, p3, own):  # TA10: importance ratio unweighted by births
    st = replica_stats([own[s]['resolved']['C2']['pooled']['importance_ratio_unweighted']
                        for s in SEEDS])
    rec['R7_reported']['importance_ratio_delayed_over_prompt']['C2']['mean'] = st['mean']
    return 'r7'


def _mut_sums_before_last_export(rec, p3, own):  # MP7 (i): the list before the last export
    for k in [k for k in rec['_sums']
              if 'seed5' in k and k.startswith(('exports/', 'meta/checks/'))]:
        del rec['_sums'][k]
    return 'sums'


def _mut_sums_no_meta(rec, p3, own):         # MP7 (ii): meta/ omitted from the list
    rec['_sums'] = {k: v for k, v in rec['_sums'].items() if not k.startswith('meta/')}
    return 'sums'


def _mut_dx1_one_file(rec, p3, own):         # TA11: DX1 with one data file of another hash
    df = rec['_runs'][3]['record']['data_files']['files_sha256']
    df['U235'] = '0' * 64
    return 'dx1'


def _mut_e1_reject_16(rec, p3, own):         # MP6 (ii): the -16 move rejected
    rec['_e1']['compiler.gcc_first_line']['match'] = False
    return 'e1'


def _mut_cg4_window(rec, p3, own):           # TA12: the fifth replica ends past 24 h
    rec['_runs'][5]['record']['finished'] = '2026-10-21T20:00:00+00:00'   # beyond 24 h
    return 'cg4'


RECORD_MUTANTS = {
    'MP1-se-sd': _mut_xb1_se_sd, 'MP1-no-sd-I5': _mut_xb1_no_sd_i5, 'MP1-I6': _mut_xb1_i6,
    'MP2-no-pair-walls': _mut_cg1_no_pair_walls, 'MP2-rates-b': _mut_cg1_rates_b,
    'MP3-no-running': _mut_cg2_no_running, 'MP4-replica-for-b': _mut_r2_replica,
    'MP6-reject-16': _mut_e1_reject_16,
    'MP7-before-last-export': _mut_sums_before_last_export, 'MP7-no-meta': _mut_sums_no_meta,
    'TA1-r3-sd': _mut_r3_sd, 'TA2-r3-C1': _mut_r3_c1, 'TA3-lambda-no-k': _mut_lambda_ifp_no_k,
    'TA4-kp-full': _mut_kp_full, 'TA5-beta-blind': _mut_beta_blind,
    'TA6-refinement-swapped': _mut_refinement_swapped, 'TA7-xb1-ddof0': _mut_xb1_ddof0,
    'TA8-r6-sd': _mut_r6_sd, 'TA9-births-all-bins': _mut_births_all_bins,
    'TA10-importance': _mut_importance_unweighted, 'TA11-dx1-file': _mut_dx1_one_file,
    'TA12-cg4': _mut_cg4_window,
}


def _check_target(target: str, rec: dict, p3, own) -> None:
    """Run the check a mutant targets on the (mutated) record copy."""
    q = dict(p3)
    q['gates'] = {k: v for k, v in rec.items() if not k.startswith('_')}
    q['analysis'] = rec['_analysis']
    q['cg1'] = rec['_cg1']
    q['runs'] = rec['_runs']
    if target == 'xb1':
        test_xb1_xb2_rederived(q, own)
    elif target == 'cg1':
        check_cg1(q['cg1']['CG1'], own_caps(q), q)
    elif target == 'cg2':
        check_cg2(q, own_caps(q), rec['_cg2'])
    elif target == 'r2':
        check_r2(q['gates']['R2_neutrality'], r2_own(q), q['runs'])
    elif target in ('r3', 'r4'):
        test_r3_r4_r5_rederived(q, own)
    elif target == 'r6':
        test_r6_prompt_k_rederived(q, own)
    elif target == 'r7':
        test_r7_reported_values_rederived(q, own)
    elif target == 'params':
        test_p3_parameters_rederived(q, own)
    elif target == 'dx1':
        test_run_records_of_record(q)
    elif target == 'e1':
        f = rec['_e1']['compiler.gcc_first_line']
        assert f['match'] is e1_field_matches('compiler.gcc_first_line', f['E1'], f['worker'])
    elif target == 'cg4':
        test_cg1_to_cg4_rederived(q)
    elif target == 'sums':
        check_sha256sums(rec['_sums'], owl_path_of(p3))
    else:
        raise AssertionError(target)


@pytest.mark.parametrize('name', list(RECORD_MUTANTS))
def test_record_mutants_are_caught(p3, own, name):
    """Each mutant applied to a copy of the record of record (the value
    its wrong formula would have written) is caught by the check it
    targets; the unmutated copy passes the same check."""
    if name.startswith('MP4') and not HAVE_H5PY:
        pytest.skip('h5py is not importable (CI venv)')
    rec = copy.deepcopy(p3['gates'])
    rec['_analysis'] = copy.deepcopy(p3['analysis'])
    rec['_cg1'] = copy.deepcopy(p3['cg1'])
    rec['_runs'] = copy.deepcopy(p3['runs'])
    rec['_cg2'] = copy.deepcopy(_cg2_args(p3))
    e1 = p3['top']['meta'] / 'env' / 'worker0_vs_E1.json'
    if not readable_file(e1):
        pytest.skip('the E1 comparison of worker 0 is absent or unreadable')
    rec['_e1'] = read_json(e1)['fields']
    rec['_sums'] = dict(p3['sums'])
    target = RECORD_MUTANTS[name](rec, p3, own)
    clean = copy.deepcopy(p3['gates'])
    clean.update(_analysis=p3['analysis'], _cg1=p3['cg1'], _runs=p3['runs'],
                 _cg2=_cg2_args(p3), _e1=read_json(e1)['fields'], _sums=p3['sums'])
    _check_target(target, clean, p3, own)              # the record of record passes
    with pytest.raises(AssertionError):
        _check_target(target, rec, p3, own)


# ================================================================ opt-in: analyze rerun

def _numeric_leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _numeric_leaves(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _numeric_leaves(v, path + (i,))
    else:
        yield path, x


_PATH_KEYS = {'run_dir', 'statepoint', 'what', 'dir', 'export', 'path', 'repo', 'generation_date',
              'msrnoise_file', 'tool_file', 'P2_pilot_source', 'members', 'manifest'}

#: a number of the record: within 1e-9 relative, or 1e-15 absolute
RERUN_RTOL, RERUN_ATOL = 1e-9, 1e-15
#: k/sum M - 1 (sum M the production, k its Perron root; analytically 0, s
#: stationary): x - 1 with x = k/sum M ~ 1 is exact (Sterbenz), so the leaf
#: is x's own rounding error and moves with the BLAS kernel (Haswell: 14 of
#: the 30 per-replica leaves, 5 seeds x 2 meshes x 3 groupings, by up to
#: 2.0e-15, 6 of them by more than 1e-15, e.g. 2.22e-15 -> 3.77e-15). It is judged
#: against the terms' scale max(|x|, 1) = 1, not against itself, with the
#: default tests' bound on the leaf (|k/sum M - 1| <= 1e-13; R5, P3
#: parameters). The replica statistics of these leaves (mean, sd, se) take
#: the same bound; their n stays exact.
ROUNDOFF_KEYS = frozenset({'k_over_sum_production_minus_1', 'k_over_sum_M_minus_1'})
ROUNDOFF_ATOL = 1e-13
#: a float repr inside a 'summary' string ('z = 0.4048985733585635'), as a
#: whole token only: not inside a word or a dotted name ('info', 'finance',
#: 'v1.2', 'R1.lists' stay in the template, compared exactly), a sentence's
#: full stop after it allowed; an integer stays in the template too
_FLOAT_TOKEN = re.compile(
    r'(?<![\w.])[-+]?(?:\d+\.\d*(?:e[-+]?\d+)?|\d+e[-+]?\d+|inf|nan)(?!\w|\.\d)')


def _float_close(v: float, w: float, roundoff: bool) -> bool:
    if not (math.isfinite(v) and math.isfinite(w)):
        # non-finite: equal only to itself (nan to nan, inf to inf of the same
        # sign); never to a finite number, which abs(w - v) = inf <= inf passed
        return v == w or (math.isnan(v) and math.isnan(w))
    if roundoff:
        return abs(w - v) <= ROUNDOFF_ATOL * max(abs(1.0 + v), 1.0)
    return abs(w - v) <= max(RERUN_RTOL * abs(v), RERUN_ATOL)


def compare_rerun(name: str, ref: dict, rerun: dict) -> None:
    """The rerun's record equals ref: the same leaf paths (paths aside) and
    leaf types; strings, booleans, integers and None equal; floats within
    RERUN_RTOL relative (RERUN_ATOL absolute), the k/sum M - 1 leaves
    within ROUNDOFF_ATOL of the terms' scale; a 'summary' string has the
    same text with each float repr replaced, and those floats by the float
    rule (the summary embeds z, which moves by 1.4e-13 relative under
    Haswell)."""
    new = dict(_numeric_leaves(rerun))
    old = dict(_numeric_leaves(ref))
    keep = lambda path: not any(isinstance(k, str) and k in _PATH_KEYS for k in path)
    assert {k for k in new if keep(k)} == {k for k in old if keep(k)}, name
    for k, v in old.items():
        if not keep(k):
            continue
        w = new[k]
        assert type(w) is type(v), (name, k, v, w)
        if isinstance(v, float):
            roundoff = any(isinstance(p, str) and p in ROUNDOFF_KEYS for p in k)
            assert _float_close(v, w, roundoff), (name, k, v, w)
        elif isinstance(v, str) and k and k[-1] == 'summary':
            assert _FLOAT_TOKEN.sub('#', w) == _FLOAT_TOKEN.sub('#', v), (name, k, v, w)
            for a, b in zip(_FLOAT_TOKEN.findall(v), _FLOAT_TOKEN.findall(w)):
                assert _float_close(float(a), float(b), False), (name, k, v, w)
        else:
            assert w == v, (name, k, v, w)


def test_compare_rerun_rules_on_a_synthetic_record():
    """CI: the rerun comparison accepts the Haswell-sized moves of the
    record (z by 1.4e-13 relative in a summary, a k/sum M - 1 leaf by
    2.0e-15) and catches each leaf moved beyond its tolerance, a changed
    reading and an added leaf (mutants RC1-RC8); summary floats are whole
    tokens and equal non-finite values are equal (RC9 accepted; mutants
    RC10-RC19)."""
    ref = {'R3_beta': {'z': 0.4048985733585635, 'summary': 'z = 0.4048985733585635 (R = 5)',
                       'criterion': 'z <= 2 (1e-12 relative)', 'pass': True, 'n': 5},
           'replicas': [{'resolved': {'C2': {'k': 0.9908, 'k_over_sum_production_minus_1':
                                             1.5543122344752192e-15,
                                             'right_vs_birth_fraction_max_abs': 2.08e-17}}}],
           'agg': {'k_over_sum_production_minus_1': {'n': 5, 'mean': 1.73e-15, 'sd': 2.28e-15,
                                                     'values': [2.22e-15, -2.2e-16]}},
           'R5_k': {'k_over_sum_M_minus_1': {'values': [2.220446049250313e-16]}},
           'tool': {'repo': '/a'}}
    haswell = copy.deepcopy(ref)
    haswell['R3_beta'].update(z=0.404898573358602, summary='z = 0.404898573358602 (R = 5)')
    haswell['replicas'][0]['resolved']['C2']['k_over_sum_production_minus_1'] = \
        3.552713678800501e-15
    haswell['agg']['k_over_sum_production_minus_1'].update(sd=2.34e-15, values=[3.77e-15, 0.0])
    haswell['R5_k']['k_over_sum_M_minus_1']['values'] = [-4.4e-16]
    haswell['tool']['repo'] = '/b'                                     # paths aside
    compare_rerun('synthetic', ref, ref)
    compare_rerun('synthetic', ref, haswell)
    kov = ('replicas', 0, 'resolved', 'C2', 'k_over_sum_production_minus_1')

    def at(rec, path):
        for p in path[:-1]:
            rec = rec[p]
        return rec, path[-1]

    mutants = {
        'RC1 summary z moved 1e-8 relative': (
            ('R3_beta', 'summary'), f'z = {0.4048985733585635 * (1 + 1e-8)!r} (R = 5)'),
        'RC2 summary text changed': (('R3_beta', 'summary'), 'Z = 0.4048985733585635 (R = 5)'),
        'RC3 summary integer changed': (('R3_beta', 'summary'),
                                        'z = 0.4048985733585635 (R = 4)'),
        'RC4 k/sum M - 1 moved 2e-13': (kov, 1.5543122344752192e-15 + 2e-13),
        'RC5 k/sum M - 1 sd moved 2e-13': (('agg', 'k_over_sum_production_minus_1', 'sd'),
                                           2.28e-15 + 2e-13),
        'RC6 tiny leaf outside the roundoff keys moved 2e-15':
            (('replicas', 0, 'resolved', 'C2', 'right_vs_birth_fraction_max_abs'), 2.0e-15),
        'RC7 roundoff n float': (('agg', 'k_over_sum_production_minus_1', 'n'), 5.0),
    }
    for label, (path, value) in mutants.items():
        bad = copy.deepcopy(haswell)
        d, key = at(bad, path)
        d[key] = value
        with pytest.raises(AssertionError):
            compare_rerun(label, ref, bad)
    for path, value in ((('R3_beta', 'z'), 0.4048985733585635 * (1 + 2e-9)),
                        (('R3_beta', 'criterion'), 'z <= 2 (1.0e-12 relative)'),
                        (('R3_beta', 'pass'), False), (('R3_beta', 'n'), 6)):
        bad = copy.deepcopy(ref)
        d, key = at(bad, path)
        d[key] = value
        with pytest.raises(AssertionError):
            compare_rerun(str(path), ref, bad)
    bad = copy.deepcopy(haswell)
    bad['R3_beta']['extra'] = 1                                        # RC8 an added leaf
    with pytest.raises(AssertionError):
        compare_rerun('RC8', ref, bad)

    # whole float tokens and non-finite values (REV-9dfe9e8-01): words that
    # hold 'inf' or 'nan', numbers inside names and equal non-finite values
    # (summary tokens and leaves, the roundoff rule's too) are accepted; a
    # float token closing a sentence still moves by the float rule
    nf = {'W': {'summary': 'info: infinite span, finance, nanoseconds, v1.2 at 2.5x, '
                           'tag v1.2.3, release 1.2.3, z = 0.4048985733585635.',
                'ratio_summary': {'summary': 'ratio = inf, floor = -inf, spread = nan'},
                'ratio': math.inf, 'floor': -math.inf, 'spread': math.nan,
                'k_over_sum_M_minus_1': {'values': [math.nan, math.inf]}}}
    compare_rerun('RC9 identical non-finite', nf, copy.deepcopy(nf))
    ok = copy.deepcopy(nf)
    ok['W']['summary'] = ok['W']['summary'].replace('0.4048985733585635.', '0.404898573358602.')
    compare_rerun('RC9 sentence-final z moved 1.4e-13 relative', nf, ok)
    s0 = nf['W']['summary']
    nf_mutants = {
        'RC10 number inside a name': (('W', 'summary'), s0.replace('v1.2 ', 'v1.2000000001 ')),
        'RC11 number before a word character': (('W', 'summary'),
                                                s0.replace('2.5x', '2.5000000001x')),
        'RC12 number after a dot': (('W', 'summary'), s0.replace('v1.2.3', 'v1.2.3000000001')),
        'RC13 number before a dot and a digit': (
            ('W', 'summary'), s0.replace('release 1.2.3', 'release 1.2000000001.3')),
        'RC14 inf leaf to a finite number': (('W', 'ratio'), 1e308),
        'RC15 inf summary token to a finite number': (
            ('W', 'ratio_summary', 'summary'), 'ratio = 1e+308, floor = -inf, spread = nan'),
        'RC16 inf leaf to -inf': (('W', 'ratio'), -math.inf),
        'RC17 nan leaf to 0.0': (('W', 'spread'), 0.0),
        'RC18 roundoff nan leaf to 0.0': (('W', 'k_over_sum_M_minus_1', 'values', 0), 0.0),
        'RC19 roundoff inf leaf to a finite number': (
            ('W', 'k_over_sum_M_minus_1', 'values', 1), 1e308),
    }
    for label, (path, value) in nf_mutants.items():
        bad = copy.deepcopy(nf)
        d, key = at(bad, path)
        d[key] = value
        with pytest.raises(AssertionError):
            compare_rerun(label, nf, bad)


@full
@needs_h5py
def test_full_analyze_from_this_tree_reproduces_the_gate_record(p3, tmp_path):
    """MSRNOISE_MSRE_P3_FULL=1: eigen analyze of this tree (clean; the run
    of record ran with a dirty main checkout) on the five owl exports, the
    pair and the P1 baseline copy writes gates.json and analysis.json equal
    to the record's by compare_rerun: every string and boolean equal (paths
    aside), every number within 1e-9 relative (or 1e-15 absolute), the
    numbers in the summary strings too, and the roundoff-only k/sum M - 1
    leaves within 1e-13 of their terms' scale 1 (native: bitwise; Haswell:
    33 gate floats move by <= 1.6e-13 relative, 14 of the 30 per-replica
    k/sum M - 1 leaves by <= 2.0e-15). A copy of the rerun with one leaf moved beyond
    its tolerance is refused."""
    env = {**_clean_env(), 'PYTHONPATH': str(ROOT / 'src'), 'OMP_NUM_THREADS': '12',
           'OPENBLAS_NUM_THREADS': '12'}
    out = tmp_path / 'gr'
    cmd = ([sys.executable, str(TOOL), 'eigen', 'analyze', '--out-dir', str(out)]
           + [str(p3['exports'][s]) for s in SEEDS]
           + ['--neutrality', str(p3['top']['pair'] / 'a'), str(p3['top']['pair'] / 'b'),
              '--baseline-record', str(p3['top']['meta'] / 'inputs' / 'baseline_record.json')])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env,
                       cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr[-3000:]
    reruns = {}
    for name, ref in (('gates.json', p3['gates']), ('analysis.json', p3['analysis'])):
        reruns[name] = read_json(out / 'analysis' / name)
        compare_rerun(name, ref, reruns[name])
    # the comparison still catches one leaf moved beyond its tolerance
    g, a = copy.deepcopy(reruns['gates.json']), copy.deepcopy(reruns['analysis.json'])
    z = float(g['R3_beta']['summary'].split('=')[1])
    g['R3_beta']['summary'] = f'z = {z * (1 + 1e-8)!r}'
    with pytest.raises(AssertionError):
        compare_rerun('gates.json', p3['gates'], g)
    leaf = a['replicas'][1]['resolved']['C2']['blind']
    leaf['k_over_sum_production_minus_1'] += 2e-13
    with pytest.raises(AssertionError):
        compare_rerun('analysis.json', p3['analysis'], a)


@full
def test_full_family_grouping_rederived(p3, own):
    """MSRNOISE_MSRE_P3_FULL=1: the family grouping (2086 states on C2)
    as the pooled and blind ones, within 1e-10 relative."""
    for rep in p3['analysis']['replicas']:
        for mesh in ('C2', 'C1'):
            mine, r = own[rep['seed']]['resolved'][mesh]['family'], rep['resolved'][mesh]['family']
            assert r['n_states'] == mine['n_states']
            for q in ('k', 'beta', 'lambda_s'):
                close(r[q], mine[q], 1e-10, f'family {mesh} {q}')
