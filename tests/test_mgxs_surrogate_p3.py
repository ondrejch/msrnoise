"""TASK-20261015-01 P3: the TRIGA campaign of record on necluster (runs only).

The run of record is ``00runs/wp2_surrogate/2026-10-20/p3/`` (gitignored):
five replicas (seeds 2101-2105, budget B0 = 5e4 particles x 150 batches,
50 inactive, 12 threads, niceness 10) on the necluster build, copied back
into ``back/run_<seed>/`` with three sha256 lists each (worker, owl,
record), the six exports ``export_<seed>/`` and ``export_record/`` with
their checks, the ledger, the worker records, the cluster build record and
the readings ``readings/r_readings.json``.

Card text read (``.collab/tasks/TASK-20261015-01.md``): P3 (R1-R8), the
first addendum's amendments (R1 reading, R2 beside readings, R4(a)',
R4(a2), R4(b)', R7') and addendum 2 (E7c, "Workers and the shared pool",
"Run records", R9, "What this addendum changes in P3"). Every reference
here is this module's own, from the exported npz, the state points (h5py)
and the run records; the tool's readings (``check.json``) and the
implementer's readings are compared with them, never used as inputs.

What is checked (record tests skip without the tree; an unreadable path is
absent, ``tests/path_probe.py``):

1. The binding: one sha256 list over every file of the bound part of the
   tree (``back/``, ``build_record_necluster/``, ``check_*/``,
   ``export_*/``, ``gen/``, ``readings/``, ``workers/``, ``ledger.json``),
   pinned by its digest; the per-run lists equal on worker, owl and record,
   each verifying its run directory file by file and covering it; every
   export manifest verifying its export; every check naming its export
   manifest; the cluster build record, the B5 lists, the tnas pilot of
   record (manifest 856bc776..., N10) and the P3b cluster pilot of record
   (``2026-10-19/p3b-verifier``) by sha256.
2. R1: the six exports and checks (exit 0 in ``readings/exits.json``, the
   six-key verdict E1, E2, E3, E4, E6, E8, one replica each or all five);
   E3 and E6 again with ``msrnoise.surrogate`` (read, write, bytes equal);
   E4 (a)-(d) again per replica from the replica arrays; E1 against
   tools/tfm_c.py's NECLUSTER_BUILD (read from its syntax tree), the card's
   prefixes and the pinned cluster build record.
3. The run inputs: geometry and materials F3.1, tallies equal to the
   pilots', settings the P3b pilot's but for the budget and the seed;
   ``gen/`` equal to ``back/``; the state points' budget and seed.
4. The run records and the ledger (addendum 2, "Run records" and "Workers
   and the shared pool"): one non-empty host label per replica, the same in
   both run records and every preflight poll, ``necluster worker <i>`` of
   the ledger's worker index, never owl or tnas; no absolute path but
   ``/usr`` in a cluster-side record; the pins, threads, niceness, loads,
   peak RSS, state point runtimes, the log's elapsed time, launch times and
   exits, list sha256 and probe records of the ledger equal to the records;
   the worker records (B5 lists byte-equal to owl's, 972 lines with the C0
   entries, the after-list, E1 match, pin check, timeout probe, index
   check); each export's replicas and every artifact's provenance naming
   the build, the cluster record, the hosts, the seeds and the run records
   by sha256.
5. The readings, each re-derived here and compared with
   ``readings/r_readings.json`` (relative 1e-9, abs-max denominators; the
   decisions pinned far from their bounds):
   R2 pooled Z of r = sigma_a + sum_g' scatter[g', g] - sigma_t on the D4'
   record scatter (CASMO-8, the 61 kept slices, m = 488, Sidak z_crit by
   mpmath), beside it the openmc.mgxs form and the replica-spread Z;
   R3 (replica sd ddof 1 over the mean batch sd); R4(a)' (D5 applied again
   from the pooled CASMO-2 flux, the dropped fraction <= 1e-3) and R4(a2)
   (face currents, Delta rho_T, the absorption outside); R4(b)' (L, L_ax,
   L_rad, Delta rho_L, the band); R5 (global beta, chi_delayed, lambda, the
   fueled slices by the unit-total fission production of the full Z mesh,
   fission-weighted beta per slice with the record surrogate's nu_sigma_f x
   flux, the 5 % stop); R6 (k, replica se ddof 1, leakage, entropy, the
   fission and flux replica se); R7' (record _std / |value| on the fueled
   CASMO-2 slices, the bands, the stated list, the replica-spread rel se and
   the openmc.mgxs forms); R8 (against the TFM-B P3 analysis, when present);
   R9 (B8's z of P3's record against the tnas pilot of record over 142
   quantities, slices 30-49 by absolute index, z_crit(142)); E7c (t_rep^c
   from the P3b cluster pilot of record's state point runtime, the entry,
   the checkpoint, the per-replica and total stops, the timeout exits, 2101
   alone and at most K = 2 jobs at once), and the stops block.
6. Default suite (CI, no records): this module's references on closed forms
   (z_crit, pooled Z, the cross-build z, D5, the bands at their edges, the
   E7c formula at the card's tnas numbers and at its entry edge) and its
   record checkers on stand-in records (a host label differing between the
   run records, a ledger t_tot from the wall time).

The kill map is at the end of the module.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from msrnoise import surrogate

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
RUNS_ENV = 'MSRNOISE_WP2_P3_RUNS'
P3_REL = Path('wp2_surrogate') / '2026-10-20' / 'p3'
TNAS_PILOT_REL = Path('wp2_surrogate') / '2026-10-17' / 'p3a-verifier-r1' / 'export'
CPILOT_REL = Path('wp2_surrogate') / '2026-10-19' / 'p3b-verifier'
TFMB_P3_REL = Path('tfm_b_p3') / '2026-10-02' / 'canonical' / 'analysis' / 'analysis.json'

try:
    import h5py
except ImportError:              # the CI venv has no h5py
    h5py = None
try:
    import mpmath
except ImportError:
    mpmath = None

needs_h5py = pytest.mark.skipif(h5py is None, reason='h5py is not importable (CI venv)')
needs_mpmath = pytest.mark.skipif(mpmath is None, reason='mpmath is not importable')

# ------------------------------------------------------------------ the card
# P3 "Runs" (B0) and addendum 2 "What this addendum changes in P3"
SEEDS = (2101, 2102, 2103, 2104, 2105)
B0 = {'n': 5, 'particles': 50000, 'batches': 150, 'inactive': 50, 'active': 100}
THREADS, NICENESS = '12', 10
# D12: family alpha 1e-3, two-sided Sidak normal critical value
ALPHA = 1e-3
NG8, NG2 = 8, 2
# D5 (2 % on CASMO-2) and R4(a)' (1e-3; original 1e-4)
D5_REL = 0.02
R4A_BOUND, R4A_ORIGINAL = 1e-3, 1e-4
# R4(a2) (<= 50 pcm negligible) and R4(b)' (<= 100 negligible, <= 500 stated, stop above)
R4A2_PCM = 50.0
R4B_PCM = (100.0, 500.0)
# R5: fueled = >= 1e-3 of the fission production; stop above 5 %
FUELED = 1e-3
R5_STOP = 0.05
# R7': <= 2e-3 precise, <= 5e-3 stated, stop above
R7_X = (2e-3, 5e-3)
R7_COEFS = ('nu_sigma_f', 'sigma_a', 'D', 'scatter[1,0]')
# R9 (B8's statistic): k, L and slices 30-49 by absolute index, m = 142
R9_SLICES = tuple(range(30, 50))
R9_M = 142
R9_ZCRIT_PRINTED = 4.4923
# E7c: pilot budget N_p, I_p, A_p; H, w, f; entry t_rep <= (H - w) / f = 9000 s; K
E7C_PILOT = (20000, 20, 20)
E7C_H, E7C_W, E7C_F, E7C_F_ORIGINAL = 14400.0, 900.0, 1.5, 1.25
E7C_ENTRY = 9000.0
K_MAX = 2
TIMEOUT_EXITS = (124, 137)
# the necluster pins (addendum 2 table; prefixes as printed, the commit in
# full), the OQ-26 cluster build record, F3.1 deck prefixes, the pilots'
# tallies (A7), the B5 list (planner probe) with its 972 files, N10's tnas
# pilot manifest, k and leakage and N9's tnas pilot rates
CARD_NECLUSTER = {'executable_sha256': '290fa04a', 'libopenmc_sha256': '1fa00279',
                  'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978',
                  'cross_sections_sha256': '2789cb61', 'build_record_sha256': '0474211e'}
DECK_PREFIX = {'geometry.xml': 'b849d8b8', 'materials.xml': 'ede8507b'}
TALLIES_PREFIX = '6234c947'
B5_PREFIX, B5_LINES = 'b9033e8f', 972
C0_ENTRIES = ('./neutron/C0.h5', './wmp/006000.h5')
TNAS_MANIFEST_PREFIX = '856bc776'
TNAS_K = (0.99588239, 0.00118981)
TNAS_LEAKAGE = (0.0036, 0.00010463)
TNAS_RATES = (12284.589, 1508.953, 8.880, 3525.94)       # r_in, r_act, t_0, t_rep (N9)
NOT_HOSTS = ('owl', 'tnas')
VERDICT = ('E1', 'E2', 'E3', 'E4', 'E6', 'E8')
E4_TOL = {'a': 1e-12, 'b': 1e-10, 'c': 1e-10, 'd': 1e-12}
E8_LIMIT = 8e9
CASMO4_NEST = [[0], [1], [2, 3], [4, 5, 6, 7]]
CASMO2_NEST = [[0, 1, 2, 3], [4, 5, 6, 7]]

# ------------------------------------------------------------------ pins
# taken from the tree at the writing of this module (2026-10-20); every
# value below is re-verified from the files by the tests
TREE_FILES = 254
TREE_DIGEST = 'a2be7db26a4e562043dc7b5eb1b15ad1c9ec0ad5306526f9455a2654e9396c0c'
RUN_LIST_SHA256 = {2101: '03bd83e7e75f8acb3902923a0df2e59a961523ad818ad8e2777f7a87643fad7a',
                   2102: 'a90abf28e1255705008141513266c8ab15401e99b54f0ef815b0e85dd35c74aa',
                   2103: '5b3e69ad31eea5d3afd4c1e631d5ed962034bf0d39728d77426b18c2f0c17f4e',
                   2104: '2554eec885e1c5580bbe10b034fddc213debfd362d41bb85cbc24deade01a854',
                   2105: '5f359a87747ae81e1370a9b8e61fda64d0a665dba4f4982e8b359e333ea3cd65'}
STATEPOINT_SHA256 = {2101: '0c9236d2005a7c312c7b717f2f30e878c05762f8243d72a49b6616fd5ad564c7',
                     2102: '63fbe786384e4feb9c41b9ba48e11bc65e429de9dc20a20e615e6f580758c787',
                     2103: 'd363fef3a0d7be36263f7cbd8ebc2898437d7757b4d11311200bb9fc1f5456d9',
                     2104: '1dcb7cf0d66141a305c6e84d50e38d75afb06961b96a89e8021d210d5631dded',
                     2105: '643898632c34219c653202c6bb6e3c91ab32b3b920ba8ca89b7eaa1d0bc93a7b'}
EXPORTS = tuple(f'export_{s}' for s in SEEDS) + ('export_record',)
EXPORT_MANIFEST_SHA256 = {
    'export_2101': '0bcefe2aeddeab23969c94e6a66aa348be6183c32ea92e0a7f71e684a7ab3552',
    'export_2102': '651d929586b3d9744f5edfb6e6b86e62066856881ce8629762a9190afbbd6eb9',
    'export_2103': '62513763ec3a56fa6f7a78f95d0311ea1d35d1f91954a2a26a4cbe599ea8187f',
    'export_2104': 'c896a0c1853aa26f9b4b33267818590caba1d8ec07871b60687b812ea83f412d',
    'export_2105': '57ea67396ad1fdeacc1fb6322c94bcef0c9cfe340ef30d2ad9f59cdd8fc8aee8',
    'export_record': '25572f7446f539608c94547f091053a3fdef11c076ca3b9b5ea642dd65db25f6'}
CHECK_JSON_SHA256 = {
    'check_2101': 'be4978455f43ee9f4c7c82a5a655d77914e2ee1a9125b441c9bac74d8eba899f',
    'check_2102': 'a9eb0b60230f41299639be21c78524dd5438721c9f10b5839e18e06644f5843e',
    'check_2103': '8286cf061c1ecd20e12f6c6c05e1d828f9bbb9fa9a2a5ba4ea2192b8a168867c',
    'check_2104': '80443804ab5172c22ebf95195e8f54a10f1b8147efcb9e8f8f4ffafcc90b65c6',
    'check_2105': '2c6b8364cd3ad147409462079695079c686a40da66f20ea8089f0a99aa1f8d2e',
    'check_record': '8966a09f535c82c6e611e1256410b1dbf5b005de06145768a1f43c17db26715e'}
LEDGER_SHA256 = 'ed45c8ee528db7c047f2a53295e6e8d0f07f6fcd049a192b6c5ed613bdc305fa'
READINGS_SHA256 = '20e88a48194ef916059bba0affb67cd1d9ced78c62dfef36593a3ad78a961536'
SITE_CONFIG_SHA256 = '3151786a8545096fb8266aa71c5c432501ce1ac1760b5081d5b3905dc22f36b8'
TNAS_MANIFEST_SHA256 = '856bc7768a0e974e29e4693a4a5a5babd76e5ecfb5b09abcc2af2125cbf75b7d'
CPILOT_LIST_SHA256 = '443cee4d5a591fedf99ba4d660934b87c93518f8e144ae61ba44b616c7ffda78'
CPILOT_STATEPOINT_SHA256 = '829ae467a9e485f94c8478be798a42727d5740c8545e735bf67a6e18492b0c38'
# the worker index of each replica (ledger), and the kept Z range (export)
WORKER_OF = {2101: 0, 2102: 0, 2103: 2, 2104: 0, 2105: 1}
K0, K1 = 10, 70
TNAS_K0 = 20
FISSION_SLICES = (20, 49)
FUELED_SLICES = tuple(range(30, 50))

# decisions and values of record, this module's derivation at the writing
# (exact doubles; the tests recompute them and compare at 1e-12 relative)
PIN = {
    'R2_max_abs_Z': 1.0969405893028854, 'R2_argmax': (24, 0), 'R2_zcrit': 4.748411712903424,
    'R2_omgxs_max_abs_Z': 9.807852408295417, 'R2_omgxs_above': 1,
    'R2_spread_max_abs_Z': 6.600919275234701, 'R2_spread_above': 6,
    'R4a': (9.33978071675671e-05, 0.0002594552290986047),
    'R4a2_drho_T': 21.192930397442925, 'R4b_drho_L': 367.5881398789724,
    'R5_max_dev': 0.0027821542101024166,
    'R7_x_max': {'nu_sigma_f': 0.001976975267484922, 'sigma_a': 0.003608545801482562,
                 'D': 0.002091330774768143, 'scatter[1,0]': 0.001826444085596158},
    'R7_stated': {'nu_sigma_f': (), 'scatter[1,0]': (), 'D': ((49, 0),),
                  'sigma_a': ((30, 0), (45, 0), (46, 0), (47, 0), (48, 0), (49, 0))},
    'R9_max_abs_z': 2.9115418792131993, 'R9_argmax': 'sigma_a[33,0]',
    'R9_z_k': -1.1614684878098414, 'R9_z_L': 0.7219271476227002,
    'E7c_t_rep': 3496.4765169105,
    'k': 0.9944825753093116, 'k_replica_se': 0.0001742901539824186,
}
RTOL = 1e-9                 # the readings against this module's derivation
PTOL = 1e-12                # this module's derivation against PIN


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(got, want) -> float:
    """max|got - want| / max|want| (abs-max denominator, AGENTS.md)."""
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert g.shape == w.shape, (g.shape, w.shape)
    d = float(np.max(np.abs(g - w), initial=0.0))
    s = float(np.max(np.abs(w), initial=0.0))
    return d if s == 0.0 else d / s


def close(got, want, rtol=RTOL) -> bool:
    return rel(got, want) <= rtol


# ================================================================== references
def zcrit(m: int, alpha: float = ALPHA) -> float:
    """D12: Phi^-1(1 - (1 - (1 - alpha)^(1/m)) / 2), in 50-digit mpmath
    (erfinv), rounded once to a double; without mpmath (a venv without the
    ``test`` extra, which has it since 2026-10-31) the second route below
    (agreement to 1e-13 is tested where both exist)."""
    if mpmath is None:
        return zcrit_newton(m, alpha)
    mp = mpmath.mp.clone()
    mp.dps = 50
    a1 = 1 - (1 - mp.mpf(repr(alpha))) ** (mp.mpf(1) / m)
    return float(mp.sqrt(2) * mp.erfinv(1 - a1))


def zcrit_newton(m: int, alpha: float = ALPHA) -> float:
    """A second route: the per-test level by expm1/log1p, then Newton on
    erfc(z / sqrt 2) / 2 = level / 2 with math.erfc (libm)."""
    a1 = -math.expm1(math.log1p(-alpha) / m)
    q = a1 / 2.0
    z = 3.0
    for _ in range(100):
        f = 0.5 * math.erfc(z / math.sqrt(2.0)) - q
        dz = f / (math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi))
        z += dz
        if abs(dz) < 1e-15 * z:
            break
    return z


def pooled_z(r, se) -> np.ndarray:
    """D12: z_r = r / se_r per replica (axis 0), Z = sum_r z_r / sqrt(n)."""
    r, se = np.asarray(r, dtype=float), np.asarray(se, dtype=float)
    return (r / se).sum(axis=0) / math.sqrt(r.shape[0])


def spread_z(r) -> np.ndarray:
    """Z with the replica-spread se: mean / (sd(ddof 1) / sqrt(n))."""
    r = np.asarray(r, dtype=float)
    return r.mean(axis=0) / (r.std(axis=0, ddof=1) / math.sqrt(r.shape[0]))


def cross_z(xc, sc, xt, st):
    """B8 / R9: z = (x_c - x_t) / sqrt(s_c^2 + s_t^2)."""
    return (xc - xt) / math.sqrt(sc * sc + st * st)


def replica_se(values) -> float:
    """Sample sd (ddof 1) over replicas / sqrt(n)."""
    v = np.asarray(values, dtype=float)
    return float(v.std(axis=0, ddof=1) / math.sqrt(v.shape[0]))


def band(x: float, lo: float, hi: float, names=('precise', 'stated', 'stop')) -> str:
    """x <= lo: names[0]; lo < x <= hi: names[1]; above: names[2]."""
    return names[0] if x <= lo else (names[1] if x <= hi else names[2])


def d5_range(fission, flux, flux_std, rel_max=D5_REL):
    """D5: the contiguous range holding every slice with fission, extended
    outward one slice at a time while every group's relative standard error
    there is <= rel_max. Returns (fission_lo, fission_hi, k0, k1)."""
    fis = np.flatnonzero(np.asarray(fission) > 0)
    lo, hi = int(fis[0]), int(fis[-1])
    f0, f1 = lo, hi
    rel_err = np.asarray(flux_std, dtype=float) / np.asarray(flux, dtype=float)
    n = rel_err.shape[0]
    while lo - 1 >= 0 and bool(np.all(rel_err[lo - 1] <= rel_max)):
        lo -= 1
    while hi + 1 < n and bool(np.all(rel_err[hi + 1] <= rel_max)):
        hi += 1
    return f0, f1, lo, hi


def dropped_fraction(flux, k0, k1) -> np.ndarray:
    """Per group: the flux outside slices k0..k1 over the total (direct
    sums, no 1 - kept)."""
    f = np.asarray(flux, dtype=float)
    out = np.concatenate([f[:k0], f[k1 + 1:]], axis=0)
    return out.sum(axis=0) / f.sum(axis=0)


def fueled_slices(unit_total, share=FUELED) -> tuple:
    return tuple(int(i) for i in np.flatnonzero(np.asarray(unit_total) >= share))


def fission_weighted(beta, rate) -> np.ndarray:
    """sum_g beta[..., i, g] rate[..., g] / sum_g rate[..., g]."""
    beta, rate = np.asarray(beta, dtype=float), np.asarray(rate, dtype=float)
    return (beta * rate[..., None, :]).sum(axis=-1) / rate.sum(axis=-1)[..., None]


def t_rep(t_in, t_act, t_tot, pilot=E7C_PILOT, budget=(B0['particles'], B0['inactive'],
                                                      B0['active'])):
    """E7c: r_in = N_p I_p / t_in, r_act = N_p A_p / t_act, t_0 = t_tot -
    t_in - t_act; t_rep = t_0 + N (I / r_in + A / r_act)."""
    n_p, i_p, a_p = pilot
    n, i, a = budget
    r_in = n_p * i_p / t_in
    r_act = n_p * a_p / t_act
    t0 = t_tot - t_in - t_act
    return {'r_in': r_in, 'r_act': r_act, 't_0': t0, 't_rep': t0 + n * (i / r_in + a / r_act)}


def parse_utc(text: str) -> float:
    return datetime.strptime(text, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).timestamp()


def max_concurrent(intervals) -> int:
    """Largest number of [start, end) intervals holding one instant."""
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals],
                    key=lambda t: (t[0], t[1]))
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


ABS_PATH = re.compile(r'(?<![A-Za-z0-9_.<>:/+-])/[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_.-]+)*')


def foreign_paths(text: str) -> list:
    """Absolute paths in a cluster-side record other than /usr ones (the
    no-site-string rule: paths are relative or labelled)."""
    return [p for p in ABS_PATH.findall(text) if not (p == '/usr' or p.startswith('/usr/'))]


def host_problems(seed: int, worker: int, mgxs_run: dict, run_info: dict) -> list:
    """Addendum 2, "Run records": the host is non-empty, the same in both
    run records and every preflight poll, the label of the ledger's worker
    index and neither owl nor tnas."""
    out = []
    host = mgxs_run.get('host')
    if not isinstance(host, str) or not host.strip():
        return [f'{seed}: empty host']
    if run_info.get('host') != host:
        out.append(f'{seed}: run_info host {run_info.get("host")!r} != {host!r}')
    polls = mgxs_run.get('preflight', {}).get('polls', [])
    if not polls:
        out.append(f'{seed}: no preflight poll')
    out += [f'{seed}: poll host {p.get("host")!r}' for p in polls if p.get('host') != host]
    if host != f'necluster worker {worker}':
        out.append(f'{seed}: host {host!r} is not worker {worker}')
    words = set(re.findall(r'[a-z0-9]+', host.lower()))
    out += [f'{seed}: host names {h}' for h in NOT_HOSTS if h in words]
    if mgxs_run.get('host_identity', {}).get('label') != host:
        out.append(f'{seed}: host_identity label differs')
    if mgxs_run.get('host_identity', {}).get('host_match') is not True:
        out.append(f'{seed}: host_match not true')
    return out


def ledger_problems(job: dict, mgxs_run: dict, run_info: dict, runtime: dict,
                    log_elapsed: float, list_sha: str, meta: dict) -> list:
    """The ledger against the run records: each field equal to its source."""
    out = []

    def eq(key, want):
        if job.get(key) != want:
            out.append(f'{job.get("seed")}: ledger {key} {job.get(key)!r} != {want!r}')

    pf = mgxs_run['preflight']
    ob = mgxs_run['openmc_binary']
    eq('host_mgxs_run', mgxs_run['host'])
    eq('host_run_info', run_info['host'])
    eq('host_from_run_records', mgxs_run['host'])
    eq('build', mgxs_run['build'])
    eq('executable_sha256', ob['sha256'])
    eq('libopenmc_sha256', ob['libopenmc']['sha256'])
    eq('commit_printed', ob['commit_hash_printed'])
    eq('OMP_NUM_THREADS', mgxs_run['OMP_NUM_THREADS'])
    eq('niceness', mgxs_run['niceness'])
    eq('preflight_polls', len(pf['polls']))
    eq('preflight_load1', pf['polls'][-1]['loadavg'][0])
    eq('loadavg_end_run_record', mgxs_run['loadavg_end'])
    eq('peak_rss_children_bytes', mgxs_run['peak_rss_children_bytes'])
    eq('t_tot_state_point_s', runtime['total'])
    eq('t_inactive_s', runtime['inactive batches'])
    eq('t_active_s', runtime['active batches'])
    eq('t_tot_s', log_elapsed)
    for k in ('run_list_sha256_owl', 'run_list_sha256_record', 'run_list_sha256_worker_file',
              'run_list_sha256_worker'):
        eq(k, list_sha)
    eq('lists_equal', True)
    eq('utc_start', meta['start_utc'])
    eq('utc_end', meta['end_utc'])
    eq('exit_code', meta['exit'])
    if 'probe_record_sha256' in job:
        eq('probe_record_sha256', mgxs_run['host_identity']['host_probe_sha256'])
    if 'site_config_sha256' in job:
        eq('site_config_sha256', mgxs_run['host_identity']['site_config_sha256'])
    return out


# ================================================================== CI: references
# Phi^-1(0.9995) to 50 digits (mpmath at 60 digits, erfinv)
Z_9995 = float('3.2905267314918947932216270353746491792162269256774')


def test_zcrit_newton_route_and_the_cards_values():
    """D12's z_crit by the expm1/Newton route (no mpmath needed): m = 1 is the
    two-sided 1e-3 normal value 3.29052673149189479... within 4 ulp; the
    card's printed values z_crit(312) = 4.657, z_crit(496) = 4.752,
    z_crit(142) = 4.4923 (B8) at their printed precision; z_crit rises with
    m, and m = 61 (the kept slices, not 8 x 61) is 0.44 lower than m = 488."""
    assert abs(zcrit_newton(1) - Z_9995) <= 4 * math.ulp(Z_9995)
    assert round(zcrit_newton(312), 3) == 4.657
    assert round(zcrit_newton(496), 3) == 4.752
    assert round(zcrit_newton(142), 4) == R9_ZCRIT_PRINTED
    assert zcrit_newton(61) < zcrit_newton(142) < zcrit_newton(488) < zcrit_newton(496)
    assert zcrit_newton(488) - zcrit_newton(61) > 0.43
    assert abs(zcrit_newton(488) - PIN['R2_zcrit']) <= 1e-13 * PIN['R2_zcrit']


@needs_mpmath
def test_zcrit_two_routes_agree():
    """D12's z_crit by 50-digit mpmath and by expm1/Newton agree to 1e-13;
    the mpmath route is correctly rounded at m = 1 and gives the pinned
    z_crit(488)."""
    for m in (1, 2, 61, 142, 312, 488, 496, 1000):
        assert abs(zcrit(m) - zcrit_newton(m)) <= 1e-13 * zcrit(m), m
    assert zcrit(1) == Z_9995
    assert round(zcrit(312), 3) == 4.657
    assert round(zcrit(496), 3) == 4.752
    assert round(zcrit(142), 4) == R9_ZCRIT_PRINTED
    assert zcrit(61) < zcrit(142) < zcrit(488) < zcrit(496)
    assert zcrit(488) == PIN['R2_zcrit']


def test_pooled_z_and_spread_z_closed_forms():
    """Pooled Z divides by sqrt(n), not n; equal z_r = c give Z = c sqrt(n);
    the spread Z is the t statistic of the replicas."""
    r = np.array([[1.0, -2.0], [1.0, -2.0], [1.0, -2.0], [1.0, -2.0]])
    se = np.array([[0.5, 1.0]] * 4)
    assert np.array_equal(pooled_z(r, se), np.array([4.0, -4.0]))
    r = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert spread_z(r[:, None])[0] == pytest.approx(3.0 / (math.sqrt(2.5) / math.sqrt(5.0)),
                                                    rel=1e-15)
    assert cross_z(3.0, 3.0, -1.0, 4.0) == 0.8
    assert replica_se([1.0, 3.0]) == 1.0


def test_bands_at_their_exact_edges():
    """R7' and R4(b)' bands: the lower edge is in the first class, the upper
    edge in the second, the next double above it in the third."""
    lo, hi = R7_X
    assert band(lo, lo, hi) == 'precise'
    assert band(np.nextafter(lo, 1.0), lo, hi) == 'stated'
    assert band(hi, lo, hi) == 'stated'
    assert band(np.nextafter(hi, 1.0), lo, hi) == 'stop'
    n = ('negligible', 'stated', 'stop')
    assert band(100.0, *R4B_PCM, names=n) == 'negligible'
    assert band(500.0, *R4B_PCM, names=n) == 'stated'
    assert band(np.nextafter(500.0, 1e9), *R4B_PCM, names=n) == 'stop'


def test_d5_and_dropped_fraction_on_a_designed_slab():
    """D5 on 12 slices: fission in 4-6; relative errors 1 % inward of 2-9,
    exactly 2 % at 2 (kept: <= is inclusive) and 3 % at slice 1 and 10, so
    the range is 2-9; the dropped fraction is the flux of 0, 1, 10, 11 over
    the total, per group."""
    fission = np.zeros(12)
    fission[4:7] = 1.0
    flux = np.ones((12, 2))
    flux[:, 1] = 2.0
    rel_err = np.full((12, 2), 0.01)
    rel_err[2] = 0.02
    rel_err[1, 1] = rel_err[10, 0] = 0.03
    assert d5_range(fission, flux, rel_err * flux) == (4, 6, 2, 9)
    got = dropped_fraction(flux, 2, 9)
    assert np.array_equal(got, np.array([4.0 / 12.0, 8.0 / 24.0]))
    rel_err[2, 0] = np.nextafter(0.02, 1.0)
    assert d5_range(fission, flux, rel_err * flux)[2] == 3


def test_fueled_and_fission_weighted_beta_closed_forms():
    """The fueled set is >= the share (inclusive); the fission-weighted beta
    of a two-group, one-family table weights by the rates, not the mean."""
    assert fueled_slices([0.0, 1e-3, np.nextafter(1e-3, 0.0), 0.5]) == (1, 3)
    beta = np.array([[2e-3, 4e-3]])
    assert fission_weighted(beta, np.array([1.0, 3.0]))[0] == pytest.approx(3.5e-3, rel=1e-15)
    assert beta.mean(axis=1)[0] == 3e-3


def test_e7c_formula_at_the_cards_tnas_numbers_and_entry_edge():
    """E7c's formula is E7''s: with the tnas pilot's printed rates (N9)
    t_rep = 8.880 + 5e4 (50 / 12284.589 + 100 / 1508.953) = 3525.94 s at the
    printed precision; the entry bound (H - w) / f is 9000 s exactly; the
    formula from runtimes inverts the rates (pilot budget 2e4, 20, 20)."""
    r_in, r_act, t0, want = TNAS_RATES
    got = t0 + B0['particles'] * (B0['inactive'] / r_in + B0['active'] / r_act)
    assert round(got, 2) == want
    assert (E7C_H - E7C_W) / E7C_F == E7C_ENTRY
    assert E7C_F * E7C_ENTRY + E7C_W == E7C_H
    t_in = 2e4 * 20 / r_in
    t_act = 2e4 * 20 / r_act
    e = t_rep(t_in, t_act, t_in + t_act + t0)
    assert e['r_in'] == pytest.approx(r_in, rel=1e-15)
    assert e['r_act'] == pytest.approx(r_act, rel=1e-15)
    assert e['t_rep'] == pytest.approx(got, rel=1e-14)


def test_max_concurrent_and_foreign_paths():
    assert max_concurrent([(0, 10), (10, 20)]) == 1
    assert max_concurrent([(0, 10), (5, 20), (6, 7)]) == 3
    assert foreign_paths('"/usr/bin/python3.12" -DHDF5_ROOT=/usr cluster.prefix/bin') == []
    assert foreign_paths('x "/home/u/gw/run" https://docs.openmc.org/en') == ['/home/u/gw/run']
    assert foreign_paths('+/- 1e-3 <home>/git and a/b/c') == []


def _stand_in_records():
    mgxs_run = {'host': 'necluster worker 1', 'build': 'necluster', 'OMP_NUM_THREADS': '12',
                'niceness': 10, 'loadavg_end': [1.0, 2.0, 3.0], 'peak_rss_children_bytes': 7,
                'host_identity': {'label': 'necluster worker 1', 'host_match': True,
                                  'host_probe_sha256': 'aa' * 32,
                                  'site_config_sha256': 'bb' * 32},
                'preflight': {'polls': [{'host': 'necluster worker 1', 'loadavg': [5.0, 0, 0]},
                                        {'host': 'necluster worker 1', 'loadavg': [4.5, 0, 0]}]},
                'openmc_binary': {'sha256': 'e' * 64, 'libopenmc': {'sha256': 'l' * 64},
                                  'commit_hash_printed': 'c' * 40},
                'wall_time_s_wrapper': 3454.9}
    run_info = {'host': 'necluster worker 1', 'wall_time_s': 3454.3}
    runtime = {'total': 3452.6, 'inactive batches': 106.4, 'active batches': 3334.6}
    meta = {'start_utc': '2026-10-20T17:53:38Z', 'end_utc': '2026-10-20T18:51:13Z', 'exit': 0}
    job = {'seed': 2105, 'host_mgxs_run': mgxs_run['host'], 'host_run_info': run_info['host'],
           'host_from_run_records': mgxs_run['host'], 'build': 'necluster',
           'executable_sha256': 'e' * 64, 'libopenmc_sha256': 'l' * 64,
           'commit_printed': 'c' * 40, 'OMP_NUM_THREADS': '12', 'niceness': 10,
           'preflight_polls': 2, 'preflight_load1': 4.5, 'loadavg_end_run_record': [1.0, 2.0, 3.0],
           'peak_rss_children_bytes': 7, 't_tot_state_point_s': 3452.6,
           't_inactive_s': 106.4, 't_active_s': 3334.6, 't_tot_s': 3452.7,
           'run_list_sha256_owl': 'f' * 64, 'run_list_sha256_record': 'f' * 64,
           'run_list_sha256_worker_file': 'f' * 64, 'run_list_sha256_worker': 'f' * 64,
           'lists_equal': True, 'utc_start': meta['start_utc'], 'utc_end': meta['end_utc'],
           'exit_code': 0, 'probe_record_sha256': 'aa' * 32, 'site_config_sha256': 'bb' * 32}
    return job, mgxs_run, run_info, runtime, meta


def test_record_checkers_on_stand_in_records():
    """The checkers accept a consistent stand-in and name each defect: a
    run_info host differing from mgxs_run.json's, a poll host, a label of
    another worker, a label naming owl or tnas, an empty host (M14); a
    ledger t_tot from the wall time, a log elapsed time in the state point
    field, a list sha256 of another file, a launch exit not recorded
    (M15)."""
    job, mr, ri, rt, meta = _stand_in_records()
    assert host_problems(2105, 1, mr, ri) == []
    assert ledger_problems(job, mr, ri, rt, 3452.7, 'f' * 64, meta) == []
    bad = dict(ri, host='necluster worker 2')
    assert any('run_info host' in p for p in host_problems(2105, 1, mr, bad))
    mr2 = json.loads(json.dumps(mr))
    mr2['preflight']['polls'][0]['host'] = 'necluster worker 0'
    assert any('poll host' in p for p in host_problems(2105, 1, mr2, ri))
    assert any('is not worker' in p for p in host_problems(2105, 2, mr, ri))
    for name in ('owl', 'tnas'):
        mr3 = json.loads(json.dumps(mr))
        mr3['host'] = mr3['host_identity']['label'] = f'{name} worker 1'
        for p in mr3['preflight']['polls']:
            p['host'] = mr3['host']
        probs = host_problems(2105, 1, mr3, dict(ri, host=mr3['host']))
        assert any(f'names {name}' in p for p in probs)
    assert host_problems(2105, 1, dict(mr, host=''), ri) == ['2105: empty host']
    for key, val in (('t_tot_state_point_s', mr['wall_time_s_wrapper']),
                     ('t_tot_state_point_s', ri['wall_time_s']),
                     ('t_tot_state_point_s', 3452.7),
                     ('run_list_sha256_owl', 'e' * 64), ('exit_code', None)):
        assert ledger_problems(dict(job, **{key: val}), mr, ri, rt, 3452.7, 'f' * 64, meta), key


# ================================================================== the record
@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs directory holding the P3 record: MSRNOISE_WP2_P3_RUNS if
    set, else 00runs of this checkout or of the main worktree of a linked
    one (git rev-parse --git-common-dir, without any GIT_* variable). A
    marker the running user cannot read is absent."""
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
        if readable_file(c / P3_REL / 'ledger.json') and readable_dir(c / P3_REL):
            return c
    return None


def test_unreadable_records_read_as_absent(tmp_path, monkeypatch):
    """The CI rule (the runner's user cannot read the owner's 00runs/): a
    P3 record behind a directory the running user cannot traverse, or with
    an unreadable ledger, is absent; _runs_root finds none and raises
    nothing; a readable one is found."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    root = tmp_path / 'runs'
    marker = root / P3_REL / 'ledger.json'
    marker.parent.mkdir(parents=True)
    marker.write_text('{}')
    monkeypatch.setenv(RUNS_ENV, str(root))
    _runs_root.cache_clear()
    try:
        assert _runs_root() == root
        os.chmod(root, 0o600)
        _runs_root.cache_clear()
        assert _runs_root() is None
        os.chmod(root, 0o700)
        os.chmod(marker, 0o000)
        _runs_root.cache_clear()
        assert _runs_root() is None
        monkeypatch.setenv(RUNS_ENV, str(tmp_path / 'absent'))
        _runs_root.cache_clear()
        assert _runs_root() is None
    finally:
        os.chmod(root, 0o700)
        os.chmod(marker, 0o600)
        _runs_root.cache_clear()


def _need_file(path: Path) -> Path:
    if not readable_file(path):
        pytest.skip(f'{path} is absent or unreadable')
    return path


def _need_dir(path: Path) -> Path:
    if not readable_dir(path):
        pytest.skip(f'{path} is absent or unreadable')
    return path


@pytest.fixture(scope='module')
def p3() -> Path:
    root = _runs_root()
    if root is None:
        pytest.skip('the P3 run of record (00runs/wp2_surrogate/2026-10-20/p3) is absent')
    return root / P3_REL


@pytest.fixture(scope='module')
def tnas_pilot(p3) -> Path:
    return _need_dir(p3.parents[2] / TNAS_PILOT_REL)


@pytest.fixture(scope='module')
def cpilot(p3) -> Path:
    return _need_dir(p3.parents[2] / CPILOT_REL)


@lru_cache(maxsize=None)
def _json(path: str) -> dict:
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=None)
def _npz(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def J(p: Path) -> dict:
    return _json(str(_need_file(p)))


def N(p: Path) -> dict:
    return _npz(str(_need_file(p)))


def readings(p3: Path) -> dict:
    return J(p3 / 'readings' / 'r_readings.json')


def reps(p3: Path) -> list:
    """The five replica arrays of the record export (seed order)."""
    return [N(p3 / 'export_record' / f'replica_{s}.npz') for s in SEEDS]


def art(p3: Path, layout='z', struct='casmo-2') -> dict:
    return N(p3 / 'export_record' / f'surrogate_{layout}_{struct}' / 'surrogate.npz')


def meta_of(a: dict) -> dict:
    return json.loads(str(a['metadata']))


def ce(p3: Path, export='export_record') -> dict:
    return N(p3 / export / 'ce_reference.npz')


def ce_se(p3: Path) -> dict:
    return N(p3 / 'export_record' / 'ce_reference_replica_se.npz')


def _launch_meta(p3: Path, seed: int) -> dict:
    d = p3 / 'back' / f'meta_{seed}'
    text = (_need_file(d / 'launch.meta')).read_text().split('\n')
    start = re.match(r'start_utc (\S+) ', text[0]).group(1)
    end = re.match(r'end_utc (\S+) .* rc (\d+)$', text[1].strip())
    return {'start_utc': start, 'end_utc': end.group(1), 'rc': int(end.group(2)),
            'exit': int(_need_file(d / 'launch.exit').read_text().strip())}


@lru_cache(maxsize=None)
def _statepoint(path: str) -> dict:
    with h5py.File(path, 'r') as f:
        return {'runtime': {k: float(f['runtime'][k][()]) for k in f['runtime']},
                'n_particles': int(f['n_particles'][()]), 'n_batches': int(f['n_batches'][()]),
                'n_inactive': int(f['n_inactive'][()]), 'seed': int(f['seed'][()]),
                'k_combined': np.asarray(f['k_combined'][()], dtype=float)}


def statepoint(p3: Path, seed: int) -> dict:
    return _statepoint(str(_need_file(p3 / 'back' / f'run_{seed}' / 'statepoint.150.h5')))


def _log_elapsed(p3: Path, seed: int) -> float:
    text = _need_file(p3 / 'back' / f'run_{seed}' / 'run_stdout.log').read_text()
    m = re.findall(r'Total time elapsed\s*=\s*(\S+) seconds', text)
    assert len(m) == 1, m
    return float(m[0])


def _tfm_c_necluster() -> tuple:
    """NECLUSTER_BUILD and NECLUSTER_BUILD_LABEL of tools/tfm_c.py, read from
    its syntax tree (never imported)."""
    out = {}
    for node in ast.parse((ROOT / 'tools' / 'tfm_c.py').read_text()).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ('NECLUSTER_BUILD', 'NECLUSTER_BUILD_LABEL',
                                                        'XS_SHA256'):
                    out[t.id] = ast.literal_eval(node.value)
    return out['NECLUSTER_BUILD'], out['NECLUSTER_BUILD_LABEL'], out['XS_SHA256']


def _tool_record_sha256() -> str:
    for node in ast.parse((ROOT / 'tools' / 'mgxs_surrogate.py').read_text()).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == 'NECLUSTER_BUILD_RECORD_SHA256':
                    return ast.literal_eval(node.value)
    raise AssertionError('NECLUSTER_BUILD_RECORD_SHA256 not found')


# ------------------------------------------------------------------ 1. binding
BOUND_DIRS = ('back', 'build_record_necluster', 'gen', 'readings', 'workers')


def _tree_list(p3: Path) -> list:
    dirs = list(BOUND_DIRS) + sorted(d.name for d in p3.iterdir()
                                     if d.is_dir() and d.name.startswith(('export_', 'check_')))
    files = [Path('ledger.json')]
    for d in dirs:
        for dp, _dn, fn in os.walk(p3 / d):
            files += [(Path(dp) / f).relative_to(p3) for f in fn]
    out = []
    for f in files:
        _need_file(p3 / f)
        out.append((f.as_posix(), sha256(p3 / f)))
    return sorted(out)


def test_tree_bound_by_its_sha256_list(p3):
    """The bound part of the run tree, every file by sha256, equals the list
    of the writing (254 files, digest pinned); the ledger and the readings
    are among them and carry their pinned sha256."""
    lst = _tree_list(p3)
    text = ''.join(f'{h}  {p}\n' for p, h in lst)
    assert len(lst) == TREE_FILES
    assert hashlib.sha256(text.encode()).hexdigest() == TREE_DIGEST
    d = dict(lst)
    assert d['ledger.json'] == LEDGER_SHA256
    assert d['readings/r_readings.json'] == READINGS_SHA256
    br = d['build_record_necluster/build_record.json']
    assert br.startswith(CARD_NECLUSTER['build_record_sha256'])


def test_run_lists_equal_and_verify(p3):
    """R1 (addendum 2): per replica the worker's, owl's and the record's
    sha256 lists are byte-equal, their sha256 is the ledger's and the pin,
    and they verify the run directory file by file and cover it; the state
    point sha256 is the export provenance's and run_info's."""
    ledger = J(p3 / 'ledger.json')
    prov = meta_of(art(p3))['provenance']
    assert prov['seeds'] == list(SEEDS)
    for i, s in enumerate(SEEDS):
        base = p3 / 'back' / f'run_{s}'
        lists = [_need_file(p3 / 'back' / f'run_{s}.{w}.sha256').read_bytes()
                 for w in ('worker', 'owl', 'record')]
        assert lists[0] == lists[1] == lists[2]
        assert hashlib.sha256(lists[0]).hexdigest() == RUN_LIST_SHA256[s]
        entries = {}
        for line in lists[0].decode().splitlines():
            h, name = line.split('  ', 1)
            entries[name.removeprefix('./')] = h
        assert set(entries) == {f.name for f in base.iterdir() if f.is_file()}
        for name, h in entries.items():
            assert sha256(base / name) == h, (s, name)
        assert entries['statepoint.150.h5'] == STATEPOINT_SHA256[s]
        assert prov['statepoint_sha256'][i] == STATEPOINT_SHA256[s]
        ri = J(base / 'run_info.json')
        assert ri['statepoints_sha256'] == {'statepoint.150.h5': STATEPOINT_SHA256[s]}
        job = [j for j in ledger['jobs'] if j['seed'] == s]
        assert len(job) == 1 and job[0]['run_list_sha256_owl'] == RUN_LIST_SHA256[s]


def test_export_manifests_and_checks_verify(p3):
    """Each export manifest's sha256 is pinned, lists every file below the
    export but itself and verifies each; each check's check.json is pinned,
    is its manifest's only file and names its export's manifest sha256."""
    for e in EXPORTS:
        d = _need_dir(p3 / e)
        man_path = d / 'manifest.json'
        assert sha256(man_path) == EXPORT_MANIFEST_SHA256[e]
        man = J(man_path)
        present = {f.relative_to(d).as_posix() for f in d.rglob('*') if f.is_file()} - {'manifest.json'}
        assert set(man['files_sha256']) == present, e
        for name, h in man['files_sha256'].items():
            assert sha256(d / name) == h, (e, name)
        c = p3 / e.replace('export_', 'check_')
        cj = c / 'check.json'
        assert sha256(cj) == CHECK_JSON_SHA256[c.name]
        assert J(c / 'manifest.json')['files_sha256'] == {'check.json': CHECK_JSON_SHA256[c.name]}
        assert J(cj)['export_manifest_sha256'] == EXPORT_MANIFEST_SHA256[e]
    rec = J(p3 / 'export_record' / 'manifest.json')['files_sha256']
    for s in SEEDS:
        one = J(p3 / f'export_{s}' / 'manifest.json')['files_sha256']
        assert one[f'replica_{s}.npz'] == rec[f'replica_{s}.npz']
        assert [k for k in one if k.startswith('replica_')] == [f'replica_{s}.npz']


def test_pilots_of_record_bound(tnas_pilot, cpilot):
    """The two references: the tnas pilot of record (N10: manifest
    856bc776..., k 0.99588239 +- 0.00118981, leakage 0.0036 +- 0.00010463,
    D5 kept 20-58) and the P3b cluster pilot of record (its run list and
    state point by sha256, seed 2001, 2e4 x 40 with 20 inactive, necluster,
    worker 0, phase P3b)."""
    assert sha256(tnas_pilot / 'manifest.json') == TNAS_MANIFEST_SHA256
    assert TNAS_MANIFEST_SHA256.startswith(TNAS_MANIFEST_PREFIX)
    t = N(tnas_pilot / 'ce_reference.npz')
    assert round(float(t['k_combined'][0]), 8) == TNAS_K[0]
    assert round(float(t['k_combined'][1]), 8) == TNAS_K[1]
    assert round(float(t['leakage'][0]), 8) == TNAS_LEAKAGE[0]
    assert round(float(t['leakage'][1]), 8) == TNAS_LEAKAGE[1]
    tr = J(tnas_pilot / 'export.json')['truncation']['z']
    assert (tr['k0'], tr['k1']) == (TNAS_K0, 58)
    lst = _need_file(cpilot / 'back' / 'run_seed2001.owl.sha256').read_bytes()
    assert hashlib.sha256(lst).hexdigest() == CPILOT_LIST_SHA256
    assert lst == _need_file(cpilot / 'back' / 'run_seed2001.record.sha256').read_bytes()
    sp = cpilot / 'back' / 'run_seed2001' / 'statepoint.40.h5'
    assert sha256(_need_file(sp)) == CPILOT_STATEPOINT_SHA256
    assert f'{CPILOT_STATEPOINT_SHA256}  ./statepoint.40.h5' in lst.decode()
    mr = J(cpilot / 'back' / 'run_seed2001' / 'mgxs_run.json')
    assert (mr['build'], mr['phase'], mr['host']) == ('necluster', 'P3b', 'necluster worker 0')


# ------------------------------------------------------------------ 2. R1
def test_r1_exports_checks_and_verdicts(p3):
    """R1: five single-replica exports and the record export of all five;
    every export and check exited 0; each check's verdict is exactly E1, E2,
    E3, E4, E6, E8, all true, pass true, phase P3, build necluster with the
    pinned cluster record; the readings' R1 block says the same, its lists
    flags (line count, worker = owl, owl = record) re-derived here from the
    three lists of each replica."""
    exits = J(p3 / 'readings' / 'exits.json')
    assert exits == {f'{k}_{e}': 0 for e in [str(s) for s in SEEDS] + ['record']
                     for k in ('export', 'check')}
    for e in EXPORTS:
        ej = J(p3 / e / 'export.json')
        seeds = [r['seed'] for r in ej['replicas']]
        assert seeds == (list(SEEDS) if e == 'export_record' else [int(e.split('_')[1])])
        assert ej['phase'] == 'P3' and ej['build'] == 'necluster'
        assert ej['build_record']['sha256'] == _tool_record_sha256()
        cj = J(p3 / e.replace('export_', 'check_') / 'check.json')
        assert tuple(cj['verdicts']) == VERDICT and all(cj['verdicts'].values())
        assert cj['pass'] is True and cj['phase'] == 'P3'
        for k in VERDICT:
            assert cj['results'][k]['pass'] is True, (e, k)
        assert [r['seed'] for r in cj['results']['E1']['replicas']] == seeds
        rr = readings(p3)['R1']['exports'][e]
        assert rr['export_rc'] == rr['check_rc'] == 0 and rr['pass'] is True
        assert rr['n_replicas'] == len(seeds) and all(rr['verdicts'].values())
    flags = readings(p3)['R1']['lists']
    assert set(flags) == {str(s) for s in SEEDS}
    for s in SEEDS:
        w, o, r = (_need_file(p3 / 'back' / f'run_{s}.{k}.sha256').read_bytes()
                   for k in ('worker', 'owl', 'record'))
        want = {'worker_lines': len(w.decode().splitlines()),
                'worker_eq_owl': w == o, 'owl_eq_record': o == r}
        got = flags[str(s)]
        assert got == want and all(type(got[k]) is type(want[k]) for k in want), (s, got)
    assert readings(p3)['R1']['pass'] is True


def test_r1_e3_e6_with_the_surrogate_reader(p3, tmp_path):
    """E3 and E6 again: every artifact of the six exports passes
    surrogate.read, its sha256 is its manifest's, and written again it gives
    byte-equal npz and manifest files; the artifacts carry the D13 label."""
    n = 0
    for e in EXPORTS:
        for d in sorted((p3 / e).glob('surrogate_*')):
            s = surrogate.read(d)
            meta = s.metadata()
            assert meta['model_fidelity'] == 'diffusion_surrogate'
            assert meta['provenance']['build'] == 'necluster'
            out = tmp_path / f'{e}_{d.name}'
            s.write(out)
            assert (out / 'surrogate.npz').read_bytes() == (d / 'surrogate.npz').read_bytes()
            assert (out / 'manifest.json').read_bytes() == (d / 'manifest.json').read_bytes()
            n += 1
    assert n == 36


def _coarse_sum(a, nest, axis):
    return np.stack([np.take(a, g, axis=axis).sum(axis=axis) for g in nest], axis=axis)


def test_r1_e4_identities_per_replica(p3):
    """E4 again per replica (replica arrays of the record export, which are
    those of the single-replica exports): (a) CASMO-4 and -2 rates of
    nu_sigma_f, sigma_a, sigma_t and both scatter forms (record with the
    tracklength flux, openmc.mgxs with the analog flux) equal the CASMO-8
    sums, Z and XZ, within 1e-12; (b) Z (2 cm) and XZ (4 cm x 4 cm, x
    fastest) summed to 4 cm full-width slices agree in flux and nu-fission
    rate within 1e-10; (c) the Z sum of the nu-fission rate is G0's within
    1e-10; (d) raw chi-prompt (fissile slices and G0) and chi-delayed sum to
    1 within 1e-12."""
    worst = {k: 0.0 for k in 'abcd'}
    for r in reps(p3):
        for lay in ('Z', 'XZ'):
            for st, nest in (('CASMO-4', CASMO4_NEST), ('CASMO-2', CASMO2_NEST)):
                for c, w in (('nu_sigma_f', 'nu_sigma_f_flux'), ('sigma_a', 'sigma_a_flux'),
                             ('sigma_t', 'flux')):
                    fine = r[f'{lay}__CASMO-8__{c}'] * r[f'{lay}__CASMO-8__{w}']
                    got = r[f'{lay}__{st}__{c}'] * r[f'{lay}__{st}__{w}']
                    worst['a'] = max(worst['a'], rel(got, _coarse_sum(fine, nest, 1)))
                for c, w in (('scatter', 'flux'), ('scatter_openmc_mgxs', 'scatter_flux')):
                    fine = r[f'{lay}__CASMO-8__{c}'] * r[f'{lay}__CASMO-8__{w}'][:, None, :]
                    want = _coarse_sum(_coarse_sum(fine, nest, 1), nest, 2)
                    got = r[f'{lay}__{st}__{c}'] * r[f'{lay}__{st}__{w}'][:, None, :]
                    worst['a'] = max(worst['a'], rel(got, want))
        for q in ('flux', 'nu_fission_rate'):
            z = r[f'Z__CASMO-8__{q}'].reshape(40, 2, NG8).sum(axis=1)
            xz = r[f'XZ__CASMO-8__{q}'].reshape(40, 45, NG8).sum(axis=1)
            worst['b'] = max(worst['b'], rel(xz, z))
        worst['c'] = max(worst['c'], rel(r['Z__CASMO-8__nu_fission_rate'].sum(axis=0),
                                         r['G0__CASMO-8__nu_fission_rate']))
        for lay in ('Z', 'XZ'):
            den = r[f'{lay}__CASMO-8__chi_denominator']
            cp = r[f'{lay}__CASMO-8__chi_prompt'][den > 0]
            assert cp.shape[0] > 0
            worst['d'] = max(worst['d'], float(np.max(np.abs(cp.sum(axis=1) - 1.0))))
        worst['d'] = max(worst['d'], abs(float(r['G0__CASMO-8__chi_prompt'].sum()) - 1.0),
                         float(np.max(np.abs(r['G0__CASMO-8__chi_delayed'].sum(axis=1) - 1.0))))
    for k, tol in E4_TOL.items():
        assert worst[k] <= tol, (k, worst[k])


def test_r1_e1_necluster_pins(p3):
    """E1 against the necluster pins: each replica's mgxs_run.json pins
    (expected and got) equal tools/tfm_c.py's NECLUSTER_BUILD, its library
    index and the pinned cluster build record, the card's prefixes and the
    build label; the build record's three keys are NECLUSTER_BUILD's and its
    sha256 the tool's pin; the check's E1 judged every replica."""
    nb, label, xs = _tfm_c_necluster()
    br_path = p3 / 'build_record_necluster' / 'build_record.json'
    br_sha = sha256(_need_file(br_path))
    assert br_sha == _tool_record_sha256()
    br = J(br_path)
    assert {k: br[k] for k in nb} == nb
    want = dict(nb, cross_sections_sha256=xs, build_record_sha256=br_sha)
    for k, pre in CARD_NECLUSTER.items():
        assert want[k].startswith(pre), k
    for s in SEEDS:
        mr = J(p3 / 'back' / f'run_{s}' / 'mgxs_run.json')
        assert mr['build'] == mr['pins']['build'] == 'necluster'
        assert mr['build_label'] == mr['pins']['build_label'] == label
        assert mr['pins']['expected'] == want and mr['pins']['got'] == want
        assert mr['pins']['pass'] is True and mr['pins']['unequal'] == []
        assert mr['pins']['build_record_entries'] == nb
        ob = mr['openmc_binary']
        assert (ob['sha256'], ob['libopenmc']['sha256'], ob['commit_hash_printed']) == \
            (nb['executable_sha256'], nb['libopenmc_sha256'], nb['commit_hash_printed'])
        assert mr['cross_sections']['sha256'] == xs
        assert f"Commit hash: {nb['commit_hash_printed']}" in ob['version_output']
        ri = J(p3 / 'back' / f'run_{s}' / 'run_info.json')
        assert ri['openmc_binary'] == ob and ri['cross_sections'] == mr['cross_sections']
    e1 = J(p3 / 'check_record' / 'check.json')['results']['E1']
    assert e1['export_build'] == 'necluster'
    for r in e1['replicas']:
        assert r['got'] == want and r['pins_pass'] is True and all(r['equal_to_build_pins'].values())


@needs_h5py
def test_export_provenance_names_the_replicas(p3):
    """Addendum 2, "Run records": each export's replicas (export.json) name
    the seed, the worker label, libopenmc and the printed commit of the
    necluster build, the state point, run record, spec and summary sha256
    of the run directory and the state point's runtime; every artifact's
    provenance names the build, the pinned cluster record, the seeds, their
    state point sha256 and the sorted host list."""
    nb, _label, _xs = _tfm_c_necluster()
    br = _tool_record_sha256()
    for e in EXPORTS:
        ej = J(p3 / e / 'export.json')
        seeds = [r['seed'] for r in ej['replicas']]
        hosts = []
        for r in ej['replicas']:
            s = r['seed']
            base = p3 / 'back' / f'run_{s}'
            assert r['host'] == f'necluster worker {WORKER_OF[s]}'
            assert r['libopenmc_sha256'] == nb['libopenmc_sha256']
            assert r['openmc_commit_printed'] == nb['commit_hash_printed']
            assert r['statepoint'] == 'statepoint.150.h5'
            assert r['statepoint_sha256'] == STATEPOINT_SHA256[s]
            for key, name in (('mgxs_run_sha256', 'mgxs_run.json'),
                              ('run_info_sha256', 'run_info.json'),
                              ('spec_sha256', 'mgxs_spec.json'), ('summary_sha256', 'summary.h5')):
                assert r[key] == sha256(base / name), (e, s, key)
            assert r['meta']['runtime'] == statepoint(p3, s)['runtime']
            hosts.append(r['host'])
        for d in sorted((p3 / e).glob('surrogate_*')):
            prov = meta_of(N(d / 'surrogate.npz'))['provenance']
            assert prov['build'] == 'necluster' and prov['build_record_sha256'] == br
            assert prov['seeds'] == seeds and prov['host'] == ','.join(sorted(set(hosts)))
            assert prov['statepoint_sha256'] == [STATEPOINT_SHA256[s] for s in seeds]
            assert (prov['particles'], prov['batches'], prov['inactive']) == \
                (B0['particles'], B0['batches'], B0['inactive'])


# ------------------------------------------------------------------ 3. inputs
def _settings_with(text: str, particles, batches, inactive, seed) -> str:
    for tag, val in (('particles', particles), ('batches', batches), ('inactive', inactive),
                     ('seed', seed)):
        text, n = re.subn(rf'<{tag}>\d+</{tag}>', f'<{tag}>{val}</{tag}>', text)
        assert n == 1, tag
    return text


def test_run_inputs_are_the_decks_and_the_pilots(p3, cpilot):
    """The four inputs of every replica: geometry and materials F3.1's,
    tallies the pilots' (6234c947..., byte-equal to the P3b pilot's),
    settings the P3b pilot's but for B0 and the seed; the sha256 in both
    run records are the files'; gen/ (owl generate) equals back/."""
    pilot = cpilot / 'back' / 'run_seed2001'
    psettings = _need_file(pilot / 'settings.xml').read_text()
    for s in SEEDS:
        base = p3 / 'back' / f'run_{s}'
        mr, ri = J(base / 'mgxs_run.json'), J(base / 'run_info.json')
        got = {n: sha256(base / n) for n in ('geometry.xml', 'materials.xml', 'settings.xml',
                                             'tallies.xml')}
        assert mr['inputs_sha256'] == got and ri['inputs_sha256'] == got
        for n, pre in DECK_PREFIX.items():
            assert got[n].startswith(pre)
            assert (base / n).read_bytes() == (pilot / n).read_bytes()
        assert got['tallies.xml'].startswith(TALLIES_PREFIX)
        assert (base / 'tallies.xml').read_bytes() == (pilot / 'tallies.xml').read_bytes()
        text = (base / 'settings.xml').read_text()
        assert _settings_with(text, 20000, 40, 20, 2001) == psettings
        assert _settings_with(psettings, B0['particles'], B0['batches'], B0['inactive'], s) == text
        for n in ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'mgxs_spec.json'):
            assert (p3 / 'gen' / f'run_{s}' / n).read_bytes() == (base / n).read_bytes(), (s, n)


@needs_h5py
def test_state_points_hold_b0_and_their_seeds(p3):
    """Each state point ran B0 (5e4 particles, 150 batches, 50 inactive)
    with its own seed; k_combined per replica is the CE reference's."""
    kr = ce(p3)['k_combined_per_replica']
    for i, s in enumerate(SEEDS):
        sp = statepoint(p3, s)
        assert (sp['n_particles'], sp['n_batches'], sp['n_inactive'], sp['seed']) == \
            (B0['particles'], B0['batches'], B0['inactive'], s)
        assert np.array_equal(sp['k_combined'], kr[i])


# ------------------------------------------------------------------ 4. records, ledger
def test_run_records_hosts_threads_and_no_site_strings(p3):
    """Addendum 2, "Run records": one host label per replica in both run
    records and every poll, the ledger's worker, neither owl nor tnas; 12
    threads, niceness 10, the cluster preflight rule (load <= 32, no own
    blocking process) clear; run and OpenMC exit 0, no error; peak RSS
    <= 8e9 B (E8); no absolute
    path but /usr in a cluster-side record (run records, log, launch
    metadata, worker records, the cluster build record)."""
    probs = []
    cluster_side = [p3 / 'build_record_necluster' / 'build_record.json']
    cluster_side += sorted((p3 / 'workers').glob('w*'))
    for s in SEEDS:
        base = p3 / 'back' / f'run_{s}'
        mr, ri = J(base / 'mgxs_run.json'), J(base / 'run_info.json')
        probs += host_problems(s, WORKER_OF[s], mr, ri)
        assert mr['OMP_NUM_THREADS'] == ri['OMP_NUM_THREADS'] == THREADS
        assert mr['niceness'] == NICENESS
        pf = mr['preflight']
        assert pf['pass'] is True and pf['build'] == 'necluster' and pf['load_max'] == 32.0
        assert pf['n_polls'] == len(pf['polls']) and pf['load1'] == pf['polls'][-1]['loadavg'][0]
        assert pf['polls'][-1]['loadavg'][0] <= 32.0 and pf['polls'][-1]['own_blocking_total'] == 0
        assert mr['phase'] == 'P3' and mr['error'] is None and ri['returncode'] == 0
        assert mr['run_info_sha256'] == sha256(base / 'run_info.json')
        assert 0 < mr['peak_rss_children_bytes'] <= E8_LIMIT
        assert mr['host_identity']['site_config_sha256'] == SITE_CONFIG_SHA256
        cluster_side += [base / 'mgxs_run.json', base / 'run_info.json', base / 'run_stdout.log']
        cluster_side += sorted((p3 / 'back' / f'meta_{s}').iterdir())
    assert probs == []
    found = {str(p.relative_to(p3)): foreign_paths(_need_file(p).read_text()) for p in cluster_side}
    assert {k: v for k, v in found.items() if v} == {}


@needs_h5py
def test_ledger_agrees_with_the_records(p3):
    """The ledger: five jobs, seeds 2101-2105, attempt 1, worker indices as
    recorded; each job's host, pins, threads, niceness, polls and load,
    end load, peak RSS, the state point runtimes (total, inactive, active),
    the log's elapsed time, the four list sha256, launch start, end and exit
    equal their records; the top-level build record and site config sha256
    are the records'; the timeout is H = 14400 s with a 60 s kill-after."""
    ledger = J(p3 / 'ledger.json')
    assert (ledger['task'], ledger['phase']) == ('TASK-20261015-01', 'P3')
    assert [j['seed'] for j in ledger['jobs']] == list(SEEDS)
    assert ledger['build_record_sha256'] == sha256(p3 / 'build_record_necluster' / 'build_record.json')
    assert ledger['site_config_sha256'] == SITE_CONFIG_SHA256
    probs = []
    first_probe = {}
    for j in ledger['jobs']:
        s = j['seed']
        base = p3 / 'back' / f'run_{s}'
        mr, ri = J(base / 'mgxs_run.json'), J(base / 'run_info.json')
        assert j['attempt'] == 1 and j['worker_index'] == WORKER_OF[s]
        assert j['timeout_used'] == f'--kill-after=60s {int(E7C_H)}'
        meta = _launch_meta(p3, s)
        assert meta['rc'] == meta['exit']
        probs += ledger_problems(j, mr, ri, statepoint(p3, s)['runtime'], _log_elapsed(p3, s),
                                 sha256(p3 / 'back' / f'run_{s}.owl.sha256'), meta)
        w = j['worker_index']
        hp = mr['host_identity']['host_probe_sha256']
        first_probe.setdefault(w, hp)
        assert hp == first_probe[w], s            # a worker's later jobs reuse its first probe
        t0, t1 = parse_utc(j['utc_start']), parse_utc(j['utc_end'])
        for k in ('started', 'finished'):
            t = datetime.fromisoformat(mr[k]).timestamp()
            assert t0 <= t < t1 + 1.0, (s, k)
    assert probs == []


def test_worker_records(p3):
    """B5 and B6 per worker used: the library list byte-equal to owl's
    (sha256 b9033e8f..., 972 lines, the C0 entries), also after the last
    replica; the E1 comparison matches; the pin check passes on the
    necluster pins; the timeout probe killed its grandchild (exit 124); the
    index check found sha256 2789cb61... and 972 files, 970 .h5; the ledger
    names the same list sha256."""
    nb, _label, xs = _tfm_c_necluster()
    wdir = p3 / 'workers'
    owl = _need_file(wdir / 'owl_vii1_list.txt').read_bytes()
    assert hashlib.sha256(owl).hexdigest().startswith(B5_PREFIX)
    lines = owl.decode().splitlines()
    assert len(lines) == B5_LINES
    names = {ln.split('  ', 1)[1] for ln in lines}
    assert set(C0_ENTRIES) <= names
    ledger = J(p3 / 'ledger.json')
    workers = sorted(set(WORKER_OF.values()))
    for w in workers:
        assert _need_file(wdir / f'w{w}_vii1_list.txt').read_bytes() == owl
        cmp_ = J(wdir / f'w{w}_env_compare.json')
        assert cmp_['match'] is True and cmp_['label'] == f'necluster worker {w}'
        assert cmp_['cpu_flags_missing'] == []
        pc = J(wdir / f'w{w}_pin_check.json')
        assert pc['pins_pass'] is True and pc['unequal'] == []
        assert {k: pc['got'][k] for k in nb} == nb and pc['got']['cross_sections_sha256'] == xs
        assert pc['host_identity']['host_match'] is True
        tv = (wdir / f'w{w}_timeout_version.txt').read_text().splitlines()
        assert tv[0].startswith('timeout (GNU coreutils)') and tv[1] == 'timeout_rc=124 grandchild_gone'
        xv = J(wdir / f'w{w}_xs_verify.redacted.json')
        assert xv['sha_match'] and xv['count_match'] and xv['index']['sha256'] == xs
        assert (xv['files_total'], xv['h5_files']) == (B5_LINES, 970)
    assert _need_file(wdir / 'w1_vii1_list_after.txt').read_bytes() == owl
    owl_sha = hashlib.sha256(owl).hexdigest()
    for j in ledger['jobs']:
        if 'B5_list_sha256_worker' in j:
            assert j['B5_list_sha256_worker'] == owl_sha and j['B5_cmp_equal_owl'] is True
            assert j['probe_match_E1'] is True and j['xs_verify_rc'] == 0
    after = ledger['jobs'][-1]['B5_after_last_replica']
    assert after['list_sha256'] == owl_sha and after['index_sha256'] == xs
    assert after['worker_index'] == WORKER_OF[SEEDS[-1]]


# ------------------------------------------------------------------ 5. readings
def _r2(p3, form='scatter'):
    rr, ss = [], []
    sl = slice(K0, K1 + 1)
    for d in reps(p3):
        sa, sas = d['Z__CASMO-8__sigma_a'][sl], d['Z__CASMO-8__sigma_a_std'][sl]
        st, sts = d['Z__CASMO-8__sigma_t'][sl], d['Z__CASMO-8__sigma_t_std'][sl]
        sc, scs = d[f'Z__CASMO-8__{form}'][sl], d[f'Z__CASMO-8__{form}_std'][sl]
        rr.append(sa + sc.sum(axis=1) - st)                 # scatter[to, from]: sum over to
        ss.append(np.sqrt(sas ** 2 + (scs ** 2).sum(axis=1) + sts ** 2))
    return np.array(rr), np.array(ss)


def test_r2_b1_identity_pooled_z(p3):
    """R2 on the D4' record scatter: r = sigma_a + sum_g' scatter[g', g] -
    sigma_t per replica, CASMO-8, over the 61 kept slices; se_r the
    quadrature of the components' standard deviations; pooled Z over the
    five replicas; m = 8 x 61 = 488, z_crit(488) = 4.7484...; max|Z| =
    1.0969 at slice 24, group 0, none above: R2 passes (pinned, 4.3x below
    the bound). The readings agree, and the tool's E5 too."""
    r, se = _r2(p3)
    Z = pooled_z(r, se)
    m = Z.size
    zc = zcrit(m)
    i = np.unravel_index(int(np.argmax(np.abs(Z))), Z.shape)
    got = float(np.max(np.abs(Z)))
    assert m == NG8 * (K1 - K0 + 1) == 488
    assert close(got, PIN['R2_max_abs_Z'], PTOL) and (int(i[0]) + K0, int(i[1])) == PIN['R2_argmax']
    assert int(np.sum(np.abs(Z) > zc)) == 0 and got < zc / 4
    rd = readings(p3)['R2']
    assert rd['m'] == m and close(rd['z_crit'], zc)
    assert close(rd['max_abs_Z'], got) and tuple(rd['argmax_slice_group']) == PIN['R2_argmax']
    assert rd['n_above'] == 0 and rd['pass'] is True
    e5 = J(p3 / 'check_record' / 'check.json')['results']['E5']
    assert e5['m'] == m and close(e5['max_abs_Z'], got) and e5['n_above_z_crit'] == 0


def test_r2_reported_beside(p3):
    """Beside R2, reported: the openmc.mgxs scatter (analog flux) gives
    max|Z| 9.808 with 1 of 488 above, and the replica-spread Z (ddof 1)
    6.601 with 6 above; the readings agree."""
    zc = zcrit(488)
    Zo = pooled_z(*_r2(p3, 'scatter_openmc_mgxs'))
    Zs = spread_z(_r2(p3)[0])
    rd = readings(p3)['R2']
    for Z, key, pin, n in ((Zo, 'reported_openmc_mgxs', 'R2_omgxs', PIN['R2_omgxs_above']),
                           (Zs, 'reported_replica_spread', 'R2_spread', PIN['R2_spread_above'])):
        got = float(np.max(np.abs(Z)))
        assert close(got, PIN[f'{pin}_max_abs_Z'], PTOL)
        assert int(np.sum(np.abs(Z) > zc)) == n
        assert close(rd[key]['max_abs_Z'], got) and rd[key]['n_above'] == n


R3_COEFS = ('D', 'sigma_a', 'nu_sigma_f', 'sigma_t', 'scatter', 'scatter_openmc_mgxs',
            'D_openmc_mgxs')


def test_r3_replica_consistency(p3):
    """R3, reported: per coefficient and element of the kept slices, the
    replica sd (ddof 1) over the mean batch sd (elements with a positive
    mean batch sd), summarized by count, median, 5th and 95th percentiles
    and the fractions in [0.5, 2], below and above; k and the leakage alike
    from the per-replica values. The readings agree; k reads 0.909 and the
    leakage 1.252 (consistent)."""
    rd = readings(p3)['R3']
    rp = reps(p3)
    sl = slice(K0, K1 + 1)
    for st in ('CASMO-8', 'CASMO-2'):
        for c in R3_COEFS:
            x = np.array([r[f'Z__{st}__{c}'][sl] for r in rp])
            s = np.array([r[f'Z__{st}__{c}_std'][sl] for r in rp])
            mb = s.mean(axis=0)
            sel = mb > 0
            ratio = x.std(axis=0, ddof=1)[sel] / mb[sel]
            want = rd[f'{st}/{c}']
            assert want['n'] == ratio.size, (st, c)
            assert close(want['median'], np.median(ratio)), (st, c)
            assert close(want['p05'], np.percentile(ratio, 5)), (st, c)
            assert close(want['p95'], np.percentile(ratio, 95)), (st, c)
            assert want['frac_in_0.5_2'] == float(np.mean((ratio >= 0.5) & (ratio <= 2.0)))
            assert want['frac_below_0.5'] == float(np.mean(ratio < 0.5))
            assert want['frac_above_2'] == float(np.mean(ratio > 2.0))
    c = ce(p3)
    for key, pk in (('k_combined', 'k_combined_per_replica'), ('leakage', 'leakage_per_replica')):
        v = c[pk]
        ratio = float(v[:, 0].std(ddof=1) / v[:, 1].mean())
        assert close(rd[key]['ratio'], ratio)
        assert 0.5 <= ratio <= 2.0
    assert round(rd['k_combined']['ratio'], 3) == 0.909 and round(rd['leakage']['ratio'], 3) == 1.252


def test_r4a_prime_truncation(p3):
    """R4(a)': D5 applied again on the pooled CASMO-2 flux (the pooled std
    sqrt(sum std_r^2) / n of the single-replica exports): fission in slices
    20-49, kept 10-70 (stopped by group 1 at slices 9 and 71), the artifact's
    slab -60 to 62 cm; the dropped flux fraction per CASMO-2 group 9.34e-5
    and 2.59e-4, <= 1e-3 (pinned, 3.9x below; the original 1e-4 would fail
    group 1). The export's truncation record and the readings agree."""
    c = ce(p3)
    singles = [ce(p3, f'export_{s}') for s in SEEDS]
    f2 = sum(x['z_flux__CASMO-2'] for x in singles) / len(singles)
    s2 = np.sqrt(sum(x['z_flux__CASMO-2_std'] ** 2 for x in singles)) / len(singles)
    assert rel(f2, c['z_flux__CASMO-2']) <= 1e-15 and rel(s2, c['z_flux__CASMO-2_std']) <= 1e-15
    f0, f1, k0, k1 = d5_range(c['z_fission_production'], c['z_flux__CASMO-2'],
                              c['z_flux__CASMO-2_std'])
    assert (f0, f1, k0, k1) == FISSION_SLICES + (K0, K1)
    a = art(p3)
    assert np.array_equal(a['z_edges_cm'], np.arange(-60.0, 62.0 + 1.0, 2.0))
    dropped = dropped_fraction(c['z_flux__CASMO-2'], K0, K1)
    assert close(dropped, np.array(PIN['R4a']), PTOL)
    assert float(dropped.max()) <= R4A_BOUND / 3.5
    assert float(dropped[1]) > R4A_ORIGINAL
    tr = meta_of(a)['provenance']['truncation']
    assert (tr['k0'], tr['k1'], tr['n_kept'], tuple(tr['fission_slices'])) == \
        (K0, K1, K1 - K0 + 1, FISSION_SLICES)
    for st in ('CASMO-2', 'CASMO-4', 'CASMO-8'):
        assert close(tr['dropped_flux_fraction'][st], dropped_fraction(c[f'z_flux__{st}'], K0, K1))
    rd = readings(p3)
    assert rd['R4a_prime']['bound'] == R4A_BOUND and rd['R4a_prime']['pass'] is True
    assert len(rd['R4a_prime']['per_group']) == NG2
    assert close(rd['R4a_prime']['per_group'], dropped)
    assert close(rd['truncation_z']['dropped_flux_fraction']['CASMO-2'], dropped)
    assert (rd['truncation_z']['k0'], rd['truncation_z']['k1']) == (K0, K1)


def test_r4a2_face_currents(p3):
    """R4(a2), reported: the CE net outward current at the truncation faces
    (-J at face 10, +J at face 71, summed over groups, per source neutron)
    1.1808e-4 and 9.268e-5 with replica se from the single-replica exports;
    Delta rho_T = 1e5 (J_out,10 + J_out,71) / k = 21.19 pcm, "negligible"
    (<= 50 pcm; pinned, 2.4x below); the batch std of the sums in
    quadrature; the CASMO-2 absorption fraction outside the kept slices
    (rates sigma_a x its flux, replica means). The readings agree."""
    c = ce(p3)
    k = float(c['k_combined'][0])
    jc = c['z_axial_current__CASMO-2']
    js = c['z_axial_current__CASMO-2_std']
    j_out = np.array([-jc[K0].sum(), jc[K1 + 1].sum()])
    j_std = np.array([np.sqrt((js[K0] ** 2).sum()), np.sqrt((js[K1 + 1] ** 2).sum())])
    cur = [ce(p3, f'export_{s}')['z_axial_current__CASMO-2'] for s in SEEDS]
    per = np.array([[-x[K0].sum(), x[K1 + 1].sum()] for x in cur])
    assert close(per.mean(axis=0), j_out, 1e-14)
    j_se = per.std(axis=0, ddof=1) / math.sqrt(len(SEEDS))
    drho = 1e5 * float(j_out.sum()) / k
    drho_se = replica_se(1e5 * per.sum(axis=1) / k)
    drho_batch = 1e5 * math.sqrt(float((j_std ** 2).sum())) / k
    assert close(drho, PIN['R4a2_drho_T'], PTOL)
    reading = 'negligible' if drho <= R4A2_PCM else 'stated'
    assert reading == 'negligible'
    assert drho < R4A2_PCM / 2.3
    rp = reps(p3)
    ab = np.mean([r['Z__CASMO-2__sigma_a'] * r['Z__CASMO-2__sigma_a_flux'] for r in rp], axis=0)
    outside = np.concatenate([ab[:K0], ab[K1 + 1:]])
    ab_g = outside.sum(axis=0) / ab.sum(axis=0)
    ab_t = outside.sum() / ab.sum()
    rd = readings(p3)['R4a2']
    assert tuple(rd['faces']) == (K0, K1 + 1) and rd['reading'] == reading
    assert close(rd['J_out_per_source'], j_out) and close(rd['J_out_replica_se'], j_se)
    assert close(rd['J_out_batch_std'], j_std)
    assert close(rd['delta_rho_T_pcm'], drho) and close(rd['delta_rho_T_replica_se_pcm'], drho_se)
    assert close(rd['delta_rho_T_batch_std_pcm'], drho_batch) and close(rd['k_combined'], k)
    assert rd['absorption_fraction_outside']['structure'] == 'CASMO-2'
    assert close(rd['absorption_fraction_outside']['per_group'], ab_g)
    assert close(rd['absorption_fraction_outside']['total'], ab_t)


def test_r4b_prime_leakage(p3):
    """R4(b)': L the CE global leakage per source neutron, L_ax = -J[0] +
    J[80] through the Z-mesh end faces (z = -80, +80 cm), L_rad = L - L_ax;
    Delta rho_L = 1e5 L_rad / k = 367.59 pcm, "stated" (100 < x <= 500; no
    stop: pinned, 1.36x below 500 and 3.7x above 100); replica se of L, L_ax
    and L_rad from the single-replica exports, of Delta rho_L as 1e5 se(L_rad)
    / k; batch std in quadrature. The readings agree; Delta rho_L from L
    instead of L_rad would read 369.64 pcm."""
    c = ce(p3)
    k = float(c['k_combined'][0])
    lk = c['leakage']
    jz = c['z_axial_current__CASMO-2'].sum(axis=1)
    jzs = c['z_axial_current__CASMO-2_std']
    l_ax = float(-jz[0] + jz[-1])
    l_rad = float(lk[0]) - l_ax
    drho = 1e5 * l_rad / k
    singles = [ce(p3, f'export_{s}') for s in SEEDS]
    lv = np.array([float(x['leakage'][0]) for x in singles])
    cur = [x['z_axial_current__CASMO-2'] for x in singles]
    av = np.array([float(-x[0].sum() + x[-1].sum()) for x in cur])
    se = {'L': replica_se(lv), 'L_ax': replica_se(av), 'L_rad': replica_se(lv - av)}
    b_ax = math.sqrt(float((jzs[0] ** 2).sum() + (jzs[-1] ** 2).sum()))
    batch = {'L': float(lk[1]), 'L_ax': b_ax, 'L_rad': math.hypot(float(lk[1]), b_ax)}
    assert close(drho, PIN['R4b_drho_L'], PTOL)
    reading = band(drho, *R4B_PCM, names=('negligible', 'stated', 'stop'))
    assert reading == 'stated' and R4B_PCM[0] * 3.6 < drho < R4B_PCM[1] / 1.35
    assert se['L'] == float(ce_se(p3)['leakage'])
    rd = readings(p3)['R4b_prime']
    assert close(rd['L'], lk[0]) and close(rd['L_ax'], l_ax) and close(rd['L_rad'], l_rad)
    assert close(rd['delta_rho_L_pcm'], drho) and rd['reading'] == reading
    assert rd['stop_for_owner'] is False and close(rd['k_combined'], k)
    for q in ('L', 'L_ax', 'L_rad'):
        assert close(rd['replica_se'][q], se[q]), q
        assert close(rd['batch_std'][q], batch[q]), q
    assert close(rd['delta_rho_L_replica_se_pcm'], 1e5 * se['L_rad'] / k)
    assert close(rd['delta_rho_L_batch_std_pcm'], 1e5 * batch['L_rad'] / k)
    assert abs(1e5 * float(lk[0]) / k - drho) > 2.0          # L in place of L_rad differs


def test_r5_precursors(p3):
    """R5: global beta (6, 2), chi_delayed and lambda of the record CASMO-2
    artifact are the replica means of G0's; every chi_delayed row sums to 1
    within 1e-12 (all in the fast group); lambda strictly increasing; the
    fueled slices (>= 1e-3 of the unit-total fission production over the
    full Z mesh) are 30-49 (no share within 3 % of 1e-3: the largest
    unfueled 9.61e-4, the smallest fueled 1.44e-2); the fission-weighted
    beta_i (weights the record surrogate's nu_sigma_f x flux: summed over
    the slab globally, per slice regionally) and the largest regional
    deviation 0.278 % (pinned) against the 5 % stop; the per-slice lambda
    deviation; the readings agree. The G0 nu-fission
    weights give the same global beta within 1e-7 relative, while an
    unweighted group mean differs by more than 1 %."""
    a = art(p3)
    rp = reps(p3)
    for key in ('beta', 'chi_delayed', 'lambda'):
        assert np.array_equal(a[key], np.mean([r[f'G0__CASMO-2__{key}'] for r in rp], axis=0))
    assert float(np.max(np.abs(a['chi_delayed'].sum(axis=1) - 1.0))) <= 1e-12
    assert np.all(a['chi_delayed'][:, 1] == 0.0)
    lam = a['lambda']
    assert bool(np.all(np.diff(lam) > 0))
    u = ce(p3)['z_fission_production_unit_total']
    fp = ce(p3)['z_fission_production']
    assert u.shape == (80,) and rel(u, fp / fp.sum()) <= 1e-15
    fu = fueled_slices(u)
    assert fu == FUELED_SLICES
    near = np.abs(u / FUELED - 1.0)
    assert float(np.min(near)) > 0.03
    rate = a['nu_sigma_f'] * a['flux']
    beta_g = fission_weighted(a['beta'], rate.sum(axis=0))
    idx = np.array(fu) - K0
    with np.errstate(invalid='ignore', divide='ignore'):
        beta_r = fission_weighted(a['beta_region'], rate)
    dev = np.abs(beta_r[idx] / beta_g - 1.0)
    lam_dev = np.abs(a['lambda_region'][idx] / lam - 1.0)
    assert close(float(dev.max()), PIN['R5_max_dev'], PTOL)
    assert float(dev.max()) < R5_STOP / 15
    g0w = np.mean([r['G0__CASMO-2__nu_fission_rate'] for r in rp], axis=0)
    assert rel(fission_weighted(a['beta'], g0w), beta_g) <= 1e-7
    assert float(np.min(np.abs(a['beta'].mean(axis=1) / beta_g - 1.0))) > 1e-5
    assert float(np.max(np.abs(a['beta'].mean(axis=1) / beta_g - 1.0))) > 1e-2
    rd = readings(p3)['R5']
    assert tuple(rd['fueled_slices']) == fu and rd['n_fueled'] == len(fu)
    assert close(rd['beta_global_C_G'], a['beta']) and close(rd['chi_delayed'], a['chi_delayed'])
    assert close(rd['lambda'], lam) and rd['lambda_strictly_increasing'] is True
    assert close(rd['beta_global_fission_weighted'], beta_g)
    assert close(rd['beta_total_fission_weighted'], beta_g.sum())
    assert close(rd['beta_region_max_abs_rel_dev_by_family'], dev.max(axis=0))
    assert close(rd['beta_region_max_abs_rel_dev'], dev.max())
    assert close(rd['lambda_region_max_abs_rel_dev_by_family'], lam_dev.max(axis=0))
    assert rd['stop_5pct'] is False and rd['pass'] is True


def test_r6_ce_reference(p3):
    """R6: k_combined = [mean of the five k, sqrt(sum sd^2) / 5]; its replica
    se 1.743e-4 (ddof 1; ddof 0 would give 1.559e-4, the batch sd is
    1.921e-4); the leakage, the entropy (mean over the 100 active batches
    per replica) and their replica se; the per-slice unit-total fission
    production, the CASMO-2 flux and the end-face currents with replica se;
    the readings agree."""
    c, se = ce(p3), ce_se(p3)
    kr = c['k_combined_per_replica']
    k = float(kr[:, 0].mean())
    k_sd = math.sqrt(float((kr[:, 1] ** 2).sum())) / len(SEEDS)
    k_se = replica_se(kr[:, 0])
    assert close(c['k_combined'], [k, k_sd], 1e-15)
    assert close(k, PIN['k'], PTOL) and close(k_se, PIN['k_replica_se'], PTOL)
    assert close(float(se['k_combined']), k_se, 1e-15)
    assert abs(k_se / (float(kr[:, 0].std(ddof=0)) / math.sqrt(5)) - 1) > 0.1
    assert abs(k_se / k_sd - 1) > 0.05
    singles = [ce(p3, f'export_{s}') for s in SEEDS]
    for i, x in enumerate(singles):
        assert np.array_equal(x['k_combined'], kr[i])
        assert np.array_equal(x['leakage'], c['leakage_per_replica'][i])
    ent = c['entropy_per_batch'][:, B0['inactive']:].mean(axis=1)
    assert ent.shape == (5,) and close(c['entropy_active_mean'], ent, 1e-14)
    unit = np.array([x['z_fission_production'] / x['z_fission_production'].sum() for x in singles])
    unit_se = unit.std(axis=0, ddof=1) / math.sqrt(5)
    flux_se = np.array([x['z_flux__CASMO-2'] for x in singles]).std(axis=0, ddof=1) / math.sqrt(5)
    cur = np.array([x['z_axial_current__CASMO-2'] for x in singles])
    cur_se = cur.std(axis=0, ddof=1) / math.sqrt(5)
    assert close(se['z_fission_production_unit_total'], unit_se, 1e-12)
    assert close(se['z_flux__CASMO-2'], flux_se, 1e-12)
    assert close(se['z_axial_current__CASMO-2'], cur_se, 1e-12)
    idx = np.array(FUELED_SLICES)
    u = c['z_fission_production_unit_total']
    rd = readings(p3)['R6']
    assert close(rd['k_combined'], [k, k_sd]) and close(rd['k_combined_replica_se'], k_se)
    assert close(rd['k_combined_replica_sd'], [float(kr[:, 0].std(ddof=1))])
    assert close(rd['k_per_replica'], kr)
    assert close(rd['leakage'], c['leakage']) and close(rd['leakage_replica_se'], replica_se(
        c['leakage_per_replica'][:, 0]))
    assert close(rd['entropy_active_mean_per_replica'], ent)
    assert close(rd['entropy_active_mean'], ent.mean())
    assert close(rd['entropy_replica_se'], replica_se(ent))
    assert close(rd['fission_unit_total_max_rel_replica_se_fueled'], (unit_se[idx] / u[idx]).max())
    assert close(rd['fission_unit_total_max_replica_se_over_max'], unit_se.max() / u.max())
    f2 = c['z_flux__CASMO-2']
    assert close(rd['flux_c2_max_rel_replica_se_fueled'], (flux_se[idx] / f2[idx]).max())
    ends = rd['axial_current_c2_end_faces']
    jc = c['z_axial_current__CASMO-2']
    assert close(ends['bottom_net_+z'], jc[0]) and close(ends['top_net_+z'], jc[-1])
    assert close(ends['bottom_replica_se'], cur_se[0]) and close(ends['top_replica_se'], cur_se[-1])


def _r7(p3):
    a = art(p3)
    rp = reps(p3)
    idx = np.array(FUELED_SLICES) - K0
    out = {}
    for c in R7_COEFS:
        if c == 'scatter[1,0]':
            v, s = a['scatter'][idx, 1, 0][:, None], a['scatter_std'][idx, 1, 0][:, None]
            per = np.array([r['Z__CASMO-2__scatter'][idx + K0, 1, 0][:, None] for r in rp])
        else:
            v, s = a[c][idx], a[c + '_std'][idx]
            per = np.array([r[f'Z__CASMO-2__{c}'][idx + K0] for r in rp])
        assert np.array_equal(per.mean(axis=0), v) or rel(per.mean(axis=0), v) <= 1e-15
        x = s / np.abs(v)
        spread = per.std(axis=0, ddof=1) / math.sqrt(len(SEEDS)) / np.abs(per.mean(axis=0))
        stated = tuple((int(i) + FUELED_SLICES[0], int(g)) for i, g in
                       np.argwhere((x > R7_X[0]) & (x <= R7_X[1])))
        out[c] = {'x': x, 'stated': stated, 'stop': int(np.sum(x > R7_X[1])),
                  'spread_max': float(spread.max())}
    return out


def test_r7_prime_precision(p3):
    """R7' on the fueled slices (30-49), CASMO-2, every group: x = record
    _std / |value| for nu_sigma_f, sigma_a, D (D4') and scatter[1, 0]
    (D4'); x_max 1.98e-3, 3.61e-3, 2.09e-3, 1.83e-3; stated (2e-3 < x <=
    5e-3): sigma_a group 0 at slices 30, 45-49 and D group 0 at slice 49;
    none above 5e-3 (no stop; the largest 1.39x below); 40, 40, 40 and 20
    tests. Reported: the replica-spread rel se and the openmc.mgxs forms
    (D 4.95e-3, scatter[1, 0] 7.21e-3, reported only). The readings agree."""
    got = _r7(p3)
    rd = readings(p3)['R7_prime']
    assert tuple(rd['fueled_slices']) == FUELED_SLICES and rd['structure'] == 'CASMO-2'
    assert tuple(rd['bands']) == R7_X and rd['stop_for_owner'] is False
    worst = 0.0
    for c, g in got.items():
        xm = float(g['x'].max())
        worst = max(worst, xm)
        assert close(xm, PIN['R7_x_max'][c], PTOL), c
        assert g['stated'] == PIN['R7_stated'][c] and g['stop'] == 0, c
        w = rd['coefficients'][c]
        assert w['n_tests'] == g['x'].size == (20 if c == 'scatter[1,0]' else 40)
        assert close(w['x_max'], xm) and w['n_stop'] == 0
        assert w['n_stated'] == len(g['stated'])
        assert tuple((e['slice'], e['group']) for e in w['stated']) == g['stated']
        for e in w['stated']:
            assert close(e['x'], g['x'][e['slice'] - FUELED_SLICES[0], e['group']])
        assert w['reading'] == ('stated' if g['stated'] else 'precise')
        assert close(w['replica_spread_rel_se_max'], g['spread_max'])
    assert worst < R7_X[1] / 1.38
    v = N(p3 / 'export_record' / 'variants.npz')
    idx = np.array(FUELED_SLICES) - K0
    xd = v['z__CASMO-2__D_openmc_mgxs_std'][idx] / np.abs(v['z__CASMO-2__D_openmc_mgxs'][idx])
    xs = (v['z__CASMO-2__scatter_openmc_mgxs_std'][idx, 1, 0]
          / np.abs(v['z__CASMO-2__scatter_openmc_mgxs'][idx, 1, 0]))
    assert close(rd['coefficients']['D']['x_max_openmc_mgxs'], xd.max())
    assert close(rd['coefficients']['scatter[1,0]']['x_max_openmc_mgxs'], xs.max())


def test_r8_reported_against_tfm_b_p3(p3):
    """R8, reported (no band): k_combined against the TFM-B P3 record
    (analysis.json aggregates: mean, se, n = 5): the difference, its
    reactivity 1e5 (1/k_TFMB - 1/k_P3) = -101 pcm and z with the two
    replica se (-1.96); the readings agree."""
    root = p3.parents[2]
    a = J(root / TFMB_P3_REL)['aggregates']['k_combined']
    k = float(ce(p3)['k_combined'][0])
    k_se = float(ce_se(p3)['k_combined'])
    diff = k - a['mean']
    rd = readings(p3)['R8']
    assert close(rd['k_TFMB_P3'], a['mean']) and close(rd['k_TFMB_P3_se'], a['se'])
    assert rd['n_TFMB'] == a['n'] == 5
    assert close(rd['k_P3'], k) and close(rd['k_P3_replica_se'], k_se)
    assert close(rd['diff'], diff)
    assert close(rd['diff_pcm_rho'], 1e5 * (1.0 / a['mean'] - 1.0 / k))
    assert close(rd['z_replica_se'], diff / math.hypot(k_se, a['se']))
    assert round(rd['diff_pcm_rho']) == -101


def _r9(p3, tnas_pilot, spread=False):
    ac = art(p3)
    at = N(tnas_pilot / 'surrogate_z_casmo-2' / 'surrogate.npz')
    cc, ct = ce(p3), N(tnas_pilot / 'ce_reference.npz')
    k0c = meta_of(ac)['provenance']['truncation']['k0']
    k0t = meta_of(at)['provenance']['truncation']['k0']
    assert (k0c, k0t) == (K0, TNAS_K0)
    rp = reps(p3)

    def p3_sd(key, std_key, idx):
        if spread:
            return replica_se([r[key][idx] for r in rp])
        return float(ac[std_key][(idx[0] - K0,) + idx[1:]])

    se = ce_se(p3)
    tests = {
        'k': cross_z(float(cc['k_combined'][0]),
                     float(se['k_combined']) if spread else float(cc['k_combined'][1]),
                     float(ct['k_combined'][0]), float(ct['k_combined'][1])),
        'L': cross_z(float(cc['leakage'][0]),
                     float(se['leakage']) if spread else float(cc['leakage'][1]),
                     float(ct['leakage'][0]), float(ct['leakage'][1]))}
    for c in ('nu_sigma_f', 'sigma_a', 'D'):
        for g in range(NG2):
            for s in R9_SLICES:
                tests[f'{c}[{s},{g}]'] = cross_z(
                    float(ac[c][s - K0, g]), p3_sd(f'Z__CASMO-2__{c}', c + '_std', (s, g)),
                    float(at[c][s - TNAS_K0, g]), float(at[c + '_std'][s - TNAS_K0, g]))
    for s in R9_SLICES:
        tests[f'scatter[{s},1,0]'] = cross_z(
            float(ac['scatter'][s - K0, 1, 0]), p3_sd('Z__CASMO-2__scatter', 'scatter_std', (s, 1, 0)),
            float(at['scatter'][s - TNAS_K0, 1, 0]), float(at['scatter_std'][s - TNAS_K0, 1, 0]))
    return tests


def test_r9_cross_build_reading(p3, tnas_pilot):
    """R9, reported: B8's z of P3's record (record _std, ce_reference sd)
    against the tnas pilot of record, 142 tests (k, L, and over slices 30-49
    by absolute index nu_sigma_f, sigma_a, D per group and scatter[1, 0]),
    each export's own k0 (10 and 20); max|z| 2.912 at sigma_a[33, 0], none
    above z_crit(142) = 4.4923 (pinned, 1.54x below): "consistent across
    builds"; z(k) -1.161, z(L) 0.722. Beside it, the replica-spread se on
    P3's side gives 2.9111 (differs from the record's at 1e-4). The
    readings agree."""
    t = _r9(p3, tnas_pilot)
    zc = zcrit(R9_M)
    assert len(t) == R9_M == 2 + 3 * NG2 * len(R9_SLICES) + len(R9_SLICES)
    v = np.array(list(t.values()))
    arg = max(t, key=lambda k: abs(t[k]))
    got = float(np.max(np.abs(v)))
    assert close(got, PIN['R9_max_abs_z'], PTOL) and arg == PIN['R9_argmax']
    assert close(t['k'], PIN['R9_z_k'], PTOL) and close(t['L'], PIN['R9_z_L'], PTOL)
    assert int(np.sum(np.abs(v) > zc)) == 0 and got < zc / 1.5
    rd = readings(p3)['R9']
    assert rd['m'] == R9_M and close(rd['z_crit'], zc) and round(zc, 4) == R9_ZCRIT_PRINTED
    assert close(rd['max_abs_z'], got) and rd['argmax'] == arg and rd['n_above'] == 0
    assert rd['above'] == [] and rd['tnas_k0'] == TNAS_K0
    assert close(rd['z_k'], t['k']) and close(rd['z_L'], t['L'])
    assert rd['reading'] == 'consistent across builds at the tnas pilot\'s precision'
    for name, z in rd['top5']:
        assert name in t and round(t[name], 4) == z, name
    ts = _r9(p3, tnas_pilot, spread=True)
    vs = np.array(list(ts.values()))
    rs = rd['reported_replica_spread_se']
    assert close(rs['max_abs_z'], float(np.max(np.abs(vs)))) and rs['n_above'] == 0
    assert rs['argmax'] == max(ts, key=lambda k: abs(ts[k]))
    assert close(rs['z_k'], ts['k']) and close(rs['z_L'], ts['L'])
    assert abs(float(np.max(np.abs(vs))) / got - 1.0) > 1e-5


@needs_h5py
def test_e7c_entry_checkpoint_and_time_stops(p3, cpilot):
    """E7c, from the P3b cluster pilot of record's state point runtime (N_p
    2e4, I_p 20, A_p 20): r_in 23000.08 /s, r_act 1480.74 /s, t_0 11.09 s,
    t_rep^c = 3496.48 s, T3'_c = 5 t_rep^c; the entry f t_rep^c + w <= H
    holds (6144.7 s <= 14400 s); the checkpoint: t_tot(2101) = 3452.61 s <=
    9000 s and <= f t_rep^c = 5244.71 s, and 2101 ran alone among the WP2
    jobs; the time stops: every replica's state point t_tot <= f t_rep^c
    (the largest 3681.29 s, 2103), their sum 17651.74 s <= f T3'_c =
    26223.57 s, no timeout exit (124, 137), at most K = 2 jobs at once.
    The readings agree, and so do the tool's per-replica E7c reports (their
    t_rep is the replica's own t_tot)."""
    sp = _statepoint(str(_need_file(cpilot / 'back' / 'run_seed2001' / 'statepoint.40.h5')))
    assert (sp['n_particles'], sp['n_inactive'], sp['n_batches'] - sp['n_inactive']) == E7C_PILOT
    rt = sp['runtime']
    e = t_rep(rt['inactive batches'], rt['active batches'], rt['total'])
    tr = e['t_rep']
    assert close(tr, PIN['E7c_t_rep'], PTOL)
    assert (round(e['r_in'], 1), round(e['r_act'], 1), round(e['t_0'], 2)) == (23000.1, 1480.7, 11.09)
    assert round(5 * tr) == 17482
    assert E7C_F * tr + E7C_W <= E7C_H and tr <= E7C_ENTRY
    stop = E7C_F * tr
    t_tot = {s: statepoint(p3, s)['runtime']['total'] for s in SEEDS}
    assert t_tot[2101] <= E7C_ENTRY and t_tot[2101] <= stop
    assert stop < E7C_ENTRY                                   # the binding checkpoint bound
    assert max(t_tot.values()) <= stop / 1.4
    assert sum(t_tot.values()) <= E7C_F * len(SEEDS) * tr
    assert E7C_F_ORIGINAL * tr < E7C_F * tr
    ledger = J(p3 / 'ledger.json')
    spans = {}
    for j in ledger['jobs']:
        meta = _launch_meta(p3, j['seed'])
        assert meta['exit'] == 0 and meta['exit'] not in TIMEOUT_EXITS
        spans[j['seed']] = (parse_utc(j['utc_start']), parse_utc(j['utc_end']))
    s0, e0 = spans[2101]
    assert all(b <= s0 or a >= e0 for s, (a, b) in spans.items() if s != 2101)
    assert min(a for s, (a, _b) in spans.items() if s != 2101) >= e0
    assert max_concurrent(list(spans.values())) <= K_MAX
    rd = readings(p3)['E7c_time_stops']
    assert close(rd['t_rep_c'], tr) and rd['f'] == E7C_F and rd['entry_holds'] is True
    assert close(rd['per_replica_stop_s'], stop) and close(rd['sum_stop_s'], E7C_F * len(SEEDS) * tr)
    assert {int(k): v for k, v in rd['t_tot_s'].items()} == t_tot
    assert close(rd['sum_t_tot_s'], sum(t_tot.values()))
    assert rd['per_replica_over'] == [] and rd['sum_over'] is False
    cp = rd['checkpoint_2101']
    assert cp['t_tot'] == t_tot[2101] and cp['le_9000'] is True and cp['le_f_t_rep'] is True
    tool = readings(p3)['E7c_tool']
    assert tool['constants'] == {'H_s': E7C_H, 'f': E7C_F, 'w_s': E7C_W}
    assert tool['entry_bound_t_rep_s'] == E7C_ENTRY
    for rep in tool['replicas']:
        s = rep['seed']
        r_t = statepoint(p3, s)['runtime']
        own = t_rep(r_t['inactive batches'], r_t['active batches'], r_t['total'],
                    pilot=(B0['particles'], B0['inactive'], B0['active']))
        assert close(rep['r_in_per_s'], own['r_in']) and close(rep['r_act_per_s'], own['r_act'])
        assert close(rep['t_rep_s'], r_t['total']) and close(rep['t_0_s'], own['t_0'], 1e-6)


def test_stops_block(p3):
    """The readings' stops: none triggers (R1, R2, R4(a)', R4(b)' above 500
    pcm, R5, R7' above 5e-3, time), the gated items pass."""
    rd = readings(p3)
    assert rd['stops'] == {'R1': False, 'R2': False, 'R4a_prime': False,
                           'R4b_prime_above_500': False, 'R5': False,
                           'R7_prime_above_5e-3': False, 'time': False}
    for k in ('R1', 'R2', 'R4a_prime', 'R5'):
        assert rd[k]['pass'] is True, k


# ================================================================== kill map
# Mutants of the P3 implementer's list (P3/implementer/1/mutants.md) and
# this module's own (T1-T18), each a readings record (r_readings.json), a
# ledger or a run record as the mutated derivation would have written it
# (computed with numpy in the test author's scratch), in a scratch root of
# symlinks to the record (MSRNOISE_WP2_P3_RUNS); the tests that then fail
# (test_tree_bound_by_its_sha256_list fails on every such root and is not
# listed; an unchanged root passes every test):
#   M1  R2 on scatter_openmc_mgxs            test_r2_b1_identity_pooled_z, test_stops_block
#   M2  R2 m = kept slices (61)              test_r2_b1_identity_pooled_z
#   M3  R2 Z = mean of z_r                   test_r2_b1_identity_pooled_z
#   M4  R4(a)' at 1e-4                       test_r4a_prime_truncation, test_stops_block
#       R4(a)' on CASMO-8                    test_r4a_prime_truncation
#   M5  Delta rho_L from L                   test_r4b_prime_leakage
#   M6  global beta unweighted               test_r5_precursors, test_stops_block
#   M7  fueled set normalized over kept      equivalent on this record: no fission
#                                            outside slices 20-49, inside kept 10-70,
#                                            so the shares differ by 1.4e-17
#   M8  R7' x from the replica spread        test_r7_prime_precision
#   M9  R9 by artifact index                 test_r9_cross_build_reading
#   M10 R9 P3 side replica-spread se         test_r9_cross_build_reading
#   M11 f = 1.25 / t_rep of the dev pilot    test_e7c_entry_checkpoint_and_time_stops
#   M12 checkpoint on 9000 s only            key omitted: test_e7c_entry_checkpoint_and_time_stops;
#                                            key written but unused: decision-
#                                            equivalent (3452.61 s <= 5244.71 s < 9000 s)
#   M13 R3 ddof 0                            test_r3_replica_consistency
#   M14 host not compared (run_info or a     test_run_records_hosts_threads_and_no_site_strings
#       poll differing, tampered record)     (and test_run_lists_equal_and_verify);
#                                            CI: test_record_checkers_on_stand_in_records
#   M15 ledger t_tot from the wall time      test_ledger_agrees_with_the_records;
#       (or launch start/end)                CI: test_record_checkers_on_stand_in_records
#   M16 R6 se ddof 0 / batch sd              test_r6_ce_reference
#   T1  R2 scatter summed over from          test_r2_b1_identity_pooled_z, test_stops_block
#   T2  R2 se without the scatter std        test_r2_b1_identity_pooled_z
#   T3  R4(a2) faces k0, k1                  test_r4a2_face_currents
#   T4  R4(b)' L_ax sign of the bottom face  test_r4b_prime_leakage
#   T5  R5 fueled share 3e-2                 test_r5_precursors (at 1e-2 equivalent:
#                                            no share in (9.61e-4, 1.44e-2))
#   T6  R7' on CASMO-8                       test_r7_prime_precision
#   T7  R9 m = 140 (k, L left out)           test_r9_cross_build_reading
#   T8  E7c t_rep without t_0                test_e7c_entry_checkpoint_and_time_stops
#   T9  checkpoint t_tot from the log        test_e7c_entry_checkpoint_and_time_stops
#   T10 R3 pooled batch sd                   test_r3_replica_consistency
#   T11 R6 entropy over all 150 batches      test_r6_ce_reference
#   T12 R4(a2) Delta rho_T not over k        test_r4a2_face_currents
#   T13 R8 Delta k for Delta rho             test_r8_reported_against_tfm_b_p3
#   T14 ledger worker index of 2105          test_ledger_agrees_with_the_records
#   T15 R4(a)' as 1 - kept / total           equivalent at RTOL: 2.6e-12 relative
#                                            (cancellation; the record's own form)
#   T16 R5 lambda deviation in percent       test_r5_precursors
#   T17 a replica's settings seed changed    test_run_inputs_are_the_decks_and_the_pilots
#                                            (and test_run_lists_equal_and_verify)
#   T18 R7' on the kept, not fueled, slices  test_r7_prime_precision
