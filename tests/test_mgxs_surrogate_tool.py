"""TASK-20261015-01 P2, P3a, P3b, P4c1 and P6a: the import tool
``tools/mgxs_surrogate.py`` (openmc.mgxs import of a CE OpenMC run into
``msrnoise.surrogate`` artifacts: generate, run, export, check), the TRIGA
pilot record of P2 (history), the P3a re-export of the pilot, the P3b
necluster run path, the P4c1 plane moments and the P6a MSRE c2 deck profile.

P6a (card "#### P6a", criteria A1-A5; the P6 addendum's "The MSRE deck
profile and the 1-D flow map"; the owner's rulings of 2026-11-10: A1 is
judged against the base tool, master a097df4, and A4's P6b budget is L3)
adds ``generate --deck {triga-v0, msre-c2}`` and reads the profile back from
the spec at export and check (section "P6a: the MSRE c2 deck profile" at the
end of this module, its kill map last). References: the card's numbers typed
here, the deck's vacuum surfaces read from geometry.xml, A1 against
a097df4's blob (read from git), A5 and A4 recomputed with numpy from the
replica arrays (synthetic and the pilot record, skipped without it), the
pilot's mesh geometry and I1-I5 from the raw state point (h5py). Retargeted
at P6a (intent kept): the phases (P6a and P6b after P4c3), A7
(test_a7_generate_and_run_are_p2s: the step a097df4 -> P6a is the six names
of A7_P6A_CHANGED, each a defaulted profile argument), and the two opt-in
re-exports of P3's and P4c1's state points (judged against a097df4's export
because e149ea6 changed the provenance strings of those records).

P4c1 (card "P4c addendum (2026-10-21)", "Tally set", "Derived
quantities", and "P4c1", G1-G7; section 7 of this module) adds generate
--plane-moments (default off), plane/plane.npz and E10. References are
this module's own: the card's tally set, rules and tolerances transcribed;
OpenMC 407ddfefc's calc_rn read with git show and written here in
direction cosines (bin 0 = 1, bins 1-3 = -Omega_y, Omega_z, -Omega_x, bin
6 = 1.5 Omega_z^2 - 0.5), checked against its (w, phi) form; a track
model (moments sum l R_b(u)) for the bins and the Eddington factor; the
derived quantities (S1 by an explicit loop over the incoming groups, the
coarse moments summed before any ratio, the ratio of replica-summed
moments, stdev / sqrt(n), the unresolved rule element by element, the
interpolated variant by its nearest neighbours) and I1-I5 transcribed. What
is checked:

- G1 on stubs: the bins, S1, the pooling, the condensation, the
  unresolved rule at its exact edges (Sigma_tr,J = 0, |J| = 0.05 max of
  the group, se / |D_J| = 0.05, n = 1), the interpolation's ends, within
  1e-14; the tally set on a stand-in openmc (filters, cosines, the LZ
  mesh, surface 1, estimators) and build_libraries / generate on it (the
  33 P3 tallies keep their ids, the plane tallies follow, the flag-free
  inputs and spec unchanged); plane_arrays and replica_arrays on fake
  state-point tallies (msrnoise order, [to, from], the refusals); export
  and check end to end on a designed synthetic plane truth (every array
  of plane/plane.npz, E10 in the verdict of a plane export only, E10
  failing alone with exit 1, plane and plane-free replicas refused
  together, one replica);
- G4 on constructed replicas (I1-I3 at 0.5e-10 and 2e-10, I4 at 0.5e-9 and
  2e-9 and against L_global - L_ax, I5 with exact zeros, a negative bin,
  the flipped sign, M00 = 0 inside and outside the kept slices);
- with openmc (owl): generate on the in-tree deck without and with the
  flag (settings.xml byte-identical, the table on the 33 old ids, the
  tallies.xml plane entries) and, with the P3 record, G2's flag-free
  generate for seed 2101 and B0 against p3/gen/run_2101 byte for byte;
- the implementer's pilot (``00runs/wp2_surrogate/2026-10-23/p4c1-implementer``,
  history; skipped without it): G3's records, check again, G4 and
  plane.npz from the raw state point (h5py), G5 against the P3b pilot of
  record (``2026-10-19/p3b-verifier``: source bank sha256, k, the
  replica means), G6 (E7c's rho and entry) and the bin layout on real data
  (J_z / dz against the face currents);
- ``MSRNOISE_WP2_P4C1_FULL=1``: G2's export of P3's five state points
  against ``p3/export_record`` byte for byte (and check against
  ``p3/check_record``), and the pilot exported again.

Retargeted at P4c1 (intent kept): the phases (P4c1 and P4c3 after P3), the
phase-label test (the new labels too), A7 (the running tool against P3b's,
the blob of 18e6be9, in exactly build_libraries, describe_filter and
generate, and in none once their plane plumbing is removed), and RawSP
(also the order and cosine of a filter).

P3b (card "P3 addendum 2 (2026-10-18)", "P3b - the necluster run path",
items 1-5, B1-B4, E7c; the owner's OQ-26 to OQ-33, OQ-26 "Pin the redacted
copy": the cluster build record 0474211e...) changes run, export and check
(section 8):

- named builds: ``--build p7b2|necluster`` on run and export, p7b2 the
  default and P3a's path; the necluster pins are tools/tfm_c.py's
  NECLUSTER_BUILD (read from its syntax tree) and its label; each build
  accepts its own pins and refuses the other's, key by key, its build
  record read in its own layout; unknown names, a missing record and a
  record of the other build are refused (B1);
- the cluster preflight: 1-minute load <= 32.0 (32.0 clears,
  nextafter(32, inf) does not; the 5- and 15-minute loads ignored), the
  running user's own openmc, opensn, mpirun, make and cc1plus processes
  (containment, by uid) block, other users' processes and Runner.Worker
  are recorded only, polled every 15 s up to the wait, every poll kept;
  the P7b2 rule unchanged (B3);
- the no-site-string rule of 2026-10-18: the worker label as host (a label
  holding the host name or its first DNS label refused), the env-probe
  record's sha256 and host_match (False refuses the run), the site config
  sha256; paths relative to the job directory, the OpenMC prefix and the
  cross-section directory by label, the user and home masked;
  run_info.json and OpenMC's log rewritten with their raw bytes kept
  beside the run directory; tools/tfm_b.py's platform swapped for the
  label during its run and restored on every path. A stand-in cluster job
  under tmp_path with fake host, user and home names, a shell script for
  OpenMC and the real tools/tfm_b.py run checks the records against this
  module's own scrub of the raw bytes;
- export and check per build (B4): one build per export, the one --build
  names; a necluster export carries build, build_label and the cluster
  record's sha256 in export.json and every artifact's provenance, a p7b2
  export no new key (B2: its files byte-equal to P3a's tool's on the
  synthetic replicas, where f6d041d is in git); E1 per replica against the
  build its run record names, every replica of the export's build; E7c
  reported for a necluster export (entry f t_rep + w <= H at its exact
  edge, 9000 s) and judged nowhere;
- opt-in: the implementer's cluster pilot
  (``00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2``, history): the
  redacted build record, the run records (B7 items without transport, no
  site path), the export and check (B4), the E7c inputs from the state
  point (B10) and a B8 reading against the tnas pilot of record.

Retargeted at P3b (their intent kept): the phases (P3b added), A7 (the
three functions P3b changed, run, pin_check and _refusal, are named; their
p7b2 behavior is P3a's tool's), E9 (the one sanctioned assignment into
tfm_b, the platform swap, pinned as written), A5 and the opt-in re-export
(the check results equal P3a's but for E1's build fields).

P3a (card "P3 addendum (2026-10-17)", "P3a - tool amendments for the
campaign of record", A1-A7) changes export and check, and only them:

- D4': on the Z and 'xz' layouts the record ``scatter`` and ``D`` are the
  analog rates over the TRACKLENGTH flux, scatter[r, g', g] = R_an[r, g ->
  g'] / phi_TL[r, g] and D = 1 / (3 (sigma_t - P1 / phi_TL)); condensed:
  R_an and phi_TL summed before the division, D the phi_TL-weighted mean
  of the fine D; standard deviations by openmc's tally arithmetic
  (uncorrelated, sums in quadrature); a bin without tracklength flux gives
  0. The openmc.mgxs forms (analog flux in the denominators) stay as
  ``scatter_openmc_mgxs`` and ``D_openmc_mgxs`` in the replica arrays and
  in variants.npz, beside ``D_diffusion_coefficient`` (P2) and
  ``D_diffusion_coefficient_tl`` (the D4' rule with the non-nu P1).
- check: the verdict is E1, E2, E3, E4 (E4(a) on both scatter forms,
  each with its own weighting flux), E6 and E8; E5 (B1 on both forms), E7
  (the P2 formula), E7' (split-aware, ``--budget n,N,I,A``, default B0
  5,50000,50,100, cap 5.5 h) and the addendum's R4(a2), R4(b)', R7' are
  reported; an export made before P3a (no ``scatter_openmc_mgxs``) is
  refused with exit 2; ``--phase`` labels every record (default P3).

The P3a references here: D4', its condensation and its standard
deviations transcribed from the card (``own_d4_*``: the card's formulas,
the coarse D standard deviation written without divisions, explicit group
sums); E7' with exact rational arithmetic (``fractions``); the reading
bands at their exact edges (doubles chosen so that 1e5 x / k is exact);
R4(a2), R4(b)' and R7' recomputed from the replica arrays; on the pilot,
D4' from the raw state-point tallies (h5py, this module's reader, the
standard deviations of openmc's tally division |q| sqrt(rel_a^2 +
rel_b^2)), the openmc.mgxs forms against the P2 record ``export_ce74f36``
bitwise (A2), B1 on both forms (A3), E7' from the state point's runtime
(A4), the verdict (A5), E4(a) on both forms (A6) and generate's inputs
(A7). The tests that pin P2's behavior where P3a changed it are
retargeted (their P2 intent kept): the synthetic truth now holds the raw
D4' rates and both forms, the fake openmc objects the raw nu-scatter and
scatter-1 tallies, E7 no longer fails a check, the default phase label is
P3, and the opt-in re-export compares with the P3a record.

References are the test author's own:

- the card's numbers, transcribed here: D2 (meshes Z, XZ, A, R1 and the
  entropy mesh on mesh A's box), D3/F2.4 (CASMO-8, -4, -2 edges, their
  nesting worked out by hand in msrnoise order), D5 (2 % on CASMO-2), D12
  (alpha 1e-3, two-sided Sidak), E4 (1e-12, 1e-10, 1e-10, 1e-12), E7
  (5 x 5e4 x 150, 4 h), E8 (8e9 B), F2.1/F2.8 (pin prefixes), F3.1 (deck
  sha256 prefixes and the git tree);
- OpenMC's conventions read from its source (python package in the venv
  and ``~/git/openmc`` at 407ddfefc, read only): EnergyFilter bins ascend,
  ``get_xs(order_groups='increasing')`` reverses them, ``row_column='outin'``
  swaps (in, out) to (out, in), MDGXS arrays are (domain, delayed group,
  group), mesh-surface bin = 4 ndim i_mesh + 4 axis + 2 max + inward;
  ``global_tallies`` row 3 is the leakage; tally results [sum, sum_sq];
- a synthetic "truth" (two replicas, every layout and structure, condensed
  here with this module's own condensation, the Z slices split from the
  XZ rows so that E4(b) and (c) hold, a designed flux noise profile that
  puts the D5 and 'xz' stops at known slices and columns), fed to
  ``export`` through a stubbed ``replica_arrays`` and fabricated run
  directories; every exported array is compared with this module's pooled
  values (mean of the coefficients, sqrt(sum std^2) / n, the chi fallback
  per replica, the kept regions in x-fastest order);
- fake openmc.mgxs objects that present raw arrays in OpenMC's order (the
  semantics above), so ``replica_arrays``, ``layout_arrays``,
  ``global_arrays``, ``current_arrays`` and ``ce_mesh_arrays`` run without
  openmc (CI) and their msrnoise-order output is compared with flips done
  here;
- on the pilot record (skipped without it): an independent statepoint
  reader (h5py only; mean = sum/n, std = sqrt((sum_sq/n - mean^2)/(n-1)))
  that re-derives flux, sigma_t, reduced absorption, nu-fission, 1/v, the
  P0 nu-scatter matrix over the analog flux, D = 1/(3 (total/phi_tl -
  P1/phi_an)) and its non-nu variant, chi-prompt and its denominator, beta,
  chi-delayed, lambda, the axial net currents, k, the leakage and the
  entropy, condenses them to CASMO-4/2 and compares with the artifacts and
  the replica arrays; E4 (a)-(d), D5, the 'xz' rule, B1, E7 and E8
  recomputed with this module's code.

What is checked (card E1-E9 and A1-A7; the mutants M1-M32, N1-N6, H1-H7,
S1-S8 of the P2 implementer's lists, P1-P11 and Q1-Q34 of the P3a
implementer's, this module's own and the verifier's survivors V1, V14,
V19, V24 and V33 (P2) and V10 (P3a); see the kill map at the end of the
module):

1. Pure functions: group order and nesting, pooling, 1/v and its delta
   method, the flat filter layout, the axial net current from a crossing
   model, the chi fallback, D5 and the 'xz' truncation at and around their
   limits, B1, the Sidak value (decimal + libm erfc), pooled Z, abs-max metrics,
   E4 (a)-(d) on synthetic data, E7, the pins, the deck rule, settings.
2. ``replica_arrays`` on fake openmc objects (orientation, order, G0
   versus the layouts, the leakage row, the currents, the A/R1 tallies).
3. ``export`` and ``check`` end to end on the synthetic truth (CLI exit
   0/1/2) and their refusals; ``check`` runs with openmc made unimportable.
   Since ce74f36 (REV-21a9fdd-01..03): the export manifest lists every file
   below the export but its own top-level ``manifest.json`` (the artifacts'
   ``surrogate_*/manifest.json`` included), and ``check`` refuses (exit 2) a
   changed, an unlisted (a nested ``manifest.json`` or a file inside a
   ``surrogate_*`` directory included, V33) or a missing file;
   ``ce_reference_replica_se.npz`` against this module's replica
   standard errors (two replicas: |x1 - x2| / 2, the sample sd with ddof 1
   over sqrt(2); ``statistics.stdev`` for three; NaN for one); the tool
   record's ``head_copy`` on throwaway git repositories (the committed
   file, a snapshot under ``00runs/``, an edited copy staged or not, a copy
   HEAD tracks elsewhere, no blob, no HEAD, no repository).
4. ``run`` with stub binaries (E1: executable, libopenmc, printed commit,
   cross sections, build record and its entries, threads, relative path,
   changed inputs, the preflight), ``preflight`` itself, ``generate`` with
   a fake openmc (E2 refusals, the spec written last) and, with openmc, on
   the in-tree TRIGA deck (inputs equal to the pilot's).
5. The pilot record (``00runs/wp2_surrogate/2026-10-16/p2-pilot``; found in
   this checkout, the main worktree of a linked one or
   ``MSRNOISE_WP2_P2_RUNS``): E1-E8 re-derived as above, E3 and E6, on the
   export and check written by ce74f36 (``export_ce74f36/``,
   ``check_ce74f36/``) when present, else on the first ones (``export/``,
   ``check/``), which the fixed ``check`` refuses by design (their nested
   manifests are unlisted); the first ones get only read-only
   record-intact checks then. These P2 records stay history: P3a's check
   refuses them (exit 2, made before P3a); the opt-in re-export compares
   with the P3a record since P3a (item 7).
6. E9: no P2 commit touches ``tools/tfm_*.py`` or the TRIGA deck (read-only
   git, no GIT_* variable). The P2 commits are read from git: the
   ``wp2-p2`` branch's first-parent line from its first commit 21a9fdd (off
   the base 63043ee) to its tip, which is HEAD on the branch and the
   landing merge's second parent on master; every commit on it is judged
   whatever its message says (a commit without the Task trailer no longer
   ends the scope, REV-5b78b99-01), a merge of master into the branch
   against the side it merges in; a later commit (after the landing, or
   off master) is out of scope (REV-e248f33-01). Throwaway repositories
   show the scope: the landing and later commits, missing and wrong
   trailers, a rename, merges of master into the branch (clean, evil, a
   reverted change of master's, a change after the merge), committer-date
   skew (a commit dated before its parent, then a side line merged back;
   written by git fast-import, since a test sets no GIT_* variable;
   REV-e8b2f00-02) and the limit of a fast-forward landing, after which
   master's later commits are on the line (REV-e8b2f00-01). The deck
   files' sha256 are F3.1's, and the tool assigns nothing into
   ``tfm_b``/``tfm_provenance``.

7. P3a on the pilot (``00runs/wp2_surrogate/2026-10-17/p3a-verifier-r1``,
   the record of record: the re-export of the P2 pilot state point by the
   P3a tool from a clean clone at a4505ef, its provenance pinned, head_copy
   equal, the tree clean; skipped without it, REV-a4505ef-01): A1-A7 as
   above. The earlier re-export ``p3a-pilot/tool_bc986be4`` (the tool
   uncommitted when it ran) stays history: where present, its listed files
   but export.json are the record's bytes. ``MSRNOISE_WP2_P2_FULL=1``
   exports the state point again with the running tool and compares every
   listed file but export.json with the P3a record (and the files P3a
   leaves unchanged with ``export_ce74f36``); check of it exits 0.

What needs what: the default tests need numpy and scipy only (the tool
imports without openmc and h5py); the pilot tests need h5py and the
gitignored records; the TRIGA generate test and the opt-in re-export need
openmc. Paths outside the repository and ``tmp_path`` are probed with
``tests/path_probe.py``'s ``readable_file`` / ``readable_dir``: an
unreadable one (the CI runner's user cannot read the owner's ``00runs/``)
is absent, never an error. The default suite pins the record finder, the
P3a record path and the three pilot probes that 71be4f4 converted (the
pilot fixture's run directory and state point, run through its wrapped
function; ``_need_build_record``; the pilot spec of the TRIGA generate
test, read through ``_pilot_spec``) on stand-in records under
``tmp_path`` with paths of mode 000 or without read or search permission
(REV-71be4f4-01; skipped as root).
"""
from __future__ import annotations

import ast
import copy
import fractions
import getpass
import hashlib
import importlib.util
import inspect
import json
import math
import os
import platform
import pwd
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import types
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from msrnoise import surrogate

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'tools' / 'mgxs_surrogate.py'
TRIGA = ROOT / 'reactors' / 'TRIGA-OpenMC_v0'
FULL = os.environ.get('MSRNOISE_WP2_P2_FULL') == '1'
RUNS_ENV = 'MSRNOISE_WP2_P2_RUNS'
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
HAVE_H5PY = importlib.util.find_spec('h5py') is not None

needs_openmc = pytest.mark.skipif(not HAVE_OPENMC, reason='openmc is not importable (CI venv)')
needs_h5py = pytest.mark.skipif(not HAVE_H5PY, reason='h5py is not importable (CI venv)')
full = pytest.mark.skipif(not FULL, reason='MSRNOISE_WP2_P2_FULL=1: export the pilot state '
                          'point again and check the re-export')
pytestmark = pytest.mark.filterwarnings('ignore:Another .* instance already exists with id')


def _load_tool(name='_mgxs_surrogate_under_test'):
    spec = importlib.util.spec_from_file_location(name, TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TM = _load_tool()


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """export and check record the tool's repository (read-only git): no
    inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, obj) -> str:
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True))
    return sha256(path)


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def rel(got, want) -> float:
    """max|got - want| / max|want| (abs-max denominator)."""
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert g.shape == w.shape, (g.shape, w.shape)
    d = float(np.max(np.abs(g - w), initial=0.0))
    s = float(np.max(np.abs(w), initial=0.0))
    return d if s == 0.0 else d / s


def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


# ------------------------------------------------------------------ card values

# F2.4 / D3: edges in eV, ascending (OpenMC order)
CASMO = {'CASMO-8': (0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 2.0e7),
         'CASMO-4': (0.0, 0.625, 5.53e3, 8.21e5, 2.0e7),
         'CASMO-2': (0.0, 0.625, 2.0e7)}
STRUCTS = ('CASMO-8', 'CASMO-4', 'CASMO-2')
# worked out by hand, msrnoise order (group 0 = highest energy):
# CASMO-8 [2e7, 8.21e5, 5.53e3, 4, 0.625, 0.28, 0.14, 0.058, 0]
# CASMO-4 [2e7, 8.21e5, 5.53e3, 0.625, 0] -> fine 0 | 1 | 2-3 | 4-7
# CASMO-2 [2e7, 0.625, 0]                -> fine 0-3 | 4-7
NEST = {'CASMO-8': [[g] for g in range(8)], 'CASMO-4': [[0], [1], [2, 3], [4, 5, 6, 7]],
        'CASMO-2': [[0, 1, 2, 3], [4, 5, 6, 7]]}
NG = {s: len(e) - 1 for s, e in CASMO.items()}
NC = 6
# D2 and F3.2: (dims, lower_left, upper_right)
MESH_D2 = {'Z': ((1, 1, 80), (-90.0, -90.0, -80.0), (90.0, 90.0, 80.0)),
           'XZ': ((45, 1, 40), (-90.0, -90.0, -80.0), (90.0, 90.0, 80.0)),
           'A': ((8, 8, 4), (-90.0, -90.0, -40.0), (90.0, 90.0, 40.0)),
           'R1': ((10, 10, 10), (-26.0, -26.0, -40.0), (26.0, 26.0, 20.0))}
D5_REL, D5_STRUCT = 0.02, 'CASMO-2'
E4_TOL = {'a': 1e-12, 'b': 1e-10, 'c': 1e-10, 'd': 1e-12}
ALPHA = 1e-3
E7_BUDGET = (5, 5e4, 150)
E7_CAP_H = 4.0
E8_LIMIT = 8e9
# F2.1 / F2.8 (prefixes as the card prints them; the commit in full)
CARD_PINS = {'executable_sha256': 'fedd2d93', 'libopenmc_sha256': '5bf20918',
             'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978',
             'cross_sections_sha256': '2789cb61', 'build_record_sha256': '8356a9ce'}
# F3.1: the TRIGA v0 deck
DECK_PREFIX = {'geometry.xml': 'b849d8b8', 'materials.xml': 'ede8507b',
               'settings.xml': '76682ec0'}
DECK_TREE_PREFIX = 'ebc720e3'
PILOT = {'seed': 2001, 'particles': 20000, 'batches': 40, 'inactive': 20}
D13_MODEL = 'diffusion_surrogate'
# the P3 addendum (in force since the owner's acceptance of 2026-10-17):
# E7' budget B0 (n, N, I, A) and cap C (OQ-18); the P3a verdict; the
# reading bands of R4(a2), R4(b)' and R7'; the fueled-slice share; D4''s
# provenance rule; A4's printed pilot values; A7's input sha256 prefixes
E7P_B0 = (5, 50000, 50, 100)
E7P_CAP_S = 5.5 * 3600.0
VERDICT = ('E1', 'E2', 'E3', 'E4', 'E6', 'E8')
R4A2_PCM = 50.0
R4B_PCM = (100.0, 500.0)
R7_X = (2e-3, 5e-3)
FUELED = 1e-3
D4P_RULE = "analog rate over the tracklength flux; card P3 addendum D4'"
A4_PRINTED = {'r_in': 12284.589, 'r_act': 1508.9528, 't_0': 8.8803, 'T': 17629.72,
              'T_h': 4.897, 'E7': 13952.1}
A7_PREFIX = {'settings.xml': '6dd1e6e3', 'tallies.xml': '6234c947'}
# P3b (card "P3 addendum 2", item 1) adds its phase between P3a and P3;
# P4c1 (card P4c1: "PHASES gains 'P4c1' and 'P4c3'") adds its two after P3;
# P6a (card P6 addendum, "The MSRE deck profile": "`PHASES` gains 'P6a' and
# 'P6b'") adds its two after those (retargeted at P6a, intent kept);
# TASK-20261201-01 R4b2a (its addendum's D8: "PHASES += ('R4b2a', 'R4b2b')")
# adds its two last (retargeted at R4b2a, intent kept)
PHASES = ('P2', 'P3a', 'P3b', 'P3', 'P4c1', 'P4c3', 'P6a', 'P6b', 'R4b2a', 'R4b2b')
# P3 addendum 2 (P3b), transcribed from the card: the necluster pins (the
# table "The build, and how its pins move": prefixes as printed, the commit
# in full, the same source as P7b2; tools/tfm_c.py:3016-3018 holds them in
# full), the cluster build record of OQ-26 (owner 2026-10-18: "Pin the
# redacted copy", sha256 0474211e..., whose redaction block names the
# source 89368f84...), the cluster preflight of item 2 (1-minute load <=
# 32.0, polled every 15 s, the running user's openmc, opensn, mpirun, make
# and cc1plus processes), and E7c's constants (H = 4 h, w = 900 s, f = 1.5;
# entry t_rep <= (H - w) / f = 9000 s)
CARD_NECLUSTER_PINS = {'executable_sha256': '290fa04a', 'libopenmc_sha256': '1fa00279',
                       'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978',
                       'cross_sections_sha256': '2789cb61', 'build_record_sha256': '0474211e'}
CLUSTER_RECORD_SOURCE_PREFIX = '89368f84'
CLUSTER_LOAD_MAX = 32.0
CLUSTER_POLL_S = 15.0
CLUSTER_NAMES = ('openmc', 'opensn', 'mpirun', 'make', 'cc1plus')
E7C_H, E7C_W, E7C_F = 14400.0, 900.0, 1.5
E7C_ENTRY = 9000.0
BUILD_NAMES = ('p7b2', 'necluster')


def msr_edges(s):
    return np.asarray(CASMO[s], dtype=float)[::-1]


def own_sum(a, groups, axis):
    """Coarse sums over the fine groups (explicit loop)."""
    a = np.asarray(a, dtype=float)
    return np.stack([sum(np.take(a, g, axis=axis) for g in grp) for grp in groups], axis=axis)


# ================================================================== 1. constants

def test_group_structures_are_the_cards_and_nest():
    for s in STRUCTS:
        assert tuple(TM.GROUP_EDGES_EV[s]) == CASMO[s]
        assert np.array_equal(TM.msrnoise_edges(s), msr_edges(s))
        assert np.all(np.diff(TM.msrnoise_edges(s)) < 0)
        assert TM.coarse_map('CASMO-8', s) == NEST[s]
    assert TM.TALLIED == 'CASMO-8' and tuple(TM.STRUCTURES) == STRUCTS
    assert TM.DELAYED_GROUPS == NC


def test_coarse_map_refuses_a_structure_that_does_not_nest(monkeypatch):
    monkeypatch.setitem(TM.GROUP_EDGES_EV, 'ODD', (0.0, 1.0, 2.0e7))
    with pytest.raises(ValueError, match='not a CASMO-8 edge'):
        TM.coarse_map('CASMO-8', 'ODD')


def test_meshes_are_d2():
    for k, (dims, ll, ur) in MESH_D2.items():
        _, d, l, u, _ = TM.MESHES[k]
        assert (tuple(d), tuple(l), tuple(u)) == (dims, ll, ur), k
    ids = [TM.MESHES[k][0] for k in TM.MESHES] + [TM.ENTROPY_MESH[0]]
    assert len(set(ids)) == len(ids)
    # the entropy mesh: mesh A's box, 8 x 8 x 4
    assert tuple(TM.ENTROPY_MESH[1:]) == MESH_D2['A']
    # the Z box holds the whole deck (vacuum on r = 90 cm and z = +-80 cm, F3.1)
    assert MESH_D2['Z'][1] == (-90.0, -90.0, -80.0) and MESH_D2['Z'][2] == (90.0, 90.0, 80.0)


def test_libraries_are_d2_and_d4():
    libs = {k: (d, set(t), c) for k, d, t, c in TM.LIBRARIES}
    d4 = {'nu-diffusion-coefficient', 'reduced absorption', 'nu-scatter matrix', 'nu-fission',
          'chi-prompt', 'inverse-velocity', 'total', 'beta', 'decay-rate', 'delayed-nu-fission'}
    assert libs['Z'][0] == libs['XZ'][0] == 'mesh'
    assert d4 | {'current', 'diffusion-coefficient'} <= libs['Z'][1]
    assert d4 | {'diffusion-coefficient'} <= libs['XZ'][1]
    assert libs['G0'][0] == 'universe'
    assert {'nu-fission', 'chi-prompt', 'beta', 'chi-delayed', 'decay-rate',
            'delayed-nu-fission'} <= libs['G0'][1]
    assert libs['M'][0] == 'material'
    assert {'nu-transport', 'consistent nu-scatter matrix', 'multiplicity matrix'} <= libs['M'][1]
    # B1 needs the P0 matrix with multiplicity and no transport correction
    assert libs['Z'][2] is None and libs['XZ'][2] is None


def test_gate_constants_are_the_cards():
    assert TM.TRUNC_REL_MAX == D5_REL and TM.TRUNC_STRUCTURE == D5_STRUCT
    assert dict(TM.E4_TOL) == E4_TOL
    assert TM.SIDAK_ALPHA == ALPHA
    assert (TM.P3_BUDGET['replicas'], TM.P3_BUDGET['particles'],
            TM.P3_BUDGET['batches']) == E7_BUDGET
    assert TM.E7_CAP_S == E7_CAP_H * 3600.0 and TM.E8_RSS_MAX == E8_LIMIT
    assert TM.RUN_THREADS == '12'
    assert TM.PREFLIGHT['load_max'] == 2.0


def test_p3a_constants_are_the_addendums():
    """The P3 addendum's numbers (Q19, Q22, P10): E7' budget B0 = 5 x 5e4 x
    (50 + 100) and cap C = 5.5 h = 19800 s; the verdict E1, E2, E3, E4, E6,
    E8 (E5, E7, E7' reported); R4(a2) 50 pcm, R4(b)' 100/500 pcm, R7'
    2e-3/5e-3 on CASMO-2 slices with >= 1e-3 of the fission production;
    the phases (retargeted at P3b: P3 addendum 2 item 1 adds 'P3b' between
    P3a and P3, the default stays P3; retargeted at P4c1: the card's P4c1
    adds 'P4c1' and 'P4c3' after P3, the default still P3; retargeted at
    P6a: the card's P6 addendum adds 'P6a' and 'P6b' after those, the
    default still P3); D4''s
    provenance rule; the variant names and their replica-array fields
    (Q34)."""
    assert tuple(TM.E7P_BUDGET) == E7P_B0 and all(type(x) is int for x in TM.E7P_BUDGET)
    assert TM.E7P_CAP_S == E7P_CAP_S == 19800.0
    assert tuple(TM.VERDICT_KEYS) == VERDICT
    assert TM.R4A2_NEGLIGIBLE_PCM == R4A2_PCM and tuple(TM.R4B_BANDS_PCM) == R4B_PCM
    assert tuple(TM.R7_BANDS) == R7_X and TM.FUELED_MIN == FUELED
    assert TM.R7_STRUCTURE == 'CASMO-2'
    assert tuple(TM.PHASES) == PHASES and TM.PHASE == 'P3'
    assert TM.ESTIMATORS['rule'] == D4P_RULE
    assert dict(TM.VARIANT_FIELDS) == {
        'D_variant': 'D_diffusion_coefficient', 'D_variant_tl': 'D_diffusion_coefficient_tl',
        'scatter_openmc_mgxs': 'scatter_openmc_mgxs', 'D_openmc_mgxs': 'D_openmc_mgxs'}
    assert len(TM.VARIANT_FIELDS) == 4


def test_pins_are_the_cards():
    for k, pre in CARD_PINS.items():
        assert TM.PINS[k].startswith(pre), k
        assert len(TM.PINS[k]) == (40 if k == 'commit_hash_printed' else 64)
    assert set(TM.PINS) == set(CARD_PINS)


def test_known_deck_is_f31_and_the_in_tree_deck():
    want = TM.KNOWN_DECKS['TRIGA-OpenMC_v0']
    for n, pre in DECK_PREFIX.items():
        assert want[n].startswith(pre)
        assert sha256(TRIGA / n) == want[n], n


# ================================================================== 1. pure functions

def test_msrnoise_order_puts_the_highest_energy_first():
    """M1: a raw tally over an ascending EnergyFilter, value = the bin's
    upper edge: after msrnoise_order group 0 holds 2e7 eV."""
    up = np.asarray(CASMO['CASMO-8'][1:])
    raw = np.stack([up, 10 * up])             # (2 domains, 8 bins ascending)
    out = TM.msrnoise_order(raw, axis=1)
    assert np.array_equal(out[:, 0], [2.0e7, 2.0e8]) and np.array_equal(out[0], up[::-1])
    assert np.array_equal(TM.msrnoise_order(up), up[::-1])
    raw3 = np.arange(24.0).reshape(2, 4, 3)
    assert np.array_equal(TM.msrnoise_order(raw3, axis=1), raw3[:, ::-1, :])


def test_coarse_sum_is_the_explicit_sum():
    rng = np.random.default_rng(1)
    a = rng.random((5, 8, 3))
    for s in STRUCTS:
        assert np.allclose(TM.coarse_sum(a, NEST[s], axis=1), own_sum(a, NEST[s], 1),
                           rtol=1e-15, atol=0)


def test_pool_replicas_mean_and_standard_deviation():
    """M5: two replicas with known standard deviations 3 and 4: pooled
    5/2 = 2.5 (not a variance 25/4)."""
    m, s = TM.pool_replicas([np.array([1.0, 10.0]), np.array([3.0, 20.0])],
                            [np.array([3.0, 0.5]), np.array([4.0, 1.2])])
    assert np.array_equal(m, [2.0, 15.0])
    assert np.array_equal(s, [2.5, 0.65])
    m1, s1 = TM.pool_replicas([np.array([2.0])], [np.array([0.125])])
    assert np.array_equal(m1, [2.0]) and np.array_equal(s1, [0.125])
    with pytest.raises(ValueError):
        TM.pool_replicas([np.ones(2)], [np.ones(3)])
    assert TM.replica_sd([np.array([1.0])]) is None
    assert np.allclose(TM.replica_sd([np.array([1.0]), np.array([3.0])]), [math.sqrt(2.0)])


def test_replica_se_is_the_sample_sd_over_sqrt_n():
    """S1, S2, S4 (REV-21a9fdd-03): the replica standard error of the mean
    is the sample standard deviation (ddof 1) over sqrt(n). Two replicas:
    |x1 - x2| / 2 in closed form (not |x1 - x2| / sqrt(2), the sd, nor
    |x1 - x2| / (2 sqrt(2)), ddof 0); three: statistics.stdev (exact
    rational sums) / sqrt(3); one replica: NaN of the value's shape (not 0);
    0-d values give a 0-d result."""
    a, b = np.array([1.0, 10.0, -2.5]), np.array([3.0, 20.0, -2.5])
    se = TM.replica_se([a, b])
    assert se.shape == (3,)
    assert np.allclose(se, np.abs(a - b) / 2.0, rtol=1e-14, atol=0)
    assert se[2] == 0.0
    vals = [np.array([[0.1, 0.7]]), np.array([[0.4, 0.2]]), np.array([[0.9, 0.3]])]
    se3 = TM.replica_se(vals)
    want = [[statistics.stdev([float(v[0, j]) for v in vals]) / math.sqrt(3.0) for j in range(2)]]
    assert se3.shape == (1, 2) and np.allclose(se3, want, rtol=1e-13, atol=0)
    one = TM.replica_se([np.array([[1.0, 2.0], [3.0, 4.0]])])
    assert one.shape == (2, 2) and np.all(np.isnan(one))
    s0 = TM.replica_se([0.99, 1.01])
    assert np.shape(s0) == () and float(s0) == pytest.approx(0.01, rel=1e-12)
    assert np.isnan(TM.replica_se([0.99])) and np.shape(TM.replica_se([0.99])) == ()


def test_velocity_from_inverse_and_its_delta_method():
    """M11, M24: v = 1/(1/v), std(v) = std(1/v)/(1/v)^2."""
    iv, ivs = np.array([0.5, 4.0e-6]), np.array([0.01, 4.0e-8])
    v, vs = TM.velocity_from_inverse(iv, ivs)
    assert np.array_equal(v, [2.0, 250000.0])
    assert np.allclose(vs, [0.04, 2500.0], rtol=1e-15, atol=0)


def test_flat_to_axes_first_filter_slowest():
    flat = np.arange(24.0)
    a = TM.flat_to_axes(flat, (2, 3, 4))
    assert a[1, 2, 3] == 1 * 12 + 2 * 4 + 3 and a[0, 1, 0] == 4
    with pytest.raises(ValueError):
        TM.flat_to_axes(flat, (5, 5))


def _crossings(nz, G, seed=5):
    """A crossing model of a 1 x 1 x nz mesh: U[f], D[f] the upward and
    downward crossings of face f (0 = bottom), per group; returns the
    mesh-surface array surf[k, 4 axis + code, g] (code 0 outgoing min, 1
    incoming min, 2 outgoing max, 3 incoming max), its std and the net +z
    current U - D. x and y surfaces hold large unrelated values."""
    rng = np.random.default_rng(seed)
    U, D = rng.random((nz + 1, G)), rng.random((nz + 1, G))
    U[0] = 0.0                      # vacuum below: nothing comes up through the bottom
    D[nz] = 0.0                     # nor down through the top
    surf = 100.0 + rng.random((nz, 12, G))
    for k in range(nz):
        surf[k, 8] = D[k]           # z-min out: leaves bin k downward through face k
        surf[k, 9] = U[k]           # z-min in: enters bin k upward through face k
        surf[k, 10] = U[k + 1]      # z-max out: leaves upward through face k + 1
        surf[k, 11] = D[k + 1]      # z-max in: enters downward through face k + 1
    std = 0.01 + rng.random((nz, 12, G))
    Ustd, Dstd = np.zeros_like(U), np.zeros_like(D)
    Ustd[1:], Dstd[1:] = std[:, 10], std[:, 11]
    Ustd[0], Dstd[0] = std[0, 9], std[0, 8]
    return surf, std, U - D, np.hypot(Ustd, Dstd)


def test_axial_net_current_from_a_crossing_model():
    """M7 (sign), M8 (z codes swapped, x surfaces): J = U - D on every
    face, J[0] <= 0 and J[nz] >= 0 for a slab in vacuum."""
    surf, std, J, Js = _crossings(6, 3)
    got, got_s, mapping = TM.axial_net_current(surf, std)
    assert np.allclose(got, J, rtol=0, atol=1e-15) and got.shape == (7, 3)
    assert np.allclose(got_s, Js, rtol=1e-15, atol=0)
    assert np.all(got[0] <= 0) and np.all(got[-1] >= 0)
    assert mapping['max_abs_mismatch_over_max'] == 0.0
    bad = surf.copy()
    bad[2, 9, 1] += 0.5             # incoming z-min of bin 2 != outgoing z-max of bin 1
    assert TM.axial_net_current(bad)[2]['max_abs_mismatch_over_max'] > 1e-3
    with pytest.raises(ValueError):
        TM.axial_net_current(surf[:, :8])


def test_chi_fallback_takes_the_global_spectrum():
    """M4: zero denominator -> G0's chi-prompt and its std, mask True; a
    positive denominator keeps the region's own; nothing else changes."""
    chi = np.array([[0.7, 0.3], [0.0, 0.0], [0.6, 0.4]])
    cs = np.array([[0.01, 0.02], [0.0, 0.0], [0.03, 0.04]])
    g0, g0s = np.array([0.75, 0.25]), np.array([0.001, 0.002])
    c, s, m = TM.apply_chi_fallback(chi, cs, np.array([2.0, 0.0, 1e-30]), g0, g0s)
    assert m.tolist() == [False, True, False]
    assert np.array_equal(c, [[0.7, 0.3], [0.75, 0.25], [0.6, 0.4]])
    assert np.array_equal(s, [[0.01, 0.02], [0.001, 0.002], [0.03, 0.04]])
    assert chi[1].sum() == 0.0                       # the input is not modified
    with pytest.raises(ValueError):
        TM.apply_chi_fallback(chi, cs, np.array([1.0, -1.0, 1.0]), g0, g0s)
    with pytest.raises(ValueError):
        TM.apply_chi_fallback(chi, cs, np.array([1.0, 1.0]), g0, g0s)


def own_truncate_z(fis, phi, sd, rel_max=D5_REL):
    """D5, written here: the contiguous slices holding every slice with
    fission, extended outward slice by slice while every group's relative
    standard error <= rel_max (no flux: refused)."""
    hot = [k for k in range(len(fis)) if fis[k] > 0]
    lo, hi = hot[0], hot[-1]

    def ok(k):
        return all(phi[k, g] > 0 and sd[k, g] / phi[k, g] <= rel_max for g in range(phi.shape[1]))
    while lo > 0 and ok(lo - 1):
        lo -= 1
    while hi < len(fis) - 1 and ok(hi + 1):
        hi += 1
    return lo, hi


def test_truncate_z_rule_at_its_limit():
    """M12: the fission slices are kept whatever their error; extension one
    slice at a time while every group's rel. error <= 0.02 (0.02 exactly
    accepted, the next double refused); the first refused slice stops it."""
    R, G = 12, 2
    fis = np.zeros(R)
    fis[5:8] = 1.0
    phi = np.ones((R, G))
    sd = np.full((R, G), 0.01)
    sd[5, 1] = 0.5                                  # a fission slice far above 2 %: kept
    sd[4, 0] = 0.02                                 # exactly the limit: kept
    sd[3, 1] = 0.019                                # kept
    sd[2, 0] = np.nextafter(0.02, 1.0)              # refused: stops below
    sd[1] = 0.001                                   # never reached
    sd[9, 1] = 0.03                                 # refused: stops above (slice 8 kept)
    t = TM.truncate_z(fis, phi, sd)
    assert (t['k0'], t['k1']) == (3, 8) == own_truncate_z(fis, phi, sd)
    assert t['fission_slices'] == [5, 7] and t['n_kept'] == 6
    assert t['stopped_at']['below']['slice'] == 2 and t['stopped_at']['above']['slice'] == 9
    assert t['rel_err_kept_max'] == 0.5
    # no flux in a group refuses the slice
    phi2 = phi.copy()
    phi2[4, 1] = 0.0
    assert TM.truncate_z(fis, phi2, sd)['k0'] == 5
    # the ends: extension to the first and last slice
    t2 = TM.truncate_z(fis, phi, np.full((R, G), 0.01))
    assert (t2['k0'], t2['k1']) == (0, R - 1)
    assert t2['stopped_at'] == {'below': None, 'above': None}
    with pytest.raises(ValueError):
        TM.truncate_z(np.zeros(R), phi, sd)


def test_dropped_fraction():
    phi = np.array([[1.0, 2.0], [3.0, 0.0], [4.0, 2.0]])
    assert np.allclose(TM.dropped_fraction(phi, [1, 2]), [1.0 / 8.0, 0.5], rtol=1e-15)
    assert TM.dropped_fraction(np.zeros((2, 1)), [0]) == [0.0]


def test_xz_regions_x_fastest():
    """M14: r = iz * Nx + ix (OpenMC RegularMesh order, x fastest)."""
    assert int(TM.xz_regions(3, 2, 45)) == 93
    assert int(TM.xz_regions(44, 39, 45)) == 1799
    got = TM.xz_regions(np.arange(45)[None, :], np.arange(40)[:, None], 45).reshape(-1)
    assert np.array_equal(got, np.arange(1800))


def _xz_case():
    """nz = 6 rows x nx = 9 columns, 2 groups; fission in rows 2-3,
    columns 3-5; columns 2 and 6 pass in the kept rows only, 1 and 7 fail."""
    nz, nx, G = 6, 9, 2
    fis = np.zeros((nz, nx))
    fis[2:4, 3:6] = 1.0
    phi = np.ones((nz, nx, G))
    sd = np.full((nz, nx, G), 0.01)
    sd[:, 1] = sd[:, 7] = 0.05
    sd[0, 2] = sd[5, 6] = 0.05          # outside the kept rows: must not count
    f8 = np.ones((nz, nx, 4))
    return nz, nx, fis.reshape(-1), phi.reshape(-1, G), sd.reshape(-1, G), f8.reshape(-1, 4)


def test_truncate_xz_rule():
    """M31: rows from the kept Z slices (2 per row); columns holding fission
    extended while every bin of the column within those rows passes; every
    kept bin with flux in every fine group."""
    nz, nx, fis, phi, sd, f8 = _xz_case()
    t = TM.truncate_xz(2, 9, fis, phi, sd, f8, nx, nz)     # Z slices 2..9 -> rows 1..4
    assert (t['iz0'], t['iz1'], t['ix0'], t['ix1']) == (1, 4, 2, 6)
    want = [iz * nx + ix for iz in range(1, 5) for ix in range(2, 7)]
    assert t['regions'] == want and t['n_kept'] == len(want)
    assert t['fission_columns'] == [3, 5]
    f8b = f8.copy().reshape(nz, nx, 4)
    f8b[3, 6, 2] = 0.0                                     # a kept bin without flux in a fine group
    with pytest.raises(ValueError, match='no flux'):
        TM.truncate_xz(2, 9, fis, phi, sd, f8b.reshape(-1, 4), nx, nz)
    with pytest.raises(ValueError):
        TM.truncate_xz(0, 1, fis, phi, sd, f8, nx, nz)      # no fission in rows 0..0


def test_b1_identity_uses_the_column_sum():
    """M21: r = sigma_a + sum_g' scatter[g', g] - sigma_t (out-scatter of g
    is the column sum of scatter[to, from]); se in quadrature over the
    same column; z = r/se."""
    sa = np.array([[0.01, 0.02, 0.05]])
    s = np.array([[[0.20, 0.00, 0.00],
                   [0.10, 0.40, 0.03],
                   [0.02, 0.05, 0.90]]])                  # downscatter + one upscatter
    col = s[0].sum(axis=0)
    st = sa + col[None, :]
    sas, sts = np.array([[1e-3, 2e-3, 3e-3]]), np.array([[4e-3, 5e-3, 6e-3]])
    ss = np.full((1, 3, 3), 1e-3)
    ss[0, :, 1] = 2e-3
    r, se, z = TM.b1_identity(sa, st, s, sas, sts, ss)
    assert np.allclose(r, 0.0, atol=1e-16)
    want_se = np.sqrt(sas ** 2 + (ss[0] ** 2).sum(axis=0)[None, :] + sts ** 2)
    assert np.allclose(se, want_se, rtol=1e-15)
    st2 = st.copy()
    st2[0, 1] -= 1e-2
    r2, se2, z2 = TM.b1_identity(sa, st2, s, sas, sts, ss)
    assert np.allclose(r2, [[0.0, 1e-2, 0.0]], atol=1e-15)
    assert z2[0, 1] == pytest.approx(1e-2 / want_se[0, 1], rel=1e-12)
    rz, sez, zz = TM.b1_identity(sa, st, s, np.zeros((1, 3)), np.zeros((1, 3)),
                                 np.zeros((1, 3, 3)))
    assert np.all(sez == 0) and np.all(np.isfinite(zz)) and np.all(np.abs(zz) <= 0)


def _own_zcrit(m, alpha=ALPHA):
    """The two-sided Sidak normal critical value, computed here: the
    per-test level 1 - (1 - alpha)^(1/m) in 50-digit decimal arithmetic,
    then Newton on Q(z) = erfc(z/sqrt 2)/2 = level/2 with math.erfc (libm,
    not scipy)."""
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    a1 = float(Decimal(1) - (Decimal(1) - Decimal(repr(alpha))) ** (Decimal(1) / Decimal(m)))
    q = a1 / 2.0
    z = 4.0
    for _ in range(60):
        f = 0.5 * math.erfc(z / math.sqrt(2.0)) - q
        z += f / (math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi))
    return z


@pytest.mark.parametrize('m', [1, 2, 312, 2496])
def test_z_crit_is_two_sided_sidak(m):
    """M22: Phi^-1(1 - (1 - (1 - 1e-3)^(1/m))/2) against this module's
    value (Bonferroni differs by 2e-5 relative at m = 312, one-sided by
    0.2 absolute)."""
    want = _own_zcrit(m)
    assert TM.z_crit(m) == pytest.approx(want, rel=1e-12)
    if m == 312:
        assert want == pytest.approx(4.657114145780179, rel=1e-12)   # the pilot's m
    with pytest.raises(ValueError):
        TM.z_crit(0)


def test_pooled_z():
    assert np.allclose(TM.pooled_z([np.array([1.0, -2.0]), np.array([3.0, 0.0])]),
                       [4.0 / math.sqrt(2.0), -2.0 / math.sqrt(2.0)], rtol=1e-15)


def test_rel_absmax_uses_absolute_denominators():
    """An all-negative reference: the signed max would be negative."""
    assert TM.rel_absmax([-1.0, -2.1], [-1.0, -2.0]) == pytest.approx(0.05, rel=1e-12)
    assert TM.rel_absmax([0.0], [0.0]) == 0.0 and TM.rel_absmax([1.0], [0.0]) == math.inf
    with pytest.raises(ValueError):
        TM.rel_absmax([1.0], [1.0, 2.0])


def _condense_layout(fine: dict, groups) -> dict:
    """This module's condensation of one layout (R, G) to a coarse
    structure: each coefficient's rate with its own weighting flux summed
    over the fine groups, divided by the summed weighting flux; scatter
    rates scatter[to, from] phi[from] summed over both group sets."""
    out = {}
    for q, w in (('nu_sigma_f', 'nu_sigma_f_flux'), ('sigma_t', 'flux'),
                 ('sigma_a', 'sigma_a_flux')):
        out[w] = own_sum(fine[w], groups, 1)
        out[q] = own_sum(fine[q] * fine[w], groups, 1) / out[w]
    out['scatter_flux'] = own_sum(fine['scatter_flux'], groups, 1)
    rate = fine['scatter'] * fine['scatter_flux'][:, None, :]
    out['scatter'] = own_sum(own_sum(rate, groups, 1), groups, 2) / out['scatter_flux'][:, None, :]
    return out


def _e4a_case(seed=3, R=4):
    rng = np.random.default_rng(seed)
    G = 8
    fine = {'flux': 1 + rng.random((R, G)), 'sigma_a_flux': 1 + rng.random((R, G)),
            'nu_sigma_f_flux': 1 + rng.random((R, G)), 'scatter_flux': 1 + 5 * rng.random((R, G)),
            'nu_sigma_f': rng.random((R, G)), 'sigma_t': rng.random((R, G)),
            'sigma_a': rng.random((R, G)), 'scatter': rng.random((R, G, G))}
    return fine


@pytest.mark.parametrize('s', ['CASMO-4', 'CASMO-2'])
def test_e4a_condensation_identity(s):
    """M3: the coarse rates equal the sums of the fine rates (scatter
    weighted by the SOURCE group's flux); a destination-weighted
    condensation and a coefficient weighted by another flux are caught."""
    fine = _e4a_case()
    coarse = _condense_layout(fine, NEST[s])
    out = TM.e4a_condensation(fine, coarse, NEST[s])
    assert set(out) == {'nu_sigma_f', 'sigma_t', 'sigma_a', 'scatter'}
    assert max(out.values()) <= 1e-14
    # a coarse matrix condensed with the destination flux is off by O(0.1)
    rate_dst = fine['scatter'] * fine['scatter_flux'][:, :, None]
    bad = dict(coarse)
    bad['scatter'] = (own_sum(own_sum(rate_dst, NEST[s], 1), NEST[s], 2)
                      / own_sum(fine['scatter_flux'], NEST[s], 1)[:, :, None])
    assert TM.e4a_condensation(fine, bad, NEST[s])['scatter'] > 1e-3
    bad2 = dict(coarse)
    bad2['sigma_t'] = coarse['sigma_t'] * (1 + 1e-9)
    assert TM.e4a_condensation(fine, bad2, NEST[s])['sigma_t'] > 1e-10


def test_e4b_layouts_pairs_and_e4c_global():
    """M19: slices (2j, 2j+1) against row j; M20 handled at check level."""
    rng = np.random.default_rng(4)
    nz, nx, G = 5, 3, 2
    xz = rng.random((nz, nx, G))
    w = 0.2 + 0.6 * rng.random((nz, G))
    rows = xz.sum(axis=1)
    z = np.empty((2 * nz, G))
    z[0::2], z[1::2] = w * rows, (1 - w) * rows
    assert TM.e4b_layouts(z, xz.reshape(nz * nx, G), nx, nz) <= 1e-15
    assert TM.e4b_layouts(np.roll(z, -1, axis=0), xz.reshape(nz * nx, G), nx, nz) > 1e-3
    with pytest.raises(ValueError):
        TM.e4b_layouts(z[:-1], xz.reshape(nz * nx, G), nx, nz)
    zr = rng.random((7, G))
    c = TM.e4c_global(zr, zr.sum(axis=0))
    assert c['max'] <= 1e-15 and c['total'] <= 1e-15 and len(c['per_group']) == G
    c2 = TM.e4c_global(zr, zr.sum(axis=0) * np.array([1.0, 1.0 + 1e-8]))
    assert 5e-9 < c2['max'] < 2e-8


def test_e4d_spectra_per_row():
    """M27: |sum_g chi - 1| per row (region or family), rows with a zero
    denominator skipped."""
    chi = np.array([[0.5, 0.5], [0.25, 0.75 + 3e-12], [0.0, 0.0]])
    assert TM.e4d_spectra(chi, [1.0, 1.0, 0.0]) == pytest.approx(3e-12, rel=1e-3)
    assert TM.e4d_spectra(chi[:2]) == pytest.approx(3e-12, rel=1e-3)
    assert TM.e4d_spectra(chi[:1], [1.0]) == 0.0
    assert TM.e4d_spectra(chi, [0.0, 0.0, 0.0]) == 0.0
    # rows that sum to 1 while the region sums do not
    assert TM.e4d_spectra(np.array([[0.2, 0.8], [0.7, 0.3]])) <= 1e-15


def test_e7_cost_over_all_batches():
    """M23: r_p = particles x batches / (inactive + active batch time);
    T3 = 5 x 5e4 x 150 / r_p, <= 4 h."""
    rec = TM.e7_cost(20000, 40, {'inactive batches': 50.0, 'active batches': 200.0,
                                 'total': 999.0})
    assert rec['r_p_histories_per_s'] == 20000 * 40 / 250.0
    assert rec['T3_s'] == pytest.approx(5 * 5e4 * 150 / 3200.0, rel=1e-15)
    assert rec['pass'] is True and rec['T3_h'] == pytest.approx(3.2552083333, rel=1e-9)
    slow = TM.e7_cost(20000, 40, {'inactive batches': 50.0, 'active batches': 400.0})
    assert slow['pass'] is False and slow['T3_h'] == pytest.approx(5.859375, rel=1e-12)


# ------------------------------------------------------------------ D4' (P3a), written here

def _q(num, den):
    """num / den where den > 0, else 0 (a bin without weighting flux: the
    tool sets non-finite results to 0); den broadcasts against num."""
    num, den = np.broadcast_arrays(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    out = np.zeros(num.shape)
    np.divide(num, den, out=out, where=den > 0)
    return out


def own_d4_scatter(R, Rs, phi, phis):
    """The card's D4' scatter: scatter[r, to, from] = R_an[r, to, from] /
    phi_TL[r, from] (the SOURCE group's tracklength flux), std =
    sqrt(std(R_an)^2 + (scatter std(phi_TL))^2) / phi_TL; 0 without flux."""
    f = np.asarray(phi, dtype=float)[:, None, :]
    fs = np.asarray(phis, dtype=float)[:, None, :]
    s = _q(R, f)
    return s, _q(np.sqrt(np.asarray(Rs, dtype=float) ** 2 + (s * fs) ** 2), f)


def own_d4_diffusion(st, sts, p1, p1s, phi, phis):
    """The card's D4' D = 1 / (3 tr), tr = sigma_t - P1 / phi_TL; std(D) =
    D std(tr) / tr, std(tr)^2 = std(sigma_t)^2 + (std(P1)^2 + (P1
    std(phi_TL) / phi_TL)^2) / phi_TL^2; 0 where phi_TL = 0."""
    st, sts, p1, p1s, phi, phis = (np.asarray(x, dtype=float)
                                   for x in (st, sts, p1, p1s, phi, phis))
    live = phi > 0
    D, Ds = np.zeros(phi.shape), np.zeros(phi.shape)
    f = phi[live]
    tr = st[live] - p1[live] / f
    tr_sd = np.sqrt(sts[live] ** 2 + (p1s[live] ** 2 + (p1[live] * phis[live] / f) ** 2) / f ** 2)
    D[live] = 1.0 / (3.0 * tr)
    Ds[live] = D[live] * tr_sd / tr
    return D, Ds


def own_d4_condense(fine: dict, groups) -> dict:
    """Condensed D4' of one layout (card: "R_an and phi_TL are summed over
    the fine groups before the division. A condensed D is the
    phi_TL-weighted mean of the fine D"): R_an summed over the fine (to,
    from) pairs of each coarse pair by explicit loops and phi_TL over each
    coarse group, standard deviations in quadrature, then own_d4_scatter;
    D_c = sum_g D_g phi_g / sum_g phi_g with the numerator's variance
    sum_g (phi_g std D_g)^2 + (D_g std phi_g)^2 (the card's D_g phi_g
    sqrt((std D_g / D_g)^2 + (std phi_g / phi_g)^2) without its divisions)
    and std(D_c) = sqrt(var(num) + (D_c std(phi_c))^2) / phi_c (the ratio
    rule). fine: nu_scatter_rate, flux, D, D_variant_tl, each with _std."""
    R, Rs = fine['nu_scatter_rate'], fine['nu_scatter_rate_std']
    phi, phis = fine['flux'], fine['flux_std']
    n, Gc = phi.shape[0], len(groups)
    Rc, Rcv = np.zeros((n, Gc, Gc)), np.zeros((n, Gc, Gc))
    for a, ga in enumerate(groups):
        for b, gb in enumerate(groups):
            for t in ga:
                for f_ in gb:
                    Rc[:, a, b] = Rc[:, a, b] + R[:, t, f_]
                    Rcv[:, a, b] = Rcv[:, a, b] + Rs[:, t, f_] ** 2
    phic, phicv = own_sum(phi, groups, 1), own_sum(phis ** 2, groups, 1)
    out = {'nu_scatter_rate': Rc, 'nu_scatter_rate_std': np.sqrt(Rcv)}
    out['scatter'], out['scatter_std'] = own_d4_scatter(Rc, np.sqrt(Rcv), phic, np.sqrt(phicv))
    for name in ('D', 'D_variant_tl'):
        d, ds = fine[name], fine[name + '_std']
        Dc = _q(own_sum(d * phi, groups, 1), phic)
        numv = own_sum((phi * ds) ** 2 + (d * phis) ** 2, groups, 1)
        out[name], out[name + '_std'] = Dc, _q(np.sqrt(numv + (Dc ** 2) * phicv), phic)
    return out


D4_KEYS = ('scatter', 'scatter_std', 'D', 'D_std', 'D_variant_tl', 'D_variant_tl_std')


def own_d4_apply(pre: dict, layouts=('Z', 'XZ')) -> dict:
    """The replica arrays after D4' (what replica_arrays returns), computed
    here from the arrays before it (layout_arrays plus the CASMO-8 raw
    rates of d4_raw_arrays): on Z and XZ and in every structure the
    openmc.mgxs scatter and D (+ _std) renamed *_openmc_mgxs; scatter, D and
    D_variant_tl (the non-nu P1) by D4' from the CASMO-8 raw rates, the
    tracklength flux and sigma_t; the condensed raw rate added for
    CASMO-4/2; every other array unchanged (D_variant, scatter_flux)."""
    out = {k: np.array(v, copy=True) for k, v in pre.items()}
    for key in layouts:                     # P6a: ('Z',) for the msre-c2 profile
        f8 = f'{key}/CASMO-8/'
        fine = {k: pre[f8 + k] for k in ('nu_scatter_rate', 'nu_scatter_rate_std', 'flux',
                                          'flux_std')}
        fine['scatter'], fine['scatter_std'] = own_d4_scatter(
            fine['nu_scatter_rate'], fine['nu_scatter_rate_std'], fine['flux'], fine['flux_std'])
        for name, p1 in (('D', 'p1_nu_scatter_rate'), ('D_variant_tl', 'p1_scatter_rate')):
            fine[name], fine[name + '_std'] = own_d4_diffusion(
                pre[f8 + 'sigma_t'], pre[f8 + 'sigma_t_std'], pre[f8 + p1], pre[f8 + p1 + '_std'],
                fine['flux'], fine['flux_std'])
        for s in STRUCTS:
            p = f'{key}/{s}/'
            for q in ('scatter', 'D'):
                for suf in ('', '_std'):
                    out[p + q + '_openmc_mgxs' + suf] = out.pop(p + q + suf)
            src = fine if s == 'CASMO-8' else own_d4_condense(fine, NEST[s])
            out.update({p + k: np.array(src[k], copy=True) for k in D4_KEYS})
            if s != 'CASMO-8':
                out[p + 'nu_scatter_rate'] = src['nu_scatter_rate']
                out[p + 'nu_scatter_rate_std'] = src['nu_scatter_rate_std']
    return out


def _d4_case(seed=21, R=5, G=8):
    """Fine D4' inputs (msrnoise order) whose every standard-deviation term
    matters at the 1e-3 level: rate std 1-3 %, flux std 2-4 %, sigma_t std
    0.5-1.5 %, P1 std 2-5 %; group-dependent fluxes (a division by the
    wrong group's flux is off by O(1)); P1 / phi about 0.1 sigma_t."""
    rng = np.random.default_rng(seed)
    phi = (1.0 + np.arange(G))[None, :] * (1 + 0.5 * rng.random((R, G)))
    c = {'flux': phi, 'flux_std': (0.02 + 0.02 * rng.random((R, G))) * phi}
    rate = rng.random((R, G, G)) * phi[:, None, :]
    c['nu_scatter_rate'] = rate
    c['nu_scatter_rate_std'] = (0.01 + 0.02 * rng.random((R, G, G))) * rate
    c['sigma_t'] = 0.4 + 0.6 * rng.random((R, G))
    c['sigma_t_std'] = (0.005 + 0.01 * rng.random((R, G))) * c['sigma_t']
    for name, scale in (('p1_nu_scatter_rate', 0.10), ('p1_scatter_rate', 0.09)):
        c[name] = scale * c['sigma_t'] * phi * (1 + 0.5 * rng.random((R, G)))
        c[name + '_std'] = (0.02 + 0.03 * rng.random((R, G))) * c[name]
    return c


def test_d4_scatter_is_the_analog_rate_over_the_tracklength_flux():
    """D4' scatter (P3, Q1): R_an[r, to, from] / phi_TL[r, from] with the
    card's standard deviation, against this module's transcription within
    1e-14; a pure downscatter rate 0 -> 1 lands at [1, 0] divided by group
    0's flux (not group 1's, nor transposed); a source group without
    tracklength flux gives 0 and a zero std, never inf or NaN (Q11); the
    shapes are checked."""
    c = _d4_case()
    s, ss = TM.d4_scatter(c['nu_scatter_rate'], c['nu_scatter_rate_std'], c['flux'],
                          c['flux_std'])
    ws, wss = own_d4_scatter(c['nu_scatter_rate'], c['nu_scatter_rate_std'], c['flux'],
                             c['flux_std'])
    assert rel(s, ws) <= 1e-14 and rel(ss, wss) <= 1e-14
    # without the flux term the std is off by far more than 1e-14 (Q1)
    assert rel(_q(c['nu_scatter_rate_std'], c['flux'][:, None, :]), wss) > 1e-3
    R5, G = c['flux'].shape
    down = np.zeros((R5, G, G))
    down[:, 1, 0] = 0.3
    d, _ = TM.d4_scatter(down, 0.01 * down, c['flux'], c['flux_std'])
    assert np.count_nonzero(d) == R5 and np.array_equal(d[:, 1, 0], 0.3 / c['flux'][:, 0])
    # empty source groups: phi = 0 with no rate, and (inconsistent) a rate
    phi = c['flux'].copy()
    phi[0, 2] = phi[3, 5] = 0.0
    rate = c['nu_scatter_rate'].copy()
    rate[0, :, 2] = 0.0
    e, es = TM.d4_scatter(rate, c['nu_scatter_rate_std'], phi, c['flux_std'])
    assert np.all(np.isfinite(e)) and np.all(np.isfinite(es))
    assert np.all(e[0, :, 2] == 0) and np.all(es[0, :, 2] == 0)
    assert np.all(e[3, :, 5] == 0) and np.all(es[3, :, 5] == 0)
    we, wes = own_d4_scatter(rate, c['nu_scatter_rate_std'], phi, c['flux_std'])
    assert rel(e, we) <= 1e-14 and rel(es, wes) <= 1e-14
    with pytest.raises(ValueError):
        TM.d4_scatter(rate[:, :, :-1], rate[:, :, :-1], phi, phi)
    with pytest.raises(ValueError):
        TM.d4_scatter(rate, rate, phi[:, :-1], phi[:, :-1])


def test_d4_diffusion_subtracts_the_p1_term_over_the_tracklength_flux():
    """D4' D (P6, Q2, Q3): 1 / (3 (sigma_t - P1 / phi_TL)) and its std,
    against this module's transcription within 1e-14; each std term
    matters (dropping std(sigma_t) or the P1-flux term moves it by far
    more), the P1 sign matters; phi_TL = 0 gives 0 with a zero std."""
    c = _d4_case(22)
    args = (c['sigma_t'], c['sigma_t_std'], c['p1_nu_scatter_rate'],
            c['p1_nu_scatter_rate_std'], c['flux'], c['flux_std'])
    D, Ds = TM.d4_diffusion(*args)
    wD, wDs = own_d4_diffusion(*args)
    assert rel(D, wD) <= 1e-14 and rel(Ds, wDs) <= 1e-14
    plus, _ = own_d4_diffusion(c['sigma_t'], c['sigma_t_std'], -c['p1_nu_scatter_rate'],
                               c['p1_nu_scatter_rate_std'], c['flux'], c['flux_std'])
    assert rel(plus, wD) > 1e-2                                     # P6
    for drop in ('sigma_t_std', 'flux_std'):
        cc = dict(c, **{drop: np.zeros_like(c[drop])})
        _, bad = own_d4_diffusion(cc['sigma_t'], cc['sigma_t_std'], cc['p1_nu_scatter_rate'],
                                  cc['p1_nu_scatter_rate_std'], cc['flux'], cc['flux_std'])
        assert rel(bad, wDs) > 1e-3, drop                            # Q2, Q3
    phi = c['flux'].copy()
    phi[1, 3] = 0.0
    p1 = c['p1_nu_scatter_rate'].copy()
    p1[1, 3] = 0.0
    D0, Ds0 = TM.d4_diffusion(c['sigma_t'], c['sigma_t_std'], p1, c['p1_nu_scatter_rate_std'],
                              phi, c['flux_std'])
    assert D0[1, 3] == 0 and Ds0[1, 3] == 0
    assert np.all(np.isfinite(D0)) and np.all(np.isfinite(Ds0))
    with pytest.raises(ValueError):
        TM.d4_diffusion(c['sigma_t'], c['sigma_t_std'], p1[:, :-1], p1, phi, phi)


@pytest.mark.parametrize('s', ['CASMO-4', 'CASMO-2'])
def test_d4_condensation_sums_before_dividing(s):
    """D4' condensation (Q4, Q5, Q6, Q12): the coarse scatter is the summed
    rate over the summed tracklength flux, its std in quadrature; the
    coarse D the phi_TL-weighted mean of the fine D (not 1 / (3 tr_c),
    which differs by percent where tr varies within a coarse group), its
    std by the card's ratio rule; a fine group without tracklength flux
    inside a coarse group (its D and std 0) leaves the coarse values
    finite and equal to the sums over the other fine groups."""
    c = _d4_case(23)
    c['D'], c['D_std'] = own_d4_diffusion(c['sigma_t'], c['sigma_t_std'], c['p1_nu_scatter_rate'],
                                          c['p1_nu_scatter_rate_std'], c['flux'], c['flux_std'])
    c['D_variant_tl'], c['D_variant_tl_std'] = own_d4_diffusion(
        c['sigma_t'], c['sigma_t_std'], c['p1_scatter_rate'], c['p1_scatter_rate_std'], c['flux'],
        c['flux_std'])
    want = own_d4_condense(c, NEST[s])
    Rc, Rcs, sc, scs = TM.d4_condense_scatter(c['nu_scatter_rate'], c['nu_scatter_rate_std'],
                                              c['flux'], c['flux_std'], NEST[s])
    for got, k in ((Rc, 'nu_scatter_rate'), (Rcs, 'nu_scatter_rate_std'), (sc, 'scatter'),
                   (scs, 'scatter_std')):
        assert rel(got, want[k]) <= 1e-14, k
    lin = own_sum(own_sum(c['nu_scatter_rate_std'], NEST[s], 1), NEST[s], 2)
    assert rel(lin, want['nu_scatter_rate_std']) > 1e-2                  # Q4
    Dc, Dcs = TM.d4_condense_diffusion(c['D'], c['D_std'], c['flux'], c['flux_std'], NEST[s])
    assert rel(Dc, want['D']) <= 1e-14 and rel(Dcs, want['D_std']) <= 1e-14
    # 1 / (3 tr_c) from the condensed sigma_t, P1 and flux is another number (P5)
    phic = own_sum(c['flux'], NEST[s], 1)
    trc = (own_sum(c['sigma_t'] * c['flux'], NEST[s], 1) - own_sum(c['p1_nu_scatter_rate'],
                                                                    NEST[s], 1)) / phic
    assert rel(1.0 / (3.0 * trc), want['D']) > 1e-3
    # each term of the numerator's variance and the phi_c term matter (Q5, Q6)
    for name, cc in (('no D term', dict(c, D_std=np.zeros_like(c['D_std']))),
                     ('no flux term', dict(c, flux_std=np.zeros_like(c['flux_std'])))):
        bad = own_d4_condense(cc, NEST[s])
        assert rel(bad['D_std'], want['D_std']) > 1e-3, name
    # an empty fine group inside a coarse group (Q12)
    e = {k: np.array(v, copy=True) for k, v in c.items()}
    e['flux'][2, 7] = 0.0
    e['nu_scatter_rate'][2, :, 7] = 0.0
    e['D'][2, 7] = e['D_std'][2, 7] = 0.0
    De, Des = TM.d4_condense_diffusion(e['D'], e['D_std'], e['flux'], e['flux_std'], NEST[s])
    we = own_d4_condense(e, NEST[s])
    assert np.all(np.isfinite(De)) and np.all(np.isfinite(Des))
    assert rel(De, we['D']) <= 1e-14 and rel(Des, we['D_std']) <= 1e-14
    keep = [g for g in NEST[s][-1] if g != 7]
    assert De[2, -1] == pytest.approx(
        sum(e['D'][2, g] * e['flux'][2, g] for g in keep) / sum(e['flux'][2, g] for g in keep),
        rel=1e-14)
    _, _, se, ses = TM.d4_condense_scatter(e['nu_scatter_rate'], e['nu_scatter_rate_std'],
                                           e['flux'], e['flux_std'], NEST[s])
    assert rel(se, we['scatter']) <= 1e-14 and rel(ses, we['scatter_std']) <= 1e-14


# ------------------------------------------------------------------ E7' and the readings (P3a)

def own_e7_prime(Np, B, Ip, runtime, budget):
    """E7' in exact rational arithmetic (card "E7' split-aware cost"):
    r_in = N_p I_p / t_in, r_act = N_p (B - I_p) / t_act, t_0 = t_tot -
    t_in - t_act, T' = n (t_0 + N (I / r_in + A / r_act)) on the doubles
    given; returns (r_in, r_act, t_0, T', T'(n = 1)) as Fractions."""
    F = fractions.Fraction
    t_in, t_act, t_tot = (F(runtime[k]) for k in ('inactive batches', 'active batches', 'total'))
    r_in, r_act = F(Np * Ip) / t_in, F(Np * (B - Ip)) / t_act
    t0 = t_tot - t_in - t_act
    n, N, I, A = budget
    one = t0 + N * (F(I) / r_in + F(A) / r_act)
    return r_in, r_act, t0, n * one, one


RT_SPLIT = {'inactive batches': 50.0, 'active batches': 400.0, 'total': 460.25}


@pytest.mark.parametrize('budget', [E7P_B0, (4, 40000, 50, 100), (1, 50000, 0, 80)])
def test_e7_prime_is_split_aware(budget):
    """E7' (P7, P8, P9, Q17, Q18): a run of 2e4 particles, 20 inactive and
    30 active batches (I_p != A_p) whose active batches cost 5.3x the
    inactive ones: r_in, r_act, t_0 and T' equal the rational values within
    1e-12; the all-batch rate, T' without t_0, A_p = batches, I_p and A_p
    swapped and the run's N_p in place of the budget's N each give another
    T'; the stops 1.25 T' and 1.25 T'(n = 1); reported only."""
    Np, B, Ip = 20000, 50, 20
    rec = TM.e7_prime_cost(Np, B, Ip, RT_SPLIT, budget)
    r_in, r_act, t0, T, one = own_e7_prime(Np, B, Ip, RT_SPLIT, budget)
    n, N, I, A = budget
    assert rec['budget'] == {'replicas': n, 'particles': N, 'inactive': I, 'active': A}
    assert rec['run'] == {'particles': Np, 'inactive': Ip, 'active': B - Ip, 't_in_s': 50.0,
                          't_act_s': 400.0, 't_tot_s': 460.25}
    for got, want in ((rec['r_in_per_s'], r_in), (rec['r_act_per_s'], r_act), (rec['t_0_s'], t0),
                      (rec['T_s'], T), (rec['T_one_replica_s'], one)):
        assert got == pytest.approx(float(want), rel=1e-12, abs=0)
    assert rec['T_h'] == pytest.approx(float(T) / 3600.0, rel=1e-12)
    assert rec['stop_total_1.25T_s'] == pytest.approx(1.25 * float(T), rel=1e-12)
    assert rec['stop_per_replica_1.25T1_s'] == pytest.approx(1.25 * float(one), rel=1e-12)
    assert rec['within_cap'] is bool(T <= fractions.Fraction(E7P_CAP_S))
    assert rec['cap_s'] == E7P_CAP_S and rec['reported'] is True
    F = fractions.Fraction
    allb = F(Np * B) / (F(50.0) + F(400.0))
    wrong = {'all-batch rate': n * (t0 + N * (F(I) / allb + F(A) / allb)),
             'no t_0': n * N * (F(I) / r_in + F(A) / r_act),
             'A_p = batches': n * (t0 + N * (F(I) / r_in + F(A) / (F(Np * B) / F(400.0)))),
             'I_p, A_p swapped': n * (t0 + N * (F(I) / (F(Np * (B - Ip)) / F(50.0))
                                                + F(A) / (F(Np * Ip) / F(400.0)))),
             'N_p for N': n * (t0 + Np * (F(I) / r_in + F(A) / r_act))}
    for name, w in wrong.items():
        assert abs(float(w) - rec['T_s']) > 1e-6 * rec['T_s'], name


def test_e7_prime_checkpoint_and_cap_edges():
    """E7' checkpoint (Q21, Q22): after the first replica, stop when n x
    t_tot > C = 19800 s: 5 x 3960 s = C exactly does not stop, the next
    double does; the reading is n x t_tot, not T'. within_cap is T' <= C.
    A run without inactive batches gives no projection for a budget with
    inactive batches (r_in None), but one for I = 0."""
    at = TM.e7_prime_cost(20000, 40, 20, {'inactive batches': 30.0, 'active batches': 3000.0,
                                          'total': 3960.0})
    assert at['checkpoint']['n_times_t_tot_s'] == 19800.0 and at['checkpoint']['cap_s'] == 19800.0
    assert at['checkpoint']['stop_for_owner'] is False
    over = TM.e7_prime_cost(20000, 40, 20, {'inactive batches': 30.0, 'active batches': 3000.0,
                                            'total': np.nextafter(3960.0, 4000.0)})
    assert over['checkpoint']['stop_for_owner'] is True
    assert at['within_cap'] is bool(at['T_s'] <= 19800.0) and at['T_s'] > 19800.0
    assert at['within_cap'] is False
    small = TM.e7_prime_cost(20000, 40, 20, RT_SPLIT | {'active batches': 100.0, 'total': 160.0})
    assert small['within_cap'] is True and small['checkpoint']['stop_for_owner'] is False
    none = TM.e7_prime_cost(20000, 20, 0, {'inactive batches': 0.0, 'active batches': 100.0,
                                           'total': 105.0})
    assert none['r_in_per_s'] is None and none['T_s'] is None and none['within_cap'] is None
    assert 'no projection' in none['reason']
    act = TM.e7_prime_cost(20000, 20, 0, {'inactive batches': 0.0, 'active batches': 100.0,
                                          'total': 105.0}, (2, 10000, 0, 30))
    assert act['T_s'] == pytest.approx(2 * (5.0 + 10000 * 30 / (20000 * 20 / 100.0)), rel=1e-14)


def test_e7_prime_within_cap_at_the_cap_exactly():
    """within_cap is T' <= C, also at T' = C exactly (REV-a4505ef-02; the
    verifier's V10, T' < C, survived without this case). (a) The review's
    case: no inactive batches, t_act = t_tot = 100 s, N_p = 2e4, 20
    batches (r_act = 4000/s, t_0 = 0), budget (1, 4000, 0, 19800): T' =
    4000 x 19800 / 4000 = 19800 s = C, the double 19800.0. (b) Every
    intermediate a dyadic double: N_p = 1024, 25 inactive and 25 active
    batches, t_in = 50 s, t_act = 100 s, t_tot = 150.5 s (r_in = 512/s,
    r_act = 256/s, t_0 = 0.5 s), budget (2, 256, 99, 9850): T'(n = 1) =
    0.5 + 49.5 + 9850 = 9900 s, T' = 19800 s = C, equal to the rational
    value; against an explicit cap one double below T' it is False (the
    total, not one replica, and not 1.25 T'), at T' and one double above
    True; the checkpoint n x t_tot = 301 s does not stop."""
    F = fractions.Fraction
    a = TM.e7_prime_cost(20000, 20, 0, {'inactive batches': 0.0, 'active batches': 100.0,
                                        'total': 100.0}, (1, 4000, 0, 19800))
    assert a['r_in_per_s'] is None and a['r_act_per_s'] == 4000.0 and a['t_0_s'] == 0.0
    assert F(a['T_s']) == F(4000 * 19800, 4000) == F(E7P_CAP_S) and a['T_s'] == 19800.0
    assert a['cap_s'] == 19800.0 and a['within_cap'] is True
    rt = {'inactive batches': 50.0, 'active batches': 100.0, 'total': 150.5}
    budget = (2, 256, 99, 9850)
    b = TM.e7_prime_cost(1024, 50, 25, rt, budget)
    r_in, r_act, t0, T, one = own_e7_prime(1024, 50, 25, rt, budget)
    assert (r_in, r_act, t0, one, T) == (512, 256, F(1, 2), 9900, 19800)
    for got, want in ((b['r_in_per_s'], r_in), (b['r_act_per_s'], r_act), (b['t_0_s'], t0),
                      (b['T_one_replica_s'], one), (b['T_s'], T)):
        assert F(got) == want                          # exact: every step is a dyadic double
    assert b['within_cap'] is True and b['checkpoint']['n_times_t_tot_s'] == 301.0
    assert b['checkpoint']['stop_for_owner'] is False
    below = np.nextafter(19800.0, 0.0)
    for cap, want in ((below, False), (19800.0, True), (np.nextafter(19800.0, 4e4), True)):
        c = TM.e7_prime_cost(1024, 50, 25, rt, budget, cap_s=float(cap))
        assert c['T_s'] == 19800.0 and c['cap_s'] == float(cap)
        assert c['within_cap'] is want, cap


@pytest.mark.parametrize('text,want', [
    ('5,50000,50,100', (5, 50000, 50, 100)), (' 5, 50000 ,50,100 ', (5, 50000, 50, 100)),
    ('1,1,0,1', (1, 1, 0, 1)), ('10,25000,50,100', (10, 25000, 50, 100))])
def test_parse_budget_accepts_four_integers(text, want):
    got = TM.parse_budget(text)
    assert got == want and all(type(x) is int for x in got)


@pytest.mark.parametrize('text', ['5,50000,50', '5,50000,50,100,1', '5,50000,50,0', '0,50000,50,100',
                                  '5,0,50,100', '5,50000,-1,100', '5,50000,50,1.5', '5,5e4,50,100',
                                  '', '5,,50,100', '5;50000;50;100', '+5,50000,50,100'])
def test_parse_budget_refusals(text):
    """--budget refusals (Q20): not four fields, n, N or A not positive, a
    negative, a float, an exponent, an empty field, another separator, a
    sign: ValueError."""
    with pytest.raises(ValueError, match='--budget'):
        TM.parse_budget(text)


def test_reading_bands_at_their_edges():
    """_band (Q28): <= lo the first reading, lo < x <= hi the second, above
    hi or not finite (NaN, +-inf, None) the third; the edges themselves
    belong to the lower band."""
    for lo, hi in ((100.0, 500.0), (2e-3, 5e-3)):
        assert TM._band(lo, lo, hi) == 'negligible' and TM._band(-1.0, lo, hi) == 'negligible'
        assert TM._band(np.nextafter(lo, math.inf), lo, hi) == 'stated'
        assert TM._band(hi, lo, hi) == 'stated'
        assert TM._band(np.nextafter(hi, math.inf), lo, hi) == 'stop'
        for x in (math.nan, math.inf, -math.inf, None):
            assert TM._band(x, lo, hi) == 'stop'
    assert TM._band(2e-3, *R7_X, names=('precise', 'stated', 'stop')) == 'precise'


K_EXACT = 0.9765625              # 125/128: 1e5 x / K is exact for x = m 2^-11


def _leak_rep(L, J0, Jtop, k=K_EXACT, nz=6, G=8, Ls=1e-4, seed=0):
    """A replica as reported_leakage and reported_truncation_faces read it:
    CE/leakage, CE/k_combined, the Z CASMO-8 axial current (nz + 1 faces)
    with J0 on face 0 and Jtop on face nz, other faces random, and the
    CASMO-2 sigma_a and its flux."""
    rng = np.random.default_rng(seed)
    J = 1e-3 * (rng.random((nz + 1, G)) - 0.5)
    J[0], J[nz] = J0, Jtop
    return {'CE/leakage': np.array([L, Ls]), 'CE/k_combined': np.array([k, 1e-3]),
            'Z/CASMO-8/axial_current': J,
            'Z/CASMO-8/axial_current_std': 1e-5 * (1 + rng.random((nz + 1, G))),
            'Z/CASMO-2/sigma_a': 0.01 + rng.random((nz, 2)),
            'Z/CASMO-2/sigma_a_flux': 1.0 + rng.random((nz, 2))}


def test_reported_leakage_decomposition():
    """R4(b)' (Q23, Q25): L_ax = -sum_g J[0] + sum_g J[Nz] (the end faces'
    net OUTWARD currents), L_rad = L - L_ax, Delta rho_L = 1e5 L_rad /
    k_combined (k != 1 here); replica means, pooled batch std and replica
    se (two replicas: |x1 - x2| / 2) against this module's arithmetic."""
    G = 8
    reps = [_leak_rep(3.6e-3, -np.full(G, 1e-6), np.full(G, 2e-6), k=0.99, seed=1),
            _leak_rep(3.4e-3, -np.full(G, 1.5e-6), np.full(G, 1e-6), k=0.98, seed=2)]
    got = TM.reported_leakage(reps)
    L = np.array([3.6e-3, 3.4e-3])
    ax = np.array([G * 1e-6 + G * 2e-6, G * 1.5e-6 + G * 1e-6])
    rad = L - ax
    kc = (0.99 + 0.98) / 2
    assert got['L'] == pytest.approx(L.mean(), rel=1e-15)
    assert got['L_ax'] == pytest.approx(ax.mean(), rel=1e-12)
    assert got['L_rad'] == pytest.approx(rad.mean(), rel=1e-12)
    assert got['delta_rho_L_pcm'] == pytest.approx(1e5 * rad.mean() / kc, rel=1e-12)
    assert got['k_combined'] == pytest.approx(kc, rel=1e-15)
    assert got['replica_se']['L_rad'] == pytest.approx(abs(rad[0] - rad[1]) / 2, rel=1e-10)
    assert got['replica_se']['L_ax'] == pytest.approx(abs(ax[0] - ax[1]) / 2, rel=1e-10)
    s_ax = [math.sqrt(sum(float(x) ** 2 for x in r['Z/CASMO-8/axial_current_std'][0])
                      + sum(float(x) ** 2 for x in r['Z/CASMO-8/axial_current_std'][-1]))
            for r in reps]
    s_rad = [math.hypot(1e-4, s) for s in s_ax]
    assert got['batch_std']['L_ax'] == pytest.approx(math.sqrt(sum(s * s for s in s_ax)) / 2,
                                                     rel=1e-12)
    assert got['batch_std']['L_rad'] == pytest.approx(math.sqrt(sum(s * s for s in s_rad)) / 2,
                                                      rel=1e-12)
    assert got['delta_rho_L_batch_std_pcm'] == pytest.approx(
        1e5 * math.sqrt(sum(s * s for s in s_rad)) / 2 / kc, rel=1e-12)
    assert got['reading'] == 'stated' and got['stop_for_owner'] is False and got['reported']
    one = TM.reported_leakage(reps[:1])
    assert one['replica_se']['L'] != one['replica_se']['L']          # NaN for one replica


@pytest.mark.parametrize('m,reading,stop', [(1, 'negligible', False), (5, 'stated', False)])
def test_reported_leakage_band_edges(m, reading, stop):
    """R4(b)' bands at their edges (Q28): L = m 2^-10 per source neutron
    with no axial loss and k = 125/128 gives Delta rho_L = 100 m/1 pcm
    exactly, 100 pcm for m = 1 (negligible) and 500 pcm for m = 5 (stated,
    no stop); the next double above reads one band higher (above 500:
    stop)."""
    G = 8
    L = m * 2.0 ** -10
    got = TM.reported_leakage([_leak_rep(L, np.zeros(G), np.zeros(G))])
    assert got['L_ax'] == 0.0 and got['delta_rho_L_pcm'] == 100.0 * m
    assert got['reading'] == reading and got['stop_for_owner'] is stop
    up = TM.reported_leakage([_leak_rep(np.nextafter(L, 1.0), np.zeros(G), np.zeros(G))])
    assert up['delta_rho_L_pcm'] > 100.0 * m
    assert up['reading'] == ('stated' if m == 1 else 'stop')
    assert up['stop_for_owner'] is (m == 5)


def test_reported_truncation_faces():
    """R4(a2) (Q24, Q28): the outward currents -sum_g J[k0] and +sum_g
    J[k1 + 1] (not k1, not k0 - 1), Delta rho_T = 1e5 (their sum) /
    k_combined, read <= 50 pcm negligible (2^-11 per source neutron at k =
    125/128 is 50 pcm exactly), above stated; the CASMO-2 absorption rate
    fraction outside the kept slices per group and in total."""
    G, nz, k0, k1 = 8, 6, 1, 3
    rep = _leak_rep(3e-3, np.zeros(G), np.zeros(G), nz=nz, seed=4)
    J = rep['Z/CASMO-8/axial_current']
    J[:] = 0.0
    J[k0, 0], J[k1 + 1, 0] = -2.0 ** -12, 2.0 ** -12
    J[k0 - 1], J[k1], J[k1 + 2] = 0.3, -0.2, 0.7            # the neighbours: never read
    got = TM.reported_truncation_faces([rep], k0, k1)
    assert got['faces'] == [k0, k1 + 1]
    assert got['J_out_per_source'] == [2.0 ** -12, 2.0 ** -12]
    assert got['delta_rho_T_pcm'] == 50.0 and got['reading'] == 'negligible'
    J[k1 + 1, 0] = 2.0 ** -12 + 2.0 ** -40
    above = TM.reported_truncation_faces([rep], k0, k1)
    assert above['delta_rho_T_pcm'] > 50.0 and above['reading'] == 'stated'
    rate = rep['Z/CASMO-2/sigma_a'] * rep['Z/CASMO-2/sigma_a_flux']
    kept = list(range(k0, k1 + 1))
    want = [1 - sum(rate[i, g] for i in kept) / sum(rate[i, g] for i in range(nz)) for g in range(2)]
    af = got['absorption_fraction_outside']
    assert af['structure'] == 'CASMO-2'
    assert np.allclose(af['per_group'], want, rtol=1e-13, atol=0)
    assert af['total'] == pytest.approx(1 - rate[kept].sum() / rate.sum(), rel=1e-13)
    # two replicas: means, pooled batch std and the replica se of the sum
    r2 = copy.deepcopy(rep)
    r2['Z/CASMO-8/axial_current'][k0, 0] = -3.0 * 2.0 ** -12
    r2['CE/k_combined'][0] = 1.0
    two = TM.reported_truncation_faces([rep, r2], k0, k1)
    bots = np.array([2.0 ** -12, 3.0 * 2.0 ** -12])
    tops = np.array([2.0 ** -12 + 2.0 ** -40] * 2)
    assert two['J_out_per_source'][0] == pytest.approx(bots.mean(), rel=1e-15)
    kc = (K_EXACT + 1.0) / 2
    assert two['delta_rho_T_pcm'] == pytest.approx(1e5 * (bots + tops).mean() / kc, rel=1e-14)
    assert two['delta_rho_T_replica_se_pcm'] == pytest.approx(
        1e5 * abs(bots[0] - bots[1]) / 2 / kc, rel=1e-10)
    sb = [math.sqrt(sum(float(x) ** 2 for x in r['Z/CASMO-8/axial_current_std'][k0]))
          for r in (rep, r2)]
    assert two['J_out_batch_std'][0] == pytest.approx(math.sqrt(sb[0] ** 2 + sb[1] ** 2) / 2,
                                                      rel=1e-12)


def _r7_case(k0=3, n_reg=5, nz=10):
    """Record (CASMO-2, n_reg kept slices from k0) with x = std/|value| at
    the R7' edges per coefficient (value 1, std = x): nu_sigma_f 2e-3
    (precise), sigma_a 5e-3 (stated), D the double above 5e-3 (stop),
    scatter[1, 0] the double above 2e-3 (stated); the fission shares of the
    full mesh with slices 4-7 fueled (7 at 1e-3 exactly, 3 just below)."""
    G = 2
    xs = {'nu_sigma_f': 2e-3, 'sigma_a': 5e-3, 'D': float(np.nextafter(5e-3, 1.0)),
          'scatter': float(np.nextafter(2e-3, 1.0))}
    rec = {}
    for q, x in xs.items():
        shape = (n_reg, G, G) if q == 'scatter' else (n_reg, G)
        rec[q], rec[q + '_std'] = np.ones(shape), np.full(shape, x)
    fu = np.zeros(nz)
    fu[[4, 5, 6]] = 0.3
    fu[7] = 1e-3
    fu[3] = float(np.nextafter(1e-3, 0.0))
    var = {'D': np.ones((n_reg, G)), 'D_std': np.full((n_reg, G), 0.04),
           'scatter': np.ones((n_reg, G, G)), 'scatter_std': np.full((n_reg, G, G), 0.05)}
    return rec, var, fu


def _r7_reps(n_reg=5, k0=3, nz=10, n=2):
    rng = np.random.default_rng(7)
    reps = []
    for _ in range(n):
        r = {}
        for q in ('nu_sigma_f', 'sigma_a', 'D'):
            r[f'Z/CASMO-2/{q}'] = 1.0 + 0.01 * rng.random((nz, 2))
        r['Z/CASMO-2/scatter'] = 1.0 + 0.01 * rng.random((nz, 2, 2))
        reps.append(r)
    return reps


def test_reported_precision_r7_prime():
    """R7' (Q26, Q27, Q28): the fueled slices (>= 1e-3 of the fission
    production over the full mesh: 4-7, 7 at the edge, 3 just below) are
    record regions slice - k0 (k0 = 3 here); x = std / |value| per
    coefficient, read at the edges: 2e-3 precise, 5e-3 stated, the next
    double above 5e-3 stop (counted, stop_for_owner), above 2e-3 stated and
    listed per slice and group; the replica-spread relative se over two
    replicas is |x1 - x2| / 2 / |mean| of the per-replica coefficients of
    the same slices (ddof 1, sqrt(n)); x of the openmc.mgxs D and
    scatter[1, 0] beside it."""
    k0 = 3
    rec, var, fu = _r7_case(k0)
    reps = _r7_reps()
    got = TM.reported_precision(rec, var, reps, fu, k0)
    assert got['fueled_slices'] == [4, 5, 6, 7] and got['structure'] == 'CASMO-2'
    assert got['bands'] == list(R7_X) and got['reported'] is True
    c = got['coefficients']
    assert set(c) == {'nu_sigma_f', 'sigma_a', 'D', 'scatter[1,0]'}
    assert (c['nu_sigma_f']['reading'], c['sigma_a']['reading'], c['D']['reading'],
            c['scatter[1,0]']['reading']) == ('precise', 'stated', 'stop', 'stated')
    assert c['nu_sigma_f']['n_tests'] == 8 and c['scatter[1,0]']['n_tests'] == 4
    assert c['nu_sigma_f']['n_stated'] == 0 and c['sigma_a']['n_stated'] == 8
    assert c['D']['n_stop'] == 8 and c['sigma_a']['n_stop'] == 0
    assert c['scatter[1,0]']['n_stated'] == 4 and got['stop_for_owner'] is True
    assert sorted((e['slice'], e['group']) for e in c['sigma_a']['stated']) == [
        (s, g) for s in (4, 5, 6, 7) for g in (0, 1)]
    assert {e['group'] for e in c['scatter[1,0]']['stated']} == {'1 <- 0'}
    assert c['D']['x_max_openmc_mgxs'] == 0.04 and c['scatter[1,0]']['x_max_openmc_mgxs'] == 0.05
    idx = np.array([4, 5, 6, 7])
    for name, q in (('nu_sigma_f', 'nu_sigma_f'), ('sigma_a', 'sigma_a'), ('D', 'D'),
                    ('scatter[1,0]', 'scatter')):
        a = [r[f'Z/CASMO-2/{q}'][idx] for r in reps]
        if q == 'scatter':
            a = [x[:, 1, 0] for x in a]
        want = np.max(np.abs(a[0] - a[1]) / 2 / np.abs((a[0] + a[1]) / 2))
        assert c[name]['replica_spread_rel_se_max'] == pytest.approx(want, rel=1e-10), name
    one = TM.reported_precision(rec, var, reps[:1], fu, k0)
    assert all(math.isnan(v['replica_spread_rel_se_max']) for v in one['coefficients'].values())
    # a precise record: no stop
    ok = {k: (np.full_like(v, 1e-3) if k.endswith('_std') else v) for k, v in rec.items()}
    assert TM.reported_precision(ok, var, reps, fu, k0)['stop_for_owner'] is False
    # a fueled slice outside the kept range is refused
    with pytest.raises(ValueError, match='not all kept'):
        TM.reported_precision(rec, var, reps, fu, 0)


def test_b1_replica_spread():
    """B1 with the replica-spread se (reported beside R2): Z = mean_r(r) /
    (sd_r(ddof 1) / sqrt(n)), two replicas: (r1 + r2) / |r1 - r2|; z_crit of
    the m tests; one replica gives None."""
    r1 = np.array([[1e-3, -2e-3], [0.5e-3, 4e-3]])
    r2 = np.array([[3e-3, -1e-3], [-0.5e-3, 4e-3]])
    got = TM.b1_replica_spread([r1, r2])
    assert got['n_replicas'] == 2 and got['m'] == 4
    assert math.isinf(got['max_abs_Z'])                   # r1 = r2 = 4e-3: se 0, mean != 0
    got2 = TM.b1_replica_spread([r1[:, :1], r2[:, :1]])
    Z2 = (r1[:, :1] + r2[:, :1]) / np.abs(r1[:, :1] - r2[:, :1])
    assert got2['max_abs_Z'] == pytest.approx(float(np.max(np.abs(Z2))), rel=1e-12)
    assert got2['z_crit'] == pytest.approx(_own_zcrit(2), rel=1e-12)
    assert got2['n_above_z_crit'] == int(np.sum(np.abs(Z2) > _own_zcrit(2)))
    one = TM.b1_replica_spread([r1])
    assert one['n_replicas'] == 1 and one['max_abs_Z'] is None and one['n_above_z_crit'] is None


def _good_pins(**over):
    got = {k: TM.PINS[k] for k in TM.BUILD_KEYS}
    got.update({k: v for k, v in over.items() if k in got})
    xs = over.get('xs', TM.PINS['cross_sections_sha256'])
    brs = over.get('br_sha', TM.PINS['build_record_sha256'])
    br = {'sha256': {'prefix_bin': over.get('br_bin', TM.PINS['executable_sha256']),
                     'prefix_lib': over.get('br_lib', TM.PINS['libopenmc_sha256'])},
          'branch_head': over.get('br_head', TM.PINS['commit_hash_printed'])}
    return got, xs, brs, br


@pytest.mark.parametrize('what,key', [
    (None, None),
    ({'executable_sha256': 'e' * 64}, 'executable_sha256'),
    ({'libopenmc_sha256': '1' * 64}, 'libopenmc_sha256'),
    ({'commit_hash_printed': '0' * 40}, 'commit_hash_printed'),
    ({'xs': 'f' * 64}, 'cross_sections_sha256'),
    ({'br_sha': 'a' * 64}, 'build_record_sha256'),
    ({'br_bin': 'b' * 64}, 'build_record.executable_sha256'),
    ({'br_lib': 'c' * 64}, 'build_record.libopenmc_sha256'),
    ({'br_head': 'd' * 40}, 'build_record.commit_hash_printed')])
def test_pin_check_compares_every_pin(what, key):
    """M16: each pin on its own fails the check and is named."""
    got, xs, brs, br = _good_pins(**(what or {}))
    rec = TM.pin_check(got, xs, brs, br)
    if key is None:
        assert rec['pass'] is True and rec['unequal'] == []
    else:
        assert rec['pass'] is False and rec['unequal'] == [key]
    assert rec['expected'] == dict(TM.PINS)
    assert TM.pin_check(got, xs, brs, None)['pass'] is False


def _settings(*extra, run_mode='eigenvalue'):
    body = ''.join(extra)
    return ET.fromstring(f'<settings><run_mode>{run_mode}</run_mode>{body}</settings>')


@pytest.mark.parametrize('tag', ['seed', 'entropy_mesh', 'mesh', 'secondary_birth_inheritance'])
def test_deck_rule_refuses_what_the_tool_sets(tag):
    """M18 (seed) and the tool's other additions: refused, not overridden."""
    with pytest.raises(ValueError, match=f'<{tag}>'):
        TM.deck_settings_check(_settings(f'<{tag}>1</{tag}>'))


def test_deck_rule_overrides_the_budget_and_records_it():
    """The tools/tfm_b.py rule the tool cites refuses <seed> (and
    <ifp_n_generation>) and overrides particles/batches/inactive; the TRIGA
    deck sets particles, batches and inactive (F3.1), so a literal reading of
    card E2 ("a deck that sets particles, batches or seed is refused") would
    refuse the deck of record. The deck values are returned for the record."""
    got = TM.deck_settings_check(ET.parse(TRIGA / 'settings.xml').getroot())
    assert got == {'particles': '10000', 'batches': '150', 'inactive': '50'}
    assert TM.deck_settings_check(_settings()) == {'particles': None, 'batches': None,
                                                   'inactive': None}
    with pytest.raises(ValueError, match='eigenvalue'):
        TM.deck_settings_check(_settings(run_mode='fixed source'))
    with pytest.raises(ValueError):
        TM.deck_settings_check(ET.fromstring('<tallies/>'))


def test_write_settings_sets_the_budget_and_keeps_the_deck(tmp_path):
    """M32: particles, batches, inactive and seed are the budget's (the
    deck's 10000/150/50 replaced); the entropy mesh is mesh A's box 8 x 8
    x 4; secondary_birth_inheritance false; no tallies.out; every other
    deck element kept unchanged."""
    dst = tmp_path / 'settings.xml'
    over = TM.write_settings(TRIGA / 'settings.xml', dst,
                             {'particles': 20000, 'batches': 40, 'inactive': 20, 'seed': 2001})
    assert over == {'particles': '10000', 'batches': '150', 'inactive': '50'}
    root = ET.parse(dst).getroot()
    deck = ET.parse(TRIGA / 'settings.xml').getroot()
    assert [root.findtext(t) for t in ('particles', 'batches', 'inactive', 'seed')] == \
        ['20000', '40', '20', '2001']
    assert [len(root.findall(t)) for t in ('particles', 'batches', 'inactive', 'seed')] == \
        [1, 1, 1, 1]
    mesh = root.find('mesh')
    mid = int(mesh.get('id'))
    assert root.findtext('entropy_mesh').strip() == str(mid)
    assert [int(x) for x in mesh.findtext('dimension').split()] == [8, 8, 4]
    assert [float(x) for x in mesh.findtext('lower_left').split()] == [-90.0, -90.0, -40.0]
    assert [float(x) for x in mesh.findtext('upper_right').split()] == [90.0, 90.0, 40.0]
    assert root.findtext('secondary_birth_inheritance').strip() == 'false'
    assert root.find('output').findtext('tallies').strip() == 'false'

    def canon(e):
        return ET.tostring(e).decode().replace(' ', '').replace('\n', '')
    for child in deck:
        if child.tag in ('particles', 'batches', 'inactive'):
            continue
        same_tag = root.findall(child.tag)
        assert len(same_tag) == 1 and canon(same_tag[0]) == canon(child), child.tag
    assert {c.tag for c in root} == {c.tag for c in deck} | {
        'seed', 'mesh', 'entropy_mesh', 'secondary_birth_inheritance', 'output'}
    with pytest.raises(FileNotFoundError):
        TM.write_settings(tmp_path / 'missing.xml', tmp_path / 'x.xml', {})


# ================================================================== 2. fake openmc objects

class _Filter:
    """Stand-in for an openmc filter: the tool reads type(f).__name__,
    num_bins, mesh (id, dimension), bins."""

    def __init__(self, num_bins, mesh=None, bins=()):
        self.num_bins, self.mesh, self.bins = num_bins, mesh, bins


def _filter_type(name):
    return type(name, (_Filter,), {})


MeshFilter = _filter_type('MeshFilter')
MeshSurfaceFilter = _filter_type('MeshSurfaceFilter')
EnergyFilter = _filter_type('EnergyFilter')
DelayedGroupFilter = _filter_type('DelayedGroupFilter')
UniverseFilter = _filter_type('UniverseFilter')


class _Mesh:
    def __init__(self, mid, dims):
        self.id, self.dimension = mid, dims


class FakeTally:
    def __init__(self, tid, name, scores, filters, mean=None, std=None, reshaped=None,
                 estimator='tracklength'):
        self.id, self.name, self.scores, self.filters = tid, name, list(scores), list(filters)
        self.estimator, self.nuclides = estimator, ['total']
        self.mean, self.std_dev, self._reshaped = mean, std, reshaped

    def get_reshaped_data(self, value='mean'):
        return np.array(self._reshaped[value], copy=True)


class FakeMGXS:
    """openmc.mgxs semantics on raw arrays in OpenMC order: groups ascend in
    energy, a matrix is [domain, in, out]; get_xs(order_groups='increasing')
    reverses the group axes, row_column='outin' swaps (in, out); arrays come
    with trailing nuclide (and moment) axes of length 1."""

    def __init__(self, kind, raw, flux=None, rxn=None, tallies=None, tally_keys=()):
        self.kind, self.raw, self.flux = kind, raw, flux
        self.rxn_rate_tally, self.tallies, self.tally_keys = rxn, tallies or {}, list(tally_keys)

    def get_xs(self, order_groups='increasing', value='mean', squeeze=True, row_column='inout',
               **kw):
        assert squeeze is False
        a = np.array(self.raw[value], dtype=float, copy=True)
        if self.kind == 'matrix':
            if row_column == 'outin':
                a = np.swapaxes(a, 1, 2)
            if order_groups == 'increasing':
                a = a[:, ::-1, ::-1]
            return a[..., None, None]
        if self.kind == 'decay':
            return a[..., None]
        if order_groups == 'increasing':
            a = a[..., ::-1]
        return a[..., None]

    def get_flux(self, order_groups='increasing', value='mean', squeeze=True, **kw):
        assert squeeze is False
        a = np.array(self.flux[value], dtype=float, copy=True)
        return a[..., ::-1] if order_groups == 'increasing' else a


class FakeEnergyGroups:
    def __init__(self, edges):
        self.group_edges = np.asarray(edges, dtype=float)


def _structure_of(edges):
    for s, e in CASMO.items():
        if np.array_equal(np.asarray(e), np.asarray(edges)):
            return s
    raise AssertionError(f'unknown edges {edges}')


class FakeLibrary:
    def __init__(self, by_structure):
        self.by_structure = by_structure        # structure -> {mgxs type: FakeMGXS}
        self.structure = 'CASMO-8'
        self.domains = [object()]
        self.loaded = None

    def load_from_statepoint(self, sp):
        self.loaded = sp

    def get_condensed_library(self, groups):
        assert self.loaded is not None, 'condensed before the state point was loaded'
        lib = FakeLibrary(self.by_structure)
        lib.structure, lib.loaded = _structure_of(groups.group_edges), self.loaded
        return lib

    def get_mgxs(self, dom, t):
        assert dom is self.domains[0]
        return self.by_structure[self.structure][t]


def _pair(rng, shape, lo=0.5, hi=1.5):
    m = lo + (hi - lo) * rng.random(shape)
    return {'mean': m, 'std_dev': 0.01 * m * (1 + rng.random(shape))}


LAYOUT_1D = ('nu-diffusion-coefficient', 'diffusion-coefficient', 'reduced absorption', 'total',
             'nu-fission', 'inverse-velocity', 'chi-prompt')


def _fake_layout(rng, R, G):
    """Raw arrays (OpenMC order) of one mesh library and structure."""
    raw = {t: _pair(rng, (R, G)) for t in LAYOUT_1D}
    flux = {t: _pair(rng, (R, G), 2.0, 3.0) for t in ('total', 'reduced absorption',
                                                    'nu-fission', 'nu-scatter matrix')}
    mat = _pair(rng, (R, G, G))
    beta = _pair(rng, (R, NC, G), 1e-4, 3e-4)
    decay = _pair(rng, (R, NC), 0.01, 3.0)
    rxn = _pair(rng, (R, G))
    den = {'mean': rng.random(R), 'std_dev': rng.random(R)}
    den['mean'][::3] = 0.0
    mesh_f = MeshFilter(R, _Mesh(11, (1, 1, R)))
    objs = {t: FakeMGXS('1d', raw[t], flux.get(t)) for t in LAYOUT_1D}
    objs['nu-fission'].rxn_rate_tally = FakeTally(
        1, '', ['nu-fission'], [mesh_f, EnergyFilter(G)],
        reshaped={v: rxn[v][:, :, None, None] for v in rxn})
    objs['chi-prompt'].tallies = {'nu-fission-in': FakeTally(
        2, '', ['prompt-nu-fission'], [mesh_f, EnergyFilter(1)],
        reshaped={v: den[v][:, None, None, None] for v in den})}
    objs['nu-scatter matrix'] = FakeMGXS('matrix', mat, flux['nu-scatter matrix'])
    objs['beta'] = FakeMGXS('mdgxs', beta)
    objs['decay-rate'] = FakeMGXS('decay', decay)
    # the raw tallies D4' reads (P3a), in OpenMC order: the 'nu-scatter'
    # tally of 'nu-scatter matrix' [domain, energy (from, ascending),
    # energyout (to, ascending), Legendre P0, nuclide, score] and the
    # 'scatter-1' tallies of the two diffusion coefficients [domain,
    # energyout (ascending), Legendre P0..P1, nuclide, score]; P0 and P1 of
    # different sizes, so that reading the wrong Legendre bin shows
    rate = _pair(rng, (R, G, G))
    p1 = {t: {v: np.stack([5.0 * a, 0.1 * a], axis=2) for v, a in _pair(rng, (R, G)).items()}
          for t in ('nu-diffusion-coefficient', 'diffusion-coefficient')}
    objs['nu-scatter matrix'].tallies = {'nu-scatter': FakeTally(
        7, '', ['nu-scatter'], [mesh_f, EnergyFilter(G), EnergyFilter(G), _Filter(1)],
        reshaped={v: rate[v][:, :, :, None, None, None] for v in rate}, estimator='analog')}
    for t in p1:
        objs[t].tallies = {'scatter-1': FakeTally(
            8, '', ['nu-scatter' if t.startswith('nu') else 'scatter'],
            [mesh_f, EnergyFilter(G), _Filter(2)],
            reshaped={v: p1[t][v][:, :, :, None, None] for v in p1[t]}, estimator='analog')}
    return objs, {'raw': raw, 'flux': flux, 'mat': mat, 'beta': beta, 'decay': decay,
                  'rxn': rxn, 'den': den, 'rate': rate, 'p1': p1}


def _expect_d4_raw(r, G):
    """What d4_raw_arrays must return, flips done here: nu_scatter_rate[r,
    to, from] = raw[r, G-1-from, G-1-to]; the P1 rates the Legendre bin 1
    of the energyout axis reversed."""
    e = {}
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        raw = r['rate'][v]
        tf = np.empty_like(raw)
        for to in range(G):
            for fr in range(G):
                tf[:, to, fr] = raw[:, G - 1 - fr, G - 1 - to]
        e['nu_scatter_rate' + suf] = tf
        e['p1_nu_scatter_rate' + suf] = r['p1']['nu-diffusion-coefficient'][v][:, ::-1, 1]
        e['p1_scatter_rate' + suf] = r['p1']['diffusion-coefficient'][v][:, ::-1, 1]
    return e


def _fake_global(rng, G):
    raw = {'chi-prompt': _pair(rng, (1, G)), 'chi-delayed': _pair(rng, (1, NC, G)),
           'beta': _pair(rng, (1, NC, G), 1e-4, 3e-4), 'decay': _pair(rng, (1, NC), 0.01, 3.0),
           'rxn': _pair(rng, (1, G)),
           'den': {'mean': np.array([0.7]), 'std_dev': np.array([0.01])},
           'cd_den': {'mean': rng.random(NC), 'std_dev': rng.random(NC)}}
    uf = UniverseFilter(1)
    objs = {'chi-prompt': FakeMGXS('1d', raw['chi-prompt'], tallies={
                'nu-fission-in': FakeTally(3, '', ['prompt-nu-fission'], [uf, EnergyFilter(1)],
                                           reshaped={v: raw['den'][v][:, None, None, None]
                                                     for v in raw['den']})}),
            'chi-delayed': FakeMGXS('mdgxs', raw['chi-delayed'],
                                    tally_keys=['delayed-nu-fission-in', 'delayed-nu-fission-out'],
                                    tallies={'delayed-nu-fission-in': FakeTally(
                                        4, '', ['delayed-nu-fission'],
                                        [uf, DelayedGroupFilter(NC), EnergyFilter(1)],
                                        reshaped={v: raw['cd_den'][v][None, :, None, None, None]
                                                  for v in raw['cd_den']})}),
            'beta': FakeMGXS('mdgxs', raw['beta']),
            'decay-rate': FakeMGXS('decay', raw['decay']),
            'nu-fission': FakeMGXS('1d', _pair(rng, (1, G)), rxn=FakeTally(
                5, '', ['nu-fission'], [uf, EnergyFilter(G)],
                reshaped={v: raw['rxn'][v][:, :, None, None] for v in raw['rxn']}))}
    return objs, raw


def _expect_layout(r, R, G):
    """What layout_arrays must return, in msrnoise order (flips done here)."""
    e = {}
    for name, t in (('D', 'nu-diffusion-coefficient'), ('D_variant', 'diffusion-coefficient'),
                    ('sigma_a', 'reduced absorption'), ('sigma_t', 'total'),
                    ('nu_sigma_f', 'nu-fission'), ('inverse_velocity', 'inverse-velocity'),
                    ('chi_prompt', 'chi-prompt')):
        e[name], e[name + '_std'] = (r['raw'][t][v][:, ::-1] for v in ('mean', 'std_dev'))
    for name, t in (('flux', 'total'), ('sigma_a_flux', 'reduced absorption'),
                    ('nu_sigma_f_flux', 'nu-fission'), ('scatter_flux', 'nu-scatter matrix')):
        e[name], e[name + '_std'] = (r['flux'][t][v][:, ::-1] for v in ('mean', 'std_dev'))
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        inout = r['mat'][v]                              # [r, in asc, out asc]
        to_from = np.empty_like(inout)
        for to in range(G):
            for fr in range(G):
                to_from[:, to, fr] = inout[:, G - 1 - fr, G - 1 - to]
        e['scatter' + suf] = to_from
        e['beta_region' + suf] = r['beta'][v][:, :, ::-1]
        e['lambda_region' + suf] = r['decay'][v]
        e['nu_fission_rate' + suf] = r['rxn'][v][:, ::-1]
    e['chi_denominator'] = r['den']['mean']
    e['fission_production'] = e['nu_fission_rate'].sum(axis=1)
    e['fission_production_std'] = np.sqrt((e['nu_fission_rate_std'] ** 2).sum(axis=1))
    e['v'] = 1.0 / e['inverse_velocity']
    e['v_std'] = e['inverse_velocity_std'] / e['inverse_velocity'] ** 2
    return e


def _expect_global(r):
    e = {}
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        e['chi_prompt' + suf] = r['chi-prompt'][v][0, ::-1]
        e['chi_delayed' + suf] = r['chi-delayed'][v][0, :, ::-1]
        e['beta' + suf] = r['beta'][v][0, :, ::-1]
        e['lambda' + suf] = r['decay'][v][0]
        e['nu_fission_rate' + suf] = r['rxn'][v][0, ::-1]
    e['chi_prompt_denominator'] = r['den']['mean']
    e['chi_delayed_denominator'] = r['cd_den']['mean']
    return e


def _assert_close(got: dict, want: dict, where=''):
    for k, w in want.items():
        assert k in got, f'{where}{k} missing'
        g = np.asarray(got[k])
        assert g.shape == np.asarray(w).shape, (where + k, g.shape, np.shape(w))
        assert rel(g, w) <= 1e-15, f'{where}{k}: {rel(g, w)}'


def test_layout_arrays_orientation_and_order():
    """M1 (no reversal / order 'decreasing'), M2 ('inout'), M11, M24, M29
    on fake openmc.mgxs objects: every array in msrnoise order,
    scatter[r, to, from], D the nu-diffusion coefficient."""
    rng = np.random.default_rng(10)
    R, G = 5, 8
    objs, raw = _fake_layout(rng, R, G)
    lib = FakeLibrary({'CASMO-8': objs})
    got = TM.layout_arrays(lib, R, G)
    want = _expect_layout(raw, R, G)
    _assert_close(got, want)
    # a pure downscatter matrix 0 -> 1 (msrnoise order) lands at [1, 0]
    raw['mat']['mean'][:] = 0.0
    raw['mat']['mean'][:, G - 1, G - 2] = 0.3         # raw: in = highest bin, out = next lower
    got2 = TM.layout_arrays(lib, R, G)
    assert np.all(got2['scatter'][:, 1, 0] == 0.3)
    assert np.count_nonzero(got2['scatter']) == R


def test_d4_raw_arrays_orientation_and_order():
    """d4_raw_arrays (P3, Q8, Q9, Q10) on fake openmc.mgxs objects: the raw
    nu-scatter P0 rate in msrnoise order as [to, from] (both energy axes
    reversed, then swapped), the P1 rates from Legendre bin 1 (not P0) of
    the energyout axis reversed, the 'diffusion-coefficient' P1 from its
    own tally; a pure downscatter rate 0 -> 1 lands at [1, 0]; a scatter-1
    tally without two Legendre bins is refused."""
    rng = np.random.default_rng(16)
    R, G = 4, 8
    objs, raw = _fake_layout(rng, R, G)
    lib = FakeLibrary({'CASMO-8': objs})
    got = TM.d4_raw_arrays(lib, R, G)
    want = _expect_d4_raw(raw, G)
    assert set(got) == set(want)
    for k, w in want.items():
        assert same(np.asarray(got[k], dtype=float), w), k
    assert not np.allclose(got['p1_nu_scatter_rate'], got['p1_scatter_rate'])
    raw['rate']['mean'][:] = 0.0
    raw['rate']['mean'][:, G - 1, G - 2] = 0.3      # in = highest bin, out = the next lower
    down = TM.d4_raw_arrays(lib, R, G)['nu_scatter_rate']
    assert np.all(down[:, 1, 0] == 0.3) and np.count_nonzero(down) == R
    bad = objs['nu-diffusion-coefficient'].tallies['scatter-1']
    bad._reshaped = {v: a[:, :, :1] for v, a in bad._reshaped.items()}
    with pytest.raises(ValueError, match='scatter-1'):
        TM.d4_raw_arrays(lib, R, G)


def test_global_arrays_beta_by_fissioning_group():
    """M9, M10: beta (C, G) and chi_delayed (C, G) keep the MDGXS (domain,
    family, group) order; lambda from the global decay-rate MDGXS."""
    rng = np.random.default_rng(11)
    objs, raw = _fake_global(rng, 8)
    got = TM.global_arrays(FakeLibrary({'CASMO-8': objs}), 8)
    _assert_close(got, _expect_global(raw))


def test_strip_refuses_an_unexpected_shape():
    """V19 (REV-e248f33-02): _strip removes trailing length-1 axes only
    (nuclide, score, Legendre P0) and refuses every other shape: a group
    too few, a non-unit trailing axis, a missing or an extra leading axis;
    through _xs on a fake MGXS too."""
    a = np.arange(32.0).reshape(4, 8, 1, 1)
    assert np.array_equal(TM._strip(a, (4, 8)), a[..., 0, 0])
    for bad in (np.zeros((4, 7, 1)), np.zeros((4, 8, 2)), np.zeros((8, 1)), np.zeros((1, 4, 8))):
        with pytest.raises(ValueError, match='unexpected array shape'):
            TM._strip(bad, (4, 8))
    with pytest.raises(ValueError, match='unexpected array shape'):
        TM._xs(FakeMGXS('vector', {'mean': np.ones((4, 7))}), (4, 8))
    assert TM._xs(FakeMGXS('vector', {'mean': np.ones((4, 8))}), (4, 8)).shape == (4, 8)


def _fake_statepoint(rng, tallies, *, seed=2001, budget=None):
    b = dict(PILOT, **(budget or {}))
    gt = np.zeros(4, dtype=[('name', 'S14'), ('sum', 'f8'), ('sum_sq', 'f8'), ('mean', 'f8'),
                            ('std_dev', 'f8')])
    gt['name'] = [b'k-collision', b'k-absorption', b'k-tracklength', b'leakage']
    gt['mean'] = [0.99, 0.995, 0.998, 0.0036]
    gt['std_dev'] = [1e-3, 2e-3, 3e-3, 1e-4]
    return types.SimpleNamespace(
        summary=object(), tallies={t.id: t for t in tallies},
        keff=types.SimpleNamespace(n=0.99588, s=0.00119), global_tallies=gt,
        entropy=rng.random(b['batches']), seed=seed, n_particles=b['particles'],
        n_batches=b['batches'], n_inactive=b['inactive'],
        n_realizations=b['batches'] - b['inactive'],
        runtime={'inactive batches': 30.0, 'active batches': 270.0, 'total': 310.0},
        version=(0, 16, 1), date_and_time='2026-10-16 21:07:04')


def _raw_surface_tally(surf_msr, std_msr, mid=11):
    """The Z current tally as OpenMC stores it: [mesh-surface bin, energy
    bin ascending] flattened, first filter slowest; mean (bins, 1, 1)."""
    nz, ns, G = surf_msr.shape
    raw = surf_msr[:, :, ::-1].reshape(-1)
    raws = std_msr[:, :, ::-1].reshape(-1)
    return FakeTally(51, 'mgxs_surrogate_Z', ['current'],
                     [MeshSurfaceFilter(nz * 12, _Mesh(mid, (1, 1, nz))), EnergyFilter(G)],
                     mean=raw[:, None, None], std=raws[:, None, None], estimator='analog')


def _raw_mesh_tally(key, tid, flux, nfis):
    n, G = flux['mean'].shape
    m = np.stack([flux['mean'][:, ::-1].reshape(-1), nfis['mean'][:, ::-1].reshape(-1)], axis=1)
    s = np.stack([flux['std_dev'][:, ::-1].reshape(-1), nfis['std_dev'][:, ::-1].reshape(-1)],
                 axis=1)
    return FakeTally(tid, TM.TALLY_PREFIX + key, ['flux', 'nu-fission'],
                     [MeshFilter(n, _Mesh(TM.MESHES[key][0], TM.MESHES[key][1])),
                      EnergyFilter(G)], mean=m[:, None, :], std=s[:, None, :])


@pytest.fixture
def fake_openmc(monkeypatch):
    """A stand-in 'openmc' (and 'openmc.mgxs') module: __version__,
    EnergyGroups, StatePoint (set per test), Materials (generate)."""
    om = types.ModuleType('openmc')
    mg = types.ModuleType('openmc.mgxs')
    mg.EnergyGroups = FakeEnergyGroups
    om.mgxs = mg
    om.__version__ = '0.16.1.dev-fake'
    monkeypatch.setitem(sys.modules, 'openmc', om)
    monkeypatch.setitem(sys.modules, 'openmc.mgxs', mg)
    return om


def _fake_replica_world(rng):
    """Raw fake libraries for Z, XZ, G0 in every structure, the current
    and A/R1 tallies, and the msrnoise-order expectations."""
    libs, pre = {}, {}
    for key, R in (('Z', 80), ('XZ', 1800)):
        by = {}
        for s in STRUCTS:
            objs, raw = _fake_layout(rng, R, NG[s])
            by[s] = objs
            pre.update({f'{key}/{s}/{k}': v for k, v in _expect_layout(raw, R, NG[s]).items()})
            if s == 'CASMO-8':
                pre.update({f'{key}/{s}/{k}': v for k, v in _expect_d4_raw(raw, NG[s]).items()})
        libs[key] = FakeLibrary(by)
    want = own_d4_apply(pre)                # D4' on Z and XZ, the openmc.mgxs forms renamed
    by = {}
    for s in STRUCTS:
        objs, raw = _fake_global(rng, NG[s])
        by[s] = objs
        want.update({f'G0/{s}/{k}': v for k, v in _expect_global(raw).items()})
    libs['G0'] = FakeLibrary(by)
    libs['M'] = FakeLibrary({})
    surf, sstd, J, Js = _crossings(80, 8, seed=12)
    for s in STRUCTS:
        want[f'Z/{s}/axial_current'] = own_sum(J, NEST[s], 1)
        want[f'Z/{s}/axial_current_std'] = np.sqrt(own_sum(Js ** 2, NEST[s], 1))
    tallies = [_raw_surface_tally(surf, sstd)]
    for key, tid in (('A', 61), ('R1', 62)):
        n = int(np.prod(TM.MESHES[key][1]))
        fl, nf = _pair(rng, (n, 8)), _pair(rng, (n, 8))
        tallies.append(_raw_mesh_tally(key, tid, fl, nf))
        want[f'CE/{key}_flux'], want[f'CE/{key}_flux_std'] = fl['mean'], fl['std_dev']
        want[f'CE/{key}_nu_fission'], want[f'CE/{key}_nu_fission_std'] = nf['mean'], nf['std_dev']
    return libs, tallies, want


def test_replica_arrays_on_fake_openmc(fake_openmc, monkeypatch, tmp_path):
    """replica_arrays end to end on fake objects: every layout, structure
    and G0 array in msrnoise order; the Z currents (net +z, CASMO-8 raw,
    coarse sums); the A/R1 tallies; k; the leakage is global tally row
    'leakage' (M30), not k-collision; the meta agrees with the budget.
    P3a: D4' applied to Z and XZ from the CASMO-8 raw tallies (P1, P2, P4,
    P5, P6, Q1-Q10, Q14 through the real path)."""
    rng = np.random.default_rng(13)
    libs, tallies, want = _fake_replica_world(rng)
    sp = _fake_statepoint(rng, tallies)
    fake_openmc.StatePoint = lambda path: sp
    monkeypatch.setattr(TM, '_geometry', lambda d: 'geometry')
    monkeypatch.setattr(TM, 'build_libraries', lambda g, spec_libs=None: (libs, {}, tallies))
    spec = {'tallies': TM.describe_tallies(tallies), 'budget': dict(PILOT)}
    run = {'spec': spec, 'dir': tmp_path, 'statepoint': tmp_path / 'statepoint.40.h5'}
    out, meta = TM.replica_arrays(run)
    for key in ('Z', 'XZ', 'G0'):
        assert libs[key].loaded is sp
    # P3a: the record scatter, D and D_variant_tl are D4' (this module's
    # transcription from the raw tallies, within 1e-14), the openmc.mgxs
    # forms (P2's scatter and D) are kept as *_openmc_mgxs, the raw rates
    # stored; no other key
    ce_scalars = {'CE/k_combined', 'CE/leakage', 'CE/entropy'}      # checked below
    assert set(out) == set(want) | ce_scalars, sorted(set(out) ^ (set(want) | ce_scalars))
    d4 = {k for k in want if k.rsplit('/', 1)[-1] in D4_KEYS or '/nu_scatter_rate' in k}
    _assert_close(out, {k: v for k, v in want.items() if k not in d4})
    for k in sorted(d4):
        assert rel(out[k], want[k]) <= 1e-14, (k, rel(out[k], want[k]))
    for key in ('Z', 'XZ'):
        assert rel(out[f'{key}/CASMO-8/scatter'], out[f'{key}/CASMO-8/scatter_openmc_mgxs']) > 0.1
    assert np.array_equal(out['CE/k_combined'], [0.99588, 0.00119])
    assert np.array_equal(out['CE/leakage'], [0.0036, 1e-4])
    assert np.array_equal(out['CE/entropy'], sp.entropy)
    assert meta['seed'] == 2001 and meta['particles'] == 20000 and meta['batches'] == 40
    assert meta['inactive'] == 20 and meta['current_tally_id'] == 51
    assert meta['current_mapping']['max_abs_mismatch_over_max'] == 0.0
    assert meta['runtime']['active batches'] == 270.0
    # the state point must carry the spec's budget
    sp2 = _fake_statepoint(rng, tallies, seed=2002)
    fake_openmc.StatePoint = lambda path: sp2
    with pytest.raises(ValueError, match='budget'):
        TM.replica_arrays(run)
    # and the spec's tallies
    fake_openmc.StatePoint = lambda path: sp
    bad = dict(run, spec=dict(spec, tallies={'999': {}}))
    with pytest.raises(ValueError, match='rebuilt tallies'):
        TM.replica_arrays(bad)


def test_ce_mesh_and_current_tallies_raw_order(fake_openmc):
    """M1, M7, M8 through the raw tallies: the energy axis reversed, the
    surface codes of OpenMC's mesh-surface bins."""
    rng = np.random.default_rng(14)
    surf, sstd, J, Js = _crossings(80, 8, seed=15)
    fl, nf = _pair(rng, (256, 8)), _pair(rng, (256, 8))
    r1f, r1n = _pair(rng, (1000, 8)), _pair(rng, (1000, 8))
    tl = [_raw_surface_tally(surf, sstd), _raw_mesh_tally('A', 61, fl, nf),
          _raw_mesh_tally('R1', 62, r1f, r1n)]
    sp = types.SimpleNamespace(tallies={t.id: t for t in tl})
    cur = TM.current_arrays(sp, 8)
    assert rel(cur['axial_current'], J) <= 1e-15 and rel(cur['axial_current_std'], Js) <= 1e-15
    assert cur['tally_id'] == 51
    ce = TM.ce_mesh_arrays(sp, 8)
    assert same(ce['A_flux'], fl['mean']) and same(ce['A_nu_fission_std'], nf['std_dev'])
    assert same(ce['R1_nu_fission'], r1n['mean']) and same(ce['R1_flux_std'], r1f['std_dev'])
    # the CE A/R1 tallies are found by name; two candidates are refused
    sp2 = types.SimpleNamespace(tallies={**sp.tallies, 63: _raw_mesh_tally('A', 63, fl, nf)})
    with pytest.raises(ValueError, match='2 state-point tallies'):
        TM.ce_mesh_arrays(sp2, 8)


# ================================================================== 3. synthetic truth

NZS, NXX, NZX = 80, 45, 40                 # Z slices; 'xz' columns and rows
FIS_ROWS, FIS_COLS = range(12, 28), range(16, 29)
SPEC8 = np.array([1.0, 1.5, 1.2, 0.8, 0.6, 0.5, 0.7, 0.9])
IV8 = np.array([5e-10, 1e-8, 1e-7, 1e-6, 3e-6, 5e-6, 8e-6, 1.2e-5])
LAM6 = np.array([0.0133, 0.0327, 0.1208, 0.3028, 0.8495, 2.853])
# designed relative noise of every fine-group flux: the D5 stops (below at
# 20, above at 58; slice 24, a fission slice, far above 2 % and kept) and
# the 'xz' stops (columns 13 and 30; 14, 15 and 29 pass in the kept rows
# only, so a rule judged on every row stops at the fission columns)
T_Z = {24: 0.08, 23: 0.04, 22: 0.04, 21: 0.04, 20: 0.07, 56: 0.04, 57: 0.04, 58: 0.07}
Z_KEPT = (21, 57)
XZ_ROWS, XZ_COLS = (10, 28), (14, 29)
CHI_ZERO_BOTH, CHI_ZERO_FIRST = 24, 25     # Z fission slices whose chi denominator is 0
SEEDS = (2001, 2002)
LAYOUT_NAMES = ('D', 'D_variant', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'inverse_velocity', 'v',
                'chi_prompt', 'flux', 'sigma_a_flux', 'nu_sigma_f_flux', 'scatter_flux', 'scatter',
                'beta_region', 'lambda_region', 'nu_fission_rate', 'fission_production')


def _t_xz(iz, ix):
    if ix in (13, 30):
        return 0.07
    if ix in (14, 15, 29):
        return 0.04 if XZ_ROWS[0] <= iz <= XZ_ROWS[1] else 0.08
    return 0.01


def _std(rng, a, f=0.01):
    return f * np.abs(a) * (1 + rng.random(np.shape(a)))


def _fine_layout(rng, flux, fis, t_rel, nfr=None, chi_zero=()):
    """One layout's CASMO-8 arrays (msrnoise order) around a given flux, as
    replica_arrays holds them before D4' (layout_arrays plus the raw rates
    of d4_raw_arrays): the analog nu-scatter rate R_an = s phi_an
    (nu_scatter_rate, [to, from]), scatter = R_an / phi_an (openmc.mgxs:
    over the analog flux scatter_flux, 0 to 4 % above the tracklength
    flux), sigma_t = sigma_a + sum_g' R_an[g', g] / phi_TL + a residual of at
    most 1e-3 (so that B1 nearly holds for D4' and not for the openmc.mgxs
    form), the P1 rates (nu: about 0.1 sigma_t phi_an; non-nu 0.5-1 % below)
    and D, D_variant = 1 / (3 (sigma_t - P1 / phi_an)) (openmc.mgxs); a bin
    without flux holds no rate (its openmc.mgxs coefficients 0)."""
    R, G = flux.shape
    gi = np.arange(G)
    f = {'flux': flux, 'flux_std': t_rel[:, None] * flux}
    for w, e in (('sigma_a_flux', 0.02), ('nu_sigma_f_flux', 0.03), ('scatter_flux', 0.04)):
        f[w] = flux * (1 + e * rng.random((R, G)))
        f[w + '_std'] = t_rel[:, None] * f[w]
    phi_an = f['scatter_flux']
    f['sigma_a'] = (0.005 + 0.01 * gi)[None, :] * (1 + 0.1 * rng.random((R, G)))
    sc = np.zeros((R, G, G))
    for g in range(G):
        sc[:, g, g] = 0.2 * (1 + 0.1 * rng.random(R))
        if g + 1 < G:
            sc[:, g + 1, g] = 0.05 * (1 + 0.1 * rng.random(R))
        if g + 2 < G:
            sc[:, g + 2, g] = 0.01 * (1 + 0.1 * rng.random(R))
        if g >= 5:
            sc[:, g - 1, g] = 0.02 * (1 + 0.1 * rng.random(R))     # thermal upscatter
    f['nu_scatter_rate'] = sc * phi_an[:, None, :]
    f['scatter'] = _q(f['nu_scatter_rate'], phi_an[:, None, :])
    f['sigma_t'] = (f['sigma_a'] + _q(f['nu_scatter_rate'].sum(axis=1), flux)
                    + 1e-3 * (2 * rng.random((R, G)) - 1))
    f['p1_nu_scatter_rate'] = 0.1 * f['sigma_t'] * phi_an * (1 + 0.5 * rng.random((R, G)))
    f['p1_scatter_rate'] = f['p1_nu_scatter_rate'] * (1 - 5e-3 * (1 + rng.random((R, G))))
    if nfr is None:
        nusf = np.where(fis[:, None], (0.003 + 0.006 * gi)[None, :]
                        * (1 + 0.1 * rng.random((R, G))), 0.0)
        nfr = nusf * f['nu_sigma_f_flux']
    else:
        nusf = nfr / f['nu_sigma_f_flux']
    f['nu_sigma_f'], f['nu_fission_rate'] = nusf, nfr
    for name, p1 in (('D', 'p1_nu_scatter_rate'), ('D_variant', 'p1_scatter_rate')):
        f[name] = _q(1.0, 3.0 * np.where(phi_an > 0, f['sigma_t'] - _q(f[p1], phi_an), 0.0))
    f['inverse_velocity'] = IV8[None, :] * (1 + 0.01 * rng.random((R, G)))
    chi, den = np.zeros((R, G)), np.zeros(R)
    for r in np.nonzero(fis)[0]:
        if r in chi_zero:
            continue
        p = np.array([0.6, 0.38, 0.019, 0.001, 0.0, 0.0, 0.0, 0.0]) * (1 + 0.2 * rng.random(G))
        chi[r], den[r] = p / p.sum(), 1.0 + rng.random()
    f['chi_prompt'], f['chi_denominator'] = chi, den
    f['beta_region'] = np.where(fis[:, None, None], 2e-4 * (1 + 0.1 * rng.random((R, NC, G))), 0.0)
    f['lambda_region'] = np.where(fis[:, None], LAM6[None, :] * (1 + 0.01 * rng.random((R, NC))),
                                  0.0)
    for k in ('sigma_t', 'sigma_a', 'scatter', 'nu_sigma_f', 'D', 'D_variant', 'inverse_velocity',
              'chi_prompt', 'beta_region', 'lambda_region', 'nu_fission_rate', 'nu_scatter_rate',
              'p1_nu_scatter_rate', 'p1_scatter_rate'):
        f[k + '_std'] = _std(rng, f[k])
    f['v'] = 1.0 / f['inverse_velocity']
    f['v_std'] = f['inverse_velocity_std'] / f['inverse_velocity'] ** 2
    f['fission_production'] = f['nu_fission_rate'].sum(axis=1)
    f['fission_production_std'] = np.sqrt((f['nu_fission_rate_std'] ** 2).sum(axis=1))
    return f


def _condense_truth(f, groups):
    """This module's condensation of a CASMO-8 layout to a coarse
    structure (rates and weighting fluxes summed, coefficients their
    ratio; spectra summed; beta weighted by the nu-fission rate), as
    get_condensed_library gives the openmc.mgxs coefficients (scatter over
    the summed analog flux, D the flux-weighted mean); the raw D4' rates
    exist in the tallied structure only, as in replica_arrays."""
    c = {}
    for w in ('flux', 'sigma_a_flux', 'nu_sigma_f_flux', 'scatter_flux', 'nu_fission_rate'):
        c[w] = own_sum(f[w], groups, 1)
        c[w + '_std'] = np.sqrt(own_sum(f[w + '_std'] ** 2, groups, 1))
    for q, w in (('sigma_t', 'flux'), ('sigma_a', 'sigma_a_flux'), ('nu_sigma_f', 'nu_sigma_f_flux'),
                 ('D', 'flux'), ('D_variant', 'flux'), ('inverse_velocity', 'flux')):
        c[q] = own_sum(f[q] * f[w], groups, 1) / c[w]
        c[q + '_std'] = np.sqrt(own_sum((f[q + '_std'] * f[w]) ** 2, groups, 1)) / c[w]
    wf = f['scatter_flux'][:, None, :]
    c['scatter'] = own_sum(own_sum(f['scatter'] * wf, groups, 1), groups, 2) / c['scatter_flux'][:, None, :]
    c['scatter_std'] = (np.sqrt(own_sum(own_sum((f['scatter_std'] * wf) ** 2, groups, 1), groups, 2))
                        / c['scatter_flux'][:, None, :])
    c['chi_prompt'] = own_sum(f['chi_prompt'], groups, 1)
    c['chi_prompt_std'] = np.sqrt(own_sum(f['chi_prompt_std'] ** 2, groups, 1))
    c['chi_denominator'] = f['chi_denominator']
    nfr = f['nu_fission_rate'][:, None, :]
    den = own_sum(f['nu_fission_rate'], groups, 1)[:, None, :]
    for k in ('beta_region', 'beta_region_std'):
        num = own_sum(f[k] * nfr, groups, 2)
        c[k] = np.divide(num, np.broadcast_to(den, num.shape), out=np.zeros_like(num),
                         where=np.broadcast_to(den, num.shape) > 0)
    c['lambda_region'], c['lambda_region_std'] = f['lambda_region'], f['lambda_region_std']
    c['v'] = 1.0 / c['inverse_velocity']
    c['v_std'] = c['inverse_velocity_std'] / c['inverse_velocity'] ** 2
    c['fission_production'] = f['fission_production']
    c['fission_production_std'] = f['fission_production_std']
    return c


def _global_truth(rng, z_fine):
    G = 8
    g = {'nu_fission_rate': z_fine['nu_fission_rate'].sum(axis=0)}
    g['nu_fission_rate_std'] = np.sqrt((z_fine['nu_fission_rate_std'] ** 2).sum(axis=0))
    p = np.array([0.6, 0.38, 0.019, 0.001, 0.0, 0.0, 0.0, 0.0]) * (1 + 0.2 * rng.random(G))
    g['chi_prompt'] = p / p.sum()
    q = np.array([0.1, 0.6, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0])[None, :] * (1 + 0.2 * rng.random((NC, G)))
    g['chi_delayed'] = q / q.sum(axis=1, keepdims=True)
    g['beta'] = 2e-4 * (1 + 0.1 * rng.random((NC, G))) * np.where(np.arange(G) == 0, 1.7, 1.0)
    g['lambda'] = LAM6 * (1 + 1e-3 * rng.random(NC))
    for k in ('chi_prompt', 'chi_delayed', 'beta', 'lambda'):
        g[k + '_std'] = _std(rng, g[k])
    g['chi_prompt_denominator'] = np.array([0.9 + 0.1 * rng.random()])
    g['chi_delayed_denominator'] = 1e-3 * (1 + rng.random(NC))
    return g


def _condense_global(g, groups):
    c = {'nu_fission_rate': own_sum(g['nu_fission_rate'], groups, 0),
         'nu_fission_rate_std': np.sqrt(own_sum(g['nu_fission_rate_std'] ** 2, groups, 0)),
         'chi_prompt': own_sum(g['chi_prompt'], groups, 0),
         'chi_prompt_std': np.sqrt(own_sum(g['chi_prompt_std'] ** 2, groups, 0)),
         'chi_delayed': own_sum(g['chi_delayed'], groups, 1),
         'chi_delayed_std': np.sqrt(own_sum(g['chi_delayed_std'] ** 2, groups, 1)),
         'lambda': g['lambda'], 'lambda_std': g['lambda_std'],
         'chi_prompt_denominator': g['chi_prompt_denominator'],
         'chi_delayed_denominator': g['chi_delayed_denominator']}
    w = g['nu_fission_rate'][None, :]
    den = own_sum(g['nu_fission_rate'], groups, 0)[None, :]
    c['beta'] = own_sum(g['beta'] * w, groups, 1) / den
    c['beta_std'] = own_sum(g['beta_std'] * w, groups, 1) / den
    return c


@lru_cache(maxsize=None)
def _truth_cached(seed, first, chi_shift):
    rng = np.random.default_rng(seed)
    iz, ix = np.meshgrid(np.arange(NZX), np.arange(NXX), indexing='ij')
    xc, zc = -90.0 + 4.0 * ix + 2.0, -80.0 + 4.0 * iz + 2.0
    base = np.exp(-(xc / 60.0) ** 2 - (zc / 50.0) ** 2) + 0.05
    flux_xz = base[:, :, None] * SPEC8[None, None, :] * (1 + 0.05 * rng.random((NZX, NXX, 8)))
    flux_xz[0, 0, 7] = flux_xz[NZX - 1, NXX - 1, 7] = 0.0      # outside every kept range
    fis_xz = np.zeros((NZX, NXX), dtype=bool)
    fis_xz[FIS_ROWS.start:FIS_ROWS.stop, FIS_COLS.start:FIS_COLS.stop] = True
    t_xz = np.array([[_t_xz(a, b) for b in range(NXX)] for a in range(NZX)])
    xz = _fine_layout(rng, flux_xz.reshape(-1, 8), fis_xz.reshape(-1), t_xz.reshape(-1))
    # Z: each 4 cm row split into its two 2 cm slices (E4(b) by construction)
    w = 0.3 + 0.4 * rng.random((NZX, 8))
    rows_phi = flux_xz.sum(axis=1)
    rows_nfr = xz['nu_fission_rate'].reshape(NZX, NXX, 8).sum(axis=1)
    flux_z, nfr_z = np.empty((NZS, 8)), np.empty((NZS, 8))
    flux_z[0::2], flux_z[1::2] = w * rows_phi, (1 - w) * rows_phi
    nfr_z[0::2], nfr_z[1::2] = w * rows_nfr, (1 - w) * rows_nfr
    fis_z = nfr_z.sum(axis=1) > 0
    t_z = np.array([T_Z.get(k, 0.01) for k in range(NZS)])
    chi_zero = (CHI_ZERO_BOTH, CHI_ZERO_FIRST) if first else (CHI_ZERO_BOTH,)
    z = _fine_layout(rng, flux_z, fis_z, t_z, nfr=nfr_z, chi_zero=chi_zero)
    if chi_shift:
        z['chi_prompt'][30, 0] += chi_shift
    g0 = _global_truth(rng, z)
    rep = {}
    for s in STRUCTS:
        for key, lay in (('Z', z), ('XZ', xz)):
            arr = lay if s == 'CASMO-8' else _condense_truth(lay, NEST[s])
            rep.update({f'{key}/{s}/{k}': np.array(v) for k, v in arr.items()})
        gg = g0 if s == 'CASMO-8' else _condense_global(g0, NEST[s])
        rep.update({f'G0/{s}/{k}': np.array(v) for k, v in gg.items()})
    fz = np.arange(NZS + 1)
    J = 1e-3 * np.sin(np.pi * (fz / NZS - 0.5))[:, None] * SPEC8[None, :] * (1 + 0.1 * rng.random((NZS + 1, 8)))
    Js = 1e-5 * (1 + rng.random((NZS + 1, 8)))
    for s in STRUCTS:
        rep[f'Z/{s}/axial_current'] = own_sum(J, NEST[s], 1)
        rep[f'Z/{s}/axial_current_std'] = np.sqrt(own_sum(Js ** 2, NEST[s], 1))
    rep['CE/k_combined'] = np.array([0.995 + 1e-3 * rng.random(), 1.2e-3])
    rep['CE/leakage'] = np.array([0.0036 * (1 + 0.01 * rng.random()), 1e-4])
    rep['CE/entropy'] = 7.0 + rng.random(PILOT['batches'])
    for key, n in (('A', 256), ('R1', 1000)):
        for q in ('flux', 'nu_fission'):
            a = 1 + rng.random((n, 8))
            rep[f'CE/{key}_{q}'], rep[f'CE/{key}_{q}_std'] = a, 0.01 * a
    meta = {'seed': seed, 'particles': PILOT['particles'], 'batches': PILOT['batches'],
            'inactive': PILOT['inactive'], 'n_realizations': 20, 'tally_table_equal': True,
            'runtime': {'inactive batches': 50.0, 'active batches': 200.0, 'total': 260.0}}
    return rep, meta


@lru_cache(maxsize=None)
def _truth_d4_cached(seed, first, chi_shift):
    rep, meta = _truth_cached(seed, first, chi_shift)
    return own_d4_apply(rep), meta


def truth_raw(seed, chi_shift=0.0):
    """(replica arrays before D4', meta) of a synthetic replica: what
    layout_arrays and d4_raw_arrays give; the first seed has the chi
    denominator of Z slice CHI_ZERO_FIRST at 0 as well."""
    rep, meta = _truth_cached(seed, seed == SEEDS[0], chi_shift)
    return {k: np.array(v, copy=True) for k, v in rep.items()}, copy.deepcopy(meta)


def truth(seed, chi_shift=0.0):
    """(replica arrays, meta) of a synthetic replica as replica_arrays
    returns them since P3a: D4' applied by this module's own_d4_apply."""
    rep, meta = _truth_d4_cached(seed, seed == SEEDS[0], chi_shift)
    return {k: np.array(v, copy=True) for k, v in rep.items()}, copy.deepcopy(meta)


def test_truth_is_consistent():
    """The synthetic replicas satisfy what export and check rely on: E4
    (a)-(d) by this module's arithmetic, positive kept fluxes, the designed
    D5 and 'xz' stops on the pooled CASMO-2 flux, and the design separates
    the mutant rules (CASMO-8 judging, one step, every 'xz' row)."""
    reps = [truth(s)[0] for s in SEEDS]
    for rep in reps:
        for lkey in ('Z', 'XZ'):
            # E4(a) on both scatter forms, each with its own weighting flux
            for sq, sf in (('scatter', 'flux'), ('scatter_openmc_mgxs', 'scatter_flux')):
                fine = {k: rep[f'{lkey}/CASMO-8/{k}'] for k in
                        ('nu_sigma_f', 'nu_sigma_f_flux', 'sigma_t', 'flux', 'sigma_a',
                         'sigma_a_flux')}
                fine['scatter'] = rep[f'{lkey}/CASMO-8/{sq}']
                fine['scatter_flux'] = rep[f'{lkey}/CASMO-8/{sf}']
                for s in ('CASMO-4', 'CASMO-2'):
                    coarse = {k: rep[f'{lkey}/{s}/{k}'] for k in fine if k not in
                              ('scatter', 'scatter_flux')}
                    coarse['scatter'] = rep[f'{lkey}/{s}/{sq}']
                    c = _condense_layout(fine, NEST[s])
                    for k in ('nu_sigma_f', 'sigma_t', 'sigma_a', 'scatter'):
                        assert rel(coarse[k], c[k]) <= 1e-14, (lkey, sq, s, k)
            # the two forms differ (by the analog / tracklength flux ratio)
            kept = Z_KEPT_IDX if lkey == 'Z' else XZ_KEPT_IDX
            for s in STRUCTS:
                p_ = f'{lkey}/{s}/'
                assert rel(rep[p_ + 'scatter'][kept], rep[p_ + 'scatter_openmc_mgxs'][kept]) > 5e-3
                assert rel(rep[p_ + 'D'][kept], rep[p_ + 'D_openmc_mgxs'][kept]) > 1e-4
                assert rel(rep[p_ + 'D_variant_tl'][kept], rep[p_ + 'D'][kept]) > 1e-4
                assert rel(rep[p_ + 'D_variant_tl'][kept], rep[p_ + 'D_variant'][kept]) > 1e-4
        assert np.array_equal(rep['G0/CASMO-8/nu_fission_rate'],
                              rep['Z/CASMO-8/nu_fission_rate'].sum(axis=0))
        # B1 (CASMO-8): residual <= 1e-3 for D4', out-scatter off by percent for openmc.mgxs
        p8 = 'Z/CASMO-8/'
        r_rec = rep[p8 + 'sigma_a'] + rep[p8 + 'scatter'].sum(axis=1) - rep[p8 + 'sigma_t']
        r_var = (rep[p8 + 'sigma_a'] + rep[p8 + 'scatter_openmc_mgxs'].sum(axis=1)
                 - rep[p8 + 'sigma_t'])
        assert np.max(np.abs(r_rec)) <= 1.0001e-3 < np.max(np.abs(r_var))
    fis = np.mean([r['Z/CASMO-2/fission_production'] for r in reps], axis=0)

    def pooled(s, key='Z'):
        m = np.mean([r[f'{key}/{s}/flux'] for r in reps], axis=0)
        sd = np.sqrt(sum(r[f'{key}/{s}/flux_std'] ** 2 for r in reps)) / len(reps)
        return m, sd
    assert own_truncate_z(fis, *pooled('CASMO-2')) == Z_KEPT
    assert own_truncate_z(fis, *pooled('CASMO-8')) == (24, 55)
    assert [k for k in range(NZS) if fis[k] > 0] == list(range(24, 56))
    m2, sd2 = pooled('CASMO-2', 'XZ')
    rel2 = (sd2 / m2).reshape(NZX, NXX, 2)
    rows = slice(XZ_ROWS[0], XZ_ROWS[1] + 1)
    assert np.all(rel2[rows, 14:16] <= D5_REL) and np.all(rel2[rows, 29] <= D5_REL)
    assert np.all(rel2[:, 13].max(axis=1) > D5_REL) and np.all(rel2[:, 30].max(axis=1) > D5_REL)
    assert np.all(rel2[0, 14].max() > D5_REL)


def test_apply_d4_prime_on_the_truth():
    """apply_d4_prime (P1, P2, P4, P5, P6, Q1-Q7, Q11, Q12, Q14) on the
    synthetic replicas before D4' against this module's own_d4_apply: the
    same keys; the record scatter, D and D_variant_tl (+ _std) and the
    condensed raw rate within 1e-14 of the card's formulas; the openmc.mgxs
    scatter and D moved bitwise to *_openmc_mgxs; every other array
    bitwise unchanged (D_variant, scatter_flux, the raw CASMO-8 rates); the
    two 'xz' bins without tracklength flux in fine group 7 give finite zeros
    and finite coarse values (CASMO-4 group 3 and CASMO-2 group 1 hold the
    empty group)."""
    for seed in SEEDS:
        raw, _ = truth_raw(seed)
        want, _ = truth(seed)
        got = {k: np.array(v, copy=True) for k, v in raw.items()}
        for key in ('Z', 'XZ'):
            TM.apply_d4_prime(got, key)
        assert set(got) == set(want), sorted(set(got) ^ set(want))
        for k in sorted(want):
            name = k.rsplit('/', 1)[-1]
            if name in D4_KEYS or (name.startswith('nu_scatter_rate') and '/CASMO-8/' not in k):
                assert rel(got[k], want[k]) <= 1e-14, (seed, k, rel(got[k], want[k]))
                assert np.all(np.isfinite(got[k])), k
            else:
                assert same(got[k], want[k]), (seed, k)
        for s in STRUCTS:
            for key in ('Z', 'XZ'):
                for q in ('scatter', 'D'):
                    for suf in ('', '_std'):
                        assert same(got[f'{key}/{s}/{q}_openmc_mgxs{suf}'],
                                    raw[f'{key}/{s}/{q}{suf}'])
        empty = [0, NZX * NXX - 1]
        assert np.all(raw['XZ/CASMO-8/flux'][empty, 7] == 0)
        for k in ('scatter', 'scatter_std'):
            assert np.all(got[f'XZ/CASMO-8/{k}'][empty][:, :, 7] == 0)
        for k in ('D', 'D_std', 'D_variant_tl', 'D_variant_tl_std'):
            assert np.all(got[f'XZ/CASMO-8/{k}'][empty, 7] == 0)
            for s in ('CASMO-4', 'CASMO-2'):
                assert np.all(got[f'XZ/{s}/{k}'][empty, -1] > 0), (s, k)


# ------------------------------------------------------------------ run directories

def _make_run(base, seed, *, pins_got=None, pins_pass=True, rss=2.0e9, returncode=0,
              budget=None, spec_over=None, geometry_suffix=b'', build=None, deck=TRIGA):
    """A finished run directory as load_run reads it (the spec, tfm_b's
    run_info.json, mgxs_run.json, a stand-in state point and summary; the
    deck files copied from the in-tree TRIGA deck). build None writes a run
    record as P3a did (no build key: p7b2 by item 1); P3b: a name writes
    it with build and build_label, the pins of that build (unless pins_got)
    and, for necluster, the worker label as host."""
    d = base / f'run_seed{seed}'
    d.mkdir(parents=True)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, d / n)
    if geometry_suffix:
        with open(d / 'geometry.xml', 'ab') as f:
            f.write(geometry_suffix)
    (d / 'settings.xml').write_text(f'<settings><seed>{seed}</seed></settings>\n')
    (d / 'tallies.xml').write_text('<tallies/>\n')
    inputs = {n: sha256(d / n) for n in ('geometry.xml', 'materials.xml', 'settings.xml',
                                         'tallies.xml')}
    (d / 'statepoint.40.h5').write_bytes(f'synthetic state point {seed}\n'.encode())
    (d / 'summary.h5').write_bytes(b'synthetic summary\n')
    spec = {'kind': 'mgxs_surrogate eigenvalue run', 'budget': dict(PILOT, seed=seed, **(budget or {})),
            'deck_dir': str(deck), 'deck_sha256': sha256_text('synthetic deck'),
            'deck_files_sha256': {n: sha256(deck / n) for n in DECK_PREFIX},
            'tallies': {'1': {'name': 'synthetic'}}, 'libraries': [{'key': 'Z'}, {'key': 'XZ'}],
            'meshes': {k: {'dims': list(v[0]), 'lower_left': list(v[1]),
                           'upper_right': list(v[2])} for k, v in MESH_D2.items()},
            'inputs_sha256': inputs}
    spec.update(spec_over or {})
    write_json(d / 'mgxs_spec.json', spec)
    info = {'tool': 'tfm_b run', 'returncode': returncode, 'inputs_sha256': inputs,
            'statepoints_sha256': {'statepoint.40.h5': sha256(d / 'statepoint.40.h5')}}
    info_sha = write_json(d / 'run_info.json', info)
    own = TM.BUILDS[build] if build in TM.BUILDS else TM.PINS
    got = dict(own) if pins_got is None else dict(pins_got)
    rec = {'kind': 'mgxs_surrogate run', 'error': None,
           'host': LABEL if build == 'necluster' else 'tnas',
           'pins': {'pass': pins_pass, 'got': got}, 'run_info_sha256': info_sha,
           'inputs_sha256': inputs, 'peak_rss_children_bytes': rss,
           'cross_sections': {'path': '/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml',
                              'sha256': got['cross_sections_sha256']}}
    if build is not None:
        rec.update({'build': build, 'build_label': TM.BUILD_LABELS.get(build, 'unknown')})
    write_json(d / 'mgxs_run.json', rec)
    return d


@pytest.fixture
def world(tmp_path, monkeypatch, fake_openmc):
    """A synthetic build record (its sha256 made the pin for these tests),
    replica_arrays returning the truth of a run's seed, and helpers."""
    br = tmp_path / 'build_record.json'
    write_json(br, {'synthetic': True})
    monkeypatch.setitem(TM.PINS, 'build_record_sha256', sha256(br))
    state = {'mutate': {}, 'chi_shift': {}}

    def fake_replica_arrays(run):
        seed = run['spec']['budget']['seed']
        rep, meta = truth(seed, state['chi_shift'].get(seed, 0.0))
        for fn in state['mutate'].get(seed, ()):
            fn(rep, meta)
        return rep, meta
    monkeypatch.setattr(TM, 'replica_arrays', fake_replica_arrays)
    return types.SimpleNamespace(tmp=tmp_path, br=br, state=state)


def _export(world, runs, name='export'):
    out = world.tmp / name
    rc = TM.main(['export', '--run-dir', *[str(d) for d in runs], '--out-dir', str(out),
                  '--build-record', str(world.br)])
    return rc, out


def _check(export_dir, out, block_openmc=True, monkeypatch=None):
    if block_openmc:
        monkeypatch.setitem(sys.modules, 'openmc', None)
        monkeypatch.setitem(sys.modules, 'h5py', None)
    rc = TM.main(['check', '--export-dir', str(export_dir), '--out-dir', str(out)])
    rec = json.loads((out / 'check.json').read_text()) if (out / 'check.json').is_file() else None
    return rc, rec


def _pooled(reps, key, idx=None):
    a = [np.asarray(r[key]) for r in reps]
    s = [np.asarray(r[key + '_std']) for r in reps]
    if idx is not None:
        a, s = [x[idx] for x in a], [x[idx] for x in s]
    return np.mean(np.stack(a), axis=0), np.sqrt(sum(x ** 2 for x in s)) / len(reps)


def _expected_set(reps, lkey, s, kept):
    """The artifact this module expects: pooled coefficients of the kept
    regions, the chi fallback per replica, the G0 precursor data."""
    pre, g0 = f'{lkey}/{s}/', f'G0/{s}/'
    e = {}
    chis, chis_sd, masks = [], [], []
    for r in reps:
        den = r[pre + 'chi_denominator'][kept]
        c, cs = r[pre + 'chi_prompt'][kept].copy(), r[pre + 'chi_prompt_std'][kept].copy()
        c[den == 0], cs[den == 0] = r[g0 + 'chi_prompt'], r[g0 + 'chi_prompt_std']
        chis.append(c), chis_sd.append(cs), masks.append(den == 0)
    e['chi_prompt'] = np.mean(np.stack(chis), axis=0)
    e['chi_prompt_std'] = np.sqrt(sum(x ** 2 for x in chis_sd)) / len(reps)
    e['chi_fallback'] = np.logical_or.reduce(masks)
    for name in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'flux',
                 'fission_production', 'beta_region', 'lambda_region'):
        e[name], e[name + '_std'] = _pooled(reps, pre + name, kept)
    for name in ('beta', 'chi_delayed', 'lambda'):
        e[name], e[name + '_std'] = _pooled(reps, g0 + name)
    e['group_edges_ev'] = msr_edges(s)
    if lkey == 'Z':
        faces = np.arange(kept[0], kept[-1] + 2)
        e['axial_current'], e['axial_current_std'] = _pooled(reps, pre + 'axial_current', faces)
        e['z_edges_cm'] = -80.0 + 2.0 * np.arange(kept[0], kept[-1] + 2)
    else:
        e['z_edges_cm'] = -80.0 + 4.0 * np.arange(XZ_ROWS[0], XZ_ROWS[1] + 2)
        e['x_edges_cm'] = -90.0 + 4.0 * np.arange(XZ_COLS[0], XZ_COLS[1] + 2)
    return e


Z_KEPT_IDX = np.arange(Z_KEPT[0], Z_KEPT[1] + 1)
XZ_KEPT_IDX = np.array([iz * NXX + ix for iz in range(XZ_ROWS[0], XZ_ROWS[1] + 1)
                        for ix in range(XZ_COLS[0], XZ_COLS[1] + 1)])


def test_export_synthetic_artifacts_equal_this_modules_pooling(world):
    """export on two synthetic replicas (CLI exit 0): D5 and the 'xz' rule
    at the designed stops, every artifact array equal to this module's
    pooled value (M4, M5, M10, M13, M14, M15, M25, M28, M31 and D13; since
    P3a scatter and D the D4' values, P2), the replica arrays, the four
    variants of P3a and the CE reference; D4''s rule in the provenance;
    manifest last."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    reps = [truth(s)[0] for s in SEEDS]
    man = json.loads((out / 'manifest.json').read_text())
    files = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
    listed = man['files_sha256']
    for n, h in listed.items():
        assert sha256(out / n) == h
    # every file but the top-level manifest is listed, the artifacts' own
    # surrogate_*/manifest.json included (since ce74f36, REV-21a9fdd-01; N1)
    assert set(listed) == files - {'manifest.json'}
    assert {f'{d}/manifest.json' for d in man['artifacts']} <= set(listed)
    # 6 x (surrogate.npz, manifest.json), ce_reference.npz, its replica se,
    # variants.npz, export.json and one replica_<seed>.npz per replica
    assert len(listed) == 12 + 4 + len(SEEDS)
    assert man['E3'] is True and man['E6'] is True
    ex = json.loads((out / 'export.json').read_text())
    hcr = ex['tool_record']['head_copy']                # REV-21a9fdd-02
    assert hcr['running_sha256'] == sha256(TOOL) == ex['tool_record']['sha256']
    assert hcr['equal'] is (hcr['head_sha256'] == hcr['running_sha256'])
    tz, txz = ex['truncation']['z'], ex['truncation']['xz']
    assert (tz['k0'], tz['k1']) == Z_KEPT and tz['fission_slices'] == [24, 55]
    assert (tz['z_lo_cm'], tz['z_hi_cm']) == (-80.0 + 2 * Z_KEPT[0], -80.0 + 2 * (Z_KEPT[1] + 1))
    assert (txz['iz0'], txz['iz1'], txz['ix0'], txz['ix1']) == (*XZ_ROWS, *XZ_COLS)
    assert txz['regions'] == XZ_KEPT_IDX.tolist()
    for s in STRUCTS:
        for key, kept, rec in (('Z', Z_KEPT_IDX, tz), ('XZ', XZ_KEPT_IDX, txz)):
            phi = np.mean([r[f'{key}/{s}/flux'] for r in reps], axis=0)
            want = 1.0 - phi[kept].sum(axis=0) / phi.sum(axis=0)
            assert np.allclose(rec['dropped_flux_fraction'][s], want, rtol=1e-13, atol=0)
    assert [a['dir'] for a in ex['artifacts']] == [f'surrogate_{l}_{s.lower()}' for l in ('z', 'xz')
                                                   for s in STRUCTS]
    for a in ex['artifacts']:
        lkey = 'Z' if a['layout'] == 'z' else 'XZ'
        kept = Z_KEPT_IDX if lkey == 'Z' else XZ_KEPT_IDX
        st = surrogate.read(out / a['dir'])
        assert st.sha256 == a['surrogate_sha256'] and a['E6']['pass'] is True
        assert (st.layout, st.group_structure) == (a['layout'], a['structure'])
        want = _expected_set(reps, lkey, a['structure'], kept)
        arrs = st.arrays()
        for k, w in want.items():
            assert k in arrs, (a['dir'], k)
            assert rel(arrs[k], w) <= 1e-15 if arrs[k].dtype != bool else \
                np.array_equal(arrs[k], w), (a['dir'], k, rel(arrs[k], w))
        assert set(arrs) == set(want), sorted(set(arrs) ^ set(want))
        if lkey == 'Z':
            assert bool(st.chi_fallback[CHI_ZERO_BOTH - Z_KEPT[0]])
            assert bool(st.chi_fallback[CHI_ZERO_FIRST - Z_KEPT[0]])
            assert np.array_equal(st.chi_prompt[CHI_ZERO_BOTH - Z_KEPT[0]],
                                  np.mean([r[f'G0/{a["structure"]}/chi_prompt'] for r in reps],
                                          axis=0))
            assert a['chi_fallback_per_replica'][1][CHI_ZERO_FIRST - Z_KEPT[0]] is False
        md = st.metadata()
        prov = md['provenance']
        assert md['model_fidelity'] == D13_MODEL and st.model_fidelity == D13_MODEL
        assert prov['generator'] == 'openmc.mgxs' and prov['seeds'] == list(SEEDS)
        assert prov['statepoint_sha256'] == [sha256(d / 'statepoint.40.h5') for d in runs]
        assert (prov['particles'], prov['batches'], prov['inactive']) == (20000, 40, 20)
        assert prov['build_record_sha256'] == sha256(world.br)
        assert prov['openmc_version'] == '0.16.1.dev-fake'
        assert prov['tallied_structure']['name'] == 'CASMO-8'
        assert prov['condensation']['structure'] == a['structure']
        assert len(md['approximations']) == 9
    var = load_npz(out / 'variants.npz')
    # P3a (Q13, Q14, Q34, P2): every layout and structure holds the four
    # variants with _std, pooled over the KEPT regions: the openmc.mgxs
    # scatter and D (P2's values, analog flux in the denominators), P2's
    # 'diffusion-coefficient' D and its D4' form; the artifact's scatter and
    # D are D4' (checked above), not the variants
    assert len(var) == 2 * len(STRUCTS) * 4 * 2
    for lkey, kept in (('Z', Z_KEPT_IDX), ('XZ', XZ_KEPT_IDX)):
        for s in STRUCTS:
            art = surrogate.read(out / f'surrogate_{lkey.lower()}_{s.lower()}')
            for field, vname in (('D_variant', 'D_diffusion_coefficient'),
                                 ('D_variant_tl', 'D_diffusion_coefficient_tl'),
                                 ('scatter_openmc_mgxs', 'scatter_openmc_mgxs'),
                                 ('D_openmc_mgxs', 'D_openmc_mgxs')):
                m, sd = _pooled(reps, f'{lkey}/{s}/{field}', kept)
                k = f'{lkey.lower()}__{s}__{vname}'
                assert var[k].shape == m.shape and var[k + '_std'].shape == sd.shape, k
                assert rel(var[k], m) <= 1e-15 and rel(var[k + '_std'], sd) <= 1e-15, k
                ref = art.scatter if field.startswith('scatter') else art.D
                assert rel(ref, m) > 1e-4, k                 # the record is not the variant (M29)
    for s, (rep, _) in zip(SEEDS, [truth(s) for s in SEEDS]):
        back = {k.replace('__', '/'): v for k, v in load_npz(out / f'replica_{s}.npz').items()}
        assert set(back) == set(rep) and all(same(back[k], rep[k]) for k in rep)
    # D4''s rule in the provenance and in export.json (Q32); the default phase P3
    for a in ex['artifacts']:
        prov = surrogate.read(out / a['dir']).metadata()['provenance']
        assert prov['mgxs']['estimators']['rule'] == D4P_RULE
        assert prov['mgxs']['estimators'] == ex['estimators']
    assert ex['estimators']['rule'] == D4P_RULE
    assert ex['phase'] == 'P3' and man['phase'] == 'P3'


def test_export_ce_reference_is_the_replica_mean(world):
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    reps = [truth(s)[0] for s in SEEDS]
    ce = load_npz(out / 'ce_reference.npz')
    for q in ('k_combined', 'leakage'):
        v = np.stack([r[f'CE/{q}'] for r in reps])
        assert np.allclose(ce[q], [v[:, 0].mean(), math.sqrt((v[:, 1] ** 2).sum()) / 2],
                           rtol=1e-15, atol=0)
        assert np.allclose(ce[q + '_replica_sd'], [np.std(v[:, 0], ddof=1)], rtol=1e-12)
    ent = np.stack([r['CE/entropy'] for r in reps])
    assert np.allclose(ce['entropy_active_mean'], ent[:, 20:].mean(axis=1), rtol=1e-15)
    fp, fps = _pooled(reps, 'Z/CASMO-8/fission_production')
    assert rel(ce['z_fission_production'], fp) <= 1e-15
    assert rel(ce['z_fission_production_unit_total'], fp / fp.sum()) <= 1e-15
    for s in STRUCTS:
        for q in ('flux', 'axial_current'):
            m, sd = _pooled(reps, f'Z/{s}/{q}')
            assert rel(ce[f'z_{q}__{s}'], m) <= 1e-15 and rel(ce[f'z_{q}__{s}_std'], sd) <= 1e-15
    for key in ('A', 'R1'):
        for q in ('flux', 'nu_fission'):
            m, sd = _pooled(reps, f'CE/{key}_{q}')
            assert rel(ce[f'{key}_{q}__CASMO-8'], m) <= 1e-15
    assert np.array_equal(ce['z_edges_cm'], -80.0 + 2.0 * np.arange(81))
    # the key set of the first pilot export (before ce74f36): the replica
    # standard errors live in their own file, ce_reference.npz is unchanged (S7)
    assert set(ce) == CE_REFERENCE_KEYS


# keys of ce_reference.npz (as in the pilot's first export, 21a9fdd) and of
# ce_reference_replica_se.npz (ce74f36; plus n_replicas)
CE_REFERENCE_KEYS = (
    {'k_combined_per_replica', 'leakage_per_replica', 'k_combined', 'leakage',
     'k_combined_replica_sd', 'leakage_replica_sd', 'entropy_per_batch', 'entropy_active_mean',
     'z_fission_production', 'z_fission_production_std', 'z_fission_production_unit_total',
     'z_edges_cm'}
    | {f'z_{q}__{s}{x}' for q in ('flux', 'axial_current') for s in STRUCTS for x in ('', '_std')}
    | {f'{k}_{q}__CASMO-8{x}' for k in ('A', 'R1') for q in ('flux', 'nu_fission')
       for x in ('', '_std')})
SE_KEYS = ({'k_combined', 'leakage', 'entropy_active_mean', 'z_fission_production',
            'z_fission_production_unit_total'}
           | {f'z_{q}__{s}' for q in ('flux', 'axial_current') for s in STRUCTS}
           | {f'{k}_{q}__CASMO-8' for k in ('A', 'R1') for q in ('flux', 'nu_fission')})
SE_SCALARS = ('k_combined', 'leakage', 'entropy_active_mean')


def _own_replica_values(rep, inactive=PILOT['inactive']) -> dict:
    """Per-replica value of each R6 quantity, keyed as the se file: k and
    the leakage the estimate (column 0, not the batch std), the entropy
    mean over the active batches, the CASMO-8 Z fission production and its
    shape normalized to this replica's own total, the Z flux and axial
    current of every structure, the A/R1 tallies."""
    fp = np.asarray(rep['Z/CASMO-8/fission_production'], dtype=float)
    v = {'k_combined': float(rep['CE/k_combined'][0]), 'leakage': float(rep['CE/leakage'][0]),
         'entropy_active_mean': float(np.mean(rep['CE/entropy'][inactive:])),
         'z_fission_production': fp, 'z_fission_production_unit_total': fp / fp.sum()}
    for s in STRUCTS:
        for q in ('flux', 'axial_current'):
            v[f'z_{q}__{s}'] = np.asarray(rep[f'Z/{s}/{q}'], dtype=float)
    for k in ('A', 'R1'):
        for q in ('flux', 'nu_fission'):
            v[f'{k}_{q}__CASMO-8'] = np.asarray(rep[f'CE/{k}_{q}'], dtype=float)
    return v


def test_export_replica_standard_errors(world):
    """REV-21a9fdd-03 (S1-S8): ce_reference_replica_se.npz of the two-replica
    export against |x1 - x2| / 2 (sample sd, ddof 1, over sqrt(2)) of this
    module's per-replica values; every key of SE_KEYS and no other besides
    n_replicas = 2; each a CE reference key, 0-d for k, the leakage and the
    entropy, else the CE array's shape; export.json's statistics block names
    the file and the keys. The alternatives the mutants compute differ here
    by far more than the tolerance: the batch-std column (S5), the entropy
    over every batch (S6), the unit total from the pooled total (S3)."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    reps = [truth(s)[0] for s in SEEDS]
    se = load_npz(out / 'ce_reference_replica_se.npz')
    ce = load_npz(out / 'ce_reference.npz')
    assert set(se) == SE_KEYS | {'n_replicas'}
    assert se['n_replicas'].shape == () and int(se['n_replicas']) == 2
    assert np.issubdtype(se['n_replicas'].dtype, np.integer)
    assert SE_KEYS <= set(ce)
    v1, v2 = (_own_replica_values(r) for r in reps)
    for k in SE_KEYS:
        want = np.abs(np.asarray(v1[k]) - np.asarray(v2[k])) / 2.0
        assert se[k].dtype == np.float64
        assert se[k].shape == (() if k in SE_SCALARS else ce[k].shape), k
        assert rel(se[k], want) <= 1e-10, (k, rel(se[k], want))
        assert float(np.max(np.abs(want))) > 0.0, k
    # the mutants' alternatives are far from it
    for q in ('k_combined', 'leakage'):
        assert float(se[q]) > 0.0 and reps[0][f'CE/{q}'][1] == reps[1][f'CE/{q}'][1]
    ent_all = [float(np.mean(r['CE/entropy'])) for r in reps]
    assert abs(abs(ent_all[0] - ent_all[1]) / 2 - float(se['entropy_active_mean'])) \
        > 1e-3 * float(se['entropy_active_mean'])
    fps = [v1['z_fission_production'], v2['z_fission_production']]
    pooled_total = np.abs(fps[0] - fps[1]) / 2 / np.mean([f.sum() for f in fps])
    assert rel(pooled_total, se['z_fission_production_unit_total']) > 1e-4
    st = json.loads((out / 'export.json').read_text())['statistics']
    rse = st['replica_standard_errors']
    assert rse['file'] == 'ce_reference_replica_se.npz' and rse['n_replicas'] == 2
    assert rse['keys'] == sorted(SE_KEYS)
    assert 'ddof 1' in rse['definition'] and 'sqrt(n)' in rse['definition']
    assert 'understate' in st['batch_std_limit'] and 'overstate' in st['batch_std_limit']


def test_export_one_replica_standard_errors_are_nan(world):
    """S4: a one-replica export (the pilot's case): every replica standard
    error is NaN (not 0), n_replicas 1, the same keys; the replica sd of k
    and the leakage in ce_reference.npz NaN too."""
    rc, out = _export(world, [_make_run(world.tmp, SEEDS[0])])
    assert rc == 0
    se = load_npz(out / 'ce_reference_replica_se.npz')
    assert set(se) == SE_KEYS | {'n_replicas'} and int(se['n_replicas']) == 1
    for k in SE_KEYS:
        assert se[k].size > 0 and np.all(np.isnan(se[k])), k
    ce = load_npz(out / 'ce_reference.npz')
    assert set(ce) == CE_REFERENCE_KEYS
    assert np.isnan(ce['k_combined_replica_sd']).all() and np.isnan(ce['leakage_replica_sd']).all()


def own_b1(reps, kept, sq):
    """B1 on the kept Z CASMO-8 slices for one scatter form (sq), pooled as
    in D12 over the replicas: per replica z = r / se, r = sigma_a +
    sum_g' scatter[g', g] - sigma_t, se in quadrature over the column; Z =
    sum_r z_r / sqrt(n); (max |Z|, number above z_crit(m), m)."""
    p = 'Z/CASMO-8/'
    zs = []
    for rep in reps:
        sa, st, sc = (rep[p + k][kept] for k in ('sigma_a', 'sigma_t', sq))
        r = sa + sc.sum(axis=1) - st
        se = np.sqrt(rep[p + 'sigma_a_std'][kept] ** 2 + (rep[p + sq + '_std'][kept] ** 2).sum(axis=1)
                     + rep[p + 'sigma_t_std'][kept] ** 2)
        zs.append(r / se)
    Z = sum(zs) / math.sqrt(len(zs))
    zc = _own_zcrit(Z.size)
    return float(np.max(np.abs(Z))), int(np.sum(np.abs(Z) > zc)), int(Z.size)


def own_reported(reps, k0, k1, record2, var2):
    """R4(a2), R4(b)' and R7' recomputed here from the replica arrays (k0,
    k1 the kept Z slices; record2 the pooled CASMO-2 Z artifact arrays,
    var2 the pooled CASMO-2 openmc.mgxs D and scatter): the face currents
    -sum_g J[k0] and sum_g J[k1 + 1], Delta rho_T and Delta rho_L =
    1e5 x / mean k; L_ax = -sum_g J[0] + sum_g J[Nz]; the absorption rate
    fraction outside the kept slices; R7''s fueled slices, x maxima,
    replica-spread relative se and the openmc.mgxs x maxima."""
    J = [r['Z/CASMO-8/axial_current'] for r in reps]
    kc = float(np.mean([r['CE/k_combined'][0] for r in reps]))
    bot = np.array([-float(j[k0].sum()) for j in J])
    top = np.array([float(j[k1 + 1].sum()) for j in J])
    ax = np.array([-float(j[0].sum()) + float(j[-1].sum()) for j in J])
    L = np.array([float(r['CE/leakage'][0]) for r in reps])
    rate = np.mean([r['Z/CASMO-2/sigma_a'] * r['Z/CASMO-2/sigma_a_flux'] for r in reps], axis=0)
    kept = list(range(k0, k1 + 1))
    out = {'faces': [k0, k1 + 1], 'J_out': [bot.mean(), top.mean()],
           'drho_T': 1e5 * (bot + top).mean() / kc,
           'abs_out': [1 - rate[kept, g].sum() / rate[:, g].sum() for g in range(2)],
           'L_ax': ax.mean(), 'L_rad': (L - ax).mean(), 'drho_L': 1e5 * (L - ax).mean() / kc}
    fp = np.mean([r['Z/CASMO-8/fission_production'] for r in reps], axis=0)
    fu = fp / fp.sum()
    slices = [k for k in range(len(fu)) if fu[k] >= FUELED]
    idx = np.array(slices) - k0
    out['fueled'] = slices
    for name, q in (('nu_sigma_f', 'nu_sigma_f'), ('sigma_a', 'sigma_a'), ('D', 'D'),
                    ('scatter[1,0]', 'scatter')):
        def pick(a):
            a = np.asarray(a)[idx]
            return a[:, 1, 0] if q == 'scatter' else a
        x = pick(record2[q + '_std']) / np.abs(pick(record2[q]))
        per = [pick(r[f'Z/CASMO-2/{q}'][k0:k1 + 1]) for r in reps]
        spread = np.abs(per[0] - per[1]) / 2 / np.abs((per[0] + per[1]) / 2)
        out[name] = {'x_max': float(np.max(x)), 'spread': float(np.max(spread))}
        if q in ('D', 'scatter'):
            out[name]['x_var'] = float(np.max(pick(var2[q + '_std']) / np.abs(pick(var2[q]))))
    return out


CHECK_RESULT_KEYS = {'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E7_prime', 'E8', 'E9', 'reported'}
REPORTED_KEYS = {'note', 'R4a2', 'R4b_prime', 'R7_prime', 'R4a_prime_dropped_flux_fraction'}


def test_check_on_the_synthetic_export_passes_without_openmc(world, monkeypatch):
    """check (CLI exit 0) with openmc and h5py unimportable: the verdict is
    exactly E1, E2, E3, E4, E6, E8 (P3a; E7 out, P10) and every one true;
    E4 far below its tolerances on both scatter forms, each with its own
    weighting flux (M3, M19, M20, M27, P11, Q16 would fail it); E5 m = kept
    slices x 8 and the Sidak value, max |Z| and the count for the D4'
    record and the openmc.mgxs variant equal this module's B1 (Q15); E7 the
    P2 formula, reported; E7' for B0 equal to the rational value (Q19);
    R4(a2), R4(b)', R7' and R4(a)' equal this module's numbers (Q23-Q27);
    the record's result and reported keys (Q33); the default phase P3."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['pass'] is True
    assert rec['verdicts'] == {k: True for k in VERDICT}
    assert list(rec['verdicts']) == list(VERDICT)
    res = rec['results']
    assert set(res) == CHECK_RESULT_KEYS and set(res['reported']) == REPORTED_KEYS
    for row in res['E4']['replicas']:
        assert max(row['max'].values()) <= 1e-14, row['max']
        assert set(row['max']) == {'a', 'a_openmc_mgxs', 'b', 'c', 'd'}
        assert all(row['pass'].values()) and set(row['pass']) == set(row['max'])
        for f in ('a', 'a_openmc_mgxs'):
            assert set(row[f]) == {f'{l}/{s}' for l in ('Z', 'XZ') for s in ('CASMO-4', 'CASMO-2')}
    reps = [truth(s)[0] for s in SEEDS]
    m = len(Z_KEPT_IDX) * 8
    e5 = res['E5']
    assert e5['m'] == m and e5['z_crit'] == pytest.approx(_own_zcrit(m), rel=1e-12)
    for got, sq in ((e5, 'scatter'), (e5['openmc_mgxs'], 'scatter_openmc_mgxs')):
        zmax, nab, mm = own_b1(reps, Z_KEPT_IDX, sq)
        assert got['m'] == mm and got['max_abs_Z'] == pytest.approx(zmax, rel=1e-10), sq
        assert got['n_above_z_crit'] == nab
    assert e5['max_abs_Z'] < 0.5 < e5['openmc_mgxs']['max_abs_Z']
    assert e5['reported'] is True and e5['replica_spread']['n_replicas'] == 2
    assert res['E7']['reported'] is True and res['E7']['within_P2_cap'] is True
    assert res['E7']['T3_h_worst'] == pytest.approx(5 * 5e4 * 150 / (20000 * 40 / 250.0) / 3600,
                                                    rel=1e-12)
    rt = {'inactive batches': 50.0, 'active batches': 200.0, 'total': 260.0}
    r_in, r_act, t0, T, _ = own_e7_prime(20000, 40, 20, rt, E7P_B0)
    e7p = res['E7_prime']
    assert e7p['budget'] == list(E7P_B0) and e7p['cap_s'] == E7P_CAP_S and e7p['reported'] is True
    assert e7p['T_s_worst'] == pytest.approx(float(T), rel=1e-12)
    assert e7p['within_cap'] is True and e7p['checkpoint_stop_for_owner'] is False
    for x in e7p['replicas']:
        assert x['r_in_per_s'] == pytest.approx(float(r_in), rel=1e-12)
        assert x['r_act_per_s'] == pytest.approx(float(r_act), rel=1e-12)
        assert x['t_0_s'] == pytest.approx(float(t0), rel=1e-12)
    assert res['E2']['seed_deck_refused'] is True and len(res['E3']['artifacts']) == 6
    # the addendum's values (reported)
    rp = res['reported']
    pooled2 = _expected_set(reps, 'Z', 'CASMO-2', Z_KEPT_IDX)
    var2 = {}
    for q in ('scatter', 'D'):
        var2[q], var2[q + '_std'] = _pooled(reps, f'Z/CASMO-2/{q}_openmc_mgxs', Z_KEPT_IDX)
    mine = own_reported(reps, Z_KEPT[0], Z_KEPT[1], pooled2, var2)
    r4a2 = rp['R4a2']
    assert r4a2['faces'] == mine['faces'] == [21, 58]
    assert np.allclose(r4a2['J_out_per_source'], mine['J_out'], rtol=1e-12, atol=0)
    assert r4a2['delta_rho_T_pcm'] == pytest.approx(mine['drho_T'], rel=1e-12)
    assert r4a2['reading'] == ('negligible' if mine['drho_T'] <= R4A2_PCM else 'stated')
    assert np.allclose(r4a2['absorption_fraction_outside']['per_group'], mine['abs_out'],
                       rtol=1e-12, atol=0)
    r4b = rp['R4b_prime']
    assert r4b['L_ax'] == pytest.approx(mine['L_ax'], rel=1e-12)
    assert r4b['L_rad'] == pytest.approx(mine['L_rad'], rel=1e-12)
    assert r4b['delta_rho_L_pcm'] == pytest.approx(mine['drho_L'], rel=1e-12)
    r7 = rp['R7_prime']
    assert r7['fueled_slices'] == mine['fueled'] and len(mine['fueled']) > 10
    for name, c in r7['coefficients'].items():
        assert c['x_max'] == pytest.approx(mine[name]['x_max'], rel=1e-12), name
        assert c['replica_spread_rel_se_max'] == pytest.approx(mine[name]['spread'], rel=1e-10)
        if 'x_var' in mine[name]:
            assert c['x_max_openmc_mgxs'] == pytest.approx(mine[name]['x_var'], rel=1e-12)
    tz = json.loads((out / 'export.json').read_text())['truncation']['z']
    r4a = rp['R4a_prime_dropped_flux_fraction']
    assert r4a['per_group'] == tz['dropped_flux_fraction']['CASMO-2'] and r4a['bound'] == 1e-3
    assert rec['tool_record']['head_copy']['running_sha256'] == sha256(TOOL)
    man = json.loads((world.tmp / 'check' / 'manifest.json').read_text())
    assert man['files_sha256'] == {'check.json': sha256(world.tmp / 'check' / 'check.json')}
    assert man['pass'] is True and man['verdicts'] == rec['verdicts']
    assert rec['phase'] == man['phase'] == 'P3'


def _mutate_sigma_t(rep, meta):
    rep['Z/CASMO-4/sigma_t'][40, 2] *= 1 + 1e-9


def _mutate_record_scatter(rep, meta):
    rep['XZ/CASMO-2/scatter'][900, 1, 0] *= 1 + 1e-9


def _mutate_variant_scatter(rep, meta):
    rep['Z/CASMO-4/scatter_openmc_mgxs'][40, 2, 1] *= 1 + 1e-9


@pytest.mark.parametrize('case,failing', [
    ('E4a', {'E4'}), ('E4a record', {'E4'}), ('E4a variant', {'E4'}), ('E4d', {'E4'}),
    ('E8', {'E8'}), ('E1', {'E1'}), ('E2', {'E2'})])
def test_check_gates_fail_with_exit_1(world, monkeypatch, case, failing):
    """Each verdict item on its own: a coarse rate off by 1e-9 (E4(a), both
    forms); a coarse scatter off by 1e-9 in the D4' record only or in the
    openmc.mgxs form only (E4(a) judges both forms, A6, Q16); chi sums of
    1 +- 3e-12 in the two replicas whose mean passes V3 (E4(d), judged per
    replica, M27); a peak RSS of 9e9 B (E8); a run on another executable
    whose record says the pins passed (E1); run directories whose
    geometry.xml is not F3.1's (E2)."""
    kw = {s: {} for s in SEEDS}
    if case == 'E4a':
        world.state['mutate'][SEEDS[0]] = [_mutate_sigma_t]
    elif case == 'E4a record':
        world.state['mutate'][SEEDS[1]] = [_mutate_record_scatter]
    elif case == 'E4a variant':
        world.state['mutate'][SEEDS[0]] = [_mutate_variant_scatter]
    elif case == 'E4d':
        world.state['chi_shift'].update({SEEDS[0]: 3e-12, SEEDS[1]: -3e-12})
    elif case == 'E8':
        kw[SEEDS[1]] = {'rss': 9.0e9}
    elif case == 'E1':
        got = dict(TM.PINS, executable_sha256='e' * 64)
        kw = {s: {'pins_got': got} for s in SEEDS}
    elif case == 'E2':           # both (export refuses replicas on different decks)
        kw = {s: {'geometry_suffix': b'<!-- edited -->\n'} for s in SEEDS}
    runs = [_make_run(world.tmp, s, **kw[s]) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 1 and rec['pass'] is False
    assert {k for k, v in rec['verdicts'].items() if not v} == failing
    assert set(rec['verdicts']) == set(VERDICT)
    rows = rec['results']['E4']['replicas']
    if case == 'E4d':
        assert all(r['pass']['d'] is False and r['pass']['a'] for r in rows)
    if case == 'E4a record':
        assert rows[1]['pass']['a'] is False and rows[1]['pass']['a_openmc_mgxs'] is True
        assert rows[0]['pass']['a'] is True
    if case == 'E4a variant':
        assert rows[0]['pass']['a_openmc_mgxs'] is False and rows[0]['pass']['a'] is True
        assert 1e-11 < rows[0]['max']['a_openmc_mgxs'] < 1e-8 and rows[0]['max']['a'] <= 1e-14


@pytest.mark.parametrize('case', ['E7 over 4 h', "E7' over the cap", 'checkpoint'])
def test_check_reports_e7_and_e7_prime_without_judging(world, monkeypatch, case):
    """E7 and E7' are reported, not judged (P3a, A5; P10): a replica whose
    active batches take 400 s (E7: 5.86 h over its 4 h cap; E7' for B0:
    T' = 26612.5 s over C = 19800 s) or a run of 3961 s (the checkpoint 5 x
    t_tot over C): check exits 0 with every verdict true, the readings in
    the record (the E7 gate case of P2, whose exit was 1)."""
    rt = {'E7 over 4 h': {'active batches': 400.0, 'total': 460.0},
          "E7' over the cap": {'active batches': 400.0, 'total': 460.0},
          'checkpoint': {'total': 3961.0}}[case]
    world.state['mutate'][SEEDS[1]] = [lambda rep, meta: meta['runtime'].update(rt)]
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['pass'] is True and rec['verdicts'] == {k: True for k in VERDICT}
    e7, e7p = rec['results']['E7'], rec['results']['E7_prime']
    if case == 'checkpoint':
        assert e7['within_P2_cap'] is True and e7p['checkpoint_stop_for_owner'] is True
        assert e7p['replicas'][1]['checkpoint']['n_times_t_tot_s'] == 5 * 3961.0
        return
    assert e7['within_P2_cap'] is False
    assert e7['T3_h_worst'] == pytest.approx(5 * 5e4 * 150 / (20000 * 40 / 450.0) / 3600,
                                             rel=1e-12)
    _, _, _, T, _ = own_e7_prime(20000, 40, 20, {'inactive batches': 50.0,
                                                  'active batches': 400.0, 'total': 460.0}, E7P_B0)
    assert float(T) == pytest.approx(26612.5, rel=1e-12)
    assert e7p['T_s_worst'] == pytest.approx(float(T), rel=1e-12) and e7p['within_cap'] is False
    assert e7p['replicas'][0]['within_cap'] is True and e7p['replicas'][1]['within_cap'] is False


def test_check_refuses_a_changed_export_with_exit_2(world, monkeypatch, capsys):
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    rc2, out2 = _export(world, runs, 'export2')
    assert rc == rc2 == 0
    with open(out / 'replica_2001.npz', 'ab') as f:
        f.write(b'\0')
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 2 and rec is None
    assert 'manifest mismatch' in capsys.readouterr().err
    # a run record changed after the export
    rec0 = json.loads((runs[0] / 'mgxs_run.json').read_text())
    rec0['host'] = 'elsewhere'
    write_json(runs[0] / 'mgxs_run.json', rec0)
    rc, rec = _check(out2, world.tmp / 'check2', monkeypatch=monkeypatch)
    assert rc == 2 and rec is None
    # an existing check directory is not overwritten
    (world.tmp / 'check3').mkdir()
    (world.tmp / 'check3' / 'x').write_text('x')
    rc, _ = _check(out2, world.tmp / 'check3', monkeypatch=monkeypatch)
    assert rc == 2
    capsys.readouterr()


def test_check_refuses_an_export_made_before_p3a(world, monkeypatch, capsys):
    """Q31: an export whose replica arrays hold no openmc.mgxs forms (a P2
    export: scatter and D were the openmc.mgxs values, no
    scatter_openmc_mgxs) is refused, exit 2 with the reason named, no
    check.json, even when its manifest is consistent; the same export
    with the P3a arrays passes."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    p3a_only = ('_openmc_mgxs', '__D_variant_tl', '__nu_scatter_rate', '__p1_')
    for seed in SEEDS:
        p = out / f'replica_{seed}.npz'
        arrs = load_npz(p)
        # P2's layout: scatter and D the openmc.mgxs values, no P3a array
        p2 = {k: v for k, v in arrs.items() if not any(x in k for x in p3a_only)}
        for k, v in arrs.items():
            if '_openmc_mgxs' in k:
                p2[k.replace('_openmc_mgxs', '')] = v
        assert len(p2) < len(arrs) and not any('openmc_mgxs' in k for k in p2)
        p.unlink()
        np.savez(p, **p2)
    _reseal(out)
    TM._verify_manifest(out)
    capsys.readouterr()
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    err = capsys.readouterr().err
    assert rc == 2 and rec is None
    assert 'before P3a' in err and 'replica_2001.npz' in err, err


@pytest.mark.parametrize('phase', list(PHASES))
def test_phase_labels_every_export_and_check_record(world, monkeypatch, phase):
    """--phase (Q29): export.json, the export manifest, check.json and the
    check manifest carry the phase given; the artifacts do not depend on
    it (their sha256 equal across phases)."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    out = world.tmp / f'export_{phase}'
    assert TM.main(['export', '--run-dir', *map(str, runs), '--out-dir', str(out),
                    '--build-record', str(world.br), '--phase', phase]) == 0
    ex = json.loads((out / 'export.json').read_text())
    assert ex['phase'] == json.loads((out / 'manifest.json').read_text())['phase'] == phase
    base = world.tmp / 'export_default'
    assert TM.main(['export', '--run-dir', *map(str, runs), '--out-dir', str(base),
                    '--build-record', str(world.br)]) == 0
    assert [a['surrogate_sha256'] for a in ex['artifacts']] == [
        a['surrogate_sha256'] for a in json.loads((base / 'export.json').read_text())['artifacts']]
    monkeypatch.setitem(sys.modules, 'openmc', None)
    chk = world.tmp / f'check_{phase}'
    assert TM.main(['check', '--export-dir', str(out), '--out-dir', str(chk),
                    '--phase', phase]) == 0
    rec = json.loads((chk / 'check.json').read_text())
    assert rec['phase'] == json.loads((chk / 'manifest.json').read_text())['phase'] == phase


def test_phase_and_budget_refusals_exit_2(world, monkeypatch, capsys):
    """An unknown phase is a usage error (exit 2) on every subcommand and a
    ValueError in the API; a malformed --budget exits 2 before anything is
    written (no check directory); a valid one is recorded and used."""
    for argv in (['generate', '--deck-dir', 'd', '--out-dir', 'o', '--seed', '1', '--particles',
                  '1', '--batches', '2', '--inactive', '1', '--phase', 'P4'],
                 ['export', '--run-dir', 'r', '--out-dir', 'o', '--build-record', 'b',
                  '--phase', 'p3'],
                 ['check', '--export-dir', 'e', '--out-dir', 'o', '--phase', 'P2a']):
        with pytest.raises(SystemExit) as exc:
            TM.main(argv)
        assert exc.value.code == 2, argv
    for fn, args in ((TM.export, ([], world.tmp / 'x', world.br)),
                     (TM.check, (world.tmp, world.tmp / 'y'))):
        with pytest.raises(ValueError, match='unknown phase'):
            fn(*args, phase='P4')
    assert not (world.tmp / 'x').exists() and not (world.tmp / 'y').exists()
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    monkeypatch.setitem(sys.modules, 'openmc', None)
    for bad in ('5,50000,50', '5,50000,50,0', '5,5e4,50,100'):
        chk = world.tmp / f'check_{bad.replace(",", "_")}'
        assert TM.main(['check', '--export-dir', str(out), '--out-dir', str(chk),
                        '--budget', bad]) == 2
        assert not chk.exists()
        assert '--budget' in capsys.readouterr().err
    chk = world.tmp / 'check_b6'
    assert TM.main(['check', '--export-dir', str(out), '--out-dir', str(chk),
                    '--budget', '10,25000,50,100']) == 0
    e7p = json.loads((chk / 'check.json').read_text())['results']['E7_prime']
    rt = {'inactive batches': 50.0, 'active batches': 200.0, 'total': 260.0}
    T = own_e7_prime(20000, 40, 20, rt, (10, 25000, 50, 100))[3]
    assert e7p['budget'] == [10, 25000, 50, 100]
    assert e7p['T_s_worst'] == pytest.approx(float(T), rel=1e-12)


def _manifest_tree(base: Path) -> Path:
    """A directory as _manifest sees one: two top-level files and two
    artifact directories, each with its own manifest.json and a data file:
    art/ and surrogate_z_casmo-2/, named like the export's (V33)."""
    d = base / 'out'
    d.mkdir(parents=True)
    (d / 'a.txt').write_text('a\n')
    (d / 'b.npz').write_bytes(b'\x00b')
    for a in ('art', 'surrogate_z_casmo-2'):
        (d / a).mkdir()
        (d / a / 'manifest.json').write_text('{"kind": "artifact"}\n')
        (d / a / 'surrogate.npz').write_bytes(b'\x01npz')
    return d


def test_manifest_lists_every_file_but_the_top_level_manifest(tmp_path):
    """REV-21a9fdd-01 (N1, N3): _manifest lists every file below the
    directory with its sha256, a nested art/manifest.json included, and
    leaves out the top-level manifest.json only, by its relative path: a
    stale one already there (as never in export or check, which write
    into fresh directories) is not listed; the extra keys are kept."""
    d = _manifest_tree(tmp_path)
    (d / 'manifest.json').write_text('{"stale": true}\n')
    TM._manifest(d, 'k', {'x': 1})
    man = json.loads((d / 'manifest.json').read_text())
    want = {n: sha256(d / n) for n in ('a.txt', 'b.npz', 'art/manifest.json', 'art/surrogate.npz',
                                       'surrogate_z_casmo-2/manifest.json',
                                       'surrogate_z_casmo-2/surrogate.npz')}
    assert man['files_sha256'] == want
    # the phase label: P3 by default since P3a (P2 before), or the one given
    assert (man['kind'], man['x'], man['tool'], man['task'], man['phase']) == (
        'k', 1, 'tools/mgxs_surrogate.py', 'TASK-20261015-01', 'P3')
    assert TM._verify_manifest(d)['files_sha256'] == want
    (d / 'manifest.json').unlink()
    TM._manifest(d, 'k', {}, phase='P3a')
    assert json.loads((d / 'manifest.json').read_text())['phase'] == 'P3a'


@pytest.mark.parametrize('what,needle', [
    ('nested manifest changed', "changed ['art/manifest.json']"),
    ('file changed', "changed ['b.npz']"),
    ('unlisted top-level file', "unlisted ['extra.txt']"),
    ('unlisted nested manifest', "unlisted ['sub/manifest.json']"),
    ('unlisted manifest-named file', "unlisted ['old_manifest.json']"),
    ('unlisted file in an artifact', "unlisted ['art/notes.txt']"),
    ('unlisted file in a surrogate_* artifact', "unlisted ['surrogate_z_casmo-2/notes.txt']"),
    ('missing listed file', "missing ['a.txt']"),
    ('missing nested manifest', "missing ['art/manifest.json']")])
def test_verify_manifest_refuses_changed_unlisted_and_missing_files(tmp_path, what, needle):
    """REV-21a9fdd-01, REV-e248f33-02 V1 and REV-5b78b99-02 V33 (N2, N4,
    N5, N6): only the top-level manifest.json is exempt; a changed file (a
    nested manifest included), an unlisted file (a nested manifest.json, a
    top-level file, a name ending in manifest.json, a file inside an
    artifact directory, a surrogate_* one included) or a missing listed
    file is refused and named; the intact directory passes."""
    d = _manifest_tree(tmp_path)
    TM._manifest(d, 'k', {})
    TM._verify_manifest(d)
    if what == 'nested manifest changed':
        (d / 'art' / 'manifest.json').write_text('{"kind": "artifact", "note": "edited"}\n')
    elif what == 'file changed':
        (d / 'b.npz').write_bytes(b'\x00c')
    elif what == 'unlisted top-level file':
        (d / 'extra.txt').write_text('x')
    elif what == 'unlisted nested manifest':
        (d / 'sub').mkdir()
        (d / 'sub' / 'manifest.json').write_text('{}')
    elif what == 'unlisted manifest-named file':
        (d / 'old_manifest.json').write_text('{}')
    elif what == 'unlisted file in an artifact':
        (d / 'art' / 'notes.txt').write_text('x')
    elif what == 'unlisted file in a surrogate_* artifact':
        (d / 'surrogate_z_casmo-2' / 'notes.txt').write_text('x')
    elif what == 'missing listed file':
        (d / 'a.txt').unlink()
    else:
        (d / 'art' / 'manifest.json').unlink()
    with pytest.raises(ValueError, match='manifest mismatch') as exc:
        TM._verify_manifest(d)
    assert needle in str(exc.value), str(exc.value)


def _reseal(d: Path) -> None:
    """Rewrite d's manifest.json over d's present files (every file but the
    top-level manifest), keeping its other keys: a consistent export."""
    man = json.loads((d / 'manifest.json').read_text())
    man['files_sha256'] = {p.relative_to(d).as_posix(): sha256(p) for p in sorted(d.rglob('*'))
                           if p.is_file() and p.relative_to(d).as_posix() != 'manifest.json'}
    write_json(d / 'manifest.json', man)


@pytest.mark.parametrize('what,needle', [
    ('nested manifest changed', "changed ['surrogate_z_casmo-2/manifest.json']"),
    ('unlisted nested manifest', "unlisted ['sub/manifest.json']"),
    ('unlisted top-level file', "unlisted ['extra.txt']"),
    ('unlisted file in an artifact', "unlisted ['surrogate_z_casmo-2/notes.txt']"),
    ('unlisted files in every artifact', None),
    ('missing listed file', "missing ['variants.npz']"),
    ('missing nested manifest', "missing ['surrogate_xz_casmo-4/manifest.json']")])
def test_check_refuses_a_tampered_export_with_exit_2(world, monkeypatch, capsys, what, needle):
    """The verifier's tampers of r1 (REV-21a9fdd-01), V1 and V33
    (REV-5b78b99-02) at the CLI: an added key in an artifact's own
    manifest.json (surrogate.read still accepts it, so only the export
    manifest can refuse it), an unlisted sub/manifest.json, top-level file
    or file inside an artifact (surrogate_z_casmo-2/notes.txt, the
    artifact still reads; or one in each of the six, so that no subset of
    the surrogate_* directories is exempt), a missing listed file: check
    exits 2, writes no check.json and names the file."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    if what == 'nested manifest changed':
        p = out / 'surrogate_z_casmo-2' / 'manifest.json'
        man = json.loads(p.read_text())
        man['note'] = 'edited'
        p.write_text(json.dumps(man, indent=1, sort_keys=True))
        surrogate.read(out / 'surrogate_z_casmo-2')          # the artifact still reads
    elif what == 'unlisted nested manifest':
        (out / 'sub').mkdir()
        (out / 'sub' / 'manifest.json').write_text('{}')
    elif what == 'unlisted top-level file':
        (out / 'extra.txt').write_text('x')
    elif what == 'unlisted file in an artifact':
        (out / 'surrogate_z_casmo-2' / 'notes.txt').write_text('x')
        surrogate.read(out / 'surrogate_z_casmo-2')          # the artifact still reads
    elif what == 'unlisted files in every artifact':
        arts = sorted(p.name for p in out.glob('surrogate_*') if p.is_dir())
        assert len(arts) == 2 * len(STRUCTS)
        for a in arts:
            (out / a / 'notes.txt').write_text('x')
        needle = f"unlisted {[f'{a}/notes.txt' for a in arts]}"
    elif what == 'missing listed file':
        (out / 'variants.npz').unlink()
    else:
        (out / 'surrogate_xz_casmo-4' / 'manifest.json').unlink()
    capsys.readouterr()
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    err = capsys.readouterr().err
    assert rc == 2 and rec is None and not (world.tmp / 'check' / 'manifest.json').exists()
    assert 'manifest mismatch' in err and needle in err, err


@pytest.mark.parametrize('what', ['five artifacts', 'artifact sha256'])
def test_check_e3_counts_six_artifacts(world, monkeypatch, what):
    """V14 (REV-e248f33-02): E3 needs all six artifacts (two layouts x
    three structures) and each one's sha256 equal to export.json's. A
    consistent export (manifest resealed) that names five artifacts, or one
    whose recorded sha256 of an artifact differs: check exits 1 with E3 the
    only failing verdict."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    ex = json.loads((out / 'export.json').read_text())
    if what == 'five artifacts':
        ex['artifacts'] = [a for a in ex['artifacts'] if a['dir'] != 'surrogate_xz_casmo-2']
        shutil.rmtree(out / 'surrogate_xz_casmo-2')
    else:
        ex['artifacts'][2]['surrogate_sha256'] = '0' * 64
    write_json(out / 'export.json', ex)
    _reseal(out)
    TM._verify_manifest(out)
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 1 and rec['pass'] is False
    assert {k for k, v in rec['verdicts'].items() if not v} == {'E3'}
    assert len(rec['results']['E3']['artifacts']) == (5 if what == 'five artifacts' else 6)


@pytest.mark.parametrize('what', ['seed repeats', 'out dir not empty', 'build record',
                                  'returncode', 'pins failed', 'tallies differ', 'budget differs',
                                  'statepoint changed', 'run_info changed', 'other build',
                                  'deck differs'])
def test_export_refusals_exit_2(world, capsys, what):
    """Replica seeds repeat, a non-empty output directory, an unpinned build
    record, a failed run, failed pins, replicas with other tallies or
    budgets, a state point or run_info.json changed after the run, replicas
    on different builds or decks: exit 2, no manifest."""
    kw = [{}, {}]
    seeds = list(SEEDS)
    if what == 'seed repeats':
        seeds = [SEEDS[0], SEEDS[0]]
    elif what == 'returncode':
        kw[1] = {'returncode': 1}
    elif what == 'pins failed':
        kw[1] = {'pins_pass': False}
    elif what == 'tallies differ':
        kw[1] = {'spec_over': {'tallies': {'2': {'name': 'other'}}}}
    elif what == 'budget differs':
        kw[1] = {'budget': {'particles': 30000}}
    elif what == 'other build':
        kw[1] = {'pins_got': dict(TM.PINS, libopenmc_sha256='1' * 64)}
    elif what == 'deck differs':
        kw[1] = {'geometry_suffix': b'<!-- edited -->\n'}
    runs = []
    for i, (s, k) in enumerate(zip(seeds, kw)):
        runs.append(_make_run(world.tmp / f'r{i}', s, **k))
    if what == 'statepoint changed':
        (runs[1] / 'statepoint.40.h5').write_bytes(b'changed\n')
    if what == 'run_info changed':
        info = json.loads((runs[1] / 'run_info.json').read_text())
        info['note'] = 'edited'
        write_json(runs[1] / 'run_info.json', info)
    if what == 'out dir not empty':
        (world.tmp / 'export').mkdir()
        (world.tmp / 'export' / 'old.txt').write_text('old')
    br = world.br
    if what == 'build record':
        br = world.tmp / 'other_build_record.json'
        write_json(br, {'other': True})
    out = world.tmp / 'export'
    rc = TM.main(['export', '--run-dir', *map(str, runs), '--out-dir', str(out),
                  '--build-record', str(br)])
    assert rc == 2
    assert not (out / 'manifest.json').exists()
    capsys.readouterr()


def test_roundtrip_check_is_bitwise(world):
    """M26: roundtrip_check compares every array bitwise: one entry of D
    moved by one ulp is named (allclose would pass it); a provenance change
    alone shows as metadata; the unchanged set passes."""
    import dataclasses
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    d = out / 'surrogate_z_casmo-2'
    st = surrogate.read(d)
    ok = TM.roundtrip_check(st, d)
    assert ok['pass'] is True and ok['unequal'] == [] and ok['metadata_equal'] is True
    D = np.array(st.D, copy=True)
    D[3, 1] = np.nextafter(D[3, 1], np.inf)
    moved = dataclasses.replace(st, D=D)
    rt = TM.roundtrip_check(moved, d)
    assert rt['unequal'] == ['D'] and rt['pass'] is False and rt['sha256_equal'] is False
    prov = dict(surrogate._thaw(st.provenance), host='elsewhere')
    rt2 = TM.roundtrip_check(dataclasses.replace(st, provenance=prov), d)
    assert rt2['unequal'] == [] and rt2['metadata_equal'] is False and rt2['pass'] is False


# ================================================================== 4. run, preflight, generate

RUN_INPUTS = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml')


def _build_record_ok():
    return {'sha256': {'prefix_bin': TM.PINS['executable_sha256'],
                       'prefix_lib': TM.PINS['libopenmc_sha256']},
            'branch_head': TM.PINS['commit_hash_printed']}


def _run_harness(tmp, monkeypatch, *, binary=None, xs_sha=None, omp='12', pf_pass=True,
                 exe='/opt/fake/openmc-p7b/bin/openmc', br_content=None, patch_br=True,
                 mutate=None, run_raises=None, extra=(), tm=None, probe=None,
                 prov_raises=None, pf_raises=None):
    """run with stubs: what B.binary_provenance would report (executable,
    libopenmc, printed commit), the cross-section index, the preflight and
    tools/tfm_b.py run itself (counted; it writes a run_info.json). tm is
    the tool module (default the running tool; P3b: also P3a's blob, for
    test_a7_p3b_p7b2_run_is_p3as); probe, a dict, receives what tfm_b's
    platform and the SIGTERM handler were during the run ('platform',
    'sigterm') and the calls of the cluster preflight ('cluster_preflight';
    a P3b tool's, which a p7b2 run never makes). prov_raises and pf_raises
    are raised by the binary_provenance and preflight stubs (P3b round 1:
    the interrupted p7b2 run)."""
    tm = TM if tm is None else tm
    d = tmp / 'run'
    d.mkdir(parents=True)
    for n in RUN_INPUTS:
        (d / n).write_text(f'<{n[:-4]}/>\n')
    write_json(d / 'mgxs_spec.json', {'inputs_sha256': {n: sha256(d / n) for n in RUN_INPUTS},
                                      'budget': dict(PILOT)})
    if mutate:
        mutate(d)
    br = tmp / 'build_record.json'
    write_json(br, br_content or _build_record_ok())
    if patch_br:
        monkeypatch.setitem(tm.PINS, 'build_record_sha256', sha256(br))
    b = {'path': exe, 'sha256': tm.PINS['executable_sha256'],
         'libopenmc': {'sha256': tm.PINS['libopenmc_sha256']},
         'commit_hash_printed': tm.PINS['commit_hash_printed']}
    b.update(binary or {})
    calls = {'preflight': 0, 'run': 0}
    monkeypatch.setenv('OMP_NUM_THREADS', omp)
    def prov(x):
        if prov_raises is not None:
            raise prov_raises
        return copy.deepcopy(b)
    monkeypatch.setattr(tm.B, 'binary_provenance', prov)
    monkeypatch.setattr(tm.P, 'cross_section_library', lambda path, run_dir=None: {
        'path': '/opt/fake/cross_sections.xml', 'resolved': '/opt/fake/cross_sections.xml',
        'sha256': xs_sha or tm.PINS['cross_sections_sha256']})

    def pf(*a, **k):
        calls['preflight'] += 1
        if pf_raises is not None:
            raise pf_raises
        return {'pass': pf_pass, 'ci_job': False}
    monkeypatch.setattr(tm, 'preflight', pf)
    if probe is not None and hasattr(tm, 'cluster_preflight'):
        probe['cluster_preflight'] = 0

        def cpf(*a, **k):
            probe['cluster_preflight'] += 1
            return {'pass': pf_pass, 'ci_job': False, 'waited_s': 0.0, 'load1': 0.0,
                    'own_blocking': {}}
        monkeypatch.setattr(tm, 'cluster_preflight', cpf)

    def fake_b_run(run_dir, binary_path, xs_path):
        calls['run'] += 1
        if probe is not None:
            probe['platform'] = tm.B.platform
            probe['sigterm'] = signal.getsignal(signal.SIGTERM)
        write_json(Path(run_dir) / 'run_info.json', {'tool': 'tfm_b run', 'returncode': 0})
        if run_raises is not None:
            raise run_raises
    monkeypatch.setattr(tm.B, 'run', fake_b_run)
    rc = tm.main(['run', '--run-dir', str(d), '--openmc-binary', exe, '--build-record', str(br),
                  '--preflight-wait-s', '0', *extra])
    rec = json.loads((d / 'mgxs_run.json').read_text()) if (d / 'mgxs_run.json').is_file() else None
    return rc, calls, rec, sorted(d.glob('refused-*.json')), d


def test_run_on_the_build_of_record(tmp_path, monkeypatch, capsys):
    """E1 (stubs): the pinned executable, library, commit, cross sections
    and build record with 12 threads pass; the preflight runs once, then
    tools/tfm_b.py run once; mgxs_run.json records the pins, the threads,
    the run_info sha256 and the peak child RSS."""
    rc, calls, rec, refused, d = _run_harness(tmp_path, monkeypatch)
    assert rc == 0 and calls == {'preflight': 1, 'run': 1} and refused == []
    assert rec['pins']['pass'] is True and rec['pins']['unequal'] == []
    assert rec['OMP_NUM_THREADS'] == '12' and rec['error'] is None
    assert rec['run_info_sha256'] == sha256(d / 'run_info.json')
    assert isinstance(rec['peak_rss_children_bytes'], int) and rec['peak_rss_children_bytes'] >= 0
    assert rec['inputs_sha256'] == {n: sha256(d / n) for n in RUN_INPUTS}
    assert rec['preflight']['pass'] is True
    capsys.readouterr()


@pytest.mark.parametrize('what', ['executable', 'libopenmc', 'commit', 'cross sections',
                                  'build record', 'build record entries', 'threads',
                                  'changed inputs'])
def test_run_refuses_another_build_or_threads(tmp_path, monkeypatch, capsys, what):
    """E1 (stubs) and M16: another executable, libopenmc, printed commit,
    cross-section file, build record (or one naming another build), threads
    other than 12, or inputs that differ from the spec: exit 2 before the
    preflight and the run, a refusal record, no run record."""
    kw = {'executable': {'binary': {'sha256': 'e' * 64}},
          'libopenmc': {'binary': {'libopenmc': {'sha256': '1' * 64}}},
          'commit': {'binary': {'commit_hash_printed': '0' * 40}},
          'cross sections': {'xs_sha': 'f' * 64},
          'build record': {'patch_br': False},
          'build record entries': {'br_content': dict(_build_record_ok(), branch_head='d' * 40)},
          'threads': {'omp': '6'},
          'changed inputs': {'mutate': lambda d: (d / 'tallies.xml').write_text('<other/>\n')}}[what]
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch, **kw)
    assert rc == 2 and calls == {'preflight': 0, 'run': 0} and rec is None
    assert len(refused) == 1
    r = json.loads(refused[0].read_text())
    assert 'refused' in r and r['refused']
    if what not in ('threads', 'changed inputs'):
        assert r['pins']['pass'] is False
    capsys.readouterr()


def test_run_refuses_a_relative_executable(tmp_path, monkeypatch, capsys):
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch, exe='openmc')
    assert rc == 2 and calls == {'preflight': 0, 'run': 0} and rec is None
    assert 'full path' in capsys.readouterr().err


def test_run_preflight_not_clear(tmp_path, monkeypatch, capsys):
    """The preflight not clear: exit 2 (the tool's code for every refusal),
    a refusal record, no OpenMC run."""
    rc, calls, rec, refused, _ = _run_harness(tmp_path, monkeypatch, pf_pass=False)
    assert rc == 2 and calls == {'preflight': 1, 'run': 0} and rec is None
    assert json.loads(refused[0].read_text())['refused'] == 'preflight not clear'
    capsys.readouterr()


def test_run_failure_is_recorded_then_exit_2(tmp_path, monkeypatch, capsys):
    rc, calls, rec, refused, d = _run_harness(tmp_path, monkeypatch,
                                              run_raises=RuntimeError('OpenMC exited with 1'))
    assert rc == 2 and calls == {'preflight': 1, 'run': 1}
    assert rec['error'] == 'RuntimeError: OpenMC exited with 1'
    assert rec['run_info_sha256'] == sha256(d / 'run_info.json')
    capsys.readouterr()


class _Clock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def _snaps(*states):
    """Snapshot stand-ins: (load, openmc processes, Runner.Worker) per poll;
    the last state repeats."""
    seq = list(states)

    def snap():
        load, om, rw = seq.pop(0) if len(seq) > 1 else seq[0]
        return {'checked': 't', 'runner_workers': rw, 'openmc_processes': om,
                'loadavg': [load, 0.0, 0.0], 'host': 'h'}
    return snap


@pytest.mark.parametrize('states,ok,polls', [
    ([(1.99, 0, 0)], True, 1),
    ([(2.0, 0, 0)], False, 5),                 # load 2 is not < 2 (M17)
    ([(3.0, 0, 0), (1.5, 0, 0)], True, 2),
    ([(0.5, 1, 0)], False, 5),                 # an openmc process (M17)
    ([(0.5, 0, 1)], False, 1),                 # a CI job: no waiting
    ([(0.5, 1, 0), (0.5, 0, 0)], True, 2),
    # V24: a CI job together with what is waited for (load, openmc) is not
    # waited through; refused at the poll that sees it
    ([(3.0, 0, 1)], False, 1),
    ([(0.5, 1, 1)], False, 1),
    ([(3.0, 0, 0), (3.0, 0, 1), (1.0, 0, 0)], False, 2)])
def test_preflight_rule(states, ok, polls):
    """F4.2: no Runner.Worker, 1-minute load < 2, no openmc process; polled
    every poll_s up to wait_s (60 s / 15 s: 5 polls), a CI job ends it at
    once even while the load or an openmc process would be waited for
    (section 8.4: a CI job on the host is not waited for; V24)."""
    clk = _Clock()
    rec = TM.preflight(wait_s=60.0, poll_s=15.0, snapshot=_snaps(*states), sleep=clk.sleep,
                       clock=clk)
    assert rec['pass'] is ok and rec['n_polls'] == polls
    assert rec['ci_job'] is (states[min(polls, len(states)) - 1][2] > 0)   # the last poll's
    assert clk.sleeps == [15.0] * (polls - 1)


def test_preflight_snapshot_reads_the_process_table():
    s = TM._snapshot()
    assert set(s) >= {'runner_workers', 'openmc_processes', 'loadavg', 'host'}
    assert len(s['loadavg']) == 3 and s['runner_workers'] >= 0


class _FakeTallies(list):
    def __init__(self, items, fail=False):
        super().__init__(items)
        self.fail = fail

    def export_to_xml(self, path):
        if self.fail:
            raise RuntimeError('tallies.xml could not be written')
        Path(path).write_text('<tallies synthetic="1"/>\n')


def _fake_libs():
    libs = {}
    for key, dtype, types_, corr in TM.LIBRARIES:
        lib = types.SimpleNamespace(domains=[types.SimpleNamespace(id=1)] if dtype == 'universe'
                                    else [types.SimpleNamespace(id=i) for i in (3, 7)]
                                    if dtype == 'material' else [object()])
        libs[key] = lib
    return libs


def _generate_harness(monkeypatch, fake_openmc, *, fail=False, second=None):
    t1 = _FakeTallies([FakeTally(1, 'a', ['flux'], [EnergyFilter(8, bins=(1.0, 2.0))])], fail)
    builds = [t1, second if second is not None else t1]
    calls = {'n': 0}

    def bl(geometry, spec_libs=None):
        t = builds[min(calls['n'], 1)]
        calls['n'] += 1
        return _fake_libs(), {}, t
    monkeypatch.setattr(TM, 'build_libraries', bl)
    monkeypatch.setattr(TM, '_geometry', lambda d: types.SimpleNamespace(
        root_universe=types.SimpleNamespace(id=1)))
    fake_openmc.Materials = types.SimpleNamespace(from_xml=lambda p: [1, 2, 3])
    return calls


def test_generate_writes_the_run_directory_and_the_spec_last(tmp_path, monkeypatch, fake_openmc):
    """E2 with a fake openmc: geometry.xml and materials.xml copied byte for
    byte (F3.1 sha256), settings.xml by write_settings, tallies.xml, and
    mgxs_spec.json with the deck values overridden, the inputs' sha256 and
    the tally table; two library builds compared."""
    calls = _generate_harness(monkeypatch, fake_openmc)
    out = tmp_path / 'run'
    rc = TM.main(['generate', '--deck-dir', str(TRIGA), '--out-dir', str(out), '--seed', '2001',
                  '--particles', '20000', '--batches', '40', '--inactive', '20'])
    assert rc == 0 and calls['n'] == 2
    for n in ('geometry.xml', 'materials.xml'):
        assert sha256(out / n) == sha256(TRIGA / n) == TM.KNOWN_DECKS['TRIGA-OpenMC_v0'][n]
    spec = json.loads((out / 'mgxs_spec.json').read_text())
    assert spec['budget'] == {'particles': 20000, 'batches': 40, 'inactive': 20, 'seed': 2001}
    assert spec['deck_settings_overridden'] == {'particles': '10000', 'batches': '150',
                                                'inactive': '50'}
    assert spec['inputs_sha256'] == {n: sha256(out / n) for n in RUN_INPUTS}
    assert spec['deck_files_sha256'] == {n: sha256(TRIGA / n) for n in DECK_PREFIX}
    assert spec['n_tallies'] == 1 and spec['tallies']['1']['scores'] == ['flux']
    assert [x['key'] for x in spec['libraries']] == ['Z', 'XZ', 'G0', 'M']
    assert spec['materials']['in_materials_xml'] == 3 and spec['materials']['in_geometry'] == 2
    root = ET.parse(out / 'settings.xml').getroot()
    assert root.findtext('seed') == '2001' and root.findtext('particles') == '20000'


def test_generate_refuses_before_writing(tmp_path, monkeypatch, fake_openmc, capsys):
    """E2 and M18: a deck that sets <seed> is refused before anything is
    written; so are bad budgets; existing outputs are not overwritten."""
    _generate_harness(monkeypatch, fake_openmc)
    deck = tmp_path / 'deck'
    deck.mkdir()
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(TRIGA / n, deck / n)
    text = (TRIGA / 'settings.xml').read_text().replace('<inactive>50</inactive>',
                                                       '<inactive>50</inactive>\n  <seed>7</seed>')
    (deck / 'settings.xml').write_text(text)
    out = tmp_path / 'run'
    rc = TM.main(['generate', '--deck-dir', str(deck), '--out-dir', str(out), '--seed', '1',
                  '--particles', '100', '--batches', '10', '--inactive', '5'])
    assert rc == 2 and not out.exists()
    assert '<seed>' in capsys.readouterr().err
    for args in (['0', '10', '5'], ['100', '10', '10'], ['100', '10', '-1'], ['100', '0', '0']):
        rc = TM.main(['generate', '--deck-dir', str(TRIGA), '--out-dir', str(out), '--seed', '1',
                      '--particles', args[0], '--batches', args[1], '--inactive', args[2]])
        assert rc == 2 and not out.exists(), args
    with pytest.raises(ValueError):
        TM.generate(TRIGA, out, 1, 100.0, 10, 5)            # not an integer
    out.mkdir()
    (out / 'settings.xml').write_text('<settings/>')
    rc = TM.main(['generate', '--deck-dir', str(TRIGA), '--out-dir', str(out), '--seed', '1',
                  '--particles', '100', '--batches', '10', '--inactive', '5'])
    assert rc == 2 and (out / 'settings.xml').read_text() == '<settings/>'
    assert not (out / 'mgxs_spec.json').exists()
    capsys.readouterr()


def test_generate_spec_is_written_after_the_tallies(tmp_path, monkeypatch, fake_openmc):
    """M6: when tallies.xml cannot be written, no mgxs_spec.json exists
    (the spec is the completion marker, written last)."""
    _generate_harness(monkeypatch, fake_openmc, fail=True)
    out = tmp_path / 'run'
    with pytest.raises(RuntimeError, match='tallies.xml'):
        TM.generate(TRIGA, out, 2001, 20000, 40, 20)
    assert not (out / 'mgxs_spec.json').exists()
    assert not list(out.glob('mgxs_spec.json*'))


def test_generate_refuses_nondeterministic_libraries(tmp_path, monkeypatch, fake_openmc):
    other = _FakeTallies([FakeTally(2, 'a', ['flux'], [EnergyFilter(8, bins=(1.0, 2.0))])])
    _generate_harness(monkeypatch, fake_openmc, second=other)
    with pytest.raises(ValueError, match='different tallies'):
        TM.generate(TRIGA, tmp_path / 'run', 2001, 20000, 40, 20)
    assert not (tmp_path / 'run' / 'mgxs_spec.json').exists()


@pytest.mark.parametrize('phase', [None, 'P3a', 'P2', 'P3b'])
def test_run_records_the_phase(tmp_path, monkeypatch, capsys, phase):
    """--phase on run (Q29): mgxs_run.json and a refusal record carry the
    phase given, P3 by default; the run itself is unchanged (A7)."""
    extra = () if phase is None else ('--phase', phase)
    rc, calls, rec, refused, _ = _run_harness(tmp_path / 'ok', monkeypatch, extra=extra)
    assert rc == 0 and rec['phase'] == (phase or 'P3') and calls == {'preflight': 1, 'run': 1}
    rc, _, rec2, refused, _ = _run_harness(tmp_path / 'bad', monkeypatch, omp='6', extra=extra)
    assert rc == 2 and rec2 is None and len(refused) == 1
    assert json.loads(refused[0].read_text())['phase'] == (phase or 'P3')
    capsys.readouterr()


@pytest.mark.parametrize('phase', [None, 'P3a'])
def test_generate_records_the_phase(tmp_path, monkeypatch, fake_openmc, phase):
    """--phase on generate (Q29): the spec's phase, P3 by default; the
    inputs it writes do not depend on it."""
    _generate_harness(monkeypatch, fake_openmc)
    out = tmp_path / 'run'
    extra = [] if phase is None else ['--phase', phase]
    rc = TM.main(['generate', '--deck-dir', str(TRIGA), '--out-dir', str(out), '--seed', '2001',
                  '--particles', '20000', '--batches', '40', '--inactive', '20', *extra])
    assert rc == 0
    spec = json.loads((out / 'mgxs_spec.json').read_text())
    assert spec['phase'] == (phase or 'P3')
    assert spec['inputs_sha256']['settings.xml'].startswith(A7_PREFIX['settings.xml'])


def test_a7_write_settings_gives_the_pilots_settings(tmp_path):
    """A7 without openmc (Q30): settings.xml for the pilot budget on the
    in-tree TRIGA deck is byte for byte the pilot run directory's (sha256
    6dd1e6e3..., card A7), so P3 needs no new pilot."""
    dst = tmp_path / 'settings.xml'
    TM.write_settings(TRIGA / 'settings.xml', dst, {k: PILOT[k] for k in
                                                    ('particles', 'batches', 'inactive', 'seed')})
    assert sha256(dst).startswith(A7_PREFIX['settings.xml'])


# the generate and run path of P2 (ce74f36), which P3a leaves unchanged but
# for the --phase label (card P3a: "generate and run stay unchanged, so the
# tallies, the spec and the pilot's rates stay valid")
A7_FUNCS = ('deck_settings_check', 'write_settings', '_mesh_element', '_mesh', '_geometry',
            'build_libraries', '_canon', 'describe_filter', 'describe_tallies', '_library_spec',
            '_snapshot', 'preflight', 'pin_check', '_refusal', 'generate', 'run')
A7_CONSTS = ('GROUP_EDGES_EV', 'TALLIED', 'STRUCTURES', 'DELAYED_GROUPS', 'MESHES',
             'ENTROPY_MESH', 'CE_MESH_TALLIES', 'TALLY_PREFIX', 'LAYOUT_TYPES', 'LIBRARIES',
             'PINS', 'BUILD_KEYS', 'RUN_THREADS', 'KNOWN_DECKS', 'REFUSED_DECK_TAGS',
             'BUDGET_TAGS', 'PREFLIGHT', 'RUN_INPUTS', 'SPEC', 'RUN_RECORD', 'TASK', 'TOOL',
             'GENERATOR', 'ARTIFACT_SCHEMA_VERSION')


class _NoPhase(ast.NodeTransformer):
    """A function of the P3a tool without its --phase plumbing: the phase
    parameter (with its default), the _check_phase(phase) statement, and
    the name phase read as the constant PHASE (P2 wrote PHASE)."""

    def visit_FunctionDef(self, node):
        a = node.args
        names = [x.arg for x in a.args]
        if 'phase' in names:
            i = names.index('phase')
            j = i - (len(a.args) - len(a.defaults))
            del a.args[i]
            if j >= 0:
                del a.defaults[j]
        node.body = [st for st in node.body if not (
            isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)
            and isinstance(st.value.func, ast.Name) and st.value.func.id == '_check_phase')]
        self.generic_visit(node)
        return node

    def visit_Name(self, node):
        return ast.Name(id='PHASE', ctx=node.ctx) if node.id == 'phase' else node


def _mentions(node, *names) -> bool:
    return any(isinstance(x, ast.Name) and x.id in names for x in ast.walk(node))


class _NoPlane(ast.NodeTransformer):
    """A function of the P4c1 tool without its plane-moment plumbing (card
    P4c1: generate --plane-moments, default off, and "build_libraries builds
    the new tallies only when the spec names them"): the plane_moments
    parameter (with its default); the statements `if plane_moments:` and
    `if plane is not None:` (no else); an assignment to `plane`; the
    _require of plane_moments' type; the SphericalHarmonicsFilter branch of
    describe_filter; and _build_libraries(g, plane_moments) read as P3's
    build_libraries(g). Applied to a tool without plane plumbing it changes
    nothing."""

    def visit_FunctionDef(self, node):
        a = node.args
        names = [x.arg for x in a.args]
        if 'plane_moments' in names:
            i = names.index('plane_moments')
            j = i - (len(a.args) - len(a.defaults))
            del a.args[i]
            if j >= 0:
                del a.defaults[j]
        self.generic_visit(node)
        return node

    def visit_If(self, node):
        t = node.test
        if ((isinstance(t, ast.Name) and t.id == 'plane_moments') or (
                isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
                and t.left.id == 'plane' and isinstance(t.ops[0], ast.IsNot))):
            assert not node.orelse, ast.dump(node)
            return None
        if (len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If) and any(
                isinstance(x, ast.Constant) and x.value == 'SphericalHarmonicsFilter'
                for x in ast.walk(node.orelse[0].test))):
            node.orelse = node.orelse[0].orelse
        self.generic_visit(node)
        return node

    def visit_Assign(self, node):
        if any(isinstance(t, ast.Name) and t.id == 'plane' for t in node.targets):
            return None
        self.generic_visit(node)
        return node

    def visit_Expr(self, node):
        v = node.value
        if (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == '_require'
                and v.args and _mentions(v.args[0], 'plane_moments')):
            return None
        self.generic_visit(node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == '_build_libraries':
            assert len(node.args) == 2 and _mentions(node.args[1], 'plane_moments')
            return ast.Call(func=ast.Name(id='build_libraries', ctx=ast.Load()),
                            args=[node.args[0]], keywords=[])
        return node


def _a7_parts(src: str, unphase: bool, unplane: bool = False) -> dict:
    """{name: ast.dump} of A7_FUNCS (docstrings dropped) and of the values
    of A7_CONSTS in a source of the tool; unplane: _NoPlane applied."""
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in A7_FUNCS:
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                node.body = body[1:]
            if unphase:
                node = _NoPhase().visit(node)
            if unplane:
                node = _NoPlane().visit(node)
            out[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for e in (t.elts if isinstance(t, ast.Tuple) else [t]):
                    if isinstance(e, ast.Name) and e.id in A7_CONSTS:
                        out[e.id] = ast.dump(node.value, include_attributes=False)
    return out


# P3b (P3 addendum 2, item 1) changes exactly these three of A7_FUNCS: run
# (--build, the cluster preflight, the no-site-string rule), pin_check (the
# pins of the named build) and _refusal (a necluster refusal is scrubbed);
# P3a's (the tool of f6d041d, bc986be4) are P2's but for --phase, and the
# p7b2 path of P3b's behaves as P3a's (test_a7_p3b_p7b2_run_is_p3as)
A7_P3B_CHANGED = ('_refusal', 'pin_check', 'run')
P3B_BASE = 'f6d041d50d1815b21293c7e84149f8aa39bc0701'     # master at P3b's branch point
# P4c1 (card P4c1) changes exactly these three of A7_FUNCS, each by its
# plane-moment plumbing only (_NoPlane); its base, master 18e6be9, holds the
# P3b tool (d4b64c4's, the tool of the P3 campaign of record)
A7_P4C1_CHANGED = ('build_libraries', 'describe_filter', 'generate')
P4C1_BASE = '18e6be95a5508117048a6d8204d1557b641e2478'
P4C1_BASE_TOOL_SHA256 = 'b5ed3bd594560a6e61332f26e051f94ea81f0ff87cb3179bcfc4a6c786ee810a'
# P6a (card P6a, "Roles and paths": tools/mgxs_surrogate.py only; A1 the TRIGA
# path unchanged) changes exactly these of A7_FUNCS and A7_CONSTS, each by its
# deck-profile plumbing (a defaulted profile or deck argument; KNOWN_DECKS by
# one added key); its base is master a097df4 (the P4c1 tool as P4c2-P4c4 left
# it, sha256 7c579ca9...). The step is pinned in behavior by A1's byte
# comparisons with that tool (test_a1_*), not by stripping the plumbing.
A7_P6A_CHANGED = ('KNOWN_DECKS', '_library_spec', '_mesh', 'build_libraries', 'generate',
                  'write_settings')
# TASK-20261201-01 R4b2a (D8) changes run by its record's task label alone
A7_R4B2A_CHANGED = ('run',)
P6A_BASE = 'a097df42dca7c04d1023582c14ab604a448ba67c'
P6A_BASE_TOOL_SHA256 = '7c579ca9ec1ed798726e6da411180801611096613a560f270bbb725fb873e9d8'


def test_a7_generate_and_run_are_p2s():
    """A7 (Q30), retargeted at P3b (its intent kept: P3 needs no new pilot
    because generate and the p7b2 run stay P2's): the running tool's A7_FUNCS
    (the deck rule, settings, libraries and tallies, the spec, the pins, the
    preflight, run) and A7_CONSTS (groups, meshes, library types, PINS,
    PREFLIGHT, the deck, the budget tags) equal P2's (the blob of ce74f36,
    read from git) as syntax trees, but for the --phase plumbing and for
    exactly A7_P3B_CHANGED, which P3b changed (card P3 addendum 2, item 1);
    P3a's tool (the blob of f6d041d) still equals P2's in every one of them,
    those three included, so the step P2 -> P3a is --phase only and the
    step P3a -> P3b is those three only; docstrings aside. The p7b2
    behavior of the three is pinned against P3a's tool by
    test_a7_p3b_p7b2_run_is_p3as. Retargeted at P4c1 (its intent kept: the
    flag-free generate and the p7b2 run stay P3's, so P3's record and
    P4c1's pilot share their inputs): the P4c1 tool (master a097df4's blob,
    which holds it unchanged in these names) differs from the P3b tool (the
    blob of 18e6be9, P4c1's base, sha256 b5ed3bd5...) in exactly
    A7_P4C1_CHANGED, and with their plane-moment plumbing removed (_NoPlane)
    in none; so it differs from P2's in A7_P3B_CHANGED only, as before.
    Retargeted at P6a (its intent kept: the default deck profile is today's
    behavior, card A1): the running tool differs from that P4c1 tool (a097df4,
    P6a's base, sha256 7c579ca9...) in exactly A7_P6A_CHANGED, each a function
    whose new parameter defaults to the TRIGA profile (None or 'triga-v0';
    KNOWN_DECKS by the added key 'MSRE-OpenMC_c2' alone, the old entry equal);
    every other name (the deck rule, _geometry, describe_tallies, preflight,
    pin_check, run, the meshes, the library types, the entropy mesh) is
    unchanged. The flag-free bytes are pinned by
    test_generate_plane_moments_on_the_stand_in_build, the a1 tests against
    a097df4's tool and, with openmc, test_generate_on_the_triga_deck. Skipped
    where ce74f36, f6d041d, 18e6be9 or a097df4 is not in git (CI's shallow
    checkout)."""
    blob = _git_blob(f'{FRESH_COMMIT}:tools/mgxs_surrogate.py')
    p3a = _git_blob(f'{P3B_BASE}:tools/mgxs_surrogate.py')
    p3b = _git_blob(f'{P4C1_BASE}:tools/mgxs_surrogate.py')
    p4c = _git_blob(f'{P6A_BASE}:tools/mgxs_surrogate.py')
    if blob is None or p3a is None or p3b is None or p4c is None:
        pytest.skip('ce74f36 (the P2 tool), f6d041d (the P3a tool), 18e6be9 (the P3b tool) or '
                    'a097df4 (the P4c1 tool) is not in this repository')
    assert _sha(p3a) == P3A_TOOL_SHA256 and _sha(p3b) == P4C1_BASE_TOOL_SHA256
    assert _sha(p4c) == P6A_BASE_TOOL_SHA256
    old = _a7_parts(blob.decode(), unphase=False)
    mid = _a7_parts(p3a.decode(), unphase=True)
    base = _a7_parts(p3b.decode(), unphase=True)
    new = _a7_parts(p4c.decode(), unphase=True)
    flat = _a7_parts(p4c.decode(), unphase=True, unplane=True)
    cur = _a7_parts(TOOL.read_text(), unphase=True)
    want = set(A7_FUNCS) | set(A7_CONSTS)
    assert set(old) == set(mid) == set(base) == set(new) == set(flat) == set(cur) == want, (
        set(old) ^ set(cur))
    assert sorted(k for k in old if old[k] != mid[k]) == []
    assert sorted(k for k in old if old[k] != base[k]) == sorted(A7_P3B_CHANGED)
    assert sorted(k for k in base if base[k] != new[k]) == sorted(A7_P4C1_CHANGED)
    assert sorted(k for k in base if base[k] != flat[k]) == []
    assert sorted(k for k in old if old[k] != flat[k]) == sorted(A7_P3B_CHANGED)
    # P6a: the running tool against its base, by name; retargeted at
    # TASK-20261201-01 R4b2a (D8, intent kept): run also differs, by its record's
    # task label alone ('task': task_of(phase) for TASK), so with that label
    # put back it is the base's run again
    assert sorted(k for k in new if new[k] != cur[k]) == sorted(A7_P6A_CHANGED + A7_R4B2A_CHANGED)
    for k in set(want) - set(A7_P6A_CHANGED) - set(A7_R4B2A_CHANGED):
        assert new[k] == cur[k], k
    text0 = TOOL.read_text()
    assert text0.count("rec = {'tool': TOOL, 'task': task_of(phase), 'phase': phase,") == 1
    unlabel = _a7_parts(text0.replace("rec = {'tool': TOOL, 'task': task_of(phase), 'phase': phase,",
                                      "rec = {'tool': TOOL, 'task': TASK, 'phase': phase,"),
                        unphase=True)
    assert unlabel['run'] == new['run']
    # _NoPlane is the identity on a tool without plane plumbing
    assert _a7_parts(p3b.decode(), unphase=True, unplane=True) == base
    # the comparison is not vacuous: unmasked, generate and run differ (the
    # phase plumbing), and a changed entropy mesh is seen
    raw = _a7_parts(TOOL.read_text(), unphase=False)
    assert raw['generate'] != old['generate'] and raw['run'] != old['run']
    text = TOOL.read_text()
    assert text.count('ENTROPY_MESH = (15, (8, 8, 4)') == 1
    moved = _a7_parts(text.replace('ENTROPY_MESH = (15, (8, 8, 4)', 'ENTROPY_MESH = (15, (8, 8, 5)'),
                      unphase=True)
    assert moved['ENTROPY_MESH'] != cur['ENTROPY_MESH'] and cur['ENTROPY_MESH'] == old['ENTROPY_MESH']
    # the new parameter of each changed function defaults to the TRIGA profile
    for name, arg, dflt in (('_mesh', 'profile', None), ('_library_spec', 'profile', None),
                            ('build_libraries', 'profile', None), ('write_settings', 'profile', None),
                            ('generate', 'deck', 'triga-v0')):
        fn = getattr(TM, name)
        assert inspect.signature(fn).parameters[arg].default == dflt, name
    # KNOWN_DECKS: the TRIGA entry is the base tool's, one key is added
    mod_old = {}
    exec(compile('KNOWN = ' + ast.unparse(next(
        n.value for n in ast.parse(p4c.decode()).body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'KNOWN_DECKS' for t in n.targets))),
        'x', 'exec'), mod_old)
    # R4b2a (A1, D1) adds 'MSRE-OpenMC_c3' (retargeted, intent kept)
    assert set(TM.KNOWN_DECKS) == set(mod_old['KNOWN']) | {'MSRE-OpenMC_c2', 'MSRE-OpenMC_c3'}
    assert TM.KNOWN_DECKS['TRIGA-OpenMC_v0'] == mod_old['KNOWN']['TRIGA-OpenMC_v0']


def _load_blob_tool(blob: bytes, where: Path, monkeypatch, name: str):
    """A tool module from blob bytes, written to where/mgxs_surrogate.py
    (it imports tfm_b and tfm_provenance by name: the modules this module's
    tool already loaded); sys.path is restored after the test."""
    where.mkdir(parents=True)
    f = where / 'mgxs_surrogate.py'
    f.write_bytes(blob)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.B is TM.B and mod.P is TM.P
    return mod


def _p3a_tool(tmp_path, monkeypatch):
    blob = _git_blob(f'{P3B_BASE}:tools/mgxs_surrogate.py')
    if blob is None:
        pytest.skip('f6d041d (the P3a tool) is not in this repository')
    assert _sha(blob) == P3A_TOOL_SHA256
    return _load_blob_tool(blob, tmp_path / 'p3a_tool', monkeypatch, '_mgxs_surrogate_p3a')


# what differs between two runs of the same stubbed run: the times, the
# end load, the tool record, the run directory, the children's peak RSS
# (cumulative over the process) and the build record path
RUN_VOLATILE = ('started', 'finished', 'wall_time_s_wrapper', 'loadavg_end', 'tool_record',
                'run_dir', 'peak_rss_children_bytes')


def _run_core(rec: dict, p3b: bool) -> dict:
    """A run or refusal record without RUN_VOLATILE and the build record
    path; for a P3b record also without its build and build_label (top
    level and in pins), after checking that they name p7b2."""
    r = copy.deepcopy(rec)
    for k in RUN_VOLATILE:
        r.pop(k, None)
    if 'pins' in r:
        r['pins'].pop('build_record_path', None)
    if p3b:
        assert r.pop('build') == 'p7b2' and r.pop('build_label') == TM.BUILD_LABELS['p7b2']
        if 'pins' in r:
            assert r['pins'].pop('build') == 'p7b2'
            assert r['pins'].pop('build_label') == TM.BUILD_LABELS['p7b2']
    return r


@pytest.mark.parametrize('case', ['ok', 'ok --build p7b2', 'executable', 'build record',
                                  'threads', 'preflight not clear', 'run fails'])
def test_a7_p3b_p7b2_run_is_p3as(tmp_path, monkeypatch, capsys, case):
    """B2's run half without transport (P3 addendum 2, item 1: "p7b2, also
    with --build absent, behaves as in P3a bit for bit"): P3a's tool (the
    blob of f6d041d, sha256 bc986be4) and the running tool make the same
    stubbed p7b2 run (no --build, and --build p7b2) and the same refusals
    (another executable, an unpinned build record, 6 threads, the preflight
    not clear) and the same failed run: the exit codes, the calls (one
    preflight of the P7b2 rule, never the cluster's; tools/tfm_b.py's
    platform module unchanged during the run), and the mgxs_run.json and
    refused-*.json records are equal but for RUN_VOLATILE and the build
    record path, and for P3b's added build and build_label, which name
    p7b2. Skipped where f6d041d is not in git. P3b round 1 (d4b64c4,
    REV-e4c75fe-01): the console output is P3a's too (the absolute
    'wrote' path, the failure line, both unscrubbed, the run directory's
    name aside), and the SIGTERM handler during tools/tfm_b.py run is the
    one installed before it (a p7b2 run installs none)."""
    old = _p3a_tool(tmp_path, monkeypatch)
    before = signal.getsignal(signal.SIGTERM)
    kw = {'ok': {}, 'ok --build p7b2': {}, 'executable': {'binary': {'sha256': 'e' * 64}},
          'build record': {'patch_br': False}, 'threads': {'omp': '6'},
          'preflight not clear': {'pf_pass': False},
          'run fails': {'run_raises': RuntimeError('OpenMC exited with 1')}}[case]
    extra = ('--build', 'p7b2') if case == 'ok --build p7b2' else ()
    out = {}
    for name, tm, ex in (('p3a', old, ()), ('p3b', TM, extra)):
        probe = {}
        rc, calls, rec, refused, d = _run_harness(tmp_path / name, monkeypatch, tm=tm,
                                                  probe=probe, extra=ex, **kw)
        cap = capsys.readouterr()
        console = [x.replace(str(tmp_path / name), '<tmp>') for x in (cap.out, cap.err)]
        out[name] = (rc, calls, rec, [json.loads(p.read_text()) for p in refused], probe, console)
    (rc0, c0, r0, f0, p0, k0), (rc1, c1, r1, f1, p1, k1) = out['p3a'], out['p3b']
    assert rc1 == rc0 and c1 == c0 and len(f1) == len(f0)
    assert k1 == k0 and (k0[0] == 'wrote <tmp>/run/mgxs_run.json\n') == case.startswith('ok')
    if c0['run']:
        assert p0['sigterm'] is before and p1['sigterm'] is before
    assert p1.get('cluster_preflight') == 0 and 'cluster_preflight' not in p0
    if c0['run']:
        assert p0['platform'] is platform and p1['platform'] is platform
    assert (r0 is None) == (r1 is None)
    if r0 is not None:
        assert _run_core(r1, True) == _run_core(r0, False)
    for a, b in zip(f1, f0):
        assert _run_core(a, True) == _run_core(b, False)
    capsys.readouterr()


@pytest.mark.parametrize('exc_type', [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize('where', ['pins', 'preflight', 'openmc'])
def test_a7_p3b_p7b2_interrupts_are_p3as(tmp_path, monkeypatch, capsys, sigterm_prev, where,
                                         exc_type):
    """The interrupted p7b2 run is P3a's (P3b round 1, d4b64c4: M2, M9,
    M10, M16; card P3 addendum 2, item 1): a KeyboardInterrupt or SystemExit
    from what binary_provenance reports, from the P7b2 preflight or from
    tools/tfm_b.py run propagates out of main unchanged (no exit 2, the same
    exception object), leaves no mgxs_run.json and no refused-*.json and
    prints nothing; signal.signal is never called and the SIGTERM handler
    during tools/tfm_b.py run is this test's. Where f6d041d is in git, P3a's
    tool (its blob) does the same and leaves the same run directory; in a
    checkout without it (CI's shallow one) the running tool alone is
    judged."""
    blob = _git_blob(f'{P3B_BASE}:tools/mgxs_surrogate.py')
    tools = [('p3b', TM)]
    if blob is not None:
        assert _sha(blob) == P3A_TOOL_SHA256
        tools.insert(0, ('p3a', _load_blob_tool(blob, tmp_path / 'p3a_tool', monkeypatch,
                                                '_mgxs_surrogate_p3a')))
    calls = []
    real_signal = signal.signal

    def rec_signal(sig, handler):
        calls.append((sig, handler))
        return real_signal(sig, handler)
    monkeypatch.setattr(signal, 'signal', rec_signal)
    out = {}
    for name, tm in tools:
        exc = exc_type('stop')
        kw = {'pins': {'prov_raises': exc}, 'preflight': {'pf_raises': exc},
              'openmc': {'run_raises': exc}}[where]
        probe = {}
        with pytest.raises(exc_type) as got:
            _run_harness(tmp_path / name, monkeypatch, tm=tm, probe=probe, **kw)
        assert got.value is exc
        cap = capsys.readouterr()
        d = tmp_path / name / 'run'
        out[name] = (sorted(p.name for p in d.iterdir()), cap.out, cap.err,
                     probe.get('sigterm'), probe.get('platform'))
    assert calls == []
    if 'p3a' in out:
        assert out['p3b'] == out['p3a']
    files, o, e, h, plat = out['p3b']
    assert o == '' and e == '' and not any(f.startswith('refused-') for f in files)
    assert 'mgxs_run.json' not in files
    assert ('run_info.json' in files) == (where == 'openmc')
    if where == 'openmc':
        assert h is sigterm_prev.handler and plat is platform
    assert signal.getsignal(signal.SIGTERM) is sigterm_prev.handler


@needs_openmc
def test_generate_on_the_triga_deck(tmp_path):
    """E2 with openmc (owl; about 11 s): the run directory of the pilot
    budget on the in-tree deck; the libraries build the same tallies twice
    (checked by generate); settings.xml and tallies.xml have card A7's
    sha256 (P3a: generate unchanged) and, when the pilot run's spec is
    present and readable, every input's sha256 equals the pilot spec's, the
    tally table too."""
    out = tmp_path / 'run'
    TM.generate(TRIGA, out, PILOT['seed'], PILOT['particles'], PILOT['batches'],
                PILOT['inactive'])
    spec = json.loads((out / 'mgxs_spec.json').read_text())
    for n in ('geometry.xml', 'materials.xml'):
        assert spec['inputs_sha256'][n] == TM.KNOWN_DECKS['TRIGA-OpenMC_v0'][n]
    assert spec['deck_files_sha256'] == TM.KNOWN_DECKS['TRIGA-OpenMC_v0']
    root = ET.parse(out / 'settings.xml').getroot()
    assert root.findtext('secondary_birth_inheritance').strip() == 'false'
    names = {t['name'] for t in spec['tallies'].values()}
    assert {'mgxs_surrogate A', 'mgxs_surrogate R1'} <= names
    assert {f'mgxs_surrogate_{k}' for k in ('Z', 'XZ', 'G0', 'M')} <= names
    # A7 (P3a, Q30): settings.xml and tallies.xml are the pilot run's
    # (sha256 6dd1e6e3..., 6234c947...), so the pilot's rates hold for P3
    for n, pre in A7_PREFIX.items():
        assert sha256(out / n).startswith(pre), n
        assert spec['inputs_sha256'][n] == sha256(out / n)
    assert spec['phase'] == 'P3'
    # the pilot run directory lies outside the repository: unreadable is absent
    pil = _pilot_spec(_runs_root())
    if pil is not None:
        assert spec['inputs_sha256'] == pil['inputs_sha256']
        assert spec['tallies'] == pil['tallies'] and spec['libraries'] == pil['libraries']


# ================================================================== 5. the pilot record

_PILOT_REL = Path('wp2_surrogate') / '2026-10-16' / 'p2-pilot'
# the record's export/check pairs, preferred first: those written by the
# committed ce74f36 (nested manifests listed, replica standard errors), then
# the first ones (21a9fdd), which the fixed check refuses by design (their
# nested manifests are unlisted) and which get read-only record-intact checks
_PAIRS = (('export_ce74f36', 'check_ce74f36'), ('export', 'check'))
_MARKERS = tuple(_PILOT_REL / e / 'manifest.json' for e, _ in _PAIRS)
FRESH_COMMIT = 'ce74f367efe2ec592683885a9aced20bca1a5af9'


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs directory holding the pilot record: MSRNOISE_WP2_P2_RUNS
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
        if any(readable_file(c / m) for m in _MARKERS):
            return c
    return None


def test_unreadable_records_read_as_absent(tmp_path, monkeypatch):
    """The CI rule of 2026-10-17 on this module's record finder: a pilot
    record behind a directory the running user cannot traverse
    (Path.is_file raises PermissionError there on Python 3.12), or whose
    marker file it cannot read, is absent: path_probe's readable_file and
    readable_dir return False and _runs_root finds no record, without an
    error; a readable one is found. (path_probe's own proofs are
    tests/test_path_probe.py's P1-P3, its P7 the mode-000 root.)"""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    locked = tmp_path / 'runs'
    marker = locked / _MARKERS[0]
    marker.parent.mkdir(parents=True)
    marker.write_text('{}')
    _runs_root.cache_clear()
    monkeypatch.setenv(RUNS_ENV, str(locked))
    try:
        assert readable_file(marker) and _runs_root() == locked
        os.chmod(locked, 0o600)                         # no x: not traversable
        _runs_root.cache_clear()
        try:
            raised = not marker.is_file()
        except PermissionError:
            raised = True
        assert raised
        assert not readable_file(marker) and not readable_dir(marker.parent)
        assert _runs_root() is None
        os.chmod(locked, 0o700)
        os.chmod(marker, 0o000)                         # not readable
        _runs_root.cache_clear()
        assert not readable_file(marker) and _runs_root() is None
    finally:
        os.chmod(locked, 0o700)
        os.chmod(marker, 0o600)
        _runs_root.cache_clear()


def _pilot_dir(base: Path) -> Path:
    return base / _PILOT_REL


def _pilot_spec(base: Path | None) -> dict | None:
    """The pilot run's mgxs_spec.json, which test_generate_on_the_triga_deck
    compares with its own spec, or None when there is no record root or the
    spec is absent or unreadable (outside the repository: never an error;
    factored out of that test so that the default suite, without openmc,
    pins the probe, REV-71be4f4-01)."""
    if base is None:
        return None
    pspec = _pilot_dir(base) / 'back' / 'run_seed2001' / 'mgxs_spec.json'
    return json.loads(pspec.read_text()) if readable_file(pspec) else None


def _chmod_back(path: Path, mode: int) -> None:
    try:
        path.chmod(mode)
    except OSError:                    # moved or removed by the test since
        pass


def _chmod_cases(cases, request):
    """Yield each (path, mode) of cases with path set to mode, then restore
    it (0o700 a directory, 0o600 a file), also when the body fails; the
    finalizer restores every path again, so that tmp_path can be removed."""
    for path, mode in cases:
        keep = 0o700 if path.is_dir() else 0o600
        request.addfinalizer(lambda p=path, k=keep: _chmod_back(p, k))
        path.chmod(mode)
        try:
            yield path, mode
        finally:
            path.chmod(keep)


def test_pilot_spec_reads_an_unreadable_spec_as_absent(tmp_path, request):
    """REV-71be4f4-01 (the spec probe of test_generate_on_the_triga_deck):
    a readable pilot spec is read; one the running user cannot read (mode
    000), or behind a directory it cannot traverse or list (on Python 3.12
    is_file() raises PermissionError there or says True), is None without
    an error, and so are a missing spec and no record root."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    base = tmp_path / 'runs'
    run = _pilot_dir(base) / 'back' / 'run_seed2001'
    spec = run / 'mgxs_spec.json'
    run.mkdir(parents=True)
    want = {'inputs_sha256': {'settings.xml': '6dd1e6e3' + '0' * 56}, 'tallies': {'1': {}},
            'libraries': ['Z']}
    spec.write_text(json.dumps(want))
    assert _pilot_spec(None) is None
    assert _pilot_spec(base) == want
    cases = ((spec, 0o000), (run, 0o000), (run, 0o600), (run.parent, 0o000))
    for path, mode in _chmod_cases(cases, request):
        if path is spec and mode == 0o000:
            assert spec.is_file()                       # pathlib: present
        assert _pilot_spec(base) is None, (path.name, oct(mode))
    assert _pilot_spec(base) == want                    # restored: read again
    spec.unlink()
    assert _pilot_spec(base) is None


class RawSP:
    """This module's state-point reader (h5py only): per tally the filters
    (type, bins, mesh id; since P4c1 also the order and cosine of a
    spherical-harmonics or Legendre filter), scores, estimator, and mean/std
    per (flat filter bin, score) from the stored [sum, sum_sq]."""

    def __init__(self, path):
        import h5py
        with h5py.File(path, 'r') as f:
            n = int(f['n_realizations'][()])
            T = f['tallies']
            filt = {}
            for k in T['filters']:
                g = T['filters'][k]
                typ = g['type'][()].decode()
                bins = g['bins'][()] if 'bins' in g else None
                mesh = int(np.asarray(bins).ravel()[0]) if typ in ('mesh', 'meshsurface') else None
                d = {'type': typ, 'n': int(g['n_bins'][()]), 'mesh': mesh, 'bins': bins}
                if 'order' in g:                    # P4c1: Legendre and spherical harmonics
                    d['order'] = int(g['order'][()])
                if 'cosine' in g:
                    d['cosine'] = g['cosine'][()].decode()
                filt[int(k.split()[1])] = d
            self.tallies = []
            for k in T:
                if not k.startswith('tally'):
                    continue
                g = T[k]
                res = g['results'][()]
                mean = res[:, :, 0] / n
                std = np.sqrt(np.maximum(res[:, :, 1] / n - mean ** 2, 0.0) / (n - 1))
                self.tallies.append({
                    'id': int(k.split()[1]), 'filters': [filt[int(i)] for i in g['filters'][()]],
                    'scores': [x.decode() for x in g['score_bins'][()]],
                    'estimator': g['estimator'][()].decode(), 'name': g['name'][()].decode(),
                    'mean': mean, 'std': std})
            gt = f['global_tallies'][()]
            self.leakage = (gt[3, 1] / n, math.sqrt((gt[3, 2] / n - (gt[3, 1] / n) ** 2) / (n - 1)))
            self.k_collision = gt[0, 1] / n
            self.k_combined = f['k_combined'][()]
            self.entropy = f['entropy'][()]
            self.runtime = {k: float(f['runtime'][k][()]) for k in f['runtime']}
            self.n = n
            self.attrs = dict(f.attrs)
            self.seed, self.n_particles = int(f['seed'][()]), int(f['n_particles'][()])
            self.n_batches, self.n_inactive = int(f['n_batches'][()]), int(f['n_inactive'][()])

    def get(self, mesh, types_, score, estimator, nbins):
        hits = [t for t in self.tallies
                if tuple(x['type'] for x in t['filters']) == tuple(types_)
                and t['estimator'] == estimator and score in t['scores']
                and (mesh is None or t['filters'][0]['mesh'] == mesh)
                and tuple(x['n'] for x in t['filters']) == tuple(nbins)]
        assert len(hits) == 1, (mesh, types_, score, estimator, [h['id'] for h in hits])
        t = hits[0]
        i = t['scores'].index(score)
        return t['mean'][:, i].reshape(nbins), t['std'][:, i].reshape(nbins)


def _flipg(a, axis=-1):
    return np.flip(np.asarray(a), axis=axis)


def _div(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.nan_to_num(np.asarray(a) / np.asarray(b))


def own_raw_layout(sp: RawSP, mesh: int, R: int) -> dict:
    """CASMO-8 rates and coefficients of one mesh library from the raw
    tallies, msrnoise order (D4 and openmc.mgxs's definitions)."""
    G = 8
    e = {}

    def tl(score):
        m, s = sp.get(mesh, ('mesh', 'energy'), score, 'tracklength', (R, G))
        return _flipg(m, 1), _flipg(s, 1)
    phi, phis = tl('flux')
    e['phi'], e['phi_std'] = phi, phis
    e['total'] = tl('total')[0]
    e['red_abs'] = tl('absorption')[0] - tl('(n,2n)')[0] - 2 * tl('(n,3n)')[0] - 3 * tl('(n,4n)')[0]
    e['nfr'], e['nfr_std'] = tl('nu-fission')
    e['ivr'] = tl('inverse-velocity')[0]
    pa, _ = sp.get(mesh, ('mesh', 'energy'), 'flux', 'analog', (R, G))
    e['phi_an'] = _flipg(pa, 1)
    S, _ = sp.get(mesh, ('mesh', 'energy', 'energyout', 'legendre'), 'nu-scatter', 'analog',
                  (R, G, G, 1))
    S = S[..., 0][:, ::-1, ::-1]                       # [r, from, to], msrnoise order
    e['scat_rate'] = np.swapaxes(S, 1, 2)              # [r, to, from]
    p1 = {}
    for sc in ('nu-scatter', 'scatter'):
        m, _ = sp.get(mesh, ('mesh', 'energyout', 'legendre'), sc, 'analog', (R, G, 2))
        p1[sc] = _flipg(m[..., 1], 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        e['D'] = 1.0 / (3.0 * (e['total'] / phi - p1['nu-scatter'] / e['phi_an']))
        e['D_variant'] = 1.0 / (3.0 * (e['total'] / phi - p1['scatter'] / e['phi_an']))
    num, _ = sp.get(mesh, ('mesh', 'energyout'), 'prompt-nu-fission', 'analog', (R, G))
    den, _ = sp.get(mesh, ('mesh', 'energy'), 'prompt-nu-fission', 'analog', (R, 1))
    e['chi_num'], e['chi_den'] = _flipg(num, 1), den[:, 0]
    dnf, _ = sp.get(mesh, ('mesh', 'delayedgroup', 'energy'), 'delayed-nu-fission', 'tracklength',
                    (R, NC, G))
    e['dnf'] = _flipg(dnf, 2)
    dr, _ = sp.get(mesh, ('mesh', 'delayedgroup'), 'decay-rate', 'tracklength', (R, NC))
    dn, _ = sp.get(mesh, ('mesh', 'delayedgroup'), 'delayed-nu-fission', 'tracklength', (R, NC))
    e['lambda_region'] = _div(dr, dn)
    return e


def own_coefficients(e: dict, groups) -> dict:
    """Coefficients of a structure (CASMO-8 when groups are singletons)
    from the raw rates: summed rates over summed weighting fluxes."""
    S = lambda a, ax=1: own_sum(a, groups, ax)   # noqa: E731
    phi = S(e['phi'])
    c = {'flux': phi, 'flux_std': np.sqrt(S(e['phi_std'] ** 2)),
         'sigma_t': _div(S(e['total']), phi), 'sigma_a': _div(S(e['red_abs']), phi),
         'nu_sigma_f': _div(S(e['nfr']), phi), 'nu_fission_rate': S(e['nfr'])}
    with np.errstate(divide='ignore', invalid='ignore'):
        c['v'] = phi / S(e['ivr'])
        c['D'] = S(e['D'] * e['phi']) / phi
        c['D_variant'] = S(e['D_variant'] * e['phi']) / phi
    c['scatter'] = _div(own_sum(own_sum(e['scat_rate'], groups, 1), groups, 2),
                        S(e['phi_an'])[:, None, :])
    c['chi_prompt'] = _div(S(e['chi_num']), e['chi_den'][:, None])
    c['chi_denominator'] = e['chi_den']
    c['beta_region'] = _div(own_sum(e['dnf'], groups, 2), S(e['nfr'])[:, None, :])
    c['lambda_region'] = e['lambda_region']
    c['fission_production'] = e['nfr'].sum(axis=1)
    return c


def own_raw_global(sp: RawSP, groups) -> dict:
    G = 8
    nfr = _flipg(sp.get(None, ('universe', 'energy'), 'nu-fission', 'tracklength', (1, G))[0][0])
    dnf = _flipg(sp.get(None, ('universe', 'delayedgroup', 'energy'), 'delayed-nu-fission',
                        'tracklength', (1, NC, G))[0][0], 1)
    dr = sp.get(None, ('universe', 'delayedgroup'), 'decay-rate', 'tracklength', (1, NC))[0][0]
    dn = sp.get(None, ('universe', 'delayedgroup'), 'delayed-nu-fission', 'tracklength',
                (1, NC))[0][0]
    cdn = _flipg(sp.get(None, ('universe', 'delayedgroup', 'energyout'), 'delayed-nu-fission',
                        'analog', (1, NC, G))[0][0], 1)
    cdd = sp.get(None, ('universe', 'delayedgroup', 'energy'), 'delayed-nu-fission', 'analog',
                 (1, NC, 1))[0][0, :, 0]
    pn = _flipg(sp.get(None, ('universe', 'energyout'), 'prompt-nu-fission', 'analog',
                       (1, G))[0][0])
    pd = sp.get(None, ('universe', 'energy'), 'prompt-nu-fission', 'analog', (1, 1))[0][0, 0]
    return {'nu_fission_rate': own_sum(nfr, groups, 0),
            'beta': own_sum(dnf, groups, 1) / own_sum(nfr, groups, 0)[None, :],
            'lambda': dr / dn, 'chi_delayed': own_sum(cdn, groups, 1) / cdd[:, None],
            'chi_prompt': own_sum(pn, groups, 0) / pd}


def own_raw_current(sp: RawSP, nz: int = 80) -> np.ndarray:
    """Net +z current on the nz + 1 faces of the Z mesh (81 for TRIGA, 193
    for msre-c2: P6a's keyword), CASMO-8 msrnoise order, from the raw
    mesh-surface tally (bin = 12 i + 4 axis + 2 max + inward)."""
    m, _ = sp.get(11, ('meshsurface', 'energy'), 'current', 'analog', (nz * 12, 8))
    c = _flipg(m.reshape(nz, 12, 8), 2)
    J = np.empty((nz + 1, 8))
    J[0] = c[0, 9] - c[0, 8]             # bottom of bin 0: in (upward) - out (downward)
    J[1:] = c[:, 10] - c[:, 11]          # top of bin k: out (upward) - in (downward)
    return J


def _need_build_record(pilot) -> None:
    """Skip unless the pilot record's build record (outside the
    repository, beside the run directory the fixture probes) is readable:
    unreadable is absent, never an error."""
    if not readable_file(pilot['build_record']):
        pytest.skip('the pilot build record (build_record/build_record.json) is absent or '
                    'unreadable')


def _record_intact(pilot):
    """Every export and check directory of the record (both pairs, read
    only): each file its manifest lists has the listed sha256."""
    for e, c in _PAIRS:
        for d in (pilot['dir'] / e, pilot['dir'] / c):
            if readable_file(d / 'manifest.json'):
                man = json.loads((d / 'manifest.json').read_text())
                for n, want in man['files_sha256'].items():
                    assert sha256(d / n) == want, f'{d / n} changed'


@pytest.fixture(scope='module')
def pilot():
    base = _runs_root()
    if base is None:
        pytest.skip('the P2 pilot record (00runs/wp2_surrogate/2026-10-16/p2-pilot) is absent '
                    'or unreadable')
    if not HAVE_H5PY:
        pytest.skip('h5py is not importable')
    P = _pilot_dir(base)
    pair = next(((e, c) for e, c in _PAIRS if readable_file(P / e / 'manifest.json')
                 and readable_file(P / c / 'manifest.json')), None)
    if pair is None:
        pytest.skip('no complete, readable export/check pair in the pilot record')
    d = {'base': base, 'dir': P, 'pair': pair[0], 'export': P / pair[0], 'check': P / pair[1],
         'first_export': P / 'export', 'run': P / 'back' / 'run_seed2001',
         'build_record': P / 'build_record' / 'build_record.json'}
    d['statepoint'] = d['run'] / 'statepoint.40.h5'
    if not (readable_dir(d['run']) and readable_file(d['statepoint'])):
        pytest.skip('the pilot run directory or its state point is absent or unreadable')
    _record_intact(d)
    d['ex'] = json.loads((d['export'] / 'export.json').read_text())
    d['chk'] = json.loads((d['check'] / 'check.json').read_text())
    d['rep'] = {k.replace('__', '/'): v
                for k, v in load_npz(d['export'] / 'replica_2001.npz').items()}
    d['sp'] = RawSP(d['statepoint'])
    d['raw'] = {'Z': own_raw_layout(d['sp'], 11, 80), 'XZ': own_raw_layout(d['sp'], 12, 1800)}
    yield d
    _record_intact(d)                  # nothing here writes into the record


class _Selected(Exception):
    """Raised in place of the pilot fixture's first read of the record: the
    fixture's probes passed, args[0] the paths it selected."""


def _pilot_selection(monkeypatch, base: Path):
    """The pilot fixture (its wrapped function, run to its first read of
    the record) on the stand-in record root base, h5py taken as importable
    (its probes come before any h5py use): the paths dict it selected, or
    its skip reason (str). Any other exception propagates."""
    def selected(d):
        raise _Selected(d)
    monkeypatch.setitem(globals(), '_runs_root', lambda: base)
    monkeypatch.setitem(globals(), 'HAVE_H5PY', True)
    monkeypatch.setitem(globals(), '_record_intact', selected)
    try:
        next(pilot.__wrapped__())
    except _Selected as s:
        return s.args[0]
    except pytest.skip.Exception as s:
        return s.msg
    raise AssertionError('the pilot fixture yielded without reading the record')


_RUN_SKIP = 'the pilot run directory or its state point is absent or unreadable'
_PAIR_SKIP = 'no complete, readable export/check pair in the pilot record'


def test_pilot_fixture_reads_an_unreadable_run_directory_as_absent(tmp_path, monkeypatch,
                                                                    request):
    """REV-71be4f4-01 (the pilot fixture's run-directory and state-point
    probe; no pilot, h5py or openmc needed): on a stand-in record whose
    export/check manifests are readable, the fixture selects the first pair,
    the run directory and its state point; a run directory or state point
    the running user cannot read, list or traverse (on Python 3.12 is_dir()
    and is_file() raise PermissionError or say True there) is a skip with
    the run-directory reason, never an error, and so is a missing one. A
    pair with a manifest it cannot read is passed over for the next pair,
    and no readable pair is the pair skip."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    base = tmp_path / 'runs'
    P = _pilot_dir(base)
    for e, c in _PAIRS:
        for x in (e, c):
            (P / x).mkdir(parents=True)
            (P / x / 'manifest.json').write_text('{}\n')
    run = P / 'back' / 'run_seed2001'
    run.mkdir(parents=True)
    sp = run / 'statepoint.40.h5'
    sp.write_bytes(b'')
    d = _pilot_selection(monkeypatch, base)
    assert isinstance(d, dict), d
    assert (d['base'], d['dir'], d['pair']) == (base, P, 'export_ce74f36')
    assert (d['export'], d['check']) == (P / 'export_ce74f36', P / 'check_ce74f36')
    assert (d['run'], d['statepoint']) == (run, sp)
    assert d['build_record'] == P / 'build_record' / 'build_record.json'
    cases = ((sp, 0o000), (run, 0o000), (run, 0o300), (run, 0o600), (run.parent, 0o000),
             (run.parent, 0o600))
    for path, mode in _chmod_cases(cases, request):
        assert _pilot_selection(monkeypatch, base) == _RUN_SKIP, (path.name, oct(mode))
    assert _pilot_selection(monkeypatch, base)['run'] == run         # restored
    sp.rename(run / 'moved.h5')
    assert _pilot_selection(monkeypatch, base) == _RUN_SKIP
    (run / 'moved.h5').rename(sp)
    first = P / 'export_ce74f36' / 'manifest.json'
    for path, mode in _chmod_cases(((first, 0o000), (first.parent, 0o600)), request):
        got = _pilot_selection(monkeypatch, base)
        assert isinstance(got, dict) and got['pair'] == 'export', (path.name, oct(mode))
        with_second = P / 'check' / 'manifest.json'
        for _ in _chmod_cases(((with_second, 0o000),), request):
            assert _pilot_selection(monkeypatch, base) == _PAIR_SKIP, (path.name, oct(mode))


def test_need_build_record_reads_an_unreadable_build_record_as_absent(tmp_path, request):
    """REV-71be4f4-01 (_need_build_record): a readable build record does not
    skip; one the running user cannot read (mode 000), or behind a
    directory it cannot traverse (is_file() says True, or raises
    PermissionError on Python 3.12), skips with the helper's reason, never
    an error, and so does a missing one."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    br = tmp_path / 'p2-pilot' / 'build_record' / 'build_record.json'
    br.parent.mkdir(parents=True)
    br.write_text('{}\n')
    rec = {'build_record': br}
    assert _need_build_record(rec) is None
    why = 'the pilot build record (build_record/build_record.json) is absent or unreadable'
    cases = ((br, 0o000), (br.parent, 0o000), (br.parent, 0o600), (br.parent.parent, 0o000))
    for path, mode in _chmod_cases(cases, request):
        with pytest.raises(pytest.skip.Exception) as s:
            _need_build_record(rec)
        assert s.value.msg == why, (path.name, oct(mode))
    assert _need_build_record(rec) is None                           # restored
    br.unlink()
    with pytest.raises(pytest.skip.Exception):
        _need_build_record(rec)


def test_pilot_statepoint_is_the_recorded_run(pilot):
    """The state point is the one export.json and run_info.json name, run
    with the pilot budget and the opt-in off."""
    sp, ex = pilot['sp'], pilot['ex']
    r = ex['replicas'][0]
    assert len(ex['replicas']) == 1 and r['seed'] == PILOT['seed']
    assert sha256(pilot['statepoint']) == r['statepoint_sha256']
    info = json.loads((pilot['run'] / 'run_info.json').read_text())
    assert info['statepoints_sha256'] == {'statepoint.40.h5': r['statepoint_sha256']}
    assert (sp.seed, sp.n_particles, sp.n_batches, sp.n_inactive) == (
        PILOT['seed'], PILOT['particles'], PILOT['batches'], PILOT['inactive'])
    assert sp.n == PILOT['batches'] - PILOT['inactive']
    assert int(sp.attrs['secondary_birth_inheritance']) == 0


def test_pilot_replica_arrays_equal_the_raw_state_point(pilot):
    """The tool's per-replica CASMO-8 arrays (replica_2001.npz) against this
    module's reading of the raw tallies: Z and 'xz' coefficients where the
    flux is positive (M1, M2, M9, M11, M29 on real data), G0 (M9, M10), the
    currents (M7, M8), k, the leakage (M30), the entropy, A/R1."""
    rep, sp = pilot['rep'], pilot['sp']
    for key, R in (('Z', 80), ('XZ', 1800)):
        e = own_coefficients(pilot['raw'][key], NEST['CASMO-8'])
        live = np.all(e['flux'] > 0, axis=1) & np.all(pilot['raw'][key]['phi_an'] > 0, axis=1)
        assert live.sum() > (30 if key == 'Z' else 300)
        for k in ('flux', 'flux_std', 'sigma_t', 'sigma_a', 'nu_sigma_f', 'v', 'D', 'D_variant',
                  'scatter', 'chi_prompt', 'chi_denominator', 'beta_region', 'lambda_region',
                  'nu_fission_rate', 'fission_production'):
            got = rep[f'{key}/CASMO-8/{k}']
            assert rel(got[live], e[k][live]) <= 1e-13, (key, k, rel(got[live], e[k][live]))
        # D and its non-nu variant differ (group 0, (n,2n))
        assert rel(e['D'][live], e['D_variant'][live]) > 1e-9
    g = own_raw_global(sp, NEST['CASMO-8'])
    for k, v in g.items():
        assert rel(rep[f'G0/CASMO-8/{k}'], v) <= 1e-13, k
    assert rel(rep['Z/CASMO-8/axial_current'], own_raw_current(sp)) <= 1e-13
    assert np.array_equal(rep['CE/k_combined'], sp.k_combined)
    assert rep['CE/leakage'][0] == pytest.approx(sp.leakage[0], rel=1e-14)
    assert rep['CE/leakage'][1] == pytest.approx(sp.leakage[1], rel=1e-10)
    assert abs(rep['CE/leakage'][0] - sp.k_collision) > 0.5
    assert np.array_equal(rep['CE/entropy'], sp.entropy)
    for key, mid, n in (('A', 13, 256), ('R1', 14, 1000)):
        for q, score in (('flux', 'flux'), ('nu_fission', 'nu-fission')):
            m, s = sp.get(mid, ('mesh', 'energy'), score, 'tracklength', (n, 8))
            assert rel(rep[f'CE/{key}_{q}'], _flipg(m, 1)) <= 1e-14
            assert rel(rep[f'CE/{key}_{q}_std'], _flipg(s, 1)) <= 1e-12


def _own_xz_rule(k0, k1, fis, phi2, sd2, nx=45, nz=40):
    fis = np.asarray(fis).reshape(nz, nx)
    phi2 = np.asarray(phi2)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel2 = np.where(phi2 > 0, np.asarray(sd2) / phi2, np.inf).reshape(nz, nx, -1)
    j0, j1 = k0 // 2, k1 // 2
    cols = [i for i in range(nx) if (fis[j0:j1 + 1, i] > 0).any()]
    lo, hi = cols[0], cols[-1]

    def ok(i):
        return bool(np.all(rel2[j0:j1 + 1, i] <= D5_REL))
    while lo > 0 and ok(lo - 1):
        lo -= 1
    while hi < nx - 1 and ok(hi + 1):
        hi += 1
    return j0, j1, lo, hi


def test_pilot_truncation_d5_and_xz(pilot):
    """D5 on the CASMO-2 Z flux of the pilot (this module's rule): slices
    20..58 (z -40 to 38 cm), fission in 20..49; the 'xz' rule: rows 10..29,
    columns 16..28; the dropped flux fractions; the kept edges."""
    rep, tz, txz = pilot['rep'], pilot['ex']['truncation']['z'], pilot['ex']['truncation']['xz']
    fis = rep['Z/CASMO-2/fission_production']
    k0, k1 = own_truncate_z(fis, rep['Z/CASMO-2/flux'], rep['Z/CASMO-2/flux_std'])
    assert (k0, k1) == (tz['k0'], tz['k1']) == (20, 58)
    assert [k for k in range(80) if fis[k] > 0][::29] == [20, 49]
    assert (tz['z_lo_cm'], tz['z_hi_cm']) == (-40.0, 38.0)
    for s in STRUCTS:
        phi = rep[f'Z/{s}/flux']
        assert np.allclose(tz['dropped_flux_fraction'][s],
                           1 - phi[k0:k1 + 1].sum(axis=0) / phi.sum(axis=0), rtol=1e-12)
    j0, j1, i0, i1 = _own_xz_rule(k0, k1, rep['XZ/CASMO-2/fission_production'],
                                  rep['XZ/CASMO-2/flux'], rep['XZ/CASMO-2/flux_std'])
    assert (j0, j1, i0, i1) == (txz['iz0'], txz['iz1'], txz['ix0'], txz['ix1'])
    assert txz['regions'] == [iz * 45 + ix for iz in range(j0, j1 + 1) for ix in range(i0, i1 + 1)]
    z = surrogate.read(pilot['export'] / 'surrogate_z_casmo-8')
    assert np.array_equal(z.z_edges_cm, -80.0 + 2.0 * np.arange(k0, k1 + 2))
    x = surrogate.read(pilot['export'] / 'surrogate_xz_casmo-8')
    assert np.array_equal(x.z_edges_cm, -80.0 + 4.0 * np.arange(j0, j1 + 2))
    assert np.array_equal(x.x_edges_cm, -90.0 + 4.0 * np.arange(i0, i1 + 2))


def _kept(pilot, layout):
    t = pilot['ex']['truncation']
    if layout == 'z':
        return np.arange(t['z']['k0'], t['z']['k1'] + 1)
    return np.asarray(t['xz']['regions'])


@pytest.mark.parametrize('s', STRUCTS)
@pytest.mark.parametrize('layout', ['z', 'xz'])
def test_pilot_artifacts_equal_the_raw_state_point(pilot, layout, s):
    """E3 and every artifact array against this module's coefficients from
    the raw tallies (condensed here for CASMO-4/2), with the chi fallback
    (zero analog prompt-nu-fission -> G0's chi-prompt) and the G0 precursor
    data; group edges decreasing; D13 labels."""
    st = surrogate.read(pilot['export'] / f'surrogate_{layout}_{s.lower()}')
    key = 'Z' if layout == 'z' else 'XZ'
    kept = _kept(pilot, layout)
    e = own_coefficients(pilot['raw'][key], NEST[s])
    g = own_raw_global(pilot['sp'], NEST[s])
    assert st.n_regions == kept.size and st.groups == NG[s]
    assert np.array_equal(st.group_edges_ev, msr_edges(s))
    fb = e['chi_denominator'][kept] == 0
    assert np.array_equal(st.chi_fallback, fb)
    chi = e['chi_prompt'][kept].copy()
    chi[fb] = g['chi_prompt']
    assert rel(st.chi_prompt, chi) <= 1e-12
    for k in ('flux', 'flux_std', 'sigma_t', 'sigma_a', 'nu_sigma_f', 'v', 'D', 'scatter',
              'beta_region', 'lambda_region', 'fission_production'):
        assert rel(getattr(st, k), e[k][kept]) <= 1e-12, (k, rel(getattr(st, k), e[k][kept]))
    for k in ('beta', 'chi_delayed', 'lambda'):
        assert rel(getattr(st, 'lambda_' if k == 'lambda' else k), g[k]) <= 1e-12, k
    if layout == 'z':
        J = own_sum(own_raw_current(pilot['sp']), NEST[s], 1)
        assert rel(st.axial_current, J[kept[0]:kept[-1] + 2]) <= 1e-12
        # leakage out of both faces of the kept slab, every group summed
        assert st.axial_current[0].sum() < 0 < st.axial_current[-1].sum()
    lab = st.labels()
    assert lab['model_fidelity'] == D13_MODEL and lab['generator'] == 'openmc.mgxs'
    assert lab['surrogate_sha256'] == st.sha256 and len(lab['approximations']) == 9
    prov = st.metadata()['provenance']
    assert prov['seeds'] == [PILOT['seed']] and prov['statepoint_sha256'] == [
        sha256(pilot['statepoint'])]
    assert prov['host'] == 'tnas' and prov['openmc_commit'] == CARD_PINS['commit_hash_printed']


def test_pilot_orientation_and_physics(pilot):
    """Real-data readings that a reversed group order (M1), a transposed
    scatter (M2) or a scrambled beta (M9) would break: chi-prompt above
    5.53 keV; no scatter into the top group, downscatter 0 -> 1 everywhere;
    beta by fissioning group (fast > thermal, thermal ~ 0.0065); lambda the
    6-group values within 10 %, increasing."""
    st = surrogate.read(pilot['export'] / 'surrogate_z_casmo-8')
    assert np.all(st.chi_prompt[:, :3].sum(axis=1) > 1 - 1e-9)
    assert np.all(st.chi_prompt[:, 4:] == 0.0)
    assert np.all(st.scatter[:, 0, 1:] == 0.0) and np.all(st.scatter[:, 1, 0] > 0)
    bsum = st.beta.sum(axis=0)
    assert bsum[0] > 1.5 * bsum[-1] and np.all(np.abs(bsum[3:] - 0.0065) < 0.0006)
    assert np.all(np.diff(st.lambda_) > 0)
    assert np.allclose(st.lambda_, LAM6, rtol=0.1)
    assert np.all(st.v[:, :-1] > st.v[:, 1:])            # faster in higher groups


def _own_e4(rep):
    """E4 (a)-(d) with this module's code on one replica's arrays."""
    out = {'a': 0.0}
    for lkey in ('Z', 'XZ'):
        f = {k: rep[f'{lkey}/CASMO-8/{k}'] for k in
             ('nu_sigma_f', 'nu_sigma_f_flux', 'sigma_t', 'flux', 'sigma_a', 'sigma_a_flux',
              'scatter', 'scatter_flux')}
        for s in ('CASMO-4', 'CASMO-2'):
            c = {k: rep[f'{lkey}/{s}/{k}'] for k in f}
            for q, w in (('nu_sigma_f', 'nu_sigma_f_flux'), ('sigma_t', 'flux'),
                         ('sigma_a', 'sigma_a_flux')):
                out['a'] = max(out['a'], rel(c[q] * c[w], own_sum(f[q] * f[w], NEST[s], 1)))
            rate = f['scatter'] * f['scatter_flux'][:, None, :]
            want = own_sum(own_sum(rate, NEST[s], 1), NEST[s], 2)
            out['a'] = max(out['a'], rel(c['scatter'] * c['scatter_flux'][:, None, :], want))
    b = 0.0
    for q in ('flux', 'nu_fission_rate'):
        z = rep[f'Z/CASMO-8/{q}']
        xz = rep[f'XZ/CASMO-8/{q}'].reshape(40, 45, 8).sum(axis=1)
        zz = z[0::2] + z[1::2]
        b = max(b, max(rel(zz[:, g], xz[:, g]) for g in range(8)))
    out['b'] = b
    zs, g0 = rep['Z/CASMO-8/nu_fission_rate'].sum(axis=0), rep['G0/CASMO-8/nu_fission_rate']
    out['c'] = float(np.max(np.abs(zs - g0) / np.abs(g0)))
    d = 0.0
    for s in STRUCTS:
        for lkey in ('Z', 'XZ'):
            chi, den = rep[f'{lkey}/{s}/chi_prompt'], rep[f'{lkey}/{s}/chi_denominator']
            d = max(d, float(np.max(np.abs(chi[den > 0].sum(axis=1) - 1.0))))
        d = max(d, abs(rep[f'G0/{s}/chi_prompt'].sum() - 1.0),
                float(np.max(np.abs(rep[f'G0/{s}/chi_delayed'].sum(axis=1) - 1.0))))
    out['d'] = d
    return out


def test_pilot_e4_identities(pilot):
    """E4 (a)-(d) recomputed here on the pilot's replica arrays: each
    identity holds far inside its tolerance (pilot: a 3e-16, b 1.7e-15,
    c 1.5e-15, d 2.4e-14 in check.json), and check.json's values agree."""
    mine = _own_e4(pilot['rep'])
    rec = pilot['chk']['results']['E4']['replicas'][0]['max']
    for k, tol in E4_TOL.items():
        assert mine[k] <= tol / 10, (k, mine[k])
        assert rec[k] <= tol / 10
        assert mine[k] == pytest.approx(rec[k], rel=0.5, abs=1e-15)
    assert pilot['chk']['results']['E4']['pass'] is True


def test_pilot_b1_reported(pilot):
    """E5 (reported; the gate is R2 in P3): B1 with the column sum (the
    out-scatter of scatter[to, from]) on the kept Z CASMO-8 regions,
    recomputed here; check.json's m, z_crit, max |Z| and count agree. The
    pilot reads max |Z| = 10.3 against z_crit(312) = 4.657, 12 of 312
    above, every one with r > 0; the row sum (M21) reads 33.8."""
    st = surrogate.read(pilot['export'] / 'surrogate_z_casmo-8')
    r = st.sigma_a + st.scatter.sum(axis=1) - st.sigma_t
    se = np.sqrt(st.sigma_a_std ** 2 + (st.scatter_std ** 2).sum(axis=1) + st.sigma_t_std ** 2)
    z = r / se
    e5 = pilot['chk']['results']['E5']
    m = z.size
    assert e5['m'] == m == st.n_regions * 8
    assert e5['z_crit'] == pytest.approx(_own_zcrit(m), rel=1e-12)
    assert e5['max_abs_Z'] == pytest.approx(float(np.max(np.abs(z))), rel=1e-12)
    assert e5['n_above_z_crit'] == int(np.sum(np.abs(z) > _own_zcrit(m)))
    assert np.median(np.abs(z)) < 1.0
    zrow = (st.sigma_a + st.scatter.sum(axis=2) - st.sigma_t) / se
    assert np.max(np.abs(zrow)) > 2 * np.max(np.abs(z))


def test_pilot_run_records_e1_e2_e7_e8(pilot):
    """E1: the run record's pins equal the card's and PINS, the run on tnas
    with 12 threads; run_info's binary agrees. E2: the run directory's deck
    files are F3.1's; settings.xml holds the pilot budget, the entropy mesh
    and the opt-in off. E7: r_p over all batches from the state point's
    runtime, T3 = 5 x 5e4 x 150 / r_p <= 4 h (3.88 h). E8: <= 8e9 B.
    Skipped when the record's build record is absent or unreadable."""
    _need_build_record(pilot)
    d = pilot['run']
    rec = json.loads((d / 'mgxs_run.json').read_text())
    info = json.loads((d / 'run_info.json').read_text())
    got = rec['pins']['got']
    assert rec['pins']['pass'] is True and rec['error'] is None and rec['host'] == 'tnas'
    assert rec['OMP_NUM_THREADS'] == '12' and info['OMP_NUM_THREADS'] == '12'
    for k, pre in CARD_PINS.items():
        assert got[k].startswith(pre) and got[k] == TM.PINS[k], k
    assert info['openmc_binary']['sha256'] == got['executable_sha256']
    assert info['openmc_binary']['libopenmc']['sha256'] == got['libopenmc_sha256']
    assert info['openmc_binary']['commit_hash_printed'] == got['commit_hash_printed']
    assert info['cross_sections']['sha256'] == got['cross_sections_sha256']
    assert sha256(pilot['build_record']) == TM.PINS['build_record_sha256']
    br = json.loads(pilot['build_record'].read_text())
    assert br['sha256']['prefix_bin'] == got['executable_sha256']
    assert br['sha256']['prefix_lib'] == got['libopenmc_sha256']
    assert br['branch_head'] == got['commit_hash_printed']
    for n in ('geometry.xml', 'materials.xml'):
        assert sha256(d / n) == TM.KNOWN_DECKS['TRIGA-OpenMC_v0'][n] == sha256(TRIGA / n)
    spec = json.loads((d / 'mgxs_spec.json').read_text())
    assert spec['deck_files_sha256'] == TM.KNOWN_DECKS['TRIGA-OpenMC_v0']
    root = ET.parse(d / 'settings.xml').getroot()
    assert [root.findtext(t) for t in ('particles', 'batches', 'inactive', 'seed')] == [
        str(PILOT[k]) for k in ('particles', 'batches', 'inactive', 'seed')]
    assert root.findtext('secondary_birth_inheritance').strip() == 'false'
    mid = root.findtext('entropy_mesh').strip()
    mesh = [m for m in root.findall('mesh') if m.get('id') == mid][0]
    assert mesh.findtext('dimension').split() == ['8', '8', '4']
    sp = pilot['sp']
    t = sp.runtime['inactive batches'] + sp.runtime['active batches']
    r_p = PILOT['particles'] * PILOT['batches'] / t
    T3 = 5 * 5e4 * 150 / r_p
    e7 = pilot['chk']['results']['E7']
    assert e7['T3_h_worst'] == pytest.approx(T3 / 3600.0, rel=1e-9)
    assert T3 <= E7_CAP_H * 3600.0 and 3.8 < T3 / 3600.0 < 3.95
    rss = rec['peak_rss_children_bytes']
    assert 0 < rss <= E8_LIMIT
    assert pilot['chk']['results']['E8']['replicas'][0]['peak_rss_bytes'] == rss


def test_pilot_check_record(pilot):
    """The check record of the pilot: every verdict true, its manifest
    names check.json by sha256, E3 six artifacts, E6 bitwise."""
    chk = pilot['chk']
    assert chk['pass'] is True
    assert chk['verdicts'] == {k: True for k in ('E1', 'E2', 'E3', 'E4', 'E6', 'E7', 'E8')}
    assert len(chk['results']['E3']['artifacts']) == 6
    assert all(a['unequal'] == [] for a in chk['results']['E6']['artifacts'])
    man = json.loads((pilot['check'] / 'manifest.json').read_text())
    assert man['files_sha256'] == {'check.json': sha256(pilot['check'] / 'check.json')}
    assert chk['export_manifest_sha256'] == sha256(pilot['export'] / 'manifest.json')


@pytest.mark.parametrize('name', [f'surrogate_{l}_{s.lower()}' for l in ('z', 'xz')
                                  for s in STRUCTS])
def test_pilot_e6_round_trip_bitwise(pilot, tmp_path, name):
    """E6 (P1 C1.1 on real data): each artifact read, written again and read
    back: every array bitwise, the same sha256 and npz bytes; a second write
    into the same directory refused; roundtrip_check agrees."""
    st = surrogate.read(pilot['export'] / name)
    st.write(tmp_path / name)
    back = surrogate.read(tmp_path / name)
    a, b = st.arrays(), back.arrays()
    assert set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    assert back.sha256 == st.sha256
    assert sha256(tmp_path / name / 'surrogate.npz') == sha256(pilot['export'] / name /
                                                                'surrogate.npz')
    with pytest.raises(FileExistsError):
        st.write(tmp_path / name)
    rt = TM.roundtrip_check(st, tmp_path / name)
    assert rt['pass'] is True and rt['unequal'] == []


def _fresh_pair(pilot):
    if pilot['pair'] != 'export_ce74f36':
        pytest.skip('the export and check written by ce74f36 are absent')


def test_pilot_fresh_export_lists_every_file_and_keeps_the_bytes(pilot):
    """The export written by ce74f36 (REV-21a9fdd-01 on the record): its
    manifest lists every file but itself, the six surrogate_*/manifest.json
    and ce_reference_replica_se.npz included (17), and the fixed manifest
    check accepts it; every file the first export's manifest lists, but
    export.json, has the same bytes in it (ce_reference.npz too: the
    replica standard errors went into their own file; S7 on real data)."""
    _fresh_pair(pilot)
    d = pilot['export']
    listed = json.loads((d / 'manifest.json').read_text())['files_sha256']
    files = {p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}
    assert set(listed) == files - {'manifest.json'} and len(listed) == 17
    assert {f'surrogate_{l}_{s.lower()}/manifest.json' for l in ('z', 'xz') for s in STRUCTS} \
        <= set(listed)
    assert 'ce_reference_replica_se.npz' in listed
    TM._verify_manifest(d)
    first = pilot['first_export'] / 'manifest.json'
    if readable_file(first):
        old = json.loads(first.read_text())['files_sha256']
        assert len(old) == 10
        for n, h in old.items():
            if n != 'export.json':
                assert listed[n] == h, n


def test_pilot_replica_standard_errors_one_replica(pilot):
    """R6 on the one-replica pilot (S4, S8 on real data): every replica
    standard error is NaN with n_replicas 1, the keys are SE_KEYS (each a
    CE reference key; 0-d for k, the leakage and the entropy, else the CE
    array's shape); export.json's statistics block agrees."""
    _fresh_pair(pilot)
    se = load_npz(pilot['export'] / 'ce_reference_replica_se.npz')
    ce = load_npz(pilot['export'] / 'ce_reference.npz')
    assert set(se) == SE_KEYS | {'n_replicas'} and int(se['n_replicas']) == 1
    assert set(ce) == CE_REFERENCE_KEYS
    for k in SE_KEYS:
        assert se[k].shape == (() if k in SE_SCALARS else ce[k].shape), k
        assert np.all(np.isnan(se[k])), k
    rse = pilot['ex']['statistics']['replica_standard_errors']
    assert rse['n_replicas'] == 1 and rse['keys'] == sorted(SE_KEYS)
    assert rse['file'] == 'ce_reference_replica_se.npz'


def test_pilot_fresh_export_ran_the_committed_tool(pilot):
    """REV-21a9fdd-02 on the record: the export and check written by
    ce74f36 record head_copy equal, HEAD at ce74f36 tracking the running
    path, and the running sha256 is that of ce74f36's blob of the tool
    (read here from git where the commit is present)."""
    _fresh_pair(pilot)
    blob = _git_blob(f'{FRESH_COMMIT}:tools/mgxs_surrogate.py')
    for rec in (pilot['ex'], pilot['chk']):
        tr = rec['tool_record']
        h = tr['head_copy']
        assert h['equal'] is True and h['head_path_is_running_path'] is True
        assert h['repo_head'] == FRESH_COMMIT == tr['repo_head'] and tr['repo_dirty'] is False
        assert h['running_sha256'] == h['head_sha256'] == tr['sha256']
        if blob is not None:
            assert h['running_sha256'] == _sha(blob)


# ================================================================== 7. P3a on the pilot

# the record of record (REV-a4505ef-01): the verifier's re-export from a
# clean --no-local clone at a4505ef (the P3a tests' commit; its tool is
# 4478096's blob); the implementer's earlier re-export, written while the
# tool was uncommitted (repo_dirty, head_copy not equal), stays history
_P3A_REL = Path('wp2_surrogate') / '2026-10-17' / 'p3a-verifier-r1'
_P3A_HISTORY_REL = Path('wp2_surrogate') / '2026-10-17' / 'p3a-pilot' / 'tool_bc986be4'
P3A_RECORD_COMMIT = 'a4505ef3f1bb0947a87b554aaccfc242a25ae527'
P3A_TOOL_SHA256 = 'bc986be465174024a2c0d610002bba3f262a111ab5d8d892be4db6a0ea9c5d09'
# the P3a record's pilot faces: D5 at pilot statistics keeps slices 20..58
PILOT_K = (20, 58)


def _intact(d: Path) -> None:
    """Every file d's manifest lists has the listed sha256 (read only)."""
    man = json.loads((d / 'manifest.json').read_text())
    for n, want in man['files_sha256'].items():
        assert sha256(d / n) == want, f'{d / n} changed'


def _p3a_dir(pilot, rel: Path = _P3A_REL) -> Path | None:
    """The P3a record under the pilot's 00runs (default the record of
    record; rel = _P3A_HISTORY_REL the earlier one), or None when any file
    read here is absent or unreadable (outside the repository: never an
    error)."""
    d = pilot['base'] / rel
    ok = all(readable_file(d / x / 'manifest.json') for x in ('export', 'check')) and all(
        readable_file(d / 'generate_a7' / n) for n in ('settings.xml', 'tallies.xml',
                                                        'mgxs_spec.json'))
    return d if ok else None


def own_raw_d4(sp: RawSP, mesh: int, R: int) -> dict:
    """D4''s inputs read here from the raw state point (h5py), CASMO-8,
    msrnoise order, each with its batch std: the tracklength flux and total
    rate; sigma_t = total / phi with openmc's tally-division std |sigma_t|
    sqrt((std t / t)^2 + (std phi / phi)^2) (0 without flux); the analog
    nu-scatter P0 rate [r, to, from] (raw [r, from, to], both energy axes
    ascending); the analog P1 bins of the nu-scatter and scatter scatter-1
    tallies (energyout axis ascending)."""
    G = 8
    e = {}
    for k, score in (('flux', 'flux'), ('total', 'total')):
        m, sd = sp.get(mesh, ('mesh', 'energy'), score, 'tracklength', (R, G))
        e[k], e[k + '_std'] = _flipg(m, 1), _flipg(sd, 1)
    live = (e['flux'] > 0) & (e['total'] > 0)
    st, sts = np.zeros((R, G)), np.zeros((R, G))
    st[live] = e['total'][live] / e['flux'][live]
    sts[live] = st[live] * np.sqrt((e['total_std'][live] / e['total'][live]) ** 2
                                   + (e['flux_std'][live] / e['flux'][live]) ** 2)
    e['sigma_t'], e['sigma_t_std'] = st, sts
    m, sd = sp.get(mesh, ('mesh', 'energy', 'energyout', 'legendre'), 'nu-scatter', 'analog',
                   (R, G, G, 1))
    for k, a in (('nu_scatter_rate', m), ('nu_scatter_rate_std', sd)):
        e[k] = np.swapaxes(a[..., 0][:, ::-1, ::-1], 1, 2)
    for k, score in (('p1_nu_scatter_rate', 'nu-scatter'), ('p1_scatter_rate', 'scatter')):
        m, sd = sp.get(mesh, ('mesh', 'energyout', 'legendre'), score, 'analog', (R, G, 2))
        e[k], e[k + '_std'] = _flipg(m[..., 1], 1), _flipg(sd[..., 1], 1)
    return e


def own_pilot_d4(raw: dict) -> dict:
    """{structure: {scatter, D, D_variant_tl (+ _std), nu_scatter_rate}}
    of one layout by this module's D4' from own_raw_d4."""
    f = {k: raw[k] for k in ('nu_scatter_rate', 'nu_scatter_rate_std', 'flux', 'flux_std')}
    f['scatter'], f['scatter_std'] = own_d4_scatter(raw['nu_scatter_rate'],
                                                    raw['nu_scatter_rate_std'], raw['flux'],
                                                    raw['flux_std'])
    for name, p1 in (('D', 'p1_nu_scatter_rate'), ('D_variant_tl', 'p1_scatter_rate')):
        f[name], f[name + '_std'] = own_d4_diffusion(raw['sigma_t'], raw['sigma_t_std'], raw[p1],
                                                     raw[p1 + '_std'], raw['flux'],
                                                     raw['flux_std'])
    return {s: (f if s == 'CASMO-8' else own_d4_condense(f, NEST[s])) for s in STRUCTS}


@pytest.fixture(scope='module')
def p3a(pilot):
    """The P3a record of record, the re-export of the pilot state point by
    the P3a tool (bc986be4) from a clean clone at a4505ef: export, check
    and generate_a7 (read only, every listed file intact before and
    after); this module's D4' from the raw tallies; skipped without the
    record (absent or unreadable)."""
    d = _p3a_dir(pilot)
    if d is None:
        pytest.skip('the P3a record of record (00runs/wp2_surrogate/2026-10-17/'
                    'p3a-verifier-r1) is absent or unreadable')
    for x in ('export', 'check'):
        _intact(d / x)
    r = {'dir': d, 'export': d / 'export', 'check': d / 'check', 'gen': d / 'generate_a7'}
    r['ex'] = json.loads((r['export'] / 'export.json').read_text())
    r['chk'] = json.loads((r['check'] / 'check.json').read_text())
    r['rep'] = {k.replace('__', '/'): v for k, v in load_npz(r['export'] / 'replica_2001.npz')
                .items()}
    r['var'] = load_npz(r['export'] / 'variants.npz')
    r['raw'] = {'Z': own_raw_d4(pilot['sp'], 11, 80), 'XZ': own_raw_d4(pilot['sp'], 12, 1800)}
    r['d4'] = {k: own_pilot_d4(v) for k, v in r['raw'].items()}
    yield r
    for x in ('export', 'check'):
        _intact(d / x)


def test_p3a_record_is_the_p3a_tool_on_the_pilot(pilot, p3a):
    """The P3a record: export and check written by the P3a tool (sha256
    bc986be4..., the file committed at 4478096 and unchanged at a4505ef),
    from the P2 pilot run (its state point, spec, run_info and run record
    by sha256), one replica; phase P3a as given; check names the export
    manifest."""
    for rec in (p3a['ex'], p3a['chk']):
        assert rec['tool_record']['sha256'] == P3A_TOOL_SHA256 and rec['phase'] == 'P3a'
    blob = _git_blob(f'{P3A_FIRST}:tools/mgxs_surrogate.py')
    if blob is not None:
        assert _sha(blob) == P3A_TOOL_SHA256
    r0, p0 = p3a['ex']['replicas'], pilot['ex']['replicas'][0]
    assert len(r0) == 1
    for k in ('seed', 'statepoint_sha256', 'summary_sha256', 'spec_sha256', 'run_info_sha256',
              'mgxs_run_sha256'):
        assert r0[0][k] == p0[k], k
    assert r0[0]['statepoint_sha256'] == sha256(pilot['statepoint'])
    assert p3a['chk']['export_manifest_sha256'] == sha256(p3a['export'] / 'manifest.json')


def test_p3a_record_ran_the_committed_tool(p3a):
    """REV-a4505ef-01: the record of record names a commit. Its export,
    check and generate_a7 records hold head_copy equal (the running file is
    HEAD's blob of the tool at the running path, no head_reason), HEAD
    a4505ef, the tracked files clean (repo_dirty false), and the running
    sha256 equals HEAD's blob's and the P3a tool's; where a4505ef is in
    git, its blob of the tool has that sha256."""
    spec = json.loads((p3a['gen'] / 'mgxs_spec.json').read_text())
    for rec in (p3a['ex'], p3a['chk'], spec):
        tr = rec['tool_record']
        h = tr['head_copy']
        assert h['equal'] is True and h['head_path_is_running_path'] is True
        assert h['head_reason'] is None and tr['repo_unavailable_reason'] is None
        assert h['repo_head'] == P3A_RECORD_COMMIT == tr['repo_head']
        assert tr['repo_dirty'] is False
        assert h['running_sha256'] == h['head_sha256'] == tr['sha256'] == P3A_TOOL_SHA256
        assert h['head_path'] == h['running_path_in_repo'] == 'tools/mgxs_surrogate.py'
        assert h['repo'] == tr['repo'] and h['running_path'] == tr['path']
    blob = _git_blob(f'{P3A_RECORD_COMMIT}:tools/mgxs_surrogate.py')
    if blob is not None:
        assert _sha(blob) == P3A_TOOL_SHA256


def test_p3a_earlier_record_is_history(pilot, p3a):
    """The implementer's earlier re-export (p3a-pilot/tool_bc986be4; skipped
    when absent or unreadable) stays history: the same tool sha256, run
    while the tool was uncommitted (HEAD the base de2b245, repo_dirty true,
    head_copy not equal); its export lists the record of record's files
    with the same sha256 but export.json (the tool record, the paths, the
    time), every listed file intact; its check results and verdicts equal
    the record's; generate_a7 wrote the same deck, settings and tallies."""
    d = _p3a_dir(pilot, _P3A_HISTORY_REL)
    if d is None:
        pytest.skip('the earlier P3a re-export (00runs/wp2_surrogate/2026-10-17/p3a-pilot/'
                    'tool_bc986be4) is absent or unreadable')
    for x in ('export', 'check'):
        _intact(d / x)
    old = json.loads((d / 'export' / 'manifest.json').read_text())['files_sha256']
    new = json.loads((p3a['export'] / 'manifest.json').read_text())['files_sha256']
    assert set(old) == set(new) and len(new) == 17
    assert [n for n in new if old[n] != new[n]] == ['export.json']
    ex = json.loads((d / 'export' / 'export.json').read_text())
    chk = json.loads((d / 'check' / 'check.json').read_text())
    for rec in (ex, chk):
        tr = rec['tool_record']
        assert tr['sha256'] == P3A_TOOL_SHA256 and rec['phase'] == 'P3a'
        assert tr['repo_head'] == P3A_BASE and tr['repo_dirty'] is True
        assert tr['head_copy']['equal'] is False
        assert tr['head_copy']['head_sha256'] != P3A_TOOL_SHA256
    assert chk['results'] == p3a['chk']['results'] and chk['verdicts'] == p3a['chk']['verdicts']
    for n in ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml'):
        assert sha256(d / 'generate_a7' / n) == sha256(p3a['gen'] / n), n


def test_p3a_record_reads_as_absent_when_unreadable(tmp_path):
    """The CI rule of 2026-10-17 on the P3a record path (outside the
    repository): a record laid out like the record of record is found; one
    behind a directory the running user cannot traverse, or with a file it
    cannot read, is None without an error, and so is a missing one."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    base = tmp_path / 'runs'
    d = base / _P3A_REL
    files = [d / x / 'manifest.json' for x in ('export', 'check')] + [
        d / 'generate_a7' / n for n in ('settings.xml', 'tallies.xml', 'mgxs_spec.json')]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('{}')
    pilot = {'base': base}
    assert _p3a_dir(pilot) == d and _p3a_dir(pilot, _P3A_HISTORY_REL) is None
    try:
        os.chmod(d, 0o600)                              # no x: not traversable
        assert _p3a_dir(pilot) is None
        os.chmod(d, 0o700)
        for f in files:
            os.chmod(f, 0o000)                          # one file not readable
            assert _p3a_dir(pilot) is None, f
            os.chmod(f, 0o600)
        assert _p3a_dir(pilot) == d
        files[-1].unlink()
        assert _p3a_dir(pilot) is None
    finally:
        os.chmod(d, 0o700)
        for f in files:
            if f.exists():
                os.chmod(f, 0o600)


def test_p3a_a1_d4_prime_from_the_raw_tallies(pilot, p3a):
    """A1: every Z and 'xz' artifact's scatter and D (CASMO-8, -4, -2; the
    kept regions) equal D4' recomputed here from the raw state-point
    tallies, values within 1e-13 and _std within 1e-12 (abs-max per array);
    so do the replica arrays over every region (empty bins 0) with
    D_variant_tl and the raw rates, and the variant
    D_diffusion_coefficient_tl. The std of sigma_t this module derives
    (openmc's tally division) is the tool's within 1e-12."""
    rep, var = p3a['rep'], p3a['var']
    for key in ('Z', 'XZ'):
        raw = p3a['raw'][key]
        assert rel(rep[f'{key}/CASMO-8/sigma_t'], raw['sigma_t']) <= 1e-13
        assert rel(rep[f'{key}/CASMO-8/sigma_t_std'], raw['sigma_t_std']) <= 1e-12
        for k in ('nu_scatter_rate', 'p1_nu_scatter_rate', 'p1_scatter_rate'):
            assert rel(rep[f'{key}/CASMO-8/{k}'], raw[k]) <= 1e-13, (key, k)
            assert rel(rep[f'{key}/CASMO-8/{k}_std'], raw[k + '_std']) <= 1e-12, (key, k)
        for s in STRUCTS:
            want = p3a['d4'][key][s]
            for k in D4_KEYS:
                tol = 1e-12 if k.endswith('_std') else 1e-13
                got = rep[f'{key}/{s}/{k}']
                assert np.all(np.isfinite(got)) and rel(got, want[k]) <= tol, (key, s, k,
                                                                               rel(got, want[k]))
            if s != 'CASMO-8':
                assert rel(rep[f'{key}/{s}/nu_scatter_rate'], want['nu_scatter_rate']) <= 1e-13
            layout = 'z' if key == 'Z' else 'xz'
            kept = _kept(pilot, layout)
            st = surrogate.read(p3a['export'] / f'surrogate_{layout}_{s.lower()}')
            for k in ('scatter', 'D'):
                assert rel(getattr(st, k), want[k][kept]) <= 1e-13, (layout, s, k)
                assert rel(getattr(st, k + '_std'), want[k + '_std'][kept]) <= 1e-12, (layout, s, k)
            vk = f'{layout}__{s}__D_diffusion_coefficient_tl'
            assert rel(var[vk], want['D_variant_tl'][kept]) <= 1e-13
            assert rel(var[vk + '_std'], want['D_variant_tl_std'][kept]) <= 1e-12
    # the record's D4' differs from the openmc.mgxs form (air: the analog flux)
    z8 = surrogate.read(p3a['export'] / 'surrogate_z_casmo-8')
    assert rel(z8.scatter, var['z__CASMO-8__scatter_openmc_mgxs']) > 1e-3


def test_p3a_a2_the_rest_is_p2s(pilot, p3a):
    """A2: the variants scatter_openmc_mgxs and D_openmc_mgxs (+ _std) are
    bitwise export_ce74f36's artifact scatter and D, D_diffusion_coefficient
    (+ _std) its variant; every other artifact array is bitwise P2's; the
    truncation records are equal; the replica arrays hold every P2 array
    bitwise (P2's scatter and D under their *_openmc_mgxs names); the CE
    reference and its replica standard errors are byte-identical."""
    _fresh_pair(pilot)
    old, new = pilot['export'], p3a['export']
    ovar = load_npz(old / 'variants.npz')
    nvar = p3a['var']
    for layout in ('z', 'xz'):
        for s in STRUCTS:
            a = surrogate.read(old / f'surrogate_{layout}_{s.lower()}').arrays()
            b = surrogate.read(new / f'surrogate_{layout}_{s.lower()}').arrays()
            assert set(a) == set(b)
            for k in a:
                if k in ('scatter', 'scatter_std', 'D', 'D_std'):
                    vn = f'{layout}__{s}__{k.split("_")[0]}_openmc_mgxs' + (
                        '_std' if k.endswith('_std') else '')
                    assert same(nvar[vn], a[k]), vn
                    assert not same(b[k], a[k]), (layout, s, k)
                else:
                    assert same(b[k], a[k]), (layout, s, k)
            for suf in ('', '_std'):
                k = f'{layout}__{s}__D_diffusion_coefficient{suf}'
                assert same(nvar[k], ovar[k]), k
    assert p3a['ex']['truncation'] == pilot['ex']['truncation']
    orep = pilot['rep']
    for k, v in orep.items():
        name = k.rsplit('/', 1)[-1]
        if k.startswith(('Z/', 'XZ/')) and name in ('scatter', 'scatter_std', 'D', 'D_std'):
            q, suf = name.split('_')[0], ('_std' if name.endswith('_std') else '')
            assert same(p3a['rep'][k.rsplit('/', 1)[0] + f'/{q}_openmc_mgxs{suf}'], v), k
        else:
            assert same(p3a['rep'][k], v), k
    for n in ('ce_reference.npz', 'ce_reference_replica_se.npz'):
        assert sha256(new / n) == sha256(old / n), n


def test_p3a_a3_b1_on_both_forms(pilot, p3a):
    """A3: B1 recomputed here on the P3a record's Z CASMO-8 artifact (D4'):
    max |Z| <= z_crit(312) = 4.657 (1.053 at the record), none above; the
    same on the openmc.mgxs variant reproduces P2's 10.295, 12 of 312,
    within 1e-12 relative; check.json reports both."""
    _fresh_pair(pilot)
    st = surrogate.read(p3a['export'] / 'surrogate_z_casmo-8')
    var = p3a['var']
    zc = _own_zcrit(312)
    out = {}
    for form, sc, scs in (('record', st.scatter, st.scatter_std),
                          ('variant', var['z__CASMO-8__scatter_openmc_mgxs'],
                           var['z__CASMO-8__scatter_openmc_mgxs_std'])):
        r = st.sigma_a + sc.sum(axis=1) - st.sigma_t
        se = np.sqrt(st.sigma_a_std ** 2 + (scs ** 2).sum(axis=1) + st.sigma_t_std ** 2)
        z = r / se
        assert z.size == 312
        out[form] = (float(np.max(np.abs(z))), int(np.sum(np.abs(z) > zc)))
    assert out['record'][0] <= zc and out['record'][1] == 0
    assert out['record'][0] == pytest.approx(1.053, abs=5e-4)
    p2 = pilot['chk']['results']['E5']
    assert out['variant'][0] == pytest.approx(p2['max_abs_Z'], rel=1e-12)
    assert out['variant'][1] == p2['n_above_z_crit'] == 12
    assert p2['max_abs_Z'] == pytest.approx(10.295, abs=5e-4)
    e5 = p3a['chk']['results']['E5']
    assert e5['m'] == 312 and e5['z_crit'] == pytest.approx(zc, rel=1e-12)
    assert e5['max_abs_Z'] == pytest.approx(out['record'][0], rel=1e-12)
    assert e5['n_above_z_crit'] == 0
    assert e5['openmc_mgxs']['max_abs_Z'] == pytest.approx(p2['max_abs_Z'], rel=1e-12)
    assert e5['openmc_mgxs']['n_above_z_crit'] == 12


def test_p3a_a4_e7_prime_from_the_runtime(pilot, p3a):
    """A4: E7' for B0 from the state point's own runtime (h5py), in exact
    arithmetic: r_in = 12284.589, r_act = 1508.9528, t_0 = 8.8803 s, T' =
    17629.72 s = 4.897 h at the card's printed precision, and check.json's
    values within 1e-12 of this module's; E7 (the P2 formula) 13952.1 s,
    reported; the checkpoint 5 x t_tot = 1532.6 s, no stop."""
    rt = pilot['sp'].runtime
    r_in, r_act, t0, T, one = own_e7_prime(PILOT['particles'], PILOT['batches'],
                                           PILOT['inactive'], rt, E7P_B0)
    for got, pr, dec in ((r_in, 'r_in', 3), (r_act, 'r_act', 4), (t0, 't_0', 4), (T, 'T', 2)):
        assert round(float(got), dec) == A4_PRINTED[pr], pr
    assert round(float(T) / 3600.0, 3) == A4_PRINTED['T_h']
    x = p3a['chk']['results']['E7_prime']
    rec = x['replicas'][0]
    for got, want in ((rec['r_in_per_s'], r_in), (rec['r_act_per_s'], r_act), (rec['t_0_s'], t0),
                      (rec['T_s'], T), (rec['T_one_replica_s'], one), (x['T_s_worst'], T)):
        assert got == pytest.approx(float(want), rel=1e-12)
    assert x['budget'] == list(E7P_B0) and x['cap_s'] == E7P_CAP_S and x['within_cap'] is True
    assert rec['checkpoint']['n_times_t_tot_s'] == pytest.approx(5 * rt['total'], rel=1e-15)
    assert x['checkpoint_stop_for_owner'] is False
    F = fractions.Fraction
    T3 = F(5 * 50000 * 150) / (F(PILOT['particles'] * PILOT['batches'])
                               / (F(rt['inactive batches']) + F(rt['active batches'])))
    assert round(float(T3), 1) == A4_PRINTED['E7']
    e7 = p3a['chk']['results']['E7']
    assert e7['reported'] is True and e7['replicas'][0]['T3_s'] == pytest.approx(float(T3),
                                                                                 rel=1e-12)


E1_P3B_KEYS = {'export_build', 'replicas', 'rule', 'pass'}
E1_P3B_REPLICA_KEYS = {'seed', 'build', 'pins_pass', 'got', 'expected', 'equal_to_build_pins'}


def _assert_results_are_p3as(mine: dict, theirs: dict, build: str = 'p7b2') -> None:
    """B2's check reading (P3 addendum 2): P3b's check results of a p7b2
    export deep-equal P3a's but for E1's build fields: every other result
    equal (E7_prime without E7c, which a p7b2 export does not report), and
    E1 written in P3a's form ('equal_to_PINS' for P3b's
    'equal_to_build_pins', no build, expected, export_build or rule) equal to
    P3a's E1, with those fields naming the build and its pins."""
    assert set(mine) == set(theirs)
    assert {k: v for k, v in mine.items() if k != 'E1'} == {
        k: v for k, v in theirs.items() if k != 'E1'}
    assert 'E7c' not in mine['E7_prime']
    e1 = mine['E1']
    assert set(e1) == E1_P3B_KEYS and e1['export_build'] == build
    p3a_form = {'pass': e1['pass'], 'replicas': []}
    for r in e1['replicas']:
        assert set(r) == E1_P3B_REPLICA_KEYS and r['build'] == build
        assert r['expected'] == dict(TM.BUILDS[build])
        p3a_form['replicas'].append({'seed': r['seed'], 'pins_pass': r['pins_pass'],
                                     'got': r['got'], 'equal_to_PINS': r['equal_to_build_pins']})
    assert p3a_form == theirs['E1']


def test_p3a_a5_verdict_and_a6_e4a_both_forms(pilot, p3a, tmp_path, capsys):
    """A5: the record's verdict is exactly E1, E2, E3, E4, E6, E8, all
    true, exit 0 (E7, E7' reported); check of the record's export by the
    running tool (no openmc) exits 0 with results equal to the record's but
    for E1's build fields (retargeted at P3b, B2: P3 addendum 2 item 4
    judges each replica against the build its run record names, p7b2 for
    this record made before P3b; _assert_results_are_p3as). A6: E4(a) <=
    1e-12 on both scatter forms with their own weighting fluxes, recomputed
    here from the replica arrays. The P2 export (made before P3a) is
    refused, exit 2, no check.json (Q31 on real data)."""
    chk = p3a['chk']
    assert chk['verdicts'] == {k: True for k in VERDICT} and chk['pass'] is True
    out = tmp_path / 'check'
    rc = TM.main(['check', '--export-dir', str(p3a['export']), '--out-dir', str(out),
                  '--phase', 'P3a'])
    assert rc == 0
    mine = json.loads((out / 'check.json').read_text())
    _assert_results_are_p3as(mine['results'], chk['results'])
    assert mine['verdicts'] == chk['verdicts']
    rep = p3a['rep']
    for form, sq, sf in (('a', 'scatter', 'flux'), ('a_openmc_mgxs', 'scatter_openmc_mgxs',
                                                     'scatter_flux')):
        for lkey in ('Z', 'XZ'):
            f8 = f'{lkey}/CASMO-8/'
            fine_rate = rep[f8 + sq] * rep[f8 + sf][:, None, :]
            for s in ('CASMO-4', 'CASMO-2'):
                p_ = f'{lkey}/{s}/'
                got = rep[p_ + sq] * rep[p_ + sf][:, None, :]
                want = own_sum(own_sum(fine_rate, NEST[s], 1), NEST[s], 2)
                e = rel(got, want)
                assert e <= 1e-12, (form, lkey, s, e)          # NaN fails too
                for q, f_ in (('nu_sigma_f', 'nu_sigma_f_flux'), ('sigma_t', 'flux'),
                              ('sigma_a', 'sigma_a_flux')):
                    e = rel(rep[p_ + q] * rep[p_ + f_], own_sum(rep[f8 + q] * rep[f8 + f_],
                                                                NEST[s], 1))
                    assert e <= 1e-12, (lkey, s, q, e)
        assert chk['results']['E4']['replicas'][0]['max'][form] <= 1e-12
    # the record form with the analog flux breaks E4(a) (P11)
    fine = {'scatter': rep['Z/CASMO-8/scatter'], 'scatter_flux': rep['Z/CASMO-8/scatter_flux']}
    got = rep['Z/CASMO-2/scatter'] * rep['Z/CASMO-2/scatter_flux'][:, None, :]
    want = own_sum(own_sum(fine['scatter'] * fine['scatter_flux'][:, None, :], NEST['CASMO-2'], 1),
                   NEST['CASMO-2'], 2)
    assert rel(got, want) > 1e-6
    _fresh_pair(pilot)
    capsys.readouterr()
    out2 = tmp_path / 'check_p2'
    assert TM.main(['check', '--export-dir', str(pilot['export']), '--out-dir', str(out2)]) == 2
    assert 'before P3a' in capsys.readouterr().err
    assert not (out2 / 'check.json').exists()


def test_p3a_a7_generate_reproduces_the_pilot_inputs(pilot, p3a):
    """A7 on the record: generate of the P3a tool on the TRIGA deck with the
    pilot budget wrote settings.xml and tallies.xml byte-equal to the pilot
    run directory's (6dd1e6e3..., 6234c947...), the same inputs and tally
    table in its spec."""
    gen, run = p3a['gen'], pilot['run']
    for n, pre in A7_PREFIX.items():
        assert sha256(gen / n) == sha256(run / n) and sha256(gen / n).startswith(pre), n
    for n in ('geometry.xml', 'materials.xml'):
        assert sha256(gen / n) == TM.KNOWN_DECKS['TRIGA-OpenMC_v0'][n]
    a = json.loads((gen / 'mgxs_spec.json').read_text())
    b = json.loads((run / 'mgxs_spec.json').read_text())
    assert a['inputs_sha256'] == b['inputs_sha256'] and a['tallies'] == b['tallies']
    assert a['libraries'] == b['libraries'] and a['budget'] == b['budget']


def test_p3a_reported_values_on_the_pilot(pilot, p3a):
    """The addendum's reported values on the pilot, recomputed here from
    the raw state point: R4(b)' L = 3.600e-3, L_ax = 2.0e-5 (the net
    outward currents through z = -+80 cm), L_rad = L - L_ax, Delta rho_L =
    359.5 pcm (stated); R4(a2) at the pilot's faces 20 and 59; R7' on the
    20 fueled slices 30-49 (>= 1e-3 of the raw nu-fission rate), x maxima
    of the CASMO-2 record artifact and of the openmc.mgxs variants; R4(a)'
    the record's dropped CASMO-2 flux."""
    sp = pilot['sp']
    J = own_raw_current(sp)
    k = float(sp.k_combined[0])
    L = float(sp.leakage[0])
    ax = -float(J[0].sum()) + float(J[-1].sum())
    rp = p3a['chk']['results']['reported']
    b = rp['R4b_prime']
    assert b['L'] == pytest.approx(L, rel=1e-13) and b['L_ax'] == pytest.approx(ax, rel=1e-10)
    assert b['L_rad'] == pytest.approx(L - ax, rel=1e-12)
    assert b['delta_rho_L_pcm'] == pytest.approx(1e5 * (L - ax) / k, rel=1e-12)
    assert round(b['delta_rho_L_pcm'], 1) == 359.5 and b['reading'] == 'stated'
    assert b['stop_for_owner'] is False and round(ax, 7) == 2.0e-5
    k0, k1 = PILOT_K
    t = p3a['ex']['truncation']['z']
    assert (t['k0'], t['k1']) == (k0, k1)
    a2 = rp['R4a2']
    bot, top = -float(J[k0].sum()), float(J[k1 + 1].sum())
    assert a2['faces'] == [k0, k1 + 1]
    assert np.allclose(a2['J_out_per_source'], [bot, top], rtol=1e-10, atol=0)
    assert a2['delta_rho_T_pcm'] == pytest.approx(1e5 * (bot + top) / k, rel=1e-10)
    assert a2['reading'] == ('negligible' if 1e5 * (bot + top) / k <= R4A2_PCM else 'stated')
    nfr = _flipg(sp.get(11, ('mesh', 'energy'), 'nu-fission', 'tracklength', (80, 8))[0], 1)
    fp = nfr.sum(axis=1)
    fueled = [i for i in range(80) if fp[i] / fp.sum() >= FUELED]
    r7 = rp['R7_prime']
    assert r7['fueled_slices'] == fueled == list(range(30, 50))
    z2 = surrogate.read(p3a['export'] / 'surrogate_z_casmo-2')
    idx = np.array(fueled) - k0
    var = p3a['var']
    for name, q in (('nu_sigma_f', 'nu_sigma_f'), ('sigma_a', 'sigma_a'), ('D', 'D'),
                    ('scatter[1,0]', 'scatter')):
        v, sd = getattr(z2, q)[idx], getattr(z2, q + '_std')[idx]
        if q == 'scatter':
            v, sd = v[:, 1, 0], sd[:, 1, 0]
        c = r7['coefficients'][name]
        assert c['x_max'] == pytest.approx(float(np.max(sd / np.abs(v))), rel=1e-12), name
        assert c['replica_spread_rel_se_max'] is None             # one replica
        if q in ('D', 'scatter'):
            vv = var[f'z__CASMO-2__{q}_openmc_mgxs'][idx]
            vs = var[f'z__CASMO-2__{q}_openmc_mgxs_std'][idx]
            if q == 'scatter':
                vv, vs = vv[:, 1, 0], vs[:, 1, 0]
            assert c['x_max_openmc_mgxs'] == pytest.approx(float(np.max(vs / np.abs(vv))),
                                                           rel=1e-12)
    assert rp['R4a_prime_dropped_flux_fraction']['per_group'] == t['dropped_flux_fraction'][
        'CASMO-2']


# B2 (P3 addendum 2): what export.json of the same state point may differ in
# from the P3a record's: the tool record, the time written, the msrnoise
# package record (the tree that ran), the phase label (the record's P3a,
# this re-export's default P3) and the build record's path (the record read
# the P7b2 build record at its TFM-C path, this one the pilot's copy; the
# sha256 must be equal)
B2_EXPORT_VOLATILE = ('tool_record', 'written', 'msrnoise', 'phase', 'build_record')


@full
@needs_openmc
def test_pilot_export_again_and_check(pilot, tmp_path):
    """MSRNOISE_WP2_P2_FULL=1 (owl, about 30 s): export the pilot state
    point again with the running tool (retargeted at P3a: P2's export
    differs by design in replica_2001.npz, variants.npz and the artifacts'
    scatter and D): every file the P3a record's export lists but
    export.json has the record's sha256 and the re-export lists the same
    files; without that record, the files P3a leaves alone
    (ce_reference.npz and its replica standard errors) are P2's bytes and
    A2 holds on the arrays; check of the re-export exits 0 with results
    equal to the record's check. P3b (B2): the export without --build, its
    check results equal to the record's but for E1's build fields and its
    export.json to the record's but for B2_EXPORT_VOLATILE, with no build
    key. Skipped when the record's build record is absent or unreadable."""
    _need_build_record(pilot)
    out = tmp_path / 'export'
    TM.export([pilot['run']], out, pilot['build_record'])
    again = json.loads((out / 'manifest.json').read_text())['files_sha256']
    d = _p3a_dir(pilot)
    if d is not None:
        man = json.loads((d / 'export' / 'manifest.json').read_text())['files_sha256']
        assert set(again) == set(man)
        for n, h in man.items():
            if n != 'export.json':
                assert again[n] == h, n
    if pilot['pair'] == 'export_ce74f36':
        for n in ('ce_reference.npz', 'ce_reference_replica_se.npz'):
            assert again[n] == sha256(pilot['export'] / n), n
        nvar = load_npz(out / 'variants.npz')
        for layout in ('z', 'xz'):
            for s in STRUCTS:
                a = surrogate.read(pilot['export'] / f'surrogate_{layout}_{s.lower()}')
                assert same(nvar[f'{layout}__{s}__scatter_openmc_mgxs'], a.scatter)
                assert same(nvar[f'{layout}__{s}__D_openmc_mgxs'], a.D)
    ex = json.loads((out / 'export.json').read_text())
    assert ex['phase'] == 'P3' and ex['estimators']['rule'] == D4P_RULE
    rc = TM.main(['check', '--export-dir', str(out), '--out-dir', str(tmp_path / 'check')])
    assert rc == 0
    rec = json.loads((tmp_path / 'check' / 'check.json').read_text())
    assert rec['verdicts'] == {k: True for k in VERDICT}
    if d is not None:
        ref = json.loads((d / 'check' / 'check.json').read_text())['results']
        # the results name the artifacts and the run directory, not the
        # export's own path, so a faithful re-export gives the record's
        # (P3b, B2: but for E1's build fields)
        _assert_results_are_p3as(rec['results'], ref)
        # B2: export.json equal to the record's but for the tool record,
        # the times and where the export and its build record were read
        old = json.loads((d / 'export' / 'export.json').read_text())
        assert set(ex) == set(old)
        diff = sorted(k for k in ex if ex[k] != old[k])
        assert set(diff) <= set(B2_EXPORT_VOLATILE), diff
        assert ex['build_record']['sha256'] == old['build_record']['sha256'] == TM.PINS[
            'build_record_sha256']
        assert old['phase'] == 'P3a' and ex['phase'] == 'P3'
        assert not {'build', 'build_label', 'build_record_entries'} & set(ex)


# ================================================================== 6. E9 and imports

def _git(*args, repo=ROOT):
    """A read-only git query in repo (default ROOT) with no GIT_* variable;
    its stdout, or None when git or the repository is unavailable or the
    query fails."""
    try:
        p = subprocess.run(['git', '--no-optional-locks', '-C', str(repo), *args],
                           capture_output=True, text=True, timeout=60, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def _git_blob(rev_path: str, repo=ROOT) -> bytes | None:
    """The raw bytes of a blob (git cat-file blob: no filters, no newline
    translation), or None; read-only, no GIT_* variable."""
    try:
        p = subprocess.run(['git', '--no-optional-locks', '-C', str(repo), 'cat-file', 'blob',
                            rev_path], capture_output=True, timeout=60, env=_clean_env())
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


# P3a (A7): the wp2-p3a branch off master de2b245, its first commit 4478096
P3A_BASE = 'de2b245cfd24bae43d21498401f22d2916a956fc'
P3A_FIRST = '44780960470e7628653485305e9e309bcd5dcc02'


def _phase_line(base: str, first: str, repo=ROOT) -> list[tuple[str, tuple[str, ...]]] | None:
    """(commit, parents) of a phase branch read from git, parents before
    children: the commits on the ancestry path base..HEAD whose
    first-parent chain passes the branch's first commit `first`, i.e. the
    branch's first-parent line from `first` to its tip, the merges of
    master into the branch included. Git records no branch membership, but
    a branch's line is its first-parent chain: a merge into the branch
    (`git merge master` on it) has the branch as its first parent, and the
    --no-ff merge that lands it on master has the branch tip as its second
    parent. On the branch the line is HEAD's first-parent chain; from
    master's HEAD, whose chain runs along master and misses the branch, it
    is the chain of the landing merge's second parent (every commit
    reachable from HEAD lies on the first-parent chain of HEAD or of some
    merge's non-first parent, so the rule needs no list of tips). Out of
    scope: the landing merge and the commits after it (the next phases,
    branches off master), commits of other branches next to the branch,
    and master's commits that a merge brings into the branch. No commit
    message is read, so a missing or wrong Task trailer can drop neither a
    commit nor the commits after it (REV-5b78b99-01: the r1 rule followed
    trailered commits only, and one commit without the trailer silently
    ended its scope). The log is read in --topo-order: git's default date
    order can list a commit before its parent when a commit is dated
    before its parent (a host whose clock is behind) and a side line is
    merged back, and the line would then end at that commit, silently
    (W12, REV-e8b2f00-02). None when base or HEAD is unavailable; [] when
    no commit's chain passes `first`. Limits: a branch started from the
    phase line without a merge is counted (its first-parent chain passes
    `first`); the commits that a merge of another branch brings into the
    phase line are not, like master's (the merge itself is judged); the
    rule needs the --no-ff landing that the protocol makes
    (`.claude/commands/orchestrate.md`): after a fast-forward landing,
    master's own first-parent line passes `first`, so every later commit
    on master and every branch started from master is on the line, and
    the first later change to a protected path fails E9 falsely
    (REV-e8b2f00-01)."""
    out = _git('log', '--ancestry-path', '--topo-order', '--reverse', '--format=%H %P',
               f'{base}..HEAD', repo=repo)
    if out is None:
        return None
    line, passes = [], {}
    for row in out.splitlines():    # parents before children
        if not row.strip():
            continue
        sha, *ps = row.split()
        passes[sha] = sha == first or (bool(ps) and passes.get(ps[0], False))
        if passes[sha]:
            line.append((sha, tuple(ps)))
    return line


def _e9_names(commit: str, parents: tuple[str, ...], repo=ROOT) -> list[str]:
    """The paths a commit of the phase line changes: a non-merge commit
    against its parent; a merge of master into the branch against each
    parent it merges in, so master's commits that it brings do not count,
    but a path that it changes or reverts there does. (Against its first
    parent a merge lists master's changes; the combined diff, `-c`, misses
    a reverted change of master's, which equals the first parent's copy.)
    --no-renames: a renamed protected file is listed under its old path."""
    names = set()
    for p in (parents if len(parents) == 1 else parents[1:]):
        out = _git('diff', '--name-only', '--no-renames', p, commit, repo=repo)
        assert out is not None, (p, commit)
        names.update(out.splitlines())
    return sorted(names)


def _e9_bad(names) -> list[str]:
    return [n for n in names if (n.startswith('tools/tfm_') and n.endswith('.py'))
            or n.startswith('reactors/TRIGA-OpenMC_v0/')]


def _e9_judge(base: str, first: str, repo=ROOT) -> tuple[list, dict, dict]:
    """(line, the paths each commit of it changes, the protected ones per
    commit that changes any): E9 on a phase line, the same code for the P2
    branch and the throwaway repositories."""
    line = _phase_line(base, first, repo=repo)
    assert line is not None
    names = {c: _e9_names(c, ps, repo=repo) for c, ps in line}
    return line, names, {c: _e9_bad(n) for c, n in names.items() if _e9_bad(n)}


FIXTURE_GIT_CFG = ('-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                   '-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null',
                   '-c', 'core.autocrlf=false', '-c', 'init.defaultBranch=main')


def _fx(repo, *args) -> str:
    """git in a throwaway repository under tmp_path (fixture writes), with
    no GIT_* variable."""
    p = subprocess.run(['git', *FIXTURE_GIT_CFG, '-C', str(repo), *args], capture_output=True,
                       text=True, timeout=60, env=_clean_env())
    assert p.returncode == 0, (args, p.stderr)
    return p.stdout.strip()


def _fx_write(repo, files: dict) -> None:
    for name, data in files.items():
        p = Path(repo) / name
        if data is None:
            p.unlink()
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _fx_commit(repo, files: dict, msg: str) -> str:
    """Write files (None deletes one), commit them all with msg; the sha."""
    _fx_write(repo, files)
    _fx(repo, 'add', '-A')
    _fx(repo, 'commit', '-q', '-m', msg)
    return _fx(repo, 'rev-parse', 'HEAD')


def _fx_merge(repo, other: str, files: dict | None = None, *opts) -> str:
    """A --no-ff merge of `other` into the checked-out branch; files (None
    deletes one) are written into the merge before it is committed (an
    evil merge). The merge's sha."""
    _fx(repo, 'merge', '-q', '--no-ff', '--no-commit', *opts, other)
    if files:
        _fx_write(repo, files)
        _fx(repo, 'add', '-A')
    _fx(repo, 'commit', '-q', '--no-edit')
    return _fx(repo, 'rev-parse', 'HEAD')


FX_TR = '\n\nTask: TASK-X\n'
FX_BASE = {'tools/tfm_b.py': b'b\n', 'tools/tfm_provenance.py': b'p\n',
           'reactors/TRIGA-OpenMC_v0/geometry.xml': b'<g/>\n', 'README.md': b'r\n'}


def _fx_repo(tmp_path, name='repo') -> tuple[Path, str]:
    r = tmp_path / name
    r.mkdir()
    _fx(r, 'init', '-q')
    return r, _fx_commit(r, FX_BASE, 'base' + FX_TR)


def test_e9_scope_is_the_phase_branch(tmp_path):
    """REV-e248f33-01 on a throwaway repository: base, a commit of another
    task on main next to the branch (it changes tools/tfm_b.py), two phase
    commits on the branch, the merge into main, then a commit of the same
    task after the merge that changes tools/tfm_provenance.py with the tool
    (P6's reuse) and a commit on a branch off main after the merge: the
    scope is exactly the two phase commits, from main's HEAD and from the
    branch off it, so E9 holds there although the old rule (every commit
    that touches the tool) now meets a tfm change. Then the verifier's case
    of REV-5b78b99-01 on the phase branch: a commit without the Task
    trailer, then a trailered one that changes tools/tfm_b.py. Both are in
    the scope (the r1 rule ended it at the trailer-less commit and passed),
    so E9 fails on the second, at the branch tip and from main's HEAD once
    the branch is merged again."""
    r, base = _fx_repo(tmp_path)
    _fx(r, 'checkout', '-q', '-b', 'phase')
    c1 = _fx_commit(r, {'tools/mgxs_surrogate.py': b'v1\n'}, 'feat: tool' + FX_TR)
    c2 = _fx_commit(r, {'tools/mgxs_surrogate.py': b'v2\n', 'tests/t.py': b't\n'},
                    'fix: tool' + FX_TR + 'Fixes: REV-1\n')
    _fx(r, 'checkout', '-q', 'main')
    other = _fx_commit(r, {'tools/tfm_b.py': b'b2\n'}, 'fix: tfm_b\n\nTask: TASK-Y\n')
    m1 = _fx_merge(r, 'phase')
    later = _fx_commit(r, {'tools/tfm_provenance.py': b'p2\n', 'tools/mgxs_surrogate.py': b'v3\n'},
                       'feat: reuse' + FX_TR)
    _fx(r, 'checkout', '-q', '-b', 'next')
    off = _fx_commit(r, {'reactors/TRIGA-OpenMC_v0/geometry.xml': b'<g2/>\n'}, 'p3' + FX_TR)
    for head in ('next', 'main'):
        _fx(r, 'checkout', '-q', head)
        line, names, bad = _e9_judge(base, c1, repo=r)
        assert line == [(c1, (base,)), (c2, (c1,))], head
        assert bad == {} and names[c2] == ['tests/t.py', 'tools/mgxs_surrogate.py']
    old_rule = (_git('log', '--format=%H', '--', 'tools/mgxs_surrogate.py', repo=r) or '').split()
    assert later in old_rule and _e9_bad(
        (_git('diff', '--name-only', f'{later}^', later, repo=r) or '').split()) != []
    assert {other, m1, later, off}.isdisjoint(c for c, _ in line)
    assert _phase_line('0' * 40, c1, repo=r) is None
    assert _phase_line(base, '0' * 40, repo=r) == []
    # the verifier's case (REV-5b78b99-01)
    _fx(r, 'checkout', '-q', 'phase')
    n = _fx_commit(r, {'README.md': b'r2\n'}, 'docs: a commit without the trailer')
    t = _fx_commit(r, {'tools/tfm_b.py': b'b3\n'}, 'fix: tfm_b touched after it' + FX_TR)
    line, names, bad = _e9_judge(base, c1, repo=r)
    assert line == [(c1, (base,)), (c2, (c1,)), (n, (c2,)), (t, (n,))]
    assert bad == {t: ['tools/tfm_b.py']}
    _fx(r, 'checkout', '-q', 'main')
    assert _e9_judge(base, c1, repo=r)[2] == {}           # t is not below main yet
    m2 = _fx_merge(r, 'phase', None, '-X', 'theirs')
    line, _, bad = _e9_judge(base, c1, repo=r)
    assert [c for c, _ in line] == [c1, c2, n, t] and m2 not in dict(line)
    assert bad == {t: ['tools/tfm_b.py']}


TRAILER_CASES = {
    # case: the commits after the base, (message, files), and the index of
    # the one E9 must flag with its protected paths
    'trailer-less commit, then a tfm change (the verifier)': (
        [('feat: tool' + FX_TR, {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('docs: no trailer', {'README.md': b'r2\n'}),
         ('fix: tfm_b' + FX_TR, {'tools/tfm_b.py': b'b2\n'})], 2, ['tools/tfm_b.py']),
    'the trailer-less commit changes a tfm tool': (
        [('feat: tool' + FX_TR, {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('fix: no trailer', {'tools/tfm_provenance.py': b'p2\n'}),
         ('fix: tool' + FX_TR, {'tools/mgxs_surrogate.py': b'v2\n'})], 1,
        ['tools/tfm_provenance.py']),
    "another task's trailer": (
        [('feat: tool' + FX_TR, {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('fix: deck\n\nTask: TASK-Y\n', {'reactors/TRIGA-OpenMC_v0/geometry.xml': b'<g2/>\n'}),
         ('fix: tool' + FX_TR, {'tools/mgxs_surrogate.py': b'v2\n'})], 1,
        ['reactors/TRIGA-OpenMC_v0/geometry.xml']),
    'the first commit without the trailer': (
        [('feat: tool', {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('fix: tfm_b' + FX_TR, {'tools/tfm_b.py': b'b2\n'})], 1, ['tools/tfm_b.py']),
    'a trailer-less tip renames a tfm tool': (
        [('feat: tool' + FX_TR, {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('chore: no trailer', {'tools/tfm_b.py': None, 'tools/old_b.py': b'b\n'})], 1,
        ['tools/tfm_b.py']),
}


@pytest.mark.parametrize('case', list(TRAILER_CASES))
def test_e9_scope_ignores_the_trailers(tmp_path, case):
    """REV-5b78b99-01: every commit of the phase line is in E9's scope and
    judged whatever its message says (a missing trailer, another task's,
    none on the first commit or on the tip), at the branch tip and from
    main's HEAD after the --no-ff landing and a later commit on main; the
    flagged commit is the one that changes a protected path (a rename by
    its old path). The base and the later main commit are out."""
    commits, k, paths = TRAILER_CASES[case]
    r, base = _fx_repo(tmp_path)
    _fx(r, 'checkout', '-q', '-b', 'phase')
    shas = [_fx_commit(r, files, msg) for msg, files in commits]
    want = [(c, (p,)) for c, p in zip(shas, [base] + shas[:-1])]
    for where in ('tip', 'landed'):
        if where == 'landed':
            _fx(r, 'checkout', '-q', 'main')
            m = _fx_merge(r, 'phase')
            after = _fx_commit(r, {'README.md': b'after\n'}, 'docs: after' + FX_TR)
        line, _, bad = _e9_judge(base, shas[0], repo=r)
        assert line == want, where
        assert bad == {shas[k]: paths}, where
    assert {m, after}.isdisjoint(dict(line))


@pytest.mark.parametrize('how', ['clean', 'evil', 'revert', 'after'])
def test_e9_scope_follows_merges_of_master_into_the_branch(tmp_path, how):
    """A merge of main into the phase branch (main has another task's
    tools/tfm_b.py change) neither ends E9's scope nor charges main's
    commits to the branch: the line is c1, the merge, c3 (main's commit is
    out), at the branch tip and from main's HEAD after the landing. The
    merge is judged against the side it merges in: a clean merge changes
    only the branch's own file there; an evil one that edits
    tools/tfm_provenance.py, or one that keeps the branch's copy of
    tools/tfm_b.py (reverting main's change, which the combined diff `-c`
    misses), is flagged; a deck change after the merge (which the r1 rule,
    ended by any merge, never saw) is flagged on its commit. The diff of
    the whole line against the base lists main's tools/tfm_b.py, which is
    why the P2 test takes that diff only on a line without merges."""
    r, base = _fx_repo(tmp_path)
    _fx(r, 'checkout', '-q', '-b', 'phase')
    c1 = _fx_commit(r, {'tools/mgxs_surrogate.py': b'v1\n'}, 'feat: tool' + FX_TR)
    _fx(r, 'checkout', '-q', 'main')
    other = _fx_commit(r, {'tools/tfm_b.py': b'b2\n'}, 'fix: tfm_b\n\nTask: TASK-Y\n')
    _fx(r, 'checkout', '-q', 'phase')
    evil = {'evil': {'tools/tfm_provenance.py': b'p-evil\n'},
            'revert': {'tools/tfm_b.py': b'b\n'}}.get(how)
    s = _fx_merge(r, 'main', evil)
    c3 = _fx_commit(r, {'reactors/TRIGA-OpenMC_v0/geometry.xml': b'<g2/>\n'} if how == 'after'
                    else {'tools/mgxs_surrogate.py': b'v2\n'}, 'fix: after the merge' + FX_TR)
    want_bad = {'clean': {}, 'evil': {s: ['tools/tfm_provenance.py']},
                'revert': {s: ['tools/tfm_b.py']},
                'after': {c3: ['reactors/TRIGA-OpenMC_v0/geometry.xml']}}[how]
    for where in ('tip', 'landed'):
        if where == 'landed':
            _fx(r, 'checkout', '-q', 'main')
            m = _fx_merge(r, 'phase')
        line, names, bad = _e9_judge(base, c1, repo=r)
        assert line == [(c1, (base,)), (s, (c1, other)), (c3, (s,))], where
        assert bad == want_bad, where
        if how == 'clean':
            assert names[s] == ['tools/mgxs_surrogate.py']
    assert m not in dict(line)
    net = (_git('diff', '--name-only', base, c3, repo=r) or '').splitlines()
    assert ('tools/tfm_b.py' in net) == (how != 'revert')


# Committer-date skew (REV-e8b2f00-02, W12). `git commit` takes the
# committer date from GIT_COMMITTER_DATE only (--date sets the author
# date), and a test sets no GIT_* variable (tests/test_git_env_hygiene.py),
# so these histories are written by git fast-import, whose stream carries
# both dates.
SKEW_T0 = 1_792_238_400                     # 2026-10-17 12:00:00 UTC


def _fx_import(repo, commits) -> dict[str, str]:
    """git fast-import of `commits` into the throwaway repository `repo`
    (fixture writes, no GIT_* variable): each (name, branch, seconds after
    SKEW_T0, parent names, files) is one commit on refs/heads/<branch>
    with that author and committer date, its first parent first, its
    message the name with the Task trailer and its tree the first parent's
    with `files` written (None deletes one; a merge lists what it takes
    from the other side). The sha of every name."""
    mark = {c[0]: k + 1 for k, c in enumerate(commits)}
    s = bytearray()
    for name, branch, dt, parents, files in commits:
        msg = f'{name}{FX_TR}'.encode()
        s += f'commit refs/heads/{branch}\nmark :{mark[name]}\n'.encode()
        for who in ('author', 'committer'):
            s += f'{who} t <t@example.invalid> {SKEW_T0 + dt} +0000\n'.encode()
        s += b'data %d\n%b\n' % (len(msg), msg)
        for k, p in enumerate(parents):
            s += f'{"merge" if k else "from"} :{mark[p]}\n'.encode()
        for path, data in files.items():
            s += (f'D {path}\n'.encode() if data is None else
                  f'M 100644 inline {path}\n'.encode() + b'data %d\n%b\n' % (len(data), data))
        s += b'\n'
    marks = (Path(repo).parent / f'{Path(repo).name}.marks').resolve()
    p = subprocess.run(['git', *FIXTURE_GIT_CFG, '-C', str(repo), 'fast-import', '--quiet',
                        f'--export-marks={marks}'], input=bytes(s), capture_output=True,
                       timeout=60, env=_clean_env())
    assert p.returncode == 0, p.stderr
    sha = dict(row.split() for row in marks.read_text().splitlines())
    return {name: sha[f':{mark[name]}'] for name in mark}


SKEW_CASES = {
    # case: (the commits after the base as (name, branch, seconds after
    # SKEW_T0, parents, files), the names on the phase line, whether git's
    # default date order lists p before its parent c1). p is dated an hour
    # before c1 (a clock behind); the tip t changes tools/tfm_b.py, the
    # commit E9 must flag.
    'a side branch off the line merged back (the verifier)': (
        [('c1', 'phase', 600, ('base',), {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('q', 'side', 2400, ('c1',), {'docs/x.md': b'x\n'}),
         ('p', 'phase', -3600, ('c1',), {'README.md': b'r2\n'}),
         ('s', 'phase', 3000, ('p', 'q'), {'docs/x.md': b'x\n'}),
         ('t', 'phase', 3600, ('s',), {'tools/tfm_b.py': b'b2\n'})],
        ('c1', 'q', 'p', 's', 't'), True),
    'main, which merged c1 once, merged back into the line': (
        [('c1', 'phase', 600, ('base',), {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('m1', 'main', 2400, ('base', 'c1'), {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('p', 'phase', -3600, ('c1',), {'README.md': b'r2\n'}),
         ('s', 'phase', 3000, ('p', 'm1'), {}),
         ('t', 'phase', 3600, ('s',), {'tools/tfm_b.py': b'b2\n'})],
        ('c1', 'p', 's', 't'), True),
    'a line without a side branch': (
        [('c1', 'phase', 600, ('base',), {'tools/mgxs_surrogate.py': b'v1\n'}),
         ('p', 'phase', -3600, ('c1',), {'README.md': b'r2\n'}),
         ('t', 'phase', 3600, ('p',), {'tools/tfm_b.py': b'b2\n'})],
        ('c1', 'p', 't'), False),
}


@pytest.mark.parametrize('case', list(SKEW_CASES))
def test_e9_scope_survives_committer_date_skew(tmp_path, case):
    """REV-e8b2f00-02 (the verifier's W12, _phase_line without
    --topo-order): a phase commit p dated before its parent c1, then a side
    line merged back into the phase line (a branch off it, or main after it
    merged c1), then the tip t, which changes tools/tfm_b.py. Git's default
    date order then lists p before c1, and a rule that reads the log in that
    order ends the line at p and misses t silently. The line is the same
    commits with the same parents, parents first, at the branch tip and
    from main's HEAD after the --no-ff landing L and a later main commit
    (both out), and E9 flags t. Written by git fast-import (dates and
    parents read back); a line without a side branch is listed in order
    either way."""
    commits, on_line, reordered = SKEW_CASES[case]
    r = tmp_path / 'repo'
    r.mkdir()
    _fx(r, 'init', '-q')
    landed = {}
    for *_, files in commits:
        landed.update(files)
    main_tip = ([c[0] for c in commits if c[1] == 'main'] or ['base'])[-1]
    every = ([('base', 'main', 0, (), FX_BASE)] + commits
             + [('L', 'main', 4200, (main_tip, 't'), landed),
                ('after', 'main', 4800, ('L',), {'tools/tfm_provenance.py': b'p2\n'})])
    sha = _fx_import(r, every)
    for name, _, dt, parents, _ in every:
        assert _fx(r, 'log', '-1', '--format=%at %ct %P', sha[name]).split() == (
            [str(SKEW_T0 + dt)] * 2 + [sha[p] for p in parents]), name
    assert _fx(r, 'diff', '--name-only', sha['t'], sha['L']) == ''     # L lands t's tree
    want = {sha[c]: tuple(sha[p] for p in ps) for c, _, _, ps, _ in commits if c in on_line}
    assert len(want) == len(on_line)
    for head in ('phase', 'main'):
        _fx(r, 'symbolic-ref', 'HEAD', f'refs/heads/{head}')
        dated = _fx(r, 'log', '--ancestry-path', '--reverse', '--format=%H',
                    f'{sha["base"]}..HEAD').split()
        assert (dated.index(sha['p']) < dated.index(sha['c1'])) == reordered, head
        line, _, bad = _e9_judge(sha['base'], sha['c1'], repo=r)
        assert dict(line) == want and len(line) == len(want), head
        pos = {c: k for k, (c, _) in enumerate(line)}
        assert line[0] == (sha['c1'], (sha['base'],)), head
        assert all(pos[p] < pos[c] for c, ps in line for p in ps if p in pos), head
        assert bad == {sha['t']: ['tools/tfm_b.py']}, head
    assert {sha['L'], sha['after']}.isdisjoint(pos)


def test_e9_scope_after_a_fast_forward_landing(tmp_path):
    """REV-e8b2f00-01, the limit that _phase_line states: the rule needs
    the --no-ff landing. After a fast-forward landing, main's own
    first-parent line passes the first commit, so a later commit on main
    (P6's reuse of tools/tfm_provenance.py) and a commit on a branch
    started from main are on the line, and E9 flags each of them that
    changes a protected path, falsely. After the --no-ff landing of the
    same branch both are out."""
    r, base = _fx_repo(tmp_path)
    _fx(r, 'checkout', '-q', '-b', 'phase')
    c1 = _fx_commit(r, {'tools/mgxs_surrogate.py': b'v1\n'}, 'feat: tool' + FX_TR)
    c2 = _fx_commit(r, {'README.md': b'r2\n'}, 'docs: readme' + FX_TR)
    for how in ('ff', 'no-ff'):
        _fx(r, 'checkout', '-q', '-b', how, base)
        _fx(r, 'merge', '-q', '--no-edit', f'--{how}', 'phase')
        assert (_fx(r, 'rev-parse', 'HEAD') == c2) == (how == 'ff')
        later = _fx_commit(r, {'tools/tfm_provenance.py': b'p2\n'}, 'feat: reuse' + FX_TR)
        _fx(r, 'checkout', '-q', '-b', f'next-{how}')
        off = _fx_commit(r, {'reactors/TRIGA-OpenMC_v0/geometry.xml': b'<g2/>\n'}, 'p3' + FX_TR)
        flagged = {later: ['tools/tfm_provenance.py'],
                   off: ['reactors/TRIGA-OpenMC_v0/geometry.xml']}
        for head, extra in ((how, [later]), (f'next-{how}', [later, off])):
            _fx(r, 'checkout', '-q', head)
            line, _, bad = _e9_judge(base, c1, repo=r)
            if how == 'ff':
                assert [c for c, _ in line] == [c1, c2, *extra], head
                assert bad == {c: flagged[c] for c in extra}, head
            else:
                assert [c for c, _ in line] == [c1, c2] and bad == {}, head


# ------------------------------------------------------------------ head_copy

TOOL_BYTES = b'# a tool\r\nPHASE = "P2"\r\nx = 1\n'     # CRLF lines: raw bytes compared (H7)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _hc_repo(base: Path, name: str, files: dict) -> tuple[Path, str]:
    r = base / name
    r.mkdir(parents=True)
    _fx(r, 'init', '-q')
    return r.resolve(), _fx_commit(r, files, 'c1')


@pytest.fixture
def hc(tmp_path, monkeypatch):
    """A scratch base for throwaway repositories: the git search for a
    repository stops at it (GIT_CEILING_DIRECTORIES, which the tool's
    _git_env keeps), and the working directory is another repository whose
    HEAD holds a different tools/mgxs_surrogate.py (H4)."""
    base = tmp_path.resolve()
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(base))
    cwd_repo, _ = _hc_repo(base, 'cwd_repo', {'tools/mgxs_surrogate.py': b'the cwd copy\n'})
    monkeypatch.chdir(cwd_repo)
    return base


def test_head_copy_of_the_committed_file(hc):
    """REV-21a9fdd-02 (H2, H4, H7): the tool as committed: HEAD's raw blob
    at the running path has the running file's sha256 (both sha256, not the
    git blob id; CRLF bytes compared raw); the repository is the one that
    encloses the file, not the working directory's."""
    r, head = _hc_repo(hc, 'repo', {'tools/mgxs_surrogate.py': TOOL_BYTES, 'tools/tfm_b.py': b'b\n'})
    p = r / 'tools' / 'mgxs_surrogate.py'
    rec = TM.head_copy(p)
    assert rec['equal'] is True and rec['head_reason'] is None
    assert rec['running_sha256'] == rec['head_sha256'] == _sha(TOOL_BYTES)
    assert rec['repo'] == str(r) and rec['repo_head'] == head
    assert rec['running_path'] == str(p)
    assert rec['running_path_in_repo'] == rec['head_path'] == 'tools/mgxs_surrogate.py'
    assert rec['head_path_is_running_path'] is True
    assert 'git cat-file blob' in rec['method']


@pytest.mark.parametrize('staged', [False, True])
def test_head_copy_of_an_edited_copy(hc, staged):
    """H1, H3: an edited working copy, unstaged or staged (git add): HEAD's
    blob is compared, not the working file or the index: equal False, the
    two sha256 recorded."""
    r, _ = _hc_repo(hc, 'repo', {'tools/mgxs_surrogate.py': TOOL_BYTES})
    p = r / 'tools' / 'mgxs_surrogate.py'
    p.write_bytes(TOOL_BYTES + b'# edited\n')
    if staged:
        _fx(r, 'add', 'tools/mgxs_surrogate.py')
    rec = TM.head_copy(p)
    assert rec['equal'] is False and rec['head_reason'] is None
    assert rec['head_sha256'] == _sha(TOOL_BYTES)
    assert rec['running_sha256'] == _sha(TOOL_BYTES + b'# edited\n')
    assert rec['head_path'] == 'tools/mgxs_surrogate.py' and rec['head_path_is_running_path'] is True


@pytest.mark.parametrize('same', [True, False])
def test_head_copy_of_a_snapshot_falls_back_to_the_tool_path(hc, same):
    """H5: an untracked snapshot under 00runs/ (as the pilot ran on tnas):
    HEAD has no blob at its path, so HEAD:tools/mgxs_surrogate.py is
    compared, recorded with head_path_is_running_path False; equal only for
    the same bytes."""
    r, head = _hc_repo(hc, 'repo', {'tools/mgxs_surrogate.py': TOOL_BYTES})
    snap = r / '00runs' / 'snap' / 'tools' / 'mgxs_surrogate.py'
    snap.parent.mkdir(parents=True)
    snap.write_bytes(TOOL_BYTES if same else TOOL_BYTES + b'#\n')
    rec = TM.head_copy(snap)
    assert rec['repo'] == str(r) and rec['repo_head'] == head
    assert rec['running_path_in_repo'] == '00runs/snap/tools/mgxs_surrogate.py'
    assert rec['head_path'] == 'tools/mgxs_surrogate.py'
    assert rec['head_path_is_running_path'] is False
    assert rec['head_sha256'] == _sha(TOOL_BYTES) and rec['equal'] is same


def test_head_copy_takes_the_running_path_when_head_tracks_it(hc):
    """H6: HEAD tracks the running file at another path than
    tools/mgxs_surrogate.py (which holds other bytes): the running path's
    blob is compared, not the fallback."""
    other = b'another copy\n'
    r, _ = _hc_repo(hc, 'repo', {'tools/mgxs_surrogate.py': TOOL_BYTES,
                                 'old/mgxs_surrogate.py': other})
    rec = TM.head_copy(r / 'old' / 'mgxs_surrogate.py')
    assert rec['head_path'] == 'old/mgxs_surrogate.py' and rec['head_path_is_running_path'] is True
    assert rec['equal'] is True and rec['head_sha256'] == _sha(other)


def test_head_copy_without_a_blob_a_head_or_a_repository(hc):
    """No blob at either path: equal False, head_sha256 None, both tried
    paths in head_reason. An unborn HEAD: 'no HEAD'. No repository above
    the file: 'no enclosing git repository', repo None."""
    r, _ = _hc_repo(hc, 'repo', {'README': b'r\n'})
    p = r / 'x' / 'mgxs_surrogate.py'
    p.parent.mkdir()
    p.write_bytes(TOOL_BYTES)
    rec = TM.head_copy(p)
    assert rec['equal'] is False and rec['head_sha256'] is None and rec['head_path'] is None
    assert rec['repo'] == str(r) and rec['running_sha256'] == _sha(TOOL_BYTES)
    assert 'HEAD:x/mgxs_surrogate.py' in rec['head_reason']
    assert 'HEAD:tools/mgxs_surrogate.py' in rec['head_reason']
    u = hc / 'unborn'
    u.mkdir()
    _fx(u, 'init', '-q')
    q = u / 'tools' / 'mgxs_surrogate.py'
    q.parent.mkdir()
    q.write_bytes(TOOL_BYTES)
    rec = TM.head_copy(q)
    assert rec['equal'] is False and rec['repo_head'] is None
    assert rec['repo'] == str(u.resolve()) and rec['head_reason'].startswith('no HEAD')
    n = hc / 'norepo' / 'tools'
    n.mkdir(parents=True)
    (n / 'mgxs_surrogate.py').write_bytes(TOOL_BYTES)
    rec = TM.head_copy(n / 'mgxs_surrogate.py')
    assert rec['repo'] is None and rec['equal'] is False and rec['head_sha256'] is None
    assert rec['head_reason'].startswith('no enclosing git repository')
    assert rec['running_sha256'] == _sha(TOOL_BYTES)


def test_tool_record_carries_head_copy_with_git_only():
    """_tool_record(): exporter_identity plus head_copy of this tool file,
    whose expectation is derived here from git (the enclosing repository's
    HEAD blob at the file's own path, else at tools/mgxs_surrogate.py);
    _tool_record(git=False) (run, on tnas) queries no git."""
    rec = TM._tool_record()
    h = rec['head_copy']
    assert h['running_path'] == str(TOOL.resolve()) == rec['path']
    assert h['running_sha256'] == sha256(TOOL) == rec['sha256']
    top = _git('rev-parse', '--show-toplevel', repo=TOOL.parent)
    if top is None:
        assert h['repo'] is None and h['equal'] is False
    else:
        top = Path(top.strip()).resolve()
        assert h['repo'] == str(top)
        relp = TOOL.resolve().relative_to(top).as_posix()
        blob = _git_blob(f'HEAD:{relp}', repo=top)
        if blob is None:
            blob = _git_blob('HEAD:tools/mgxs_surrogate.py', repo=top)
        want = None if blob is None else _sha(blob)
        assert h['head_sha256'] == want
        assert h['equal'] is (want == sha256(TOOL))
    bare = TM._tool_record(git=False)
    assert set(bare) == {'path', 'sha256', 'git'} and bare['sha256'] == sha256(TOOL)


def test_e9_deck_is_f31():
    """E9: the TRIGA deck files are F3.1's (sha256 prefixes) and, where git
    can tell, the deck tree is ebc720e3."""
    for n, pre in DECK_PREFIX.items():
        assert sha256(TRIGA / n).startswith(pre), n
    tree = _git('rev-parse', 'HEAD:reactors/TRIGA-OpenMC_v0')
    if tree is not None:
        assert tree.strip().startswith(DECK_TREE_PREFIX)


def _shared_assignments(tree) -> list[tuple[str, str]]:
    """(enclosing top-level function, statement) of every assignment to, or
    setattr/delattr of, an attribute of the module objects B and P."""
    out = []
    for top in tree.body:
        fn = top.name if isinstance(top, (ast.FunctionDef, ast.ClassDef)) else '<module>'
        for n in ast.walk(top):
            targets = []
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            elif isinstance(n, ast.Delete):
                targets = n.targets
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) \
                            and sub.value.id in ('P', 'B'):
                        out.append((fn, ast.unparse(n)))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in (
                    'setattr', 'delattr') and n.args and isinstance(n.args[0], ast.Name) \
                    and n.args[0].id in ('P', 'B'):
                out.append((fn, ast.unparse(n)))
    return out


def _platform_swap(run_fn: ast.FunctionDef) -> tuple[list, ast.Try | None]:
    """The statements of run around tools/tfm_b.py's run: the Try with a
    B.run(...) statement directly in its body, wherever it lies in run
    (since d4b64c4, REV-e4c75fe-01, inside the outer Try whose finally
    restores the SIGTERM handler), and the two statements before it in its
    own block."""
    for node in ast.walk(run_fn):
        for field in ('body', 'orelse', 'finalbody'):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for i, st in enumerate(block):
                if isinstance(st, ast.Try) and any(
                        isinstance(b, ast.Expr) and isinstance(b.value, ast.Call)
                        and ast.unparse(b.value.func) == 'B.run' for b in st.body):
                    return block[max(0, i - 2):i], st
    return [], None


def _sigterm_restore(run_fn: ast.FunctionDef) -> ast.Try | None:
    """The Try of run's own body whose finally restores the SIGTERM handler."""
    for st in run_fn.body:
        if isinstance(st, ast.Try) and [ast.unparse(x) for x in st.finalbody] == [
                'if guard is not None:\n    signal.signal(signal.SIGTERM, previous)']:
            return st
    return None


def test_e9_tool_assigns_nothing_into_the_shared_tools():
    """tools/tfm_b.py and tools/tfm_provenance.py are imported and used
    unchanged: the tool assigns to (or setattr's, delattr's, del's) no
    attribute of the module object P, and of B only B.platform, twice,
    inside run (retargeted at P3b: the owner's rule of 2026-10-18, no host
    name in a necluster record, has run swap tfm_b's platform module for
    _NodeLabel, whose node() is the worker label, while tools/tfm_b.py run
    writes run_info.json). The swap is pinned as written: saved = B.platform,
    then B.platform = _NodeLabel(host) under `if build == 'necluster':` (no
    else), immediately followed by the Try whose body calls B.run, whose
    only handler catches `catch`, and whose finally disarms the SIGTERM
    guard and restores B.platform = saved and does nothing else. So the
    stand-in is in place only between the swap and that finally, which
    every path out of the Try runs (Exception, BaseException such as
    KeyboardInterrupt, SystemExit and Terminated, success), and nothing but
    a name binding lies between the swap and the Try; the behavior on each
    path is test_p3b_platform_swap_is_restored_on_every_path's.
    Retargeted at d4b64c4 (REV-e4c75fe-01; the intent kept): that Try now
    lies inside the Try of run's own body whose finally restores the
    previous SIGTERM handler (if guard is not None), and its handler's
    `catch` is bound twice in run, to Exception (p7b2, as in P3a) and to
    BaseException under `if build == 'necluster':` (an interrupted cluster
    run is scrubbed and recorded). A SIGTERM of a necluster run raises
    Terminated through that finally; a SIGKILL ends the process, and with it
    the swap."""
    tree = ast.parse(TOOL.read_text())
    imports = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
               for a in n.names}
    assert {'P', 'B'} <= imports
    assert _shared_assignments(tree) == [('run', 'B.platform = _NodeLabel(host)'),
                                         ('run', 'B.platform = saved')]
    run_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    before, tr = _platform_swap(run_fn)
    assert tr is not None and len(before) == 2
    assert ast.unparse(before[0]) == 'saved = B.platform'
    sw = before[1]
    assert isinstance(sw, ast.If) and ast.unparse(sw.test) == "build == 'necluster'"
    assert [ast.unparse(x) for x in sw.body] == ['B.platform = _NodeLabel(host)'] and not sw.orelse
    assert [ast.unparse(h.type) for h in tr.handlers] == ['catch']
    assert [ast.unparse(x) for x in tr.finalbody] == [
        'if guard is not None:\n    guard.armed = False', 'B.platform = saved']
    assert not tr.orelse
    # the swap lies inside the Try whose finally restores the SIGTERM handler
    outer = _sigterm_restore(run_fn)
    assert outer is not None and not outer.handlers and not outer.orelse
    assert any(n is tr for n in ast.walk(outer))
    # catch: Exception, and BaseException for necluster only
    binds = []
    for n in ast.walk(run_fn):
        for field in ('body', 'orelse'):
            block = getattr(n, field, None)
            for st in block if isinstance(block, list) else []:
                if isinstance(st, ast.Assign) and [ast.unparse(t) for t in st.targets] == [
                        'catch']:
                    binds.append((n, ast.unparse(st.value)))
    assert [(v, n is run_fn) for n, v in binds] == [('Exception', True),
                                                    ('BaseException', False)]
    nc = binds[1][0]
    assert isinstance(nc, ast.If) and ast.unparse(nc.test) == "build == 'necluster'"
    assert any(isinstance(st, ast.Assign) and ast.unparse(st) == 'catch = BaseException'
               for st in nc.body)
    # the scan sees a swap that is not restored (the P3b mutant N42)
    text = TOOL.read_text()
    assert text.count('        B.platform = saved\n') == 1
    bad = ast.parse(text.replace('        B.platform = saved\n', '        pass\n'))
    assert ('run', 'B.platform = saved') not in _shared_assignments(bad)


def test_tool_imports_without_openmc_and_h5py(monkeypatch, capsys):
    """openmc and h5py are imported lazily: the tool loads, prints its help
    and runs a check refusal with both unimportable."""
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setitem(sys.modules, 'openmc.mgxs', None)
    monkeypatch.setitem(sys.modules, 'h5py', None)
    mod = _load_tool('_mgxs_surrogate_no_openmc')
    with pytest.raises(SystemExit) as exc:
        mod.main(['--help'])
    assert exc.value.code == 0
    assert 'exits 2' in capsys.readouterr().out.replace('\n', ' ')
    assert mod.main(['check', '--export-dir', str(ROOT / 'no-such-export'),
                     '--out-dir', str(ROOT / 'no-such-out')]) == 2
    assert not (ROOT / 'no-such-out').exists()
    capsys.readouterr()


def test_cli_usage_errors_exit_2(capsys):
    """argparse usage errors exit 2 like every other refusal."""
    for argv in (['nope'], [], ['export', '--out-dir', 'x'], ['check', '--export-dir', 'x']):
        with pytest.raises(SystemExit) as exc:
            TM.main(argv)
        assert exc.value.code == 2, argv
    capsys.readouterr()


# ================================================================== 8. P3b: the necluster run path
#
# Card P3 addendum 2, "P3b - the necluster run path" (items 1-5, B1, B3, B4,
# E7c) and the owner's rule of 2026-10-18 (no host name, user name, home
# path or repository slug in a cluster run's records). Every test of this
# section but the pilot ones runs in the default suite (no openmc, h5py or
# gitignored record; the synthetic exports use the fake openmc), with fake
# host, user and home names under tmp_path, never the real ones. The
# implementer's cluster pilot (history; the verifier's is the record of
# record) is read at the end, opt-in, through tests/path_probe.py.

FAKE_NODE = 'qzhost7.fake-cluster.example'
FAKE_SHORT = 'qzhost7'
FAKE_USER = 'qzuser'
LABEL = 'necluster worker 2'
SITE_SHA = '5c' * 32
OTHER = {'p7b2': 'necluster', 'necluster': 'p7b2'}
PIN_KEYS = ('executable_sha256', 'libopenmc_sha256', 'commit_hash_printed',
            'cross_sections_sha256', 'build_record_sha256')
TFM_C_NAMES = ('NECLUSTER_BUILD_NAME', 'NECLUSTER_BUILD', 'NECLUSTER_BUILD_LABEL', 'XS_SHA256',
               'BUILD_RECORD_SHA256')


def _tfm_c_consts() -> dict:
    """TFM_C_NAMES of tools/tfm_c.py, read from its syntax tree (the tool is
    never imported here)."""
    out = {}
    for node in ast.parse((ROOT / 'tools' / 'tfm_c.py').read_text()).body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in TFM_C_NAMES:
                    out[t.id] = ast.literal_eval(node.value)
    assert set(out) == set(TFM_C_NAMES)
    return out


def test_p3b_builds_are_the_cards_and_tfm_cs():
    """B1 (values) and item 1: BUILDS names p7b2 (PINS itself, unchanged:
    test_pins_are_the_cards) and necluster, in that order, p7b2 the default;
    the necluster pins carry the card's prefixes in full-length lower-case
    hex, and their executable, libopenmc and printed commit equal
    tools/tfm_c.py's NECLUSTER_BUILD (:3016-3018, read from its syntax tree;
    tfm_c selects it by the name 'necluster'); the cross-section index is
    the library's of PINS and tfm_c's XS_SHA256, the printed commit P7b2's
    (the same source), the executable, library and build record not P7b2's;
    the build record pin is OQ-26's redacted copy (0474211e...); necluster's
    build_label is the text of tfm_c's NECLUSTER_BUILD_LABEL (:3019-3020);
    the P7b2 build record pin is still tfm_c's BUILD_RECORD_SHA256. The
    cluster preflight of item 2 and E7c's H, w and f are the card's, and the
    P7b2 preflight's constants are F4.2's."""
    c = _tfm_c_consts()
    assert tuple(TM.BUILDS) == BUILD_NAMES and TM.DEFAULT_BUILD == 'p7b2'
    assert TM.BUILDS['p7b2'] is TM.PINS and TM.BUILDS['necluster'] is TM.NECLUSTER_PINS
    nc = TM.NECLUSTER_PINS
    assert tuple(nc) == PIN_KEYS and set(TM.PINS) == set(PIN_KEYS)
    for k, pre in CARD_NECLUSTER_PINS.items():
        assert re.fullmatch('[0-9a-f]{%d}' % (40 if k == 'commit_hash_printed' else 64), nc[k]), k
        assert nc[k].startswith(pre), k
    assert c['NECLUSTER_BUILD_NAME'] == 'necluster'
    assert {k: nc[k] for k in TM.BUILD_KEYS} == c['NECLUSTER_BUILD']
    assert nc['cross_sections_sha256'] == TM.PINS['cross_sections_sha256'] == c['XS_SHA256']
    assert nc['commit_hash_printed'] == TM.PINS['commit_hash_printed']
    assert [k for k in PIN_KEYS if nc[k] != TM.PINS[k]] == [
        'executable_sha256', 'libopenmc_sha256', 'build_record_sha256']
    assert TM.NECLUSTER_BUILD_RECORD_SHA256 == nc['build_record_sha256']
    assert TM.PINS['build_record_sha256'] == c['BUILD_RECORD_SHA256']
    assert tuple(TM.BUILD_LABELS) == BUILD_NAMES
    assert TM.BUILD_LABELS['necluster'] == c['NECLUSTER_BUILD_LABEL']
    assert 'P7b2' in TM.BUILD_LABELS['p7b2'] and '407ddfefc' in TM.BUILD_LABELS['p7b2']
    cp = TM.CLUSTER_PREFLIGHT
    assert cp['load_max'] == CLUSTER_LOAD_MAX and type(cp['load_max']) is float
    assert cp['poll_s'] == CLUSTER_POLL_S and tuple(cp['own_names']) == CLUSTER_NAMES
    rule = TM.CLUSTER_PREFLIGHT_RULE
    assert '<= 32.0' in rule and 'every 15 s' in rule and 'by uid' in rule
    assert all(n in rule for n in CLUSTER_NAMES) and 'Runner.Worker' in rule
    assert dict(TM.PREFLIGHT) == {'load_max': 2.0, 'poll_s': 15.0, 'wait_s': 300.0}
    assert dict(TM.E7C) == {'H_s': E7C_H, 'w_s': E7C_W, 'f': E7C_F}
    assert (E7C_H - E7C_W) / E7C_F == E7C_ENTRY
    for fn in (TM.run, TM.export, TM.pin_check):
        assert inspect.signature(fn).parameters['build'].default == 'p7b2', fn.__name__


# ------------------------------------------------------------------ B1: pins per build

def _record_in_layout(layout: str, ent: dict) -> dict:
    """A build record holding the entries ent (executable, libopenmc,
    printed commit) where a record of build `layout` holds them: the P7b2
    record's sha256.prefix_bin, sha256.prefix_lib and branch_head (TFM-C
    P7b2), the cluster record's top-level keys (scripts/necluster_openmc_build.py),
    beside labelled site fields."""
    if layout == 'p7b2':
        return {'sha256': {'prefix_bin': ent['executable_sha256'],
                           'prefix_lib': ent['libopenmc_sha256']},
                'branch_head': ent['commit_hash_printed'], 'host': 'tnas'}
    return dict(ent, host='necluster build worker (a label)', prefix='cluster.prefix')


def _pins_of(build: str, **over):
    """pin_check's arguments for `build`'s own pins (values, cross sections,
    build record sha256, the record in that build's layout); over replaces
    one as _good_pins does (executable_sha256, libopenmc_sha256,
    commit_hash_printed, xs, br_sha, br_bin, br_lib, br_head) and 'layout'
    writes the record in another build's layout."""
    want = TM.BUILDS[build]
    got = {k: over.get(k, want[k]) for k in TM.BUILD_KEYS}
    ent = {'executable_sha256': over.get('br_bin', want['executable_sha256']),
           'libopenmc_sha256': over.get('br_lib', want['libopenmc_sha256']),
           'commit_hash_printed': over.get('br_head', want['commit_hash_printed'])}
    return (got, over.get('xs', want['cross_sections_sha256']),
            over.get('br_sha', want['build_record_sha256']),
            _record_in_layout(over.get('layout', build), ent))


# (_pins_of key, the pin it moves, pin_check's name for it)
PIN_ITEMS = (('executable_sha256', 'executable_sha256', 'executable_sha256'),
             ('libopenmc_sha256', 'libopenmc_sha256', 'libopenmc_sha256'),
             ('commit_hash_printed', 'commit_hash_printed', 'commit_hash_printed'),
             ('xs', 'cross_sections_sha256', 'cross_sections_sha256'),
             ('br_sha', 'build_record_sha256', 'build_record_sha256'),
             ('br_bin', 'executable_sha256', 'build_record.executable_sha256'),
             ('br_lib', 'libopenmc_sha256', 'build_record.libopenmc_sha256'),
             ('br_head', 'commit_hash_printed', 'build_record.commit_hash_printed'))


@pytest.mark.parametrize('build', BUILD_NAMES)
def test_p3b_pin_check_accepts_its_own_build_and_refuses_the_others(build):
    """B1: each build's own pins, its record in its own layout, pass
    pin_check under its name (the record names the build, its label, its
    pins as expected and the record's entries), and fail under the other
    build's name with every pin that differs named: the executable, the
    library and the build record sha256 (the two builds share the commit and
    the library index) and the three record entries (the record's layout is
    the other build's). The default build is p7b2."""
    got, xs, brs, br = _pins_of(build)
    rec = TM.pin_check(got, xs, brs, br, build=build)
    assert rec['pass'] is True and rec['unequal'] == []
    assert rec['build'] == build and rec['build_label'] == TM.BUILD_LABELS[build]
    assert rec['expected'] == dict(TM.BUILDS[build])
    assert rec['build_record_entries'] == {k: TM.BUILDS[build][k] for k in TM.BUILD_KEYS}
    assert rec['got'] == dict(got, cross_sections_sha256=xs, build_record_sha256=brs)
    bad = TM.pin_check(got, xs, brs, br, build=OTHER[build])
    assert bad['pass'] is False and bad['expected'] == dict(TM.BUILDS[OTHER[build]])
    assert sorted(bad['unequal']) == sorted(
        ['executable_sha256', 'libopenmc_sha256', 'build_record_sha256']
        + [f'build_record.{k}' for k in TM.BUILD_KEYS])
    default = TM.pin_check(got, xs, brs, br)
    assert default['build'] == 'p7b2' and default['pass'] is (build == 'p7b2')


@pytest.mark.parametrize('build', BUILD_NAMES)
@pytest.mark.parametrize('what,src,key', PIN_ITEMS)
def test_p3b_pin_check_refuses_the_other_builds_pins_key_by_key(build, what, src, key):
    """B1, key by key: each build with one pin (or one entry of its record)
    replaced by the other build's value fails and names only that pin;
    where the two builds share the value (the printed commit, the library
    index), a foreign one."""
    v = TM.BUILDS[OTHER[build]][src]
    if v == TM.BUILDS[build][src]:
        v = '0' * 40 if src == 'commit_hash_printed' else 'e' * 64
    rec = TM.pin_check(*_pins_of(build, **{what: v}), build=build)
    assert rec['pass'] is False and rec['unequal'] == [key]


@pytest.mark.parametrize('build', BUILD_NAMES)
def test_p3b_build_record_is_read_in_its_builds_layout(build):
    """Item 1 (N22): a build record's three entries are read where that
    build's record holds them; a record in the other build's layout has none
    (all None) and fails pin_check on the three entries, as do no record, an
    empty one and a record that is not a mapping."""
    ent = {k: TM.BUILDS[build][k] for k in TM.BUILD_KEYS}
    none = dict.fromkeys(TM.BUILD_KEYS)
    assert TM.build_record_entries(build, _record_in_layout(build, ent)) == ent
    assert TM.build_record_entries(build, _record_in_layout(OTHER[build], ent)) == none
    for r in (None, {}, ['branch_head'], 'sha256'):
        assert TM.build_record_entries(build, r) == none
    got, xs, brs, _ = _pins_of(build)
    for r in (_record_in_layout(OTHER[build], ent), None, {}):
        rec = TM.pin_check(got, xs, brs, r, build=build)
        assert rec['pass'] is False
        assert sorted(rec['unequal']) == sorted(f'build_record.{k}' for k in TM.BUILD_KEYS)


@pytest.mark.parametrize('name', ['tnas', 'NECLUSTER', 'necluster ', '', None, 'P7b2'])
def test_p3b_unknown_build_names_are_refused(name):
    """Item 1: a build is selected only by its name: any other name (case
    and spaces count) is a ValueError in check_build, pin_check and
    build_record_entries; run_build returns a run record's name as recorded
    and 'p7b2' for a record without one (made before P3b)."""
    with pytest.raises(ValueError, match='unknown build'):
        TM.check_build(name)
    with pytest.raises(ValueError, match='unknown build'):
        TM.pin_check(*_pins_of('p7b2'), build=name)
    with pytest.raises(ValueError, match='unknown build'):
        TM.build_record_entries(name, {})
    assert TM.run_build({'build': name}) == name
    assert TM.run_build({}) == 'p7b2' and TM.run_build({'host': 'tnas'}) == 'p7b2'
    assert TM.run_build({'build': 'necluster'}) == 'necluster'
    assert all(TM.check_build(b) == b for b in BUILD_NAMES)


def test_p3b_no_pinned_cluster_record_fails_the_pins(monkeypatch):
    """A build without a pinned build record cannot pass its pins, even when
    the run records none either (None == None is no pin)."""
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', None)
    got, xs, _, br = _pins_of('necluster')
    rec = TM.pin_check(got, xs, None, br, build='necluster')
    assert rec['pass'] is False and rec['unequal'] == ['build_record_sha256']


def _cluster_build_record(path: Path, **over) -> str:
    """A cluster build record at path (the three build keys of the necluster
    pins at the top level, over replacing them, beside labelled site
    fields); its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ent = {k: over.get(k, TM.NECLUSTER_PINS[k]) for k in TM.BUILD_KEYS}
    return write_json(path, _record_in_layout('necluster', ent))


def test_p3b_build_record_check_per_build(tmp_path, monkeypatch):
    """Item 1 (export's build record): p7b2 needs the file whose sha256 is
    PINS' (the P3a check: no entries read); necluster the file whose sha256
    is the pinned cluster record's and whose top-level entries are the
    necluster pins. Refused (ValueError): no record for either build (N23),
    a record of one build under the other's name, also with its sha256
    pinned for that name (the entries are then not where that build reads
    them), a pinned cluster record whose entries differ (N9), a cluster
    record that is not JSON, a missing file, no pinned cluster record, an
    unknown build."""
    p7 = tmp_path / 'p7b2_build_record.json'
    ent7 = {k: TM.PINS[k] for k in TM.BUILD_KEYS}
    monkeypatch.setitem(TM.PINS, 'build_record_sha256', write_json(p7, _record_in_layout('p7b2', ent7)))
    nc = tmp_path / 'cluster' / 'build_record.json'
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', _cluster_build_record(nc))
    r = TM.build_record_check('p7b2', p7)
    assert r == {'path': str(p7.resolve()), 'sha256': sha256(p7), 'entries': None}
    r = TM.build_record_check('necluster', nc)
    assert r == {'path': str(nc.resolve()), 'sha256': sha256(nc),
                 'entries': {k: TM.NECLUSTER_PINS[k] for k in TM.BUILD_KEYS}}

    def refused(build, path, match):
        with pytest.raises(ValueError, match=match):
            TM.build_record_check(build, path)
    refused('necluster', None, 'needs its build record')
    refused('p7b2', None, 'needs its build record')
    refused('p7b2', nc, 'not the pinned one')
    refused('necluster', p7, 'not the pinned one')
    refused('necluster', tmp_path / 'absent.json', 'not found')
    refused('tnas', nc, 'unknown build')
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', sha256(p7))
    refused('necluster', p7, 'differ from the necluster pins')
    bad = tmp_path / 'bad' / 'build_record.json'
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256',
                        _cluster_build_record(bad, libopenmc_sha256=TM.PINS['libopenmc_sha256']))
    refused('necluster', bad, r"entries \['libopenmc_sha256'\] differ")
    raw = tmp_path / 'raw.json'
    raw.write_bytes(b'\xff\xfe{not json')
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', sha256(raw))
    refused('necluster', raw, 'not readable JSON')
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', None)
    refused('necluster', nc, 'no build record is pinned')


# ------------------------------------------------------------------ B3: the cluster preflight

@pytest.mark.parametrize('name', CLUSTER_NAMES)
def test_p3b_cluster_counts_each_named_process_of_the_user(name):
    """B3 (N7, N8, N18, N21): a process of the running user (by uid) whose
    command name contains a named one (here inside a longer name) blocks,
    counted under that name and once in the total; the same process of
    another user, and any user's Runner.Worker, does not block, and other
    users' openmc processes and every Runner.Worker are counted (recorded)."""
    uid = 1004
    rows = [(uid, f'x{name}9'), (uid, 'bash'), (uid + 1, f'x{name}9'), (uid, 'Runner.Worker'),
            (0, 'Runner.Worker'), (uid + 1, 'openmc'), (0, 'openmc-p7b')]
    c = TM.cluster_counts(rows, uid)
    assert c['uid'] == uid
    assert c['own_blocking'] == {n: int(n == name) for n in CLUSTER_NAMES}
    assert c['own_blocking_total'] == 1 and c['own_blocking_names'] == [f'x{name}9']
    assert c['runner_workers'] == 2
    assert c['other_users_openmc'] == 2 + int(name == 'openmc')
    other = TM.cluster_counts([(uid + 1, f'x{name}9'), (0, name), (uid, 'Runner.Worker')], uid)
    assert other['own_blocking_total'] == 0 and set(other['own_blocking'].values()) == {0}
    assert TM.cluster_clear(dict(c, loadavg=[0.0, 0.0, 0.0])) is False
    assert TM.cluster_clear(dict(other, loadavg=[0.0, 0.0, 0.0])) is True


def test_p3b_cluster_counts_a_process_once_and_cmake_as_make():
    """A command name that contains two names counts under both and once in
    the total; 'cmake' and 'gmake' contain 'make' (containment, card item
    2)."""
    uid = 7
    c = TM.cluster_counts([(uid, 'openmc-make'), (uid, 'cmake'), (uid, 'gmake')], uid)
    assert c['own_blocking'] == {'openmc': 1, 'opensn': 0, 'mpirun': 0, 'make': 3, 'cc1plus': 0}
    assert c['own_blocking_total'] == 3
    assert c['own_blocking_names'] == ['cmake', 'gmake', 'openmc-make']


@pytest.mark.parametrize('load,ok', [
    ((32.0, 0.0, 0.0), True),                                  # at the bound
    ((math.nextafter(32.0, math.inf), 0.0, 0.0), False),       # one ulp above
    ((31.999999999999996, 0.0, 0.0), True),
    ((0.0, 1.0e3, 1.0e3), True),                               # 5- and 15-minute loads ignored
    ((32.0, 64.0, 128.0), True),
    ((33.0, 0.0, 0.0), False),
    ((1.0e3, 0.0, 0.0), False),
    ((math.inf, 0.0, 0.0), False),
    ((math.nan, 0.0, 0.0), False)])                            # not <= 32: not clear
def test_p3b_cluster_clear_at_its_load_bound(load, ok):
    """B3 (N5, N6, N31): the 1-minute load os.getloadavg()[0] <= 32.0 clears
    (32.0 itself, nextafter(32, inf) not, nor an infinite or NaN load,
    which is not <= 32: G22), whatever the 5- and 15-minute loads; a
    blocking process of the user refuses at any load."""
    assert TM.cluster_clear({'loadavg': list(load), 'own_blocking_total': 0}) is ok
    assert TM.cluster_clear({'loadavg': list(load), 'own_blocking_total': 1}) is False


def _cluster_snaps(*states, uid=1004):
    """Snapshot stand-ins from (loadavg, own command names, other users'
    command names, Runner.Worker count) per poll (the last state repeats),
    counted by the tool's cluster_counts; host the worker label."""
    seq = list(states)

    def snap():
        load, own, other, rw = seq.pop(0) if len(seq) > 1 else seq[0]
        rows = ([(uid, c) for c in own] + [(uid + 1, c) for c in other]
                + [(0, 'Runner.Worker')] * rw + [(uid, 'bash')])
        rec = TM.cluster_counts(rows, uid)
        rec.update({'checked': 't', 'loadavg': list(load), 'host': LABEL})
        return rec
    return snap


L0 = (0.5, 0.5, 0.5)
UP = math.nextafter(32.0, math.inf)


@pytest.mark.parametrize('states,ok,polls', [
    ([((32.0, 0.0, 0.0), (), (), 0)], True, 1),             # at the bound: no wait
    ([((UP, 0.0, 0.0), (), (), 0)], False, 5),               # above it: waited out, 60 s / 15 s
    ([((40.0, 1.0, 1.0), (), (), 0), ((32.0, 99.0, 99.0), (), (), 0)], True, 2),
    ([((1.0, 99.0, 99.0), (), (), 0)], True, 1),             # the 5- and 15-minute loads
    ([(L0, ('make',), (), 0)], False, 5),
    ([(L0, ('cc1plus',), (), 0), (L0, ('opensn',), (), 0), (L0, (), (), 0)], True, 3),
    ([(L0, (), ('openmc', 'mpirun'), 0)], True, 1),          # another user's: recorded only
    ([(L0, (), (), 3)], True, 1),                            # Runner.Worker: recorded only
    ([((UP, 0.0, 0.0), ('openmc',), (), 2), (L0, (), ('openmc',), 2)], True, 2)])
def test_p3b_cluster_preflight_polls_until_clear(states, ok, polls):
    """B3, the wait and the polls (N20, N37): polled every 15 s while not
    clear, up to wait_s (60 s: 5 polls), every poll recorded with the worker
    label; a clear first poll ends it at once (no sleep); the last poll
    decides; the 5- and 15-minute loads, other users' processes and
    Runner.Worker are recorded, not judged (no CI-job exit as in the P7b2
    rule); the record names the build, the rule text and its bounds."""
    clk = _Clock()
    rec = TM.cluster_preflight(wait_s=60.0, poll_s=15.0, snapshot=_cluster_snaps(*states),
                               sleep=clk.sleep, clock=clk)
    assert rec['pass'] is ok and rec['n_polls'] == polls == len(rec['polls'])
    assert clk.sleeps == [15.0] * (polls - 1) and rec['waited_s'] == 15.0 * (polls - 1)
    last = states[min(polls, len(states)) - 1]
    assert rec['load1'] == last[0][0] and rec['polls'][-1]['loadavg'] == list(last[0])
    assert rec['own_blocking_total'] == len(last[1])
    assert rec['other_users_openmc'] == sum('openmc' in c for c in last[2])
    assert rec['runner_workers'] == last[3]
    assert all(p['host'] == LABEL for p in rec['polls'])
    assert rec['build'] == 'necluster' and rec['rule'] == TM.CLUSTER_PREFLIGHT_RULE
    assert rec['load_max'] == CLUSTER_LOAD_MAX and rec['poll_s'] == 15.0 and rec['wait_s'] == 60.0
    assert rec['judged'] == ['load1', 'own_blocking_total'] and rec['ci_job'] is False
    assert set(rec['recorded_not_judged']) == {'runner_workers', 'other_users_openmc',
                                               'loadavg[1:]'}


def test_p3b_cluster_preflight_records_every_poll():
    """Every poll is recorded (item 2; the P7b2 rule keeps its last five):
    a load above the bound for 90 s with 15 s polls gives 7 polls, all
    kept."""
    clk = _Clock()
    rec = TM.cluster_preflight(wait_s=90.0, poll_s=15.0,
                               snapshot=_cluster_snaps(((40.0, 0.0, 0.0), (), (), 0)),
                               sleep=clk.sleep, clock=clk)
    assert rec['pass'] is False and rec['n_polls'] == 7 == len(rec['polls'])


def test_p3b_cluster_snapshot_reads_the_users_processes_and_the_label(monkeypatch):
    """One cluster poll (N43): the running user's uid, the 1-, 5- and
    15-minute loads, and as host the worker label given, never
    platform.node() (here a fake host name)."""
    monkeypatch.setattr(platform, 'node', lambda: FAKE_NODE)
    uid = os.getuid()
    monkeypatch.setattr(TM, '_ps_uid_comm', lambda: [(uid, 'xopenmc'), (uid + 1, 'openmc'),
                                                     (uid, 'Runner.Worker')])
    monkeypatch.setattr(os, 'getloadavg', lambda: (3.0, 4.0, 5.0))
    s = TM._cluster_snapshot(LABEL)
    assert s['host'] == LABEL and FAKE_SHORT not in json.dumps(s)
    assert s['uid'] == uid and s['loadavg'] == [3.0, 4.0, 5.0]
    assert s['own_blocking_total'] == 1 and s['other_users_openmc'] == 1
    assert s['runner_workers'] == 1 and TM.cluster_clear(s) is False


def test_p3b_process_table_rows_are_uid_and_command(monkeypatch):
    """The process table (N34): `ps -eo uid=,comm=` read as (int uid,
    command name) rows, leading spaces and command names with spaces
    included, other lines dropped; a failing ps is a refusal. The real
    table holds this process's uid."""
    real = TM._ps_uid_comm()
    assert real and all(type(u) is int and isinstance(c, str) for u, c in real)
    assert os.getuid() in {u for u, _ in real}
    out = '  1004 openmc\n     0 systemd\n1005 make\n 1004 Web Content\nbad line\n\n   12\n'
    seen = []

    def fake(cmd, **kw):
        seen.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout=out, stderr='')
    monkeypatch.setattr(TM.subprocess, 'run', fake)
    rows = TM._ps_uid_comm()
    assert seen == [['ps', '-eo', 'uid=,comm=']]
    assert rows == [(1004, 'openmc'), (0, 'systemd'), (1005, 'make'), (1004, 'Web Content')]
    assert TM.cluster_counts(rows, 1004)['own_blocking_total'] == 1
    assert TM.cluster_counts(rows, 1005)['own_blocking'] == dict(
        {n: 0 for n in CLUSTER_NAMES}, make=1)
    monkeypatch.setattr(TM.subprocess, 'run', lambda cmd, **kw: types.SimpleNamespace(
        returncode=1, stdout='', stderr='ps: bad option'))
    with pytest.raises(ValueError, match='ps exited with 1'):
        TM._ps_uid_comm()


@pytest.mark.parametrize('load,comms,ok', [
    ((1.99, 0.0, 0.0), ('bash',), True),
    ((2.0, 0.0, 0.0), ('bash',), False),
    ((32.0, 0.0, 0.0), ('bash',), False),          # not the cluster bound (N11)
    ((0.5, 0.0, 0.0), ('openmc',), False)])         # any user's openmc
def test_p3b_p7b2_preflight_is_unchanged(monkeypatch, load, comms, ok):
    """B3, the P7b2 rule unchanged (F4.2): 1.99 clears, 2.0 and 32.0 do
    not, and any openmc process blocks, whatever its user: the P7b2
    snapshot reads `ps -eo comm` (no uid) and records platform.node()."""
    seen = []

    def fake(cmd, **kw):
        seen.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout='COMMAND\n' + '\n'.join(comms) + '\n',
                                     stderr='')
    monkeypatch.setattr(TM.subprocess, 'run', fake)
    monkeypatch.setattr(os, 'getloadavg', lambda: load)
    monkeypatch.setattr(platform, 'node', lambda: 'tnas-stand-in')
    clk = _Clock()
    rec = TM.preflight(wait_s=0.0, poll_s=15.0, sleep=clk.sleep, clock=clk)
    assert seen == [['ps', '-eo', 'comm']] and rec['pass'] is ok
    assert rec['polls'][0]['host'] == 'tnas-stand-in'
    assert 'build' not in rec and rec['rule'] == ('Runner.Worker = 0, 1-minute load < 2, no '
                                                  'openmc process (F4.2)')


# ------------------------------------------------------------------ the no-site-string rule

def _probe_file(path: Path, host) -> bytes:
    """An env-probe record with an unusual layout (so that its sha256 is
    the file's, not a re-serialization's); its bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = '{\n   "cpu_model": "stand-in",\t"host": %s }\n' % json.dumps(host)
    path.write_text(body)
    return path.read_bytes()


def test_p3b_host_identity_rule(tmp_path):
    """The owner's rule of 2026-10-18 (N41, N45, N46): host_identity
    returns the label, the env-probe record's file name and the sha256 of
    its bytes, the site config sha256 and host_match = platform.node()
    equals the probe record's host exactly (another host, the first DNS
    label alone, another case, no host, a probe that is not a mapping, or
    an empty node: False); no path of the probe is recorded."""
    probe = tmp_path / 'workers' / 'w2_env_probe.json'
    raw = _probe_file(probe, FAKE_NODE)
    r = TM.host_identity(LABEL, probe, SITE_SHA, node=FAKE_NODE)
    assert r == {'label': LABEL, 'host_probe_name': 'w2_env_probe.json',
                 'host_probe_sha256': hashlib.sha256(raw).hexdigest(),
                 'site_config_sha256': SITE_SHA, 'host_match': True, 'rule': TM.HOST_RULE}
    assert str(tmp_path) not in json.dumps(r)
    assert r['host_probe_sha256'] != sha256_text(json.dumps(json.loads(raw)))
    for host in ('other.fake-cluster.example', FAKE_SHORT, FAKE_NODE.upper(), None, ''):
        _probe_file(probe, host)
        assert TM.host_identity(LABEL, probe, SITE_SHA, node=FAKE_NODE)['host_match'] is False
    probe.write_text(json.dumps({'cpu_model': 'x'}))
    assert TM.host_identity(LABEL, probe, SITE_SHA, node=FAKE_NODE)['host_match'] is False
    probe.write_text(json.dumps([FAKE_NODE]))
    assert TM.host_identity(LABEL, probe, SITE_SHA, node=FAKE_NODE)['host_match'] is False
    _probe_file(probe, '')
    assert TM.host_identity(LABEL, probe, SITE_SHA, node='')['host_match'] is False


@pytest.mark.parametrize('label', [FAKE_NODE, FAKE_SHORT, 'worker QZHOST7', f'{FAKE_SHORT}-w2',
                                   f'on {FAKE_NODE}', '', '   ', None])
def test_p3b_host_label_must_not_hold_the_host(tmp_path, label):
    """The label (N41): empty, blank, missing, or holding the host name or
    its first DNS label (in any case, anywhere) is refused."""
    probe = tmp_path / 'p.json'
    _probe_file(probe, FAKE_NODE)
    with pytest.raises(ValueError, match='host-label'):
        TM.host_identity(label, probe, SITE_SHA, node=FAKE_NODE)


@pytest.mark.parametrize('label', [LABEL, 'worker qzhost', 'w7', 'necluster worker 2 (index 2)'])
def test_p3b_host_label_without_the_host_is_accepted(tmp_path, label):
    """A label that does not contain the host name or its first label is
    accepted (a label that the host name contains is not the host name)."""
    probe = tmp_path / 'p.json'
    _probe_file(probe, FAKE_NODE)
    assert TM.host_identity(label, probe, SITE_SHA, node=FAKE_NODE)['label'] == label


@pytest.mark.parametrize('sha', [SITE_SHA.upper(), SITE_SHA[:-1], SITE_SHA + '0', 'g' * 64,
                                 SITE_SHA + '\n', None, 64])
def test_p3b_site_config_sha256_is_64_lower_case_hex(tmp_path, sha):
    """--site-config-sha256 (N46): exactly 64 lower-case hex digits."""
    probe = tmp_path / 'p.json'
    _probe_file(probe, FAKE_NODE)
    with pytest.raises(ValueError, match='site-config-sha256'):
        TM.host_identity(LABEL, probe, sha, node=FAKE_NODE)


def test_p3b_host_probe_is_required_and_json(tmp_path):
    """--host-probe: required, and a JSON record (a non-JSON file is a
    ValueError)."""
    with pytest.raises(ValueError, match='host-probe'):
        TM.host_identity(LABEL, None, SITE_SHA, node=FAKE_NODE)
    bad = tmp_path / 'p.json'
    bad.write_bytes(b'host: qz\n\xff')
    with pytest.raises(ValueError, match='not a JSON record'):
        TM.host_identity(LABEL, bad, SITE_SHA, node=FAKE_NODE)


def test_p3b_host_names_and_host_scrub():
    """host_names: platform.node() and its first DNS label; host_scrub
    replaces each as a whole token (no letter or digit beside it, or a
    backslash escape such as a JSON \\n before it), in any case, longest
    first, and counts."""
    assert TM.host_names(FAKE_NODE) == {FAKE_NODE, FAKE_SHORT}
    assert TM.host_names('solo') == {'solo'} and TM.host_names('') == set()
    text = (f'{FAKE_NODE} | {FAKE_SHORT}:8080 | "{FAKE_SHORT}" | \\n{FAKE_SHORT} | '
            f'{FAKE_SHORT.upper()} | {FAKE_SHORT}7 | a{FAKE_SHORT} | {FAKE_SHORT}_x')
    got, n = TM.host_scrub(text, TM.host_names(FAKE_NODE))
    assert got == ('<host> | <host>:8080 | "<host>" | \\n<host> | <host> | '
                   f'{FAKE_SHORT}7 | a{FAKE_SHORT} | <host>_x')
    assert n == 6


def _site_paths(base: Path) -> types.SimpleNamespace:
    """A fake home under base (resolved: no symbolic link in the paths) with
    a job directory and its run directory, an OpenMC prefix and a
    cross-section directory."""
    home = base.resolve() / 'home' / FAKE_USER
    s = types.SimpleNamespace(home=home, job=home / 'gw' / 'job-1', prefix=home / 'opt' / 'openmc-nc',
                              xsdir=home / 'data' / 'endfb-vii.1-hdf5')
    s.run = s.job / 'run_seed2001'
    s.exe = s.prefix / 'bin' / 'openmc'
    s.lib = s.prefix / 'lib64' / 'libopenmc.so'
    s.xs = s.xsdir / 'cross_sections.xml'
    for d in (s.run, s.exe.parent, s.lib.parent, s.xsdir):
        d.mkdir(parents=True, exist_ok=True)
    return s


def test_p3b_site_labels_name_the_job_prefix_library_and_home(tmp_path, monkeypatch):
    """site_labels: (absolute prefix, label) pairs, longest first: the
    cross-section directory (cluster.xs_dir), the OpenMC prefix, the
    executable's grandparent (cluster.prefix), the job directory ('': paths
    become relative to it) and the home directory (<home>, by default
    $HOME); a prefix reached through a symbolic link is labelled in both
    forms; the root directory is never a prefix (G21: a home of '/' would
    relabel every path)."""
    s = _site_paths(tmp_path)
    pairs = TM.site_labels(s.job, s.exe, s.xs, home=s.home)
    assert pairs == sorted([(str(s.prefix), 'cluster.prefix'), (str(s.job), ''),
                            (str(s.xsdir), 'cluster.xs_dir'), (str(s.home), '<home>')],
                           key=lambda kv: len(kv[0]), reverse=True)
    link = s.home / 'opt-link'
    link.symlink_to(s.home / 'opt', target_is_directory=True)
    pairs = TM.site_labels(s.job, link / 'openmc-nc' / 'bin' / 'openmc', s.xs, home=s.home)
    assert (str(link / 'openmc-nc'), 'cluster.prefix') in pairs
    assert (str(s.prefix), 'cluster.prefix') in pairs
    assert [len(p) for p, _ in pairs] == sorted((len(p) for p, _ in pairs), reverse=True)
    monkeypatch.setenv('HOME', str(s.home))           # home=None: $HOME (a fake one)
    assert TM.site_labels(s.job) == [(str(s.job), ''), (str(s.home), '<home>')]
    # a home of '/' (or a binary at the root) labels nothing: '/' is never a prefix
    assert TM.site_labels(s.job, home='/') == [(str(s.job), '')]
    assert TM.site_labels(s.job, Path('/qzbin/openmc'), home='/') == [(str(s.job), '')]


def test_p3b_site_scrub_rule(tmp_path):
    """site_scrub (N47, N51, N52): the job directory's paths become relative
    (the directory itself '.'), the prefix, the library directory and the
    home directory become their labels only as whole path prefixes (a
    sibling such as <prefix>x, <prefix>.old, <prefix>-2 or <prefix>_b is
    not the prefix: it falls to <home>); then the user names, case
    insensitive: one of three or more characters as a whole token (also
    after a backslash escape), a shorter one only as a path component; then
    the host names. The counts are per class."""
    s = _site_paths(tmp_path)
    pairs = TM.site_labels(s.job, s.exe, s.xs, home=s.home)
    lines = [
        (f'{s.job}/run_seed2001/run_info.json', 'run_seed2001/run_info.json'),
        (f'cwd "{s.job}"', 'cwd "."'),
        (f'{s.job}x/other', '<home>/gw/job-1x/other'),
        (f'{s.prefix}/bin/openmc', 'cluster.prefix/bin/openmc'),
        (f'{s.prefix}x/bin', '<home>/opt/openmc-ncx/bin'),
        (f'{s.prefix}.old/bin', '<home>/opt/openmc-nc.old/bin'),
        (f'{s.prefix}-2/bin', '<home>/opt/openmc-nc-2/bin'),
        (f'{s.prefix}_b', '<home>/opt/openmc-nc_b'),
        (f'{s.xs}', 'cluster.xs_dir/cross_sections.xml'),
        (f'{s.home}/.cache', '<home>/.cache'),
        (f'user {FAKE_USER} here, {FAKE_USER.upper()}, \\n{FAKE_USER}',
         'user <user> here, <user>, \\n<user>'),
        (f'{FAKE_USER}s x{FAKE_USER} {FAKE_USER}9', f'{FAKE_USER}s x{FAKE_USER} {FAKE_USER}9'),
        (f'/scratch/{FAKE_USER}/tmp', '/scratch/<user>/tmp'),
        ('/srv/ab/data tab ab cab', '/srv/<user>/data tab ab cab'),
        (f'on {FAKE_NODE} ({FAKE_SHORT})', 'on <host> (<host>)'),
    ]
    text = '\n'.join(a for a, _ in lines)
    got, counts = TM.site_scrub(text, pairs, {FAKE_USER, 'ab'}, TM.host_names(FAKE_NODE))
    assert got.split('\n') == [b for _, b in lines]
    assert counts == {'paths': 10, 'users': 5, 'hosts': 2}


def test_p3b_site_scrub_file_keeps_the_raw_bytes(tmp_path):
    """site_scrub_file (N49): the raw bytes are kept, unchanged, in the raw
    directory (created beside the file's directory by the caller's choice),
    the file is rewritten (bytes that are not UTF-8 survive), both sha256
    and the counts are returned, no partial file is left, and an existing
    raw copy is refused with the file left as it was."""
    s = _site_paths(tmp_path)
    f = s.run / 'run_stdout.log'
    raw = (f' Reading U235 from {s.xs.parent}/neutron/U235.h5 for {FAKE_USER}\n'.encode()
           + b'\xff\xfe binary ' + FAKE_SHORT.encode() + b'\n')
    f.write_bytes(raw)
    raw_dir = s.job / 'raw_run_seed2001'
    pairs = TM.site_labels(s.job, s.exe, s.xs, home=s.home)
    r = TM.site_scrub_file(f, raw_dir, pairs, {FAKE_USER}, TM.host_names(FAKE_NODE))
    new = b' Reading U235 from cluster.xs_dir/neutron/U235.h5 for <user>\n\xff\xfe binary <host>\n'
    assert f.read_bytes() == new and (raw_dir / f.name).read_bytes() == raw
    assert r == {'raw_sha256': hashlib.sha256(raw).hexdigest(),
                 'sha256': hashlib.sha256(new).hexdigest(),
                 'replacements': {'paths': 1, 'users': 1, 'hosts': 1}}
    assert sorted(p.name for p in s.run.iterdir()) == ['run_stdout.log']
    with pytest.raises(ValueError, match='exists'):
        TM.site_scrub_file(f, raw_dir, pairs, {FAKE_USER}, set())
    assert f.read_bytes() == new and (raw_dir / f.name).read_bytes() == raw


def test_p3b_site_users_are_the_login_names(monkeypatch):
    """site_users: the login name (getpass), $USER, $LOGNAME and the
    password entry of the uid, empty ones dropped (fake names here)."""
    monkeypatch.setattr(getpass, 'getuser', lambda: FAKE_USER)
    monkeypatch.setenv('USER', 'qzother')
    monkeypatch.delenv('LOGNAME', raising=False)
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: types.SimpleNamespace(pw_name='qzpw'))
    assert TM.site_users() == {FAKE_USER, 'qzother', 'qzpw'}

    def gone(uid):
        raise KeyError(uid)
    monkeypatch.setattr(pwd, 'getpwuid', gone)
    monkeypatch.setenv('USER', '')
    assert TM.site_users() == {FAKE_USER}


def test_p3b_node_label_stands_in_for_platform():
    """_NodeLabel: node() is the label; every other attribute is the
    platform module's."""
    n = TM._NodeLabel(LABEL)
    assert n.node() == LABEL and n.system() == platform.system()
    assert n.python_version() == platform.python_version()


# ------------------------------------------------------------------ run --build necluster

def own_site_scrub(text: str, s, users=(FAKE_USER,), hosts=(FAKE_NODE, FAKE_SHORT)) -> str:
    """This module's transcription of the owner's rule for the fake site s:
    paths below the job directory relative to it (the directory itself
    '.'), the prefix, the cross-section directory and the home directory by
    label as whole path prefixes (longest first), then the user and host
    names as whole tokens."""
    end = r'(?![0-9A-Za-z_.-])'
    for p, lab in sorted([(str(s.job), ''), (str(s.prefix), 'cluster.prefix'),
                          (str(s.xsdir), 'cluster.xs_dir'), (str(s.home), '<home>')],
                         key=lambda kv: -len(kv[0])):
        if lab == '':
            text = text.replace(p + '/', '')
            text = re.sub(re.escape(p) + end, '.', text)
        else:
            text = re.sub(re.escape(p) + end, lab, text)
    for names, lab in ((users, '<user>'), (sorted(hosts, key=len, reverse=True), '<host>')):
        for n in names:
            text = re.sub(r'(?:(?<![0-9A-Za-z])|(?<=\\[A-Za-z]))' + re.escape(n)
                          + r'(?![0-9A-Za-z])', lab, text, flags=re.I)
    return text


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A stand-in cluster job under tmp_path with fake site names: the host
    FAKE_NODE (platform.node()), the user FAKE_USER ($USER, $LOGNAME,
    getpass, the password entry) and its home ($HOME), which holds the job
    directory (the run directory, the cluster build record and the
    env-probe record), the OpenMC prefix and the cross-section directory.
    The executable is a shell script that prints site strings (raw_lines)
    and writes a state point and a summary. tools/tfm_b.py run is the real
    one; stubbed: what binary_provenance reports (the necluster pins), the
    cross-section pin lookup, the OpenMC clone context (a path in the fake
    home), the process table (state['rows']) and the loads
    (state['load']); the P7b2 preflight is counted and must not run.
    go(...) runs `run --build necluster` through the CLI (a KeyboardInterrupt,
    SystemExit or Terminated escaping main fails the test, not the session)."""
    s = _site_paths(tmp_path)
    s.br = s.job / 'build_record_necluster' / 'build_record.json'
    s.probe = s.job / 'workers' / 'w2_env_probe.json'
    for n in RUN_INPUTS:
        (s.run / n).write_text(f'<{n[:-4]}/>\n')
    write_json(s.run / 'mgxs_spec.json', {'inputs_sha256': {n: sha256(s.run / n)
                                                            for n in RUN_INPUTS},
                                          'budget': dict(PILOT)})
    s.xs.write_text('<cross_sections/>\n')
    s.lib.write_bytes(b'libopenmc stand-in\n')
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', _cluster_build_record(s.br))
    s.probe_bytes = _probe_file(s.probe, FAKE_NODE)
    s.raw_lines = [
        f' Reading cross sections XML file from {s.xs}',
        f' Reading U235 from {s.xsdir}/neutron/U235.h5',
        f' Reading materials from {s.run}/materials.xml',
        f' user {FAKE_USER} on {FAKE_NODE} ({FAKE_SHORT}), cache {s.home}/.cache',
        f' the prefix {s.prefix}, a sibling {s.prefix}x/lib',
        f' the job directory {s.job}',
        ' k = 1.00000 +/- 0.00100']
    s.want_lines = [
        ' Reading cross sections XML file from cluster.xs_dir/cross_sections.xml',
        ' Reading U235 from cluster.xs_dir/neutron/U235.h5',
        ' Reading materials from run_seed2001/materials.xml',
        ' user <user> on <host> (<host>), cache <home>/.cache',
        ' the prefix cluster.prefix, a sibling <home>/opt/openmc-ncx/lib',
        ' the job directory .',
        ' k = 1.00000 +/- 0.00100']
    s.exe.write_text('#!/bin/sh\n' + ''.join(f"printf '%s\\n' {shlex.quote(x)}\n"
                                             for x in s.raw_lines)
                     + 'printf sp > statepoint.40.h5\nprintf summary > summary.h5\n')
    s.exe.chmod(0o755)
    monkeypatch.setattr(platform, 'node', lambda: FAKE_NODE)
    monkeypatch.setenv('HOME', str(s.home))
    monkeypatch.setenv('USER', FAKE_USER)
    monkeypatch.setenv('LOGNAME', FAKE_USER)
    monkeypatch.setattr(getpass, 'getuser', lambda: FAKE_USER)
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: types.SimpleNamespace(pw_name=FAKE_USER))
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    nc = TM.NECLUSTER_PINS
    s.binary = {'path': str(s.exe), 'resolved': str(s.exe), 'sha256': nc['executable_sha256'],
                'libopenmc': {'path': str(s.lib), 'sha256': nc['libopenmc_sha256']},
                'commit_hash_printed': nc['commit_hash_printed'],
                'version_output': f'OpenMC version 0.0.0\nCommit hash: {nc["commit_hash_printed"]}'
                                  f'\ninstalled in {s.prefix}\n'}
    uid = os.getuid()
    s.state = {'rows': [(uid, 'bash'), (uid, 'python3'), (uid + 1, 'openmc'),
                        (uid + 2, 'Runner.Worker')],
               'load': (5.0, 40.0, 50.0), 'xs_sha': nc['cross_sections_sha256'], 'b_run': 0,
               'node_in_run': [], 'p7b2_preflight': 0, 'raise': None}
    monkeypatch.setattr(TM.B, 'binary_provenance', lambda x: copy.deepcopy(s.binary))
    monkeypatch.setattr(TM.P, 'cross_section_library', lambda path, run_dir=None: {
        'path': str(s.xs), 'resolved': str(s.xs), 'sha256': s.state['xs_sha']})
    monkeypatch.setattr(TM.B, 'openmc_clone_context', lambda clone=None: {
        'path': str(s.home / 'git' / 'openmc'), 'available': False})
    monkeypatch.setattr(TM, '_ps_uid_comm', lambda: list(s.state['rows']))
    monkeypatch.setattr(os, 'getloadavg', lambda: s.state['load'])

    def no_p7b2_preflight(*a, **k):
        s.state['p7b2_preflight'] += 1
        return {'pass': True, 'ci_job': False}
    monkeypatch.setattr(TM, 'preflight', no_p7b2_preflight)
    real_run = TM.B.run

    def b_run(run_dir, binary_path, xs_path):
        s.state['b_run'] += 1
        s.state['node_in_run'].append(TM.B.platform.node())
        if s.state['raise'] is not None:
            write_json(Path(run_dir) / 'run_info.json',
                       {'tool': 'tfm_b run', 'returncode': 1, 'host': TM.B.platform.node(),
                        'run_dir': str(run_dir)})
            raise s.state['raise']
        return real_run(run_dir, binary_path, xs_path)
    monkeypatch.setattr(TM.B, 'run', b_run)

    def go(*extra, label=LABEL, probe=s.probe, site_sha=SITE_SHA, build_record=s.br,
           build='necluster'):
        argv = ['run', '--run-dir', str(s.run), '--openmc-binary', str(s.exe),
                '--cross-sections', str(s.xs), '--build-record', str(build_record),
                '--preflight-wait-s', '0', '--phase', 'P3b']
        for opt, v in (('--build', build), ('--host-label', label), ('--host-probe', probe),
                       ('--site-config-sha256', site_sha)):
            if v is not None:
                argv += [opt, str(v)]
        try:
            rc = TM.main(argv + list(extra))
        except (KeyboardInterrupt, SystemExit, TM.Terminated) as exc:
            # a necluster run exits 2 on these (d4b64c4); one escaping main
            # fails the test here instead of ending pytest's session
            pytest.fail(f'main raised {type(exc).__name__}({exc!s}) instead of exiting 2')
        rp = s.run / 'mgxs_run.json'
        return (rc, json.loads(rp.read_text()) if rp.is_file() else None,
                sorted(s.run.glob('refused-*.json')))
    s.go = go
    return s


SITE_FILES = ('mgxs_run.json', 'run_info.json', 'run_stdout.log')


def _no_site_string(text: str, s, where='') -> None:
    """None of the fake site's strings in text: the home directory (every
    site path lies below it), the user, the host and its first label."""
    low = text.lower()
    for bad in (str(s.home), FAKE_USER, FAKE_NODE, FAKE_SHORT):
        assert bad.lower() not in low, (where, bad)


def test_p3b_necluster_run_records_no_site_string(site, capsys):
    """A necluster run on the stand-in site (the real tools/tfm_b.py run):
    exit 0; the cluster preflight, never the P7b2 one (N11), one poll with
    the label (N43), the user's own processes only judged (another user's
    openmc and a Runner.Worker recorded); tools/tfm_b.py saw the label as
    platform.node() during the run (N39) and its platform module is back
    afterwards (N42). mgxs_run.json, run_info.json and run_stdout.log hold
    no fake home path, user or host (N38, N47, N48): the host is the label
    (with the probe's sha256, the site config sha256 and host_match True),
    paths are relative to the job directory or labelled (cluster.prefix,
    cluster.xs_dir, <home>), the log is this module's expected text and
    run_info.json this module's own scrub of its raw bytes; the raw bytes of
    both are kept in <job>/raw_run_seed2001/ beside, not inside, the run
    directory (N49), with both sha256 recorded; run_info_sha256 is the
    rewritten file's and load_run accepts the run (N50). Build, label,
    phase and the pins are recorded."""
    rc, rec, refused = site.go()
    assert rc == 0 and refused == [] and site.state['b_run'] == 1
    assert site.state['p7b2_preflight'] == 0 and site.state['node_in_run'] == [LABEL]
    assert TM.B.platform is platform and TM.B.platform.node() == FAKE_NODE
    for n in SITE_FILES:
        _no_site_string((site.run / n).read_text(), site, n)
    assert rec['host'] == LABEL and rec['build'] == 'necluster' and rec['phase'] == 'P3b'
    assert rec['build_label'] == _tfm_c_consts()['NECLUSTER_BUILD_LABEL']
    assert rec['error'] is None and rec['OMP_NUM_THREADS'] == '12'
    assert rec['host_identity'] == {
        'label': LABEL, 'host_probe_name': 'w2_env_probe.json',
        'host_probe_sha256': hashlib.sha256(site.probe_bytes).hexdigest(),
        'site_config_sha256': SITE_SHA, 'host_match': True, 'rule': TM.HOST_RULE,
        'run_info_host_is_label': True, 'run_info_host_names_found': 0,
        'record_host_names_scrubbed': 0}
    assert rec['run_dir'] == 'run_seed2001'
    assert rec['openmc_binary']['path'] == 'cluster.prefix/bin/openmc'
    assert rec['openmc_binary']['libopenmc']['path'] == 'cluster.prefix/lib64/libopenmc.so'
    assert rec['openmc_binary']['version_output'].endswith('installed in cluster.prefix\n')
    assert rec['cross_sections']['path'] == 'cluster.xs_dir/cross_sections.xml'
    pins = rec['pins']
    assert pins['pass'] is True and pins['build'] == 'necluster'
    assert pins['expected'] == dict(TM.NECLUSTER_PINS)
    assert pins['build_record_path'] == 'build_record_necluster/build_record.json'
    assert pins['build_record_entries'] == {k: TM.NECLUSTER_PINS[k] for k in TM.BUILD_KEYS}
    pf = rec['preflight']
    assert pf['build'] == 'necluster' and pf['pass'] is True and pf['n_polls'] == 1
    assert pf['rule'] == TM.CLUSTER_PREFLIGHT_RULE and pf['load1'] == 5.0
    assert pf['polls'][0]['host'] == LABEL and pf['polls'][0]['uid'] == os.getuid()
    assert pf['polls'][0]['loadavg'] == [5.0, 40.0, 50.0]
    assert pf['other_users_openmc'] == 1 and pf['runner_workers'] == 1
    assert pf['own_blocking_total'] == 0
    # the files
    assert (site.run / 'run_stdout.log').read_text() == '\n'.join(site.want_lines) + '\n'
    raw = site.job / 'raw_run_seed2001'
    assert sorted(p.name for p in raw.iterdir()) == ['run_info.json', 'run_stdout.log']
    assert (raw / 'run_stdout.log').read_text() == '\n'.join(site.raw_lines) + '\n'
    raw_info = (raw / 'run_info.json').read_text()
    assert json.loads(raw_info)['host'] == LABEL and json.loads(raw_info)['run_dir'] == str(site.run)
    assert (site.run / 'run_info.json').read_text() == own_site_scrub(raw_info, site)
    info = json.loads((site.run / 'run_info.json').read_text())
    assert info['host'] == LABEL and info['run_dir'] == info['cwd'] == 'run_seed2001'
    assert info['command'] == ['cluster.prefix/bin/openmc']
    assert info['OPENMC_CROSS_SECTIONS'] == 'cluster.xs_dir/cross_sections.xml'
    assert info['openmc_clone_at_run']['path'] == '<home>/git/openmc'
    assert info['returncode'] == 0
    sc = rec['site_scrub']
    assert sc['job_dir'] == '.' and sc['raw_dir'] == 'raw_run_seed2001'
    for n in ('run_info.json', 'run_stdout.log'):
        assert sc['files'][n]['raw_sha256'] == sha256(raw / n)
        assert sc['files'][n]['sha256'] == sha256(site.run / n)
    assert sc['files']['run_stdout.log']['replacements'] == {'paths': 7, 'users': 1, 'hosts': 2}
    assert rec['run_info_sha256'] == sha256(site.run / 'run_info.json')
    assert sorted(p.name for p in site.run.iterdir()) == sorted(
        [*RUN_INPUTS, 'mgxs_spec.json', 'mgxs_run.json', 'run_info.json', 'run_stdout.log',
         'statepoint.40.h5', 'summary.h5'])
    assert sorted(p.name for p in site.job.iterdir()) == [
        'build_record_necluster', 'raw_run_seed2001', 'run_seed2001', 'workers']
    loaded = TM.load_run(site.run)
    assert loaded['record'] == rec and loaded['statepoint_sha256'] == sha256(
        site.run / 'statepoint.40.h5')
    capsys.readouterr()


def test_p3b_necluster_run_with_a_job_dir_above(site, capsys):
    """--job-dir: the records give paths relative to it (a grandparent of
    the run directory here) and the raw copies go into <job>/raw_<run>/."""
    rc, rec, _ = site.go('--job-dir', str(site.job.parent))
    assert rc == 0 and rec['run_dir'] == 'job-1/run_seed2001'
    assert rec['pins']['build_record_path'] == 'job-1/build_record_necluster/build_record.json'
    assert (site.job.parent / 'raw_run_seed2001' / 'run_info.json').is_file()
    assert not (site.job / 'raw_run_seed2001').exists()
    info = json.loads((site.run / 'run_info.json').read_text())
    assert info['run_dir'] == 'job-1/run_seed2001'
    for n in SITE_FILES:
        _no_site_string((site.run / n).read_text(), site, n)
    capsys.readouterr()


@pytest.mark.parametrize('what', ['host_match', 'libopenmc', 'executable', 'cross sections',
                                  'record entries', 'P7b2 build record', 'threads',
                                  'own make process', 'own openmc process'])
def test_p3b_necluster_run_refusals_are_recorded_without_site_strings(site, monkeypatch, capsys,
                                                                       what):
    """Refusals of a necluster run (exit 2, tools/tfm_b.py not run, no run
    record, one refused-*.json): a worker other than the probe record's
    (host_match False, N40), the P7b2 library or executable, another
    library index (N35), a pinned cluster record with the P7b2 library as
    its entry (N9), the P7b2 build record (its sha256 and its entries,
    which the cluster layout does not find), 6 threads, the user's own make
    or openmc process (the cluster preflight, every poll recorded); the
    refusal record holds the label as host and no fake site string."""
    k = {'p': {}}
    if what == 'host_match':
        _probe_file(site.probe, 'another.fake-cluster.example')
    elif what == 'libopenmc':
        site.binary['libopenmc']['sha256'] = TM.PINS['libopenmc_sha256']
    elif what == 'executable':
        site.binary['sha256'] = TM.PINS['executable_sha256']
    elif what == 'cross sections':
        site.state['xs_sha'] = 'f' * 64
    elif what == 'record entries':
        bad = site.job / 'other_record' / 'build_record.json'
        monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', _cluster_build_record(
            bad, libopenmc_sha256=TM.PINS['libopenmc_sha256']))
        k['p'] = {'build_record': bad}
    elif what == 'P7b2 build record':
        p7 = site.job / 'p7b2' / 'build_record.json'
        p7.parent.mkdir()
        write_json(p7, _build_record_ok())
        k['p'] = {'build_record': p7}
    elif what == 'threads':
        monkeypatch.setenv('OMP_NUM_THREADS', '6')
    elif what == 'own make process':
        site.state['rows'].append((os.getuid(), 'make'))
    elif what == 'own openmc process':
        site.state['rows'].append((os.getuid(), 'openmc'))
    rc, rec, refused = site.go(**k['p'])
    err = capsys.readouterr().err
    assert rc == 2 and rec is None and site.state['b_run'] == 0 and len(refused) == 1
    text = refused[0].read_text()
    _no_site_string(text, site, what)
    r = json.loads(text)
    assert r['host'] == LABEL and r['build'] == 'necluster' and r['run_dir'] == 'run_seed2001'
    unequal = {'libopenmc': ['libopenmc_sha256'], 'executable': ['executable_sha256'],
               'cross sections': ['cross_sections_sha256'],
               'record entries': ['build_record.libopenmc_sha256'],
               'P7b2 build record': ['build_record_sha256'] + [
                   f'build_record.{x}' for x in TM.BUILD_KEYS]}
    if what in unequal:
        assert r['pins']['pass'] is False and r['pins']['unequal'] == unequal[what]
    if what == 'host_match':
        assert 'host_match is False' in r['refused'] and 'pins' not in r
        assert r['host_identity']['host_match'] is False
    if what.startswith('own'):
        pf = r['preflight']
        assert r['refused'] == 'preflight not clear' and pf['pass'] is False
        assert pf['own_blocking_total'] == 1 and all(p['host'] == LABEL for p in pf['polls'])
        assert 'cluster preflight not clear' in err
    assert site.state['p7b2_preflight'] == 0


@pytest.mark.parametrize('what', ['label is the host', 'label is the first label', 'no label',
                                  'no probe', 'site sha', 'job dir is the run dir',
                                  'job dir elsewhere', 'no build record'])
def test_p3b_necluster_run_usage_refusals(site, capsys, what):
    """Refused before anything is written (exit 2, no file in the run
    directory, tools/tfm_b.py not run): a label holding the host name or its
    first DNS label (N41), no label, no probe, a malformed site config
    sha256, a job directory that is not above the run directory, and (the
    API) no build record (N23)."""
    if what == 'no build record':
        before = sorted(p.name for p in site.run.iterdir())
        with pytest.raises(ValueError, match='needs its build record'):
            TM.run(site.run, str(site.exe), str(site.xs), None, wait_s=0.0, build='necluster',
                   host_label=LABEL, host_probe=site.probe, site_config_sha256=SITE_SHA)
        refused = sorted(site.run.glob('refused-*.json'))
        assert len(refused) == 1 and site.state['b_run'] == 0
        _no_site_string(refused[0].read_text(), site)
        assert sorted(p.name for p in site.run.iterdir()) == sorted(before + [refused[0].name])
        return
    kw, extra = {}, ()
    if what == 'label is the host':
        kw = {'label': f'worker {FAKE_NODE}'}
    elif what == 'label is the first label':
        kw = {'label': FAKE_SHORT.upper()}
    elif what == 'no label':
        kw = {'label': None}
    elif what == 'no probe':
        kw = {'probe': None}
    elif what == 'site sha':
        kw = {'site_sha': SITE_SHA.upper()}
    elif what == 'job dir is the run dir':
        extra = ('--job-dir', str(site.run))
    elif what == 'job dir elsewhere':
        extra = ('--job-dir', str(site.home / 'elsewhere'))
    before = sorted(p.name for p in site.run.iterdir())
    rc, rec, refused = site.go(*extra, **kw)
    assert rc == 2 and rec is None and refused == [] and site.state['b_run'] == 0
    assert sorted(p.name for p in site.run.iterdir()) == before
    assert not (site.job / 'raw_run_seed2001').exists()
    capsys.readouterr()


@pytest.mark.parametrize('exc', [RuntimeError('OpenMC exited with 1'), KeyboardInterrupt(),
                                 SystemExit(3)], ids=['Exception', 'KeyboardInterrupt',
                                                      'SystemExit'])
def test_p3b_platform_swap_is_restored_on_every_path(site, sigterm_prev, capsys, exc):
    """The B.platform swap (N42): during tools/tfm_b.py run its platform is
    the stand-in (node() the label), and afterwards it is the platform
    module again on every path out of the run: an Exception (recorded in
    mgxs_run.json, exit 2, the files scrubbed and the raw copy kept), and a
    BaseException (KeyboardInterrupt, SystemExit), which run re-raises (the
    finally restores before it propagates); after a success too
    (test_p3b_necluster_run_records_no_site_string). Retargeted at d4b64c4
    (REV-e4c75fe-01; the intent kept): a necluster run now records a
    BaseException as it records an Exception before re-raising it, so
    mgxs_run.json holds the error ('KeyboardInterrupt: ', 'SystemExit: 3'),
    run_info.json is scrubbed with its raw copy kept and no site string is
    written; the previous SIGTERM handler is back on every path. The CLI's
    exit 2 on an interruption is test_p3b_interrupted_necluster_run_in_process's."""
    site.state['raise'] = exc
    if isinstance(exc, Exception):
        rc, rec, refused = site.go()
        assert rc == 2 and refused == []
    else:
        with pytest.raises(type(exc)) as got:
            TM.run(site.run, str(site.exe), str(site.xs), str(site.br), wait_s=0.0,
                   phase='P3b', build='necluster', host_label=LABEL, host_probe=site.probe,
                   site_config_sha256=SITE_SHA)
        assert got.value is exc
        rec = json.loads((site.run / 'mgxs_run.json').read_text())
        assert sorted(site.run.glob('refused-*.json')) == []
    assert rec['error'] == f'{type(exc).__name__}: {exc}'
    assert rec['error'] == {'Exception': 'RuntimeError: OpenMC exited with 1',
                            'KeyboardInterrupt': 'KeyboardInterrupt: ',
                            'SystemExit': 'SystemExit: 3'}[
                                'Exception' if isinstance(exc, Exception) else type(exc).__name__]
    assert 'sigterm' not in rec
    assert json.loads((site.run / 'run_info.json').read_text())['run_dir'] == 'run_seed2001'
    assert (site.job / 'raw_run_seed2001' / 'run_info.json').is_file()
    assert rec['host_identity']['run_info_host_is_label'] is True
    for n in ('mgxs_run.json', 'run_info.json'):
        _no_site_string((site.run / n).read_text(), site, n)
    assert site.state['node_in_run'] == [LABEL]
    assert TM.B.platform is platform and TM.B.platform.node() == FAKE_NODE
    assert signal.getsignal(signal.SIGTERM) is sigterm_prev.handler
    capsys.readouterr()


# ------------------------------------------------------------------ the interrupted necluster run
#
# REV-e4c75fe-01 (d4b64c4): a necluster run installs a SIGTERM handler
# (_SigtermGuard) for its duration, which raises Terminated on the first
# SIGTERM (GNU timeout at its limit) while OpenMC runs or before; a
# Terminated, KeyboardInterrupt or SystemExit ends the run as a failed run
# (exit 2, no traceback): before OpenMC a scrubbed refused-<UTC>.json, after
# it the scrub and mgxs_run.json with the error (and the 'sigterm' block
# after a SIGTERM); main prints its failure line, the written path and
# argparse errors scrubbed. A p7b2 run installs no handler and behaves as in
# P3a. SIGKILL (exit 137) cannot be handled in the process (SIGKILL_NOTE, a
# P3 procedure note; not tested). In-process tests send SIGTERM to pytest's
# own process only while the tool's guard is the handler (_sigterm_self), and
# the sigterm_prev fixture installs a recording handler beforehand, so that
# no SIGTERM, also under a mutant, can end pytest.

TERMINATED = ('Terminated: SIGTERM received: the run is ended as killed (GNU timeout at its '
              'limit exits 124)')
INTERRUPTS = ('KeyboardInterrupt', 'SystemExit', 'SIGTERM')


@pytest.fixture
def sigterm_prev():
    """This test's SIGTERM handler, installed before the run: a Python
    function that only records, so that no SIGTERM reaching it ends pytest;
    pytest's own handler is restored afterwards."""
    got = []

    def prev(signum, frame):
        got.append(signum)
    old = signal.signal(signal.SIGTERM, prev)
    try:
        yield types.SimpleNamespace(handler=prev, got=got)
    finally:
        signal.signal(signal.SIGTERM, old)


def _sigterm_self() -> None:
    """SIGTERM to this process, sent only while the tool's guard is the
    handler (an AssertionError otherwise: never a signal that could end
    pytest)."""
    h = signal.getsignal(signal.SIGTERM)
    assert isinstance(h, TM._SigtermGuard), h
    os.kill(os.getpid(), signal.SIGTERM)


def _interrupt(kind: str, s) -> None:
    """Interrupt the run here: KeyboardInterrupt or SystemExit with a text
    holding fake site strings (a path below the home, the host), or SIGTERM
    (the guard raises Terminated)."""
    msg = f'stopped at {s.home}/scratch on {FAKE_NODE}'
    if kind == 'KeyboardInterrupt':
        raise KeyboardInterrupt(msg)
    if kind == 'SystemExit':
        raise SystemExit(msg)
    _sigterm_self()
    raise AssertionError('the SIGTERM did not interrupt the run')


def _interrupt_text(kind: str) -> str:
    """The scrubbed error text of _interrupt(kind)."""
    return TERMINATED if kind == 'SIGTERM' else f'{kind}: stopped at <home>/scratch on <host>'


def _sigterm_block(rec: dict, raised: bool, n=(1,)) -> None:
    st = rec['sigterm']
    assert set(st) == {'received_utc', 'raised', 'rule'}
    assert st['raised'] is raised and st['rule'] == TM.SIGTERM_RULE
    assert len(st['received_utc']) in n, st['received_utc']
    assert all(isinstance(t, str) and t.endswith('+00:00') for t in st['received_utc'])


def test_p3b_sigterm_guard_raises_once_and_records_every_signal():
    """_SigtermGuard (M4, M6, M12, M20): armed, the first SIGTERM disarms it
    and raises Terminated, whose text names SIGTERM and GNU timeout's 124;
    every later one is recorded (UTC) and not raised; a guard disarmed
    before any SIGTERM records it and never raises. Terminated is a
    BaseException and not an Exception, as KeyboardInterrupt, so that no
    `except Exception` below the run swallows it. _sigterm_note adds the
    'sigterm' block (the times, raised, the rule) only after a SIGTERM; the
    rule names the exits (124, 2), the two records and the SIGKILL residual
    (137)."""
    assert issubclass(TM.Terminated, BaseException) and not issubclass(TM.Terminated, Exception)
    g = TM._SigtermGuard()
    assert (g.armed, g.raised, g.received) == (True, False, [])
    rec = {}
    TM._sigterm_note(rec, g)
    TM._sigterm_note(rec, None)
    assert rec == {}
    with pytest.raises(TM.Terminated) as e:
        g(signal.SIGTERM, None)
    assert f'{type(e.value).__name__}: {e.value}' == TERMINATED
    assert (g.armed, g.raised, len(g.received)) == (False, True, 1)
    assert g(signal.SIGTERM, None) is None
    assert (g.armed, g.raised, len(g.received)) == (False, True, 2)
    TM._sigterm_note(rec, g)
    assert rec == {'sigterm': {'received_utc': g.received, 'raised': True,
                               'rule': TM.SIGTERM_RULE}}
    _sigterm_block(rec, True, n=(2,))
    late = TM._SigtermGuard()
    late.armed = False
    assert late(signal.SIGTERM, None) is None
    assert (late.armed, late.raised, len(late.received)) == (False, False, 1)
    rec = {}
    TM._sigterm_note(rec, late)
    _sigterm_block(rec, False)
    for s in ('124', 'exit 2', 'refused-<UTC>.json', 'mgxs_run.json', 'SIGKILL', '137'):
        assert s in TM.SIGTERM_RULE, s


@pytest.mark.parametrize('kind', INTERRUPTS)
@pytest.mark.parametrize('where', ['pins', 'preflight', 'openmc'])
def test_p3b_interrupted_necluster_run_in_process(site, sigterm_prev, monkeypatch, capsys, where,
                                                  kind):
    """An interrupted necluster run through the CLI (M7, M8, M10, M11, M13,
    M14, M16, M17, M20, M21; V35): a KeyboardInterrupt or SystemExit whose
    text holds a fake home path and the host, or a SIGTERM (the guard raises
    Terminated), during the pins (what binary_provenance reports), in the
    cluster preflight (its first poll) or while tools/tfm_b.py runs OpenMC
    (after the stand-in printed the site's raw lines into run_stdout.log
    and left run_info.json.partial, as a SIGTERM inside tfm_b's atomic write
    would): exit 2, no traceback, stdout empty, the failure line on stderr
    scrubbed. Before OpenMC one refused-*.json, scrubbed, whose refused is
    the error (in the preflight 'interrupted in the cluster preflight: '
    and the error, with the pins and no preflight); during OpenMC no
    refusal and mgxs_run.json with the error, run_stdout.log and
    run_info.json.partial scrubbed (this module's expected text and own
    scrub) with their raw bytes in raw_run_seed2001/, no run_info.json,
    run_info_sha256 None and run_info_host_is_label False (no run_info.json;
    REV-dcacf33-01). After a SIGTERM the record holds the 'sigterm' block
    (one time, raised True), else none; the SIGTERM went to the guard, not
    to the previous handler, which is back afterwards; tfm_b's platform is
    the platform module again; no file holds a fake site string."""
    partial = json.dumps({'host': FAKE_NODE, 'run_dir': str(site.run),
                          'cwd': f'{site.home}/elsewhere'})
    if where == 'pins':
        def prov(x):
            _interrupt(kind, site)
        monkeypatch.setattr(TM.B, 'binary_provenance', prov)
    elif where == 'preflight':
        def ps():
            site.state['polls'] = site.state.get('polls', 0) + 1
            _interrupt(kind, site)
        monkeypatch.setattr(TM, '_ps_uid_comm', ps)
    else:
        def b_run(run_dir, binary_path, xs_path):
            site.state['b_run'] += 1
            site.state['node_in_run'].append(TM.B.platform.node())
            site.state['handler_in_run'] = signal.getsignal(signal.SIGTERM)
            (Path(run_dir) / 'run_stdout.log').write_text('\n'.join(site.raw_lines) + '\n')
            (Path(run_dir) / 'run_info.json.partial').write_text(partial)
            _interrupt(kind, site)
        monkeypatch.setattr(TM.B, 'run', b_run)
    rc, rec, refused = site.go()
    cap = capsys.readouterr()
    text = _interrupt_text(kind)
    assert rc == 2 and cap.out == ''
    assert cap.err == f'mgxs_surrogate failed: {text}\n'
    assert sigterm_prev.got == []
    assert signal.getsignal(signal.SIGTERM) is sigterm_prev.handler
    assert TM.B.platform is platform and site.state['p7b2_preflight'] == 0
    for p in site.run.iterdir():
        _no_site_string(p.read_text(), site, p.name)
    if where != 'openmc':
        assert rec is None and len(refused) == 1 and site.state['b_run'] == 0
        assert not (site.job / 'raw_run_seed2001').exists()
        r = json.loads(refused[0].read_text())
        assert r['host'] == LABEL and r['build'] == 'necluster' and r['run_dir'] == 'run_seed2001'
        assert r['host_identity']['label'] == LABEL and 'preflight' not in r
        if where == 'pins':
            assert r['refused'] == text and 'pins' not in r
        else:
            assert site.state['polls'] == 1
            assert r['refused'] == f'interrupted in the cluster preflight: {text}'
            assert r['pins']['pass'] is True and r['OMP_NUM_THREADS'] == '12'
        if kind == 'SIGTERM':
            _sigterm_block(r, True)
        else:
            assert 'sigterm' not in r
        assert sorted(p.name for p in site.run.iterdir()) == sorted(
            [*RUN_INPUTS, 'mgxs_spec.json', refused[0].name])
        return
    assert refused == [] and site.state['b_run'] == 1 and site.state['node_in_run'] == [LABEL]
    h = site.state['handler_in_run']
    assert isinstance(h, TM._SigtermGuard) and h.armed is False   # disarmed after the run
    assert rec['error'] == text and rec['preflight']['pass'] is True
    if kind == 'SIGTERM':
        _sigterm_block(rec, True)
        assert h.raised is True
    else:
        assert 'sigterm' not in rec and h.raised is False
    raw = site.job / 'raw_run_seed2001'
    assert (site.run / 'run_stdout.log').read_text() == '\n'.join(site.want_lines) + '\n'
    assert (raw / 'run_stdout.log').read_text() == '\n'.join(site.raw_lines) + '\n'
    assert (raw / 'run_info.json.partial').read_text() == partial
    assert (site.run / 'run_info.json.partial').read_text() == own_site_scrub(partial, site)
    files = rec['site_scrub']['files']
    assert sorted(files) == ['run_info.json.partial', 'run_stdout.log']
    for n in files:
        assert files[n]['raw_sha256'] == sha256(raw / n) and files[n]['sha256'] == sha256(
            site.run / n)
    assert not (site.run / 'run_info.json').exists() and rec['run_info_sha256'] is None
    hi = rec['host_identity']
    assert hi['run_info_host_is_label'] is False and hi['run_info_host_names_found'] == 0
    assert hi['record_host_names_scrubbed'] == (0 if kind == 'SIGTERM' else 1)
    assert sorted(p.name for p in site.run.iterdir()) == sorted(
        [*RUN_INPUTS, 'mgxs_spec.json', 'mgxs_run.json', 'run_stdout.log',
         'run_info.json.partial'])


def test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised(site, sigterm_prev,
                                                                    monkeypatch, capsys):
    """The guard is disarmed once tools/tfm_b.py run has returned (M4, M5,
    M12): a SIGTERM during the scrub (sent as the first file is scrubbed)
    is recorded only: the run ends normally (exit 0, 'wrote' on stdout),
    every file scrubbed as on a run without it, and mgxs_run.json holds the
    'sigterm' block with one time and raised False; the guard was the
    handler then (disarmed), the previous handler is back afterwards and
    never saw the signal."""
    real = TM.site_scrub_file
    seen = []

    def scrub_file(path, raw_dir, pairs, users, names):
        if not seen:
            site.state['handler_late'] = signal.getsignal(signal.SIGTERM)
            _sigterm_self()
        seen.append(Path(path).name)
        return real(path, raw_dir, pairs, users, names)
    monkeypatch.setattr(TM, 'site_scrub_file', scrub_file)
    rc, rec, refused = site.go()
    cap = capsys.readouterr()
    assert rc == 0 and refused == [] and rec['error'] is None and site.state['b_run'] == 1
    assert cap.out == 'wrote run_seed2001/mgxs_run.json\n' and cap.err == ''
    assert seen == ['run_info.json', 'run_stdout.log']
    h = site.state['handler_late']
    assert isinstance(h, TM._SigtermGuard) and h.armed is False and h.raised is False
    _sigterm_block(rec, False)
    assert rec['host_identity']['run_info_host_is_label'] is True
    assert (site.run / 'run_stdout.log').read_text() == '\n'.join(site.want_lines) + '\n'
    for n in SITE_FILES:
        _no_site_string((site.run / n).read_text(), site, n)
    assert sigterm_prev.got == [] and signal.getsignal(signal.SIGTERM) is sigterm_prev.handler


@pytest.mark.parametrize('path', ['success', 'openmc fails', 'usage refusal', 'pins refusal',
                                  'preflight not clear'])
def test_p3b_necluster_sigterm_handler_is_the_runs_only(site, sigterm_prev, monkeypatch, capsys,
                                                        path):
    """The necluster run's SIGTERM handler (M1, M3): run sets it exactly
    once, to a _SigtermGuard, armed while tools/tfm_b.py runs, and sets the
    previous handler (this test's) back exactly once on every path out of
    run (success, a failed OpenMC run, a pin refusal after the guard is
    installed, the preflight not clear); a usage refusal before it (a label
    holding the host name) touches no handler. No SIGTERM: no 'sigterm'
    block in any record."""
    calls = []
    real_signal = signal.signal

    def rec_signal(sig, handler):
        calls.append((sig, handler))
        return real_signal(sig, handler)
    monkeypatch.setattr(signal, 'signal', rec_signal)
    inner = TM.B.run

    def b_run(*a):
        h = signal.getsignal(signal.SIGTERM)
        site.state['handler_in_run'] = (h, getattr(h, 'armed', None))
        return inner(*a)
    monkeypatch.setattr(TM.B, 'run', b_run)
    kw = {}
    if path == 'openmc fails':
        site.state['raise'] = RuntimeError('OpenMC exited with 1')
    elif path == 'usage refusal':
        kw = {'label': f'worker {FAKE_NODE}'}
    elif path == 'pins refusal':
        site.binary['sha256'] = TM.PINS['executable_sha256']
    elif path == 'preflight not clear':
        site.state['rows'].append((os.getuid(), 'make'))
    rc, rec, refused = site.go(**kw)
    capsys.readouterr()
    assert rc == (0 if path == 'success' else 2)
    assert signal.getsignal(signal.SIGTERM) is sigterm_prev.handler and sigterm_prev.got == []
    if path == 'usage refusal':
        assert calls == [] and rec is None and refused == []
        return
    assert [c[0] for c in calls] == [signal.SIGTERM, signal.SIGTERM]
    assert isinstance(calls[0][1], TM._SigtermGuard) and calls[1][1] is sigterm_prev.handler
    if path in ('success', 'openmc fails'):
        h, armed = site.state['handler_in_run']
        assert h is calls[0][1] and armed is True and h.armed is False
        assert 'sigterm' not in rec and refused == []
    else:
        assert rec is None and len(refused) == 1 and 'handler_in_run' not in site.state
        assert 'sigterm' not in json.loads(refused[0].read_text())


@pytest.mark.parametrize('host', ['necluster worker 9', FAKE_NODE])
def test_p3b_run_info_host_is_label_only_for_the_label(site, sigterm_prev, monkeypatch, capsys,
                                                       host):
    """REV-dcacf33-01 (V35): host_identity's run_info_host_is_label is
    False when tools/tfm_b.py's run_info.json names another host than the
    label (another worker's label, or the host name itself, which the scrub
    turns into <host>); True only when it names the label
    (test_p3b_necluster_run_records_no_site_string) and False without a
    run_info.json (the interrupted runs)."""
    def b_run(run_dir, binary_path, xs_path):
        write_json(Path(run_dir) / 'run_info.json', {'tool': 'tfm_b run', 'returncode': 1,
                                                     'host': host, 'run_dir': str(run_dir)})
        raise RuntimeError('OpenMC exited with 1')
    monkeypatch.setattr(TM.B, 'run', b_run)
    rc, rec, refused = site.go()
    capsys.readouterr()
    assert rc == 2 and refused == [] and rec['error'] == 'RuntimeError: OpenMC exited with 1'
    hi = rec['host_identity']
    assert hi['run_info_host_is_label'] is False and hi['run_info_host_names_found'] == 0
    info = json.loads((site.run / 'run_info.json').read_text())
    assert info['host'] == {FAKE_NODE: '<host>'}.get(host, host)
    _no_site_string((site.run / 'run_info.json').read_text(), site)


_REAL_CROSS_SECTION_LIBRARY = TM.P.cross_section_library   # before any fixture stubs it


@pytest.mark.parametrize('case', ['ok', 'job dir above', 'record missing in the job',
                                  'record missing in the home', 'probe missing',
                                  'job dir elsewhere', 'cross sections missing'])
def test_p3b_necluster_main_prints_scrubbed(site, sigterm_prev, monkeypatch, capsys, case):
    """main's console output of a necluster run (M14, M15, M18): the
    written path relative to the job directory ('wrote
    run_seed2001/mgxs_run.json'; with --job-dir its grandparent,
    'job-1/run_seed2001/...'), and the failure line of an Exception
    scrubbed: a missing build record below the job directory (relative) or
    elsewhere in the home (<home>), a missing env-probe record (before any
    record is written), a job directory that is not above the run
    directory, and a missing --cross-sections file (the real
    tfm_provenance.cross_section_library), whose directory main labels
    cluster.xs_dir, not <home>/data/... (REV-15d4fe3-01, the verifier's W15
    = L7), as run's refusal record does; exit 2 on each failure."""
    want_out, want_err, kw, extra = '', None, {}, ()
    if case == 'ok':
        want_out = 'wrote run_seed2001/mgxs_run.json\n'
    elif case == 'job dir above':
        extra = ('--job-dir', str(site.job.parent))
        want_out = 'wrote job-1/run_seed2001/mgxs_run.json\n'
    elif case == 'record missing in the job':
        kw = {'build_record': site.job / 'nope' / 'build_record.json'}
        want_err = ('mgxs_surrogate failed: FileNotFoundError: [Errno 2] No such file or '
                    "directory: 'nope/build_record.json'\n")
    elif case == 'record missing in the home':
        kw = {'build_record': site.home / 'elsewhere' / 'br.json'}
        want_err = ('mgxs_surrogate failed: FileNotFoundError: [Errno 2] No such file or '
                    "directory: '<home>/elsewhere/br.json'\n")
    elif case == 'probe missing':
        kw = {'probe': site.job / 'workers' / 'missing.json'}
        want_err = ('mgxs_surrogate failed: FileNotFoundError: [Errno 2] No such file or '
                    "directory: 'workers/missing.json'\n")
    elif case == 'cross sections missing':
        site.xs.unlink()
        monkeypatch.setattr(TM.P, 'cross_section_library', _REAL_CROSS_SECTION_LIBRARY)
        want_err = ('mgxs_surrogate failed: ValueError: cross-section library not found: '
                    'cluster.xs_dir/cross_sections.xml\n')
    else:
        extra = ('--job-dir', str(site.home / 'elsewhere'))
    rc, rec, refused = site.go(*extra, **kw)
    cap = capsys.readouterr()
    assert cap.out == want_out
    _no_site_string(cap.out + cap.err, site, case)
    if want_out:
        assert rc == 0 and cap.err == '' and rec['error'] is None
        return
    assert rc == 2 and rec is None and cap.err.startswith('mgxs_surrogate failed: ')
    if want_err is not None:
        assert cap.err == want_err
    assert len(refused) == (1 if case.startswith('record missing')
                            or case == 'cross sections missing' else 0)
    for p in refused:
        _no_site_string(p.read_text(), site, case)
    if case == 'cross sections missing':
        assert json.loads(refused[0].read_text())['refused'] == (
            'ValueError: cross-section library not found: cluster.xs_dir/cross_sections.xml')
        assert site.state['b_run'] == 0


def _argparse_err(argv, capsys) -> str:
    with pytest.raises(SystemExit) as e:
        TM.main(argv)
    assert e.value.code == 2, argv
    cap = capsys.readouterr()
    assert cap.out == ''
    return cap.err


@pytest.mark.parametrize('spelling', [('--build', 'necluster'), ('--build=necluster',)],
                         ids=['--build necluster', '--build=necluster'])
@pytest.mark.parametrize('parser', ['run', 'top level'])
def test_p3b_necluster_argparse_errors_are_scrubbed(site, capsys, spelling, parser):
    """argparse errors of `run --build necluster` (both spellings; M19):
    the error of the run subparser (an invalid --phase holding the host's
    first label) and of the top-level parser (unrecognized arguments
    holding a path below the home and the user) are printed with the home,
    user and host names scrubbed (<home>, <user>, <host>; no run context
    yet); exit 2, nothing written. The same errors of a p7b2 run (no
    --build, --build p7b2 or --build=p7b2) are printed as argparse prints
    them."""
    base = ['run', '--run-dir', str(site.run), '--openmc-binary', str(site.exe),
            '--build-record', str(site.br)]
    if parser == 'run':
        bad, raw, want = ['--phase', FAKE_SHORT], f"invalid choice: '{FAKE_SHORT}'", \
            "argument --phase: invalid choice: '<host>'"
    else:
        bad, raw, want = ['--bogus', f'{site.home}/x', FAKE_USER], \
            f'unrecognized arguments: --bogus {site.home}/x {FAKE_USER}', \
            'unrecognized arguments: --bogus <home>/x <user>'
    before = sorted(p.name for p in site.run.iterdir())
    err = _argparse_err(base + list(spelling) + bad, capsys)
    assert want in err and err.startswith('usage: mgxs_surrogate')
    _no_site_string(err, site)
    for p7 in ((), ('--build', 'p7b2'), ('--build=p7b2',)):
        assert raw in _argparse_err(base + list(p7) + bad, capsys), p7
    assert sorted(p.name for p in site.run.iterdir()) == before


# ------------------------------------------------------------------ the interrupted run as a process
#
# The stand-in necluster run in its own process: _STAND_IN transcribes the
# site fixture's stubs (the fake host, user and home; the necluster pins; the
# process table and the loads) and runs main with the real tools/tfm_b.py run,
# whose OpenMC is a shell script that prints the site's raw lines, leaves its
# pid and sleeps until killed. GNU timeout's limit is reached by sending
# timeout the SIGALRM that its own timer sends at the limit (coreutils
# timeout.c: the handler marks the run timed out, sends the SIGTERM to the run
# and then to its process group, and timeout exits 124), so that no test waits
# for a wall-clock limit.

_STAND_IN = r'''"""A stand-in necluster run (tests/test_mgxs_surrogate_tool.py): argv[1] is
its JSON configuration."""
import copy
import getpass
import importlib.util
import json
import os
import platform
import pwd
import signal
import sys
import types
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
signal.signal(signal.SIGINT, signal.default_int_handler)   # as at a terminal
platform.node = lambda: cfg['node']
getpass.getuser = lambda: cfg['user']
pwd.getpwuid = lambda uid: types.SimpleNamespace(pw_name=cfg['user'])
os.getloadavg = lambda: tuple(cfg['load'])
spec = importlib.util.spec_from_file_location('_mgxs_surrogate_stand_in', cfg['tool'])
TM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TM)
TM.NECLUSTER_PINS.update(cfg['pins'])
TM.B.binary_provenance = lambda x: copy.deepcopy(cfg['binary'])
TM.P.cross_section_library = lambda path, run_dir=None: dict(cfg['xs'])
TM.B.openmc_clone_context = lambda clone=None: dict(cfg['clone'])


def ps():
    Path(cfg['polled']).write_text('polled\n')
    return [tuple(r) for r in cfg['rows']]


TM._ps_uid_comm = ps
sys.exit(TM.main(cfg['argv']))
'''

needs_timeout = pytest.mark.skipif(
    not sys.platform.startswith('linux') or shutil.which('timeout') is None,
    reason='GNU timeout (coreutils) on Linux')


def _alive(pid: int) -> bool:
    """pid runs (a zombie does not)."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return False
    return stat.rsplit(')', 1)[1].split()[0] != 'Z'


def _stand_in(site, tmp_path, *, rows=None, wait_s='0', under_timeout=False):
    """Start the stand-in run (under `timeout -k 60 600` when under_timeout);
    the process and its markers (openmc: the fake OpenMC's pid; polled: the
    first preflight poll)."""
    d = tmp_path / 'stand_in'
    d.mkdir()
    marks = types.SimpleNamespace(openmc=d / 'openmc.pid', polled=d / 'polled')
    q = shlex.quote(str(marks.openmc))
    site.exe.write_text('#!/bin/sh\n' + ''.join(f"printf '%s\\n' {shlex.quote(x)}\n"
                                                for x in site.raw_lines)
                        + f'echo $$ > {q}.tmp\nmv {q}.tmp {q}\nexec sleep 300\n')
    cfg = {'tool': str(TOOL), 'node': FAKE_NODE, 'user': FAKE_USER,
           'pins': dict(TM.NECLUSTER_PINS), 'binary': site.binary,
           'xs': {'path': str(site.xs), 'resolved': str(site.xs), 'sha256': site.state['xs_sha']},
           'clone': {'path': str(site.home / 'git' / 'openmc'), 'available': False},
           'load': list(site.state['load']),
           'rows': [list(r) for r in (site.state['rows'] if rows is None else rows)],
           'polled': str(marks.polled),
           'argv': ['run', '--run-dir', str(site.run), '--openmc-binary', str(site.exe),
                    '--cross-sections', str(site.xs), '--build-record', str(site.br),
                    '--preflight-wait-s', wait_s, '--phase', 'P3b', '--build', 'necluster',
                    '--host-label', LABEL, '--host-probe', str(site.probe),
                    '--site-config-sha256', SITE_SHA]}
    (d / 'driver.py').write_text(_STAND_IN)
    (d / 'cfg.json').write_text(json.dumps(cfg))
    cmd = [sys.executable, *(['-S'] if sys.flags.no_site else []), str(d / 'driver.py'),
           str(d / 'cfg.json')]
    if under_timeout:
        cmd = [shutil.which('timeout'), '-k', '60', '600', *cmd]
    proc = subprocess.Popen(cmd, env=_clean_env(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    return proc, marks


def _wait_for(path: Path, proc, limit: float = 120.0) -> None:
    t0 = time.monotonic()
    while not path.exists():
        if proc.poll() is not None:
            out, err = proc.communicate()
            pytest.fail(f'the stand-in run ended (rc {proc.returncode}) before '
                        f'{path.name}:\n{out[-2000:]}\n{err[-4000:]}')
        if time.monotonic() - t0 > limit:
            proc.kill()
            proc.communicate()
            pytest.fail(f'no {path.name} after {limit} s')
        time.sleep(0.02)


def _finish(proc, pid=None, limit: float = 120.0):
    """The exit code, stdout and stderr; the fake OpenMC (pid) is waited
    for (20 s), then killed if it still runs (recorded as left running)."""
    try:
        out, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        pytest.fail(f'the stand-in run did not end within {limit} s:\n{err[-4000:]}')
    left = False
    if pid is not None:
        t0 = time.monotonic()
        while _alive(pid) and time.monotonic() - t0 < 20.0:
            time.sleep(0.05)
        if _alive(pid):
            left = True
            os.kill(pid, signal.SIGKILL)
    return proc.returncode, out, err, left


def _stand_in_files_hold_no_site_string(site, out: str, err: str) -> None:
    for p in site.run.iterdir():
        _no_site_string(p.read_bytes().decode(errors='replace'), site, p.name)
    _no_site_string(out + err, site, 'console')
    assert 'Traceback' not in err


@needs_timeout
@pytest.mark.parametrize('how', ['timeout', 'SIGTERM', 'SIGINT'])
def test_p3b_stand_in_run_interrupted_during_openmc(site, tmp_path, how):
    """REV-e4c75fe-01 gaps 1-2 on the stand-in process run, while the fake
    OpenMC runs: GNU timeout at its limit (exit 124; the run gets SIGTERM,
    then its process group does), and a SIGTERM or a SIGINT (Ctrl-C) to the
    run's process only (exit 2). The run kills OpenMC (with the SIGTERM or
    SIGINT to the run only, nothing else signals it), scrubs
    run_stdout.log (this module's expected text; raw bytes in
    raw_run_seed2001/) and writes mgxs_run.json: the error (Terminated, or
    KeyboardInterrupt), after a SIGTERM the 'sigterm' block with raised
    True and one time (timeout: one or two, the run's and the group's
    signals may arrive as one), no run_info.json (tools/tfm_b.py did not
    reach it; run_info_host_is_label False), the pins and the preflight
    passed. stderr is the scrubbed failure line and no traceback; no file
    of the run directory, and neither stdout nor stderr, holds a fake site
    string."""
    proc, marks = _stand_in(site, tmp_path, under_timeout=how == 'timeout')
    pid = None
    try:
        _wait_for(marks.openmc, proc)
        pid = int(marks.openmc.read_text())
        assert _alive(pid)
        os.kill(proc.pid, {'timeout': signal.SIGALRM, 'SIGTERM': signal.SIGTERM,
                           'SIGINT': signal.SIGINT}[how])
    finally:
        rc, out, err, left = _finish(proc, pid)
    text = 'KeyboardInterrupt: ' if how == 'SIGINT' else TERMINATED
    assert rc == (124 if how == 'timeout' else 2), err
    assert not left and out == '' and err == f'mgxs_surrogate failed: {text}\n'
    _stand_in_files_hold_no_site_string(site, out, err)
    rec = json.loads((site.run / 'mgxs_run.json').read_text())
    assert rec['error'] == text and rec['host'] == LABEL and rec['phase'] == 'P3b'
    if how == 'SIGINT':
        assert 'sigterm' not in rec
    else:
        _sigterm_block(rec, True, n=(1, 2) if how == 'timeout' else (1,))
    assert rec['pins']['pass'] is True and rec['preflight']['pass'] is True
    assert rec['run_info_sha256'] is None and not (site.run / 'run_info.json').exists()
    hi = rec['host_identity']
    assert hi['host_match'] is True and hi['run_info_host_is_label'] is False
    assert hi['run_info_host_names_found'] == 0 and hi['record_host_names_scrubbed'] == 0
    raw = site.job / 'raw_run_seed2001'
    assert sorted(rec['site_scrub']['files']) == ['run_stdout.log']
    assert (site.run / 'run_stdout.log').read_text() == '\n'.join(site.want_lines) + '\n'
    assert (raw / 'run_stdout.log').read_text() == '\n'.join(site.raw_lines) + '\n'
    assert rec['site_scrub']['files']['run_stdout.log']['raw_sha256'] == sha256(
        raw / 'run_stdout.log')
    assert sorted(p.name for p in site.run.iterdir()) == sorted(
        [*RUN_INPUTS, 'mgxs_spec.json', 'mgxs_run.json', 'run_stdout.log'])


@needs_timeout
def test_p3b_stand_in_run_timeout_during_the_preflight(site, tmp_path):
    """GNU timeout at its limit during the cluster preflight (the user's
    own make process: not clear, polling every 15 s within a 600 s wait):
    exit 124, OpenMC never started; one refused-*.json, scrubbed, whose
    refused is 'interrupted in the cluster preflight: ' and the Terminated
    error, with the passed pins, no preflight and the 'sigterm' block
    (raised True); no mgxs_run.json, no run_stdout.log, no raw copy;
    stderr the scrubbed failure line; no fake site string anywhere."""
    rows = [*site.state['rows'], (os.getuid(), 'make')]
    proc, marks = _stand_in(site, tmp_path, rows=rows, wait_s='600', under_timeout=True)
    try:
        _wait_for(marks.polled, proc)
        os.kill(proc.pid, signal.SIGALRM)
    finally:
        rc, out, err, left = _finish(proc)
    assert rc == 124, err
    assert out == '' and err == f'mgxs_surrogate failed: {TERMINATED}\n'
    _stand_in_files_hold_no_site_string(site, out, err)
    refused = sorted(site.run.glob('refused-*.json'))
    assert len(refused) == 1 and not (site.run / 'mgxs_run.json').exists()
    r = json.loads(refused[0].read_text())
    assert r['refused'] == f'interrupted in the cluster preflight: {TERMINATED}'
    assert r['host'] == LABEL and r['run_dir'] == 'run_seed2001' and 'preflight' not in r
    assert r['pins']['pass'] is True
    assert r['pins']['build_record_path'] == 'build_record_necluster/build_record.json'
    _sigterm_block(r, True, n=(1, 2))
    assert not (site.job / 'raw_run_seed2001').exists()
    assert sorted(p.name for p in site.run.iterdir()) == sorted(
        [*RUN_INPUTS, 'mgxs_spec.json', refused[0].name])


def test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster(tmp_path, monkeypatch,
                                                                   capsys):
    """The p7b2 run (no --build) is P3a's (N2, N44, N53): its preflight once,
    the cluster preflight never (N11), tools/tfm_b.py's platform untouched;
    mgxs_run.json names build p7b2, its label and the P7b2 pins, the host is
    platform.node() (a stand-in name here) and the run directory absolute;
    no host_identity, no site_scrub, no raw copy. --build p7b2 is the
    same. P3b round 1 (d4b64c4, M2, M15): stdout is the absolute 'wrote'
    path, unscrubbed; the SIGTERM handler is the same during and after the
    run (none installed) and the record holds no 'sigterm' block."""
    monkeypatch.setattr(platform, 'node', lambda: 'tnas-stand-in')
    before = signal.getsignal(signal.SIGTERM)
    for sub, extra in (('absent', ()), ('named', ('--build', 'p7b2'))):
        probe = {}
        rc, calls, rec, refused, d = _run_harness(tmp_path / sub, monkeypatch, probe=probe,
                                                  extra=extra)
        assert rc == 0 and calls == {'preflight': 1, 'run': 1} and refused == []
        assert capsys.readouterr().out == f'wrote {d.resolve() / "mgxs_run.json"}\n'
        assert probe['sigterm'] is before and signal.getsignal(signal.SIGTERM) is before
        assert 'sigterm' not in rec
        assert probe['cluster_preflight'] == 0 and probe['platform'] is platform
        assert rec['build'] == 'p7b2' and rec['build_label'] == TM.BUILD_LABELS['p7b2']
        assert rec['pins']['build'] == 'p7b2' and rec['pins']['expected'] == dict(TM.PINS)
        assert rec['host'] == 'tnas-stand-in' and rec['run_dir'] == str(d.resolve())
        assert not {'host_identity', 'site_scrub'} & set(rec)
        assert not (d.parent / f'raw_{d.name}').exists()
    capsys.readouterr()


@pytest.mark.parametrize('build', [None, 'p7b2'])
@pytest.mark.parametrize('opt', [('--host-label', LABEL), ('--host-probe', 'probe.json'),
                                 ('--site-config-sha256', SITE_SHA), ('--job-dir', '.')],
                         ids=['host-label', 'host-probe', 'site-config-sha256', 'job-dir'])
def test_p3b_p7b2_run_refuses_the_cluster_options(tmp_path, monkeypatch, capsys, opt, build):
    """A p7b2 run refuses --host-label, --host-probe, --site-config-sha256
    and --job-dir (N44, N53): exit 2 before the preflight and the run,
    nothing written."""
    extra = opt + (('--build', build) if build else ())
    rc, calls, rec, refused, d = _run_harness(tmp_path, monkeypatch, extra=extra)
    assert rc == 2 and calls == {'preflight': 0, 'run': 0} and rec is None and refused == []
    assert 'are for --build necluster' in capsys.readouterr().err


def test_p3b_cli_names_both_builds(capsys):
    """Items 1 and 5: run and export take --build {p7b2,necluster}
    (default p7b2), check takes none (the export names its build); another
    name is a usage error (exit 2); the help texts name both routes and the
    cluster preflight."""
    flat = []
    for argv in (['--help'], ['run', '--help'], ['export', '--help']):
        with pytest.raises(SystemExit) as exc:
            TM.main(argv)
        assert exc.value.code == 0
        flat.append(' '.join(capsys.readouterr().out.split()))
    top, run_h, exp_h = flat
    assert '--build p7b2' in top and '--build necluster' in top
    for h in (run_h, exp_h):
        assert '--build {p7b2,necluster}' in h and 'default p7b2' in h
    assert '1-minute load <= 32' in run_h and 'cc1plus' in run_h and '--host-label' in run_h
    for argv in (['run', '--run-dir', 'r', '--openmc-binary', '/x', '--build-record', 'b',
                  '--build', 'tnas'],
                 ['export', '--run-dir', 'r', '--out-dir', 'o', '--build-record', 'b',
                  '--build', 'NECLUSTER'],
                 ['check', '--export-dir', 'e', '--out-dir', 'o', '--build', 'necluster']):
        with pytest.raises(SystemExit) as exc:
            TM.main(argv)
        assert exc.value.code == 2, argv
    capsys.readouterr()


# ------------------------------------------------------------------ E7c (reported)

def _e7p_rec(one, n=5, t_tot=300.0):
    """An E7' record as e7c_reading reads it (one replica t_rep = one, T' =
    n one)."""
    return {'T_one_replica_s': one, 'T_s': n * one, 'budget': list(E7P_B0),
            'r_in_per_s': 8000.0, 'r_act_per_s': 2000.0, 't_0_s': 10.0,
            'run': {'t_tot_s': t_tot}}


@pytest.mark.parametrize('one', [9000.0, math.nextafter(9000.0, math.inf),
                                 math.nextafter(9000.0, 0.0), 9001.0, 8999.0, 2822.5,
                                 10800.0, 3525.94])
def test_p3b_e7c_entry_and_stops(one):
    """E7c (N12, N13, N26-N28, N36): t_rep^c = the split-aware one-replica
    time of E7', T3'_c = n t_rep^c; the entry f t_rep^c + w <= H (H = 14400
    s, w = 900 s, f = 1.5) holds up to t_rep^c = (H - w) / f = 9000 s
    exactly and not one ulp above (judged here in exact rational arithmetic
    on the doubles: the edge cases are exact); 10800 s (the entry with f =
    1.25) and 9001 s (without w, f t_rep <= H) fail; the per-replica and
    total stops are f t_rep^c and f T3'_c; reported, with the constants,
    the original f = 1.25 and the tnas cap C beside."""
    F = fractions.Fraction
    r = TM.e7c_reading(_e7p_rec(one))
    assert r['entry_holds'] is (F(3, 2) * F(one) + 900 <= 14400)
    assert r['entry_holds'] is (one <= E7C_ENTRY)
    assert r['entry_bound_t_rep_s'] == E7C_ENTRY
    assert r['t_rep_s'] == one and r['T3_prime_c_s'] == 5 * one
    assert r['T3_prime_c_h'] == 5 * one / 3600.0
    assert r['stop_per_replica_s'] == 1.5 * one and r['stop_total_s'] == 1.5 * (5 * one)
    assert (r['H_s'], r['w_s'], r['f'], r['f_original']) == (E7C_H, E7C_W, E7C_F, 1.25)
    assert r['cap_s_tnas'] == E7P_CAP_S and r['reported'] is True
    assert (r['r_in_per_s'], r['r_act_per_s'], r['t_0_s']) == (8000.0, 2000.0, 10.0)
    assert r['budget'] == list(E7P_B0)


@pytest.mark.parametrize('t_tot,within', [(9000.0, True), (math.nextafter(9000.0, math.inf), False),
                                          (299.8, True)])
def test_p3b_e7c_checkpoint_reading(t_tot, within):
    """E7c's checkpoint reading of the run's own t_tot against (H - w) / f =
    9000 s (P3 judges it against the pilot of record's f t_rep^c too)."""
    c = TM.e7c_reading(_e7p_rec(3000.0, t_tot=t_tot))['checkpoint']
    assert c['t_tot_s'] == t_tot and c['entry_bound_s'] == E7C_ENTRY
    assert c['t_tot_within_entry_bound'] is within


def test_p3b_e7c_without_a_projection():
    """An E7' record without a projection (no inactive or no active batch
    time) gives no t_rep, T3'_c or entry reading, and says why."""
    e = dict(_e7p_rec(1.0), T_one_replica_s=None, T_s=None, reason='no projection: x')
    r = TM.e7c_reading(e)
    assert r['t_rep_s'] is None and r['T3_prime_c_s'] is None and r['entry_holds'] is None
    assert r['reason'] == 'no projection: x'


# ------------------------------------------------------------------ B4: export and check per build

def _nc_record(world, monkeypatch) -> Path:
    """A cluster build record for the synthetic world, its sha256 made the
    pinned one for the test."""
    p = world.tmp / 'build_record_necluster' / 'build_record.json'
    monkeypatch.setitem(TM.NECLUSTER_PINS, 'build_record_sha256', _cluster_build_record(p))
    return p


def _export_build(world, runs, build=None, br=None, name='export'):
    out = world.tmp / name
    argv = ['export', '--run-dir', *map(str, runs), '--out-dir', str(out), '--build-record',
            str(world.br if br is None else br)]
    if build is not None:
        argv += ['--build', build]
    return TM.main(argv), out


def _provenances(out: Path) -> list[dict]:
    ex = json.loads((out / 'export.json').read_text())
    return [surrogate._thaw(surrogate.read(out / a['dir']).provenance) for a in ex['artifacts']]


def test_p3b_necluster_export_and_check_on_the_synthetic_truth(world, monkeypatch):
    """B4 (synthetic; N3, N10, N33): two replicas whose run records name
    necluster with its pins export with --build necluster and the pinned
    cluster record: export.json and every artifact's provenance carry build,
    build_label (tfm_c's text) and the cluster record's sha256 (not the
    P7b2 record's), and the six artifacts pass surrogate.read; export.json
    also the record's entries. check exits 0 with every verdict true; E1
    names the export's build and judges each replica against the necluster
    pins; E7' reports E7c, whose t_rep^c, T3'_c, r_in^c, r_act^c, t_0^c and
    stops equal this module's exact E7' on the replicas' runtime, the entry
    holding (2822.5 s). The other results are those of a p7b2 export of the
    same truth (but E1, E7c, the run directories E2 names and the artifact
    sha256 E3 names)."""
    brc = _nc_record(world, monkeypatch)
    runs = [_make_run(world.tmp / 'nc', s, build='necluster') for s in SEEDS]
    rc, out = _export_build(world, runs, 'necluster', brc)
    assert rc == 0
    ex = json.loads((out / 'export.json').read_text())
    label = _tfm_c_consts()['NECLUSTER_BUILD_LABEL']
    assert ex['build'] == 'necluster' and ex['build_label'] == label
    assert ex['build_record']['sha256'] == sha256(brc) != TM.PINS['build_record_sha256']
    assert ex['build_record_entries'] == {k: TM.NECLUSTER_PINS[k] for k in TM.BUILD_KEYS}
    provs = _provenances(out)
    assert len(provs) == 6
    for p in provs:
        assert p['build'] == 'necluster' and p['build_label'] == label
        assert p['build_record_sha256'] == sha256(brc)
        assert p['executable_sha256'] == TM.NECLUSTER_PINS['executable_sha256']
        assert p['libopenmc_sha256'] == TM.NECLUSTER_PINS['libopenmc_sha256']
        assert p['host'] == LABEL
    # the same truth exported as p7b2 (before check blocks openmc)
    runs7 = [_make_run(world.tmp / 'p7', s) for s in SEEDS]
    rc, out7 = _export_build(world, runs7, name='export_p7b2')
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['verdicts'] == {k: True for k in VERDICT}
    e1 = rec['results']['E1']
    assert set(e1) == E1_P3B_KEYS and e1['export_build'] == 'necluster' and e1['pass'] is True
    for r in e1['replicas']:
        assert r['build'] == 'necluster' and r['expected'] == dict(TM.NECLUSTER_PINS)
        assert set(r['equal_to_build_pins'].values()) == {True}
    e7c = rec['results']['E7_prime']['E7c']
    assert e7c['constants'] == {'H_s': E7C_H, 'w_s': E7C_W, 'f': E7C_F}
    assert e7c['entry_bound_t_rep_s'] == E7C_ENTRY and e7c['entry_holds'] is True
    assert e7c['reported'] is True and e7c['cap_s_tnas'] == E7P_CAP_S
    rt = {'inactive batches': 50.0, 'active batches': 200.0, 'total': 260.0}
    r_in, r_act, t0, T, one = own_e7_prime(20000, 40, 20, rt, E7P_B0)
    assert one == fractions.Fraction(5645, 2)
    assert [x['seed'] for x in e7c['replicas']] == list(SEEDS)
    for x in e7c['replicas']:
        assert x['t_rep_s'] == pytest.approx(float(one), rel=1e-12)
        assert x['T3_prime_c_s'] == pytest.approx(float(T), rel=1e-12)
        assert x['r_in_per_s'] == pytest.approx(float(r_in), rel=1e-12)
        assert x['r_act_per_s'] == pytest.approx(float(r_act), rel=1e-12)
        assert x['t_0_s'] == pytest.approx(float(t0), rel=1e-12)
        assert x['stop_per_replica_s'] == pytest.approx(1.5 * float(one), rel=1e-12)
        assert x['entry_holds'] is True and x['checkpoint']['t_tot_s'] == 260.0
    # the p7b2 export of the same truth: everything but E1, E2's run
    # directories, E3's artifact sha256 (the provenance holds the build) and
    # E7c is equal
    rc, rec7 = _check(out7, world.tmp / 'check_p7b2', monkeypatch=monkeypatch)
    assert rc == 0
    a, b = rec['results'], rec7['results']
    assert set(a) == set(b)
    assert {k for k in a if a[k] != b[k]} == {'E1', 'E2', 'E3', 'E7_prime'}
    assert {k: v for k, v in a['E7_prime'].items() if k != 'E7c'} == b['E7_prime']
    for x in (a, b):
        for r in x['E2']['replicas']:
            r.pop('run_dir')
        for r in x['E3']['artifacts']:
            r.pop('sha256')
    assert a['E2'] == b['E2'] and a['E3'] == b['E3']


def test_p3b_e7c_is_reported_not_judged(world, monkeypatch):
    """E7c is reported (G3): a replica whose active batches take 800 s gives
    t_rep^c = 10322.5 s > 9000 s, E7c's entry fails for it and overall, and
    check still exits 0 with every verdict true."""
    brc = _nc_record(world, monkeypatch)
    world.state['mutate'][SEEDS[1]] = [lambda rep, meta: meta['runtime'].update(
        {'active batches': 800.0, 'total': 860.0})]
    runs = [_make_run(world.tmp, s, build='necluster') for s in SEEDS]
    rc, out = _export_build(world, runs, 'necluster', brc)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['verdicts'] == {k: True for k in VERDICT}
    e7c = rec['results']['E7_prime']['E7c']
    assert [x['entry_holds'] for x in e7c['replicas']] == [True, False]
    rt = {'inactive batches': 50.0, 'active batches': 800.0, 'total': 860.0}
    one = own_e7_prime(20000, 40, 20, rt, E7P_B0)[4]
    assert one == fractions.Fraction(20645, 2)
    assert e7c['replicas'][1]['t_rep_s'] == pytest.approx(float(one), rel=1e-12)
    assert e7c['entry_holds'] is False


def test_p3b_p7b2_export_adds_no_build_key(world, monkeypatch):
    """A p7b2 export (N15, N16, N25; item 3: "a P7b2 export gains no key, so
    its bytes do not change"): neither export.json nor any artifact's
    provenance holds build, build_label or build_record_entries, with or
    without --build p7b2, from run records with or without a build key; the
    two forms list the same files with the same sha256 but export.json, and
    their artifacts are byte-equal to those of P3b-labelled p7b2 records;
    check reports no E7c and E1 names p7b2."""
    keys = {'build', 'build_label', 'build_record_entries'}
    outs = {}
    for name, build, label in (('absent', None, None), ('named', 'p7b2', None),
                               ('labelled', None, 'p7b2')):
        runs = [_make_run(world.tmp / name, s, build=label) for s in SEEDS]
        rc, outs[name] = _export_build(world, runs, build, name=f'export_{name}')
        assert rc == 0
        assert not keys & set(json.loads((outs[name] / 'export.json').read_text()))
        assert all(not keys & set(p) for p in _provenances(outs[name]))
    man = {n: json.loads((o / 'manifest.json').read_text())['files_sha256'] for n, o in outs.items()}
    assert {k: v for k, v in man['absent'].items() if k != 'export.json'} == {
        k: v for k, v in man['named'].items() if k != 'export.json'}
    assert {k: v for k, v in man['absent'].items() if k.startswith('surrogate_')} == {
        k: v for k, v in man['labelled'].items() if k.startswith('surrogate_')}
    rc, rec = _check(outs['absent'], world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and 'E7c' not in rec['results']['E7_prime']
    assert rec['results']['E1']['export_build'] == 'p7b2'


@pytest.mark.parametrize('case', [
    'p7b2 and necluster records', 'necluster records, one with the P7b2 library',
    'P3a records under --build necluster', 'p7b2 records under --build necluster',
    'necluster records under --build p7b2', 'necluster records, no --build',
    'necluster records with P7b2 pins', 'necluster export, P7b2 build record',
    'p7b2 export, cluster build record', 'unknown build in the records',
    'necluster then p7b2 with the necluster pins', 'p7b2 then necluster under --build p7b2'])
def test_p3b_export_refuses_mixed_or_misnamed_builds(world, monkeypatch, capsys, case):
    """Item 3 and B4 (N4, N14): one build per export, the one --build names
    (absent: p7b2): replicas of two builds, necluster replicas one of which
    has the P7b2 library, P3a records (no build: p7b2) or p7b2 records under
    --build necluster, necluster records under --build p7b2 or without
    --build, necluster-labelled records with the P7b2 pins, the P7b2 build
    record for a necluster export and the cluster record for a p7b2 one, and
    a record naming an unknown build, replicas labelled with two builds
    while their pins agree (N4a) or while the first names --build's (N4b):
    exit 2, no manifest."""
    brc = _nc_record(world, monkeypatch)
    builds, build, br, pins = ['necluster', 'necluster'], 'necluster', brc, [None, None]
    if case == 'p7b2 and necluster records':
        builds = ['p7b2', 'necluster']
    elif case == 'necluster records, one with the P7b2 library':
        pins[1] = dict(TM.NECLUSTER_PINS, libopenmc_sha256=TM.PINS['libopenmc_sha256'])
    elif case == 'P3a records under --build necluster':
        builds = [None, None]
    elif case == 'p7b2 records under --build necluster':
        builds = ['p7b2', 'p7b2']
    elif case == 'necluster records under --build p7b2':
        build, br = 'p7b2', world.br
    elif case == 'necluster records, no --build':
        build, br = None, world.br
    elif case == 'necluster records with P7b2 pins':
        pins = [dict(TM.PINS), dict(TM.PINS)]
    elif case == 'necluster export, P7b2 build record':
        br = world.br
    elif case == 'p7b2 export, cluster build record':
        builds, build = ['p7b2', 'p7b2'], 'p7b2'
    elif case == 'unknown build in the records':
        builds, build, br = ['mystery', 'mystery'], 'p7b2', world.br
    elif case == 'necluster then p7b2 with the necluster pins':
        builds, pins = ['necluster', 'p7b2'], [None, dict(TM.NECLUSTER_PINS)]
    elif case == 'p7b2 then necluster under --build p7b2':
        builds, build, br = ['p7b2', 'necluster'], 'p7b2', world.br
    runs = [_make_run(world.tmp / f'r{i}', s, build=b, pins_got=p)
            for i, (s, b, p) in enumerate(zip(SEEDS, builds, pins))]
    rc, out = _export_build(world, runs, build, br)
    assert rc == 2 and not (out / 'manifest.json').exists()
    capsys.readouterr()


def test_p3b_export_api_refusals(world, monkeypatch):
    """The API: export with build 'necluster' and no build record (N23), or
    an unknown build name, is a ValueError and writes nothing."""
    _nc_record(world, monkeypatch)
    runs = [_make_run(world.tmp, s, build='necluster') for s in SEEDS]
    with pytest.raises(ValueError, match='needs its build record'):
        TM.export(runs, world.tmp / 'x', None, build='necluster')
    with pytest.raises(ValueError, match='unknown build'):
        TM.export(runs, world.tmp / 'y', world.br, build='Necluster')
    assert not (world.tmp / 'x' / 'manifest.json').exists() and not (world.tmp / 'y').exists()


def _edit_export(out: Path, edit_ex=None, runs_edit=None) -> None:
    """Edit an export as a later step would and make it consistent again:
    edit_ex(export.json) first, then runs_edit {run_dir: edit(mgxs_run.json)}
    with the mgxs_run_sha256 of the replica at that run directory updated;
    the manifest over every file (_reseal)."""
    ex = json.loads((out / 'export.json').read_text())
    if edit_ex is not None:
        edit_ex(ex)
    for d, fn in (runs_edit or {}).items():
        p = d / 'mgxs_run.json'
        rec = json.loads(p.read_text())
        fn(rec)
        h = write_json(p, rec)
        for r in ex['replicas']:
            if Path(r['run_dir']).resolve() == d.resolve():
                r['mgxs_run_sha256'] = h
    write_json(out / 'export.json', ex)
    _reseal(out)


def _set_build(name, pins=None):
    def fn(rec):
        rec['build'] = name
        if pins is not None:
            rec['pins']['got'] = dict(pins)
    return fn


@pytest.mark.parametrize('case', [
    'necluster pins labelled p7b2', 'necluster pins, P3a record', 'neither build, necluster',
    'neither build, p7b2', 'export necluster, replicas p7b2', 'export p7b2, replicas necluster',
    'unknown build', 'record pins failed'])
def test_p3b_e1_judges_each_replica_against_its_named_build(world, monkeypatch, capsys, case):
    """E1 (item 4; B4; N3, N17, N32): each replica's pins against the pins of
    the build its run record names (p7b2 when absent), every replica of the
    export's build, its own pins check passed. Failing E1 alone (exit 1):
    a necluster run labelled p7b2, or recorded without a build (B4: "fails
    on a necluster run labelled p7b2"), which a p7b2 export accepts; pins
    of neither build (one library swapped) under either name; an export
    naming necluster over p7b2 replicas, and one naming p7b2 over necluster
    replicas (each replica consistent with its own build); an unknown build named by the export and its
    replicas (no pins to judge against); a run record whose pin check
    failed. The edits after export keep the export consistent
    (_edit_export)."""
    brc = _nc_record(world, monkeypatch)
    nc, p7 = dict(TM.NECLUSTER_PINS), dict(TM.PINS)
    mixed = {'necluster': dict(nc, libopenmc_sha256=p7['libopenmc_sha256']),
             'p7b2': dict(p7, executable_sha256=nc['executable_sha256'])}
    kind = 'necluster' if case in ('neither build, necluster',
                                   'export p7b2, replicas necluster') else 'p7b2'
    if case in ('necluster pins labelled p7b2', 'necluster pins, P3a record'):
        label = 'p7b2' if case == 'necluster pins labelled p7b2' else None
        runs = [_make_run(world.tmp, s, build=label, pins_got=nc) for s in SEEDS]
    else:
        runs = [_make_run(world.tmp, s, build=kind) for s in SEEDS]
    rc, out = _export_build(world, runs, kind, brc if kind == 'necluster' else world.br)
    assert rc == 0
    want = 'p7b2'
    if case == 'neither build, necluster':
        _edit_export(out, runs_edit={runs[1]: _set_build('necluster', mixed['necluster'])})
        want = 'necluster'
    elif case == 'neither build, p7b2':
        _edit_export(out, runs_edit={runs[0]: _set_build('p7b2', mixed['p7b2'])})
    elif case == 'export necluster, replicas p7b2':
        _edit_export(out, edit_ex=lambda ex: ex.update(build='necluster'))
        want = 'necluster'
    elif case == 'export p7b2, replicas necluster':
        _edit_export(out, edit_ex=lambda ex: ex.update(build='p7b2'))
    elif case == 'unknown build':
        _edit_export(out, edit_ex=lambda ex: ex.update(build='mystery'),
                     runs_edit={d: _set_build('mystery') for d in runs})
        want = 'mystery'
    elif case == 'record pins failed':
        _edit_export(out, runs_edit={runs[1]: lambda rec: rec['pins'].update(**{'pass': False})})
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 1 and {k for k, v in rec['verdicts'].items() if not v} == {'E1'}
    e1 = rec['results']['E1']
    assert e1['export_build'] == want and e1['pass'] is False
    reps = e1['replicas']
    if case.startswith('necluster pins'):
        for r in reps:
            assert r['build'] == 'p7b2' and r['expected'] == p7
            assert [k for k, v in r['equal_to_build_pins'].items() if not v] == [
                'build_record_sha256', 'executable_sha256', 'libopenmc_sha256']
    if case == 'unknown build':
        assert all(r['expected'] is None and set(r['equal_to_build_pins'].values()) == {False}
                   for r in reps)
    if case == 'export p7b2, replicas necluster':
        assert all(r['build'] == 'necluster' and r['expected'] == nc for r in reps)
        assert all(set(r['equal_to_build_pins'].values()) == {True} for r in reps)
    if case == 'record pins failed':
        assert [r['pins_pass'] for r in reps] == [True, False]
        assert all(set(r['equal_to_build_pins'].values()) == {True} for r in reps)
    capsys.readouterr()


# the two provenance strings of the label fix (TASK-20261015-01, REV-fea24a7-01,
# -02), typed here from the card's wording, not read from the tool
LABEL_FIX = {
    'std': ('openmc tally arithmetic (uncorrelated): std(scatter) = sqrt(std(R_an)^2 + '
            '(scatter std(phi_TL))^2) / phi_TL; std(D) = D std(tr) / tr, std(tr)^2 = '
            'std(sigma_t)^2 + (std(P1)^2 + (P1 std(phi_TL) / phi_TL)^2) / phi_TL^2; sums in '
            'quadrature; a non-finite result is 0 only in a bin without tracklength flux '
            '(phi_TL not > 0), else refused'),
    'variants': ("variants.npz: <layout>__<structure>__scatter_openmc_mgxs and __D_openmc_mgxs "
                 "(openmc.mgxs 'nu-scatter matrix', analog rate over the analog flux, and "
                 "'nu-diffusion-coefficient', D = 1 / (3 (total / flux (tracklength) - P1 / "
                 "flux (analog)))), __D_diffusion_coefficient (openmc.mgxs "
                 "'diffusion-coefficient') and __D_diffusion_coefficient_tl (the D4' rule with "
                 'its own non-nu P1), each with _std'),
}


def test_b2_p3b_p7b2_export_and_check_are_p3as(world, monkeypatch, tmp_path):
    """B2 without transport (P3 addendum 2: the P7b2 path unchanged): P3a's
    tool (the blob of f6d041d) and the running tool export the same
    synthetic replicas without --build: every listed file but export.json
    and the six surrogate artifacts has the same sha256, and every array of
    a surrogate.npz but its metadata is bitwise equal. Retargeted at the
    label fix (TASK-20261015-01, REV-fea24a7-01, -02; before it every file
    but export.json was bitwise equal): the artifacts differ only in the two
    provenance strings estimators.std and estimators.variants (P3a's and the
    exact new texts, in the metadata JSON, in the manifest's copy and in the
    export's estimators) and in what hashes them (the metadata array's
    dtype and sha256, the surrogate sha256 in the manifest, the labels and
    the export's artifact list); export.json is equal but for those, the
    tool record and the time; the check of each tool's export by that tool
    gives results equal but for E1's build fields (_assert_results_are_p3as)
    and the same verdicts. Skipped where f6d041d is not in git."""
    old = _p3a_tool(tmp_path, monkeypatch)
    monkeypatch.setitem(old.PINS, 'build_record_sha256', TM.PINS['build_record_sha256'])
    monkeypatch.setattr(old, 'replica_arrays', TM.replica_arrays)
    runs = [_make_run(world.tmp / 'runs', s) for s in SEEDS]
    outs, recs = {}, {}
    for name, tm in (('p3a', old), ('p3b', TM)):
        outs[name] = world.tmp / f'export_{name}'
        assert tm.main(['export', '--run-dir', *map(str, runs), '--out-dir', str(outs[name]),
                        '--build-record', str(world.br)]) == 0
    m0, m1 = (json.loads((outs[n] / 'manifest.json').read_text())['files_sha256']
              for n in ('p3a', 'p3b'))
    assert set(m0) == set(m1)
    arts = sorted({n.split('/')[0] for n in m1 if n.startswith('surrogate_')})
    assert len(arts) == 6
    assert sorted(n for n in m1 if m1[n] != m0[n]) == sorted(
        ['export.json'] + [f'{a}/{f}' for a in arts for f in ('manifest.json', 'surrogate.npz')])
    e0, e1 = (json.loads((outs[n] / 'export.json').read_text()) for n in ('p3a', 'p3b'))
    assert set(e0) == set(e1)
    assert sorted(k for k in e1 if e1[k] != e0[k]) == [
        'artifacts', 'estimators', 'tool_record', 'written']
    assert {k: v for k, v in e1['estimators'].items() if k not in LABEL_FIX} == {
        k: v for k, v in e0['estimators'].items() if k not in LABEL_FIX}
    assert {k: e1['estimators'][k] for k in LABEL_FIX} == LABEL_FIX
    assert all(e0['estimators'][k] != LABEL_FIX[k] for k in LABEL_FIX)
    assert [{k: v for k, v in a.items() if k != 'surrogate_sha256'} for a in e1['artifacts']] == [
        {k: v for k, v in a.items() if k != 'surrogate_sha256'} for a in e0['artifacts']]
    for a in arts:
        z0, z1 = (np.load(outs[n] / a / 'surrogate.npz', allow_pickle=False)
                  for n in ('p3a', 'p3b'))
        assert z0.files == z1.files and 'metadata' in z1.files
        for k in z1.files:
            if k != 'metadata':
                assert z0[k].dtype == z1[k].dtype and np.array_equal(z0[k], z1[k]), (a, k)
        md0, md1 = (json.loads(str(z['metadata'])) for z in (z0, z1))
        for md in (md0, md1):
            assert md['provenance']['mgxs']['estimators'].keys() == e1['estimators'].keys()
        assert md1['provenance']['mgxs']['estimators'] == e1['estimators']
        md0['provenance']['mgxs']['estimators'].update(LABEL_FIX)
        assert md0 == md1, a
        mf0, mf1 = (json.loads((outs[n] / a / 'manifest.json').read_text()) for n in ('p3a', 'p3b'))
        assert mf1['metadata']['provenance']['mgxs']['estimators'] == e1['estimators']
        assert mf1['surrogate_sha256'] != mf0['surrogate_sha256']
        assert mf1['arrays']['metadata']['sha256'] != mf0['arrays']['metadata']['sha256']
        for k in z1.files:
            if k != 'metadata':
                assert mf1['arrays'][k] == mf0['arrays'][k], (a, k)
    monkeypatch.setitem(sys.modules, 'openmc', None)
    for name, tm in (('p3a', old), ('p3b', TM)):
        chk = world.tmp / f'check_{name}'
        assert tm.main(['check', '--export-dir', str(outs[name]), '--out-dir', str(chk)]) == 0
        recs[name] = json.loads((chk / 'check.json').read_text())
    # E3 names each artifact by its sha256, which the label fix changed (the
    # metadata array); everything else is P3a's, and the hashes are the export's
    r0, r1 = copy.deepcopy(recs['p3a']['results']), copy.deepcopy(recs['p3b']['results'])
    for r, n in ((r0, 'p3a'), (r1, 'p3b')):
        shas = [a['surrogate_sha256'] for a in json.loads(
            (outs[n] / 'export.json').read_text())['artifacts']]
        assert [a['sha256'] for a in r['E3']['artifacts']] == shas
        for a in r['E3']['artifacts']:
            a['sha256'] = None
    _assert_results_are_p3as(r1, r0)
    assert recs['p3b']['verdicts'] == recs['p3a']['verdicts']


# ------------------------------------------------------------------ the implementer's cluster pilot (opt-in)
#
# 00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2 (attempt 2 of the
# implementer's pilot, worker 2; history beside the verifier's pilot of
# record): the run directory synced back (back/run_seed2001), its export
# and check on owl, the redacted cluster build record. Read only, every
# listed file intact before and after; skipped when absent or unreadable
# (path_probe). Its b8/ and b2 files are the implementer's evidence and are
# not read here.

_P3B_REL = Path('wp2_surrogate') / '2026-10-18' / 'p3b-implementer-a2'
_P3B_FILES = ('export/manifest.json', 'export/export.json', 'check/manifest.json',
              'check/check.json', 'back/run_seed2001/mgxs_run.json',
              'back/run_seed2001/run_info.json', 'back/run_seed2001/run_stdout.log',
              'back/run_seed2001/mgxs_spec.json', 'build_record_necluster/build_record.json')
# the tool of e4c75fe (the P3b commit), which ran the pilot
P3B_COMMIT = 'e4c75fe8a3ffcdb752438bf70365081ece33ec74'
P3B_TOOL_SHA256 = '0a5b9fb4344af8df0a2d07a72af0e76a2fa8405cac8786efee256d9c80a88839'


def _p3b_dir(base: Path | None) -> Path | None:
    """The implementer's cluster pilot under base, or None when there is no
    record root or a file read here is absent or unreadable."""
    if base is None:
        return None
    d = base / _P3B_REL
    return d if all(readable_file(d / f) for f in _P3B_FILES) else None


def test_p3b_pilot_record_reads_as_absent_when_unreadable(tmp_path, request):
    """The CI rule on the P3b pilot path (outside the repository): a record
    laid out like the pilot is found; one behind a directory the running
    user cannot traverse or list, or with a file it cannot read, is None
    without an error, and so are a missing file and no record root."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    base = tmp_path / 'runs'
    d = base / _P3B_REL
    for f in _P3B_FILES:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text('{}')
    assert _p3b_dir(None) is None and _p3b_dir(base) == d
    cases = [(d, 0o600), (d, 0o000), (d / 'back' / 'run_seed2001', 0o000)] + [
        (d / f, 0o000) for f in _P3B_FILES]
    for path, mode in _chmod_cases(cases, request):
        assert _p3b_dir(base) is None, (path.name, oct(mode))
    assert _p3b_dir(base) == d
    (d / _P3B_FILES[-1]).unlink()
    assert _p3b_dir(base) is None


@pytest.fixture(scope='module')
def p3b():
    d = _p3b_dir(_runs_root())
    if d is None:
        pytest.skip('the P3b cluster pilot (00runs/wp2_surrogate/2026-10-18/p3b-implementer-a2) '
                    'is absent or unreadable')
    for x in ('export', 'check'):
        _intact(d / x)
    r = {'dir': d, 'export': d / 'export', 'check': d / 'check', 'run': d / 'back' / 'run_seed2001',
         'br': d / 'build_record_necluster' / 'build_record.json'}
    r['ex'] = json.loads((r['export'] / 'export.json').read_text())
    r['chk'] = json.loads((r['check'] / 'check.json').read_text())
    r['rec'] = json.loads((r['run'] / 'mgxs_run.json').read_text())
    r['info'] = json.loads((r['run'] / 'run_info.json').read_text())
    yield r
    for x in ('export', 'check'):
        _intact(d / x)


def test_p3b_pilot_build_record_is_the_pinned_redacted_copy(p3b):
    """OQ-26 (owner: "Pin the redacted copy"): the pilot's cluster build
    record has the pinned sha256 (0474211e...), its top-level executable,
    libopenmc and printed commit are the necluster pins (tfm_c's), its
    redaction block names the source record 89368f84...; build_record_check
    accepts it as necluster's and refuses it as p7b2's."""
    br = p3b['br']
    assert sha256(br) == TM.NECLUSTER_BUILD_RECORD_SHA256
    assert sha256(br).startswith(CARD_NECLUSTER_PINS['build_record_sha256'])
    rec = json.loads(br.read_text())
    assert {k: rec[k] for k in TM.BUILD_KEYS} == _tfm_c_consts()['NECLUSTER_BUILD']
    assert rec['redaction']['source_sha256'].startswith(CLUSTER_RECORD_SOURCE_PREFIX)
    ok = TM.build_record_check('necluster', br)
    assert ok['sha256'] == sha256(br) and ok['entries'] == _tfm_c_consts()['NECLUSTER_BUILD']
    with pytest.raises(ValueError, match='not the pinned one'):
        TM.build_record_check('p7b2', br)


def _json_strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _json_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _json_strings(v)
    elif isinstance(obj, str):
        yield obj


def test_p3b_pilot_run_records_b7(p3b):
    """B7 on the pilot's run records (no transport): mgxs_run.json and
    run_info.json name the same host, the worker label (host_identity's,
    host_match True), neither owl nor tnas, as does every preflight poll;
    build necluster with tfm_c's label, the necluster pins (libopenmc
    1fa00279..., commit 407ddfefc...) passing, phase P3b, OMP_NUM_THREADS 12
    in both records, niceness 10, the cluster preflight (its rule, clear);
    the four inputs' sha256 equal in the spec, both records and the P2
    pilot's spec where readable; peak RSS <= 8e9 B; run_info_sha256 and the
    site_scrub sha256 are the synced files'; the raw copies are not in the
    run directory or beside it in back/; the tool is the P3b commit's."""
    rec, info = p3b['rec'], p3b['info']
    host = rec['host']
    assert host == info['host'] == rec['host_identity']['label'] and host not in ('owl', 'tnas')
    assert host and rec['host_identity']['host_match'] is True
    assert all(p['host'] == host for p in rec['preflight']['polls'])
    assert rec['build'] == 'necluster' == rec['pins']['build']
    assert rec['build_label'] == _tfm_c_consts()['NECLUSTER_BUILD_LABEL']
    assert rec['pins']['pass'] is True and rec['pins']['got'] == dict(TM.NECLUSTER_PINS)
    assert rec['pins']['got']['libopenmc_sha256'].startswith('1fa00279')
    assert rec['phase'] == 'P3b' and rec['error'] is None
    assert rec['OMP_NUM_THREADS'] == info['OMP_NUM_THREADS'] == '12' and rec['niceness'] == 10
    pf = rec['preflight']
    assert pf['build'] == 'necluster' and pf['rule'] == TM.CLUSTER_PREFLIGHT_RULE
    assert pf['pass'] is True and pf['load1'] <= CLUSTER_LOAD_MAX
    spec = json.loads((p3b['run'] / 'mgxs_spec.json').read_text())
    assert spec['inputs_sha256'] == rec['inputs_sha256'] == info['inputs_sha256']
    for n in ('settings.xml', 'tallies.xml'):
        assert spec['inputs_sha256'][n].startswith(A7_PREFIX[n])
    for n in ('geometry.xml', 'materials.xml'):
        assert spec['inputs_sha256'][n] == TM.KNOWN_DECKS['TRIGA-OpenMC_v0'][n]
    p2 = _pilot_spec(_runs_root())
    if p2 is not None:
        assert spec['inputs_sha256'] == p2['inputs_sha256']
    assert 0 < rec['peak_rss_children_bytes'] <= E8_LIMIT
    assert rec['run_info_sha256'] == sha256(p3b['run'] / 'run_info.json')
    for n in ('run_info.json', 'run_stdout.log'):
        assert rec['site_scrub']['files'][n]['sha256'] == sha256(p3b['run'] / n)
    raw = rec['site_scrub']['raw_dir']
    assert raw == 'raw_run_seed2001' and not (p3b['run'] / raw).exists()
    assert not (p3b['run'].parent / raw).exists()
    assert rec['tool_record']['sha256'] == P3B_TOOL_SHA256
    blob = _git_blob(f'{P3B_COMMIT}:tools/mgxs_surrogate.py')
    if blob is not None:
        assert _sha(blob) == P3B_TOOL_SHA256


def test_p3b_pilot_records_hold_no_site_path(p3b):
    """The owner's rule on the synced records: no home path in
    mgxs_run.json, run_info.json or run_stdout.log; no string of the two
    JSON records is an absolute path; the run directory is 'run_seed2001',
    the executable under cluster.prefix, the library index under
    cluster.xs_dir; every .h5 path OpenMC's log names lies under
    cluster.xs_dir (the state point and summary are named bare)."""
    for n in SITE_FILES:
        text = (p3b['run'] / n).read_text()
        assert not re.search(r'/(home|Users|root)/', text), n
    for n, rec in (('mgxs_run.json', p3b['rec']), ('run_info.json', p3b['info'])):
        bad = [x for x in _json_strings(rec) if x.startswith('/')]
        assert bad == [], (n, bad[:3])
    rec, info = p3b['rec'], p3b['info']
    assert rec['run_dir'] == info['run_dir'] == info['cwd'] == 'run_seed2001'
    assert rec['openmc_binary']['path'] == 'cluster.prefix/bin/openmc' == info['command'][0]
    assert rec['cross_sections']['path'] == 'cluster.xs_dir/cross_sections.xml'
    assert info['OPENMC_CROSS_SECTIONS'] == 'cluster.xs_dir/cross_sections.xml'
    log = (p3b['run'] / 'run_stdout.log').read_text()
    h5 = re.findall(r'\S*/\S*\.h5', log)
    assert len(h5) > 100 and all(x.startswith('cluster.xs_dir/') for x in h5)
    assert {x.rstrip('.') for x in re.findall(r'\S+\.h5\S*', log) if '/' not in x} == {
        'statepoint.40.h5', 'summary.h5'}


def test_p3b_pilot_export_and_check_b4(p3b):
    """B4 on the pilot: the necluster export (export.json build, label,
    the record's entries and the pinned cluster record's sha256) whose six
    artifacts pass surrogate.read with build_record_sha256 the pinned
    cluster record's (not the P7b2 record's), build and label in their
    provenance; its check (phase P3b) has every verdict true, E1 passing on
    the necluster pins, E7c reported."""
    ex, chk = p3b['ex'], p3b['chk']
    label = _tfm_c_consts()['NECLUSTER_BUILD_LABEL']
    assert ex['build'] == 'necluster' and ex['build_label'] == label
    assert ex['build_record']['sha256'] == TM.NECLUSTER_BUILD_RECORD_SHA256
    assert ex['build_record_entries'] == _tfm_c_consts()['NECLUSTER_BUILD']
    provs = _provenances(p3b['export'])
    assert len(provs) == 6
    for p in provs:
        assert p['build_record_sha256'] == TM.NECLUSTER_BUILD_RECORD_SHA256 != TM.PINS[
            'build_record_sha256']
        assert p['build'] == 'necluster' and p['build_label'] == label
        assert p['libopenmc_sha256'] == TM.NECLUSTER_PINS['libopenmc_sha256']
    assert chk['phase'] == 'P3b' and chk['verdicts'] == {k: True for k in VERDICT}
    e1 = chk['results']['E1']
    assert e1['export_build'] == 'necluster' and e1['pass'] is True
    assert [r['expected'] for r in e1['replicas']] == [dict(TM.NECLUSTER_PINS)]
    assert chk['results']['E7_prime']['E7c']['constants'] == dict(TM.E7C)


def test_p3b_pilot_check_again(p3b, tmp_path, monkeypatch, capsys):
    """check of the pilot's export by the running tool (openmc and h5py
    unimportable): exit 0, results and verdicts equal to the record's."""
    rc, rec = _check(p3b['export'], tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 0
    assert rec['results'] == p3b['chk']['results'] and rec['verdicts'] == p3b['chk']['verdicts']
    capsys.readouterr()


def test_p3b_pilot_e1_fails_when_relabelled_p7b2(p3b, tmp_path, monkeypatch, capsys):
    """B4 on real data: the pilot's export with its replica's run record
    relabelled p7b2 (a copy: the export, and the run directory's small files
    that check reads, the export made consistent again) fails E1 alone
    (exit 1), the replica judged against the P7b2 pins."""
    out = tmp_path / 'export'
    shutil.copytree(p3b['export'], out)
    run = tmp_path / 'run_seed2001'
    run.mkdir()
    for n in ('mgxs_spec.json', 'run_info.json', 'mgxs_run.json', 'geometry.xml',
              'materials.xml', 'settings.xml', 'tallies.xml'):
        shutil.copyfile(p3b['run'] / n, run / n)
    _edit_export(out, edit_ex=lambda ex: [r.update(run_dir=str(run)) for r in ex['replicas']],
                 runs_edit={run: _set_build('p7b2')})
    rc, rec = _check(out, tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 1 and {k for k, v in rec['verdicts'].items() if not v} == {'E1'}
    r = rec['results']['E1']['replicas'][0]
    assert r['build'] == 'p7b2' and r['expected'] == dict(TM.PINS)
    assert [k for k, v in r['equal_to_build_pins'].items() if not v] == [
        'build_record_sha256', 'executable_sha256', 'libopenmc_sha256']
    capsys.readouterr()


@needs_h5py
def test_p3b_pilot_e7c_from_the_state_point(p3b):
    """B10's inputs (reported) re-derived from the pilot's state point
    runtime (h5py): N_p = 2e4, I_p = 20, A_p = 20; r_in^c = N_p I_p / t_in,
    r_act^c = N_p A_p / t_act, t_0^c = t_tot - t_in - t_act, t_rep^c = t_0^c +
    5e4 (50 / r_in^c + 100 / r_act^c), T3'_c = 5 t_rep^c (exact rational
    arithmetic on the stored doubles) equal the check record's E7c (rel
    1e-12); the entry reading (t_rep^c <= 9000 s) holds, as recorded."""
    sp = RawSP(p3b['run'] / 'statepoint.40.h5')
    assert (sp.seed, sp.n_particles, sp.n_batches, sp.n_inactive) == (2001, 20000, 40, 20)
    r_in, r_act, t0, T, one = own_e7_prime(20000, 40, 20, sp.runtime, E7P_B0)
    x = p3b['chk']['results']['E7_prime']['E7c']['replicas'][0]
    assert x['r_in_per_s'] == pytest.approx(float(r_in), rel=1e-12)
    assert x['r_act_per_s'] == pytest.approx(float(r_act), rel=1e-12)
    assert x['t_0_s'] == pytest.approx(float(t0), rel=1e-12)
    assert x['t_rep_s'] == pytest.approx(float(one), rel=1e-12)
    assert x['T3_prime_c_s'] == pytest.approx(float(T), rel=1e-12)
    assert x['entry_holds'] is (one * fractions.Fraction(3, 2) + 900 <= 14400) is True
    assert x['checkpoint']['t_tot_s'] == sp.runtime['total']


# B8 (P3 addendum 2): z = (x_c - x_t) / sqrt(s_c^2 + s_t^2) over k_combined,
# the leakage and, on the Z slices 30-49 by absolute index, nu_sigma_f,
# sigma_a and D per CASMO-2 group and scatter[1, 0] of the 'z' CASMO-2
# artifact: m = 142, family alpha 1e-3, two-sided Sidak
B8_SLICES = range(30, 50)


def own_b8(ce: tuple, sets: tuple, k0: tuple) -> dict:
    """B8's statistic of the cluster side against the tnas side: ce the two
    ce_reference mappings (k_combined, leakage as [mean, sd]), sets the two
    'z' CASMO-2 artifacts (attributes nu_sigma_f, sigma_a, D, scatter and
    their _std, regions the kept slices), k0 their first kept slice; {test:
    z}."""
    z = {}
    for q in ('k_combined', 'leakage'):
        a, b = (np.asarray(c[q], dtype=float) for c in ce)
        z[q] = float((a[0] - b[0]) / math.sqrt(a[1] ** 2 + b[1] ** 2))

    def zz(get):
        (xc, sc), (xt, st) = (get(s, i) for s, i in zip(sets, idx))
        return (xc - xt) / math.sqrt(sc ** 2 + st ** 2)
    for i in B8_SLICES:
        idx = (i - k0[0], i - k0[1])
        for q in ('nu_sigma_f', 'sigma_a', 'D'):
            for g in range(2):
                z[f'{q}[{i}, {g}]'] = zz(lambda s, j: (float(getattr(s, q)[j, g]),
                                                       float(getattr(s, q + '_std')[j, g])))
        z[f'scatter[{i}, 1, 0]'] = zz(lambda s, j: (float(s.scatter[j, 1, 0]),
                                                    float(s.scatter_std[j, 1, 0])))
    return z


def _b8_export(d: Path) -> tuple:
    return (load_npz(d / 'ce_reference.npz'), surrogate.read(d / 'surrogate_z_casmo-2'),
            json.loads((d / 'export.json').read_text())['truncation']['z']['k0'])


def test_b8_statistic_on_constructed_values():
    """This module's B8 statistic on constructed values: m = 142 (k, L, and
    20 slices x (3 coefficients x 2 groups + scatter[1, 0])), each side's
    slice offset applied (the cluster side kept from slice 20, the tnas side
    from 18 here), z = (x_c - x_t) / sqrt(s_c^2 + s_t^2) exactly on chosen
    values; z_crit(142) = 4.4923 to four decimals."""
    def side(k0, shift):
        n = 60 - k0
        a = {q: np.zeros((n, 2)) for q in ('nu_sigma_f', 'sigma_a', 'D')}
        sd = {q + '_std': np.full((n, 2), 0.3) for q in a}
        sc, scs = np.zeros((n, 2, 2)), np.full((n, 2, 2), 0.4)
        for i in B8_SLICES:
            for q in a:
                a[q][i - k0] = [i + shift, -i]
            sc[i - k0, 1, 0] = 2 * i + shift
        return types.SimpleNamespace(**a, **sd, scatter=sc, scatter_std=scs)
    ce = ({'k_combined': [1.0, 0.003], 'leakage': [0.004, 1e-4]},
          {'k_combined': [0.9995, 0.004], 'leakage': [0.0037, 4e-4]})
    z = own_b8(ce, (side(20, 0.5), side(18, 0.0)), (20, 18))
    assert len(z) == 142 and len(B8_SLICES) == 20 and 2 + 20 * (3 * 2 + 1) == 142
    assert z['k_combined'] == pytest.approx(0.0005 / 0.005, rel=1e-12)
    assert z['leakage'] == pytest.approx(0.0003 / math.sqrt(1e-8 + 16e-8), rel=1e-12)
    for i in B8_SLICES:
        for q in ('nu_sigma_f', 'sigma_a', 'D'):
            assert z[f'{q}[{i}, 0]'] == pytest.approx(0.5 / math.sqrt(0.18), rel=1e-12)
            assert z[f'{q}[{i}, 1]'] == 0.0
        assert z[f'scatter[{i}, 1, 0]'] == pytest.approx(0.5 / math.sqrt(0.32), rel=1e-12)
    assert round(_own_zcrit(142), 4) == 4.4923


@needs_h5py
def test_b8_reading_of_the_implementers_pilot(pilot, p3a, p3b):
    """B8 (a reading of the implementer's pilot, history; the gate is the
    verifier's pilot of record): the cluster pilot against the tnas pilot
    of record (p3a-verifier-r1), both seed 2001 with byte-equal inputs: m =
    142, every z finite, max|z| <= z_crit(142) = 4.4923 and far from it,
    the k test as TASK-20261013-04 reads it within 2 combined sigma."""
    c, t = _b8_export(p3b['export']), _b8_export(p3a['export'])
    z = own_b8((c[0], t[0]), (c[1], t[1]), (c[2], t[2]))
    assert len(z) == 142 and all(math.isfinite(v) for v in z.values())
    zmax = max(abs(v) for v in z.values())
    zc = _own_zcrit(142)
    assert zmax <= zc and zmax < 0.75 * zc, (zmax, max(z, key=lambda k: abs(z[k])))
    assert abs(z['k_combined']) < 2.0
    tn = json.loads((p3a['export'] / 'export.json').read_text())['replicas'][0]
    assert p3b['rec']['inputs_sha256'] == json.loads(
        (Path(tn['run_dir']) / 'mgxs_spec.json').read_text())['inputs_sha256']


# ================================================================== kill map
#
# Mutants of the implementer's lists (M1-M32 at 21a9fdd; N1-N6, H1-H7, S1-S8
# at ce74f36), the verifier's r1 survivors (V1, V14, V19, V24), its r2 list
# (V31, V33-V41 at 6925e00; V33 survived r2, REV-5b78b99-02), the P3a
# implementer's P1-P11 and Q1-Q34 at 4478096 and this module's own (X1-X39
# at 21a9fdd, Y1-Y12 at ce74f36, Z1-Z3 at 6925e00, U1-U17 at 4478096), with
# the tests that kill them in the default suite (CI: no openmc, no h5py, no
# pilot record; owl adds the pilot tests and test_generate_on_the_triga_deck).
# The table of record is in the test author's report; KILL_MAP keeps the
# primary CI-level killer of each, so a later edit can find it. Every P3a
# mutant is killed in the default suite without openmc, h5py or the pilot
# record (the CI case); the pilot tests read the records, so the export
# mutants (P1-P6, Q1-Q14) reach real data only through the opt-in
# re-export, and the check mutants (P7-P11, Q15-Q33) also through
# test_p3a_a5_verdict_and_a6_e4a_both_forms (check of the P3a record). N3
# (_manifest excludes nothing) is equivalent in export and check, which write
# into fresh directories; the direct call on a directory with a stale
# manifest kills it. E9's scope rule is test code, so its mutants (T1 the r1
# trailer chain, T2 HEAD's first-parent chain only, T3 merges by the
# combined diff, T4 against the first parent, T5 not judged, T6 rename
# detection on, T7 a merge ends the line, T8 the deck unprotected, T9 merges
# against every parent) were run on this module's E9 tests and are killed
# by test_e9_scope_ignores_the_trailers (T1, T2, T6, T8),
# test_e9_scope_follows_merges_of_master_into_the_branch (T1-T5, T7-T9) and
# test_e9_scope_is_the_phase_branch (T1, T2). The verifier's r3 rule mutants
# (its patch texts at e8b2f00): W1 (any parent on the line), W8 (the first
# commit not listed), W13 (the last parent) and this module's W23 (no
# --reverse) are killed by every case of test_e9_scope_ignores_the_trailers,
# test_e9_scope_follows_merges_of_master_into_the_branch and
# test_e9_scope_survives_committer_date_skew, and by
# test_e9_scope_is_the_phase_branch and
# test_e9_scope_after_a_fast_forward_landing; W10 (merges against the merge
# base) by every case of test_e9_scope_follows_merges_of_master_into_the_branch;
# W18 (the range from first^) by test_e9_scope_is_the_phase_branch; W12 (no
# --topo-order, REV-e8b2f00-02) by the two cases of
# test_e9_scope_survives_committer_date_skew with a side line merged back (on
# a line without one the date order is right). This module's W21 and W22
# (--date-order, --author-date-order) are equivalent: both also show no
# parent before all its children. W20 (the net diff always) acts only in the
# P2 test, whose line holds no merge.
# P3b round 1 (d4b64c4, REV-e4c75fe-01; REV-dcacf33-01): the implementer's
# M1-M21 (its descriptions; the texts, variants a-e, are this test author's),
# the verifier's V35 and this module's L1-L15 (L14 not run: the 'sigterm'
# block written outside the record scrub changes no site string) are killed
# in the default suite with no git (an archive of d4b64c4), no pilot record
# and no openmc process; the stand-in process tests need GNU timeout on Linux.
# M16a (no BaseException branch in main) let a KeyboardInterrupt end pytest's
# session before site.go turned an escaping interrupt into a failure. L1
# (Terminated an Exception) changes no path of the running code; it is
# killed by the class pin of test_p3b_sigterm_guard_raises_once_and_records_every_signal,
# whose reason is that no `except Exception` under the run may swallow it.
# L7 (no cross-section path in main's scrub context; the verifier's W15 of
# 15d4fe3, REV-15d4fe3-01) changes no site string below the home but the
# label: main then prints the library's directory as <home>/data/... instead
# of cluster.xs_dir; killed by the 'cross sections missing' case of
# test_p3b_necluster_main_prints_scrubbed (round 2).
KILL_MAP = {
    'M1': 'test_msrnoise_order_puts_the_highest_energy_first, test_layout_arrays_orientation_and_order',
    'M2': 'test_layout_arrays_orientation_and_order',
    'M3': 'test_check_on_the_synthetic_export_passes_without_openmc',
    'M4': 'test_chi_fallback_takes_the_global_spectrum',
    'M5': 'test_pool_replicas_mean_and_standard_deviation',
    'M6': 'test_generate_spec_is_written_after_the_tallies',
    'M7': 'test_axial_net_current_from_a_crossing_model',
    'M8': 'test_axial_net_current_from_a_crossing_model',
    'M9': 'test_global_arrays_beta_by_fissioning_group',
    'M10': 'test_global_arrays_beta_by_fissioning_group, test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M11': 'test_velocity_from_inverse_and_its_delta_method',
    'M12': 'test_truncate_z_rule_at_its_limit, test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M13': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M14': 'test_xz_regions_x_fastest',
    'M15': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M16': 'test_pin_check_compares_every_pin, test_run_refuses_another_build_or_threads',
    'M17': 'test_preflight_rule',
    'M18': 'test_deck_rule_refuses_what_the_tool_sets, test_generate_refuses_before_writing',
    'M19': 'test_e4b_layouts_pairs_and_e4c_global',
    'M20': 'test_check_on_the_synthetic_export_passes_without_openmc',
    'M21': 'test_b1_identity_uses_the_column_sum',
    'M22': 'test_z_crit_is_two_sided_sidak',
    'M23': 'test_e7_cost_over_all_batches',
    'M24': 'test_velocity_from_inverse_and_its_delta_method',
    'M25': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M26': 'test_roundtrip_check_is_bitwise',
    'M27': 'test_e4d_spectra_per_row, test_check_gates_fail_with_exit_1[E4d]',
    'M28': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M29': 'test_layout_arrays_orientation_and_order',
    'M30': 'test_replica_arrays_on_fake_openmc',
    'M31': 'test_truncate_xz_rule, test_export_synthetic_artifacts_equal_this_modules_pooling',
    'M32': 'test_write_settings_sets_the_budget_and_keeps_the_deck',
    'N1': 'test_export_synthetic_artifacts_equal_this_modules_pooling, test_check_on_the_synthetic_export_passes_without_openmc',
    'N2': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files, test_check_refuses_a_tampered_export_with_exit_2',
    'N3': 'test_manifest_lists_every_file_but_the_top_level_manifest',
    'N4': 'test_check_on_the_synthetic_export_passes_without_openmc, test_manifest_lists_every_file_but_the_top_level_manifest',
    'N5': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files, test_check_refuses_a_tampered_export_with_exit_2',
    'N6': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files, test_check_refuses_a_tampered_export_with_exit_2',
    'H1': 'test_head_copy_of_an_edited_copy, test_head_copy_of_a_snapshot_falls_back_to_the_tool_path',
    'H2': 'test_head_copy_of_the_committed_file',
    'H3': 'test_head_copy_of_an_edited_copy (staged: the index; unstaged: the working file)',
    'H4': 'test_head_copy_of_the_committed_file',
    'H5': 'test_head_copy_of_a_snapshot_falls_back_to_the_tool_path',
    'H6': 'test_head_copy_takes_the_running_path_when_head_tracks_it',
    'H7': 'test_head_copy_of_the_committed_file',
    'S1': 'test_replica_se_is_the_sample_sd_over_sqrt_n, test_export_replica_standard_errors',
    'S2': 'test_replica_se_is_the_sample_sd_over_sqrt_n, test_export_replica_standard_errors',
    'S3': 'test_export_replica_standard_errors',
    'S4': 'test_replica_se_is_the_sample_sd_over_sqrt_n, test_export_one_replica_standard_errors_are_nan',
    'S5': 'test_export_replica_standard_errors',
    'S6': 'test_export_replica_standard_errors',
    'S7': 'test_export_ce_reference_is_the_replica_mean, test_export_one_replica_standard_errors_are_nan',
    'S8': 'test_export_replica_standard_errors, test_export_one_replica_standard_errors_are_nan',
    'V1': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files, test_check_refuses_a_tampered_export_with_exit_2',
    'V14': 'test_check_e3_counts_six_artifacts[five artifacts]',
    'V19': 'test_strip_refuses_an_unexpected_shape',
    'V24': 'test_preflight_rule (a CI job with a high load or an openmc process)',
    'Y1': 'test_head_copy_takes_the_running_path_when_head_tracks_it',
    'Y2': 'test_head_copy_of_a_snapshot_falls_back_to_the_tool_path',
    'Y3': 'test_export_synthetic_artifacts_equal_this_modules_pooling, test_tool_record_carries_head_copy_with_git_only',
    'Y4': 'test_tool_record_carries_head_copy_with_git_only',
    'Y5': 'test_export_replica_standard_errors, test_export_one_replica_standard_errors_are_nan',
    'Y6': 'test_export_replica_standard_errors',
    'Y7': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files, test_check_refuses_a_tampered_export_with_exit_2',
    'Y8': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'Y9': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files, test_check_refuses_a_tampered_export_with_exit_2',
    'Y10': 'test_export_replica_standard_errors, test_export_one_replica_standard_errors_are_nan',
    'Y11': 'test_head_copy_without_a_blob_a_head_or_a_repository',
    'Y12': 'test_head_copy_of_a_snapshot_falls_back_to_the_tool_path',
    'V31': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files[missing ...], test_check_refuses_a_tampered_export_with_exit_2[missing ...]',
    'V33': "test_verify_manifest_refuses_changed_unlisted_and_missing_files[unlisted file in a surrogate_* artifact], test_check_refuses_a_tampered_export_with_exit_2[unlisted file in an artifact], [unlisted files in every artifact]",
    'V34': 'test_check_on_the_synthetic_export_passes_without_openmc, test_manifest_lists_every_file_but_the_top_level_manifest',
    'V35': 'test_head_copy_of_a_snapshot_falls_back_to_the_tool_path[True]',
    'V36': 'test_check_on_the_synthetic_export_passes_without_openmc',
    'V37': 'test_head_copy_without_a_blob_a_head_or_a_repository',
    'V38': 'test_replica_se_is_the_sample_sd_over_sqrt_n, test_export_replica_standard_errors',
    'V39': 'test_export_replica_standard_errors',
    'V40': 'test_export_replica_standard_errors',
    'V41': 'test_export_replica_standard_errors',
    'Z1': 'test_check_refuses_a_tampered_export_with_exit_2[unlisted files in every artifact] (only surrogate_xz_* exempt)',
    'Z2': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files[unlisted file in an artifact] (files beside a nested manifest exempt)',
    'Z3': 'test_verify_manifest_refuses_changed_unlisted_and_missing_files[unlisted top-level file] (only .npz/.json flagged)',
    # P3a (4478096): the implementer's P1-P11 (card minimum; P3b: d4_scatter
    # dividing by the destination group's flux) and Q1-Q34 (with b-f variants),
    # this module's U1-U17
    'P1': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'P2': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'P3': 'test_d4_raw_arrays_orientation_and_order, test_replica_arrays_on_fake_openmc',
    'P3b': 'test_d4_scatter_is_the_analog_rate_over_the_tracklength_flux, test_d4_condensation_sums_before_dividing',
    'P4': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'P5': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'P6': 'test_d4_diffusion_subtracts_the_p1_term_over_the_tracklength_flux, test_apply_d4_prime_on_the_truth',
    'P7': 'test_e7_prime_is_split_aware, test_check_on_the_synthetic_export_passes_without_openmc',
    'P8': 'test_e7_prime_checkpoint_and_cap_edges, test_e7_prime_is_split_aware',
    'P9': 'test_e7_prime_is_split_aware, test_check_on_the_synthetic_export_passes_without_openmc',
    'P10': 'test_p3a_constants_are_the_addendums, test_check_on_the_synthetic_export_passes_without_openmc',
    'P11': 'test_check_on_the_synthetic_export_passes_without_openmc, test_check_gates_fail_with_exit_1',
    'Q1': 'test_d4_scatter_is_the_analog_rate_over_the_tracklength_flux, test_d4_condensation_sums_before_dividing',
    'Q2': 'test_d4_diffusion_subtracts_the_p1_term_over_the_tracklength_flux, test_apply_d4_prime_on_the_truth',
    'Q3': 'test_d4_diffusion_subtracts_the_p1_term_over_the_tracklength_flux, test_apply_d4_prime_on_the_truth',
    'Q4': 'test_d4_condensation_sums_before_dividing, test_apply_d4_prime_on_the_truth',
    'Q5': 'test_d4_condensation_sums_before_dividing, test_apply_d4_prime_on_the_truth',
    'Q6': 'test_d4_condensation_sums_before_dividing, test_apply_d4_prime_on_the_truth',
    'Q7': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'Q7b': 'test_d4_raw_arrays_orientation_and_order, test_replica_arrays_on_fake_openmc',
    'Q8': 'test_d4_raw_arrays_orientation_and_order, test_replica_arrays_on_fake_openmc',
    'Q9': 'test_d4_raw_arrays_orientation_and_order, test_replica_arrays_on_fake_openmc',
    'Q10': 'test_d4_raw_arrays_orientation_and_order, test_replica_arrays_on_fake_openmc',
    'Q11': 'test_d4_diffusion_subtracts_the_p1_term_over_the_tracklength_flux, test_d4_scatter_is_the_analog_rate_over_the_tracklength_flux',
    'Q12': 'test_d4_condensation_sums_before_dividing, test_apply_d4_prime_on_the_truth',
    'Q13': 'test_export_synthetic_artifacts_equal_this_modules_pooling, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q14': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'Q15': 'test_check_on_the_synthetic_export_passes_without_openmc',
    'Q16': 'test_check_gates_fail_with_exit_1, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q17': 'test_e7_prime_is_split_aware, test_e7_prime_checkpoint_and_cap_edges',
    'Q18': 'test_e7_prime_checkpoint_and_cap_edges, test_e7_prime_is_split_aware',
    'Q19': 'test_p3a_constants_are_the_addendums, test_check_reports_e7_and_e7_prime_without_judging',
    'Q19b': 'test_p3a_constants_are_the_addendums, test_check_reports_e7_and_e7_prime_without_judging',
    'Q20': 'test_parse_budget_refusals, test_phase_and_budget_refusals_exit_2',
    'Q20b': 'test_parse_budget_refusals',
    'Q20c': 'test_parse_budget_refusals',
    'Q21': 'test_e7_prime_checkpoint_and_cap_edges, test_check_reports_e7_and_e7_prime_without_judging',
    'Q21b': 'test_e7_prime_checkpoint_and_cap_edges',
    'Q22': 'test_e7_prime_is_split_aware, test_e7_prime_checkpoint_and_cap_edges',
    'Q23': 'test_reported_leakage_decomposition, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q24': 'test_reported_truncation_faces, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q24b': 'test_reported_truncation_faces, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q25': 'test_reported_leakage_decomposition, test_reported_leakage_band_edges',
    'Q26': 'test_reported_precision_r7_prime, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q27': 'test_reported_precision_r7_prime, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q27b': 'test_reported_precision_r7_prime, test_check_on_the_synthetic_export_passes_without_openmc',
    'Q28': 'test_reading_bands_at_their_edges, test_reported_precision_r7_prime',
    'Q28b': 'test_reported_precision_r7_prime, test_p3a_constants_are_the_addendums',
    'Q28c': 'test_reported_precision_r7_prime',
    'Q28d': 'test_reported_precision_r7_prime',
    'Q28e': 'test_reported_leakage_band_edges',
    'Q28f': 'test_reported_truncation_faces',
    'Q29': 'test_phase_labels_every_export_and_check_record',
    'Q29b': 'test_phase_labels_every_export_and_check_record',
    'Q29c': 'test_phase_and_budget_refusals_exit_2',
    'Q29d': 'test_run_records_the_phase',
    'Q29e': 'test_generate_records_the_phase',
    'Q30': 'test_a7_generate_and_run_are_p2s, test_meshes_are_d2',
    'Q30b': 'test_a7_write_settings_gives_the_pilots_settings, test_write_settings_sets_the_budget_and_keeps_the_deck',
    'Q30c': 'test_a7_generate_and_run_are_p2s',
    'Q30d': 'test_a7_generate_and_run_are_p2s',
    'Q31': 'test_check_refuses_an_export_made_before_p3a',
    'Q32': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'Q32b': 'test_export_synthetic_artifacts_equal_this_modules_pooling',
    'Q33': 'test_check_on_the_synthetic_export_passes_without_openmc, test_check_reports_e7_and_e7_prime_without_judging',
    'Q33b': 'test_check_on_the_synthetic_export_passes_without_openmc',
    'Q34': 'test_p3a_constants_are_the_addendums, test_export_synthetic_artifacts_equal_this_modules_pooling',
    'U1': 'test_d4_condensation_sums_before_dividing, test_apply_d4_prime_on_the_truth',
    'U2': 'test_d4_diffusion_subtracts_the_p1_term_over_the_tracklength_flux, test_apply_d4_prime_on_the_truth',
    'U3': 'test_apply_d4_prime_on_the_truth, test_replica_arrays_on_fake_openmc',
    'U4': 'test_reported_leakage_decomposition, test_check_on_the_synthetic_export_passes_without_openmc',
    'U5': 'test_reported_truncation_faces, test_check_on_the_synthetic_export_passes_without_openmc',
    'U6': 'test_reported_precision_r7_prime, test_check_on_the_synthetic_export_passes_without_openmc',
    'U7': 'test_e7_prime_checkpoint_and_cap_edges, test_e7_prime_is_split_aware',
    'U8': 'test_check_reports_e7_and_e7_prime_without_judging',
    'U9': 'test_check_on_the_synthetic_export_passes_without_openmc',
    'U10': 'test_parse_budget_accepts_four_integers',
    'U11': 'test_e7_prime_checkpoint_and_cap_edges',
    'U12': 'test_p3a_constants_are_the_addendums, test_manifest_lists_every_file_but_the_top_level_manifest',
    'U13': 'test_d4_raw_arrays_orientation_and_order, test_replica_arrays_on_fake_openmc',
    'U15': 'test_b1_replica_spread',
    'U16': 'test_reported_precision_r7_prime',
    'U17': 'test_check_gates_fail_with_exit_1, test_check_on_the_synthetic_export_passes_without_openmc',
    # P3a round 1 (a4505ef): the P3a verifier's survivor V10 (within_cap as
    # T' < C, REV-a4505ef-02) and this module's C1-C3 on the same line; V10
    # and C2 (the module's cap in place of cap_s) survive a4505ef's module
    'V10': 'test_e7_prime_within_cap_at_the_cap_exactly',
    'C1': 'test_e7_prime_within_cap_at_the_cap_exactly (one replica against C), test_check_reports_e7_and_e7_prime_without_judging',
    'C2': 'test_e7_prime_within_cap_at_the_cap_exactly (the module cap for cap_s)',
    'C3': "test_e7_prime_within_cap_at_the_cap_exactly (1.25 T' against C), test_e7_prime_is_split_aware[budget0]",
    # P3a round 2 (71be4f4): the P3a verifier's r2 survivors T2-T4
    # (REV-71be4f4-01; not E9's T1-T9 above), the merge's three probes of
    # the pilot record reverted to Path.is_dir()/is_file() (T4 now inside
    # _pilot_spec), and this module's K1-K8 on the same lines; all skip as
    # root, where mode 000 denies nothing
    'r2-T2': 'test_pilot_fixture_reads_an_unreadable_run_directory_as_absent',
    'r2-T3': 'test_need_build_record_reads_an_unreadable_build_record_as_absent',
    'r2-T4': 'test_pilot_spec_reads_an_unreadable_spec_as_absent',
    'K1': 'test_pilot_fixture_reads_an_unreadable_run_directory_as_absent (run directory only reverted)',
    'K2': 'test_pilot_fixture_reads_an_unreadable_run_directory_as_absent (state point only reverted)',
    'K3': 'test_pilot_fixture_reads_an_unreadable_run_directory_as_absent (the pair probe reverted)',
    'K4': 'test_pilot_spec_reads_an_unreadable_spec_as_absent (the spec read unguarded)',
    'K5': 'test_need_build_record_reads_an_unreadable_build_record_as_absent (os.path.isfile)',
    'K6': 'test_pilot_fixture_reads_an_unreadable_run_directory_as_absent (os.path.isdir/isfile)',
    'K7': 'test_pilot_spec_reads_an_unreadable_spec_as_absent (os.path.isfile)',
    'K8': 'test_need_build_record_reads_an_unreadable_build_record_as_absent (its directory probed)',
    # P3b (e4c75fe): the P3b implementer's N1-N53 (card minimum N1-N13; the
    # variants a-e are this module's readings of one description: N2 the CLI
    # default, run_build's and DEFAULT_BUILD; N4 the named-build, pin-set or
    # both refusals removed; N6 the 5- or 15-minute load; N9 build_record_check's
    # or pin_check's entries; N11 PREFLIGHT's bound or the p7b2 run through the
    # cluster rule; N12b the factor 1.25 in the formula; N18 each name dropped;
    # N20 no polling or the default wait; N22 either layout; N34 the parse or
    # the type; N44 the options or the key; N49 no raw copy or one inside the
    # run directory; N51 every name a path component, or the short one a
    # token; N52 the labels or the job directory without a boundary; N53 the
    # option or a p7b2 record made relative) and this module's G1-G22, prefixed
    # p3b- (the P2 list has its own N1-N6, the P3a list a P3b), each with its
    # primary killers in the default suite (CI: no openmc, h5py, record or git
    # history). Every one is killed there; those that git-backed tests also
    # kill (test_a7_generate_and_run_are_p2s, test_a7_p3b_p7b2_run_is_p3as,
    # test_b2_p3b_p7b2_export_and_check_are_p3as) are listed by their CI killers
    'p3b-N1': 'test_p3b_pin_check_accepts_its_own_build_and_refuses_the_others, test_p3b_pin_check_refuses_the_other_builds_pins_key_by_key',
    'p3b-N2a': 'test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster, test_p3b_p7b2_run_refuses_the_cluster_options',
    'p3b-N2b': 'test_p3b_unknown_build_names_are_refused, test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p3b-N2c': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_pin_check_accepts_its_own_build_and_refuses_the_others',
    'p3b-N3': 'test_p3b_necluster_export_and_check_on_the_synthetic_truth, test_p3b_e7c_is_reported_not_judged',
    'p3b-N4a': 'test_p3b_export_refuses_mixed_or_misnamed_builds',
    'p3b-N4b': 'test_p3b_export_refuses_mixed_or_misnamed_builds',
    'p3b-N4c': 'test_p3b_export_refuses_mixed_or_misnamed_builds',
    'p3b-N5': 'test_p3b_cluster_clear_at_its_load_bound, test_p3b_cluster_preflight_polls_until_clear',
    'p3b-N6a': 'test_p3b_cluster_clear_at_its_load_bound, test_p3b_cluster_preflight_polls_until_clear',
    'p3b-N6b': 'test_p3b_cluster_clear_at_its_load_bound, test_p3b_cluster_preflight_polls_until_clear',
    'p3b-N7': 'test_p3b_cluster_counts_each_named_process_of_the_user, test_p3b_cluster_preflight_polls_until_clear',
    'p3b-N8': 'test_p3b_cluster_counts_each_named_process_of_the_user, test_p3b_cluster_clear_at_its_load_bound',
    'p3b-N9a': 'test_p3b_build_record_check_per_build',
    'p3b-N9b': 'test_p3b_pin_check_accepts_its_own_build_and_refuses_the_others, test_p3b_pin_check_refuses_the_other_builds_pins_key_by_key',
    'p3b-N10': 'test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p3b-N11a': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_p7b2_preflight_is_unchanged',
    'p3b-N11b': 'test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster',
    'p3b-N12': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_e7c_entry_and_stops',
    'p3b-N12b': 'test_p3b_e7c_entry_and_stops, test_p3b_e7c_is_reported_not_judged',
    'p3b-N13': 'test_p3b_e7c_entry_and_stops',
    'p3b-N14': 'test_p3b_export_refuses_mixed_or_misnamed_builds',
    'p3b-N15': 'test_p3b_p7b2_export_adds_no_build_key',
    'p3b-N16': 'test_p3b_p7b2_export_adds_no_build_key',
    'p3b-N17': 'test_p3b_e1_judges_each_replica_against_its_named_build',
    'p3b-N18a': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_cluster_counts_each_named_process_of_the_user',
    'p3b-N18b': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_cluster_counts_each_named_process_of_the_user',
    'p3b-N18c': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_cluster_counts_each_named_process_of_the_user',
    'p3b-N18d': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_cluster_counts_each_named_process_of_the_user',
    'p3b-N18e': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_cluster_counts_each_named_process_of_the_user',
    'p3b-N19': 'test_p3b_cluster_counts_each_named_process_of_the_user, test_p3b_cluster_clear_at_its_load_bound',
    'p3b-N20a': 'test_p3b_cluster_preflight_polls_until_clear, test_p3b_cluster_preflight_records_every_poll',
    'p3b-N20b': 'test_p3b_cluster_preflight_polls_until_clear, test_p3b_cluster_preflight_records_every_poll',
    'p3b-N21': 'test_p3b_cluster_counts_each_named_process_of_the_user, test_p3b_cluster_counts_a_process_once_and_cmake_as_make',
    'p3b-N22a': 'test_p3b_pin_check_accepts_its_own_build_and_refuses_the_others, test_p3b_pin_check_refuses_the_other_builds_pins_key_by_key',
    'p3b-N22b': 'test_p3b_pin_check_accepts_its_own_build_and_refuses_the_others, test_p3b_build_record_is_read_in_its_builds_layout',
    'p3b-N23': 'test_p3b_build_record_check_per_build, test_p3b_export_api_refusals',
    'p3b-N24': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_with_a_job_dir_above',
    'p3b-N25': 'test_p3b_necluster_export_and_check_on_the_synthetic_truth, test_p3b_p7b2_export_adds_no_build_key',
    'p3b-N26': 'test_p3b_e7c_entry_and_stops, test_p3b_e7c_checkpoint_reading',
    'p3b-N27': 'test_p3b_e7c_entry_and_stops, test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p3b-N28': 'test_p3b_e7c_entry_and_stops, test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p3b-N29': 'test_p3b_builds_are_the_cards_and_tfm_cs',
    'p3b-N30': 'test_p3b_builds_are_the_cards_and_tfm_cs, test_p3b_necluster_run_records_no_site_string',
    'p3b-N31': 'test_p3b_cluster_clear_at_its_load_bound, test_p3b_cluster_preflight_polls_until_clear',
    'p3b-N32': 'test_p3b_e1_judges_each_replica_against_its_named_build',
    'p3b-N33': 'test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p3b-N34a': 'test_p3b_process_table_rows_are_uid_and_command',
    'p3b-N34b': 'test_p3b_process_table_rows_are_uid_and_command',
    'p3b-N35': 'test_p3b_pin_check_refuses_the_other_builds_pins_key_by_key, test_p3b_necluster_run_refusals_are_recorded_without_site_strings',
    'p3b-N36': 'test_p3b_e7c_entry_and_stops, test_p3b_e7c_checkpoint_reading',
    'p3b-N37': 'test_p3b_cluster_preflight_polls_until_clear',
    'p3b-N38': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_refusals_are_recorded_without_site_strings',
    'p3b-N39': 'test_p3b_necluster_run_records_no_site_string, test_p3b_platform_swap_is_restored_on_every_path',
    'p3b-N40': 'test_p3b_necluster_run_refusals_are_recorded_without_site_strings',
    'p3b-N41': 'test_p3b_host_label_must_not_hold_the_host, test_p3b_necluster_run_usage_refusals',
    'p3b-N42': 'test_p3b_necluster_run_records_no_site_string, test_p3b_platform_swap_is_restored_on_every_path',
    'p3b-N43': 'test_p3b_cluster_snapshot_reads_the_users_processes_and_the_label, test_p3b_necluster_run_records_no_site_string',
    'p3b-N44a': 'test_p3b_p7b2_run_refuses_the_cluster_options',
    'p3b-N44b': 'test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster',
    'p3b-N45': 'test_p3b_host_identity_rule, test_p3b_necluster_run_records_no_site_string',
    'p3b-N46': 'test_p3b_site_config_sha256_is_64_lower_case_hex, test_p3b_necluster_run_usage_refusals',
    'p3b-N47': 'test_p3b_site_labels_name_the_job_prefix_library_and_home, test_p3b_site_scrub_rule',
    'p3b-N48': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_with_a_job_dir_above',
    'p3b-N49a': 'test_p3b_site_scrub_file_keeps_the_raw_bytes, test_p3b_necluster_run_records_no_site_string',
    'p3b-N49b': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_with_a_job_dir_above',
    'p3b-N50': 'test_p3b_necluster_run_records_no_site_string',
    'p3b-N51a': 'test_p3b_site_scrub_rule, test_p3b_site_scrub_file_keeps_the_raw_bytes',
    'p3b-N51b': 'test_p3b_site_scrub_rule',
    'p3b-N52a': 'test_p3b_site_scrub_rule, test_p3b_necluster_run_records_no_site_string',
    'p3b-N52b': 'test_p3b_site_scrub_rule',
    'p3b-N53a': 'test_p3b_p7b2_run_refuses_the_cluster_options',
    'p3b-N53b': 'test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster',
    'p3b-G1a': 'test_p3b_necluster_run_refusals_are_recorded_without_site_strings, test_p3b_necluster_run_usage_refusals',
    'p3b-G1b': 'test_p3b_necluster_run_refusals_are_recorded_without_site_strings',
    'p3b-G2': 'test_p3b_no_pinned_cluster_record_fails_the_pins',
    'p3b-G3': 'test_p3b_e7c_is_reported_not_judged',
    'p3b-G4': 'test_p3b_e7c_checkpoint_reading',
    'p3b-G5': 'test_p3b_cluster_preflight_records_every_poll',
    'p3b-G6': 'test_p3b_host_identity_rule',
    'p3b-G7': 'test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster',
    'p3b-G8': 'test_p3b_site_scrub_file_keeps_the_raw_bytes, test_p3b_necluster_run_records_no_site_string',
    'p3b-G9': 'test_p3b_site_scrub_file_keeps_the_raw_bytes',
    'p3b-G10': 'test_p3b_necluster_run_usage_refusals',
    'p3b-G11': 'test_p3b_e7c_is_reported_not_judged',
    'p3b-G12': 'test_p3b_e1_judges_each_replica_against_its_named_build',
    'p3b-G13': 'test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p3b-G14a': 'test_p3b_host_names_and_host_scrub, test_p3b_site_scrub_rule',
    'p3b-G14b': 'test_p3b_host_label_must_not_hold_the_host, test_p3b_necluster_run_usage_refusals',
    'p3b-G15': 'test_p3b_host_names_and_host_scrub',
    'p3b-G16': 'test_p3b_necluster_run_refusals_are_recorded_without_site_strings',
    'p3b-G17': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_refusals_are_recorded_without_site_strings',
    'p3b-G18': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_with_a_job_dir_above',
    'p3b-G19': 'test_p3b_necluster_run_records_no_site_string, test_p3b_necluster_run_with_a_job_dir_above',
    'p3b-G20': 'test_p3b_e1_judges_each_replica_against_its_named_build',
    'p3b-G21': 'test_p3b_site_labels_name_the_job_prefix_library_and_home',
    'p3b-G22': 'test_p3b_cluster_clear_at_its_load_bound (a NaN load)',
    'p3b-M1': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_necluster_sigterm_handler_is_the_runs_only, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M2': 'test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster, test_a7_p3b_p7b2_interrupts_are_p3as',
    'p3b-M3a': 'test_p3b_necluster_sigterm_handler_is_the_runs_only, test_p3b_platform_swap_is_restored_on_every_path, test_e9_tool_assigns_nothing_into_the_shared_tools',
    'p3b-M3b': 'test_p3b_necluster_sigterm_handler_is_the_runs_only, test_p3b_platform_swap_is_restored_on_every_path, test_e9_tool_assigns_nothing_into_the_shared_tools',
    'p3b-M4': 'test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised, test_p3b_sigterm_guard_raises_once_and_records_every_signal',
    'p3b-M5': 'test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised, test_p3b_necluster_sigterm_handler_is_the_runs_only',
    'p3b-M6': 'test_p3b_sigterm_guard_raises_once_and_records_every_signal',
    'p3b-M7': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_platform_swap_is_restored_on_every_path, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M8': 'test_p3b_interrupted_necluster_run_in_process',
    'p3b-M9a': 'test_a7_p3b_p7b2_interrupts_are_p3as, test_e9_tool_assigns_nothing_into_the_shared_tools',
    'p3b-M9b': 'test_a7_p3b_p7b2_interrupts_are_p3as',
    'p3b-M9c': 'test_a7_p3b_p7b2_interrupts_are_p3as, test_e9_tool_assigns_nothing_into_the_shared_tools',
    'p3b-M10a': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_timeout_during_the_preflight',
    'p3b-M10b': 'test_a7_p3b_p7b2_interrupts_are_p3as',
    'p3b-M11a': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M11b': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised, test_p3b_stand_in_run_timeout_during_the_preflight',
    'p3b-M11c': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M11d': 'test_p3b_interrupted_necluster_run_in_process',
    'p3b-M11e': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_timeout_during_the_preflight',
    'p3b-M12a': 'test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised, test_p3b_sigterm_guard_raises_once_and_records_every_signal',
    'p3b-M12b': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_sigterm_guard_raises_once_and_records_every_signal, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M13a': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_timeout_during_the_preflight',
    'p3b-M13b': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_necluster_main_prints_scrubbed',
    'p3b-M14a': 'test_p3b_necluster_main_prints_scrubbed',
    'p3b-M14b': 'test_p3b_interrupted_necluster_run_in_process',
    'p3b-M15': 'test_p3b_necluster_main_prints_scrubbed, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised',
    'p3b-M16a': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M16b': 'test_a7_p3b_p7b2_interrupts_are_p3as',
    'p3b-M17': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M18': 'test_p3b_necluster_main_prints_scrubbed, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised',
    'p3b-M19a': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-M19b': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-M19c': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-M19d': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-M19e': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-M20a': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_sigterm_guard_raises_once_and_records_every_signal, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M20b': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-M21': 'test_p3b_interrupted_necluster_run_in_process',
    'p3b-V35': 'test_p3b_run_info_host_is_label_only_for_the_label, test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-L1': 'test_p3b_sigterm_guard_raises_once_and_records_every_signal',
    'p3b-L2': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_necluster_sigterm_handler_is_the_runs_only, test_p3b_stand_in_run_interrupted_during_openmc',
    'p3b-L3': 'test_p3b_necluster_sigterm_handler_is_the_runs_only, test_p3b_sigterm_guard_raises_once_and_records_every_signal, test_p3b_platform_swap_is_restored_on_every_path',
    'p3b-L4': 'test_p3b_necluster_main_prints_scrubbed, test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-L5': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-L6': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-L7': 'test_p3b_necluster_main_prints_scrubbed',
    'p3b-L8': 'test_p3b_sigterm_guard_raises_once_and_records_every_signal, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised',
    'p3b-L9': 'test_p3b_interrupted_necluster_run_in_process, test_p3b_stand_in_run_timeout_during_the_preflight',
    'p3b-L10': 'test_p3b_necluster_sigterm_handler_is_the_runs_only',
    'p3b-L11': 'test_p3b_necluster_sigterm_handler_is_the_runs_only, test_p3b_platform_swap_is_restored_on_every_path',
    'p3b-L12': 'test_p3b_necluster_main_prints_scrubbed, test_p3b_p7b2_run_records_its_build_and_nothing_of_the_cluster',
    'p3b-L13': 'test_p3b_necluster_argparse_errors_are_scrubbed',
    'p3b-L15': 'test_p3b_sigterm_guard_raises_once_and_records_every_signal, test_p3b_necluster_sigterm_after_openmc_is_recorded_not_raised',
}


def test_p3b_kill_map_names_this_modules_tests():
    """The P3b entries of KILL_MAP name test functions of this module."""
    entries = {k: v for k, v in KILL_MAP.items() if k.startswith('p3b-')}
    assert len(entries) == 97 + 53       # P3b round 1 (d4b64c4): M1-M21, V35, L1-L15; L7 round 2
    for k, v in entries.items():
        for name in v.split(', '):
            assert callable(globals().get(name.split(' ')[0])), (k, name)


# ================================================================== 7. P4c1: plane moments
#
# Card "P4c addendum (2026-10-21)": "Tally set" and "Derived quantities"
# (fixed before any plane tally existed) and "P4c1", G1-G7, transcribed
# here; OpenMC 407ddfefc's calc_rn (src/math_functions.cpp) and
# SphericalHarmonicsFilter::get_all_bins (src/tallies/filter_sph_harm.cpp)
# read with git show (read only) for the bin layout.

PL_MESH = (16, (1, 1, 80), (-91.0, -91.0, -80.0), (91.0, 91.0, 80.0))
PL_KEYS = ('moments', 'P1 scatter', 'radial leakage')
PL_PREFIX = 'mgxs_surrogate plane '
PL_SH = {'moments': (2, 'particle'), 'P1 scatter': (1, 'scatter')}
PL_SURFACES = (1,)                  # the vacuum z-cylinder r = 90 cm (PF3)
PL_J_FRAC = 0.05                    # unresolved: |J_z| < 0.05 max |J_z|
PL_RSE_MAX = 0.05                   # unresolved (n >= 2): replica relative se of D_J > 0.05
E10_TOLS = {'I1': 1e-10, 'I2': 1e-10, 'I3': 1e-10, 'I4': 1e-9}
VERDICT_E10 = VERDICT + ('E10',)
PHASES_P4C1 = ('P2', 'P3a', 'P3b', 'P3', 'P4c1', 'P4c3')
PL_ARRAY_KEYS = ('PL/moments_flux', 'PL/moments_total', 'PL/p1_scatter', 'PL/radial_current',
                 'PL/ref_total_rate')
PL_PER_STRUCTURE = ('D_J', 'D_J_std', 'D_plane', 'D_plane_std', 'unresolved',
                    'unresolved_sigma_tr', 'unresolved_J', 'unresolved_se',
                    'Sigma_tr_J', 'Sigma_tr_J_std', 'J_z', 'J_z_std', 'f', 'f_std',
                    'Sigma_L', 'Sigma_L_std', 'L', 'L_std', 'phi_TL', 'phi_TL_std')
PL_VARIANTS = ('D_J_mean_of_ratios', 'Sigma_tr_J_mean_of_ratios', 'f_mean_of_ratios',
               'Sigma_L_mean_of_ratios', 'Sigma_tr_J_interp', 'D_J_interp', 'D_Jf')
PL_MOMENTS = ('J', 'T', 'S1', 'M00', 'M20', 'L', 'phi')


def own_rn(u) -> np.ndarray:
    """R_n^m up to order 2 of OpenMC 407ddfefc calc_rn for unit directions u
    (..., 3), written in direction cosines: calc_rn takes w = u_z and phi =
    atan2(u_y, u_x), so sqrt(1 - w^2) sin(phi) = u_y and sqrt(1 - w^2)
    cos(phi) = u_x. Bin 0 = 1; bins 1-3 (l = 1, m = -1, 0, 1) = -u_y, u_z,
    -u_x; bins 4-8 (l = 2): sqrt(3) u_x u_y, -sqrt(3) u_z u_y, 1.5 u_z^2 -
    0.5, -sqrt(3) u_z u_x, sqrt(3)/2 (u_x^2 - u_y^2)."""
    u = np.asarray(u, dtype=float)
    x, y, z = u[..., 0], u[..., 1], u[..., 2]
    s3 = math.sqrt(3.0)
    return np.stack([np.ones_like(z), -y, z, -x, s3 * x * y, -s3 * z * y, 1.5 * z * z - 0.5,
                     -s3 * z * x, 0.5 * s3 * (x * x - y * y)], axis=-1)


def _calc_rn_polar(w: float, phi: float) -> list:
    """calc_rn's order-0 to order-2 expressions in (w, phi) as the C++ source
    prints them (its constants 0.288675134594813 and 1.73205080756888)."""
    s = math.sqrt(1.0 - w * w)
    return [1.0, -(s * math.sin(phi)), w, -(s * math.cos(phi)),
            0.288675134594813 * (-3.0 * w * w + 3.0) * math.sin(2.0 * phi),
            -(1.73205080756888 * w * s * math.sin(phi)), 1.5 * w * w - 0.5,
            -(1.73205080756888 * w * s * math.cos(phi)),
            0.288675134594813 * (-3.0 * w * w + 3.0) * math.cos(2.0 * phi)]


def own_plane_fine(rep: dict) -> dict:
    """The raw plane moments of one replica (card: J_z = 'flux' bin 2, T_z =
    'total' bin 2, M00 and M20 = 'flux' bins 0 and 6, S1_z[g] = sum over
    every incoming h of bin 2 of the P1 scatter [h -> g], L the radial
    leakage, phi the Z layout's tracklength flux), from the replica arrays
    (PL/p1_scatter [slice, to, from, bin]); S1 summed by an explicit loop."""
    mf, mt, p1 = (np.asarray(rep[k], dtype=float) for k in
                  ('PL/moments_flux', 'PL/moments_total', 'PL/p1_scatter'))
    G = mf.shape[1]
    S1 = np.zeros(mf.shape[:2])
    for g in range(G):
        for h in range(G):
            S1[:, g] += p1[:, g, h, 2]
    return {'J': mf[..., 2].copy(), 'T': mt[..., 2].copy(), 'S1': S1, 'M00': mf[..., 0].copy(),
            'M20': mf[..., 6].copy(), 'L': np.asarray(rep['PL/radial_current'], dtype=float),
            'phi': np.asarray(rep['Z/CASMO-8/flux'], dtype=float)}


def _own_ratios(m: dict) -> dict:
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        tr = (m['T'] - m['S1']) / m['J']
        return {'Sigma_tr_J': tr, 'D_J': 1.0 / (3.0 * tr),
                'f': (2.0 * m['M20'] + m['M00']) / (3.0 * m['M00']), 'Sigma_L': m['L'] / m['phi']}


def _own_se(vals: list) -> np.ndarray:
    """statistics.stdev / sqrt(n) element by element; NaN for one value."""
    a = np.stack(vals)
    out = np.full(a.shape[1:], np.nan)
    if a.shape[0] < 2:
        return out
    for idx in np.ndindex(*a.shape[1:]):
        col = [float(x) for x in a[(slice(None),) + idx]]
        out[idx] = statistics.stdev(col) / math.sqrt(len(col)) if all(
            math.isfinite(c) for c in col) else np.nan
    return out


def own_unresolved(tr, J, D, se, n: int) -> dict:
    """OQ-43 per kept slice and group: Sigma_tr,J not finite or <= 0; |J_z| <
    0.05 x the group's own max |J_z| over the kept slices; for n >= 2 the
    replica se of D_J / |D_J| above 0.05 (not finite counts as above)."""
    R, G = tr.shape
    m = {c: np.zeros((R, G), dtype=bool) for c in ('sigma_tr', 'J', 'se')}
    for g in range(G):
        jmax = max(abs(float(J[k, g])) for k in range(R))
        for k in range(R):
            t = float(tr[k, g])
            m['sigma_tr'][k, g] = not (math.isfinite(t) and t > 0.0)
            m['J'][k, g] = abs(float(J[k, g])) < PL_J_FRAC * jmax
            if n >= 2:
                r = float(se[k, g]) / abs(float(D[k, g])) if float(D[k, g]) != 0.0 else math.inf
                m['se'][k, g] = not (math.isfinite(r) and r <= PL_RSE_MAX)
    m['mask'] = m['sigma_tr'] | m['J'] | m['se']
    return m


def own_interp(v, mask) -> np.ndarray:
    """Masked entries per group replaced by the straight line between the
    nearest unmasked slices on either side, the nearest unmasked value
    beyond the ends; NaN for a group with none unmasked."""
    v = np.asarray(v, dtype=float)
    out = v.copy()
    R, G = v.shape
    for g in range(G):
        ok = [k for k in range(R) if not mask[k, g]]
        for k in range(R):
            if not mask[k, g]:
                continue
            if not ok:
                out[k, g] = np.nan
                continue
            lo = [j for j in ok if j < k]
            hi = [j for j in ok if j > k]
            if lo and hi:
                a, b = lo[-1], hi[0]
                out[k, g] = v[a, g] + (v[b, g] - v[a, g]) * (k - a) / (b - a)
            else:
                out[k, g] = v[(lo or hi)[-1 if lo else 0], g]
    return out


def own_plane_pool(fine_reps: list, nest, kept, D_set, D_set_std) -> dict:
    """The card's "Derived quantities" for one structure: the kept slices;
    a coarse group sums the moments of its fine groups before any ratio
    (own_sum); pooled = the ratios of the replica-summed moments; _std the
    replica se of the per-replica ratios; J_z, L, phi_TL replica means (se
    beside); the unresolved mask; D_plane = the set's D (D_std) there, D_J
    (D_J_std) elsewhere; the variants (mean of ratios, Sigma_tr,J
    interpolated, D_J = 1 / (3 Sigma_tr,J interp), D_Jf = 3 f D_J)."""
    kept = np.asarray(kept)
    n = len(fine_reps)
    per = [{k: own_sum(np.asarray(fr[k])[kept], nest, 1) for k in PL_MOMENTS}
           for fr in fine_reps]
    tot = {k: sum(p[k] for p in per) for k in PL_MOMENTS}
    pooled = _own_ratios(tot)
    rat = [_own_ratios(p) for p in per]
    out = {}
    for k in pooled:
        out[k] = pooled[k]
        out[k + '_std'] = _own_se([r[k] for r in rat])
        out[k + '_mean_of_ratios'] = sum(r[k] for r in rat) / n
    for k, name in (('J', 'J_z'), ('L', 'L'), ('phi', 'phi_TL')):
        out[name] = tot[k] / n
        out[name + '_std'] = _own_se([p[k] for p in per])
    un = own_unresolved(pooled['Sigma_tr_J'], out['J_z'], pooled['D_J'], out['D_J_std'], n)
    out['unresolved'] = un['mask']
    for c in ('sigma_tr', 'J', 'se'):
        out['unresolved_' + c] = un[c]
    out['D_plane'] = np.where(un['mask'], D_set, pooled['D_J'])
    out['D_plane_std'] = np.where(un['mask'], D_set_std, out['D_J_std'])
    out['Sigma_tr_J_interp'] = own_interp(pooled['Sigma_tr_J'], un['mask'])
    with np.errstate(divide='ignore', invalid='ignore'):
        out['D_J_interp'] = 1.0 / (3.0 * out['Sigma_tr_J_interp'])
    out['D_Jf'] = 3.0 * pooled['f'] * pooled['D_J']
    return out


def _close_nan(got, want, tol=1e-14) -> bool:
    """Equal NaN pattern and, on the finite entries, rel <= tol (abs-max)."""
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    if g.shape != w.shape or not np.array_equal(np.isnan(g), np.isnan(w)):
        return False
    ok = np.isfinite(w)
    if not np.array_equal(np.isfinite(g), ok):
        return False
    return rel(g[ok], w[ok]) <= tol if ok.any() else True


# ------------------------------------------------------------------ constants and the bin layout

def test_p4c1_constants_are_the_cards():
    """The P4c addendum's tally set and rules: the LZ mesh (id 16, 1 x 1 x
    80 over [-91, 91]^2 x [-80, 80], the Z slice edges in a box 1 cm wider
    than r = 90 cm, an id no other mesh takes), the three tallies in order
    with the prefix 'mgxs_surrogate plane ', surface 1, the SH orders and
    cosines, the bins (bin 0 = 1, bin 2 = Omega_z, bin 6 = 1.5 Omega_z^2 -
    0.5 by calc_rn), the thresholds 0.05 and 0.05, E10's tolerances; the
    P3a verdict keys unchanged (E10 joins only a plane export's)."""
    mid, dims, ll, ur, role = TM.PLANE_MESH
    assert (mid, tuple(dims), tuple(ll), tuple(ur)) == PL_MESH and isinstance(role, str)
    ids = [TM.MESHES[k][0] for k in TM.MESHES] + [TM.ENTROPY_MESH[0]]
    assert mid not in ids
    _, zd, zll, zur, _ = TM.MESHES['Z']
    assert zd == dims and (zll[2], zur[2]) == (ll[2], ur[2])           # the Z slice edges
    assert ur[0] - 90.0 == ur[1] - 90.0 == -90.0 - ll[0] == -90.0 - ll[1] == 1.0   # 1 cm wider
    assert tuple(TM.PLANE_KEYS) == PL_KEYS and TM.PLANE_PREFIX == PL_PREFIX
    assert TM.PLANE_PREFIX == TM.TALLY_PREFIX + 'plane '
    assert tuple(TM.PLANE_SURFACES) == PL_SURFACES
    assert dict(TM.PLANE_SH) == PL_SH
    assert TM.PLANE_J_FRAC == PL_J_FRAC and TM.PLANE_RSE_MAX == PL_RSE_MAX
    assert dict(TM.E10_TOL) == E10_TOLS
    assert tuple(TM.VERDICT_KEYS) == VERDICT
    assert (TM.PLANE_DIR, TM.PLANE_FILE) == ('plane', 'plane.npz')
    assert tuple(TM.PLANE_PER_STRUCTURE) == PL_PER_STRUCTURE
    assert tuple(TM.PLANE_VARIANTS) == PL_VARIANTS
    # the bins: this module's calc_rn transcription at random directions
    rng = np.random.default_rng(40)
    v = rng.normal(size=(50, 3))
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    rn = own_rn(u)
    for i in range(len(u)):
        w, phi = u[i, 2], (0.0 if u[i, 0] == 0.0 else math.atan2(u[i, 1], u[i, 0]))
        assert np.allclose(rn[i], _calc_rn_polar(w, phi), rtol=0, atol=1e-13), i
    b = TM.SH_BIN
    assert np.array_equal(rn[:, b['M00']], np.ones(len(u)))
    assert np.array_equal(rn[:, b['Omega_z']], u[:, 2])
    assert np.allclose(rn[:, b['M20']], 1.5 * u[:, 2] ** 2 - 0.5, rtol=0, atol=1e-15)
    assert dict(b) == {'M00': 0, 'Omega_z': 2, 'M20': 6}


def _tracks(rng, R, G, n=7):
    """Tracks in each (slice, group): lengths l (R, G, n), unit directions u
    (R, G, n, 3) leaning up in the upper half and down in the lower one."""
    l = 0.1 + rng.random((R, G, n))
    lean = np.linspace(-0.6, 0.6, R)[:, None, None]
    uz = np.clip(lean + 0.35 * (2 * rng.random((R, G, n)) - 1), -0.97, 0.97)
    az = 2 * np.pi * rng.random((R, G, n))
    s = np.sqrt(1 - uz ** 2)
    return l, np.stack([s * np.cos(az), s * np.sin(az), uz], axis=-1)


def test_plane_moments_bins_from_a_track_model():
    """G1's bin layout (card P1, P2, P7): tracklength moments made from
    tracks with this module's calc_rn (M_b = sum l R_b(u)); plane_fine reads
    J_z = sum l Omega_z (bin 2, not -Omega_y or -Omega_x), M00 = sum l and
    M20 = sum l (1.5 Omega_z^2 - 0.5), and plane_ratios' f is the Eddington
    factor sum l Omega_z^2 / sum l (not bin 6 over bin 0); T_z the 'total'
    moment's bin 2 = sum l Sigma_t Omega_z."""
    rng = np.random.default_rng(41)
    R, G = 6, 8
    l, u = _tracks(rng, R, G)
    sig = 0.2 + rng.random((R, G, 7))
    rn = own_rn(u)
    mf = np.einsum('rgn,rgnb->rgb', l, rn)
    mt = np.einsum('rgn,rgnb->rgb', l * sig, rn)
    p1 = rng.random((R, G, G, 4))
    rep = {'PL/moments_flux': mf, 'PL/moments_total': mt, 'PL/p1_scatter': p1,
           'PL/radial_current': rng.random((R, G)), 'Z/CASMO-8/flux': l.sum(axis=2)}
    fine = TM.plane_fine(rep)
    assert set(fine) == set(PL_MOMENTS)
    assert rel(fine['J'], (l * u[..., 2]).sum(axis=2)) <= 1e-14
    assert rel(fine['T'], (l * sig * u[..., 2]).sum(axis=2)) <= 1e-14
    assert rel(fine['M00'], l.sum(axis=2)) <= 1e-14
    assert rel(fine['M20'], (l * (1.5 * u[..., 2] ** 2 - 0.5)).sum(axis=2)) <= 1e-14
    f = TM.plane_ratios(fine)['f']
    assert rel(f, (l * u[..., 2] ** 2).sum(axis=2) / l.sum(axis=2)) <= 1e-14
    assert np.all((f > 0) & (f < 1))
    # bins 1 and 3 are not Omega_z here (the mutants read them)
    assert rel(mf[..., 1], fine['J']) > 0.5 and rel(mf[..., 3], fine['J']) > 0.5


def test_plane_s1_sums_every_incoming_group():
    """S1_z[g] = sum over every incoming h, self-scatter included, of bin 2
    of the P1 scatter [h -> g] (card P4, P5): plane_s1 on [to, from]
    against an explicit loop, on a matrix whose rows and columns differ (a
    sum over the outgoing groups or without the diagonal is far off); the
    replica arrays' [to, from] are read so by plane_fine."""
    rng = np.random.default_rng(42)
    R, G = 5, 8
    a = rng.random((R, G, G))
    a += 3.0 * np.eye(G)[None]                      # strong self-scatter
    a[:, np.triu_indices(G, 1)[0], np.triu_indices(G, 1)[1]] *= 0.05   # little upscatter
    want = np.zeros((R, G))
    for g in range(G):
        for h in range(G):
            want[:, g] += a[:, g, h]
    got = TM.plane_s1(a)
    assert rel(got, want) <= 1e-15
    assert rel(a.sum(axis=1), want) > 0.05                       # the outgoing sum
    assert rel(want - np.einsum('rgg->rg', a), want) > 0.3       # self-scatter dropped
    with pytest.raises(ValueError):
        TM.plane_s1(a[:, :, :-1])
    p1 = np.zeros((R, G, G, 4))
    p1[..., 2] = a
    p1[..., 1] = rng.random((R, G, G))
    rep = {'PL/moments_flux': rng.random((R, G, 9)), 'PL/moments_total': rng.random((R, G, 9)),
           'PL/p1_scatter': p1, 'PL/radial_current': rng.random((R, G)),
           'Z/CASMO-8/flux': rng.random((R, G))}
    assert rel(TM.plane_fine(rep)['S1'], want) <= 1e-15


def test_plane_unresolved_rule_at_its_edges():
    """OQ-43 at its exact edges (doubles chosen so that the products are
    exact): Sigma_tr,J = 0 is unresolved, the smallest positive double is
    not, inf and NaN are; |J| = 0.05 max |J| of the GROUP is resolved, below
    it unresolved, the sign of J does not count and another group's
    maximum does not either; se / |D_J| = 0.05 resolved, nextafter above it
    unresolved, NaN se unresolved for n >= 2 and never judged for n = 1.
    The se criterion divides by |D_J|: at Sigma_tr,J = -1 (D_J = -0.25 here,
    a negative quotient) se = 0.0125 = 0.05 |D_J| is resolved, nextafter
    above it unresolved, and se = 0.1 unresolved by se as well as by
    Sigma_tr,J, which the stored sub-mask unresolved_se records (a signed
    se / D_J < 0 would resolve all three: REV-f2790ad-02, V14)."""
    tiny = math.nextafter(0.0, 1.0)
    tr = np.array([[1.0, 1.0], [0.0, 1.0], [tiny, 1.0], [np.inf, 1.0], [np.nan, 1.0],
                   [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    J = np.array([[1.0, -1e-3], [0.5, -1e-3], [-0.5, 2e-3], [0.05, -5e-5],
                  [math.nextafter(0.05, 0.0), 1e-3], [-1.0, 1e-3], [1.0, 1e-3], [1.0, 1e-3]])
    D = np.ones((8, 2))
    se = np.full((8, 2), 0.01)
    se[0, 1], se[1, 1], se[2, 1] = 0.05, math.nextafter(0.05, 1.0), np.nan
    D[5:, 0] = -0.25
    se[5, 0], se[6, 0], se[7, 0] = 0.1, 0.0125, math.nextafter(0.0125, 1.0)
    assert se[6, 0] == PL_RSE_MAX * abs(D[6, 0])
    got = TM.plane_unresolved(tr, J, D, se, 2)
    want = own_unresolved(tr, J, D, se, 2)
    for c in ('mask', 'sigma_tr', 'J', 'se'):
        assert np.array_equal(got[c], want[c]), c
    assert got['sigma_tr'][:, 0].tolist() == [False, True, False, True, True, True, True, True]
    # group 0: max |J| = 1 (rows 0 and 5-7, row 5 negative): 0.05 resolved, just below it not
    assert got['J'][:, 0].tolist() == [False, False, False, False, True, False, False, False]
    # group 1: its own maximum 2e-3 (not group 0's 1): only |-5e-5| < 0.05 x 2e-3
    assert got['J'][:, 1].tolist() == [False, False, False, True, False, False, False, False]
    assert got['se'][:, 1].tolist() == [False, True, True, False, False, False, False, False]
    # group 0: D_J < 0 on rows 5-7, judged by |D_J|
    assert got['se'][:, 0].tolist() == [False, False, False, False, False, True, False, True]
    assert got['mask'][5:, 0].all()
    one = TM.plane_unresolved(tr, J, D, np.full((8, 2), np.nan), 1)
    assert not one['se'].any() and np.array_equal(one['mask'], one['sigma_tr'] | one['J'])
    with pytest.raises(ValueError):
        TM.plane_unresolved(tr[:, :1], J, D, se, 2)


def _pool_case():
    """Two replicas, two slices, two fine groups condensed to one (G1): the
    pooled D_J (ratio of the summed moments) differs from the mean of the
    replica ratios, and slice 0's replica se of D_J is 0.0520 of the pooled
    D_J but 0.0499 of the mean of ratios (Sigma_tr,J 1 and 1.105, J 1 and 9)."""
    def rep(s0, j0, x):
        J = np.array([[0.4 * j0, 0.6 * j0], [10.0, 6.0 * x]])
        T = np.array([[0.4 * j0 * (s0 + 0.3), 0.6 * j0 * (s0 + 0.2)], [10.0 * 0.9, 6.0 * 1.1 * x]])
        S1 = np.array([[0.4 * j0 * 0.3, 0.6 * j0 * 0.2], [10.0 * 0.1, 6.0 * 0.1 * x]])
        M00 = np.array([[3.0, 1.0], [5.0, 2.0 * x]]) * j0
        M20 = np.array([[0.1 * x, -0.05], [0.2, 0.3]]) * j0
        return {'J': J, 'T': T, 'S1': S1, 'M00': M00, 'M20': M20,
                'L': np.array([[1e-4 * x, 2e-4], [3e-4, 1e-4 * x]]) * j0,
                'phi': np.array([[2.0, 1.0], [4.0 * x, 1.5]]) * j0}
    return [rep(1.0, 1.0, 1.0), rep(1.105, 9.0, 1.3)]


def test_plane_pool_ratio_of_sums_and_the_se_rule():
    """G1's pooling (card P6, P14, P15, P16, P34): plane_pool equals this
    module's transcription within 1e-14 (the coarse moments summed before
    any ratio; pooled = ratio of the replica-summed moments; _std = stdev /
    sqrt(n); the mean of ratios a variant), and on the designed slice the
    se rule is judged against the pooled D_J (unresolved), not against the
    mean of ratios (which would resolve it); D_plane and D_plane_std the
    set's there."""
    reps = _pool_case()
    nest = [[0, 1]]
    kept = [0, 1]
    D_set, D_set_std = np.array([[0.7], [0.8]]), np.array([[0.01], [0.02]])
    got = TM.plane_pool(reps, nest, kept, D_set, D_set_std)
    want = own_plane_pool(reps, nest, kept, D_set, D_set_std)
    assert set(got) >= set(PL_PER_STRUCTURE) | set(PL_VARIANTS)
    for k in PL_PER_STRUCTURE + PL_VARIANTS:
        if k.startswith('unresolved'):
            assert np.array_equal(got[k], want[k]), k
        else:
            assert _close_nan(got[k], want[k]), (k, got[k], want[k])
    s_pool = (1.0 * 1 + 1.105 * 9) / 10
    assert want['Sigma_tr_J'][0, 0] == pytest.approx(s_pool, rel=1e-14)
    d1, d2 = 1 / 3.0, 1 / 3.315
    rse_pool = abs(d1 - d2) / 2 / (1 / (3 * s_pool))
    rse_mean = abs(d1 - d2) / 2 / ((d1 + d2) / 2)
    assert rse_mean < PL_RSE_MAX - 1e-4 < PL_RSE_MAX + 1e-3 < rse_pool
    assert got['unresolved_se'].tolist() == [[True], [False]]
    assert got['D_plane'][0, 0] == 0.7 and got['D_plane_std'][0, 0] == 0.01
    assert got['D_plane'][1, 0] == got['D_J'][1, 0]
    assert got['D_J_std'][0, 0] == pytest.approx(abs(d1 - d2) / 2, rel=1e-13)
    # the pooled values are not the mean of the per-replica ratios (P14) and
    # the coarse f is not the mean of the fine f (P34)
    assert rel(got['D_J'], got['D_J_mean_of_ratios']) > 1e-3
    fine_f = (2 * reps[0]['M20'] + reps[0]['M00']) / (3 * reps[0]['M00'])
    assert abs(got['f'][0, 0] - fine_f[0].mean()) > 1e-3
    one = TM.plane_pool(reps[:1], nest, kept, D_set, D_set_std)
    assert np.all(np.isnan(one['D_J_std'])) and not one['unresolved_se'].any()
    assert np.array_equal(one['D_plane'], one['D_J'])


def test_plane_interp_takes_the_nearest_value_beyond_the_ends():
    """The interpolated variant (card: linear at unresolved slices, the
    nearest resolved value at the ends, NaN for a group with none): masked
    ends take the nearest resolved value, not a linear extrapolation; an
    interior gap the straight line; an all-masked group NaN."""
    v = np.array([[9.0, 1.0, 5.0], [2.0, 2.0, 5.0], [9.0, 3.0, 5.0], [4.0, 4.0, 5.0],
                  [9.0, 5.0, 5.0]])
    m = np.array([[True, False, True], [False, True, True], [True, True, True],
                  [False, False, True], [True, True, True]])
    got = TM.plane_interp(v, m)
    assert np.array_equal(got, own_interp(v, m), equal_nan=True)
    assert got[:, 0].tolist() == [2.0, 2.0, 3.0, 4.0, 4.0]
    assert got[:, 1].tolist() == [1.0, 2.0, 3.0, 4.0, 4.0]
    assert np.all(np.isnan(got[:, 2]))
    assert np.array_equal(TM.plane_interp(v, np.zeros_like(m)), v)


# ------------------------------------------------------------------ E10 on constructed replicas

def _e10_rep(rng, nz=80, G=8):
    """A replica's arrays on which E10 holds exactly: bin 0 of each moment
    the reference (the tracklength flux, the total rate, the P0 nu-scatter
    rate), L >= 0 with exact zeros, L_global = L_ax + sum L with L_ax =
    -sum_g J[0] + sum_g J[Nz] > 0; the analog flux 2 % off the tracklength
    one."""
    phi = 1.0 + rng.random((nz, G))
    tot = phi * (0.3 + 0.1 * rng.random((nz, G)))
    nsr = rng.random((nz, G, G))
    mf, mt, p1 = rng.random((nz, G, 9)), rng.random((nz, G, 9)), rng.random((nz, G, G, 4))
    mf[..., 0], mt[..., 0], p1[..., 0] = phi, tot, nsr
    L = 1e-4 * rng.random((nz, G))
    L[:3, 7] = 0.0
    J = 1e-6 * (2 * rng.random((nz + 1, G)) - 1)
    J[0], J[-1] = -2e-6 * (1 + rng.random(G)), 3e-6 * (1 + rng.random(G))
    L_ax = float(-J[0].sum() + J[-1].sum())
    return {'PL/moments_flux': mf, 'PL/moments_total': mt, 'PL/p1_scatter': p1,
            'PL/radial_current': L, 'PL/ref_total_rate': tot, 'Z/CASMO-8/flux': phi,
            'Z/CASMO-8/scatter_flux': 1.02 * phi, 'Z/CASMO-8/nu_scatter_rate': nsr,
            'Z/CASMO-8/axial_current': J, 'CE/leakage': np.array([L_ax + float(L.sum()), 1e-5])}


def own_e10(rep: dict, k0: int, k1: int) -> dict:
    """I1-I5 as the card states them (per group, or (to, from) pair, over the
    slices, abs-max denominators; I4 against L_global - L_ax; I5 L >= 0
    everywhere, M00 > 0 on the kept slices)."""
    mf, mt, p1 = rep['PL/moments_flux'], rep['PL/moments_total'], rep['PL/p1_scatter']
    G = mf.shape[1]
    i1 = max(rel(mf[:, g, 0], rep['Z/CASMO-8/flux'][:, g]) for g in range(G))
    i2 = max(rel(mt[:, g, 0], rep['PL/ref_total_rate'][:, g]) for g in range(G))
    i3 = max(rel(p1[:, a, b, 0], rep['Z/CASMO-8/nu_scatter_rate'][:, a, b])
             for a in range(G) for b in range(G))
    J = rep['Z/CASMO-8/axial_current']
    L_ax = sum(-J[0, g] + J[-1, g] for g in range(G))
    Lg = float(rep['CE/leakage'][0])
    L = rep['PL/radial_current']
    i4 = abs(float(L.sum()) - (Lg - L_ax)) / Lg
    i5 = bool(np.all(L >= 0) and np.all(mf[k0:k1 + 1, :, 0] > 0))
    return {'I1': i1, 'I2': i2, 'I3': i3, 'I4': i4, 'I5': i5, 'L_ax': L_ax}


@pytest.mark.parametrize('case', ['ok', 'I1 0.5e-10', 'I1 2e-10', 'I2 2e-10', 'I3 2e-10',
                                  'I1 2e-10 below', 'I1 2e-10 above', 'I2 2e-10 above',
                                  'I3 2e-10 below', 'I4 0.5e-9', 'I4 2e-9', 'L negative',
                                  'L negative outside', 'L sign', 'M00 kept', 'M00 at k1',
                                  'M00 outside', 'analog'])
def test_e10_identities_on_constructed_replicas(case):
    """E10 (G4) on a constructed replica: e10_identities equals this
    module's I1-I5 and passes exactly where they hold: a bin-0 offset of
    0.5e-10 of a group's maximum passes I1, 2e-10 fails it (I2 and I3 the
    same per group and (to, from) pair); I1-I3 are judged over the whole Z
    mesh, so the 2e-10 offset also fails them at a slice below k0 or above
    k1 (REV-f2790ad-01, V21); sum L off by 0.5e-9 L_global passes I4, 2e-9
    fails; I4 subtracts L_ax (2e-3 of L_global here); one L bin of -1e-12
    fails I5 alone, outside the kept slices too (L >= 0 in every bin); the
    whole current sign flipped fails I4 and I5; exact zeros of L pass;
    M00 = 0 on a kept slice fails I5, at k0 and at k1 alike (k0..k1
    inclusive, REV-f2790ad-01, V8), outside the kept slices (and its flux
    also 0) passes; I1 judges the tracklength flux, not the analog flux
    (2 % off)."""
    rng = np.random.default_rng(43)
    rep = _e10_rep(rng)
    k0, k1 = 5, 70
    fail = set()
    if case.startswith(('I1', 'I2', 'I3')):
        x = 0.5e-10 if '0.5e-10' in case else 2e-10
        k = {'below': k0 - 2, 'above': k1 + 3}.get(case.split()[-1], 30)
        key, idx = {'I1': ('PL/moments_flux', (k, 3, 0)), 'I2': ('PL/moments_total', (k, 3, 0)),
                    'I3': ('PL/p1_scatter', (k, 3, 5, 0))}[case[:2]]
        col = rep[key][(slice(None),) + idx[1:]]
        rep[key][idx] += x * float(np.abs(col).max())
        fail = set() if x < 1e-10 else {case[:2]}
        assert (k0 <= k <= k1) is (case.split()[-1] not in ('below', 'above'))
    elif case.startswith('I4'):
        x = 0.5e-9 if '0.5e-9' in case else 2e-9
        rep['CE/leakage'][0] += x * float(rep['CE/leakage'][0])
        fail = set() if x < 1e-9 else {'I4'}
    elif case == 'L negative':                    # the sum kept: I5 alone
        L = rep['PL/radial_current']
        L[41, 2] += L[40, 2] + 1e-12
        L[40, 2] = -1e-12
        fail = {'I5'}
    elif case == 'L negative outside':            # slice k1 + 4, the sum kept: I5 alone
        L = rep['PL/radial_current']
        L[k1 + 5, 2] += L[k1 + 4, 2] + 1e-12
        L[k1 + 4, 2] = -1e-12
        fail = {'I5'}
    elif case == 'L sign':
        rep['PL/radial_current'] = -rep['PL/radial_current']
        fail = {'I4', 'I5'}
    elif case == 'M00 kept':
        rep['PL/moments_flux'][k0, 6, 0] = rep['Z/CASMO-8/flux'][k0, 6] = 0.0
        fail = {'I5'}
    elif case == 'M00 at k1':                     # the last kept slice
        rep['PL/moments_flux'][k1, 6, 0] = rep['Z/CASMO-8/flux'][k1, 6] = 0.0
        fail = {'I5'}
    elif case == 'M00 outside':
        rep['PL/moments_flux'][k0 - 1, 6, 0] = rep['Z/CASMO-8/flux'][k0 - 1, 6] = 0.0
        rep['PL/moments_flux'][k1 + 1, 6, 0] = rep['Z/CASMO-8/flux'][k1 + 1, 6] = -1.0
    elif case == 'analog':
        rep['Z/CASMO-8/flux'] = rep['Z/CASMO-8/scatter_flux']
        rep['PL/moments_flux'][..., 0] = rep['Z/CASMO-8/flux'] / 1.02
        fail = {'I1'}
    got = TM.e10_identities(rep, k0, k1)
    mine = own_e10(rep, k0, k1)
    assert {k for k in ('I1', 'I2', 'I3', 'I4', 'I5') if not got[k]['pass']} == fail
    assert got['pass'] is (not fail)
    for k in ('I1', 'I2', 'I3'):
        assert got[k]['max'] == pytest.approx(mine[k], rel=1e-12, abs=1e-300), k
        assert got[k]['tol'] == E10_TOLS[k]
        assert (got[k]['max'] <= E10_TOLS[k]) is (k not in fail)
    assert len(got['I1']['per_group']) == 8 and np.shape(got['I3']['per_pair_to_from']) == (8, 8)
    assert got['I4']['L_ax'] == pytest.approx(mine['L_ax'], rel=1e-12)
    assert got['I4']['rel_to_L_global'] == pytest.approx(mine['I4'], rel=1e-9, abs=1e-18)
    assert got['I4']['tol_rel_L_global'] == E10_TOLS['I4']
    assert got['I5']['pass'] is mine['I5'] and got['I5']['kept'] == [k0, k1]
    m00_bad = 1 if case in ('M00 kept', 'M00 at k1') else 0
    assert got['I5']['n_M00_not_positive_kept'] == m00_bad
    assert (got['I5']['M00_min_kept'] == 0.0) is bool(m00_bad)
    assert got['I5']['n_L_negative'] == (1 if case.startswith('L negative') else
                                         int(np.sum(rep['PL/radial_current'] < 0)))
    if case == 'ok':
        assert mine['L_ax'] > 1e-3 * float(rep['CE/leakage'][0])     # I4 needs L_ax
        assert got['I5']['L_min'] == 0.0 and got['I5']['n_L_negative'] == 0
        assert max(mine[k] for k in ('I1', 'I2', 'I3')) == 0.0 and mine['I4'] < 1e-15


# ------------------------------------------------------------------ the tally set (fake openmc)

def _fake_openmc_build(n_lib=None):
    """A stand-in 'openmc' and 'openmc.mgxs' on which build_libraries and
    plane_tallies run: RegularMesh, the filters the tool uses (type names,
    num_bins, mesh, order, cosine, bins), Tally with auto ids reset by
    reset_auto_ids, Tallies (export_to_xml writes every tally's id, name,
    scores, estimator and filters), mgxs.Library whose add_to_tallies adds a
    fixed number of tallies per library (n_lib), GROUP_STRUCTURES."""
    n_lib = n_lib or {'Z': 10, 'XZ': 9, 'G0': 8, 'M': 4}
    om, mg = types.ModuleType('openmc'), types.ModuleType('openmc.mgxs')
    ctr = {'tally': 0}

    def reset_auto_ids():
        ctr['tally'] = 0

    class RegularMesh:
        def __init__(self, mesh_id=None, name=''):
            self.id, self.name = mesh_id, name
            self.dimension = self.lower_left = self.upper_right = None

    class EnergyFilter:
        def __init__(self, bins):
            self.bins = np.asarray(bins, dtype=float)
            self.num_bins = len(self.bins) - 1

    class EnergyoutFilter(EnergyFilter):
        pass

    class MeshFilter:
        def __init__(self, mesh):
            self.mesh = mesh
            self.num_bins = int(np.prod(mesh.dimension))

    class SurfaceFilter:
        def __init__(self, bins):
            self.bins = list(bins)
            self.num_bins = len(self.bins)

    class SphericalHarmonicsFilter:
        def __init__(self, order):
            self.order, self.cosine = int(order), 'particle'
            self.num_bins = (self.order + 1) ** 2

    class Tally:
        def __init__(self, name=''):
            ctr['tally'] += 1
            self.id, self.name = ctr['tally'], name
            self.filters, self.scores, self.nuclides, self.estimator = [], [], [], None

    class Tallies(list):
        def export_to_xml(self, path):
            lines = ['<tallies>']
            for t in self:
                fs = []
                for f in t.filters:
                    d = TM.describe_filter(f)
                    if getattr(f, 'mesh', None) is not None:
                        d.update(lower_left=list(f.mesh.lower_left),
                                 upper_right=list(f.mesh.upper_right))
                    if type(f).__name__ == 'SurfaceFilter':
                        d['bins'] = list(f.bins)
                    fs.append(d)
                lines.append(json.dumps({'id': t.id, 'name': t.name, 'scores': t.scores,
                                         'estimator': t.estimator, 'filters': fs},
                                        sort_keys=True))
            Path(path).write_text('\n'.join(lines + ['</tallies>']) + '\n')

    class Library:
        def __init__(self, geometry, name=''):
            self.name = name

        def build_library(self):
            pass

        def add_to_tallies(self, tallies, merge=True):
            key = self.name.rsplit('_', 1)[-1]
            for i in range(n_lib[key]):
                t = Tally(name='')
                dom = (MeshFilter(self.domains[0]) if self.domain_type == 'mesh'
                       else SurfaceFilter([i]))
                t.filters = [dom, EnergyFilter(self.energy_groups.group_edges)]
                t.scores, t.nuclides, t.estimator = [f'{key}-{i}'], ['total'], 'tracklength'
                tallies.append(t)

    for c in (RegularMesh, EnergyFilter, EnergyoutFilter, MeshFilter, SurfaceFilter,
              SphericalHarmonicsFilter, Tally, Tallies):
        setattr(om, c.__name__, c)
    om.reset_auto_ids = reset_auto_ids
    om.Materials = types.SimpleNamespace(from_xml=lambda p: [1, 2, 3])
    om.__version__ = '0.16.1.dev-fake'
    mg.GROUP_STRUCTURES = {s: np.asarray(e) for s, e in CASMO.items()}
    mg.EnergyGroups = FakeEnergyGroups
    mg.Library = Library
    om.mgxs = mg
    return om, mg


@pytest.fixture
def fake_build(monkeypatch):
    om, mg = _fake_openmc_build()
    monkeypatch.setitem(sys.modules, 'openmc', om)
    monkeypatch.setitem(sys.modules, 'openmc.mgxs', mg)
    geom = types.SimpleNamespace(root_universe=types.SimpleNamespace(id=1),
                                 get_all_materials=lambda: {})
    monkeypatch.setattr(TM, '_geometry', lambda d: geom)
    return types.SimpleNamespace(om=om, geom=geom)


def test_plane_tallies_are_the_cards_tally_set(fake_build):
    """The tally set of the card (P3, P8, P9, P26, P31): plane_tallies makes
    the LZ mesh (id 16, 1 x 1 x 80, [-91, 91]^2 x [-80, 80]), 'moments' on
    [MeshFilter(Z), the energy filter, SH order 2 'particle'] with 'flux'
    and 'total', tracklength; 'P1 scatter' on [MeshFilter(Z), the energy
    filter, EnergyoutFilter(CASMO-8), SH order 1 'scatter'], 'nu-scatter',
    analog; 'radial leakage' on [SurfaceFilter([1]), MeshFilter(LZ), the
    energy filter], 'current'; every nuclide 'total'; names in PL_KEYS
    order with the prefix."""
    om = fake_build.om
    z = om.RegularMesh(mesh_id=11, name='Z')
    z.dimension, z.lower_left, z.upper_right = (1, 1, 80), (-90.0, -90.0, -80.0), (90.0, 90.0, 80.0)
    ef = om.EnergyFilter(np.asarray(CASMO['CASMO-8']))
    lz, (mom, p1, rad) = TM.plane_tallies(om, z, ef)
    assert (lz.id, tuple(lz.dimension), tuple(lz.lower_left), tuple(lz.upper_right)) == PL_MESH
    assert [t.name for t in (mom, p1, rad)] == [PL_PREFIX + k for k in PL_KEYS]

    def kinds(t):
        return [type(f).__name__ for f in t.filters]
    assert kinds(mom) == ['MeshFilter', 'EnergyFilter', 'SphericalHarmonicsFilter']
    assert mom.filters[0].mesh is z and mom.filters[1] is ef
    assert (mom.filters[2].order, mom.filters[2].cosine) == (2, 'particle')
    assert list(mom.scores) == ['flux', 'total'] and mom.estimator == 'tracklength'
    assert kinds(p1) == ['MeshFilter', 'EnergyFilter', 'EnergyoutFilter', 'SphericalHarmonicsFilter']
    assert p1.filters[0].mesh is z and p1.filters[1] is ef
    assert np.array_equal(p1.filters[2].bins, np.asarray(CASMO['CASMO-8']))
    assert (p1.filters[3].order, p1.filters[3].cosine) == (1, 'scatter')
    assert list(p1.scores) == ['nu-scatter'] and p1.estimator == 'analog'
    assert kinds(rad) == ['SurfaceFilter', 'MeshFilter', 'EnergyFilter']
    assert list(rad.filters[0].bins) == [1] and rad.filters[1].mesh is lz and rad.filters[2] is ef
    assert list(rad.scores) == ['current']
    assert all(list(t.nuclides) == ['total'] for t in (mom, p1, rad))
    assert [f.num_bins for f in mom.filters] == [80, 8, 9]
    assert [f.num_bins for f in p1.filters] == [80, 8, 8, 4]
    assert [f.num_bins for f in rad.filters] == [1, 80, 8]


def test_build_libraries_appends_the_plane_set_last(fake_build):
    """card P4c1 and G2's last item on the stand-in build (P12, P13): without
    plane_moments build_libraries makes the 33 P3 tallies and no LZ mesh
    (also when called as P3 calls it); with it the same 33 tallies keep
    their ids and content, the three plane tallies follow with ids 34, 35,
    36 in PL_KEYS order, LZ is meshes['LZ']; plane_spec of that table names
    them, the LZ mesh and the surface, and refuses a table whose plane ids
    are not above the others."""
    g = fake_build.geom
    _, m0, t0 = TM.build_libraries(g)
    _, m1, t1 = TM.build_libraries(g, plane_moments=True)
    _, _, t2 = TM.build_libraries(g, plane_moments=False)
    a, b = TM.describe_tallies(t0), TM.describe_tallies(t1)
    assert TM.describe_tallies(t2) == a and len(a) == 33 and 'LZ' not in m0
    assert {k: b[k] for k in a} == a
    new = sorted(set(b) - set(a), key=int)
    assert [int(x) for x in new] == [34, 35, 36]
    assert [b[k]['name'] for k in new] == [PL_PREFIX + k for k in PL_KEYS]
    assert m1['LZ'].id == 16 and set(m1) == set(m0) | {'LZ'}
    spec = TM.plane_spec(b)
    assert spec['tally_ids'] == dict(zip(PL_KEYS, [34, 35, 36]))
    assert spec['n_old_tallies'] == 33 and spec['max_old_tally_id'] == 33
    assert (spec['mesh']['id'], spec['mesh']['dims'], spec['mesh']['lower_left'],
            spec['mesh']['upper_right']) == (16, [1, 1, 80], [-91.0, -91.0, -80.0],
                                             [91.0, 91.0, 80.0])
    assert spec['surfaces'] == [1] and spec['z_mesh_id'] == 11
    assert spec['spherical_harmonics'] == {k: {'order': o, 'cosine': c}
                                           for k, (o, c) in PL_SH.items()}
    assert spec['tallies'] == {k: b[str(i)] for k, i in spec['tally_ids'].items()}
    low = {**{str(int(k) + 3): v for k, v in a.items()}, **{str(i + 1): b[k] for i, k in
                                                         enumerate(new)}}
    with pytest.raises(ValueError, match='ids above'):
        TM.plane_spec(low)
    with pytest.raises(ValueError, match='0 tallies named'):
        TM.plane_spec(a)


def test_describe_filter_records_the_sh_order_and_cosine(fake_build):
    """A spherical-harmonics filter is described by its type, bins, order
    and cosine (two cosines give two descriptions, so a changed cosine
    changes the tally table); the P3 filter kinds keep their descriptions."""
    om = fake_build.om
    a, b = om.SphericalHarmonicsFilter(2), om.SphericalHarmonicsFilter(2)
    b.cosine = 'scatter'
    da, db = TM.describe_filter(a), TM.describe_filter(b)
    assert da == {'type': 'SphericalHarmonicsFilter', 'num_bins': 9, 'order': 2,
                  'cosine': 'particle'}
    assert db['cosine'] == 'scatter' and da != db
    e = TM.describe_filter(om.EnergyFilter(np.asarray(CASMO['CASMO-8'])))
    assert set(e) == {'type', 'num_bins', 'bins_sha256'}
    s = TM.describe_filter(om.SurfaceFilter([1]))
    assert s['type'] == 'SurfaceFilter' and s['num_bins'] == 1
    assert s['bins_sha256'] != TM.describe_filter(om.SurfaceFilter([1, 2, 3]))['bins_sha256']


def _gen(out, *extra):
    return TM.main(['generate', '--deck-dir', str(TRIGA), '--out-dir', str(out), '--seed', '2001',
                    '--particles', '20000', '--batches', '40', '--inactive', '20', *extra])


def test_generate_plane_moments_on_the_stand_in_build(tmp_path, fake_build, capsys):
    """generate --plane-moments on the stand-in build (G2's last item, P12,
    P28): without the flag (CLI and API) the spec has no 'plane_moments'
    and 33 tallies; with it settings.xml, geometry.xml and materials.xml
    are the flag-free bytes, tallies.xml holds the three plane tallies
    after the 33 (ids 34-36, the LZ extents, surface 1), the spec's table
    equals the flag-free one on the 33 old ids, 'plane_moments' is
    plane_spec of the table (both library builds made with the flag);
    a non-bool plane_moments is refused."""
    rc0, rc1 = _gen(tmp_path / 'off'), _gen(tmp_path / 'on', '--plane-moments')
    assert rc0 == rc1 == 0
    s0, s1 = (json.loads((tmp_path / d / 'mgxs_spec.json').read_text()) for d in ('off', 'on'))
    assert 'plane_moments' not in s0 and s0['n_tallies'] == 33
    for n in ('settings.xml', 'geometry.xml', 'materials.xml'):
        assert sha256(tmp_path / 'off' / n) == sha256(tmp_path / 'on' / n), n
        assert s0['inputs_sha256'][n] == s1['inputs_sha256'][n]
    assert s1['inputs_sha256']['tallies.xml'] != s0['inputs_sha256']['tallies.xml']
    assert {k: s1['tallies'][k] for k in s0['tallies']} == s0['tallies']
    assert s1['n_tallies'] == 36
    assert s1['plane_moments'] == TM.plane_spec(s1['tallies'])
    assert s1['plane_moments']['tally_ids'] == dict(zip(PL_KEYS, [34, 35, 36]))
    rows = [json.loads(x) for x in (tmp_path / 'on' / 'tallies.xml').read_text().splitlines()[1:-1]]
    assert [r['id'] for r in rows] == list(range(1, 37))
    rad = rows[-1]
    assert rad['name'] == PL_PREFIX + 'radial leakage' and rad['filters'][0]['bins'] == [1]
    assert rad['filters'][1]['mesh_id'] == 16
    assert (rad['filters'][1]['lower_left'], rad['filters'][1]['upper_right']) == (
        [-91.0, -91.0, -80.0], [91.0, 91.0, 80.0])
    assert [r['estimator'] for r in rows[-3:]] == ['tracklength', 'analog', 'analog']
    TM.generate(TRIGA, tmp_path / 'api', 2001, 20000, 40, 20)
    assert 'plane_moments' not in json.loads((tmp_path / 'api' / 'mgxs_spec.json').read_text())
    with pytest.raises(ValueError, match='True or False'):
        TM.generate(TRIGA, tmp_path / 'bad', 2001, 20000, 40, 20, plane_moments=1)
    assert not (tmp_path / 'bad').exists()
    capsys.readouterr()


# ------------------------------------------------------------------ the replica arrays (fake openmc)

SphericalHarmonicsFilter = _filter_type('SphericalHarmonicsFilter')
EnergyoutFilter = _filter_type('EnergyoutFilter')
SurfaceFilter = _filter_type('SurfaceFilter')


class _Mesh3(_Mesh):
    def __init__(self, mid, dims, ll, ur):
        super().__init__(mid, dims)
        self.lower_left, self.upper_right = ll, ur


def _sh(order, cosine):
    f = SphericalHarmonicsFilter((order + 1) ** 2)
    f.order, f.cosine = order, cosine
    return f


Z_MESH3 = (11, (1, 1, 80), (-90.0, -90.0, -80.0), (90.0, 90.0, 80.0))


def _raw_plane(rng, *, mom_sh=(2, 'particle'), p1_sh=(1, 'scatter'), lz=PL_MESH, surfaces=(1,),
               ids=(71, 72, 73), order=('mesh', 'energy', 'sh'), nz=80, zmesh=Z_MESH3):
    """The three plane tallies as OpenMC stores them (flat bins, first filter
    slowest, energy bins ascending; mean (bins, 1, scores)) and what
    plane_arrays must return (flips done here): moments [slice, group,
    bin], p1 [slice, to, from, bin], radial [slice, group]."""
    G = 8
    zm, lzm = _Mesh3(*zmesh), _Mesh3(*lz)
    nb = (mom_sh[0] + 1) ** 2
    mom = {v: rng.random((nz, G, nb, 2)) for v in ('mean', 'std_dev')}
    p1 = {v: rng.random((nz, G, G, 4)) for v in ('mean', 'std_dev')}      # [k, from asc, to asc, b]
    rad = {v: rng.random((len(surfaces), nz, G)) for v in ('mean', 'std_dev')}
    fl = {'mesh': MeshFilter(nz, zm), 'energy': EnergyFilter(G), 'sh': _sh(*mom_sh)}
    t_m = FakeTally(ids[0], PL_PREFIX + 'moments', ['flux', 'total'], [fl[k] for k in order],
                    mean=mom['mean'].reshape(-1, 1, 2), std=mom['std_dev'].reshape(-1, 1, 2))
    t_p = FakeTally(ids[1], PL_PREFIX + 'P1 scatter', ['nu-scatter'],
                    [MeshFilter(nz, zm), EnergyFilter(G), EnergyoutFilter(G), _sh(*p1_sh)],
                    mean=p1['mean'].reshape(-1, 1, 1), std=p1['std_dev'].reshape(-1, 1, 1),
                    estimator='analog')
    t_r = FakeTally(ids[2], PL_PREFIX + 'radial leakage', ['current'],
                    [SurfaceFilter(len(surfaces), bins=np.asarray(surfaces)),
                     MeshFilter(nz, lzm), EnergyFilter(G)],
                    mean=rad['mean'].reshape(-1, 1, 1), std=rad['std_dev'].reshape(-1, 1, 1),
                    estimator='analog')
    want = {}
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        want['PL/moments_flux' + suf] = mom[v][..., 0][:, ::-1, :]
        want['PL/moments_total' + suf] = mom[v][..., 1][:, ::-1, :]
        tf = np.empty_like(p1[v])
        for to in range(G):
            for fr in range(G):
                tf[:, to, fr] = p1[v][:, G - 1 - fr, G - 1 - to]
        want['PL/p1_scatter' + suf] = tf
        want['PL/radial_current' + suf] = rad[v][0][:, ::-1]
    return [t_m, t_p, t_r], want


def test_plane_arrays_orientation_and_order(fake_openmc):
    """plane_arrays on the raw tallies (P24, P25): every energy axis in
    msrnoise order, the P1 scatter as [slice, to, from, bin] (a pure
    downscatter 0 -> 1 in msrnoise order lands at [., 1, 0, .]), the radial
    current of surface 1 by slice and group; the filters, the SH order and
    cosine, both meshes and the surface are checked: order-1 moments, a
    'scatter' moments cosine, a 'particle' P1 cosine, LZ with the Z
    extents (id 16 or 11), surfaces [1, 2, 3] and a filter order changed
    are refused."""
    rng = np.random.default_rng(44)
    tl, want = _raw_plane(rng)
    sp = types.SimpleNamespace(tallies={t.id: t for t in tl})
    got = TM.plane_arrays(sp, 8)
    assert set(got) == set(want)
    for k in want:
        assert same(np.asarray(got[k], dtype=float), want[k]), k
    raw = np.zeros((80, 8, 8, 4))
    raw[:, 7, 6, 2] = 0.3                             # from the highest bin into the next lower
    tl[1].mean = raw.reshape(-1, 1, 1)
    down = TM.plane_arrays(sp, 8)['PL/p1_scatter']
    assert np.all(down[:, 1, 0, 2] == 0.3) and np.count_nonzero(down) == 80
    bad = {'order-1 moments': dict(mom_sh=(1, 'particle')),
           'moments cosine': dict(mom_sh=(2, 'scatter')),
           'P1 cosine': dict(p1_sh=(1, 'particle')),
           'LZ extents': dict(lz=(16,) + Z_MESH3[1:]), 'Z mesh': dict(lz=Z_MESH3),
           'surfaces': dict(surfaces=(1, 2, 3)), 'filter order': dict(order=('energy', 'mesh', 'sh'))}
    for name, kw in bad.items():
        tl, _ = _raw_plane(rng, **kw)
        with pytest.raises(ValueError):
            TM.plane_arrays(types.SimpleNamespace(tallies={t.id: t for t in tl}), 8)


def test_replica_arrays_with_plane_moments_on_fake_openmc(fake_openmc, monkeypatch, tmp_path):
    """replica_arrays of a run whose spec records plane_moments: the arrays
    of the same run without it, bitwise, plus the PL/ arrays of
    plane_arrays and PL/ref_total_rate, the Z 'total' MGXS's CASMO-8 rate
    in msrnoise order (E10 I2's reference); meta names the plane tally ids;
    a spec without plane_moments reads no plane tally (its libraries built
    as P3 builds them)."""
    rng = np.random.default_rng(45)
    libs, tallies, _ = _fake_replica_world(rng)
    tr = _pair(rng, (80, 8))
    libs['Z'].by_structure['CASMO-8']['total'].rxn_rate_tally = FakeTally(
        9, '', ['total'], [MeshFilter(80, _Mesh(11, (1, 1, 80))), EnergyFilter(8)],
        reshaped={v: tr[v][:, :, None, None] for v in tr})
    plane, pwant = _raw_plane(rng)
    sp = _fake_statepoint(rng, tallies + plane)
    fake_openmc.StatePoint = lambda path: sp
    calls = []

    def bl(g, spec_libs=None, **kw):
        calls.append(kw)
        return libs, {}, tallies + (plane if kw.get('plane_moments') else [])
    monkeypatch.setattr(TM, '_geometry', lambda d: 'geometry')
    monkeypatch.setattr(TM, 'build_libraries', bl)
    ids = {k: t.id for k, t in zip(PL_KEYS, plane)}
    spec1 = {'tallies': TM.describe_tallies(tallies + plane), 'budget': dict(PILOT),
             'plane_moments': {'tally_ids': ids}}
    spec0 = {'tallies': TM.describe_tallies(tallies + plane), 'budget': dict(PILOT)}
    run = {'dir': tmp_path, 'statepoint': tmp_path / 'statepoint.40.h5'}
    out1, meta1 = TM.replica_arrays(dict(run, spec=spec1))
    with pytest.raises(ValueError, match='rebuilt tallies'):
        TM.replica_arrays(dict(run, spec=spec0))      # the flag-free build has no plane tally
    assert calls[0] == {'plane_moments': True} and calls[1] == {}
    plane_keys = {k + s for k in PL_ARRAY_KEYS for s in ('', '_std')}
    assert plane_keys <= set(out1)
    for k, w in pwant.items():
        assert same(np.asarray(out1[k], dtype=float), w), k
    assert same(out1['PL/ref_total_rate'], tr['mean'][:, ::-1])
    assert same(out1['PL/ref_total_rate_std'], tr['std_dev'][:, ::-1])
    assert meta1['plane_moments'] == ids
    # without plane moments (a state point without plane tallies): the same
    # arrays but the PL/ ones, bitwise
    sp0 = _fake_statepoint(rng, tallies)
    sp0.entropy = sp.entropy
    fake_openmc.StatePoint = lambda path: sp0
    out0, meta0 = TM.replica_arrays(dict(run, spec={'tallies': TM.describe_tallies(tallies),
                                                    'budget': dict(PILOT)}))
    assert set(out1) - set(out0) == plane_keys and set(out0) <= set(out1)
    for k in out0:
        assert same(np.asarray(out0[k]), np.asarray(out1[k])), k
    assert 'plane_moments' not in meta0 and calls[-1] == {}


# ------------------------------------------------------------------ export and check (synthetic truth)

PL_IDS = dict(zip(PL_KEYS, (34, 35, 36)))
PL_SPEC_STUB = {'tally_ids': PL_IDS}
# the designed plane truth: per fine group the scale of J_z against the flux
# (the thermal groups far below the fast one, so another group's maximum
# would flag whole groups), J_z changing sign between slices 39 and 40 (|J|
# of slice 40 below 0.05 of its group's maximum, every lower slice
# negative), the replica noise of T_z (+ for the first seed, - for the
# second; 0.3 at the kept ends 21, 57 and at slice 33, where the se rule
# fires), and Sigma_tr,J < 0 at slice 30, fine group 7
PL_JSCALE = np.array([1.0, 0.8, 0.6, 0.5, 0.1, 0.1, 0.1, 0.03])
PL_NOISY = {21: 0.3, 33: 0.3, 57: 0.3}
PL_NEG = (30, 7)


def _plane_truth(rep: dict, seed: int) -> dict:
    """The PL/ arrays of a synthetic plane replica (as replica_arrays gives
    them) around the truth's own CASMO-8 Z arrays, E10 holding exactly:
    bin 0 of the moments the tracklength flux, of the 'total' moments the
    reference total rate sigma_t phi, of the P1 scatter the P0 nu-scatter
    rate [to, from]; J_z = s_g (exp(-(z / 50 cm)^2) + 0.05) tanh((z - 0.4 cm) /
    20 cm) (the same in both replicas); M20 from an Eddington factor
    0.30-0.37 (+- 0.002 by replica); bin 2 of the P1 scatter mu_bar R[g, h] J_h /
    phi_h (mu_bar 0.3 in-group, 0.05 down, 0.02 up); T_z = sigma_t J_z (1 +
    5 %) (1 +- the replica noise); L = 1e-4 phi (1 + 50 %) (1 +- 1 %) >= 0
    with exact zeros; every other bin random of the moment's size; _std 1 %. CE/leakage
    is set to L_ax + sum L (I4)."""
    fx = np.random.default_rng(777)
    sign = 1.0 if seed == SEEDS[0] else -1.0
    phi = np.asarray(rep['Z/CASMO-8/flux'], dtype=float)
    R, G = phi.shape
    zc = -80.0 + 2.0 * np.arange(R) + 1.0
    shape = np.exp(-(zc / 50.0) ** 2) + 0.05
    J = (shape * np.tanh((zc - 0.4) / 20.0))[:, None] * (PL_JSCALE * SPEC8)[None, :] * (
        1 + 0.02 * fx.random((R, G)))
    f = 0.30 + 0.07 * fx.random((R, G)) + 0.002 * sign
    mf = phi[..., None] * 0.3 * (2 * fx.random((R, G, 9)) - 1)
    mf[..., 0], mf[..., 2], mf[..., 6] = phi, J, phi * (3 * f - 1) / 2
    sig = np.asarray(rep['Z/CASMO-8/sigma_t'], dtype=float)
    nsr = np.asarray(rep['Z/CASMO-8/nu_scatter_rate'], dtype=float)
    mubar = np.full((G, G), 0.02)
    mubar[np.tril_indices(G, -1)] = 0.05
    np.fill_diagonal(mubar, 0.3)
    p1 = nsr[..., None] * 0.1 * (2 * fx.random((R, G, G, 4)) - 1)
    p1[..., 0] = nsr
    p1[..., 2] = mubar[None] * nsr * (J / phi)[:, None, :]
    noise = np.array([PL_NOISY.get(k, 1e-3) for k in range(R)])
    T = sig * J * (1 + 0.05 * fx.random((R, G))) * (1 + sign * noise[:, None])
    S1 = p1[..., 2].sum(axis=2)
    T[PL_NEG] = 0.5 * S1[PL_NEG]
    tot = sig * phi
    mt = tot[..., None] * 0.3 * (2 * fx.random((R, G, 9)) - 1)
    mt[..., 0], mt[..., 2] = tot, T
    L = 1e-4 * phi * (1 + 0.5 * fx.random((R, G))) * (1 + 0.01 * sign)
    L[:2, 7] = L[78:, 7] = 0.0
    out = {'PL/moments_flux': mf, 'PL/moments_total': mt, 'PL/p1_scatter': p1,
           'PL/radial_current': L, 'PL/ref_total_rate': tot}
    for k in list(out):
        out[k + '_std'] = 0.01 * np.abs(out[k])
    Jc = np.asarray(rep['Z/CASMO-8/axial_current'], dtype=float)
    out['CE/leakage'] = np.array([float(-Jc[0].sum() + Jc[-1].sum()) + float(L.sum()), 1e-4])
    return out


def _add_plane(rep, meta):
    rep.update(_plane_truth(rep, meta['seed']))
    meta['plane_moments'] = dict(PL_IDS)


def _plane_reps(seeds=SEEDS, extra=None):
    reps = []
    for s in seeds:
        rep, meta = truth(s)
        _add_plane(rep, meta)
        for fn in (extra or {}).get(s, ()):
            fn(rep, meta)
        reps.append(rep)
    return reps


def _plane_runs(world, seeds=SEEDS, plane=True, extra=None):
    for s in seeds:
        world.state['mutate'][s] = [_add_plane] + list((extra or {}).get(s, ()))
    return [_make_run(world.tmp, s, spec_over={'plane_moments': PL_SPEC_STUB} if plane else None)
            for s in seeds]


def own_plane_export(reps, seeds, k0, k1, zsets) -> dict:
    """plane/plane.npz as the card stores it, by this module's code: per
    structure '<s>__<name>' of PL_PER_STRUCTURE and PL_VARIANTS over the
    kept slices (D_set the 'z' set's D and D_std), per replica the raw
    CASMO-8 moments over the whole Z mesh, the kept slices' z edges."""
    kept = np.arange(k0, k1 + 1)
    fine = [own_plane_fine(r) for r in reps]
    out = {}
    for s in STRUCTS:
        p = own_plane_pool(fine, NEST[s], kept, zsets[s].D, zsets[s].D_std)
        out.update({f'{s}__{k}': p[k] for k in PL_PER_STRUCTURE + PL_VARIANTS})
    for seed, fr in zip(seeds, fine):
        out.update({f'replica_{int(seed)}__{k}': fr[k] for k in PL_MOMENTS})
    out['z_edges_cm'] = -80.0 + 2.0 * np.arange(k0, k1 + 2)
    return out


def _assert_plane_npz(got: dict, want: dict, tol=1e-14) -> None:
    assert set(got) == set(want) | {'metadata'}, sorted(set(got) ^ (set(want) | {'metadata'}))
    for k, w in want.items():
        g = got[k]
        if k.split('__')[-1].startswith('unresolved'):
            assert g.dtype == bool and np.array_equal(g, w), k
        else:
            assert _close_nan(g, w, tol), (k, rel(np.nan_to_num(g), np.nan_to_num(w)))


def test_export_and_check_with_plane_moments_on_the_synthetic_truth(world, monkeypatch):
    """G1 end to end: export of two synthetic plane replicas (CLI exit 0)
    writes plane/plane.npz, listed in the manifest and in export.json
    'plane_moments' (file, sha256, the spec's tally ids, k0, k1, seeds, the
    rules, the thresholds, the unresolved counts); every array equals this
    module's transcription within 1e-14 (the masks exactly); the metadata
    names each structure's 'z' set sha256; the design makes each criterion
    fire somewhere and not everywhere, and the mutant rules (another
    group's maximum, the signed J_z) give other masks; check (openmc and
    h5py unimportable, exit 0) has the verdict E1, E2, E3, E4, E6, E8, E10,
    every one true, E10 per replica equal to this module's I1-I5 and the
    plane.npz rebuild equal."""
    runs = _plane_runs(world)
    rc, out = _export(world, runs)
    assert rc == 0
    ex = json.loads((out / 'export.json').read_text())
    k0, k1 = ex['truncation']['z']['k0'], ex['truncation']['z']['k1']
    assert (k0, k1) == Z_KEPT
    pm = ex['plane_moments']
    assert pm['file'] == 'plane/plane.npz' and pm['sha256'] == sha256(out / 'plane' / 'plane.npz')
    assert pm['tally_ids'] == PL_IDS and (pm['k0'], pm['k1']) == (k0, k1)
    assert pm['seeds'] == list(SEEDS) and pm['n_replicas'] == 2
    assert pm['rules'] == TM.PLANE_RULES and pm['thresholds'] == {'j_frac': 0.05, 'rse_max': 0.05}
    man = json.loads((out / 'manifest.json').read_text())
    assert man['files_sha256']['plane/plane.npz'] == pm['sha256']
    for s in SEEDS:
        r = load_npz(out / f'replica_{s}.npz')
        assert {k.replace('/', '__') + x for k in PL_ARRAY_KEYS for x in ('', '_std')} <= set(r)
        assert ex['replicas'][SEEDS.index(s)]['meta']['plane_moments'] == PL_IDS
    reps = _plane_reps()
    zsets = {s: surrogate.read(out / f'surrogate_z_{s.lower()}') for s in STRUCTS}
    got = load_npz(out / 'plane' / 'plane.npz')
    want = own_plane_export(reps, SEEDS, k0, k1, zsets)
    _assert_plane_npz(got, want)
    meta = json.loads(str(got['metadata']))
    assert meta['z_set_sha256'] == {s: zsets[s].sha256 for s in STRUCTS}
    assert meta['z_set_sha256'] == {a['structure']: a['surrogate_sha256'] for a in ex['artifacts']
                                    if a['layout'] == 'z'}
    assert (meta['k0'], meta['k1'], meta['seeds'], meta['n_replicas']) == (k0, k1, list(SEEDS), 2)
    assert meta['rules'] == TM.PLANE_RULES and meta['per_replica'] == list(PL_MOMENTS)
    for s in STRUCTS:
        for c, key in (('unresolved', 'unresolved'), ('sigma_tr', 'unresolved_sigma_tr'),
                       ('J', 'unresolved_J'), ('se', 'unresolved_se')):
            n = want[f'{s}__{key}'].sum(axis=0).tolist()
            assert meta['unresolved_counts_per_group'][s][c] == n == pm[
                'unresolved_counts_per_group'][s][c], (s, c)
    # the design: every criterion fires and none everywhere; the kept ends
    # are unresolved (the interpolation's ends); the mutant rules differ
    u8 = {c: want[f'CASMO-8__unresolved_{c}'] for c in ('sigma_tr', 'J', 'se')}
    nk = k1 - k0 + 1
    assert u8['sigma_tr'].tolist() == [[(k + k0, g) == PL_NEG for g in range(8)]
                                       for k in range(nk)]
    assert all(u8['se'][k - k0].all() for k in PL_NOISY) and u8['se'].sum() == 8 * len(PL_NOISY)
    assert 0 < u8['J'].sum() < u8['J'].size and u8['J'][40 - k0].any()
    for s in STRUCTS:
        mask = want[f'{s}__unresolved']
        assert mask[0].all() and mask[-1].all() and not mask.all(axis=0).any()
        Jz = want[f'{s}__J_z']
        assert np.any(Jz < 0) and np.any(Jz > 0)
        all_max = np.abs(Jz) < PL_J_FRAC * np.abs(Jz).max()
        signed = Jz < PL_J_FRAC * np.abs(Jz).max(axis=0, keepdims=True)
        assert not np.array_equal(all_max, want[f'{s}__unresolved_J']), s
        assert not np.array_equal(signed, want[f'{s}__unresolved_J']), s
        assert rel(want[f'{s}__D_plane'], want[f'{s}__D_J']) > 1e-3     # the set's D there
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['pass'] is True
    assert sorted(rec['verdicts']) == sorted(VERDICT_E10) and all(rec['verdicts'].values())
    assert 'E10' in rec['verdict_rule']
    e10 = rec['results']['E10']
    assert e10['pass'] is True and e10['kept'] == [k0, k1] and e10['tolerances'] == E10_TOLS
    assert e10['reported']['plane_npz_rebuild_equal'] is True
    assert e10['reported']['plane_npz_rebuild_unequal'] == []
    for row, rep, s in zip(e10['replicas'], reps, SEEDS):
        mine = own_e10(rep, k0, k1)
        assert row['seed'] == s and row['pass'] is True
        assert row['I4']['L_ax'] == pytest.approx(mine['L_ax'], rel=1e-12)
        assert row['I4']['rel_to_L_global'] <= 1e-15 and mine['I4'] <= 1e-15
        assert max(row[k]['max'] for k in ('I1', 'I2', 'I3')) == 0.0
        assert row['I5']['L_min'] == 0.0


def _bump_i1(rep, meta):
    rep['PL/moments_flux'][40, 3, 0] *= 1 + 1e-8


def _bump_i4(rep, meta):
    rep['CE/leakage'][0] *= 1 + 1e-8


def _neg_l(rep, meta):
    L = rep['PL/radial_current']             # one bin of -1e-12, the sum kept (I5 alone)
    L[41, 2] += L[40, 2] + 1e-12
    L[40, 2] = -1e-12


@pytest.mark.parametrize('case,seed,fn,which', [
    ('I1 in the second replica', SEEDS[1], _bump_i1, 'I1'), ('I4', SEEDS[0], _bump_i4, 'I4'),
    ('I5', SEEDS[0], _neg_l, 'I5')])
def test_check_e10_fails_alone_with_exit_1(world, monkeypatch, case, seed, fn, which):
    """E10 on its own: a moments flux bin 0 off by 1e-8 in one slice of the
    SECOND replica (every replica is judged), L_global off by 1e-8 (I4), one
    radial bin of -1e-12 (I5): check exits 1 with E10 alone false and the
    other replica passing."""
    runs = _plane_runs(world, extra={seed: [fn]})
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 1 and rec['pass'] is False
    assert {k for k, v in rec['verdicts'].items() if not v} == {'E10'}
    assert sorted(rec['verdicts']) == sorted(VERDICT_E10)
    rows = {r['seed']: r for r in rec['results']['E10']['replicas']}
    assert rows[seed]['pass'] is False and rows[seed][which]['pass'] is False
    assert [k for k in ('I1', 'I2', 'I3', 'I4', 'I5') if not rows[seed][k]['pass']] == [which]
    other = [s for s in SEEDS if s != seed][0]
    assert rows[other]['pass'] is True


@pytest.mark.parametrize('first_plane', [True, False])
def test_export_refuses_plane_and_plane_free_replicas_together(world, capsys, first_plane):
    """Replicas of a plane spec and of a plane-free one in one export are
    refused (exit 2, 'plane_moments differs'), whichever comes first; no
    manifest is written."""
    a = _plane_runs(world, seeds=SEEDS[:1], plane=first_plane)
    b = _plane_runs(world, seeds=SEEDS[1:], plane=not first_plane)
    rc, out = _export(world, a + b)
    assert rc == 2 and 'plane_moments differs' in capsys.readouterr().err
    assert not (out / 'manifest.json').exists()


def test_export_one_plane_replica(world, monkeypatch):
    """n = 1 (P16): the se rule is not judged (no 'se' flag, D_J_std NaN),
    the arrays are this module's; check exits 0 with E10 true."""
    runs = _plane_runs(world, seeds=SEEDS[:1])
    rc, out = _export(world, runs)
    assert rc == 0
    ex = json.loads((out / 'export.json').read_text())
    k0, k1 = ex['truncation']['z']['k0'], ex['truncation']['z']['k1']
    got = load_npz(out / 'plane' / 'plane.npz')
    zsets = {s: surrogate.read(out / f'surrogate_z_{s.lower()}') for s in STRUCTS}
    _assert_plane_npz(got, own_plane_export(_plane_reps(SEEDS[:1]), SEEDS[:1], k0, k1, zsets))
    for s in STRUCTS:
        assert not got[f'{s}__unresolved_se'].any() and np.all(np.isnan(got[f'{s}__D_J_std']))
        assert got[f'{s}__unresolved'].any()
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['verdicts'] == {k: True for k in VERDICT_E10}


def test_check_of_a_plane_free_export_keeps_its_verdict_keys(world, monkeypatch):
    """An export without plane moments gains no key: no plane/ directory,
    no export.json 'plane_moments', and check's verdict is exactly E1, E2,
    E3, E4, E6, E8 with no E10 result (P23)."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0 and not (out / 'plane').exists()
    assert 'plane_moments' not in json.loads((out / 'export.json').read_text())
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and list(rec['verdicts']) == list(VERDICT) and 'E10' not in rec['results']
    assert 'E10' not in rec['verdict_rule']


# ------------------------------------------------------------------ generate with openmc (owl)

_P3_REL = Path('wp2_surrogate') / '2026-10-20' / 'p3'
_P4C1_REL = Path('wp2_surrogate') / '2026-10-23' / 'p4c1-implementer'
_P3BV_REL = Path('wp2_surrogate') / '2026-10-19' / 'p3b-verifier'
P3_INPUT_SHA256 = {'settings.xml': '420f7282', 'tallies.xml': '6234c947'}      # card G2
B0_BUDGET = {'seed': 2101, 'particles': 50000, 'batches': 150, 'inactive': 50}
# what a spec of the same inputs may differ in (card G2: "but for the tool
# record, time, host and phase"; the deck directory is a path of the tree
# that ran generate)
SPEC_VOLATILE = ('tool_record', 'generated', 'host', 'phase', 'deck_dir')


def _rec_dir(rel: Path, files) -> Path | None:
    base = _runs_root()
    if base is None:
        return None
    d = base / rel
    return d if all(readable_file(d / f) for f in files) else None


def _tallies_xml(path: Path) -> dict:
    """The plane part of a tallies.xml written by openmc: the LZ mesh, the
    spherical-harmonics and surface filters, the three plane tallies."""
    root = ET.parse(path).getroot()
    meshes = {m.get('id'): m for m in root.iter('mesh')}
    filters = {f.get('id'): f for f in root.iter('filter')}
    every = list(root.iter('tally'))
    tallies = {t.get('name'): t for t in every if t.get('name')}
    return {'meshes': meshes, 'filters': filters, 'tallies': tallies, 'n': len(every)}


@needs_openmc
def test_generate_on_the_triga_deck_with_plane_moments(tmp_path):
    """G2's last item with openmc (owl; about 25 s): generate of the pilot
    budget on the in-tree deck without and with --plane-moments:
    settings.xml byte-identical (card A7's 6dd1e6e3...); the flag-free
    tallies.xml is A7's 6234c947... and the spec has no 'plane_moments';
    with the flag the spec's table equals the flag-free one on the 33 old
    ids and the three plane tallies take ids above them; tallies.xml (as
    openmc writes it) holds mesh 16 over [-91, 91]^2 x [-80, 80] with 80
    slices, the SH filters (order 2 'particle', order 1 'scatter'), the
    surface filter of surface 1, the moments tracklength and the P1 scatter
    analog. Where the implementer's P4c1 pilot is readable, its generated
    inputs and tally table are these (its generate ran an uncommitted tool,
    c90b69de...; the committed tool makes the same inputs)."""
    a, b = tmp_path / 'off', tmp_path / 'on'
    TM.generate(TRIGA, a, 2001, 20000, 40, 20, phase='P4c1')
    TM.generate(TRIGA, b, 2001, 20000, 40, 20, phase='P4c1', plane_moments=True)
    s0, s1 = (json.loads((d / 'mgxs_spec.json').read_text()) for d in (a, b))
    assert sha256(a / 'settings.xml') == sha256(b / 'settings.xml')
    assert sha256(a / 'settings.xml').startswith(A7_PREFIX['settings.xml'])
    assert sha256(a / 'tallies.xml').startswith(A7_PREFIX['tallies.xml'])
    assert 'plane_moments' not in s0 and s0['n_tallies'] == 33 and s1['n_tallies'] == 36
    assert {k: s1['tallies'][k] for k in s0['tallies']} == s0['tallies']
    ids = s1['plane_moments']['tally_ids']
    assert set(ids) == set(PL_KEYS) and min(ids.values()) > max(int(k) for k in s0['tallies'])
    assert sorted(ids.values()) == [ids[k] for k in PL_KEYS]
    assert s1['plane_moments'] == TM.plane_spec(s1['tallies'])
    x = _tallies_xml(b / 'tallies.xml')
    assert x['n'] == 36 == _tallies_xml(a / 'tallies.xml')['n'] + 3
    lz = x['meshes']['16']
    assert lz.findtext('dimension').split() == ['1', '1', '80']
    assert [float(v) for v in lz.findtext('lower_left').split()] == [-91.0, -91.0, -80.0]
    assert [float(v) for v in lz.findtext('upper_right').split()] == [91.0, 91.0, 80.0]

    def flt(t):
        return [x['filters'][i] for i in t.findtext('filters').split()]
    mom, p1, rad = (x['tallies'][PL_PREFIX + k] for k in PL_KEYS)
    assert [f.get('type') for f in flt(mom)] == ['mesh', 'energy', 'sphericalharmonics']
    assert (flt(mom)[2].findtext('order'), flt(mom)[2].get('cosine')) == ('2', 'particle')
    assert mom.findtext('estimator') == 'tracklength' and mom.findtext('scores').split() == [
        'flux', 'total']
    assert [f.get('type') for f in flt(p1)] == ['mesh', 'energy', 'energyout', 'sphericalharmonics']
    assert (flt(p1)[3].findtext('order'), flt(p1)[3].get('cosine')) == ('1', 'scatter')
    assert p1.findtext('estimator') == 'analog' and p1.findtext('scores').split() == ['nu-scatter']
    assert [f.get('type') for f in flt(rad)] == ['surface', 'mesh', 'energy']
    assert flt(rad)[0].findtext('bins').split() == ['1'] and flt(rad)[1].findtext('bins') == '16'
    assert flt(mom)[0].findtext('bins') == flt(p1)[0].findtext('bins') == '11'
    assert rad.findtext('scores').split() == ['current']
    d = _rec_dir(_P4C1_REL, ('gen/run_seed2001/mgxs_spec.json', 'gen/run_seed2001/tallies.xml',
                             'gen/run_seed2001/settings.xml'))
    if d is not None:
        g = d / 'gen' / 'run_seed2001'
        pil = json.loads((g / 'mgxs_spec.json').read_text())
        assert pil['inputs_sha256'] == s1['inputs_sha256']
        assert pil['tallies'] == s1['tallies'] and pil['plane_moments'] == s1['plane_moments']
        assert {k: v for k, v in pil.items() if k not in SPEC_VOLATILE} == {
            k: v for k, v in s1.items() if k not in SPEC_VOLATILE}


@needs_openmc
def test_g2_flag_free_generate_is_p3s_gen(tmp_path):
    """G2's first item (owl, openmc, the P3 record readable; about 12 s):
    generate without the flag for seed 2101 and budget B0 writes
    settings.xml and tallies.xml byte-identical to p3/gen/run_2101/
    (420f7282..., 6234c947...), geometry.xml and materials.xml too, and a
    spec equal to P3's but for the tool record, time, host, phase and the
    deck directory's path."""
    d = _rec_dir(_P3_REL, [f'gen/run_2101/{n}' for n in RUN_INPUTS + ('mgxs_spec.json',)])
    if d is None:
        pytest.skip('the P3 record (00runs/wp2_surrogate/2026-10-20/p3/gen/run_2101) is absent or '
                    'unreadable')
    g = d / 'gen' / 'run_2101'
    out = tmp_path / 'run'
    TM.generate(TRIGA, out, B0_BUDGET['seed'], B0_BUDGET['particles'], B0_BUDGET['batches'],
                B0_BUDGET['inactive'], phase='P4c1')
    for n in RUN_INPUTS:
        assert sha256(out / n) == sha256(g / n), n
    for n, pre in P3_INPUT_SHA256.items():
        assert sha256(out / n).startswith(pre), n
    mine, p3 = (json.loads((x / 'mgxs_spec.json').read_text()) for x in (out, g))
    assert set(mine) == set(p3)
    assert sorted(k for k in mine if mine[k] != p3[k]) == sorted(
        k for k in SPEC_VOLATILE if mine[k] != p3[k])
    assert p3['phase'] == 'P3' and mine['phase'] == 'P4c1'


# ------------------------------------------------------------------ the implementer's P4c1 pilot (opt-in)
#
# 00runs/wp2_surrogate/2026-10-23/p4c1-implementer (history beside the
# verifier's pilot of record): the run directory synced back, its export
# and check on owl, the redacted cluster build record; G5's reference is the
# P3b pilot of record 00runs/wp2_surrogate/2026-10-19/p3b-verifier. Read
# only, every listed file intact before and after; skipped when absent or
# unreadable (path_probe). Its readings/ are the implementer's evidence and
# are not read here.

_P4C1_FILES = ('export/manifest.json', 'export/export.json', 'export/plane/plane.npz',
               'export/replica_2001.npz', 'check/manifest.json', 'check/check.json',
               'back/run_seed2001/mgxs_run.json', 'back/run_seed2001/run_info.json',
               'back/run_seed2001/run_stdout.log', 'back/run_seed2001/mgxs_spec.json',
               'back/run_seed2001/statepoint.40.h5', 'build_record_necluster/build_record.json')
_P3BV_FILES = ('export/manifest.json', 'export/replica_2001.npz', 'export/export.json',
               'back/run_seed2001/statepoint.40.h5', 'back/run_seed2001/mgxs_spec.json',
               'check/check.json')
P4C1_TOOL_SHA256 = '12a53729dcdab05e3e21d6b540bd4a3141d797fa11e8136eb5e05e0b69d592b4'   # 0316df3
P4C1_COMMIT = '0316df3ff2ca2b2093ccbcdfb77027e9574c93f3'
P4C1_RUN_TOOL_SHA256 = 'c90b69de62f04f3376f389b647edee663a3b59b7d966cd8bedcb37f73edaa28e'
RUN_DIR_MAX = 40e6


def _p4c1_dir(base: Path | None) -> Path | None:
    if base is None:
        return None
    d = base / _P4C1_REL
    return d if all(readable_file(d / f) for f in _P4C1_FILES) else None


def test_p4c1_pilot_record_reads_as_absent_when_unreadable(tmp_path, request):
    """The CI rule on the P4c1 pilot path: a record laid out like the pilot
    is found; behind a directory the user cannot list or traverse, with a
    file it cannot read, or with a file missing it is None, without an
    error."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root traverses every directory')
    base = tmp_path / 'runs'
    d = base / _P4C1_REL
    for f in _P4C1_FILES:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text('{}')
    assert _p4c1_dir(None) is None and _p4c1_dir(base) == d
    cases = [(d, 0o600), (d, 0o000), (d / 'export' / 'plane', 0o000)] + [
        (d / f, 0o000) for f in _P4C1_FILES]
    for path, mode in _chmod_cases(cases, request):
        assert _p4c1_dir(base) is None, (path.name, oct(mode))
    assert _p4c1_dir(base) == d
    (d / _P4C1_FILES[2]).unlink()
    assert _p4c1_dir(base) is None


@pytest.fixture(scope='module')
def p4c1():
    d = _p4c1_dir(_runs_root())
    if d is None:
        pytest.skip('the P4c1 pilot (00runs/wp2_surrogate/2026-10-23/p4c1-implementer) is '
                    'absent or unreadable')
    for x in ('export', 'check'):
        _intact(d / x)
    r = {'dir': d, 'export': d / 'export', 'check': d / 'check', 'run': d / 'back' / 'run_seed2001',
         'br': d / 'build_record_necluster' / 'build_record.json'}
    r['ex'] = json.loads((r['export'] / 'export.json').read_text())
    r['chk'] = json.loads((r['check'] / 'check.json').read_text())
    r['rec'] = json.loads((r['run'] / 'mgxs_run.json').read_text())
    r['info'] = json.loads((r['run'] / 'run_info.json').read_text())
    r['spec'] = json.loads((r['run'] / 'mgxs_spec.json').read_text())
    yield r
    for x in ('export', 'check'):
        _intact(d / x)


@pytest.fixture(scope='module')
def p3bv():
    base = _runs_root()
    d = None if base is None else base / _P3BV_REL
    if d is None or not all(readable_file(d / f) for f in _P3BV_FILES):
        pytest.skip('the P3b pilot of record (00runs/wp2_surrogate/2026-10-19/p3b-verifier) is '
                    'absent or unreadable')
    _intact(d / 'export')
    return {'dir': d, 'export': d / 'export', 'run': d / 'back' / 'run_seed2001',
            'chk': json.loads((d / 'check' / 'check.json').read_text())}


def test_p4c1_pilot_run_records_g3(p4c1):
    """G3 (B7's items with --phase P4c1, no transport): mgxs_run.json and
    run_info.json name the worker label (host_identity's, host_match), not
    owl or tnas, in every preflight poll too; build necluster with tfm_c's
    label, the necluster pins passing, phase P4c1, 12 threads, niceness 10,
    the cluster preflight clear; the spec records plane_moments (the
    plane_spec of its table, ids above the 33 P3 tallies) and its inputs
    equal both records'; peak RSS <= 8e9 B (E8) and the run directory <= 40
    MB; no home path in the synced text files and no absolute path in the
    JSON records (P3's scan); the run's tool is P4C1_RUN_TOOL_SHA256 (the
    generate and run ran an uncommitted copy; test_generate_on_the_triga_deck_with_plane_moments
    shows its inputs are the committed tool's)."""
    rec, info, spec = p4c1['rec'], p4c1['info'], p4c1['spec']
    host = rec['host']
    assert host == info['host'] == rec['host_identity']['label'] and host not in ('owl', 'tnas')
    assert re.fullmatch(r'necluster worker \d+', host) and rec['host_identity']['host_match'] is True
    assert all(p['host'] == host for p in rec['preflight']['polls'])
    assert rec['build'] == 'necluster' == rec['pins']['build']
    assert rec['build_label'] == _tfm_c_consts()['NECLUSTER_BUILD_LABEL']
    assert rec['pins']['pass'] is True and rec['pins']['got'] == dict(TM.NECLUSTER_PINS)
    assert rec['phase'] == spec['phase'] == 'P4c1' and rec['error'] is None
    assert rec['OMP_NUM_THREADS'] == info['OMP_NUM_THREADS'] == '12' and rec['niceness'] == 10
    pf = rec['preflight']
    assert pf['build'] == 'necluster' and pf['pass'] is True and pf['load1'] <= CLUSTER_LOAD_MAX
    assert spec['inputs_sha256'] == rec['inputs_sha256'] == info['inputs_sha256']
    assert spec['plane_moments'] == TM.plane_spec(spec['tallies']) and spec['n_tallies'] == 36
    assert spec['plane_moments']['n_old_tallies'] == 33
    assert spec['inputs_sha256']['settings.xml'].startswith(A7_PREFIX['settings.xml'])
    assert spec['budget'] == {'seed': 2001, 'particles': 20000, 'batches': 40, 'inactive': 20}
    assert 0 < rec['peak_rss_children_bytes'] <= E8_LIMIT
    size = sum(p.stat().st_size for p in p4c1['run'].iterdir() if p.is_file())
    assert size <= RUN_DIR_MAX, size
    assert rec['run_info_sha256'] == sha256(p4c1['run'] / 'run_info.json')
    for n in SITE_FILES:
        assert not re.search(r'/(home|Users|root)/', (p4c1['run'] / n).read_text()), n
    for n, r in (('mgxs_run.json', rec), ('run_info.json', info)):
        assert [x for x in _json_strings(r) if x.startswith('/')] == [], n
    assert rec['run_dir'] == info['run_dir'] == 'run_seed2001'
    assert rec['tool_record']['sha256'] == spec['tool_record']['sha256'] == P4C1_RUN_TOOL_SHA256
    assert sha256(p4c1['br']) == TM.NECLUSTER_BUILD_RECORD_SHA256


def test_p4c1_pilot_check_g3(p4c1, tmp_path, monkeypatch, capsys):
    """G3's check: the record's verdict is E1, E2, E3, E4, E6, E8, E10, every
    one true, phase P4c1, made by the committed tool (0316df3's); check of
    the pilot's export by the running tool (openmc and h5py unimportable)
    exits 0 with the record's results and verdicts; the export's
    plane_moments names the spec's tally ids and plane.npz by its sha256."""
    chk, ex = p4c1['chk'], p4c1['ex']
    assert sorted(chk['verdicts']) == sorted(VERDICT_E10) and all(chk['verdicts'].values())
    assert chk['phase'] == ex['phase'] == 'P4c1' and chk['pass'] is True
    assert chk['tool_record']['sha256'] == ex['tool_record']['sha256'] == P4C1_TOOL_SHA256
    assert ex['plane_moments']['tally_ids'] == p4c1['spec']['plane_moments']['tally_ids']
    assert ex['plane_moments']['sha256'] == sha256(p4c1['export'] / 'plane' / 'plane.npz')
    rc, rec = _check(p4c1['export'], tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 0
    assert rec['results'] == chk['results'] and rec['verdicts'] == chk['verdicts']
    capsys.readouterr()


def own_raw_plane(sp, nz: int = 80, surface: int = 1) -> dict:
    """The plane tallies of a raw state point (this module's h5py reader),
    msrnoise order: PL/moments_flux and PL/moments_total [slice, group,
    bin], PL/p1_scatter [slice, to, from, bin], PL/radial_current [slice,
    group]; the filters, meshes, SH orders and cosines, surface and
    estimators asserted as the card states them."""
    def find(name):
        hits = [t for t in sp.tallies if t['name'] == name]
        assert len(hits) == 1, name
        return hits[0]
    out = {}
    m = find(PL_PREFIX + 'moments')
    f = m['filters']
    assert [x['type'] for x in f] == ['mesh', 'energy', 'sphericalharmonics']
    assert f[0]['mesh'] == 11 and (f[2]['order'], f[2]['cosine']) == (2, 'particle')
    assert m['estimator'] == 'tracklength'
    for s, key in (('flux', 'PL/moments_flux'), ('total', 'PL/moments_total')):
        out[key] = m['mean'][:, m['scores'].index(s)].reshape(nz, 8, 9)[:, ::-1, :]
    p = find(PL_PREFIX + 'P1 scatter')
    f = p['filters']
    assert [x['type'] for x in f] == ['mesh', 'energy', 'energyout', 'sphericalharmonics']
    assert f[0]['mesh'] == 11 and (f[3]['order'], f[3]['cosine']) == (1, 'scatter')
    assert p['estimator'] == 'analog' and p['scores'] == ['nu-scatter']
    raw = p['mean'][:, 0].reshape(nz, 8, 8, 4)[:, ::-1, ::-1, :]       # [k, from, to, b]
    out['PL/p1_scatter'] = np.swapaxes(raw, 1, 2)
    r = find(PL_PREFIX + 'radial leakage')
    f = r['filters']
    assert [x['type'] for x in f] == ['surface', 'mesh', 'energy']
    assert list(np.asarray(f[0]['bins']).ravel()) == [surface] and f[1]['mesh'] == 16
    assert r['scores'] == ['current']
    out['PL/radial_current'] = r['mean'][:, 0].reshape(1, nz, 8)[0][:, ::-1]
    return out


@pytest.fixture(scope='module')
def p4c1_raw(p4c1):
    if not HAVE_H5PY:
        pytest.skip('h5py is not importable')
    sp = RawSP(p4c1['run'] / 'statepoint.40.h5')
    lay = own_raw_layout(sp, 11, 80)
    rep = own_raw_plane(sp)
    rep.update({'Z/CASMO-8/flux': lay['phi'], 'PL/ref_total_rate': lay['total'],
                'Z/CASMO-8/nu_scatter_rate': lay['scat_rate'],
                'Z/CASMO-8/axial_current': own_raw_current(sp),
                'CE/leakage': np.array(sp.leakage)})
    return {'sp': sp, 'rep': rep, 'lay': lay}


def test_p4c1_pilot_e10_from_the_raw_state_point(p4c1, p4c1_raw):
    """G4 on the pilot, from the raw state point (h5py, this module's
    reader, not the tool): I1 (moments flux bin 0 against the Z tracklength
    flux), I2 (total bin 0 against the Z total rate) and I3 (P1 scatter bin 0
    against the analog P0 nu-scatter rate) are at roundoff, <= 1e-13 (the
    tolerances are 1e-10); I4 |sum L - (L_global - L_ax)| <= 1e-13 L_global
    (tolerance 1e-9), L_ax from the mesh-surface currents at the Z end
    faces; I5: L >= 0 in all 640 bins (exact zeros occur) and M00 > 0 on the
    kept slices; the check record's E10 values agree (I4's numbers within
    1e-9 relative)."""
    rep = p4c1_raw['rep']
    tz = p4c1['ex']['truncation']['z']
    k0, k1 = tz['k0'], tz['k1']
    mine = own_e10(rep, k0, k1)
    assert max(mine[k] for k in ('I1', 'I2', 'I3')) <= 1e-13, mine
    assert mine['I4'] <= 1e-13 and mine['I5'] is True
    L = rep['PL/radial_current']
    assert L.shape == (80, 8) and np.all(L >= 0) and np.any(L == 0)
    row = p4c1['chk']['results']['E10']['replicas'][0]
    assert row['seed'] == 2001 and row['pass'] is True and row['I5']['kept'] == [k0, k1]
    assert max(row[k]['max'] for k in ('I1', 'I2', 'I3')) <= 1e-13
    assert row['I4']['L_ax'] == pytest.approx(mine['L_ax'], rel=1e-9)
    assert row['I4']['L_global'] == pytest.approx(float(rep['CE/leakage'][0]), rel=1e-12)
    assert row['I4']['sum_L'] == pytest.approx(float(L.sum()), rel=1e-12)
    assert row['I4']['rel_to_L_global'] <= 1e-13
    assert row['I5']['L_min'] == float(L.min()) and row['I5']['n_L_negative'] == 0
    # the radial leakage is the larger share of the global leakage
    assert 0.9 < float(L.sum()) / float(rep['CE/leakage'][0]) < 1.0


def test_p4c1_pilot_plane_npz_from_the_raw_state_point(p4c1, p4c1_raw):
    """G1 on real data: plane/plane.npz of the pilot export equals this
    module's derivation from the raw state point (the moments read by h5py,
    S1 by an explicit loop, the condensation, the ratios, the unresolved
    rule with n = 1, D_plane from the export's 'z' sets) within 1e-12, the
    masks exactly; the unresolved counts of export.json are the masks'; no
    J criterion decision lies within 1e-3 (relative) of its threshold and
    no resolved Sigma_tr,J within 1e-3 of 0, so no decision turns on
    rounding (the closest J quotient on this pilot is 3.0 % from 0.05 in
    CASMO-8, 3.7 % in CASMO-4, 13.5 % in CASMO-2)."""
    got = load_npz(p4c1['export'] / 'plane' / 'plane.npz')
    tz = p4c1['ex']['truncation']['z']
    k0, k1 = tz['k0'], tz['k1']
    zsets = {s: surrogate.read(p4c1['export'] / f'surrogate_z_{s.lower()}') for s in STRUCTS}
    want = own_plane_export([p4c1_raw['rep']], [2001], k0, k1, zsets)
    _assert_plane_npz(got, want, tol=1e-12)
    pm = p4c1['ex']['plane_moments']
    for s in STRUCTS:
        assert pm['unresolved_counts_per_group'][s]['unresolved'] == want[
            f'{s}__unresolved'].sum(axis=0).tolist()
        Jz = want[f'{s}__J_z']
        q = np.abs(Jz) / np.abs(Jz).max(axis=0, keepdims=True)
        assert np.all(np.abs(q - PL_J_FRAC) > 1e-3 * PL_J_FRAC), s
        tr = want[f'{s}__Sigma_tr_J']
        ok = ~want[f'{s}__unresolved']
        assert np.all(np.abs(tr) > 1e-3 * np.abs(tr).max()), s
        assert np.all(tr[ok] > 0) and np.all(np.isfinite(want[f'{s}__D_plane']))


def _source_bank_sha256(path: Path) -> str:
    import h5py
    with h5py.File(path, 'r') as f:
        return hashlib.sha256(np.ascontiguousarray(f['source_bank'][()]).tobytes()).hexdigest()


@needs_h5py
def test_p4c1_pilot_same_histories_g5(p4c1, p3bv):
    """G5 against the P3b pilot of record (seed 2001, byte-equal settings
    and deck): the final source banks' sha256 are equal (PF5's method), k
    combined agrees within 1e-11 relative, and every mean array of
    replica_2001.npz (the 33 P3 tallies' arrays; the pilot adds only the
    PL/ arrays) agrees within 1e-9 relative (abs-max); their standard
    deviations are reported in the test author's report."""
    a, b = p4c1['run'] / 'statepoint.40.h5', p3bv['run'] / 'statepoint.40.h5'
    sa = json.loads((p3bv['run'] / 'mgxs_spec.json').read_text())
    assert p4c1['spec']['inputs_sha256']['settings.xml'] == sa['inputs_sha256']['settings.xml']
    for n in ('geometry.xml', 'materials.xml'):
        assert p4c1['spec']['inputs_sha256'][n] == sa['inputs_sha256'][n]
    assert _source_bank_sha256(a) == _source_bank_sha256(b)
    ka, kb = RawSP(a).k_combined, RawSP(b).k_combined
    assert abs(ka[0] - kb[0]) <= 1e-11 * abs(kb[0])
    ra, rb = load_npz(p4c1['export'] / 'replica_2001.npz'), load_npz(p3bv['export'] / 'replica_2001.npz')
    plane = {k for k in ra if k.startswith('PL__')}
    assert plane == {k.replace('/', '__') + x for k in PL_ARRAY_KEYS for x in ('', '_std')}
    assert set(ra) - plane == set(rb)
    worst = (0.0, None)
    for k in sorted(rb):
        if k.endswith('_std'):
            continue
        a, b = np.asarray(ra[k], dtype=float), np.asarray(rb[k], dtype=float)
        assert a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)), k
        ok = np.isfinite(b)
        assert np.array_equal(a[~ok], b[~ok], equal_nan=True), k
        worst = max(worst, (rel(a[ok], b[ok]) if ok.any() else 0.0, k))
    assert worst[0] <= 1e-9, worst


def _cost(sp_path: Path):
    return own_e7_prime(20000, 40, 20, RawSP(sp_path).runtime, E7P_B0)


@needs_h5py
def test_p4c1_pilot_cost_g6(p4c1, p3bv):
    """G6 (E7c's method): r_act^c of both pilots from their state points'
    runtimes; rho = r_act^c(P3b pilot) / r_act^c(P4c1 pilot) is reported
    (the card predicts 1.0-1.3) and the entry t_rep^c <= 9000 s holds for
    the P4c1 pilot, as its check record says (t_rep^c and r_act^c equal
    within 1e-12)."""
    _, r3, _, _, _ = _cost(p3bv['run'] / 'statepoint.40.h5')
    _, r4, _, _, one = _cost(p4c1['run'] / 'statepoint.40.h5')
    rho = float(r3 / r4)
    assert 0.5 < rho < 3.0, rho                   # reported; sanity only
    assert one <= 9000
    x = p4c1['chk']['results']['E7_prime']['E7c']['replicas'][0]
    assert x['r_act_per_s'] == pytest.approx(float(r4), rel=1e-12)
    assert x['t_rep_s'] == pytest.approx(float(one), rel=1e-12)
    assert x['entry_holds'] is True


@needs_h5py
def test_p4c1_pilot_bin_2_is_the_axial_current(p4c1, p4c1_raw):
    """The bin layout on real data (G7's reading, not its prediction): J_z /
    dz of a slice (the 'flux' bin 2 of the moments) against the mean of the
    net currents on its two faces (the Z mesh-surface tally, an independent
    analog estimate) per CASMO-8 group over the kept slices, as a fraction
    of max|J_CE|: bin 2 within 0.25 (observed 0.025-0.115), bins 1 and 3
    (-Omega_y, -Omega_x) at least 0.5 off (observed 0.94-1.08): the
    transverse moments do not vanish on this deck; the Eddington factor f =
    (2 M20 + M00) / (3 M00) lies in (0, 1) on every kept slice and group
    (observed 0.31-0.51), and bin 6 / bin 0 alone does not (negative
    there)."""
    rep = p4c1_raw['rep']
    tz = p4c1['ex']['truncation']['z']
    kept = np.arange(tz['k0'], tz['k1'] + 1)
    mf = rep['PL/moments_flux']
    Jf = rep['Z/CASMO-8/axial_current']
    face = 0.5 * (Jf[:-1] + Jf[1:])
    for g in range(8):
        scale = float(np.abs(Jf[kept[0]:kept[-1] + 2, g]).max())
        dev = {b: float(np.abs(mf[kept, g, b] / DZ - face[kept, g]).max()) / scale
               for b in (1, 2, 3)}
        assert dev[2] <= 0.25 and min(dev[1], dev[3]) >= 0.5, (g, dev)
    f = (2 * mf[kept, :, 6] + mf[kept, :, 0]) / (3 * mf[kept, :, 0])
    assert np.all((f > 0) & (f < 1)), (f.min(), f.max())
    assert np.any(mf[kept, :, 6] / mf[kept, :, 0] < 0)


DZ = 2.0


# ------------------------------------------------------------------ opt-in: G2's exports again

FULL_P4C1 = os.environ.get('MSRNOISE_WP2_P4C1_FULL') == '1'
full_p4c1 = pytest.mark.skipif(not FULL_P4C1, reason='MSRNOISE_WP2_P4C1_FULL=1: export the P3 '
                               'record and the P4c1 pilot again (openmc, h5py; minutes)')
# what an export.json or check.json of the same state points may differ in:
# the tool record and times (card G2), and the msrnoise record (the
# msrnoise files and surrogate.py's sha256 of the tree that exported),
# the export host, the checked export's path and its manifest's sha256
EXPORT_VOLATILE = ('tool_record', 'written', 'msrnoise', 'export_host')
CHECK_VOLATILE = ('tool_record', 'written', 'msrnoise', 'export_dir', 'export_manifest_sha256',
                  'host')


@full_p4c1
@needs_openmc
@needs_h5py
def _hashes(d: Path) -> dict:
    return json.loads((d / 'manifest.json').read_text())['files_sha256']


def _is_label_dependent(name: str) -> bool:
    """A listed file whose bytes hold the D-label provenance strings of the
    fix e149ea6 (or hash them): the surrogate artifacts and plane.npz (its
    metadata names the 'z' sets' sha256), and export.json."""
    return name.startswith('surrogate_') or name in ('plane/plane.npz', 'export.json')


def _export_both(tmp_path, monkeypatch, runs, br, phase):
    """The running tool's export and a097df4's of the same state points
    (necluster build): returns (new export dir, base export dir, base tool)."""
    old = _p6a_base_tool(tmp_path, monkeypatch)
    outs = {}
    for name, tm in (('base', old), ('new', TM)):
        outs[name] = tmp_path / f'export_{name}'
        assert tm.main(['export', '--run-dir', *map(str, runs), '--out-dir', str(outs[name]),
                        '--build-record', str(br), '--build', 'necluster', '--phase', phase]) == 0
    return outs['new'], outs['base'], old


@full_p4c1
@needs_openmc
def test_g2_export_of_the_p3_record_is_byte_identical(tmp_path, monkeypatch, capsys):
    """G2's second item (MSRNOISE_WP2_P4C1_FULL=1; owl, minutes), retargeted
    at P6a (its intent kept: the running tool exports P3's state points as
    the record does; the owner's reading of 2026-11-10: judged against the
    base tool, a097df4, because the D-label fix e149ea6 changed the
    provenance strings and the hashes that follow in the artifacts of
    p3/export_record): export --build necluster of P3's five
    back/run_210x with the running tool and with a097df4's tool gives every
    listed file byte-identical but export.json (all five replica npz, the
    variants, the CE reference, the artifacts and their manifests); against
    p3/export_record every listed file but the label-dependent ones (the
    six artifacts and export.json) is still byte-identical; export.json
    equal to the base tool's but for EXPORT_VOLATILE, no 'plane_moments' and no
    'deck_profile' key; check (exit 0) of each export by its own tool is
    deep-equal but for CHECK_VOLATILE and E3's artifact hashes (which follow
    the label fix), and equal to p3/check_record/check.json in every
    verdict."""
    base = _runs_root()
    d = None if base is None else base / _P3_REL
    if d is None or not readable_file(d / 'export_record' / 'manifest.json'):
        pytest.skip('the P3 record is absent or unreadable')
    runs = [d / 'back' / f'run_{s}' for s in range(2101, 2106)]
    out, bout, old = _export_both(tmp_path, monkeypatch, runs,
                                  d / 'build_record_necluster' / 'build_record.json', 'P3')
    man, bman, rec_man = _hashes(out), _hashes(bout), _hashes(d / 'export_record')
    assert set(man) == set(bman) == set(rec_man)
    assert sorted(n for n in man if n != 'export.json' and man[n] != bman[n]) == []
    assert sorted(n for n in man if not _is_label_dependent(n) and man[n] != rec_man[n]) == []
    e0, e1 = (json.loads((x / 'export.json').read_text()) for x in (bout, out))
    assert set(e0) == set(e1) and 'plane_moments' not in e1 and 'deck_profile' not in e1
    assert sorted(k for k in e1 if e1[k] != e0[k]) == sorted(
        k for k in EXPORT_VOLATILE if e1[k] != e0[k])
    rc, rec = _check(out, tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 0
    monkeypatch.setitem(sys.modules, 'openmc', None)
    assert old.main(['check', '--export-dir', str(bout), '--out-dir', str(tmp_path / 'check_base')]) == 0
    ref = json.loads((tmp_path / 'check_base' / 'check.json').read_text())
    assert set(rec) == set(ref)
    assert sorted(k for k in rec if rec[k] != ref[k]) == sorted(
        k for k in CHECK_VOLATILE if rec[k] != ref[k])
    rec_chk = json.loads((d / 'check_record' / 'check.json').read_text())
    assert rec['verdicts'] == rec_chk['verdicts']
    capsys.readouterr()


@full_p4c1
@needs_openmc
@needs_h5py
def test_p4c1_pilot_export_again(p4c1, tmp_path, monkeypatch, capsys):
    """The pilot's state point exported again by the running tool
    (MSRNOISE_WP2_P4C1_FULL=1), retargeted at P6a (intent kept; judged
    against the base tool a097df4 as test_g2_export_of_the_p3_record_is_byte_identical
    says): every listed file but export.json has the sha256 of a097df4's
    export of the same state point, plane/plane.npz included; against the
    pilot record every listed file but the label-dependent ones (the
    artifacts, plane.npz, export.json) is byte-identical; export.json equal
    to the base tool's but for EXPORT_VOLATILE; check exits 0 with results
    equal to the base tool's check of its export."""
    out, bout, old = _export_both(tmp_path, monkeypatch, [p4c1['run']], p4c1['br'], 'P4c1')
    man, bman, rec_man = _hashes(out), _hashes(bout), _hashes(p4c1['export'])
    assert set(man) == set(bman) == set(rec_man) and 'plane/plane.npz' in man
    assert sorted(n for n in man if n != 'export.json' and man[n] != bman[n]) == []
    assert sorted(n for n in man if not _is_label_dependent(n) and man[n] != rec_man[n]) == []
    ex, bex = (json.loads((x / 'export.json').read_text()) for x in (out, bout))
    assert sorted(k for k in ex if ex[k] != bex[k]) == sorted(
        k for k in EXPORT_VOLATILE if ex[k] != bex[k])
    rc, rec = _check(out, tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 0
    monkeypatch.setitem(sys.modules, 'openmc', None)
    assert old.main(['check', '--export-dir', str(bout), '--out-dir', str(tmp_path / 'check_base')]) == 0
    ref = json.loads((tmp_path / 'check_base' / 'check.json').read_text())
    assert rec['results'] == ref['results'] and rec['verdicts'] == p4c1['chk']['verdicts']
    capsys.readouterr()


# ------------------------------------------------------------------ P4c1 kill map
#
# The P4c1 implementer's mutants P1-P34 (its list; the texts are this test
# author's: P3 the constant PLANE_SH, P3t the cosine set in plane_tallies
# only; P10a the sign in plane_arrays, P10b in plane_fine; P12a-c the CLI,
# generate and build_libraries defaults; P13a-b the plane tallies before
# the CE mesh tallies or before the library tallies; P15a ddof 0, P15b
# without 1/sqrt(n); P16a-c n = 1 judged, the edge 0.05, the mean of
# ratios; P22a all 80 slices, P22b L >= 0 skipped; P28a the spec key, P28b
# export.json's key) and this module's A1-A30 (A1 |J| <= 0.05 max, A2
# Sigma_tr = 0 resolved, A3 the kept slices not applied, A4 the z edges of
# the whole mesh, A5 D_plane_std from D, A6 I2 against the flux, A7 E10 on
# the first replica only, A9 L_ax's sign, A10 generate's second build
# without the flag, A11 no cosine in describe_filter, A12 no PL/ arrays, A15
# D_J_interp not interpolated, A16 J_z the replica sum, A17 I4's tolerance
# 1e-10, A19 I5 with L > 0, A20 E10 out of the verdict dict, A21 the
# unresolved counts from the J mask, A22 the I2 reference from nu-fission,
# A24 the energyout filter of CASMO-4, A27 I3 against the transposed
# matrix, A28 replica_arrays building the libraries without the plane set,
# A29 D_Jf without f, A30 LZ with the Z mesh's id), run on exports of
# 0316df3 in the test author's scratch (67 texts): every one is killed by a default-
# suite test that needs no openmc, no h5py, no git and no record (the
# primary killers below); none is killed only by an openmc or a record test.
# Round 1 (REV-f2790ad-01, -02) adds the verifier's survivors V8 (I5's M00
# over k0..k1 - 1), V21 (I1 over the kept slices only) and V14 (the signed
# se / D_J), and this module's A31 (I2 over the kept slices only), A32 (I3
# likewise), A33 (I5's L >= 0 over the kept slices only), A34 (n_L_negative
# over the kept slices) and A35 (n_M00_not_positive_kept over every slice),
# run on a clone of f2790ad (8 texts, all killed by the same kind of test).
P4C1_KILL_MAP = {
    'p4c1-V8': 'test_e10_identities_on_constructed_replicas',
    'p4c1-V21': 'test_e10_identities_on_constructed_replicas',
    'p4c1-V14': 'test_plane_unresolved_rule_at_its_edges',
    'p4c1-A31': 'test_e10_identities_on_constructed_replicas',
    'p4c1-A32': 'test_e10_identities_on_constructed_replicas',
    'p4c1-A33': 'test_e10_identities_on_constructed_replicas',
    'p4c1-A34': 'test_e10_identities_on_constructed_replicas',
    'p4c1-A35': 'test_e10_identities_on_constructed_replicas',
    'p4c1-P1': 'test_plane_moments_bins_from_a_track_model, test_plane_s1_sums_every_incoming_group, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P2': 'test_plane_moments_bins_from_a_track_model, test_plane_s1_sums_every_incoming_group, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P3': 'test_p4c1_constants_are_the_cards, test_plane_tallies_are_the_cards_tally_set, test_build_libraries_appends_the_plane_set_last',
    'p4c1-P3t': 'test_plane_tallies_are_the_cards_tally_set',
    'p4c1-P4': 'test_plane_s1_sums_every_incoming_group, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P5': 'test_plane_s1_sums_every_incoming_group, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P6': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P7': 'test_plane_moments_bins_from_a_track_model, test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P8': 'test_plane_tallies_are_the_cards_tally_set, test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-P9': 'test_p4c1_constants_are_the_cards, test_plane_tallies_are_the_cards_tally_set, test_build_libraries_appends_the_plane_set_last',
    'p4c1-P10a': 'test_plane_arrays_orientation_and_order, test_replica_arrays_with_plane_moments_on_fake_openmc',
    'p4c1-P10b': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P11': 'test_plane_unresolved_rule_at_its_edges, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P12a': 'test_generate_plane_moments_on_the_stand_in_build, test_generate_writes_the_run_directory_and_the_spec_last, test_generate_records_the_phase',
    'p4c1-P12b': 'test_generate_plane_moments_on_the_stand_in_build, test_generate_refuses_nondeterministic_libraries, test_generate_spec_is_written_after_the_tallies',
    'p4c1-P12c': 'test_build_libraries_appends_the_plane_set_last, test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-P13a': 'test_build_libraries_appends_the_plane_set_last, test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-P13b': 'test_build_libraries_appends_the_plane_set_last, test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-P14': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P15a': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P15b': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P16a': 'test_plane_unresolved_rule_at_its_edges, test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_one_plane_replica',
    'p4c1-P16b': 'test_plane_unresolved_rule_at_its_edges',
    'p4c1-P16c': 'test_plane_pool_ratio_of_sums_and_the_se_rule',
    'p4c1-P17': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P18': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P19': 'test_plane_moments_bins_from_a_track_model, test_plane_s1_sums_every_incoming_group, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P20': 'test_plane_interp_takes_the_nearest_value_beyond_the_ends, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-P21': 'test_e10_identities_on_constructed_replicas, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1',
    'p4c1-P22a': 'test_e10_identities_on_constructed_replicas',
    'p4c1-P22b': 'test_e10_identities_on_constructed_replicas, test_check_e10_fails_alone_with_exit_1',
    'p4c1-P23': 'test_check_of_a_plane_free_export_keeps_its_verdict_keys, test_check_on_the_synthetic_export_passes_without_openmc, test_p3b_necluster_export_and_check_on_the_synthetic_truth',
    'p4c1-P24': 'test_plane_arrays_orientation_and_order, test_replica_arrays_with_plane_moments_on_fake_openmc',
    'p4c1-P25': 'test_plane_arrays_orientation_and_order, test_replica_arrays_with_plane_moments_on_fake_openmc',
    'p4c1-P26': 'test_plane_tallies_are_the_cards_tally_set, test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-P27': 'test_e10_identities_on_constructed_replicas, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1',
    'p4c1-P28a': 'test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-P28b': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1, test_export_one_plane_replica',
    'p4c1-P29': 'test_plane_unresolved_rule_at_its_edges, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P30': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-P31': 'test_p4c1_constants_are_the_cards, test_plane_tallies_are_the_cards_tally_set, test_build_libraries_appends_the_plane_set_last',
    'p4c1-P32': 'test_plane_arrays_orientation_and_order',
    'p4c1-P33': 'test_export_refuses_plane_and_plane_free_replicas_together',
    'p4c1-P34': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-A1': 'test_plane_unresolved_rule_at_its_edges',
    'p4c1-A2': 'test_plane_unresolved_rule_at_its_edges',
    'p4c1-A3': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1, test_export_one_plane_replica',
    'p4c1-A4': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-A5': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-A6': 'test_e10_identities_on_constructed_replicas, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1',
    'p4c1-A7': 'test_check_e10_fails_alone_with_exit_1',
    'p4c1-A9': 'test_e10_identities_on_constructed_replicas, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1',
    'p4c1-A10': 'test_generate_plane_moments_on_the_stand_in_build',
    'p4c1-A11': 'test_describe_filter_records_the_sh_order_and_cosine',
    'p4c1-A12': 'test_replica_arrays_with_plane_moments_on_fake_openmc',
    'p4c1-A15': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-A16': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-A17': 'test_e10_identities_on_constructed_replicas, test_p4c1_constants_are_the_cards, test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-A19': 'test_e10_identities_on_constructed_replicas, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1',
    'p4c1-A20': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1, test_export_one_plane_replica',
    'p4c1-A21': 'test_export_and_check_with_plane_moments_on_the_synthetic_truth',
    'p4c1-A22': 'test_replica_arrays_with_plane_moments_on_fake_openmc',
    'p4c1-A24': 'test_plane_tallies_are_the_cards_tally_set',
    'p4c1-A27': 'test_e10_identities_on_constructed_replicas, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_check_e10_fails_alone_with_exit_1',
    'p4c1-A28': 'test_replica_arrays_with_plane_moments_on_fake_openmc',
    'p4c1-A29': 'test_plane_pool_ratio_of_sums_and_the_se_rule, test_export_and_check_with_plane_moments_on_the_synthetic_truth, test_export_one_plane_replica',
    'p4c1-A30': 'test_plane_tallies_are_the_cards_tally_set, test_build_libraries_appends_the_plane_set_last, test_generate_plane_moments_on_the_stand_in_build',
}


def test_p4c1_kill_map_names_this_modules_tests():
    """The P4c1 entries of P4C1_KILL_MAP name test functions of this module
    (the implementer's 34 mutants in 44 texts, 23 of this module's, and
    round 1's 3 verifier survivors and 5 of this module's)."""
    assert len(P4C1_KILL_MAP) == 75
    assert len([k for k in P4C1_KILL_MAP if k.startswith('p4c1-V')]) == 3
    assert len([k for k in P4C1_KILL_MAP if k.startswith('p4c1-P')]) == 44
    for k, v in P4C1_KILL_MAP.items():
        for name in v.split(', '):
            assert callable(globals().get(name)), (k, name)


# ================================================================== P6a: the MSRE c2 deck profile
#
# TASK-20261015-01 P6a (card, section "#### P6a", criteria A1-A5 and the
# "mutants (minimum)" list; the P6 addendum's "The MSRE deck profile and the
# 1-D flow map (fixed now)" with PW4 and PW6; the owner's rulings of
# 2026-11-10: A1 is judged against the base tool, master a097df4, because the
# D-label fix e149ea6 changed provenance strings in the P3 and P4c1 records,
# and A4's P6b budget is L3 in N7's 5e-3 band). References are the test
# author's own:
#
# - the card's numbers, typed here: the three deck sha256 prefixes (PW4), the
#   vacuum surfaces read from the deck's geometry.xml with ElementTree (the
#   z-cylinder r = 156.21 cm, id 11; the z-planes -89.814 and
#   291.18600000000004 cm, ids 56613 and 56617), the Z and LZ boxes (the
#   cylinder's box, and 1 cm wider), the entropy mesh D3 of tools/tfm_msre.py,
#   MSRE_APPROXIMATIONS (the card's eleven texts), kbar 0.990830 and se
#   1.93e-4 of MSRE P3 (PW6), the flow map u = 170.027 / 9.4 cm/s, tau_L =
#   25.2 s - L / u;
# - A1 against the base tool's blob (a097df4, read from git): the flag-free
#   and --plane-moments generate on the stand-in build (every file byte for
#   byte, the spec but for the tool record and time), export and check on
#   synthetic replicas (every listed file but export.json byte for byte,
#   export.json and the check results equal but for the tool record and
#   time), with openmc (owl) the card's hashes (420f7282/6234c947 for seed
#   2101 and B0, 6dd1e6e3/c967ee69 for seed 2001 with the plane set);
# - A2 on the stand-in build and, with openmc, on tallies.xml as openmc
#   writes it; the four refusals (exit 2, nothing written);
# - export and check of a synthetic MSRE state set (the truth of section 3
#   with the plane set, MSRE deck files and the profile record in the spec),
#   A5's values recomputed here from the replica arrays;
# - A3, A4 and A5 on the pilot record (skipped without it): the run record's
#   B7 items, the check's verdict, I1-I5 and the mesh geometry from the raw
#   state point (h5py), k, the kept range, the dropped flux, D_J / D4' and
#   the unresolved counts from the export's arrays, and A4's projection
#   rederived with numpy.

MSRE = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
MSRE_PIN_PREFIX = {'geometry.xml': 'da785618', 'materials.xml': 'fcd663ab',
                   'settings.xml': '46244e33'}
MSRE_VACUUM = {11: ('z-cylinder', (0.0, 0.0, 156.21)), 56613: ('z-plane', (-89.814,)),
               56617: ('z-plane', (291.18600000000004,))}
MSRE_NZ, MSRE_DZ = 192, 1.984375
MSRE_Z = (11, (1, 1, 192), (-156.21, -156.21, -89.814), (156.21, 156.21, 291.18600000000004))
MSRE_LZ = (16, (1, 1, 192), (-157.21, -157.21, -89.814), (157.21, 157.21, 291.18600000000004))
MSRE_ENTROPY = (15, (16, 16, 22), (-73.66, -73.66, -25.0), (73.66, 73.66, 195.0))
MSRE_P3_KBAR, MSRE_P3_SE = 0.990830, 1.93e-4
MSRE_U = 170.027 / 9.4
MSRE_TAU_TOTAL = 25.2
MSRE_APPROX = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged: core, '
    'downcomer, vessel, cavity and thermal shield)',
    "(2) Fick's law with D = 1/(3 sigma_tr), in-scatter P1 transport approximation",
    '(3) P0 isotropic scattering with multiplicity, reduced absorption',
    '(4) one precursor set for the whole slab',
    '(5) condensation with the static CE spectrum, held fixed under perturbation',
    '(6s) static fuel: the stagnant limit u = 1e-8 cm/s with an open inlet (MSRE static '
    'companion)',
    '(6m) flowing fuel: one salt speed u for the whole slab, the core channel speed, so the '
    "downcomer's downflow and the slower head flow are not represented and precursors also "
    'move through the salt-free end slices; the rest of the circulation time is a pure loop '
    'delay with return fraction 1 and no emission (MSRE)',
    '(7) the slab truncated with zero-flux faces',
    '(8) no transverse-leakage term',
    '(9) zero power, no feedback',
    '(10) the CE run has static fuel: precursor drift enters through msrnoise only',
)
MSRE_PARAMS = dict(seed=2600, particles=20000, batches=60, inactive=20)
P6A_PILOT_REL = Path('wp2_surrogate') / '2026-11-10' / 'p6a-implementer'
P6A_SPEC_VOLATILE = ('tool_record', 'generated', 'host')
VERDICT_MSRE = ('E1', 'E2', 'E3', 'E4', 'E6', 'E8', 'E10')


def _deck_surfaces(path: Path) -> dict:
    out = {}
    for _, el in ET.iterparse(str(path)):
        if el.tag == 'surface' and el.get('boundary') == 'vacuum':
            out[int(el.get('id'))] = (el.get('type'),
                                      tuple(float(x) for x in el.get('coeffs').split()))
        el.clear()
    return out


def test_p6a_deck_files_and_vacuum_surfaces_are_pw4():
    """A2's reference and the box derivation (PW4): the in-tree deck's three
    files have the card's sha256 prefixes and are KNOWN_DECKS' entry
    'MSRE-OpenMC_c2' in full; the deck has exactly three vacuum surfaces, the
    z-cylinder r = 156.21 cm (id 11) and the z-planes -89.814 and
    291.18600000000004 cm (ids 56613, 56617), so the Z box is the cylinder's
    box between the planes and 192 slices of 1.984375 cm fill it: (zhi -
    zlo) / 192 = 1.984375 to roundoff."""
    for n, pre in MSRE_PIN_PREFIX.items():
        assert sha256(MSRE / n).startswith(pre), n
        assert TM.KNOWN_DECKS['MSRE-OpenMC_c2'][n] == sha256(MSRE / n), n
    assert set(TM.KNOWN_DECKS['MSRE-OpenMC_c2']) == set(MSRE_PIN_PREFIX)
    assert _deck_surfaces(MSRE / 'geometry.xml') == MSRE_VACUUM
    zhi, zlo = MSRE_VACUUM[56617][1][0], MSRE_VACUUM[56613][1][0]
    assert (zhi - zlo) / MSRE_NZ == pytest.approx(MSRE_DZ, rel=1e-15)
    assert MSRE_Z[2] == (-MSRE_VACUUM[11][1][2], -MSRE_VACUUM[11][1][2], zlo)
    assert MSRE_Z[3] == (MSRE_VACUUM[11][1][2], MSRE_VACUUM[11][1][2], zhi)
    assert MSRE_LZ[2][0] == MSRE_Z[2][0] - 1.0 and MSRE_LZ[3][0] == MSRE_Z[3][0] + 1.0
    # the default profile's deck is not the MSRE one
    for n in MSRE_PIN_PREFIX:
        assert sha256(TRIGA / n) != sha256(MSRE / n)


def test_p6a_profiles_are_the_cards():
    """deck_profile (card, "The MSRE deck profile ... (fixed now)"): the
    default 'triga-v0' reads the TRIGA tables of D2 (meshes Z, XZ, A, R1 in
    this order, the entropy mesh, the four libraries, the A and R1 TFM-mesh
    tallies, LZ and surface 1, layouts Z and XZ, no plane requirement, no
    approximation override); 'msre-c2' has mesh Z only (id 11, 1 x 1 x 192,
    the cylinder's box between the axial vacuum planes), the entropy mesh
    id 15 of D3 (16 x 16 x 22 over [-73.66, 73.66]^2 x [-25, 195]), the
    libraries Z, G0, M (no XZ, A or R1), no TFM-mesh tallies, LZ (id 16, 1 x
    1 x 192, 1 cm wider than the cylinder), surface 11 alone, layout Z only,
    --plane-moments required, and MSRE_APPROXIMATIONS (the card's eleven
    texts, (6s) and (6m) named by prefix); an unknown profile is refused."""
    t = TM.deck_profile('triga-v0')
    # retargeted at TASK-20261201-01 R4b2a (D1: DECKS gains 'msre-c3', its
    # tables in tests/test_mgxs_surrogate_rz.py); intent kept
    assert TM.DECKS == ('triga-v0', 'msre-c2', 'msre-c3') and TM.DEFAULT_DECK == 'triga-v0'
    assert t['deck'] == 'TRIGA-OpenMC_v0' and list(t['meshes']) == ['Z', 'XZ', 'A', 'R1']
    for k, (dims, ll, ur) in MESH_D2.items():
        assert (tuple(t['meshes'][k][1]), tuple(t['meshes'][k][2]),
                tuple(t['meshes'][k][3])) == (dims, ll, ur), k
    assert t['meshes']['Z'][0] == 11
    assert t['entropy_mesh'][0] == 15 and tuple(t['entropy_mesh'][1]) == (8, 8, 4)
    assert [x[0] for x in t['libraries']] == ['Z', 'XZ', 'G0', 'M']
    assert tuple(t['ce_mesh_tallies']) == ('A', 'R1') and tuple(t['layouts']) == ('Z', 'XZ')
    pm = t['plane_mesh']
    assert (pm[0], tuple(pm[1]), tuple(pm[2]), tuple(pm[3])) == PL_MESH
    assert tuple(t['plane_surfaces']) == PL_SURFACES and t['plane_required'] is False
    assert t['approximations'] is None
    m = TM.deck_profile('msre-c2')
    assert m['deck'] == 'MSRE-OpenMC_c2' and list(m['meshes']) == ['Z']
    z = m['meshes']['Z']
    assert (z[0], tuple(z[1]), tuple(z[2]), tuple(z[3])) == MSRE_Z
    e = m['entropy_mesh']
    assert (e[0], tuple(e[1]), tuple(e[2]), tuple(e[3])) == MSRE_ENTROPY
    assert [x[0] for x in m['libraries']] == ['Z', 'G0', 'M']
    assert [x for x in m['libraries']] == [x for x in t['libraries'] if x[0] in ('Z', 'G0', 'M')]
    assert tuple(m['ce_mesh_tallies']) == () and tuple(m['layouts']) == ('Z',)
    pm = m['plane_mesh']
    assert (pm[0], tuple(pm[1]), tuple(pm[2]), tuple(pm[3])) == MSRE_LZ
    assert tuple(m['plane_surfaces']) == (11,) and m['plane_required'] is True
    assert tuple(m['approximations']) == MSRE_APPROX and len(MSRE_APPROX) == 11
    assert [a.split()[0] for a in m['approximations']] == [
        '(1)', '(2)', '(3)', '(4)', '(5)', '(6s)', '(6m)', '(7)', '(8)', '(9)', '(10)']
    with pytest.raises(ValueError, match='unknown deck profile'):
        TM.deck_profile('msre-c4')          # R4b2a: msre-c3 is a profile now
    with pytest.raises(ValueError, match='unknown deck profile'):
        TM.deck_profile(None)
    # the module constants of the default profile are not touched
    assert TM.PLANE_SURFACES == (1,) and tuple(TM.MESHES) == ('Z', 'XZ', 'A', 'R1')


def test_p6a_profile_record_is_the_cards_content():
    """profile_record('msre-c2') (the spec, export.json, provenance and
    check.json key 'deck_profile'): the profile name, the known deck and its
    three pinned sha256, the Z mesh (id, dims, box), the entropy mesh, the
    library keys, the layouts, no TFM-mesh tallies, LZ, surface 11, the plane
    requirement, MSRE_APPROXIMATIONS and a rule naming the card."""
    r = TM.profile_record('msre-c2')
    assert r['name'] == 'msre-c2' and r['deck'] == 'MSRE-OpenMC_c2'
    assert r['deck_files_sha256'] == {n: sha256(MSRE / n) for n in MSRE_PIN_PREFIX}
    z = r['meshes']['Z']
    assert (z['id'], tuple(z['dims']), tuple(z['lower_left']), tuple(z['upper_right'])) == MSRE_Z
    assert list(r['meshes']) == ['Z']
    e = r['entropy_mesh']
    assert (e['id'], tuple(e['dims']), tuple(e['lower_left']), tuple(e['upper_right'])) == MSRE_ENTROPY
    assert r['libraries'] == ['Z', 'G0', 'M'] and r['layouts'] == ['Z']
    assert r['ce_mesh_tallies'] == [] and r['plane_surfaces'] == [11]
    pm = r['plane_mesh']
    assert (pm['key'], pm['id'], tuple(pm['dims']), tuple(pm['lower_left']),
            tuple(pm['upper_right'])) == ('LZ',) + MSRE_LZ
    assert r['plane_moments_required'] is True and r['approximations'] == list(MSRE_APPROX)
    assert 'P6' in r['rule'] and 'TASK-20261015-01' in r['rule']
    assert json.loads(json.dumps(r)) == r


# ------------------------------------------------------------------ A2: generate (stand-in build)

def _gen_msre(out, *extra, deck=MSRE, plane=True, profile='msre-c2', **kw):
    args = ['generate', '--deck-dir', str(deck), '--out-dir', str(out), '--seed',
            str(kw.get('seed', MSRE_PARAMS['seed'])), '--particles',
            str(MSRE_PARAMS['particles']), '--batches', str(MSRE_PARAMS['batches']),
            '--inactive', str(MSRE_PARAMS['inactive']), '--phase', 'P6a']
    if profile is not None:
        args += ['--deck', profile]
    if plane:
        args.append('--plane-moments')
    return TM.main(args + list(extra))


def _settings_children(path: Path) -> list:
    return [c.tag for c in ET.parse(path).getroot()]


def test_p6a_generate_msre_inputs_on_the_stand_in_build(tmp_path, fake_build, monkeypatch, capsys):
    """A2 on the stand-in build: geometry.xml and materials.xml are the deck's
    bytes (PW4's sha256); settings.xml is the deck's with particles, batches
    and inactive replaced (20000, 60, 20), the seed added, the MSRE entropy
    mesh (id 15, 16 x 16 x 22 over [-73.66, 73.66]^2 x [-25, 195]) and
    <entropy_mesh>15, <secondary_birth_inheritance>false and
    <output><tallies>false</tallies>, and every other deck element equal as
    XML, the <source> block (box [-73.66, 73.66]^2 x [0, 170.027] with the
    fissionable constraint) included; tallies.xml is the Z, G0 and M library
    tallies (22 on the stand-in) and the three plane tallies after them (ids
    23-25), on mesh 11 (1 x 1 x 192, the cylinder's box between the axial
    vacuum planes) and LZ (mesh 16, 1 cm wider, the same slices), the radial
    leakage on surface 11 alone; no XZ, A or R1 tally and no mesh but 11 and
    16 in it; the spec names the profile, the pinned deck files, the Z mesh
    only, no TFM-mesh tallies and the plane set's spec, phase P6a."""
    mats = sorted(int(m.get('id')) for m in ET.parse(MSRE / 'materials.xml').getroot().iter(
        'material'))
    assert len(mats) == 14
    geom = types.SimpleNamespace(root_universe=types.SimpleNamespace(id=1),
                                 get_all_materials=lambda: {i: types.SimpleNamespace(id=i)
                                                            for i in reversed(mats)})
    monkeypatch.setattr(TM, '_geometry', lambda d: geom)
    out = tmp_path / 'run'
    assert _gen_msre(out) == 0
    spec = json.loads((out / 'mgxs_spec.json').read_text())
    lib = {x['key']: x for x in spec['libraries']}
    assert lib['M']['domains'] == mats and spec['materials']['in_geometry'] == 14
    for n in ('geometry.xml', 'materials.xml'):
        assert sha256(out / n) == sha256(MSRE / n) == spec['inputs_sha256'][n], n
        assert sha256(out / n).startswith(MSRE_PIN_PREFIX[n])
    assert spec['deck_files_sha256'] == {n: sha256(MSRE / n) for n in MSRE_PIN_PREFIX}
    deck = ET.parse(MSRE / 'settings.xml').getroot()
    got = ET.parse(out / 'settings.xml').getroot()
    assert got.tag == 'settings'
    for tag, want in (('particles', '20000'), ('batches', '60'), ('inactive', '20'),
                      ('seed', '2600'), ('entropy_mesh', '15'),
                      ('secondary_birth_inheritance', 'false')):
        assert [c.text.strip() for c in got.findall(tag)] == [want], tag
    assert deck.findtext('particles') == '1000000' and deck.find('seed') is None
    assert got.findtext('output/tallies').strip() == 'false'
    meshes = got.findall('mesh')
    assert len(meshes) == 1 and meshes[0].get('id') == '15'
    f = lambda el, t: tuple(float(x) if '.' in x or '-' in x else int(x)   # noqa: E731
                            for x in el.findtext(t).split())
    assert f(meshes[0], 'dimension') == (16, 16, 22)
    assert f(meshes[0], 'lower_left') == (-73.66, -73.66, -25.0)
    assert f(meshes[0], 'upper_right') == (73.66, 73.66, 195.0)
    for c in deck:
        if c.tag in ('particles', 'batches', 'inactive'):
            continue
        assert [ET.canonicalize(ET.tostring(x)) for x in got.findall(c.tag)] == [
            ET.canonicalize(ET.tostring(c))], c.tag
    src = got.find('source')
    assert src.findtext('space/parameters').split() == ['-73.66', '-73.66', '0.0', '73.66',
                                                         '73.66', '170.027']
    assert src.findtext('constraints/fissionable').strip() == 'true'
    tags = _settings_children(out / 'settings.xml')
    assert sorted(tags) == sorted(_settings_children(MSRE / 'settings.xml') + [
        'seed', 'mesh', 'entropy_mesh', 'secondary_birth_inheritance', 'output'])
    # tallies and the spec
    rows = [json.loads(x) for x in (out / 'tallies.xml').read_text().splitlines()[1:-1]]
    assert [r['id'] for r in rows] == list(range(1, 26)) and spec['n_tallies'] == 25
    names = [r['name'] for r in rows]
    assert names[-3:] == [PL_PREFIX + k for k in PL_KEYS]
    assert not [n for n in names if n in (TM.TALLY_PREFIX + 'A', TM.TALLY_PREFIX + 'R1')]
    mesh_ids = {fl['mesh_id'] for r in rows for fl in r['filters'] if 'mesh_id' in fl}
    assert mesh_ids == {11, 16}
    mom, p1, rad = rows[-3:]
    for r in (mom, p1):
        z = r['filters'][0]
        assert (z['mesh_id'], z['lower_left'], z['upper_right']) == (
            11, list(MSRE_Z[2]), list(MSRE_Z[3]))
    assert rad['filters'][0]['bins'] == [11]
    lz = rad['filters'][1]
    assert (lz['mesh_id'], lz['lower_left'], lz['upper_right']) == (
        16, list(MSRE_LZ[2]), list(MSRE_LZ[3]))
    assert [r['estimator'] for r in (mom, p1, rad)] == ['tracklength', 'analog', 'analog']
    assert spec['phase'] == 'P6a' and spec['ce_mesh_tallies'] == {}
    assert list(spec['meshes']) == ['Z']
    zm = spec['meshes']['Z']
    assert (zm['id'], tuple(zm['dims']), tuple(zm['lower_left']), tuple(zm['upper_right'])) == MSRE_Z
    assert [x['key'] for x in spec['libraries']] == ['Z', 'G0', 'M']
    assert spec['settings_additions']['entropy_mesh'] == {
        'id': 15, 'dims': [16, 16, 22], 'lower_left': [-73.66, -73.66, -25.0],
        'upper_right': [73.66, 73.66, 195.0]}
    assert spec['plane_moments']['surfaces'] == [11] and spec['plane_moments']['z_mesh_id'] == 11
    pmesh = spec['plane_moments']['mesh']
    assert (pmesh['id'], tuple(pmesh['dims']), tuple(pmesh['lower_left']),
            tuple(pmesh['upper_right'])) == MSRE_LZ
    assert spec['plane_moments']['tally_ids'] == dict(zip(PL_KEYS, [23, 24, 25]))
    assert spec['plane_moments']['n_old_tallies'] == 22
    assert spec['deck_profile'] == TM.profile_record('msre-c2')
    assert set(spec['tallies']) == {str(i) for i in range(1, 26)}
    capsys.readouterr()


def test_p6a_phase_labels_generate(tmp_path, fake_build, capsys):
    """--phase P6a and P6b label the MSRE spec (the inputs do not depend on
    it); an unknown phase is a usage error."""
    a, b = tmp_path / 'a', tmp_path / 'b'
    assert _gen_msre(a) == 0
    args = ['generate', '--deck-dir', str(MSRE), '--out-dir', str(b), '--seed', '2600',
            '--particles', '20000', '--batches', '60', '--inactive', '20', '--deck', 'msre-c2',
            '--plane-moments', '--phase', 'P6b']
    assert TM.main(args) == 0
    sa, sb = (json.loads((d / 'mgxs_spec.json').read_text()) for d in (a, b))
    assert (sa['phase'], sb['phase']) == ('P6a', 'P6b')
    assert sa['inputs_sha256'] == sb['inputs_sha256']
    with pytest.raises(SystemExit) as e:
        TM.main(args[:-1] + ['P6c'])
    assert e.value.code == 2
    capsys.readouterr()


def _copy_deck_with(dst: Path, name: str) -> Path:
    shutil.copytree(MSRE, dst)
    with open(dst / name, 'ab') as f:
        f.write(b'\n')
    return dst


@pytest.mark.parametrize('case', ['msre-c2 on the TRIGA deck', 'triga-v0 on the MSRE deck',
                                  'no --deck on the MSRE deck', 'msre-c2 without plane moments',
                                  'geometry.xml another sha256', 'materials.xml another sha256',
                                  'settings.xml another sha256', 'unknown profile'])
def test_p6a_the_refusals_exit_2_and_write_nothing(tmp_path, fake_build, capsys, case):
    """A2's refusals: msre-c2 on the TRIGA deck, the reverse (the default
    profile, spelled or absent, on the MSRE deck), a c2 file with another
    sha256 (each of the three files, so the settings.xml pin counts too), and
    msre-c2 without --plane-moments exit 2 with a message on stderr and no
    output directory (no file, not even the spec); an unknown profile name is
    a usage error (exit 2). The API raises ValueError for the same."""
    out = tmp_path / 'run'
    deck, plane, prof = MSRE, True, 'msre-c2'
    if case == 'msre-c2 on the TRIGA deck':
        deck = TRIGA
    elif case == 'triga-v0 on the MSRE deck':
        prof = 'triga-v0'
    elif case == 'no --deck on the MSRE deck':
        prof = None
    elif case == 'msre-c2 without plane moments':
        plane = False
    elif case.endswith('another sha256'):
        deck = _copy_deck_with(tmp_path / 'deck', case.split()[0])
    if case == 'unknown profile':
        with pytest.raises(SystemExit) as e:
            _gen_msre(out, profile='msre-c4')       # R4b2a: msre-c3 is a profile now
        assert e.value.code == 2
        capsys.readouterr()
        assert not out.exists()
        return
    assert _gen_msre(out, deck=deck, plane=plane, profile=prof) == 2
    err = capsys.readouterr().err
    assert 'ValueError' in err and not out.exists()
    # the API: the same refusal as a ValueError, nothing written
    with pytest.raises(ValueError):
        TM.generate(deck, tmp_path / 'api', 2600, 20000, 60, 20, phase='P6a', plane_moments=plane,
                    deck=prof or 'triga-v0')
    assert not (tmp_path / 'api').exists()


def test_p6a_the_default_profile_accepts_a_deck_that_is_not_the_c2_deck(tmp_path, fake_build):
    """The reverse refusal is by the other profile's pinned files only: the
    TRIGA deck with a changed file (not an MSRE file) is still accepted with
    no --deck (today's behavior), and msre-c2 needs every one of the three
    files to equal its pin (the TRIGA deck with the settings.xml of the MSRE
    deck is refused)."""
    d = tmp_path / 'deck'
    shutil.copytree(TRIGA, d)
    with open(d / 'geometry.xml', 'ab') as f:
        f.write(b'\n')
    out = tmp_path / 'run'
    assert _gen_msre(out, deck=d, plane=False, profile=None, seed=2001) == 0
    shutil.copyfile(MSRE / 'settings.xml', d / 'settings.xml')
    assert _gen_msre(tmp_path / 'run2', deck=d, plane=True) == 2


# ------------------------------------------------------------------ A1: the TRIGA path unchanged

def _p6a_base_tool(tmp_path, monkeypatch):
    blob = _git_blob(f'{P6A_BASE}:tools/mgxs_surrogate.py')
    if blob is None:
        pytest.skip('a097df4 (the base tool of P6a) is not in this repository')
    assert _sha(blob) == P6A_BASE_TOOL_SHA256
    return _load_blob_tool(blob, tmp_path / 'p6a_base_tool', monkeypatch, '_mgxs_surrogate_p6a_base')


@pytest.mark.parametrize('plane', [False, True])
@pytest.mark.parametrize('seed,budget', [(2001, (20000, 40, 20)), (2101, (50000, 150, 50))])
def test_a1_generate_without_deck_is_the_base_tools_on_the_stand_in_build(
        tmp_path, monkeypatch, fake_build, capsys, plane, seed, budget):
    """A1 (the owner's reading of 2026-11-10: byte-identical to the base tool,
    a097df4): without --deck, generate for the pilot budget (seed 2001) and
    for B0 (seed 2101), with and without --plane-moments, writes every file
    byte for byte as a097df4's tool does on the stand-in build (settings.xml,
    tallies.xml, geometry.xml, materials.xml), and a spec equal but for the
    tool record, time and host; the spec has no 'deck_profile' key. Skipped
    where a097df4 is not in git."""
    old = _p6a_base_tool(tmp_path, monkeypatch)
    monkeypatch.setattr(old, '_geometry', TM._geometry)
    P_, B_, I_ = budget
    outs = {}
    for name, tm in (('old', old), ('new', TM)):
        outs[name] = tmp_path / name
        args = ['generate', '--deck-dir', str(TRIGA), '--out-dir', str(outs[name]), '--seed',
                str(seed), '--particles', str(P_), '--batches', str(B_), '--inactive', str(I_)]
        assert tm.main(args + (['--plane-moments'] if plane else [])) == 0
    for n in RUN_INPUTS:
        assert sha256(outs['new'] / n) == sha256(outs['old'] / n), n
    s0, s1 = (json.loads((outs[n] / 'mgxs_spec.json').read_text()) for n in ('old', 'new'))
    assert set(s0) == set(s1) and 'deck_profile' not in s1
    assert sorted(k for k in s0 if s0[k] != s1[k]) == sorted(
        k for k in P6A_SPEC_VOLATILE if s0[k] != s1[k])
    assert s1['n_tallies'] == (36 if plane else 33)
    capsys.readouterr()


@needs_openmc
def test_a1_card_hashes_with_openmc(tmp_path):
    """A1's first two items with openmc (owl; about 25 s), the hashes the card
    prints: generate for seed 2101 and B0 gives settings.xml 420f7282... and
    tallies.xml 6234c947..., and with --plane-moments for seed 2001 and the
    pilot budget settings.xml 6dd1e6e3... and tallies.xml c967ee69...; the
    specs have no 'deck_profile' key. Where the P4c1 pilot of record is
    readable the files equal its inputs byte for byte (the full sha256s of
    its gen/run_seed2001)."""
    a, b = tmp_path / 'a', tmp_path / 'b'
    TM.generate(TRIGA, a, 2101, 50000, 150, 50, phase='P6a')
    TM.generate(TRIGA, b, 2001, 20000, 40, 20, phase='P6a', plane_moments=True)
    assert sha256(a / 'settings.xml').startswith('420f7282')
    assert sha256(a / 'tallies.xml').startswith('6234c947')
    assert sha256(b / 'settings.xml').startswith('6dd1e6e3')
    assert sha256(b / 'tallies.xml').startswith('c967ee69')
    for d in (a, b):
        assert 'deck_profile' not in json.loads((d / 'mgxs_spec.json').read_text())
    pil = _rec_dir(Path('wp2_surrogate') / '2026-10-23' / 'p4c1-verifier',
                   [f'gen/run_seed2001/{n}' for n in RUN_INPUTS])
    if pil is not None:
        for n in RUN_INPUTS:
            assert sha256(b / n) == sha256(pil / 'gen' / 'run_seed2001' / n), n


def _volatile_free(ex: dict) -> dict:
    return {k: v for k, v in ex.items() if k not in ('tool_record', 'written')}


@pytest.mark.parametrize('plane', [False, True])
def test_a1_export_and_check_are_the_base_tools_on_synthetic_replicas(
        world, monkeypatch, tmp_path, plane):
    """A1's export and check halves on synthetic replicas (the P3 / P4c1 state
    points themselves are the opt-in test below): the running tool and
    a097df4's tool export the same synthetic replicas (TRIGA deck, no
    --deck; with and without the plane set) with --build p7b2: every file the
    manifest lists, export.json aside, has the same sha256 (every artifact,
    replica npz, variants, ce_reference, plane.npz included), export.json is
    equal but for the tool record and the time and has no 'deck_profile'; the
    check of each export by its own tool gives results, verdicts and rule
    equal, and no 'deck_profile' key in check.json. Skipped where a097df4 is
    not in git."""
    old = _p6a_base_tool(tmp_path, monkeypatch)
    monkeypatch.setitem(old.PINS, 'build_record_sha256', TM.PINS['build_record_sha256'])
    monkeypatch.setattr(old, 'replica_arrays', TM.replica_arrays)
    runs = _plane_runs(world) if plane else [_make_run(world.tmp, s) for s in SEEDS]
    outs, recs = {}, {}
    for name, tm in (('old', old), ('new', TM)):
        outs[name] = world.tmp / f'export_{name}'
        assert tm.main(['export', '--run-dir', *map(str, runs), '--out-dir', str(outs[name]),
                        '--build-record', str(world.br)]) == 0
    m0, m1 = (json.loads((outs[n] / 'manifest.json').read_text())['files_sha256']
              for n in ('old', 'new'))
    assert set(m0) == set(m1) and (('plane/plane.npz' in m1) is plane)
    assert sorted(n for n in m1 if m1[n] != m0[n]) == ['export.json']
    e0, e1 = (json.loads((outs[n] / 'export.json').read_text()) for n in ('old', 'new'))
    assert set(e0) == set(e1) and 'deck_profile' not in e1
    assert _volatile_free(e0) == _volatile_free(e1)
    monkeypatch.setitem(sys.modules, 'openmc', None)
    for name, tm in (('old', old), ('new', TM)):
        chk = world.tmp / f'check_{name}'
        assert tm.main(['check', '--export-dir', str(outs[name]), '--out-dir', str(chk)]) == 0
        recs[name] = json.loads((chk / 'check.json').read_text())
    assert 'deck_profile' not in recs['new']
    for k in ('results', 'verdicts', 'verdict_rule', 'pass', 'phase'):
        assert recs['new'][k] == recs['old'][k], k
    assert sorted(recs['new']['verdicts']) == sorted(VERDICT_E10 if plane else VERDICT)


def test_a1_a_triga_export_and_check_carry_no_profile_key(world, monkeypatch):
    """A TRIGA (default-profile) export gains no key: export.json, every
    artifact's provenance and check.json have no 'deck_profile', the spec of
    a generated run has none, there are six artifacts (Z and XZ, three
    structures each), E3 counts six, and E4's (b) is a result (a dict of
    layout comparisons) in every replica and in the verdict parts; E2 names
    the F3_1 keys."""
    runs = [_make_run(world.tmp, s) for s in SEEDS]
    rc, out = _export(world, runs)
    assert rc == 0
    ex = json.loads((out / 'export.json').read_text())
    assert 'deck_profile' not in ex and len(ex['artifacts']) == 6
    assert ex['truncation']['xz'] is not None
    for a in ex['artifacts']:
        md = json.loads(str(np.load(out / a['dir'] / 'surrogate.npz', allow_pickle=False)['metadata']))
        assert 'deck_profile' not in md['provenance'] and 'deck_profile' not in md['provenance']['mgxs']
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and 'deck_profile' not in rec and len(rec['results']['E3']['artifacts']) == 6
    assert all(isinstance(r['b'], dict) and set(r['b']) == {'flux', 'nu_fission_rate'}
               for r in rec['results']['E4']['replicas'])
    assert 'b' not in rec['results']['E4'] and 'verdict_parts' not in rec['results']['E4']
    assert all('equal_F3_1' in r for r in rec['results']['E2']['replicas'])
    assert 'deck_profile' not in rec['verdict_rule']


# ------------------------------------------------------------------ A2/A3: export and check of an MSRE state set (synthetic)

def _nsf_zero_one_group(rep, meta):
    """A fueled slice whose nu_sigma_f vanishes in the thermal group only:
    not salt-free (some group fissions)."""
    rep['Z/CASMO-8/nu_sigma_f'][30, 7] = 0.0


def _msre_runs(world, seeds=SEEDS, mutate=(), spec_over=None, base=None, plane=True, deck=MSRE,
               geometry_suffix=b''):
    for s in seeds:
        world.state['mutate'][s] = ([_add_plane] if plane else []) + list(mutate)
    over = {'deck_profile': TM.profile_record('msre-c2')}
    if plane:
        over['plane_moments'] = PL_SPEC_STUB
    over.update(spec_over or {})
    return [_make_run(base or world.tmp, s, spec_over=over, deck=deck,
                      geometry_suffix=geometry_suffix) for s in seeds]


def _z_edge(k):
    return MSRE_Z[2][2] + MSRE_DZ * k


def test_p6a_export_and_check_of_an_msre_state_set(world, monkeypatch):
    """A2/A3 on synthetic replicas of the MSRE profile (the truth of section 3
    with the plane set, the MSRE deck files and the profile record in the
    spec; no --deck anywhere): export exits 0 and its export.json,
    provenance and surrogate metadata record the profile (the tool's
    profile_record); three artifacts (the 'z' layout, one per structure), no
    'xz' truncation, no XZ or A or R1 arrays; the sets carry the card's eleven
    approximations; the kept slices' z edges lie on the 192-slice mesh (slice
    k from -89.814 + k 1.984375 cm); plane/plane.npz has the kept z edges of
    that mesh. check (openmc and h5py unimportable) exits 0 with the verdict
    E1, E2, E3, E4, E6, E8, E10 all true: E2 judges the MSRE pins, E3 counts
    three artifacts, E4 is (a), (c), (d) with (b) 'not applicable (no XZ
    layout)' and no (b) in any replica's pass dict, E6 records the
    approximations as equal to the profile's, E10 holds (I4's L_ax from the Z
    end faces); check.json records the profile."""
    runs = _msre_runs(world)
    rc, out = _export(world, runs)
    assert rc == 0
    ex = json.loads((out / 'export.json').read_text())
    prof = TM.profile_record('msre-c2')
    assert ex['deck_profile'] == prof
    assert [(a['layout'], a['structure']) for a in ex['artifacts']] == [
        ('z', s) for s in STRUCTS]
    assert ex['truncation']['xz'] is None
    k0, k1 = ex['truncation']['z']['k0'], ex['truncation']['z']['k1']
    assert (k0, k1) == Z_KEPT
    assert ex['truncation']['z']['z_lo_cm'] == pytest.approx(_z_edge(k0), rel=1e-14)
    assert ex['truncation']['z']['z_hi_cm'] == pytest.approx(_z_edge(k1 + 1), rel=1e-14)
    man = json.loads((out / 'manifest.json').read_text())['files_sha256']
    assert not [n for n in man if n.startswith('surrogate_xz')]
    for s in STRUCTS:
        st = surrogate.read(out / f'surrogate_z_{s.lower()}')
        assert list(st.approximations) == list(MSRE_APPROX)
        np.testing.assert_allclose(st.z_edges_cm, [_z_edge(k) for k in range(k0, k1 + 2)],
                                   rtol=1e-14, atol=0)
        md = json.loads(str(np.load(out / f'surrogate_z_{s.lower()}' / 'surrogate.npz',
                                    allow_pickle=False)['metadata']))
        assert md['provenance']['deck_profile'] == prof
        assert md['approximations'] == list(MSRE_APPROX)
    pz = load_npz(out / 'plane' / 'plane.npz')
    np.testing.assert_allclose(pz['z_edges_cm'], [_z_edge(k) for k in range(k0, k1 + 2)],
                               rtol=1e-14, atol=0)
    ce = load_npz(out / 'ce_reference.npz')
    assert not [k for k in ce if k.startswith(('A_', 'R1_'))]
    np.testing.assert_allclose(ce['z_edges_cm'], [_z_edge(k) for k in range(0, MSRE_NZ + 1)],
                               rtol=1e-14, atol=0)
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and rec['pass'] is True
    assert list(rec['verdicts']) == list(VERDICT_MSRE) or sorted(rec['verdicts']) == sorted(
        VERDICT_MSRE)
    assert all(rec['verdicts'].values()) and rec['deck_profile'] == prof
    res = rec['results']
    assert res['E2']['pass'] is True and res['E2']['deck'] == 'MSRE-OpenMC_c2'
    assert all(r['equal_PW4'] and r['deck_settings_sha256_PW4'] for r in res['E2']['replicas'])
    assert all(r['sha256'] == {n: sha256(MSRE / n) for n in ('geometry.xml', 'materials.xml')}
               for r in res['E2']['replicas'])
    assert len(res['E3']['artifacts']) == 3 and res['E3']['pass'] is True
    e4 = res['E4']
    assert e4['b'] == 'not applicable (no XZ layout)' and e4['verdict_parts'] == [
        'a', 'a_openmc_mgxs', 'c', 'd'] and e4['pass'] is True
    for row in e4['replicas']:
        assert row['b'] == 'not applicable (no XZ layout)' and 'b' not in row['pass']
        assert set(row['pass']) == {'a', 'a_openmc_mgxs', 'c', 'd'} and all(row['pass'].values())
        assert all(k.startswith('Z/') for k in row['a']) and len(row['a']) == 2
    assert all(x['approximations_equal_profile'] is True for x in res['E6']['artifacts'])
    assert len(res['E6']['artifacts']) == 3 and res['E10']['pass'] is True
    assert 'deck profile msre-c2' in rec['verdict_rule']
    e10 = res['E10']
    assert e10['kept'] == [k0, k1] and '192 Z slices' in e10['rule']
    for row, rep in zip(e10['replicas'], _plane_reps()):
        assert row['I4']['L_ax'] == pytest.approx(own_e10(rep, k0, k1)['L_ax'], rel=1e-12)
        J = rep['Z/CASMO-8/axial_current']
        assert abs(row['I4']['L_ax'] - float(-J[k0].sum() + J[k1 + 1].sum())) > 1e-9


def test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set(world, monkeypatch, capsys,
                                                                    tmp_path):
    """export (no --deck exists on it: usage error, exit 2) and the profile
    rules, each a refusal with exit 2 and no manifest: replicas of the two
    profiles together (either first); an msre-c2 spec whose run holds the
    TRIGA geometry; a default-profile spec whose run holds the MSRE files;
    an msre-c2 spec whose profile record is not this tool's (a changed
    approximation text); msre-c2 replicas without plane moments."""
    ok = _msre_runs(world, seeds=SEEDS[:1])
    triga = [_make_run(world.tmp / 't', s) for s in SEEDS[1:]]
    # the two profiles' runs on the same (MSRE) deck inputs and plane moments:
    # only the recorded profile differs
    same = _msre_runs(world, seeds=SEEDS[1:], base=world.tmp / 's', spec_over={'deck_profile': None})
    for r in same:
        spec = json.loads((r / 'mgxs_spec.json').read_text())
        spec.pop('deck_profile')
        write_json(r / 'mgxs_spec.json', spec)
    for name, runs, msg in (('msre first', ok + same, 'deck_profile differs'),
                            ('default first', same + ok, 'deck_profile differs'),
                            ('different decks', ok + triga, 'differ')):
        rc, out = _export(world, runs, name=name.replace(' ', '_'))
        assert rc == 2 and msg in capsys.readouterr().err, name
        assert not (out / 'manifest.json').exists()
    odd = TM.profile_record('msre-c2')
    odd['approximations'] = odd['approximations'][:-1] + ['(10) another text']
    bad = {
        'msre spec, TRIGA files': (lambda b: _msre_runs(world, base=b, deck=TRIGA),
                                   'differ from the pinned MSRE-OpenMC_c2 files'),
        'default spec, MSRE files': (lambda b: [_make_run(b, s, deck=MSRE) for s in SEEDS],
                                     'use --deck msre-c2'),
        'changed profile record': (lambda b: _msre_runs(world, base=b,
                                                        spec_over={'deck_profile': odd}),
                                   "differs from this tool's profile definition"),
        'no plane moments': (lambda b: _msre_runs(world, base=b, plane=False),
                             'the runs have no plane moments'),
        'run geometry is not the pinned file': (
            lambda b: _msre_runs(world, base=b, geometry_suffix=b'\n'),
            'are not the MSRE-OpenMC_c2 files')}
    for i, (name, (make, msg)) in enumerate(bad.items()):
        runs = make(world.tmp / f'm{i}')
        rc, out = _export(world, runs, name=name.replace(' ', '_'))
        assert rc == 2 and msg in capsys.readouterr().err, name
        assert not (out / 'manifest.json').exists(), name
    # each of them is exported by the same code when it is right
    rc, out = _export(world, _msre_runs(world, base=world.tmp / 'good_runs'), name='good_export')
    assert rc == 0 and (out / 'manifest.json').exists()
    capsys.readouterr()
    for sub in ('export', 'check'):
        extra = (['--run-dir', str(ok[0]), '--out-dir', str(tmp_path / f'x_{sub}'),
                  '--build-record', str(world.br)] if sub == 'export'
                 else ['--export-dir', str(tmp_path), '--out-dir', str(tmp_path / f'x_{sub}')])
        with pytest.raises(SystemExit) as e:
            TM.main([sub, *extra, '--deck', 'msre-c2'])
        assert e.value.code == 2, sub
        assert not (tmp_path / f'x_{sub}').exists()
    capsys.readouterr()


def test_p6a_check_judges_the_profile_the_export_records(world, monkeypatch):
    """check reads the profile from export.json: the MSRE export with its
    'deck_profile' key removed (a default-profile reading of MSRE files) is
    not accepted (E2 judges the TRIGA pins and E3 expects six artifacts), so
    check does not exit 0 and, when it writes a record, E2 and E3 fail; the
    intact export is accepted."""
    runs = _msre_runs(world)
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check_ok', monkeypatch=monkeypatch)
    assert rc == 0 and rec['deck_profile']['name'] == 'msre-c2'
    _edit_export(out, edit_ex=lambda e: e.pop('deck_profile'))
    rc, rec = _check(out, world.tmp / 'check_nokey', monkeypatch=monkeypatch)
    assert rc != 0
    if rec is not None:
        assert rec['results']['E2']['pass'] is False and rec['results']['E3']['pass'] is False


def test_p6a_check_e6_fails_on_a_set_with_the_wrong_approximations(world, monkeypatch):
    """E6 of an msre-c2 export also judges the sets' D13 list: one artifact
    rewritten with the TRIGA list (surrogate.APPROXIMATIONS; every array
    unchanged, export.json and the manifests made consistent again) leaves
    E3 and every other result true and fails E6 alone (exit 1), its record
    'approximations_equal_profile' False for that artifact only."""
    import dataclasses
    runs = _msre_runs(world)
    rc, out = _export(world, runs)
    assert rc == 0
    d = out / 'surrogate_z_casmo-4'
    st = surrogate.read(d)
    assert list(st.approximations) == list(MSRE_APPROX)
    st2 = dataclasses.replace(st, approximations=list(surrogate.APPROXIMATIONS))
    for f in sorted(d.iterdir()):
        f.unlink()
    st2.write(d)
    assert st2.sha256 != st.sha256

    def edit(ex):
        for a in ex['artifacts']:
            if a['dir'] == 'surrogate_z_casmo-4':
                a['surrogate_sha256'] = st2.sha256
    _edit_export(out, edit_ex=edit)
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 1 and rec['pass'] is False
    assert {k for k, v in rec['verdicts'].items() if not v} == {'E6'}
    flags = {a['dir']: a['approximations_equal_profile'] for a in rec['results']['E6']['artifacts']}
    assert flags == {'surrogate_z_casmo-2': True, 'surrogate_z_casmo-4': False,
                     'surrogate_z_casmo-8': True}
    assert rec['results']['E3']['pass'] is True


def test_p6a_a5_values_are_recomputed_from_the_replica_arrays(world, monkeypatch):
    """A5 (reported; check.json results.reported.A5) on the synthetic MSRE
    state set, each value recomputed here from the replica arrays: k_combined
    [mean, sd] (mean of the replicas, sqrt(sum sd^2) / n) and z = |k - kbar| /
    sqrt(sd^2 + se^2) with MSRE P3's kbar 0.990830 and se 1.93e-4 (PW6; not
    I5's 0.991361, not without the se); the kept range 21..57 by D5 (from
    this module's own_truncate_z, not the fission range 24..55) and the slab
    length 37 x 1.984375 cm (not 32 slices); the dropped flux per structure
    and group (not CASMO-8's alone); the fueled slices (>= 1e-3 of the
    fission production, 24..55), the salt-free kept slices (nu_sigma_f = 0 in
    every CASMO-8 group of the 'z' set: 21, 22, 23, 56, 57 only, not slice
    30 whose thermal group alone vanishes in this replica set, not the
    slices below 21), D_J / D4' per group (median, min, max over the resolved
    slices; the ratio, not its inverse; the unresolved slices listed, not
    averaged), the unresolved counts, and the flow map u = 170.027 / 9.4
    cm/s and tau_L = 25.2 s - L / u (L the kept length, not 25.2 s, not
    170.027 / 8.4); check exits 1 for the broken identity of the designed
    slice and the record is still written."""
    runs = _msre_runs(world, mutate=[_nsf_zero_one_group])
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    a5 = rec['results']['reported']['A5']
    assert a5['reported'] is True
    reps = _plane_reps(extra={s: [_nsf_zero_one_group] for s in SEEDS})
    n = len(reps)
    ks = np.array([float(r['CE/k_combined'][0]) for r in reps])
    sds = np.array([float(r['CE/k_combined'][1]) for r in reps])
    k, sd = float(ks.mean()), float(np.sqrt((sds ** 2).sum()) / n)
    assert a5['k']['k_combined'] == pytest.approx([k, sd], rel=1e-14)
    assert a5['k']['kbar_P3'] == MSRE_P3_KBAR and a5['k']['se_P3'] == MSRE_P3_SE
    z = abs(k - MSRE_P3_KBAR) / math.sqrt(sd ** 2 + MSRE_P3_SE ** 2)
    assert a5['k']['z'] == pytest.approx(z, rel=1e-12)
    assert abs(z - abs(k - 0.991361) / math.sqrt(sd ** 2 + MSRE_P3_SE ** 2)) > 1e-3
    assert abs(z - abs(k - MSRE_P3_KBAR) / sd) > 1e-6
    # kept range, slab length, dropped flux
    fp = np.mean([r['Z/CASMO-2/fission_production'] for r in reps], axis=0)
    ph = np.mean([r['Z/CASMO-2/flux'] for r in reps], axis=0)
    sdv = np.sqrt(sum(r['Z/CASMO-2/flux_std'] ** 2 for r in reps)) / n
    k0, k1 = own_truncate_z(fp, ph, sdv)
    assert (k0, k1) == Z_KEPT == (a5['kept']['k0'], a5['kept']['k1'])
    L = (k1 - k0 + 1) * MSRE_DZ
    assert a5['kept']['n_kept'] == 37 and a5['kept']['n_slices'] == 192
    assert a5['kept']['slab_length_cm'] == pytest.approx(L, rel=1e-13) and L == 73.421875
    assert a5['kept']['dz_cm'] == pytest.approx(MSRE_DZ, rel=1e-14)
    assert a5['kept']['z_lo_cm'] == pytest.approx(_z_edge(k0), rel=1e-14)
    assert a5['kept']['z_hi_cm'] == pytest.approx(_z_edge(k1 + 1), rel=1e-14)
    for s in STRUCTS:
        phi = np.mean([r[f'Z/{s}/flux'] for r in reps], axis=0)
        keep = phi[k0:k1 + 1].sum(axis=0)
        want = 1.0 - keep / phi.sum(axis=0)
        assert a5['dropped_flux_fraction'][s] == pytest.approx(want.tolist(), rel=1e-12, abs=1e-15)
    assert a5['dropped_flux_fraction']['CASMO-2'] != a5['dropped_flux_fraction']['CASMO-8'][:2]
    # fueled, salt-free
    fu = np.mean([r['Z/CASMO-8/fission_production'] for r in reps], axis=0)
    fu = fu / fu.sum()
    fueled = [int(i) for i in np.nonzero(fu >= 1e-3)[0]]
    assert a5['fueled_slices']['slices'] == fueled and a5['fueled_slices']['n'] == len(fueled)
    assert a5['fueled_slices']['n_kept'] == sum(k0 <= i <= k1 for i in fueled)
    nsf = np.mean([r['Z/CASMO-8/nu_sigma_f'] for r in reps], axis=0)
    free = [k for k in range(k0, k1 + 1) if not np.any(nsf[k] != 0.0)]
    assert free == [21, 22, 23, 56, 57]
    assert a5['salt_free_kept_slices']['slices'] == free and a5['salt_free_kept_slices']['n'] == 5
    assert 30 not in a5['salt_free_kept_slices']['slices']
    # D_J / D4' and the unresolved counts, from the export's own arrays
    pz = load_npz(out / 'plane' / 'plane.npz')
    st2 = surrogate.read(out / 'surrogate_z_casmo-2')
    DJ, D4, un = pz['CASMO-2__D_J'], np.asarray(st2.D), pz['CASMO-2__unresolved']
    dj = a5['D_J_over_D4prime']
    assert dj['structure'] == 'CASMO-2' and len(dj['per_group']) == 2
    assert np.asarray(dj['per_kept_slice'], dtype=float).shape == (k1 - k0 + 1, 2)
    for g in range(2):
        ok = ~un[:, g] & np.isfinite(DJ[:, g] / D4[:, g])
        v = (DJ[:, g] / D4[:, g])[ok]
        row = dj['per_group'][g]
        assert row['group'] == g and row['n_resolved'] == int(ok.sum())
        assert row['n_unresolved'] == int(un[:, g].sum()) and un[:, g].any() and ok.any()
        assert row['median'] == pytest.approx(float(np.median(v)), rel=1e-12)
        assert row['min'] == pytest.approx(float(v.min()), rel=1e-12)
        assert row['max'] == pytest.approx(float(v.max()), rel=1e-12)
        assert row['unresolved_slices'] == [int(i) + k0 for i in np.nonzero(un[:, g])[0]]
        assert abs(row['median'] - float(np.median(D4[ok, g] / DJ[ok, g]))) > 1e-6
    ex = json.loads((out / 'export.json').read_text())
    assert a5['unresolved_counts_per_group'] == ex['plane_moments']['unresolved_counts_per_group']
    # the flow map
    assert a5['flow_map']['u_cm_per_s'] == pytest.approx(MSRE_U, rel=1e-15)
    assert a5['flow_map']['tau_L_s'] == pytest.approx(MSRE_TAU_TOTAL - L / MSRE_U, rel=1e-13)
    assert a5['flow_map']['tau_L_positive'] is True and a5['flow_map']['loop_return_fraction'] == 1.0
    assert abs(a5['flow_map']['tau_L_s'] - (MSRE_TAU_TOTAL - L / (170.027 / 8.4))) > 1e-2
    assert abs(a5['flow_map']['tau_L_s'] - MSRE_TAU_TOTAL) > 1.0
    # L, L_ax, L_rad are R4(b)''s
    lk = a5['leakage']
    assert lk['L'] == pytest.approx(float(np.mean([r['CE/leakage'][0] for r in reps])), rel=1e-13)
    assert lk['L_ax'] + lk['L_rad'] == pytest.approx(lk['L'], rel=1e-12)
    assert lk['reading'] in ('negligible', 'stated', 'stop')


def _noisy_slice_below_the_fission(rep, meta):
    """Slice 23 (the one below the first fission slice 24): flux relative
    standard error 0.5 in every group of the 'z' judging structure, far above
    D5's 0.02, so the truncation stops at the fission slice (k0 = 24)."""
    rep['Z/CASMO-2/flux_std'][23] = 0.5 * rep['Z/CASMO-2/flux'][23]


def test_p6a_check_a5_counts_a_fueled_slice_at_k0_as_kept(world, monkeypatch):
    """REV-00f6b4f-01, V9: A5's fueled_slices.n_kept counts k0 <= slice <= k1,
    the first kept slice included. With the slice below the first fission
    slice too noisy for D5 (relative error 0.5 > 0.02 in every group), the
    kept range starts at the fission slice itself, k0 = 24 (own_truncate_z),
    and every one of the 32 fueled slices 24..55 is kept: n_kept is 32 (31
    with a strict k0 < slice)."""
    extra = [_noisy_slice_below_the_fission]
    runs = _msre_runs(world, mutate=extra)
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check', monkeypatch=monkeypatch)
    assert rc == 0
    a5 = rec['results']['reported']['A5']
    reps = _plane_reps(extra={s: extra for s in SEEDS})
    n = len(reps)
    fp = np.mean([r['Z/CASMO-2/fission_production'] for r in reps], axis=0)
    ph = np.mean([r['Z/CASMO-2/flux'] for r in reps], axis=0)
    sdv = np.sqrt(sum(r['Z/CASMO-2/flux_std'] ** 2 for r in reps)) / n
    k0, k1 = own_truncate_z(fp, ph, sdv)
    assert (k0, k1) == (24, Z_KEPT[1]) and a5['kept']['k0'] == 24
    fu = np.mean([r['Z/CASMO-8/fission_production'] for r in reps], axis=0)
    fu = fu / fu.sum()
    fueled = [int(i) for i in np.nonzero(fu >= 1e-3)[0]]
    assert fueled[0] == k0 == 24 and fueled == list(range(24, 56))
    assert a5['fueled_slices']['slices'] == fueled and a5['fueled_slices']['n'] == 32
    assert a5['fueled_slices']['n_kept'] == sum(k0 <= i <= k1 for i in fueled) == 32


def test_p6a_check_judges_every_replicas_spec_profile_alone(world, monkeypatch, capsys):
    """REV-00f6b4f-01, V6: check refuses a replica whose spec does not record
    the export's profile even when that spec's sha256 in export.json is made
    to match (export.json forged and resealed), so the sha256 test upstream
    passes and only the per-replica profile test can refuse: the second
    replica's spec without its 'deck_profile' key (a default-profile spec),
    exit 2 naming the replica's directory and the export's profile, no
    check.json. The same export with the spec untouched is accepted (exit 0)."""
    runs = _msre_runs(world)
    rc, out = _export(world, runs)
    assert rc == 0
    rc, rec = _check(out, world.tmp / 'check_ok', monkeypatch=monkeypatch)
    assert rc == 0 and rec['deck_profile']['name'] == 'msre-c2'
    spec_path = runs[1] / 'mgxs_spec.json'
    spec = json.loads(spec_path.read_text())
    assert spec.pop('deck_profile') == TM.profile_record('msre-c2')
    new_sha = write_json(spec_path, spec)

    def forge(ex):
        for r in ex['replicas']:
            if Path(r['run_dir']).resolve() == runs[1].resolve():
                assert r['spec_sha256'] != new_sha
                r['spec_sha256'] = new_sha
    _edit_export(out, edit_ex=forge)
    assert sha256(spec_path) == new_sha
    capsys.readouterr()
    rc, rec = _check(out, world.tmp / 'check_forged', monkeypatch=monkeypatch)
    err = capsys.readouterr().err
    assert rc == 2 and rec is None
    assert "the spec's deck profile is not the export's (msre-c2)" in err and str(runs[1]) in err
    assert str(runs[0]) not in err


# ------------------------------------------------------------------ with openmc: A2's tallies.xml as openmc writes it

@needs_openmc
def test_p6a_generate_msre_with_openmc(tmp_path):
    """A2 with openmc (owl; about 5 s): the MSRE run directory for seed 2600
    and the pilot budget: geometry.xml and materials.xml are the deck's;
    settings.xml carries the deck's settings with the card's replacements and
    additions (the deck's source block unchanged, mesh 15 the entropy mesh);
    tallies.xml as openmc writes it holds exactly the meshes 11 (1 x 1 x 192,
    [-156.21, 156.21]^2 x [-89.814, 291.18600000000004]) and 16 (1 cm
    wider), no tally named for A, R1 or XZ, library tallies of Z (mesh 11), G0
    and M (the 14 materials of the deck's materials.xml, a material domain
    each) and the three plane tallies last on surface 11 alone; the spec's M
    library lists the deck's material ids and its libraries are Z, G0, M. Where the
    implementer's pilot is readable its generated inputs equal these bytes."""
    out = tmp_path / 'run'
    TM.generate(MSRE, out, 2600, 20000, 60, 20, phase='P6a', plane_moments=True, deck='msre-c2')
    spec = json.loads((out / 'mgxs_spec.json').read_text())
    for n in ('geometry.xml', 'materials.xml'):
        assert sha256(out / n) == sha256(MSRE / n)
    x = _tallies_xml(out / 'tallies.xml')
    assert set(x['meshes']) == {'11', '16'}
    for mid, (_, dims, ll, ur) in (('11', MSRE_Z), ('16', MSRE_LZ)):
        m = x['meshes'][mid]
        assert m.findtext('dimension').split() == [str(d) for d in dims]
        assert tuple(float(v) for v in m.findtext('lower_left').split()) == ll
        assert tuple(float(v) for v in m.findtext('upper_right').split()) == ur
    names = set(x['tallies'])
    assert not [n for n in names if n.endswith((' A', ' R1')) or '_XZ' in n or '_A' == n[-2:]]
    assert {TM.TALLY_PREFIX + k for k in ('A', 'R1')}.isdisjoint(names)
    assert not any('mgxs_surrogate_XZ' in str(t.get('name')) for t in x['tallies'].values())
    mom, p1, rad = (x['tallies'][PL_PREFIX + k] for k in PL_KEYS)

    def flt(t):
        return [x['filters'][i] for i in t.findtext('filters').split()]
    assert [f.get('type') for f in flt(rad)] == ['surface', 'mesh', 'energy']
    assert flt(rad)[0].findtext('bins').split() == ['11'] and flt(rad)[1].findtext('bins') == '16'
    assert flt(mom)[0].findtext('bins') == flt(p1)[0].findtext('bins') == '11'
    assert x['n'] == 26 == spec['n_tallies']
    mats = sorted(int(m.get('id')) for m in ET.parse(MSRE / 'materials.xml').getroot().iter('material'))
    assert len(mats) == 14
    lib = {l['key']: l for l in spec['libraries']}
    assert list(lib) == ['Z', 'G0', 'M'] and lib['M']['domains'] == mats
    assert spec['materials']['in_geometry'] == 14 and spec['materials']['in_materials_xml'] == 14
    root = ET.parse(out / 'settings.xml').getroot()
    assert [m.get('id') for m in root.findall('mesh')] == ['15']
    deck = ET.parse(MSRE / 'settings.xml').getroot()
    assert ET.canonicalize(ET.tostring(root.find('source'))) == ET.canonicalize(
        ET.tostring(deck.find('source')))
    pil = _rec_dir(P6A_PILOT_REL, [f'gen/run_2600/{n}' for n in RUN_INPUTS])
    if pil is not None:
        for n in RUN_INPUTS:
            assert sha256(out / n) == sha256(pil / 'gen' / 'run_2600' / n), n


# ------------------------------------------------------------------ the implementer's P6a pilot (A3, A4, A5; skipped without it)
#
# 00runs/wp2_surrogate/2026-11-10/p6a-implementer (history: the verifier's
# own pilot is of record): seed 2600, 2e4 x 60 (20 inactive), --deck msre-c2
# --plane-moments --phase P6a on necluster worker 0, its export and check on
# owl. Only the record's data files are read here (gen/, back/, export/,
# check/, build_record_necluster/); none of its scripts or ledgers.

_P6A_FILES = ('export/manifest.json', 'check/manifest.json', 'check/check.json',
              'export/export.json', 'export/replica_2600.npz', 'export/plane/plane.npz',
              'back/run_2600/mgxs_run.json', 'back/run_2600/run_info.json',
              'back/run_2600/mgxs_spec.json', 'back/run_2600/run_stdout.log',
              'back/run_2600/statepoint.60.h5', 'build_record_necluster/build_record.json',
              'gen/run_2600/mgxs_spec.json')
MSRE_RUN_DIR_MAX = 100e6
# The P6a check record's reported A5 k rule (results/reported/A5/k/rule) and
# the running tool's: 80784d3b (TASK-20261124-03 G1-G7, 2026-11-27) rewrote the
# text to say which sd it uses; no number changed (the 932 numeric and other
# 155 non-numeric leaves of results and verdicts are equal; owl, 2026-12-01,
# TASK-20261130-01 P0c-fix). The record is not edited.
P6A_A5_K_RULE_RECORD = ("z = |k_combined - kbar| / sqrt(sd^2 + se_P3^2), sd the export's batch "
                        "(one replica) or replica sd of k_combined")
P6A_A5_K_RULE_80784D3B = ("z = |k_combined - kbar| / sqrt(sd^2 + se_P3^2), sd the export's "
                          "k_combined[1] (the batch standard deviations pooled over replicas, "
                          "sqrt(sum sd_r^2)/n); the sample sd over replicas is "
                          "k_combined_replica_sd")


def _p6a_results_as_recorded(results: dict, chk: dict) -> dict:
    """The running tool's check results with the A5 k rule text of the record
    (both texts pinned): the results of record compare equal only if every
    other value is the record's."""
    assert chk['results']['reported']['A5']['k']['rule'] == P6A_A5_K_RULE_RECORD
    assert results['reported']['A5']['k']['rule'] == P6A_A5_K_RULE_80784D3B
    out = copy.deepcopy(results)
    out['reported']['A5']['k']['rule'] = P6A_A5_K_RULE_RECORD
    return out


@pytest.fixture(scope='module')
def p6a():
    base = _runs_root()
    d = None if base is None else base / P6A_PILOT_REL
    if d is None or not all(readable_file(d / f) for f in _P6A_FILES):
        pytest.skip('the P6a pilot (00runs/wp2_surrogate/2026-11-10/p6a-implementer) is absent '
                    'or unreadable')
    for x in ('export', 'check'):
        _intact(d / x)
    r = {'dir': d, 'export': d / 'export', 'check': d / 'check', 'run': d / 'back' / 'run_2600',
         'br': d / 'build_record_necluster' / 'build_record.json'}
    r['ex'] = json.loads((r['export'] / 'export.json').read_text())
    r['chk'] = json.loads((r['check'] / 'check.json').read_text())
    r['rec'] = json.loads((r['run'] / 'mgxs_run.json').read_text())
    r['info'] = json.loads((r['run'] / 'run_info.json').read_text())
    r['spec'] = json.loads((r['run'] / 'mgxs_spec.json').read_text())
    yield r
    for x in ('export', 'check'):
        _intact(d / x)


def test_p6a_pilot_run_record_a3(p6a):
    """A3 (P3b's B7 items with --phase P6a, no transport): mgxs_run.json and
    run_info.json name the worker label (host_identity's, host_match), not
    owl or tnas, in every preflight poll too; build necluster with tfm_c's
    label, its pins passing and equal to the tool's NECLUSTER_PINS (libopenmc
    1fa00279..., commit 407ddfefc); phase P6a; 12 threads, niceness 10; the
    cluster preflight clear; the spec records the profile (the tool's
    profile_record), the plane set (23 library tallies and the three plane
    tallies above them: 26) and its inputs equal both records' and the MSRE
    deck's bytes; peak RSS <= 8e9 B (E8); the run directory <= 100 MB; no
    home path in the synced text files, no absolute path in the JSON
    records, the host the worker label (P3's scan)."""
    rec, info, spec = p6a['rec'], p6a['info'], p6a['spec']
    host = rec['host']
    assert host == info['host'] == rec['host_identity']['label'] and host not in ('owl', 'tnas')
    assert re.fullmatch(r'necluster worker \d+', host) and rec['host_identity']['host_match'] is True
    assert all(p['host'] == host for p in rec['preflight']['polls'])
    assert rec['build'] == 'necluster' == rec['pins']['build']
    assert rec['build_label'] == _tfm_c_consts()['NECLUSTER_BUILD_LABEL']
    assert rec['pins']['pass'] is True and rec['pins']['got'] == dict(TM.NECLUSTER_PINS)
    assert rec['pins']['got']['libopenmc_sha256'].startswith('1fa00279')
    assert rec['pins']['got']['commit_hash_printed'].startswith('407ddfefc')
    assert rec['phase'] == spec['phase'] == 'P6a' and rec['error'] is None
    assert rec['OMP_NUM_THREADS'] == info['OMP_NUM_THREADS'] == '12' and rec['niceness'] == 10
    pf = rec['preflight']
    assert pf['build'] == 'necluster' and pf['pass'] is True and pf['load1'] <= CLUSTER_LOAD_MAX
    assert spec['inputs_sha256'] == rec['inputs_sha256'] == info['inputs_sha256']
    for n in ('geometry.xml', 'materials.xml'):
        assert spec['inputs_sha256'][n] == sha256(MSRE / n) == sha256(p6a['run'] / n)
    assert spec['deck_profile'] == TM.profile_record('msre-c2')
    assert spec['n_tallies'] == 26 and spec['plane_moments']['n_old_tallies'] == 23
    assert spec['plane_moments'] == TM.plane_spec(spec['tallies'], 'msre-c2')
    assert spec['budget'] == {'seed': 2600, 'particles': 20000, 'batches': 60, 'inactive': 20}
    assert 0 < rec['peak_rss_children_bytes'] <= E8_LIMIT
    size = sum(p.stat().st_size for p in p6a['run'].rglob('*') if p.is_file())
    assert size <= MSRE_RUN_DIR_MAX, size
    assert rec['run_info_sha256'] == sha256(p6a['run'] / 'run_info.json')
    for n in SITE_FILES:
        assert not re.search(r'/(home|Users|root)/', (p6a['run'] / n).read_text()), n
    assert rec['host'] != platform.node() and rec['host_identity']['label'] == rec['host']
    for n, r in (('mgxs_run.json', rec), ('run_info.json', info)):
        assert [x for x in _json_strings(r) if x.startswith('/')] == [], n
    assert rec['run_dir'] == info['run_dir'] == 'run_2600'
    assert sha256(p6a['br']) == TM.NECLUSTER_BUILD_RECORD_SHA256


def test_p6a_pilot_check_a3(p6a, tmp_path, monkeypatch, capsys):
    """A3's check: the record's verdict is exactly E1, E2, E3, E4, E6, E8 and
    E10, every one true, phase P6a, and the export records the profile and
    the necluster build; check of the pilot's export by the running tool
    (openmc and h5py unimportable) exits 0 with the record's results and
    verdicts; E4's (b) reads 'not applicable (no XZ layout)', E2 the MSRE
    pins, E3 three artifacts, E10 the five identities on the 192-slice mesh,
    and the sets carry the card's approximations."""
    chk, ex = p6a['chk'], p6a['ex']
    assert sorted(chk['verdicts']) == sorted(VERDICT_MSRE) and all(chk['verdicts'].values())
    assert chk['phase'] == ex['phase'] == 'P6a' and chk['pass'] is True
    assert ex['deck_profile'] == chk['deck_profile'] == TM.profile_record('msre-c2')
    assert ex['build'] == 'necluster' and chk['results']['E1']['pass'] is True
    res = chk['results']
    assert res['E4']['b'] == 'not applicable (no XZ layout)' and res['E2']['deck'] == 'MSRE-OpenMC_c2'
    assert len(res['E3']['artifacts']) == 3 and res['E10']['pass'] is True
    assert res['E8']['pass'] is True
    for s in STRUCTS:
        st = surrogate.read(p6a['export'] / f'surrogate_z_{s.lower()}')
        assert list(st.approximations) == list(MSRE_APPROX)
    rc, rec = _check(p6a['export'], tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 0
    # the record's results but for the A5 k rule text, which 80784d3b rewrote
    assert _p6a_results_as_recorded(rec['results'], chk) == chk['results']
    assert rec['verdicts'] == chk['verdicts']
    assert rec['deck_profile'] == chk['deck_profile']
    capsys.readouterr()


@pytest.fixture(scope='module')
def p6a_raw(p6a):
    if not HAVE_H5PY:
        pytest.skip('h5py is not importable')
    sp = RawSP(p6a['run'] / 'statepoint.60.h5')
    lay = own_raw_layout(sp, 11, MSRE_NZ)
    rep = own_raw_plane(sp, nz=MSRE_NZ, surface=11)
    rep.update({'Z/CASMO-8/flux': lay['phi'], 'PL/ref_total_rate': lay['total'],
                'Z/CASMO-8/nu_scatter_rate': lay['scat_rate'],
                'Z/CASMO-8/axial_current': own_raw_current(sp, MSRE_NZ),
                'CE/leakage': np.array(sp.leakage)})
    return {'sp': sp, 'rep': rep, 'lay': lay}


def test_p6a_pilot_meshes_and_k_from_the_state_point(p6a, p6a_raw):
    """The state point itself (h5py; this module's reader and OpenMC's own
    mesh records): mesh 11 is 1 x 1 x 192 over [-156.21, 156.21]^2 x [-89.814,
    291.186] with width 1.984375 cm in z, mesh 16 (LZ) the same slices over the
    box 1 cm wider, mesh 15 the entropy mesh 16 x 16 x 22 over [-73.66,
    73.66]^2 x [-25, 195]; k_combined, the batch statistics and the global
    leakage of the export's replica arrays are the state point's (leakage =
    sum / 40 realizations)."""
    import h5py
    with h5py.File(p6a['run'] / 'statepoint.60.h5', 'r') as f:
        m = {n: {k: f['tallies/meshes/' + n][k][()] for k in ('dimension', 'lower_left',
                                                              'upper_right', 'width')}
             for n in ('mesh 11', 'mesh 15', 'mesh 16')}
        n_real = int(f['n_realizations'][()])
        gt = f['global_tallies'][()]
    for n, (_, dims, ll, ur) in (('mesh 11', MSRE_Z), ('mesh 16', MSRE_LZ), ('mesh 15', MSRE_ENTROPY)):
        assert m[n]['dimension'].tolist() == list(dims), n
        np.testing.assert_allclose(m[n]['lower_left'], ll, rtol=1e-14, atol=0)
        np.testing.assert_allclose(m[n]['upper_right'], ur, rtol=1e-14, atol=0)
    assert m['mesh 11']['width'][2] == MSRE_DZ and m['mesh 16']['width'][2] == MSRE_DZ
    assert n_real == 40
    z = load_npz(p6a['export'] / 'replica_2600.npz')
    k = p6a_raw['sp'].k_combined
    assert z['CE__k_combined'].tolist() == pytest.approx(k.tolist(), rel=1e-14)
    assert z['CE__leakage'][0] == pytest.approx(gt[3, 1] / n_real, rel=1e-14)
    assert p6a['ex']['ce_reference']['k_combined'] == pytest.approx(k.tolist(), rel=1e-14)


def test_p6a_pilot_e10_from_the_raw_state_point(p6a, p6a_raw):
    """A3's E10 re-derived from the raw state point (h5py, this module's
    reader): I1-I3 at roundoff (<= 1e-13; the tolerances are 1e-10), I4
    |sum L - (L_global - L_ax)| <= 1e-13 L_global with L_ax from the 193
    mesh-surface currents at the end faces (the vacuum planes) and the
    radial leakage through surface 11, I5 L >= 0 in all 192 x 8 bins and
    M00 > 0 on the kept slices; the check record's values agree; L_ax of the
    end faces differs from the kept-range faces' (that reading would break
    I4)."""
    rep = p6a_raw['rep']
    tz = p6a['ex']['truncation']['z']
    k0, k1 = tz['k0'], tz['k1']
    assert rep['Z/CASMO-8/axial_current'].shape == (193, 8)
    mine = own_e10(rep, k0, k1)
    assert max(mine[k] for k in ('I1', 'I2', 'I3')) <= 1e-13, mine
    assert mine['I4'] <= 1e-13 and mine['I5'] is True
    L = rep['PL/radial_current']
    assert L.shape == (192, 8) and np.all(L >= 0)
    row = p6a['chk']['results']['E10']['replicas'][0]
    assert row['seed'] == 2600 and row['pass'] is True and row['I5']['kept'] == [k0, k1]
    assert max(row[k]['max'] for k in ('I1', 'I2', 'I3')) <= 1e-13
    assert row['I4']['L_ax'] == pytest.approx(mine['L_ax'], rel=1e-9)
    assert row['I4']['L_global'] == pytest.approx(float(rep['CE/leakage'][0]), rel=1e-12)
    assert row['I4']['sum_L'] == pytest.approx(float(L.sum()), rel=1e-12)
    assert row['I4']['rel_to_L_global'] <= 1e-13
    J = rep['Z/CASMO-8/axial_current']
    kept_faces = float(-J[k0].sum() + J[k1 + 1].sum())
    assert abs(kept_faces - mine['L_ax']) > 1e-3 * mine['L_ax']
    assert 0.0 < float(L.sum()) / float(rep['CE/leakage'][0]) < 0.01      # axial leakage dominates


def test_p6a_pilot_a5_from_the_export_arrays(p6a):
    """A5 (reported) re-derived with numpy from the export's replica arrays
    and sets: k_combined 0.990694 +- 0.00127 and z = |k - kbar| / sqrt(sd^2 +
    se^2) = 0.105 against MSRE P3's 0.990830 +- 1.93e-4; the kept range
    32..145 from this module's own_truncate_z (114 slices, L = 226.21875 cm),
    its edges; the dropped flux per structure and group; the fueled slices
    (>= 1e-3 of the fission production: 36..140, 105 of them), the salt-free
    kept slices (nu_sigma_f = 0 in every CASMO-8 group: 144, 145); L, L_ax,
    L_rad with L_rad + L_ax = L; D_J / D4' per CASMO-2 group (medians 1.59
    and 1.19) and the unresolved counts (4 and 5 slices); tau_L = 25.2 s - L /
    (170.027 / 9.4) = 12.69 s; the tool's A5 record equals each."""
    z = load_npz(p6a['export'] / 'replica_2600.npz')
    a5 = p6a['chk']['results']['reported']['A5']
    k, sd = (float(x) for x in z['CE__k_combined'])
    assert (round(k, 6), round(sd, 5)) == (0.990694, 0.00127)
    zz = abs(k - MSRE_P3_KBAR) / math.sqrt(sd ** 2 + MSRE_P3_SE ** 2)
    assert round(zz, 3) == 0.105 and a5['k']['z'] == pytest.approx(zz, rel=1e-12)
    assert a5['k']['k_combined'] == pytest.approx([k, sd], rel=1e-14)
    ph, sdv = z['Z__CASMO-2__flux'], z['Z__CASMO-2__flux_std']
    k0, k1 = own_truncate_z(z['Z__CASMO-2__fission_production'], ph, sdv)
    assert (k0, k1) == (32, 145) == (a5['kept']['k0'], a5['kept']['k1'])
    L = (k1 - k0 + 1) * MSRE_DZ
    assert L == 226.21875 and a5['kept']['slab_length_cm'] == pytest.approx(L, rel=1e-13)
    assert a5['kept']['z_lo_cm'] == pytest.approx(_z_edge(k0), rel=1e-13)
    assert a5['kept']['z_hi_cm'] == pytest.approx(_z_edge(k1 + 1), rel=1e-13)
    for s in STRUCTS:
        phi = z[f'Z__{s}__flux']
        want = 1.0 - phi[k0:k1 + 1].sum(axis=0) / phi.sum(axis=0)
        assert a5['dropped_flux_fraction'][s] == pytest.approx(want.tolist(), rel=1e-12)
    fp = z['Z__CASMO-8__fission_production']
    fueled = [int(i) for i in np.nonzero(fp / fp.sum() >= 1e-3)[0]]
    assert fueled == list(range(36, 141)) == a5['fueled_slices']['slices']
    nsf = z['Z__CASMO-8__nu_sigma_f']
    free = [k_ for k_ in range(k0, k1 + 1) if not np.any(nsf[k_] != 0.0)]
    assert free == [144, 145] == a5['salt_free_kept_slices']['slices']
    assert a5['leakage']['L_rad'] + a5['leakage']['L_ax'] == pytest.approx(
        a5['leakage']['L'], rel=1e-12)
    J = z['Z__CASMO-8__axial_current']
    assert a5['leakage']['L_ax'] == pytest.approx(float(-J[0].sum() + J[-1].sum()), rel=1e-12)
    pz = load_npz(p6a['export'] / 'plane' / 'plane.npz')
    st2 = surrogate.read(p6a['export'] / 'surrogate_z_casmo-2')
    DJ, D4, un = pz['CASMO-2__D_J'], np.asarray(st2.D), pz['CASMO-2__unresolved']
    med = []
    for g in range(2):
        ok = ~un[:, g] & np.isfinite(DJ[:, g] / D4[:, g])
        v = (DJ[:, g] / D4[:, g])[ok]
        med.append(float(np.median(v)))
        row = a5['D_J_over_D4prime']['per_group'][g]
        assert row['median'] == pytest.approx(med[-1], rel=1e-12)
        assert row['min'] == pytest.approx(float(v.min()), rel=1e-12)
        assert row['max'] == pytest.approx(float(v.max()), rel=1e-12)
        assert row['n_unresolved'] == int(un[:, g].sum()) == [4, 5][g]
    assert [round(m, 2) for m in med] == [1.59, 1.19]
    assert a5['unresolved_counts_per_group']['CASMO-2']['unresolved'] == [4, 5]
    tau = MSRE_TAU_TOTAL - L / MSRE_U
    assert round(tau, 2) == 12.69 and a5['flow_map']['tau_L_s'] == pytest.approx(tau, rel=1e-13)
    assert a5['flow_map']['tau_L_positive'] is True
    # the card's own readings of the pilot: the dropped flux misses N4's 1e-3
    assert min(a5['dropped_flux_fraction']['CASMO-2']) > 1e-3


A4_BUDGETS = {'L1': (5, 50000, 50, 100), 'L2': (5, 100000, 50, 100), 'L3': (5, 100000, 50, 200)}


def test_p6a_pilot_a4_budget_projection(p6a):
    """A4 (the budget, from the pilot), re-derived with numpy and exact
    rational arithmetic. Budgets L1 = 5 x 5e4 x (50 + 100), L2 = 5 x 1e5 x
    (50 + 100), L3 = 5 x 1e5 x (50 + 200). t_rep^c by E7c's method from the
    pilot's state-point runtime (N_p = 2e4, I_p = 20, A_p = 40): r_in 21366 /s,
    r_act 2815 /s, start-up 12.3 s; t_rep^c 1906, 3799 and 7351 s (within 1
    s; each <= 9000 s). x_P = x_pilot sqrt(N_p A_p / (5 N A)) per coefficient
    (nu_sigma_f, sigma_a, D, scatter[1, 0]) over every CASMO-2 group and the
    fueled slices (>= 1e-3 of the fission production), x_pilot the record
    set's _std / |value|: max x_P 7.82e-3 (L1), 5.53e-3 (L2) and 3.91e-3
    (L3) (3 digits), the maximum from scatter[1, 0] at a fueled edge slice
    (36, 37 or 140); original rule (first budget with max x_P <= 1.6e-3 and
    t_rep^c <= 9000 s): none qualifies; the owner's ruling of 2026-11-10: L3 is
    taken (max x_P <= 5e-3, N7's 'precise to the stated error', t_rep^c <=
    9000 s); L1 and L2 fail the ruling's band; at L3 26 of the 105 scatter[1, 0]
    values exceed 1.6e-3."""
    rt = p6a['ex']['replicas'][0]['meta']['runtime']
    Np, Ap = 20000, 40
    z = load_npz(p6a['export'] / 'replica_2600.npz')
    st = surrogate.read(p6a['export'] / 'surrogate_z_casmo-2').arrays()
    k0 = p6a['ex']['truncation']['z']['k0']
    fp = z['Z__CASMO-8__fission_production']
    fueled = np.nonzero(fp / fp.sum() >= 1e-3)[0]
    idx = fueled - k0
    xs = {}
    for name, field in (('nu_sigma_f', 'nu_sigma_f'), ('sigma_a', 'sigma_a'), ('D', 'D'),
                        ('scatter[1,0]', 'scatter')):
        v, s = np.asarray(st[field]), np.asarray(st[field + '_std'])
        if name == 'scatter[1,0]':
            v, s = v[:, 1, 0][idx][:, None], s[:, 1, 0][idx][:, None]
        else:
            v, s = v[idx], s[idx]
        xs[name] = s / np.abs(v)
    xmax = {k: float(x.max()) for k, x in xs.items()}
    assert max(xmax, key=xmax.get) == 'scatter[1,0]'
    sc = xs['scatter[1,0]'][:, 0]
    assert int(fueled[int(np.argmax(sc))]) in (36, 37, 140)
    table = {}
    for name, (n, N, I, A) in A4_BUDGETS.items():
        factor = math.sqrt(Np * Ap / (5 * N * A))
        xP = max(float(x.max()) for x in xs.values()) * factor
        r_in, r_act, t0, T, one = own_e7_prime(Np, 60, 20, rt, (n, N, I, A))
        table[name] = (xP, float(one), float(r_in), float(r_act), float(t0))
    r_in, r_act, t0 = table['L3'][2:]
    assert round(r_in) == 21366 and round(r_act) == 2815 and round(t0, 1) == 12.3
    for name, (xP, one, *_), want_x, want_t in (
            ('L1', table['L1'], 7.82e-3, 1906), ('L2', table['L2'], 5.53e-3, 3799),
            ('L3', table['L3'], 3.91e-3, 7351)):
        assert round(xP, 5) == pytest.approx(want_x, abs=5e-6), name
        assert one == pytest.approx(want_t, abs=1.0), name
        assert one <= 9000
    # the original rule: none; the ruling: L3 alone
    assert [n for n, (x, t, *_) in table.items() if x <= 1.6e-3 and t <= 9000] == []
    assert [n for n, (x, t, *_) in table.items() if x <= 5e-3 and t <= 9000] == ['L3']
    f3 = math.sqrt(Np * Ap / (5 * 100000 * 200))
    assert int(np.sum(sc * f3 > 1.6e-3)) == 26 and sc.size == 105


# ------------------------------------------------------------------ P6a: the profile through replica_arrays (fake openmc)

def _msre_replica_world(rng):
    """Raw fake libraries for Z (192 slices) and G0 in every structure, the Z
    current tally on mesh 11 and the plane tallies on the MSRE meshes; no XZ
    library and no A or R1 tally."""
    libs, pre = {}, {}
    by = {}
    for s in STRUCTS:
        objs, raw = _fake_layout(rng, MSRE_NZ, NG[s])
        by[s] = objs
        pre.update({f'Z/{s}/{k}': v for k, v in _expect_layout(raw, MSRE_NZ, NG[s]).items()})
        if s == 'CASMO-8':
            pre.update({f'Z/{s}/{k}': v for k, v in _expect_d4_raw(raw, NG[s]).items()})
    libs['Z'] = FakeLibrary(by)
    want = own_d4_apply(pre, layouts=('Z',))
    by = {}
    for s in STRUCTS:
        objs, raw = _fake_global(rng, NG[s])
        by[s] = objs
        want.update({f'G0/{s}/{k}': v for k, v in _expect_global(raw).items()})
    libs['G0'] = FakeLibrary(by)
    libs['M'] = FakeLibrary({})
    surf, sstd, J, Js = _crossings(MSRE_NZ, 8, seed=112)
    for s in STRUCTS:
        want[f'Z/{s}/axial_current'] = own_sum(J, NEST[s], 1)
        want[f'Z/{s}/axial_current_std'] = np.sqrt(own_sum(Js ** 2, NEST[s], 1))
    return libs, [_raw_surface_tally(surf, sstd)], want


def test_replica_arrays_of_the_msre_profile_on_fake_openmc(fake_openmc, monkeypatch, tmp_path):
    """replica_arrays of a run whose spec records the msre-c2 profile (card
    A2; the profile read from the spec): the libraries are built for the
    profile (build_libraries gets plane_moments=True and profile='msre-c2'),
    the layouts are Z (192 slices) and G0 only, so no XZ array and no
    CE/A or CE/R1 array exist (the default profile on the same state point
    would look for them and refuse), the Z current has 193 faces in
    msrnoise order (the net +z currents of the mesh-surface tally of mesh
    11), the plane arrays are those of the 192-slice Z mesh, the LZ mesh
    1 cm wider and surface 11 (the TRIGA mesh, extents and surface 1 are
    refused), and every layout and structure array equals this module's
    transcription (D4' included, within 1e-14)."""
    rng = np.random.default_rng(113)
    libs, tallies, want = _msre_replica_world(rng)
    tr = _pair(rng, (MSRE_NZ, 8))
    libs['Z'].by_structure['CASMO-8']['total'].rxn_rate_tally = FakeTally(
        9, '', ['total'], [MeshFilter(MSRE_NZ, _Mesh(11, (1, 1, MSRE_NZ))), EnergyFilter(8)],
        reshaped={v: tr[v][:, :, None, None] for v in tr})
    plane, pwant = _raw_plane(rng, nz=MSRE_NZ, zmesh=MSRE_Z, lz=MSRE_LZ, surfaces=(11,))
    sp = _fake_statepoint(rng, tallies + plane, seed=2600, budget=dict(MSRE_PARAMS, batches=60))
    fake_openmc.StatePoint = lambda path: sp
    calls = []

    def bl(g, spec_libs=None, **kw):
        calls.append(kw)
        return libs, {}, tallies + plane
    monkeypatch.setattr(TM, '_geometry', lambda d: 'geometry')
    monkeypatch.setattr(TM, 'build_libraries', bl)
    ids = {k: t.id for k, t in zip(PL_KEYS, plane)}
    spec = {'tallies': TM.describe_tallies(tallies + plane), 'budget': dict(MSRE_PARAMS),
            'plane_moments': {'tally_ids': ids}, 'deck_profile': TM.profile_record('msre-c2')}
    run = {'dir': tmp_path, 'statepoint': tmp_path / 'statepoint.60.h5', 'spec': spec}
    out, meta = TM.replica_arrays(run)
    assert calls == [{'plane_moments': True, 'profile': 'msre-c2'}]
    assert libs['Z'].loaded is sp and libs['G0'].loaded is sp
    assert not [k for k in out if k.startswith('XZ/') or k.startswith(('CE/A_', 'CE/R1_'))]
    plane_keys = {k + s_ for k in PL_ARRAY_KEYS for s_ in ('', '_std')}
    ce_scalars = {'CE/k_combined', 'CE/leakage', 'CE/entropy'}
    assert set(out) == set(want) | plane_keys | ce_scalars, sorted(
        set(out) ^ (set(want) | plane_keys | ce_scalars))
    d4 = {k for k in want if k.rsplit('/', 1)[-1] in D4_KEYS or '/nu_scatter_rate' in k}
    _assert_close(out, {k: v for k, v in want.items() if k not in d4})
    for k in sorted(d4):
        assert rel(out[k], want[k]) <= 1e-14, k
    assert out['Z/CASMO-8/axial_current'].shape == (MSRE_NZ + 1, 8)
    assert out['Z/CASMO-8/flux'].shape == (MSRE_NZ, 8) and out['PL/radial_current'].shape == (
        MSRE_NZ, 8)
    for k, w in pwant.items():
        assert same(np.asarray(out[k], dtype=float), w), k
    assert meta['plane_moments'] == ids and meta['current_tally_id'] == 51
    assert meta['current_mapping']['max_abs_mismatch_over_max'] == 0.0
    # the default profile on the same state point refuses it (the TRIGA meshes)
    default = dict(run, spec={k: v for k, v in spec.items() if k != 'deck_profile'})
    with pytest.raises((ValueError, KeyError)):         # no XZ library and no A or R1 tally
        TM.replica_arrays(default)
    # the profile's plane tallies: the TRIGA LZ, Z extents or surface are refused
    for kw in (dict(lz=PL_MESH), dict(surfaces=(1,)), dict(zmesh=Z_MESH3)):
        args = dict(nz=MSRE_NZ, zmesh=MSRE_Z, lz=MSRE_LZ, surfaces=(11,))
        args.update(kw)
        tl, _ = _raw_plane(rng, **args)
        with pytest.raises(ValueError):
            TM.plane_arrays(types.SimpleNamespace(tallies={t.id: t for t in tl}), 8, 'msre-c2')
    assert TM.ce_mesh_arrays(sp, 8, 'msre-c2') == {}


FULL_P6A = os.environ.get('MSRNOISE_WP2_P6A_FULL') == '1'
full_p6a = pytest.mark.skipif(not FULL_P6A, reason='MSRNOISE_WP2_P6A_FULL=1: export the P6a pilot '
                              'state point again (openmc, h5py; about 1 minute)')


@full_p6a
@needs_openmc
@needs_h5py
def test_p6a_pilot_export_again(p6a, tmp_path, monkeypatch, capsys):
    """The MSRE pilot's state point exported again by the running tool through
    the real replica_arrays (MSRNOISE_WP2_P6A_FULL=1; openmc, h5py; owl): the
    profile is read from the run's spec (no --deck on export), every listed
    file but export.json has the record's sha256 (all 192-slice arrays, the
    three artifacts, plane.npz), export.json equal but for EXPORT_VOLATILE,
    and check (exit 0) gives the record's results."""
    out = tmp_path / 'export'
    rc = TM.main(['export', '--run-dir', str(p6a['run']), '--out-dir', str(out),
                  '--build-record', str(p6a['br']), '--build', 'necluster', '--phase', 'P6a'])
    assert rc == 0
    man, rec_man = _hashes(out), _hashes(p6a['export'])
    assert set(man) == set(rec_man) and 'plane/plane.npz' in man
    assert sorted(n for n in man if n != 'export.json' and man[n] != rec_man[n]) == []
    ex = json.loads((out / 'export.json').read_text())
    assert sorted(k for k in ex if ex[k] != p6a['ex'][k]) == sorted(
        k for k in EXPORT_VOLATILE if ex[k] != p6a['ex'][k])
    rc, rec = _check(out, tmp_path / 'check', monkeypatch=monkeypatch)
    assert rc == 0 and _p6a_results_as_recorded(rec['results'], p6a['chk']) == p6a['chk']['results']
    capsys.readouterr()


# ------------------------------------------------------------------ P6a kill map
#
# The P6a implementer's mutants M1-M30 (its list: M1 the TRIGA meshes with
# the MSRE deck, M2 PLANE_SURFACES (1,) kept, M3 the Z box ends off the
# vacuum planes, M4 191 slices, M5 the TRIGA approximation list, M6 the M
# library over other materials, M7 XZ built, M8 E2 against the TRIGA pins, M9
# the profile defaulted at export, M10 LZ equal to Z, M11 the TRIGA entropy
# mesh, M12 no --plane-moments needed, M13 only two files pinned, M14 the
# default profile accepted on the MSRE deck, M15 E3's count, M16 E4(b)
# judged for MSRE (a) / dropped for TRIGA (b), M17 A and R1 tallies built, M18
# the mesh ids (a Z, b LZ), M19 tau_L (a without L / u, b u = L_core / 8.4),
# M20 salt-free (a in any group, c the offset k0 missing), M21 k against I5's
# kbar (a) / without P3's se (b), M22 L from the fission range, M23 'P6b'
# missing, M24 check reading the TRIGA profile, M25 mixed profiles exported,
# M26 a profile key in a TRIGA spec (a), provenance (b), check.json (c) or
# export.json (d), M27 the deck's <source> dropped, M28 I4's L_ax from the
# kept-range faces, M29 D_J / D4' inverted (a) or over unresolved slices (b),
# M30 the dropped flux of CASMO-8 only) and this module's own (O1 _edges_1d
# without the profile, O2-O4 current_arrays, ce_mesh_arrays and plane_arrays
# without it in replica_arrays, O5 the CE reference's z edges of 80 slices, O6
# plane.npz's z edges without it, O8 E4's verdict parts missing, O9 E6
# without the approximation flag, O10 provenance without the profile, O11 E2's
# deck name, O12 the record's plane requirement, O13 export without the
# plane requirement, O14 the run geometry not compared with the pins, O15
# the spec's profile record not compared with the tool's, O16 check's
# rebuild without the approximation list (equivalent: E6 judges the list by
# its own flag), O17 export's sets without the approximation list), each
# applied to a clone of 1ece7b9 in the test author's scratch: every one but
# O7 (a no-op control) and O16 is killed by a default-suite test that needs
# no openmc, no h5py and no record (the primary killers below; M28 by the
# E10 tests of P4c1 and the a1 export test with the plane set); the
# openmc and pilot tests add kills of M2, M3, M4, M6, M10, M18, M26a and M27
# but none depends on them. The verifier's V6 (check without the
# per-replica spec-profile test; reachable only through an export.json forged
# to match the spec's sha256) and V9 (A5's fueled count with k0 < slice; a
# fueled slice at k0 needs the slice below the fission range too noisy for
# D5) are killed by the two last entries (REV-00f6b4f-01), neither equivalent.
P6A_KILL_MAP = {
    'p6a-M1': 'test_p6a_generate_msre_inputs_on_the_stand_in_build, test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-M2': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M3': 'test_p6a_generate_msre_inputs_on_the_stand_in_build, test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-M4': 'test_p6a_generate_msre_inputs_on_the_stand_in_build, test_p6a_profiles_are_the_cards',
    'p6a-M5': 'test_p6a_export_and_check_of_an_msre_state_set, test_p6a_profiles_are_the_cards',
    'p6a-M6': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M7': 'test_p6a_generate_msre_inputs_on_the_stand_in_build, test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-M8': 'test_p6a_export_and_check_of_an_msre_state_set, test_p6a_check_judges_the_profile_the_export_records',
    'p6a-M9': 'test_p6a_export_and_check_of_an_msre_state_set, test_p6a_check_judges_the_profile_the_export_records',
    'p6a-M10': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M11': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M12': 'test_p6a_the_refusals_exit_2_and_write_nothing, test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set',
    'p6a-M13': 'test_p6a_the_refusals_exit_2_and_write_nothing',
    'p6a-M14': 'test_p6a_the_refusals_exit_2_and_write_nothing, test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set',
    'p6a-M15': 'test_p6a_export_and_check_of_an_msre_state_set, test_p6a_check_judges_the_profile_the_export_records',
    'p6a-M16a': 'test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-M16b': 'test_a1_a_triga_export_and_check_carry_no_profile_key, test_a1_export_and_check_are_the_base_tools_on_synthetic_replicas',
    'p6a-M17': 'test_p6a_generate_msre_inputs_on_the_stand_in_build, test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-M18a': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M18b': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M19a': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M19b': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M20a': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M20c': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M21a': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M21b': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M22': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M23': 'test_p3a_constants_are_the_addendums, test_p6a_phase_labels_generate, test_phase_labels_every_export_and_check_record',
    'p6a-M24': 'test_p6a_export_and_check_of_an_msre_state_set, test_p6a_check_judges_the_profile_the_export_records',
    'p6a-M25': 'test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set',
    'p6a-M26a': 'test_a1_generate_without_deck_is_the_base_tools_on_the_stand_in_build',
    'p6a-M26b': 'test_a1_a_triga_export_and_check_carry_no_profile_key, test_a1_export_and_check_are_the_base_tools_on_synthetic_replicas',
    'p6a-M26c': 'test_a1_a_triga_export_and_check_carry_no_profile_key, test_a1_export_and_check_are_the_base_tools_on_synthetic_replicas',
    'p6a-M26d': 'test_a1_a_triga_export_and_check_carry_no_profile_key, test_a1_export_and_check_are_the_base_tools_on_synthetic_replicas',
    'p6a-M27': 'test_p6a_generate_msre_inputs_on_the_stand_in_build',
    'p6a-M28': 'test_check_e10_fails_alone_with_exit_1, test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-M29a': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M29b': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-M30': 'test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-O1': 'test_p6a_export_and_check_of_an_msre_state_set, test_p6a_a5_values_are_recomputed_from_the_replica_arrays',
    'p6a-O2': 'test_replica_arrays_of_the_msre_profile_on_fake_openmc',
    'p6a-O3': 'test_replica_arrays_of_the_msre_profile_on_fake_openmc',
    'p6a-O4': 'test_replica_arrays_of_the_msre_profile_on_fake_openmc',
    'p6a-O5': 'test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-O6': 'test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-O8': 'test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-O9': 'test_p6a_check_e6_fails_on_a_set_with_the_wrong_approximations',
    'p6a-O10': 'test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-O11': 'test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-O12': 'test_p6a_profile_record_is_the_cards_content',
    'p6a-O13': 'test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set',
    'p6a-O14': 'test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set',
    'p6a-O15': 'test_p6a_export_and_check_refuse_what_is_not_the_msre_state_set',
    'p6a-O17': 'test_p6a_check_e6_fails_on_a_set_with_the_wrong_approximations, test_p6a_export_and_check_of_an_msre_state_set',
    'p6a-V6': 'test_p6a_check_judges_every_replicas_spec_profile_alone',
    'p6a-V9': 'test_p6a_check_a5_counts_a_fueled_slice_at_k0_as_kept',
}


def test_p6a_kill_map_names_this_modules_tests():
    """The P6a entries of P6A_KILL_MAP name test functions of this module
    (the implementer's 30 mutants in 39 texts and 17 of this module's)."""
    assert len(P6A_KILL_MAP) == 56
    assert len([k for k in P6A_KILL_MAP if k.startswith('p6a-M')]) == 39
    assert len({k[len('p6a-M'):].rstrip('abcd') for k in P6A_KILL_MAP if k.startswith('p6a-M')}) == 30
    for k, v in P6A_KILL_MAP.items():
        for name in v.split(', '):
            assert callable(globals().get(name)), (k, name)
