"""TFM-MSRE P1-P3a, P7a and P10a: intake, salt volumes, eigenvalue baselines,
the eigenvalue TFM tool, the delayed-column kernels and the time-binned
kernels of the MSRE deck of record c2 (card TASK-20261012-04, phases P1, P2,
P3a, P7a and P10a).

Subcommands (exit 0 when every criterion passes; 1 when a criterion fails,
with its record written; 2 on invalid input or any other error, including a
failed run and, before a run, a failed pin or pre-run check (e.g. the
executable, libopenmc, printed commit, cross sections, threads); 3 when a run
is not started: the preflight not clear, the pre-I6 gate of `baseline run`
(an I5 stop, or the projection above the cap), or the cap gate of `eigen
run`, `delayed-columns run` or `time-kernels run`):

  intake            I1-I3 (owl, no transport): the provenance of the deck of
                    record c2 (five sha256 and git blob ids, its parent c0,
                    the design-value variant c1, P0's c2 corrections record),
                    the nuclear-data coverage of three libraries (nuclides,
                    S(a,b) tables, bracketing temperatures, data file sha256),
                    and the geometry (counts, lattice, every salt-bearing cell
                    classified, P0's DK5 overlap check, the fuel extent, the
                    salt equal to c0's material 11 except its temperature)
                    -> intake.json, manifest.json (last)
  volumes           I4 (owl, no OpenMC run; card addendum 2026-10-14): salt
                    (material 11) and basket (material 32) volumes per bin of
                    the cylindrical meshes C2 and C1. Core layers by method E:
                    exact 2-D areas per (cross-section, ring, material) of the
                    extruded lattice (two cross-sections split at z_b =
                    6.35 cm) and the root annuli; head layers by H-X: the heads
                    as solids of revolution, the upper one minus the three
                    pipes. The precondition (P), the checks (a), (a'),
                    (b-E1)-(b-E3), (B), (T), (h1)-(h3), (c), (d), (e), the
                    fueled bins (V11 > 1e-9 V_bin) and the reported (R)
                    -> volume_record.json, volumes.npz, manifest.json.
                    --method rays reruns p1-r1's openmc.lib ray tracing (tnas;
                    history)
  baseline generate an I5 (eigenvalue, IFP) or I6 (prompt-only) run directory:
                    the deck's geometry and materials as byte copies; settings
                    = the deck's + particles, batches, inactive, seed,
                    ifp_n_generation 10, the entropy mesh D3 (+ I6:
                    create_delayed_neutrons false) + the build-of-record opt-in
                    line; tallies = the IFP tallies of tools/tfm_b.py
  baseline run      the build pins (executable, libopenmc, printed commit,
                    cross sections, 12 threads), for I6 the I5 stops and the
                    projection gate, the preflight (no CI runner job, load < 2,
                    no openmc process), then tools/tfm_b.py run unchanged and
                    the peak child RSS -> run_info.json, run_extra.json
  baseline record   I1 (decks after the phase), I5 readings (i)-(iv), I6, the
                    cost record I7 -> baseline_record.json, manifest.json
  eigen generate    P2/P3a (owl): an eigenvalue TFM run directory on deck c2:
                    the MG campaign tally set of tools/tfm_c.py (C = 6) on the
                    cylindrical meshes C2 and C1, the global decay and
                    collision nu-fission tallies and the IFP tallies of
                    tools/tfm_b.py (or the IFP tallies only: the P3 R2
                    neutrality reference); budgets pilot, production,
                    neutrality; --build p7b2 (default, the P7b2 build record)
                    or necluster (tools/tfm_c.py NECLUSTER_BUILD, no build
                    record) -> msre_eigen_spec.json (last)
  eigen run         P2/P3a (--site tnas or necluster): the spec's named build
                    (executable, libopenmc, printed commit), the cross
                    sections 2789cb61..., 12 threads, the runtime libraries
                    (ldd), an optional cap gate, the site's preflight (tnas:
                    P7c1; necluster: load <= 32.0, no openmc process, the E1
                    CPU model; --worker-index, --env-record), then
                    tools/tfm_b.py run -> run_info.json, msre_eigen_run.json
  eigen export      P2/P3a (owl or the worker): statepoint ->
                    tfm_msre_matrices.npz/.h5 + manifest.json (producer
                    TFM-MSRE P2 ce eigenvalue export, cylindrical mesh
                    descriptors, the P1 volume vectors, the E3 identities, the
                    build name and the run's site)
  eigen analyze     P2/P3 (owl): validated exports of one named build -> the
                    P3-convention parameters (tools/tfm_b_p3 unchanged), the P3
                    gates R2-R7, XB1-XB2 and the gate record msre_gates_v1
                    (analysis/ + manifest); any number of replicas (se =
                    sd (ddof 1)/sqrt(n))
  eigen bank-check  TASK-20261121-03 P1b (the worker): a rerun seed against
                    the reference run of that seed (the P3 run of record by
                    default, statepoint sha256 pinned): final source banks
                    byte-equal, k_combined, IFP beta_eff and Lambda_eff within
                    1e-12 relative, optionally the inputs and every reference
                    export array (means within 1e-12 of their abs max, std
                    reported) -> bank_check.json, manifest.json; exit 1 when a
                    check fails
  delayed-columns   P7a (card P7 addendum 2026-10-22): banks (BK1-BK3, a
                    worker: the delayed-born sites of the five P3 final banks,
                    read in place after their sha256 pins; exit 1 when BK3
                    fails), generate (owl: a fixed-source run directory with
                    the source uniform in the salt of every fueled C2 bin,
                    source_rejection_fraction 1e-5, SC1-SC2), run (a worker:
                    as eigen run, with the CP2 cap gate projected from the
                    smoke), export (the D10 kernel TFM-MSRE P7 ce delayed-column
                    kernel; DC1-DC4 recorded, exit 1 on a DC1/DC2/DC4 failure),
                    merge (DC3's seed<s>m), compare (owl: DC6a)
  time-kernels      P10a (card addendum 2026-11-11, A4): banks (RB1-RB4, a
                    worker: the five P3 replicas rerun byte for byte by eigen
                    run, their delayed-born bank sites against P7a's bitwise,
                    source.h5 = the union of the five final banks at t = 0;
                    exit 1 when a check fails), generate (owl: a fixed-source
                    run directory on that source with [MeshBorn, Mesh, Time]
                    and [MeshBorn, Mesh, LifetimeMoment(2)] x nu-fission on C2
                    and C1, the P2 time edges; pilot 1e5 x 20 or production
                    N/100 x 100 from the coverage record), run (a worker: as
                    delayed-columns run, CT2 cap gate from the pilot), export
                    (one mesh: the kernel TFM-MSRE P10 ce fixed-source kernel;
                    TK1, TK2, TK4 judged, TK5 reported; exit 1 on a failure),
                    coverage (owl: N per seed from the pilot, CT2; exit 1 when
                    CT2 stops)
  salt              P11a/P11b (card addendum 2026-11-20): record (owl, no
                    transport: SV1 c1 and c2 regenerate byte for byte, SV2-SV6
                    on the four salt-variant decks of
                    scripts/msre_deck_c1.py generate --variant
                    c2-sc|c2-sp|c2-sa|c2-sb, SV8 reactors/ unchanged; SF1, SF7
                    reported -> salt_record.json, manifest.json; exit 1 when a
                    criterion fails), baseline (the stage-1 readings of a
                    variant's salt-baseline run: k, IFP beta and Lambda,
                    leakage, entropy, lost particles, k in [0.85, 1.15];
                    exit 1 when a check fails)

Salt variants (P11a): eigen generate|run|export|analyze and delayed-columns
banks|generate|run|export|merge accept a salt-variant deck of c2 only through
--deck-record (its variant record, sha256 pinned in VARIANT_RECORD_PINS; the
deck must carry the record's five sha256 and differ from c2 in materials 11
and 32 only). Such specs, run records, exports, bank and gate records carry
'deck_variant' and of_record false; c2's default path is unchanged. The
budget salt-baseline (I5's 2e5 x 250, 50 inactive, seed 1, --tallies
baseline: IFP and decay only, build necluster) is for variant decks only;
eigen analyze --xb1-baseline takes it as the variant's XB1 reference (the
P1 --baseline-record is refused for variant replicas).

Paper-H limits (card TASK-20261121-03 P1b; opt-in, every default unchanged):
the eigen budget production-h (= production: 1e5 x 150, 50 inactive; seeds of
record 1-20; --build necluster only; eigen run --site necluster only; of record
with --tallies full-bt) and the tally set full-bt (= full plus, per mesh C2 and
C1, M_bt_mom = [DelayedGroupBorn(0..6), MeshBorn, Mesh, LifetimeMoment(2)] x
[nu-fission, prompt-nu-fission] and M_bt_del_mom = [..., DelayedGroup(1..6),
LifetimeMoment(2)] x delayed-nu-fission, collision estimator, tally ids mesh
base + 9 and + 10). A full-bt export adds M_bt_nu_fission_mom,
M_bt_prompt_nu_fission_mom (born type, moment, dest, born) and
M_bt_delayed_nu_fission_mom (born type, moment, dest, born, family), mean and
std, the manifest keys tally_set, born_type_moment_arrays and
bt_moment_tallies, and the identity (e): their born-type sums equal M_X_mom
within 1e-12 of each moment order's abs max. eigen analyze of production-h
replicas is of record with seeds 1-20 and the neutrality pair (full-bt, full)
of the neutrality budget (N-M1). The budget production-h-60 (card TASK-20261127-01
P4; = production-h: seeds of record 21-60, deck c3 only, --build necluster and
--site necluster only, of record with --tallies full-bt; its spec's h_budget
carries extended_set {task, extends: production-h, seeds: [21, 60]}) extends the
20: eigen analyze of production-h seeds 1-20 plus production-h-60 seeds 21-60,
each of record, with the N-M1 pair is of record; seeds 1-20 stay under
production-h.

Deck c3 (card addendum 2026-11-22, P12a; c2 stays the default): --deck
reactors/MSRE-OpenMC_c3 (identified by its five sha256 in DECK_PINS['c3'] in
that directory; the same bytes elsewhere are the P11a c2-sa variant deck,
entered only through its record, and --deck-record with c3 is refused) selects
deck c3 in intake (I1 on c3, c0, c1, c2, the recipe and the deck commit; I3's
salt check: only materials 11 and 32 differ from c2), baseline generate|run|
record (I6 only; its I5 is Sa's salt-baseline, Q66: the readings record pinned
in C3_I5_PINS; tnas cap 2 h), eigen generate (production, neutrality,
production-h), delayed-columns and time-kernels (banks: --run SEED RUN_DIR, the
c3 production runs read in place, RB2 against --dc-banks, the c3 bank record).
Every c3 artifact carries deck_label 'c3' (c2 artifacts no new key); c3
transport runs at --site necluster only; eigen analyze refuses replicas of two
decks, takes --xb1-baseline (Sa's salt-baseline run, deck sha256 c3's) and a c3
baseline record, and writes a c3 gate record of record only when c2's rule and
every R1-R8 condition hold.

Conventions:
  * meshes C2 and C1 (card def. D2): CylindricalMesh, origin (0, 0, 0), one
    azimuthal bin [0, 2 pi); flat index d = ir + nr*iz (OpenMC structured
    mesh order, r fastest); C1's edges are C2's doubles (C1 is nested in C2);
  * salt = material 11 (def. D2); the sample-basket mixture is material 32.
    Q20 is answered (owner, 2026-10-14): the basket salt is counted from P6
    on as V_salt_eq = V11 + phi_32 V32 (phi_32 = 0.1292957219416082). P1's
    volume record holds V11, V32 and V_salt_eq, and P1's fueled bins use V11
    (V11 > 1e-9 V_bin, def. D2 as amended);
  * comparisons use abs-max or stated denominators; every threshold is the
    card's (P1 criteria; addendum 2026-10-13 sections 2-3; addendum
    2026-10-14 sections 3-4: I4 by method E and H-X, the fueled-bin
    threshold, Q20, Q22);
  * tnas cap of P1: 5 h (18000 s; owner, 2026-10-14, raised from the card's
    4 h after the I4 stop), the default of `baseline run` and `baseline
    record` --cap-s;
  * outputs are append-only (fresh directories); records and manifests are
    written last and atomically; JSON has no NaN (None instead).

The tool imports tools/tfm_b.py, tools/tfm_c.py and tools/tfm_provenance.py
unchanged, and eigen analyze tools/tfm_b_p3.py (unchanged) and msrnoise.tfm.
openmc (python API, openmc.lib) and h5py are imported lazily.

P2 conventions (card TASK-20261012-04 P2, defs D1-D3, D10, D11):
  * meshes C2 (mesh id 1) and C1 (id 2), OpenMC CylindricalMesh, flat index
    d = ir + nr*(iphi + nphi*iz) (one azimuthal bin: d = ir + nr*iz); the npz
    keys of mesh M carry the prefix M_; matrices (dest, born);
  * the run is one of two named builds (card addendum 2026-10-18, P3a):
    p7b2 (openmc-p7b, fact O1, P0-P2) or necluster (the cluster worker build
    NECLUSTER_BUILD of tools/tfm_c.py, from P3 on), with the
    birth-inheritance opt-in on, ENDF/B-VII.1 (2789cb61...), 12 threads, at
    the site tnas or necluster (host label 'necluster worker K'; a necluster
    record writes the account home and the account name as '~');
  * the export carries per mesh the P1 volume record's bin volumes, salt
    volumes (V11) and fueled bins (V11 > 1e-9 V_bin) and records the E3
    identities; python -m msrnoise.tfm re-checks them;
  * eigen analyze's gate record: analysis/{analysis.json, analysis.md,
    gates.json} and manifest.json (kind msre_gates_v1, phase TFM-MSRE P3;
    build with its name), accepted by msrnoise.tfm.validate.load_gate_record
    when R2-R4 pass (necluster records: XB1 too).
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import tfm_provenance as P  # noqa: E402  (shared provenance helpers, unchanged)
import tfm_b as B  # noqa: E402  (tool of record, unchanged: settings writer, IFP tallies, run)
import tfm_c as C  # noqa: E402  (tool of record, unchanged: build pins, opt-in line)

ROOT = _TOOLS.parent
TASK = 'TASK-20261012-04'
PHASE = 'TFM-MSRE P1'
ARTIFACT_SCHEMA_VERSION = 1
KIND_INTAKE = 'msre intake record'
KIND_VOLUME = 'msre volume record'
KIND_SPEC = 'msre baseline run spec'
KIND_RUN_EXTRA = 'msre baseline run record'
KIND_BASELINE = 'msre baseline record'
INTAKE_JSON, VOLUME_JSON, VOLUME_NPZ = 'intake.json', 'volume_record.json', 'volumes.npz'
SPEC_JSON, RUN_EXTRA, BASELINE_JSON, MANIFEST = ('msre_baseline_spec.json', 'run_extra.json',
                                                 'baseline_record.json', 'manifest.json')
EXIT_REFUSED = 3
TOOL_SHA256 = None   # set at the bottom: sha256 of this file as imported

# ------------------------------------------------------------- the decks (I1)

DECK_FILES = ('geometry.xml', 'materials.xml', 'plots.xml', 'settings.xml', 'tallies.xml')
_C0_COMMON = {'plots.xml': '01bf0ff8d8c16879728081b99b94dbc5a3e8cfd7e72e531d6842e72c838bde72',
              'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8',
              'tallies.xml': 'c5253ec838a9854c1ec83093b057623a73cb1d2d031eaeee88abf1e3a048adf1'}
_C0_COMMON_BLOBS = {'plots.xml': '7ab555b9f1b20c8db3659f4df5b2e45d0bc4697c',
                    'settings.xml': 'cd0f790772a34114db20ba10626f41b8f33befbb',
                    'tallies.xml': '9ad47d569272270fa8d5f3cf3302f0a369848ff7'}
_GEOM_C12 = 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe'
_GEOM_C12_BLOB = 'd4b9b258590b3cbbfa980205119cd0f39adace81'
DECK_PINS = {    # sha256 (card fact D1, addendum X1) and git blob ids
    'c2': {'geometry.xml': _GEOM_C12,
           'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
           **_C0_COMMON},
    'c1': {'geometry.xml': _GEOM_C12,
           'materials.xml': 'ef45aba3d6526d9cd4df7ab541079c3d8e1c539624e68ed05bbb91e9a090ef8f',
           **_C0_COMMON},
    'c0': {'geometry.xml': 'dc817ac08b2871b601b1fff4ba00d1ec915c2b3dd11987cdc352e389554c7799',
           'materials.xml': '347ba6195ab6a19415ef2b4b5d49393d3be324240ef4d767794cd5bf0ee72114',
           **_C0_COMMON},
}
DECK_BLOBS = {
    'c2': {'geometry.xml': _GEOM_C12_BLOB,
           'materials.xml': '38ebf450a337abc5f8a2fd4fb5f3f0a2637553c0', **_C0_COMMON_BLOBS},
    'c1': {'geometry.xml': _GEOM_C12_BLOB,
           'materials.xml': '5a7effcd0734ac0dcaf850b4e4f6f0d3e10bb984', **_C0_COMMON_BLOBS},
    'c0': {'geometry.xml': 'e036da811827d0a473d4365aa161da0682e57cae',
           'materials.xml': '0eaa60506dd4863ae0cef83a275525c672925274', **_C0_COMMON_BLOBS},
}
DECK_COMMITS = {'c0': 'ba60ff03b3a2fe9d9bd593408d4ad3c99b03b374',
                'c1': 'b46626642671ce6fef80f3dde0d5b9838ad9ba9f',
                'c2': '87def0025c97949c401e162a1e607a5435ad3850'}
DECK_ROLES = {'c2': 'the deck of record (card D0 as amended, addendum 2026-10-13)',
              'c0': "the parent: the owner's deck as committed in ba60ff0 (history)",
              'c1': 'the design-value variant (b466266), not taken in (addendum (f), Q21)'}
# deck c3 (card addendum 2026-11-22, P12a; owner Q65-Q74 defaults, 2026-11-23): the five files
# of the P11a c2-sa variant deck byte for byte (card G3), at reactors/MSRE-OpenMC_c3 (Q70). The
# tool identifies it by its sha256 and that directory (the same bytes under 00runs/ are the P11a
# variant deck, entered only through its record); c2 stays the default deck (Q74).
DECK_PINS['c3'] = {'geometry.xml': _GEOM_C12,
                   'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
                   **_C0_COMMON}
DECK_BLOBS['c3'] = {'geometry.xml': _GEOM_C12_BLOB,
                    'materials.xml': '26fdfb1fd6c500e0725d8c8ae7fdfeef64475aec',
                    **_C0_COMMON_BLOBS}
DECK_COMMITS['c3'] = '3bfd3d0d8a7337cffd03f45d8256677323d594a8'   # the deck commit (card C3:
#                                  reactors/MSRE-OpenMC_c3 committed alone first)
DECK_ROLES['c3'] = ('the deck of record from P12 (card addendum 2026-11-22, Q70): the c2-sa '
                    'recipe, byte for byte the P11a variant deck')
C3_DIR = ROOT / 'reactors' / 'MSRE-OpenMC_c3'
C3_REL = 'reactors/MSRE-OpenMC_c3'
PHASE_P12 = 'TFM-MSRE P12a'
DECK_LABEL = 'deck_label'        # key of c3's specs, run records, exports and records (c2: absent)
# The 2026-10-12 wording, kept byte for byte: V7
# (tests/test_tfm_msre_p1.py::test_records_intake_reproduces) compares a new intake's `origin` with the intake
# of record (REV-c8d3bc0-01). The decks are offered under MPL-2.0 since 2026-11-27 (README, "License",
# "Reactor decks").
ORIGIN = 'unconfirmed; not offered under MPL-2.0 until confirmed (owner, 2026-10-12)'
OWNER_DECK_DECISION = (
    "2026-10-13, owner decisions (AskUserQuestion) on P0's k shift: \"c0 salt + c1 fixes\" "
    "(declined \"c1 design values, proceed\", \"Hold P1 for as-run data\"): a deck c2 = c1's "
    "geometry, temperature, rod, basket and shield fixes with c0's salt exactly (composition, "
    "0.6% fluorine deficit, density 2.3275 g/cm3, U-234/U-236) at 922.039 K (\"c0 salt exactly, "
    "922 K (Recommended)\"; declined \"c0 salt, F balanced\", \"c0 salt at 900 K\"); thermal "
    "shield \"Mix everywhere\" (declined \"Water only on top (Recommended)\"). c1 (b466266) stays "
    "as the design-value variant; P1 runs on c2. (card execution record)")
P0_DIR = ROOT / '00runs' / 'tfm_msre' / '2026-10-13' / 'p0-r2'
P0_RECORDS = {   # P0's c2 records (addendum X6, X7), pinned by sha256
    'corrections': ('corrections.json',
                    '968e3ecee22a07a9196eaab5b1f5b4c2de531343d646562167fd15c69079cfd7'),
    'check': ('check-c2-r2/check.json',
              '24309dc44deefce250353b1e48c9e010bdb9b6ed04d01ca93e3ca552e8cee07f'),
    'dt_record': ('dt_record-r2/dt_record.json',
                  '5cc8d482b6248eb56db712466f5f5140be94f94b247a52e6053a963f6ff5772e'),
}
X6_K, X6_K_SD = 0.9907012, 0.0002877                # P0 DT2 on c2 (addendum X6)
X6_RATES = {'inactive': 11411.6, 'active': 5690.4}  # particles/s, IFP tallies, tnas, 12 threads

# ------------------------------------------------------- nuclear data (I2)

XS_OF_RECORD = Path('/opt/OpenMC_DATA/endfb-vii.1-hdf5/cross_sections.xml')
XS_LIBRARIES = {
    'endfb-vii.1': XS_OF_RECORD,
    'endfb-vii.1 cross_sections2.xml': Path('/opt/OpenMC_DATA/endfb-vii.1-hdf5/'
                                            'cross_sections2.xml'),
    'endfb-viii.0': Path('/opt/OpenMC_DATA/endfb-viii.0-hdf5/cross_sections.xml'),
}
XS_OF_RECORD_KEY = 'endfb-vii.1'
EXPECTED_COUNTS = {'nuclides': 78, 'sab': 2}

# --------------------------------------------------------------- geometry (I3)

EXPECTED_GEOMETRY = {'cells': 4317, 'surfaces': 16212, 'lattices': 1, 'materials': 14}
LATTICE = {'id': 1334, 'dimension': [29, 29], 'pitch': [5.08, 5.08],
           'lower_left': [-73.66, -73.66]}
SALT, BASKET = 11, 32
ROOT_SALT_CLASSES = {4276: 'gap', 4278: 'downcomer', 4320: 'upper head', 4321: 'lower head'}
ROD_POSITIONS = ((5.08, 5.08), (-5.08, -5.08), (-5.08, 5.08))     # CR3 rods 1-3 (P0 record)
BASKET_POSITION = (5.08, -5.08)                                    # CR5, Q18 default
BASKET_CELLS = (2336, 2337, 2340, 2341)                            # addendum X4
THIMBLE_BOTTOM = 6.35                                              # in-core thimble bottom, cm
CLASSES = ('lattice fuel', 'gap', 'downcomer', 'upper head', 'lower head', 'below thimbles',
           'basket mixture')
FUEL_EXTENT = {'z_min': -24.9468, 'z_max': 194.9738, 'r_max': 73.66, 'tol_cm': 1e-4,
               'r_rtol': 1e-12}
PROBE_DELTA = 1e-6
QUADRIC_CYL_TOL = 1e-12

# --------------------------------------------------------------- meshes (D2)

TWO_PI = 2.0 * math.pi
CORE_TOP = 170.027


def c2_edges() -> tuple[list, list]:
    """C2's r and z edges (card def. D2): r 0, 7, ..., 63, 70.485, 71.12, 73.66;
    z -25, -18.75, -12.5, -6.25, 0, the core edges (170.027*j)/20 for j = 1..19,
    170.027, 176.27025, 182.5135, 188.75675, 195 (4 + 20 + 4 layers)."""
    r = [7.0 * i for i in range(10)] + [70.485, 71.12, 73.66]
    z = ([-25.0, -18.75, -12.5, -6.25, 0.0] + [CORE_TOP * j / 20 for j in range(1, 20)]
         + [CORE_TOP, 176.27025, 182.5135, 188.75675, 195.0])
    return r, z


def mesh_defs() -> dict:
    """C2, C1 (C2's doubles at shared positions) and the envelope mesh E."""
    r2, z2 = c2_edges()
    r1 = [r2[i] for i in (0, 2, 4, 6, 8, 10, 11, 12)]
    z1 = z2[::2]
    out = {}
    for key, r, z, role in (
            ('C2', r2, z2, 'gate mesh (card def. D2): 10 core rings, can, downcomer; '
                           '4 + 20 + 4 layers'),
            ('C1', r1, z1, 'exchange mesh (card def. D2): 5 core rings, can, downcomer; '
                           '2 + 10 + 2 layers; edges are C2 doubles'),
            ('E', [0.0, 73.66, 156.21], [-89.814, -25.0, 195.0, 291.18600000000004],
             'envelope (I3 ray cross-check, reported): bin (ir 0, iz 1) is the C2 footprint; '
             'the other bins cover the rest of the model (r <= 156.21, z in [-89.814, '
             '291.18600000000004])')):
        nr, nz = len(r) - 1, len(z) - 1
        out[key] = {'key': key, 'type': 'cylindrical', 'role': role, 'origin': [0.0, 0.0, 0.0],
                    'r_edges': r, 'phi_edges': [0.0, TWO_PI], 'z_edges': z, 'nr': nr,
                    'nphi': 1, 'nz': nz, 'n_bins': nr * nz,
                    'flat_index': 'd = ir + nr*iz (phi one bin; OpenMC structured mesh order, '
                                  'r fastest)'}
    return out


def bin_classes(key: str) -> dict:
    """Bin classes of C2 / C1 (card def. D2): flat bin lists."""
    m = mesh_defs()[key]
    nr = m['nr']
    if key == 'C2':
        lh, core, uh, n_core_rings = range(0, 4), range(4, 24), range(24, 28), 10
    elif key == 'C1':
        lh, core, uh, n_core_rings = range(0, 2), range(2, 12), range(12, 14), 5
    else:
        raise ValueError(f'no bin classes for mesh {key}')
    can, dc = n_core_rings, n_core_rings + 1
    return {'lower_head': [ir + nr * iz for iz in lh for ir in range(nr)],
            'core_rings': [ir + nr * iz for iz in core for ir in range(n_core_rings)],
            'can': [can + nr * iz for iz in core],
            'downcomer': [dc + nr * iz for iz in core],
            'upper_head': [ir + nr * iz for iz in uh for ir in range(nr)],
            'core_layers_iz': [core.start, core.stop - 1], 'n_core_rings': n_core_rings}


def analytic_bin_volumes(m: dict) -> np.ndarray:
    r, z = np.asarray(m['r_edges']), np.asarray(m['z_edges'])
    ring = 0.5 * (r[1:] ** 2 - r[:-1] ** 2) * TWO_PI
    return (ring[None, :] * np.diff(z)[:, None]).ravel()      # (iz, ir) -> d = ir + nr*iz


ENTROPY_MESH = {'id': 100, 'dimension': [16, 16, 22], 'lower_left': [-73.66, -73.66, -25.0],
                'upper_right': [73.66, 73.66, 195.0]}          # card def. D3 (RegularMesh)

# --------------------------------------------------------------- volumes (I4)

RAYS_N = 4_000_000
DOWNCOMER_REF = 196431.0                 # fact D6 (card), cm^3
CHECK_A_RTOL = 1e-3
CHECK_B_FRAC, CHECK_B_RTOL = 1e-4, 5e-3
CHECK_C_RTOL = 5e-3
ROUNDOFF_SALT_FRAC = 1e-6                # reported: 0 < V11 < 1e-6 x bin volume
FL5 = {'eps': 1e-10, 'lambda_per_s': 3.01, 'omega_rad_s': 1.0, 'tau_circ_s': 25.2,
       'flag_below': 0.008}
MAX_MATERIALS = 8

# --------------------------------------------------------------- baselines (I5, I6)

BUDGETS = {'i5': {'particles': 200000, 'batches': 250, 'inactive': 50, 'seed': 1},
           'i6': {'particles': 200000, 'batches': 150, 'inactive': 50, 'seed': 2}}
BASELINE_TALLIES = ('ifp', 'ifp_dg', 'decay')       # tools/tfm_b.py EIGEN_TALLIES (global set)
BUILD_RECORD = ROOT / '00runs' / 'tfm_c' / '2026-10-08' / 'p7b2-build' / 'build_record.json'
RUN_THREADS = '12'
PREFLIGHT = {'load_max': 2.0, 'poll_s': 15, 'wait_s': 300}
CAP_S = 4 * 3600.0                # card P1: tnas wall above 4 h is a stop (the original rule)
OWNER_CAP_S = 5 * 3600.0          # owner 2026-10-14: P1's cap raised to 5 h after the I4 stop;
                                  # the --cap-s default (the runs of record passed it)
LOST_PATTERNS = ('could not be located', 'Could not find the cell', "Couldn't find particle",
                 'Cannot reflect particle', 'Maximum number of lost particles')
K_BANDS = (0.02, 0.05)
ENTROPY_WINDOW = (26, 50)          # batches, 1-based inclusive
ENTROPY_NSD = 3.0
Z_RECORD = 3.0


# ================================================================ helpers

def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


def _dumps(obj) -> str:
    return B._dumps(obj)


def _write_json(path: Path, obj) -> None:
    P.write_atomic(path, _dumps(obj))


def _fresh_dir(path, create=True) -> Path:
    path = Path(path)
    if path.exists():
        _require(path.is_dir() and not any(path.iterdir()),
                 f'{path} exists and is not empty; outputs are append-only, choose a fresh '
                 'directory')
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _git_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _git(repo, *args):
    """stdout of a read-only git query (environment without GIT_*), or None."""
    try:
        out = subprocess.run(['git', '--no-optional-locks', '-C', str(repo), *args],
                             capture_output=True, text=True, env=_git_env())
    except OSError:
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def blob_id(path) -> str:
    """git's blob id: sha1 of b'blob <len>' NUL + the bytes."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _tool_record() -> dict:
    files = {}
    for name in ('tfm_msre.py', 'tfm_b.py', 'tfm_c.py', 'tfm_provenance.py'):
        p = _TOOLS / name
        files[name] = P.sha256(p) if p.is_file() else None
    return {'path': str(Path(__file__).resolve()), 'sha256_at_import': TOOL_SHA256,
            'tools_sha256': files, 'repo': P.exporter_identity(__file__)}


def _host_record() -> dict:
    rec = C.host_record()
    rec['python'] = sys.version.split()[0]
    return rec


def _manifest(out_dir: Path, kind: str, names, extra=None) -> None:
    man = {'kind': kind + ' manifest', 'task': TASK, 'phase': PHASE,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION,
           'files_sha256': {n: P.sha256(out_dir / n) for n in names}, 'written': P.now()}
    man.update(extra or {})
    _write_json(out_dir / MANIFEST, man)


def _rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


# ================================================================ I1

def deck_record(label: str, deck_dir) -> dict:
    """sha256 and blob id of a deck's five files, against the pins and git."""
    deck_dir = Path(deck_dir)
    _require(deck_dir.is_dir(), f'deck {label}: {deck_dir} not found')
    files, extra = {}, sorted(p.name for p in deck_dir.iterdir() if p.name not in DECK_FILES)
    for n in DECK_FILES:
        p = deck_dir / n
        files[n] = ({'sha256': P.sha256(p), 'blob': blob_id(p)} if p.is_file()
                    else {'sha256': None, 'blob': None})
    rec = {'deck': label, 'role': DECK_ROLES[label], 'path': _rel(deck_dir),
           'commit': DECK_COMMITS[label], 'files': files, 'extra_files': extra,
           'origin': ORIGIN}
    rec['sha256_equal_pins'] = all(files[n]['sha256'] == DECK_PINS[label][n] for n in DECK_FILES)
    rec['blob_equal_pins'] = all(files[n]['blob'] == DECK_BLOBS[label][n] for n in DECK_FILES)
    tree = _git(deck_dir, 'ls-tree', 'HEAD', '--', '.')
    if tree is None:
        rec['git_ls_tree'] = None
    else:
        got = {}
        for line in tree.splitlines():
            meta, name = line.split('\t', 1)
            got[Path(name).name] = meta.split()[2]
        rec['git_ls_tree'] = {'head': _git(deck_dir, 'rev-parse', 'HEAD'), 'blobs': got,
                              'equal': all(got.get(n) == files[n]['blob'] for n in DECK_FILES)}
    rec['pass'] = bool(rec['sha256_equal_pins'] and rec['blob_equal_pins'] and not extra
                       and (rec['git_ls_tree'] is None or rec['git_ls_tree']['equal']))
    return rec


def deck_of_record(deck_dir) -> tuple[str, dict]:
    """(label, deck_record) of a deck given by --deck (card addendum 2026-11-22, P12a): c2 when
    its five sha256 equal c2's pins (any directory, as before P12), c3 when they equal c3's pins
    and the directory is reactors/MSRE-OpenMC_c3 of this tree; anything else is refused. The
    same bytes elsewhere are the P11a c2-sa variant deck, which enters only through its record."""
    deck = Path(deck_dir)
    dr = deck_record('c2', deck)
    if dr['sha256_equal_pins']:
        return 'c2', dr
    sha = {n: dr['files'][n]['sha256'] for n in DECK_FILES}
    if sha == DECK_PINS['c3']:
        _require(deck.resolve() == C3_DIR.resolve(),
                 f'{deck} is not the deck of record c2 (sha256 pins): it holds the bytes of deck '
                 f'c3 outside {C3_REL} (the P11a c2-sa variant deck enters only through its '
                 'record, --deck-record)')
        return 'c3', deck_record('c3', deck)
    raise ValueError(f'{deck} is not the deck of record c2 (sha256 pins) nor the deck of record '
                     f'c3 ({C3_REL} at its sha256 pins)')


def _files_sha(obj_files) -> dict | None:
    """{name: sha256} of a spec's deck['files'] ({name: {'sha256': ...}}) or of a manifest's
    deck_files_sha256 ({name: sha256}); None when absent."""
    if not isinstance(obj_files, dict) or not obj_files:
        return None
    return {n: (v.get('sha256') if isinstance(v, dict) else v) for n, v in obj_files.items()}


def artifact_deck(obj: dict, files=None) -> str:
    """The deck of a spec, run record, export manifest or record: the salt variant's id
    (deck_variant; P11a), 'c3' (deck_label 'c3' and, where given, the five sha256 of c3) or
    'c2' (no label: every artifact of P1-P11). A label without c3's files, a variant with a
    label, or c3's files without a label or variant are refused."""
    dv = obj.get('deck_variant')
    lab = obj.get(DECK_LABEL)
    fs = _files_sha(files)
    if dv is not None:
        _require(lab is None, f'an artifact of the salt variant {dv.get("variant")!r} carries the '
                 f'deck label {lab!r}')
        return dv.get('variant')
    if lab is None:
        _require(fs is None or fs != DECK_PINS['c3'], "an artifact with deck c3's files but no "
                 'deck label and no salt variant')
        return 'c2'
    _require(lab == 'c3', f'deck label {lab!r} is not c3')
    _require(fs is None or fs == DECK_PINS['c3'], "an artifact labelled c3 whose deck files are "
             "not c3's pins")
    return 'c3'


def spec_deck(spec: dict) -> str:
    """artifact_deck of an eigen, delayed-column or time-kernel spec (its deck['files'])."""
    return artifact_deck(spec, (spec.get('deck') or {}).get('files'))


def manifest_deck(man: dict) -> str:
    """artifact_deck of an export manifest (its deck_files_sha256)."""
    return artifact_deck(man, man.get('deck_files_sha256'))


def _c3_label(obj: dict, label: str) -> dict:
    """obj with deck_label 'c3' when label is c3 (c2 artifacts stay as before P12)."""
    if label == 'c3':
        obj[DECK_LABEL] = 'c3'
    return obj


def decks_sha256(decks: dict) -> dict:
    return {label: {n: (P.sha256(Path(d) / n) if (Path(d) / n).is_file() else None)
                    for n in DECK_FILES} for label, d in decks.items()}


def p0_record(key: str, p0_dir) -> dict:
    name, pin = P0_RECORDS[key]
    p = Path(p0_dir) / name
    _require(p.is_file(), f'P0 record {p} not found')
    sha = P.sha256(p)
    return {'path': _rel(p), 'sha256': sha, 'sha256_expected': pin, 'equal': sha == pin}


def i1_provenance(decks: dict, p0_dir) -> dict:
    recs = {label: deck_record(label, d) for label, d in decks.items()}
    corr = p0_record('corrections', p0_dir)
    data = json.loads((Path(p0_dir) / P0_RECORDS['corrections'][0]).read_text())
    corr['variant'] = data.get('variant')
    corr['c2_sha256_in_record'] = (data.get('c2') or {}).get('sha256')
    corr['c0_sha256_in_record'] = (data.get('c0') or {}).get('sha256')
    corr['record_matches_decks'] = bool(
        corr['c2_sha256_in_record'] == DECK_PINS['c2']
        and corr['c0_sha256_in_record'] == DECK_PINS['c0'])
    gen = _git(ROOT, 'rev-parse', '--verify', DECK_COMMITS['c2'] + '^{commit}')
    generator = {'commit': DECK_COMMITS['c2'], 'resolved': gen,
                 'command': 'scripts/msre_deck_c1.py generate --variant c2',
                 'subject': _git(ROOT, 'log', '-1', '--format=%s', DECK_COMMITS['c2'])}
    rec = {'decks': recs, 'parent': 'c0', 'of_record': 'c2', 'design_value_variant': 'c1',
           'p0_corrections_record': corr, 'generator': generator,
           'owner_deck_decision': OWNER_DECK_DECISION,
           'origin': {k: ORIGIN for k in ('c0', 'c1', 'c2')},
           'decks_sha256_before': decks_sha256(decks)}
    rec['pass'] = bool(all(r['pass'] for r in recs.values()) and corr['equal']
                       and corr['variant'] == 'c2' and corr['record_matches_decks'])
    return rec


# ================================================================ I2

def _material_temperatures(materials_root) -> dict:
    out = {}
    for m in materials_root.findall('material'):
        t = m.get('temperature')
        out[int(m.get('id'))] = {'name': m.get('name'), 'temperature_attr': t,
                                 'temperature_K': None if t is None else float(t),
                                 'nuclides': [n.get('name') for n in m.findall('nuclide')],
                                 'sab': [s.get('name') for s in m.findall('sab')]}
    return out


def bracket(temps, t) -> dict:
    """The tabulated temperatures bracketing t: the largest <= t and the
    smallest >= t; bracketed iff both exist."""
    lo = [x for x in temps if x <= t]
    hi = [x for x in temps if x >= t]
    lo_t = max(lo) if lo else None
    hi_t = min(hi) if hi else None
    return {'T': t, 'lower': lo_t, 'upper': hi_t,
            'bracketed': lo_t is not None and hi_t is not None}


def _data_temperatures(path: Path, name: str) -> dict:
    import h5py
    with h5py.File(path, 'r') as f:
        _require(name in f, f'{path}: no group {name}')
        g = f[name]
        kts = g['kTs']
        names = sorted(kts.keys(), key=lambda s: float(s.rstrip('K')))
        temps = [int(s.rstrip('K')) if s.rstrip('K').isdigit() else float(s.rstrip('K'))
                 for s in names]
        kt = {s: float(kts[s][()]) for s in names}
        zero_k = bool('energy' in g and '0K' in g['energy'])
        filetype = f.attrs.get('filetype')
    return {'temperatures_K': temps, 'kT_eV': kt, 'elastic_0K': zero_k,
            'filetype': filetype.decode() if isinstance(filetype, bytes) else str(filetype)}


def library_coverage(xs_path: Path, mats: dict, hash_files: bool) -> dict:
    """Every nuclide and S(a,b) table of the deck in one library index: in the
    index, file present, tabulated temperatures, and per (material, name) the
    bracketing temperatures."""
    xs_path = Path(xs_path)
    rec = {'path': str(xs_path), 'exists': xs_path.is_file()}
    if not rec['exists']:
        return dict(rec, complete=False)
    rec['sha256'] = P.sha256(xs_path)
    root = ET.parse(xs_path).getroot()
    base = xs_path.parent
    dnode = root.find('directory')
    if dnode is not None and dnode.text:
        base = (xs_path.parent / dnode.text.strip())
    rec['directory'] = str(base)
    index = {}
    for lib in root.findall('library'):
        for name in (lib.get('materials') or '').split():
            index.setdefault((lib.get('type'), name), lib.get('path'))
    nuclides = sorted({n for m in mats.values() for n in m['nuclides']})
    sabs = sorted({s for m in mats.values() for s in m['sab']})
    entries = {}
    for kind, names in (('neutron', nuclides), ('thermal', sabs)):
        for name in names:
            path = index.get((kind, name))
            e = {'type': kind, 'in_index': path is not None, 'index_path': path}
            full = (base / path) if path else None
            e['file_exists'] = bool(full is not None and full.is_file())
            e['present'] = bool(e['in_index'] and e['file_exists'])
            if e['present']:
                e['file'] = str(full)
                e.update(_data_temperatures(full, name))
                if hash_files:
                    e['sha256'] = P.sha256(full)
                    e['size_bytes'] = full.stat().st_size
            entries[name] = e
    brackets, unbracketed = {}, []
    for mid, m in sorted(mats.items()):
        t = m['temperature_K']
        row = {}
        for name in m['nuclides'] + m['sab']:
            e = entries[name]
            if t is None or not e['present']:
                row[name] = {'T': t, 'bracketed': False,
                             'reason': 'no material temperature' if t is None else 'missing'}
            else:
                row[name] = bracket(e['temperatures_K'], t)
            if not row[name]['bracketed']:
                unbracketed.append([mid, name])
        brackets[str(mid)] = {'material': m['name'], 'temperature_K': t, 'names': row}
    n_nuc = sum(entries[n]['present'] for n in nuclides)
    n_sab = sum(entries[s]['present'] for s in sabs)
    rec.update({'nuclides': {'present': n_nuc, 'of': len(nuclides),
                             'missing': [n for n in nuclides if not entries[n]['present']],
                             'not_in_index': [n for n in nuclides if not entries[n]['in_index']],
                             'index_entry_without_file': [n for n in nuclides
                                                          if entries[n]['in_index']
                                                          and not entries[n]['file_exists']]},
                'sab': {'present': n_sab, 'of': len(sabs),
                        'missing': [s for s in sabs if not entries[s]['present']]},
                'entries': entries, 'brackets': brackets, 'unbracketed': unbracketed})
    rec['complete'] = bool(n_nuc == len(nuclides) and n_sab == len(sabs) and not unbracketed)
    return rec


def _bracket_summary(cov: dict) -> dict:
    """Distinct (temperature, kind) -> set of brackets, for reading."""
    out = {}
    for mid, b in cov['brackets'].items():
        for name, x in b['names'].items():
            kind = cov['entries'][name]['type']
            key = f'{x["T"]} K {kind}' + (f' {name}' if kind == 'thermal' else '')
            out.setdefault(key, set()).add((x.get('lower'), x.get('upper')))
    return {k: sorted([list(v) for v in s], key=str) for k, s in sorted(out.items())}


def i2_data(materials_xml: Path, libraries: dict) -> dict:
    mats = _material_temperatures(ET.parse(materials_xml).getroot())
    nuclides = sorted({n for m in mats.values() for n in m['nuclides']})
    sabs = sorted({s for m in mats.values() for s in m['sab']})
    libs = {}
    for key, path in libraries.items():
        cov = library_coverage(path, mats, hash_files=(key == XS_OF_RECORD_KEY))
        if cov.get('exists'):
            cov['bracket_summary'] = _bracket_summary(cov)
        libs[key] = cov
    rec_lib = libs[XS_OF_RECORD_KEY]
    rec = {'materials': {str(k): {kk: vv for kk, vv in v.items() if kk != 'nuclides'}
                         | {'n_nuclides': len(v['nuclides'])} for k, v in mats.items()},
           'n_distinct_nuclides': len(nuclides), 'sab_tables': sabs,
           'expected_counts': EXPECTED_COUNTS, 'libraries': libs,
           'library_of_record': XS_OF_RECORD_KEY,
           'library_of_record_sha256_expected': C.XS_SHA256}
    rec['pass'] = bool(rec_lib.get('complete') and rec_lib.get('sha256') == C.XS_SHA256
                       and len(nuclides) == EXPECTED_COUNTS['nuclides']
                       and len(sabs) == EXPECTED_COUNTS['sab'])
    rec['stop'] = not rec['pass']
    rec['reading'] = ('VII.1 complete' if rec['pass'] else
                      'STOP: the library of record misses a nuclide, an S(a,b) table or a '
                      'bracketing temperature (card P1 I2)')
    if rec_lib.get('complete'):
        rec['data_files_sha256'] = {n: rec_lib['entries'][n]['sha256']
                                    for n in nuclides + sabs}
    return rec


# ================================================================ I3

def _parse_geometry(path: Path) -> dict:
    root = ET.parse(path).getroot()
    cells = {}
    for c in root.findall('cell'):
        cid = int(c.get('id'))
        cells[cid] = {'id': cid, 'universe': int(c.get('universe', '0')),
                      'material': c.get('material'), 'fill': c.get('fill'),
                      'region': c.get('region'), 'translation': c.get('translation'),
                      'name': c.get('name')}
    lattices = {}
    for lat in root.findall('lattice'):
        rows = [r.split() for r in (lat.findtext('universes') or '').splitlines() if r.strip()]
        lattices[int(lat.get('id'))] = {
            'id': int(lat.get('id')), 'dimension': [int(x) for x in lat.findtext(
                'dimension').split()], 'pitch': [float(x) for x in lat.findtext('pitch').split()],
            'lower_left': [float(x) for x in lat.findtext('lower_left').split()],
            'outer': int(lat.findtext('outer')) if lat.findtext('outer') else None,
            'rows': [[int(u) for u in r] for r in rows]}
    return {'cells': cells, 'lattices': lattices,
            'n_cells': len(root.findall('cell')), 'n_surfaces': len(root.findall('surface')),
            'n_lattices': len(root.findall('lattice'))}


def _universe_tree(g: dict):
    """Root universe, cells per universe, and the referenced universes."""
    by_u = {}
    for c in g['cells'].values():
        by_u.setdefault(c['universe'], []).append(c['id'])
    referenced = set()
    for c in g['cells'].values():
        if c['fill'] is not None:
            f = int(c['fill'])
            if f in g['lattices']:
                lat = g['lattices'][f]
                referenced.update(u for r in lat['rows'] for u in r)
                if lat['outer'] is not None:
                    referenced.add(lat['outer'])
            else:
                referenced.add(f)
    roots = sorted(set(by_u) - referenced)
    return roots, by_u, referenced


def _lattice_center(lat: dict, row: int, col: int) -> tuple[float, float]:
    """Center of the element in XML row `row` (row 0 = top, highest y) and
    column `col` (lowest x first)."""
    ny = lat['dimension'][1]
    x = lat['lower_left'][0] + (col + 0.5) * lat['pitch'][0]
    y = lat['lower_left'][1] + (ny - 1 - row + 0.5) * lat['pitch'][1]
    return x, y


def _near(p, q, tol=1e-9) -> bool:
    return abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol


def salt_paths(g: dict) -> tuple[dict, dict]:
    """Every root-to-cell path of the salt-bearing cells (material 11 or 32).
    A path is a list of steps: ('cell', id), ('lattice', id, row, col, x, y)
    or ('lattice_outer', id)."""
    roots, by_u, _ = _universe_tree(g)
    _require(len(roots) == 1, f'expected one root universe, found {roots}')
    paths = {}

    def walk(u, path):
        for cid in by_u.get(u, ()):
            c = g['cells'][cid]
            p = path + [('cell', cid)]
            if c['material'] is not None:
                if c['material'] in (str(SALT), str(BASKET)):
                    paths.setdefault(cid, []).append(p)
            elif c['fill'] is not None:
                f = int(c['fill'])
                if f in g['lattices']:
                    lat = g['lattices'][f]
                    for ri, row in enumerate(lat['rows']):
                        for ci, uu in enumerate(row):
                            x, y = _lattice_center(lat, ri, ci)
                            walk(uu, p + [('lattice', f, ri, ci, x, y)])
                    if lat['outer'] is not None:
                        walk(lat['outer'], p + [('lattice_outer', f)])
                else:
                    walk(f, p)
    walk(roots[0], [])
    return paths, {'root_universe': roots[0], 'n_universes': len(by_u)}


def _bbox_list(bb) -> list:
    return [[float(x) for x in bb.lower_left], [float(x) for x in bb.upper_right]]


def radial_bound(region) -> float:
    """An upper bound of r = sqrt(x^2 + y^2) on a region: the radius of a
    negative axis-centred z-cylinder halfspace (or a quadric a x^2 + a y^2 + k
    whose other coefficients are <= 1e-12 a), the outer radius a + c of a
    negative axis-centred z-torus; min over an intersection, max over a
    union; inf otherwise."""
    import openmc
    if isinstance(region, openmc.Halfspace):
        s = region.surface
        if region.side != '-':
            return math.inf
        if isinstance(s, openmc.ZCylinder) and s.x0 == 0.0 and s.y0 == 0.0:
            return float(s.r)
        if isinstance(s, openmc.ZTorus) and s.x0 == 0.0 and s.y0 == 0.0:
            return float(s.a + s.c)
        if isinstance(s, openmc.Quadric):
            a, b = s.a, s.b
            others = (s.c, s.d, s.e, s.f, s.g, s.h, s.j)
            if a > 0 and a == b and all(abs(x) <= QUADRIC_CYL_TOL * a for x in others) \
                    and s.k < 0:
                return math.sqrt(-s.k / a)
        return math.inf
    if isinstance(region, openmc.Intersection):
        return min((radial_bound(n) for n in region), default=math.inf)
    if isinstance(region, openmc.Union):
        return max((radial_bound(n) for n in region), default=math.inf)
    return math.inf


def classify_salt_cells(g: dict, geom) -> dict:
    """Class of every salt-bearing cell from its paths (I3)."""
    paths, tree = salt_paths(g)
    ocells = geom.get_all_cells()
    lat_used = {}
    out = {}
    for cid, plist in sorted(paths.items()):
        c = g['cells'][cid]
        mat = int(c['material'])
        kinds, details = set(), set()
        for p in plist:
            steps = [s for s in p if s[0] != 'cell']
            cells_on = [s[1] for s in p if s[0] == 'cell']
            if len(p) == 1:
                k = ROOT_SALT_CLASSES.get(cid, 'unclassified') if mat == SALT else 'unclassified'
                kinds.add(k)
                details.add(f'root cell {cid}')
                continue
            outer = [s for s in steps if s[0] == 'lattice_outer']
            lats = [s for s in steps if s[0] == 'lattice']
            if outer:
                lid = outer[0][1]
                parent = ocells[cells_on[0]]
                bb = parent.region.bounding_box if parent.region is not None else None
                lat = g['lattices'][lid]
                ext_hi = [lat['lower_left'][i] + lat['dimension'][i] * lat['pitch'][i]
                          for i in (0, 1)]
                inside = bb is not None and all(
                    bb.lower_left[i] >= lat['lower_left'][i] and bb.upper_right[i] <= ext_hi[i]
                    for i in (0, 1))
                kinds.add('unreachable (lattice outer)' if inside else 'unclassified')
                details.add(f'outer universe of lattice {lid}; root cell {cells_on[0]} bbox '
                            f'{"inside" if inside else "NOT inside"} the lattice extent')
                continue
            if not lats or cells_on[0] in (4289, 4309, 4319):
                kinds.add('unclassified')
                details.add(f'path {p}')
                continue
            _, lid, ri, ci, x, y = lats[0]
            lat_used.setdefault(lid, set()).add(cells_on[0])
            if mat == BASKET:
                ok = _near((x, y), BASKET_POSITION)
                kinds.add('basket mixture' if ok else 'unclassified')
                details.add(f'material 32 at lattice element ({x:.4f}, {y:.4f})')
                continue
            central_rod = any(_near((x, y), q) for q in ROD_POSITIONS)
            in_basket_pos = _near((x, y), BASKET_POSITION)
            # the first cell below the lattice element: its local z-extent
            idx = p.index(lats[0])
            first = [s for s in p[idx + 1:] if s[0] == 'cell'][0][1]
            zb = ocells[first].region.bounding_box if ocells[first].region is not None else None
            lower = zb is not None and float(zb.upper_right[2]) <= THIMBLE_BOTTOM + 1e-9
            if central_rod and lower:
                kinds.add('below thimbles')
                details.add(f'rod-thimble position ({x:.2f}, {y:.2f}), z < {THIMBLE_BOTTOM}')
            elif central_rod:
                kinds.add('lattice fuel')
                details.add(f'salt around the thimble at ({x:.2f}, {y:.2f})')
            elif in_basket_pos:
                kinds.add('lattice fuel')
                details.add('salt around the basket mixture in the basket position (CR5: salt '
                            'elsewhere in the position, as c0)' + (', z < 6.35' if lower else ''))
            else:
                kinds.add('lattice fuel')
                details.add('lattice channel or element salt')
        # an unreachable outer-universe path does not class a cell that is also reached
        # as a lattice element (e.g. universe 1: an element and the outer universe)
        reach = kinds - {'unreachable (lattice outer)'}
        cls = sorted(reach if reach else kinds)
        out[cid] = {'material': mat, 'universe': c['universe'], 'name': c['name'],
                    'class': cls[0] if len(cls) == 1 else 'unclassified (mixed: '
                    + ', '.join(cls) + ')', 'n_paths': len(plist),
                    'root_cells': sorted({p[0][1] for p in plist}),
                    'details': sorted(details)}
    # salt cells that no path reaches
    reached = set(out)
    roots, by_u, referenced = _universe_tree(g)
    for cid, c in g['cells'].items():
        if c['material'] in (str(SALT), str(BASKET)) and cid not in reached:
            out[cid] = {'material': int(c['material']), 'universe': c['universe'],
                        'name': c['name'], 'class': 'unreferenced',
                        'n_paths': 0, 'root_cells': [],
                        'details': [f'universe {c["universe"]} is not reachable from the root']}
    return {'cells': out, 'tree': tree, 'paths': paths}


def i3_geometry(deck: Path, c0: Path, p0_dir, deck_of: str = 'c2', c2_dir=None) -> dict:
    import openmc
    g = _parse_geometry(deck / 'geometry.xml')
    lat = g['lattices'].get(LATTICE['id'])
    counts = {'cells': g['n_cells'], 'surfaces': g['n_surfaces'], 'lattices': g['n_lattices'],
              'materials': len(ET.parse(deck / 'materials.xml').getroot().findall('material'))}
    lattice = None if lat is None else {k: lat[k] for k in ('id', 'dimension', 'pitch',
                                                            'lower_left', 'outer')}
    lattice_ok = bool(lat is not None and lat['dimension'] == LATTICE['dimension']
                      and lat['pitch'] == LATTICE['pitch']
                      and lat['lower_left'] == LATTICE['lower_left']
                      and len(lat['rows']) == 29 and all(len(r) == 29 for r in lat['rows']))
    t0 = time.monotonic()
    mats = openmc.Materials.from_xml(str(deck / 'materials.xml'))
    geom = openmc.Geometry.from_xml(str(deck / 'geometry.xml'), materials=mats)
    load_s = time.monotonic() - t0
    olat = geom.get_all_lattices()[LATTICE['id']]
    cross = {}
    for label, q in (('rod 1', ROD_POSITIONS[0]), ('rod 2', ROD_POSITIONS[1]),
                     ('rod 3', ROD_POSITIONS[2]), ('basket', BASKET_POSITION)):
        idx, _ = olat.find_element((q[0], q[1], 1.0))
        row = lat['dimension'][1] - 1 - idx[1]
        cross[label] = {'center': list(q), 'openmc_index': [int(i) for i in idx],
                        'universe_openmc': olat.get_universe(idx).id,
                        'universe_xml_row_col': lat['rows'][row][idx[0]]}
    cross_ok = all(v['universe_openmc'] == v['universe_xml_row_col'] for v in cross.values())
    cls = classify_salt_cells(g, geom)
    cells = cls['cells']
    by_class = {}
    for cid, c in cells.items():
        by_class.setdefault(c['class'], []).append(cid)
    unclassified = sorted(cid for cid, c in cells.items()
                          if c['class'].startswith('unclassified'))
    basket_cells = sorted(cid for cid, c in cells.items() if c['material'] == BASKET)
    classes = {k: {'n_cells': len(v), 'cells': sorted(v) if len(v) <= 40 else
                   sorted(v)[:20] + ['...'] + sorted(v)[-5:]} for k, v in sorted(by_class.items())}
    class_ok = bool(not unclassified and basket_cells == list(BASKET_CELLS)
                    and all(c['class'] == 'basket mixture' for c in cells.values()
                            if c['material'] == BASKET)
                    and all(by_class.get(k) for k in CLASSES)
                    and all(cells[cid]['class'] == k for cid, k in ROOT_SALT_CLASSES.items()))
    # P0's DK5 on c2
    chk = p0_record('check', p0_dir)
    cj = json.loads((Path(p0_dir) / P0_RECORDS['check'][0]).read_text())
    dk5 = cj.get('DK5') or {}
    a = dk5.get('a_c1_no_overlap_no_hole') or {}
    chk.update({'variant': cj.get('variant'), 'deck_sha256_in_record': cj.get('c1_sha256'),
                'n_points': dk5.get('n_points'), 'seed': dk5.get('seed'),
                'overlaps': a.get('overlaps'), 'holes': a.get('holes'),
                'dk5_pass': dk5.get('pass'), 'verdicts': cj.get('verdicts')})
    chk['pass'] = bool(chk['equal'] and chk['variant'] == 'c2'
                       and chk['deck_sha256_in_record'] == DECK_PINS['c2']
                       and a.get('pass') is True and a.get('overlaps') == []
                       and a.get('holes') == {} and dk5.get('pass') is True)
    if deck_of == 'c3':         # P12a: P0's DK5 holds for c3 by its geometry, c2's byte for byte
        geq = P.sha256(deck / 'geometry.xml') == DECK_PINS['c2']['geometry.xml']
        chk['geometry_equal_c2'] = geq
        chk['applies_to_c3'] = ("DK5 is a geometric overlap and hole check; deck c3's "
                                "geometry.xml is c2's byte for byte")
        chk['pass'] = bool(chk['pass'] and geq)
    # fuel extent (material 11): union over salt paths of the root ancestor's bounds
    ocells = geom.get_all_cells()
    bounds = {}
    for cid, plist in cls['paths'].items():
        if cells[cid]['material'] != SALT or cells[cid]['class'].startswith(
                ('unreachable', 'unreferenced')):
            continue
        for p in plist:
            rc = p[0][1]
            if rc not in bounds:
                reg = ocells[rc].region
                bb = reg.bounding_box
                bounds[rc] = {'z': [float(bb.lower_left[2]), float(bb.upper_right[2])],
                              'r_max': radial_bound(reg), 'bbox': _bbox_list(bb)}
    z_min = min(b['z'][0] for b in bounds.values())
    z_max = max(b['z'][1] for b in bounds.values())
    r_max = max(b['r_max'] for b in bounds.values())

    def probe(pt):
        path = geom.find(pt)
        cell = path[-1]
        fill = getattr(cell, 'fill', None)
        return {'point': list(pt), 'cell': cell.id,
                'material': fill.id if isinstance(fill, openmc.Material) else None}
    probes = {'z_min': probe((0.0, 0.0, z_min + PROBE_DELTA)),
              'z_max': probe((0.0, 0.0, z_max - PROBE_DELTA)),
              'r_max': probe((r_max - PROBE_DELTA, 0.0, 85.0))}
    attained = all(p['material'] == SALT for p in probes.values())
    meshes = mesh_defs()
    inside = {k: bool(z_min >= meshes[k]['z_edges'][0] and z_max <= meshes[k]['z_edges'][-1]
                      and r_max <= meshes[k]['r_edges'][-1] * (1 + FUEL_EXTENT['r_rtol']))
              for k in ('C2', 'C1')}
    extent = {'z_min': z_min, 'z_max': z_max, 'r_max': r_max, 'bounds_by_root_cell':
              {str(k): v for k, v in sorted(bounds.items())}, 'probes': probes,
              'attained_within_cm': PROBE_DELTA, 'attained': attained,
              'expected': FUEL_EXTENT, 'inside_meshes': inside,
              'dz_min': z_min - FUEL_EXTENT['z_min'], 'dz_max': z_max - FUEL_EXTENT['z_max'],
              'method': 'outer bound: z from openmc Region.bounding_box of the root ancestor '
                        'of every salt path, r from radial_bound (axis-centred z-cylinder, '
                        'near-cylindrical quadric, z-torus halfspaces); attained by '
                        'openmc.Geometry.find probes 1e-6 cm inside'}
    extent['pass'] = bool(abs(extent['dz_min']) <= FUEL_EXTENT['tol_cm']
                          and abs(extent['dz_max']) <= FUEL_EXTENT['tol_cm']
                          and r_max <= FUEL_EXTENT['r_max'] * (1 + FUEL_EXTENT['r_rtol'])
                          and attained and all(inside.values()))
    salt = (salt_equal_c0(deck / 'materials.xml', c0 / 'materials.xml') if deck_of == 'c2'
            else c3_deck_salt_check(deck / 'materials.xml', Path(c2_dir) / 'materials.xml'))
    rec = {'counts': counts, 'expected_counts': EXPECTED_GEOMETRY,
           'counts_ok': counts == EXPECTED_GEOMETRY, 'lattice': lattice,
           'lattice_expected': LATTICE, 'lattice_ok': lattice_ok,
           'lattice_positions_cross_check': cross, 'lattice_positions_ok': cross_ok,
           'universe_tree': cls['tree'], 'openmc_python_load_s': load_s,
           'salt_cells': {'n': len(cells), 'by_class': classes, 'unclassified': unclassified,
                          'basket_cells': basket_cells, 'per_cell': {str(k): v for k, v in
                                                                     sorted(cells.items())}},
           'classification_ok': class_ok, 'dk5_c2': chk, 'fuel_extent': extent, 'salt': salt}
    rec['pass'] = bool(rec['counts_ok'] and lattice_ok and cross_ok and class_ok
                       and chk['pass'] and extent['pass'] and salt['pass'])
    rec['stop'] = not salt['pass']
    return rec


def salt_equal_c0(c2_materials: Path, c0_materials: Path) -> dict:
    """Addendum 2 (h): c2's material 11 equals c0's in every attribute and every
    child element, in order, as strings, except temperature = '922.039'."""
    def mat11(path):
        for m in ET.parse(path).getroot().findall('material'):
            if m.get('id') == str(SALT):
                return m
        raise ValueError(f'{path}: no material {SALT}')
    a, b = mat11(c2_materials), mat11(c0_materials)
    diffs = []
    keys = sorted(set(a.attrib) | set(b.attrib))
    for k in keys:
        if k == 'temperature':
            continue
        if a.get(k) != b.get(k):
            diffs.append({'where': f'attribute {k}', 'c2': a.get(k), 'c0': b.get(k)})
    temp = {'c2': a.get('temperature'), 'c0': b.get('temperature'), 'required_c2': '922.039'}
    temp_ok = temp['c2'] == '922.039'
    ka, kb = list(a), list(b)
    if len(ka) != len(kb):
        diffs.append({'where': 'number of children', 'c2': len(ka), 'c0': len(kb)})
    rel = 0.0
    for i, (x, y) in enumerate(zip(ka, kb)):
        if x.tag != y.tag:
            diffs.append({'where': f'child {i} tag', 'c2': x.tag, 'c0': y.tag})
        if dict(x.attrib) != dict(y.attrib):
            diffs.append({'where': f'child {i} ({x.tag} {x.get("name")}) attributes',
                          'c2': dict(x.attrib), 'c0': dict(y.attrib)})
        if (x.text or '').strip() != (y.text or '').strip() or len(x) or len(y):
            if (x.text or '').strip() != (y.text or '').strip():
                diffs.append({'where': f'child {i} text', 'c2': x.text, 'c0': y.text})
            if len(x) or len(y):
                diffs.append({'where': f'child {i} has children', 'c2': len(x), 'c0': len(y)})
        for k in ('value', 'ao', 'wo'):
            if k in x.attrib and k in y.attrib:
                try:
                    u, v = float(x.get(k)), float(y.get(k))
                    rel = max(rel, abs(u - v) / abs(v) if v else abs(u - v))
                except ValueError:
                    pass
    return {'n_children': [len(ka), len(kb)], 'temperature': temp, 'temperature_ok': temp_ok,
            'string_differences': diffs, 'max_rel_difference_parsed': rel,
            'density': {'c2': (a.find('density').attrib if a.find('density') is not None
                               else None)},
            'nuclides': [n.get('name') for n in a.findall('nuclide')],
            'pass': bool(temp_ok and not diffs),
            'reading': ('equal to c0 material 11 except temperature 922.039' if temp_ok
                        and not diffs else 'STOP for the orchestrator: an intake or deck defect '
                        '(addendum 2 (h))')}


def cmd_intake(args) -> int:
    if Path(args.deck).resolve() == C3_DIR.resolve():
        return cmd_intake_c3(args)                # P12a: I1 then judges c3 by its sha256
    out = _fresh_dir(args.out_dir)
    decks = {'c2': Path(args.deck), 'c0': Path(args.c0), 'c1': Path(args.c1)}
    t0 = time.monotonic()
    rec = {'kind': KIND_INTAKE, 'task': TASK, 'phase': PHASE,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'started': P.now(),
           'host': _host_record(), 'tool': _tool_record()}
    rec['I1'] = i1_provenance(decks, args.p0_dir)
    libs = dict(XS_LIBRARIES)
    if args.xs_of_record:
        libs[XS_OF_RECORD_KEY] = Path(args.xs_of_record)
    rec['I2'] = i2_data(decks['c2'] / 'materials.xml', libs)
    rec['I3'] = i3_geometry(decks['c2'], decks['c0'], args.p0_dir)
    after = decks_sha256(decks)
    rec['I1']['decks_sha256_end_of_intake'] = after
    rec['I1']['unchanged_during_intake'] = after == rec['I1']['decks_sha256_before']
    rec['I1']['pass'] = bool(rec['I1']['pass'] and rec['I1']['unchanged_during_intake'])
    rec['wall_s'] = time.monotonic() - t0
    rec['verdicts'] = {k: rec[k]['pass'] for k in ('I1', 'I2', 'I3')}
    rec['stops'] = {'I2': rec['I2']['stop'], 'I3_salt': rec['I3']['stop']}
    rec['pass'] = all(rec['verdicts'].values())
    rec['finished'] = P.now()
    _write_json(out / INTAKE_JSON, rec)
    _manifest(out, KIND_INTAKE, [INTAKE_JSON], {'verdicts': rec['verdicts'],
                                                'stops': rec['stops'], 'pass': rec['pass']})
    print(json.dumps({'verdicts': rec['verdicts'], 'stops': rec['stops']}, indent=1))
    return 0 if rec['pass'] else 1


# ================================================================ preflight

def preflight(wait_s: float = PREFLIGHT['wait_s'], poll_s: float = PREFLIGHT['poll_s']) -> dict:
    """The P7c1 preflight: no Runner.Worker process (a CI job), 1-minute load
    below 2 (polled up to wait_s), no process whose name contains 'openmc'."""
    def snapshot():
        comms = subprocess.run(['ps', '-eo', 'comm'], capture_output=True,
                               text=True).stdout.splitlines()[1:]
        load = os.getloadavg()
        return {'checked': P.now(), 'runner_workers': sum('Runner.Worker' in c for c in comms),
                'openmc_processes': sum('openmc' in c for c in comms),
                'loadavg': list(load), 'host': platform.node()}
    t0 = time.monotonic()
    polls = [snapshot()]
    while (polls[-1]['loadavg'][0] >= PREFLIGHT['load_max'] and polls[-1]['runner_workers'] == 0
           and time.monotonic() - t0 < wait_s):
        time.sleep(poll_s)
        polls.append(snapshot())
    last = polls[-1]
    rec = {'polls': polls[-5:], 'n_polls': len(polls), 'waited_s': time.monotonic() - t0,
           'rule': 'Runner.Worker = 0, 1-minute load < 2, no openmc process (P7c1)',
           'runner_workers': last['runner_workers'], 'openmc_processes': last['openmc_processes'],
           'load1': last['loadavg'][0]}
    rec['pass'] = bool(last['runner_workers'] == 0 and last['openmc_processes'] == 0
                       and last['loadavg'][0] < PREFLIGHT['load_max'])
    rec['ci_job'] = last['runner_workers'] > 0
    return rec


class Refused(Exception):
    """A run not started (exit 3): the preflight not clear, the pre-I6 gate of `baseline run` (an
    I5 stop, or the projection above the cap), or the cap gate of `eigen run`. A failed pin or
    pre-run check is a ValueError (exit 2). `eigen run`: exit 0 run done; 2 any error, a failed
    run, or a pin refusal; 3 the preflight not clear or the cap gate."""


def _refusal_path(d: Path) -> Path:
    """refused-<UTC time>.json (a later retry never overwrites an earlier refusal)."""
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    p = Path(d) / f'refused-{stamp}.json'
    _require(not p.exists(), f'{p} exists')
    return p


def data_files_hash(materials_xml: Path, xs_path: Path) -> dict:
    """sha256 of the library-of-record files of every nuclide and S(a,b) table
    of the deck, on this host."""
    mats = _material_temperatures(ET.parse(materials_xml).getroot())
    cov = library_coverage(xs_path, mats, hash_files=True)
    names = sorted({n for m in mats.values() for n in m['nuclides']}) + \
        sorted({s for m in mats.values() for s in m['sab']})
    return {'library': str(xs_path), 'library_sha256': cov.get('sha256'),
            'files_sha256': {n: cov['entries'][n].get('sha256') for n in names},
            'complete': cov.get('complete')}


# ================================================================ I4

@contextlib.contextmanager
def _fd_to_log(log_path: Path):
    """Send the process's fd 1 and 2 (libopenmc's output) to log_path."""
    sys.stdout.flush()
    sys.stderr.flush()
    libc = ctypes.CDLL(None)
    saved = os.dup(1), os.dup(2)
    with open(log_path, 'ab') as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        try:
            yield
        finally:
            libc.fflush(None)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def ray_split(n_samples: int, bbox_width) -> list[int]:
    """openmc.lib Mesh.material_volumes' split of n_samples rays over x, y, z
    (nx ny + ny nz + nx nz = n_samples by the bounding-box aspect ratios)."""
    wx, wy, wz = bbox_width
    ax, ay = wx / wz, wy / wz
    f = math.sqrt(n_samples / (ax * ay + ax + ay))
    return [round(f * ax), round(f * ay), round(f)]


def _dense(raw: dict, material_ids: list, n_bins: int) -> np.ndarray:
    """(n_bins, n_materials + 1) volumes; the last column is void (material -1)."""
    mats, vols = raw['materials'], raw['volumes']
    out = np.zeros((n_bins, len(material_ids) + 1))
    for j, mid in enumerate(list(material_ids) + [-1]):
        out[:, j] = np.where(mats == mid, vols, 0.0).sum(axis=1)
    known = set(material_ids) | {-1, -2}
    unknown = sorted(set(np.unique(mats).tolist()) - known)
    _require(not unknown, f'material ids {unknown} in the volume tables are not in the deck')
    return out


def run_volumes(model_dir: Path, meshes: dict, ray_counts, raw_dir: Path, log: Path) -> dict:
    """openmc.lib init in model_dir, then material_volumes per (rays, mesh):
    ray_counts is a sequence of (n_samples, mesh keys)."""
    import openmc.lib
    lib_path = Path(str(openmc.lib._dll._name)).resolve()
    out = {'library': {'path': str(lib_path), 'sha256': P.sha256(lib_path),
                       'openmc_python': P.python_package()}, 'calls': []}
    cwd = os.getcwd()
    os.chdir(model_dir)
    try:
        with _fd_to_log(log):
            t0 = time.monotonic()
            openmc.lib.init(args=[str(model_dir)], output=True)
            out['init_s'] = time.monotonic() - t0
            lib_meshes = {}
            for key, m in meshes.items():
                lm = openmc.lib.CylindricalMesh()
                lm.set_grid(m['r_edges'], m['phi_edges'], m['z_edges'])
                lib_meshes[key] = lm
            for n, keys_n in ray_counts:
                for key in keys_n:
                    lm = lib_meshes[key]
                    m = meshes[key]
                    origin = [float(x) for x in lm.origin]
                    _require(origin == [0.0, 0.0, 0.0], f'mesh {key} origin {origin}')
                    vol_lib = np.asarray(lm.volumes, dtype=float)
                    ana = analytic_bin_volumes(m)
                    _require(vol_lib.shape == ana.shape, f'mesh {key}: {vol_lib.shape} bins')
                    layout = float(np.max(np.abs(vol_lib - ana) / ana))
                    _require(layout <= 1e-12, f'mesh {key}: openmc.lib bin volumes differ from '
                             f'the d = ir + nr*iz layout by {layout}')
                    bb = lm.bounding_box
                    width = [float(bb.upper_right[i] - bb.lower_left[i]) for i in range(3)]
                    t1 = time.monotonic()
                    mv = lm.material_volumes(n_samples=int(n), max_materials=MAX_MATERIALS,
                                             output=True)
                    wall = time.monotonic() - t1
                    raw_path = raw_dir / f'{key}_{n}.npz'
                    mv.save(raw_path)
                    out['calls'].append({'mesh': key, 'n_samples': int(n),
                                         'rays_xyz': ray_split(int(n), width),
                                         'bbox': [list(map(float, bb.lower_left)),
                                                  list(map(float, bb.upper_right))],
                                         'wall_s': wall, 'raw': raw_path.name,
                                         'raw_sha256': P.sha256(raw_path),
                                         'bin_volume_layout_max_rel': layout,
                                         'table_size': int(np.load(raw_path)['materials']
                                                           .shape[1])})
            t2 = time.monotonic()
            openmc.lib.finalize()
            out['finalize_s'] = time.monotonic() - t2
    finally:
        os.chdir(cwd)
    text = log.read_text(errors='replace')
    m = re.search(r'Commit Hash\s*\|\s*(\S+)', text)
    v = re.search(r'Version\s*\|\s*(\S+)', text)
    out['library'].update({'commit_hash_printed': m.group(1) if m else None,
                           'version_printed': v.group(1) if v else None})
    rays = [list(map(int, x)) for x in re.findall(
        r'Number of rays \(x\) = (\d+)\s+Number of rays \(y\) = (\d+)\s+Number of rays \(z\) = '
        r'(\d+)', text)]
    out['rays_from_log'] = rays
    return out


def _check_a(V: np.ndarray, key: str) -> dict:
    bins = bin_classes(key)['downcomer']
    s = float(V[bins].sum())
    rel = abs(s - DOWNCOMER_REF) / DOWNCOMER_REF
    return {'bins': bins, 'sum_cm3': s, 'reference_cm3': DOWNCOMER_REF,
            'exact_cm3': math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP, 'rel': rel,
            'rtol': CHECK_A_RTOL, 'pass': bool(rel <= CHECK_A_RTOL)}


def _check_b(V_lo: np.ndarray, V_hi: np.ndarray, labels=('N', '4N')) -> dict:
    total = float(V_hi.sum())
    sel = np.flatnonzero(V_hi >= CHECK_B_FRAC * total)
    rel = np.abs(V_lo[sel] - V_hi[sel]) / V_hi[sel]
    worst = int(sel[np.argmax(rel)]) if sel.size else None
    return {'compare': f'{labels[0]} against {labels[1]}', 'total_cm3': total,
            'threshold_cm3': CHECK_B_FRAC * total, 'n_bins_judged': int(sel.size),
            'max_rel': float(rel.max()) if sel.size else 0.0, 'worst_bin': worst,
            'n_fail': int((rel > CHECK_B_RTOL).sum()),
            'failing_bins': [int(b) for b in sel[rel > CHECK_B_RTOL]],
            'rtol': CHECK_B_RTOL, 'pass': bool(sel.size and (rel <= CHECK_B_RTOL).all())}


def aggregate_c2_to_c1(V2: np.ndarray) -> np.ndarray:
    """Sum C2 bin values over the C2 bins inside each C1 bin (shared edges)."""
    m = mesh_defs()
    r2, z2, r1, z1 = (m['C2']['r_edges'], m['C2']['z_edges'], m['C1']['r_edges'],
                      m['C1']['z_edges'])
    ri = [r2.index(x) for x in r1]
    zi = [z2.index(x) for x in z1]
    a = np.asarray(V2, dtype=float).reshape(len(z2) - 1, len(r2) - 1)
    out = np.zeros((len(z1) - 1, len(r1) - 1))
    for k in range(len(z1) - 1):
        for i in range(len(r1) - 1):
            out[k, i] = a[zi[k]:zi[k + 1], ri[i]:ri[i + 1]].sum()
    return out.ravel()


def _check_c(V2: np.ndarray, V1: np.ndarray) -> dict:
    agg = aggregate_c2_to_c1(V2)
    pos = V1 > 0
    rel = np.zeros_like(V1)
    rel[pos] = np.abs(agg[pos] - V1[pos]) / V1[pos]
    zero_bins_absdiff = float(np.max(np.abs(agg[~pos]))) if (~pos).any() else 0.0
    worst = int(np.argmax(rel)) if pos.any() else None
    return {'n_bins_judged': int(pos.sum()), 'max_rel': float(rel.max()) if pos.any() else 0.0,
            'worst_bin': worst, 'n_fail': int((rel > CHECK_C_RTOL).sum()),
            'zero_bins_max_abs_cm3': zero_bins_absdiff,
            'absmax_rel_all_bins': float(np.max(np.abs(agg - V1)) / np.max(np.abs(V1))),
            'rtol': CHECK_C_RTOL,
            'pass': bool((rel <= CHECK_C_RTOL).all() and zero_bins_absdiff == 0.0)}


def _check_d(V11: dict, V32: dict) -> dict:
    out = {}
    for key in ('C2', 'C1'):
        v11, v32 = V11[key], V32[key]
        bad = [int(b) for b in np.flatnonzero((v32 > 0) & ~(v11 > 0))]
        nz = np.flatnonzero(v32 > 0)
        out[key] = {'bins_with_material_32': [int(b) for b in nz],
                    'material_32_cm3': {str(int(b)): float(v32[b]) for b in nz},
                    'material_11_cm3_there': {str(int(b)): float(v11[b]) for b in nz},
                    'basket_salt_share_of_bin_salt': {
                        str(int(b)): float(0.12929572 * v32[b] / v11[b]) if v11[b] > 0 else None
                        for b in nz},
                    'total_material_32_cm3': float(v32.sum()),
                    'bins_with_32_and_no_11': bad, 'pass': not bad}
    out['pass'] = bool(out['C2']['pass'] and out['C1']['pass'])
    out['reading'] = ('every bin with material 32 has material 11' if out['pass'] else
                      'a bin with material 32 and no material 11: recorded, to the owner with '
                      'Q20 before P2 (not a P1 stop)')
    out['note'] = ('basket_salt_share_of_bin_salt uses the basket salt volume fraction '
                   '0.12929572 (P0 CR5 fit, addendum X4): reported for Q20 only')
    return out


def _fl5_iii(v: np.ndarray) -> dict:
    """FL5 (iii) on the (core layers, core rings) salt array v (addendum X10),
    shared by the ray-traced check (e) and the exact-volume block: ring0 =
    v[:, 0].sum(), total = v.sum(), f0 = ring0/total, the estimate eps
    |lambda + i omega| tau_circ (1 - f0)/f0, its flag f0 < 0.008 and the ring
    fractions v.sum(axis=0)/total. A zero denominator never clears the flag:
    total = 0 gives f0 = 0 and every fraction 0, f0 = 0 gives the estimate
    inf (written as JSON null) and the flag True. With nonzero denominators
    the values are bit for bit those of the expressions each site held
    before (f0 from v[:, 0].sum(), the fractions from v.sum(axis=0))."""
    a = math.hypot(FL5['lambda_per_s'], FL5['omega_rad_s'])
    ring0, total = float(v[:, 0].sum()), float(v.sum())
    if total:
        f0, fractions = ring0 / total, (v.sum(axis=0) / total).tolist()
    else:
        f0, fractions = 0.0, [0.0] * int(v.shape[1])
    est = FL5['eps'] * a * FL5['tau_circ_s'] * (1 - f0) / f0 if f0 else math.inf
    return {'ring0': ring0, 'total': total, 'f0': f0, 'fl5_iii_estimate': est,
            'flag_f0_below_0.008': bool(f0 < FL5['flag_below']), 'ring_fractions': fractions}


def _check_e(V11: dict) -> dict:
    a = math.hypot(FL5['lambda_per_s'], FL5['omega_rad_s'])
    out = {'abs_a': a, 'parameters': FL5,
           'estimate': 'eps |lambda + i omega| tau_circ (1 - f0)/f0 (addendum X10)'}
    for key in ('C2', 'C1'):
        m = mesh_defs()[key]
        cl = bin_classes(key)
        nr = m['nr']
        iz0, iz1 = cl['core_layers_iz']
        r = _fl5_iii(V11[key].reshape(m['nz'], nr)[iz0:iz1 + 1, :cl['n_core_rings']])
        out[key] = {'core_layers_iz': [iz0, iz1], 'core_rings': cl['n_core_rings'],
                    'ring0_cm3': r['ring0'], 'core_rings_cm3': r['total'], 'f0': r['f0'],
                    'fl5_iii_estimate': r['fl5_iii_estimate'],
                    'flag_f0_below_0.008': r['flag_f0_below_0.008'],
                    'ring_fractions': r['ring_fractions']}
    return out


RAYS_OF_RECORD_NOTE = ('of_record: false for every ray-traced record (--method rays, the p1-r1 '
                       'history); the volumes of record are the exact method\'s (I4, addendum '
                       '2026-10-14; TASK-20261124-03 M2)')


def cmd_volumes(args) -> int:
    out = _fresh_dir(args.out_dir)
    deck = Path(args.deck)
    t_start = time.monotonic()
    rec = {'kind': KIND_VOLUME, 'task': TASK, 'phase': PHASE,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'started': P.now(),
           'host': _host_record(), 'tool': _tool_record(), 'of_record': False}
    dr = deck_record('c2', deck)
    rec['deck'] = {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins', 'blob_equal_pins')}
    _require(dr['sha256_equal_pins'], f'{deck} is not the deck of record c2 (sha256 pins)')
    omp = os.environ.get('OMP_NUM_THREADS')
    _require(omp, 'set OMP_NUM_THREADS (the ray-tracing threads; recorded)')
    xs = P.cross_section_library(args.cross_sections)
    _require(xs['sha256'] == C.XS_SHA256, f'cross sections {xs["path"]} sha256 {xs["sha256"]} '
             f'are not the library of record {C.XS_SHA256}')
    rec['cross_sections'] = xs
    if not args.skip_preflight:
        pf = preflight(args.preflight_wait_s)
        rec['preflight'] = pf
        if not pf['pass']:
            _write_json(_refusal_path(out), rec)
            raise Refused(f'preflight not clear: {pf}')
    else:
        rec['preflight'] = 'skipped (--skip-preflight; not of record)'
        rec['of_record'] = False
    model = out / 'model'
    model.mkdir()
    for n in ('geometry.xml', 'materials.xml', 'settings.xml'):
        shutil.copyfile(deck / n, model / n)
        _require(P.sha256(model / n) == DECK_PINS['c2'][n], f'copy of {n} differs')
    rec['model_inputs_sha256'] = {n: P.sha256(model / n) for n in sorted(os.listdir(model))}
    rec['data_files'] = data_files_hash(deck / 'materials.xml', Path(xs['path']))
    raw = out / 'raw'
    raw.mkdir()
    meshes = mesh_defs()
    keys = [k.strip() for k in args.meshes.split(',')]
    _require(set(keys) <= set(meshes) and {'C1', 'C2'} <= set(keys),
             f'--meshes {args.meshes}: C1 and C2 required, E optional')
    use = {k: meshes[k] for k in keys}
    n1, n4 = int(args.rays), 4 * int(args.rays)
    env_threads = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    rec['threads'] = env_threads
    os.environ['OPENMC_CROSS_SECTIONS'] = xs['path']
    # C2 and C1 at N and 4N; the envelope E (reported cross-check) at N only
    plan = [(n1, [k for k in keys]), (n4, [k for k in keys if k != 'E'])]
    lib = run_volumes(model, use, plan, raw, out / 'openmc_lib.log')
    material_ids = sorted(int(m.get('id')) for m in
                          ET.parse(deck / 'materials.xml').getroot().findall('material'))
    arrays, V11, V32 = {}, {}, {}

    def load(key, n):
        d = np.load(raw / f'{key}_{n}.npz')
        return _dense({'materials': d['materials'], 'volumes': d['volumes']}, material_ids,
                      use[key]['n_bins'])
    for key in keys:
        m = use[key]
        arrays[f'{key}_r_edges'] = np.asarray(m['r_edges'])
        arrays[f'{key}_phi_edges'] = np.asarray(m['phi_edges'])
        arrays[f'{key}_z_edges'] = np.asarray(m['z_edges'])
        arrays[f'{key}_bin_volume'] = analytic_bin_volumes(m)
        for n, lab in ((n1, 'N'), (n4, '4N')):
            if key == 'E' and lab == '4N':
                continue
            dense = load(key, n)
            arrays[f'{key}_volumes_by_material_{lab}'] = dense
            arrays[f'{key}_V11_{lab}'] = dense[:, material_ids.index(SALT)]
            arrays[f'{key}_V32_{lab}'] = dense[:, material_ids.index(BASKET)]
        if key != 'E':
            V11[key] = arrays[f'{key}_V11_4N']
            V32[key] = arrays[f'{key}_V32_4N']
    arrays['material_ids'] = np.asarray(material_ids + [-1])
    checks = {'a': {k: _check_a(V11[k], k) for k in ('C2', 'C1')}}
    checks['a']['pass'] = all(checks['a'][k]['pass'] for k in ('C2', 'C1'))
    checks['b'] = {k: _check_b(arrays[f'{k}_V11_N'], V11[k]) for k in ('C2', 'C1')}
    checks['b']['pass'] = all(checks['b'][k]['pass'] for k in ('C2', 'C1'))
    checks['c'] = _check_c(V11['C2'], V11['C1'])
    rerun = None
    of_record_label = '4N'
    if checks['a']['pass'] and not (checks['b']['pass'] and checks['c']['pass']) \
            and not args.no_rerun:
        n16 = 16 * int(args.rays)
        lib16 = run_volumes(model, {k: use[k] for k in ('C2', 'C1')}, [(n16, ['C2', 'C1'])], raw,
                            out / 'openmc_lib_16N.log')
        for key in ('C2', 'C1'):
            dense = load(key, n16)
            arrays[f'{key}_volumes_by_material_16N'] = dense
            arrays[f'{key}_V11_16N'] = dense[:, material_ids.index(SALT)]
            arrays[f'{key}_V32_16N'] = dense[:, material_ids.index(BASKET)]
        rb = {k: _check_b(V11[k], arrays[f'{k}_V11_16N'], ('4N', '16N')) for k in ('C2', 'C1')}
        rb['pass'] = all(rb[k]['pass'] for k in ('C2', 'C1'))
        rc = _check_c(arrays['C2_V11_16N'], arrays['C1_V11_16N'])
        rerun = {'reason': 'check (b) or (c) failed at 4N (card I4: one rerun at 16N)',
                 'run': lib16, 'b': rb, 'c': rc, 'pass': bool(rb['pass'] and rc['pass'])}
        if rerun['pass']:
            of_record_label = '16N'
    checks['rerun_16N'] = rerun
    checks['d'] = _check_d(V11, V32)
    checks['e'] = _check_e(V11)
    fueled, roundoff = {}, {}
    for key in ('C2', 'C1'):
        bv = arrays[f'{key}_bin_volume']
        fueled[key] = [int(b) for b in np.flatnonzero(V11[key] > 0)]
        ro = np.flatnonzero((V11[key] > 0) & (V11[key] < ROUNDOFF_SALT_FRAC * bv))
        roundoff[key] = {str(int(b)): float(V11[key][b]) for b in ro}
        arrays[f'{key}_fueled_4N'] = (V11[key] > 0)
    classes = {}
    for key in ('C2', 'C1'):
        cl = bin_classes(key)
        classes[key] = {c: cl[c] for c in ('lower_head', 'core_rings', 'can', 'downcomer',
                                           'upper_head')}
        classes[key]['fueled_by_class'] = {c: [b for b in cl[c] if b in set(fueled[key])]
                                           for c in ('lower_head', 'core_rings', 'can',
                                                     'downcomer', 'upper_head')}
    env = None
    if 'E' in keys:
        vE = arrays['E_V11_N']
        foot = 0 + use['E']['nr'] * 1
        c2n = float(arrays['C2_V11_N'].sum())
        env = {'rays': 'N', 'footprint_bin': foot, 'salt_footprint_cm3': float(vE[foot]),
               'salt_outside_footprint_cm3': float(vE.sum() - vE[foot]),
               'basket_outside_footprint_cm3': float(arrays['E_V32_N'].sum()
                                                     - arrays['E_V32_N'][foot]),
               'C2_total_salt_N_cm3': c2n,
               'footprint_vs_C2_N_rel': float(abs(vE[foot] - c2n) / c2n),
               'pass_reported': bool(vE.sum() - vE[foot] == 0.0)}
    rec.update({'meshes': {k: dict(use[k], **({'bin_classes': classes[k]} if k in classes
                                               else {})) for k in keys},
                'rays': {'N': n1, '4N': n4, 'definition': 'openmc.lib Mesh.material_volumes '
                         'n_samples (total rays over the three axes)'},
                'openmc_lib': lib, 'material_ids': material_ids, 'salt_material': SALT,
                'basket_material': BASKET, 'checks': checks, 'fueled_bins_4N': fueled,
                'roundoff_level_salt_bins_4N': roundoff, 'envelope_I3': env,
                'volumes_of_record': of_record_label,
                'definitions': {'of_record': RAYS_OF_RECORD_NOTE,
                                'fueled_bin': 'V11 > 0 at 4N (card def. D2)',
                                'V11': 'ray-traced volume of material 11 per bin, cm^3',
                                'V32': 'ray-traced volume of material 32 (basket mixture) per '
                                       'bin, cm^3',
                                'normalization': 'OpenMC renormalizes each bin to its exact '
                                                 'volume (sum over materials and void)'}})
    np.savez(out / VOLUME_NPZ, **arrays)
    rec['volumes_npz'] = {'name': VOLUME_NPZ, 'sha256': P.sha256(out / VOLUME_NPZ),
                          'keys': sorted(arrays)}
    rec['wall_time_s'] = time.monotonic() - t_start
    rec['tnas_openmc_wall_s'] = (lib.get('init_s', 0) + sum(c['wall_s'] for c in lib['calls'])
                                 + lib.get('finalize_s', 0)
                                 + (rerun['run']['init_s'] + sum(c['wall_s'] for c in
                                                                 rerun['run']['calls'])
                                    if rerun else 0.0))
    rec['peak_rss_self_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    stop_a = not checks['a']['pass']
    stop_bc = (not (checks['b']['pass'] and checks['c']['pass'])
               and not (rerun and rerun['pass']))
    rec['verdicts'] = {'a': checks['a']['pass'], 'b': checks['b']['pass'],
                       'c': checks['c']['pass'], 'rerun_16N': None if rerun is None
                       else rerun['pass'], 'd': checks['d']['pass'],
                       'e_flags': {k: checks['e'][k]['flag_f0_below_0.008']
                                   for k in ('C2', 'C1')}}
    rec['stops'] = {'a': stop_a, 'b_or_c': stop_bc}
    rec['pass'] = not (stop_a or stop_bc)
    rec['finished'] = P.now()
    _write_json(out / VOLUME_JSON, rec)
    _manifest(out, KIND_VOLUME, [VOLUME_JSON, VOLUME_NPZ],
              {'verdicts': rec['verdicts'], 'stops': rec['stops'], 'pass': rec['pass']})
    print(json.dumps({'verdicts': rec['verdicts'], 'stops': rec['stops'],
                      'wall_s': rec['wall_time_s']}, indent=1))
    return 0 if rec['pass'] else 1


# ================================================================ I5, I6

def entropy_mesh_elements():
    m = ET.Element('mesh', {'id': str(ENTROPY_MESH['id'])})
    for tag in ('dimension', 'lower_left', 'upper_right'):
        ET.SubElement(m, tag).text = ' '.join(str(x) for x in ENTROPY_MESH[tag])
    e = ET.Element('entropy_mesh')
    e.text = str(ENTROPY_MESH['id'])
    return m, e


def baseline_settings(deck_settings: Path, dst: Path, kind: str, budget: dict) -> dict:
    """settings.xml of an I5/I6 run (see the module docstring); returns the
    one-element record of the opt-in line."""
    values = {'particles': budget['particles'], 'batches': budget['batches'],
              'inactive': budget['inactive'], 'ifp_n_generation': B.IFP_N_GENERATION,
              'seed': int(budget['seed'])}
    if kind == 'i6':
        values['create_delayed_neutrons'] = 'false'
    root = ET.parse(deck_settings).getroot()
    for tag in ('ifp_n_generation', 'seed', 'create_delayed_neutrons', 'entropy_mesh', 'mesh',
                C.OPT_IN_TAG):
        _require(root.find(tag) is None, f'deck settings already set <{tag}>; refusing')
    stage = dst.with_name(dst.name + '.stage')
    B._write_settings(deck_settings, stage, values)
    tree = ET.parse(stage)
    r = tree.getroot()
    mesh, ent = entropy_mesh_elements()
    r.append(mesh)
    r.append(ent)
    ET.indent(tree, space='  ')
    tree.write(stage, xml_declaration=True, encoding='UTF-8')
    base = stage.read_text()
    final = C.add_opt_in_line(base, C.OPT_IN_TEXT['on'])
    one = C.one_element_check(base.encode(), final.encode(), C.OPT_IN_TEXT['on'])
    _require(one['pass'], f'the opt-in line breaks the one-element rule: {one}')
    dst.write_text(final)
    stage.unlink()
    _require(dst.read_text() == final, f'{dst} read back differs')
    return {'settings_additions': values, 'entropy_mesh': ENTROPY_MESH,
            'opt_in': {'element': C.OPT_IN_TAG, 'value': 'true', 'one_element_rule': one}}


def baseline_tallies_spec() -> dict:
    tl = {}
    for name in BASELINE_TALLIES:
        tid, mkey, kinds, scores, est, est_sp = B.EIGEN_TALLIES[name]
        _require(mkey is None and all(k == 'DelayedGroup' for k in kinds),
                 f'tally {name} is not a global (DelayedGroup-only) tally')
        filters = [{'type': 'DelayedGroup', 'id': B.DG_FILTER_ID,
                    'bins': list(range(1, B.DELAYED_FAMILIES + 1))} for _ in kinds]
        tl[name] = {'id': tid, 'filters': filters, 'scores': list(scores),
                    'estimator_xml': est, 'estimator_expected': est_sp}
    return tl


def cmd_baseline_generate(args) -> int:
    deck = Path(args.deck)
    label, dr = deck_of_record(deck)            # c2 (unchanged) or c3 (P12a), by sha256
    _require(label == 'c2' or args.kind == 'i6', "deck c3 takes --kind i6 only: its I5 is the "
             "salt-baseline of c2-sa (card addendum 2026-11-22, Q66)")
    budget = dict(BUDGETS[args.kind])
    for k in ('particles', 'batches', 'inactive', 'seed'):
        v = getattr(args, k)
        if v is not None:
            budget[k] = int(v)
    of_record = budget == BUDGETS[args.kind]
    _require(budget['inactive'] >= B.IFP_N_GENERATION, f'inactive {budget["inactive"]} < '
             f'ifp_n_generation {B.IFP_N_GENERATION} (OpenMC refuses it)')
    _require(budget['batches'] > budget['inactive'], 'batches must exceed inactive')
    pins = C.build_record_pins(args.build_record)
    out = _fresh_dir(args.out_dir)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out / n)
        _require(P.sha256(out / n) == DECK_PINS[label][n], f'copy of {n} differs from the deck')
    st = baseline_settings(deck / 'settings.xml', out / 'settings.xml', args.kind, budget)
    tl = baseline_tallies_spec()
    _, tobj = B.build_tallies({'meshes': {}, 'tallies': tl})
    tobj.export_to_xml(str(out / 'tallies.xml'))
    spec = {'kind': KIND_SPEC, 'task': TASK, 'phase': PHASE,
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION,
            'criterion': 'I5 eigenvalue baseline' if args.kind == 'i5'
            else 'I6 prompt-only baseline', 'run_kind': args.kind, 'budget': budget,
            'budget_of_record': BUDGETS[args.kind], 'of_record': of_record,
            'deck': {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins')},
            **st, 'tallies': tl,
            'expected_build': {k: pins[k] for k in C.BUILD_KEYS},
            'build_record': pins['build_record'],
            'cross_sections_expected_sha256': C.XS_SHA256, 'threads_expected': RUN_THREADS,
            'inputs_sha256': {n: P.sha256(out / n) for n in P.RUN_INPUTS},
            'generated': P.now(), 'host': platform.node(), 'tool': _tool_record()}
    if label == 'c3':                     # P12a: the I6 of deck c3 (tnas, P7b2 build)
        spec.update(c3_spec_entry())
    _write_json(out / SPEC_JSON, spec)
    print(f'{args.kind} run directory {out} (of record: {of_record})')
    return 0


def _scan_log(path: Path) -> dict:
    text = path.read_text(errors='replace') if path.is_file() else ''
    lines = text.splitlines()
    lost = [ln.strip() for ln in lines if any(p in ln for p in LOST_PATTERNS)]
    warn = {}
    for ln in lines:
        if 'WARNING' in ln:
            warn[ln.strip()] = warn.get(ln.strip(), 0) + 1
    rates = {}
    for ln in lines:
        m = re.search(r'Calculation Rate \((inactive|active)\)\s*=\s*([0-9.eE+]+)', ln)
        if m:
            rates[m.group(1)] = float(m.group(2))
    times = {}
    for ln in lines:
        m = re.search(r'(Total time [a-z ]+?)\s*=\s*([0-9.eE+-]+) seconds', ln)
        if m:
            times[m.group(1).strip()] = float(m.group(2))
    return {'n_lines': len(lines), 'lost_lines': lost[:20], 'n_lost_lines': len(lost),
            'warnings': [{'line': k, 'count': v} for k, v in sorted(warn.items())],
            'rates_particles_per_s': rates, 'times_s': times,
            'errors': [ln.strip() for ln in lines if 'ERROR' in ln][:20]}


def _load_spec(run_dir: Path) -> dict:
    p = run_dir / SPEC_JSON
    _require(p.is_file(), f'{run_dir} is not a baseline run directory (no {SPEC_JSON})')
    spec = json.loads(p.read_text())
    _require(spec.get('kind') == KIND_SPEC and spec.get('phase') == PHASE,
             f'{p}: kind {spec.get("kind")!r}, phase {spec.get("phase")!r}')
    return spec


def _i5_stops(i5_dir: Path) -> dict:
    """I5 readings (i) and (ii) from its run directory (statepoint, log)."""
    info = json.loads((i5_dir / B.RUN_INFO).read_text())
    sps = sorted(i5_dir.glob('statepoint.*.h5'))
    _require(sps, f'{i5_dir}: no statepoint')
    vals = C.statepoint_values(sps[-1])
    scan = _scan_log(i5_dir / B.RUN_LOG)
    lost = scan['n_lost_lines'] + len(list(i5_dir.glob('particle_*.h5')))
    k = vals['k_combined'][0]
    a = abs(k - 1.0)
    return {'returncode': info['returncode'], 'lost_particles': lost, 'k_combined': k,
            'abs_k_minus_1': a, 'stop_i': lost != 0, 'stop_ii': a > K_BANDS[1],
            'rates_particles_per_s': scan['rates_particles_per_s'],
            'wall_time_s': info['wall_time_s']}


def cmd_baseline_run(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    spec = _load_spec(run_dir)
    _require(Path(args.openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    _require(not (run_dir / RUN_EXTRA).exists(), f'{run_dir / RUN_EXTRA} exists (append-only)')
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(inputs == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    extra = {'kind': KIND_RUN_EXTRA, 'task': TASK, 'phase': PHASE, 'run_dir': str(run_dir),
             'run_kind': spec['run_kind'], 'of_record': spec['of_record'],
             'host': _host_record(), 'tool': _tool_record(), 'started': P.now()}
    _require(os.environ.get('OPENBLAS_NUM_THREADS') == RUN_THREADS,
             f'OPENBLAS_NUM_THREADS must be {RUN_THREADS} (card D1)')
    binary, chk = C.prerun_check(run_dir, args.openmc_binary, spec['expected_build'])
    extra['prerun_check'] = chk
    _require(chk['pass'], f'pre-run check fails (build, threads or cross sections): {chk}')
    label = spec_deck(spec)
    if args.cap_s is None:                # c2: P1's 5 h (unchanged); c3: P12's tnas cap 2 h
        args.cap_s = C3_TNAS_CAP_S if label == 'c3' else OWNER_CAP_S
    _c3_label(extra, label)
    if label == 'c3':                     # P12a: the I6 of deck c3 (Sa's salt-baseline is I5)
        _require(args.rates_from is None or spec['run_kind'] == 'i6', '--rates-from is for I6')
        if spec['of_record'] or args.gate_i5:
            extra['pre_i6_gate'] = gate = c3_pre_i6_gate(args, spec)
            if not gate['pass']:
                extra['refused'] = 'pre-I6 gate'
                _write_json(_refusal_path(run_dir), extra)
                raise Refused(f'I6 not started: {json.dumps(gate)[:400]}')
    else:
        _require(args.rates_from is None, '--rates-from is for the I6 of deck c3')
    # I6: the I5 stops and the projection gate (addendum 2 (i))
    if spec['run_kind'] == 'i6' and label == 'c2':
        if spec['of_record'] or args.gate_i5:
            _require(args.gate_i5, 'I6 of record needs --gate-i5 (the I5 run directory)')
            st = _i5_stops(Path(args.gate_i5))
            prior = []
            for p in args.prior_run_records or ():
                j = json.loads(Path(p).read_text())
                w = j.get('wall_time_s')
                _require(isinstance(w, (int, float)), f'{p}: no wall time')
                prior.append({'path': str(p), 'wall_s': float(w)})
            wall = sum(x['wall_s'] for x in prior) + float(args.prior_wall_extra_s)
            r_in = st['rates_particles_per_s'].get('inactive')
            r_act = st['rates_particles_per_s'].get('active')
            _require(r_in and r_act, f'{args.gate_i5}: no calculation rates in the log')
            b = spec['budget']
            n_in = b['particles'] * b['inactive']
            n_act = b['particles'] * (b['batches'] - b['inactive'])
            proj = n_in / r_in + n_act / r_act
            gate = {'i5': st, 'prior_runs': prior, 'prior_wall_extra_s': args.prior_wall_extra_s,
                    'tnas_wall_so_far_s': wall, 'i6_histories': [n_in, n_act],
                    'i6_projection_s': proj, 'projected_total_s': wall + proj,
                    'cap_s': args.cap_s,
                    'rule': 'not started when the tnas wall so far plus the I6 projection from '
                            "I5's rates exceeds the cap (addendum 2 (i)); not started on an I5 "
                            'stop (i) or (ii)'}
            gate['pass'] = bool(not st['stop_i'] and not st['stop_ii']
                                and wall + proj <= args.cap_s)
            extra['pre_i6_gate'] = gate
            if not gate['pass']:
                extra['refused'] = 'pre-I6 gate'
                _write_json(_refusal_path(run_dir), extra)
                raise Refused(f'I6 not started: {json.dumps(gate)[:400]}')
    pf = preflight(args.preflight_wait_s)
    extra['preflight'] = pf
    if not pf['pass']:
        extra['refused'] = 'preflight'
        _write_json(_refusal_path(run_dir), extra)
        raise Refused(f'preflight not clear (a CI job: {pf["ci_job"]}): {pf}')
    extra['data_files'] = data_files_hash(run_dir / 'materials.xml',
                                          Path(chk['cross_sections']['path']))
    t0 = time.monotonic()
    err = None
    try:
        B.run(run_dir, binary['path'], chk['cross_sections']['path'])
    except Exception as exc:      # noqa: BLE001  (recorded, then re-raised)
        err = exc
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    extra.update({'wall_time_s_wrapper': time.monotonic() - t0,
                  'peak_rss_children_bytes': raw * 1024,
                  'peak_rss_method': 'resource.getrusage(RUSAGE_CHILDREN).ru_maxrss x 1024 '
                                     'after the OpenMC child exited (max over the children: '
                                     'openmc, openmc --version, ldd, ps)',
                  'loadavg_end': list(os.getloadavg()), 'finished': P.now(),
                  'error': None if err is None else f'{type(err).__name__}: {err}'})
    _write_json(run_dir / RUN_EXTRA, extra)
    if err is not None:
        raise err
    print(f'run finished: {run_dir}')
    return 0


def _run_values(run_dir: Path, pins_expected: dict) -> dict:
    import h5py
    import openmc
    spec = _load_spec(run_dir)
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    extra = json.loads((run_dir / RUN_EXTRA).read_text())
    sps = sorted(run_dir.glob('statepoint.*.h5'))
    _require(sps, f'{run_dir}: no statepoint')
    sp_path = sps[-1]
    vals = C.statepoint_values(sp_path)
    with openmc.StatePoint(str(sp_path)) as sp:
        gt = {(r['name'].decode() if isinstance(r['name'], bytes) else str(r['name'])):
              [float(r['mean']), float(r['std_dev'])] for r in sp.global_tallies}
        t = sp.get_tally(name='ifp')
        ifp_sd = {sc: [float(t.get_values(scores=[sc], value='mean').ravel()[0]),
                       float(t.get_values(scores=[sc], value='std_dev').ravel()[0])]
                  for sc in ('ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator')}
        tdg = sp.get_tally(name='ifp_dg')
        fam = [float(x) for x in tdg.get_values(scores=['ifp-beta-numerator'],
                                                value='mean').ravel()]
        fam_sd = [float(x) for x in tdg.get_values(scores=['ifp-beta-numerator'],
                                                   value='std_dev').ravel()]
        n_real, n_batches = int(sp.n_realizations), int(sp.n_batches)
        n_inactive, n_particles = int(sp.n_inactive), int(sp.n_particles)
        seed = int(sp.seed)
    with h5py.File(sp_path, 'r') as f:
        entropy = [float(x) for x in f['entropy'][()]] if 'entropy' in f else None
    scan = _scan_log(run_dir / B.RUN_LOG)
    particles = sorted(p.name for p in run_dir.glob('particle_*.h5'))
    got = C.binary_values(info.get('openmc_binary') or {})
    want = {k: pins_expected[k] for k in C.BUILD_KEYS}
    pins = {'build': {'got': got, 'expected': want, 'equal': got == want},
            'cross_sections_sha256': (info.get('cross_sections') or {}).get('sha256'),
            'cross_sections_expected': C.XS_SHA256, 'OMP_NUM_THREADS': info.get('OMP_NUM_THREADS'),
            'OPENBLAS_NUM_THREADS': (extra.get('host') or {}).get('OPENBLAS_NUM_THREADS'),
            'host': info.get('host')}
    pins['pass'] = bool(got == want and pins['cross_sections_sha256'] == C.XS_SHA256
                        and pins['OMP_NUM_THREADS'] == RUN_THREADS
                        and pins['OPENBLAS_NUM_THREADS'] == RUN_THREADS)
    k, ksd = vals['k_combined']
    beta = vals['beta_eff']
    den = vals['ifp']['ifp-denominator']
    rel = {sc: v[1] / v[0] if v[0] else math.inf for sc, v in ifp_sd.items()}
    return {'run_dir': _rel(run_dir), 'spec': {k2: spec[k2] for k2 in
                                               ('run_kind', 'budget', 'of_record')},
            'statepoint': {'name': sp_path.name, 'sha256': P.sha256(sp_path)},
            'returncode': info['returncode'], 'wall_time_s': info['wall_time_s'],
            'host': info.get('host'), 'pins': pins,
            'libopenmc_sha256': got['libopenmc_sha256'],
            'commit_hash_printed': got['commit_hash_printed'],
            'k_combined': [k, ksd], 'beta_eff': beta, 'lambda_eff_s': vals['lambda_eff_s'],
            'beta_by_family': [x / den for x in fam],
            'beta_by_family_sd_first_order': [
                (x / den) * math.hypot(s / x if x else 0.0, rel['ifp-denominator'])
                for x, s in zip(fam, fam_sd)],
            'family_fractions': [x / den / beta if beta else None for x in fam],
            'ifp_sd_first_order': {
                'beta_eff': beta * math.hypot(rel['ifp-beta-numerator'], rel['ifp-denominator'])
                if beta else 0.0,
                'lambda_eff_s': vals['lambda_eff_s'] * math.sqrt(
                    rel['ifp-time-numerator'] ** 2 + rel['ifp-denominator'] ** 2 + (ksd / k) ** 2),
                'note': 'first-order ratio propagation of the tally standard deviations, '
                        'covariances neglected (P0 DT2 definition; reported only)'},
            'ifp_tally_mean_sd': ifp_sd, 'ifp': vals['ifp'],
            'opt_in_attribute': vals['opt_in_attribute'], 'leakage': gt.get('leakage'),
            'global_tallies': gt, 'n_realizations': n_real, 'batches': n_batches,
            'inactive': n_inactive, 'particles': n_particles, 'seed': seed,
            'entropy': entropy, 'log': scan, 'particle_restart_files': particles,
            'lost_particles': scan['n_lost_lines'] + len(particles),
            'peak_rss_bytes': extra.get('peak_rss_children_bytes'),
            'preflight': extra.get('preflight'), 'pre_i6_gate': extra.get('pre_i6_gate'),
            'data_files': extra.get('data_files'),
            'definitions': vals['definitions']}


def entropy_reading(H: list, inactive: int) -> dict:
    """I5 (iii): mean of batches 26-50 within +-3 sd of the active-batch mean
    (sd over active batches, ddof 1) -> P3 uses 50 inactive batches, else 100."""
    h = np.asarray(H, dtype=float)
    if len(h) <= inactive + 1 or inactive < ENTROPY_WINDOW[1]:
        return {'evaluable': False, 'n_batches': len(h), 'inactive': inactive,
                'reason': 'needs at least 50 inactive batches and 2 active batches',
                'p3_inactive_batches': None, 'within_3sd': None}
    w = h[ENTROPY_WINDOW[0] - 1:ENTROPY_WINDOW[1]]
    act = h[inactive:]
    m26, ma, sa = float(w.mean()), float(act.mean()), float(act.std(ddof=1))
    within = abs(m26 - ma) <= ENTROPY_NSD * sa
    return {'evaluable': True, 'window_batches': list(ENTROPY_WINDOW), 'mean_window': m26,
            'active_batches': [inactive + 1, len(h)], 'mean_active': ma, 'sd_active': sa,
            'deviation_in_sd': abs(m26 - ma) / sa if sa > 0 else None,
            'within_3sd': bool(within), 'p3_inactive_batches': 50 if within else 100}


def k_reading(k: float) -> str:
    a = abs(k - 1.0)
    if a <= K_BANDS[0]:
        return 'within the |k - 1| <= 0.02 band (c2 carries c0\'s salt, not the design loading)'
    if a <= K_BANDS[1]:
        return 'recorded (0.02 < |k - 1| <= 0.05); P1 proceeds'
    return 'STOP for the owner (|k - 1| > 0.05)'


def cmd_baseline_record(args) -> int:
    if args.i6 and spec_deck(_load_spec(Path(args.i6))) == 'c3':
        return cmd_baseline_record_c3(args)       # P12a
    _require(args.i5, 'baseline record of deck c2 needs --i5 (the I5 run directory)')
    _require(args.i5_readings is None, '--i5-readings is the I5 of deck c3')
    if args.cap_s is None:
        args.cap_s = OWNER_CAP_S
    out = _fresh_dir(args.out_dir)
    intake = json.loads((Path(args.intake) / INTAKE_JSON).read_text())
    _require(intake.get('kind') == KIND_INTAKE, f'{args.intake}: not an intake record')
    s5 = _load_spec(Path(args.i5))
    pins_expected = s5['expected_build']
    i5 = _run_values(Path(args.i5), pins_expected)
    i6 = _run_values(Path(args.i6), pins_expected) if args.i6 else None
    rec = {'kind': KIND_BASELINE, 'task': TASK, 'phase': PHASE,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'written': P.now(),
           'host': _host_record(), 'tool': _tool_record(),
           'intake': {'path': _rel(Path(args.intake) / INTAKE_JSON),
                      'sha256': P.sha256(Path(args.intake) / INTAKE_JSON)},
           'build_record': C.build_record_pins(args.build_record)['build_record']}
    # I1 after
    decks = {lab: ROOT / d['path'] if not Path(d['path']).is_absolute() else Path(d['path'])
             for lab, d in intake['I1']['decks'].items()}
    after = decks_sha256(decks)
    before = intake['I1']['decks_sha256_before']
    rec['I1_after'] = {'decks_sha256_before': before, 'decks_sha256_after': after,
                       'equal': after == before,
                       'pins_equal': all(after[l] == DECK_PINS[l] for l in after)}
    rec['I1_after']['pass'] = bool(rec['I1_after']['equal'] and rec['I1_after']['pins_equal'])
    data_ref = intake['I2'].get('data_files_sha256')
    # I5
    k, ksd = i5['k_combined']
    ent = entropy_reading(i5['entropy'], i5['inactive']) if i5['entropy'] else None
    z = abs(k - X6_K) / math.hypot(ksd, X6_K_SD)
    i5r = {'values': i5,
           'readings': {
               'i_lost_particles': {'lost': i5['lost_particles'], 'pass': i5['lost_particles'] == 0,
                                    'stop': i5['lost_particles'] != 0},
               'ii_k': {'k': k, 'abs_k_minus_1': abs(k - 1.0), 'bands': K_BANDS,
                        'reading': k_reading(k), 'stop': abs(k - 1.0) > K_BANDS[1]},
               'iii_entropy': ent,
               'iv_z_vs_X6': {'k_I5': k, 'sd_I5': ksd, 'k_X6': X6_K, 'sd_X6': X6_K_SD, 'z': z,
                              'above_3': bool(z > Z_RECORD),
                              'note': 'same deck, settings and seed 1 as P0 DT2 but not the same '
                                      'particle count or batches: not independent; z > 3 is '
                                      'recorded for the verifier (not a stop)'}},
           'of_record': i5['spec']['of_record'],
           'data_files_equal_intake': (i5['data_files'] or {}).get('files_sha256') == data_ref}
    i5r['pass'] = bool(i5r['readings']['i_lost_particles']['pass']
                       and not i5r['readings']['ii_k']['stop'] and i5['returncode'] == 0
                       and i5['pins']['pass'] and (ent or {}).get('evaluable') is True
                       and i5r['of_record']
                       and i5r['data_files_equal_intake']
                       and (i5['opt_in_attribute'] or {}).get('on') is True)
    rec['I5'] = i5r
    # I6
    if i6 is not None:
        kp, kpsd = i6['k_combined']
        bp = 1.0 - kp / k
        bp_sd = (kp / k) * math.hypot(kpsd / kp, ksd / k)
        rec['I6'] = {'values': i6, 'k_p': [kp, kpsd], 'beta_prompt_method': bp,
                     'beta_prompt_method_sd': bp_sd, 'beta_eff_ifp_I5': i5['beta_eff'],
                     'beta_eff_ifp_I5_sd': i5['ifp_sd_first_order']['beta_eff'],
                     'ratio_prompt_to_ifp': bp / i5['beta_eff'] if i5['beta_eff'] else None,
                     'difference_in_sd': (bp - i5['beta_eff']) / math.hypot(
                         bp_sd, i5['ifp_sd_first_order']['beta_eff']),
                     'definitions': {'beta_prompt_method': '1 - k_p/k, k = I5 k_combined',
                                     'sd': '(k_p/k) sqrt((sd_p/k_p)^2 + (sd_k/k)^2), independent '
                                           'runs (seeds 1 and 2)'},
                     'of_record': i6['spec']['of_record'],
                     'data_files_equal_intake': (i6['data_files'] or {}).get('files_sha256')
                     == data_ref,
                     'create_delayed_neutrons': 'false (settings.xml)'}
        rec['I6']['pass'] = bool(i6['returncode'] == 0 and i6['pins']['pass']
                                 and i6['lost_particles'] == 0 and rec['I6']['of_record']
                                 and rec['I6']['data_files_equal_intake'])
    else:
        rec['I6'] = None
    # I7
    vol = None
    if args.volumes:
        vj = json.loads((Path(args.volumes) / VOLUME_JSON).read_text())
        vol = {'path': _rel(Path(args.volumes) / VOLUME_JSON),
               'sha256': P.sha256(Path(args.volumes) / VOLUME_JSON),
               'tnas_openmc_wall_s': vj.get('tnas_openmc_wall_s'),
               'wall_time_s': vj.get('wall_time_s'), 'host': (vj.get('host') or {}).get(
                   'hostname'), 'calls': [{k2: c[k2] for k2 in ('mesh', 'n_samples', 'wall_s')}
                                          for c in vj['openmc_lib']['calls']]}
    r5 = i5['log']['rates_particles_per_s']
    r6 = i6['log']['rates_particles_per_s'] if i6 else {}
    I = (ent or {}).get('p3_inactive_batches') or 100
    pilot = 2 * (1e5 * 10 / r5['inactive'] + 1e5 * 20 / r5['active'])
    p3 = 5 * (1e5 * I / r5['inactive'] + 1e5 * 100 / r5['active'])
    walls = {'volumes': vol['wall_time_s'] if vol else None, 'I5': i5['wall_time_s'],
             'I6': i6['wall_time_s'] if i6 else None,
             'smoke_and_other': float(args.extra_wall_s)}
    total = sum(v for v in walls.values() if v)
    rec['I7'] = {
        'rates_particles_per_s': {'I5': r5, 'I6': r6, 'X6_P0_DT2_c2': X6_RATES},
        'rate_ratios_to_X6': {'I5': {k2: r5[k2] / X6_RATES[k2] for k2 in r5},
                              'I6': {k2: r6[k2] / X6_RATES[k2] for k2 in r6}},
        'active_over_inactive': {'I5': r5['active'] / r5['inactive'],
                                 'I6': r6['active'] / r6['inactive'] if r6 else None},
        'peak_rss_bytes': {'I5': i5['peak_rss_bytes'],
                           'I6': i6['peak_rss_bytes'] if i6 else None},
        'pre_i6_projection': (i6 or {}).get('pre_i6_gate'),
        'tnas_wall_s': walls, 'tnas_wall_total_s': total, 'cap_s': args.cap_s,
        'cap_note': ('card P1 cap 4 h (14400 s); owner 2026-10-14 raised it to 5 h after the I4 '
                     'stop' if args.cap_s == OWNER_CAP_S else 'card P1 cap 4 h (the original, '
                     'before the owner raised it to 5 h)' if args.cap_s == CAP_S
                     else f'cap {args.cap_s} s (neither the card\'s 4 h nor the owner\'s 5 h)'),
        'volumes': vol,
        'projections_s': {
            'P2_pilot_E7': pilot,
            'P2_pilot_definition': "seeds 901, 902: 1e5 x 30 batches (10 inactive) each, at "
                                   "I5's rates",
            'P3_T3': p3, 'P3_inactive_batches_I': I,
            'P3_definition': "5 seeds x (1e5 x I inactive + 1e5 x 100 active) histories at I5's "
                             'rates (card E7 T3 form with I5 instead of the pilot rate)',
            'caveat': "lower bounds: I5 tallies only IFP scores; the P2/P3 TFM tally set (MG "
                      "campaign set on C1 and C2) lowers the active rate, which E7's pilot "
                      'measures'}}
    rec['verdicts'] = {'I1_after': rec['I1_after']['pass'], 'I5': i5r['pass'],
                       'I6': rec['I6']['pass'] if rec['I6'] else None,
                       'I5_iii_P3_inactive': I, 'I5_ii_reading': i5r['readings']['ii_k']['reading'],
                       'I5_iv_z': z}
    rec['stops'] = {'I5_i': i5r['readings']['i_lost_particles']['stop'],
                    'I5_ii': i5r['readings']['ii_k']['stop'],
                    'tnas_over_cap': total > args.cap_s}
    rec['pass'] = bool(rec['I1_after']['pass'] and i5r['pass'] and rec['I6'] is not None
                       and rec['I6']['pass'] and not any(rec['stops'].values()))
    _write_json(out / BASELINE_JSON, rec)
    _manifest(out, KIND_BASELINE, [BASELINE_JSON], {'verdicts': rec['verdicts'],
                                                    'stops': rec['stops'], 'pass': rec['pass']})
    print(json.dumps({'verdicts': rec['verdicts'], 'stops': rec['stops']}, indent=1))
    return 0 if rec['pass'] else 1


# ================================================================ I4 exact (addendum 2026-10-14)
#
# Method E (core layers z in [0, 170.027] cm): exact 2-D areas per (cross-section, ring,
# material) of the extruded lattice and the root annuli, on S_lo (z < z_b) and S_hi (z > z_b).
# H-X (head layers): the lower and upper heads as solids of revolution (the upper one minus the
# three pipes). No ray tracing; owl only. Criteria: card addendum 2026-10-14, section 3.5.

EXACT_SCHEMA_VERSION = 2
Z_B = 6.349999999999994                 # the only z-plane under cell 4275 (addendum Y4)
Z_LO_EVAL, Z_HI_EVAL = 3.0, 85.0        # where S_lo and S_hi are evaluated
LATTICE_CELL, R_CUT = 4275, 70.168      # cell 4275 = -2 1 -3 (cylinder 3)
CORE_ROOT_CELLS = (4275, 4276, 4277, 4278)
CORE_SURFACES = (1, 2, 3, 4, 5, 6)
ANNULI = ((4276, SALT, 70.168, 70.485), (4277, 26, 70.485, 71.12), (4278, SALT, 71.12, 73.66))
SLAB = {'r_max': 73.66, 'z': (0.0, CORE_TOP)}
GAUSS_N = 16                            # stated order per breakpoint interval (2n = 32 of record)
MERGE_TOL = 1e-12
HOLE, VOID = -3, -1
PHI_32 = 0.1292957219416082             # basket salt volume fraction (P0 corrections record)
TAU = 1e-9                              # fueled-bin threshold (def. D2 amended)
NEAR_TAU = 1e-6
DOWNCOMER_EXACT = math.pi * (73.66 ** 2 - 71.12 ** 2) * CORE_TOP
CLOSED_FORMS = {'standard_element': {'row': 14, 'col': 10, 'universe': 659,
                                     'A_11': 5.750487933111993},
                'A_32_total': 20.268299163899912,
                'dA11_lo_minus_hi': {'C2': {0: 25.31260159592699, 1: 35.49229589577274},
                                     'C1': {0: 60.80489749169973}},
                'basket_per_layer_area': {'C2': {0: 8.437533865308996, 1: 11.830765298590915},
                                          'C1': {0: 20.268299163899912}},
                'basket_totals': {'C2': {0: 1434.6085705168925, 1: 2011.5495314235175},
                                  'C1': {0: 3446.15810194041}},
                'basket_total': 3446.15810194041}
T_BAND = (578546.0, 583143.4)
HEADS = {
    'lower': {'cell': 4321, 'plane': 56706, 'cyl': 56707, 'sphere': 56708, 'switch': 56709,
              'torus': 56712, 'z_cap': 0.0},
    'upper': {'cell': 4320, 'plane': 56720, 'cyl': 56721, 'sphere': 56722, 'switch': 56723,
              'torus': 56724, 'z_cap': CORE_TOP},
}
PIPES = {'surfaces': (56618, 56652, 56669), 'rho': 3.01625, 'top': 237.846,
         'centers': ((5.08, 5.08), (-5.08, -5.08), (-5.08, 5.08))}
H1_RADII = [3.5 * i for i in range(22)]          # 0, 3.5, ..., 73.5
H1_AZIMUTHS = (0.0, 1.5 * math.pi)
H1_TOL_CM = 1e-9
H1_PIPE_Z = (175.0, 185.0, 192.0)
TOL = {'a': 1e-3, 'a_prime': 1e-9, 'b_E1': 1e-9, 'b_E2': 1e-10, 'b_E3': 1e-10, 'B': 1e-9,
       'h2': 1e-10, 'h3': 5e-3, 'c': 1e-9}


# ------------------------------------------------------------- CSG of the XML deck

_TOK = re.compile(r'\s*(\(|\)|\||~|[+-]?\d+)')


def parse_region(text):
    """OpenMC region text -> AST: ('hs', id, '+'|'-'), ('and', [...]), ('or', [...]),
    ('not', node); juxtaposition is intersection, '|' union (lowest), '~' complement."""
    if text is None or not text.strip():
        return None
    toks, pos = [], 0
    text = text.strip()
    while pos < len(text):
        m = _TOK.match(text, pos)
        _require(m is not None, f'region {text!r}: cannot parse at {pos}')
        toks.append(m.group(1))
        pos = m.end()
    i = 0

    def peek():
        return toks[i] if i < len(toks) else None

    def union():
        nonlocal i
        items = [inter()]
        while peek() == '|':
            i += 1
            items.append(inter())
        return items[0] if len(items) == 1 else ('or', items)

    def inter():
        items = [unary()]
        while peek() not in (None, ')', '|'):
            items.append(unary())
        return items[0] if len(items) == 1 else ('and', items)

    def unary():
        nonlocal i
        t = peek()
        _require(t is not None, f'region {text!r}: unexpected end')
        if t == '~':
            i += 1
            return ('not', unary())
        if t == '(':
            i += 1
            n = union()
            _require(peek() == ')', f'region {text!r}: missing )')
            i += 1
            return n
        i += 1
        v = int(t)
        return ('hs', abs(v), '-' if t.startswith('-') else '+')
    node = union()
    _require(i == len(toks), f'region {text!r}: trailing tokens')
    return node


def region_surfaces(node, out=None) -> set:
    out = set() if out is None else out
    if node is None:
        return out
    if node[0] == 'hs':
        out.add(node[1])
    elif node[0] == 'not':
        region_surfaces(node[1], out)
    else:
        for n in node[1]:
            region_surfaces(n, out)
    return out


def parse_deck_csg(geometry_xml: Path) -> dict:
    root = ET.parse(geometry_xml).getroot()
    surfaces = {}
    for s in root.findall('surface'):
        surfaces[int(s.get('id'))] = {'type': s.get('type'),
                                      'coeffs': [float(x) for x in s.get('coeffs').split()],
                                      'boundary': s.get('boundary')}
    cells, by_u = {}, {}
    for order, c in enumerate(root.findall('cell')):
        cid = int(c.get('id'))
        mat = c.get('material')
        cells[cid] = {'id': cid, 'order': order, 'universe': int(c.get('universe', '0')),
                      'material': None if mat is None else (VOID if mat == 'void' else int(mat)),
                      'fill': None if c.get('fill') is None else int(c.get('fill')),
                      'region': parse_region(c.get('region')),
                      'region_text': c.get('region'),
                      'translation': c.get('translation'), 'rotation': c.get('rotation')}
        by_u.setdefault(cells[cid]['universe'], []).append(cid)
    lattices = {}
    for lat in root.findall('lattice'):
        rows = [[int(u) for u in r.split()] for r in
                (lat.findtext('universes') or '').splitlines() if r.strip()]
        lattices[int(lat.get('id'))] = {
            'id': int(lat.get('id')), 'rows': rows,
            'dimension': [int(x) for x in lat.findtext('dimension').split()],
            'pitch': [float(x) for x in lat.findtext('pitch').split()],
            'lower_left': [float(x) for x in lat.findtext('lower_left').split()],
            'outer': int(lat.findtext('outer')) if lat.findtext('outer') else None}
    return {'surfaces': surfaces, 'cells': cells, 'by_u': by_u, 'lattices': lattices}


def surface_value(s: dict, x, y, z):
    """OpenMC's surface function f (positive halfspace f > 0) for the types of the deck."""
    t, c = s['type'], s['coeffs']
    if t == 'x-plane':
        return x - c[0]
    if t == 'y-plane':
        return y - c[0]
    if t == 'z-plane':
        return np.full(np.shape(x), z - c[0])
    if t == 'plane':
        return c[0] * x + c[1] * y + c[2] * z - c[3]
    if t == 'z-cylinder':
        return (x - c[0]) ** 2 + (y - c[1]) ** 2 - c[2] ** 2
    if t == 'quadric':
        a, b, cc, d, e, f, g, h, j, k = c
        return (a * x * x + b * y * y + cc * z * z + d * x * y + e * y * z + f * x * z + g * x
                + h * y + j * z + k)
    raise ValueError(f'surface type {t} is not supported by the 2-D locator')


def eval_region(node, surfaces: dict, x, y, z, cache: dict):
    kind = node[0]
    if kind == 'hs':
        sid = node[1]
        if sid not in cache:
            cache[sid] = surface_value(surfaces[sid], x, y, z)
        f = cache[sid]
        return f > 0 if node[2] == '+' else f < 0
    if kind == 'not':
        return ~eval_region(node[1], surfaces, x, y, z, cache)
    out = eval_region(node[1][0], surfaces, x, y, z, cache)
    for n in node[1][1:]:
        m = eval_region(n, surfaces, x, y, z, cache)
        out = (out & m) if kind == 'and' else (out | m)
    return out


def locate(csg: dict, u: int, x, y, z, stats: dict):
    """Material id per point of universe u (local coordinates, fixed z): the first cell in
    file order that contains the point; fills recurse with the same coordinates (no
    translation under the lattice). HOLE where no cell; stats counts points in > 1 cell."""
    n = len(x)
    mat = np.full(n, HOLE, dtype=np.int64)
    count = np.zeros(n, dtype=np.int64)
    cache = {}
    for cid in csg['by_u'][u]:
        c = csg['cells'][cid]
        m = (np.ones(n, dtype=bool) if c['region'] is None
             else eval_region(c['region'], csg['surfaces'], x, y, z, cache))
        count += m
        sel = m & (mat == HOLE)
        if not sel.any():
            continue
        if c['material'] is not None:
            mat[sel] = c['material']
        else:
            _require(c['fill'] not in csg['lattices'], f'cell {cid}: a lattice below the lattice')
            mat[sel] = locate(csg, c['fill'], x[sel], y[sel], z, stats)
    stats['overlap_points'] = stats.get('overlap_points', 0) + int((count > 1).sum())
    return mat


# ------------------------------------------------------------- (P) precondition

def _universes_under(csg: dict, u: int, seen=None) -> set:
    seen = set() if seen is None else seen
    if u in seen:
        return seen
    seen.add(u)
    for cid in csg['by_u'].get(u, ()):
        f = csg['cells'][cid]['fill']
        if f is None:
            continue
        if f in csg['lattices']:
            lat = csg['lattices'][f]
            for uu in {v for r in lat['rows'] for v in r} | ({lat['outer']} if lat['outer']
                                                             is not None else set()):
                _universes_under(csg, uu, seen)
        else:
            _universes_under(csg, f, seen)
    return seen


def curve_of(s: dict):
    """The 2-D curve of a z-invariant surface: ('line', A, B, D) for A x + B y = D,
    ('circle', xc, yc, R), ('z', z0) for a z-plane; None if not z-invariant or not a
    circle/line (the method's premise)."""
    t, c = s['type'], s['coeffs']
    if t == 'x-plane':
        return ('line', 1.0, 0.0, c[0])
    if t == 'y-plane':
        return ('line', 0.0, 1.0, c[0])
    if t == 'z-plane':
        return ('z', c[0])
    if t == 'plane':
        return ('line', c[0], c[1], c[3]) if c[2] == 0.0 else None
    if t == 'z-cylinder':
        return ('circle', c[0], c[1], c[2])
    if t == 'quadric':
        a, b, cc, d, e, f, g, h, j, k = c
        if cc == 0.0 and e == 0.0 and f == 0.0 and j == 0.0 and d == 0.0 and a == b and a > 0:
            xc, yc = -g / (2 * a), -h / (2 * a)
            r2 = xc * xc + yc * yc - k / a
            return ('circle', xc, yc, math.sqrt(r2)) if r2 > 0 else None
        return None
    return None


def _ivals_norm(iv):
    iv = sorted((max(0.0, a), min(SLAB['r_max'], b)) for a, b in iv)
    out = []
    for a, b in iv:
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _ivals_and(p, q):
    out = []
    for a, b in p:
        for c, d in q:
            lo, hi = max(a, c), min(b, d)
            if hi > lo:
                out.append((lo, hi))
    return _ivals_norm(out)


def _ivals_not(p):
    out, lo = [], 0.0
    for a, b in _ivals_norm(p):
        if a > lo:
            out.append((lo, a))
        lo = b
    if lo < SLAB['r_max']:
        out.append((lo, SLAB['r_max']))
    return out


ALL_R = [(0.0, SLAB['r_max'])]


def slab_sets(node, surfaces: dict, notes: list):
    """(under, over) approximations, as r-interval sets on [0, 73.66), of where a root region
    holds inside the open core slab 0 < z < 170.027: z-planes and near-z-planes are constant
    there, axis-centred cylinders (and quadric cylinders) exact; anything else unknown."""
    kind = node[0]
    if kind == 'hs':
        s = surfaces[node[1]]
        t, c = s['type'], s['coeffs']
        pos = node[2] == '+'
        z0 = None
        if t == 'z-plane':
            z0 = c[0]
        elif t == 'plane' and c[2] != 0.0 and abs(c[0]) <= 1e-12 * abs(c[2]) \
                and abs(c[1]) <= 1e-12 * abs(c[2]):
            z0 = c[3] / c[2]
            tilt = (abs(c[0]) + abs(c[1])) / abs(c[2])
            notes.append({'surface': node[1], 'treated_as_z_plane': z0, 'tilt': tilt,
                          'z_deviation_cm_at_73.66': tilt * SLAB['r_max'],
                          'sliver_bound_cm3': (2.0 / 3.0) * tilt * SLAB['r_max'] ** 3})
            pos = (node[2] == '+') == (c[2] > 0)      # sign of f along +z
        if z0 is not None:
            lo, hi = SLAB['z']
            if z0 <= lo:
                val = pos        # z > z0 everywhere in the slab
            elif z0 >= hi:
                val = not pos
            else:
                return [], ALL_R
            return (ALL_R, ALL_R) if val else ([], [])
        circ = curve_of(s) if t in ('z-cylinder', 'quadric') else None
        if t == 'quadric' and circ is None:
            a, b = c[0], c[1]
            if a > 0 and a == b and all(abs(v) <= QUADRIC_CYL_TOL * a for v in
                                        (c[2], c[3], c[4], c[5], c[6], c[7], c[8])) and c[9] < 0:
                circ = ('circle', 0.0, 0.0, math.sqrt(-c[9] / a))
                notes.append({'surface': node[1], 'treated_as_cylinder_r': circ[3]})
        if circ is not None and circ[0] == 'circle' and circ[1] == 0.0 and circ[2] == 0.0:
            inside = [(0.0, circ[3])]
            sset = _ivals_not(inside) if pos else _ivals_norm(inside)
            return sset, sset
        return [], ALL_R
    if kind == 'not':
        u, o = slab_sets(node[1], surfaces, notes)
        return _ivals_not(o), _ivals_not(u)
    parts = [slab_sets(n, surfaces, notes) for n in node[1]]
    if kind == 'and':
        u, o = parts[0]
        for a, b in parts[1:]:
            u, o = _ivals_and(u, a), _ivals_and(o, b)
        return u, o
    u = _ivals_norm([iv for a, _ in parts for iv in a])
    o = _ivals_norm([iv for _, b in parts for iv in b])
    return u, o


def precondition(csg: dict, intake: dict) -> dict:
    """(P1)-(P3) of addendum 2026-10-14 section 3.2."""
    unis = _universes_under(csg, csg['cells'][LATTICE_CELL]['fill'])
    surf_ids, bad_cells, zplanes = set(), [], {}
    for u in sorted(unis):
        for cid in csg['by_u'].get(u, ()):
            c = csg['cells'][cid]
            if c['translation'] is not None or c['rotation'] is not None:
                bad_cells.append(cid)
            ss = region_surfaces(c['region'])
            surf_ids |= ss
            for sid in ss:
                if csg['surfaces'][sid]['type'] == 'z-plane':
                    zplanes.setdefault(csg['surfaces'][sid]['coeffs'][0], set()).add(u)
    types, unsupported = {}, []
    for sid in sorted(surf_ids):
        s = csg['surfaces'][sid]
        key = s['type']
        types[key] = types.get(key, 0) + 1
        if curve_of(s) is None:
            unsupported.append({'surface': sid, 'type': s['type'], 'coeffs': s['coeffs']})
    p1 = {'universes_reached': len(unis), 'surface_types': types,
          'unsupported_surfaces': unsupported[:20], 'n_unsupported': len(unsupported),
          'cells_with_rotation_or_translation': bad_cells,
          'z_planes': {repr(z): sorted(us) for z, us in sorted(zplanes.items())}}
    p1['pass'] = bool(not unsupported and not bad_cells and list(zplanes) == [Z_B]
                      and sorted(zplanes[Z_B]) == [606, 611, 724, 729])
    # (P2) root cells meeting the slab
    root_u = csg['cells'][LATTICE_CELL]['universe']
    meeting, notes, per_cell = [], [], {}
    for cid in csg['by_u'][root_u]:
        c = csg['cells'][cid]
        if c['region'] is None:
            meeting.append(cid)
            continue
        u, o = slab_sets(c['region'], csg['surfaces'], notes)
        per_cell[str(cid)] = {'over_r_intervals': o, 'under_r_intervals': u}
        if o:
            meeting.append(cid)
    core_surfs = set()
    for cid in CORE_ROOT_CELLS:
        core_surfs |= region_surfaces(csg['cells'][cid]['region'])
    sliver = max((n['sliver_bound_cm3'] for n in notes if 'sliver_bound_cm3' in n), default=0.0)
    p2 = {'root_cells_meeting_slab': sorted(meeting), 'expected': list(CORE_ROOT_CELLS),
          'surfaces_of_core_root_cells': sorted(core_surfs), 'notes': notes,
          'tilt_sliver_bound_cm3': sliver, 'per_cell': per_cell}
    p2['pass'] = bool(sorted(meeting) == list(CORE_ROOT_CELLS)
                      and sorted(core_surfs) == list(CORE_SURFACES) and sliver <= 1e-9)
    # (P3) the intake's salt classes
    per = intake['I3']['salt_cells']['per_cell']
    allowed = {'lattice fuel': [4275], 'below thimbles': [4275], 'basket mixture': [4275],
               'gap': [4276], 'downcomer': [4278], 'upper head': [4320], 'lower head': [4321]}
    bad = {cid: v['class'] for cid, v in per.items()
           if v['class'] not in allowed or any(rc not in allowed[v['class']]
                                                for rc in v['root_cells'])}
    p3 = {'n_salt_cells': len(per), 'violations': bad, 'pass': not bad}
    return {'P1': p1, 'P2': p2, 'P3': p3, 'pass': bool(p1['pass'] and p2['pass'] and p3['pass'])}


# ------------------------------------------------------------- method E

def _gauss_cos(a: float, b: float, n: int):
    """Nodes and weights of Gauss-Legendre on [0, 1] under x = a + (b - a)(1 - cos pi u)/2
    (smooths square-root endpoint behaviour)."""
    t, w = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (t + 1.0)
    x = a + (b - a) * 0.5 * (1.0 - np.cos(np.pi * u))
    wx = 0.5 * w * (b - a) * 0.5 * np.pi * np.sin(np.pi * u)
    return x, wx


def _intersections_x(c1, c2, lo, hi) -> list:
    """x-coordinates of the intersections of two curves inside [lo, hi] (both coordinates
    within the box)."""
    out = []
    if c1[0] == 'line' and c2[0] == 'line':
        _, a1, b1, d1 = c1
        _, a2, b2, d2 = c2
        det = a1 * b2 - a2 * b1
        if det != 0.0:
            x = (d1 * b2 - d2 * b1) / det
            y = (a1 * d2 - a2 * d1) / det
            out.append((x, y))
    elif c1[0] == 'circle' and c2[0] == 'circle':
        _, x1, y1, r1 = c1
        _, x2, y2, r2 = c2
        dx, dy = x2 - x1, y2 - y1
        dd = math.hypot(dx, dy)
        if 0.0 < dd <= r1 + r2 and dd >= abs(r1 - r2):
            a = (r1 * r1 - r2 * r2 + dd * dd) / (2 * dd)
            h2 = max(r1 * r1 - a * a, 0.0)
            h = math.sqrt(h2)
            xm, ym = x1 + a * dx / dd, y1 + a * dy / dd
            out += [(xm + h * dy / dd, ym - h * dx / dd), (xm - h * dy / dd, ym + h * dx / dd)]
    else:
        line, circ = (c1, c2) if c1[0] == 'line' else (c2, c1)
        _, a, b, d = line
        _, xc, yc, r = circ
        nrm = math.hypot(a, b)
        a, b, d = a / nrm, b / nrm, d / nrm
        dist = d - (a * xc + b * yc)
        if abs(dist) <= r:
            h = math.sqrt(max(r * r - dist * dist, 0.0))
            px, py = xc + a * dist, yc + b * dist
            out += [(px - b * h, py + a * h), (px + b * h, py - a * h)]
    return [x for x, y in out if lo - 1e-9 <= x <= hi + 1e-9 and lo - 1e-9 <= y <= hi + 1e-9]


def _curve_xs(c) -> list:
    """Breakpoints of one curve: a vertical line's x, a circle's tangencies xc +- R."""
    if c[0] == 'line' and c[2] == 0.0:
        return [c[3] / c[1]]
    if c[0] == 'circle':
        return [c[1] - c[3], c[1] + c[3]]
    return []


def _local_breakpoints(csg: dict, u: int, local: list, half: float, cache: dict) -> list:
    """Breakpoints from the element's own curves (cached per universe)."""
    if u not in cache:
        xs = [x for c in local for x in _curve_xs(c)]
        cur = local + _box_lines(half)
        for i in range(len(local)):
            for j in range(i + 1, len(cur)):
                xs += _intersections_x(local[i], cur[j], -half, half)
        cache[u] = xs
    return cache[u]


def _box_lines(half: float) -> list:
    """The element box edges y = +-half (x = +-half are breakpoints already)."""
    return [('line', 0.0, 1.0, -half), ('line', 0.0, 1.0, half)]


def _breakpoints(local_xs: list, local: list, glob: list, half: float) -> list:
    """All x where the vertical-line intersection pattern can change: the box edges, every
    vertical line, every circle tangency, and every pairwise intersection among the element's
    curves, the global circles and the box's horizontal edges."""
    xs = [-half, half] + list(local_xs)
    for k, g in enumerate(glob):
        xs += _curve_xs(g)
        for c in local + glob[k + 1:] + _box_lines(half):
            xs += _intersections_x(g, c, -half, half)
    xs = sorted(x for x in xs if -half <= x <= half)
    out = [xs[0]]
    for x in xs[1:]:
        if x - out[-1] > MERGE_TOL:
            out.append(x)
    out[-1] = half
    return out


def _graded_intervals(bps: list, sing) -> list:
    """The breakpoint intervals, each graded geometrically toward an end that has a circle
    tangency (a square-root branch point of the integrand) just outside it at a distance
    delta smaller than the interval: sub-intervals of lengths delta, delta, 2 delta, 4 delta,
    ... from that end, so that every sub-interval keeps the branch point at least its own
    length away (the cosine map handles branch points on an end itself)."""
    out = []
    for a, b in zip(bps[:-1], bps[1:]):
        if b - a <= MERGE_TOL:
            continue
        right = sing[sing > b + MERGE_TOL]
        left = sing[sing < a - MERGE_TOL]
        db = float(right.min() - b) if right.size else math.inf
        da = float(a - left.max()) if left.size else math.inf
        pts = {a, b}
        L = b - a
        for d, sgn, end in ((db, -1.0, b), (da, 1.0, a)):
            if d < L / 2:
                step = d
                q = end + sgn * step
                while abs(q - end) < L / 2:
                    pts.add(q)
                    step *= 2.0
                    q = end + sgn * step
        pts = sorted(pts)
        out += [(u, v) for u, v in zip(pts[:-1], pts[1:]) if v - u > MERGE_TOL]
    return out


def _element_surface_curves(csg: dict, u: int, cache: dict) -> list:
    if u not in cache:
        sids = set()
        for uu in _universes_under(csg, u):
            for cid in csg['by_u'].get(uu, ()):
                sids |= region_surfaces(csg['cells'][cid]['region'])
        curves = []
        for sid in sorted(sids):
            cv = curve_of(csg['surfaces'][sid])
            _require(cv is not None, f'surface {sid}: not a line or circle (precondition)')
            if cv[0] != 'z':
                curves.append(cv)
        cache[u] = curves
    return cache[u]


def element_areas(csg: dict, u: int, X: float, Y: float, half: float, ring_edges, z: float,
                  n: int, curve_cache: dict, bp_cache: dict, stats: dict) -> dict:
    """Areas of every material per ring (global r) of one lattice element at height z,
    restricted to r < R_CUT (cell 4275). Returns {material: array(n_rings)}."""
    local = _element_surface_curves(csg, u, curve_cache)
    rmin = math.hypot(max(abs(X) - half, 0.0), max(abs(Y) - half, 0.0))
    rmax = math.hypot(abs(X) + half, abs(Y) + half)
    glob = [('circle', -X, -Y, r) for r in sorted(set(list(ring_edges) + [R_CUT]))
            if rmin < r < rmax and r > 0]
    bps = _breakpoints(_local_breakpoints(csg, u, local, half, bp_cache), local, glob, half)
    curves = local + glob
    sing = np.unique([x for c in curves if c[0] == 'circle' for x in _curve_xs(c)])
    xs, ws = [], []
    for a, b in _graded_intervals(bps, sing):
        x, w = _gauss_cos(a, b, n)
        xs.append(x)
        ws.append(w)
    X_n, W_n = np.concatenate(xs), np.concatenate(ws)
    cols = [np.full(len(X_n), -half), np.full(len(X_n), half)]
    for c in curves:
        if c[0] == 'line':
            if c[2] != 0.0:
                cols.append((c[3] - c[1] * X_n) / c[2])
        else:
            disc = c[3] * c[3] - (X_n - c[1]) ** 2
            s = np.sqrt(np.where(disc > 0, disc, np.nan))
            cols += [c[2] - s, c[2] + s]
    Yc = np.stack(cols, axis=1)
    Yc = np.where((Yc >= -half) & (Yc <= half), Yc, np.nan)
    Yc.sort(axis=1)
    seg = np.diff(Yc, axis=1)
    mid = 0.5 * (Yc[:, 1:] + Yc[:, :-1])
    ok = np.isfinite(seg) & (seg > 0)
    rows = np.nonzero(ok)
    xm = X_n[rows[0]]
    ym = mid[ok]
    L = seg[ok] * W_n[rows[0]]
    rg = np.hypot(xm + X, ym + Y)
    inside = rg < R_CUT
    xm, ym, L, rg = xm[inside], ym[inside], L[inside], rg[inside]
    mat = locate(csg, u, xm, ym, z, stats)
    ring = np.searchsorted(np.asarray(ring_edges), rg, side='right') - 1
    out = {}
    stats['hole_area'] = stats.get('hole_area', 0.0) + float(L[mat == HOLE].sum())
    for m in np.unique(mat):
        sel = mat == m
        out[int(m)] = np.bincount(ring[sel], weights=L[sel], minlength=len(ring_edges) - 1)
    return out


def core_lattice(csg: dict) -> dict:
    """The lattice under cell 4275 (4275 -> universe 1335 -> cell 4274 -> lattice 1334)."""
    f = csg['cells'][LATTICE_CELL]['fill']
    while f not in csg['lattices']:
        cells = csg['by_u'][f]
        _require(len(cells) == 1 and csg['cells'][cells[0]]['region'] is None,
                 f'universe {f} under cell {LATTICE_CELL} is not a plain container')
        f = csg['cells'][cells[0]]['fill']
    return csg['lattices'][f]


def core_areas(csg: dict, mesh: dict, z: float, n: int) -> dict:
    """A_m(S, i) of one cross-section (CSG at height z) on a mesh's rings: the lattice
    elements inside r < R_CUT plus the root annuli 4276-4278; per-element totals too."""
    lat = core_lattice(csg)
    edges = list(mesh['r_edges'])
    nring = len(edges) - 1
    p = lat['pitch'][0]
    half = p / 2.0
    ny = lat['dimension'][1]
    areas, per_element, stats = {}, {}, {}
    curve_cache, bp_cache = {}, {}
    for row, us in enumerate(lat['rows']):
        iy = ny - 1 - row
        for ix, u in enumerate(us):
            X = lat['lower_left'][0] + (ix + 0.5) * p
            Y = lat['lower_left'][1] + (iy + 0.5) * p
            if math.hypot(max(abs(X) - half, 0.0), max(abs(Y) - half, 0.0)) >= R_CUT:
                continue
            ea = element_areas(csg, u, X, Y, half, edges, z, n, curve_cache, bp_cache, stats)
            for m, v in ea.items():
                areas[m] = areas.get(m, np.zeros(nring)) + v
            per_element[(row, ix)] = {'universe': u, 'by_material': {m: float(v.sum())
                                                                    for m, v in ea.items()}}
    for cid, m, ra, rb in ANNULI:
        v = np.zeros(nring)
        for i in range(nring):
            lo, hi = max(edges[i], ra), min(edges[i + 1], rb)
            if hi > lo:
                v[i] = math.pi * (hi * hi - lo * lo)
        areas[m] = areas.get(m, np.zeros(nring)) + v
    return {'areas': areas, 'per_element': per_element, 'stats': stats}


# ------------------------------------------------------------- H-X heads

def axis_cylinder_radius(s: dict) -> float:
    """Radius of an axis-centred z-cylinder, or of a quadric a x^2 + a y^2 + k whose other
    coefficients are <= 1e-12 a (the deck's rotated cylinders); ValueError otherwise."""
    c = s['coeffs']
    if s['type'] == 'z-cylinder' and c[0] == 0.0 and c[1] == 0.0:
        return c[2]
    if s['type'] == 'quadric':
        a, b = c[0], c[1]
        if a > 0 and a == b and all(abs(v) <= QUADRIC_CYL_TOL * a for v in c[2:9]) and c[9] < 0:
            return math.sqrt(-c[9] / a)
    raise ValueError(f'surface {s} is not an axis-centred cylinder')


def head_geometry(csg: dict, which: str) -> dict:
    h = HEADS[which]
    S = csg['surfaces']
    _require(S[h['sphere']]['type'] == 'sphere' and S[h['torus']]['type'] == 'z-torus',
             f'{which} head: sphere {h["sphere"]} / torus {h["torus"]} types differ')
    sph = S[h['sphere']]['coeffs']          # x0 y0 z0 R
    tor = S[h['torus']]['coeffs']           # x0 y0 z0 A B C
    _require(abs(sph[0]) <= 1.5e-14 and abs(sph[1]) <= 1.5e-14 and tor[0] == 0.0
             and tor[1] == 0.0 and tor[4] == tor[5],
             f'{which} head: sphere or torus not on the axis / torus not circular')
    neglected = {'sphere_xy0_cm': sph[:2],
                 'switch_quadric_terms': S[h['switch']]['coeffs'][2:9]
                 if S[h['switch']]['type'] == 'quadric' else None,
                 'cyl_quadric_terms': S[h['cyl']]['coeffs'][2:9]
                 if S[h['cyl']]['type'] == 'quadric' else None}
    return {'which': which, 'sphere_z0': sph[2], 'sphere_R': sph[3],
            'torus_z0': tor[2], 'torus_A': tor[3], 'torus_B': tor[4], 'torus_C': tor[5],
            'r_switch': axis_cylinder_radius(S[h['switch']]),
            'r_outer': axis_cylinder_radius(S[h['cyl']]), 'z_cap': h['z_cap'],
            'neglected': neglected}


def head_z_boundary(g: dict, r: float) -> float:
    """z of the salt boundary at radius r: the bottom of the lower head or the top of the
    upper head (sphere inside r_switch, torus outside)."""
    if r < g['r_switch']:
        s = math.sqrt(max(g['sphere_R'] ** 2 - r * r, 0.0))
        return g['sphere_z0'] - s if g['which'] == 'lower' else g['sphere_z0'] + s
    u = (r - g['torus_A']) / g['torus_C']
    s = g['torus_B'] * math.sqrt(max(1.0 - u * u, 0.0))
    return g['torus_z0'] - s if g['which'] == 'lower' else g['torus_z0'] + s


def _head_r_at_z(g: dict, z: float) -> list:
    """Radii where the boundary crosses height z (for breakpoints)."""
    out = []
    dz = z - g['sphere_z0']
    if g['sphere_R'] ** 2 - dz * dz > 0:
        out.append(math.sqrt(g['sphere_R'] ** 2 - dz * dz))
    t = (z - g['torus_z0']) / g['torus_B']
    if abs(t) < 1:
        out.append(g['torus_A'] + g['torus_C'] * math.sqrt(1 - t * t))
    return out


def pipe_theta(r: float) -> float:
    d, rho = math.hypot(*PIPES['centers'][0]), PIPES['rho']
    if r <= 0 or abs(r - d) >= rho:
        return 0.0
    c = (r * r + d * d - rho * rho) / (2 * r * d)
    return 2.0 * math.acos(max(-1.0, min(1.0, c)))


def head_bin_volume(g: dict, r1: float, r2: float, z1: float, z2: float, n: int) -> float:
    """Salt volume of the head in the bin [r1, r2) x [z1, z2): integral of w(r) r h(r) dr,
    w = 2 pi (lower) or 2 pi - 3 theta(r) (upper, the three pipes), h the salt height."""
    lower = g['which'] == 'lower'
    zlo, zhi = (z1, min(z2, g['z_cap'])) if lower else (max(z1, g['z_cap']), z2)
    if zhi <= zlo:
        return 0.0
    rr2 = min(r2, g['r_outer'])
    if rr2 <= r1:
        return 0.0
    bps = {r1, rr2}
    for x in (g['r_switch'],) + ((math.hypot(*PIPES['centers'][0]) - PIPES['rho'],
                                  math.hypot(*PIPES['centers'][0]) + PIPES['rho'])
                                 if not lower else ()):
        if r1 < x < rr2:
            bps.add(x)
    for zz in (zlo, zhi):
        for x in _head_r_at_z(g, zz):
            if r1 < x < rr2:
                bps.add(x)
    bps = sorted(bps)
    total = 0.0
    for a, b in zip(bps[:-1], bps[1:]):
        if b - a <= MERGE_TOL:
            continue
        xs, ws = _gauss_cos(a, b, n)
        for r, w in zip(xs, ws):
            zb = head_z_boundary(g, r)
            h = (zhi - max(zlo, zb)) if lower else (min(zhi, zb) - zlo)
            if h <= 0:
                continue
            wt = 2 * math.pi if lower else 2 * math.pi - 3 * pipe_theta(r)
            total += w * wt * r * h
    return total


def head_volumes(csg: dict, mesh: dict, n: int) -> dict:
    """V_11 of the head bins of a mesh (both heads), per flat bin."""
    nr, nz = mesh['nr'], mesh['nz']
    r, z = mesh['r_edges'], mesh['z_edges']
    V = np.zeros(nr * nz)
    by_head = {}
    for which in ('lower', 'upper'):
        g = head_geometry(csg, which)
        v = np.zeros(nr * nz)
        for iz in range(nz):
            if which == 'lower' and z[iz] >= 0.0 or which == 'upper' and z[iz + 1] <= CORE_TOP:
                continue
            for ir in range(nr):
                v[ir + nr * iz] = head_bin_volume(g, r[ir], r[ir + 1], z[iz], z[iz + 1], n)
        by_head[which] = v
        V += v
    return {'V': V, 'by_head': by_head}


def h1_checks(geometry_xml: Path, materials_xml: Path, csg: dict) -> dict:
    """(h1): the salt boundary z(r) of both heads by bisection with openmc.Geometry.find
    against the formulas, and the pipe exclusions."""
    import openmc
    mats = openmc.Materials.from_xml(str(materials_xml))
    geom = openmc.Geometry.from_xml(str(geometry_xml), materials=mats)

    def is_salt(p):
        cell = geom.find(p)[-1]
        f = getattr(cell, 'fill', None)
        return isinstance(f, openmc.Material) and f.id == SALT
    out = {'points': [], 'pipes': []}
    worst = 0.0
    for which, (zs, zn) in (('lower', (-1e-3, -30.0)), ('upper', (CORE_TOP + 1e-3, 230.0))):
        g = head_geometry(csg, which)
        for phi in H1_AZIMUTHS:
            for r in H1_RADII:
                x, y = r * math.cos(phi), r * math.sin(phi)
                a, b = zs, zn
                ok = is_salt((x, y, a)) and not is_salt((x, y, b))
                for _ in range(60):
                    m = 0.5 * (a + b)
                    if is_salt((x, y, m)):
                        a = m
                    else:
                        b = m
                zb = 0.5 * (a + b)
                zf = head_z_boundary(g, r)
                d = abs(zb - zf)
                worst = max(worst, d if ok else math.inf)
                out['points'].append({'head': which, 'r': r, 'phi': phi, 'z_bisect': zb,
                                      'z_formula': zf, 'abs_diff_cm': d, 'bracket_ok': ok})
    rho = PIPES['rho']
    pipes_ok = True
    for (cx, cy) in PIPES['centers']:
        d = math.hypot(cx, cy)
        ux, uy = cx / d, cy / d
        for zz in H1_PIPE_Z:
            p_in = (cx + 0.9 * rho * ux, cy + 0.9 * rho * uy, zz)
            p_out = (cx + 1.1 * rho * ux, cy + 1.1 * rho * uy, zz)
            a, b = is_salt(p_in), is_salt(p_out)
            pipes_ok &= (not a) and b
            out['pipes'].append({'center': [cx, cy], 'z': zz, 'salt_at_0.9rho': a,
                                 'salt_at_1.1rho': b})
    out.update({'max_abs_diff_cm': worst, 'tol_cm': H1_TOL_CM, 'pipes_pass': bool(pipes_ok),
                'pass': bool(worst <= H1_TOL_CM and pipes_ok)})
    return out


# ------------------------------------------------------------- the exact volume record

P1R1_PINS = {'volume_record.json': '15d49c361170bfc330359a7ac54546c99870733ca054e49bf9fd4a1183d755d1',
             'volumes.npz': 'cddb07b79c582e9979d90d804306a5526a8692bbb66cacea624c56b917dc761c'}
INTAKE_PIN = 'd5e3854b8f207ea6d28b4a677e5bc6c72ce09f560809329f42a89a1b7e5494d6'


def _layer_overlaps(z_edges) -> np.ndarray:
    """(nz, 2): lengths of [z_k, z_k+1] inside [0, z_b] and inside [z_b, 170.027]."""
    z = np.asarray(z_edges)
    lo = np.clip(np.minimum(z[1:], Z_B) - np.maximum(z[:-1], 0.0), 0.0, None)
    hi = np.clip(np.minimum(z[1:], CORE_TOP) - np.maximum(z[:-1], Z_B), 0.0, None)
    return np.stack([lo, hi], axis=1)


def _relerr(a, b):
    return abs(a - b) / abs(b) if b != 0 else (0.0 if a == 0 else math.inf)


def exact_mesh(csg: dict, key: str, n: int, mats: list) -> dict:
    """Method E and H-X on one mesh at quadrature order n; area and volume columns in the
    order of mats (every deck material, then void -1 and hole -3)."""
    m = mesh_defs()[key]
    nr, nz = m['nr'], m['nz']
    t0 = time.monotonic()
    S = {'lo': core_areas(csg, m, Z_LO_EVAL, n), 'hi': core_areas(csg, m, Z_HI_EVAL, n)}
    extra = (set(S['lo']['areas']) | set(S['hi']['areas'])) - set(mats)
    _require(not extra, f'{key}: materials {sorted(extra)} are not in the deck')
    A = {s: np.stack([S[s]['areas'].get(mm, np.zeros(nr)) for mm in mats], axis=1)
         for s in S}                                            # (nr, n_mat)
    ov = _layer_overlaps(m['z_edges'])                          # (nz, 2)
    V = (ov[:, 0][:, None, None] * A['lo'][None] + ov[:, 1][:, None, None] * A['hi'][None])
    heads = head_volumes(csg, m, n)
    t_core = time.monotonic() - t0
    return {'mesh': m, 'materials': mats, 'A': A, 'V_core': V.reshape(nz * nr, len(mats)),
            'heads': heads, 'per_element': {s: S[s]['per_element'] for s in S},
            'stats': {s: S[s]['stats'] for s in S}, 'wall_s': t_core}


B_E1_DEFINITION = ('per cross-section s (lo, hi): max over rings i of |sum_m A[i, m] - ring_i| '
                   '/ ring_i, the sum over the materials and void only (the HOLE column, -3, '
                   'excluded), and hole_area_cm2[s] = sum_i A[i, HOLE]; pass: max_rel <= tol and '
                   'hole_area_cm2[s] <= tol x sum_i ring_i (the area of the mesh\'s rings) in '
                   'both cross-sections (TASK-20261124-03 M1, owner OQ-11 (a))')


def b_e1_check(A: dict, ring, ih: int, overlap_points: dict) -> dict:
    """(b-E1) on the exact areas A[s] (rings x materials, s = 'lo', 'hi'; column ih the HOLE):
    B_E1_DEFINITION. The HOLE column is set to 0 in a copy before the row sums, so a record
    whose HOLE column is all zero keeps its values bit for bit."""
    ring = np.asarray(ring, dtype=float)
    e1, hole = {}, {}
    for s in ('lo', 'hi'):
        a = np.array(A[s], dtype=float)
        hole[s] = float(a[:, ih].sum())
        a[:, ih] = 0.0
        e1[s] = float(np.max(np.abs(a.sum(axis=1) - ring) / ring))
    hole_max = TOL['b_E1'] * float(ring.sum())
    return {'max_rel': max(e1.values()), 'by_cross_section': e1, 'hole_area_cm2': hole,
            'hole_area_max_cm2': hole_max, 'overlap_points': overlap_points,
            'tol': TOL['b_E1'], 'definition': B_E1_DEFINITION,
            'pass': bool(max(e1.values()) <= TOL['b_E1']
                         and all(h <= hole_max for h in hole.values()))}


def cmd_volumes_exact(args) -> int:
    out = _fresh_dir(args.out_dir)
    deck = Path(args.deck)
    t_start = time.monotonic()
    rec = {'kind': KIND_VOLUME, 'task': TASK, 'phase': PHASE,
           'artifact_schema_version': EXACT_SCHEMA_VERSION, 'started': P.now(),
           'method': {'core_layers': 'E: exact 2-D areas per (cross-section, ring, material), '
                                     'cosine-mapped Gauss-Legendre in x between every breakpoint, '
                                     'exact crossings in y',
                      'heads': 'H-X: solids of revolution (upper minus the three pipes), 1-D '
                               'quadrature in r between breakpoints',
                      'order': {'stated': int(args.order), 'of_record': 2 * int(args.order)},
                      'card': 'addendum 2026-10-14 (Q22 = H-X, owner 2026-10-14)'},
           'host': _host_record(), 'tool': _tool_record()}
    dr = deck_record('c2', deck)
    rec['deck'] = {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins', 'blob_equal_pins')}
    _require(dr['sha256_equal_pins'], f'{deck} is not the deck of record c2 (sha256 pins)')
    ip = Path(args.intake) / INTAKE_JSON
    _require(P.sha256(ip) == INTAKE_PIN, f'{ip} is not the intake of record ({INTAKE_PIN})')
    intake = json.loads(ip.read_text())
    p1 = Path(args.p1r1_volumes)
    for name, pin in P1R1_PINS.items():
        _require(P.sha256(p1 / name) == pin, f'{p1 / name} is not the pinned p1-r1 record')
    old = np.load(p1 / VOLUME_NPZ)
    rec['inputs'] = {'intake': {'path': _rel(ip), 'sha256': INTAKE_PIN},
                     'p1_r1_volumes': {n: {'path': _rel(p1 / n), 'sha256': s}
                                       for n, s in P1R1_PINS.items()}}
    csg = parse_deck_csg(deck / 'geometry.xml')
    pre = precondition(csg, intake)
    rec['precondition'] = pre
    if not pre['pass']:
        rec.update({'pass': False, 'stops': {'P': True}, 'finished': P.now()})
        _write_json(out / VOLUME_JSON, rec)
        _manifest(out, KIND_VOLUME, [VOLUME_JSON], {'pass': False, 'stops': rec['stops']})
        print('precondition (P) fails: stop for the planner')
        return 1
    n1, n2 = int(args.order), 2 * int(args.order)
    mat_list = sorted(int(m.get('id')) for m in
                      ET.parse(deck / 'materials.xml').getroot().findall('material')) + [VOID, HOLE]
    res = {key: {n: exact_mesh(csg, key, n, mat_list) for n in (n1, n2)} for key in ('C2', 'C1')}
    rec['h1'] = h1_checks(deck / 'geometry.xml', deck / 'materials.xml', csg)
    arrays, checks, per_mesh = {'material_ids_note': np.asarray('area/volume columns: '
                                                                'M_material_ids; -1 void, -3 hole')}, {}, {}
    ring_area = {}
    for key in ('C2', 'C1'):
        r_lo, r_hi = res[key][n1], res[key][n2]
        m = r_hi['mesh']
        nr, nz = m['nr'], m['nz']
        mats = r_hi['materials']
        bv = analytic_bin_volumes(m)
        cl = bin_classes(key)
        core_iz = list(range(cl['core_layers_iz'][0], cl['core_layers_iz'][1] + 1))
        core_bins = np.zeros(nr * nz, dtype=bool)
        for iz in core_iz:
            core_bins[iz * nr:(iz + 1) * nr] = True
        i11, i32 = mats.index(SALT), mats.index(BASKET)
        Vc = r_hi['V_core']
        Vh = r_hi['heads']['V']
        V11 = np.where(core_bins, Vc[:, i11], Vh)
        V32 = np.where(core_bins, Vc[:, i32], 0.0)
        V11_lo = np.where(core_bins, r_lo['V_core'][:, r_lo['materials'].index(SALT)],
                          r_lo['heads']['V'])
        # (b-E1)
        ring = math.pi * np.diff(np.asarray(m['r_edges']) ** 2)
        ring_area[key] = ring
        bE1 = b_e1_check(r_hi['A'], ring, mats.index(HOLE),
                         {s: r_hi['stats'][s].get('overlap_points', 0) for s in ('lo', 'hi')})
        # (b-E2)
        worst, n_judged, new_nonzero = 0.0, 0, 0
        ih = mats.index(HOLE)
        for s in ('lo', 'hi'):
            Alo = r_lo['A'][s].copy()
            Ahi = r_hi['A'][s].copy()
            Alo[:, ih] = Ahi[:, ih] = 0.0          # roundoff holes are reported in (b-E1)
            pos = Ahi > 0
            n_judged += int(pos.sum())
            d = np.abs(Alo[pos] - Ahi[pos]) / Ahi[pos]
            worst = max(worst, float(d.max()) if d.size else 0.0)
            new_nonzero += int(((Alo > 0) & ~pos).sum())
        bE2 = {'orders': [n1, n2], 'max_rel': worst, 'n_judged': n_judged,
               'nonzero_only_at_low_order': new_nonzero, 'tol': TOL['b_E2'],
               'pass': bool(worst <= TOL['b_E2'] and new_nonzero == 0)}
        # (h2)
        hv1, hv2 = r_lo['heads']['V'], r_hi['heads']['V']
        hpos = hv2 > 0
        h2 = {'orders': [n1, n2], 'n_judged': int(hpos.sum()),
              'max_rel': float(np.max(np.abs(hv1[hpos] - hv2[hpos]) / hv2[hpos])),
              'zero_mismatch': int(((hv1 > 0) != hpos).sum()), 'tol': TOL['h2']}
        h2['pass'] = bool(h2['max_rel'] <= TOL['h2'] and h2['zero_mismatch'] == 0)
        # (a), (a')
        dc = float(V11[cl['downcomer']].sum())
        a = {'sum_cm3': dc, 'reference_cm3': DOWNCOMER_REF, 'rel': _relerr(dc, DOWNCOMER_REF),
             'tol': TOL['a']}
        a['pass'] = bool(a['rel'] <= TOL['a'])
        ap = {'sum_cm3': dc, 'reference_cm3': DOWNCOMER_EXACT, 'rel': _relerr(dc, DOWNCOMER_EXACT),
              'tol': TOL['a_prime']}
        ap['pass'] = bool(ap['rel'] <= TOL['a_prime'])
        # (b-E3)
        cf = CLOSED_FORMS
        lat = core_lattice(csg)
        se = cf['standard_element']
        se_u = lat['rows'][se['row']][se['col']]
        se_vals = {s: r_hi['per_element'][s][(se['row'], se['col'])]['by_material'].get(SALT, 0.0)
                   for s in ('lo', 'hi')}
        a32 = {s: float(r_hi['A'][s][:, i32].sum()) for s in ('lo', 'hi')}
        dA = r_hi['A']['lo'][:, i11] - r_hi['A']['hi'][:, i11]
        want = cf['dA11_lo_minus_hi'][key]
        dA_res = {}
        dA_ok = True
        for i in range(nr):
            if i in want:
                rel = _relerr(float(dA[i]), want[i])
                dA_res[str(i)] = {'value': float(dA[i]), 'closed_form': want[i], 'rel': rel}
                dA_ok &= rel <= TOL['b_E3']
            else:
                dA_res[str(i)] = {'value': float(dA[i]), 'closed_form': 0.0,
                                  'exactly_zero': bool(dA[i] == 0.0)}
                dA_ok &= bool(dA[i] == 0.0)
        bE3 = {'standard_element': {'row': se['row'], 'col': se['col'], 'universe': se_u,
                                    'universe_expected': se['universe'],
                                    'A_11': se_vals, 'closed_form': se['A_11'],
                                    'rel': {s: _relerr(v, se['A_11']) for s, v in se_vals.items()}},
               'A_32_total': {'values': a32, 'closed_form': cf['A_32_total'],
                              'rel': {s: _relerr(v, cf['A_32_total']) for s, v in a32.items()}},
               'dA11_lo_minus_hi': dA_res, 'tol': TOL['b_E3']}
        bE3['pass'] = bool(se_u == se['universe']
                           and all(v <= TOL['b_E3'] for v in bE3['standard_element']['rel'].values())
                           and all(v <= TOL['b_E3'] for v in bE3['A_32_total']['rel'].values())
                           and dA_ok)
        # (B)
        h = np.diff(np.asarray(m['z_edges']))
        Bres, B_ok = {}, True
        V32m = V32.reshape(nz, nr)
        for i in range(nr):
            col = V32m[:, i]
            if i in cf['basket_per_layer_area'][key]:
                per = cf['basket_per_layer_area'][key][i]
                rels = [_relerr(float(col[iz]), per * h[iz]) for iz in core_iz]
                head0 = all(col[iz] == 0.0 for iz in range(nz) if iz not in core_iz)
                tot = float(col.sum())
                Bres[str(i)] = {'per_layer_max_rel': max(rels), 'total_cm3': tot,
                                'total_closed_form': cf['basket_totals'][key][i],
                                'total_rel': _relerr(tot, cf['basket_totals'][key][i]),
                                'head_layers_exactly_zero': head0}
                B_ok &= max(rels) <= TOL['B'] and head0 and \
                    Bres[str(i)]['total_rel'] <= TOL['B']
            else:
                z0 = bool(np.all(col == 0.0))
                Bres[str(i)] = {'exactly_zero': z0}
                B_ok &= z0
        btot = float(V32.sum())
        Bres['total'] = {'cm3': btot, 'closed_form': cf['basket_total'],
                         'rel': _relerr(btot, cf['basket_total'])}
        B_ok &= Bres['total']['rel'] <= TOL['B']
        Bres['pass'] = bool(B_ok)
        Bres['tol'] = TOL['B']
        # (h3)
        olds = {lab: old[f'{key}_V11_{lab}'] for lab in ('N', '4N', '16N')}
        nz_l = [iz for iz in range(nz) if m['z_edges'][iz + 1] <= 0.0]
        nz_u = [iz for iz in range(nz) if m['z_edges'][iz] >= CORE_TOP]
        h3 = {'tol': TOL['h3']}
        h3_ok = True
        for which, layers in (('lower', nz_l), ('upper', nz_u)):
            tot = float(r_hi['heads']['by_head'][which].sum())
            cmp_ = {}
            for lab, v in olds.items():
                ot = float(v.reshape(nz, nr)[layers].sum())
                cmp_[lab] = {'p1_r1_cm3': ot, 'rel': _relerr(tot, ot)}
                h3_ok &= cmp_[lab]['rel'] <= TOL['h3']
            h3[which] = {'exact_cm3': tot, 'layers_iz': layers, 'against_p1_r1': cmp_}
        h3['pass'] = bool(h3_ok)
        # (T) (C2 only)
        core_ring_salt = float(V11.reshape(nz, nr)[core_iz, :cl['n_core_rings']].sum())
        T_ = None
        if key == 'C2':
            T_ = {'core_ring_salt_cm3': core_ring_salt, 'band': list(T_BAND),
                  'p1_r1': {lab: float(v.reshape(nz, nr)[core_iz, :cl['n_core_rings']].sum())
                            for lab, v in olds.items()},
                  'pass': bool(T_BAND[0] <= core_ring_salt <= T_BAND[1])}
        # (d), (F), (e), (R)
        Vseq = V11 + PHI_32 * V32
        thr = TAU * bv
        d_bad = [int(b) for b in np.flatnonzero((V32 > thr) & ~(V11 > thr))]
        d_ = {'bins_with_material_32': [int(b) for b in np.flatnonzero(V32 > thr)],
              'bins_with_32_and_no_11': d_bad, 'tau': TAU, 'pass': not d_bad,
              'basket_salt_share': {str(int(b)): float(PHI_32 * V32[b] / V11[b])
                                    if V11[b] > 0 else None
                                    for b in np.flatnonzero(V32 > thr)}}
        fueled = [int(b) for b in np.flatnonzero(V11 > thr)]
        fueled_seq = [int(b) for b in np.flatnonzero(Vseq > thr)]
        near = {str(int(b)): float(V11[b] / bv[b]) for b in
                np.flatnonzero((V11 > thr) & (V11 <= NEAR_TAU * bv))}
        F_ = {'tau': TAU, 'definition': 'V_11 > 1e-9 V_bin (def. D2 amended; Q20: P1 uses V_11)',
              'fueled_bins': fueled, 'n_fueled': len(fueled), 'n_bins': nr * nz,
              'near_threshold': near, 'fueled_with_salt_eq': fueled_seq,
              'same_set_with_salt_eq': fueled == fueled_seq,
              'positive_but_not_fueled': [int(b) for b in np.flatnonzero((V11 > 0) & ~(V11 > thr))],
              'by_class': {c: [b for b in cl[c] if b in set(fueled)]
                           for c in ('lower_head', 'core_rings', 'can', 'downcomer', 'upper_head')}}
        e_ = {}
        for lab, vv in (('V_11', V11), ('V_salt_eq', Vseq)):
            r = _fl5_iii(vv.reshape(nz, nr)[core_iz, :cl['n_core_rings']])
            e_[lab] = {k: r[k] for k in ('f0', 'fl5_iii_estimate', 'flag_f0_below_0.008',
                                         'ring_fractions')}
        e_['of_record'] = 'V_11 (Q20: P1 unchanged)'
        hb = ~core_bins
        jud = hb & (V11 >= 1e-4 * V11.sum())
        o16 = olds['16N']
        R_ = {'head_vs_p1_r1_16N_max_rel': float(np.max(np.abs(V11[jud] - o16[jud]) / V11[jud])),
              'head_vs_p1_r1_16N_worst_bin': int(np.flatnonzero(jud)[np.argmax(
                  np.abs(V11[jud] - o16[jud]) / V11[jud])]),
              'core_can_bins': cl['can'],
              'core_can_bins_exactly_zero': bool(np.all(V11[cl['can']] == 0.0)),
              'salt_eq_total_cm3': float(Vseq.sum()), 'salt_total_cm3': float(V11.sum()),
              'basket_salt_eq_cm3': float(PHI_32 * V32.sum())}
        checks[key] = {'a': a, 'a_prime': ap, 'b_E1': bE1, 'b_E2': bE2, 'b_E3': bE3, 'B': Bres,
                       'h2': h2, 'h3': h3, 'T': T_, 'd': d_, 'e': e_, 'F': F_, 'R': R_}
        method = np.where(core_bins, 'E', 'H-X')
        arrays.update({f'{key}_r_edges': np.asarray(m['r_edges']),
                       f'{key}_phi_edges': np.asarray(m['phi_edges']),
                       f'{key}_z_edges': np.asarray(m['z_edges']), f'{key}_bin_volume': bv,
                       f'{key}_V11': V11, f'{key}_V32': V32, f'{key}_V_salt_eq': Vseq,
                       f'{key}_V11_order{n1}': V11_lo, f'{key}_method': method,
                       f'{key}_fueled': V11 > thr,
                       f'{key}_core_volumes_by_material': Vc,
                       f'{key}_material_ids': np.asarray(mats),
                       f'{key}_areas_S_lo': r_hi['A']['lo'], f'{key}_areas_S_hi': r_hi['A']['hi'],
                       f'{key}_areas_S_lo_order{n1}': r_lo['A']['lo'],
                       f'{key}_areas_S_hi_order{n1}': r_lo['A']['hi'],
                       f'{key}_head_lower': r_hi['heads']['by_head']['lower'],
                       f'{key}_head_upper': r_hi['heads']['by_head']['upper'],
                       f'{key}_ring_area': ring})
        per_mesh[key] = {'wall_s': {n1: r_lo['wall_s'], n2: r_hi['wall_s']},
                         'bin_classes': {c: cl[c] for c in ('lower_head', 'core_rings', 'can',
                                                            'downcomer', 'upper_head')},
                         'materials': mats}
    # (c): C2 aggregated to C1, all bins
    agg = aggregate_c2_to_c1(arrays['C2_V11'])
    c1v = arrays['C1_V11']
    pos = c1v > 0
    crel = np.abs(agg[pos] - c1v[pos]) / c1v[pos]
    agg32 = aggregate_c2_to_c1(arrays['C2_V32'])
    p32 = arrays['C1_V32'] > 0
    c_ = {'V11_max_rel': float(crel.max()), 'V11_zero_bins_agg_max': float(np.max(np.abs(agg[~pos])))
          if (~pos).any() else 0.0,
          'V32_max_rel': float(np.max(np.abs(agg32[p32] - arrays['C1_V32'][p32])
                                      / arrays['C1_V32'][p32])),
          'V32_zero_bins_agg_max': float(np.max(np.abs(agg32[~p32]))), 'tol': TOL['c']}
    c_['pass'] = bool(c_['V11_max_rel'] <= TOL['c'] and c_['V11_zero_bins_agg_max'] == 0.0
                      and c_['V32_max_rel'] <= TOL['c'] and c_['V32_zero_bins_agg_max'] == 0.0)
    checks['c'] = c_
    checks['h1'] = {k: rec['h1'][k] for k in ('max_abs_diff_cm', 'tol_cm', 'pipes_pass', 'pass')}
    np.savez(out / VOLUME_NPZ, **arrays)
    stop_keys = ('a', 'a_prime', 'b_E1', 'b_E2', 'b_E3', 'B', 'h2', 'h3')
    verdicts = {f'{k}_{key}': checks[key][k]['pass'] for key in ('C2', 'C1') for k in stop_keys}
    verdicts['T'] = checks['C2']['T']['pass']
    verdicts['c'] = c_['pass']
    verdicts['h1'] = rec['h1']['pass']
    verdicts['d'] = {key: checks[key]['d']['pass'] for key in ('C2', 'C1')}
    stop = not all(v for k, v in verdicts.items() if k != 'd')
    rec.update({'meshes': {k: dict(mesh_defs()[k], **per_mesh[k]) for k in ('C2', 'C1')},
                'checks': checks, 'verdicts': verdicts,
                'stops': {'orchestrator': stop, 'd_to_owner_with_Q20': not all(
                    verdicts['d'].values())},
                'fueled_bins': {k: checks[k]['F']['fueled_bins'] for k in ('C2', 'C1')},
                'definitions': {'V11': 'material-11 volume per bin, cm^3 (core: method E; heads: '
                                       'H-X)', 'V32': 'material-32 (basket mixture) volume per bin',
                                'V_salt_eq': 'V11 + phi_32 V32, phi_32 = 0.1292957219416082 (Q20: '
                                             'from P6 on)',
                                'fueled_bin': 'V11 > 1e-9 V_bin (def. D2 amended, addendum '
                                              '2026-10-14 section 4)',
                                'flat_index': 'd = ir + nr*iz'},
                'ignored_offsets': {'sphere_56708_y0_cm': csg['surfaces'][56708]['coeffs'][1],
                                    'plane_56706_tilt_sliver_cm3':
                                        pre['P2']['tilt_sliver_bound_cm3']},
                'volumes_npz': {'name': VOLUME_NPZ, 'sha256': P.sha256(out / VOLUME_NPZ),
                                'keys': sorted(arrays)},
                'wall_time_s': time.monotonic() - t_start, 'host_run': 'owl (no tnas)',
                'pass': not stop, 'finished': P.now()})
    _write_json(out / VOLUME_JSON, rec)
    _manifest(out, KIND_VOLUME, [VOLUME_JSON, VOLUME_NPZ],
              {'verdicts': verdicts, 'stops': rec['stops'], 'pass': rec['pass']})
    print(json.dumps({'verdicts': verdicts, 'stops': rec['stops'],
                      'wall_s': rec['wall_time_s']}, indent=1))
    return 0 if rec['pass'] else 1


# ================================================================ P2: the eigenvalue TFM tool
#
# Card TASK-20261012-04 P2: eigen generate | run | export | analyze. The MG campaign tally set
# of tools/tfm_c.py (C = 6) on the cylindrical meshes C2 and C1, the global decay and collision
# nu-fission tallies and the IFP tallies of tools/tfm_b.py; the export (producer D10) on owl;
# the analysis with tools/tfm_b_p3.py's operator and parameters imported unchanged, the P3 gates
# and the gate record msre_gates_v1. Thresholds and readings are the card's (P2 E1-E8, P3 R2-R8).

PHASE_P2 = 'TFM-MSRE P2'
PHASE_GATES = 'TFM-MSRE P3'                     # card def. D10: the gate record's phase
KIND_EIGEN_SPEC = 'msre eigen run spec'
KIND_EIGEN_RUN = 'msre eigen run record'
KIND_EIGEN_EXPORT = 'ce eigenvalue export'      # card def. D10
KIND_GATES = 'msre_gates_v1'                    # card def. D10
EIGEN_SPEC_JSON, EIGEN_RUN_JSON = 'msre_eigen_spec.json', 'msre_eigen_run.json'
EXPORT_NPZ, EXPORT_H5 = 'tfm_msre_matrices.npz', 'tfm_msre_matrices.h5'
GATES_FILES = ('analysis.json', 'analysis.md', 'gates.json')
EIGEN_MESHES = ('C2', 'C1')                     # gate mesh first (card def. D2)
EIGEN_MESH_IDS = {'C2': 1, 'C1': 2}
N_FAMILIES = B.DELAYED_FAMILIES                 # C = 6 (card P2)
GLOBAL_TALLY_IDS = {'ifp': 6, 'ifp_dg': 7, 'decay': C.DECAY_TALLY_ID, 'nu_glob': 10}
TALLY_SETS = ('full', 'ifp', 'baseline')  # ifp: the IFP tallies of tools/tfm_b.py:109-111 only
#                                   (P3 R2 (b)); baseline: IFP and decay only (P11 salt-baseline)
EIGEN_BUDGETS = {   # particles, batches, inactive (card P2 E7, P3 runs and neutrality pair)
    'pilot': {'particles': 100000, 'batches': 30, 'inactive': 10},
    'production': {'particles': 100000, 'batches': 150, 'inactive': 50},
    'neutrality': {'particles': 20000, 'batches': 20, 'inactive': 10},
    'salt-baseline': {'particles': 200000, 'batches': 250, 'inactive': 50}}   # P11a: I5's budget
PILOT_SEEDS, PRODUCTION_SEEDS, NEUTRALITY_SEED = (901, 902), (1, 2, 3, 4, 5), 1
P3_INACTIVE = 50                 # I from P1 I5 (iii), p1-r1 baseline record (verified below)
BUILD_OF_RECORD = {              # fact O1: openmc-p7b/ (tfm-tallies-p7b refs/p7b2/build)
    'executable_sha256': 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912',
    'libopenmc_sha256': '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0',
    'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
VOLUME_DIR = ROOT / '00runs' / 'tfm_msre' / '2026-10-14' / 'p1-r2' / 'volumes'
VOLUME_PINS = {VOLUME_JSON: '42bc9860225fdc93c56be8477726eae4a50dbf58cca7b385d6263f526f1dd1f2',
               VOLUME_NPZ: 'ace9bbc0e3181c3ce532b1b066ce4001d8ec6b366ae1b1c6bab3f908693f27b5'}
BASELINE_RECORD = ROOT / '00runs' / 'tfm_msre' / '2026-10-14' / 'p1-r1' / 'baseline' / BASELINE_JSON
BASELINE_SHA256 = '5b9002c601abc6a60b72380779a73b0c73c796841a850a0ee5d56a3c94a62f3f'
FUELED_TAU = TAU                  # V11 > 1e-9 V_bin (def. D2 amended)
# copies of the strings msrnoise.tfm.readers registers for this producer
CYL_FLAT_INDEX = ('d = ir + nr*(iphi + nphi*iz), 0-based (OpenMC CylindricalMesh bin order, '
                  'r fastest; one azimuthal bin: d = ir + nr*iz)')
EXPORT_ORIENTATION = {
    'prefix': "arrays of mesh M carry the npz key prefix 'M_'",
    'mesh': 'cylindrical (r, phi, z); flat bin index ' + CYL_FLAT_INDEX,
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'delayed_moment': '(moment, dest, born, family 1..6 -> axis 0..5)',
    'matrices': '(dest, born)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'born_type': '0 = prompt-born, 1..6 = born from delayed family i',
    'born_type_arrays': C.ORIENTATION['born_type_arrays'],
    'mesh_vectors': ('(dest,): bin_volume_cm3, salt_volume_cm3 (material 11), fueled_bins '
                     '(1 where salt_volume > 1e-9 bin_volume)'),
    'global_vectors': ('(family,): delayed_nu_fission_global, decay_rate, decay_constant_per_s, '
                       'ifp_beta_num_by_family; scalars: ifp_time_num, ifp_beta_num, ifp_denom, '
                       'nu_fission_global, k_combined'),
    'openmc_flat_layout': ('first filter slowest, e.g. ((t*n + b)*n + d)*6 + f for '
                           '[DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup]'),
}
EXPORT_UNITS = dict(C.UNITS, **{
    'bin_volume_cm3': 'cm^3', 'salt_volume_cm3': 'cm^3',
    'nu_fission_global': 'per source neutron (collision estimator, no filter)'})
EXPORT_IFP = ('tallied: IFP scores of tools/tfm_b.py (ifp: ifp-time-numerator, '
              'ifp-beta-numerator, ifp-denominator; ifp_dg: DelayedGroup x '
              'ifp-beta-numerator), ifp_n_generation 10')
ENERGY_MODE = 'continuous-energy'
GLOBAL_EXPORT = dict(C.GLOBAL_EXPORT, ifp=B._EXPORT_MAP['ifp'], ifp_dg=B._EXPORT_MAP['ifp_dg'],
                     nu_glob=({'nu-fission': 'nu_fission_global'}, (), ()))
IDENTITY_RTOL = 1e-12             # card P2 E3 (a)-(c)
TL_OUTSIDE_RTOL = 1e-12           # card P2 E3 (d): nu_fission_tl dest rows outside the fueled
#                                   bins, max|.| / max|array| (owner 2026-10-15, post-results;
#                                   the original reading was exact 0)
TRACKLENGTH = ('nu_fission_tl',)  # production arrays of the track-length estimator
TALLIED = ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom', 'nu_fission_tl',
           'absorption', 'inverse_velocity', 'bt_nu_fission', 'bt_prompt_nu_fission',
           'bt_delayed_nu_fission', 'bt_absorption_mom')
PRODUCTION = ('nu_fission_mom', 'prompt_nu_fission_mom', 'delayed_nu_fission_mom',
              'nu_fission_tl', 'bt_nu_fission', 'bt_prompt_nu_fission', 'bt_delayed_nu_fission')
# axes of the exported per-mesh tally stems (E3 (b), (d))
STEM_AXES = {'nu_fission_mom': ('m', 'd', 'b'), 'prompt_nu_fission_mom': ('m', 'd', 'b'),
             'delayed_nu_fission_mom': ('m', 'd', 'b', 'f'), 'nu_fission_tl': ('d', 'b'),
             'absorption': ('d', 'b'), 'inverse_velocity': ('d',),
             'bt_nu_fission': ('t', 'd', 'b'), 'bt_prompt_nu_fission': ('t', 'd', 'b'),
             'bt_delayed_nu_fission': ('t', 'd', 'b', 'f'),
             'bt_absorption_mom': ('t', 'm', 'd', 'b')}
E7_T3_LIMIT_S = 10 * 3600.0       # card P2 E7: T3 <= 10 h proceeds
E8_RSS_LIMIT = 8e9                # card P2 E8
P2_CAP_S = 1.5 * 3600.0           # card P2: tnas above 1.5 h is a stop
R_Z_MAX = 2.0                     # card P3 R3, R4
R4_REFINEMENT_MAX = 0.01          # card P3 R4
R2_RTOL = 1e-12                   # card P3 R2
R6_SD_FACTOR, R6_FLOOR = 3.0, 3e-4   # card P3 R6
# card addendum 2026-10-18, P3a (PA1-PA7): two named builds, two sites
DEFAULT_BUILD = 'p7b2'
NAMED_BUILDS = {DEFAULT_BUILD: BUILD_OF_RECORD,                 # fact O1 (P0-P2)
                C.NECLUSTER_BUILD_NAME: C.NECLUSTER_BUILD}      # fact Z1 (from P3 on)
OF_RECORD_BUILD = {'pilot': DEFAULT_BUILD,                      # P2's records
                   'production': C.NECLUSTER_BUILD_NAME,        # owner, 2026-10-18
                   'neutrality': C.NECLUSTER_BUILD_NAME}
SITES = ('tnas', 'necluster')
CLUSTER_PREFLIGHT = {'load_max': 32.0, 'poll_s': 15, 'wait_s': 300,
                     'cpu_model': 'AMD EPYC 7543P 32-Core Processor'}   # PA4; the E1 model
CLUSTER_PREFLIGHT_RULE = (
    "1-minute load <= 32.0, no process whose name contains 'openmc', CPU model 'AMD EPYC 7543P "
    "32-Core Processor' (the E1 model): the owner's rule of 2026-10-18 for gateway runs (each "
    'worker only when its env probe matches E1 and its load is <= 32; card addendum 2026-10-18 '
    'PA4, SH1)')
# TASK-20261124-01 P1 (owner 2026-11-24, "Pack 2 runs per worker"; opt-in --packed): a run in one of the
# two slot leases of a c01 worker shares it with at most one other OpenMC run of 12 threads.
CLUSTER_PREFLIGHT_PACKED = dict(CLUSTER_PREFLIGHT, load_max=44.0, openmc_max=1)
CLUSTER_PREFLIGHT_PACKED_RULE = (
    "1-minute load <= 44.0 (32 plus one co-tenant OpenMC run of 12 threads), at most 1 process whose name "
    "contains 'openmc' (meant as the co-tenant's; every user's processes are counted), CPU model 'AMD EPYC 7543P 32-Core Processor' (the E1 model): the "
    "owner's ruling of 2026-11-24, 'Pack 2 runs per worker' (TASK-20261124-01 P1; at most two of our runs per "
    "c01 worker, each in its own slot lease, each at 12 threads), replacing for a --packed run the rule of "
    '2026-10-18 (load <= 32.0, no openmc process)')
PACK_PROJECTION_FACTOR = 1.25     # TASK-20261124-01 P1, OQ-6: a --packed run's cap-gate projection factor
PACK_SLOT_ENV = 'NOISEDT_GW_SLOT'
XB1_Z_CONSISTENT, XB1_Z_STOP = 2.0, 3.0      # card addendum 2026-10-18, 4.3 XB1 (Q25: gated)
X6_SOURCE = 'P0 DT2 on deck c2 (card addendum 2026-10-13, X6; p0-r2 dt_record-r2)'
P2_PILOT_K = {   # XB2: the P2 pilot replicas (tnas, P7b2 build), statepoint k_combined (mean, sd)
    901: {'k_combined': (0.9911181457947581, 0.0008117434119322022),
          'manifest_sha256': '062a0b616db72103294561f5a62f3ed0a6370a5bf0b2f4f8c6c1a60cff33b185'},
    902: {'k_combined': (0.9915533118340613, 0.0006423650122906328),
          'manifest_sha256': 'c52682fecbd9ba71bf480841724069b2e577e61da9428dc189bc8b2728c6195b'}}
P2_PILOT_SOURCE = '00runs/tfm_msre/2026-10-15/p2-r1/exports/seed90{1,2}/manifest.json'
# card TASK-20261121-03 P1b (paper H's limits 2 and 4), opt-in only: the budget production-h
# (= production, seeds of record 1..20, the necluster build and site only) and the tally set
# full-bt (= full plus the born-type-resolved production moments on C2 and C1). Every default
# path (the budgets and tally sets above) is unchanged; these live in their own tables so a
# later build or site (e.g. TACC) is one more entry in H_BUILDS / H_SITES.
H_TASK, H_PHASE = 'TASK-20261121-03', 'P1b'
H_BUDGET, H_TALLY_SET = 'production-h', 'full-bt'
# card TASK-20261127-01 P4 (owner 2026-11-27, item 7), opt-in: production-h-60 = production-h
# with the seeds of record 21..60, deck c3 only; seeds 1..20 stay under production-h
H60_TASK, H60_PHASE = 'TASK-20261127-01', 'P4'
H60_BUDGET = 'production-h-60'
EIGEN_BUDGETS_H = {H_BUDGET: dict(EIGEN_BUDGETS['production']),     # 1e5 x 150, 50 inactive
                   H60_BUDGET: dict(EIGEN_BUDGETS['production'])}
H_SEEDS = tuple(range(1, 21))
H60_SEEDS = tuple(range(21, 61))
H_RULE_BUDGETS = (H_BUDGET, H60_BUDGET)        # the budgets under production-h's rules
H_BUILDS = (C.NECLUSTER_BUILD_NAME,)
H_SITES = ('necluster',)
ALL_EIGEN_BUDGETS = {**EIGEN_BUDGETS, **EIGEN_BUDGETS_H}
ALL_TALLY_SETS = (*TALLY_SETS, H_TALLY_SET)
MESH_TALLY_SETS = ('full', H_TALLY_SET)        # the tally sets with mesh tallies (exported)
OF_RECORD_BUILD_ALL = {**OF_RECORD_BUILD, H_BUDGET: C.NECLUSTER_BUILD_NAME,
                       H60_BUDGET: C.NECLUSTER_BUILD_NAME}
# per mesh: suffix -> (tally id offset from the mesh's tally_id_base, filters, scores,
# estimator); offsets 1-8 are tools/tfm_c.py EIGEN_MESH_TALLIES', so ids 109, 110, 209, 210
BT_MOM_TALLIES = {
    'bt_mom': (9, ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'),
               ('nu-fission', 'prompt-nu-fission'), 'collision'),
    'bt_del_mom': (10, ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                   ('delayed-nu-fission',), 'collision')}
# exported stem per score, OpenMC filter axes -> exported axes (born type first, then moment,
# then (dest, born), family last; the TASK-20261121-03 P1a names with the mesh prefix)
BT_MOM_EXPORT = {
    'bt_mom': ({'nu-fission': 'bt_nu_fission_mom',
                'prompt-nu-fission': 'bt_prompt_nu_fission_mom'},
               ('t', 'b', 'd', 'm'), ('t', 'm', 'd', 'b')),
    'bt_del_mom': ({'delayed-nu-fission': 'bt_delayed_nu_fission_mom'},
                   ('t', 'b', 'd', 'f', 'm'), ('t', 'm', 'd', 'b', 'f'))}
EIGEN_EXPORT_H = dict(C.EIGEN_EXPORT, **BT_MOM_EXPORT)
BT_MOM_STEM_AXES = {'bt_nu_fission_mom': ('t', 'm', 'd', 'b'),
                    'bt_prompt_nu_fission_mom': ('t', 'm', 'd', 'b'),
                    'bt_delayed_nu_fission_mom': ('t', 'm', 'd', 'b', 'f')}
BT_MOM_TOTAL = {'bt_nu_fission_mom': 'nu_fission_mom',            # identity (e): sum over t
                'bt_prompt_nu_fission_mom': 'prompt_nu_fission_mom',
                'bt_delayed_nu_fission_mom': 'delayed_nu_fission_mom'}
BT_SUM_RTOL = 1e-12               # P1b M-3 (P1a T-3): per moment order, abs-max denominator
BT_MOM_LAYOUT = {
    'card': f'{H_TASK} {H_PHASE} (tally set {H_TALLY_SET})',
    'arrays': {'bt_nu_fission_mom': ['born_type', 'moment', 'dest', 'born'],
               'bt_prompt_nu_fission_mom': ['born_type', 'moment', 'dest', 'born'],
               'bt_delayed_nu_fission_mom': ['born_type', 'moment', 'dest', 'born', 'family']},
    'prefix': "arrays of mesh M carry the npz key prefix 'M_' (mean '_mean', std '_std')",
    'born_type': '0 = prompt-born, 1..6 = born from delayed family i (DelayedGroupBorn bins 0..6)',
    'moment': 'LifetimeMoment bin n = 0..2 (tau^n)',
    'family': 'DelayedGroup 1..6 -> axis 0..5',
    'openmc_flat_layout': ('first filter slowest: ((t*n + b)*n + d)*3 + m for [DelayedGroupBorn, '
                           'MeshBorn, Mesh, LifetimeMoment]; (((t*n + b)*n + d)*6 + f)*3 + m '
                           'with DelayedGroup'),
    'estimator': 'collision (as the M_nu_mom, M_del_mom moments they resolve)',
    'identity': ('sum over born_type of M_bt_X_mom equals M_X_mom (X = nu_fission, '
                 'prompt_nu_fission, delayed_nu_fission) per moment order, identities (e)')}
BANK_CHECK_JSON = 'bank_check.json'
KIND_BANK_CHECK = 'msre eigen bank check'
STD_DERIVED = ('bt_column_rel_error',)    # bank-check: arrays computed from std (reported)


def _tool_record_p2() -> dict:
    rec = _tool_record()
    p = _TOOLS / 'tfm_b_p3.py'
    rec['tools_sha256']['tfm_b_p3.py'] = P.sha256(p) if p.is_file() else None
    return rec


def eigen_mesh_specs() -> dict:
    """C2 and C1 as run/export descriptors (card def. D2; mesh_defs' doubles)."""
    defs = mesh_defs()
    out = {}
    for i, key in enumerate(EIGEN_MESHES):
        d = defs[key]
        mid = EIGEN_MESH_IDS[key]
        out[key] = {'key': key, 'id': mid, 'type': 'cylindrical', 'role': d['role'],
                    'origin': [float(x) for x in d['origin']],
                    'r_edges': [float(x) for x in d['r_edges']],
                    'phi_edges': [float(x) for x in d['phi_edges']],
                    'z_edges': [float(x) for x in d['z_edges']],
                    'nr': d['nr'], 'nphi': d['nphi'], 'nz': d['nz'], 'n_bins': d['n_bins'],
                    'flat_index': CYL_FLAT_INDEX, 'prefix': f'{key}_',
                    'filter_ids': {'MeshBorn': 10 * mid + 1, 'Mesh': 10 * mid + 2},
                    'tally_id_base': 100 * mid}
    return out


def _ifp_tally(name: str) -> dict:
    tid, mkey, kinds, scores, est, est_sp = B.EIGEN_TALLIES[name]
    _require(mkey is None and all(k == 'DelayedGroup' for k in kinds), f'{name}: not global')
    return {'id': GLOBAL_TALLY_IDS[name], 'mesh': None, 'suffix': name,
            'filters': [C._filter_spec('DelayedGroup', None, N_FAMILIES) for _ in kinds],
            'scores': list(scores), 'estimator_xml': est, 'estimator_expected': est_sp}


def eigen_tallies(meshes: dict, tally_set: str) -> dict:
    """The P2 tally set ('full') or the neutrality reference ('ifp': the IFP tallies only);
    'full-bt' (TASK-20261121-03 P1b) = 'full' plus BT_MOM_TALLIES on every mesh."""
    _require(tally_set in ALL_TALLY_SETS, f'tally set {tally_set!r}: choose {ALL_TALLY_SETS}')
    if tally_set == H_TALLY_SET:
        out = eigen_tallies(meshes, 'full')
        for key, mesh in meshes.items():
            for suffix, (off, kinds, scores, est) in BT_MOM_TALLIES.items():
                out[f'{key}_{suffix}'] = {
                    'id': mesh['tally_id_base'] + off, 'mesh': key, 'suffix': suffix,
                    'filters': [C._filter_spec(k, mesh, N_FAMILIES) for k in kinds],
                    'scores': list(scores), 'estimator_xml': est, 'estimator_expected': est}
        ids = [t['id'] for t in out.values()]
        _require(len(set(ids)) == len(ids), f'tally ids of {H_TALLY_SET} not unique: {ids}')
        return out
    if tally_set == 'ifp':
        return {n: _ifp_tally(n) for n in ('ifp', 'ifp_dg')}
    if tally_set == 'baseline':         # P11a salt-baseline: I5's tallies (IFP and decay)
        return {n: _ifp_tally(n) for n in BASELINE_TALLIES}
    out = C.eigen_tallies(meshes, N_FAMILIES)          # M_* mesh tallies + decay (id 9)
    out['ifp'] = _ifp_tally('ifp')
    out['ifp_dg'] = _ifp_tally('ifp_dg')
    out['nu_glob'] = {'id': GLOBAL_TALLY_IDS['nu_glob'], 'mesh': None, 'suffix': 'nu_glob',
                      'filters': [], 'scores': ['nu-fission'], 'estimator_xml': 'collision',
                      'estimator_expected': 'collision'}
    return out


def build_eigen_tallies(spec: dict):
    """openmc CylindricalMesh objects, filters (memoized by id) and tallies of a spec."""
    import openmc
    openmc.reset_auto_ids()
    meshes = {}
    for key, m in spec['meshes'].items():
        meshes[key] = openmc.CylindricalMesh(r_grid=m['r_edges'], z_grid=m['z_edges'],
                                             phi_grid=m['phi_edges'], origin=m['origin'],
                                             mesh_id=m['id'], name=f'tfm_msre_{key}')
    made = {}

    def flt(f):
        if f['id'] in made:
            return made[f['id']]
        t = f['type']
        if t == 'MeshBorn':
            obj = openmc.MeshBornFilter(meshes[f['mesh']], filter_id=f['id'])
        elif t == 'Mesh':
            obj = openmc.MeshFilter(meshes[f['mesh']], filter_id=f['id'])
        elif t == 'DelayedGroup':
            obj = openmc.DelayedGroupFilter(list(f['bins']), filter_id=f['id'])
        elif t == 'DelayedGroupBorn':
            obj = openmc.DelayedGroupBornFilter(list(f['bins']), filter_id=f['id'])
        elif t == 'LifetimeMoment':
            obj = openmc.LifetimeMomentFilter(int(f['order']), filter_id=f['id'])
        elif t == 'Time':
            obj = openmc.TimeFilter([float(x) for x in f['edges']], filter_id=f['id'])
        else:
            raise ValueError(f'unknown filter type {t}')
        made[f['id']] = obj
        return obj
    tallies = openmc.Tallies()
    for name, t in spec['tallies'].items():
        tally = openmc.Tally(tally_id=t['id'], name=name)
        tally.filters = [flt(f) for f in t['filters']]
        tally.scores = list(t['scores'])
        if t['estimator_xml'] is not None:
            tally.estimator = t['estimator_xml']
        tallies.append(tally)
    return meshes, tallies


def load_volume_record(vol_dir=VOLUME_DIR, meshes=None) -> dict:
    """The P1 volume record of record (sha256 pinned): per mesh the bin
    volumes, V11 and the fueled mask, checked against the meshes' edges and
    the threshold V11 > 1e-9 V_bin."""
    vol_dir = Path(vol_dir)
    shas = {n: P.sha256(vol_dir / n) for n in VOLUME_PINS}
    _require(shas == VOLUME_PINS, f'{vol_dir} is not the volume record of record: {shas}')
    rec = json.loads((vol_dir / VOLUME_JSON).read_text())
    _require(rec.get('kind') == KIND_VOLUME and rec.get('phase') == PHASE and rec.get('pass'),
             f'{vol_dir}: kind {rec.get("kind")!r}, phase {rec.get("phase")!r}, pass '
             f'{rec.get("pass")!r}')
    out = {'path': _rel(vol_dir / VOLUME_JSON), 'sha256': shas[VOLUME_JSON],
           'npz': {'path': _rel(vol_dir / VOLUME_NPZ), 'sha256': shas[VOLUME_NPZ]},
           'fueled_tau': FUELED_TAU, 'meshes': {}}
    with np.load(vol_dir / VOLUME_NPZ) as z:
        for key, m in (meshes or eigen_mesh_specs()).items():
            for e in ('r_edges', 'phi_edges', 'z_edges'):
                _require(np.array_equal(z[f'{key}_{e}'], np.asarray(m[e], dtype=float)),
                         f'volume record {key}_{e} differs from the mesh')
            vb = np.asarray(z[f'{key}_bin_volume'], dtype=float)
            v11 = np.asarray(z[f'{key}_V11'], dtype=float)
            fu = np.asarray(z[f'{key}_fueled'], dtype=bool)
            _require(np.array_equal(fu, v11 > FUELED_TAU * vb),
                     f'volume record {key}: fueled differs from V11 > {FUELED_TAU:g} V_bin')
            out['meshes'][key] = {'bin_volume_cm3': vb, 'salt_volume_cm3': v11,
                                  'fueled_bins': fu.astype(np.int8),
                                  'n_fueled': int(fu.sum())}
    return out


def _check_baseline_inactive(path=BASELINE_RECORD) -> dict:
    p = Path(path)
    _require(p.is_file() and P.sha256(p) == BASELINE_SHA256,
             f'{p} is not the P1 baseline record of record ({BASELINE_SHA256})')
    rec = json.loads(p.read_text())
    got = rec['verdicts']['I5_iii_P3_inactive']
    _require(got == P3_INACTIVE, f'P1 I5 (iii) gives {got} inactive batches, the tool {P3_INACTIVE}')
    return {'path': _rel(p), 'sha256': BASELINE_SHA256, 'I5_iii_P3_inactive': got}


def eigen_spec(budget: dict, seed: int, tally_set: str, deck_dir: Path, pins: dict,
               volume: dict | None, build_name: str = DEFAULT_BUILD) -> dict:
    meshes = eigen_mesh_specs() if tally_set in MESH_TALLY_SETS else {}
    tallies = eigen_tallies(eigen_mesh_specs(), tally_set)
    spec = {'kind': KIND_EIGEN_SPEC, 'task': TASK, 'phase': PHASE_P2,
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'tally_set': tally_set,
            'delayed_families': N_FAMILIES, 'meshes': meshes, 'tallies': tallies,
            'mesh_bin_order': CYL_FLAT_INDEX,
            'filter_order': ('OpenMC flat filter bins, first filter slowest; DelayedGroupBorn '
                             'first, LifetimeMoment last where present'),
            'score_semantics': C.SCORE_SEMANTICS, 'units': EXPORT_UNITS,
            'normalization_basis': B.NORMALIZATION, 'orientation': EXPORT_ORIENTATION,
            'ifp': EXPORT_IFP,
            'settings': {'run_mode': 'eigenvalue', 'energy_mode': ENERGY_MODE,
                         'particles': budget['particles'], 'batches': budget['batches'],
                         'inactive': budget['inactive'], 'seed': int(seed),
                         'ifp_n_generation': B.IFP_N_GENERATION,
                         'source': "the deck's (settings.xml of deck c2)"},
            'deck_dir': str(Path(deck_dir).resolve()), 'deck_sha256': P.deck_sha256(deck_dir),
            'deck_sha256_definition': B.DECK_SHA_DEFINITION,
            'build_name': build_name,
            'expected_build': {k: pins[k] for k in C.BUILD_KEYS},
            'build_record': pins['build_record'], 'build_source': pins.get('source'),
            'cross_sections_expected_sha256': C.XS_SHA256, 'threads_expected': RUN_THREADS,
            'volume_record': None if volume is None else
            {k: volume[k] for k in ('path', 'sha256', 'npz', 'fueled_tau')}}
    lay = {'meshes': eigen_mesh_specs(), 'tallies': tallies}
    spec['tally_memory'] = C.tally_layout(lay)
    if tally_set == H_TALLY_SET:          # TASK-20261121-03 P1b: recorded only on the opt-in
        names = [n for n, t in tallies.items() if t['suffix'] in BT_MOM_TALLIES]
        spec['bt_moment_tallies'] = {
            'card': f'{H_TASK} {H_PHASE}', 'tally_set': H_TALLY_SET,
            'tallies': {n: {'id': tallies[n]['id'], 'mesh': tallies[n]['mesh'],
                            'filters': [f['type'] for f in tallies[n]['filters']],
                            'scores': tallies[n]['scores'],
                            'estimator': tallies[n]['estimator_xml']} for n in names},
            'ids_rule': 'mesh tally_id_base + 9 (bt_mom), + 10 (bt_del_mom); offsets 1-8 are '
                        "tools/tfm_c.py EIGEN_MESH_TALLIES'",
            'tally_memory_bytes': {n: spec['tally_memory']['per_tally'][n]['bytes']
                                   for n in names},
            'tally_memory_bytes_added': sum(spec['tally_memory']['per_tally'][n]['bytes']
                                            for n in names),
            'tally_memory_bytes_total': spec['tally_memory']['bytes'],
            'memory_rule': 'tools/tfm_b.py BYTES_PER_RESULT (3 doubles per filter bin and score) '
                           'x filter bins x scores (card F3)',
            'export_layout': BT_MOM_LAYOUT}
    return spec


def _h_rule_tag(budget) -> str:
    """The card tag of a paper-H refusal (the extended budget is TASK-20261127-01 P4)."""
    return f'{H60_TASK} {H60_PHASE}' if budget == H60_BUDGET else f'{H_TASK} {H_PHASE}'


def cmd_eigen_generate(args) -> int:
    """eigen generate; TASK-20261207-02 E4a opt-ins (--inject-tallies i3; --wd-deck-record,
    the derivative set wd on a derived deck) go through e4_eigen_generate, the base path
    otherwise runs unchanged (the --tallies choices are unchanged)."""
    if (getattr(args, 'inject_tallies', None) is None
            and getattr(args, 'wd_deck_record', None) is None):
        return _cmd_eigen_generate_base(args)
    return e4_eigen_generate(args)


# TASK-20261207-02 E4a (opt-in; card E4 items 2, R-1, R-2, R-9): thin wrapper on the base path
E4_WD_TALLY_SET = 'wd'
E4_ABSORBER_T_K = 922.039             # card F35: salt 11 and baskets 32
E4_MSRE_ABSORBERS = (11, 32)


def e4_eigen_generate(args) -> int:
    """The base run directory (the unchanged base path, deck c3, full-bt) in a scratch dir; the
    injection tallies on C2 (rate and spectrum over salt 11 and baskets 32 at PHI_32; the
    closure-B moments are already C2_bt_absorption_mom) and, with --wd-deck-record, the derivative
    tallies, appended to its tallies; E4-A2 additivity; then the run directory (for wd with the
    derived deck's materials.xml), the spec with the block inject_tallies (never of record for
    wd or a budget override)."""
    import copy
    import tempfile
    import tfm_b_p3 as B3
    inj = getattr(args, 'inject_tallies', None)
    wrec_arg = getattr(args, 'wd_deck_record', None)
    wd = wrec_arg is not None
    _require(inj in (None, *B3.INJECT_SETS), f'--inject-tallies {inj!r}: choose {B3.INJECT_SETS}')
    _require(not wd or inj is not None, '--wd-deck-record (the derivative set wd) needs '
             '--inject-tallies i3 (V-R reads the R-1 rate tally)')
    _require(args.tallies == H_TALLY_SET, f'--inject-tallies and --wd-deck-record take the '
             f'records\' tally set {H_TALLY_SET}, not {args.tallies!r} (card E4-A8)')
    _require(args.budget == H_BUDGET, f'--inject-tallies and --wd-deck-record take the records\' '
             f'budget {H_BUDGET} (overrides for a smoke), not {args.budget!r} (card E4-A8)')
    _require(getattr(args, 'deck_record', None) is None, '--deck-record (a salt variant) is not '
             'an injection deck')
    xs = C.e4_xs_library(getattr(args, 'cross_sections', None))
    wrec, base_deck = None, Path(args.deck)
    if wd:
        wrec = C.load_wd_deck_record(wrec_arg, args.deck, 'MSRE')
        base_deck = Path(wrec['base_deck_here'])
    _require(deck_of_record(base_deck)[0] == 'c3', f'{base_deck}: the injection tallies are for '
             'deck c3 (card E4)')
    temps = B3.material_temperatures(base_deck / 'materials.xml', set(E4_MSRE_ABSORBERS))
    _require(temps == {m: E4_ABSORBER_T_K for m in E4_MSRE_ABSORBERS},
             f'absorber materials at {temps}, not {E4_ABSORBER_T_K} K (card F35)')
    out = _fresh_dir(args.out_dir, create=False)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        bdir, idir = Path(tmp) / 'base', Path(tmp) / 'inj'
        bargs = copy.copy(args)
        bargs.tallies, bargs.deck, bargs.out_dir = H_TALLY_SET, str(base_deck), str(bdir)
        bargs.inject_tallies = bargs.wd_deck_record = None
        _require(_cmd_eigen_generate_base(bargs) == 0, 'the base generate failed')
        bspec = _load_eigen_spec(bdir)
        c2 = {f['type']: f['id'] for n, t in bspec['tallies'].items()
              if t.get('mesh') == 'C2' for f in t['filters']}
        ids = {k: c2[k] for k in ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment')}
        wd_info = None
        if wd:
            wd_info = {'deck_record': {'path': wrec['record_path'],
                                       'sha256': wrec['record_sha256']},
                       'absorber_density': wrec['absorber_density_atoms_per_barn_cm'],
                       'derived_deck_dir': str(Path(args.deck).resolve()),
                       'derived_files_sha256': wrec['files_sha256']}
        block = B3.inject_block(reactor='MSRE', mesh_key='C2', base_filter_ids=ids,
                                n_bins=bspec['meshes']['C2']['n_bins'],
                                absorbers={11: 1.0, 32: float(PHI_32)},
                                temperature_k=E4_ABSORBER_T_K, xs_xml=xs, bt_abs=False,
                                wd=wd_info, inject_set=inj or 'i3')
        _, tobj = build_eigen_tallies({'meshes': eigen_mesh_specs(), 'tallies': bspec['tallies']})
        for t in B3.build_inject_tallies(block, B3.inject_made_filters(tobj)):
            tobj.append(t)
        idir.mkdir()
        tobj.export_to_xml(str(idir / 'tallies.xml'))
        chk = C.inject_additivity_check((bdir / 'tallies.xml').read_bytes(),
                                        (idir / 'tallies.xml').read_bytes(), block)
        _require(chk['pass'], f'the injection tallies are not the base plus the new tallies (card '
                 f'E4-A2): {json.dumps(chk)[:800]}: stop for the owner')
        out.mkdir(parents=True, exist_ok=True)
        for n in ('geometry.xml', 'materials.xml', 'settings.xml'):
            shutil.copyfile(bdir / n, out / n)
        if wd:
            shutil.copyfile(Path(args.deck) / 'materials.xml', out / 'materials.xml')
            _require(P.sha256(out / 'materials.xml') == wrec['files_sha256']['materials.xml'],
                     'the derived materials.xml copy differs from the deck record')
        shutil.copyfile(idir / 'tallies.xml', out / 'tallies.xml')
    spec = dict(bspec)
    spec['inject_tallies'] = block
    spec['inputs_sha256'] = {n: P.sha256(out / n) for n in P.RUN_INPUTS}
    spec['e4'] = {'card': f'{C.E4_TASK} {C.E4_PHASE}', 'inject_set': block['set'],
                  'tallies': E4_WD_TALLY_SET if wd else args.tallies,
                  'base_tally_set': H_TALLY_SET,
                  'base_inputs_sha256': bspec['inputs_sha256'], 'additivity_check': chk,
                  'cross_sections': {'path': xs, 'sha256': C.XS_SHA256},
                  'rule': 'base run directory by the unchanged path; tallies.xml = its elements '
                          'unchanged plus the block\'s' + ('; materials.xml of the derived deck '
                                                          '(--wd-deck-record)' if wd else '')}
    if wd:
        spec['deck_dir'] = str(Path(args.deck).resolve())
        spec['deck_sha256'] = P.deck_sha256(Path(args.deck))
        spec['wd_deck'] = {'record': wd_info['deck_record'], 'base_deck': wrec['base_deck'],
                           'absorber_density': wd_info['absorber_density']}
        spec['of_record'] = False
    spec['generated'] = P.now()
    _write_json(out / EIGEN_SPEC_JSON, spec)
    print(f'eigen run directory {out} (E4a: inject {block["set"]}, tallies {args.tallies}, seed '
          f'{args.seed}, of record: {spec["of_record"]})')
    return 0


def _cmd_eigen_generate_base(args) -> int:
    deck = Path(args.deck)
    vrec = None
    label = 'c2'
    if getattr(args, 'deck_record', None) is None:
        label, dr = deck_of_record(deck)        # c2 (unchanged) or c3 (P12a), by sha256
        deck_pins = DECK_PINS[label]
    else:                                 # P11a: a salt variant, only through its record
        vrec = load_deck_record(args.deck_record, deck)
        dr, deck_pins = vrec['deck'], vrec['deck_sha256']
    if label == 'c3':                     # P12a: the budgets of P12b and paper H's MSRE half
        _require(args.budget in C3_EIGEN_BUDGETS, f'deck c3 takes the budgets '
                 f'{list(C3_EIGEN_BUDGETS)}, not {args.budget!r} (its I5 is the salt-baseline of '
                 'c2-sa, Q66; the pilot is P2\'s on c2)')
        _require(args.build == C.NECLUSTER_BUILD_NAME, f'deck c3 runs on the build '
                 f'{C.NECLUSTER_BUILD_NAME!r} only, not {args.build!r} (card addendum 2026-11-22, '
                 'Q68)')
    else:
        _require(args.budget != H60_BUDGET, f'the {H60_BUDGET} budget is for deck c3 only, not '
                 f'deck c2 or a salt variant ({H60_TASK} {H60_PHASE})')
        _require(getattr(args, 'i5_readings', None) is None, '--i5-readings is the I5 of deck c3')
    if args.budget == SALT_BASELINE_BUDGET:
        _require(vrec is not None, f'the {SALT_BASELINE_BUDGET} budget is for salt-variant decks '
                 "(--deck-record); c2's baseline is P1's I5")
        _require(args.tallies == 'baseline', f'the {SALT_BASELINE_BUDGET} budget takes --tallies '
                 'baseline (IFP and decay only)')
    else:
        _require(args.tallies != 'baseline', f'--tallies baseline belongs to the '
                 f'{SALT_BASELINE_BUDGET} budget')
    budget = dict(ALL_EIGEN_BUDGETS[args.budget])
    for k in ('particles', 'batches', 'inactive'):
        v = getattr(args, k)
        if v is not None:
            budget[k] = int(v)
    seed = int(args.seed)
    seeds_of_record = {'pilot': PILOT_SEEDS, 'production': PRODUCTION_SEEDS,
                       'neutrality': (NEUTRALITY_SEED,),
                       SALT_BASELINE_BUDGET: (SALT_BASELINE_SEED,),
                       H_BUDGET: H_SEEDS, H60_BUDGET: H60_SEEDS}[args.budget]
    if args.budget in H_RULE_BUDGETS:     # TASK-20261121-03 P1b: of record with full-bt only
        tally_ok = args.tallies == H_TALLY_SET
    else:
        tally_ok = args.tallies == 'full' or args.budget == 'neutrality'
    build = args.build
    _require(build in NAMED_BUILDS, f'--build {build!r}: choose {sorted(NAMED_BUILDS)}')
    _require(args.budget not in H_RULE_BUDGETS or build in H_BUILDS,
             f'the {args.budget} budget is for the build(s) {list(H_BUILDS)} only, not {build!r} '
             f'({_h_rule_tag(args.budget)})')
    # PA1: the production and neutrality budgets are of record only on the
    # necluster build (owner, 2026-10-18), the pilot only on p7b2 (P2's records)
    of_record = (budget == ALL_EIGEN_BUDGETS[args.budget] and seed in seeds_of_record and tally_ok
                 and build == OF_RECORD_BUILD_ALL.get(args.budget))
    _require(budget['inactive'] >= B.IFP_N_GENERATION, f'inactive {budget["inactive"]} < '
             f'ifp_n_generation {B.IFP_N_GENERATION} (OpenMC refuses it)')
    _require(budget['batches'] > budget['inactive'], 'batches must exceed inactive')
    # tools/tfm_c.resolve_build_pins: necluster = NECLUSTER_BUILD, and a
    # --build-record beside it is refused; p7b2 = the P7b2 build record
    pins = C.resolve_build_pins(build, args.build_record if build == C.NECLUSTER_BUILD_NAME
                                else (args.build_record or str(BUILD_RECORD)))
    got = {k: pins[k] for k in C.BUILD_KEYS}
    _require(got == NAMED_BUILDS[build], f'the build {build!r} pins {got}: not the build of record '
             f'{build!r} {NAMED_BUILDS[build]}')
    _require((pins['build_record'] is None) == (build == C.NECLUSTER_BUILD_NAME),
             f'build {build!r} with build record {pins["build_record"]!r}')
    base = None
    if args.budget in ('production', *H_RULE_BUDGETS):
        base = (_check_baseline_inactive(args.baseline_record) if label == 'c2'
                else c3_i5_inactive(args))
    volume = load_volume_record(args.volumes) if args.tallies in MESH_TALLY_SETS else None
    out = _fresh_dir(args.out_dir)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out / n)
        _require(P.sha256(out / n) == deck_pins[n], f'copy of {n} differs from the deck')
    st = baseline_settings(deck / 'settings.xml', out / 'settings.xml', 'eigen',
                           dict(budget, seed=seed))
    spec = eigen_spec(budget, seed, args.tallies, deck, pins, volume, build)
    if label == 'c3':
        spec['settings']['source'] = "the deck's (settings.xml of deck c3)"
    _, tobj = build_eigen_tallies({'meshes': eigen_mesh_specs(), 'tallies': spec['tallies']})
    tobj.export_to_xml(str(out / 'tallies.xml'))
    spec.update({'budget_name': args.budget, 'budget': budget, 'of_record': of_record,
                 'seeds_of_record': list(seeds_of_record),
                 'budget_of_record': ALL_EIGEN_BUDGETS[args.budget], 'label': args.label,
                 'baseline_record': base,
                 'deck': {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins')},
                 'settings_record': st,
                 'inputs_sha256': {n: P.sha256(out / n) for n in P.RUN_INPUTS},
                 'generated': P.now(), 'host': platform.node(), 'tool': _tool_record_p2()})
    if args.budget in H_RULE_BUDGETS:     # TASK-20261121-03 P1b: recorded only on the opt-in
        h60 = args.budget == H60_BUDGET
        spec['h_budget'] = {'card': f'{H60_TASK} {H60_PHASE}' if h60 else f'{H_TASK} {H_PHASE}',
                            'budget': args.budget,
                            'equals_budget': 'production', 'seeds_of_record': list(seeds_of_record),
                            'tally_set_of_record': H_TALLY_SET, 'builds': list(H_BUILDS),
                            'sites': list(H_SITES)}
        if h60:                           # TASK-20261127-01 P4: the 40 extend production-h's 20
            spec['h_budget']['extended_set'] = {'task': H60_TASK, 'extends': H_BUDGET,
                                                'seeds': [H60_SEEDS[0], H60_SEEDS[-1]]}
    if vrec is not None:                  # P11a: never of record; the budget's conformance kept
        spec['of_record'] = of_record = False
        spec['deck_variant'] = _variant_entry(vrec, conforms=bool(
            budget == ALL_EIGEN_BUDGETS[args.budget] and seed in seeds_of_record
            and (tally_ok or args.tallies == 'baseline')
            and build == (SALT_BASELINE_BUILD if args.budget == SALT_BASELINE_BUDGET
                          else OF_RECORD_BUILD_ALL[args.budget])))
    if label == 'c3':                     # P12a: c2's rule per budget, deck c3
        spec.update(c3_spec_entry())
    _write_json(out / EIGEN_SPEC_JSON, spec)
    print(f'eigen run directory {out} (budget {args.budget}, tallies {args.tallies}, seed {seed}, '
          f'build {build}, of record: {of_record})')
    return 0


def _load_eigen_spec(run_dir: Path) -> dict:
    p = run_dir / EIGEN_SPEC_JSON
    _require(p.is_file(), f'{run_dir} is not an eigen run directory (no {EIGEN_SPEC_JSON})')
    spec = json.loads(p.read_text())
    _require(spec.get('kind') == KIND_EIGEN_SPEC and spec.get('phase') == PHASE_P2,
             f'{p}: kind {spec.get("kind")!r}, phase {spec.get("phase")!r}')
    return spec


def _rates_from_log(run_dir: Path) -> dict:
    return _scan_log(run_dir / B.RUN_LOG)['rates_particles_per_s']


# ------------------------------------------------- P3a: sites (PA2-PA4)

_LDD_ARROW = re.compile(r'^(\S+)\s+=>\s+(.+?)(?:\s+\(0x[0-9a-fA-F]+\))?$')
_LDD_PLAIN = re.compile(r'^(\S+)(?:\s+\(0x[0-9a-fA-F]+\))?$')


def runtime_libraries(executable) -> dict:
    """PA3: every shared library `ldd` resolves for the executable, by path
    and sha256 (in ldd's order): 'name => path (0x..)' and '/abs/path (0x..)'
    lines (the dynamic loader) are libraries, hashed at their resolved path;
    lines without a path (linux-vdso) are listed in without_path; 'not
    found' entries in not_found. ok is False on an ldd failure, an
    unresolved library or no libopenmc."""
    exe = Path(executable).resolve()
    try:
        out = subprocess.run(['ldd', str(exe)], capture_output=True, text=True)
        rc, text = out.returncode, out.stdout
    except OSError as exc:
        rc, text = None, ''
        err = str(exc)
    else:
        err = out.stderr.strip()[:400] or None
    libs, without, missing = [], [], []
    for ln in text.splitlines():
        t = ln.strip()
        if not t:
            continue
        m = _LDD_ARROW.match(t)
        if m:
            name, path = m.group(1), m.group(2).strip()
            if path == 'not found':
                missing.append(name)
                continue
        else:
            m = _LDD_PLAIN.match(t)
            name = m.group(1) if m else t
            path = name if name.startswith('/') else None
        if path is None:
            without.append(name)
            continue
        q = Path(path)
        if not q.is_file():
            missing.append(name)
            continue
        r = q.resolve()
        libs.append({'name': name, 'path': path, 'resolved': str(r), 'sha256': P.sha256(r)})
    rec = {'executable': str(exe), 'method': f'ldd {exe}', 'returncode': rc, 'stderr': err,
           'libraries': libs, 'n_libraries': len(libs), 'without_path': without,
           'not_found': missing}
    rec['ok'] = bool(rc == 0 and libs and not missing
                     and any('libopenmc' in x['name'] for x in libs))
    return rec


def env_record_info(path) -> dict:
    """PA2: the worker's env probe of this attempt (scripts/necluster_env_probe.py
    output), recorded by path and sha256; refused unless it is a JSON object
    measured on this host (its 'host' equals platform.node())."""
    p = Path(path).expanduser().resolve()
    _require(p.is_file(), f'--env-record {p} not found')
    try:
        rec = json.loads(p.read_text())
    except ValueError as exc:
        raise ValueError(f'--env-record {p}: unreadable JSON ({exc})') from None
    _require(isinstance(rec, dict), f'--env-record {p}: not a JSON object')
    here = platform.node()
    _require(rec.get('host') == here, f'--env-record {p} was not measured on this host (its host '
             'differs from the one running this command)')
    return {'path': str(p), 'sha256': P.sha256(p), 'gate': rec.get('gate'),
            'measured_utc': rec.get('measured_utc'), 'host_equal': True}


def interpreter_record() -> dict:
    """The interpreter of this command (card addendum 2026-10-18 DX3, 4.1):
    its path and version, the numpy, scipy, h5py and openmc package versions
    (importlib.metadata, nothing imported) and where msrnoise is found."""
    import importlib.metadata as md
    import importlib.util
    pk = {}
    for n in ('numpy', 'scipy', 'h5py', 'openmc'):
        try:
            pk[n] = md.version(n)
        except md.PackageNotFoundError:
            pk[n] = None
    try:
        found = importlib.util.find_spec('msrnoise')
    except (ImportError, ValueError):
        found = None
    return {'executable': sys.executable, 'python': sys.version.split()[0], 'packages': pk,
            'msrnoise_origin': None if found is None else found.origin,
            'PYTHONPATH': os.environ.get('PYTHONPATH')}


def _ps_comms() -> list:
    return subprocess.run(['ps', '-eo', 'comm'], capture_output=True,
                          text=True).stdout.splitlines()[1:]


def _cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return None


def cluster_poll() -> dict:
    """One cluster preflight poll (PA4)."""
    comms = _ps_comms()
    return {'checked': P.now(), 'openmc_processes': sum('openmc' in c for c in comms),
            'loadavg': list(os.getloadavg()), 'cpu_model': _cpu_model(), 'host': platform.node()}


def cluster_poll_pass(poll: dict, packed: bool = False) -> bool:
    """PA4: a 1-minute load <= 32.0, no openmc process and the E1 CPU model.
    TASK-20261124-01 P1, packed: load <= 44.0 and at most 1 openmc process."""
    if packed:
        return bool(poll['loadavg'][0] <= CLUSTER_PREFLIGHT_PACKED['load_max']
                    and poll['openmc_processes'] <= CLUSTER_PREFLIGHT_PACKED['openmc_max']
                    and poll['cpu_model'] == CLUSTER_PREFLIGHT_PACKED['cpu_model'])
    return bool(poll['loadavg'][0] <= CLUSTER_PREFLIGHT['load_max']
                and poll['openmc_processes'] == 0
                and poll['cpu_model'] == CLUSTER_PREFLIGHT['cpu_model'])


def preflight_cluster(wait_s: float = CLUSTER_PREFLIGHT['wait_s'],
                      poll_s: float = CLUSTER_PREFLIGHT['poll_s'], packed: bool = False) -> dict:
    """The cluster preflight (card addendum 2026-10-18 PA4): passes when one
    poll finds a 1-minute load <= 32.0, no process whose name contains
    'openmc' and the E1 CPU model; polls every poll_s up to wait_s (another
    CPU model is refused at once: waiting cannot change it). With packed
    (TASK-20261124-01 P1, --packed) the bound is CLUSTER_PREFLIGHT_PACKED's
    (load <= 44.0, at most 1 openmc process) under its own rule text; without
    it the rule, its text and the record are as before."""
    t0 = time.monotonic()
    polls = [cluster_poll()]
    while (not cluster_poll_pass(polls[-1], packed)
           and polls[-1]['cpu_model'] == CLUSTER_PREFLIGHT['cpu_model']
           and time.monotonic() - t0 < wait_s):
        time.sleep(poll_s)
        polls.append(cluster_poll())
    last = polls[-1]
    rule = CLUSTER_PREFLIGHT_PACKED if packed else CLUSTER_PREFLIGHT
    rec = {'site': 'necluster', 'polls': polls[-5:], 'n_polls': len(polls),
           'waited_s': time.monotonic() - t0, 'poll_s': poll_s, 'wait_s': wait_s,
           'rule': CLUSTER_PREFLIGHT_PACKED_RULE if packed else CLUSTER_PREFLIGHT_RULE,
           'load_max': rule['load_max'],
           'cpu_model_expected': rule['cpu_model'],
           'openmc_processes': last['openmc_processes'], 'load1': last['loadavg'][0],
           'cpu_model': last['cpu_model'], 'pass': cluster_poll_pass(last, packed)}
    if packed:
        rec.update({'packed': True, 'openmc_processes_max': CLUSTER_PREFLIGHT_PACKED['openmc_max']})
    return rec


def packed_slot_record(worker_index) -> dict:
    """--packed (TASK-20261124-01 P1 item 8): the run executes in a packed gateway
    job: NOISEDT_GW_SLOT in {0, 1}, and the gateway job's meta.json (in
    NOISEDT_GW_JOB_DIR) names the worker index --worker-index and that slot; else
    ValueError (exit 2, nothing run). Returns the site record's keys slot,
    packed and openmc_processes_at_start (counted now, before this run's
    OpenMC)."""
    slot_text = os.environ.get(PACK_SLOT_ENV)
    _require(slot_text in ('0', '1'), f'--packed needs {PACK_SLOT_ENV} 0 or 1 (a packed gateway job: '
             'ssh_client submit --slots 2 --budget 12)')
    job_dir = os.environ.get('NOISEDT_GW_JOB_DIR')
    _require(bool(job_dir), '--packed needs NOISEDT_GW_JOB_DIR (the packed gateway job)')
    meta = _json_object(Path(job_dir) / 'meta.json') or {}
    _require(meta.get('worker_index') == worker_index and not isinstance(meta.get('worker_index'), bool),
             f"--packed: the gateway job's meta.json names worker index {meta.get('worker_index')!r}, "
             f'not --worker-index {worker_index}')
    _require(meta.get('slot') == int(slot_text), "--packed: the gateway job's meta.json names another slot "
             f'than {PACK_SLOT_ENV}')
    return {'slot': int(slot_text), 'packed': True,
            'openmc_processes_at_start': sum('openmc' in c for c in _ps_comms())}


def packed_cap(gate: dict, projection_s: float) -> dict:
    """TASK-20261124-01 P1 (OQ-6): a --packed run's cap gate judges its
    projection multiplied by PACK_PROJECTION_FACTOR; the record names the
    factor (projection_s stays the unpacked projection)."""
    gate['pack_projection_factor'] = PACK_PROJECTION_FACTOR
    gate['projection_s_packed'] = projection_s * PACK_PROJECTION_FACTOR
    gate['pass'] = bool(float(gate['prior_wall_s']) + gate['projection_s_packed'] <= float(gate['cap_s']))
    return gate


HOST_NAME_POLICY = (
    "no host name of the cluster is recorded (the owner's standing rule, 2026-10-18): while a "
    "--site necluster run command executes, platform.node() returns the site label 'necluster "
    "worker K', so every host field (the run record's host.hostname, the pre-run check's host, "
    "tools/tfm_b.py run_info.json host) holds the label, and the host's own name in the OpenMC "
    "log (PMIx messages) is replaced by the label after the run (log_host_names_replaced); the "
    "host is identified by the label, "
    'the site-config sha256 (--site-config-sha256) and the env record sha256, and the env '
    'record was checked at run time to be measured on this host')
IDENTITY_POLICY = (
    "no account name, home path or repository slug is recorded for a --site necluster run "
    "(the owner's rule of 2026-10-18, with the host-name rule; the scrub only, PMIx is not "
    "reconfigured): the process account's home path, and the account name wherever no letter "
    "or digit touches it, are written as '~' (the run record, the OpenMC log, run_info.json, "
    "the export and an analyze record). tnas and pre-P3a records are unchanged")


_REAL_NODE = [None]    # the host's own name inside _host_label (used to scrub, never recorded)
_IN_LABEL = [False]    # inside _host_label: _write_json_run scrubs the identity (REV-7f893c4-03)


@contextlib.contextmanager
def _host_label(label: str):
    """platform.node() returns `label` inside the block (the necluster host-name
    rule; the tools of record tfm_b and tfm_c read platform.node() for their
    host fields and stay unchanged). On exit, also by an exception, the
    previous state is restored."""
    saved = platform.node
    prev = (_REAL_NODE[0], _IN_LABEL[0])
    _REAL_NODE[0] = saved()
    _IN_LABEL[0] = True
    platform.node = lambda: label
    try:
        yield
    finally:
        platform.node = saved
        _REAL_NODE[0], _IN_LABEL[0] = prev


def _host_pattern() -> re.Pattern | None:
    real = _REAL_NODE[0]
    if not real:
        return None
    return re.compile(rb'(?<![A-Za-z0-9])' + re.escape(real.encode()) + rb'(?![A-Za-z0-9])')


def _scrub_identity_text(text: str) -> tuple[str, dict]:
    """necluster records: one rule, shared with the check CLI
    (``validate.scrub_necluster_identity``)."""
    from msrnoise.tfm.validate import scrub_necluster_identity
    return scrub_necluster_identity(text)


def _scrub_identity_bytes(data: bytes) -> tuple[bytes, dict]:
    text = data.decode('latin-1')
    new, counts = _scrub_identity_text(text)
    return new.encode('latin-1'), counts


def _scrub_identity_file(path: Path) -> dict:
    """Replace the account home and account name in a file this run wrote
    (run_info.json, which tools/tfm_b.py writes unchanged). Missing: counts 0."""
    path = Path(path)
    if not path.is_file():
        return {'present': False, 'home_paths_replaced': 0, 'user_names_replaced': 0}
    data = path.read_bytes()
    new, counts = _scrub_identity_bytes(data)
    counts = dict(counts, present=True)
    if new != data:
        tmp = path.with_name(path.name + '.scrub.partial')
        tmp.write_bytes(new)
        tmp.replace(path)
    return counts


def _shown_path(path, *, necluster: bool) -> str:
    text = str(path)
    if necluster:
        text, _counts = _scrub_identity_text(text)
    return text


def _json_object(path) -> dict | None:
    """A JSON object by a plain read; None when it cannot be read or is not
    an object."""
    try:
        obj = json.loads(Path(path).read_text())
    except Exception:      # noqa: BLE001  (unreadable: names no site)
        return None
    return obj if isinstance(obj, dict) else None


def _necluster_run_dir(run_dir) -> bool:
    """An eigen run directory whose run record names the site necluster or
    whose spec names the build necluster."""
    d = Path(run_dir)
    run = _json_object(d / EIGEN_RUN_JSON) or {}
    spec = _json_object(d / EIGEN_SPEC_JSON) or {}
    return run.get('site') == 'necluster' or spec.get('build_name') == C.NECLUSTER_BUILD_NAME


def _necluster_export_dir(path) -> bool:
    """An export (its directory or manifest file) whose manifest names the run
    site or the build necluster."""
    p = Path(path)
    m = _json_object(p / MANIFEST if p.is_dir() else p) or {}
    return m.get('run_site') == 'necluster' or m.get('build_name') == C.NECLUSTER_BUILD_NAME


def _necluster_command(args) -> bool:
    """REV-7f893c4-02: a command whose printed error line follows the necluster
    identity rule: eigen run --site necluster; eigen export of a run
    directory of necluster (_necluster_run_dir); eigen analyze of an export
    of necluster (_necluster_export_dir) or with a neutrality run of
    necluster. Plain reads apart from the command; a file that cannot be
    read names no site; never raises (False)."""
    try:
        if getattr(args, 'cmd', None) == 'delayed-columns':
            dcmd = getattr(args, 'dcmd', None)
            if dcmd in ('banks', 'run'):
                return getattr(args, 'site', None) == 'necluster'
            if dcmd == 'export':
                d = Path(args.run_dir)
                run = _json_object(d / DC_RUN_JSON) or {}
                spec = _json_object(d / DC_SPEC_JSON) or {}
                return (run.get('site') == 'necluster'
                        or spec.get('build_name') == C.NECLUSTER_BUILD_NAME)
            if dcmd == 'merge':
                return any(_necluster_export_dir(e) for e in (args.original, args.rerun))
            if dcmd == 'compare':
                return any(_necluster_export_dir(e) for e in (args.kernels or ()))
            return False
        if getattr(args, 'cmd', None) == 'inject':      # TASK-20261207-02 E4b
            icmd = getattr(args, 'icmd', None)
            if icmd == 'run':
                return getattr(args, 'site', None) == 'necluster'
            if icmd == 'export':
                d = Path(args.run_dir)
                run = _json_object(d / DC_RUN_JSON) or {}
                spec = _json_object(d / DC_SPEC_JSON) or {}
                return (run.get('site') == 'necluster'
                        or spec.get('build_name') == C.NECLUSTER_BUILD_NAME)
            return False
        if getattr(args, 'cmd', None) == 'time-kernels':
            tkcmd = getattr(args, 'tkcmd', None)
            if tkcmd in ('banks', 'run'):
                return getattr(args, 'site', None) == 'necluster'
            if tkcmd == 'export':
                d = Path(args.run_dir)
                run = _json_object(d / TK_RUN_JSON) or {}
                spec = _json_object(d / TK_SPEC_JSON) or {}
                return (run.get('site') == 'necluster'
                        or spec.get('build_name') == C.NECLUSTER_BUILD_NAME)
            if tkcmd == 'coverage':
                return _necluster_export_dir(args.pilot)
            return False
        if getattr(args, 'cmd', None) != 'eigen':
            return False
        ecmd = getattr(args, 'ecmd', None)
        if ecmd == 'run':
            return getattr(args, 'site', None) == 'necluster'
        if ecmd == 'export':
            return _necluster_run_dir(args.run_dir)
        if ecmd == 'analyze':
            return (any(_necluster_export_dir(e) for e in (args.exports or ()))
                    or any(_necluster_run_dir(d) for d in (args.neutrality or ())))
        if ecmd == 'bank-check':           # TASK-20261121-03 P1b
            return (_necluster_run_dir(args.run_dir)
                    or any(_necluster_export_dir(e) for e in (args.exports or ())))
    except Exception:      # noqa: BLE001  (the decision never changes an exit)
        return False
    return False


def _shown_message(text: str, args) -> str:
    """main()'s printed error line (REV-7f893c4-02). For a necluster command
    (_necluster_command) the account home and account name are written as
    '~' (validate.scrub_necluster_identity); for eigen run --site necluster
    the host's own name (platform.node(), where no letter or digit touches
    it) also becomes the site label. Any other command: unchanged."""
    if not _necluster_command(args):
        return text
    if (getattr(args, 'ecmd', None) == 'run' or getattr(args, 'dcmd', None) in ('run', 'banks')
            or getattr(args, 'tkcmd', None) in ('run', 'banks')
            or getattr(args, 'icmd', None) == 'run'):
        real = platform.node()
        if real:
            wi = getattr(args, 'worker_index', None)
            label = (f'necluster worker {wi}' if isinstance(wi, int) and wi >= 0
                     else 'necluster worker')
            text = re.sub(r'(?<![A-Za-z0-9])' + re.escape(real) + r'(?![A-Za-z0-9])',
                          lambda _m: label, text)
    return _scrub_identity_text(text)[0]


def _scrub_host_file(path: Path, label: str) -> dict:
    """Inside _host_label: replace the host's own name by the site label in a
    text output written during the run (the OpenMC log: an MPI-enabled build's
    PMIx messages print '[<host>:<pid>]'), and the account home and account
    name by '~'. The file is always rewritten by an atomic rename, so a
    process still holding it open writes to the old, unlinked file only."""
    path = Path(path)
    empty = {'replaced': 0, 'home_paths_replaced': 0, 'user_names_replaced': 0}
    if not path.is_file():
        return empty
    data = path.read_bytes()
    pat = _host_pattern()
    n = 0
    if pat is not None:
        data, n = pat.subn(label.encode(), data)
    data, ident = _scrub_identity_bytes(data)
    tmp = path.with_name(path.name + '.scrub.partial')
    tmp.write_bytes(data)
    tmp.replace(path)
    return {'replaced': n, **ident}


LOG_QUIET_S, LOG_WAIT_MAX_S = 2.0, 30.0


def _finalize_log(path: Path, label: str) -> dict:
    """Inside _host_label, after the OpenMC run: wait until the log has not
    grown for LOG_QUIET_S (at most LOG_WAIT_MAX_S; the MPI runtime's PMIx
    helper can append '[<host>:<pid>] PMIX ERROR ...' lines after openmc
    exits), then scrub it (_scrub_host_file)."""
    path = Path(path)
    t0 = time.monotonic()
    last, since = None, t0
    while time.monotonic() - t0 < LOG_WAIT_MAX_S:
        size = path.stat().st_size if path.is_file() else None
        now = time.monotonic()
        if size != last:
            last, since = size, now
        elif now - since >= LOG_QUIET_S:
            break
        time.sleep(0.25)
    scrubbed = _scrub_host_file(path, label)
    return {'replaced': scrubbed['replaced'],
            'home_paths_replaced': scrubbed['home_paths_replaced'],
            'user_names_replaced': scrubbed['user_names_replaced'],
            'waited_s': time.monotonic() - t0, 'quiet_s': LOG_QUIET_S,
            'max_wait_s': LOG_WAIT_MAX_S,
            'note': "the host's own name replaced by the site label, and the account home and "
                    "account name by '~'; the log rewritten by an atomic rename after it was "
                    'quiet, so a later write by a process still holding it open reaches the old, '
                    'unlinked file only'}


def _write_json_run(path: Path, obj) -> None:
    """_write_json, and inside _host_label no host name and no account home or
    account name in the text (a last guard after the log and run_info scrubs:
    a host name becomes the site label, a home path or account name '~').
    The identity scrub applies whenever the label is active; the host name
    is replaced only when the host's own name is known (non-empty)."""
    text = _dumps(obj)
    if _IN_LABEL[0]:
        pat = _host_pattern()
        if pat is not None:
            text = pat.sub(platform.node().encode(), text.encode()).decode()
        text, _counts = _scrub_identity_text(text)
    P.write_atomic(path, text)


def _site_record(args) -> dict:
    """PA2: --site tnas | necluster (necluster: --worker-index K and
    --env-record PATH, both required, --site-config-sha256 optional; tnas:
    none of them)."""
    site = args.site
    _require(site in SITES, f'--site {site!r}: choose {SITES}')
    if site == 'necluster':
        _require(args.worker_index is not None, '--site necluster requires --worker-index K')
        _require(isinstance(args.worker_index, int) and args.worker_index >= 0,
                 f'--worker-index {args.worker_index!r} is not a worker index (an integer >= 0)')
        _require(args.env_record, "--site necluster requires --env-record PATH (the worker's "
                 'env probe of this attempt)')
        sc = args.site_config_sha256
        _require(sc is None or re.fullmatch(r'[0-9a-f]{64}', sc) is not None,
                 f'--site-config-sha256 {sc!r} is not a sha256')
        rec = {'site': site, 'site_label': f'necluster worker {args.worker_index}',
               'worker_index': args.worker_index, 'env_record': env_record_info(args.env_record),
               'site_config_sha256': sc, 'host_name_policy': HOST_NAME_POLICY,
               'identity_policy': IDENTITY_POLICY}
        if getattr(args, 'packed', False):
            # TASK-20261124-01 P1 item 8 (opt-in): the slot, before anything runs.
            rec.update(packed_slot_record(args.worker_index))
        return rec
    _require(not getattr(args, 'packed', False), '--packed belongs to --site necluster (TASK-20261124-01 P1)')
    _require(args.worker_index is None and args.env_record is None
             and args.site_config_sha256 is None,
             '--worker-index, --env-record and --site-config-sha256 belong to --site necluster')
    return {'site': site, 'site_label': 'tnas', 'worker_index': None, 'env_record': None}


def spec_build(spec: dict) -> tuple[str, dict]:
    """The named build of an eigen spec (build_name; absent: p7b2, the P2
    specs) and its three values; refused unless the spec's expected build is
    that named build."""
    name = spec.get('build_name', DEFAULT_BUILD)
    _require(name in NAMED_BUILDS, f'the spec names the build {name!r}, not one of '
             f'{sorted(NAMED_BUILDS)}')
    exp = {k: (spec.get('expected_build') or {}).get(k) for k in C.BUILD_KEYS}
    _require(exp == NAMED_BUILDS[name], f'the spec expects {exp}, not the named build {name!r} '
             f'{NAMED_BUILDS[name]}')
    return name, NAMED_BUILDS[name]


def cmd_eigen_run(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    spec = _load_eigen_spec(run_dir)
    spec_variant(spec, args, 'eigen run')
    _require(Path(args.openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    _require(not (run_dir / EIGEN_RUN_JSON).exists(),
             f'{run_dir / EIGEN_RUN_JSON} exists (append-only)')
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(inputs == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    site = _site_record(args)          # the env record's host is checked here, before the label
    _require(spec.get('budget_name') not in H_RULE_BUDGETS or site['site'] in H_SITES,
             f'the {spec.get("budget_name")} budget runs at the site(s) {list(H_SITES)} only, not '
             f'{site["site"]!r} ({_h_rule_tag(spec.get("budget_name"))})')
    c3_site_check(spec_deck(spec), site, 'eigen run')
    if site['site'] == 'necluster':
        with _host_label(site['site_label']):
            return _eigen_run(args, run_dir, spec, site)
    return _eigen_run(args, run_dir, spec, site)


def _eigen_run(args, run_dir: Path, spec: dict, site: dict) -> int:
    rec = {'kind': KIND_EIGEN_RUN, 'task': TASK, 'phase': PHASE_P2, 'run_dir': str(run_dir),
           'budget_name': spec['budget_name'], 'tally_set': spec['tally_set'],
           'of_record': spec['of_record'], **site, 'host': _host_record(),
           'interpreter': interpreter_record(), 'tool': _tool_record_p2(), 'started': P.now()}
    if spec.get('deck_variant') is not None:
        rec['deck_variant'] = spec['deck_variant']
    _c3_label(rec, spec_deck(spec))
    _require(os.environ.get('OPENBLAS_NUM_THREADS') == RUN_THREADS,
             f'OPENBLAS_NUM_THREADS must be {RUN_THREADS} (card D1)')
    name, want = spec_build(spec)
    rec['build_name'] = name
    binary, chk = C.prerun_check(run_dir, args.openmc_binary, spec['expected_build'])
    chk['build_of_record'] = {'name': name, 'expected': want,
                              'equal': C.binary_values(binary) == want}
    rec['prerun_check'] = chk
    _require(chk['pass'] and chk['build_of_record']['equal'],
             f'pre-run check fails (the build {name!r}, threads or cross sections): {chk}')
    libs = runtime_libraries(binary.get('resolved') or binary['path'])
    rec['runtime_libraries'] = libs
    _require(libs['ok'], f'the runtime libraries of {binary["path"]} could not all be resolved '
             f'by ldd: {json.dumps(libs)[:600]}')
    if args.cap_s is not None:
        _require(args.project_from, '--cap-s needs --project-from (an earlier run directory '
                 'whose log gives the rates)')
        b = spec['budget']
        n_in, n_act = b['particles'] * b['inactive'], b['particles'] * (b['batches'] - b['inactive'])
        proj = None
        if args.project_from:
            r = _rates_from_log(Path(args.project_from))
            _require(r.get('inactive') and r.get('active'),
                     f'{args.project_from}: no calculation rates in its log')
            proj = n_in / r['inactive'] + n_act / r['active']
        gate = {'prior_wall_s': float(args.prior_wall_s), 'projection_s': proj,
                'projected_from': args.project_from, 'cap_s': float(args.cap_s),
                'site': site['site'],
                'rule': f'not started when the {site["site"]} worker time of the phase so far '
                        '(--prior-wall-s) plus this run\'s projection (from an earlier run\'s '
                        'rates) exceeds the cap'}
        gate['pass'] = bool(float(args.prior_wall_s) + (proj or 0.0) <= float(args.cap_s))
        if site.get('packed'):
            packed_cap(gate, proj or 0.0)
        rec['cap_gate'] = gate
        if not gate['pass']:
            rec['refused'] = 'cap gate'
            _write_json_run(_refusal_path(run_dir), rec)
            raise Refused(f'not started: {json.dumps(gate)}')
    if site['site'] == 'necluster':
        pf = preflight_cluster(args.preflight_wait_s, packed=bool(site.get('packed')))
    else:
        pf = preflight(args.preflight_wait_s)
    rec['preflight'] = pf
    if not pf['pass']:
        rec['refused'] = 'preflight'
        _write_json_run(_refusal_path(run_dir), rec)
        if site['site'] == 'necluster':
            raise Refused(f'cluster preflight not clear: {json.dumps(pf)[:600]}')
        raise Refused(f'preflight not clear (a CI job: {pf["ci_job"]}): {pf}')
    rec['data_files'] = data_files_hash(run_dir / 'materials.xml',
                                        Path(chk['cross_sections']['path']))
    t0 = time.monotonic()
    err = None
    try:
        B.run(run_dir, binary['path'], chk['cross_sections']['path'])
    except Exception as exc:      # noqa: BLE001  (recorded, then re-raised)
        err = exc
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if site['site'] == 'necluster':
        rec['log_host_scrub'] = _finalize_log(run_dir / B.RUN_LOG, site['site_label'])
        rec['log_host_names_replaced'] = rec['log_host_scrub']['replaced']
        rec['run_info_identity_scrub'] = _scrub_identity_file(run_dir / B.RUN_INFO)
    rec.update({'wall_time_s_wrapper': time.monotonic() - t0,
                'peak_rss_children_bytes': raw * 1024,
                'peak_rss_method': 'resource.getrusage(RUSAGE_CHILDREN).ru_maxrss x 1024 after '
                                   'the OpenMC child exited (max over the children: openmc, '
                                   'openmc --version, ldd, ps)',
                'loadavg_end': list(os.getloadavg()), 'finished': P.now(),
                'log': _scan_log(run_dir / B.RUN_LOG),
                'error': None if err is None else f'{type(err).__name__}: {err}'})
    _write_json_run(run_dir / EIGEN_RUN_JSON, rec)
    if err is not None:
        raise err
    print(f'run finished: {_shown_path(run_dir, necluster=site["site"] == "necluster")}')
    return 0


def _load_eigen_run(run_dir: Path):
    """(info, spec, run record, statepoint path, sha256) of a finished eigen run."""
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{run_dir / B.RUN_INFO} is not the record of a successful tfm_b run')
    spec = _load_eigen_spec(run_dir)
    run = json.loads((run_dir / EIGEN_RUN_JSON).read_text())
    _require(run.get('kind') == KIND_EIGEN_RUN and (run.get('prerun_check') or {}).get('pass')
             and (run.get('preflight') or {}).get('pass') and run.get('error') is None,
             f'{run_dir / EIGEN_RUN_JSON}: not a passing eigen run record')
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(info['inputs_sha256'] == inputs == spec['inputs_sha256'],
             f'run inputs in {run_dir} changed after generation or the run')
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir / B.RUN_INFO} records {len(sps)} statepoints')
    sp = run_dir / sps[0]
    sha = P.sha256(sp)
    _require(sha == info['statepoints_sha256'][sps[0]], f'{sp} differs from the run record')
    return info, spec, run, sp, sha


def _check_tally_cyl(tally, tspec: dict, spec: dict) -> None:
    what = f'tally {tspec["id"]}'
    got = [type(f).__name__ for f in tally.filters]
    want = [f['type'] + 'Filter' for f in tspec['filters']]
    _require(got == want, f'{what}: filters {got}, expected {want}')
    _require([str(s) for s in tally.scores] == list(tspec['scores']),
             f'{what}: scores {list(tally.scores)}, expected {tspec["scores"]}')
    _require(str(tally.estimator) == tspec['estimator_expected'],
             f'{what}: estimator {tally.estimator}, expected {tspec["estimator_expected"]}')
    for f, fs in zip(tally.filters, tspec['filters']):
        _require(int(f.id) == int(fs['id']), f'{what}: filter id {f.id}, expected {fs["id"]}')
        if fs['type'] in ('MeshBorn', 'Mesh'):
            m = spec['meshes'][fs['mesh']]
            _check_mesh_cyl(f.mesh, m, what)
            _require(int(f.num_bins) == m['n_bins'], f'{what}: {f.num_bins} mesh bins')
        elif fs['type'] in ('DelayedGroup', 'DelayedGroupBorn'):
            _require([int(b) for b in f.bins] == list(fs['bins']),
                     f'{what}: {fs["type"]} bins {list(f.bins)}')
        elif fs['type'] == 'LifetimeMoment':
            _require(int(f.order) == int(fs['order']) and int(f.num_bins) == int(fs['order']) + 1,
                     f'{what}: lifetime moment order {f.order}')
        elif fs['type'] == 'Time':
            e = np.asarray(fs['edges'], dtype=float)
            got = np.asarray(f.values, dtype=float)
            _require(int(f.num_bins) == e.size - 1 and got.shape == e.shape
                     and np.array_equal(got, e), f'{what}: time edges differ from the spec')


def _check_mesh_cyl(mesh, m: dict, what: str) -> None:
    _require(type(mesh).__name__ == 'CylindricalMesh' and int(mesh.id) == m['id'],
             f'{what}: mesh {mesh!r} is not the cylindrical mesh {m["key"]} (id {m["id"]})')
    for attr, key in (('r_grid', 'r_edges'), ('phi_grid', 'phi_edges'), ('z_grid', 'z_edges'),
                      ('origin', 'origin')):
        _require(np.array_equal(np.asarray(getattr(mesh, attr), dtype=float),
                                np.asarray(m[key], dtype=float)),
                 f'{what}: mesh {m["key"]} {attr} differs from the spec')


def _bank_coverage_cyl(bank, meshes: dict) -> dict:
    x, y, z = (np.asarray(bank['r'][c], dtype=float) for c in ('x', 'y', 'z'))
    w = np.asarray(bank['wgt'], dtype=float)
    out = {'n_sites': int(x.size), 'z_min': float(z.min()), 'z_max': float(z.max()),
           'delayed_sites': int(np.count_nonzero(np.asarray(bank['delayed_group']) > 0))}
    for key, m in meshes.items():
        o = m['origin']
        r = np.hypot(x - o[0], y - o[1])
        inside = ((r >= m['r_edges'][0]) & (r < m['r_edges'][-1]) & (z - o[2] >= m['z_edges'][0])
                  & (z - o[2] < m['z_edges'][-1]))
        out[f'r_max_{key}'] = float(r.max())
        out[f'outside_{key}'] = int(np.count_nonzero(~inside))
        out[f'outside_weight_fraction_{key}'] = float(w[~inside].sum() / w.sum())
    return out


def read_statepoint_cyl(sp_path: Path, spec: dict):
    """Metadata, raw flat (mean, std) per tally and score (cylindrical meshes
    and every tally checked against the spec), the h5py reader cross-check,
    the bank coverage, the runtime, the energy mode and the opt-in attribute."""
    import h5py
    import openmc
    raw, reader = {}, {}
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:
        meta = B.statepoint_metadata(sp)
        for key, m in spec['meshes'].items():
            _check_mesh_cyl(sp.meshes.get(m['id']), m, f'statepoint mesh {m["id"]}')
        for name, t in spec['tallies'].items():
            tally = sp.get_tally(id=t['id'])
            _check_tally_cyl(tally, t, spec)
            mean = np.asarray(tally.mean, dtype=float)
            std = np.asarray(tally.std_dev, dtype=float)
            n_fb = int(np.prod([f.num_bins for f in tally.filters])) if tally.filters else 1
            _require(mean.shape == (n_fb, 1, len(t['scores'])),
                     f'tally {t["id"]}: mean shape {mean.shape}')
            _require(np.isfinite(mean).all() and np.isfinite(std).all(),
                     f'tally {t["id"]}: non-finite values')
            raw[name] = {s: {'mean': mean[:, 0, j].copy(), 'std': std[:, 0, j].copy()}
                         for j, s in enumerate(t['scores'])}
        meta['runtime_s'] = {str(k): float(v) for k, v in dict(sp.runtime).items()}
    with h5py.File(sp_path, 'r') as f:
        em = f['energy_mode'][()] if 'energy_mode' in f else None
        meta['energy_mode'] = em.decode() if isinstance(em, bytes) else str(em)
        for name, t in spec['tallies'].items():
            g = f[f'tallies/tally {t["id"]}']
            n = int(g['n_realizations'][()])
            res = g['results'][()]
            mean = res[:, :, 0] / n
            var = np.maximum(res[:, :, 1] / n - mean ** 2, 0.0) / max(n - 1, 1)
            std = np.sqrt(var)
            reader[name] = max(max(float(np.max(np.abs(mean[:, j] - raw[name][s]['mean']))),
                                   float(np.max(np.abs(std[:, j] - raw[name][s]['std']))))
                               for j, s in enumerate(t['scores']))
        bank = f['source_bank'][()] if 'source_bank' in f else None
    coverage = _bank_coverage_cyl(bank, spec['meshes']) if bank is not None else None
    return meta, raw, reader, coverage


def _moveaxis_sum(arr, axes, nm, n_coarse):
    out = np.asarray(arr, dtype=float)
    for ax in axes:
        x = np.moveaxis(out, ax, 0)
        acc = np.zeros((n_coarse,) + x.shape[1:])
        np.add.at(acc, nm, x)
        out = np.moveaxis(acc, 0, ax)
    return out


def nesting_map(fine: dict, coarse: dict) -> np.ndarray:
    """Flat C1 bin of every C2 bin (card def. D2: C1's edges are C2 doubles)."""
    idx = []
    for e in ('r_edges', 'phi_edges', 'z_edges'):
        f, c = np.asarray(fine[e], dtype=float), np.asarray(coarse[e], dtype=float)
        _require(c[0] == f[0] and c[-1] == f[-1] and np.all(np.isin(c, f)),
                 f'{coarse["key"]} {e} are not {fine["key"]} doubles')
        idx.append(np.searchsorted(c, f[:-1], side='right') - 1)
    ir, ip, iz = idx
    m = ir[None, None, :] + coarse['nr'] * (ip[None, :, None] + coarse['nphi'] * iz[:, None, None])
    return m.ravel()


def identities(arrays: dict, meshes: dict) -> dict:
    """Card P2 E3 on one export (means; abs-max denominators; see PROGRESS
    settings): (a) sum of M_bt_nu_fission vs nu_fission_global, (b) C2
    aggregated over the C1 bins vs C1 for every tallied array, (c) sum over
    born types of M_bt_nu_fission / M_bt_prompt_nu_fission vs the n = 0
    moment, (d) outside the fueled bins exactly 0 (births, born columns,
    collision-estimator dest rows) and the track-length nu_fission_tl dest
    rows at most TL_OUTSIDE_RTOL x max|array| (owner 2026-10-15,
    post-results). (a) is infinity, a failure, when nu_fission_global is 0,
    a 0/0 included (the rule of the library check); rel(), used for (b) and
    (c), gives 0 at 0/0 and infinity at x/0. With the born-type moments of
    tally set full-bt (TASK-20261121-03 P1b) present on every mesh: (b) and
    (d) cover them too, and (e) max|sum_t M_bt_X_mom[t, m] - M_X_mom[m]| /
    max|M_X_mom[m]| per moment order m (X = nu_fission, prompt_nu_fission,
    delayed_nu_fission) is judged at BT_SUM_RTOL; without them the record is
    the P2 one key for key."""
    bt_mom = bool(meshes) and all(f'{m["prefix"]}bt_nu_fission_mom_mean' in arrays
                                  for m in meshes.values())
    stem_axes = dict(STEM_AXES, **BT_MOM_STEM_AXES) if bt_mom else STEM_AXES
    production = PRODUCTION + tuple(BT_MOM_STEM_AXES) if bt_mom else PRODUCTION
    tallied = TALLIED + tuple(BT_MOM_STEM_AXES) if bt_mom else TALLIED

    def rel(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        den = float(np.max(np.abs(b)))
        return float(np.max(np.abs(a - b))) / den if den else (0.0 if not a.any() else math.inf)
    glob = float(arrays['nu_fission_global_mean'])
    out = {'definitions': {
        'a': '|sum_{t,d,b} M_bt_nu_fission - nu_fission_global| / |nu_fission_global|',
        'b': 'max|agg_{C2->C1}(C2_X) - C1_X| / max|C1_X|, every tallied mesh array X (means)',
        'c': 'max|sum_t M_bt_X - M_X_mom[0]| / max|M_X_mom[0]|, X = nu_fission, '
             'prompt_nu_fission',
        'd': 'count of nonzero entries outside the fueled bins: birth fractions, born columns '
             'of every MeshBorn array, dest rows of every production array (means); the '
             'track-length dest rows (nu_fission_tl) are judged by their magnitude instead',
        'd_tracklength': 'max|M_nu_fission_tl[dest outside the fueled bins, :]| / '
                         'max|M_nu_fission_tl| (means)'},
        'limits': {'a': IDENTITY_RTOL, 'b': IDENTITY_RTOL, 'c': IDENTITY_RTOL, 'd': 0,
                   'd_tracklength': TL_OUTSIDE_RTOL},
        'a': {}, 'b': {}, 'c': {}, 'd': {}, 'd_tracklength': {}}
    if bt_mom:
        out['definitions']['e'] = ('max|sum_t M_bt_X_mom[t, m] - M_X_mom[m]| / max|M_X_mom[m]| '
                                   'per moment order m, X = nu_fission, prompt_nu_fission, '
                                   'delayed_nu_fission (means; tally set full-bt, '
                                   f'{H_TASK} {H_PHASE} M-3)')
        out['definitions']['e_m0_vs_bt_reported'] = (
            'max|M_bt_X_mom[:, 0] - M_bt_X| / max|M_bt_X|, X = nu_fission, prompt_nu_fission '
            '(the n = 0 moment against the born-type tally without moments; reported)')
        out['limits']['e'] = BT_SUM_RTOL
        out['e'], out['e_m0_vs_bt_reported'] = {}, {}
    for key, m in meshes.items():
        p = m['prefix']
        bt = arrays[f'{p}bt_nu_fission_mean']
        # infinity (a failure) when the global mean is 0, the rule of
        # msrnoise.tfm.validate (_check_msre_identities); rel() otherwise, which
        # is |sum - glob| / |glob| bit for bit
        out['a'][key] = rel(float(bt.sum()), glob) if glob else math.inf
        out['c'][f'{key}.bt_nu_fission'] = rel(bt.sum(axis=0), arrays[f'{p}nu_fission_mom_mean'][0])
        out['c'][f'{key}.bt_prompt_nu_fission'] = rel(
            arrays[f'{p}bt_prompt_nu_fission_mean'].sum(axis=0),
            arrays[f'{p}prompt_nu_fission_mom_mean'][0])
        if bt_mom:
            for stem, tot in BT_MOM_TOTAL.items():
                bt_sum = np.asarray(arrays[f'{p}{stem}_mean'], dtype=float).sum(axis=0)
                ref_m = np.asarray(arrays[f'{p}{tot}_mean'], dtype=float)
                for mo in range(ref_m.shape[0]):
                    out['e'][f'{key}.{stem}.m{mo}'] = rel(bt_sum[mo], ref_m[mo])
            for stem in ('bt_nu_fission', 'bt_prompt_nu_fission'):
                out['e_m0_vs_bt_reported'][f'{key}.{stem}'] = rel(
                    np.asarray(arrays[f'{p}{stem}_mom_mean'], dtype=float)[:, 0],
                    arrays[f'{p}{stem}_mean'])
        off = np.flatnonzero(arrays[f'{p}fueled_bins'] == 0)
        d = {'birth_fraction': int(np.count_nonzero(arrays[f'{p}birth_fraction'][off])),
             'bt_birth_fraction': int(np.count_nonzero(arrays[f'{p}bt_birth_fraction'][:, off]))}
        mag = {}
        for stem, ax in stem_axes.items():
            a = arrays[f'{p}{stem}_mean']
            top = float(np.max(np.abs(a))) or 1.0
            for what, letter in (('born', 'b'), ('dest', 'd')):
                if letter not in ax or (what == 'dest' and stem not in production):
                    continue
                sub = np.take(a, off, axis=ax.index(letter))
                d[f'{stem}.{what}'] = int(np.count_nonzero(sub))
                if d[f'{stem}.{what}']:
                    mag[f'{stem}.{what}'] = float(np.max(np.abs(sub))) / top
                if what == 'dest' and stem in TRACKLENGTH:
                    out['d_tracklength'][f'{key}.{stem}'] = (
                        float(np.max(np.abs(sub))) / top if d[f'{stem}.{what}'] else 0.0)
        out['d'][key] = dict(d, n_outside=int(off.size))
        out['d_magnitude_rel_absmax'] = dict(out.get('d_magnitude_rel_absmax', {}),
                                             **{f'{key}.{k}': v for k, v in mag.items()})
    keys = list(meshes)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            fine, coarse = (a, b) if meshes[a]['n_bins'] >= meshes[b]['n_bins'] else (b, a)
            nm = nesting_map(meshes[fine], meshes[coarse])
            for stem in tallied:
                ax = stem_axes[stem]
                agg = _moveaxis_sum(arrays[f'{meshes[fine]["prefix"]}{stem}_mean'],
                                    [i2 for i2, x in enumerate(ax) if x in ('d', 'b')], nm,
                                    meshes[coarse]['n_bins'])
                out['b'][f'{coarse}_in_{fine}.{stem}'] = rel(
                    agg, arrays[f'{meshes[coarse]["prefix"]}{stem}_mean'])
    tl_keys = {f'{s}.dest' for s in TRACKLENGTH}
    out['max'] = {'a': max(out['a'].values()), 'b': max(out['b'].values(), default=None),
                  'c': max(out['c'].values()),
                  'd': max(v for dd in out['d'].values() for k2, v in dd.items()
                           if k2 != 'n_outside' and k2 not in tl_keys),
                  'd_tracklength': max(out['d_tracklength'].values(), default=None)}
    out.setdefault('d_magnitude_rel_absmax', {})
    out['d_groups'] = {   # (d) by kind of entry (reporting; the track-length rows are judged
        #                   by d_tracklength, every other group by its count)
        g: sum(v for dd in out['d'].values() for k2, v in dd.items() if sel(k2))
        for g, sel in (('births', lambda k2: k2 in ('birth_fraction', 'bt_birth_fraction')),
                       ('born_columns', lambda k2: k2.endswith('.born')),
                       ('dest_rows_collision', lambda k2: k2.endswith('.dest')
                        and not k2.startswith('nu_fission_tl.')),
                       ('dest_rows_tracklength', lambda k2: k2 == 'nu_fission_tl.dest'))}
    out['pass'] = {'a': out['max']['a'] <= IDENTITY_RTOL,
                   'b': out['max']['b'] is not None and out['max']['b'] <= IDENTITY_RTOL,
                   'c': out['max']['c'] <= IDENTITY_RTOL,
                   'd': out['max']['d'] == 0 and out['max']['d_tracklength'] is not None
                   and out['max']['d_tracklength'] <= TL_OUTSIDE_RTOL}
    if bt_mom:
        out['max']['e'] = max(out['e'].values())
        out['max']['e_m0_vs_bt_reported'] = max(out['e_m0_vs_bt_reported'].values())
        out['pass']['e'] = out['max']['e'] <= BT_SUM_RTOL
    out['pass']['all'] = all(out['pass'].values())
    return out


def cmd_eigen_export(args) -> int:
    """Export an eigen run directory (statepoint -> npz + h5 + manifest last)."""
    run_dir, out = Path(args.run_dir).resolve(), Path(args.out_dir)
    P.refuse_existing(out, (EXPORT_NPZ, EXPORT_H5, MANIFEST))
    info, spec, run, sp_path, sp_sha = _load_eigen_run(run_dir)
    dvar = spec_variant(spec, args, 'eigen export')
    _require(spec['tally_set'] in MESH_TALLY_SETS, f'{run_dir}: tally set '
             f'{spec["tally_set"]!r} (the IFP-only neutrality reference is not exported)')
    # TASK-20261121-03 P1b: full-bt adds the born-type moment stems; full keeps C.EIGEN_EXPORT
    emap = EIGEN_EXPORT_H if spec['tally_set'] == H_TALLY_SET else C.EIGEN_EXPORT
    meta, raw, reader, coverage = read_statepoint_cyl(sp_path, spec)
    binary = info['openmc_binary']
    # PA5: the run's binary is its spec's named build (absent: p7b2, the P2 specs)
    name, want = spec_build(spec)
    _require(C.binary_values(binary) == want,
             f'the run binary {C.binary_values(binary)} is not the build of record {name!r} of '
             'its spec')
    bor = (run.get('prerun_check') or {}).get('build_of_record') or {}
    _require(bor.get('name', DEFAULT_BUILD) == name and bor.get('equal') is True,
             f'the run record\'s pre-run check {bor} is not on the build {name!r} of its spec')
    _require((spec.get('build_record') is None) == (name == C.NECLUSTER_BUILD_NAME),
             f'the spec of build {name!r} has the build record {spec.get("build_record")!r}')
    _require(binary['version'] == meta['openmc_version'],
             f'run binary {binary["version"]} differs from the statepoint {meta["openmc_version"]}')
    _require((info.get('cross_sections') or {}).get('sha256') == C.XS_SHA256,
             'the run cross sections are not the library of record')
    st = spec['settings']
    _require(meta['seed'] == st['seed'], 'statepoint seed differs from the spec')
    for k in ('particles', 'batches', 'inactive'):
        _require(meta['n_' + k] == st[k], f'statepoint n_{k} differs from the spec')
    _require(meta['energy_mode'] == ENERGY_MODE, f'energy mode {meta["energy_mode"]!r}')
    opt = C.statepoint_opt_in(sp_path)
    _require(opt is not None and opt['on'],
             f'{sp_path}: statepoint attribute secondary_birth_inheritance {opt!r} missing or off')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    volume = load_volume_record(args.volumes, spec['meshes'])
    _require(volume['sha256'] == (spec.get('volume_record') or {}).get('sha256'),
             'the volume record differs from the one the spec names')
    arrays = C._arrays(raw, spec, emap, GLOBAL_EXPORT)
    dn, dr = arrays['delayed_nu_fission_global_mean'], arrays['decay_rate_mean']
    _require(np.all(dn > 0) and np.all(dr > 0), 'delayed-nu-fission and decay-rate must be '
             'positive in every family to form decay constants')
    arrays['decay_constant_per_s'] = dr / dn
    arrays['k_combined_mean'] = np.array(meta['k_combined'][0])
    arrays['k_combined_std'] = np.array(meta['k_combined'][1])
    n_hist = meta['n_particles'] * meta['n_realizations'] * meta['generations_per_batch']
    born = {}
    for key, m in spec['meshes'].items():
        p = m['prefix']
        arrays[f'{p}birth_fraction'] = B.birth_fraction(arrays[f'{p}nu_fission_mom_mean'][0])
        der, born[key] = C.born_derived(arrays, p, n_hist)
        arrays.update(der)
        arrays[f'{p}mesh_dims'] = np.array([m['nr'], m['nphi'], m['nz']], dtype=int)
        arrays[f'{p}mesh_origin'] = np.array(m['origin'], dtype=float)
        v = volume['meshes'][key]
        arrays[f'{p}bin_volume_cm3'] = np.asarray(v['bin_volume_cm3'], dtype=float)
        arrays[f'{p}salt_volume_cm3'] = np.asarray(v['salt_volume_cm3'], dtype=float)
        arrays[f'{p}fueled_bins'] = np.asarray(v['fueled_bins'], dtype=np.int8)
    ident = identities(arrays, spec['meshes'])
    inj_rec = None
    if spec.get('inject_tallies'):        # TASK-20261207-02 E4a (opt-in): extra arrays only
        import tfm_b_p3 as B3
        inj, inj_rec = B3.inject_arrays(sp_path, spec['inject_tallies'])
        clash = sorted(set(inj) & set(arrays))
        _require(not clash, f'inject arrays collide with base arrays: {clash}')
        arrays.update(inj)
    out.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out, arrays, True, npz_name=EXPORT_NPZ,
                                                            h5_name=EXPORT_H5)
    try:
        mapping = C._mapping_check(reread, raw, spec, emap, GLOBAL_EXPORT)
        _require(not any(v != 0 for v in [*rt.values(), *mapping.values()]),
                 f'export checks failed: round trip {rt}, mapping {mapping}')
        rates = run['log']['rates_particles_per_s']
        rt_s = meta['runtime_s']
        manifest = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE_P2, 'task': TASK,
            'kind': KIND_EIGEN_EXPORT, 'generation_date': P.now(),
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'statepoint_source_bank_coverage': coverage,
            'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / B.RUN_INFO), 'sha256': P.sha256(run_dir / B.RUN_INFO)},
            'run_record': {'path': str(run_dir / EIGEN_RUN_JSON),
                           'sha256': P.sha256(run_dir / EIGEN_RUN_JSON)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec': {'path': str(run_dir / EIGEN_SPEC_JSON),
                     'sha256': P.sha256(run_dir / EIGEN_SPEC_JSON)},
            'openmc_run_binary': dict(binary, source='recorded at run time by tfm_b run; '
                                      'version checked against the statepoint'),
            'openmc_clone_at_run': info.get('openmc_clone_at_run'),
            'openmc_python_package': P.python_package(),
            'cross_sections': info['cross_sections'], 'energy_mode': meta['energy_mode'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_host': run.get('host'), 'run_wall_time_s': info.get('wall_time_s'),
            'run_peak_rss_bytes': run.get('peak_rss_children_bytes'),
            'run_rates_particles_per_s': rates,
            'run_active_time_s': rt_s.get('active batches'),
            'run_inactive_time_s': rt_s.get('inactive batches'),
            'build_name': name, 'build_record': spec['build_record'],
            'run_site': run.get('site'), 'run_site_label': run.get('site_label'),
            'secondary_birth_inheritance': True,
            'statepoint_opt_in_attribute': opt,
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'deck_sha256_definition': spec['deck_sha256_definition'],
            'deck_files_sha256': {n: spec['deck']['files'][n]['sha256'] for n in DECK_FILES},
            'delayed_families': N_FAMILIES,
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_inactive',
                                             'n_realizations', 'seed')},
            'budget_name': spec['budget_name'], 'of_record': spec['of_record'],
            'histories_active': meta['n_particles'] * meta['n_realizations'],
            'ifp_n_generation': B.IFP_N_GENERATION,
            'meshes': spec['meshes'], 'mesh_bin_order': CYL_FLAT_INDEX,
            'tallies': spec['tallies'], 'tally_memory': spec['tally_memory'],
            'score_semantics': spec['score_semantics'], 'units': EXPORT_UNITS,
            'normalization_basis': B.NORMALIZATION, 'orientation': EXPORT_ORIENTATION,
            'ifp': EXPORT_IFP,
            'volume_record': {k: volume[k] for k in ('path', 'sha256', 'npz', 'fueled_tau')},
            'derived': {
                'birth_fraction': 'rowsum(M0_total)/sum(M0_total) over dest (stationarity)',
                'bt_birth_fraction': 's^(i)_d = sum_{j,b} M_i^(j)[d,b] / sum(M), M_0 = '
                                     'nu-fission - sum_f delayed-nu-fission_f (clipped at 0), '
                                     'M_i = delayed-nu-fission family i',
                'bt_transfer_nu_fission': 'G^(t) = M^(t) diag(1/s^(t)) on columns with '
                                          's^(t) > 0, 0 elsewhere',
                'bt_column_status': C.STATUS_CODES,
                'bt_column_rel_error': 'sqrt(sum_d std^2)/sum_d mean of the nu-fission '
                                       'column (no covariance); -1 where nothing tallied',
                'decay_constant_per_s': 'decay-rate_i / delayed-nu-fission_i (tally decay, '
                                        'track length, same events)',
                'k_combined': 'statepoint k_combined (mean, std)',
                'bin_volume_cm3': 'the P1 volume record (geometric bin volume)',
                'salt_volume_cm3': 'the P1 volume record V11 (material 11)',
                'fueled_bins': 'V11 > 1e-9 V_bin (def. D2 amended)'},
            'born_type': born,
            'identities': ident,
            'statepoint_reader_cross_check': {
                'max_abs_diff': reader,
                'method': 'openmc.StatePoint tally mean/std_dev vs h5py results '
                          '(sum/n, sqrt((sum_sq/n - mean^2)/(n-1)))'},
            'statepoint_mapping_check': {
                'max_abs_diff': mapping,
                'method': 'flat OpenMC tally layout rebuilt from the re-read npz arrays with '
                          'explicit index formulas (first filter slowest)'},
            'round_trip': dict(rt, scope='serialization only: re-read files vs in-memory '
                                         'arrays'),
            'artifacts_sha256': digests,
            'tool': _tool_record_p2(),
            'code_snapshot_at_export': C.code_snapshot(),
        }
        if spec['tally_set'] == H_TALLY_SET:     # TASK-20261121-03 P1b: the opt-in only
            manifest['tally_set'] = H_TALLY_SET
            manifest['born_type_moment_arrays'] = BT_MOM_LAYOUT
            manifest['bt_moment_tallies'] = spec.get('bt_moment_tallies')
        if dvar is not None:
            manifest['deck_variant'] = dvar
            manifest['of_record'] = False
        _c3_label(manifest, spec_deck(spec))      # P12a: deck c3 (c2 manifests unchanged)
        if inj_rec is not None:           # TASK-20261207-02 E4a: opt-in keys only
            manifest['inject_tallies'] = dict(inj_rec, block_card=spec['inject_tallies']['card'],
                                              set=spec['inject_tallies']['set'],
                                              tally_set_wd=spec['inject_tallies']['tally_set_wd'])
            if spec.get('wd_deck') is not None:
                manifest['wd_deck'] = spec['wd_deck']
                manifest['of_record'] = False
        text = _dumps(manifest)
        if run.get('site') == 'necluster':
            text, _ident = _scrub_identity_text(text)
        finalize()
        P.write_atomic(out / MANIFEST, text)
    finally:
        cleanup()
    print(json.dumps({'export': _shown_path(out, necluster=run.get('site') == 'necluster'),
                      'k_combined': meta['k_combined'],
                      'identities_pass': ident['pass'], 'identities_max': ident['max']},
                     indent=1))
    return 0


# ------------------------------------------------- TASK-20261121-03 P1b: bank check

def _bank_of(sp_path: Path) -> np.ndarray:
    import h5py
    with h5py.File(sp_path, 'r') as f:
        _require('source_bank' in f, f'{sp_path}: no source_bank')
        return f['source_bank'][()]


def _rel_absmax(a, b) -> float:
    """max|a - b| / max|b|; 0 at 0/0, infinity at x/0 (identities' rel)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    den = float(np.max(np.abs(b))) if b.size else 0.0
    num = float(np.max(np.abs(a - b))) if a.size else 0.0
    return num / den if den else (0.0 if num == 0.0 else math.inf)


def export_comparison(new_dir: Path, ref_dir: Path, new_sp_sha: str, ref_sp_sha: str) -> dict:
    """Every array of the reference export against the rerun's (the P7b4 N2 class rule of card
    TASK-20261121-03 P3 R-2): means (every key but those ending '_std' and the std-derived
    STD_DERIVED) judged at max|rerun - ref| / max|ref| <= R2_RTOL; std arrays reported; a
    reference key missing from the rerun, or a shape or dtype-kind change, fails; keys only in
    the rerun are listed. Each export's manifest must name its run's statepoint sha256 and,
    where it lists one, its npz sha256."""
    rows = {}
    for lab, d, sha in (('rerun', new_dir, new_sp_sha), ('reference', ref_dir, ref_sp_sha)):
        man = _json_object(Path(d) / MANIFEST)
        _require(man is not None and man.get('kind') == KIND_EIGEN_EXPORT,
                 f'{d}: not an MSRE eigenvalue export (no manifest of kind {KIND_EIGEN_EXPORT!r})')
        _require(man.get('statepoint_sha256') == sha, f'{d}: the export is of the statepoint '
                 f'{man.get("statepoint_sha256")}, not {sha}')
        npz = Path(d) / EXPORT_NPZ
        got = P.sha256(npz)
        want = (man.get('artifacts_sha256') or {}).get(EXPORT_NPZ)
        _require(want is None or want == got, f'{npz}: sha256 {got} differs from its manifest')
        rows[lab] = {'dir': str(Path(d).resolve()),
                     'manifest_sha256': P.sha256(Path(d) / MANIFEST), 'npz_sha256': got,
                     'tally_set': man.get('tally_set', 'full')}
    judged, reported, failures = {}, {}, []
    with np.load(Path(new_dir) / EXPORT_NPZ) as zn, np.load(Path(ref_dir) / EXPORT_NPZ) as zr:
        new_keys, ref_keys = set(zn.files), set(zr.files)
        for k in sorted(ref_keys):
            r = zr[k]
            if k not in new_keys:
                failures.append(f'{k}: missing in the rerun')
                continue
            a = zn[k]
            if a.shape != r.shape or a.dtype.kind != r.dtype.kind:
                failures.append(f'{k}: shape/dtype {a.shape} {a.dtype} vs {r.shape} {r.dtype}')
                continue
            is_std = k.endswith('_std') or any(k.endswith(x) for x in STD_DERIVED)
            (reported if is_std else judged)[k] = _rel_absmax(a, r)
        only_new = sorted(new_keys - ref_keys)
    worst = max(judged.values(), default=0.0)
    return {'exports': rows, 'n_judged': len(judged), 'n_reported': len(reported),
            'judged_rel_absmax': judged, 'reported_rel_absmax': reported,
            'judged_max': worst, 'reported_max': max(reported.values(), default=None),
            'only_in_rerun': only_new, 'failures': failures, 'rtol': R2_RTOL,
            'pass': bool(not failures and worst <= R2_RTOL),
            'rule': ('every reference array: means (keys not ending _std, and not the '
                     f'std-derived {list(STD_DERIVED)}) max|rerun - reference| / max|reference| '
                     f'<= {R2_RTOL:g}; std arrays reported; a missing key or a shape/dtype change '
                     'fails (card TASK-20261121-03 P3 R-2, the P7b4 N2 class rule)')}


def cmd_eigen_bank_check(args) -> int:
    """TASK-20261121-03 P1b: a rerun seed against a reference run of that seed (by default the
    P3 run of record, statepoint pinned by P3_STATEPOINT_SHA256): final source banks byte-equal
    (dtype descr and bytes), k_combined, IFP beta_eff and Lambda_eff within R2_RTOL relative,
    with --reference-run-dir the geometry, materials and settings sha256, and with --exports
    every reference array (export_comparison). Exit 0 every evaluated check passes, 1 one
    fails (record written), 2 invalid input (a pin mismatch included)."""
    run_dir = Path(args.run_dir).resolve()
    info, spec, run, sp, sha = _load_eigen_run(run_dir)
    seed = int(spec['settings']['seed'])
    nec = _necluster_command(args)         # the necluster identity rule for the record
    pin = args.reference_sha256
    if pin is None:
        _require(seed in P3_STATEPOINT_SHA256, f'seed {seed}: no P3 statepoint pin (seeds '
                 f'{sorted(P3_STATEPOINT_SHA256)}); pass --reference-sha256')
        pin = P3_STATEPOINT_SHA256[seed]
        pin_source = f'P3_STATEPOINT_SHA256[{seed}] (the P3 run of record)'
    else:
        _require(re.fullmatch(r'[0-9a-f]{64}', pin) is not None,
                 f'--reference-sha256 {pin!r} is not a sha256')
        pin_source = '--reference-sha256'
    ref_sp = Path(args.reference_statepoint).resolve()
    _require(ref_sp.is_file(), f'{ref_sp}: missing')
    ref_sha = P.sha256(ref_sp)
    _require(ref_sha == pin, f'{ref_sp}: sha256 {ref_sha} is not the reference pin {pin}')
    _require(ref_sha != sha, 'the rerun and the reference are the same statepoint')
    out_path = Path(args.out_dir)          # refused early, created only after every refusal
    _require(not out_path.exists() or (out_path.is_dir() and not any(out_path.iterdir())),
             f'{out_path} exists and is not empty; outputs are append-only, choose a fresh '
             'directory')
    xa, xb = _bank_of(sp), _bank_of(ref_sp)
    _require(P.sha256(ref_sp) == pin, f'{ref_sp}: sha256 changed while it was read')
    bank = {'n_sites': [int(xa.shape[0]), int(xb.shape[0])],
            'descr_equal': bool(xa.dtype.descr == xb.dtype.descr and xa.dtype == xb.dtype),
            'bytes_equal': bool(xa.shape == xb.shape and xa.tobytes() == xb.tobytes()),
            'bytes_sha256': [hashlib.sha256(xa.tobytes()).hexdigest(),
                             hashlib.sha256(xb.tobytes()).hexdigest()]}
    bank['pass'] = bool(bank['descr_equal'] and bank['bytes_equal'])
    va, vb = C.statepoint_values(sp), C.statepoint_values(ref_sp)
    rels = {'k_combined': abs(va['k_combined'][0] / vb['k_combined'][0] - 1.0),
            'beta_eff': abs(va['beta_eff'] / vb['beta_eff'] - 1.0),
            'lambda_eff_s': abs(va['lambda_eff_s'] / vb['lambda_eff_s'] - 1.0)}
    values = {'rerun': {q: va[q] for q in ('k_combined', 'beta_eff', 'lambda_eff_s')},
              'reference': {q: vb[q] for q in ('k_combined', 'beta_eff', 'lambda_eff_s')},
              'relative_differences': rels, 'rtol': R2_RTOL,
              'pass': bool(all(v <= R2_RTOL for v in rels.values()))}
    inputs = None
    if args.reference_run_dir:
        rdir = Path(args.reference_run_dir).resolve()
        rinfo = _json_object(rdir / B.RUN_INFO) or {}
        _require(pin in (rinfo.get('statepoints_sha256') or {}).values(),
                 f'{rdir}: its run record does not name the reference pin {pin}')
        ri, ni = rinfo.get('inputs_sha256') or {}, info['inputs_sha256']
        same = {n: ri.get(n) is not None and ri.get(n) == ni.get(n)
                for n in ('geometry.xml', 'materials.xml', 'settings.xml')}
        inputs = {'reference_run_dir': str(rdir), 'equal': same,
                  'tallies_equal_reported': ri.get('tallies.xml') == ni.get('tallies.xml'),
                  'pass': all(same.values())}
    exports = None
    if args.exports:
        exports = export_comparison(Path(args.exports[0]), Path(args.exports[1]), sha, pin)
    checks = {'bank': bank['pass'], 'values': values['pass']}
    if inputs is not None:
        checks['inputs'] = inputs['pass']
    if exports is not None:
        checks['exports'] = exports['pass']
    out = _fresh_dir(out_path)            # every refusal (exit 2) has run: no empty out dir
    rec = {'kind': KIND_BANK_CHECK, 'task': H_TASK, 'phase': H_PHASE,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'generation_date': P.now(),
           'seed': seed,
           'rerun': {'run_dir': str(run_dir), 'statepoint_sha256': sha,
                     'tally_set': spec['tally_set'], 'budget_name': spec['budget_name'],
                     'build_name': spec.get('build_name', DEFAULT_BUILD),
                     'site': run.get('site'), 'site_label': run.get('site_label')},
           'reference': {'statepoint': str(ref_sp), 'statepoint_sha256': ref_sha,
                         'pin_source': pin_source},
           'bank': bank, 'values': values, 'inputs': inputs, 'exports': exports,
           'checks': checks, 'pass': bool(all(checks.values())),
           'rule': ('final source banks byte-equal (dtype descr and bytes); k_combined, IFP '
                    f'beta_eff and Lambda_eff within {R2_RTOL:g} relative (the P3 R2 rule); with '
                    '--reference-run-dir the geometry, materials and settings sha256 equal; with '
                    '--exports every reference array as export_comparison (card '
                    'TASK-20261121-03 P1b; P3 R-2, P2 N-M1)'),
           'tool': _tool_record_p2()}
    text = _dumps(rec)
    if nec:
        text, _ident = _scrub_identity_text(text)
    P.write_atomic(out / BANK_CHECK_JSON, text)
    man = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'kind': KIND_BANK_CHECK,
           'task': H_TASK, 'phase': H_PHASE, 'generation_date': P.now(),
           'results': {BANK_CHECK_JSON: P.sha256(out / BANK_CHECK_JSON)},
           'pass': rec['pass'], 'checks': checks}
    P.write_atomic(out / MANIFEST, _dumps(man))
    print(json.dumps({'bank_check': _shown_path(out, necluster=nec), 'checks': checks,
                      'pass': rec['pass']}, indent=1))
    return 0 if rec['pass'] else 1


# ------------------------------------------------------------------ analyze

def _view(arrays: dict, prefix: str) -> dict:
    """tools/tfm_b_p3 reads mesh A's unprefixed keys: a view of one mesh."""
    names = ('bt_nu_fission_mean', 'bt_nu_fission_std', 'bt_delayed_nu_fission_mean',
             'nu_fission_mom_mean', 'delayed_nu_fission_mom_mean')
    return {n: np.asarray(arrays[prefix + n]) for n in names}


def _export_arrays(ds, meshes) -> dict:
    out = {}
    for key in meshes:
        p = f'{key}_'
        for name in ('bt_nu_fission', 'bt_delayed_nu_fission', 'nu_fission_mom',
                     'delayed_nu_fission_mom'):
            out[f'{p}{name}_mean'] = ds.load(name, key)
        out[f'{p}bt_nu_fission_std'] = ds.load('bt_nu_fission', key, 'std')
        out[f'{p}fueled_bins'] = ds.load('fueled_bins', key, 'value')
    return out


def replica_record(ds, n_hist: int) -> dict:
    """Per replica: IFP parameters, the P3-convention parameters of every
    mesh and grouping (tools/tfm_b_p3.resolved_mesh unchanged), column
    statistics, delayed-born births per fueled bin, and the WP5 k_p (C2)."""
    import tfm_b_p3 as P3
    from msrnoise.tfm import build_operator, rapid_scalars
    k_comb = float(ds.load('k_combined', None))
    ifp = B.ifp_kinetics(float(ds.load('ifp_time_num', None)), float(ds.load('ifp_beta_num', None)),
                         float(ds.load('ifp_denom', None)), k_comb)
    fam = np.asarray(ds.load('ifp_beta_num_by_family', None), dtype=float)
    meshes = list(ds.meshes)
    arr = _export_arrays(ds, meshes)
    rec = {'seed': ds.seed, 'export': str(Path(ds.root).resolve()),
           'export_manifest_sha256': ds.manifest_sha256,
           'statepoint_sha256': ds.statepoint_sha256, 'k_combined': k_comb,
           'k_combined_std': float(ds.load('k_combined', None, 'std')),
           'lambda_IFP_s': ifp['lambda_s'], 'beta_IFP': ifp['beta'],
           'beta_IFP_by_family': (ifp['beta'] * fam / fam.sum()).tolist(),
           'ifp_family_fractions': (fam / fam.sum()).tolist(),
           'decay_constants_per_s': np.asarray(ds.load('decay_constant', None, 'value')).tolist(),
           'rho_combined': 1.0 - 1.0 / k_comb, 'resolved': {}, 'column_statistics': {},
           'delayed_born_births_per_fueled_bin': {}, 'budget': ds.provenance.get('budget'),
           'build_name': ds.manifest.get('build_name', DEFAULT_BUILD),
           'build': C.binary_values(ds.manifest.get('openmc_run_binary') or {}),
           'run_site': ds.manifest.get('run_site'),
           'run_site_label': ds.manifest.get('run_site_label')}
    for key in meshes:
        view = _view(arr, f'{key}_')
        rec['resolved'][key] = P3.resolved_mesh(view, 'A', rec['beta_IFP'], rec['lambda_IFP_s'],
                                                rec['beta_IFP_by_family'])
        prod, s, _ = P3.production_by_type(view, 'A')
        stats, _, _ = P3.column_statistics(view['bt_nu_fission_mean'],
                                           view['bt_nu_fission_std'], s, n_hist)
        rec['column_statistics'][key] = stats
        fu = np.asarray(arr[f'{key}_fueled_bins']) == 1
        dl = s[1:].sum(axis=0)[fu] * n_hist
        rec['delayed_born_births_per_fueled_bin'][key] = {
            'n_fueled': int(fu.sum()), 'min': float(dl.min()), 'median': float(np.median(dl)),
            'max': float(dl.max()), 'n_below_1': int(np.count_nonzero(dl < 1.0)),
            'definition': 'expected delayed-born births per fueled bin = sum_{i>=1} s^(i)_d x '
                          'n_particles x n_realizations'}
    op = build_operator(ds, 'C2', grouping='pooled', normalization='critical')
    w = rapid_scalars(op, ds, check=False)
    sc = w['scalars']
    rec['wp5_C2'] = {k: sc.get(k) for k in ('k', 'k_p', 'k_combined_ifp', 'beta_prompt_method',
                                            'beta_op', 'l_eff_s', 'k_d')}
    rec['wp5_C2']['identities_hold'] = {k: (v.get('holds') if isinstance(v, dict) else None)
                                        for k, v in w['identities'].items()}
    return rec


def _agg(recs, getter):
    return B.aggregate([getter(r) for r in recs])


Z_ONE_REPLICA = 'one replica: no standard error'


def _z(a: dict, b: dict) -> dict:
    """The two-sigma test of two replica aggregates (tfm_b.aggregate). Either side without a
    standard error (one replica: aggregate's se is None) is not evaluated, as _xb_z: z, z_abs,
    difference and sigma None, evaluated false and the reason (TASK-20261124-03 M3)."""
    if a.get('se') is None or b.get('se') is None:
        return {'difference': None, 'sigma': None, 'z': None, 'z_abs': None,
                'evaluated': False, 'reason': Z_ONE_REPLICA}
    t = B.two_sigma_test(a['mean'], b['mean'], a['se'], b['se'], k=R_Z_MAX)
    t['z_abs'] = abs(t['z']) if t['z'] is not None else None
    return t


def _same_host(run_a: dict, run_b: dict) -> dict:
    """PA6: both runs on one host, and equal runtime libraries (PA3; non-empty,
    every name, path, resolved path and sha256). necluster (no host name is
    recorded, HOST_NAME_POLICY): equal worker labels, the same env record
    (sha256) and, in each run, the run-time check that the env record was
    measured on that run's host; other sites (tnas, pre-P3a records): equal
    non-empty host.hostname and equal sites. Records the components, never a
    host name."""
    la, lb = (((r.get('runtime_libraries') or {}).get('libraries')) for r in (run_a, run_b))
    libs_eq = bool(isinstance(la, list) and la and la == lb)
    sites = [run_a.get('site'), run_b.get('site')]
    labels = [run_a.get('site_label'), run_b.get('site_label')]
    if sites == ['necluster', 'necluster']:
        ea, eb = (r.get('env_record') if isinstance(r.get('env_record'), dict) else {}
                  for r in (run_a, run_b))
        host_eq = bool(isinstance(labels[0], str) and labels[0] == labels[1]
                       and isinstance(ea.get('sha256'), str)
                       and ea.get('sha256') == eb.get('sha256')
                       and ea.get('host_equal') is True and eb.get('host_equal') is True)
        method = ('necluster: equal worker labels, the same env record (sha256) and in each run '
                  'the run-time check that the env record was measured on its host')
    else:
        ha, hb = ((r.get('host') or {}).get('hostname') for r in (run_a, run_b))
        host_eq = bool(sites[0] == sites[1] and isinstance(ha, str) and ha and ha == hb)
        method = 'equal sites and equal non-empty host.hostname'
    return {'host_equal': host_eq, 'host_method': method, 'runtime_libraries_equal': libs_eq,
            'n_runtime_libraries': [len(la) if isinstance(la, list) else None,
                                    len(lb) if isinstance(lb, list) else None],
            'sites': sites, 'site_labels': labels, 'pass': bool(host_eq and libs_eq),
            'rule': 'both runs on one host and equal runtime_libraries (ldd: name, path, '
                    'resolved path, sha256) (card addendum 2026-10-18 PA6; no host name recorded)'}


def neutrality_gate(run_a: Path, run_b: Path, replica_builds: list,
                    build_name: str | None = None) -> dict:
    """Card P3 R2 (MG4): run (a) with the full P2 tally set and (b) with the
    IFP tallies only (same deck, settings, seed and budget): final source banks
    bitwise equal; k_combined, IFP beta_eff and Lambda_eff within 1e-12
    relative. Both runs and every replica on one named build (build_name;
    default: run (a)'s spec's, absent p7b2) and, since P3a (PA6), both runs on
    one host (same_host: equal host.hostname and runtime libraries)."""
    import h5py
    rows, runs = {}, {}
    for lab, d in (('a', run_a), ('b', run_b)):
        info, spec, run, sp, sha = _load_eigen_run(Path(d).resolve())
        runs[lab] = run
        rows[lab] = {'run_dir': str(Path(d).resolve()), 'tally_set': spec['tally_set'],
                     'settings_sha256': spec['inputs_sha256']['settings.xml'],
                     'geometry_sha256': spec['inputs_sha256']['geometry.xml'],
                     'materials_sha256': spec['inputs_sha256']['materials.xml'],
                     'budget': spec['budget'], 'seed': spec['settings']['seed'],
                     'build_name': spec.get('build_name', DEFAULT_BUILD),
                     'build': C.binary_values(info['openmc_binary']), 'statepoint': str(sp),
                     'statepoint_sha256': sha, 'values': C.statepoint_values(sp),
                     'site': run.get('site'), 'site_label': run.get('site_label'),
                     'budget_name': spec['budget_name'], 'of_record': spec['of_record']}
    name = build_name if build_name is not None else rows['a']['build_name']
    want = NAMED_BUILDS.get(name)
    with h5py.File(rows['a']['statepoint'], 'r') as fa, h5py.File(rows['b']['statepoint'], 'r') as fb:
        xa, xb = fa['source_bank'][()], fb['source_bank'][()]
    bank = {'n_sites': [int(xa.shape[0]), int(xb.shape[0])],
            'descr_equal': bool(xa.dtype.descr == xb.dtype.descr and xa.dtype == xb.dtype),
            'bytes_equal': bool(xa.shape == xb.shape and xa.tobytes() == xb.tobytes())}
    va, vb = rows['a']['values'], rows['b']['values']
    rels = {'k_combined': abs(va['k_combined'][0] / vb['k_combined'][0] - 1.0),
            'beta_eff': abs(va['beta_eff'] / vb['beta_eff'] - 1.0),
            'lambda_eff_s': abs(va['lambda_eff_s'] / vb['lambda_eff_s'] - 1.0)}
    same = all(rows['a'][k] == rows['b'][k] for k in ('settings_sha256', 'geometry_sha256',
                                                      'materials_sha256', 'budget', 'seed'))
    host = _same_host(runs['a'], runs['b'])
    builds = [rows['a']['build'], rows['b']['build']]
    rb = [{'name': n, 'executable_sha256': b['executable_sha256'],
           'libopenmc_sha256': b['libopenmc_sha256'],
           'commit_printed': b['commit_hash_printed'], 'what': w}
          for n, b, w in [(rows[k]['build_name'], x, f'neutrality run ({k})')
                          for x, k in zip(builds, 'ab')]
          + [(x.get('build_name', DEFAULT_BUILD), C.binary_values(x['binary']), x['export'])
             for x in replica_builds]]
    ok_builds = want is not None and all(
        b['name'] == name and {'executable_sha256': b['executable_sha256'],
                               'libopenmc_sha256': b['libopenmc_sha256'],
                               'commit_hash_printed': b['commit_printed']} == want for b in rb)
    g = {'criterion': 'card P3 R2 (MG4): (a) full P2 tally set, (b) IFP tallies only, same deck, '
                      'settings, seed and budget; final source banks bitwise equal; k_combined, '
                      'IFP beta_eff and Lambda_eff within 1e-12 relative; every run on one named '
                      'build; both runs on one host (equal hostname and runtime libraries; card '
                      'addendum 2026-10-18 PA6)',
         'runs': {k: {kk: v for kk, v in r.items() if kk != 'values'} for k, r in rows.items()},
         'values': {k: {q: r['values'][q] for q in ('k_combined', 'beta_eff', 'lambda_eff_s')}
                    for k, r in rows.items()},
         'relative_differences': rels, 'rtol': R2_RTOL, 'bank': bank,
         'tally_sets': [rows['a']['tally_set'], rows['b']['tally_set']],
         'same_inputs_but_tallies': same, 'build_name': name, 'replica_builds': rb,
         'builds_of_record': ok_builds, 'same_host': host['pass'], 'same_host_detail': host,
         'reference_statepoint_sha256': rows['b']['statepoint_sha256'],
         'of_record': bool(rows['a']['budget_name'] == rows['b']['budget_name'] == 'neutrality'
                           and rows['a']['of_record'] and rows['b']['of_record'])}
    # TASK-20261121-03 P1b: the pair (full-bt, full) is the P2 N-M1 form of this rule
    h_pair = g['tally_sets'] == [H_TALLY_SET, 'full']
    if h_pair:
        g['criterion'] = g['criterion'].replace('(a) full P2 tally set, (b) IFP tallies only',
                                                f'(a) tally set {H_TALLY_SET}, (b) full (card '
                                                f'{H_TASK} P2 N-M1)')
        g['pair_kind'] = f'{H_TALLY_SET} vs full ({H_TASK} N-M1)'
    g['pass'] = bool(same and (g['tally_sets'] == ['full', 'ifp'] or h_pair)
                     and bank['descr_equal']
                     and bank['bytes_equal'] and all(v <= R2_RTOL for v in rels.values())
                     and ok_builds and host['pass'])
    return g


def _xb_z(mean, se, ref, sd_ref) -> dict:
    """z = |mean - ref| / sqrt(se^2 + sd_ref^2) (card addendum 2026-10-18, 4.3)."""
    if mean is None or se is None or ref is None or sd_ref is None:
        return {'z': None, 'difference': None, 'sigma': None}
    sig = math.sqrt(se ** 2 + sd_ref ** 2)
    diff = mean - ref
    return {'difference': diff, 'sigma': sig, 'z': abs(diff) / sig if sig > 0 else None}


def cross_build_checks(agg: dict, brec: dict, n_rep: int, p3_side: dict) -> tuple[dict, dict]:
    """XB1 (gated, Q25) and XB2 (reported) of card addendum 2026-10-18, 4.3:
    the replica means of k_combined, IFP beta_eff and Lambda_eff against P1
    I5 (P7b2 build, tnas; its sd), and k against P0 DT2 on c2 (X6) and each
    P2 pilot replica. se = replica sd (ddof 1) / sqrt(R); fewer than two
    replicas: not evaluated."""
    i5 = brec['I5']['values']
    k5, sd5 = i5['k_combined']
    se_k = agg['k_combined'].get('se')
    t = _xb_z(agg['k_combined'].get('mean'), se_k, k5, sd5)
    xb1 = dict(t, k_P3_mean=agg['k_combined'].get('mean'), se_P3=se_k, n_replicas=n_rep,
               k_I5=k5, sd_I5=sd5, limit=XB1_Z_STOP, consistent_at=XB1_Z_CONSISTENT,
               criterion='z = |kbar_P3 - k_I5| / sqrt(se_P3^2 + sd_I5^2), se_P3 = replica sd '
                         '(ddof 1)/sqrt(R), sd_I5 = I5 k_combined sd; z <= 2 consistent, 2 < z <= '
                         '3 recorded with a cause hypothesis, z > 3 false (a stop for the owner, '
                         'not a rerun with other seeds)',
               sides={'P3': p3_side,
                      'I5': {'build': dict((i5.get('pins') or {}).get('build', {}).get('got')
                                           or {}, name=DEFAULT_BUILD), 'sites': ['tnas']}})
    z = t['z']
    if z is None:
        xb1.update(evaluated=False, reading='not evaluated (fewer than two replicas or no '
                   'spread)')
        xb1['pass'] = None
    else:
        xb1['evaluated'] = True
        xb1['pass'] = bool(z <= XB1_Z_STOP)
        if z <= XB1_Z_CONSISTENT:
            xb1['reading'] = 'consistent'
        elif z <= XB1_Z_STOP:
            xb1['reading'] = (f'recorded (2 < z <= 3); cause hypotheses: statistics ({n_rep - 1} '
                              'degrees of freedom in se_P3, inter-cycle correlation in sd_I5), '
                              'build')
        else:
            xb1['reading'] = 'not consistent (z > 3): false, a stop for the owner'
    xb1['summary'] = f'z = {z}'
    sdf = i5.get('ifp_sd_first_order') or {}
    xb2 = {'reported': True, 'pass': None, 'definitions': 'the same z as XB1; values only',
           'beta_IFP_vs_I5': dict(_xb_z(agg['beta_IFP'].get('mean'), agg['beta_IFP'].get('se'),
                                        i5.get('beta_eff'), sdf.get('beta_eff')),
                                  ref=i5.get('beta_eff'), sd_ref=sdf.get('beta_eff'),
                                  sd_ref_note='I5 first-order sd'),
           'lambda_IFP_vs_I5': dict(_xb_z(agg['lambda_IFP_s'].get('mean'),
                                          agg['lambda_IFP_s'].get('se'),
                                          i5.get('lambda_eff_s'), sdf.get('lambda_eff_s')),
                                    ref=i5.get('lambda_eff_s'), sd_ref=sdf.get('lambda_eff_s'),
                                    sd_ref_note='I5 first-order sd'),
           'k_vs_X6': dict(_xb_z(agg['k_combined'].get('mean'), se_k, X6_K, X6_K_SD),
                           ref=X6_K, sd_ref=X6_K_SD, source=X6_SOURCE),
           'k_vs_P2_pilot': {str(seed): dict(_xb_z(agg['k_combined'].get('mean'), se_k,
                                                   v['k_combined'][0], v['k_combined'][1]),
                                             ref=v['k_combined'][0], sd_ref=v['k_combined'][1],
                                             manifest_sha256=v['manifest_sha256'])
                             for seed, v in P2_PILOT_K.items()},
           'P2_pilot_source': P2_PILOT_SOURCE}
    return xb1, xb2


def analysis_markdown(recs, agg, gates) -> str:
    L = ['# TFM-MSRE eigenvalue analysis (tools/tfm_msre.py eigen analyze)', '',
         '| seed | k_comb | beta_IFP | beta C2 pooled | beta C1 pooled | Lambda_IFP [s] | '
         'Lambda C2 pooled [s] | Lambda C1 pooled [s] | k C2 | k_p C2 (WP5) |',
         '|' + '---|' * 10]
    for r in recs:
        c2, c1 = r['resolved']['C2']['pooled'], r['resolved']['C1']['pooled']
        L.append(f'| {r["seed"]} | {r["k_combined"]:.6f} | {r["beta_IFP"]:.6f} | '
                 f'{c2["beta"]:.6f} | {c1["beta"]:.6f} | {r["lambda_IFP_s"]:.5e} | '
                 f'{c2["lambda_s"]:.5e} | {c1["lambda_s"]:.5e} | {c2["k"]:.6f} | '
                 f'{r["wp5_C2"]["k_p"]:.6f} |')
    L += ['', '| gate | value | reading |', '|---|---|---|']
    for k in ('R2_neutrality', 'R3_beta', 'R4_lambda', 'R4_refinement', 'R5_k', 'R6_prompt_k',
              'XB1_k_vs_I5'):
        g = gates[k]
        L.append(f'| {k} | {g.get("summary", "")} | {g.get("reading", g.get("pass"))} |')
    return '\n'.join(L) + '\n'


def cmd_eigen_analyze(args) -> int:
    from msrnoise import tfm
    out = _fresh_dir(args.out_dir, create=False)   # made only once nothing is refused
    dss = [tfm.open_artifact(e, compare_h5=False) for e in args.exports]
    for d in dss:
        _require(d.key == ('TFM-MSRE P2', KIND_EIGEN_EXPORT, ARTIFACT_SCHEMA_VERSION),
                 f'{d.root}: producer {d.key} is not the MSRE eigenvalue export')
    rset = tfm.check_replicas(dss)
    dvar = analyze_variant(dss, args)     # P11a: None for c2 replicas
    label = analyze_deck(dss, args)       # P12a: 'c2', 'c3' or the variant's id
    c3_in = c3_analyze_inputs(args) if label == 'c3' else None   # refused before any work
    # PA6: every replica (and below both neutrality runs) of one named build
    rbuilds = {(d.manifest.get('build_name', DEFAULT_BUILD),
                tuple(sorted(C.binary_values(d.manifest.get('openmc_run_binary') or {}).items())))
               for d in dss}
    _require(len(rbuilds) == 1, f'the replicas are of more than one build: {sorted(rbuilds)}')
    build_name, values = next(iter(rbuilds))
    _require(build_name in NAMED_BUILDS and dict(values) == NAMED_BUILDS[build_name],
             f'the replicas name the build {build_name!r} with {dict(values)}, not a named build')
    # the gate record's build (PA6): necluster has no build record (a
    # --build-record beside it is refused); p7b2 the P7b2 build record
    pins = C.resolve_build_pins(build_name, args.build_record
                                if build_name == C.NECLUSTER_BUILD_NAME
                                else (args.build_record or str(BUILD_RECORD)))
    _require({k: pins[k] for k in C.BUILD_KEYS} == NAMED_BUILDS[build_name],
             f'the build {build_name!r} pins differ from the named build: not the build of record')
    recs = []
    for d in dss:
        b = d.provenance['budget']
        recs.append(replica_record(d, int(b['n_particles']) * int(b['n_realizations'])))
    order = np.argsort([r['seed'] for r in recs])
    recs = [recs[i] for i in order]
    dss = [dss[i] for i in order]
    agg = {'k_combined': _agg(recs, lambda r: r['k_combined']),
           'beta_IFP': _agg(recs, lambda r: r['beta_IFP']),
           'lambda_IFP_s': _agg(recs, lambda r: r['lambda_IFP_s']),
           'k_p_C2': _agg(recs, lambda r: r['wp5_C2']['k_p']),
           'beta_IFP_by_family': [_agg(recs, lambda r, i=i: r['beta_IFP_by_family'][i])
                                  for i in range(N_FAMILIES)], 'resolved': {}}
    for key in ('C2', 'C1'):
        agg['resolved'][key] = {}
        for g in ('pooled', 'family', 'blind'):
            agg['resolved'][key][g] = {
                q: _agg(recs, lambda r, q=q: r['resolved'][key][g][q])
                for q in ('beta', 'lambda_s', 'k', 'k_over_sum_production_minus_1',
                          'importance_ratio_delayed_over_prompt')}
            agg['resolved'][key][g]['beta_by_family'] = [
                _agg(recs, lambda r, i=i: r['resolved'][key][g]['beta_by_family'][i])
                for i in range(N_FAMILIES)]
    c2, c1 = agg['resolved']['C2']['pooled'], agg['resolved']['C1']['pooled']
    gates = {}
    if args.neutrality:
        gates['R2_neutrality'] = neutrality_gate(
            Path(args.neutrality[0]), Path(args.neutrality[1]),
            [{'binary': d.manifest['openmc_run_binary'], 'export': str(d.root),
              'build_name': d.manifest.get('build_name', DEFAULT_BUILD)} for d in dss])
        for lab, r in (gates['R2_neutrality'].get('runs') or {}).items():
            # PA6: both neutrality runs of the replicas' named build, else refused
            _require(r.get('build_name') == build_name
                     and r.get('build') == NAMED_BUILDS[build_name],
                     f'neutrality run ({lab}) {r.get("run_dir")} is of the build '
                     f'{r.get("build_name")!r} {r.get("build")}, not the replicas\' {build_name!r}')
        gates['R2_neutrality']['summary'] = gates['R2_neutrality']['relative_differences']
    else:
        gates['R2_neutrality'] = {'evaluated': False, 'pass': None,
                                  'reading': 'not evaluated (no --neutrality pair)'}
    t3 = _z(c2['beta'], agg['beta_IFP'])
    gates['R3_beta'] = dict(t3, mesh='C2', grouping='pooled',
                            criterion='z = |beta_TFM - beta_IFP| / sqrt(se_TFM^2 + se_IFP^2) <= 2 '
                                      '(replica means, se = sd/sqrt(R)); C2 pooled',
                            C1_reported=_z(c1['beta'], agg['beta_IFP']),
                            summary=f'z = {t3["z_abs"]}')
    gates['R3_beta']['pass'] = (None if t3.get('evaluated') is False else
                                bool(t3['z_abs'] is not None and t3['z_abs'] <= R_Z_MAX))
    t4 = _z(c2['lambda_s'], agg['lambda_IFP_s'])
    gates['R4_lambda'] = dict(t4, mesh='C2', grouping='pooled', summary=f'z = {t4["z_abs"]}',
                              criterion='z = |Lambda_TFM(C2) - Lambda_IFP| / sqrt(se^2 + se^2) '
                                        '<= 2 (replica means)')
    gates['R4_lambda']['pass'] = (None if t4.get('evaluated') is False else
                                  bool(t4['z_abs'] is not None and t4['z_abs'] <= R_Z_MAX))
    ref = abs(c2['lambda_s']['mean'] / c1['lambda_s']['mean'] - 1.0)
    gates['R4_refinement'] = {'value': ref, 'limit': R4_REFINEMENT_MAX, 'summary': ref,
                              'criterion': '|Lambda_TFM(C2)/Lambda_TFM(C1) - 1| <= 1 % (replica '
                                           'means, pooled); above: C2 not converged, stop for '
                                           'the owner (option: a sensitivity mesh C3)',
                              'pass': bool(ref <= R4_REFINEMENT_MAX)}
    t5 = _z(c2['k'], agg['k_combined'])
    gates['R5_k'] = dict(t5, reported=True, summary=f'z = {t5["z_abs"]}',
                         k_over_sum_M_minus_1=c2['k_over_sum_production_minus_1'],
                         criterion='k_TFM(C2) Perron root vs k_combined, z on replica means '
                                   '(reported)')
    gates['R5_k']['pass'] = None
    base = None
    sites = []      # the replicas' site labels (None: an export before P3a records none)
    for d in dss:
        lab = d.manifest.get('run_site_label')
        lab = d.manifest.get('run_site') if lab is None else lab
        if lab not in sites:
            sites.append(lab)
    tfm_side = {'build': dict(NAMED_BUILDS[build_name], name=build_name), 'sites': sites}
    if dvar is not None:
        base, gates['R6_prompt_k'], gates['XB1_k_vs_I5'], gates['XB2_reported'] = \
            variant_baseline_gates(args, dvar, agg, len(recs), tfm_side)
    elif label == 'c3':                   # P12a: Sa's salt-baseline (Q66) and the c3 I6 record
        base, gates['R6_prompt_k'], gates['XB1_k_vs_I5'], gates['XB2_reported'] = \
            c3_baseline_gates(c3_in, agg, len(recs), tfm_side, build_name)
    elif args.baseline_record:
        p = Path(args.baseline_record)
        _require(P.sha256(p) == BASELINE_SHA256, f'{p} is not the P1 baseline record of record')
        brec = json.loads(p.read_text())
        kp_i6, sd_i6 = brec['I6']['k_p']
        base = {'path': _rel(p), 'sha256': BASELINE_SHA256}
        kp = agg['k_p_C2']
        se = kp['se'] if kp.get('se') is not None else 0.0
        sd_comb = math.hypot(se, sd_i6)
        diff = kp['mean'] - kp_i6
        bound = max(R6_SD_FACTOR * sd_comb, R6_FLOOR)
        i6_build = ((brec['I6'].get('values') or {}).get('pins') or {}).get('build', {}).get('got')
        gates['R6_prompt_k'] = {'k_p_TFM_C2_mean': kp['mean'], 'k_p_TFM_C2_se': se,
                                'k_p_I6': kp_i6, 'k_p_I6_sd': sd_i6, 'difference': diff,
                                'sd_comb': sd_comb, 'bound': bound, 'summary': diff,
                                'reading': 'consistent' if abs(diff) <= bound else
                                'not consistent (a register entry in P4: prompt-k)',
                                'criterion': '|k_p,TFM - k_p,I6| <= max(3 sd_comb, 3e-4), sd_comb '
                                             '= sqrt(se_TFM^2 + sd_I6^2) (reported)',
                                'sides': {'TFM': tfm_side,
                                          'I6': {'build': dict(i6_build or {}, name=DEFAULT_BUILD),
                                                 'sites': ['tnas']}},
                                'cross_build': build_name != DEFAULT_BUILD,
                                'pass': None}
        gates['XB1_k_vs_I5'], gates['XB2_reported'] = cross_build_checks(agg, brec, len(recs),
                                                                          tfm_side)
    else:
        gates['R6_prompt_k'] = {'evaluated': False, 'pass': None, 'sides': {'TFM': tfm_side},
                                'reading': 'not evaluated (no --baseline-record)'}
        gates['XB1_k_vs_I5'] = {'evaluated': False, 'pass': None, 'summary': None,
                                'reading': 'not evaluated (no --baseline-record)'}
        gates['XB2_reported'] = {'evaluated': False, 'pass': None, 'reported': True}
    gates['R7_reported'] = {
        'family_beta_C2_pooled_vs_IFP': [
            {'family': i + 1, 'TFM_mean': c2['beta_by_family'][i]['mean'],
             'IFP_mean': agg['beta_IFP_by_family'][i]['mean']} for i in range(N_FAMILIES)],
        'importance_ratio_delayed_over_prompt': {k: agg['resolved'][k]['pooled'][
            'importance_ratio_delayed_over_prompt'] for k in ('C2', 'C1')},
        'column_statistics': {str(r['seed']): r['column_statistics'] for r in recs},
        'delayed_born_births_per_fueled_bin': {str(r['seed']): r['delayed_born_births_per_fueled_bin']
                                               for r in recs}}
    summary = {'R2_neutrality': gates['R2_neutrality'].get('pass'),
               'R3_beta': gates['R3_beta']['pass'], 'R4_lambda': gates['R4_lambda']['pass'],
               'R4_refinement': gates['R4_refinement']['pass'], 'R5_k': None,
               'R6_prompt_k': None, 'XB1_k_vs_I5': gates['XB1_k_vs_I5']['pass']}
    gates['summary'] = summary
    budgets = [r['budget'] for r in recs]
    if {d.manifest.get('budget_name') for d in dss} == {H_BUDGET, H60_BUDGET}:
        # TASK-20261127-01 P4: production-h seeds 1..20 plus production-h-60 seeds 21..60
        # (dss and recs share the seed order), each of record, and the N-M1 pair
        split = {b: sorted(r['seed'] for d, r in zip(dss, recs)
                           if d.manifest.get('budget_name') == b) for b in H_RULE_BUDGETS}
        of_record = bool(all(d.manifest.get('of_record') for d in dss)
                         and split[H_BUDGET] == list(H_SEEDS)
                         and split[H60_BUDGET] == list(H60_SEEDS)
                         and gates['R2_neutrality'].get('of_record') is True
                         and gates['R2_neutrality'].get('tally_sets') == [H_TALLY_SET, 'full']
                         and gates['XB1_k_vs_I5'].get('evaluated') is True)
    elif {d.manifest.get('budget_name') for d in dss} == {H_BUDGET}:
        # TASK-20261121-03 P1b: seeds 1..20 of production-h (full-bt) and the N-M1 pair
        of_record = bool(all(d.manifest.get('of_record') for d in dss)
                         and sorted(r['seed'] for r in recs) == list(H_SEEDS)
                         and gates['R2_neutrality'].get('of_record') is True
                         and gates['R2_neutrality'].get('tally_sets') == [H_TALLY_SET, 'full']
                         and gates['XB1_k_vs_I5'].get('evaluated') is True)
    else:
        of_record = bool(all(d.manifest.get('budget_name') == 'production'
                             and d.manifest.get('of_record') for d in dss)
                         and sorted(r['seed'] for r in recs) == list(PRODUCTION_SEEDS)
                         and (gates['R2_neutrality'].get('of_record') is True)
                         and gates['XB1_k_vs_I5'].get('evaluated') is True)
    if label == 'c3':                     # P12a: c2's rule per budget and every R1-R8 condition
        of_record = c3_of_record(of_record, gates)
    analysis = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE_GATES,
                'task': TASK, 'kind': 'msre analysis', 'generation_date': P.now(),
                'exports': [{'dir': r['export'], 'seed': r['seed'],
                             'manifest_sha256': r['export_manifest_sha256'],
                             'statepoint_sha256': r['statepoint_sha256']} for r in recs],
                'gate_mesh': 'C2', 'primary_grouping': 'pooled', 'build_name': build_name,
                'replicas': recs,
                'aggregates': agg, 'gates_summary': summary, 'budgets': budgets,
                'replica_set_check': rset.to_dict(),
                'definitions': {
                    'resolved': 'tools/tfm_b_p3.resolved_mesh (grouped_operator, '
                                'resolved_parameters, production_by_type, moment_rows: rows from '
                                'M_nu_mom and M_del_mom) on each mesh, imported unchanged',
                    'beta_IFP': 'ifp-beta-numerator / ifp-denominator',
                    'lambda_IFP_s': 'ifp-time-numerator / (ifp-denominator x k_combined)',
                    'k_p': 'msrnoise.tfm.rapid_scalars on the C2 pooled critical operator',
                    'statistics': 'replica mean; sd ddof 1; se = sd/sqrt(R)'},
                'of_record': of_record, 'tool': _tool_record_p2()}
    if dvar is not None:
        analysis['deck_variant'] = dvar
        analysis['of_record'] = of_record = False
    if label == 'c3':
        analysis.update(c3_spec_entry())
        analysis['of_record_rule'] = C3_OF_RECORD_RULE
    files = {'gates.json': _dumps(gates), 'analysis.json': _dumps(analysis),
             'analysis.md': analysis_markdown(recs, agg, gates)}
    necluster_out = build_name == C.NECLUSTER_BUILD_NAME or any(
        (d.manifest or {}).get('run_site') == 'necluster' for d in dss)
    if necluster_out:
        files = {n: _scrub_identity_text(text)[0] for n, text in files.items()}
    (_fresh_dir(out) / 'analysis').mkdir()
    for n, text in files.items():
        P.write_atomic(out / 'analysis' / n, text)
    man = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'kind': KIND_GATES,
           'phase': PHASE_GATES, 'task': TASK, 'generation_date': P.now(),
           'results': {n: P.sha256(out / 'analysis' / n) for n in GATES_FILES},
           'gate_summary': summary, 'of_record': of_record,
           'inputs': {'exports': {str(Path(d.root).resolve()): d.manifest_sha256 for d in dss},
                      'neutrality': None if not args.neutrality else
                      [str(Path(x).resolve()) for x in args.neutrality],
                      'baseline_record': base},
           'build': {'name': build_name, 'executable_sha256': pins['executable_sha256'],
                     'libopenmc_sha256': pins['libopenmc_sha256'],
                     'commit_printed': pins['commit_hash_printed']},
           'build_record': pins['build_record'], 'tool': _tool_record_p2()}
    if dvar is not None:
        man['deck_variant'] = dvar
        man['inputs']['xb1_baseline'] = base
    if label == 'c3':
        man.update(c3_spec_entry())
        man['deck_files_sha256'] = dict(DECK_PINS['c3'])
        man['inputs']['xb1_baseline'] = (base or {}).get('xb1_baseline')
        man['inputs']['baseline_record'] = (base or {}).get('baseline_record')
    man_text = _dumps(man)
    if necluster_out:
        man_text, _ident = _scrub_identity_text(man_text)
    P.write_atomic(out / MANIFEST, man_text)
    print(json.dumps({'gate_summary': summary, 'of_record': of_record,
                      'gate_record': _shown_path(out / MANIFEST, necluster=necluster_out),
                      'sha256': P.sha256(out / MANIFEST)}, indent=1))
    return 0


# ================================================================ P7a: delayed-born columns
#
# Card TASK-20261012-04, P7 addendum 2026-10-22 (P7a; owner 2026-10-22, pre-results: Q30-Q37
# "Accept all defaults"): transfer columns of the delayed-born neutrons of every fueled C2 bin
# from fixed-source runs whose t = 0 source is uniform in the salt of each bin, on the cluster
# build of record (D1 as amended; Q28).
#   banks    BK1-BK3 (a worker under a lease): the sites with delayed_group >= 1 of the five P3
#            final banks, read in place (never moved, rewritten or deleted) after their sha256
#            equal the pins of owl's run records -> bank_energies.npz, bank_energies.json (last)
#   generate (owl) a run directory: 298 terms (one per fueled C2 bin, material 11) and 40
#            (material 32, the basket bins), CylindricalIndependent (r PowerLaw n = 1, phi
#            Uniform(0, 2 pi), z Uniform, the bin's C2 edges), strength 1/298 per bin split
#            V11 : phi_32 V32, rejection resample, source_rejection_fraction 1e-5 (Q31), energy
#            Discrete over the pooled bank energies (p = w / sum w), isotropic, t = 0; fixed
#            source, create_fission_neutrons false, the opt-in line; tallies on C2 and C1 with
#            the collision estimator; SC1 and SC2 -> msre_dc_spec.json (last)
#   run      (a worker) as eigen run (named build, site, runtime libraries, preflight, data
#            files) with the cap gate of CP2 (projection from the smoke's log: histories /
#            active rate + initialization time)
#   export   the D10 kernel tfm_msre_delayed_columns.npz + manifest.json (last): per source
#            neutron means and sds, source shares and histories per born bin, DC1-DC4
#            (recorded; exit 1 on a DC1, DC2 or DC4 failure), DC3 per seed with its failing set
#   merge    DC3 (addendum 3.4): seed<s>m from the original and its rerun (seed s + 10, the
#            failing bins only), per-birth values of each run kept; DC1-DC4 again
#   compare  (owl) DC6a: production per delayed-born birth of the eigen pooled columns (five P3
#            exports) against the kernels' per-birth column totals, on bins with H_b >= 200;
#            the eigen denominator is the births per source neutron (owner 2026-10-22, after
#            the results), the preregistered sum_M x births recorded beside it as 'original'

PHASE_P7 = 'TFM-MSRE P7'
KIND_BANKS = 'msre delayed-born bank record'
KIND_DC_SPEC = 'msre delayed-column run spec'
KIND_DC_RUN = 'msre delayed-column run record'
KIND_DC_EXPORT = 'ce delayed-column kernel'          # card def. D10
KIND_DC_COMPARE = 'msre delayed-column comparison'
BANK_NPZ, BANK_JSON = 'bank_energies.npz', 'bank_energies.json'
DC_SPEC_JSON, DC_RUN_JSON = 'msre_dc_spec.json', 'msre_dc_run.json'
DC_NPZ = 'tfm_msre_delayed_columns.npz'
DC6_JSON = 'dc6a.json'
# U6: the P3 replica state points (statepoint.150.h5 of seeds 1-5), sha256 as owl's run records
# 00runs/msre-p3-r1-runs/seed<k>/run_info.json and the run tree's SHA256SUMS (9d5d2ba7...) hold
P3_STATEPOINT_SHA256 = {
    1: 'a26bffc1bc4a9f033a2a60ded999414b844fc757d847da53a53f897cf2366f4a',
    2: '399e3a89804dec03d2a316cdd2e4ee575e580d40f4103f25ac245e53a50a067f',
    3: '3c7e37899d8ae22abc25d070e9951777070ac65915c9be2f10bc38bcc01e8e30',
    4: 'bbf01a949086811fd5f9b543c1d219c8860443dbbf2c70a592c26d86f851ef41',
    5: 'f437715245a535982810a871f195b6ea382f3dc3bd63f0af72a13f436d729332'}
P3_BANK_SITES = 100000                 # BK1: 1e5 sites per final bank (P3 production budget)
BK3_MIN_SITES = 2000                   # BK3 (the P7 text's premise): pooled delayed-born sites
DC_SEEDS = (801, 802)                  # card P7
DC_SMOKE_SEED = 899                    # addendum 3.7 (not of record)
DC_RERUN_SEED_OFFSET = 10              # addendum 3.4: the DC3 rerun of seed s is seed s + 10
DC_BUDGETS = {'production': {'particles': 100000, 'batches': 100},     # card P7
              'smoke': {'particles': 10000, 'batches': 10}}            # addendum 3.7
DC_RERUN_FACTOR, DC_RERUN_BATCHES = 4, 100                             # addendum 3.4
DC_SOURCE_MESH = 'C2'
DC_SOURCE_REJECTION_FRACTION = 1e-5    # Q31 (U4, U5); OpenMC's default 0.05 would be fatal
DC_REJECTION_STRATEGY = 'resample'     # recorded; U4: an independent source resamples anyway
DC_N_SOURCE_BINS, DC_N_BASKET_BINS = 298, 40     # U3 (checked against the volume record)
DC_IDENTITY_RTOL = 1e-12               # DC2 (as E3 (a), (b)); addendum 3.4, 3.5
DC3_REL_SE_MAX = 0.03                  # DC3: relative se of each C2 column total, per seed
DC4_CS_RTOL = 1e-10                    # DC4 as amended (addendum 3.5, Q32)
DC6_H_MIN = 200.0                      # DC6a: eigen delayed-born histories per bin (U8)
DC6_HIST_PER_REPLICA = 1e7             # U8: 1e7 active histories per P3 replica
SC1_STRENGTH_SUM_RTOL = 1e-13          # SC1
SC1_SPLIT_RTOL = 1e-14                 # SC1: basket split V11 : phi_32 V32
CP1_LIMIT_S = 2 * 3600.0               # CP1: P_seed <= 2 h
CP2_FACTOR, CP2_MAX_S = 1.25, 2.5 * 3600.0     # CP2: C = min(1.25 P_seed, 2.5 h)
CP3_LIMIT_S = 8 * 3600.0               # CP3: 8 worker-hours (reported by the driver)
DC_ORIGIN = (0.0, 0.0, 0.0)
DC_MESH_TALLIES = {   # suffix: (tally id offset, filters, scores); collision estimator for all
    'dc_plain': (11, ('MeshBorn', 'Mesh'), ('nu-fission', 'prompt-nu-fission', 'absorption')),
    'dc_del': (12, ('MeshBorn', 'Mesh', 'DelayedGroup'), ('delayed-nu-fission',)),
    'dc_mom': (13, ('MeshBorn', 'Mesh', 'LifetimeMoment'),
               ('nu-fission', 'prompt-nu-fission', 'absorption')),
    'dc_del_mom': (14, ('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                   ('delayed-nu-fission',)),
    'dc_col': (15, ('MeshBorn',), ('nu-fission',))}
DC_GLOBAL_TALLY_ID = 20
# per tally suffix: exported stem per score, OpenMC filter axes (first slowest) -> exported axes
DC_EXPORT = {
    'dc_plain': ({'nu-fission': 'nu_fission', 'prompt-nu-fission': 'prompt_nu_fission',
                  'absorption': 'absorption'}, ('b', 'd'), ('d', 'b')),
    'dc_del': ({'delayed-nu-fission': 'delayed_nu_fission'}, ('b', 'd', 'f'), ('d', 'b', 'f')),
    'dc_mom': ({'nu-fission': 'nu_fission_mom', 'prompt-nu-fission': 'prompt_nu_fission_mom',
                'absorption': 'absorption_mom'}, ('b', 'd', 'm'), ('m', 'd', 'b')),
    'dc_del_mom': ({'delayed-nu-fission': 'delayed_nu_fission_mom'}, ('b', 'd', 'f', 'm'),
                   ('m', 'd', 'b', 'f')),
    'dc_col': ({'nu-fission': 'column_nu_fission'}, ('b',), ('b',))}
DC_GLOBAL_EXPORT = {'dc_glob': ({'nu-fission': 'nu_fission_global'}, (), ())}
DC_STEM_AXES = {'nu_fission': ('d', 'b'), 'prompt_nu_fission': ('d', 'b'),
                'absorption': ('d', 'b'), 'delayed_nu_fission': ('d', 'b', 'f'),
                'nu_fission_mom': ('m', 'd', 'b'), 'prompt_nu_fission_mom': ('m', 'd', 'b'),
                'absorption_mom': ('m', 'd', 'b'), 'delayed_nu_fission_mom': ('m', 'd', 'b', 'f'),
                'column_nu_fission': ('b',)}
DC_PLAIN_OF_MOMENT = (('nu_fission_mom', 'nu_fission'),
                      ('prompt_nu_fission_mom', 'prompt_nu_fission'),
                      ('absorption_mom', 'absorption'),
                      ('delayed_nu_fission_mom', 'delayed_nu_fission'))
# copies of the strings msrnoise.tfm.readers registers for this producer (D10)
DC_NORMALIZATION = (
    'per source particle of the fixed-source run (t = 0 sites uniform in the salt of each '
    'source bin of mesh C2, strength source_share per bin, energies the delayed-born sites of '
    'the P3 final banks): M[d, b] is joint over the birth bin b and the destination bin d; the '
    'per-birth column of b is M[:, b] / source_share[b]')
DC_ORIENTATION = {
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
DC_UNITS = {
    'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
    'nu_fission, prompt_nu_fission, delayed_nu_fission, column_nu_fission':
        'neutrons produced per source neutron',
    'absorption': 'absorptions per source neutron',
    'source_share': 'fraction of the source strength (sum 1 over the source bins)',
    'born_histories': 'source histories born in the bin (source_share x histories)',
    'bin_volume_cm3': 'cm^3', 'salt_volume_cm3': 'cm^3', 'salt_eq_volume_cm3': 'cm^3',
    'mesh coordinates': 'cm',
}
DC_SRF_REASON = (
    "Q31 (owner 2026-10-22, pre-results): with equal strength per bin and the material "
    "rejection a sample takes 26.4 position trials on average, so OpenMC's accepted/rejected "
    "ratio is about 0.0394, below its default source_rejection_fraction 0.05, which is fatal "
    "(src/source.cpp:187-201 at 407ddfefc); 1e-5 keeps the sampled law, and the per-sample "
    "limit of 1e6 rejections stays the guard against a term without salt (addendum U4, U5)")
DC_SETTINGS_NOTE = ("the deck's settings.xml with run_mode fixed source, particles, batches, "
                    "seed, create_fission_neutrons false and source_rejection_fraction; "
                    "inactive and the deck's source removed; temperature_* and "
                    "resonance_scattering kept (the TRIGA CE fixed-source precedent, "
                    "tools/tfm_c.py ce_fs_generate); the 338 source terms appended; then the "
                    'opt-in line (one-element rule)')


def _canon_sha(arr) -> str:
    """sha256 of an array's little-endian bytes (C order)."""
    a = np.ascontiguousarray(np.asarray(arr))
    a = a.astype(a.dtype.newbyteorder('<'), copy=False)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _tree_record(args) -> dict:
    """The code that runs (addendum 2: a git archive of the committed P7a code):
    the commit and archive sha256 as passed, and where msrnoise is imported from
    (it must lie under this tool's tree)."""
    import msrnoise
    mf = Path(msrnoise.__file__).resolve()
    under = str(mf).startswith(str((ROOT / 'src').resolve()) + os.sep)
    return {'commit': getattr(args, 'tree_commit', None),
            'archive_sha256': getattr(args, 'tree_archive_sha256', None),
            'tool_root': str(ROOT), 'msrnoise_file': str(mf), 'msrnoise_under_tree': under}


def _dc_site(args, *, local_ok: bool) -> dict:
    """--site necluster (--worker-index, --env-record; the identity scrub) or
    tnas (the eigen run's profiles), or for banks/export also local (tests and
    owl; no preflight, not of record)."""
    if getattr(args, 'site', None) == 'local':
        _require(local_ok, '--site local is for banks and export only')
        _require(not getattr(args, 'packed', False), '--packed belongs to --site necluster (TASK-20261124-01 P1)')
        _require(args.worker_index is None and args.env_record is None
                 and args.site_config_sha256 is None,
                 '--worker-index, --env-record and --site-config-sha256 belong to --site '
                 'necluster')
        return {'site': 'local', 'site_label': 'local', 'worker_index': None, 'env_record': None}
    return _site_record(args)


# ------------------------------------------------------------------ banks (BK1-BK3)

def read_p3_bank(sp_path: Path, pin: str) -> dict:
    """BK1: one P3 final bank, read in place (h5py read-only) only after the
    file's sha256 equals the pin; source_present = 1, the opt-in attribute = 1
    and its sites. The sha256 is taken again after the read."""
    import h5py
    sp_path = Path(sp_path)
    _require(sp_path.is_file(), f'{sp_path}: missing (the P3 final bank of record is the only '
             'copy: a stop for the owner)')
    sha = P.sha256(sp_path)
    _require(sha == pin, f'{sp_path}: sha256 {sha} is not the pin {pin} (a stop for the owner)')
    with h5py.File(sp_path, 'r') as f:
        def attr(name):
            return int(np.asarray(f.attrs[name]).item()) if name in f.attrs else None
        sp_present, sbi = attr('source_present'), attr(C.OPT_IN_TAG)
        _require('source_bank' in f, f'{sp_path}: no source_bank')
        bank = f['source_bank'][()]
    _require(P.sha256(sp_path) == pin, f'{sp_path}: sha256 changed while it was read')
    for fld in ('E', 'wgt', 'delayed_group'):
        _require(fld in (bank.dtype.names or ()), f'{sp_path}: the bank has no field {fld!r}')
    return {'sha256': sha, 'source_present': sp_present, 'secondary_birth_inheritance': sbi,
            'bank': bank}


def cmd_dc_banks(args) -> int:
    site = _dc_site(args, local_ok=True)
    if site['site'] == 'necluster':
        _require(args.tree_commit and args.tree_archive_sha256,
                 '--site necluster needs --tree-commit and --tree-archive-sha256 (addendum 2)')
        with _host_label(site['site_label']):
            return _dc_banks(args, site)
    return _dc_banks(args, site)


def _dc_banks(args, site: dict) -> int:
    items = []
    for seed, path, pin in args.bank:
        _require(re.fullmatch(r'[0-9a-f]{64}', pin) is not None, f'--bank {seed}: pin {pin!r} is '
                 'not a sha256')
        items.append((int(seed), Path(path), pin))
    seeds = [s for s, _, _ in items]
    _require(len(set(seeds)) == len(seeds), f'--bank seeds {seeds} repeat')
    items.sort()
    vrec = None
    label = 'c2'
    c3_runs = None
    if getattr(args, 'deck_record', None) is not None:    # P11a: the variant's final banks
        vrec = load_deck_record(args.deck_record)
        for seed, path, pin in items:
            variant_bank_spec(path, vrec, seed)
    else:                       # deck c2: never a salt variant's banks (REV-470baef-01)
        decks = {bank_deck(path) for _, path, _ in items}
        if 'c3' in decks:       # P12a: the five c3 production runs, read in place
            _require(decks == {'c3'}, f'--bank state points of more than one deck: '
                     f'{sorted(decks)}')
            label = 'c3'
            c3_runs = {seed: c3_bank_run(path, seed, pin) for seed, path, pin in items}
        else:
            for seed, path, pin in items:
                c2_bank_spec(path)
    read = [(seed, path, pin, read_p3_bank(path, pin)) for seed, path, pin in items]
    out = _fresh_dir(args.out_dir)
    per, arrays, E, W, G = [], {}, [], [], []
    for seed, path, pin, r in read:
        bank = r['bank']
        dg = np.asarray(bank['delayed_group'])
        sel = dg >= 1
        e = np.asarray(bank['E'], dtype=float)[sel]
        w = np.asarray(bank['wgt'], dtype=float)[sel]
        g = dg[sel].astype(np.int32)
        bk1 = {'pin_equal': r['sha256'] == pin, 'source_present': r['source_present'] == 1,
               'secondary_birth_inheritance': r['secondary_birth_inheritance'] == 1,
               'sites': int(len(bank)) == P3_BANK_SITES}
        per.append({'seed': seed, 'statepoint': str(path.resolve()), 'sha256': r['sha256'],
                    'pin': pin, 'pin_of_record': P3_STATEPOINT_SHA256.get(seed),
                    'source_present': r['source_present'],
                    'secondary_birth_inheritance': r['secondary_birth_inheritance'],
                    'sites': int(len(bank)), 'delayed_born_sites': int(sel.sum()),
                    'by_family': {str(f): int(np.count_nonzero(g == f))
                                  for f in range(1, N_FAMILIES + 1)},
                    'delayed_group_above_families': int(np.count_nonzero(g > N_FAMILIES)),
                    'weight_min': float(w.min()) if w.size else None,
                    'weight_max': float(w.max()) if w.size else None,
                    'weight_sum': float(w.sum()), 'energy_min_eV': float(e.min()) if e.size else None,
                    'energy_max_eV': float(e.max()) if e.size else None, 'BK1': bk1})
        _require(all(bk1.values()), f'BK1 fails on seed {seed} ({path}): {bk1} (a stop for the '
                 'owner)')
        arrays[f'E_seed{seed}'], arrays[f'wgt_seed{seed}'] = e, w
        arrays[f'delayed_group_seed{seed}'] = g
        E.append(e)
        W.append(w)
        G.append(g)
    arrays['E'], arrays['wgt'] = np.concatenate(E), np.concatenate(W)
    arrays['delayed_group'] = np.concatenate(G)
    arrays['seeds'] = np.asarray([s for s, _, _ in items], dtype=np.int64)
    n = int(arrays['E'].size)
    tmp = out / (BANK_NPZ + '.partial.npz')
    np.savez(tmp, **arrays)
    with np.load(tmp) as z:
        same = all(np.array_equal(z[k], v) and z[k].dtype == np.asarray(v).dtype
                   for k, v in arrays.items())
    _require(same, 'bank_energies.npz read back differs')
    tmp.replace(out / BANK_NPZ)
    of_record = bool(site['site'] == 'necluster' and [s for s, _, _ in items] == [1, 2, 3, 4, 5]
                     and all(p == P3_STATEPOINT_SHA256[s] for s, _, p in items))
    bk3 = {'pooled_delayed_born_sites': n, 'min': BK3_MIN_SITES, 'pass': n >= BK3_MIN_SITES,
           'criterion': 'BK3 (card P7 premise): at least 2000 pooled delayed-born sites (count '
                        'recorded); fewer stops for the owner before generate'}
    rec = {'kind': KIND_BANKS, 'task': TASK, 'phase': PHASE_P7,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'of_record': of_record,
           **{k: site[k] for k in ('site', 'site_label', 'worker_index', 'env_record')},
           'host': _host_record(), 'interpreter': interpreter_record(),
           'tree': _tree_record(args), 'tool': _tool_record_p2(),
           'per_seed': per, 'pooled': {
               'order': 'seed order, then bank order; sites with delayed_group >= 1',
               'delayed_born_sites': n,
               'by_family': {str(f): int(np.count_nonzero(arrays['delayed_group'] == f))
                             for f in range(1, N_FAMILIES + 1)},
               'weight_sum': float(arrays['wgt'].sum()),
               'energy_sha256': _canon_sha(arrays['E']),
               'weight_sha256': _canon_sha(arrays['wgt'])},
           'statepoints_sha256': {str(s): p for s, _, p in items},
           'bank_npz': {'name': BANK_NPZ, 'sha256': P.sha256(out / BANK_NPZ)},
           'BK1': {'pass': True, 'rule': 'each state point read in place only after its sha256 '
                                        'equals the pin from owl\'s run record; source_present 1, '
                                        'secondary_birth_inheritance 1, 1e5 sites'},
           'BK2': {'pass': True, 'files': [BANK_NPZ, BANK_JSON]}, 'BK3': bk3,
           'written': P.now()}
    if vrec is not None:
        rec['deck_variant'] = _variant_entry(vrec)
        rec['of_record'] = of_record = False
    if label == 'c3':           # P12a: of record on the five c3 production runs of record
        rec.update(c3_spec_entry())
        for p in per:
            p['pin_of_record'] = None
            p['c3_run'] = c3_runs[p['seed']]
        rec['of_record'] = of_record = bool(
            site['site'] == 'necluster' and [s for s, _, _ in items] == list(PRODUCTION_SEEDS)
            and all(r['of_record'] for r in c3_runs.values()))
        rec['of_record_rule'] = ('deck c3 (P12a): --site necluster, seeds 1-5, each state point '
                                 'the final bank of a c3 production run of record whose run '
                                 'record names that sha256')
    _write_json_run(out / BANK_JSON, rec)
    print(json.dumps({'banks': _shown_path(out, necluster=site['site'] == 'necluster'),
                      'pooled_delayed_born_sites': n, 'BK3': bk3['pass'],
                      'of_record': of_record}))
    return 0 if bk3['pass'] else 1


def load_bank_record(path, sha256: str) -> dict:
    """The bank record (bank_energies.json, sha256 pinned) and its pooled
    arrays (npz sha256 checked)."""
    d = Path(path)
    j = d / BANK_JSON
    _require(j.is_file() and P.sha256(j) == sha256, f'{j}: not the bank record {sha256}')
    rec = json.loads(j.read_text())
    _require(rec.get('kind') == KIND_BANKS and rec.get('phase') == PHASE_P7,
             f'{j}: kind {rec.get("kind")!r}, phase {rec.get("phase")!r}')
    _require(rec['BK3']['pass'], f'{j}: BK3 failed ({rec["BK3"]["pooled_delayed_born_sites"]} '
             'sites); a stop for the owner')
    npz = d / BANK_NPZ
    _require(P.sha256(npz) == rec['bank_npz']['sha256'], f'{npz} differs from the bank record')
    with np.load(npz) as z:
        E, w, g = (np.asarray(z[k]) for k in ('E', 'wgt', 'delayed_group'))
    _require(_canon_sha(E) == rec['pooled']['energy_sha256']
             and _canon_sha(w) == rec['pooled']['weight_sha256'],
             f'{npz}: the pooled arrays differ from the record')
    _require(E.size >= BK3_MIN_SITES and np.all(w > 0) and np.all(np.isfinite(E)) and
             np.all(E > 0) and np.all(g >= 1), f'{npz}: pooled arrays not usable')
    return {'path': _rel(j), 'sha256': sha256, 'npz_sha256': rec['bank_npz']['sha256'],
            'of_record': rec['of_record'], 'E': E, 'wgt': w, 'delayed_group': g,
            'n_sites': int(E.size), 'energy_sha256': rec['pooled']['energy_sha256'],
            'weight_sha256': rec['pooled']['weight_sha256'],
            'statepoints_sha256': rec['statepoints_sha256'],
            'deck_variant': rec.get('deck_variant'), DECK_LABEL: rec.get(DECK_LABEL),
            'deck': artifact_deck(rec)}


# -------------------------------------------------------- generate (SC1, SC2)

def dc_mesh_specs() -> dict:
    """C2 and C1 as eigen_mesh_specs (ids, filter ids, prefixes)."""
    return eigen_mesh_specs()


def dc_tallies(meshes: dict) -> dict:
    out = {}
    for key, mesh in meshes.items():
        for suffix, (off, kinds, scores) in DC_MESH_TALLIES.items():
            out[f'{key}_{suffix}'] = {
                'id': mesh['tally_id_base'] + off, 'mesh': key, 'suffix': suffix,
                'filters': [C._filter_spec(k, mesh, N_FAMILIES) for k in kinds],
                'scores': list(scores), 'estimator_xml': 'collision',
                'estimator_expected': 'collision'}
    out['dc_glob'] = {'id': DC_GLOBAL_TALLY_ID, 'mesh': None, 'suffix': 'dc_glob', 'filters': [],
                      'scores': ['nu-fission'], 'estimator_xml': 'collision',
                      'estimator_expected': 'collision'}
    return out


def _dc_volumes(vol_dir) -> dict:
    """The pinned P1 volume record's C2 vectors the source needs: V11, V32,
    V_salt_eq (= V11 + phi_32 V32 bitwise), the bin volumes and the fueled
    bins (V_salt_eq > 1e-9 V_bin, the same 298 bins as V11's mask)."""
    vol = load_volume_record(vol_dir)
    with np.load(Path(vol_dir) / VOLUME_NPZ) as z:
        V11, V32, Veq = (np.asarray(z[f'C2_{k}'], dtype=float) for k in ('V11', 'V32',
                                                                         'V_salt_eq'))
        V11_1, V32_1, Veq_1 = (np.asarray(z[f'C1_{k}'], dtype=float) for k in ('V11', 'V32',
                                                                               'V_salt_eq'))
    Vb = vol['meshes']['C2']['bin_volume_cm3']
    _require(np.array_equal(Veq, V11 + PHI_32 * V32), 'volume record: V_salt_eq is not V11 + '
             'phi_32 V32')
    fu = Veq > FUELED_TAU * Vb
    _dc_require_salt(V11, np.flatnonzero(fu), 'volume record')
    _require(np.array_equal(fu, vol['meshes']['C2']['fueled_bins'] == 1),
             'volume record: the V_salt_eq and V11 fueled masks differ')
    _require(int(fu.sum()) == DC_N_SOURCE_BINS and int(np.count_nonzero(V32 > 0))
             == DC_N_BASKET_BINS and np.all(fu[V32 > 0]),
             f'volume record: {int(fu.sum())} fueled bins and {int(np.count_nonzero(V32 > 0))} '
             f'basket bins, not {DC_N_SOURCE_BINS} and {DC_N_BASKET_BINS} (U3)')
    return {'record': vol, 'V11': V11, 'V32': V32, 'V_salt_eq': Veq, 'V_bin': Vb, 'fueled': fu,
            'C1': {'V_salt_eq': Veq_1}}


def _dc_require_salt(V11, bins, what: str) -> None:
    """Refuse (exit 2) a fueled C2 bin with V11 = 0, by bin: its material-11 source term
    would have f = 0 and infinite expected trials (TASK-20261124-03 M7)."""
    v = np.asarray(V11, dtype=float)
    bad = [int(b) for b in bins if not v[int(b)] > 0.0]
    _require(not bad, f'{what}: fueled C2 bin(s) {bad} have V11 = 0 (no material-11 volume): a '
             'fueled bin needs salt for its material-11 source term')


def dc_source_table(vols: dict, bins=None) -> list:
    """The source terms (addendum 3.2): per bin of `bins` (default every
    fueled C2 bin; a DC3 rerun passes its failing set), in bin order, a
    material-11 term and, where V32 > 0, a material-32 term; strengths 1/n
    per bin split V11 : phi_32 V32 (V_salt_eq of the record); r and z edges
    the doubles of c2_edges(); f = V_m / V_bin; expected trials 1/f."""
    r, z = c2_edges()
    nr = len(r) - 1
    fu = np.flatnonzero(vols['fueled'])
    bins = fu if bins is None else np.asarray(sorted(set(int(b) for b in bins)), dtype=int)
    _require(bins.size and np.all(np.isin(bins, fu)), f'source bins {bins.tolist()} are not '
             'fueled C2 bins')
    _dc_require_salt(vols['V11'], bins, 'source table')
    w = 1.0 / bins.size
    terms = []
    for b in bins.tolist():
        ir, iz = b % nr, b // nr
        v11, v32, veq, vb = (float(vols[k][b]) for k in ('V11', 'V32', 'V_salt_eq', 'V_bin'))
        parts = [(SALT, v11, w * v11 / veq if v32 > 0 else w)]
        if v32 > 0:
            parts.append((BASKET, v32, w * (PHI_32 * v32) / veq))
        for mat, vm, s in parts:
            terms.append({'bin': int(b), 'ir': int(ir), 'iz': int(iz), 'material': int(mat),
                          'r_lo': float(r[ir]), 'r_hi': float(r[ir + 1]), 'z_lo': float(z[iz]),
                          'z_hi': float(z[iz + 1]), 'strength': float(s),
                          'volume_cm3': vm, 'f': vm / vb, 'expected_trials': vb / vm})
    return terms


def sc2_record(terms: list) -> dict:
    """SC2 (reported): per term f and the expected trials; per sample the
    expected trials sum_t (s_t / sum s) / f_t and accepted/rejected
    1 / (E[trials] - 1)."""
    s = np.asarray([t['strength'] for t in terms])
    f = np.asarray([t['f'] for t in terms])
    et = float(np.sum((s / s.sum()) / f))
    worst = int(np.argmin(f))
    return {'expected_trials_per_sample': et, 'accepted_over_rejected': 1.0 / (et - 1.0),
            'source_rejection_fraction': DC_SOURCE_REJECTION_FRACTION,
            'per_sample_limit': 1_000_000,
            'largest_expected_trials': {'bin': terms[worst]['bin'],
                                        'material': terms[worst]['material'],
                                        'trials': 1.0 / float(f[worst])},
            'per_term': [{'bin': t['bin'], 'material': t['material'], 'f': t['f'],
                          'expected_trials': t['expected_trials']} for t in terms],
            'planner_values': {'expected_trials_per_sample': 26.38,
                               'accepted_over_rejected': 0.0394, 'source': 'addendum U5'}}


def _source_element(t: dict, energies, probs):
    """One <source> element of a term: the .venv openmc API's XML of an
    IndependentSource (CylindricalIndependent, Isotropic, Discrete, the
    material constraint and resample), plus an explicit origin."""
    import openmc
    import openmc.stats as st
    mats = _source_element.mats
    if t['material'] not in mats:                   # one openmc.Material per id (IDWarning)
        mats[t['material']] = openmc.Material(material_id=t['material'])
    mat = mats[t['material']]
    src = openmc.IndependentSource(
        space=st.CylindricalIndependent(r=st.PowerLaw(t['r_lo'], t['r_hi'], 1),
                                        phi=st.Uniform(0.0, TWO_PI),
                                        z=st.Uniform(t['z_lo'], t['z_hi']), origin=DC_ORIGIN),
        angle=st.Isotropic(), energy=st.Discrete(energies, probs), strength=t['strength'],
        constraints={'domains': [mat], 'rejection_strategy': DC_REJECTION_STRATEGY})
    el = ET.fromstring(B._xml_tostring(src.to_xml_element()))     # lxml -> ElementTree
    sp = el.find('space')
    if sp.find('origin') is None:
        ET.SubElement(sp, 'origin').text = ' '.join(repr(float(x)) for x in DC_ORIGIN)
    return el


_source_element.mats = {}


def dc_settings(deck_settings: Path, dst: Path, terms: list, energies, probs, budget: dict,
                seed: int) -> dict:
    """settings.xml of a delayed-column run (DC_SETTINGS_NOTE); returns the
    record of the additions and the opt-in line."""
    root = ET.parse(deck_settings).getroot()
    for tag in ('seed', 'create_fission_neutrons', 'source_rejection_fraction', C.OPT_IN_TAG,
                'uniform_source_sampling'):
        _require(root.find(tag) is None, f'deck settings already set <{tag}>; refusing')
    values = {'run_mode': 'fixed source', 'particles': int(budget['particles']),
              'batches': int(budget['batches']), 'seed': int(seed),
              'create_fission_neutrons': 'false',
              'source_rejection_fraction': repr(DC_SOURCE_REJECTION_FRACTION)}
    stage = dst.with_name(dst.name + '.stage')
    B._write_settings(deck_settings, stage, values, remove=('inactive', 'source'))
    tree = ET.parse(stage)
    r = tree.getroot()
    for t in terms:
        r.append(_source_element(t, energies, probs))
    ET.indent(tree, space='  ')
    tree.write(stage, xml_declaration=True, encoding='UTF-8')
    base = stage.read_text()
    final = C.add_opt_in_line(base, C.OPT_IN_TEXT['on'])
    one = C.one_element_check(base.encode(), final.encode(), C.OPT_IN_TEXT['on'])
    _require(one['pass'], f'the opt-in line breaks the one-element rule: {one}')
    dst.write_text(final)
    stage.unlink()
    _require(dst.read_text() == final, f'{dst} read back differs')
    return {'settings_additions': values, 'removed': ['inactive', 'source'],
            'kept': "the deck's other elements (temperature_*, resonance_scattering)",
            'note': DC_SETTINGS_NOTE, 'n_source_terms': len(terms),
            'opt_in': {'element': C.OPT_IN_TAG, 'value': 'true', 'one_element_rule': one},
            'size_bytes': dst.stat().st_size}


def _floats(text) -> np.ndarray:
    return np.asarray([float(x) for x in (text or '').split()], dtype=float)


def sc1_check(settings_xml: Path, terms: list, energies, probs, vols: dict,
              budget: dict, seed: int) -> dict:
    """SC1 from the written settings.xml (its own XML reading): exactly the
    terms (bins by their edges, materials, the edges as doubles of
    c2_edges()), strengths summing to 1 within 1e-13 and splitting each
    basket bin as V11 : phi_32 V32 within 1e-14 relative,
    source_rejection_fraction 1e-5, the Discrete energies and probabilities
    equal to BK2's pooled arrays bitwise (p = w / sum w), and the run
    settings."""
    root = ET.parse(settings_xml).getroot()
    r, z = c2_edges()
    nr = len(r) - 1
    bad, found = [], []
    for i, el in enumerate(root.findall('source')):
        sp = el.find('space')
        rr, ph, zz = (sp.find(k) if sp is not None else None for k in ('r', 'phi', 'z'))
        ok = (el.get('type') == 'independent' and el.get('particle') == 'neutron'
              and sp is not None and sp.get('type') == 'cylindrical' and rr is not None
              and rr.get('type') == 'powerlaw' and ph is not None and ph.get('type') == 'uniform'
              and zz is not None and zz.get('type') == 'uniform')
        if not ok:
            bad.append(f'source {i}: not an independent cylindrical PowerLaw/Uniform/Uniform term')
            continue
        pr, pp, pz = (_floats(x.get('parameters')) for x in (rr, ph, zz))
        org = _floats(sp.findtext('origin'))
        if not (pr.size == 3 and pr[2] == 1.0 and pp.tolist() == [0.0, TWO_PI] and pz.size == 2
                and org.tolist() == list(DC_ORIGIN)):
            bad.append(f'source {i}: r {pr.tolist()}, phi {pp.tolist()}, z {pz.tolist()}, '
                       f'origin {org.tolist()}')
            continue
        try:
            ir, iz = r.index(pr[0]), z.index(pz[0])
        except ValueError:
            bad.append(f'source {i}: edges r {pr[0]} or z {pz[0]} are not C2 doubles')
            continue
        if not (ir + 1 <= nr and r[ir + 1] == pr[1] and iz + 1 < len(z) and z[iz + 1] == pz[1]):
            bad.append(f'source {i}: r {pr[:2].tolist()}, z {pz.tolist()} is not one C2 bin')
            continue
        cons = el.find('constraints')
        dt = cons.findtext('domain_type') if cons is not None else None
        ids = _floats(cons.findtext('domain_ids')) if cons is not None else np.array([])
        rs = cons.findtext('rejection_strategy') if cons is not None else None
        en = el.find('energy')
        par = _floats(en.findtext('parameters') if en is not None and en.find('parameters')
                      is not None else (en.get('parameters') if en is not None else ''))
        half = par.size // 2
        ang = el.find('angle')
        found.append({'bin': ir + nr * iz, 'material': int(ids[0]) if ids.size == 1 else None,
                      'strength': float(el.get('strength')), 'domain_type': dt,
                      'rejection_strategy': rs, 'energy_type': en.get('type') if en is not None
                      else None, 'angle': ang.get('type') if ang is not None else None,
                      'E_equal': bool(half and np.array_equal(par[:half], energies)),
                      'p_equal': bool(half and np.array_equal(par[half:], probs))})
    want = [(t['bin'], t['material']) for t in terms]
    got = [(f['bin'], f['material']) for f in found]
    s = np.asarray([f['strength'] for f in found])
    split = []
    for b in sorted({t['bin'] for t in terms if t['material'] == BASKET}):
        s11 = [f['strength'] for f in found if f['bin'] == b and f['material'] == SALT]
        s32 = [f['strength'] for f in found if f['bin'] == b and f['material'] == BASKET]
        if len(s11) == 1 and len(s32) == 1:
            want_ratio = vols['V11'][b] / (PHI_32 * vols['V32'][b])
            split.append(abs((s11[0] / s32[0]) / want_ratio - 1.0))
        else:
            split.append(math.inf)
    srf = root.findtext('source_rejection_fraction')
    vals = {'n_sources': len(found), 'n_terms': len(terms), 'bad': bad[:10],
            'terms_equal': got == want,
            'strength_sum_minus_1': float(s.sum() - 1.0) if s.size else None,
            'basket_split_max_rel': max(split) if split else None,
            'n_basket_bins': len(split),
            'all_material_domain': all(f['domain_type'] == 'material' for f in found),
            'all_resample': all(f['rejection_strategy'] == DC_REJECTION_STRATEGY for f in found),
            'all_discrete': all(f['energy_type'] == 'discrete' for f in found),
            'all_isotropic': all(f['angle'] in (None, 'isotropic') for f in found),
            'energies_bitwise': all(f['E_equal'] for f in found),
            'probabilities_bitwise': all(f['p_equal'] for f in found),
            'source_rejection_fraction': srf,
            'run_mode': root.findtext('run_mode'), 'particles': root.findtext('particles'),
            'batches': root.findtext('batches'), 'seed': root.findtext('seed'),
            'create_fission_neutrons': root.findtext('create_fission_neutrons'),
            C.OPT_IN_TAG: root.findtext(C.OPT_IN_TAG), 'inactive': root.findtext('inactive')}
    ok = (not bad and vals['terms_equal'] and s.size and abs(s.sum() - 1.0) <= SC1_STRENGTH_SUM_RTOL
          and (not split or max(split) <= SC1_SPLIT_RTOL) and vals['all_material_domain']
          and vals['all_resample'] and vals['all_discrete'] and vals['all_isotropic']
          and vals['energies_bitwise'] and vals['probabilities_bitwise']
          and srf is not None and float(srf) == DC_SOURCE_REJECTION_FRACTION
          and vals['run_mode'] == 'fixed source'
          and vals['particles'] == str(budget['particles'])
          and vals['batches'] == str(budget['batches']) and vals['seed'] == str(seed)
          and vals['create_fission_neutrons'] == 'false' and vals[C.OPT_IN_TAG] == 'true'
          and vals['inactive'] is None)
    return {'values': vals, 'limits': {'strength_sum_rel': SC1_STRENGTH_SUM_RTOL,
                                       'basket_split_rel': SC1_SPLIT_RTOL,
                                       'source_rejection_fraction': DC_SOURCE_REJECTION_FRACTION,
                                       'energies_probabilities': 'bitwise'},
            'pass': bool(ok)}


def _dc_budget(args) -> tuple[str, dict, int, list | None]:
    """(budget name, budget, seed, rerun bins) of generate's arguments."""
    seed = int(args.seed)
    if args.budget == 'rerun':
        _require(args.rerun_of is not None and args.rerun_bins,
                 'the rerun budget needs --rerun-of SEED and --rerun-bins')
        _require(seed == int(args.rerun_of) + DC_RERUN_SEED_OFFSET,
                 f'a rerun of seed {args.rerun_of} is seed {int(args.rerun_of) + 10}, not {seed}')
        bins = sorted({int(b) for b in args.rerun_bins.split(',')})
        n = math.ceil(DC_RERUN_FACTOR * DC_BUDGETS['production']['particles'] * len(bins)
                      / DC_N_SOURCE_BINS)
        return 'rerun', {'particles': n, 'batches': DC_RERUN_BATCHES}, seed, bins
    _require(args.rerun_of is None and not args.rerun_bins,
             '--rerun-of and --rerun-bins belong to the rerun budget')
    budget = dict(DC_BUDGETS[args.budget])
    for k in ('particles', 'batches'):
        v = getattr(args, k)
        if v is not None:
            budget[k] = int(v)
    return args.budget, budget, seed, None


def cmd_dc_generate(args) -> int:
    deck = Path(args.deck)
    vrec = None
    label = 'c2'
    if getattr(args, 'deck_record', None) is None:
        label, dr = deck_of_record(deck)        # c2 (unchanged) or c3 (P12a), by sha256
        deck_pins = DECK_PINS[label]
    else:                                 # P11a: a salt variant, only through its record
        vrec = load_deck_record(args.deck_record, deck)
        dr, deck_pins = vrec['deck'], vrec['deck_sha256']
    name, budget, seed, rerun_bins = _dc_budget(args)
    build = args.build
    _require(build in NAMED_BUILDS, f'--build {build!r}: choose {sorted(NAMED_BUILDS)}')
    _require(label != 'c3' or build == C.NECLUSTER_BUILD_NAME, f'deck c3 runs on the build '
             f'{C.NECLUSTER_BUILD_NAME!r} only, not {build!r} (card addendum 2026-11-22, Q68)')
    pins = C.resolve_build_pins(build, args.build_record if build == C.NECLUSTER_BUILD_NAME
                                else (args.build_record or str(BUILD_RECORD)))
    got = {k: pins[k] for k in C.BUILD_KEYS}
    _require(got == NAMED_BUILDS[build], f'the build {build!r} pins {got}: not the build of record')
    banks = load_bank_record(args.banks, args.banks_sha256)
    bvar = banks.get('deck_variant')
    bsha = ((bvar or {}).get('record') or {}).get('sha256')
    _require(bsha == (None if vrec is None else vrec['record']['sha256'])
             and banks['deck'] == (label if vrec is None else vrec['variant']),
             f'the bank record is of the deck {banks["deck"]}, '
             f'the deck is {label if vrec is None else vrec["variant"]}')
    vols = _dc_volumes(args.volumes)
    terms = dc_source_table(vols, rerun_bins)
    E = banks['E']
    probs = banks['wgt'] / banks['wgt'].sum()
    out = _fresh_dir(args.out_dir)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out / n)
        _require(P.sha256(out / n) == deck_pins[n], f'copy of {n} differs from the deck')
    st_rec = dc_settings(deck / 'settings.xml', out / 'settings.xml', terms, E, probs, budget,
                         seed)
    sc1 = sc1_check(out / 'settings.xml', terms, E, probs, vols, budget, seed)
    _require(sc1['pass'], f'SC1 fails: {json.dumps(sc1["values"])[:1500]}')
    meshes = dc_mesh_specs()
    tallies = dc_tallies(meshes)
    _, tobj = build_eigen_tallies({'meshes': meshes, 'tallies': tallies})
    tobj.export_to_xml(str(out / 'tallies.xml'))
    of_record = bool(build == C.NECLUSTER_BUILD_NAME and banks['of_record'] and (
        (name == 'production' and seed in DC_SEEDS and budget == DC_BUDGETS['production'])
        or (name == 'rerun' and seed - DC_RERUN_SEED_OFFSET in DC_SEEDS)))
    from msrnoise.tfm import readers as R
    spec = {'kind': KIND_DC_SPEC, 'task': TASK, 'phase': PHASE_P7,
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'budget_name': name,
            'budget': budget, 'of_record': of_record, 'label': args.label,
            'seeds_of_record': list(DC_SEEDS),
            'rerun': None if rerun_bins is None else {
                'of_seed': int(args.rerun_of), 'bins': rerun_bins,
                'rule': 'addendum 3.4: seed s + 10, the source terms of the failing bins only, '
                        'equal strength per bin among them, 100 batches of ceil(4 x 1e5 x |F_s| '
                        '/ 298) particles'},
            'settings': {'run_mode': 'fixed source', 'energy_mode': ENERGY_MODE,
                         'particles': budget['particles'], 'batches': budget['batches'],
                         'seed': seed, 'create_fission_neutrons': False,
                         'time': 0.0, 'angle': 'isotropic'},
            'settings_record': st_rec,
            'source': {'mesh': DC_SOURCE_MESH, 'terms': terms, 'n_terms': len(terms),
                       'n_bins': len({t['bin'] for t in terms}),
                       'table_sha256': R.dc_source_table_sha256(terms),
                       'rejection_strategy': DC_REJECTION_STRATEGY,
                       'source_rejection_fraction': DC_SOURCE_REJECTION_FRACTION,
                       'source_rejection_fraction_reason': DC_SRF_REASON,
                       'energy': 'Discrete over the pooled delayed-born bank sites (BK2), '
                                 'p = w / sum w',
                       'energy_sha256': banks['energy_sha256'],
                       'probability_sha256': _canon_sha(probs), 'n_energies': banks['n_sites'],
                       'phi_32': PHI_32},
            'SC1': sc1, 'SC2': sc2_record(terms),
            'banks': {k: banks[k] for k in ('path', 'sha256', 'npz_sha256', 'of_record',
                                            'n_sites', 'energy_sha256', 'weight_sha256',
                                            'statepoints_sha256')},
            'delayed_families': N_FAMILIES, 'meshes': meshes, 'tallies': tallies,
            'mesh_bin_order': CYL_FLAT_INDEX, 'units': DC_UNITS, 'orientation': DC_ORIENTATION,
            'normalization_basis': DC_NORMALIZATION, 'score_semantics': C.SCORE_SEMANTICS,
            'deck_dir': str(deck.resolve()), 'deck_sha256': P.deck_sha256(deck),
            'deck_sha256_definition': B.DECK_SHA_DEFINITION,
            'deck': {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins')},
            'build_name': build, 'expected_build': got, 'build_record': pins['build_record'],
            'build_source': pins.get('source'),
            'cross_sections_expected_sha256': C.XS_SHA256, 'threads_expected': RUN_THREADS,
            'volume_record': {k: vols['record'][k] for k in ('path', 'sha256', 'npz',
                                                             'fueled_tau')}}
    spec['tally_memory'] = C.tally_layout({'meshes': meshes, 'tallies': tallies})
    spec.update({'inputs_sha256': {n: P.sha256(out / n) for n in P.RUN_INPUTS},
                 'generated': P.now(), 'host': platform.node(), 'tool': _tool_record_p2()})
    if vrec is not None:                  # P11a: never of record
        spec['of_record'] = of_record = False
        spec['deck_variant'] = _variant_entry(vrec, conforms=bool(
            build == C.NECLUSTER_BUILD_NAME and (
                (name == 'production' and seed in DC_SEEDS and budget == DC_BUDGETS['production'])
                or (name == 'rerun' and seed - DC_RERUN_SEED_OFFSET in DC_SEEDS))))
    if label == 'c3':                     # P12a: c2's rule, deck c3 and c3 banks
        spec.update(c3_spec_entry())
    _write_json(out / DC_SPEC_JSON, spec)
    print(json.dumps({'run_dir': str(out), 'budget': name, 'seed': seed, 'build': build,
                      'of_record': of_record, 'n_terms': len(terms),
                      'settings_bytes': st_rec['size_bytes'],
                      'SC2': {k: spec['SC2'][k] for k in ('expected_trials_per_sample',
                                                          'accepted_over_rejected')}}))
    return 0


# ------------------------------------------------------------------ run (CP2)

def _load_dc_spec(run_dir: Path, kind: str = KIND_DC_SPEC, phase: str = PHASE_P7) -> dict:
    """The run spec of a delayed-column run directory (E4b: of an injection run, by its kind
    and phase)."""
    p = run_dir / DC_SPEC_JSON
    _require(p.is_file(), f'{run_dir} is not a delayed-column run directory (no {DC_SPEC_JSON})')
    spec = json.loads(p.read_text())
    _require(spec.get('kind') == kind and spec.get('phase') == phase,
             f'{p}: kind {spec.get("kind")!r}, phase {spec.get("phase")!r}')
    return spec


def dc_projection(spec: dict, project_from: Path) -> dict:
    """CP1/CP2: a run's projection from an earlier delayed-column run's log
    (the smoke): histories / active rate + its initialization time."""
    scan = _scan_log(Path(project_from) / B.RUN_LOG)
    rate = scan['rates_particles_per_s'].get('active')
    init = scan['times_s'].get('Total time for initialization')
    _require(rate and init is not None, f'{project_from}: no active rate or initialization time '
             'in its log')
    n = spec['budget']['particles'] * spec['budget']['batches']
    return {'histories': n, 'rate_active_per_s': rate, 'initialization_s': init,
            'projection_s': n / rate + init, 'projected_from': str(project_from)}


def cmd_dc_run(args, kind: str = KIND_DC_SPEC, phase: str = PHASE_P7,
               run_kind: str = KIND_DC_RUN, task: str = TASK) -> int:
    """delayed-columns run (E4b's inject run: the same path on an injection spec, its run
    record of kind run_kind, phase and task)."""
    run_dir = Path(args.run_dir).resolve()
    spec = _load_dc_spec(run_dir, kind, phase)
    spec_variant(spec, args, 'delayed-columns run')
    _require(Path(args.openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    _require(not (run_dir / DC_RUN_JSON).exists(), f'{run_dir / DC_RUN_JSON} exists (append-only)')
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(inputs == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    site = _dc_site(args, local_ok=False)
    c3_site_check(spec_deck(spec), site, 'delayed-columns run')
    if site['site'] == 'necluster':
        _require(args.tree_commit and args.tree_archive_sha256,
                 '--site necluster needs --tree-commit and --tree-archive-sha256 (addendum 2)')
        with _host_label(site['site_label']):
            return _dc_run(args, run_dir, spec, site, run_kind, phase, task)
    return _dc_run(args, run_dir, spec, site, run_kind, phase, task)


def _dc_run(args, run_dir: Path, spec: dict, site: dict, kind: str = KIND_DC_RUN,
            phase: str = PHASE_P7, task: str = TASK) -> int:
    rec = {'kind': kind, 'task': task, 'phase': phase, 'run_dir': str(run_dir),
           'budget_name': spec['budget_name'], 'of_record': spec['of_record'], **site,
           'host': _host_record(), 'interpreter': interpreter_record(), 'tree': _tree_record(args),
           'tool': _tool_record_p2(), 'started': P.now()}
    if spec.get('deck_variant') is not None:
        rec['deck_variant'] = spec['deck_variant']
    _c3_label(rec, spec_deck(spec))
    _require(os.environ.get('OPENBLAS_NUM_THREADS') == RUN_THREADS,
             f'OPENBLAS_NUM_THREADS must be {RUN_THREADS} (card D1)')
    if site['site'] == 'necluster':
        _require(rec['tree']['msrnoise_under_tree'], f'msrnoise is imported from '
                 f'{rec["tree"]["msrnoise_file"]}, not from this tree (PYTHONPATH=<tree>/src)')
    name, want = spec_build(spec)
    rec['build_name'] = name
    binary, chk = C.prerun_check(run_dir, args.openmc_binary, spec['expected_build'])
    chk['build_of_record'] = {'name': name, 'expected': want,
                              'equal': C.binary_values(binary) == want}
    rec['prerun_check'] = chk
    _require(chk['pass'] and chk['build_of_record']['equal'],
             f'pre-run check fails (the build {name!r}, threads or cross sections): {chk}')
    libs = runtime_libraries(binary.get('resolved') or binary['path'])
    rec['runtime_libraries'] = libs
    _require(libs['ok'], f'the runtime libraries of {binary["path"]} could not all be resolved '
             f'by ldd: {json.dumps(libs)[:600]}')
    if args.cap_s is not None:
        _require(args.project_from, '--cap-s needs --project-from (the smoke run directory)')
        proj = dc_projection(spec, Path(args.project_from))
        gate = dict(proj, prior_wall_s=float(args.prior_wall_s), cap_s=float(args.cap_s),
                    site=site['site'],
                    rule='CP2 (addendum 3.7): not started when the worker time so far '
                         '(--prior-wall-s) plus this run\'s projection (histories / the smoke\'s '
                         'active rate + its initialization time) exceeds the cap C = min(1.25 '
                         'P_seed, 2.5 h)')
        gate['pass'] = bool(float(args.prior_wall_s) + proj['projection_s'] <= float(args.cap_s))
        if site.get('packed'):
            packed_cap(gate, proj['projection_s'])
        rec['cap_gate'] = gate
        if not gate['pass']:
            rec['refused'] = 'cap gate'
            _write_json_run(_refusal_path(run_dir), rec)
            raise Refused(f'not started: {json.dumps(gate)}')
    pf = preflight_cluster(args.preflight_wait_s, packed=bool(site.get('packed'))) \
        if site['site'] == 'necluster' else preflight(args.preflight_wait_s)
    rec['preflight'] = pf
    if not pf['pass']:
        rec['refused'] = 'preflight'
        _write_json_run(_refusal_path(run_dir), rec)
        raise Refused(f'preflight not clear: {json.dumps(pf)[:600]}')
    rec['data_files'] = data_files_hash(run_dir / 'materials.xml',
                                        Path(chk['cross_sections']['path']))
    t0 = time.monotonic()
    err = None
    try:
        B.run(run_dir, binary['path'], chk['cross_sections']['path'])
    except Exception as exc:      # noqa: BLE001  (recorded, then re-raised)
        err = exc
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if site['site'] == 'necluster':
        rec['log_host_scrub'] = _finalize_log(run_dir / B.RUN_LOG, site['site_label'])
        rec['log_host_names_replaced'] = rec['log_host_scrub']['replaced']
        rec['run_info_identity_scrub'] = _scrub_identity_file(run_dir / B.RUN_INFO)
    rec.update({'wall_time_s_wrapper': time.monotonic() - t0,
                'peak_rss_children_bytes': raw * 1024,
                'peak_rss_method': 'resource.getrusage(RUSAGE_CHILDREN).ru_maxrss x 1024 after '
                                   'the OpenMC child exited',
                'loadavg_end': list(os.getloadavg()), 'finished': P.now(),
                'log': _scan_log(run_dir / B.RUN_LOG),
                'error': None if err is None else f'{type(err).__name__}: {err}'})
    _write_json_run(run_dir / DC_RUN_JSON, rec)
    if err is not None:
        raise err
    print(f'run finished: {_shown_path(run_dir, necluster=site["site"] == "necluster")}')
    return 0


def _load_dc_run(run_dir: Path, kind: str = KIND_DC_SPEC, phase: str = PHASE_P7,
                 run_kind: str = KIND_DC_RUN):
    """(info, spec, run record, statepoint, sha256) of a finished delayed-column run (E4b: of
    an injection run, by the spec and run-record kinds)."""
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{run_dir / B.RUN_INFO} is not the record of a successful tfm_b run')
    spec = _load_dc_spec(run_dir, kind, phase)
    run = json.loads((run_dir / DC_RUN_JSON).read_text())
    _require(run.get('kind') == run_kind and (run.get('prerun_check') or {}).get('pass')
             and (run.get('preflight') or {}).get('pass') and run.get('error') is None,
             f'{run_dir / DC_RUN_JSON}: not a passing delayed-column run record')
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(info['inputs_sha256'] == inputs == spec['inputs_sha256'],
             f'run inputs in {run_dir} changed after generation or the run')
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir / B.RUN_INFO} records {len(sps)} statepoints')
    sp = run_dir / sps[0]
    sha = P.sha256(sp)
    _require(sha == info['statepoints_sha256'][sps[0]], f'{sp} differs from the run record')
    return info, spec, run, sp, sha


# ----------------------------------------------------------- export (DC1-DC4)

def dc_shares(terms: list, meshes: dict) -> dict:
    """{mesh: source share per born bin}: strengths summed per C2 bin (term
    order) over their sum; C1 the sums over its C2 bins (fine-index order)."""
    n2 = meshes[DC_SOURCE_MESH]['n_bins']
    s = np.zeros(n2)
    for t in terms:
        s[int(t['bin'])] += float(t['strength'])
    s = s / s.sum()
    out = {DC_SOURCE_MESH: s}
    for k, m in meshes.items():
        if k != DC_SOURCE_MESH:
            out[k] = _moveaxis_sum(s, [0], nesting_map(meshes[DC_SOURCE_MESH], m), m['n_bins'])
    return out


def dc_identities(arrays: dict, meshes: dict, terms: list) -> dict:
    """DC1, DC2 (with 3.4's column totals and 3.5's moment 0), DC3 and DC4 on
    an exported or merged kernel's arrays (means; DC3 the C2 column stds).
    DC1-DC2-DC4 thresholds: card P7 and the addendum; DC3 judged on C2,
    reported on C1."""
    def rel(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        den = float(np.max(np.abs(b)))
        return float(np.max(np.abs(a - b))) / den if den else (0.0 if not a.any() else math.inf)

    def elem(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        nz = b != 0
        r = float(np.max(np.abs(a[nz] - b[nz]) / np.abs(b[nz]))) if nz.any() else 0.0
        return r, int(np.count_nonzero(~nz & (a != 0)))
    out = {'DC1': {}, 'DC2': {'sum_vs_global': {}, 'column_total': {}, 'moment0_vs_plain': {},
                              'nesting': {}}, 'DC3': {}, 'DC4': {}}
    b2 = sorted({int(t['bin']) for t in terms})
    glob = float(arrays['nu_fission_global_mean'])
    ok1 = ok2 = ok4 = True
    for key, m in meshes.items():
        p, n = m['prefix'], m['n_bins']
        if key == DC_SOURCE_MESH:
            src = np.asarray(b2)
        else:
            src = np.unique(nesting_map(meshes[DC_SOURCE_MESH], m)[b2])
        want = np.zeros(n, dtype=bool)
        want[src] = True
        sup = np.zeros(n, dtype=bool)
        for stem, ax in DC_STEM_AXES.items():
            a = np.moveaxis(np.asarray(arrays[f'{p}{stem}_mean']), ax.index('b'), -1)
            sup |= np.any(a.reshape(-1, n) != 0, axis=0)
        fu = np.asarray(arrays[f'{p}fueled_bins']) == 1
        d1 = {'n_support': int(sup.sum()), 'n_source_bins': int(want.sum()),
              'support_equals_source_bins': bool(np.array_equal(sup, want)),
              'source_bins_in_fueled': bool(not np.any(want & ~fu)),
              'support_not_source': np.flatnonzero(sup & ~want).tolist()[:20],
              'source_not_support': np.flatnonzero(want & ~sup).tolist()[:20]}
        out['DC1'][key] = d1
        ok1 &= d1['support_equals_source_bins'] and d1['source_bins_in_fueled']
        nu = np.asarray(arrays[f'{p}nu_fission_mean'])
        a = abs(float(nu.sum()) - glob) / abs(glob) if glob else math.inf
        out['DC2']['sum_vs_global'][key] = a
        r, z = elem(nu.sum(axis=0), arrays[f'{p}column_nu_fission_mean'])
        out['DC2']['column_total'][key] = {'max_rel': r, 'nonzero_where_total_0': z}
        ok2 &= a <= DC_IDENTITY_RTOL and r <= DC_IDENTITY_RTOL and z == 0
        for mom, plain in DC_PLAIN_OF_MOMENT:
            mm = np.asarray(arrays[f'{p}{mom}_mean'])
            r, z = elem(mm[0], arrays[f'{p}{plain}_mean'])
            out['DC2']['moment0_vs_plain'][f'{key}.{mom}'] = {'max_rel': r,
                                                              'nonzero_where_plain_0': z}
            ok2 &= r <= DC_IDENTITY_RTOL and z == 0
            m0, m1, m2 = mm[0], mm[1], mm[2]
            pos = (m0 > 0) & (m2 > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(pos, m1 * m1 / np.where(pos, m0 * m2, 1.0), 0.0)
            d4 = {'min': float(min(m0.min(), m1.min(), m2.min())),
                  'nonzero_M1_M2_where_M0_0': int(np.count_nonzero((m0 == 0)
                                                                   & ((m1 != 0) | (m2 != 0)))),
                  'max_M1sq_over_M0M2': float(ratio.max()) if ratio.size else 0.0,
                  'n_cauchy_schwarz_violated': int(np.count_nonzero(
                      m1 * m1 > m0 * m2 * (1.0 + DC4_CS_RTOL)))}
            out['DC4'][f'{key}.{mom}'] = d4
            ok4 &= (d4['min'] >= 0.0 and d4['nonzero_M1_M2_where_M0_0'] == 0
                    and d4['n_cauchy_schwarz_violated'] == 0)
        col = np.asarray(arrays[f'{p}column_nu_fission_mean'])
        sd = np.asarray(arrays[f'{p}column_nu_fission_std'])
        with np.errstate(divide='ignore', invalid='ignore'):
            rse = np.where(col > 0, sd / np.where(col > 0, col, 1.0), np.inf)
        fail = [int(b) for b in src if not rse[b] <= DC3_REL_SE_MAX]
        out['DC3'][key] = {'max_rel_se': float(np.max(rse[src])) if src.size else None,
                           'argmax_bin': int(src[int(np.argmax(rse[src]))]) if src.size else None,
                           'median_rel_se': float(np.median(rse[src])) if src.size else None,
                           'n_above': len(fail), 'bins_above': fail,
                           'judged': key == DC_SOURCE_MESH}
    keys = list(meshes)
    for i, x in enumerate(keys):
        for y in keys[i + 1:]:
            fine, coarse = (x, y) if meshes[x]['n_bins'] >= meshes[y]['n_bins'] else (y, x)
            nm = nesting_map(meshes[fine], meshes[coarse])
            for stem, ax in DC_STEM_AXES.items():
                agg = _moveaxis_sum(arrays[f'{meshes[fine]["prefix"]}{stem}_mean'],
                                    [j for j, c in enumerate(ax) if c in ('d', 'b')], nm,
                                    meshes[coarse]['n_bins'])
                v = rel(agg, arrays[f'{meshes[coarse]["prefix"]}{stem}_mean'])
                out['DC2']['nesting'][f'{coarse}_in_{fine}.{stem}'] = v
                ok2 &= v <= DC_IDENTITY_RTOL
    dc3 = out['DC3'][DC_SOURCE_MESH]
    out['pass'] = {'DC1': bool(ok1), 'DC2': bool(ok2), 'DC4': bool(ok4),
                   'DC3': dc3['n_above'] == 0}
    out['failing_set_F'] = dc3['bins_above']
    out['limits'] = {'DC2_rel': DC_IDENTITY_RTOL, 'DC3_rel_se_max': DC3_REL_SE_MAX,
                     'DC4_cauchy_schwarz_rtol': DC4_CS_RTOL}
    out['definitions'] = {
        'DC1': 'born support (born bins with a nonzero mean in any MeshBorn array) equals the '
               'source bins (C2: the terms\' bins; C1: their parents) exactly, inside the fueled '
               'bins',
        'DC2': '(a) |sum_{d,b} nu_fission - nu_fission_global| / |global|; column totals: per '
               'born bin |sum_d nu_fission[:, b] - column[b]| / |column[b]| (0 where the total '
               'is 0); moment 0: per element |M0 - plain| / |plain|; nesting: max|agg C2->C1 - '
               'C1| / max|C1| for every tallied array; each <= 1e-12',
        'DC3': 'relative se = column_nu_fission_std / column_nu_fission_mean per source bin; '
               'judged on C2 (<= 3 %), reported on C1',
        'DC4': 'M0, M1, M2 >= 0; M1 = M2 = 0 where M0 = 0; M1^2 <= M0 M2 (1 + 1e-10), every '
               'element of every moment array'}
    return out


def _dc_mesh_arrays(arrays: dict, meshes: dict, terms: list, n_hist: int, vols: dict,
                    hist_override: dict | None = None) -> None:
    """The derived per-mesh arrays of a kernel (in place): source_share,
    born_histories (share x histories; a merge overrides its bins), the source
    mask, column_rel_error and the mesh and volume vectors."""
    shares = dc_shares(terms, meshes)
    h2 = shares[DC_SOURCE_MESH] * n_hist
    for b, v in (hist_override or {}).items():
        h2[int(b)] = v
    for key, m in meshes.items():
        p = m['prefix']
        arrays[f'{p}source_share'] = shares[key]
        arrays[f'{p}born_histories'] = (h2 if key == DC_SOURCE_MESH else _moveaxis_sum(
            h2, [0], nesting_map(meshes[DC_SOURCE_MESH], m), m['n_bins']))
        arrays[f'{p}source_bins'] = (shares[key] > 0).astype(np.int8)
        col, sd = arrays[f'{p}column_nu_fission_mean'], arrays[f'{p}column_nu_fission_std']
        arrays[f'{p}column_rel_error'] = np.where(col > 0, sd / np.where(col > 0, col, 1.0), -1.0)
        arrays[f'{p}mesh_dims'] = np.array([m['nr'], m['nphi'], m['nz']], dtype=int)
        arrays[f'{p}mesh_origin'] = np.array(m['origin'], dtype=float)
        v = vols['record']['meshes'][key]
        arrays[f'{p}bin_volume_cm3'] = np.asarray(v['bin_volume_cm3'], dtype=float)
        arrays[f'{p}salt_volume_cm3'] = np.asarray(v['salt_volume_cm3'], dtype=float)
        arrays[f'{p}salt_eq_volume_cm3'] = (vols['V_salt_eq'] if key == DC_SOURCE_MESH
                                            else vols['C1']['V_salt_eq'])
        arrays[f'{p}fueled_bins'] = np.asarray(v['fueled_bins'], dtype=np.int8)


def cmd_dc_export(args) -> int:
    """Export a finished delayed-column run (statepoint -> npz + manifest last)."""
    run_dir, out = Path(args.run_dir).resolve(), Path(args.out_dir)
    P.refuse_existing(out, (DC_NPZ, MANIFEST))
    info, spec, run, sp_path, sp_sha = _load_dc_run(run_dir)
    dvar = spec_variant(spec, args, 'delayed-columns export')
    meta, raw, reader, coverage = read_statepoint_cyl(sp_path, spec)
    binary = info['openmc_binary']
    name, want = spec_build(spec)
    _require(C.binary_values(binary) == want, f'the run binary {C.binary_values(binary)} is not '
             f'the build of record {name!r} of its spec')
    bor = (run.get('prerun_check') or {}).get('build_of_record') or {}
    _require(bor.get('name') == name and bor.get('equal') is True,
             f'the run record\'s pre-run check {bor} is not on the build {name!r} of its spec')
    _require((spec.get('build_record') is None) == (name == C.NECLUSTER_BUILD_NAME),
             f'the spec of build {name!r} has the build record {spec.get("build_record")!r}')
    _require(binary['version'] == meta['openmc_version'],
             f'run binary {binary["version"]} differs from the statepoint {meta["openmc_version"]}')
    _require((info.get('cross_sections') or {}).get('sha256') == C.XS_SHA256,
             'the run cross sections are not the library of record')
    st = spec['settings']
    _require(meta['run_mode'] == 'fixed source', f'statepoint run mode {meta["run_mode"]!r}')
    _require(meta['seed'] == st['seed'], 'statepoint seed differs from the spec')
    for k in ('particles', 'batches'):
        _require(meta['n_' + k] == st[k], f'statepoint n_{k} differs from the spec')
    _require(meta['energy_mode'] == ENERGY_MODE, f'energy mode {meta["energy_mode"]!r}')
    opt = C.statepoint_opt_in(sp_path)
    _require(opt is not None and opt['on'],
             f'{sp_path}: statepoint attribute secondary_birth_inheritance {opt!r} missing or off')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    vols = _dc_volumes(args.volumes)
    _require(vols['record']['sha256'] == (spec.get('volume_record') or {}).get('sha256'),
             'the volume record differs from the one the spec names')
    arrays = C._arrays(raw, spec, DC_EXPORT, DC_GLOBAL_EXPORT)
    n_hist = meta['n_particles'] * meta['n_realizations']
    terms = spec['source']['terms']
    _dc_mesh_arrays(arrays, spec['meshes'], terms, n_hist, vols)
    dc = dc_identities(arrays, spec['meshes'], terms)
    out.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out, arrays, False, npz_name=DC_NPZ,
                                                            h5_name=DC_NPZ + '.h5-unused')
    try:
        mapping = C._mapping_check(reread, raw, spec, DC_EXPORT, DC_GLOBAL_EXPORT)
        _require(not any(v != 0 for v in [*rt.values(), *mapping.values()]),
                 f'export checks failed: round trip {rt}, mapping {mapping}')
        manifest = _dc_manifest(spec, run_dir, info, run, sp_path, sp_sha, meta, coverage, opt,
                                vols, dc, reader, mapping, rt, digests, binary, name, n_hist)
        if dvar is not None:
            manifest['deck_variant'] = dvar
            manifest['of_record'] = False
        _c3_label(manifest, spec_deck(spec))      # P12a: deck c3 (c2 manifests unchanged)
        text = _dumps(manifest)
        if run.get('site') == 'necluster':
            text, _ident = _scrub_identity_text(text)
        finalize()
        P.write_atomic(out / MANIFEST, text)
    finally:
        cleanup()
    print(json.dumps({'export': _shown_path(out, necluster=run.get('site') == 'necluster'),
                      'pass': dc['pass'], 'DC3_max_rel_se_C2': dc['DC3'][DC_SOURCE_MESH][
                          'max_rel_se'], 'failing_set_F': dc['failing_set_F']}, indent=1))
    return 0 if all(dc['pass'][k] for k in ('DC1', 'DC2', 'DC4')) else 1


def _dc_manifest(spec, run_dir, info, run, sp_path, sp_sha, meta, coverage, opt, vols, dc,
                 reader, mapping, rt, digests, binary, name, n_hist) -> dict:
    rates = (run.get('log') or {}).get('rates_particles_per_s')
    return {
        'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE_P7, 'task': TASK,
        'kind': KIND_DC_EXPORT, 'generation_date': P.now(),
        'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
        'statepoint_metadata': meta, 'statepoint_source_bank_coverage': coverage,
        'run_dir': str(run_dir),
        'run_info': {'path': str(run_dir / B.RUN_INFO), 'sha256': P.sha256(run_dir / B.RUN_INFO)},
        'run_record': {'path': str(run_dir / DC_RUN_JSON),
                       'sha256': P.sha256(run_dir / DC_RUN_JSON)},
        'run_inputs_sha256': info['inputs_sha256'],
        'spec': {'path': str(run_dir / DC_SPEC_JSON), 'sha256': P.sha256(run_dir / DC_SPEC_JSON)},
        'openmc_run_binary': dict(binary, source='recorded at run time by tfm_b run; version '
                                  'checked against the statepoint'),
        'openmc_clone_at_run': info.get('openmc_clone_at_run'),
        'openmc_python_package': P.python_package(),
        'cross_sections': info['cross_sections'], 'energy_mode': meta['energy_mode'],
        'omp_num_threads': info.get('OMP_NUM_THREADS'),
        'run_host': run.get('host'), 'run_wall_time_s': info.get('wall_time_s'),
        'run_peak_rss_bytes': run.get('peak_rss_children_bytes'),
        'run_rates_particles_per_s': rates, 'run_tree': run.get('tree'),
        'build_name': name, 'build_record': spec['build_record'],
        'run_site': run.get('site'), 'run_site_label': run.get('site_label'),
        'secondary_birth_inheritance': True, 'statepoint_opt_in_attribute': opt,
        'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
        'deck_sha256_definition': spec['deck_sha256_definition'],
        'deck_files_sha256': {n: spec['deck']['files'][n]['sha256'] for n in DECK_FILES},
        'delayed_families': N_FAMILIES,
        'settings': {k: spec['settings'][k] for k in ('run_mode', 'create_fission_neutrons',
                                                      'particles', 'batches', 'seed')},
        'source': {k: spec['source'][k] for k in ('mesh', 'terms', 'n_terms', 'n_bins',
                                                  'table_sha256', 'rejection_strategy',
                                                  'source_rejection_fraction', 'energy',
                                                  'energy_sha256', 'probability_sha256',
                                                  'n_energies', 'phi_32')},
        'banks': {k: spec['banks'][k] for k in ('path', 'sha256', 'npz_sha256', 'of_record',
                                                'n_sites', 'energy_sha256')},
        'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_realizations', 'seed')},
        'budget_name': spec['budget_name'], 'of_record': spec['of_record'],
        'rerun': spec.get('rerun'), 'merge': None, 'histories': n_hist,
        'meshes': spec['meshes'], 'mesh_bin_order': CYL_FLAT_INDEX,
        'tallies': spec['tallies'], 'tally_memory': spec['tally_memory'],
        'score_semantics': spec['score_semantics'], 'units': DC_UNITS,
        'normalization_basis': DC_NORMALIZATION, 'orientation': DC_ORIENTATION,
        'volume_record': {k: vols['record'][k] for k in ('path', 'sha256', 'npz', 'fueled_tau')},
        'derived': {
            'source_share': 'C2: the strengths of the source table summed per bin over their '
                            'sum; C1: their sums over its C2 bins',
            'born_histories': 'source_share x n_particles x n_realizations (a merge: the '
                              'rerun\'s share x histories in its bins)',
            'source_bins': '1 where source_share > 0',
            'column_rel_error': 'column_nu_fission std / mean; -1 where the mean is 0',
            'per_birth': 'array[..., b] / source_share[b] (P7b forms the columns)',
            'salt_eq_volume_cm3': 'V11 + phi_32 V32 of the P1 volume record',
            'bin_volume_cm3': 'the P1 volume record', 'salt_volume_cm3': 'the P1 record V11',
            'fueled_bins': 'V11 > 1e-9 V_bin (def. D2 amended)'},
        'dc_checks': dc,
        'statepoint_reader_cross_check': {
            'max_abs_diff': reader,
            'method': 'openmc.StatePoint tally mean/std_dev vs h5py results'},
        'statepoint_mapping_check': {
            'max_abs_diff': mapping,
            'method': 'flat OpenMC tally layout rebuilt from the re-read npz arrays with explicit '
                      'index formulas (first filter slowest)'},
        'round_trip': dict(rt, scope='serialization only: re-read file vs in-memory arrays'),
        'artifacts_sha256': digests, 'tool': _tool_record_p2(),
        'code_snapshot_at_export': C.code_snapshot()}


# --------------------------------------------------------------- merge (DC3)

def _open_dc_kernel(path):
    from msrnoise import tfm
    ds = tfm.open_artifact(path)
    _require(ds.key == (PHASE_P7, KIND_DC_EXPORT, ARTIFACT_SCHEMA_VERSION),
             f'{path}: producer {ds.key} is not the delayed-column kernel')
    return ds


def cmd_dc_merge(args) -> int:
    """DC3's merged kernel seed<s>m (addendum 3.4): the born slices of the
    failing set F from the rerun, the rest from the original; per-source-
    neutron arrays of F rescaled by s_orig/s_rerun so that every per-birth
    value (array / source_share) is that of its run. C1 born bins holding a
    bin of F take the aggregation of the merged C2 means (C1 means elsewhere,
    and C1 stds of untouched born bins, from the original); stds where a
    sum mixes runs or bins are root-sum-squares (independence approximation,
    recorded). DC1-DC4 again on the merged arrays."""
    o, r = _open_dc_kernel(args.original), _open_dc_kernel(args.rerun)
    mo, mr = o.manifest, r.manifest
    so, sr = mo['settings']['seed'], mr['settings']['seed']
    _require(sr == so + DC_RERUN_SEED_OFFSET, f'the rerun seed {sr} is not {so} + 10')
    _require(mr.get('rerun') and mr['rerun']['of_seed'] == so, 'the rerun kernel is not a rerun '
             f'of seed {so}')
    F = sorted(int(b) for b in mr['rerun']['bins'])
    _require(F == sorted(mo['dc_checks']['failing_set_F']), f'the rerun bins {F} are not the '
             f'original\'s failing set {mo["dc_checks"]["failing_set_F"]}')
    for k in ('build_name', 'deck_sha256', 'delayed_families', 'meshes', 'tallies',
              'mesh_bin_order', 'normalization_basis', 'deck_variant', DECK_LABEL):
        _require(mo.get(k) == mr.get(k), f'the rerun differs from the original in {k}')
    _require(manifest_deck(mo) == manifest_deck(mr), 'the rerun is of another deck')
    dvar = mo.get('deck_variant')
    if dvar is not None or getattr(args, 'deck_record', None) is not None:
        spec_variant({'deck_variant': dvar}, args, 'delayed-columns merge')
    _require(mo['source']['energy_sha256'] == mr['source']['energy_sha256'],
             'the rerun energies differ')
    ot = {(t['bin'], t['material']): t for t in mo['source']['terms']}
    for t in mr['source']['terms']:
        q = ot.get((t['bin'], t['material']))
        _require(q is not None and all(q[x] == t[x] for x in ('r_lo', 'r_hi', 'z_lo', 'z_hi',
                                                                'volume_cm3', 'f')),
                 f'rerun term {t["bin"]}/{t["material"]} is not an original term')
    meshes = mo['meshes']
    p2 = meshes[DC_SOURCE_MESH]['prefix']
    s_o = np.asarray(o.load('source_share', DC_SOURCE_MESH, 'value'))
    s_r = np.asarray(r.load('source_share', DC_SOURCE_MESH, 'value'))
    Fa = np.asarray(F, dtype=np.intp)
    fac = np.zeros_like(s_o)
    fac[Fa] = s_o[Fa] / s_r[Fa]
    arrays = {}
    for stem, ax in DC_STEM_AXES.items():
        bax = ax.index('b')
        for stat in ('mean', 'std'):
            a = np.array(o.load_key(f'{p2}{stem}_{stat}'))
            b = np.asarray(r.load_key(f'{p2}{stem}_{stat}'))
            sl = [slice(None)] * a.ndim
            sl[bax] = Fa
            shape = [1] * a.ndim
            shape[bax] = Fa.size
            a[tuple(sl)] = b[tuple(sl)] * fac[Fa].reshape(shape)
            arrays[f'{p2}{stem}_{stat}'] = a
    mix = {}
    for key, m in meshes.items():
        if key == DC_SOURCE_MESH:
            continue
        p = m['prefix']
        nm = nesting_map(meshes[DC_SOURCE_MESH], m)
        touched = np.unique(nm[Fa])
        mix[key] = touched.tolist()
        for stem, ax in DC_STEM_AXES.items():
            axes = [j for j, c in enumerate(ax) if c in ('d', 'b')]
            agg_m = _moveaxis_sum(arrays[f'{p2}{stem}_mean'], axes, nm, m['n_bins'])
            agg_v = _moveaxis_sum(arrays[f'{p2}{stem}_std'] ** 2, axes, nm, m['n_bins'])
            mean = np.array(o.load_key(f'{p}{stem}_mean'))
            std = np.array(o.load_key(f'{p}{stem}_std'))
            bax = ax.index('b')
            sl = [slice(None)] * mean.ndim
            sl[bax] = touched
            mean[tuple(sl)] = agg_m[tuple(sl)]
            std[tuple(sl)] = np.sqrt(agg_v[tuple(sl)])
            arrays[f'{p}{stem}_mean'], arrays[f'{p}{stem}_std'] = mean, std
    nu2o = np.asarray(o.load_key(f'{p2}nu_fission_mean'))[:, Fa].sum()
    nu2m = arrays[f'{p2}nu_fission_mean'][:, Fa].sum()
    g = float(o.load_key('nu_fission_global_mean')) - float(nu2o) + float(nu2m)
    # the std of the global nu-fission is not recomputed after a merge (owner, 2026-11-07): the
    # columns are correlated, so neither a patched variance nor a root-sum-square is right; NaN
    # here and null in the manifest (readers.NAN_ALLOWED); an empty F leaves the original bit
    # for bit
    gsd = float('nan') if Fa.size else float(o.load_key('nu_fission_global_std'))
    arrays['nu_fission_global_mean'], arrays['nu_fission_global_std'] = np.array(g), np.array(gsd)
    n_o, n_r = int(mo['histories']), int(mr['histories'])
    hist = {int(b): float(s_r[b]) * n_r for b in F}
    vols = _dc_volumes(args.volumes)
    _require(vols['record']['sha256'] == mo['volume_record']['sha256'], 'another volume record')
    _dc_mesh_arrays(arrays, meshes, mo['source']['terms'], n_o, vols, hist)
    dc = dc_identities(arrays, meshes, mo['source']['terms'])
    out = Path(args.out_dir)
    P.refuse_existing(out, (DC_NPZ, MANIFEST))
    out.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out, arrays, False, npz_name=DC_NPZ,
                                                            h5_name=DC_NPZ + '.h5-unused')
    try:
        _require(not any(v != 0 for v in rt.values()), f'round trip {rt}')
        man = json.loads(json.dumps(mo))
        mapping = {k: max(float(v), float((mr['statepoint_mapping_check']['max_abs_diff'] or
                                           {}).get(k, math.inf)))
                   for k, v in mo['statepoint_mapping_check']['max_abs_diff'].items()}
        reader = {k: max(float(v), float((mr['statepoint_reader_cross_check']['max_abs_diff']
                                          or {}).get(k, math.inf)))
                  for k, v in mo['statepoint_reader_cross_check']['max_abs_diff'].items()}
        man.update({
            'generation_date': P.now(), 'dc_checks': dc, 'artifacts_sha256': digests,
            'round_trip': dict(rt, scope='serialization only: re-read file vs in-memory arrays'),
            'statepoint_mapping_check': {'max_abs_diff': mapping,
                                         'method': 'max over the original and rerun kernels\' '
                                                   'mapping checks (every merged value is a '
                                                   'scaled or aggregated mapped value)'},
            'statepoint_reader_cross_check': {'max_abs_diff': reader,
                                              'method': 'max over the two kernels\''},
            'tool': _tool_record_p2(), 'code_snapshot_at_export': C.code_snapshot(),
            'merge': {
                'rule': 'addendum 3.4: the born slices of F from the rerun, the rest from the '
                        'original, rescaled by s_orig/s_rerun (per-birth values of each run '
                        'kept); C1 born bins holding a bin of F (and the global nu-fission) '
                        'from the merged C2 means; their stds root-sum-squares (an independence '
                        'approximation); the global nu-fission std is not recomputed (NaN in '
                        'the npz when F is nonempty)',
                'nu_fission_global_std': None if Fa.size else float(gsd),
                'nu_fission_global_std_note': (
                    'not recomputed after a merge; rerun the kernel for it' if Fa.size else
                    'the original value (F is empty)'),
                'bins': F, 'factor_s_orig_over_s_rerun': {str(b): float(fac[b]) for b in F},
                'c1_born_bins_recomputed': mix,
                'original': {'manifest_sha256': o.manifest_sha256,
                             'npz_sha256': mo['artifacts_sha256'][DC_NPZ],
                             'path': str(Path(o.root).resolve()), 'seed': so, 'histories': n_o},
                'rerun': {'manifest_sha256': r.manifest_sha256,
                          'npz_sha256': mr['artifacts_sha256'][DC_NPZ],
                          'path': str(Path(r.root).resolve()), 'seed': sr, 'histories': n_r,
                          'build_name': mr.get('build_name'),
                          'statepoint_sha256': mr['statepoint_sha256'],
                          'run_info': mr['run_info'], 'spec': mr['spec'],
                          'run_record': mr['run_record'],
                          'source_share_in_rerun': {str(b): float(s_r[b]) for b in F}}}})
        text = _dumps(man)
        if mo.get('run_site') == 'necluster':
            text, _ident = _scrub_identity_text(text)
        finalize()
        P.write_atomic(out / MANIFEST, text)
    finally:
        cleanup()
    print(json.dumps({'merged': str(out), 'pass': dc['pass'],
                      'DC3_max_rel_se_C2': dc['DC3'][DC_SOURCE_MESH]['max_rel_se']}, indent=1))
    return 0 if all(dc['pass'].values()) else 1


# ------------------------------------------------------------------ compare (DC6a)

def _dc6a_eig(N, B, n_rep):
    """P_eig = sum_r N_r / sum_r B_r and its se (the replica sd of N_r / B_r,
    ddof 1, over sqrt(n_rep)), per bin. In a bin where a replica has B_r = 0 (no
    delayed-born births) that replica is left out of N_r / B_r and its sd: the se is
    the sd over the n_b replicas with B_r > 0 over sqrt(n_b), NaN when n_b < 2
    (TASK-20261124-03 M6); bins where every B_r > 0 keep the expression above bit
    for bit."""
    N, B = np.asarray(N, dtype=float), np.asarray(B, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        p_eig = N.sum(axis=0) / B.sum(axis=0)
        per_rep = N / B
        se = per_rep.std(axis=0, ddof=1) / math.sqrt(n_rep)
    zero = B == 0
    for b in np.flatnonzero(zero.any(axis=0)):
        keep = ~zero[:, b]
        n_b = int(keep.sum())
        se[b] = float(np.std(per_rep[keep, b], ddof=1)) / math.sqrt(n_b) if n_b >= 2 else np.nan
    return p_eig, se


def _dc6a_stats(p_p7, se_p7, p_eig, se_eig, sel) -> dict:
    """The reported statistics of r_b on the selected bins: signed median,
    95th percentile of |r_b| (numpy linear), mean, and the inverse-variance
    mean with its se (w_b = 1/se_r^2, se_r = (P_P7/P_eig) sqrt((se_P7/P_P7)^2
    + (se_eig/P_eig)^2)) over the selected bins whose se_r is finite and > 0
    (None when there is none). When it leaves bins out, their count is
    recorded as inverse_variance_bins_dropped (absent when none is dropped,
    so records without such bins keep their keys; TASK-20261124-03 M6)."""
    q = p_p7[sel] / p_eig[sel]
    rb = q - 1.0
    out = {'median_r': float(np.median(rb)) if rb.size else None,
           'p95_abs_r': float(np.percentile(np.abs(rb), 95)) if rb.size else None,
           'mean_r': float(np.mean(rb)) if rb.size else None,
           'inverse_variance_mean_r': None, 'inverse_variance_se': None}
    with np.errstate(divide='ignore', invalid='ignore'):
        se_r = q * np.sqrt((se_p7[sel] / p_p7[sel]) ** 2 + (se_eig[sel] / p_eig[sel]) ** 2)
    ok = np.isfinite(se_r) & (se_r > 0)
    if rb.size and bool(ok.any()):
        w = 1.0 / se_r[ok] ** 2
        out['inverse_variance_mean_r'] = float((w * rb[ok]).sum() / w.sum())
        out['inverse_variance_se'] = float(1.0 / math.sqrt(float(w.sum())))
    if int((~ok).sum()):
        out['inverse_variance_bins_dropped'] = int((~ok).sum())
    return out


DC6A_PER_BIRTH = ('per birth (owner 2026-10-22, after the results, REV-c36161c-01): B_r[b] = '
                  'sum_{t=1..6} C2_bt_birth_fraction_r[t, b], the delayed-born births in b per '
                  'source neutron (the P3 basis G = M diag(1/s))')
DC6A_ORIGINAL = ('original, preregistered (addendum 3.6), kept as history: B_r[b] = sum_M,r x '
                 'sum_{t=1..6} C2_bt_birth_fraction_r[t, b], sum_M,r as operator.py forms it; '
                 'this is the per-birth eigen column divided by sum_M,r')
DC6A_IV_NOTE = ('the inverse-variance mean is reported, added with the amendment and not '
                'preregistered: w_b = 1/se_r,b^2, se_r,b = (P_P7/P_eig) sqrt((se_P7/P_P7)^2 + '
                '(se_eig/P_eig)^2), mean = sum w r / sum w, se = 1/sqrt(sum w), on the same bins')


def dc6a(kernels: list, exports: list) -> dict:
    """DC6a (addendum 3.6 as amended 2026-10-22, reported): r_b = P_P7[b] /
    P_eig[b] - 1 on the fueled C2 bins with H_b >= 200, H_b = 1e7 x sum over
    the replicas of the delayed-born birth fractions of b; P_eig[b] = sum_r
    N_r[b] / sum_r B_r[b] (N_r: production per source neutron by delayed-born
    births in b, the born types 1..6 of C2_bt_nu_fission summed over dest;
    B_r: the delayed-born birth fractions of b, births per source neutron, so
    P_eig is per birth); P_P7[b] the mean over the kernels of column total /
    source share; the median of r_b, the 95th percentile of |r_b| (numpy
    linear), the mean, the inverse-variance mean, the count, and per bin r_b
    with both standard errors. The preregistered form, B_r = sum_M x the
    birth fractions (sum_M as operator.py forms it), is computed beside it
    under 'original'."""
    key = DC_SOURCE_MESH
    N, Bv, Bo, H, SM = [], [], [], [], []
    for ds in exports:
        _require(ds.manifest.get('histories_active') == DC6_HIST_PER_REPLICA,
                 f'{ds.root}: histories_active {ds.manifest.get("histories_active")} is not 1e7')
        nu = np.asarray(ds.load('bt_nu_fission', key), dtype=float)            # (t, d, b)
        de = np.asarray(ds.load('bt_delayed_nu_fission', key), dtype=float)    # (t, d, b, f)
        s = np.asarray(ds.load('bt_birth_fraction', key, 'value'), dtype=float)  # (i, d)
        prompt = np.clip(nu - de.sum(axis=3), 0.0, None)
        rows = np.vstack([prompt.sum(axis=(0, 2))[None, :], de.sum(axis=(0, 2)).T])
        sum_m = float(rows.sum())
        N.append(nu[1:].sum(axis=(0, 1)))
        Bv.append(s[1:].sum(axis=0))
        Bo.append(sum_m * s[1:].sum(axis=0))
        H.append(s[1:].sum(axis=0))
        SM.append(sum_m)
    N, Bv, Bo = np.asarray(N), np.asarray(Bv), np.asarray(Bo)
    Hb = DC6_HIST_PER_REPLICA * np.asarray(H).sum(axis=0)
    fu = np.asarray(exports[0].load('fueled_bins', key, 'value')) == 1
    sel = np.flatnonzero(fu & (Hb >= DC6_H_MIN))
    p_eig, se_eig = _dc6a_eig(N, Bv, len(exports))
    po_eig, seo_eig = _dc6a_eig(N, Bo, len(exports))
    cols, sds = [], []
    for k in kernels:
        share = np.asarray(k.load('source_share', key, 'value'), dtype=float)
        col = np.asarray(k.load('column_nu_fission', key), dtype=float)
        sd = np.asarray(k.load('column_nu_fission', key, 'std'), dtype=float)
        with np.errstate(divide='ignore', invalid='ignore'):
            cols.append(np.where(share > 0, col / np.where(share > 0, share, 1.0), np.nan))
            sds.append(np.where(share > 0, sd / np.where(share > 0, share, 1.0), np.nan))
    cols, sds = np.asarray(cols), np.asarray(sds)
    p_p7 = cols.mean(axis=0)
    se_p7 = np.sqrt((sds ** 2).sum(axis=0)) / len(kernels)
    rec = {'definition': dc6a.__doc__, 'mesh': key, 'n_bins': int(sel.size),
           'n_fueled': int(fu.sum()), 'H_min': DC6_H_MIN, 'denominator': DC6A_PER_BIRTH}
    rec.update(_dc6a_stats(p_p7, se_p7, p_eig, se_eig, sel))
    rec.update({
        'kernels': [{'path': str(Path(k.root).resolve()), 'manifest_sha256': k.manifest_sha256,
                     'seed': k.manifest['settings']['seed'],
                     'merged': k.manifest.get('merge') is not None} for k in kernels],
        'exports': [{'path': str(Path(d.root).resolve()), 'manifest_sha256': d.manifest_sha256,
                     'seed': d.seed, 'sum_M': SM[i]} for i, d in enumerate(exports)],
        'per_bin': [{'bin': int(b), 'r': float(p_p7[b] / p_eig[b] - 1.0),
                     'P_P7': float(p_p7[b]), 'se_P7': float(se_p7[b]),
                     'P_eig': float(p_eig[b]), 'se_eig': float(se_eig[b]),
                     'H_b': float(Hb[b])} for b in sel],
        'original': dict({'denominator': DC6A_ORIGINAL,
                          'note': 'P_P7, se_P7, H_b and the bins as the primary'},
                         **_dc6a_stats(p_p7, se_p7, po_eig, seo_eig, sel),
                         per_bin=[{'bin': int(b), 'r': float(p_p7[b] / po_eig[b] - 1.0),
                                   'P_eig': float(po_eig[b]), 'se_eig': float(seo_eig[b])}
                                  for b in sel]),
        'inverse_variance': DC6A_IV_NOTE,
        'amendment': {'finding': 'REV-c36161c-01', 'owner': '2026-10-22, after the results: '
                      '"Amend to per birth"', 'primary': 'per birth', 'kept': 'original'},
        'reading': 'reported: the size of approximation 1 (in-bin birth shape) plus '
                   'statistics; no threshold and no stop (addendum 3.6)'})
    return rec


def cmd_dc_compare(args) -> int:
    from msrnoise import tfm
    out = _fresh_dir(args.out_dir)
    ks = [_open_dc_kernel(k) for k in args.kernels]
    ex = [tfm.open_artifact(e) for e in args.exports]
    for d in ex:
        _require(d.key == ('TFM-MSRE P2', KIND_EIGEN_EXPORT, ARTIFACT_SCHEMA_VERSION),
                 f'{d.root}: producer {d.key} is not the MSRE eigenvalue export')
    decks = {manifest_deck(x.manifest) for x in [*ks, *ex]}     # P12a: kernels and exports
    _require(len(decks) == 1, f'the kernels and exports are of more than one deck: '
             f'{sorted(decks)}')
    rec = dc6a(ks, ex)
    rec.update({'kind': KIND_DC_COMPARE, 'task': TASK, 'phase': PHASE_P7, 'written': P.now(),
                'tool': _tool_record_p2()})
    _c3_label(rec, next(iter(decks)))
    _write_json(out / DC6_JSON, rec)
    _manifest(out, KIND_DC_COMPARE, [DC6_JSON], {'phase': PHASE_P7})
    keys = ('n_bins', 'median_r', 'p95_abs_r', 'mean_r', 'inverse_variance_mean_r',
            'inverse_variance_se')
    summary = {k: rec[k] for k in keys}
    summary['original'] = {k: rec['original'][k] for k in keys[1:]}
    print(json.dumps(summary))
    return 0


# ================================================================ CLI

# ===================================================== P10a: time-binned kernels (card A4)
# Card TASK-20261012-04, addendum 2026-11-11, A4 (owner Q10 yes 2026-11-11; Q51 (a), Q52, Q53,
# Q55 defaults): the continuous-energy fixed-source time-binned kernels of deck c2 on meshes C2
# and C1 with the P2 time edges, from a t = 0 source that is the union of the five P3 replicas'
# final banks, regenerated byte for byte on the cluster build (RB1-RB4).

PHASE_P10 = 'TFM-MSRE P10'
KIND_TK_BANKS = 'msre time-kernel bank record'
KIND_TK_SPEC = 'fixed source'          # msrnoise.tfm.validate's fixed-source chain reads this kind
TK_SPEC_NAME = 'msre time-kernel run spec'
KIND_TK_RUN = 'msre time-kernel run record'
KIND_TK_EXPORT = 'ce fixed-source kernel'                 # readers.TFM_MSRE_TIME_KERNEL
KIND_TK_COVERAGE = 'msre time-kernel coverage preflight'
TK_BANKS_JSON = 'tk_banks.json'
TK_SOURCE = 'source.h5'
TK_SPEC_JSON, TK_RUN_JSON = 'msre_tk_spec.json', 'msre_tk_run.json'
TK_NPZ = 'tfm_msre_time_kernel.npz'
TK_COVERAGE_JSON = 'coverage.json'
TK_RUN_INPUTS = (*P.RUN_INPUTS, TK_SOURCE)
P3_SEEDS = (1, 2, 3, 4, 5)
P3_EXPORTS_DIR = ROOT / '00runs' / 'msre-p3-r1-exports-full'
P3_RUNS_DIR = ROOT / '00runs' / 'msre-p3-r1-runs'
P7A_BANKS_DIR = ROOT / '00runs' / 'msre-p7a-r1-banks'
P7A_BANK_JSON_SHA256 = '4a04e55a2352cd9ae480fd80c9c7ba04ea3e049c63b6f7b03fba3f57bb39d21a'
P7A_BANK_NPZ_SHA256 = 'e17e41e80043e79e11e9a2eebffdf28855130851cc3a02c664a5bf619ce21fa8'
RB2_COUNTS = {1: 680, 2: 662, 3: 699, 4: 660, 5: 691}     # A4.3 RB2
RB1_SPEC = EIGEN_SPEC_JSON
TK_PILOT_SEED = 900                                         # A4.4
TK_SEEDS = (901, 902)                                       # A4.4
TK_BUDGETS = {'pilot': {'particles': 100000, 'batches': 20},          # A4.4: 1e5 x 20
              'production': {'batches': 100}}                         # A4.5: 100 x N/100
TK_N_MIN, TK_N_STEP = 10_000_000, 1_000_000                           # A4.5
TK_TIME_EDGES = {'A': (-8, -1, 10), 'B': (-9, -1, 40)}                # A4.4 (the P2 edges)
TK_MESH_TALLIES = {'tk_time_elem': (31, ('MeshBorn', 'Mesh', 'TimeA')),
                   'tk_mom_elem': (32, ('MeshBorn', 'Mesh', 'LifetimeMoment'))}
TK_GLOBAL_TALLIES = {'tk_time_glob': (33, ('TimeB',), ('nu-fission',)),
                     'tk_mom_glob': (34, ('LifetimeMoment',), ('nu-fission',)),
                     'tk_time_mom': (35, ('TimeB', 'LifetimeMoment'), ('nu-fission',)),
                     'tk_nxn': (36, (), ('(n,2n)', '(n,3n)', '(n,4n)'))}
# exported stem, OpenMC filter axes (first slowest) -> exported axes
TK_EXPORT = {'tk_time_elem': ('A', ('b', 'd', 'j'), ('d', 'b', 'j')),
             'tk_mom_elem': ('M', ('b', 'd', 'm'), ('m', 'd', 'b')),
             'tk_time_glob': ('hist_B', ('j',), ('j',)),
             'tk_mom_glob': ('global_moments', ('m',), ('m',)),
             'tk_time_mom': ('time_bin_moments_B', ('j', 'm'), ('m', 'j'))}
TK1_RTOL = 1e-12                       # A4.7 TK1 (TRIGA E1)
TK2_RTOL = 1e-10                       # A4.7 TK2 (TRIGA E2)
TK3_MAX = 1e-3                         # A4.7 TK3 (validate.NO_KERNEL_SHARE_MAX)
TK_COVERAGE_TARGET, TK_COVERAGE_MARGIN = 1e-3, 0.8         # A4.5 (P7c1: 0.8 x 1e-3)
TK5_EDGE_S = 1e-3                      # TK5: the share at and above 1 ms
CT2_LIMIT_S = 3.0 * 3600.0             # CT2 (Q53): proceed when P_seed <= 3.0 h
CT2_FACTOR, CT2_MAX_S = 1.25, 3.75 * 3600.0     # CT2: C = min(1.25 P_seed, 3.75 h)
CT1_CAP_S = 2.5 * 3600.0               # CT1: each bank rerun's cap gate (eigen run --cap-s)
CT3_LIMIT_S = 20.0 * 3600.0            # CT3 (Q53): 20 worker-hours (summed by the driver)
TK_RSS_LIMIT = 16e9                    # A4.6: the pilot's peak RSS against 16 GB
# copies of the strings msrnoise.tfm.readers registers for this producer
TK_NORMALIZATION = (
    'per source particle of the fixed-source run (t = 0 sites: the union of the final source '
    'banks of the five P3 replicas regenerated on the necluster build (seed order), each site '
    'with its banked weight, sampled uniformly by the file source): M[d, b] = s_b G[d, b] as in '
    'eigenvalue mode, s the union-bank birth distribution')
TK_LAYOUT = {
    'A': ('(dest, born, time bin of edges_A_s): nu-fission per source neutron produced in time '
          'bin [t_j, t_j+1) after birth (t = 0 source)'),
    'M': '(moment, dest, born) LifetimeMoment n = 0..2',
    'hist_B': '(time bin of edges_B_s,) global',
    'time_bin_moments_B': '(moment, time bin of edges_B_s)',
}
TK_CONVENTION = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
TK_TIME_EDGES_SOURCE = ('the P2 edges (card A4.4, Q52): A = tools/tfm_b.py time_edges(-8, -1, '
                        '10) (0, 1e-8..0.1 s at 10/decade, 72 edges), B = time_edges(-9, -1, '
                        '40) (global)')
TK_CONSISTENCY_NOTE = ('as tools/tfm_c.py _ce_consistency (TRIGA P7): fixed-source sigma is the '
                       'uncorrelated propagation of the M0/M1 (M2) tally sigmas (upper bound); '
                       'eigenvalue: the replica spread over the five P3 exports (se of the '
                       'mean, and the sd of the lowest seed); z = difference / sqrt(sum of '
                       'squares); dominant element = argmax of the lowest-seed export M0')
TK_SETTINGS_NOTE = ("the deck's settings.xml with run_mode fixed source, particles, batches, "
                    "seed, create_fission_neutrons false, the deck's source replaced by the "
                    "file source source.h5, inactive removed, output/tallies false; "
                    "temperature_* and resonance_scattering kept (the TRIGA CE fixed-source "
                    "precedent, tools/tfm_c.py ce_fs_generate); then the opt-in line "
                    "(one-element rule)")


def _tk_time_edges() -> dict:
    return {k: [float(x) for x in B.time_edges(*v)] for k, v in TK_TIME_EDGES.items()}


def tk_mesh_specs() -> dict:
    """C2 and C1 as eigen_mesh_specs (ids, filter ids, tally id bases)."""
    return eigen_mesh_specs()


def tk_tallies(meshes: dict, edges: dict) -> dict:
    """A4.4: per mesh [MeshBorn, Mesh, Time A] and [MeshBorn, Mesh, LifetimeMoment(2)] x
    nu-fission; globally [Time B], [LifetimeMoment(2)], [Time B, LifetimeMoment(2)] x
    nu-fission and (n,2n), (n,3n), (n,4n); the collision estimator set on every tally."""
    out = {}
    for key, mesh in meshes.items():
        for suffix, (off, kinds) in TK_MESH_TALLIES.items():
            out[f'{key}_{suffix}'] = {
                'id': mesh['tally_id_base'] + off, 'mesh': key, 'suffix': suffix,
                'filters': [C._filter_spec(k, mesh, N_FAMILIES,
                                           edges['A'] if k == 'TimeA' else None) for k in kinds],
                'scores': ['nu-fission'], 'estimator_xml': 'collision',
                'estimator_expected': 'collision'}
    for name, (tid, kinds, scores) in TK_GLOBAL_TALLIES.items():
        out[name] = {'id': tid, 'mesh': None, 'suffix': name,
                     'filters': [C._filter_spec(k, None, N_FAMILIES,
                                                edges['B'] if k == 'TimeB' else None)
                                 for k in kinds],
                     'scores': list(scores), 'estimator_xml': 'collision',
                     'estimator_expected': 'collision'}
    return out


SITE_BIN_RULE = ('the tool: on every axis bin i of edges e holds e[i] <= v < e[i + 1] '
                 '(searchsorted side right), so an interior edge goes to the upper bin and the '
                 'last edge is outside; OpenMC (CylindricalMesh, lower_bound_index, tfm-tallies '
                 '93628b560): an interior edge goes to the lower bin on every axis, the first edge '
                 'into bin 1 and the last edge into the last bin; the two rules differ only for a '
                 'coordinate on a grid line (owner OQ-12 (a), TASK-20261124-03 M4)')


def site_bins(bank, mesh: dict) -> np.ndarray:
    """Flat bin (d = ir + nr*(iphi + nphi*iz)) of every bank site on a cylindrical mesh
    descriptor; -1 outside. r = hypot(x - x0, y - y0), phi = atan2 in [0, 2 pi), z - z0;
    bin i of edges e holds e[i] <= v < e[i + 1] (searchsorted side='right'): an interior
    edge goes to the upper bin and a coordinate on the last edge is outside (-1). OpenMC's
    C++ binning (CylindricalMesh::get_index_in_direction, lower_bound_index, at tfm-tallies
    93628b560) puts an interior edge in the lower bin on every axis, the first edge in bin 1
    and the last edge in the last bin. The two rules differ only for a coordinate on a grid
    line (SITE_BIN_RULE)."""
    o = [float(x) for x in mesh['origin']]
    x = np.asarray(bank['r']['x'], dtype=float) - o[0]
    y = np.asarray(bank['r']['y'], dtype=float) - o[1]
    z = np.asarray(bank['r']['z'], dtype=float) - o[2]
    r = np.hypot(x, y)
    phi = np.mod(np.arctan2(y, x), TWO_PI)
    idx, inside = [], np.ones(r.shape, dtype=bool)
    for v, name in ((r, 'r_edges'), (phi, 'phi_edges'), (z, 'z_edges')):
        e = np.asarray(mesh[name], dtype=float)
        i = np.searchsorted(e, v, side='right') - 1
        inside &= (i >= 0) & (i < e.size - 1)
        idx.append(i)
    ir, ip, iz = idx
    flat = ir + int(mesh['nr']) * (ip + int(mesh['nphi']) * iz)
    return np.where(inside, flat, -1)


def site_bin_record(bank, meshes: dict) -> dict:
    """Per mesh: the bins holding >= 1 site (TK4's reference set), the count and the sites
    outside the mesh."""
    out = {}
    for key, m in meshes.items():
        b = site_bins(bank, m)
        has = np.zeros(int(m['n_bins']), dtype=bool)
        has[b[b >= 0]] = True
        out[key] = {'n_bins_with_sites': int(has.sum()), 'sites_outside': int(np.count_nonzero(
            b < 0)), 'bins_with_sites': np.flatnonzero(has).tolist()}
    return out


# ------------------------------------------------------------- banks (RB1-RB4)

def _tk_p3_run(seed: int, p3_dir: Path) -> dict:
    """Owl's P3 run record of a seed (a copy): the input pins of RB1 (the four XML from its
    run_info.json, the eigen spec's sha256) and the P3 state point pin."""
    info = json.loads((Path(p3_dir) / B.RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{p3_dir}: not a successful P3 run record')
    sp = (info.get('statepoints_sha256') or {}).get('statepoint.150.h5')
    _require(sp == P3_STATEPOINT_SHA256.get(seed), f'{p3_dir}: the state point pin {sp} is not '
             f'P3 seed {seed}\'s {P3_STATEPOINT_SHA256.get(seed)}')
    spec = Path(p3_dir) / RB1_SPEC
    return {'inputs_sha256': dict(info['inputs_sha256']), 'spec_sha256': P.sha256(spec),
            'statepoint_sha256': sp, 'wall_time_s': info.get('wall_time_s')}


def rb1_record(seed: int, run_dir: Path, p3: dict) -> dict:
    """RB1 on a finished bank rerun: the four XML inputs and the eigen spec equal P3's byte
    for byte (sha256), a successful tfm_b run on the necluster build at 12 threads with a
    passing pre-run check and preflight, one state point statepoint.150.h5 whose sha256 is
    the run record's."""
    run_dir = Path(run_dir)
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    run = json.loads((run_dir / EIGEN_RUN_JSON).read_text())
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    sps = info.get('statepoints_sha256') or {}
    sp = run_dir / 'statepoint.150.h5'
    sp_sha = P.sha256(sp) if sp.is_file() else None
    bor = (run.get('prerun_check') or {}).get('build_of_record') or {}
    checks = {
        'inputs_equal_p3': inputs == p3['inputs_sha256'] == info.get('inputs_sha256'),
        'spec_equal_p3': P.sha256(run_dir / RB1_SPEC) == p3['spec_sha256'],
        'run_info_success': info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
        'threads_12': info.get('OMP_NUM_THREADS') == RUN_THREADS,
        'run_record_pass': (run.get('kind') == KIND_EIGEN_RUN and run.get('error') is None
                            and (run.get('prerun_check') or {}).get('pass') is True
                            and (run.get('preflight') or {}).get('pass') is True),
        'build_necluster': (bor.get('name') == C.NECLUSTER_BUILD_NAME and bor.get('equal') is True
                            and C.binary_values(info.get('openmc_binary') or {})
                            == NAMED_BUILDS[C.NECLUSTER_BUILD_NAME]),
        'site_necluster': run.get('site') == 'necluster',
        'one_statepoint_150': list(sps) == ['statepoint.150.h5'] and sp_sha == sps.get(
            'statepoint.150.h5')}
    return {'seed': seed, 'run_dir': str(run_dir.resolve()), 'checks': checks,
            'pass': all(checks.values()), 'inputs_sha256': inputs,
            'statepoint_sha256': sp_sha, 'p3_statepoint_sha256': p3['statepoint_sha256'],
            'statepoint_equal_p3_file': sp_sha == p3['statepoint_sha256'],
            'wall_time_s': info.get('wall_time_s'), 'p3_wall_time_s': p3['wall_time_s'],
            'worker': run.get('site_label'), 'cap_gate': run.get('cap_gate'),
            'peak_rss_children_bytes': run.get('peak_rss_children_bytes'),
            'runtime_libraries_digest': _libs_digest(run.get('runtime_libraries'))}


def _libs_digest(libs) -> str | None:
    """sha256 of the (name, sha256) list of a runtime_libraries record (None when absent)."""
    if not isinstance(libs, dict) or not isinstance(libs.get('libraries'), list):
        return None
    rows = [[x.get('name'), x.get('sha256')] for x in libs['libraries']]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def read_rerun_bank(sp_path: Path, sha: str) -> dict:
    """A rerun's final bank, read only (h5py) after its sha256 equals the run record's; the
    attributes source_present and secondary_birth_inheritance, the bank and k_combined (the
    state point's dataset k_combined, [mean, sd])."""
    import h5py
    sp_path = Path(sp_path)
    _require(P.sha256(sp_path) == sha, f'{sp_path}: sha256 differs from the run record')
    with h5py.File(sp_path, 'r') as f:
        def attr(name):
            return int(np.asarray(f.attrs[name]).item()) if name in f.attrs else None
        present, sbi = attr('source_present'), attr(C.OPT_IN_TAG)
        _require('source_bank' in f, f'{sp_path}: no source_bank')
        bank = f['source_bank'][()]
        k = [float(x) for x in np.asarray(f['k_combined'][()]).ravel()] \
            if 'k_combined' in f else None
    _require(k is not None and len(k) == 2, f'{sp_path}: no k_combined')
    _require(P.sha256(sp_path) == sha, f'{sp_path}: sha256 changed while it was read')
    return {'source_present': present, 'secondary_birth_inheritance': sbi, 'bank': bank,
            'k_combined': k}


def load_p7a_banks(d=P7A_BANKS_DIR) -> dict:
    """The P7a bank record of record (RB2's reference): bank_energies.json and .npz by their
    sha256 pins; per seed E, wgt, delayed_group in bank order."""
    d = Path(d)
    _require(P.sha256(d / BANK_JSON) == P7A_BANK_JSON_SHA256, f'{d / BANK_JSON}: not the P7a '
             f'bank record {P7A_BANK_JSON_SHA256}')
    _require(P.sha256(d / BANK_NPZ) == P7A_BANK_NPZ_SHA256, f'{d / BANK_NPZ}: not the P7a bank '
             f'arrays {P7A_BANK_NPZ_SHA256}')
    out = {}
    with np.load(d / BANK_NPZ) as z:
        for s in P3_SEEDS:
            out[s] = {k: np.asarray(z[f'{k}_seed{s}']) for k in ('E', 'wgt', 'delayed_group')}
    return out


def delayed_sites(bank) -> dict:
    """The delayed-born sites of a bank in bank order, as P7a's banks wrote them: E and wgt
    float64, delayed_group int32, sites with delayed_group >= 1."""
    dg = np.asarray(bank['delayed_group'])
    sel = dg >= 1
    return {'E': np.asarray(bank['E'], dtype=float)[sel],
            'wgt': np.asarray(bank['wgt'], dtype=float)[sel],
            'delayed_group': dg[sel].astype(np.int32)}


def rb2_record(seed: int, bank, ref: dict) -> dict:
    """RB2 (A4.3): the delayed-born sites of the rerun bank (bank order) equal the P7a arrays
    of the seed bitwise (dtype, values and bytes), with the count of record."""
    new = delayed_sites(bank)
    fields = {}
    for k in ('E', 'wgt', 'delayed_group'):
        a, b = new[k], np.asarray(ref[k])
        fields[k] = bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
                         and a.tobytes() == b.tobytes())
    n = int(new['E'].size)
    counts = {'rerun': n, 'p7a': int(np.asarray(ref['E']).size), 'of_record': RB2_COUNTS[seed]}
    ok = all(fields.values()) and n == counts['p7a'] == counts['of_record']
    return {'seed': seed, 'fields_bitwise': fields, 'counts': counts, 'pass': bool(ok),
            'rule': 'RB2: E, wgt, delayed_group of the sites with delayed_group >= 1, in bank '
                    'order, equal to the P7a per-seed arrays bitwise; counts 680, 662, 699, 660, '
                    '691 (seeds 1-5)'}


def _p3_export_k(p3_exports: Path, seed: int) -> list | None:
    m = _json_object(Path(p3_exports) / f'seed{seed}' / MANIFEST) or {}
    k = (m.get('statepoint_metadata') or {}).get('k_combined')
    return k if isinstance(k, list) and len(k) == 2 else None


def write_union_source(banks: list, out: Path) -> dict:
    """RB4: source.h5 = the banks concatenated in the given (seed) order at t = 0, every other
    site field preserved; read back and compared as tools/tfm_c.py:1686-1697 does (fields
    other than time equal, time all 0.0, the version attribute present, the length)."""
    import h5py
    import openmc
    _require(all(b.dtype == banks[0].dtype for b in banks), 'bank dtypes differ')
    bank = np.concatenate(banks)
    parts = [openmc.SourceParticle(r=tuple(s['r']), u=tuple(s['u']), E=float(s['E']), time=0.0,
                                   wgt=float(s['wgt']), delayed_group=int(s['delayed_group']),
                                   surf_id=int(s['surf_id']), particle=int(s['particle']))
             for s in bank]
    tmp = Path(out).with_name(Path(out).name + '.partial')
    openmc.write_source_file(parts, tmp)
    with h5py.File(tmp, 'r') as f:
        attrs = {k: (v.tolist() if hasattr(v, 'tolist') else
                     v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        back = f['source_bank'][()]
    same = {fld: bool(np.array_equal(back[fld], bank[fld])) for fld in bank.dtype.names
            if fld != 'time'}
    ok = ('version' in attrs and all(same.values()) and len(back) == len(bank)
          and bool(np.all(back['time'] == 0.0)))
    if not ok:
        tmp.unlink()
        raise ValueError(f'source.h5 does not preserve the union bank: {same}, attrs {attrs}')
    tmp.replace(out)
    return {'n_sites': int(len(bank)), 'fields_preserved': same, 'time': 'all 0.0',
            'attrs': attrs, 'sha256': P.sha256(out), 'bank': bank,
            'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
            'total_weight': float(np.sum(bank['wgt']))}


def cmd_tk_banks(args) -> int:
    site = _dc_site(args, local_ok=True)
    if site['site'] == 'necluster':
        _require(args.tree_commit and args.tree_archive_sha256,
                 '--site necluster needs --tree-commit and --tree-archive-sha256 (A4.2)')
        with _host_label(site['site_label']):
            return _tk_banks(args, site)
    return _tk_banks(args, site)


def _tk_banks(args, site: dict) -> int:
    if getattr(args, 'run', None):        # P12a: deck c3, the production runs read in place
        _require(not args.rerun, '--run (deck c3, in place) and --rerun (deck c2, P10a) '
                 'exclude each other')
        return _tk_banks_c3(args, site)
    _require(args.rerun, 'time-kernels banks needs --rerun SEED RUN_DIR P3_RUN_DIR (deck c2) '
             'or --run SEED RUN_DIR with --dc-banks (deck c3)')
    _require(getattr(args, 'dc_banks', None) is None
             and getattr(args, 'dc_banks_sha256', None) is None,
             '--dc-banks belongs to --run (deck c3); deck c2 checks RB2 against P7a\'s banks')
    items = []
    for seed, run_dir, p3_dir in args.rerun:
        _require(not _labelled_c3(Path(run_dir) / EIGEN_SPEC_JSON),
                 f'--rerun {run_dir}: not a run of deck c2 (it is labelled c3; a c3 run is read in place: '
                 '--run)')
        items.append((int(seed), Path(run_dir), Path(p3_dir)))
    seeds = [s for s, _, _ in items]
    _require(len(set(seeds)) == len(seeds), f'--rerun seeds {seeds} repeat')
    _require(set(seeds) <= set(P3_SEEDS), f'--rerun seeds {seeds}: the P3 seeds are {P3_SEEDS}')
    items.sort()
    ref = load_p7a_banks(args.p7a_banks)
    out = _fresh_dir(args.out_dir)
    per, banks = [], []
    for seed, run_dir, p3_dir in items:
        p3 = _tk_p3_run(seed, p3_dir)
        rb1 = rb1_record(seed, run_dir, p3)
        _require(rb1['statepoint_sha256'] is not None, f'{run_dir}: no statepoint.150.h5')
        r = read_rerun_bank(run_dir / 'statepoint.150.h5', rb1['statepoint_sha256'])
        rb2 = rb2_record(seed, r['bank'], ref[seed])
        k3 = _p3_export_k(args.p3_exports if args.p3_exports is not None else P3_EXPORTS_DIR,
                          seed)
        kz = None
        if k3 is not None:
            sig = math.hypot(r['k_combined'][1], k3[1])
            kz = {'k_rerun': r['k_combined'], 'k_p3': k3,
                  'difference': r['k_combined'][0] - k3[0], 'combined_sigma': sig,
                  'difference_over_sigma': (r['k_combined'][0] - k3[0]) / sig if sig > 0
                  else None}
        rb3 = {'source_present': r['source_present'],
               'secondary_birth_inheritance': r['secondary_birth_inheritance'],
               'sites': int(len(r['bank'])), 'k_combined': kz,
               'pass': bool(r['source_present'] == 1 and r['secondary_birth_inheritance'] == 1
                            and int(len(r['bank'])) == P3_BANK_SITES)}
        per.append({'seed': seed, 'RB1': rb1, 'RB2': rb2, 'RB3': rb3})
        banks.append(r['bank'])
    src = write_union_source(banks, out / TK_SOURCE)
    meshes = tk_mesh_specs()
    full = [s for s, _, _ in items] == list(P3_SEEDS)
    rb = {'RB1': all(p['RB1']['pass'] for p in per), 'RB2': all(p['RB2']['pass'] for p in per),
          'RB3': all(p['RB3']['pass'] for p in per), 'RB4': True, 'all_five_seeds': full}
    of_record = bool(site['site'] == 'necluster' and all(rb.values()))
    rec = {'kind': KIND_TK_BANKS, 'task': TASK, 'phase': PHASE_P10,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'of_record': of_record,
           **{k: site[k] for k in ('site', 'site_label', 'worker_index', 'env_record')},
           'host': _host_record(), 'interpreter': interpreter_record(),
           'tree': _tree_record(args), 'tool': _tool_record_p2(),
           'p7a_bank_record': {'json_sha256': P7A_BANK_JSON_SHA256,
                               'npz_sha256': P7A_BANK_NPZ_SHA256},
           'per_seed': per, 'checks': rb,
           'source_file': {'name': TK_SOURCE, 'sha256': src['sha256'], 'n_sites': src['n_sites'],
                           'composition': 'the final banks of the five reruns, concatenated in '
                                          'seed order (1..5), bank order within a seed',
                           'seeds': [s for s, _, _ in items],
                           'statepoint_sha256': [p['RB1']['statepoint_sha256'] for p in per],
                           'p3_statepoint_sha256': [p['RB1']['p3_statepoint_sha256']
                                                    for p in per],
                           'fields_preserved': src['fields_preserved'], 'time': src['time'],
                           'attrs': src['attrs'], 'delayed_sites': src['delayed_sites'],
                           'total_weight': src['total_weight'],
                           'site_bins': {k: {kk: v[kk] for kk in ('n_bins_with_sites',
                                                                   'sites_outside')}
                                         for k, v in site_bin_record(src['bank'],
                                                                     meshes).items()}},
           'rules': {'RB1': 'inputs (4 XML) and the eigen spec equal P3\'s byte for byte; a '
                            'successful run on the necluster build, 12 threads, one state point',
                     'RB2': per[0]['RB2']['rule'] if per else None,
                     'RB3': 'source_present 1, the opt-in attribute 1, 1e5 sites; k_combined '
                            'against P3\'s export (difference over the combined sigma, reported)',
                     'RB4': 'source.h5 = the five banks in seed order at t = 0, every other '
                            'field preserved (read back)'},
           'written': P.now()}
    _write_json_run(out / TK_BANKS_JSON, rec)
    print(json.dumps({'banks': _shown_path(out, necluster=site['site'] == 'necluster'),
                      'checks': rb, 'of_record': of_record, 'source_sha256': src['sha256']}))
    return 0 if all(rb.values()) else 1


def load_tk_bank_record(path, sha256: str) -> dict:
    """The P10 bank record (tk_banks.json, sha256 pinned): RB1-RB4 passed on all five seeds;
    source.h5 next to it with the recorded sha256."""
    d = Path(path)
    j = d / TK_BANKS_JSON
    _require(j.is_file() and P.sha256(j) == sha256, f'{j}: not the bank record {sha256}')
    rec = json.loads(j.read_text())
    _require(rec.get('kind') == KIND_TK_BANKS and rec.get('phase') == PHASE_P10,
             f'{j}: kind {rec.get("kind")!r}, phase {rec.get("phase")!r}')
    _require(all((rec.get('checks') or {}).get(k) for k in ('RB1', 'RB2', 'RB3', 'RB4',
                                                            'all_five_seeds')),
             f'{j}: RB1-RB4 did not all pass on the five seeds ({rec.get("checks")}); a stop '
             'for the owner')
    src = d / TK_SOURCE
    _require(src.is_file() and P.sha256(src) == rec['source_file']['sha256'],
             f'{src} differs from the bank record')
    return {'path': _rel(j), 'sha256': sha256, 'of_record': rec['of_record'],
            'source': src, 'source_file': rec['source_file'], 'deck': artifact_deck(rec)}


# -------------------------------------------------------------------- generate

def _file_source_element():
    import openmc
    src = ET.fromstring(B._xml_tostring(openmc.FileSource(TK_SOURCE).to_xml_element()))
    if src.get('file') is not None:
        src.set('file', TK_SOURCE)
    elif src.find('file') is not None:
        src.find('file').text = TK_SOURCE
    else:
        raise ValueError('cannot locate the file name in the FileSource XML element')
    return src


def load_tk_coverage(path, sha256: str) -> dict:
    """A coverage record (coverage.json, sha256 pinned) whose CT2 reads proceed."""
    p = Path(path)
    p = p / TK_COVERAGE_JSON if p.is_dir() else p
    _require(p.is_file() and P.sha256(p) == sha256, f'{p}: not the coverage record {sha256}')
    rec = json.loads(p.read_text())
    _require(rec.get('kind') == KIND_TK_COVERAGE and rec.get('phase') == PHASE_P10,
             f'{p}: kind {rec.get("kind")!r}')
    ct2 = rec.get('CT2') or {}
    _require(ct2.get('proceed') is True, f'{p}: CT2 does not proceed ({ct2.get("P_seed_s")} s '
             f'> {CT2_LIMIT_S} s): a stop for the owner')
    n = int(rec['N_seed'])
    _require(n >= TK_N_MIN and n % TK_N_STEP == 0, f'{p}: N_seed {n} is not a multiple of '
             f'{TK_N_STEP} >= {TK_N_MIN}')
    return {'path': _rel(p), 'sha256': sha256, 'N_seed': n, 'CT2': ct2}


def cmd_tk_generate(args) -> int:
    deck = Path(args.deck)
    label, dr = deck_of_record(deck)            # c2 (unchanged) or c3 (P12a), by sha256
    seed = int(args.seed)
    cov = None
    if args.budget == 'pilot':
        _require(args.coverage is None and args.coverage_sha256 is None,
                 '--coverage belongs to the production budget')
        budget = dict(TK_BUDGETS['pilot'])
    else:
        _require(args.coverage and args.coverage_sha256, 'the production budget takes N from '
                 'the coverage record: --coverage and --coverage-sha256 (A4.5)')
        cov = load_tk_coverage(args.coverage, args.coverage_sha256)
        n = cov['N_seed']
        nb = TK_BUDGETS['production']['batches']
        _require(n % nb == 0, f'N {n} is not divisible by {nb} batches')
        budget = {'particles': n // nb, 'batches': nb}
    budget['histories_total'] = budget['particles'] * budget['batches']
    pins = C.resolve_build_pins(C.NECLUSTER_BUILD_NAME, None)
    got = {k: pins[k] for k in C.BUILD_KEYS}
    _require(got == NAMED_BUILDS[C.NECLUSTER_BUILD_NAME], f'the necluster pins {got} are not '
             'the build of record')
    banks = load_tk_bank_record(args.banks, args.banks_sha256)
    _require(banks['deck'] == label, f'the time-kernel bank record is of the deck '
             f'{banks["deck"]}, the deck is {label}')
    out = _fresh_dir(args.out_dir)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out / n)
        _require(P.sha256(out / n) == DECK_PINS[label][n], f'copy of {n} differs from the deck')
    shutil.copyfile(banks['source'], out / TK_SOURCE)
    _require(P.sha256(out / TK_SOURCE) == banks['source_file']['sha256'],
             'copy of source.h5 differs from the bank record')
    dset = ET.parse(deck / 'settings.xml').getroot()
    for tag in ('seed', 'create_fission_neutrons', C.OPT_IN_TAG):
        _require(dset.find(tag) is None, f'deck settings already set <{tag}>; refusing')
    values = {'run_mode': 'fixed source', 'particles': budget['particles'],
              'batches': budget['batches'], 'seed': seed, 'create_fission_neutrons': 'false'}
    B._write_settings(deck / 'settings.xml', out / 'settings.xml', values, remove=('inactive',),
                      replace={'source': _file_source_element()})
    opt = C.write_opt_in(out / 'settings.xml', 'on')
    meshes = tk_mesh_specs()
    edges = _tk_time_edges()
    tallies = tk_tallies(meshes, edges)
    _, tobj = build_eigen_tallies({'meshes': meshes, 'tallies': tallies})
    tobj.export_to_xml(str(out / 'tallies.xml'))
    of_record = bool(args.budget == 'production' and seed in TK_SEEDS and banks['of_record'])
    spec = {'kind': KIND_TK_SPEC, 'spec_name': TK_SPEC_NAME, 'task': TASK, 'phase': PHASE_P10,
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'energy_mode': ENERGY_MODE,
            'budget_name': args.budget, 'budget': budget, 'of_record': of_record,
            'pilot': args.budget == 'pilot', 'label': args.label,
            'seeds_of_record': list(TK_SEEDS), 'pilot_seed': TK_PILOT_SEED,
            'settings': {'run_mode': 'fixed source', 'energy_mode': ENERGY_MODE,
                         'particles': budget['particles'], 'batches': budget['batches'],
                         'seed': seed, 'create_fission_neutrons': False, 'time': 0.0},
            'settings_changes': dict(values, inactive='removed', source='file source.h5 (t = 0 '
                                     'sites, the union bank)', note=TK_SETTINGS_NOTE),
            'settings_opt_in': opt, 'secondary_birth_inheritance': True,
            'meshes': meshes, 'tallies': tallies, 'mesh_bin_order': CYL_FLAT_INDEX,
            'time_edges': edges, 'time_edges_source': TK_TIME_EDGES_SOURCE,
            'normalization_basis': TK_NORMALIZATION, 'score_semantics': C.SCORE_SEMANTICS,
            'delayed_families': N_FAMILIES,
            'deck_dir': str(deck.resolve()), 'deck_sha256': P.deck_sha256(deck),
            'deck_sha256_definition': B.DECK_SHA_DEFINITION,
            'deck': {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins')},
            'build_name': C.NECLUSTER_BUILD_NAME, 'expected_build': got, 'build_record': None,
            'build_source': pins.get('source'),
            'cross_sections_expected_sha256': C.XS_SHA256, 'threads_expected': RUN_THREADS,
            'source_file': dict(banks['source_file'], path=TK_SOURCE),
            'bank_record': {k: banks[k] for k in ('path', 'sha256', 'of_record')},
            'coverage_record': cov}
    spec['tally_memory'] = C.tally_layout({'meshes': meshes, 'tallies': tallies})
    spec.update({'inputs_sha256': {n: P.sha256(out / n) for n in TK_RUN_INPUTS},
                 'generated': P.now(), 'host': platform.node(), 'tool': _tool_record_p2()})
    if label == 'c3':                     # P12a: c2's rule, deck c3 and c3 banks
        spec.update(c3_spec_entry())
    _write_json(out / TK_SPEC_JSON, spec)
    print(json.dumps({'run_dir': str(out), 'budget': args.budget, 'seed': seed,
                      'particles': budget['particles'], 'batches': budget['batches'],
                      'of_record': of_record}))
    return 0


# ------------------------------------------------------------------ run (CT2)

def _load_tk_spec(run_dir: Path) -> dict:
    p = Path(run_dir) / TK_SPEC_JSON
    _require(p.is_file(), f'{run_dir} is not a time-kernel run directory (no {TK_SPEC_JSON})')
    spec = json.loads(p.read_text())
    _require(spec.get('kind') == KIND_TK_SPEC and spec.get('phase') == PHASE_P10
             and spec.get('spec_name') == TK_SPEC_NAME,
             f'{p}: kind {spec.get("kind")!r}, phase {spec.get("phase")!r}')
    return spec


def tk_projection(spec: dict, project_from: Path) -> dict:
    """CT2: P_seed = histories / the pilot's active rate + the pilot's initialization time."""
    scan = _scan_log(Path(project_from) / B.RUN_LOG)
    rate = scan['rates_particles_per_s'].get('active')
    init = scan['times_s'].get('Total time for initialization')
    _require(rate and init is not None, f'{project_from}: no active rate or initialization time '
             'in its log')
    n = spec['budget']['particles'] * spec['budget']['batches']
    return {'histories': n, 'rate_active_per_s': rate, 'initialization_s': init,
            'projection_s': n / rate + init, 'projected_from': str(project_from)}


def cmd_tk_run(args) -> int:
    run_dir = Path(args.run_dir).resolve()
    spec = _load_tk_spec(run_dir)
    _require(Path(args.openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    _require(not (run_dir / TK_RUN_JSON).exists(), f'{run_dir / TK_RUN_JSON} exists (append-only)')
    inputs = {n: P.sha256(run_dir / n) for n in TK_RUN_INPUTS}
    _require(inputs == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    site = _dc_site(args, local_ok=False)
    _require(site['site'] == 'necluster', 'time-kernels run: --site necluster only (A4.2: no '
             'tnas)')
    _require(args.tree_commit and args.tree_archive_sha256,
             '--site necluster needs --tree-commit and --tree-archive-sha256 (A4.2)')
    with _host_label(site['site_label']):
        return _tk_run(args, run_dir, spec, site)


def _tk_run(args, run_dir: Path, spec: dict, site: dict) -> int:
    rec = {'kind': KIND_TK_RUN, 'task': TASK, 'phase': PHASE_P10, 'run_dir': str(run_dir),
           'budget_name': spec['budget_name'], 'of_record': spec['of_record'], **site,
           'host': _host_record(), 'interpreter': interpreter_record(), 'tree': _tree_record(args),
           'tool': _tool_record_p2(), 'started': P.now()}
    _c3_label(rec, spec_deck(spec))
    _require(os.environ.get('OPENBLAS_NUM_THREADS') == RUN_THREADS,
             f'OPENBLAS_NUM_THREADS must be {RUN_THREADS} (card D1)')
    _require(rec['tree']['msrnoise_under_tree'], f'msrnoise is imported from '
             f'{rec["tree"]["msrnoise_file"]}, not from this tree (PYTHONPATH=<tree>/src)')
    name, want = spec_build(spec)
    _require(name == C.NECLUSTER_BUILD_NAME, f'the spec names the build {name!r}, not necluster')
    rec['build_name'] = name
    binary, chk = C.prerun_check(run_dir, args.openmc_binary, spec['expected_build'])
    chk['build_of_record'] = {'name': name, 'expected': want,
                              'equal': C.binary_values(binary) == want}
    rec['prerun_check'] = chk
    _require(chk['pass'] and chk['build_of_record']['equal'],
             f'pre-run check fails (the build {name!r}, threads or cross sections): {chk}')
    libs = runtime_libraries(binary.get('resolved') or binary['path'])
    rec['runtime_libraries'] = libs
    _require(libs['ok'], f'the runtime libraries of {binary["path"]} could not all be resolved '
             f'by ldd: {json.dumps(libs)[:600]}')
    if args.cap_s is not None:
        _require(args.project_from, '--cap-s needs --project-from (the pilot run directory)')
        proj = tk_projection(spec, Path(args.project_from))
        gate = dict(proj, prior_wall_s=float(args.prior_wall_s), cap_s=float(args.cap_s),
                    site=site['site'],
                    rule='CT2 (card A4.6): not started when the worker time so far '
                         '(--prior-wall-s) plus this run\'s projection (histories / the pilot\'s '
                         'active rate + its initialization time) exceeds the cap C = min(1.25 '
                         'P_seed, 3.75 h)')
        gate['pass'] = bool(float(args.prior_wall_s) + proj['projection_s'] <= float(args.cap_s))
        if site.get('packed'):
            packed_cap(gate, proj['projection_s'])
        rec['cap_gate'] = gate
        if not gate['pass']:
            rec['refused'] = 'cap gate'
            _write_json_run(_refusal_path(run_dir), rec)
            raise Refused(f'not started: {json.dumps(gate)}')
    pf = preflight_cluster(args.preflight_wait_s, packed=bool(site.get('packed')))
    rec['preflight'] = pf
    if not pf['pass']:
        rec['refused'] = 'preflight'
        _write_json_run(_refusal_path(run_dir), rec)
        raise Refused(f'preflight not clear: {json.dumps(pf)[:600]}')
    rec['data_files'] = data_files_hash(run_dir / 'materials.xml',
                                        Path(chk['cross_sections']['path']))
    t0 = time.monotonic()
    err = None
    try:
        B.run(run_dir, binary['path'], chk['cross_sections']['path'])
    except Exception as exc:      # noqa: BLE001  (recorded, then re-raised)
        err = exc
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rec['log_host_scrub'] = _finalize_log(run_dir / B.RUN_LOG, site['site_label'])
    rec['log_host_names_replaced'] = rec['log_host_scrub']['replaced']
    rec['run_info_identity_scrub'] = _scrub_identity_file(run_dir / B.RUN_INFO)
    rss = raw * 1024
    rec.update({'wall_time_s_wrapper': time.monotonic() - t0, 'peak_rss_children_bytes': rss,
                'peak_rss_method': 'resource.getrusage(RUSAGE_CHILDREN).ru_maxrss x 1024 after '
                                   'the OpenMC child exited',
                'memory': {'peak_rss_bytes': rss, 'limit_bytes': TK_RSS_LIMIT,
                           'within_limit': bool(rss <= TK_RSS_LIMIT),
                           'rule': 'A4.6: the pilot\'s peak RSS against 16 GB (1.6e10 bytes); '
                                   'recorded; above, the operator stops (the tool does not '
                                   'refuse)'},
                'loadavg_end': list(os.getloadavg()), 'finished': P.now(),
                'log': _scan_log(run_dir / B.RUN_LOG),
                'error': None if err is None else f'{type(err).__name__}: {err}'})
    _write_json_run(run_dir / TK_RUN_JSON, rec)
    if err is not None:
        raise err
    print(f'run finished: {_shown_path(run_dir, necluster=True)}')
    return 0


def _load_tk_run(run_dir: Path):
    """(info, spec, run record, statepoint, sha256) of a finished time-kernel run."""
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{run_dir / B.RUN_INFO} is not the record of a successful tfm_b run')
    spec = _load_tk_spec(run_dir)
    run = json.loads((run_dir / TK_RUN_JSON).read_text())
    _require(run.get('kind') == KIND_TK_RUN and (run.get('prerun_check') or {}).get('pass')
             and (run.get('preflight') or {}).get('pass') and run.get('error') is None,
             f'{run_dir / TK_RUN_JSON}: not a passing time-kernel run record')
    inputs = {n: P.sha256(run_dir / n) for n in TK_RUN_INPUTS}
    _require(inputs == spec['inputs_sha256'], f'run inputs in {run_dir} changed after generation')
    _require(info['inputs_sha256'] == {n: inputs[n] for n in P.RUN_INPUTS}
             and (info.get('extra_inputs_sha256') or {}).get(TK_SOURCE) == inputs[TK_SOURCE],
             f'run inputs in {run_dir} differ from the run record')
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir / B.RUN_INFO} records {len(sps)} statepoints')
    sp = run_dir / sps[0]
    sha = P.sha256(sp)
    _require(sha == info['statepoints_sha256'][sps[0]], f'{sp} differs from the run record')
    return info, spec, run, sp, sha


# ------------------------------------------------------- export (TK1, TK2, TK4, TK5)

def tk_p3_exports(dirs, deck: str = 'c2', statepoints: dict | None = None) -> list:
    """The five P3 replica exports (TFM-MSRE P2 ce eigenvalue export, build necluster), each
    npz equal to its manifest's sha256 and its state point the P3 pin of its seed; sorted by
    seed, seeds 1-5 distinct, one deck. Deck c3 (P12a): the five c3 production exports, each
    labelled c3 and its state point the one the kernel's bank record names for its seed
    (statepoints {seed: sha256})."""
    _require(deck in ('c2', 'c3'), f'deck {deck!r}')
    recs = []
    for e in dirs:
        d = Path(e).resolve()
        man = json.loads((d / MANIFEST).read_text())
        key = (man.get('phase'), man.get('kind'), man.get('artifact_schema_version'))
        _require(key == (PHASE_P2, KIND_EIGEN_EXPORT, ARTIFACT_SCHEMA_VERSION),
                 f'{d}: producer {key} is not the TFM-MSRE P2 eigen export')
        _require(man.get('build_name') == C.NECLUSTER_BUILD_NAME, f'{d}: build_name '
                 f'{man.get("build_name")!r} is not necluster')
        npz = d / EXPORT_NPZ
        sha = P.sha256(npz)
        _require(sha == (man.get('artifacts_sha256') or {}).get(EXPORT_NPZ),
                 f'{npz} differs from its manifest')
        seed = int(man['budget']['seed'])
        _require(manifest_deck(man) == deck, f'{d}: an export of the deck {manifest_deck(man)}, '
                 f'the kernel is of the deck {deck}')
        pins = P3_STATEPOINT_SHA256 if deck == 'c2' else (statepoints or {})
        _require(man.get('statepoint_sha256') == pins.get(seed),
                 f'{d}: the state point is not P3 seed {seed}\'s' if deck == 'c2' else
                 f'{d}: the state point is not the one the c3 bank record names for seed {seed}')
        recs.append({'dir': str(d), 'seed': seed, 'manifest_sha256': P.sha256(d / MANIFEST),
                     'npz_sha256': sha, 'deck_sha256': man.get('deck_sha256'),
                     'statepoint_sha256': man['statepoint_sha256'], 'manifest': man})
    recs.sort(key=lambda r: r['seed'])
    _require([r['seed'] for r in recs] == list(P3_SEEDS), f'P3 export seeds '
             f'{[r["seed"] for r in recs]} are not {list(P3_SEEDS)}')
    _require(len({r['deck_sha256'] for r in recs}) == 1, 'P3 exports of more than one deck')
    return recs


def _p3_m0(recs: list, mesh: str) -> dict:
    out = {}
    for r in recs:
        with np.load(Path(r['dir']) / EXPORT_NPZ) as z:
            out[r['seed']] = np.asarray(z[f'{mesh}_nu_fission_mom_mean'], dtype=float)
    return out


def _ratio_sigma(n1, s1, n0, s0) -> float:
    return abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2)


def tk_consistency(M, Ms, em: dict) -> dict:
    """TK5 (reported): eigen against fixed-source moment consistency on one mesh (TRIGA
    _ce_consistency's definitions): global and dominant-element mean times and the global
    M2/M0, each with z against the replica mean (se) and against the lowest seed (sd)."""
    seeds = sorted(em)
    em0 = em[seeds[0]][0]
    hot = np.unravel_index(int(np.argmax(em0)), em0.shape)
    agg = {'global': B.aggregate([float(em[s][1].sum() / em[s][0].sum()) for s in seeds]),
           'dominant_element': B.aggregate([float(em[s][1][hot] / em[s][0][hot])
                                            for s in seeds]),
           'second_moment_global': B.aggregate([float(em[s][2].sum() / em[s][0].sum())
                                                for s in seeds])}
    q = math.sqrt
    fs = {'global': (float(M[1].sum() / M[0].sum()),
                     _ratio_sigma(M[1].sum(), q(np.sum(Ms[1] ** 2)), M[0].sum(),
                                  q(np.sum(Ms[0] ** 2)))),
          'dominant_element': (float(M[1][hot] / M[0][hot]),
                               _ratio_sigma(M[1][hot], Ms[1][hot], M[0][hot], Ms[0][hot])),
          'second_moment_global': (float(M[2].sum() / M[0].sum()),
                                   _ratio_sigma(M[2].sum(), q(np.sum(Ms[2] ** 2)), M[0].sum(),
                                                q(np.sum(Ms[0] ** 2))))}
    out = {}
    for name, (v, s) in fs.items():
        a = agg[name]
        out[name] = {'fixed_source': v, 'sigma_fixed_source_upper': s, 'eigen_replicas': a,
                     'vs_replica_mean_se': B.two_sigma_test(v, a['mean'], s, a['se']),
                     'vs_lowest_seed_sd': B.two_sigma_test(v, a['values'][0], s, a['sd']),
                     'unit': 's^2' if name == 'second_moment_global' else 's'}
    out['dominant_element_index'] = {'dest': int(hot[0]), 'born': int(hot[1]),
                                     'M0_share_lowest_seed': float(em0[hot] / em0.sum())}
    out['z'] = {n: out[n]['vs_replica_mean_se']['z'] for n in fs}
    out['definition'] = TK_CONSISTENCY_NOTE
    out['recorded_not_gated'] = 'card A4.7 TK5: reported'
    return out


def tk_no_kernel_share(m0_fs: np.ndarray, em: dict, has_site: np.ndarray) -> dict:
    """Per P3 replica: the production share in elements with replica M0 > 0 but no
    fixed-source M0 (validate.bind_fixed_source's definition) and the part of it in born
    columns without a union-bank site (unreachable at any history count)."""
    has = m0_fs > 0
    out = {}
    for s, m in sorted(em.items()):
        m0 = m[0]
        miss = (m0 > 0) & ~has
        out[str(s)] = {'share': float(m0[miss].sum() / m0.sum()), 'n_elements': int(miss.sum()),
                       'share_in_columns_without_sites': float(m0[:, ~has_site].sum()
                                                               / m0.sum())}
    return out


def _nearest_edge(edges, t) -> int:
    e = np.asarray(edges, dtype=float)
    return int(np.argmin(np.abs(e - t)))


def tk_late_share(edges, hist, tm=None, m_glob=None) -> dict:
    """TK5: the share of mass (and of first moment) in the bins whose lower edge is at or above
    the edge nearest 1 ms."""
    e = np.asarray(edges, dtype=float)
    i = _nearest_edge(e, TK5_EDGE_S)
    sel = e[:-1] >= e[i]
    h = np.asarray(hist, dtype=float)
    out = {'edge_s': float(e[i]), 'edge_index': i, 'n_bins': int(sel.sum()),
           'mass_share': float(h[sel].sum() / h.sum()) if h.sum() > 0 else None}
    if tm is not None and m_glob is not None:
        out['first_moment_share'] = float(np.asarray(tm)[1][sel].sum() / float(m_glob[1]))
        out['mass_share_of_M0'] = float(h[sel].sum() / float(m_glob[0]))
    return out


def tk_orientation(m0: np.ndarray) -> dict:
    """TK4's orientation rule (P10a-h, REV-0e1b927-03; owner 2026-11-13 '(a) Use the reader's
    statistic'): the reader's fixed-source transposition check, msrnoise.tfm.validate.
    _transposition_mesh on M0 (dest, born): births rowsum(M0)/sum(M0), production per birth
    colsum(M0)/births over the columns with births > 0; more than PROD_PER_BIRTH_FRAC_MAX of
    them above PROD_PER_BIRTH_LIMIT fails. An exchange of the destination and born axes moves
    it (the born and destination supports coincide on C1, so the support rule cannot)."""
    from msrnoise.tfm.validate import (PROD_PER_BIRTH_FRAC_MAX, PROD_PER_BIRTH_LIMIT,
                                       TFMDataError, _transposition_mesh)
    m0 = np.asarray(m0, dtype=float)
    out = {'births': 'rowsum(M0) / sum(M0), M0 = M_mean[0] (dest, born) (the reader\'s '
                     'fixed-source births)',
           'limit_production_per_birth': PROD_PER_BIRTH_LIMIT,
           'frac_columns_above_limit_max': PROD_PER_BIRTH_FRAC_MAX,
           'n_active_columns': 0, 'production_per_birth_max': None,
           'production_per_birth_frac_gt_3': None, 'exchanged_reading_frac_gt_3_reported': None,
           'pass': False,
           'definition': 'msrnoise.tfm.validate._transposition_mesh(M0); pass: at least one '
                         'column with births > 0 and production_per_birth_frac_gt_3 <= frac max; '
                         'exchanged_reading_*: the same function on M0.T (reported)'}
    try:
        v = _transposition_mesh(m0)
        x = _transposition_mesh(m0.T)
    except TFMDataError as e:
        out['error'] = str(e)
        return out
    out.update({'n_active_columns': v['n_active_columns'],
                'production_per_birth_max': v['production_per_birth_max'],
                'production_per_birth_frac_gt_3': v['production_per_birth_frac_gt_3'],
                'exchanged_reading_frac_gt_3_reported': x['production_per_birth_frac_gt_3']})
    out['pass'] = bool(v['n_active_columns'] >= 1
                       and v['production_per_birth_frac_gt_3'] <= PROD_PER_BIRTH_FRAC_MAX)
    return out


def tk_checks(kern: dict, ea, eb, site_has: np.ndarray, n_sites_outside: int) -> dict:
    """TK1, TK2 and TK4 on one kernel (A4.7; settings J5-J7 of the P10a PROGRESS; TK4's
    orientation rule P10a-h: tk_orientation)."""
    from msrnoise.tfm.validate import containment
    A, M = kern['A_mean'], kern['M_mean']
    hB, Mg, TM = kern['hist_B_mean'], kern['global_moments_mean'], kern['time_bin_moments_B_mean']
    el = containment(A, ea, M[0], M[1], M[2])
    gl = containment(hB, eb, Mg[0], Mg[1], Mg[2])
    lo, hi = np.asarray(eb[:-1]), np.asarray(eb[1:])
    pos = hB > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        def worst(x, den):
            return float(np.max(np.where(pos, x / np.where(pos, den, 1.0), -np.inf))) \
                if pos.any() else -math.inf
        tb = {'M1_below_lower_max_rel': worst(hB * lo - TM[1], TM[1]),
              'M1_above_upper_max_rel': worst(TM[1] - hB * hi, TM[1]),
              'M2_below_lower_max_rel': worst(hB * lo ** 2 - TM[2], TM[2]),
              'M2_above_upper_max_rel': worst(TM[2] - hB * hi ** 2, TM[2]),
              'zero_hist_with_nonzero_moment': int(np.count_nonzero(~pos & ((TM[0] != 0)
                                                                            | (TM[1] != 0)
                                                                            | (TM[2] != 0)))),
              'TM0_vs_hist_max_rel_reported': float(np.max(np.abs(TM[0] - hB)[pos] / hB[pos]))
              if pos.any() else 0.0}
    tb['worst_violation_rel'] = max(tb['M1_below_lower_max_rel'], tb['M1_above_upper_max_rel'],
                                    tb['M2_below_lower_max_rel'], tb['M2_above_upper_max_rel'])
    g_sum = abs(float(hB.sum()) - float(Mg[0])) / float(Mg[0]) if Mg[0] > 0 else math.inf
    tk1 = {'per_element_max_rel': el['sum_A_vs_M0_max_rel'],
           'per_element_zero_M0_with_nonzero_A': el['zero_M0_with_nonzero_A'],
           'global_rel': g_sum,
           'mesh_total_sum_A_over_global_M0_reported': float(A.sum() / Mg[0]) if Mg[0] else None,
           'mesh_total_M0_over_global_M0_reported': float(M[0].sum() / Mg[0]) if Mg[0] else None,
           'missing_share_global': float((Mg[0] - hB.sum()) / Mg[0]) if Mg[0] else None,
           'limit_rel': TK1_RTOL}
    tk1['pass'] = bool(tk1['per_element_max_rel'] <= TK1_RTOL and g_sum <= TK1_RTOL
                       and tk1['per_element_zero_M0_with_nonzero_A'] == 0)
    tk2 = {'per_element': {k: el[k] for k in ('M1_below_lower_max_rel', 'M1_above_upper_max_rel',
                                              'M2_below_lower_max_rel', 'M2_above_upper_max_rel',
                                              'worst_violation_rel')},
           'global': {k: gl[k] for k in ('M1_below_lower_max_rel', 'M1_above_upper_max_rel',
                                         'M2_below_lower_max_rel', 'M2_above_upper_max_rel',
                                         'worst_violation_rel', 'zero_M0_with_nonzero_A')},
           'per_time_bin': tb, 'limit_rel': TK2_RTOL}
    tk2['pass'] = bool(el['worst_violation_rel'] <= TK2_RTOL
                       and gl['worst_violation_rel'] <= TK2_RTOL
                       and gl['zero_M0_with_nonzero_A'] == 0
                       and tb['worst_violation_rel'] <= TK2_RTOL
                       and tb['zero_hist_with_nonzero_moment'] == 0)
    sup = (M[0].sum(axis=0) > 0) | np.any(A > 0, axis=(0, 2))
    tk4 = {'n_support': int(sup.sum()), 'n_bins_with_sites': int(site_has.sum()),
           'sites_outside_mesh': int(n_sites_outside),
           'support_not_sites': np.flatnonzero(sup & ~site_has).tolist()[:50],
           'sites_not_support': np.flatnonzero(site_has & ~sup).tolist()[:50],
           'definition': 'support: born bins with any M0 or A > 0; sites: bins holding >= 1 '
                         'site of source.h5 (r = hypot(x, y), searchsorted side right); '
                         'edge rules: ' + SITE_BIN_RULE}
    tk4['orientation'] = tk_orientation(M[0])
    tk4['pass'] = bool(np.array_equal(sup, site_has) and tk4['orientation']['pass'])
    return {'TK1': tk1, 'TK2': tk2, 'TK4': tk4,
            'containment_per_element_edges_A': el, 'containment_global_edges_B': gl}


def cmd_tk_export(args) -> int:
    run_dir, out = Path(args.run_dir).resolve(), Path(args.out_dir)
    P.refuse_existing(out, (TK_NPZ, MANIFEST))
    info, spec, run, sp_path, sp_sha = _load_tk_run(run_dir)
    mk = args.mesh
    _require(mk in spec['meshes'], f'mesh {mk} not tallied in {run_dir}')
    name, want = spec_build(spec)
    binary = info['openmc_binary']
    _require(name == C.NECLUSTER_BUILD_NAME and C.binary_values(binary) == want,
             f'the run binary {C.binary_values(binary)} is not the necluster build of its spec')
    bor = (run.get('prerun_check') or {}).get('build_of_record') or {}
    _require(bor.get('name') == name and bor.get('equal') is True,
             f'the run record\'s pre-run check {bor} is not on the build {name!r}')
    _require((info.get('cross_sections') or {}).get('sha256') == C.XS_SHA256,
             'the run cross sections are not the library of record')
    sub = dict(spec, meshes={mk: spec['meshes'][mk]},
               tallies={n: t for n, t in spec['tallies'].items() if t['mesh'] in (None, mk)})
    meta, raw, reader, _cov = read_statepoint_cyl(sp_path, sub)
    _require(binary['version'] == meta['openmc_version'],
             f'run binary {binary["version"]} differs from the statepoint {meta["openmc_version"]}')
    st = spec['settings']
    _require(meta['run_mode'] == 'fixed source' and meta['seed'] == st['seed']
             and meta['n_particles'] == st['particles'] and meta['n_batches'] == st['batches'],
             'statepoint budget or run mode differs from the spec')
    _require(meta['energy_mode'] == ENERGY_MODE, f'energy mode {meta["energy_mode"]!r}')
    opt = C.statepoint_opt_in(sp_path)
    _require(opt is not None and opt['on'],
             f'{sp_path}: statepoint attribute secondary_birth_inheritance {opt!r} missing or off')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    mesh = spec['meshes'][mk]
    sizes_m = {'b': mesh['n_bins'], 'd': mesh['n_bins'], 'm': B.N_MOMENTS}
    kern, idx = {}, {}
    for tname, t in sub['tallies'].items():
        if t['suffix'] not in TK_EXPORT:
            continue
        stem, src, dst = TK_EXPORT[t['suffix']]
        sizes = dict(sizes_m)
        for f in t['filters']:
            if f['type'] == 'Time':
                sizes['j'] = len(f['edges']) - 1
        idx[tname] = (stem, B.flat_index(src, dst, sizes).ravel())
        for stat in ('mean', 'std'):
            kern[f'{stem}_{stat}'] = B.flat_to_array(raw[tname]['nu-fission'][stat], src, dst,
                                                     sizes)
    ea = np.asarray(spec['time_edges']['A'], dtype=float)
    eb = np.asarray(spec['time_edges']['B'], dtype=float)
    kern['edges_A_s'], kern['edges_B_s'] = ea, eb
    kern['mesh_dims'] = np.array([mesh['nr'], mesh['nphi'], mesh['nz']], dtype=int)
    kern['mesh_origin'] = np.array(mesh['origin'], dtype=float)
    import h5py
    with h5py.File(run_dir / TK_SOURCE, 'r') as f:
        bank = f['source_bank'][()]
    sb = site_bins(bank, mesh)
    has_site = np.zeros(int(mesh['n_bins']), dtype=bool)
    has_site[sb[sb >= 0]] = True
    chk = tk_checks(kern, ea, eb, has_site, int(np.count_nonzero(sb < 0)))
    nxn = {s: float(raw['tk_nxn'][s]['mean'][0]) for s in TK_GLOBAL_TALLIES['tk_nxn'][2]}
    nxn_sd = {s: float(raw['tk_nxn'][s]['std'][0]) for s in TK_GLOBAL_TALLIES['tk_nxn'][2]}
    secondaries = {'reaction_rates_per_source_neutron': nxn, 'std': nxn_sd,
                   'secondary_neutrons_per_source_neutron': nxn['(n,2n)'] + 2 * nxn['(n,3n)']
                   + 3 * nxn['(n,4n)'],
                   'note': C.CE_FS_NOTES[True][1]}
    recs = tk_p3_exports(args.p3_exports, *tk_kernel_deck(spec))
    _require(recs[0]['deck_sha256'] == spec['deck_sha256'], 'the P3 exports are of another deck')
    em = _p3_m0(recs, mk)
    cons = tk_consistency(kern['M_mean'], kern['M_std'], em)
    late = {'edges_B_global': tk_late_share(eb, kern['hist_B_mean'],
                                            kern['time_bin_moments_B_mean'],
                                            kern['global_moments_mean']),
            'edges_A_mesh': tk_late_share(ea, kern['A_mean'].sum(axis=(0, 1)))}
    cover = tk_no_kernel_share(kern['M_mean'][0], em, has_site)
    del em
    out.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out, kern, False, npz_name=TK_NPZ)
    try:
        mapping = {}
        for tname, (stem, ii) in idx.items():
            for stat in ('mean', 'std'):
                flat = raw[tname]['nu-fission'][stat]
                rebuilt = np.full(flat.shape, np.nan)
                rebuilt[ii] = np.asarray(reread[f'{stem}_{stat}']).ravel()
                mapping[f'{stem}_{stat}'] = float(np.max(np.abs(rebuilt - flat)))
        _require(rt['npz_max_abs_diff'] == 0 and not any(v != 0 for v in mapping.values()),
                 f'kernel export checks failed: round trip {rt}, mapping {mapping}')
        m0, m1, m2 = (float(x) for x in kern['global_moments_mean'])
        rates = (run.get('log') or {}).get('rates_particles_per_s')
        verdict = {k: chk[k]['pass'] for k in ('TK1', 'TK2', 'TK4')}
        res = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE_P10, 'task': TASK,
            'kind': KIND_TK_EXPORT, 'generation_date': P.now(), 'mesh_key': mk,
            'meshes': {mk: mesh}, 'mesh_bin_order': CYL_FLAT_INDEX, 'energy_mode': ENERGY_MODE,
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / B.RUN_INFO),
                         'sha256': P.sha256(run_dir / B.RUN_INFO)},
            'run_record': {'path': str(run_dir / TK_RUN_JSON),
                           'sha256': P.sha256(run_dir / TK_RUN_JSON)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec_sha256': P.sha256(run_dir / TK_SPEC_JSON),
            'spec': {'path': str(run_dir / TK_SPEC_JSON),
                     'sha256': P.sha256(run_dir / TK_SPEC_JSON)},
            'openmc_run_binary': info['openmc_binary'],
            'openmc_clone_at_run': info.get('openmc_clone_at_run'),
            'openmc_python_package': P.python_package(),
            'cross_sections': info['cross_sections'], 'omp_num_threads': info.get(
                'OMP_NUM_THREADS'),
            'run_host': run.get('host'), 'run_site': run.get('site'),
            'run_site_label': run.get('site_label'), 'run_tree': run.get('tree'),
            'run_wall_time_s': info.get('wall_time_s'), 'run_rates_particles_per_s': rates,
            'run_peak_rss_bytes': run.get('peak_rss_children_bytes'),
            'build_name': name, 'build_record': None, 'secondary_birth_inheritance': True,
            'statepoint_opt_in_attribute': opt,
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'deck_sha256_definition': spec['deck_sha256_definition'],
            'settings': {k: spec['settings'][k] for k in ('run_mode', 'create_fission_neutrons',
                                                          'particles', 'batches', 'seed')},
            'budget_name': spec['budget_name'], 'of_record': spec['of_record'],
            'pilot': spec['pilot'], 'coverage_record': spec.get('coverage_record'),
            'source_file': spec['source_file'], 'bank_record': spec['bank_record'],
            'reader_cross_check_max_abs_diff': reader,
            'histories': meta['n_particles'] * meta['n_batches'],
            'tk_checks': {'TK1': chk['TK1'], 'TK2': chk['TK2'], 'TK4': chk['TK4'],
                          'pass': verdict,
                          'judged': ('TK1, TK2, TK4' if spec['pilot'] else
                                     'TK1, TK2, TK4 (TK3 and TK6: python -m msrnoise.tfm '
                                     '--fixed-source; TK5 reported)')},
            'containment': {'per_element_edges_A': chk['containment_per_element_edges_A'],
                            'global_edges_B': chk['containment_global_edges_B'],
                            'per_time_bin_edges_B': chk['TK2']['per_time_bin']},
            'secondaries': secondaries,
            'TK5': {'eigenvalue_consistency': cons, 'late_share_at_and_above_1ms': late,
                    'secondaries': secondaries, 'reported': True},
            'p3_exports': [{k: r[k] for k in ('dir', 'seed', 'manifest_sha256', 'npz_sha256',
                                               'statepoint_sha256')} for r in recs],
            'no_kernel_share_preview': {
                'per_p3_export_seed': cover, 'max': max(v['share'] for v in cover.values()),
                'limit': TK3_MAX, 'note': 'the definition of msrnoise.tfm.validate.'
                'bind_fixed_source; TK3 itself is that binding check (python -m msrnoise.tfm '
                '--fixed-source)'},
            'normalization_basis': TK_NORMALIZATION, 'convention': TK_CONVENTION,
            'time_edges_source': spec['time_edges_source'],
            'kernel_export': {'file': TK_NPZ, 'sha256': digests[TK_NPZ], 'layout': TK_LAYOUT,
                              'flat_mesh_index': CYL_FLAT_INDEX, 'round_trip': rt,
                              'mapping_check': mapping},
            'sanity': {'global_T_hat_s': m1 / m0, 'global_R_hat': m0 * m2 / (2 * m1 ** 2),
                       'sum_M0': float(kern['M_mean'][0].sum()),
                       'sum_A_over_M0': float(kern['A_mean'].sum() / kern['M_mean'][0].sum())},
            'tool': _tool_record_p2(), 'code_snapshot_at_export': C.code_snapshot()}
        _c3_label(res, spec_deck(spec))           # P12a: deck c3 (c2 manifests unchanged)
        text = _dumps(res)
        if run.get('site') == 'necluster':
            text, _ident = _scrub_identity_text(text)
        finalize()
        P.write_atomic(out / MANIFEST, text)
    finally:
        cleanup()
    print(json.dumps({'export': _shown_path(out, necluster=run.get('site') == 'necluster'),
                      'mesh': mk, 'pass': verdict,
                      'TK1_per_element_max_rel': chk['TK1']['per_element_max_rel'],
                      'no_kernel_share_preview_max': max(v['share'] for v in cover.values())},
                     indent=1))
    return 0 if all(verdict.values()) else 1


# ---------------------------------------------------------------- coverage (A4.5, CT2)

def tk_coverage_model(m0_eig: dict, n_eig: int, m0_pilot: np.ndarray, n_pilot: int,
                      has_site: np.ndarray, target: float = TK_COVERAGE_TARGET,
                      margin: float = TK_COVERAGE_MARGIN) -> dict:
    """The coverage preflight (tools/tfm_c.py ce_fs_coverage's model, A4.5 / J10).

    share_r(N) = floor_r + (share_r(N_p) - floor_r) (N_p/N)^alpha per replica r: floor_r is
    r's production in born columns without a union-bank site, share_r(N_p) is measured on
    the pilot kernel (N_p histories), alpha the last local slope of the eigenvalue proxy
    (the share of replica r's production in elements that the union of k other replicas
    leaves empty, mean over r and subsets, k = 1..R-1). N_required: the smallest N with
    max_r share_r(N) <= margin x target; N_seed = max(1e7, the next multiple of 1e6)."""
    import itertools
    seeds = sorted(m0_eig)
    proxy = []
    for k in range(1, len(seeds)):
        vals = []
        for s in seeds:
            for comb in itertools.combinations([o for o in seeds if o != s], k):
                cov = np.zeros(m0_eig[s].shape, dtype=bool)
                for o in comb:
                    cov |= m0_eig[o] > 0
                vals.append(float(m0_eig[s][(m0_eig[s] > 0) & ~cov].sum() / m0_eig[s].sum()))
        proxy.append({'k': k, 'histories': k * n_eig, 'mean': float(np.mean(vals)),
                      'min': float(np.min(vals)), 'max': float(np.max(vals)), 'n': len(vals)})
    slopes = [math.log(a['mean'] / b['mean']) / math.log(b['histories'] / a['histories'])
              for a, b in zip(proxy[:-1], proxy[1:])]
    _require(slopes, 'need at least three replicas for the proxy slope')
    alpha = slopes[-1]
    _require(alpha > 0 and math.isfinite(alpha), f'proxy slope {alpha} is not positive')
    floor = {str(s): float(m0_eig[s][:, ~has_site].sum() / m0_eig[s].sum()) for s in seeds}
    has = m0_pilot > 0
    target_eff = margin * target
    meas, need = {}, {}
    for s in seeds:
        m0 = m0_eig[s]
        sh = float(m0[(m0 > 0) & ~has].sum() / m0.sum())
        fl = floor[str(s)]
        meas[str(s)] = sh
        _require(fl < target_eff, f'seed {s}: the floor {fl} alone exceeds {target_eff}')
        need[str(s)] = (n_pilot * ((sh - fl) / (target_eff - fl)) ** (1.0 / alpha)
                        if sh > fl else float(n_pilot))
    n_req = max(need.values())
    n_seed = max(TK_N_MIN, int(math.ceil(n_req / TK_N_STEP)) * TK_N_STEP)
    proj = {str(s): floor[str(s)] + (meas[str(s)] - floor[str(s)])
            * (n_pilot / n_seed) ** alpha for s in seeds}
    return {'target': target, 'margin': margin, 'target_effective': target_eff,
            'eigenvalue_proxy': {'per_k': proxy, 'local_slopes': slopes, 'alpha': alpha,
                                 'histories_per_replica': n_eig},
            'floor_columns_without_sites': floor, 'pilot_histories': n_pilot,
            'pilot_share': meas, 'N_required_per_seed': need, 'N_required': n_req,
            'N_seed': n_seed, 'projected_share_at_N_seed': proj,
            'projected_worst': max(proj.values()),
            'rule': 'A4.5: N = the smallest multiple of 1e6 that projects the worst replica\'s '
                    'no-kernel share on C2 to <= 0.8 x 1e-3, and not below 1e7'}


def cmd_tk_coverage(args) -> int:
    out = _fresh_dir(args.out_dir)
    mk = args.mesh
    pdir = Path(args.pilot)
    pman = json.loads((pdir / MANIFEST).read_text())
    _require((pman.get('phase'), pman.get('kind')) == (PHASE_P10, KIND_TK_EXPORT)
             and pman.get('mesh_key') == mk, f'{pdir}: not a P10 kernel on mesh {mk}')
    _require(P.sha256(pdir / TK_NPZ) == pman['kernel_export']['sha256'],
             f'{pdir / TK_NPZ} differs from its manifest')
    prun = Path(args.pilot_run).resolve()
    _require(P.sha256(prun / B.RUN_INFO) == pman['run_info']['sha256'],
             f'{prun}: not the pilot kernel\'s run (run_info sha256)')
    recs = tk_p3_exports(args.p3_exports, *tk_kernel_deck(pman))
    em = _p3_m0(recs, mk)
    n_eig = {int(r['manifest']['budget']['n_particles'] * r['manifest']['budget'][
        'n_realizations']) for r in recs}
    _require(len(n_eig) == 1, f'replica budgets differ: {n_eig}')
    with np.load(pdir / TK_NPZ) as z:
        m0p = np.asarray(z['M_mean'][0], dtype=float)
    src = Path(args.source) if args.source else prun / TK_SOURCE
    _require(P.sha256(src) == (pman.get('source_file') or {}).get('sha256'),
             f'{src}: not the pilot kernel\'s source.h5 (sha256)')
    import h5py
    with h5py.File(src, 'r') as f:
        bank = f['source_bank'][()]
    mesh = pman['meshes'][mk]
    sb = site_bins(bank, mesh)
    has_site = np.zeros(int(mesh['n_bins']), dtype=bool)
    has_site[sb[sb >= 0]] = True
    model = tk_coverage_model({s: m[0] for s, m in em.items()}, n_eig.pop(), m0p,
                              int(pman['histories']), has_site)
    scan = _scan_log(prun / B.RUN_LOG)
    rate = scan['rates_particles_per_s'].get('active')
    init = scan['times_s'].get('Total time for initialization')
    _require(rate and init is not None, f'{prun}: no active rate or initialization time')
    p_seed = model['N_seed'] / rate + init
    ct2 = {'N_seed': model['N_seed'], 'rate_active_per_s': rate, 'initialization_s': init,
           'P_seed_s': p_seed, 'limit_s': CT2_LIMIT_S, 'proceed': bool(p_seed <= CT2_LIMIT_S),
           'cap_C_s': min(CT2_FACTOR * p_seed, CT2_MAX_S),
           'rule': 'CT2 (A4.6): P_seed = N / r_pilot + the pilot\'s initialization time; proceed '
                   'when <= 3.0 h; each production run then through the cap gate with C = '
                   'min(1.25 P_seed, 3.75 h); above 3.0 h: stop for the owner (N is not '
                   'lowered)'}
    rec = {'kind': KIND_TK_COVERAGE, 'task': TASK, 'phase': PHASE_P10, 'mesh_key': mk,
           'generated': P.now(), 'pilot': {'dir': str(pdir.resolve()),
                                           'manifest_sha256': P.sha256(pdir / MANIFEST),
                                           'run_dir': str(prun)},
           'p3_exports': [{k: r[k] for k in ('dir', 'seed', 'manifest_sha256', 'npz_sha256')}
                          for r in recs],
           'union_bank': {'n_sites': int(len(bank)), 'columns_with_sites': int(has_site.sum()),
                          'sites_outside_mesh': int(np.count_nonzero(sb < 0))},
           **model, 'CT2': ct2, 'tool': _tool_record_p2()}
    _write_json(out / TK_COVERAGE_JSON, rec)
    print(json.dumps({'coverage': str(out / TK_COVERAGE_JSON), 'N_seed': model['N_seed'],
                      'N_required': model['N_required'], 'P_seed_s': p_seed,
                      'proceed': ct2['proceed'], 'cap_C_s': ct2['cap_C_s']}))
    return 0 if ct2['proceed'] else 1


# ================================================================ P11a: salt variants of c2
#
# Card TASK-20261012-04, addendum 2026-11-20 (P11, B2-B3): the salt variants Sc, Sp, Sa, Sb of
# deck c2 (scripts/msre_deck_c1.py generate --variant c2-sc|c2-sp|c2-sa|c2-sb) enter the eigen
# and delayed-column paths only through their variant record (--deck-record FILE), whose sha256
# is pinned below; such a run, export, bank record and gate record carry 'deck_variant' and
# of_record false. c2's default path is unchanged. The salt-baseline budget (I5's 2e5 x 250,
# 50 inactive, seed 1, IFP and decay tallies, build necluster) gives each variant its own XB1
# reference (eigen analyze --xb1-baseline). `salt record` writes the P11a salt record (SV1-SV6,
# SV8 judged; SF1 and SF7 reported); `salt baseline` the stage-1 readings of P11b (B4).

PHASE_P11 = 'TFM-MSRE P11a'
SALT_VARIANTS = ('c2-sc', 'c2-sp', 'c2-sa', 'c2-sb')
KIND_VARIANT_RECORD = 'msre deck salt variant record'
VARIANT_RECORD_VERSION = 1
VARIANT_RECORD_JSON = 'corrections.json'
VARIANT_RECORD_PINS = {    # sha256 of each variant's corrections.json (P11a; deterministic)
    'c2-sc': '1289fa33233c91eea4e42f3b3b23e40495e9be964412a1cf96c99caebdff9fbe',
    'c2-sp': 'dabd57c396c09da14218888d6bfdd6c7d754252835edddf58e7325317c662c98',
    'c2-sa': '100e576c61b1e6911aaec73fe7ba1506f4e0baa1bbe403b8b777520dd928ecb0',
    'c2-sb': '24239b26f681fa61c64a17fdbd96b3bfe2e13bd1bcf304a9fd76a9ee97a8ac86'}
SALT_BASELINE_BUDGET = 'salt-baseline'
SALT_BASELINE_SEED = 1
SALT_BASELINE_BUILD = C.NECLUSTER_BUILD_NAME  # card addendum 2026-11-20, B3 (never of record)
SALT_BASELINE_K_BAND = (0.85, 1.15)          # card B4 stage 1: k outside stops for the owner
KIND_SALT_RECORD = 'msre salt record'
KIND_SALT_BASELINE = 'msre salt baseline readings'
SALT_RECORD_JSON, SALT_BASELINE_JSON = 'salt_record.json', 'salt_baseline.json'
C2_MATERIAL_IDS_VARIED = (SALT, BASKET)


def _deck_record_arg(p) -> None:
    p.add_argument('--deck-record', help='a salt-variant deck of c2 (card addendum 2026-11-20, '
                   'P11a): its variant record (corrections.json of scripts/msre_deck_c1.py '
                   'generate --variant c2-sc|c2-sp|c2-sa|c2-sb), sha256 pinned by the tool; the '
                   'deck must carry the record\'s five sha256. Absent: deck c2 (unchanged)')


def _material_signature(el) -> tuple:
    return (el.tag, tuple(sorted(el.attrib.items())),
            tuple((ch.tag, tuple(sorted(ch.attrib.items())), (ch.text or '').strip())
                  for ch in el))


def materials_differing(materials_xml, reference_xml) -> list:
    """Material ids whose elements differ between two materials.xml files
    (ids present in one only included; a changed order counts every id)."""
    a = {int(e.get('id')): e for e in ET.parse(materials_xml).getroot()}
    b = {int(e.get('id')): e for e in ET.parse(reference_xml).getroot()}
    if list(a) != list(b):
        return sorted(set(a) | set(b))
    return [i for i in a if _material_signature(a[i]) != _material_signature(b[i])]


def load_deck_record(path, deck_dir=None) -> dict:
    """A salt variant's record (P11a), refused unless its sha256 is the
    tool's pin for its variant, it names c2's pins as its parent and its
    deck keeps c2's geometry, settings, tallies and plots; with deck_dir,
    the deck's five files must carry the record's sha256, hold no other file,
    and differ from deck c2 in materials 11 and 32 only."""
    p = Path(path)
    _require(p.is_file(), f'--deck-record {p} not found')
    sha = P.sha256(p)
    try:
        rec = json.loads(p.read_text())
    except ValueError as exc:
        raise ValueError(f'--deck-record {p}: unreadable JSON ({exc})') from None
    _require(isinstance(rec, dict) and rec.get('kind') == KIND_VARIANT_RECORD
             and rec.get('version') == VARIANT_RECORD_VERSION,
             f'--deck-record {p}: not a salt-variant record (kind {rec.get("kind")!r})')
    v = rec.get('variant')
    _require(v in SALT_VARIANTS, f'--deck-record {p}: variant {v!r} is not one of {SALT_VARIANTS}')
    pin = VARIANT_RECORD_PINS.get(v)
    _require(pin is not None and sha == pin, f'--deck-record {p} (sha256 {sha}) is not the pinned '
             f'record of {v} ({pin})')
    want = dict((rec.get('deck') or {}).get('sha256') or {})
    _require(set(want) == set(DECK_FILES), f'--deck-record {p}: deck sha256 of {sorted(want)}')
    _require(((rec.get('parent') or {}).get('c2') or {}).get('sha256') == DECK_PINS['c2'],
             f'--deck-record {p}: the parent is not deck c2 at its pins')
    kept = [n for n in DECK_FILES if n != 'materials.xml' and want[n] != DECK_PINS['c2'][n]]
    _require(not kept, f'--deck-record {p}: {kept} differ from c2 (a variant changes '
             'materials.xml only)')
    out = {'variant': v, 'card_id': rec.get('card_id'), 'definition': rec.get('definition'),
           'record': {'path': _rel(p), 'sha256': sha}, 'deck_sha256': want}
    if deck_dir is not None:
        d = Path(deck_dir)
        _require(d.resolve() != C3_DIR.resolve(), f'--deck-record with {C3_REL}: the deck of '
                 'record c3 is not a salt variant (variants are deck c2\'s, written under 00runs/; '
                 'P12a)')
        _require(d.is_dir(), f'deck {d} not found')
        extra = sorted(q.name for q in d.iterdir() if q.name not in DECK_FILES)
        files = {}
        for n in DECK_FILES:
            q = d / n
            files[n] = ({'sha256': P.sha256(q), 'blob': blob_id(q)} if q.is_file()
                        else {'sha256': None, 'blob': None})
        bad = [n for n in DECK_FILES if files[n]['sha256'] != want[n]]
        _require(not bad, f'deck {d}: {bad} differ from the record of {v} ({p})')
        _require(not extra, f'deck {d}: files {extra} beside the five deck files')
        c2 = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
        _require(P.sha256(c2 / 'materials.xml') == DECK_PINS['c2']['materials.xml'],
                 f'{c2} is not deck c2 at its pins')
        diff = materials_differing(d / 'materials.xml', c2 / 'materials.xml')
        _require(set(diff) <= set(C2_MATERIAL_IDS_VARIED),
                 f'deck {d}: materials {diff} differ from c2 (a salt variant changes 11 and 32 '
                 'only)')
        out['deck'] = {'path': _rel(d), 'files': files, 'sha256_equal_pins': True,
                       'pins': f'the salt-variant record of {v}', 'materials_differing': diff}
    return out


def _variant_entry(vrec: dict, conforms=None) -> dict:
    e = {'variant': vrec['variant'], 'card_id': vrec['card_id'],
         'definition': vrec['definition'], 'record': dict(vrec['record']),
         'deck_sha256': dict(vrec['deck_sha256']), 'of_record': False,
         'rule': 'card TASK-20261012-04 addendum 2026-11-20 (P11): a salt variant of c2, never '
                 'of record'}
    if conforms is not None:
        e['budget_conforms'] = bool(conforms)
    return e


def spec_variant(spec: dict, args, what: str):
    """The spec's deck variant (None: deck c2). A variant spec needs its
    record (--deck-record, the same variant and sha256); a c2 spec refuses
    one."""
    dv = spec.get('deck_variant')
    given = getattr(args, 'deck_record', None)
    if dv is None:
        lab = artifact_deck(spec, (spec.get('deck') or {}).get('files')
                            or spec.get('deck_files_sha256'))
        _require(given is None, f'{what}: --deck-record is for a salt-variant run; this one is '
                 f'of deck {lab}')
        return None
    _require(given is not None, f'{what}: a salt-variant run ({dv.get("variant")}) is accepted '
             'only through its record (--deck-record)')
    vi = load_deck_record(given)
    _require(vi['variant'] == dv.get('variant')
             and vi['record']['sha256'] == (dv.get('record') or {}).get('sha256'),
             f'{what}: --deck-record is the record of {vi["variant"]} '
             f'({vi["record"]["sha256"]}), the run is of {dv.get("variant")}')
    files = (spec.get('deck') or {}).get('files')
    if files:
        _require({n: files[n]['sha256'] for n in DECK_FILES} == vi['deck_sha256'],
                 f'{what}: the spec\'s deck differs from the record of {vi["variant"]}')
    return dv


def analyze_variant(dss, args):
    """eigen analyze: every replica of one deck variant (None: c2), its
    record, no c2 baseline record for a variant, and the neutrality pair of
    the same deck. The deck is identified by its variant, record sha256 and
    deck sha256, never by run-budget fields: replicas whose budget_conforms
    differs pool, and the entry returned conforms only if every one does."""
    def ident(v):
        return None if v is None else json.dumps(
            [v.get('variant'), (v.get('record') or {}).get('sha256'), v.get('deck_sha256')],
            sort_keys=True)
    vs = {ident(d.manifest.get('deck_variant')) for d in dss}
    _require(len(vs) == 1, 'the replicas are of more than one deck variant')
    def seed(d):                          # the lowest seed's entry, whatever the argument order
        s = (d.manifest.get('budget') or {}).get('seed')
        return (0, s) if isinstance(s, int) else (1, 0)
    dv = min(dss, key=seed).manifest.get('deck_variant')
    if dv is not None and any('budget_conforms' in d.manifest['deck_variant'] for d in dss):
        dv = dict(dv, budget_conforms=all(d.manifest['deck_variant'].get('budget_conforms')
                                          is True for d in dss))
    rec_sha = ((dv or {}).get('record') or {}).get('sha256')
    label = analyze_deck(dss, args)       # P12a: c2, c3 or the variant, one over every replica
    for rd in (args.neutrality or []):
        if dv is None and label == 'c2' and not (Path(rd) / EIGEN_SPEC_JSON).is_file():
            continue                      # c2: the neutrality gate reads its runs itself
        nspec = _load_eigen_spec(Path(rd))
        sv = nspec.get('deck_variant')
        _require(((sv or {}).get('record') or {}).get('sha256') == rec_sha
                 and spec_deck(nspec) == label,
                 f'neutrality run {rd} is of another deck than the replicas')
    if dv is None:
        _require(getattr(args, 'deck_record', None) is None
                 and (getattr(args, 'xb1_baseline', None) is None or label == 'c3'),
                 '--deck-record and --xb1-baseline are for salt-variant replicas'
                 + (' (and --xb1-baseline for deck c3)' if label == 'c2' else ''))
        return None
    spec_variant({'deck_variant': dv}, args, 'eigen analyze')
    _require(args.baseline_record is None, "--baseline-record is c2's P1 record (I5, I6); a salt "
             'variant takes --xb1-baseline')
    return dv


def salt_baseline_values(run_dir: Path, dvar: dict | None) -> dict:
    """The salt-baseline run of a variant (card B3, B4): k, IFP beta and
    Lambda (first-order sd), leakage, entropy (I5 (iii)), lost particles,
    k in [0.85, 1.15]. Refused unless it is the preregistered budget on the
    variant (dvar: the same record) and the statepoint carries the spec's
    budget."""
    import h5py
    import openmc
    run_dir = Path(run_dir).resolve()
    info, spec, run, sp_path, sp_sha = _load_eigen_run(run_dir)
    sv = spec.get('deck_variant')
    _require(sv is not None, f'{run_dir}: a run of deck c2, not of a salt variant')
    if dvar is not None:
        _require((sv.get('record') or {}).get('sha256') == (dvar.get('record') or {}).get('sha256'),
                 f'{run_dir}: the salt-baseline of {sv.get("variant")}, the replicas are of '
                 f'{dvar.get("variant")}')
    _require(spec.get('budget_name') == SALT_BASELINE_BUDGET and spec.get('tally_set') == 'baseline',
             f'{run_dir}: budget {spec.get("budget_name")!r}, tallies {spec.get("tally_set")!r} '
             f'(not the {SALT_BASELINE_BUDGET})')
    _require(sv.get('budget_conforms') is True, f'{run_dir}: not the preregistered salt-baseline '
             '(2e5 x 250, 50 inactive, seed 1, IFP and decay tallies, build necluster)')
    name, want = spec_build(spec)
    _require(C.binary_values(info['openmc_binary']) == want,
             f'{run_dir}: the run binary is not the build {name!r} of its spec')
    vals = C.statepoint_values(sp_path)
    with openmc.StatePoint(str(sp_path)) as sp:
        gt = {(r['name'].decode() if isinstance(r['name'], bytes) else str(r['name'])):
              [float(r['mean']), float(r['std_dev'])] for r in sp.global_tallies}
        t = sp.get_tally(name='ifp')
        ifp_sd = {sc: [float(t.get_values(scores=[sc], value='mean').ravel()[0]),
                       float(t.get_values(scores=[sc], value='std_dev').ravel()[0])]
                  for sc in ('ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator')}
        tdg = sp.get_tally(name='ifp_dg')
        fam = [float(x) for x in tdg.get_values(scores=['ifp-beta-numerator'],
                                                value='mean').ravel()]
        meta = {'n_particles': int(sp.n_particles), 'n_batches': int(sp.n_batches),
                'n_inactive': int(sp.n_inactive), 'seed': int(sp.seed),
                'n_realizations': int(sp.n_realizations)}
    with h5py.File(sp_path, 'r') as f:
        entropy = [float(x) for x in f['entropy'][()]] if 'entropy' in f else None
    b = spec['budget']
    _require([meta['n_particles'], meta['n_batches'], meta['n_inactive'], meta['seed']]
             == [b['particles'], b['batches'], b['inactive'], spec['settings']['seed']],
             f'{sp_path}: the statepoint budget {meta} differs from the spec')
    k, ksd = vals['k_combined']
    beta, lam = vals['beta_eff'], vals['lambda_eff_s']
    den = vals['ifp']['ifp-denominator']
    rel = {sc: v[1] / v[0] if v[0] else math.inf for sc, v in ifp_sd.items()}
    scan = _scan_log(run_dir / B.RUN_LOG)
    particles = sorted(q.name for q in run_dir.glob('particle_*.h5'))
    ent = entropy_reading(entropy, meta['n_inactive']) if entropy else {
        'evaluable': False, 'reason': 'no entropy in the statepoint', 'within_3sd': None}
    lost = scan['n_lost_lines'] + len(particles)
    band = SALT_BASELINE_K_BAND
    checks = {'lost_particles_zero': lost == 0, 'entropy_within_3sd': ent.get('within_3sd') is True,
              'k_in_band': bool(band[0] <= k <= band[1])}
    return {'run_dir': _rel(run_dir), 'variant': sv['variant'], 'deck_variant': sv,
            'statepoint': {'name': sp_path.name, 'sha256': sp_sha},
            'spec_sha256': P.sha256(run_dir / EIGEN_SPEC_JSON),
            'run_record_sha256': P.sha256(run_dir / EIGEN_RUN_JSON),
            'build': dict(want, name=name), 'site': run.get('site'),
            'site_label': run.get('site_label'), 'budget': meta,
            'k_combined': [k, ksd], 'beta_eff': beta, 'lambda_eff_s': lam,
            'beta_by_family': [x / den for x in fam],
            'ifp_sd_first_order': {
                'beta_eff': beta * math.hypot(rel['ifp-beta-numerator'], rel['ifp-denominator'])
                if beta else 0.0,
                'lambda_eff_s': lam * math.sqrt(rel['ifp-time-numerator'] ** 2
                                                + rel['ifp-denominator'] ** 2 + (ksd / k) ** 2),
                'note': 'first-order ratio propagation of the tally standard deviations, '
                        'covariances neglected (P0 DT2 definition, as P1 I5; reported only)'},
            'leakage': gt.get('leakage'), 'global_tallies': gt, 'entropy': ent,
            'lost_particles': lost, 'k_band': list(band), 'checks': checks,
            'pass': all(checks.values()),
            'criteria': 'card addendum 2026-11-20 B4 stage 1: 0 lost particles; entropy of '
                        'batches 26-50 within 3 sd of the active mean (I5 (iii)); k in [0.85, '
                        '1.15]; each failure a stop for the owner',
            'definitions': vals['definitions']}


def variant_baseline_gates(args, dvar: dict, agg: dict, n_rep: int, tfm_side: dict):
    """(baseline input, R6, XB1, XB2) of salt-variant replicas: R6 is not
    evaluated (no prompt-only baseline); XB1/XB2 against the variant's own
    salt-baseline run (card B4: z <= 2 consistent, 2-3 recorded, > 3 false)."""
    r6 = {'evaluated': False, 'pass': None, 'sides': {'TFM': tfm_side},
          'reading': 'not evaluated (a salt variant: no prompt-only baseline I6)'}
    if getattr(args, 'xb1_baseline', None) is None:
        return (None, r6, {'evaluated': False, 'pass': None, 'summary': None,
                           'reading': 'not evaluated (no --xb1-baseline)'},
                {'evaluated': False, 'pass': None, 'reported': True})
    bv = salt_baseline_values(Path(args.xb1_baseline), dvar)
    k5, sd5 = bv['k_combined']
    se_k = agg['k_combined'].get('se')
    t = _xb_z(agg['k_combined'].get('mean'), se_k, k5, sd5)
    xb1 = dict(t, k_P3_mean=agg['k_combined'].get('mean'), se_P3=se_k, n_replicas=n_rep,
               k_I5=k5, sd_I5=sd5, limit=XB1_Z_STOP, consistent_at=XB1_Z_CONSISTENT,
               reference=f'the salt-baseline run of {dvar["variant"]} (k_I5, sd_I5 are its '
                         'k_combined and sd; card addendum 2026-11-20 B3, B4)',
               criterion='z = |kbar_P3 - k_base| / sqrt(se_P3^2 + sd_base^2), se_P3 = replica sd '
                         '(ddof 1)/sqrt(R), sd_base = the salt-baseline k_combined sd; z <= 2 '
                         'consistent, 2 < z <= 3 recorded, z > 3 false (a stop for the owner)',
               sides={'P3': tfm_side,
                      'salt_baseline': {'build': bv['build'], 'sites': [bv['site_label']]}})
    z = t['z']
    if z is None:
        xb1.update(evaluated=False, reading='not evaluated (fewer than two replicas or no '
                   'spread)')
        xb1['pass'] = None
    else:
        xb1['evaluated'] = True
        xb1['pass'] = bool(z <= XB1_Z_STOP)
        xb1['reading'] = ('consistent' if z <= XB1_Z_CONSISTENT else
                          'recorded (2 < z <= 3)' if z <= XB1_Z_STOP else
                          'not consistent (z > 3): false, a stop for the owner')
    xb1['summary'] = f'z = {z}'
    sdf = bv['ifp_sd_first_order']
    xb2 = {'reported': True, 'pass': None, 'definitions': 'the same z as XB1; values only',
           'beta_IFP_vs_baseline': dict(_xb_z(agg['beta_IFP'].get('mean'),
                                              agg['beta_IFP'].get('se'), bv['beta_eff'],
                                              sdf['beta_eff']),
                                        ref=bv['beta_eff'], sd_ref=sdf['beta_eff'],
                                        sd_ref_note='salt-baseline first-order sd'),
           'lambda_IFP_vs_baseline': dict(_xb_z(agg['lambda_IFP_s'].get('mean'),
                                                agg['lambda_IFP_s'].get('se'),
                                                bv['lambda_eff_s'], sdf['lambda_eff_s']),
                                          ref=bv['lambda_eff_s'], sd_ref=sdf['lambda_eff_s'],
                                          sd_ref_note='salt-baseline first-order sd'),
           'k_vs_X6': None, 'k_vs_P2_pilot': None,
           'note': "X6 and the P2 pilot are deck c2's: not compared for a salt variant"}
    base = {k: bv[k] for k in ('run_dir', 'variant', 'statepoint', 'spec_sha256',
                               'run_record_sha256', 'checks', 'pass')}
    return base, r6, xb1, xb2


def variant_bank_spec(statepoint, vrec: dict, seed: int) -> None:
    """delayed-columns banks of a variant: each statepoint lies in an eigen
    run directory of the same variant record, production budget, its seed."""
    rd = Path(statepoint).resolve().parent
    spec = _load_eigen_spec(rd)
    sv = spec.get('deck_variant') or {}
    _require((sv.get('record') or {}).get('sha256') == vrec['record']['sha256'],
             f'{statepoint}: its run is not of the variant record {vrec["variant"]}')
    _require(spec.get('budget_name') == 'production' and spec['settings']['seed'] == int(seed),
             f'{statepoint}: budget {spec.get("budget_name")!r}, seed {spec["settings"]["seed"]} '
             f'(the bank seed is {seed})')


def c2_bank_spec(statepoint) -> None:
    """delayed-columns banks of deck c2 (no --deck-record): a statepoint
    whose run directory holds an eigen spec of a salt variant is refused, so a
    variant's banks never become a c2-labeled bank record. A statepoint with no
    eigen spec beside it is read as before (the record pins P3's sha256)."""
    rd = Path(statepoint).resolve().parent
    if not (rd / EIGEN_SPEC_JSON).exists():
        return
    sv = _load_eigen_spec(rd).get('deck_variant')
    _require(sv is None, f'{statepoint}: its run is of the salt variant '
             f'{(sv or {}).get("variant")!r}; pass its variant record (--deck-record)')


def _generator():
    """scripts/msre_deck_c1.py of this tree (the P0/P11a generator)."""
    import importlib.util
    path = ROOT / 'scripts' / 'msre_deck_c1.py'
    spec = importlib.util.spec_from_file_location('msre_deck_c1_p11a', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def _reactors_state() -> dict:
    out = {}
    for label in ('c0', 'c1', 'c2'):
        d = ROOT / 'reactors' / f'MSRE-OpenMC_{label}'
        files = {n: P.sha256(d / n) if (d / n).is_file() else None for n in DECK_FILES}
        extra = sorted(q.name for q in d.iterdir() if q.name not in DECK_FILES) if d.is_dir() \
            else None
        out[label] = {'sha256': files, 'extra_files': extra,
                      'pass': files == DECK_PINS[label] and extra == []}
    return out


def _coreforge_cross_check(clone, G) -> dict:
    """Reported: the CoreForge files at the pinned commits (git show in the
    clone, no GIT_* in the environment) against the generator's sha256 pins,
    and the unit test's 13 number densities against its constants."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    rec = {'clone': str(Path(clone).resolve()), 'files': {}}
    prov = G.CF_PROVENANCE
    for key in ('post_fix', 'pre_fix', 'unit_test'):
        e = prov[key]
        r = subprocess.run(['git', '-C', str(clone), 'show', f'{e["commit"]}:{e["file"]}'],
                           capture_output=True, env=env)
        sha = hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None
        rec['files'][key] = {'commit': e['commit'], 'file': e['file'], 'returncode': r.returncode,
                             'sha256': sha, 'pin': e['sha256'], 'equal': sha == e['sha256']}
        if key == 'unit_test' and r.returncode == 0:
            txt = r.stdout.decode()
            got = {n: float(v) for n, v in re.findall(r"'(\w+)'\s*:\s*([0-9.eE+-]+)", txt)
                   if n in G.CF_TEST_NUMBER_DENSITIES}
            rec['unit_test_values_equal'] = got == G.CF_TEST_NUMBER_DENSITIES
    rec['pass'] = bool(all(f['equal'] for f in rec['files'].values())
                       and rec.get('unit_test_values_equal'))
    return rec


def cmd_salt_record(args) -> int:
    """P11a: the salt record (card B3) -> salt_record.json, manifest.json last."""
    out = Path(args.out_dir).resolve()
    _require('reactors' not in out.parts, '--out-dir: never under reactors/')
    G, gpath = _generator()
    root = Path(args.variants_root).resolve()
    before = _reactors_state()
    _require(all(v['pass'] for v in before.values()), f'reactors/ is not at its pins: {before}')
    out = _fresh_dir(out)
    sv1 = {}
    for label in ('c1', 'c2'):
        files, _ = G.build_c1(G.C0_DEFAULT, [G.ROD_TIP_DEFAULT] * 3, label)
        sha = {n: hashlib.sha256(files[n].encode('utf-8')).hexdigest() for n in DECK_FILES}
        on_disk = all(files[n].encode('utf-8') == (ROOT / 'reactors' / f'MSRE-OpenMC_{label}' / n)
                      .read_bytes() for n in DECK_FILES)
        sv1[label] = {'sha256': sha, 'equal_pins': sha == DECK_PINS[label],
                      'equal_reactors_bytes': on_disk}
    sv1_pass = all(v['equal_pins'] and v['equal_reactors_bytes'] for v in sv1.values())
    c2_dir = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
    variants, sv_pass = {}, True
    for v in SALT_VARIANTS:
        deck = root / 'decks' / v
        rpath = root / 'records' / v / VARIANT_RECORD_JSON
        vi = load_deck_record(rpath, deck)
        files, rec2 = G.build_variant(G.C0_DEFAULT, v)
        regen = {'deck_bytes': all(files[n].encode('utf-8') == (deck / n).read_bytes()
                                   for n in DECK_FILES),
                 'record_bytes': G._dumps(rec2).encode('utf-8') == rpath.read_bytes()}
        chk = G.sv_checks(v, deck, c2_dir)
        ok = bool(chk['pass'] and all(regen.values()))
        sv_pass &= ok
        variants[v] = {'card_id': vi['card_id'], 'definition': vi['definition'],
                       'record': vi['record'], 'deck': {'path': _rel(deck),
                                                        'sha256': vi['deck_sha256']},
                       'materials_differing_from_c2': vi['deck']['materials_differing'],
                       'regenerated_byte_identical': regen, 'checks': chk, 'pass': ok}
    # SF1: c0's salt against the pre-fix default (reported)
    c0m = ET.parse(ROOT / 'reactors' / 'MSRE-OpenMC_c0' / 'materials.xml').getroot()
    c0s = {n.get('name'): float(n.get('ao')) for n in
           next(e for e in c0m if e.get('id') == str(SALT)).findall('nuclide')}
    sp = json.loads((root / 'records' / 'c2-sp' / VARIANT_RECORD_JSON).read_text())
    fp = {k: float(x) for k, x in sp['material_11']['nuclides']}
    U = G.U_NUCLIDES
    u0, up = sum(c0s[u] for u in U), sum(fp[u] for u in U)
    sf1 = {'u_atom_fraction_c0': u0, 'u_atom_fraction_prefix_default': up,
           'u_ratio_c0_over_prefix': u0 / up, 'u_factor_route': G.C0_U_FACTOR,
           's_route': (1.0 - G.C0_U_FACTOR * up) / (1.0 - up),
           's_from_c0': (1.0 - u0) / (1.0 - up),
           'non_u_ratio_c0_over_prefix': {k: c0s[k] / fp[k] for k in c0s if k not in U},
           'max_rel_dev_route_vs_c0': variants['c2-sp']['checks']['items'][
               'SV2 pre-fix route U x 1.55 vs c0 material 11 ao (max rel)']['value'],
           'extra_uranium_fluorine': 'none: F/F_stoich of c0 = '
           f'{G.salt_numbers(G.atom_densities(next(e for e in c0m if e.get("id") == str(SALT))))["f_over_stoichiometric"]!r}',
           'reading': 'card SF1: c0 material 11 = the CoreForge pre-fix default with every U '
                      'nuclide x 1.55 and the rest x s (reported)'}
    # SF7: the table (reported)
    c2m = ET.parse(c2_dir / 'materials.xml').getroot()
    s0 = G.salt_numbers(G.atom_densities(next(e for e in c2m if e.get('id') == str(SALT))))
    sf7 = {'S0 (c2)': s0}
    for v in SALT_VARIANTS:
        sf7[f'{G.VARIANT_CARD_IDS[v]} ({v})'] = variants[v]['checks']['readings']
    sf7['Sc/S0 U-235 number density ratio'] = (
        variants['c2-sc']['checks']['readings']['u235_number_density_per_b_cm']
        / s0['u235_number_density_per_b_cm'])
    cf = _coreforge_cross_check(args.coreforge, G) if args.coreforge else None
    after = _reactors_state()
    sv8 = {'before': before, 'after': after, 'outputs_outside_reactors': (
        'reactors' not in root.parts and 'reactors' not in out.parts),
           'pass': all(v['pass'] for v in after.values()) and before == after
           and 'reactors' not in root.parts and 'reactors' not in out.parts}
    import openmc
    verdicts = {'SV1': sv1_pass,
                **{f'{c} ({v})': variants[v]['pass'] for v, c in
                   (('c2-sp', 'SV2 SV5 SV6'), ('c2-sa', 'SV3 SV5 SV6'), ('c2-sc', 'SV4 SV6'),
                    ('c2-sb', 'SV5 SV6'))},
                'SV8': sv8['pass']}
    rec = {'kind': KIND_SALT_RECORD, 'task': TASK, 'phase': PHASE_P11,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'generated': P.now(),
           'host': platform.node(), 'openmc_python': openmc.__version__,
           'generator': {'path': _rel(gpath), 'sha256': P.sha256(gpath)},
           'tool': _tool_record(), 'variants_root': _rel(root),
           'SV1': sv1, 'variants': variants, 'SV8': sv8, 'SF1': sf1, 'SF7': sf7,
           'coreforge_cross_check': cf,
           'deck_sha256': {v: variants[v]['deck']['sha256'] for v in SALT_VARIANTS},
           'record_sha256': {v: variants[v]['record']['sha256'] for v in SALT_VARIANTS},
           'reported': 'SF1 and SF7 are reported, not judged (card B3)',
           'verdicts': verdicts, 'pass': all(verdicts.values())}
    _write_json(out / SALT_RECORD_JSON, rec)
    _manifest(out, KIND_SALT_RECORD, [SALT_RECORD_JSON],
              {'phase': PHASE_P11, 'verdicts': verdicts, 'pass': rec['pass']})
    print(json.dumps({'verdicts': verdicts, 'pass': rec['pass'],
                      'record': str(out / SALT_RECORD_JSON)}, indent=1))
    return 0 if rec['pass'] else 1


def cmd_salt_baseline(args) -> int:
    """P11b stage 1 (card B4): the readings and checks of a salt-baseline run."""
    vrec = load_deck_record(args.deck_record)
    vals = salt_baseline_values(Path(args.run_dir), _variant_entry(vrec))
    out = _fresh_dir(args.out_dir)
    rec = {'kind': KIND_SALT_BASELINE, 'task': TASK, 'phase': 'TFM-MSRE P11b',
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'generated': P.now(),
           'tool': _tool_record_p2(), **vals}
    text = _dumps(rec)
    if vals.get('site') == 'necluster':
        text, _ident = _scrub_identity_text(text)
    P.write_atomic(out / SALT_BASELINE_JSON, text)
    _manifest(out, KIND_SALT_BASELINE, [SALT_BASELINE_JSON],
              {'phase': 'TFM-MSRE P11b', 'checks': vals['checks'], 'pass': vals['pass']})
    print(json.dumps({'variant': vals['variant'], 'k_combined': vals['k_combined'],
                      'beta_eff': vals['beta_eff'], 'lambda_eff_s': vals['lambda_eff_s'],
                      'checks': vals['checks'], 'pass': vals['pass']}, indent=1))
    return 0 if vals['pass'] else 1


# ------------------------------------------------------------ P11c: salt evaluate
#
# Card TASK-20261012-04 addendum 2026-11-20, B5 (P11c). `salt evaluate derive` writes the
# reduced flow case of one variant (S0 = deck c2 as of record, or a salt variant) from
# configs/tfm/msre_c2_flow_C2.yaml: the primary and the flow_off variant only, with name,
# outputs.dir, source.replicas, source.gate_records and operator.delayed_columns changed and
# checked key by key against the resolved c2 config (run_tfm unchanged runs it). `salt
# evaluate impact` reads the run_tfm outputs of every variant's case, judges the controls
# C1-C3, and writes the readings, the path-step differences and the regeneration triggers
# T1-T4 into salt_impact.json. Readings are reported, never judged; a trigger is a reading
# for the owner (Q58), not an exit code.

PHASE_P11C = 'TFM-MSRE P11c'
KIND_SALT_CASE = 'msre salt reduced flow case'
KIND_SALT_IMPACT = 'msre salt impact record'
SALT_CASE_JSON, SALT_IMPACT_JSON = 'salt_case.json', 'salt_impact.json'
SALT_FLOW_BASE = ROOT / 'configs' / 'tfm' / 'msre_c2_flow_C2.yaml'
SALT_S0 = 'S0'
SALT_EVAL_VARIANTS = (SALT_S0,) + SALT_VARIANTS
SALT_KEPT_VARIANT = 'flow_off'
SALT_CHANGED_KEYS = ('name', 'outputs.dir', 'source.replicas', 'source.gate_records',
                     'operator.delayed_columns')
SALT_REMOVED_REPORTING = ('systematics', 'cross_mesh', 'claim_rule')
SALT_PATH_STEPS = ((SALT_S0, 'c2-sc'), ('c2-sc', 'c2-sp'), ('c2-sp', 'c2-sa'), ('c2-sa', 'c2-sb'))
SALT_TARGET_DEFAULT = 'c2-sa'                 # owner Q59 (2026-11-20)
SALT_KERNEL_INDICES = (10, 20, 30, 40)       # 0.1, 1, 10, 100 rad/s on the 61-point grid
SALT_KERNEL_DETECTOR, SALT_KERNEL_MODE = 'production', 'nu'
SALT_TRIGGER_SIGMAS = 3.0
SALT_TRIGGERS = {   # card B5: fires when |D|/scale > limit and |D| > 3 sigma_D (strict)
    'T1': {'reading': 'drho_circ_pcm', 'scale': 216.09, 'limit': 0.02,
           'rule': '|D|/216.09 > 0.02 (drho_circ, P7 columns, C2)'},
    'T2': {'reading': 'beta_op_ratio', 'scale': 1.0, 'limit': 0.007,
           'rule': '|D| > 0.007 (beta^op flow/static ratio; absolute)'},
    'T3': {'reading': 'beta_op_static', 'scale': 0.006865, 'limit': 0.02,
           'rule': '|D|/0.006865 > 0.02 (beta^op static)'},
    'T4': {'reading': 'lambda_IFP_s', 'scale': 3.218e-4, 'limit': 0.05,
           'rule': '|D|/3.218e-4 > 0.05 (Lambda_IFP, replica means of the gate record)'}}
SALT_C1 = {'drho_pcm': 1e-6, 'k_rel': 1e-11, 'K_rel': 1e-8, 'backward_error': 1e-12}
SALT_C2 = {'drho_pcm': 1e-8, 'k_rel': 1e-12, 'K_rel': 1e-9}
SALT_C3 = {'F0_k_rel': 1e-13, 'F1_conservation': 1e-13, 'backward_error': 1e-12}
SALT_GRID_ULP = 4    # owner 2026-11-22 'Grid check to a few ulp' (originally bitwise grids)
SALT_LABEL_SUFFIX = {'primary': '', SALT_KEPT_VARIANT: f'_variant_{SALT_KEPT_VARIANT}'}
EIGEN_EXPORT_NPZ, DC_EXPORT_NPZ = 'tfm_msre_matrices.npz', 'tfm_msre_delayed_columns.npz'
RUN_TFM_NPZ = 'tfm_kernel.npz'


def _salt_scrub(text: str, site: str) -> str:
    return _scrub_identity_text(text)[0] if site == 'necluster' else text


def _salt_relpath(target, base_dir) -> str:
    return Path(os.path.relpath(Path(target).resolve(), Path(base_dir).resolve())).as_posix()


def _salt_json(path: Path, what: str) -> dict:
    _require(path.is_file(), f'{what}: {path} not found')
    try:
        obj = json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f'{what}: {path} is not JSON ({exc})') from None
    _require(isinstance(obj, dict), f'{what}: {path} is not a JSON object')
    return obj


def _salt_identity(man: dict, vrec, what: str) -> None:
    """S0 (vrec None): no deck_variant; a variant: its record's variant and sha256."""
    dv = man.get('deck_variant')
    if vrec is None:
        _require(dv is None, f'{what}: of the salt variant {(dv or {}).get("variant")!r}, not of '
                 'deck c2 (S0)')
        return
    _require(isinstance(dv, dict) and dv.get('variant') == vrec['variant']
             and (dv.get('record') or {}).get('sha256') == vrec['record']['sha256'],
             f'{what}: deck variant {(dv or {}).get("variant")!r} is not the record of '
             f'{vrec["variant"]} ({vrec["record"]["sha256"]})')
    files = man.get('deck_files_sha256')
    if isinstance(files, dict):
        _require(files == vrec['deck_sha256'], f'{what}: deck files differ from the record of '
                 f'{vrec["variant"]}')


def _salt_export(d, vrec, *, kind: str, npz: str, what: str) -> dict:
    """An eigen or delayed-column export directory: its manifest's kind,
    production budget, seed and npz sha256 (artifacts_sha256; the npz is
    hashed and must agree when it is present)."""
    d = Path(d).resolve()
    man = _salt_json(d / MANIFEST, what)
    _require(man.get('kind') == kind, f'{what} {d}: kind {man.get("kind")!r} (not {kind!r})')
    _require(man.get('budget_name') == 'production', f'{what} {d}: budget '
             f'{man.get("budget_name")!r} (not production)')
    seed = (man.get('budget') or {}).get('seed')
    _require(isinstance(seed, int) and not isinstance(seed, bool), f'{what} {d}: no budget seed')
    sha = (man.get('artifacts_sha256') or {}).get(npz)
    _require(isinstance(sha, str) and re.fullmatch(r'[0-9a-f]{64}', sha) is not None,
             f'{what} {d}: no sha256 of {npz} in its manifest')
    present = (d / npz).is_file()
    if present:
        _require(P.sha256(d / npz) == sha, f'{what} {d}: {npz} differs from its manifest\'s '
                 'sha256')
    _salt_identity(man, vrec, f'{what} {d}')
    return {'dir': d, 'id': f'seed{seed}', 'seed': seed, 'npz_sha256': sha,
            'npz_present': present, 'manifest_sha256': P.sha256(d / MANIFEST)}


def _salt_gate_record(d, vrec, exports: list, waived=()) -> dict:
    """The eigen analyze gate record of the replicas: kind, its analysis files
    at the manifest's sha256, the reader's gate rule (R2, R3, R4, R4
    refinement; XB1 for a necluster build), the deck identity, and exactly
    the given exports (by manifest sha256)."""
    d = Path(d).resolve()
    man = _salt_json(d / MANIFEST, 'gate record')
    _require(man.get('kind') == KIND_GATES, f'gate record {d}: kind {man.get("kind")!r}')
    res = man.get('results') or {}
    _require({'analysis.json', 'gates.json'} <= set(res), f'gate record {d}: no analysis.json '
             'and gates.json in its results')
    for n, sha in res.items():
        _require(P.sha256(d / 'analysis' / n) == sha, f'gate record {d}: analysis/{n} differs '
                 'from its manifest')
    _salt_identity(man, vrec, f'gate record {d}')
    gs = man.get('gate_summary') or {}
    build = (man.get('build') or {}).get('name')
    need = ['R2_neutrality', 'R3_beta', 'R4_lambda', 'R4_refinement'] + (
        ['XB1_k_vs_I5'] if build == C.NECLUSTER_BUILD_NAME else [])
    bad = [k for k in need if gs.get(k) is not True and k not in waived]
    _require(not bad, f'gate record {d}: {bad} not true (the gate-record reader refuses it)')
    for k in waived:
        _require(gs.get(k) is False, f'gate record {d}: {k} is not the failed gate the owner\'s '
                 'ruling names')
    ana = _salt_json(d / 'analysis' / 'analysis.json', 'gate record analysis')
    got = sorted(r.get('export_manifest_sha256') for r in ana.get('replicas') or [])
    want = sorted(e['manifest_sha256'] for e in exports)
    _require(got == want, f'gate record {d}: its replicas are not the given exports (manifest '
             'sha256)')
    return {'dir': d, 'manifest_sha256': P.sha256(d / MANIFEST), 'gate_summary': gs,
            'build': build, 'n_replicas': len(got)}


def _salt_baseline_input(path, vrec) -> dict:
    """S0: the P1 baseline record (I5 pass); a variant: its salt_baseline.json
    (P11b stage 1; the variant's record, pass)."""
    p = Path(path).resolve()
    rec = _salt_json(p, '--baseline')
    if vrec is None:
        _require(rec.get('kind') == KIND_BASELINE and (rec.get('I5') or {}).get('pass') is True,
                 f'--baseline {p}: not a P1 baseline record with I5 passing (S0)')
    else:
        _require(rec.get('kind') == KIND_SALT_BASELINE and rec.get('variant') == vrec['variant']
                 and ((rec.get('deck_variant') or {}).get('record') or {}).get('sha256')
                 == vrec['record']['sha256'] and rec.get('pass') is True,
                 f'--baseline {p}: not a passing salt-baseline record of {vrec["variant"]}')
    return {'path': p, 'sha256': P.sha256(p), 'kind': rec.get('kind')}


# Owner 2026-11-22 ("Finding, proceed with Sc"; P11b final record, owner_rulings "Sc R4 (2)"):
# Sc enters P11c on its pooled 15-replica gate record, whose R4 fails, every reading caveated.
# derive takes that record only with --owner-ruling, the final P11b record pinned here.
SALT_SC_RULING_SHA256 = 'afc120ecb82cb827a43fa3fa229e92a8be0ab071a0c44fbe5a0b58d773809234'
SALT_SC_RULING_KIND = 'P11b final record (salt-variant transport on the cluster)'
SALT_SC_RULING_ID = 'Sc R4 (2)'
SALT_SC_RULING_PREFIX = 'Finding, proceed with Sc'
SALT_SC_WAIVED = ('R4_lambda',)
SALT_WAIVER_JSON = 'gate_waiver.json'
KIND_GATE_WAIVER = 'msre gate waiver'      # read by msrnoise.config (TFM_GATE_WAIVER_KIND)


def salt_owner_ruling(path, variant: str, gate_dir) -> dict:
    """The owner's Sc R4 ruling (P11b final record, sha256 pinned): only for
    c2-sc and only for the pooled gate record the final record names (by its
    manifest sha256); the waiver covers R4_lambda alone."""
    p = Path(path).resolve()
    _require(variant == 'c2-sc', f'--owner-ruling is for c2-sc (the Sc R4 ruling), not {variant}')
    _require(p.is_file(), f'--owner-ruling {p} not found')
    sha = P.sha256(p)
    _require(sha == SALT_SC_RULING_SHA256, f'--owner-ruling {p} (sha256 {sha}) is not the pinned '
             f'P11b final record ({SALT_SC_RULING_SHA256})')
    rec = _salt_json(p, '--owner-ruling')
    _require(rec.get('kind') == SALT_SC_RULING_KIND, f'--owner-ruling {p}: kind {rec.get("kind")!r}')
    rulings = {r.get('id'): r for r in rec.get('owner_rulings') or [] if isinstance(r, dict)}
    rul = rulings.get(SALT_SC_RULING_ID) or {}
    _require(str(rul.get('ruling', '')).startswith(SALT_SC_RULING_PREFIX),
             f'--owner-ruling {p}: no ruling {SALT_SC_RULING_ID!r} "{SALT_SC_RULING_PREFIX}"')
    sc = (rec.get('stage2') or {}).get('c2-sc') or {}
    pooled = sc.get('pooled_15_gates') or {}
    gsha = P.sha256(Path(gate_dir).resolve() / MANIFEST)
    _require(pooled.get('manifest_sha256') == gsha, f'--owner-ruling {p}: the ruled gate record '
             f'(manifest sha256 {pooled.get("manifest_sha256")}) is not --gate-record ({gsha})')
    diag = [r.get('diagnostic') for r in rulings.values() if r.get('diagnostic')]
    return {'record': {'path': p, 'sha256': sha}, 'ruling_id': SALT_SC_RULING_ID,
            'ruling': rul.get('ruling'), 'original': rul.get('original'),
            'declined': rul.get('declined'), 'waived': list(SALT_SC_WAIVED),
            'gate_record_manifest_sha256': gsha, 'R4': pooled.get('R4_lambda'),
            'caveat': sc.get('caveat'), 'diagnostic': diag[0] if diag else None}


def _salt_pin_normalized(obj):
    """A resolved config with every pinned path ({path, sha256}) replaced by a
    marker: pinned inputs compare by their sha256."""
    if isinstance(obj, dict):
        out = {k: _salt_pin_normalized(v) for k, v in obj.items()}
        if 'path' in obj and 'sha256' in obj:
            out['path'] = '<pinned by sha256>'
        return out
    if isinstance(obj, list):
        return [_salt_pin_normalized(x) for x in obj]
    return obj


def _salt_diff(a, b, prefix='') -> list:
    """Key paths (dotted, [i] for list items) where a and b differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            p = f'{prefix}.{k}' if prefix else str(k)
            out += [p] if (k not in a or k not in b) else _salt_diff(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in _salt_diff(u, v, f'{prefix}[{i}]')]
    return [] if (type(a) is type(b) and a == b) else [prefix]


def _salt_under(path: str, key: str) -> bool:
    return path == key or path.startswith(key + '.') or path.startswith(key + '[')


def salt_key_check(base_resolved: dict, derived_resolved: dict) -> dict:
    """The key-by-key check of card B5: the derived resolved config equals the
    base's except name, outputs.dir, source.replicas, source.gate_records
    (path and sha256; the id kept), operator.delayed_columns, the variants
    (the base's flow_off only, inheriting the new delayed-column set) and the
    reporting keys that need the removed variants or c2's own columns
    (systematics, cross_mesh, claim_rule; absent from the derived case).
    Pinned paths compare by their sha256."""
    a = _salt_pin_normalized(base_resolved)
    b = _salt_pin_normalized(derived_resolved)
    diffs = _salt_diff(a, b)
    removed = [f'reporting.{k}' for k in SALT_REMOVED_REPORTING]
    allowed = list(SALT_CHANGED_KEYS) + ['variants'] + removed
    unexpected = [p for p in diffs if not any(_salt_under(p, k) for k in allowed)]
    problems = []
    flow_off = [v for v in a.get('variants') or [] if v.get('id') == SALT_KEPT_VARIANT]
    if len(flow_off) != 1:
        problems.append(f'the base config has no single {SALT_KEPT_VARIANT} variant')
    else:
        base_dc = (a.get('operator') or {}).get('delayed_columns')
        if flow_off[0].get('delayed_columns') != base_dc:
            problems.append(f'the base {SALT_KEPT_VARIANT} does not inherit the primary\'s '
                            'delayed-column set')
        want = dict(flow_off[0], delayed_columns=(b.get('operator') or {}).get('delayed_columns'))
        if b.get('variants') != [want]:
            problems.append(f'variants are not the base\'s {SALT_KEPT_VARIANT} only (inheriting the '
                            'new delayed-column set)')
    for k in SALT_REMOVED_REPORTING:
        if k not in (a.get('reporting') or {}):
            problems.append(f'reporting.{k} is not in the base config')
        if k in (b.get('reporting') or {}):
            problems.append(f'reporting.{k} is kept (it is removed)')
    ga, gb = (a.get('source') or {}).get('gate_records'), (b.get('source') or {}).get('gate_records')
    if not (isinstance(ga, list) and isinstance(gb, list) and len(ga) == len(gb) == 1
            and ga[0].get('id') == gb[0].get('id')):
        problems.append('source.gate_records: one record with the base\'s id')
    da = (a.get('operator') or {}).get('delayed_columns') or {}
    db = (b.get('operator') or {}).get('delayed_columns') or {}
    if da.get('mesh') != db.get('mesh') or not db.get('replicas'):
        problems.append('operator.delayed_columns: the base\'s mesh and at least one kernel')
    if len((b.get('source') or {}).get('replicas') or []) < 2:
        problems.append('source.replicas: at least two replicas')
    oa, ob = dict(a.get('outputs') or {}), dict(b.get('outputs') or {})
    oa.pop('dir', None)
    ob.pop('dir', None)
    if oa != ob:
        problems.append('outputs: only dir may change')
    return {'differences': diffs, 'allowed': allowed, 'unexpected': unexpected,
            'problems': problems, 'pass': not unexpected and not problems,
            'rule': 'card B5: changed only name, outputs.dir, source.replicas, '
                    'source.gate_records, operator.delayed_columns; variants = flow_off; '
                    'reporting.systematics, cross_mesh, claim_rule removed (they need the removed '
                    'variants or pin c2\'s own columns); pinned paths compared by sha256'}


def _salt_pinned_file(path: Path, sha: str, what: str) -> Path:
    _require(path.is_file() and P.sha256(path) == sha, f'{what}: {path} is not the pinned file '
             f'(sha256 {sha})')
    return path


def salt_derive_case(args) -> tuple:
    """(raw YAML dict, record, base case) of the reduced flow case of args.variant, with
    every path relative to the output directory args.out_dir (not created)."""
    import yaml  # noqa: F401  (load_yaml's dependency; dump in cmd)
    from msrnoise import config as cfg
    v = args.variant
    _require(v in SALT_EVAL_VARIANTS, f'--variant {v!r} is not one of {SALT_EVAL_VARIANTS}')
    out = Path(args.out_dir).resolve()
    base_path = Path(args.base_config).resolve()
    raw = cfg.load_yaml(base_path)
    base = cfg.load_tfm_case(base_path)
    anchor = base_path.parent
    vrec = None
    if v == SALT_S0:
        _require(args.deck_record is None, '--deck-record is for a salt variant, not S0')
    else:
        _require(args.deck_record is not None, f'{v}: --deck-record (its variant record) is '
                 'required')
        vrec = load_deck_record(args.deck_record)
        _require(vrec['variant'] == v, f'--deck-record is the record of {vrec["variant"]}, not {v}')
    src = raw['source']
    dcb = raw['operator'].get('delayed_columns')
    _require(isinstance(dcb, dict), f'{base_path}: no operator.delayed_columns')
    if v == SALT_S0 and not args.exports:
        exp_dirs = [_resolve_p(anchor, r['path']) for r in src['replicas']]
    else:
        _require(bool(args.exports), f'{v}: --exports is required')
        exp_dirs = [Path(x) for x in args.exports]
    if v == SALT_S0 and not args.delayed_columns:
        dc_dirs = [_resolve_p(anchor, r['path']) for r in dcb['replicas']]
    else:
        _require(bool(args.delayed_columns), f'{v}: --delayed-columns is required')
        dc_dirs = [Path(x) for x in args.delayed_columns]
    if v == SALT_S0 and args.gate_record is None:
        _require(len(src.get('gate_records') or []) == 1, f'{base_path}: one gate record')
        gate_dir = _resolve_p(anchor, src['gate_records'][0]['path']).parent
    else:
        _require(args.gate_record is not None, f'{v}: --gate-record is required')
        gate_dir = Path(args.gate_record)
    exports = sorted((_salt_export(d, vrec, kind=KIND_EIGEN_EXPORT, npz=EIGEN_EXPORT_NPZ,
                                   what='export') for d in exp_dirs), key=lambda e: e['seed'])
    dcs = sorted((_salt_export(d, vrec, kind=KIND_DC_EXPORT, npz=DC_EXPORT_NPZ,
                               what='delayed-column export') for d in dc_dirs),
                 key=lambda e: e['seed'])
    for what, items in (('exports', exports), ('delayed-column exports', dcs)):
        seeds = [e['seed'] for e in items]
        _require(len(set(seeds)) == len(seeds), f'{what}: seeds {seeds} repeat')
    if v == SALT_S0:   # S0's inputs are the base case's own pins, given or not
        bdc = dcb['replicas']
        for what, got, want in (
                ('--exports', sorted(e['npz_sha256'] for e in exports),
                 sorted(r['sha256'].lower() for r in src['replicas'])),
                ('--delayed-columns', sorted(e['npz_sha256'] for e in dcs),
                 sorted(r['sha256'].lower() for r in bdc)),
                ('--gate-record', [P.sha256(Path(gate_dir).resolve() / MANIFEST)],
                 [g['sha256'].lower() for g in src.get('gate_records') or []])):
            _require(got == want, f'S0: {what} do not pin the base case\'s sha256 (S0 is deck c2 '
                     'as of record)')
    ruling = None
    if getattr(args, 'owner_ruling', None) is not None:
        ruling = salt_owner_ruling(args.owner_ruling, v, gate_dir)
    gate = _salt_gate_record(gate_dir, vrec, exports,
                             waived=() if ruling is None else ruling['waived'])
    baseline = _salt_baseline_input(args.baseline, vrec)
    # pinned inputs the derived case keeps: the volume record and the register
    vol = raw['operator']['flow']['volume_record']
    vol_dir = Path(args.volume_record) if args.volume_record else _resolve_p(anchor, vol['path'])
    _salt_pinned_file(vol_dir / VOLUME_JSON, vol['sha256'], 'volume record')
    reg = raw['reporting']['register']
    reg_file = Path(args.register) if args.register else _resolve_p(anchor, reg['path'])
    _salt_pinned_file(reg_file, reg['sha256'], 'discrepancy register')
    card_id = SALT_S0 if vrec is None else vrec['card_id']
    name = f'{raw["name"]}_p11c_{card_id}'
    new = json.loads(json.dumps(raw))
    new['name'] = name
    new['outputs']['dir'] = f'00runs/tfm_msre/{name}'
    new['source']['replicas'] = [{'id': e['id'], 'path': _salt_relpath(e['dir'], out),
                                  'sha256': e['npz_sha256']} for e in exports]
    g0 = src['gate_records'][0]
    new['source']['gate_records'] = [{'id': g0['id'],
                                      'path': _salt_relpath(gate['dir'] / MANIFEST, out),
                                      'sha256': gate['manifest_sha256']}]
    new['operator']['delayed_columns'] = {
        'id': dcb['id'] if vrec is None else f'p11_{v}',
        'replicas': [{'id': e['id'], 'path': _salt_relpath(e['dir'], out),
                      'sha256': e['npz_sha256']} for e in dcs]}
    if 'mesh' in dcb:
        new['operator']['delayed_columns']['mesh'] = dcb['mesh']
    new['operator']['flow']['volume_record']['path'] = _salt_relpath(vol_dir, out)
    kept = [x for x in raw.get('variants') or [] if x.get('id') == SALT_KEPT_VARIANT]
    _require(len(kept) == 1, f'{base_path}: no single {SALT_KEPT_VARIANT} variant')
    fo = json.loads(json.dumps(kept[0]))
    if isinstance(fo.get('flow'), dict) and 'volume_record' in fo['flow']:
        _require(fo['flow']['volume_record'].get('sha256') == vol['sha256'],
                 f'{SALT_KEPT_VARIANT}: another volume record than the primary\'s')
        fo['flow']['volume_record']['path'] = _salt_relpath(vol_dir, out)
    new['variants'] = [fo]
    for k in SALT_REMOVED_REPORTING:
        new['reporting'].pop(k, None)
    new['reporting']['register']['path'] = _salt_relpath(reg_file, out)
    waiver_text = None
    if ruling is not None:         # owner 2026-11-22 "Opt-in waiver in src": the case pins it
        wrec = {'kind': KIND_GATE_WAIVER, 'version': 1, 'task': TASK, 'phase': PHASE_P11C,
                'variant': v, 'gate_record_sha256': gate['manifest_sha256'],
                'waives': list(ruling['waived']), 'R4': ruling['R4'],
                'ruling': {'id': ruling['ruling_id'], 'ruling': ruling['ruling'],
                           'original': ruling['original'], 'declined': ruling['declined'],
                           'record': {'path': _salt_relpath(ruling['record']['path'], out),
                                      'sha256': ruling['record']['sha256']}},
                'caveat': ruling['caveat'], 'diagnostic': ruling['diagnostic']}
        waiver_text = _salt_scrub(_dumps(wrec), args.site)
        new['source']['gate_records'][0]['waiver'] = {
            'path': SALT_WAIVER_JSON,
            'sha256': hashlib.sha256(waiver_text.encode('utf-8')).hexdigest()}
    caveat = None if ruling is None else {
        'waiver': dict(new['source']['gate_records'][0]['waiver']),
        'text': ruling['caveat'], 'failed_gates': ruling['waived'], 'R4': ruling['R4'],
        'diagnostic': ruling['diagnostic'],
        'owner_ruling': {'path': _salt_relpath(ruling['record']['path'], out),
                         'sha256': ruling['record']['sha256'], 'id': ruling['ruling_id'],
                         'ruling': ruling['ruling'], 'original': ruling['original'],
                         'declined': ruling['declined']}}
    rec = {'variant': v, 'card_id': card_id, 'name': name, **({} if caveat is None else
                                                             {'caveat': caveat}),
           'deck_variant': None if vrec is None else _variant_entry(vrec),
           'base_config': {'path': _rel(base_path), 'sha256': P.sha256(base_path),
                           'case_sha256': base['sha256'],
                           'physics_sha256': base['physics_sha256']},
           'inputs': {
               'replicas': [{'id': e['id'], 'seed': e['seed'], 'dir': _salt_relpath(e['dir'], out),
                             'manifest_sha256': e['manifest_sha256'],
                             'npz_sha256': e['npz_sha256'], 'npz_present': e['npz_present']}
                            for e in exports],
               'gate_record': {'dir': _salt_relpath(gate['dir'], out),
                               'manifest_sha256': gate['manifest_sha256'],
                               'gate_summary': gate['gate_summary'], 'build': gate['build'],
                               'n_replicas': gate['n_replicas']},
               'delayed_columns': [{'id': e['id'], 'seed': e['seed'],
                                    'dir': _salt_relpath(e['dir'], out),
                                    'manifest_sha256': e['manifest_sha256'],
                                    'npz_sha256': e['npz_sha256'],
                                    'npz_present': e['npz_present']} for e in dcs],
               'baseline': {'path': _salt_relpath(baseline['path'], out),
                            'sha256': baseline['sha256'], 'kind': baseline['kind']},
               'volume_record': {'dir': _salt_relpath(vol_dir, out), 'sha256': vol['sha256']},
               'register': {'path': _salt_relpath(reg_file, out), 'sha256': reg['sha256']}}}
    if waiver_text is not None:
        rec['_waiver_text'] = waiver_text
    return new, rec, base


def _resolve_p(anchor: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else anchor / p


def cmd_salt_evaluate_derive(args) -> int:
    """P11c (card B5): the reduced flow case of one variant -> <name>.yaml,
    salt_case.json, manifest.json last."""
    import yaml
    from msrnoise import config as cfg
    out = Path(args.out_dir)
    _require('reactors' not in out.resolve().parts, '--out-dir: never under reactors/')
    _require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
             f'{out} exists and is not empty; outputs are append-only, choose a fresh directory')
    new, rec, base = salt_derive_case(args)
    out = _fresh_dir(out)
    yname = f'{rec["name"]}.yaml'
    head = (f'# TASK-20261012-04 P11c (card addendum 2026-11-20, B5): the reduced flow case of '
            f'{rec["card_id"]}\n# derived by tools/tfm_msre.py salt evaluate derive from '
            f'{rec["base_config"]["path"]} (sha256 {rec["base_config"]["sha256"]}):\n# the '
            'primary and flow_off only; name, outputs.dir, source.replicas, source.gate_records '
            'and\n# operator.delayed_columns changed; reporting.systematics, cross_mesh and '
            'claim_rule removed.\n# Paths are relative to this file. Not committed; run with '
            'run_tfm unchanged (12 threads).\n')
    text = head + yaml.safe_dump(new, sort_keys=False, default_flow_style=None, width=100)
    waiver_text = rec.pop('_waiver_text', None)
    if waiver_text is not None:
        P.write_atomic(out / SALT_WAIVER_JSON, waiver_text)
    P.write_atomic(out / yname, _salt_scrub(text, args.site))
    derived = cfg.load_tfm_case(out / yname)
    check = salt_key_check(base['resolved_config'], derived['resolved_config'])
    rec.update(kind=KIND_SALT_CASE, task=TASK, phase=PHASE_P11C,
               artifact_schema_version=ARTIFACT_SCHEMA_VERSION, generated=P.now(),
               site=args.site, tool=_tool_record_p2(),
               case={'yaml': yname, 'sha256': P.sha256(out / yname),
                     'case_sha256': derived['sha256'],
                     'physics_sha256': derived['physics_sha256']},
               key_check=check)
    rec['tool'] = {k: rec['tool'][k] for k in ('sha256_at_import', 'tools_sha256')}
    if not check['pass']:
        (out / yname).rename(out / (yname + '.refused'))
        raise ValueError(f'the derived case fails the key-by-key check: unexpected '
                         f'{check["unexpected"]}, problems {check["problems"]}')
    P.write_atomic(out / SALT_CASE_JSON, _salt_scrub(_dumps(rec), args.site))
    _manifest(out, KIND_SALT_CASE, [yname, SALT_CASE_JSON]
              + ([SALT_WAIVER_JSON] if waiver_text is not None else []),
              {'phase': PHASE_P11C, 'variant': rec['variant'], 'case_sha256': derived['sha256']})
    print(json.dumps({'variant': rec['variant'], 'yaml': str(out / yname),
                      'case_sha256': derived['sha256'], 'key_check': check['pass'],
                      'differences': len(check['differences'])}, indent=1))
    return 0


# ---- impact: inputs

def _salt_load_case(derive_dir, run_dir) -> dict:
    """A derive record and its run_tfm output, bound by case_sha256 and the
    replica npz sha256 (in order); the gate record and baseline re-hashed."""
    from msrnoise import config as cfg
    dd = Path(derive_dir).resolve()
    man = _salt_json(dd / MANIFEST, 'derive record')
    for n, sha in (man.get('files_sha256') or {}).items():
        _require(P.sha256(dd / n) == sha, f'derive record {dd}: {n} differs from its manifest')
    rec = _salt_json(dd / SALT_CASE_JSON, 'derive record')
    _require(rec.get('kind') == KIND_SALT_CASE and rec.get('variant') in SALT_EVAL_VARIANTS,
             f'derive record {dd}: kind {rec.get("kind")!r}')
    y = dd / rec['case']['yaml']
    _require(P.sha256(y) == rec['case']['sha256'], f'derive record {dd}: the YAML differs')
    case_sha = cfg.load_tfm_case(y)['sha256']
    _require(case_sha == rec['case']['case_sha256'], f'derive record {dd}: the YAML resolves to '
             'another case')
    rd = Path(run_dir).resolve()
    rman = _salt_json(rd / MANIFEST, 'run_tfm output')
    if rec.get('caveat') is not None:
        _require(rman.get('caveated') is True, f'run {rd}: the derived case carries a gate '
                 'waiver, the run manifest is not caveated')
    _require(rman.get('case_sha256') == case_sha, f'run {rd}: case_sha256 is not the derived '
             f'case of {rec["variant"]}')
    npz_sha = P.sha256(rd / RUN_TFM_NPZ)
    _require((rman.get('artifacts_sha256') or {}).get(RUN_TFM_NPZ) == npz_sha,
             f'run {rd}: {RUN_TFM_NPZ} differs from its manifest')
    reps = (rman.get('inputs') or {}).get('replicas') or []
    want = [(r['id'], r['npz_sha256']) for r in rec['inputs']['replicas']]
    _require([(r.get('id'), r.get('npz_sha256')) for r in reps] == want,
             f'run {rd}: its replicas are not the derived case\'s (id, npz sha256, order)')
    gd = dd / rec['inputs']['gate_record']['dir']
    _require(P.sha256(gd / MANIFEST) == rec['inputs']['gate_record']['manifest_sha256'],
             f'derive record {dd}: the gate record differs')
    gman = _salt_json(gd / MANIFEST, 'gate record')
    for n, sha in (gman.get('results') or {}).items():
        _require(P.sha256(gd / 'analysis' / n) == sha, f'gate record {gd}: analysis/{n} differs')
    bp = dd / rec['inputs']['baseline']['path']
    _require(P.sha256(bp) == rec['inputs']['baseline']['sha256'],
             f'derive record {dd}: the baseline record differs')
    with np.load(rd / RUN_TFM_NPZ, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    labels = [str(x) for x in arrays['replica_labels']]
    _require(len(labels) == len(want) and all(lab.split(':')[-1].rstrip('/').split('/')[-1]
                                               == Path(r['dir']).name
                                               for lab, r in zip(labels, rec['inputs']['replicas'])),
             f'run {rd}: replica labels {labels} do not follow the derived replicas')
    return {'variant': rec['variant'], 'card_id': rec['card_id'], 'record': rec,
            'caveat': rec.get('caveat'),
            'derive_dir': dd, 'run_dir': rd, 'manifest': rman, 'arrays': arrays,
            'seeds': [r['seed'] for r in rec['inputs']['replicas']],
            'npz_sha256': [r['npz_sha256'] for r in rec['inputs']['replicas']],
            'gates': _salt_json(gd / 'analysis' / 'gates.json', 'gate record'),
            'analysis': _salt_json(gd / 'analysis' / 'analysis.json', 'gate record'),
            'baseline': _salt_json(bp, 'baseline'),
            'inputs': {'derive_record_sha256': P.sha256(dd / SALT_CASE_JSON),
                       'run_manifest_sha256': P.sha256(rd / MANIFEST),
                       'run_npz_sha256': npz_sha, 'case_sha256': case_sha,
                       'physics_sha256': rman.get('physics_sha256'),
                       'gate_record_manifest_sha256': rec['inputs']['gate_record'][
                           'manifest_sha256'],
                       'baseline_sha256': rec['inputs']['baseline']['sha256']}}


def _salt_run_arrays(d) -> dict:
    """A plain run_tfm output (the C1 reference): manifest and arrays."""
    d = Path(d).resolve()
    man = _salt_json(d / MANIFEST, 'reference run')
    npz_sha = P.sha256(d / RUN_TFM_NPZ)
    _require((man.get('artifacts_sha256') or {}).get(RUN_TFM_NPZ) == npz_sha,
             f'reference run {d}: {RUN_TFM_NPZ} differs from its manifest')
    with np.load(d / RUN_TFM_NPZ, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return {'run_dir': d, 'manifest': man, 'arrays': arrays,
            'npz_sha256': [r.get('npz_sha256') for r in (man.get('inputs') or {}).get('replicas')
                           or []],
            'inputs': {'run_manifest_sha256': P.sha256(d / MANIFEST), 'run_npz_sha256': npz_sha,
                       'case_sha256': man.get('case_sha256'),
                       'physics_sha256': man.get('physics_sha256')}}


# ---- impact: statistics

def _salt_rep(values, seeds, source: str) -> dict:
    x = np.asarray(values, dtype=float)
    _require(x.ndim == 1 and x.size == len(seeds) and x.size >= 1, f'{source}: {x.size} values '
             f'for {len(seeds)} seeds')
    sd = float(x.std(ddof=1)) if x.size > 1 else None
    return {'mean': float(x.mean()), 'sd': sd, 'se': None if sd is None else sd / math.sqrt(x.size),
            'n': int(x.size), 'values': x.tolist(), 'seeds': list(seeds), 'source': source}


def _salt_single(value, sd, source: str) -> dict:
    return {'value': float(value), 'sd': None if sd is None else float(sd), 'source': source}


def salt_difference(a: dict, b: dict) -> dict:
    """D = b - a. Replica readings pair when both carry the same seed set
    (aligned by seed): D = mean of the per-seed differences, sigma_D = their
    sd (ddof 1)/sqrt(n). Otherwise independent: sigma_D = sqrt(se_a^2 + se_b^2)
    (a single run's sd for a baseline value)."""
    if 'values' in a and 'values' in b:
        if sorted(a['seeds']) == sorted(b['seeds']) and len(set(a['seeds'])) == len(a['seeds']):
            va = dict(zip(a['seeds'], a['values']))
            vb = dict(zip(b['seeds'], b['values']))
            d = np.array([vb[s] - va[s] for s in sorted(va)])
            sig = float(d.std(ddof=1) / math.sqrt(d.size)) if d.size > 1 else None
            return {'D': float(d.mean()), 'sigma_D': sig, 'pairing': 'paired', 'n': int(d.size)}
        sa, sb = a['se'], b['se']
        return {'D': b['mean'] - a['mean'],
                'sigma_D': None if sa is None or sb is None else math.hypot(sa, sb),
                'pairing': 'independent', 'n': [a['n'], b['n']]}
    xa = a['mean'] if 'mean' in a else a['value']
    xb = b['mean'] if 'mean' in b else b['value']
    sa = a['se'] if 'mean' in a else a['sd']
    sb = b['se'] if 'mean' in b else b['sd']
    return {'D': xb - xa, 'sigma_D': None if sa is None or sb is None else math.hypot(sa, sb),
            'pairing': 'independent'}


def salt_trigger(diff: dict, scale: float, limit: float, sigmas: float = SALT_TRIGGER_SIGMAS):
    """'fires' (relative limit exceeded and |D| > sigmas sigma_D), 'unresolved'
    (relative limit exceeded, |D| <= sigmas sigma_D or sigma_D unknown;
    counts as not firing) or 'does not fire'. z = |D|/sigma_D is None when
    sigma_D is 0 or absent; beyond_3_sigma is then decided by D != 0 at
    sigma_D = 0 (|D| > 0) and is false when sigma_D is absent
    (TASK-20261124-03 M9)."""
    rel = abs(diff['D']) / scale
    over = rel > limit
    sig = diff.get('sigma_D')
    beyond = sig is not None and abs(diff['D']) > sigmas * sig
    outcome = ('fires' if over and beyond else 'unresolved' if over else 'does not fire')
    return {'D': diff['D'], 'sigma_D': sig, 'pairing': diff.get('pairing'),
            'relative': rel, 'relative_limit': limit, 'scale': scale,
            'relative_exceeded': bool(over), 'beyond_3_sigma': bool(beyond),
            'z': None if not sig else abs(diff['D']) / sig, 'outcome': outcome,
            'fires': outcome == 'fires'}


# ---- impact: readings

def _salt_gate_seeds(case: dict) -> list:
    """Seeds of the gate record's replicas, in its aggregates' order (checked
    against the per-replica k_combined)."""
    ana = case['analysis']
    reps = ana.get('replicas') or []
    seeds = [r.get('seed') for r in reps]
    kv = ((ana.get('aggregates') or {}).get('k_combined') or {}).get('values')
    _require(kv == [r.get('k_combined') for r in reps] and len(set(seeds)) == len(seeds),
             f'{case["variant"]}: the gate record\'s aggregates do not follow its replicas')
    return seeds


def salt_readings(case: dict) -> dict:
    v = case['variant']
    z, seeds = case['arrays'], case['seeds']
    gs = _salt_gate_seeds(case)
    agg = case['analysis']['aggregates']
    reps = case['analysis']['replicas']
    out = {}
    for key, src in (('k_replica_mean', 'k_combined'), ('k_p', 'k_p_C2'),
                     ('beta_IFP', 'beta_IFP'), ('lambda_IFP_s', 'lambda_IFP_s')):
        out[key] = _salt_rep(agg[src]['values'], gs, f'gate record aggregates.{src}')
    imp = case['gates']['R7_reported']['importance_ratio_delayed_over_prompt']['C2']['values']
    out['importance_ratio'] = _salt_rep(imp, gs, 'gates.json R7 importance_ratio_delayed_over_'
                                        'prompt C2')
    fam = []
    for i in range(len(reps[0]['beta_IFP_by_family'])):
        if all('ifp_family_fractions' in r for r in reps):
            vals, src = [r['ifp_family_fractions'][i] for r in reps], 'ifp_family_fractions'
        else:
            vals = [r['beta_IFP_by_family'][i] / r['beta_IFP'] for r in reps]
            src = 'beta_IFP_by_family / beta_IFP'
        fam.append(_salt_rep(vals, gs, f'gate record replicas {src}, family {i + 1}'))
    out['family_fractions'] = fam
    bf, bs = z['flow_beta_op_flow'], z['flow_beta_op_static']
    out['beta_op_static'] = _salt_rep(bs, seeds, 'npz flow_beta_op_static')
    out['beta_op_flow'] = _salt_rep(bf, seeds, 'npz flow_beta_op_flow')
    out['beta_op_ratio'] = _salt_rep(bf / bs, seeds, 'npz flow_beta_op_flow / flow_beta_op_static')
    out['drho_circ_pcm'] = _salt_rep(z['flow_drho_circ_pcm'], seeds, 'npz flow_drho_circ_pcm')
    out['loop_share'] = _salt_rep(z['flow_out_of_model_share'], seeds,
                                  'npz flow_out_of_model_share')
    b = case['baseline']
    if v == SALT_S0:
        bv = b['I5']['values']
        sd1 = bv.get('ifp_sd_first_order') or {}
        src = 'P1 baseline record I5'
        k, ksd, beta, lam, leak = (bv['k_combined'][0], bv['k_combined'][1], bv['beta_eff'],
                                   bv['lambda_eff_s'], bv['leakage'])
    else:
        sd1 = b.get('ifp_sd_first_order') or {}
        src = 'salt_baseline.json'
        k, ksd, beta, lam, leak = (b['k_combined'][0], b['k_combined'][1], b['beta_eff'],
                                   b['lambda_eff_s'], b['leakage'])
    out['k_baseline'] = _salt_single(k, ksd, f'{src} k_combined')
    out['beta_IFP_baseline'] = _salt_single(beta, sd1.get('beta_eff'),
                                            f'{src} beta_eff (first-order sd)')
    out['lambda_IFP_s_baseline'] = _salt_single(lam, sd1.get('lambda_eff_s'),
                                                f'{src} lambda_eff_s (first-order sd)')
    out['leakage'] = (None if leak is None else _salt_single(leak[0], leak[1],
                                                             f'{src} leakage'))
    return out


def _salt_kernel(case: dict, flowing: bool) -> np.ndarray:
    z = case['arrays']
    dets = [str(x) for x in z['detector_ids']]
    modes = [str(x) for x in z['mode_ids']]
    _require(SALT_KERNEL_DETECTOR in dets and SALT_KERNEL_MODE in modes,
             f'{case["variant"]}: no detector {SALT_KERNEL_DETECTOR!r} or mode {SALT_KERNEL_MODE!r}')
    k = z['K' if flowing else f'K{SALT_LABEL_SUFFIX[SALT_KEPT_VARIANT]}']
    return k[:, :, dets.index(SALT_KERNEL_DETECTOR), modes.index(SALT_KERNEL_MODE)]


def _salt_check_grid(case: dict) -> np.ndarray:
    w = np.asarray(case['arrays']['omega'], dtype=float)
    _require(w.shape == (61,), f'{case["variant"]}: {w.size} frequencies (not 61)')
    for i in SALT_KERNEL_INDICES:
        _require(abs(w[i] / 10.0 ** (i / 10.0 - 2.0) - 1.0) <= 1e-12,
                 f'{case["variant"]}: omega[{i}] = {w[i]} is not 10^({i}/10 - 2)')
    return w


def salt_kernel_ratio(kv: np.ndarray, seeds_v: list, k0: np.ndarray, seeds_0: list,
                      w: np.ndarray) -> list:
    """|K| ratio and phase difference of a variant against S0 at the kernel
    grid points (replica means; v over S0). se paired (same seed set): from
    the per-seed ratios; otherwise first-order from each side's replica
    spread of |K| and of arg(K_r / mean K)."""
    rows = []
    paired = sorted(seeds_v) == sorted(seeds_0) and len(set(seeds_v)) == len(seeds_v)
    for i in SALT_KERNEL_INDICES:
        a, b = kv[:, i], k0[:, i]
        r = a.mean() / b.mean()
        row = {'omega_index': i, 'omega_rad_s': float(w[i]), 'abs_ratio': float(abs(r)),
               'phase_difference_rad': float(np.angle(r)),
               'pairing': 'paired' if paired else 'independent'}
        if paired:
            ia = {s: n for n, s in enumerate(seeds_v)}
            ib = {s: n for n, s in enumerate(seeds_0)}
            q = np.array([a[ia[s]] / b[ib[s]] for s in sorted(ia)])
            n = q.size
            row['abs_ratio_se'] = float(np.abs(q).std(ddof=1) / math.sqrt(n)) if n > 1 else None
            row['phase_difference_se_rad'] = (float(np.angle(q).std(ddof=1) / math.sqrt(n))
                                              if n > 1 else None)
        else:
            def side(x):
                n = x.size
                if n < 2:
                    return None, None
                m = x.mean()
                return (float(np.abs(x).std(ddof=1) / math.sqrt(n) / abs(m)),
                        float(np.angle(x / m).std(ddof=1) / math.sqrt(n)))
            (ga, pa), (gb, pb) = side(a), side(b)
            ok = None not in (ga, gb)
            row['abs_ratio_se'] = float(abs(r) * math.hypot(ga, gb)) if ok else None
            row['phase_difference_se_rad'] = float(math.hypot(pa, pb)) if ok else None
        rows.append(row)
    return rows


# ---- impact: controls

def _salt_ulp_order(x: np.ndarray) -> np.ndarray:
    """Sign-ordered integer view of doubles: consecutive doubles differ by 1
    (+0 and -0 both map to 0)."""
    i = np.ascontiguousarray(x, dtype=np.float64).view(np.int64)
    return np.where(i < 0, -(i & np.int64(0x7FFFFFFFFFFFFFFF)), i)


def salt_grid_match(a, ref, what: str) -> dict:
    """Two frequency grids of the same length agreeing within SALT_GRID_ULP
    ulp at every point (exit 2 otherwise); kernels are then compared by grid
    index. Returns the largest difference (ulp, absolute, and over
    max|ref|)."""
    a = np.asarray(a, dtype=float)
    r = np.asarray(ref, dtype=float)
    _require(a.ndim == 1 and r.ndim == 1 and a.shape == r.shape,
             f'{what}: the frequency grids differ in length ({a.size} and {r.size})')
    _require(bool(np.all(np.isfinite(a)) and np.all(np.isfinite(r))),
             f'{what}: a frequency grid is not finite')
    ulp = [abs(int(x) - int(y)) for x, y in zip(_salt_ulp_order(a), _salt_ulp_order(r))]
    mx = max(ulp) if ulp else 0
    _require(mx <= SALT_GRID_ULP, f'{what}: the frequency grids differ by {mx} ulp at index '
             f'{ulp.index(mx) if ulp else None} (limit {SALT_GRID_ULP} ulp per point)')
    d = np.abs(a - r)
    den = float(np.abs(r).max()) if r.size else 0.0
    dmax = float(d.max()) if d.size else 0.0
    return {'points': int(a.size), 'limit_ulp': SALT_GRID_ULP, 'max_ulp': int(mx),
            'max_abs_difference_rad_s': dmax,
            'max_abs_difference_over_max_abs_ref': dmax / den if den > 0 else 0.0,
            'indices_differing': [n for n, u in enumerate(ulp) if u]}


def _salt_align(case: dict, ref: dict, what: str) -> list:
    """Indices into ref's replicas for each of case's (matched by npz sha256)."""
    idx = {s: n for n, s in enumerate(ref['npz_sha256'])}
    _require(sorted(case['npz_sha256']) == sorted(idx), f'{what}: the replicas are not the same '
             'exports (npz sha256)')
    return [idx[s] for s in case['npz_sha256']]


def salt_compare_runs(case: dict, ref: dict, tol: dict, what: str) -> dict:
    """K (primary and flow_off: max over replica, detector, mode of
    max_omega |K - Kref| / max_omega |Kref|), drho_circ (pcm, absolute) and
    k_flow, k_static (relative) of two run_tfm outputs of the same replicas."""
    order = _salt_align(case, ref, what)
    za, zr = case['arrays'], ref['arrays']
    grid = salt_grid_match(za['omega'], zr['omega'], what)
    out, ok = {}, True
    for label, suf in SALT_LABEL_SUFFIX.items():
        ka, kr = za['K' + suf], zr['K' + suf][order]
        _require(ka.shape == kr.shape, f'{what}: K{suf} shapes {ka.shape} and {kr.shape}')
        num = np.abs(ka - kr).max(axis=1)
        den = np.abs(kr).max(axis=1)
        rel = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.where(num > 0, np.inf, 0.0))
        dr = np.abs(za['flow_drho_circ_pcm' + suf] - zr['flow_drho_circ_pcm' + suf][order])
        kk = {}
        for key in ('flow_k_flow', 'flow_k_static'):
            a, b = za[key + suf], zr[key + suf][order]
            kk[key] = float(np.max(np.abs(a / b - 1.0)))
        row = {'K_rel_max': float(rel.max()), 'K_rel_per_replica': rel.max(axis=(1, 2)).tolist(),
               'drho_abs_max_pcm': float(dr.max()), 'drho_abs_per_replica_pcm': dr.tolist(),
               'k_rel_max': kk}
        row['pass'] = bool(row['K_rel_max'] <= tol['K_rel'] and row['drho_abs_max_pcm']
                           <= tol['drho_pcm'] and max(kk.values()) <= tol['k_rel'])
        ok &= row['pass']
        out[label] = row
    out['limits'] = {'K_rel': tol['K_rel'], 'drho_pcm': tol['drho_pcm'], 'k_rel': tol['k_rel']}
    out['frequency_grid'] = grid
    out['pass'] = bool(ok)
    return out


def salt_c3(case: dict) -> dict:
    """C3 of card B5 in one case: F0 (flow_off: k_flow against the static
    Perron root of the same columns, relative; the case has no static run
    with those columns, its static twin carries eigen columns), F1 (the flow
    conservation defect over every label and replica) and the backward error
    over every solve (every backward_error* and static_fuel_backward_error*
    array)."""
    z = case['arrays']
    suf = SALT_LABEL_SUFFIX[SALT_KEPT_VARIANT]
    f0 = np.abs(z['flow_k_flow' + suf] / z['flow_k_static' + suf] - 1.0)
    cons = {k: float(np.max(z[k])) for k in z if k.startswith('flow_conservation_max_abs_defect')}
    be = {k: float(np.max(z[k])) for k in z if k.startswith('backward_error')
          or k.startswith('static_fuel_backward_error')}
    _require(cons and be, f'{case.get("variant", "run")}: no conservation or backward-error arrays')
    rep = {k: float(np.min(z[k])) if 'min_E0' in k else float(np.max(z[k])) for k in z
           if k.startswith('flow_min_E0') or k.startswith('flow_no_column_share')}
    t = SALT_C3
    f0v, f1v, bev = float(f0.max()), max(cons.values()), max(be.values())
    gate = ((case['manifest'].get('verification') or {}).get('gates') or {}).get('backward_error')
    return {'F0': {'value': f0v, 'per_replica': f0.tolist(), 'limit': t['F0_k_rel'],
                   'pass': bool(f0v <= t['F0_k_rel']),
                   'definition': 'max_r |k_flow/k_static - 1| of flow_off (npz flow_k_flow, '
                                 'flow_k_static _variant_flow_off): the stagnant network against '
                                 'the static operator of the same columns'},
            'F1': {'value': f1v, 'per_label': cons, 'limit': t['F1_conservation'],
                   'pass': bool(f1v <= t['F1_conservation']), 'reported': rep},
            'backward_error': {'value': bev, 'per_array': be, 'limit': t['backward_error'],
                               'pass': bool(bev <= t['backward_error']),
                               'manifest_gate': None if gate is None else
                               {k: gate.get(k) for k in ('max', 'limit', 'pass')}},
            'verification_passed_reported': case['manifest'].get('verification_passed'),
            'pass': bool(f0v <= t['F0_k_rel'] and f1v <= t['F1_conservation']
                         and bev <= t['backward_error'])}


def salt_impact(cases: dict, reference: dict, overlap, target: str) -> dict:
    """The salt_impact.json body (no tool or time fields)."""
    _require(SALT_S0 in cases, 'no S0 case (the control and the triggers\' reference)')
    _require(target in cases and target != SALT_S0, f'no case of the target {target}')
    w = _salt_check_grid(cases[SALT_S0])
    grids = {}
    for v, c in cases.items():
        if v != SALT_S0:
            grids[f'{v} against S0'] = salt_grid_match(
                _salt_check_grid(c), w, f'{v}: another frequency grid')
    c3 = {v: salt_c3(c) for v, c in cases.items()}
    base_case = ((cases[SALT_S0].get('record') or {}).get('base_config') or {}).get('case_sha256')
    _require(base_case is not None and reference['inputs'].get('case_sha256') == base_case,
             f'--reference-c2: case_sha256 {reference["inputs"].get("case_sha256")} is not the S0 '
             f'derive record\'s base case {base_case} (C1 compares S0 with a run of its base case; '
             'TASK-20261124-03 M8)')
    c1 = salt_compare_runs(cases[SALT_S0], reference, SALT_C1, 'C1 (S0 against the P8 record)')
    s0be = c3[SALT_S0]['backward_error']['value']
    c1['backward_error_S0'] = {'value': s0be, 'limit': SALT_C1['backward_error'],
                               'pass': bool(s0be <= SALT_C1['backward_error'])}
    c1['pass'] = bool(c1['pass'] and c1['backward_error_S0']['pass'])
    c1['reference'] = reference['inputs']
    if overlap is None:
        c2 = {'evaluated': False, 'pass': None, 'reading': 'not evaluated (no --overlap)'}
    else:
        _require(overlap['variant'] == SALT_S0, f'--overlap is a case of {overlap["variant"]}, '
                 'not S0')
        _require(overlap['inputs']['physics_sha256'] == cases[SALT_S0]['inputs']['physics_sha256'],
                 '--overlap: physics_sha256 differs from the S0 case\'s')
        _require(overlap['inputs']['run_manifest_sha256']
                 != cases[SALT_S0]['inputs']['run_manifest_sha256'],
                 '--overlap is the S0 run itself (same run manifest sha256 '
                 f'{overlap["inputs"]["run_manifest_sha256"]}): C2 needs a repeat of S0 '
                 '(TASK-20261124-03 M8)')
        c2 = salt_compare_runs(overlap, cases[SALT_S0], SALT_C2, 'C2 (overlap against S0)')
        c2.update(evaluated=True, overlap=overlap['inputs'],
                  threads=overlap['manifest'].get('threads'),
                  platform=overlap['manifest'].get('platform'))
    grids['C1'] = c1['frequency_grid']
    if c2.get('evaluated'):
        grids['C2'] = c2['frequency_grid']
    frequency_grids = {
        'limit_ulp': SALT_GRID_ULP, 'comparisons': grids,
        'max_ulp': max((g['max_ulp'] for g in grids.values()), default=0),
        'max_abs_difference_rad_s': max((g['max_abs_difference_rad_s'] for g in grids.values()),
                                        default=0.0),
        'rule': f'same length, within {SALT_GRID_ULP} ulp per point, kernels compared by grid '
                'index (owner 2026-11-22; originally bitwise grids)'}
    controls = {'C1': c1, 'C2': c2, 'C3': c3}
    controls_pass = bool(c1['pass'] and c2.get('pass') is True
                         and all(x['pass'] for x in c3.values()))
    readings = {v: salt_readings(c) for v, c in cases.items()}
    for v, c in cases.items():
        if c.get('caveat') is not None:
            readings[v]['caveat'] = c['caveat']
    k0f, k0s = _salt_kernel(cases[SALT_S0], True), _salt_kernel(cases[SALT_S0], False)
    for v, c in cases.items():
        if v == SALT_S0:
            continue
        readings[v]['kernel_vs_S0'] = {
            'detector': SALT_KERNEL_DETECTOR, 'mode': SALT_KERNEL_MODE,
            'flowing': salt_kernel_ratio(_salt_kernel(c, True), c['seeds'], k0f,
                                         cases[SALT_S0]['seeds'], w),
            'static': salt_kernel_ratio(_salt_kernel(c, False), c['seeds'], k0s,
                                        cases[SALT_S0]['seeds'], w)}
    steps = [(a, b) for a, b in SALT_PATH_STEPS if a in cases and b in cases]
    steps.append((SALT_S0, target))
    diffs = {}
    for a, b in steps:
        key = f'{cases[a]["card_id"]}->{cases[b]["card_id"]}'
        ra, rb = readings[a], readings[b]
        row = {}
        for name in ra:
            if name in ('kernel_vs_S0', 'caveat') or name not in rb:
                continue
            if name == 'family_fractions':
                row[name] = [salt_difference(x, y) for x, y in zip(ra[name], rb[name])]
            elif ra[name] is not None and rb[name] is not None:
                row[name] = salt_difference(ra[name], rb[name])
        diffs[key] = {'from': a, 'to': b, 'differences': row,
                      'total': (a, b) == (SALT_S0, target)}
        cav = [x for x in (a, b) if cases[x].get('caveat') is not None]
        if cav:
            diffs[key]['caveated'] = cav
    trig = {}
    for tid, t in SALT_TRIGGERS.items():
        d = salt_difference(readings[SALT_S0][t['reading']], readings[target][t['reading']])
        trig[tid] = dict(salt_trigger(d, t['scale'], t['limit']), reading=t['reading'],
                         rule=t['rule'])
    unresolved = [k for k, x in trig.items() if x['outcome'] == 'unresolved']
    caveats = {v: c['caveat'] for v, c in cases.items() if c.get('caveat') is not None}
    return {**({'caveats': caveats} if caveats else {}),
            'cases': {v: dict(c['inputs'], card_id=c['card_id'], seeds=c['seeds'],
                              threads=c['manifest'].get('threads'),
                              wall_time_s=c['manifest'].get('wall_time_s'),
                              verification_passed=c['manifest'].get('verification_passed'))
                      for v, c in cases.items()},
            'frequency_grids': frequency_grids,
            'controls': controls, 'controls_pass': controls_pass,
            'readings': readings, 'differences': diffs,
            'triggers': {'target': target, 'reference': SALT_S0, 'items': trig,
                         'fires': [k for k, x in trig.items() if x['fires']],
                         **({'target_caveated': cases[target]['caveat']}
                            if cases[target].get('caveat') is not None else {}),
                         'unresolved': unresolved, 'any_fires': any(x['fires']
                                                                    for x in trig.values()),
                         'rule': 'card B5: fires when the relative limit is exceeded and |D| > '
                                 '3 sigma_D; unresolved (relative limit exceeded, |D| <= 3 '
                                 'sigma_D) counts as not firing and is listed for the owner; '
                                 'whether a fired trigger leads to regeneration is the owner\'s '
                                 '(Q58)',
                         'reported_only': 'k, k_p, leakage, the importance ratio, family '
                                          'fractions, loop share, the kernel ratios'},
            'definitions': {
                'statistics': 'replica mean; sd ddof 1; se = sd/sqrt(n); D = to - from; paired '
                              'when both sides carry the same seed set (aligned by seed), else '
                              'independent with sigma_D = sqrt(se_1^2 + se_2^2); baseline values '
                              'with their single-run sd',
                'kernels': f'detector {SALT_KERNEL_DETECTOR}, mode {SALT_KERNEL_MODE}; flowing '
                           'npz K, static K_variant_flow_off; ratio of replica means, variant '
                           f'over S0, at omega indices {list(SALT_KERNEL_INDICES)}',
                'controls': {'C1': SALT_C1, 'C2': SALT_C2, 'C3': SALT_C3}}}


def cmd_salt_evaluate_impact(args) -> int:
    """P11c (card B5): controls C1-C3, readings, path steps, T1-T4 ->
    salt_impact.json, manifest.json last."""
    out = Path(args.out_dir)
    _require(not out.exists() or (out.is_dir() and not any(out.iterdir())),
             f'{out} exists and is not empty; outputs are append-only, choose a fresh directory')
    cases = {}
    for dd, rd in args.case:
        c = _salt_load_case(dd, rd)
        _require(c['variant'] not in cases, f'two cases of {c["variant"]}')
        cases[c['variant']] = c
    reference = _salt_run_arrays(args.reference_c2)
    overlap = _salt_load_case(*args.overlap) if args.overlap else None
    body = salt_impact(cases, reference, overlap, args.target)
    out = _fresh_dir(out)
    rec = {'kind': KIND_SALT_IMPACT, 'task': TASK, 'phase': PHASE_P11C,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'generated': P.now(),
           'site': args.site, 'tool': {k: _tool_record_p2()[k] for k in ('sha256_at_import',
                                                                          'tools_sha256')},
           **body}
    P.write_atomic(out / SALT_IMPACT_JSON, _salt_scrub(_dumps(rec), args.site))
    _manifest(out, KIND_SALT_IMPACT, [SALT_IMPACT_JSON],
              {'phase': PHASE_P11C, 'controls_pass': body['controls_pass'],
               'triggers_fire': body['triggers']['fires'],
               'triggers_unresolved': body['triggers']['unresolved']})
    print(json.dumps({'controls_pass': body['controls_pass'],
                      'C1': body['controls']['C1']['pass'], 'C2': body['controls']['C2']['pass'],
                      'C3': {v: x['pass'] for v, x in body['controls']['C3'].items()},
                      'triggers': {k: x['outcome'] for k, x in body['triggers']['items'].items()},
                      'record': str(out / SALT_IMPACT_JSON)}, indent=1))
    return 0 if body['controls_pass'] else 1


def cmd_salt_evaluate(args) -> int:
    """salt evaluate derive | impact; on --site necluster the error line is
    scrubbed of the account home and name."""
    fn = {'derive': cmd_salt_evaluate_derive, 'impact': cmd_salt_evaluate_impact}[args.evcmd]
    try:
        return fn(args)
    except Exception as exc:      # noqa: BLE001  (re-raised; main exits 2)
        if args.site == 'necluster':
            raise ValueError(_salt_scrub(str(exc), 'necluster')) from None
        raise


# ================================================================ P12a: deck c3
#
# Card TASK-20261012-04, addendum 2026-11-22 (P12, C2-C3; owner 2026-11-23: Q65-Q74 defaults,
# Q68 no TACC). Deck c3 = reactors/MSRE-OpenMC_c3, the P11a c2-sa deck byte for byte, is the deck
# of record from P12; c2 stays the default (Q74). --deck reactors/MSRE-OpenMC_c3 selects it in
# intake, baseline generate|run|record (I6 only), eigen generate (production, neutrality,
# production-h), delayed-columns and time-kernels; the deck is identified by its sha256 against
# DECK_PINS['c3'] in that directory (deck_of_record), and every c3 artifact carries deck_label
# 'c3' (c2 artifacts no new key). c3's I5 is Sa's salt-baseline (Q66): its readings record (the
# P11b `salt baseline` output, pinned below) gives the inactive batches, the I6 gate's I5 stops
# and the baseline record's I5; eigen analyze takes its run directory as --xb1-baseline (deck
# sha256 = DECK_PINS['c3']) and a c3 baseline record (I6, naming that run by sha256) as
# --baseline-record. Transport of c3 runs on necluster only; its I6 runs on tnas (baseline run).
# eigen generate takes production-h-60 on c3 only (TASK-20261127-01 P4).

C3_EIGEN_BUDGETS = ('production', 'neutrality', H_BUDGET, H60_BUDGET)
C3_I5_DIR = ROOT / '00runs' / 'msre-p11b-r1-c2-sa-checks' / 'salt_baseline'
C3_I5_PINS = {    # Sa's salt-baseline (card G2): readings record and the run it names
    'readings_sha256': '038161902aa90e1cb978ea1f1a7812cef3b7f35ed4b996d536e6623b28a3f488',
    'run_record_sha256': '19421da80472460abcc29ff69162fb69ea5d5f0b18b9a4dca1b468bfe12a1a11',
    'spec_sha256': '9bf488b3a687418c758527c6a7ef7b9d8e4c450fd072e05d4820d71df1814ce4',
    'statepoint_sha256': '842decefe986194cd58dccb4a36d2a5a01718f41d2306ce7dc8b3f1735811f38'}
C3_I6_RATES_DIR = ROOT / '00runs' / 'tfm_msre' / '2026-10-14' / 'p1-r1' / 'i6'
C3_TNAS_CAP_S = 2 * 3600.0       # Q67: tnas 2 h for P12 (the c3 I6)
C3_VARIANT_RECORD = (ROOT / '00runs' / 'tfm_msre' / '2026-11-20' / 'p11a-r1-variants' / 'records'
                     / 'c2-sa' / VARIANT_RECORD_JSON)
C3_RECIPE = 'c2-sa'
C3_OF_RECORD_RULE = ("deck c3 (card addendum 2026-11-22, C3): c2's rule per budget (production "
                     'seeds 1-5 or production-h seeds 1-20 with full-bt, or production-h seeds '
                     '1-20 plus production-h-60 seeds 21-60 with full-bt (TASK-20261127-01 P4), '
                     'each of record, the '
                     'neutrality pair of record) and every R1-R8 condition: R2, R3, R4 (z and '
                     'refinement) pass, XB1 evaluated and z <= 3, R6 evaluated (the c3 I6)')


def c3_spec_entry() -> dict:
    """The keys every c3 spec, run record, export and record carries."""
    return {DECK_LABEL: 'c3',
            'deck_of_record': {'deck': 'c3', 'path': C3_REL, 'role': DECK_ROLES['c3'],
                               'sha256': dict(DECK_PINS['c3']), 'commit': DECK_COMMITS['c3'],
                               'card': f'{TASK} addendum 2026-11-22 (P12a)'}}


def c3_site_check(label: str, site: dict, what: str) -> None:
    """D5: the transport of deck c3 runs on necluster (card C2, Q68); its I6 is baseline run."""
    _require(label != 'c3' or site['site'] == 'necluster',
             f'{what}: deck c3 runs at --site necluster only, not {site["site"]!r} (card '
             'addendum 2026-11-22, Q68; the c3 I6 is `baseline run` on tnas)')


def c3_i5_readings(path=None) -> dict:
    """c3's I5 (Q66): the readings of Sa's salt-baseline (`salt baseline` of P11b; directory or
    salt_baseline.json), refused unless its sha256 is the pin, it is the conforming
    salt-baseline of the c2-sa record whose deck sha256 are c3's, and it names the pinned run,
    spec and statepoint."""
    p = Path(path) if path is not None else C3_I5_DIR
    p = p / SALT_BASELINE_JSON if p.is_dir() else p
    _require(p.is_file(), f'{p}: the I5 readings of deck c3 not found')
    sha = P.sha256(p)
    _require(sha == C3_I5_PINS['readings_sha256'], f'{p} (sha256 {sha}) is not the I5 of deck '
             f'c3 (Sa\'s salt-baseline readings {C3_I5_PINS["readings_sha256"]})')
    r = json.loads(p.read_text())
    dv = r.get('deck_variant') or {}
    _require(r.get('kind') == KIND_SALT_BASELINE and r.get('variant') == C3_RECIPE
             and (dv.get('record') or {}).get('sha256') == VARIANT_RECORD_PINS[C3_RECIPE]
             and dv.get('deck_sha256') == DECK_PINS['c3'] and dv.get('budget_conforms') is True,
             f'{p}: not the conforming salt-baseline of {C3_RECIPE} on the bytes of deck c3')
    names = {'run_record_sha256': r.get('run_record_sha256'), 'spec_sha256': r.get('spec_sha256'),
             'statepoint_sha256': (r.get('statepoint') or {}).get('sha256')}
    _require(all(names[k] == C3_I5_PINS[k] for k in names), f'{p}: names {names}, not the pins')
    return {'path': _rel(p), 'sha256': sha, **names, 'k_combined': list(r['k_combined']),
            'beta_eff': r['beta_eff'], 'lambda_eff_s': r['lambda_eff_s'],
            'ifp_sd_first_order': r['ifp_sd_first_order'], 'leakage': r.get('leakage'),
            'entropy': r['entropy'], 'lost_particles': r['lost_particles'],
            'checks': r['checks'], 'pass': r['pass'], 'build': r['build'],
            'site_label': r.get('site_label'), 'budget': r['budget'],
            'reference': f"Sa's salt-baseline (card addendum 2026-11-22, Q66; {C3_RECIPE})"}


def c3_i5_inactive(args) -> dict:
    """eigen generate (production, production-h) of c3: I5 (iii)'s inactive batches from c3's
    I5 readings (c2's P1 baseline record is c2's)."""
    _require(Path(args.baseline_record) == Path(str(BASELINE_RECORD)),
             "--baseline-record is c2's P1 record; deck c3's I5 is --i5-readings (Q66)")
    r = c3_i5_readings(getattr(args, 'i5_readings', None))
    got = (r['entropy'] or {}).get('p3_inactive_batches')
    _require(got == P3_INACTIVE, f'c3 I5 (iii) gives {got} inactive batches, the tool {P3_INACTIVE}')
    return {'path': r['path'], 'sha256': r['sha256'], 'I5_iii_P3_inactive': got,
            'deck': 'c3', 'reference': r['reference']}


def analyze_deck(dss, args) -> str:
    """eigen analyze: the one deck of every replica ('c2', 'c3' or a variant's id, refused when
    they differ); --deck, when given, must be that deck (c2 or c3 by deck_of_record)."""
    decks = {manifest_deck(d.manifest) for d in dss}
    _require(len(decks) == 1, f'the replicas are of more than one deck: {sorted(decks)}')
    label = next(iter(decks))
    given = getattr(args, 'deck', None)
    if given is not None:
        lab, _ = deck_of_record(given)
        _require(lab == label, f'--deck is the deck {lab}, the replicas are of the deck {label}')
    return label


def _c3_xb1_run(run_dir, readings=None) -> dict:
    """--xb1-baseline of c3 (REV-129c9fb-03): Sa's salt-baseline run directory, whose spec's deck
    sha256 are c3's and whose spec and run record (both on owl) are the ones c3's pinned I5
    readings name (C3_I5_PINS); the values (k, sd, IFP beta and Lambda with their first-order
    sd) are the readings', so no statepoint is read and the gate stays evaluable after Q69
    releases the P11b statepoints. A statepoint present beside the spec must be the named one."""
    rd = Path(run_dir).resolve()
    spec = _load_eigen_spec(rd)
    files = _files_sha((spec.get('deck') or {}).get('files'))
    _require(files == DECK_PINS['c3'], f'--xb1-baseline {run_dir}: a salt-baseline of another '
             "deck (its spec's deck sha256 are not DECK_PINS['c3'])")
    r = c3_i5_readings(readings)
    got = {'spec_sha256': P.sha256(rd / EIGEN_SPEC_JSON),
           'run_record_sha256': (P.sha256(rd / EIGEN_RUN_JSON)
                                 if (rd / EIGEN_RUN_JSON).is_file() else None)}
    _require(all(got[k] == r[k] for k in got), f'--xb1-baseline {run_dir}: spec and run record '
             f'{got} are not the salt-baseline that c3\'s I5 readings name')
    sps = sorted(rd.glob('statepoint.*.h5'))
    sp_check = None
    if sps:
        _require(len(sps) == 1 and P.sha256(sps[0]) == r['statepoint_sha256'],
                 f'--xb1-baseline {run_dir}: its statepoint is not the one the readings name')
        sp_check = {'name': sps[0].name, 'sha256_equal_readings': True}
    return {'run_dir': _rel(rd), 'variant': C3_RECIPE, 'checks': r['checks'], 'pass': r['pass'],
            'run_record_sha256': r['run_record_sha256'], 'spec_sha256': r['spec_sha256'],
            'statepoint': {'sha256': r['statepoint_sha256'], 'present_and_checked': sp_check},
            'k_combined': r['k_combined'], 'beta_eff': r['beta_eff'],
            'lambda_eff_s': r['lambda_eff_s'], 'ifp_sd_first_order': r['ifp_sd_first_order'],
            'build': r['build'], 'site_label': r['site_label'],
            'values_from': {'readings': r['path'], 'sha256': r['sha256']}}


def load_c3_baseline_record(path) -> dict:
    """A c3 baseline record (`baseline record` of the c3 I6): kind, phase, deck c3, pass."""
    p = Path(path)
    p = p / BASELINE_JSON if p.is_dir() else p
    _require(p.is_file(), f'--baseline-record {p} not found')
    rec = json.loads(p.read_text())
    _require(rec.get('kind') == KIND_BASELINE and rec.get('phase') == PHASE_P12
             and artifact_deck(rec) == 'c3', f'{p}: not a baseline record of deck c3')
    _require(rec.get('pass') is True and (rec.get('I6') or {}).get('pass') is True,
             f'{p}: the c3 baseline record does not pass')
    return {'path': _rel(p), 'sha256': P.sha256(p), 'record': rec}


def c3_analyze_inputs(args) -> dict:
    """eigen analyze of c3 replicas, before any work: --xb1-baseline (Sa's salt-baseline run,
    its spec's deck sha256 c3's) and --baseline-record (a c3 baseline record that names that
    run by sha256; it needs --xb1-baseline)."""
    _require(getattr(args, 'deck_record', None) is None, '--deck-record is for salt variants')
    xb = getattr(args, 'xb1_baseline', None)
    brec, bv = None, None
    if args.baseline_record:
        _require(xb is not None, '--baseline-record of deck c3 needs --xb1-baseline (the run '
                 'the record names)')
        brec = load_c3_baseline_record(args.baseline_record)
    if xb is not None:
        bv = _c3_xb1_run(xb, getattr(args, 'i5_readings', None))
        named = {'run_record_sha256': bv['run_record_sha256'], 'spec_sha256': bv['spec_sha256'],
                 'statepoint_sha256': bv['statepoint']['sha256']}
        if brec is not None:
            ref = (brec['record'].get('I5') or {}).get('reference') or {}
            _require(all(ref.get(k) == v for k, v in named.items()),
                     f'--xb1-baseline {xb} is not the salt-baseline the c3 baseline record names')
        bv = dict(bv, named=named)
    return {'xb1_baseline': bv, 'baseline_record': brec}


def c3_baseline_gates(c3_in: dict, agg: dict, n_rep: int, tfm_side: dict, build_name: str):
    """(inputs, R6, XB1, XB2) of c3 replicas (c3_analyze_inputs): XB1/XB2 against Sa's
    salt-baseline run (z <= 2 consistent, 2-3 recorded, > 3 false) and R6 against the c3 I6 of
    the baseline record, which names that run by sha256."""
    bv, brec = c3_in['xb1_baseline'], c3_in['baseline_record']
    r6 = {'evaluated': False, 'pass': None, 'sides': {'TFM': tfm_side},
          'reading': 'not evaluated (no c3 --baseline-record)'}
    xb1 = {'evaluated': False, 'pass': None, 'summary': None,
           'reading': 'not evaluated (no --xb1-baseline)'}
    xb2 = {'evaluated': False, 'pass': None, 'reported': True}
    base = {'xb1_baseline': None, 'baseline_record': None}
    if bv is not None:
        named = bv['named']
        k5, sd5 = bv['k_combined']
        se_k = agg['k_combined'].get('se')
        t = _xb_z(agg['k_combined'].get('mean'), se_k, k5, sd5)
        xb1 = dict(t, k_P3_mean=agg['k_combined'].get('mean'), se_P3=se_k, n_replicas=n_rep,
                   k_I5=k5, sd_I5=sd5, limit=XB1_Z_STOP, consistent_at=XB1_Z_CONSISTENT,
                   reference=("Sa's salt-baseline, deck c3's I5 (card addendum 2026-11-22, Q66): "
                              'k_I5, sd_I5 are its k_combined and sd'),
                   equals_pinned_i5=all(named[k] == C3_I5_PINS[k] for k in named),
                   criterion='z = |kbar_P3 - k_base| / sqrt(se_P3^2 + sd_base^2); z <= 2 '
                             'consistent, 2 < z <= 3 recorded with a cause hypothesis, z > 3 '
                             'false (a stop for the owner)',
                   sides={'P3': tfm_side,
                          'salt_baseline': {'build': bv['build'], 'sites': [bv['site_label']]}})
        z = t['z']
        if z is None:
            xb1.update(evaluated=False, reading='not evaluated (fewer than two replicas or no '
                       'spread)')
            xb1['pass'] = None
        else:
            xb1['evaluated'] = True
            xb1['pass'] = bool(z <= XB1_Z_STOP)
            xb1['reading'] = ('consistent' if z <= XB1_Z_CONSISTENT else
                              'recorded (2 < z <= 3)' if z <= XB1_Z_STOP else
                              'not consistent (z > 3): false, a stop for the owner')
        xb1['summary'] = f'z = {z}'
        sdf = bv['ifp_sd_first_order']
        xb2 = {'reported': True, 'pass': None, 'definitions': 'the same z as XB1; values only',
               'beta_IFP_vs_baseline': dict(_xb_z(agg['beta_IFP'].get('mean'),
                                                  agg['beta_IFP'].get('se'), bv['beta_eff'],
                                                  sdf['beta_eff']),
                                            ref=bv['beta_eff'], sd_ref=sdf['beta_eff']),
               'lambda_IFP_vs_baseline': dict(_xb_z(agg['lambda_IFP_s'].get('mean'),
                                                    agg['lambda_IFP_s'].get('se'),
                                                    bv['lambda_eff_s'], sdf['lambda_eff_s']),
                                              ref=bv['lambda_eff_s'], sd_ref=sdf['lambda_eff_s']),
               'k_vs_X6': None, 'k_vs_P2_pilot': None,
               'note': "X6 and the P2 pilot are deck c2's: not compared for deck c3"}
        base['xb1_baseline'] = dict({k: bv[k] for k in ('run_dir', 'variant', 'checks', 'pass')},
                                    **named)
    if brec is not None:
        b6 = brec['record']['I6']
        kp_i6, sd_i6 = b6['k_p']
        kp = agg['k_p_C2']
        se = kp['se'] if kp.get('se') is not None else 0.0
        sd_comb = math.hypot(se, sd_i6)
        diff = kp['mean'] - kp_i6
        bound = max(R6_SD_FACTOR * sd_comb, R6_FLOOR)
        i6_build = ((b6.get('values') or {}).get('pins') or {}).get('build', {}).get('got')
        r6 = {'evaluated': True, 'k_p_TFM_C2_mean': kp['mean'], 'k_p_TFM_C2_se': se,
              'k_p_I6': kp_i6, 'k_p_I6_sd': sd_i6, 'difference': diff, 'sd_comb': sd_comb,
              'bound': bound, 'summary': diff,
              'reading': 'consistent' if abs(diff) <= bound else
              'not consistent (a register entry in P12c: prompt-k)',
              'criterion': '|k_p,TFM - k_p,I6| <= max(3 sd_comb, 3e-4), sd_comb = sqrt(se_TFM^2 '
                           '+ sd_I6^2) (reported)',
              'sides': {'TFM': tfm_side, 'I6': {'build': dict(i6_build or {}, name=DEFAULT_BUILD),
                                               'sites': ['tnas']}},
              'cross_build': build_name != DEFAULT_BUILD, 'pass': None}
        base['baseline_record'] = {'path': brec['path'], 'sha256': brec['sha256']}
    return base, r6, xb1, xb2


def c3_of_record(of_record: bool, gates: dict) -> bool:
    """C3_OF_RECORD_RULE on the gates of c3 replicas."""
    return bool(of_record
                and gates['R2_neutrality'].get('pass') is True
                and gates['R3_beta'].get('pass') is True
                and gates['R4_lambda'].get('pass') is True
                and gates['R4_refinement'].get('pass') is True
                and gates['XB1_k_vs_I5'].get('evaluated') is True
                and gates['XB1_k_vs_I5'].get('pass') is True
                and gates['R6_prompt_k'].get('evaluated') is True)


def bank_deck(statepoint) -> str:
    """The deck of a final bank's run (its eigen spec beside it; none: c2, the P3 copies)."""
    rd = Path(statepoint).resolve().parent
    if not (rd / EIGEN_SPEC_JSON).exists():
        return 'c2'
    return spec_deck(_load_eigen_spec(rd))


def c3_bank_run(statepoint, seed: int, pin: str) -> dict:
    """delayed-columns banks of c3: the statepoint is the final bank of a c3 production run of
    its seed, read in place, and the pin is the sha256 that run's record names."""
    sp = Path(statepoint)
    rd = sp.resolve().parent
    spec = _load_eigen_spec(rd)
    _require(spec_deck(spec) == 'c3', f'{statepoint}: its run is not of deck c3')
    _require(spec.get('budget_name') == 'production' and spec['settings']['seed'] == int(seed),
             f'{statepoint}: budget {spec.get("budget_name")!r}, seed {spec["settings"]["seed"]} '
             f'(the bank seed is {seed}; c3 banks are the production runs\' final banks)')
    info = json.loads((rd / B.RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{rd / B.RUN_INFO}: not a successful run record')
    _require((info.get('statepoints_sha256') or {}).get(sp.name) == pin,
             f'{statepoint}: the pin {pin} is not the sha256 its run record names')
    run = _json_object(rd / EIGEN_RUN_JSON) or {}
    ok = bool(run.get('kind') == KIND_EIGEN_RUN and run.get('error') is None
              and (run.get('prerun_check') or {}).get('pass') is True
              and run.get('site') == 'necluster')
    return {'run_dir': str(rd), 'spec_sha256': P.sha256(rd / EIGEN_SPEC_JSON),
            'run_info_sha256': P.sha256(rd / B.RUN_INFO), 'statepoint': sp.name,
            'statepoint_sha256': pin, 'spec_of_record': bool(spec.get('of_record')),
            'run_record_pass_necluster': ok, 'of_record': bool(spec.get('of_record') and ok)}


def _c3_dc_bank_record(path, sha256: str) -> dict:
    """time-kernels banks of c3: RB2's reference, the c3 delayed-born bank record (deck c3,
    of record, seeds 1-5), its per-seed arrays and counts."""
    bk = load_bank_record(path, sha256)
    _require(bk['deck'] == 'c3', f'--dc-banks {path}: a bank record of the deck {bk["deck"]} '
             '(deck c3 checks RB2 against its own bank record, not P7a\'s c2 pins)')
    rec = json.loads((Path(path) / BANK_JSON).read_text())
    per = {int(p['seed']): p for p in rec['per_seed']}
    _require(sorted(per) == list(P3_SEEDS), f'--dc-banks {path}: seeds {sorted(per)}')
    arrays = {}
    with np.load(Path(path) / BANK_NPZ) as z:
        for s in P3_SEEDS:
            arrays[s] = {k: np.asarray(z[f'{k}_seed{s}']) for k in ('E', 'wgt', 'delayed_group')}
    return {'path': bk['path'], 'sha256': sha256, 'npz_sha256': bk['npz_sha256'],
            'of_record': bk['of_record'], 'arrays': arrays,
            'counts': {s: int(per[s]['delayed_born_sites']) for s in P3_SEEDS},
            'statepoints_sha256': {int(k): v for k, v in bk['statepoints_sha256'].items()}}


def c3_rb1_record(seed: int, run_dir: Path, bank_sp: str) -> dict:
    """RB1 of c3 (in place): the run is the c3 production run of record of the seed, a
    successful run on the necluster build at 12 threads, one statepoint statepoint.150.h5
    whose sha256 is the run record's and the one the c3 bank record names."""
    run_dir = Path(run_dir)
    spec = _load_eigen_spec(run_dir)
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    run = _json_object(run_dir / EIGEN_RUN_JSON) or {}
    inputs = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    sps = info.get('statepoints_sha256') or {}
    sp = run_dir / 'statepoint.150.h5'
    sp_sha = P.sha256(sp) if sp.is_file() else None
    bor = (run.get('prerun_check') or {}).get('build_of_record') or {}
    checks = {
        'spec_c3_production_of_record': (spec_deck(spec) == 'c3'
                                         and spec.get('budget_name') == 'production'
                                         and spec['settings']['seed'] == seed
                                         and spec.get('of_record') is True),
        'inputs_equal_spec': inputs == spec['inputs_sha256'] == info.get('inputs_sha256'),
        'run_info_success': info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
        'threads_12': info.get('OMP_NUM_THREADS') == RUN_THREADS,
        'run_record_pass': (run.get('kind') == KIND_EIGEN_RUN and run.get('error') is None
                            and (run.get('prerun_check') or {}).get('pass') is True
                            and (run.get('preflight') or {}).get('pass') is True),
        'build_necluster': (bor.get('name') == C.NECLUSTER_BUILD_NAME and bor.get('equal') is True
                            and C.binary_values(info.get('openmc_binary') or {})
                            == NAMED_BUILDS[C.NECLUSTER_BUILD_NAME]),
        'site_necluster': run.get('site') == 'necluster',
        'one_statepoint_150': list(sps) == ['statepoint.150.h5'] and sp_sha == sps.get(
            'statepoint.150.h5'),
        'statepoint_equal_bank_record': sp_sha is not None and sp_sha == bank_sp}
    return {'seed': seed, 'run_dir': str(run_dir.resolve()), 'checks': checks,
            'pass': all(checks.values()), 'inputs_sha256': inputs, 'statepoint_sha256': sp_sha,
            'bank_record_statepoint_sha256': bank_sp, 'wall_time_s': info.get('wall_time_s'),
            'worker': run.get('site_label'),
            'runtime_libraries_digest': _libs_digest(run.get('runtime_libraries'))}


def c3_rb2_record(seed: int, bank, ref: dict, count: int) -> dict:
    """RB2 of c3: the delayed-born sites of the statepoint (bank order) equal the c3 bank
    record's arrays of the seed bitwise, with the record's count."""
    new = delayed_sites(bank)
    fields = {}
    for k in ('E', 'wgt', 'delayed_group'):
        a, b = new[k], np.asarray(ref[k])
        fields[k] = bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
                         and a.tobytes() == b.tobytes())
    n = int(new['E'].size)
    counts = {'statepoint': n, 'bank_record_arrays': int(np.asarray(ref['E']).size),
              'bank_record_count': count}
    return {'seed': seed, 'fields_bitwise': fields, 'counts': counts,
            'pass': bool(all(fields.values()) and n == counts['bank_record_arrays'] == count),
            'rule': 'RB2 (deck c3): E, wgt, delayed_group of the sites with delayed_group >= 1, '
                    'in bank order, equal to the c3 bank record\'s per-seed arrays bitwise, its '
                    'per-seed counts'}


def _c3_export_k(root, seed: int, sp_sha: str):
    """RB3's k (reported): the c3 export of the seed under root, when its manifest is of deck c3
    and of this statepoint; None otherwise."""
    if root is None:
        return None
    m = _json_object(Path(root) / f'seed{seed}' / MANIFEST) or {}
    if not m:
        return None
    try:
        if manifest_deck(m) != 'c3' or m.get('statepoint_sha256') != sp_sha:
            return None
    except ValueError:
        return None
    k = (m.get('statepoint_metadata') or {}).get('k_combined')
    return k if isinstance(k, list) and len(k) == 2 else None


def _tk_banks_c3(args, site: dict) -> int:
    """time-kernels banks of c3 (card C3): RB1 on the five c3 production runs in place, RB2
    against the c3 bank record (--dc-banks, sha256), RB3, RB4 (source.h5 as P10a)."""
    _require(args.dc_banks and args.dc_banks_sha256, 'deck c3 needs --dc-banks DIR and '
             '--dc-banks-sha256 (the c3 delayed-born bank record, RB2\'s reference)')
    items = sorted((int(seed), Path(run_dir)) for seed, run_dir in args.run)
    seeds = [s for s, _ in items]
    _require(len(set(seeds)) == len(seeds), f'--run seeds {seeds} repeat')
    _require(set(seeds) <= set(P3_SEEDS), f'--run seeds {seeds}: the production seeds are '
             f'{P3_SEEDS}')
    for _, rd in items:
        _require(spec_deck(_load_eigen_spec(rd)) == 'c3', f'--run {rd}: not a run of deck c3 '
                 '(deck c2 reruns: --rerun)')
    ref = _c3_dc_bank_record(args.dc_banks, args.dc_banks_sha256)
    exports_root = args.p3_exports if args.p3_exports is not None else None
    out = _fresh_dir(args.out_dir)
    per, banks = [], []
    for seed, run_dir in items:
        rb1 = c3_rb1_record(seed, run_dir, ref['statepoints_sha256'].get(seed))
        _require(rb1['statepoint_sha256'] is not None, f'{run_dir}: no statepoint.150.h5')
        r = read_rerun_bank(run_dir / 'statepoint.150.h5', rb1['statepoint_sha256'])
        rb2 = c3_rb2_record(seed, r['bank'], ref['arrays'][seed], ref['counts'][seed])
        k3 = _c3_export_k(exports_root, seed, rb1['statepoint_sha256'])
        kz = None
        if k3 is not None:
            sig = math.hypot(r['k_combined'][1], k3[1])
            kz = {'k_statepoint': r['k_combined'], 'k_export': k3,
                  'difference': r['k_combined'][0] - k3[0], 'combined_sigma': sig}
        rb3 = {'source_present': r['source_present'],
               'secondary_birth_inheritance': r['secondary_birth_inheritance'],
               'sites': int(len(r['bank'])), 'k_combined': kz,
               'pass': bool(r['source_present'] == 1 and r['secondary_birth_inheritance'] == 1
                            and int(len(r['bank'])) == P3_BANK_SITES)}
        per.append({'seed': seed, 'RB1': rb1, 'RB2': rb2, 'RB3': rb3})
        banks.append(r['bank'])
    src = write_union_source(banks, out / TK_SOURCE)
    meshes = tk_mesh_specs()
    full = seeds == list(P3_SEEDS)
    rb = {'RB1': all(p['RB1']['pass'] for p in per), 'RB2': all(p['RB2']['pass'] for p in per),
          'RB3': all(p['RB3']['pass'] for p in per), 'RB4': True, 'all_five_seeds': full}
    of_record = bool(site['site'] == 'necluster' and all(rb.values()) and ref['of_record'])
    rec = {'kind': KIND_TK_BANKS, 'task': TASK, 'phase': PHASE_P10,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'of_record': of_record,
           **{k: site[k] for k in ('site', 'site_label', 'worker_index', 'env_record')},
           'host': _host_record(), 'interpreter': interpreter_record(),
           'tree': _tree_record(args), 'tool': _tool_record_p2(), **c3_spec_entry(),
           'p7a_bank_record': None,
           'dc_bank_record': {k: ref[k] for k in ('path', 'sha256', 'npz_sha256', 'of_record')},
           'per_seed': per, 'checks': rb,
           'source_file': {'name': TK_SOURCE, 'sha256': src['sha256'], 'n_sites': src['n_sites'],
                           'composition': 'the final banks of the five c3 production runs, read '
                                          'in place, concatenated in seed order (1..5), bank '
                                          'order within a seed',
                           'seeds': seeds,
                           'statepoint_sha256': [p['RB1']['statepoint_sha256'] for p in per],
                           'p3_statepoint_sha256': [p['RB1']['bank_record_statepoint_sha256']
                                                    for p in per],
                           'fields_preserved': src['fields_preserved'], 'time': src['time'],
                           'attrs': src['attrs'], 'delayed_sites': src['delayed_sites'],
                           'total_weight': src['total_weight'],
                           'site_bins': {k: {kk: v[kk] for kk in ('n_bins_with_sites',
                                                                   'sites_outside')}
                                         for k, v in site_bin_record(src['bank'],
                                                                     meshes).items()}},
           'rules': {'RB1': 'deck c3 (card C3): the c3 production run of record of the seed read '
                            'in place: inputs equal its spec, a successful run on the necluster '
                            'build, 12 threads, one state point whose sha256 is the run '
                            'record\'s and the c3 bank record\'s',
                     'RB2': per[0]['RB2']['rule'] if per else None,
                     'RB3': 'source_present 1, the opt-in attribute 1, 1e5 sites; k_combined '
                            'against the c3 export of the statepoint (--p3-exports root; '
                            'reported)',
                     'RB4': 'source.h5 = the five banks in seed order at t = 0, every other '
                            'field preserved (read back)'},
           'written': P.now()}
    _write_json_run(out / TK_BANKS_JSON, rec)
    print(json.dumps({'banks': _shown_path(out, necluster=site['site'] == 'necluster'),
                      'checks': rb, 'of_record': of_record, 'source_sha256': src['sha256']}))
    return 0 if all(rb.values()) else 1


def _labelled_c3(spec_path: Path) -> bool:
    """time-kernels banks --rerun (deck c2, P10a): True only for a spec file that carries
    deck_label 'c3'; any other spec (unreadable, another kind or phase, edited) is left to
    RB1 as before P12a (REV-129c9fb-02)."""
    j = _json_object(spec_path)
    return isinstance(j, dict) and j.get(DECK_LABEL) == 'c3'


def tk_kernel_deck(obj: dict) -> tuple:
    """(deck, statepoints) of a time-kernel spec or kernel manifest for tk_p3_exports: c3's
    statepoints {seed: sha256} from its source file (the c3 bank record's runs)."""
    lab = artifact_deck(obj, (obj.get('deck') or {}).get('files'))
    if lab != 'c3':
        return lab, None
    sf = obj.get('source_file') or {}
    return lab, dict(zip((int(s) for s in sf.get('seeds') or ()),
                         sf.get('statepoint_sha256') or ()))


def c3_pre_i6_gate(args, spec: dict) -> dict:
    """The pre-I6 gate of the c3 I6 (tnas): the I5 stops of c3's I5 (Sa's salt-baseline
    readings: lost particles, |k - 1| > 0.05), the projection from the tnas rates of
    --rates-from (default c2's P1 I6, the same budget, tallies and build), the tnas wall so far,
    and the cap (default 2 h, Q67)."""
    _require(spec['run_kind'] == 'i6', 'deck c3 runs I6 only (its I5 is Sa\'s salt-baseline)')
    _require(args.gate_i5, 'the c3 I6 of record needs --gate-i5 (the c3 I5 readings: Sa\'s '
             'salt-baseline `salt baseline` record, sha256 pinned)')
    r = c3_i5_readings(args.gate_i5)
    k = r['k_combined'][0]
    st = {'readings': {kk: r[kk] for kk in ('path', 'sha256', 'run_record_sha256',
                                             'statepoint_sha256')},
          'k_combined': k, 'abs_k_minus_1': abs(k - 1.0), 'lost_particles': r['lost_particles'],
          'stop_i': r['lost_particles'] != 0, 'stop_ii': abs(k - 1.0) > K_BANDS[1]}
    rates_dir = Path(args.rates_from) if args.rates_from else C3_I6_RATES_DIR
    rates = _scan_log(rates_dir / B.RUN_LOG)['rates_particles_per_s']
    rinfo = _json_object(rates_dir / B.RUN_INFO) or {}
    r_in, r_act = rates.get('inactive'), rates.get('active')
    _require(r_in and r_act, f'{rates_dir}: no calculation rates in its log')
    prior = []
    for p in args.prior_run_records or ():
        j = json.loads(Path(p).read_text())
        w = j.get('wall_time_s')
        _require(isinstance(w, (int, float)), f'{p}: no wall time')
        prior.append({'path': str(p), 'wall_s': float(w)})
    wall = sum(x['wall_s'] for x in prior) + float(args.prior_wall_extra_s)
    b = spec['budget']
    n_in = b['particles'] * b['inactive']
    n_act = b['particles'] * (b['batches'] - b['inactive'])
    proj = n_in / r_in + n_act / r_act
    gate = {'i5': st, 'rates_from': {'run_dir': _rel(rates_dir), 'host': rinfo.get('host'),
                                     'rates_particles_per_s': rates,
                                     'run_info_sha256': P.sha256(rates_dir / B.RUN_INFO)
                                     if (rates_dir / B.RUN_INFO).is_file() else None},
            'prior_runs': prior, 'prior_wall_extra_s': args.prior_wall_extra_s,
            'tnas_wall_so_far_s': wall, 'i6_histories': [n_in, n_act], 'i6_projection_s': proj,
            'projected_total_s': wall + proj, 'cap_s': args.cap_s,
            'rule': 'deck c3 (P12a): not started when the tnas wall so far plus the I6 projection '
                    "(--rates-from's tnas rates) exceeds the cap (Q67: 2 h), or on an I5 stop (i) "
                    "or (ii) of c3's I5 (Sa's salt-baseline readings)"}
    gate['pass'] = bool(not st['stop_i'] and not st['stop_ii'] and wall + proj <= args.cap_s)
    return gate


def cmd_baseline_record_c3(args) -> int:
    """The c3 baseline record (card C3, C4 (6)): I1 after (c0-c3 unchanged), I5 = Sa's
    salt-baseline readings (Q66; the XB1 reference, named by sha256), I6 of deck c3 (k_p, 1 -
    k_p/k), the tnas cost against the cap -> baseline_record.json, manifest.json."""
    _require(args.i5 is None, "--i5 is c2's; deck c3's I5 is --i5-readings (Sa's salt-baseline, "
             'Q66)')
    if args.cap_s is None:
        args.cap_s = C3_TNAS_CAP_S
    intake = json.loads((Path(args.intake) / INTAKE_JSON).read_text())
    _require(intake.get('kind') == KIND_INTAKE and artifact_deck(intake) == 'c3',
             f'{args.intake}: not an intake record of deck c3')
    r5 = c3_i5_readings(args.i5_readings)
    s6 = _load_spec(Path(args.i6))
    _require(spec_deck(s6) == 'c3' and s6['run_kind'] == 'i6', f'{args.i6}: not the c3 I6')
    i6 = _run_values(Path(args.i6), s6['expected_build'])
    out = _fresh_dir(args.out_dir)
    rec = {'kind': KIND_BASELINE, 'task': TASK, 'phase': PHASE_P12,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'written': P.now(),
           'host': _host_record(), 'tool': _tool_record(), **c3_spec_entry(),
           'intake': {'path': _rel(Path(args.intake) / INTAKE_JSON),
                      'sha256': P.sha256(Path(args.intake) / INTAKE_JSON)},
           'build_record': C.build_record_pins(args.build_record)['build_record']}
    decks = {lab: ROOT / d['path'] if not Path(d['path']).is_absolute() else Path(d['path'])
             for lab, d in intake['I1']['decks'].items()}
    after = decks_sha256(decks)
    before = intake['I1']['decks_sha256_before']
    rec['I1_after'] = {'decks_sha256_before': before, 'decks_sha256_after': after,
                       'equal': after == before,
                       'pins_equal': all(after[lab] == DECK_PINS[lab] for lab in after),
                       'decks': sorted(after)}
    rec['I1_after']['pass'] = bool(rec['I1_after']['equal'] and rec['I1_after']['pins_equal']
                                   and set(after) == {'c0', 'c1', 'c2', 'c3'})
    data_ref = intake['I2'].get('data_files_sha256')
    k, ksd = r5['k_combined']
    rec['I5'] = {'reference': {kk: r5[kk] for kk in ('path', 'sha256', 'run_record_sha256',
                                                       'spec_sha256', 'statepoint_sha256')},
                 'values': {kk: r5[kk] for kk in ('k_combined', 'beta_eff', 'lambda_eff_s',
                                                   'ifp_sd_first_order', 'leakage', 'entropy',
                                                   'lost_particles', 'build', 'site_label',
                                                   'budget')},
                 'checks': r5['checks'],
                 'reading': (f'|k - 1| = {abs(k - 1.0):.6f} <= {K_BANDS[1]} (no stop)'
                             if abs(k - 1.0) <= K_BANDS[1] else 'STOP for the owner (|k - 1| > '
                             f'{K_BANDS[1]})'),
                 'source': r5['reference'],
                 'pass': bool(r5['pass'] and all(r5['checks'].values())
                              and abs(k - 1.0) <= K_BANDS[1])}
    kp, kpsd = i6['k_combined']
    bp = 1.0 - kp / k
    bp_sd = (kp / k) * math.hypot(kpsd / kp, ksd / k)
    b5sd = r5['ifp_sd_first_order']['beta_eff']
    rec['I6'] = {'values': i6, 'k_p': [kp, kpsd], 'beta_prompt_method': bp,
                 'beta_prompt_method_sd': bp_sd, 'beta_eff_ifp_I5': r5['beta_eff'],
                 'beta_eff_ifp_I5_sd': b5sd,
                 'ratio_prompt_to_ifp': bp / r5['beta_eff'] if r5['beta_eff'] else None,
                 'difference_in_sd': (bp - r5['beta_eff']) / math.hypot(bp_sd, b5sd),
                 'definitions': {'beta_prompt_method': "1 - k_p/k, k = c3's I5 k_combined (Sa's "
                                                       'salt-baseline)',
                                 'sd': '(k_p/k) sqrt((sd_p/k_p)^2 + (sd_k/k)^2), independent '
                                       'runs (seeds 1 and 2; necluster and tnas builds)'},
                 'of_record': i6['spec']['of_record'],
                 'data_files_equal_intake': (i6['data_files'] or {}).get('files_sha256')
                 == data_ref,
                 'create_delayed_neutrons': 'false (settings.xml)'}
    rec['I6']['pass'] = bool(i6['returncode'] == 0 and i6['pins']['pass']
                             and i6['lost_particles'] == 0 and rec['I6']['of_record']
                             and rec['I6']['data_files_equal_intake'])
    walls = {'I6': i6['wall_time_s'], 'smoke_and_other': float(args.extra_wall_s)}
    total = sum(v for v in walls.values() if v)
    rec['I7'] = {'rates_particles_per_s': {'I6': i6['log']['rates_particles_per_s']},
                 'peak_rss_bytes': {'I6': i6['peak_rss_bytes']},
                 'pre_i6_projection': i6.get('pre_i6_gate'),
                 'tnas_wall_s': walls, 'tnas_wall_total_s': total, 'cap_s': args.cap_s,
                 'cap_note': ('P12 tnas cap 2 h (Q67)' if args.cap_s == C3_TNAS_CAP_S
                              else f'cap {args.cap_s} s (not the P12 cap of 2 h)')}
    rec['intake']['pass'] = intake.get('pass') is True
    rec['verdicts'] = {'intake': rec['intake']['pass'], 'I1_after': rec['I1_after']['pass'],
                       'I5': rec['I5']['pass'], 'I6': rec['I6']['pass'],
                       'I5_ii_reading': rec['I5']['reading']}
    rec['stops'] = {'I5_i': r5['lost_particles'] != 0, 'I5_ii': abs(k - 1.0) > K_BANDS[1],
                    'I6_lost': i6['lost_particles'] != 0, 'tnas_over_cap': total > args.cap_s}
    rec['pass'] = bool(rec['intake']['pass'] and rec['I1_after']['pass'] and rec['I5']['pass']
                       and rec['I6']['pass'] and not any(rec['stops'].values()))
    _write_json(out / BASELINE_JSON, rec)
    _manifest(out, KIND_BASELINE, [BASELINE_JSON], {'phase': PHASE_P12, DECK_LABEL: 'c3',
                                                    'verdicts': rec['verdicts'],
                                                    'stops': rec['stops'], 'pass': rec['pass']})
    print(json.dumps({'verdicts': rec['verdicts'], 'stops': rec['stops']}, indent=1))
    return 0 if rec['pass'] else 1


def c3_deck_salt_check(c3_materials: Path, c2_materials: Path) -> dict:
    """I3's salt check of deck c3: materials.xml at c3's pin, differing from c2's in materials
    11 and 32 exactly (the c2-sa recipe: the salt and the CR5 basket), both at c2's
    temperatures."""
    diff = materials_differing(c3_materials, c2_materials)
    def mat(path, mid):
        for m in ET.parse(path).getroot().findall('material'):
            if m.get('id') == str(mid):
                return m
        raise ValueError(f'{path}: no material {mid}')
    temps = {str(mid): {'c3': mat(c3_materials, mid).get('temperature'),
                        'c2': mat(c2_materials, mid).get('temperature')}
             for mid in C2_MATERIAL_IDS_VARIED}
    sha = P.sha256(c3_materials)
    out = {'materials_sha256': sha, 'pin': DECK_PINS['c3']['materials.xml'],
           'materials_differing_from_c2': diff, 'expected_differing': list(C2_MATERIAL_IDS_VARIED),
           'temperatures': temps,
           'nuclides': {str(mid): [n.get('name') for n in mat(c3_materials, mid).findall('nuclide')]
                        for mid in C2_MATERIAL_IDS_VARIED},
           'c2_materials_at_pin': P.sha256(c2_materials) == DECK_PINS['c2']['materials.xml']}
    out['pass'] = bool(sha == out['pin'] and sorted(diff) == sorted(C2_MATERIAL_IDS_VARIED)
                       and all(v['c3'] == v['c2'] == '922.039' for v in temps.values())
                       and out['c2_materials_at_pin'])
    out['reading'] = ("c2's materials but 11 (Sa's salt) and 32 (the CR5 basket from it), at "
                      '922.039 K' if out['pass'] else
                      'STOP for the orchestrator: an intake or deck defect (P12a D6)')
    return out


def c3_provenance(decks: dict, p0_dir, variant_record) -> dict:
    """I1 of deck c3: the four deck records (c3, c0, c1, c2), P0's c2 corrections record (c3's
    parent chain), the recipe (the c2-sa variant record, pinned; its deck sha256 c3's) and the
    deck commit DECK_COMMITS['c3'] (its tree's c3 blobs DECK_BLOBS['c3'])."""
    recs = {label: deck_record(label, d) for label, d in decks.items()}
    corr = p0_record('corrections', p0_dir)
    data = json.loads((Path(p0_dir) / P0_RECORDS['corrections'][0]).read_text())
    corr['variant'] = data.get('variant')
    corr['record_matches_decks'] = bool((data.get('c2') or {}).get('sha256') == DECK_PINS['c2']
                                        and (data.get('c0') or {}).get('sha256')
                                        == DECK_PINS['c0'])
    vr = load_deck_record(variant_record)
    recipe = {'variant': vr['variant'], 'record': vr['record'],
              'deck_sha256_equal_c3': vr['deck_sha256'] == DECK_PINS['c3'],
              'pin': VARIANT_RECORD_PINS[C3_RECIPE]}
    recipe['pass'] = bool(vr['variant'] == C3_RECIPE and recipe['deck_sha256_equal_c3'])
    commit = DECK_COMMITS['c3']
    cm = {'commit': commit, 'resolved': None, 'tree_blobs': None, 'blobs_equal_pins': False}
    if commit is not None:
        cm['resolved'] = _git(ROOT, 'rev-parse', '--verify', commit + '^{commit}')
        tree = _git(ROOT, 'ls-tree', commit, '--', C3_REL + '/')
        if tree is not None:
            got = {}
            for line in tree.splitlines():
                meta, name = line.split('\t', 1)
                got[Path(name).name] = meta.split()[2]
            cm['tree_blobs'] = got
            cm['blobs_equal_pins'] = got == DECK_BLOBS['c3']
        cm['subject'] = _git(ROOT, 'log', '-1', '--format=%s', commit)
    cm['pass'] = bool(commit is not None and cm['resolved'] == commit and cm['blobs_equal_pins'])
    cm['reading'] = ('the deck commit names the five c3 blobs' if cm['pass'] else
                     'DECK_COMMITS[\'c3\'] not set or not the deck commit (card C3, D2)')
    rec = {'decks': recs, 'deck_of_record': 'c3', 'parent': 'c2 (the c2-sa recipe, P11a)',
           'history': {'c2': 'deck of record P1-P11', 'c1': 'design-value variant',
                       'c0': "the owner's deck"},
           'p0_corrections_record': corr, 'recipe': recipe, 'deck_commit': cm,
           'generator': {'command': 'scripts/msre_deck_c1.py generate --variant c3'},
           'origin': {k: ORIGIN for k in ('c0', 'c1', 'c2', 'c3')},
           'decks_sha256_before': decks_sha256(decks)}
    rec['pass'] = bool(all(r['pass'] for r in recs.values()) and corr['equal']
                       and corr['variant'] == 'c2' and corr['record_matches_decks']
                       and recipe['pass'] and cm['pass'])
    return rec


def cmd_intake_c3(args) -> int:
    """intake on deck c3 (card C3 D6): I1 (c3_provenance), I2 on c3's materials, I3 as c2's
    with DK5 by geometry equality and the salt check c3_deck_salt_check."""
    out = _fresh_dir(args.out_dir)
    c2 = Path(args.c2)
    decks = {'c3': Path(args.deck), 'c0': Path(args.c0), 'c1': Path(args.c1), 'c2': c2}
    t0 = time.monotonic()
    rec = {'kind': KIND_INTAKE, 'task': TASK, 'phase': PHASE,
           'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'started': P.now(),
           'host': _host_record(), 'tool': _tool_record(), **c3_spec_entry(),
           'phase_of_this_record': PHASE_P12}
    rec['I1'] = c3_provenance(decks, args.p0_dir, args.variant_record)
    libs = dict(XS_LIBRARIES)
    if args.xs_of_record:
        libs[XS_OF_RECORD_KEY] = Path(args.xs_of_record)
    rec['I2'] = i2_data(decks['c3'] / 'materials.xml', libs)
    rec['I3'] = i3_geometry(decks['c3'], decks['c0'], args.p0_dir, deck_of='c3', c2_dir=c2)
    after = decks_sha256(decks)
    rec['I1']['decks_sha256_end_of_intake'] = after
    rec['I1']['unchanged_during_intake'] = after == rec['I1']['decks_sha256_before']
    rec['I1']['pass'] = bool(rec['I1']['pass'] and rec['I1']['unchanged_during_intake'])
    rec['wall_s'] = time.monotonic() - t0
    rec['verdicts'] = {k: rec[k]['pass'] for k in ('I1', 'I2', 'I3')}
    rec['stops'] = {'I2': rec['I2']['stop'], 'I3_salt': rec['I3']['stop']}
    rec['pass'] = all(rec['verdicts'].values())
    rec['finished'] = P.now()
    _write_json(out / INTAKE_JSON, rec)
    _manifest(out, KIND_INTAKE, [INTAKE_JSON], {DECK_LABEL: 'c3', 'verdicts': rec['verdicts'],
                                                'stops': rec['stops'], 'pass': rec['pass']})
    print(json.dumps({'deck': 'c3', 'verdicts': rec['verdicts'], 'stops': rec['stops']},
                     indent=1))
    return 0 if rec['pass'] else 1


def _salt_evaluate_parsers(ssub) -> None:
    ev = ssub.add_parser('evaluate', help='P11c: the reduced flow cases and the impact record: '
                         'derive | impact', description='Card TASK-20261012-04 addendum '
                         '2026-11-20, B5 (P11c).')
    esub = ev.add_subparsers(dest='evcmd', required=True)
    d = esub.add_parser('derive', help='the reduced flow case of one variant (YAML, record)',
                        description='Derive the reduced flow case of S0 (deck c2) or a salt '
                        'variant from the base flow case: the primary and flow_off only; name, '
                        'outputs.dir, source.replicas, source.gate_records (id kept) and '
                        'operator.delayed_columns changed; reporting.systematics, cross_mesh and '
                        'claim_rule removed; checked key by key against the resolved base config '
                        '(pinned paths by sha256). Paths in the YAML are relative to it. Writes '
                        '<name>.yaml, salt_case.json, then manifest.json. Exit 0 written, 2 '
                        'invalid input, a failed check or other error.')
    d.add_argument('--variant', required=True, choices=SALT_EVAL_VARIANTS)
    d.add_argument('--out-dir', required=True, help='fresh record directory (never under '
                   'reactors/)')
    d.add_argument('--site', required=True, choices=('owl', 'necluster'),
                   help='where it runs; necluster scrubs the account home and name')
    _deck_record_arg(d)
    d.add_argument('--exports', nargs='+', help='the replicas\' eigen export directories (S0: '
                   'default the base config\'s; given, they must pin its sha256)')
    d.add_argument('--gate-record', help='the replicas\' eigen analyze gate record directory '
                   '(S0: default the base config\'s)')
    d.add_argument('--delayed-columns', nargs='+', help='the delayed-column export directories '
                   '(S0: default the base config\'s)')
    d.add_argument('--baseline', required=True, help='S0: the P1 baseline_record.json; a '
                   'variant: its salt_baseline.json (P11b stage 1)')
    d.add_argument('--base-config', default=str(SALT_FLOW_BASE),
                   help='the base flow case (default configs/tfm/msre_c2_flow_C2.yaml)')
    d.add_argument('--volume-record', help='a copy of the base\'s volume record directory (its '
                   'volume_record.json must hash to the base\'s pin)')
    d.add_argument('--owner-ruling', help='c2-sc only: the P11b final record (sha256 pinned) '
                   'whose ruling "Sc R4 (2)" lets the pooled 15-replica gate record it names, '
                   'with R4 failed, enter P11c; the case and the impact record carry the caveat. '
                   'Absent: every gate the reader requires must pass')
    d.add_argument('--register', help='a copy of the base\'s discrepancy register (sha256 '
                   'pinned)')
    m = esub.add_parser('impact', help='C1-C3, the readings and T1-T4 -> salt_impact.json',
                        description='Read every variant\'s reduced case (derive record and '
                        'run_tfm output), judge C1 (S0 against the P8 record), C2 (the overlap '
                        'run against S0) and C3 (F0, F1, backward error in every case), and '
                        'write the readings, the path-step differences and the triggers T1-T4 '
                        '(target against S0). Writes salt_impact.json, then manifest.json. Exit 0 '
                        'C1-C3 pass, 1 a control fails or is not evaluated (record written), 2 '
                        'invalid input or other error. A trigger never sets the exit code.')
    m.add_argument('--case', nargs=2, action='append', required=True,
                   metavar=('DERIVE_DIR', 'RUN_DIR'), help='a derive record and its run_tfm '
                   'output directory (repeat per variant; S0 and the target required)')
    m.add_argument('--reference-c2', required=True, help='the P8 C2 run of record (C1), e.g. '
                   '00runs/tfm_msre/2026-11-06/p8-r2/C2')
    m.add_argument('--overlap', nargs=2, metavar=('DERIVE_DIR', 'RUN_DIR'),
                   help='the S0 case repeated with OPENBLAS_CORETYPE=Haswell (C2)')
    m.add_argument('--target', default=SALT_TARGET_DEFAULT, choices=SALT_VARIANTS,
                   help='the triggers\' target variant (default c2-sa, owner Q59)')
    m.add_argument('--out-dir', required=True, help='fresh output directory')
    m.add_argument('--site', required=True, choices=('owl', 'necluster'),
                   help='where it runs; necluster scrubs the account home and name')


def _salt_parsers(sub) -> None:
    sa = sub.add_parser('salt', help='P11a-P11c: the salt variants of c2: record | baseline | '
                        'evaluate',
                        description='The salt variants Sc, Sp, Sa, Sb of deck c2 (card '
                        'TASK-20261012-04 addendum 2026-11-20, P11).')
    ssub = sa.add_subparsers(dest='scmd', required=True)
    r = ssub.add_parser('record', help='the P11a salt record (owl, no transport)',
                        description='SV1 (c1 and c2 regenerate byte-identically to their pins and '
                        'to reactors/), SV2-SV6 (scripts/msre_deck_c1.py sv_checks on each '
                        'variant deck; each regenerates byte for byte; its record is the pinned '
                        'one), SV8 (reactors/ at its pins before and after, no output under it); '
                        'SF1 and SF7 reported; the variant decks\' and records\' sha256. Writes '
                        'salt_record.json, then manifest.json. Exit 0 every criterion passes, 1 '
                        'one fails (record written), 2 invalid input or other error.')
    r.add_argument('--variants-root', required=True, help='directory holding decks/<variant>/ '
                   'and records/<variant>/corrections.json of the four variants')
    r.add_argument('--out-dir', required=True, help='fresh output directory (never under '
                   'reactors/)')
    r.add_argument('--coreforge', help='a CoreForge clone: its files at the pinned commits are '
                   'compared with the generator\'s sha256 pins (reported)')
    b = ssub.add_parser('baseline', help='P11b stage 1: readings of a salt-baseline run',
                        description='k, IFP beta and Lambda, leakage, entropy (I5 (iii)) and lost '
                        'particles of a finished salt-baseline eigen run of a variant; checks 0 '
                        'lost particles, entropy within 3 sd, k in [0.85, 1.15] (card B4). '
                        'Writes salt_baseline.json, then manifest.json. Exit 0 every check '
                        'passes, 1 one fails (record written), 2 invalid input or other error.')
    b.add_argument('--run-dir', required=True, help='the salt-baseline eigen run directory')
    b.add_argument('--deck-record', required=True, help='the variant record (pinned sha256)')
    b.add_argument('--out-dir', required=True, help='fresh output directory')
    _salt_evaluate_parsers(ssub)


def _tk_parsers(sub, deck_default) -> None:
    tk = sub.add_parser('time-kernels', help='P10a: CE fixed-source time-binned kernels on C2 '
                        'and C1: banks | generate | run | export | coverage',
                        description='The continuous-energy time-binned kernels of card '
                        'TASK-20261012-04 P10a (addendum 2026-11-11, A4): the five P3 replicas '
                        'rerun byte for byte on the cluster build (eigen run), their final banks '
                        'checked against P3\'s (RB1-RB4) and joined into a t = 0 file source; '
                        'fixed-source runs with create_fission_neutrons false and the opt-in, '
                        'tallies [MeshBorn, Mesh, Time] and [MeshBorn, Mesh, LifetimeMoment(2)] '
                        'x nu-fission on C2 and C1 with the P2 time edges; the kernels '
                        '(producer TFM-MSRE P10 ce fixed-source kernel) and TK1-TK5.')
    tsub = tk.add_subparsers(dest='tkcmd', required=True)
    b = tsub.add_parser('banks', help='RB1-RB4: the rerun banks against P3\'s, source.h5 (a '
                        'worker)', description='For each rerun (seed, run directory of the eigen '
                        'rerun, owl\'s P3 run directory of the seed): RB1 (the four XML inputs and '
                        'the eigen spec equal P3\'s byte for byte; a successful run on the '
                        'necluster build at 12 threads, one state point), RB2 (the delayed-born '
                        'sites, E, wgt and delayed_group in bank order, equal to the P7a bank '
                        'arrays bitwise; counts 680, 662, 699, 660, 691), RB3 (source_present 1, '
                        'the opt-in attribute 1, 1e5 sites; k_combined against P3\'s, reported) '
                        'and RB4: source.h5 = the five banks in seed order at t = 0, every other '
                        'field preserved (read back); tk_banks.json last. Exit 0 all pass; 1 a '
                        'check fails (record written: a stop for the owner); 2 any error.')
    b.add_argument('--rerun', nargs=3, action='append',
                   metavar=('SEED', 'RUN_DIR', 'P3_RUN_DIR'),
                   help='deck c2: a bank rerun: its seed, its eigen run directory and owl\'s P3 '
                   'run directory of that seed (run_info.json, msre_eigen_spec.json; a copy); '
                   'required unless --run')
    b.add_argument('--run', nargs=2, action='append', metavar=('SEED', 'RUN_DIR'),
                   help='deck c3 (P12a): a c3 production run of record read in place (RB1 = its '
                   'own records; RB2 against --dc-banks); repeat per seed 1-5')
    b.add_argument('--dc-banks', help='deck c3: the c3 delayed-born bank record (delayed-columns '
                   'banks of the five c3 runs; RB2\'s reference)')
    b.add_argument('--dc-banks-sha256', help='deck c3: sha256 of its bank_energies.json')
    b.add_argument('--p3-exports', default=None,
                   help='root holding seed<k>/manifest.json of the eigen exports (RB3 k, '
                   f'reported; default {P3_EXPORTS_DIR} for deck c2, none for c3)')
    b.add_argument('--p7a-banks', default=str(P7A_BANKS_DIR),
                   help='the P7a bank record (sha256 pinned; default %(default)s)')
    b.add_argument('--out-dir', required=True, help='fresh output directory')
    _site_args(b, local=True)
    g = tsub.add_parser('generate', help='a time-kernel run directory (owl)',
                        description='Write a fixed-source run directory: deck c2 geometry and '
                        'materials as byte copies, source.h5 of the bank record (sha256), '
                        'settings = the deck\'s with run_mode fixed source, particles, batches, '
                        'seed, create_fission_neutrons false, the file source source.h5, inactive '
                        'removed, output/tallies false, then the opt-in line; tallies (collision '
                        'estimator) per mesh C2, C1: [MeshBorn, Mesh, Time(72 edges, 0 and '
                        '1e-8..0.1 s)] and [MeshBorn, Mesh, LifetimeMoment(2)] x nu-fission; '
                        'globally [Time(time_edges(-9, -1, 40))], [LifetimeMoment(2)], both, x '
                        'nu-fission and (n,2n), (n,3n), (n,4n). Budgets: pilot 1e5 x 20 (seed '
                        '900, not of record), production N/100 x 100 with N from the coverage '
                        'record (seeds 901, 902). Build: necluster. Exit 0, or 2 on any error.')
    g.add_argument('--budget', choices=tuple(TK_BUDGETS), required=True)
    g.add_argument('--seed', type=int, required=True)
    g.add_argument('--banks', required=True, help='the bank record directory (tk_banks.json, '
                   'source.h5)')
    g.add_argument('--banks-sha256', required=True, help='sha256 of its tk_banks.json')
    g.add_argument('--coverage', help='production: the coverage record (coverage.json or its '
                   'directory)')
    g.add_argument('--coverage-sha256', help='production: sha256 of coverage.json')
    g.add_argument('--deck', default=str(deck_default), help='deck of record c2 (default '
                   '%(default)s) or c3 (reactors/MSRE-OpenMC_c3, P12a; by sha256)')
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--label', help='free label recorded in the spec')
    r = tsub.add_parser('run', help='pins, runtime libraries, cap gate, preflight, tools/tfm_b.py '
                        'run (a worker)', description='Run OpenMC in a time-kernel run directory '
                        'on the necluster build (executable, libopenmc, printed commit, cross '
                        'sections 2789cb61..., 12 threads, runtime libraries, the cluster '
                        'preflight, the data files, tools/tfm_b.py run) with the CT2 cap gate: '
                        '--cap-s C --prior-wall-s W --project-from PILOT (projection = '
                        'histories / the pilot\'s active rate + its initialization time); the '
                        'peak RSS against 16 GB recorded. Exit 0 run done; 2 any error; 3 the '
                        'preflight not clear or the cap gate (refused-<UTC>.json).')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (full path)')
    _site_args(r, local=False)
    r.add_argument('--cap-s', type=float, help='CT2: the cap C, seconds (with --project-from)')
    r.add_argument('--prior-wall-s', type=float, default=0.0,
                   help='worker time counted before this run, seconds (default 0)')
    r.add_argument('--project-from', help='the pilot run directory (its log rates project this '
                   'run)')
    r.add_argument('--preflight-wait-s', type=float, default=CLUSTER_PREFLIGHT['wait_s'],
                   help='seconds to wait for a clear preflight (default %(default)s)')
    e = tsub.add_parser('export', help='statepoint -> tfm_msre_time_kernel.npz + manifest (one '
                        'mesh)', description='Export one mesh of a finished time-kernel run: A '
                        '(dest, born, time bin), M (moment, dest, born), hist_B, global_moments, '
                        'time_bin_moments_B (means and sds per source neutron), the time edges, '
                        'mesh_dims (nr, nphi, nz) and mesh_origin; the manifest (last) with TK1 '
                        '(sum over time bins = M0 per element and globally, 1e-12), TK2 (moments '
                        'inside the bin bounds, 1e-10, per element, globally, per time bin), TK4 '
                        '(born support = the bins holding source sites), TK5 (reported: '
                        'consistency z against the five P3 exports, (n,xn), the share at and '
                        'above 1 ms) and the no-kernel share preview. Exit 0; 1 when TK1, TK2 or '
                        'TK4 fails (written); 2 on any error.')
    e.add_argument('--run-dir', required=True)
    e.add_argument('--mesh', choices=EIGEN_MESHES, required=True)
    e.add_argument('--out-dir', required=True, help='fresh export directory')
    e.add_argument('--p3-exports', nargs='+', default=[str(P3_EXPORTS_DIR / f'seed{s}')
                                                       for s in P3_SEEDS],
                   help='the five P3 exports (default <tree>/00runs/msre-p3-r1-exports-full/'
                   'seed1 .. seed5)')
    c = tsub.add_parser('coverage', help='A4.5 / CT2: the histories per seed from the pilot (owl)',
                        description='The coverage preflight (tools/tfm_c.py ce_fs_coverage\'s '
                        'model) on the pilot kernel of a mesh against the five P3 exports: N = '
                        'the smallest multiple of 1e6 that projects the worst replica\'s '
                        'no-kernel share to <= 0.8 x 1e-3, and not below 1e7; CT2: P_seed = N / '
                        'the pilot\'s active rate + its initialization time, proceed when <= 3 h, '
                        'cap C = min(1.25 P_seed, 3.75 h) -> coverage.json. Exit 0 proceed; 1 '
                        'CT2 above 3 h (record written: a stop for the owner); 2 any error.')
    c.add_argument('--pilot', required=True, help='the pilot kernel export of the mesh')
    c.add_argument('--pilot-run', required=True, help='the pilot run directory (log, source.h5)')
    c.add_argument('--source', help='source.h5 of the pilot (default <pilot run>/source.h5; its '
                   'sha256 must be the pilot kernel\'s source file)')
    c.add_argument('--mesh', choices=EIGEN_MESHES, default='C2')
    c.add_argument('--p3-exports', nargs='+', default=[str(P3_EXPORTS_DIR / f'seed{s}')
                                                       for s in P3_SEEDS],
                   help='the five P3 exports (default <tree>/00runs/msre-p3-r1-exports-full/'
                   'seed1 .. seed5)')
    c.add_argument('--out-dir', required=True, help='fresh output directory')


# ------------------------------------------------- injection runs (TASK-20261207-02 E4b, F36)
# A thin wrapper on the delayed-columns machinery: `inject generate` writes a fixed-source run
# directory on deck c3 whose source is the group-g B-10 absorption of an E4a i3 eigen export
# (tools/tfm_c.py inject-spec), one term per (C2 bin, material); `inject run` is `delayed-columns
# run` on that spec; `inject export` writes the common injection export of tools/tfm_c.py
# (tfm_c_ce_injection.npz, kind 'ce injection export'), which `tfm_c.py inject-assemble` reads.

KIND_INJ_SPEC = 'msre injection run spec'
KIND_INJ_RUN = 'msre injection run record'


def _inject_cyl_element(t: dict, edges, density):
    """One <source> element of an MSRE injection term: CylindricalIndependent over the C2 bin (r
    PowerLaw n = 1, phi Uniform(0, 2 pi), z Uniform; explicit origin), the material constraint
    (resample), strength = the term's share, isotropic, energy Tabular histogram."""
    import openmc
    import openmc.stats as st
    mats = _inject_cyl_element.mats
    if t['material'] not in mats:
        mats[t['material']] = openmc.Material(material_id=t['material'])
    src = openmc.IndependentSource(
        space=st.CylindricalIndependent(r=st.PowerLaw(t['r_lo'], t['r_hi'], 1),
                                        phi=st.Uniform(0.0, TWO_PI),
                                        z=st.Uniform(t['z_lo'], t['z_hi']), origin=DC_ORIGIN),
        angle=st.Isotropic(),
        energy=st.Tabular(list(edges), list(density), interpolation='histogram'),
        strength=t['share'],
        constraints={'domains': [mats[t['material']]], 'rejection_strategy': C.INJECT_REJECTION})
    el = ET.fromstring(B._xml_tostring(src.to_xml_element()))
    sp = el.find('space')
    if sp.find('origin') is None:
        ET.SubElement(sp, 'origin').text = ' '.join(repr(float(x)) for x in DC_ORIGIN)
    return el


_inject_cyl_element.mats = {}


def cmd_inject_generate(args) -> int:
    """An MSRE injection run directory (deck c3, build necluster): the deck's geometry and
    materials, tfm_c.inject_settings with one cylindrical term per (C2 bin, material), E4-B1
    (tfm_c.inject_source_check, refused when it fails), the R-4 tallies on C2, and the run spec
    (kind 'msre injection run spec', written last)."""
    deck = Path(args.deck)
    label, dr = deck_of_record(deck)
    _require(label == 'c3', f'injection runs are of deck c3 (reactors/MSRE-OpenMC_c3), not {label}')
    build = args.build
    _require(build == C.NECLUSTER_BUILD_NAME, f'deck c3 runs on the build '
             f'{C.NECLUSTER_BUILD_NAME!r} only, not {build!r} (Q68)')
    pins = C.resolve_build_pins(build, args.build_record)
    got = {k: pins[k] for k in C.BUILD_KEYS}
    _require(got == NAMED_BUILDS[build], f'the build {build!r} pins {got}: not the build of record')
    spec_in, spec_path, spec_sha = C.load_inject_spec(args.inject_spec, 'MSRE')
    group, part, rerun = int(args.inject_group), int(args.inject_part), bool(args.inject_rerun)
    grp, terms = C.inject_group_terms(spec_in, group)
    _require(part >= 0, f'--inject-part {part}: a non-negative integer')
    seed = int(args.seed)
    want = C.inject_seed('MSRE', int(spec_in['paper_seed']), group, part, rerun)
    _require(seed == want, f'--seed {seed}: the injection seed of paper-H seed '
             f'{spec_in["paper_seed"]}, group {group}, part {part}{", rerun" if rerun else ""} is '
             f'{want} (R-7)')
    _require(P.deck_sha256(deck) == spec_in['export']['deck_sha256'],
             f'deck {deck} is not the eigen export\'s deck ({spec_in["export"]["deck_sha256"]})')
    _require(spec_in['export'].get('cross_sections_sha256') == C.XS_SHA256,
             'the eigen export\'s cross sections are not the library of record')
    meshes = {DC_SOURCE_MESH: eigen_mesh_specs()[DC_SOURCE_MESH]}
    m = meshes[DC_SOURCE_MESH]
    _require(spec_in['mesh_key'] == DC_SOURCE_MESH and all(
        list(map(float, spec_in['mesh'][k])) == m[k] for k in ('r_edges', 'phi_edges', 'z_edges',
                                                               'origin'))
             and int(spec_in['mesh']['n_bins']) == m['n_bins'],
             f'the injection spec\'s mesh is not {DC_SOURCE_MESH} of record')
    r, z = c2_edges()
    nr = len(r) - 1
    for t in terms:
        b = int(t['bin'])
        ir, iz = b % nr, b // nr
        t.update(r_lo=r[ir], r_hi=r[ir + 1], z_lo=z[iz], z_hi=z[iz + 1])
    budget = {'particles': int(args.particles), 'batches': int(args.batches)}
    _require(min(budget.values()) > 0, f'particles and batches must be positive: {budget}')
    sp = grp['spectrum']
    dens = C._tabular_density(sp['edges_eV'], sp['probabilities'])
    out = _fresh_dir(args.out_dir)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out / n)
        _require(P.sha256(out / n) == DECK_PINS[label][n], f'copy of {n} differs from the deck')
    _inject_cyl_element.mats = {}
    st_rec = C.inject_settings(deck / 'settings.xml', out / 'settings.xml',
                               [_inject_cyl_element(t, sp['edges_eV'], dens) for t in terms],
                               budget, seed)
    chk = C.inject_source_check(out / 'settings.xml', terms, sp['edges_eV'], sp['probabilities'],
                                budget, seed, 'cylindrical')
    _require(chk['pass'], f'E4-B1 fails: {json.dumps(chk["values"])[:1500]}')
    tallies = C.inject_ce_tallies('MSRE', DC_SOURCE_MESH, m)
    _, tobj = build_eigen_tallies({'meshes': meshes, 'tallies': tallies})
    tobj.export_to_xml(str(out / 'tallies.xml'))
    spec = {'kind': KIND_INJ_SPEC, 'task': C.E4B_TASK, 'phase': C.E4B_PHASE,
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'budget_name': 'injection',
            'budget': budget, 'of_record': None, 'label': args.label,
            'settings': {'run_mode': 'fixed source', 'energy_mode': ENERGY_MODE,
                         'particles': budget['particles'], 'batches': budget['batches'],
                         'seed': seed, 'create_fission_neutrons': False, 'time': 0.0,
                         'angle': 'isotropic'},
            'settings_record': st_rec,
            'inject': C.inject_block(spec_in, spec_path, spec_sha, group, part, rerun, seed, terms,
                                     chk),
            'delayed_families': N_FAMILIES, 'meshes': meshes, 'tallies': tallies,
            'mesh_bin_order': CYL_FLAT_INDEX, 'score_semantics': C.SCORE_SEMANTICS,
            'deck_dir': str(deck.resolve()), 'deck_sha256': P.deck_sha256(deck),
            'deck_sha256_definition': B.DECK_SHA_DEFINITION,
            'deck': {k: dr[k] for k in ('path', 'files', 'sha256_equal_pins')},
            'build_name': build, 'expected_build': got, 'build_record': pins['build_record'],
            'build_source': pins.get('source'),
            'cross_sections_expected_sha256': C.XS_SHA256, 'threads_expected': RUN_THREADS}
    spec['tally_memory'] = C.tally_layout({'meshes': meshes, 'tallies': tallies})
    spec.update({'inputs_sha256': {n: P.sha256(out / n) for n in P.RUN_INPUTS},
                 'generated': P.now(), 'host': platform.node(), 'tool': _tool_record_p2()})
    spec.update(c3_spec_entry())
    _write_json(out / DC_SPEC_JSON, spec)
    print(json.dumps({'run_dir': str(out), 'group': group, 'seed': seed, 'part': part,
                      'rerun': rerun, 'n_terms': len(terms),
                      'settings_bytes': st_rec['size_bytes'], 'E4-B1': chk['pass']}))
    return 0


def cmd_inject_run(args) -> int:
    """`delayed-columns run` on an injection run directory (its own spec and run-record kinds)."""
    return cmd_dc_run(args, KIND_INJ_SPEC, C.E4B_PHASE, KIND_INJ_RUN, C.E4B_TASK)


def cmd_inject_export(args) -> int:
    """A finished MSRE injection run -> tools/tfm_c.py's common injection export (the build of
    record of its spec, the cross sections, seed and budget, the CE energy mode, the opt-in
    attribute on, the two statepoint readers; the identities of tfm_c.inject_export_arrays)."""
    run_dir, out = Path(args.run_dir).resolve(), Path(args.out_dir)
    P.refuse_existing(out, (C.CE_INJ_NPZ, C.MANIFEST))
    info, spec, run, sp_path, sp_sha = _load_dc_run(run_dir, KIND_INJ_SPEC, C.E4B_PHASE,
                                                    KIND_INJ_RUN)
    inj = spec.get('inject')
    _require(inj is not None and inj.get('phase') == C.E4B_PHASE,
             f'{run_dir} is not an E4b injection run')
    meta, raw, reader, coverage = read_statepoint_cyl(sp_path, spec)
    binary = info['openmc_binary']
    name, want = spec_build(spec)
    _require(C.binary_values(binary) == want, f'the run binary {C.binary_values(binary)} is not '
             f'the build of record {name!r} of its spec')
    bor = (run.get('prerun_check') or {}).get('build_of_record') or {}
    _require(bor.get('name') == name and bor.get('equal') is True,
             f'the run record\'s pre-run check {bor} is not on the build {name!r} of its spec')
    _require(binary['version'] == meta['openmc_version'],
             f'run binary {binary["version"]} differs from the statepoint {meta["openmc_version"]}')
    _require((info.get('cross_sections') or {}).get('sha256') == C.XS_SHA256,
             'the run cross sections are not the library of record')
    st = spec['settings']
    _require(meta['run_mode'] == 'fixed source', f'statepoint run mode {meta["run_mode"]!r}')
    _require(meta['seed'] == st['seed'], 'statepoint seed differs from the spec')
    for k in ('particles', 'batches'):
        _require(meta['n_' + k] == st[k], f'statepoint n_{k} differs from the spec')
    _require(meta['energy_mode'] == ENERGY_MODE, f'energy mode {meta["energy_mode"]!r}')
    opt = C.statepoint_opt_in(sp_path)
    _require(opt is not None and opt['on'],
             f'{sp_path}: statepoint attribute secondary_birth_inheritance {opt!r} missing or off')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    mkey = inj['mesh_key']
    hist = int(meta['n_particles']) * int(meta['n_realizations'])
    arrays, ident = C.inject_export_arrays(raw, spec['tallies'], inj,
                                           int(spec['meshes'][mkey]['n_bins']), hist)
    nec = run.get('site') == 'necluster'
    base = {'reactor': 'MSRE', 'mesh_key': mkey, 'mesh': spec['meshes'][mkey],
            'mesh_bin_order': CYL_FLAT_INDEX,
            'inject': {k: v for k, v in inj.items() if k not in ('terms', 'source_check')},
            'n_terms': inj['n_terms'], 'source_check_pass': inj['source_check']['pass'],
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'statepoint_opt_in_attribute': opt,
            'statepoint_reader_cross_check': reader, 'bank_coverage': coverage,
            'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / B.RUN_INFO), 'sha256': P.sha256(run_dir / B.RUN_INFO)},
            'run_record': {'path': str(run_dir / DC_RUN_JSON),
                           'sha256': P.sha256(run_dir / DC_RUN_JSON), 'site': run.get('site'),
                           'site_label': run.get('site_label'),
                           'worker_index': run.get('worker_index'), 'tree': run.get('tree')},
            'spec': {'path': str(run_dir / DC_SPEC_JSON), 'sha256': P.sha256(run_dir / DC_SPEC_JSON)},
            'run_inputs_sha256': info['inputs_sha256'], 'openmc_run_binary': binary,
            'build_name': name, 'cross_sections': info['cross_sections'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_wall_time_s': info.get('wall_time_s'),
            'histories_per_s_wall': info.get('histories_per_s_wall'),
            'peak_rss_children_bytes': info.get('peak_rss_children_bytes'),
            'deck_sha256': spec['deck_sha256'], 'histories': hist,
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_realizations', 'seed')},
            **c3_spec_entry()}
    C.inject_write_export(out, arrays, ident, base,
                          text_filter=(lambda t: _scrub_identity_text(t)[0]) if nec else None)
    print(json.dumps({'export': _shown_path(out, necluster=nec), 'identities': ident},
                     indent=1))
    return 0


def _inject_parsers(sub, deck_default) -> None:
    ip = sub.add_parser('inject', help='E4b: energy-resolved injection runs on deck c3: generate | '
                        'run | export', description='Injection runs of card TASK-20261207-02 E4b '
                        '(a thin wrapper on the delayed-columns machinery): the group-g B-10 '
                        'absorption of an E4a i3 eigen export (tools/tfm_c.py inject-spec) as a '
                        'fixed-source run on deck c3 with birth inheritance on; the export is '
                        "tools/tfm_c.py's common injection export, read by tfm_c.py "
                        'inject-assemble.')
    isub = ip.add_subparsers(dest='icmd', required=True)
    g = isub.add_parser('generate', help='an injection run directory (owl)',
                        description='Write a fixed-source run directory: deck c3 geometry and '
                        "materials as byte copies; settings = the deck's with run_mode fixed "
                        'source, particles, batches, seed, create_fission_neutrons false, '
                        'source_rejection_fraction 1e-5, inactive and the deck source removed, '
                        'one IndependentSource per (C2 bin, material) term of the group '
                        '(CylindricalIndependent over the bin, material constraint with resample, '
                        "strength = the term's share of the group absorber rate, isotropic, "
                        'energy Tabular histogram over the 50 equal-lethargy bins of the group, '
                        't = 0) and the opt-in line; tallies on C2 (collision): [MeshBorn, Mesh, '
                        'LifetimeMoment(2)] x [nu-fission, prompt-nu-fission, absorption], '
                        '[MeshBorn, Mesh, DelayedGroup, LifetimeMoment(2)] x delayed-nu-fission, '
                        '[MeshBorn] x nu-fission, global nu-fission and (n,2n), (n,3n), (n,4n). '
                        'E4-B1 is checked on the written settings.xml (refused when it fails). '
                        'The seed must be R-7\'s (tools/tfm_c.py inject_seed): 75000 + 10 s + g for '
                        'part 0 of a first run with s <= 99, else 10^9 + 10^8 + rerun 10^7 + part '
                        '10^5 + 10 s + g. Exit 0, or 2 on any error.')
    g.add_argument('--inject-spec', required=True, metavar='FILE=SHA256',
                   help='the MSRE injection spec (tools/tfm_c.py inject-spec) and its sha256')
    g.add_argument('--inject-group', type=int, required=True,
                   help='the group g (0 the highest energy)')
    g.add_argument('--inject-part', type=int, default=0, help='split part i (default 0)')
    g.add_argument('--inject-rerun', action='store_true', default=False,
                   help='a rerun at a new budget (R-7\'s extended seed range)')
    g.add_argument('--seed', type=int, required=True, help="R-7's seed of the sub-run")
    g.add_argument('--particles', type=int, required=True)
    g.add_argument('--batches', type=int, required=True)
    g.add_argument('--deck', default=str(C3_DIR), help='deck c3 (default %(default)s; by sha256)')
    g.add_argument('--build', choices=tuple(NAMED_BUILDS), default=C.NECLUSTER_BUILD_NAME,
                   help='the named build (default %(default)s, the only one deck c3 runs on)')
    g.add_argument('--build-record', default=None, help='not used by the necluster build')
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--label', help='free label recorded in the spec')
    r = isub.add_parser('run', help='delayed-columns run on an injection run directory (a worker)',
                        description='Run OpenMC in an injection run directory exactly as '
                        'delayed-columns run does (the spec\'s named build, cross sections, 12 '
                        'threads, runtime libraries, the site\'s preflight, the data files, '
                        'tools/tfm_b.py run; the optional cap gate). Exit 0 run done; 2 any '
                        'error; 3 the preflight not clear or the cap gate.')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (full path)')
    _site_args(r, local=False)
    r.add_argument('--cap-s', type=float, help='the cap, seconds (with --project-from)')
    r.add_argument('--prior-wall-s', type=float, default=0.0,
                   help='worker time counted before this run, seconds')
    r.add_argument('--project-from', help='an earlier run directory (its log rates project this '
                   'run)')
    r.add_argument('--preflight-wait-s', type=float, default=CLUSTER_PREFLIGHT['wait_s'],
                   help='seconds to wait for a clear preflight (default %(default)s)')
    e = isub.add_parser('export', help='statepoint -> tfm_c_ce_injection.npz + manifest',
                        description="Export a finished injection run whose binary is its spec's "
                        'named build into tools/tfm_c.py\'s common injection export: the C2 '
                        'arrays per source neutron of the run (inj_*), the source share, born '
                        'histories and site rates per bin, and the manifest (last) with the '
                        'identities (column vs the sum over destinations of M0, global vs the '
                        'sum of the column, nu = prompt + delayed per moment, zero born columns '
                        'outside the source bins). Exit 0; 2 on any error, a failed identity '
                        'included.')
    e.add_argument('--run-dir', required=True)
    e.add_argument('--out-dir', required=True, help='fresh export directory')


def _site_args(p, *, local: bool) -> None:
    sites = SITES + (('local',) if local else ())
    p.add_argument('--site', choices=sites, required=True,
                   help='necluster (needs --worker-index and --env-record; the identity scrub)'
                   + (', tnas' if 'tnas' in sites else '')
                   + (' or local (owl and tests; not of record)' if local else ''))
    p.add_argument('--worker-index', type=int, help="necluster: the worker index K in the site "
                   "config's order (host label 'necluster worker K')")
    p.add_argument('--env-record', help="necluster: the worker's env probe of this attempt "
                   '(scripts/necluster_env_probe.py output, measured on this host)')
    p.add_argument('--site-config-sha256', help='necluster: sha256 of the user-local site config '
                   '(recorded)')
    p.add_argument('--packed', action='store_true', default=False,
                   help='necluster only (TASK-20261124-01 P1, owner 2026-11-24 "Pack 2 runs per '
                   'worker"; opt-in): the command runs in a packed gateway job (ssh_client submit '
                   '--slots 2 --budget 12 --eligible-indices K); needs NOISEDT_GW_SLOT 0 or 1 and the '
                   "gateway job's meta.json naming --worker-index (else exit 2); the run preflight "
                   'allows load <= 44.0 and 1 other openmc process, the cap gate multiplies its '
                   f'projection by {PACK_PROJECTION_FACTOR}, the site record adds slot, packed and '
                   'openmc_processes_at_start; 12 threads as always')
    p.add_argument('--tree-commit', help='the commit whose git archive runs (recorded; required '
                   'for a necluster run)')
    p.add_argument('--tree-archive-sha256', help='sha256 of that archive (recorded; required for '
                   'a necluster run)')


def _dc_parsers(sub, deck_default) -> None:
    dc = sub.add_parser('delayed-columns', help='P7a: delayed-born columns from uniform-in-fuel '
                        'fixed-source runs: banks | generate | run | export | merge | compare',
                        description='The delayed-column kernels of card TASK-20261012-04 P7a '
                        '(P7 addendum 2026-10-22): fixed-source runs on deck c2 whose t = 0 '
                        'source is uniform in the salt of every fueled C2 bin, with the energies '
                        'of the delayed-born sites of the five P3 final banks, on the cluster '
                        'build of record; the kernel (producer TFM-MSRE P7 ce delayed-column '
                        'kernel) and its checks DC1-DC6a.')
    dsub = dc.add_subparsers(dest='dcmd', required=True)
    b = dsub.add_parser('banks', help='BK1-BK3: the delayed-born sites of the P3 final banks (a '
                        'worker)', description='Read each P3 final bank in place (h5py, read '
                        'only; never moved, rewritten or deleted) after its sha256 equals the pin '
                        "from owl's run record; require source_present 1, the "
                        'secondary_birth_inheritance attribute 1 and 1e5 sites; write '
                        'bank_energies.npz (per seed and pooled in seed order: E, wgt, '
                        'delayed_group of the sites with delayed_group >= 1) and '
                        'bank_energies.json last (counts per seed and family, the pooled count, '
                        'the five sha256, BK3). Of record with --site necluster, seeds 1-5 and '
                        'the pins of record. Exit 0; 1 when BK3 fails (fewer than 2000 pooled '
                        'delayed-born sites; record written); 2 on a pin mismatch, a missing '
                        'file or any other error.')
    b.add_argument('--bank', nargs=3, action='append', required=True,
                   metavar=('SEED', 'STATEPOINT', 'SHA256'),
                   help='a P3 final bank: its seed, state point and sha256 pin (repeat per seed)')
    b.add_argument('--out-dir', required=True, help='fresh output directory')
    _site_args(b, local=True)
    g = dsub.add_parser('generate', help='a delayed-column run directory (owl)',
                        description='Write a fixed-source run directory: deck c2 geometry and '
                        'materials as byte copies; settings = the deck\'s with run_mode fixed '
                        'source, particles, batches, seed, create_fission_neutrons false, '
                        'source_rejection_fraction 1e-5 (Q31), inactive and the deck source '
                        'removed, one IndependentSource per fueled C2 bin in material 11 and per '
                        'basket bin in material 32 (CylindricalIndependent: r PowerLaw n = 1 on '
                        'the ring, phi Uniform(0, 2 pi), z Uniform on the layer; strength 1/298 '
                        'per bin split V11 : phi_32 V32; resample; isotropic; energy Discrete '
                        'over the pooled bank energies, p = w / sum w; t = 0) and the opt-in '
                        'line; tallies per mesh C2, C1 (collision estimator): [MeshBorn, Mesh] x '
                        '[nu-fission, prompt-nu-fission, absorption], [MeshBorn, Mesh, '
                        'DelayedGroup] x delayed-nu-fission, both with LifetimeMoment(2), '
                        '[MeshBorn] x nu-fission, and the global nu-fission. SC1 is checked on '
                        'the written settings.xml (refused when it fails) and SC2 recorded. '
                        'Budgets: production 1e5 x 100 (seeds 801, 802), smoke 1e4 x 10 (seed '
                        '899, not of record), rerun (DC3: seed s + 10, the failing bins only, '
                        'ceil(4 x 1e5 x |F| / 298) x 100). Exit 0, or 2 on any error.')
    g.add_argument('--budget', choices=('production', 'smoke', 'rerun'), required=True)
    g.add_argument('--seed', type=int, required=True)
    g.add_argument('--rerun-of', type=int, help='rerun: the original seed s (the run is s + 10)')
    g.add_argument('--rerun-bins', help='rerun: the failing C2 bins, comma separated')
    g.add_argument('--banks', required=True, help='the bank record directory (bank_energies.*)')
    g.add_argument('--banks-sha256', required=True, help='sha256 of its bank_energies.json')
    g.add_argument('--deck', default=str(deck_default), help='deck of record c2 (default '
                   '%(default)s) or c3 (reactors/MSRE-OpenMC_c3, P12a; by sha256)')
    g.add_argument('--volumes', default=str(VOLUME_DIR), help='the P1 volume record of record '
                   '(sha256 pinned; default %(default)s)')
    g.add_argument('--build', choices=tuple(NAMED_BUILDS), default=C.NECLUSTER_BUILD_NAME,
                   help='the named build (default %(default)s, the build of record from P3 on; '
                   'p7b2 takes --build-record)')
    g.add_argument('--build-record', default=None, help='p7b2: the P7b2 build record')
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--label', help='free label recorded in the spec')
    for k in ('particles', 'batches'):
        g.add_argument(f'--{k}', type=int, help=f'override {k} (not of record)')
    r = dsub.add_parser('run', help='pins, runtime libraries, cap gate, preflight, tools/tfm_b.py '
                        'run (a worker)', description='Run OpenMC in a delayed-column run '
                        'directory as eigen run does (the spec\'s named build, cross sections '
                        '2789cb61..., 12 threads, runtime libraries, the site\'s preflight, the '
                        'data files, tools/tfm_b.py run) with the CP2 cap gate: --cap-s C '
                        '--prior-wall-s W --project-from SMOKE (projection = histories / the '
                        "smoke's active rate + its initialization time). Exit 0 run done; 2 any "
                        'error; 3 the preflight not clear or the cap gate (refused-<UTC>.json).')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (full path)')
    _site_args(r, local=False)
    r.add_argument('--cap-s', type=float, help='CP2: the cap C, seconds (with --project-from)')
    r.add_argument('--prior-wall-s', type=float, default=0.0,
                   help='worker time of the phase counted before this run, seconds (CP2: 0)')
    r.add_argument('--project-from', help='the smoke run directory (its log rates project this '
                   'run)')
    r.add_argument('--preflight-wait-s', type=float, default=CLUSTER_PREFLIGHT['wait_s'],
                   help='seconds to wait for a clear preflight (default %(default)s)')
    e = dsub.add_parser('export', help='statepoint -> tfm_msre_delayed_columns.npz + manifest',
                        description='Export a finished delayed-column run whose binary is its '
                        "spec's named build: per mesh C2, C1 the per-source-neutron means and "
                        'sds of every tally (npz prefix M_), the source share, histories, mask '
                        'and column relative error per born bin, the volume vectors; the '
                        'manifest (last) with the source table and its sha256, the bank record, '
                        'source_rejection_fraction, the build, the opt-in attribute and the run '
                        'record\'s pins, and DC1-DC4 (DC3 with its failing set F). Exit 0; 1 '
                        'when DC1, DC2 or DC4 fails (written); 2 on any error.')
    e.add_argument('--run-dir', required=True)
    e.add_argument('--out-dir', required=True, help='fresh export directory')
    e.add_argument('--volumes', default=str(VOLUME_DIR), help='the P1 volume record of record '
                   '(default %(default)s)')
    m = dsub.add_parser('merge', help="DC3: the merged kernel seed<s>m", description='Merge a '
                        'kernel with its DC3 rerun (seed s + 10 over its failing set F): the '
                        'born slices of F from the rerun rescaled by s_orig/s_rerun, the rest '
                        'from the original; DC1-DC4 again. Exit 0 every DC passes; 1 one fails '
                        '(written; a C2 bin still above 3 % stops for the owner); 2 any error.')
    m.add_argument('--original', required=True, help='the kernel of seed s')
    m.add_argument('--rerun', required=True, help='the kernel of seed s + 10')
    m.add_argument('--out-dir', required=True, help='fresh export directory (seed<s>m)')
    m.add_argument('--volumes', default=str(VOLUME_DIR), help='the P1 volume record of record '
                   '(default %(default)s)')
    c = dsub.add_parser('compare', help='DC6a: eigen against fixed-source delayed-born columns '
                        '(owl)', description='DC6a (reported): on the fueled C2 bins with H_b >= '
                        '200 eigen delayed-born histories, r_b = P_P7[b] / P_eig[b] - 1 (P_eig '
                        'per delayed-born birth, the ratio of sums over the five P3 exports '
                        '(owner amendment 2026-10-22); P_P7 the mean over the kernels of column '
                        'total / source share); median, 95th percentile of |r_b|, mean, '
                        'inverse-variance mean, count and per bin with both ses; the '
                        'preregistered form (eigen denominator sum_M x births) beside it as '
                        "'original' -> dc6a.json + manifest. Exit 0, or 2 on any error.")
    c.add_argument('--kernels', nargs='+', required=True, help='the delayed-column kernels of '
                   'record (merged where DC3 applied)')
    c.add_argument('--exports', nargs='+', required=True, help='the five P3 exports')
    c.add_argument('--out-dir', required=True, help='fresh output directory')
    for p in (b, g, r, e, m):            # P11a: a salt-variant deck only through its record
        _deck_record_arg(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='tfm_msre.py', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n\n', 1)[1])
    sub = ap.add_subparsers(dest='cmd', required=True)
    deck_default = ROOT / 'reactors' / 'MSRE-OpenMC_c2'
    it = sub.add_parser('intake', help='I1-I3: provenance, nuclear data, geometry (owl)',
                        description='I1-I3 of card TASK-20261012-04 P1 on the deck of record c2 '
                                    '(no transport). Exit 0 all pass, 1 a criterion fails (I2 '
                                    'and the I3 salt check are stops), 2 any error.')
    it.add_argument('--deck', default=str(deck_default), help='deck of record c2 (default '
                    '%(default)s) or c3 (reactors/MSRE-OpenMC_c3: I1 on c3, c0, c1, c2, the '
                    'recipe and the deck commit; I2 on c3; I3 with the c3 salt check)')
    it.add_argument('--c0', default=str(ROOT / 'reactors' / 'MSRE-OpenMC_c0'),
                    help='the parent deck c0 (default %(default)s)')
    it.add_argument('--c1', default=str(ROOT / 'reactors' / 'MSRE-OpenMC_c1'),
                    help='the design-value variant c1 (default %(default)s)')
    it.add_argument('--p0-dir', default=str(P0_DIR), help="P0's c2 records (default "
                    '%(default)s)')
    it.add_argument('--c2', default=str(deck_default), help='deck c2, the reference of deck c3 '
                    '(P12a: --deck reactors/MSRE-OpenMC_c3; default %(default)s)')
    it.add_argument('--variant-record', default=str(C3_VARIANT_RECORD),
                    help="deck c3: the c2-sa variant record, c3's recipe (sha256 pinned; default "
                    '%(default)s)')
    it.add_argument('--xs-of-record', help='override the library-of-record index path '
                    f'(default {XS_OF_RECORD}; its sha256 must be the pin)')
    it.add_argument('--out-dir', required=True, help='fresh output directory')
    vo = sub.add_parser('volumes', help='I4: salt volumes per bin of C1, C2 (exact: method E '
                        'and H-X on owl; rays: p1-r1 history on tnas)',
                        description='I4 of card TASK-20261012-04 P1. --method exact (default, '
                                    'addendum 2026-10-14): method E for the core layers and H-X '
                                    'for the heads, owl, no OpenMC run; exit 0 every check '
                                    'passes, 1 the precondition (P) or a check fails (record '
                                    'written), 2 any error. --method rays: material volumes of '
                                    'C2, C1 and the envelope mesh E at N and 4N rays by '
                                    'openmc.lib (the .venv library; needs OMP_NUM_THREADS; the '
                                    'p1-r1 history); exit 0 checks (a)-(c) pass, 1 (a) fails or '
                                    '(b)/(c) fail after the 16N rerun, 2 any error or a pin '
                                    'refusal (deck, cross sections), 3 the preflight not clear '
                                    '(not started).')
    vo.add_argument('--deck', default=str(deck_default), help='deck of record c2 (default '
                    '%(default)s)')
    vo.add_argument('--out-dir', required=True, help='fresh output directory')
    vo.add_argument('--rays', type=int, default=RAYS_N, help='rays: N (default %(default)s; '
                    'a ray-traced record is history, of_record false at any N)')
    vo.add_argument('--meshes', default='C2,C1,E', help='meshes (C1 and C2 required; default '
                    '%(default)s)')
    vo.add_argument('--cross-sections', help='cross_sections.xml (default '
                    '$OPENMC_CROSS_SECTIONS; sha256 must be the pin)')
    vo.add_argument('--no-rerun', action='store_true', help='no 16N rerun on a (b)/(c) failure')
    vo.add_argument('--preflight-wait-s', type=float, default=PREFLIGHT['wait_s'],
                    help='seconds to wait for the load to drop (default %(default)s)')
    vo.add_argument('--skip-preflight', action='store_true', help='no preflight (not of record)')
    vo.add_argument('--method', choices=('exact', 'rays'), default='exact',
                    help='exact (default; card addendum 2026-10-14): method E for the core layers '
                    'and H-X for the heads, owl, no OpenMC run; rays: the p1-r1 openmc.lib ray '
                    'tracing (history)')
    vo.add_argument('--order', type=int, default=GAUSS_N, help='exact: stated Gauss order per '
                    'interval n (values of record at 2n; default %(default)s)')
    vo.add_argument('--intake', default=str(ROOT / '00runs' / 'tfm_msre' / '2026-10-14' / 'p1-r1'
                                            / 'intake'), help='exact: the intake of record '
                    '(sha256 pinned; default %(default)s)')
    vo.add_argument('--p1r1-volumes', default=str(ROOT / '00runs' / 'tfm_msre' / '2026-10-14'
                                                  / 'p1-r1' / 'volumes'),
                    help='exact: the p1-r1 ray-traced record (pinned; the (T), (h3), (R) '
                    'comparisons; default %(default)s)')
    bl = sub.add_parser('baseline', help='I5/I6 eigenvalue baselines: generate | run | record',
                        description='I5 (eigenvalue with IFP) and I6 (prompt-only) baselines and '
                                    'their record (I1 after, I5-I7).')
    bsub = bl.add_subparsers(dest='bcmd', required=True)
    g = bsub.add_parser('generate', help='an I5 or I6 run directory',
                        description='Write an I5 (seed 1, 200000 x 250, 50 inactive) or I6 '
                                    '(create_delayed_neutrons false, seed 2, 200000 x 150, 50 '
                                    'inactive) run directory. Overrides of the budget make the '
                                    'run not of record. Exit 0, or 2 on any error.')
    g.add_argument('--kind', choices=('i5', 'i6'), required=True)
    g.add_argument('--deck', default=str(deck_default), help='deck of record c2 (default '
                   '%(default)s) or c3 (reactors/MSRE-OpenMC_c3, P12a; by sha256)')
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--build-record', default=str(BUILD_RECORD), help='the P7b2 build record '
                   '(default %(default)s; sha256 must be the pin)')
    for k in ('particles', 'batches', 'inactive', 'seed'):
        g.add_argument(f'--{k}', type=int, help=f'override {k} (not of record)')
    r = bsub.add_parser('run', help='preflight, pins, tools/tfm_b.py run, peak RSS (tnas)',
                        description='Run OpenMC in a baseline run directory: the pre-run check '
                                    '(executable, libopenmc, printed commit, cross sections, '
                                    'OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 12), for I6 the '
                                    'I5 stops and the projection gate, the preflight, then '
                                    'tools/tfm_b.py run. Exit 0 run done; 2 any error, a failed '
                                    'run, or a failed pre-run check (the pins, cross sections, or '
                                    'threads); 3 the preflight not clear or, for I6, an I5 stop '
                                    'or the projection gate.')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable (full path)')
    r.add_argument('--gate-i5', help='I6: the I5 run directory (its stops and rates); deck c3: '
                   "the c3 I5 readings (Sa's salt-baseline, sha256 pinned; its stops)")
    r.add_argument('--rates-from', default=None, help='deck c3 I6: the tnas run directory whose '
                   f'log rates project the I6 (default {C3_I6_RATES_DIR}, c2\'s P1 I6)')
    r.add_argument('--prior-run-records', nargs='*', help="I6: earlier P1 tnas run records "
                   '(volume_record.json, run_info.json) whose wall times count')
    r.add_argument('--prior-wall-extra-s', type=float, default=0.0,
                   help='I6: other P1 tnas wall time (e.g. smoke runs), seconds')
    r.add_argument('--cap-s', type=float, default=None,
                   help=f'I6: the tnas cap, seconds (default: deck c2 {OWNER_CAP_S} = 5 h, P1, '
                   'owner 2026-10-14, the card\'s original 4 h is 14400; deck c3 '
                   f'{C3_TNAS_CAP_S} = 2 h, P12, Q67)')
    r.add_argument('--preflight-wait-s', type=float, default=PREFLIGHT['wait_s'])
    rc = bsub.add_parser('record', help='I1 (after), I5 (i)-(iv), I6, I7 -> baseline_record.json',
                         description='The baseline record. Exit 0 every criterion passes, 1 a '
                                     'criterion fails or a stop fires, 2 any error.')
    rc.add_argument('--intake', required=True, help='the intake output directory')
    rc.add_argument('--i5', help='the I5 run directory (deck c2; required there)')
    rc.add_argument('--i5-readings', default=None, help="deck c3: its I5, Sa's salt-baseline "
                    f'readings (sha256 pinned; default {C3_I5_DIR})')
    rc.add_argument('--i6', help='the I6 run directory')
    rc.add_argument('--volumes', help='the volume record directory (cost record)')
    rc.add_argument('--build-record', default=str(BUILD_RECORD))
    rc.add_argument('--extra-wall-s', type=float, default=0.0,
                    help='other P1 tnas wall time (smoke runs), seconds')
    rc.add_argument('--cap-s', type=float, default=None,
                    help=f'tnas cap of the phase, seconds (default: deck c2 {OWNER_CAP_S} = 5 h, '
                    'owner 2026-10-14, the card\'s original 4 h is 14400; deck c3 '
                    f'{C3_TNAS_CAP_S} = 2 h, Q67)')
    rc.add_argument('--out-dir', required=True, help='fresh output directory')
    ei = sub.add_parser('eigen', help='P2/P3a: the eigenvalue TFM run: generate | run | export | '
                        'analyze', description='The MSRE eigenvalue TFM tool (card '
                        'TASK-20261012-04 P2, P3a): run directories with the MG campaign tally '
                        'set on the cylindrical meshes C2 and C1, the OpenMC run on a named build '
                        '(p7b2: the P7b2 build of record; necluster: the cluster worker build, '
                        'from P3 on) at a site (tnas or necluster), the export (producer '
                        'TFM-MSRE P2 ce eigenvalue export) and the analysis with the P3 gates, '
                        'XB1/XB2 and the gate record msre_gates_v1.')
    esub = ei.add_subparsers(dest='ecmd', required=True)
    eg = esub.add_parser('generate', help='an eigen run directory (owl)',
                         description='Write an eigen run directory: deck c2 geometry and '
                                     'materials as byte copies; settings = the deck\'s + '
                                     'particles, batches, inactive, seed, ifp_n_generation 10, '
                                     'the entropy mesh D3 and the opt-in line; tallies: full '
                                     '(per mesh C2, C1: M_nu_mom, M_del_mom, M_nu_tl, M_abs, '
                                     'M_inv, M_bt_nu, M_bt_del, M_bt_abs; global decay, '
                                     'collision nu-fission, ifp, ifp_dg), ifp (ifp and ifp_dg '
                                     'only: the R2 neutrality reference) or baseline (ifp and '
                                     'decay only: the salt-baseline budget). Budgets: pilot 1e5 x 30 '
                                     '(10 inactive; seeds 901, 902; of record on --build p7b2 '
                                     'only), production 1e5 x 150 (50 inactive; seeds 1-5) and '
                                     'neutrality 2e4 x 20 (10 inactive; seed 1), both of record '
                                     'on --build necluster only (owner, 2026-10-18), and '
                                     'salt-baseline 2e5 x 250 (50 inactive; seed 1; --tallies '
                                     'baseline, --build necluster; P11a: a salt-variant deck '
                                     'through --deck-record only, never of record) and '
                                     'production-h (TASK-20261121-03 P1b: = production, seeds '
                                     '1-20, of record with --tallies full-bt, --build necluster '
                                     'only, run at --site necluster only), production-h-60 '
                                     '(TASK-20261127-01 P4: = production-h, seeds 21-60, deck '
                                     'c3 only; seeds 1-20 stay under production-h); --tallies '
                                     'full-bt '
                                     '(P1b) = full plus per mesh M_bt_mom [DelayedGroupBorn, '
                                     'MeshBorn, Mesh, LifetimeMoment(2)] x nu-fission, '
                                     'prompt-nu-fission and M_bt_del_mom [DelayedGroupBorn, '
                                     'MeshBorn, Mesh, DelayedGroup, LifetimeMoment(2)] x '
                                     'delayed-nu-fission (collision; ids base + 9, + 10). '
                                     'Overrides are not of record. The spec records build_name, '
                                     'expected_build (the three values) and build_record (null '
                                     'for necluster). Exit 0, or 2 on any error.')
    eg.add_argument('--budget', choices=tuple(ALL_EIGEN_BUDGETS), required=True,
                    help='pilot, production, neutrality, salt-baseline (P11a: a salt-variant '
                    'deck only, 2e5 x 250, 50 inactive, seed 1, --tallies baseline, --build '
                    'necluster; never of record), or production-h (TASK-20261121-03 P1b: 1e5 x '
                    '150, 50 inactive, seeds 1-20, --tallies full-bt, --build necluster only) '
                    'or production-h-60 (TASK-20261127-01 P4: production-h with seeds 21-60, deck '
                    'c3 only)')
    eg.add_argument('--seed', type=int, required=True)
    eg.add_argument('--tallies', choices=ALL_TALLY_SETS, default='full',
                    help='full (default), ifp (the neutrality reference run), baseline (IFP '
                    'and decay only: the P11 salt-baseline budget of a salt variant) or full-bt '
                    '(TASK-20261121-03 P1b: full plus the born-type-resolved production moments '
                    'on C2 and C1)')
    eg.add_argument('--deck', default=str(deck_default), help='deck of record c2 (default '
                    '%(default)s) or c3 (reactors/MSRE-OpenMC_c3, P12a; by sha256)')
    eg.add_argument('--out-dir', required=True, help='fresh run directory')
    eg.add_argument('--build', choices=tuple(NAMED_BUILDS), default=DEFAULT_BUILD,
                    help='the named build: p7b2 (default; the P7b2 build record, fact O1) or '
                    'necluster (tools/tfm_c.py NECLUSTER_BUILD, no build record; a '
                    '--build-record beside it is refused)')
    eg.add_argument('--build-record', default=None, help=f'p7b2: the P7b2 build record (default '
                    f'{BUILD_RECORD}; sha256 must be the pin); refused with --build necluster')
    eg.add_argument('--volumes', default=str(VOLUME_DIR), help='the P1 volume record of record '
                    '(sha256 pinned; default %(default)s)')
    eg.add_argument('--baseline-record', default=str(BASELINE_RECORD),
                    help='production: the P1 baseline record (I5 (iii) gives the inactive '
                    'batches; sha256 pinned; default %(default)s)')
    eg.add_argument('--label', help='free label recorded in the spec')
    for k in ('particles', 'batches', 'inactive'):
        eg.add_argument(f'--{k}', type=int, help=f'override {k} (not of record)')
    eg.add_argument('--inject-tallies', choices=('i3',), default=None,
                    help='TASK-20261207-02 E4a (opt-in): add the injection tallies on C2 (salt 11 '
                         'and baskets 32 B-10 rate and 150-bin spectrum, card E4 item 2, R-1, '
                         'R-2) to the records\' set (deck c3, --budget production-h, --tallies '
                         'full-bt); other inputs byte-identical to the base')
    eg.add_argument('--wd-deck-record', default=None, metavar='FILE=SHA256',
                    help='E4a (R-9, with --inject-tallies i3): the derivative set wd, the B-10 '
                         'nuclide-density derivative tallies, on the derived deck of this '
                         'inject-deck record (--deck is its deck/ directory; never of record)')
    eg.add_argument('--cross-sections', default=None,
                    help='E4a: the run library cross_sections.xml (default OPENMC_CROSS_SECTIONS; '
                         'sha256 must be the library of record), read for the B-10 table')
    er = esub.add_parser('run', help='pins, runtime libraries, preflight, tools/tfm_b.py run, '
                         'peak RSS (tnas or necluster)',
                         description='Run OpenMC in an eigen run directory at a site: the '
                                     "spec's named build (executable, libopenmc, printed commit "
                                     "equal to the spec's expected build and to the tool's pins "
                                     'of that name: p7b2 fact O1, necluster tools/tfm_c.py '
                                     'NECLUSTER_BUILD), the cross sections (2789cb61...), '
                                     'OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = 12, every shared '
                                     'library ldd resolves (path, sha256), an optional cap gate '
                                     "(the site's worker time so far + projection), the site's "
                                     'preflight (tnas: the P7c1 preflight; necluster: 1-minute '
                                     'load <= 32.0, no openmc process, CPU model AMD EPYC 7543P '
                                     '32-Core Processor, polled every 15 s), then tools/tfm_b.py '
                                     'run and the peak child RSS -> msre_eigen_run.json (host, '
                                     'site label, env record, runtime libraries, interpreter; '
                                     'necluster: no host name is recorded, every host field '
                                     'holds the worker label). '
                                     'Exit 0 run done; 2 any error, a failed run, or a pin '
                                     'refusal; 3 the preflight not clear or the cap gate '
                                     '(refused-<UTC>.json written).')
    er.add_argument('--run-dir', required=True)
    er.add_argument('--openmc-binary', required=True, help='OpenMC executable (full path)')
    er.add_argument('--site', choices=SITES, required=True,
                    help="tnas (the P7c1 preflight) or necluster (the cluster preflight; needs "
                    '--worker-index and --env-record)')
    er.add_argument('--worker-index', type=int, help='necluster: the worker index K in the site '
                    "config's order (host label 'necluster worker K')")
    er.add_argument('--env-record', help="necluster: the worker's env probe of this attempt "
                    '(scripts/necluster_env_probe.py output, measured on this host; recorded by '
                    'path and sha256)')
    er.add_argument('--site-config-sha256', help='necluster: sha256 of the user-local site '
                    'config that names the worker (recorded; the host is identified by it, the '
                    'worker label and the env record, never by its name)')
    er.add_argument('--packed', action='store_true', default=False,
                    help='necluster only (TASK-20261124-01 P1, owner 2026-11-24 "Pack 2 runs per '
                    'worker"; opt-in): run in a packed gateway job (ssh_client submit --slots 2 '
                    '--budget 12 --eligible-indices K); needs NOISEDT_GW_SLOT 0 or 1 and the gateway '
                    "job's meta.json naming --worker-index (else exit 2); preflight load <= 44.0 and 1 "
                    f'other openmc process, cap-gate projection x {PACK_PROJECTION_FACTOR}; site record '
                    'adds slot, packed, openmc_processes_at_start')
    er.add_argument('--cap-s', type=float, help='cap of the phase\'s worker time, seconds (card '
                    f'P2: {P2_CAP_S:g} on tnas); with --prior-wall-s and --project-from')
    er.add_argument('--prior-wall-s', type=float, default=0.0,
                    help="the site's worker time of the phase so far, seconds")
    er.add_argument('--project-from', help='an earlier eigen run directory whose log rates '
                    'project this run')
    er.add_argument('--preflight-wait-s', type=float, default=PREFLIGHT['wait_s'],
                    help='seconds to wait for a clear preflight, polled every 15 s (default '
                    '%(default)s)')
    ee = esub.add_parser('export', help='statepoint -> tfm_msre_matrices.npz/.h5 + manifest '
                         '(owl or the worker)', description='Export a finished eigen run (tally '
                         'set full) whose binary is its spec\'s named build: every array per '
                         'mesh with the npz prefix M_, the born-type derived arrays, the volume '
                         'vectors of the P1 volume record, the identities of card P2 E3 '
                         '(recorded), build_name, the build record (null for necluster), the '
                         "run's site, the opt-in and its statepoint attribute; manifest.json "
                         'last. Exit 0, or 2 on any error.')
    ee.add_argument('--run-dir', required=True)
    ee.add_argument('--out-dir', required=True, help='fresh export directory')
    ee.add_argument('--volumes', default=str(VOLUME_DIR), help='the P1 volume record of record '
                    '(default %(default)s)')
    ea = esub.add_parser('analyze', help='per-replica P3 parameters, the P3 gates, the gate '
                         'record (owl)', description='Analyze validated exports (python -m '
                         'msrnoise.tfm checks, replica set): per replica, mesh and grouping the '
                         'P3-convention parameters (tools/tfm_b_p3.resolved_mesh unchanged), '
                         'the WP5 k_p on C2, the gates R2 (with --neutrality; both runs on one '
                         'host), R3, R4, R5 (reported), R6 (with --baseline-record; reported, '
                         'both sides\' builds and sites), XB1 (with --baseline-record: the '
                         'replica-mean k against P1 I5, z <= 3) and XB2 (reported), R7 '
                         '(reported); every replica and both neutrality runs of one named build '
                         '(else exit 2); writes analysis/{analysis.json, analysis.md, gates.json} '
                         'and the gate record manifest.json (kind msre_gates_v1; build with its '
                         'name) last. Exit 0, or 2 on any error (gate outcomes are in the '
                         'record).')
    ea.add_argument('exports', nargs='+', help='export directories (one per seed)')
    ea.add_argument('--out-dir', required=True, help='fresh gate-record directory')
    ea.add_argument('--neutrality', nargs=2, metavar=('RUN_A', 'RUN_B'),
                    help='R2: the neutrality pair, (a) full tallies and (b) IFP tallies only; '
                    'or (TASK-20261121-03 N-M1) (a) full-bt and (b) full')
    ea.add_argument('--baseline-record', help='R6: the P1 baseline record (I6 k_p; sha256 '
                    f'pinned, e.g. {BASELINE_RECORD})')
    ea.add_argument('--build-record', default=None, help=f'p7b2 replicas: the P7b2 build record '
                    f'(default {BUILD_RECORD}); refused for necluster replicas')
    bc = esub.add_parser('bank-check', help='TASK-20261121-03 P1b: a rerun seed against the '
                         'reference (P3) run of that seed (the worker, where the statepoints '
                         'are)', description='Compare a finished eigen run (the rerun) with a '
                         'reference statepoint of the same seed, by default the P3 run of '
                         'record (sha256 pinned per seed 1-5; else --reference-sha256): final '
                         'source banks byte-equal (dtype and bytes); k_combined, IFP beta_eff '
                         'and Lambda_eff within 1e-12 relative (the P3 R2 rule); with '
                         '--reference-run-dir the geometry, materials and settings sha256 '
                         'equal; with --exports RERUN_EXPORT REFERENCE_EXPORT every reference '
                         'array: means within 1e-12 of their abs max, std arrays reported (card '
                         'TASK-20261121-03 P3 R-2; also P2 N-M1) -> bank_check.json, '
                         'manifest.json (last). Exit 0 every evaluated check passes, 1 one fails '
                         '(record written), 2 invalid input or a pin mismatch.')
    bc.add_argument('--run-dir', required=True, help='the rerun: a finished eigen run directory')
    bc.add_argument('--reference-statepoint', required=True,
                    help='the reference statepoint of the same seed (read only)')
    bc.add_argument('--reference-sha256', help='the reference pin (default: the P3 pin of the '
                    'seed)')
    bc.add_argument('--reference-run-dir', help='the reference run directory (its run_info.json '
                    'names the pin; inputs compared)')
    bc.add_argument('--exports', nargs=2, metavar=('RERUN_EXPORT', 'REFERENCE_EXPORT'),
                    help='the two eigen exports: every reference array compared')
    bc.add_argument('--out-dir', required=True, help='fresh output directory')
    for p in (eg, er, ee, ea):             # P11a: a salt-variant deck only through its record
        _deck_record_arg(p)
    ea.add_argument('--xb1-baseline', help='salt-variant replicas: the variant\'s salt-baseline '
                    'eigen run directory (budget salt-baseline, tallies baseline, of the same '
                    'variant record): XB1 and XB2 against it (card addendum 2026-11-20, B3); '
                    'with it --baseline-record is refused. Deck c3 (P12a): Sa\'s salt-baseline '
                    'run directory (its spec\'s deck sha256 must be c3\'s, Q66; its spec and run record '
                    'those the pinned readings name, the values the readings\', no statepoint '
                    'read); with it '
                    '--baseline-record takes the c3 baseline record (I6, naming that run)')
    ea.add_argument('--deck', default=None, help='optional (P12a): the deck the replicas must '
                    'be of (c2 or reactors/MSRE-OpenMC_c3, identified by sha256); default: the '
                    "exports' deck")
    ea.add_argument('--i5-readings', default=None, help="deck c3 (P12a): its I5, Sa's "
                    'salt-baseline readings (sha256 pinned; default '
                    f'{C3_I5_DIR}): the values of XB1 and XB2 (REV-129c9fb-03)')
    eg.add_argument('--i5-readings', default=None, help='deck c3 (P12a): its I5, the readings of '
                    "Sa's salt-baseline (sha256 pinned; default "
                    f'{C3_I5_DIR}); production and production-h take the inactive batches from '
                    'it')
    _dc_parsers(sub, deck_default)
    _inject_parsers(sub, deck_default)
    _tk_parsers(sub, deck_default)
    _salt_parsers(sub)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'intake':
            return cmd_intake(args)
        if args.cmd == 'volumes':
            return cmd_volumes_exact(args) if args.method == 'exact' else cmd_volumes(args)
        if args.cmd == 'eigen':
            return {'generate': cmd_eigen_generate, 'run': cmd_eigen_run,
                    'export': cmd_eigen_export, 'analyze': cmd_eigen_analyze,
                    'bank-check': cmd_eigen_bank_check}[args.ecmd](args)
        if args.cmd == 'delayed-columns':
            return {'banks': cmd_dc_banks, 'generate': cmd_dc_generate, 'run': cmd_dc_run,
                    'export': cmd_dc_export, 'merge': cmd_dc_merge,
                    'compare': cmd_dc_compare}[args.dcmd](args)
        if args.cmd == 'inject':          # TASK-20261207-02 E4b
            return {'generate': cmd_inject_generate, 'run': cmd_inject_run,
                    'export': cmd_inject_export}[args.icmd](args)
        if args.cmd == 'salt':
            return {'record': cmd_salt_record, 'baseline': cmd_salt_baseline,
                    'evaluate': cmd_salt_evaluate}[args.scmd](args)
        if args.cmd == 'time-kernels':
            return {'banks': cmd_tk_banks, 'generate': cmd_tk_generate, 'run': cmd_tk_run,
                    'export': cmd_tk_export, 'coverage': cmd_tk_coverage}[args.tkcmd](args)
        return {'generate': cmd_baseline_generate, 'run': cmd_baseline_run,
                'record': cmd_baseline_record}[args.bcmd](args)
    except Refused as exc:
        print(_shown_message(f'tfm_msre refused: {exc}', args), file=sys.stderr)
        return EXIT_REFUSED
    except Exception as exc:      # noqa: BLE001  (any failure exits 2)
        print(_shown_message(f'tfm_msre failed: {type(exc).__name__}: {exc}', args),
              file=sys.stderr)
        return 2


TOOL_SHA256 = P.sha256(__file__)

if __name__ == '__main__':
    sys.exit(main())
