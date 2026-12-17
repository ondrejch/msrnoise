"""openmc.mgxs import of a continuous-energy (CE) OpenMC run into labeled
multigroup diffusion-surrogate artifacts (msrnoise.surrogate) -- card
TASK-20261015-01, P2 (the import tool and the TRIGA pilot), amended by P3a
(card "P3 addendum (2026-10-17)": the D4' estimators, the split-aware cost
E7' and the check verdict; generate and run unchanged but for the --phase
label of their records) and by P3b (card "P3 addendum 2 (2026-10-18)": the
named builds p7b2 and necluster, the cluster preflight, E1 per build and
E7c's cluster reading) and by P4c1 (card "P4c addendum (2026-10-21)": the
plane-moment tally set, generate --plane-moments, plane/plane.npz and E10).

Plane moments (P4c1; generate --plane-moments, default off, so that a
flag-free generate writes P3's inputs byte for byte): three tallies after the
33 of P3 (their ids above the old ones), on the Z slices: the angular moments
'flux' and 'total' to spherical-harmonics order 2 (tracklength, cosine
'particle'), the P1 nu-scatter moment (analog, cosine 'scatter') and the
radial leakage (the current through the r = 90 cm vacuum cylinder, surface 1,
binned by the new mesh LZ, id 16, 1 cm wider). settings.xml is unchanged.
export writes plane/plane.npz (per structure the current-weighted D_J = 1 /
(3 Sigma_tr,J), Sigma_tr,J = (T_z - S1_z) / J_z, the Eddington factor f, the
transverse leakage Sigma_L = L / phi_TL, the unresolved mask and D_plane;
variants; per replica the raw moments) and check adds E10 (the tally
identities I1-I5) to the verdict of such exports only (PLANE_RULES).

Deck profiles (P6a; card "P6 addendum (2026-11-03)"; generate --deck, default
triga-v0, today's behavior byte for byte): msre-c2 is reactors/MSRE-OpenMC_c2/
(KNOWN_DECKS 'MSRE-OpenMC_c2', all three files pinned) with --plane-moments
required: the Z mesh (id 11) of 192 slices of 1.984375 cm between the axial
vacuum planes, in the box of the r = 156.21 cm vacuum cylinder; LZ (id 16) 1
cm wider; the radial leakage through surface 11; the MSRE entropy mesh (id
15); libraries Z, G0 and M (no XZ, A or R1); the sets carry
MSRE_APPROXIMATIONS. The spec, export.json, the provenance and check.json of
a non-default profile record 'deck_profile' (a default-profile record gains
no key); export and check read the profile from there and refuse mixed
profiles and a deck that is not the profile's. check of an msre-c2 export:
E2 on the MSRE pins, E3 on the three 'z' sets, E4 (a), (c), (d) (E4 (b) not
applicable), and the reported A5 values (msre_a5).

Profile msre-c3 (card TASK-20261201-01 R4b2a, D1-D9): reactors/MSRE-OpenMC_c3/
(KNOWN_DECKS 'MSRE-OpenMC_c3'), msre-c2's tables plus the cylindrical RZ mesh
(id 17; 18 rings, RZ_R_EDGES, the 192 Z slices; region iz * 18 + ir) and the
layout 'rz'. openmc.mgxs refuses a cylindrical mesh, so generate appends one
raw tally per Z-library tally and per plane 'moments' and 'P1 scatter' tally
with MeshFilter(RZ) (RZ_PREFIX; ids above every msre-c2 tally; spec 'rz');
export forms the RZ coefficients by openmc.mgxs's formulas with OpenMC tally
arithmetic (rz_layout_arrays), refuses a kept RZ cell without tracklength
flux (RZ-3), writes three 'rz' sets with the radial D4' D (D5's fallback) and
the axial D_z (D6: D_J,z from the RZ moments, interpolated Sigma_tr,J or
1/(3 sigma_t) where unresolved), rz/rz_plane.npz and export.json 'rz'; check
adds E4(b) (Z against the RZ ring sums) and E4(e) (the raw RZ arithmetic
against the Z library and plane.npz, E4E_TOL), E3 and E6 on the 'rz' sets.
Records of the phases R4b2a and R4b2b name TASK-20261201-01 (task_of).

Two run routes (run and export take --build):
  p7b2       the default, also with --build absent (bit for bit as in P3a):
             the P7b2 build of record (PINS) with its build record
             (sha256.prefix_bin, sha256.prefix_lib, branch_head), on tnas,
             behind the F4.2 preflight;
  necluster  the necluster worker build of record (NECLUSTER_PINS, copies of
             tools/tfm_c.py NECLUSTER_BUILD) with the cluster build record
             (sha256 pinned; executable_sha256, libopenmc_sha256 and
             commit_hash_printed equal the pins), on a cluster worker, behind
             the cluster preflight (1-minute load <= 32, no openmc, opensn,
             mpirun, make or cc1plus process of the running user).
  A build is never selected by fallback; a run record without 'build'
  (made before P3b) reads as p7b2. A necluster run records no host name
  (owner 2026-10-18): its mgxs_run.json, preflight polls and run_info.json
  carry the worker label (--host-label) as 'host', with the sha256 of the
  worker's env-probe record (--host-probe), the site config sha256 and
  host_match (platform.node() equals the probe record's host, checked on the
  worker at run time; False refuses the run). Nor a user name, home path or
  repository slug: its records give paths relative to the job directory
  (--job-dir, default the run directory's parent), the OpenMC prefix and the
  cross-section directory as cluster.prefix and cluster.xs_dir; run_info.json
  and run_stdout.log are rewritten so after the run, their raw bytes kept in
  <job>/raw_<run>/ (site_scrub; both sha256 in mgxs_run.json). Its console
  output (the failure message, the written path, an argparse error) is
  scrubbed the same way. An interrupted necluster run ends as a failed run
  (REV-e4c75fe-01; exit 2, no traceback): SIGTERM, which GNU timeout sends
  at its limit (exit 124), raises Terminated; on Terminated,
  KeyboardInterrupt or SystemExit the run writes a scrubbed
  refused-<UTC>.json before OpenMC starts, and after it kills OpenMC,
  scrubs run_info.json and run_stdout.log and writes mgxs_run.json with the
  error ('sigterm': when received, whether raised). SIGKILL (timeout
  --kill-after, exit 137) cannot be handled in the process: the run
  directory then keeps the raw run_stdout.log and no mgxs_run.json; scrub
  it on the worker before any sync, or hold it for the owner (P3 procedure
  note).

Subcommands:
  generate  eigenvalue run directory: the deck's geometry.xml and
            materials.xml copied byte for byte; settings.xml = the deck's
            plus particles, batches, inactive, seed, an entropy mesh (8 x 8 x 4
            over mesh A's box) and <secondary_birth_inheritance>false;
            tallies.xml from openmc.mgxs.Library objects (domains Z, XZ, G0,
            M; CASMO-8) plus flux and nu-fission by CASMO-8 group on the TFM
            meshes A and R1 (with --plane-moments also the plane-moment set);
            mgxs_spec.json written last (everything export needs to rebuild
            the libraries with the same tally ids; no pickles; with the flag
            also 'plane_moments')
  run       the pins of the named build (executable, libopenmc, printed
            commit, cross sections, build record), OMP_NUM_THREADS, the
            preflight of that build (p7b2: no Runner.Worker, 1-minute load
            < 2, no openmc process; necluster: the cluster rule above), then
            tools/tfm_b.py run; the peak child RSS -> mgxs_run.json (written
            last; it records build and build_label)
  export    state points of one or more replicas -> msrnoise.surrogate
            artifacts for CASMO-8, -4 and -2 and the layouts 'z' (truncated by
            the D5 rule) and 'xz', the replica mean of each coefficient, the
            global precursor collapse; the CE reference quantities
            (ce_reference.npz) and their replica standard errors
            (ce_reference_replica_se.npz), the per-replica raw arrays
            (replica_<seed>.npz), the variants (variants.npz: the openmc.mgxs
            scatter and D, the 'diffusion-coefficient' D in both estimators)
            and export.json; manifest.json last (every file below the export,
            the artifacts' own manifests included). Every replica must have
            run on the --build named (one build per export); a necluster
            export adds build and build_label to the provenance and to
            export.json, a p7b2 export adds no key (its bytes as in P3a); runs
            with plane moments also give plane/plane.npz and the export.json
            key plane_moments (an export without them gains no key)
  check     no transport, from an export: the verdict E1 (each replica's
            pins against the build its mgxs_run.json names), E2, E3, E4
            (E4(a) on both scatter forms), E6, E8, and E10 for an export with
            plane moments; reported only: E5 (B1 on
            both scatter forms and with the replica-spread se), E7 (the P2
            formula), E7' (split-aware, --budget n,N,I,A; for a necluster
            export also E7c, the cluster reading), and R4(a2), R4(b)', R7' of
            the P3 addendum with their reading bands -> check.json,
            manifest.json last

Estimators D4' (P3a; the 'z' and 'xz' layouts; G0 and M unchanged):
  * scatter[r, g', g] = R_an[r, g -> g'] / phi_TL[r, g], R_an the analog
    nu-scatter P0 rate of the 'nu-scatter matrix' MGXS, phi_TL the
    tracklength flux of the 'total' MGXS (the layout's flux);
  * D[r, g] = 1 / (3 (sigma_t - P1 / phi_TL)), sigma_t = total / phi_TL and
    P1 the analog P1 in-scatter moment of the 'nu-diffusion-coefficient'
    MGXS (its 'scatter-1' tally, Legendre bin P1, the EnergyoutFilter bin
    read as the group, as openmc.mgxs does); the 'diffusion-coefficient'
    variant the same with its own (non-nu) P1;
  * condensed: R_an and phi_TL summed over the fine groups before the
    division; D the phi_TL-weighted mean of the fine D;
  * standard deviations by openmc's tally arithmetic (uncorrelated; sums in
    quadrature). A non-finite result in a bin without tracklength flux
    (phi_TL not > 0) is 0, as openmc's tally arithmetic sets it; a non-finite
    scatter or D (or standard deviation), e.g. a zero transport cross
    section, in a bin with tracklength flux > 0 is refused (ValueError).
  The openmc.mgxs forms stay in the replica arrays (scatter_openmc_mgxs,
  D_openmc_mgxs) and in variants.npz: the scatter divides the analog rate by
  the analog flux; the diffusion coefficient is 1/(3 Sigma_tr) with Sigma_tr
  = total / flux (tracklength) - P1 / flux (analog).

Conventions:
  * msrnoise group order: group 0 is the HIGHEST energy (docs/CONVENTIONS.md).
    OpenMC EnergyFilter / EnergyoutFilter bins ascend in energy; every raw
    tally axis is reversed by msrnoise_order(); openmc.mgxs get_xs is called
    with order_groups='increasing' (group 1 = highest energy).
  * scatter[r, to, from] (get_xs row_column='outin'); beta[i, h] by the
    FISSIONING group h; chi_delayed[i, g] by birth group g.
  * mesh bins: OpenMC RegularMesh flat order, x fastest; the 'xz' layout's
    region r = iz * Nx + ix.
  * mesh-surface bins: bin = 12 * i_mesh + 4 * dim + code, code 0 outgoing
    min, 1 incoming min, 2 outgoing max, 3 incoming max (OpenMC
    Mesh::surface_bin_label at 407ddfefc); axial_net_current() gives the net
    +z current on every face of the Z mesh.
  * the record surrogate is the replica mean of each coefficient (a mean of
    ratios); its _std is sqrt(sum_r std_r^2) / n, std_r the OpenMC batch
    standard deviation of replica r propagated by openmc.mgxs tally
    arithmetic (uncorrelated).
  * limit of those batch standard deviations: every propagation treats the
    tally bins as uncorrelated. A sum over groups (fission_production_std,
    the coarse-group axial_current_std, the condensed weighting fluxes of
    get_condensed_library, hence the CASMO-2 flux std that D5 truncates on)
    UNDERSTATES its standard deviation when the groups are positively
    correlated (tracklength estimates of one region's groups typically are:
    a batch with more neutrons in the region scores more in every group;
    not measured here, the state point holds no batch-wise values); a
    ratio of positively correlated tallies (a coefficient) and a difference
    of them (the net current from its partial currents) are OVERSTATED; a
    condensed coefficient has both, so the sign of its error is unknown.
    The replica standard errors (sample sd over replicas / sqrt(n), n >= 2;
    ce_reference_replica_se.npz) hold every correlation and are the
    standard errors of the CE reference quantities (card R6).

Everything a surrogate holds is a model: CE neutronics condensed and
homogenized into diffusion theory (model_fidelity 'diffusion_surrogate').
Static agreement of a surrogate with the CE run verifies no frequency
response.

openmc and h5py are imported lazily (generate, export); run needs neither,
check needs neither. Outputs are append-only; records and manifests are
written last and atomically. Any failure exits with code 2.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:   # tools/ (shared helpers)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import tfm_provenance as P  # noqa: E402
import tfm_b as B  # noqa: E402

TASK = 'TASK-20261015-01'
# the phase recorded in every record and manifest (--phase); P3a writes the
# records of the P3 campaign as 'P3' by default; P3b its cluster pilots; P4c1
# its plane-moment pilots and P4c3 the plane-moment campaign; P6a the MSRE
# c2 deck profile's pilot and P6b the MSRE campaign
PHASES = ('P2', 'P3a', 'P3b', 'P3', 'P4c1', 'P4c3', 'P6a', 'P6b', 'R4b2a', 'R4b2b')
PHASE = 'P3'
# card TASK-20261201-01 R4b2 (D8): a record of the phases R4b2a and R4b2b (the
# msre-c3 profile, its RZ tallies and its campaign) names that card; every other
# phase names TASK byte for byte as before
PHASE_TASKS = {'R4b2a': 'TASK-20261201-01', 'R4b2b': 'TASK-20261201-01'}


def task_of(phase: str) -> str:
    """The task a record of phase names (PHASE_TASKS, else TASK)."""
    return PHASE_TASKS.get(phase, TASK)

TOOL = 'tools/mgxs_surrogate.py'
ARTIFACT_SCHEMA_VERSION = 1
GENERATOR = 'openmc.mgxs'

SPEC, RUN_RECORD = 'mgxs_spec.json', 'mgxs_run.json'
EXPORT_RECORD, CE_REFERENCE, VARIANTS = 'export.json', 'ce_reference.npz', 'variants.npz'
CE_REPLICA_SE = 'ce_reference_replica_se.npz'
CHECK_RECORD, MANIFEST = 'check.json', 'manifest.json'
RUN_INPUTS = P.RUN_INPUTS

# ------------------------------------------------------------------ groups
# Edges in eV, ASCENDING (OpenMC order), openmc.mgxs.GROUP_STRUCTURES at 407ddfefc
# (openmc/mgxs/__init__.py:75-80); generate() checks them against the package.
GROUP_EDGES_EV = {
    'CASMO-8': (0.0, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 2.0e7),
    'CASMO-4': (0.0, 0.625, 5.53e3, 8.21e5, 2.0e7),
    'CASMO-2': (0.0, 0.625, 2.0e7),
}
TALLIED = 'CASMO-8'
STRUCTURES = ('CASMO-8', 'CASMO-4', 'CASMO-2')
DELAYED_GROUPS = 6

# ------------------------------------------------------------------ meshes
# key -> (mesh id, dims, lower_left, upper_right, role). Card D2.
MESHES = {
    'Z': (11, (1, 1, 80), (-90.0, -90.0, -80.0), (90.0, 90.0, 80.0),
          "layout 'z': 2 cm axial slices over the whole deck (every track is in the box)"),
    'XZ': (12, (45, 1, 40), (-90.0, -90.0, -80.0), (90.0, 90.0, 80.0),
           "layout 'xz': 4 cm x 4 cm cells, y integrated (space-time P7; used by no solver "
           'here)'),
    'A': (13, (8, 8, 4), (-90.0, -90.0, -40.0), (90.0, 90.0, 40.0),
          'TFM mesh A (tools/tfm_b.py; P5 flux and nu-fission by CASMO-8 group)'),
    'R1': (14, (10, 10, 10), (-26.0, -26.0, -40.0), (26.0, 26.0, 20.0),
           'TFM mesh R1 (tools/tfm_b.py; P5 flux and nu-fission by CASMO-8 group)'),
}
ENTROPY_MESH = (15, (8, 8, 4), (-90.0, -90.0, -40.0), (90.0, 90.0, 40.0))
CE_MESH_TALLIES = ('A', 'R1')        # tallies named f'{TALLY_PREFIX}{key}'
TALLY_PREFIX = 'mgxs_surrogate '

# ------------------------------------------------------------------ libraries
LAYOUT_TYPES = ('total', 'nu-diffusion-coefficient', 'diffusion-coefficient',
                'reduced absorption', 'nu-scatter matrix', 'nu-fission', 'chi-prompt',
                'inverse-velocity', 'beta', 'decay-rate', 'delayed-nu-fission')
# (key, domain type, mgxs types, correction). Correction None: the P0 matrix with
# multiplicity and no transport correction (identity B1); M: 'P0' (P5, OQ-4).
LIBRARIES = (
    ('Z', 'mesh', LAYOUT_TYPES + ('current',), None),
    ('XZ', 'mesh', LAYOUT_TYPES, None),
    ('G0', 'universe', ('nu-fission', 'chi-prompt', 'beta', 'chi-delayed', 'decay-rate',
                        'delayed-nu-fission'), None),
    ('M', 'material', ('total', 'nu-diffusion-coefficient', 'reduced absorption',
                       'nu-scatter matrix', 'nu-fission', 'chi-prompt', 'inverse-velocity',
                       'nu-transport', 'consistent nu-scatter matrix', 'multiplicity matrix',
                       'absorption', 'chi'), 'P0'),
)
LAYOUT_OF = {'Z': 'z', 'XZ': 'xz', 'RZ': 'rz'}
# variants.npz: replica-array field -> variant name (P3a; meanings of P2 kept):
# the openmc.mgxs forms and the 'diffusion-coefficient' D in both estimators
VARIANT_FIELDS = (('D_variant', 'D_diffusion_coefficient'),
                  ('D_variant_tl', 'D_diffusion_coefficient_tl'),
                  ('scatter_openmc_mgxs', 'scatter_openmc_mgxs'),
                  ('D_openmc_mgxs', 'D_openmc_mgxs'))
ESTIMATORS = {
    'rule': "analog rate over the tracklength flux; card P3 addendum D4'",
    'scatter': "scatter[r, g', g] = R_an[r, g -> g'] / phi_TL[r, g]: R_an the analog "
               "nu-scatter P0 rate of the 'nu-scatter matrix' MGXS, phi_TL the tracklength "
               "flux of the 'total' MGXS",
    'D': "D = 1 / (3 (sigma_t - P1 / phi_TL)), sigma_t = total / phi_TL, P1 the analog P1 "
         "in-scatter moment of the 'nu-diffusion-coefficient' MGXS ('scatter-1', Legendre P1, "
         'the EnergyoutFilter bin read as the group)',
    'condensation': 'R_an and phi_TL summed over the fine groups before the division; D the '
                    'phi_TL-weighted mean of the fine D',
    'std': "openmc tally arithmetic (uncorrelated): std(scatter) = sqrt(std(R_an)^2 + "
           '(scatter std(phi_TL))^2) / phi_TL; std(D) = D std(tr) / tr, std(tr)^2 = '
           'std(sigma_t)^2 + (std(P1)^2 + (P1 std(phi_TL) / phi_TL)^2) / phi_TL^2; sums in '
           'quadrature; a non-finite result is 0 only in a bin without tracklength flux '
           '(phi_TL not > 0), else refused',
    'variants': "variants.npz: <layout>__<structure>__scatter_openmc_mgxs and __D_openmc_mgxs "
                "(openmc.mgxs 'nu-scatter matrix', analog rate over the analog flux, and "
                "'nu-diffusion-coefficient', D = 1 / (3 (total / flux (tracklength) - P1 / "
                "flux (analog)))), __D_diffusion_coefficient (openmc.mgxs "
                "'diffusion-coefficient') and __D_diffusion_coefficient_tl (the D4' rule with "
                'its own non-nu P1), each with _std',
}

# ------------------------------------------------------------------ pins (OQ-6)
PINS = {
    'executable_sha256': 'fedd2d93f81ab17b79a1f3cf2dab94e003f6dbdb9016fb9050e3118ff13d5912',
    'libopenmc_sha256': '5bf20918996cec2d819ef8dba996343482215219b6a3794c76f03ed36af786c0',
    'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978',
    'cross_sections_sha256': '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db',
    'build_record_sha256': '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3',
}
BUILD_KEYS = ('executable_sha256', 'libopenmc_sha256', 'commit_hash_printed')
# P3 addendum 2 (P3b): the necluster worker build of record. The three build
# keys are copies of tools/tfm_c.py NECLUSTER_BUILD (:3016-3018, the same
# pinned source 407ddfefc built -march=native on a worker; tested equal, never
# imported); the cross-section index is the cluster copy of the same library
# (index sha256 as PINS, B5 compares the copy file by file); the build record
# is the cluster build record of OQ-26, pinned by its sha256.
# OQ-26: the TASK-20261013-04 P1 build-time record (scripts/necluster_openmc_build.py JSON,
# sha256 89368f84...) with its host name, user name and home paths replaced by labels
# (owner rule 2026-10-18: none in any synced file): host -> a label, the build job
# directory -> cluster.build_job, the prefix -> cluster.prefix; every other value
# unchanged, the source sha256 and the substitutions in its 'redaction' block
NECLUSTER_BUILD_RECORD_SHA256 = '0474211e22f39eb3e2efd28b3e68d29a897e26de23293fd58fcfe843bf07ca84'
NECLUSTER_PINS = {
    'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
    'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
    'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978',
    'cross_sections_sha256': '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db',
    'build_record_sha256': NECLUSTER_BUILD_RECORD_SHA256,
}
# named builds (run and export --build); a build is selected only by its name
BUILDS = {'p7b2': PINS, 'necluster': NECLUSTER_PINS}
DEFAULT_BUILD = 'p7b2'      # also --build absent, and a run record without 'build'
BUILD_LABELS = {
    'p7b2': 'P7b2 build of record (tfm-tallies-p7b refs/p7b2/build 407ddfefc, prefix '
            'openmc-p7b/; card F2.1)',
    # the text of tools/tfm_c.py NECLUSTER_BUILD_LABEL (:3019-3020)
    'necluster': ('necluster build (tfm-tallies-p7b 407ddfefc, worker -march=native; '
                  'a different build from P3 and the owl P7b2 build by construction)'),
}
# where each build's record holds the three build keys: the P7b2 record of
# TFM-C P7b2 (sha256.prefix_bin, sha256.prefix_lib, branch_head) and the
# cluster record of scripts/necluster_openmc_build.py (top-level keys)
BUILD_RECORD_LAYOUT = {
    'p7b2': {'executable_sha256': ('sha256', 'prefix_bin'),
             'libopenmc_sha256': ('sha256', 'prefix_lib'),
             'commit_hash_printed': ('branch_head',)},
    'necluster': {k: (k,) for k in BUILD_KEYS},
}
RUN_THREADS = '12'
# F3.1: the TRIGA v0 deck files (E2)
KNOWN_DECKS = {
    'TRIGA-OpenMC_v0': {
        'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
        'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
        'settings.xml': '76682ec07efc349eea54b48da2dff259e496703b47c74ec4b9f4c66c40a286ad',
    },
    # P6a (card P6 addendum, PW4): reactors/MSRE-OpenMC_c2/ (deck profile msre-c2)
    'MSRE-OpenMC_c2': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': 'fcd663ab63b985a2e07de040b4392cf3d27fc9d4cc5f2dac0722fd7d1f2d9518',
        'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8',
    },
    # card TASK-20261201-01 R4b2 (A1, D1): reactors/MSRE-OpenMC_c3/ (deck profile
    # msre-c3); geometry.xml and settings.xml equal c2's, materials.xml differs
    'MSRE-OpenMC_c3': {
        'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
        'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
        'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8',
    },
}
DECK_FILES = ('geometry.xml', 'materials.xml', 'settings.xml')
# settings elements generate() adds (a deck that already sets one is refused,
# the tools/tfm_b.py rule); particles, batches and inactive are overridden and
# the deck's values recorded.
REFUSED_DECK_TAGS = ('seed', 'entropy_mesh', 'mesh', 'secondary_birth_inheritance')
BUDGET_TAGS = ('particles', 'batches', 'inactive')
PREFLIGHT = {'load_max': 2.0, 'poll_s': 15.0, 'wait_s': 300.0}     # p7b2 (F4.2)
# necluster (P3 addendum 2, P3b item 2): judged on the 1-minute load and the
# running user's own processes only; Runner.Worker and other users' openmc
# processes are recorded, not judged
CLUSTER_PREFLIGHT = {'load_max': 32.0, 'poll_s': 15.0,
                     'own_names': ('openmc', 'opensn', 'mpirun', 'make', 'cc1plus')}
CLUSTER_PREFLIGHT_RULE = (
    'clear when the 1-minute load (os.getloadavg()[0]) <= 32.0 and the running user (by uid) '
    'has no process whose command name contains openmc, opensn, mpirun, make or cc1plus; '
    'polled every 15 s up to --preflight-wait-s; recorded, not judged: the Runner.Worker '
    "count and other users' openmc processes (card P3 addendum 2, P3b item 2)")

# ------------------------------------------------------------------ gates
TRUNC_REL_MAX = 0.02           # D5
TRUNC_STRUCTURE = 'CASMO-2'
E4_TOL = {'a': 1e-12, 'b': 1e-10, 'c': 1e-10, 'd': 1e-12}
E4B_NOT_APPLICABLE = 'not applicable (no XZ layout)'     # P6a: msre-c2 (E4 is (a), (c), (d))
SIDAK_ALPHA = 1e-3             # D12
P3_BUDGET = {'replicas': 5, 'particles': 5e4, 'batches': 150}    # E7 (P2; reported)
E7_CAP_S = 4 * 3600.0
# E7' (P3 addendum, OQ-18): budget B0 (n, N, I, A) = replicas, particles,
# inactive and active batches; cap C = 5.5 h
E7P_BUDGET = (5, 50000, 50, 100)
E7P_CAP_S = 5.5 * 3600.0
# E7c (P3 addendum 2): E7' on cluster rates; hard cap H per job (timeout
# around the whole run command), preflight window w, time-stop factor f
# (original 1.25; a loosening of a cost guard, OQ-27). Entry: f t_rep + w <= H,
# i.e. t_rep <= (H - w) / f = 9000 s. Reported for necluster exports, not judged.
E7C = {'H_s': 14400.0, 'w_s': 900.0, 'f': 1.5}
E8_RSS_MAX = 8e9
VERDICT_KEYS = ('E1', 'E2', 'E3', 'E4', 'E6', 'E8')     # P3a: E5, E7, E7' reported
# reported readings of the P3 addendum (the P3 phase judges them)
R4A2_NEGLIGIBLE_PCM = 50.0            # Delta rho_T <= 50 pcm "negligible", above "stated"
R4B_BANDS_PCM = (100.0, 500.0)        # Delta rho_L: negligible / stated / stop above 500
R7_BANDS = (2e-3, 5e-3)               # x: precise / stated / stop above 5e-3
FUELED_MIN = 1e-3                     # fueled slice: >= 1e-3 of the fission production
R7_STRUCTURE = 'CASMO-2'

NORMALIZATION = ('coefficients are flux-weighted ratios of CE tallies (openmc.mgxs; '
                 'independent of the source normalization); flux (volume-integrated, cm) '
                 'and fission_production per source neutron of the CE run; axial_current '
                 'the net +z current on each slice face per source neutron')

# ------------------------------------------------------------------ plane moments (P4c1)
# Card "P4c addendum (2026-10-21)", "Tally set": with generate --plane-moments
# (default off: P3's inputs byte for byte) three tallies are appended after the
# 33 of P3, in this order, named PLANE_PREFIX + key, with the mesh LZ:
#   moments         [MeshFilter(Z), EnergyFilter(CASMO-8), SphericalHarmonicsFilter(2,
#                   cosine 'particle')], scores flux, total; tracklength (80 x 8 x 9 bins)
#   P1 scatter      [MeshFilter(Z), EnergyFilter, EnergyoutFilter (CASMO-8),
#                   SphericalHarmonicsFilter(1, cosine 'scatter')], score nu-scatter; analog
#                   (80 x 8 x 8 x 4 bins)
#   radial leakage  [SurfaceFilter([1]), MeshFilter(LZ), EnergyFilter], score current;
#                   analog (a surface tally; 80 x 8 bins)
# OpenMC 407ddfefc calc_rn (src/math_functions.cpp): bin 0 = 1; bins 1-3 = -Omega_y,
# Omega_z, -Omega_x; bin 6 = 1.5 Omega_z^2 - 0.5. A tracklength 'particle' moment
# weights by the flight direction (u_last = u during a track); a 'scatter' moment
# by P_n(mu) R_n^m(u_last), so bin 2 of the P1 scatter scores mu Omega_in,z, whose
# expectation is the outgoing Omega_z. A leaking particle crosses the vacuum
# cylinder (surface 1) and is scored at r + 1e-8 u (TINY_BIT; mesh-surface tallies
# are active), hence the LZ box 1 cm wider than r = 90 cm.
PLANE_MESH = (16, (1, 1, 80), (-91.0, -91.0, -80.0), (91.0, 91.0, 80.0),
              "LZ: the Z slice edges in a box 1 cm wider than the r = 90 cm vacuum cylinder "
              "(the radial-leakage tally; a leaking particle is scored at r + 1e-8 u)")
PLANE_PREFIX = TALLY_PREFIX + 'plane '
PLANE_KEYS = ('moments', 'P1 scatter', 'radial leakage')
PLANE_SURFACES = (1,)          # the vacuum z-cylinder r = 90 cm (geometry.xml:3914)
PLANE_SH = {'moments': (2, 'particle'), 'P1 scatter': (1, 'scatter')}
SH_BIN = {'M00': 0, 'Omega_z': 2, 'M20': 6}
PLANE_DIR, PLANE_FILE = 'plane', 'plane.npz'
PLANE_J_FRAC = 0.05            # unresolved: |J_z| < 0.05 max |J_z| (the group's, kept slices)
PLANE_RSE_MAX = 0.05           # unresolved (n >= 2): replica relative se of D_J > 0.05
E10_TOL = {'I1': 1e-10, 'I2': 1e-10, 'I3': 1e-10, 'I4': 1e-9}
PLANE_RULES = {
    'tallies': 'card P4c addendum, Tally set: moments (flux, total; SH order 2, particle; '
               'tracklength), P1 scatter (nu-scatter; SH order 1, scatter; analog), radial '
               'leakage (current on surface 1, binned by LZ and CASMO-8); appended after the 33 '
               'P3 tallies (their ids above the old ones)',
    'bins': "OpenMC calc_rn: bin 0 = 1, bins 1-3 = -Omega_y, Omega_z, -Omega_x, bin 6 = 1.5 "
            "Omega_z^2 - 0.5",
    'moments': 'J_z = flux bin 2, T_z = total bin 2, M00 = flux bin 0, M20 = flux bin 6, '
               'S1_z[g] = sum over every incoming h (self-scatter included) of bin 2 of the P1 '
               'scatter [h -> g], L = the radial-leakage current, phi_TL = the Z layout\'s '
               'tracklength flux; CASMO-8 in msrnoise order',
    'condensation': 'a coarse group sums the moments of its fine groups before any ratio '
                    '(S1 into G: every fine g in G from every fine h)',
    'derived': 'Sigma_tr,J = (T_z - S1_z) / J_z; D_J = 1 / (3 Sigma_tr,J); f = (2 M20 + M00) / '
               '(3 M00); Sigma_L = L / phi_TL; D_Jf = 3 f D_J',
    'pooling': 'the ratio of the replica-summed moments; J_z, L and phi_TL stored as replica '
               'means; _std = the replica se of the per-replica ratios (sd ddof 1 / sqrt(n); '
               'NaN for one replica); the mean of the per-replica ratios a variant',
    'unresolved': 'per structure and group over the kept slices: Sigma_tr,J not finite or <= 0; '
                  'or |J_z| < 0.05 max |J_z| (that group, kept slices); or, when n >= 2, the '
                  'replica se of D_J / |D_J| > 0.05. There D_plane = the set\'s D (D4\') and '
                  'D_plane_std its D_std; elsewhere D_J and D_J_std (OQ-43)',
    'interpolated': 'variant: Sigma_tr,J interpolated linearly over the slice index at unresolved '
                    'slices from the resolved ones (the nearest resolved value at the ends; NaN '
                    'for a group with none), D_J_interp = 1 / (3 Sigma_tr,J,interp)',
    'normalization': 'J_z, T_z, S1_z, M00, M20 volume-integrated over the slice and phi_TL per '
                     'source neutron (cm); L per source neutron',
}

# ------------------------------------------------------------------ deck profiles (P6a)
# Card "P6 addendum (2026-11-03)", "The MSRE deck profile and the 1-D flow map".
# generate --deck {triga-v0 (default), msre-c2}; export and check read the
# profile from the spec / export.json (never from the command line). The
# default profile reads the module constants above (MESHES, ENTROPY_MESH,
# LIBRARIES, CE_MESH_TALLIES, PLANE_MESH, PLANE_SURFACES), so that every
# file it writes is P3's / P4c1's byte for byte, and its spec, export and
# check records gain no key.
DEFAULT_DECK = 'triga-v0'
DECKS = ('triga-v0', 'msre-c2', 'msre-c3')
# msre-c2: reactors/MSRE-OpenMC_c2/ (PW4). Vacuum surfaces: the z-cylinder
# r = 156.21 cm (id 11, geometry.xml:4366) and the z-planes -89.814 cm (id
# 56613, :20512) and 291.18600000000004 cm (id 56617, :20516), the deck's own
# doubles. Z: 192 slices of 1.984375 cm between the axial vacuum planes, in a
# box that holds the whole geometry (its end faces on the vacuum planes, so
# L_ax and E10's I4 keep their TRIGA meaning); LZ 1 cm wider than the
# cylinder (a leaking particle is scored at r + 1e-8 u); the entropy mesh D3
# of TASK-20261012-04 (``ENTROPY_MESH`` of tools/tfm_msre.py, here with id
# 15); libraries Z, G0 and M (no XZ, A or R1; OQ-58); --plane-moments
# required.
MSRE_MESHES = {
    'Z': (11, (1, 1, 192), (-156.21, -156.21, -89.814), (156.21, 156.21, 291.18600000000004),
          "layout 'z': 1.984375 cm axial slices between the axial vacuum planes (-89.814, "
          '291.18600000000004 cm) in the box of the r = 156.21 cm vacuum cylinder (every track '
          'is in the box)'),
}
MSRE_ENTROPY_MESH = (15, (16, 16, 22), (-73.66, -73.66, -25.0), (73.66, 73.66, 195.0))
MSRE_LIBRARIES = tuple(x for x in LIBRARIES if x[0] in ('Z', 'G0', 'M'))
MSRE_PLANE_MESH = (16, (1, 1, 192), (-157.21, -157.21, -89.814),
                   (157.21, 157.21, 291.18600000000004),
                   'LZ: the Z slice edges in a box 1 cm wider than the r = 156.21 cm vacuum '
                   'cylinder (the radial-leakage tally; a leaking particle is scored at '
                   'r + 1e-8 u)')
MSRE_PLANE_SURFACES = (11,)    # the vacuum z-cylinder r = 156.21 cm (geometry.xml:4366)
# D13 for the MSRE sets (card texts, fixed 2026-11-03; P6c's label rules read
# the prefixes (6s) and (6m)); the item prefix "(n) " as surrogate.APPROXIMATIONS
MSRE_APPROXIMATIONS = (
    '(1) flux-weighted homogenization over each slice (the radial structure averaged: core, '
    'downcomer, vessel, cavity and thermal shield)',
    '(2) Fick\'s law with D = 1/(3 sigma_tr), in-scatter P1 transport approximation',
    '(3) P0 isotropic scattering with multiplicity, reduced absorption',
    '(4) one precursor set for the whole slab',
    '(5) condensation with the static CE spectrum, held fixed under perturbation',
    '(6s) static fuel: the stagnant limit u = 1e-8 cm/s with an open inlet (MSRE static '
    'companion)',
    '(6m) flowing fuel: one salt speed u for the whole slab, the core channel speed, so the '
    'downcomer\'s downflow and the slower head flow are not represented and precursors also '
    'move through the salt-free end slices; the rest of the circulation time is a pure loop '
    'delay with return fraction 1 and no emission (MSRE)',
    '(7) the slab truncated with zero-flux faces',
    '(8) no transverse-leakage term',
    '(9) zero power, no feedback',
    '(10) the CE run has static fuel: precursor drift enters through msrnoise only',
)
# A5 (reported): MSRE P3's kbar and its replica se (PW6; docs/MSRE_OPENMC_TFM.md,
# XB1) and the primary flow map (OQ-59): u = 170.027 / 9.4 cm/s (TM-728's core
# time over the core lattice), tau_L = 25.2 s - L / u (L the kept slab length)
MSRE_P3_K = {'kbar': 0.990830, 'se': 1.93e-4,
             'source': 'TASK-20261012-04 P3 (docs/MSRE_OPENMC_TFM.md, XB1)'}
MSRE_FLOW = {'core_length_cm': 170.027, 'tau_core_s': 9.4, 'tau_total_s': 25.2,
             'rule': 'u = 170.027 / 9.4 cm/s; tau_L = 25.2 s - L / u, L the kept slab length '
                     '(card P6 addendum, the flow map; OQ-59)'}
MSRE_RULE = ("card TASK-20261015-01 P6 addendum (2026-11-03), 'The MSRE deck profile'; P6a")

# ------------------------------------------------------------------ msre-c3 and RZ (R4b2a)
# Card TASK-20261201-01, R4b2 addendum (D1-D9) and R4b2a. Profile msre-c3:
# reactors/MSRE-OpenMC_c3/ (deck c3, A1) with msre-c2's tables (Z, LZ, the
# entropy mesh, libraries Z, G0, M, plane moments required, surface 11) plus
# the RZ mesh and its raw tallies, layouts ('Z', 'RZ').
# D2 (OQ-19, owner 2026-12-08: "Also split at 70.168 cm"): openmc.CylindricalMesh
# id 17, origin 0; 18 rings: 0-8 the 7 cm lattice rings, 9 lattice 63-70.168,
# 10 the salt gap 70.168-70.485, 11 core can 70.485-71.12, 12 downcomer
# 71.12-73.66, 13 vessel 73.66-76.2, 14 air 76.2-102.87, 15 insulation, 16
# shell, 17 thermal shield (geometry.xml:4358-4366); phi (0, 2 pi); z the Z
# mesh's 193 edges -89.814 + k x 1.984375 (the width exact in IEEE double).
# Region r = iz x 18 + ir (OpenMC 407ddfefc src/mesh.cpp:1194-1205: flat bin
# (iz n_phi + iphi) n_r + ir, r fastest; one azimuthal bin), R = 3456.
RZ_R_EDGES = (0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0, 49.0, 56.0, 63.0, 70.168, 70.485,
              71.12, 73.66, 76.2, 102.87, 118.11, 120.65, 156.21)
RZ_PHI_EDGES = (0.0, 2.0 * math.pi)
RZ_Z_EDGES = tuple(-89.814 + k * 1.984375 for k in range(193))
RZ_MESH = (17, RZ_R_EDGES, RZ_PHI_EDGES, RZ_Z_EDGES, (0.0, 0.0, 0.0),
           "layout 'rz': 18 rings (C2's 12 with its ring 63-70.485 cm split at the lattice edge "
           '70.168 cm, then the vessel, air, insulation, shell and thermal shield) x the 192 Z '
           'slices, one azimuthal bin (raw tallies; openmc.mgxs refuses a cylindrical mesh)')
RZ_RING_NAMES = ('lattice 0-7', 'lattice 7-14', 'lattice 14-21', 'lattice 21-28',
                 'lattice 28-35', 'lattice 35-42', 'lattice 42-49', 'lattice 49-56',
                 'lattice 56-63', 'lattice 63-70.168', 'salt gap 70.168-70.485',
                 'core can 70.485-71.12', 'downcomer 71.12-73.66', 'vessel 73.66-76.2',
                 'air 76.2-102.87', 'insulation 102.87-118.11', 'shell 118.11-120.65',
                 'thermal shield 120.65-156.21')
RZ_PREFIX = TALLY_PREFIX + 'RZ '
RZ_DIR, RZ_FILE = 'rz', 'rz_plane.npz'
E4E_TOL = 1e-10                # E4(e) (D7), relative to the Z value's abs max
# D9 (iv): the approximations of the msre-c3 'rz' sets (items (3), (4), (5),
# (9), (10) as msre-c2's)
MSRE_RZ_APPROXIMATIONS = (
    '(1) flux-weighted homogenization over each ring-slice cell (the lattice, its channels and '
    'the azimuthal structure averaged within a ring)',
    "(2) Fick's law with a diagonal diffusion tensor per cell: the radial and azimuthal D = "
    "1/(3 sigma_tr) by the in-scatter P1 approximation (D4'), the axial D_z = 1/(3 Sigma_tr,J) "
    'from the current-weighted z moments of the cell; D = 1/(3 sigma_t) where D4\' is not '
    'finite and positive or its replica relative standard error exceeds 0.05 (D_fallback); '
    'where D_J,z is unresolved, Sigma_tr,J interpolated linearly over the slice index within '
    'the ring and group (D_z_interp), and D_z = 1/(3 sigma_t) for a ring and group without a '
    'resolved slice (D_z_fallback)',
    MSRE_APPROXIMATIONS[2],
    MSRE_APPROXIMATIONS[3],
    MSRE_APPROXIMATIONS[4],
    '(6s) static fuel: the stagnant limit u = 1e-8 cm/s in every column with an open inlet '
    '(MSRE static companion)',
    '(6m) flowing fuel: one upward salt speed per salt column, the downcomer and the columns '
    'without salt in the stagnant limit; the rest of the circulation time a loop delay (the '
    'speeds are the flowing case\'s)',
    '(7) the cylinder r <= 156.21 cm and the kept axial range, with zero-flux faces',
    '(8) azimuthal symmetry (order 0 for the statics)',
    MSRE_APPROXIMATIONS[9],
    MSRE_APPROXIMATIONS[10],
    '(11) no transverse-leakage term: the lateral vacuum surface r = 156.21 cm is the wall',
)
RZ_RULE = ("card TASK-20261201-01 R4b2 addendum (2026-12-08), D1-D9; R4b2a (OQ-18 anisotropic "
           'D, OQ-19 18 rings, OQ-21 1/(3 sigma_t) masked, OQ-23 interpolate)')


def deck_profile(name: str = DEFAULT_DECK) -> dict:
    """The tables of one deck profile (DECKS): the known deck (KNOWN_DECKS
    key), meshes, entropy mesh, libraries, TFM-mesh tallies, the plane mesh
    and surfaces, the layouts (mesh-library keys), whether --plane-moments is
    required and the sets' approximations (None: surrogate.APPROXIMATIONS,
    the TRIGA default). The default profile reads the module constants."""
    _require(isinstance(name, str) and name in DECKS,
             f'unknown deck profile {name!r} (one of {list(DECKS)})')
    if name == DEFAULT_DECK:
        return {'name': name, 'deck': 'TRIGA-OpenMC_v0', 'meshes': MESHES,
                'entropy_mesh': ENTROPY_MESH, 'libraries': LIBRARIES,
                'ce_mesh_tallies': CE_MESH_TALLIES, 'plane_mesh': PLANE_MESH,
                'plane_surfaces': PLANE_SURFACES, 'layouts': ('Z', 'XZ'),
                'plane_required': False, 'approximations': None}
    out = {'name': name, 'deck': 'MSRE-OpenMC_c2', 'meshes': MSRE_MESHES,
           'entropy_mesh': MSRE_ENTROPY_MESH, 'libraries': MSRE_LIBRARIES,
           'ce_mesh_tallies': (), 'plane_mesh': MSRE_PLANE_MESH,
           'plane_surfaces': MSRE_PLANE_SURFACES, 'layouts': ('Z',),
           'plane_required': True, 'approximations': MSRE_APPROXIMATIONS}
    if name == 'msre-c3':          # R4b2a (D1): c2's tables plus the RZ mesh and layout
        out.update({'deck': 'MSRE-OpenMC_c3', 'layouts': ('Z', 'RZ'), 'rz_mesh': RZ_MESH,
                    'rz_approximations': MSRE_RZ_APPROXIMATIONS})
    return out


def _has_rz(profile) -> bool:
    """Whether a profile carries the RZ mesh and layout (msre-c3, R4b2a)."""
    return 'rz_mesh' in _prof(profile)


def _lib_layouts(pr: dict) -> tuple:
    """The layouts of a profile formed by openmc.mgxs libraries (all but RZ)."""
    return tuple(k for k in pr['layouts'] if k != 'RZ')


def _prof(profile) -> dict:
    """A profile given by name, as a deck_profile dict, or None (the default)."""
    if profile is None:
        return deck_profile(DEFAULT_DECK)
    if isinstance(profile, dict):
        return deck_profile(profile['name'])
    return deck_profile(profile)


def _is_default(profile) -> bool:
    return _prof(profile)['name'] == DEFAULT_DECK


def profile_record(profile) -> dict:
    """The 'deck_profile' record of a non-default profile (spec, export.json,
    provenance): name, deck, its pinned files, the meshes, libraries, plane
    mesh and surfaces, layouts and the approximations."""
    pr = _prof(profile)
    mesh = {k: {'id': v[0], 'dims': list(v[1]), 'lower_left': list(v[2]),
                'upper_right': list(v[3]), 'role': v[4]} for k, v in pr['meshes'].items()}
    pm = pr['plane_mesh']
    rec = {'name': pr['name'], 'deck': pr['deck'], 'deck_files_sha256': dict(KNOWN_DECKS[pr['deck']]),
            'meshes': mesh, 'entropy_mesh': {'id': pr['entropy_mesh'][0],
                                             'dims': list(pr['entropy_mesh'][1]),
                                             'lower_left': list(pr['entropy_mesh'][2]),
                                             'upper_right': list(pr['entropy_mesh'][3])},
            'libraries': [x[0] for x in pr['libraries']], 'layouts': list(pr['layouts']),
            'ce_mesh_tallies': list(pr['ce_mesh_tallies']),
            'plane_mesh': {'key': 'LZ', 'id': pm[0], 'dims': list(pm[1]), 'lower_left': list(pm[2]),
                           'upper_right': list(pm[3]), 'role': pm[4]},
            'plane_surfaces': list(pr['plane_surfaces']), 'plane_moments_required':
                pr['plane_required'],
            'approximations': list(pr['approximations'] or ()), 'rule': MSRE_RULE}
    if 'rz_mesh' in pr:            # R4b2a: msre-c3 only (msre-c2's record gains no key)
        rec.update({'rz_mesh': _rz_mesh_record(pr),
                    'rz_approximations': list(pr['rz_approximations']), 'rz_rule': RZ_RULE})
    return rec


def _rz_mesh_record(pr: dict) -> dict:
    mid, r, phi, z, origin, role = pr['rz_mesh']
    return {'key': 'RZ', 'id': mid, 'type': 'cylindrical', 'r_grid': list(r),
            'phi_grid': list(phi), 'z_grid': list(z), 'origin': list(origin),
            'dims': [len(r) - 1, len(phi) - 1, len(z) - 1], 'ring_names': list(RZ_RING_NAMES),
            'region_order': 'r = iz * N_r + ir (OpenMC cylindrical flat bin (iz n_phi + iphi) '
                            'n_r + ir, one azimuthal bin)',
            'role': role}


def deck_files_check(files_sha256: dict, profile) -> dict:
    """The deck files of a profile (generate, export): msre-c2 needs all of
    DECK_FILES equal to its pins (PW4); the default profile refuses a deck
    any of whose files equals another profile's pinned file (the reverse
    refusal) and otherwise keeps today's behavior (any deck; E2 judges the
    TRIGA pins). ValueError on a refusal; returns the record."""
    pr = _prof(profile)
    got = {n: files_sha256.get(n) for n in DECK_FILES}
    if pr['name'] != DEFAULT_DECK:
        want = KNOWN_DECKS[pr['deck']]
        bad = [n for n in DECK_FILES if got[n] != want[n]]
        _require(not bad, f'deck profile {pr["name"]}: {bad} differ from the pinned '
                 f'{pr["deck"]} files (sha256 {[got[n] for n in bad]})')
        return {'profile': pr['name'], 'deck': pr['deck'], 'equal_pins': True}
    hits = []
    for name in DECKS:
        if name == DEFAULT_DECK:
            continue
        other = KNOWN_DECKS[deck_profile(name)['deck']]
        hits.append(([n for n in DECK_FILES if got[n] is not None and got[n] == other[n]], name))
    # the profile sharing the most pinned files is named (R4b2a: c2 and c3 share two)
    hit, name = max(hits, key=lambda x: len(x[0]))
    _require(not hit, f'the deck holds {hit} of {deck_profile(name)["deck"]}: use --deck '
             f'{name} (the default profile {DEFAULT_DECK} is for the TRIGA deck)')
    return {'profile': pr['name']}


def spec_profile(spec: dict) -> dict:
    """The deck profile a run spec records ('deck_profile', the default when
    absent: a spec of P2-P4c3 or of the default profile); its record must be
    the tool's (a spec of another profile definition is refused)."""
    rec = spec.get('deck_profile')
    if rec is None:
        return deck_profile(DEFAULT_DECK)
    _require(isinstance(rec, dict) and rec.get('name') in DECKS
             and rec.get('name') != DEFAULT_DECK,
             f'spec deck_profile {rec!r} is not a known non-default profile')
    _require(_plain(rec) == _plain(profile_record(rec['name'])),
             f'spec deck_profile {rec["name"]} differs from this tool\'s profile definition')
    return deck_profile(rec['name'])


def _dumps(obj) -> str:
    return B._dumps(obj)


def _write_json(path: Path, obj) -> None:
    P.write_atomic(path, _dumps(obj))


def _require(cond, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _check_phase(phase: str) -> None:
    _require(phase in PHASES, f'unknown phase {phase!r} (one of {list(PHASES)})')


def _fresh_dir(path) -> Path:
    d = Path(path)
    if d.exists() and (not d.is_dir() or any(d.iterdir())):
        raise FileExistsError(f'{d} exists and is not empty; outputs are append-only, choose '
                              'a fresh directory')
    d.mkdir(parents=True, exist_ok=True)
    return d


def _head_blob(root: Path, rel: str) -> tuple[bytes | None, str | None]:
    """(bytes, None) of the blob HEAD:<rel> in the repository root (raw, no
    filters: git cat-file blob), or (None, reason). Read-only; git runs
    without any GIT_* variable (tfm_provenance._git_env)."""
    try:
        out = subprocess.run(['git', '--no-optional-locks', '-C', str(root), 'cat-file',
                              'blob', f'HEAD:{rel}'], capture_output=True, env=P._git_env())
    except OSError as exc:
        return None, f'git not runnable: {exc}'
    if out.returncode != 0:
        return None, (out.stderr.decode(errors='replace').strip()
                      or f'git cat-file exited with {out.returncode}')
    return out.stdout, None


def head_copy(tool_path) -> dict:
    """Whether the HEAD commit of the git repository enclosing tool_path holds
    the running bytes: the sha256 of the running file against the sha256 of
    HEAD's blob. The blob compared is HEAD:<the running file's own path in
    the repository> when HEAD has one; otherwise HEAD:tools/mgxs_surrogate.py
    (TOOL; e.g. a git-archive snapshot under the ignored 00runs/), recorded
    with head_path_is_running_path False. equal is False, with head_reason,
    when HEAD has neither or no repository encloses the file. A tool run from
    the committed tree shows equal True and head_path_is_running_path True."""
    me = Path(tool_path).resolve()
    rec = {'running_path': str(me), 'running_sha256': P.sha256(me), 'repo': None,
           'repo_head': None, 'running_path_in_repo': None, 'head_path': None,
           'head_path_is_running_path': None, 'head_sha256': None, 'equal': False,
           'head_reason': None,
           'method': 'sha256 of the running file against sha256 of the raw blob '
                     '(git cat-file blob HEAD:<head_path>)'}
    root, reason = P.git(me.parent, 'rev-parse', '--show-toplevel')
    if root is None:
        rec['head_reason'] = f'no enclosing git repository: {reason}'
        return rec
    head, reason = P.git(root, 'rev-parse', 'HEAD')
    rec['repo'], rec['repo_head'] = root, head
    if head is None:
        rec['head_reason'] = f'no HEAD: {reason}'
        return rec
    try:
        rel = me.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        rec['head_reason'] = f'{me} is not below the repository root {root}'
        return rec
    rec['running_path_in_repo'] = rel
    reasons = []
    for cand in dict.fromkeys((rel, TOOL)):
        blob, why = _head_blob(Path(root), cand)
        if blob is not None:
            sha = hashlib.sha256(blob).hexdigest()
            rec.update(head_path=cand, head_path_is_running_path=cand == rel,
                       head_sha256=sha, equal=sha == rec['running_sha256'])
            return rec
        reasons.append(f'HEAD:{cand}: {why}')
    rec['head_reason'] = '; '.join(reasons)
    return rec


def _tool_record(git: bool = True) -> dict:
    """This tool's path and sha256; with git (owl: generate, export, check)
    also the read-only HEAD and dirtiness of its repository and head_copy,
    whether HEAD's copy of the tool equals the running file (path, both
    sha256, equal). run() passes git=False: on tnas the tool is a copy under
    00runs/, on a cluster worker a copy in the dispatch directory, and no git
    command runs."""
    if not git:
        me = Path(__file__).resolve()
        return {'path': str(me), 'sha256': P.sha256(me), 'git': 'not queried (run)'}
    rec = P.exporter_identity(__file__)
    rec['head_copy'] = head_copy(__file__)
    return rec


# ================================================================ pure numerics

def edges_ev(structure: str) -> np.ndarray:
    """Group edges (eV) in OpenMC order (ascending)."""
    _require(structure in GROUP_EDGES_EV, f'unknown group structure {structure!r}')
    return np.asarray(GROUP_EDGES_EV[structure], dtype=float)


def msrnoise_edges(structure: str) -> np.ndarray:
    """Group edges (eV) in msrnoise order (strictly decreasing: group 0 highest)."""
    return edges_ev(structure)[::-1].copy()


def msrnoise_order(arr, axis: int = -1) -> np.ndarray:
    """A raw tally axis over an OpenMC EnergyFilter/EnergyoutFilter (bins
    ascending in energy) in msrnoise group order (group 0 the highest energy)."""
    return np.flip(np.asarray(arr), axis=axis).copy()


def coarse_map(fine: str, coarse: str) -> list[list[int]]:
    """For each coarse group (msrnoise order) the fine groups (msrnoise order)
    it holds. The coarse edges must be a subset of the fine edges."""
    fe, ce = msrnoise_edges(fine), msrnoise_edges(coarse)
    pos = []
    for e in ce:
        hit = np.nonzero(fe == e)[0]
        _require(hit.size == 1, f'{coarse} edge {e} eV is not a {fine} edge')
        pos.append(int(hit[0]))
    return [list(range(pos[G], pos[G + 1])) for G in range(len(ce) - 1)]


def coarse_sum(fine_vals, groups: list[list[int]], axis: int) -> np.ndarray:
    """Sum of fine-group values over each coarse group along axis."""
    a = np.asarray(fine_vals, dtype=float)
    return np.stack([np.take(a, g, axis=axis).sum(axis=axis) for g in groups], axis=axis)


def pool_replicas(means, stds):
    """Replica mean of a coefficient (mean of ratios) and its standard
    deviation sqrt(sum_r std_r^2) / n (independent replicas)."""
    m = np.stack([np.asarray(x, dtype=float) for x in means])
    s = np.stack([np.asarray(x, dtype=float) for x in stds])
    _require(m.shape == s.shape, f'mean and std stacks differ: {m.shape} vs {s.shape}')
    n = m.shape[0]
    return m.mean(axis=0), np.sqrt((s ** 2).sum(axis=0)) / n


def replica_sd(means):
    """Standard deviation over replicas (ddof 1) of a coefficient, None for one
    replica."""
    m = np.stack([np.asarray(x, dtype=float) for x in means])
    return None if m.shape[0] < 2 else m.std(axis=0, ddof=1)


def replica_se(values) -> np.ndarray:
    """Replica standard error of the mean of per-replica values: the sample
    standard deviation over the n replicas (ddof 1) / sqrt(n), shape of one
    value; NaN everywhere for one replica. It holds every correlation within a
    replica (between groups, regions and batches) that the quadrature batch
    standard deviations omit."""
    m = np.stack([np.asarray(x, dtype=float) for x in values])
    n = m.shape[0]
    if n < 2:
        return np.full(m.shape[1:], np.nan)
    return np.asarray(m.std(axis=0, ddof=1) / math.sqrt(n))


def velocity_from_inverse(iv, iv_std):
    """v = 1/(1/v) and its delta-method standard deviation std(1/v) / (1/v)^2."""
    iv = np.asarray(iv, dtype=float)
    iv_std = np.asarray(iv_std, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        v = 1.0 / iv
        v_std = iv_std / iv ** 2
    return v, v_std


def flat_to_axes(flat, sizes) -> np.ndarray:
    """OpenMC flat filter bins (first filter slowest) -> one axis per filter."""
    flat = np.asarray(flat, dtype=float).reshape(-1)
    _require(flat.size == int(np.prod(sizes)),
             f'flat tally of {flat.size} bins does not match filter sizes {list(sizes)}')
    return flat.reshape(tuple(int(s) for s in sizes))


def axial_net_current(surf, surf_std=None, n_dim: int = 3):
    """Net +z current on every face of a 1 x 1 x Nz mesh from its
    mesh-surface tally surf[i_mesh, surface, g] (surface = 4 dim + code; code
    0 outgoing min, 1 incoming min, 2 outgoing max, 3 incoming max). Face 0 is
    the bottom of bin 0 (net +z = incoming z-min - outgoing z-min); face f >= 1
    the top of bin f - 1 (outgoing z-max - incoming z-max). Returns (J (Nz + 1,
    G), J_std or None, mapping) with mapping the largest relative mismatch of
    the two bins sharing an interior face (outgoing z-max of k against incoming
    z-min of k + 1, and incoming z-max of k against outgoing z-min of k + 1)."""
    s = np.asarray(surf, dtype=float)
    _require(s.ndim == 3 and s.shape[1] == 4 * n_dim,
             f'mesh-surface array must be (Nz, {4 * n_dim}, G), got {s.shape}')
    z = 4 * (n_dim - 1)
    out_min, in_min, out_max, in_max = (s[:, z + c, :] for c in range(4))
    J = np.concatenate([(in_min[0] - out_min[0])[None, :], out_max - in_max], axis=0)
    a = np.abs(out_max[:-1] - in_min[1:])
    b = np.abs(in_max[:-1] - out_min[1:])
    scale = max(float(np.abs(s[:, z:z + 4, :]).max()), 1e-300)
    mapping = {'max_abs_mismatch_over_max': float(max(a.max(initial=0.0),
                                                      b.max(initial=0.0)) / scale)}
    J_std = None
    if surf_std is not None:
        t = np.asarray(surf_std, dtype=float)
        _require(t.shape == s.shape, 'surface std shape differs from the mean')
        so_min, si_min, so_max, si_max = (t[:, z + c, :] for c in range(4))
        J_std = np.concatenate([np.hypot(si_min[0], so_min[0])[None, :],
                                np.hypot(so_max, si_max)], axis=0)
    return J, J_std, mapping


def apply_chi_fallback(chi, chi_std, denominator, chi_global, chi_global_std):
    """Regions whose chi-prompt denominator (the analog prompt-nu-fission
    rate) is exactly 0 take the global chi-prompt; returns (chi, chi_std,
    mask)."""
    chi = np.array(chi, dtype=float, copy=True)
    chi_std = np.array(chi_std, dtype=float, copy=True)
    den = np.asarray(denominator, dtype=float)
    _require(den.shape == chi.shape[:1], 'denominator must be one value per region')
    _require(np.all(np.isfinite(den)) and np.all(den >= 0),
             'chi denominators must be finite and nonnegative')
    mask = den == 0
    chi[mask] = np.asarray(chi_global, dtype=float)
    chi_std[mask] = np.asarray(chi_global_std, dtype=float)
    return chi, chi_std, mask


def truncate_z(fission, flux, flux_std, rel_max: float = TRUNC_REL_MAX, slice_ok=None) -> dict:
    """D5: the contiguous slice range holding every slice with fission
    (fission > 0), extended downward and upward one slice at a time while
    every group's flux relative standard error is <= rel_max (flux and
    flux_std (R, G) in the judging structure). Returns the record with k0, k1
    (inclusive) and the reasons each extension stopped.

    slice_ok (R,) bool, profiles with an RZ layout only (owner 2026-12-10,
    R4b2b, "Truncation also needs all-positive"): an extension also needs
    slice_ok[k], every r-z cell of slice k with a positive CASMO-8
    tracklength flux in every replica and group (rz_slices_positive). None
    (every other profile) leaves the rule and its record unchanged."""
    fis = np.asarray(fission, dtype=float)
    phi = np.asarray(flux, dtype=float)
    sd = np.asarray(flux_std, dtype=float)
    R = fis.shape[0]
    _require(phi.shape[0] == R and sd.shape == phi.shape, 'truncate_z: shapes differ')
    pos = None
    if slice_ok is not None:
        pos = np.asarray(slice_ok)
        _require(pos.dtype == bool and pos.shape == (R,), f'truncate_z: slice_ok is not ({R},) bool')
    hot = np.nonzero(fis > 0)[0]
    _require(hot.size > 0, 'no slice with fission: nothing to keep (D5)')
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(phi > 0, sd / np.where(phi > 0, phi, 1.0), np.inf)

    def ok(k):
        return bool(np.all(rel[k] <= rel_max)) and (pos is None or bool(pos[k]))
    k0, k1 = int(hot[0]), int(hot[-1])
    lo, hi = k0, k1
    while lo - 1 >= 0 and ok(lo - 1):
        lo -= 1
    while hi + 1 < R and ok(hi + 1):
        hi += 1
    stop = {'below': None if lo == 0 else {'slice': lo - 1, 'rel_err': rel[lo - 1].tolist()},
            'above': None if hi == R - 1 else {'slice': hi + 1, 'rel_err': rel[hi + 1].tolist()}}
    rule = ('D5: the contiguous slice range holding every slice with fission, '
            'extended outward while every group\'s flux relative standard error '
            f'is <= {rel_max}')
    if pos is not None:
        for v in stop.values():
            if v is not None:
                v['rz_all_positive'] = bool(pos[v['slice']])
        rule += (' and every r-z cell of the slice has a positive CASMO-8 tracklength flux in '
                 'every replica and every group (RZ layout; owner 2026-12-10, R4b2b)')
    return {'k0': lo, 'k1': hi, 'fission_slices': [k0, k1], 'n_kept': hi - lo + 1,
            'rel_max': rel_max, 'stopped_at': stop,
            'rel_err_kept_max': float(np.max(rel[lo:hi + 1])),
            'rule': rule}


def dropped_fraction(flux_all, kept) -> list:
    """Flux fraction per group outside the kept regions (kept: indices)."""
    phi = np.asarray(flux_all, dtype=float)
    tot = phi.sum(axis=0)
    keep = phi[np.asarray(kept, dtype=int)].sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(tot > 0, 1.0 - keep / np.where(tot > 0, tot, 1.0), 0.0).tolist()


def xz_regions(ix, iz, nx: int) -> np.ndarray:
    """'xz' region index r = iz * Nx + ix (x fastest, OpenMC mesh order)."""
    return np.asarray(iz) * nx + np.asarray(ix)


def truncate_xz(z_k0: int, z_k1: int, fission, flux2, flux2_std, flux8,
                nx: int, nz: int, z_per_row: int = 2, rel_max: float = TRUNC_REL_MAX) -> dict:
    """The 'xz' truncation (preregistered, P2 implementer): rows = the 4 cm
    rows that intersect the kept Z slices k0..k1 (2 cm, z_per_row per row);
    columns = the contiguous range holding every column with fission within
    those rows, extended outward while every bin of the next column within the
    rows has every judging-structure group's flux relative standard error <=
    rel_max; every kept bin must have positive flux in every fine group (else
    ValueError). Arrays are per region r = iz * nx + ix."""
    fis = np.asarray(fission, dtype=float).reshape(nz, nx)
    phi = np.asarray(flux2, dtype=float).reshape(nz, nx, -1)
    sd = np.asarray(flux2_std, dtype=float).reshape(nz, nx, -1)
    f8 = np.asarray(flux8, dtype=float).reshape(nz, nx, -1)
    j0, j1 = z_k0 // z_per_row, z_k1 // z_per_row
    rows = slice(j0, j1 + 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(phi > 0, sd / np.where(phi > 0, phi, 1.0), np.inf)
    cols = np.nonzero((fis[rows] > 0).any(axis=0))[0]
    _require(cols.size > 0, "no 'xz' column with fission in the kept rows")
    i0, i1 = int(cols[0]), int(cols[-1])

    def ok(i):
        return bool(np.all(rel[rows, i, :] <= rel_max))
    lo, hi = i0, i1
    while lo - 1 >= 0 and ok(lo - 1):
        lo -= 1
    while hi + 1 < nx and ok(hi + 1):
        hi += 1
    kept = f8[rows, lo:hi + 1, :]
    bad = np.argwhere(~(kept > 0))
    if bad.size:
        jz, ix, g = (int(x) for x in bad[0])
        raise ValueError(f"'xz' bin (ix {lo + ix}, iz {j0 + jz}) has no flux in fine group "
                         f'{g}: no coefficient can be formed (XZ-3)')
    iz = np.arange(j0, j1 + 1)
    ix = np.arange(lo, hi + 1)
    regions = xz_regions(ix[None, :], iz[:, None], nx).reshape(-1)
    return {'iz0': int(j0), 'iz1': int(j1), 'ix0': lo, 'ix1': hi,
            'fission_columns': [i0, i1], 'n_kept': int(regions.size),
            'regions': regions.tolist(), 'rel_max': rel_max,
            'rule': "'xz' (P2 implementer, preregistered): rows intersecting the kept Z "
                    'range; columns holding fission extended outward while every bin of the '
                    f'column in those rows has every group\'s flux rel. se <= {rel_max}; '
                    'every kept bin with positive flux in every fine group'}


def b1_identity(sigma_a, sigma_t, scatter, sigma_a_std, sigma_t_std, scatter_std):
    """Identity B1 per region and group: r = sigma_a + sum_g' scatter[g', g] -
    sigma_t (scatter[r, to, from]: the column sum is the out-scatter of g),
    se = sqrt(std_a^2 + sum_g' std_s[g', g]^2 + std_t^2) and z = r / se (0
    where r = se = 0, inf where se = 0 < |r|)."""
    sa, st, s = (np.asarray(x, dtype=float) for x in (sigma_a, sigma_t, scatter))
    r = sa + s.sum(axis=1) - st
    se = np.sqrt(np.asarray(sigma_a_std, dtype=float) ** 2
                 + (np.asarray(scatter_std, dtype=float) ** 2).sum(axis=1)
                 + np.asarray(sigma_t_std, dtype=float) ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(se > 0, r / np.where(se > 0, se, 1.0),
                     np.where(r == 0, 0.0, np.inf * np.sign(r)))
    return r, se, z


def z_crit(m: int, alpha: float = SIDAK_ALPHA) -> float:
    """Two-sided Sidak normal critical value for m tests at family alpha:
    Phi^-1(1 - (1 - (1 - alpha)^(1/m)) / 2)."""
    from scipy.stats import norm
    _require(m >= 1, 'z_crit needs m >= 1')
    a1 = -math.expm1(math.log1p(-alpha) / m)
    return float(norm.isf(a1 / 2.0))


def pooled_z(z_per_replica) -> np.ndarray:
    """D12: Z = sum_r z_r / sqrt(n)."""
    z = np.stack([np.asarray(x, dtype=float) for x in z_per_replica])
    return z.sum(axis=0) / math.sqrt(z.shape[0])


def rel_absmax(got, want) -> float:
    """max|got - want| / max|want| (abs-max denominator; 0 for two zero
    arrays, inf for a nonzero difference against zeros)."""
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    _require(g.shape == w.shape, f'rel_absmax: shapes differ {g.shape} vs {w.shape}')
    d = float(np.abs(g - w).max(initial=0.0))
    s = float(np.abs(w).max(initial=0.0))
    if s == 0.0:
        return 0.0 if d == 0.0 else math.inf
    return d / s


def e4a_condensation(fine: dict, coarse: dict, groups: list[list[int]]) -> dict:
    """E4(a) for one layout and coarse structure: the coarse rates (coefficient
    x its own weighting flux) equal the sums of the fine rates over the fine
    groups of each coarse group. fine/coarse: dicts with nu_sigma_f,
    nu_sigma_f_flux, sigma_t, flux, sigma_a, sigma_a_flux, scatter (R, G, G)
    [to, from] and scatter_flux (R, G). The scatter rate is scatter[G, H] *
    phi[H], phi the source group's flux."""
    out = {}
    for q, w in (('nu_sigma_f', 'nu_sigma_f_flux'), ('sigma_t', 'flux'),
                 ('sigma_a', 'sigma_a_flux')):
        fr = np.asarray(fine[q]) * np.asarray(fine[w])
        cr = np.asarray(coarse[q]) * np.asarray(coarse[w])
        out[q] = rel_absmax(cr, coarse_sum(fr, groups, axis=1))
    fs = np.asarray(fine['scatter']) * np.asarray(fine['scatter_flux'])[:, None, :]
    cs = np.asarray(coarse['scatter']) * np.asarray(coarse['scatter_flux'])[:, None, :]
    want = coarse_sum(coarse_sum(fs, groups, axis=1), groups, axis=2)
    out['scatter'] = rel_absmax(cs, want)
    return out


def e4b_layouts(z_vals, xz_vals, nx: int, nz: int, z_per_row: int = 2) -> float:
    """E4(b): Z slices summed in consecutive groups of z_per_row against the
    'xz' bins summed over x; per group the abs-max relative difference, the
    largest over groups."""
    z = np.asarray(z_vals, dtype=float)
    xz = np.asarray(xz_vals, dtype=float).reshape(nz, nx, -1).sum(axis=1)
    _require(z.shape[0] == nz * z_per_row, 'E4(b): the Z slices do not tile the xz rows')
    zz = z.reshape(nz, z_per_row, -1).sum(axis=1)
    return max(rel_absmax(zz[:, g], xz[:, g]) for g in range(xz.shape[1]))


def e4c_global(z_rate, g0_rate) -> dict:
    """E4(c): per group |sum over Z slices - G0| / |G0| and the total."""
    s = np.asarray(z_rate, dtype=float).sum(axis=0)
    g = np.asarray(g0_rate, dtype=float).reshape(-1)
    per = [abs(a - b) / abs(b) if b != 0 else (0.0 if a == b else math.inf)
           for a, b in zip(s, g)]
    tot = abs(s.sum() - g.sum()) / abs(g.sum())
    return {'per_group': per, 'max': float(max(per)), 'total': float(tot)}


def e4d_spectra(chi, denominator=None) -> float:
    """E4(d): max |sum_g chi - 1| over the rows of chi (R, G) with a positive
    denominator (all rows when None)."""
    c = np.asarray(chi, dtype=float)
    c = c.reshape(-1, c.shape[-1])
    if denominator is not None:
        c = c[np.asarray(denominator, dtype=float).reshape(-1) > 0]
    return float(np.abs(c.sum(axis=1) - 1.0).max(initial=0.0))


def e7_cost(particles: int, batches: int, runtime: dict) -> dict:
    """E7: r_p = particles x batches / (inactive + active batch time) and the P3
    projection T3 = 5 x 5e4 x 150 / r_p."""
    t = float(runtime['inactive batches']) + float(runtime['active batches'])
    r_p = particles * batches / t
    t3 = P3_BUDGET['replicas'] * P3_BUDGET['particles'] * P3_BUDGET['batches'] / r_p
    return {'r_p_histories_per_s': r_p, 'batch_time_s': t, 'T3_s': t3, 'T3_h': t3 / 3600.0,
            'cap_s': E7_CAP_S, 'pass': bool(t3 <= E7_CAP_S),
            'rule': 'T3 = 5 x 5e4 x 150 / r_p <= 4 h (E7); r_p over all batches'}


def parse_budget(text: str) -> tuple:
    """--budget 'n,N,I,A': replicas, particles, inactive and active batches,
    integers with n, N, A > 0 and I >= 0; ValueError otherwise."""
    parts = str(text).split(',')
    _require(len(parts) == 4, f'--budget needs n,N,I,A (four integers), got {text!r}')
    vals = []
    for name, p in zip(('n', 'N', 'I', 'A'), parts):
        p = p.strip()
        _require(re.fullmatch(r'[0-9]+', p) is not None,
                 f'--budget {name} must be a nonnegative integer, got {p!r}')
        vals.append(int(p))
    n, N, I, A = vals
    _require(n > 0 and N > 0 and A > 0, f'--budget n, N and A must be positive, got {text!r}')
    return n, N, I, A


def e7_prime_cost(particles: int, batches: int, inactive: int, runtime: dict,
                  budget=E7P_BUDGET, cap_s: float = E7P_CAP_S) -> dict:
    """E7' (P3 addendum): split-aware cost from one state point's runtime.
    t_in, t_act, t_tot = 'inactive batches', 'active batches', 'total'; the
    run's N_p = particles, I_p = inactive, A_p = batches - inactive; rates
    r_in = N_p I_p / t_in, r_act = N_p A_p / t_act, start-up t_0 = t_tot -
    t_in - t_act; for budget (n, N, I, A): T' = n (t_0 + N (I / r_in + A /
    r_act)). Reported (not judged): T' against the cap C, the checkpoint
    reading n x t_tot > C (after the first replica), 1.25 T' and 1.25 T'(n=1).
    r_in is None (no projection) when the run had no inactive batch time."""
    n, N, I, A = (int(x) for x in budget)
    t_in = float(runtime['inactive batches'])
    t_act = float(runtime['active batches'])
    t_tot = float(runtime['total'])
    Np, Ip, Ap = int(particles), int(inactive), int(batches) - int(inactive)
    t0 = t_tot - t_in - t_act
    r_in = Np * Ip / t_in if Ip > 0 and t_in > 0 else None
    r_act = Np * Ap / t_act if Ap > 0 and t_act > 0 else None
    rec = {'budget': {'replicas': n, 'particles': N, 'inactive': I, 'active': A},
           'run': {'particles': Np, 'inactive': Ip, 'active': Ap, 't_in_s': t_in,
                   't_act_s': t_act, 't_tot_s': t_tot},
           'r_in_per_s': r_in, 'r_act_per_s': r_act, 't_0_s': t0, 'cap_s': cap_s,
           'rule': "E7': T' = n (t_0 + N (I / r_in + A / r_act)), r_in = N_p I_p / t_in, "
                   'r_act = N_p A_p / t_act, t_0 = t_tot - t_in - t_act (the state point '
                   "runtime); proceed when T' <= C (reported, not judged)",
           'reported': True}
    if (I > 0 and r_in is None) or r_act is None:
        rec.update({'T_s': None, 'T_h': None, 'within_cap': None,
                    'reason': 'no projection: the run has no inactive or no active batch time'})
    else:
        one = t0 + N * ((I / r_in if I > 0 else 0.0) + A / r_act)
        T = n * one
        rec.update({'T_s': T, 'T_h': T / 3600.0, 'within_cap': bool(T <= cap_s),
                    'T_one_replica_s': one, 'stop_total_1.25T_s': 1.25 * T,
                    'stop_per_replica_1.25T1_s': 1.25 * one})
    rec['checkpoint'] = {'n_times_t_tot_s': n * t_tot, 'cap_s': cap_s,
                         'stop_for_owner': bool(n * t_tot > cap_s),
                         'rule': 'after the first P3 replica: stop before the next when '
                                 'n x t_tot > C'}
    return rec


def e7c_reading(e7p: dict, H: float = E7C['H_s'], w: float = E7C['w_s'],
                f: float = E7C['f']) -> dict:
    """E7c (P3 addendum 2), the cluster reading of one E7' record (from a
    necluster run's state point runtime): r_in^c, r_act^c, t_0^c as E7';
    t_rep^c = t_0 + N (I / r_in + A / r_act) for the budget (B0 by default);
    T3'_c = n t_rep^c; entry f t_rep^c + w <= H (t_rep^c <= (H - w) / f =
    9000 s); per-replica stop f t_rep^c, total stop f T3'_c; the checkpoint
    reading of this run's own t_tot against (H - w) / f. Reported, not
    judged (the P3 phase judges the entry, checkpoint and time stops, with
    t_rep^c of the P3b cluster pilot of record)."""
    one, T = e7p.get('T_one_replica_s'), e7p.get('T_s')
    bound = (H - w) / f
    rec = {'H_s': H, 'w_s': w, 'f': f, 'f_original': 1.25, 'entry_bound_t_rep_s': bound,
           'cap_s_tnas': E7P_CAP_S, 'budget': e7p['budget'],
           'r_in_per_s': e7p['r_in_per_s'], 'r_act_per_s': e7p['r_act_per_s'],
           't_0_s': e7p['t_0_s'], 'reported': True,
           'rule': 'E7c: t_rep = t_0 + N (I / r_in + A / r_act), T3\'_c = n t_rep; entry '
                   'f t_rep + w <= H (H = 14400 s per job, w = 900 s preflight window, '
                   'f = 1.5; original f = 1.25); stops: a replica t_tot > f t_rep, the sum '
                   "> f T3'_c, a timeout exit (124 or 137) (reported, not judged)"}
    if one is None or T is None:
        rec.update({'t_rep_s': None, 'T3_prime_c_s': None, 'entry_holds': None,
                    'reason': e7p.get('reason', 'no projection')})
    else:
        rec.update({'t_rep_s': one, 'T3_prime_c_s': T, 'T3_prime_c_h': T / 3600.0,
                    'entry_holds': bool(f * one + w <= H),
                    'stop_per_replica_s': f * one, 'stop_total_s': f * T})
    t_tot = e7p['run']['t_tot_s']
    rec['checkpoint'] = {'t_tot_s': t_tot, 'entry_bound_s': bound,
                         't_tot_within_entry_bound': bool(t_tot <= bound),
                         'rule': "P3 checkpoint: t_tot(2101) <= (H - w) / f and t_tot(2101) "
                                 '<= f t_rep^c of the P3b cluster pilot of record'}
    return rec


def finite_or_zero(x) -> np.ndarray:
    """Non-finite entries (a division by a zero flux) set to 0, as openmc's
    tally arithmetic sets them."""
    a = np.asarray(x, dtype=float)
    return np.where(np.isfinite(a), a, 0.0)


def zero_flux_clip(x, phi, what: str) -> np.ndarray:
    """Non-finite entries set to 0 only where the tracklength flux phi is not
    positive (a bin without flux, as openmc's tally arithmetic sets them);
    a non-finite entry where phi > 0 (e.g. D at a zero transport cross
    section) raises ValueError, never stored as 0. phi broadcasts to x."""
    a = np.asarray(x, dtype=float)
    pos = np.broadcast_to(np.asarray(phi, dtype=float) > 0.0, a.shape)
    bad = ~np.isfinite(a) & pos
    _require(not bad.any(),
             f'{what}: {int(bad.sum())} non-finite entries in bins with positive '
             'tracklength flux (a zero or non-finite transport cross section or '
             'rate); only a bin without tracklength flux is set to 0')
    return np.where(np.isfinite(a), a, 0.0)


def d4_scatter(rate, rate_std, phi, phi_std):
    """D4' scatter[r, to, from] = R_an[r, to, from] / phi_TL[r, from] and its
    standard deviation sqrt(std(R_an)^2 + (scatter std(phi_TL))^2) / phi_TL
    (rate (R, G, G) [to, from], phi (R, G))."""
    R = np.asarray(rate, dtype=float)
    Rs = np.asarray(rate_std, dtype=float)
    f = np.asarray(phi, dtype=float)[:, None, :]
    fs = np.asarray(phi_std, dtype=float)[:, None, :]
    _require(R.shape == Rs.shape and R.ndim == 3 and R.shape[1] == R.shape[2]
             and f.shape == (R.shape[0], 1, R.shape[2]) and fs.shape == f.shape,
             f'd4_scatter: shapes {R.shape}, {Rs.shape}, {np.shape(phi)}, {np.shape(phi_std)}')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        s = R / f
        s_std = np.sqrt(Rs ** 2 + (s * fs) ** 2) / f
    return zero_flux_clip(s, f, 'd4_scatter'), zero_flux_clip(s_std, f, 'd4_scatter std')


def d4_diffusion(sigma_t, sigma_t_std, p1, p1_std, phi, phi_std):
    """D4' D = 1 / (3 tr), tr = sigma_t - P1 / phi_TL, and std(D) = D std(tr)
    / tr with std(tr)^2 = std(sigma_t)^2 + (std(P1)^2 + (P1 std(phi_TL) /
    phi_TL)^2) / phi_TL^2 (all (R, G))."""
    st, sts, p, ps, f, fs = (np.asarray(x, dtype=float)
                             for x in (sigma_t, sigma_t_std, p1, p1_std, phi, phi_std))
    _require(all(a.shape == st.shape for a in (sts, p, ps, f, fs)),
             'd4_diffusion: the arrays differ in shape')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        tr = st - p / f
        tr_std = np.sqrt(sts ** 2 + (ps ** 2 + (p * fs / f) ** 2) / f ** 2)
        D = 1.0 / (3.0 * tr)
        D_std = D * tr_std / tr
    return zero_flux_clip(D, f, 'd4_diffusion'), zero_flux_clip(D_std, f, 'd4_diffusion std')


def d4_condense_scatter(rate, rate_std, phi, phi_std, groups):
    """Condensed D4' scatter: R_an summed over the fine (to, from) groups of
    each coarse pair and phi_TL over the fine groups of each coarse group,
    both standard deviations in quadrature, then d4_scatter. Returns
    (rate_c, rate_c_std, scatter_c, scatter_c_std)."""
    Rc = coarse_sum(coarse_sum(rate, groups, axis=1), groups, axis=2)
    Rcs = np.sqrt(coarse_sum(coarse_sum(np.asarray(rate_std, dtype=float) ** 2, groups,
                                        axis=1), groups, axis=2))
    fc = coarse_sum(phi, groups, axis=1)
    fcs = np.sqrt(coarse_sum(np.asarray(phi_std, dtype=float) ** 2, groups, axis=1))
    s, s_std = d4_scatter(Rc, Rcs, fc, fcs)
    return Rc, Rcs, s, s_std


def d4_condense_diffusion(D, D_std, phi, phi_std, groups):
    """Condensed D: the phi_TL-weighted mean of the fine D, sum_g D_g phi_g /
    sum_g phi_g (openmc.mgxs's rule); the numerator's std the quadrature of
    D_g phi_g sqrt((std D_g / D_g)^2 + (std phi_g / phi_g)^2) (each term 0
    where not finite), then the ratio rule with sum_g phi_g."""
    d, ds, f, fs = (np.asarray(x, dtype=float) for x in (D, D_std, phi, phi_std))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        num = d * f
        num_std = finite_or_zero(np.abs(num) * np.sqrt((ds / d) ** 2 + (fs / f) ** 2))
    num_c = coarse_sum(num, groups, axis=1)
    num_cs = np.sqrt(coarse_sum(num_std ** 2, groups, axis=1))
    fc = coarse_sum(f, groups, axis=1)
    fcs = np.sqrt(coarse_sum(fs ** 2, groups, axis=1))
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        Dc = num_c / fc
        Dc_std = np.abs(Dc) * np.sqrt((num_cs / num_c) ** 2 + (fcs / fc) ** 2)
    return (zero_flux_clip(Dc, fc, 'd4_condense_diffusion'),
            zero_flux_clip(Dc_std, fc, 'd4_condense_diffusion std'))


def apply_d4_prime(arrs: dict, key: str) -> None:
    """D4' on the replica arrays of one mesh library (key 'Z' or 'XZ'), in
    place: for every structure the openmc.mgxs scatter and D move to
    scatter_openmc_mgxs and D_openmc_mgxs, and scatter, D and D_variant_tl
    (the 'diffusion-coefficient' P1) take D4' from the CASMO-8 raw rates
    (nu_scatter_rate, p1_nu_scatter_rate, p1_scatter_rate), flux (phi_TL)
    and sigma_t; nu_scatter_rate of the coarse structures is the condensed
    rate. D_variant (openmc.mgxs 'diffusion-coefficient') and scatter_flux
    (the analog flux) are unchanged."""
    f = f'{key}/{TALLIED}/'
    phi, phi_s = arrs[f + 'flux'], arrs[f + 'flux_std']
    fine = {}
    fine['scatter'], fine['scatter_std'] = d4_scatter(
        arrs[f + 'nu_scatter_rate'], arrs[f + 'nu_scatter_rate_std'], phi, phi_s)
    for name, p1 in (('D', 'p1_nu_scatter_rate'), ('D_variant_tl', 'p1_scatter_rate')):
        fine[name], fine[name + '_std'] = d4_diffusion(
            arrs[f + 'sigma_t'], arrs[f + 'sigma_t_std'], arrs[f + p1], arrs[f + p1 + '_std'],
            phi, phi_s)
    for s in STRUCTURES:
        p = f'{key}/{s}/'
        for q in ('scatter', 'D'):
            for suf in ('', '_std'):
                arrs[p + q + '_openmc_mgxs' + suf] = arrs.pop(p + q + suf)
        if s == TALLIED:
            arrs.update({p + k: v for k, v in fine.items()})
            continue
        groups = coarse_map(TALLIED, s)
        rc, rcs, sc, scs = d4_condense_scatter(arrs[f + 'nu_scatter_rate'],
                                               arrs[f + 'nu_scatter_rate_std'], phi, phi_s,
                                               groups)
        arrs.update({p + 'nu_scatter_rate': rc, p + 'nu_scatter_rate_std': rcs,
                     p + 'scatter': sc, p + 'scatter_std': scs})
        for name in ('D', 'D_variant_tl'):
            arrs[p + name], arrs[p + name + '_std'] = d4_condense_diffusion(
                fine[name], fine[name + '_std'], phi, phi_s, groups)


# ---------------------------------------------------------- plane moments (P4c1)

PLANE_MOMENTS = ('J', 'T', 'S1', 'M00', 'M20', 'L', 'phi')


def plane_s1(p1_oz) -> np.ndarray:
    """S1_z per region and group from the Omega_z bin of the P1 scatter rate
    p1_oz (R, G, G) [to, from]: S1_z[r, g] = sum over every incoming group h
    (self-scatter h = g included) of p1_oz[r, g, h]."""
    a = np.asarray(p1_oz, dtype=float)
    _require(a.ndim == 3 and a.shape[1] == a.shape[2], f'plane_s1: shape {a.shape}')
    return a.sum(axis=2)


def plane_fine(rep: dict) -> dict:
    """The raw plane moments of one replica (replica arrays of a plane run),
    CASMO-8 msrnoise order, (R, G) each: J (flux bin 2), T (total bin 2), S1
    (plane_s1 of the P1 scatter bin 2), M00 (flux bin 0), M20 (flux bin 6), L
    (the radial-leakage current) and phi (the Z layout's tracklength flux)."""
    mf = np.asarray(rep['PL/moments_flux'], dtype=float)
    mt = np.asarray(rep['PL/moments_total'], dtype=float)
    p1 = np.asarray(rep['PL/p1_scatter'], dtype=float)
    oz = SH_BIN['Omega_z']
    return {'J': mf[..., oz], 'T': mt[..., oz], 'S1': plane_s1(p1[..., oz]),
            'M00': mf[..., SH_BIN['M00']], 'M20': mf[..., SH_BIN['M20']],
            'L': np.asarray(rep['PL/radial_current'], dtype=float),
            'phi': np.asarray(rep[f'Z/{TALLIED}/flux'], dtype=float)}


def plane_condense(moments: dict, groups) -> dict:
    """The coarse moments: each fine moment (R, G_fine) summed over the fine
    groups of each coarse group (before any ratio is formed)."""
    return {k: coarse_sum(v, groups, axis=1) for k, v in moments.items()}


def plane_ratios(m: dict) -> dict:
    """The plane quantities of one set of moments (R, G): Sigma_tr_J = (T -
    S1) / J, D_J = 1 / (3 Sigma_tr_J), f = (2 M20 + M00) / (3 M00) (P_zz /
    phi) and Sigma_L = L / phi. Non-finite values are kept (the unresolved
    rule judges them)."""
    J, T, S1 = (np.asarray(m[k], dtype=float) for k in ('J', 'T', 'S1'))
    M00, M20 = np.asarray(m['M00'], dtype=float), np.asarray(m['M20'], dtype=float)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        tr = (T - S1) / J
        return {'Sigma_tr_J': tr, 'D_J': 1.0 / (3.0 * tr),
                'f': (2.0 * M20 + M00) / (3.0 * M00),
                'Sigma_L': np.asarray(m['L'], dtype=float) / np.asarray(m['phi'], dtype=float)}


def plane_unresolved(sigma_tr, J, D_J, D_J_se, n: int, j_frac: float = PLANE_J_FRAC,
                     rse_max: float = PLANE_RSE_MAX) -> dict:
    """OQ-43, per region (the kept slices) and group: unresolved where
    sigma_tr is not finite or <= 0; or |J| < j_frac max_r |J| of that group;
    or, when n >= 2, D_J_se / |D_J| > rse_max (not finite counts as above).
    Returns the mask and each criterion's mask."""
    tr, Jv = np.asarray(sigma_tr, dtype=float), np.asarray(J, dtype=float)
    _require(tr.shape == Jv.shape and tr.ndim == 2, 'plane_unresolved: shapes differ')
    bad_tr = ~(np.isfinite(tr) & (tr > 0))
    bad_j = np.abs(Jv) < j_frac * np.abs(Jv).max(axis=0, keepdims=True)
    if n >= 2:
        with np.errstate(divide='ignore', invalid='ignore'):
            rse = np.asarray(D_J_se, dtype=float) / np.abs(np.asarray(D_J, dtype=float))
        bad_se = ~(rse <= rse_max)
    else:
        bad_se = np.zeros(tr.shape, dtype=bool)
    return {'mask': bad_tr | bad_j | bad_se, 'sigma_tr': bad_tr, 'J': bad_j, 'se': bad_se}


def plane_interp(values, mask) -> np.ndarray:
    """values (R, G) with the masked entries replaced, per group, by linear
    interpolation over the region index from the unmasked ones (the nearest
    unmasked value beyond the ends: numpy.interp); NaN for a group with no
    unmasked entry."""
    v = np.asarray(values, dtype=float)
    m = np.asarray(mask, dtype=bool)
    out = np.array(v, copy=True)
    x = np.arange(v.shape[0], dtype=float)
    for g in range(v.shape[1]):
        ok = ~m[:, g]
        if not ok.any():
            out[:, g] = np.nan
        elif m[:, g].any():
            out[m[:, g], g] = np.interp(x[m[:, g]], x[ok], v[ok, g])
    return out


def plane_pool(fine_reps: list, groups, kept, D_set, D_set_std) -> dict:
    """The plane arrays of one structure (P4c addendum, Derived quantities)
    from the per-replica fine moments (plane_fine, full Z mesh): the kept
    regions, condensed (plane_condense); pooled = plane_ratios of the
    replica-summed moments; _std the replica se of the per-replica ratios
    (NaN for one replica); J_z, L, phi_TL the replica means; the unresolved
    mask (plane_unresolved) and D_plane (D_set / D_set_std of the set there,
    D_J / D_J_std elsewhere); the variants (mean of the per-replica ratios,
    Sigma_tr_J and D_J interpolated at the unresolved slices, D_Jf = 3 f
    D_J)."""
    kept = np.asarray(kept, dtype=int)
    n = len(fine_reps)
    _require(n >= 1, 'plane_pool needs a replica')
    per = [plane_condense({k: np.asarray(fr[k], dtype=float)[kept] for k in PLANE_MOMENTS},
                          groups) for fr in fine_reps]
    tot = {k: np.sum(np.stack([p[k] for p in per]), axis=0) for k in PLANE_MOMENTS}
    pooled = plane_ratios(tot)
    ratios = [plane_ratios(p) for p in per]
    out = {}
    for k, v in pooled.items():
        out[k] = v
        out[k + '_std'] = replica_se([r[k] for r in ratios])
        out[k + '_mean_of_ratios'] = np.mean(np.stack([r[k] for r in ratios]), axis=0)
    for k, name in (('J', 'J_z'), ('L', 'L'), ('phi', 'phi_TL')):
        out[name] = tot[k] / n
        out[name + '_std'] = replica_se([p[k] for p in per])
    un = plane_unresolved(pooled['Sigma_tr_J'], out['J_z'], pooled['D_J'], out['D_J_std'], n)
    mask = un['mask']
    D_set, D_set_std = np.asarray(D_set, dtype=float), np.asarray(D_set_std, dtype=float)
    _require(D_set.shape == mask.shape and D_set_std.shape == mask.shape,
             f'plane_pool: the set D {D_set.shape} is not (kept, G) {mask.shape}')
    out['unresolved'] = mask
    for c in ('sigma_tr', 'J', 'se'):
        out['unresolved_' + c] = un[c]
    out['D_plane'] = np.where(mask, D_set, pooled['D_J'])
    out['D_plane_std'] = np.where(mask, D_set_std, out['D_J_std'])
    out['Sigma_tr_J_interp'] = plane_interp(pooled['Sigma_tr_J'], mask)
    with np.errstate(divide='ignore', invalid='ignore'):
        out['D_J_interp'] = 1.0 / (3.0 * out['Sigma_tr_J_interp'])
    out['D_Jf'] = 3.0 * pooled['f'] * pooled['D_J']
    return out


# ---------------------------------------------------------- RZ raw tallies (R4b2a)
# Card TASK-20261201-01 R4b2a, D4: openmc.mgxs refuses a cylindrical mesh (A3),
# so the coefficients of the RZ layout are formed here from the raw RZ tallies,
# each by the formula openmc.mgxs uses for that type (lines of the installed
# package, openmc 0.16.1.dev53+g1f95c65b9, openmc/mgxs/mgxs.py and mdgxs.py)
# with OpenMC's tally arithmetic (openmc/tallies.py:2305-2340: a binary
# operation propagates the relative errors in quadrature and sets every inf and
# NaN of its mean and standard deviation to 0; a scalar operation, :2918-3130,
# does not) and the xs cleanup MGXS._compute_xs (mgxs.py:941-966:
# numpy.nan_to_num of the mean and standard deviation):
#   sigma_t      TotalXS: total / flux (MGXS.xs_tally, mgxs.py:631-640)
#   sigma_a      ReducedAbsorptionXS: (absorption - (n,2n) - 2 (n,3n) - 3 (n,4n)) / flux
#                (mgxs.py:3233-3243, :631-640)
#   nu_sigma_f   FissionXS (nu): nu-fission / flux (mgxs.py:3461-3467, :631-640)
#   inverse_velocity  InverseVelocity: inverse-velocity / flux (mgxs.py:5840-5845)
#   chi_prompt   Chi (prompt): nu-fission-out / nu-fission-in (mgxs.py:5462-5482), then
#                numpy.nan_to_num in Chi.get_xs (mgxs.py:5675)
#   scatter      ScatterMatrixXS ('simple', P0, no correction): nu-scatter[from, to] /
#                flux (analog)[from] (mgxs.py:4235-4290, :4288-4294)
#   D, D_variant DiffusionCoefficient (nu, non-nu): (total / flux (tracklength) - P1 /
#                flux (analog))**-1 / 3 (mgxs.py:3007-3037); condensed: D_g flux_g
#                (a binary product) summed over the fine groups over the summed flux
#                (mgxs.py:3039-3145)
#   beta_region  Beta: delayed-nu-fission / nu-fission (mdgxs.py:1700-1709)
#   lambda_region DecayRate: decay-rate / delayed-nu-fission (mdgxs.py:1897-1906)
#   flux (and the weighting fluxes) MGXS.get_flux: the flux tally, nan_to_num
#                (mgxs.py:1190-1300); nu_fission_rate the nu-fission tally
#   condensation MGXS.get_condensed_xs (mgxs.py:1303-1371): every tally summed over
#                the fine groups of its EnergyFilter and EnergyoutFilter (std in
#                quadrature) before the formula
# The D4' arrays (d4_raw_arrays' keys) are the P0 nu-scatter rate and the P1
# moments of the 'scatter-1' tally, as for a mesh library.

def _tclean(m, s) -> tuple:
    """OpenMC tally arithmetic after a binary operation: inf and NaN to 0."""
    m = np.array(m, dtype=float, copy=True)
    s = np.array(s, dtype=float, copy=True)
    m[np.isinf(m)] = 0
    s[np.isinf(s)] = 0
    return np.nan_to_num(m), np.nan_to_num(s)


def _tdiv(a, b) -> tuple:
    """a / b by OpenMC tally arithmetic ((mean, std) pairs, broadcast)."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ra, rb = a[1] / a[0], b[1] / b[0]
        m = a[0] / b[0]
        s = np.abs(m) * np.sqrt(ra ** 2 + rb ** 2)
    return _tclean(m, s)


def _tmul(a, b) -> tuple:
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ra, rb = a[1] / a[0], b[1] / b[0]
        m = a[0] * b[0]
        s = np.abs(m) * np.sqrt(ra ** 2 + rb ** 2)
    return _tclean(m, s)


def _tsub(a, b) -> tuple:
    with np.errstate(over='ignore', invalid='ignore'):
        return _tclean(a[0] - b[0], np.sqrt(a[1] ** 2 + b[1] ** 2))


def _tscale(a, c: float) -> tuple:
    """a * c for a scalar c (no cleanup)."""
    return a[0] * c, a[1] * abs(c)


def _tinv_third(a) -> tuple:
    """a**(-1) / 3.0 for the tally a (two scalar operations, no cleanup):
    mean a**-1, std |mean (-1) std/mean| (tallies.py:3105-3110), then / 3."""
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        m = a[0] ** -1.0
        s = np.abs(m * -1.0 * (a[1] / a[0]))
        return m / 3.0, s * abs(1.0 / 3.0)


def _ntn(a) -> tuple:
    """MGXS._compute_xs: numpy.nan_to_num of the mean and std."""
    return np.nan_to_num(a[0]), np.nan_to_num(a[1])


def _tcond(a, groups, axes) -> tuple:
    """get_condensed_xs: the mean summed and the std in quadrature over the
    fine groups of each coarse group along each of axes (msrnoise order)."""
    m, s = np.asarray(a[0], dtype=float), np.asarray(a[1], dtype=float) ** 2
    for ax in axes:
        m = coarse_sum(m, groups, axis=ax)
        s = coarse_sum(s, groups, axis=ax)
    return m, np.sqrt(s)


def rz_raw_msrnoise(raw: dict) -> dict:
    """The raw RZ tallies (role/score -> (mean, std), OpenMC filter order
    after the mesh, energy bins ascending) with every energy axis in msrnoise
    order (group 0 the highest): tl/*, flux_an/flux (R, G); nsc/nu-scatter
    (R, G from, G to) (the Legendre P0 bin); p1/* (R, G out, 2); chi_in (R,);
    chi_out (R, G); dg/* (R, C); dnf (R, C, G); moments/* (R, G, 9);
    p1sc/nu-scatter (R, G from, G to, 4)."""
    out = {}
    for k, (m, s) in raw.items():
        m, s = np.asarray(m, dtype=float), np.asarray(s, dtype=float)
        role = k.split('/')[0]
        if role in ('tl', 'flux_an', 'chi_out', 'p1', 'moments'):
            m, s = msrnoise_order(m, axis=1), msrnoise_order(s, axis=1)
        elif role in ('nsc', 'p1sc'):
            m = msrnoise_order(msrnoise_order(m, axis=1), axis=2)
            s = msrnoise_order(msrnoise_order(s, axis=1), axis=2)
            if role == 'nsc':
                m, s = m[..., 0], s[..., 0]
        elif role == 'dnf':
            m, s = msrnoise_order(m, axis=2), msrnoise_order(s, axis=2)
        elif role == 'chi_in':
            m, s = m[:, 0], s[:, 0]
        out[k] = (m, s)
    return out


def rz_layout_arrays(raw: dict, structure: str) -> dict:
    """D4: the keys layout_arrays returns for a mesh library (and, for the
    tallied structure, d4_raw_arrays' keys) from raw RZ tallies (rz_raw
    keys, OpenMC order; any region count R), msrnoise order, each with
    _std, by openmc.mgxs's formula for its type and its condensation (the
    block comment above names the lines)."""
    q = rz_raw_msrnoise(raw)
    fine = structure == TALLIED
    groups = None if fine else coarse_map(TALLIED, structure)

    def c(key, axes):
        return q[key] if fine else _tcond(q[key], groups, axes)
    flux = c('tl/flux', (1,))
    a = {}

    def put(name, pair):
        a[name], a[name + '_std'] = pair
    put('flux', _ntn(flux))
    for name in ('sigma_a_flux', 'nu_sigma_f_flux'):
        put(name, _ntn(flux))
    put('sigma_t', _ntn(_tdiv(c('tl/total', (1,)), flux)))
    red = _tsub(_tsub(_tsub(c('tl/absorption', (1,)), c('tl/(n,2n)', (1,))),
                      _tscale(c('tl/(n,3n)', (1,)), 2)), _tscale(c('tl/(n,4n)', (1,)), 3))
    put('sigma_a', _ntn(_tdiv(red, flux)))
    nuf = c('tl/nu-fission', (1,))
    put('nu_sigma_f', _ntn(_tdiv(nuf, flux)))
    put('inverse_velocity', _ntn(_tdiv(c('tl/inverse-velocity', (1,)), flux)))
    cin = q['chi_in/prompt-nu-fission']
    put('chi_prompt', _ntn(_tdiv(c('chi_out/prompt-nu-fission', (1,)),
                                 (cin[0][:, None], cin[1][:, None]))))
    fan = c('flux_an/flux', (1,))
    put('scatter_flux', _ntn(fan))
    nsc = c('nsc/nu-scatter', (1, 2))                      # [r, from, to]
    sc = _ntn(_tdiv(nsc, (fan[0][:, :, None], fan[1][:, :, None])))
    put('scatter', (np.ascontiguousarray(np.swapaxes(sc[0], 1, 2)),
                    np.ascontiguousarray(np.swapaxes(sc[1], 1, 2))))
    dnf = c('dnf/delayed-nu-fission', (2,))
    put('beta_region', _ntn(_tdiv(dnf, (nuf[0][:, None, :], nuf[1][:, None, :]))))
    put('lambda_region', _ntn(_tdiv(q['dg/decay-rate'], q['dg/delayed-nu-fission'])))
    put('nu_fission_rate', nuf)
    a['chi_denominator'] = np.asarray(cin[0], dtype=float).copy()
    a['fission_production'] = a['nu_fission_rate'].sum(axis=1)
    a['fission_production_std'] = np.sqrt((a['nu_fission_rate_std'] ** 2).sum(axis=1))
    a['v'], a['v_std'] = velocity_from_inverse(a['inverse_velocity'], a['inverse_velocity_std'])
    # DiffusionCoefficient (nu: 'nu-scatter' P1 -> D; non-nu: 'scatter' P1 -> D_variant)
    tot8, fl8, fan8 = q['tl/total'], q['tl/flux'], q['flux_an/flux']
    for name, score in (('D', 'nu-scatter'), ('D_variant', 'scatter')):
        p1 = q[f'p1/{score}']
        p1 = (p1[0][:, :, 1], p1[1][:, :, 1])
        d8 = _tinv_third(_tsub(_tdiv(tot8, fl8), _tdiv(p1, fan8)))
        if fine:
            put(name, _ntn(d8))
        else:
            num = _tcond(_tmul(d8, fl8), groups, (1,))
            put(name, _ntn(_tdiv(num, flux)))
    if fine:                       # d4_raw_arrays' keys
        put('nu_scatter_rate', (np.ascontiguousarray(np.swapaxes(nsc[0], 1, 2)),
                                np.ascontiguousarray(np.swapaxes(nsc[1], 1, 2))))
        for name, score in (('p1_nu_scatter_rate', 'nu-scatter'), ('p1_scatter_rate', 'scatter')):
            p1 = q[f'p1/{score}']
            put(name, (p1[0][:, :, 1].copy(), p1[1][:, :, 1].copy()))
    return a


# the keys rz_layout_arrays returns (E4(e) compares each); 'D' and 'scatter' of
# a Z replica are its openmc.mgxs forms (moved by apply_d4_prime)
RZ_LAYOUT_KEYS = ('D', 'D_variant', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'inverse_velocity',
                  'chi_prompt', 'flux', 'sigma_a_flux', 'nu_sigma_f_flux', 'scatter_flux',
                  'scatter', 'beta_region', 'lambda_region', 'nu_fission_rate',
                  'chi_denominator', 'fission_production', 'v')
RZ_D4_KEYS = ('nu_scatter_rate', 'p1_nu_scatter_rate', 'p1_scatter_rate')
RZ_Z_NAME = {'D': 'D_openmc_mgxs', 'scatter': 'scatter_openmc_mgxs'}


def ring_sum(arr, nr: int, quadrature: bool = False) -> np.ndarray:
    """An RZ array over regions r = iz nr + ir (first axis) summed over the
    rings: (N_z, ...) (quadrature: sqrt of the sum of squares, for a std)."""
    a = np.asarray(arr, dtype=float)
    _require(a.shape[0] % nr == 0, f'ring_sum: {a.shape[0]} regions are not N_z x {nr}')
    b = a.reshape((a.shape[0] // nr, nr) + a.shape[1:])
    return np.sqrt((b ** 2).sum(axis=1)) if quadrature else b.sum(axis=1)


def e4e_compare(got, want) -> dict:
    """E4(e)'s comparison: the non-finite entries must sit at the same
    places with the same values (e.g. v = inf where a group has no flux);
    over the finite ones max|got - want| / max|want| (abs-max denominator)."""
    g, w = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    _require(g.shape == w.shape, f'E4(e): shapes differ {g.shape} vs {w.shape}')
    nf = ~np.isfinite(w)
    same_nf = bool(np.array_equal(nf, ~np.isfinite(g))
                   and np.array_equal(g[nf], w[nf], equal_nan=True))
    fin = ~nf
    rel = rel_absmax(g[fin], w[fin]) if fin.any() else 0.0
    return {'rel': rel if same_nf else math.inf, 'n_nonfinite': int(nf.sum()),
            'nonfinite_equal': same_nf}


def e4b_rz(z_vals, rz_vals, nr: int) -> float:
    """E4(b) of an msre-c3 export (D7): the RZ values summed over the rings
    (z_per_row 1) against the Z slices; per group the abs-max relative
    difference (denominator the Z values), the largest over groups."""
    z = np.asarray(z_vals, dtype=float)
    rz = ring_sum(rz_vals, nr)
    _require(rz.shape == z.shape, f'E4(b): RZ ring sums {rz.shape} vs Z {z.shape}')
    return max(rel_absmax(rz[:, g], z[:, g]) for g in range(z.shape[1]))


def e4e_replica(rep: dict, nr: int) -> dict:
    """E4(e) of one replica (D7): (1) every raw RZ tally (role/score)
    summed over the rings against the Z tally it mirrors (means); (2) the
    D4 arrays (rz_layout_arrays) of the ring-summed RZ tallies against the
    Z library's layout_arrays and d4_raw_arrays (means; 'D' and 'scatter'
    against the Z openmc.mgxs forms), every structure, key and group over
    the 192 slices. Each by e4e_compare (relative to max|Z|)."""
    tallies = {}
    for role in RZ_ROLE_ORDER:
        for score in RZ_ROLES[role][0]:
            tallies[f'{role}/{score}'] = e4e_compare(
                ring_sum(rep[f'RZT/{role}/{score}'], nr), rep[f'ZT/{role}/{score}'])
    raw = rz_raw(rep, nr=nr)
    arrays = {}
    for s in STRUCTURES:
        a = rz_layout_arrays(raw, s)
        for k in RZ_LAYOUT_KEYS + (RZ_D4_KEYS if s == TALLIED else ()):
            arrays[f'{s}/{k}'] = e4e_compare(a[k], rep[f'Z/{s}/{RZ_Z_NAME.get(k, k)}'])
    mx = max(x['rel'] for x in list(tallies.values()) + list(arrays.values()))
    return {'tallies': tallies, 'arrays': arrays, 'max': mx}


def e4e_plane(reps: list, plane_npz: dict, k0: int, k1: int, nr: int) -> dict:
    """E4(e)'s third part (D7): D_J,z formed from the ring-summed RZ
    moments (replica-summed, condensed, PLANE_RULES) against plane/plane.npz's
    D_J, per structure over the kept slices k0..k1 and every group where both
    are finite (relative to max|plane D_J| there)."""
    kept = np.arange(int(k0), int(k1) + 1)
    out = {}
    for s in STRUCTURES:
        groups = coarse_map(TALLIED, s)
        tot = None
        for r in reps:
            f = rz_plane_fine(r)
            m = {k: coarse_sum(ring_sum(f[k], nr)[kept], groups, axis=1) for k in ('J', 'T', 'S1')}
            tot = m if tot is None else {k: tot[k] + m[k] for k in m}
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            dj = 1.0 / (3.0 * ((tot['T'] - tot['S1']) / tot['J']))
        want = np.asarray(plane_npz[f'{s}__D_J'], dtype=float)
        both = np.isfinite(dj) & np.isfinite(want)
        out[s] = {'rel': rel_absmax(dj[both], want[both]) if both.any() else 0.0,
                  'n_compared': int(both.sum()), 'n_total': int(want.size)}
    return {'structures': out, 'max': max(x['rel'] for x in out.values())}


def rz_plane_fine(rep: dict, key: str = 'RZT') -> dict:
    """The raw plane moments of one replica from its RZ moments and P1
    scatter tallies (rz_raw keys 'moments/flux', 'moments/total',
    'p1sc/nu-scatter' under key/), CASMO-8 msrnoise order, (R, G) each with
    the batch std of J, T and S1: J (flux bin 2), T (total bin 2), S1 (the
    P1 scatter bin 2 summed over every incoming group, plane_s1), M00, M20."""
    def pair(name):
        return np.asarray(rep[f'{key}/{name}'], dtype=float), np.asarray(
            rep[f'{key}/{name}_std'], dtype=float)
    q = rz_raw_msrnoise({k: pair(k) for k in ('moments/flux', 'moments/total',
                                              'p1sc/nu-scatter')})
    oz, b0, b6 = SH_BIN['Omega_z'], SH_BIN['M00'], SH_BIN['M20']
    mf, mt, p1 = q['moments/flux'], q['moments/total'], q['p1sc/nu-scatter']
    # p1sc [r, from, to, bin] -> S1[r, g] = sum over every incoming h of [to g, from h]
    s1 = np.swapaxes(p1[0][..., oz], 1, 2).sum(axis=2)
    s1s = np.sqrt((np.swapaxes(p1[1][..., oz], 1, 2) ** 2).sum(axis=2))
    return {'J': mf[0][..., oz], 'J_std': mf[1][..., oz], 'T': mt[0][..., oz],
            'T_std': mt[1][..., oz], 'S1': s1, 'S1_std': s1s,
            'M00': mf[0][..., b0], 'M20': mf[0][..., b6]}


RZ_MOMENTS = ('J', 'T', 'S1', 'M00', 'M20')


def radial_fallback(D, D_std, D_reps, sigma_t, sigma_t_std, rse_max: float = PLANE_RSE_MAX):
    """D5 (OQ-21, the radial D): in a cell and group where the pooled D4' D
    is not finite and > 0, or (two or more replicas, D_reps the per-replica
    D4' values) its replica relative standard error exceeds rse_max, D =
    1/(3 sigma_t), D_std = D sigma_t_std / sigma_t. Returns (D, D_std,
    mask D_fallback)."""
    D, Ds = np.asarray(D, dtype=float), np.asarray(D_std, dtype=float)
    st, sts = np.asarray(sigma_t, dtype=float), np.asarray(sigma_t_std, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        bad = ~(np.isfinite(D) & (D > 0))
        if len(D_reps) >= 2:
            rse = replica_se(D_reps) / np.abs(D)
            bad = bad | ~(rse <= rse_max)
        fb = 1.0 / (3.0 * st)
        fb_std = fb * sts / st
    return np.where(bad, fb, D), np.where(bad, fb_std, Ds), bad


def axial_d(per: list, sigma_t, sigma_t_std, nr: int, j_frac: float = PLANE_J_FRAC,
            rse_max: float = PLANE_RSE_MAX) -> dict:
    """D6 (OQ-21 per direction, OQ-23 'interpolate'): the axial D of the
    kept RZ cells of one structure from per-replica moments (per: dicts of
    J, T, S1 (R_kept, G) and J_std, T_std, S1_std; R_kept = n_kept x nr,
    region iz nr + ir). Pooled as PLANE_RULES: Sigma_tr,J = (T - S1) / J of
    the replica-summed moments, D_J = 1 / (3 Sigma_tr,J), D_J_std the
    replica se of the per-replica D_J (NaN for one replica), J_z the
    replica mean. Unresolved: Sigma_tr,J not finite or <= 0; |J_z| <
    j_frac max over the kept slices of |J_z| of the same ring and group;
    n >= 2 and D_J_std / |D_J| > rse_max. D_z: D_J where resolved; else
    1 / (3 Sigma_tr,J,interp), Sigma_tr,J interpolated linearly over the
    slice index within the ring and group from the resolved slices (the
    nearest resolved value at the ends; numpy.interp), D_z_interp, with
    D_z_std = D_z x the larger relative se of the one or two resolved
    values used; a ring and group without a resolved slice, or an
    interpolated Sigma_tr,J not finite and > 0, D_z = 1/(3 sigma_t) with
    D_std's rule (D_z_fallback). The relative se of a resolved value is
    D_J_std / |D_J| for n >= 2; for one replica (no replica se) the batch
    standard deviation by tally arithmetic (D_J_std_batch: the moments'
    batch stds, sums in quadrature, the ratio's relative errors in
    quadrature)."""
    n = len(per)
    _require(n >= 1, 'axial_d needs a replica')
    tot = {k: np.sum(np.stack([np.asarray(p[k], dtype=float) for p in per]), axis=0)
           for k in ('J', 'T', 'S1')}
    var = {k: np.sum(np.stack([np.asarray(p[k + '_std'], dtype=float) ** 2 for p in per]),
                     axis=0) for k in ('J', 'T', 'S1')}
    R, G = tot['J'].shape
    _require(R % nr == 0, f'axial_d: {R} cells are not n_kept x {nr}')
    nk = R // nr
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        tr = (tot['T'] - tot['S1']) / tot['J']
        DJ = 1.0 / (3.0 * tr)
        per_DJ = [1.0 / (3.0 * ((np.asarray(p['T'], dtype=float) - np.asarray(p['S1'], dtype=float))
                                / np.asarray(p['J'], dtype=float))) for p in per]
        DJ_std = replica_se(per_DJ)
        num = tot['T'] - tot['S1']
        rel_b = np.sqrt((var['T'] + var['S1']) / num ** 2 + var['J'] / tot['J'] ** 2)
        DJ_std_batch = np.abs(DJ) * rel_b
        Jz = tot['J'] / n
        Jz_std = replica_se([np.asarray(p['J'], dtype=float) for p in per])
        absJ = np.abs(Jz).reshape(nk, nr, G)
        ring_max = absJ.max(axis=0)                                  # (nr, G)
        bad_tr = ~(np.isfinite(tr) & (tr > 0))
        bad_j = (absJ < j_frac * ring_max[None, :, :]).reshape(R, G)
        if n >= 2:
            bad_se = ~(DJ_std / np.abs(DJ) <= rse_max)
        else:
            bad_se = np.zeros((R, G), dtype=bool)
        mask = bad_tr | bad_j | bad_se
        rse_used = (DJ_std if n >= 2 else DJ_std_batch) / np.abs(DJ)
        st, sts = np.asarray(sigma_t, dtype=float), np.asarray(sigma_t_std, dtype=float)
        fb = 1.0 / (3.0 * st)
        fb_std = fb * sts / st
    tr3, m3, rse3 = tr.reshape(nk, nr, G), mask.reshape(nk, nr, G), rse_used.reshape(nk, nr, G)
    tri = np.array(tr3, copy=True)
    rse_i = np.full((nk, nr, G), np.nan)
    interp = np.zeros((nk, nr, G), dtype=bool)
    k = np.arange(nk, dtype=float)
    for ir in range(nr):
        for g in range(G):
            ok = ~m3[:, ir, g]
            un = m3[:, ir, g]
            if not un.any():
                continue
            if not ok.any():
                tri[:, ir, g] = np.nan
                continue
            ko = np.nonzero(ok)[0]
            ku = np.nonzero(un)[0]
            tri[ku, ir, g] = np.interp(k[ku], k[ko], tr3[ko, ir, g])
            interp[ku, ir, g] = True
            for kk in ku:          # the one or two resolved values np.interp uses
                lo, hi = ko[ko < kk], ko[ko > kk]
                used = ([lo[-1]] if lo.size else []) + ([hi[0]] if hi.size else [])
                rse_i[kk, ir, g] = max(rse3[j, ir, g] for j in used)
    tri, rse_i, interp = tri.reshape(R, G), rse_i.reshape(R, G), interp.reshape(R, G)
    with np.errstate(divide='ignore', invalid='ignore'):
        Dz_i = 1.0 / (3.0 * tri)
    good_i = interp & np.isfinite(tri) & (tri > 0)
    fallback = mask & ~good_i
    Dz = np.where(~mask, DJ, np.where(good_i, Dz_i, fb))
    std_used = DJ_std if n >= 2 else DJ_std_batch
    Dz_std = np.where(~mask, std_used, np.where(good_i, Dz_i * rse_i, fb_std))
    return {'D_J': DJ, 'D_J_std': DJ_std, 'D_J_std_batch': DJ_std_batch, 'Sigma_tr_J': tr,
            'Sigma_tr_J_interp': tri, 'J_z': Jz, 'J_z_std': Jz_std, 'J_z_ring_max': ring_max,
            'unresolved': mask, 'unresolved_sigma_tr': bad_tr, 'unresolved_J': bad_j,
            'unresolved_se': bad_se, 'D_z': Dz, 'D_z_std': Dz_std,
            'D_z_interp': mask & good_i, 'D_z_fallback': fallback}

def e10_identities(rep: dict, k0: int, k1: int) -> dict:
    """E10 (card P4c1 G4) on one replica's arrays: I1 the moments' flux bin 0
    against the Z 'total' MGXS tracklength flux, I2 its total bin 0 against
    that MGXS's total rate, I3 the P1 scatter bin 0 against the 'nu-scatter
    matrix' P0 rate (relative abs-max per group or (to, from) pair over the
    slices, the worst judged; tolerances E10_TOL); I4 |sum L - (L_global -
    L_ax)| <= 1e-9 L_global, L_ax = -sum_g J[0] + sum_g J[Nz] (the Z
    mesh-surface net currents at the end faces); I5 L >= 0 in every bin and
    M00 > 0 in every kept slice k0..k1 and group."""
    mf = np.asarray(rep['PL/moments_flux'], dtype=float)
    mt = np.asarray(rep['PL/moments_total'], dtype=float)
    p1 = np.asarray(rep['PL/p1_scatter'], dtype=float)
    L = np.asarray(rep['PL/radial_current'], dtype=float)
    phi = np.asarray(rep[f'Z/{TALLIED}/flux'], dtype=float)
    tot = np.asarray(rep['PL/ref_total_rate'], dtype=float)
    nsr = np.asarray(rep[f'Z/{TALLIED}/nu_scatter_rate'], dtype=float)
    G = phi.shape[1]
    b0 = SH_BIN['M00']
    i1 = [rel_absmax(mf[:, g, b0], phi[:, g]) for g in range(G)]
    i2 = [rel_absmax(mt[:, g, b0], tot[:, g]) for g in range(G)]
    i3 = [[rel_absmax(p1[:, a, b, b0], nsr[:, a, b]) for b in range(G)] for a in range(G)]
    Lg = float(np.asarray(rep['CE/leakage'], dtype=float)[0])
    J = np.asarray(rep[f'Z/{TALLIED}/axial_current'], dtype=float)
    L_ax = float(-J[0].sum() + J[-1].sum())
    sum_L = float(L.sum())
    d4 = abs(sum_L - (Lg - L_ax))
    M00 = mf[int(k0):int(k1) + 1, :, b0]
    out = {
        'I1': {'per_group': i1, 'max': float(max(i1)), 'tol': E10_TOL['I1'],
               'pass': bool(max(i1) <= E10_TOL['I1'])},
        'I2': {'per_group': i2, 'max': float(max(i2)), 'tol': E10_TOL['I2'],
               'pass': bool(max(i2) <= E10_TOL['I2'])},
        'I3': {'per_pair_to_from': i3, 'max': float(max(max(r) for r in i3)),
               'tol': E10_TOL['I3'], 'pass': bool(max(max(r) for r in i3) <= E10_TOL['I3'])},
        'I4': {'sum_L': sum_L, 'L_global': Lg, 'L_ax': L_ax, 'L_global_minus_L_ax': Lg - L_ax,
               'abs_diff': d4, 'rel_to_L_global': d4 / Lg if Lg > 0 else math.inf,
               'tol_rel_L_global': E10_TOL['I4'],
               'pass': bool(Lg > 0 and d4 <= E10_TOL['I4'] * Lg)},
        'I5': {'L_min': float(L.min()), 'n_L_negative': int(np.sum(~(L >= 0))),
               'M00_min_kept': float(M00.min()), 'n_M00_not_positive_kept': int(np.sum(~(M00 > 0))),
               'kept': [int(k0), int(k1)],
               'pass': bool(np.all(L >= 0) and np.all(M00 > 0))},
    }
    out['pass'] = all(out[k]['pass'] for k in ('I1', 'I2', 'I3', 'I4', 'I5'))
    return out


def _band(x: float, lo: float, hi: float, names=('negligible', 'stated', 'stop')) -> str:
    """Reading of a reported value: names[0] when x <= lo, names[1] when
    lo < x <= hi, names[2] above hi or not finite."""
    if x is None or not math.isfinite(float(x)):
        return names[2]
    return names[0] if x <= lo else names[1] if x <= hi else names[2]


def _pooled_std(stds) -> float:
    s = np.asarray(stds, dtype=float)
    return float(np.sqrt((s ** 2).sum()) / s.size)


def _rse(values) -> float:
    """Replica standard error of a scalar (replica_se; NaN for one replica)."""
    return float(replica_se([float(v) for v in values]))


def reported_truncation_faces(reps: list, k0: int, k1: int) -> dict:
    """R4(a2) (P3 addendum; reported): per truncation face the CE net OUTWARD
    current summed over groups, per source neutron (the Z mesh's CASMO-8
    axial_current, net +z on faces 0..Nz): -J at face k0, +J at face k1 + 1;
    the replica mean, the pooled batch std (quadrature over groups) and the
    replica se; Delta rho_T = 1e5 (J_out,k0 + J_out,k1+1) / k_combined pcm
    (<= 50 negligible, above stated); the CASMO-2 reduced-absorption rate
    fraction outside the kept slices (sigma_a x its weighting flux, replica
    mean rates)."""
    J = [np.asarray(r[f'Z/{TALLIED}/axial_current'], dtype=float) for r in reps]
    Js = [np.asarray(r[f'Z/{TALLIED}/axial_current_std'], dtype=float) for r in reps]
    k = np.array([float(r['CE/k_combined'][0]) for r in reps])
    bot = np.array([-j[k0].sum() for j in J])
    top = np.array([j[k1 + 1].sum() for j in J])
    bot_s = [float(np.sqrt((s[k0] ** 2).sum())) for s in Js]
    top_s = [float(np.sqrt((s[k1 + 1] ** 2).sum())) for s in Js]
    kc = float(k.mean())
    both = bot + top
    drho = 1e5 * float(both.mean()) / kc
    rate = np.stack([np.asarray(r[f'Z/{R7_STRUCTURE}/sigma_a'], dtype=float)
                     * np.asarray(r[f'Z/{R7_STRUCTURE}/sigma_a_flux'], dtype=float)
                     for r in reps]).mean(axis=0)
    kept = np.arange(k0, k1 + 1)
    tot = rate.sum()
    return {'faces': [int(k0), int(k1) + 1],
            'J_out_per_source': [float(bot.mean()), float(top.mean())],
            'J_out_batch_std': [_pooled_std(bot_s), _pooled_std(top_s)],
            'J_out_replica_se': [_rse(bot), _rse(top)],
            'delta_rho_T_pcm': drho,
            'delta_rho_T_batch_std_pcm': 1e5 * math.hypot(_pooled_std(bot_s),
                                                          _pooled_std(top_s)) / kc,
            'delta_rho_T_replica_se_pcm': 1e5 * _rse(both) / kc,
            'reading': 'negligible' if drho <= R4A2_NEGLIGIBLE_PCM else 'stated',
            'absorption_fraction_outside': {
                'structure': R7_STRUCTURE, 'per_group': dropped_fraction(rate, kept),
                'total': float(1.0 - rate[kept].sum() / tot) if tot > 0 else 0.0},
            'k_combined': kc, 'reported': True,
            'rule': 'R4(a2): -J (face k0) and +J (face k1 + 1), CE net +z current summed over '
                    'groups per source neutron; Delta rho_T = 1e5 (J_out,k0 + J_out,k1+1) / '
                    'k_combined, read <= 50 pcm negligible, above stated'}


def reported_leakage(reps: list) -> dict:
    """R4(b)' (P3 addendum; reported, with a stop): L the CE global leakage
    per source neutron, L_ax the net outward current through the Z-mesh end
    faces (faces 0 and Nz: -J[0] + J[Nz], summed over groups), L_rad = L -
    L_ax; Delta rho_L = 1e5 L_rad / k_combined pcm, read <= 100 negligible,
    100-500 stated, above 500 stop; replica means, pooled batch stds and
    replica se."""
    L = np.array([float(r['CE/leakage'][0]) for r in reps])
    Ls = [float(r['CE/leakage'][1]) for r in reps]
    J = [np.asarray(r[f'Z/{TALLIED}/axial_current'], dtype=float) for r in reps]
    Js = [np.asarray(r[f'Z/{TALLIED}/axial_current_std'], dtype=float) for r in reps]
    ax = np.array([-j[0].sum() + j[-1].sum() for j in J])
    ax_s = [float(np.sqrt((s[0] ** 2).sum() + (s[-1] ** 2).sum())) for s in Js]
    rad = L - ax
    rad_s = [math.hypot(a, b) for a, b in zip(Ls, ax_s)]
    kc = float(np.mean([float(r['CE/k_combined'][0]) for r in reps]))
    drho = 1e5 * float(rad.mean()) / kc
    return {'L': float(L.mean()), 'L_ax': float(ax.mean()), 'L_rad': float(rad.mean()),
            'batch_std': {'L': _pooled_std(Ls), 'L_ax': _pooled_std(ax_s),
                          'L_rad': _pooled_std(rad_s)},
            'replica_se': {'L': _rse(L), 'L_ax': _rse(ax), 'L_rad': _rse(rad)},
            'delta_rho_L_pcm': drho, 'delta_rho_L_batch_std_pcm': 1e5 * _pooled_std(rad_s) / kc,
            'delta_rho_L_replica_se_pcm': 1e5 * _rse(rad) / kc,
            'reading': _band(drho, *R4B_BANDS_PCM), 'stop_for_owner': bool(
                not math.isfinite(drho) or drho > R4B_BANDS_PCM[1]),
            'k_combined': kc, 'reported': True,
            'rule': "R4(b)': L_ax = -J[0] + J[Nz] (Z-mesh end faces), L_rad = L - L_ax, "
                    'Delta rho_L = 1e5 L_rad / k_combined; <= 100 pcm negligible, <= 500 '
                    'stated, above 500 stop for the owner'}


def reported_precision(record: dict, variants: dict, reps: list, fission_unit_total,
                       k0: int) -> dict:
    """R7' (P3 addendum; reported, with a stop). Scope: the Z slices with >=
    FUELED_MIN of the fission production (fission_unit_total over the full
    Z mesh; slice k is record region k - k0), CASMO-2, every group; x = the
    record surrogate's _std / |value| of nu_sigma_f, sigma_a, D and
    scatter[1, 0] (D4'): <= 2e-3 precise, 2e-3 < x <= 5e-3 stated (listed),
    above 5e-3 stop. Beside it: the replica-spread relative se (sample sd
    ddof 1 over the per-replica coefficients / sqrt(n) / |mean|; NaN for one
    replica) and x of the openmc.mgxs D and scatter[1, 0] (variants).
    record: {name: value} and {name + '_std'} of the record artifact;
    variants: {'D', 'D_std', 'scatter', 'scatter_std'} of the variant."""
    fu = np.asarray(fission_unit_total, dtype=float)
    slices = np.nonzero(fu >= FUELED_MIN)[0]
    idx = slices - int(k0)
    n_reg = np.asarray(record['nu_sigma_f']).shape[0]
    _require(idx.size > 0 and idx.min() >= 0 and idx.max() < n_reg,
             f'R7: fueled slices {slices.tolist()} are not all kept (k0 {k0}, {n_reg} regions)')

    def pick(a, name):
        a = np.asarray(a, dtype=float)
        return a[:, 1, 0][idx][:, None] if name == 'scatter[1,0]' else a[idx]
    out = {'structure': R7_STRUCTURE, 'fueled_slices': slices.tolist(), 'bands': list(R7_BANDS),
           'coefficients': {}, 'reported': True,
           'rule': "R7': x = record _std / |value| on the fueled slices (>= 1e-3 of the fission "
                   'production), CASMO-2, every group: <= 2e-3 precise, <= 5e-3 stated (listed), '
                   'above 5e-3 stop for the owner'}
    stop = False
    for name, field in (('nu_sigma_f', 'nu_sigma_f'), ('sigma_a', 'sigma_a'), ('D', 'D'),
                        ('scatter[1,0]', 'scatter')):
        v, sd = pick(record[field], name), pick(record[field + '_std'], name)
        with np.errstate(divide='ignore', invalid='ignore'):
            x = sd / np.abs(v)
        per = np.stack([pick(np.asarray(r[f'Z/{R7_STRUCTURE}/{field}'], dtype=float)
                             [int(k0):int(k0) + n_reg], name) for r in reps])
        if per.shape[0] >= 2:
            with np.errstate(divide='ignore', invalid='ignore'):
                spread = per.std(axis=0, ddof=1) / math.sqrt(per.shape[0]) / np.abs(per.mean(0))
            spread_max = float(np.max(spread))
        else:
            spread_max = math.nan
        stated = [{'slice': int(slices[i]),
                   'group': '1 <- 0' if name == 'scatter[1,0]' else int(g), 'x': float(x[i, g])}
                  for i, g in zip(*np.nonzero((x > R7_BANDS[0]) & (x <= R7_BANDS[1])))]
        bad = ~(x <= R7_BANDS[1])
        stop = stop or bool(bad.any())
        c = {'x_max': float(np.max(x)), 'reading': _band(float(np.max(x)), *R7_BANDS,
                                                         names=('precise', 'stated', 'stop')),
             'n_tests': int(x.size), 'n_stated': len(stated), 'stated': stated,
             'n_stop': int(bad.sum()), 'replica_spread_rel_se_max': spread_max}
        if field in ('D', 'scatter'):
            vv, vs = pick(variants[field], name), pick(variants[field + '_std'], name)
            with np.errstate(divide='ignore', invalid='ignore'):
                c['x_max_openmc_mgxs'] = float(np.max(vs / np.abs(vv)))
        out['coefficients'][name] = c
    out['stop_for_owner'] = stop
    return out


def b1_replica_spread(residuals) -> dict:
    """B1 with the replica-spread se (reported beside R2): Z = mean_r(r) /
    (sd_r(r; ddof 1) / sqrt(n)) per region and group; NaN for one replica."""
    r = np.stack([np.asarray(x, dtype=float) for x in residuals])
    n = r.shape[0]
    if n < 2:
        return {'n_replicas': n, 'max_abs_Z': None, 'n_above_z_crit': None,
                'note': 'one replica: no replica-spread se'}
    se = r.std(axis=0, ddof=1) / math.sqrt(n)
    with np.errstate(divide='ignore', invalid='ignore'):
        Z = np.where(se > 0, r.mean(axis=0) / np.where(se > 0, se, 1.0),
                     np.where(r.mean(axis=0) == 0, 0.0, np.inf))
    zc = z_crit(int(Z.size))
    return {'n_replicas': n, 'm': int(Z.size), 'z_crit': zc,
            'max_abs_Z': float(np.max(np.abs(Z))), 'n_above_z_crit': int(np.sum(np.abs(Z) > zc))}


def _finite_list(a) -> list:
    """A float array as nested lists with non-finite entries as None (JSON)."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        return float(a) if math.isfinite(float(a)) else None
    return [_finite_list(x) for x in a]


def msre_a5(ed: Path, ex: dict, sets: dict, reported: dict, profile) -> dict:
    """A5 of card P6a (reported, not judged; an msre-c2 export): k_combined
    against MSRE P3's kbar (z = |k - kbar| / sqrt(sd_k^2 + se_P3^2), sd_k the
    export's [mean, sd] of k_combined); the kept range k0..k1 (absolute Z
    slice indices), z_lo, z_hi and the slab length L = z_hi - z_lo; the
    dropped flux fraction per structure and group (D5); L, L_ax and L_rad of
    R4(b)'; the fueled slices (>= FUELED_MIN of the fission production,
    R7') and the salt-free kept slices (nu_sigma_f exactly 0 in every
    CASMO-8 group of the 'z' set); D_J / D4' per kept slice and CASMO-2 group
    (plane/plane.npz D_J over the 'z' set's D; resolved slices summarized)
    and the unresolved counts per structure and group; the primary flow
    map's u and tau_L = 25.2 s - L / u (MSRE_FLOW)."""
    pr = _prof(profile)
    k, k_sd = (float(x) for x in ex['ce_reference']['k_combined'])
    kb, kse = MSRE_P3_K['kbar'], MSRE_P3_K['se']
    tz = ex['truncation']['z']
    k0, k1 = int(tz['k0']), int(tz['k1'])
    L = float(tz['z_hi_cm']) - float(tz['z_lo_cm'])
    z8 = sets[('z', TALLIED)]
    nsf = np.asarray(z8.nu_sigma_f, dtype=float)
    salt_free = (np.nonzero(np.all(nsf == 0.0, axis=1))[0] + k0).tolist()
    fueled = [int(x) for x in reported['R7_prime']['fueled_slices']]
    pm = ex['plane_moments']
    with np.load(ed / pm['file'], allow_pickle=False) as z:
        DJ = np.asarray(z[f'{R7_STRUCTURE}__D_J'], dtype=float)
        un = np.asarray(z[f'{R7_STRUCTURE}__unresolved'], dtype=bool)
    D4 = np.asarray(sets[('z', R7_STRUCTURE)].D, dtype=float)
    _require(DJ.shape == D4.shape == un.shape, f'A5: D_J {DJ.shape}, D {D4.shape}, mask {un.shape}')
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = DJ / D4
    per_group = []
    for g in range(ratio.shape[1]):
        ok = ~un[:, g] & np.isfinite(ratio[:, g])
        v = ratio[ok, g]
        per_group.append({'group': g, 'n_resolved': int(ok.sum()), 'n_unresolved': int(un[:, g].sum()),
                          'median': float(np.median(v)) if v.size else None,
                          'min': float(v.min()) if v.size else None,
                          'max': float(v.max()) if v.size else None,
                          'unresolved_slices': (np.nonzero(un[:, g])[0] + k0).tolist()})
    u = MSRE_FLOW['core_length_cm'] / MSRE_FLOW['tau_core_s']
    tau_L = MSRE_FLOW['tau_total_s'] - L / u
    lk = reported['R4b_prime']
    _, dims, ll, ur, _ = pr['meshes']['Z']
    return {
        'reported': True, 'note': 'pilot statistics, not of record (card P6a A5)',
        'k': {'k_combined': [k, k_sd], 'kbar_P3': kb, 'se_P3': kse, 'source': MSRE_P3_K['source'],
              'z': abs(k - kb) / math.hypot(k_sd, kse),
              'rule': 'z = |k_combined - kbar| / sqrt(sd^2 + se_P3^2), sd the export\'s '
                      'k_combined[1] (the batch standard deviations pooled over replicas, '
                      'sqrt(sum sd_r^2)/n); the sample sd over replicas is '
                      'k_combined_replica_sd'},
        'kept': {'k0': k0, 'k1': k1, 'n_kept': k1 - k0 + 1, 'n_slices': int(dims[2]),
                 'dz_cm': (ur[2] - ll[2]) / dims[2], 'z_lo_cm': float(tz['z_lo_cm']),
                 'z_hi_cm': float(tz['z_hi_cm']), 'slab_length_cm': L,
                 'x_rule': 'slab coordinate x = z - z_lo'},
        'dropped_flux_fraction': tz['dropped_flux_fraction'],
        'leakage': {k_: lk[k_] for k_ in ('L', 'L_ax', 'L_rad', 'delta_rho_L_pcm', 'reading')},
        'fueled_slices': {'slices': fueled, 'n': len(fueled), 'n_kept': sum(
            k0 <= s_ <= k1 for s_ in fueled), 'rule': f'>= {FUELED_MIN} of the fission production'},
        'salt_free_kept_slices': {'slices': salt_free, 'n': len(salt_free),
                                  'rule': 'a kept slice with nu_sigma_f = 0 in every group '
                                          f'({TALLIED} z set) holds no salt'},
        'D_J_over_D4prime': {'structure': R7_STRUCTURE, 'per_group': per_group,
                             'per_kept_slice': _finite_list(ratio),
                             'rule': "plane/plane.npz D_J over the 'z' set's D (D4'); summaries "
                                     'over the resolved slices'},
        'unresolved_counts_per_group': pm['unresolved_counts_per_group'],
        'flow_map': {'u_cm_per_s': u, 'tau_L_s': tau_L, 'tau_L_positive': bool(tau_L > 0),
                     'loop_return_fraction': 1.0, 'rule': MSRE_FLOW['rule']},
    }


def check_build(build: str) -> str:
    """build when it names one of BUILDS; ValueError otherwise (no fallback)."""
    _require(isinstance(build, str) and build in BUILDS,
             f'unknown build {build!r} (one of {list(BUILDS)}); a build is selected only by '
             'its name')
    return build


def run_build(record: dict) -> str:
    """The build a run record (mgxs_run.json) names: its 'build', or 'p7b2'
    for a record made before P3b (no 'build' key). The value is returned as
    recorded (an unknown name is for the caller to refuse)."""
    return record['build'] if 'build' in record else DEFAULT_BUILD


def build_record_entries(build: str, record: dict | None) -> dict:
    """The executable, libopenmc and printed-commit entries of a build record,
    read where that build's record holds them (BUILD_RECORD_LAYOUT): the
    P7b2 record's sha256.prefix_bin, sha256.prefix_lib and branch_head, the
    cluster record's top-level keys. A missing entry is None."""
    out = {}
    for k, path in BUILD_RECORD_LAYOUT[check_build(build)].items():
        v = record if isinstance(record, dict) else {}
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        out[k] = v
    return out


def pin_check(values: dict, xs_sha256: str | None, build_record_sha256: str | None,
              build_record: dict | None, build: str = DEFAULT_BUILD) -> dict:
    """The pins of the named build (OQ-6; P3b: BUILDS[build]): executable,
    libopenmc and printed commit (values, from tfm_provenance.binary_provenance),
    the cross-section file sha256, the build record sha256 and its
    executable/library/commit entries (read in that build's record layout).
    build 'p7b2' (the default) is the P3a check bit for bit, plus the build
    name and label in the record."""
    want = BUILDS[check_build(build)]
    got = {k: values.get(k) for k in BUILD_KEYS}
    rec = {'got': dict(got, cross_sections_sha256=xs_sha256,
                       build_record_sha256=build_record_sha256),
           'expected': dict(want), 'build': build, 'build_label': BUILD_LABELS[build]}
    bad = [k for k in BUILD_KEYS if got[k] != want[k]]
    if xs_sha256 != want['cross_sections_sha256']:
        bad.append('cross_sections_sha256')
    if want['build_record_sha256'] is None or build_record_sha256 != want['build_record_sha256']:
        bad.append('build_record_sha256')
    inner = build_record_entries(build, build_record)
    rec['build_record_entries'] = inner
    bad += [f'build_record.{k}' for k in BUILD_KEYS if inner[k] != want[k]]
    rec['unequal'] = bad
    rec['pass'] = not bad
    return rec


def build_record_check(build: str, path) -> dict:
    """The build record of the named build (export). p7b2: its sha256 equals
    PINS['build_record_sha256'] (the P3a check bit for bit; the pinned bytes
    fix its entries). necluster (P3b item 1): its sha256 equals the pinned
    cluster record's and its executable_sha256, libopenmc_sha256 and
    commit_hash_printed equal NECLUSTER_PINS. Refused (ValueError): no
    record, no pinned record, an unreadable or non-JSON cluster record, any
    inequality. Returns path, sha256 and (necluster) the entries."""
    want = BUILDS[check_build(build)]
    _require(path is not None, f'--build {build} needs its build record (--build-record)')
    p = Path(path)
    if build == DEFAULT_BUILD:
        sha = P.sha256(p)
        _require(sha == want['build_record_sha256'],
                 f'build record {path} sha256 {sha} is not the pinned one')
        return {'path': str(p.resolve()), 'sha256': sha, 'entries': None}
    _require(p.is_file(), f'build record {p} not found')
    sha = P.sha256(p)
    _require(want['build_record_sha256'] is not None,
             f'no build record is pinned for --build {build}')
    _require(sha == want['build_record_sha256'],
             f'build record {path} sha256 {sha} is not the pinned one')
    try:
        record = json.loads(p.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'build record {p} is not readable JSON: {exc}') from exc
    inner = build_record_entries(build, record)
    bad = [k for k in BUILD_KEYS if inner[k] != want[k]]
    _require(not bad, f'build record {p}: entries {bad} differ from the {build} pins')
    return {'path': str(p.resolve()), 'sha256': sha, 'entries': inner}


def deck_settings_check(root) -> dict:
    """The deck settings rule (the tools/tfm_b.py rule): an eigenvalue deck
    that sets none of REFUSED_DECK_TAGS; particles, batches and inactive are
    overridden (their deck values returned)."""
    _require(root.tag == 'settings', f'settings root is <{root.tag}>')
    _require((root.findtext('run_mode') or '').strip() == 'eigenvalue',
             'the deck settings are not an eigenvalue run')
    for tag in REFUSED_DECK_TAGS:
        _require(root.find(tag) is None,
                 f'deck settings already set <{tag}>; refusing to override')
    return {t: (root.findtext(t) or '').strip() or None for t in BUDGET_TAGS}


def _snapshot() -> dict:
    comms = subprocess.run(['ps', '-eo', 'comm'], capture_output=True,
                           text=True).stdout.splitlines()[1:]
    return {'checked': P.now(), 'runner_workers': sum('Runner.Worker' in c for c in comms),
            'openmc_processes': sum('openmc' in c for c in comms),
            'loadavg': list(os.getloadavg()), 'host': platform.node()}


def preflight(wait_s: float = PREFLIGHT['wait_s'], poll_s: float = PREFLIGHT['poll_s'],
              snapshot=_snapshot, sleep=time.sleep, clock=time.monotonic) -> dict:
    """F4.2 (the P7c1 rule): no Runner.Worker process (a CI job), 1-minute
    load < 2 (polled up to wait_s), no process whose name contains 'openmc'."""
    t0 = clock()
    polls = [snapshot()]
    while ((polls[-1]['loadavg'][0] >= PREFLIGHT['load_max']
            or polls[-1]['openmc_processes'] > 0) and polls[-1]['runner_workers'] == 0
           and clock() - t0 < wait_s):
        sleep(poll_s)
        polls.append(snapshot())
    last = polls[-1]
    rec = {'polls': polls[-5:], 'n_polls': len(polls), 'waited_s': clock() - t0,
           'rule': 'Runner.Worker = 0, 1-minute load < 2, no openmc process (F4.2)',
           'runner_workers': last['runner_workers'],
           'openmc_processes': last['openmc_processes'], 'load1': last['loadavg'][0]}
    rec['pass'] = bool(last['runner_workers'] == 0 and last['openmc_processes'] == 0
                       and last['loadavg'][0] < PREFLIGHT['load_max'])
    rec['ci_job'] = last['runner_workers'] > 0
    return rec


def _ps_uid_comm() -> list:
    """(uid, command name) of every process (ps -eo uid=,comm=)."""
    out = subprocess.run(['ps', '-eo', 'uid=,comm='], capture_output=True, text=True)
    _require(out.returncode == 0, f'ps exited with {out.returncode}: {out.stderr.strip()}')
    rows = []
    for line in out.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1]))
    return rows


def cluster_counts(rows, uid: int, names=CLUSTER_PREFLIGHT['own_names']) -> dict:
    """The cluster preflight's process counts from (uid, command name) rows:
    the running user's (uid) processes whose name contains each of names and
    their total (judged), the Runner.Worker processes and other users'
    openmc processes (recorded only)."""
    own = [c for u, c in rows if u == uid]
    return {'uid': int(uid),
            'own_blocking': {n: sum(n in c for c in own) for n in names},
            'own_blocking_total': sum(any(n in c for n in names) for c in own),
            'own_blocking_names': sorted({c for c in own if any(n in c for n in names)}),
            'runner_workers': sum('Runner.Worker' in c for _, c in rows),
            'other_users_openmc': sum(u != uid and 'openmc' in c for u, c in rows)}


def _cluster_snapshot(host_label: str | None = None) -> dict:
    """One cluster poll; 'host' is the worker label, never the host name
    (owner 2026-10-18)."""
    rec = cluster_counts(_ps_uid_comm(), os.getuid())
    rec.update({'checked': P.now(), 'loadavg': list(os.getloadavg()), 'host': host_label})
    return rec


def cluster_clear(snap: dict) -> bool:
    """The cluster rule on one snapshot: 1-minute load <= 32.0 and no blocking
    process of the running user (the 5- and 15-minute loads, Runner.Worker
    and other users' processes are not judged)."""
    return bool(snap['loadavg'][0] <= CLUSTER_PREFLIGHT['load_max']
                and snap['own_blocking_total'] == 0)


def cluster_preflight(wait_s: float = PREFLIGHT['wait_s'],
                      poll_s: float = CLUSTER_PREFLIGHT['poll_s'],
                      snapshot=None, sleep=time.sleep, clock=time.monotonic,
                      host_label: str | None = None) -> dict:
    """The necluster preflight (P3 addendum 2, P3b item 2): polls every poll_s
    up to wait_s until cluster_clear; every poll is recorded (with the load
    and the worker label host_label, never the host name). The rule text is
    recorded."""
    if snapshot is None:
        def snapshot():
            return _cluster_snapshot(host_label)
    t0 = clock()
    polls = [snapshot()]
    while not cluster_clear(polls[-1]) and clock() - t0 < wait_s:
        sleep(poll_s)
        polls.append(snapshot())
    last = polls[-1]
    return {'build': 'necluster', 'rule': CLUSTER_PREFLIGHT_RULE,
            'load_max': CLUSTER_PREFLIGHT['load_max'], 'poll_s': poll_s, 'wait_s': wait_s,
            'polls': polls, 'n_polls': len(polls), 'waited_s': clock() - t0,
            'load1': last['loadavg'][0], 'own_blocking': last['own_blocking'],
            'own_blocking_total': last['own_blocking_total'],
            'runner_workers': last['runner_workers'],
            'other_users_openmc': last['other_users_openmc'],
            'judged': ['load1', 'own_blocking_total'],
            'recorded_not_judged': ['runner_workers', 'other_users_openmc', 'loadavg[1:]'],
            'pass': cluster_clear(last), 'ci_job': False}


# owner rule 2026-10-18: no host name string in any record of a cluster run.
# The run record, its preflight polls and tools/tfm_b.py's run_info.json carry
# the worker label instead, beside the sha256 of the worker's env-probe record
# and of the site config; host_match (platform.node() equals that probe
# record's 'host', checked on the worker at run time) ties the label to it.
HOST_RULE = ('no host name in the records (owner 2026-10-18): host is the worker label; '
             "host_match = platform.node() equals the 'host' of the env-probe record whose "
             'sha256 is recorded, checked on the worker at run time; the site config sha256 '
             'names the worker list the label indexes')
_SHA256_RE = re.compile(r'[0-9a-f]{64}')


def host_identity(label, probe_path, site_config_sha256, node: str | None = None) -> dict:
    """The worker identity of a necluster run without its host name: the
    label (refused when empty or when it contains the host name or its first
    DNS label), the env-probe record's sha256 and file name, the site
    config sha256 (64 hex digits) and host_match. ValueError on a refusal;
    host_match False is returned for the caller to refuse."""
    node = platform.node() if node is None else node
    _require(isinstance(label, str) and label.strip() != '',
             '--build necluster needs --host-label (the worker label, e.g. "necluster worker 2")')
    names = {n for n in (node, node.split('.')[0]) if n}
    _require(not any(n.lower() in label.lower() for n in names),
             '--host-label must not contain the host name')
    _require(probe_path is not None, '--build necluster needs --host-probe (the env-probe record '
             'of this worker)')
    _require(isinstance(site_config_sha256, str) and _SHA256_RE.fullmatch(site_config_sha256),
             '--build necluster needs --site-config-sha256 (64 lower-case hex digits)')
    raw = Path(probe_path).read_bytes()
    try:
        probe = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'--host-probe is not a JSON record: {exc}') from exc
    host = probe.get('host') if isinstance(probe, dict) else None
    return {'label': label, 'host_probe_name': Path(probe_path).name,
            'host_probe_sha256': hashlib.sha256(raw).hexdigest(),
            'site_config_sha256': site_config_sha256,
            'host_match': bool(node) and host == node, 'rule': HOST_RULE}


class _NodeLabel:
    """Stands in for the platform module inside tools/tfm_b.py during a
    necluster run, so that its run_info.json records the worker label as
    'host' (node() returns the label; every other attribute is platform's)."""

    def __init__(self, label: str):
        self._label = label

    def node(self) -> str:
        return self._label

    def __getattr__(self, name):
        return getattr(platform, name)


def host_names(node: str | None = None) -> set:
    """The host name strings a necluster record must not hold: platform.node()
    and its first DNS label (non-empty)."""
    node = platform.node() if node is None else node
    return {n for n in (node, node.split('.')[0]) if n}


def host_scrub(text: str, names) -> tuple[str, int]:
    """text with every whole-token occurrence of a host name (no letter or
    digit beside it, or a backslash escape such as a JSON \\n before it;
    case-insensitive) replaced by '<host>', and the count. A guard: the
    necluster records are written so that the count is 0."""
    n = 0
    for name in sorted(names, key=len, reverse=True):
        pat = re.compile(r'(?:(?<![0-9A-Za-z])|(?<=\\[A-Za-z]))' + re.escape(name)
                         + r'(?![0-9A-Za-z])', re.I)
        text, k = pat.subn('<host>', text)
        n += k
    return text, n


# owner rule 2026-10-18 (as extended): a necluster record holds no host name,
# user name, home path or repository slug. Paths are written relative to the
# job (dispatch) directory, the OpenMC install prefix and the cross-section
# directory by their plan-file keys (card P3 addendum 2, tracked-text rule),
# any other home path as '<home>', the user as '<user>' and the host as
# '<host>'. tools/tfm_b.py's run_info.json and OpenMC's run_stdout.log are
# rewritten so; their raw bytes stay beside the run directory
# (<job>/raw_<run>/, never synced), with both sha256 recorded.
SITE_LABELS = {'prefix': 'cluster.prefix', 'xs_dir': 'cluster.xs_dir', 'home': '<home>'}


def _path_forms(p) -> list:
    if p is None:
        return []
    q = Path(p).expanduser()
    out = {os.path.abspath(q), str(q.resolve())}
    return sorted((x for x in out if x not in ('', '/')), key=len, reverse=True)


def site_labels(job_dir, binary=None, cross_sections=None, home=None) -> list:
    """(absolute prefix, label) pairs, longest prefix first: the job
    directory (label '' -- paths become relative to it, the directory itself
    '.'), the OpenMC install prefix (the binary's grandparent,
    'cluster.prefix'), the cross-section directory ('cluster.xs_dir') and the
    home directory ('<home>')."""
    pairs = [(f, '') for f in _path_forms(job_dir)]
    if binary is not None:
        b = Path(binary)
        pairs += [(f, SITE_LABELS['prefix']) for f in
                  dict.fromkeys(_path_forms(b.parent.parent) + _path_forms(b.resolve().parent.parent))]
    if cross_sections is not None:
        pairs += [(f, SITE_LABELS['xs_dir']) for f in _path_forms(Path(cross_sections).parent)]
    pairs += [(f, SITE_LABELS['home']) for f in _path_forms(home or os.path.expanduser('~'))]
    return sorted(dict.fromkeys(pairs), key=lambda kv: len(kv[0]), reverse=True)


def site_users() -> set:
    """The running user's name(s): the login name and $USER/$LOGNAME."""
    import getpass
    import pwd
    out = {getpass.getuser(), os.environ.get('USER') or '', os.environ.get('LOGNAME') or ''}
    try:
        out.add(pwd.getpwuid(os.getuid()).pw_name)
    except KeyError:
        pass
    return {u for u in out if u}


def site_scrub(text: str, pairs, users, names) -> tuple[str, dict]:
    """text with the site strings replaced (site_labels pairs, then the user
    names as '<user>' and the host names as '<host>', whole tokens, a
    backslash escape before counting as a boundary), and the counts."""
    counts = {'paths': 0, 'users': 0, 'hosts': 0}
    end = r'(?![0-9A-Za-z_.-])'
    for prefix, lab in pairs:
        if lab == '':
            text, k1 = re.subn(re.escape(prefix + '/'), '', text)
            text, k2 = re.subn(re.escape(prefix) + end, '.', text)
            counts['paths'] += k1 + k2
        else:
            text, k = re.subn(re.escape(prefix) + end, lab, text)
            counts['paths'] += k
    for u in sorted(users, key=len, reverse=True):
        if len(u) < 3:             # a short name only as a path component
            text, k = re.subn(re.escape('/' + u + '/'), '/<user>/', text)
        else:
            text, k = re.subn(r'(?:(?<![0-9A-Za-z])|(?<=\\[A-Za-z]))' + re.escape(u)
                              + r'(?![0-9A-Za-z])', '<user>', text, flags=re.I)
        counts['users'] += k
    text, counts['hosts'] = host_scrub(text, names)
    return text, counts


def site_scrub_file(path: Path, raw_dir: Path, pairs, users, names) -> dict:
    """Rewrite one run-directory file with site_scrub, its raw bytes kept
    in raw_dir (created; an existing raw copy is refused). Bytes that are not
    UTF-8 survive unchanged (surrogateescape)."""
    raw = path.read_bytes()
    raw_dir.mkdir(exist_ok=True)
    keep = raw_dir / path.name
    _require(not keep.exists(), f'{keep} exists')
    keep.write_bytes(raw)
    text, counts = site_scrub(raw.decode('utf-8', 'surrogateescape'), pairs, users, names)
    new = text.encode('utf-8', 'surrogateescape')
    tmp = path.with_name(path.name + '.partial')
    tmp.write_bytes(new)
    tmp.replace(path)
    return {'raw_sha256': hashlib.sha256(raw).hexdigest(),
            'sha256': hashlib.sha256(new).hexdigest(), 'replacements': counts}


def _site_context(run_dir, openmc_binary, cross_sections, job_dir=None) -> tuple:
    """(job directory, site_labels pairs, user names, host names) of a
    necluster run: the one scrub of run() and of main()'s output."""
    run_dir = Path(run_dir).resolve()
    job = Path(job_dir).resolve() if job_dir is not None else run_dir.parent
    return job, site_labels(job, openmc_binary, cross_sections), site_users(), host_names()


def _home_pairs() -> list:
    return [(f, SITE_LABELS['home']) for f in _path_forms(os.path.expanduser('~'))]


def _run_scrub(run_dir=None, openmc_binary=None, cross_sections=None, job_dir=None):
    """The text scrub of a necluster run's console output (main): run()'s
    site_scrub from the run's arguments; with no run directory, or when its
    context fails, the home directory, the user and the host names only
    (argparse errors)."""
    try:
        _require(run_dir is not None, 'no run directory')
        _, pairs, users, names = _site_context(run_dir, openmc_binary, cross_sections, job_dir)
    except Exception:  # noqa: BLE001  (the base scrub)
        pairs, users, names = _home_pairs(), site_users(), host_names()
    return lambda text: site_scrub(text, pairs, users, names)[0]


# REV-e4c75fe-01: the interrupted necluster run. GNU timeout at its limit
# sends SIGTERM (the shell sees 124); the run's handler raises Terminated so
# that the scrub and the record run inside --kill-after. SIGKILL cannot be
# handled in the process.
SIGKILL_NOTE = ('SIGKILL (timeout --kill-after, exit 137) cannot be handled in the process: '
                'the run directory then keeps the raw run_stdout.log and no mgxs_run.json; '
                'scrub it on the worker before any sync, or hold it for the owner (P3 '
                'procedure note)')
SIGTERM_RULE = ('a necluster run raises Terminated on its first SIGTERM (GNU timeout at its '
                'limit: exit 124) while OpenMC runs or before; OpenMC is killed and the run '
                'ends as a failed run (refused-<UTC>.json before OpenMC, else run_info.json '
                'and run_stdout.log scrubbed and mgxs_run.json written; exit 2); a later '
                'SIGTERM is recorded only. ' + SIGKILL_NOTE)


RUN_DESCRIPTION = (
    'Pins and preflight of the named build, then tools/tfm_b.py run; mgxs_run.json last. A '
    '--build necluster run records no site string (host, user, home path), and prints its '
    'messages and the written path scrubbed so. An interrupted necluster run (SIGTERM, which '
    'GNU timeout sends at its limit (exit 124), KeyboardInterrupt, SystemExit) ends as a '
    'failed run: before OpenMC a scrubbed refused-<UTC>.json, after it OpenMC killed, '
    'run_info.json and run_stdout.log scrubbed and mgxs_run.json written with the error; exit '
    '2. ' + SIGKILL_NOTE + '.')


class Terminated(BaseException):
    """A necluster run ended by SIGTERM (raised by its _SigtermGuard)."""


class _SigtermGuard:
    """The SIGTERM handler of a necluster run: while armed, the first SIGTERM
    disarms it and raises Terminated; every SIGTERM is recorded (UTC). run()
    disarms it once tools/tfm_b.py run has returned or raised, so that no
    SIGTERM interrupts the scrub and the record."""

    def __init__(self):
        self.armed, self.raised, self.received = True, False, []

    def __call__(self, signum, frame):
        self.received.append(P.now())
        if self.armed:
            self.armed, self.raised = False, True
            raise Terminated('SIGTERM received: the run is ended as killed (GNU timeout at '
                             'its limit exits 124)')


def _sigterm_note(rec: dict, guard) -> None:
    if guard is not None and guard.received:
        rec['sigterm'] = {'received_utc': list(guard.received), 'raised': guard.raised,
                          'rule': SIGTERM_RULE}


# ================================================================ openmc builders

def _mesh(openmc, key: str, profile=None):
    mid, dims, ll, ur, _ = (MESHES if profile is None else _prof(profile)['meshes'])[key]
    m = openmc.RegularMesh(mesh_id=mid, name=f'mgxs_surrogate_{key}')
    m.dimension, m.lower_left, m.upper_right = dims, ll, ur
    return m


def _geometry(run_or_deck: Path):
    """openmc Geometry from geometry.xml + materials.xml of a directory."""
    import openmc
    mats = openmc.Materials.from_xml(str(run_or_deck / 'materials.xml'))
    return openmc.Geometry.from_xml(str(run_or_deck / 'geometry.xml'), materials=mats)


def plane_tallies(openmc, z_mesh, efilter, profile=None) -> tuple:
    """The plane-moment tally set (P4c addendum; PLANE_KEYS order) on the Z
    mesh and the new LZ mesh (PLANE_MESH, explicit id 16; a profile's plane
    mesh and surfaces with profile, P6a). Returns (LZ mesh, [moments, P1
    scatter, radial leakage])."""
    pr = _prof(profile)
    mid, dims, ll, ur, _ = pr['plane_mesh']
    lz = openmc.RegularMesh(mesh_id=mid, name='mgxs_surrogate_LZ')
    lz.dimension, lz.lower_left, lz.upper_right = dims, ll, ur
    sh = {}
    for key, (order, cosine) in PLANE_SH.items():
        sh[key] = openmc.SphericalHarmonicsFilter(order)
        sh[key].cosine = cosine
    eout = openmc.EnergyoutFilter(np.asarray(GROUP_EDGES_EV[TALLIED]))
    mom = openmc.Tally(name=PLANE_PREFIX + 'moments')
    mom.filters = [openmc.MeshFilter(z_mesh), efilter, sh['moments']]
    mom.scores = ['flux', 'total']
    mom.nuclides = ['total']
    mom.estimator = 'tracklength'
    p1 = openmc.Tally(name=PLANE_PREFIX + 'P1 scatter')
    p1.filters = [openmc.MeshFilter(z_mesh), efilter, eout, sh['P1 scatter']]
    p1.scores = ['nu-scatter']
    p1.nuclides = ['total']
    p1.estimator = 'analog'
    rad = openmc.Tally(name=PLANE_PREFIX + 'radial leakage')
    rad.filters = [openmc.SurfaceFilter(list(pr['plane_surfaces'])), openmc.MeshFilter(lz),
                   efilter]
    rad.scores = ['current']
    rad.nuclides = ['total']
    rad.estimator = 'analog'
    return lz, [mom, p1, rad]


def build_libraries(geometry, spec_libs=None, plane_moments: bool = False, profile=None):
    """The openmc.mgxs Library objects (CASMO-8; domains Z, XZ, G0, M) and the
    TFM-mesh tallies, built in a fixed order after openmc.reset_auto_ids(), so
    that generate and export make the same tallies with the same ids. With
    plane_moments (P4c1) the plane-moment tally set and the LZ mesh are
    appended last (after every P3 tally, so the old ids stay). profile (P6a;
    None the default): the profile's meshes, libraries, TFM-mesh tallies and
    plane mesh (msre-c2: Z, G0, M; no XZ, A or R1). Returns (libraries {key:
    Library}, meshes {key: RegularMesh}, tallies)."""
    import openmc
    import openmc.mgxs as mgxs
    for s, e in GROUP_EDGES_EV.items():
        _require(np.array_equal(np.asarray(mgxs.GROUP_STRUCTURES[s], dtype=float),
                                np.asarray(e)),
                 f'openmc.mgxs.GROUP_STRUCTURES[{s!r}] differs from the tool\'s edges')
    openmc.reset_auto_ids()
    pr = _prof(profile)
    meshes = {k: _mesh(openmc, k, profile) for k in pr['meshes']}
    groups = mgxs.EnergyGroups(np.asarray(GROUP_EDGES_EV[TALLIED]))
    root = geometry.root_universe
    materials = sorted(geometry.get_all_materials().values(), key=lambda m: m.id)
    libs = {}
    for key, dtype, types, corr in pr['libraries']:
        lib = mgxs.Library(geometry, name=f'mgxs_surrogate_{key}')
        lib.energy_groups = groups
        lib.mgxs_types = list(types)
        lib.domain_type = dtype
        lib.domains = ([meshes[key]] if dtype == 'mesh' else [root] if dtype == 'universe'
                       else materials)
        lib.by_nuclide = False
        lib.correction = corr
        lib.scatter_format = 'legendre'
        lib.legendre_order = 0
        lib.num_delayed_groups = DELAYED_GROUPS
        lib.build_library()
        libs[key] = lib
    tallies = openmc.Tallies()
    for key, *_ in pr['libraries']:
        libs[key].add_to_tallies(tallies, merge=True)
    efilter = openmc.EnergyFilter(np.asarray(GROUP_EDGES_EV[TALLIED]))
    for key in pr['ce_mesh_tallies']:
        t = openmc.Tally(name=TALLY_PREFIX + key)
        t.filters = [openmc.MeshFilter(meshes[key]), efilter]
        t.scores = ['flux', 'nu-fission']
        t.nuclides = ['total']
        t.estimator = 'tracklength'
        tallies.append(t)
    if plane_moments:              # P4c1: appended last, the old ids unchanged
        meshes['LZ'], plane = (plane_tallies(openmc, meshes['Z'], efilter) if profile is None
                               else plane_tallies(openmc, meshes['Z'], efilter, profile))
        for t in plane:
            tallies.append(t)
    if 'rz_mesh' in pr:            # R4b2a (D3): the RZ mirror, after every msre-c2 tally
        meshes['RZ'], rz = rz_tallies(openmc, tallies, meshes['Z'], pr)
        for t in rz:
            tallies.append(t)
    return libs, meshes, tallies


# R4b2a (D3, D4): the roles of the tallies the RZ mirror holds. Each Z tally of
# the Z library (merged by Library.add_to_tallies; 'current' excluded) and the
# plane 'moments' and 'P1 scatter' tallies has exactly one role, read off its
# scores, estimator and non-mesh filters (OpenMC order).
RZ_ROLES = {
    'tl': (('flux', 'total', 'absorption', '(n,2n)', '(n,3n)', '(n,4n)', 'nu-fission',
            'inverse-velocity'), 'tracklength', (('EnergyFilter', 8),)),
    'flux_an': (('flux',), 'analog', (('EnergyFilter', 8),)),
    'nsc': (('nu-scatter',), 'analog', (('EnergyFilter', 8), ('EnergyoutFilter', 8),
                                       ('LegendreFilter', 1))),
    'p1': (('nu-scatter', 'scatter'), 'analog', (('EnergyoutFilter', 8), ('LegendreFilter', 2))),
    'chi_in': (('prompt-nu-fission',), 'analog', (('EnergyFilter', 1),)),
    'chi_out': (('prompt-nu-fission',), 'analog', (('EnergyoutFilter', 8),)),
    'dg': (('delayed-nu-fission', 'decay-rate'), 'tracklength', (('DelayedGroupFilter', 6),)),
    'dnf': (('delayed-nu-fission',), 'tracklength', (('DelayedGroupFilter', 6),
                                                    ('EnergyFilter', 8))),
    'moments': (('flux', 'total'), 'tracklength', (('EnergyFilter', 8),
                                                  ('SphericalHarmonicsFilter', 9))),
    'p1sc': (('nu-scatter',), 'analog', (('EnergyFilter', 8), ('EnergyoutFilter', 8),
                                        ('SphericalHarmonicsFilter', 4))),
}
RZ_ROLE_ORDER = tuple(RZ_ROLES)


def _tally_role(t) -> str | None:
    """The RZ role of a tally (scores, estimator and the filters after the
    mesh filter, their types and bin counts), or None."""
    sig = (tuple(str(x) for x in t.scores), t.estimator,
           tuple((type(f).__name__, int(f.num_bins)) for f in t.filters[1:]))
    hits = [k for k, v in RZ_ROLES.items() if v == sig]
    return hits[0] if len(hits) == 1 else None


def _rz_mesh(openmc, pr: dict):
    mid, r, phi, z, origin, _ = pr['rz_mesh']
    return openmc.CylindricalMesh(r_grid=list(r), z_grid=list(z), phi_grid=list(phi),
                                  origin=list(origin), mesh_id=mid, name='mgxs_surrogate_RZ')


def rz_tallies(openmc, tallies, z_mesh, pr: dict) -> tuple:
    """D3: one raw openmc.Tally per Z-library tally (name mgxs_surrogate_Z, a
    MeshFilter on the Z mesh first; the 'current' tally, a MeshSurfaceFilter,
    excluded) and per plane 'moments' and 'P1 scatter' tally, in the order
    of the tally collection: the same scores, nuclides and estimator, the
    same filter objects after the first, MeshFilter(Z) replaced by one
    MeshFilter(RZ); named RZ_PREFIX + the Z tally's name. Every source tally
    must have exactly one role (RZ_ROLES) and every role one source tally.
    Returns (the RZ CylindricalMesh, [tallies])."""
    rz = _rz_mesh(openmc, pr)
    mf = openmc.MeshFilter(rz)
    zid = int(z_mesh.id)
    src = []
    for t in tallies:
        first = t.filters[0] if len(t.filters) else None
        on_z = (type(first).__name__ == 'MeshFilter' and int(first.mesh.id) == zid)
        lib_z = on_z and t.name == 'mgxs_surrogate_Z'
        plane = on_z and t.name in (PLANE_PREFIX + 'moments', PLANE_PREFIX + 'P1 scatter')
        if lib_z or plane:
            src.append(t)
    roles = [_tally_role(t) for t in src]
    _require(None not in roles and sorted(roles) == sorted(RZ_ROLE_ORDER),
             f'the Z tallies have roles {roles}, not one of each of {list(RZ_ROLE_ORDER)} (D3)')
    out = []
    for t in src:
        n = openmc.Tally(name=RZ_PREFIX + t.name)
        n.filters = [mf] + list(t.filters[1:])
        n.scores = list(t.scores)
        n.nuclides = list(t.nuclides)
        n.estimator = t.estimator
        out.append(n)
    return rz, out


def rz_spec(table: dict, pr: dict) -> dict:
    """The spec record 'rz' (R4b2a) of a tally table built with the RZ
    mirror: per role the RZ tally id and the Z tally id it mirrors (same
    scores, estimator, nuclides and non-mesh filters; the RZ ids above
    every other tally id), the mesh record and the rules."""
    rz_ids = sorted(int(k) for k, t in table.items() if t['name'].startswith(RZ_PREFIX))
    others = [int(k) for k in table if int(k) not in rz_ids]
    _require(len(rz_ids) == len(RZ_ROLES) and min(rz_ids) > max(others),
             f'the RZ tallies {rz_ids} are not {len(RZ_ROLES)} tallies with ids above the '
             f'others (max {max(others)})')
    zid, rid = pr['meshes']['Z'][0], pr['rz_mesh'][0]

    def sig(t):
        return (t['scores'], t['estimator'], t['nuclides'], t['filters'][1:])
    roles = {}
    for i in rz_ids:
        t = table[str(i)]
        _require(t['filters'][0].get('mesh_id') == rid and t['filters'][0]['type'] == 'MeshFilter',
                 f'RZ tally {i} is not on the RZ mesh {rid}')
        zname = t['name'][len(RZ_PREFIX):]
        hit = [int(k) for k, u in table.items() if u['name'] == zname and sig(u) == sig(t)
               and u['filters'][0].get('mesh_id') == zid]
        _require(len(hit) == 1, f'RZ tally {i}: {len(hit)} Z tallies mirror it (1 expected)')
        role = [k for k, v in RZ_ROLES.items()
                if (tuple(t['scores']), t['estimator'],
                    tuple((f['type'], f['num_bins']) for f in t['filters'][1:])) == v]
        _require(len(role) == 1, f'RZ tally {i} has no single role')
        roles[role[0]] = {'rz_id': i, 'z_id': hit[0], 'scores': t['scores'],
                          'filters': [f['type'] for f in t['filters']]}
    return {'mesh': _rz_mesh_record(pr), 'tallies': {k: roles[k] for k in RZ_ROLE_ORDER},
            'n_tallies': len(rz_ids), 'min_rz_tally_id': min(rz_ids),
            'max_other_tally_id': max(others),
            'rule': 'D3: one raw tally per Z-library tally (current excluded) and per plane '
                    "'moments' and 'P1 scatter' tally, MeshFilter(Z) replaced by "
                    'MeshFilter(RZ), named RZ_PREFIX + the Z tally name, appended after every '
                    'msre-c2 tally', 'card': RZ_RULE}


def _build_libraries(geometry, plane_moments: bool, profile=None):
    """build_libraries as P3 calls it (geometry only) for a run without plane
    moments, and with plane_moments=True for one with them (P4c1), so that the
    flag-free path makes P3's call; a non-default profile (P6a) is passed on
    (the default profile makes the calls above)."""
    if profile is not None and not _is_default(profile):
        return build_libraries(geometry, plane_moments=plane_moments,
                               profile=_prof(profile)['name'])
    if plane_moments:
        return build_libraries(geometry, plane_moments=True)
    return build_libraries(geometry)


def _canon(obj):
    """JSON-comparable canonical form of filter bins (numpy, tuples, bytes)."""
    if isinstance(obj, np.ndarray):
        return _canon(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_canon(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return repr(float(obj))
    if isinstance(obj, (bytes, np.bytes_)):
        return bytes(obj).decode()
    if hasattr(obj, 'id'):
        return int(obj.id)
    return obj


def describe_filter(f) -> dict:
    """Filter type and a sha256 of its canonical bins (mesh filters: the mesh
    id and dims instead of the bins). Not the filter id: Tallies.export_to_xml
    writes one filter for equal filters, so the ids in tallies.xml (and the
    state point) differ from the Python objects'; tally ids are kept."""
    import hashlib
    d = {'type': type(f).__name__, 'num_bins': int(f.num_bins)}
    mesh = getattr(f, 'mesh', None)
    if mesh is not None:
        d['mesh_id'] = int(mesh.id)
        d['mesh_dims'] = [int(x) for x in mesh.dimension]
    elif type(f).__name__ == 'LegendreFilter':
        d['order'] = int(f.order)
    elif type(f).__name__ == 'SphericalHarmonicsFilter':     # P4c1 (no P3 tally has one)
        d['order'] = int(f.order)
        d['cosine'] = str(f.cosine)
    else:
        d['bins_sha256'] = hashlib.sha256(
            json.dumps(_canon(f.bins), sort_keys=True).encode()).hexdigest()
    return d


def describe_tallies(tallies) -> dict:
    """{tally id: name, scores, estimator, nuclides, filters} of a tally
    collection (built or read from a state point)."""
    out = {}
    for t in tallies:
        out[str(int(t.id))] = {
            'name': t.name or '', 'scores': [str(s) for s in t.scores],
            'estimator': t.estimator, 'nuclides': [str(n) for n in t.nuclides],
            'filters': [describe_filter(f) for f in t.filters]}
    return out


def _library_spec(libs, profile=None) -> list:
    pr = _prof(profile)
    meshes = pr['meshes']
    out = []
    for key, dtype, types, corr in pr['libraries']:
        lib = libs[key]
        dom = ([{'mesh_id': meshes[key][0], 'dims': list(meshes[key][1]),
                 'lower_left': list(meshes[key][2]), 'upper_right': list(meshes[key][3]),
                 'role': meshes[key][4]}] if dtype == 'mesh'
               else [{'universe_id': int(d.id), 'root': True} for d in lib.domains]
               if dtype == 'universe' else [int(d.id) for d in lib.domains])
        out.append({'key': key, 'domain_type': dtype, 'mgxs_types': list(types),
                    'correction': corr, 'scatter_format': 'legendre', 'legendre_order': 0,
                    'num_delayed_groups': DELAYED_GROUPS, 'by_nuclide': False,
                    'energy_groups': TALLIED, 'domains': dom})
    return out


def _mesh_element(mid, dims, ll, ur) -> ET.Element:
    el = ET.Element('mesh', id=str(mid))
    for tag, vals in (('dimension', dims), ('lower_left', ll), ('upper_right', ur)):
        ET.SubElement(el, tag).text = ' '.join(repr(type(v)(v)) if isinstance(v, float)
                                              else str(v) for v in vals)
    return el


def write_settings(src: Path, dst: Path, budget: dict, profile=None) -> dict:
    """settings.xml = the deck's (src) plus particles, batches, inactive and
    seed of budget (the first three replace the deck's values), the entropy
    mesh (the profile's, P6a; ENTROPY_MESH by default), <secondary_birth_inheritance>false
    and <output><tallies>false (no tallies.out). Returns the deck's
    overridden values."""
    tree = ET.parse(src)
    root = tree.getroot()
    deck_values = deck_settings_check(root)
    for tag in BUDGET_TAGS + ('seed',):
        node = root.find(tag)
        if node is None:
            node = ET.SubElement(root, tag)
        node.text = str(int(budget[tag]))
    em = ENTROPY_MESH if profile is None else _prof(profile)['entropy_mesh']
    root.append(_mesh_element(*em))
    ET.SubElement(root, 'entropy_mesh').text = str(em[0])
    ET.SubElement(root, 'secondary_birth_inheritance').text = 'false'
    out = root.find('output')
    if out is None:
        out = ET.SubElement(root, 'output')
    node = out.find('tallies')
    if node is None:
        node = ET.SubElement(out, 'tallies')
    node.text = 'false'
    ET.indent(tree, space='  ')
    tree.write(dst, xml_declaration=True, encoding='UTF-8')
    return deck_values


def plane_spec(table: dict, profile=None) -> dict:
    """The spec record 'plane_moments' (P4c1) of a tally table built with the
    plane set: the three tallies by key with their ids (above every other
    tally id; ValueError otherwise), the LZ mesh, the surfaces, the bins and
    the rules (a profile's mesh and surfaces with profile, P6a)."""
    pr = _prof(profile)
    ids = {}
    for key in PLANE_KEYS:
        hit = [k for k, t in table.items() if t['name'] == PLANE_PREFIX + key]
        _require(len(hit) == 1, f'{len(hit)} tallies named {PLANE_PREFIX + key!r} (1 expected)')
        ids[key] = int(hit[0])
    # R4b2a: the RZ mirror (msre-c3) comes after the plane set and is not counted
    others = [int(k) for k in table if int(k) not in ids.values()
              and not table[k]['name'].startswith(RZ_PREFIX)]
    _require(min(ids.values()) > max(others),
             f'the plane tallies {ids} do not take ids above the other tallies (max {max(others)})')
    mid, dims, ll, ur, role = pr['plane_mesh']
    return {'tally_ids': ids, 'n_old_tallies': len(others), 'max_old_tally_id': max(others),
            'tallies': {key: table[str(i)] for key, i in ids.items()},
            'mesh': {'key': 'LZ', 'id': mid, 'dims': list(dims), 'lower_left': list(ll),
                     'upper_right': list(ur), 'role': role},
            'z_mesh_id': pr['meshes']['Z'][0], 'surfaces': list(pr['plane_surfaces']),
            'spherical_harmonics': {k: {'order': o, 'cosine': c} for k, (o, c) in PLANE_SH.items()},
            'bins': dict(SH_BIN), 'rules': dict(PLANE_RULES),
            'card': 'TASK-20261015-01 P4c addendum (2026-10-21), Tally set; P4c1'}


def generate(deck_dir, out_dir, seed: int, particles: int, batches: int,
             inactive: int, phase: str = PHASE, plane_moments: bool = False,
             deck: str = DEFAULT_DECK) -> Path:
    """Write the eigenvalue run directory; mgxs_spec.json last (phase: the
    label of the spec, one of PHASES). plane_moments (P4c1, default off):
    the plane-moment tally set and the LZ mesh appended to tallies.xml, and
    the spec records 'plane_moments' (plane_spec); settings.xml is the same
    either way, and without it every file is P3's byte for byte. deck (P6a):
    the deck profile (DECKS; default triga-v0, today's behavior byte for
    byte); msre-c2 needs plane_moments and the PW4 deck files (deck_files_check),
    the default refuses a deck holding another profile's pinned file, and a
    non-default profile's spec records 'deck_profile' (profile_record)."""
    import openmc
    _check_phase(phase)
    _require(isinstance(plane_moments, bool), 'plane_moments must be True or False')
    pr = deck_profile(deck)
    _require(plane_moments or not pr['plane_required'],
             f'--deck {deck} needs --plane-moments (card P6a)')
    profile = None if pr['name'] == DEFAULT_DECK else pr['name']
    deck_dir = Path(deck_dir).resolve()
    for n in ('geometry.xml', 'materials.xml', 'settings.xml'):
        _require((deck_dir / n).is_file(), f'{deck_dir} has no {n}')
    deck_files_check({n: P.sha256(deck_dir / n) for n in DECK_FILES}, pr)
    for k, v in (('particles', particles), ('batches', batches), ('inactive', inactive),
                 ('seed', seed)):
        _require(type(v) is int and (v > 0 or (k == 'inactive' and v == 0)),
                 f'{k} must be a positive integer, got {v!r}')
    _require(inactive < batches, 'inactive must be below batches')
    deck_values = deck_settings_check(ET.parse(deck_dir / 'settings.xml').getroot())
    out = Path(out_dir)
    P.refuse_existing(out, (*RUN_INPUTS, SPEC, B.RUN_INFO, RUN_RECORD))
    geometry = _geometry(deck_dir)
    if profile is None:
        libs, meshes, tallies = _build_libraries(geometry, plane_moments)
    else:
        libs, meshes, tallies = _build_libraries(geometry, plane_moments, profile)
    table = describe_tallies(tallies)
    # determinism: a second build gives the same tallies with the same ids
    if profile is None:
        libs2, _, tallies2 = _build_libraries(_geometry(deck_dir), plane_moments)
    else:
        libs2, _, tallies2 = _build_libraries(_geometry(deck_dir), plane_moments, profile)
    _require(describe_tallies(tallies2) == table,
             'two builds of the libraries give different tallies (ids or content)')
    plane = plane_spec(table, profile) if plane_moments else None
    lib_spec = _library_spec(libs, profile)
    out.mkdir(parents=True, exist_ok=True)
    for name in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck_dir / name, out / name)
        _require(P.sha256(deck_dir / name) == P.sha256(out / name),
                 f'the copy of {name} differs from the deck')
    budget = {'particles': particles, 'batches': batches, 'inactive': inactive, 'seed': seed}
    overridden = (write_settings(deck_dir / 'settings.xml', out / 'settings.xml', budget)
                  if profile is None else
                  write_settings(deck_dir / 'settings.xml', out / 'settings.xml', budget, profile))
    tallies.export_to_xml(str(out / 'tallies.xml'))
    n_mats_xml = len(openmc.Materials.from_xml(str(deck_dir / 'materials.xml')))
    spec = {
        'tool': TOOL, 'task': task_of(phase), 'phase': phase,
        'kind': 'mgxs_surrogate eigenvalue run',
        'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'generator': GENERATOR,
        'deck_dir': str(deck_dir), 'deck_sha256': P.deck_sha256(deck_dir),
        'deck_sha256_definition': B.DECK_SHA_DEFINITION,
        'deck_files_sha256': {n: P.sha256(deck_dir / n)
                              for n in ('geometry.xml', 'materials.xml', 'settings.xml')},
        'budget': budget, 'deck_settings_overridden': overridden,
        'settings_additions': {'particles': particles, 'batches': batches,
                               'inactive': inactive, 'seed': seed,
                               'entropy_mesh': {'id': pr['entropy_mesh'][0],
                                                'dims': list(pr['entropy_mesh'][1]),
                                                'lower_left': list(pr['entropy_mesh'][2]),
                                                'upper_right': list(pr['entropy_mesh'][3])},
                               'secondary_birth_inheritance': 'false',
                               'output/tallies': 'false'},
        'deck_settings_rule': 'refused when the deck sets any of '
                              f'{list(REFUSED_DECK_TAGS)} (the tools/tfm_b.py rule); '
                              f'{list(BUDGET_TAGS)} replaced, the deck values recorded',
        'groups': {'tallied': TALLIED, 'edges_ev_ascending': {s: list(e) for s, e in
                                                             GROUP_EDGES_EV.items()},
                   'condensed': [s for s in STRUCTURES if s != TALLIED],
                   'order': 'msrnoise group 0 = highest energy; OpenMC bins ascend'},
        'meshes': {k: {'id': v[0], 'dims': list(v[1]), 'lower_left': list(v[2]),
                       'upper_right': list(v[3]), 'role': v[4]} for k, v in pr['meshes'].items()},
        'libraries': lib_spec,
        'materials': {'in_materials_xml': n_mats_xml,
                      'in_geometry': len(lib_spec[[x['key'] for x in lib_spec].index('M')]
                                         ['domains']),
                      'note': "M: the materials the geometry uses (openmc.mgxs.Library "
                              'refuses a material domain outside the geometry)'},
        'root_universe_id': int(geometry.root_universe.id),
        'ce_mesh_tallies': {k: {'name': TALLY_PREFIX + k, 'scores': ['flux', 'nu-fission'],
                                'estimator': 'tracklength', 'filters': ['MeshFilter',
                                                                        'EnergyFilter']}
                            for k in pr['ce_mesh_tallies']},
        'tallies': table, 'n_tallies': len(table),
        'openmc_python': P.python_package(), 'openmc_version': openmc.__version__,
        'inputs_sha256': {n: P.sha256(out / n) for n in RUN_INPUTS},
        'generated': P.now(), 'host': platform.node(), 'tool_record': _tool_record(),
    }
    if plane is not None:                   # P4c1; a flag-free spec gains no key
        spec['plane_moments'] = plane
    if profile is not None:                 # P6a; a default-profile spec gains no key
        spec['deck_profile'] = profile_record(profile)
    if 'rz_mesh' in pr:                     # R4b2a; an msre-c2 spec gains no key
        spec['rz'] = rz_spec(table, pr)
    _write_json(out / SPEC, spec)           # last
    return out / SPEC


# ================================================================ run

def _refusal(run_dir: Path, rec: dict, scrub=None) -> Path:
    """refused-<UTC>.json; with scrub (a necluster run) site_scrub'bed."""
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    p = run_dir / f'refused-{stamp}.json'
    _require(not p.exists(), f'{p} exists')
    text = _dumps(rec)
    if scrub is not None:
        text = scrub(text)
    P.write_atomic(p, text)
    return p


def run(run_dir, openmc_binary, cross_sections, build_record, threads: str = RUN_THREADS,
        wait_s: float = PREFLIGHT['wait_s'], phase: str = PHASE,
        build: str = DEFAULT_BUILD, host_label: str | None = None, host_probe=None,
        site_config_sha256: str | None = None, job_dir=None) -> Path:
    """Pins of the named build, threads, inputs against the spec, that build's
    preflight, then tools/tfm_b.py run; mgxs_run.json last (peak child RSS;
    phase its label; build and build_label). build 'p7b2' (the default) is
    the P3a run (host = platform.node(); host_label, host_probe and
    site_config_sha256 refused); 'necluster' the worker build with the
    cluster record and the cluster preflight, and no host name in any record
    (host_identity: the label, the env-probe record's sha256, the site config
    sha256 and host_match, which must be True; site_scrub: paths relative to
    job_dir (default the run directory's parent), the OpenMC prefix and the
    cross-section directory by label, no user or home path; run_info.json and
    run_stdout.log rewritten so, their raw bytes kept in <job>/raw_<run>/).
    A necluster run also ends so when interrupted (REV-e4c75fe-01): its
    SIGTERM handler (_SigtermGuard, installed for the run, the previous
    handler restored after it; main thread only) raises Terminated, and a
    Terminated, KeyboardInterrupt or SystemExit is handled as a failed run
    (before OpenMC a scrubbed refusal record, after it the scrub and
    mgxs_run.json with the error and, after a SIGTERM, 'sigterm'), then
    re-raised. SIGKILL cannot be handled (SIGKILL_NOTE)."""
    _check_phase(phase)
    check_build(build)
    run_dir = Path(run_dir).resolve()
    _require(Path(openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    names = scrub = guard = previous = None
    catch = Exception                 # p7b2: as in P3a
    if build == 'necluster':
        ident = host_identity(host_label, host_probe, site_config_sha256)
        host = ident['label']
        job, pairs, users, names = _site_context(run_dir, openmc_binary, cross_sections,
                                                 job_dir)
        _require(run_dir.is_relative_to(job) and run_dir != job,
                 f'the run directory is not below the job directory {job}')

        def scrub(text):
            return site_scrub(text, pairs, users, names)[0]
        catch = BaseException         # an interrupted run is scrubbed and recorded too
        guard = _SigtermGuard()
        previous = signal.signal(signal.SIGTERM, guard)
    else:
        _require(host_label is None and host_probe is None and site_config_sha256 is None
                 and job_dir is None, '--host-label, --host-probe, --site-config-sha256 and '
                 '--job-dir are for --build necluster')
        ident, host = None, platform.node()
    try:
        spec = json.loads((run_dir / SPEC).read_text())
        rec = {'tool': TOOL, 'task': task_of(phase), 'phase': phase, 'kind': 'mgxs_surrogate run',
               'run_dir': str(run_dir), 'started': P.now(), 'host': host,
               'niceness': os.nice(0), 'tool_record': _tool_record(git=False),
               'build': build, 'build_label': BUILD_LABELS[build]}
        if ident is not None:
            rec['host_identity'] = ident
        try:
            _require(ident is None or ident['host_match'],
                     'host_match is False: this worker is not the one of the env-probe record')
            inputs = {n: P.sha256(run_dir / n) for n in RUN_INPUTS}
            _require(inputs == spec['inputs_sha256'],
                     f'run inputs differ from the spec: {inputs} vs {spec["inputs_sha256"]}')
            binary = B.binary_provenance(openmc_binary)
            xs = P.cross_section_library(cross_sections, run_dir)
            _require(build_record is not None, f'--build {build} needs its build record '
                     '(--build-record)')
            br_path = Path(build_record)
            br_sha = P.sha256(br_path)
            br = json.loads(br_path.read_text())
            pins = pin_check({'executable_sha256': binary['sha256'],
                              'libopenmc_sha256': (binary.get('libopenmc') or {}).get('sha256'),
                              'commit_hash_printed': binary.get('commit_hash_printed')},
                             xs['sha256'], br_sha, br, build=build)
            pins['build_record_path'] = str(br_path.resolve())
            rec.update({'inputs_sha256': inputs, 'openmc_binary': binary, 'cross_sections': xs,
                        'pins': pins})
            _require(pins['pass'], f'pins differ: {pins["unequal"]}')
            omp = os.environ.get('OMP_NUM_THREADS')
            rec['OMP_NUM_THREADS'] = omp
            _require(omp == str(threads), f'OMP_NUM_THREADS = {omp!r}, expected {threads!r}')
        except catch as exc:
            rec['refused'] = f'{type(exc).__name__}: {exc}'
            _sigterm_note(rec, guard)
            _refusal(run_dir, rec, scrub)
            raise
        if build == 'necluster':
            try:
                pf = cluster_preflight(wait_s, host_label=host)
            except BaseException as exc:
                rec['refused'] = ('interrupted in the cluster preflight: '
                                  f'{type(exc).__name__}: {exc}')
                _sigterm_note(rec, guard)
                _refusal(run_dir, rec, scrub)
                raise
        else:
            pf = preflight(wait_s)
        rec['preflight'] = pf
        if not pf['pass']:
            rec['refused'] = 'preflight not clear'
            _refusal(run_dir, rec, scrub)
            if build == 'necluster':
                raise RuntimeError(f'cluster preflight not clear after {pf["waited_s"]:.0f} s: '
                                   f'load1 {pf["load1"]}, own blocking processes '
                                   f'{pf["own_blocking"]}')
            raise RuntimeError(f'preflight not clear (a CI job: {pf["ci_job"]}): {pf}')
        t0 = time.monotonic()
        err = None
        saved = B.platform
        if build == 'necluster':      # run_info.json: 'host' = the worker label
            B.platform = _NodeLabel(host)
        try:
            B.run(run_dir, binary['path'], xs['path'])
        except catch as exc:          # noqa: BLE001  (recorded, then re-raised)
            err = exc
        finally:
            if guard is not None:     # from here a SIGTERM is recorded, not raised
                guard.armed = False
            B.platform = saved
        if build == 'necluster':      # the owner's rule on tfm_b's and OpenMC's files
            raw_dir = job / f'raw_{run_dir.name}'
            files = {}
            for name in (B.RUN_INFO, B.RUN_LOG, B.RUN_INFO + '.partial'):
                if (run_dir / name).is_file():
                    files[name] = site_scrub_file(run_dir / name, raw_dir, pairs, users, names)
            ri = run_dir / B.RUN_INFO
            ri_text = ri.read_text() if ri.is_file() else ''
            ident['run_info_host_is_label'] = (bool(ri_text)
                                               and json.loads(ri_text).get('host') == host)
            ident['run_info_host_names_found'] = host_scrub(ri_text, names)[1]
            rec['site_scrub'] = {
                'rule': 'owner 2026-10-18: no host, user, home path or repository slug in a '
                        'record; paths relative to the job directory, the OpenMC prefix as '
                        f"{SITE_LABELS['prefix']}, the cross-section directory as "
                        f"{SITE_LABELS['xs_dir']}, other home paths as {SITE_LABELS['home']}, "
                        "the user as <user>, the host as <host>; run_info.json and "
                        'run_stdout.log rewritten, their raw bytes in raw_<run>/ beside the run '
                        'directory (not synced)',
                'job_dir': '.', 'raw_dir': raw_dir.name, 'files': files}
        raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rec.update({'wall_time_s_wrapper': time.monotonic() - t0,
                    'peak_rss_children_bytes': raw * 1024,
                    'peak_rss_method': 'resource.getrusage(RUSAGE_CHILDREN).ru_maxrss x 1024 '
                                       'after the OpenMC child exited (max over the children: '
                                       'openmc, openmc --version, ldd, ps)',
                    'loadavg_end': list(os.getloadavg()), 'finished': P.now(),
                    'run_info_sha256': (P.sha256(run_dir / B.RUN_INFO)
                                        if (run_dir / B.RUN_INFO).is_file() else None),
                    'error': None if err is None else f'{type(err).__name__}: {err}'})
        if scrub is not None:          # necluster: no site string in the record
            _sigterm_note(rec, guard)
            ident['record_host_names_scrubbed'] = host_scrub(_dumps(rec), names)[1]
            rec.setdefault('site_scrub', {})['record'] = site_scrub(_dumps(rec), pairs, users,
                                                                    names)[1]
            P.write_atomic(run_dir / RUN_RECORD, scrub(_dumps(rec)))
        else:
            _write_json(run_dir / RUN_RECORD, rec)
        if err is not None:
            raise err
        return run_dir / RUN_RECORD
    finally:
        if guard is not None:
            signal.signal(signal.SIGTERM, previous)


# ================================================================ export

def _strip(arr, lead) -> np.ndarray:
    """arr as float with its trailing length-1 axes (nuclide, score, Legendre
    P0) removed down to the expected shape lead; ValueError otherwise."""
    a = np.asarray(arr, dtype=float)
    while a.ndim > len(lead) and a.shape[-1] == 1:
        a = a[..., 0]
    _require(a.shape == tuple(lead), f'unexpected array shape {a.shape}, expected {lead}')
    return a


def _tally_axes(tally, value: str = 'mean') -> tuple[np.ndarray, list]:
    """Tally data with one axis per filter (OpenMC order, first slowest), then
    nuclide and score axes; and the filter type names."""
    data = np.asarray(tally.get_reshaped_data(value=value), dtype=float)
    return data, [type(f).__name__ for f in tally.filters]


def _rate(tally, R: int, G: int, value: str = 'mean') -> np.ndarray:
    """(R, G) msrnoise-ordered rates of a [domain, EnergyFilter] tally with one
    score."""
    data, kinds = _tally_axes(tally, value)
    _require(kinds[-1] == 'EnergyFilter' and len(kinds) == 2,
             f'rate tally filters {kinds} are not [domain, EnergyFilter]')
    return msrnoise_order(_strip(data.reshape(R, G, -1), (R, G)), axis=1)


def _xs(m, lead, value='mean', **kw) -> np.ndarray:
    return _strip(m.get_xs(order_groups='increasing', value=value, squeeze=False, **kw), lead)


def _flux(m, lead, value='mean') -> np.ndarray:
    return _strip(m.get_flux(order_groups='increasing', value=value, squeeze=False), lead)


def layout_arrays(lib, R: int, G: int) -> dict:
    """The coefficients, their weighting fluxes and rates of one mesh library
    (one group structure) in msrnoise order: (R, G) arrays, scatter (R, G, G)
    [to, from], beta_region (R, C, G), lambda_region (R, C), the chi-prompt
    denominator (R,) and fission_production (R,). Each with _std."""
    dom = lib.domains[0]

    def get(t):
        return lib.get_mgxs(dom, t)
    C = DELAYED_GROUPS
    a = {}
    for name, t in (('D', 'nu-diffusion-coefficient'), ('D_variant', 'diffusion-coefficient'),
                    ('sigma_a', 'reduced absorption'), ('sigma_t', 'total'),
                    ('nu_sigma_f', 'nu-fission'), ('inverse_velocity', 'inverse-velocity'),
                    ('chi_prompt', 'chi-prompt')):
        for v, suf in (('mean', ''), ('std_dev', '_std')):
            a[name + suf] = _xs(get(t), (R, G), v)
    for name, t in (('flux', 'total'), ('sigma_a_flux', 'reduced absorption'),
                    ('nu_sigma_f_flux', 'nu-fission'), ('scatter_flux', 'nu-scatter matrix')):
        for v, suf in (('mean', ''), ('std_dev', '_std')):
            a[name + suf] = _flux(get(t), (R, G), v)
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        a['scatter' + suf] = _xs(get('nu-scatter matrix'), (R, G, G), v, row_column='outin')
        a['beta_region' + suf] = _xs(get('beta'), (R, C, G), v)
        a['lambda_region' + suf] = _strip(get('decay-rate').get_xs(value=v, squeeze=False),
                                          (R, C))
        a['nu_fission_rate' + suf] = _rate(get('nu-fission').rxn_rate_tally, R, G, v)
    chi = get('chi-prompt')
    den, kinds = _tally_axes(chi.tallies['nu-fission-in'])
    _require(kinds[-1] == 'EnergyFilter', f'chi denominator filters {kinds}')
    a['chi_denominator'] = _strip(den.reshape(R, -1), (R,))
    a['fission_production'] = a['nu_fission_rate'].sum(axis=1)
    # quadrature over groups (uncorrelated): understates for positively
    # correlated groups; the replica standard error is the R6 value (module doc)
    a['fission_production_std'] = np.sqrt((a['nu_fission_rate_std'] ** 2).sum(axis=1))
    a['v'], a['v_std'] = velocity_from_inverse(a['inverse_velocity'], a['inverse_velocity_std'])
    return a


def d4_raw_arrays(lib, R: int, G: int) -> dict:
    """The raw analog rates D4' takes from one mesh library in the tallied
    structure, msrnoise order, each with _std: nu_scatter_rate (R, G, G)
    [to, from], the P0 bin of the 'nu-scatter matrix' MGXS's 'nu-scatter'
    tally (filters [domain, EnergyFilter (from), EnergyoutFilter (to),
    LegendreFilter P0]); p1_nu_scatter_rate and p1_scatter_rate (R, G), the
    P1 bin of the 'scatter-1' tally of 'nu-diffusion-coefficient' and of
    'diffusion-coefficient' (filters [domain, EnergyoutFilter, LegendreFilter
    P0..P1]; the outgoing bin is the group, as openmc.mgxs reads it)."""
    dom = lib.domains[0]
    a = {}
    nsm = lib.get_mgxs(dom, 'nu-scatter matrix').tallies['nu-scatter']
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        raw = _strip(np.asarray(nsm.get_reshaped_data(value=v), dtype=float), (R, G, G))
        # [r, from asc, to asc] -> msrnoise order on both axes -> [r, to, from]
        a['nu_scatter_rate' + suf] = np.ascontiguousarray(
            np.swapaxes(msrnoise_order(msrnoise_order(raw, axis=1), axis=2), 1, 2))
    for name, t in (('p1_nu_scatter_rate', 'nu-diffusion-coefficient'),
                    ('p1_scatter_rate', 'diffusion-coefficient')):
        tal = lib.get_mgxs(dom, t).tallies['scatter-1']
        for v, suf in (('mean', ''), ('std_dev', '_std')):
            raw = np.asarray(tal.get_reshaped_data(value=v), dtype=float)
            _require(raw.ndim >= 3 and raw.shape[:3] == (R, G, 2)
                     and all(n == 1 for n in raw.shape[3:]),
                     f'{t} scatter-1 data {raw.shape}, expected ({R}, {G}, 2, 1, ...)')
            a[name + suf] = msrnoise_order(raw.reshape(R, G, 2)[:, :, 1], axis=1)
    return a


def global_arrays(lib, G: int) -> dict:
    """G0 (root universe): chi_prompt (G,) and its denominator, chi_delayed
    (C, G) and the per-family denominators, beta (C, G) by fissioning group,
    lambda (C,), nu_fission_rate (G,); each with _std."""
    dom = lib.domains[0]
    C = DELAYED_GROUPS

    def get(t):
        return lib.get_mgxs(dom, t)
    a = {}
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        a['chi_prompt' + suf] = _xs(get('chi-prompt'), (1, G), v)[0]
        a['chi_delayed' + suf] = _xs(get('chi-delayed'), (1, C, G), v)[0]
        a['beta' + suf] = _xs(get('beta'), (1, C, G), v)[0]
        a['lambda' + suf] = _strip(get('decay-rate').get_xs(value=v, squeeze=False), (1, C))[0]
        a['nu_fission_rate' + suf] = _rate(get('nu-fission').rxn_rate_tally, 1, G, v)[0]
    den, _ = _tally_axes(get('chi-prompt').tallies['nu-fission-in'])
    a['chi_prompt_denominator'] = np.asarray(den, dtype=float).reshape(-1)[:1]
    cd = get('chi-delayed')
    key_in = [k for k in cd.tally_keys if k.endswith('-in')]
    _require(len(key_in) == 1, f'chi-delayed tally keys {cd.tally_keys}')
    d, kinds = _tally_axes(cd.tallies[key_in[0]])
    _require('DelayedGroupFilter' in kinds, f'chi-delayed denominator filters {kinds}')
    a['chi_delayed_denominator'] = _strip(d.reshape(C, -1), (C,))
    return a


def _find_tally(sp, pred, what: str):
    hits = [t for t in sp.tallies.values() if pred(t)]
    _require(len(hits) == 1, f'{len(hits)} state-point tallies match {what} (1 expected)')
    return hits[0]


def current_arrays(sp, G_fine: int, profile=None) -> dict:
    """Z mesh-surface current tally (raw, explicit index formulas): net +z
    currents on the Nz + 1 faces (81 for TRIGA, 193 for msre-c2), CASMO-8
    msrnoise order, and the mapping check."""
    zm = _prof(profile)['meshes']['Z']
    nz = zm[1][2]
    t = _find_tally(sp, lambda t: 'current' in t.scores and any(
        type(f).__name__ == 'MeshSurfaceFilter' and int(f.mesh.id) == zm[0]
        for f in t.filters), 'the Z current')
    kinds = [type(f).__name__ for f in t.filters]
    _require(kinds == ['MeshSurfaceFilter', 'EnergyFilter'], f'current filters {kinds}')
    i = list(t.scores).index('current')
    out = {}
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        flat = np.asarray(getattr(t, v), dtype=float)[:, 0, i]
        out['surf' + suf] = msrnoise_order(flat_to_axes(flat, (nz, 12, G_fine)), axis=2)
    J, Js, mapping = axial_net_current(out['surf'], out['surf_std'])
    return {'axial_current': J, 'axial_current_std': Js, 'mapping': mapping,
            'tally_id': int(t.id)}


def _mesh_geometry_check(mesh, want) -> None:
    """A state-point RegularMesh against MESHES/PLANE_MESH (id, dims, lower
    left, upper right)."""
    mid, dims, ll, ur, _ = want
    got = (int(mesh.id), [int(x) for x in mesh.dimension],
           [float(x) for x in mesh.lower_left], [float(x) for x in mesh.upper_right])
    _require(got == (mid, list(dims), list(ll), list(ur)),
             f'state-point mesh {got} is not {(mid, list(dims), list(ll), list(ur))}')


def plane_arrays(sp, G_fine: int, profile=None) -> dict:
    """The plane-moment tallies of a state point (P4c1; raw, explicit axes),
    CASMO-8 msrnoise order, each with _std: PL/moments_flux and
    PL/moments_total (Nz, G, 9) [slice, group, SH bin]; PL/p1_scatter (Nz, G,
    G, 4) [slice, to, from, SH bin]; PL/radial_current (Nz, G). The filters,
    the SH order and cosine, the meshes (Z and LZ) and the surface are
    checked (the profile's, P6a)."""
    pr = _prof(profile)
    nz = pr['meshes']['Z'][1][2]
    out = {}
    t = _find_tally(sp, lambda t: t.name == PLANE_PREFIX + 'moments', 'the plane moments')
    kinds = [type(f).__name__ for f in t.filters]
    _require(kinds == ['MeshFilter', 'EnergyFilter', 'SphericalHarmonicsFilter'],
             f'plane moments filters {kinds}')
    _mesh_geometry_check(t.filters[0].mesh, pr['meshes']['Z'])
    _require((int(t.filters[2].order), str(t.filters[2].cosine)) == PLANE_SH['moments'],
             f'plane moments SH filter {t.filters[2].order}, {t.filters[2].cosine}')
    nb = (PLANE_SH['moments'][0] + 1) ** 2
    for s, name in (('flux', 'moments_flux'), ('total', 'moments_total')):
        i = list(t.scores).index(s)
        for v, suf in (('mean', ''), ('std_dev', '_std')):
            flat = np.asarray(getattr(t, v), dtype=float)[:, 0, i]
            out[f'PL/{name}{suf}'] = msrnoise_order(flat_to_axes(flat, (nz, G_fine, nb)), axis=1)
    t = _find_tally(sp, lambda t: t.name == PLANE_PREFIX + 'P1 scatter', 'the plane P1 scatter')
    kinds = [type(f).__name__ for f in t.filters]
    _require(kinds == ['MeshFilter', 'EnergyFilter', 'EnergyoutFilter', 'SphericalHarmonicsFilter'],
             f'plane P1 scatter filters {kinds}')
    _mesh_geometry_check(t.filters[0].mesh, pr['meshes']['Z'])
    _require((int(t.filters[3].order), str(t.filters[3].cosine)) == PLANE_SH['P1 scatter'],
             f'plane P1 scatter SH filter {t.filters[3].order}, {t.filters[3].cosine}')
    nb = (PLANE_SH['P1 scatter'][0] + 1) ** 2
    i = list(t.scores).index('nu-scatter')
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        flat = np.asarray(getattr(t, v), dtype=float)[:, 0, i]
        raw = flat_to_axes(flat, (nz, G_fine, G_fine, nb))   # [slice, from asc, to asc, bin]
        out[f'PL/p1_scatter{suf}'] = np.ascontiguousarray(
            np.swapaxes(msrnoise_order(msrnoise_order(raw, axis=1), axis=2), 1, 2))
    t = _find_tally(sp, lambda t: t.name == PLANE_PREFIX + 'radial leakage',
                    'the plane radial leakage')
    kinds = [type(f).__name__ for f in t.filters]
    _require(kinds == ['SurfaceFilter', 'MeshFilter', 'EnergyFilter'],
             f'plane radial-leakage filters {kinds}')
    surfaces = pr['plane_surfaces']
    _require([int(x) for x in np.asarray(t.filters[0].bins).reshape(-1)] == list(surfaces),
             f'plane radial-leakage surfaces {t.filters[0].bins}')
    _mesh_geometry_check(t.filters[1].mesh, pr['plane_mesh'])
    i = list(t.scores).index('current')
    for v, suf in (('mean', ''), ('std_dev', '_std')):
        flat = np.asarray(getattr(t, v), dtype=float)[:, 0, i]
        out[f'PL/radial_current{suf}'] = msrnoise_order(
            flat_to_axes(flat, (len(surfaces), nz, G_fine))[0], axis=1)
    return out


def _rz_mesh_check(mesh, pr: dict) -> None:
    """A state-point mesh against the profile's RZ mesh (D2): cylindrical,
    the id, the origin and the r, phi and z grids as doubles, exactly."""
    mid, r, phi, z, origin, _ = pr['rz_mesh']
    _require(type(mesh).__name__ == 'CylindricalMesh' and int(mesh.id) == mid,
             f'state-point mesh {type(mesh).__name__} {int(mesh.id)} is not the cylindrical '
             f'RZ mesh {mid}')
    for name, want in (('r_grid', r), ('phi_grid', phi), ('z_grid', z), ('origin', origin)):
        got = [float(x) for x in np.asarray(getattr(mesh, name), dtype=float).reshape(-1)]
        _require(got == [float(x) for x in want], f'state-point RZ mesh {name} differs from D2')


def rz_tally_arrays(sp, spec: dict, pr: dict) -> dict:
    """The raw RZ tallies of a state point (R4b2a) and the means of the Z
    tallies they mirror: per role (spec['rz']['tallies']) and score,
    'RZT/<role>/<score>' and '_std' (R = 3456 regions first, then the
    non-mesh filters in OpenMC order, energy bins ascending) and
    'ZT/<role>/<score>' (192 slices first). Filters, the RZ mesh (D2) and
    the Z mesh are checked."""
    out = {}
    zm = pr['meshes']['Z']
    nz = int(np.prod(zm[1]))
    _, r, phi, zg, _, _ = pr['rz_mesh']
    R = (len(r) - 1) * (len(phi) - 1) * (len(zg) - 1)
    for role in RZ_ROLE_ORDER:
        rec = spec['rz']['tallies'][role]
        for key, tid, n in (('RZT', rec['rz_id'], R), ('ZT', rec['z_id'], nz)):
            t = sp.tallies[int(tid)]
            want = RZ_ROLES[role]
            got = (tuple(str(x) for x in t.scores), t.estimator,
                   tuple((type(f).__name__, int(f.num_bins)) for f in t.filters[1:]))
            _require(got == want and type(t.filters[0]).__name__ == 'MeshFilter',
                     f'tally {tid} ({key} {role}) is {got}, not {want}')
            if key == 'RZT':
                _rz_mesh_check(t.filters[0].mesh, pr)
            else:
                _mesh_geometry_check(t.filters[0].mesh, zm)
            shape = (n,) + tuple(int(f.num_bins) for f in t.filters[1:])
            for i, score in enumerate(t.scores):
                for v, suf in (('mean', ''), ('std_dev', '_std')):
                    if key == 'ZT' and suf:
                        continue
                    flat = np.asarray(getattr(t, v), dtype=float)[:, 0, i]
                    out[f'{key}/{role}/{score}{suf}'] = flat_to_axes(flat, shape)
    return out


def rz_raw(rep: dict, key: str = 'RZT', nr: int | None = None) -> dict:
    """The (mean, std) pairs of the raw RZ tallies of replica arrays
    (role/score), summed over the rings when nr is given (std in
    quadrature): the inputs of rz_layout_arrays."""
    out = {}
    for role in RZ_ROLE_ORDER:
        for score in RZ_ROLES[role][0]:
            m = np.asarray(rep[f'{key}/{role}/{score}'], dtype=float)
            s_ = np.asarray(rep[f'{key}/{role}/{score}_std'], dtype=float)
            if nr is not None:
                m, s_ = ring_sum(m, nr), ring_sum(s_, nr, quadrature=True)
            out[f'{role}/{score}'] = (m, s_)
    return out


def ce_mesh_arrays(sp, G_fine: int, profile=None) -> dict:
    """flux and nu-fission by CASMO-8 group on meshes A and R1 (raw); the
    profile's TFM meshes (none for msre-c2, P6a)."""
    pr = _prof(profile)
    out = {}
    for key in pr['ce_mesh_tallies']:
        n = int(np.prod(pr['meshes'][key][1]))
        t = _find_tally(sp, lambda t, k=key: t.name == TALLY_PREFIX + k, f'tally {key}')
        kinds = [type(f).__name__ for f in t.filters]
        _require(kinds == ['MeshFilter', 'EnergyFilter'], f'{key} filters {kinds}')
        for s in ('flux', 'nu-fission'):
            i = list(t.scores).index(s)
            for v, suf in (('mean', ''), ('std_dev', '_std')):
                flat = np.asarray(getattr(t, v), dtype=float)[:, 0, i]
                out[f'{key}_{s.replace("-", "_")}{suf}'] = msrnoise_order(
                    flat_to_axes(flat, (n, G_fine)), axis=1)
    return out


def _global_tally(sp, name: str) -> list:
    gt = sp.global_tallies
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in gt['name']]
    _require(name in names, f'global tally {name} missing ({names})')
    row = gt[names.index(name)]
    return [float(row['mean']), float(row['std_dev'])]


def load_run(run_dir) -> dict:
    """A finished run directory: spec, tfm_b run_info, mgxs_run record, the
    statepoint (sha256 verified) and summary."""
    d = Path(run_dir).resolve()
    spec = json.loads((d / SPEC).read_text())
    info = json.loads((d / B.RUN_INFO).read_text())
    rec = json.loads((d / RUN_RECORD).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{d}: the OpenMC run did not finish (returncode {info.get("returncode")})')
    _require(rec.get('error') is None and rec.get('pins', {}).get('pass') is True,
             f'{d}: the mgxs_run record holds an error or failed pins')
    _require(rec.get('run_info_sha256') == P.sha256(d / B.RUN_INFO),
             f'{d}: run_info.json differs from the one mgxs_run.json recorded')
    sps = info['statepoints_sha256']
    _require(len(sps) == 1, f'{d}: {len(sps)} statepoints recorded (1 expected)')
    name, sha = next(iter(sps.items()))
    _require(P.sha256(d / name) == sha, f'{d / name}: sha256 differs from run_info.json')
    _require(info['inputs_sha256'] == spec['inputs_sha256'] == rec['inputs_sha256'],
             f'{d}: inputs differ between the spec and the run records')
    _require((d / 'summary.h5').is_file(), f'{d}: no summary.h5')
    return {'dir': d, 'spec': spec, 'info': info, 'record': rec, 'statepoint': d / name,
            'statepoint_sha256': sha, 'summary_sha256': P.sha256(d / 'summary.h5')}


def replica_arrays(run: dict) -> dict:
    """Everything export and check need from one replica's state point: the
    per-library arrays for CASMO-8 and the condensed structures (openmc.mgxs
    get_condensed_library), the Z axial currents, the A/R1 tallies, k, the
    leakage, the entropy and the runtime. Keys 'Z/CASMO-8/D', 'G0/CASMO-2/beta',
    ... On Z and XZ, scatter, D and D_variant_tl are D4' (apply_d4_prime, from
    the CASMO-8 raw rates of d4_raw_arrays), and scatter_openmc_mgxs and
    D_openmc_mgxs the openmc.mgxs values of P2. A run whose spec records
    plane_moments (P4c1) also gives the PL/ arrays (plane_arrays, and
    PL/ref_total_rate: the Z 'total' MGXS total rate, CASMO-8)."""
    import openmc
    import openmc.mgxs as mgxs
    spec = run['spec']
    plane = spec.get('plane_moments') is not None
    pr = spec_profile(spec)
    profile = None if pr['name'] == DEFAULT_DECK else pr['name']
    meshes = pr['meshes']
    if profile is None:
        libs, _, tallies = _build_libraries(_geometry(run['dir']), plane)
    else:
        libs, _, tallies = _build_libraries(_geometry(run['dir']), plane, profile)
    table = describe_tallies(tallies)
    _require(table == spec['tallies'], 'the rebuilt tallies differ from the spec')
    sp = openmc.StatePoint(str(run['statepoint']))
    _require(sp.summary is not None, 'the state point is not linked with summary.h5')
    got = describe_tallies(sp.tallies.values())
    bad = sorted(set(got) ^ set(table)) + sorted(k for k in set(got) & set(table)
                                                  if got[k] != table[k])
    _require(not bad, f'state-point tallies differ from the spec: ids {bad[:10]}')
    out = {}
    meta = {'tally_table_equal': True, 'n_tallies': len(got)}
    lkeys = _lib_layouts(pr) + ('G0',)
    for key in lkeys:
        libs[key].load_from_statepoint(sp)
    for s in STRUCTURES:
        G = len(GROUP_EDGES_EV[s]) - 1
        for key in lkeys:
            lib = (libs[key] if s == TALLIED else libs[key].get_condensed_library(
                mgxs.EnergyGroups(np.asarray(GROUP_EDGES_EV[s]))))
            if key == 'G0':
                arrs = global_arrays(lib, G)
            else:
                arrs = layout_arrays(lib, int(np.prod(meshes[key][1])), G)
                if s == TALLIED:            # the raw rates of D4' (P3a)
                    arrs.update(d4_raw_arrays(lib, int(np.prod(meshes[key][1])), G))
                if plane and key == 'Z' and s == TALLIED:    # E10 I2's reference (P4c1)
                    tr = lib.get_mgxs(lib.domains[0], 'total').rxn_rate_tally
                    R = int(np.prod(meshes[key][1]))
                    for v, suf in (('mean', ''), ('std_dev', '_std')):
                        out['PL/ref_total_rate' + suf] = _rate(tr, R, G, v)
            out.update({f'{key}/{s}/{k}': v for k, v in arrs.items()})
    if 'rz_mesh' in pr:             # R4b2a (D4): the RZ arrays from the raw RZ tallies
        out.update(rz_tally_arrays(sp, spec, pr))
        raw = rz_raw(out)
        for s in STRUCTURES:
            out.update({f'RZ/{s}/{k}': v for k, v in rz_layout_arrays(raw, s).items()})
        meta['rz'] = {k: v['rz_id'] for k, v in spec['rz']['tallies'].items()}
    for key in pr['layouts']:
        apply_d4_prime(out, key)
    G8 = len(GROUP_EDGES_EV[TALLIED]) - 1
    cur = current_arrays(sp, G8, profile)
    meta['current_mapping'] = cur['mapping']
    meta['current_tally_id'] = cur['tally_id']
    for s in STRUCTURES:
        groups = coarse_map(TALLIED, s)
        out[f'Z/{s}/axial_current'] = coarse_sum(cur['axial_current'], groups, axis=1)
        # quadrature over the fine groups (uncorrelated): understates for
        # positively correlated groups (module doc); R6 takes the replica se
        out[f'Z/{s}/axial_current_std'] = np.sqrt(coarse_sum(cur['axial_current_std'] ** 2,
                                                             groups, axis=1))
    out.update({f'CE/{k}': v for k, v in ce_mesh_arrays(sp, G8, profile).items()})
    if plane:
        out.update(plane_arrays(sp, G8, profile))
        meta['plane_moments'] = {k: int(v) for k, v in spec['plane_moments']['tally_ids'].items()}
    out['CE/k_combined'] = np.array([float(sp.keff.n), float(sp.keff.s)])
    out['CE/leakage'] = np.array(_global_tally(sp, 'leakage'))
    out['CE/entropy'] = np.asarray(sp.entropy, dtype=float)
    meta.update({'seed': int(sp.seed), 'particles': int(sp.n_particles),
                 'batches': int(sp.n_batches), 'inactive': int(sp.n_inactive),
                 'n_realizations': int(sp.n_realizations),
                 'runtime': {k: float(v) for k, v in sp.runtime.items()},
                 'statepoint_version': [int(x) for x in sp.version],
                 'openmc_version_statepoint': [int(x) for x in sp.version],
                 'date_and_time': str(sp.date_and_time)})
    b = spec['budget']
    _require(meta['seed'] == b['seed'] and meta['particles'] == b['particles']
             and meta['batches'] == b['batches'] and meta['inactive'] == b['inactive'],
             f'state point settings {meta} differ from the spec budget {b}')
    return out, meta


def _pool(reps: list, key: str):
    return pool_replicas([r[key] for r in reps], [r[key + '_std'] for r in reps])


def _plain(obj):
    """JSON-plain copy (numpy -> Python), for the provenance."""
    return json.loads(_dumps(obj))


def assemble_set(reps: list, layout_key: str, s: str, kept, edges: dict, provenance: dict,
                 approximations=None, overrides=None):
    """The SurrogateSet of one layout and structure from the replica arrays
    (kept: region indices of the full mesh); approximations (P6a; None:
    surrogate.APPROXIMATIONS, the TRIGA list) the set's D13 list. 'RZ'
    (R4b2a): layout 'rz' with edges 'z' and 'r', and overrides (D, D_std,
    D_z, D_z_std of rz_directions) replace the pooled values. Returns
    (set, fallback per replica)."""
    from msrnoise import surrogate
    kept = np.asarray(kept, dtype=int)
    pre = f'{layout_key}/{s}/'
    g0 = f'G0/{s}/'
    kw = {}
    # chi fallback per replica, then the replica mean
    chis, chi_sds, masks = [], [], []
    for r in reps:
        c, cs, m = apply_chi_fallback(r[pre + 'chi_prompt'][kept], r[pre + 'chi_prompt_std'][kept],
                                      r[pre + 'chi_denominator'][kept], r[g0 + 'chi_prompt'],
                                      r[g0 + 'chi_prompt_std'])
        chis.append(c), chi_sds.append(cs), masks.append(m)
    kw['chi_prompt'], kw['chi_prompt_std'] = pool_replicas(chis, chi_sds)
    mask = np.any(np.stack(masks), axis=0)
    for name in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'flux',
                 'fission_production', 'beta_region', 'lambda_region'):
        m, sd = pool_replicas([r[pre + name][kept] for r in reps],
                              [r[pre + name + '_std'][kept] for r in reps])
        kw[name], kw[name + '_std'] = m, sd
    for name, attr in (('beta', 'beta'), ('chi_delayed', 'chi_delayed'), ('lambda', 'lambda_')):
        kw[attr], kw[name + '_std'] = _pool(reps, g0 + name)
    if layout_key == 'Z':
        k0, k1 = int(kept[0]), int(kept[-1])
        _require(np.array_equal(kept, np.arange(k0, k1 + 1)), 'Z kept slices not contiguous')
        faces = np.arange(k0, k1 + 2)
        kw['axial_current'], kw['axial_current_std'] = pool_replicas(
            [r[pre + 'axial_current'][faces] for r in reps],
            [r[pre + 'axial_current_std'][faces] for r in reps])
        layout = dict(layout='z', z_edges_cm=edges['z'])
    elif layout_key == 'RZ':            # R4b2a: the radial D (D5) and the axial D_z (D6)
        layout = dict(layout='rz', z_edges_cm=edges['z'], r_edges_cm=edges['r'])
        _require(overrides is not None and set(overrides) == {'D', 'D_std', 'D_z', 'D_z_std'},
                 "an 'rz' set needs D, D_std, D_z and D_z_std (rz_directions)")
        kw.update({k: np.asarray(v, dtype=float) for k, v in overrides.items()})
    else:
        layout = dict(layout='xz', z_edges_cm=edges['z'], x_edges_cm=edges['x'])
    if approximations is not None:      # P6a: a non-default profile's list
        kw['approximations'] = list(approximations)
    st = surrogate.SurrogateSet(chi_fallback=mask, group_edges_ev=msrnoise_edges(s),
                                group_structure=s, provenance=provenance, **layout, **kw)
    return st, [m.tolist() for m in masks]


def roundtrip_check(st, directory) -> dict:
    """E6: read back and compare every array bitwise (dtype, shape, bytes)."""
    from msrnoise import surrogate
    back = surrogate.read(directory)
    a, b = st.arrays(), back.arrays()
    bad = sorted(k for k in set(a) | set(b) if k not in a or k not in b
                 or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape
                 or a[k].tobytes() != b[k].tobytes())
    meta_equal = st.metadata() == back.metadata()
    return {'arrays': len(a), 'unequal': bad, 'metadata_equal': meta_equal,
            'sha256_equal': back.sha256 == st.sha256,
            'pass': not bad and meta_equal and back.sha256 == st.sha256}


def _edges_1d(key: str, axis: int, i0: int, i1: int, profile=None) -> np.ndarray:
    _, dims, ll, ur, _ = _prof(profile)['meshes'][key]
    w = (ur[axis] - ll[axis]) / dims[axis]
    return ll[axis] + w * np.arange(i0, i1 + 2, dtype=float)


def _manifest(out: Path, kind: str, extra: dict, phase: str = PHASE) -> None:
    """manifest.json of out (written last): the sha256 of every file below
    out, the artifacts' own surrogate_*/manifest.json included; only out's
    top-level manifest.json is left out (compared by the path relative to
    out, not by the file name)."""
    files = sorted(p for p in out.rglob('*')
                   if p.is_file() and p.relative_to(out).as_posix() != MANIFEST)
    man = {'kind': kind, 'tool': TOOL, 'task': task_of(phase), 'phase': phase, 'written': P.now(),
           'host': platform.node(),
           'files_sha256': {p.relative_to(out).as_posix(): P.sha256(p) for p in files}}
    man.update(extra)
    _write_json(out / MANIFEST, man)


def _msrnoise_record() -> dict:
    import msrnoise
    from msrnoise import surrogate
    return {'msrnoise_file': str(Path(msrnoise.__file__).resolve()),
            'surrogate_file': str(Path(surrogate.__file__).resolve()),
            'surrogate_sha256': P.sha256(surrogate.__file__)}


def ce_replica_se(reps: list, inactive: int, profile=None) -> dict:
    """Replica standard errors (replica_se) of the CE reference quantities,
    keyed as in ce_reference.npz: k_combined and leakage (0-d, of the
    estimate), entropy_active_mean (0-d, of the mean over the active
    batches), z_fission_production and its unit-total shape (each replica
    normalized to its own total), z_flux__<s> and z_axial_current__<s> for
    every structure, the A and R1 flux and nu-fission tallies; n_replicas.
    NaN arrays for one replica."""
    se = {'n_replicas': np.array(len(reps))}
    for q in ('k_combined', 'leakage'):
        se[q] = replica_se([r[f'CE/{q}'][0] for r in reps])
    se['entropy_active_mean'] = replica_se([r['CE/entropy'][inactive:].mean() for r in reps])
    fps = [np.asarray(r[f'Z/{TALLIED}/fission_production'], dtype=float) for r in reps]
    se['z_fission_production'] = replica_se(fps)
    se['z_fission_production_unit_total'] = replica_se([f / f.sum() for f in fps])
    for s in STRUCTURES:
        for q in ('flux', 'axial_current'):
            se[f'z_{q}__{s}'] = replica_se([r[f'Z/{s}/{q}'] for r in reps])
    for key in _prof(profile)['ce_mesh_tallies']:
        for q in ('flux', 'nu_fission'):
            se[f'{key}_{q}__{TALLIED}'] = replica_se([r[f'CE/{key}_{q}'] for r in reps])
    return se


PLANE_PER_STRUCTURE = ('D_J', 'D_J_std', 'D_plane', 'D_plane_std', 'unresolved',
                       'unresolved_sigma_tr', 'unresolved_J', 'unresolved_se',
                       'Sigma_tr_J', 'Sigma_tr_J_std', 'J_z', 'J_z_std', 'f', 'f_std',
                       'Sigma_L', 'Sigma_L_std', 'L', 'L_std', 'phi_TL', 'phi_TL_std')
PLANE_VARIANTS = ('D_J_mean_of_ratios', 'Sigma_tr_J_mean_of_ratios', 'f_mean_of_ratios',
                  'Sigma_L_mean_of_ratios', 'Sigma_tr_J_interp', 'D_J_interp', 'D_Jf')


RZ_NR = len(RZ_R_EDGES) - 1


def rz_kept(k0: int, k1: int, nr: int = RZ_NR) -> np.ndarray:
    """The kept RZ regions (D5): every ring of the kept Z slices k0..k1,
    regions iz nr + ir, contiguous."""
    return np.arange(int(k0) * nr, (int(k1) + 1) * nr)


def rz_slices_positive(reps: list, nz: int, nr: int = RZ_NR) -> np.ndarray:
    """(nz,) bool: slice k has every r-z cell (regions k nr .. k nr + nr - 1)
    with a positive CASMO-8 tracklength flux in every replica and every group
    (the truncation's all-positive condition; owner 2026-12-10, R4b2b)."""
    ok = np.ones(int(nz), dtype=bool)
    for rep_ in reps:
        phi = np.asarray(rep_[f'RZ/{TALLIED}/flux'], dtype=float)
        _require(phi.ndim == 2 and phi.shape[0] == int(nz) * nr,
                 f'rz_slices_positive: RZ flux {phi.shape} is not ({int(nz) * nr}, G)')
        ok &= np.all((phi > 0.0).reshape(int(nz), nr * phi.shape[1]), axis=1)
    return ok


def rz3_check(reps: list, seeds: list, kept, nr: int = RZ_NR) -> None:
    """RZ-3 (D5): every kept RZ cell has a positive tracklength flux in
    every CASMO-8 group in every replica; else refuse (exit 2) naming the
    cell (ring, slice), the group and the seed."""
    kept = np.asarray(kept, dtype=int)
    for rep_, seed in zip(reps, seeds):
        phi = np.asarray(rep_[f'RZ/{TALLIED}/flux'], dtype=float)[kept]
        bad = np.argwhere(~(phi > 0.0))
        if bad.size:
            r = int(kept[bad[0][0]])
            _require(False, f'RZ-3: kept RZ cell ring {r % nr}, slice {r // nr} (region {r}) has '
                     f'no positive tracklength flux in {TALLIED} group {int(bad[0][1])} '
                     f'(seed {int(seed)}; {len(bad)} cell-groups in all)')


def rz_axial_moments(fine: dict, kept, groups) -> dict:
    """J, T, S1 (and _std, in quadrature) of one replica's rz_plane_fine
    moments on the kept RZ cells, condensed to the coarse groups (PLANE_RULES
    'condensation': fine moments summed before any ratio)."""
    kept = np.asarray(kept, dtype=int)
    out = {}
    for k in ('J', 'T', 'S1'):
        out[k] = coarse_sum(np.asarray(fine[k], dtype=float)[kept], groups, axis=1)
        out[k + '_std'] = np.sqrt(coarse_sum(np.asarray(fine[k + '_std'], dtype=float)[kept] ** 2,
                                             groups, axis=1))
    return out


def rz_directions(reps: list, kept, nr: int = RZ_NR) -> dict:
    """Per structure, the two diffusion coefficients of the kept RZ cells
    (OQ-18): the radial D (the pooled D4' D with D5's fallback,
    radial_fallback) and the axial D_z (D6, axial_d on the RZ moments);
    with the pooled D4' before the fallback and every axial_d array."""
    kept = np.asarray(kept, dtype=int)
    fine = [rz_plane_fine(r) for r in reps]
    out = {}
    for s in STRUCTURES:
        pre = f'RZ/{s}/'
        D, Ds = _pool_kept(reps, pre + 'D', kept)
        st, sts = _pool_kept(reps, pre + 'sigma_t', kept)
        Dr, Drs, fb = radial_fallback(D, Ds, [np.asarray(r[pre + 'D'], dtype=float)[kept]
                                              for r in reps], st, sts)
        groups = coarse_map(TALLIED, s)
        ax = axial_d([rz_axial_moments(f, kept, groups) for f in fine], st, sts, nr)
        out[s] = dict(ax, D=Dr, D_std=Drs, D_fallback=fb, D_d4=D, D_d4_std=Ds)
    return out


def _pool_kept(reps: list, key: str, kept):
    return pool_replicas([np.asarray(r[key], dtype=float)[kept] for r in reps],
                         [np.asarray(r[key + '_std'], dtype=float)[kept] for r in reps])


RZ_PER_STRUCTURE = ('D_J', 'D_J_std', 'D_J_std_batch', 'Sigma_tr_J', 'Sigma_tr_J_interp', 'J_z',
                    'J_z_std', 'J_z_ring_max', 'unresolved', 'unresolved_sigma_tr', 'unresolved_J',
                    'unresolved_se', 'D_z', 'D_z_std', 'D_z_interp', 'D_z_fallback', 'D',
                    'D_std', 'D_fallback', 'D_d4', 'D_d4_std')
RZ_MASKS = ('unresolved', 'unresolved_sigma_tr', 'unresolved_J', 'unresolved_se', 'D_z_interp',
            'D_z_fallback', 'D_fallback')
RZ_RULES = {
    'radial': "D5 (OQ-18, OQ-21): the set's D is the pooled D4' D (radial and azimuthal); where "
              "it is not finite and > 0, or (n >= 2) its replica relative se exceeds 0.05, D = "
              '1/(3 sigma_t), D_std = D sigma_t_std/sigma_t (D_fallback)',
    'axial': 'D6 (OQ-18, OQ-21, OQ-23): D_J,z = 1/(3 Sigma_tr,J), Sigma_tr,J = (T_z - S1_z)/J_z of '
             "the replica-summed RZ moments (PLANE_RULES 'moments', 'condensation'); D_J_std the "
             "replica se ('pooling'; NaN for one replica). Unresolved: Sigma_tr,J not finite or "
             '<= 0; |J_z| < 0.05 max over the kept slices of |J_z| of the same ring and group; '
             "n >= 2 and D_J_std/|D_J| > 0.05. The set's D_z: D_J,z where resolved; else 1/(3 "
             'Sigma_tr,J,interp), Sigma_tr,J interpolated linearly over the slice index within '
             'the ring and group from the resolved slices (the nearest resolved value at the '
             'ends), D_z_std = D_z x the larger relative se of the one or two resolved values '
             'used (D_z_interp); a ring and group with no resolved slice, or an interpolated '
             'Sigma_tr,J not finite and > 0: 1/(3 sigma_t) with the radial D_std rule '
             '(D_z_fallback)',
    'one_replica': 'for one replica (no replica se) the relative se of a resolved D_J,z, and the '
                   "set's D_z_std there, is the batch standard deviation by tally arithmetic "
                   '(D_J_std_batch: the moments\' batch stds, sums in quadrature, the ratio\'s '
                   'relative errors in quadrature); D_J_std stays NaN as PLANE_RULES says',
    'RZ-3': 'a kept RZ cell without positive tracklength flux in every CASMO-8 group (any '
            'replica) refuses the export',
    'regions': 'region r = iz N_r + ir (N_r = 18 rings, N_z = 192 slices of the Z mesh); the kept '
               'cells are every ring of the Z layout\'s kept slices',
}


def rz_export_arrays(reps: list, seeds: list, k0: int, k1: int, dirs: dict, rsets: dict,
                     task: str = TASK) -> tuple:
    """rz/rz_plane.npz (D6) and its export.json record: per structure s
    ('<s>__<name>', RZ_PER_STRUCTURE over the kept RZ cells, (R_kept, G));
    per replica the raw CASMO-8 RZ moments over the whole RZ mesh
    ('replica_<seed>__<moment>', RZ_MOMENTS); z_edges_cm of the kept slices,
    r_edges_cm; 'metadata' (a JSON string: each 'rz' set's sha256, the
    kept slices and regions, the seeds, the mask counts per group, the
    rules)."""
    arrays, counts = {}, {}
    for s in STRUCTURES:
        for name in RZ_PER_STRUCTURE:
            arrays[f'{s}__{name}'] = np.asarray(dirs[s][name])
        counts[s] = {m: np.sum(dirs[s][m], axis=0).astype(int).tolist() for m in RZ_MASKS}
    for seed, r in zip(seeds, reps):
        fr = rz_plane_fine(r)
        for k in RZ_MOMENTS:
            arrays[f'replica_{int(seed)}__{k}'] = np.asarray(fr[k])
    arrays['z_edges_cm'] = np.asarray(_edges_1d('Z', 2, int(k0), int(k1), 'msre-c3'))
    arrays['r_edges_cm'] = np.asarray(RZ_R_EDGES, dtype=float)
    kept = rz_kept(k0, k1)
    meta = {'kind': 'mgxs_surrogate rz moments', 'tool': TOOL, 'task': task,
            'rz_set_sha256': {s: rsets[s].sha256 for s in STRUCTURES},
            'k0': int(k0), 'k1': int(k1), 'n_rings': RZ_NR,
            'kept_regions': [int(kept[0]), int(kept[-1])], 'n_replicas': len(reps),
            'seeds': [int(x) for x in seeds], 'structures': list(STRUCTURES),
            'group_edges_ev_msrnoise': {s: msrnoise_edges(s).tolist() for s in STRUCTURES},
            'mask_counts_per_group': counts, 'rules': dict(RZ_RULES),
            'plane_rules': dict(PLANE_RULES), 'per_structure': list(RZ_PER_STRUCTURE),
            'per_replica': list(RZ_MOMENTS),
            'thresholds': {'j_frac': PLANE_J_FRAC, 'rse_max': PLANE_RSE_MAX}}
    arrays['metadata'] = np.array(_dumps(meta))
    rec = {k: meta[k] for k in ('rz_set_sha256', 'k0', 'k1', 'n_rings', 'kept_regions',
                                'n_replicas', 'seeds', 'mask_counts_per_group', 'rules',
                                'thresholds')}
    return arrays, rec


def plane_export_arrays(reps: list, seeds: list, k0: int, k1: int, zsets: dict,
                        profile=None, task: str = TASK) -> tuple:
    """plane/plane.npz of an export with plane moments (P4c addendum,
    Storage) and its export.json record. Per structure s ('<s>__<name>',
    over the kept Z slices k0..k1): PLANE_PER_STRUCTURE and PLANE_VARIANTS
    of plane_pool, with D_set the 'z' set's D and D_std (zsets[s]); per
    replica the raw CASMO-8 moments over the whole Z mesh
    ('replica_<seed>__<moment>', PLANE_MOMENTS); 'z_edges_cm' of the kept
    slices; 'metadata' (a JSON string: each structure's Z set sha256, k0,
    k1, the seeds, n, the unresolved counts per group and PLANE_RULES)."""
    kept = np.arange(int(k0), int(k1) + 1)
    fine = [plane_fine(r) for r in reps]
    arrays, counts = {}, {}
    for s in STRUCTURES:
        st = zsets[s]
        pooled = plane_pool(fine, coarse_map(TALLIED, s), kept, st.D, st.D_std)
        for name in PLANE_PER_STRUCTURE + PLANE_VARIANTS:
            arrays[f'{s}__{name}'] = np.asarray(pooled[name])
        counts[s] = {c: np.sum(pooled[k], axis=0).astype(int).tolist()
                     for c, k in (('unresolved', 'unresolved'), ('sigma_tr', 'unresolved_sigma_tr'),
                                  ('J', 'unresolved_J'), ('se', 'unresolved_se'))}
    for seed, fr in zip(seeds, fine):
        for k in PLANE_MOMENTS:
            arrays[f'replica_{int(seed)}__{k}'] = np.asarray(fr[k])
    arrays['z_edges_cm'] = _edges_1d('Z', 2, int(k0), int(k1), profile)
    meta = {'kind': 'mgxs_surrogate plane moments', 'tool': TOOL, 'task': task,
            'z_set_sha256': {s: zsets[s].sha256 for s in STRUCTURES},
            'k0': int(k0), 'k1': int(k1), 'n_replicas': len(reps),
            'seeds': [int(x) for x in seeds], 'structures': list(STRUCTURES),
            'group_edges_ev_msrnoise': {s: msrnoise_edges(s).tolist() for s in STRUCTURES},
            'unresolved_counts_per_group': counts, 'rules': dict(PLANE_RULES),
            'per_structure': list(PLANE_PER_STRUCTURE), 'variants': list(PLANE_VARIANTS),
            'per_replica': list(PLANE_MOMENTS),
            'thresholds': {'j_frac': PLANE_J_FRAC, 'rse_max': PLANE_RSE_MAX}}
    arrays['metadata'] = np.array(_dumps(meta))
    rec = {k: meta[k] for k in ('z_set_sha256', 'k0', 'k1', 'n_replicas', 'seeds',
                                'unresolved_counts_per_group', 'rules', 'thresholds')}
    return arrays, rec


def export(run_dirs, out_dir, build_record, phase: str = PHASE,
           build: str = DEFAULT_BUILD) -> Path:
    """State points -> artifacts, CE reference, replica arrays, variants;
    manifest last (phase: the label of the records). Every replica ran on
    the named build (its mgxs_run.json build, p7b2 when absent, and its pins
    equal BUILDS[build]); build_record is that build's record
    (build_record_check). A necluster export adds build and build_label to
    the provenance and to export.json; a p7b2 export adds no key. Replicas
    whose specs record plane_moments (all or none) also give plane/plane.npz
    (plane_export_arrays) and export.json 'plane_moments'. The deck profile
    (P6a) is the one the specs record (spec_profile; all replicas the same,
    never from the command line): a non-default profile's deck files are
    checked against its pins (deck_files_check), its layouts are exported
    ('z' only for msre-c2), its sets carry its approximations, and its
    provenance and export.json add 'deck_profile'; a default-profile export
    gains no key."""
    import openmc
    _check_phase(phase)
    check_build(build)
    out = _fresh_dir(out_dir)
    runs = [load_run(d) for d in run_dirs]
    seeds = [r['spec']['budget']['seed'] for r in runs]
    _require(len(set(seeds)) == len(seeds), f'replica seeds repeat: {seeds}')
    s0 = runs[0]['spec']
    for r in runs[1:]:
        for k in ('deck_sha256', 'tallies', 'libraries', 'inputs_sha256'):
            if k == 'inputs_sha256':
                a = {n: v for n, v in r['spec'][k].items() if n != 'settings.xml'}
                b = {n: v for n, v in s0[k].items() if n != 'settings.xml'}
                _require(a == b, f'{r["dir"]}: deck inputs differ from the first replica')
            else:
                _require(r['spec'][k] == s0[k], f'{r["dir"]}: spec {k} differs')
        _require({x: r['spec']['budget'][x] for x in BUDGET_TAGS}
                 == {x: s0['budget'][x] for x in BUDGET_TAGS}, 'replica budgets differ')
        _require(r['spec'].get('plane_moments') == s0.get('plane_moments'),
                 f'{r["dir"]}: plane_moments differs from the first replica (P4c1)')
        _require(r['spec'].get('deck_profile') == s0.get('deck_profile'),
                 f'{r["dir"]}: deck_profile differs from the first replica (P6a)')
    plane = s0.get('plane_moments') is not None
    pr = spec_profile(s0)
    profile = None if pr['name'] == DEFAULT_DECK else pr['name']
    for r in runs:                 # P6a: the deck files of the profile (its pins; the reverse)
        deck_files_check(r['spec'].get('deck_files_sha256') or {}, pr)
        if profile is not None:
            _require(all(r['spec']['inputs_sha256'][n] == P.sha256(r['dir'] / n)
                         == KNOWN_DECKS[pr['deck']][n] for n in ('geometry.xml', 'materials.xml')),
                     f'{r["dir"]}: the run geometry/materials are not the {pr["deck"]} files')
    _require(not pr['plane_required'] or plane,
             f'deck profile {pr["name"]}: the runs have no plane moments (card P6a)')
    named = [run_build(r['record']) for r in runs]
    _require(len(set(named)) == 1, f'replicas ran on different builds: {named}')
    _require(named[0] == build, f'the replicas ran on build {named[0]!r}, not --build {build!r}')
    builds = {json.dumps(_plain({k: r['record']['pins']['got'][k] for k in PINS}))
              for r in runs}
    _require(len(builds) == 1, 'replicas ran on different builds or cross sections')
    if build != DEFAULT_BUILD:     # P3b: p7b2 as in P3a (E1 in check judges its pins)
        got0 = runs[0]['record']['pins']['got']
        _require(all(got0.get(k) == BUILDS[build][k] for k in PINS),
                 f'the replicas\' pins are not the {build} pins: {got0}')
    br_check = build_record_check(build, build_record)
    br_sha = br_check['sha256']
    reps, metas = [], []
    for r in runs:
        arr, meta = replica_arrays(r)
        reps.append(arr), metas.append(meta)
        np.savez(out / f'replica_{r["spec"]["budget"]["seed"]}.npz',
                 **{k.replace('/', '__'): v for k, v in arr.items()})
    # truncation (D5) on the pooled CASMO-2 Z flux; 'xz' rule
    fis, _ = _pool(reps, f'Z/{TRUNC_STRUCTURE}/fission_production')
    phi2, phi2_sd = _pool(reps, f'Z/{TRUNC_STRUCTURE}/flux')
    rz_ok = (rz_slices_positive(reps, fis.shape[0]) if 'RZ' in pr['layouts'] else None)
    tz = truncate_z(fis, phi2, phi2_sd, slice_ok=rz_ok)
    kept_z = np.arange(tz['k0'], tz['k1'] + 1)
    tz['dropped_flux_fraction'] = {s: dropped_fraction(_pool(reps, f'Z/{s}/flux')[0], kept_z)
                                   for s in STRUCTURES}
    tz['z_lo_cm'], tz['z_hi_cm'] = (float(_edges_1d('Z', 2, tz['k0'], tz['k1'], profile)[0]),
                                    float(_edges_1d('Z', 2, tz['k0'], tz['k1'], profile)[-1]))
    kept_rz = rz_dirs = None
    if 'RZ' in pr['layouts']:      # R4b2a: RZ-3, then the two diffusion coefficients (D5, D6)
        kept_rz = rz_kept(tz['k0'], tz['k1'])
        rz3_check(reps, seeds, kept_rz)
        rz_dirs = rz_directions(reps, kept_rz)
    txz = kept_xz = None
    if 'XZ' in pr['layouts']:      # P6a: msre-c2 has no XZ layout
        nx, nz = MESHES['XZ'][1][0], MESHES['XZ'][1][2]
        xfis, _ = _pool(reps, f'XZ/{TRUNC_STRUCTURE}/fission_production')
        xphi2, xphi2_sd = _pool(reps, f'XZ/{TRUNC_STRUCTURE}/flux')
        xphi8, _ = _pool(reps, f'XZ/{TALLIED}/flux')
        txz = truncate_xz(tz['k0'], tz['k1'], xfis, xphi2, xphi2_sd, xphi8, nx, nz)
        kept_xz = np.asarray(txz['regions'])
        txz['dropped_flux_fraction'] = {s: dropped_fraction(_pool(reps, f'XZ/{s}/flux')[0],
                                                            kept_xz) for s in STRUCTURES}
    rec0 = runs[0]['record']
    prov_common = {
        'generator': GENERATOR, 'openmc_version': openmc.__version__,
        'executable_sha256': rec0['pins']['got']['executable_sha256'],
        'libopenmc_sha256': rec0['pins']['got']['libopenmc_sha256'],
        'openmc_commit': rec0['pins']['got']['commit_hash_printed'],
        'build_record_sha256': br_sha,
        'deck_path': s0['deck_dir'], 'deck_sha256': s0['deck_sha256'],
        'cross_sections': rec0['cross_sections']['path'],
        'cross_sections_sha256': rec0['cross_sections']['sha256'],
        'statepoint_sha256': [r['statepoint_sha256'] for r in runs],
        'seeds': [int(x) for x in seeds],
        'particles': int(s0['budget']['particles']), 'batches': int(s0['budget']['batches']),
        'inactive': int(s0['budget']['inactive']),
        'mgxs': {'libraries': s0['libraries'], 'row_column': 'outin (scatter[to, from])',
                 'estimators': ESTIMATORS,
                 'order_groups': 'increasing (group 0 = highest energy)',
                 'replica_mean': 'mean over replicas of each coefficient (a mean of ratios); '
                                 '_std = sqrt(sum_r std_r^2) / n',
                 'v': '1 / inverse-velocity; std by the delta method',
                 'chi_fallback': 'a region whose analog prompt-nu-fission (the chi-prompt '
                                 'denominator) is 0 takes G0\'s chi-prompt (per replica)',
                 'lambda': 'decay-rate MDGXS of G0: decay-rate / delayed-nu-fission per '
                           'family (no energy filter)'},
        'tallied_structure': {'name': TALLIED, 'edges_ev': list(GROUP_EDGES_EV[TALLIED])},
        'host': ','.join(sorted({r['record']['host'] for r in runs})),
    }
    if build != DEFAULT_BUILD:          # P3b: a p7b2 export gains no key (bytes as in P3a)
        prov_common.update({'build': build, 'build_label': BUILD_LABELS[build]})
    if profile is not None:             # P6a: a default-profile export gains no key
        prov_common['deck_profile'] = profile_record(profile)
    artifacts = []
    variants = {}
    zsets, rsets = {}, {}
    for lkey in pr['layouts']:
        if lkey == 'RZ':           # R4b2a: the Z layout's kept slices, every ring
            trunc, kept = tz, kept_rz
            edges = {'z': _edges_1d('Z', 2, tz['k0'], tz['k1'], profile),
                     'r': np.asarray(RZ_R_EDGES, dtype=float)}
        else:
            trunc = tz if lkey == 'Z' else {k: v for k, v in txz.items() if k != 'regions'}
            kept = kept_z if lkey == 'Z' else kept_xz
            edges = ({'z': _edges_1d('Z', 2, tz['k0'], tz['k1'], profile)} if lkey == 'Z' else
                     {'z': _edges_1d('XZ', 2, txz['iz0'], txz['iz1']),
                      'x': _edges_1d('XZ', 0, txz['ix0'], txz['ix1'])})
        for s in STRUCTURES:
            prov = dict(prov_common)
            prov['condensation'] = (
                {'structure': s, 'from': TALLIED, 'method': 'none (tallied structure)'}
                if s == TALLIED else
                {'structure': s, 'from': TALLIED,
                 'method': 'openmc.mgxs.Library.get_condensed_library: fine reaction rates '
                           'and weighting fluxes summed over the fine groups of each coarse '
                           'group, the coefficient their ratio (D flux-weighted); std in '
                           "quadrature (uncorrelated). scatter and D by D4' (P3a): R_an and "
                           'phi_TL summed over the fine groups before the division, D the '
                           'phi_TL-weighted mean of the fine D'})
            if lkey == 'RZ':       # R4b2a: raw RZ tallies, not an openmc.mgxs library
                prov['condensation'] = dict(prov['condensation'], rz=(
                    'raw RZ tallies (openmc.mgxs refuses a cylindrical mesh): each coefficient '
                    "by openmc.mgxs's formula and condensation with OpenMC tally arithmetic "
                    "(rz_layout_arrays); D the radial D4' with D5's fallback, D_z the axial "
                    "D_J,z of D6"))
                prov['domain'] = {'library': 'RZ', 'mesh': s0['rz']['mesh'], 'layout': 'rz',
                                  'kept_regions_of_mesh': {
                                      'iz': [int(tz['k0']), int(tz['k1'])], 'ir': [0, RZ_NR - 1],
                                      'regions': [int(kept[0]), int(kept[-1])]}}
            else:
                prov['domain'] = {'library': lkey, 'mesh': s0['meshes'][lkey],
                                  'layout': LAYOUT_OF[lkey], 'kept_regions_of_mesh':
                                  [int(kept[0]), int(kept[-1])] if lkey == 'Z'
                                  else {'ix': [txz['ix0'], txz['ix1']],
                                        'iz': [txz['iz0'], txz['iz1']]}}
            prov['truncation'] = _plain(trunc)
            if lkey == 'RZ':
                st, masks = assemble_set(
                    reps, lkey, s, kept, edges, _plain(prov),
                    approximations=pr['rz_approximations'],
                    overrides={k: rz_dirs[s][k] for k in ('D', 'D_std', 'D_z', 'D_z_std')})
            else:
                st, masks = (assemble_set(reps, lkey, s, kept, edges, _plain(prov))
                             if profile is None
                             else assemble_set(reps, lkey, s, kept, edges, _plain(prov),
                                               approximations=pr['approximations']))
            if lkey == 'Z':
                zsets[s] = st
            elif lkey == 'RZ':
                rsets[s] = st
            name = f'surrogate_{LAYOUT_OF[lkey]}_{s.lower()}'
            st.write(out / name)
            from msrnoise import surrogate
            surrogate.read(out / name)                     # E3 (raises on a refusal)
            rt = roundtrip_check(st, out / name)
            artifacts.append({'dir': name, 'layout': LAYOUT_OF[lkey], 'structure': s,
                              'regions': st.n_regions, 'groups': st.groups,
                              'surrogate_sha256': st.sha256, 'E3_read': True, 'E6': rt,
                              'chi_fallback_per_replica': masks,
                              'chi_fallback_regions': int(np.sum(st.chi_fallback))})
            for q, vname in VARIANT_FIELDS:
                m, sd = pool_replicas([r[f'{lkey}/{s}/{q}'][kept] for r in reps],
                                      [r[f'{lkey}/{s}/{q}_std'][kept] for r in reps])
                variants[f'{LAYOUT_OF[lkey]}__{s}__{vname}'] = m
                variants[f'{LAYOUT_OF[lkey]}__{s}__{vname}_std'] = sd
    np.savez(out / VARIANTS, **variants)
    plane_rec = None
    if plane:                       # P4c1: plane/plane.npz (written before the manifest)
        (out / PLANE_DIR).mkdir()
        arrays, plane_rec = (plane_export_arrays(reps, [int(x) for x in seeds], tz['k0'],
                                                 tz['k1'], zsets, profile)
                             if task_of(phase) == TASK else
                             plane_export_arrays(reps, [int(x) for x in seeds], tz['k0'],
                                                 tz['k1'], zsets, profile, task=task_of(phase)))
        np.savez(out / PLANE_DIR / PLANE_FILE, **arrays)
        plane_rec.update({'file': f'{PLANE_DIR}/{PLANE_FILE}',
                          'sha256': P.sha256(out / PLANE_DIR / PLANE_FILE),
                          'tally_ids': s0['plane_moments']['tally_ids']})
    rz_rec = None
    if rz_dirs is not None:         # R4b2a: rz/rz_plane.npz (written before the manifest)
        (out / RZ_DIR).mkdir()
        arrays, rz_rec = rz_export_arrays(reps, [int(x) for x in seeds], tz['k0'], tz['k1'],
                                          rz_dirs, rsets, task=task_of(phase))
        np.savez(out / RZ_DIR / RZ_FILE, **arrays)
        rz_rec.update({'file': f'{RZ_DIR}/{RZ_FILE}',
                       'sha256': P.sha256(out / RZ_DIR / RZ_FILE),
                       'mesh': s0['rz']['mesh'], 'tally_ids': {
                           k: v['rz_id'] for k, v in s0['rz']['tallies'].items()}})
    # CE reference quantities (replica means; replica sd where n >= 2)
    ce = {}
    for k in ('CE/k_combined', 'CE/leakage'):
        ce[k.split('/')[1] + '_per_replica'] = np.stack([r[k] for r in reps])
    for name in ('k_combined', 'leakage'):
        v = ce[name + '_per_replica']
        ce[name] = np.array([v[:, 0].mean(), np.sqrt((v[:, 1] ** 2).sum()) / len(reps)])
        sd = replica_sd([x[0] for x in v])
        ce[name + '_replica_sd'] = np.array([np.nan if sd is None else float(sd)])
    ent = np.stack([r['CE/entropy'] for r in reps])
    ce['entropy_per_batch'] = ent
    ina = int(s0['budget']['inactive'])
    ce['entropy_active_mean'] = ent[:, ina:].mean(axis=1)
    fp, fp_sd = _pool(reps, f'Z/{TALLIED}/fission_production')
    ce['z_fission_production'], ce['z_fission_production_std'] = fp, fp_sd
    ce['z_fission_production_unit_total'] = fp / fp.sum()
    for s in STRUCTURES:
        for q in ('flux', 'axial_current'):
            m, sd = _pool(reps, f'Z/{s}/{q}')
            ce[f'z_{q}__{s}'], ce[f'z_{q}__{s}_std'] = m, sd
    for key in pr['ce_mesh_tallies']:
        for q in ('flux', 'nu_fission'):
            m, sd = _pool(reps, f'CE/{key}_{q}')
            ce[f'{key}_{q}__{TALLIED}'], ce[f'{key}_{q}__{TALLIED}_std'] = m, sd
    ce['z_edges_cm'] = _edges_1d('Z', 2, 0, pr['meshes']['Z'][1][2] - 1, profile)
    np.savez(out / CE_REFERENCE, **ce)
    se = ce_replica_se(reps, ina, profile)
    _require(set(se) - {'n_replicas'} <= set(ce), 'replica se keys are not CE reference keys')
    np.savez(out / CE_REPLICA_SE, **se)
    record = {
        'kind': 'mgxs_surrogate export', 'tool': TOOL, 'task': task_of(phase), 'phase': phase,
        'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'tool_record': _tool_record(),
        'msrnoise': _msrnoise_record(), 'openmc_version': openmc.__version__,
        'openmc_python': P.python_package(), 'export_host': platform.node(),
        'replicas': [{'run_dir': str(r['dir']), 'seed': r['spec']['budget']['seed'],
                      'statepoint': r['statepoint'].name,
                      'statepoint_sha256': r['statepoint_sha256'],
                      'summary_sha256': r['summary_sha256'],
                      'spec_sha256': P.sha256(r['dir'] / SPEC),
                      'run_info_sha256': P.sha256(r['dir'] / B.RUN_INFO),
                      'mgxs_run_sha256': P.sha256(r['dir'] / RUN_RECORD),
                      'host': r['record']['host'],
                      'libopenmc_sha256': r['record']['pins']['got']['libopenmc_sha256'],
                      'openmc_commit_printed': r['record']['pins']['got']['commit_hash_printed'],
                      'meta': m} for r, m in zip(runs, metas)],
        'build_record': {'path': br_check['path'], 'sha256': br_sha},
        'truncation': {'z': tz, 'xz': txz},
        'artifacts': artifacts,
        'estimators': ESTIMATORS,
        'E3': all(a['E3_read'] for a in artifacts),
        'E6': all(a['E6']['pass'] for a in artifacts),
        'ce_reference': {'k_combined': ce['k_combined'].tolist(),
                         'leakage': ce['leakage'].tolist(),
                         'entropy_active_mean': ce['entropy_active_mean'].tolist()},
        'statistics': {
            'replica_standard_errors': {
                'file': CE_REPLICA_SE, 'n_replicas': len(reps),
                'keys': sorted(k for k in se if k != 'n_replicas'),
                'definition': 'sample standard deviation over replicas (ddof 1) / sqrt(n) of '
                              'the per-replica values of the CE reference quantity of the same '
                              'key in ce_reference.npz (k_combined, leakage: the estimate; '
                              'entropy_active_mean: the mean over the active batches; '
                              'z_fission_production_unit_total: each replica normalized to '
                              'its own total); NaN for one replica'},
            'batch_std_limit': 'the _std arrays are OpenMC batch standard deviations '
                               'propagated as uncorrelated: sums over groups '
                               '(fission_production_std, coarse axial_current_std, '
                               'condensed weighting fluxes, the D5 CASMO-2 flux std) '
                               'understate for positively correlated groups; ratios and '
                               'differences of positively correlated tallies overstate; '
                               'condensed coefficients have both'},
        'labels': {'model_fidelity': 'diffusion_surrogate', 'ce_reference':
                   'continuous_energy_monte_carlo', 'static_note':
                   'static agreement with the CE run verifies no frequency response'},
        'written': P.now(),
    }
    if build != DEFAULT_BUILD:          # P3b: a p7b2 export.json gains no key
        record.update({'build': build, 'build_label': BUILD_LABELS[build],
                       'build_record_entries': br_check['entries']})
    if plane_rec is not None:           # P4c1: an export without plane moments gains no key
        record['plane_moments'] = plane_rec
    if rz_rec is not None:              # R4b2a: an msre-c2 or triga-v0 export gains no key
        record['rz'] = rz_rec
    if profile is not None:             # P6a: a default-profile export.json gains no key
        record['deck_profile'] = profile_record(profile)
    _write_json(out / EXPORT_RECORD, record)
    _manifest(out, 'mgxs_surrogate export', {'E3': record['E3'], 'E6': record['E6'],
                                             'artifacts': [a['dir'] for a in artifacts]},
              phase=phase)
    return out / MANIFEST


# ================================================================ check

def _e4a_inputs(rep: dict, lkey: str, s: str, scatter_key: str, flux_key: str) -> dict:
    """E4(a) inputs of one layout and structure: the rates' coefficients and
    weighting fluxes, and one scatter form with its own weighting flux."""
    d = {k: rep[f'{lkey}/{s}/{k}'] for k in ('nu_sigma_f', 'nu_sigma_f_flux', 'sigma_t', 'flux',
                                              'sigma_a', 'sigma_a_flux')}
    d['scatter'] = rep[f'{lkey}/{s}/{scatter_key}']
    d['scatter_flux'] = rep[f'{lkey}/{s}/{flux_key}']
    return d


def _load_replica_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k.replace('__', '/'): z[k] for k in z.files}


def _verify_manifest(d: Path) -> dict:
    """d's manifest.json: every listed file has its sha256 and every other
    file below d is listed. Only d's top-level manifest.json is exempt
    (compared by the path relative to d): a nested manifest.json, e.g. an
    artifact's own, must be listed like any other file."""
    man = json.loads((d / MANIFEST).read_text())
    listed = man['files_sha256']
    missing = sorted(n for n in listed if not (d / n).is_file())
    bad = [n for n, sha in listed.items() if n not in missing and P.sha256(d / n) != sha]
    extra = sorted(rel for rel in (p.relative_to(d).as_posix() for p in d.rglob('*')
                                   if p.is_file())
                   if rel != MANIFEST and rel not in listed)
    _require(not bad and not extra and not missing,
             f'{d}: manifest mismatch (changed {bad}, unlisted {extra}, missing {missing})')
    return man


def e10_check(ed: Path, ex: dict, reps: list, runs: list, sets: dict, profile=None) -> dict:
    """E10 of an export with plane moments (P4c1 G4): e10_identities per
    replica (kept slices of the export's D5); judged: every replica passes.
    Reported beside (not judged): plane/plane.npz against a rebuild from the
    replica arrays and the read 'z' sets (bitwise per array) and the
    unresolved counts."""
    pm = ex['plane_moments']
    tz = ex['truncation']['z']
    k0, k1 = int(tz['k0']), int(tz['k1'])
    per = []
    for rep, r in zip(reps, runs):
        _require('PL/moments_flux' in rep, f'replica {r["spec"]["budget"]["seed"]}: no plane '
                 'moment arrays in an export that records plane_moments')
        per.append(dict(e10_identities(rep, k0, k1), seed=r['spec']['budget']['seed']))
    p = ed / pm['file']
    _require(P.sha256(p) == pm['sha256'], f'{p} differs from export.json')
    zsets = {s: sets[('z', s)] for s in STRUCTURES}
    again, _ = plane_export_arrays(reps, [r['spec']['budget']['seed'] for r in runs], k0, k1,
                                   zsets, profile, task=ex.get('task', TASK))
    with np.load(p, allow_pickle=False) as z:
        stored = {k: z[k] for k in z.files}
    bad = sorted(k for k in set(stored) | set(again) if k not in stored or k not in again
                 or stored[k].dtype != again[k].dtype or stored[k].shape != again[k].shape
                 or stored[k].tobytes() != again[k].tobytes())
    rule = ('I1-I3 relative abs-max per group (pair) over the 80 Z slices <= 1e-10; I4 '
            '|sum L - (L_global - L_ax)| <= 1e-9 L_global; I5 L >= 0 every bin, M00 > 0 '
            'every kept slice and group; per replica')
    if profile is not None and not _is_default(profile):     # P6a: the profile's slice count
        rule = rule.replace('the 80 Z slices',
                            f"the {_prof(profile)['meshes']['Z'][1][2]} Z slices")
    return {'replicas': per, 'tolerances': dict(E10_TOL), 'kept': [k0, k1],
            'rule': rule,
            'reported': {'plane_npz_rebuild_unequal': bad,
                         'plane_npz_rebuild_equal': not bad,
                         'unresolved_counts_per_group': pm['unresolved_counts_per_group'],
                         'note': 'reported, not judged'},
            'pass': all(x['pass'] for x in per)}


def check(export_dir, out_dir, budget=E7P_BUDGET, phase: str = PHASE) -> tuple[Path, bool]:
    """An export (no transport) -> check.json; manifest last. The verdict is
    E1 (P3b: per replica against the pins of the build its mgxs_run.json
    names), E2, E3, E4 (E4(a) on both scatter forms), E6 and E8 (P3a); E5,
    E7, E7' (for budget (n, N, I, A); with E7c for a necluster export) and
    the P3 addendum's R4(a2), R4(b)' and R7' are reported. An export with
    plane moments (P4c1) adds E10 (e10_check) to the verdict; others keep
    their verdict keys. The deck profile (P6a) is export.json's
    'deck_profile' (the default when absent; never from the command line):
    for msre-c2, E2 judges the MSRE pins, E3 counts the 'z' sets only, E4 is
    (a), (c) and (d) (E4 (b) not applicable: no XZ layout), the sets must
    carry the profile's approximations (E6), and 'reported' gains A5 (msre_a5).
    Returns (manifest path, every verdict passes)."""
    from msrnoise import surrogate
    _check_phase(phase)
    budget = tuple(int(x) for x in budget)
    _require(len(budget) == 4, f'budget must be (n, N, I, A), got {budget}')
    ed = Path(export_dir).resolve()
    _verify_manifest(ed)
    out = _fresh_dir(out_dir)
    ex = json.loads((ed / EXPORT_RECORD).read_text())
    reps, runs = [], []
    for r in ex['replicas']:
        reps.append(_load_replica_npz(ed / f'replica_{r["seed"]}.npz'))
        _require(f'Z/{TALLIED}/scatter_openmc_mgxs' in reps[-1],
                 f'{ed}: replica_{r["seed"]}.npz has no D4\' arrays (an export made before '
                 'P3a); export the state points again with this tool')
        d = Path(r['run_dir'])
        for name, key in ((SPEC, 'spec_sha256'), (B.RUN_INFO, 'run_info_sha256'),
                          (RUN_RECORD, 'mgxs_run_sha256')):
            _require(P.sha256(d / name) == r[key], f'{d / name} differs from the export record')
        runs.append({'dir': d, 'spec': json.loads((d / SPEC).read_text()),
                     'record': json.loads((d / RUN_RECORD).read_text()), 'meta': r['meta']})
    # P6a: the profile of the export (export.json), the same in every replica's spec
    pr = spec_profile(ex)
    profile = None if pr['name'] == DEFAULT_DECK else pr['name']
    for r in runs:
        _require(spec_profile(r['spec'])['name'] == pr['name'],
                 f'{r["dir"]}: the spec\'s deck profile is not the export\'s ({pr["name"]})')
    res = {}
    # E1 pins (recorded); the refusals are unit-tested with stubs. P3b: each
    # replica's pins are judged against the pins of the build its
    # mgxs_run.json names (p7b2 when absent); an unknown name, pins that
    # match neither build, or a replica of another build than the export's
    # fail
    ex_build = ex['build'] if 'build' in ex else DEFAULT_BUILD
    e1 = []
    for r in runs:
        b = run_build(r['record'])
        want = BUILDS.get(b) if isinstance(b, str) else None
        got = r['record']['pins']['got']
        e1.append({'seed': r['spec']['budget']['seed'], 'build': b,
                   'pins_pass': r['record']['pins']['pass'], 'got': got,
                   'expected': dict(want) if want is not None else None,
                   'equal_to_build_pins': {k: want is not None and got.get(k) == want[k]
                                           for k in PINS}})
    res['E1'] = {'export_build': ex_build, 'replicas': e1,
                 'rule': 'each replica against the pins of the build its mgxs_run.json names '
                         '(p7b2 when absent); every replica of the export\'s build',
                 'pass': all(x['pins_pass'] is True and all(x['equal_to_build_pins'].values())
                             and x['build'] == ex_build for x in e1)}
    # E2 deck files and the deck settings rule (P6a: the profile's known deck;
    # the TRIGA keys F3_1 kept for the default, the MSRE pins PW4)
    want = KNOWN_DECKS[pr['deck']]
    tag = 'F3_1' if profile is None else 'PW4'
    e2 = []
    for r in runs:
        got = {n: P.sha256(r['dir'] / n) for n in ('geometry.xml', 'materials.xml')}
        e2.append({'run_dir': str(r['dir']), 'sha256': got,
                   f'equal_{tag}': all(got[n] == want[n] for n in got),
                   f'deck_settings_sha256_{tag}':
                       r['spec']['deck_files_sha256'].get('settings.xml') == want['settings.xml']})
    probe = ET.fromstring('<settings><run_mode>eigenvalue</run_mode><seed>1</seed></settings>')
    try:
        deck_settings_check(probe)
        refused = False
    except ValueError:
        refused = True
    res['E2'] = {'replicas': e2, 'seed_deck_refused': refused,
                 'pass': refused and all(x[f'equal_{tag}'] and x[f'deck_settings_sha256_{tag}']
                                         for x in e2)}
    if profile is not None:
        res['E2']['deck'] = pr['deck']
    # E3 every artifact reads; E6 the artifact equals a rebuild from the replica arrays
    e3, e6 = [], []
    sets = {}
    rz_dirs = None
    for a in ex['artifacts']:
        st = surrogate.read(ed / a['dir'])
        sets[(a['layout'], a['structure'])] = st
        e3.append({'dir': a['dir'], 'read': True, 'sha256': st.sha256,
                   'sha256_equal_record': st.sha256 == a['surrogate_sha256']})
        lkey = {'z': 'Z', 'xz': 'XZ', 'rz': 'RZ'}[a['layout']]
        if lkey == 'Z':
            kept = np.arange(ex['truncation']['z']['k0'], ex['truncation']['z']['k1'] + 1)
            edges = {'z': st.z_edges_cm}
        elif lkey == 'RZ':
            kept = rz_kept(ex['truncation']['z']['k0'], ex['truncation']['z']['k1'])
            edges = {'z': st.z_edges_cm, 'r': st.r_edges_cm}
        else:
            kept = np.asarray(ex['truncation']['xz']['regions'])
            edges = {'z': st.z_edges_cm, 'x': st.x_edges_cm}
        if lkey == 'RZ':            # R4b2a: the D5 and D6 values rebuilt from the replicas
            if rz_dirs is None:
                rz_dirs = rz_directions(reps, kept)
            again, _ = assemble_set(
                reps, lkey, a['structure'], kept, edges, surrogate._thaw(st.provenance),
                approximations=pr['rz_approximations'],
                overrides={k: rz_dirs[a['structure']][k] for k in ('D', 'D_std', 'D_z', 'D_z_std')})
        elif profile is None:
            again, _ = assemble_set(reps, lkey, a['structure'], kept, edges,
                                    surrogate._thaw(st.provenance))
        else:
            again, _ = assemble_set(reps, lkey, a['structure'], kept, edges,
                                    surrogate._thaw(st.provenance),
                                    approximations=pr['approximations'])
        x, y = st.arrays(), again.arrays()
        bad = sorted(k for k in set(x) | set(y) if k not in x or k not in y
                     or x[k].dtype != y[k].dtype or x[k].tobytes() != y[k].tobytes())
        e6.append({'dir': a['dir'], 'unequal': bad, 'export_roundtrip': a['E6']['pass'],
                   'pass': not bad and a['E6']['pass']})
        if profile is not None:         # P6a: the set carries the profile's D13 list
            ok = list(st.approximations) == list(
                pr['rz_approximations'] if lkey == 'RZ' else pr['approximations'])
            e6[-1]['approximations_equal_profile'] = ok
            e6[-1]['pass'] = e6[-1]['pass'] and ok
    res['E3'] = {'artifacts': e3, 'pass': all(x['sha256_equal_record'] for x in e3)
                 and len(e3) == len(pr['layouts']) * len(STRUCTURES)}
    res['E6'] = {'artifacts': e6, 'pass': all(x['pass'] for x in e6)}
    # E4 identities, per replica; (a) on both scatter forms, each with its own
    # weighting flux: the record (D4') with the tracklength flux, the
    # openmc.mgxs form with the analog flux (scatter_flux)
    nx, nz = MESHES['XZ'][1][0], MESHES['XZ'][1][2]
    has_xz = 'XZ' in pr['layouts']
    has_rz = 'RZ' in pr['layouts']           # R4b2a: E4(b) Z against RZ, E4(e)
    tol = dict(E4_TOL, e=E4E_TOL) if has_rz else E4_TOL
    e4 = []
    forms = (('a', 'scatter', 'flux'), ('a_openmc_mgxs', 'scatter_openmc_mgxs', 'scatter_flux'))
    for rep, r in zip(reps, runs):
        row = {'seed': r['spec']['budget']['seed'], 'a': {}, 'a_openmc_mgxs': {}, 'b': {},
               'c': {}, 'd': {}}
        for lkey in pr['layouts']:
            for form, sq, sf in forms:
                fine = _e4a_inputs(rep, lkey, TALLIED, sq, sf)
                for s in STRUCTURES[1:]:
                    row[form][f'{lkey}/{s}'] = e4a_condensation(
                        fine, _e4a_inputs(rep, lkey, s, sq, sf), coarse_map(TALLIED, s))
        if has_xz:
            for q in ('flux', 'nu_fission_rate'):
                row['b'][q] = e4b_layouts(rep[f'Z/{TALLIED}/{q}'], rep[f'XZ/{TALLIED}/{q}'],
                                          nx, nz)
        elif has_rz:                    # R4b2a: Z against RZ summed over the rings
            for q in ('flux', 'nu_fission_rate'):
                row['b'][q] = e4b_rz(rep[f'Z/{TALLIED}/{q}'], rep[f'RZ/{TALLIED}/{q}'], RZ_NR)
        else:                           # P6a: recorded, not in the verdict
            row['b'] = E4B_NOT_APPLICABLE
        row['c'] = e4c_global(rep[f'Z/{TALLIED}/nu_fission_rate'],
                              rep[f'G0/{TALLIED}/nu_fission_rate'])
        for s in STRUCTURES:
            for lkey in pr['layouts']:
                row['d'][f'{lkey}/{s}/chi_prompt'] = e4d_spectra(
                    rep[f'{lkey}/{s}/chi_prompt'], rep[f'{lkey}/{s}/chi_denominator'])
            row['d'][f'G0/{s}/chi_prompt'] = e4d_spectra(rep[f'G0/{s}/chi_prompt'][None, :])
            row['d'][f'G0/{s}/chi_delayed'] = e4d_spectra(rep[f'G0/{s}/chi_delayed'])
        row['max'] = {f: max(max(v.values()) for v in row[f].values())
                      for f, _, _ in forms}
        if has_xz or has_rz:
            row['max']['b'] = max(row['b'].values())
        row['max'].update({'c': row['c']['max'], 'd': max(row['d'].values())})
        if has_rz:                      # R4b2a: E4(e) per replica
            row['e'] = e4e_replica(rep, RZ_NR)
            row['max']['e'] = row['e']['max']
        # both E4(a) forms are judged at E4(a)'s tolerance (A6)
        row['pass'] = {k: bool(row['max'][k] <= tol[k.split('_')[0]]) for k in row['max']}
        e4.append(row)
    res['E4'] = {'replicas': e4, 'tolerances': tol,
                 'forms': {'a': 'record scatter (D4\') with flux (tracklength)',
                           'a_openmc_mgxs': 'scatter_openmc_mgxs with scatter_flux (analog)'},
                 'pass': all(all(r['pass'].values()) for r in e4)}
    if has_rz:                      # R4b2a: E4(b) on RZ, E4(e) with its plane part
        tzr0 = ex['truncation']['z']
        with np.load(ed / ex['plane_moments']['file'], allow_pickle=False) as z:
            pl = {k: z[k] for k in z.files}
        ep = e4e_plane(reps, pl, int(tzr0['k0']), int(tzr0['k1']), RZ_NR)
        ep['pass'] = bool(ep['max'] <= E4E_TOL)
        res['E4']['e_plane'] = ep
        res['E4']['b'] = ('Z against the RZ values summed over the rings (z_per_row 1), flux and '
                          'nu-fission rate per slice and group, relative to max|Z| per group')
        res['E4']['e'] = ('per replica: every raw RZ tally summed over the rings against its Z '
                          "tally; D4's arrays of the ring-summed RZ tallies against layout_arrays "
                          'and d4_raw_arrays of the Z library (every structure, key and group); '
                          "export: D_J,z of the ring-summed RZ moments against plane.npz's D_J "
                          '(kept slices, both finite); each relative to max|Z|, non-finite '
                          'entries equal in place and value')
        res['E4']['verdict_parts'] = ['a', 'a_openmc_mgxs', 'b', 'c', 'd', 'e']
        res['E4']['pass'] = res['E4']['pass'] and ep['pass']
    elif not has_xz:
        res['E4']['b'] = E4B_NOT_APPLICABLE
        res['E4']['verdict_parts'] = ['a', 'a_openmc_mgxs', 'c', 'd']
    # E5: B1 (reported; R2 is the gate in P3), kept Z regions, CASMO-8: the
    # record scatter (D4') and the openmc.mgxs form; the record also with the
    # replica-spread se of r
    kept = np.arange(ex['truncation']['z']['k0'], ex['truncation']['z']['k1'] + 1)

    def b1(sq):
        zs, rs, res_r = [], [], []
        for rep in reps:
            p = f'Z/{TALLIED}/'
            r_, se, z = b1_identity(rep[p + 'sigma_a'][kept], rep[p + 'sigma_t'][kept],
                                    rep[p + sq][kept], rep[p + 'sigma_a_std'][kept],
                                    rep[p + 'sigma_t_std'][kept], rep[p + sq + '_std'][kept])
            zs.append(z), res_r.append(r_), rs.append({'max_abs_r_over_sigma_t': float(
                np.max(np.abs(r_) / rep[p + 'sigma_t'][kept]))})
        Z = pooled_z(zs)
        zc = z_crit(int(Z.size))
        return {'m': int(Z.size), 'z_crit': zc, 'max_abs_Z': float(np.max(np.abs(Z))),
                'n_above_z_crit': int(np.sum(np.abs(Z) > zc)), 'per_replica': rs,
                'Z_by_group_max_abs': np.max(np.abs(Z), axis=0).tolist()}, res_r
    e5, res_rec = b1('scatter')
    e5_var, _ = b1('scatter_openmc_mgxs')
    e5.update({'reported': True, 'form': "record scatter (D4')", 'openmc_mgxs': e5_var,
               'replica_spread': b1_replica_spread(res_rec),
               'reading': 'reported only (the gate is R2 in P3)'})
    res['E5'] = e5
    # E7 (the P2 formula) and E7' (split-aware) costs, reported only
    e7 = [dict(e7_cost(r['meta']['particles'], r['meta']['batches'], r['meta']['runtime']),
               seed=r['meta']['seed']) for r in runs]
    res['E7'] = {'replicas': e7, 'reported': True,
                 'within_P2_cap': all(x['pass'] for x in e7),
                 'T3_h_worst': max(x['T3_h'] for x in e7),
                 'note': "the P2 formula, reported only (P3a); E7' is P3's entry check"}
    e7p = [dict(e7_prime_cost(r['meta']['particles'], r['meta']['batches'],
                              r['meta']['inactive'], r['meta']['runtime'], budget),
                seed=r['meta']['seed']) for r in runs]
    worst = [x['T_s'] for x in e7p if x['T_s'] is not None]
    res['E7_prime'] = {
        'replicas': e7p, 'reported': True, 'budget': list(budget), 'cap_s': E7P_CAP_S,
        'T_s_worst': max(worst) if worst else None,
        'within_cap': all(x['within_cap'] for x in e7p) if len(worst) == len(e7p) else None,
        'checkpoint_stop_for_owner': any(x['checkpoint']['stop_for_owner'] for x in e7p)}
    if ex_build == 'necluster':     # P3b: E7c, the cluster reading (reported, not judged)
        e7c = [dict(e7c_reading(x), seed=x['seed']) for x in e7p]
        res['E7_prime']['E7c'] = {
            'replicas': e7c, 'reported': True, 'constants': dict(E7C),
            'cap_s_tnas': E7P_CAP_S,
            'entry_bound_t_rep_s': (E7C['H_s'] - E7C['w_s']) / E7C['f'],
            'entry_holds': (all(x['entry_holds'] for x in e7c)
                            if all(x['entry_holds'] is not None for x in e7c) else None),
            'note': "E7c of the P3 addendum 2 (E7' on cluster rates); P3 judges the entry, "
                    'checkpoint and time stops'}
    e8 = [{'seed': r['spec']['budget']['seed'],
           'peak_rss_bytes': r['record']['peak_rss_children_bytes']} for r in runs]
    res['E8'] = {'replicas': e8, 'limit_bytes': E8_RSS_MAX,
                 'pass': all(x['peak_rss_bytes'] <= E8_RSS_MAX for x in e8)}
    res['E9'] = {'evaluated_by_tool': False,
                 'note': 'git diff of the deck files and tools/tfm_*.py (evidence command)'}
    # the P3 addendum's reported values (the P3 phase judges them)
    tzr = ex['truncation']['z']
    z2 = sets[('z', R7_STRUCTURE)]
    with np.load(ed / VARIANTS, allow_pickle=False) as v:
        var2 = {q + suf: v[f'z__{R7_STRUCTURE}__{q}_openmc_mgxs{suf}']
                for q in ('scatter', 'D') for suf in ('', '_std')}
    fp, _ = _pool(reps, f'Z/{TALLIED}/fission_production')
    zarr = z2.arrays()
    res['reported'] = {
        'note': 'P3 addendum values, reported (not in the verdict); P3 judges R4 and R7',
        'R4a2': reported_truncation_faces(reps, int(tzr['k0']), int(tzr['k1'])),
        'R4b_prime': reported_leakage(reps),
        'R7_prime': reported_precision(zarr, var2, reps, fp / fp.sum(), int(tzr['k0'])),
        'R4a_prime_dropped_flux_fraction': {
            'structure': R7_STRUCTURE,
            'per_group': tzr['dropped_flux_fraction'][R7_STRUCTURE],
            'bound': 1e-3, 'rule': "R4(a)': the dropped flux fraction <= 1e-3 in every "
                                   'CASMO-2 group (judged in P3)'}}
    keys = VERDICT_KEYS
    if 'plane_moments' in ex:       # P4c1: E10 joins the verdict of a plane export only
        keys = VERDICT_KEYS + ('E10',)
        res['E10'] = (e10_check(ed, ex, reps, runs, sets) if profile is None
                      else e10_check(ed, ex, reps, runs, sets, profile))
    if profile is not None:         # P6a: the A5 values (reported, not judged)
        res['reported']['A5'] = msre_a5(ed, ex, sets, res['reported'], profile)
    if has_rz:                      # R4b2a: rz/rz_plane.npz against a rebuild (reported)
        rr = ex['rz']
        p_ = ed / rr['file']
        _require(P.sha256(p_) == rr['sha256'], f'{p_} differs from export.json')
        rsets = {s: sets[('rz', s)] for s in STRUCTURES}
        again, _ = rz_export_arrays(reps, [r['spec']['budget']['seed'] for r in runs],
                                    int(rr['k0']), int(rr['k1']), rz_dirs, rsets,
                                    task=ex.get('task', TASK))
        with np.load(p_, allow_pickle=False) as z:
            stored = {k: z[k] for k in z.files}
        bad = sorted(k for k in set(stored) | set(again) if k not in stored or k not in again
                     or stored[k].dtype != again[k].dtype or stored[k].shape != again[k].shape
                     or stored[k].tobytes() != again[k].tobytes())
        res['reported']['rz_plane'] = {'rebuild_unequal': bad, 'rebuild_equal': not bad,
                                       'mask_counts_per_group': rr['mask_counts_per_group'],
                                       'note': 'reported, not judged'}
    verdict = {k: res[k]['pass'] for k in keys}
    rule = ('E1, E2, E3, E4 (E4(a) on both scatter forms), E6, E8 (card P3a); '
            "E5, E7, E7' and the P3 addendum values reported")
    if 'E10' in keys:
        rule += '; E10 the plane-moment tally identities I1-I5 (card P4c1 G4)'
    if has_rz:                      # R4b2a
        rule += (f'; deck profile {profile}: E3 and E6 on the z and rz sets, E4 is (a) and (d) on Z '
                 'and RZ, (b) Z against RZ summed over the rings, (c), and (e) the raw RZ '
                 'arithmetic against the Z library and plane.npz (1e-10); A5 reported')
    elif profile is not None:       # P6a
        rule += (f'; deck profile {profile}: E4 is (a), (c) and (d) (E4 (b) not applicable, no '
                 'XZ layout); A5 reported')
    rec = {'kind': 'mgxs_surrogate check', 'tool': TOOL, 'task': task_of(phase), 'phase': phase,
           'tool_record': _tool_record(), 'msrnoise': _msrnoise_record(),
           'export_dir': str(ed), 'export_manifest_sha256': P.sha256(ed / MANIFEST),
           'host': platform.node(), 'results': res, 'verdicts': verdict,
           'verdict_rule': rule,
           'pass': all(verdict.values()), 'written': P.now()}
    if profile is not None:         # P6a: a default-profile check.json gains no key
        rec['deck_profile'] = profile_record(profile)
    _write_json(out / CHECK_RECORD, rec)
    _manifest(out, 'mgxs_surrogate check', {'verdicts': verdict, 'pass': rec['pass']},
              phase=phase)
    return out / MANIFEST, rec['pass']


TOOL_SHA256 = P.sha256(__file__)


# ================================================================ CLI

class _Parser(argparse.ArgumentParser):
    """argparse.ArgumentParser whose error message goes through scrub (a
    necluster run, REV-e4c75fe-01; None: unchanged); its subparsers get the
    same scrub."""

    def __init__(self, *args, scrub=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._scrub = scrub

    def error(self, message):
        super().error(message if self._scrub is None else self._scrub(message))


def _necluster_run_argv(argv) -> bool:
    """True for `run ... --build necluster` (or --build=necluster)."""
    return argv[:1] == ['run'] and ('--build=necluster' in argv or any(
        a == '--build' and b == 'necluster' for a, b in zip(argv, argv[1:])))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    base = _run_scrub() if _necluster_run_argv(argv) else None
    p = _Parser(
        prog='mgxs_surrogate', scrub=base,
        description='openmc.mgxs import of a CE OpenMC run into labeled diffusion-surrogate '
        "artifacts (card TASK-20261015-01 P2, amended by P3a: the D4' estimators, E7' and the "
        'check verdict; by P3b: the named builds; by P4c1: generate --plane-moments, '
        'plane/plane.npz and E10; and by P6a: generate --deck msre-c2, the MSRE c2 deck '
        'profile, read back from the spec by export and check): generate, run, export, check. '
        'Two run '
        'routes: --build p7b2 (the default: the P7b2 build of record and its build record, on '
        'tnas behind the F4.2 preflight) and --build necluster (the necluster worker build and '
        'the cluster build record, on a cluster worker behind the cluster preflight). Outputs '
        'are append-only. Exit 0 success; check exits 1 when a verdict item (E1, E2, E3, E4, '
        'E6, E8, and E10 for an export with plane moments) fails (check.json written); any '
        'other failure (invalid input, a refusal, a failed run or pin, the preflight not '
        'clear) exits 2.')
    sub = p.add_subparsers(dest='cmd', required=True,
                           parser_class=lambda **kw: _Parser(scrub=base, **kw))
    g = sub.add_parser('generate', help='write an eigenvalue run directory + mgxs_spec.json')
    g.add_argument('--deck-dir', required=True, help='deck with geometry/materials/settings.xml '
                   '(read only)')
    g.add_argument('--out-dir', required=True, help='fresh run directory')
    g.add_argument('--seed', type=int, required=True)
    g.add_argument('--particles', type=int, required=True)
    g.add_argument('--batches', type=int, required=True)
    g.add_argument('--inactive', type=int, required=True)
    g.add_argument('--plane-moments', action='store_true', default=False,
                   help='append the plane-moment tally set (card P4c addendum: the Z-slice '
                        "angular moments 'flux' and 'total' to spherical-harmonics order 2, the "
                        'P1 nu-scatter moment and the radial leakage through the r = 90 cm '
                        'vacuum cylinder on the new LZ mesh, id 16) after the P3 tallies; '
                        'settings.xml is unchanged; export then writes plane/plane.npz and '
                        'check adds E10 (default off: P3\'s inputs byte for byte)')
    g.add_argument('--deck', default=DEFAULT_DECK, choices=DECKS,
                   help='the deck profile (card P6a): triga-v0 (default; the TRIGA v0 deck, '
                        "today's inputs byte for byte; a deck holding a file of another "
                        'profile\'s pinned deck is refused) or msre-c2 (reactors/MSRE-OpenMC_c2/, '
                        'its three files pinned by sha256; requires --plane-moments; Z: 192 '
                        'slices of 1.984375 cm between the axial vacuum planes -89.814 and '
                        '291.18600000000004 cm, LZ 1 cm wider than the r = 156.21 cm vacuum '
                        'cylinder, surface 11; libraries Z, G0 and M, no XZ, A or R1; the MSRE '
                        'entropy mesh) or msre-c3 (reactors/MSRE-OpenMC_c3/, pinned; msre-c2\'s '
                        'tables plus the cylindrical RZ mesh id 17, 18 rings x the 192 Z slices, '
                        'and its raw RZ tallies; export adds the three \'rz\' sets and '
                        'rz/rz_plane.npz, check E4(b) and E4(e); card TASK-20261201-01 R4b2a). '
                        'export and check read the profile from the spec, never from the command '
                        'line')
    r = sub.add_parser('run', help='pins and preflight of the named build, tools/tfm_b.py run '
                       '-> mgxs_run.json', description=RUN_DESCRIPTION)
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='the executable of the named build '
                   'by its full path')
    r.add_argument('--cross-sections', help='cross_sections.xml (default '
                   '$OPENMC_CROSS_SECTIONS); its sha256 is pinned')
    r.add_argument('--build-record', required=True, help='the build record of the named build '
                   '(sha256 pinned): the P7b2 build record (p7b2) or the cluster build record '
                   '(necluster)')
    r.add_argument('--threads', default=RUN_THREADS, help='required OMP_NUM_THREADS (default '
                   f'{RUN_THREADS})')
    r.add_argument('--host-label', help='--build necluster: the worker label recorded as host '
                   '(e.g. "necluster worker 2"; the host name is never recorded)')
    r.add_argument('--host-probe', help='--build necluster: the env-probe record of this worker '
                   "(scripts/necluster_env_probe.py; its sha256 recorded, its 'host' checked "
                   'against this host: host_match)')
    r.add_argument('--site-config-sha256', help='--build necluster: sha256 of the site config '
                   'whose worker list the label indexes')
    r.add_argument('--job-dir', help='--build necluster: the job (dispatch) directory the '
                   'records give paths relative to (default: the run directory\'s parent)')
    r.add_argument('--preflight-wait-s', type=float, default=PREFLIGHT['wait_s'],
                   help='wait at most this long for the preflight of the named build (p7b2: '
                        'no Runner.Worker, 1-minute load < 2, no openmc process; necluster: '
                        '1-minute load <= 32, no openmc, opensn, mpirun, make or cc1plus '
                        f"process of the running user; polls every 15 s; default "
                        f"{PREFLIGHT['wait_s']:g})")
    e = sub.add_parser('export', help='state points -> surrogate artifacts, CE reference, '
                       'export.json, manifest.json')
    e.add_argument('--run-dir', nargs='+', required=True, help='finished run directories '
                   '(one per replica)')
    e.add_argument('--out-dir', required=True)
    e.add_argument('--build-record', required=True, help='the build record of the named build '
                   '(sha256 pinned): the P7b2 build record (p7b2) or the cluster build record '
                   '(necluster)')
    c = sub.add_parser('check', help="the verdict E1 (each replica against the pins of the "
                       "build its run record names), E2, E3, E4, E6, E8 of an export, and E10 "
                       "(the plane-moment tally identities) for an export with plane moments; "
                       "E5, E7, E7' (with E7c for a necluster export) and the P3 addendum values "
                       'reported -> check.json (exit 1 when a verdict item fails)')
    c.add_argument('--export-dir', required=True)
    c.add_argument('--out-dir', required=True)
    c.add_argument('--budget', default=','.join(str(x) for x in E7P_BUDGET),
                   help="E7' budget n,N,I,A: replicas, particles, inactive and active batches "
                        f"(default {','.join(str(x) for x in E7P_BUDGET)}, B0 of the P3 addendum)")
    for sp in (r, e):
        sp.add_argument('--build', default=DEFAULT_BUILD, choices=tuple(BUILDS),
                        help=f'the named build (default {DEFAULT_BUILD}, also when absent): '
                             'p7b2 = the P7b2 build of record on tnas; necluster = the '
                             'necluster worker build (never selected by fallback)')
    for sp in (g, r, e, c):
        sp.add_argument('--phase', default=PHASE, choices=PHASES,
                        help=f'the phase recorded in the records and manifests (default {PHASE})')
    args = p.parse_args(argv)
    scrub = None                  # necluster run: the console output scrubbed too
    if args.cmd == 'run' and args.build == 'necluster':
        scrub = _run_scrub(args.run_dir, args.openmc_binary, args.cross_sections, args.job_dir)
    code = 0
    try:
        if args.cmd == 'generate':
            out = generate(args.deck_dir, args.out_dir, args.seed, args.particles,
                           args.batches, args.inactive, phase=args.phase,
                           plane_moments=args.plane_moments, deck=args.deck)
        elif args.cmd == 'run':
            out = run(args.run_dir, args.openmc_binary, args.cross_sections, args.build_record,
                      args.threads, args.preflight_wait_s, phase=args.phase, build=args.build,
                      host_label=args.host_label, host_probe=args.host_probe,
                      site_config_sha256=args.site_config_sha256, job_dir=args.job_dir)
        elif args.cmd == 'export':
            out = export(args.run_dir, args.out_dir, args.build_record, phase=args.phase,
                         build=args.build)
        else:
            out, ok = check(args.export_dir, args.out_dir, budget=parse_budget(args.budget),
                            phase=args.phase)
            code = 0 if ok else 1
    except Exception as exc:  # any invalid execution exits 2
        msg = f'mgxs_surrogate failed: {type(exc).__name__}: {exc}'
        print(msg if scrub is None else scrub(msg), file=sys.stderr)
        return 2
    except BaseException as exc:  # necluster: an interrupted run, no traceback; exit 2
        if scrub is None:
            raise
        print(scrub(f'mgxs_surrogate failed: {type(exc).__name__}: {exc}'), file=sys.stderr)
        return 2
    msg = f'wrote {out}'
    print(msg if scrub is None else scrub(msg))
    return code


if __name__ == '__main__':
    sys.exit(main())
