"""TFM-C P6: the OpenMC multigroup (MG) verification campaign -- an MG
library derived from an msrnoise material YAML, run generation, the OpenMC
run with provenance, the eigenvalue statepoint export, and the fixed-source
time-binned kernel run started from an eigenvalue bank at t = 0.

Subcommands:
  mg-generate      campaign deck (MG library from the msrnoise material YAML,
                   geometry.xml, materials.xml, mg_model.json) plus one
                   eigenvalue run directory per replica seed (settings.xml,
                   tallies.xml, tfm_c_mg_spec.json written last)
  mg-run           run an OpenMC executable (full path) in a prepared run
                   directory (cwd): stdout+stderr -> run_stdout.log, record ->
                   run_info.json (binary + libopenmc sha256, printed commit,
                   host, CPU, threads, wall time, histories/s, code snapshot)
  mg-export        eigenvalue statepoint -> tfm_c_mg_matrices.npz/.h5 +
                   manifest.json (written last)
  mg-fixed-source  generate: fixed-source run directory whose source is the
                   final source bank of an eigenvalue export at t = 0
                   (create_fission_neutrons false);
                   export: its [MeshBorn, Mesh, Time] kernel on one mesh ->
                   tfm_c_mg_fixed_source_kernel.npz + manifest.json
  mg-gates         (P6b) score the preregistered V7 or V8 gates of one
                   campaign's exports, no transport: gates.json,
                   gates_arrays.npz, manifest.json (written last); exit 0
                   every gate passes, 1 a gate fails, 2 invalid execution;
                   an identity that does not hold exits 2 (REV-73dcc18-01)
  fixed-source     (P7) the continuous-energy (CE) TRIGA time-binned kernel on
                   the TFM-B meshes R1 (and A): generate (source.h5 = the
                   union of the final banks of TFM-B P3 eigenvalue exports at
                   t = 0, the P2 fixed-source tallies and time edges), run
                   (refused unless the build and cross-section library are the
                   exports'), export (one mesh -> tfm_c_ce_fixed_source_kernel.npz
                   + manifest.json: containment, (n,xn) secondaries, the
                   eigenvalue-vs-fixed-source moment consistency z, the
                   no-kernel share per source export) and coverage (the
                   coverage preflight that sets the histories). P7b4 D1:
                   generate takes --birth-inheritance on|off (required) and
                   --build-record (the P7b2 build record, sha256 pinned) and
                   writes a version-2 spec: the opt-in line
                   <secondary_birth_inheritance> in settings.xml (one-element
                   rule) and the build of record (executable, libopenmc,
                   printed commit), which run checks by hashing what it
                   executes; export refuses a statepoint whose attribute
                   secondary_birth_inheritance is absent or not the flag and
                   writes a version-2 kernel (build_record, the opt-in)
  neutrality       (P7b4 D3) generate (the clean-base or born inputs copied
                   byte for byte, + the opt-in line; none = the P3 build),
                   run (pre-run check, tools/tfm_b.py run, post-run and
                   attribute checks), n0 (the N0 host control) and manifest
                   (the D3 neutrality manifest: N0 and the N1 criteria)
  eigen-rerun      (P7b4 D2) generate (the unchanged tools/tfm_b_p3.py
                   generate, the inputs check, the opt-in line, the spec
                   rewrite), run (pre-run check, tfm_b_p3.py run, checks),
                   export (copy-back check, tfm_b_p3.py export, the record)
  compare-exports  (P7b4 X0) every npz/h5 array of two TFM-B exports,
                   bitwise and class E -> x0.json
  classify         (P7b4 N2) R-BANK and the preregistered array
                   classification of the opt-in off/on reruns
  convention       (P7b4 N3, D4) the (d) measurement, the 0.1-se rerun rule
                   and its verdict ("P3/P5 stand" or "rerun")
  build-link       (P7b4 D5) the build-link record, verified by
                   msrnoise.tfm.validate.load_build_link
  eigen-replica    (TASK-20261121-03 P1a, item 3) generate (seeds 1-20, the default
                   budget, tools/tfm_b_p3.py generate with --tally-set p3|p3bt and
                   --source-points; the inputs check against the reprov seed-1 inputs plus
                   the recorded seed, source-point and p3bt-tally diffs only; the opt-in
                   line), run (the site layer: --site tnas|necluster, --worker-index,
                   --env-record (class c01), --site-config-sha256, the pre-run check, load
                   <= 32.0 and no openmc process, the cap gate --cap-s; optional
                   --export-dir: the export on the worker after the run), export
  fixed-source     (P1a, item 4) generate also takes --source-exports (final banks by
                   sha256), --born prompt (delayed_group 0 sites; kept/dropped recorded)
                   and --source-points FILE=SHA256...; run takes the site layer (--site)
  eg-control       (P1a, item 5) generate|run|export: one eigenvalue batch, no inactive
                   batch, no IFP, from a fixed-source run's source.h5, [MeshBorn, Mesh,
                   LifetimeMoment(2)] on A and R1 and the global LifetimeMoment tally
  offset-report    (P1a, item 6) the P4 statistics O, M, P, D3 and Q-build, the
                   decomposition of paper H's fixed_source_offset.py and the reading word
                   R-A..R-D -> offset_report.json (exit 0 written, 2 invalid)
  The new run subcommands exit 3 when a run is not started (cap gate or preflight).
  TASK-20261121-03 P1d (card A1): eigen-replica generate --budget default|h-1e5|h-5e4|
                   h-2.5e4|h-pilot-1e5|h-pilot-2.5e4 (seeds per budget and tally set,
                   replica_seed_rule) and --tally-set ms|ms-r3blind (the mesh series, budgets
                   h-* only); fixed-source generate --subset-sites N --from-source-points
                   FILE=SHA256... --subset-seed S (N sites per file without replacement, born
                   types kept); offset-report config keys fp and groups[].fsm (the FP arm,
                   B95 and the word W1-W6); mg-reference --gates-dir --campaign-dir --out-dir
                   (the V8 kernel against the continuous transport and diffusion responses
                   per decade band -> mg_reference.json; exit 0 written, 2 invalid)
  TASK-20261127-01 P1: eigen-replica generate --budget h-1e5-60, h-1e5 extended to 60 runs
                   of record (h-1e5's values; p3/p3bt seeds 21-60, seeds 1-20 stay under
                   h-1e5; the mesh series ms, ms-r3blind refused; production as h-1e5;
                   record key extended_set {task, extends, seeds})
  TASK-20261121-03 P1t3: --build tacc (TACC_BUILD, the P1t2 build of record) for
                   eigen-replica, fixed-source and eg-control generate; the run site --site
                   tacc --node-index K --env-record PATH (class tacc-bergamo) --site-config-
                   sha256 H --job-preflight FILE --job-preflight-sha256 H (inside a
                   scripts/tacc_node_runner.py chunk run with --empty-node: the job preflight
                   replaces the polls, exit 3 when it is not clear; no cap gate; P1t4b, owner
                   2026-11-22: records keep their real paths and hosts on the node;
                   TASK-20261126-02: scripts/tacc_site.py fetch copies them by plain rsync, no
                   scrub or leak scan, and what is derived from them passes tacc_leakscan.py
                   before commit or sending)

  TASK-20261207-02 E3 (opt-in, defaults byte-identical): two energy groups (three
                   mg_library.group_edges_eV and a two-group material; material_overrides
                   {u: 0.0} takes a flowing material's cross sections at u = 0) for
                   mg-generate, mg-run, mg-export and mg-fixed-source; mg-fixed-source
                   generate --inject-group g --campaign-dir ROOT (an injection run: source
                   uniform in the box, isotropic, an energy inside group g, the config's
                   injection section) and export of such a run (tfm_c_mg_injection.npz);
                   mg-inject-assemble (one injection export per group -> the
                   msrnoise.tfm.energy.InjectionColumns arrays,
                   tfm_c_mg_injection_columns.npz); mg-gates on a campaign 'E3' config scores
                   E3-M2..E3-M6 against the exact two-group infinite medium (see the E3
                   sections below)

The MG library (one energy group; two groups only as the E3 opt-in) is derived
from a validated msrnoise material set (msrnoise.config.validate
'material_set'), and its file sha256 and msrnoise config hash are recorded:
  Sigma_t = 1/(3 D), Sigma_a = sigma_a, isotropic P0 scattering Sigma_s =
  Sigma_t - Sigma_a, prompt-nu-fission (1 - sum_i beta_i) nu_sigma_f and
  delayed-nu-fission beta_i nu_sigma_f per family i (the split by beta; no
  'beta' dataset), chi = 1 for prompt and every family, decay-rate lambda_i,
  inverse-velocity 1/v. Units: cm, 1/cm, s/cm, 1/s. No fission or
  kappa-fission data: the campaign tallies need none.

Tallies (the TFM-B P2/P3 set with C delayed families, OpenMC filter order,
first filter slowest; every mesh M of the campaign gets the full set):
  M_nu_mom   [MeshBorn, Mesh, LifetimeMoment(2)] x [nu-fission, prompt-nu-fission]
  M_del_mom  [MeshBorn, Mesh, DelayedGroup(1..C), LifetimeMoment(2)] x delayed-nu-fission
  M_nu_tl    [MeshBorn, Mesh] x nu-fission (track length)
  M_abs      [MeshBorn, Mesh] x absorption (track length)
  M_inv      [Mesh] x inverse-velocity (track length)
  M_bt_nu    [DelayedGroupBorn(0..C), MeshBorn, Mesh] x [nu-fission, prompt-nu-fission]
  M_bt_del   [DelayedGroupBorn(0..C), MeshBorn, Mesh, DelayedGroup(1..C)] x delayed-nu-fission
  M_bt_abs   [DelayedGroupBorn(0..C), MeshBorn, Mesh, LifetimeMoment(2)] x absorption
  decay      [DelayedGroup(1..C)] x [delayed-nu-fission, decay-rate] (track length)
Collision estimator unless stated. IFP is not tallied: OpenMC MG transport
never records IFP lineage (physics_mg.cpp create_fission_sites does not call
ifp(), and score_general_mg has no IFP score), so the scores would be zero
(the preflight probe records it). The fixed-source run tallies, per mesh,
[MeshBorn, Mesh, Time(edges A)] and [MeshBorn, Mesh, LifetimeMoment(2)] x
nu-fission, and globally [Time(edges B)], [LifetimeMoment(2)] and
[Time(edges B), LifetimeMoment(2)] x nu-fission (collision).

Conventions (shared with tools/tfm_b.py and docs/TFM_NORMALIZATION_ORIENTATION.md):
  * flat RegularMesh index d = ix + nx*(iy + ny*iz) (x fastest, 0-based);
  * exported matrices (moment, dest, born[, family]); born-type arrays put
    born_type first (0 = prompt-born, 1..C = born from delayed family i);
  * per TOTAL source neutron, joint over birth bins: M[d, b] = s_b G[d, b];
  * harmonic convention exp(+i omega t).
The arrays of mesh M carry the npz key prefix 'M_' (e.g. X20_nu_fission_mom_mean).

Paths in the MG records (mg-generate, mg-run, mg-export, mg-fixed-source
generate|export, mg-gates) take the form of the argument they derive from
(TASK-20261204-02 I2-fx): an absolute argument records absolute paths, as
before; a relative argument records paths relative to the working directory,
so a campaign tree moved or copied whole keeps its records valid (run the
commands from the tree's anchor, the directory the paths are relative to, and
msrnoise.tfm verifies the provenance chain too). Fields copied from an earlier
record keep that record's form. A recorded path is only a locator: where
mg-fixed-source generate reads the eigenvalue export's statepoint, deck and
spec, it takes the first copy whose sha256 pin matches at the recorded path or,
for a moved tree, below the export and its ancestors by the trailing parts of
the recorded path. The develop binary is called by its full
path; the build is recorded by libopenmc sha256 plus the printed commit.
Outputs are append-only (existing outputs are refused); specs, run records
and manifests are written last and atomically. Any failure exits with code 2
(mg-gates: a failed gate exits 1).

P6b gates (mg-gates; card TASK-20261002-02 P6 V7/V8, the P4 rules, owner
decisions 2026-10-05), from the exports with msrnoise.tfm (no openmc):
  V7  beta_hat (track length, O2) and lambda_hat to 1e-12; k_TFM, T_hat,
      R_hat, Lambda_TFM, beta_eff by the MC-vs-exact Sidak t over 5; K(omega)
      on B1 (closure B, production) against g_uniform_1g x Sigma_a by the
      Hotelling band rule; reported: B4 with the series kernel-form term, the
      fixed-source binned F against 1/(1 + sT), IFP (not run in MG).
  V8  element moments M0..M2 against the transport series (O1: replica se,
      at most 1 % above |z| 4.81, none above 12.4); K(omega) of the nu mode on
      [0, 10] cm (births on the ten 10-cm regions, X20 and X50) against the
      series TFM with the same kernel; informativeness (transport -
      diffusion > 5 se); the series tail. TFM - FV against the predicted
      (transport - diffusion) + mesh + kernel-form + FV dx^2 terms is
      recorded as an IDENTITY of the series gate, not a gate (the prediction
      telescopes to TFM_2m - FV; owner decision 2026-10-06, REV-1c8c250-01),
      with the FV evidence beside it (the FV dx^2 term per mesh and its
      X20 -> X50 ratio against (h20/h50)^2 = 6.25).
  Field gates: Hotelling T2 on (Re, Im), own shapes, R = 10, the 13 gate
  omegas, one family per gate (13 x m points) with the Holm-Sidak step-down
  (msrnoise.tfm.compare), gate-level false-fail 1 %.
"""
from __future__ import annotations

import argparse
import contextlib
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
import tfm_b as B  # noqa: E402  (generic statepoint/layout helpers, unchanged)
import tfm_provenance as P  # noqa: E402  (shared provenance / I/O helpers)

PHASE = 'TFM-C P6'
TASK = 'TASK-20261002-02'
ARTIFACT_SCHEMA_VERSION = 1
KIND_EIGEN = 'mg eigenvalue export'
KIND_FS = 'mg fixed-source kernel'
SPEC, RUN_INFO, RUN_LOG = 'tfm_c_mg_spec.json', 'run_info.json', 'run_stdout.log'
NPZ, H5, MANIFEST = 'tfm_c_mg_matrices.npz', 'tfm_c_mg_matrices.h5', 'manifest.json'
FS_NPZ = 'tfm_c_mg_fixed_source_kernel.npz'
MGXS, MODEL = 'mgxs.h5', 'mg_model.json'
DECK_FILES = ('geometry.xml', 'materials.xml', MGXS, MODEL)
RUN_INPUTS = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', MGXS)
CAMPAIGN = 'campaign.json'
MOMENT_ORDER = B.MOMENT_ORDER
N_MOMENTS = B.N_MOMENTS
FLAT_INDEX = B.FLAT_INDEX
MESH_KEY_RE = re.compile(r'^[A-Z][A-Z0-9]{0,7}$')
TFM_B_MESH_NAMES = ('A', 'R1', 'R2')    # reserved: TFM-B key/prefix semantics
LM_FILTER_ID, DG_FILTER_ID, DGB_FILTER_ID = 4, 3, 7
TIME_A_FILTER_ID, TIME_B_FILTER_ID = 5, 6
DECAY_TALLY_ID = 9
FS_GLOBAL_TALLY_IDS = {'fs_time_glob': 33, 'fs_mom_glob': 34, 'fs_time_mom': 35}
NORMALIZATION = B.NORMALIZATION     # same semantics as TFM-B (per total source neutron)
FS_NORMALIZATION = ('per source particle of the fixed-source run (t = 0 sites of a converged '
                    'eigenvalue bank, total weight = the bank weight): M[d, b] = s_b G[d, b] '
                    'as in eigenvalue mode')
FS_LAYOUT = {
    'A': ('(dest, born, time bin of edges_A_s): nu-fission per source neutron produced in time '
          'bin [t_j, t_j+1) after birth (t = 0 source)'),
    'M': '(moment, dest, born) LifetimeMoment n = 0..2',
    'hist_B': '(time bin of edges_B_s,) global',
    'time_bin_moments_B': '(moment, time bin of edges_B_s)',
}
FS_CONVENTION = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
ORIENTATION = {
    'prefix': "arrays of mesh M carry the npz key prefix 'M_'",
    'moment_matrices': '(moment n = 0..2, dest, born); n = LifetimeMoment bin tau^n',
    'delayed_moment': '(moment, dest, born, family 1..C -> axis 0..C-1)',
    'matrices': '(dest, born)',
    'flat_vectors': "(dest,) on the matrices' dest axis",
    'born_type': '0 = prompt-born, 1..C = born from delayed family i',
    'born_type_arrays': {'bt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_prompt_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_delayed_nu_fission': ['born_type', 'dest', 'born', 'family'],
                         'bt_absorption_mom': ['born_type', 'moment', 'dest', 'born'],
                         'bt_birth_fraction': ['born_type', 'dest'],
                         'bt_transfer_nu_fission': ['born_type', 'dest', 'born'],
                         'bt_column_status': ['born_type', 'born'],
                         'bt_column_rel_error': ['born_type', 'born']},
    'global_vectors': '(family,): delayed_nu_fission_global, decay_rate, decay_constant_per_s',
    'openmc_flat_layout': ('first filter slowest, e.g. ((t*n + b)*n + d)*C + f for '
                           '[DelayedGroupBorn, MeshBorn, Mesh, DelayedGroup]'),
}
UNITS = {
    'M_n': 'base score x s^n (n = 0, 1, 2) per source neutron',
    'bt_*': 'per total source neutron (base score units)',
    'bt_absorption_mom': 'absorptions x s^m per source neutron',
    'bt_birth_fraction': 'fraction of all births (sum over type and dest = 1)',
    'bt_transfer_nu_fission': 'neutrons produced in dest per type-t birth in born',
    'decay-rate': '1/s per source neutron',
    'inverse-velocity': 's per source neutron',
    'mesh coordinates': 'cm',
}
SCORE_SEMANTICS = dict(B.SCORE_SEMANTICS, **{
    'DelayedGroupBorn': 'bin t = birth delayed group of the scoring particle: 0 = born prompt, '
                        't = 1..C = emitted by a precursor of family t; constant along a history',
    'MG transport': 'one-group multigroup mode: Particle::speed() = 1/inverse-velocity of the '
                    'MG library, so time and lifetime advance by distance x inverse-velocity',
})
STATUS_CODES = {0: 'none (no births, no tallied production)',
                1: 'sampled (births s > 0 and tallied production > 0)',
                2: 'empty (births s > 0 but no tallied production)',
                3: 'dropped (tallied production but s = 0)'}
IFP_NOTE = ('not tallied: OpenMC MG transport records no IFP lineage (physics_mg.cpp '
            'create_fission_sites never calls ifp(); score_general_mg has no IFP score), so IFP '
            'scores would be zero; see the preflight IFP probe')

TOOL_SHA256 = None   # set at the bottom: sha256 of this file as imported (the code that ran)


# ------------------------------------------------------------------ helpers

def _dumps(obj) -> str:
    return B._dumps(obj)


def _tool_record() -> dict:
    return {'path': str(Path(__file__).resolve()), 'sha256_at_import': TOOL_SHA256,
            'tfm_b': B._tool_record(),
            'tfm_provenance': {'path': str(_TOOLS / 'tfm_provenance.py'),
                               'sha256': P.sha256(_TOOLS / 'tfm_provenance.py')}}


def code_snapshot() -> dict:
    """sha256 of the code this tool runs with: tools/*.py next to it, and the
    msrnoise package and the TFM configs of the same tree (when present). Binds
    a run made from a copied snapshot to a git state later."""
    root = _TOOLS.parent
    files = {}
    for pattern in ('tools/*.py', 'src/msrnoise/**/*.py', 'src/msrnoise/schemas/*.json',
                    'configs/tfm/*.yaml', 'configs/materials/*.yaml'):
        for p in sorted(root.glob(pattern)):
            if p.is_file() and '__pycache__' not in p.parts:
                files[p.relative_to(root).as_posix()] = P.sha256(p)
    try:
        import msrnoise
        msr = str(Path(msrnoise.__file__).resolve())
    except ImportError:
        msr = None
    repo = P.exporter_identity(__file__)
    # a snapshot copied below another checkout (e.g. <repo>/00runs/...) sees
    # that checkout's HEAD; it identifies the code only if it tracks this file
    tracked = (repo.get('repo') is not None and P.git_returncode(
        _TOOLS, 'ls-files', '--error-unmatch', Path(__file__).name) == 0)
    return {'root': str(root), 'files': files, 'msrnoise_imported_from': msr,
            'repo': repo, 'repo_tracks_this_tool': tracked,
            'identity': 'the sha256 of the files above; repo_head identifies the code only '
                        'when repo_tracks_this_tool is true (and repo_dirty is false)'}


def host_record() -> dict:
    cpu = None
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    try:
        load = list(os.getloadavg())
    except OSError:
        load = None
    return {'hostname': platform.node(), 'cpu_model': cpu, 'cpu_count': os.cpu_count(),
            'platform': platform.platform(), 'loadavg': load,
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'OPENBLAS_NUM_THREADS': os.environ.get('OPENBLAS_NUM_THREADS'),
            'MKL_NUM_THREADS': os.environ.get('MKL_NUM_THREADS')}


def _require(cond, msg):
    if not cond:
        raise ValueError(msg)


# TASK-20261204-02 I2-fx (owner 2026-12-04, "fix it so relative paths work as well"): the MG
# records take the path form of the argument a path derives from, and a recorded path read back
# is a locator only, its sha256 pin decides (module docstring).

def _rec_path(given, path) -> str:
    """The recorded form of ``path`` (absolute), which derives from the command argument
    ``given``: an absolute argument records ``str(path)`` unchanged; a relative one records
    ``path`` relative to the working directory (``os.path.relpath``)."""
    if Path(given).is_absolute():
        return str(path)
    return os.path.relpath(Path(path).absolute(), os.getcwd())


def _locate(recorded, base: Path, matches, msg: str) -> Path:
    """The file or directory a record names by ``recorded``, judged by ``matches(path)`` (its
    sha256 pin). Candidates, in order: the recorded path (a relative one against the working
    directory, then against ``base`` and its ancestors); then, for a tree moved or copied
    whole, every trailing part of the recorded path (longest first, none holding '..') below
    ``base`` and its ancestors. Returns the first candidate that exists and matches; raises
    ValueError(msg ...) when none does."""
    rec = Path(recorded)
    base = Path(base).absolute()
    anc = (base, *base.parents)
    cands = [rec] if rec.is_absolute() else [Path.cwd() / rec, *(a / rec for a in anc)]
    parts = rec.parts[1:] if rec.is_absolute() else rec.parts
    for k in range(0 if rec.is_absolute() else 1, len(parts)):
        tail = Path(*parts[k:])
        if '..' not in tail.parts:
            cands += [a / tail for a in anc]
    seen = set()
    for c in cands:
        if c in seen:
            continue
        seen.add(c)
        if c.exists() and matches(c):
            return c
    raise ValueError(f'{msg} (no copy with the recorded sha256 at {recorded} or below {base} '
                     'and its ancestors)')


# ------------------------------------------------------------------ config

def _check_keys(d, where, required, optional=()):
    _require(isinstance(d, dict), f'{where}: expected a mapping')
    unknown = sorted(set(d) - set(required) - set(optional))
    missing = sorted(set(required) - set(d))
    _require(not unknown, f'{where}: unknown keys {unknown}')
    _require(not missing, f'{where}: missing keys {missing}')


def _posint(x, where):
    _require(isinstance(x, int) and not isinstance(x, bool) and x > 0,
             f'{where}: expected a positive integer, got {x!r}')
    return int(x)


def _float3(x, where):
    _require(isinstance(x, list) and len(x) == 3
             and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                     for v in x), f'{where}: expected three finite numbers, got {x!r}')
    return [float(v) for v in x]


def load_config(path) -> dict:
    """The campaign config (YAML, duplicate keys refused), validated; the
    material set is loaded and validated by msrnoise.config. Returns the
    resolved config with file and content hashes; the config and material
    paths take the form of ``path`` (:func:`_rec_path`)."""
    from msrnoise import config as C
    given = path
    path = Path(path).resolve()
    cfg = C.load_yaml(path)
    C._finite(cfg)
    _check_keys(cfg, 'config', ('name', 'campaign', 'material', 'geometry', 'meshes',
                                'mg_library', 'eigenvalue', 'source_energy_eV'),
                ('description', 'fixed_source', 'material_overrides', 'injection'))
    _require(isinstance(cfg['name'], str) and cfg['name'], 'config.name: non-empty string')
    geo = cfg['geometry']
    _check_keys(geo, 'geometry', ('lower_left', 'upper_right', 'boundary'))
    ll, ur = _float3(geo['lower_left'], 'geometry.lower_left'), \
        _float3(geo['upper_right'], 'geometry.upper_right')
    _require(all(a < b for a, b in zip(ll, ur)), 'geometry: lower_left < upper_right required')
    _require(geo['boundary'] == 'reflective', 'geometry.boundary: only reflective is supported')
    meshes = cfg['meshes']
    _require(isinstance(meshes, dict) and meshes, 'meshes: at least one mesh')
    for key, m in meshes.items():
        _require(isinstance(key, str) and MESH_KEY_RE.match(key)
                 and key not in TFM_B_MESH_NAMES,
                 f'meshes: key {key!r} must match {MESH_KEY_RE.pattern} and not be a TFM-B '
                 f'mesh name {TFM_B_MESH_NAMES}')
        _check_keys(m, f'meshes.{key}', ('dims',))
        _require(isinstance(m['dims'], list) and len(m['dims']) == 3,
                 f'meshes.{key}.dims: three positive integers')
        for v in m['dims']:
            _posint(v, f'meshes.{key}.dims')
    lib = cfg['mg_library']
    _check_keys(lib, 'mg_library', ('group_edges_eV', 'temperature_K'))
    edges = lib['group_edges_eV']
    # TASK-20261207-02 E3: three edges (two groups) are the opt-in; two edges keep the one-group
    # path byte for byte
    two = (isinstance(edges, list) and len(edges) == 3
           and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in edges))
    _require(isinstance(edges, list) and ((len(edges) == 2 and 0 < edges[0] < edges[1])
                                          or (two and 0 < edges[0] < edges[1] < edges[2])),
             'mg_library.group_edges_eV: two increasing positive energies (one group), or three '
             '(the two-group opt-in, TASK-20261207-02 E3)')
    n_groups = len(edges) - 1
    _require(isinstance(lib['temperature_K'], float) and lib['temperature_K'] > 0,
             'mg_library.temperature_K: positive float')
    e = cfg['source_energy_eV']
    _require(isinstance(e, float) and edges[0] < e < edges[-1],
             'source_energy_eV: a float inside the group' + (' structure' if n_groups > 1
                                                             else ''))
    eig = cfg['eigenvalue']
    _check_keys(eig, 'eigenvalue', ('particles', 'inactive', 'active', 'seeds'))
    for k in ('particles', 'inactive', 'active'):
        _posint(eig[k], f'eigenvalue.{k}')
    _require(isinstance(eig['seeds'], list) and eig['seeds']
             and len(set(eig['seeds'])) == len(eig['seeds']),
             'eigenvalue.seeds: distinct positive integers')
    for s in eig['seeds']:
        _posint(s, 'eigenvalue.seeds')
    fs = cfg.get('fixed_source')
    if fs is not None:
        _check_keys(fs, 'fixed_source', ('source_replica_seed', 'seed', 'particles', 'batches',
                                         'meshes', 'time_edges'))
        for k in ('source_replica_seed', 'seed', 'particles', 'batches'):
            _posint(fs[k], f'fixed_source.{k}')
        _require(fs['source_replica_seed'] in eig['seeds'],
                 'fixed_source.source_replica_seed: one of the eigenvalue seeds')
        _require(fs['seed'] not in eig['seeds'],
                 'fixed_source.seed: must differ from every eigenvalue seed')
        _require(isinstance(fs['meshes'], list) and fs['meshes']
                 and all(k in meshes for k in fs['meshes']),
                 'fixed_source.meshes: keys of meshes')
        te = fs['time_edges']
        _check_keys(te, 'fixed_source.time_edges', ('A', 'B'))
        for k in ('A', 'B'):
            _check_keys(te[k], f'fixed_source.time_edges.{k}',
                        ('lo_decade', 'hi_decade', 'per_decade'))
            lo, hi, pd = te[k]['lo_decade'], te[k]['hi_decade'], te[k]['per_decade']
            _require(all(isinstance(v, int) and not isinstance(v, bool) for v in (lo, hi, pd))
                     and lo < hi and pd > 0, f'fixed_source.time_edges.{k}: integers lo < hi, '
                     'per_decade > 0')
    inj = cfg.get('injection')
    if inj is not None:      # TASK-20261207-02 E3: injection runs (mg-fixed-source --inject-group)
        _check_keys(inj, 'injection', ('seeds', 'particles', 'batches', 'meshes'))
        for k in ('particles', 'batches'):
            _posint(inj[k], f'injection.{k}')
        _require(isinstance(inj['seeds'], list) and len(inj['seeds']) == n_groups
                 and len(set(inj['seeds'])) == n_groups,
                 f'injection.seeds: {n_groups} distinct positive integers, one per injected group '
                 '(index = group, 0 the highest energy)')
        for s in inj['seeds']:
            _posint(s, 'injection.seeds')
        other = set(eig['seeds']) | ({fs['seed']} if fs is not None else set())
        _require(not (set(inj['seeds']) & other),
                 'injection.seeds: must differ from every eigenvalue and fixed-source seed')
        _require(isinstance(inj['meshes'], list) and inj['meshes']
                 and len(set(inj['meshes'])) == len(inj['meshes'])
                 and all(k in meshes for k in inj['meshes']),
                 'injection.meshes: distinct keys of meshes')
    mat_path = Path(cfg['material'])
    mat_path = mat_path if mat_path.is_absolute() else (path.parent / mat_path).resolve()
    mat = C.load_yaml(mat_path)
    C.validate(mat, 'material_set')
    _require(mat['groups'] == n_groups and n_groups in (1, 2),
             f'{mat_path}: tools/tfm_c.py supports one energy group only (one group: two '
             'group_edges_eV), or two groups as the opt-in of TASK-20261207-02 E3 (three '
             f'group_edges_eV); the material has {mat["groups"]} group(s), the config edges '
             f'{n_groups}')
    ovr = cfg.get('material_overrides')
    if ovr is not None:      # E3: medium M2 = msr_2g_flowing's cross sections at u = 0
        _require(ovr == {'u': 0.0} and isinstance(ovr['u'], float),
                 "material_overrides: only {u: 0.0} (the stagnant medium of a flowing "
                 "material's cross sections) is supported")
        mat = json.loads(json.dumps(mat))
        mat['medium']['u'] = 0.0
    _require(mat['medium']['u'] == 0, f'{mat_path}: the MG campaign needs a stagnant material '
             '(u = 0)')
    _require(len(mat['precursors']) >= 1, f'{mat_path}: at least one precursor family')
    try:     # the MG library constants (Sigma_t = 1/(3D) > sigma_a), before anything is written
        material_constants(mat)
    except ValueError as exc:
        raise ValueError(f'{mat_path}: {exc}') from None
    out = {'path': _rec_path(given, path), 'sha256': P.sha256(path),
           'config_hash': C.config_hash(cfg), 'content': cfg,
           'material': {'path': _rec_path(given, mat_path), 'sha256': P.sha256(mat_path),
                        'config_hash': C.config_hash(mat), 'content': mat}}
    if ovr is not None:
        out['material']['overrides'] = dict(ovr, note='applied to the loaded content; sha256 is '
                                            "the file's, config_hash the effective content's")
    return out


def _scalar(x):
    return float(x[0] if isinstance(x, list) else x)


def material_constants(mat: dict) -> dict:
    """One-group constants of an msrnoise material set (validated); a
    two-group material (the E3 opt-in) gets :func:`material_constants_mg`."""
    if int(mat.get('groups', 1)) != 1:
        return material_constants_mg(mat)
    md = mat['medium']
    prec = mat['precursors']
    beta = [_scalar(p['beta']) for p in prec]
    lam = [float(p['lambda']) for p in prec]
    D, v = _scalar(md['D']), _scalar(md['v'])
    sa, nsf = _scalar(md['sigma_a']), _scalar(md['nu_sigma_f'])
    st = 1.0 / (3.0 * D)
    _require(st > sa, 'Sigma_t = 1/(3D) must exceed sigma_a (nonnegative scattering)')
    return {'D': D, 'v': v, 'sigma_a': sa, 'nu_sigma_f': nsf, 'sigma_t': st,
            'sigma_s': st - sa, 'beta': beta, 'lambda': lam, 'n_families': len(prec),
            'beta_total': float(sum(beta)), 'k_inf': nsf / sa, 'T_s': 1.0 / (v * sa),
            'Lambda_s': 1.0 / (v * nsf)}


# ------------------------------------------- two groups (TASK-20261207-02 E3)
#
# The opt-in G = 2 (three group_edges_eV and a two-group material): group 0 is the highest
# energy, in msrnoise (docs/CONVENTIONS.md) and in the OpenMC MG arrays alike (XSdata index 0 =
# group 1 = the highest energy). msrnoise scatter[to][from] becomes the OpenMC P0 matrix
# [g_in][g_out]; its diagonal is the self-scatter Sigma_t - sigma_a - out-scatter, Sigma_t =
# 1/(3 D) per group. The infinite-medium constants below are exact: A = diag(sigma_a +
# out-scatter) - scatter (off-diagonal), V^-1 = diag(1/v), the production of type t per unit
# flux f_t nu_sigma_f (f_0 = 1 - sum_f beta_f, f_f = beta_f of the FISSIONING group, NRH 2).

MG_GROUPS_MAX = 2
MG_CONSTANTS_DEFINITIONS = {
    'A': 'diag(sigma_a + out-scatter) - scatter[to, from] off the diagonal (infinite medium)',
    'k_inf': 'Perron root of M[t, u] = (f_t nu_sigma_f) . A^-1 chi_u (types t, born types u)',
    'birth_fraction_by_type': 'the Perron vector of M, summing to 1',
    'beta': 'effective delayed fraction per family: production of type f per production in '
            'the steady infinite medium (the quantity beta_hat estimates)',
    'T_s': 'sum_(t,u) (f_t nu_sigma_f) . A^-1 V^-1 A^-1 chi_u x_u / sum_(t,u) M[t, u] x_u (mean '
           'time from birth to production)',
    'Lambda_s': 'T_s / k_inf',
    'sigma_s': 'total scattering out of each group (self-scatter included): Sigma_t - sigma_a'}


def _per_group(x, G, what):
    a = np.atleast_1d(np.asarray(x, dtype=float))
    if a.size == 1:
        a = np.full(G, float(a[0]))
    _require(a.shape == (G,) and np.all(np.isfinite(a)), f'{what}: one finite value per group')
    return a


def mg_arrays(mat: dict) -> dict:
    """numpy arrays of a G-group material (G = 2 opt-in): D, v, sigma_a,
    nu_sigma_f, scatter[to, from], chi_prompt (G,), beta (C, G), chi (C, G),
    lambda (C,), f (T, G), chi_by_type (T, G), A (G, G), vinv (G,)."""
    G = int(mat['groups'])
    md = mat['medium']
    D, v = _per_group(md['D'], G, 'D'), _per_group(md['v'], G, 'v')
    sa, nsf = _per_group(md['sigma_a'], G, 'sigma_a'), _per_group(md['nu_sigma_f'], G,
                                                                   'nu_sigma_f')
    sc = np.zeros((G, G)) if md.get('scatter') is None else np.asarray(md['scatter'], dtype=float)
    _require(sc.shape == (G, G) and np.all(np.isfinite(sc)) and np.all(sc >= 0),
             'scatter: a (G, G) nonnegative matrix scatter[to][from]')
    _require(np.all(np.diag(sc) == 0.0), 'scatter: the diagonal must be 0 (in-group scattering '
             'is the MG self-scatter Sigma_t - sigma_a - out-scatter)')
    chi_p = _per_group(md['chi_prompt'], G, 'chi_prompt')
    prec = mat['precursors']
    beta = np.array([_per_group(p['beta'], G, 'precursor beta') for p in prec])
    chi = np.array([_per_group(p['chi'], G, 'precursor chi') for p in prec])
    lam = np.array([float(p['lambda']) for p in prec])
    f = np.vstack([1.0 - beta.sum(axis=0)[None, :], beta])
    out = sc.sum(axis=0)                                     # out-scatter of each group (from)
    A = np.diag(sa + out) - sc
    return {'G': G, 'D': D, 'v': v, 'sigma_a': sa, 'nu_sigma_f': nsf, 'scatter': sc,
            'chi_prompt': chi_p, 'beta': beta, 'chi': chi, 'lambda': lam, 'f': f,
            'chi_by_type': np.vstack([chi_p[None, :], chi]), 'A': A, 'vinv': 1.0 / v,
            'out_scatter': out}


def _perron_small(M: np.ndarray) -> tuple[float, np.ndarray]:
    """(root, nonnegative vector summing to 1) of a small nonnegative matrix."""
    w, V = np.linalg.eig(M)
    i = int(np.argmax(w.real))
    x = np.real(V[:, i])
    x = x / x.sum()
    _require(abs(w[i].imag) <= 1e-12 * abs(w[i].real) and np.all(x >= -1e-14),
             'the Perron vector is not real and nonnegative')
    return float(w[i].real), np.clip(x, 0.0, None) / np.clip(x, 0.0, None).sum()


def material_constants_mg(mat: dict) -> dict:
    """Constants of a two-group material (the E3 opt-in; definitions in
    MG_CONSTANTS_DEFINITIONS), JSON-ready; refused when Sigma_t = 1/(3 D)
    does not exceed sigma_a plus the out-scatter in a group."""
    a = mg_arrays(mat)
    G = a['G']
    _require(G <= MG_GROUPS_MAX, f'tools/tfm_c.py supports at most {MG_GROUPS_MAX} groups')
    st = 1.0 / (3.0 * a['D'])
    self_s = st - a['sigma_a'] - a['out_scatter']
    _require(np.all(self_s > 0), 'Sigma_t = 1/(3D) must exceed sigma_a plus the out-scatter in '
             'every group (nonnegative self-scatter)')
    smat = a['scatter'].T.copy()                             # [g_in][g_out]
    smat[np.diag_indices(G)] = self_s
    ainv = np.linalg.inv(a['A'])
    prod = a['f'] * a['nu_sigma_f'][None, :]                  # (T, G)
    M = prod @ ainv @ a['chi_by_type'].T                     # [t, u]
    k, x = _perron_small(M)
    m1 = prod @ ainv @ (a['vinv'][:, None] * ainv) @ a['chi_by_type'].T
    tot = float((M @ x).sum())
    T_s = float((m1 @ x).sum()) / tot
    beta_eff = (M @ x)[1:] / tot
    return {'groups': G, 'D': a['D'].tolist(), 'v': a['v'].tolist(),
            'sigma_a': a['sigma_a'].tolist(), 'nu_sigma_f': a['nu_sigma_f'].tolist(),
            'sigma_t': st.tolist(), 'sigma_s': (st - a['sigma_a']).tolist(),
            'self_scatter': self_s.tolist(), 'scatter_to_from': a['scatter'].tolist(),
            'scatter_matrix_in_out': smat.tolist(), 'chi_prompt': a['chi_prompt'].tolist(),
            'chi_delayed': a['chi'].tolist(), 'beta_by_family_group': a['beta'].tolist(),
            'beta': beta_eff.tolist(), 'lambda': a['lambda'].tolist(),
            'n_families': int(a['lambda'].size), 'beta_total': float(beta_eff.sum()),
            'k_inf': k, 'birth_fraction_by_type': x.tolist(), 'T_s': T_s,
            'Lambda_s': T_s / k, 'definitions': MG_CONSTANTS_DEFINITIONS}


def infinite_injection_reference(mat: dict) -> dict:
    """The exact injection columns of the infinite medium (card E3): J[t, g]
    = (f_t nu_sigma_f) . A^-1 e_g and the moments M[m, t, g] = m! (f_t
    nu_sigma_f) . (A^-1 V^-1)^m A^-1 e_g (production of type t per neutron
    injected in group g, m = 0..2), and the absorption moments Ab[m, g] =
    m! sigma_a . (A^-1 V^-1)^m A^-1 e_g."""
    a = mg_arrays(mat)
    ainv = np.linalg.inv(a['A'])
    step = ainv @ (a['vinv'][:, None] * np.eye(a['G']))     # A^-1 V^-1
    prod = a['f'] * a['nu_sigma_f'][None, :]
    ops = [ainv, step @ ainv, step @ step @ ainv]
    M = np.stack([math.factorial(m) * (prod @ ops[m]) for m in range(3)])
    Ab = np.stack([math.factorial(m) * (a['sigma_a'] @ ops[m]) for m in range(3)])
    return {'J': M[0].copy(), 'M': M, 'absorption': Ab, 'A': a['A'], 'vinv': a['vinv']}


def infinite_transfer(mat: dict, s: complex) -> np.ndarray:
    """J_t(s; g) = (f_t nu_sigma_f) . (s V^-1 + A)^-1 e_g (T, G), the exact
    Laplace transform of the type-t production per neutron injected in g."""
    a = mg_arrays(mat)
    R = np.linalg.solve(a['A'] + complex(s) * np.diag(a['vinv']), np.eye(a['G'], dtype=complex))
    return (a['f'] * a['nu_sigma_f'][None, :]) @ R


def infinite_absorber_response(mat: dict, omega, group: int, eps: float) -> dict:
    """The exact infinite-medium response to an absorber in ``group`` (card
    E3, closed form): strength a = -eps r_g per unit birth rate, r_g =
    sigma_a,g phi0_g of the steady infinite medium at unit birth rate
    (phi0 = A^-1 sum_u chi_u x_u); total births B(s) = a sum_t H_t J_t(s;
    g)/k / (1 - sum_t H_t sum_u chi_u-weighted J_t(s)/k) with x_u the
    steady birth fractions (one bin: every born type with its own
    spectrum), H_0 = 1, H_f = lambda_f/(lambda_f + s); production at the
    fission instant (1/k) sum_t [Jc_t(s) B + a J_t(s; g)]. Requires one
    birth spectrum for every born type (the born-type TFM is then exact)."""
    a = mg_arrays(mat)
    cbt = a['chi_by_type']
    _require(np.all(np.abs(cbt - cbt[0][None, :]) <= 1e-12),
             'the closed form needs one birth spectrum for every born type')
    c = material_constants_mg(mat)
    k = c['k_inf']
    x = np.asarray(c['birth_fraction_by_type'])
    phi0 = np.linalg.solve(a['A'], cbt.T @ x)
    r = a['sigma_a'][group] * phi0[group]
    amp = -float(eps) * r
    w = np.asarray(omega, dtype=float)
    births, prod = np.empty(w.size, dtype=complex), np.empty(w.size, dtype=complex)
    for i, om in enumerate(w):
        s = 1j * om
        J = infinite_transfer(mat, s)                       # (T, G)
        H = np.concatenate([[1.0 + 0j], a['lambda'] / (a['lambda'] + s)])
        jc = J @ cbt[0]                                      # per birth (every born type alike)
        jg = J[:, group]
        b = amp * np.sum(H * jg) / k / (1.0 - np.sum(H * jc) / k)
        births[i] = b
        prod[i] = (np.sum(jc) * b + amp * np.sum(jg)) / k
    return {'omega': w, 'births': births, 'production': prod, 'strength': amp,
            'rate_per_unit_birth': float(r), 'phi0': phi0.tolist(), 'k_inf': k}


# ------------------------------------------------------------- MG library

def write_mg_library(mat: dict, lib_cfg: dict, path: Path, name: str) -> dict:
    """The one-group MG library of a material (see the module docstring);
    returns the derivation record. A two-group material (the E3 opt-in)
    goes to :func:`write_mg_library_mg`."""
    if int(mat.get('groups', 1)) != 1:
        return write_mg_library_mg(mat, lib_cfg, path, name)
    import openmc
    c = material_constants(mat)
    T = float(lib_cfg['temperature_K'])
    groups = openmc.mgxs.EnergyGroups([float(x) for x in lib_cfg['group_edges_eV']])
    nf = c['n_families']
    lib = openmc.MGXSLibrary(groups, num_delayed_groups=nf)
    xs = openmc.XSdata(name, groups, temperatures=[T], representation='isotropic',
                       num_delayed_groups=nf)
    xs.order = 0
    beta = np.asarray(c['beta'], dtype=float)
    data = {
        'total': np.array([c['sigma_t']]),
        'absorption': np.array([c['sigma_a']]),
        'scatter_matrix': np.array([[[c['sigma_s']]]]),
        'prompt_nu_fission': np.array([(1.0 - beta.sum()) * c['nu_sigma_f']]),
        'delayed_nu_fission': (beta * c['nu_sigma_f'])[:, None],
        'chi_prompt': np.array([1.0]),
        'chi_delayed': np.ones((nf, 1)),
        'decay_rate': np.asarray(c['lambda'], dtype=float),
        'inverse_velocity': np.array([1.0 / c['v']]),
    }
    xs.set_total(data['total'], T)
    xs.set_absorption(data['absorption'], T)
    xs.set_scatter_matrix(data['scatter_matrix'], T)
    xs.set_prompt_nu_fission(data['prompt_nu_fission'], T)
    xs.set_delayed_nu_fission(data['delayed_nu_fission'], T)
    xs.set_chi_prompt(data['chi_prompt'], T)
    xs.set_chi_delayed(data['chi_delayed'], T)
    xs.set_decay_rate(data['decay_rate'], T)
    xs.set_inverse_velocity(data['inverse_velocity'], T)
    lib.add_xsdata(xs)
    lib.export_to_hdf5(str(path))
    return {'name': name, 'groups': 1, 'group_edges_eV': [float(x) for x in
                                                          lib_cfg['group_edges_eV']],
            'temperature_K': T, 'delayed_families': nf, 'representation': 'isotropic',
            'scatter': 'legendre order 0 (isotropic P0)',
            'values': {k: np.asarray(v).tolist() for k, v in data.items()},
            'derivation': {'total': 'Sigma_t = 1/(3 D)', 'absorption': 'sigma_a',
                           'scatter_matrix': 'Sigma_t - sigma_a (isotropic P0)',
                           'prompt_nu_fission': '(1 - sum_i beta_i) nu_sigma_f',
                           'delayed_nu_fission': 'beta_i nu_sigma_f per family i',
                           'chi': '1 (one group) for prompt and every family',
                           'decay_rate': 'lambda_i', 'inverse_velocity': '1/v',
                           'not_written': 'fission, kappa-fission, beta (the split is explicit)'},
            'constants': c}


def write_mg_library_mg(mat: dict, lib_cfg: dict, path: Path, name: str) -> dict:
    """The G-group MG library of a material (TASK-20261207-02 E3, G = 2):
    Sigma_t = 1/(3 D_g), absorption sigma_a,g, isotropic P0 scatter matrix
    [g_in][g_out] = scatter[to][from] off the diagonal and the self-scatter
    on it, prompt-nu-fission (1 - sum_f beta_fg) nu_sigma_f,g, delayed
    beta_fg nu_sigma_f,g (fissioning group g), chi_prompt and the family
    chi, decay rates, 1/v_g. Group index 0 is the highest energy in both
    codes. Returns the derivation record."""
    import openmc
    c = material_constants_mg(mat)
    a = mg_arrays(mat)
    G = a['G']
    edges = [float(x) for x in lib_cfg['group_edges_eV']]
    _require(len(edges) == G + 1, f'{G} groups need {G + 1} group_edges_eV')
    T = float(lib_cfg['temperature_K'])
    groups = openmc.mgxs.EnergyGroups(edges)
    nf = c['n_families']
    lib = openmc.MGXSLibrary(groups, num_delayed_groups=nf)
    xs = openmc.XSdata(name, groups, temperatures=[T], representation='isotropic',
                       num_delayed_groups=nf)
    xs.order = 0
    data = {
        'total': np.asarray(c['sigma_t']),
        'absorption': a['sigma_a'].copy(),
        'scatter_matrix': np.asarray(c['scatter_matrix_in_out'])[:, :, None],
        'prompt_nu_fission': a['f'][0] * a['nu_sigma_f'],
        'delayed_nu_fission': a['beta'] * a['nu_sigma_f'][None, :],
        'chi_prompt': a['chi_prompt'].copy(),
        'chi_delayed': a['chi'].copy(),
        'decay_rate': a['lambda'].copy(),
        'inverse_velocity': a['vinv'].copy(),
    }
    xs.set_total(data['total'], T)
    xs.set_absorption(data['absorption'], T)
    xs.set_scatter_matrix(data['scatter_matrix'], T)
    xs.set_prompt_nu_fission(data['prompt_nu_fission'], T)
    xs.set_delayed_nu_fission(data['delayed_nu_fission'], T)
    xs.set_chi_prompt(data['chi_prompt'], T)
    xs.set_chi_delayed(data['chi_delayed'], T)
    xs.set_decay_rate(data['decay_rate'], T)
    xs.set_inverse_velocity(data['inverse_velocity'], T)
    lib.add_xsdata(xs)
    lib.export_to_hdf5(str(path))
    return {'name': name, 'groups': G, 'group_edges_eV': edges,
            'group_order': 'index 0 = the highest-energy group (msrnoise group 0 = OpenMC MG '
                           'group 1)',
            'temperature_K': T, 'delayed_families': nf, 'representation': 'isotropic',
            'scatter': 'legendre order 0 (isotropic P0), [g_in][g_out]',
            'values': {k: np.asarray(v).tolist() for k, v in data.items()},
            'derivation': {'total': 'Sigma_t,g = 1/(3 D_g)', 'absorption': 'sigma_a,g',
                           'scatter_matrix': '[g_in][g_out] = scatter[to=g_out][from=g_in] off '
                                             'the diagonal; diagonal Sigma_t,g - sigma_a,g - '
                                             'out-scatter_g (isotropic P0)',
                           'prompt_nu_fission': '(1 - sum_f beta_fg) nu_sigma_f,g (fissioning '
                                                'group g)',
                           'delayed_nu_fission': 'beta_fg nu_sigma_f,g per family f',
                           'chi_prompt': 'medium chi_prompt', 'chi_delayed': 'family chi',
                           'decay_rate': 'lambda_f', 'inverse_velocity': '1/v_g',
                           'not_written': 'fission, kappa-fission, beta (the split is explicit)'},
            'constants': c}


# --------------------------------------------------------------- the model

def _mesh_specs(cfg: dict) -> dict:
    geo = cfg['content']['geometry']
    out = {}
    for i, (key, m) in enumerate(cfg['content']['meshes'].items()):
        dims = [int(x) for x in m['dims']]
        out[key] = {'key': key, 'id': i + 1, 'type': 'regular', 'dims': dims,
                    'lower_left': [float(x) for x in geo['lower_left']],
                    'upper_right': [float(x) for x in geo['upper_right']],
                    'n_bins': int(np.prod(dims)), 'flat_index': FLAT_INDEX,
                    'prefix': f'{key}_', 'filter_ids': {'MeshBorn': 10 * (i + 1) + 1,
                                                        'Mesh': 10 * (i + 1) + 2},
                    'tally_id_base': 100 * (i + 1),
                    'role': 'covers the whole reflective box'}
    return out


def build_model_files(cfg: dict, out_dir: Path) -> dict:
    """geometry.xml, materials.xml, mgxs.h5 and mg_model.json of the campaign
    deck (deterministic: same config -> same bytes)."""
    import openmc
    openmc.reset_auto_ids()
    mat = cfg['material']['content']
    name = str(mat['name'])
    lib = write_mg_library(mat, cfg['content']['mg_library'], out_dir / MGXS, name)
    m = openmc.Material(material_id=1, name=name)
    m.set_density('macro', 1.0)
    m.add_macroscopic(name)
    mats = openmc.Materials([m])
    mats.cross_sections = MGXS
    mats.export_to_xml(str(out_dir / 'materials.xml'))
    # openmc writes the library path resolved against the Python cwd; the run
    # executes with cwd = the run directory, which holds its own mgxs.h5
    tree = ET.parse(out_dir / 'materials.xml')
    node = tree.getroot().find('cross_sections')
    _require(node is not None, 'materials.xml has no cross_sections element')
    node.text = MGXS
    ET.indent(tree, space='  ')
    tree.write(out_dir / 'materials.xml', xml_declaration=True, encoding='UTF-8')
    geo = cfg['content']['geometry']
    (x0, y0, z0), (x1, y1, z1) = geo['lower_left'], geo['upper_right']
    planes = [openmc.XPlane(x0, surface_id=1), openmc.XPlane(x1, surface_id=2),
              openmc.YPlane(y0, surface_id=3), openmc.YPlane(y1, surface_id=4),
              openmc.ZPlane(z0, surface_id=5), openmc.ZPlane(z1, surface_id=6)]
    for s in planes:
        s.boundary_type = 'reflective'
    region = +planes[0] & -planes[1] & +planes[2] & -planes[3] & +planes[4] & -planes[5]
    cell = openmc.Cell(cell_id=1, name='medium', fill=m, region=region)
    openmc.Geometry(openmc.Universe(universe_id=1, cells=[cell])).export_to_xml(
        str(out_dir / 'geometry.xml'))
    model = {'name': cfg['content']['name'], 'campaign': cfg['content']['campaign'],
             'material': {'path_at_generation': cfg['material']['path'],
                          'sha256': cfg['material']['sha256'],
                          'config_hash': cfg['material']['config_hash'], 'content': mat},
             'mg_library': {k: v for k, v in lib.items() if k != 'constants'},
             'constants': lib['constants'],
             'geometry': {'type': 'box', 'lower_left': geo['lower_left'],
                          'upper_right': geo['upper_right'], 'boundary': 'reflective (all six '
                          'planes): equivalent to an infinite periodic medium (images)'},
             'source_energy_eV': cfg['content']['source_energy_eV']}
    if 'overrides' in cfg['material']:          # E3 opt-in only: 1-G decks stay byte-identical
        model['material']['overrides'] = cfg['material']['overrides']
    P.write_atomic(out_dir / MODEL, json.dumps(model, indent=2, sort_keys=True,
                                               allow_nan=False) + '\n')
    return lib


def ensure_deck(cfg: dict, deck_dir: Path) -> dict:
    """Write the campaign deck, or verify an existing one is byte-identical to
    what this config generates. Returns {path, sha256, files}."""
    deck_dir = Path(deck_dir)
    if deck_dir.exists():
        tmp = deck_dir.parent / (deck_dir.name + '.verify.partial')
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        try:
            build_model_files(cfg, tmp)
            want = {n: P.sha256(tmp / n) for n in DECK_FILES}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        got = {n: P.sha256(deck_dir / n) if (deck_dir / n).is_file() else None
               for n in DECK_FILES}
        extra = sorted(p.name for p in deck_dir.iterdir() if p.name not in DECK_FILES)
        _require(got == want and not extra,
                 f'{deck_dir} exists and differs from this config (files {got} vs {want}, '
                 f'extra {extra}); use a fresh campaign root')
    else:
        tmp = deck_dir.parent / (deck_dir.name + '.partial')
        _require(not tmp.exists(), f'{tmp} exists (interrupted generate?)')
        tmp.mkdir(parents=True)
        try:
            build_model_files(cfg, tmp)
        except BaseException:   # a refused build leaves no partial deck (only a kill does)
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        tmp.replace(deck_dir)
    return {'path': str(deck_dir.resolve()), 'sha256': P.deck_sha256(deck_dir),
            'definition': B.DECK_SHA_DEFINITION,
            'files': {n: P.sha256(deck_dir / n) for n in DECK_FILES}}


def _filter_spec(kind: str, mesh: dict | None, n_families: int, edges=None) -> dict:
    if kind in ('MeshBorn', 'Mesh'):
        return {'type': kind, 'id': mesh['filter_ids'][kind], 'mesh': mesh['key'],
                'n_bins': mesh['n_bins']}
    if kind == 'DelayedGroup':
        return {'type': kind, 'id': DG_FILTER_ID, 'bins': list(range(1, n_families + 1))}
    if kind == 'DelayedGroupBorn':
        return {'type': kind, 'id': DGB_FILTER_ID, 'bins': list(range(0, n_families + 1))}
    if kind == 'LifetimeMoment':
        return {'type': kind, 'id': LM_FILTER_ID, 'order': MOMENT_ORDER}
    if kind in ('TimeA', 'TimeB'):
        return {'type': 'Time', 'id': TIME_A_FILTER_ID if kind == 'TimeA' else TIME_B_FILTER_ID,
                'edges': [float(x) for x in edges]}
    raise ValueError(f'unknown filter kind {kind}')


# per mesh: name suffix -> (tally id offset, filters, scores, estimator)
EIGEN_MESH_TALLIES = {
    'nu_mom': (1, ('MeshBorn', 'Mesh', 'LifetimeMoment'), ('nu-fission', 'prompt-nu-fission'),
               'collision'),
    'del_mom': (2, ('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                ('delayed-nu-fission',), 'collision'),
    'nu_tl': (3, ('MeshBorn', 'Mesh'), ('nu-fission',), 'tracklength'),
    'abs': (4, ('MeshBorn', 'Mesh'), ('absorption',), 'tracklength'),
    'inv': (5, ('Mesh',), ('inverse-velocity',), 'tracklength'),
    'bt_nu': (6, ('DelayedGroupBorn', 'MeshBorn', 'Mesh'), ('nu-fission', 'prompt-nu-fission'),
              'collision'),
    'bt_del': (7, ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup'),
               ('delayed-nu-fission',), 'collision'),
    'bt_abs': (8, ('DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'), ('absorption',),
               'collision'),
}
# per mesh tally suffix: exported stem per score, OpenMC filter axes -> exported axes
# (t = born type, b = born bin, d = dest bin, f = family, m = moment, j = time bin)
EIGEN_EXPORT = {
    'nu_mom': ({'nu-fission': 'nu_fission_mom', 'prompt-nu-fission': 'prompt_nu_fission_mom'},
               ('b', 'd', 'm'), ('m', 'd', 'b')),
    'del_mom': ({'delayed-nu-fission': 'delayed_nu_fission_mom'}, ('b', 'd', 'f', 'm'),
                ('m', 'd', 'b', 'f')),
    'nu_tl': ({'nu-fission': 'nu_fission_tl'}, ('b', 'd'), ('d', 'b')),
    'abs': ({'absorption': 'absorption'}, ('b', 'd'), ('d', 'b')),
    'inv': ({'inverse-velocity': 'inverse_velocity'}, ('d',), ('d',)),
    'bt_nu': ({'nu-fission': 'bt_nu_fission', 'prompt-nu-fission': 'bt_prompt_nu_fission'},
              ('t', 'b', 'd'), ('t', 'd', 'b')),
    'bt_del': ({'delayed-nu-fission': 'bt_delayed_nu_fission'}, ('t', 'b', 'd', 'f'),
               ('t', 'd', 'b', 'f')),
    'bt_abs': ({'absorption': 'bt_absorption_mom'}, ('t', 'b', 'd', 'm'), ('t', 'm', 'd', 'b')),
}
GLOBAL_EXPORT = {'decay': ({'delayed-nu-fission': 'delayed_nu_fission_global',
                            'decay-rate': 'decay_rate'}, ('f',), ('f',))}
FS_MESH_TALLIES = {'fs_time_elem': (31, ('MeshBorn', 'Mesh', 'TimeA')),
                   'fs_mom_elem': (32, ('MeshBorn', 'Mesh', 'LifetimeMoment'))}
FS_GLOBAL_TALLIES = {'fs_time_glob': ('TimeB',), 'fs_mom_glob': ('LifetimeMoment',),
                     'fs_time_mom': ('TimeB', 'LifetimeMoment')}
FS_EXPORT = {'fs_time_elem': ('A', ('b', 'd', 'j'), ('d', 'b', 'j')),
             'fs_mom_elem': ('M', ('b', 'd', 'm'), ('m', 'd', 'b')),
             'fs_time_glob': ('hist_B', ('j',), ('j',)),
             'fs_mom_glob': ('global_moments', ('m',), ('m',)),
             'fs_time_mom': ('time_bin_moments_B', ('j', 'm'), ('m', 'j'))}


def eigen_tallies(meshes: dict, n_families: int) -> dict:
    out = {}
    for key, mesh in meshes.items():
        for suffix, (off, kinds, scores, est) in EIGEN_MESH_TALLIES.items():
            out[f'{key}_{suffix}'] = {
                'id': mesh['tally_id_base'] + off, 'mesh': key, 'suffix': suffix,
                'filters': [_filter_spec(k, mesh, n_families) for k in kinds],
                'scores': list(scores), 'estimator_xml': est, 'estimator_expected': est}
    out['decay'] = {'id': DECAY_TALLY_ID, 'mesh': None, 'suffix': 'decay',
                    'filters': [_filter_spec('DelayedGroup', None, n_families)],
                    'scores': ['delayed-nu-fission', 'decay-rate'],
                    'estimator_xml': 'tracklength', 'estimator_expected': 'tracklength'}
    return out


def fs_tallies(meshes: dict, fs_meshes, n_families: int, edges_a, edges_b) -> dict:
    out = {}
    for key in fs_meshes:
        mesh = meshes[key]
        for suffix, (off, kinds) in FS_MESH_TALLIES.items():
            out[f'{key}_{suffix}'] = {
                'id': mesh['tally_id_base'] + off, 'mesh': key, 'suffix': suffix,
                'filters': [_filter_spec(k, mesh, n_families, edges_a) for k in kinds],
                'scores': ['nu-fission'], 'estimator_xml': 'collision',
                'estimator_expected': 'collision'}
    for name, kinds in FS_GLOBAL_TALLIES.items():
        out[name] = {'id': FS_GLOBAL_TALLY_IDS[name], 'mesh': None, 'suffix': name,
                     'filters': [_filter_spec(k, None, n_families, edges_b) for k in kinds],
                     'scores': ['nu-fission'], 'estimator_xml': 'collision',
                     'estimator_expected': 'collision'}
    return out


def _filter_bins(f: dict, meshes: dict) -> int:
    if f['type'] in ('MeshBorn', 'Mesh'):
        return meshes[f['mesh']]['n_bins']
    if f['type'] in ('DelayedGroup', 'DelayedGroupBorn'):
        return len(f['bins'])
    if f['type'] == 'LifetimeMoment':
        return int(f['order']) + 1
    if f['type'] == 'Time':
        return len(f['edges']) - 1
    raise ValueError(f'unknown filter type {f["type"]}')


def tally_layout(spec: dict) -> dict:
    out, total = {}, 0
    for name, t in spec['tallies'].items():
        counts = [_filter_bins(f, spec['meshes']) for f in t['filters']]
        n = int(np.prod(counts)) * len(t['scores']) if counts else len(t['scores'])
        out[name] = {'filter_bin_counts': counts, 'n_results': n,
                     'bytes': n * B.BYTES_PER_RESULT}
        total += n
    return {'per_tally': out, 'n_results': total, 'bytes': total * B.BYTES_PER_RESULT}


def build_tallies(spec: dict):
    """OpenMC meshes, filters and tallies of a spec (explicit ids; registries
    reset first)."""
    import openmc
    openmc.reset_auto_ids()
    meshes = {}
    for key, m in spec['meshes'].items():
        mesh = openmc.RegularMesh(mesh_id=m['id'], name=f'tfm_c_{key}')
        mesh.dimension = tuple(m['dims'])
        mesh.lower_left = tuple(m['lower_left'])
        mesh.upper_right = tuple(m['upper_right'])
        meshes[key] = mesh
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
            obj = openmc.TimeFilter(np.asarray(f['edges'], dtype=float), filter_id=f['id'])
        else:
            raise ValueError(f'unknown filter type {t}')
        made[f['id']] = obj
        return obj
    tallies = openmc.Tallies()
    for name, t in spec['tallies'].items():
        tally = openmc.Tally(tally_id=t['id'], name=name)
        tally.filters = [flt(f) for f in t['filters']]
        tally.scores = list(t['scores'])
        tally.estimator = t['estimator_xml']
        tallies.append(tally)
    return meshes, tallies


def _settings(cfg: dict, run_mode: str, particles: int, batches: int, seed: int,
              inactive=None, source=None):
    import openmc
    s = openmc.Settings()
    s.energy_mode = 'multi-group'
    s.run_mode = run_mode
    s.particles = int(particles)
    s.batches = int(batches)
    if inactive is not None:
        s.inactive = int(inactive)
    s.seed = int(seed)
    geo = cfg['content']['geometry']
    if source is None:
        source = openmc.IndependentSource(
            space=openmc.stats.Box(geo['lower_left'], geo['upper_right']),
            angle=openmc.stats.Isotropic(),
            energy=openmc.stats.Discrete([float(cfg['content']['source_energy_eV'])], [1.0]))
    s.source = source
    s.output = {'tallies': False}
    return s


def _base_spec(cfg: dict, deck: dict, kind: str, meshes: dict) -> dict:
    c = material_constants(cfg['material']['content'])
    return {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
            'kind': kind, 'campaign': cfg['content']['campaign'],
            'case_name': cfg['content']['name'],
            'config': {'path': cfg['path'], 'sha256': cfg['sha256'],
                       'config_hash': cfg['config_hash'], 'content': cfg['content']},
            'material': {k: cfg['material'][k] for k in ('path', 'sha256', 'config_hash',
                                                          'content')},
            'deck_dir': deck['path'], 'deck_sha256': deck['sha256'],
            'deck_sha256_definition': deck['definition'], 'deck_files': deck['files'],
            'delayed_families': c['n_families'], 'constants': c,
            'meshes': meshes, 'mesh_bin_order': FLAT_INDEX,
            'filter_order': ('OpenMC flat filter bins, first filter slowest; DelayedGroupBorn '
                             'first, LifetimeMoment and Time last where present'),
            'score_semantics': SCORE_SEMANTICS, 'units': UNITS,
            'normalization_basis': NORMALIZATION, 'orientation': ORIENTATION,
            'ifp': IFP_NOTE}


def _copy_deck(deck_dir: Path, out_dir: Path) -> None:
    for name in ('geometry.xml', 'materials.xml', MGXS):
        shutil.copyfile(deck_dir / name, out_dir / name)
        _require(P.sha256(deck_dir / name) == P.sha256(out_dir / name),
                 f'copy of {name} differs from the deck')


def mg_generate(config, root, seeds=None, particles=None, inactive=None, active=None,
                label=None) -> Path:
    """Campaign deck root/deck (written, or verified identical) and one
    eigenvalue run directory root/eig_seed<N> per seed (config seeds unless
    given). Budget overrides (pilot runs) are recorded as such."""
    cfg = load_config(config)
    import openmc  # noqa: F401  (the deck needs it: refused before anything is written)
    given = root
    root = Path(root).resolve()
    eig = cfg['content']['eigenvalue']
    seeds = list(eig['seeds']) if seeds is None else [int(s) for s in seeds]
    # REV-b033a54-02: an override replaces the config value only when given (a zero inactive
    # override stays 0); particles and active overrides are positive integers
    budget = {'particles': (_posint(particles, '--particles') if particles is not None
                            else int(eig['particles'])),
              'inactive': int(eig['inactive']) if inactive is None else inactive,
              'active': (_posint(active, '--active') if active is not None
                         else int(eig['active']))}
    _require(isinstance(budget['inactive'], int) and not isinstance(budget['inactive'], bool)
             and budget['inactive'] >= 0,
             f'--inactive: expected a non-negative integer, got {inactive!r}')
    budget['batches'] = budget['inactive'] + budget['active']
    override = (seeds != list(eig['seeds']) or particles is not None or inactive is not None
                or active is not None)
    for s in seeds:
        P.refuse_existing(root / f'eig_seed{s}', (*RUN_INPUTS, SPEC))
    root.mkdir(parents=True, exist_ok=True)
    deck = ensure_deck(cfg, root / 'deck')
    deck_rec = dict(deck, path=_rec_path(given, deck['path']))
    meshes = _mesh_specs(cfg)
    nf = material_constants(cfg['material']['content'])['n_families']
    tallies = eigen_tallies(meshes, nf)
    made = []
    for s in seeds:
        out = root / f'eig_seed{s}'
        out.mkdir(parents=True, exist_ok=True)
        _copy_deck(Path(deck['path']), out)
        spec = _base_spec(cfg, deck_rec, 'eigenvalue', meshes)
        spec['tallies'] = tallies
        spec['settings'] = {'run_mode': 'eigenvalue', 'energy_mode': 'multi-group',
                            'particles': budget['particles'], 'batches': budget['batches'],
                            'inactive': budget['inactive'], 'seed': int(s),
                            'source': 'uniform in the box (openmc.stats.Box), isotropic, '
                                      f'{cfg["content"]["source_energy_eV"]} eV (in-group)',
                            'output/tallies': 'false'}
        spec['budget'] = dict(budget, histories_active=budget['particles'] * budget['active'],
                              histories_total=budget['particles'] * budget['batches'],
                              source='override (pilot)' if override else 'config',
                              label=label)
        spec['tally_memory'] = tally_layout(spec)
        _settings(cfg, 'eigenvalue', budget['particles'], budget['batches'], s,
                  inactive=budget['inactive']).export_to_xml(str(out / 'settings.xml'))
        _, tl = build_tallies(spec)
        tl.export_to_xml(str(out / 'tallies.xml'))
        spec['inputs_sha256'] = {n: P.sha256(out / n) for n in RUN_INPUTS}
        spec['generated'] = P.now()
        spec['tool'] = _tool_record()
        P.write_atomic(out / SPEC, _dumps(spec))
        made.append(_rec_path(given, out))
    rec = {'phase': PHASE, 'task': TASK, 'campaign': cfg['content']['campaign'],
           'config': {'path': cfg['path'], 'sha256': cfg['sha256']}, 'deck': deck_rec,
           'seeds': seeds, 'budget': budget, 'budget_source': 'override (pilot)' if override
           else 'config', 'label': label, 'run_dirs': made, 'generated': P.now(),
           'tool': _tool_record()}
    name = CAMPAIGN if not (root / CAMPAIGN).exists() else \
        f'campaign_{time.strftime("%Y%m%dT%H%M%S")}.json'
    P.write_atomic(root / name, _dumps(rec))
    return root / name


# ------------------------------------------------------------------- run

def mg_run(run_dir, openmc_binary) -> Path:
    """Run openmc_binary with cwd = run_dir; stdout+stderr -> run_stdout.log;
    run_info.json written last (binary/libopenmc sha256 + printed commit, host,
    CPU, threads, inputs and statepoint sha256, wall time, histories/s, peak
    child RSS, code snapshot). A directory holding run outputs is refused.
    The run directory and the library paths take the form of ``run_dir``."""
    given = run_dir
    run_dir = Path(run_dir).resolve()
    _require(Path(openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    _require(os.environ.get('OMP_NUM_THREADS'), 'set OMP_NUM_THREADS (recorded)')
    spec = json.loads((run_dir / SPEC).read_text())
    binary = B.binary_provenance(openmc_binary)
    missing = [n for n in RUN_INPUTS if not (run_dir / n).is_file()]
    _require(not missing, f'inputs missing in {run_dir}: {missing}')
    inputs = {n: P.sha256(run_dir / n) for n in RUN_INPUTS}
    _require(inputs == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    extra = {p.name: P.sha256(p) for p in sorted(run_dir.glob('source*.h5'))}
    if 'source_file' in spec:     # REV-b033a54-01: the fixed-source bank the spec names
        _require(extra.get('source.h5') == spec['source_file']['sha256'],
                 f'source.h5 in {run_dir} (sha256 {extra.get("source.h5")}) differs from the '
                 f'spec source_file sha256 {spec["source_file"]["sha256"]}')
    xs = P.cross_section_library(run_dir / MGXS, run_dir)
    if not Path(given).is_absolute():
        xs = dict(xs, path=_rec_path(given, xs['path']), resolved=_rec_path(given, xs['resolved']))
    old = sorted(p.name for p in run_dir.iterdir() if p.name.startswith('statepoint.')
                 or p.name in (RUN_INFO, RUN_LOG, 'summary.h5', 'tallies.out'))
    _require(not old, f'{run_dir} already holds run outputs ({old}); outputs are append-only')
    host0 = host_record()
    snap = code_snapshot()
    started, t0 = P.now(), time.monotonic()
    env = dict(os.environ)
    env.pop('OPENMC_CROSS_SECTIONS', None)       # MG: materials.xml names the library
    env.pop('OPENMC_MG_CROSS_SECTIONS', None)
    with open(run_dir / RUN_LOG, 'w') as log:
        rc = subprocess.run([binary['path']], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                            env=env).returncode
    wall = time.monotonic() - t0
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    st = spec['settings']
    hist = int(st['particles']) * int(st['batches'])
    active = int(st['particles']) * (int(st['batches']) - int(st.get('inactive') or 0))
    info = {'tool': 'tfm_c mg-run', 'phase': PHASE, 'task': TASK,
            'run_dir': _rec_path(given, run_dir),
            'command': [binary['path']], 'cwd': _rec_path(given, run_dir), 'returncode': rc,
            'started': started, 'finished': P.now(), 'wall_time_s': wall,
            'histories_total': hist, 'histories_active': active,
            'histories_per_s_wall': hist / wall if wall > 0 else None,
            'histories_note': 'particles x batches (inactive included; fixed source: all); '
                              'the export records the statepoint runtime (active and '
                              'inactive batch times)',
            'host': platform.node(), 'host_record_start': host0, 'loadavg_end':
            (list(os.getloadavg()) if hasattr(os, 'getloadavg') else None),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'cross_sections': xs, 'openmc_binary': binary, 'inputs_sha256': inputs,
            'extra_inputs_sha256': extra,
            'statepoints_sha256': {p.name: P.sha256(p)
                                   for p in sorted(run_dir.glob('statepoint.*.h5'))},
            'peak_rss_children_bytes': raw * 1024,
            'openmc_clone_at_run': P.openmc_clone_context(),
            'code_snapshot': snap, 'tool_record': _tool_record()}
    P.write_atomic(run_dir / RUN_INFO, _dumps(info))
    _require(rc == 0 and info['statepoints_sha256'],
             f'OpenMC exited with {rc} and {len(info["statepoints_sha256"])} statepoint(s); see '
             f'{run_dir / RUN_LOG}')
    return run_dir / RUN_INFO


# ---------------------------------------------------------------- export

def _sizes(tspec: dict, meshes: dict, n_families: int) -> dict:
    sizes = {'f': n_families, 't': n_families + 1, 'm': N_MOMENTS}
    for f in tspec['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            sizes['b' if f['type'] == 'MeshBorn' else 'd'] = meshes[f['mesh']]['n_bins']
        elif f['type'] == 'Time':
            sizes['j'] = len(f['edges']) - 1
    return sizes


def _load_run(run_dir: Path, kind: str):
    """run_info.json + spec of a tfm_c run directory, checked against the
    files present; (info, spec, statepoint path, statepoint sha256)."""
    info = json.loads((run_dir / RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_c mg-run' and info.get('returncode') == 0,
             f'{run_dir / RUN_INFO} is not the record of a successful tfm_c mg-run')
    spec = json.loads((run_dir / SPEC).read_text())
    _require(spec.get('kind') == kind and spec.get('phase') == PHASE,
             f'{run_dir} is not a {PHASE} {kind} run')
    inputs = {n: P.sha256(run_dir / n) for n in RUN_INPUTS}
    _require(info['inputs_sha256'] == inputs == spec['inputs_sha256'],
             f'run inputs in {run_dir} changed after generation or the run')
    if kind == 'fixed source':    # REV-b033a54-01: the bank the run read is the spec's
        _require(isinstance(spec.get('source_file'), dict) and 'sha256' in spec['source_file'],
                 f'{run_dir / SPEC} has no source_file (with its sha256): a fixed-source spec '
                 'names its source bank')
        want = spec['source_file']['sha256']
        _require((info.get('extra_inputs_sha256') or {}).get('source.h5') == want,
                 f'{run_dir / RUN_INFO} records no source.h5 with the spec sha256 {want}')
        src = run_dir / 'source.h5'
        _require(not src.is_file() or P.sha256(src) == want,
                 f'{src} differs from the spec source_file sha256 {want}')
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir / RUN_INFO} records {len(sps)} statepoints')
    sp_path = run_dir / sps[0]
    sp_sha = P.sha256(sp_path)
    _require(sp_sha == info['statepoints_sha256'][sps[0]],
             f'{sp_path} differs from the run record')
    return info, spec, sp_path, sp_sha


def _read(sp_path: Path, spec: dict):
    """tfm_b.read_statepoint (mesh/tally checks, raw flat mean/std, h5py
    reader cross-check, bank coverage) plus the DelayedGroupBorn bins and
    the statepoint runtime record."""
    meta, raw, reader, coverage = B.read_statepoint(sp_path, spec)
    import openmc
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:
        for name, t in spec['tallies'].items():
            for f, fs in zip(sp.get_tally(id=t['id']).filters, t['filters']):
                if fs['type'] == 'DelayedGroupBorn':
                    _require(type(f).__name__ == 'DelayedGroupBornFilter'
                             and [int(x) for x in f.bins] == list(fs['bins']),
                             f'tally {name}: DelayedGroupBorn bins {list(f.bins)}')
        runtime = {str(k): float(v) for k, v in dict(sp.runtime).items()}
        em = sp._f['energy_mode'][()] if 'energy_mode' in sp._f else None   # a dataset
        energy_mode = em.decode() if isinstance(em, bytes) else str(em)
    _require(energy_mode == 'multi-group', f'{sp_path}: energy mode {energy_mode!r}')
    meta['runtime_s'] = runtime
    meta['energy_mode'] = energy_mode
    return meta, raw, reader, coverage


def _arrays(raw: dict, spec: dict, export_map_mesh: dict, export_map_global: dict) -> dict:
    nf = int(spec['delayed_families'])
    arrays = {}
    for name, t in spec['tallies'].items():
        if t['mesh'] is not None:
            stems, src, dst = export_map_mesh[t['suffix']]
            prefix = spec['meshes'][t['mesh']]['prefix']
        else:
            stems, src, dst = export_map_global[t['suffix']]
            prefix = ''
        sizes = _sizes(t, spec['meshes'], nf)
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                arrays[f'{prefix}{stem}_{stat}'] = B.flat_to_array(raw[name][score][stat], src,
                                                                   dst, sizes)
    return arrays


def _mapping_check(arrays: dict, raw: dict, spec: dict, export_map_mesh: dict,
                   export_map_global: dict) -> dict:
    """Max |raw flat - flat rebuilt from the exported arrays with explicit
    index formulas (tfm_b.flat_index)| per exported key (0 when correct)."""
    nf = int(spec['delayed_families'])
    out = {}
    for name, t in spec['tallies'].items():
        if t['mesh'] is not None:
            stems, src, dst = export_map_mesh[t['suffix']]
            prefix = spec['meshes'][t['mesh']]['prefix']
        else:
            stems, src, dst = export_map_global[t['suffix']]
            prefix = ''
        idx = B.flat_index(src, dst, _sizes(t, spec['meshes'], nf)).ravel()
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                flat = raw[name][score][stat]
                rebuilt = np.full(flat.shape, np.nan)
                rebuilt[idx] = np.asarray(arrays[f'{prefix}{stem}_{stat}']).ravel()
                out[f'{prefix}{stem}_{stat}'] = float(np.max(np.abs(rebuilt - flat)))
    return out


def born_derived(arrays: dict, p: str, n_hist: int) -> tuple[dict, dict]:
    """Born-type derived arrays of one mesh (prefix p), computed as
    tools/tfm_b_p3.py and the msrnoise.tfm validator do: birth fractions
    s[i, d] (type 0 = nu-fission - sum_f delayed, clipped at 0; type i =
    delayed family i), per-type transfer G^(t) = M^(t) diag(1/s^(t)), column
    status and relative error; plus the sums over born type against the
    type-blind arrays (same events, same collision estimator)."""
    nu = np.asarray(arrays[f'{p}bt_nu_fission_mean'], dtype=float)            # (t, d, b)
    de = np.asarray(arrays[f'{p}bt_delayed_nu_fission_mean'], dtype=float)     # (t, d, b, f)
    pr = np.asarray(arrays[f'{p}bt_prompt_nu_fission_mean'], dtype=float)
    de_f = de.sum(axis=3)
    prompt = nu - de_f
    row0 = np.clip(prompt, 0.0, None).sum(axis=(0, 2))
    rows = np.vstack([row0[None, :], de.sum(axis=(0, 2)).T])                  # (i, d)
    _require(rows.sum() > 0, f'{p}: total born-type production is not positive')
    s = rows / rows.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.where((s > 0)[:, None, :], nu / np.where(s > 0, s, 1.0)[:, None, :], 0.0)
    colsum = nu.sum(axis=1)
    colsd = np.sqrt((np.asarray(arrays[f'{p}bt_nu_fission_std'], dtype=float) ** 2).sum(axis=1))
    births, tallied = s > 0, colsum > 0
    status = np.zeros(s.shape, dtype=np.int8)
    status[births & tallied] = 1
    status[births & ~tallied] = 2
    status[~births & tallied] = 3
    rel = np.where(tallied, colsd / np.where(tallied, colsum, 1.0), -1.0)
    ref = {'nu': arrays[f'{p}nu_fission_mom_mean'][0],
           'prompt': arrays[f'{p}prompt_nu_fission_mom_mean'][0],
           'delayed': arrays[f'{p}delayed_nu_fission_mom_mean'][0]}
    got = {'nu': nu.sum(axis=0), 'prompt': pr.sum(axis=0), 'delayed': de.sum(axis=0)}
    checks = {f'sum_over_born_type_vs_P2_{k}_max_rel': float(
        np.max(np.abs(got[k] - ref[k])) / np.max(np.abs(ref[k]))) for k in ref}
    checks['nu_minus_prompt_minus_delayed_max_rel'] = float(np.max(np.abs(nu - pr - de_f))
                                                            / np.max(np.abs(nu)))
    checks['prompt_births_most_negative_clipped'] = float(min(prompt.min(), 0.0))
    checks['birth_fraction_sum'] = float(s.sum())
    bad = {k: v for k, v in checks.items() if k.startswith('sum_over') and not v <= 1e-9}
    _require(not bad, f'{p}: born-type tallies inconsistent with the type-blind tallies: {bad}')
    counts = {str(t): {str(c): int((status[t] == c).sum()) for c in range(4)}
              for t in range(s.shape[0])}
    info = {'checks': checks, 'column_status_counts': counts,
            'birth_share_by_type': s.sum(axis=1).tolist(),
            'delayed_born_birth_share': float(s[1:].sum()),
            'k_sum_production_born_type': float(rows.sum()),
            'expected_histories_by_type': (s.sum(axis=1) * n_hist).tolist()}
    a = arrays[f'{p}bt_absorption_mom_mean']                                    # (t, m, d, b)
    tot = a[:, 0].sum(axis=(1, 2))
    with np.errstate(divide='ignore', invalid='ignore'):
        info['absorption'] = {
            'per_birth_by_type': (tot / np.where(s.sum(axis=1) > 0, s.sum(axis=1), np.nan)
                                  ).tolist(),
            'mean_time_to_absorption_by_type_s': (a[:, 1].sum(axis=(1, 2)) / tot).tolist(),
            'sum_collision_over_tracklength': float(tot.sum()
                                                    / arrays[f'{p}absorption_mean'].sum())}
    derived = {f'{p}bt_birth_fraction': s, f'{p}bt_transfer_nu_fission': g,
               f'{p}bt_column_status': status, f'{p}bt_column_rel_error': rel}
    return derived, info


def _sanity(arrays: dict, spec: dict, meta: dict) -> dict:
    """Raw per-run numbers to catch a broken run (no gates): k, the global
    moment ratios per mesh, the delayed fraction and decay constant against
    the material's, the absorption per birth."""
    c = spec['constants']
    out = {'k_combined': meta.get('k_combined'),
           'material': {'beta': c['beta'], 'lambda': c['lambda'], 'T_s': c['T_s'],
                        'Lambda_s': c['Lambda_s'], 'k_inf': c['k_inf']}}
    lam = arrays['decay_constant_per_s']
    out['lambda_hat_over_lambda_minus_1'] = (lam / np.asarray(c['lambda']) - 1.0).tolist()
    for key, m in spec['meshes'].items():
        p = m['prefix']
        mom = arrays[f'{p}nu_fission_mom_mean']
        m0, m1, m2 = (float(mom[i].sum()) for i in range(3))
        dm = arrays[f'{p}delayed_nu_fission_mom_mean'][0].sum(axis=(0, 1))
        ab = float(arrays[f'{p}absorption_mean'].sum())
        out[key] = {'sum_M0': m0, 'T_hat_s': m1 / m0, 'R_hat': m0 * m2 / (2 * m1 ** 2),
                    'beta_hat_over_beta_minus_1': (dm / m0 / np.asarray(c['beta'])
                                                   - 1.0).tolist(),
                    'sum_nu_fission_tl': float(arrays[f'{p}nu_fission_tl_mean'].sum()),
                    'sum_absorption_tl': ab,
                    'sum_inverse_velocity': float(arrays[f'{p}inverse_velocity_mean'].sum()),
                    'T_hat_over_T_minus_1': (m1 / m0) / c['T_s'] - 1.0}
    return out


def mg_export(run_dir, out_dir, write_h5=True) -> Path:
    """Export an eigenvalue statepoint of a tfm_c run directory into out_dir
    (tfm_c_mg_matrices.npz/.h5 + manifest.json written last). The run's
    paths take the form of ``run_dir``."""
    given = run_dir
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (NPZ, H5, MANIFEST))
    info, spec, sp_path, sp_sha = _load_run(run_dir, 'eigenvalue')
    meta, raw, reader, coverage = _read(sp_path, spec)
    binary = info['openmc_binary']
    _require(binary['version'] == meta['openmc_version'],
             f'run binary {binary["version"]} differs from the statepoint '
             f'{meta["openmc_version"]}')
    st = spec['settings']
    _require(meta['seed'] == st['seed'], 'statepoint seed differs from the spec')
    for k in ('particles', 'batches', 'inactive'):
        _require(meta['n_' + k] == st[k], f'statepoint n_{k} differs from the spec')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(not reader or max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    arrays = _arrays(raw, spec, EIGEN_EXPORT, GLOBAL_EXPORT)
    nf = int(spec['delayed_families'])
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
        der, born[key] = born_derived(arrays, p, n_hist)
        arrays.update(der)
        arrays[f'{p}mesh_dims'] = np.array(m['dims'], dtype=int)
        arrays[f'{p}mesh_lower_left'] = np.array(m['lower_left'], dtype=float)
        arrays[f'{p}mesh_upper_right'] = np.array(m['upper_right'], dtype=float)
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, write_h5,
                                                            npz_name=NPZ, h5_name=H5)
    try:
        mapping = _mapping_check(reread, raw, spec, EIGEN_EXPORT, GLOBAL_EXPORT)
        _require(not any(v != 0 for v in [*rt.values(), *mapping.values()]),
                 f'export checks failed: round trip {rt}, mapping {mapping}')
        manifest = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
            'kind': KIND_EIGEN, 'generation_date': P.now(),
            'campaign': spec['campaign'], 'case_name': spec['case_name'],
            'statepoint': _rec_path(given, sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'statepoint_source_bank_coverage': coverage,
            'run_dir': _rec_path(given, run_dir),
            'run_info': {'path': _rec_path(given, run_dir / RUN_INFO),
                         'sha256': P.sha256(run_dir / RUN_INFO)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec': {'path': _rec_path(given, run_dir / SPEC),
                     'sha256': P.sha256(run_dir / SPEC)},
            'openmc_run_binary': dict(binary, source='recorded at run time by tfm_c mg-run; '
                                      'version checked against the statepoint'),
            'openmc_clone_at_run': info.get('openmc_clone_at_run'),
            'openmc_python_package': P.python_package(),
            'cross_sections': info['cross_sections'],
            'cross_sections_note': 'the MG library (mgxs.h5) of the run directory',
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_host': info.get('host_record_start'),
            'run_wall_time_s': info.get('wall_time_s'),
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'deck_sha256_definition': spec['deck_sha256_definition'],
            'config': {k: spec['config'][k] for k in ('path', 'sha256', 'config_hash')},
            'material': {k: spec['material'][k] for k in ('path', 'sha256', 'config_hash')},
            'constants': spec['constants'],
            'delayed_families': nf,
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_inactive',
                                             'n_realizations', 'seed')},
            'budget_source': spec['budget'].get('source'),
            'histories_active': meta['n_particles'] * meta['n_realizations'],
            'meshes': spec['meshes'], 'mesh_bin_order': FLAT_INDEX,
            'tallies': spec['tallies'], 'tally_memory': spec['tally_memory'],
            'score_semantics': spec['score_semantics'], 'units': UNITS,
            'normalization_basis': NORMALIZATION, 'orientation': ORIENTATION,
            'derived': {
                'birth_fraction': 'rowsum(M0_total)/sum(M0_total) over dest (stationarity)',
                'bt_birth_fraction': 's^(i)_d = sum_{j,b} M_i^(j)[d,b] / sum(M), M_0 = '
                                     'nu-fission - sum_f delayed-nu-fission_f (clipped at 0), '
                                     'M_i = delayed-nu-fission family i',
                'bt_transfer_nu_fission': 'G^(t) = M^(t) diag(1/s^(t)) on columns with '
                                          's^(t) > 0, 0 elsewhere',
                'bt_column_status': STATUS_CODES,
                'bt_column_rel_error': 'sqrt(sum_d std^2)/sum_d mean of the nu-fission '
                                       'column (no covariance); -1 where nothing tallied',
                'decay_constant_per_s': 'decay-rate_i / delayed-nu-fission_i (tally decay, '
                                        'track length, same events)',
                'k_combined': 'statepoint k_combined (mean, std)'},
            'born_type': born,
            'ifp': IFP_NOTE,
            'sanity': _sanity(arrays, spec, meta),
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
            'tool': _tool_record(),
            'code_snapshot_at_export': code_snapshot(),
        }
        text = _dumps(manifest)
        finalize()
        P.write_atomic(out_dir / MANIFEST, text)
    finally:
        cleanup()
    return out_dir / MANIFEST


# ---------------------------------------------------------- fixed source

def _group_energy(edges_eV, group: int) -> float:
    """An energy [eV] inside MG group `group` (OpenMC MG groups count from the
    highest energy): the geometric mean of its bounds."""
    e = np.asarray(edges_eV, dtype=float)
    g = int(group)
    _require(0 <= g < e.size - 1, f'group {g} outside the library')
    lo, hi = e[e.size - 2 - g], e[e.size - 1 - g]
    return float(np.sqrt(lo * hi))


def _openmc_group_of(edges_eV, energy: float) -> int:
    """The group OpenMC's MG source sampling assigns to an energy (source.cpp
    sample_external_source: lower_bound_index over the ascending structure,
    then G - i - 1)."""
    e = np.asarray(edges_eV, dtype=float)
    i = int(np.searchsorted(e, energy, side='right') - 1)
    _require(0 <= i < e.size - 1, f'energy {energy} outside the group structure')
    return e.size - 2 - i


def fs_generate(export_dir, out_dir, config, label=None, particles=None, batches=None) -> Path:
    """Fixed-source run directory from an eigenvalue export: source.h5 = the
    export statepoint's final source bank at t = 0 (every other site field
    preserved, except E: the MG bank stores the group index, which a file
    source would re-read as an energy, so E becomes an energy inside the
    banked group, checked to map back to it); deck geometry/materials/library;
    run_mode fixed source, create_fission_neutrons false; the time-binned and
    moment tallies of the config's fixed_source meshes. The export's
    statepoint, deck and spec are located by their sha256 pins
    (:func:`_locate`: the recorded path, or below the export and its
    ancestors for a tree moved whole); paths derived from ``export_dir`` and
    ``out_dir`` take their form (:func:`_rec_path`)."""
    import h5py
    import openmc
    given_export, given_out = export_dir, out_dir
    export_dir, out_dir = Path(export_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (*RUN_INPUTS, SPEC, 'source.h5'))
    cfg = load_config(config)
    fsc = cfg['content'].get('fixed_source')
    _require(fsc is not None, f'{cfg["path"]}: no fixed_source section')
    man = json.loads((export_dir / MANIFEST).read_text())
    _require(man.get('phase') == PHASE and man.get('kind') == KIND_EIGEN,
             f'{export_dir} is not a {PHASE} {KIND_EIGEN}')
    _require(P.sha256(export_dir / NPZ) == man['artifacts_sha256'][NPZ],
             f'{export_dir / NPZ} differs from its manifest')
    sp_path = _locate(man['statepoint'], export_dir,
                      lambda q: q.is_file() and P.sha256(q) == man['statepoint_sha256'],
                      f'{man["statepoint"]} changed since export')
    deck = _locate(man['deck_dir'], export_dir,
                   lambda q: q.is_dir() and P.deck_sha256(q) == man['deck_sha256'],
                   f'deck {man["deck_dir"]} changed since export')
    _require(man['config']['sha256'] == cfg['sha256'],
             'the config differs from the one of the eigenvalue campaign')
    _require(int(man['budget']['seed']) == int(fsc['source_replica_seed']),
             f'the export is seed {man["budget"]["seed"]}, the config names replica seed '
             f'{fsc["source_replica_seed"]}')
    spec_e = json.loads(_locate(man['spec']['path'], export_dir,
                                lambda q: q.is_file() and P.sha256(q) == man['spec']['sha256'],
                                f'{man["spec"]["path"]} (the export spec) changed since export'
                                ).read_text())
    meshes = {k: spec_e['meshes'][k] for k in fsc['meshes']}
    te = fsc['time_edges']
    ea = B.time_edges(te['A']['lo_decade'], te['A']['hi_decade'], te['A']['per_decade'])
    eb = B.time_edges(te['B']['lo_decade'], te['B']['hi_decade'], te['B']['per_decade'])
    nf = int(spec_e['delayed_families'])
    edges_eV = cfg['content']['mg_library']['group_edges_eV']
    with h5py.File(sp_path, 'r') as f:
        bank = f['source_bank'][()]
    groups = np.asarray(bank['E'])
    _require(np.all(groups == np.round(groups)) and groups.min() >= 0,
             'MG bank energies are not group indices')
    e_of = {int(g): _group_energy(edges_eV, int(g)) for g in np.unique(groups)}
    for g, e in e_of.items():
        _require(_openmc_group_of(edges_eV, e) == g, f'energy {e} does not map back to {g}')
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [openmc.SourceParticle(r=tuple(s['r']), u=tuple(s['u']), E=e_of[int(s['E'])],
                                   time=0.0, wgt=float(s['wgt']),
                                   delayed_group=int(s['delayed_group']),
                                   surf_id=int(s['surf_id']), particle=int(s['particle']))
             for s in bank]
    tmp_src = out_dir / 'source.h5.partial'
    openmc.write_source_file(parts, tmp_src)
    with h5py.File(tmp_src, 'r') as f:
        attrs = {k: (v.tolist() if hasattr(v, 'tolist') else
                     v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        back = f['source_bank'][()]
    same = {fld: bool(np.array_equal(back[fld], bank[fld])) for fld in bank.dtype.names
            if fld not in ('time', 'E')}
    e_ok = bool(np.array_equal(back['E'], np.array([e_of[int(g)] for g in groups])))
    if not all(same.values()) or not e_ok or np.any(back['time'] != 0.0) \
            or len(back) != len(bank):
        tmp_src.unlink()
        raise ValueError(f'source.h5 does not preserve the bank: {same}, E mapped {e_ok}')
    _copy_deck(deck, out_dir)
    ns = int(particles or fsc['particles'])
    nb = int(batches or fsc['batches'])
    s = _settings(cfg, 'fixed source', ns, nb, fsc['seed'],
                  source=openmc.FileSource('source.h5'))
    s.create_fission_neutrons = False
    s.export_to_xml(str(out_dir / 'settings.xml'))
    # FileSource writes an absolute path; the run executes with cwd = out_dir
    tree = ET.parse(out_dir / 'settings.xml')
    node = tree.getroot().find('source')
    if node.get('file') is not None:
        node.set('file', 'source.h5')
    elif node.find('file') is not None:
        node.find('file').text = 'source.h5'
    else:
        raise ValueError('cannot locate the file name in the FileSource XML element')
    ET.indent(tree, space='  ')
    tree.write(out_dir / 'settings.xml', xml_declaration=True, encoding='UTF-8')
    deck_rec = {'path': _rec_path(given_export, deck), 'sha256': man['deck_sha256'],
                'definition': man['deck_sha256_definition'],
                'files': {n: P.sha256(deck / n) for n in DECK_FILES}}
    spec = _base_spec(cfg, deck_rec, 'fixed source', meshes)
    spec['tallies'] = fs_tallies(meshes, list(meshes), nf, ea, eb)
    spec['time_edges'] = {'A': [float(x) for x in ea], 'B': [float(x) for x in eb]}
    spec['settings'] = {'run_mode': 'fixed source', 'energy_mode': 'multi-group',
                        'particles': ns, 'batches': nb, 'seed': int(fsc['seed']),
                        'source': 'file source.h5 (t = 0 sites)',
                        'create_fission_neutrons': 'false', 'output/tallies': 'false'}
    spec['budget'] = {'particles': ns, 'batches': nb, 'histories_total': ns * nb,
                      'source': 'config' if particles is None and batches is None else
                      'override (pilot)', 'label': label}
    spec['normalization_basis_fixed_source'] = FS_NORMALIZATION
    spec['tally_memory'] = tally_layout(spec)
    _, tl = build_tallies(spec)
    tl.export_to_xml(str(out_dir / 'tallies.xml'))
    tmp_src.replace(out_dir / 'source.h5')
    spec['source_file'] = {
        'path': _rec_path(given_out, (out_dir / 'source.h5').resolve()),
        'sha256': P.sha256(out_dir / 'source.h5'),
        'n_sites': int(len(bank)), 'from_statepoint': _rec_path(given_export, sp_path),
        'statepoint_sha256': man['statepoint_sha256'], 'attrs': attrs,
        'fields_preserved': same, 'time': 'all 0.0',
        'E': {'bank': 'MG group index', 'written': 'energy [eV] inside the banked group '
              '(geometric mean of its bounds); OpenMC maps it back to the group',
              'group_to_energy_eV': {str(k): v for k, v in e_of.items()}},
        'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
        'total_weight': float(np.sum(bank['wgt']))}
    spec['eigen_export'] = {'dir': _rec_path(given_export, export_dir), 'manifest_sha256':
                            P.sha256(export_dir / MANIFEST), 'seed': int(man['budget']['seed'])}
    spec['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in RUN_INPUTS}
    spec['generated'] = P.now()
    spec['tool'] = _tool_record()
    P.write_atomic(out_dir / SPEC, _dumps(spec))
    return out_dir / SPEC


def fs_export(run_dir, mesh_key, out_dir) -> Path:
    """The fixed-source kernel of one mesh: tfm_c_mg_fixed_source_kernel.npz
    (A, M, hist_B, global_moments, time_bin_moments_B with mean/std, the time
    edges and the mesh descriptor) + manifest.json (written last). The run's
    paths take the form of ``run_dir``."""
    given = run_dir
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (FS_NPZ, MANIFEST))
    info, spec, sp_path, sp_sha = _load_run(run_dir, 'fixed source')
    _require(mesh_key in spec['meshes'], f'mesh {mesh_key} not tallied in {run_dir}')
    meta, raw, reader, _ = _read(sp_path, spec)
    _require(info['openmc_binary']['version'] == meta['openmc_version'],
             'run binary version differs from the statepoint')
    st = spec['settings']
    _require(meta['seed'] == st['seed'] and meta['n_particles'] == st['particles']
             and meta['n_batches'] == st['batches'], 'statepoint budget differs from the spec')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(not reader or max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    sub = dict(spec, tallies={n: t for n, t in spec['tallies'].items()
                              if t['mesh'] in (None, mesh_key)})
    fs_map = {k: ({'nu-fission': v[0]}, v[1], v[2]) for k, v in FS_EXPORT.items()}
    arr = _arrays(raw, sub, fs_map, fs_map)
    mesh = spec['meshes'][mesh_key]
    p = mesh['prefix']
    kern = {}
    for stem in ('A', 'M'):
        for stat in ('mean', 'std'):
            kern[f'{stem}_{stat}'] = arr[f'{p}{stem}_{stat}']
    for stem in ('hist_B', 'global_moments', 'time_bin_moments_B'):
        for stat in ('mean', 'std'):
            kern[f'{stem}_{stat}'] = arr[f'{stem}_{stat}']
    ea, eb = np.asarray(spec['time_edges']['A']), np.asarray(spec['time_edges']['B'])
    kern['edges_A_s'], kern['edges_B_s'] = ea, eb
    kern['mesh_dims'] = np.array(mesh['dims'], dtype=int)
    kern['mesh_lower_left'] = np.array(mesh['lower_left'], dtype=float)
    kern['mesh_upper_right'] = np.array(mesh['upper_right'], dtype=float)
    A, M = kern['A_mean'], kern['M_mean']
    cont = {'per_element_edges_A': B.containment(A, ea, M[0], M[1], M[2]),
            'global_edges_B': B.containment(kern['hist_B_mean'], eb,
                                            *kern['global_moments_mean'])}
    with np.errstate(divide='ignore', invalid='ignore'):
        tm = kern['time_bin_moments_B_mean']
        hb = kern['hist_B_mean']
        tb = {'TM0_vs_hist_max_rel': float(np.max(np.abs(tm[0] - hb)[hb > 0] / hb[hb > 0]))
              if np.any(hb > 0) else 0.0}
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, kern, False, npz_name=FS_NPZ)
    try:
        sub_map = _mapping_check({f'{p}{k}' if k.split('_')[0] in ('A', 'M') and
                                  k.split('_')[-1] in ('mean', 'std') and len(k.split('_')) == 2
                                  else k: v for k, v in reread.items()}, raw, sub, fs_map, fs_map)
        _require(rt['npz_max_abs_diff'] == 0 and not any(v != 0 for v in sub_map.values()),
                 f'kernel export checks failed: round trip {rt}, mapping {sub_map}')
        c = spec['constants']
        m0, m1, m2 = (float(x) for x in kern['global_moments_mean'])
        res = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': PHASE, 'task': TASK,
            'kind': KIND_FS, 'generation_date': P.now(), 'campaign': spec['campaign'],
            'case_name': spec['case_name'], 'mesh_key': mesh_key,
            'meshes': {mesh_key: mesh}, 'mesh_bin_order': FLAT_INDEX,
            'delayed_families': int(spec['delayed_families']),
            'constants': spec['constants'],
            'material': {k: spec['material'][k] for k in ('path', 'sha256', 'config_hash')},
            'config': {k: spec['config'][k] for k in ('path', 'sha256', 'config_hash')},
            'statepoint': _rec_path(given, sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta,
            'run_dir': _rec_path(given, run_dir),
            'run_info': {'path': _rec_path(given, run_dir / RUN_INFO),
                         'sha256': P.sha256(run_dir / RUN_INFO)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec_sha256': P.sha256(run_dir / SPEC),
            'spec': {'path': _rec_path(given, run_dir / SPEC),
                     'sha256': P.sha256(run_dir / SPEC)},
            'openmc_run_binary': info['openmc_binary'],
            'cross_sections': info['cross_sections'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_host': info.get('host_record_start'),
            'run_wall_time_s': info.get('wall_time_s'),
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'source_file': spec['source_file'], 'eigen_export': spec['eigen_export'],
            'reader_cross_check_max_abs_diff': reader,
            'histories': meta['n_particles'] * meta['n_batches'],
            'containment': cont, 'per_time_bin_edges_B': tb,
            'normalization_basis': FS_NORMALIZATION, 'convention': FS_CONVENTION,
            'kernel_export': {'file': FS_NPZ, 'sha256': digests[FS_NPZ], 'layout': FS_LAYOUT,
                              'flat_mesh_index': FLAT_INDEX, 'round_trip': rt,
                              'mapping_check': sub_map},
            'sanity': {'global_T_hat_s': m1 / m0, 'global_R_hat': m0 * m2 / (2 * m1 ** 2),
                       'global_T_hat_over_T_minus_1': (m1 / m0) / c['T_s'] - 1.0,
                       'sum_M0': float(M[0].sum()), 'sum_A_over_M0': float(A.sum() / M[0].sum())},
            'tool': _tool_record(), 'code_snapshot_at_export': code_snapshot(),
        }
        finalize()
        P.write_atomic(out_dir / MANIFEST, _dumps(res))
    finally:
        cleanup()
    return out_dir / MANIFEST


# ================================================ E3: injection columns (TASK-20261207-02)
#
# Card TASK-20261207-02 E3: injection columns in OpenMC multigroup mode. One fixed-source run
# per injected energy group g (mg-fixed-source generate --inject-group g): source uniform in the
# box, isotropic, a discrete energy inside group g (the geometric mean of its bounds, checked to
# map back to g), t = 0, weight 1; create_fission_neutrons false; a statepoint at every batch
# (the batch values, for the jackknife of derived quantities). Tallies (collision estimator) on
# each injection mesh, the birth bin identified by MeshBorn (card F10):
#   M_inj_nu_mom   [MeshBorn, Mesh, LifetimeMoment(2)] x [nu-fission, prompt-nu-fission]
#   M_inj_del_mom  [MeshBorn, Mesh, DelayedGroup(1..C), LifetimeMoment(2)] x delayed-nu-fission
#   M_inj_abs_mom  [MeshBorn, Mesh, LifetimeMoment(2)] x absorption
# mg-fixed-source export of such a run writes tfm_c_mg_injection.npz (per source neutron, joint
# over birth bins, mean, std and the per-batch values); mg-inject-assemble joins one export per
# group into the arrays of msrnoise.tfm.energy.InjectionColumns: P[t, d, j] and moments[m, t, d,
# j] = joint[m, t, d, b]/s_b (s_b = 1/n_bins: the uniform source over a mesh that is the box),
# absorption[m, d, j], sites j = g n + b (group-major), edges_eV.

INJ_PHASE = 'TFM-C E3'
INJ_TASK = 'TASK-20261207-02'
KIND_INJ = 'mg injection export'
KIND_INJ_COLUMNS = 'mg injection columns'
INJ_NPZ = 'tfm_c_mg_injection.npz'
INJ_COLUMNS_NPZ = 'tfm_c_mg_injection_columns.npz'
INJ_MESH_TALLIES = {'inj_nu_mom': (41, ('MeshBorn', 'Mesh', 'LifetimeMoment'),
                                   ('nu-fission', 'prompt-nu-fission')),
                    'inj_del_mom': (42, ('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                                    ('delayed-nu-fission',)),
                    'inj_abs_mom': (43, ('MeshBorn', 'Mesh', 'LifetimeMoment'), ('absorption',))}
INJ_EXPORT = {'inj_nu_mom': ({'nu-fission': 'inj_nu_fission_mom',
                              'prompt-nu-fission': 'inj_prompt_nu_fission_mom'},
                             ('b', 'd', 'm'), ('m', 'd', 'b')),
              'inj_del_mom': ({'delayed-nu-fission': 'inj_delayed_nu_fission_mom'},
                              ('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f')),
              'inj_abs_mom': ({'absorption': 'inj_absorption_mom'}, ('b', 'd', 'm'),
                              ('m', 'd', 'b'))}
INJ_NORMALIZATION = ('per source neutron of the injection run, joint over birth bins: M[d, b] = '
                     's_b G[d, b], s_b = 1/n_bins (uniform source over a mesh that is the box); '
                     'the injection column of site (b, g) is M[:, b]/s_b of the group-g run')
INJ_COLUMNS_LAYOUT = {
    'P': '(type t, dest d, site j): production of type t (0 prompt, f delayed family f) in d per '
         'neutron injected at site j (= moments[0])',
    'moments': '(m, t, d, j): sum over the production of tau^m, m = 0..2 (LifetimeMoment)',
    'absorption': '(m, d, j): absorptions x tau^m in d per injected neutron',
    'sites': '(j, 2): (bin, group), j = group n_bins + bin (group-major; group 0 the highest '
             'energy)',
    'edges_eV': '(G + 1,) increasing (OpenMC order)',
    '*_std': 'standard error of the mean over the run batches (OpenMC tally std_dev / s_b)',
    '*_batch': '(batch, ...): the per-batch values (batch b of every group run, the runs '
               'paired by batch index for the jackknife)',
    'source_fraction': '(n_bins,) s_b'}
INJ_BATCH_SUMSQ_RTOL = 1e-9      # per-batch values against the statepoint SUM_SQ (identity)


def inject_tallies(meshes: dict, n_families: int) -> dict:
    out = {}
    for key, mesh in meshes.items():
        for suffix, (off, kinds, scores) in INJ_MESH_TALLIES.items():
            out[f'{key}_{suffix}'] = {
                'id': mesh['tally_id_base'] + off, 'mesh': key, 'suffix': suffix,
                'filters': [_filter_spec(k, mesh, n_families) for k in kinds],
                'scores': list(scores), 'estimator_xml': 'collision',
                'estimator_expected': 'collision'}
    return out


def inject_generate(campaign_dir, config, group, out_dir, label=None, particles=None,
                    batches=None) -> Path:
    """Injection run directory for energy group ``group`` (card E3): the
    deck of ``campaign_dir`` (written by mg-generate, verified byte-identical
    to what the config generates), the independent source (module comment
    above), the config's injection seed of that group, budget and meshes;
    tfm_c_mg_spec.json (kind 'injection') written last. Overrides of
    particles or batches are recorded as a pilot."""
    import openmc
    given_c = campaign_dir
    campaign_dir, out_dir = Path(campaign_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (*RUN_INPUTS, SPEC))
    cfg = load_config(config)
    inj = cfg['content'].get('injection')
    _require(inj is not None, f'{cfg["path"]}: no injection section')
    edges = [float(x) for x in cfg['content']['mg_library']['group_edges_eV']]
    G = len(edges) - 1
    _require(isinstance(group, int) and not isinstance(group, bool) and 0 <= group < G,
             f'--inject-group: an integer 0..{G - 1} (0 the highest energy), got {group!r}')
    deck_dir = campaign_dir / 'deck'
    _require(deck_dir.is_dir(), f'{deck_dir}: no campaign deck (run mg-generate first)')
    deck = ensure_deck(cfg, deck_dir)
    deck_rec = dict(deck, path=_rec_path(given_c, deck['path']))
    energy = _group_energy(edges, group)
    _require(_openmc_group_of(edges, energy) == group,
             f'energy {energy} eV does not map back to group {group}')
    all_meshes = _mesh_specs(cfg)
    meshes = {k: all_meshes[k] for k in inj['meshes']}
    nf = material_constants(cfg['material']['content'])['n_families']
    ns = _posint(particles, '--particles') if particles is not None else int(inj['particles'])
    nb = _posint(batches, '--batches') if batches is not None else int(inj['batches'])
    seed = int(inj['seeds'][group])
    out_dir.mkdir(parents=True, exist_ok=True)
    _copy_deck(Path(deck['path']), out_dir)
    geo = cfg['content']['geometry']
    src = openmc.IndependentSource(space=openmc.stats.Box(geo['lower_left'], geo['upper_right']),
                                   angle=openmc.stats.Isotropic(),
                                   energy=openmc.stats.Discrete([energy], [1.0]))
    s = _settings(cfg, 'fixed source', ns, nb, seed, source=src)
    s.create_fission_neutrons = False
    s.statepoint = {'batches': list(range(1, nb + 1))}
    s.export_to_xml(str(out_dir / 'settings.xml'))
    spec = _base_spec(cfg, deck_rec, 'injection', meshes)
    spec['task_e3'] = INJ_TASK
    spec['tallies'] = inject_tallies(meshes, nf)
    lo, hi = edges[len(edges) - 2 - group], edges[len(edges) - 1 - group]
    spec['injection'] = {
        'group': group, 'n_groups': G, 'group_edges_eV': edges, 'group_bounds_eV': [lo, hi],
        'energy_eV': energy, 'energy_rule': 'geometric mean of the group bounds (checked to map '
                                            'back to the group)',
        'source': 'uniform in the box (openmc.stats.Box), isotropic, discrete energy, t = 0, '
                  'weight 1 (IndependentSource)',
        'source_fraction': {k: [1.0 / m['n_bins']] * m['n_bins'] for k, m in meshes.items()},
        'source_fraction_rule': 's_b = 1/n_bins: the source is uniform over the box and every '
                                'injection mesh is the box with equal bins',
        'normalization': INJ_NORMALIZATION}
    spec['settings'] = {'run_mode': 'fixed source', 'energy_mode': 'multi-group',
                        'particles': ns, 'batches': nb, 'seed': seed,
                        'source': f'independent: uniform box, isotropic, {energy} eV (group '
                                  f'{group})',
                        'create_fission_neutrons': 'false', 'statepoint_batches': f'1..{nb}',
                        'output/tallies': 'false'}
    override = particles is not None or batches is not None
    spec['budget'] = {'particles': ns, 'batches': nb, 'histories_total': ns * nb,
                      'seed': seed, 'source': 'override (pilot)' if override else 'config',
                      'label': label}
    spec['normalization_basis_injection'] = INJ_NORMALIZATION
    spec['tally_memory'] = tally_layout(spec)
    _, tl = build_tallies(spec)
    tl.export_to_xml(str(out_dir / 'tallies.xml'))
    spec['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in RUN_INPUTS}
    spec['generated'] = P.now()
    spec['tool'] = _tool_record()
    P.write_atomic(out_dir / SPEC, _dumps(spec))
    return out_dir / SPEC


def _load_inject_run(run_dir: Path):
    """run_info.json + spec of an injection run, checked against the files:
    (info, spec, {batch: statepoint path}, {batch: sha256})."""
    info = json.loads((run_dir / RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_c mg-run' and info.get('returncode') == 0,
             f'{run_dir / RUN_INFO} is not the record of a successful tfm_c mg-run')
    spec = json.loads((run_dir / SPEC).read_text())
    _require(spec.get('kind') == 'injection' and spec.get('phase') == PHASE,
             f'{run_dir} is not a {PHASE} injection run')
    inputs = {n: P.sha256(run_dir / n) for n in RUN_INPUTS}
    _require(info['inputs_sha256'] == inputs == spec['inputs_sha256'],
             f'run inputs in {run_dir} changed after generation or the run')
    nb = int(spec['settings']['batches'])
    sps = {}
    for name in info['statepoints_sha256']:
        m = re.fullmatch(r'statepoint\.(\d+)\.h5', name)
        _require(m is not None, f'{run_dir / RUN_INFO}: unexpected statepoint name {name}')
        sps[int(m.group(1))] = name
    _require(sorted(sps) == list(range(1, nb + 1)),
             f'{run_dir / RUN_INFO} records statepoints {sorted(sps)}, expected 1..{nb}')
    paths, shas = {}, {}
    for b, name in sps.items():
        p = run_dir / name
        sha = P.sha256(p)
        _require(sha == info['statepoints_sha256'][name], f'{p} differs from the run record')
        paths[b], shas[b] = p, sha
    return info, spec, paths, shas


def _batch_values(paths: dict, spec: dict, nb: int) -> tuple[dict, dict]:
    """Per tally and score the per-batch flat values (batch, flat) from the
    cumulative statepoint sums (x_b = SUM_b - SUM_(b-1); OpenMC adds each
    batch's mean per source particle), and the identity checks against the
    final SUM and SUM_SQ (max relative difference to the abs-max)."""
    import h5py
    sums = {}
    for b in range(1, nb + 1):
        with h5py.File(paths[b], 'r') as f:
            for name, t in spec['tallies'].items():
                g = f[f'tallies/tally {t["id"]}']
                _require(int(g['n_realizations'][()]) == b,
                         f'{paths[b]}: tally {t["id"]} has {int(g["n_realizations"][()])} '
                         f'realizations, expected {b}')
                sums.setdefault(name, []).append(np.array(g['results'][()][:, :, 0]))
                if b == nb:
                    sums.setdefault(f'{name}#sumsq', np.array(g['results'][()][:, :, 1]))
    out, checks = {}, {}
    for name, t in spec['tallies'].items():
        cum = np.stack(sums[name])                               # (batch, flat, score)
        x = np.diff(np.concatenate([np.zeros_like(cum[:1]), cum]), axis=0)
        sq = sums[f'{name}#sumsq']
        scale = max(float(np.max(np.abs(sq))), 1e-300)
        checks[name] = float(np.max(np.abs((x ** 2).sum(axis=0) - sq)) / scale)
        out[name] = {s: x[:, :, j].copy() for j, s in enumerate(t['scores'])}
    bad = {k: v for k, v in checks.items() if not v <= INJ_BATCH_SUMSQ_RTOL}
    _require(not bad, f'per-batch values do not reproduce the statepoint SUM_SQ: {bad}')
    return out, checks


def inject_export(run_dir, out_dir) -> Path:
    """An injection run -> tfm_c_mg_injection.npz (per mesh M_: inj_*_mom
    mean, std and per-batch arrays, the source fraction, the mesh) +
    manifest.json (written last). The run's paths take the form of
    ``run_dir``."""
    given = run_dir
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (INJ_NPZ, MANIFEST))
    info, spec, paths, shas = _load_inject_run(run_dir)
    nb = int(spec['settings']['batches'])
    sp_path = paths[nb]
    meta, raw, reader, _ = _read(sp_path, spec)
    _require(info['openmc_binary']['version'] == meta['openmc_version'],
             'run binary version differs from the statepoint')
    st = spec['settings']
    _require(meta['seed'] == st['seed'] and meta['n_particles'] == st['particles']
             and meta['n_batches'] == st['batches'] and meta['n_realizations'] == nb
             and meta['run_mode'] == 'fixed source', 'statepoint budget differs from the spec')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(not reader or max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    batch, sumsq = _batch_values(paths, spec, nb)
    nf = int(spec['delayed_families'])
    arrays = _arrays(raw, spec, INJ_EXPORT, {})
    mean_check = {}
    for name, t in spec['tallies'].items():
        stems, src, dst = INJ_EXPORT[t['suffix']]
        prefix = spec['meshes'][t['mesh']]['prefix']
        sizes = _sizes(t, spec['meshes'], nf)
        for score, stem in stems.items():
            xb = batch[name][score]
            arrays[f'{prefix}{stem}_batch'] = np.stack([B.flat_to_array(xb[i], src, dst, sizes)
                                                        for i in range(nb)])
            mref = raw[name][score]['mean']
            mean_check[f'{prefix}{stem}'] = float(
                np.max(np.abs(xb.mean(axis=0) - mref)) / max(float(np.max(np.abs(mref))), 1e-300))
    bad = {k: v for k, v in mean_check.items() if not v <= 1e-12}
    _require(not bad, f'per-batch values do not reproduce the tally means: {bad}')
    ident = {}
    for key, m in spec['meshes'].items():
        p = m['prefix']
        arrays[f'{p}source_fraction'] = np.asarray(spec['injection']['source_fraction'][key])
        arrays[f'{p}mesh_dims'] = np.array(m['dims'], dtype=int)
        arrays[f'{p}mesh_lower_left'] = np.array(m['lower_left'], dtype=float)
        arrays[f'{p}mesh_upper_right'] = np.array(m['upper_right'], dtype=float)
        nu = arrays[f'{p}inj_nu_fission_mom_mean']
        rest = arrays[f'{p}inj_prompt_nu_fission_mom_mean'] + \
            arrays[f'{p}inj_delayed_nu_fission_mom_mean'].sum(axis=-1)
        ident[key] = {'nu_minus_prompt_minus_delayed_max_rel': float(
            np.max(np.abs(nu - rest)) / max(float(np.max(np.abs(nu))), 1e-300))}
    arrays['injection_group'] = np.array(int(spec['injection']['group']))
    arrays['injection_energy_eV'] = np.array(float(spec['injection']['energy_eV']))
    arrays['group_edges_eV'] = np.asarray(spec['injection']['group_edges_eV'], dtype=float)
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, False,
                                                            npz_name=INJ_NPZ)
    try:
        mapping = _mapping_check(reread, raw, spec, INJ_EXPORT, {})
        _require(rt['npz_max_abs_diff'] == 0 and not any(v != 0 for v in mapping.values()),
                 f'injection export checks failed: round trip {rt}, mapping {mapping}')
        man = {
            'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': INJ_PHASE,
            'task': INJ_TASK, 'kind': KIND_INJ, 'generation_date': P.now(),
            'campaign': spec['campaign'], 'case_name': spec['case_name'],
            'injection': spec['injection'],
            'statepoint': _rec_path(given, sp_path), 'statepoint_sha256': shas[nb],
            'statepoints_sha256': {str(b): shas[b] for b in sorted(shas)},
            'statepoint_metadata': meta,
            'run_dir': _rec_path(given, run_dir),
            'run_info': {'path': _rec_path(given, run_dir / RUN_INFO),
                         'sha256': P.sha256(run_dir / RUN_INFO)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec': {'path': _rec_path(given, run_dir / SPEC),
                     'sha256': P.sha256(run_dir / SPEC)},
            'openmc_run_binary': info['openmc_binary'],
            'openmc_clone_at_run': info.get('openmc_clone_at_run'),
            'cross_sections': info['cross_sections'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_host': info.get('host_record_start'),
            'run_wall_time_s': info.get('wall_time_s'),
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'deck_files': spec['deck_files'],
            'config': {k: spec['config'][k] for k in ('path', 'sha256', 'config_hash')},
            'material': {k: spec['material'][k] for k in ('path', 'sha256', 'config_hash')},
            'constants': spec['constants'], 'delayed_families': nf,
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_realizations',
                                             'seed')},
            'budget_source': spec['budget'].get('source'), 'budget_label': spec['budget'].get(
                'label'),
            'histories': meta['n_particles'] * meta['n_batches'],
            'meshes': spec['meshes'], 'mesh_bin_order': FLAT_INDEX,
            'tallies': spec['tallies'], 'normalization_basis': INJ_NORMALIZATION,
            'orientation': {'inj_nu_fission_mom': '(m, d, b)',
                            'inj_prompt_nu_fission_mom': '(m, d, b)',
                            'inj_delayed_nu_fission_mom': '(m, d, b, f)',
                            'inj_absorption_mom': '(m, d, b)',
                            '*_batch': '(batch, ...) per-batch means per source neutron'},
            'checks': {'reader_cross_check_max_abs_diff': reader,
                       'batch_sumsq_max_rel': sumsq, 'batch_mean_max_rel': mean_check,
                       'identities': ident},
            'kernel_export': {'file': INJ_NPZ, 'sha256': digests[INJ_NPZ], 'round_trip': rt,
                              'mapping_check': mapping},
            'tool': _tool_record(), 'code_snapshot_at_export': code_snapshot(),
        }
        finalize()
        P.write_atomic(out_dir / MANIFEST, _dumps(man))
    finally:
        cleanup()
    return out_dir / MANIFEST


def _open_inject_export(d: Path) -> tuple[dict, dict]:
    man = json.loads((d / MANIFEST).read_text())
    _require(man.get('kind') == KIND_INJ and man.get('phase') == INJ_PHASE,
             f'{d} is not a {INJ_PHASE} {KIND_INJ}')
    _require(P.sha256(d / INJ_NPZ) == man['kernel_export']['sha256'],
             f'{d / INJ_NPZ} differs from its manifest')
    with np.load(d / INJ_NPZ) as z:
        arrays = {k: z[k] for k in z.files}
    return man, arrays


def inject_assemble(export_dirs, out_dir, mesh_key=None) -> Path:
    """Join one injection export per energy group (every group exactly
    once; same config, material, deck, mesh and batch count) into the
    InjectionColumns arrays (module comment above): tfm_c_mg_injection_
    columns.npz + manifest.json (written last). The arrays are validated by
    constructing msrnoise.tfm.energy.InjectionColumns. Paths take the form
    of the arguments."""
    from msrnoise.tfm.energy import InjectionColumns
    given = list(export_dirs)
    _require(given, 'at least one injection export')
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (INJ_COLUMNS_NPZ, MANIFEST))
    recs = []
    for e in given:
        d = Path(e).resolve()
        man, arr = _open_inject_export(d)
        recs.append((e, d, man, arr))
    first = recs[0][2]
    G = int(first['injection']['n_groups'])
    for _, d, man, _ in recs:
        for k in ('config', 'material'):
            _require(man[k]['sha256'] == first[k]['sha256'], f'{d}: {k} differs from {recs[0][1]}')
        _require(man['deck_sha256'] == first['deck_sha256'], f'{d}: deck differs')
        _require(man['injection']['group_edges_eV'] == first['injection']['group_edges_eV'],
                 f'{d}: group edges differ')
        _require(man['budget']['n_batches'] == first['budget']['n_batches'],
                 f'{d}: batch count differs (the jackknife pairs batches)')
        _require(sorted(man['meshes']) == sorted(first['meshes']), f'{d}: meshes differ')
    groups = sorted(int(m['injection']['group']) for _, _, m, _ in recs)
    _require(groups == list(range(G)), f'injection groups {groups}: every group 0..{G - 1} '
             'exactly once')
    recs.sort(key=lambda r: int(r[2]['injection']['group']))
    if mesh_key is None:
        _require(len(first['meshes']) == 1, f'several meshes {sorted(first["meshes"])}: name one '
                 'with --mesh')
        mesh_key = next(iter(first['meshes']))
    _require(mesh_key in first['meshes'], f'mesh {mesh_key} not in the exports')
    mesh = first['meshes'][mesh_key]
    p = mesh['prefix']
    n, C = int(mesh['n_bins']), int(first['delayed_families'])
    T, J, nb = C + 1, G * n, int(first['budget']['n_batches'])
    sites = np.array([(b, g) for g in range(G) for b in range(n)], dtype=np.int64)
    mom = np.zeros((3, T, n, J))
    mom_sd = np.zeros((3, T, n, J))
    mom_b = np.zeros((nb, 3, T, n, J))
    ab = np.zeros((3, n, J))
    ab_sd = np.zeros((3, n, J))
    ab_b = np.zeros((nb, 3, n, J))
    nu = np.zeros((3, n, J))
    for g, (_, d, man, arr) in enumerate(recs):
        s = np.asarray(arr[f'{p}source_fraction'], dtype=float)
        _require(s.shape == (n,) and np.all(s > 0), f'{d}: source fraction of mesh {mesh_key}')
        cols = slice(g * n, (g + 1) * n)
        for stat, tgt, tab in (('mean', mom, ab), ('std', mom_sd, ab_sd)):
            tgt[:, 0, :, cols] = arr[f'{p}inj_prompt_nu_fission_mom_{stat}'] / s[None, None, :]
            dl = arr[f'{p}inj_delayed_nu_fission_mom_{stat}']           # (m, d, b, f)
            tgt[:, 1:, :, cols] = np.moveaxis(dl, -1, 1) / s[None, None, None, :]
            tab[:, :, cols] = arr[f'{p}inj_absorption_mom_{stat}'] / s[None, None, :]
        mom_b[:, :, 0, :, cols] = arr[f'{p}inj_prompt_nu_fission_mom_batch'] / s
        mom_b[:, :, 1:, :, cols] = np.moveaxis(arr[f'{p}inj_delayed_nu_fission_mom_batch'], -1,
                                               2) / s
        ab_b[:, :, :, cols] = arr[f'{p}inj_absorption_mom_batch'] / s
        nu[:, :, cols] = arr[f'{p}inj_nu_fission_mom_mean'] / s[None, None, :]
    edges = np.asarray(first['injection']['group_edges_eV'], dtype=float)
    P0 = mom[0].copy()
    cols = InjectionColumns(P0, mom, [tuple(x) for x in sites.tolist()], edges, absorption=ab,
                            label=f'tfm_c E3 injection columns ({mesh_key})')
    arrays = {'P': P0, 'moments': mom, 'moments_std': mom_sd, 'moments_batch': mom_b,
              'absorption': ab, 'absorption_std': ab_sd, 'absorption_batch': ab_b,
              'nu_fission_moments': nu, 'sites': sites, 'edges_eV': edges,
              'source_fraction': np.asarray(recs[0][3][f'{p}source_fraction'], dtype=float),
              'mesh_dims': np.array(mesh['dims'], dtype=int),
              'mesh_lower_left': np.array(mesh['lower_left'], dtype=float),
              'mesh_upper_right': np.array(mesh['upper_right'], dtype=float)}
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, False,
                                                            npz_name=INJ_COLUMNS_NPZ)
    try:
        _require(rt['npz_max_abs_diff'] == 0, f'columns round trip {rt}')
        nu_rel = float(np.max(np.abs(mom.sum(axis=1) - nu)) / max(float(np.max(np.abs(nu))),
                                                                   1e-300))
        man = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': INJ_PHASE,
               'task': INJ_TASK, 'kind': KIND_INJ_COLUMNS, 'generation_date': P.now(),
               'campaign': first['campaign'], 'case_name': first['case_name'],
               'mesh_key': mesh_key, 'mesh': mesh, 'n_groups': G, 'n_bins': n,
               'n_types': T, 'n_sites': J, 'n_batches': nb, 'delayed_families': C,
               'constants': first['constants'],
               'config': first['config'], 'material': first['material'],
               'deck_sha256': first['deck_sha256'],
               'exports': [{'path': _rec_path(e, d), 'group': int(m['injection']['group']),
                            'manifest_sha256': P.sha256(d / MANIFEST),
                            'npz_sha256': m['kernel_export']['sha256'],
                            'budget': m['budget'], 'budget_source': m['budget_source']}
                           for e, d, m, _ in recs],
               'layout': INJ_COLUMNS_LAYOUT, 'normalization_basis': INJ_NORMALIZATION,
               'injection_columns': cols.describe(),
               'checks': {'sum_over_types_vs_nu_fission_max_rel': nu_rel},
               'artifacts_sha256': digests, 'round_trip': rt,
               'tool': _tool_record(), 'code_snapshot': code_snapshot()}
        finalize()
        P.write_atomic(out_dir / MANIFEST, _dumps(man))
    finally:
        cleanup()
    return out_dir / MANIFEST


def _spec_kind(run_dir):
    """The kind of a tfm_c run directory's spec (None when unreadable)."""
    try:
        return json.loads((Path(run_dir) / SPEC).read_text()).get('kind')
    except (OSError, ValueError):
        return None


def load_injection_columns(d) -> tuple[dict, dict]:
    """(manifest, arrays) of an mg-inject-assemble output, the npz checked
    against its manifest."""
    d = Path(d)
    man = json.loads((d / MANIFEST).read_text())
    kind = (man.get('kind'), man.get('phase'))
    # TASK-20261207-02 E4b: the CE injection columns (inject-assemble) share the layout
    npz = {(KIND_INJ_COLUMNS, INJ_PHASE): INJ_COLUMNS_NPZ,
           (KIND_CE_INJ_COLUMNS, E4B_PHASE): CE_INJ_COLUMNS_NPZ}.get(kind)
    _require(npz is not None, f'{d} is not a {INJ_PHASE} {KIND_INJ_COLUMNS} (nor a {E4B_PHASE} '
             f'{KIND_CE_INJ_COLUMNS})')
    _require(P.sha256(d / npz) == man['artifacts_sha256'][npz],
             f'{d / npz} differs from its manifest')
    with np.load(d / npz) as z:
        arrays = {k: z[k] for k in z.files}
    return man, arrays


# ===================================================== P7: CE fixed-source kernel
#
# fixed-source (card TASK-20261002-02 P7, owner OD-3b 2026-10-04): the
# continuous-energy (CE) time-binned kernel of the TRIGA deck on the TFM-B
# meshes (R1, optionally A) from one fixed-source run whose t = 0 source is
# the UNION of the final source banks of TFM-B P3 eigenvalue exports (the
# reprov exports, which pin their statepoints by sha256), with the TFM-B P2
# fixed-source tallies and time edges (owner 2026-10-04: the P2 edges are
# kept). The run must use the build of the source exports (libopenmc sha256
# plus the printed commit; refused otherwise: an owner decision). Commands:
#   generate  run directory: deck geometry/materials (checked against the
#             exports' run inputs), settings = deck with run_mode fixed source,
#             the file source, create_fission_neutrons false, seed; source.h5
#             = the union bank at t = 0; tallies; tfm_c_ce_spec.json last
#   run       OpenMC (full path, OMP_NUM_THREADS set) with the CE library of
#             the exports (sha256 checked) -> run_info.json (host, threads,
#             build, wall time, histories/s, peak RSS, code snapshot)
#   export    one mesh -> tfm_c_ce_fixed_source_kernel.npz + manifest.json
#             (containment, (n,xn) secondaries, eigenvalue-vs-fixed-source
#             moment consistency z, the no-kernel share per source replica)
#   coverage  the coverage preflight: the histories that bring the P1
#             no-kernel share to the target (projection recorded)

CE_PHASE = 'TFM-C P7'
KIND_CE_FS = 'ce fixed-source kernel'
CE_SPEC = 'tfm_c_ce_spec.json'
CE_FS_NPZ = 'tfm_c_ce_fixed_source_kernel.npz'
CE_RUN_TOOL = 'tfm_c fixed-source run'
CE_RUN_INPUTS = (*P.RUN_INPUTS, 'source.h5')
CE_COVERAGE = 'coverage.json'
CE_SPEC_VERSION = 2              # TFM-C P7b4 D1: the spec names the build of record (v1: p7-r1)
CE_SOURCE_PRODUCER = ('TFM-B P3', 'eigenvalue export', 1)
CE_MESH_KEYS = ('A', 'R1')                     # TFM-B meshes of the P3 exports
CE_EXPORT_PREFIX = {'A': '', 'R1': 'r1_'}      # TFM-B npz prefix of a mesh
CE_TIME_EDGES = {'A': (-8, -1, 10), 'B': (-9, -1, 40)}   # tfm_b.fixed_source_generate (P2)
CE_TALLY_BASE = {'A': 30, 'R1': 40}
CE_MESH_TALLIES = {'fs_time_elem': (1, ('MeshBorn', 'Mesh', 'TimeA')),
                   'fs_mom_elem': (2, ('MeshBorn', 'Mesh', 'LifetimeMoment'))}
CE_GLOBAL_TALLIES = {'fs_time_glob': (33, ('TimeB',), ('nu-fission',)),
                     'fs_mom_glob': (34, ('LifetimeMoment',), ('nu-fission',)),
                     'fs_time_mom': (35, ('TimeB', 'LifetimeMoment'), ('nu-fission',)),
                     'fs_nxn': (36, (), ('(n,2n)', '(n,3n)', '(n,4n)'))}
CE_EXPORT = {'fs_time_elem': ('A', ('b', 'd', 'j'), ('d', 'b', 'j')),
             'fs_mom_elem': ('M', ('b', 'd', 'm'), ('m', 'd', 'b')),
             'fs_time_glob': ('hist_B', ('j',), ('j',)),
             'fs_mom_glob': ('global_moments', ('m',), ('m',)),
             'fs_time_mom': ('time_bin_moments_B', ('j', 'm'), ('m', 'j'))}
CE_FS_NORMALIZATION = ('per source particle of the fixed-source run (t = 0 sites: the union of '
                       'the final source banks of the source eigenvalue exports, each site with '
                       'its banked weight, sampled uniformly by the file source): M[d, b] = s_b '
                       'G[d, b] as in eigenvalue mode, s the union-bank birth distribution')
CE_COVERAGE_TARGET = 1e-3        # card P7 / P1 NO_KERNEL_SHARE_MAX
CE_COVERAGE_MARGIN = 0.8         # implementer: project the share to <= 0.8 x target
CE_CONSISTENCY_NOTE = ('as tools/tfm_b.py fixed_source_analyze (P2): fixed-source sigma is the '
                       'uncorrelated propagation of the M0/M1 (M2) tally sigmas (upper bound); '
                       'eigenvalue: the replica spread (se of the mean over the source exports, '
                       'and the sd of the lowest seed); z = difference / sqrt(sum of squares); '
                       'dominant element = argmax of the lowest-seed export M0 (P2: seed 1)')
# The (n,xn) convention notes of a CE kernel manifest, (per_time_bin_edges_B note,
# secondaries note), keyed by the run's secondary_birth_inheritance flag (TASK-20261011-01
# B121, REV-525e8dd-01). None: a version-1 run (p7-r1, the P3 build), whose notes stay byte
# for byte those of P7. A version-2 run comes from the build of record (export refuses a
# statepoint without its attribute), whose (n,xn) and split neutrons keep the lifetime clock
# (docs/TRIGA_OPENMC_TFM.md, "OpenMC secondary clock (TFM-C P7b1)") whatever the flag; the
# flag sets their birth point and cell (MeshBorn; P7b2 "The opt-in"; owner Q-H3-2). The
# version-2 secondaries notes also say what the count covers (B113, REV-702cac3-01; owner
# Q11: a note only, keys and values unchanged).
CE_FS_TB_BOUNDS = 'per time bin j: A_j t_lo,j <= sum over events in j of tau <= A_j t_hi,j'
CE_FS_MT_NOTE = ('secondary_neutrons_per_source_neutron = (n,2n) + 2 (n,3n) + 3 (n,4n) counts '
                 'MT 16, 17 and 37 only: other reactions with a neutron yield > 1 (e.g. MT 24, '
                 '41 and 5 in the TRIGA nuclides) are not counted')
CE_FS_NOTES_P3 = (CE_FS_TB_BOUNDS + '; an (n,xn) secondary has tau < t and can only push M1 '
                  'below the lower bound',
                  '(n,xn) secondaries restart p.lifetime() but not p.time(); their production '
                  'enters M_n with tau < t')
CE_FS_NOTES = {
    None: CE_FS_NOTES_P3,
    True: (CE_FS_TB_BOUNDS + '; (n,xn) and split secondaries keep the lifetime clock on the '
           'build of record (P7b1): their tau equals t, as for the t = 0 source neutrons, so '
           'they do not push M1 below the lower bound',
           '(n,xn) and split secondaries keep p.lifetime() as well as p.time() (the build of '
           'record, P7b1) and, with secondary_birth_inheritance on, the birth point and cell '
           'of the source neutron that started the chain (their MeshBorn is its element); '
           'their production enters M_n with tau = t; ' + CE_FS_MT_NOTE),
    False: (CE_FS_TB_BOUNDS + '; (n,xn) and split secondaries keep the lifetime clock on the '
            'build of record whatever the opt-in (P7b1): their tau equals t, as for the t = 0 '
            'source neutrons, so they do not push M1 below the lower bound',
            '(n,xn) and split secondaries keep p.lifetime() as well as p.time() (the build of '
            'record, P7b1; not controlled by the opt-in); with secondary_birth_inheritance off '
            'their birth point and cell are their own (their MeshBorn is the element of the '
            '(n,xn) or split site); their production enters M_n with tau = t; '
            + CE_FS_MT_NOTE),
}


def _ce_source_exports(exports) -> list:
    """The source eigenvalue exports, sorted by seed: each a TFM-B P3
    eigenvalue export whose npz and pinned statepoint match its manifest;
    together distinct seeds and statepoints with one deck, cross-section
    library, build and mesh set."""
    recs = []
    for e in exports:
        d = Path(e).resolve()
        mp = d / MANIFEST
        man = json.loads(mp.read_text())
        key = (man.get('phase'), man.get('kind'), man.get('artifact_schema_version'))
        _require(key == CE_SOURCE_PRODUCER, f'{d}: producer {key} is not {CE_SOURCE_PRODUCER}')
        _require('pooled_from' not in man, f'{d}: a pooled export (TASK-20261121-03 P1d) holds no '
                 'source bank of its own; pass the runs\' exports')
        npz_sha = P.sha256(d / B.NPZ)
        _require(npz_sha == (man.get('artifacts_sha256') or {}).get(B.NPZ),
                 f'{d / B.NPZ} differs from its manifest')
        sp_named = Path(man['statepoint'])   # recorded as the manifest names it
        sp = sp_named.expanduser()           # REV-b488f93-02: a scrubbed record names ~
        _require(sp.is_file(), f'{sp} (the statepoint {d} pins) is missing')
        _require(P.sha256(sp) == man['statepoint_sha256'],
                 f'{sp} differs from the sha256 {man["statepoint_sha256"]} that {d} pins')
        rb = man.get('openmc_run_binary') or {}
        recs.append({'dir': str(d), 'manifest_sha256': P.sha256(mp), 'npz_sha256': npz_sha,
                     'seed': int(man['budget']['seed']), 'statepoint': str(sp_named),
                     'statepoint_sha256': man['statepoint_sha256'], 'manifest': man,
                     'build': {'libopenmc_sha256': (rb.get('libopenmc') or {}).get('sha256'),
                               'commit_hash_printed': rb.get('commit_hash_printed')}})
    _require(recs, 'no source exports')
    recs.sort(key=lambda r: r['seed'])
    seeds = [r['seed'] for r in recs]
    _require(len(set(seeds)) == len(seeds), f'source export seeds not distinct: {seeds}')
    sps = [r['statepoint_sha256'] for r in recs]
    _require(len(set(sps)) == len(sps), 'source export statepoints not distinct')
    first = recs[0]['manifest']
    for r in recs[1:]:
        m = r['manifest']
        for what, get in (('deck', lambda x: x['deck_sha256']),
                          ('cross sections', lambda x: x['cross_sections']['sha256']),
                          ('meshes', lambda x: {k: {f: v[f] for f in ('dims', 'lower_left',
                                                                       'upper_right', 'id')}
                                                for k, v in x['meshes'].items()}),
                          ('geometry/materials inputs',
                           lambda x: {n: x['run_inputs_sha256'][n]
                                      for n in ('geometry.xml', 'materials.xml')})):
            _require(get(m) == get(first), f'{r["dir"]}: {what} differ from {recs[0]["dir"]}')
        _require(r['build'] == recs[0]['build'],
                 f'{r["dir"]}: build {r["build"]} differs from {recs[0]["build"]}')
    _require(all(recs[0]['build'].values()), f'source exports name no build: {recs[0]["build"]}')
    return recs


def _ce_mesh_cells(r: np.ndarray, mesh: dict) -> np.ndarray:
    """Flat RegularMesh bin of positions r (n, 3) (FLAT_INDEX); -1 outside."""
    dims = np.asarray(mesh['dims'], dtype=int)
    ll, ur = np.asarray(mesh['lower_left'], float), np.asarray(mesh['upper_right'], float)
    ijk = np.floor((r - ll) / (ur - ll) * dims).astype(int)
    inside = np.all((ijk >= 0) & (ijk < dims), axis=1)
    flat = ijk[:, 0] + dims[0] * (ijk[:, 1] + dims[1] * ijk[:, 2])
    return np.where(inside, flat, -1)


def ce_fs_tallies(meshes: dict, keys, edges_a, edges_b) -> dict:
    """The TFM-B P2 fixed-source tallies (tools/tfm_b.py FS_TALLIES) per mesh
    key, with the TFM-B filter ids, plus the global time/moment and (n,xn)
    tallies; collision estimator throughout."""
    out = {}
    for key in keys:
        mesh = meshes[key]
        fid = dict(zip(('MeshBorn', 'Mesh'), B.MESH_FILTER_IDS[key]))
        for suffix, (off, kinds) in CE_MESH_TALLIES.items():
            filters = []
            for k in kinds:
                if k in ('MeshBorn', 'Mesh'):
                    filters.append({'type': k, 'id': fid[k], 'mesh': key,
                                    'n_bins': mesh['n_bins']})
                elif k == 'LifetimeMoment':
                    filters.append({'type': k, 'id': B.LM_FILTER_ID, 'order': MOMENT_ORDER})
                else:
                    filters.append({'type': 'Time', 'id': B.TIME_A_FILTER_ID,
                                    'edges': [float(x) for x in edges_a]})
            out[f'{key}_{suffix}'] = {'id': CE_TALLY_BASE[key] + off, 'mesh': key,
                                      'suffix': suffix, 'filters': filters,
                                      'scores': ['nu-fission'], 'estimator_xml': 'collision',
                                      'estimator_expected': 'collision'}
    for name, (tid, kinds, scores) in CE_GLOBAL_TALLIES.items():
        filters = []
        for k in kinds:
            if k == 'LifetimeMoment':
                filters.append({'type': k, 'id': B.LM_FILTER_ID, 'order': MOMENT_ORDER})
            else:
                filters.append({'type': 'Time', 'id': B.TIME_B_FILTER_ID,
                                'edges': [float(x) for x in edges_b]})
        out[name] = {'id': tid, 'mesh': None, 'suffix': name, 'filters': filters,
                     'scores': list(scores), 'estimator_xml': 'collision',
                     'estimator_expected': 'collision'}
    return out


def _ce_source_exports_banked(exports) -> list:
    """TASK-20261121-03 P1a, --source-exports: the source eigenvalue exports with their final
    banks by sha256. An export whose manifest records a final_bank file (a run with separate
    source points: tools/tfm_b_p3.py export copies them into the export) gives that file,
    checked against its sha256; any other gives the source_bank of its pinned statepoint (as
    --exports). The other rules are _ce_source_exports' (producer, npz, distinct seeds, one
    deck, library, mesh set and build), checked without the statepoints of banked exports."""
    recs = []
    for e in exports:
        d = Path(e).resolve()
        man = json.loads((d / MANIFEST).read_text())
        key = (man.get('phase'), man.get('kind'), man.get('artifact_schema_version'))
        _require(key == CE_SOURCE_PRODUCER, f'{d}: producer {key} is not {CE_SOURCE_PRODUCER}')
        _require('pooled_from' not in man, f'{d}: a pooled export (TASK-20261121-03 P1d) holds no '
                 'source bank of its own; pass the runs\' exports')
        npz_sha = P.sha256(d / B.NPZ)
        _require(npz_sha == (man.get('artifacts_sha256') or {}).get(B.NPZ),
                 f'{d / B.NPZ} differs from its manifest')
        fb = man.get('final_bank')
        if fb:
            bank_path = d / fb['file']
            _require(bank_path.is_file(), f'{bank_path} (the final bank {d} records) is missing')
            _require(P.sha256(bank_path) == fb['sha256'],
                     f'{bank_path} differs from the sha256 {fb["sha256"]} that {d} records')
            bank = {'kind': 'final bank file (separate source point)', 'path': str(bank_path),
                    'sha256': fb['sha256'], 'batch': fb.get('batch')}
        else:       # REV-b488f93-02: a scrubbed record names the statepoint under ~
            sp = Path(man['statepoint']).expanduser()
            _require(sp.is_file(), f'{sp} (the statepoint {d} pins) is missing')
            _require(P.sha256(sp) == man['statepoint_sha256'],
                     f'{sp} differs from the sha256 {man["statepoint_sha256"]} that {d} pins')
            bank = {'kind': 'statepoint source_bank', 'path': str(sp),
                    'sha256': man['statepoint_sha256'], 'batch': None}
        rb = man.get('openmc_run_binary') or {}
        recs.append({'dir': str(d), 'manifest_sha256': P.sha256(d / MANIFEST),
                     'npz_sha256': npz_sha, 'seed': int(man['budget']['seed']),
                     'statepoint': man['statepoint'], 'statepoint_sha256': man['statepoint_sha256'],
                     'bank': bank, 'manifest': man,
                     'build': {'libopenmc_sha256': (rb.get('libopenmc') or {}).get('sha256'),
                               'commit_hash_printed': rb.get('commit_hash_printed')}})
    _require(recs, 'no source exports')
    recs.sort(key=lambda r: r['seed'])
    seeds = [r['seed'] for r in recs]
    _require(len(set(seeds)) == len(seeds), f'source export seeds not distinct: {seeds}')
    banks = [r['bank']['sha256'] for r in recs]
    _require(len(set(banks)) == len(banks), 'source export final banks not distinct')
    first = recs[0]['manifest']
    for r in recs[1:]:
        m = r['manifest']
        for what, get in (('deck', lambda x: x['deck_sha256']),
                          ('cross sections', lambda x: x['cross_sections']['sha256']),
                          ('meshes', lambda x: {k: {f: v[f] for f in ('dims', 'lower_left',
                                                                       'upper_right', 'id')}
                                                for k, v in x['meshes'].items()}),
                          ('geometry/materials inputs',
                           lambda x: {n: x['run_inputs_sha256'][n]
                                      for n in ('geometry.xml', 'materials.xml')})):
            _require(get(m) == get(first), f'{r["dir"]}: {what} differ from {recs[0]["dir"]}')
        _require(r['build'] == recs[0]['build'],
                 f'{r["dir"]}: build {r["build"]} differs from {recs[0]["build"]}')
    _require(all(recs[0]['build'].values()), f'source exports name no build: {recs[0]["build"]}')
    return recs


def _source_point_owners(recs: list, pins: list, what: str = '--source-points') -> list:
    """REV-b488f93-01 (TASK-20261121-03 P1a; P1d REV-1acb8d6-01 also for --from-source-points,
    `what` naming the option): each --source-points file must be one of the
    given --source-exports' own source points: its sha256 listed in that export's manifest
    source_points.files_sha256 (the run record's sha256, copied by tools/tfm_b_p3.py export).
    Returns, per pin in order, the owning export (dir, manifest sha256, seed, listed name);
    refuses a file no given export lists and a file pinned twice."""
    listed = {}
    for r in recs:
        for name, sha in ((r['manifest'].get('source_points') or {})
                          .get('files_sha256') or {}).items():
            listed.setdefault(sha, {'dir': r['dir'], 'manifest_sha256': r['manifest_sha256'],
                                    'seed': r['seed'], 'name': name})
    shas = [sha for _, sha in pins]
    _require(len(set(shas)) == len(shas), f'{what}: a file is pinned twice ({shas})')
    out = []
    for q, sha in pins:
        _require(sha in listed, f'{what} {q}: sha256 {sha} is not a source point of '
                 f'the given --source-exports {[r["dir"] for r in recs]} (their manifests\' '
                 'source_points.files_sha256)')
        out.append(dict(listed[sha]))
    return out


def _parse_pins(items, what: str) -> list:
    """PATH=SHA256 items -> [(Path, sha256)], each file present with that sha256."""
    out = []
    for it in items or ():
        path, sep, sha = str(it).rpartition('=')
        _require(sep and path and re.fullmatch(r'[0-9a-f]{64}', sha) is not None,
                 f'{what} {it!r}: write PATH=SHA256 (64 lowercase hex digits)')
        q = Path(path).expanduser().resolve()
        _require(q.is_file(), f'{what} {q} not found')
        got = P.sha256(q)
        _require(got == sha, f'{what} {q}: sha256 {got} is not the pinned {sha}')
        out.append((q, sha))
    return out


SUBSET_KEY_RULE = ('site j of a file is drawn when sha256(f"{seed}:{file sha256}:{j}") is among '
                   'the N smallest keys of that file (bytes order): N sites without replacement, '
                   'a pseudo-random subset fixed by the seed and the file bytes, independent of '
                   'numpy; indices kept in ascending (bank) order')


def subset_indices(n_sites: int, n_take: int, seed: int, file_sha256: str) -> np.ndarray:
    """TASK-20261121-03 P1d item 4: the indices of n_take of n_sites sites without
    replacement, by SUBSET_KEY_RULE (ascending int64)."""
    import hashlib
    _require(0 < n_take <= n_sites, f'--subset-sites {n_take}: the file holds {n_sites} sites')
    keys = [hashlib.sha256(f'{int(seed)}:{file_sha256}:{j}'.encode()).digest()
            for j in range(n_sites)]
    order = sorted(range(n_sites), key=keys.__getitem__)
    return np.sort(np.asarray(order[:n_take], dtype=np.int64))


def ce_fs_generate(exports, out_dir, meshes=('R1',), particles=None, batches=None, seed=None,
                   label=None, birth_inheritance=None, build_record=None, build_name=None,
                   source_exports=None, born=None, source_points=None, subset_sites=None,
                   from_source_points=None, subset_seed=None) -> Path:
    """CE fixed-source run directory: source.h5 = the union of the final source
    banks of the source exports (seed order) at t = 0, every other site field
    preserved; geometry.xml/materials.xml from the deck, equal to the exports'
    run inputs; settings = deck settings with run_mode fixed source, particles,
    batches, seed, the file source, create_fission_neutrons false (inactive
    removed; temperature and resonance settings kept, as tools/tfm_b.py P2),
    then (TFM-C P7b4 D1) the opt-in line <secondary_birth_inheritance>
    true|false</...> added under the one-element rule (birth_inheritance
    'on'/'off', required); the P2 fixed-source tallies on `meshes`;
    tfm_c_ce_spec.json last, a version-2 spec whose expected build is the
    build of record named by build_record (sha256 BUILD_RECORD_SHA256)."""
    import h5py
    import openmc
    _require(birth_inheritance in ('on', 'off'),
             f'--birth-inheritance on|off is required (got {birth_inheritance!r})')
    pins = resolve_build_pins(build_name, build_record, allow_tacc=True)
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (*CE_RUN_INPUTS, CE_SPEC))
    _require(particles is not None and batches is not None and seed is not None,
             'set --particles, --batches and --seed (the coverage preflight sets the histories)')
    ns, nb, sd = _posint(particles, 'particles'), _posint(batches, 'batches'), _posint(seed, 'seed')
    keys = [k for k in CE_MESH_KEYS if k in set(meshes)]
    _require(keys and len(keys) == len(set(meshes)),
             f'meshes {list(meshes)}: choose from {list(CE_MESH_KEYS)}')
    # TASK-20261121-03 P1a opt-ins: --source-exports, --born prompt, --source-points
    _require((exports is None) != (source_exports is None),
             'pass exactly one of --exports and --source-exports')
    _require(born in (None, 'prompt'), f'--born {born!r}: only prompt')
    _require(not source_points or source_exports is not None,
             '--source-points needs --source-exports (the exports that hold them)')
    # TASK-20261121-03 P1d item 4: --subset-sites N --from-source-points FILE=SHA256...
    # --subset-seed S (all three together; born types kept)
    subset = (subset_sites, from_source_points, subset_seed)
    _require(all(x is None for x in subset) or all(x is not None for x in subset),
             '--subset-sites, --from-source-points and --subset-seed go together')
    subset_on = subset_sites is not None
    if subset_on:
        _require(source_exports is not None, '--subset-sites needs --source-exports (the '
                 'exports whose runs wrote the source points)')
        _require(not source_points, '--subset-sites and --source-points are exclusive')
        _require(born is None, '--subset-sites keeps every born type (no --born)')
        _require(isinstance(subset_seed, int) and not isinstance(subset_seed, bool)
                 and subset_seed >= 0, f'--subset-seed {subset_seed!r}: a non-negative integer')
        _posint(subset_sites, 'subset-sites')
    opted = (source_exports is not None or born is not None or bool(source_points)
             or subset_on)
    recs = (_ce_source_exports(exports) if source_exports is None
            else _ce_source_exports_banked(source_exports))
    sp_pins = _parse_pins(source_points, '--source-points') if source_points else []
    sp_owners = _source_point_owners(recs, sp_pins) if sp_pins else []
    sub_pins = _parse_pins(from_source_points, '--from-source-points') if subset_on else []
    if subset_on:
        _require(sub_pins, '--from-source-points: no file')
        shas = [sha for _, sha in sub_pins]
        _require(len(set(shas)) == len(shas), '--from-source-points: a file is listed twice (by '
                 'sha256); the subsets must come from distinct files')
    # REV-1acb8d6-01: each subset file is one of the given --source-exports' own source points
    sub_owners = (_source_point_owners(recs, sub_pins, what='--from-source-points')
                  if sub_pins else [])
    man0 = recs[0]['manifest']
    deck = Path(man0['deck_dir']).expanduser()
    _require(P.deck_sha256(deck) == man0['deck_sha256'], f'deck {deck} changed since the export')
    for n in ('geometry.xml', 'materials.xml'):
        _require(P.sha256(deck / n) == man0['run_inputs_sha256'][n],
                 f'deck {n} differs from the source runs\' input')
    meshes_spec = {k: dict(man0['meshes'][k]) for k in keys}
    ea, eb = (B.time_edges(*CE_TIME_EDGES[x]) for x in ('A', 'B'))
    banks, per = [], []
    if sub_pins:        # --subset-sites: N sites of each listed file, in the given order
        for (q, sha), owner in zip(sub_pins, sub_owners):
            with h5py.File(q, 'r') as f:
                full = f['source_bank'][()]
            idx = subset_indices(len(full), int(subset_sites), subset_seed, sha)
            bank = full[idx]
            banks.append(bank)
            per.append({'file': str(q), 'sha256': sha, 'n_sites_in_file': int(len(full)),
                        'n_sites': int(len(bank)), 'indices_sha256': _bytes_sha256(
                            idx.astype('<i8').tobytes()),
                        'indices_first': idx[:5].tolist(),
                        'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
                        'total_weight': float(np.sum(bank['wgt'])), 'export': owner})
    elif sp_pins:       # --source-points: the listed files, in the given order
        for (q, sha), owner in zip(sp_pins, sp_owners):
            with h5py.File(q, 'r') as f:
                bank = f['source_bank'][()]
            banks.append(bank)
            per.append({'file': str(q), 'sha256': sha, 'n_sites': int(len(bank)),
                        'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
                        'total_weight': float(np.sum(bank['wgt'])), 'export': owner})
    else:
        for r in recs:
            path = Path(r['bank']['path'] if source_exports is not None
                        else r['statepoint']).expanduser()
            with h5py.File(path, 'r') as f:
                bank = f['source_bank'][()]
            banks.append(bank)
            row = {'seed': r['seed'], 'statepoint': r['statepoint'],
                   'statepoint_sha256': r['statepoint_sha256'], 'n_sites': int(len(bank)),
                   'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
                   'total_weight': float(np.sum(bank['wgt']))}
            if source_exports is not None:
                row['bank'] = r['bank']
            per.append(row)
    _require(all(b.dtype == banks[0].dtype for b in banks), 'source bank dtypes differ')
    bank = np.concatenate(banks)
    selection = None
    if opted:
        selection = {'source_exports_mode': ('final banks (--source-exports)'
                                             if source_exports is not None else
                                             'statepoint banks (--exports)'),
                     'source_points': ([{'file': str(q), 'sha256': sha, 'export': owner}
                                        for (q, sha), owner in zip(sp_pins, sp_owners)]
                                       or None),
                     'born': born, 'n_sites_before_selection': int(len(bank))}
        if subset_on:       # TASK-20261121-03 P1d: opt-in keys only
            selection['subset'] = {
                'n_per_file': int(subset_sites), 'seed': int(subset_seed),
                'files': [dict(r) for r in per], 'rule': SUBSET_KEY_RULE,
                'indices_sha256_definition': 'sha256 of the drawn indices as little-endian int64, '
                                             'ascending',
                'born_types': 'kept (every site of the subset, prompt- and delayed-born)',
                'disjointness': 'within a file the draw is without replacement; files are '
                                'distinct by sha256'}
            # REV-b488f93-03: n_sites_before_selection is the drawn count here; this is the
            # union of the listed files before the draw
            selection['n_sites_in_files'] = int(sum(r['n_sites_in_file'] for r in per))
        if born == 'prompt':
            keep = np.asarray(bank['delayed_group']) == 0
            selection.update(kept=int(np.count_nonzero(keep)),
                             dropped=int(np.count_nonzero(~keep)),
                             rule='keep delayed_group == 0 (prompt-born) sites only')
            _require(selection['kept'] > 0, '--born prompt keeps no site')
            bank = bank[keep]
            rr0 = np.stack([bank['r']['x'], bank['r']['y'], bank['r']['z']], axis=1)
            outside = {k: int(np.count_nonzero(_ce_mesh_cells(rr0, meshes_spec[k]) < 0))
                       for k in keys}
            selection['sites_outside_tallied_meshes'] = outside
            _require(not any(outside.values()),
                     f'--born prompt: kept sites outside the tallied meshes {outside}')
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [openmc.SourceParticle(r=tuple(s['r']), u=tuple(s['u']), E=float(s['E']), time=0.0,
                                   wgt=float(s['wgt']), delayed_group=int(s['delayed_group']),
                                   surf_id=int(s['surf_id']), particle=int(s['particle']))
             for s in bank]
    tmp_src = out_dir / 'source.h5.partial'
    openmc.write_source_file(parts, tmp_src)
    with h5py.File(tmp_src, 'r') as f:
        attrs = {k: (v.tolist() if hasattr(v, 'tolist') else
                     v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        back = f['source_bank'][()]
    same = {fld: bool(np.array_equal(back[fld], bank[fld])) for fld in bank.dtype.names
            if fld != 'time'}
    if 'version' not in attrs or not all(same.values()) or np.any(back['time'] != 0.0) \
            or len(back) != len(bank):
        tmp_src.unlink()
        raise ValueError(f'source.h5 does not preserve the union bank: {same}, attrs {attrs}')
    for name in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / name, out_dir / name)
        _require(P.sha256(deck / name) == P.sha256(out_dir / name),
                 f'copy of {name} differs from the deck')
    src = ET.fromstring(B._xml_tostring(openmc.FileSource('source.h5').to_xml_element()))
    # FileSource resolves the path against the Python cwd; the run executes
    # with cwd = the run directory, so name the file relative to it
    if src.get('file') is not None:
        src.set('file', 'source.h5')
    elif src.find('file') is not None:
        src.find('file').text = 'source.h5'
    else:
        raise ValueError('cannot locate the file name in the FileSource XML element')
    dset = ET.parse(deck / 'settings.xml').getroot()
    _require(dset.find('seed') is None, 'deck settings already set <seed>; refusing to override')
    B._write_settings(deck / 'settings.xml', out_dir / 'settings.xml',
                      {'run_mode': 'fixed source', 'particles': ns, 'batches': nb,
                       'seed': sd, 'create_fission_neutrons': 'false'},
                      remove=('inactive',), replace={'source': src})
    opt = write_opt_in(out_dir / 'settings.xml', birth_inheritance)
    spec = {'artifact_schema_version': CE_SPEC_VERSION, 'phase': CE_PHASE, 'task': TASK,
            'kind': 'fixed source', 'energy_mode': 'continuous-energy',
            'deck_dir': str(deck), 'deck_sha256': man0['deck_sha256'],
            'deck_sha256_definition': man0['deck_sha256_definition'],
            'meshes': meshes_spec, 'mesh_bin_order': FLAT_INDEX,
            'time_edges': {'A': [float(x) for x in ea], 'B': [float(x) for x in eb]},
            'time_edges_source': ('tools/tfm_b.py fixed_source_generate (TFM-B P2): A = '
                                  'time_edges(-8, -1, 10) (0, 1e-8..0.1 s at 10/decade), B = '
                                  'time_edges(-9, -1, 40); owner 2026-10-04: P7 keeps the P2 '
                                  'edges'),
            'settings_changes': {'run_mode': 'fixed source', 'particles': ns, 'batches': nb,
                                 'seed': sd, 'inactive': 'removed',
                                 'source': 'file source.h5 (t = 0 sites, the union bank)',
                                 'create_fission_neutrons': 'false', 'output/tallies': 'false',
                                 'kept': 'deck temperature_* and resonance_scattering',
                                 OPT_IN_TAG: OPT_IN_TEXT[birth_inheritance]},
            'secondary_birth_inheritance': birth_inheritance == 'on',
            'settings_opt_in': dict(opt, base_settings_sha256=opt['src_sha256'],
                                    note='the base is the settings.xml the P7 (version-1) '
                                         'generate writes; the final file adds the one line'),
            'settings': {'run_mode': 'fixed source', 'energy_mode': 'continuous-energy',
                         'particles': ns, 'batches': nb, 'seed': sd},
            'budget': {'particles': ns, 'batches': nb, 'histories_total': ns * nb,
                       'label': label},
            'score_semantics': B.SCORE_SEMANTICS,
            'normalization_basis_fixed_source': CE_FS_NORMALIZATION,
            'delayed_families': B.DELAYED_FAMILIES,
            'cross_sections_expected': dict(man0['cross_sections'],
                                            note='the source exports\' library index; the run '
                                                 'refuses another sha256'),
            'expected_build': dict({k: pins[k] for k in BUILD_KEYS},
                                   build_record=pins['build_record'],
                                   openmc_v_output=pins['openmc_v_output'],
                                   note='version 2 (TFM-C P7b4 D1): the build of record named '
                                        'explicitly (--build-record names the P7b2 build, '
                                        '--build necluster names NECLUSTER_BUILD); run refuses '
                                        'an executable, libopenmc (resolved by ldd in the run '
                                        'environment) or printed commit other than these'),
            'source_exports_build': recs[0]['build'],
            'source_exports': [{k: r[k] for k in ('dir', 'manifest_sha256', 'npz_sha256', 'seed',
                                                   'statepoint', 'statepoint_sha256')}
                               for r in recs]}
    if build_name == TACC_BUILD_NAME:     # TASK-20261121-03 P1t3 (only the tacc spec gains it)
        spec['expected_build'].update(build_name=TACC_BUILD_NAME, build=TACC_BUILD_LABEL,
                                      source=pins['source'])
    spec['tallies'] = ce_fs_tallies(meshes_spec, keys, ea, eb)
    spec['tally_memory'] = tally_layout(spec)
    _, tl = build_tallies(spec)
    tl.export_to_xml(str(out_dir / 'tallies.xml'))
    tmp_src.replace(out_dir / 'source.h5')
    rr = np.stack([bank['r']['x'], bank['r']['y'], bank['r']['z']], axis=1)
    cols = {}
    for k in keys:
        cell = _ce_mesh_cells(rr, meshes_spec[k])
        cols[k] = {'columns_with_sites': int(np.unique(cell[cell >= 0]).size),
                   'sites_outside': int(np.count_nonzero(cell < 0))}
    if opted:
        spec['source_selection'] = dict(selection, from_banks=per)
        if source_exports is not None:
            spec['source_exports_mode'] = 'final banks'
            for row, r in zip(spec['source_exports'], recs):
                row['bank'] = r['bank']
    spec['source_file'] = {
        'path': str((out_dir / 'source.h5').resolve()), 'sha256': P.sha256(out_dir / 'source.h5'),
        'n_sites': int(len(bank)), 'composition': 'union of the source exports\' final banks, '
        'concatenated in seed order' if not opted else (
            (f'{int(subset_sites)} sites drawn from each listed source point (seed '
             f'{subset_seed}), in the given order' if sub_pins else
             'union of the listed source points, in the given order' if sp_pins else
             'union of the source exports\' final banks, concatenated in seed order')
            + ('; prompt-born sites only (delayed_group == 0)' if born == 'prompt' else '')),
        'from_statepoints': per,
        'statepoint_sha256': [p.get('statepoint_sha256') for p in per], 'attrs': attrs,
        'fields_preserved': same, 'time': 'all 0.0',
        'delayed_sites': int(np.count_nonzero(bank['delayed_group'] > 0)),
        'total_weight': float(np.sum(bank['wgt'])),
        'coverage': B.source_bank_coverage(bank, meshes_spec), 'columns': cols}
    spec['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in CE_RUN_INPUTS}
    spec['generated'] = P.now()
    spec['tool'] = _tool_record()
    spec['code_snapshot'] = code_snapshot()
    P.write_atomic(out_dir / CE_SPEC, _dumps(spec))
    return out_dir / CE_SPEC


def ce_fs_run(run_dir, openmc_binary, cross_sections=None) -> Path:
    """Run openmc_binary (full path, OMP_NUM_THREADS set) with cwd = run_dir
    and OPENMC_CROSS_SECTIONS = the library whose sha256 the spec expects.
    The build rule follows the spec version: version 1 (P7, p7-r1) refuses
    a build (libopenmc sha256 + printed commit) other than the source
    exports'; version 2 (P7b4 D1) refuses an executable sha256, libopenmc
    sha256 (the library ldd resolves in this environment) or printed commit
    other than the spec's expected build (the build of record).
    stdout+stderr -> run_stdout.log; run_info.json last."""
    run_dir = Path(run_dir).resolve()
    _require(Path(openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    _require(os.environ.get('OMP_NUM_THREADS'), 'set OMP_NUM_THREADS (recorded)')
    spec = json.loads((run_dir / CE_SPEC).read_text())
    _require(spec.get('phase') == CE_PHASE and spec.get('kind') == 'fixed source',
             f'{run_dir} is not a {CE_PHASE} fixed-source run directory')
    version = spec.get('artifact_schema_version')
    _require(version in (1, 2), f'{run_dir}: spec version {version!r} is not 1 or 2')
    binary = B.binary_provenance(openmc_binary)
    if version == 1:
        got = {'libopenmc_sha256': (binary.get('libopenmc') or {}).get('sha256'),
               'commit_hash_printed': binary.get('commit_hash_printed')}
        want = {k: spec['expected_build'][k] for k in got}
        _require(got == want, f'build {got} is not the source exports\' build {want}: stop for '
                 'the owner (rebuild that commit into a separate prefix, or accept a cross-build '
                 'binding through a gate record)')
    else:
        got = binary_values(binary)
        want = {k: spec['expected_build'][k] for k in BUILD_KEYS}
        _require(got == want, f'build {got} is not the build of record {want} (spec version 2; '
                 f'differs in {[k for k in BUILD_KEYS if got[k] != want[k]]})')
    missing = [n for n in _ce_run_inputs(spec) if not (run_dir / n).is_file()]
    _require(not missing, f'inputs missing in {run_dir}: {missing}')
    inputs = {n: P.sha256(run_dir / n) for n in _ce_run_inputs(spec)}
    _require(inputs == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    xs = P.cross_section_library(cross_sections, run_dir)
    _require(xs['sha256'] == spec['cross_sections_expected']['sha256'],
             f'cross sections {xs["path"]} (sha256 {xs["sha256"]}) are not the source exports\' '
             f'library ({spec["cross_sections_expected"]["sha256"]})')
    old = sorted(p.name for p in run_dir.iterdir() if p.name.startswith('statepoint.')
                 or p.name in (RUN_INFO, RUN_LOG, 'summary.h5', 'tallies.out'))
    _require(not old, f'{run_dir} already holds run outputs ({old}); outputs are append-only')
    host0 = host_record()
    snap = code_snapshot()
    started, t0 = P.now(), time.monotonic()
    env = dict(os.environ, OPENMC_CROSS_SECTIONS=xs['path'])
    with open(run_dir / RUN_LOG, 'w') as log:
        rc = subprocess.run([binary['path']], cwd=run_dir, stdout=log, stderr=subprocess.STDOUT,
                            env=env).returncode
    wall = time.monotonic() - t0
    raw = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    st = spec['settings']
    hist = int(st['particles']) * int(st['batches'])
    info = {'tool': CE_RUN_TOOL, 'phase': CE_PHASE, 'task': TASK, 'run_dir': str(run_dir),
            'command': [binary['path']], 'cwd': str(run_dir), 'returncode': rc,
            'started': started, 'finished': P.now(), 'wall_time_s': wall,
            'histories_total': hist, 'histories_per_s_wall': hist / wall if wall > 0 else None,
            'host': platform.node(), 'host_record_start': host0,
            'loadavg_end': (list(os.getloadavg()) if hasattr(os, 'getloadavg') else None),
            'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
            'OPENMC_CROSS_SECTIONS': xs['path'], 'cross_sections': xs,
            'openmc_binary': binary, 'build_check': {'got': got, 'expected': want,
                                                     'equal': True, 'spec_version': version},
            'inputs_sha256': inputs,
            'statepoints_sha256': {p.name: P.sha256(p)
                                   for p in sorted(run_dir.glob('statepoint.*.h5'))},
            'peak_rss_children_bytes': raw * 1024,
            'openmc_clone_at_run': P.openmc_clone_context(),
            'code_snapshot': snap, 'tool_record': _tool_record()}
    P.write_atomic(run_dir / RUN_INFO, _dumps(info))
    _require(rc == 0 and info['statepoints_sha256'],
             f'OpenMC exited with {rc} and {len(info["statepoints_sha256"])} statepoint(s); see '
             f'{run_dir / RUN_LOG}')
    return run_dir / RUN_INFO


def _ce_load_run(run_dir: Path):
    """run_info.json + spec of a CE fixed-source run directory, checked
    against the files present; (info, spec, statepoint path, sha256)."""
    info = json.loads((run_dir / RUN_INFO).read_text())
    _require(info.get('tool') == CE_RUN_TOOL and info.get('returncode') == 0,
             f'{run_dir / RUN_INFO} is not the record of a successful {CE_RUN_TOOL}')
    spec = json.loads((run_dir / CE_SPEC).read_text())
    _require(spec.get('phase') == CE_PHASE and spec.get('kind') == 'fixed source',
             f'{run_dir} is not a {CE_PHASE} fixed-source run')
    inputs = {n: P.sha256(run_dir / n) for n in _ce_run_inputs(spec)}
    _require(info['inputs_sha256'] == inputs == spec['inputs_sha256'],
             f'run inputs in {run_dir} changed after generation or the run')
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir / RUN_INFO} records {len(sps)} statepoints')
    sp_path = run_dir / sps[0]
    sp_sha = P.sha256(sp_path)
    _require(sp_sha == info['statepoints_sha256'][sps[0]], f'{sp_path} differs from the run record')
    return info, spec, sp_path, sp_sha


def _ce_sizes(t: dict, spec: dict) -> dict:
    sizes = {'m': N_MOMENTS}
    for f in t['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            sizes['b' if f['type'] == 'MeshBorn' else 'd'] = spec['meshes'][f['mesh']]['n_bins']
        elif f['type'] == 'Time':
            sizes['j'] = len(f['edges']) - 1
    return sizes


def _ratio_sigma(n1, s1, n0, s0) -> float:
    return abs(n1 / n0) * math.sqrt((s1 / n1) ** 2 + (s0 / n0) ** 2)


def _two_sigma_or_none(a, b, sa, sb) -> dict:
    """tfm_b.two_sigma_test, unchanged when the replica spread sb exists (two or more source
    exports); with one source export (sb None, REV-b488f93-03) no test: z and pass None."""
    if sb is not None:
        return B.two_sigma_test(a, b, sa, sb)
    return {'difference': a - b, 'sigma': None, 'z': None, 'pass': None,
            'criterion': 'not tested: one source export gives no replica spread'}


def _ce_consistency(M, Ms, recs: list, mesh_key: str) -> dict:
    """Eigenvalue-vs-fixed-source moment consistency on one mesh (the P2
    fixed_source_analyze definitions): global and dominant-element mean
    times, and the global M2/M0 (diagnostic), each with z against the replica
    mean (se) and against the lowest-seed export (sd)."""
    key = f'{CE_EXPORT_PREFIX[mesh_key]}nu_fission_mom_mean'
    em = []
    for r in recs:
        with np.load(Path(r['dir']) / B.NPZ) as z:
            em.append(np.asarray(z[key], dtype=float))
    em0 = em[0][0]
    hot = np.unravel_index(int(np.argmax(em0)), em0.shape)
    agg = {'global': B.aggregate([float(a[1].sum() / a[0].sum()) for a in em]),
           'dominant_element': B.aggregate([float(a[1][hot] / a[0][hot]) for a in em]),
           'second_moment_global': B.aggregate([float(a[2].sum() / a[0].sum()) for a in em])}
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
                     'vs_replica_mean_se': _two_sigma_or_none(v, a['mean'], s, a['se']),
                     'vs_lowest_seed_sd': _two_sigma_or_none(v, a['values'][0], s, a['sd']),
                     'unit': 's^2' if name == 'second_moment_global' else 's'}
    out['second_moment_global']['note'] = 'diagnostic: the second moment weights the long tail'
    out['dominant_element_index'] = {'dest': int(hot[0]), 'born': int(hot[1]),
                                     'M0_share_lowest_seed': float(em0[hot] / em0.sum())}
    out['sum_M0_fixed_source'] = float(M[0].sum())
    out['sum_M0_eigen_replicas'] = B.aggregate([float(a[0].sum()) for a in em])
    out['z'] = {n: out[n]['vs_replica_mean_se']['z'] for n in fs}
    out['definition'] = CE_CONSISTENCY_NOTE
    out['recorded_not_gated'] = 'card P7: the consistency z is recorded'
    return out


def _no_kernel_share(m0_fs: np.ndarray, recs: list, mesh_key: str) -> dict:
    """Per source export: the production share in elements with export M0 > 0
    but no fixed-source M0 (msrnoise.tfm.validate.bind_fixed_source), and the
    part of it in columns without any union-bank site."""
    key = f'{CE_EXPORT_PREFIX[mesh_key]}nu_fission_mom_mean'
    has = m0_fs > 0
    col = m0_fs.sum(axis=0) > 0
    out = {}
    for r in recs:
        with np.load(Path(r['dir']) / B.NPZ) as z:
            m0 = np.asarray(z[key][0], dtype=float)
        miss = (m0 > 0) & ~has
        out[str(r['seed'])] = {'share': float(m0[miss].sum() / m0.sum()),
                               'n_elements': int(miss.sum()),
                               'share_in_columns_without_fixed_source_production':
                                   float(m0[:, ~col].sum() / m0.sum())}
    return out


def ce_fs_export(run_dir, mesh_key, out_dir, source_exports=None) -> Path:
    """The CE fixed-source kernel of one mesh (A or R1):
    tfm_c_ce_fixed_source_kernel.npz (A, M, hist_B, global_moments,
    time_bin_moments_B with mean/std, the time edges and the mesh descriptor)
    and manifest.json last (containment, (n,xn) secondaries, eigenvalue-vs-
    fixed-source consistency, no-kernel share per source export)."""
    import openmc
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (CE_FS_NPZ, MANIFEST))
    info, spec, sp_path, sp_sha = _ce_load_run(run_dir)
    _require(mesh_key in spec['meshes'], f'mesh {mesh_key} not tallied in {run_dir}')
    version = spec.get('artifact_schema_version')
    _require(version in (1, 2), f'{run_dir}: spec version {version!r} is not 1 or 2')
    opt_attr = None
    if version == 2:   # TFM-C P7b4 D1: the statepoint attribute against the spec's opt-in
        opt_attr = statepoint_opt_in(sp_path)
        _require(opt_attr is not None, f'{sp_path} has no {OPT_IN_TAG} attribute: not a '
                 'statepoint of the build of record; refused (not of record)')
        _require(isinstance(spec.get('secondary_birth_inheritance'), bool)
                 and opt_attr['on'] == spec['secondary_birth_inheritance'],
                 f'{sp_path}: {OPT_IN_TAG} = {opt_attr["value"]} but the spec asks for '
                 f'{spec.get("secondary_birth_inheritance")}; refused (not of record)')
    sub = dict(spec, meshes={mesh_key: spec['meshes'][mesh_key]},
               tallies={n: t for n, t in spec['tallies'].items() if t['mesh'] in (None, mesh_key)})
    meta, raw, reader, _ = B.read_statepoint(sp_path, sub)
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:
        runtime = {str(k): float(v) for k, v in dict(sp.runtime).items()}
        em = sp._f['energy_mode'][()] if 'energy_mode' in sp._f else None
    energy_mode = em.decode() if isinstance(em, bytes) else str(em)
    _require(energy_mode == 'continuous-energy', f'{sp_path}: energy mode {energy_mode!r}')
    meta['runtime_s'], meta['energy_mode'] = runtime, energy_mode
    _require(info['openmc_binary']['version'] == meta['openmc_version'],
             'run binary version differs from the statepoint')
    st = spec['settings']
    _require(meta['seed'] == st['seed'] and meta['n_particles'] == st['particles']
             and meta['n_batches'] == st['batches'] and meta['run_mode'] == 'fixed source',
             'statepoint budget or run mode differs from the spec')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(not reader or max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    kern, idx = {}, {}
    for name, t in sub['tallies'].items():
        if t['suffix'] not in CE_EXPORT:
            continue
        stem, src, dst = CE_EXPORT[t['suffix']]
        sizes = _ce_sizes(t, sub)
        idx[name] = (stem, B.flat_index(src, dst, sizes).ravel())
        for stat in ('mean', 'std'):
            kern[f'{stem}_{stat}'] = B.flat_to_array(raw[name]['nu-fission'][stat], src, dst,
                                                     sizes)
    mesh = spec['meshes'][mesh_key]
    ea, eb = np.asarray(spec['time_edges']['A']), np.asarray(spec['time_edges']['B'])
    kern['edges_A_s'], kern['edges_B_s'] = ea, eb
    kern['mesh_dims'] = np.array(mesh['dims'], dtype=int)
    kern['mesh_lower_left'] = np.array(mesh['lower_left'], dtype=float)
    kern['mesh_upper_right'] = np.array(mesh['upper_right'], dtype=float)
    A, M, Ms = kern['A_mean'], kern['M_mean'], kern['M_std']
    hB, Mg, TM = kern['hist_B_mean'], kern['global_moments_mean'], kern['time_bin_moments_B_mean']
    lo, hi = eb[:-1], eb[1:]
    tb_note, sec_note = CE_FS_NOTES[None if version == 1 else bool(opt_attr['on'])]
    with np.errstate(divide='ignore', invalid='ignore'):
        tb = {'TM0_vs_hist_max_rel': float(np.max(np.abs(TM[0] - hB)[hB > 0] / hB[hB > 0]))
              if np.any(hB > 0) else 0.0,
              'M1_below_lower_max_rel': float(np.max(np.where(hB > 0, (hB * lo - TM[1])
                                                              / np.where(hB > 0, TM[1], 1),
                                                              -np.inf))),
              'M1_above_upper_max_rel': float(np.max(np.where(hB > 0, (TM[1] - hB * hi)
                                                              / np.where(hB > 0, TM[1], 1),
                                                              -np.inf))),
              'n_bins_below_lower_bound': int(np.count_nonzero(hB * lo - TM[1]
                                                               > 1e-12 * np.abs(TM[1]))),
              'note': tb_note}
    cont = {'per_element_edges_A': B.containment(A, ea, M[0], M[1], M[2]),
            'global_edges_B': B.containment(hB, eb, Mg[0], Mg[1], Mg[2]),
            'per_time_bin_edges_B': tb,
            'sum_A_over_M0_global_edges_A': float(A.sum() / M[0].sum()),
            'acceptance_sum_A_vs_M0_rtol': 1e-12,
            'note': 'card P7: sum A = M0 to <= 1e-12 elementwise; bounds as P1 (1e-10)'}
    cont['pass'] = bool(cont['per_element_edges_A']['pass'] and cont['global_edges_B']['pass'])
    cont['sum_A_vs_M0_le_1e-12'] = bool(
        cont['per_element_edges_A']['sum_A_vs_M0_max_rel'] <= 1e-12
        and cont['global_edges_B']['sum_A_vs_M0_max_rel'] <= 1e-12)
    nxn = {s: float(raw['fs_nxn'][s]['mean'][0]) for s in CE_GLOBAL_TALLIES['fs_nxn'][2]}
    nxn_sd = {s: float(raw['fs_nxn'][s]['std'][0]) for s in CE_GLOBAL_TALLIES['fs_nxn'][2]}
    secondaries = {'reaction_rates_per_source_neutron': nxn, 'std': nxn_sd,
                   'secondary_neutrons_per_source_neutron': nxn['(n,2n)'] + 2 * nxn['(n,3n)']
                   + 3 * nxn['(n,4n)'],
                   'note': sec_note}
    # TASK-20261121-03 P1a: a --source-exports spec is validated by its banks; source_exports
    # relocates the exports (same manifests by sha256, checked below)
    dirs = (list(source_exports) if source_exports is not None
            else [r['dir'] for r in spec['source_exports']])
    recs = (_ce_source_exports_banked(dirs) if spec.get('source_exports_mode') == 'final banks'
            else _ce_source_exports(dirs))
    _require([r['manifest_sha256'] for r in recs] ==
             [r['manifest_sha256'] for r in spec['source_exports']],
             'the source exports changed since generation')
    cons = _ce_consistency(M, Ms, recs, mesh_key)
    cover = _no_kernel_share(M[0], recs, mesh_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, kern, False,
                                                            npz_name=CE_FS_NPZ)
    try:
        mapping = {}
        for name, (stem, ii) in idx.items():
            for stat in ('mean', 'std'):
                flat = raw[name]['nu-fission'][stat]
                rebuilt = np.full(flat.shape, np.nan)
                rebuilt[ii] = np.asarray(reread[f'{stem}_{stat}']).ravel()
                mapping[f'{stem}_{stat}'] = float(np.max(np.abs(rebuilt - flat)))
        _require(rt['npz_max_abs_diff'] == 0 and not any(v != 0 for v in mapping.values()),
                 f'kernel export checks failed: round trip {rt}, mapping {mapping}')
        m0, m1, m2 = (float(x) for x in Mg)
        res = {
            'artifact_schema_version': version, 'phase': CE_PHASE, 'task': TASK,
            'kind': KIND_CE_FS, 'generation_date': P.now(), 'mesh_key': mesh_key,
            'meshes': {mesh_key: mesh}, 'mesh_bin_order': FLAT_INDEX,
            'energy_mode': 'continuous-energy',
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / RUN_INFO), 'sha256': P.sha256(run_dir / RUN_INFO)},
            'run_inputs_sha256': info['inputs_sha256'],
            'spec_sha256': P.sha256(run_dir / CE_SPEC),
            'spec': {'path': str(run_dir / CE_SPEC), 'sha256': P.sha256(run_dir / CE_SPEC)},
            'openmc_run_binary': info['openmc_binary'],
            'openmc_python_package': P.python_package(),
            'cross_sections': info['cross_sections'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_host': info.get('host_record_start'),
            'run_wall_time_s': info.get('wall_time_s'),
            'run_histories_per_s_wall': info.get('histories_per_s_wall'),
            'run_peak_rss_children_bytes': info.get('peak_rss_children_bytes'),
            'deck_dir': spec['deck_dir'], 'deck_sha256': spec['deck_sha256'],
            'source_file': spec['source_file'], 'source_exports': spec['source_exports'],
            'reader_cross_check_max_abs_diff': reader,
            'histories': meta['n_particles'] * meta['n_batches'],
            'containment': cont, 'per_time_bin_edges_B': tb, 'secondaries': secondaries,
            'eigenvalue_consistency': cons, 'no_kernel_share_preview': {
                'per_source_export_seed': cover,
                'max': max(v['share'] for v in cover.values()),
                'limit': CE_COVERAGE_TARGET,
                'note': 'the definition of msrnoise.tfm.validate.bind_fixed_source; the P1 '
                        'binding check itself is python -m msrnoise.tfm --fixed-source'},
            'normalization_basis': CE_FS_NORMALIZATION, 'convention': FS_CONVENTION,
            'time_edges_source': spec['time_edges_source'],
            'kernel_export': {'file': CE_FS_NPZ, 'sha256': digests[CE_FS_NPZ],
                              'layout': FS_LAYOUT, 'flat_mesh_index': FLAT_INDEX,
                              'round_trip': rt, 'mapping_check': mapping},
            'sanity': {'global_T_hat_s': m1 / m0, 'global_R_hat': m0 * m2 / (2 * m1 ** 2),
                       'sum_M0': float(M[0].sum()), 'sum_A_over_M0': float(A.sum() / M[0].sum())},
            'tool': _tool_record(), 'code_snapshot_at_export': code_snapshot(),
        }
        if version == 2:
            res.update(build_record=spec['expected_build']['build_record'],
                       secondary_birth_inheritance=bool(opt_attr['on']),
                       statepoint_opt_in_attribute=opt_attr,
                       build_check={'run': info.get('build_check'),
                                    'expected_build': {k: spec['expected_build'][k]
                                                       for k in BUILD_KEYS}})
        text = _dumps(res)
        site_run = _json_or_none(run_dir / FS_SITE_RUN)      # TASK-20261121-03 P1a site run
        if site_run is not None and site_run.get('site') == 'necluster':
            res['run_site'], res['run_site_label'] = 'necluster', site_run.get('site_label')
            text = _ms()._scrub_identity_text(_dumps(res))[0]
        if site_run is not None and site_run.get('site') == TACC_SITE:     # P1t3
            res['run_site'], res['run_site_label'] = TACC_SITE, site_run.get('site_label')
            text = _dumps(res)          # P1t4b: no scrub on the node (nor at fetch, TASK-20261126-02)
        finalize()
        P.write_atomic(out_dir / MANIFEST, text)
    finally:
        cleanup()
    return out_dir / MANIFEST


def _json_or_none(path):
    """A JSON object from path, None when the file is absent."""
    return json.loads(Path(path).read_text()) if Path(path).is_file() else None


def ce_fs_coverage(exports, out_dir, mesh_key='R1', pilot=None, target=CE_COVERAGE_TARGET,
                   margin=CE_COVERAGE_MARGIN, particles=None, rate=None) -> Path:
    """The coverage preflight of the P1 no-kernel share (card P7: <= 1e-3).

    Model: share_r(N) = floor_r + (share_r(N_p) - floor_r) (N_p/N)^alpha per
    source export r, where floor_r is r's production in columns without a
    union-bank site (unreachable from the t = 0 source at any N), share_r(N_p)
    is measured on a pilot kernel export (`pilot`, N_p its histories) and
    alpha is the last local slope of the eigenvalue proxy: the share of
    replica r's production in elements that the union of k other replicas
    (k x 1e6 active histories) leaves empty, mean over r and subsets, k = 1..R-1.
    N_required: the smallest N with max_r share_r(N) <= margin x target. With
    `rate` (histories/s at the run's thread count) the projected wall time."""
    import h5py
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (CE_COVERAGE,))
    import itertools
    recs = _ce_source_exports(exports)
    key = f'{CE_EXPORT_PREFIX[mesh_key]}nu_fission_mom_mean'
    m0 = {}
    for r in recs:
        with np.load(Path(r['dir']) / B.NPZ) as z:
            m0[r['seed']] = np.asarray(z[key][0], dtype=float)
    seeds = sorted(m0)
    n_act = {s: int(r['manifest']['budget']['n_particles'] * r['manifest']['budget'][
        'n_realizations']) for s, r in zip(seeds, recs)}
    _require(len(set(n_act.values())) == 1, f'replica budgets differ: {n_act}')
    n1 = next(iter(n_act.values()))
    proxy = []
    for k in range(1, len(seeds)):
        vals = []
        for s in seeds:
            for comb in itertools.combinations([o for o in seeds if o != s], k):
                cov = np.zeros(m0[s].shape, dtype=bool)
                for o in comb:
                    cov |= m0[o] > 0
                vals.append(float(m0[s][(m0[s] > 0) & ~cov].sum() / m0[s].sum()))
        proxy.append({'k': k, 'histories': k * n1, 'mean': float(np.mean(vals)),
                      'min': float(np.min(vals)), 'max': float(np.max(vals)), 'n': len(vals)})
    slopes = [math.log(a['mean'] / b['mean']) / math.log(b['histories'] / a['histories'])
              for a, b in zip(proxy[:-1], proxy[1:])]
    _require(slopes, 'need at least three source exports for the proxy slope')
    alpha = slopes[-1]
    banks = []
    for r in recs:
        with h5py.File(Path(r['statepoint']).expanduser(), 'r') as f:
            banks.append(f['source_bank'][()])
    bank = np.concatenate(banks)
    mesh = recs[0]['manifest']['meshes'][mesh_key]
    cell = _ce_mesh_cells(np.stack([bank['r']['x'], bank['r']['y'], bank['r']['z']], 1), mesh)
    has = np.zeros(int(mesh['n_bins']), dtype=bool)
    has[cell[cell >= 0]] = True
    floor = {str(s): float(m0[s][:, ~has].sum() / m0[s].sum()) for s in seeds}
    res = {'phase': CE_PHASE, 'task': TASK, 'kind': 'ce fixed-source coverage preflight',
           'generated': P.now(), 'mesh_key': mesh_key, 'target': target, 'margin': margin,
           'criterion': f'max over source exports of the projected share <= {margin} x {target}',
           'source_exports': [{k: r[k] for k in ('dir', 'manifest_sha256', 'seed',
                                                  'statepoint_sha256')} for r in recs],
           'eigenvalue_proxy': {'per_k': proxy, 'local_slopes': slopes, 'alpha': alpha,
                                'definition': 'share of replica r production in elements that '
                                              'the union of k other replicas leaves empty'},
           'union_bank': {'n_sites': int(len(bank)), 'columns_with_sites': int(has.sum())},
           'floor_columns_without_sites': floor, 'model': ce_fs_coverage.__doc__}
    if pilot is not None:
        pman = json.loads((Path(pilot) / MANIFEST).read_text())
        _require(pman.get('phase') == CE_PHASE and pman.get('kind') == KIND_CE_FS
                 and pman.get('mesh_key') == mesh_key, f'{pilot}: not a {mesh_key} CE kernel')
        with np.load(Path(pilot) / CE_FS_NPZ) as z:
            mfs = np.asarray(z['M_mean'][0], dtype=float)
        n_p = int(pman['histories'])
        meas = _no_kernel_share(mfs, recs, mesh_key)
        target_eff = margin * target
        need = {}
        for s in seeds:
            sh = meas[str(s)]['share']
            fl = floor[str(s)]
            _require(sh > fl, f'seed {s}: pilot share {sh} not above its floor {fl}')
            _require(fl < target_eff, f'seed {s}: the floor {fl} alone exceeds {target_eff}')
            need[str(s)] = n_p * ((sh - fl) / (target_eff - fl)) ** (1.0 / alpha)
        n_req = max(need.values())
        res['pilot'] = {'dir': str(Path(pilot).resolve()),
                        'manifest_sha256': P.sha256(Path(pilot) / MANIFEST), 'histories': n_p,
                        'measured': meas,
                        'proxy_at_pilot_histories': float(np.interp(
                            n_p, [p['histories'] for p in proxy], [p['mean'] for p in proxy])),
                        'run_histories_per_s_wall': pman.get('run_histories_per_s_wall'),
                        'run_peak_rss_children_bytes': pman.get('run_peak_rss_children_bytes')}
        res['projection'] = {'histories_required_per_seed': need, 'histories_required': n_req,
                             'alpha': alpha}
        if particles is not None:
            nb = int(math.ceil(n_req / int(particles)))
            res['projection'].update(particles=int(particles), batches=nb,
                                     histories=int(particles) * nb)
            pred = {str(s): floor[str(s)] + (meas[str(s)]['share'] - floor[str(s)])
                    * (n_p / (int(particles) * nb)) ** alpha for s in seeds}
            res['projection']['predicted_share_per_seed'] = pred
            res['projection']['predicted_share_max'] = max(pred.values())
        r_ = rate if rate is not None else pman.get('run_histories_per_s_wall')
        if r_:
            h = res['projection'].get('histories', n_req)
            res['projection'].update(rate_histories_per_s=float(r_),
                                     wall_time_projected_s=float(h / float(r_)))
    out_dir.mkdir(parents=True, exist_ok=True)
    res['tool'] = _tool_record()
    P.write_atomic(out_dir / CE_COVERAGE, _dumps(res))
    return out_dir / CE_COVERAGE


# ============================================================ P6b: V7/V8 gates
#
# mg-gates scores the preregistered V7/V8 gates (card TASK-20261002-02, P6) on
# the exports of one campaign (no transport). Everything below is fixed
# before the first scoring run: the card's thresholds, the owner decisions of
# 2026-10-05 (O1; family scope per gate with the Holm-Sidak step-down) and
# the implementer's choices (IMPLEMENTER_CHOICES), recorded in every output.

GATES_PHASE = 'TFM-C P6b'
KIND_GATES = 'mg campaign gates'
GATES_JSON, GATES_NPZ = 'gates.json', 'gates_arrays.npz'
GATES_NAMES = (GATES_JSON, GATES_NPZ, MANIFEST)
GATE_LEVEL = 0.99                 # family-wise confidence of every gate (1 % false-fail)
PARAM_TOL = 1e-12                 # V7: beta_hat = beta, lambda_hat = lambda (relative)
V7_N_SCALARS = 5                  # V7 scalars: P4 MC-vs-exact rule, Sidak over 5
FIELD_SCOPE = 'gate'              # owner 2026-10-05: the family is every gate point of a gate
FIELD_PROCEDURE = 'holm_sidak'    # owner 2026-10-05: Holm-Sidak step-down within it
FIELD_MIN_R = 10
# O1 (owner 2026-10-05): V8 element-moment z with the replica-scatter se; the card's
# normal-theory thresholds 3.3 ("at most 1 %") and 5 ("none") mapped to the same
# two-sided tail probabilities under t(R - 1) = t(9): 4.81 and 12.4 (the owner's values)
O1_RULE = {'se_source': 'replica', 'rel_se_max': 0.10, 'z_share': 4.81, 'share_max': 0.01,
           'z_none': 12.4, 'normal_thresholds': (3.3, 5.0), 'R': 10}
INFORMATIVE_SE = 5.0              # V8: transport - diffusion > 5 se somewhere in the band
TAIL_SE = 1e-3                    # card: the series truncation tail <= 1e-3 x se
SERIES_TERMS = 2 ** 17            # transfers and continuous responses (analytical default)
MOMENT_TERMS = 2 ** 20            # V8 element moments (the tail check below)
MOMENT_TERMS_CHECK = 2 ** 18      # tail estimate |M(2^20) - M(2^18)|
SERIES_CHECK_TERMS = 2 ** 15      # truncation estimate of the 2^17 responses and transfers
# the V8 FV identity (REV-1c8c250-01) must hold to rounding, else the run is invalid
IDENTITY_PRED_RTOL = 1e-12        # |pred - (TFM_2m - FV)| / max|TFM_2m - FV|
IDENTITY_T2_RTOL = 1e-8           # |T2_fv - T2_series| / T2_series at every point
KERNEL_KW = {'grouping': 'pooled', 'normalization': 'critical', 'kernel_policy': 'two_moment',
             'delayed_kernel': 'element', 'absorption_kernel': 'two_moment'}
SHAPE_SOURCE = 'own'              # card: gates use per-replica own shapes
V8_SOURCE_CM = (0.0, 10.0)
V8_DETECTORS_CM = tuple((10.0 * j, 10.0 * (j + 1)) for j in range(10))
OWNER_DECISIONS = {
    'O1': 'V8 element-moment z uses the replica-scatter se; thresholds mapped to t(9): at most '
          '1 % of elements with relative se < 10 % have |z| > 4.81, and none > 12.4 (post-results '
          'clarification; the diagnostics existed)',
    'family_scope': 'per gate, Holm-Sidak step-down over all 13 x m points of a gate (gate-level '
                    'false-fail held at 1 %)',
    'O2': 'V7 beta_hat from the track-length ratio delayed_nu_fission_global / sum(<mesh>_'
          'nu_fission_tl)',
    'O3': 'V7 and V8 fixed-source runs share seed 101: their kernels are never pooled (each '
          'campaign uses its own kernel only, for reports)',
    'date': '2026-10-05',
    'REV-1c8c250-01': 'owner 2026-10-06: the V8 FV comparison is recorded as an identity of '
                      'V8.field_series_tfm (its predicted deviation telescopes to TFM_2m - FV, '
                      'so it cannot pass or fail on its own): kind identity, identity_of, not a '
                      'passing gate, with the FV evidence reported beside it; no new gate after '
                      'results'}
IMPLEMENTER_CHOICES = {
    'scoring_path': 'tools/tfm_c.py mg-gates (the card P6 paths: the MG tool, the registry and '
                    'the analytical series; run_tfm and its schema are untouched)',
    'omega': 'the 61-point reporting grid 1e-2..1e4 rad/s; gate points the 13 preregistered '
             'gate omegas (by value)',
    'kernel': 'pooled grouping, critical normalization, two_moment eigenvalue-moment kernels '
              'with shape_source own, delayed_kernel element, two_moment absorption kernel',
    'V7_field_observable': 'closure-B absorption mode (uniform, one_group: exact in the 1-G '
                           'infinite medium) on the production detector of B1 against '
                           'g_uniform_1g x Sigma_a/phi0 (m = 1); births = N(s) x production '
                           'for closure B, so its T2 equals the production T2: reported, not a '
                           'second family member',
    'V7_reported': 'nu and source modes on B1 against the exact infinite-medium V0 forms '
                   '(Lambda = T); B4 (reflecting slab L = 20 cm) against the exact uniform '
                   'response and against it plus the series kernel-form term (transport series '
                   'TFM with two_moment kernels minus the exact response); the fixed-source '
                   'binned F against 1/(1 + sT) with the binning term',
    'V7_scalars': 'on B1, per replica: k_TFM = Perron root of K(0), T_hat = M1/M0 and R_hat = '
                  'M0 M2/(2 M1^2) of the total nu-fission moments, Lambda_TFM in the P3 '
                  'convention, beta_eff in the operator convention (one bin: equal to P3)',
    'V7_parameters': 'per replica: beta_hat on B1 and B4, lambda_hat = decay_rate / '
                     'delayed_nu_fission_global (the exported decay constant)',
    'V8_observables': 'nu mode (every production type) on x in [0, 10] cm; births detectors '
                      'on the ten 10-cm regions (the P6a CI partition), on X20 and X50; one '
                      'gate per comparison over both meshes (m = 20); births = N(s) x '
                      'production per bin for the nu mode, so production detectors would '
                      'repeat the births T2',
    'V8_series': 'transport series TFM on the same mesh with the same kernel form (two_moment '
                 'on the series per-birth moments, 2^20 modes; transfers 2^17)',
    'V8_fv': 'msrnoise FV (ManufacturedTFM.fv_response: noise_block + fission_forcing) on the '
             'TFM bins as cells; predicted TFM - FV = (X_T - X_D) + (TFM_exact - X_T) + '
             '(TFM_2m - TFM_exact) + (X_D - FV), X the continuous series (transport, '
             'diffusion), TFM_exact the mesh TFM with the exact element transfers: the sum '
             'telescopes to TFM_2m - FV, so the FV residual equals the series-gate '
             'difference (identical T2 to rounding): recorded as an identity of '
             'V8.field_series_tfm, not a gate (owner 2026-10-06, REV-1c8c250-01); the FV '
             'evidence is the X_D - FV term per mesh and its X20 -> X50 ratio',
    'V8_informativeness': '|X_T - X_D| > 5 se(K_MC) at some (omega, observable) of the 61-point '
                          'grid, per mesh (se: complex replica se)',
    'V8_moments': 'per-birth element moments G_n = M_n / s_b (s_b the exported birth '
                  'fraction) of the total nu-fission moments against the series, per (mesh, '
                  'moment); the gate needs all six sets',
    'V8_series_tail': 'tail estimate |M(2^20) - M(2^18)| (a 1/N^2 tail of M(2^20) is 1/15 of '
                      'it) <= 1e-3 x replica se on every element the O1 rule uses',
}


def _x_edges(mesh) -> np.ndarray:
    """Bin edges [cm] of a (n, 1, 1) x-mesh from x = 0."""
    _require(tuple(mesh.dims[1:]) == (1, 1) and float(mesh.lower_left[0]) == 0.0,
             f'mesh {mesh.key}: an (n, 1, 1) x-mesh from x = 0 is required')
    return np.linspace(0.0, float(mesh.upper_right[0]), int(mesh.dims[0]) + 1)


def _region(edges, lo, hi) -> np.ndarray:
    """Bin mask of [lo, hi] cm; the region must be aligned with the bin edges."""
    i0 = np.flatnonzero(np.abs(edges - lo) <= 1e-9 * edges[-1])
    i1 = np.flatnonzero(np.abs(edges - hi) <= 1e-9 * edges[-1])
    _require(i0.size == 1 and i1.size == 1 and i0[0] < i1[0],
             f'region [{lo:g}, {hi:g}] cm is not aligned with the mesh edges')
    m = np.zeros(edges.size - 1, dtype=bool)
    m[i0[0]:i1[0]] = True
    return m


def _split(rec: dict, prefix: str, arrays: dict) -> dict:
    """JSON part of a record; its ndarray values (size > 1) go to arrays as
    prefix_key."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, np.ndarray) and v.size > 1:
            arrays[f'{prefix}_{k}'] = v
            out[k] = f'-> {GATES_NPZ}:{prefix}_{k}'
        elif isinstance(v, dict):
            out[k] = _split(v, f'{prefix}_{k}', arrays)
        else:
            out[k] = v
    return out


def _band(tfm, k_rep, ref, omega, dets, modes, *, gated=None) -> dict:
    """The P4 Hotelling band rule with the owner's family scope and procedure."""
    return tfm.hotelling_band(k_rep, ref, omega, shape_source=SHAPE_SOURCE, family=GATE_LEVEL,
                              family_scope=FIELD_SCOPE, procedure=FIELD_PROCEDURE, gated=gated,
                              detectors=dets, modes=modes)


def _field_gate(band: dict) -> dict:
    """A field gate passes only when the band was gated (preregistered omegas,
    own shapes, R >= 10) and nothing was rejected."""
    ok = bool(band['gated'] and band['pass'])
    return {'pass': ok, 'gated': band['gated'], 'band_pass': band['pass'],
            'reported_only_reasons': band['reported_only_reasons'],
            'n_observables': band['family']['n_observables'],
            'n_points_family': band['family']['n_points_family'],
            'T2_critical_first_step': band['T2_critical'],
            'gate_T2_max': band['gate_T2_max'], 'n_rejected': band['n_rejected'],
            'overall_false_fail_sidak': band['family']['overall_false_fail_sidak'],
            'overall_false_fail_union_bound': band['family']['overall_false_fail_union_bound']}


def _fs_not_run(ctx, mesh) -> str:
    """The reason recorded in place of an absent fixed-source report (REV-53b2669-01): the
    gate record then never reads as if that report had run."""
    named = sorted(ctx['kernels'])
    if not named:
        return 'not run: the config names no fixed-source mesh'
    return f'not run: the config names the fixed-source meshes {named}, not {mesh}'


def _fs_report(tfm, kern, mesh, T, omega) -> dict:
    """Fixed-source binned F (one run, reported only): the raw uniform-in-bin
    and the M1-tilt (binned_moment) transforms of the run's histogram summed
    over the elements of ``mesh`` (edges A) and of the global histogram
    (edges B), against the exact infinite-medium kernel 1/(1 + sT) (the
    eigenvalue source is the flat fundamental, so the summed kernel is the
    infinite medium's), with the binning term (the same transforms of the
    exact exponential's bin masses, minus 1/(1 + sT)) and an approximate se
    from the per-bin tally std (bins treated as independent)."""
    from msrnoise.tfm import kernels as kn
    s_all = 1j * np.asarray(omega, dtype=float)
    exact = 1.0 / (1.0 + s_all * T)
    out = {}
    for label, a, sd, e, mom in (
            ('elements_edges_A', kern.load('nu_fission_time', mesh).sum(axis=(0, 1)),
             np.sqrt((kern.load('nu_fission_time', mesh, 'std') ** 2).sum(axis=(0, 1))),
             kern.time_edges['time'], kern.load('nu_fission_mom', mesh).sum(axis=(1, 2))),
            ('global_edges_B', kern.load('nu_fission_time_global', None),
             kern.load('nu_fission_time_global', None, 'std'), kern.time_edges['time_global'],
             kern.load('nu_fission_mom_global', None))):
        e = np.asarray(e, dtype=float)
        p = np.exp(-e[:-1] / T) - np.exp(-e[1:] / T)              # exact exponential bin masses
        m0, m1 = float(mom[0]), float(mom[1])
        f_raw = kn.binned(a[None], e)
        f_tilt = kn.binned_moment(a[None], e, np.array([m0]), np.array([m1]))
        x_raw = kn.binned(p[None], e)
        x_tilt = kn.binned_moment(p[None], e, np.array([p.sum()]), np.array([p.sum() * T]))
        rows = {k: np.empty(s_all.size, dtype=complex) for k in ('raw', 'tilt', 'xraw', 'xtilt')}
        se = np.empty(s_all.size)
        for i, s in enumerate(s_all):
            rows['raw'][i] = f_raw.F(s)[0]
            rows['tilt'][i] = f_tilt.F(s)[0]
            rows['xraw'][i] = x_raw.F(s)[0]
            rows['xtilt'][i] = x_tilt.F(s)[0]
            ph, _, _ = kn.bin_factors(s, e[:-1], e[1:])
            se[i] = float(np.sqrt(np.sum(sd ** 2 * np.abs(ph - rows['raw'][i]) ** 2)) / a.sum())
        rec = {'histories_share_in_first_bin_exact': float(p[0]),
               'mass_beyond_last_edge_exact': float(np.exp(-e[-1] / T)),
               'T_hat_fixed_source_s': m1 / m0, 'T_hat_over_T_minus_1': (m1 / m0) / T - 1.0}
        for k, lab in (('raw', 'binned'), ('tilt', 'binned_moment')):
            x = 'x' + k
            d = np.abs(rows[k] - exact)
            bt = np.abs(rows[x] - exact)
            mc = np.abs(rows[k] - rows[x])
            rec[lab] = {'max_abs_minus_exact': float(d.max()),
                        'max_binning_term': float(bt.max()),
                        'max_abs_minus_binned_exact': float(mc.max()),
                        'max_over_se_approx': float((mc / se).max()),
                        'omega_at_max_binning_term': float(omega[int(np.argmax(bt))])}
            out.setdefault('arrays', {})[f'{label}_{lab}_F'] = rows[k]
            out['arrays'][f'{label}_{lab}_binned_exact_F'] = rows[x]
        out['arrays'][f'{label}_se_approx'] = se
        out[label] = rec
    out['arrays']['exact_F'] = exact
    out['definition'] = ('F(s) of the summed histogram (uniform-in-bin, and M1-tilted to the '
                         "run's own M1/M0) against 1/(1 + sT); binning term = the same "
                         "transform of the exact exponential's bin masses minus 1/(1 + sT); "
                         'se_approx from the per-bin batch std, bins independent (one run, no '
                         'replicas; an understatement under generation correlation); reported '
                         'only (no single-run binned kernel enters a gate)')
    return out


def _v7(ctx) -> dict:
    """V7, 1-G infinite medium (card P6)."""
    tfm, an, c, dsets = ctx['tfm'], ctx['analytical'], ctx['const'], ctx['datasets']
    w = tfm.REPORTING_OMEGA
    beta_f, lam_f = np.asarray(c['beta'], dtype=float), np.asarray(c['lambda'], dtype=float)
    prec = [{'beta': float(b), 'lambda': float(x)} for b, x in zip(beta_f, lam_f)]
    sa, nsf, v, T = c['sigma_a'], c['nu_sigma_f'], c['v'], c['T_s']
    gates, rep, arrays = {}, {}, {}
    # (1) beta_hat = beta (track length, O2) and lambda_hat = lambda, per replica
    rows, worst_b, worst_l = [], 0.0, 0.0
    for ds in dsets:
        dg = np.asarray(ds.load('delayed_nu_fission_global', None), dtype=float)
        dr = np.asarray(ds.load('decay_rate', None), dtype=float)
        lx = np.asarray(ds.load('decay_constant', None, 'value'), dtype=float)
        row = {'label': ds.label, 'seed': ds.seed}
        for mk in sorted(ds.meshes):
            tl = float(ds.load('nu_fission_tl', mk).sum())
            dev = dg / tl / beta_f - 1.0
            worst_b = max(worst_b, float(np.abs(dev).max()))
            cm = ds.load('delayed_nu_fission_mom', mk)[0].sum(axis=(0, 1))
            m0 = float(ds.load('nu_fission_mom', mk)[0].sum())
            row[mk] = {'beta_hat': (dg / tl).tolist(), 'beta_hat_over_beta_minus_1': dev.tolist(),
                       'collision_beta_over_beta_minus_1 (diagnostic)':
                           (cm / m0 / beta_f - 1.0).tolist()}
        ldev = dr / dg / lam_f - 1.0
        worst_l = max(worst_l, float(np.abs(ldev).max()))
        row['lambda_hat'] = (dr / dg).tolist()
        row['lambda_hat_over_lambda_minus_1'] = ldev.tolist()
        row['exported_decay_constant_minus_ratio_max_abs'] = float(np.abs(lx - dr / dg).max())
        rows.append(row)
    gates['V7.beta_lambda'] = {
        'pass': bool(worst_b <= PARAM_TOL and worst_l <= PARAM_TOL),
        'beta_hat_max_rel_dev': worst_b, 'lambda_hat_max_rel_dev': worst_l, 'limit': PARAM_TOL,
        'definition': 'per replica: beta_hat = delayed_nu_fission_global / sum(<mesh>_'
                      'nu_fission_tl) on B1 and B4 (track length; owner O2), lambda_hat = '
                      'decay_rate / delayed_nu_fission_global; max |x/x_exact - 1| <= 1e-12',
        'replicas': rows}
    # (2) kernels and scalars on B1
    m_abs = tfm.AbsorptionMode(one_group=True, label='uniform')
    m_nu, m_src = tfm.ProductionScalingMode(label='uniform'), tfm.SourceMode()
    modes = [m_abs, m_nu, m_src]
    dets = [tfm.Detector('production'), tfm.Detector('births')]
    sc = []

    def on_op(kind, label, op, resp, ds):
        if kind != 'replica':
            return
        p = op.parameters()
        mom = ds.load('nu_fission_mom', 'B1')
        M0, M1, M2 = (float(mom[i].sum()) for i in range(3))
        sc.append({'label': label, 'k_TFM': op.k, 'T_hat_s': M1 / M0,
                   'R_hat': M0 * M2 / (2.0 * M1 ** 2), 'Lambda_TFM_s': p['p3']['Lambda_TFM_s'],
                   'beta_eff': p['operator']['beta'], 'beta_p3': p['p3']['beta'],
                   'Lambda_c_op_s': p['operator']['Lambda_c_s'],
                   'k_over_sum_M_minus_1': op.k_over_sum_M_minus_1})
    rk = tfm.replica_kernels(dsets, 'B1', w, modes, dets, shape_source=SHAPE_SOURCE,
                             pooled_estimate=True, loo=True, on_operator=on_op, **KERNEL_KW)
    exact = {'k_TFM': c['k_inf'], 'T_hat_s': T, 'R_hat': 1.0, 'Lambda_TFM_s': c['Lambda_s'],
             'beta_eff': c['beta_total']}
    srec = {n: tfm.scalar_mc_vs_exact([r[n] for r in sc], x, n_scalars=V7_N_SCALARS,
                                      family=GATE_LEVEL, name=n) for n, x in exact.items()}
    gates['V7.scalars'] = {
        'pass': all(r['pass'] for r in srec.values()), 'scalars': srec,
        'definition': '|mean - exact| <= t_(1-alpha/2, R-1) se, alpha = 1 - 0.99^(1/5) (P4 '
                      'MC-vs-exact rule, Sidak over the 5 scalars)',
        'per_replica': sc,
        'diagnostics': {'beta_p3_minus_beta_eff_max_abs':
                        float(max(abs(r['beta_p3'] - r['beta_eff']) for r in sc))}}
    # (3) K(omega) on B1 against g_uniform_1g (closure B exact): gated
    ref_abs = an.g_uniform_1g(w, 1.0, v, nsf, prec) * sa
    N = an.emission_factor(1j * w, prec)
    band = _band(tfm, rk.K[:, :, :1, :1], ref_abs[:, None, None], w, ['production'],
                 ['absorption[uniform]'])
    gates['V7.field_B1'] = dict(_field_gate(band), reference='analytical.g_uniform_1g(omega, 1, '
                                'v, nu_sigma_f, precursors) x Sigma_a (phi0 = 1)',
                                observable='absorption[uniform] (closure B) / production, B1')
    rep['field_B1_band'] = _split(band, 'v7_B1_gate', arrays)
    bb = _band(tfm, rk.K[:, :, 1:2, :1], (N * ref_abs)[:, None, None], w, ['births'],
               ['absorption[uniform]'], gated=False)
    rep['field_B1_births'] = {
        'T2_max_rel_diff_vs_production': float(np.max(np.abs(bb['T2'] - band['T2'])
                                                      / band['T2'])),
        'gate_T2_max': bb['gate_T2_max'], 'reference': 'N(s) g_uniform_1g x Sigma_a',
        'note': 'births = N(s) x production for closure B: the same test (reported only)'}
    params = tfm.PKParameters(beta_f, lam_f, T, 'exact infinite medium',
                              {'Lambda_c_s': 'T = 1/(v Sigma_a) (k = 1)'})
    pk = tfm.pk_reference(params, w, modes[1:], dets).K
    bpk = _band(tfm, rk.K[:, :, :, 1:], pk, w, [d.name for d in dets],
                [m.name for m in modes[1:]], gated=False)
    rep['field_B1_nu_source_vs_exact_pk'] = _split(bpk, 'v7_B1_pk', arrays)
    arrays['v7_B1_K'] = rk.K
    arrays['v7_B1_ref_absorption_production'] = ref_abs
    arrays['v7_B1_pk_nu_source'] = pk
    unc = tfm.kernel_uncertainty(rk)
    rep['B1_uncertainty'] = _split(unc['record'], 'v7_B1_unc', arrays)
    for k, x in unc['arrays'].items():
        arrays[f'v7_B1_unc_{k}'] = x
    # (4) B4: reported with the series kernel-form term in the budget
    edges4 = _x_edges(dsets[0].meshes['B4'])
    m_abs4 = tfm.AbsorptionMode(label='uniform')
    modes4 = [m_abs4, m_nu, m_src]
    rk4 = tfm.replica_kernels(dsets, 'B4', w, modes4, dets, shape_source=SHAPE_SOURCE,
                              pooled_estimate=False, loo=False, **KERNEL_KW)
    st4 = tfm.SlabSeriesTFM(edges4, sigma_t=c['sigma_t'], sigma_a=sa, nu_sigma_f=nsf, v=v,
                            precursors=prec, model='transport', n_terms=SERIES_TERMS,
                            n_terms_moments=MOMENT_TERMS)
    k2m = tfm.solve(st4.operator('pooled', 'two_moment'), w, modes4, dets).K
    kex = tfm.solve(st4.operator('pooled', 'exact'), w, modes4, dets).K
    ref4 = np.empty_like(k2m)
    ref4[:, 0, 0], ref4[:, 1, 0] = ref_abs, N * ref_abs
    ref4[:, :, 1:] = pk
    kf = k2m - ref4
    se4 = tfm.field_stats(rk4.K).se
    b4x = _band(tfm, rk4.K, ref4, w, [d.name for d in dets], [m.name for m in modes4],
                gated=False)
    b4b = _band(tfm, rk4.K, ref4 + kf, w, [d.name for d in dets], [m.name for m in modes4],
                gated=False)
    rep['B4'] = {
        'definition': 'B4 = a reflecting slab of L = 20 cm (4 bins of 5 cm); uniform modes '
                      'excite the flat mode only, so the exact response is the infinite '
                      "medium's; the series kernel-form term = the transport series TFM with "
                      'two_moment kernels on B4 minus that exact response; reported, not gated',
        'series': st4.record(),
        'series_exact_kernel_minus_exact_max_rel_absmax':
            float(np.abs(kex - ref4).max() / np.abs(ref4).max()),
        'kernel_form_term_max_rel_absmax': float(np.abs(kf).max() / np.abs(ref4).max()),
        'kernel_form_term_over_se_max': float((np.abs(kf) / se4).max()),
        'against_exact': _split(b4x, 'v7_B4_exact', arrays),
        'against_exact_plus_kernel_form': _split(b4b, 'v7_B4_budget', arrays)}
    arrays['v7_B4_K'] = rk4.K
    arrays['v7_B4_kernel_form_term'] = kf
    # (5) fixed-source binned F (reported) and IFP
    kern = ctx['kernels'].get('B1')
    rep['fixed_source_B1'] = _fs_not_run(ctx, 'B1') if kern is None else _split(
        _fs_report(tfm, kern, 'B1', T, w), 'v7_fs_B1', arrays)
    rep['ifp'] = ('not run: OpenMC MG transport records no IFP lineage (IFP scores are 0 in MG; '
                  'P6a pilot probe)')
    return {'gates': gates, 'reports': rep, 'arrays': arrays}


def _moment_sets(tfm, an, c, dsets, mk, edges) -> tuple[dict, dict, dict]:
    """V8 element moments of one mesh against the series (O1 rule) and the
    series tail check."""
    from scipy import stats
    R = len(dsets)
    G = np.array([np.asarray(ds.load('nu_fission_mom', mk), dtype=float)
                  / np.asarray(ds.load('birth_fraction', mk), dtype=float)[None, None, :]
                  for ds in dsets])                                   # (R, 3, d, b)
    mat = {'sigma_t': c['sigma_t'], 'sigma_a': c['sigma_a'], 'nu_sigma_f': c['nu_sigma_f'],
           'v': c['v']}
    ref = an.slab_element_moments(edges, model='transport', n_terms=MOMENT_TERMS, **mat)
    chk = an.slab_element_moments(edges, model='transport', n_terms=MOMENT_TERMS_CHECK, **mat)
    tail = np.abs(ref - chk)
    bound0 = an.slab_series_tail_bound(0.0, edges, model='transport', n_terms=MOMENT_TERMS,
                                       **mat)
    th = (O1_RULE['normal_thresholds'][0], O1_RULE['z_share'], O1_RULE['normal_thresholds'][1],
          O1_RULE['z_none'])
    sets, tails, arrays = {}, {}, {}
    p_share = 2 * stats.norm.sf(O1_RULE['normal_thresholds'][0])     # 9.67e-4
    p_none = 2 * stats.norm.sf(O1_RULE['normal_thresholds'][1])      # 5.73e-7
    for n in range(3):
        mz = tfm.moment_z(G[:, n], ref[n], se_source=O1_RULE['se_source'],
                          rel_se_max=O1_RULE['rel_se_max'], thresholds=th)
        cnt = mz['thresholds']
        share = cnt[str(O1_RULE['z_share'])]['share']
        none = cnt[str(O1_RULE['z_none'])]['count']
        ok = bool(mz['n_elements'] > 0 and share is not None and share <= O1_RULE['share_max']
                  and none == 0)
        se = G[:, n].std(axis=0, ddof=1) / np.sqrt(R)
        msk = mz['mask']
        tr = np.where(msk, tail[n] / np.where(se > 0, se, np.inf), 0.0)
        z = np.where(msk, mz['z'], np.nan)
        absz = np.abs(z[msk])
        between = 0
        for rounded, p in ((O1_RULE['z_share'], p_share), (O1_RULE['z_none'], p_none)):
            lo, hi = sorted((rounded, float(stats.t.isf(p / 2, R - 1))))
            between += int(((absz > lo) & (absz <= hi)).sum())
        sets[f'M{n}'] = {'pass': ok, 'n_elements': mz['n_elements'], 'max_abs_z': mz['max_abs_z'],
                         'share_above_z_share': share, 'count_above_z_none': none,
                         'counts': cnt, 'R': mz['R'],
                         'n_z_between_rounded_and_exact_threshold': between}
        tails[f'M{n}'] = {'pass': bool(np.all(tr[msk] <= TAIL_SE)) if msk.any() else True,
                          'max_tail_over_se': float(tr[msk].max()) if msk.any() else 0.0,
                          'max_tail_estimate': float(tail[n].max()),
                          'max_tail_estimate_on_mask': float(tail[n][msk].max())
                          if msk.any() else 0.0}
        arrays[f'z_M{n}'] = z
    tails['M0']['uniform_bound_at_N_max'] = float(bound0.max())
    arrays['G_replicas'] = G
    arrays['series_moments'] = ref
    arrays['series_tail_estimate'] = tail
    return sets, tails, arrays


def _fv_evidence(rep: dict, arrays: dict) -> dict:
    """The FV evidence of V8 (REV-1c8c250-01): the FV dx^2 term X_D - FV
    (diffusion series minus the msrnoise FV on the TFM bins) per mesh, and
    its fall from X20 (h = 5 cm) to X50 (h = 2 cm) against the second-order
    (h20/h50)^2 = 6.25: the ratio |X_D - FV|_X20 / |X_D - FV|_X50 per
    (omega, observable) (the same physical detectors on both meshes) and
    the order ln(ratio)/ln(h20/h50)."""
    t20 = np.abs(arrays['v8_X20_fv_dx2_term'])
    t50 = np.abs(arrays['v8_X50_fv_dx2_term'])
    ok = (t50 > 0) & (t20 > 0)
    r = t20[ok] / t50[ok]
    h20, h50 = 100.0 / 20, 100.0 / 50
    expect = (h20 / h50) ** 2
    med = float(np.median(r))
    return {'definition': 'X_D - FV: the diffusion-series continuous response minus the msrnoise '
                          'FV (noise_block + fission_forcing) on the TFM bins as cells, on the '
                          'V8 observables; ratio |term_X20| / |term_X50| per (omega, observable)',
            'per_mesh': {mk: {'cells': rep[mk]['fv']['cells'],
                              'max_abs': rep[mk]['decomposition_max_abs']['fv_dx2_term'],
                              'max_over_se': rep[mk]['decomposition_max_over_se']['fv_dx2_term'],
                              'fv_backward_error_max': rep[mk]['fv']['backward_error_max']}
                         for mk in ('X20', 'X50')},
            'ratio_X20_over_X50': {'median': med, 'min': float(r.min()), 'max': float(r.max()),
                                   'p05': float(np.percentile(r, 5)),
                                   'p95': float(np.percentile(r, 95)),
                                   'of_max_abs': float(t20.max() / t50.max()),
                                   'n_points': int(r.size)},
            'expected_second_order': expect,
            'order_median': float(np.log(med) / np.log(h20 / h50))}


def _v8(ctx) -> dict:
    """V8, 1-G reflecting slab (card P6)."""
    tfm, an, c, dsets = ctx['tfm'], ctx['analytical'], ctx['const'], ctx['datasets']
    from msrnoise.mesh import slab_1d
    w = tfm.REPORTING_OMEGA
    prec = [{'beta': float(b), 'lambda': float(x)} for b, x in zip(c['beta'], c['lambda'])]
    medium = {'D': c['D'], 'v': c['v'], 'sigma_a': c['sigma_a'], 'nu_sigma_f': c['nu_sigma_f'],
              'u': 0.0}
    mat = {'sigma_t': c['sigma_t'], 'sigma_a': c['sigma_a'], 'nu_sigma_f': c['nu_sigma_f'],
           'v': c['v']}
    gates, rep, arrays = {}, {}, {}
    cat = {k: [] for k in ('K', 'K2m', 'FV', 'pred', 'names')}
    mom_ok, tail_ok, inform, cont = [], [], {}, {}
    for mk in ('X20', 'X50'):
        mesh = dsets[0].meshes[mk]
        edges = _x_edges(mesh)
        L = float(edges[-1])
        mode = tfm.ProductionScalingMode(region=_region(edges, *V8_SOURCE_CM),
                                         label=f'{V8_SOURCE_CM[0]:g}-{V8_SOURCE_CM[1]:g}cm')
        dets = [tfm.Detector('births', region=_region(edges, lo, hi), label=f'{lo:g}-{hi:g}cm')
                for lo, hi in V8_DETECTORS_CM]
        dn = [d.name for d in dets]
        rk = tfm.replica_kernels(dsets, mk, w, [mode], dets, shape_source=SHAPE_SOURCE,
                                 pooled_estimate=True, loo=True, **KERNEL_KW)
        sT = tfm.SlabSeriesTFM(edges, precursors=prec, model='transport', n_terms=SERIES_TERMS,
                               n_terms_moments=MOMENT_TERMS, **mat)
        sD = tfm.SlabSeriesTFM(edges, precursors=prec, model='diffusion', n_terms=SERIES_TERMS,
                               **mat)
        r2m = tfm.solve(sT.operator('pooled', 'two_moment'), w, [mode], dets)
        rex = tfm.solve(sT.operator('pooled', 'exact'), w, [mode], dets)
        xt = sT.continuous_response(w, [mode], dets)['K']
        xd = sD.continuous_response(w, [mode], dets)['K']
        sC = tfm.SlabSeriesTFM(edges, precursors=prec, model='transport',
                               n_terms=SERIES_CHECK_TERMS, **mat)     # truncation estimates
        xt_c = sC.continuous_response(w, [mode], dets)['K']
        rex_c = tfm.solve(sC.operator('pooled', 'exact'), w, [mode], dets).K
        sM = tfm.SlabSeriesTFM(edges, precursors=prec, model='transport', n_terms=SERIES_TERMS,
                               n_terms_moments=MOMENT_TERMS_CHECK, **mat)
        r2m_c = tfm.solve(sM.operator('pooled', 'two_moment'), w, [mode], dets).K
        cont[mk] = xt
        fvm = tfm.ManufacturedTFM(slab_1d(L, edges.size - 1), medium, prec)
        fvr = fvm.fv_response(w, [mode], dets)
        fv = fvr['K']
        terms = {'transport_minus_diffusion': xt - xd, 'tfm_mesh_term': rex.K - xt,
                 'kernel_form': r2m.K - rex.K, 'fv_dx2_term': xd - fv}
        pred = sum(terms.values())
        direct = r2m.K - fv
        fs = tfm.field_stats(rk.K)
        ratio = np.abs(terms['transport_minus_diffusion']) / fs.se
        i_max = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        hit = ratio > INFORMATIVE_SE
        gi = tfm.locate_gate_omega(w)['indices']
        inform[mk] = {'informative': bool(hit.any()),
                      'informative_on_gate_omegas': bool(hit[gi].any()),
                      'max_ratio_over_se_gate_omegas': float(ratio[gi].max()),
                      'max_ratio_over_se': float(ratio.max()),
                      'omega_at_max': float(w[i_max[0]]), 'observable_at_max': dn[i_max[1]],
                      'omega_min_informative': float(w[np.any(hit, axis=(1, 2))].min())
                      if hit.any() else None,
                      'n_points_informative': int(hit.sum()),
                      'threshold_se': INFORMATIVE_SE}
        sets, tails, marr = _moment_sets(tfm, an, c, dsets, mk, edges)
        mom_ok.append(all(s['pass'] for s in sets.values()))
        tail_ok.append(all(t['pass'] for t in tails.values()))
        absmax = np.abs(direct).max()
        bfr = np.array([np.asarray(ds.load('birth_fraction', mk), dtype=float) for ds in dsets])
        flat = bfr * L / np.diff(edges)[None, :] - 1.0
        bmean = flat.mean(axis=0)
        bse = flat.std(axis=0, ddof=1) / np.sqrt(len(dsets))
        unc = tfm.kernel_uncertainty(rk)
        rep[mk] = {
            'observables': {'mode': mode.name, 'detectors': dn},
            'series_transport': sT.record(), 'series_diffusion': sD.record(),
            'fv': {'cells': int(edges.size - 1), 'backward_error_max':
                   float(fvr['backward_error'].max()), 'definition': fvr['definition']},
            'backward_error_max': {'replicas': rk.backward_error_max,
                                   'series_two_moment': float(r2m.backward_error.max()),
                                   'series_exact': float(rex.backward_error.max())},
            'decomposition_max_abs': {k: float(np.abs(x).max()) for k, x in terms.items()},
            'decomposition_max_over_se': {k: float((np.abs(x) / fs.se).max())
                                          for k, x in terms.items()},
            'prediction_identity_max_rel_absmax': float(np.abs(pred - direct).max() / absmax),
            'series_truncation': {
                'definition': f'|X(2^17) - X(2^{SERIES_CHECK_TERMS.bit_length() - 1})| / se of '
                              'the continuous transport response and of the exact-kernel mesh '
                              'TFM (a 1/N^2 tail of the 2^17 series is 1/15 of it)',
                'continuous_transport_max_over_se': float((np.abs(xt - xt_c) / fs.se).max()),
                'tfm_exact_max_over_se': float((np.abs(rex.K - rex_c) / fs.se).max()),
                'series_tfm_two_moment_moments_2e18_max_over_se':
                    float((np.abs(r2m.K - r2m_c) / fs.se).max())},
            'mc_minus_series_2m_max_over_se': float((np.abs(fs.mean - r2m.K) / fs.se).max()),
            'informativeness': inform[mk],
            'element_moments': sets, 'series_tail': tails,
            'static_fields': {
                'note': 'flat in this geometry: the WP5 static-comparison exit item stays '
                        'uninformative in this card (card P6)',
                'birth_fraction_flatness_mean_max_abs': float(np.abs(bmean).max()),
                'birth_fraction_flatness_max_over_se': float((np.abs(bmean) / bse).max())},
            'uncertainty': _split(unc['record'], f'v8_{mk}_unc', arrays)}
        for k, x in unc['arrays'].items():
            arrays[f'v8_{mk}_unc_{k}'] = x
        for k, x in marr.items():
            arrays[f'v8_{mk}_{k}'] = x
        for k, x in terms.items():
            arrays[f'v8_{mk}_{k}'] = x
        arrays[f'v8_{mk}_K'] = rk.K
        arrays[f'v8_{mk}_series_two_moment'] = r2m.K
        arrays[f'v8_{mk}_series_exact'] = rex.K
        arrays[f'v8_{mk}_continuous_transport'] = xt
        arrays[f'v8_{mk}_continuous_diffusion'] = xd
        arrays[f'v8_{mk}_fv'] = fv
        cat['K'].append(rk.K)
        cat['K2m'].append(r2m.K)
        cat['FV'].append(fv)
        cat['pred'].append(pred)
        cat['names'] += [f'{mk}:{d}' for d in dn]
    K = np.concatenate(cat['K'], axis=2)
    K2m = np.concatenate(cat['K2m'], axis=1)
    FV = np.concatenate(cat['FV'], axis=1)
    pred = np.concatenate(cat['pred'], axis=1)
    mn = [f'production_scaling[{V8_SOURCE_CM[0]:g}-{V8_SOURCE_CM[1]:g}cm]']
    bs = _band(tfm, K, K2m, w, cat['names'], mn)
    bf = _band(tfm, K - FV[None], pred, w, cat['names'], mn)
    from scipy import stats
    gates['V8.element_moments'] = {
        'pass': all(mom_ok), 'rule': dict(O1_RULE),
        'thresholds_t9_exact': {
            'z_share': float(stats.t.isf(stats.norm.sf(O1_RULE['normal_thresholds'][0]),
                                         O1_RULE['R'] - 1)),
            'z_none': float(stats.t.isf(stats.norm.sf(O1_RULE['normal_thresholds'][1]),
                                        O1_RULE['R'] - 1)),
            'note': 'the same two-sided tail probabilities as |z| 3.3 and 5 under N(0, 1); the '
                    "rule applies the owner's rounded values 4.81 and 12.4 (elements between "
                    'the two are counted per set)'},
        'definition': 'per (mesh, moment): among elements with replica se/|series| < 10 %, the '
                      'share with |z| > 4.81 is <= 1 % and none has |z| > 12.4 (z = (replica '
                      'mean - series)/replica se, ~ t(9); owner O1)',
        'per_mesh': {mk: rep[mk]['element_moments'] for mk in ('X20', 'X50')}}
    gates['V8.series_tail'] = {
        'pass': all(tail_ok), 'limit_tail_over_se': TAIL_SE,
        'per_mesh': {mk: rep[mk]['series_tail'] for mk in ('X20', 'X50')},
        'definition': 'card: the series truncation tail <= 1e-3 x se on every element the O1 '
                      'rule uses (tail estimate |M(2^20) - M(2^18)|, conservative for a 1/N^2 '
                      'tail); N = 2^20 moment modes recorded'}
    gates['V8.field_series_tfm'] = dict(
        _field_gate(bs), reference='transport series TFM, same mesh, two_moment kernels on the '
        'series moments', observables=cat['names'])
    t2_diff = float(np.max(np.abs(bf['T2'] - bs['T2']) / np.maximum(bs['T2'], 1e-300)))
    pred_diff = max(rep[mk]['prediction_identity_max_rel_absmax'] for mk in ('X20', 'X50'))
    same = bool(bf['pass'] == bs['pass'] and np.array_equal(bf['rejected'], bs['rejected']))
    holds = bool(t2_diff <= IDENTITY_T2_RTOL and pred_diff <= IDENTITY_PRED_RTOL and same)
    if not holds:
        raise RuntimeError(f'V8 FV identity does not hold (T2 {t2_diff:.3e}, prediction '
                           f'{pred_diff:.3e}, same verdict {same}): broken computation')
    comp = {k: v for k, v in _field_gate(bf).items() if k not in ('pass', 'band_pass')}
    gates['V8.field_fv'] = {
        'kind': 'identity', 'identity_of': 'V8.field_series_tfm', 'independent': False,
        'pass': None, 'holds': holds,
        'definition': '(K_MC - FV) against the predicted deviation (transport - diffusion) + '
                      'TFM mesh term + kernel form + FV dx^2 term, by the Hotelling band rule; '
                      'the prediction telescopes to TFM_2m - FV, so the residual is K_MC - '
                      'TFM_2m and the statistic is the series gate\'s: it cannot pass or fail '
                      'on its own and carries no independent evidence about the FV solver '
                      '(owner 2026-10-06, REV-1c8c250-01; the card criterion kept as an '
                      'identity). The FV evidence is fv_evidence.',
        'identity_checks': {'T2_max_rel_diff_vs_series_gate': t2_diff,
                            'T2_rtol': IDENTITY_T2_RTOL,
                            'prediction_minus_tfm_2m_minus_fv_max_rel_absmax': pred_diff,
                            'prediction_rtol': IDENTITY_PRED_RTOL,
                            'verdict_and_rejections_equal_series_gate': same},
        'computation': dict(comp, reference='FV + predicted (transport - diffusion) + TFM mesh '
                            'term + kernel form + FV dx^2 term', observables=cat['names']),
        'fv_evidence': _fv_evidence(rep, arrays)}
    rep['continuous_cross_mesh'] = {
        'max_rel_absmax': float(np.abs(cont['X20'] - cont['X50']).max()
                                / np.abs(cont['X50']).max()),
        'definition': 'the mesh-free transport response on the same physical detectors '
                      'integrated on the X20 and on the X50 bins (equal to rounding)'}
    rep['informativeness'] = {
        'informative': any(v['informative'] for v in inform.values()), 'per_mesh': inform,
        'definition': 'card: the predicted transport-minus-diffusion term must exceed 5 se '
                      'somewhere in the band (expected at omega >= 300 rad/s); otherwise V8 '
                      'records that the transport-vs-diffusion check was not informative'}
    rep['field_series_tfm_band'] = _split(bs, 'v8_series_gate', arrays)
    rep['field_fv_band'] = _split(bf, 'v8_fv_gate', arrays)
    kern = ctx['kernels'].get('X20')
    rep['fixed_source_X20'] = _fs_not_run(ctx, 'X20') if kern is None else _split(
        _fs_report(tfm, kern, 'X20', c['T_s'], w), 'v8_fs_X20', arrays)
    rep['ifp'] = 'not run (OpenMC MG records no IFP lineage)'
    return {'gates': gates, 'reports': rep, 'arrays': arrays}


def mg_gates(campaign_dir, config, out_dir, argv=()) -> tuple[Path, bool]:
    """Score the V7 or V8 gates of one campaign's exports (no transport):
    gates.json + gates_arrays.npz + manifest.json (written last). Returns
    (manifest path, every gate passed). A campaign whose budget or seeds are
    not the config's is refused. The input paths take the form of
    ``campaign_dir`` and ``config``."""
    import platform as _pf
    t0 = time.time()
    from msrnoise import analytical, tfm
    from msrnoise.tfm import validate
    given = campaign_dir
    campaign_dir, out_dir = Path(campaign_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, GATES_NAMES)
    cfg = load_config(config)
    if cfg['content']['campaign'] == 'E3':     # TASK-20261207-02 E3: the injection columns
        return _e3_gates(campaign_dir, cfg, out_dir, argv, given)
    camp_path = campaign_dir / CAMPAIGN
    camp = json.loads(camp_path.read_text())
    _require(camp.get('phase') == PHASE and camp.get('label') == 'production',
             f'{camp_path}: not a TFM-C P6 production campaign record')
    _require(camp['config']['sha256'] == cfg['sha256'],
             f'config {cfg["path"]} (sha256 {cfg["sha256"]}) is not the config of the campaign '
             f'({camp["config"]["sha256"]})')
    campaign = cfg['content']['campaign']
    _require(camp['campaign'] == campaign and campaign in ('V7', 'V8'),
             f'campaign {camp["campaign"]!r} vs config {campaign!r}: V7 or V8 required')
    eig = cfg['content']['eigenvalue']
    want = {'particles': eig['particles'], 'inactive': eig['inactive'], 'active': eig['active'],
            'batches': eig['inactive'] + eig['active']}
    have = camp.get('budget') or {}
    _require(camp.get('budget_source') == 'config' and camp.get('seeds') == eig['seeds']
             and all(have.get(k) == v for k, v in want.items()),
             f'{camp_path}: budget {camp.get("budget_source")!r} {have}, seeds '
             f'{camp.get("seeds")}: not the budget of the config ({want}, seeds {eig["seeds"]})')
    const = material_constants(cfg['material']['content'])
    model = json.loads((campaign_dir / 'deck' / MODEL).read_text())
    dc = model.get('constants') or {}
    _require(all(dc.get(k) == const[k] for k in const),
             f'deck {MODEL} constants differ from the material: '
             f'{ {k: (dc.get(k), const[k]) for k in const if dc.get(k) != const[k]} }')
    _require(const['n_families'] == 1 and abs(const['k_inf'] - 1.0) <= 1e-15,
             'the V7/V8 references need one family and k_inf = 1 (msr_1g_baseline)')
    seeds = camp['seeds']
    exports = [campaign_dir / f'eig_seed{s}' / 'export' for s in seeds]
    dsets = [validate.open_artifact(p) for p in exports]
    _require(len(dsets) >= FIELD_MIN_R, f'{len(dsets)} replicas < {FIELD_MIN_R}')
    rset = validate.check_replicas(dsets)
    kernels, bindings = {}, {}
    for mk in (cfg['content'].get('fixed_source') or {}).get('meshes', []):
        kd = campaign_dir / 'fixed_source' / f'export_{mk}'
        kern = validate.open_artifact(kd)
        b = validate.bind_fixed_source(kern, dsets, mesh=mk)
        kernels[mk], bindings[mk] = kern, b
    inputs = {'campaign': {'path': _rec_path(given, camp_path), 'sha256': P.sha256(camp_path)},
              'config': {k: cfg[k] for k in ('path', 'sha256', 'config_hash')},
              'material': {k: cfg['material'][k] for k in ('path', 'sha256', 'config_hash')},
              'deck_model': {'path': _rec_path(given, campaign_dir / 'deck' / MODEL),
                             'sha256': P.sha256(campaign_dir / 'deck' / MODEL)},
              'replicas': [{'path': _rec_path(given, p), 'label': ds.label, 'seed': ds.seed,
                            'npz_sha256': (ds.files.get('npz') or {}).get('sha256'),
                            'manifest_sha256': ds.manifest_sha256,
                            'p1_warnings': [k for k, v in ds.checks.checks.items()
                                            if v['status'] == 'warn']}
                           for p, ds in zip(exports, dsets)],
              'replica_set': rset.to_dict(),
              'fixed_source': {mk: {'path': _rec_path(
                                        given, campaign_dir / 'fixed_source' / f'export_{mk}'),
                                    'label': k.label,
                                    'npz_sha256': (k.files.get('npz') or {}).get('sha256'),
                                    'manifest_sha256': k.manifest_sha256,
                                    'no_kernel_share': bindings[mk].no_kernel_share,
                                    'binding_checks': {n: v['status'] for n, v in
                                                       bindings[mk].record.checks.items()}}
                               for mk, k in kernels.items()}}
    ctx = {'tfm': tfm, 'analytical': analytical, 'const': const, 'datasets': dsets,
           'kernels': kernels}
    res = (_v7 if campaign == 'V7' else _v8)(ctx)
    real = {n: g for n, g in res['gates'].items() if g.get('kind', 'gate') != 'identity'}
    # an identity is no verdict: one that does not hold is a broken computation,
    # refused here (exit 2) whatever the scorer did (REV-73dcc18-01)
    broken = sorted(n for n, g in res['gates'].items()
                    if n not in real and g.get('holds') is not True)
    _require(not broken, f'identities that do not hold (a broken computation, not a verdict): '
             f'{ {n: res["gates"][n].get("holds") for n in broken} }')
    passed = all(g['pass'] for g in real.values())
    summary = {name: (g['pass'] if name in real else
                      {'identity_of': g['identity_of'], 'independent': False,
                       'holds': g['holds']})
               for name, g in res['gates'].items()}
    body = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': GATES_PHASE,
            'task': TASK, 'kind': KIND_GATES, 'campaign': campaign, 'passed': passed,
            'gate_summary': summary, 'gates': res['gates'], 'reports': res['reports'],
            'gate_summary_definition': 'gate name -> verdict (bool) for the gates; an identity '
                                       '(kind identity: no verdict of its own, owner 2026-10-06 '
                                       'REV-1c8c250-01) -> what it is an identity of and whether '
                                       'it holds; passed = every gate passes',
            'n_gates': len(real), 'identities': sorted(set(res['gates']) - set(real)),
            'identity_tolerances': {'prediction_rtol': IDENTITY_PRED_RTOL,
                                    'T2_rtol': IDENTITY_T2_RTOL,
                                    'note': 'an identity that does not hold to these is a '
                                            'broken computation (exit 2), never a verdict'},
            'constants': const, 'omega_rad_per_s': tfm.REPORTING_OMEGA.tolist(),
            'gate_omega_rad_per_s': tfm.GATE_OMEGA.tolist(),
            'preregistered': {'family_level': GATE_LEVEL, 'param_tol': PARAM_TOL,
                              'v7_n_scalars': V7_N_SCALARS, 'o1_rule': O1_RULE,
                              'informative_se': INFORMATIVE_SE, 'tail_over_se': TAIL_SE,
                              'field_family_scope': FIELD_SCOPE,
                              'field_procedure': FIELD_PROCEDURE, 'field_min_R': FIELD_MIN_R},
            'owner_decisions': OWNER_DECISIONS, 'implementer_choices': IMPLEMENTER_CHOICES,
            'series_terms': {'transfer_and_response': SERIES_TERMS, 'moments': MOMENT_TERMS,
                             'moments_tail_check': MOMENT_TERMS_CHECK,
                             'transfer_and_response_tail_check': SERIES_CHECK_TERMS},
            'harmonic_convention': 'exp(+i omega t)', 'frequency_unit': 'rad/s',
            'axes': ['omega', 'detector', 'mode'],
            'applicability': 'code verification of the TFM-C solver chain against an '
                             'independent OpenMC multigroup transport case (msr_1g_baseline '
                             'MG library; not nuclear data)'}
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in res['arrays'].items()}
    tmp = out_dir / (GATES_NPZ + '.partial.npz')
    np.savez(tmp, **arrays)
    tmp.replace(out_dir / GATES_NPZ)
    P.write_atomic(out_dir / GATES_JSON, _dumps(body))
    man = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': GATES_PHASE, 'task': TASK,
           'kind': KIND_GATES, 'campaign': campaign, 'generation_date': P.now(),
           'passed': passed, 'gate_summary': summary, 'inputs': inputs,
           'outputs': {n: P.sha256(out_dir / n) for n in (GATES_JSON, GATES_NPZ)},
           'tool': _tool_record(), 'code_snapshot': code_snapshot(), 'host': host_record(),
           'python': _pf.python_version(), 'numpy': np.__version__,
           'argv': list(argv), 'wall_time_s': time.time() - t0,
           'exit_code_rule': '0 every gate passes, 1 a gate fails, 2 invalid execution'}
    P.write_atomic(out_dir / MANIFEST, _dumps(man))
    return out_dir / MANIFEST, passed


# ------------------------------------------------- E3 gates (TASK-20261207-02)
#
# mg-gates on a config with campaign 'E3' scores E3-M2 to E3-M6 of the card from the assembled
# injection columns (campaign_dir/inject/columns, written by mg-inject-assemble from the group
# exports campaign_dir/inject/g<g>/export). Everything a gate needs is fixed here, before any
# run (scratch PROGRESS.md of the E3 implementer): the exact references are closed forms of the
# infinite medium (infinite_injection_reference, infinite_transfer, infinite_absorber_response),
# checked against msrnoise.tfm.manufactured_mg (one reflecting cell) as identities (exit 2 when
# they do not hold). E3-M1 (G = 1 neutrality of mg-generate against the base tool) is a tool
# property, judged outside this record.

E3_W = (1.0e-2, 1.0, 1.0e+2)              # rad/s (card E2/E3 omega set W)
E3_ABSORBER_GROUP = 1
E3_EPS = 1.0
E3_TOL = {'M3': (2.0e-3, 4.0e-4), 'M4': (5.0e-3, 1.0e-3), 'M5': (2.0e-3, 4.0e-4)}
E3_DISCRIMINATION = (5.0e-2, 1.0e-2)       # closure B differs by more than 5 %; resolved se 1 %
E3_SEEDS = (7301, 7302)
E3_BUDGET = {'particles': 10000000, 'batches': 10, 'threads': '12', 'wall_max_s': 7200.0}
E3_IDENTITY_RTOL = {'columns': 1e-12, 'response': 1e-10}
E3_DETECTORS = ('births', 'production')
E3_RULE = ('a check passes iff |d| <= delta; it is resolved iff the standard error of d is at '
           'most delta/5 (card Constraints, owner 2026-11-27); an unresolved check is neither '
           'pass nor fail and stops for the owner (card E3 fallback)')
E3_DEFINITIONS = {
    'M3': 'd = J_MG[t, g]/J_exact[t, g] - 1, J the type-t production per neutron injected in '
          'group g (t 0 prompt, 1 delayed; g 0, 1); se = tally std of the mean / J_exact',
    'M4': 'the same on the first time moment M1[t, g]',
    'M5': 'group-1 absorber (eps 1.0, strength -eps sigma_a1 phi0_1 per unit birth rate of the '
          'exact steady state, the same input on both sides) at W; K_MG = continuation E '
          '(msrnoise.tfm.energy.InjectionMode.absorber) on the born-type TFM operator built from '
          'the MG columns (born types weighted by their chi, steady births the Perron vector, '
          "grouping 'family', normalization 'critical', kernel_policy 'two_moment', "
          "absorption_kernel 'two_moment', lambda from the material); K_exact the closed form; "
          'd(omega, detector) = |K_MG - K_exact| / max_W |K_exact| per detector (births, '
          'production at the fission instant; absolute, whole medium); se by the delete-1 '
          'jackknife over the paired batches, sqrt(se_re^2 + se_im^2) / max_W |K_exact|; '
          'discrimination: closure B (AbsorptionMode, shape closure_b_shape(op_MG, eps r1)) on '
          'the same operator, max over W of d_B > 5 % for each detector',
    'M2': 'per group run: statepoint particles 1e7, batches 10, seed 7301 (g0) / 7302 (g1), '
          "OMP_NUM_THREADS '12', budget source 'config', wall <= 7200 s",
    'M6': 'per group run: host, executable and libopenmc sha256, printed commit and the input '
          'sha256 recorded, the build equal to the P3 build pin (P3_BUILD)'}


def born_type_from_injection(P_mom: np.ndarray, ab_mom: np.ndarray, sites, chi_by_type,
                             n_bins: int) -> dict:
    """Born-type TFM inputs from injection columns (TASK-20261207-02 E3):
    the born-type column G_t^(u)[d, b] = sum_g chi_u[g] J_t[d, (b, g)]
    (moments alike), the steady births x_u[b] the Perron vector of the
    (T n) x (T n) matrix of the M0 columns (summing to 1), and in the joint
    normalization of the TFM-B exports nu_bt[u, d, b] = sum_t G_t^(u)[d, b]
    x_u[b], de_bt[u, d, b, f], the moment set tot[m, t, d, b] = sum_u
    Gm_t^(u)[d, b] x_u[b] and the absorption moments (T, 3, n, n). Every
    (bin, group) site must be present. Returns the arrays and k."""
    from msrnoise.tfm.operator import MomentSet
    T = P_mom.shape[1]
    G = chi_by_type.shape[1]
    n = int(n_bins)
    idx = {(int(b), int(g)): j for j, (b, g) in enumerate(sites)}
    _require(all((b, g) in idx for b in range(n) for g in range(G)),
             'born-type arrays need an injection column at every (bin, group)')
    gm = np.zeros((3, T, T, n, n))                     # [m, t, u, d, b]
    am = np.zeros((3, T, n, n))                        # [m, u, d, b]
    for u in range(T):
        for b in range(n):
            for g in range(G):
                w = float(chi_by_type[u, g])
                if w:
                    j = idx[(b, g)]
                    gm[:, :, u, :, b] += w * P_mom[:, :, :, j]
                    am[:, u, :, b] += w * ab_mom[:, :, j]
    big = np.zeros((T * n, T * n))
    for t in range(T):
        for u in range(T):
            big[t * n:(t + 1) * n, u * n:(u + 1) * n] = gm[0, t, u]
    k, x = _perron_small(big)
    x = x.reshape(T, n)
    joint = gm * x[None, None, :, None, :]
    nu_bt = joint[0].sum(axis=0)                       # (u, d, b)
    de_bt = np.moveaxis(joint[0, 1:], 0, -1)           # (u, d, b, C)
    tot = joint.sum(axis=2)                            # (m, t, d, b)
    ms = MomentSet(prompt=tot[:, 0].copy(), delayed=np.moveaxis(tot[:, 1:], 1, -1).copy(),
                   total=tot.sum(axis=1), delayed_origin='tallied',
                   label='tfm_c E3 born-type moments from injection columns')
    absm = np.moveaxis(am * x[None, :, None, :], 0, 1).copy()      # (u, m, d, b)
    return {'nu_bt': nu_bt, 'de_bt': de_bt, 'moment_set': ms, 'absorption': absm, 'k': k,
            'x': x}


def _e3_responses(cols_arr: dict, mat: dict, rates: dict, W) -> dict:
    """(K_E, K_B) [omega, detector] of the group-1 absorber on the born-type
    operator built from injection-column arrays (P from moments[0])."""
    from msrnoise import tfm
    from msrnoise.tfm.detectors import Detector
    from msrnoise.tfm.energy import InjectionColumns, InjectionMode, closure_b_shape
    from msrnoise.tfm.modes import AbsorptionMode
    from msrnoise.tfm.operator import TFMOperator
    a = mg_arrays(mat)
    mom, ab = cols_arr['moments'], cols_arr['absorption']
    sites = [tuple(int(v) for v in s) for s in cols_arr['sites']]
    n = int(np.prod(cols_arr['mesh_dims']))
    bt = born_type_from_injection(mom, ab, sites, a['chi_by_type'], n)
    op = TFMOperator.from_arrays(bt['nu_bt'], bt['de_bt'], a['lambda'], bt['moment_set'],
                                 grouping='family', normalization='critical',
                                 kernel_policy='two_moment', delayed_kernel='element',
                                 mesh_key='E3', absorption=bt['absorption'],
                                 absorption_kernel='two_moment',
                                 provenance={'source': 'tfm_c E3 MG injection columns'})
    cols = InjectionColumns(mom[0], mom, sites, cols_arr['edges_eV'], absorption=ab)
    mE = InjectionMode.absorber(cols, rates, E3_EPS, label='E')
    rb = np.zeros(n)
    for (b, g), r in rates.items():
        rb[b] += E3_EPS * r
    mB = AbsorptionMode(shape=closure_b_shape(op, rb), label='B')
    dets = [Detector(k) for k in E3_DETECTORS]
    res = tfm.solve(op, list(W), [mE, mB], dets)
    return {'E': res.K[:, :, 0], 'B': res.K[:, :, 1], 'k': float(op.k_norm),
            'backward_error_max': float(np.max(res.backward_error))}


def _jackknife(vals: np.ndarray) -> np.ndarray:
    """Delete-1 jackknife standard error over axis 0 (complex: sqrt of the
    real and imaginary variances summed)."""
    n = vals.shape[0]
    mean = vals.mean(axis=0)
    dev = vals - mean
    var = (n - 1) / n * (np.abs(dev) ** 2).sum(axis=0)
    return np.sqrt(var)


def _verdict(d, se, tol):
    delta, res = tol
    passed = bool(np.all(np.abs(d) <= delta))
    resolved = bool(np.all(se <= res))
    return {'pass': passed, 'resolved': resolved, 'delta': delta, 'se_max_resolved': res,
            'max_abs_d': float(np.max(np.abs(d))), 'max_se': float(np.max(se)),
            'z_max': float(np.max(np.abs(d) / np.where(se > 0, se, np.inf))),
            'verdict': ('pass' if passed else 'fail') if resolved else 'unresolved'}


def _e3_reference_identities(mat: dict) -> tuple[dict, dict]:
    """The closed forms against msrnoise.tfm.manufactured_mg on one
    reflecting cell (an independent route): columns, moments and the
    absorber response; exit 2 when they differ beyond E3_IDENTITY_RTOL."""
    from msrnoise.mesh import slab_1d
    from msrnoise.tfm.detectors import Detector
    from msrnoise.tfm.energy import InjectionMode
    from msrnoise.tfm.manufactured_mg import ManufacturedMG
    a = mg_arrays(mat)
    ref = infinite_injection_reference(mat)
    model = ManufacturedMG(slab_1d(20.0, 1), a['D'], a['v'], a['sigma_a'], a['nu_sigma_f'],
                           mat['precursors'], scatter=a['scatter'], chi_prompt=a['chi_prompt'],
                           groups=a['G'])
    cols = model.injection_columns([(0, g) for g in range(a['G'])])
    mm = cols.moments[:, :, 0, :]                        # (m, t, g)
    col_rel = float(np.max(np.abs(mm - ref['M'])) / np.max(np.abs(ref['M'])))
    ab_rel = float(np.max(np.abs(cols.absorption[:, 0, :] - ref['absorption']))
                   / np.max(np.abs(ref['absorption'])))
    resp = infinite_absorber_response(mat, E3_W, E3_ABSORBER_GROUP, E3_EPS)
    r1 = float(model.absorption_rates(E3_ABSORBER_GROUP)[0])
    mode = InjectionMode.absorber(cols, {(0, E3_ABSORBER_GROUP): r1}, E3_EPS)
    fv = model.fv_response(list(E3_W), [mode], [Detector(k) for k in E3_DETECTORS])['K'][:, :, 0]
    resp_rel = {det: float(np.max(np.abs(fv[:, i] - resp[det])) / np.max(np.abs(resp[det])))
                for i, det in enumerate(E3_DETECTORS)}
    checks = {'columns_moments_max_rel': col_rel, 'absorption_moments_max_rel': ab_rel,
              'k_inf_vs_manufactured_rel': abs(material_constants_mg(mat)['k_inf'] / model.k - 1),
              'rate_vs_manufactured_rel': abs(resp['rate_per_unit_birth'] / r1 - 1),
              'response_vs_fv_max_rel': resp_rel}
    bad = [k for k in ('columns_moments_max_rel', 'absorption_moments_max_rel',
                       'k_inf_vs_manufactured_rel', 'rate_vs_manufactured_rel')
           if not checks[k] <= E3_IDENTITY_RTOL['columns']]
    bad += [f'response_vs_fv_max_rel[{d}]' for d, v in resp_rel.items()
            if not v <= E3_IDENTITY_RTOL['response']]
    _require(not bad, f'E3 reference identities do not hold (a broken computation): '
             f'{ {k: checks.get(k) for k in bad} } {resp_rel}')
    return {'columns': ref, 'response': resp, 'manufactured_cols': cols}, checks


def _e3_gates(campaign_dir, cfg: dict, out_dir, argv, given) -> tuple[Path, bool]:
    import platform as _pf
    t0 = time.time()
    campaign_dir, out_dir = Path(campaign_dir).resolve(), Path(out_dir)
    mat = cfg['material']['content']
    _require(int(mat['groups']) == 2, 'campaign E3 is the two-group infinite medium')
    camp_path = campaign_dir / CAMPAIGN
    camp = json.loads(camp_path.read_text())
    _require(camp.get('phase') == PHASE and camp['config']['sha256'] == cfg['sha256'],
             f'{camp_path}: not the TFM-C P6 campaign record of config {cfg["path"]}')
    cdir = campaign_dir / 'inject' / 'columns'
    cman, carr = load_injection_columns(cdir)
    _require(cman['config']['sha256'] == cfg['sha256'], 'the columns come from another config')
    _require(int(cman['n_bins']) == 1, 'E3 judges the infinite medium on the one-bin mesh')
    ref, ident = _e3_reference_identities(mat)
    a = mg_arrays(mat)
    G, T, nb = int(cman['n_groups']), int(cman['n_types']), int(cman['n_batches'])
    s = np.asarray(carr['source_fraction'])
    # ---- M3, M4: columns and first moments (bin 0 -> bin 0, site j = g)
    J_mg = carr['moments'][0, :, 0, :]                   # (t, g)
    J_sd = carr['moments_std'][0, :, 0, :]
    M1_mg, M1_sd = carr['moments'][1, :, 0, :], carr['moments_std'][1, :, 0, :]
    Jx, M1x = ref['columns']['J'], ref['columns']['M'][1]
    d3, se3 = J_mg / Jx - 1.0, J_sd / Jx
    d4, se4 = M1_mg / M1x - 1.0, M1_sd / M1x
    mb = carr['moments_batch'][:, :2, :, 0, :]                      # (batch, m, t, g)
    loo = (mb.sum(axis=0)[None] - mb) / (nb - 1)                    # delete-1 means
    jk = {'J': _jackknife(loo[:, 0]) / Jx, 'M1': _jackknife(loo[:, 1]) / M1x}
    jk_vs_std = {'J': float(np.max(np.abs(jk['J'] - se3) / se3)),
                 'M1': float(np.max(np.abs(jk['M1'] - se4) / se4))}
    # ---- M5: responses from the MG columns, jackknife over the paired batches
    rates = {(0, E3_ABSORBER_GROUP): ref['response']['rate_per_unit_birth']}
    full = _e3_responses(carr, mat, rates, E3_W)
    Kx = np.stack([ref['response'][d] for d in E3_DETECTORS], axis=1)     # (w, det)
    den = np.abs(Kx).max(axis=0)
    rep_E, rep_B = [], []
    for i in range(nb):
        keep = [b for b in range(nb) if b != i]
        sub = dict(carr, moments=carr['moments_batch'][keep].mean(axis=0),
                   absorption=carr['absorption_batch'][keep].mean(axis=0))
        r = _e3_responses(sub, mat, rates, E3_W)
        rep_E.append(r['E'])
        rep_B.append(r['B'])
    seE = _jackknife(np.array(rep_E)) / den[None, :]
    seB = _jackknife(np.array(rep_B)) / den[None, :]
    dE = np.abs(full['E'] - Kx) / den[None, :]
    dB = np.abs(full['B'] - Kx) / den[None, :]
    # exact columns with the same kernel form (the deterministic part of d, reported)
    xcols = {'moments': ref['manufactured_cols'].moments,
             'absorption': ref['manufactured_cols'].absorption,
             'sites': np.array([(0, g) for g in range(G)]), 'edges_eV': carr['edges_eV'],
             'mesh_dims': np.array([1, 1, 1])}
    det_part = _e3_responses(xcols, mat, rates, E3_W)
    dE_det = np.abs(det_part['E'] - Kx) / den[None, :]
    dB_det = np.abs(det_part['B'] - Kx) / den[None, :]
    v3 = _verdict(d3, se3, E3_TOL['M3'])
    v4 = _verdict(d4, se4, E3_TOL['M4'])
    v5 = _verdict(dE, seE, E3_TOL['M5'])
    disc_ok = bool(np.all(dB.max(axis=0) > E3_DISCRIMINATION[0]))
    disc_res = bool(np.all(seB <= E3_DISCRIMINATION[1]))
    v5['discrimination'] = {
        'pass': disc_ok, 'resolved': disc_res, 'threshold': E3_DISCRIMINATION[0],
        'se_max_resolved': E3_DISCRIMINATION[1],
        'max_over_W_by_detector': dict(zip(E3_DETECTORS, dB.max(axis=0).tolist())),
        'max_se': float(seB.max()),
        'verdict': ('pass' if disc_ok else 'fail') if disc_res else 'unresolved'}
    v5['verdict_combined'] = ('unresolved' if 'unresolved' in (v5['verdict'],
                                                              v5['discrimination']['verdict'])
                              else 'pass' if v5['pass'] and disc_ok else 'fail')
    # ---- M2, M6: the run records of the group exports
    runs, m2_items, m6_items = [], [], []
    for e in cman['exports']:
        ed = _locate(e['path'], cdir, lambda q: q.is_dir() and (q / MANIFEST).is_file()
                     and P.sha256(q / MANIFEST) == e['manifest_sha256'],
                     f'injection export {e["path"]}')
        em = json.loads((ed / MANIFEST).read_text())
        g = int(em['injection']['group'])
        bv = binary_values(em['openmc_run_binary'])
        host = (em.get('run_host') or {}).get('hostname')
        m2 = {'group': g, 'n_particles': em['budget']['n_particles'],
              'n_batches': em['budget']['n_batches'], 'seed': em['budget']['seed'],
              'omp_num_threads': em.get('omp_num_threads'),
              'budget_source': em.get('budget_source'), 'wall_time_s': em.get('run_wall_time_s')}
        m2['pass'] = bool(m2['n_particles'] == E3_BUDGET['particles']
                          and m2['n_batches'] == E3_BUDGET['batches']
                          and m2['seed'] == E3_SEEDS[g]
                          and m2['omp_num_threads'] == E3_BUDGET['threads']
                          and m2['budget_source'] == 'config'
                          and m2['wall_time_s'] is not None
                          and m2['wall_time_s'] <= E3_BUDGET['wall_max_s'])
        m6 = {'group': g, 'host': host, **bv, 'inputs_sha256': em.get('run_inputs_sha256'),
              'statepoint_sha256': em.get('statepoint_sha256')}
        m6['pass'] = bool(host and all(bv.values()) and m6['inputs_sha256']
                          and bv == {k: P3_BUILD[k] for k in BUILD_KEYS})
        m2_items.append(m2)
        m6_items.append(m6)
        runs.append({'group': g, 'export': _rec_path(given, ed),
                     'export_manifest_sha256': e['manifest_sha256']})
    v2 = {'items': m2_items, 'pass': all(i['pass'] for i in m2_items) and len(m2_items) == G,
          'definition': E3_DEFINITIONS['M2']}
    v6 = {'items': m6_items, 'pass': all(i['pass'] for i in m6_items) and len(m6_items) == G,
          'p3_build_pin': {k: P3_BUILD[k] for k in BUILD_KEYS},
          'definition': E3_DEFINITIONS['M6']}
    for v in (v2, v6):
        v['verdict'] = 'pass' if v['pass'] else 'fail'
    gates = {'E3-M2': v2, 'E3-M3': dict(v3, definition=E3_DEFINITIONS['M3']),
             'E3-M4': dict(v4, definition=E3_DEFINITIONS['M4']),
             'E3-M5': dict(v5, definition=E3_DEFINITIONS['M5']), 'E3-M6': v6}
    words = {'E3-M2': v2['verdict'], 'E3-M3': v3['verdict'], 'E3-M4': v4['verdict'],
             'E3-M5': v5['verdict_combined'], 'E3-M6': v6['verdict']}
    passed = all(w == 'pass' for w in words.values())
    unresolved = sorted(k for k, w in words.items() if w == 'unresolved')
    tlab = ['prompt'] + [f'delayed_{f}' for f in range(1, T)]
    reports = {
        'columns': {f'{tlab[t]}_g{g}': {'mg': float(J_mg[t, g]), 'exact': float(Jx[t, g]),
                                        'd': float(d3[t, g]), 'se': float(se3[t, g])}
                    for t in range(T) for g in range(G)},
        'first_moments': {f'{tlab[t]}_g{g}': {'mg': float(M1_mg[t, g]), 'exact': float(M1x[t, g]),
                                              'd': float(d4[t, g]), 'se': float(se4[t, g])}
                          for t in range(T) for g in range(G)},
        'second_moments_reported': {
            f'{tlab[t]}_g{g}': {'mg': float(carr['moments'][2, t, 0, g]),
                                'exact': float(ref['columns']['M'][2, t, g]),
                                'd': float(carr['moments'][2, t, 0, g]
                                           / ref['columns']['M'][2, t, g] - 1.0),
                                'se': float(carr['moments_std'][2, t, 0, g]
                                            / ref['columns']['M'][2, t, g])}
            for t in range(T) for g in range(G)},
        'absorption_reported': {
            f'g{g}': {'mg': float(carr['absorption'][0, 0, g]),
                      'exact': float(ref['columns']['absorption'][0, g]),
                      'd': float(carr['absorption'][0, 0, g] / ref['columns']['absorption'][0, g]
                                 - 1.0)} for g in range(G)},
        'jackknife_vs_tally_std_max_rel': jk_vs_std,
        'responses': {det: {'omega': list(E3_W),
                            'K_exact': [str(complex(z)) for z in Kx[:, i]],
                            'abs_max_exact': float(den[i]),
                            'd_E': dE[:, i].tolist(), 'se_E': seE[:, i].tolist(),
                            'd_B': dB[:, i].tolist(), 'se_B': seB[:, i].tolist(),
                            'pointwise_rel_E': (np.abs(full['E'][:, i] - Kx[:, i])
                                                / np.abs(Kx[:, i])).tolist(),
                            'pointwise_rel_B': (np.abs(full['B'][:, i] - Kx[:, i])
                                                / np.abs(Kx[:, i])).tolist(),
                            'deterministic_part_d_E_exact_columns_two_moment':
                                dE_det[:, i].tolist(),
                            'deterministic_part_d_B_exact_columns': dB_det[:, i].tolist()}
                      for i, det in enumerate(E3_DETECTORS)},
        'k_operator_mg': full['k'], 'k_inf_exact': material_constants_mg(mat)['k_inf'],
        'tfm_backward_error_max': full['backward_error_max'],
        'absorber': {'group': E3_ABSORBER_GROUP, 'eps': E3_EPS,
                     'rate_per_unit_birth_exact': ref['response']['rate_per_unit_birth'],
                     'strength': ref['response']['strength']},
        'source_fraction': s.tolist(), 'reference_identities': ident}
    body = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': INJ_PHASE,
            'task': INJ_TASK, 'kind': KIND_GATES, 'campaign': 'E3', 'passed': passed,
            'gate_summary': words, 'unresolved': unresolved, 'gates': gates,
            'reports': reports, 'rule': E3_RULE,
            'stop_for_owner': bool(unresolved) or not passed,
            'preregistered': {'W_rad_s': list(E3_W), 'tolerances': E3_TOL,
                              'discrimination': E3_DISCRIMINATION, 'seeds': E3_SEEDS,
                              'budget': E3_BUDGET, 'absorber_group': E3_ABSORBER_GROUP,
                              'eps': E3_EPS, 'detectors': E3_DETECTORS,
                              'identity_rtol': E3_IDENTITY_RTOL},
            'E3-M1': 'judged outside this record (G = 1 neutrality of mg-generate against the '
                     'base tool)',
            'harmonic_convention': 'exp(+i omega t)', 'frequency_unit': 'rad/s',
            'applicability': 'code verification of OpenMC MG injection columns and continuation '
                             'E against the exact two-group infinite medium (medium M2; not '
                             'nuclear data)'}
    arrays = {'omega': np.asarray(E3_W), 'K_exact': Kx, 'K_E_mg': full['E'],
              'K_B_mg': full['B'], 'K_E_jackknife': np.array(rep_E),
              'K_B_jackknife': np.array(rep_B), 'J_exact': Jx, 'M_exact': ref['columns']['M'],
              'J_mg': J_mg, 'J_std': J_sd, 'M1_mg': M1_mg, 'M1_std': M1_sd}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (GATES_NPZ + '.partial.npz')
    np.savez(tmp, **arrays)
    tmp.replace(out_dir / GATES_NPZ)
    P.write_atomic(out_dir / GATES_JSON, _dumps(body))
    inputs = {'campaign': {'path': _rec_path(given, camp_path), 'sha256': P.sha256(camp_path)},
              'config': {k: cfg[k] for k in ('path', 'sha256', 'config_hash')},
              'material': {k: cfg['material'][k] for k in ('path', 'sha256', 'config_hash')},
              'columns': {'path': _rec_path(given, cdir), 'manifest_sha256':
                          P.sha256(cdir / MANIFEST),
                          'npz_sha256': cman['artifacts_sha256'][INJ_COLUMNS_NPZ]},
              'runs': runs}
    man = {'artifact_schema_version': ARTIFACT_SCHEMA_VERSION, 'phase': INJ_PHASE,
           'task': INJ_TASK, 'kind': KIND_GATES, 'campaign': 'E3', 'generation_date': P.now(),
           'passed': passed, 'gate_summary': words, 'inputs': inputs,
           'outputs': {nm: P.sha256(out_dir / nm) for nm in (GATES_JSON, GATES_NPZ)},
           'tool': _tool_record(), 'code_snapshot': code_snapshot(), 'host': host_record(),
           'python': _pf.python_version(), 'numpy': np.__version__,
           'argv': list(argv), 'wall_time_s': time.time() - t0,
           'exit_code_rule': '0 every gate passes, 1 a gate fails or is unresolved, 2 invalid '
                             'execution'}
    P.write_atomic(out_dir / MANIFEST, _dumps(man))
    return out_dir / MANIFEST, passed


# ================================================== P7b4: the new build
#
# Card TASK-20261002-02 P7b4 and its addendum (2026-10-09): the build of
# record tfm-tallies-p7b (refs/p7b2/build = 407ddfefc, prefix openmc-p7b/,
# build record 00runs/tfm_c/2026-10-08/p7b2-build/build_record.json) with
# the TFM birth-inheritance opt-in <secondary_birth_inheritance>, the
# neutrality runs (D3: N0 host control on the P3 build, N1 on the new build),
# the eigenvalue rerun wrapper (D2: N2), the exporter control X0, the array
# classification (N2), the convention measurement (d) with the P3/P5 rerun
# rule (N3, the D4 record) and the build-link record (D5, read by
# msrnoise.tfm.validate.load_gate_record). Everything that a gate needs is
# fixed below, before any run (preregistered in the card).
#
# The opt-in element is written as ONE added line of text (the one-element
# rule), never through the .venv openmc.Settings, which does not know the
# setting and drops the element (addendum G-3). The statepoint attribute is
# read with h5py (int8, > 0 = on).

P7B4_PHASE = 'TFM-C P7b4'
OPT_IN_TAG = 'secondary_birth_inheritance'
OPT_IN_TEXT = {'on': 'true', 'off': 'false'}
BUILD_RECORD_SHA256 = '8356a9ceb36370baf816ef9d589ecc0d526c33aed5098b42837de424862a71e3'
BUILD_KEYS = ('executable_sha256', 'libopenmc_sha256', 'commit_hash_printed')
P3_BUILD = {'executable_sha256': 'c9cf7cfe23aafcb2fc6239b62135c3875842d469981c73d87fe7f4dea0490d44',
            'libopenmc_sha256': 'd02cc69bd8b854b70ea50453c16c3afe92f01b2079c4afc120a29c41cf7724b7',
            'commit_hash_printed': '1f95c65b97d0fc14cfaf0b358ad8058e56f84bd8'}
# TASK-20261013-04 P2 (E3.1): the necluster worker build of record, beside
# P3_BUILD and never merged into it. Same pinned source (tfm-tallies-p7b
# 407ddfefc) built with -march=native on a worker, so a different compiler,
# HDF5 and MPI give a different libopenmc sha256 by construction (card F7);
# measured values re-verified live on the worker 2026-10-14 (executable and
# libopenmc sha256, printed commit). Selected only by the explicit build name
# 'necluster' (E3.2); P3_BUILD and BUILD_RECORD_SHA256 above are byte-unchanged.
NECLUSTER_BUILD_NAME = 'necluster'
NECLUSTER_BUILD = {'executable_sha256': '290fa04ad9cbb45af1f169a679784c05e91d3b991dd5444bc560d836c3e52528',
                   'libopenmc_sha256': '1fa00279dd8c7f391e51a507e09a40d2efeaf5a3e8f9a397c4f8fae2ebfd55e0',
                   'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
NECLUSTER_BUILD_LABEL = ('necluster build (tfm-tallies-p7b 407ddfefc, worker -march=native; '
                         'a different build from P3 and the owl P7b2 build by construction)')
# TASK-20261121-03 P1t3: the TACC build of record (P1t2), beside NECLUSTER_BUILD and never
# merged into it. Same pinned source (tfm-tallies-p7b 407ddfefc, from a bundle of
# refs/p7b2/build) built on a tacc-bergamo partition node with -march=native, gcc 11.2.0,
# HDF5 1.14.6 serial, MPI off (P1t2 B-1..B-5), so its libopenmc sha256 differs from every
# other build by construction. Values from the P1t2 build record, redacted copy
# 00runs/TASK-20261121-03/P1t2/build_record_tacc.json, sha256 TACC_BUILD_RECORD_SHA256
# (= summary.json build_values.build_record_sha256). Selected only by the explicit build name
# 'tacc', and only where P1a and P1d take 'necluster' (eigen-replica, fixed-source and
# eg-control generate); P3_BUILD, BUILD_RECORD_SHA256 and NECLUSTER_BUILD are byte-unchanged.
TACC_BUILD_NAME = 'tacc'
TACC_BUILD = {'executable_sha256': 'a3c81ec19027f2f2931511dc3d2ae7bbda0246b02b5f8452f5a6c57a0db8d93b',
              'libopenmc_sha256': '4ab46268e414eaf8e5a37463fda2b29ff2773ee226dafd2a89e91a8e4e86f561',
              'commit_hash_printed': '407ddfefce3481d4d01a5942cf485b054f4d7978'}
TACC_BUILD_RECORD_SHA256 = '53ea10c3de16d47c0ad03aaba05d44f037d28888485a5c36198855fae40fb3f7'
TACC_BUILD_LABEL = ('tacc build (tfm-tallies-p7b 407ddfefc, tacc-bergamo node -march=native, gcc '
                    '11.2.0, HDF5 1.14.6 serial, MPI off; a different build from P3, the owl P7b2 '
                    'build and necluster by construction)')
XS_SHA256 = '2789cb61537a56a14b555ca97f439ed14896bd6db9bfe6460e066db3c96843db'   # reprov's library
RUN_THREADS = '12'                 # P7b4 runs: OMP_NUM_THREADS (the wrappers refuse another)
CLEAN_BASE_SP_SHA256 = 'd8c9a5398f3ef430636a2654b60f8d0be800e3ddb8e466470243fb4adc44b45e'
BORN_SP_SHA256 = 'ea35cee7f91beff678404e9fcf6eec375b2997f962dc62bbc0a095f3df2152b1'
REPROV_SEED1_SP_SHA256 = 'a82e259246cce7d02d08a54a80ca30dacb63bfab38a27fe157225b8d0e95bf01'
_CLEAN_INPUTS = {
    'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
    'settings.xml': 'c6fd0b9a02192e7b05e0a9089c6905266d3834c20eba6d3bdbebe7d3994365c1',
    'tallies.xml': '92d40e8a718dc04b20c1e5c5432a8e6963acbd70232afd18d35ff5754d8d66e0'}
NEUTRALITY_INPUTS = {   # card P7b4 D3: the inputs copied byte for byte, and their reference
    'clean_base': {'inputs': _CLEAN_INPUTS, 'reference_sha256': CLEAN_BASE_SP_SHA256,
                   'source': '00runs/tfm_b_p1/2026-10-01/clean_base'},
    'born': {'inputs': dict(_CLEAN_INPUTS, **{
        'tallies.xml': '2a85585a382fce631358125f92ad34170aa10ee9726d47b03d299a95283fc2a8'}),
        'reference_sha256': BORN_SP_SHA256, 'source': '00runs/tfm_b_p3/2026-10-02/neutrality/born'}}
BANK_SITES = 10000
BANK_FIELDS = ('r', 'u', 'E', 'time', 'wgt', 'delayed_group', 'surf_id', 'particle')
BANK_ITEMSIZE = 84                 # 2 Position + 3 double + 3 int (addendum G-4)
E_RTOL = 1e-12                     # class E (P7b common constraints; abs-max denominators)
M_RTOL = 1e-12                     # class M (CLK monotone)
LAMBDA_BOUNDS = (-1e-12, 1e-4)     # N1: Lambda(new)/Lambda(ref) - 1; QD2: >= -1e-12 counts as >= 0
N3_SE_FACTOR = 0.1                 # N3: |Delta| <= 0.1 se (preregistered)
N3_VERDICTS = ('P3/P5 stand', 'rerun')
IFP_SCORES = ('ifp-denominator', 'ifp-beta-numerator', 'ifp-time-numerator')
NEUTRALITY_SPEC, NEUTRALITY_RUN = 'tfm_c_neutrality_spec.json', 'tfm_c_neutrality_run.json'
RERUN_GEN, RERUN_RUN = 'tfm_c_rerun_generate.json', 'tfm_c_rerun_run.json'
KIND_NEUTRALITY = 'tfm_c neutrality'
KIND_N0 = 'tfm_c neutrality n0'
KIND_X0 = 'tfm_c exporter control x0'
KIND_CLASSIFY = 'tfm_c n2 classification'
KIND_CONVENTION = 'tfm_c convention measurement'
KIND_BUILD_LINK = 'tfm_c build link'     # validate.load_gate_record dispatches on it
BUILD_LINK_PHASE = 'TFM-C P7b'


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    tmp = Path(path).with_name(Path(path).name + '.partial')
    tmp.write_bytes(data)
    tmp.replace(path)


def build_record_pins(path) -> dict:
    """The build of record from its build record (P7b2): refused unless the
    file's sha256 is BUILD_RECORD_SHA256 and its openmc_v_prefix prints the
    record's branch_head. Returns the executable and libopenmc sha256 of the
    prefix, the printed commit, the -v text and {path, sha256}."""
    _require(path, 'the build record is required (--build-record PATH)')
    p = Path(path).expanduser().resolve()
    _require(p.is_file(), f'build record {p} not found')
    sha = P.sha256(p)
    _require(sha == BUILD_RECORD_SHA256, f'build record {p} sha256 {sha} is not the build of '
             f'record {BUILD_RECORD_SHA256}')
    rec = json.loads(p.read_text())
    s = rec.get('sha256') or {}
    pins = {'executable_sha256': s.get('prefix_bin'), 'libopenmc_sha256': s.get('prefix_lib'),
            'commit_hash_printed': rec.get('branch_head')}
    _require(all(isinstance(v, str) and v for v in pins.values()),
             f'build record {p} lacks sha256.prefix_bin/prefix_lib or branch_head')
    m = re.search(r'^Commit hash:\s*(\S+)', str(rec.get('openmc_v_prefix') or ''), re.M)
    _require(m is not None and m.group(1) == pins['commit_hash_printed'],
             f'build record {p}: openmc_v_prefix prints {m.group(1) if m else None}, not the '
             f'branch_head {pins["commit_hash_printed"]}')
    opt = rec.get('opt_in') or {}
    _require(opt.get('settings_xml_element') == OPT_IN_TAG,
             f'build record {p}: the opt-in element is {opt.get("settings_xml_element")!r}')
    return dict(pins, build_record={'path': str(p), 'sha256': sha},
                openmc_v_output=rec['openmc_v_prefix'],
                source='build record sha256.prefix_bin, sha256.prefix_lib, branch_head')


def resolve_build_pins(build_name, build_record, allow_tacc=False) -> dict:
    """The expected-build pins for a generate step that names its build
    explicitly (TASK-20261013-04 P2, E3.2): 'necluster' = the NECLUSTER_BUILD
    pins (a --build-record alongside is refused: the two namings are
    exclusive, and the cluster build is never selected by fallback); 'p7b2'
    or None = the P7b2 build of record named by its build-record file
    (sha256 BUILD_RECORD_SHA256; a missing file is refused by
    build_record_pins). Any other name is refused. A generate that names
    neither is not of record. TASK-20261121-03 P1t3: with allow_tacc (the
    P1a/P1d generates only) 'tacc' = the TACC_BUILD pins, exclusive with
    --build-record as necluster; elsewhere 'tacc' is refused."""
    if allow_tacc and build_name == TACC_BUILD_NAME:
        _require(build_record is None, '--build-record and --build tacc name different builds; '
                 'pass exactly one')
        return dict(TACC_BUILD, build_record=None, openmc_v_output=None,
                    source='TACC_BUILD (TASK-20261121-03 P1t2; the tacc-bergamo node -march=native '
                           'build, build record 00runs/TASK-20261121-03/P1t2/build_record_tacc.json '
                           f'sha256 {TACC_BUILD_RECORD_SHA256})')
    _require(build_name in (None, 'p7b2', NECLUSTER_BUILD_NAME),
             f'--build {build_name!r}: choose p7b2 or {NECLUSTER_BUILD_NAME}'
             + (f' or {TACC_BUILD_NAME}' if allow_tacc else ''))
    if build_name == NECLUSTER_BUILD_NAME:
        _require(build_record is None, '--build-record and --build necluster name different '
                'builds; pass exactly one')
        return dict(NECLUSTER_BUILD, build_record=None, openmc_v_output=None,
                    source='NECLUSTER_BUILD (TASK-20261013-04 P2; the worker -march=native '
                           'build, measured and re-verified live 2026-10-14)')
    return build_record_pins(build_record)


def binary_values(binary: dict) -> dict:
    """(executable sha256, libopenmc sha256, printed commit) of a
    binary_provenance record."""
    return {'executable_sha256': binary.get('sha256'),
            'libopenmc_sha256': (binary.get('libopenmc') or {}).get('sha256'),
            'commit_hash_printed': binary.get('commit_hash_printed')}


def build_check(openmc_binary, expected: dict) -> tuple[dict, dict]:
    """Hash what this environment executes (binary_provenance: the resolved
    executable, the libopenmc that ldd resolves here, the printed commit) and
    compare the three values with the expected ones."""
    _require(Path(openmc_binary).is_absolute(), 'call the OpenMC executable by its full path')
    binary = B.binary_provenance(openmc_binary)
    got = binary_values(binary)
    want = {k: expected.get(k) for k in BUILD_KEYS}
    return binary, {'got': got, 'expected': want, 'equal': got == want,
                    'unequal_keys': [k for k in BUILD_KEYS if got[k] != want[k]]}


def prerun_check(run_dir: Path, openmc_binary, expected: dict) -> tuple[dict, dict]:
    """The wrappers' pre-run check (D2 step 4, D3): the three build values,
    OMP_NUM_THREADS = RUN_THREADS and the cross-section library sha256
    XS_SHA256 ($OPENMC_CROSS_SECTIONS). Returns (binary, record)."""
    binary, chk = build_check(openmc_binary, expected)
    xs = P.cross_section_library(None, run_dir)
    omp = os.environ.get('OMP_NUM_THREADS')
    rec = {'build': chk, 'OMP_NUM_THREADS': omp, 'threads_expected': RUN_THREADS,
           'cross_sections': xs, 'cross_sections_expected_sha256': XS_SHA256,
           'host': platform.node(), 'checked': P.now()}
    rec['pass'] = bool(chk['equal'] and omp == RUN_THREADS and xs['sha256'] == XS_SHA256)
    return binary, rec


def add_opt_in_line(text: str, value: str) -> str:
    """settings.xml text with ONE line <secondary_birth_inheritance>value</...>
    inserted before the closing </settings> line, at the indentation of the
    root's first child. Refused when the element is already present anywhere
    or the closing tag is not alone on the last line."""
    _require(value in OPT_IN_TEXT.values(), f'opt-in value {value!r} is not true/false')
    root = ET.fromstring(text.encode())
    _require(root.tag == 'settings', f'root element <{root.tag}> is not <settings>')
    _require(not any(n.tag == OPT_IN_TAG for n in root.iter()),
             f'settings already hold <{OPT_IN_TAG}>')
    lines = text.splitlines(keepends=True)
    content = [i for i, ln in enumerate(lines) if ln.strip()]
    close = [i for i, ln in enumerate(lines) if ln.strip() == '</settings>']
    _require(len(close) == 1 and close[0] == content[-1],
             'the closing </settings> is not alone on the last line')
    child = next((ln for ln in lines[:close[0]] if ln.lstrip().startswith('<')
                  and not ln.lstrip().startswith(('<?', '<settings', '<!--'))), None)
    _require(child is not None, 'settings have no child element')
    indent = child[:len(child) - len(child.lstrip())]
    ending = '\r\n' if child.endswith('\r\n') else '\n'
    new = f'{indent}<{OPT_IN_TAG}>{value}</{OPT_IN_TAG}>{ending}'
    return ''.join(lines[:close[0]] + [new] + lines[close[0]:])


def one_element_check(src: bytes, final: bytes, value: str) -> dict:
    """The one-element rule (addendum D1/D2/D3): the final settings.xml is
    the source plus exactly one added line <secondary_birth_inheritance>X
    </secondary_birth_inheritance> (difflib on lines kept with their ends: 1
    insertion, 0 deletions, any indentation), X = value ('true' or
    'false'), and its ElementTree is the source tree plus that one child of
    the root (tag and text, no attributes, no children; C14N, whitespace-only
    text stripped)."""
    import difflib
    out = {'value': value, 'element': OPT_IN_TAG}
    try:
        a = src.decode('utf-8').splitlines(keepends=True)
        b = final.decode('utf-8').splitlines(keepends=True)
    except UnicodeDecodeError as exc:
        return dict(out, reason=f'not UTF-8 text ({exc})', **{'pass': False})
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != 'equal']
    out['opcodes'] = [list(op) for op in ops]
    out['diff_lines'] = [ln.rstrip('\r\n') for ln in difflib.unified_diff(
        a, b, 'settings.xml (source)', 'settings.xml (final)', n=1)]
    want = f'<{OPT_IN_TAG}>{value}</{OPT_IN_TAG}>'
    text_ok = (value in OPT_IN_TEXT.values() and len(ops) == 1 and ops[0][0] == 'insert'
               and ops[0][2] - ops[0][1] == 0 and ops[0][4] - ops[0][3] == 1
               and b[ops[0][3]].strip() == want)
    out['text_rule'] = {'insertions': sum(op[4] - op[3] for op in ops if op[0] == 'insert'),
                        'deletions_or_replacements': sum(1 for op in ops if op[0] != 'insert'),
                        'added_line': b[ops[0][3]].rstrip('\r\n') if text_ok else None,
                        'pass': bool(text_ok)}
    tree_ok, why = False, ''
    try:
        ra, rb = ET.fromstring(src), ET.fromstring(final)
        kids = [c for c in rb if c.tag == OPT_IN_TAG]
        every = [n for n in rb.iter() if n.tag == OPT_IN_TAG]
        if any(n.tag == OPT_IN_TAG for n in ra.iter()):
            why = 'the source already holds the element'
        elif len(kids) != 1 or len(every) != 1:
            why = f'{len(every)} <{OPT_IN_TAG}> elements, {len(kids)} root children'
        elif kids[0].attrib or len(kids[0]) or (kids[0].text or '') != value:
            why = 'the element has attributes, children or another text'
        elif len(rb) != len(ra) + 1:
            why = 'the root gained or lost other children'
        else:
            rb.remove(kids[0])
            tree_ok = _canon(ra) == _canon(rb)
            why = '' if tree_ok else 'the trees differ beyond the element'
    except ET.ParseError as exc:
        why = f'XML parse error: {exc}'
    out['tree_rule'] = {'pass': bool(tree_ok), 'reason': why}
    out['src_sha256'] = _bytes_sha256(src)
    out['final_sha256'] = _bytes_sha256(final)
    out['pass'] = bool(text_ok and tree_ok)
    return out


def _canon(element) -> str:
    """C14N 2.0 of an element with whitespace-only text stripped."""
    return ET.canonicalize(ET.tostring(element), strip_text=True)


def _bytes_sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def write_opt_in(path: Path, flag: str, source: Path | None = None) -> dict:
    """Write path = source (default: path itself) plus the opt-in line for
    flag 'on'/'off' (one-element rule, checked on the bytes read back)."""
    _require(flag in OPT_IN_TEXT, f'--birth-inheritance {flag!r}: choose on or off')
    path = Path(path)
    src = Path(source or path).read_bytes()
    final = add_opt_in_line(src.decode('utf-8'), OPT_IN_TEXT[flag]).encode('utf-8')
    chk = one_element_check(src, final, OPT_IN_TEXT[flag])
    _require(chk['pass'], f'the opt-in line breaks the one-element rule: {chk}')
    _write_bytes_atomic(path, final)
    back = path.read_bytes()
    _require(back == final, f'{path} read back differs from what was written')
    chk = one_element_check(src, back, OPT_IN_TEXT[flag])
    _require(chk['pass'], f'{path} breaks the one-element rule: {chk}')
    return dict(chk, flag=flag, path=str(path.resolve()),
                source=str(Path(source or path).resolve()))


def statepoint_opt_in(sp_path) -> dict | None:
    """The statepoint root attribute secondary_birth_inheritance (h5py),
    None when absent (not the new build)."""
    import h5py
    with h5py.File(sp_path, 'r') as f:
        if OPT_IN_TAG not in f.attrs:
            return None
        v = np.asarray(f.attrs[OPT_IN_TAG])
    return {'value': int(v.item()), 'dtype': str(v.dtype), 'on': bool(int(v.item()) > 0)}


def opt_in_matches(attr: dict | None, flag: str) -> bool:
    """The attribute against the flag: 'none' (P3 build) needs no attribute;
    'on'/'off' need the attribute with > 0 equal to the flag."""
    if flag == 'none':
        return attr is None
    return attr is not None and attr['on'] == (flag == 'on')


def r_bank(sp_path, ref_path) -> dict:
    """R-BANK (addendum): both statepoints hold a source_bank of BANK_SITES
    sites with equal dtype (descr; the 84-byte, 8-field type), their bytes
    are equal in file order, and neither has a birth_mesh_bin dataset (which
    would mean the inputs differ: stop). Nothing else is compared."""
    import h5py
    with h5py.File(sp_path, 'r') as a, h5py.File(ref_path, 'r') as b:
        rec = {'statepoint': str(sp_path), 'reference': str(ref_path),
               'birth_mesh_bin_present': {'statepoint': 'birth_mesh_bin' in a,
                                          'reference': 'birth_mesh_bin' in b}}
        if 'source_bank' not in a or 'source_bank' not in b:
            return dict(rec, stop=False, reason='source_bank missing', **{'pass': False})
        da, db = a['source_bank'], b['source_bank']
        xa, xb = da[()], db[()]
    ta, tb = xa.dtype, xb.dtype
    rec.update(n_sites=[int(x.shape[0]) if x.ndim else None for x in (xa, xb)],
               itemsize=[int(ta.itemsize), int(tb.itemsize)],
               fields=[list(ta.names or ()), list(tb.names or ())],
               descr_equal=bool(ta.descr == tb.descr and ta == tb),
               bytes_equal=bool(xa.shape == xb.shape and xa.tobytes() == xb.tobytes()))
    stop = any(rec['birth_mesh_bin_present'].values())
    ok = (rec['n_sites'] == [BANK_SITES, BANK_SITES] and rec['descr_equal']
          and rec['itemsize'] == [BANK_ITEMSIZE, BANK_ITEMSIZE]
          and rec['fields'] == [list(BANK_FIELDS)] * 2 and rec['bytes_equal'] and not stop)
    rec['stop'] = bool(stop)
    if stop:
        rec['reason'] = 'a birth_mesh_bin dataset is present: the inputs differ (stop)'
    rec['pass'] = bool(ok)
    rec['definition'] = ('R-BANK: source_bank of 10000 sites in both, equal dtype descr (84-byte, '
                         '8-field file type), tobytes() equal in file order; no birth_mesh_bin '
                         'dataset in either; attributes, other datasets and file bytes not '
                         'compared')
    return rec


def statepoint_values(sp_path) -> dict:
    """k_combined (mean, std), the unfiltered IFP tally means (results[0, j,
    0] / n_realizations), Lambda = time / (denominator k_combined mean) and
    beta = beta numerator / denominator, and the opt-in attribute."""
    import h5py
    with h5py.File(sp_path, 'r') as f:
        kc = [float(x) for x in f['k_combined'][()]]
        ifp = None
        for name in f['tallies']:
            if not name.startswith('tally '):
                continue
            g = f['tallies'][name]
            scores = [s.decode() for s in g['score_bins'][()]]
            if int(g['n_filters'][()]) == 0 and 'ifp-denominator' in scores:
                n = int(g['n_realizations'][()])
                res = g['results'][()]
                ifp = {s: float(res[0, j, 0] / n) for j, s in enumerate(scores)}
                ifp_tally = name
                break
        _require(ifp is not None and all(s in ifp for s in IFP_SCORES),
                 f'{sp_path}: no unfiltered IFP tally with {IFP_SCORES}')
    lam = ifp['ifp-time-numerator'] / (ifp['ifp-denominator'] * kc[0])
    return {'k_combined': kc, 'ifp': {s: ifp[s] for s in IFP_SCORES}, 'ifp_tally': ifp_tally,
            'lambda_eff_s': lam, 'beta_eff': ifp['ifp-beta-numerator'] / ifp['ifp-denominator'],
            'opt_in_attribute': statepoint_opt_in(sp_path),
            'definitions': {'k_combined': "statepoint dataset 'k_combined' (mean, std)",
                            'lambda_eff_s': 'ifp-time-numerator / (ifp-denominator x k_combined '
                                            'mean), unfiltered IFP tally means',
                            'beta_eff': 'ifp-beta-numerator / ifp-denominator'}}


def class_e(new, old, rtol=E_RTOL) -> dict:
    """Class E: max|new - old| / max|old| <= rtol (abs-max denominator of
    old; an all-zero old needs an all-zero new). Also records the
    elementwise max relative difference over old != 0 (not gated)."""
    a, b = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    _require(a.shape == b.shape, f'shapes differ: {a.shape} vs {b.shape}')
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    den = float(np.max(np.abs(b))) if b.size else 0.0
    val = d / den if den > 0 else (0.0 if d == 0 else math.inf)
    nz = b != 0
    elem = float(np.max(np.abs(a - b)[nz] / np.abs(b)[nz])) if np.any(nz) else 0.0
    return {'class': 'E', 'value': val, 'max_abs_diff': d, 'denominator_max_abs_old': den,
            'elementwise_max_rel_old_nonzero': elem, 'limit': rtol, 'pass': bool(val <= rtol)}


def class_m(new, old, rtol=M_RTOL) -> dict:
    """Class M (CLK monotone): new >= old - rtol x max|old| elementwise; the
    record holds the worst (old - new) / max|old| (positive = a decrease)."""
    a, b = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    _require(a.shape == b.shape, f'shapes differ: {a.shape} vs {b.shape}')
    den = float(np.max(np.abs(b))) if b.size else 0.0
    worst = float(np.max(b - a)) if a.size else 0.0
    val = worst / den if den > 0 else (0.0 if worst <= 0 else math.inf)
    inc = float(np.max(a - b)) / den if den > 0 and a.size else 0.0
    return {'class': 'M', 'value': val, 'max_increase_rel': inc, 'denominator_max_abs_old': den,
            'n_elements_decreased_beyond_tol': int(np.count_nonzero(b - a > rtol * den)),
            'limit': rtol, 'pass': bool(val <= rtol)}


def class_m_scalar_ifp(new: float, old: float, rtol=M_RTOL) -> dict:
    """Class M for the IFP time numerator: new >= old (1 - rtol)."""
    rel = (new - old) / abs(old) if old != 0 else (0.0 if new == old else math.inf)
    return {'class': 'M', 'value': -rel, 'relative_change': rel, 'limit': rtol,
            'rule': 'new >= old (1 - 1e-12)', 'pass': bool(new >= old * (1.0 - rtol))}


def class_bitwise(new, old) -> dict:
    a, b = np.asarray(new), np.asarray(old)
    ok = a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return {'class': 'bitwise', 'dtype': [str(a.dtype), str(b.dtype)],
            'shape': [list(a.shape), list(b.shape)], 'pass': bool(ok)}


def class_r(new, old, axis: int) -> dict:
    """Class R: recorded per index of `axis` (the born bin): max|d|/max|old|."""
    a, b = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    den = float(np.max(np.abs(b))) if b.size else 0.0
    d = np.abs(a - b)
    per = np.moveaxis(d, axis, 0).reshape(d.shape[axis], -1).max(axis=1) if d.size else d
    per = per / den if den > 0 else per
    return {'class': 'R', 'max_rel_absmax': float(per.max()) if per.size else 0.0,
            'n_bins_changed': int(np.count_nonzero(per > 0)),
            'n_bins': int(d.shape[axis]) if d.ndim else 0,
            'share_reattributed': float(d.sum() / (2.0 * np.abs(b).sum())) if b.size
            and np.abs(b).sum() > 0 else 0.0,
            'note': 'recorded, no gate'}


def scalar_e(new: float, old: float, rtol=E_RTOL) -> dict:
    rel = abs(new - old) / abs(old) if old != 0 else (0.0 if new == old else math.inf)
    return {'class': 'E', 'value': rel, 'new': new, 'old': old, 'limit': rtol,
            'pass': bool(rel <= rtol)}


def lambda_rule(new: float, ref: float) -> dict:
    """N1: LAMBDA_BOUNDS[0] <= Lambda(new)/Lambda(ref) - 1 <= LAMBDA_BOUNDS[1]
    (QD2: >= -1e-12 counts as >= 0; the bound 1e-4 is a sanity limit)."""
    r = new / ref - 1.0
    return {'rule': 'N1: 0 <= Lambda(new)/Lambda(ref) - 1 <= 1e-4 (QD2: >= -1e-12 counts as 0)',
            'value': r, 'bounds': list(LAMBDA_BOUNDS), 'new': new, 'ref': ref,
            'pass': bool(LAMBDA_BOUNDS[0] <= r <= LAMBDA_BOUNDS[1])}


# ------------------------------------------------- D3: neutrality runs (N0, N1)

def neutrality_generate(source_dir, inputs_kind, out_dir, birth_inheritance,
                        build_record=None, label=None, build_name=None) -> Path:
    """D3 / N0 run directory: the four inputs copied byte for byte from
    source_dir (each sha256 must be the expected one of inputs_kind), then
    with the new build (birth_inheritance 'on' or 'off') the opt-in line
    (one-element rule); 'none' = the P3 build (N0 host control), no element.
    tfm_c_neutrality_spec.json written last: the expected build, the run
    conditions and the input sha256 (source and final). The build is named
    explicitly: 'none' takes P3_BUILD (any --build is refused); 'on'/'off'
    with --build necluster take NECLUSTER_BUILD; otherwise --build-record
    names the P7b2 build (required)."""
    _require(inputs_kind in NEUTRALITY_INPUTS, f'inputs {inputs_kind!r}: choose from '
             f'{sorted(NEUTRALITY_INPUTS)}')
    _require(birth_inheritance in ('on', 'off', 'none'),
             f'--birth-inheritance {birth_inheritance!r}: choose on, off or none (P3 build)')
    _require(build_name in (None, 'p7b2', NECLUSTER_BUILD_NAME),
             f'--build {build_name!r}: choose p7b2 or {NECLUSTER_BUILD_NAME}')
    if birth_inheritance == 'none':
        _require(build_name is None, f"--build {build_name!r} with --birth-inheritance none "
                'names two builds (none is the P3 build)')
        expected = dict(P3_BUILD, build='P3 build (tfm-tallies 1f95c65b9, prefix openmc/)',
                        build_record=None)
    elif build_name == NECLUSTER_BUILD_NAME:
        _require(build_record is None, '--build-record and --build necluster name different '
                'builds; pass exactly one')
        expected = dict(NECLUSTER_BUILD, build=NECLUSTER_BUILD_LABEL, build_record=None)
    else:
        expected = dict(build_record_pins(build_record),
                        build='build of record (refs/p7b2/build 407ddfefc, prefix openmc-p7b/)')
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (*P.RUN_INPUTS, NEUTRALITY_SPEC))
    src = Path(source_dir).resolve()
    want = NEUTRALITY_INPUTS[inputs_kind]['inputs']
    got = {n: P.sha256(src / n) for n in P.RUN_INPUTS}
    _require(got == want, f'{src}: inputs {got} are not the {inputs_kind} inputs {want}')
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in P.RUN_INPUTS:
        shutil.copyfile(src / n, out_dir / n)
        _require(P.sha256(out_dir / n) == want[n], f'copy of {n} differs from {src / n}')
    opt = None
    if birth_inheritance != 'none':
        opt = write_opt_in(out_dir / 'settings.xml', birth_inheritance, src / 'settings.xml')
    spec = {'phase': P7B4_PHASE, 'task': TASK, 'kind': 'neutrality run',
            'inputs_kind': inputs_kind, 'source_dir': str(src), 'source_inputs_sha256': got,
            'birth_inheritance': birth_inheritance, 'opt_in': opt,
            'inputs_sha256': {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS},
            'expected_build': expected, 'run_conditions': {
                'OMP_NUM_THREADS': RUN_THREADS, 'cross_sections_sha256': XS_SHA256,
                'host': 'tnas (AGENTS.md: OpenMC runs go to tnas)'},
            'reference_statepoint_sha256': NEUTRALITY_INPUTS[inputs_kind]['reference_sha256'],
            'label': label, 'generated': P.now(), 'tool': _tool_record(),
            'code_snapshot': code_snapshot()}
    P.write_atomic(out_dir / NEUTRALITY_SPEC, _dumps(spec))
    return out_dir / NEUTRALITY_SPEC


def _run_dir_listing(run_dir: Path, skip=()) -> dict:
    return {p.name: P.sha256(p) for p in sorted(Path(run_dir).iterdir())
            if p.is_file() and p.name not in skip and '.partial' not in p.name}


def neutrality_run(run_dir, openmc_binary) -> Path:
    """Run a D3/N0 directory: the pre-run check (build, threads, library),
    tools/tfm_b.py run (unchanged; run_info.json), then the binary that run
    recorded against the expected one and the statepoint attribute against
    the flag. tfm_c_neutrality_run.json last; any mismatch exits 2 and the
    run is not of record."""
    run_dir = Path(run_dir).resolve()
    spec = json.loads((run_dir / NEUTRALITY_SPEC).read_text())
    _require(spec.get('phase') == P7B4_PHASE and spec.get('kind') == 'neutrality run',
             f'{run_dir} is not a {P7B4_PHASE} neutrality run directory')
    P.refuse_existing(run_dir, (NEUTRALITY_RUN,))
    _require({n: P.sha256(run_dir / n) for n in P.RUN_INPUTS} == spec['inputs_sha256'],
             f'inputs in {run_dir} differ from the spec')
    binary, pre = prerun_check(run_dir, openmc_binary, spec['expected_build'])
    _require(pre['pass'], f'pre-run check failed (nothing run): {pre}')
    host0 = host_record()
    B.run(run_dir, binary['path'], None)
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    post = {'recorded': binary_values(info['openmc_binary']),
            'expected': {k: spec['expected_build'][k] for k in BUILD_KEYS}}
    post['equal'] = post['recorded'] == post['expected']
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir}: {len(sps)} statepoints')
    attr = statepoint_opt_in(run_dir / sps[0])
    ok_attr = opt_in_matches(attr, spec['birth_inheritance'])
    rec = {'phase': P7B4_PHASE, 'task': TASK, 'kind': 'neutrality run record',
           'run_dir': str(run_dir), 'pre_run_check': pre, 'post_run_check': post,
           'statepoint': sps[0], 'statepoint_sha256': info['statepoints_sha256'][sps[0]],
           'opt_in_attribute': attr, 'birth_inheritance': spec['birth_inheritance'],
           'attribute_matches_flag': ok_attr, 'host': platform.node(), 'host_record': host0,
           'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
           'run_info_sha256': P.sha256(run_dir / B.RUN_INFO),
           'spec_sha256': P.sha256(run_dir / NEUTRALITY_SPEC), 'wall_time_s': info['wall_time_s'],
           'files_sha256': _run_dir_listing(run_dir), 'tool': _tool_record()}
    rec['of_record'] = bool(pre['pass'] and post['equal'] and ok_attr)
    P.write_atomic(run_dir / NEUTRALITY_RUN, _dumps(rec))
    _require(rec['of_record'], f'run refused (not of record): post-run binary {post}, attribute '
             f'{attr} against the flag {spec["birth_inheritance"]}')
    return run_dir / NEUTRALITY_RUN


def _neutrality_load(run_dir) -> dict:
    """A copied-back D3/N0 run directory, checked: spec, run record of
    record, every file sha256 equal to the run record's list."""
    run_dir = Path(run_dir).resolve()
    spec = json.loads((run_dir / NEUTRALITY_SPEC).read_text())
    rec = json.loads((run_dir / NEUTRALITY_RUN).read_text())
    _require(rec.get('of_record') is True, f'{run_dir}: run not of record')
    now = _run_dir_listing(run_dir, skip=(NEUTRALITY_RUN,))
    _require(now == rec['files_sha256'], f'{run_dir}: files differ from the run record '
             f'(copy back incomplete or changed): '
             f'{sorted(set(now.items()) ^ set(rec["files_sha256"].items()))}')
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    _require(info.get('tool') == 'tfm_b run' and info.get('returncode') == 0,
             f'{run_dir}: not a successful tfm_b run')
    return {'dir': str(run_dir), 'spec': spec, 'record': rec, 'info': info,
            'statepoint': run_dir / rec['statepoint'],
            'record_sha256': P.sha256(run_dir / NEUTRALITY_RUN)}


def _check_reference(path, sha: str) -> Path:
    p = Path(path).resolve()
    got = P.sha256(p)
    _require(got == sha, f'reference {p} sha256 {got} is not {sha}')
    return p


def neutrality_n0(run_dir, clean_base, out_dir) -> Path:
    """N0, the host control (addendum): the P3 build on tnas on the
    clean-base inputs. Pass iff R-BANK against the clean base and k_combined
    (mean), ifp-denominator, ifp-beta-numerator and ifp-time-numerator are E
    against it. n0.json last."""
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('n0.json',))
    run = _neutrality_load(run_dir)
    s = run['spec']
    _require(s['birth_inheritance'] == 'none' and s['inputs_kind'] == 'clean_base'
             and {k: s['expected_build'][k] for k in BUILD_KEYS} == P3_BUILD,
             f'{run_dir} is not an N0 run (P3 build, clean-base inputs, no element)')
    ref = _check_reference(clean_base, CLEAN_BASE_SP_SHA256)
    new, old = statepoint_values(run['statepoint']), statepoint_values(ref)
    checks = {'R-BANK': r_bank(run['statepoint'], ref),
              'k_combined': scalar_e(new['k_combined'][0], old['k_combined'][0])}
    for sc in IFP_SCORES:
        checks[sc] = scalar_e(new['ifp'][sc], old['ifp'][sc])
    ok = all(c['pass'] for c in checks.values())
    res = {'phase': P7B4_PHASE, 'task': TASK, 'kind': KIND_N0, 'generated': P.now(),
           'run': {'dir': run['dir'], 'run_record_sha256': run['record_sha256'],
                   'statepoint_sha256': run['record']['statepoint_sha256'],
                   'host': run['record']['host'],
                   'OMP_NUM_THREADS': run['record']['OMP_NUM_THREADS'],
                   'binary': run['record']['post_run_check']['recorded'],
                   'inputs_sha256': s['inputs_sha256'],
                   'wall_time_s': run['record']['wall_time_s']},
           'reference': {'statepoint': str(ref), 'statepoint_sha256': CLEAN_BASE_SP_SHA256},
           'values': {'run': new, 'reference': old}, 'checks': checks,
           'k_combined_std_rel_diff_recorded': abs(new['k_combined'][1] / old['k_combined'][1] - 1),
           'rule': 'N0 passes iff R-BANK and E (1e-12) for k_combined mean and the three IFP '
                   'scores; fail: stop for the owner (QD1)',
           'pass': bool(ok), 'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / 'n0.json', _dumps(res))
    return out_dir / 'n0.json'


def _born_tally(sp_path) -> dict:
    """Tally 2 of the born inputs: [DelayedGroupBorn(0..6), MeshBorn,
    Mesh] x nu-fission (track length) -> mean (7, 256, 256) in filter order
    (first slowest)."""
    import h5py
    with h5py.File(sp_path, 'r') as f:
        g = f['tallies/tally 2']
        fl = f['tallies/filters']
        ids = [int(x) for x in g['filters'][()]]
        types = [fl[f'filter {i}']['type'][()].decode() for i in ids]
        bins = [int(fl[f'filter {i}']['n_bins'][()]) for i in ids]
        scores = [s.decode() for s in g['score_bins'][()]]
        est = g['estimator'][()].decode()
        n = int(g['n_realizations'][()])
        res = g['results'][()]
    _require(types == ['delayedgroupborn', 'meshborn', 'mesh'] and bins == [7, 256, 256]
             and scores == ['nu-fission'] and est == 'tracklength',
             f'{sp_path}: tally 2 is {types} {bins} {scores} {est}')
    return {'mean': (res[:, 0, 0] / n).reshape(bins), 'n_realizations': n}


def _per_slice_e(new, old) -> dict:
    """E per index of axis 0 (each slice its own abs-max denominator) and
    over the whole array; pass when every slice and the whole pass."""
    per = [class_e(new[i], old[i]) for i in range(new.shape[0])]
    whole = class_e(new, old)
    return {'class': 'E', 'whole': whole, 'per_slice': [p['value'] for p in per],
            'value': max([whole['value']] + [p['value'] for p in per]),
            'limit': E_RTOL, 'pass': bool(whole['pass'] and all(p['pass'] for p in per))}


def neutrality_manifest(n0_dir, runs: dict, clean_base, born_reference, out_dir) -> Path:
    """The D3 neutrality manifest (manifest.json, written last): N0's record
    and the N1 criteria on the four new-build runs (runs: clean_off,
    clean_on, born_off, born_on). `pass` = N0 and every N1 criterion;
    `reference_clean_base` and `binary` as validate._neutrality_reference
    reads them."""
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('manifest.json',))
    n0p = Path(n0_dir) / 'n0.json'
    n0 = json.loads(n0p.read_text())
    _require(n0.get('kind') == KIND_N0, f'{n0p} is not an N0 record')
    ref = _check_reference(clean_base, CLEAN_BASE_SP_SHA256)
    bref = _check_reference(born_reference, BORN_SP_SHA256)
    want = {'clean_off': ('clean_base', 'off'), 'clean_on': ('clean_base', 'on'),
            'born_off': ('born', 'off'), 'born_on': ('born', 'on')}
    _require(set(runs) == set(want), f'runs {sorted(runs)} are not {sorted(want)}')
    loaded = {}
    for name, d in runs.items():
        r = _neutrality_load(d)
        _require((r['spec']['inputs_kind'], r['spec']['birth_inheritance']) == want[name],
                 f'{d} is not the {name} run')
        loaded[name] = r
    builds = {n: json.dumps({k: r['spec']['expected_build'][k] for k in BUILD_KEYS}, sort_keys=True)
              for n, r in loaded.items()}
    _require(len(set(builds.values())) == 1, f'the N1 runs expect different builds: {builds}')
    vals = {n: statepoint_values(r['statepoint']) for n, r in loaded.items()}
    refv = {'clean_base': statepoint_values(ref), 'born': statepoint_values(bref)}
    checks = {}
    for name, r in loaded.items():
        kind = want[name][0]
        rv, nv = refv[kind], vals[name]
        c = {'R-BANK vs clean base': r_bank(r['statepoint'], ref)}
        if kind == 'born':
            c['R-BANK vs born reference'] = r_bank(r['statepoint'], bref)
        c['k_combined'] = scalar_e(nv['k_combined'][0], rv['k_combined'][0])
        c['beta_eff'] = scalar_e(nv['beta_eff'], rv['beta_eff'])
        for sc in ('ifp-denominator', 'ifp-beta-numerator'):
            c[sc] = scalar_e(nv['ifp'][sc], rv['ifp'][sc])
        c['Lambda'] = lambda_rule(nv['lambda_eff_s'], rv['lambda_eff_s'])
        checks[name] = c
    for kind in ('clean', 'born'):
        on, off = loaded[f'{kind}_on'], loaded[f'{kind}_off']
        c = {'R-BANK on vs off': r_bank(on['statepoint'], off['statepoint'])}
        for sc in IFP_SCORES:
            c[sc] = scalar_e(vals[f'{kind}_on']['ifp'][sc], vals[f'{kind}_off']['ifp'][sc])
        c['k_combined'] = scalar_e(vals[f'{kind}_on']['k_combined'][0],
                                   vals[f'{kind}_off']['k_combined'][0])
        checks[f'{kind}: on vs off'] = c
    t0 = _born_tally(bref)['mean']
    toff = _born_tally(loaded['born_off']['statepoint'])['mean']
    ton = _born_tally(loaded['born_on']['statepoint'])['mean']
    born_t = {'off vs reference: per bin': _per_slice_e(toff, t0),
              'on vs reference: summed over MeshBorn, per (DGB bin, Mesh bin)':
                  _per_slice_e(ton.sum(axis=1), t0.sum(axis=1)),
              'on vs reference: summed over DGB and MeshBorn, per Mesh bin':
                  class_e(ton.sum(axis=(0, 1)), t0.sum(axis=(0, 1))),
              'on vs off: summed over MeshBorn': _per_slice_e(ton.sum(axis=1), toff.sum(axis=1)),
              'on vs off: re-attribution (recorded)': dict(
                  class_r(ton, toff, axis=1),
                  share_definition='sum|on - off| / (2 sum off) over the (DGB, MeshBorn, '
                                   'Mesh) bins',
                  share=float(np.abs(ton - toff).sum() / (2.0 * toff.sum()))),
              'on vs reference: per bin (recorded)': class_r(ton, t0, axis=1)}
    checks['born tally 2'] = born_t
    gated = []
    for name, c in checks.items():
        for k, v in c.items():
            if '(recorded)' in k:
                continue
            gated.append((name, k, v.get('pass')))
    stops = [f'{n}: {k}' for n, c in checks.items() for k, v in c.items()
             if isinstance(v, dict) and v.get('stop')]
    n1_ok = all(bool(p) for _, _, p in gated)
    binary = loaded['clean_off']['info']['openmc_binary']
    exp = loaded['clean_off']['spec']['expected_build']
    man = {'artifact_schema_version': 1, 'phase': P7B4_PHASE, 'task': TASK,
           'kind': KIND_NEUTRALITY, 'generated': P.now(),
           'pass': bool(n0.get('pass') is True and n1_ok and not stops),
           'n0': {'path': str(n0p.resolve()), 'sha256': P.sha256(n0p), 'pass': n0.get('pass'),
                  'record': n0},
           'n1_pass': bool(n1_ok), 'stops': stops,
           'reference_clean_base': {'statepoint': str(ref),
                                    'statepoint_sha256': CLEAN_BASE_SP_SHA256},
           'reference_born': {'statepoint': str(bref), 'statepoint_sha256': BORN_SP_SHA256},
           'binary': {'path': binary['path'], 'openmc_v_output': binary['version_output'],
                      'executable_sha256': binary['sha256'],
                      'libopenmc_sha256': (binary.get('libopenmc') or {}).get('sha256'),
                      'commit_hash_printed': binary.get('commit_hash_printed'),
                      'build_record_sha256': (exp.get('build_record') or {}).get('sha256'),
                      'build_record': exp.get('build_record')},
           'runs': {n: {'dir': r['dir'], 'inputs_sha256': r['spec']['inputs_sha256'],
                        'source_inputs_sha256': r['spec']['source_inputs_sha256'],
                        'opt_in': r['spec']['opt_in'], 'birth_inheritance':
                            r['spec']['birth_inheritance'],
                        'statepoint_sha256': r['record']['statepoint_sha256'],
                        'run_record_sha256': r['record_sha256'],
                        'opt_in_attribute': r['record']['opt_in_attribute'],
                        'host': r['record']['host'],
                        'OMP_NUM_THREADS': r['record']['OMP_NUM_THREADS'],
                        'binary': r['record']['post_run_check']['recorded'],
                        'wall_time_s': r['record']['wall_time_s']} for n, r in loaded.items()},
           'values': {'runs': vals, 'references': refv},
           'checks': checks,
           'gated': [{'run': n, 'criterion': k, 'pass': p} for n, k, p in gated],
           'definitions': {'E': 'max|new - old| / max|old| <= 1e-12 (abs-max denominators); '
                                'scalars |new - old| / |old|',
                           'R-BANK': 'see checks[*][R-BANK].definition',
                           'Lambda': 'ifp-time-numerator / (ifp-denominator x k_combined mean)',
                           'lambda_rule': LAMBDA_BOUNDS,
                           'born tally': 'tally 2 [DelayedGroupBorn(0..6), MeshBorn, Mesh] x '
                                         'nu-fission (track length), means'},
           'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / 'manifest.json', _dumps(man))
    return out_dir / 'manifest.json'


# ------------------------------------------------- D2: the eigenvalue rerun (N2)

def json_leaf_diff(a, b, path=()) -> list:
    """Paths (lists of keys) where two JSON values differ: a key present on
    one side only is one path; dicts recurse; any other difference
    (including list values) is the path itself."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(list(path) + [k])
            else:
                out += json_leaf_diff(a[k], b[k], path + (k,))
        return out
    return [] if a == b and type(a) is type(b) else [list(path)]


RERUN_SPEC_DIFF = [['inputs_sha256', 'settings.xml'], ['settings_opt_in']]


def eigen_rerun_generate(deck_dir, seed, reference_run_dir, birth_inheritance, build_record,
                         out_dir, label=None, build_name=None) -> Path:
    """D2 steps 1-3: the unchanged tools/tfm_b_p3.py generate (deck, seed,
    default budget and meshes) into out_dir; refused unless the four inputs
    equal the reference run's run_info inputs_sha256 (reprov seed 1); then
    the opt-in line (one-element rule) and the atomic rewrite of
    tfm_b_spec.json, whose JSON diff against generate's spec is exactly
    inputs_sha256.settings.xml and the added settings_opt_in (generate's
    spec is kept as tfm_b_spec.generate.json). tfm_c_rerun_generate.json last:
    the pins (the explicitly named build: --build necluster or the
    --build-record P7b2 build), the run conditions and the diffs."""
    import tfm_b_p3 as B3
    _require(birth_inheritance in OPT_IN_TEXT, f'--birth-inheritance {birth_inheritance!r}: '
             'choose on or off')
    pins = resolve_build_pins(build_name, build_record)
    out_dir = Path(out_dir)
    gen_copy = 'tfm_b_spec.generate.json'
    P.refuse_existing(out_dir, (*P.RUN_INPUTS, B.SPEC, gen_copy, RERUN_GEN))
    ref = Path(reference_run_dir).resolve()
    ref_info = json.loads((ref / B.RUN_INFO).read_text())
    ref_inputs = ref_info['inputs_sha256']
    B3.generate(deck_dir, out_dir, int(seed))
    spec_bytes = (out_dir / B.SPEC).read_bytes()
    gen_inputs = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
    _require(gen_inputs == ref_inputs, f'regenerated inputs {gen_inputs} differ from the reference '
             f'run {ref} ({ref_inputs}): stop for the owner')
    opt = write_opt_in(out_dir / 'settings.xml', birth_inheritance)
    spec0 = json.loads(spec_bytes)
    spec1 = json.loads(spec_bytes)
    final_inputs = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
    spec1['inputs_sha256']['settings.xml'] = final_inputs['settings.xml']
    spec1['settings_opt_in'] = {
        'element': OPT_IN_TAG, 'value': OPT_IN_TEXT[birth_inheritance],
        'birth_inheritance': birth_inheritance,
        'generated_settings_sha256': gen_inputs['settings.xml'],
        'final_settings_sha256': final_inputs['settings.xml'], 'diff_lines': opt['diff_lines'],
        'tool': 'tools/tfm_c.py eigen-rerun generate (TFM-C P7b4 D2)', 'tool_sha256': TOOL_SHA256}
    diff = json_leaf_diff(spec0, spec1)
    _require(diff == RERUN_SPEC_DIFF, f'spec rewrite changes {diff}, not {RERUN_SPEC_DIFF}')
    _write_bytes_atomic(out_dir / gen_copy, spec_bytes)
    P.write_atomic(out_dir / B.SPEC, B._dumps(spec1))
    back = json.loads((out_dir / B.SPEC).read_text())
    _require(json_leaf_diff(spec0, back) == RERUN_SPEC_DIFF and back == spec1,
             f'{out_dir / B.SPEC} read back is not the rewritten spec')
    rec = {'phase': P7B4_PHASE, 'task': TASK, 'kind': 'eigenvalue rerun generate',
           'deck_dir': str(Path(deck_dir).resolve()), 'seed': int(seed),
           'birth_inheritance': birth_inheritance, 'opt_in': opt,
           'reference_run': {'dir': str(ref), 'run_info_sha256': P.sha256(ref / B.RUN_INFO),
                             'inputs_sha256': ref_inputs},
           'generated_inputs_sha256': gen_inputs, 'final_inputs_sha256': final_inputs,
           'generated_inputs_equal_reference': True,
           'spec': {'generated_sha256': _bytes_sha256(spec_bytes),
                    'generated_copy': gen_copy, 'final_sha256': P.sha256(out_dir / B.SPEC),
                    'json_diff_paths': diff},
           'expected_build': pins,
           'run_conditions': {'OMP_NUM_THREADS': RUN_THREADS, 'cross_sections_sha256': XS_SHA256,
                              'host': 'tnas (AGENTS.md: OpenMC runs go to tnas)'},
           'reference_statepoint_sha256': REPROV_SEED1_SP_SHA256, 'label': label,
           'generated': P.now(), 'tool': _tool_record(), 'code_snapshot': code_snapshot()}
    P.write_atomic(out_dir / RERUN_GEN, _dumps(rec))
    return out_dir / RERUN_GEN


def eigen_rerun_run(run_dir, openmc_binary) -> Path:
    """D2 steps 4-6: the pre-run check (pins, OMP_NUM_THREADS = 12, library
    sha256), the unchanged tools/tfm_b_p3.py run (run_info.json,
    run_memory.json), then the binary that run recorded and the statepoint
    attribute against the flag. tfm_c_rerun_run.json last (with the sha256
    list of the run directory for the copy back); a mismatch exits 2."""
    import tfm_b_p3 as B3
    run_dir = Path(run_dir).resolve()
    gen = json.loads((run_dir / RERUN_GEN).read_text())
    _require(gen.get('phase') == P7B4_PHASE and gen.get('kind') == 'eigenvalue rerun generate',
             f'{run_dir} is not a {P7B4_PHASE} eigenvalue rerun directory')
    P.refuse_existing(run_dir, (RERUN_RUN,))
    spec = json.loads((run_dir / B.SPEC).read_text())
    now = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(now == gen['final_inputs_sha256'] == spec['inputs_sha256'],
             f'inputs in {run_dir} differ from the generate record or the spec')
    binary, pre = prerun_check(run_dir, openmc_binary, gen['expected_build'])
    _require(pre['pass'], f'pre-run check failed (nothing run): {pre}')
    host0 = host_record()
    B3.run(run_dir, binary['path'], None)
    info = json.loads((run_dir / B.RUN_INFO).read_text())
    post = {'recorded': binary_values(info['openmc_binary']),
            'expected': {k: gen['expected_build'][k] for k in BUILD_KEYS}}
    post['equal'] = post['recorded'] == post['expected']
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir}: {len(sps)} statepoints')
    attr = statepoint_opt_in(run_dir / sps[0])
    ok_attr = opt_in_matches(attr, gen['birth_inheritance'])
    rec = {'phase': P7B4_PHASE, 'task': TASK, 'kind': 'eigenvalue rerun run record',
           'run_dir': str(run_dir), 'pre_run_check': pre, 'post_run_check': post,
           'statepoint': sps[0], 'statepoint_sha256': info['statepoints_sha256'][sps[0]],
           'opt_in_attribute': attr, 'birth_inheritance': gen['birth_inheritance'],
           'attribute_matches_flag': ok_attr, 'host': platform.node(), 'host_record': host0,
           'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS'),
           'run_info_sha256': P.sha256(run_dir / B.RUN_INFO), 'wall_time_s': info['wall_time_s'],
           'files_sha256': _run_dir_listing(run_dir), 'tool': _tool_record()}
    rec['of_record'] = bool(pre['pass'] and post['equal'] and ok_attr)
    P.write_atomic(run_dir / RERUN_RUN, _dumps(rec))
    _require(rec['of_record'], f'run refused (not of record): post-run binary {post}, attribute '
             f'{attr} against the flag {gen["birth_inheritance"]}')
    return run_dir / RERUN_RUN


def eigen_rerun_export(run_dir, out_dir, record) -> Path:
    """D2 steps 6-8 (owl): the copied-back run directory checked against its
    sha256 list, the unchanged tools/tfm_b_p3.py export into out_dir, then
    the wrapper record (record, written last): inputs (generated and final),
    the diffs, the build checks, the attribute, the statepoint and export
    sha256, host and threads."""
    import tfm_b_p3 as B3
    run_dir = Path(run_dir).resolve()
    record = Path(record)
    _require(not record.exists(), f'{record} exists; outputs are append-only')
    gen = json.loads((run_dir / RERUN_GEN).read_text())
    run = json.loads((run_dir / RERUN_RUN).read_text())
    _require(run.get('of_record') is True, f'{run_dir}: run not of record')
    now = _run_dir_listing(run_dir, skip=(RERUN_RUN,))
    _require(now == run['files_sha256'], f'{run_dir}: files differ from the run record (copy '
             f'back): {sorted(set(now.items()) ^ set(run["files_sha256"].items()))}')
    man_path = B3.export(run_dir, out_dir)
    man = json.loads(Path(man_path).read_text())
    _require(man['statepoint_sha256'] == run['statepoint_sha256'],
             'the export read another statepoint')
    rec = {'phase': P7B4_PHASE, 'task': TASK, 'kind': 'eigenvalue rerun record (D2)',
           'run_dir': str(run_dir), 'birth_inheritance': gen['birth_inheritance'],
           'generated_inputs_sha256': gen['generated_inputs_sha256'],
           'final_inputs_sha256': gen['final_inputs_sha256'],
           'reference_run': gen['reference_run'],
           'settings_diff_lines': gen['opt_in']['diff_lines'],
           'spec_json_diff_paths': gen['spec']['json_diff_paths'],
           'build_check': {'pre_run': run['pre_run_check']['build'],
                           'post_run': run['post_run_check']},
           'build_record': gen['expected_build']['build_record'],
           'opt_in_attribute': run['opt_in_attribute'],
           'attribute_matches_flag': run['attribute_matches_flag'],
           'statepoint': run['statepoint'], 'statepoint_sha256': run['statepoint_sha256'],
           'export': {'dir': str(Path(out_dir).resolve()), 'manifest_sha256': P.sha256(man_path),
                      'npz_sha256': man['artifacts_sha256'][B.NPZ]},
           'host': run['host'], 'OMP_NUM_THREADS': run['OMP_NUM_THREADS'],
           'cross_sections_sha256': run['pre_run_check']['cross_sections']['sha256'],
           'wall_time_s': run['wall_time_s'],
           'generate_record_sha256': P.sha256(run_dir / RERUN_GEN),
           'run_record_sha256': P.sha256(run_dir / RERUN_RUN),
           'generated': P.now(), 'tool': _tool_record()}
    record.parent.mkdir(parents=True, exist_ok=True)
    P.write_atomic(record, _dumps(rec))
    return record


# ------------------------------------------------- X0: export comparison

def _h5_datasets(path) -> dict:
    import h5py
    out = {}
    with h5py.File(path, 'r') as f:
        f.visititems(lambda name, obj: out.__setitem__(name, None)
                     if isinstance(obj, h5py.Dataset) else None)
    return out


def compare_exports(new_dir, old_dir, out_dir, kind=KIND_X0) -> Path:
    """X0 (addendum): every npz array and every h5 dataset of two TFM-B
    exports compared, one at a time: bitwise (dtype, shape, bytes) and class
    E. The reading: 'bitwise' (old = the reference export), 'E' (old = the
    new export, QD4; both recorded) or 'beyond' (an array beyond 1e-12:
    stop). x0.json last."""
    import h5py
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('x0.json',))
    new_dir, old_dir = Path(new_dir).resolve(), Path(old_dir).resolve()
    res = {'phase': P7B4_PHASE, 'task': TASK, 'kind': kind, 'generated': P.now(),
           'new': {'dir': str(new_dir), 'manifest_sha256': P.sha256(new_dir / B.MANIFEST)},
           'old': {'dir': str(old_dir), 'manifest_sha256': P.sha256(old_dir / B.MANIFEST)},
           'files': {}}
    worst, all_bitwise = 0.0, True
    for name in (B.NPZ, B.H5):
        a, b = new_dir / name, old_dir / name
        _require(a.is_file() and b.is_file(), f'{name} missing in one export')
        res['files'][name] = {'new_sha256': P.sha256(a), 'old_sha256': P.sha256(b)}
        if name == B.NPZ:
            za, zb = np.load(a), np.load(b)
            ka, kb = set(za.files), set(zb.files)
            get_a, get_b = (lambda k: za[k]), (lambda k: zb[k])
        else:
            fa, fb = h5py.File(a, 'r'), h5py.File(b, 'r')
            ka, kb = set(_h5_datasets(a)), set(_h5_datasets(b))
            get_a, get_b = (lambda k: fa[k][()]), (lambda k: fb[k][()])
        per = {}
        try:
            for k in sorted(ka | kb):
                if k not in ka or k not in kb:
                    per[k] = {'present': {'new': k in ka, 'old': k in kb}, 'bitwise': False,
                              'E': None}
                    all_bitwise, worst = False, math.inf
                    continue
                x, y = np.asarray(get_a(k)), np.asarray(get_b(k))
                bw = class_bitwise(x, y)
                e = (class_e(x, y) if x.shape == y.shape and x.dtype.kind in 'fiu'
                     and y.dtype.kind in 'fiu' else {'value': math.inf, 'pass': False})
                per[k] = {'bitwise': bw['pass'], 'dtype': bw['dtype'], 'shape': bw['shape'],
                          'E': e['value']}
                all_bitwise &= bw['pass']
                worst = max(worst, 0.0 if bw['pass'] else e['value'])
        finally:
            if name == B.NPZ:
                za.close()
                zb.close()
            else:
                fa.close()
                fb.close()
        res['files'][name]['arrays'] = per
        res['files'][name]['file_bitwise'] = res['files'][name]['new_sha256'] == \
            res['files'][name]['old_sha256']
    res['all_arrays_bitwise'] = bool(all_bitwise)
    res['worst_E'] = worst
    res['reading'] = ('bitwise' if all_bitwise else 'E' if worst <= E_RTOL else 'beyond')
    res['old_for_n2_n3'] = {'bitwise': 'the reference export (old dir)',
                            'E': 'the new export (QD4: X0 is old), both recorded',
                            'beyond': None}[res['reading']]
    res['rule'] = ('X0: bitwise -> old = the reprov export; not bitwise but every array E -> old '
                   '= X0 (QD4); any array beyond 1e-12 -> stop')
    res['tool'] = _tool_record()
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / 'x0.json', _dumps(res))
    return out_dir / 'x0.json'


# ------------------------------------------------- N2: the array classification
#
# One kind per exported array family (addendum "Array classification",
# preregistered): the classes of "off vs old" (the clock CLK alone) and "on
# vs off" (the birth inheritance BORN alone). Prefix '' = mesh A, 'r1_' =
# R1. A key outside this table refuses the comparison (no silent skip).

N2_FAMILIES = {
    'nu_fission_mom': 'mom', 'prompt_nu_fission_mom': 'mom', 'delayed_nu_fission_mom': 'mom',
    'r1_nu_fission_mom': 'mom', 'r1_prompt_nu_fission_mom': 'mom',
    'nu_fission_tl': 'born', 'absorption': 'born', 'r1_delayed_nu_fission': 'born',
    'inverse_velocity': 'plain', 'decay_rate': 'plain', 'delayed_nu_fission_global': 'plain',
    'decay_constant_per_s': 'plain',
    'r1_delayed_nu_fission_rowmom': 'rowmom',
    'ifp_time_num': 'ifp_time',
    'ifp_beta_num': 'plain', 'ifp_beta_num_by_family': 'plain', 'ifp_denom': 'plain',
    'k_combined': 'plain',
    'bt_nu_fission': 'bt', 'bt_prompt_nu_fission': 'bt', 'bt_delayed_nu_fission': 'bt',
    'r1_bt_nu_fission': 'bt', 'r1_bt_prompt_nu_fission': 'bt', 'r1_bt_delayed_nu_fission': 'bt',
    'bt_absorption_mom': 'bt_mom',
    'birth_fraction': 'plain', 'r1_birth_fraction': 'plain', 'bt_birth_fraction': 'plain',
    'r1_bt_birth_fraction': 'plain',
    'bt_transfer_nu_fission': 'bt_derived', 'bt_column_rel_error': 'bt_derived',
    'r1_bt_transfer_nu_fission': 'bt_derived', 'r1_bt_column_rel_error': 'bt_derived',
    'bt_column_status': 'status', 'r1_bt_column_status': 'status',
    'mesh_dims': 'desc', 'mesh_lower_left': 'desc', 'mesh_upper_right': 'desc',
    'r1_mesh_dims': 'desc', 'r1_mesh_lower_left': 'desc', 'r1_mesh_upper_right': 'desc'}
N2_KIND_RULES = {
    'mom': ('moment 0 E; moments 1, 2 M (CLK)',
            'summed over born, every moment, E per remaining index; per born bin R (BORN)'),
    'born': ('E', 'summed over born E; per born bin R'),
    'plain': ('E', 'E'),
    'rowmom': ('moment 0 E; moments 1, 2 M', 'E (every moment)'),
    'ifp_time': ('M (CLK): new >= old (1 - 1e-12)', 'E'),
    'bt': ('E per bin (TAG absent, MG not CE): per born-type slice and whole',
           'summed over MeshBorn only, E per (born type, dest(, family)); summed over both, E; '
           'per born bin R'),
    'bt_mom': ('moment 0 E per bin (per born-type slice); moments 1, 2 M (per born-type slice '
               'and whole)', 'summed over MeshBorn, every moment, E per (born type, moment, '
               'dest); per bin R'),
    'bt_derived': ('E (per born-type slice and whole)', 'R (BORN)'),
    'status': ('bitwise', 'R (BORN), with the status-3 count and production'),
    'desc': ('bitwise', 'bitwise'),
}
N2_STD_RULE = ('every *_std: E where the mean is E; elsewhere R (no monotone or sum rule for a '
               'standard deviation); on vs off: arrays with a born filter R, without E')
# born axis of each kind's array (mean layout); None: no born filter
_N2_BORN_AXIS = {'mom': 2, 'born': 1, 'bt': 2, 'bt_mom': 3}
# Owner decision 2026-10-09 (post-results; card execution record, "Record these 3
# only"): these three std arrays of the global tallies, and no other key, move
# from class E to class R in both arms. The original class E and the values of
# the first N2 record (records/classification) are kept as history.
N2_RECORDED_STD = ('k_combined_std', 'decay_rate_std', 'delayed_nu_fission_global_std')
N2_RECLASSIFICATION = {
    'keys': list(N2_RECORDED_STD), 'original_class': 'E', 'new_class': 'R (recorded, no gate)',
    'arms': ['off_vs_old', 'on_vs_off'],
    'decision': 'owner 2026-10-09, post-results (AskUserQuestion: "Record these 3 only"); every '
                'other N2 check stays as preregistered (mesh-tally std arrays, means, M, DGB rows)',
    'first_record_values': {'decay_rate_std': [3.37e-12, 2.44e-12],
                            'delayed_nu_fission_global_std': [2.44e-12, 2.33e-12],
                            'k_combined_std': [3.87e-11, 5.06e-11]},
    'first_record_values_order': 'off vs old, on vs off (class E limit 1e-12)'}


def _reclassified(new, old) -> dict:
    """An N2_RECORDED_STD comparison: the class-E value recorded as class R
    (no gate), with the original class and its outcome."""
    e = class_e(new, old)
    out = {k: v for k, v in e.items() if k != 'pass'}
    out.update({'class': 'R', 'original_class': 'E', 'original_limit': E_RTOL,
                'original_class_pass': e['pass'],
                'reclassified_by': N2_RECLASSIFICATION['decision']})
    return _recorded(out)


def n2_split_key(key: str):
    """(stem, stat) of an npz key: stat 'mean', 'std' or 'value' (derived);
    (None, None) for a key outside N2_FAMILIES."""
    for sfx in ('_mean', '_std'):
        if key.endswith(sfx) and key[:-len(sfx)] in N2_FAMILIES:
            return key[:-len(sfx)], sfx[1:]
    return (key, 'value') if key in N2_FAMILIES else (None, None)


def _per_slice_m(new, old) -> dict:
    """Class M per index of axis 0 and over the whole array."""
    per = [class_m(new[i], old[i]) for i in range(new.shape[0])]
    whole = class_m(new, old)
    return {'class': 'M', 'whole': whole, 'per_slice': [p['value'] for p in per],
            'value': max([whole['value']] + [p['value'] for p in per]), 'limit': M_RTOL,
            'pass': bool(whole['pass'] and all(p['pass'] for p in per))}


def _recorded(rec: dict) -> dict:
    return dict(rec, gated=False)


def _gated(rec: dict) -> dict:
    return dict(rec, gated=True)


def classify_arrays(stem: str, stat: str, old, off, on) -> dict:
    """The N2 checks of one npz key (addendum table): {'off_vs_old':
    {name: record}, 'on_vs_off': {...}}; each record carries 'gated' and,
    when gated, 'pass'."""
    kind = N2_FAMILIES[stem]
    old, off, on = (np.asarray(x) for x in (old, off, on))
    _require(old.shape == off.shape == on.shape, f'{stem}_{stat}: shapes differ '
             f'{old.shape} {off.shape} {on.shape}')
    a, b = {}, {}                       # off vs old, on vs off
    std = stat == 'std'
    if kind == 'desc':
        a['bitwise'], b['bitwise'] = _gated(class_bitwise(off, old)), _gated(class_bitwise(on, off))
    elif kind == 'status':
        a['bitwise'] = _gated(class_bitwise(off, old))
        b['R'] = _recorded({'class': 'R', 'n_columns_changed': int(np.count_nonzero(on != off)),
                            'n_columns': int(on.size)})
    elif kind == 'plain':
        if f'{stem}_{stat}' in N2_RECORDED_STD:      # the three named keys only (owner)
            a['R (was E)'], b['R (was E)'] = _reclassified(off, old), _reclassified(on, off)
        else:
            a['E'], b['E'] = _gated(class_e(off, old)), _gated(class_e(on, off))
    elif kind == 'ifp_time':
        if std:
            a['R'] = _recorded(class_e(off, old))
        else:
            a['M'] = _gated(class_m_scalar_ifp(float(off), float(old)))
        b['E'] = _gated(class_e(on, off))
    elif kind in ('mom', 'rowmom'):
        for m in range(off.shape[0]):
            if m == 0:
                a['M0 E'] = _gated(class_e(off[0], old[0]))
            elif std:
                a[f'M{m} R'] = _recorded(class_e(off[m], old[m]))
            else:
                a[f'M{m} M'] = _gated(class_m(off[m], old[m]))
        for m in range(on.shape[0]):
            if kind == 'rowmom':
                b[f'M{m} E'] = _gated(class_e(on[m], off[m]))
            elif not std:
                b[f'M{m} summed over born E'] = _gated(class_e(on[m].sum(axis=1),
                                                               off[m].sum(axis=1)))
        if kind == 'mom':
            b['per born bin R'] = _recorded(class_r(on, off, axis=2))
    elif kind == 'born':
        a['E'] = _gated(class_e(off, old))
        if not std:
            b['summed over born E'] = _gated(class_e(on.sum(axis=1), off.sum(axis=1)))
        b['per born bin R'] = _recorded(class_r(on, off, axis=1))
    elif kind == 'bt':
        a['E per born-type slice and whole'] = _gated(_per_slice_e(off, old))
        if not std:
            b['summed over MeshBorn, E per (born type, dest(, family))'] = _gated(
                _per_slice_e(on.sum(axis=2), off.sum(axis=2)))
            b['summed over born type and MeshBorn E'] = _gated(
                class_e(on.sum(axis=(0, 2)), off.sum(axis=(0, 2))))
        b['per born bin R'] = _recorded(class_r(on, off, axis=2))
    elif kind == 'bt_mom':
        for m in range(off.shape[1]):
            if m == 0:
                a['M0 E per born-type slice'] = _gated(_per_slice_e(off[:, 0], old[:, 0]))
            elif std:
                a[f'M{m} R'] = _recorded(class_e(off[:, m], old[:, m]))
            else:
                a[f'M{m} M per born-type slice and whole'] = _gated(
                    _per_slice_m(off[:, m], old[:, m]))
            if not std:
                b[f'M{m} summed over MeshBorn, E per (born type, dest)'] = _gated(
                    _per_slice_e(on[:, m].sum(axis=2), off[:, m].sum(axis=2)))
        b['per born bin R'] = _recorded(class_r(on, off, axis=3))
    elif kind == 'bt_derived':
        a['E per born-type slice and whole'] = _gated(_per_slice_e(off, old))
        b['R'] = _recorded(class_r(on, off, axis=on.ndim - 1))
    else:   # pragma: no cover - N2_FAMILIES holds only the kinds above
        raise ValueError(f'unknown kind {kind}')
    return {'stem': stem, 'stat': stat, 'kind': kind, 'rule': N2_KIND_RULES[kind],
            'off_vs_old': a, 'on_vs_off': b}


def status3_record(npz_path) -> dict:
    """Per mesh (A, R1) and born type: the status-3 column count (tallied
    production but no births) and the production in those columns (per
    source neutron, and as a share of the mesh's born-type production)."""
    out = {}
    with np.load(npz_path) as z:
        for mesh, p in (('A', ''), ('R1', 'r1_')):
            st = np.asarray(z[f'{p}bt_column_status'])
            nu = np.asarray(z[f'{p}bt_nu_fission_mean'], dtype=float)       # (t, d, b)
            col = nu.sum(axis=1)                                              # (t, b)
            tot = float(col.sum())
            per = {}
            for t in range(st.shape[0]):
                m3 = st[t] == 3
                per[str(t)] = {'n_status3_columns': int(m3.sum()),
                               'production': float(col[t][m3].sum()),
                               'share_of_production': float(col[t][m3].sum() / tot)}
            n3 = sum(v['n_status3_columns'] for v in per.values())
            out[mesh] = {'per_born_type': per, 'n_status3_columns': int(n3),
                         'production_share': float(sum(v['production'] for v in per.values())
                                                   / tot)}
    return out


def _export_statepoint(export_dir: Path) -> tuple[Path, dict]:
    """(statepoint path, manifest) of a TFM-B export, the statepoint checked
    against the sha256 the manifest pins."""
    man = json.loads((Path(export_dir) / B.MANIFEST).read_text())
    sp = Path(man['statepoint'])
    _require(sp.is_file() and P.sha256(sp) == man['statepoint_sha256'],
             f'{sp} is missing or differs from the sha256 {Path(export_dir)} pins')
    return sp, man


def classify(old_dir, off_dir, on_dir, reference_statepoint, out_dir, x0) -> Path:
    """N2 (addendum): R-BANK of the off run against the reference statepoint
    (reprov seed 1, a82e2592...) and of on against off; every npz key of the
    three exports classified (N2_FAMILIES, classify_arrays), one key at a
    time; the status-3 record of old, off and on. classification.json last;
    `pass` = R-BANK both and every gated check (any failure, a DGB
    difference included, is a stop). The X0 record is required (REV-095664d-01:
    without it the old export is not bound to the X0 reading)."""
    _require(x0 is not None, 'classify needs the X0 record (--x0 x0.json)')
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('classification.json',))
    dirs = {'old': Path(old_dir).resolve(), 'off': Path(off_dir).resolve(),
            'on': Path(on_dir).resolve()}
    ref = _check_reference(reference_statepoint, REPROV_SEED1_SP_SHA256)
    sps = {k: _export_statepoint(d) for k, d in dirs.items()}
    x0rec = json.loads(Path(x0).read_text())
    _require(x0rec.get('kind') == KIND_X0 and x0rec.get('reading') in ('bitwise', 'E'),
             f'{x0}: not an X0 record with reading bitwise or E')
    want_old = x0rec['old']['dir'] if x0rec['reading'] == 'bitwise' else x0rec['new']['dir']
    _require(Path(want_old).resolve() == dirs['old'],
             f'old is {dirs["old"]}, the X0 reading {x0rec["reading"]} makes it {want_old}')
    for k in ('off', 'on'):
        _require(sps[k][1]['phase'] == 'TFM-B P3' and sps[k][1]['kind'] == 'eigenvalue export',
                 f'{dirs[k]}: not a TFM-B P3 eigenvalue export')
    banks = {'off vs reference (a82e2592)': r_bank(sps['off'][0], ref),
             'on vs off': r_bank(sps['on'][0], sps['off'][0]),
             'on vs reference (recorded)': r_bank(sps['on'][0], ref)}
    zs = {k: np.load(d / B.NPZ) for k, d in dirs.items()}
    try:
        keys = {k: set(z.files) for k, z in zs.items()}
        odd = (keys['old'] ^ keys['off']) | (keys['off'] ^ keys['on'])
        _require(not odd, f'npz keys differ: {sorted(odd)}')
        unknown = sorted(k for k in keys['old'] if n2_split_key(k)[0] is None)
        _require(not unknown, f'npz keys outside the classification table: {unknown}')
        per = {}
        for key in sorted(keys['old']):
            stem, stat = n2_split_key(key)
            per[key] = classify_arrays(stem, stat, zs['old'][key], zs['off'][key], zs['on'][key])
    finally:
        for z in zs.values():
            z.close()
    failed = [f'{k}: {side}: {name}' for k, r in per.items() for side in ('off_vs_old', 'on_vs_off')
              for name, c in r[side].items() if c['gated'] and not c['pass']]
    bank_fail = [k for k, v in banks.items() if '(recorded)' not in k and not v['pass']]
    stops = [k for k, v in banks.items() if v.get('stop')]
    table = []
    for key, r in per.items():
        for side in ('off_vs_old', 'on_vs_off'):
            for name, c in r[side].items():
                table.append({'key': key, 'family': r['stem'], 'kind': r['kind'], 'side': side,
                              'check': name, 'class': c.get('class'), 'gated': c['gated'],
                              'value': c.get('value', c.get('max_rel_absmax')),
                              'pass': c.get('pass') if c['gated'] else None})
    s3 = {k: status3_record(d / B.NPZ) for k, d in dirs.items()}
    res = {'phase': P7B4_PHASE, 'task': TASK, 'kind': KIND_CLASSIFY, 'generated': P.now(),
           'exports': {k: {'dir': str(d), 'manifest_sha256': P.sha256(d / B.MANIFEST),
                           'npz_sha256': P.sha256(d / B.NPZ), 'statepoint': str(sps[k][0]),
                           'statepoint_sha256': sps[k][1]['statepoint_sha256']}
                       for k, d in dirs.items()},
           'x0': None if x0 is None else {'path': str(Path(x0).resolve()),
                                          'sha256': P.sha256(x0)},
           'reference_statepoint': {'path': str(ref), 'sha256': REPROV_SEED1_SP_SHA256},
           'r_bank': banks, 'per_key': per, 'table': table, 'status3': s3,
           'status3_note': 'recorded for both conventions; seed 1 has no status-3 column at P3 '
                           '(G-15): the record has no power (QD3)',
           'rules': {'kinds': N2_KIND_RULES, 'std': N2_STD_RULE,
                     'E': f'max|d|/max|old| <= {E_RTOL}',
                     'M': f'new >= old - {M_RTOL} max|old| elementwise (per moment slice)'},
           'reclassification': dict(N2_RECLASSIFICATION, values={
               k: {side: per[k][side]['R (was E)']['value'] for side in ('off_vs_old', 'on_vs_off')}
               for k in N2_RECORDED_STD if k in per}),
           'failed': failed, 'r_bank_failed': bank_fail, 'stops': stops,
           'n_gated': sum(1 for t in table if t['gated']),
           'n_gated_passing': sum(1 for t in table if t['gated'] and t['pass']),
           'n_recorded': sum(1 for t in table if not t['gated']),
           'pass': bool(not failed and not bank_fail and not stops), 'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / 'classification.json', _dumps(res))
    return out_dir / 'classification.json'


# ------------------------------------------- N3: the convention measurement (d)

N3_MESHES = ('A', 'R1')
N3_CONFIG = {'grouping': 'pooled', 'normalization': 'critical', 'kernel_policy': 'two_moment',
             'delayed_kernel': 'element', 'shape_source': 'own', 'absorption_kernel': 'two_moment'}
N3_MODES = ('nu', 'src')
N3_DETECTORS = ('births', 'production')
N3_SCALARS = ('k_TFM', 'beta_p3', 'Lambda_TFM_p3_s', 'Lambda_c_op_s', 'Lambda_IFP_s')
N3_RULE = ('P3 and P5 stand iff every |Delta| <= 0.1 x se (Delta = (new, opt-in on) - old; for '
           'K the complex |Delta K| <= 0.1 x the complex se at every point and observable), on '
           'both meshes, and no P1 check of the rerun export refuses; otherwise stop for the '
           'owner (rerun the five P3 seeds plus P5, or accept a registered convention bias). '
           'Q5: the rule judges the opt-in-on arm; the opt-in-off Delta is the clock alone, '
           'reported only.')


def n3_quantities(ds, mesh: str) -> tuple[dict, np.ndarray, dict]:
    """The N3 quantities of one validated export on one mesh (msrnoise.tfm,
    N3_CONFIG; no fixed-source binding): k_TFM (Perron root), beta and
    Lambda_TFM (P3 convention), Lambda_c^op, Lambda_IFP (IFP tallies, mesh
    independent) and K[omega, detector, mode] on tfm.REPORTING_OMEGA, modes
    nu (production scaling) and src (x0-shaped prompt-born source),
    detectors births and production."""
    from msrnoise import tfm
    op = tfm.build_operator(ds, mesh, grouping=N3_CONFIG['grouping'],
                            normalization=N3_CONFIG['normalization'],
                            kernel_policy=N3_CONFIG['kernel_policy'],
                            delayed_kernel=N3_CONFIG['delayed_kernel'], shape_moments=None,
                            absorption_kernel=N3_CONFIG['absorption_kernel'])
    _require(op.shape_source == N3_CONFIG['shape_source'],
             f'operator shape source {op.shape_source!r} is not own')
    par = op.parameters()
    tn, dn, kc = (float(ds.load(n, None)) for n in ('ifp_time_num', 'ifp_denom', 'k_combined'))
    sc = {'k_TFM': float(op.k), 'beta_p3': float(par['p3']['beta']),
          'Lambda_TFM_p3_s': float(par['p3']['Lambda_TFM_s']),
          'Lambda_c_op_s': float(par['operator']['Lambda_c_s']),
          'Lambda_IFP_s': tn / (dn * kc)}
    modes = [tfm.ProductionScalingMode(label='nu'), tfm.SourceMode(label='src')]
    dets = [tfm.Detector('births', label='births'), tfm.Detector('production', label='production')]
    resp = tfm.solve(op, tfm.REPORTING_OMEGA, modes, dets)
    _require(list(resp.modes) == ['production_scaling[nu]', 'source[src]']
             and list(resp.detectors) == ['births[births]', 'production[production]'],
             f'response axes {resp.detectors} x {resp.modes}')
    info = {'backward_error_max': float(np.max(resp.backward_error)),
            'kernel_policy': op.kernel_policy, 'shape_source': op.shape_source,
            'form_shares': op.form_shares()['share'], 'n_states': int(op.n_states),
            'k_over_sum_M_minus_1': float(op.k_over_sum_M_minus_1)}
    K = np.asarray(resp.K, dtype=complex).copy()
    del op, resp
    return sc, K, info


def _p1_result(p1_dir, export_dir) -> dict:
    """A python -m msrnoise.tfm record of one export: refused flag, the
    refusals and warnings of every artifact, and that it checked this
    export's manifest."""
    d = Path(p1_dir)
    man = json.loads((d / 'manifest.json').read_text())
    _require(P.sha256(d / 'check_record.json') == man['check_record_sha256'],
             f'{d}: check_record.json differs from its manifest')
    rec = json.loads((d / 'check_record.json').read_text())
    msha = P.sha256(Path(export_dir) / B.MANIFEST)
    arts = rec.get('artifacts') or []
    shas = [((a.get('subject') or {}).get('manifest_sha256')) for a in arts]
    refusals = [r for a in arts for r in (a.get('refusals') or [])]
    warnings = [w for a in arts for w in (a.get('warnings') or [])]
    return {'dir': str(d.resolve()), 'manifest_sha256': P.sha256(d / 'manifest.json'),
            'checks_this_export': msha in shas, 'refused': bool(rec.get('refused')),
            'n_refusals': len(refusals), 'refusals': refusals, 'warnings': warnings,
            'pass': bool(msha in shas and not rec.get('refused') and not refusals
                         and man.get('refused') is False)}


def _n3_ratio(delta, se) -> np.ndarray:
    """|Delta| / se elementwise; 0 where both are 0, inf where se = 0 < |Delta|."""
    d, s = np.abs(np.asarray(delta)), np.asarray(se, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(s > 0, d / np.where(s > 0, s, 1.0), np.where(d > 0, np.inf, 0.0))


def convention(old_dir, off_dir, on_dir, replica_dirs, p1_off, p1_on, x0, n0, neutrality,
               classification, out_dir, claim_case=None) -> Path:
    """N3 and the D4 record: Delta = Q(on) - Q(old) and Q(off) - Q(old) for
    every N3 quantity on A and R1, the 5-replica se of the same quantity
    from the reprov exports, the rule (N3_RULE) and the verdict; with the X0
    reading, N0's result, the D3 neutrality pass, the N2 classification and
    the P1 checks of both reruns. Optional claim_case: a P5 R1 run_tfm
    output (tfm_kernel.npz + manifest.json) whose claim band is recomputed
    with the Delta (reported, not gated). convention_arrays.npz, then
    manifest.json (the D4 record) last."""
    from msrnoise import tfm
    from msrnoise.tfm import uncertainty as unc
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('convention_arrays.npz', 'manifest.json'))
    t0 = time.monotonic()
    x0rec = json.loads(Path(x0).read_text())
    n0rec = json.loads((Path(n0) / 'n0.json' if Path(n0).is_dir() else Path(n0)).read_text())
    nman = json.loads((Path(neutrality) / 'manifest.json' if Path(neutrality).is_dir()
                       else Path(neutrality)).read_text())
    crec = json.loads((Path(classification) / 'classification.json'
                       if Path(classification).is_dir() else Path(classification)).read_text())
    _require(x0rec.get('kind') == KIND_X0, f'{x0}: not an X0 record')
    _require(n0rec.get('kind') == KIND_N0, f'{n0}: not an N0 record')
    _require(nman.get('kind') == KIND_NEUTRALITY, f'{neutrality}: not a neutrality manifest')
    _require(crec.get('kind') == KIND_CLASSIFY, f'{classification}: not an N2 record')
    dirs = {'old': Path(old_dir).resolve(), 'off': Path(off_dir).resolve(),
            'on': Path(on_dir).resolve()}
    reps = [Path(r).resolve() for r in replica_dirs]
    _require(len(reps) == 5, f'{len(reps)} replica exports, the reprov set has 5')
    _require(x0rec.get('reading') in ('bitwise', 'E'), f'X0 reading {x0rec.get("reading")}: stop')
    want_old = Path(x0rec['old']['dir'] if x0rec['reading'] == 'bitwise'
                    else x0rec['new']['dir']).resolve()
    _require(dirs['old'] == want_old, f'old {dirs["old"]} is not {want_old} (X0 reading)')
    for k in dirs:
        _require(crec['exports'][k]['dir'] == str(dirs[k])
                 and crec['exports'][k]['manifest_sha256'] == P.sha256(dirs[k] / B.MANIFEST),
                 f'the N2 record classified another {k} export')
    p1 = {'off': _p1_result(p1_off, dirs['off']), 'on': _p1_result(p1_on, dirs['on'])}
    ds = {k: tfm.open_artifact(d, strict=(k == 'old')) for k, d in dirs.items()}
    for k in ('off', 'on'):      # the in-process P1 checks of the reruns, recorded
        p1[k]['in_process_refusals'] = list(ds[k].checks.refusals)
        p1[k]['pass'] = bool(p1[k]['pass'] and not ds[k].checks.refused)
    rds = [tfm.open_artifact(d) for d in reps]
    seeds = [d.provenance.get('seed') for d in rds]
    _require(len(set(seeds)) == 5, f'replica seeds not distinct: {seeds}')
    tfm.check_replicas(rds)
    q, k_arr, info = {}, {}, {}
    for mesh in N3_MESHES:
        for label, d in [(f'rep{i}', r) for i, r in enumerate(rds)] + list(ds.items()):
            if label == 'old' and dirs['old'] in reps and f'rep{reps.index(dirs["old"])}' in q.get(
                    mesh, {}):
                j = reps.index(dirs['old'])
                q[mesh]['old'] = q[mesh][f'rep{j}']
                k_arr[mesh]['old'] = k_arr[mesh][f'rep{j}']
                info[mesh]['old'] = dict(info[mesh][f'rep{j}'], same_as=f'rep{j}')
                continue
            sc, K, inf = n3_quantities(d, mesh)
            q.setdefault(mesh, {})[label] = sc
            k_arr.setdefault(mesh, {})[label] = K
            info.setdefault(mesh, {})[label] = inf
    arrays, table, fails = {'omega_rad_s': np.asarray(tfm.REPORTING_OMEGA, dtype=float)}, {}, []
    for mesh in N3_MESHES:
        tm = {'scalars': {}, 'K': {}}
        for name in N3_SCALARS:
            st = unc.scalar_stats([q[mesh][f'rep{i}'][name] for i in range(5)])
            row = {'old': q[mesh]['old'][name], 'off': q[mesh]['off'][name],
                   'on': q[mesh]['on'][name], 'se': st['se'], 'replicas': st['values'],
                   'replica_mean': st['mean']}
            for arm in ('on', 'off'):
                dlt = row[arm] - row['old']
                r = float(_n3_ratio(dlt, st['se']))
                row[f'delta_{arm}'] = dlt
                row[f'ratio_{arm}'] = r
                row[f'pass_{arm}'] = bool(r <= N3_SE_FACTOR)
            row['relative_delta_on'] = row['delta_on'] / row['old'] if row['old'] else None
            tm['scalars'][name] = row
            if not row['pass_on']:
                fails.append(f'{mesh}: {name}: |Delta|/se = {row["ratio_on"]:.3g}')
        kr = np.stack([k_arr[mesh][f'rep{i}'] for i in range(5)])
        fs = unc.field_stats(kr)
        se = np.asarray(fs.se, dtype=float)
        for arm in ('on', 'off'):
            dk = k_arr[mesh][arm] - k_arr[mesh]['old']
            ratio = _n3_ratio(dk, se)
            arrays[f'{mesh}_delta_K_{arm}'] = dk
            arrays[f'{mesh}_ratio_{arm}'] = ratio
            iw, jd, im = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
            tm['K'][arm] = {
                'max_ratio': float(ratio.max()), 'pass': bool(np.all(ratio <= N3_SE_FACTOR)),
                'at': {'omega_rad_s': float(tfm.REPORTING_OMEGA[iw]),
                       'detector': N3_DETECTORS[jd], 'mode': N3_MODES[im]},
                'max_abs_delta': float(np.abs(dk).max()),
                'max_rel_delta_absmax': float(np.abs(dk).max() / np.abs(k_arr[mesh]['old']).max()),
                'per_observable_max_ratio': {
                    f'{dn}/{mn}': float(ratio[:, j, m].max())
                    for j, dn in enumerate(N3_DETECTORS) for m, mn in enumerate(N3_MODES)},
                'n_points': int(ratio.size)}
        if not tm['K']['on']['pass']:
            fails.append(f'{mesh}: K: max |Delta K|/se = {tm["K"]["on"]["max_ratio"]:.3g}')
        arrays[f'{mesh}_K_old'] = k_arr[mesh]['old']
        arrays[f'{mesh}_K_off'] = k_arr[mesh]['off']
        arrays[f'{mesh}_K_on'] = k_arr[mesh]['on']
        arrays[f'{mesh}_K_replicas'] = kr
        arrays[f'{mesh}_K_se'] = se
        table[mesh] = tm
    if not p1['on']['pass']:
        fails.append('the P1 check of the on export refuses')
    verdict = N3_VERDICTS[0] if not fails else N3_VERDICTS[1]
    claim = None
    if claim_case is not None:
        claim = _claim_band_with_delta(claim_case, k_arr, arrays)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / 'convention_arrays.npz.partial.npz'
    np.savez_compressed(tmp, **arrays)
    tmp.replace(out_dir / 'convention_arrays.npz')
    man = {'artifact_schema_version': 1, 'phase': P7B4_PHASE, 'task': TASK,
           'kind': KIND_CONVENTION, 'generated': P.now(),
           'verdict': verdict, 'rule': N3_RULE, 'failed': fails,
           'q5_reading': 'the rule judges the opt-in-on arm (Q5 stands); the opt-in-off Delta is '
                         'the clock alone, reported only',
           'configuration': dict(N3_CONFIG, meshes=list(N3_MESHES), modes=list(N3_MODES),
                                 detectors=list(N3_DETECTORS),
                                 omega='msrnoise.tfm.REPORTING_OMEGA: 61 log points 1e-2..1e4 '
                                       'rad/s', fixed_source_binding=None),
           'definitions': {
               'Delta': 'Q(rerun) - Q(old), a paired difference over the same histories (R-BANK)',
               'se': '5-replica standard error of the same quantity and configuration from the '
                     'reprov exports: scalars sd(ddof 1)/sqrt(5); K the complex se sqrt(sum_r '
                     '|K_r - Kbar|^2 / (R (R - 1))) per point (msrnoise.tfm.uncertainty.'
                     'field_stats)',
               'Lambda_IFP_s': 'ifp_time_num / (ifp_denom x k_combined) of the export',
               'beta_p3, Lambda_TFM_p3_s': 'TFMOperator.p3_parameters (P3 convention)',
               'Lambda_c_op_s': "TFMOperator.parameters()['operator']['Lambda_c_s']",
               'k_TFM': 'Perron root of the operator (TFMOperator.k)'},
           'table': table, 'p1_checks': p1,
           'x0': {'path': str(Path(x0).resolve()), 'sha256': P.sha256(x0),
                  'reading': x0rec['reading'], 'old_for_n2_n3': str(dirs['old'])},
           'n0': {'path': str(Path(n0).resolve()), 'pass': n0rec.get('pass')},
           'neutrality': {'path': str(Path(neutrality).resolve()), 'pass': nman.get('pass'),
                          'sha256': P.sha256(Path(neutrality) / 'manifest.json'
                                             if Path(neutrality).is_dir() else neutrality)},
           'n2_classification': {
               'path': str(Path(classification).resolve()),
               'sha256': P.sha256(Path(classification) / 'classification.json'
                                  if Path(classification).is_dir() else classification),
               'pass': crec.get('pass'), 'failed': crec.get('failed'),
               'r_bank': {k: v.get('pass') for k, v in crec.get('r_bank', {}).items()},
               'status3': crec.get('status3'),
               'table': [{k: t[k] for k in ('family', 'key', 'side', 'check', 'class',
                                            'gated', 'value', 'pass')}
                         for t in crec.get('table', [])]},
           'claim_band_with_delta': claim,
           'exports': {k: {'dir': str(d), 'manifest_sha256': P.sha256(d / B.MANIFEST),
                           'npz_sha256': P.sha256(d / B.NPZ)} for k, d in dirs.items()},
           'replicas': [{'dir': str(d), 'manifest_sha256': P.sha256(d / B.MANIFEST),
                         'seed': s} for d, s in zip(reps, seeds)],
           'operator_info': info,
           'arrays': {'file': 'convention_arrays.npz',
                      'sha256': P.sha256(out_dir / 'convention_arrays.npz')},
           'wall_time_s': time.monotonic() - t0, 'host': host_record(), 'tool': _tool_record()}
    P.write_atomic(out_dir / 'manifest.json', _dumps(man))
    return out_dir / 'manifest.json'


def _claim_band_with_delta(case_dir, k_arr, arrays) -> dict:
    """The OD-3 claim band of a P5 R1 run_tfm output recomputed with the N3
    Delta (opt-in on) added to the replica means: (i) on the R1 side only,
    (ii) on both sides (the A side shifted by the A two_moment Delta, an
    approximation: the A binned kernel is not recomputed). Reported, not
    gated."""
    from msrnoise.tfm import verification as vf
    d = Path(case_dir).resolve()
    man = json.loads((d / 'manifest.json').read_text())
    cfg = json.loads((d / 'resolved_config.json').read_text())
    _require(P.sha256(d / 'tfm_kernel.npz') == (man.get('artifacts_sha256') or {}).get(
        'tfm_kernel.npz'), f'{d}: tfm_kernel.npz differs from its manifest')
    cmc, cr = cfg['reporting']['cross_mesh'], cfg['reporting']['claim_rule']
    _require(cmc['mesh'] == 'A' and cfg['source']['mesh'] == 'R1',
             f'{d}: not an R1 case with the A cross mesh')
    modes = [m['id'] for m in cfg['modes']]
    dets = [x['id'] for x in cfg['detectors']]
    _require(list(cmc['modes']) == list(N3_MODES) and list(cmc['detectors']) == list(N3_DETECTORS),
             f'{d}: cross-mesh observables {cmc["detectors"]} x {cmc["modes"]}')
    with np.load(d / 'tfm_kernel.npz') as z:
        kx, K, w = z['cross_mesh_K'], z['K'], z['omega']
    _require(np.array_equal(w, arrays['omega_rad_s']), f'{d}: another omega grid')
    jd = [dets.index(x) for x in N3_DETECTORS]
    im = [modes.index(m) for m in N3_MODES]
    sel = K[:, :, jd][:, :, :, im]
    ka, kb = kx.mean(axis=0), sel.mean(axis=0)
    kw = dict(gain_max=cr['gain_max'], phase_max=cr['phase_max_rad'],
              detectors=list(N3_DETECTORS), modes=list(N3_MODES))
    base = vf.claim_band(ka, kb, w, **kw)
    r1 = vf.claim_band(ka, kb + arrays['R1_delta_K_on'], w, **kw)
    both = vf.claim_band(ka + arrays['A_delta_K_on'], kb + arrays['R1_delta_K_on'], w, **kw)

    def pick(c):
        return {'claimed_intervals_rad_s': c['claimed_intervals_rad_s'],
                'n_claimed': int(np.count_nonzero(c['claimed'])),
                'gain_spread_max': float(np.max(c['gain_spread'])),
                'phase_spread_max_rad': float(np.max(c['phase_spread']))}
    return {'case': str(d), 'case_manifest_sha256': P.sha256(d / 'manifest.json'),
            'operands': 'replica means: A cross mesh (binned_moment>two_moment) against R1 '
                        'primary (two_moment, pooled shapes), observables births/production x '
                        'nu/src',
            'as_recorded': pick(base),
            'delta_on_R1_side': pick(r1),
            'delta_on_both_sides': dict(pick(both), note='the A side shifted by the A '
                                        'two_moment own-shape Delta (an approximation: the A '
                                        'binned kernel is not recomputed)'),
            'reported_not_gated': True}


# ------------------------------------------------- D5: the build-link record

def _tree_rel(path, out_dir) -> str:
    """A path cited by the build-link record, repository-relative (DM7b,
    owner 2026-12-09 "store relative paths"): the tail of the resolved path
    from its first ``00runs`` component when the record's directory lies in
    the same tree (under the part before it), so that the loader finds it
    from the record (msrnoise.tfm.validate._locate) at any root; otherwise
    the absolute path, as before."""
    r = Path(path).resolve()
    if '00runs' in r.parts:
        i = r.parts.index('00runs')
        if Path(out_dir).resolve().is_relative_to(Path(*r.parts[:i])):
            return Path(*r.parts[i:]).as_posix()
    return str(r)


def build_link(build_record, neutrality, convention_dir, birth_inheritance, kernels,
               out_dir) -> Path:
    """The build-link record (kind KIND_BUILD_LINK, phase BUILD_LINK_PHASE;
    TFM-C P7b4 D5; the record of record is written in P7c, E6): the build of
    record (build record {path, sha256} and the build it names), the D3
    neutrality manifest {path, sha256, pass} with its clean-base reference,
    the D4 convention record {path, sha256, verdict}, the opt-in and the
    pinned kernel export manifests (sha256 -> path); paths in the record's
    tree are stored repository-relative (``00runs/...``, :func:`_tree_rel`;
    records before DM7b hold absolute paths). Written as a partial
    file, verified by msrnoise.tfm.validate.load_build_link (the loader that
    load_gate_record dispatches to), then renamed to manifest.json; a record
    the loader refuses is not written."""
    from msrnoise.tfm import validate as V
    _require(birth_inheritance in OPT_IN_TEXT, f'--birth-inheritance {birth_inheritance!r}')
    pins = build_record_pins(build_record)
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('manifest.json',))
    npath = Path(neutrality)
    npath = npath / 'manifest.json' if npath.is_dir() else npath
    cpath = Path(convention_dir)
    cpath = cpath / 'manifest.json' if cpath.is_dir() else cpath
    nm, cm = json.loads(npath.read_text()), json.loads(cpath.read_text())
    _require(nm.get('kind') == KIND_NEUTRALITY and nm.get('pass') is True,
             f'{npath}: not a passing {KIND_NEUTRALITY} manifest')
    _require(cm.get('kind') == KIND_CONVENTION and cm.get('verdict') == N3_VERDICTS[0],
             f'{cpath}: not a {KIND_CONVENTION} record with the verdict {N3_VERDICTS[0]!r}')
    kern = {}
    for k in kernels:
        kp = Path(k).resolve()
        kp = kp / MANIFEST if kp.is_dir() else kp
        kern[P.sha256(kp)] = _tree_rel(kp.parent, out_dir)
    _require(kern, 'pin at least one kernel export')
    brec = dict(pins['build_record'], path=_tree_rel(pins['build_record']['path'], out_dir))
    sp = nm['reference_clean_base']['statepoint']
    sp = _tree_rel(sp, out_dir) if Path(sp).is_absolute() else sp
    rec = {'artifact_schema_version': 1, 'phase': BUILD_LINK_PHASE, 'task': TASK,
           'kind': KIND_BUILD_LINK, 'generated': P.now(),
           'build_record': brec,
           'build': {'libopenmc_sha256': pins['libopenmc_sha256'],
                     'commit_printed': pins['commit_hash_printed'],
                     'executable_sha256': pins['executable_sha256']},
           'neutrality': {'path': _tree_rel(npath, out_dir), 'sha256': P.sha256(npath),
                          'pass': nm.get('pass')},
           'reference_clean_base': {'statepoint_sha256': nm['reference_clean_base'][
               'statepoint_sha256'], 'statepoint': sp},
           'convention': {'path': _tree_rel(cpath, out_dir), 'sha256': P.sha256(cpath),
                          'verdict': cm.get('verdict')},
           'secondary_birth_inheritance': birth_inheritance == 'on',
           'kernels': kern,
           'definition': 'TFM-C P7b4 D5: links the build of record to the TFM-B P3 exports '
                         'through the common clean-base reference; loaded by '
                         'msrnoise.tfm.validate.load_gate_record (kind dispatch)',
           'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / 'manifest.json.partial'
    tmp.write_text(_dumps(rec))
    try:
        gr = V.load_build_link(tmp, P.sha256(tmp))
    except Exception:
        tmp.unlink()
        raise
    tmp.replace(out_dir / 'manifest.json')
    print(f'build link verified: {len(gr.pinned_artifacts)} kernels, reference '
          f'{gr.neutrality_reference}')
    return out_dir / 'manifest.json'


# ------------------------------------------------------------------- CLI

# ===================================================== TASK-20261121-03 P1a (paper H)
# The TRIGA transport tools for paper H's limits (card TASK-20261121-03, phase P1a): the
# cluster site layer of tools/tfm_msre.py P3a for TRIGA runs, the eigenvalue replicas of
# record (eigen-replica), the fixed-source site run, the one-generation eigenvalue control
# (eg-control) and the offset report (offset-report). Nothing here changes a default path.

H_TASK = 'TASK-20261121-03'
H_PHASE = 'TFM-C H-P1a'
REPLICA_SEEDS = tuple(range(1, 21))                  # card P3: seeds 1-20 (preregistered)
REPLICA_GEN, REPLICA_RUN = 'tfm_c_replica_generate.json', 'tfm_c_replica_run.json'
REPLICA_EXPORT = 'tfm_c_replica_export.json'
FS_SITE_RUN = 'tfm_c_fs_site_run.json'
EG_SPEC, EG_RUN, EG_NPZ = 'tfm_c_eg_spec.json', 'tfm_c_eg_run.json', 'tfm_c_eg_control.npz'
KIND_REPLICA_GEN = 'eigen replica generate'
KIND_REPLICA_RUN = 'eigen replica run record'
KIND_FS_SITE_RUN = 'fixed-source site run record'
KIND_EG = 'eg control'
KIND_EG_RUN = 'eg control run record'
KIND_EG_EXPORT = 'eg control export'
KIND_OFFSET = 'offset report'
EXIT_REFUSED = 3
C01_MODEL = 'AMD EPYC 7543P 32-Core Processor'       # the c01 class (F8; the probe's table)
EG_TALLIES = {'nu_mom': (1, 'A'), 'r1_mom': (11, 'R1'), 'mom_glob': (34, None)}
EG_SCORES = ('nu-fission', 'prompt-nu-fission')
EG_EXPORT = {'nu_mom': ('', ('b', 'd', 'm'), ('m', 'd', 'b')),
             'r1_mom': ('r1_', ('b', 'd', 'm'), ('m', 'd', 'b')),
             'mom_glob': ('global_', ('m',), ('m',))}
EG_STEM = {'nu-fission': 'nu_fission_mom', 'prompt-nu-fission': 'prompt_nu_fission_mom'}
OFFSET_T_CRIT = 3.18      # card P4: two-sided 5 %, 3 degrees of freedom (n = 4 groups)
OFFSET_N_GROUPS = 4
OFFSET_Z = 2.0            # card P4: D3 reproduces at z <= 2; R-A attributes to the build at z > 2
OFFSET_SLICES = ('prompt-born', 'type-blind')
OFFSET_RADII = (2, 4)     # fixed_source_offset.py: r < 2, r < 4, r >= 4 (bin units)
# TASK-20261121-03 P1d item 5 (card A1.3 P4 [CHANGED]): the FP arm and the reading word W1-W6
FP_N_RUNS = 8
FP_T_CRIT = 2.365         # two-sided 5 %, 7 degrees of freedom
FP_D_P7C = 0.00970        # mean of +0.941 % and +1.000 % (card F19)
FP_SIGMA_P7C = 0.00064    # 0.064 %
FP_SE_OLD = 0.00151       # 0.151 %
B95_T = 3.182             # B95 = |mean_j O_j| + 3.182 sd_j / 2
B95_MAX = 0.0030          # W1-W3 require B95 <= 0.30 %
W_Z_POP = 2.0
W_Z_PARTLY = 3.0


# TASK-20261121-03 P1d (A1.2): the budgets of the replica path, the seed rule per budget and
# tally set, and the builds whose runs are of record (a later build is added here, e.g. tacc).
H_PHASE_P1D = 'TFM-C H-P1d'
H_BUDGETS = {
    'default': {'particles': 10000, 'batches': 150, 'inactive': 50},     # P1a, seeds 1-20
    'h-1e5': {'particles': 100000, 'batches': 150, 'inactive': 50},
    'h-5e4': {'particles': 50000, 'batches': 150, 'inactive': 50},
    'h-2.5e4': {'particles': 25000, 'batches': 150, 'inactive': 50},
    'h-pilot-1e5': {'particles': 100000, 'batches': 55, 'inactive': 50},  # P2 R-pilot (50 + 5)
    'h-pilot-2.5e4': {'particles': 25000, 'batches': 55, 'inactive': 50},  # P2 M-pilot
    'h-1e5-60': {'particles': 100000, 'batches': 150, 'inactive': 50},   # TASK-20261127-01 P1
}
H_RECORD_BUDGETS = ('h-1e5', 'h-5e4', 'h-2.5e4')
# TASK-20261127-01 P1: h-1e5 extended to 60 runs of record. The extended budget sits beside
# H_RECORD_BUDGETS, not inside it: the record branch would admit seeds 1-20 (p3/p3bt) and the
# mesh series 201-205 (ms) under it. Seeds 1-20 stay under h-1e5; p3/p3bt only.
H_EXTENDED_TASK = 'TASK-20261127-01'
H_EXTENDED_BUDGETS = ('h-1e5-60',)
H_EXTENDED_OF = {'h-1e5-60': 'h-1e5'}     # the budget of record each one extends
H_EXTENDED_SEEDS = tuple(range(21, 61))
H_TOTAL_ACTIVE = 200_000_000          # OQ-13 (owner 2026-11-21): the TRIGA reference set, 2e8
H_MS_TOTAL_ACTIVE = 50_000_000        # card P3m: 5 pooled replicas of 1e7
H_MS_FIRST_SEED = 201                 # card P3m: seeds 201..200 + n_ms
H_PILOT_SEEDS = tuple(range(1001, 2000))   # P2 and P1t4 pilots (1001, 1002, 1011-1106)
H_RECORD_BUILDS = (NECLUSTER_BUILD_NAME, TACC_BUILD_NAME)  # P1t3 added the TACC build
MS_SETS = ('ms', 'ms-r3blind')
# TASK-20261207-02 E4a (opt-in): the smoke budget of the injection tooling (card E4-A7: 5000 x 12,
# 10 inactive, seed 1; never of record), in a table of its own so H_BUDGETS stays as pinned
E4_TASK, E4_PHASE = 'TASK-20261207-02', 'E4a'
E4_SMOKE_BUDGETS = {'e4-smoke': {'particles': 5000, 'batches': 12, 'inactive': 10}}
E4_SMOKE_SEEDS = (1,)
E4_RECORD_BUDGET, E4_RECORD_TALLY_SET = 'h-1e5', 'p3bt'    # the TRIGA records' (card F34)
REPLICA_BUDGETS = {**H_BUDGETS, **E4_SMOKE_BUDGETS}


def replica_seed_rule(budget: str, tally_set: str) -> dict:
    """The admitted seeds of a replica run (card A1.2, P3, P3m, P2): default budget: P1a's 1-20
    (p3, p3bt); a budget of record h-P: p3/p3bt seeds 1..n_runs, n_runs = 2e8 / (100 P), the
    mesh series (ms, ms-r3blind) seeds 201..200 + n_ms, n_ms = 5e7 / (100 P); a pilot budget:
    1001-1999, any tally set; an extended budget of record (TASK-20261127-01, h-1e5-60, h-1e5's
    values): p3/p3bt seeds 21-60, the mesh series nothing. TASK-20261207-02 E4a: the smoke budget
    e4-smoke admits seed 1 with p3 or p3bt (never of record)."""
    if budget in E4_SMOKE_BUDGETS:
        b = E4_SMOKE_BUDGETS[budget]
        seeds = E4_SMOKE_SEEDS if tally_set in ('p3', 'p3bt') else ()
        return {'budget': budget, 'values': dict(b),
                'active_histories': b['particles'] * (b['batches'] - b['inactive']),
                'seeds': [seeds[0], seeds[-1]] if seeds else None, 'n_seeds': len(seeds),
                'admits': seeds, 'rule': f'{E4_TASK} {E4_PHASE} E4-A7: smoke budget, seed 1, '
                                         'p3/p3bt, never of record'}
    _require(budget in H_BUDGETS, f'--budget {budget!r}: choose {sorted(H_BUDGETS)}')
    b = H_BUDGETS[budget]
    n_act = b['particles'] * (b['batches'] - b['inactive'])
    if budget == 'default':
        seeds = REPLICA_SEEDS if tally_set not in MS_SETS else ()
        rule = 'P1a: seeds 1-20, tally sets p3 and p3bt (the mesh series needs an h budget)'
    elif budget in H_EXTENDED_BUDGETS:
        if tally_set in MS_SETS:
            seeds = ()
            rule = (f'{H_EXTENDED_TASK}: budget {budget} admits tally sets p3 and p3bt only (the '
                    'mesh series is not extended)')
        else:
            seeds = H_EXTENDED_SEEDS
            rule = (f'{H_EXTENDED_TASK}: budget of record h-1e5 extended to 60 runs; seeds 1-20 '
                    'stay under h-1e5')
    elif budget in H_RECORD_BUDGETS:
        if tally_set in MS_SETS:
            _require(H_MS_TOTAL_ACTIVE % n_act == 0, f'{budget}: 5e7 / {n_act} is not an integer')
            n = H_MS_TOTAL_ACTIVE // n_act
            seeds = tuple(range(H_MS_FIRST_SEED, H_MS_FIRST_SEED + n))
            rule = f'card P3m: n_ms = 5e7 / {n_act} = {n}, seeds 201..{200 + n}'
        else:
            _require(H_TOTAL_ACTIVE % n_act == 0, f'{budget}: 2e8 / {n_act} is not an integer')
            n = H_TOTAL_ACTIVE // n_act
            seeds = tuple(range(1, n + 1))
            rule = f'card A1.2/P3: n_runs = 2e8 / {n_act} = {n}, seeds 1..{n}'
    else:
        seeds = H_PILOT_SEEDS
        rule = 'pilot budget (card P2, P1t4): seeds 1001-1999, not of record'
    return {'budget': budget, 'values': dict(b), 'active_histories': n_act,
            'seeds': [seeds[0], seeds[-1]] if seeds else None, 'n_seeds': len(seeds),
            'admits': seeds, 'rule': rule}


class Refused(Exception):
    """A run not started (exit 3): the cap gate or the site preflight refused it."""


def _ms():
    """tools/tfm_msre.py, imported when a site layer is used (its P3a functions)."""
    import tfm_msre as MS
    return MS


def env_class(path) -> dict:
    """The CPU class the env record names: python_env.cpu_class.class
    (scripts/necluster_env_probe.py --python-env), or, without that block, c01 when
    cpu.model_name is the c01 model. Pass only for c01 (card F8: transport on c01)."""
    rec = json.loads(Path(path).expanduser().resolve().read_text())
    pe = rec.get('python_env') if isinstance(rec.get('python_env'), dict) else None
    if pe is not None and isinstance(pe.get('cpu_class'), dict):
        cls, src = pe['cpu_class'].get('class'), 'python_env.cpu_class.class'
    else:
        model = (rec.get('cpu') or {}).get('model_name')
        cls = 'c01' if model == C01_MODEL else None
        src = 'cpu.model_name (no python_env.cpu_class block)'
    return {'class': cls, 'source': src, 'required': 'c01', 'pass': cls == 'c01'}


def site_record(site, worker_index=None, env_record=None, site_config_sha256=None,
                node_index=None, job_preflight=None, job_preflight_sha256=None,
                packed=False) -> dict:
    """The site of a run (tools/tfm_msre.py P3a _site_record: tnas, or necluster with
    --worker-index K, --env-record PATH measured on this host, --site-config-sha256), and for
    necluster the CPU class of the env record, refused unless c01. TASK-20261121-03 P1t3:
    tacc (tacc_site_record) with --node-index K, --env-record, --site-config-sha256 and the
    job preflight; the tacc options are refused at the other sites. TASK-20261124-01 P1:
    --packed (necluster only) adds the slot keys of tools/tfm_msre.py packed_slot_record."""
    _require(not packed or site == 'necluster', '--packed belongs to --site necluster '
             '(TASK-20261124-01 P1)')
    if site == TACC_SITE:
        _require(worker_index is None, '--worker-index belongs to --site necluster; --site tacc '
                 'takes --node-index K')
        return tacc_site_record(node_index, env_record, site_config_sha256, job_preflight,
                                job_preflight_sha256)
    _require(node_index is None and job_preflight is None and job_preflight_sha256 is None,
             '--node-index, --job-preflight and --job-preflight-sha256 belong to --site tacc')
    MS = _ms()
    ns = argparse.Namespace(site=site, worker_index=worker_index, env_record=env_record,
                            site_config_sha256=site_config_sha256)
    if packed:
        ns.packed = True
    rec = MS._site_record(ns)
    if site == 'necluster':
        cls = env_class(env_record)
        rec['cpu_class'] = cls
        _require(cls['pass'], f'the env record names CPU class {cls["class"]!r} '
                 f'({cls["source"]}); transport runs of card {H_TASK} go to class c01 only')
    return rec


# ------------------------------------------------- TACC site (TASK-20261121-03 P1t3)
#
# A --site tacc run executes inside one unit of a scripts/tacc_node_runner.py chunk on a partition
# node: no polling preflight per run (the runner's job preflight, with the owner's empty-node
# check, is pinned by sha256 instead), no cap gate (owner: no cap on TACC), the per-run timeout is
# the runner's --unit-timeout. TASK-20261121-03 P1t4b (owner 2026-11-22): records on the node keep
# their real host names and paths. Since TASK-20261126-02 (owner 2026-11-26, 2026-11-27)
# scripts/tacc_site.py fetch copies them to owl by plain rsync with no scrub and no leak scan; the
# fetched tree stays in the gitignored 00runs/, and what is derived from it passes
# scripts/tacc_leakscan.py before commit or sending. Records written before keep their text.

H_PHASE_P1T3 = 'TFM-C H-P1t3'
TACC_SITE = 'tacc'
TACC_NODE_CLASS = 'tacc-bergamo'
TACC_NODE_MODEL = 'AMD EPYC 9754 128-Core Processor'    # P1t0 (scripts/tacc_node_runner.py)
TACC_END_SAMPLE_S = 5.0          # the end-of-run occupancy sample window (reported, not judged)
TACC_CAP_RULE = ('none: no cap gate on TACC (owner 2026-11-21: no cap, no SU limit; card A1.9, '
                 'OQ-22, OQ-27); node-h are reported')
TACC_TIMEOUT_RULE = ("the per-run timeout is the node runner's --unit-timeout (scripts/"
                     "tacc_node_runner.py kills the unit's process group, this command and OpenMC "
                     "with it); 12,600 s for the TRIGA runs of record (card A1.9.3)")
TACC_PREFLIGHT_RULE = ("the chunk's job preflight (scripts/tacc_node_runner.py run --empty-node; "
                       "tacc_site.py submit --empty-node), pinned by sha256: node 'tacc node K' "
                       "and ok. Under the default --purpose production (owner 2026-11-22, the "
                       "oversubscribed partition) its load and openmc tests count only this user's "
                       "processes (no openmc process of ours, our running processes at most "
                       "max_load), and the empty-node verdict is recorded, not judged; under "
                       "--purpose speed (the exclusive partition) the node's 1-minute load is at "
                       "most max_load, no openmc process runs on the node, and the node is empty by "
                       "the owner's rule of 2026-11-22 (P1t0b's method). It replaces the per-run "
                       "load and process polls (card P1t3)")
TACC_HOST_NAME_POLICY = (
    "no scrub on the node (owner 2026-11-22, TASK-20261121-03 P1t4b): the run's records, the "
    "OpenMC log, run_info.json and run_memory.json keep the real host name; the node is identified "
    "by the site label 'tacc node K', the site-config sha256 and the env record. scripts/"
    "tacc_site.py fetch copies them by plain rsync with no scrub and no leak scan (TASK-20261126-02); "
    "the fetched tree stays in the gitignored 00runs/, and what is derived from it passes "
    "scripts/tacc_leakscan.py before commit or sending")
TACC_IDENTITY_POLICY = (
    "no scrub on the node (owner 2026-11-22): every path, user and account stays real (no scrub, "
    "no resolver). scripts/tacc_site.py fetch copies the records by plain rsync with no scrub and no "
    "leak scan (TASK-20261126-02); the fetched tree keeps these values, stays in the gitignored "
    "00runs/ and is never committed, and what is derived from it passes scripts/tacc_leakscan.py "
    "before commit or sending")


#: REV-2dc6870-01 (decision recorded): a TACC node's memory for the ms export-fit check of P1d
#: (REV-1acb8d6-02): the smaller measured MemTotal of the two nodes, 527,314,408 kB (node 0; card
#: F34, P1t0 records). Added only to the records of a --build tacc generate; tools/tfm_b_p3.py
#: NODE_MEMORY_BYTES (necluster only) and every necluster record are unchanged.
TACC_NODE_MEMORY_BYTES = 527_314_408 * 1024
TACC_NODE_MEMORY_SOURCE = ('card F34: MemTotal 527,314,408 kB (tacc node 0) and 527,315,476 kB (tacc '
                           'node 1), the smaller taken (P1t0 records)')


def with_tacc_node_memory(est: dict) -> dict:
    """The export memory estimate of tools/tfm_b_p3.py with the TACC node added to its node
    memory, fit and concurrency tables (a --build tacc generate only). Pure."""
    b = est['bytes']
    return dict(est, node_memory_bytes=dict(est['node_memory_bytes'], tacc=TACC_NODE_MEMORY_BYTES),
                fits_node=dict(est['fits_node'], tacc=bool(b <= TACC_NODE_MEMORY_BYTES)),
                concurrent_exports_per_node=dict(est['concurrent_exports_per_node'],
                                                 tacc=int(TACC_NODE_MEMORY_BYTES // b)),
                tacc_node_memory_source=TACC_NODE_MEMORY_SOURCE)


def _cpu_here() -> dict:
    """This host's CPU model string and whether its flags list avx512f (/proc/cpuinfo)."""
    model, flags = None, ''
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if model is None and line.startswith('model name'):
                model = line.split(':', 1)[1].strip()
            elif not flags and line.startswith('flags'):
                flags = line.split(':', 1)[1]
            if model is not None and flags:
                break
    except OSError:
        pass
    return {'model': model, 'avx512f': 'avx512f' in flags.split()}


def tacc_env_record_info(path, node_index: int) -> dict:
    """--env-record of a --site tacc run: the node's env probe (scripts/necluster_env_probe.py
    --site tacc, raw or its scrubbed copy). Refused unless a JSON object with site 'tacc' whose
    tacc_class.class is tacc-bergamo and whose cpu.model_name is the class model, a scrubbed
    copy's label is 'tacc node K', and this host (measured now) has that model with avx512f: the
    TACC record names no host, so it is tied to this node by class and CPU."""
    _require(env_record_given(path), "--site tacc requires --env-record PATH (the node's env "
             'probe of this attempt: scripts/necluster_env_probe.py --site tacc)')
    p = Path(path).expanduser().resolve()
    _require(p.is_file(), f'--env-record {p} not found')
    try:
        rec = json.loads(p.read_text())
    except ValueError as exc:
        raise ValueError(f'--env-record {p}: unreadable JSON ({exc})') from None
    _require(isinstance(rec, dict), f'--env-record {p}: not a JSON object')
    tc = rec.get('tacc_class')
    cls = tc.get('class') if isinstance(tc, dict) else None
    model = (rec.get('cpu') or {}).get('model_name') if isinstance(rec.get('cpu'), dict) else None
    scrub = rec.get('scrub') if isinstance(rec.get('scrub'), dict) else None
    here = _cpu_here()
    checks = {'record_site_tacc': rec.get('site') == TACC_SITE,
              'record_class': cls == TACC_NODE_CLASS,
              'record_model': model == TACC_NODE_MODEL,
              'scrub_label': scrub is None or scrub.get('label') == f'tacc node {node_index}',
              'here_model': here['model'] == TACC_NODE_MODEL,
              'here_avx512f': here['avx512f'] is True}
    bad = [k for k, v in checks.items() if not v]
    _require(not bad, f'--env-record {p.name}: not a {TACC_NODE_CLASS} env record of tacc node '
             f'{node_index} measured on this node class (failed: {bad}; record class {cls!r}); '
             f'transport runs of card {H_TASK} on TACC go to class {TACC_NODE_CLASS} only')
    return {'path': str(p), 'sha256': P.sha256(p), 'gate': rec.get('gate'),
            'measured_utc': rec.get('measured_utc'), 'class': cls,
            'class_source': 'tacc_class.class', 'scrub_label': scrub and scrub.get('label'),
            'checks': checks, 'host_equal': None,
            'measured_on': 'this node class: the TACC env record names no host; its class and '
                           'CPU model, and this node\'s CPU model and avx512f, were checked at run '
                           'time'}


def env_record_given(path) -> bool:
    return bool(path)


def tacc_job_preflight(path, sha256, node_index: int) -> dict:
    """--job-preflight FILE --job-preflight-sha256 H: the chunk's preflight.json (written by
    scripts/tacc_node_runner.py run before any unit) with its sha256 pinned. Refused (exit 2)
    when absent, of another sha256, not a JSON object, of another node, or without the
    empty-node check (--empty-node); returned with pass False (the run is then not started,
    exit 3) when it is not ok, the load or openmc check failed or the node was not empty."""
    _require(path, "--site tacc requires --job-preflight FILE (the chunk's preflight.json, the "
             "runner's {job_preflight})")
    _require(isinstance(sha256, str) and re.fullmatch(r'[0-9a-f]{64}', sha256) is not None,
             f'--site tacc requires --job-preflight-sha256 H (64 hex; the runner\'s '
             f'{{job_preflight_sha256}}), not {sha256!r}')
    p = Path(path).expanduser().resolve()
    _require(p.is_file(), f'--job-preflight {p} not found')
    got = P.sha256(p)
    _require(got == sha256, f'--job-preflight {p.name}: sha256 {got} is not the pinned {sha256}')
    try:
        rec = json.loads(p.read_text())
    except ValueError as exc:
        raise ValueError(f'--job-preflight {p}: unreadable JSON ({exc})') from None
    _require(isinstance(rec, dict), f'--job-preflight {p}: not a JSON object')
    _require(rec.get('node') == f'tacc node {node_index}', f'--job-preflight {p.name}: node '
             f'{rec.get("node")!r} is not tacc node {node_index}')
    checks = rec.get('checks')
    occ = rec.get('occupancy')
    # owner 2026-11-22: a production chunk records the occupancy without judging it
    # (occupancy.judged false); a speed chunk judges it (checks.empty_node), as P1t3
    reported = isinstance(occ, dict) and occ.get('judged') is False
    _require(isinstance(checks, dict) and isinstance(occ, dict)
             and isinstance(occ.get('verdict'), dict) and ('empty_node' in checks or reported),
             f'--job-preflight {p.name}: no empty-node check (run the chunk with the runner\'s '
             '--empty-node: tacc_site.py submit --empty-node)')
    verdict = occ['verdict']
    tests = {'ok': rec.get('ok') is True, 'load1': checks.get('load1') is True,
             'no_openmc': checks.get('no_openmc') is True}
    if not reported:
        tests['empty_node'] = checks.get('empty_node') is True and verdict.get('empty') is True
    return {'path': str(p), 'sha256': got, 'node': rec.get('node'),
            'measured_utc': rec.get('measured_utc'), 'load1': rec.get('load1'),
            'max_load': rec.get('max_load'), 'openmc_processes': rec.get('openmc_processes'),
            'checks': checks, 'occupancy': {k: occ.get(k) for k in
                                            ('samples', 'verdict', 'slurm_job_oversubscribe')},
            **({'occupancy_judged': False, 'purpose': 'production'} if reported else {}),
            'tests': tests, 'rule': TACC_PREFLIGHT_RULE, 'pass': all(tests.values())}


def tacc_site_record(node_index, env_record, site_config_sha256, job_preflight,
                     job_preflight_sha256) -> dict:
    """--site tacc (card P1t3): --node-index K, --env-record PATH (class tacc-bergamo),
    --site-config-sha256 H, --job-preflight FILE with --job-preflight-sha256 H (all required)."""
    _require(isinstance(node_index, int) and not isinstance(node_index, bool) and node_index >= 0,
             f'--site tacc requires --node-index K (an integer >= 0), not {node_index!r}')
    sc = site_config_sha256
    _require(isinstance(sc, str) and re.fullmatch(r'[0-9a-f]{64}', sc) is not None,
             f'--site tacc requires --site-config-sha256 H (64 hex; tacc_site.py show), not '
             f'{sc!r}')
    env = tacc_env_record_info(env_record, node_index)
    pf = tacc_job_preflight(job_preflight, job_preflight_sha256, node_index)
    return {'site': TACC_SITE, 'site_label': f'tacc node {node_index}', 'worker_index': None,
            'node_index': node_index, 'env_record': env,
            'cpu_class': {'class': env['class'], 'source': 'env record tacc_class.class',
                          'required': TACC_NODE_CLASS, 'pass': env['class'] == TACC_NODE_CLASS},
            'site_config_sha256': sc, 'job_preflight': pf, 'cap': TACC_CAP_RULE,
            'per_run_timeout': TACC_TIMEOUT_RULE, 'host_name_policy': TACC_HOST_NAME_POLICY,
            'identity_policy': TACC_IDENTITY_POLICY, 'phase_p1t3': H_PHASE_P1T3}


def _tacc_no_cap(site, cap_s, prior_wall_s, project_from) -> None:
    """No cap gate on TACC (owner): --cap-s, --project-from and --prior-wall-s refused."""
    if site == TACC_SITE:
        _require(cap_s is None and project_from is None and not prior_wall_s,
                 '--cap-s, --prior-wall-s and --project-from: no cap gate on TACC (owner, card '
                 "A1.9 OQ-22/OQ-27); the per-run timeout is the node runner's --unit-timeout")


TACC_ABSENT = 'TACC site support is not part of this release'


def _tacc_refuse_absent() -> None:
    """--site tacc in a release without the TACC helpers: refused (ValueError) when
    scripts/tacc_node_runner.py is absent; main calls it before any output."""
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'tacc_node_runner.py'
    if not path.is_file():
        raise ValueError(f'{TACC_ABSENT} ({path.name} is absent)')


def _tacc_runner():
    """scripts/tacc_node_runner.py (stdlib) by path, for its occupancy sample; refused when the
    file is absent (a release without the TACC helpers; main refuses --site tacc first)."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'tacc_node_runner.py'
    if not path.is_file():
        raise ValueError(f'{TACC_ABSENT} ({path.name} is absent)')
    spec = importlib.util.spec_from_file_location('tacc_node_runner', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tacc_occupancy_end() -> dict:
    """One occupancy sample at the end of the run (counts only; the runner's method): reported,
    not judged (P1t4 judges contamination; our own other units count as ours)."""
    try:
        R = _tacc_runner()
        s = R.occupancy_sample(TACC_END_SAMPLE_S)
        return {'sample': s, 'verdict': R.empty_node_judge([s]), 'judged': False}
    except Exception as exc:      # noqa: BLE001  (reported only; never changes the run)
        return {'error': type(exc).__name__, 'judged': False}


def projection_s(kind: str, project_from, budget: dict) -> dict:
    """The projected wall time of a run from an earlier run directory: eigenvalue runs by the
    OpenMC log's calculation rates (inactive and active), fixed-source runs by the run
    record's histories per second."""
    MS = _ms()
    d = Path(project_from)
    if kind == 'fixed source':
        info = json.loads((d / RUN_INFO).read_text())
        rate = info.get('histories_per_s_wall')
        _require(rate and rate > 0, f'{d / RUN_INFO}: no histories_per_s_wall')
        n = int(budget['particles']) * int(budget['batches'])
        return {'projection_s': n / rate, 'rates': {'histories_per_s_wall': rate},
                'histories': n}
    r = MS._scan_log(d / B.RUN_LOG)['rates_particles_per_s']
    n_in = int(budget['particles']) * int(budget['inactive'])
    n_act = int(budget['particles']) * (int(budget['batches']) - int(budget['inactive']))
    _require(r.get('active') and (n_in == 0 or r.get('inactive')),
             f'{d}: no calculation rates in its log')
    proj = (n_in / r['inactive'] if n_in else 0.0) + n_act / r['active']
    return {'projection_s': proj, 'rates': r, 'histories': n_in + n_act}


def cap_gate(cap_s, prior_wall_s, projection: dict | None, projected_from, site: str,
             packed: bool = False) -> dict:
    """Not started when the phase's worker time so far plus this run's projection exceeds
    the cap (tools/tfm_msre.py P3a rule)."""
    _require(projection is not None, '--cap-s needs --project-from (an earlier run directory)')
    gate = {'prior_wall_s': float(prior_wall_s), 'projection_s': projection['projection_s'],
            'projection': projection, 'projected_from': str(projected_from),
            'cap_s': float(cap_s), 'site': site,
            'rule': 'not started when the prior worker time of the phase (--prior-wall-s) plus '
                    'this run\'s projection (from an earlier run\'s rates) exceeds the cap'}
    gate['pass'] = bool(gate['prior_wall_s'] + gate['projection_s'] <= gate['cap_s'])
    if packed:      # TASK-20261124-01 P1 (OQ-6): projection x PACK_PROJECTION_FACTOR, recorded
        _ms().packed_cap(gate, gate['projection_s'])
    return gate


def _site_run(run_dir: Path, *, kind: str, record_name: str, openmc_binary, expected_build,
              site: dict, cap: dict | None, preflight_wait_s, run_fn, post_fn, extra: dict,
              after_fn=None) -> dict:
    """Pre-run check (build pins, OMP_NUM_THREADS = 12, library), runtime libraries, the cap
    gate, the site preflight, the run, the necluster scrubs, post_fn(rec), the run record
    (record_name, written last), then after_fn() -- all under the site label for necluster
    (platform.node() returns 'necluster worker K'; records are scrubbed of the account).
    TASK-20261121-03 P1t3, --site tacc: no cap gate; the pinned job preflight (with the
    empty-node check) in place of the polls (not clear: refusal record, Refused); the label
    'tacc node K' as a record field only (no scrub on the node, owner 2026-11-22, nor at the
    plain-rsync fetch, TASK-20261126-02); an end-of-run occupancy sample, reported."""
    MS = _ms()
    necl = site['site'] == 'necluster'
    tacc = site['site'] == TACC_SITE           # TASK-20261121-03 P1t3
    ctx = MS._host_label(site['site_label']) if necl else contextlib.nullcontext()
    with ctx:
        rec = {'kind': kind, 'task': H_TASK, 'phase': H_PHASE, 'run_dir': str(run_dir), **site,
               'host': host_record(), 'started': P.now(), 'tool': _tool_record(), **extra}
        binary, pre = prerun_check(run_dir, openmc_binary, expected_build)
        rec['prerun_check'] = pre
        _require(pre['pass'], f'pre-run check failed (nothing run): {json.dumps(pre)[:800]}')
        libs = MS.runtime_libraries(binary.get('resolved') or binary['path'])
        rec['runtime_libraries'] = libs
        _require(libs['ok'], f'the runtime libraries of {binary["path"]} could not all be '
                 f'resolved by ldd: {json.dumps(libs)[:600]}')
        if cap is not None:
            _require(not tacc, 'no cap gate on TACC')
            rec['cap_gate'] = cap
            if not cap['pass']:
                rec['refused'] = 'cap gate'
                MS._write_json_run(MS._refusal_path(run_dir), rec)
                raise Refused(f'not started: {json.dumps(cap)[:600]}')
        if tacc:      # the job preflight (pinned, checked in site_record) replaces the polls
            jp = site['job_preflight']
            pf = {'site': TACC_SITE, 'source': 'job preflight', 'sha256': jp['sha256'],
                  'tests': jp['tests'], 'rule': TACC_PREFLIGHT_RULE, 'pass': jp['pass']}
        else:
            pf = (MS.preflight_cluster(preflight_wait_s, packed=bool(site.get('packed'))) if necl
                  else MS.preflight(preflight_wait_s))
        rec['preflight'] = pf
        if not pf['pass']:
            rec['refused'] = 'preflight'
            MS._write_json_run(MS._refusal_path(run_dir), rec)
            raise Refused(f'{site["site"]} preflight not clear: {json.dumps(pf)[:600]}')
        t0 = time.monotonic()
        err = None
        try:
            run_fn(binary['path'])
        except Exception as exc:      # noqa: BLE001  (recorded, then re-raised)
            err = exc
        if necl:
            rec['log_host_scrub'] = MS._finalize_log(run_dir / B.RUN_LOG, site['site_label'])
            rec['identity_scrub'] = {n: MS._scrub_identity_file(run_dir / n)
                                     for n in (RUN_INFO, 'run_memory.json')}
        rec.update({'wall_time_s_wrapper': time.monotonic() - t0,
                    'loadavg_end': list(os.getloadavg()), 'finished': P.now(),
                    'log': MS._scan_log(run_dir / B.RUN_LOG),
                    'error': None if err is None else f'{type(err).__name__}: {err}'})
        if tacc:
            rec['occupancy_end'] = tacc_occupancy_end()
        if err is None:
            post_fn(rec, binary)
        else:
            rec['of_record'] = False
        rec['files_sha256'] = _run_dir_listing(run_dir, skip=(record_name,))
        MS._write_json_run(run_dir / record_name, rec)
        if err is not None:
            raise err
        _require(rec.get('of_record') is True, f'run not of record: '
                 f'{json.dumps({k: rec.get(k) for k in ("post_run_check", "opt_in_attribute")})}')
        if after_fn is not None:
            after_fn()
    return rec


# ------------------------------------------------- eigen-replica (item 3)

def _seed_line(text: str, seed: int) -> tuple[str, int]:
    """settings.xml text with the one <seed>1</seed> line set to seed (count of lines)."""
    lines = text.splitlines(keepends=True)
    hit = [i for i, ln in enumerate(lines) if ln.strip() == '<seed>1</seed>']
    if len(hit) == 1:
        ln = lines[hit[0]]
        lines[hit[0]] = ln.replace('<seed>1</seed>', f'<seed>{int(seed)}</seed>')
    return ''.join(lines), len(hit)


def _value_line(text: str, tag: str, value) -> tuple[str, int]:
    """text with the one root-level <tag>old</tag> line set to value (count of such lines)."""
    lines = text.splitlines(keepends=True)
    hit = [i for i, ln in enumerate(lines)
           if re.fullmatch(rf'\s*<{tag}>[^<]*</{tag}>\s*', ln) and ln.startswith('  <')
           and not ln.startswith('   ')]
    if len(hit) == 1:
        ln = lines[hit[0]]
        lines[hit[0]] = re.sub(rf'<{tag}>[^<]*</{tag}>', f'<{tag}>{value}</{tag}>', ln)
    return ''.join(lines), len(hit)


def replica_settings_check(ref: bytes, new: bytes, seed: int, batches=None,
                           budget=None) -> dict:
    """The replica's settings.xml (before the opt-in line) against the reference seed-1
    settings: equal to the reference with the <seed> line set to the seed, (TASK-20261121-03
    P1d) the <particles>, <batches>, <inactive> lines set to a recorded budget and, with source
    points, the lines <source_point>, <batches>b ...</batches>, <separate>true</separate>,
    </source_point> inserted before <output> at the root children's indentation. Bytes."""
    import difflib
    text, n_seed = _seed_line(ref.decode('utf-8'), seed)
    n_budget = {}
    for tag, val in (budget or {}).items():
        text, n_budget[tag] = _value_line(text, tag, int(val))
    lines = text.splitlines(keepends=True)
    if batches:
        out = [i for i, ln in enumerate(lines) if ln.lstrip().startswith('<output')]
        kid = next((ln for ln in lines if ln.startswith(' ') and ln.lstrip().startswith('<')),
                   '  ')
        ind = kid[:len(kid) - len(kid.lstrip())]
        block = [f'{ind}<source_point>\n',
                 f'{ind}{ind}<batches>{" ".join(str(int(b)) for b in batches)}</batches>\n',
                 f'{ind}{ind}<separate>true</separate>\n', f'{ind}</source_point>\n']
        at = out[0] if len(out) == 1 else len(lines) - 1
        lines = lines[:at] + block + lines[at:]
    want = ''.join(lines).encode('utf-8')
    diff = [ln.rstrip('\n') for ln in difflib.unified_diff(
        ref.decode('utf-8').splitlines(keepends=True), new.decode('utf-8').splitlines(keepends=True),
        'settings.xml (reference seed 1)', 'settings.xml (replica)', n=0)]
    rec = {'pass': bool(n_seed == 1 and new == want and all(v == 1 for v in n_budget.values())),
           'seed_lines_in_reference': n_seed,
           'expected_sha256': _bytes_sha256(want), 'diff_lines': diff,
           'rule': 'reference bytes with the <seed> line set and, with source points, the '
                   'source_point lines inserted before <output>; nothing else'}
    if budget:          # TASK-20261121-03 P1d: opt-in key only
        rec['budget_lines'] = {'values': {k: int(v) for k, v in budget.items()},
                               'lines_in_reference': n_budget,
                               'rule': 'the <particles>, <batches>, <inactive> lines of the '
                                       'reference set to the recorded budget'}
    return rec


def replica_tallies_check(ref: bytes, new: bytes, added_ids) -> dict:
    """The replica's tallies.xml against the reference: equal bytes (p3), or (p3bt) the
    reference plus one inserted run of lines that are exactly the <tally> elements with the
    added ids, the rest equal in C14N (no new mesh or filter element)."""
    import difflib
    added_ids = sorted(int(i) for i in added_ids)
    if not added_ids:
        return {'pass': ref == new, 'rule': 'bytes equal to the reference'}
    a = ref.decode('utf-8').splitlines(keepends=True)
    b = new.decode('utf-8').splitlines(keepends=True)
    ops = [op for op in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
           if op[0] != 'equal']
    ok, why, got_ids = False, '', []
    if len(ops) == 1 and ops[0][0] == 'insert':
        try:
            block = ET.fromstring('<x>' + ''.join(b[ops[0][3]:ops[0][4]]) + '</x>')
            got_ids = sorted(int(c.get('id')) for c in block)
            kinds = {c.tag for c in block}
            rb = ET.fromstring(new)
            for t in [t for t in rb if t.tag == 'tally' and int(t.get('id')) in added_ids]:
                rb.remove(t)
            same = _canon(rb) == _canon(ET.fromstring(ref))
            ok = kinds == {'tally'} and got_ids == added_ids and same
            why = '' if ok else f'inserted {sorted(kinds)} ids {got_ids}; rest equal {same}'
        except (ET.ParseError, TypeError, ValueError) as exc:
            why = f'unparsable insertion: {exc}'
    else:
        why = f'{len(ops)} changes {[op[0] for op in ops]}, not one insertion'
    return {'pass': bool(ok), 'reason': why, 'added_tally_ids': got_ids,
            'diff_ops': [list(op) for op in ops],
            'rule': 'the reference plus one inserted run of <tally> elements with the p3bt ids; '
                    'the rest equal in C14N'}


def replica_tallies_check_ms(ref: bytes, new: bytes, spec: dict) -> dict:
    """TASK-20261121-03 P1d: a mesh-series replica's tallies.xml against the reference (P3)
    tallies.xml: the reference without its P3 born-type <tally> elements equals, in C14N, the
    replica without its mesh-series <tally> elements, the meshes A', R2, R3 and their mesh
    filters; the removed elements are exactly those (by id)."""
    import tfm_b_p3 as B3
    ms_ids = sorted(int(spec['tallies'][n]['id']) for n in spec['tallies']
                    if n in B3.MS_ALL_TALLIES)
    p3_ids = sorted(int(r[0]) for r in B3.P3_TALLIES.values())
    new_meshes = sorted(int(spec['meshes'][k]['id']) for k in spec['meshes']
                        if k not in B3.P2_MESHES)
    new_filters = sorted(int(i) for k in spec['meshes'] if k not in B3.P2_MESHES
                         for i in B3.MS_MESH_FILTER_IDS[k])
    why = ''
    try:
        rr, rn = ET.fromstring(ref), ET.fromstring(new)
        got = {'ref_tally': [], 'tally': [], 'mesh': [], 'filter': []}
        for t in [t for t in rr if t.tag == 'tally' and int(t.get('id')) in p3_ids]:
            got['ref_tally'].append(int(t.get('id')))
            rr.remove(t)
        for t in list(rn):
            i = int(t.get('id')) if t.get('id') is not None else None
            if (t.tag == 'tally' and i in ms_ids) or (t.tag == 'mesh' and i in new_meshes) or \
                    (t.tag == 'filter' and i in new_filters):
                got[t.tag].append(i)
                rn.remove(t)
        same = _canon(rr) == _canon(rn)
        ok = bool(same and sorted(got['ref_tally']) == p3_ids and sorted(got['tally']) == ms_ids
                  and sorted(got['mesh']) == new_meshes and sorted(got['filter']) == new_filters)
        why = '' if ok else f'rest equal {same}; removed {got}'
    except (ET.ParseError, TypeError, ValueError) as exc:
        ok, why, got = False, f'unparsable: {exc}', None
    return {'pass': ok, 'reason': why, 'removed': got, 'expected': {
        'ref_tally': p3_ids, 'tally': ms_ids, 'mesh': new_meshes, 'filter': new_filters},
        'rule': 'the reference minus its P3 born-type tallies equals (C14N) the replica minus '
                'its mesh-series tallies, the meshes A\', R2, R3 and their mesh filters'}


def replica_spec_allowed(seed: int, tally_set: str, source_points: bool, bt_names,
                         budget_keys=()) -> list:
    """JSON paths (prefixes) in which the replica spec may differ from the reference seed-1
    default spec (budget_keys: the settings_additions a recorded budget changes,
    TASK-20261121-03 P1d)."""
    import tfm_b_p3 as B3
    allowed = [['generated'], ['inputs_sha256', 'settings.xml'], ['settings_opt_in']]
    if int(seed) != 1:
        allowed.append(['settings_additions', 'seed'])
    allowed += [['settings_additions', k] for k in budget_keys]
    if tally_set == 'p3bt':
        allowed += [['inputs_sha256', 'tallies.xml'], ['tally_memory'], ['tally_set']]
        allowed += [['tallies', n] for n in bt_names]
        allowed += [['score_semantics', k] for k in B3.BT_SEMANTICS]
    if tally_set in MS_SETS:
        allowed += [['inputs_sha256', 'tallies.xml'], ['tally_memory'], ['tally_set'], ['ms'],
                    ['born_meshes']]
        allowed += [['tallies', n] for n in B3.P3_TALLIES]
        allowed += [['tallies', n] for n in bt_names]
        allowed += [['meshes', k] for k in B3.MS_MESH_KEYS if k not in B3.P2_MESHES]
        allowed += [['score_semantics', 'bt_absorption_mom']]
        allowed += [['score_semantics', k] for k in B3.MS_SEMANTICS]
    if source_points:
        allowed.append(['source_points'])
    return allowed


def eigen_replica_generate(deck_dir, seed, reference_run_dir, birth_inheritance, out_dir,
                           build_name=None, build_record=None, tally_set='p3',
                           source_points=False, label=None, budget='default',
                           inject_tallies=None, cross_sections=None,
                           wd_deck_record=None) -> Path:
    """Item 3 (below); TASK-20261207-02 E4a opt-ins: inject_tallies 'i3' (the injection
    tallies on R1) and tally_set 'wd' (the derivative arm on a derived deck, wd_deck_record
    FILE=SHA256) go through e4_replica_generate; without them the base path runs unchanged."""
    if inject_tallies is None and tally_set != WD_TALLY_SET and wd_deck_record is None:
        return _eigen_replica_generate_base(deck_dir, seed, reference_run_dir, birth_inheritance,
                                            out_dir, build_name, build_record, tally_set,
                                            source_points, label, budget)
    return e4_replica_generate(deck_dir, seed, reference_run_dir, birth_inheritance, out_dir,
                               build_name, build_record, tally_set, source_points, label, budget,
                               inject_tallies, cross_sections, wd_deck_record)


def _eigen_replica_generate_base(deck_dir, seed, reference_run_dir, birth_inheritance, out_dir,
                                 build_name=None, build_record=None, tally_set='p3',
                                 source_points=False, label=None, budget='default') -> Path:
    """Item 3: one TRIGA eigenvalue replica run directory (seeds 1-20, default budget) by
    tools/tfm_b_p3.py generate with the opt-ins; the inputs check against the reference
    (reprov seed 1): tfm_b_p3 generate of seed 1 without opt-ins must reproduce its
    inputs_sha256 (as eigen-rerun), then the replica's inputs differ from them only by the
    seed line, the source_point lines and the p3bt tallies; then the opt-in line (one-element
    rule) and the spec rewrite (as eigen-rerun), whose JSON paths differ from the reference
    spec only in replica_spec_allowed. tfm_c_replica_generate.json last."""
    import tempfile
    import tfm_b_p3 as B3
    _require(tally_set in B3.ALL_TALLY_SETS,
             f'--tally-set {tally_set!r}: choose {B3.ALL_TALLY_SETS}')
    rule = replica_seed_rule(budget, tally_set)
    if budget == 'default':
        _require(isinstance(seed, int) and seed in REPLICA_SEEDS,
                 f'--seed {seed!r}: the replica seeds are {REPLICA_SEEDS[0]}..{REPLICA_SEEDS[-1]}'
                 + ('' if tally_set not in MS_SETS else f' (tally set {tally_set} needs an h '
                    'budget)'))
        _require(tally_set not in MS_SETS, f'tally set {tally_set} needs a budget h-*')
    else:
        seeds_text = ('admits no seed' if rule['seeds'] is None
                      else f'admits seeds {rule["seeds"]}')
        _require(isinstance(seed, int) and not isinstance(seed, bool) and seed in rule['admits'],
                 f'--seed {seed!r}: budget {budget} with tally set {tally_set} {seeds_text} '
                 f'({rule["rule"]})')
    _require(birth_inheritance in OPT_IN_TEXT, f'--birth-inheritance {birth_inheritance!r}')
    bvals = REPLICA_BUDGETS[budget]
    bdiff = [k for k in ('particles', 'batches', 'inactive')
             if bvals[k] != B.BUDGET_DEFAULT[k]]
    export_est = None
    if tally_set in MS_SETS:      # REV-1acb8d6-02: one export must fit the node of the build
        export_est = B3.eigen_spec(deck_dir, seed, dict(bvals), tally_set=tally_set)[
            'tally_memory']['export_peak_estimate']
        if build_name == TACC_BUILD_NAME:     # REV-2dc6870-01: the TACC node memory (card F34)
            export_est = with_tacc_node_memory(export_est)
        node_mem = export_est['node_memory_bytes']
        # REV-771f66b0-01: a build whose node memory the estimate does not carry (p7b2, the
        # default build record) is refused, not passed unchecked
        _require(build_name in node_mem,
                 f'tally set {tally_set} with build {build_name or "p7b2 (build record)"}: the '
                 f'export memory estimate guards only the sites '
                 f'{sorted({*node_mem, TACC_BUILD_NAME})} (tools/tfm_b_p3.py NODE_MEMORY_BYTES '
                 f'{sorted(node_mem)}, tacc added by --build tacc; card F16, F34): not generated')
        site = build_name
        _require(export_est['fits_node'][site],
                 f'the export memory estimate {export_est["bytes"]:.3e} B of tally set '
                 f'{tally_set} exceeds the {site} node memory '
                 f'{node_mem.get(site)} B (card F16'
                 + (', F34' if site == TACC_BUILD_NAME else '') + '): not generated')
    pins = resolve_build_pins(build_name, build_record, allow_tacc=True)
    out_dir = Path(out_dir)
    gen_copy = 'tfm_b_spec.generate.json'
    P.refuse_existing(out_dir, (*P.RUN_INPUTS, B.SPEC, gen_copy, REPLICA_GEN))
    ref = Path(reference_run_dir).resolve()
    ref_inputs = json.loads((ref / B.RUN_INFO).read_text())['inputs_sha256']
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        t = Path(tmp) / 'reference_seed1'
        B3.generate(deck_dir, t, 1)
        ref_gen = {n: P.sha256(t / n) for n in P.RUN_INPUTS}
        _require(ref_gen == ref_inputs, f'tfm_b_p3 generate of seed 1 gives {ref_gen}, not the '
                 f'reference run {ref} inputs {ref_inputs}: stop for the owner')
        ref_bytes = {n: (t / n).read_bytes() for n in P.RUN_INPUTS}
        ref_spec = json.loads((t / B.SPEC).read_text())
    if budget == 'default':
        B3.generate(deck_dir, out_dir, seed, tally_set=tally_set, source_points=source_points)
    else:
        B3.generate(deck_dir, out_dir, seed, budget=dict(bvals), tally_set=tally_set,
                    source_points=source_points)
    spec_bytes = (out_dir / B.SPEC).read_bytes()
    spec0 = json.loads(spec_bytes)
    gen_inputs = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
    bt_names = [n for n in spec0['tallies'] if n in B3.BT_TALLIES or n in B3.MS_ALL_TALLIES]
    sp = spec0.get('source_points')
    checks = {n: {'pass': (out_dir / n).read_bytes() == ref_bytes[n]}
              for n in ('geometry.xml', 'materials.xml')}
    checks['settings.xml'] = replica_settings_check(ref_bytes['settings.xml'],
                                                    (out_dir / 'settings.xml').read_bytes(),
                                                    seed, sp['batches'] if sp else None,
                                                    None if budget == 'default' else bvals)
    if tally_set in MS_SETS:
        checks['tallies.xml'] = replica_tallies_check_ms(ref_bytes['tallies.xml'],
                                                         (out_dir / 'tallies.xml').read_bytes(),
                                                         spec0)
    else:
        checks['tallies.xml'] = replica_tallies_check(
            ref_bytes['tallies.xml'], (out_dir / 'tallies.xml').read_bytes(),
            [spec0['tallies'][n]['id'] for n in bt_names])
    _require(all(c['pass'] for c in checks.values()),
             f'replica inputs differ from the reference beyond the recorded diffs: '
             f'{ {n: c["pass"] for n, c in checks.items()} }: stop for the owner')
    opt = write_opt_in(out_dir / 'settings.xml', birth_inheritance)
    spec1 = json.loads(spec_bytes)
    final_inputs = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
    spec1['inputs_sha256']['settings.xml'] = final_inputs['settings.xml']
    spec1['settings_opt_in'] = {
        'element': OPT_IN_TAG, 'value': OPT_IN_TEXT[birth_inheritance],
        'birth_inheritance': birth_inheritance,
        'generated_settings_sha256': gen_inputs['settings.xml'],
        'final_settings_sha256': final_inputs['settings.xml'], 'diff_lines': opt['diff_lines'],
        'tool': f'tools/tfm_c.py eigen-replica generate ({H_TASK} P1a)',
        'tool_sha256': TOOL_SHA256}
    diff = json_leaf_diff(spec0, spec1)
    _require(diff == RERUN_SPEC_DIFF, f'spec rewrite changes {diff}, not {RERUN_SPEC_DIFF}')
    allowed = replica_spec_allowed(seed, tally_set, bool(sp), bt_names, bdiff)
    ref_diff = json_leaf_diff(ref_spec, spec1)
    bad = [d for d in ref_diff if not any(d[:len(a)] == a for a in allowed)]
    _require(not bad, f'the replica spec differs from the reference spec at {bad}: stop for '
             'the owner')
    _write_bytes_atomic(out_dir / gen_copy, spec_bytes)
    P.write_atomic(out_dir / B.SPEC, B._dumps(spec1))
    back = json.loads((out_dir / B.SPEC).read_text())
    _require(back == spec1, f'{out_dir / B.SPEC} read back is not the rewritten spec')
    if budget == 'default':
        production = bool(build_name == NECLUSTER_BUILD_NAME and birth_inheritance == 'on'
                          and tally_set == 'p3bt' and sp)
    else:           # TASK-20261121-03 P1d: the budgets of record h-*, the record builds
        production = bool(build_name in H_RECORD_BUILDS and birth_inheritance == 'on'
                          and budget in H_RECORD_BUDGETS + H_EXTENDED_BUDGETS
                          and ((tally_set == 'p3bt' and sp) or tally_set in MS_SETS))
    rec = {'phase': H_PHASE, 'task': H_TASK, 'kind': KIND_REPLICA_GEN,
           'deck_dir': str(Path(deck_dir).resolve()), 'seed': seed,
           'birth_inheritance': birth_inheritance, 'tally_set': tally_set,
           'source_points': sp, 'opt_in': opt, 'build_name': build_name or 'p7b2',
           'reference_run': {'dir': str(ref), 'run_info_sha256': P.sha256(ref / B.RUN_INFO),
                             'inputs_sha256': ref_inputs,
                             'regenerated_seed1_inputs_equal': True},
           'inputs_checks': checks, 'generated_inputs_sha256': gen_inputs,
           'final_inputs_sha256': final_inputs,
           'spec': {'generated_sha256': _bytes_sha256(spec_bytes), 'generated_copy': gen_copy,
                    'final_sha256': P.sha256(out_dir / B.SPEC), 'json_diff_paths': diff,
                    'diff_vs_reference_spec': ref_diff, 'allowed_prefixes': allowed},
           'tally_memory': spec1['tally_memory'], 'budget': spec1['settings_additions'],
           'expected_build': pins,
           'run_conditions': {'OMP_NUM_THREADS': RUN_THREADS, 'cross_sections_sha256': XS_SHA256,
                              'site': 'necluster class c01 (card F8) for the runs of record'},
           'production_settings': production,
           'production_rule': 'build necluster, birth inheritance on, tally set p3bt, source '
                              'points on (card P3)',
           'label': label, 'generated': P.now(), 'tool': _tool_record(),
           'code_snapshot': code_snapshot()}
    if budget != 'default' or tally_set in MS_SETS:     # TASK-20261121-03 P1d: opt-in keys
        rec['budget_name'] = budget
        rec['seed_rule'] = {k: v for k, v in rule.items() if k != 'admits'}
        rec['production_rule'] = ('build in H_RECORD_BUILDS, birth inheritance on, budget of '
                                  'record (h-1e5, h-5e4, h-2.5e4), and tally set p3bt with source '
                                  'points (card P3) or ms / ms-r3blind (card P3m)')
        rec['phase_p1d'] = H_PHASE_P1D
        if budget in H_EXTENDED_BUDGETS:      # TASK-20261127-01 P1: this budget only
            rec['extended_set'] = {'task': H_EXTENDED_TASK, 'extends': H_EXTENDED_OF[budget],
                                   'seeds': [H_EXTENDED_SEEDS[0], H_EXTENDED_SEEDS[-1]]}
            rec['production_rule'] = (f'build in H_RECORD_BUILDS, birth inheritance on, budget '
                                      f'{budget} (h-1e5 extended to seeds 21-60, '
                                      f'{H_EXTENDED_TASK}), tally set p3bt with source points '
                                      '(card P3)')
        if export_est is not None:
            rec['export_peak_estimate'] = export_est
    if build_name == TACC_BUILD_NAME:     # TASK-20261121-03 P1t3 (A1.9.2: TRIGA on TACC)
        rec['run_conditions']['site'] = (f'tacc class {TACC_NODE_CLASS} (card A1.9.2) for the runs '
                                         'of record')
        rec['phase_p1t3'] = H_PHASE_P1T3
    P.write_atomic(out_dir / REPLICA_GEN, _dumps(rec))
    return out_dir / REPLICA_GEN


def eigen_replica_run(run_dir, openmc_binary, site, worker_index=None, env_record=None,
                      site_config_sha256=None, cap_s=None, prior_wall_s=0.0, project_from=None,
                      preflight_wait_s=300.0, export_dir=None, write_h5=True, node_index=None,
                      job_preflight=None, job_preflight_sha256=None, packed=False) -> Path:
    """Item 3 run: the site layer (_site_run) around the unchanged tools/tfm_b_p3.py run; the
    post-run checks (recorded binary = the pins, the statepoint attribute = the flag, one
    statepoint, every source point present); tfm_c_replica_run.json last; with export_dir,
    the export on this host right after the run (under the site label)."""
    import tfm_b_p3 as B3
    run_dir = Path(run_dir).resolve()
    gen = json.loads((run_dir / REPLICA_GEN).read_text())
    _require(gen.get('kind') == KIND_REPLICA_GEN and gen.get('task') == H_TASK,
             f'{run_dir} is not an eigen-replica run directory')
    P.refuse_existing(run_dir, (REPLICA_RUN,))
    spec = json.loads((run_dir / B.SPEC).read_text())
    now = {n: P.sha256(run_dir / n) for n in P.RUN_INPUTS}
    _require(now == gen['final_inputs_sha256'] == spec['inputs_sha256'],
             f'inputs in {run_dir} differ from the generate record or the spec')
    _tacc_no_cap(site, cap_s, prior_wall_s, project_from)        # TASK-20261121-03 P1t3
    srec = site_record(site, worker_index, env_record, site_config_sha256, node_index,
                       job_preflight, job_preflight_sha256, packed)
    cap = None
    if cap_s is not None:
        proj = projection_s('eigenvalue', project_from, spec['settings_additions']) \
            if project_from else None
        cap = cap_gate(cap_s, prior_wall_s, proj, project_from, site, packed)

    def post(rec, binary):
        info = json.loads((run_dir / B.RUN_INFO).read_text())
        sps = sorted(info['statepoints_sha256'])
        attr = statepoint_opt_in(run_dir / sps[0]) if len(sps) == 1 else None
        post_chk = {'recorded': binary_values(info['openmc_binary']),
                    'expected': {k: gen['expected_build'][k] for k in BUILD_KEYS}}
        post_chk['equal'] = post_chk['recorded'] == post_chk['expected']
        mem = json.loads((run_dir / 'run_memory.json').read_text())
        sp_rec = mem.get('source_points')
        rec.update({'post_run_check': post_chk, 'statepoints': sps,
                    'statepoint_sha256': info['statepoints_sha256'].get(sps[0]) if sps else None,
                    'opt_in_attribute': attr,
                    'attribute_matches_flag': opt_in_matches(attr, gen['birth_inheritance']),
                    'source_points': sp_rec, 'run_memory': mem,
                    'peak_rss_children_bytes': mem.get('peak_rss_children_bytes'),
                    'wall_time_s': info['wall_time_s'], 'seed': gen['seed'],
                    'tally_set': gen['tally_set'], 'birth_inheritance': gen['birth_inheritance'],
                    'production_settings': gen['production_settings']})
        rec['of_record'] = bool(post_chk['equal'] and rec['attribute_matches_flag']
                                and len(sps) == 1
                                and (not gen.get('source_points')
                                     or (sp_rec is not None and not sp_rec['missing'])))

    after = (lambda: eigen_replica_export(run_dir, export_dir, write_h5)) if export_dir else None
    _site_run(run_dir, kind=KIND_REPLICA_RUN, record_name=REPLICA_RUN,
              openmc_binary=openmc_binary, expected_build=gen['expected_build'], site=srec,
              cap=cap, preflight_wait_s=preflight_wait_s,
              run_fn=lambda path: B3.run(run_dir, path, None), post_fn=post,
              extra={'generate_record_sha256': P.sha256(run_dir / REPLICA_GEN)},
              after_fn=after)
    return run_dir / REPLICA_RUN


def eigen_replica_export(run_dir, out_dir, write_h5=True) -> Path:
    """Item 3 export: the run directory against its run record (sha256 of every file), the
    unchanged tools/tfm_b_p3.py export, the necluster identity scrub of its manifest, then
    tfm_c_replica_export.json in the export directory (written last)."""
    import tfm_b_p3 as B3
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    gen = json.loads((run_dir / REPLICA_GEN).read_text())
    run = json.loads((run_dir / REPLICA_RUN).read_text())
    _require(run.get('kind') == KIND_REPLICA_RUN and run.get('of_record') is True,
             f'{run_dir}: run not of record')
    now = _run_dir_listing(run_dir, skip=(REPLICA_RUN,))
    _require(now == run['files_sha256'], f'{run_dir}: files differ from the run record: '
             f'{sorted(set(now.items()) ^ set(run["files_sha256"].items()))}')
    P.refuse_existing(out_dir, (REPLICA_EXPORT,))
    man_path = B3.export(run_dir, out_dir, write_h5=write_h5)
    necl = run.get('site') == 'necluster'
    if necl:
        _ms()._scrub_identity_file(man_path)
    man = json.loads(Path(man_path).read_text())
    _require(man['statepoint_sha256'] == run['statepoint_sha256'],
             'the export read another statepoint')
    rec = {'phase': H_PHASE, 'task': H_TASK, 'kind': 'eigen replica export record',
           'run_dir': str(run_dir), 'seed': gen['seed'], 'tally_set': gen['tally_set'],
           'birth_inheritance': gen['birth_inheritance'], 'site': run.get('site'),
           'site_label': run.get('site_label'), 'build_name': gen['build_name'],
           'statepoint_sha256': run['statepoint_sha256'],
           'export': {'dir': str(out_dir.resolve()), 'manifest_sha256': P.sha256(man_path),
                      'npz_sha256': man['artifacts_sha256'][B.NPZ]},
           'bt_moment_sum_check': man.get('bt_moment_sum_check'),
           'final_bank': man.get('final_bank'), 'source_points': man.get('source_points'),
           'production_settings': gen['production_settings'],
           'generate_record_sha256': P.sha256(run_dir / REPLICA_GEN),
           'run_record_sha256': P.sha256(run_dir / REPLICA_RUN),
           'generated': P.now(), 'tool': _tool_record()}
    text = _dumps(rec)
    if necl:
        text = _ms()._scrub_identity_text(text)[0]
    P.write_atomic(out_dir / REPLICA_EXPORT, text)
    return out_dir / REPLICA_EXPORT


# ===================================== TASK-20261207-02 E4a: injection tallies, derived decks
# Card E4 items 2 and R-1, R-2, R-9 (opt-in; every base path above is unchanged without them).
WD_TALLY_SET = 'wd'
INJECT_DECK_JSON = 'inject_deck.json'
KIND_INJECT_DECK = 'derived absorber deck (TASK-20261207-02 E4a)'
INJECT_DECK_SUBDIR = 'deck'
INJECT_DECK_RTOL = 1e-12          # card E4-A4
# the base decks a derived deck may come from (sha256 of every file; card F35 absorbers)
INJECT_DECK_DIRS = {'triga-v0': 'TRIGA-OpenMC_v0', 'msre-c3': 'MSRE-OpenMC_c3'}
INJECT_DECK_FILES = {
    'triga-v0': {'geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
                 'materials.xml': 'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8',
                 'settings.xml': '76682ec07efc349eea54b48da2dff259e496703b47c74ec4b9f4c66c40a286ad'},
    'msre-c3': {'geometry.xml': 'da7856185cd9fed09bae01501087630d6ef19a74f8fed99adfc76a39ec80cefe',
                'materials.xml': '6113a3ca96d0b05136e10607058063f4aa83614bec8048435f61916784207bfa',
                'plots.xml': '01bf0ff8d8c16879728081b99b94dbc5a3e8cfd7e72e531d6842e72c838bde72',
                'settings.xml': '46244e33c59b9fb44563726a344a63adcf1b7408cdcca9bd8b67407bd04753d8',
                'tallies.xml': 'c5253ec838a9854c1ec83093b057623a73cb1d2d031eaeee88abf1e3a048adf1'}}
INJECT_DECK_REACTOR = {'triga-v0': 'TRIGA', 'msre-c3': 'MSRE'}


def material_atom_densities(materials_xml) -> dict:
    """material id -> {nuclide: atoms/(b cm)} by openmc.Material.get_nuclide_atom_densities
    (OpenMC's id registry reset first, its IDWarnings silenced)."""
    import warnings
    import openmc
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        openmc.reset_auto_ids()
        mats = openmc.Materials.from_xml(str(materials_xml))
        return {int(m.id): {k: float(v) for k, v in m.get_nuclide_atom_densities().items()}
                for m in mats}


def inject_absorbers(key: str) -> dict:
    """material id -> B-10 weight (card F35, R-1): TRIGA the three Fuel materials; MSRE the salt
    11 and the sample baskets 32 at PHI_32 (tools/tfm_msre.py)."""
    if key == 'triga-v0':
        import tfm_b_p3 as B3
        return dict(B3.TRIGA_ABSORBERS)
    if key == 'msre-c3':
        return {11: 1.0, 32: float(_ms().PHI_32)}
    raise ValueError(f'unknown deck {key!r}')


def identify_inject_deck(deck_dir) -> str:
    """The base deck by the sha256 of its files (TRIGA v0 or MSRE c3); anything else refused."""
    deck = Path(deck_dir)
    _require(deck.is_dir(), f'{deck} is not a directory')
    names = sorted(p.name for p in deck.iterdir() if p.is_file())
    for key, pins in INJECT_DECK_FILES.items():
        if names == sorted(pins) and all(P.sha256(deck / n) == h for n, h in pins.items()):
            return key
    raise ValueError(f'{deck} is not a base deck of the injection tooling (TRIGA v0 or MSRE c3 '
                     f'at their sha256 pins: {sorted(INJECT_DECK_FILES)})')


def _inside_reactors(path: Path) -> bool:
    p = Path(path).resolve()
    roots = {(_TOOLS.parent / "reactors").resolve()}
    return any(p == r or r in p.parents for r in roots) or 'reactors' in p.parts


_MATERIAL_SPAN = r'(?ms)^[ \t]*<material\b[^>]*\sid="{mid}"[^>]*>.*?</material>[ \t]*\n'


def material_span(text: str, mid: int) -> tuple[int, int]:
    import re
    hits = list(re.finditer(_MATERIAL_SPAN.format(mid=int(mid)), text))
    _require(len(hits) == 1, f'material {mid}: {len(hits)} <material> elements')
    return hits[0].start(), hits[0].end()


def derived_material_text(span: str, densities: dict, weight: float, density: float,
                          nuclide: str) -> tuple[str, dict]:
    """One absorber <material> element rewritten to units="sum" with every nuclide's atom density
    (openmc get_nuclide_atom_densities) and the nuclide at weight x density added (or added onto a
    density already there); other children kept verbatim."""
    import re
    lines = span.splitlines(keepends=True)
    out, seen, style, ind = [], {}, None, None
    for ln in lines:
        s = ln.strip()
        if s.startswith('<density'):
            ind = ln[:len(ln) - len(ln.lstrip())]
            out.append(f'{ind}<density units="sum"/>\n')
        elif s.startswith('<nuclide'):
            name = re.search(r'\bname="([^"]+)"', s).group(1)
            _require(name in densities, f'nuclide {name} has no atom density')
            val = float(densities[name])
            if name == nuclide:
                val = val + float(weight) * float(density)
            seen[name] = val
            style = style or ('ao_first' if re.match(r'<nuclide\s+(ao|wo)=', s) else 'name_first')
            new, n = re.subn(r'\b(ao|wo)="[^"]*"', f'ao="{val!r}"', ln, count=1)
            _require(n == 1, f'nuclide line without ao/wo: {s}')
            out.append(new)
            last_nuc = len(out)
        elif s.startswith(('<element', '<macroscopic')):
            raise ValueError(f'absorber material with a non-nuclide constituent: {s}')
        else:
            out.append(ln)
    _require(ind is not None and seen, 'absorber material without density or nuclides')
    added = nuclide not in seen
    if added:
        val = float(weight) * float(density)
        nind = out[last_nuc - 1][:len(out[last_nuc - 1]) - len(out[last_nuc - 1].lstrip())]
        line = (f'{nind}<nuclide ao="{val!r}" name="{nuclide}"/>\n' if style == 'ao_first'
                else f'{nind}<nuclide name="{nuclide}" ao="{val!r}"/>\n')
        out.insert(last_nuc, line)
        seen[nuclide] = val
    return ''.join(out), {'added_line': added, 'nuclide_densities': seen}


def inject_deck(deck, density, out) -> Path:
    """Card E4-A4: a derived deck under out/deck/ with B-10 added to the absorber materials at
    density N (atoms/(b cm); MSRE basket 32 at PHI_32 N); every original nuclide density kept
    (the absorber materials rewritten in units="sum"), every other byte of the deck kept;
    out/inject_deck.json last (the record --wd-deck-record pins)."""
    import tfm_b_p3 as B3
    deck, out = Path(deck), Path(out)
    _require(math.isfinite(float(density)) and float(density) > 0,
             f'--absorber-density {density!r}: a positive atom density [atoms/(b cm)]')
    _require(not _inside_reactors(out), f'{out}: a derived deck never goes into reactors/ (card '
             'Constraints)')
    _require(not out.exists(), f'{out} exists (outputs are append-only)')
    key = identify_inject_deck(deck)
    absorbers = inject_absorbers(key)
    nuc = B3.ABSORBER_NUCLIDE
    text = (deck / 'materials.xml').read_text()
    base_dens = material_atom_densities(deck / 'materials.xml')
    for mid in absorbers:
        _require(mid in base_dens, f'absorber material {mid} not in {deck}/materials.xml')
    spans = sorted(((*material_span(text, mid), mid) for mid in absorbers))
    pieces, pos, per = [], 0, {}
    for a, b, mid in spans:
        pieces.append(text[pos:a])
        new, rec = derived_material_text(text[a:b], base_dens[mid], absorbers[mid], density, nuc)
        pieces.append(new)
        per[mid] = rec
        pos = b
    pieces.append(text[pos:])
    new_text = ''.join(pieces)
    tmp = out.parent / (out.name + '.partial')
    _require(not tmp.exists(), f'{tmp} exists')
    (tmp / INJECT_DECK_SUBDIR).mkdir(parents=True)
    try:
        for f in sorted(p for p in deck.iterdir() if p.is_file()):
            if f.name != 'materials.xml':
                shutil.copyfile(f, tmp / INJECT_DECK_SUBDIR / f.name)
        (tmp / INJECT_DECK_SUBDIR / 'materials.xml').write_text(new_text)
        chk = inject_deck_check(deck, tmp / INJECT_DECK_SUBDIR, absorbers, float(density))
        _require(chk['pass'], f'derived deck check fails: {json.dumps(chk)[:800]}')
        dd = tmp / INJECT_DECK_SUBDIR
        rec = {'kind': KIND_INJECT_DECK, 'task': E4_TASK, 'phase': E4_PHASE, 'reactor':
               INJECT_DECK_REACTOR[key], 'base_deck_key': key,
               'base_deck': {'dir': str(deck.resolve()), 'deck_sha256': P.deck_sha256(deck),
                             'files_sha256': {n: P.sha256(deck / n) for n in INJECT_DECK_FILES[key]}},
               'absorber_density_atoms_per_barn_cm': float(density), 'nuclide': nuc,
               'absorbers': {str(m): {'weight': float(w), 'added': float(w) * float(density),
                                      'nuclide_line_added': per[m]['added_line'],
                                      'b10_before': base_dens[m].get(nuc, 0.0),
                                      'b10_after': per[m]['nuclide_densities'][nuc]}
                             for m, w in absorbers.items()},
               'deck_subdir': INJECT_DECK_SUBDIR,
               'files_sha256': {p.name: P.sha256(p) for p in sorted(dd.iterdir())},
               'deck_sha256_definition': B.DECK_SHA_DEFINITION, 'check': chk,
               'rule': ('absorber materials rewritten to units="sum" with ao = the atom densities '
                        'of openmc.Material.get_nuclide_atom_densities (Python atomic masses; '
                        'the base g/cm3 materials are converted by OpenMC with the library AWR, '
                        'so the derived deck\'s run densities differ from the base deck\'s by '
                        'at most about 1e-5 relative (measured 9.04e-6 TRIGA Fuel, 6.94e-6 MSRE '
                        'salt)) and B-10 added at weight x N (onto a B-10 density already there: '
                        'MSRE basket 32 holds 2.4e-6 atoms/(b cm) of structural B-10); every other '
                        'line of every file byte-identical'),
               'generated': P.now(), 'tool': _tool_record()}
        P.write_atomic(tmp / INJECT_DECK_JSON, _dumps(rec))
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    rec_path = out / INJECT_DECK_JSON
    print(f'derived deck {out / INJECT_DECK_SUBDIR}, record {rec_path} sha256 '
          f'{P.sha256(rec_path)}')
    return rec_path


def inject_deck_check(base, derived, absorbers: dict, density: float) -> dict:
    """E4-A4 on the files: every original nuclide density in every material within 1e-12
    relative; B-10 = before + weight x N in the absorbers within 1e-12; the other material
    elements and the other files byte-identical."""
    import tfm_b_p3 as B3
    nuc = B3.ABSORBER_NUCLIDE
    b = material_atom_densities(Path(base) / 'materials.xml')
    d = material_atom_densities(Path(derived) / 'materials.xml')
    worst, bad = 0.0, []
    for mid, nd in b.items():
        for k, v in nd.items():
            if mid in absorbers and k == nuc:
                continue
            got = d.get(mid, {}).get(k)
            r = abs(got - v) / abs(v) if got is not None and v != 0 else (0.0 if got == v else 1.0)
            worst = max(worst, r)
            if r > INJECT_DECK_RTOL:
                bad.append([mid, k, v, got])
    b10 = {}
    for mid, w in absorbers.items():
        want = b[mid].get(nuc, 0.0) + w * density
        got = d[mid].get(nuc)
        b10[str(mid)] = {'want': want, 'got': got,
                         'rel': None if got is None else abs(got - want) / want}
    extra = [[mid, sorted(set(d[mid]) - set(b[mid]) - {nuc})] for mid in d if mid in b
             and set(d[mid]) - set(b[mid]) - {nuc}]
    bt, dt = (Path(base) / 'materials.xml').read_text(), (Path(derived) / 'materials.xml').read_text()
    others_equal = True
    for mid in b:
        if mid in absorbers:
            continue
        x, y = material_span(bt, mid), material_span(dt, mid)
        others_equal &= bt[x[0]:x[1]] == dt[y[0]:y[1]]
    files = {f.name: P.sha256(f) == P.sha256(Path(derived) / f.name)
             for f in sorted(Path(base).iterdir()) if f.is_file() and f.name != 'materials.xml'}
    ok = bool(not bad and not extra and set(d) == set(b) and others_equal and all(files.values())
              and all(v['rel'] is not None and v['rel'] <= INJECT_DECK_RTOL for v in b10.values()))
    return {'pass': ok, 'original_nuclides_max_rel': worst, 'violations': bad[:20],
            'b10': b10, 'extra_nuclides': extra, 'other_materials_byte_identical': others_equal,
            'other_files_byte_identical': files, 'rtol': INJECT_DECK_RTOL}


def load_wd_deck_record(arg: str, deck_dir, reactor: str) -> dict:
    """--wd-deck-record FILE=SHA256: the inject-deck record at its sha256, the deck_dir its
    derived deck (files at the recorded sha256), of the expected reactor, every absorber material
    holding B-10 (OpenMC's nuclide_density derivative needs it there, card R-9)."""
    import tfm_b_p3 as B3
    _require(isinstance(arg, str) and '=' in arg, f'--wd-deck-record {arg!r}: FILE=SHA256')
    path, sha = arg.rsplit('=', 1)
    p = Path(path)
    _require(p.is_file(), f'--wd-deck-record: {p} missing')
    got = P.sha256(p)
    _require(got == sha, f'--wd-deck-record: {p} has sha256 {got}, not the pinned {sha}')
    rec = json.loads(p.read_text())
    _require(rec.get('kind') == KIND_INJECT_DECK, f'{p} is not an inject-deck record')
    _require(rec.get('reactor') == reactor, f'{p} is a {rec.get("reactor")} deck, not {reactor}')
    deck = Path(deck_dir)
    _require(not _inside_reactors(deck), f'--tally-set wd: {deck} is in reactors/ (the derivative '
             'arm runs on a derived deck under 00runs/)')
    now = {f.name: P.sha256(f) for f in sorted(deck.iterdir()) if f.is_file()}
    _require(now == rec['files_sha256'], f'{deck} is not the derived deck of {p} (files sha256 '
             'differ)')
    # the base deck of this checkout by its key and sha256 pins (the record's dir may name
    # another checkout of the same bytes)
    here = _TOOLS.parent / 'reactors' / INJECT_DECK_DIRS[rec['base_deck_key']]
    _require(identify_inject_deck(here) == rec['base_deck_key']
             and {n: P.sha256(here / n) for n in INJECT_DECK_FILES[rec['base_deck_key']]}
             == rec['base_deck']['files_sha256'],
             f'the base deck {here} differs from the one of {p}')
    dens = material_atom_densities(deck / 'materials.xml')
    lack = [m for m in rec['absorbers']
            if (dens.get(int(m), {}).get(B3.ABSORBER_NUCLIDE) or 0.0) <= 0.0]
    _require(not lack, f'--tally-set wd: absorber materials {lack} of {deck} hold no B-10')
    return dict(rec, record_path=str(p.resolve()), record_sha256=got, base_deck_here=str(here))


def inject_additivity_check(base: bytes, new: bytes, block: dict) -> dict:
    """Card E4-A2: every element of the base tallies.xml (mesh, filter, tally, derivative, by
    tag and id) present in the new one unchanged (C14N), and the added elements exactly the
    block's tallies, new filters and derivatives, no new mesh; ids disjoint by construction."""
    try:
        rb, rn = ET.fromstring(base), ET.fromstring(new)
    except ET.ParseError as exc:
        return {'pass': False, 'reason': f'unparsable: {exc}'}
    key = lambda e: (e.tag, e.get('id'))   # noqa: E731
    bm = {key(e): _canon(e) for e in rb}
    nm = {key(e): _canon(e) for e in rn}
    dup = len(bm) != len(list(rb)) or len(nm) != len(list(rn))
    changed = sorted(k for k in bm if nm.get(k) != bm[k])
    added = sorted(set(nm) - set(bm))
    want = sorted({('tally', str(t['id'])) for t in block['tallies'].values()}
                  | {('filter', str(f['id'])) for f in block['new_filters']}
                  | {('derivative', str(d['id'])) for d in block['derivatives'].values()})
    base_ids = {}
    for tag, i in bm:
        base_ids.setdefault(tag, set()).add(i)
    collide = sorted([t, i] for t, i in want if i in base_ids.get(t, set()))
    ok = bool(not dup and not changed and added == want and not collide
              and all(t != 'mesh' for t, _ in added))
    return {'pass': ok, 'duplicate_ids': dup, 'base_elements_changed_or_missing': changed,
            'added': added, 'expected_added': want, 'colliding_ids': collide,
            'n_base_elements': len(bm), 'n_new_elements': len(nm),
            'rule': 'every base element (tag, id) unchanged in C14N; added exactly the block\'s '
                    'tallies, filters and derivatives; ids disjoint from the base\'s; no new mesh'}


def e4_xs_library(cross_sections) -> str:
    xs = cross_sections or os.environ.get('OPENMC_CROSS_SECTIONS')
    _require(xs, '--cross-sections (or OPENMC_CROSS_SECTIONS): the run library, read for the '
             'B-10 table (card R-2)')
    got = P.sha256(xs)
    _require(got == XS_SHA256, f'{xs} has sha256 {got}, not the run library of record {XS_SHA256}')
    return str(Path(xs).resolve())


def e4_replica_generate(deck_dir, seed, reference_run_dir, birth_inheritance, out_dir,
                        build_name, build_record, tally_set, source_points, label, budget,
                        inject_tallies, cross_sections, wd_deck_record) -> Path:
    """E4a: the base replica (the unchanged base path, with all its checks) in a scratch
    directory; tools/tfm_b_p3.py generate with the injection tallies (and, with --tally-set wd,
    the derivative tallies) in another; E4-A2 (settings, geometry, materials byte-equal, tallies
    additive, the spec differing only by the block); then the run directory: the base's final
    files, the new tallies.xml, for wd the derived deck's materials.xml, the spec and record."""
    import tempfile
    import tfm_b_p3 as B3
    wd = tally_set == WD_TALLY_SET
    _require(inject_tallies in (None, *B3.INJECT_SETS),
             f'--inject-tallies {inject_tallies!r}: choose {B3.INJECT_SETS}')
    _require(wd or wd_deck_record is None, '--wd-deck-record belongs to --tally-set wd')
    _require(not wd or wd_deck_record, '--tally-set wd needs --wd-deck-record FILE=SHA256 (the '
             'inject-deck record of the derived deck)')
    _require(wd or tally_set == E4_RECORD_TALLY_SET,
             f'--inject-tallies takes the records\' tally set {E4_RECORD_TALLY_SET} (or wd), not '
             f'{tally_set!r} (card E4-A8)')
    _require(budget == E4_RECORD_BUDGET or budget in E4_SMOKE_BUDGETS,
             f'--inject-tallies and --tally-set wd take the records\' budget {E4_RECORD_BUDGET} '
             f'(or --smoke), not {budget!r} (card E4-A8)')
    _require(source_points, 'the records\' runs have source points: pass --source-points (card '
             'E4-A8)')
    xs = e4_xs_library(cross_sections)
    wrec, gen_deck = None, Path(deck_dir)
    inject = {'set': inject_tallies or 'i3', 'cross_sections': xs}
    if wd:
        wrec = load_wd_deck_record(wd_deck_record, deck_dir, 'TRIGA')
        gen_deck = Path(wrec['base_deck_here'])
        inject['wd'] = {'deck_record': {'path': wrec['record_path'],
                                        'sha256': wrec['record_sha256']},
                        'absorber_density': wrec['absorber_density_atoms_per_barn_cm'],
                        'derived_deck_dir': str(Path(deck_dir).resolve()),
                        'derived_files_sha256': wrec['files_sha256']}
    else:
        _require(identify_inject_deck(deck_dir) == 'triga-v0',
                 f'{deck_dir} is not the TRIGA v0 deck')
    out_dir = Path(out_dir)
    gen_copy = 'tfm_b_spec.generate.json'
    P.refuse_existing(out_dir, (*P.RUN_INPUTS, B.SPEC, gen_copy, REPLICA_GEN))
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        bdir, idir = Path(tmp) / 'base', Path(tmp) / 'inj'
        _eigen_replica_generate_base(gen_deck, seed, reference_run_dir, birth_inheritance, bdir,
                                     build_name, build_record, E4_RECORD_TALLY_SET, True, label,
                                     budget)
        bgen = json.loads((bdir / REPLICA_GEN).read_text())
        B3.generate(gen_deck, idir, seed, budget=dict(REPLICA_BUDGETS[budget]),
                    tally_set=E4_RECORD_TALLY_SET, source_points=True, inject=inject)
        checks = {n: {'pass': (idir / n).read_bytes() == (bdir / n).read_bytes()}
                  for n in ('geometry.xml', 'materials.xml')}
        checks['settings.xml'] = {'pass': P.sha256(idir / 'settings.xml')
                                  == bgen['generated_inputs_sha256']['settings.xml']}
        ispec_bytes = (idir / B.SPEC).read_bytes()
        ispec = json.loads(ispec_bytes)
        sdiff = json_leaf_diff(json.loads((bdir / gen_copy).read_text()), ispec)
        allowed = [['generated'], ['inputs_sha256', 'tallies.xml'], ['inject_tallies']]
        checks['spec'] = {'pass': all(any(d[:len(a)] == a for a in allowed) for d in sdiff),
                          'diff_paths': sdiff, 'allowed_prefixes': allowed}
        block = ispec['inject_tallies']
        checks['tallies.xml'] = inject_additivity_check((bdir / 'tallies.xml').read_bytes(),
                                                        (idir / 'tallies.xml').read_bytes(), block)
        _require(all(c['pass'] for c in checks.values()),
                 f'the injection inputs are not the base plus the new tallies (card E4-A2): '
                 f'{ {n: c["pass"] for n, c in checks.items()} }: stop for the owner')
        out_dir.mkdir(parents=True, exist_ok=True)
        for n in ('geometry.xml', 'settings.xml', 'materials.xml'):
            shutil.copyfile(bdir / n, out_dir / n)
        if wd:
            shutil.copyfile(Path(deck_dir) / 'materials.xml', out_dir / 'materials.xml')
            _require(P.sha256(out_dir / 'materials.xml') == wrec['files_sha256']['materials.xml'],
                     'the derived materials.xml copy differs from the deck record')
        shutil.copyfile(idir / 'tallies.xml', out_dir / 'tallies.xml')
        _write_bytes_atomic(out_dir / gen_copy, ispec_bytes)
        spec = json.loads((bdir / B.SPEC).read_text())
        spec['inject_tallies'] = block
        spec['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
        if wd:
            spec['deck_dir'] = str(Path(deck_dir).resolve())
            spec['deck_sha256'] = P.deck_sha256(Path(deck_dir))
            spec['wd_deck'] = {'record': inject['wd']['deck_record'],
                               'base_deck': wrec['base_deck'],
                               'absorber_density': inject['wd']['absorber_density']}
        P.write_atomic(out_dir / B.SPEC, B._dumps(spec))
        _require(json.loads((out_dir / B.SPEC).read_text()) == spec, 'spec read back differs')
        final = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
        rec = dict(bgen)
        rec['final_inputs_sha256'] = final
        rec['generated_inputs_sha256'] = {n: P.sha256(idir / n) for n in P.RUN_INPUTS}
        rec['spec'] = dict(bgen['spec'], generated_sha256=_bytes_sha256(ispec_bytes),
                           final_sha256=P.sha256(out_dir / B.SPEC))
        rec['tally_memory'] = spec['tally_memory']
    if wd:
        rec['deck_dir'] = str(Path(deck_dir).resolve())
        rec['production_settings'] = False
    rec['e4'] = {'card': f'{E4_TASK} {E4_PHASE}', 'inject_set': inject['set'],
                 'tally_set': tally_set, 'base_tally_set': E4_RECORD_TALLY_SET,
                 'budget': budget, 'smoke': budget in E4_SMOKE_BUDGETS,
                 'additivity_checks': checks, 'cross_sections': {'path': xs,
                                                                 'sha256': XS_SHA256},
                 'b10_table': block['b10_table'], 'inject_tally_memory': block['tally_memory'],
                 'base_generate_record_sha256': _bytes_sha256(_dumps(bgen).encode()),
                 'wd': inject.get('wd'),
                 'rule': 'base replica by the unchanged path; the injection inputs equal it '
                         'except tallies.xml (base elements unchanged, new ones added) and the '
                         'spec block inject_tallies' + ('; materials.xml of the derived deck '
                                                         '(--wd-deck-record)' if wd else '')}
    rec['label'] = label
    rec['generated'] = P.now()
    rec['tool'] = _tool_record()
    rec['code_snapshot'] = code_snapshot()
    P.write_atomic(out_dir / REPLICA_GEN, _dumps(rec))
    return out_dir / REPLICA_GEN


# ------------------------------------------------- fixed source on a site (item 4)

def ce_fs_site_run(run_dir, openmc_binary, site, worker_index=None, env_record=None,
                   site_config_sha256=None, cap_s=None, prior_wall_s=0.0, project_from=None,
                   preflight_wait_s=300.0, node_index=None, job_preflight=None,
                   job_preflight_sha256=None, packed=False) -> Path:
    """Item 4: the site layer around the unchanged fixed-source run (ce_fs_run); the run
    record tfm_c_fs_site_run.json (written last) adds the post-run checks."""
    run_dir = Path(run_dir).resolve()
    spec = json.loads((run_dir / CE_SPEC).read_text())
    _require(spec.get('phase') == CE_PHASE and spec.get('kind') == 'fixed source'
             and spec.get('artifact_schema_version') == 2,
             f'{run_dir} is not a version-2 fixed-source run directory')
    P.refuse_existing(run_dir, (FS_SITE_RUN,))
    _tacc_no_cap(site, cap_s, prior_wall_s, project_from)        # TASK-20261121-03 P1t3
    srec = site_record(site, worker_index, env_record, site_config_sha256, node_index,
                       job_preflight, job_preflight_sha256, packed)
    cap = None
    if cap_s is not None:
        proj = projection_s('fixed source', project_from, spec['settings']) \
            if project_from else None
        cap = cap_gate(cap_s, prior_wall_s, proj, project_from, site, packed)

    def post(rec, binary):
        info = json.loads((run_dir / RUN_INFO).read_text())
        sps = sorted(info['statepoints_sha256'])
        attr = statepoint_opt_in(run_dir / sps[0]) if len(sps) == 1 else None
        rec.update({'build_check': info.get('build_check'), 'statepoints': sps,
                    'opt_in_attribute': attr,
                    'attribute_matches_flag': opt_in_matches(
                        attr, 'on' if spec.get('secondary_birth_inheritance') else 'off'),
                    'wall_time_s': info.get('wall_time_s'),
                    'histories_per_s_wall': info.get('histories_per_s_wall'),
                    'peak_rss_children_bytes': info.get('peak_rss_children_bytes'),
                    'source_selection': spec.get('source_selection')})
        rec['of_record'] = bool((info.get('build_check') or {}).get('equal')
                                and rec['attribute_matches_flag'] and len(sps) == 1)

    _site_run(run_dir, kind=KIND_FS_SITE_RUN, record_name=FS_SITE_RUN,
              openmc_binary=openmc_binary, expected_build=spec['expected_build'], site=srec,
              cap=cap, preflight_wait_s=preflight_wait_s,
              run_fn=lambda path: ce_fs_run(run_dir, path, None), post_fn=post,
              extra={'spec_sha256': P.sha256(run_dir / CE_SPEC)})
    return run_dir / FS_SITE_RUN


# ------------------------------------------------- eg-control (item 5)

def eg_tallies(meshes: dict) -> dict:
    """[MeshBorn, Mesh, LifetimeMoment(2)] on A and R1 and [LifetimeMoment(2)] globally, x
    [nu-fission, prompt-nu-fission], collision; the TFM-B ids (nu_mom 1, r1_mom 11) and the
    fixed-source global moment id 34."""
    out = {}
    for name, (tid, key) in EG_TALLIES.items():
        filters = []
        if key is not None:
            fb, fm = B.MESH_FILTER_IDS[key]
            filters += [{'type': 'MeshBorn', 'id': fb, 'mesh': key,
                         'n_bins': meshes[key]['n_bins']},
                        {'type': 'Mesh', 'id': fm, 'mesh': key, 'n_bins': meshes[key]['n_bins']}]
        filters.append({'type': 'LifetimeMoment', 'id': B.LM_FILTER_ID, 'order': MOMENT_ORDER})
        out[name] = {'id': tid, 'mesh': key, 'filters': filters, 'scores': list(EG_SCORES),
                     'estimator_xml': 'collision', 'estimator_expected': 'collision'}
    return out


def eg_generate(fs_run_dir, out_dir, particles, seed, birth_inheritance, build_name=None,
                build_record=None, label=None) -> Path:
    """Item 5: one-generation eigenvalue control. Eigenvalue mode, batches 1, inactive 0, no
    IFP (no ifp_n_generation), file source = the fixed-source run's source.h5 (copied; its
    sha256 pinned by that run's spec and inputs), the deck's geometry and materials (equal to
    the fixed-source run's), the opt-in line, and eg_tallies on A and R1."""
    import openmc
    _require(birth_inheritance in OPT_IN_TEXT, f'--birth-inheritance {birth_inheritance!r}')
    pins = resolve_build_pins(build_name, build_record, allow_tacc=True)
    fs = Path(fs_run_dir).resolve()
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (*CE_RUN_INPUTS, EG_SPEC))
    ns, sd = _posint(particles, 'particles'), _posint(seed, 'seed')
    fspec = json.loads((fs / CE_SPEC).read_text())
    _require(fspec.get('phase') == CE_PHASE and fspec.get('kind') == 'fixed source',
             f'{fs} is not a fixed-source run directory')
    src_sha = P.sha256(fs / 'source.h5')
    _require(src_sha == fspec['source_file']['sha256'] == fspec['inputs_sha256']['source.h5'],
             f'{fs / "source.h5"} differs from its spec')
    _require({'A', 'R1'} <= set(fspec['meshes']), f'{fs}: meshes {list(fspec["meshes"])}, '
             'eg-control tallies A and R1')
    deck = Path(fspec['deck_dir']).expanduser()
    _require(P.deck_sha256(deck) == fspec['deck_sha256'], f'deck {deck} changed')
    for n in ('geometry.xml', 'materials.xml'):
        _require(P.sha256(deck / n) == fspec['inputs_sha256'][n],
                 f'deck {n} differs from the fixed-source run input')
    dset = ET.parse(deck / 'settings.xml').getroot()
    _require((dset.findtext('run_mode') or '').strip() == 'eigenvalue',
             'the deck is not an eigenvalue deck')
    for tag in ('ifp_n_generation', 'seed'):
        _require(dset.find(tag) is None, f'deck settings already set <{tag}>')
    meshes = {k: dict(fspec['meshes'][k]) for k in ('A', 'R1')}
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / n, out_dir / n)
    tmp = out_dir / 'source.h5.partial'
    shutil.copyfile(fs / 'source.h5', tmp)
    _require(P.sha256(tmp) == src_sha, 'copy of source.h5 differs')
    tmp.replace(out_dir / 'source.h5')
    src = ET.fromstring(B._xml_tostring(openmc.FileSource('source.h5').to_xml_element()))
    if src.get('file') is not None:
        src.set('file', 'source.h5')
    elif src.find('file') is not None:
        src.find('file').text = 'source.h5'
    else:
        raise ValueError('cannot locate the file name in the FileSource XML element')
    B._write_settings(deck / 'settings.xml', out_dir / 'settings.xml',
                      {'particles': ns, 'batches': 1, 'inactive': 0, 'seed': sd},
                      replace={'source': src})
    opt = write_opt_in(out_dir / 'settings.xml', birth_inheritance)
    root = ET.parse(out_dir / 'settings.xml').getroot()
    _require(root.find('ifp_n_generation') is None and root.findtext('batches') == '1'
             and root.findtext('inactive') == '0', 'eg-control settings are not one batch, '
             'no inactive batch, no IFP')
    spec = {'artifact_schema_version': 1, 'phase': H_PHASE, 'task': H_TASK, 'kind': KIND_EG,
            'energy_mode': 'continuous-energy', 'deck_dir': str(deck),
            'deck_sha256': fspec['deck_sha256'],
            'deck_sha256_definition': fspec['deck_sha256_definition'],
            'meshes': meshes, 'mesh_bin_order': FLAT_INDEX,
            'settings': {'run_mode': 'eigenvalue', 'particles': ns, 'batches': 1, 'inactive': 0,
                         'seed': sd, 'ifp': 'none (no ifp_n_generation)',
                         'source': 'file source.h5 (the fixed-source run\'s, t = 0 sites)',
                         OPT_IN_TAG: OPT_IN_TEXT[birth_inheritance]},
            'secondary_birth_inheritance': birth_inheritance == 'on', 'settings_opt_in': opt,
            'fixed_source_run': {'dir': str(fs), 'spec_sha256': P.sha256(fs / CE_SPEC),
                                 'source_sha256': src_sha,
                                 'source_selection': fspec.get('source_selection'),
                                 'seed': fspec['settings']['seed']},
            'source_file': {'file': 'source.h5', 'sha256': src_sha,
                            'n_sites': fspec['source_file']['n_sites']},
            'cross_sections_expected': fspec['cross_sections_expected'],
            'expected_build': dict({k: pins[k] for k in BUILD_KEYS},
                                   build_record=pins['build_record'],
                                   build_name=build_name or 'p7b2'),
            'tallies': eg_tallies(meshes), 'score_semantics': B.SCORE_SEMANTICS,
            'normalization_basis': ('per source particle of the one batch (the sites sampled '
                                    'from source.h5); the births of that generation only'),
            'budget': {'particles': ns, 'batches': 1, 'histories_total': ns, 'label': label}}
    spec['tally_memory'] = tally_layout(spec)
    _, tl = build_tallies(spec)
    tl.export_to_xml(str(out_dir / 'tallies.xml'))
    spec['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in CE_RUN_INPUTS}
    spec['generated'] = P.now()
    spec['tool'] = _tool_record()
    spec['code_snapshot'] = code_snapshot()
    P.write_atomic(out_dir / EG_SPEC, _dumps(spec))
    return out_dir / EG_SPEC


def eg_run(run_dir, openmc_binary, site, worker_index=None, env_record=None,
           site_config_sha256=None, cap_s=None, prior_wall_s=0.0, project_from=None,
           preflight_wait_s=300.0, node_index=None, job_preflight=None,
           job_preflight_sha256=None, packed=False) -> Path:
    """Item 5 run: the site layer around tools/tfm_b.py run (cwd = the run directory)."""
    run_dir = Path(run_dir).resolve()
    spec = json.loads((run_dir / EG_SPEC).read_text())
    _require(spec.get('kind') == KIND_EG and spec.get('task') == H_TASK,
             f'{run_dir} is not an eg-control run directory')
    P.refuse_existing(run_dir, (EG_RUN,))
    now = {n: P.sha256(run_dir / n) for n in CE_RUN_INPUTS}
    _require(now == spec['inputs_sha256'], f'inputs in {run_dir} differ from the spec')
    _tacc_no_cap(site, cap_s, prior_wall_s, project_from)        # TASK-20261121-03 P1t3
    srec = site_record(site, worker_index, env_record, site_config_sha256, node_index,
                       job_preflight, job_preflight_sha256, packed)
    cap = None
    if cap_s is not None:
        proj = projection_s('eigenvalue', project_from, spec['settings']) \
            if project_from else None
        cap = cap_gate(cap_s, prior_wall_s, proj, project_from, site, packed)

    def post(rec, binary):
        info = json.loads((run_dir / RUN_INFO).read_text())
        sps = sorted(info['statepoints_sha256'])
        attr = statepoint_opt_in(run_dir / sps[0]) if len(sps) == 1 else None
        post_chk = {'recorded': binary_values(info['openmc_binary']),
                    'expected': {k: spec['expected_build'][k] for k in BUILD_KEYS}}
        post_chk['equal'] = post_chk['recorded'] == post_chk['expected']
        rec.update({'post_run_check': post_chk, 'statepoints': sps,
                    'statepoint_sha256': info['statepoints_sha256'].get(sps[0]) if sps else None,
                    'opt_in_attribute': attr,
                    'attribute_matches_flag': opt_in_matches(
                        attr, 'on' if spec['secondary_birth_inheritance'] else 'off'),
                    'wall_time_s': info['wall_time_s']})
        rec['of_record'] = bool(post_chk['equal'] and rec['attribute_matches_flag']
                                and len(sps) == 1)

    _site_run(run_dir, kind=KIND_EG_RUN, record_name=EG_RUN, openmc_binary=openmc_binary,
              expected_build=spec['expected_build'], site=srec, cap=cap,
              preflight_wait_s=preflight_wait_s,
              run_fn=lambda path: B.run(run_dir, path, None), post_fn=post,
              extra={'spec_sha256': P.sha256(run_dir / EG_SPEC)})
    return run_dir / EG_RUN


def _eg_read(sp_path: Path, spec: dict) -> tuple[dict, dict, dict]:
    """Metadata and raw flat sums of an eg-control statepoint (h5py; one realization has no
    standard deviation), each tally's structure checked against the spec by openmc and its
    mean cross-checked (openmc Tally.mean against the h5 sums)."""
    import h5py
    import openmc

    def scalar(f, k):
        if k not in f:
            return None
        v = f[k][()]
        return v.decode() if isinstance(v, bytes) else v.item() if hasattr(v, 'item') else v
    raw, reader = {}, {}
    with h5py.File(sp_path, 'r') as f:
        meta = {k: scalar(f, k) for k in ('seed', 'n_particles', 'n_batches', 'n_inactive',
                                          'n_realizations', 'run_mode', 'energy_mode')}
        meta['k_generation'] = (f['k_generation'][()].tolist() if 'k_generation' in f else None)
        meta['openmc_version'] = ([int(x) for x in f.attrs['openmc_version']]
                                  if 'openmc_version' in f.attrs else None)
        meta['file_version'] = ([int(x) for x in f.attrs['version']]
                                if 'version' in f.attrs else None)
        for name, t in spec['tallies'].items():
            g = f[f'tallies/tally {t["id"]}']
            n = int(g['n_realizations'][()])
            res = g['results'][()]
            mean = res[:, :, 0] / n
            std = (np.sqrt(np.maximum(res[:, :, 1] / n - mean ** 2, 0.0) / (n - 1))
                   if n > 1 else None)
            raw[name] = {s: {'mean': mean[:, j].copy(),
                             'std': None if std is None else std[:, j].copy(), 'n': n}
                         for j, s in enumerate(t['scores'])}
    with openmc.StatePoint(str(sp_path), autolink=False) as sp:
        for name, t in spec['tallies'].items():
            tally = sp.get_tally(id=t['id'])
            B._check_tally(tally, t, spec)
            m = np.asarray(tally.sum, dtype=float)[:, 0, :] / tally.num_realizations
            reader[name] = max(float(np.max(np.abs(m[:, j] - raw[name][s]['mean'])))
                               for j, s in enumerate(t['scores']))
    return meta, raw, reader


def eg_export(run_dir, out_dir) -> Path:
    """Item 5 export: tfm_c_eg_control.npz (nu_fission_mom, prompt_nu_fission_mom on A as
    (moment, dest, born), r1_ on R1, global_ (moment,); _mean, and _std when the run has more
    than one realization) + manifest.json last (the global mean time T = M1/M0, the mapping
    and round-trip checks)."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (EG_NPZ, MANIFEST))
    spec = json.loads((run_dir / EG_SPEC).read_text())
    _require(spec.get('kind') == KIND_EG, f'{run_dir} is not an eg-control run directory')
    run = json.loads((run_dir / EG_RUN).read_text())
    _require(run.get('of_record') is True, f'{run_dir}: run not of record')
    info = json.loads((run_dir / RUN_INFO).read_text())
    now = _run_dir_listing(run_dir, skip=(EG_RUN,))
    _require(now == run['files_sha256'], f'{run_dir}: files differ from the run record')
    sps = sorted(info['statepoints_sha256'])
    _require(len(sps) == 1, f'{run_dir}: {len(sps)} statepoints')
    sp_path = run_dir / sps[0]
    meta, raw, reader = _eg_read(sp_path, spec)
    st = spec['settings']
    _require(meta['seed'] == st['seed'] and meta['n_particles'] == st['particles']
             and meta['n_batches'] == 1 and meta['run_mode'] == 'eigenvalue',
             f'statepoint {meta} differs from the spec')
    _require(info['openmc_binary']['version'] == meta['openmc_version'],
             'run binary version differs from the statepoint')
    arrays, idx = {}, {}
    for name, t in spec['tallies'].items():
        prefix, src, dst = EG_EXPORT[name]
        sizes = {'m': N_MOMENTS}
        if t['mesh'] is not None:
            sizes.update(b=spec['meshes'][t['mesh']]['n_bins'],
                         d=spec['meshes'][t['mesh']]['n_bins'])
        for score in t['scores']:
            stem = f'{prefix}{EG_STEM[score]}'
            idx[(name, score)] = (stem, B.flat_index(src, dst, sizes).ravel())
            arrays[f'{stem}_mean'] = B.flat_to_array(raw[name][score]['mean'], src, dst, sizes)
            if raw[name][score]['std'] is not None:
                arrays[f'{stem}_std'] = B.flat_to_array(raw[name][score]['std'], src, dst,
                                                        sizes)
    for key, m in spec['meshes'].items():
        p = CE_EXPORT_PREFIX[key]
        arrays[f'{p}mesh_dims'] = np.array(m['dims'], dtype=int)
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, False,
                                                            npz_name=EG_NPZ)
    try:
        mapping = {}
        for (name, score), (stem, ii) in idx.items():
            flat = raw[name][score]['mean']
            rebuilt = np.full(flat.shape, np.nan)
            rebuilt[ii] = np.asarray(reread[f'{stem}_mean']).ravel()
            mapping[f'{stem}_mean'] = float(np.max(np.abs(rebuilt - flat)))
        _require(rt['npz_max_abs_diff'] == 0 and not any(v != 0 for v in mapping.values())
                 and max(reader.values()) == 0,
                 f'eg export checks failed: round trip {rt}, mapping {mapping}, reader {reader}')
        g = arrays['global_nu_fission_mom_mean']
        r1 = arrays['r1_nu_fission_mom_mean']
        man = {'artifact_schema_version': 1, 'phase': H_PHASE, 'task': H_TASK,
               'kind': KIND_EG_EXPORT, 'generation_date': P.now(), 'run_dir': str(run_dir),
               'statepoint': str(sp_path), 'statepoint_sha256': P.sha256(sp_path),
               'statepoint_metadata': meta, 'spec_sha256': P.sha256(run_dir / EG_SPEC),
               'run_record_sha256': P.sha256(run_dir / EG_RUN),
               'run_site': run.get('site'), 'run_site_label': run.get('site_label'),
               'fixed_source_run': spec['fixed_source_run'], 'source_file': spec['source_file'],
               'meshes': spec['meshes'], 'mesh_bin_order': FLAT_INDEX,
               'tallies': spec['tallies'], 'openmc_run_binary': info['openmc_binary'],
               'cross_sections': info['cross_sections'],
               'omp_num_threads': info.get('OMP_NUM_THREADS'),
               'expected_build': spec['expected_build'],
               'statepoint_opt_in_attribute': run.get('opt_in_attribute'),
               'layout': {'mesh': '(moment, dest, born) per source particle; prefix "" = A, '
                                  '"r1_" = R1', 'global': '(moment,)'},
               'global_mean_time_s': float(g[1] / g[0]),
               'r1_mesh_sum_mean_time_s': float(r1[1].sum() / r1[0].sum()),
               'global_vs_r1_mesh_sum_M0_rel': float(r1[0].sum() / g[0] - 1.0),
               'n_realizations': int(meta['n_realizations']),
               'std_arrays': 'present only with more than one realization',
               'reader_cross_check_max_abs_diff': reader,
               'kernel_export': {'file': EG_NPZ, 'sha256': digests[EG_NPZ], 'round_trip': rt,
                                 'mapping_check': mapping},
               'tool': _tool_record()}
        text = _dumps(man)
        if run.get('site') == 'necluster':
            text = _ms()._scrub_identity_text(text)[0]
        finalize()
        P.write_atomic(out_dir / MANIFEST, text)
    finally:
        cleanup()
    return out_dir / MANIFEST


# ------------------------------------------------- offset-report (item 6)

def _load_npz(d, keys) -> dict:
    with np.load(Path(d) / _npz_name(d)) as z:
        return {k: np.asarray(z[k], dtype=float) for k in keys}


def _npz_name(d) -> str:
    for n in (B.NPZ, CE_FS_NPZ, EG_NPZ):
        if (Path(d) / n).is_file():
            return n
    raise ValueError(f'{d}: no TFM-B, fixed-source or eg-control npz')


def _eig_matrix(d, eigen_slice: str) -> np.ndarray:
    """R1 production moments (2, dest, born) of an eigenvalue export: the prompt-born slice
    r1_bt_nu_fission_mom_mean[0] or the type-blind r1_nu_fission_mom_mean."""
    key = 'r1_bt_nu_fission_mom_mean' if eigen_slice == 'prompt-born' else 'r1_nu_fission_mom_mean'
    with np.load(Path(d) / B.NPZ) as z:
        _require(key in z.files, f'{d}: no {key} (eigen_slice {eigen_slice})')
        a = np.asarray(z[key], dtype=float)
    return (a[0] if eigen_slice == 'prompt-born' else a)[:2]


def _fs_global(d) -> tuple[float, float, float, float]:
    """(M0, sd0, M1, sd1) of a fixed-source export's global LifetimeMoment tally."""
    z = _load_npz(d, ('global_moments_mean', 'global_moments_std'))
    m, s = z['global_moments_mean'], z['global_moments_std']
    return float(m[0]), float(s[0]), float(m[1]), float(s[1])


def _eg_global(d) -> tuple[float, float]:
    z = _load_npz(d, ('global_nu_fission_mom_mean',))
    m = z['global_nu_fission_mom_mean']
    return float(m[0]), float(m[1])


def offset_decomposition(M_e, M_f, dims) -> dict:
    """The decomposition of latex/h-open-tfm/figures/fixed_source_offset.py (same
    expressions, same order): column mean and weight parts, element mean part with its
    diagonal and off-diagonal parts, by radius and axial layer. M_e (reference) and M_f
    (test) are (2, dest, born) on the R1 flat index."""
    def glob(M):
        return M[1].sum() / M[0].sum()
    c0e, c1e = M_e[0].sum(0), M_e[1].sum(0)
    c0f, c1f = M_f[0].sum(0), M_f[1].sum(0)
    ok = (c0e > 0) & (c0f > 0)
    Te = np.where(ok, c1e / np.where(ok, c0e, 1), 0)
    Tf = np.where(ok, c1f / np.where(ok, c0f, 1), 0)
    we, wf = c0e / c0e[ok].sum(), c0f / c0f[ok].sum()
    glob_e = (we[ok] * Te[ok]).sum()
    glob_f = (wf[ok] * Tf[ok]).sum()
    elem = (we[ok] * (Tf[ok] - Te[ok])).sum()
    weight = ((wf[ok] - we[ok]) * Tf[ok]).sum()
    out = {'global_mean_time_s': {'reference': float(glob(M_e)), 'test': float(glob(M_f))},
           'production_per_source': {'reference': float(M_e[0].sum()),
                                     'test': float(M_f[0].sum())},
           'column_decomposition': {
               'global_reference': float(glob_e), 'global_test': float(glob_f),
               'delta': float(glob_f - glob_e), 'column_mean_part': float(elem),
               'column_weight_part': float(weight), 'column_mean_part_rel': float(elem / glob_e),
               'column_weight_part_rel': float(weight / glob_e), 'n_columns': int(ok.sum())}}
    E0e, E1e, E0f, E1f = M_e[0], M_e[1], M_f[0], M_f[1]
    okE = (E0e > 0) & (E0f > 0)
    TEe = np.where(okE, E1e / np.where(okE, E0e, 1), 0)
    TEf = np.where(okE, E1f / np.where(okE, E0f, 1), 0)
    wE = E0e / E0e[okE].sum()
    out['element_mean_part_rel'] = float((wE[okE] * (TEf[okE] - TEe[okE])).sum() / glob_e)
    out['element_coverage_of_reference_production'] = float(E0e[okE].sum() / E0e.sum())
    diag = np.eye(E0e.shape[0], dtype=bool) & okE
    out['element_mean_part_rel_diag'] = float((wE[diag] * (TEf[diag] - TEe[diag])).sum()
                                               / glob_e)
    out['element_mean_part_rel_offdiag'] = float(
        (wE[okE & ~diag] * (TEf[okE & ~diag] - TEe[okE & ~diag])).sum() / glob_e)
    nx, ny, nz = (int(x) for x in dims)
    b = np.arange(c0e.size)
    ix, iy, iz = b % nx, (b // nx) % ny, b // (nx * ny)
    r = np.hypot(ix - (nx - 1) / 2, iy - (ny - 1) / 2)

    def by(mask):
        m = ok & mask
        return {'reference_weight': float(we[m].sum()),
                'rel_time_diff': float(((we[m] * (Tf[m] - Te[m])).sum() / we[m].sum()) / glob_e)
                if we[m].sum() else None}
    out['by_radius'] = {f'r<{a}': by(r < a) for a in OFFSET_RADII}
    out['by_radius'][f'r>={OFFSET_RADII[-1]}'] = by(r >= OFFSET_RADII[-1])
    out['by_axial_layer'] = {f'iz={k}': by(iz == k) for k in range(nz)}
    outer = ok & (r >= OFFSET_RADII[-1])
    inner = ok & (r < OFFSET_RADII[-1])
    out['outer_ring_contribution_rel'] = float((we[outer] * (Tf[outer] - Te[outer])).sum()
                                               / glob_e)
    out['inner_contribution_rel'] = float((we[inner] * (Tf[inner] - Te[inner])).sum() / glob_e)
    out['radius_definition'] = ('r = hypot(ix - (nx-1)/2, iy - (ny-1)/2) in bin units '
                                '(fixed_source_offset.py: 4.5 on the 10 x 10 x 10 R1)')
    return out


def _t_stat(values) -> dict:
    v = np.asarray(values, dtype=float)
    n = int(v.size)
    mean = float(v.mean()) if n else None
    sd = float(v.std(ddof=1)) if n > 1 else None
    se = sd / math.sqrt(n) if sd is not None else None
    t = (mean / se) if se else None
    judged = n == OFFSET_N_GROUPS
    return {'values': v.tolist(), 'n': n, 'mean': mean, 'sd': sd, 'se': se, 't': t,
            't_crit': OFFSET_T_CRIT if judged else None,
            'significant': (bool(abs(t) >= OFFSET_T_CRIT) if judged and t is not None
                            else None)}


def _mean_se(values) -> dict:
    v = np.asarray(values, dtype=float)
    n = int(v.size)
    sd = float(v.std(ddof=1)) if n > 1 else None
    return {'values': v.tolist(), 'n': n, 'mean': float(v.mean()),
            'sd': sd, 'se': sd / math.sqrt(n) if sd is not None else None}


def offset_reading(O, M, Pst, q_build, d3) -> dict:
    """The preregistered reading of card P4 (R-A..R-D) from the significance of O, M, P."""
    o, m, p = O.get('significant'), (M or {}).get('significant'), (Pst or {}).get('significant')
    if o is None:
        return {'word': None, 'reason': f'O not judged (n = {O.get("n")} groups, the design '
                f'has {OFFSET_N_GROUPS})'}
    if o is False:
        zq = (q_build or {}).get('z')
        zd = (d3 or {}).get('z')
        build = bool((zq is not None and zq > OFFSET_Z) or (zd is not None and zd > OFFSET_Z))
        return {'word': 'R-A', 'O_significant': o, 'M_significant': m, 'P_significant': p,
                'attribution': ('the build (Q-build or D3 departs, z > 2)' if build else
                                'the shared single source population of P7c'),
                'q_build_z': zq, 'd3_z': zd,
                'text': 'O not significant: the offset does not appear with independent sources '
                        'on one build'}
    if m is None or p is None:
        return {'word': None, 'O_significant': o, 'reason': 'O significant, but M or P not '
                'available (eg-control exports missing)'}
    if m and not p:
        return {'word': 'R-B', 'O_significant': o, 'M_significant': m, 'P_significant': p,
                'text': 'O and M significant, P not: run mode (fixed-source vs eigenvalue path) '
                        'for one source; stop for the owner'}
    if p and not m:
        return {'word': 'R-C', 'O_significant': o, 'M_significant': m, 'P_significant': p,
                'text': 'O and P significant, M not: source population; run the FSM arm'}
    return {'word': 'R-D', 'O_significant': o, 'M_significant': m, 'P_significant': p,
            'text': 'any other outcome: not established; stop for the owner before P5 binds '
                    'kernels'}


def _fs_global_time(d) -> tuple[float, float]:
    """(T, se) of a fixed-source kernel export as P7c's eigenvalue_consistency.global: T =
    sum M1 / sum M0 of the kernel matrix, se by uncorrelated propagation (sigma upper)."""
    z = _load_npz(d, ('M_mean', 'M_std'))
    M, Ms = z['M_mean'], z['M_std']
    q = math.sqrt
    return (float(M[1].sum() / M[0].sum()),
            _ratio_sigma(M[1].sum(), q(np.sum(Ms[1] ** 2)), M[0].sum(), q(np.sum(Ms[0] ** 2))))


def _t_stat_crit(values, crit: float, n_judged: int) -> dict:
    """mean, sd (ddof 1), se = sd/sqrt(n), t = mean/se; significant when |t| >= crit, judged
    only for n = n_judged."""
    v = np.asarray(values, dtype=float)
    n = int(v.size)
    mean = float(v.mean()) if n else None
    sd = float(v.std(ddof=1)) if n > 1 else None
    se = sd / math.sqrt(n) if sd is not None else None
    t = (mean / se) if se else None
    judged = n == n_judged
    return {'values': v.tolist(), 'n': n, 'mean': mean, 'sd': sd, 'se': se, 't': t,
            't_crit': crit if judged else None,
            'significant': bool(abs(t) >= crit) if judged and t is not None else None}


def fp_statistics(fp_runs, eig_reference, pin) -> dict:
    """The FP arm of card P4 [CHANGED]: T_FP,k (the global mean time of each FP kernel, P7c's
    definition) relative to T_EIG (the mean over the pooled eigen replicas of the R1 type-blind
    global time); sd_pop^2 = var_k(x_k) - mean_k(se_hist,k^2) floored at 0 (relative to T_EIG);
    z_pop = d_P7c / sqrt(sd_pop^2 + sigma_P7c^2 + se_old^2); t_FP = mean_k(x_k - 1) over its se
    (7 degrees of freedom, |t| >= 2.365)."""
    runs = []
    for d in fp_runs:
        d = pin(d)
        mk = json.loads((d / MANIFEST).read_text()).get('mesh_key')
        _require(mk == 'R1', f'{d}: FP kernel export of mesh {mk!r}, not R1')
        t, se = _fs_global_time(d)
        runs.append({'dir': str(d), 'T_s': t, 'se_hist_s': se})
    eig = []
    for d in eig_reference:
        a = _eig_matrix(pin(d), 'type-blind')
        eig.append(float(a[1].sum() / a[0].sum()))
    _require(eig, 'fp: eig_reference (the pooled eigen replicas) required')
    t_eig = _mean_se(eig)
    T = t_eig['mean']
    x = np.array([r['T_s'] / T for r in runs])
    se_rel = np.array([r['se_hist_s'] / T for r in runs])
    var = float(x.var(ddof=1)) if x.size > 1 else None
    sd_pop2 = max(var - float(np.mean(se_rel ** 2)), 0.0) if var is not None else None
    z_pop = (FP_D_P7C / math.sqrt(sd_pop2 + FP_SIGMA_P7C ** 2 + FP_SE_OLD ** 2)
             if sd_pop2 is not None else None)
    t_fp = _t_stat_crit(x - 1.0, FP_T_CRIT, FP_N_RUNS)
    return {'runs': runs, 'T_EIG': t_eig, 'x': x.tolist(), 'se_hist_rel': se_rel.tolist(),
            'var_x': var, 'sd_pop2': sd_pop2,
            'sd_pop': math.sqrt(sd_pop2) if sd_pop2 is not None else None,
            'z_pop': z_pop, 't_FP': t_fp,
            'constants': {'d_P7c': FP_D_P7C, 'sigma_P7c': FP_SIGMA_P7C, 'se_old': FP_SE_OLD},
            'definition': 'x_k = T_FP,k / T_EIG; sd_pop^2 = var_k(x) (ddof 1) - mean_k((se_k / '
                          'T_EIG)^2), floored at 0; z_pop = d_P7c / sqrt(sd_pop^2 + sigma_P7c^2 + '
                          'se_old^2); t_FP = mean_k(x_k - 1) / (sd_k / sqrt(n)), significant at '
                          f'|t| >= {FP_T_CRIT} (judged for n = {FP_N_RUNS})'}


def offset_word(reading: dict, O: dict, fp: dict | None, fsm: dict | None, q_build, d3) -> dict:
    """The reading word W1-W6 of card P4 [CHANGED] (R-B and R-C judged first): R-B -> W4
    (stop); R-C -> W5 when the FSM arm is not significant, else W6 (stop); R-D -> W6 (stop);
    R-A: W1 (|z_pop| <= 2 and t_FP not significant), else W2 (D3 or Q-build z > 2), else W3;
    2 < |z_pop| <= 3 reported 'partly' beside W2/W3; W1-W3 require B95 <= 0.30 %, else no
    word and a stop for the owner."""
    vals = [v for v in (O or {}).get('values') or []]
    b95 = None
    if len(vals) == OFFSET_N_GROUPS:
        sd = float(np.std(vals, ddof=1))
        b95 = abs(float(np.mean(vals))) + B95_T * sd / math.sqrt(len(vals))
    out = {'B95': b95, 'B95_max': B95_MAX,
           'B95_definition': '|mean_j O_j| + 3.182 sd_j / 2 (4 groups)'}
    word = reading.get('word')
    if word is None:
        return dict(out, word=None, stop=None, reason=f'no R-A..R-D reading: '
                    f'{reading.get("reason")}')
    if word == 'R-B':
        return dict(out, word='W4', stop=True, text='= R-B (stop for the owner)')
    if word == 'R-D':
        return dict(out, word='W6', stop=True, text='= R-D (stop for the owner)')
    if word == 'R-C':
        sig = (fsm or {}).get('significant')
        if sig is None:
            return dict(out, word=None, stop=None, reason='R-C: the FSM arm is not available '
                        '(groups[].fsm)')
        if sig is False:
            return dict(out, word='W5', stop=False, FSM=fsm,
                        text='the final bank is not the in-run birth population (FSM against '
                             'EIG not significant)')
        return dict(out, word='W6', stop=True, FSM=fsm, text='R-C with FSM significant (stop)')
    # R-A
    if fp is None or fp.get('z_pop') is None or fp['t_FP'].get('significant') is None:
        return dict(out, word=None, stop=None, reason='R-A: the FP arm is not available or not '
                    f'judged (fp runs: {len((fp or {}).get("runs") or [])}, need {FP_N_RUNS})')
    zp = fp['z_pop']
    zq, zd = (q_build or {}).get('z'), (d3 or {}).get('z')
    if abs(zp) <= W_Z_POP and fp['t_FP']['significant'] is False:
        cand = 'W1'
        text = 'explained by the sampling of one 5e4-site source'
    elif (zd is not None and zd > OFFSET_Z) or (zq is not None and zq > OFFSET_Z):
        cand, text = 'W2', 'explained by the build'
    else:
        cand, text = 'W3', ('bounded: |O| <= B95; P7c\'s offset is not reproduced and its cause '
                            'not established')
    partly = bool(W_Z_POP < abs(zp) <= W_Z_PARTLY) and cand in ('W2', 'W3')
    rec = dict(out, candidate=cand, z_pop=zp, t_FP=fp['t_FP']['t'], q_build_z=zq, d3_z=zd,
               partly=partly, text=text)
    if b95 is None or not b95 <= B95_MAX:
        return dict(rec, word=None, stop=True, reason=f'B95 {b95} above {B95_MAX} (W1-W3 '
                    'require B95 <= 0.30 %): stop for the owner')
    return dict(rec, word=cand, stop=False)


def offset_report(config, out_dir) -> Path:
    """Item 6: the P4 statistics (O, M, P with t over the groups, D3, Q-build), the
    fixed_source_offset.py decomposition per group (fs vs eig, and eg vs eig, fs vs eg when
    eg-control exports are given) and the reading word R-A..R-D -> offset_report.json.
    config (JSON or YAML): groups [{name, eig: [export dirs], fs: [fixed-source R1 export
    dirs], eg: [eg-control export dirs]}], eigen_slice 'prompt-born' (default) or
    'type-blind', d3 {fs: dir, reference: [dir 701, dir 702]}, q_build {new: [...], old: [...]}."""
    import yaml
    cfg_path = Path(config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text())
    _require(isinstance(cfg, dict) and isinstance(cfg.get('groups'), list) and cfg['groups'],
             f'{cfg_path}: groups (a non-empty list) required')
    unknown = set(cfg) - {'groups', 'eigen_slice', 'd3', 'q_build', 'label', 'fp'}
    _require(not unknown, f'{cfg_path}: unknown keys {sorted(unknown)}')
    eslice = cfg.get('eigen_slice', 'prompt-born')
    _require(eslice in OFFSET_SLICES, f'eigen_slice {eslice!r}: choose {OFFSET_SLICES}')
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, ('offset_report.json',))
    inputs, groups = {}, []

    def pin(d):
        d = Path(d).resolve()
        inputs[str(d)] = {'manifest_sha256': P.sha256(d / MANIFEST),
                          'npz_sha256': P.sha256(d / _npz_name(d))}
        return d
    dims = None
    for g in cfg['groups']:
        _require(isinstance(g, dict) and g.get('eig') and g.get('fs'),
                 f'group {g!r}: eig and fs export lists required')
        eig = [pin(d) for d in g['eig']]
        fs = [pin(d) for d in g['fs']]
        eg = [pin(d) for d in g.get('eg') or []]
        mats = [_eig_matrix(d, eslice) for d in eig]
        for d in fs:
            mk = json.loads((d / MANIFEST).read_text()).get('mesh_key')
            _require(mk == 'R1', f'{d}: fixed-source export of mesh {mk!r}, not R1')
        fsm = [_load_npz(d, ('M_mean',))['M_mean'][:2] for d in fs]
        m_dims = json.loads((eig[0] / MANIFEST).read_text())['meshes']['R1']['dims']
        dims = dims or m_dims
        _require(list(m_dims) == list(dims), 'R1 dims differ between groups')
        T_eig = float(sum(a[1].sum() for a in mats) / sum(a[0].sum() for a in mats))
        fg = [_fs_global(d) for d in fs]
        T_fs = float(sum(x[2] for x in fg) / sum(x[0] for x in fg))
        rec = {'name': g.get('name'), 'eig': [str(d) for d in eig], 'fs': [str(d) for d in fs],
               'eg': [str(d) for d in eg], 'T_EIG_s': T_eig, 'T_FS_s': T_fs,
               'T_EIG_replicas_s': [float(a[1].sum() / a[0].sum()) for a in mats],
               'T_FS_runs_s': [x[2] / x[0] for x in fg]}
        M_e = np.mean(mats, axis=0)
        M_f = np.mean(fsm, axis=0)
        dec = {'fs_vs_eig': offset_decomposition(M_e, M_f, dims)}
        if eg:
            egg = [_eg_global(d) for d in eg]
            rec['T_EG_s'] = float(sum(x[1] for x in egg) / sum(x[0] for x in egg))
            egm = [_load_npz(d, ('r1_nu_fission_mom_mean',))['r1_nu_fission_mom_mean'][:2]
                   for d in eg]
            M_g = np.mean(egm, axis=0)
            dec['eg_vs_eig'] = offset_decomposition(M_e, M_g, dims)
            dec['fs_vs_eg'] = offset_decomposition(M_g, M_f, dims)
        rec['decomposition'] = dec
        if g.get('fsm'):            # TASK-20261121-03 P1d: the conditional FSM arm (R-C)
            fsm = [pin(d) for d in g['fsm']]
            fmg = [_fs_global(d) for d in fsm]
            rec['fsm'] = [str(d) for d in fsm]
            rec['T_FSM_s'] = float(sum(x[2] for x in fmg) / sum(x[0] for x in fmg))
        groups.append(rec)
    have_eg = all('T_EG_s' in g for g in groups)
    O = _t_stat([g['T_FS_s'] / g['T_EIG_s'] - 1 for g in groups])
    M = _t_stat([g['T_FS_s'] / g['T_EG_s'] - 1 for g in groups]) if have_eg else None
    Pst = _t_stat([g['T_EG_s'] / g['T_EIG_s'] - 1 for g in groups]) if have_eg else None
    d3 = None
    if cfg.get('d3'):
        dd = cfg['d3']
        _require(isinstance(dd, dict) and dd.get('fs') and len(dd.get('reference') or []) == 2,
                 'd3: {fs: dir, reference: [dir 701, dir 702]}')
        vals = []
        for d in [dd['fs'], *dd['reference']]:
            d = pin(d)
            m0, s0, m1, s1 = _fs_global(d)
            vals.append({'dir': str(d), 'T_s': m1 / m0, 'se_s': _ratio_sigma(m1, s1, m0, s0)})
        new, r1, r2 = vals
        ref_t = (r1['T_s'] + r2['T_s']) / 2
        ref_se = math.sqrt(r1['se_s'] ** 2 + r2['se_s'] ** 2) / 2
        z = abs(new['T_s'] - ref_t) / math.sqrt(new['se_s'] ** 2 + ref_se ** 2)
        d3 = {'D3': new, 'reference_runs': [r1, r2], 'reference_mean_s': ref_t,
              'reference_se_s': ref_se, 'z': z, 'reproduces': bool(z <= OFFSET_Z),
              'z_vs_each': [abs(new['T_s'] - r['T_s']) / math.sqrt(new['se_s'] ** 2
                                                                   + r['se_s'] ** 2)
                            for r in (r1, r2)],
              'definition': 'T = global M1/M0 of the fixed-source global LifetimeMoment tally; '
                            'se by uncorrelated propagation; reference = the mean of 701 and '
                            '702, se = sqrt(se701^2 + se702^2)/2; reproduces when z <= 2'}
    q = None
    if cfg.get('q_build'):
        qq = cfg['q_build']
        _require(isinstance(qq, dict) and qq.get('new') and qq.get('old'),
                 'q_build: {new: [...], old: [...]}')

        def tglob(d):
            a = _eig_matrix(pin(d), 'type-blind')
            return float(a[1].sum() / a[0].sum())
        a_new = _mean_se([tglob(d) for d in qq['new']])
        a_old = _mean_se([tglob(d) for d in qq['old']])
        z = abs(a_new['mean'] - a_old['mean']) / math.sqrt(a_new['se'] ** 2 + a_old['se'] ** 2)
        q = {'new': a_new, 'old': a_old, 'z': z, 'consistent': bool(z <= 2.0),
             'stop': bool(z > 3.0),
             'definition': 'per replica the R1 type-blind global mean fission-to-fission time '
                           'sum M1 / sum M0; se = sd(ddof 1)/sqrt(n); z as card P3 R-3'}
    tfs = _mean_se([g['T_FS_s'] for g in groups]) if len(groups) > 1 else None
    reading = offset_reading(O, M, Pst, q, d3)
    if reading.get('word') == 'R-A' and tfs is not None:
        reading['fs_sampling_sd_s'] = tfs['sd']
        reading['fs_sampling_sd_rel'] = tfs['sd'] / tfs['mean'] if tfs['sd'] else None
    p1d = bool(cfg.get('fp')) or any(g.get('fsm') for g in cfg['groups'])
    if p1d:             # TASK-20261121-03 P1d: opt-in keys only
        fp = None
        if cfg.get('fp'):
            ff = cfg['fp']
            _require(isinstance(ff, dict) and ff.get('runs') and ff.get('eig_reference')
                     and set(ff) <= {'runs', 'eig_reference'},
                     'fp: {runs: [FP kernel R1 exports], eig_reference: [pooled eigen exports]}')
            fp = fp_statistics(ff['runs'], ff['eig_reference'], pin)
        have_fsm = all('T_FSM_s' in g for g in groups)
        fsm = (_t_stat([g['T_FSM_s'] / g['T_EIG_s'] - 1 for g in groups]) if have_fsm
               else None)
        word = offset_word(reading, O, fp, fsm, q, d3)
    rep = {'artifact_schema_version': 1, 'phase': H_PHASE, 'task': H_TASK, 'kind': KIND_OFFSET,
           'generated': P.now(), 'config': {'path': str(cfg_path), 'sha256': P.sha256(cfg_path),
                                            'content': cfg},
           'eigen_slice': eslice, 'groups': groups, 'statistics': {
               'O': O, 'M': M, 'P': Pst,
               'definitions': {
                   'T_EIG': 'ratio of sums over the group replicas of the R1 '
                            f'{eslice} production moments (sum M1 / sum M0)',
                   'T_FS, T_EG': 'global LifetimeMoment tally M1/M0 (ratio of sums over the '
                                 'listed exports)',
                   'O': 'mean_j (T_FS,j/T_EIG,j - 1)', 'M': 'mean_j (T_FS,j/T_EG,j - 1)',
                   'P': 'mean_j (T_EG,j/T_EIG,j - 1)',
                   't': 'mean/(sd_j/sqrt(n)), sd ddof 1; significant when |t| >= 3.18 '
                        '(two-sided 5 %, 3 degrees of freedom), judged for n = 4 groups only'}},
           'fs_between_groups': tfs, 'D3': d3, 'Q_build': q, 'reading': reading,
           'inputs_sha256': inputs, 'tool': _tool_record()}
    if p1d:
        rep.update(FP=fp, FSM=fsm, word=word, phase_p1d=H_PHASE_P1D)
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / 'offset_report.json', _dumps(rep))
    return out_dir / 'offset_report.json'


# ------------------------------------------------- mg-reference (TASK-20261121-03 P1d item 6)

MG_REF_JSON = 'mg_reference.json'
MG_REF_MESHES = ('X20', 'X50')
MG_REF_TERMS = {          # the V8 decomposition terms from their components (tools/tfm_c.py _v8)
    'transport_minus_diffusion': ('continuous_transport', 'continuous_diffusion'),
    'tfm_mesh_term': ('series_exact', 'continuous_transport'),
    'kernel_form': ('series_two_moment', 'series_exact'),
    'fv_dx2_term': ('continuous_diffusion', 'fv')}
MG_REF_RTOL = 1e-12       # card P1d D-5
MG_REF_BAND_RULE = ('decade band a: 10^a <= omega < 10^(a+1), a = floor(log10(omega) + 1e-9); '
                    'the last grid point (1e4 rad/s) closes the last band')


def _mg_bands(w: np.ndarray) -> dict:
    a = np.floor(np.log10(w) + 1e-9).astype(int)
    a[-1] = min(a[-1], a[:-1].max()) if w.size > 1 else a[-1]
    out = {}
    for d in sorted(set(a.tolist())):
        idx = np.flatnonzero(a == d)
        out[f'1e{d:+d}..1e{d + 1:+d}'] = idx
    return out


def _mg_compare(k, se, x, bands: dict) -> dict:
    """max |K - X| / max |X| (band and whole grid), max |K - X| / se, and |K - X| / se at the
    largest difference, per decade band and over the grid."""
    d = np.abs(k - x)
    whole = float(np.abs(x).max())

    def one(idx):
        dd, xx, ss = d[idx], np.abs(x[idx]), se[idx]
        i = np.unravel_index(int(np.argmax(dd)), dd.shape)
        return {'max_abs_diff': float(dd.max()),
                'rel_to_band_absmax': float(dd.max() / xx.max()) if xx.max() > 0 else None,
                'rel_to_grid_absmax': float(dd.max() / whole) if whole > 0 else None,
                'max_over_se': float((dd / ss).max()),
                'over_se_at_max_diff': float(dd[i] / ss[i]),
                'n_points': int(dd.size)}
    rec = {name: one(idx) for name, idx in bands.items()}
    rec['all'] = one(np.arange(k.shape[0]))
    return rec


def mg_reference(gates_dir, campaign_dir, out_dir) -> Path:
    """mg-reference (card P1d item 6, phase P4r): from a V8 mg-gates record (gates.json and
    gates_arrays.npz, pinned by its manifest) and its campaign (campaign.json, pinned by the
    manifest's inputs): per V8 mesh (X20, X50) and decade band the TFM kernel K_MC (replica
    mean of v8_<mesh>_K, msrnoise.tfm field_stats; se the complex-modulus sd / sqrt(R)) against
    the exact continuous transport response X_T and the diffusion response X_D: max |K_MC -
    X| / max |X| and max |K_MC - X| / se; and the decomposition terms recomputed from their
    components against the record's decomposition_max_abs (D-5: within 1e-12 relative) ->
    mg_reference.json. Exit 0 written, 2 invalid."""
    from msrnoise.tfm import uncertainty as U
    gates_dir, campaign_dir, out_dir = (Path(gates_dir).resolve(), Path(campaign_dir).resolve(),
                                        Path(out_dir))
    P.refuse_existing(out_dir, (MG_REF_JSON,))
    man = json.loads((gates_dir / MANIFEST).read_text())
    _require(man.get('phase') == GATES_PHASE and man.get('campaign') == 'V8',
             f'{gates_dir}: not a V8 mg-gates record (phase {man.get("phase")!r}, campaign '
             f'{man.get("campaign")!r})')
    for n in (GATES_JSON, GATES_NPZ):
        got = P.sha256(gates_dir / n)
        _require(got == (man.get('outputs') or {}).get(n),
                 f'{gates_dir / n}: sha256 {got} is not the manifest\'s')
    camp = campaign_dir / CAMPAIGN
    want = ((man.get('inputs') or {}).get('campaign') or {}).get('sha256')
    _require(camp.is_file() and P.sha256(camp) == want,
             f'{camp}: not the campaign of {gates_dir} (manifest inputs.campaign sha256 {want})')
    gates = json.loads((gates_dir / GATES_JSON).read_text())
    _require(gates.get('campaign') == 'V8' and list(gates.get('axes') or []) ==
             ['omega', 'detector', 'mode'], f'{gates_dir}: V8 gates with axes (omega, detector, '
             'mode) required')
    w = np.asarray(gates['omega_rad_per_s'], dtype=float)
    bands = _mg_bands(w)
    out_meshes, d5 = {}, {}
    with np.load(gates_dir / GATES_NPZ) as z:
        for mk in MG_REF_MESHES:
            p = f'v8_{mk}_'
            fs = U.field_stats(z[f'{p}K'])
            xt, xd = z[f'{p}continuous_transport'], z[f'{p}continuous_diffusion']
            _require(fs.mean.shape == xt.shape == xd.shape and xt.shape[0] == w.size,
                     f'{mk}: array shapes {fs.mean.shape}, {xt.shape}, {xd.shape}')
            rec = {'replicas': int(fs.R),
                   'stored_mean_max_abs_diff': float(np.abs(fs.mean - z[f'{p}unc_K_mean']).max()),
                   'stored_se_max_abs_diff': float(np.abs(fs.se - z[f'{p}unc_K_se']).max()),
                   'vs_continuous_transport': _mg_compare(fs.mean, fs.se, xt, bands),
                   'vs_continuous_diffusion': _mg_compare(fs.mean, fs.se, xd, bands),
                   'decomposition_max_abs_record':
                       gates['reports'][mk]['decomposition_max_abs'],
                   'decomposition_max_over_se_record':
                       gates['reports'][mk]['decomposition_max_over_se']}
            terms, rel, stored = {}, {}, {}
            for t, (a, b) in MG_REF_TERMS.items():
                x = z[f'{p}{a}'] - z[f'{p}{b}']
                terms[t] = float(np.abs(x).max())
                ref = float(rec['decomposition_max_abs_record'][t])
                rel[t] = abs(terms[t] - ref) / abs(ref)
                stored[t] = float(np.abs(x - z[f'{p}{t}']).max())
            rec['decomposition_max_abs_recomputed'] = terms
            rec['decomposition_rel_diff'] = rel
            rec['decomposition_term_arrays_max_abs_diff'] = stored
            rec['decomposition_max_over_se_recomputed'] = {
                t: float((np.abs(z[f'{p}{a}'] - z[f'{p}{b}']) / fs.se).max())
                for t, (a, b) in MG_REF_TERMS.items()}
            d5[mk] = max(rel.values())
            out_meshes[mk] = rec
    rep = {'artifact_schema_version': 1, 'phase': H_PHASE_P1D, 'task': H_TASK,
           'kind': 'mg reference (P1d mg-reference)', 'generated': P.now(),
           'gates_dir': str(gates_dir), 'campaign_dir': str(campaign_dir),
           'inputs_sha256': {'gates.json': man['outputs'][GATES_JSON],
                             'gates_arrays.npz': man['outputs'][GATES_NPZ],
                             'gates_manifest.json': P.sha256(gates_dir / MANIFEST),
                             'campaign.json': want},
           'omega_rad_per_s': w.tolist(), 'bands': {k: [float(w[v[0]]), float(w[v[-1]])]
                                                    for k, v in bands.items()},
           'band_rule': MG_REF_BAND_RULE, 'meshes': out_meshes,
           'D5': {'max_rel_diff_by_mesh': d5, 'max_rel_diff': max(d5.values()),
                  'rtol': MG_REF_RTOL, 'pass': bool(max(d5.values()) <= MG_REF_RTOL),
                  'definition': 'decomposition_max_abs recomputed from the stored components '
                                '(X_T - X_D, series_exact - X_T, series_two_moment - '
                                'series_exact, X_D - FV) against the record, |a - b| / |b|'},
           'definitions': {
               'K_MC': 'replica mean of v8_<mesh>_K (msrnoise.tfm.uncertainty.field_stats); se '
                       '= sqrt(sum |K_r - mean|^2 / (R - 1)) / sqrt(R)',
               'X_T': 'v8_<mesh>_continuous_transport (SlabSeriesTFM.continuous_response, '
                      'transport model)',
               'X_D': 'v8_<mesh>_continuous_diffusion (diffusion model)',
               'rel_to_band_absmax': 'max over the band of |K_MC - X| / max over the band of |X|',
               'rel_to_grid_absmax': 'the same over max |X| of the whole grid'},
           'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / MG_REF_JSON, _dumps(rep))
    return out_dir / MG_REF_JSON


def _site_args(sp, required: bool) -> None:
    """The site layer options (tools/tfm_msre.py P3a; TASK-20261121-03 P1a)."""
    sp.add_argument('--site', choices=('tnas', 'necluster', TACC_SITE), required=required,
                    default=None, help='run site: tnas (P7c1 preflight) or necluster (with '
                    '--worker-index, --env-record; class c01, load <= 32.0, no openmc process); '
                    'tacc (TASK-20261121-03 P1t3: inside a tacc_node_runner.py chunk, with '
                    '--node-index, --env-record, --site-config-sha256, --job-preflight and '
                    '--job-preflight-sha256; class tacc-bergamo, the job preflight with the '
                    'empty-node check instead of polls, no cap gate)')
    sp.add_argument('--worker-index', type=int, default=None)
    sp.add_argument('--node-index', type=int, default=None, help='--site tacc: the node index K '
                    '(records say "tacc node K")')
    sp.add_argument('--env-record', default=None, help="the worker's env probe of this attempt "
                    '(measured on this host; --site tacc: necluster_env_probe.py --site tacc on '
                    'this node class)')
    sp.add_argument('--site-config-sha256', default=None, help='required with --site tacc')
    sp.add_argument('--job-preflight', default=None, help="--site tacc: the chunk's preflight.json "
                    "(the runner's {job_preflight}; run with --empty-node)")
    sp.add_argument('--job-preflight-sha256', default=None, help="--site tacc: its sha256 (the "
                    "runner's {job_preflight_sha256})")
    sp.add_argument('--cap-s', type=float, default=None, help='cap gate: refuse (exit 3) when '
                    '--prior-wall-s plus the projection exceeds it')
    sp.add_argument('--prior-wall-s', type=float, default=None,
                    help='with --site (default 0.0)')
    sp.add_argument('--project-from', default=None, help='an earlier run directory whose rates '
                    'give the projection')
    sp.add_argument('--preflight-wait-s', type=float, default=None,
                    help='with --site (default 300.0)')
    sp.add_argument('--packed', action='store_true', default=False,
                    help='necluster only (TASK-20261124-01 P1, owner 2026-11-24 "Pack 2 runs per '
                    'worker"; opt-in): run in a packed gateway job (ssh_client submit --slots 2 '
                    '--budget 12 --eligible-indices K); needs NOISEDT_GW_SLOT 0 or 1 and the gateway '
                    "job's meta.json naming --worker-index (else exit 2); preflight load <= 44.0 and 1 "
                    'other openmc process, cap-gate projection x 1.25; the site record adds slot, '
                    'packed and openmc_processes_at_start; 12 threads as always')


def _site_kw(args) -> dict:
    kw = {k: getattr(args, k) for k in ('site', 'worker_index', 'env_record',
                                        'site_config_sha256', 'cap_s', 'prior_wall_s',
                                        'project_from', 'preflight_wait_s', 'node_index',
                                        'job_preflight', 'job_preflight_sha256')}
    # REV-2dc6870-01: unset on the command line (None, so a value without --site is seen and
    # refused); the site path applies the defaults
    for k, default in SITE_ARG_DEFAULTS.items():
        if kw[k] is None:
            kw[k] = default
    if getattr(args, 'packed', False):      # TASK-20261124-01 P1 (opt-in)
        kw['packed'] = True
    return kw


#: the site options' defaults, applied by _site_kw (their argparse defaults are None)
SITE_ARG_DEFAULTS = {'prior_wall_s': 0.0, 'preflight_wait_s': 300.0}
#: every site option that needs --site (REV-2dc6870-01: prior_wall_s, preflight_wait_s added)
SITE_ONLY_ARGS = ('worker_index', 'env_record', 'site_config_sha256', 'cap_s', 'prior_wall_s',
                  'project_from', 'preflight_wait_s', 'node_index', 'job_preflight',
                  'job_preflight_sha256')


def _site_args_unset(args) -> bool:
    return all(getattr(args, k, None) is None for k in SITE_ONLY_ARGS) \
        and not getattr(args, 'packed', False)


def _site_message(text: str, args) -> str:
    """A necluster command's printed error line without the host name and account
    (tools/tfm_msre.py P3a rule); any other command's line unchanged."""
    if getattr(args, 'site', None) != 'necluster':
        return text
    try:
        MS = _ms()
        real = platform.node()
        wi = getattr(args, 'worker_index', None)
        label = f'necluster worker {wi}' if isinstance(wi, int) and wi >= 0 else 'necluster worker'
        if real:
            text = re.sub(r'(?<![A-Za-z0-9])' + re.escape(real) + r'(?![A-Za-z0-9])',
                          lambda _m: label, text)
        return MS._scrub_identity_text(text)[0]
    except Exception:      # noqa: BLE001  (the message never changes the exit)
        return text


# ========================= TASK-20261207-02 E4b: injection sources, exports and assembly
# Card E4 items 3, 4 and R-3 to R-7 (opt-in; every path above is unchanged without them).
#   inject-spec        an E4a i3 eigen export (TRIGA TFM-B P3 on R1, MSRE TFM-MSRE P2 on C2) ->
#                      inject_spec.json: per energy group (0 the highest) the source terms, one
#                      per (bin, absorber material) with a positive weighted rate w_m r_(m,d,g)
#                      (R-3), their shares, the per-bin rates and shares, and the whole-absorber
#                      50-bin spectrum (probabilities = rate shares summed over bins and
#                      materials, w_m = PHI_32 on MSRE material 32)
#   fixed-source generate --inject i3 --inject-group g --inject-spec FILE=SHA256 (TRIGA; MSRE:
#                      tools/tfm_msre.py inject generate): one IndependentSource per term (a box
#                      over the R1 bin, or the C2 ring-layer cylinder, with the material
#                      constraint, strength = the share), energy Tabular (histogram) over the
#                      group's 50 bins, isotropic, t = 0; create_fission_neutrons false,
#                      source_rejection_fraction 1e-5, birth inheritance on (required); the R-4
#                      tallies; the seed by R-7 (anything else refused)
#   fixed-source export (an inject run) -> tfm_c_ce_injection.npz + manifest.json (both
#                      reactors' layout; tools/tfm_msre.py inject export writes the same)
#   inject-assemble    per paper-H seed and pooled over seeds: the InjectionColumns arrays in
#                      E3's npz layout (P = tally / share per site), --groups i2 merges the
#                      upper two i3 groups by rate (merge_i2, the one merge function of R-5)
E4B_TASK, E4B_PHASE = 'TASK-20261207-02', 'TFM-C E4b'
KIND_INJECT_SPEC = 'ce injection spec'
KIND_CE_INJ = 'ce injection export'
KIND_CE_INJ_COLUMNS = 'ce injection columns'
KIND_CE_INJ_ASSEMBLY = 'ce injection assembly'
INJECT_SPEC_JSON = 'inject_spec.json'
CE_INJ_NPZ = 'tfm_c_ce_injection.npz'
CE_INJ_COLUMNS_NPZ = 'tfm_c_ce_injection_columns.npz'
INJECT_SET = 'i3'
INJECT_GROUP_SETS = ('i3', 'i2')
INJECT_SEED_BASE = {'TRIGA': 74000, 'MSRE': 75000}     # R-7 (part 0, no rerun, s <= 99)
INJECT_SEED_PER_PAPER_SEED = 10                        # R-7: + 10 s
# R-7 as fixed by the owner 2026-12-10 ("Fix R-7 now"): the original rule (+ 100 i for part i,
# + 500 for a rerun) gave seed s >= 11 part 0 the stream of seed s - 10 part 1. Part 0 of a first
# run with s <= 99 keeps base + 10 s + g (TRIGA 74010..74999, MSRE 75010..75999: seeds 1-10 of
# the E4a/E4b smokes unchanged); every other (s, part, rerun) takes the disjoint extended range
# 10^9 + r 10^8 + rerun 10^7 + part 10^5 + 10 s + g (r = 0 TRIGA, 1 MSRE; part < 100,
# s < 10^4), injective in (reactor, s, g, part, rerun).
INJECT_SEED_EXT_BASE = 10 ** 9
INJECT_SEED_EXT_REACTOR = {'TRIGA': 0, 'MSRE': 1}
INJECT_SEED_EXT_REACTOR_STEP = 10 ** 8
INJECT_SEED_EXT_RERUN_STEP = 10 ** 7
INJECT_PART_STEP = 10 ** 5                             # R-7 extended: + 10^5 i (split part i)
INJECT_PART_MAX = 99
INJECT_PAPER_SEED_SHORT_MAX = 99                       # base + 10 s + g only for s <= 99
INJECT_PAPER_SEED_MAX = 9999
INJECT_SRF = 1e-5                                      # item 3 (source_rejection_fraction)
INJECT_REJECTION = 'resample'
INJECT_STRENGTH_SUM_RTOL = 1e-13                       # E4-B1
INJECT_SHARE_RTOL = 1e-14                              # E4-B1
INJECT_SPECTRUM_SUM_RTOL = 1e-14                       # E4-B1
INJECT_IDENTITY_RTOL = 1e-12                           # export identities (a), (b) (as DC2, E3)
INJECT_IDENTITY_C_RTOL = 1e-6                          # identity (c), owner 2026-12-10 ("Record,
#   judge at 1e-6"; original 1e-12): OpenMC's nu-fission uses the tabulated nu sigma_f, prompt and
#   delayed the yields at the collision energy, so (c) holds to interpolation level only
INJECT_THIN_COUNT = 100.0                              # R-6
INJECT_THIN_SHARE_MAX = 1e-2                           # R-6 (V-I3, a stop for the owner)
INJECT_PRODUCERS = {('TFM-B P3', 'eigenvalue export'): 'TRIGA',
                    ('TFM-MSRE P2', 'ce eigenvalue export'): 'MSRE'}
INJECT_MESH = {'TRIGA': 'R1', 'MSRE': 'C2'}
INJECT_EXPORT_NPZ = {'TRIGA': 'tfm_b_matrices.npz', 'MSRE': 'tfm_msre_matrices.npz'}
INJECT_DECK_KEY = {'TRIGA': 'triga-v0', 'MSRE': 'msre-c3'}
INJECT_FAMILIES = 6
# R-4 (the delayed-columns set on R1 or C2, collision estimator): suffix -> (TRIGA id, MSRE id,
# filters, scores); TRIGA's R1 filter ids are TFM-B's (11, 12), MSRE's C2 ones (11, 12)
INJECT_CE_TALLIES = {
    'inj_mom': (43, 113, ('MeshBorn', 'Mesh', 'LifetimeMoment'),
                ('nu-fission', 'prompt-nu-fission', 'absorption')),
    'inj_del_mom': (44, 114, ('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment'),
                    ('delayed-nu-fission',)),
    'inj_col': (45, 115, ('MeshBorn',), ('nu-fission',)),
    'inj_glob': (37, 20, (), ('nu-fission',)),
    'inj_nxn': (36, 21, (), ('(n,2n)', '(n,3n)', '(n,4n)'))}
INJECT_CE_EXPORT = {
    'inj_mom': ({'nu-fission': 'inj_nu_fission_mom',
                 'prompt-nu-fission': 'inj_prompt_nu_fission_mom',
                 'absorption': 'inj_absorption_mom'}, ('b', 'd', 'm'), ('m', 'd', 'b')),
    'inj_del_mom': ({'delayed-nu-fission': 'inj_delayed_nu_fission_mom'}, ('b', 'd', 'f', 'm'),
                    ('m', 'd', 'b', 'f')),
    'inj_col': ({'nu-fission': 'inj_column_nu_fission'}, ('b',), ('b',)),
    'inj_glob': ({'nu-fission': 'inj_nu_fission_global'}, (), ()),
    'inj_nxn': ({'(n,2n)': 'inj_n2n', '(n,3n)': 'inj_n3n', '(n,4n)': 'inj_n4n'}, (), ())}
INJECT_CE_NORMALIZATION = (
    'per source neutron of the injection run of group g, joint over the birth bin: M[d, b] = '
    'share_b G[d, b], share_b the bin\'s share of the source strength (the sum of its terms\' '
    'strengths, = its share of the group-g absorber rate); the injection column of site (b, g) '
    'is M[:, b] / share_b (card E4 R-3)')
INJECT_CE_LAYOUT = dict(
    INJ_COLUMNS_LAYOUT,
    sites='(j, 2): (bin, group), j = group n_bins + bin (group-major; group 0 the highest '
          'energy); every bin of the mesh, a site without source has zero columns',
    site_share='(j,): the share of site j in its group\'s source strength (per seed), or the '
               'pooled rate over the pooled group rate (pooled)',
    site_rates='(j,): the weighted absorber rate w_m r of site j, per unit B-10 density per '
               'source neutron of the eigen run (summed over materials; pooled: the mean over '
               'seeds)',
    site_histories='(j,): expected source histories at site j, H_g share_j (summed over parts; '
                   'pooled: over seeds)',
    group_histories='(G,): histories of the group runs (summed over parts and seeds)',
    rate_total_all_groups='(): sum of site_rates (the total P-glob absorber rate)',
    **{'*_std': 'standard error of the column (tally std / share; parts and seeds pooled in '
                'quadrature with the pooling weights)'})
for _k in ('*_batch', 'source_fraction'):
    INJECT_CE_LAYOUT.pop(_k, None)
del _k


def inject_seed(reactor: str, paper_seed: int, group: int, part: int = 0,
                rerun: bool = False) -> int:
    """R-7: the injection sub-run seed of paper-H seed s and group g (part i, rerun)."""
    _require(reactor in INJECT_SEED_BASE, f'reactor {reactor!r}: one of {sorted(INJECT_SEED_BASE)}')
    for v, what in ((paper_seed, 'paper-H seed'), (group, 'group'), (part, 'part')):
        _require(isinstance(v, int) and not isinstance(v, bool) and v >= 0,
                 f'{what} {v!r}: a non-negative integer')
    _require(1 <= paper_seed <= INJECT_PAPER_SEED_MAX,
             f'paper-H seed {paper_seed}: 1..{INJECT_PAPER_SEED_MAX}')
    _require(group <= 9, f'group {group}: 0..9')
    _require(part <= INJECT_PART_MAX, f'part {part}: 0..{INJECT_PART_MAX}')
    if part == 0 and not rerun and paper_seed <= INJECT_PAPER_SEED_SHORT_MAX:
        return INJECT_SEED_BASE[reactor] + INJECT_SEED_PER_PAPER_SEED * paper_seed + group
    return (INJECT_SEED_EXT_BASE + INJECT_SEED_EXT_REACTOR_STEP * INJECT_SEED_EXT_REACTOR[reactor]
            + INJECT_SEED_EXT_RERUN_STEP * int(bool(rerun)) + INJECT_PART_STEP * part
            + INJECT_SEED_PER_PAPER_SEED * paper_seed + group)


def _inject_open_eigen(d) -> dict:
    """An E4a i3 eigen export: its manifest, the npz checked against it, the injection arrays."""
    d = Path(d)
    man = json.loads((d / MANIFEST).read_text())
    reactor = INJECT_PRODUCERS.get((man.get('phase'), man.get('kind')))
    _require(reactor is not None, f'{d}: producer {(man.get("phase"), man.get("kind"))} is not an '
             f'eigen export of {sorted(INJECT_PRODUCERS)}')
    _require((man.get('inject_tallies') or {}).get('set') == INJECT_SET,
             f'{d}: no {INJECT_SET} injection tallies (E4a --inject-tallies i3)')
    name = INJECT_EXPORT_NPZ[reactor]
    sha = P.sha256(d / name)
    _require(sha == (man.get('artifacts_sha256') or {}).get(name),
             f'{d / name} differs from its manifest')
    keys = ('inj_rate_mean', 'inj_rate_std', 'inj_spec_mean', 'inj_edges_eV',
            'inj_spectrum_edges_eV', 'inj_material_ids', 'inj_material_weights')
    with np.load(d / name) as z:
        arr = {k: np.asarray(z[k]) for k in keys if k in z.files}
    _require(set(arr) == set(keys), f'{d / name}: missing {sorted(set(keys) - set(arr))}')
    return {'dir': d, 'reactor': reactor, 'manifest': man, 'npz': name, 'npz_sha256': sha,
            'manifest_sha256': P.sha256(d / MANIFEST), 'arrays': arr}


def inject_spec(export, out_dir) -> Path:
    """inject_spec.json of one E4a i3 eigen export (module comment above). Refuses an export
    without the i3 tallies, a changed npz, edges other than i3 and its 50-bin lethargy edges,
    and absorber materials or weights other than card F35's."""
    import tfm_b_p3 as B3
    given = export
    e = _inject_open_eigen(Path(export).resolve())
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (INJECT_SPEC_JSON,))
    reactor, man, a = e['reactor'], e['manifest'], e['arrays']
    edges = np.asarray(B3.INJECT_EDGES[INJECT_SET], dtype=float)
    sedges = B3.spectrum_edges(edges)
    _require(np.array_equal(a['inj_edges_eV'], edges), f'{given}: group edges '
             f'{a["inj_edges_eV"].tolist()} are not {INJECT_SET} {edges.tolist()}')
    _require(np.array_equal(a['inj_spectrum_edges_eV'], sedges), f'{given}: spectrum edges are '
             'not the 50 equal-lethargy bins per group')
    absorbers = inject_absorbers(INJECT_DECK_KEY[reactor])
    mats = [int(x) for x in a['inj_material_ids']]
    wts = [float(x) for x in a['inj_material_weights']]
    _require(dict(zip(mats, wts)) == absorbers and len(mats) == len(absorbers),
             f'{given}: absorber materials {dict(zip(mats, wts))} are not {absorbers}')
    mkey = INJECT_MESH[reactor]
    mesh = dict(man['meshes'][mkey])
    n = int(mesh['n_bins'])
    G = edges.size - 1
    nbins = B3.INJECT_SPECTRUM_BINS
    rate = np.asarray(a['inj_rate_mean'], dtype=float)           # (c, d, g low -> high)
    spec = np.asarray(a['inj_spec_mean'], dtype=float)           # (c, d, e low -> high)
    _require(rate.shape == (len(mats), n, G) and spec.shape == (len(mats), n, G * nbins),
             f'{given}: injection arrays {rate.shape}, {spec.shape} do not match {len(mats)} '
             f'materials, {n} bins, {G} groups')
    _require(np.all(np.isfinite(rate)) and np.all(rate >= 0) and np.all(np.isfinite(spec))
             and np.all(spec >= 0), f'{given}: injection rates must be finite and >= 0')
    w = np.asarray(wts, dtype=float)
    wrate = w[:, None, None] * rate
    wspec = w[:, None, None] * spec
    groups = []
    for g in range(G):
        ig = G - 1 - g                                          # OpenMC order index
        r = wrate[:, :, ig]
        tot = float(r.sum())
        _require(tot > 0, f'{given}: group {g} has no absorber rate')
        terms = []
        for b in range(n):
            for c, m in enumerate(mats):
                if r[c, b] > 0:
                    terms.append({'bin': b, 'material': m, 'rate': float(r[c, b]),
                                  'share': float(r[c, b] / tot)})
        site_rate = r.sum(axis=0)
        lo = ig * nbins
        sp = wspec[:, :, lo:lo + nbins].sum(axis=(0, 1))
        stot = float(sp.sum())
        _require(stot > 0, f'{given}: group {g} has no spectrum')
        ed = sedges[lo:lo + nbins + 1]
        _require(ed[0] == edges[ig] and ed[-1] == edges[ig + 1], f'group {g}: spectrum edges '
                 'outside the group')
        groups.append({
            'group': g, 'openmc_group_index': ig, 'bounds_eV': [float(edges[ig]),
                                                                 float(edges[ig + 1])],
            'rate_total': tot, 'n_terms': len(terms), 'terms': terms,
            'n_bins_with_rate': int(np.count_nonzero(site_rate > 0)),
            'site_rates': [float(x) for x in site_rate],
            'site_share': [float(x) for x in site_rate / tot],
            'spectrum': {'edges_eV': [float(x) for x in ed],
                         'probabilities': [float(x) for x in sp / stot],
                         'rate_sum': stot,
                         'rate_vs_spectrum_rel': abs(stot / tot - 1.0),
                         'note': 'probabilities: sum over bins and materials of w_m x the '
                                 'track-length flux x B-10 absorption tally per spectral bin '
                                 '(sigma phi), over its sum; rate_vs_spectrum_rel: the same '
                                 'events by the group filter (reported)'}})
    seed = int(man['budget']['seed'])
    out = {'kind': KIND_INJECT_SPEC, 'phase': E4B_PHASE, 'task': E4B_TASK,
           'artifact_schema_version': 1, 'reactor': reactor, 'mesh_key': mkey, 'mesh': mesh,
           'mesh_bin_order': man.get('mesh_bin_order'), 'group_set': INJECT_SET,
           'edges_eV': [float(x) for x in edges], 'n_groups': G,
           'group_order': 'group 0 the highest energy (msrnoise); openmc_group_index = G - 1 - g',
           'absorbers': {str(k): v for k, v in absorbers.items()},
           'absorber_weights_rule': 'card F35, R-1: B-10 follows the absorber; MSRE material 32 '
                                    'at PHI_32',
           'paper_seed': seed,
           'seeds': {str(g): inject_seed(reactor, seed, g) for g in range(G)},
           'seed_rule': ('R-7 (owner 2026-12-10): part 0 of a first run with s <= 99: TRIGA 74000 '
                         '+ 10 s + g, MSRE 75000 + 10 s + g; any other part i (<= 99), rerun or s '
                         '>= 100: 10^9 + r 10^8 + rerun 10^7 + i 10^5 + 10 s + g (r = 0 TRIGA, 1 '
                         'MSRE)'),
           'export': {'path': _rec_path(given, e['dir']), 'manifest_sha256': e['manifest_sha256'],
                      'npz': e['npz'], 'npz_sha256': e['npz_sha256'],
                      'deck_sha256': man.get('deck_sha256'),
                      'cross_sections_sha256': (man.get('cross_sections') or {}).get('sha256'),
                      'budget': man.get('budget'), 'statepoint_sha256': man.get('statepoint_sha256')},
           'rate_units': ('weighted absorber rate w_m r_(m, d, g) per unit B-10 atom density '
                          '(atoms/(b cm)) per source neutron of the eigen run (card R-8)'),
           'rate_total_all_groups': float(wrate.sum()),
           'groups': groups, 'generated': P.now(), 'tool': _tool_record()}
    out_dir.mkdir(parents=True, exist_ok=True)
    P.write_atomic(out_dir / INJECT_SPEC_JSON, _dumps(out))
    return out_dir / INJECT_SPEC_JSON


def load_inject_spec(pin: str, reactor: str | None = None) -> tuple[dict, Path, str]:
    """(spec, path, sha256) of --inject-spec FILE=SHA256."""
    (path, sha), = _parse_pins([pin], '--inject-spec')
    spec = json.loads(path.read_text())
    _require(spec.get('kind') == KIND_INJECT_SPEC and spec.get('phase') == E4B_PHASE,
             f'{path}: not a {E4B_PHASE} {KIND_INJECT_SPEC}')
    _require(reactor is None or spec.get('reactor') == reactor,
             f'{path}: an injection spec of {spec.get("reactor")}, not {reactor}')
    return spec, path, sha


def inject_group_terms(spec: dict, group) -> tuple[dict, list]:
    _require(isinstance(group, int) and not isinstance(group, bool)
             and 0 <= group < int(spec['n_groups']),
             f'--inject-group: an integer 0..{int(spec["n_groups"]) - 1} (0 the highest energy), '
             f'got {group!r}')
    grp = spec['groups'][group]
    _require(int(grp['group']) == group, 'injection spec groups out of order')
    return grp, [dict(t) for t in grp['terms']]


def inject_site_shares(terms: list, n_bins: int) -> np.ndarray:
    """Per-bin source share: the terms' strengths summed per bin (term order), over their sum."""
    s = np.zeros(n_bins)
    for t in terms:
        s[int(t['bin'])] += float(t['share'])
    return s / s.sum()


def _tabular_density(edges, probs) -> list:
    """Histogram Tabular p values: density p_e / dx_e per bin, the last value 0."""
    e = np.asarray(edges, dtype=float)
    q = np.asarray(probs, dtype=float)
    return [float(x) for x in q / np.diff(e)] + [0.0]


def regular_bin_box(mesh: dict, b: int) -> tuple[list, list]:
    """(lower, upper) corners of flat bin b of a RegularMesh descriptor (FLAT_INDEX)."""
    dims = [int(x) for x in mesh['dims']]
    ll, ur = (np.asarray(mesh[k], dtype=float) for k in ('lower_left', 'upper_right'))
    ix, iy, iz = b % dims[0], (b // dims[0]) % dims[1], b // (dims[0] * dims[1])
    lo, hi = [], []
    for a, i in enumerate((ix, iy, iz)):
        lo.append(float(ll[a] + (ur[a] - ll[a]) * i / dims[a]))
        hi.append(float(ll[a] + (ur[a] - ll[a]) * (i + 1) / dims[a]))
    return lo, hi


def inject_box_element(term: dict, edges, density):
    """One <source> element of a TRIGA term: IndependentSource with a Box over the R1 bin, the
    material constraint (resample), the strength, isotropic, Tabular histogram energy."""
    import openmc
    import openmc.stats as st
    mats = inject_box_element.mats
    if term['material'] not in mats:
        mats[term['material']] = openmc.Material(material_id=term['material'])
    src = openmc.IndependentSource(
        space=st.Box(term['lower'], term['upper']), angle=st.Isotropic(),
        energy=st.Tabular(list(edges), list(density), interpolation='histogram'),
        strength=term['share'],
        constraints={'domains': [mats[term['material']]],
                     'rejection_strategy': INJECT_REJECTION})
    return ET.fromstring(B._xml_tostring(src.to_xml_element()))


inject_box_element.mats = {}


def inject_settings(deck_settings: Path, dst: Path, elements: list, budget: dict,
                    seed: int) -> dict:
    """settings.xml of an injection run: the deck's settings with run_mode fixed source,
    particles, batches, seed, create_fission_neutrons false, source_rejection_fraction 1e-5;
    inactive and the deck source removed; the terms appended; then the opt-in line true (one
    element rule). Returns the record."""
    root = ET.parse(deck_settings).getroot()
    for tag in ('seed', 'create_fission_neutrons', 'source_rejection_fraction', OPT_IN_TAG,
                'uniform_source_sampling'):
        _require(root.find(tag) is None, f'deck settings already set <{tag}>; refusing')
    values = {'run_mode': 'fixed source', 'particles': int(budget['particles']),
              'batches': int(budget['batches']), 'seed': int(seed),
              'create_fission_neutrons': 'false', 'source_rejection_fraction': repr(INJECT_SRF)}
    stage = dst.with_name(dst.name + '.stage')
    B._write_settings(deck_settings, stage, values, remove=('inactive', 'source'))
    tree = ET.parse(stage)
    r = tree.getroot()
    for el in elements:
        r.append(el)
    ET.indent(tree, space='  ')
    tree.write(stage, xml_declaration=True, encoding='UTF-8')
    base = stage.read_text()
    final = add_opt_in_line(base, OPT_IN_TEXT['on'])
    one = one_element_check(base.encode(), final.encode(), OPT_IN_TEXT['on'])
    _require(one['pass'], f'the opt-in line breaks the one-element rule: {one}')
    dst.write_text(final)
    stage.unlink()
    _require(dst.read_text() == final, f'{dst} read back differs')
    return {'settings_additions': values, 'removed': ['inactive', 'source'],
            'kept': "the deck's other elements (temperature_*, resonance_scattering)",
            'n_source_terms': len(elements),
            'opt_in': {'element': OPT_IN_TAG, 'value': 'true', 'one_element_rule': one},
            'size_bytes': dst.stat().st_size}


def _xml_floats(el, name) -> np.ndarray:
    if el is None:
        return np.zeros(0)
    node = el.find(name)
    text = node.text if node is not None else el.get(name)
    return np.asarray([float(x) for x in (text or '').split()], dtype=float)


def inject_source_check(settings_xml: Path, terms: list, edges, probs, budget: dict,
                        seed: int, space: str) -> dict:
    """E4-B1 from the written settings.xml (its own XML reading): exactly the terms (bin, material
    and space in order: 'box' (TRIGA) or 'cylindrical' (MSRE)); strengths summing to 1 within
    1e-13 and equal to the rate shares within 1e-14 relative; every energy a histogram Tabular
    over the group's 50 bins (first and last edge the group bounds) whose probabilities p_e dx_e
    sum to 1 within 1e-14 and equal the spec's within 1e-14 relative; isotropic; no time
    distribution (t = 0); material constraint with resample; source_rejection_fraction 1e-5;
    create_fission_neutrons false; secondary_birth_inheritance true; the run settings."""
    root = ET.parse(settings_xml).getroot()
    edges = np.asarray(edges, dtype=float)
    probs = np.asarray(probs, dtype=float)
    els = root.findall('source')
    bad = []
    found = []
    for i, el in enumerate(els):
        sp = el.find('space')
        cons = el.find('constraints')
        en = el.find('energy')
        ang = el.find('angle')
        rec = {'strength': float(el.get('strength', 'nan')),
               'type': el.get('type'), 'particle': el.get('particle'),
               'space': None if sp is None else sp.get('type'),
               'domain_type': None if cons is None else cons.findtext('domain_type'),
               'domain_ids': None if cons is None else _xml_floats(cons, 'domain_ids').tolist(),
               'rejection': None if cons is None else cons.findtext('rejection_strategy'),
               'energy': None if en is None else en.get('type'),
               'interpolation': None if en is None else en.get('interpolation'),
               'angle': None if ang is None else ang.get('type'),
               'time': el.find('time') is not None}
        par = _xml_floats(en, 'parameters')
        half = par.size // 2
        x, p = par[:half], par[half:]
        rec['x_equal'] = bool(half == edges.size and np.array_equal(x, edges))
        q = p[:-1] * np.diff(x) if half == edges.size else np.zeros(0)
        rec['p_sum_minus_1'] = float(q.sum() - 1.0) if q.size else None
        with np.errstate(divide='ignore', invalid='ignore'):
            rel = (np.abs(q / probs - 1.0)[probs > 0] if q.size == probs.size else
                   np.array([np.inf]))
        rec['p_max_rel'] = float(rel.max()) if rel.size else 0.0
        rec['p_zero_equal'] = bool(q.size == probs.size and np.all(q[probs == 0] == 0))
        if i < len(terms):
            t = terms[i]
            if space == 'box':
                prm = _xml_floats(sp, 'parameters')
                ok_space = (rec['space'] == 'box' and prm.tolist() == t['lower'] + t['upper'])
            else:
                rr, ph, zz = (sp.find(k) if sp is not None else None for k in ('r', 'phi', 'z'))
                pr, pp, pz = (_xml_floats(x_, 'parameters') for x_ in (rr, ph, zz))
                org = (np.asarray([float(v) for v in (sp.findtext('origin') or '').split()])
                       if sp is not None else np.zeros(0))
                ok_space = (rec['space'] == 'cylindrical' and rr is not None
                            and rr.get('type') == 'powerlaw' and pr.tolist() == [t['r_lo'],
                                                                                 t['r_hi'], 1.0]
                            and ph is not None and ph.get('type') == 'uniform'
                            and pp.tolist() == [0.0, 2.0 * math.pi]
                            and zz is not None and zz.get('type') == 'uniform'
                            and pz.tolist() == [t['z_lo'], t['z_hi']]
                            and org.tolist() == [0.0, 0.0, 0.0])
            rec['space_equal'] = bool(ok_space)
            rec['material_equal'] = rec['domain_ids'] == [float(t['material'])]
            rec['share_rel'] = abs(rec['strength'] / t['share'] - 1.0)
        found.append(rec)
    if len(found) != len(terms):
        bad.append(f'{len(found)} sources for {len(terms)} terms')
    s = np.asarray([f['strength'] for f in found], dtype=float)
    keys_all = {
        'all_independent_neutron': all(f['type'] == 'independent' and f['particle'] == 'neutron'
                                       for f in found),
        'all_space_equal': all(f.get('space_equal') for f in found),
        'all_material_equal': all(f.get('material_equal') for f in found),
        'all_material_domain': all(f['domain_type'] == 'material' for f in found),
        'all_resample': all(f['rejection'] == INJECT_REJECTION for f in found),
        'all_tabular_histogram': all(f['energy'] == 'tabular' and f['interpolation']
                                     == 'histogram' for f in found),
        'all_energy_edges_equal': all(f['x_equal'] for f in found),
        'all_isotropic': all(f['angle'] in (None, 'isotropic') for f in found),
        'no_time_distribution': not any(f['time'] for f in found)}
    vals = dict(keys_all, n_sources=len(found), n_terms=len(terms), bad=bad,
                strength_sum_minus_1=float(s.sum() - 1.0) if s.size else None,
                share_max_rel=max((f.get('share_rel', math.inf) for f in found), default=None),
                spectrum_sum_minus_1_max=max((abs(f['p_sum_minus_1']) for f in found
                                              if f['p_sum_minus_1'] is not None),
                                             default=None),
                spectrum_max_rel=max((f['p_max_rel'] for f in found), default=None),
                spectrum_zero_bins_equal=all(f['p_zero_equal'] for f in found),
                group_edges=[float(edges[0]), float(edges[-1])], n_spectrum_bins=int(probs.size),
                source_rejection_fraction=root.findtext('source_rejection_fraction'),
                run_mode=root.findtext('run_mode'), particles=root.findtext('particles'),
                batches=root.findtext('batches'), seed=root.findtext('seed'),
                create_fission_neutrons=root.findtext('create_fission_neutrons'),
                inactive=root.findtext('inactive'),
                **{OPT_IN_TAG: root.findtext(OPT_IN_TAG)})
    ok = (not bad and all(keys_all.values()) and s.size
          and abs(s.sum() - 1.0) <= INJECT_STRENGTH_SUM_RTOL
          and vals['share_max_rel'] <= INJECT_SHARE_RTOL
          and vals['spectrum_sum_minus_1_max'] is not None
          and vals['spectrum_sum_minus_1_max'] <= INJECT_SPECTRUM_SUM_RTOL
          and vals['spectrum_max_rel'] <= INJECT_SHARE_RTOL and vals['spectrum_zero_bins_equal']
          and probs.size == 50 and abs(probs.sum() - 1.0) <= INJECT_SPECTRUM_SUM_RTOL
          and vals['source_rejection_fraction'] is not None
          and float(vals['source_rejection_fraction']) == INJECT_SRF
          and vals['run_mode'] == 'fixed source' and vals['particles'] == str(budget['particles'])
          and vals['batches'] == str(budget['batches']) and vals['seed'] == str(seed)
          and vals['create_fission_neutrons'] == 'false' and vals[OPT_IN_TAG] == 'true'
          and vals['inactive'] is None)
    return {'values': vals,
            'limits': {'strength_sum_rel': INJECT_STRENGTH_SUM_RTOL,
                       'share_rel': INJECT_SHARE_RTOL,
                       'spectrum_sum_rel': INJECT_SPECTRUM_SUM_RTOL,
                       'spectrum_probability_rel': INJECT_SHARE_RTOL,
                       'source_rejection_fraction': INJECT_SRF},
            'criterion': 'card E4-B1', 'pass': bool(ok)}


def inject_ce_tallies(reactor: str, mesh_key: str, mesh: dict) -> dict:
    """R-4's tallies on the injection mesh (spec format; collision estimator)."""
    col = 0 if reactor == 'TRIGA' else 1
    fids = (dict(zip(('MeshBorn', 'Mesh'), B.MESH_FILTER_IDS[mesh_key])) if reactor == 'TRIGA'
            else dict(mesh['filter_ids']))
    out = {}
    for name, row in INJECT_CE_TALLIES.items():
        kinds, scores = row[2], row[3]
        filters = []
        for k in kinds:
            if k in ('MeshBorn', 'Mesh'):
                filters.append({'type': k, 'id': int(fids[k]), 'mesh': mesh_key,
                                'n_bins': int(mesh['n_bins'])})
            else:
                filters.append(_filter_spec(k, None, INJECT_FAMILIES))
        out[name] = {'id': int(row[col]), 'mesh': mesh_key if kinds else None, 'suffix': name,
                     'filters': filters, 'scores': list(scores), 'estimator_xml': 'collision',
                     'estimator_expected': 'collision'}
    return out


def inject_block(spec: dict, spec_path, spec_sha: str, group: int, part: int, rerun: bool,
                 seed: int, terms: list, check: dict) -> dict:
    """The 'inject' block of an injection run spec (both reactors)."""
    grp = spec['groups'][group]
    n = int(spec['mesh']['n_bins'])
    share = inject_site_shares(terms, n)
    return {'phase': E4B_PHASE, 'task': E4B_TASK, 'group_set': INJECT_SET, 'group': group,
            'n_groups': int(spec['n_groups']), 'edges_eV': spec['edges_eV'],
            'bounds_eV': grp['bounds_eV'], 'reactor': spec['reactor'],
            'mesh_key': spec['mesh_key'], 'paper_seed': int(spec['paper_seed']), 'part': part,
            'rerun': bool(rerun), 'seed': seed, 'seed_rule': spec['seed_rule'],
            'spec': {'path': str(spec_path), 'sha256': spec_sha},
            'export': spec['export'], 'n_terms': len(terms), 'terms': terms,
            'site_share': [float(x) for x in share],
            'site_rates': grp['site_rates'], 'rate_total': grp['rate_total'],
            'rate_total_all_groups': spec['rate_total_all_groups'],
            'absorbers': spec['absorbers'],
            'spectrum': {k: grp['spectrum'][k] for k in ('edges_eV', 'probabilities')},
            'source': ('one IndependentSource per (bin, material) term (R-3): positions uniform in '
                       'the material within the bin (constraint, resample), strength = the term\'s '
                       'share of the group absorber rate; energy Tabular histogram over the 50 '
                       'equal-lethargy bins of the group; isotropic; t = 0; weight 1'),
            'source_rejection_fraction': INJECT_SRF, 'create_fission_neutrons': False,
            'secondary_birth_inheritance': True, 'source_check': check,
            'normalization': INJECT_CE_NORMALIZATION}


def ce_inject_generate(spec_pin, group, out_dir, particles, batches, seed, birth_inheritance,
                       build_record=None, build_name=None, part=0, rerun=False, deck=None,
                       label=None, inject=INJECT_SET) -> Path:
    """TRIGA injection run directory (card E4 item 3; module comment above): the deck's geometry
    and materials (the deck sha256 the spec's eigen export names), inject_settings, the R-4
    tallies on R1, and a version-2 CE spec (kind 'fixed source', the build of record) with the
    'inject' block, written last. Refuses inheritance off, a seed other than R-7's, another
    reactor's spec and a failing E4-B1 check."""
    import openmc  # noqa: F401  (the source elements)
    _require(inject == INJECT_SET, f'--inject {inject!r}: only {INJECT_SET}')
    _require(birth_inheritance == 'on', '--inject needs --birth-inheritance on (card E4 item 3)')
    pins = resolve_build_pins(build_name, build_record, allow_tacc=True)
    spec, spec_path, spec_sha = load_inject_spec(spec_pin, 'TRIGA')
    grp, terms = inject_group_terms(spec, group)
    _require(isinstance(part, int) and not isinstance(part, bool) and part >= 0,
             f'--inject-part {part!r}: a non-negative integer')
    want = inject_seed('TRIGA', int(spec['paper_seed']), group, part, bool(rerun))
    _require(seed == want, f'--seed {seed}: the injection seed of paper-H seed '
             f'{spec["paper_seed"]}, group {group}, part {part}{", rerun" if rerun else ""} is '
             f'{want} (R-7)')
    ns, nb = _posint(particles, 'particles'), _posint(batches, 'batches')
    deck = Path(deck) if deck is not None else _TOOLS.parent / 'reactors' / INJECT_DECK_DIRS[
        'triga-v0']
    _require(P.deck_sha256(deck) == spec['export']['deck_sha256'],
             f'deck {deck} is not the eigen export\'s deck ({spec["export"]["deck_sha256"]})')
    out_dir = Path(out_dir)
    P.refuse_existing(out_dir, (*P.RUN_INPUTS, CE_SPEC))
    mesh = spec['mesh']
    for t in terms:
        t['lower'], t['upper'] = regular_bin_box(mesh, int(t['bin']))
    sp = grp['spectrum']
    dens = _tabular_density(sp['edges_eV'], sp['probabilities'])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ('geometry.xml', 'materials.xml'):
        shutil.copyfile(deck / name, out_dir / name)
        _require(P.sha256(deck / name) == P.sha256(out_dir / name), f'copy of {name} differs')
    inject_box_element.mats = {}
    budget = {'particles': ns, 'batches': nb}
    st_rec = inject_settings(deck / 'settings.xml', out_dir / 'settings.xml',
                             [inject_box_element(t, sp['edges_eV'], dens) for t in terms],
                             budget, seed)
    chk = inject_source_check(out_dir / 'settings.xml', terms, sp['edges_eV'],
                              sp['probabilities'], budget, seed, 'box')
    _require(chk['pass'], f'E4-B1 fails: {json.dumps(chk["values"])[:1500]}')
    mkey = spec['mesh_key']
    meshes = {mkey: {k: mesh[k] for k in ('id', 'dims', 'lower_left', 'upper_right', 'n_bins',
                                          'key', 'type') if k in mesh}}
    tallies = inject_ce_tallies('TRIGA', mkey, mesh)
    run = {'artifact_schema_version': CE_SPEC_VERSION, 'phase': CE_PHASE, 'task': TASK,
           'kind': 'fixed source', 'energy_mode': 'continuous-energy',
           'deck_dir': str(deck.resolve()), 'deck_sha256': P.deck_sha256(deck),
           'deck_sha256_definition': B.DECK_SHA_DEFINITION,
           'meshes': meshes, 'mesh_bin_order': FLAT_INDEX,
           'settings_changes': dict(st_rec['settings_additions'], inactive='removed',
                                    source=f'{len(terms)} injection terms (E4b)',
                                    **{OPT_IN_TAG: 'true'}),
           'settings_record': st_rec, 'secondary_birth_inheritance': True,
           'settings': {'run_mode': 'fixed source', 'energy_mode': 'continuous-energy',
                        'particles': ns, 'batches': nb, 'seed': seed},
           'budget': {'particles': ns, 'batches': nb, 'histories_total': ns * nb,
                      'label': label},
           'score_semantics': B.SCORE_SEMANTICS,
           'normalization_basis_fixed_source': INJECT_CE_NORMALIZATION,
           'delayed_families': INJECT_FAMILIES,
           'cross_sections_expected': {'sha256': spec['export']['cross_sections_sha256'],
                                       'note': 'the eigen export\'s library; the run refuses '
                                               'another sha256'},
           'expected_build': dict({k: pins[k] for k in BUILD_KEYS},
                                  build_record=pins['build_record'],
                                  openmc_v_output=pins['openmc_v_output']),
           'inject': inject_block(spec, spec_path, spec_sha, group, part, bool(rerun), seed,
                                  terms, chk)}
    if build_name == TACC_BUILD_NAME:
        run['expected_build'].update(build_name=TACC_BUILD_NAME, build=TACC_BUILD_LABEL,
                                     source=pins['source'])
    run['tallies'] = tallies
    run['tally_memory'] = tally_layout(run)
    _, tl = build_tallies({'meshes': meshes, 'tallies': tallies})
    tl.export_to_xml(str(out_dir / 'tallies.xml'))
    run['inputs_sha256'] = {n: P.sha256(out_dir / n) for n in P.RUN_INPUTS}
    run['generated'] = P.now()
    run['tool'] = _tool_record()
    run['code_snapshot'] = code_snapshot()
    P.write_atomic(out_dir / CE_SPEC, _dumps(run))
    return out_dir / CE_SPEC


def _ce_spec_is_inject(run_dir) -> bool:
    """True when a run directory's CE spec carries the E4b 'inject' block (unreadable: False,
    so the unchanged path reports the error)."""
    try:
        return 'inject' in json.loads((Path(run_dir) / CE_SPEC).read_text())
    except (OSError, ValueError, TypeError):
        return False


def _ce_run_inputs(spec: dict) -> tuple:
    """The run inputs of a CE fixed-source spec: an injection run (E4b) has no source.h5."""
    return P.RUN_INPUTS if 'inject' in spec else CE_RUN_INPUTS


def inject_export_arrays(raw: dict, tallies: dict, inj: dict, n_bins: int,
                         histories: int) -> tuple[dict, dict]:
    """The common injection export arrays and the identity checks (means; abs-max
    denominators): (a) column tally vs sum over dest of M0 nu-fission, (b) global vs the sum
    of the column tally, (c) nu - prompt - sum delayed per moment, (d) every born column
    (nu-fission, prompt, absorption, and delayed per family) outside the source bins exactly 0
    (birth inheritance keeps a secondary's MeshBorn)."""
    sizes = {'b': n_bins, 'd': n_bins, 'm': N_MOMENTS, 'f': INJECT_FAMILIES}
    arrays = {}
    for name, t in tallies.items():
        stems, src, dst = INJECT_CE_EXPORT[t['suffix']]
        for score, stem in stems.items():
            for stat in ('mean', 'std'):
                arrays[f'{stem}_{stat}'] = B.flat_to_array(raw[name][score][stat], src, dst,
                                                           sizes)
    share = np.asarray(inj['site_share'], dtype=float)
    arrays['source_share'] = share
    arrays['source_bins'] = np.flatnonzero(share > 0).astype(np.int64)
    arrays['born_histories'] = share * float(histories)
    arrays['site_rates'] = np.asarray(inj['site_rates'], dtype=float)
    arrays['injection_group'] = np.array(int(inj['group']))
    arrays['edges_eV'] = np.asarray(inj['edges_eV'], dtype=float)
    arrays['spectrum_edges_eV'] = np.asarray(inj['spectrum']['edges_eV'], dtype=float)
    arrays['spectrum_probabilities'] = np.asarray(inj['spectrum']['probabilities'], dtype=float)
    return arrays, inject_identities(arrays, share)


def inject_identities(arrays: dict, share) -> dict:
    """Identities (a)-(d) of :func:`inject_export_arrays` from its arrays and the site share
    (outside the source bins: share == 0). The folds over moments and over the born columns
    propagate a NaN (``np.max``), and ``pass`` requires finite (a)-(d)."""
    share = np.asarray(share, dtype=float)

    def rel(x, ref):
        den = float(np.max(np.abs(ref))) if np.size(ref) else 0.0
        diff = float(np.max(np.abs(np.asarray(x) - np.asarray(ref)))) if np.size(ref) else 0.0
        return 0.0 if diff == 0 else (math.inf if den == 0 else diff / den)
    nu = arrays['inj_nu_fission_mom_mean']
    col = arrays['inj_column_nu_fission_mean']
    rest = arrays['inj_prompt_nu_fission_mom_mean'] + \
        arrays['inj_delayed_nu_fission_mom_mean'].sum(axis=-1)
    outside = share == 0
    ident = {'a_column_vs_sum_dest_M0': rel(nu[0].sum(axis=0), col),
             'b_global_vs_sum_column': rel(col.sum(), arrays['inj_nu_fission_global_mean']),
             'c_nu_minus_prompt_minus_delayed': float(np.max(np.array(
                 [rel(rest[m], nu[m]) for m in range(N_MOMENTS)]))),
             'd_outside_source_bins_max_abs': float(np.max(np.array(
                 [np.max(np.abs(arrays[k][..., outside])) if outside.any() else 0.0
                  for k in ('inj_nu_fission_mom_mean', 'inj_prompt_nu_fission_mom_mean',
                            'inj_absorption_mom_mean')]
                 + [np.max(np.abs(arrays['inj_delayed_nu_fission_mom_mean'][:, :, outside, :]))
                    if outside.any() else 0.0]))),          # delayed (m, d, b, f): born axis b
             'rtol': INJECT_IDENTITY_RTOL, 'rtol_c': INJECT_IDENTITY_C_RTOL}
    keys = ('a_column_vs_sum_dest_M0', 'b_global_vs_sum_column',
            'c_nu_minus_prompt_minus_delayed', 'd_outside_source_bins_max_abs')
    ident['pass'] = bool(all(math.isfinite(ident[k]) for k in keys)
                         and ident['a_column_vs_sum_dest_M0'] <= INJECT_IDENTITY_RTOL
                         and ident['b_global_vs_sum_column'] <= INJECT_IDENTITY_RTOL
                         and ident['c_nu_minus_prompt_minus_delayed'] <= INJECT_IDENTITY_C_RTOL
                         and ident['d_outside_source_bins_max_abs'] == 0.0)
    return ident


def inject_write_export(out_dir: Path, arrays: dict, ident: dict, base: dict,
                        text_filter=None) -> Path:
    """tfm_c_ce_injection.npz (round trip checked) + manifest.json (last); ``base`` holds the
    reactor-specific manifest keys; ``text_filter`` (str -> str) is applied to the manifest text
    (the MSRE necluster identity scrub). Refused (nothing written but the partial npz removed)
    when an identity fails."""
    _require(ident['pass'], f'injection export identities fail: {ident}')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rt, _reread, digests, finalize, cleanup = B._save_arrays(out_dir, arrays, False,
                                                             npz_name=CE_INJ_NPZ)
    try:
        _require(rt['npz_max_abs_diff'] == 0, f'injection export round trip {rt}')
        man = dict(base, artifact_schema_version=1, kind=KIND_CE_INJ, phase=E4B_PHASE,
                   task=E4B_TASK, generation_date=P.now(), identities=ident,
                   normalization_basis=INJECT_CE_NORMALIZATION,
                   orientation={'inj_*_mom': '(m, d, b)', 'inj_delayed_nu_fission_mom':
                                '(m, d, b, f)', 'inj_column_nu_fission': '(b,)',
                                'inj_nu_fission_global, inj_n2n, inj_n3n, inj_n4n': '()',
                                'source_share, born_histories, site_rates': '(b,)'},
                   artifacts_sha256=digests, round_trip=rt, tool=_tool_record(),
                   code_snapshot_at_export=code_snapshot())
        text = _dumps(man)
        if text_filter is not None:
            text = text_filter(text)
        finalize()
        P.write_atomic(out_dir / MANIFEST, text)
    finally:
        cleanup()
    return out_dir / MANIFEST


def ce_inject_export(run_dir, out_dir) -> Path:
    """A TRIGA injection run -> the common injection export (inject_write_export)."""
    run_dir, out_dir = Path(run_dir).resolve(), Path(out_dir)
    P.refuse_existing(out_dir, (CE_INJ_NPZ, MANIFEST))
    info, spec, sp_path, sp_sha = _ce_load_run(run_dir)
    inj = spec.get('inject')
    _require(inj is not None and inj.get('phase') == E4B_PHASE, f'{run_dir} is not an E4b '
             'injection run')
    attr = statepoint_opt_in(sp_path)
    _require(attr is not None and attr['on'], f'{sp_path}: {OPT_IN_TAG} is not on; refused')
    mkey = inj['mesh_key']
    meta, raw, reader, _ = B.read_statepoint(sp_path, {'meshes': spec['meshes'],
                                                       'tallies': spec['tallies']})
    st = spec['settings']
    _require(meta['seed'] == st['seed'] and meta['n_particles'] == st['particles']
             and meta['n_batches'] == st['batches'] and meta['run_mode'] == 'fixed source',
             'statepoint budget or run mode differs from the spec')
    scale = max(1.0, max(float(np.max(np.abs(raw[n][s]['mean']))) for n in raw for s in raw[n]))
    _require(not reader or max(reader.values()) <= 1e-12 * scale,
             f'openmc and h5py statepoint readers disagree: {reader}')
    hist = int(st['particles']) * int(st['batches'])
    arrays, ident = inject_export_arrays(raw, spec['tallies'], inj,
                                         int(spec['meshes'][mkey]['n_bins']), hist)
    base = {'reactor': 'TRIGA', 'mesh_key': mkey, 'mesh': spec['meshes'][mkey],
            'mesh_bin_order': FLAT_INDEX, 'inject': {k: v for k, v in inj.items()
                                                    if k not in ('terms', 'source_check')},
            'n_terms': inj['n_terms'], 'source_check_pass': inj['source_check']['pass'],
            'statepoint': str(sp_path), 'statepoint_sha256': sp_sha,
            'statepoint_metadata': meta, 'statepoint_opt_in_attribute': attr,
            'statepoint_reader_cross_check': reader, 'run_dir': str(run_dir),
            'run_info': {'path': str(run_dir / RUN_INFO), 'sha256': P.sha256(run_dir / RUN_INFO)},
            'spec': {'path': str(run_dir / CE_SPEC), 'sha256': P.sha256(run_dir / CE_SPEC)},
            'run_inputs_sha256': info['inputs_sha256'], 'openmc_run_binary': info['openmc_binary'],
            'build_check': info.get('build_check'), 'cross_sections': info['cross_sections'],
            'omp_num_threads': info.get('OMP_NUM_THREADS'),
            'run_wall_time_s': info.get('wall_time_s'),
            'histories_per_s_wall': info.get('histories_per_s_wall'),
            'peak_rss_children_bytes': info.get('peak_rss_children_bytes'),
            'deck_sha256': spec['deck_sha256'], 'histories': hist,
            'budget': {k: meta[k] for k in ('n_particles', 'n_batches', 'n_realizations', 'seed')}}
    return inject_write_export(out_dir, arrays, ident, base)


# ---------------------------------------------------------------------- assembly (item 4)

def _open_ce_inject_export(d: Path) -> tuple[dict, dict]:
    man = json.loads((d / MANIFEST).read_text())
    _require(man.get('kind') == KIND_CE_INJ and man.get('phase') == E4B_PHASE,
             f'{d} is not a {E4B_PHASE} {KIND_CE_INJ}')
    _require(P.sha256(d / CE_INJ_NPZ) == man['artifacts_sha256'][CE_INJ_NPZ],
             f'{d / CE_INJ_NPZ} differs from its manifest')
    with np.load(d / CE_INJ_NPZ) as z:
        arrays = {k: z[k] for k in z.files}
    return man, arrays


def pool_columns(cols: list, stds: list, weights: list) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean of per-site columns (last axis = site) with per-site weights w (sites with
    zero total weight give 0) and the std in quadrature: (sum w C / sum w, sqrt(sum w^2 s^2) /
    sum w). One function for parts and seeds (E4-B2)."""
    W = np.zeros_like(np.asarray(weights[0], dtype=float))
    for w in weights:
        W = W + np.asarray(w, dtype=float)
    num = np.zeros_like(np.asarray(cols[0], dtype=float))
    var = np.zeros_like(num)
    for c, s, w in zip(cols, stds, weights):
        w = np.asarray(w, dtype=float)
        num = num + w * np.asarray(c, dtype=float)
        var = var + (w * np.asarray(s, dtype=float)) ** 2
    pos = W > 0
    inv = np.zeros_like(W)
    inv[pos] = 1.0 / W[pos]
    return num * inv, np.sqrt(var) * inv


def _export_columns(arr: dict) -> dict:
    """Per-bin columns of one injection export: tally / share (moments (3, T, n, n_b),
    absorption (3, n, n_b), nu (3, n, n_b), with stds); bins without share 0."""
    share = np.asarray(arr['source_share'], dtype=float)
    inv = np.zeros_like(share)
    inv[share > 0] = 1.0 / share[share > 0]
    out = {}
    for stat in ('mean', 'std'):
        pr = arr[f'inj_prompt_nu_fission_mom_{stat}']                   # (m, d, b)
        dl = np.moveaxis(arr[f'inj_delayed_nu_fission_mom_{stat}'], -1, 1)   # (m, f, d, b)
        mom = np.concatenate([pr[:, None], dl], axis=1) * inv
        out[f'moments_{stat}'] = mom
        out[f'absorption_{stat}'] = arr[f'inj_absorption_mom_{stat}'] * inv
        out[f'nu_{stat}'] = arr[f'inj_nu_fission_mom_{stat}'] * inv
    return out


def _seed_set(recs: list, G: int, n: int, edges) -> dict:
    """The InjectionColumns arrays of one paper-H seed from its exports (every group; parts
    pooled by their expected histories per bin)."""
    T = INJECT_FAMILIES + 1
    J = G * n
    mom = np.zeros((3, T, n, J))
    mom_sd = np.zeros_like(mom)
    ab = np.zeros((3, n, J))
    ab_sd = np.zeros_like(ab)
    nu = np.zeros((3, n, J))
    share = np.zeros(J)
    rates = np.zeros(J)
    hist = np.zeros(J)
    ghist = np.zeros(G)
    total = None
    for g in range(G):
        parts = [r for r in recs if int(r[2]['inject']['group']) == g]
        cols = slice(g * n, (g + 1) * n)
        cs = [_export_columns(r[3]) for r in parts]
        ws = [np.asarray(r[3]['born_histories'], dtype=float) for r in parts]
        for key, tgt, tsd in (('moments', mom, mom_sd), ('absorption', ab, ab_sd)):
            m_, s_ = pool_columns([c[f'{key}_mean'] for c in cs], [c[f'{key}_std'] for c in cs],
                                  ws)
            tgt[..., cols], tsd[..., cols] = m_, s_
        nu[..., cols] = pool_columns([c['nu_mean'] for c in cs], [c['nu_std'] for c in cs],
                                     ws)[0]
        sh = [np.asarray(r[3]['source_share'], dtype=float) for r in parts]
        _require(all(np.array_equal(sh[0], x) for x in sh), f'group {g}: the parts\' source '
                 'shares differ')
        share[cols] = sh[0]
        rates[cols] = np.asarray(parts[0][3]['site_rates'], dtype=float)
        hist[cols] = sum(ws)
        ghist[g] = float(sum(int(r[2]['histories']) for r in parts))
        tot = float(parts[0][2]['inject']['rate_total_all_groups'])
        _require(total is None or tot == total, 'rate totals differ between groups')
        total = tot
    sites = np.array([(b, g) for g in range(G) for b in range(n)], dtype=np.int64)
    return {'P': mom[0].copy(), 'moments': mom, 'moments_std': mom_sd, 'absorption': ab,
            'absorption_std': ab_sd, 'nu_fission_moments': nu, 'sites': sites,
            'edges_eV': np.asarray(edges, dtype=float), 'site_share': share,
            'site_rates': rates, 'site_histories': hist, 'group_histories': ghist,
            'rate_total_all_groups': np.array(float(rates.sum()))}


def pool_seed_sets(sets: list) -> dict:
    """The pooled set over seeds: columns by pool_columns with the expected histories per site
    as weights; rates the mean over seeds; site_share the pooled rate over its group's pooled
    rate; histories summed."""
    first = sets[0]
    out = {}
    w = [s['site_histories'] for s in sets]
    for key in ('moments', 'absorption'):
        out[key], out[f'{key}_std'] = pool_columns([s[key] for s in sets],
                                                   [s[f'{key}_std'] for s in sets], w)
    out['nu_fission_moments'] = pool_columns([s['nu_fission_moments'] for s in sets],
                                             [np.zeros_like(s['nu_fission_moments'])
                                              for s in sets], w)[0]
    out['P'] = out['moments'][0].copy()
    rates = sum(s['site_rates'] for s in sets) / len(sets)
    G = first['group_histories'].size
    n = rates.size // G
    share = np.zeros_like(rates)
    for g in range(G):
        c = slice(g * n, (g + 1) * n)
        share[c] = rates[c] / rates[c].sum()
    out.update(sites=first['sites'].copy(), edges_eV=first['edges_eV'].copy(), site_share=share,
               site_rates=rates, site_histories=sum(w),
               group_histories=sum(s['group_histories'] for s in sets),
               rate_total_all_groups=np.array(float(rates.sum())))
    return out


def merge_i2(arr: dict) -> dict:
    """R-5: i2 from i3 columns, per bin the upper two groups (msrnoise g = 0, 1) merged with
    their absorber-rate weights r_(b, g) / (r_(b, 0) + r_(b, 1)) (std in quadrature; a bin with
    no rate in either gives 0); group 2 kept as i2 group 1. The one merge function of both V-I2
    paths."""
    import tfm_b_p3 as B3
    _require(np.array_equal(np.asarray(arr['edges_eV'], dtype=float),
                            np.asarray(B3.INJECT_EDGES['i3'], dtype=float)),
             'merge_i2 needs i3 columns')
    G = 3
    rates = np.asarray(arr['site_rates'], dtype=float)
    n = rates.size // G
    r0, r1 = rates[:n], rates[n:2 * n]
    R = r0 + r1
    w0 = np.zeros(n)
    w1 = np.zeros(n)
    pos = R > 0
    w0[pos] = r0[pos] / R[pos]
    w1[pos] = r1[pos] / R[pos]
    out = {}
    for key in ('moments', 'absorption', 'nu_fission_moments'):
        a = np.asarray(arr[key], dtype=float)
        merged = w0 * a[..., :n] + w1 * a[..., n:2 * n]
        out[key] = np.concatenate([merged, a[..., 2 * n:]], axis=-1)
        if f'{key}_std' in arr:
            s = np.asarray(arr[f'{key}_std'], dtype=float)
            ms = np.sqrt((w0 * s[..., :n]) ** 2 + (w1 * s[..., n:2 * n]) ** 2)
            out[f'{key}_std'] = np.concatenate([ms, s[..., 2 * n:]], axis=-1)
    out['P'] = out['moments'][0].copy()
    nr = np.concatenate([R, rates[2 * n:]])
    share = np.zeros_like(nr)
    for g in range(2):
        c = slice(g * n, (g + 1) * n)
        share[c] = nr[c] / nr[c].sum()
    h = np.asarray(arr['site_histories'], dtype=float)
    gh = np.asarray(arr['group_histories'], dtype=float)
    out.update(sites=np.array([(b, g) for g in range(2) for b in range(n)], dtype=np.int64),
               edges_eV=np.asarray(B3.INJECT_EDGES['i2'], dtype=float), site_share=share,
               site_rates=nr, site_histories=np.concatenate([h[:n] + h[n:2 * n], h[2 * n:]]),
               group_histories=np.array([gh[0] + gh[1], gh[2]]),
               rate_total_all_groups=np.array(float(nr.sum())))
    return out


def _columns_arrays(s: dict, mesh: dict) -> dict:
    """The npz arrays of one set, E3's keys first (P, moments, ..., mesh) then E4b's."""
    out = {k: s[k] for k in ('P', 'moments', 'moments_std', 'absorption', 'absorption_std',
                             'nu_fission_moments', 'sites', 'edges_eV')}
    if mesh.get('type') == 'cylindrical':
        out['mesh_dims'] = np.array([mesh['nr'], mesh['nphi'], mesh['nz']], dtype=int)
        out['mesh_r_edges'] = np.asarray(mesh['r_edges'], dtype=float)
        out['mesh_phi_edges'] = np.asarray(mesh['phi_edges'], dtype=float)
        out['mesh_z_edges'] = np.asarray(mesh['z_edges'], dtype=float)
    else:
        out['mesh_dims'] = np.array(mesh['dims'], dtype=int)
        out['mesh_lower_left'] = np.array(mesh['lower_left'], dtype=float)
        out['mesh_upper_right'] = np.array(mesh['upper_right'], dtype=float)
    for k in ('site_share', 'site_rates', 'site_histories', 'group_histories',
              'rate_total_all_groups'):
        out[k] = s[k]
    return out


def _write_columns_set(d: Path, arrays: dict, meta: dict) -> dict:
    """One set directory: the npz (validated by constructing InjectionColumns) + manifest."""
    from msrnoise.tfm.energy import InjectionColumns
    cols = InjectionColumns(arrays['P'], arrays['moments'],
                            [tuple(x) for x in arrays['sites'].tolist()], arrays['edges_eV'],
                            absorption=arrays['absorption'], label=meta['label'])
    d.mkdir(parents=True, exist_ok=False)
    rt, _r, digests, finalize, cleanup = B._save_arrays(d, arrays, False,
                                                       npz_name=CE_INJ_COLUMNS_NPZ)
    try:
        _require(rt['npz_max_abs_diff'] == 0, f'columns round trip {rt}')
        nu = arrays['nu_fission_moments']
        den = float(np.max(np.abs(nu))) if nu.size else 0.0
        diff = float(np.max(np.abs(arrays['moments'].sum(axis=1) - nu)))
        man = dict(meta, artifact_schema_version=1, phase=E4B_PHASE, task=E4B_TASK,
                   kind=KIND_CE_INJ_COLUMNS, generation_date=P.now(), layout=INJECT_CE_LAYOUT,
                   normalization_basis=INJECT_CE_NORMALIZATION,
                   injection_columns=cols.describe(),
                   checks={'sum_over_types_vs_nu_fission_max_rel':
                           0.0 if diff == 0 else (diff / den if den else math.inf),
                           'moments0_equals_P': bool(np.array_equal(arrays['moments'][0],
                                                                    arrays['P']))},
                   artifacts_sha256=digests, round_trip=rt, tool=_tool_record())
        finalize()
        P.write_atomic(d / MANIFEST, _dumps(man))
    finally:
        cleanup()
    return {'sha256': digests[CE_INJ_COLUMNS_NPZ], 'manifest_sha256': P.sha256(d / MANIFEST)}


def ce_inject_assemble(export_dirs, out_dir, groups=INJECT_SET) -> Path:
    """Item 4: InjectionColumns per paper-H seed (seedNN/) and pooled over seeds (pooled/), each
    tfm_c_ce_injection_columns.npz + manifest.json in E3's npz layout (load_injection_columns
    reads both), and the index manifest.json (written last). Every seed needs every i3 group;
    the parts of a (seed, group) come from one injection spec, distinct parts, all reruns or
    none. groups 'i2': each set merged by merge_i2 after the i3 assembly."""
    _require(groups in INJECT_GROUP_SETS, f'--groups {groups!r}: one of {INJECT_GROUP_SETS}')
    given = list(export_dirs)
    _require(given, 'at least one injection export')
    out_dir = Path(out_dir)
    _require(not out_dir.exists() or (out_dir.is_dir() and not any(out_dir.iterdir())),
             f'{out_dir} exists and is not empty (outputs are append-only)')
    recs = []
    for e in given:
        d = Path(e).resolve()
        man, arr = _open_ce_inject_export(d)
        recs.append((e, d, man, arr))
    first = recs[0][2]
    reactor, mkey, mesh = first['reactor'], first['mesh_key'], first['mesh']
    G = int(first['inject']['n_groups'])
    n = int(mesh['n_bins'])
    edges = first['inject']['edges_eV']
    keys = set()
    by_seed = {}
    for e, d, man, arr in recs:
        inj = man['inject']
        _require(man['reactor'] == reactor and man['mesh_key'] == mkey and man['mesh'] == mesh,
                 f'{d}: reactor or mesh differs from {recs[0][1]}')
        _require(inj['edges_eV'] == edges and inj['group_set'] == INJECT_SET,
                 f'{d}: group edges differ')
        key = (int(inj['paper_seed']), int(inj['group']), int(inj['part']))
        _require(key not in keys, f'{d}: (paper seed, group, part) {key} given twice')
        keys.add(key)
        by_seed.setdefault(key[0], []).append((e, d, man, arr))
    sets, index = {}, {}
    for s in sorted(by_seed):
        rs = by_seed[s]
        gs = sorted({int(r[2]['inject']['group']) for r in rs})
        _require(gs == list(range(G)), f'paper seed {s}: injection groups {gs}, need 0..{G - 1}')
        specs = {r[2]['inject']['spec']['sha256'] for r in rs}
        _require(len(specs) == 1, f'paper seed {s}: exports from {len(specs)} injection specs')
        for g in range(G):
            rr = {bool(r[2]['inject']['rerun']) for r in rs if int(r[2]['inject']['group']) == g}
            _require(len(rr) == 1, f'paper seed {s}, group {g}: reruns mixed with other parts')
        sets[s] = _seed_set(rs, G, n, edges)
    pooled = pool_seed_sets([sets[s] for s in sorted(sets)])
    out_dir.mkdir(parents=True, exist_ok=True)
    common = {'reactor': reactor, 'mesh_key': mkey, 'mesh': mesh, 'group_set': groups,
              'n_bins': n, 'delayed_families': INJECT_FAMILIES}

    def emit(name, s3, meta):
        s = merge_i2(s3) if groups == 'i2' else s3
        arrays = _columns_arrays(s, mesh)
        meta = dict(common, **meta, n_groups=int(arrays['edges_eV'].size - 1),
                    n_sites=int(arrays['sites'].shape[0]),
                    label=f'tfm_c E4b {reactor} {mkey} {groups} {name}')
        index[name] = dict(_write_columns_set(out_dir / name, arrays, meta),
                           path=name, **{k: meta[k] for k in ('paper_seeds',)})
    for s in sorted(sets):
        emit(f'seed{s:02d}', sets[s], {'paper_seeds': [s], 'exports': [
            {'path': _rec_path(e, d), 'group': int(m['inject']['group']),
             'part': int(m['inject']['part']), 'rerun': bool(m['inject']['rerun']),
             'seed': int(m['inject']['seed']), 'histories': int(m['histories']),
             'manifest_sha256': P.sha256(d / MANIFEST),
             'npz_sha256': m['artifacts_sha256'][CE_INJ_NPZ]}
            for e, d, m, _ in by_seed[s]],
            'pooling': 'parts of a (seed, group) by pool_columns, weights born_histories (H '
                       'share_b)'})
    emit('pooled', pooled, {'paper_seeds': sorted(sets), 'pooling': (
        'seeds by pool_columns, weights site_histories (expected histories per site); rates '
        'the mean over seeds')})
    man = dict(common, artifact_schema_version=1, phase=E4B_PHASE, task=E4B_TASK,
               kind=KIND_CE_INJ_ASSEMBLY, generation_date=P.now(), sets=index,
               paper_seeds=sorted(sets), tool=_tool_record(), code_snapshot=code_snapshot())
    P.write_atomic(out_dir / MANIFEST, _dumps(man))
    return out_dir / MANIFEST


def load_inject_assembly(d) -> dict:
    """The index manifest of an inject-assemble output."""
    d = Path(d)
    man = json.loads((d / MANIFEST).read_text())
    _require(man.get('kind') == KIND_CE_INJ_ASSEMBLY and man.get('phase') == E4B_PHASE,
             f'{d} is not a {E4B_PHASE} {KIND_CE_INJ_ASSEMBLY}')
    return man


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog='tfm_c', description='TFM-C P6 OpenMC multigroup verification campaign: '
        'mg-generate, mg-run, mg-export, mg-fixed-source generate|export, and the P6b gates '
        'mg-gates (TASK-20261207-02 E3: the two-group opt-in, injection runs, '
        'mg-inject-assemble, mg-gates on a campaign E3 config); TFM-C P7: the continuous-energy fixed-source kernel, fixed-source '
        'generate|run|export|coverage; TFM-C P7b4: the build of record (neutrality, '
        'eigen-rerun, compare-exports, classify, convention, build-link). Outputs are '
        'append-only; any invalid execution exits with code 2 (mg-gates: 0 every gate passes, '
        '1 a gate fails).')
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('mg-generate', help='campaign deck + one eigenvalue run directory per '
                       'replica seed')
    g.add_argument('--config', required=True, help='campaign YAML (configs/tfm/mg_*.yaml)')
    g.add_argument('--root', required=True, help='campaign root (deck/, eig_seed<N>/)')
    g.add_argument('--seeds', help='comma list of seeds (default: the config seeds)')
    g.add_argument('--particles', type=int, help='override (pilot runs; recorded)')
    g.add_argument('--inactive', type=int, help='override (pilot runs; recorded)')
    g.add_argument('--active', type=int, help='override (pilot runs; recorded)')
    g.add_argument('--label', help='free-text label recorded in the specs (e.g. pilot)')
    r = sub.add_parser('mg-run', help=f'run OpenMC in a prepared directory -> {RUN_INFO}')
    r.add_argument('--run-dir', required=True)
    r.add_argument('--openmc-binary', required=True, help='OpenMC executable, full path')
    e = sub.add_parser('mg-export', help='eigenvalue statepoint -> npz/h5 + manifest.json')
    e.add_argument('--run-dir', required=True)
    e.add_argument('--out-dir', required=True)
    e.add_argument('--no-h5', action='store_true')
    f = sub.add_parser('mg-fixed-source', help='fixed-source time-binned kernel run')
    fsub = f.add_subparsers(dest='fs_cmd', required=True)
    fg = fsub.add_parser('generate', help='fixed-source run directory from an eigenvalue '
                         'export (t = 0 source from its final bank), or (TASK-20261207-02 E3) '
                         'an injection run: --inject-group g --campaign-dir ROOT')
    fg.add_argument('--export', help='eigenvalue export dir (not with --inject-group)')
    fg.add_argument('--config', required=True, help='campaign YAML (fixed_source section; '
                    'injection section with --inject-group)')
    fg.add_argument('--out-dir', required=True)
    fg.add_argument('--particles', type=int, help='override (pilot runs; recorded)')
    fg.add_argument('--batches', type=int, help='override (pilot runs; recorded)')
    fg.add_argument('--label')
    fg.add_argument('--inject-group', type=int, help='E3: injection run with the source energy '
                    'inside group g (0 the highest energy), uniform in the box, the config\'s '
                    'injection seed, budget and meshes; needs --campaign-dir')
    fg.add_argument('--campaign-dir', help='E3: campaign root holding deck/ (mg-generate)')
    fe = fsub.add_parser('export', help='fixed-source statepoint -> kernel npz + manifest.json '
                         '(one mesh); an injection run (E3) -> tfm_c_mg_injection.npz + '
                         'manifest.json (every injection mesh, no --mesh)')
    fe.add_argument('--run-dir', required=True)
    fe.add_argument('--mesh', help='mesh key (required for a fixed-source kernel run)')
    fe.add_argument('--out-dir', required=True)
    ia = sub.add_parser('mg-inject-assemble', help='TASK-20261207-02 E3: join one injection '
                        'export per energy group into the msrnoise.tfm.energy.InjectionColumns '
                        'arrays -> tfm_c_mg_injection_columns.npz + manifest.json')
    ia.add_argument('--exports', nargs='+', required=True, help='injection export dirs, one per '
                    'group')
    ia.add_argument('--mesh', help='mesh key (needed when the exports carry several meshes)')
    ia.add_argument('--out-dir', required=True)
    c = sub.add_parser('fixed-source', help='P7: continuous-energy fixed-source time-binned '
                       'kernel on the TFM-B meshes from the union of TFM-B P3 final banks')
    csub = c.add_subparsers(dest='ce_cmd', required=True)
    cg = csub.add_parser('generate', help='run directory: source.h5 = the union of the '
                         'exports\' final source banks at t = 0, deck geometry/materials, '
                         'settings, the P2 tallies and time edges on --meshes')
    cg.add_argument('--exports', nargs='+', default=None,
                    help='TFM-B P3 eigenvalue export dirs (their manifests pin the statepoints); '
                         'exactly one of --exports and --source-exports')
    cg.add_argument('--source-exports', nargs='+', default=None,
                    help='opt-in (TASK-20261121-03 P1a): eigenvalue export dirs whose final '
                         'banks are read by sha256 (the export\'s final_bank file of a run with '
                         'source points, else the pinned statepoint)')
    cg.add_argument('--born', choices=('prompt',), default=None,
                    help='opt-in: keep the prompt-born (delayed_group 0) sites only; kept and '
                         'dropped counts recorded; zero sites or a site outside a tallied mesh '
                         'refused')
    cg.add_argument('--source-points', nargs='+', default=None, metavar='FILE=SHA256',
                    help='opt-in (needs --source-exports): the union of these source.<b>.h5 '
                         'files, in the given order, each pinned by sha256')
    cg.add_argument('--subset-sites', type=int, default=None, metavar='N',
                    help=f'opt-in ({H_TASK} P1d; needs --source-exports, --from-source-points, '
                         '--subset-seed): N sites drawn without replacement from each listed '
                         'source point, born types kept; the indices\' sha256 recorded')
    cg.add_argument('--from-source-points', nargs='+', default=None, metavar='FILE=SHA256',
                    help='the source.<b>.h5 files the subsets come from, in the given order, each '
                         'pinned by sha256 (distinct files)')
    cg.add_argument('--subset-seed', type=int, default=None, help='the subset seed (the same '
                    'seed gives the same indices)')
    cg.add_argument('--out-dir', required=True, help='fresh run directory')
    cg.add_argument('--meshes', default='R1', help='comma list of A, R1 (default R1)')
    cg.add_argument('--particles', type=int, required=True, help='particles per batch')
    cg.add_argument('--batches', type=int, required=True,
                    help='batches (histories = particles x batches; set by the coverage '
                         'preflight)')
    cg.add_argument('--seed', type=int, required=True, help='OpenMC random-number seed')
    cg.add_argument('--birth-inheritance', required=True, choices=('on', 'off'),
                    help='P7b4 D1: write <secondary_birth_inheritance>true|false</...> into '
                         'settings.xml (required, no default)')
    cg.add_argument('--build-record', default=None,
                    help='the P7b2 build record of the build of record (its sha256 must be '
                         f'{BUILD_RECORD_SHA256[:12]}...); the spec pins its executable, '
                         'libopenmc and printed commit (required unless --build necluster)')
    cg.add_argument('--build', choices=('p7b2', NECLUSTER_BUILD_NAME, TACC_BUILD_NAME),
                    default=None,
                    help='which build of record the spec pins (default p7b2: the --build-record '
                         'build; necluster: the NECLUSTER_BUILD worker build of record; '
                         'the two namings are exclusive, and necluster is never a fallback; '
                         'tacc: the TACC_BUILD node build of record, TASK-20261121-03 P1t3)')
    cg.add_argument('--label', help='free-text label recorded in the spec (e.g. pilot)')
    cg.add_argument('--inject', choices=(INJECT_SET,), default=None,
                    help='TASK-20261207-02 E4b (opt-in): an injection run of the group set i3 '
                         'from --inject-spec (no --exports): one source term per (R1 bin, '
                         'absorber material), Tabular energy inside --inject-group, the R-4 '
                         'tallies on R1, --birth-inheritance on, --seed by R-7')
    cg.add_argument('--inject-group', type=int, default=None,
                    help='E4b: the injected group (0 the highest energy)')
    cg.add_argument('--inject-spec', default=None, metavar='FILE=SHA256',
                    help='E4b: the inject-spec record (inject_spec.json) pinned by sha256')
    cg.add_argument('--inject-part', type=int, default=0,
                    help='E4b: split part i, 0..99 (default 0; i >= 1 takes R-7\'s extended '
                         'seed range)')
    cg.add_argument('--inject-rerun', action='store_true', default=False,
                    help='E4b: a rerun at a new budget (R-7\'s extended seed range, rerun digit 1)')
    cg.add_argument('--deck', default=None,
                    help='E4b: the TRIGA deck (default reactors/TRIGA-OpenMC_v0; its sha256 must '
                         'be the eigen export\'s)')
    cr = csub.add_parser('run', help=f'run OpenMC in a prepared directory -> {RUN_INFO} '
                         '(refused unless the build is the spec\'s: version 1 the source '
                         'exports\', version 2 the build of record by executable, libopenmc '
                         'and printed commit)')
    cr.add_argument('--run-dir', required=True)
    cr.add_argument('--openmc-binary', required=True, help='OpenMC executable, full path')
    cr.add_argument('--cross-sections', help='cross_sections.xml (default '
                    '$OPENMC_CROSS_SECTIONS); its sha256 must be the exports\'')
    _site_args(cr, required=False)
    ce = csub.add_parser('export', help='fixed-source statepoint -> CE kernel npz + '
                         'manifest.json (one mesh)')
    ce.add_argument('--run-dir', required=True)
    ce.add_argument('--mesh', required=True, choices=CE_MESH_KEYS)
    ce.add_argument('--out-dir', required=True)
    ce.add_argument('--source-exports', nargs='+', default=None,
                    help='opt-in: the source export dirs at another path (their manifests must '
                         'be the spec\'s, by sha256)')
    cc = csub.add_parser('coverage', help='coverage preflight: projected no-kernel share and '
                         'the histories that bring it to the target')
    cc.add_argument('--exports', nargs='+', required=True, help='the source exports')
    cc.add_argument('--mesh', default='R1', choices=CE_MESH_KEYS)
    cc.add_argument('--pilot', help='a pilot kernel export dir (fixed-source export)')
    cc.add_argument('--particles', type=int, help='particles per batch of the production run')
    cc.add_argument('--rate', type=float, help='histories/s (default: the pilot run\'s)')
    cc.add_argument('--target', type=float, default=CE_COVERAGE_TARGET)
    cc.add_argument('--margin', type=float, default=CE_COVERAGE_MARGIN)
    cc.add_argument('--out-dir', required=True)
    isp = sub.add_parser('inject-spec', help='TASK-20261207-02 E4b: the injection source '
                         'record of an E4a i3 eigen export (TRIGA R1 or MSRE C2) -> '
                         'inject_spec.json',
                         description='Per energy group (0 the highest) the source terms, one per '
                         '(bin, absorber material) with a positive weighted absorber rate '
                         '(MSRE material 32 at PHI_32), their shares, the per-bin rates and '
                         'shares, the whole-absorber 50-bin spectrum, the paper-H seed and the '
                         'R-7 injection seeds. Exit 0 written, 2 on any error (an export without '
                         'the i3 tallies, a changed npz, other edges or absorbers).')
    isp.add_argument('--export', required=True, help='the E4a i3 eigen export directory')
    isp.add_argument('--out-dir', required=True, help='fresh output directory')
    ias = sub.add_parser('inject-assemble', help='TASK-20261207-02 E4b: InjectionColumns per '
                         'paper-H seed and pooled from CE injection exports',
                         description='Join the CE injection exports (fixed-source export of a '
                         'TRIGA injection run, tools/tfm_msre.py inject export) into the '
                         'InjectionColumns arrays in the npz layout of mg-inject-assemble: '
                         'seedNN/ and pooled/ each tfm_c_ce_injection_columns.npz + '
                         'manifest.json, P = tally / share per site, parts and seeds pooled by '
                         'expected histories per site; --groups i2 merges the upper two i3 '
                         'groups by rate; the index manifest.json last. Exit 0 written, 2 on '
                         'any error (a seed missing a group, parts from different specs).')
    ias.add_argument('--exports', nargs='+', required=True, help='CE injection export dirs')
    ias.add_argument('--groups', choices=INJECT_GROUP_SETS, default=INJECT_SET)
    ias.add_argument('--out-dir', required=True, help='fresh output directory')
    q = sub.add_parser('mg-gates', help='P6b: score the V7 or V8 gates of one campaign\'s '
                       'exports (no transport) -> gates.json, gates_arrays.npz, manifest.json; '
                       'exit 0 every gate passes, 1 a gate fails, 2 invalid')
    q.add_argument('--campaign-dir', required=True, help='campaign root (campaign.json, deck/, '
                   'eig_seed<N>/export, fixed_source/export_<mesh>)')
    q.add_argument('--config', required=True, help='the campaign YAML (its sha256 must equal '
                   'the campaign record)')
    q.add_argument('--out-dir', required=True, help='fresh output directory')
    nt = sub.add_parser('neutrality', help='P7b4 D3: neutrality runs (N0 on the P3 build, N1 on '
                        'the build of record) and the neutrality manifest')
    nsub = nt.add_subparsers(dest='nt_cmd', required=True)
    ng = nsub.add_parser('generate', help='run directory: the clean-base or born inputs copied '
                         'byte for byte (+ the opt-in line on the new build)')
    ng.add_argument('--inputs', required=True, choices=sorted(NEUTRALITY_INPUTS))
    ng.add_argument('--source-dir', required=True, help='directory holding the four inputs')
    ng.add_argument('--birth-inheritance', required=True, choices=('on', 'off', 'none'),
                    help='on/off: the build of record with the opt-in element true/false; '
                         'none: the P3 build (N0), no element')
    ng.add_argument('--build-record', help='the P7b2 build record (required unless none or '
                    f'--build necluster; its sha256 must be {BUILD_RECORD_SHA256[:12]}...)')
    ng.add_argument('--build', choices=('p7b2', NECLUSTER_BUILD_NAME), default=None,
                    help='which build of record the spec pins (default p7b2: the --build-record '
                         'build; necluster: the NECLUSTER_BUILD worker build of record; '
                         'refused with --birth-inheritance none, which is the P3 build)')
    ng.add_argument('--out-dir', required=True, help='fresh run directory')
    ng.add_argument('--label')
    nr = nsub.add_parser('run', help='pre-run check, tools/tfm_b.py run, post-run and attribute '
                         f'checks -> {NEUTRALITY_RUN}')
    nr.add_argument('--run-dir', required=True)
    nr.add_argument('--openmc-binary', required=True, help='OpenMC executable, full path')
    n0p = nsub.add_parser('n0', help='N0 host control: R-BANK and E against the clean base -> '
                          'n0.json')
    n0p.add_argument('--run-dir', required=True)
    n0p.add_argument('--clean-base', required=True, help='clean-base statepoint (d8c9a539...)')
    n0p.add_argument('--out-dir', required=True)
    nm = nsub.add_parser('manifest', help='D3 neutrality manifest from N0 and the four N1 runs')
    nm.add_argument('--n0', required=True, help='directory holding n0.json')
    for name in ('clean-off', 'clean-on', 'born-off', 'born-on'):
        nm.add_argument(f'--{name}', required=True, help=f'the {name} run directory')
    nm.add_argument('--clean-base', required=True, help='clean-base statepoint (d8c9a539...)')
    nm.add_argument('--born-reference', required=True,
                    help='P3 neutrality born statepoint (ea35cee7...)')
    nm.add_argument('--out-dir', required=True)
    er = sub.add_parser('eigen-rerun', help='P7b4 D2: the TFM-B P3 eigenvalue rerun on the build '
                        'of record through the unchanged tools/tfm_b_p3.py')
    esub = er.add_subparsers(dest='er_cmd', required=True)
    eg = esub.add_parser('generate', help='tfm_b_p3.py generate, the inputs check against the '
                         'reference run, the opt-in line and the spec rewrite')
    eg.add_argument('--deck-dir', required=True)
    eg.add_argument('--seed', type=int, required=True)
    eg.add_argument('--reference-run-dir', required=True,
                    help='the run whose run_info inputs_sha256 the regenerated inputs must equal '
                         '(reprov/eig_seed1)')
    eg.add_argument('--birth-inheritance', required=True, choices=('on', 'off'))
    eg.add_argument('--build-record', default=None, help='the P7b2 build record (required unless '
                    '--build necluster)')
    eg.add_argument('--build', choices=('p7b2', NECLUSTER_BUILD_NAME), default=None,
                    help='which build of record the spec pins (default p7b2: the --build-record '
                         'build; necluster: the NECLUSTER_BUILD worker build of record; '
                         'the two namings are exclusive, and necluster is never a fallback)')
    eg.add_argument('--out-dir', required=True, help='fresh run directory')
    eg.add_argument('--label')
    err = esub.add_parser('run', help='pre-run check, tfm_b_p3.py run, post-run and attribute '
                          'checks')
    err.add_argument('--run-dir', required=True)
    err.add_argument('--openmc-binary', required=True, help='OpenMC executable, full path')
    ee = esub.add_parser('export', help='copy-back check, tfm_b_p3.py export, the wrapper record')
    ee.add_argument('--run-dir', required=True)
    ee.add_argument('--out-dir', required=True, help='fresh export directory')
    ee.add_argument('--record', required=True, help='the wrapper record (new JSON file)')
    idk = sub.add_parser('inject-deck', help='TASK-20261207-02 E4a: a derived deck with B-10 added '
                         'to the absorber materials (TRIGA v0 Fuel 4672, 4694, 4716 at N; MSRE c3 '
                         'salt 11 at N, baskets 32 at PHI_32 N) for the derivative arm (R-9)')
    idk.add_argument('--deck', required=True, help='the base deck (reactors/TRIGA-OpenMC_v0 or '
                     'reactors/MSRE-OpenMC_c3, identified by sha256)')
    idk.add_argument('--absorber-density', type=float, required=True,
                     help='B-10 atom density N [atoms/(b cm)]')
    idk.add_argument('--out', required=True, help='fresh directory (never in reactors/): deck/ '
                     f'and {INJECT_DECK_JSON}')
    rp = sub.add_parser('eigen-replica', help=f'{H_TASK} P1a item 3: the TRIGA eigenvalue '
                        'replicas (seeds 1-20) on the cluster build with the site layer')
    rsub = rp.add_subparsers(dest='rp_cmd', required=True)
    rg = rsub.add_parser('generate', help='tfm_b_p3.py generate with the opt-ins, the inputs '
                         'check against the reference run, the opt-in line, the spec rewrite')
    rg.add_argument('--deck-dir', required=True)
    rg.add_argument('--seed', type=int, required=True,
                    help='by --budget: default 1..20 (p3, p3bt); h-1e5, h-5e4, h-2.5e4: p3/p3bt '
                         '1..20, 1..40, 1..80, ms/ms-r3blind 201..205, 201..210, 201..220; '
                         'h-pilot-*: 1001..1999; h-1e5-60: p3/p3bt 21..60 (ms none)')
    rg.add_argument('--reference-run-dir', required=True,
                    help='reprov/eig_seed1 (its run_info inputs_sha256)')
    rg.add_argument('--birth-inheritance', required=True, choices=('on', 'off'))
    rg.add_argument('--build', choices=('p7b2', NECLUSTER_BUILD_NAME, TACC_BUILD_NAME),
                    default=None, help='the build of record the spec pins (necluster for the runs '
                    'of record; tacc: the TACC_BUILD node build, TASK-20261121-03 P1t3, the TRIGA '
                    'runs of record once P1t4 passes)')
    rg.add_argument('--build-record', default=None, help='the P7b2 build record (with --build '
                    'p7b2 or no --build)')
    rg.add_argument('--tally-set', choices=('p3', 'p3bt') + MS_SETS + (WD_TALLY_SET,),
                    default='p3',
                    help='p3, p3bt (P1a); ms, ms-r3blind (P1d: the mesh series, budgets h-* '
                         'only); wd (TASK-20261207-02 E4a, R-9: p3bt with source points plus '
                         'the injection tallies and the B-10 derivative tallies, on the derived '
                         'deck of --wd-deck-record)')
    rg.add_argument('--source-points', action='store_true', help='separate source points at '
                    'every 10th batch after the inactive ones and the last batch: 60, 70, ..., '
                    '150 at the 150-batch budgets (default, h-*), 55 at the pilots (h-pilot-*)')
    rg.add_argument('--inject-tallies', choices=('i3',), default=None,
                    help='TASK-20261207-02 E4a (opt-in): add the injection tallies on R1 (born-type '
                         'absorption moments; absorber-material B-10 rate and 150-bin spectrum, '
                         'card E4 item 2, R-1, R-2) to the records\' set (--budget h-1e5, '
                         '--tally-set p3bt, --source-points); inputs otherwise byte-identical to '
                         'the base')
    rg.add_argument('--smoke', action='store_true',
                    help='TASK-20261207-02 E4a (opt-in; needs --budget h-1e5 and --tally-set '
                         'p3bt or wd): the smoke budget e4-smoke, 5000 x 12, 10 inactive, seed 1, '
                         'never of record')
    rg.add_argument('--wd-deck-record', default=None, metavar='FILE=SHA256',
                    help='E4a: the inject-deck record of the derived deck (--tally-set wd only; '
                         '--deck-dir is its deck/ directory)')
    rg.add_argument('--cross-sections', default=None,
                    help='E4a: the run library cross_sections.xml (default OPENMC_CROSS_SECTIONS; '
                         'sha256 must be the library of record), read for the B-10 table')
    rg.add_argument('--budget', choices=tuple(H_BUDGETS), default='default',
                    help='default (P1a: 10000 x 150, 50 inactive, seeds 1-20); P1d (card A1.2): '
                         'h-1e5, h-5e4, h-2.5e4 = P x 150, 50 inactive (p3/p3bt seeds 1..2e8/'
                         '(100 P), ms seeds 201..200 + 5e7/(100 P)); h-pilot-1e5, h-pilot-2.5e4 '
                         '= P x 55, 50 inactive (pilots, seeds 1001-1999, not of record); '
                         'h-1e5-60 (TASK-20261127-01): h-1e5 extended to 60 runs of record, '
                         'h-1e5\'s values, p3/p3bt seeds 21-60 only (1-20 stay under h-1e5)')
    rg.add_argument('--out-dir', required=True, help='fresh run directory')
    rg.add_argument('--label')
    rr = rsub.add_parser('run', help='site layer, tfm_b_p3.py run, post-run checks, run record '
                         '(optionally the export right after)')
    rr.add_argument('--run-dir', required=True)
    rr.add_argument('--openmc-binary', required=True, help='OpenMC executable, full path')
    _site_args(rr, required=True)
    rr.add_argument('--export-dir', help='export on this host right after the run (fresh dir)')
    rr.add_argument('--no-h5', action='store_true', help=f'{H_TASK} P1d: the export writes no '
                    'tfm_b_matrices.h5 (the npz only; for the large mesh-series exports)')
    re_ = rsub.add_parser('export', help='run-record check, tfm_b_p3.py export, '
                          f'{REPLICA_EXPORT}')
    re_.add_argument('--run-dir', required=True)
    re_.add_argument('--out-dir', required=True, help='fresh export directory')
    re_.add_argument('--no-h5', action='store_true', help='the npz only (P1d)')
    egp = sub.add_parser('eg-control', help=f'{H_TASK} P1a item 5: one-generation eigenvalue '
                         'control from a fixed-source run\'s source.h5')
    gsub = egp.add_subparsers(dest='eg_cmd', required=True)
    gg = gsub.add_parser('generate', help='eigenvalue, batches 1, inactive 0, no IFP, file '
                         'source = the fixed-source run\'s source.h5')
    gg.add_argument('--fs-run-dir', required=True, help='the fixed-source run directory')
    gg.add_argument('--out-dir', required=True)
    gg.add_argument('--particles', type=int, required=True)
    gg.add_argument('--seed', type=int, required=True)
    gg.add_argument('--birth-inheritance', required=True, choices=('on', 'off'))
    gg.add_argument('--build', choices=('p7b2', NECLUSTER_BUILD_NAME, TACC_BUILD_NAME),
                    default=None)
    gg.add_argument('--build-record', default=None)
    gg.add_argument('--label')
    gr = gsub.add_parser('run', help='site layer, tools/tfm_b.py run, run record')
    gr.add_argument('--run-dir', required=True)
    gr.add_argument('--openmc-binary', required=True)
    _site_args(gr, required=True)
    ge = gsub.add_parser('export', help=f'statepoint -> {EG_NPZ} + manifest.json')
    ge.add_argument('--run-dir', required=True)
    ge.add_argument('--out-dir', required=True)
    orp = sub.add_parser('offset-report', help=f'{H_TASK} P1a item 6: the P4 statistics, '
                         'decomposition and reading -> offset_report.json (exit 0 written, 2 '
                         'invalid)')
    orp.add_argument('--config', required=True, help='JSON or YAML: groups, eigen_slice, d3, '
                     'q_build')
    orp.add_argument('--out-dir', required=True)
    mgr = sub.add_parser('mg-reference', help=f'{H_TASK} P1d item 6: the V8 multigroup TFM '
                         'kernel against the exact continuous transport and diffusion responses '
                         f'per mesh and decade band -> {MG_REF_JSON} (exit 0 written, 2 invalid)')
    mgr.add_argument('--gates-dir', required=True, help='the V8 mg-gates record (p6b-r3/v8)')
    mgr.add_argument('--campaign-dir', required=True, help='its campaign root (p6a-r1/v8)')
    mgr.add_argument('--out-dir', required=True, help='fresh output directory')
    xc = sub.add_parser('compare-exports', help='P7b4 X0: every npz/h5 array of two TFM-B exports, '
                        'bitwise and class E -> x0.json')
    xc.add_argument('--new', required=True, help='the re-export')
    xc.add_argument('--old', required=True, help='the reference export')
    xc.add_argument('--out-dir', required=True)
    cl = sub.add_parser('classify', help='P7b4 N2: R-BANK and the array classification of the '
                        'opt-in off/on reruns against old -> classification.json')
    cl.add_argument('--old', required=True, help='old export (reprov seed 1, or X0 by its reading)')
    cl.add_argument('--off', required=True, help='rerun export, opt-in off')
    cl.add_argument('--on', required=True, help='rerun export, opt-in on')
    cl.add_argument('--reference-statepoint', required=True,
                    help='reprov seed-1 statepoint (a82e2592...)')
    cl.add_argument('--x0', required=True,
                    help='the X0 record (x0.json, required); old must follow its reading')
    cl.add_argument('--out-dir', required=True)
    cv = sub.add_parser('convention', help='P7b4 N3 and the D4 record: Delta and the 5-replica se '
                        'of k, beta, Lambda_TFM, Lambda_c^op, Lambda_IFP and K on A and R1, the '
                        'P3/P5 rerun rule and its verdict')
    cv.add_argument('--old', required=True)
    cv.add_argument('--off', required=True)
    cv.add_argument('--on', required=True)
    cv.add_argument('--replicas', nargs='+', required=True, help='the five reprov exports')
    cv.add_argument('--p1-off', required=True,
                    help='python -m msrnoise.tfm record of the off export')
    cv.add_argument('--p1-on', required=True,
                    help='python -m msrnoise.tfm record of the on export')
    cv.add_argument('--x0', required=True, help='x0.json')
    cv.add_argument('--n0', required=True, help='n0.json or its directory')
    cv.add_argument('--neutrality', required=True, help='the D3 neutrality manifest (or its dir)')
    cv.add_argument('--classification', required=True, help='classification.json (or its dir)')
    cv.add_argument('--claim-case', help='a P5 R1 run_tfm output dir (claim band, reported)')
    cv.add_argument('--out-dir', required=True)
    bl = sub.add_parser('build-link', help='P7b4 D5: the build-link record (P7c writes the record '
                        'of record), verified by msrnoise.tfm.validate.load_build_link')
    bl.add_argument('--build-record', required=True)
    bl.add_argument('--neutrality', required=True, help='the D3 neutrality manifest (or its dir)')
    bl.add_argument('--convention', required=True, help='the D4 convention record (or its dir)')
    bl.add_argument('--birth-inheritance', required=True, choices=('on', 'off'))
    bl.add_argument('--kernels', nargs='+', required=True, help='CE kernel export dirs to pin')
    bl.add_argument('--out-dir', required=True)
    args = p.parse_args(argv)
    if getattr(args, 'site', None) == TACC_SITE:
        try:        # a release without scripts/tacc_node_runner.py: refused before any output
            _tacc_refuse_absent()
        except ValueError as exc:
            print(f'tfm_c failed: {exc}', file=sys.stderr)
            return 2
    if args.cmd == 'mg-gates':
        try:
            out, ok = mg_gates(args.campaign_dir, args.config, args.out_dir,
                               sys.argv if argv is None else ['tfm_c.py'] + list(argv))
        except Exception as exc:  # invalid execution
            print(f'tfm_c failed: {type(exc).__name__}: {exc}', file=sys.stderr)
            return 2
        print(f'wrote {out}: {"every gate passes" if ok else "a gate FAILS"}')
        return 0 if ok else 1
    try:
        if args.cmd == 'mg-generate':
            seeds = None if not args.seeds else [int(x) for x in args.seeds.split(',') if x]
            out = mg_generate(args.config, args.root, seeds, args.particles, args.inactive,
                              args.active, args.label)
        elif args.cmd == 'mg-run':
            out = mg_run(args.run_dir, args.openmc_binary)
        elif args.cmd == 'mg-export':
            out = mg_export(args.run_dir, args.out_dir, write_h5=not args.no_h5)
        elif args.cmd == 'eigen-rerun':
            if args.er_cmd == 'generate':
                out = eigen_rerun_generate(args.deck_dir, args.seed, args.reference_run_dir,
                                           args.birth_inheritance, args.build_record,
                                           args.out_dir, args.label, args.build)
            elif args.er_cmd == 'run':
                out = eigen_rerun_run(args.run_dir, args.openmc_binary)
            else:
                out = eigen_rerun_export(args.run_dir, args.out_dir, args.record)
        elif args.cmd == 'inject-deck':
            out = inject_deck(args.deck, args.absorber_density, args.out)
        elif args.cmd == 'eigen-replica':
            if args.rp_cmd == 'generate':
                budget = args.budget
                if args.smoke:          # TASK-20261207-02 E4a: the smoke budget (opt-in)
                    _require(budget == E4_RECORD_BUDGET and args.tally_set in
                             (E4_RECORD_TALLY_SET, WD_TALLY_SET),
                             f'--smoke takes --budget {E4_RECORD_BUDGET} and --tally-set '
                             f'{E4_RECORD_TALLY_SET} or {WD_TALLY_SET} (card E4-A7)')
                    budget = next(iter(E4_SMOKE_BUDGETS))
                out = eigen_replica_generate(args.deck_dir, args.seed, args.reference_run_dir,
                                             args.birth_inheritance, args.out_dir, args.build,
                                             args.build_record, args.tally_set,
                                             args.source_points, args.label, budget,
                                             args.inject_tallies, args.cross_sections,
                                             args.wd_deck_record)
            elif args.rp_cmd == 'run':
                out = eigen_replica_run(args.run_dir, args.openmc_binary, **_site_kw(args),
                                        export_dir=args.export_dir, write_h5=not args.no_h5)
            else:
                out = eigen_replica_export(args.run_dir, args.out_dir, not args.no_h5)
        elif args.cmd == 'eg-control':
            if args.eg_cmd == 'generate':
                out = eg_generate(args.fs_run_dir, args.out_dir, args.particles, args.seed,
                                  args.birth_inheritance, args.build, args.build_record,
                                  args.label)
            elif args.eg_cmd == 'run':
                out = eg_run(args.run_dir, args.openmc_binary, **_site_kw(args))
            else:
                out = eg_export(args.run_dir, args.out_dir)
        elif args.cmd == 'mg-reference':
            out = mg_reference(args.gates_dir, args.campaign_dir, args.out_dir)
        elif args.cmd == 'offset-report':
            out = offset_report(args.config, args.out_dir)
        elif args.cmd == 'compare-exports':
            out = compare_exports(args.new, args.old, args.out_dir)
        elif args.cmd == 'classify':
            out = classify(args.old, args.off, args.on, args.reference_statepoint, args.out_dir,
                           args.x0)
        elif args.cmd == 'convention':
            out = convention(args.old, args.off, args.on, args.replicas, args.p1_off, args.p1_on,
                             args.x0, args.n0, args.neutrality, args.classification, args.out_dir,
                             args.claim_case)
        elif args.cmd == 'build-link':
            out = build_link(args.build_record, args.neutrality, args.convention,
                             args.birth_inheritance, args.kernels, args.out_dir)
        elif args.cmd == 'neutrality':
            if args.nt_cmd == 'generate':
                out = neutrality_generate(args.source_dir, args.inputs, args.out_dir,
                                          args.birth_inheritance, args.build_record, args.label,
                                          args.build)
            elif args.nt_cmd == 'run':
                out = neutrality_run(args.run_dir, args.openmc_binary)
            elif args.nt_cmd == 'n0':
                out = neutrality_n0(args.run_dir, args.clean_base, args.out_dir)
            else:
                out = neutrality_manifest(args.n0, {'clean_off': args.clean_off,
                                                    'clean_on': args.clean_on,
                                                    'born_off': args.born_off,
                                                    'born_on': args.born_on},
                                          args.clean_base, args.born_reference, args.out_dir)
        elif args.cmd == 'inject-spec':
            out = inject_spec(args.export, args.out_dir)
        elif args.cmd == 'inject-assemble':
            out = ce_inject_assemble(args.exports, args.out_dir, args.groups)
        elif args.cmd == 'fixed-source' and args.ce_cmd == 'generate' \
                and args.inject is not None:      # TASK-20261207-02 E4b (opt-in)
            _require(args.exports is None and args.source_exports is None and args.born is None
                     and not args.source_points and args.subset_sites is None
                     and args.from_source_points is None and args.subset_seed is None
                     and args.meshes == 'R1', '--inject takes --inject-spec, no source '
                     'exports, banks or subsets (and the mesh R1)')
            _require(args.inject_group is not None and args.inject_spec is not None,
                     '--inject needs --inject-group and --inject-spec')
            out = ce_inject_generate(args.inject_spec, args.inject_group, args.out_dir,
                                     args.particles, args.batches, args.seed,
                                     args.birth_inheritance, args.build_record, args.build,
                                     args.inject_part, args.inject_rerun, args.deck, args.label)
        elif args.cmd == 'fixed-source' and args.ce_cmd == 'export' \
                and _ce_spec_is_inject(args.run_dir):
            _require(args.mesh == 'R1' and args.source_exports is None, 'an injection run '
                     'exports mesh R1 and takes no --source-exports')
            out = ce_inject_export(args.run_dir, args.out_dir)
        elif args.cmd == 'fixed-source':
            if args.ce_cmd == 'generate':
                _require(args.inject_group is None and args.inject_spec is None
                         and args.inject_part == 0 and not args.inject_rerun
                         and args.deck is None, '--inject-group, --inject-spec, --inject-part, '
                         '--inject-rerun and --deck need --inject')
                out = ce_fs_generate(args.exports, args.out_dir,
                                     [m for m in args.meshes.split(',') if m], args.particles,
                                     args.batches, args.seed, args.label,
                                     args.birth_inheritance, args.build_record, args.build,
                                     args.source_exports, args.born, args.source_points,
                                     args.subset_sites, args.from_source_points,
                                     args.subset_seed)
            elif args.ce_cmd == 'run':
                if args.site is None:
                    _require(_site_args_unset(args), '--worker-index, --env-record, '
                             '--site-config-sha256, --cap-s, --prior-wall-s, --project-from, '
                             '--preflight-wait-s, --node-index, --job-preflight, '
                             '--job-preflight-sha256 and --packed need --site')
                    out = ce_fs_run(args.run_dir, args.openmc_binary, args.cross_sections)
                else:
                    _require(args.cross_sections is None, '--site runs use '
                             '$OPENMC_CROSS_SECTIONS (the pre-run check pins the library)')
                    out = ce_fs_site_run(args.run_dir, args.openmc_binary, **_site_kw(args))
            elif args.ce_cmd == 'export':
                out = ce_fs_export(args.run_dir, args.mesh, args.out_dir, args.source_exports)
            else:
                out = ce_fs_coverage(args.exports, args.out_dir, args.mesh, args.pilot,
                                     args.target, args.margin, args.particles, args.rate)
        elif args.cmd == 'mg-inject-assemble':
            out = inject_assemble(args.exports, args.out_dir, args.mesh)
        elif args.fs_cmd == 'generate':
            if args.inject_group is not None or args.campaign_dir is not None:
                _require(args.inject_group is not None and args.campaign_dir is not None
                         and args.export is None, '--inject-group needs --campaign-dir and '
                         'takes no --export')
                out = inject_generate(args.campaign_dir, args.config, args.inject_group,
                                      args.out_dir, args.label, args.particles, args.batches)
            else:
                _require(args.export is not None, 'the following arguments are required: '
                         '--export (or --inject-group with --campaign-dir)')
                out = fs_generate(args.export, args.out_dir, args.config, args.label,
                                  args.particles, args.batches)
        elif _spec_kind(args.run_dir) == 'injection':
            _require(args.mesh is None, 'an injection export carries every injection mesh: no '
                     '--mesh')
            out = inject_export(args.run_dir, args.out_dir)
        else:
            _require(args.mesh is not None, 'the following arguments are required: --mesh')
            out = fs_export(args.run_dir, args.mesh, args.out_dir)
    except Refused as exc:    # TASK-20261121-03 P1a: a run not started (cap gate, preflight)
        print(_site_message(f'tfm_c refused: {exc}', args), file=sys.stderr)
        return EXIT_REFUSED
    except Exception as exc:  # any invalid execution exits 2 (argparse errors do too)
        print(_site_message(f'tfm_c failed: {type(exc).__name__}: {exc}', args),
              file=sys.stderr)
        return 2
    print(f'wrote {out}')
    return 0


TOOL_SHA256 = P.sha256(__file__)

if __name__ == '__main__':
    sys.exit(main())
