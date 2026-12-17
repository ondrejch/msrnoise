"""The TRIGA diffusion surrogate against the TFM-C TRIGA kernels on R1's ten
z-layers -- card TASK-20261015-01, P9, as fixed by the card's "P9 addendum
(2026-11-11; planner, pre-results)" (owner: OQ-70 to OQ-75 defaults).

A common-cause comparison of two reductions of one CE model (the TFM-B P3
exports and the surrogate's plane tallies share the deck and the nuclear
data, on builds of one code base; seeds disjoint): it is not a validation,
and static agreement is not dynamic agreement. Every reading is reported;
only the validity checks V0-V6 are judged, and a failure stops for the owner
before any reading is written.

Subcommands (each writes a fresh --output-dir once, append-only; JSON
records, an npz where arrays exist, and manifest.json written last, the
completion marker):

  case       the layer case for run_tfm, written into the output directory
             (no YAML under configs/): from configs/tfm/triga_p3_R1.yaml
             (pinned) the blocks source (paths rewritten relative to the new
             file), frequency, threads, operator, verification
             (max_backward_error; identity with pk limited to modes [nu] and
             detectors [production], additivity {total: nu, parts:
             nu_L0..9}) and reporting.statistics; new regions layer_0..9
             (bin_range [100 i, 100 i + 100]), modes nu and nu_L0..9
             (production_scaling, types all), detectors production and
             production_L0..9 (absolute) and production_own,
             production_own_L0..9 (own), reporting.static_products true. Left
             out: variants, systematics, cross_mesh, spatial, wp5, claim_rule,
             register. The file loads with msrnoise.config.load_tfm_case
             (checked; its sha256 recorded). Run it with
             python -m msrnoise.workflows.run_tfm <dir>/case.yaml
             --output-dir <fresh> (12 threads, as R1 r2).
  surrogate  the surrogate kernels on the TFM run's own omega array: the P4c4
             CASMO-2 plane set (primary, the kernel of record recomputed),
             the CASMO-4 and CASMO-8 plane sets and P4b's record surrogate
             (history), each with static_state(s, 8), the D9 modes and
             detectors over R1's layers and the slab, the forward route, and
             write_kernel; one BLAS leg per invocation (--leg native |
             haswell, checked against OPENBLAS_CORETYPE). Judged: V1 (the
             recomputed CASMO-2 block ties to its record leg), V2 (the
             surrogate direct term).
  compare    the validity checks V0-V6 on the TFM layer run, the surrogate
             directory, the case directory and R1 r2, then (all passing) the
             readings R-a to R-h. V0 re-checks each surrogate kernel: its
             sha256 against surrogate.json, its set's sha256, the forward
             route, m = 8, and its V1 record-kernel sha256 against the leg's
             pin; the plane sets themselves are pinned by surrogate.
  counterfactual  (card TASK-20261015-01 P9c, addendum 2026-11-30; opt-in,
             the three subcommands above unchanged) on the P9 record (sha256
             pinned, V-c0): the adjoint-weighted reduction of the CASMO-2
             plane set (N, beta_eff by family in the operator and chi_delayed
             forms, Lambda), counterfactual (i) with each family's beta scaled
             to the TFM operator's pooled beta (5-replica mean) and (ii) with
             also v scaled to the TFM Lambda_c; their kernels, the whole-core
             ratio and phase, the 7 core diagonal pairs and the point-kinetics
             forms; judged V-c1..V-c5, C-0a, and on the native leg C-i and
             C-ii (|r - 1| <= 1.3e-2 on [0.01, 1] and [0.01, 316.2] rad/s).
             --leg haswell takes --native (the native record, V-c5).
  attribution  (card TASK-20261015-01 P9d1, addendum 2026-12-01; opt-in, the
             four subcommands above unchanged) the attribution of the two
             gaps P9c left open, from the five P9 TFM exports (case.yaml
             pins), the P9 per-replica operator parameters, the P9c native
             counterfactual record, the CASMO-2, -4, -8 z sets and the five
             P4c3 replicas (all sha256 pinned, V-a0): the beta gap left
             after the CASMO-4 delayed spectrum as radial x axial x
             multigeneration factors (3-D born-type fates over the 1-D
             one-generation fates on the neutron block without fission),
             the Lambda ratio as the chain F1 F2 F3c F3a F3b F4, the R1
             birth-radius signature, the side readings and the
             importance-proxy projection. Headlines are ratios of
             five-replica means, uncertainties the se of the per-replica
             factors; the 1-D tally uncertainty is not propagated. Judged
             V-a1..V-a5 (V-a4 on --leg haswell, which takes --native).

Exit codes: 0 done (every judged check passes); 1 a validity check failed,
the record written (compare: no readings); 2 invalid input or any other
error (a pin mismatch, a refusal, a non-fresh --output-dir included; no
manifest written).

Standalone: imports msrnoise (surrogate, config, tfm.compare,
tfm.frequency; tfm.validate inside counterfactual; flowing and
scipy.sparse.linalg inside attribution) and numpy/PyYAML;
only tools/surrogate_xz.py (P9d2) imports this file, tests aside.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import msrnoise
from msrnoise import config, surrogate as S
from msrnoise.tfm import compare as C
from msrnoise.tfm.frequency import REPORTING_OMEGA

TOOL = 'tools/surrogate_tfm.py'
REPO = Path(__file__).resolve().parents[1]
CARD = 'TASK-20261015-01 P9 (addendum 2026-11-11)'
EXIT_DONE, EXIT_FAIL, EXIT_INVALID = 0, 1, 2

WORDING = ('common-cause comparison of two reductions of one CE model (the TFM-B P3 exports '
           'and the surrogate plane tallies share deck ed421e66 and ENDF/B-VII.1 data '
           '2789cb61 on OpenMC builds of one code base; seeds disjoint, 1-5 and 2101-2105): '
           'not a validation; static agreement is not dynamic agreement')

# ---- the mapping (addendum, "Design") ---------------------------------------------------
N_LAYERS = 10
LAYERS = tuple((-40.0 + 6.0*i, -34.0 + 6.0*i) for i in range(N_LAYERS))   # surrogate z (cm)
BINS_PER_LAYER = 100                                                       # R1: 10 x 10 per iz
N_BINS = N_LAYERS*BINS_PER_LAYER
SLAB = N_LAYERS                       # index 10 of the mapped 11 x 11 block: the whole core
N_MAP = N_LAYERS + 1
MODE0 = 2*N_MAP                       # D9 modes: absorption g0 (11), g G-1 (11), fission (11)
DET0 = N_MAP                          # D9 detectors: flux g G-1 (11), fission rate (11)
CORE = tuple(range(3, N_LAYERS))      # layers 3-9 (>= 1e-2 of the static production)
REGION_IDS = tuple(f'layer_{i}' for i in range(N_LAYERS))
MODE_IDS = ('nu',) + tuple(f'nu_L{i}' for i in range(N_LAYERS))
DET_ABS = ('production',) + tuple(f'production_L{i}' for i in range(N_LAYERS))
DET_OWN = ('production_own',) + tuple(f'production_own_L{i}' for i in range(N_LAYERS))
NORMS = ('own', 'absolute')           # OQ-70: K / R_d0 primary, K reported beside it

# ---- pins (addendum facts 1, 7; P4c4 driver constants) ----------------------------------
R1_CONFIG = 'configs/tfm/triga_p3_R1.yaml'
R1_CONFIG_SHA256 = '054d03419aa5425da9ea3a4e4aaccbb14ca7a495f2ae7ba7a5101e3556ddb2d8'
R1_R2_DIR = '00runs/tfm_c/2026-10-09/p7c-r1/r2/R1'
R1_R2_NPZ_SHA256 = '67a2222c4b6c32b21370506e899311d89e2a1db486023aa6cf0671bce13c0198'
P4C4 = '00runs/wp2_surrogate/2026-11-10/p4c4'
P4B = '00runs/wp2_surrogate/2026-10-22/p4b'
PRIMARY = 'casmo-2'
# name: (surrogate set dir, set sha256, record kernel dir with {leg}, {leg: kernel sha256})
SETS = {
    'casmo-2': ('00runs/wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-2',
                '6395e95b580a07450b45ebcfd1920cc41af5bcb8280612f5aa19f3d5217aaa4e',
                P4C4 + '/{leg}/kernels/casmo-2_m8_forward',
                {'native': 'cff0afac4bd2ca9d696a4fbf5f2b4ddc7a3e88e3536c80f69c0d51c56f14fff4',
                 'haswell': 'ca4983c26104fd658d9126e622d5c29c1c79b7077a8b0b59833e5093b17460ea'}),
    'casmo-4': ('00runs/wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-4',
                '6ab4242b9d3eeabc402fc391725e8d0d0dcfe3bc14fed0846be014b559c3f29f',
                P4C4 + '/{leg}/kernels/casmo-4_m8_forward',
                {'native': '420e1067125b7c45a69bc7f3fae14f07ddd11919a39749d69d82693107a7a8f5',
                 'haswell': 'ab3cbd5ac581a214c0a67988a4548cf8a0231d89b44a4830eed35db4c2d96c43'}),
    'casmo-8': ('00runs/wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-8',
                '928517afe2ab189c0deada7affb4cfc78ffa70b7d4dfe5a300c790c3edc7b34e',
                P4C4 + '/{leg}/kernels/casmo-8_m8_forward',
                {'native': 'eba399f494d8bc20572a1ac24def18d37d1bb099b68f6faf57ca64fcdb9bef0c',
                 'haswell': 'a72579f69f949823c5b173d7e54882f05ca91ccc56ba0d37e110387bdb5831b6'}),
    'p4b_record_casmo-2': ('00runs/wp2_surrogate/2026-10-20/p3/export_record/surrogate_z_casmo-2',
                           'c483c2f8d2c8a6005f30821b448f78a8d2d62cbee02000fd02864968438ea7ee',
                           P4B + '/{leg}/kernels/casmo-2_m8_forward',
                           {'native': 'e0e0290e3f8b8ae6534f48d51a06aedde9723e24538df91d8837867b271c9157',
                            'haswell': '7a828dd554046c5ea11a5585d606dc69a3d002eff67299d6defa63ac483ee4eb'}),
}
SET_ROLES = {'casmo-2': 'primary (P4c4 kernel of record, recomputed)',
             'casmo-4': 'sensitivity (R-h)', 'casmo-8': 'sensitivity (R-h)',
             'p4b_record_casmo-2': 'history (R-h; P4b record surrogate)'}
K1_RECORD = P4C4 + '/{leg}/k1.json'
# {leg: k1.json sha256}, the P4c4 record files (= P4c4 manifest.json artifacts_sha256)
K1_SHA256 = {'native': '7eb0cc0745f72e7890aa67a5bf1f9d01f857feadeec908fd007283b4a91b49de',
             'haswell': '0df7e0cbcf2943427abcd2b2b46f5ee4bcf9ca809fd8ba7e03fdbc2989615fb6'}
M_CELLS = 8
LEGS = ('native', 'haswell')

# ---- tolerances (addendum, validity checks) ---------------------------------------------
V1_RTOL = 1e-10           # recomputed block vs record, abs-max per (omega, detector) over modes
V1_R0_RTOL = 1e-14
V1_OMEGA_RTOL = 1e-12     # record omegas located on the run grid by value
V1_N_COMMON = 9
V2_RTOL = 1e-13
V4_K_RTOL = 1e-8
V4_P_RTOL = 1e-12
V5_MAX = 2e-2
WALL_MAX_S = 3*3600.0     # stop for the owner (twice R1 r2's wall)
RSS_MAX_B = 16e9
CLASS_FINE, CLASS_COARSE = (2e-2, 2e-2), (1e-1, 1e-1)     # (max|g|, max|phi| [rad])
CLASSES = ('within 2 % and 0.02 rad', 'within 10 % and 0.1 rad', 'differs')
R_F = {'1e-2..1e-1': "below the surrogate's verified band (K1 at Omega_DC up to 2.15e-2)",
       '1e3..1e4': "above the surrogate's K1 band (Omega_G ends at 1e3)",
       '1e0..1e1': 'K1 reported 4.24e-3, no bound'}
K1_OMEGA_MAX = 1e3


class Refusal(Exception):
    """Invalid input or a pin mismatch: exit 2, no manifest."""


# ---- small helpers ----------------------------------------------------------------------
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def jsonable(x):
    """JSON data: numpy scalars and arrays to Python, non-finite floats to strings."""
    if isinstance(x, dict) or hasattr(x, 'items'):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else repr(v)
    if isinstance(x, complex):
        return [jsonable(x.real), jsonable(x.imag)]
    return x


def write_json(path: Path, obj) -> None:
    if path.exists():
        raise Refusal(f'{path} exists: records are append-only')
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(jsonable(obj), indent=1, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def fresh_dir(path) -> Path:
    """Create a fresh output directory; Refusal when it exists (append-only)."""
    p = Path(path)
    if p.exists():
        raise Refusal(f'--output-dir {p} exists: outputs are append-only, give a fresh one')
    p.mkdir(parents=True)
    return p


def rel(path, root) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def _git(tree: Path, *args) -> str | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        r = subprocess.run(['git', '-C', str(tree), *args], capture_output=True, text=True,
                           env=env, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def provenance(argv) -> dict:
    import scipy
    from msrnoise import synthesis
    tree = Path(__file__).resolve().parents[1]
    status = _git(tree, 'status', '--porcelain', '--untracked-files=no')
    src = Path(msrnoise.__file__).parent
    return dict(tool=TOOL, tool_sha256=sha256_file(__file__), tree=str(tree),
                head=_git(tree, 'rev-parse', 'HEAD'),
                dirty=None if status is None else bool(status),
                msrnoise_file=msrnoise.__file__, msrnoise_version=msrnoise.__version__,
                surrogate_sha256=sha256_file(src/'surrogate.py'),
                compare_sha256=sha256_file(src/'tfm'/'compare.py'),
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                host=platform.node(), blas_kernel=list(synthesis._blas_kernel()),
                threads={k: os.environ.get(k) for k in (
                    'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
                    'OPENBLAS_CORETYPE')},
                argv=list(argv), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def write_manifest(out: Path, sub: str, verdict: dict, argv, extra=None, card=CARD) -> dict:
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name != 'manifest.json')
    man = dict(kind=f'surrogate_tfm {sub} record', card=card, subcommand=sub,
               wording=WORDING, verdict=verdict,
               artifacts_sha256={str(p.relative_to(out)): sha256_file(p) for p in files},
               provenance=provenance(argv), **(extra or {}))
    write_json(out/'manifest.json', man)
    return man


def read_manifest(d: Path, what: str) -> dict:
    p = Path(d)/'manifest.json'
    if not p.is_file():
        raise Refusal(f'{what}: {p} is missing (no completed record)')
    man = json.loads(p.read_text())
    for name, sha in man.get('artifacts_sha256', {}).items():
        f = Path(d)/name
        if not f.is_file() or sha256_file(f) != sha:
            raise Refusal(f'{what}: {f} does not match its manifest sha256 (V0)')
    return man


# ======================================================================== case
def _rewrite(path: str, r1_dir: Path, out_dir: Path) -> str:
    p = Path(path)
    absolute = p if p.is_absolute() else Path(os.path.normpath(r1_dir/p))
    if not absolute.exists():
        raise Refusal(f'case: the pinned input {path} (resolved {absolute}) does not exist')
    return os.path.relpath(absolute, Path(os.path.abspath(out_dir)))


def _pins(block, r1_dir, out_dir):
    return [dict(id=x['id'], path=_rewrite(x['path'], r1_dir, out_dir), sha256=x['sha256'])
            for x in block]


def case_document(r1: dict, r1_dir, out_dir) -> dict:
    """The layer case (a dict) from the parsed R1 case of record: the copied
    blocks (pinned paths rewritten relative to out_dir), the new regions,
    modes, detectors and identity entries; everything else left out."""
    r1_dir, out_dir = Path(r1_dir), Path(out_dir)
    src = r1['source']
    fs = src['fixed_source']
    fixed = dict(id=fs['id'])
    if 'mesh' in fs:
        fixed['mesh'] = fs['mesh']
    fixed['replicas'] = _pins(fs['replicas'], r1_dir, out_dir)
    source = dict(kind=src['kind'], mesh=src['mesh'],
                  replicas=_pins(src['replicas'], r1_dir, out_dir), fixed_source=fixed,
                  gate_records=_pins(src['gate_records'], r1_dir, out_dir))
    ident = json.loads(json.dumps(r1['verification']['identity']))
    ident['pk'] = dict(ident['pk'], modes=['nu'], detectors=['production'])
    # owner 2026-11-11 (option C): lambda_conventions needs an eigenvalue-moment operator
    # (R1 r2's variants, left out here); R1 r2 holds that check and V4 ties the run to r2
    ident.pop('lambda_conventions', None)
    add = ident.get('additivity', {})
    ident['additivity'] = dict({k: v for k, v in add.items() if k != 'partitions'},
                               partitions=[dict(total='nu', parts=list(MODE_IDS[1:]))])
    regions = [dict(id=REGION_IDS[i], bin_range=[BINS_PER_LAYER*i, BINS_PER_LAYER*(i + 1)])
               for i in range(N_LAYERS)]
    modes = [dict(id='nu', kind='production_scaling')] + [
        dict(id=MODE_IDS[1 + i], kind='production_scaling', region=REGION_IDS[i])
        for i in range(N_LAYERS)]
    dets = []
    for ids, norm in ((DET_ABS, 'absolute'), (DET_OWN, 'own')):
        dets.append(dict(id=ids[0], kind='production', normalize=norm,
                         delayed_production='fission'))
        dets += [dict(id=ids[1 + i], kind='production', region=REGION_IDS[i], normalize=norm,
                      delayed_production='fission') for i in range(N_LAYERS)]
    return dict(
        name='triga_p3_R1_layers',
        description=('TRIGA K(omega) on mesh R1 per z-layer (card ' + CARD + '): the R1 case '
                     'of record (triga_p3_R1.yaml) restricted to the primary operator, with '
                     'ten layer regions, the uniform and per-layer nu modes and the whole-core '
                     'and per-layer production detectors (absolute and own); for the diffusion '
                     'surrogate comparison (' + WORDING + ').'),
        source=source,
        frequency=json.loads(json.dumps(r1['frequency'])),
        threads=r1['threads'],
        operator=json.loads(json.dumps(r1['operator'])),
        regions=regions, modes=modes, detectors=dets,
        verification=dict(max_backward_error=r1['verification']['max_backward_error'],
                          identity=ident),
        reporting=dict(statistics=json.loads(json.dumps(r1['reporting']['statistics'])),
                       static_products=True),
        outputs=dict(format='npz', dir='00runs/tfm_c/triga_p3_R1_layers'))


_UNSIGNED = re.compile(r'[0-9.][eE][0-9]')


def _floats(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _floats(v)
    elif isinstance(x, list):
        for v in x:
            yield from _floats(v)
    elif isinstance(x, float):
        yield x


def case_yaml(doc: dict) -> str:
    head = ('# Generated by ' + TOOL + ' case (card ' + CARD + '); do not edit.\n'
            '# Copied from ' + R1_CONFIG + ' (sha256 ' + R1_CONFIG_SHA256 + '): source\n'
            '# (paths relative to this file), frequency, threads, operator,\n'
            '# verification (pk: [nu] x [production]; additivity nu = sum nu_L0..9; no\n'
            '# lambda_conventions, owner 2026-11-11: R1 r2 holds it) and\n'
            '# reporting.statistics. New: regions layer_0..9, modes nu_L*, detectors\n'
            '# production_L*, production_own*, reporting.static_products. Run with 12 threads:\n'
            '# python -m msrnoise.workflows.run_tfm case.yaml --output-dir <fresh-dir>\n')
    for v in _floats(doc):                   # PyYAML would read 1.0e3 back as a string
        if _UNSIGNED.search(yaml.safe_dump(v)):
            raise Refusal(f'case: the float {v!r} would be written with an unsigned exponent')
    body = yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, width=100)
    return head + body


def cmd_case(a, argv) -> int:
    root = Path(a.root)
    r1_path = Path(a.r1_config) if a.r1_config else root/R1_CONFIG
    if not r1_path.is_file():
        raise Refusal(f'case: {r1_path} is missing')
    if sha256_file(r1_path) != R1_CONFIG_SHA256:
        raise Refusal(f'case: {r1_path} sha256 {sha256_file(r1_path)} is not the pinned '
                      f'{R1_CONFIG_SHA256} (V0)')
    r1 = config.load_yaml(r1_path)
    out = fresh_dir(a.output_dir)
    doc = case_document(r1, r1_path.parent, out)
    text = case_yaml(doc)
    path = out/'case.yaml'
    path.write_text(text)
    back = config.load_yaml(path)
    if back != doc:
        raise Refusal('case: the written YAML does not read back as the case built')
    loaded = config.load_tfm_case(path)
    kept = ['source', 'frequency', 'threads', 'operator', 'verification.max_backward_error',
            'verification.identity (pk modes [nu], detectors [production]; additivity '
            'replaced; lambda_conventions dropped, owner 2026-11-11 option C)',
            'reporting.statistics']
    left = [k for k in r1 if k not in doc] + [f'reporting.{k}' for k in r1.get('reporting', {})
                                              if k not in doc['reporting']]
    rec = dict(card=CARD, wording=WORDING, r1_config=rel(r1_path, root),
               r1_config_sha256=R1_CONFIG_SHA256, case_yaml_sha256=sha256_file(path),
               load_tfm_case=dict(sha256=loaded['sha256'],
                                  physics_sha256=loaded['physics_sha256']),
               copied=kept, left_out=left,
               new=dict(regions=list(REGION_IDS), modes=list(MODE_IDS),
                        detectors=list(DET_ABS + DET_OWN), static_products=True),
               run=('python -m msrnoise.workflows.run_tfm case.yaml --output-dir <fresh> '
                    'with OMP_NUM_THREADS = OPENBLAS_NUM_THREADS = MKL_NUM_THREADS = '
                    f'{doc["threads"]}'))
    write_json(out/'case.json', rec)
    write_manifest(out, 'case', dict(passed=True, exit_code=EXIT_DONE), argv,
                   dict(case_sha256=loaded['sha256']))
    print(f'case: {path} (load_tfm_case sha256 {loaded["sha256"]})')
    return EXIT_DONE


# =================================================================== surrogate
def windows(s) -> list:
    return list(LAYERS) + [S.slab_window(s)]


def thaw(x):
    if hasattr(x, 'items'):
        return {k: thaw(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [thaw(v) for v in x]
    return x


def check_d9(modes, dets, s, what) -> None:
    """The mapped indices hold the fission modes and fission-rate detectors
    on the layer windows and the slab, in layer order (descriptions)."""
    w = windows(s)
    for i in range(N_MAP):
        m, d = modes[MODE0 + i], dets[DET0 + i]
        if m['kind'] != 'fission' or tuple(m['window_z_cm']) != tuple(w[i]):
            raise Refusal(f'{what}: mode {MODE0 + i} is {m["name"]!r}, not the fission mode '
                          f'on z{list(w[i])}')
        if d['kind'] != 'fission_rate' or tuple(d['window_z_cm']) != tuple(w[i]):
            raise Refusal(f'{what}: detector {DET0 + i} is {d["name"]!r}, not the fission '
                          f'rate on z{list(w[i])}')


def direct_term(state, z_lo: float, wins) -> np.ndarray:
    """D_S[d, j] = sum over cells (centre) in W_d and W_j of sum_g
    (nu_sigma_f,g / k_FV) phi0_g dx: the neutrons the relative fission mode j
    adds in detector d's window at the fission instant (the TFM's direct
    term; the surrogate's fission-rate row has none)."""
    zc = z_lo + np.asarray(state.mesh.cell_centers, dtype=float)
    dx = np.asarray(state.mesh.cell_widths, dtype=float)
    dens = (np.asarray(state.nu_sigma_f_critical())*np.asarray(state.phi0)).sum(axis=0)*dx
    inside = np.array([(zc > w0) & (zc < w1) for (w0, w1) in wins])
    n = len(wins)
    D = np.zeros((n, n))
    for d in range(n):
        for j in range(n):
            both = inside[d] & inside[j]
            if both.any():
                D[d, j] = float(dens[both].sum())
    return D


def v2_direct(D, R0map) -> dict:
    """V2: layers D[d, d] = R0[d] (1e-13 relative), off-diagonal layer pairs
    exactly 0, D[d, slab] = R0[d] (1e-13) for every d."""
    lay = range(N_LAYERS)
    diag = [abs(D[d, d] - R0map[d])/abs(R0map[d]) for d in lay]
    off = [float(D[d, j]) for d in lay for j in lay if d != j]
    slab = [abs(D[d, SLAB] - R0map[d])/abs(R0map[d]) for d in range(N_MAP)]
    ok = max(diag) <= V2_RTOL and all(x == 0.0 for x in off) and max(slab) <= V2_RTOL
    return dict(rule=('V2: D_S[d, d] = R0[d] within 1e-13 relative for every layer; '
                      'off-diagonal layer pairs exactly 0; D_S[d, slab] = R0[d] within 1e-13'),
                diag_rel_max=max(diag), off_diagonal_abs_max=max(abs(x) for x in off),
                slab_rel_max=max(slab), passed=bool(ok))


def common_omegas(omega_rec, omega_run, rtol=V1_OMEGA_RTOL):
    """Index pairs (i_rec, i_run) of the record omegas found on the run grid
    BY VALUE (relative rtol); never by position."""
    pairs = []
    for i, w in enumerate(np.asarray(omega_rec, dtype=float)):
        hit = np.flatnonzero(np.abs(np.asarray(omega_run) - w) <= rtol*abs(w))
        if hit.size > 1:
            raise Refusal(f'the run grid holds the record omega {w!r} more than once')
        if hit.size:
            pairs.append((i, int(hit[0])))
    return pairs


def v1_tie(new, rec) -> dict:
    """V1: the recomputed block (modes 22-32, detectors 11-21) against the
    record kernel at the common omegas: e[w, d] = max_j |dK| / max_j |K_rec|;
    and R0 (all detectors) within 1e-14 relative."""
    pairs = common_omegas(rec.omega_rad_s, new.omega_rad_s)
    ir = [p[0] for p in pairs]
    iw = [p[1] for p in pairs]
    md = slice(MODE0, MODE0 + N_MAP)
    dt = slice(DET0, DET0 + N_MAP)
    a = np.asarray(new.K)[iw][:, dt, md]
    b = np.asarray(rec.K)[ir][:, dt, md]
    e = np.abs(a - b).max(axis=2)/np.abs(b).max(axis=2) if pairs else np.full((0, N_MAP), np.inf)
    r0 = np.abs(np.asarray(new.R0) - np.asarray(rec.R0))/np.abs(np.asarray(rec.R0))
    e_max = float(e.max()) if e.size else math.inf
    ok = len(pairs) == V1_N_COMMON and e_max <= V1_RTOL and float(r0.max()) <= V1_R0_RTOL
    return dict(rule=('V1: at the record omegas on the run grid (by value, 1e-12 relative; 9 '
                      'expected), e[w, d] = max over modes 22-32 |K - K_rec| / max over modes '
                      '|K_rec|, detectors 11-21, max <= 1e-10; R0 within 1e-14 relative (all '
                      'detectors); each leg against its own record leg'),
                n_common=len(pairs), common_omegas=[float(new.omega_rad_s[i]) for i in iw],
                record_kernel_sha256=rec.sha256, record_route=rec.route,
                record_m=rec.labels['operator']['m'],
                e_max=e_max, e_per_omega=e.max(axis=1) if e.size else [],
                R0_rel_max=float(r0.max()), passed=bool(ok))


def load_set(root: Path, name: str):
    path, sha, _, _ = SETS[name]
    s = S.read(root/path)
    if s.sha256 != sha:
        raise Refusal(f'surrogate set {name}: sha256 {s.sha256} is not the pinned {sha} (V0)')
    return s


def load_record_kernel(root: Path, name: str, leg: str):
    _, _, kpath, pins = SETS[name]
    k = S.read_kernel(root/kpath.format(leg=leg))
    if k.sha256 != pins[leg]:
        raise Refusal(f'record kernel {name} ({leg}): sha256 {k.sha256} is not the pinned '
                      f'{pins[leg]} (V0)')
    require_forward_m8(k, name, f'record kernel {name} ({leg})')
    return k


def require_forward_m8(k, name: str, what: str) -> None:
    """Refuse (exit 2) unless k is a forward m = 8 kernel of set `name`
    (shared by `surrogate` on the record kernels and by `compare` on the
    surrogate directory's kernels)."""
    if k.labels['surrogate_sha256'] != SETS[name][1] or k.route != 'forward' \
            or k.labels['operator']['m'] != M_CELLS:
        raise Refusal(f'{what}: not the forward m = 8 kernel of its set (V0)')


def tfm_omega(run_dir: Path):
    npz = Path(run_dir)/'tfm_kernel.npz'
    if not npz.is_file():
        raise Refusal(f'--tfm-run: {npz} is missing')
    with np.load(npz, allow_pickle=False) as z:
        w = np.array(z['omega'], dtype=float)
    return w, sha256_file(npz)


def check_leg(leg: str) -> None:
    core = os.environ.get('OPENBLAS_CORETYPE') or None
    if leg == 'haswell' and core != 'Haswell':
        raise Refusal('--leg haswell needs OPENBLAS_CORETYPE=Haswell in the environment')
    if leg == 'native' and core is not None:
        raise Refusal(f'--leg native needs OPENBLAS_CORETYPE unset (it is {core!r})')


def cmd_surrogate(a, argv) -> int:
    root = Path(a.root)
    check_leg(a.leg)
    omega, npz_sha = tfm_omega(Path(a.tfm_run))
    sets = {name: load_set(root, name) for name in SETS}
    recs = {name: load_record_kernel(root, name, a.leg) for name in SETS}
    out = fresh_dir(a.output_dir)
    record = dict(card=CARD, wording=WORDING, leg=a.leg, tfm_run=rel(a.tfm_run, root),
                  tfm_npz_sha256=npz_sha, omega_equals_reporting_grid=bool(
                      np.array_equal(omega, REPORTING_OMEGA)),
                  rule=('D9 modes and detectors over R1 layers [-40 + 6i, -34 + 6i] cm and the '
                        'slab; static_state(s, 8); forward route; omegas = the TFM run npz '
                        'omega; model_error copied from the record kernel'),
                  sets={})
    arrays = {'omega': omega}
    passed = True
    for name, s in sets.items():
        t0 = time.time()
        rk = recs[name]
        wins = windows(s)
        modes = S.default_modes(s, wins)
        dets = S.default_detectors(s, wins)
        st = S.static_state(s, M_CELLS)
        k = S.noise_kernel(s, st, modes, dets, omega, 'forward',
                           model_error=thaw(rk.labels['model_error']))
        if thaw(k.modes) != thaw(rk.modes) or thaw(k.detectors) != thaw(rk.detectors):
            raise Refusal(f'{name}: the recomputed modes or detectors differ from the record '
                          'kernel\'s')
        check_d9(k.modes, k.detectors, s, name)
        man = S.write_kernel(k, out/'kernels'/name)
        back = S.read_kernel(out/'kernels'/name)
        D = direct_term(st, float(s.z_edges_cm[0]), wins)
        R0map = np.asarray(k.R0)[DET0:DET0 + N_MAP]
        v1 = v1_tie(k, rk)
        v2 = v2_direct(D, R0map)
        judged = ['V2'] + (['V1'] if name == PRIMARY else [])
        ok = v2['passed'] and (v1['passed'] or name != PRIMARY)
        passed = passed and ok
        arrays[f'{name}__D_S'] = D
        arrays[f'{name}__R0_fission_rate'] = R0map
        record['sets'][name] = dict(
            role=SET_ROLES[name], set_dir=SETS[name][0], set_sha256=s.sha256,
            record_kernel=SETS[name][2].format(leg=a.leg), kernel_sha256=man['kernel_sha256'],
            read_back_bitwise=bool(np.array_equal(back.K, k.K)), k_fv=float(st.k),
            V1=v1, V2=v2, judged=judged, passed=bool(ok), seconds=time.time() - t0)
    np.savez(out/'surrogate.npz', **arrays)
    record['passed'] = bool(passed)
    write_json(out/'surrogate.json', record)
    code = EXIT_DONE if passed else EXIT_FAIL
    write_manifest(out, 'surrogate', dict(passed=bool(passed), exit_code=code), argv,
                   dict(leg=a.leg))
    for name, r in record['sets'].items():
        print(f'surrogate {a.leg} {name}: V1 e {r["V1"]["e_max"]:.3e} (n {r["V1"]["n_common"]}) '
              f'R0 {r["V1"]["R0_rel_max"]:.1e}; V2 {r["V2"]["passed"]}; judged {r["judged"]} '
              f'pass {r["passed"]}')
    return code


# ===================================================================== compare
def map_surrogate(K, R0, D) -> dict:
    """theta[omega, d, j] on the 11 x 11 block (layers 0-9, slab 10):
    absolute = K[:, 11 + d, 22 + j] + D[d, j]; own = absolute / R0[11 + d];
    the response parts (direct term removed) beside them."""
    K = np.asarray(K)
    blk = K[:, DET0:DET0 + N_MAP, MODE0:MODE0 + N_MAP]
    r0 = np.asarray(R0)[DET0:DET0 + N_MAP]
    absolute = blk + np.asarray(D)[None, :, :]
    return dict(absolute=absolute, own=absolute/r0[None, :, None],
                absolute_response=blk, own_response=blk/r0[None, :, None])


def region_bins(i: int) -> np.ndarray:
    return np.arange(N_BINS) if i == SLAB else np.arange(BINS_PER_LAYER*i, BINS_PER_LAYER*(i + 1))


def tfm_direct(prod) -> dict:
    """D_T[r, d, j]: production in R_d and R_j per replica (absolute) and over
    the production in R_d (own), from static_production_per_bin (R, 1000)."""
    prod = np.asarray(prod, dtype=float)
    R = prod.shape[0]
    Dab = np.zeros((R, N_MAP, N_MAP))
    own = np.zeros_like(Dab)
    for d in range(N_MAP):
        bd = set(region_bins(d).tolist())
        steady = prod[:, region_bins(d)].sum(axis=1)
        for j in range(N_MAP):
            both = np.array(sorted(bd & set(region_bins(j).tolist())), dtype=int)
            if both.size:
                Dab[:, d, j] = prod[:, both].sum(axis=1)
                own[:, d, j] = Dab[:, d, j]/steady
    return dict(absolute=Dab, own=own)


def tfm_block(z, norm: str) -> dict:
    """The TFM side on the 11 x 11 block, located by id: replica K (R, F, 11,
    11), the replica mean (stats_K_mean), the band half-width
    (stats_band_half_width) and se."""
    dids = [str(x) for x in z['detector_ids']]
    mids = [str(x) for x in z['mode_ids']]
    names = DET_OWN if norm == 'own' else DET_ABS
    try:
        di = [dids.index(names[1 + i] if i < SLAB else names[0]) for i in range(N_MAP)]
        mi = [mids.index(MODE_IDS[1 + j] if j < SLAB else MODE_IDS[0]) for j in range(N_MAP)]
    except ValueError as exc:
        raise Refusal(f'TFM run: a mapped detector or mode id is missing ({exc})') from None
    take = lambda key: np.asarray(z[key])[:, di][:, :, mi]          # noqa: E731
    K = np.asarray(z['K'])[:, :, di][:, :, :, mi]
    return dict(K=K, mean=take('stats_K_mean'), h=take('stats_band_half_width'),
                se=take('stats_K_se'), det_index=di, mode_index=mi)


def classify(g_max, phi_max, nan: bool) -> str:
    """R-a: inclusive edges; NaN is 'differs' (counted apart by the caller)."""
    if nan or not (math.isfinite(g_max) and math.isfinite(phi_max)):
        return CLASSES[2]
    if g_max <= CLASS_FINE[0] and phi_max <= CLASS_FINE[1]:
        return CLASSES[0]
    if g_max <= CLASS_COARSE[0] and phi_max <= CLASS_COARSE[1]:
        return CLASSES[1]
    return CLASSES[2]


def abs_max_error(theta, ref) -> float:
    """max |theta - ref| / max |ref| (abs-max denominator)."""
    den = float(np.abs(np.asarray(ref)).max())
    num = float(np.abs(np.asarray(theta) - np.asarray(ref)).max())
    return num/den if den > 0 else (0.0 if num == 0 else math.inf)


def k1_per_band(k1: dict) -> dict:
    """R-f: the surrogate's K1 error per decade band, max over the m = 8
    cases with omega in the closed band of max(e_a, e_b); bands above the
    last K1 omega (1e3) are marked unmeasured."""
    per_w = {}
    for key, c in k1['meshes']['8']['cases'].items():
        w = float(key.split()[0].split('=')[1])
        e = max(max(c['e_a']), max(c['e_b']))
        per_w[w] = max(per_w.get(w, 0.0), e)
    out = {}
    for lab, lo, hi in C.DEFAULT_BANDS:
        ws = [w for w in per_w if lo <= w <= hi]
        out[lab] = dict(k1_e_max=max(per_w[w] for w in ws) if ws else None,
                        k1_omegas=sorted(ws), unmeasured_above=hi > K1_OMEGA_MAX)
    return out


def pair_reading(theta, ref, h, omega, k1b=None) -> dict:
    """R-a and R-b of one pair (theta, ref, h on omega) per DEFAULT_BANDS band."""
    ce = C.complex_error(theta, ref)
    out = {}
    for lab, lo, hi in C.DEFAULT_BANDS:
        m = C.band_mask(omega, lo, hi)
        g, ph = ce['log_gain'][m], ce['phase_rad'][m]
        nan = bool(np.any(~np.isfinite(g)) or np.any(~np.isfinite(ph)) or ce['ref_zero'][m].any())
        gm = float(np.nanmax(np.abs(g))) if np.any(np.isfinite(g)) else math.nan
        pm = float(np.nanmax(np.abs(ph))) if np.any(np.isfinite(ph)) else math.nan
        cls = classify(gm, pm, nan)
        d = np.abs(np.asarray(theta)[m] - np.asarray(ref)[m])
        hh = np.asarray(h)[m]
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(hh > 0, d/np.where(hh > 0, hh, 1.0), np.where(d > 0, np.inf, 0.0))
        r = dict(cls=cls, nan=nan, max_abs_log_gain=gm, max_abs_phase_rad=pm,
                 exp_max_abs_log_gain=math.exp(gm) if math.isfinite(gm) else math.nan,
                 inside_band=bool(np.all(d <= hh)), max_diff_over_h=float(ratio.max()))
        if lab in R_F:
            r['flag'] = R_F[lab]
        if k1b is not None and cls != CLASSES[2]:
            kb = k1b[lab]
            thr = CLASS_FINE[0] if cls == CLASSES[0] else CLASS_COARSE[0]
            if kb['unmeasured_above']:
                r['k1_mark'] = 'no K1 value above 1e3 rad/s'
            elif kb['k1_e_max'] is not None and thr < kb['k1_e_max']:
                r['k1_mark'] = f'finer than K1 ({kb["k1_e_max"]:.3g} in this band)'
        out[lab] = r
    return out


def readings_set(th: dict, tf: dict, omega, k1b=None) -> dict:
    """R-a/R-b per pair (every pair of layers, the slab pair), R-c per
    detector, R-d counts; both normalizations."""
    out = {}
    for norm in NORMS:
        theta, ref, h = th[norm], tf[norm]['mean'], tf[norm]['h']
        pairs = {}
        for d in list(range(N_LAYERS)) + [SLAB]:
            js = range(N_LAYERS) if d < SLAB else [SLAB]
            for j in js:
                key = f'{d}/{j}' if d < SLAB else 'slab/slab'
                pairs[key] = dict(core=(d in CORE and j in CORE) or d == SLAB,
                                  diagonal=d == j,
                                  bands=pair_reading(theta[:, d, j], ref[:, d, j],
                                                     h[:, d, j], omega, k1b))
        rc = {}
        for lab, lo, hi in C.DEFAULT_BANDS:
            m = C.band_mask(omega, lo, hi)
            rc[lab] = {str(d): dict(core=d in CORE, e=abs_max_error(
                theta[m][:, d, list(CORE)], ref[m][:, d, list(CORE)]))
                for d in range(N_LAYERS)}
            rc[lab]['slab'] = dict(core=True, e=abs_max_error(theta[m][:, SLAB, SLAB],
                                                              ref[m][:, SLAB, SLAB]))
        out[norm] = dict(pairs=pairs, R_c=rc, R_d=reading_d(pairs))
    return out


def reading_d(pairs: dict) -> dict:
    """R-d: per band the core pairs (layers 3-9) in each class and inside the
    band, diagonal and off-diagonal apart; the slab pair separately."""
    out = {}
    for lab, _, _ in C.DEFAULT_BANDS:
        cnt = {}
        for kind in ('diagonal', 'off_diagonal'):
            cnt[kind] = {c: 0 for c in CLASSES}
            cnt[kind].update(n_nan=0, inside_band=0, n_pairs=0)
        for key, p in pairs.items():
            if key == 'slab/slab' or not p['core']:
                continue
            c = cnt['diagonal' if p['diagonal'] else 'off_diagonal']
            b = p['bands'][lab]
            c[b['cls']] += 1
            c['n_nan'] += int(b['nan'])
            c['inside_band'] += int(b['inside_band'])
            c['n_pairs'] += 1
        sb = pairs['slab/slab']['bands'][lab]
        cnt['slab'] = dict(cls=sb['cls'], inside_band=sb['inside_band'])
        out[lab] = cnt
    return out


def response_reading(th, tf, Dt, omega) -> dict:
    """R-e: R-a and R-b of the 7 diagonal core pairs with the direct term
    removed on both sides (h: the band half-width of K, the addendum fixes no
    other)."""
    out = {}
    for norm in NORMS:
        theta = th[f'{norm}_response']
        ref = tf[norm]['mean'] - Dt[norm].mean(axis=0)[None]
        out[norm] = {f'{d}/{d}': pair_reading(theta[:, d, d], ref[:, d, d],
                                               tf[norm]['h'][:, d, d], omega) for d in CORE}
    out['h'] = 'stats_band_half_width of K (direct term included), unchanged'
    return out


def hotelling_reading(th, tf, omega) -> dict:
    """R-g: Hotelling T2 per core pair at the 13 GATE_OMEGA (by value), R = 5,
    reported only, never a verdict."""
    out = {}
    names = [f'L{i}' for i in CORE]
    for norm in NORMS:
        core = list(CORE)
        rep = tf[norm]['K'][:, :, core][:, :, :, core]
        ref = th[norm][:, core][:, :, core]
        hb = C.hotelling_band(rep, ref, omega, shape_source='pooled', gated=False,
                              detectors=names, modes=names)
        out[norm] = dict(R=hb['R'], T2_critical=hb['T2_critical'], gated=hb['gated'],
                         reported_only_reasons=hb['reported_only_reasons'],
                         gate_omega=hb['gate_omega'], gate_omega_missing=hb['gate_omega_missing'],
                         per_observable={k: {kk: v[kk] for kk in ('gate_T2_max', 'n_rejected',
                                                                   'T2_max_all')}
                                         for k, v in hb['per_observable'].items()},
                         note='reported only (R = 5 < GATE_MIN_REPLICAS); no verdict')
    return out


# ---- compare: validity -------------------------------------------------------------------
def v3_tfm(man: dict) -> dict:
    """V3: run_tfm passed (exit 0); or (OQ-73) only kernel_check failed, only
    on layer observables, with production/nu inside every band."""
    gates = man.get('verification', {}).get('gates', {})
    failed = sorted(k for k, g in gates.items() if isinstance(g, dict) and g.get('pass') is False)
    out = dict(rule=('V3: run_tfm exit 0 (verification_passed); exit 1 caused only by '
                     'kernel_check on layer observables with production/nu inside its bands: '
                     'proceed and report (OQ-73)'),
               verification_passed=man.get('verification_passed'), failed_gates=failed)
    if man.get('verification_passed') is True and not failed:
        out.update(passed=True, route='exit 0')
        return out
    if failed != ['kernel_check']:
        out.update(passed=False, route='a gate other than kernel_check failed')
        return out
    kc = gates['kernel_check']
    over, worst = {}, {}
    for rep, pr in kc.get('per_replica', {}).items():
        for band in pr.get('bands', []):
            for obs, v in band.get('per_observable_max_rel', {}).items():
                worst[obs] = max(worst.get(obs, 0.0), v/band['rtol'])
                if v > band['rtol']:
                    over.setdefault(obs, []).append(dict(replica=rep, omega_max=band['omega_max'],
                                                         max_rel=v, rtol=band['rtol']))
    layer = re.compile(r'_L[0-9]$')
    non_layer = [o for o in over if not any(layer.search(p) for p in o.split('/'))]
    pn_ok = 'production/nu' in worst and worst['production/nu'] <= 1.0
    ok = bool(over) and not non_layer and pn_ok
    out.update(passed=ok, route='OQ-73 (kernel_check on layer observables only)' if ok
               else 'kernel_check failed outside the OQ-73 case',
               over_rtol=over, non_layer_over=non_layer, worst_over_rtol=worst,
               production_nu_inside=pn_ok)
    return out


def v4_tie(z, r2) -> dict:
    """V4: per replica (matched by label) whole-core (production, nu) within
    1e-8 relative abs-max over omega of R1 r2's K[:, :, 1, 0], and
    static_production_per_bin within 1e-12 relative."""
    la = [str(x) for x in z['replica_labels']]
    lb = [str(x) for x in r2['replica_labels']]
    if sorted(la) != sorted(lb):
        return dict(passed=False, reason=f'replica labels differ: {la} vs {lb}')
    dids, mids = [str(x) for x in z['detector_ids']], [str(x) for x in z['mode_ids']]
    d2, m2 = [str(x) for x in r2['detector_ids']], [str(x) for x in r2['mode_ids']]
    di, mi = dids.index('production'), mids.index('nu')
    di2, mi2 = d2.index('production'), m2.index('nu')
    per = {}
    for ia, lab in enumerate(la):
        ib = lb.index(lab)
        a = np.asarray(z['K'])[ia, :, di, mi]
        b = np.asarray(r2['K'])[ib, :, di2, mi2]
        pa = np.asarray(z['static_production_per_bin'])[ia]
        pb = np.asarray(r2['static_production_per_bin'])[ib]
        per[lab] = dict(K_rel=abs_max_error(a, b), P_rel=abs_max_error(pa, pb))
    km = max(v['K_rel'] for v in per.values())
    pm = max(v['P_rel'] for v in per.values())
    return dict(rule=('V4: per replica (by label) max_w |K - K_r2| / max_w |K_r2| on '
                      '(production, nu) <= 1e-8; static_production_per_bin abs-max relative '
                      '<= 1e-12'), per_replica=per, K_rel_max=km, P_rel_max=pm,
                passed=bool(km <= V4_K_RTOL and pm <= V4_P_RTOL))


def layer_shares(prod) -> np.ndarray:
    """P_T,i: the replica mean of the layer production share."""
    prod = np.asarray(prod, dtype=float)
    sh = np.stack([prod[:, region_bins(i)].sum(axis=1) for i in range(N_LAYERS)], axis=1)
    return (sh/prod.sum(axis=1)[:, None]).mean(axis=0)


def v5_mapping(R0map, shares) -> dict:
    """V5: max_i |R0_S[11 + i] - P_T,i| / max_i P_T,i <= 2e-2."""
    r0 = np.asarray(R0map)[:N_LAYERS]
    e = float(np.abs(r0 - shares).max()/np.abs(shares).max())
    return dict(rule='V5: max_i |R0_S[11 + i] - P_T,i| / max_i P_T,i <= 2e-2', e=e,
                R0_S=r0, P_T=shares, passed=bool(e <= V5_MAX))


def v6_grid(omega_t, omega_s) -> dict:
    try:
        grid = C.check_grids(omega_t, omega_s)
        ok = True
    except C.OmegaGridMismatch as exc:
        grid, ok = str(exc), False
    rep = bool(np.array_equal(omega_t, REPORTING_OMEGA))
    same = bool(np.array_equal(omega_t, omega_s))
    return dict(rule=('V6: check_grids(omega_TFM, omega_S) passes; omega_TFM == REPORTING_OMEGA '
                      'and omega_S == omega_TFM bitwise'), check_grids=grid,
                tfm_equals_reporting=rep, surrogate_equals_tfm=same,
                passed=bool(ok and rep and same))


def cmd_compare(a, argv) -> int:
    root = Path(a.root)
    run, sdir, cdir = Path(a.tfm_run), Path(a.surrogate), Path(a.case)
    r2dir = Path(a.r1_r2) if a.r1_r2 else root/R1_R2_DIR
    # V0: pins and record integrity (exit 2 on a mismatch)
    cman = read_manifest(cdir, 'case')
    sman = read_manifest(sdir, 'surrogate')
    tman_p = run/'manifest.json'
    if not tman_p.is_file():
        raise Refusal(f'--tfm-run: {tman_p} is missing (run_tfm exit 2 or not run)')
    tman = json.loads(tman_p.read_text())
    npz = run/'tfm_kernel.npz'
    if sha256_file(npz) != tman.get('artifacts_sha256', {}).get('tfm_kernel.npz'):
        raise Refusal('TFM run: tfm_kernel.npz does not match its manifest sha256 (V0)')
    case = config.load_tfm_case(cdir/'case.yaml')
    if case['sha256'] != tman.get('case_sha256') or case['sha256'] != cman.get('case_sha256'):
        raise Refusal(f'TFM run: case_sha256 {tman.get("case_sha256")} is not the case '
                      f'{case["sha256"]} (V0)')
    r2npz = r2dir/'tfm_kernel.npz'
    if sha256_file(r2npz) != R1_R2_NPZ_SHA256:
        raise Refusal(f'R1 r2: {r2npz} sha256 is not the pinned {R1_R2_NPZ_SHA256} (V0)')
    srec = json.loads((sdir/'surrogate.json').read_text())
    leg = srec['leg']
    k1p = root/K1_RECORD.format(leg=leg)
    if leg not in K1_SHA256 or sha256_file(k1p) != K1_SHA256[leg]:
        raise Refusal(f'K1 record: {k1p} sha256 is not the pinned {K1_SHA256.get(leg)} (V0)')
    k1 = json.loads(k1p.read_text())
    kernels = {}
    for name in SETS:
        k = S.read_kernel(sdir/'kernels'/name)
        if k.sha256 != srec['sets'][name]['kernel_sha256'] or k.labels['surrogate_sha256'] \
                != SETS[name][1]:
            raise Refusal(f'surrogate kernel {name}: sha256 differs from its record (V0)')
        require_forward_m8(k, name, f'surrogate kernel {name}')
        pin, got = SETS[name][3][leg], srec['sets'][name]['V1']['record_kernel_sha256']
        if got != pin:
            raise Refusal(f'surrogate record {name} ({leg}): V1 record_kernel_sha256 {got} is '
                          f'not the pinned {pin} (V0)')
        kernels[name] = k
    out = fresh_dir(a.output_dir)
    with np.load(npz, allow_pickle=False) as zf, np.load(r2npz, allow_pickle=False) as rf, \
            np.load(sdir/'surrogate.npz', allow_pickle=False) as sf:
        z = {k: zf[k] for k in zf.files}
        r2 = {k: rf[k] for k in ('K', 'replica_labels', 'detector_ids', 'mode_ids',
                                 'static_production_per_bin')}
        snpz = {k: sf[k] for k in sf.files}
    omega = np.asarray(z['omega'], dtype=float)
    # V1, V2 (from the surrogate record; V2 recomputed from its arrays)
    v2 = {name: v2_direct(snpz[f'{name}__D_S'], snpz[f'{name}__R0_fission_rate'])
          for name in SETS}
    v1 = srec['sets'][PRIMARY]['V1']
    prod = np.asarray(z['static_production_per_bin'])
    shares = layer_shares(prod)
    validity = dict(
        V0=dict(passed=True, case_sha256=case['sha256'], r1_r2_npz_sha256=R1_R2_NPZ_SHA256,
                tfm_npz_sha256=sha256_file(npz), surrogate_manifest=rel(sdir/'manifest.json', root),
                k1_record=rel(k1p, root), k1_sha256=sha256_file(k1p)),
        V1=dict(v1, judged_on=PRIMARY, leg=leg),
        V2=dict(passed=all(v['passed'] for v in v2.values()), per_set=v2),
        V3=v3_tfm(tman),
        V4=v4_tie(z, r2),
        V5=dict(v5_mapping(snpz[f'{PRIMARY}__R0_fission_rate'], shares), judged_on=PRIMARY,
                reported={n: v5_mapping(snpz[f'{n}__R0_fission_rate'], shares)['e']
                          for n in SETS if n != PRIMARY}),
        V6=dict(v6_grid(omega, np.asarray(kernels[PRIMARY].omega_rad_s)),
                per_set={n: bool(np.array_equal(kernels[n].omega_rad_s, omega)) for n in SETS}),
        budget=dict(rule='stop for the owner: TFM wall <= 3 h and peak RSS <= 16 GB',
                    wall_time_s=tman.get('wall_time_s'), peak_rss_bytes=tman.get('peak_rss_bytes'),
                    passed=bool((tman.get('wall_time_s') or math.inf) <= WALL_MAX_S
                                and (tman.get('peak_rss_bytes') or math.inf) <= RSS_MAX_B)))
    validity['V6']['passed'] = bool(validity['V6']['passed']
                                    and all(validity['V6']['per_set'].values()))
    passed = all(v['passed'] for v in validity.values())
    rec = dict(card=CARD, wording=WORDING, leg=leg, tfm_run=rel(run, root),
               surrogate=rel(sdir, root), case=rel(cdir, root), r1_r2=rel(r2dir, root),
               validity=validity, passed=bool(passed))
    if not passed:
        rec['readings'] = None
        rec['stop'] = 'a validity check failed: stop for the owner, no reading reported'
        write_json(out/'compare.json', rec)
        write_manifest(out, 'compare', dict(passed=False, exit_code=EXIT_FAIL), argv)
        print('compare: validity failed: ' + ', '.join(k for k, v in validity.items()
                                                       if not v['passed']))
        return EXIT_FAIL
    tf = {norm: tfm_block(z, norm) for norm in NORMS}
    Dt = tfm_direct(prod)
    mean_check = {norm: abs_max_error(tf[norm]['K'].mean(axis=0), tf[norm]['mean'])
                  for norm in NORMS}
    k1b = k1_per_band(k1)
    arrays = dict(omega=omega, D_T_absolute=Dt['absolute'], D_T_own=Dt['own'],
                  P_T_layer_share=shares)
    for norm in NORMS:
        arrays[f'tfm_mean_{norm}'] = tf[norm]['mean']
        arrays[f'tfm_h_{norm}'] = tf[norm]['h']
    readings = {}
    for name, k in kernels.items():
        th = map_surrogate(k.K, k.R0, snpz[f'{name}__D_S'])
        for key, v in th.items():
            arrays[f'{name}__theta_{key}'] = v
        rs = readings_set(th, tf, omega, k1b if name == PRIMARY else None)
        if name == PRIMARY:
            readings[name] = dict(role=SET_ROLES[name], **rs,
                                  R_e=response_reading(th, tf, Dt, omega),
                                  R_g=hotelling_reading(th, tf, omega))
        else:                                           # R-h: R-c and R-d only
            readings[name] = dict(role=SET_ROLES[name],
                                  **{norm: dict(R_c=rs[norm]['R_c'], R_d=rs[norm]['R_d'])
                                     for norm in NORMS})
    rec.update(readings=readings, k1_per_band=k1b, stats_mean_vs_replica_mean=mean_check,
               primary_normalization='own (K / R_d0; OQ-70), absolute K beside it',
               mapping=dict(layers_cm=[list(w) for w in LAYERS], core_layers=list(CORE),
                            surrogate_modes=f'{MODE0}..{MODE0 + N_MAP - 1}',
                            surrogate_detectors=f'{DET0}..{DET0 + N_MAP - 1}',
                            tfm_modes=list(MODE_IDS), tfm_detectors=dict(
                                absolute=list(DET_ABS), own=list(DET_OWN))))
    np.savez(out/'compare.npz', **arrays)
    write_json(out/'compare.json', rec)
    write_manifest(out, 'compare', dict(passed=True, exit_code=EXIT_DONE), argv)
    p = readings[PRIMARY]['own']['R_d']
    print('compare: validity V0-V6 pass; R-d (own, core diagonal) per band: ' + '; '.join(
        f'{lab}: ' + '/'.join(str(p[lab]['diagonal'][c]) for c in CLASSES) for lab in p))
    return EXIT_DONE


# ============================================================== counterfactual
# Card TASK-20261015-01, addendum 2026-11-30 "P9c" (owner: OQ-82 to OQ-89 defaults).
CARD_P9C = 'TASK-20261015-01 P9c (addendum 2026-11-30)'
P9_RECORD = '00runs/wp2_surrogate/2026-11-12/p9'
# addendum fact 1 (pins; V-c0)
P9_MANIFEST_SHA256 = '1f73f3dde96ee187354ff325d56a50d193648324f9666a5d208cba0b6f5c17c4'
P9_TFM_MANIFEST_SHA256 = 'bdfb97947224e9203bcb874ba5ad558638a1d48b2ae9b1dbd70ef7bd355169b2'
P9_TFM_NPZ_SHA256 = 'f33a88d227f41e8285d9a5b765da9e61e5cf50132d6c156e48895ad381e5b60a'
P9_CASE_YAML_SHA256 = '72403bfb27c70f73de2d550de954716dcc919e07341d539ba59d9ddc2c26663e'
P9_CASMO2_KERNEL_SHA256 = {
    'native': '18021b88d6890da56b94ecbd9ed6131e5e5c04a70df80bbddf878671fe300469',
    'haswell': '450525903fddf758f14d89ef0946732a76fc5bf687c4456fae74b113f10d80ed'}
P9_COMPARE_NPZ_SHA256 = {
    'native': '09877efcbbac7d201ee7a3053bde3c3526dff0bf2a7ff4e0e1973900b0f00818',
    'haswell': '10c23cd63e0b4d48bbef5f48649e9bd2beff4740d17a236f247b7f287264ae6d'}
N_REPLICAS = 5
CF_NAMES = ('base', 'beta', 'beta_lambda')
CF_ROLES = {'base': 'the CASMO-2 plane set of record, unmodified (C-0a)',
            'beta': "(i): each family's beta scaled so beta_eff,i = beta_T,i",
            'beta_lambda': '(ii): (i) and every 1/v divided by g so Lambda = Lambda_T'}
CF_REPORTED_SETS = ('casmo-4', 'casmo-8', 'p4b_record_casmo-2')   # OQ-86: reductions only
# validity (judged; a failure writes no readings, exit 1)
CF_N_TOL = 1e-12              # V-c1 |N - 1|
CF_FORM_RTOL = 1e-8           # V-c2 operator form against the chi_delayed form
CF_TARGET_RTOL = 1e-10        # V-c3
CF_STATIC_I_K_RTOL = 1e-10    # V-c4 (i) against base: k
CF_STATIC_I_P_RTOL = 1e-9     # V-c4 (i) against base: phi0, psi0 (abs-max relative)
CF_STATIC_II_RTOL = 1e-14     # V-c4 (ii) against (i): k, phi0, psi0
CF_LEG_RTOL = 1e-9            # V-c5 r relative (Haswell against native)
CF_LEG_PHASE_ABS = 1e-9       # V-c5 phi absolute [rad]
# acceptance (judged on the native leg; OQ-83)
CF_TOL = 1.3e-2               # |r - 1| <= CF_TOL, edges inclusive
CF_RANGE_I = (1e-2, 1.0)      # C-i: 21 grid points
CF_RANGE_II = (1e-2, 10**2.5)  # C-ii: 46 grid points (316.2 rad/s = 10^2.5)
CF_N_I, CF_N_II = 21, 46
CF_OMEGA_RTOL = 1e-12         # omegas located on the run grid by value
TABLE_EXPONENTS = (-2.0, -1.0, 0.0, 0.5, 1.0, 1.4, 1.5, 2.0, 2.5, 3.0, 3.4, 4.0)
PK_FORM = ('production_scaling', 'production')     # OQ-84: (1 + s Lambda)/D
CF_DEFINITIONS = {
    'N': ('<psi0, chi_p (1 - B_h) ns phi0> + sum_i <psi0_C,i, sum_h beta_ih ns_h phi0_h>, '
          'dx-weighted over cells, summed over groups; ns = nu_sigma_f_critical(); computed, '
          'never assumed 1'),
    'beta_eff': 'beta_eff,i = <psi0_C,i, sum_h beta_ih ns_h phi0_h> / N (operator form)',
    'beta_eff_chi': 'beta_eff,i^chi = <psi0, chi_d,i sum_h beta_ih ns_h phi0_h> / N (cross-form)',
    'Lambda': "Lambda = <psi0, phi0 / v> / N, v per cell from cell_arrays; share by group",
    'beta_production_weighted': 'sum_h beta_ih int ns_h phi0_h dx / sum_h int ns_h phi0_h dx',
    'targets': ('beta_T,i = mean over the 5 replicas of the TFM operator beta_by_family[i] '
                '(psi^T G_f x0 / k); Lambda_T = mean of Lambda_c_s; lambda_T,i = mean of the '
                "exports' decay_constant_per_s (OQ-82)"),
    'ifp': ('pk_parameters_ifp per export (beta_f = beta_IFP x family fractions, Lambda_c,IFP = '
            'k_combined Lambda_IFP), mean and sample se (ddof 1, / sqrt 5) over the 5 replicas'),
    'counterfactual_i': ('f_i = beta_T,i / beta_eff,i(base); beta -> beta * f[:, None] (every '
                         'fissioning group; prompt fission follows as 1 - sum_i beta_ih inside '
                         'the operator; chi_delayed, lambda_, nu_sigma_f, v unchanged)'),
    'counterfactual_ii': ('g = Lambda(i) / Lambda_T; v -> v(base) * g (uniform over groups and '
                          'regions; every 1/v divided by g)'),
    'kernels': ("static_state(set, 8), default_modes and default_detectors on the windows, "
                "noise_kernel(..., omega of the TFM run, 'forward', model_error = the P4c4 "
                'record kernel labels), direct_term, map_surrogate'),
    'ratio': ('r(w) = |theta[w, 10, 10]| / |ref[w, 10, 10]|, phi(w) = angle(theta / ref), own '
              'normalization (K / R_d0, OQ-70), ref = the TFM stats_K_mean (tfm_block own); the 7 '
              'diagonal core layer pairs (layers 3-9) the same way'),
    'pk': ("compare.pk_transfer('production_scaling', 'production'): (1 + s Lambda)/D, "
           'D = s Lambda + sum_f beta_f s/(lambda_f + s) (OQ-84); self error |K|/|PK| - 1'),
    'fraction_removed': '(r_base - r_cf) / (r_base - 1)',
}


def _rel_absmax(a, b) -> float:
    """max |a - b| / max |b| (abs-max denominator)."""
    return abs_max_error(a, b)


def reduction(s, st, m: int = M_CELLS) -> dict:
    """The adjoint-weighted point-kinetics reduction of a 'z' set and its
    static state (addendum, "Definitions"): N, beta_eff by family in the
    operator form and the chi_delayed cross-form, Lambda with its share by
    group, the production-weighted beta, chi_delayed and the distinct
    chi_prompt columns. Inner products are dx-weighted over cells and
    summed over groups; N is computed, never assumed 1."""
    ca = s.cell_arrays(m, st.problem['u'])
    v = np.asarray(ca['v'], dtype=float)
    dx = np.asarray(st.mesh.cell_widths, dtype=float)
    if not (np.array_equal(v, np.asarray(st.problem['v'], dtype=float))
            and np.array_equal(np.asarray(ca['mesh'].cell_widths, dtype=float), dx)):
        raise Refusal('reduction: the state is not on the set\'s cell_arrays (v or mesh differ)')
    ns = np.asarray(st.nu_sigma_f_critical(), dtype=float)            # (G, n)
    phi = np.asarray(st.phi0, dtype=float)                             # (G, n)
    psi = np.asarray(st.psi0, dtype=float)                             # (G, n)
    psi_c = np.asarray(st.psi0_C, dtype=float)                         # (C, n)
    chi_p = np.asarray(ca['chi_prompt'], dtype=float)                  # (G, n)
    beta = np.asarray(s.beta, dtype=float)                             # (C, G)
    chi_d = np.asarray(s.chi_delayed, dtype=float)                     # (C, G)
    fis = ns*phi                                                       # (G, n)
    prompt = chi_p*((1.0 - beta.sum(axis=0))[:, None]*fis).sum(axis=0)[None, :]
    dprod = beta@fis                                                   # (C, n)
    num_c = (psi_c*dprod*dx[None, :]).sum(axis=1)                      # (C,)
    num_chi = np.array([(psi*chi_d[i][:, None]*dprod[i][None, :]*dx[None, :]).sum()
                        for i in range(beta.shape[0])])
    N = float((psi*prompt*dx[None, :]).sum()) + float(num_c.sum())
    beff = num_c/N
    beff_chi = num_chi/N
    lam_g = (psi*phi/v*dx[None, :]).sum(axis=1)                        # (G,)
    Lam = float(lam_g.sum())/N
    prod_g = (fis*dx[None, :]).sum(axis=1)
    beta_pw = (beta@prod_g)/float(prod_g.sum())
    form = float(np.abs(beff - beff_chi).max()/np.abs(beff).max())
    return dict(set_sha256=s.sha256, k_fv=float(st.k), N=N, N_minus_1=N - 1.0,
                beta_eff_by_family=beff, beta_eff=float(beff.sum()),
                beta_eff_chi_by_family=beff_chi, beta_eff_chi=float(beff_chi.sum()),
                form_rel=form, Lambda_s=Lam, Lambda_share_by_group=lam_g/float(lam_g.sum()),
                beta_production_weighted_by_family=beta_pw,
                beta_production_weighted=float(beta_pw.sum()),
                lambda_per_s=np.asarray(s.lambda_, dtype=float), chi_delayed=chi_d,
                chi_prompt_distinct_columns=np.unique(chi_p.T, axis=0))


def cf_kernel(s, st, rk, omega, what: str):
    """The forward m = 8 kernel of set s on the windows, model_error from
    the record kernel rk; the modes and detectors must be rk's."""
    wins = windows(s)
    modes = S.default_modes(s, wins)
    dets = S.default_detectors(s, wins)
    k = S.noise_kernel(s, st, modes, dets, omega, 'forward',
                       model_error=thaw(rk.labels['model_error']))
    if thaw(k.modes) != thaw(rk.modes) or thaw(k.detectors) != thaw(rk.detectors):
        raise Refusal(f'{what}: the modes or detectors differ from the record kernel\'s')
    check_d9(k.modes, k.detectors, s, what)
    D = direct_term(st, float(s.z_edges_cm[0]), wins)
    return k, D


def locate(omega, targets, rtol=CF_OMEGA_RTOL) -> list:
    """The run-grid index of each target omega, by value (relative rtol);
    Refusal unless each is found exactly once. Never by position."""
    w = np.asarray(omega, dtype=float)
    out = []
    for t in targets:
        hit = np.flatnonzero(np.abs(w - t) <= rtol*abs(t))
        if hit.size != 1:
            raise Refusal(f'omega {t!r} found {hit.size} times on the run grid (by value, '
                          f'{rtol:g} relative)')
        out.append(int(hit[0]))
    return out


def range_mask(omega, lo: float, hi: float, rtol=CF_OMEGA_RTOL) -> np.ndarray:
    """Grid omegas in [lo, hi], edges inclusive (edges located by value)."""
    w = np.asarray(omega, dtype=float)
    return (w >= lo*(1.0 - rtol)) & (w <= hi*(1.0 + rtol))


def criterion(r, omega, rng, n_expected: int, name: str) -> dict:
    """C-i / C-ii: |r(w) - 1| <= CF_TOL at every grid omega of rng."""
    m = range_mask(omega, *rng)
    if int(m.sum()) != n_expected:
        raise Refusal(f'{name}: {int(m.sum())} grid omegas in [{rng[0]!r}, {rng[1]!r}], '
                      f'{n_expected} expected')
    dev = np.abs(np.asarray(r)[m] - 1.0)
    i = int(np.argmax(dev))
    return dict(rule=f'{name}: |r(w) - 1| <= {CF_TOL:g} at every grid omega in '
                     f'[{rng[0]:g}, {rng[1]:g}] rad/s, edges inclusive ({n_expected} points)',
                n_points=int(m.sum()), max_abs_dev=float(dev.max()),
                omega_at_max=float(np.asarray(omega)[m][i]),
                omega=np.asarray(omega)[m], r=np.asarray(r)[m],
                passed=bool(np.all(dev <= CF_TOL)))


def ratio_phase(theta, ref):
    theta, ref = np.asarray(theta), np.asarray(ref)
    return np.abs(theta)/np.abs(ref), np.angle(theta/ref)


def cf_pins(root: Path, p9: Path, leg: str) -> dict:
    """V-c0: the P9 record and every chain the addendum names; Refusal
    (exit 2) on any mismatch. Returns what the run needs."""
    from msrnoise.tfm import validate as TV          # standalone use only (no default path)
    mp = p9/'manifest.json'
    if not mp.is_file() or sha256_file(mp) != P9_MANIFEST_SHA256:
        raise Refusal(f'P9 record: {mp} is missing or its sha256 is not the pinned '
                      f'{P9_MANIFEST_SHA256} (V-c0)')
    read_manifest(p9, 'P9 record')
    for sub in ('case', f'surrogate/{leg}', f'compare/{leg}'):
        read_manifest(p9/sub, f'P9 {sub}')
    tman_p = p9/'tfm_layers'/'manifest.json'
    if sha256_file(tman_p) != P9_TFM_MANIFEST_SHA256:
        raise Refusal(f'P9 tfm_layers: {tman_p} sha256 is not the pinned (V-c0)')
    tman = json.loads(tman_p.read_text())
    npz = p9/'tfm_layers'/'tfm_kernel.npz'
    got = sha256_file(npz)
    if got != tman.get('artifacts_sha256', {}).get('tfm_kernel.npz') or got != P9_TFM_NPZ_SHA256:
        raise Refusal('P9 tfm_layers: tfm_kernel.npz does not match its manifest and pin (V-c0)')
    cy = p9/'case'/'case.yaml'
    if sha256_file(cy) != P9_CASE_YAML_SHA256:
        raise Refusal(f'P9 case: {cy} sha256 is not the pinned {P9_CASE_YAML_SHA256} (V-c0)')
    case = config.load_yaml(cy)
    reps = case['source']['replicas']
    if len(reps) != N_REPLICAS:
        raise Refusal(f'P9 case: {len(reps)} replicas, {N_REPLICAS} expected (V-c0)')
    datasets = []
    for rep in reps:
        exp = cy.parent/rep['path']
        if sha256_file(exp/'tfm_b_matrices.npz') != rep['sha256']:
            raise Refusal(f'export {rep["id"]}: tfm_b_matrices.npz sha256 is not the case.yaml '
                          f'pin {rep["sha256"]} (V-c0)')
        datasets.append(TV.open_artifact(exp, pin=rep['sha256']))
    per = tman['operators']['primary']['per_replica']
    if len(per) != N_REPLICAS or sorted(p['replica'] for p in per) \
            != sorted(ds.label for ds in datasets):
        raise Refusal('P9 tfm_layers: the per-replica operator parameters are not those of the '
                      "case's five exports (V-c0)")
    cnpz = p9/'compare'/leg/'compare.npz'
    if sha256_file(cnpz) != P9_COMPARE_NPZ_SHA256[leg]:
        raise Refusal(f'P9 compare ({leg}): compare.npz sha256 is not the pinned (V-c0)')
    srec = json.loads((p9/'surrogate'/leg/'surrogate.json').read_text())
    pin = P9_CASMO2_KERNEL_SHA256[leg]
    if srec.get('leg') != leg or srec['sets'][PRIMARY]['kernel_sha256'] != pin:
        raise Refusal(f'P9 surrogate ({leg}): the {PRIMARY} kernel_sha256 is not the pinned '
                      f'{pin} (V-c0)')
    k9 = S.read_kernel(p9/'surrogate'/leg/'kernels'/PRIMARY)
    if k9.sha256 != pin:
        raise Refusal(f'P9 surrogate ({leg}): kernels/{PRIMARY} sha256 is not the pinned (V-c0)')
    sets = {name: load_set(root, name) for name in (PRIMARY,) + CF_REPORTED_SETS}
    rk = load_record_kernel(root, PRIMARY, leg)
    return dict(tman=tman, npz=npz, cnpz=cnpz, datasets=datasets, per=per, k9=k9, sets=sets,
                rk=rk)


def cf_native(d: Path) -> dict:
    """The native leg's counterfactual record for V-c5 (manifest-checked)."""
    man = read_manifest(d, '--native')
    rec_p = d/'counterfactual.json'
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    if man.get('subcommand') != 'counterfactual' or rec.get('leg') != 'native':
        raise Refusal(f'--native {d}: not a native-leg counterfactual record')
    if rec.get('p9_manifest_sha256') != P9_MANIFEST_SHA256 or not (d/'counterfactual.npz').is_file():
        raise Refusal(f'--native {d}: not of the pinned P9 record, or without readings (its '
                      'validity failed)')
    with np.load(d/'counterfactual.npz', allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def v_c5(cur: dict, nat: dict) -> dict:
    """V-c5: Haswell r and phi of base, (i), (ii) against the native leg at
    every omega: r within CF_LEG_RTOL relative, phi within CF_LEG_PHASE_ABS."""
    out, ok = {}, True
    if not np.array_equal(np.asarray(cur['omega']), nat['omega']):
        return dict(passed=False, reason='omega differs from the native leg')
    for name in CF_NAMES:
        er = float(np.max(np.abs(cur[f'r_{name}'] - nat[f'r_{name}'])/np.abs(nat[f'r_{name}'])))
        ep = float(np.max(np.abs(cur[f'phi_{name}'] - nat[f'phi_{name}'])))
        p = er <= CF_LEG_RTOL and ep <= CF_LEG_PHASE_ABS
        ok = ok and p
        out[name] = dict(r_rel_max=er, phi_abs_max_rad=ep, passed=bool(p))
    return dict(rule=(f'V-c5: Haswell r within {CF_LEG_RTOL:g} relative and phi within '
                      f'{CF_LEG_PHASE_ABS:g} rad of the native leg at all omegas, base, (i), (ii)'),
                per=out, passed=bool(ok))


def pk_of(beta_f, lam, Lambda, omega, source: str) -> np.ndarray:
    return C.pk_transfer(PK_FORM[0], PK_FORM[1], omega,
                         C.PKParameters(np.asarray(beta_f, dtype=float),
                                        np.asarray(lam, dtype=float), float(Lambda), source))


def cmd_counterfactual(a, argv) -> int:
    root = Path(a.root)
    check_leg(a.leg)
    if a.leg == 'haswell' and not a.native:
        raise Refusal('--leg haswell needs --native (the native leg\'s record, for V-c5)')
    if a.leg == 'native' and a.native:
        raise Refusal('--native is for the haswell leg only')
    if Path(a.output_dir).exists():
        raise Refusal(f'--output-dir {a.output_dir} exists: outputs are append-only, give a '
                      'fresh one')
    p9 = Path(a.p9_record) if a.p9_record else root/P9_RECORD
    pins = cf_pins(root, p9, a.leg)                               # V-c0 (exit 2)
    nat = cf_native(Path(a.native)) if a.native else None
    with np.load(pins['npz'], allow_pickle=False) as zf:
        z = {k: zf[k] for k in zf.files}
    with np.load(pins['cnpz'], allow_pickle=False) as cf:
        cmp9 = {k: np.array(cf[k]) for k in ('casmo-2__theta_own', 'casmo-2__theta_absolute',
                                             'tfm_mean_own')}
    omega = np.asarray(z['omega'], dtype=float)
    tf = tfm_block(z, 'own')
    ref, h = tf['mean'], tf['h']
    t_idx = locate(omega, [10.0**x for x in TABLE_EXPONENTS])
    # ---- targets (OQ-82) and IFP
    per = pins['per']
    b_rep = np.array([p['parameters']['operator']['beta_by_family'] for p in per], dtype=float)
    L_rep = np.array([p['parameters']['operator']['Lambda_c_s'] for p in per], dtype=float)
    beta_T = b_rep.mean(axis=0)
    Lambda_T = float(L_rep.mean())
    ifp = [C.pk_parameters_ifp(ds) for ds in pins['datasets']]
    lam_rep = np.array([np.asarray(ds.load_key('decay_constant_per_s'), dtype=float)
                        for ds in pins['datasets']])
    for p, lr in zip(ifp, lam_rep):
        if not np.array_equal(p.lam, lr):
            raise Refusal('export decay constants: pk_parameters_ifp lambda is not '
                          'decay_constant_per_s')
    lambda_T = lam_rep.mean(axis=0)
    ifp_b = np.array([p.beta_f for p in ifp])
    ifp_L = np.array([p.Lambda for p in ifp])
    sq = math.sqrt(N_REPLICAS)
    ifp_beta_f = ifp_b.mean(axis=0)
    ifp_Lambda = float(ifp_L.mean())
    targets = dict(beta_T_by_family=beta_T, beta_T=float(beta_T.sum()), Lambda_T_s=Lambda_T,
                   lambda_T_per_s=lambda_T, per_replica=dict(
                       labels=[p['replica'] for p in per], beta_by_family=b_rep,
                       beta=b_rep.sum(axis=1), Lambda_c_s=L_rep, decay_constant_per_s=lam_rep),
                   source='tfm_layers/manifest.json operators.primary.per_replica[r].parameters'
                          '.operator (beta_f = psi^T G_f x0 / k, Lambda_c)')
    ifp_rec = dict(beta_f_mean=ifp_beta_f, beta_f_se=ifp_b.std(axis=0, ddof=1)/sq,
                   beta_mean=float(ifp_b.sum(axis=1).mean()),
                   beta_se=float(ifp_b.sum(axis=1).std(ddof=1)/sq),
                   Lambda_c_s_mean=ifp_Lambda, Lambda_c_s_se=float(ifp_L.std(ddof=1)/sq),
                   per_replica=[p.describe() for p in ifp])
    # ---- sets, states, reductions (a refusal by replace or static_state: exit 2)
    s = pins['sets'][PRIMARY]
    states, sets, red = {}, {'base': s}, {}
    states['base'] = S.static_state(s, M_CELLS)
    red['base'] = reduction(s, states['base'])
    f = beta_T/np.asarray(red['base']['beta_eff_by_family'])
    sets['beta'] = dataclasses.replace(s, beta=np.asarray(s.beta)*f[:, None])
    states['beta'] = S.static_state(sets['beta'], M_CELLS)
    red['beta'] = reduction(sets['beta'], states['beta'])
    g = red['beta']['Lambda_s']/Lambda_T
    sets['beta_lambda'] = dataclasses.replace(sets['beta'], v=np.asarray(s.v)*g)
    states['beta_lambda'] = S.static_state(sets['beta_lambda'], M_CELLS)
    red['beta_lambda'] = reduction(sets['beta_lambda'], states['beta_lambda'])
    reported = {}
    for name in CF_REPORTED_SETS:
        rs = pins['sets'][name]
        reported[name] = dict(role=SET_ROLES[name], **reduction(rs, S.static_state(rs, M_CELLS)))
    # ---- kernels
    out = fresh_dir(a.output_dir)
    kern, D, th, ksha = {}, {}, {}, {}
    for name in CF_NAMES:
        kern[name], D[name] = cf_kernel(sets[name], states[name], pins['rk'], omega,
                                        f'counterfactual {name}')
        man = S.write_kernel(kern[name], out/'kernels'/name)
        ksha[name] = man['kernel_sha256']
        th[name] = map_surrogate(kern[name].K, kern[name].R0, D[name])
    # ---- validity: V-c1..V-c4 (both legs), V-c5 (haswell), C-0a
    vc1 = {n: dict(N=red[n]['N'], abs_N_minus_1=abs(red[n]['N'] - 1.0),
                   passed=bool(abs(red[n]['N'] - 1.0) <= CF_N_TOL)) for n in CF_NAMES}
    vc2 = {n: dict(form_rel=red[n]['form_rel'], passed=bool(red[n]['form_rel'] <= CF_FORM_RTOL))
           for n in CF_NAMES}
    vc3 = {}
    for n in ('beta', 'beta_lambda'):
        e = float(np.max(np.abs(red[n]['beta_eff_by_family'] - beta_T)/np.abs(beta_T)))
        vc3[f'{n}_beta_eff_rel_max'] = e
    vc3['beta_lambda_Lambda_rel'] = abs(red['beta_lambda']['Lambda_s'] - Lambda_T)/Lambda_T
    vc3['beta_Lambda_vs_base_rel'] = (abs(red['beta']['Lambda_s'] - red['base']['Lambda_s'])
                                      / red['base']['Lambda_s'])
    vc3_ok = all(v <= CF_TARGET_RTOL for v in vc3.values())

    def stat_diff(x, y):
        return dict(k_rel=abs(float(x.k) - float(y.k))/abs(float(y.k)),
                    phi0_rel=_rel_absmax(x.phi0, y.phi0), psi0_rel=_rel_absmax(x.psi0, y.psi0),
                    psi0_C_rel=_rel_absmax(x.psi0_C, y.psi0_C), C0_rel=_rel_absmax(x.C0, y.C0))
    d_i = stat_diff(states['beta'], states['base'])
    d_ii = stat_diff(states['beta_lambda'], states['beta'])
    vc4_ok = (d_i['k_rel'] <= CF_STATIC_I_K_RTOL and d_i['phi0_rel'] <= CF_STATIC_I_P_RTOL
              and d_i['psi0_rel'] <= CF_STATIC_I_P_RTOL
              and all(d_ii[q] <= CF_STATIC_II_RTOL for q in ('k_rel', 'phi0_rel', 'psi0_rel')))
    k9 = pins['k9']
    c0a = dict(K_bitwise=bool(np.array_equal(kern['base'].K, k9.K)),
               R0_bitwise=bool(np.array_equal(kern['base'].R0, k9.R0)),
               omega_bitwise=bool(np.array_equal(kern['base'].omega_rad_s, k9.omega_rad_s)),
               kernel_sha256=ksha['base'], p9_kernel_sha256=k9.sha256,
               kernel_sha256_equal=bool(ksha['base'] == k9.sha256),
               theta_own_bitwise=bool(np.array_equal(th['base']['own'],
                                                     cmp9['casmo-2__theta_own'])),
               theta_absolute_bitwise=bool(np.array_equal(th['base']['absolute'],
                                                          cmp9['casmo-2__theta_absolute'])),
               ref_bitwise=bool(np.array_equal(ref, cmp9['tfm_mean_own'])))
    c0a['passed'] = all(v for k, v in c0a.items() if isinstance(v, bool))
    rp = {n: ratio_phase(th[n]['own'][:, SLAB, SLAB], ref[:, SLAB, SLAB]) for n in CF_NAMES}
    arrays = dict(omega=omega)
    for n in CF_NAMES:
        arrays[f'r_{n}'], arrays[f'phi_{n}'] = rp[n]
    validity = {
        'V-c0': dict(passed=True, p9_manifest_sha256=P9_MANIFEST_SHA256,
                     tfm_npz_sha256=P9_TFM_NPZ_SHA256, case_yaml_sha256=P9_CASE_YAML_SHA256,
                     compare_npz_sha256=P9_COMPARE_NPZ_SHA256[a.leg],
                     p9_casmo2_kernel_sha256=P9_CASMO2_KERNEL_SHA256[a.leg],
                     record_kernel_sha256=pins['rk'].sha256,
                     export_npz_sha256=[ds.files['npz'].get('sha256') for ds in pins['datasets']]),
        'V-c1': dict(rule=f'|N - 1| <= {CF_N_TOL:g} for base, (i), (ii)', per=vc1,
                     passed=all(v['passed'] for v in vc1.values())),
        'V-c2': dict(rule=('max_i |beta_eff,i - beta_eff,i^chi| / max_i beta_eff,i <= '
                           f'{CF_FORM_RTOL:g} for base, (i), (ii)'), per=vc2,
                     passed=all(v['passed'] for v in vc2.values())),
        'V-c3': dict(rule=(f'(i), (ii) beta_eff,i within {CF_TARGET_RTOL:g} relative of beta_T,i; '
                           '(ii) Lambda of Lambda_T; (i) Lambda of the base Lambda'),
                     **vc3, passed=bool(vc3_ok)),
        'V-c4': dict(rule=(f'(i) against base: k within {CF_STATIC_I_K_RTOL:g} relative, phi0 and '
                           f'psi0 within {CF_STATIC_I_P_RTOL:g} (abs-max relative); (ii) against '
                           f'(i): k, phi0, psi0 within {CF_STATIC_II_RTOL:g}'),
                     beta_vs_base=d_i, beta_lambda_vs_beta=d_ii, passed=bool(vc4_ok)),
        'C-0a': dict(rule=('base kernel K, R0, omega bitwise the P9 CASMO-2 kernel of the leg and '
                           'its kernel_sha256; base theta own and absolute bitwise compare.npz '
                           'casmo-2__theta_*; ref bitwise tfm_mean_own'), **c0a),
    }
    if a.leg == 'haswell':
        validity['V-c5'] = v_c5(arrays, nat)
    valid = all(v['passed'] for v in validity.values())
    rec = dict(card=CARD_P9C, wording=WORDING, leg=a.leg, p9_record=rel(p9, root),
               p9_manifest_sha256=P9_MANIFEST_SHA256,
               native=rel(a.native, root) if a.native else None,
               definitions=CF_DEFINITIONS, reductions=red, reported_sets=reported,
               targets=targets, ifp=ifp_rec,
               scale=dict(f_by_family=f, g=g, rule='f_i = beta_T,i / beta_eff,i(base); '
                                                   'g = Lambda(i) / Lambda_T'),
               sets={n: dict(role=CF_ROLES[n], set_sha256=sets[n].sha256,
                             kernel_sha256=ksha[n], k_fv=float(states[n].k)) for n in CF_NAMES},
               validity=validity, valid=bool(valid))
    if not valid:
        rec.update(readings=None, passed=False,
                   stop='a validity check failed: stop for the owner, no reading reported')
        write_json(out/'counterfactual.json', rec)
        write_manifest(out, 'counterfactual', dict(passed=False, exit_code=EXIT_FAIL), argv,
                       dict(leg=a.leg), card=CARD_P9C)
        print('counterfactual: validity failed: ' + ', '.join(
            k for k, v in validity.items() if not v['passed']))
        return EXIT_FAIL
    # ---- judged acceptance (native leg) and readings
    ci = criterion(arrays['r_beta'], omega, CF_RANGE_I, CF_N_I, 'C-i')
    cii = criterion(arrays['r_beta_lambda'], omega, CF_RANGE_II, CF_N_II, 'C-ii')
    judged = a.leg == 'native'
    ci['judged'] = cii['judged'] = judged
    pk_par = {n: (red[n]['beta_eff_by_family'], red[n]['lambda_per_s'], red[n]['Lambda_s'],
                  f'surrogate {n}: its own beta_eff, lambda_, Lambda') for n in CF_NAMES}
    pk_par['tfm'] = (beta_T, lambda_T, Lambda_T, 'TFM operator: beta_T, lambda_T, Lambda_T')
    pk_par['ifp'] = (ifp_beta_f, lambda_T, ifp_Lambda, 'IFP: beta_f mean, lambda_T, Lambda_c,IFP')
    pk_par['beta_ifp'] = (ifp_beta_f, red['base']['lambda_per_s'], red['base']['Lambda_s'],
                          'i-IFP: the surrogate (lambda_, Lambda of base) with the IFP beta')
    pk_par['beta_lambda_ifp'] = (ifp_beta_f, red['base']['lambda_per_s'], ifp_Lambda,
                                 'ii-IFP: the surrogate lambda_ with the IFP beta and Lambda')
    pk = {n: pk_of(b, lam, L, omega, d) for n, (b, lam, L, d) in pk_par.items()}
    pk_par = {n: dict(beta_f=b, lambda_per_s=lam, Lambda_s=L, description=d)
              for n, (b, lam, L, d) in pk_par.items()}
    slab_ref = ref[:, SLAB, SLAB]
    self_err = {n: np.abs(th[n]['own'][:, SLAB, SLAB])/np.abs(pk[n]) - 1.0 for n in CF_NAMES}
    self_err['tfm'] = np.abs(slab_ref)/np.abs(pk['tfm']) - 1.0
    self_err['tfm_vs_ifp'] = np.abs(slab_ref)/np.abs(pk['ifp']) - 1.0
    pk_ratio = {n: np.abs(pk[n])/np.abs(pk['tfm']) for n in pk if n != 'tfm'}
    pk_ratio_ifp = {n: np.abs(pk[n])/np.abs(pk['ifp']) for n in ('beta_ifp', 'beta_lambda_ifp')}
    core = list(CORE)
    for n in CF_NAMES:
        arrays[f'theta_own_{n}'] = th[n]['own']
        arrays[f'theta_absolute_{n}'] = th[n]['absolute']
        rc, pc = ratio_phase(np.stack([th[n]['own'][:, d, d] for d in core], axis=1),
                             np.stack([ref[:, d, d] for d in core], axis=1))
        arrays[f'r_core_{n}'], arrays[f'phi_core_{n}'] = rc, pc
    arrays.update(ref_own=ref, h_own=h, core_layers=np.array(core))
    for n, v in pk.items():
        arrays[f'pk_{n}'] = v
    for n, v in self_err.items():
        arrays[f'self_err_{n}'] = v
    for n, v in pk_ratio.items():
        arrays[f'pk_ratio_{n}_over_tfm'] = v
    for n, v in pk_ratio_ifp.items():
        arrays[f'pk_ratio_{n}_over_ifp'] = v
    rb = arrays['r_base']
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = {n: (rb - arrays[f'r_{n}'])/(rb - 1.0) for n in ('beta', 'beta_lambda')}
    table = []
    for x, i in zip(TABLE_EXPONENTS, t_idx):
        row = dict(log10_omega=x, omega=float(omega[i]),
                   h_rel=float(h[i, SLAB, SLAB]/abs(slab_ref[i])))
        for n in CF_NAMES:
            row[f'r_{n}'] = float(arrays[f'r_{n}'][i])
            row[f'phi_{n}'] = float(arrays[f'phi_{n}'][i])
            row[f'r_core_{n}'] = {f'{d}/{d}': float(arrays[f'r_core_{n}'][i, j])
                                  for j, d in enumerate(core)}
            row[f'phi_core_{n}'] = {f'{d}/{d}': float(arrays[f'phi_core_{n}'][i, j])
                                    for j, d in enumerate(core)}
        for n in ('beta', 'beta_lambda'):
            row[f'fraction_removed_{n}'] = float(frac[n][i])
        row['pk_self_error'] = {n: float(v[i]) for n, v in self_err.items()}
        row['pk_ratio_over_tfm'] = {n: float(v[i]) for n, v in pk_ratio.items()}
        row['pk_ratio_over_ifp'] = {n: float(v[i]) for n, v in pk_ratio_ifp.items()}
        table.append(row)
    above = omega > CF_RANGE_II[1]*(1.0 + CF_OMEGA_RTOL)
    passed = bool(ci['passed'] and cii['passed']) if judged else True
    rec.update(acceptance={'C-i': ci, 'C-ii': cii}, table=table,
               above_316=dict(note='w > 316.2 rad/s: reported, no criterion',
                              omega=omega[above], r_beta_lambda=arrays['r_beta_lambda'][above],
                              phi_beta_lambda=arrays['phi_beta_lambda'][above],
                              self_err_beta_lambda=self_err['beta_lambda'][above],
                              self_err_tfm=self_err['tfm'][above]),
               readings=dict(pk_form=f'{PK_FORM}: {C.PK_FORMS[PK_FORM]}',
                             pk_definition=C.PK_DEFINITION,
                             pk_parameters=pk_par),
               passed=passed)
    np.savez(out/'counterfactual.npz', **arrays)
    write_json(out/'counterfactual.json', rec)
    code = EXIT_DONE if passed else EXIT_FAIL
    write_manifest(out, 'counterfactual', dict(passed=passed, exit_code=code), argv,
                   dict(leg=a.leg), card=CARD_P9C)
    print(f'counterfactual {a.leg}: validity pass; C-i max |r-1| {ci["max_abs_dev"]:.3e} '
          f'({ci["passed"]}), C-ii {cii["max_abs_dev"]:.3e} ({cii["passed"]}); judged {judged}')
    return code


# ================================================================= attribution
# Card TASK-20261015-01, addendum 2026-12-01 "P9d" (owner: OQ-90 to OQ-98 defaults), phase
# P9d1: the scratch attribution of P9c's open parts made explicit (definitions D-a1 to D-a7,
# D-p; validity V-a0 to V-a5).
CARD_P9D = 'TASK-20261015-01 P9d1 (addendum 2026-12-01)'
# pins (V-a0; addendum facts 4, 7, 8)
P9C_RECORD = '00runs/wp2_surrogate/2026-11-30/p9c'
P9C_MANIFEST_SHA256 = '681eadfaadcedee2c3762d2893297d9f3ddbc729842195a77ab5b07497bd5350'
P9C_CF_JSON = 'counterfactual/native/counterfactual.json'
P9C_CF_JSON_SHA256 = '9b51a26519b1b5b0a07e5dd6d32b43434bed9f6fc8e9e37b49be53a0f8e2bac4'
EXPORT_NPZ = 'tfm_b_matrices.npz'
EXPORT_IDS = ('seed1', 'seed2', 'seed3', 'seed4', 'seed5')
EXPORT_SHA256 = ('d6e4da7e2dc6b4cf22cf1cb163a29566853681481d01117a1c44b6b662cf9ddf',
                 '14b16077c85f9015761eed48be50506d6966844b07df29dfcb9c364196c28cfe',
                 '0b7a89b8738e9335462d0d12d3f7883d3cc96bfea6d3bb97831b0c524aa153b6',
                 '48ba983701343cf9e826d67e62e68c0df93eb91fcc9a11981dd0386d89acab7a',
                 '8d27008259e96a8bbfbc086d95d5551afc310849e18b2dce37f1d019d5fdb1fd')
P4C3_RECORD = '00runs/wp2_surrogate/2026-11-06/p4c3'
P4C3_MANIFEST_SHA256 = 'fa75f294ffb960f15d1f41d2f9736653bacbe23a1b1f9649b7c44fcc8c6689be'
P4C3_EXPORT_MANIFEST_SHA256 = '53d3b3587c0987203d1904e18e9fe403abf32eae500e1b1f6567286de7fa482f'
P4C3_REPLICA_SHA256 = {
    2101: '1c398dd91358e38ca687c0de08d22725003c4a39fa229599f57498b046ea0366',
    2102: '21b87493e45fc71ab9202cc38a26b0b1a9fd0ae7434862759aa1a34de1642504',
    2103: 'e4d1f2f14eb32f253be31a3d6e313c05e3c03b419f890c0f276918191d9a3399',
    2104: '9a7a9fe5c576fc000aba8f17390ad4770a30df1e74a951e5d20030b265be2808',
    2105: 'f5d285c2212abb39c5e6aeb6a15131f3b95be95bbf19c3a5f262841573388896'}
# the export keys read, with their shapes (fact 7; arrays [d, b] = (destination, birth))
N_TYPES = 7                           # born type 0 prompt, 1-6 the delayed families
EXPORT_KEYS = {'bt_birth_fraction': (7, 256), 'bt_nu_fission_mean': (7, 256, 256),
               'bt_absorption_mom_mean': (7, 3, 256, 256), 'nu_fission_mom_mean': (3, 256, 256),
               'absorption_mean': (256, 256), 'inverse_velocity_mean': (256,),
               'r1_bt_birth_fraction': (7, 1000), 'r1_bt_nu_fission_mean': (7, 1000, 1000)}
# export meshes (fact 7; each export's manifest.json `meshes`, d = ix + nx (iy + ny iz))
MESH_A = dict(dims=(8, 8, 4), lower_left=(-90.0, -90.0, -40.0), upper_right=(90.0, 90.0, 40.0))
MESH_R1 = dict(dims=(10, 10, 10), lower_left=(-26.0, -26.0, -40.0),
               upper_right=(26.0, 26.0, 20.0))
CORE2_IXY = (3, 4)                    # mesh A |x|, |y| < 22.5 cm
RING_IXY = (2, 3, 4, 5)               # mesh A ring = these minus core2 (22.5-45 cm)
R1_RINGS_CM = ((0.0, 10.0), (10.0, 17.0), (17.0, 22.0), (22.0, 40.0))   # birth-centre radius
R1_ZBANDS_CM = ((-40.0, -22.0), (-22.0, 2.0), (2.0, 20.0))             # birth-centre z
Z_WINDOW_CM = 40.0                    # |z| < 40 cm (1-D absorption and Lambda1_flat40; D-a7)
# P4c3 XZ arrays (fact 4): 45 x 1 x 40 over (-90, -90, -80) to (90, 90, 80) cm, r = iz 45 + ix
XZ_DIMS = (45, 40)
XZ_LOWER, XZ_PITCH_CM = (-90.0, -80.0), 4.0
XZ_STRUCTURE = 'CASMO-2'
XZ_CORE_X_CM, XZ_REFL_X_CM = 22.0, 30.0   # core columns |x| < 22, reflector columns |x| > 30
ATTR_SETS = ('casmo-2', 'casmo-4', 'casmo-8')        # D-a4 (one-generation fates)
BETA_SET, LAMBDA_SET = 'casmo-4', 'casmo-2'          # beta factors on C4, Lambda chain on C2
ATTR_V3_SETS = {'casmo-2': ('reductions', 'base'), 'casmo-4': ('reported_sets', 'casmo-4'),
                'casmo-8': ('reported_sets', 'casmo-8'),
                'p4b_record_casmo-2': ('reported_sets', 'p4b_record_casmo-2')}
ATTR_V3_KEYS = ('k_fv', 'N', 'beta_eff', 'beta_eff_by_family', 'beta_eff_chi',
                'beta_eff_chi_by_family', 'Lambda_s', 'Lambda_share_by_group',
                'beta_production_weighted', 'beta_production_weighted_by_family',
                'lambda_per_s', 'chi_delayed', 'chi_prompt_distinct_columns')
# validity (judged; a failure writes the record and exits 1)
V_A1_RTOL = 1e-10            # one-generation identity, abs-max relative
V_A2_RTOL = 1e-12            # factor-product identities, relative
V_A3_RTOL = 1e-12            # 1-D reductions against P9c, abs-max relative per array
V_A4_RTOL = 1e-9             # Haswell leg against the native leg, abs-max relative per array
V_A5_MAX = 1e-3              # |gap/product - 1| of the headline
BETA_FACTORS = ('radial', 'axial', 'multigen')
LAMBDA_FACTORS = ('F1', 'F2', 'F3c', 'F3a', 'F3b', 'F4')
# headline names -> the scratch summary.json keys (the record test's and verifier's tie)
SCRATCH_KEYS = {
    'beta.delayed_birth_share': 'beta.delayed_birth_share_tfm', 'beta.beta_T': 'beta.beta_T',
    'beta.beta_eff_C2': 'beta.beta_base', 'beta.beta_eff_C4': 'beta.beta_c4',
    'beta.gap_total': 'beta.gap_total', 'beta.gap': 'beta.gap_after_c4',
    'beta.g_op': 'beta.gamma3_op', 'beta.gamma_P': 'beta.gamma3_onegen',
    'beta.gamma1_P_C4': 'beta.gamma1_c4_onegen', 'beta.gamma1_psi_C4': 'beta.gamma1_c4_psi',
    'beta.radial': 'beta.radial', 'beta.axial': 'beta.axial', 'beta.multigen': 'beta.multigen',
    'beta.in_core': 'beta.yield_core3_over_inbox1', 'beta.axial_bound': 'beta.axial_bound',
    'beta.product': 'beta.product', 'beta.ln_shares': 'beta.ln_shares',
    'Lambda.Lambda_surr': 'lam.L_surr', 'Lambda.Lambda_T': 'lam.L_T',
    'Lambda.Lambda1_flat40': 'lam.L1_flat40', 'Lambda.Lambda1_flat': 'lam.L1_flat',
    'Lambda.L3': 'lam.L3_flat', 'Lambda.NS_all': 'lam.NS_all', 'Lambda.NS_core': 'lam.NS_core2',
    'Lambda.t_bf': 'lam.t_bf', 'Lambda.IV_core': 'lam.IV_core2',
    'Lambda.F1': 'lam_factors.F1_adjoint_1d', 'Lambda.F2': 'lam_factors.F2_homog',
    'Lambda.F3c': 'lam_factors.F3c_leak_est', 'Lambda.F3a': 'lam_factors.F3a_reflector_pop',
    'Lambda.F3b': 'lam_factors.F3b_core_life_vs_bf', 'Lambda.F4': 'lam_factors.F4_tfm_importance',
    'Lambda.product': 'lam_factors.product', 'Lambda.target': 'lam_factors.target'}
ATTR_DEFINITIONS = {
    'replicas': ('replica r = 1..5 is export seed r (paired with the P9 tfm_layers per_replica '
                 'entry by label, never by position); mean and se over r: sample mean and sd '
                 '(ddof 1) / sqrt(5); born type 0 prompt, "del" the sum of types 1-6'),
    'meshes': ('mesh A 8 x 8 x 4 over (-90, -90, -40) to (90, 90, 40) cm, R1 10 x 10 x 10 over '
               '(-26, -26, -40) to (26, 26, 20) cm, d = ix + nx (iy + ny iz); arrays [d, b] = '
               '(destination, birth); core2 = ix, iy in {3, 4}; ring = ix, iy in {2..5} minus '
               'core2'),
    'D-a1': ('B_t = sum_b bt_birth_fraction[t, b]; s_r = B_del; P_t = sum bt_nu_fission_mean[t] / '
             'B_t; A_t = sum bt_absorption_mom_mean[t, 0] / B_t; A_t^core over destinations in '
             'core2; gamma_P = P_del/P_0; gamma_A = A_del/A_0; Y3 = gamma_P/gamma_A; Y3^core = '
             '(P_del/A_del^core)/(P_0/A_0^core); reflector absorption share 1 - A_t^core/A_t; g_op '
             '= beta_T,r / s_r, beta_T,r = sum_i beta_by_family of replica r (P9 tfm_layers)'),
    'D-a2': ('P = sum nu_fission_mom_mean[0]; L3 = sum inverse_velocity_mean / P; t_bf = sum '
             'nu_fission_mom_mean[1] / P; NS(d) = sum_(t, b) bt_absorption_mom_mean[t, 1, d, b]; '
             'NS_all = sum_d NS / P; NS_core = sum_(d in core2) NS / P; Lambda_T,r = Lambda_c_s of '
             'replica r'),
    'D-a3': ('(P_del/B_del)/(P_0/B_0) from r1_bt_birth_fraction and r1_bt_nu_fission_mean summed '
             'over destinations, births in each ring of the birth-bin centre radius (x, y centres '
             '-26 + 5.2 (i + 1/2) cm) [0, 10), [10, 17), [17, 22), [22, 40) cm and each z band '
             '[-40, -22), [-22, 2), [2, 20) cm (centres -40 + 6 (iz + 1/2))'),
    'D-a4': ('1-D, the pooled z sets casmo-2, -4, -8 (load_set): st = static_state(s, 8); A_nn the '
             'neutron rows and columns of flowing.coupled_block_arrays with nu_sigma_f = 0 at u = '
             'STAGNANT_U, zero-flux faces, open inlet; q_0 = chi_p sum_h (1 - B_h) ns_h phi0_h, '
             'q_del = sum_i chi_d,i sum_h beta_ih ns_h phi0_h (ns = nu_sigma_f/k); phi_t = '
             'A_nn^-1 q_t / <q_t>; gamma1_P from <ns phi_t>; gamma1_abs40 from sum_(|z| < 40) '
             '(sigma_a - Sigma_L) phi_t dx; gamma1_psi from <psi0, q_t>/<q_t> (delayed over '
             'prompt each); Y1 = gamma1_P/gamma1_abs40; Lambda1_flat40 = sum_(|z| < 40) phi0/v '
             'dx / <ns phi0>; Lambda_surr = P9c reductions.base.Lambda_s'),
    'D-a5': ('per replica, the 1-D values fixed: radial = Y3/Y1(C4); axial = '
             'gamma_A/gamma1_abs40(C4); multigen = (g_op/gamma_P)/(gamma1_psi(C4)/gamma1_P(C4)); '
             'in_core = Y3^core/Y1(C4); product = radial axial multigen (= g_op/gamma1_psi(C4)); '
             'gap = beta_T,r / beta_eff(C4); residual = gap/product; ln shares ln(x)/ln(gap). '
             'Lambda chain: F1 = Lambda_surr/Lambda1_flat40(C2); F2 = Lambda1_flat40(C2)/L3; F3c '
             '= L3/NS_all; F3a = NS_all/NS_core; F3b = NS_core/t_bf; F3 = F3c F3a F3b; F4 = '
             't_bf/Lambda_T,r; product = Lambda_surr/Lambda_T,r; ln shares of '
             'ln(Lambda_surr/Lambda_T,r)'),
    'D-a6': ('headline = the scratch definition (ratios of five-replica means as the scratch '
             'checks.py forms them; beta_T, Lambda_T, beta_eff(C2), beta_eff(C4) and Lambda_surr '
             'from the P9c native counterfactual.json); its uncertainty the se of the per-replica '
             'values of D-a5. The 1-D side is the fixed surrogate of record: its tally uncertainty '
             'is not propagated (OQ-98)'),
    'D-a7': ('thermal 1/v (last group) of the XZ CASMO-2 arrays, each array the mean over the five '
             'P4c3 replicas, within |z| < 40 cm: production-weighted (nu_sigma_f flux) over slice '
             'flux-weighted; core columns (|x| < 22 cm) and reflector columns (|x| > 30 cm) '
             'flux-weighted and their ratio; the core-block population per production '
             'sum_(core2) inverse_velocity_mean / P per replica'),
    'D-p': ('per replica P(d) = sum_b nu_fission_mom_mean[0, d, b], A(d) = sum_b '
            'absorption_mean[d, b], y3 = P/A (0 where A = 0); y_x(d) = sum_iy P / sum_iy A at '
            "d's (ix, iz); y_z(d) = sum_(ix, iy) P / sum_(ix, iy) A at d's iz (0 where the sum of "
            'A is 0); A_t(d) = sum_b bt_absorption_mom_mean[t, 0, d, b]; onegen(y) = [sum_d '
            'A_del(d) y(d)/B_del] / [sum_d A_0(d) y(d)/B_0]; Lpop(y) = sum_d y IV / sum_d y P; the '
            'ratios onegen(y_x)/onegen(y_z), onegen(y3)/onegen(y_z), the same for Lpop, then mean '
            'and se; log share ln(mean ratio y_x)/ln(mean ratio y3)'),
}


def mesh_index(dims) -> tuple:
    """(ix, iy, iz) of every flat bin d = ix + nx (iy + ny iz), x fastest."""
    nx, ny, nz = (int(x) for x in dims)
    d = np.arange(nx*ny*nz)
    return d % nx, (d//nx) % ny, d//(nx*ny)


def mesh_centres(mesh: dict) -> tuple:
    """Bin-centre coordinates (x, y, z) [cm] of every flat bin of a regular mesh."""
    idx = mesh_index(mesh['dims'])
    out = []
    for a in range(3):
        pitch = (mesh['upper_right'][a] - mesh['lower_left'][a])/mesh['dims'][a]
        out.append(mesh['lower_left'][a] + pitch*(idx[a] + 0.5))
    return tuple(out)


def mesh_a_masks() -> dict:
    ix, iy, _ = mesh_index(MESH_A['dims'])
    core2 = np.isin(ix, CORE2_IXY) & np.isin(iy, CORE2_IXY)
    ring = np.isin(ix, RING_IXY) & np.isin(iy, RING_IXY) & ~core2
    return dict(core2=core2, ring=ring)


def r1_birth_masks() -> dict:
    """Birth-bin masks of mesh R1: rings of the centre radius [lo, hi) and z bands [lo, hi)."""
    x, y, z = mesh_centres(MESH_R1)
    r = np.hypot(x, y)
    out = {f'r{lo:g}-{hi:g}': (r >= lo) & (r < hi) for lo, hi in R1_RINGS_CM}
    out.update({f'z{lo:g}..{hi:g}': (z >= lo) & (z < hi) for lo, hi in R1_ZBANDS_CM})
    return out


def mean_se(x) -> tuple:
    """Sample mean and se (sd with ddof 1 over sqrt(n)) over axis 0."""
    a = np.asarray(x, dtype=float)
    return a.mean(axis=0), a.std(axis=0, ddof=1)/math.sqrt(a.shape[0])


def _ms(x) -> dict:
    m, s = mean_se(x)
    return dict(mean=m, se=s)


def _proj(num, den, keys) -> np.ndarray:
    """Per key: sum of num / sum of den over the bins of that key (0 where the sum of den is 0)."""
    out = np.zeros(num.shape, dtype=float)
    for k in np.unique(keys):
        s = keys == k
        dsum = den[s].sum()
        out[s] = num[s].sum()/dsum if dsum > 0 else 0.0
    return out


def tfm3d_replica(z) -> dict:
    """D-a1 (without g_op), D-a2 (without Lambda_T), D-a3, the core-block population of D-a7
    and the D-p proxy of one export (z: its EXPORT_KEYS arrays)."""
    masks = mesh_a_masks()
    core2 = masks['core2']
    bf = np.asarray(z['bt_birth_fraction'], dtype=float)
    nf = np.asarray(z['bt_nu_fission_mean'], dtype=float)
    am = np.asarray(z['bt_absorption_mom_mean'], dtype=float)
    B = bf.sum(axis=1)                                         # (7,)
    P_sum = nf.sum(axis=(1, 2))                                # (7,)
    A0 = am[:, 0]                                              # (7, d, b)
    A_sum = A0.sum(axis=(1, 2))
    Ac_sum = A0[:, core2, :].sum(axis=(1, 2))                  # destinations in core2
    B_0, B_del = float(B[0]), float(B[1:].sum())
    P_0, P_del = float(P_sum[0])/B_0, float(P_sum[1:].sum())/B_del
    A_0, A_del = float(A_sum[0])/B_0, float(A_sum[1:].sum())/B_del
    Ac_0, Ac_del = float(Ac_sum[0])/B_0, float(Ac_sum[1:].sum())/B_del
    gamma_P, gamma_A = P_del/P_0, A_del/A_0
    P_type = P_sum/B
    out = dict(B_t=B, s=B_del, P_type=P_type, gamma_P_by_family=P_type[1:]/P_type[0],
               P_0=P_0, P_del=P_del, A_0=A_0, A_del=A_del, A_core_0=Ac_0, A_core_del=Ac_del,
               gamma_P=gamma_P, gamma_A=gamma_A, Y3=gamma_P/gamma_A,
               Y3_core=(P_del/Ac_del)/(P_0/Ac_0),
               refl_abs_share_prompt=1.0 - Ac_0/A_0, refl_abs_share_delayed=1.0 - Ac_del/A_del)
    # D-a2
    m = np.asarray(z['nu_fission_mom_mean'], dtype=float)
    iv = np.asarray(z['inverse_velocity_mean'], dtype=float)
    P = float(m[0].sum())
    NS = am[:, 1].sum(axis=0).sum(axis=1)                      # (d,) neutron-seconds absorbed in d
    out.update(P=P, L3=float(iv.sum())/P, t_bf=float(m[1].sum())/P,
               NS_all=float(NS.sum())/P, NS_core=float(NS[core2].sum())/P,
               IV_core=float(iv[core2].sum())/P)
    # D-a3
    rbf = np.asarray(z['r1_bt_birth_fraction'], dtype=float)                   # (7, b)
    rnf = np.asarray(z['r1_bt_nu_fission_mean'], dtype=float).sum(axis=1)    # (7, b)
    r1 = {}
    for lab, s in r1_birth_masks().items():
        rb0, rbd = rbf[0, s].sum(), rbf[1:, s].sum()
        rp0, rpd = rnf[0, s].sum(), rnf[1:, s].sum()
        r1[lab] = dict(gamma=float((rpd/rbd)/(rp0/rb0)), prompt_productivity=float(rp0/rb0),
                       prompt_birth_fraction=float(rb0), delayed_birth_fraction=float(rbd))
    out['r1'] = r1
    # D-p
    ix, iy, iz = mesh_index(MESH_A['dims'])
    Pd = m[0].sum(axis=1)
    Ad = np.asarray(z['absorption_mean'], dtype=float).sum(axis=1)
    ys = dict(y3=np.divide(Pd, Ad, out=np.zeros_like(Pd), where=Ad > 0),
              y_x=_proj(Pd, Ad, ix + MESH_A['dims'][0]*iz), y_z=_proj(Pd, Ad, iz))
    A0d = A0.sum(axis=2)                                       # (7, d)
    Ap, Adl = A0d[0], A0d[1:].sum(axis=0)
    out['proxy_onegen'] = {k: float(((Adl @ y)/B_del)/((Ap @ y)/B_0)) for k, y in ys.items()}
    out['proxy_Lpop'] = {k: float((y*iv).sum()/(y*Pd).sum()) for k, y in ys.items()}
    return out


def surr1d(s, st=None, m: int = M_CELLS) -> dict:
    """D-a4 for one 'z' set: the one-generation fates of prompt-, delayed- and family-born
    neutrons on the neutron block without fission, and V-a1's identity."""
    import scipy.sparse.linalg as spla
    from msrnoise import flowing
    st = S.static_state(s, m) if st is None else st
    u = float(st.problem['u'])
    if u != S.STAGNANT_U:
        raise Refusal(f'surr1d: the state is at u = {u!r}, not STAGNANT_U')
    ca = s.cell_arrays(m, u)
    if not np.array_equal(np.asarray(ca['mesh'].cell_widths, dtype=float),
                          np.asarray(st.mesh.cell_widths, dtype=float)):
        raise Refusal('surr1d: the state is not on the set\'s cell_arrays mesh')
    G, n = st.groups, st.n_cells
    dx = np.asarray(st.mesh.cell_widths, dtype=float)
    zc = float(s.z_edges_cm[0]) + np.asarray(st.mesh.cell_centers, dtype=float)
    inz = np.abs(zc) < Z_WINDOW_CM
    ns = np.asarray(st.nu_sigma_f_critical(), dtype=float)
    phi0, psi0 = np.asarray(st.phi0, dtype=float), np.asarray(st.psi0, dtype=float)
    A = flowing.coupled_block_arrays(st.mesh, ca['D'], ca['v'], ca['sigma_a'], np.zeros_like(ns),
                                     u, s.precursors(), omega=0.0, loop_time_s=None,
                                     loop_transfer_ratio=1.0, scatter=ca['scatter'],
                                     left='zero_flux', right='zero_flux', groups=G,
                                     chi_prompt=ca['chi_prompt']).tocsc()
    lu = spla.splu(A[:G*n, :G*n].tocsc())

    def solve(q):
        x = lu.solve(np.asarray(q, dtype=A.dtype).ravel())
        return np.real(x).reshape(G, n)
    chi_p = np.asarray(ca['chi_prompt'], dtype=float)                      # (G, n)
    beta = np.asarray(s.beta, dtype=float)                                 # (C, G)
    chi_d = np.asarray(s.chi_delayed, dtype=float)                         # (C, G)
    fis = ns*phi0
    q = {'prompt': chi_p*((1.0 - beta.sum(axis=0))[:, None]*fis).sum(axis=0)[None, :]}
    dsrc = np.einsum('ig,ih,hn->ign', chi_d, beta, fis)                    # (C, G, n)
    q['delayed'] = dsrc.sum(axis=0)
    for i in range(beta.shape[0]):
        q[f'family_{i + 1}'] = dsrc[i]
    phi_chk = solve(q['prompt'] + q['delayed'])
    va1 = float(np.abs(phi_chk - phi0).max()/np.abs(phi0).max())
    sa = np.asarray(ca['sigma_a'], dtype=float)
    tl = np.asarray(ca['transverse_leakage'], dtype=float) if 'transverse_leakage' in ca \
        else np.zeros_like(sa)
    v = np.asarray(ca['v'], dtype=float)
    fates = {}
    for t, qt in q.items():
        Bq = float((qt*dx[None, :]).sum())
        phi = solve(qt)/Bq
        ab = (sa - tl)*phi*dx[None, :]
        fates[t] = dict(P=float((ns*phi*dx[None, :]).sum()), abs=float(ab.sum()),
                        abs40=float(ab[:, inz].sum()),
                        transverse=float((tl*phi*dx[None, :]).sum()),
                        psi=float((psi0*qt*dx[None, :]).sum())/Bq,
                        life=float((phi/v*dx[None, :]).sum()))
    pr, de = fates['prompt'], fates['delayed']
    g = {f'gamma1_{k}': de[k]/pr[k] for k in ('P', 'abs', 'abs40', 'psi', 'life')}
    pop = phi0/v*dx[None, :]
    prod = float((fis*dx[None, :]).sum())
    return dict(set_sha256=s.sha256, k_fv=float(st.k), m=int(m), u=u, n_cells=n,
                V_a1_rel=va1, fates=fates, **g, Y1=g['gamma1_P']/g['gamma1_abs40'],
                gamma1_psi_by_family=[fates[f'family_{i + 1}']['psi']/pr['psi']
                                      for i in range(beta.shape[0])],
                Lambda1_flat40=float(pop[:, inz].sum())/prod, Lambda1_flat=float(pop.sum())/prod,
                z_window_cells=int(inz.sum()))


def xz_side(reps: list) -> dict:
    """D-a7's thermal 1/v readings from the XZ CASMO-2 arrays of the P4c3 replicas (dicts of
    'flux', 'inverse_velocity', 'nu_sigma_f', each (1800, G))."""
    nx, nz = XZ_DIMS
    mean = {k: np.mean([np.asarray(r[k], dtype=float) for r in reps], axis=0)
            for k in ('flux', 'inverse_velocity', 'nu_sigma_f')}
    for k, a in mean.items():
        if a.ndim != 2 or a.shape[0] != nx*nz:
            raise Refusal(f'P4c3 XZ {k}: shape {a.shape}, ({nx*nz}, G) expected')
    r = np.arange(nx*nz)
    xc = XZ_LOWER[0] + XZ_PITCH_CM*(r % nx + 0.5)
    zc = XZ_LOWER[1] + XZ_PITCH_CM*(r//nx + 0.5)
    g = mean['flux'].shape[1] - 1
    phi, iv, nsf = mean['flux'][:, g], mean['inverse_velocity'][:, g], mean['nu_sigma_f'][:, g]
    inz = np.abs(zc) < Z_WINDOW_CM
    core = (np.abs(xc) < XZ_CORE_X_CM) & inz
    refl = (np.abs(xc) > XZ_REFL_X_CM) & inz

    def fw(mask, w):
        return float((iv[mask]*w[mask]).sum()/w[mask].sum())
    slice_fw = fw(inz, phi)
    prod_w = fw(inz, nsf*phi)
    core_fw, refl_fw = fw(core, phi), fw(refl, phi)
    return dict(structure=XZ_STRUCTURE, group=int(g), slice_flux_weighted=slice_fw,
                production_weighted=prod_w, production_over_slice=prod_w/slice_fw,
                core_columns=core_fw, reflector_columns=refl_fw,
                reflector_over_core=refl_fw/core_fw, core_over_slice=core_fw/slice_fw)


def attribution_factors(rep: list, beta_T_r, Lambda_T_r, one_d: dict, beta_eff_c4: float,
                        Lambda_surr: float) -> dict:
    """D-a5 per replica (arrays over r), the 1-D values fixed (one_d: surr1d by set)."""
    c4, c2 = one_d[BETA_SET], one_d[LAMBDA_SET]
    col = lambda k: np.array([float(p[k]) for p in rep])         # noqa: E731
    bT = np.asarray(beta_T_r, dtype=float)
    LT = np.asarray(Lambda_T_r, dtype=float)
    s = col('s')
    g_op = bT/s
    gP, gA, Y3, Y3c = col('gamma_P'), col('gamma_A'), col('Y3'), col('Y3_core')
    out = dict(g_op=g_op, radial=Y3/c4['Y1'], axial=gA/c4['gamma1_abs40'],
               multigen=(g_op/gP)/(c4['gamma1_psi']/c4['gamma1_P']), in_core=Y3c/c4['Y1'])
    out['product'] = out['radial']*out['axial']*out['multigen']
    out['product_identity'] = g_op/c4['gamma1_psi']
    out['gap'] = bT/beta_eff_c4
    out['residual'] = out['gap']/out['product']
    for k in BETA_FACTORS:
        out[f'ln_share_{k}'] = np.log(out[k])/np.log(out['gap'])
    L3, NSa, NSc, tbf = col('L3'), col('NS_all'), col('NS_core'), col('t_bf')
    F = dict(F1=np.full(len(rep), Lambda_surr/c2['Lambda1_flat40']), F2=c2['Lambda1_flat40']/L3,
             F3c=L3/NSa, F3a=NSa/NSc, F3b=NSc/tbf, F4=tbf/LT)
    out.update(F)
    out['F3'] = F['F3c']*F['F3a']*F['F3b']
    out['F_product'] = F['F1']*F['F2']*F['F3c']*F['F3a']*F['F3b']*F['F4']
    out['F_target'] = Lambda_surr/LT
    for k in LAMBDA_FACTORS:
        out[f'ln_share_{k}'] = np.log(F[k])/np.log(out['F_target'])
    return out


def attribution_headline(rep: list, one_d: dict, p9c: dict) -> dict:
    """D-a6: the scratch's headline (checks.py): ratios of five-replica means; beta_T,
    Lambda_T, beta_eff(C2), beta_eff(C4) and Lambda_surr from the P9c native record."""
    c4, c2 = one_d[BETA_SET], one_d[LAMBDA_SET]
    col = lambda k: np.array([float(p[k]) for p in rep])         # noqa: E731
    bT = float(p9c['targets']['beta_T'])
    LT = float(p9c['targets']['Lambda_T_s'])
    b0 = float(p9c['reductions']['base']['beta_eff'])
    b4 = float(p9c['reported_sets'][BETA_SET]['beta_eff'])
    Ls = float(p9c['reductions']['base']['Lambda_s'])
    sh = col('s')
    g3op = bT/float(np.mean(sh))
    g3 = float(np.mean(col('gamma_P')))
    gA = float(np.mean(col('gamma_A')))
    yield3 = g3/gA
    yield1 = c4['gamma1_P']/c4['gamma1_abs40']
    b = dict(delayed_birth_share=[float(np.mean(sh)), float(np.std(sh, ddof=1)/math.sqrt(len(sh)))],
             beta_T=bT, beta_eff_C2=b0, beta_eff_C4=b4, gap_total=bT/b0, gap=bT/b4,
             g_op=g3op, gamma_P=g3, gamma_A=gA, gamma1_P_C4=c4['gamma1_P'],
             gamma1_psi_C4=c4['gamma1_psi'], gamma1_abs40_C4=c4['gamma1_abs40'],
             radial=yield3/yield1, axial=gA/c4['gamma1_abs40'],
             multigen=(g3op/g3)/(c4['gamma1_psi']/c4['gamma1_P']),
             in_core=float(np.mean(col('Y3_core')))/yield1,
             axial_bound=(1.0/float(np.mean(col('A_0'))))/c4['gamma1_abs40'])
    b['product'] = b['radial']*b['axial']*b['multigen']
    b['residual'] = b['gap']/b['product']
    b['ln_shares'] = {k: float(np.log(b[k])/np.log(b['gap'])) for k in BETA_FACTORS}
    lam = dict(Lambda_surr=Ls, Lambda_T=LT, Lambda1_flat40=c2['Lambda1_flat40'],
               Lambda1_flat=c2['Lambda1_flat'], L3=float(np.mean(col('L3'))),
               NS_all=float(np.mean(col('NS_all'))), NS_core=float(np.mean(col('NS_core'))),
               t_bf=float(np.mean(col('t_bf'))), IV_core=float(np.mean(col('IV_core'))))
    F = dict(F1=Ls/lam['Lambda1_flat40'], F2=lam['Lambda1_flat40']/lam['L3'],
             F3c=lam['L3']/lam['NS_all'], F3a=lam['NS_all']/lam['NS_core'],
             F3b=lam['NS_core']/lam['t_bf'], F4=lam['t_bf']/LT)
    lam.update(F)
    lam['F3'] = F['F3c']*F['F3a']*F['F3b']
    lam['product'] = float(np.prod([F[k] for k in LAMBDA_FACTORS]))
    lam['target'] = Ls/LT
    lam['ln_shares'] = {k: float(np.log(F[k])/np.log(lam['target'])) for k in LAMBDA_FACTORS}
    return dict(beta=b, Lambda=lam)


def attr_pins(root: Path, p9: Path, p9c: Path, p4c3: Path) -> dict:
    """V-a0: the P9 record (manifest, tfm_layers manifest, case.yaml, the native compare.npz),
    the five exports (case.yaml pins = fact 7) and their meshes, the P9c record (manifest, the
    native counterfactual.json), the P4c3 replicas (fact 4) and the z sets (load_set).
    Refusal (exit 2) on any mismatch; returns what the run needs."""
    mp = p9/'manifest.json'
    if not mp.is_file() or sha256_file(mp) != P9_MANIFEST_SHA256:
        raise Refusal(f'P9 record: {mp} is missing or its sha256 is not the pinned '
                      f'{P9_MANIFEST_SHA256} (V-a0)')
    read_manifest(p9, 'P9 record')
    tman_p = p9/'tfm_layers'/'manifest.json'
    if not tman_p.is_file() or sha256_file(tman_p) != P9_TFM_MANIFEST_SHA256:
        raise Refusal(f'P9 tfm_layers: {tman_p} is missing or not the pinned (V-a0)')
    cnpz = p9/'compare'/'native'/'compare.npz'
    if not cnpz.is_file() or sha256_file(cnpz) != P9_COMPARE_NPZ_SHA256['native']:
        raise Refusal(f'P9 compare: {cnpz} is missing or not the pinned (V-a0)')
    cy = p9/'case'/'case.yaml'
    if not cy.is_file() or sha256_file(cy) != P9_CASE_YAML_SHA256:
        raise Refusal(f'P9 case: {cy} is missing or its sha256 is not the pinned (V-a0)')
    reps = config.load_yaml(cy)['source']['replicas']
    if [r['id'] for r in reps] != list(EXPORT_IDS) \
            or [r['sha256'] for r in reps] != list(EXPORT_SHA256):
        raise Refusal('P9 case: the replicas are not the five pinned exports (fact 7; V-a0)')
    exports = []
    for rep in reps:
        d = cy.parent/rep['path']
        npz = d/EXPORT_NPZ
        if not npz.is_file() or sha256_file(npz) != rep['sha256']:
            raise Refusal(f'export {rep["id"]}: {npz} is missing or its sha256 is not the pin '
                          f'{rep["sha256"]} (V-a0)')
        man = json.loads((d/'manifest.json').read_text())
        for key, want in (('A', MESH_A), ('R1', MESH_R1)):
            got = man.get('meshes', {}).get(key, {})
            if [list(map(float, got.get(f, []))) for f in ('dims', 'lower_left', 'upper_right')] \
                    != [list(map(float, want[f])) for f in ('dims', 'lower_left', 'upper_right')]:
                raise Refusal(f'export {rep["id"]}: mesh {key} is not {want} (V-a0)')
        exports.append(dict(id=rep['id'], npz=npz, sha256=rep['sha256']))
    tman = json.loads(tman_p.read_text())
    per = tman['operators']['primary']['per_replica']
    paired = []
    for rep in reps:
        hit = [p for p in per if str(p['replica']).split(':')[1:2] == [rep['id']]]
        if len(hit) != 1:
            raise Refusal(f'P9 tfm_layers: {len(hit)} per_replica entries for {rep["id"]} (V-a0)')
        paired.append(hit[0])
    if len(per) != N_REPLICAS:
        raise Refusal(f'P9 tfm_layers: {len(per)} per_replica entries, {N_REPLICAS} expected')
    mp = p9c/'manifest.json'
    if not mp.is_file() or sha256_file(mp) != P9C_MANIFEST_SHA256:
        raise Refusal(f'P9c record: {mp} is missing or its sha256 is not the pinned '
                      f'{P9C_MANIFEST_SHA256} (V-a0)')
    read_manifest(p9c, 'P9c record')
    cfp = p9c/P9C_CF_JSON
    if not cfp.is_file() or sha256_file(cfp) != P9C_CF_JSON_SHA256:
        raise Refusal(f'P9c record: {cfp} is missing or not the pinned (V-a0)')
    cf = json.loads(cfp.read_text())
    if cf.get('leg') != 'native' or cf.get('p9_manifest_sha256') != P9_MANIFEST_SHA256 \
            or cf.get('valid') is not True:
        raise Refusal('P9c record: the counterfactual.json is not a valid native record of the '
                      'pinned P9 record (V-a0)')
    tp = cf['targets']['per_replica']
    b_rep = [p['parameters']['operator']['beta_by_family'] for p in paired]
    L_rep = [p['parameters']['operator']['Lambda_c_s'] for p in paired]
    if tp['labels'] != [p['replica'] for p in paired] or tp['beta_by_family'] != b_rep \
            or tp['Lambda_c_s'] != L_rep:
        raise Refusal('P9c targets.per_replica differ from the P9 tfm_layers per_replica (V-a0)')
    mp = p4c3/'manifest.json'
    if not mp.is_file() or sha256_file(mp) != P4C3_MANIFEST_SHA256:
        raise Refusal(f'P4c3 record: {mp} is missing or not the pinned (V-a0)')
    emp = p4c3/'export_record'/'manifest.json'
    if not emp.is_file() or sha256_file(emp) != P4C3_EXPORT_MANIFEST_SHA256:
        raise Refusal(f'P4c3 record: {emp} is missing or not the pinned (V-a0)')
    eman = json.loads(emp.read_text())
    replicas = []
    for seed, sha in P4C3_REPLICA_SHA256.items():
        f = p4c3/'export_record'/f'replica_{seed}.npz'
        if eman['files_sha256'].get(f.name) != sha or not f.is_file() or sha256_file(f) != sha:
            raise Refusal(f'P4c3 record: {f} is missing or not the pinned {sha} (V-a0)')
        replicas.append(dict(seed=seed, npz=f, sha256=sha))
    sets = {name: load_set(root, name) for name in ATTR_V3_SETS}
    return dict(exports=exports, per=paired, beta_T_r=[float(np.sum(b)) for b in b_rep],
                Lambda_T_r=[float(x) for x in L_rep], cf=cf, replicas=replicas, sets=sets)


def load_export(npz: Path) -> dict:
    """The EXPORT_KEYS arrays of one export; Refusal on a missing key or another shape."""
    with np.load(npz, allow_pickle=False) as z:
        out = {}
        for k, shape in EXPORT_KEYS.items():
            if k not in z.files or tuple(z[k].shape) != shape:
                raise Refusal(f'{npz}: {k} missing or not of shape {shape}')
            out[k] = np.array(z[k])
    return out


def _rel_max(a, b) -> float:
    """max |a - b| / max |b| (abs-max denominator); max |a - b| when b is all zero; inf on a
    shape mismatch."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return math.inf
    den = float(np.abs(b).max()) if b.size else 0.0
    num = float(np.abs(a - b).max()) if b.size else 0.0
    return num/den if den > 0 else num


def _floats_of(x, path='') -> dict:
    """Every float of a nested dict/list (headline), keyed by its path."""
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(_floats_of(v, f'{path}.{k}' if path else str(k)))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            out.update(_floats_of(v, f'{path}[{i}]'))
    elif isinstance(x, (float, int, np.floating, np.integer)) and not isinstance(x, bool):
        out[path] = float(x)
    return out


def attr_native(d: Path) -> dict:
    """The native leg's attribution record for V-a4 (manifest-checked)."""
    man = read_manifest(d, '--native')
    rec_p, npz = d/'attribution.json', d/'attribution.npz'
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    if man.get('subcommand') != 'attribution' or rec.get('leg') != 'native' or not npz.is_file():
        raise Refusal(f'--native {d}: not a native-leg attribution record')
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    return dict(arrays=arrays, headline=rec['headline'],
                manifest_sha256=sha256_file(d/'manifest.json'))


def v_a4(arrays: dict, headline: dict, nat: dict) -> dict:
    """V-a4: every per-replica array and every headline float within V_A4_RTOL relative
    (abs-max) of the native leg's."""
    na, nh = nat['arrays'], _floats_of(nat['headline'])
    ch = _floats_of(jsonable(headline))
    arr = {k: _rel_max(arrays[k], na[k]) if k in na else math.inf for k in arrays}
    arr.update({k: math.inf for k in na if k not in arrays})
    hd = {k: (abs(ch[k] - nh[k])/abs(nh[k]) if nh[k] != 0 else abs(ch[k])) if k in nh
          else math.inf for k in ch}
    hd.update({k: math.inf for k in nh if k not in ch})
    worst_a = max(arr.items(), key=lambda kv: kv[1])
    worst_h = max(hd.items(), key=lambda kv: kv[1])
    ok = worst_a[1] <= V_A4_RTOL and worst_h[1] <= V_A4_RTOL
    return dict(rule=(f'V-a4: every per-replica array (abs-max relative) and every headline value '
                      f'within {V_A4_RTOL:g} relative of the native leg\'s'),
                native_manifest_sha256=nat['manifest_sha256'], n_arrays=len(arr),
                n_headline=len(hd), arrays_rel_max=worst_a[1], arrays_worst=worst_a[0],
                headline_rel_max=worst_h[1], headline_worst=worst_h[0], passed=bool(ok))


def cmd_attribution(a, argv) -> int:
    root = Path(a.root)
    check_leg(a.leg)
    if a.leg == 'haswell' and not a.native:
        raise Refusal('--leg haswell needs --native (the native leg\'s record, for V-a4)')
    if a.leg == 'native' and a.native:
        raise Refusal('--native is for the haswell leg only')
    if Path(a.output_dir).exists():
        raise Refusal(f'--output-dir {a.output_dir} exists: outputs are append-only, give a '
                      'fresh one')
    p9 = Path(a.p9_record) if a.p9_record else root/P9_RECORD
    p9c = Path(a.p9c_record) if a.p9c_record else root/P9C_RECORD
    p4c3 = Path(a.p4c3) if a.p4c3 else root/P4C3_RECORD
    pins = attr_pins(root, p9, p9c, p4c3)                          # V-a0 (exit 2)
    nat = attr_native(Path(a.native)) if a.native else None
    t0 = time.time()
    # ---- 3-D, per replica (D-a1, D-a2, D-a3, D-a7 core block, D-p)
    rep = []
    for e in pins['exports']:
        rep.append(tfm3d_replica(load_export(e['npz'])))
    bT_r, LT_r = np.array(pins['beta_T_r']), np.array(pins['Lambda_T_r'])
    # ---- P4c3 XZ (D-a7)
    xz = []
    for r in pins['replicas']:
        with np.load(r['npz'], allow_pickle=False) as z:
            xz.append({k: np.array(z[f'XZ__{XZ_STRUCTURE}__{k}'])
                       for k in ('flux', 'inverse_velocity', 'nu_sigma_f')})
    side = xz_side(xz)
    # ---- 1-D (D-a4) and the reductions (V-a3)
    cf = pins['cf']
    one_d, red, va3 = {}, {}, {}
    for name, s in pins['sets'].items():
        st = S.static_state(s, M_CELLS)
        red[name] = reduction(s, st)
        if name in ATTR_SETS:
            one_d[name] = surr1d(s, st)
        sec, key = ATTR_V3_SETS[name]
        ref = cf[sec][key]
        per = {k: _rel_max(red[name][k], ref[k]) for k in ATTR_V3_KEYS}
        va3[name] = dict(rel=per, rel_max=max(per.values()),
                         set_sha256_equal=bool(red[name]['set_sha256'] == ref['set_sha256']),
                         p9c=f'{sec}.{key}')
    # ---- D-a5 factors, D-a6 headline
    beff4 = float(cf['reported_sets'][BETA_SET]['beta_eff'])
    Lsurr = float(cf['reductions']['base']['Lambda_s'])
    fac = attribution_factors(rep, bT_r, LT_r, one_d, beff4, Lsurr)
    head = attribution_headline(rep, one_d, cf)
    # ---- per-replica arrays
    col = lambda k: np.array([p[k] for p in rep], dtype=float)    # noqa: E731
    arrays = dict(replica=np.arange(1, N_REPLICAS + 1), beta_T=bT_r, Lambda_T=LT_r,
                  B_t=col('B_t'), P_type=col('P_type'), gamma_P_by_family=col('gamma_P_by_family'))
    for k in ('s', 'P_0', 'P_del', 'A_0', 'A_del', 'A_core_0', 'A_core_del', 'gamma_P', 'gamma_A',
              'Y3', 'Y3_core', 'refl_abs_share_prompt', 'refl_abs_share_delayed', 'P', 'L3',
              't_bf', 'NS_all', 'NS_core', 'IV_core'):
        arrays[k] = col(k)
    r1_labels = list(rep[0]['r1'])
    for q in ('gamma', 'prompt_productivity', 'prompt_birth_fraction', 'delayed_birth_fraction'):
        arrays[f'r1_{q}'] = np.array([[p['r1'][lab][q] for lab in r1_labels] for p in rep])
    ykeys = ('y3', 'y_x', 'y_z')
    arrays['proxy_onegen'] = np.array([[p['proxy_onegen'][y] for y in ykeys] for p in rep])
    arrays['proxy_Lpop'] = np.array([[p['proxy_Lpop'][y] for y in ykeys] for p in rep])
    for q in ('onegen', 'Lpop'):                 # (y_x over y_z, y3 over y_z)
        v = arrays[f'proxy_{q}']
        arrays[f'proxy_{q}_ratio'] = np.stack([v[:, 1]/v[:, 2], v[:, 0]/v[:, 2]], axis=1)
    for k, v in fac.items():
        arrays[f'factor_{k}'] = np.asarray(v, dtype=float)
    # ---- uncertainty (se of the per-replica D-a5 values) and side readings
    unc = {k: _ms(v) for k, v in fac.items()}
    stats3d = {k: _ms(arrays[k]) for k in (
        's', 'gamma_P', 'gamma_A', 'Y3', 'Y3_core', 'refl_abs_share_prompt',
        'refl_abs_share_delayed', 'L3', 't_bf', 'NS_all', 'NS_core', 'IV_core')}
    stats3d['gamma_P_by_family'] = _ms(arrays['gamma_P_by_family'])
    r1 = {lab: {q: _ms(arrays[f'r1_{q}'][:, j]) for q in (
        'gamma', 'prompt_productivity', 'prompt_birth_fraction', 'delayed_birth_fraction')}
        for j, lab in enumerate(r1_labels)}
    og, lp = _ms(arrays['proxy_onegen_ratio']), _ms(arrays['proxy_Lpop_ratio'])
    proxy = dict(importances=dict(y3='3-D destination yield', y_x='flat in y (x-z)',
                                  y_z='flat in x and y (1-D)'),
                 onegen=_ms(arrays['proxy_onegen']), Lpop=_ms(arrays['proxy_Lpop']),
                 ratios=['y_x over y_z', 'y3 over y_z'], onegen_ratio=og, Lpop_ratio=lp,
                 log_share_onegen=float(np.log(og['mean'][0])/np.log(og['mean'][1])),
                 log_share_Lpop=float(np.log(lp['mean'][0])/np.log(lp['mean'][1])))
    side.update(core_block_IV_per_production_s=stats3d['IV_core'])
    # ---- validity V-a1..V-a5
    va1 = {n: dict(rel=v['V_a1_rel'], passed=bool(v['V_a1_rel'] <= V_A1_RTOL))
           for n, v in one_d.items()}
    id_b = np.abs(fac['product'] - fac['product_identity'])/np.abs(fac['product_identity'])
    id_L = np.abs(fac['F_product'] - fac['F_target'])/np.abs(fac['F_target'])
    res5 = abs(head['beta']['gap']/head['beta']['product'] - 1.0)
    validity = {
        'V-a0': dict(passed=True, p9_manifest_sha256=P9_MANIFEST_SHA256,
                     tfm_manifest_sha256=P9_TFM_MANIFEST_SHA256,
                     case_yaml_sha256=P9_CASE_YAML_SHA256,
                     compare_npz_sha256=P9_COMPARE_NPZ_SHA256['native'],
                     export_npz_sha256=[e['sha256'] for e in pins['exports']],
                     per_replica_labels=[p['replica'] for p in pins['per']],
                     p9c_manifest_sha256=P9C_MANIFEST_SHA256,
                     p9c_counterfactual_json_sha256=P9C_CF_JSON_SHA256,
                     p4c3_manifest_sha256=P4C3_MANIFEST_SHA256,
                     p4c3_export_manifest_sha256=P4C3_EXPORT_MANIFEST_SHA256,
                     p4c3_replica_sha256={str(r['seed']): r['sha256'] for r in pins['replicas']},
                     set_sha256={n: s.sha256 for n, s in pins['sets'].items()}),
        'V-a1': dict(rule=(f'A_nn^-1 (q_0 + q_del) reproduces phi0 within {V_A1_RTOL:g} (abs-max '
                           'relative), each 1-D set'), per=va1,
                     passed=all(v['passed'] for v in va1.values())),
        'V-a2': dict(rule=(f'per replica radial axial multigen = g_op/gamma1_psi(C4) and F1 F2 F3c '
                           f'F3a F3b F4 = Lambda_surr/Lambda_T,r, each within {V_A2_RTOL:g} '
                           'relative'), beta_rel=id_b, Lambda_rel=id_L,
                     passed=bool(id_b.max() <= V_A2_RTOL and id_L.max() <= V_A2_RTOL)),
        'V-a3': dict(rule=(f'the 1-D reductions recomputed by reduction equal P9c\'s '
                           f'reductions.base and reported_sets within {V_A3_RTOL:g} relative '
                           f'(abs-max per array; keys {list(ATTR_V3_KEYS)}; set sha256 equal)'),
                     per=va3, passed=all(v['rel_max'] <= V_A3_RTOL and v['set_sha256_equal']
                                         for v in va3.values())),
        'V-a5': dict(rule=f'|gap/product - 1| <= {V_A5_MAX:g} for the headline',
                     abs_residual=res5, passed=bool(res5 <= V_A5_MAX)),
    }
    if a.leg == 'haswell':
        validity['V-a4'] = v_a4(arrays, head, nat)
    valid = all(v['passed'] for v in validity.values())
    out = fresh_dir(a.output_dir)
    rec = dict(card=CARD_P9D, wording=WORDING, leg=a.leg, p9_record=rel(p9, root),
               p9c_record=rel(p9c, root), p4c3_record=rel(p4c3, root),
               native=rel(a.native, root) if a.native else None,
               definitions=ATTR_DEFINITIONS, scratch_keys=SCRATCH_KEYS,
               uncertainty_note=('se over the five TFM replicas only; the 1-D side is the fixed '
                                 'surrogate of record and its tally uncertainty is not '
                                 'propagated (OQ-98)'),
               replicas=dict(labels=[p['replica'] for p in pins['per']],
                             exports=[e['id'] for e in pins['exports']],
                             beta_T=bT_r, Lambda_T_s=LT_r),
               one_d=one_d, reductions=red, tfm3d=stats3d, r1_signature=r1,
               headline=head, factors=unc, side_readings=side, proxy=proxy,
               arrays=sorted(arrays), validity=validity, valid=bool(valid))
    if not valid:
        rec['stop'] = 'a validity item failed: stop for the owner'
    np.savez(out/'attribution.npz', **arrays)
    write_json(out/'attribution.json', rec)
    code = EXIT_DONE if valid else EXIT_FAIL
    write_manifest(out, 'attribution', dict(passed=bool(valid), exit_code=code), argv,
                   dict(leg=a.leg), card=CARD_P9D)
    b, L = head['beta'], head['Lambda']
    print(f'attribution {a.leg}: radial {b["radial"]:.6f} +- {unc["radial"]["se"]:.4f}, axial '
          f'{b["axial"]:.6f}, multigen {b["multigen"]:.6f}, product {b["product"]:.6f} (gap '
          f'{b["gap"]:.6f}); F1 {L["F1"]:.4f} F2 {L["F2"]:.4f} F3 {L["F3"]:.4f} F4 {L["F4"]:.4f}; '
          'validity ' + ', '.join(f'{k} {v["passed"]}' for k, v in validity.items())
          + f' ({time.time() - t0:.1f} s after the pins)')
    return code


# ======================================================================== main
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='surrogate_tfm.py', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog='Exit codes: 0 done, 1 a validity check failed (record '
                                        'written), 2 invalid input or other error.')
    sub = ap.add_subparsers(dest='cmd', required=True)
    root_help = ('repository root holding configs/ and 00runs/ (default: this tool\'s tree; '
                 'from a worktree give the main checkout)')
    c = sub.add_parser('case', help='write the layer case YAML for run_tfm')
    c.add_argument('--output-dir', required=True, help='fresh directory (append-only)')
    c.add_argument('--root', default=str(REPO), help=root_help)
    c.add_argument('--r1-config', default=None,
                   help=f'the R1 case of record (default <root>/{R1_CONFIG}; sha256 pinned)')
    s = sub.add_parser('surrogate', help='the surrogate kernels on the TFM run\'s omega (V1, V2)')
    s.add_argument('--output-dir', required=True, help='fresh directory (append-only)')
    s.add_argument('--tfm-run', required=True,
                   help='run_tfm output directory whose tfm_kernel.npz omega is used')
    s.add_argument('--leg', required=True, choices=LEGS,
                   help='BLAS leg (haswell needs OPENBLAS_CORETYPE=Haswell, native unset)')
    s.add_argument('--root', default=str(REPO), help=root_help)
    p = sub.add_parser('compare', help='V0-V6 and the readings R-a to R-h')
    p.add_argument('--output-dir', required=True, help='fresh directory (append-only)')
    p.add_argument('--tfm-run', required=True, help='run_tfm output directory of the layer case')
    p.add_argument('--surrogate', required=True, help='surrogate output directory (one leg)')
    p.add_argument('--case', required=True, help='case output directory')
    p.add_argument('--r1-r2', default=None, help=f'R1 r2 run directory (default <root>/{R1_R2_DIR})')
    p.add_argument('--root', default=str(REPO), help=root_help)
    f = sub.add_parser(
        'counterfactual',
        help='P9c: the beta- and beta+Lambda-matched CASMO-2 kernels against the P9 TFM pair',
        description=('Card ' + CARD_P9C + ': the adjoint-weighted reduction (N, beta_eff, '
                     'Lambda) of the CASMO-2 plane set; counterfactual (i) scales each '
                     "family's beta so beta_eff,i equals the TFM operator's pooled beta of the "
                     'P9 replicas (5-replica mean), (ii) also scales v so Lambda equals the '
                     'TFM Lambda_c; their forward m = 8 kernels on the P9 omega grid, the '
                     'whole-core ratio |theta|/|ref| (own normalization) and phase, the 7 '
                     'diagonal core pairs, and the point-kinetics forms (1 + s Lambda)/D of '
                     'every side. Validity V-c1 to V-c5 and C-0a; C-i (|r - 1| <= 1.3e-2 on '
                     '[0.01, 1] rad/s) and C-ii ([0.01, 316.2] rad/s) judged on the native '
                     'leg. Reductions of CASMO-4, CASMO-8 and the P4b record set reported. '
                     'Writes counterfactual.json, counterfactual.npz (readings only when '
                     'valid), kernels/{base,beta,beta_lambda} and manifest.json last.'),
        epilog=('Exit codes: 0 every judged item passes; 1 a judged item fails, record written '
                '(a validity failure, V-c1 to V-c5 or C-0a, writes no readings); 2 invalid '
                'input, a pin mismatch (V-c0), a refusal or a non-fresh --output-dir.'))
    f.add_argument('--output-dir', required=True, help='fresh directory (append-only)')
    f.add_argument('--leg', required=True, choices=LEGS,
                   help='BLAS leg (haswell needs OPENBLAS_CORETYPE=Haswell, native unset)')
    f.add_argument('--p9-record', default=None,
                   help=f'the P9 record directory (default <root>/{P9_RECORD}; sha256 pinned)')
    f.add_argument('--native', default=None,
                   help='the native leg\'s counterfactual output (required with --leg haswell, '
                        'for V-c5; refused with --leg native)')
    f.add_argument('--root', default=str(REPO), help=root_help)
    t = sub.add_parser(
        'attribution',
        help='P9d1: the attribution of the P9c beta and Lambda gaps (3-D and 1-D reductions)',
        description=('Card ' + CARD_P9D + ': the attribution of the two gaps P9c left open, '
                     'beta_T/beta_eff(CASMO-4) and Lambda_surr/Lambda_T, from the five P9 TFM '
                     'exports (mesh A and R1 born-type tallies; case.yaml pins), the P9 '
                     'per-replica operator parameters, the P9c native counterfactual record, the '
                     'CASMO-2, -4, -8 z sets (one-generation fates on the neutron block without '
                     'fission, m = 8) and the five P4c3 replicas (XZ thermal 1/v). Beta: radial, '
                     'axial and multigeneration factors (product = g_op/gamma1_psi(C4)) with the '
                     'in-core yield and the R1 birth-radius signature; Lambda: the chain F1 F2 '
                     'F3c F3a F3b F4 = Lambda_surr/Lambda_T. Headlines are ratios of five-replica '
                     'means; uncertainties the se (ddof 1) of the per-replica factors; the 1-D '
                     'tally uncertainty is not propagated. Also the side readings and the '
                     'importance-proxy projection. Validity V-a0 (pins; exit 2) to V-a5 (V-a4 on '
                     'the haswell leg against --native). Writes attribution.json, '
                     'attribution.npz (per-replica arrays) and manifest.json last.'),
        epilog=('Exit codes: 0 every validity item passes; 1 one fails, the record written; 2 '
                'invalid input, a pin mismatch (V-a0), a refusal or a non-fresh --output-dir.'))
    t.add_argument('--output-dir', required=True, help='fresh directory (append-only)')
    t.add_argument('--leg', required=True, choices=LEGS,
                   help='BLAS leg (haswell needs OPENBLAS_CORETYPE=Haswell, native unset)')
    t.add_argument('--p9-record', default=None,
                   help=f'the P9 record directory (default <root>/{P9_RECORD}; sha256 pinned)')
    t.add_argument('--p9c-record', default=None,
                   help=f'the P9c record directory (default <root>/{P9C_RECORD}; sha256 pinned)')
    t.add_argument('--p4c3', default=None,
                   help=f'the P4c3 record directory (default <root>/{P4C3_RECORD}; the replicas '
                        'sha256 pinned)')
    t.add_argument('--native', default=None,
                   help='the native leg\'s attribution output (required with --leg haswell, for '
                        'V-a4; refused with --leg native)')
    t.add_argument('--root', default=str(REPO), help=root_help)
    return ap


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        a = parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_INVALID if exc.code else EXIT_DONE
    fn = dict(case=cmd_case, surrogate=cmd_surrogate, compare=cmd_compare,
              counterfactual=cmd_counterfactual, attribution=cmd_attribution)[a.cmd]
    try:
        return fn(a, argv)
    except Refusal as exc:
        print(f'surrogate_tfm {a.cmd}: refused: {exc}', file=sys.stderr)
        return EXIT_INVALID
    except Exception as exc:                        # any other error: exit 2, no manifest
        print(f'surrogate_tfm {a.cmd}: error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return EXIT_INVALID


if __name__ == '__main__':
    sys.exit(main())
