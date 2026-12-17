"""TFM-C P7c2 (card TASK-20261002-02, P7c section and the P7c addendum, E7-E9):
the R1 case of record and the register, written from the card, the
committed configs (a49a391, c76c05d) and the run tree
``00runs/tfm_c/2026-10-09/p7c-r1/`` (the runs of record ``r2/{A,R1,A_set,
attribution}`` after the owner's post-results notes update; the first round
``{A,R1,A_set,attribution}`` stays as history).

Without ``00runs/`` (CI) the config and register tests run; they pin the
layout of ``configs/tfm/triga_p3_R1.yaml`` as the addendum (E7) fixes it, the
one-line change of ``triga_p3_A.yaml`` (Q3: the register pin only) -- both on
the configs as committed at c76c05d, the configs of the runs of record (TFM-C
P8b, 4e80b65, adds the ``reporting.wp5`` block only: the configs at c76c05d
are read with ``git show``, or are the committed files minus that block,
checked by their file sha256; tests/tfm_p8b_configs.py, G1 in
tests/test_tfm_c_p8b.py) -- and the
two entries appended to ``configs/tfm/registers/triga_p3.yaml`` (E8): the
scalar entry ``r1-lambda-vs-ifp-scalar`` registers exactly ``R1:pk_ifp`` /
``Lambda_c`` / ``scalar`` and maps to the LAMBDA component; the
preregistered text stays byte for byte (the register at a49a391 is the
committed one minus the post-results paragraph, the owner's "Notes-only
update" of 2026-10-10, marked as such); ``secondary-convention`` matches
nothing and quotes the convention record at 3 significant digits. Every P5
entry and the P5-era configs are kept (pinned digests; re-derived from git
when its history is present). In-memory mutants of these records (the
addendum's DM11-DM13 and the implementer's config and register mutants)
are detected by the same checks.

With ``00runs/`` the real-data tests re-derive, with independent numpy:

* E7: the bindings (each kernel by id and npz sha256, its mesh, the build
  link pinning the four kernel manifests); every V6 gate of the run of
  record from its npz and records (kernel check, TFM against PK,
  additivity, Lambda conventions, identity parameters and k, the no-kernel
  share on the pooled support of both sets, the register match); the band
  kernel term with the two R1 kernels;
* E8: every one of the 79 candidates under the component-and-residual rule
  (the P5 module's own decomposition and rule, on the r2 arrays), the
  table (79/79, exactness <= 1e-12) and the scalar entry's measured values;
* the A re-pin (bitwise to ``p5-r6/A`` but case and source sha256, the same
  candidates and registering entries) and the A_set identity (A_set K
  against the R1 run's cross-mesh K to 1e-12);
* r2 equal to the first round bitwise but the register-derived fields.

The pooled-kernel limit (the owner's "Record now, revisit in a later card",
2026-10-10) is reported in the record and not gated here.
"""
from __future__ import annotations

import copy
import fnmatch
import functools
import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, tfm
from path_probe import readable, readable_file

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'configs' / 'tfm'
R1_CFG = CFG / 'triga_p3_R1.yaml'
A_CFG = CFG / 'triga_p3_A.yaml'
REGISTER = CFG / 'registers' / 'triga_p3.yaml'
TOOL_PATH = ROOT / 'tools' / 'tfm_c_attribution.py'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# the P5 module's own decomposition and attribution rule (module object only)
P5 = _load('_tfm_c_p5_helpers_for_p7c2', ROOT / 'tests' / 'test_tfm_c_p5.py')


def _git_env():
    """os.environ without any GIT_* key, for every git process here."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canon(d) -> str:
    """sha256 of a JSON-canonical dump (sorted keys, no spaces), written here."""
    return sha_bytes(json.dumps(d, sort_keys=True, separators=(',', ':')).encode())


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def read_json(path):
    return json.loads(Path(path).read_text())


def _words(text) -> str:
    return ' '.join(str(text).split())


# ======================================================================== pins

P5_ERA = '7d3d6f3'        # the commit before P7c2 (configs unchanged since 502693c)
PREREG = 'a49a391'        # P7c2 configs and register before the run of record
NOTES_UPDATE = 'c76c05d'  # the owner's post-results notes update, re-pinned

REGISTER_SHA = '48fc20ea31a1f47adf6f67d6deedbc6028ee2f512d216f2b2b2e1ffa92b72c7f'
PREREG_REGISTER_SHA = '8473c6239e8fdccca532db570f35206a90fc3aa7adb10ef8687b8d9658743e24'
P5_REGISTER_SHA = '6c27b3389f5ef1fc31fc88647c0f1e96b8bbde2eb78002f714ad3c136db2250a'

CASE_R2 = {   # case_sha256, physics_sha256 of the runs of record (the configs at c76c05d)
    'A': ('a39ce04b076e964fba96b31d7e1f107e08b38a0e08478e4fc59439a81dbc562c',
          '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'R1': ('22ebab499382ce7520eca33470975f2bfbc3292aadb3027414642fc1de061f9e',
           '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524')}
CASE = {   # of the committed configs since TFM-C P8b (reporting.wp5 added; physics unchanged)
    'A': ('0de5fc62c99eeff03df27e5b0f3d3da2ac42db117e0cab9ccc6c2696f8b7b7e4',
          '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'R1': ('2e0d90ec9223bcc7b8fd14ba187f8e5590f63a41c1b59ad63accee01be7092dc',
           '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524')}

# the configs of the runs of record (c76c05d): git show, or the committed files minus
# the P8b block (either checked by the file sha256)
P8B = _load('_tfm_p8b_configs_for_p7c2', ROOT / 'tests' / 'tfm_p8b_configs.py')


def record_bytes(case) -> bytes:
    """configs/tfm/triga_p3_<case>.yaml as at c76c05d (the runs of record)."""
    return P8B.pre_p8b_bytes(ROOT, case, P8B.RUNS_OF_RECORD)[0]


def record_yaml(case):
    return yaml.safe_load(record_bytes(case))

RUNS = '../../00runs/tfm_c/2026-10-09/p7c-r1'
R1_SET = (('fs701_R1', f'{RUNS}/fs_seed701/export_R1',
           '018021ca175f825a1f017d860eb5d2be5fca07b84724448ab8f12e1a54ddfa9b'),
          ('fs702_R1', f'{RUNS}/fs_seed702/export_R1',
           'd965ddc9efabcd30546c8c3c93e09dab1d28bf3d022341fdbb081c77ab6224bc'))
A_SET = (('fs701_A', f'{RUNS}/fs_seed701/export_A',
          '0b20bb44ed2f062b1617d87db6c9f08dad84430ae92b00ba4f309d4a03b912f1'),
         ('fs702_A', f'{RUNS}/fs_seed702/export_A',
          'baa6c11d1534b1bdfb3e86882947a53a29df17e8f919ed477511534c203ac4e6'))
LINK_SHA = '4827a482d27b1ac5b5bd5d859c3d9fefde5a6c01236163f52b79e031757861a4'
GATE_RECORDS = (
    {'id': 'gates_v2_p2', 'path': '../../00runs/tfm_b_p2/2026-10-02/gates_v2/manifest.json',
     'sha256': 'e5e68d6321d0a25b82eed42413f7923b338d43f2c1b366c6526a1f100d42a6dd'},
    {'id': 'gates_v2_p3', 'path': '../../00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json',
     'sha256': 'c2865f0e312fc25fe93f3d0eb7ba3433fc07561466ad3ca664a72e9244ed9dbc'},
    {'id': 'build_link_p7c', 'path': f'{RUNS}/build_link/manifest.json', 'sha256': LINK_SHA})
# the kernel MANIFEST sha256 values the build link pins (the sets pin each npz)
KERNEL_MANIFEST_SHA = {
    'fs701_A': '2bf35c4b1c16d4afc78ee4625e72400c91fa7e730421cdcc0a2a567a22568373',
    'fs701_R1': '7bc1d85bd39d914b577010dc1c418e42feb99c58e52a4d87cefa513afb7fd7e9',
    'fs702_A': 'c3dd25f87497fd2642879a6cd63e6be48ad156a58b2292894a305cca1e58e71d',
    'fs702_R1': 'c7b890c16345d96929505d8f1fa45062194ff27311c74f569edbbf819270163d'}
MESH_DIMS = {'R1': [10, 10, 10], 'A': [8, 8, 4]}

R1_VARIANTS = [   # E7, in this order; two_moment_own explicitly two_moment (H-9)
    {'id': 'two_moment', 'kernel_policy': 'two_moment'},
    {'id': 'binned', 'kernel_policy': 'binned>two_moment'},
    {'id': 'binned_shift', 'kernel_policy': 'binned_shift>two_moment'},
    {'id': 'two_moment_own', 'kernel_policy': 'two_moment', 'shape_source': 'own'},
    {'id': 'exponential', 'kernel_policy': 'exponential', 'shape_source': 'own'},
    {'id': 'family', 'grouping': 'family'},
    {'id': 'blind', 'grouping': 'blind'}]
R1_SYSTEMATICS = [
    {'id': 'kernel_form', 'variants': ['binned', 'binned_shift', 'two_moment', 'exponential']},
    {'id': 'tilt_vs_shift', 'variants': ['binned_shift']},
    {'id': 'shape_source', 'reference': 'two_moment', 'variants': ['two_moment_own']},
    {'id': 'grouping', 'variants': ['family', 'blind']}]
KERNEL_CHECK_BANDS = [{'omega_max': 10.0, 'rtol': 1e-4}, {'omega_max': 100.0, 'rtol': 2e-3}]

# the paths E7 changes (the rest of the R1 config is the P5-era one) and the
# canonical digest of that rest (equal at P5_ERA and at HEAD); A: the register pin
R1_CHANGED = (('description',), ('source', 'fixed_source'), ('source', 'gate_records'),
              ('operator', 'kernel_policy'), ('variants',),
              ('verification', 'identity', 'lambda_conventions', 'eigen_variant'),
              ('verification', 'identity', 'kernel_check'), ('reporting', 'systematics'),
              ('reporting', 'cross_mesh', 'fixed_source'), ('reporting', 'register', 'sha256'))
R1_REST_DIGEST = '08a08a74c6c6cf65ae9c2a7c772f88301f29e9bdf1b7a0842e9b65d30bce3c93'
A_CHANGED = (('reporting', 'register', 'sha256'),)
A_REST_DIGEST = '3335bb57bc961b859c351eab384af56daec1ab0b87a56f062d9b9128e8946c32'
# the A file's bytes with its register sha256 replaced by a placeholder (equal at
# P5_ERA with the P5 pin and at HEAD with the new one: one changed line)
A_BYTES_DIGEST = 'd3bafa65d3c1355ce4af3bee9d782d051d1c384bab3f47520d09891d12cfef03'
PIN_PLACEHOLDER = b'<REGISTER-SHA256>'

P7C_ENTRIES = ('r1-lambda-vs-ifp-scalar', 'secondary-convention')
P7C_MARKER = ('  # --- added before the P7c run of record (card P7c addendum, E8; '
              'preregistered) ---\n')
SCALAR_MATCH = {'comparison': 'R1:pk_ifp', 'observable': 'Lambda_c', 'band': 'scalar'}
# the owner's post-results notes update (c76c05d), byte for byte as committed
POST_RESULTS = (
    "      Post-results notes update (owner 2026-10-10): the run of record\n"
    "      (00runs/tfm_c/2026-10-09/p7c-r1/R1, the pooled P7c R1 kernel set) gives\n"
    "      R1:pk_ifp Lambda_c 5.1711e-5 s against IFP 5.0699e-5 s, +1.995 %, z 3.30,\n"
    "      registered by this entry and passing the register's rule\n"
    "      (00runs/tfm_c/2026-10-09/p7c-r1/attribution/attribution_table.json). The\n"
    "      preregistered estimate above (+1.75 % / +1.84 %, the P7 what-if, one kernel per\n"
    "      case) is the original text and stays unchanged; the match and the cause\n"
    "      hypothesis are unchanged.\n")
# the preregistered (a49a391) text of the scalar entry, as quoted values
PREREG_CAUSE = ('5.13e-5 s (two_moment, P5: +1.22 % against IFP\'s 5.07e-5 s, inside the '
                'scalar limit) to about 5.16e-5 s (P7 what-if: +1.75 % / +1.84 % against the '
                'limit of about 1.41 %, floor plus 2 sigma)',
                '+0.94 % / +1.00 %, z 5.73 / 6.09', 'eigen-vs-fixed-source-moments',
                'TFM-against-IFP weighting of r1-lambda-vs-ifp')
PREREG_NOTES = ('Added before the P7c run of record (preregistered, card P7c addendum, E8',
                'the R1:pk_ifp Lambda_c difference 8.88e-7 / 9.34e-7 s against the limit '
                '7.16e-7 / 7.13e-7 s (floor 2e-3 |ref| plus 2 sigma), relative 1.75 % / 1.84 %, '
                'z 2.89 / 3.05, unregistered in both',
                'Lambda_c^op 5.1587e-5 / 5.1633e-5 s against the IFP 5.0699e-5 s',
                'Lambda_c^op 5.1317e-5 s, difference 6.18e-7 s, relative 1.22 %, z 1.98, passing',
                'global fixed-source mean time is 5.7841e-5 / 5.7875e-5 s against the '
                'eigenvalue replica mean 5.7302e-5 s')

# the N3 values of the convention record (card H-7; the real-data test reads them
# from the record itself): (field, value, how the notes quote it)
CONVENTION_SHA = '1d8ffaacd22978012b62a50e2566bcc8a987b73800b9af95904b7380da6af6e8'
N3 = {
    'table.R1.K.on.max_ratio': 0.0181849370830405,
    'table.A.K.on.max_ratio': 0.0038945927909894923,
    'table.R1.K.off.max_ratio': 1.592193823492185e-05,
    'table.A.K.off.max_ratio': 7.113912285213642e-06,
    'table.R1.scalars.beta_p3.relative_delta_on': -2.2364097309487208e-05,
    'table.R1.scalars.beta_p3.ratio_on': 0.00350228774687323,
    'table.R1.scalars.Lambda_TFM_p3_s.relative_delta_on': 8.9682462631836e-06,
    'table.A.scalars.Lambda_TFM_p3_s.relative_delta_on': 7.242546980469942e-06,
    'table.R1.scalars.Lambda_c_op_s.relative_delta_on': 8.968246208885568e-06,
    'table.A.scalars.Lambda_c_op_s.relative_delta_on': 7.242546521093087e-06,
    'table.R1.scalars.Lambda_IFP_s.relative_delta_on': 1.3758400870354565e-08,
    'table.R1.K.on.at.omega_rad_s': 5011.872336272725,
    'table.A.K.on.at.omega_rad_s': 1258.9254117941687,
    'claim_band_with_delta.delta_on_R1_side.claimed_intervals_rad_s[0][1]': 31.622776601683793,
    'claim_band_with_delta.delta_on_R1_side.n_claimed': 36}


def sig(x, n=3, plus=False) -> str:
    """x to n significant digits as the register writes it: 1.82e-2, -2.24e-5,
    +8.97e-6 (signed exponent without zero padding)."""
    m, e = f'{x:.{n - 1}e}'.split('e')
    s = f'{m}e{int(e)}'
    return ('+' + s) if plus and x > 0 else s


def n3_quotes(v) -> list:
    """The quotes the secondary-convention notes must carry, built from the
    N3 values ``v`` (field -> value) at 3 significant digits."""
    return [
        f"table.R1.K.on.max_ratio = {sig(v['table.R1.K.on.max_ratio'])} (production/src, "
        f"{v['table.R1.K.on.at.omega_rad_s']:.0f} rad/s), against the rule's 0.1",
        f"table.A.K.on.max_ratio {sig(v['table.A.K.on.max_ratio'])} (births/nu, "
        f"{v['table.A.K.on.at.omega_rad_s']:.0f} rad/s)",
        f"the off arm, the clock alone: table.R1.K.off.max_ratio "
        f"{sig(v['table.R1.K.off.max_ratio'])} and table.A.K.off.max_ratio "
        f"{sig(v['table.A.K.off.max_ratio'])}",
        f"table.R1.scalars.beta_p3 relative_delta_on "
        f"{sig(v['table.R1.scalars.beta_p3.relative_delta_on'])} (ratio_on "
        f"{sig(v['table.R1.scalars.beta_p3.ratio_on'])} se)",
        f"table.<mesh>.scalars.Lambda_TFM_p3_s relative_delta_on "
        f"{sig(v['table.R1.scalars.Lambda_TFM_p3_s.relative_delta_on'], plus=True)} (R1) and "
        f"{sig(v['table.A.scalars.Lambda_TFM_p3_s.relative_delta_on'], plus=True)} (A)",
        f"Lambda_c_op_s {sig(v['table.R1.scalars.Lambda_c_op_s.relative_delta_on'], plus=True)}"
        f" (R1) and {sig(v['table.A.scalars.Lambda_c_op_s.relative_delta_on'], plus=True)} (A)",
        f"Lambda_IFP_s {sig(v['table.R1.scalars.Lambda_IFP_s.relative_delta_on'], plus=True)}",
        f"[0.01, "
        f"{v['claim_band_with_delta.delta_on_R1_side.claimed_intervals_rad_s[0][1]']:.1f}] rad/s, "
        f"{v['claim_band_with_delta.delta_on_R1_side.n_claimed']} points, equal to as_recorded",
        f'{CONVENTION_SHA[:8]}..., verdict "P3/P5 stand", failed []']


# ===================================================== config checks (pure)

def _get(d, path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _drop(d, paths):
    d = copy.deepcopy(d)
    for p in paths:
        x = _get(d, p[:-1])
        if isinstance(x, dict):
            x.pop(p[-1], None)
    return d


def _set_block(set_id, mesh, pins):
    return {'id': set_id, 'mesh': mesh,
            'replicas': [{'id': i, 'path': p, 'sha256': s} for i, p, s in pins]}


def r1_layout_failures(raw) -> list:
    """What the raw R1 config (a YAML mapping) violates of E7 as the
    addendum fixes it; [] for the committed case of record."""
    bad = []

    def want(cond, what):
        if not cond:
            bad.append(what)
    op = raw.get('operator', {})
    want(op.get('kernel_policy') == 'binned_moment>two_moment', 'primary kernel_policy')
    want(op.get('shape_source') == 'pooled', 'primary shape_source pooled')
    want(_get(raw, ('source', 'fixed_source')) == _set_block('p7c_ce_R1', 'R1', R1_SET),
         'source.fixed_source: the R1 set {fs701_R1, fs702_R1} by npz sha256')
    want(_get(raw, ('reporting', 'cross_mesh', 'fixed_source')) ==
         _set_block('p7c_ce_A', 'A', A_SET),
         'reporting.cross_mesh.fixed_source: the A set {fs701_A, fs702_A}')
    want(_get(raw, ('source', 'gate_records')) == list(GATE_RECORDS),
         'source.gate_records: gates_v2_p2, gates_v2_p3, build_link_p7c')
    want(_get(raw, ('verification', 'identity', 'gate_record')) == 'gates_v2_p3',
         'identity gate_record gates_v2_p3')
    want(raw.get('variants') == R1_VARIANTS, 'variants (order and policies)')
    want(_get(raw, ('verification', 'identity', 'lambda_conventions')) ==
         {'rtol': 1e-4, 'eigen_variant': 'two_moment'}, 'lambda_conventions')
    want(_get(raw, ('verification', 'identity', 'kernel_check')) ==
         {'bands': KERNEL_CHECK_BANDS}, 'kernel_check bands (mesh A thresholds)')
    want(_get(raw, ('reporting', 'systematics')) == R1_SYSTEMATICS, 'systematics')
    want(_get(raw, ('reporting', 'register')) ==
         {'path': 'registers/triga_p3.yaml', 'sha256': REGISTER_SHA, 'require_registered': True},
         'register pin and require_registered')
    want(raw.get('threads') == 12, 'threads 12')
    want(raw.get('name') == 'triga_p3_R1' and _get(raw, ('source', 'mesh')) == 'R1',
         'name and source mesh')
    ids = [r['id'] for r in _get(raw, ('source', 'replicas'), [])] + \
        [r['id'] for r in (_get(raw, ('source', 'fixed_source', 'replicas')) or [])] + \
        [r['id'] for r in (_get(raw, ('reporting', 'cross_mesh', 'fixed_source', 'replicas'))
                           or [])] + [g['id'] for g in (_get(raw, ('source', 'gate_records'))
                                                        or [])]
    want(len(ids) == len(set(ids)), 'unique ids across replicas, kernels and gate records')
    want(canon(_drop(raw, R1_CHANGED)) == R1_REST_DIGEST, 'everything else unchanged (P5)')
    desc = _words(raw.get('description', ''))
    want('binned_moment>two_moment bound to the P7c R1 fixed-source kernel set' in desc
         and 'the P7c A kernel set' in desc, 'description says what the case binds')
    return bad


def a_config_failures(text: bytes) -> list:
    """What the A config's bytes violate of Q3 (the register pin only)."""
    bad = []
    raw = yaml.safe_load(text)
    if _get(raw, ('reporting', 'register', 'sha256')) != REGISTER_SHA:
        bad.append('register pin')
    if text.count(REGISTER_SHA.encode()) != 1 or \
            sha_bytes(text.replace(REGISTER_SHA.encode(), PIN_PLACEHOLDER)) != A_BYTES_DIGEST:
        bad.append('a change besides the register pin')
    if canon(_drop(raw, A_CHANGED)) != A_REST_DIGEST:
        bad.append('the resolved rest changed')
    return bad


# ================================================ register checks (pure)

def component_by_tool(entry_id):
    """The attribution tool's component of an entry id (longest prefix)."""
    return _tool()._component_key(entry_id)


@functools.lru_cache(maxsize=None)
def _tool():
    return _load('_tfm_c_attribution_for_p7c2', TOOL_PATH)


def candidate_universe():
    """Every candidate key the TRIGA cases can form: (comparison, observable,
    band) over the meshes, the comparisons, the field observables and the
    scalars."""
    bands = list(P5.BAND_EDGES) + ['scalar']
    obs = [f'{d}/{m}' for d in ('births', 'production')
           for m in ('nu', 'src', 'nu_lower', 'nu_upper')] + ['beta', 'Lambda_c', 'k']
    comps = [f'{m}:{c}' for m in ('A', 'R1') for c in ('pk_tfm_own', 'pk_ifp', 'pk_worth')] + [
        'R1:cross_mesh_A']
    return [{'comparison': c, 'observable': o, 'band': b} for c in comps for o in obs
            for b in bands]


def matches(entry, cand) -> bool:
    """The register's match semantics (schema: fnmatch, case-sensitive; a
    missing key matches everything), written here."""
    m = entry.get('match') or {}
    return all(fnmatch.fnmatchcase(str(cand[k]), str(m.get(k, '*')))
               for k in ('comparison', 'observable', 'band'))


def scalar_entry_failures(data) -> list:
    """What the register (a mapping) violates of E8 for r1-lambda-vs-ifp-scalar."""
    bad = []
    ents = {e['id']: e for e in data['entries']}
    e = ents.get('r1-lambda-vs-ifp-scalar')
    if e is None:
        return ['no entry r1-lambda-vs-ifp-scalar']
    if not e['id'].startswith('r1-lambda-vs-ifp'):
        bad.append('id prefix')
    if dict(e['match']) != SCALAR_MATCH:
        bad.append('match block')
    if e.get('status', 'open') != 'open':
        bad.append('status')
    hits = [c for c in candidate_universe() if matches(e, c)]
    if hits != [SCALAR_MATCH]:
        bad.append(f'registers {len(hits)} candidates')
    if P5.component_of(e['id']) != 'LAMBDA' or component_by_tool(e['id']) != 'LAMBDA':
        bad.append('component LAMBDA')
    cause, notes = _words(e['cause_hypothesis']), _words(e.get('notes', ''))
    if not all(_words(q) in cause for q in PREREG_CAUSE):
        bad.append('preregistered cause hypothesis')
    if not all(_words(q) in notes for q in PREREG_NOTES):
        bad.append('preregistered notes')
    if _words(POST_RESULTS) not in notes or notes.count('Post-results notes update') != 1 or \
            not notes.endswith(_words(POST_RESULTS)):
        bad.append('post-results paragraph')
    if not (e['owner'].strip() and e['next_experiment'].strip()) or \
            'R = 10 eigenvalue replicas on the build of record' not in _words(
                e['next_experiment']):
        bad.append('owner / next experiment')
    return bad


def secondary_entry_failures(data, values=N3) -> list:
    """What the register violates of E8 for secondary-convention: matches
    nothing; the N3 quotes at 3 significant digits."""
    bad = []
    ents = {e['id']: e for e in data['entries']}
    e = ents.get('secondary-convention')
    if e is None:
        return ['no entry secondary-convention']
    if dict(e['match']) != {'comparison': 'none'}:
        bad.append('match block')
    if any(matches(e, c) for c in candidate_universe()):
        bad.append('registers a candidate')
    if P5.component_of(e['id']) is not None or component_by_tool(e['id']) is not None:
        bad.append('carries a component')
    notes = _words(e.get('notes', ''))
    for q in n3_quotes(values):
        if _words(q) not in notes:
            bad.append(f'quote: {q}')
    if 'build_link/manifest.json, sha256 4827a482' not in _words(e['cause_hypothesis']):
        bad.append('cause names the build link')
    if 'A P3 rerun on the build of record' not in _words(e['next_experiment']):
        bad.append('next experiment')
    return bad


def register_history_failures(text: str) -> list:
    """The committed register is the P5-era file (P5_REGISTER_SHA) with the
    two P7c entries appended, and the preregistered file (a49a391,
    PREREG_REGISTER_SHA) with the post-results paragraph inserted."""
    bad = []
    if text.count(P7C_MARKER) != 1:
        return ['the P7c marker comment']
    head = text[:text.index(P7C_MARKER)]
    if sha_bytes(head.encode()) != P5_REGISTER_SHA:
        bad.append('a P5 entry or the header changed')
    if text.count(POST_RESULTS) != 1:
        bad.append('the post-results paragraph')
    elif sha_bytes(text.replace(POST_RESULTS, '').encode()) != PREREG_REGISTER_SHA:
        bad.append('a change besides the post-results paragraph')
    data = yaml.safe_load(text)
    if [e['id'] for e in data['entries'][-2:]] != list(P7C_ENTRIES):
        bad.append('the two P7c entries last')
    return bad


# ============================================================ config tests

def test_r1_case_of_record_layout():
    """E7: the R1 config is the case of record as the addendum fixes it
    (binned_moment>two_moment with pooled shapes, the R1 set by id and npz
    sha256, the A set on the cross mesh, the build link beside both
    gates_v2 records, the what-if variant list with two_moment_own
    explicitly two_moment, eigen_variant two_moment, mesh A's kernel-check
    bands, the systematics with shape_source referenced to two_moment, the
    register pin, 12 threads); everything else is the P5-era config. Read
    at c76c05d (the run of record's config); the committed config without
    its P8b reporting.wp5 block is the same."""
    assert r1_layout_failures(record_yaml('R1')) == []
    raw = read_yaml(R1_CFG)
    assert raw['reporting'].pop('wp5') == P8B.WP5_RESOLVED
    assert raw == record_yaml('R1') and r1_layout_failures(raw) == []


def _mut(raw, path, value):
    raw = copy.deepcopy(raw)
    x = _get(raw, path[:-1])
    if value is _DEL:
        x.pop(path[-1])
    else:
        x[path[-1]] = value
    return raw


_DEL = object()


R1_MUTANTS = (
    'CM1_primary_two_moment', 'CM2_DM13_two_moment_own_inherits', 'CM3_variant_order',
    'CM4_eigen_variant_binned', 'CM4_no_eigen_variant', 'CM5_bands_1e-3', 'CM5_bands_swapped',
    'CM6_manifest_sha', 'CM7_sets_swapped', 'CM8_no_cross_set', 'CM9_no_build_link',
    'CM10_link_sha', 'CM11_no_reference', 'CM12_stale_pin', 'CM19_not_required',
    'CM20_duplicate_kernel_id', 'CM20_kernel_id_is_a_gate_record_id', 'CM21_set_order',
    'CM22_threads_6', 'CM25_no_gates_v2_p2', 'CM26_one_kernel', 'CM30_prereg_pin',
    'cross_operator_changed', 'other_threshold', 'pooled_shapes_dropped')


def _r1_mutants():
    """In-memory mutants of the committed R1 config (the implementer's
    CM list and the addendum's DM13), built when a test asks (a committed
    config that no longer has a mutated key fails that test, not the
    collection). Of the config at c76c05d (the committed one minus its P8b
    reporting.wp5 block)."""
    raw = record_yaml('R1')
    v = copy.deepcopy(R1_VARIANTS)
    out = {
        'CM1_primary_two_moment': _mut(raw, ('operator', 'kernel_policy'), 'two_moment'),
        'CM3_variant_order': _mut(raw, ('variants',), v[1:] + v[:1]),
        'CM4_no_eigen_variant': _mut(raw, ('verification', 'identity', 'lambda_conventions',
                                           'eigen_variant'), _DEL),
        'CM4_eigen_variant_binned': _mut(raw, ('verification', 'identity',
                                               'lambda_conventions', 'eigen_variant'), 'binned'),
        'CM5_bands_swapped': _mut(raw, ('verification', 'identity', 'kernel_check', 'bands'),
                                  [{'omega_max': 10.0, 'rtol': 2e-3},
                                   {'omega_max': 100.0, 'rtol': 1e-4}]),
        'CM5_bands_1e-3': _mut(raw, ('verification', 'identity', 'kernel_check', 'bands'),
                               [{'omega_max': 10.0, 'rtol': 1e-3},
                                {'omega_max': 100.0, 'rtol': 1e-3}]),
        'CM6_manifest_sha': _mut(raw, ('source', 'fixed_source'), _set_block(
            'p7c_ce_R1', 'R1', ((R1_SET[0][0], R1_SET[0][1], KERNEL_MANIFEST_SHA['fs701_R1']),
                                R1_SET[1]))),
        'CM7_sets_swapped': _mut(_mut(raw, ('source', 'fixed_source'),
                                      _set_block('p7c_ce_R1', 'R1', A_SET)),
                                 ('reporting', 'cross_mesh', 'fixed_source'),
                                 _set_block('p7c_ce_A', 'A', R1_SET)),
        'CM8_no_cross_set': _mut(raw, ('reporting', 'cross_mesh', 'fixed_source'), _DEL),
        'CM9_no_build_link': _mut(raw, ('source', 'gate_records'), list(GATE_RECORDS[:2])),
        'CM10_link_sha': _mut(raw, ('source', 'gate_records'), list(GATE_RECORDS[:2]) + [
            dict(GATE_RECORDS[2], sha256=LINK_SHA[:-1] + '0')]),
        'CM11_no_reference': _mut(raw, ('reporting', 'systematics'), R1_SYSTEMATICS[:2] + [
            {'id': 'shape_source', 'variants': ['two_moment_own']}] + R1_SYSTEMATICS[3:]),
        'CM12_stale_pin': _mut(raw, ('reporting', 'register', 'sha256'), P5_REGISTER_SHA),
        'CM30_prereg_pin': _mut(raw, ('reporting', 'register', 'sha256'), PREREG_REGISTER_SHA),
        'CM19_not_required': _mut(raw, ('reporting', 'register', 'require_registered'), False),
        'CM20_duplicate_kernel_id': _mut(raw, ('source', 'fixed_source'), _set_block(
            'p7c_ce_R1', 'R1', (R1_SET[0], ('fs701_R1',) + R1_SET[1][1:]))),
        'CM20_kernel_id_is_a_gate_record_id': _mut(raw, ('source', 'fixed_source'), _set_block(
            'p7c_ce_R1', 'R1', (R1_SET[0], ('gates_v2_p3',) + R1_SET[1][1:]))),
        'CM21_set_order': _mut(raw, ('source', 'fixed_source'),
                               _set_block('p7c_ce_R1', 'R1', R1_SET[::-1])),
        'CM22_threads_6': _mut(raw, ('threads',), 6),
        'CM25_no_gates_v2_p2': _mut(raw, ('source', 'gate_records'), list(GATE_RECORDS[1:])),
        'CM26_one_kernel': _mut(raw, ('source', 'fixed_source'),
                                _set_block('p7c_ce_R1', 'R1', R1_SET[:1])),
        'pooled_shapes_dropped': _mut(raw, ('operator', 'shape_source'), 'own'),
        'other_threshold': _mut(raw, ('verification', 'identity', 'no_kernel_share_max'), 2e-3),
        'cross_operator_changed': _mut(raw, ('reporting', 'cross_mesh', 'operator',
                                             'shape_source'), 'own')}
    v2 = copy.deepcopy(v)
    del v2[3]['kernel_policy']
    out['CM2_DM13_two_moment_own_inherits'] = _mut(raw, ('variants',), v2)
    return out


@pytest.mark.parametrize('name', R1_MUTANTS)
def test_r1_layout_mutants_are_detected(name):
    """Each in-memory mutant of the R1 config (CM1-CM12, CM19-CM22, CM25,
    CM26, CM30, DM13 and three of mine: own primary shapes, another
    threshold, another cross-mesh operator) violates the layout."""
    muts = _r1_mutants()
    assert sorted(muts) == sorted(R1_MUTANTS)
    assert r1_layout_failures(muts[name]) != []


def test_r1_everything_else_is_the_p5_era_config():
    """E7 "everything else is unchanged": the R1 config without the paths
    E7 changes equals the P5-era config without them (pinned canonical
    digest, that of the P5_ERA file's rest; the committed A case pins the
    same register). The R1 config read at c76c05d (P8b adds reporting.wp5
    only)."""
    raw = record_yaml('R1')
    assert canon(_drop(raw, R1_CHANGED)) == R1_REST_DIGEST


def test_a_config_changes_only_the_register_pin():
    """Q3: triga_p3_A.yaml differs from its P5-era file by the register pin
    alone, one line (bytes with the pin replaced by a placeholder: pinned
    digest, that of the P5_ERA and PREREG files with their pins replaced). The A config
    read at c76c05d, the run of record's; the committed one is it plus the
    P8b reporting.wp5 block (G1)."""
    text = record_bytes('A')
    assert a_config_failures(text) == []
    assert P8B.g1_failures(A_CFG.read_bytes(), 'A') == []
    assert P8B.without_block(A_CFG.read_bytes()) == text


@pytest.mark.parametrize('mutant', ['CM17_systematics_order', 'CM17_description',
                                    'CM18_pin_not_updated', 'CM30_prereg_pin'])
def test_a_config_mutants_are_detected(mutant):
    """CM17 (any change besides the pin), CM18 and CM30 (a stale pin), on the
    A config at c76c05d."""
    text = record_bytes('A')
    raw = yaml.safe_load(text)
    if mutant == 'CM17_systematics_order':
        s = raw['reporting']['systematics']
        raw['reporting']['systematics'] = s[1:] + s[:1]
        text = yaml.safe_dump(raw, sort_keys=False).encode()
    elif mutant == 'CM17_description':
        text = text.replace(b'TRIGA K(omega) on mesh A', b'TRIGA K(omega) on mesh  A', 1)
    else:
        sha = P5_REGISTER_SHA if mutant == 'CM18_pin_not_updated' else PREREG_REGISTER_SHA
        text = text.replace(REGISTER_SHA.encode(), sha.encode())
    assert a_config_failures(text) != []


def test_both_cases_load_with_the_pins_of_record(tmp_path):
    """The loader resolves both committed cases with the committed digests
    (P8b: the run-of-record digests CASE_R2 plus the reporting.wp5 block;
    the configs at c76c05d load with CASE_R2; both also pinned in
    tests/test_tfm_loader_binned_binding.py), both pinning the
    committed register's own sha256 with require_registered; R1 resolves
    its kernel set in set order on R1, the A set on the cross mesh (A,
    with the cross operator binned_moment>two_moment, pooled shapes), the
    three gate records, the kernel check and eigen_variant, and the
    systematics references (shape_source: two_moment; the others the
    primary)."""
    sha = sha_bytes(REGISTER.read_bytes())
    assert sha == REGISTER_SHA
    for case in ('A', 'R1'):
        rec = config.load_tfm_case(P8B.write_pre_p8b(ROOT, tmp_path, case, P8B.RUNS_OF_RECORD))
        assert (rec['sha256'], rec['physics_sha256']) == CASE_R2[case]
        assert 'wp5' not in rec['reporting']
    for case, path in (('A', A_CFG), ('R1', R1_CFG)):
        c = config.load_tfm_case(path)
        assert (c['sha256'], c['physics_sha256']) == CASE[case]
        assert c['physics_sha256'] == CASE_R2[case][1]
        assert c['reporting']['wp5'] == P8B.WP5_RESOLVED
        reg = c['reporting']['register']
        assert (reg['path'], reg['sha256'], reg['require_registered']) == (
            'registers/triga_p3.yaml', REGISTER_SHA, True)
        assert Path(reg['resolved_path']) == REGISTER.resolve()
        assert c['threads'] == 12
    c = config.load_tfm_case(R1_CFG)
    fs = c['source']['fixed_source']
    assert (fs['id'], fs['mesh']) == ('p7c_ce_R1', 'R1')
    assert [(r['id'], r['path'], r['sha256']) for r in fs['replicas']] == list(R1_SET)
    cx = c['reporting']['cross_mesh']
    assert (cx['mesh'], cx['fixed_source']['id'], cx['fixed_source']['mesh']) == (
        'A', 'p7c_ce_A', 'A')
    assert [(r['id'], r['path'], r['sha256']) for r in cx['fixed_source']['replicas']] == \
        list(A_SET)
    assert cx['operator']['kernel_policy'] == 'binned_moment>two_moment'
    assert cx['operator']['shape_source'] == 'pooled'
    assert [(g['id'], g['sha256']) for g in c['source']['gate_records']] == [
        (g['id'], g['sha256']) for g in GATE_RECORDS]
    ident = c['verification']['identity']
    assert ident['kernel_check'] == {'bands': KERNEL_CHECK_BANDS}
    assert ident['lambda_conventions'] == {'rtol': 1e-4, 'eigen_variant': 'two_moment'}
    assert ident['gate_record'] == 'gates_v2_p3' and ident['no_kernel_share_max'] == 1e-3
    assert [(v['id'], v['kernel_policy'], v['shape_source'], v['grouping'])
            for v in c['variants']] == [
        ('two_moment', 'two_moment', 'pooled', 'pooled'),
        ('binned', 'binned>two_moment', 'pooled', 'pooled'),
        ('binned_shift', 'binned_shift>two_moment', 'pooled', 'pooled'),
        ('two_moment_own', 'two_moment', 'own', 'pooled'),
        ('exponential', 'exponential', 'own', 'pooled'),
        ('family', 'binned_moment>two_moment', 'pooled', 'family'),
        ('blind', 'binned_moment>two_moment', 'pooled', 'blind')]
    refs = {s['id']: s.get('reference') for s in c['reporting']['systematics']}
    assert refs['shape_source'] == 'two_moment'
    assert {k for k, v in refs.items() if v not in (None, 'primary')} == {'shape_source'}


# ========================================================== register tests

def test_register_schema_and_history():
    """E8: the committed register validates against its schema and loads
    with its pin; it is the P5-era register (P5_REGISTER_SHA, byte for
    byte up to the P7c marker) with the two entries appended last, and the
    preregistered register of a49a391 (PREREG_REGISTER_SHA) with only the
    post-results paragraph inserted."""
    text = REGISTER.read_text()
    data = yaml.safe_load(text)
    config.validate(data, 'tfm_register')
    reg = tfm.load_register(REGISTER, REGISTER_SHA)
    ids = [e['id'] for e in reg.entries]
    assert ids[-2:] == list(P7C_ENTRIES) and len(ids) == len(set(ids)) == 23
    assert register_history_failures(text) == []


def test_register_history_digests():
    """The pinned history digests on the committed register (TASK-20261130-01 P5: stored
    digests stand in for the git blobs): its first P5_ERA_REGISTER_LEN bytes are the
    register at P5_ERA (P5_REGISTER_SHA) and the P7c2 marker follows them; without the
    post-results paragraph it is the register at PREREG (PREREG_REGISTER_SHA), which the
    configs at PREREG pinned."""
    text = REGISTER.read_bytes()
    n = P5.P5_ERA_REGISTER_LEN
    assert sha_bytes(text[:n]) == P5_REGISTER_SHA
    assert text[n:].startswith(P7C_MARKER.encode())
    assert sha_bytes(text.replace(POST_RESULTS.encode(), b'')) == PREREG_REGISTER_SHA


def test_scalar_entry_registers_exactly_r1_pk_ifp_lambda_c():
    """r1-lambda-vs-ifp-scalar: match {comparison R1:pk_ifp, observable
    Lambda_c, band scalar}; of every candidate the TRIGA cases can form it
    registers that one alone (the package's Register.match and the fnmatch
    rule written here agree); its id maps to LAMBDA (longest prefix: this
    module's map and the attribution tool's); its cause hypothesis and
    notes keep the preregistered values; the post-results paragraph closes
    the notes."""
    data = read_yaml(REGISTER)
    assert scalar_entry_failures(data) == []
    reg = tfm.load_register(REGISTER, REGISTER_SHA)
    for c in candidate_universe():
        got = 'r1-lambda-vs-ifp-scalar' in reg.match(c)
        assert got == (c == SCALAR_MATCH), c
    assert P5.SCALAR_COMPONENT['Lambda_c'] == 'LAMBDA' == _tool().SCALAR_COMPONENT['Lambda_c']


def test_secondary_convention_matches_nothing_and_quotes_the_record():
    """secondary-convention: match {comparison: none}, no candidate of the
    TRIGA cases (package and fnmatch), no component; its notes carry the
    N3 magnitudes of the convention record at 3 significant digits (card
    H-7 values here; the real-data test reads the record)."""
    data = read_yaml(REGISTER)
    assert secondary_entry_failures(data) == []
    reg = tfm.load_register(REGISTER, REGISTER_SHA)
    assert not any('secondary-convention' in reg.match(c) for c in candidate_universe())
    assert sig(0.0181849370830405) == '1.82e-2' and sig(-2.2364e-05) == '-2.24e-5'
    assert sig(8.968e-06, plus=True) == '+8.97e-6' and sig(0.0035022877) == '3.50e-3'


def _entry(data, eid):
    return next(e for e in data['entries'] if e['id'] == eid)


REGISTER_MUTANTS = (
    'CM13_DM11_renamed', 'CM14_band_scalars', 'CM14_observable_Lambda', 'CM15_secondary_star',
    'CM16_DM12_quote_1.8e-2', 'CM16_quote_3.9e-3', 'CM27_marker_dropped',
    'CM27_paragraph_removed', 'CM27_value_2.0', 'CM27_value_5.171e-5', 'CM27_value_z_3.3',
    'CM28_whatif_cause', 'CM28_whatif_notes', 'CM29_another_entry', 'CM29_cause_hypothesis',
    'CM29_match', 'CM29_p5_entry_notes', 'match_star_observable', 'secondary_quote_7.11e-6')


def _register_mutants():
    """In-memory mutants of the committed register: (text, data) pairs
    (DM11, DM12 and the implementer's CM13-CM16, CM27-CM29)."""
    text = REGISTER.read_text()
    out = {}

    def data_mut(name, f):
        d = yaml.safe_load(text)
        f(d)
        out[name] = (None, d)

    def text_mut(name, old, new):
        assert text.count(old) >= 1, old
        t = text.replace(old, new, 1)
        out[name] = (t, yaml.safe_load(t))
    data_mut('CM13_DM11_renamed', lambda d: _entry(d, 'r1-lambda-vs-ifp-scalar').update(
        id='r1-lambda-scalar'))
    data_mut('CM14_observable_Lambda', lambda d: _entry(d, 'r1-lambda-vs-ifp-scalar')[
        'match'].update(observable='Lambda'))
    data_mut('CM14_band_scalars', lambda d: _entry(d, 'r1-lambda-vs-ifp-scalar')[
        'match'].update(band='scalars'))
    data_mut('match_star_observable', lambda d: _entry(d, 'r1-lambda-vs-ifp-scalar')[
        'match'].pop('observable'))
    data_mut('CM15_secondary_star', lambda d: _entry(d, 'secondary-convention').update(
        match={'comparison': '*'}))
    text_mut('CM16_DM12_quote_1.8e-2', 'table.R1.K.on.max_ratio =\n      1.82e-2',
             'table.R1.K.on.max_ratio =\n      1.8e-2')
    text_mut('CM16_quote_3.9e-3', 'table.A.K.on.max_ratio 3.89e-3', 'table.A.K.on.max_ratio 3.9e-3')
    text_mut('secondary_quote_7.11e-6', '7.11e-6', '7.1e-6')
    text_mut('CM27_paragraph_removed', POST_RESULTS, '')
    text_mut('CM27_marker_dropped', 'Post-results notes update (owner 2026-10-10): ', '')
    text_mut('CM27_value_5.171e-5', 'Lambda_c 5.1711e-5 s', 'Lambda_c 5.171e-5 s')
    text_mut('CM27_value_2.0', '+1.995 %, z 3.30', '+2.0 %, z 3.30')
    text_mut('CM27_value_z_3.3', '+1.995 %, z 3.30,', '+1.995 %, z 3.3,')
    text_mut('CM28_whatif_cause', 'P7 what-if: +1.75 % / +1.84 % against the limit of',
             'P7 what-if: against the limit of')
    text_mut('CM28_whatif_notes', 'relative 1.75 % / 1.84 %, z 2.89 / 3.05',
             'relative 2.0 %, z 3.30')
    text_mut('CM29_cause_hypothesis', 'R1 Lambda_c^op rises by about 0.5 %',
             'R1 Lambda_c^op rises by about 0.6 %')
    text_mut('CM29_match', "match: {comparison: 'R1:pk_ifp', observable: 'Lambda_c', "
             "band: 'scalar'}", "match: {comparison: 'R1:pk_ifp', observable: 'Lambda_c*', "
             "band: 'scalar'}")
    text_mut('CM29_another_entry', 'Lambda bias (see A-lambda-bias-cross-mesh).',
             'Lambda bias (see A-lambda-bias-cross-mesh)')
    text_mut('CM29_p5_entry_notes', 'Changed after run p5-r4 (REV-3a48918-01)',
             'Changed after run p5-r4 (REV-3a48918-01) ')
    return out


@pytest.mark.parametrize('name', REGISTER_MUTANTS)
def test_register_mutants_are_detected(name):
    """Each in-memory register mutant fails the entry checks, the history
    digests or both."""
    muts = _register_mutants()
    assert sorted(muts) == sorted(REGISTER_MUTANTS)
    text, data = muts[name]
    bad = scalar_entry_failures(data) + secondary_entry_failures(data)
    if text is not None:
        bad += register_history_failures(text)
    assert bad != []


# ================================================================ real data

def _real_root():
    """The repository root holding 00runs: this checkout, or the main
    worktree of a linked one (git rev-parse --git-common-dir; git runs
    without any GIT_* variable)."""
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
        if readable_file(c / '00runs' / 'tfm_c' / '2026-10-09' / 'p7c-r1' / 'r2' / 'R1'
                         / 'manifest.json'):
            return c
    return None


REAL = _real_root()
TREE = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-09' / 'p7c-r1'
RUN = None if TREE is None else TREE / 'r2'          # the runs of record
FIRST = TREE                                          # the first round (history)
P5R6A = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-05' / 'p5-r6' / 'A'
P5R5 = None if REAL is None else REAL / '00runs' / 'tfm_c' / '2026-10-04' / 'p5-r5'
REPROV = None if REAL is None else REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'reprov'
CONVENTION = None if REAL is None else (REAL / '00runs' / 'tfm_c' / '2026-10-09' / 'p7b4-r1'
                                        / 'records' / 'convention' / 'manifest.json')
ANALYSIS = None if REAL is None else (REAL / '00runs' / 'tfm_b_p3' / '2026-10-02' / 'gates_v2'
                                      / 'analysis' / 'analysis.json')

# sha256 of the run-of-record files (frozen here; the records the tests judge)
RUN_FILES = {
    'r2/A/manifest.json': '6931ae7734e2c96b3dd0707a885688658adb19040c1df4dd470c05ec4beb6ff3',
    'r2/A/tfm_kernel.npz': 'ad40de0c0932ee4723942decbfc834738bb022814d14a87c840fdd69c8f01032',
    'r2/R1/manifest.json': '1c7865e748b691a2a835ace59b2c0945828523d3b70a1018fbabb817aeb4be4a',
    'r2/R1/tfm_kernel.npz': '67a2222c4b6c32b21370506e899311d89e2a1db486023aa6cf0671bce13c0198',
    'r2/A_set/manifest.json': '6d3d62d042bf783bffb59911768a94645bf80dfb0f4586bb7f2188736ea97f40',
    'r2/A_set/tfm_kernel.npz': '93c48b6278de1a81843ea3c75954e6e3d9cbfa0d33be1b0f40b85e179e536c56',
    'r2/A_set.config.yaml': '80204dd3a2ed7b64eaf10d9599be02a80e1fcaf920b1e0bf313f888c27a0963b',
    'r2/attribution/attribution_table.json':
        '26ea0208c1d0d3400e7f5e539b1692639a9fab837d05d10d616b5f30c0b51c50',
    'r2/attribution/attribution_arrays_A.npz':
        '17b21638d423451106dc9609147446ca8e9058f9ce9e7d09e819aef399723ee6',
    'r2/attribution/attribution_arrays_R1.npz':
        '087891547fefcc509034e918bc8e95ec31e672998e71b5913eb465c2132d681c',
    'A/manifest.json': '90fd171cda83cd1045e8552659dba15c4f482efdb177315cd0a501ce1b15e80e',
    'R1/manifest.json': '9e9db748bbef389ea734ad970ea72b8ee5ce745c0f55521c807c51ab878bab41',
    'A_set/manifest.json': 'de04422eff3ae6ca46d550905527c0b9959d655d8d97f1a19b2b6587052349b5',
    'A/tfm_kernel.npz': '8549d7c5724b20cf18bbc202d2fd42612ff05bafe67a4f94889d9f0f7eb594bb',
    'R1/tfm_kernel.npz': '0ceaf8a012f8c54e0a21f04189840c5804617bfdea48418cf5daa82a754b291f',
    'A_set/tfm_kernel.npz': 'ee44bdfed0243c214b45c3f6f0dcf88e762d09390ae18b3dfe4e2037136581da',
    'attribution/attribution_table.json':
        '03eb1bf385e61793f1095e905c8b7e085db382c19fee1faea362564630d70150'}
P5R6A_NPZ = 'a04df2bcd6f191a9de5d9126d04e9495e176c22a04ca7589fcc19e2e884a0f78'

real = pytest.mark.skipif(REAL is None, reason='real P7c2 runs not present or unreadable (00runs: '
                                               '00runs/tfm_c/2026-10-09/p7c-r1/r2)')


def _need(*paths):
    if REAL is None or not all(p is not None and readable(p) for p in paths):
        pytest.skip('real P7c2 run records not present or unreadable (00runs)')


@functools.lru_cache(maxsize=None)
def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_file(path) -> str:
    return _sha(str(Path(path).resolve()))


def _rel00(p):
    """A path from its last ``00runs/`` on (a workspace under 00runs/ too)."""
    s = str(p)
    i = s.rfind('00runs/')
    return s[i:] if i >= 0 else s


def bound(rel):
    """A run-tree file, checked against its frozen sha256 when pinned."""
    _need(TREE)
    p = TREE / rel
    _need(p)
    if rel in RUN_FILES:
        assert sha_file(p) == RUN_FILES[rel], rel
    return p


ROUND = {'r2': 'r2/', 'first': ''}     # the run tree prefix of each round


@functools.lru_cache(maxsize=None)
def man(which, case):
    return read_json(bound(f'{ROUND[which]}{case}/manifest.json'))


@functools.lru_cache(maxsize=None)
def npz(which, case):
    with np.load(bound(f'{ROUND[which]}{case}/tfm_kernel.npz')) as z:
        return {k: z[k] for k in z.files}


def at_real(rel_to_cfg):
    """A config path (relative to configs/tfm) under the real-data root."""
    return REAL / _rel00(os.path.normpath(CFG / rel_to_cfg))


def _kernel_dir(kid):
    seed, mesh = kid[2:5], kid.split('_')[1]
    return TREE / f'fs_seed{seed}' / f'export_{mesh}'


def same_arrays(a, b):
    """The npz keys whose arrays differ (dtype, shape or bytes)."""
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b
                  or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape
                  or a[k].tobytes() != b[k].tobytes())


def dict_diff(a, b, pre=''):
    """The dotted paths at which two JSON values differ (lists of equal
    length elementwise)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(pre + k)
            else:
                out += dict_diff(a[k], b[k], pre + k + '.')
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in dict_diff(x, y, f'{pre}[{i}].')]
    return [] if a == b else [pre.rstrip('.')]


def _band_mask(w, band):
    lo, hi = P5.BAND_EDGES[band]
    return (w >= lo) & (w <= hi)


# ---------------------------------------------------------------- E7 inputs

@real
def test_real_e7_bindings_by_id_and_npz_sha256():
    """E7/E6 inputs: each set member's pinned sha256 is its export's npz
    (CM6: never the manifest's), on the set's mesh (npz mesh_dims; CM7),
    seeds 701 and 702 with the same histories; the build link file hashes
    to its pin (CM10) and pins exactly the four kernel manifests; both
    gates_v2 records hash to their pins. The run of record binds these:
    inputs.fixed_source and inputs.cross_mesh_fixed_source by id and npz
    sha256, the binding not refused, compatibility_build linked through the
    build link (kernels) and gates_v2_p3 (replicas) to one neutrality
    reference."""
    _need(TREE, RUN)
    link = TREE / 'build_link' / 'manifest.json'
    assert sha_file(link) == LINK_SHA
    for g in GATE_RECORDS:
        assert sha_file(at_real(g['path'])) == g['sha256'], g['id']
    lk = read_json(link)
    assert {sha: _rel00(p) for sha, p in lk['kernels'].items()} == {
        KERNEL_MANIFEST_SHA[k]: _rel00(_kernel_dir(k)) for k in KERNEL_MANIFEST_SHA}
    for mesh, pins in (('R1', R1_SET), ('A', A_SET)):
        for kid, path, npz_sha in pins:
            d = _kernel_dir(kid)
            assert at_real(path) == d
            assert sha_file(d / 'tfm_c_ce_fixed_source_kernel.npz') == npz_sha, kid
            assert sha_file(d / 'manifest.json') == KERNEL_MANIFEST_SHA[kid] != npz_sha
            with np.load(d / 'tfm_c_ce_fixed_source_kernel.npz') as z:
                assert z['mesh_dims'].tolist() == MESH_DIMS[mesh], kid
            km = read_json(d / 'manifest.json')
            assert (km['mesh_key'], km['histories'], km['artifact_schema_version']) == (
                mesh, 43_600_000, 2)
            assert km['secondary_birth_inheritance'] is True
    m = man('r2', 'R1')
    for key, sid, mesh, pins in (('fixed_source', 'p7c_ce_R1', 'R1', R1_SET),
                                 ('cross_mesh_fixed_source', 'p7c_ce_A', 'A', A_SET)):
        fs = m['inputs'][key]
        assert (fs['id'], fs['mesh']) == (sid, mesh)
        assert [(k['id'], k['npz_sha256']) for k in fs['kernel_set']] == [
            (i, s) for i, _, s in pins]
        b = fs['binding']
        assert b['refused'] is False and b['refusals'] == []
        assert b['subject']['kernel_ids'] == [i for i, _, _ in pins]
        cb = b['checks']['compatibility_build']
        assert cb['status'] == 'pass' and cb['values']['mode'] == 'gate_records'
        links = cb['values']['links']
        assert {k: [_rel00(p) for p in v] for k, v in links.items() if 'fixed_source' in k} == {
            k: ['00runs/tfm_c/2026-10-09/p7c-r1/build_link/manifest.json']
            for k in links if 'fixed_source' in k}
        assert len([k for k in links if 'fixed_source' in k]) == 2
        assert {tuple(_rel00(p) for p in v) for k, v in links.items() if 'eig_seed' in k} == {
            ('00runs/tfm_b_p3/2026-10-02/gates_v2/manifest.json',)}
        assert len(set(cb['values']['common_neutrality_reference'].split())) == 1
    gr = m['inputs']['gate_records']
    assert [(g['id'], g['sha256']) for g in gr] == [(g['id'], g['sha256']) for g in GATE_RECORDS]


@real
def test_real_e7_run_of_record_identity(tmp_path):
    """The R1 run of record (r2/R1) ran the case committed at c76c05d: its
    case and physics sha256 are that config's (read with git show into
    tmp, or the committed file minus its P8b block; the committed case's
    resolved config without reporting.wp5 hashes to them too), its
    register pin the committed register's; 12 threads required and
    matched; exit 0 (verification_passed, every gate pass, the register
    exit code 0); the npz carries the manifest's case and physics sha256
    and the manifest the npz's file hash."""
    m, z = man('r2', 'R1'), npz('r2', 'R1')
    assert (m['case_sha256'], m['physics_sha256']) == CASE_R2['R1']
    rec = config.load_tfm_case(P8B.write_pre_p8b(ROOT, tmp_path, 'R1', P8B.RUNS_OF_RECORD))
    assert (rec['sha256'], rec['physics_sha256']) == (m['case_sha256'], m['physics_sha256'])
    rc = copy.deepcopy(config.load_tfm_case(R1_CFG)['resolved_config'])
    del rc['reporting']['wp5']
    assert config.config_hash(rc) == m['case_sha256']
    assert (str(z['case_sha256']), str(z['physics_sha256'])) == CASE_R2['R1']
    assert m['reporting']['register']['register']['sha256'] == REGISTER_SHA
    assert m['threads']['required'] == 12 and m['threads']['match'] is True
    assert m['verification_passed'] is True
    assert all(g['pass'] is True for g in m['verification']['gates'].values())
    assert m['reporting']['register']['exit_code'] == 0
    assert m['artifacts_sha256']['tfm_kernel.npz'] == RUN_FILES['r2/R1/tfm_kernel.npz']
    assert m['operator']['kernel_policy'] == 'binned_moment>two_moment'
    assert list(z['kernel_set_ids']) == ['fs701_R1', 'fs702_R1']
    assert m['applicability'] == 'solid_fuel_workflow_verification'


E7_LIMITS = {'additivity': 1e-13, 'backward_error': 1e-12, 'discrepancy_register': 0.0,
             'identity_k': 1e-12, 'identity_parameters': 1e-10, 'lambda_conventions': 1e-4,
             'no_kernel_share': 1e-3, 'pk_tfm_own': 2e-3, 'residue_delay': 1e-12,
             'residue_flight': 1e-10}


def _modes(z):
    return list(z['mode_ids']), list(z['detector_ids'])


@real
def test_real_e7_gates_rederived_from_the_npz_and_records():
    """E7: every V6 gate of the R1 run of record passes at the config's
    limit (the kernel-check bands 1e-4 / 2e-3 and its max/rtol), and the
    gates computable from the stored arrays are recomputed here:
    kernel_check per band and replica (|K - K_check|/|K_check| pointwise,
    omega <= omega_max: 1.48e-5 and 4.35e-4); pk_tfm_own (|K/PK_own - 1|
    on nu, src, omega <= 10: 1.31e-3); additivity (|nu_lower + nu_upper -
    nu|/|nu| over the primary and every variant: 1.36e-15); the stored
    backward errors below the gate's max; lambda_conventions on the
    eigenvalue-moment operators (two_moment, two_moment_own, exponential:
    |Lambda_c/(k Lambda_TFM) - 1|); identity_parameters against the
    gates_v2 analysis (beta, beta_f, Lambda_TFM per operator and replica);
    identity_k (the npz k against the analysis k)."""
    _need(ANALYSIS)
    m, z = man('r2', 'R1'), npz('r2', 'R1')
    g = m['verification']['gates']
    assert set(g) == set(E7_LIMITS) | {'kernel_check'}
    for name, lim in E7_LIMITS.items():
        assert g[name]['pass'] is True and g[name]['limit'] == lim, name
        assert g[name]['max'] <= lim, name
    w = z['omega']
    # kernel check
    K, R = z['K'], z['kernel_check_K']
    rel = np.abs(K - R) / np.abs(R)
    labels = list(z['replica_labels'])
    ratios = []
    for band, want in zip(g['kernel_check']['bands'], KERNEL_CHECK_BANDS):
        assert (band['omega_max'], band['rtol']) == (want['omega_max'], want['rtol'])
        msk = w <= want['omega_max']
        assert band['max_rel'] == pytest.approx(float(rel[:, msk].max()), rel=1e-12)
        for i, lab in enumerate(labels):
            assert band['per_replica'][lab] == pytest.approx(float(rel[i, msk].max()), rel=1e-12)
        assert band['pass'] is True and band['max_rel'] <= want['rtol']
        ratios.append(float(rel[:, msk].max()) / want['rtol'])
    assert g['kernel_check']['max'] == pytest.approx(max(ratios), rel=1e-12)
    assert g['kernel_check']['max'] < 0.3                  # 0.218: far from the limit 1
    # pk_tfm_own
    modes, dets = _modes(z)
    assert modes == ['nu', 'nu_lower', 'nu_upper', 'src'] and dets == ['births', 'production']
    pk = np.abs(K[..., [0, 3]] / z['pk_own_K'] - 1)[:, w <= 10.0]
    assert g['pk_tfm_own']['max'] == pytest.approx(float(pk.max()), rel=1e-12)
    # additivity
    keys = ['K'] + [k for k in z if k.startswith('K_variant_')]
    assert len(keys) == 8
    add = max(float((np.abs(z[k][..., 1] + z[k][..., 2] - z[k][..., 0])
                     / np.abs(z[k][..., 0])).max()) for k in keys)
    assert g['additivity']['max'] == pytest.approx(add, rel=1e-12)
    # backward error: every stored solve below the gate's max
    be = max(float(z[k].max()) for k in z if k.startswith('backward_error'))
    assert be <= g['backward_error']['max'] <= 1e-12
    # lambda conventions on the eigenvalue-moment operators
    eig = g['lambda_conventions']['eigenvalue_moment_operators']
    assert eig == ['two_moment', 'two_moment_own', 'exponential']
    lc = []
    for op in eig:
        for row in m['parameters'][op]:
            p = row['parameters']
            lc.append(abs(p['operator']['Lambda_c_s'] / (p['p3']['k'] * p['p3']['Lambda_TFM_s'])
                          - 1))
    assert g['lambda_conventions']['max'] == pytest.approx(max(lc), rel=1e-6)
    prim = [row['parameters']['operator']['Lambda_c_s'] for row in m['parameters']['primary']]
    tm = [row['parameters']['operator']['Lambda_c_s'] for row in m['parameters']['two_moment']]
    assert g['lambda_conventions']['primary_over_eigen_variant_minus_1']['values'] == \
        pytest.approx([a / b - 1 for a, b in zip(prim, tm)], rel=1e-12)
    # identity_parameters and k against the gates_v2 analysis
    an = read_json(ANALYSIS)
    rc = read_json(bound('r2/R1/resolved_config.json'))
    grp = {'primary': rc['operator']['grouping'], **{v['id']: v['grouping']
                                                     for v in rc['variants']}}
    ip = 0.0
    for op, rows in m['parameters'].items():
        for i, row in enumerate(rows):
            ref = an['replicas'][i]['resolved']['R1'][grp[op]]
            assert row['replica'].endswith(f"eig_seed{an['replicas'][i]['seed']}/export")
            p3 = row['parameters']['p3']
            ip = max([ip, abs(p3['beta'] / ref['beta'] - 1),
                      abs(p3['Lambda_TFM_s'] / ref['lambda_s'] - 1)]
                     + [abs(a / b - 1) for a, b in zip(p3['beta_by_family'],
                                                      ref['beta_by_family'])])
    assert g['identity_parameters']['max'] == pytest.approx(ip, rel=1e-9)
    kref = np.array([r['resolved']['R1']['pooled']['k'] for r in an['replicas']])
    assert float(np.abs(z['k'] / kref - 1).max()) <= g['identity_k']['max'] + 1e-16
    assert g['residue_delay']['max'] <= 1e-12 and g['residue_flight']['max'] <= 1e-10


@real
def test_real_e7_no_kernel_share_on_the_pooled_support_of_both_sets():
    """The no-kernel share gate, recomputed from the replicas' M0 (the
    reprov npz) and the kernels' npz M0: on R1 the pooled support of
    {fs701_R1, fs702_R1} (4.15e-4, below each kernel's own share, about
    6e-4: the set is judged on its pooled support); on the cross mesh A
    the pooled support of {fs701_A, fs702_A} (4.48e-7, here equal to each A
    kernel's own share: both miss the same elements, so the synthetic P7b3
    tests carry the REV-6d79609-01 kill); the gate's max is the maximum
    over both bindings."""
    _need(REPROV)
    g = man('r2', 'R1')['verification']['gates']['no_kernel_share']
    labels = list(npz('r2', 'R1')['replica_labels'])

    def share(rep, ker):
        mask = (rep > 0) & (ker <= 0)
        return float(rep[mask].sum() / rep.sum())
    out = {}
    for mesh, pins, key in (('R1', R1_SET, 'r1_nu_fission_mom_mean'),
                            ('A', A_SET, 'nu_fission_mom_mean')):
        ks = []
        for kid, _, _ in pins:
            with np.load(_kernel_dir(kid) / 'tfm_c_ce_fixed_source_kernel.npz') as zk:
                ks.append(np.array(zk['M_mean'][0]))
        pooled = (ks[0] + ks[1]) / 2
        reps = []
        for s in range(1, 6):
            with np.load(REPROV / f'eig_seed{s}' / 'export' / 'tfm_b_matrices.npz') as zr:
                reps.append(np.array(zr[key][0]))
        out[mesh] = ([share(r, pooled) for r in reps],
                     [[share(r, k) for r in reps] for k in ks])
    rec_r1 = [g['per_replica'][lab] for lab in labels]
    rec_a = [g['cross_mesh']['per_replica'][lab] for lab in labels]
    assert rec_r1 == pytest.approx(out['R1'][0], rel=1e-12, abs=1e-300)
    assert rec_a == pytest.approx(out['A'][0], rel=1e-12, abs=1e-300)
    for i, (kid, _, _) in enumerate(R1_SET):
        assert [g['per_kernel'][kid][lab] for lab in labels] == pytest.approx(
            out['R1'][1][i], rel=1e-12, abs=1e-300)
    assert g['max'] == pytest.approx(max(out['R1'][0] + out['A'][0]), rel=1e-12)
    assert max(out['R1'][0]) < min(min(v) for v in out['R1'][1])     # pooled < each own
    assert g['binding_mesh'] == 'R1' and g['cross_mesh']['binding_mesh'] == 'A'
    assert g['cross_mesh']['max'] == pytest.approx(max(out['A'][0]), rel=1e-12)


@real
def test_real_e7_band_kernel_term_with_two_kernels():
    """C3 on the run of record: the band's kernel term is the two R1
    kernels' |Kbar_701 - Kbar_702| / 2 (Kbar the replica mean of each
    kernel's primary K, npz kernel_set_K), in quadrature with the replica
    se; rel_se_ker = se_ker / |replica-mean K| and se_ker / se_rep per band
    (max over observables, inclusive edges) as recorded; the kernels' own
    Lambda_c^op values and kernel checks are recorded per kernel."""
    m, z = man('r2', 'R1'), npz('r2', 'R1')
    kb = z['kernel_set_K'].mean(axis=1)
    assert np.array_equal(kb, z['stats_band_kernel_K_mean'])
    assert list(z['stats_band_kernel_ids']) == ['fs701_R1', 'fs702_R1']
    se = np.abs(kb[0] - kb[1]) / 2
    assert np.all(np.abs(z['stats_band_se_ker'] - se) <= 1e-14 * se.max())
    ratio = z['stats_band_se_ker_over_se_rep']
    assert np.all(np.abs(ratio - se / z['stats_K_se']) <= 1e-13 * np.abs(ratio).max())
    kt = m['reporting']['statistics']['band']['kernel_term']
    assert (kt['n_kernels'], kt['kernel_ids'], kt['kernel_combination']) == (
        2, ['fs701_R1', 'fs702_R1'], 'quadrature')
    w, rel = z['omega'], se / np.abs(z['stats_K_mean'])
    for band in P5.BAND_EDGES:
        msk = _band_mask(w, band)
        assert kt['per_band_max_over_observables']['rel_se_ker'][band] == pytest.approx(
            float(rel[msk].max()), rel=1e-12)
        assert kt['per_band_max_over_observables']['se_ker_over_se_rep'][band] == pytest.approx(
            float((se / z['stats_K_se'])[msk].max()), rel=1e-12)
    ks = m['reporting']['kernel_set']
    assert ks['kernel_ids'] == ['fs701_R1', 'fs702_R1']
    # each kernel's own kernel check (reported): binned_moment vs two_moment per kernel
    for i, kid in enumerate(ks['kernel_ids']):
        r = np.abs(z['kernel_set_K'][i] - z['kernel_set_kernel_check_K'][i]) / \
            np.abs(z['kernel_set_kernel_check_K'][i])
        assert float(r[:, w <= 100.0].max()) < 2e-3
        assert len(ks['Lambda_c_op_s_per_kernel'][kid]) == 5


@real
def test_real_e7_register_gate_matches_the_committed_register():
    """discrepancy_register: 46 candidates, none unregistered; every
    candidate's registered_by is the set of committed-register entries that
    match it (fnmatch, written here, live entries); the new scalar
    candidate R1:pk_ifp Lambda_c is registered by r1-lambda-vs-ifp-scalar
    alone; secondary-convention registers nothing and is listed unused;
    the four 1e1..1e2 cross-mesh candidates new against P5 are registered
    by A-lambda-bias-cross-mesh."""
    m = man('r2', 'R1')
    g = m['verification']['gates']['discrepancy_register']
    rr = m['reporting']['register']
    assert (g['n_candidates'], g['unregistered'], rr['n_candidates']) == (46, [], 46)
    data = read_yaml(REGISTER)
    live = [e for e in data['entries'] if e.get('status', 'open') != 'resolved']
    for c in rr['candidates']:
        mine = [e['id'] for e in live if matches(e, c)]
        assert mine and sorted(mine) == sorted(c['registered_by']), c
    keyed = {(c['comparison'], c['observable'], c['band']): c['registered_by']
             for c in rr['candidates']}
    assert keyed[('R1:pk_ifp', 'Lambda_c', 'scalar')] == ['r1-lambda-vs-ifp-scalar']
    assert 'secondary-convention' in rr['unused_entries']
    for obs in ('births/nu', 'births/src', 'production/nu', 'production/src'):
        assert keyed[('R1:cross_mesh_A', obs, '1e1..1e2')] == ['A-lambda-bias-cross-mesh']


# ------------------------------------------------------------------- E8

def _run_data(run_root, attr):
    """P5's _r5_data on a run root and an attribution directory: the run's
    npz, manifest, resolved config, the attribution probe arrays and the
    per-replica PK parameters."""
    out = {}
    for mm in ('A', 'R1'):
        z = dict(np.load(run_root / mm / 'tfm_kernel.npz'))
        P = dict(np.load(attr / f'attribution_arrays_{mm}.npz'))
        mf = read_json(run_root / mm / 'manifest.json')
        rc = read_json(run_root / mm / 'resolved_config.json')
        dets, modes = list(z['detector_ids']), list(z['mode_ids'])
        assert modes == ['nu', 'nu_lower', 'nu_upper', 'src']
        jd = [dets.index('births'), dets.index('production')]

        def sel(k, names, jd=jd, modes=modes):
            return k[:, jd][:, :, [modes.index(n) for n in names]]
        pkp = mf['reporting']['pk']['parameters']
        par = {lab: [r['parameters']['operator'] for r in rows]
               for lab, rows in mf['parameters'].items()}
        own = [(np.array(p['beta_by_family']), float(p['Lambda_c_s']),
                np.array(q['tfm_own']['decay_constants_per_s']))
               for p, q in zip(par['primary'], pkp)]
        ifp = [(np.array(q['ifp']['beta_by_family']), float(q['ifp']['Lambda_s']),
                np.array(q['ifp']['decay_constants_per_s'])) for q in pkp]
        Km = z['K'].mean(axis=0)
        out[mm] = dict(z=z, P=P, man=mf, rc=rc, w=z['omega'], par=par, own=own, ifp=ifp,
                       Kpk=sel(Km, ['nu', 'src']), Kreg=sel(Km, ['nu_lower', 'nu_upper']),
                       Kexp=P['K_exp'], Kuni=P['K_uni'], sel=sel)
    return out


@functools.lru_cache(maxsize=None)
def _e8():
    _need(RUN)
    _need(RUN / 'attribution')
    for rel in ('r2/attribution/attribution_arrays_A.npz',
                'r2/attribution/attribution_arrays_R1.npz',
                'r2/A/tfm_kernel.npz', 'r2/R1/tfm_kernel.npz'):
        bound(rel)
    data = _run_data(RUN, RUN / 'attribution')
    return data, P5._r5_decompositions(data)


def rule_rows(data, dec, reg):
    """Every candidate of both runs judged here under the register's rule
    (P5's component_rule and scalar_rule): {key: (ok, residual/floor,
    effects, registered_by, exactness)}."""
    rows = {}
    for mm, d in data.items():
        mf, rc = d['man'], d['rc']
        eps = {k: rc['reporting']['pk']['floor']['eps_rel']
               for k in ('pk_tfm_own', 'pk_ifp', 'pk_worth')}
        assert rc['reporting']['pk']['floor'].get('eps_abs', 0.0) == 0.0
        if 'cross_mesh' in rc['reporting']:
            eps['cross_mesh_A'] = rc['reporting']['cross_mesh']['floor']['eps_rel']
        for c in mf['reporting']['register']['candidates']:
            key = (c['comparison'], c['observable'], c['band'])
            mesh, comp = c['comparison'].split(':')
            got = reg.match(c)
            registered = {i: P5.component_of(i) for i in got}
            if c['band'] == 'scalar':
                blk = mf['reporting']['pk' if comp == 'pk_ifp' else 'cross_mesh']['scalars']
                size = abs(blk[c['observable']]['relative_difference'])
                r = P5.scalar_rule(size, eps[comp], registered, c['observable'])
                rows[key] = (r['ok'], 0.0, {i: size for i in got}, sorted(got), 0.0)
                continue
            det, mode = c['observable'].split('/')
            D, ref, X = dec[(mesh, comp)]
            j = ('births', 'production').index(det)
            i = (('nu_lower', 'nu_upper') if comp == 'pk_worth' else ('nu', 'src')).index(mode)
            msk = _band_mask(d['w'], c['band'])
            Db, rb = D[msk, j, i], ref[msk, j, i]
            assert np.abs(Db).max() / np.abs(rb).max() == pytest.approx(c['max_rel_absmax'],
                                                                        rel=1e-9)
            Xb = {k: x[msk, j, i] for k, x in X.items()}
            exact = float(np.abs(Db - sum(Xb.values())).max() / np.abs(rb).max())
            r = P5.component_rule(Db, rb, Xb, registered, eps[comp], size=c['max_rel_absmax'])
            rows[key] = (r['ok'], r['residual_over_floor'],
                         {eid: r['effects'][k] for eid, k in registered.items()
                          if k in r['effects']},
                         sorted(got), exact)
    return rows


@real
def test_real_e8_inputs_are_the_run_arrays():
    """The attribution probe arrays of r2/attribution against the runs:
    the PK(own) and PK(IFP) means are the V0 forms on the recorded
    parameters (1e-12); the probe's exponential K is the run's exponential
    variant mean bitwise; PK_uni = PK_exp; the replicas pair seed by seed
    across the meshes; the R1 primary is the binned one."""
    data, _ = _e8()
    for mm, d in data.items():
        w, z, P = d['w'], d['z'], d['P']
        assert np.array_equal(P['omega'], w)
        for which, key in (('own', 'pk_own_K'), ('ifp', 'pk_ifp_K')):
            mine = np.mean([P5._pk_field(w, b, lam, L) for b, L, lam in d[which]], axis=0)
            ref = z[key].mean(axis=0)
            assert np.abs(mine - ref).max() <= 1e-12 * np.abs(ref).max(), (mm, which)
        kx = z['K_variant_exponential'].mean(axis=0)[:, [list(z['detector_ids']).index(x)
                                                        for x in ('births', 'production')]]
        assert np.array_equal(P['K_exp'], kx)
        assert np.abs(P['PK_uni'] - P['PK_exp']).max() <= 1e-14 * np.abs(P['PK_exp']).max()
    seeds = [[r['label'].split(':')[1] for r in data[mm]['man']['replicas']] for mm in data]
    assert seeds[0] == seeds[1]
    assert data['R1']['man']['operator']['kernel_policy'] == 'binned_moment>two_moment'


@real
def test_real_e8_every_candidate_passes_the_rule_and_the_table_agrees():
    """E8: 33 (A) + 46 (R1) = 79 candidates, each judged here under the
    committed register with P5's decomposition (exact to 1e-12 of max |ref|)
    and rule (a)-(c): all pass; the table r2/attribution/attribution_table.json
    agrees row for row (registered entries, the verdict, the pointwise
    residual over the floor and each component effect), has all_ok,
    n_ok = n_candidates = 79, the committed register's sha256 pinned by both
    runs, and decomposition_exactness_max_rel <= 1e-12 (QC2)."""
    data, dec = _e8()
    reg = tfm.load_register(REGISTER, REGISTER_SHA)
    rows = rule_rows(data, dec, reg)
    assert len(rows) == 79
    assert sum(k[0].startswith('A:') for k in rows) == 33
    bad = {k: v for k, v in rows.items() if not v[0]}
    assert bad == {}
    assert max(v[4] for v in rows.values()) <= 1e-12
    t = read_json(bound('r2/attribution/attribution_table.json'))
    assert (t['all_ok'], t['n_ok'], t['n_candidates']) == (True, 79, 79)
    assert t['register_sha256'] == REGISTER_SHA and t['register_matches_the_runs_pin'] is True
    assert t['register_pinned_by_the_runs'] == {'A': REGISTER_SHA, 'R1': REGISTER_SHA}
    assert t['decomposition_exactness_max_rel'] <= 1e-12
    trows = {(r['comparison'], r['observable'], r['band']): r for r in t['rows']}
    assert set(trows) == set(rows)
    for key, (ok, resid, eff, got, _) in rows.items():
        r = trows[key]
        assert sorted(r['registered_by']) == got and r['ok'] is ok is True, key
        assert (r['rule_a'], r['rule_b'], r['rule_c']) == (True, True, True), key
        assert r['residual_pointwise_over_floor'] == pytest.approx(resid, rel=1e-6, abs=1e-12)
        for eid, v in eff.items():
            assert r['component_effects'][eid] == pytest.approx(v, rel=1e-6), (key, eid)
        assert {i: c for i, c in r['component_of'].items()} == {
            i: P5.component_of(i) for i in got}
    s = trows[('R1:pk_ifp', 'Lambda_c', 'scalar')]
    assert s['component_of'] == {'r1-lambda-vs-ifp-scalar': 'LAMBDA'}


def _scalar_quotes(m):
    """The post-results paragraph's quoted values from a run manifest's
    R1:pk_ifp Lambda_c scalar, recomputed: replica means, the relative
    difference and the unpaired z (se = sd/sqrt(R), ddof 1)."""
    s = m['reporting']['pk']['scalars']['Lambda_c']
    a, b = np.array(s['values_tfm_own']), np.array(s['values_ifp'])
    R = a.size
    va, vb = a.mean(), b.mean()
    sig_ab = np.hypot(a.std(ddof=1) / np.sqrt(R), b.std(ddof=1) / np.sqrt(R))
    rel, z = (va - vb) / vb, (va - vb) / sig_ab
    assert s['value'] == pytest.approx(va, rel=1e-12) and s['reference'] == pytest.approx(
        vb, rel=1e-12)
    assert s['relative_difference'] == pytest.approx(rel, rel=1e-10)
    assert s['z'] == pytest.approx(z, rel=1e-10)
    lim = 2e-3 * abs(vb) + 2 * sig_ab                       # floor + 2 sigma: a candidate
    assert abs(va - vb) > lim and s['pass'] is False
    prim = [row['parameters']['operator']['Lambda_c_s'] for row in m['parameters']['primary']]
    assert prim == pytest.approx(list(a), rel=1e-15)
    return (f'{va:.4e}'.replace('e-05', 'e-5'), f'{vb:.4e}'.replace('e-05', 'e-5'),
            f'+{100 * rel:.3f} %', f'z {z:.2f}')


@real
def test_real_e8_post_results_values_are_the_run_of_record():
    """The owner's post-results notes update quotes the run of record:
    R1:pk_ifp Lambda_c 5.1711e-5 s against IFP 5.0699e-5 s, +1.995 %,
    z 3.30, recomputed from the R1 manifests the paragraph cites (the first
    round, p7c-r1/R1) and from the run of record after the re-pin (r2/R1),
    which agree; the cited table registers it by this entry alone and
    passes it (both rounds). The preregistered P5 values (p5-r5/R1:
    5.1317e-5 s, 6.18e-7 s, 1.22 %, z 1.98) and the kernels' global mean
    times (5.7841e-5 / 5.7875e-5 s against 5.7302e-5 s; +0.94 % / +1.00 %,
    z 5.73 / 6.09) are re-derived too."""
    want = ('5.1711e-5', '5.0699e-5', '+1.995 %', 'z 3.30')
    assert _scalar_quotes(man('r2', 'R1')) == want
    assert _scalar_quotes(man('first', 'R1')) == want
    notes = _words(_entry(read_yaml(REGISTER), 'r1-lambda-vs-ifp-scalar')['notes'])
    assert f'R1:pk_ifp Lambda_c {want[0]} s against IFP {want[1]} s, {want[2]}, {want[3]},' in notes
    for rel in ('attribution/attribution_table.json', 'r2/attribution/attribution_table.json'):
        t = read_json(bound(rel))
        row = next(r for r in t['rows'] if (r['comparison'], r['observable'], r['band']) ==
                   ('R1:pk_ifp', 'Lambda_c', 'scalar'))
        assert row['registered_by'] == ['r1-lambda-vs-ifp-scalar'] and row['ok'] is True
        assert row['size'] == pytest.approx(0.019951119251258115, rel=1e-12)
    _need(P5R5)
    s5 = read_json(P5R5 / 'R1' / 'manifest.json')['reporting']['pk']['scalars']['Lambda_c']
    assert (f"{s5['value']:.4e}", f"{s5['difference']:.2e}",
            f"{100 * s5['relative_difference']:.2f}", f"{s5['z']:.2f}", s5['pass']) == (
        '5.1317e-05', '6.18e-07', '1.22', '1.98', True)
    for seed, (mean_t, pct, zz) in (('701', ('5.7841e-05', '0.94', '5.73')),
                                    ('702', ('5.7875e-05', '1.00', '6.09'))):
        e = read_json(TREE / f'fs_seed{seed}' / 'export_R1' / 'manifest.json')[
            'eigenvalue_consistency']['global']
        assert f"{e['fixed_source']:.4e}" == mean_t
        assert f"{e['eigen_replicas']['mean']:.4e}" == '5.7302e-05'
        assert f"{100 * (e['fixed_source'] / e['eigen_replicas']['mean'] - 1):.2f}" == pct
        assert f"{e['vs_replica_mean_se']['z']:.2f}" == zz


@real
def test_real_e8_secondary_convention_quotes_equal_the_record():
    """The secondary-convention notes quote the convention record (sha256
    1d8ffaac..., verdict "P3/P5 stand", failed []) at 3 significant digits:
    the N3 values read from the record equal the card's H-7 values used by
    the CI test, and the quotes built from them are in the notes."""
    _need(CONVENTION)
    assert sha_file(CONVENTION) == CONVENTION_SHA
    rec = read_json(CONVENTION)
    assert (rec['kind'], rec['verdict'], rec['failed']) == (
        'tfm_c convention measurement', 'P3/P5 stand', [])
    t = rec['table']
    cb = rec['claim_band_with_delta']['delta_on_R1_side']
    v = {'table.R1.K.on.max_ratio': t['R1']['K']['on']['max_ratio'],
         'table.A.K.on.max_ratio': t['A']['K']['on']['max_ratio'],
         'table.R1.K.off.max_ratio': t['R1']['K']['off']['max_ratio'],
         'table.A.K.off.max_ratio': t['A']['K']['off']['max_ratio'],
         'table.R1.K.on.at.omega_rad_s': t['R1']['K']['on']['at']['omega_rad_s'],
         'table.A.K.on.at.omega_rad_s': t['A']['K']['on']['at']['omega_rad_s'],
         'claim_band_with_delta.delta_on_R1_side.claimed_intervals_rad_s[0][1]':
             cb['claimed_intervals_rad_s'][0][1],
         'claim_band_with_delta.delta_on_R1_side.n_claimed': cb['n_claimed']}
    for mesh in ('R1', 'A'):
        for q in ('beta_p3', 'Lambda_TFM_p3_s', 'Lambda_c_op_s', 'Lambda_IFP_s'):
            for f in ('relative_delta_on', 'ratio_on'):
                k = f'table.{mesh}.scalars.{q}.{f}'
                if k in N3:
                    v[k] = t[mesh]['scalars'][q][f]
    assert v == N3
    assert (t['R1']['K']['on']['at']['detector'], t['R1']['K']['on']['at']['mode']) == (
        'production', 'src')
    assert (t['A']['K']['on']['at']['detector'], t['A']['K']['on']['at']['mode']) == (
        'births', 'nu')
    assert t['A']['scalars']['Lambda_IFP_s']['relative_delta_on'] == \
        t['R1']['scalars']['Lambda_IFP_s']['relative_delta_on']
    assert cb['claimed_intervals_rad_s'][0][0] == 0.01
    assert rec['claim_band_with_delta']['as_recorded']['claimed_intervals_rad_s'] == \
        cb['claimed_intervals_rad_s']
    assert secondary_entry_failures(read_yaml(REGISTER), v) == []
    # DM12 on the record: a quote at 2 digits is not the record's
    w = dict(v, **{'table.R1.K.on.max_ratio': 0.018})
    assert secondary_entry_failures(read_yaml(REGISTER), w) != []


# ------------------------------------------------------------- the A re-pin

A_ALLOWED = {'artifacts_sha256.resolved_config.json', 'artifacts_sha256.tfm_kernel.npz',
             'case_sha256', 'peak_rss_bytes', 'repo.head', 'repo.n_untracked', 'repo.toplevel',
             'reporting.register.register.n_entries', 'reporting.register.register.path',
             'reporting.register.register.sha256', 'reporting.register.unused_entries',
             'source_sha256', 'timestamp_utc', 'wall_time_s'}


def a_rerun_failures(mn, mo, zn, zo) -> list:
    """The A re-pin gate (E8, Q3) on manifests and npz dicts."""
    bad = []
    if same_arrays(zo, zn) != ['case_sha256', 'source_sha256']:
        bad.append(f'npz: {same_arrays(zo, zn)}')
    if not set(dict_diff(mo, mn)) <= A_ALLOWED:
        bad.append(f'manifest: {sorted(set(dict_diff(mo, mn)) - A_ALLOWED)}')
    if mn['physics_sha256'] != CASE_R2['A'][1] or mn['case_sha256'] != CASE_R2['A'][0]:
        bad.append('digests')
    co, cn = (m['reporting']['register']['candidates'] for m in (mo, mn))
    if [(c['comparison'], c['observable'], c['band'], c['registered_by']) for c in co] != \
            [(c['comparison'], c['observable'], c['band'], c['registered_by']) for c in cn]:
        bad.append('candidates')
    if len(cn) != 33 or mn['reporting']['register']['unregistered'] != []:
        bad.append('33 registered candidates')
    if set(mn['reporting']['register']['unused_entries']) - set(
            mo['reporting']['register']['unused_entries']) != set(P7C_ENTRIES):
        bad.append('unused entries')
    if mn['reporting']['register']['register']['sha256'] != REGISTER_SHA:
        bad.append('register pin')
    if mn['verification'] != mo['verification'] or mn['verification_passed'] is not True:
        bad.append('verification')
    return bad


@real
def test_real_e8_a_rerun_equals_p5_r6_a():
    """The A case re-pinned (r2/A): every npz array bitwise equal to
    p5-r6/A except case_sha256 and source_sha256; physics_sha256 7848af58...;
    the 33 candidates with the same comparison, observable, band and
    registered_by, none unregistered; the manifest differs only in
    provenance and the register's path, sha256, entry count and unused
    entries (the two P7c entries register no A candidate); every gate
    record equal. DM14 (one candidate's registered_by changed) fails it."""
    _need(P5R6A)
    assert sha_file(P5R6A / 'tfm_kernel.npz') == P5R6A_NPZ
    mn, mo = man('r2', 'A'), read_json(P5R6A / 'manifest.json')
    with np.load(P5R6A / 'tfm_kernel.npz') as z:
        zo = {k: z[k] for k in z.files}
    zn = npz('r2', 'A')
    assert a_rerun_failures(mn, mo, zn, zo) == []
    assert str(zn['case_sha256']) == CASE_R2['A'][0] != str(zo['case_sha256'])
    dm14 = copy.deepcopy(mn)
    c = dm14['reporting']['register']['candidates'][0]
    c['registered_by'] = c['registered_by'] + ['secondary-convention']
    got = a_rerun_failures(dm14, mo, zn, zo)
    assert 'candidates' in got and len(got) == 2        # the candidate list and the manifest


# --------------------------------------------------------------- the A_set

@real
def test_real_e9_a_set_config_and_identity():
    """E9 (iii)(b): the auxiliary case r2/A_set.config.yaml is the A config
    committed at c76c05d (the committed one adds the P8b reporting.wp5
    block) with only the addendum's changes (name, the "REPORTING ONLY"
    description prefix, the CE A set as source.fixed_source, the build link
    added, require_registered false, absolute paths; its register a copy
    with the committed register's sha256), its run carries that config's
    case sha256; per replica its K at the cross-mesh observables equals the
    R1 run's cross_mesh_K, indexed by replica, detector and mode ids, to
    1e-12 of max |ref| (3.6e-15); DM15 (one point x (1 + 1e-10)) fails it."""
    cfg_path = bound('r2/A_set.config.yaml')
    aset = read_yaml(cfg_path)
    base = record_yaml('A')

    def rel(p):                        # a config path relative to configs/tfm, from 00runs/ on
        return _rel00(os.path.normpath(CFG / p))
    want = copy.deepcopy(base)
    want['name'] = 'triga_p7c_A_set'
    want['description'] = 'REPORTING ONLY (P7c E9, REV-79aca6a-02) ' + base['description']
    for r in want['source']['replicas']:
        r['path'] = rel(r['path'])
    want['source']['fixed_source'] = {'id': 'p7c_ce_A', 'mesh': 'A', 'replicas': [
        {'id': i, 'path': rel(p), 'sha256': s} for i, p, s in A_SET]}
    want['source']['gate_records'] = [dict(g, path=rel(g['path'])) for g in
                                      base['source']['gate_records']] + [
        dict(GATE_RECORDS[2], path=rel(GATE_RECORDS[2]['path']))]
    want['reporting']['register']['require_registered'] = False
    reg_copy = aset['reporting']['register']['path']
    assert sha_file(REAL / _rel00(reg_copy)) == REGISTER_SHA == \
        aset['reporting']['register']['sha256']
    want['reporting']['register']['path'] = _rel00(reg_copy)
    got = copy.deepcopy(aset)            # its paths absolute, compared from 00runs/ on
    paths = [r for r in got['source']['replicas']] + got['source']['fixed_source']['replicas'] \
        + got['source']['gate_records'] + [got['reporting']['register']]
    assert all(x['path'].startswith('/') for x in paths)
    for x in paths:
        x['path'] = _rel00(x['path'])
    assert got == want
    c = config.load_tfm_case(cfg_path)
    ms = man('r2', 'A_set')
    assert ms['case_sha256'] == c['sha256'] and ms['physics_sha256'] == c['physics_sha256']
    assert ms['verification_passed'] is True              # exit 0, recorded (not a gate)
    assert ms['reporting']['register']['require_registered'] is False
    zs, zr = npz('r2', 'A_set'), npz('r2', 'R1')
    assert identity_rel(zs, zr) <= 1e-12
    k = zs['K'].copy()
    modes, dets = _modes(zs)
    sub = k[:, :, [dets.index('births'), dets.index('production')]][
        ..., [modes.index('nu'), modes.index('src')]]
    i = np.unravel_index(np.argmax(np.abs(sub)), sub.shape)
    jd = [dets.index('births'), dets.index('production')][i[2]]
    jm = [modes.index('nu'), modes.index('src')][i[3]]
    k[i[0], i[1], jd, jm] *= 1 + 1e-10
    assert identity_rel(dict(zs, K=k), zr) > 1e-11


def identity_rel(zs, zr):
    """max |K_A_set - cross_mesh_K| / max |cross_mesh_K| over replicas
    (matched by label), the cross-mesh detectors and modes (matched by
    id)."""
    cm = man('r2', 'R1')['reporting']['cross_mesh']
    assert (cm['modes'], cm['detectors']) == (['nu', 'src'], ['births', 'production'])
    labs_s, labs_r = list(zs['replica_labels']), list(zr['replica_labels'])
    assert sorted(labs_s) == sorted(labs_r) and len(labs_r) == 5
    ms, ds = _modes(zs)
    K = zs['K'][[labs_s.index(lab) for lab in labs_r]]
    K = K[:, :, [ds.index(d) for d in cm['detectors']]][..., [ms.index(m) for m in cm['modes']]]
    assert np.array_equal(zs['omega'], zr['omega'])
    ref = zr['cross_mesh_K']
    return float(np.abs(K - ref).max() / np.abs(ref).max())


# ------------------------------------------------------ r2 against round 1

@real
@pytest.mark.parametrize('case', ['A', 'R1', 'A_set'])
def test_real_r2_equals_the_first_round_but_the_register(case):
    """The post-results round (r2, register 48fc20ea re-pinned) against the
    first round (the preregistered register 8473c623): every npz array
    bitwise equal except case_sha256; the manifest differs only in
    provenance and the register's path and sha256; the resolved config only
    in the register's sha256 (A_set: and its path); physics_sha256 equal."""
    zn, zo = npz('r2', case), npz('first', case)
    assert same_arrays(zo, zn) == ['case_sha256']
    mn, mo = man('r2', case), man('first', case)
    assert set(dict_diff(mo, mn)) <= {
        'artifacts_sha256.resolved_config.json', 'artifacts_sha256.tfm_kernel.npz',
        'case_sha256', 'peak_rss_bytes', 'repo.head', 'reporting.register.register.path',
        'reporting.register.register.sha256', 'timestamp_utc', 'wall_time_s'}
    assert mo['reporting']['register']['register']['sha256'] == PREREG_REGISTER_SHA
    assert mn['reporting']['register']['register']['sha256'] == REGISTER_SHA
    assert mn['physics_sha256'] == mo['physics_sha256'] and mn['case_sha256'] != mo['case_sha256']
    rn, ro = (read_json(bound(f'{ROUND[w]}{case}/resolved_config.json')) for w in ('r2', 'first'))
    assert set(dict_diff(ro, rn)) == ({'reporting.register.sha256'} if case != 'A_set' else
                                      {'reporting.register.sha256', 'reporting.register.path'})
    if case != 'A_set':
        assert mn['case_sha256'] == CASE_R2[case][0]


@real
def test_real_r2_attribution_equals_the_first_round():
    """The r2 attribution: the table rows equal the first round's in every
    field, only the register, its pins and the run root differ; the
    decompose arrays are bitwise equal."""
    a = read_json(bound('attribution/attribution_table.json'))
    b = read_json(bound('r2/attribution/attribution_table.json'))
    assert a['rows'] == b['rows']
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {
        'register', 'register_sha256', 'register_pinned_by_the_runs', 'run'}
    assert a['register_sha256'] == PREREG_REGISTER_SHA and b['register_sha256'] == REGISTER_SHA
    for mm in ('A', 'R1'):
        with np.load(TREE / 'attribution' / f'attribution_arrays_{mm}.npz') as x, \
                np.load(bound(f'r2/attribution/attribution_arrays_{mm}.npz')) as y:
            assert set(x.files) == set(y.files)
            assert all(x[k].tobytes() == y[k].tobytes() for k in x.files)


# --------------------------------------------------------- E9 (reported)

@real
def test_real_e9_claim_band_from_the_npz():
    """E9 (i), reported: the claim band of the run of record recomputed from
    the replica means (gain | |K_A/K_R1| - 1 | and phase |angle(K_A/K_R1)|
    below 0.02 for every cross-mesh observable): the npz mask, 38 points,
    [0.01, 39.8] rad/s plus the top grid point 1e4 rad/s (P5: [0.01,
    31.6], 36 points, history)."""
    m, z = man('r2', 'R1'), npz('r2', 'R1')
    modes, dets = _modes(z)
    KR = z['K'].mean(axis=0)[:, [dets.index('births'), dets.index('production')]][
        ..., [modes.index('nu'), modes.index('src')]]
    KA = z['cross_mesh_K'].mean(axis=0)
    ratio = KA / KR
    gain, phase = np.abs(np.abs(ratio) - 1), np.abs(np.angle(ratio))
    assert np.allclose(gain, z['claim_gain_spread'], rtol=1e-10, atol=1e-15)
    assert np.allclose(phase, z['claim_phase_spread'], rtol=1e-10, atol=1e-15)
    mine = np.all((gain < 0.02) & (phase < 0.02), axis=(1, 2))
    assert np.array_equal(mine, z['claim_claimed'])
    cb = m['reporting']['cross_mesh']['claim_band']
    w = z['omega']
    assert cb['n_claimed'] == int(mine.sum()) == 38
    assert cb['claimed_intervals_rad_s'] == [[0.01, pytest.approx(39.810717055349734, rel=1e-12)],
                                             [1e4, 1e4]]
    assert np.all(mine[w <= 39.82]) and not mine[(w > 39.82) & (w < 1e4)].any()


def test_without_00runs_every_real_data_test_skips(monkeypatch):
    """CI's checkout has no 00runs: with the real-data roots set to None,
    every test_real_* of this module skips before building a path."""
    for name in ('REAL', 'TREE', 'RUN', 'P5R6A', 'P5R5', 'REPROV', 'CONVENTION', 'ANALYSIS'):
        monkeypatch.setitem(globals(), name, None)
    for f in (man, npz, _e8):
        f.cache_clear()
    try:
        calls = {
            'test_real_e7_bindings_by_id_and_npz_sha256': lambda: (
                test_real_e7_bindings_by_id_and_npz_sha256()),
            'test_real_e7_run_of_record_identity': lambda: (
                test_real_e7_run_of_record_identity(None)),
            'test_real_e7_gates_rederived_from_the_npz_and_records':
                test_real_e7_gates_rederived_from_the_npz_and_records,
            'test_real_e7_no_kernel_share_on_the_pooled_support_of_both_sets':
                test_real_e7_no_kernel_share_on_the_pooled_support_of_both_sets,
            'test_real_e7_band_kernel_term_with_two_kernels':
                test_real_e7_band_kernel_term_with_two_kernels,
            'test_real_e7_register_gate_matches_the_committed_register':
                test_real_e7_register_gate_matches_the_committed_register,
            'test_real_e8_inputs_are_the_run_arrays': test_real_e8_inputs_are_the_run_arrays,
            'test_real_e8_every_candidate_passes_the_rule_and_the_table_agrees':
                test_real_e8_every_candidate_passes_the_rule_and_the_table_agrees,
            'test_real_e8_post_results_values_are_the_run_of_record':
                test_real_e8_post_results_values_are_the_run_of_record,
            'test_real_e8_secondary_convention_quotes_equal_the_record':
                test_real_e8_secondary_convention_quotes_equal_the_record,
            'test_real_e8_a_rerun_equals_p5_r6_a': test_real_e8_a_rerun_equals_p5_r6_a,
            'test_real_e9_a_set_config_and_identity': test_real_e9_a_set_config_and_identity,
            'test_real_r2_equals_the_first_round_but_the_register': lambda: (
                test_real_r2_equals_the_first_round_but_the_register('R1')),
            'test_real_r2_attribution_equals_the_first_round':
                test_real_r2_attribution_equals_the_first_round,
            'test_real_e9_claim_band_from_the_npz': test_real_e9_claim_band_from_the_npz}
        assert sorted(calls) == sorted(n for n in globals() if n.startswith('test_real_'))
        for name, fn in calls.items():
            with pytest.raises(pytest.skip.Exception, match='not present'):
                fn()
    finally:
        for f in (man, npz, _e8):
            f.cache_clear()
