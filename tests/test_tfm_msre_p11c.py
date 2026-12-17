"""TASK-20261012-04 P11c (card addendum 2026-11-20, B5): ``tools/tfm_msre.py
salt evaluate derive|impact``, the reduced flow cases of the salt variants and
the impact record.

Everything in the default suite runs on a synthetic world built here in tmp:
a base flow case (``configs/tfm/msre_c2_flow_C2.yaml`` with its pinned inputs
replaced by synthetic exports, delayed-column kernels, a gate record, a
volume record and a register), synthetic salt-variant records (pinned for
the test through ``VARIANT_RECORD_PINS``), and synthetic ``run_tfm`` outputs
whose every reading is a closed-form function of the seed. Nothing runs a
flow case (the cases of record are not run here). Expectations are this
module's own arithmetic on its own value tables, never the tool's.

What is checked:

1. ``derive``: the YAML keeps the primary and ``flow_off`` only, with
   ``name``, ``outputs.dir``, ``source.replicas`` (the npz sha256, never the
   h5), ``source.gate_records`` (the base's id, the manifest's sha256) and
   ``operator.delayed_columns`` changed; ``reporting.systematics``,
   ``cross_mesh`` and ``claim_rule`` absent; paths relative to the YAML;
   ``flow_off`` inherits the new delayed-column set; the key-by-key check
   passes and lists exactly the allowed differences. ``salt_key_check``
   refuses every other changed key (one per section), a kept or modified
   removed key, a kept removed variant, a dropped ``flow_off``, ``flow_off``
   with c2's own columns, a renamed gate-record id, and accepts a moved
   pinned path of the same sha256.
2. The refusals of ``derive`` (exit 2, no record): another variant's
   record, S0 with a record, a variant without one, a variant without its
   inputs, an export of another deck variant (and of c2 under a variant
   record), an npz differing from its manifest, a gate record over other
   exports, a gate record with a gate not true (R3, as Sc's five-replica
   record), an edited gate-record analysis, a baseline of another kind,
   variant or failing, a copied volume record or register of another
   sha256, repeated seeds, a non-empty output directory, a path under
   ``reactors/``.
3. ``impact`` binding: a run of another case (case_sha256), of other
   replicas (npz sha256 or order), an npz differing from its manifest, an
   edited derived YAML, gate record or baseline, labels not following the
   replicas, an overlap of another variant or physics, two cases of one
   variant, no S0, no target, another frequency grid: exit 2.
4. The readings, the path-step differences and T1-T4 on the synthetic
   runs, against this module's arithmetic: paired (same seed set, aligned by
   seed even when the gate record lists the replicas in another order)
   with sd ddof 1 / sqrt(n), independent otherwise with sqrt(se_1^2 +
   se_2^2); T1 normalized by 216.09, T2 absolute, the strict limits, the
   3-sigma rule and "unresolved"; the kernel ratio at omega indices 10, 20,
   30, 40 (0.1, 1, 10, 100 rad/s), static = ``K_variant_flow_off``, phase of
   variant over S0; the loop share from ``flow_out_of_model_share``; the
   family fractions per replica.
5. The controls: C1 (S0 against the reference run, per (replica, detector,
   mode) K denominator, drho absolute, k relative, replicas aligned by npz
   sha256), C2 (the overlap against S0, not against the reference), C3 with
   F0 judged on ``flow_off``'s k_flow/k_static within 1e-13 (owner
   2026-11-22; F0 passes although flow_off's K differs from its static twin
   by 1.5e-2), F1 over every label, the backward error over every
   ``backward_error*`` and ``static_fuel_backward_error*`` array; exit 1 on
   a failed or unevaluated control, exit 0 when all pass. TASK-20261124-03
   M8: the C1 reference must be a run of S0's base case (the world's
   reference is one: case_sha256 and physics_sha256 of the synthetic base;
   the S0 run or a run of the P8 case of record is refused), the C2 overlap
   must not be the S0 run (the world's overlap repeats S0's arrays with
   another manifest), and C2 records the overlap's platform.
6. Default paths: the base case of record resolves to the P8 run's
   case_sha256 and its file is unchanged; ``salt record`` and ``salt
   baseline`` still dispatch.
7. S0's inputs, given or not, pin the base case's sha256 (fix e08ba46).
   Sc derives on an R4-failed gate record only with the owner's ruling
   (``--owner-ruling``, the P11b final record, sha256 pinned): the case pins
   ``gate_waiver.json`` (R4_lambda only), salt_case.json and the impact
   record carry the caveat (readings, ``caveats``, the steps it enters, the
   target's), no unruled variant does, and impact refuses an uncaveated run
   of the ruled case. Refused: no ruling, a tampered one, another variant's,
   another kind, id or text, another gate record, R4 true, R3 failed too.
8. The src waiver (f91dc90, 19cfc52): ``config.load_tfm_case`` refuses a
   missing, unpinned, non-JSON or other-kind waiver, one naming another gate
   record or waiving anything but exactly R4_lambda, and the schema's extra
   keys or a waiver on a replica; the waiver enters the case sha256, not
   physics_sha256. ``validate.load_gate_record`` waives a failed R4 only
   with a waiver, refuses a waiver of another gate or record, a changed
   waiver file, R3 failed too, a passing R4, and a waiver with a TFM-B or a
   build-link record. run_tfm's manifest is caveated (``caveated``,
   ``gate_record_waivers``, the input's waiver) only when the reader applied
   the waiver; every numeric array equals the default run's.

Records tests (skip unless the gitignored records are found: the 00runs/ of
this tree, of a tree above it, or ``$MSRNOISE_RUNS_ROOT``): S0, Sa and Sp
derive from their real inputs and pass the key check; the base resolved
config equals ``p8-r2/C2/resolved_config.json``; without the ruling Sc is
refused on its five- and 15-replica gate records, and with the P11b final
record it derives on the 15-replica one, whose waiver validate accepts (and
refuses on Sp's passing R4); T4 on the real gate records (Sa against S0)
fires, re-derived here from ``analysis.json``; C3 F0 and F1 pass and C1 is
zero on the P8 C2 run against itself, whose flow_off K differs from its
static twin by more than 1e-3.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_tfm_msre_p2 as P2T
from msrnoise import config as cfg
from path_probe import readable_dir, readable_file

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'configs' / 'tfm' / 'msre_c2_flow_C2.yaml'
P8_CASE_SHA256 = '30ab93754c72f6258f5c4afe8e216b6aaa7cd6410266f713ac9884c37fc29bf3'

# Card B5 constants, written here (never read from the tool)
T1_SCALE, T1_LIMIT = 216.09, 0.02
T2_LIMIT = 0.007
T3_SCALE, T3_LIMIT = 0.006865, 0.02
T4_SCALE, T4_LIMIT = 3.218e-4, 0.05
KERNEL_INDICES = (10, 20, 30, 40)
OMEGA = np.logspace(-2.0, 4.0, 61)
DETS, MODES = ['births', 'production'], ['src', 'nu']
DI, MI = 1, 1                # production, nu
FO = '_variant_flow_off'
GATE_ID = 'msre_gates_p3'

# per-seed noise tables (closed form; the seed set decides pairing)
EPS = {1: 0.3, 2: -1.1, 3: 0.7, 4: 0.2, 5: -0.4, 6: 0.9, 7: -0.6}
EPS2 = {1: -0.5, 2: 0.4, 3: 1.0, 4: -0.8, 5: 0.1, 6: -0.3, 7: 0.6}
FAM = [0.035, 0.176, 0.176, 0.391, 0.159, 0.063]   # sum 1.0

CARD = {'S0': 'S0', 'c2-sc': 'Sc', 'c2-sp': 'Sp', 'c2-sa': 'Sa'}
SEEDS = {'S0': [1, 2, 3, 4, 5], 'c2-sc': [1, 2, 3, 4, 5, 6, 7], 'c2-sp': [1, 2, 3, 4, 5],
         'c2-sa': [1, 2, 3, 4, 5]}
# the S0 gate record lists its replicas out of seed order (pairing is by seed)
GATE_ORDER = {'S0': [3, 1, 5, 2, 4]}
# per variant: base value and noise amplitude multiplier (Sa's 1.5 x S0's noise
# makes every paired difference vary with the seed, so sigma_D is not roundoff)
P = {
    'S0':    dict(amp=1.0, drho=216.0, ratio=0.6895, bs=6.865e-3, lam=3.218e-4, k=1.0232,
                  kp=1.0165, beta=6.90e-3, imp=1.30, loop=0.1107, kst=0.9905,
                  a=0.0, b=0.0, g=0.0, h=0.0,
                  bl=dict(k=0.99136, ksd=1.5e-4, beta=6.88e-3, bsd=6.0e-5, lam=3.218e-4,
                          lsd=2.0e-7, leak=0.0396, leaksd=3.6e-5)),
    'c2-sc': dict(amp=2.0, drho=214.0, ratio=0.6900, bs=6.880e-3, lam=3.220e-4, k=0.9915,
                  kp=0.9850, beta=6.89e-3, imp=1.31, loop=0.1110, kst=0.9600,
                  a=0.002, b=0.003, g=0.001, h=-0.002,
                  bl=dict(k=0.99152, ksd=1.6e-4, beta=6.85e-3, bsd=5.0e-5, lam=3.20e-4,
                          lsd=2.1e-7, leak=0.0400, leaksd=3.7e-5)),
    'c2-sp': dict(amp=0.5, drho=213.0, ratio=0.6890, bs=6.870e-3, lam=3.218e-4, k=0.8950,
                  kp=0.8880, beta=6.95e-3, imp=1.29, loop=0.1105, kst=0.8900,
                  a=-0.001, b=0.002, g=0.0005, h=0.001,
                  bl=dict(k=0.89500, ksd=1.4e-4, beta=6.93e-3, bsd=4.0e-5, lam=3.10e-4,
                          lsd=1.9e-7, leak=0.0380, leaksd=3.5e-5)),
    # Sa against S0: T1 D = -4.28 pcm (0.0198 of 216.09: does not fire; 0.0202 of
    # 212), T2 D = +0.006 absolute (does not fire; 0.0087 of 0.6895), T3 D = +2e-4
    # (0.029 > 0.02 but |D| <= 3 sigma_D: unresolved), T4 D = -4.65e-5 s (0.1445,
    # z ~ 1e3: fires)
    'c2-sa': dict(amp=1.5, drho=216.0 - 4.28, ratio=0.6895 + 0.006, bs=6.865e-3 + 2.0e-4,
                  lam=3.218e-4 - 4.65e-5, k=1.0233, kp=1.0166, beta=6.93e-3, imp=1.32,
                  loop=0.1117, kst=1.0230, a=0.003, b=-0.004, g=0.002, h=0.003,
                  bl=dict(k=1.02338, ksd=1.7e-4, beta=6.93e-3, bsd=4.7e-5, lam=2.751e-4,
                          lsd=2.1e-7, leak=0.0384, leaksd=3.6e-5)),
}
# the overlap run's manifest keys beside S0's (a repeat elsewhere: C2 records the platform)
OVERLAP_MANIFEST = {'platform': {'host_label': 'overlap site', 'blas_kernel': 'Haswell'},
                    'wall_time_s': 2.0}
AMP = dict(drho=0.05, ratio=1.0e-5, bs=1.0e-3, lam=3.0e-7, k=1.0e-4, kp=1.0e-4, beta=5.0e-5,
           imp=1.0e-3, loop=1.0e-5, kst=1.0e-4)


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The tool's records run git: no inherited GIT_* variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
    return sha256(path)


def noise(v, key, s):
    """The per-seed value of reading key of variant v."""
    p = P[v]
    return p[key] + AMP[key] * p['amp'] * EPS[s]


def noise2(v, key, s):
    p = P[v]
    return p[key] + AMP[key] * p['amp'] * EPS2[s]


# ------------------------------------------------------------------ the world

def variant_record(d: Path, v: str) -> Path:
    """A synthetic salt-variant record that load_deck_record accepts once its
    sha256 is pinned (materials.xml differs from c2, the rest is c2's)."""
    deck = {n: TM.DECK_PINS['c2'][n] for n in TM.DECK_FILES}
    deck['materials.xml'] = hashlib.sha256(f'materials of {v}'.encode()).hexdigest()
    rec = {'kind': TM.KIND_VARIANT_RECORD, 'version': TM.VARIANT_RECORD_VERSION,
           'variant': v, 'card_id': CARD[v], 'definition': f'synthetic {v}',
           'parent': {'c2': {'sha256': dict(TM.DECK_PINS['c2'])}},
           'deck': {'sha256': deck}}
    p = d / 'records' / v / 'corrections.json'
    write_json(p, rec)
    return p


def deck_entry(rec_path: Path, v: str) -> dict:
    r = json.loads(rec_path.read_text())
    return {'variant': v, 'card_id': CARD[v], 'definition': r['definition'],
            'record': {'path': str(rec_path), 'sha256': sha256(rec_path)},
            'deck_sha256': r['deck']['sha256'], 'of_record': False, 'rule': 'x',
            'budget_conforms': True}


def write_export(d: Path, seed: int, kind: str, npz: str, dv, tag: str) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / npz, x=np.array([seed, len(tag)], dtype=float), tag=np.array(tag))
    art = {npz: sha256(d / npz)}
    if npz == TM.EIGEN_EXPORT_NPZ:          # the h5 artifact: never the pinned file
        (d / 'tfm_msre_matrices.h5').write_bytes(f'h5 {tag}'.encode())
        art['tfm_msre_matrices.h5'] = sha256(d / 'tfm_msre_matrices.h5')
    man = {'kind': kind, 'budget_name': 'production',
           'budget': {'n_particles': 1000, 'n_batches': 10, 'n_inactive': 2, 'seed': seed},
           'artifacts_sha256': art}
    if dv is not None:
        man['deck_variant'] = dv
        man['deck_files_sha256'] = dict(dv['deck_sha256'])
    write_json(d / 'manifest.json', man)
    return {'dir': d, 'seed': seed, 'npz_sha256': art[npz],
            'manifest_sha256': sha256(d / 'manifest.json')}


def gate_values(v, seeds):
    reps = []
    for s in seeds:
        beta = noise(v, 'beta', s)
        frac = [FAM[i] + 0.002 * P[v]['amp'] * EPS[s] * (i - 2.5) for i in range(6)]
        reps.append({'seed': s, 'k_combined': noise(v, 'k', s), 'k_p_C2': noise2(v, 'kp', s),
                     'beta_IFP': beta, 'lambda_IFP_s': noise2(v, 'lam', s),
                     'beta_IFP_by_family': [beta * f for f in frac], 'frac': frac,
                     'imp': noise(v, 'imp', s)})
    return reps


def write_gate(d: Path, v: str, exports: list, dv, *, summary=None, fractions=True,
               build='necluster') -> Path:
    order = GATE_ORDER.get(v, [e['seed'] for e in exports])
    by_seed = {e['seed']: e for e in exports}
    vals = {r['seed']: r for r in gate_values(v, [e['seed'] for e in exports])}
    reps = []
    for s in order:
        r = vals[s]
        rep = {'seed': s, 'export_manifest_sha256': by_seed[s]['manifest_sha256'],
               'k_combined': r['k_combined'], 'beta_IFP': r['beta_IFP'],
               'beta_IFP_by_family': r['beta_IFP_by_family'], 'lambda_IFP_s': r['lambda_IFP_s']}
        if fractions:
            rep['ifp_family_fractions'] = r['frac']
        reps.append(rep)
    agg = {k: {'values': [vals[s][src] for s in order]}
           for k, src in (('k_combined', 'k_combined'), ('k_p_C2', 'k_p_C2'),
                          ('beta_IFP', 'beta_IFP'), ('lambda_IFP_s', 'lambda_IFP_s'))}
    ana = {'replicas': reps, 'aggregates': agg}
    gates = {'R7_reported': {'importance_ratio_delayed_over_prompt': {
        'C2': {'values': [vals[s]['imp'] for s in order]}}}}
    res = {'analysis.json': write_json(d / 'analysis' / 'analysis.json', ana),
           'gates.json': write_json(d / 'analysis' / 'gates.json', gates)}
    gs = summary or {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True,
                     'R4_refinement': True, 'R5_k': None, 'R6_prompt_k': None,
                     'XB1_k_vs_I5': True}
    man = {'kind': TM.KIND_GATES, 'results': res, 'gate_summary': gs, 'build': {'name': build}}
    if dv is not None:
        man['deck_variant'] = dv
    write_json(d / 'manifest.json', man)
    return d


def write_baseline(path: Path, v: str, dv) -> Path:
    b = P[v]['bl']
    vals = {'k_combined': [b['k'], b['ksd']], 'beta_eff': b['beta'], 'lambda_eff_s': b['lam'],
            'leakage': [b['leak'], b['leaksd']],
            'ifp_sd_first_order': {'beta_eff': b['bsd'], 'lambda_eff_s': b['lsd']}}
    if dv is None:
        rec = {'kind': TM.KIND_BASELINE, 'I5': {'pass': True, 'values': vals}}
    else:
        rec = dict(vals, kind=TM.KIND_SALT_BASELINE, variant=v,
                   deck_variant={'record': dict(dv['record'])})
        rec['pass'] = True
    write_json(path, rec)
    return path


def variant_inputs(root: Path, v: str, dv) -> dict:
    d = root / v
    exports = [write_export(d / 'exports' / f'seed{s}', s, TM.KIND_EIGEN_EXPORT,
                            TM.EIGEN_EXPORT_NPZ, dv, f'{v}/{s}') for s in SEEDS[v]]
    dcs = [write_export(d / 'dc' / f'seed{s}', s, TM.KIND_DC_EXPORT, TM.DC_EXPORT_NPZ, dv,
                        f'{v}/dc{s}') for s in (801, 802)]
    gate = write_gate(d / 'gate_record', v, exports, dv)
    bl = write_baseline(d / ('baseline_record.json' if dv is None else 'salt_baseline.json'),
                        v, dv)
    return {'exports': exports, 'dcs': dcs, 'gate': gate, 'baseline': bl}


def write_base(root: Path, s0: dict) -> Path:
    """configs/tfm/msre_c2_flow_C2.yaml with every pinned input replaced by
    the synthetic S0 inputs (absolute paths)."""
    raw = yaml.safe_load(BASE.read_text())
    vol = root / 'volumes'
    vol.mkdir(parents=True, exist_ok=True)
    vsha = write_json(vol / TM.VOLUME_JSON, {'synthetic volume record': 1})
    reg = root / 'register.yaml'
    reg.write_text('synthetic: register\n')
    raw['source']['replicas'] = [{'id': f'seed{e["seed"]}', 'path': str(e['dir']),
                                  'sha256': e['npz_sha256']} for e in s0['exports']]
    raw['source']['gate_records'] = [{'id': GATE_ID, 'path': str(s0['gate'] / 'manifest.json'),
                                      'sha256': sha256(s0['gate'] / 'manifest.json')}]
    dcr = [{'id': f'seed{e["seed"]}', 'path': str(e['dir']), 'sha256': e['npz_sha256']}
           for e in s0['dcs']]
    raw['operator']['delayed_columns']['replicas'] = dcr
    raw['reporting']['cross_mesh']['operator']['delayed_columns']['replicas'] = copy.deepcopy(dcr)

    def fix_vol(flow):
        if isinstance(flow, dict) and 'volume_record' in flow:
            flow['volume_record'] = {'path': str(vol), 'sha256': vsha}
    fix_vol(raw['operator']['flow'])
    fix_vol(raw['reporting']['cross_mesh']['operator']['flow'])
    for x in raw['variants']:
        fix_vol(x.get('flow'))
    raw['reporting']['register'] = {'path': str(reg), 'sha256': sha256(reg),
                                    'require_registered': True}
    p = root / 'base' / 'base_flow.yaml'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(raw, sort_keys=False))
    cfg.load_tfm_case(p)            # a valid TFM case
    return p


def pin_records(mp, recs: dict) -> None:
    for v, p in recs.items():
        mp.setitem(TM.VARIANT_RECORD_PINS, v, sha256(p))


def derive_argv(w, v, out, **over) -> list:
    inp = w['inputs'][v]
    a = {'--variant': v, '--out-dir': str(out), '--site': 'owl',
         '--base-config': str(w['base']), '--baseline': str(inp['baseline'])}
    if v != 'S0':
        a.update({'--deck-record': str(w['records'][v]),
                  '--exports': [str(e['dir']) for e in inp['exports']],
                  '--delayed-columns': [str(e['dir']) for e in inp['dcs']],
                  '--gate-record': str(inp['gate'])})
    a.update(over)
    argv = ['salt', 'evaluate', 'derive']
    for k, x in a.items():
        if x is None:
            continue
        argv += [k] + (list(x) if isinstance(x, list) else [x])
    return argv


# ------------------------------------------------------------------ synthetic runs

def kernel(v, seeds, static=False, static_fuel=False):
    """K[r, omega, detector, mode]: c(i, d, m) w_v(seed_r) f_v(i);
    entry (0, 1) of magnitude 1e-6 (the per-entry denominator of C1)."""
    p = P[v]
    i = np.arange(61)
    c = np.ones((61, 2, 2), dtype=complex) * np.exp(-0.1j * i)[:, None, None]
    c[:, 0, 1] *= 1e-6
    c[:, 1, 0] *= 0.5 * np.exp(0.3j)
    if static_fuel:          # the static twin of flow_off: other columns (1.5e-2 apart)
        f = 1.015 * (1 + 0.0 * i)
        c = c * 0.98 * np.exp(0.02j)
    elif static:
        f = (1 + p['g'] * i) * np.exp(1j * p['h'] * i)
        c = c * 0.98 * np.exp(0.02j)
    else:
        f = (1 + p['a'] * i) * np.exp(1j * p['b'] * i)
    rows = [c * f[:, None, None] * wfac(v, s) for s in seeds]
    return np.array(rows)


def wfac(v, s):
    """The per-seed factor of a kernel: amplitude and phase vary with the seed."""
    a = P[v]['amp']
    return (1 + 0.001 * a * EPS[s]) * np.exp(1j * 0.002 * a * EPS2[s])


def run_arrays(v, seeds) -> dict:
    n = len(seeds)
    drho = np.array([noise(v, 'drho', s) for s in seeds])
    ratio = np.array([noise(v, 'ratio', s) for s in seeds])
    bs = np.array([noise(v, 'bs', s) for s in seeds])
    kst = np.array([noise(v, 'kst', s) for s in seeds])
    loop = np.array([noise(v, 'loop', s) for s in seeds])
    z = {'omega': OMEGA.copy(), 'detector_ids': np.array(DETS), 'mode_ids': np.array(MODES),
         'K': kernel(v, seeds), 'K' + FO: kernel(v, seeds, static=True),
         'static_fuel_K': kernel(v, seeds) * 1.001,
         'static_fuel_K' + FO: kernel(v, seeds, static_fuel=True),
         'backward_error': np.full((n, 61), 1e-14), 'backward_error' + FO: np.full((n, 61), 2e-14),
         'static_fuel_backward_error': np.full((n, 61), 3e-14),
         'static_fuel_backward_error' + FO: np.full((n, 61), 4e-14),
         'flow_drho_circ_pcm': drho, 'flow_beta_op_static': bs, 'flow_beta_op_flow': bs * ratio,
         # the primary's k_static differs from flow_off's (F0 reads flow_off's own)
         'flow_k_static': kst * (1 + 1e-9), 'flow_k_flow': kst * (1 - 2.0e-3),
         'flow_out_of_model_share': loop, 'flow_no_column_share': np.full(n, 0.25),
         'flow_conservation_max_abs_defect': np.full(n, 4.4e-16), 'flow_min_E0': np.zeros(n),
         'flow_drho_circ_pcm' + FO: np.zeros(n), 'flow_beta_op_static' + FO: bs,
         'flow_beta_op_flow' + FO: bs, 'flow_k_static' + FO: kst.copy(),
         'flow_k_flow' + FO: kst.copy(), 'flow_out_of_model_share' + FO: np.zeros(n),
         'flow_no_column_share' + FO: np.full(n, 0.5),
         'flow_conservation_max_abs_defect' + FO: np.zeros(n), 'flow_min_E0' + FO: np.zeros(n),
         'replica_labels': np.array([f'tfm_msre_eigen_v1:seed{s}:{v}/exports/seed{s}'
                                     for s in seeds])}
    return z


def write_run(d: Path, arrays: dict, *, case_sha, physics, replicas, extra=None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / 'tfm_kernel.npz', **arrays)
    man = {'case_sha256': case_sha, 'physics_sha256': physics,
           'artifacts_sha256': {'tfm_kernel.npz': sha256(d / 'tfm_kernel.npz')},
           'inputs': {'replicas': replicas}, 'threads': {'required': 12},
           'wall_time_s': 1.0, 'verification_passed': True,
           'verification': {'gates': {'backward_error': {'max': 4e-14, 'limit': 1e-12,
                                                          'pass': True}}}}
    man.update(extra or {})
    write_json(d / 'manifest.json', man)
    return d


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def case_run(w, v, d: Path, arrays=None, **man_over) -> Path:
    """A run_tfm output of variant v's derived case (bound by case_sha256 and
    the replica npz sha256 in the derived order)."""
    rec = w['derived'][v]
    reps = [{'id': r['id'], 'npz_sha256': r['npz_sha256']} for r in rec['inputs']['replicas']]
    kw = dict(case_sha=rec['case']['case_sha256'], physics=rec['case']['physics_sha256'],
              replicas=reps)
    kw.update(man_over)
    return write_run(d, run_arrays(v, SEEDS[v]) if arrays is None else arrays, **kw)


def reference_arrays(w) -> dict:
    """The P8 stand-in: S0's arrays, replicas in reverse order, K x (1 + 5e-9),
    drho + 5e-7 pcm, k x (1 + 5e-12) (all within C1, all outside C2)."""
    z = run_arrays('S0', SEEDS['S0'])
    rev = list(range(len(SEEDS['S0'])))[::-1]
    out = {}
    for k, a in z.items():
        out[k] = a[rev] if (a.ndim >= 1 and a.shape[0] == len(rev) and k != 'omega') else a
    for suf in ('', FO):
        out['K' + suf] = out['K' + suf] * (1 + 5e-9)
        out['flow_drho_circ_pcm' + suf] = out['flow_drho_circ_pcm' + suf] + 5e-7
        out['flow_k_flow' + suf] = out['flow_k_flow' + suf] * (1 + 5e-12)
        out['flow_k_static' + suf] = out['flow_k_static' + suf] * (1 + 5e-12)
    return out


def reference_run(w, d: Path, arrays=None, case_sha=None) -> Path:
    """The P8 stand-in run: a run of the world's base case (its case_sha256 and
    physics_sha256, as the P8 C2 run is of configs/tfm/msre_c2_flow_C2.yaml),
    unless case_sha names another case."""
    shas = [e['npz_sha256'] for e in w['inputs']['S0']['exports']][::-1]
    reps = [{'id': f'seed{s}', 'npz_sha256': h} for s, h in zip(SEEDS['S0'][::-1], shas)]
    return write_run(d, reference_arrays(w) if arrays is None else arrays,
                     case_sha=w['base_case_sha256'] if case_sha is None else case_sha,
                     physics=w['base_physics_sha256'], replicas=reps)


def impact_argv(w, out, cases=None, overlap=True, reference=None, extra=()) -> list:
    argv = ['salt', 'evaluate', 'impact', '--out-dir', str(out), '--site', 'owl',
            '--reference-c2', str(reference or w['reference'])]
    for dd, rd in (cases or [(w['derive_dirs'][v], w['runs'][v]) for v in w['runs']]):
        argv += ['--case', str(dd), str(rd)]
    if overlap is True:
        argv += ['--overlap', str(w['derive_dirs']['S0']), str(w['overlap'])]
    elif overlap:
        argv += ['--overlap', *map(str, overlap)]
    return argv + list(extra)


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp('p11c_world')
    recs = {v: variant_record(root, v) for v in ('c2-sc', 'c2-sp', 'c2-sa')}
    dvs = {v: deck_entry(p, v) for v, p in recs.items()}
    inputs = {'S0': variant_inputs(root, 'S0', None)}
    for v in recs:
        inputs[v] = variant_inputs(root, v, dvs[v])
    w = {'root': root, 'records': recs, 'dv': dvs, 'inputs': inputs}
    w['base'] = write_base(root, inputs['S0'])
    w['derive_dirs'], w['derived'], w['runs'] = {}, {}, {}
    mp = pytest.MonkeyPatch()
    try:
        pin_records(mp, recs)
        for v in ('S0', 'c2-sc', 'c2-sp', 'c2-sa'):
            out = root / 'derive' / v
            assert TM.main(derive_argv(w, v, out)) == 0, v
            w['derive_dirs'][v] = out
            w['derived'][v] = json.loads((out / TM.SALT_CASE_JSON).read_text())
    finally:
        mp.undo()
    for v in ('S0', 'c2-sc', 'c2-sp', 'c2-sa'):
        w['runs'][v] = case_run(w, v, root / 'runs' / v)
    # the base case as config.load_tfm_case resolves it, and S0's derive record agrees
    base = cfg.load_tfm_case(w['base'])
    w['base_case_sha256'], w['base_physics_sha256'] = base['sha256'], base['physics_sha256']
    assert w['derived']['S0']['base_config']['case_sha256'] == w['base_case_sha256']
    assert w['derived']['S0']['base_config']['physics_sha256'] == w['base_physics_sha256']
    assert w['base_case_sha256'] != P8_CASE_SHA256
    # the overlap: a repeat of S0 (same arrays) on another platform, so its manifest
    # is not S0's (TASK-20261124-03 M8)
    w['overlap'] = case_run(w, 'S0', root / 'runs' / 'S0_overlap', extra=OVERLAP_MANIFEST)
    assert sha256(w['overlap'] / 'manifest.json') != sha256(w['runs']['S0'] / 'manifest.json')
    w['reference'] = reference_run(w, root / 'runs' / 'p8_C2')
    out = root / 'impact'
    w['impact_exit'] = TM.main(impact_argv(w, out))
    w['impact_dir'] = out
    w['impact'] = json.loads((out / TM.SALT_IMPACT_JSON).read_text())
    return w


@pytest.fixture
def pins(world, monkeypatch):
    pin_records(monkeypatch, world['records'])
    return world


def fresh(world, name) -> Path:
    d = world['root'] / 'scratch'
    d.mkdir(exist_ok=True)
    i = 0
    while (d / f'{name}{i}').exists():
        i += 1
    return d / f'{name}{i}'


def copy_derive(world, v) -> Path:
    """A copy of v's derive record at the original's depth plus one (its
    relative input paths resolve under a fresh directory, filled by the
    caller), as <scratch>/deep<i>/x/derive."""
    d = fresh(world, 'deep') / 'x' / 'derive'
    shutil.copytree(world['derive_dirs'][v], d)
    return d


# ================================================================== 1. derive

DERIVE_ALLOWED = ['name', 'operator.delayed_columns', 'outputs.dir', 'reporting.claim_rule',
                  'reporting.cross_mesh', 'reporting.systematics', 'source.gate_records',
                  'source.replicas', 'variants']


def test_derive_writes_the_reduced_case(world):
    for v in ('S0', 'c2-sc', 'c2-sp', 'c2-sa'):
        out = world['derive_dirs'][v]
        rec = world['derived'][v]
        man = json.loads((out / 'manifest.json').read_text())
        y = out / rec['case']['yaml']
        assert set(man['files_sha256']) == {y.name, TM.SALT_CASE_JSON}
        assert all(sha256(out / n) == h for n, h in man['files_sha256'].items())
        assert sorted(p.name for p in out.iterdir()) == sorted(['manifest.json', y.name,
                                                                TM.SALT_CASE_JSON])
        raw = yaml.safe_load(y.read_text())
        base = yaml.safe_load(world['base'].read_text())
        name = f'{base["name"]}_p11c_{CARD[v]}'
        assert y.name == f'{name}.yaml' and raw['name'] == name == rec['name']
        assert raw['outputs']['dir'] == f'00runs/tfm_msre/{name}'
        inp = world['inputs'][v]
        # replicas: ids seed<s>, the npz sha256 (never the h5), paths relative to the YAML
        assert [r['id'] for r in raw['source']['replicas']] == [f'seed{s}' for s in SEEDS[v]]
        assert [r['sha256'] for r in raw['source']['replicas']] == \
            [e['npz_sha256'] for e in inp['exports']]
        for r, e in zip(raw['source']['replicas'], inp['exports']):
            assert not Path(r['path']).is_absolute()
            assert (out / r['path']).resolve() == e['dir'].resolve()
            h5 = json.loads((e['dir'] / 'manifest.json').read_text())['artifacts_sha256'][
                'tfm_msre_matrices.h5']
            assert r['sha256'] != h5
        g = raw['source']['gate_records']
        assert len(g) == 1 and g[0]['id'] == GATE_ID
        assert g[0]['sha256'] == sha256(inp['gate'] / 'manifest.json')
        assert g[0]['sha256'] != sha256(inp['gate'] / 'analysis' / 'analysis.json')
        assert (out / g[0]['path']).resolve() == (inp['gate'] / 'manifest.json').resolve()
        dc = raw['operator']['delayed_columns']
        assert dc['id'] == ('p7a_c2' if v == 'S0' else f'p11_{v}')
        assert dc['mesh'] == 'C2' if 'mesh' in dc else True
        assert [k['sha256'] for k in dc['replicas']] == [e['npz_sha256'] for e in inp['dcs']]
        assert all((out / k['path']).resolve() == e['dir'].resolve()
                   for k, e in zip(dc['replicas'], inp['dcs']))
        # the primary and flow_off only; flow_off without its own columns (inherits)
        assert [x['id'] for x in raw['variants']] == ['flow_off']
        assert 'delayed_columns' not in raw['variants'][0]
        assert raw['variants'][0]['flow']['network'] == {'kind': 'stagnant'}
        for k in ('systematics', 'cross_mesh', 'claim_rule'):
            assert k not in raw['reporting']
        for k in ('statistics', 'pk', 'spatial', 'static_products', 'register'):
            assert raw['reporting'][k] is not None
        # the key-by-key check, recorded
        kc = rec['key_check']
        assert kc['pass'] is True and kc['unexpected'] == [] and kc['problems'] == []
        tops = sorted({next(a for a in DERIVE_ALLOWED if p == a or p.startswith(a + '.')
                            or p.startswith(a + '['))
                       for p in kc['differences']})
        assert set(tops) <= set(DERIVE_ALLOWED)
        for must in ('name', 'outputs.dir', 'variants', 'reporting.systematics',
                     'reporting.cross_mesh', 'reporting.claim_rule'):
            assert must in tops
        if v != 'S0':
            assert {'source.replicas', 'source.gate_records', 'operator.delayed_columns'} <= \
                set(tops)
        # the record binds the YAML
        assert rec['case']['sha256'] == sha256(y)
        d = cfg.load_tfm_case(y)
        assert rec['case']['case_sha256'] == d['sha256']
        assert rec['case']['physics_sha256'] == d['physics_sha256']
        assert rec['base_config']['sha256'] == sha256(world['base'])
        assert rec['variant'] == v and rec['card_id'] == CARD[v]
        assert (rec['deck_variant'] is None) == (v == 'S0')
        if v != 'S0':
            assert rec['deck_variant']['record']['sha256'] == sha256(world['records'][v])
            assert rec['deck_variant']['of_record'] is False
        assert [r['seed'] for r in rec['inputs']['replicas']] == SEEDS[v]


def test_derived_flow_off_inherits_the_new_columns(world):
    for v in ('S0', 'c2-sa'):
        d = cfg.load_tfm_case(world['derive_dirs'][v] / world['derived'][v]['case']['yaml'])
        r = d['resolved_config']
        fo = [x for x in r['variants'] if x['id'] == 'flow_off']
        assert len(r['variants']) == 1 and len(fo) == 1
        assert fo[0]['delayed_columns'] == r['operator']['delayed_columns']
        assert [k['sha256'] for k in fo[0]['delayed_columns']['replicas']] == \
            [e['npz_sha256'] for e in world['inputs'][v]['dcs']]


def test_derived_physics_differs_between_variants(world):
    ph = {v: world['derived'][v]['case']['physics_sha256'] for v in world['derived']}
    assert len(set(ph.values())) == len(ph)


# ---- salt_key_check on the resolved configs

def _resolved(world, v='c2-sa'):
    base = cfg.load_tfm_case(world['base'])['resolved_config']
    der = cfg.load_tfm_case(world['derive_dirs'][v] /
                            world['derived'][v]['case']['yaml'])['resolved_config']
    return base, der


def test_key_check_passes_the_derived_case(world):
    base, der = _resolved(world)
    kc = TM.salt_key_check(base, der)
    assert kc['pass'] is True
    assert kc['differences'] == world['derived']['c2-sa']['key_check']['differences']


def _set(d, path, value):
    keys = path.split('.')
    for k in keys[:-1]:
        d = d[int(k)] if isinstance(d, list) else d[k]
    last = keys[-1]
    if isinstance(d, list):
        d[int(last)] = value
    else:
        d[last] = value


CHANGED = [
    ('threads', 6),
    ('frequency.n_points', 62),
    ('frequency.max', 1.0e+3),
    ('verification.max_backward_error', 1.0e-11),
    ('verification.identity.k_rtol', 1.0e-11),
    ('operator.grouping', 'family'),
    ('operator.kernel_policy', 'exponential'),
    ('operator.flow.network.tau_core_s', 8.4),
    ('operator.flow.network.heads', 'plug_compartment'),
    ('modes.0.kind', 'source'),
    ('detectors.1.kind', 'births'),
    ('regions.0.id', 'kore'),
    ('reporting.pk.ifp', False),
    ('reporting.statistics.loo', False),
    ('reporting.static_products', False),
    ('reporting.register.require_registered', False),
    ('source.mesh', 'C1'),
    ('source.compare_h5', True),
    ('description', 'another case'),
]


@pytest.mark.parametrize('path,value', CHANGED, ids=[c[0] for c in CHANGED])
def test_key_check_refuses_any_other_changed_key(world, path, value):
    base, der = _resolved(world)
    der = copy.deepcopy(der)
    _set(der, path, value)
    kc = TM.salt_key_check(base, der)
    assert kc['pass'] is False
    assert kc['unexpected'] or kc['problems']


def test_key_check_outputs_only_dir(world):
    base, der = _resolved(world)
    der = copy.deepcopy(der)
    der['outputs']['format'] = 'h5'
    kc = TM.salt_key_check(base, der)
    assert kc['pass'] is False


def test_key_check_variants(world):
    base, der = _resolved(world)
    hp = [x for x in base['variants'] if x['id'] == 'heads_plug'][0]
    for variants in ([copy.deepcopy(hp)] + copy.deepcopy(der['variants']),   # a kept variant
                     [],                                                     # flow_off dropped
                     copy.deepcopy(der['variants']) * 2):
        d = copy.deepcopy(der)
        d['variants'] = variants
        assert TM.salt_key_check(base, d)['pass'] is False
    # flow_off with c2's own (P7a) columns instead of the new set
    d = copy.deepcopy(der)
    d['variants'][0]['delayed_columns'] = copy.deepcopy(base['operator']['delayed_columns'])
    kc = TM.salt_key_check(base, d)
    assert kc['pass'] is False and kc['problems']
    # flow_off changed in its network
    d = copy.deepcopy(der)
    d['variants'][0]['flow']['network'] = {'kind': 'msre', 'heads': 'mixed', 'tau_core_s': 9.4,
                                           'tau_circuit_s': 25.2, 'return_fraction': 1.0}
    assert TM.salt_key_check(base, d)['pass'] is False


@pytest.mark.parametrize('key', ['systematics', 'cross_mesh', 'claim_rule'])
def test_key_check_removed_reporting_keys_must_be_absent(world, key):
    base, der = _resolved(world)
    kept = copy.deepcopy(der)
    kept['reporting'][key] = copy.deepcopy(base['reporting'][key])      # kept as is
    assert TM.salt_key_check(base, kept)['pass'] is False
    mod = copy.deepcopy(der)
    mod['reporting'][key] = {'modified': True}                          # modified
    kc = TM.salt_key_check(base, mod)
    assert kc['pass'] is False and any(key in p for p in kc['problems'])


def test_key_check_gate_record_id_and_count(world):
    base, der = _resolved(world)
    d = copy.deepcopy(der)
    d['source']['gate_records'][0]['id'] = 'msre_gates_p11'
    assert TM.salt_key_check(base, d)['pass'] is False
    d = copy.deepcopy(der)
    d['source']['gate_records'] = d['source']['gate_records'] * 2
    assert TM.salt_key_check(base, d)['pass'] is False
    d = copy.deepcopy(der)
    d['operator']['delayed_columns']['mesh'] = 'C1'
    assert TM.salt_key_check(base, d)['pass'] is False
    d = copy.deepcopy(der)
    d['source']['replicas'] = d['source']['replicas'][:1]
    assert TM.salt_key_check(base, d)['pass'] is False


def test_key_check_pins_compare_by_sha256(world):
    base, der = _resolved(world)
    d = copy.deepcopy(der)        # moved volume record and register, same sha256: allowed
    d['operator']['flow']['volume_record']['path'] = '../somewhere/else/volumes'
    d['variants'][0]['flow']['volume_record']['path'] = '/another/copy/volumes'
    d['reporting']['register']['path'] = 'x/register.yaml'
    assert TM.salt_key_check(base, d)['pass'] is True
    for path in ('operator.flow.volume_record.sha256', 'reporting.register.sha256'):
        d = copy.deepcopy(der)
        _set(d, path, 'f' * 64)
        kc = TM.salt_key_check(base, d)
        assert kc['pass'] is False and kc['unexpected'] == [path]


# ================================================================== 2. derive refusals

def _refused(argv, out):
    """Exit 2 before anything is written: no output directory."""
    rc = TM.main(argv)
    assert rc == 2
    assert not Path(out).exists()
    return rc


def test_derive_refuses_record_mismatches(pins, tmp_path):
    w = pins
    out = tmp_path / 'o'
    # another variant's record
    _refused(derive_argv(w, 'c2-sa', out, **{'--deck-record': str(w['records']['c2-sp'])}), out)
    # S0 with a record
    _refused(derive_argv(w, 'S0', out, **{'--deck-record': str(w['records']['c2-sa'])}), out)
    # a variant without its record
    _refused(derive_argv(w, 'c2-sa', out, **{'--deck-record': None}), out)
    # a variant without its inputs
    for k in ('--exports', '--delayed-columns', '--gate-record'):
        _refused(derive_argv(w, 'c2-sa', out, **{k: None}), out)
    # an unpinned record (its sha256 is not the tool's pin)
    forged = tmp_path / 'forged.json'
    d = json.loads(w['records']['c2-sa'].read_text())
    d['definition'] = 'forged'
    write_json(forged, d)
    _refused(derive_argv(w, 'c2-sa', out, **{'--deck-record': str(forged)}), out)


def test_derive_refuses_exports_of_another_deck(pins, tmp_path):
    w = pins
    out = tmp_path / 'o'
    sp = [str(e['dir']) for e in w['inputs']['c2-sp']['exports']]
    s0 = [str(e['dir']) for e in w['inputs']['S0']['exports']]
    _refused(derive_argv(w, 'c2-sa', out, **{'--exports': sp}), out)          # Sp under Sa
    _refused(derive_argv(w, 'c2-sa', out, **{'--exports': s0}), out)          # c2 under Sa
    _refused(derive_argv(w, 'S0', out, **{'--exports': sp}), out)             # a variant as S0
    spdc = [str(e['dir']) for e in w['inputs']['c2-sp']['dcs']]
    _refused(derive_argv(w, 'c2-sa', out, **{'--delayed-columns': spdc}), out)
    _refused(derive_argv(w, 'c2-sa', out, **{'--gate-record': str(w['inputs']['c2-sp']['gate'])}),
             out)
    _refused(derive_argv(w, 'c2-sa', out, **{'--baseline': str(w['inputs']['c2-sp']['baseline'])}),
             out)
    _refused(derive_argv(w, 'c2-sa', out, **{'--baseline': str(w['inputs']['S0']['baseline'])}),
             out)
    _refused(derive_argv(w, 'S0', out, **{'--baseline': str(w['inputs']['c2-sa']['baseline'])}),
             out)


def test_derive_refuses_deck_files_of_another_deck(pins, tmp_path):
    """An export naming Sa's record but other deck files: refused, also with a
    gate record over exactly that export set."""
    w = pins
    exs = []
    for e in w['inputs']['c2-sa']['exports']:
        d = _copy_tree(e['dir'], tmp_path / 'ex' / e['dir'].name)
        if e['seed'] == 4:
            man = json.loads((d / 'manifest.json').read_text())
            man['deck_files_sha256'] = dict(man['deck_files_sha256'], **{'materials.xml': '0' * 64})
            write_json(d / 'manifest.json', man)
        exs.append({'dir': d, 'seed': e['seed'], 'manifest_sha256': sha256(d / 'manifest.json')})
    gate = write_gate(tmp_path / 'gate', 'c2-sa', exs, w['dv']['c2-sa'])
    out = tmp_path / 'o'
    _refused(derive_argv(w, 'c2-sa', out, **{'--exports': [str(e['dir']) for e in exs],
                                            '--gate-record': str(gate)}), out)


def test_derive_refuses_a_gate_record_of_another_deck(pins, tmp_path):
    """A gate record over exactly the given exports but naming another deck
    (Sp's record under Sa; a variant's under S0): refused by its identity."""
    w = pins
    inp = w['inputs']['c2-sa']
    g = write_gate(tmp_path / 'g_sp', 'c2-sa', inp['exports'], w['dv']['c2-sp'])
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o', **{'--gate-record': str(g)}), tmp_path / 'o')
    g = write_gate(tmp_path / 'g_c2', 'c2-sa', inp['exports'], None)
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o', **{'--gate-record': str(g)}), tmp_path / 'o')
    s0 = w['inputs']['S0']
    g = write_gate(tmp_path / 'g_s0', 'S0', s0['exports'], w['dv']['c2-sa'])
    _refused(derive_argv(w, 'S0', tmp_path / 'o', **{'--gate-record': str(g)}), tmp_path / 'o')


def test_derive_s0_refuses_variant_exports(pins, tmp_path):
    """S0 given a variant's exports and delayed columns, with a c2-labeled gate
    record over exactly those exports: refused (S0 is deck c2)."""
    w = pins
    sa = w['inputs']['c2-sa']
    g = write_gate(tmp_path / 'g', 'S0', sa['exports'], None)
    _refused(derive_argv(w, 'S0', tmp_path / 'o', **{
        '--exports': [str(e['dir']) for e in sa['exports']], '--gate-record': str(g)}),
        tmp_path / 'o')
    _refused(derive_argv(w, 'S0', tmp_path / 'o', **{
        '--delayed-columns': [str(e['dir']) for e in sa['dcs']]}), tmp_path / 'o')


def test_derive_refuses_repeated_seeds_before_writing(pins, tmp_path):
    """An export given twice, with a gate record listing it twice (so the
    replica-set comparison agrees): refused before any output is written."""
    w = pins
    inp = w['inputs']['c2-sa']
    exs = inp['exports'] + inp['exports'][:1]
    g = write_gate(tmp_path / 'g', 'c2-sa', exs, w['dv']['c2-sa'])
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o', **{
        '--exports': [str(e['dir']) for e in exs], '--gate-record': str(g)}), tmp_path / 'o')


def _copy_tree(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def test_derive_refuses_an_npz_differing_from_its_manifest(pins, tmp_path):
    w = pins
    out = tmp_path / 'o'
    ex = [_copy_tree(e['dir'], tmp_path / 'ex' / e['dir'].name)
          for e in w['inputs']['c2-sa']['exports']]
    gate = _copy_tree(w['inputs']['c2-sa']['gate'], tmp_path / 'gate')
    argv = derive_argv(w, 'c2-sa', out, **{'--exports': [str(x) for x in ex],
                                            '--gate-record': str(gate)})
    np.savez(ex[2] / TM.EIGEN_EXPORT_NPZ, x=np.array([0.0]))
    _refused(argv, out)
    # absent npz: accepted (the manifest's sha256 is what the case pins)
    (ex[2] / TM.EIGEN_EXPORT_NPZ).unlink()
    assert TM.main(argv) == 0
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    assert [r['npz_present'] for r in rec['inputs']['replicas']] == [True, True, False, True, True]
    raw = yaml.safe_load((out / rec['case']['yaml']).read_text())
    pinned = w['inputs']['c2-sa']['exports'][2]['npz_sha256']
    assert raw['source']['replicas'][2]['sha256'] == pinned


def test_derive_refuses_an_export_manifest(pins, tmp_path):
    """One export's manifest edited, with a gate record over exactly the
    edited set (so only the export check can refuse); the unedited copy set
    derives."""
    w = pins
    edits = [None, {'kind': TM.KIND_DC_EXPORT}, {'budget_name': 'pilot'}, {'budget': {}},
             {'budget': {'seed': True}}, {'artifacts_sha256': {}},
             {'artifacts_sha256': {TM.EIGEN_EXPORT_NPZ: 'ABC'}}]
    for n, edit in enumerate(edits):
        root = tmp_path / f'set{n}'
        exs = []
        for e in w['inputs']['c2-sa']['exports']:
            d = _copy_tree(e['dir'], root / 'ex' / e['dir'].name)
            if edit is not None and e['seed'] == 3:
                man = json.loads((d / 'manifest.json').read_text())
                man.update(edit)
                write_json(d / 'manifest.json', man)
            exs.append({'dir': d, 'seed': e['seed'],
                        'manifest_sha256': sha256(d / 'manifest.json')})
        gate = write_gate(root / 'gate', 'c2-sa', exs, w['dv']['c2-sa'])
        out = root / 'o'
        argv = derive_argv(w, 'c2-sa', out, **{'--exports': [str(e['dir']) for e in exs],
                                                '--gate-record': str(gate)})
        if edit is None:
            assert TM.main(argv) == 0
        else:
            _refused(argv, out)


def test_derive_refuses_gate_records(pins, tmp_path):
    w = pins
    out = tmp_path / 'o'
    inp = w['inputs']['c2-sa']
    # a gate record over other exports (four of the five given)
    _refused(derive_argv(w, 'c2-sa', out,
                         **{'--exports': [str(e['dir']) for e in inp['exports'][:4]]}), out)
    # R3 false (as Sc's five-replica record), R4 false (as Sc's 15), XB1 false on necluster
    for key in ('R3_beta', 'R4_lambda', 'R2_neutrality', 'R4_refinement', 'XB1_k_vs_I5'):
        g = tmp_path / f'gate_{key}'
        gs = {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True, 'R4_refinement': True,
              'XB1_k_vs_I5': True}
        gs[key] = False
        write_gate(g, 'c2-sa', inp['exports'], w['dv']['c2-sa'], summary=gs)
        _refused(derive_argv(w, 'c2-sa', out, **{'--gate-record': str(g)}), out)
    # XB1 is required on a necluster build only
    g = tmp_path / 'gate_p7b2'
    write_gate(g, 'c2-sa', inp['exports'], w['dv']['c2-sa'], build='p7b2',
               summary={'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True,
                        'R4_refinement': True, 'XB1_k_vs_I5': None})
    assert TM.main(derive_argv(w, 'c2-sa', tmp_path / 'ok_p7b2', **{'--gate-record': str(g)})) == 0
    # an edited analysis.json
    g = _copy_tree(inp['gate'], tmp_path / 'gate_edit')
    a = json.loads((g / 'analysis' / 'analysis.json').read_text())
    a['aggregates']['lambda_IFP_s']['values'][0] *= 1.01
    write_json(g / 'analysis' / 'analysis.json', a)
    _refused(derive_argv(w, 'c2-sa', out, **{'--gate-record': str(g)}), out)
    # another kind
    g = _copy_tree(inp['gate'], tmp_path / 'gate_kind')
    m = json.loads((g / 'manifest.json').read_text())
    m['kind'] = 'msre_gates_v2'
    write_json(g / 'manifest.json', m)
    _refused(derive_argv(w, 'c2-sa', out, **{'--gate-record': str(g)}), out)


def test_derive_refuses_baselines(pins, tmp_path):
    w = pins
    out = tmp_path / 'o'
    src = json.loads(w['inputs']['c2-sa']['baseline'].read_text())
    for edit in ({'pass': False}, {'variant': 'c2-sp'}, {'kind': TM.KIND_BASELINE},
                 {'deck_variant': {'record': {'sha256': '0' * 64}}}):
        p = tmp_path / f'bl{len(list(tmp_path.iterdir()))}.json'
        write_json(p, dict(src, **edit))
        _refused(derive_argv(w, 'c2-sa', out, **{'--baseline': str(p)}), out)
    s0 = json.loads(w['inputs']['S0']['baseline'].read_text())
    p = tmp_path / 'bl_s0.json'
    write_json(p, dict(s0, I5=dict(s0['I5'], **{'pass': False})))
    _refused(derive_argv(w, 'S0', out, **{'--baseline': str(p)}), out)


def test_derive_volume_record_and_register_copies(pins, tmp_path):
    w = pins
    base = yaml.safe_load(w['base'].read_text())
    vol = Path(base['operator']['flow']['volume_record']['path'])
    reg = Path(base['reporting']['register']['path'])
    good_vol = _copy_tree(vol, tmp_path / 'copy' / 'volumes')
    good_reg = tmp_path / 'copy' / 'register.yaml'
    shutil.copy(reg, good_reg)
    out = tmp_path / 'ok'
    assert TM.main(derive_argv(w, 'c2-sa', out, **{'--volume-record': str(good_vol),
                                                   '--register': str(good_reg)})) == 0
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    raw = yaml.safe_load((out / rec['case']['yaml']).read_text())
    assert (out / raw['operator']['flow']['volume_record']['path']).resolve() == good_vol.resolve()
    assert (out / raw['variants'][0]['flow']['volume_record']['path']).resolve() == \
        good_vol.resolve()
    assert (out / raw['reporting']['register']['path']).resolve() == good_reg.resolve()
    assert rec['key_check']['pass'] is True
    bad_vol = _copy_tree(vol, tmp_path / 'bad' / 'volumes')
    write_json(bad_vol / TM.VOLUME_JSON, {'another volume record': 2})
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o1', **{'--volume-record': str(bad_vol)}),
             tmp_path / 'o1')
    bad_reg = tmp_path / 'bad' / 'register.yaml'
    bad_reg.write_text('another: register\n')
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o2', **{'--register': str(bad_reg)}),
             tmp_path / 'o2')


def test_derive_refuses_repeated_seeds_and_used_dirs(pins, tmp_path):
    w = pins
    inp = w['inputs']['c2-sa']
    ex = [str(e['dir']) for e in inp['exports']]
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o', **{'--exports': ex + ex[:1]}), tmp_path / 'o')
    dc = [str(e['dir']) for e in inp['dcs']]
    _refused(derive_argv(w, 'c2-sa', tmp_path / 'o', **{'--delayed-columns': dc + dc[:1]}),
             tmp_path / 'o')
    used = tmp_path / 'used'
    used.mkdir()
    (used / 'x').write_text('x')
    assert TM.main(derive_argv(w, 'c2-sa', used)) == 2
    assert sorted(p.name for p in used.iterdir()) == ['x']
    react = tmp_path / 'reactors' / 'out'
    assert TM.main(derive_argv(w, 'c2-sa', react)) == 2
    assert not react.exists()


def test_derive_s0_explicit_inputs_must_be_the_base_pins(pins, tmp_path, capsys):
    """S0's inputs, given or not, are the base case's own pins (fix e08ba46):
    other c2 exports with a gate record over exactly them, other c2
    delayed-column kernels, or another c2 gate record over S0's own exports
    (a re-written manifest) are each refused, before anything is written."""
    w = pins
    s0 = w['inputs']['S0']
    other = [write_export(tmp_path / 'other' / f'seed{s}', s, TM.KIND_EIGEN_EXPORT,
                          TM.EIGEN_EXPORT_NPZ, None, f'other/{s}') for s in SEEDS['S0']]
    gate = write_gate(tmp_path / 'other_gate', 'S0', other, None)
    odc = [write_export(tmp_path / 'odc' / f'seed{s}', s, TM.KIND_DC_EXPORT, TM.DC_EXPORT_NPZ,
                        None, f'odc/{s}') for s in (801, 802)]
    regate = write_gate(tmp_path / 'regate', 'S0', s0['exports'], None,
                        summary={'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': True,
                                 'R4_refinement': True, 'XB1_k_vs_I5': True, 'R5_k': True})
    assert sha256(regate / 'manifest.json') != sha256(s0['gate'] / 'manifest.json')
    for what, over in (('--exports', {'--exports': [str(e['dir']) for e in other],
                                      '--gate-record': str(gate)}),
                       ('--delayed-columns', {'--delayed-columns': [str(e['dir']) for e in odc]}),
                       ('--gate-record', {'--gate-record': str(regate)})):
        out = tmp_path / f'o{what}'
        capsys.readouterr()
        _refused(derive_argv(w, 'S0', out, **over), out)
        assert f"S0: {what} do not pin the base case's sha256" in capsys.readouterr().err


def test_derive_s0_explicit_copies_of_the_base_pins(pins, tmp_path):
    """S0 with explicit copies of its own inputs (same sha256) derives the same
    physics as S0 from the base's paths."""
    w = pins
    s0 = w['inputs']['S0']
    ex = [_copy_tree(e['dir'], tmp_path / 'c' / 'exports' / e['dir'].name) for e in s0['exports']]
    dc = [_copy_tree(e['dir'], tmp_path / 'c' / 'dc' / e['dir'].name) for e in s0['dcs']]
    gate = _copy_tree(s0['gate'], tmp_path / 'c' / 'gate')
    out = tmp_path / 'o'
    assert TM.main(derive_argv(w, 'S0', out, **{
        '--exports': [str(x) for x in ex], '--delayed-columns': [str(x) for x in dc],
        '--gate-record': str(gate)})) == 0
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    assert rec['case']['physics_sha256'] == w['derived']['S0']['case']['physics_sha256']


def test_derive_key_check_failure_leaves_no_record(pins, tmp_path, monkeypatch):
    """A derived case failing the key-by-key check: exit 2, the YAML renamed
    .refused, no salt_case.json, no manifest."""
    w = pins
    real = TM.salt_key_check

    def strict(a, b):
        r = real(a, b)
        return dict(r, unexpected=['threads'], **{'pass': False})
    monkeypatch.setattr(TM, 'salt_key_check', strict)
    out = tmp_path / 'o'
    assert TM.main(derive_argv(w, 'c2-sa', out)) == 2
    names = sorted(p.name for p in out.iterdir())
    assert len(names) == 1 and names[0].endswith('.yaml.refused')


# ================================================================== 3. impact binding

def test_impact_exit_and_record(world):
    assert world['impact_exit'] == 0
    rec = world['impact']
    man = json.loads((world['impact_dir'] / 'manifest.json').read_text())
    assert man['files_sha256'] == {TM.SALT_IMPACT_JSON:
                                   sha256(world['impact_dir'] / TM.SALT_IMPACT_JSON)}
    assert man['controls_pass'] is True and rec['controls_pass'] is True
    assert man['triggers_fire'] == ['T4'] and man['triggers_unresolved'] == ['T3']
    assert set(rec['cases']) == {'S0', 'c2-sc', 'c2-sp', 'c2-sa'}
    for v, c in rec['cases'].items():
        assert c['case_sha256'] == world['derived'][v]['case']['case_sha256']
        assert c['run_npz_sha256'] == sha256(world['runs'][v] / 'tfm_kernel.npz')
        assert c['run_manifest_sha256'] == sha256(world['runs'][v] / 'manifest.json')
        assert c['seeds'] == SEEDS[v] and c['card_id'] == CARD[v]


LAST = {}


def _impact(world, name, **kw):
    out = fresh(world, name)
    rc = TM.main(impact_argv(world, out, **kw))
    rec = json.loads((out / TM.SALT_IMPACT_JSON).read_text()) if rc in (0, 1) else None
    if rc == 2:
        assert not out.exists() or not any(out.iterdir())
    LAST['out'] = out
    return rc, rec


def _cases(world, **swap):
    return [(swap.get(v, (world['derive_dirs'][v], world['runs'][v]))) for v in world['runs']]


def _edited_run(world, v, edit=None, man=None, arrays=None) -> Path:
    d = fresh(world, f'run_{v}_')
    z = load_npz(world['runs'][v] / 'tfm_kernel.npz') if arrays is None else arrays
    if edit:
        edit(z)
    rec = world['derived'][v]
    reps = [{'id': r['id'], 'npz_sha256': r['npz_sha256']} for r in rec['inputs']['replicas']]
    kw = dict(case_sha=rec['case']['case_sha256'], physics=rec['case']['physics_sha256'],
              replicas=reps)
    kw.update(man or {})
    return write_run(d, z, **kw)


def test_impact_binds_the_run_to_its_case(world):
    sa = world['derived']['c2-sa']
    reps = [{'id': r['id'], 'npz_sha256': r['npz_sha256']} for r in sa['inputs']['replicas']]
    bad = [
        # another case_sha256 (Sp's case)
        _edited_run(world, 'c2-sa', man={'case_sha': world['derived']['c2-sp']['case'][
            'case_sha256']}),
        # replicas of another npz sha256
        _edited_run(world, 'c2-sa', man={'replicas': [dict(r, npz_sha256='0' * 64) if i == 1
                                                      else r for i, r in enumerate(reps)]}),
        # the replicas in another order
        _edited_run(world, 'c2-sa', man={'replicas': reps[::-1]}),
        # one replica fewer
        _edited_run(world, 'c2-sa', man={'replicas': reps[:4]}),
    ]
    for rd in bad:
        rc, _ = _impact(world, 'bind', cases=_cases(world, **{'c2-sa': (
            world['derive_dirs']['c2-sa'], rd)}))
        assert rc == 2
    # an npz that differs from the run's manifest
    rd = _edited_run(world, 'c2-sa')
    np.savez(rd / 'tfm_kernel.npz', **load_npz(world['runs']['c2-sp'] / 'tfm_kernel.npz'))
    rc, _ = _impact(world, 'bind', cases=_cases(world, **{'c2-sa': (world['derive_dirs']['c2-sa'],
                                                                    rd)}))
    assert rc == 2
    # replica labels that do not follow the derived replicas
    def relabel(z):
        z['replica_labels'] = z['replica_labels'][::-1]
    rd = _edited_run(world, 'c2-sa', edit=relabel)
    rc, _ = _impact(world, 'bind', cases=_cases(world, **{'c2-sa': (world['derive_dirs']['c2-sa'],
                                                                    rd)}))
    assert rc == 2


def relocated_derive(world, v) -> Path:
    """copy_derive with the gate record and baseline copied where the copy's
    relative paths point."""
    dd = copy_derive(world, v)
    rec = json.loads((dd / TM.SALT_CASE_JSON).read_text())
    g_rel, b_rel = rec['inputs']['gate_record']['dir'], rec['inputs']['baseline']['path']
    src_dd = world['derive_dirs'][v]
    shutil.copytree((src_dd / g_rel).resolve(), (dd / g_rel).resolve())
    (dd / b_rel).resolve().parent.mkdir(parents=True, exist_ok=True)
    shutil.copy((src_dd / b_rel).resolve(), (dd / b_rel).resolve())
    return dd


def test_impact_overlap_must_be_s0(world):
    """An overlap whose derive record (re-hashed consistently) claims Sa with
    S0's case and physics: refused by the variant check alone."""
    dd = relocated_derive(world, 'S0')
    rc, _ = _impact(world, 'ovl', overlap=(dd, world['overlap']))
    assert rc == 0
    rec = json.loads((dd / TM.SALT_CASE_JSON).read_text())
    rec['variant'], rec['card_id'] = 'c2-sa', 'Sa'
    write_json(dd / TM.SALT_CASE_JSON, rec)
    man = json.loads((dd / 'manifest.json').read_text())
    man['files_sha256'][TM.SALT_CASE_JSON] = sha256(dd / TM.SALT_CASE_JSON)
    write_json(dd / 'manifest.json', man)
    rc, _ = _impact(world, 'ovl', overlap=(dd, world['overlap']))
    assert rc == 2


def test_impact_binds_the_derive_record(world):
    """A copy of Sa's derive record one level deeper, with its gate record and
    baseline copied where its relative paths now point: unedited, impact
    accepts it; an edited YAML, record, gate record or baseline: exit 2."""
    for what in (None, 'yaml', 'record', 'gate', 'gate_manifest', 'baseline', 'case_json',
                 'comment'):
        dd = relocated_derive(world, 'c2-sa')
        rec = json.loads((dd / TM.SALT_CASE_JSON).read_text())
        g_rel, b_rel = rec['inputs']['gate_record']['dir'], rec['inputs']['baseline']['path']
        if what == 'yaml':
            y = dd / rec['case']['yaml']
            y.write_text(y.read_text().replace('threads: 12', 'threads: 6'))
        elif what == 'record':         # salt_case.json edited, manifest not
            rec['card_id'] = 'Sx'
            write_json(dd / TM.SALT_CASE_JSON, rec)
        elif what == 'comment':        # same case_sha256, another YAML file (manifest updated)
            y = dd / rec['case']['yaml']
            y.write_text(y.read_text() + '# edited\n')
            assert cfg.load_tfm_case(y)['sha256'] == rec['case']['case_sha256']
            man = json.loads((dd / 'manifest.json').read_text())
            man['files_sha256'][y.name] = sha256(y)
            write_json(dd / 'manifest.json', man)
        elif what == 'gate_manifest':
            t = (dd / g_rel).resolve() / 'manifest.json'
            m = json.loads(t.read_text())
            m['note'] = 'edited'
            write_json(t, m)
        elif what == 'case_json':     # YAML and manifest edited together, record unchanged
            y = dd / rec['case']['yaml']
            y.write_text(y.read_text().replace('threads: 12', 'threads: 6'))
            man = json.loads((dd / 'manifest.json').read_text())
            man['files_sha256'][y.name] = sha256(y)
            write_json(dd / 'manifest.json', man)
        elif what == 'gate':
            t = (dd / g_rel).resolve() / 'analysis' / 'gates.json'
            a = json.loads(t.read_text())
            a['R7_reported']['importance_ratio_delayed_over_prompt']['C2']['values'][0] += 1
            write_json(t, a)
        elif what == 'baseline':
            t = (dd / b_rel).resolve()
            b = json.loads(t.read_text())
            b['k_combined'][0] += 1e-3
            write_json(t, b)
        rc, rec2 = _impact(world, f'bind_{what}', cases=_cases(world, **{'c2-sa': (
            dd, world['runs']['c2-sa'])}))
        if what is None:
            assert rc == 0
            assert rec2['readings']['c2-sa'] == world['impact']['readings']['c2-sa']
        else:
            assert rc == 2, what


def test_impact_refusals_of_the_case_set(world):
    s0 = (world['derive_dirs']['S0'], world['runs']['S0'])
    sa = (world['derive_dirs']['c2-sa'], world['runs']['c2-sa'])
    sp = (world['derive_dirs']['c2-sp'], world['runs']['c2-sp'])
    assert _impact(world, 'set', cases=[sa, sp])[0] == 2                 # no S0
    assert _impact(world, 'set', cases=[s0, sp])[0] == 2                 # no target (Sa)
    assert _impact(world, 'set', cases=[s0, sa, sa])[0] == 2             # Sa twice
    # the overlap of another variant, of other physics
    assert _impact(world, 'set', overlap=sa)[0] == 2
    ov = _edited_run(world, 'S0', man={'physics': 'e' * 64})
    assert _impact(world, 'set', overlap=(world['derive_dirs']['S0'], ov))[0] == 2
    # another frequency grid
    def grid(z):
        z['omega'] = z['omega'] * (1 + 1e-9)
    rd = _edited_run(world, 'c2-sp', edit=grid)
    assert _impact(world, 'set', cases=_cases(world, **{'c2-sp': (world['derive_dirs']['c2-sp'],
                                                                  rd)}))[0] == 2
    # a reference run of other replicas
    ref = fresh(world, 'ref_')
    z = reference_arrays(world)
    write_run(ref, z, case_sha=world['base_case_sha256'], physics=world['base_physics_sha256'],
              replicas=[{'id': 'seed1', 'npz_sha256': '1' * 64}] * 5)
    assert _impact(world, 'set', reference=ref)[0] == 2
    # a used output directory
    out = fresh(world, 'used_')
    out.mkdir()
    (out / 'x').write_text('x')
    assert TM.main(impact_argv(world, out)) == 2
    assert sorted(p.name for p in out.iterdir()) == ['x']


def test_impact_target_option(world):
    rc, rec = _impact(world, 'target', extra=('--target', 'c2-sp'))
    assert rc == 0
    t = rec['triggers']
    assert t['target'] == 'c2-sp' and t['reference'] == 'S0'
    assert ('S0->Sp' in rec['differences']) and rec['differences']['S0->Sp']['total'] is True
    with pytest.raises(SystemExit) as e:
        TM.main(impact_argv(world, fresh(world, 't'), extra=('--target', 'S0')))
    assert e.value.code == 2


# ================================================================== 4. readings

def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / math.sqrt(x.size)


def paired(a_by_seed, b_by_seed):
    s = sorted(a_by_seed)
    d = np.array([b_by_seed[k] - a_by_seed[k] for k in s])
    return d.mean(), d.std(ddof=1) / math.sqrt(d.size)


def independent(a, b):
    ma, sa = mean_se(a)
    mb, sb = mean_se(b)
    return mb - ma, math.sqrt(sa ** 2 + sb ** 2)


def by_seed(v, fn):
    return {s: fn(v, s) for s in SEEDS[v]}


NPZ_READ = {
    'drho_circ_pcm': lambda v, s: noise(v, 'drho', s),
    'beta_op_static': lambda v, s: noise(v, 'bs', s),
    'beta_op_ratio': lambda v, s: (noise(v, 'bs', s) * noise(v, 'ratio', s)) / noise(v, 'bs', s),
    'beta_op_flow': lambda v, s: noise(v, 'bs', s) * noise(v, 'ratio', s),
    'loop_share': lambda v, s: noise(v, 'loop', s),
    'k_replica_mean': lambda v, s: noise(v, 'k', s),
    'k_p': lambda v, s: noise2(v, 'kp', s),
    'beta_IFP': lambda v, s: noise(v, 'beta', s),
    'lambda_IFP_s': lambda v, s: noise2(v, 'lam', s),
    'importance_ratio': lambda v, s: noise(v, 'imp', s),
}


@pytest.mark.parametrize('name', sorted(NPZ_READ))
def test_readings_replica_means(world, name):
    for v in world['runs']:
        r = world['impact']['readings'][v][name]
        vals = [NPZ_READ[name](v, s) for s in SEEDS[v]]
        m, se = mean_se(vals)
        assert r['n'] == len(SEEDS[v])
        assert r['mean'] == pytest.approx(m, rel=1e-13, abs=0)
        assert r['sd'] == pytest.approx(np.std(vals, ddof=1), rel=1e-9)
        assert r['se'] == pytest.approx(se, rel=1e-9)


def test_reading_loop_share_is_out_of_model_share(world):
    r = world['impact']['readings']['S0']['loop_share']
    assert r['mean'] == pytest.approx(P['S0']['loop'] + AMP['loop'] * np.mean(
        [EPS[s] for s in SEEDS['S0']]), rel=1e-13)
    assert abs(r['mean'] - 0.25) > 0.1          # not flow_no_column_share


def test_reading_family_fractions_per_replica(world):
    for v in world['runs']:
        fam = world['impact']['readings'][v]['family_fractions']
        assert len(fam) == 6
        for i in range(6):
            vals = [FAM[i] + 0.002 * P[v]['amp'] * EPS[s] * (i - 2.5) for s in SEEDS[v]]
            assert fam[i]['mean'] == pytest.approx(np.mean(vals), rel=1e-12)
            assert fam[i]['se'] == pytest.approx(mean_se(vals)[1], rel=1e-9)


def test_reading_family_fractions_fallback_divides_per_replica(world, tmp_path):
    """A gate record without ifp_family_fractions: beta_IFP_by_family /
    beta_IFP per replica, then the mean (not the ratio of the means)."""
    v = 'S0'
    ex = world['inputs'][v]['exports']
    g = write_gate(tmp_path / 'g', v, ex, None, fractions=False)
    case = {'variant': v, 'arrays': load_npz(world['runs'][v] / 'tfm_kernel.npz'),
            'seeds': SEEDS[v],
            'analysis': json.loads((g / 'analysis' / 'analysis.json').read_text()),
            'gates': json.loads((g / 'analysis' / 'gates.json').read_text()),
            'baseline': json.loads(world['inputs'][v]['baseline'].read_text())}
    fam = TM.salt_readings(case)['family_fractions']
    reps = gate_values(v, SEEDS[v])
    for i in range(6):
        per = [r['beta_IFP_by_family'][i] / r['beta_IFP'] for r in reps]
        rom = np.mean([r['beta_IFP_by_family'][i] for r in reps]) / np.mean(
            [r['beta_IFP'] for r in reps])
        assert fam[i]['mean'] == pytest.approx(np.mean(per), rel=1e-13)
        assert abs(np.mean(per) - rom) > 1e-6 * abs(rom)     # the two definitions differ here


def test_readings_refuse_aggregates_out_of_replica_order(world, tmp_path):
    """The gate record's aggregates must follow its replicas (the seeds label
    the aggregate values)."""
    v = 'c2-sa'
    g = write_gate(tmp_path / 'g', v, world['inputs'][v]['exports'], world['dv'][v])
    ana = json.loads((g / 'analysis' / 'analysis.json').read_text())
    case = {'variant': v, 'arrays': load_npz(world['runs'][v] / 'tfm_kernel.npz'),
            'seeds': SEEDS[v], 'analysis': ana,
            'gates': json.loads((g / 'analysis' / 'gates.json').read_text()),
            'baseline': json.loads(world['inputs'][v]['baseline'].read_text())}
    TM.salt_readings(case)
    bad = copy.deepcopy(case)
    bad['analysis']['aggregates']['k_combined']['values'] = \
        bad['analysis']['aggregates']['k_combined']['values'][::-1]
    with pytest.raises(ValueError, match='do not follow its replicas'):
        TM.salt_readings(bad)
    bad = copy.deepcopy(case)
    bad['analysis']['replicas'][1]['seed'] = bad['analysis']['replicas'][0]['seed']
    with pytest.raises(ValueError, match='do not follow its replicas'):
        TM.salt_readings(bad)


def test_reading_baselines(world):
    for v in world['runs']:
        r = world['impact']['readings'][v]
        b = P[v]['bl']
        assert r['k_baseline'] == {'value': b['k'], 'sd': b['ksd'], 'source': r['k_baseline'][
            'source']}
        assert (r['beta_IFP_baseline']['value'], r['beta_IFP_baseline']['sd']) == (b['beta'],
                                                                                  b['bsd'])
        assert (r['lambda_IFP_s_baseline']['value'], r['lambda_IFP_s_baseline']['sd']) == \
            (b['lam'], b['lsd'])
        assert (r['leakage']['value'], r['leakage']['sd']) == (b['leak'], b['leaksd'])


# ---- differences: paired and independent

def test_paired_differences_sa_against_s0(world):
    d = world['impact']['differences']['S0->Sa']['differences']
    for name in ('drho_circ_pcm', 'beta_op_static', 'beta_op_ratio', 'loop_share'):
        D, sig = paired(by_seed('S0', NPZ_READ[name]), by_seed('c2-sa', NPZ_READ[name]))
        assert d[name]['pairing'] == 'paired' and d[name]['n'] == 5
        assert d[name]['D'] == pytest.approx(D, rel=1e-9)
        assert d[name]['sigma_D'] == pytest.approx(sig, rel=1e-9)


def test_gate_readings_pair_by_seed_not_position(world):
    """S0's gate record lists its replicas as seeds 3, 1, 5, 2, 4; Sa's in seed
    order. The paired difference aligns by seed."""
    d = world['impact']['differences']['S0->Sa']['differences']
    for name in ('k_replica_mean', 'k_p', 'beta_IFP', 'lambda_IFP_s', 'importance_ratio'):
        D, sig = paired(by_seed('S0', NPZ_READ[name]), by_seed('c2-sa', NPZ_READ[name]))
        assert d[name]['pairing'] == 'paired'
        assert d[name]['D'] == pytest.approx(D, rel=1e-9)
        assert d[name]['sigma_D'] == pytest.approx(sig, rel=1e-9)
        # by position the sd would differ
        a = [NPZ_READ[name]('S0', s) for s in GATE_ORDER['S0']]
        b = [NPZ_READ[name]('c2-sa', s) for s in SEEDS['c2-sa']]
        pos = np.std(np.subtract(b, a), ddof=1) / math.sqrt(5)
        assert abs(pos - sig) > 0.1 * sig
    fam = d['family_fractions']
    for i in range(6):
        D, sig = paired({s: FAM[i] + 0.002 * EPS[s] * (i - 2.5) for s in SEEDS['S0']},
                        {s: FAM[i] + 0.002 * 1.5 * EPS[s] * (i - 2.5) for s in SEEDS['c2-sa']})
        assert fam[i]['D'] == pytest.approx(D, rel=1e-9, abs=1e-18)
        assert fam[i]['sigma_D'] == pytest.approx(sig, rel=1e-9, abs=1e-18)


def test_independent_differences_when_seed_sets_differ(world):
    """Sc has seeds 1-7, S0 and Sp 1-5: independent, sigma_D = sqrt(se_1^2 + se_2^2)."""
    diffs = world['impact']['differences']
    for key, a, b in (('S0->Sc', 'S0', 'c2-sc'), ('Sc->Sp', 'c2-sc', 'c2-sp')):
        d = diffs[key]['differences']
        for name in ('drho_circ_pcm', 'beta_op_ratio', 'lambda_IFP_s', 'k_replica_mean'):
            D, sig = independent([NPZ_READ[name](a, s) for s in SEEDS[a]],
                                 [NPZ_READ[name](b, s) for s in SEEDS[b]])
            assert d[name]['pairing'] == 'independent'
            assert d[name]['n'] == [len(SEEDS[a]), len(SEEDS[b])]
            assert d[name]['D'] == pytest.approx(D, rel=1e-9)
            assert d[name]['sigma_D'] == pytest.approx(sig, rel=1e-9)
            _, sa = mean_se([NPZ_READ[name](a, s) for s in SEEDS[a]])
            _, sb = mean_se([NPZ_READ[name](b, s) for s in SEEDS[b]])
            assert abs((sa + sb) - sig) > 0.05 * sig          # not the linear sum


def test_baseline_differences_use_single_run_sd(world):
    d = world['impact']['differences']['S0->Sa']['differences']
    a, b = P['S0']['bl'], P['c2-sa']['bl']
    for name, key, sd in (('k_baseline', 'k', 'ksd'), ('beta_IFP_baseline', 'beta', 'bsd'),
                          ('lambda_IFP_s_baseline', 'lam', 'lsd'), ('leakage', 'leak', 'leaksd')):
        assert d[name]['pairing'] == 'independent'
        assert d[name]['D'] == pytest.approx(b[key] - a[key], rel=1e-12)
        assert d[name]['sigma_D'] == pytest.approx(math.hypot(a[sd], b[sd]), rel=1e-12)


def test_path_steps(world):
    diffs = world['impact']['differences']
    assert set(diffs) == {'S0->Sc', 'Sc->Sp', 'Sp->Sa', 'S0->Sa'}
    assert [diffs[k]['total'] for k in ('S0->Sc', 'Sc->Sp', 'Sp->Sa', 'S0->Sa')] == \
        [False, False, False, True]
    assert (diffs['Sp->Sa']['from'], diffs['Sp->Sa']['to']) == ('c2-sp', 'c2-sa')
    D, sig = paired(by_seed('c2-sp', NPZ_READ['drho_circ_pcm']),
                    by_seed('c2-sa', NPZ_READ['drho_circ_pcm']))
    assert diffs['Sp->Sa']['differences']['drho_circ_pcm']['D'] == pytest.approx(D, rel=1e-9)
    assert 'kernel_vs_S0' not in diffs['Sp->Sa']['differences']


# ---- triggers

def test_triggers_on_sa_against_s0(world):
    t = world['impact']['triggers']
    assert t['target'] == 'c2-sa' and t['reference'] == 'S0'
    it = t['items']
    # T1: D about -4.28 pcm; 4.28/216.09 = 0.0198 < 0.02 (with 212 it would be 0.0202)
    D, sig = paired(by_seed('S0', NPZ_READ['drho_circ_pcm']),
                    by_seed('c2-sa', NPZ_READ['drho_circ_pcm']))
    assert it['T1']['D'] == pytest.approx(D, rel=1e-9)
    assert it['T1']['relative'] == pytest.approx(abs(D) / T1_SCALE, rel=1e-9)
    assert 0.0195 < abs(D) / T1_SCALE < 0.0199 and abs(D) / 212.0 > 0.0201
    assert it['T1']['outcome'] == 'does not fire' and it['T1']['beyond_3_sigma'] is True
    # T2: D about +0.006, absolute against 0.007 (relative to 0.6895 it would be 0.0087)
    D, sig = paired(by_seed('S0', NPZ_READ['beta_op_ratio']),
                    by_seed('c2-sa', NPZ_READ['beta_op_ratio']))
    assert it['T2']['D'] == pytest.approx(D, rel=1e-9) and 0.0059 < D < 0.0061
    assert it['T2']['relative'] == pytest.approx(abs(D), rel=1e-9)
    assert it['T2']['outcome'] == 'does not fire' and it['T2']['relative_exceeded'] is False
    # T3: D about 2e-4 (0.029 of 0.006865 > 0.02), |D| <= 3 sigma_D: unresolved
    D, sig = paired(by_seed('S0', NPZ_READ['beta_op_static']),
                    by_seed('c2-sa', NPZ_READ['beta_op_static']))
    assert it['T3']['D'] == pytest.approx(D, rel=1e-9)
    assert it['T3']['sigma_D'] == pytest.approx(sig, rel=1e-9)
    assert abs(D) / T3_SCALE > 1.2 * T3_LIMIT and abs(D) < 0.6 * 3 * sig
    assert it['T3']['outcome'] == 'unresolved' and it['T3']['fires'] is False
    # T4: Lambda_IFP of the gate records, D about -4.65e-5 s (0.1445), z > 100: fires
    D, sig = paired(by_seed('S0', NPZ_READ['lambda_IFP_s']),
                    by_seed('c2-sa', NPZ_READ['lambda_IFP_s']))
    assert it['T4']['D'] == pytest.approx(D, rel=1e-9)
    assert it['T4']['sigma_D'] == pytest.approx(sig, rel=1e-9)
    assert it['T4']['relative'] == pytest.approx(abs(D) / T4_SCALE, rel=1e-9)
    assert it['T4']['outcome'] == 'fires' and abs(D) > 100 * sig
    assert t['fires'] == ['T4'] and t['unresolved'] == ['T3'] and t['any_fires'] is True
    for k in ('T1', 'T2', 'T3', 'T4'):
        assert it[k]['pairing'] == 'paired'
        assert it[k]['fires'] == (it[k]['outcome'] == 'fires')


def test_trigger_rule_boundaries():
    # strict: |D|/scale == limit does not exceed; |D| == 3 sigma is not beyond
    r = TM.salt_trigger({'D': 0.75, 'sigma_D': 0.25}, 1.0, 0.007)
    assert r['outcome'] == 'unresolved' and r['beyond_3_sigma'] is False
    r = TM.salt_trigger({'D': 0.5, 'sigma_D': 0.25}, 1.0, 0.5)
    assert r['outcome'] == 'does not fire' and r['relative_exceeded'] is False
    r = TM.salt_trigger({'D': -0.75, 'sigma_D': 0.125}, 1.0, 0.5)
    assert r['outcome'] == 'fires' and r['z'] == 6.0
    r = TM.salt_trigger({'D': 0.75, 'sigma_D': None}, 1.0, 0.5)
    assert r['outcome'] == 'unresolved' and r['z'] is None
    r = TM.salt_trigger({'D': 0.25, 'sigma_D': 0.0001}, 1.0, 0.5)
    assert r['outcome'] == 'does not fire' and r['beyond_3_sigma'] is True


def test_trigger_constants_by_outcome():
    """The four rules, each just below and just above its limit (sigma tiny)."""
    rules = {'T1': (T1_SCALE, T1_LIMIT), 'T2': (1.0, T2_LIMIT), 'T3': (T3_SCALE, T3_LIMIT),
             'T4': (T4_SCALE, T4_LIMIT)}
    readings = {'T1': 'drho_circ_pcm', 'T2': 'beta_op_ratio', 'T3': 'beta_op_static',
                'T4': 'lambda_IFP_s'}
    for tid, (scale, limit) in rules.items():
        for f, want in ((0.99, 'does not fire'), (1.01, 'fires')):
            D = f * scale * limit
            a = {'mean': 1.0, 'se': 1e-6 * D, 'values': [1.0, 1.0], 'seeds': [1, 2], 'n': 2}
            b = {'mean': 1.0 + D, 'se': 1e-6 * D, 'values': [1.0 + D, 1.0 + D * 1.000001],
                 'seeds': [1, 3], 'n': 2}
            d = TM.salt_difference(a, b)
            t = TM.SALT_TRIGGERS[tid]
            assert t['reading'] == readings[tid]
            assert (t['scale'], t['limit']) == (scale, limit), tid
            assert TM.salt_trigger(d, t['scale'], t['limit'])['outcome'] == want, (tid, f)


def test_salt_difference_rules():
    a = {'mean': 2.0, 'sd': 1.0, 'se': 0.5, 'n': 4, 'values': [1.0, 2.0, 3.0, 2.0],
         'seeds': [1, 2, 3, 4]}
    b = {'mean': 3.5, 'sd': 1.0, 'se': 0.5, 'n': 4, 'values': [4.0, 3.0, 2.5, 4.5],
         'seeds': [4, 1, 2, 3]}
    d = TM.salt_difference(a, b)
    # by seed: b - a = (3.0-1.0, 2.5-2.0, 4.5-3.0, 4.0-2.0) = (2, 0.5, 1.5, 2)
    diffs = np.array([2.0, 0.5, 1.5, 2.0])
    assert d['pairing'] == 'paired' and d['n'] == 4
    assert d['D'] == pytest.approx(diffs.mean(), rel=1e-15)
    assert d['sigma_D'] == pytest.approx(diffs.std(ddof=1) / 2.0, rel=1e-14)
    c = dict(b, seeds=[1, 2, 3, 5])
    d = TM.salt_difference(a, c)
    assert d['pairing'] == 'independent' and d['sigma_D'] == pytest.approx(math.hypot(0.5, 0.5))
    assert d['D'] == pytest.approx(1.5)
    # a subset of seeds does not pair (no truncation)
    e = {'mean': 2.0, 'sd': 1.0, 'se': 0.4, 'n': 6, 'values': [1.0, 2.0, 3.0, 2.0, 5.0, 1.0],
         'seeds': [1, 2, 3, 4, 5, 6]}
    d = TM.salt_difference(a, e)
    assert d['pairing'] == 'independent' and d['sigma_D'] == pytest.approx(math.hypot(0.5, 0.4))
    s1, s2 = {'value': 1.0, 'sd': 0.3}, {'value': 1.5, 'sd': 0.4}
    d = TM.salt_difference(s1, s2)
    assert d['D'] == 0.5 and d['sigma_D'] == pytest.approx(0.5)


# ---- kernel ratios

def _kernel_rows(v, flowing):
    """|K| ratio and phase difference, variant over S0, at the four indices;
    paired se from per-seed ratios, else first order from each side."""
    kv = kernel(v, SEEDS[v], static=not flowing)[:, :, DI, MI]
    k0 = kernel('S0', SEEDS['S0'], static=not flowing)[:, :, DI, MI]
    rows = []
    for i in KERNEL_INDICES:
        r = kv[:, i].mean() / k0[:, i].mean()
        row = {'abs': abs(r), 'phase': np.angle(r)}
        if SEEDS[v] == SEEDS['S0']:
            q = kv[:, i] / k0[:, i]
            row['abs_se'] = np.abs(q).std(ddof=1) / math.sqrt(q.size)
            row['phase_se'] = np.angle(q).std(ddof=1) / math.sqrt(q.size)
        else:
            def side(x):
                m = x.mean()
                return (np.abs(x).std(ddof=1) / math.sqrt(x.size) / abs(m),
                        np.angle(x / m).std(ddof=1) / math.sqrt(x.size))
            ga, pa = side(kv[:, i])
            gb, pb = side(k0[:, i])
            row['abs_se'] = abs(r) * math.hypot(ga, gb)
            row['phase_se'] = math.hypot(pa, pb)
        rows.append(row)
    return rows


def test_kernel_ratios(world):
    for v in ('c2-sa', 'c2-sc', 'c2-sp'):
        kv = world['impact']['readings'][v]['kernel_vs_S0']
        assert (kv['detector'], kv['mode']) == ('production', 'nu')
        for flowing, key in ((True, 'flowing'), (False, 'static')):
            want = _kernel_rows(v, flowing)
            got = kv[key]
            assert [g['omega_index'] for g in got] == list(KERNEL_INDICES)
            assert [g['omega_rad_s'] for g in got] == pytest.approx([0.1, 1.0, 10.0, 100.0],
                                                                    rel=1e-12)
            p = P[v]
            for g, x, i in zip(got, want, KERNEL_INDICES):
                assert g['pairing'] == ('paired' if SEEDS[v] == SEEDS['S0'] else 'independent')
                assert g['abs_ratio'] == pytest.approx(x['abs'], rel=1e-12)
                assert g['phase_difference_rad'] == pytest.approx(x['phase'], rel=1e-9, abs=1e-15)
                assert g['abs_ratio_se'] == pytest.approx(x['abs_se'], rel=1e-6)
                assert g['phase_difference_se_rad'] == pytest.approx(x['phase_se'], rel=1e-6)
                assert x['abs_se'] > 1e-6 and x['phase_se'] > 1e-6
                # closed form: the seed factors' mean ratio and the variant's own slope
                a, b = (p['a'], p['b']) if flowing else (p['g'], p['h'])
                amp = np.mean([wfac(v, s) for s in SEEDS[v]]) / np.mean(
                    [wfac('S0', s) for s in SEEDS['S0']])
                assert g['abs_ratio'] == pytest.approx((1 + a * i) * abs(amp), rel=1e-12)
                assert g['phase_difference_rad'] == pytest.approx(b * i + np.angle(amp),
                                                                  rel=1e-9, abs=1e-15)


def test_kernel_static_is_flow_off_not_static_fuel(world):
    kv = world['impact']['readings']['c2-sa']['kernel_vs_S0']['static']
    p = P['c2-sa']
    amp = np.mean([wfac('c2-sa', s) for s in SEEDS['c2-sa']]) / np.mean(
        [wfac('S0', s) for s in SEEDS['S0']])
    for g, i in zip(kv, KERNEL_INDICES):
        assert g['phase_difference_rad'] == pytest.approx(p['h'] * i + np.angle(amp), rel=1e-9)
        assert abs(g['abs_ratio'] - 1.0) > 0.01           # static_fuel's ratio would be ~1


def test_s0_has_no_kernel_reading(world):
    assert 'kernel_vs_S0' not in world['impact']['readings']['S0']


# ================================================================== 5. controls

def test_controls_of_the_world(world):
    c = world['impact']['controls']
    c1 = c['C1']
    assert c1['pass'] is True
    for label in ('primary', 'flow_off'):
        assert c1[label]['K_rel_max'] == pytest.approx(5e-9, rel=1e-6)
        assert c1[label]['drho_abs_max_pcm'] == pytest.approx(5e-7, rel=1e-6)
        assert max(c1[label]['k_rel_max'].values()) == pytest.approx(5e-12, rel=1e-3)
    assert c1['backward_error_S0']['value'] == 4e-14 and c1['backward_error_S0']['pass'] is True
    assert c1['limits'] == {'K_rel': 1e-8, 'drho_pcm': 1e-6, 'k_rel': 1e-11}
    assert c1['reference']['run_npz_sha256'] == sha256(world['reference'] / 'tfm_kernel.npz')
    c2 = c['C2']
    assert c2['evaluated'] is True and c2['pass'] is True
    assert c2['limits'] == {'K_rel': 1e-9, 'drho_pcm': 1e-8, 'k_rel': 1e-12}
    for label in ('primary', 'flow_off'):
        assert c2[label]['K_rel_max'] == 0.0 and c2[label]['drho_abs_max_pcm'] == 0.0
    for v, x in c['C3'].items():
        assert x['pass'] is True, v
        assert x['F0']['limit'] == 1e-13 and x['F1']['limit'] == 1e-13
        assert x['backward_error']['limit'] == 1e-12
        assert x['F0']['value'] <= 2.3e-16          # flow_off: k_flow equals k_static
        assert x['backward_error']['value'] == 4e-14
        assert set(x['backward_error']['per_array']) == {
            'backward_error', 'backward_error' + FO, 'static_fuel_backward_error',
            'static_fuel_backward_error' + FO}
        assert set(x['F1']['per_label']) == {'flow_conservation_max_abs_defect',
                                             'flow_conservation_max_abs_defect' + FO}


def test_f0_is_flow_off_k_identity_as_ruled(world):
    """Owner 2026-11-22: F0 is k_flow = k_static of flow_off within 1e-13 (the
    primary's k_static is 1e-9 away here; flow_off's K is 1.5e-2 from its
    static twin, as on P8 C2, and F0 still passes)."""
    z = load_npz(world['runs']['c2-sa'] / 'tfm_kernel.npz')
    twin = (np.abs(z['K' + FO] - z['static_fuel_K' + FO]).max()
            / np.abs(z['static_fuel_K' + FO]).max())
    assert twin > 1e-2
    assert np.abs(z['flow_k_flow' + FO] / z['flow_k_static'] - 1).max() > 5e-10
    assert world['impact']['controls']['C3']['c2-sa']['F0']['pass'] is True

    for f, ok in ((1 + 2e-13, False), (1 + 5e-14, True)):
        def edit(z, f=f):
            z['flow_k_flow' + FO] = z['flow_k_static' + FO] * f
            z['flow_k_flow' + FO][2] = z['flow_k_static' + FO][2]
        rd = _edited_run(world, 'c2-sa', edit=edit)
        rc, rec = _impact(world, 'f0', cases=_cases(world, **{'c2-sa': (
            world['derive_dirs']['c2-sa'], rd)}))
        x = rec['controls']['C3']['c2-sa']['F0']
        assert x['pass'] is ok and rc == (0 if ok else 1)
        assert x['value'] == pytest.approx(abs(f - 1), rel=1e-2)
        assert len(x['per_replica']) == 5 and x['per_replica'][2] == 0.0


C3_EDITS = {
    'F1 flow_off': ('flow_conservation_max_abs_defect' + FO, 2e-13, 'F1'),
    'F1 primary': ('flow_conservation_max_abs_defect', 2e-13, 'F1'),
    'be primary': ('backward_error', 2e-12, 'backward_error'),
    'be flow_off': ('backward_error' + FO, 2e-12, 'backward_error'),
    'be static_fuel': ('static_fuel_backward_error', 2e-12, 'backward_error'),
    'be static_fuel flow_off': ('static_fuel_backward_error' + FO, 2e-12, 'backward_error'),
}


@pytest.mark.parametrize('case', sorted(C3_EDITS))
def test_c3_fails_on_any_label(world, case):
    key, value, item = C3_EDITS[case]

    def edit(z):
        a = z[key].copy()
        a.flat[3] = value
        z[key] = a
    rd = _edited_run(world, 'c2-sp', edit=edit)
    rc, rec = _impact(world, 'c3', cases=_cases(world, **{'c2-sp': (world['derive_dirs']['c2-sp'],
                                                                    rd)}))
    assert rc == 1 and rec['controls_pass'] is False
    x = rec['controls']['C3']['c2-sp']
    assert x['pass'] is False and x[item]['pass'] is False and x[item]['value'] == value
    assert all(y['pass'] for v, y in rec['controls']['C3'].items() if v != 'c2-sp')
    assert rec['triggers']['fires'] == ['T4']      # a trigger never depends on a control


def test_c3_backward_error_at_the_limit_passes(world):
    def edit(z):
        z['static_fuel_backward_error' + FO][0, 7] = 1e-12
    rd = _edited_run(world, 'c2-sp', edit=edit)
    rc, rec = _impact(world, 'c3lim', cases=_cases(world, **{'c2-sp': (
        world['derive_dirs']['c2-sp'], rd)}))
    assert rc == 0 and rec['controls']['C3']['c2-sp']['backward_error']['value'] == 1e-12


def _ref_with(world, edit) -> Path:
    z = reference_arrays(world)
    edit(z)
    return reference_run(world, fresh(world, 'ref_'), arrays=z)


def test_c1_k_denominator_per_entry(world):
    """A 2e-8 relative change of the entry of magnitude 1e-6 (detector 0,
    mode 1) fails C1; against the global max it would be 2e-14."""
    def edit(z):
        k = z['K'].copy()
        k[1, 5, 0, 1] = k[1, 5, 0, 1] / (1 + 5e-9) * (1 + 2e-8)
        z['K'] = k
    rc, rec = _impact(world, 'c1K', reference=_ref_with(world, edit))
    c1 = rec['controls']['C1']
    assert rc == 1 and c1['pass'] is False and c1['primary']['pass'] is False
    assert c1['primary']['K_rel_max'] == pytest.approx(2e-8, rel=1e-3)
    assert c1['flow_off']['pass'] is True


def test_c1_drho_absolute_and_k_relative(world):
    def drho(z):
        z['flow_drho_circ_pcm' + FO] = z['flow_drho_circ_pcm' + FO] + 1.5e-6
    rc, rec = _impact(world, 'c1d', reference=_ref_with(world, drho))
    c1 = rec['controls']['C1']
    assert rc == 1 and c1['flow_off']['pass'] is False and c1['primary']['pass'] is True
    assert c1['flow_off']['drho_abs_max_pcm'] == pytest.approx(2e-6, rel=1e-6)

    def drho_p(z):
        z['flow_drho_circ_pcm'] = z['flow_drho_circ_pcm'] + 1.5e-6     # 2e-6 pcm on 216
    rc, rec = _impact(world, 'c1d', reference=_ref_with(world, drho_p))
    assert rc == 1 and rec['controls']['C1']['primary']['pass'] is False

    def kflow(z):
        z['flow_k_static'] = z['flow_k_static'] * (1 + 2e-11)
    rc, rec = _impact(world, 'c1k', reference=_ref_with(world, kflow))
    c1 = rec['controls']['C1']
    assert rc == 1 and c1['primary']['pass'] is False
    assert c1['primary']['k_rel_max']['flow_k_static'] == pytest.approx(2.5e-11, rel=1e-3)


def test_c1_aligns_replicas_by_npz_sha256(world):
    """The reference lists its replicas in reverse order (as its manifest
    says); positional alignment would compare different seeds."""
    c1 = world['impact']['controls']['C1']
    assert c1['primary']['K_rel_per_replica'] == pytest.approx([5e-9] * 5, rel=1e-6)
    # a reference that claims seed order but keeps the reversed arrays fails
    shas = [e['npz_sha256'] for e in world['inputs']['S0']['exports']]
    ref = fresh(world, 'ref_')
    write_run(ref, reference_arrays(world), case_sha=world['base_case_sha256'],
              physics=world['base_physics_sha256'],
              replicas=[{'id': f'seed{s}', 'npz_sha256': h} for s, h in zip(SEEDS['S0'], shas)])
    rc, rec = _impact(world, 'c1o', reference=ref)
    assert rc == 1 and rec['controls']['C1']['pass'] is False


def test_c1_backward_error_of_s0(world):
    def edit(z):
        z['backward_error'][4, 60] = 1.5e-12
    rd = _edited_run(world, 'S0', edit=edit)
    ov = _edited_run(world, 'S0', edit=edit, man={'extra': OVERLAP_MANIFEST})   # its repeat
    rc, rec = _impact(world, 'c1be', cases=_cases(world, S0=(world['derive_dirs']['S0'], rd)),
                      overlap=(world['derive_dirs']['S0'], ov))
    c1 = rec['controls']['C1']
    assert rc == 1 and c1['backward_error_S0']['pass'] is False and c1['pass'] is False
    assert c1['primary']['pass'] is True and c1['flow_off']['pass'] is True


def test_c2_overlap_against_s0(world):
    """The overlap equals S0 (C2 zero) although the reference is 5e-9 away;
    an overlap 2e-9 from S0 in K, 2e-8 pcm in drho or 2e-12 in k fails C2."""
    for edit in (lambda z: z.__setitem__('K' + FO, z['K' + FO] * (1 + 2e-9)),
                 lambda z: z.__setitem__('flow_drho_circ_pcm', z['flow_drho_circ_pcm'] + 2e-8),
                 lambda z: z.__setitem__('flow_k_flow', z['flow_k_flow'] * (1 + 2e-12))):
        ov = _edited_run(world, 'S0', edit=edit)
        rc, rec = _impact(world, 'c2', overlap=(world['derive_dirs']['S0'], ov))
        assert rc == 1 and rec['controls']['C2']['pass'] is False
        assert rec['controls']['C1']['pass'] is True
    ov = _edited_run(world, 'S0', edit=lambda z: z.__setitem__('K', z['K'] * (1 + 5e-10)))
    rc, rec = _impact(world, 'c2', overlap=(world['derive_dirs']['S0'], ov))
    assert rc == 0 and rec['controls']['C2']['primary']['K_rel_max'] == pytest.approx(5e-10,
                                                                                      rel=1e-6)


def test_c2_not_evaluated_exits_1(world):
    rc, rec = _impact(world, 'noov', overlap=None)
    assert rc == 1 and rec['controls_pass'] is False
    assert rec['controls']['C2'] == {'evaluated': False, 'pass': None,
                                     'reading': 'not evaluated (no --overlap)'}
    assert rec['controls']['C1']['pass'] is True
    assert all(x['pass'] for x in rec['controls']['C3'].values())
    man = json.loads((LAST['out'] / 'manifest.json').read_text())
    assert man['controls_pass'] is False


def test_c1_reference_must_be_a_run_of_the_base_case(world, capsys):
    """TASK-20261124-03 M8 (owner OQ-13): C1 compares S0 with a run of S0's
    base case, the derive record's base_config.case_sha256. Refused (exit 2,
    nothing written): the S0 run itself as the reference (the card's test:
    its case is the derived case) and a run of the P8 case of record, which
    is not this world's base (P5M6). The world's reference (a run of the
    base) is accepted (test_impact_exit_and_record)."""
    base = world['derived']['S0']['base_config']['case_sha256']
    assert world['impact']['controls']['C1']['reference']['case_sha256'] == base
    for ref in (world['runs']['S0'],
                reference_run(world, fresh(world, 'ref_'), case_sha=P8_CASE_SHA256)):
        capsys.readouterr()
        rc, _ = _impact(world, 'c1ref', reference=ref)
        assert rc == 2
        err = capsys.readouterr().err
        assert '--reference-c2: case_sha256' in err and base in err, err



def test_c1_reference_refused_without_a_base_case(world):
    """M8 when S0's derive record names no base case: an S0 record without
    base_config.case_sha256 and a reference run without case_sha256 are refused
    (None is not a base case; verifier mutant V09 would compare them), while
    the same loaded cases with both sha256 in place are accepted."""
    cases = {}
    for v in world['runs']:
        cases[v] = TM._salt_load_case(world['derive_dirs'][v], world['runs'][v])
    ref = TM._salt_run_arrays(world['reference'])
    ov = TM._salt_load_case(world['derive_dirs']['S0'], world['overlap'])
    assert TM.salt_impact(cases, ref, ov, 'c2-sa')['controls']['C1']['pass'] is True
    s0 = copy.deepcopy(cases['S0'])
    del s0['record']['base_config']['case_sha256']
    ref2 = copy.deepcopy(ref)
    ref2['inputs']['case_sha256'] = None
    with pytest.raises(ValueError, match='--reference-c2: case_sha256 None is not the S0'):
        TM.salt_impact(dict(cases, S0=s0), ref2, ov, 'c2-sa')

def test_c2_overlap_must_not_be_the_s0_run(world, capsys):
    """TASK-20261124-03 M8: --overlap with S0's own run (the same run
    manifest) is refused (exit 2, nothing written; P5M7); a repeat with S0's
    arrays and another manifest is C2's overlap, and C2 records its platform
    and threads."""
    capsys.readouterr()
    rc, _ = _impact(world, 'ovs0', overlap=(world['derive_dirs']['S0'], world['runs']['S0']))
    assert rc == 2
    assert '--overlap is the S0 run itself' in capsys.readouterr().err
    c2 = world['impact']['controls']['C2']
    assert c2['platform'] == OVERLAP_MANIFEST['platform']
    assert c2['threads'] == {'required': 12}
    assert c2['overlap']['run_manifest_sha256'] == sha256(world['overlap'] / 'manifest.json')
    assert c2['overlap']['run_npz_sha256'] == sha256(world['runs']['S0'] / 'tfm_kernel.npz')


# ================================================================== 6. default paths

def test_base_case_of_record_unchanged():
    d = cfg.load_tfm_case(BASE)
    assert d['sha256'] == P8_CASE_SHA256
    assert TM.SALT_FLOW_BASE.resolve() == BASE.resolve()


def test_salt_subcommands_still_dispatch(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(TM, 'cmd_salt_record', lambda a: seen.append('record') or 0)
    monkeypatch.setattr(TM, 'cmd_salt_baseline', lambda a: seen.append('baseline') or 0)
    assert TM.main(['salt', 'baseline', '--run-dir', 'x', '--deck-record', 'y',
                    '--out-dir', str(tmp_path / 'b')]) == 0
    assert seen == ['baseline']
    with pytest.raises(SystemExit) as e:
        TM.main(['salt', 'evaluate', 'derive', '--help'])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        TM.main(['salt', 'evaluate', 'impact', '--variant', 'S0'])
    assert e.value.code == 2


def test_impact_help_states_exit_codes(capsys):
    with pytest.raises(SystemExit):
        TM.main(['salt', 'evaluate', 'impact', '--help'])
    out = ' '.join(capsys.readouterr().out.split())
    assert 'Exit 0 C1-C3 pass, 1 a control fails or is not evaluated' in out
    assert 'A trigger never sets the exit code' in out
    assert '(default c2-sa, owner Q59)' in out


# ================================================================== 7. Sc under the owner's ruling

RULING_ID = 'Sc R4 (2)'
R4_FAILED = {'R2_neutrality': True, 'R3_beta': True, 'R4_lambda': False, 'R4_refinement': True,
             'R5_k': None, 'R6_prompt_k': None, 'XB1_k_vs_I5': True}


def write_ruling(path: Path, gate_dir: Path, *, ruling='Finding, proceed with Sc: R4 recorded '
                 'as failed with the diagnostic', kind=None, rid=RULING_ID, gate_sha=None) -> Path:
    """A stand-in of the P11b final record (its sha256 is pinned for the
    test): the ruling 'Sc R4 (2)' naming the pooled gate record by its
    manifest sha256."""
    rec = {'kind': kind or TM.SALT_SC_RULING_KIND,
           'owner_rulings': [{'id': 'Sc R4 (1)', 'ruling': 'Diagnose first',
                              'diagnostic': '00runs/x/p11b-sc-r4-diag/'},
                             {'id': rid, 'ruling': ruling, 'original': 'an R2-R4 failure stops',
                              'declined': ['more replicas', 'exclude Sc']}],
           'stage2': {'c2-sc': {'pooled_15_gates': {
               'manifest_sha256': gate_sha or sha256(gate_dir / 'manifest.json'),
               'R4_lambda': {'pass': False, 'summary': 'z = 3.95'}},
               'caveat': 'every Sc reading carries the R4 failure'}}}
    write_json(path, rec)
    return path


def pin_ruling(mp, path: Path) -> None:
    mp.setattr(TM, 'SALT_SC_RULING_SHA256', sha256(path))


@pytest.fixture(scope='module')
def ruled(world):
    """Sc's derive on an R4-failed gate record with the ruling, its caveated
    run, and the impact record with that Sc in place of the passing one."""
    root = world['root'] / 'ruled'
    inp = world['inputs']['c2-sc']
    gate = write_gate(root / 'gate_r4', 'c2-sc', inp['exports'], world['dv']['c2-sc'],
                      summary=dict(R4_FAILED))
    rul = write_ruling(root / 'p11b_final_record.json', gate)
    out = root / 'derive'
    mp = pytest.MonkeyPatch()
    try:
        pin_records(mp, world['records'])
        pin_ruling(mp, rul)
        rc = TM.main(derive_argv(world, 'c2-sc', out, **{'--gate-record': str(gate),
                                                       '--owner-ruling': str(rul)}))
    finally:
        mp.undo()
    assert rc == 0
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    reps = [{'id': r['id'], 'npz_sha256': r['npz_sha256']} for r in rec['inputs']['replicas']]
    kw = dict(case_sha=rec['case']['case_sha256'], physics=rec['case']['physics_sha256'],
              replicas=reps)
    run = write_run(root / 'run', run_arrays('c2-sc', SEEDS['c2-sc']), extra={'caveated': True},
                    **kw)
    bare = write_run(root / 'run_bare', run_arrays('c2-sc', SEEDS['c2-sc']), **kw)
    cases = [(world['derive_dirs'][v], world['runs'][v]) if v != 'c2-sc' else (out, run)
             for v in world['runs']]
    io = root / 'impact'
    irc = TM.main(impact_argv(world, io, cases=cases))
    return {'gate': gate, 'ruling': rul, 'out': out, 'rec': rec, 'run': run, 'bare': bare,
            'cases': cases, 'impact_rc': irc,
            'impact': json.loads((io / TM.SALT_IMPACT_JSON).read_text())}


def test_sc_derives_only_with_the_ruling(ruled, pins, tmp_path):
    w = pins
    out = tmp_path / 'o'
    _refused(derive_argv(w, 'c2-sc', out, **{'--gate-record': str(ruled['gate'])}), out)


def test_sc_ruled_case_and_waiver(ruled):
    out, rec = ruled['out'], ruled['rec']
    man = json.loads((out / 'manifest.json').read_text())
    assert set(man['files_sha256']) == {rec['case']['yaml'], TM.SALT_CASE_JSON, 'gate_waiver.json'}
    assert all(sha256(out / n) == h for n, h in man['files_sha256'].items())
    raw = yaml.safe_load((out / rec['case']['yaml']).read_text())
    g = raw['source']['gate_records'][0]
    assert g['id'] == GATE_ID and g['sha256'] == sha256(ruled['gate'] / 'manifest.json')
    assert g['waiver'] == {'path': 'gate_waiver.json', 'sha256': sha256(out / 'gate_waiver.json')}
    wv = json.loads((out / 'gate_waiver.json').read_text())
    assert wv['kind'] == 'msre gate waiver' and wv['waives'] == ['R4_lambda']
    assert wv['gate_record_sha256'] == g['sha256'] and wv['variant'] == 'c2-sc'
    assert wv['ruling']['id'] == RULING_ID and wv['ruling']['record']['sha256'] == sha256(
        ruled['ruling'])
    assert wv['ruling']['original'] and wv['ruling']['declined']
    cav = rec['caveat']
    assert cav['failed_gates'] == ['R4_lambda'] and cav['waiver'] == g['waiver']
    assert cav['owner_ruling']['sha256'] == sha256(ruled['ruling'])
    assert cav['owner_ruling']['id'] == RULING_ID
    assert cav['diagnostic'] == '00runs/x/p11b-sc-r4-diag/'
    assert cav['text'] == 'every Sc reading carries the R4 failure'
    assert rec['key_check']['pass'] is True
    d = cfg.load_tfm_case(out / rec['case']['yaml'])
    rg = d['source']['gate_records'][0]
    assert rg['waiver']['waives'] == ['R4_lambda'] and rg['waiver']['sha256'] == g['waiver'][
        'sha256']


def test_unruled_variants_carry_no_caveat(world):
    for v in world['derived']:
        assert 'caveat' not in world['derived'][v]
        assert 'waiver' not in yaml.safe_load((world['derive_dirs'][v] / world['derived'][v][
            'case']['yaml']).read_text())['source']['gate_records'][0]
        assert not (world['derive_dirs'][v] / 'gate_waiver.json').exists()
        assert 'caveat' not in world['impact']['readings'][v]
    assert 'caveats' not in world['impact']
    assert 'target_caveated' not in world['impact']['triggers']
    assert all('caveated' not in x for x in world['impact']['differences'].values())


def test_sc_ruled_impact_carries_the_caveat(world, ruled):
    rec, imp = ruled['rec'], ruled['impact']
    assert ruled['impact_rc'] == 0
    assert imp['caveats'] == {'c2-sc': rec['caveat']}
    assert imp['readings']['c2-sc']['caveat'] == rec['caveat']
    assert all('caveat' not in imp['readings'][v] for v in imp['readings'] if v != 'c2-sc')
    d = imp['differences']
    assert d['S0->Sc']['caveated'] == ['c2-sc'] and d['Sc->Sp']['caveated'] == ['c2-sc']
    assert 'caveated' not in d['Sp->Sa'] and 'caveated' not in d['S0->Sa']
    for x in d.values():
        assert 'caveat' not in x['differences']
    assert 'target_caveated' not in imp['triggers']          # the target is Sa
    # the readings are the unruled Sc's (the waiver changes no number)
    for k in ('drho_circ_pcm', 'lambda_IFP_s', 'beta_op_ratio'):
        assert imp['readings']['c2-sc'][k] == world['impact']['readings']['c2-sc'][k]
    assert imp['triggers']['items'] == world['impact']['triggers']['items']
    out = fresh(world, 'tsc')
    assert TM.main(impact_argv(world, out, cases=ruled['cases'],
                               extra=('--target', 'c2-sc'))) == 0
    t = json.loads((out / TM.SALT_IMPACT_JSON).read_text())['triggers']
    assert t['target'] == 'c2-sc' and t['target_caveated'] == rec['caveat']


def test_sc_ruled_impact_needs_a_caveated_run(world, ruled):
    cases = [c if Path(c[0]) != ruled['out'] else (ruled['out'], ruled['bare'])
             for c in ruled['cases']]
    out = fresh(world, 'bare')
    assert TM.main(impact_argv(world, out, cases=cases)) == 2
    assert not out.exists()


def test_ruling_refusals(ruled, pins, tmp_path, monkeypatch):
    """Without the ruling, with it tampered (bytes changed: not the pin), for
    another variant, of another kind, without the ruling id or text, naming
    another gate record, on a gate record whose R4 passes, or with R3 failed
    too: exit 2, nothing written."""
    w = pins
    inp = w['inputs']['c2-sc']
    gate = ruled['gate']
    base = dict(**{'--gate-record': str(gate), '--owner-ruling': str(ruled['ruling'])})
    pin_ruling(monkeypatch, ruled['ruling'])
    ok = tmp_path / 'ok'
    assert TM.main(derive_argv(w, 'c2-sc', ok, **base)) == 0
    n = iter(range(100))

    def refused(v='c2-sc', **over):
        out = tmp_path / f'o{next(n)}'
        _refused(derive_argv(w, v, out, **dict(base, **over)), out)
    # tampered: one byte changed, the pin unchanged
    t = tmp_path / 'tampered.json'
    t.write_text(ruled['ruling'].read_text().replace('proceed with Sc', 'proceed with Sc '))
    refused(**{'--owner-ruling': str(t)})
    # another variant (Sa's own inputs; the ruling is for c2-sc only)
    refused(v='c2-sa', **{'--gate-record': str(w['inputs']['c2-sa']['gate'])})
    refused(v='S0', **{'--gate-record': None})
    # pinned but wrong in content
    for kw in (dict(kind='another record'), dict(rid='Sc R4 (1)'),
               dict(ruling='Exclude Sc'), dict(gate_sha='0' * 64)):
        r = write_ruling(tmp_path / f'rul{next(n)}.json', gate, **kw)
        pin_ruling(monkeypatch, r)
        refused(**{'--owner-ruling': str(r)})
    # the ruling names the gate record, but its R4 passes / R3 also fails
    for summ in (dict(R4_FAILED, R4_lambda=True), dict(R4_FAILED, R3_beta=False)):
        g = write_gate(tmp_path / f'g{next(n)}', 'c2-sc', inp['exports'], w['dv']['c2-sc'],
                       summary=summ)
        r = write_ruling(tmp_path / f'rul{next(n)}.json', g)
        pin_ruling(monkeypatch, r)
        refused(**{'--owner-ruling': str(r), '--gate-record': str(g)})


@pytest.mark.parametrize('site', ['owl', 'necluster'])
def test_sc_waiver_pin_is_the_written_file(ruled, pins, tmp_path, monkeypatch, site):
    w = pins
    pin_ruling(monkeypatch, ruled['ruling'])
    out = tmp_path / site
    assert TM.main(derive_argv(w, 'c2-sc', out, **{'--gate-record': str(ruled['gate']),
                                                   '--owner-ruling': str(ruled['ruling']),
                                                   '--site': site})) == 0
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    raw = yaml.safe_load((out / rec['case']['yaml']).read_text())
    assert raw['source']['gate_records'][0]['waiver']['sha256'] == sha256(out / 'gate_waiver.json')
    cfg.load_tfm_case(out / rec['case']['yaml'])



def test_ruling_is_for_sc_only(ruled, pins, tmp_path, monkeypatch):
    """A ruling naming an R4-failed gate record of Sa (pinned, well formed):
    refused, for it is Sc's ruling."""
    w = pins
    inp = w['inputs']['c2-sa']
    g = write_gate(tmp_path / 'g', 'c2-sa', inp['exports'], w['dv']['c2-sa'],
                   summary=dict(R4_FAILED))
    r = write_ruling(tmp_path / 'rul.json', g)
    pin_ruling(monkeypatch, r)
    out = tmp_path / 'o'
    _refused(derive_argv(w, 'c2-sa', out, **{'--gate-record': str(g), '--owner-ruling': str(r)}),
             out)


def test_s0_identity_beyond_the_pins(pins, tmp_path):
    """A base case whose pins are a variant's inputs: S0 derived from it (the
    pins agree) is refused by the deck identity."""
    w = pins
    base = write_base(tmp_path / 'b', w['inputs']['c2-sa'])
    out = tmp_path / 'o'
    _refused(derive_argv(w, 'S0', out, **{'--base-config': str(base)}), out)


def test_two_caveated_cases_take_no_caveat_difference(world, ruled):
    """With two caveated cases (Sp's caveat set in memory beside the ruled Sc)
    the path step between them lists both and differences no caveat."""
    loaded = {}
    for dd, rd in ruled['cases']:
        c = TM._salt_load_case(dd, rd)
        loaded[c['variant']] = c
    loaded['c2-sp']['caveat'] = {'text': 'stand-in caveat of Sp'}
    ref = TM._salt_run_arrays(world['reference'])
    ov = TM._salt_load_case(world['derive_dirs']['S0'], world['overlap'])
    body = TM.salt_impact(loaded, ref, ov, 'c2-sa')
    d = body['differences']
    assert d['Sc->Sp']['caveated'] == ['c2-sc', 'c2-sp'] and d['Sp->Sa']['caveated'] == ['c2-sp']
    assert set(body['caveats']) == {'c2-sc', 'c2-sp'}
    assert 'target_caveated' not in body['triggers']
    for x in d.values():
        assert 'caveat' not in x['differences']
    assert body['differences']['Sc->Sp']['differences']['drho_circ_pcm'] == \
        world['impact']['differences']['Sc->Sp']['differences']['drho_circ_pcm']

# ================================================================== 8. the src waiver

def _waiver_case(ruled, tmp: Path, edit_yaml=None, edit_waiver=None, raw_waiver=None) -> Path:
    """A copy of the ruled Sc case YAML and its waiver; the waiver edited (and
    re-pinned) or replaced by raw bytes, the YAML edited."""
    tmp.mkdir(parents=True)
    y = tmp / ruled['rec']['case']['yaml']
    shutil.copy(ruled['out'] / ruled['rec']['case']['yaml'], y)
    wf = tmp / 'gate_waiver.json'
    shutil.copy(ruled['out'] / 'gate_waiver.json', wf)
    raw = yaml.safe_load(y.read_text())
    if edit_waiver is not None or raw_waiver is not None:
        if raw_waiver is not None:
            wf.write_bytes(raw_waiver)
        else:
            obj = json.loads(wf.read_text())
            edit_waiver(obj)
            write_json(wf, obj)
        raw['source']['gate_records'][0]['waiver']['sha256'] = sha256(wf)
    if edit_yaml is not None:
        edit_yaml(raw, wf)
    y.write_text(yaml.safe_dump(raw, sort_keys=False))
    return y


BAD_WAIVERS = {
    'file missing': dict(edit_yaml=lambda r, wf: wf.unlink()),
    'sha256 differs': dict(edit_yaml=lambda r, wf: r['source']['gate_records'][0]['waiver'].update(
        sha256='0' * 64)),
    'not JSON': dict(raw_waiver=b'{not json'),
    'not an object': dict(raw_waiver=b'[1, 2]'),
    'another kind': dict(edit_waiver=lambda o: o.update(kind='msre gate pass')),
    'another gate record': dict(edit_waiver=lambda o: o.update(gate_record_sha256='1' * 64)),
    'waives R3': dict(edit_waiver=lambda o: o.update(waives=['R3_beta'])),
    'waives R4 and R3': dict(edit_waiver=lambda o: o.update(waives=['R4_lambda', 'R3_beta'])),
    'waives nothing': dict(edit_waiver=lambda o: o.pop('waives')),
    'schema: extra waiver key': dict(edit_yaml=lambda r, wf: r['source']['gate_records'][0][
        'waiver'].update(note='x')),
    'schema: waiver without sha256': dict(edit_yaml=lambda r, wf: r['source']['gate_records'][0][
        'waiver'].pop('sha256')),
    'schema: waiver on a replica': dict(edit_yaml=lambda r, wf: r['source']['replicas'][0].update(
        waiver=dict(r['source']['gate_records'][0]['waiver']))),
}


@pytest.mark.parametrize('name', list(BAD_WAIVERS))
def test_config_refuses_bad_waivers(ruled, tmp_path, name):
    y = _waiver_case(ruled, tmp_path / 'c', **BAD_WAIVERS[name])
    with pytest.raises(cfg.ConfigError):
        cfg.load_tfm_case(y)


def test_config_waiver_resolved_and_outside_physics(ruled, tmp_path):
    """The waiver resolves (path, sha256, the gate record's sha256, R4_lambda)
    and enters the case sha256 but not physics_sha256; without it the same
    case loads (the loader does not judge gates)."""
    y = _waiver_case(ruled, tmp_path / 'c')
    d = cfg.load_tfm_case(y)
    wv = d['source']['gate_records'][0]['waiver']
    assert wv['waives'] == ['R4_lambda'] and wv['sha256'] == sha256(tmp_path / 'c' /
                                                                    'gate_waiver.json')
    assert wv['gate_record_sha256'] == d['source']['gate_records'][0]['sha256']
    assert Path(wv['resolved_path']) == (tmp_path / 'c' / 'gate_waiver.json').resolve()
    y2 = _waiver_case(ruled, tmp_path / 'n', edit_yaml=lambda r, wf: r['source']['gate_records'][
        0].pop('waiver'))
    d2 = cfg.load_tfm_case(y2)
    assert 'waiver' not in d2['source']['gate_records'][0]
    assert d2['physics_sha256'] == d['physics_sha256']
    assert d2['sha256'] != d['sha256']


# ---- the reader and run_tfm on a synthetic msre_gates_v1 record

@pytest.fixture(scope='module')
def wx(tmp_path_factory):
    """Three synthetic TFM-MSRE exports and the tool's msre_gates_v1 record of
    them (test_tfm_flow_cases' construction), and a copy whose R4_lambda is
    false (and one with R3_beta false too), with a waiver file for it."""
    import test_tfm_flow_cases as FC
    tmp = tmp_path_factory.mktemp('p11c_waiver')
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        exps = [FC.P2.make_export(tmp, seed=s) for s in (901, 902, 903)]
        vr = FC.write_volume_record(tmp / 'volumes', exps[0])
        for e in exps:
            FC.pin_volume_record(e, vr)
        gate = FC.write_gate_record(tmp, exps, mp)
    xp = {'tmp': tmp, 'exps': exps, 'vr': vr, 'gate': gate, 'meshes': exps[0].meshes}
    out = {'FC': FC, 'xp': xp, 'tmp': tmp}
    for name, edit in (('r4', dict(R4_lambda=False)), ('r3r4', dict(R4_lambda=False,
                                                                   R3_beta=False))):
        d = tmp / f'gates_{name}'
        shutil.copytree(gate['path'], d)
        sha = P2T._edit_gate_record(d, man=lambda m, e=edit: m['gate_summary'].update(e))
        out[name] = {'path': d, 'sha256': sha}
    return out


def waiver_file(path: Path, gate_sha: str, waives=('R4_lambda',)) -> dict:
    write_json(path, {'kind': 'msre gate waiver', 'gate_record_sha256': gate_sha,
                      'waives': list(waives)})
    return {'path': str(path), 'resolved_path': str(path), 'sha256': sha256(path),
            'gate_record_sha256': gate_sha, 'waives': list(waives)}


def _refusals(path, sha, waiver=None):
    from msrnoise.tfm import validate as V
    from msrnoise.tfm import TFMDataError
    with pytest.raises(TFMDataError) as exc:
        V.load_gate_record(path, sha, waiver=waiver)
    return exc.value.record.refusals


def test_reader_waives_a_failed_r4_only_with_a_waiver(wx, tmp_path):
    from msrnoise.tfm import validate as V
    g = wx['r4']
    assert 'gate_record_pass' in _refusals(g['path'], g['sha256'])           # default: refuse
    wv = waiver_file(tmp_path / 'w.json', g['sha256'])
    gr = V.load_gate_record(g['path'], g['sha256'], waiver=wv)
    assert gr.record.refusals == [] and gr.waiver['waived'] == ['R4_lambda']
    chk = gr.record.checks['gate_record_waiver']
    assert chk['status'] == 'pass' and chk['values']['caveated'] is True
    assert gr.record.subject['caveated'] is True and gr.record.subject['waived'] == ['R4_lambda']
    assert gr.gate_summary['R4_lambda'] is False if hasattr(gr, 'gate_summary') else True
    # the default path: a passing record without a waiver has no waiver check
    p = wx['xp']['gate']
    gp = V.load_gate_record(p['path'], p['sha256'])
    assert gp.waiver is None and 'gate_record_waiver' not in gp.record.checks
    assert 'caveated' not in gp.record.subject


def test_reader_refuses_bad_waivers(wx, tmp_path):
    g, gp, g34 = wx['r4'], wx['xp']['gate'], wx['r3r4']
    # waives another gate, or R4 and R3
    for waives in (('R3_beta',), ('R4_lambda', 'R3_beta')):
        wv = waiver_file(tmp_path / f'w{len(waives)}.json', g['sha256'], waives)
        assert 'gate_record_waiver' in _refusals(g['path'], g['sha256'], wv)
    # names another gate record
    wv = waiver_file(tmp_path / 'wo.json', gp['sha256'])
    assert 'gate_record_waiver' in _refusals(g['path'], g['sha256'], wv)
    # the waiver file changed after the case was loaded
    wv = waiver_file(tmp_path / 'wc.json', g['sha256'])
    (tmp_path / 'wc.json').write_text((tmp_path / 'wc.json').read_text() + ' ')
    assert 'gate_record_waiver' in _refusals(g['path'], g['sha256'], wv)
    # R3 failed too: only R4 is waived
    wv = waiver_file(tmp_path / 'w34.json', g34['sha256'])
    assert 'gate_record_pass' in _refusals(g34['path'], g34['sha256'], wv)
    # a waiver on a passing R4
    wv = waiver_file(tmp_path / 'wp.json', gp['sha256'])
    assert 'gate_record_waiver' in _refusals(gp['path'], gp['sha256'], wv)
    # a waiver on a TFM-B gates_v2 record
    import test_tfm_c_p1 as TB
    path, _ = TB.write_gate_record(tmp_path / 'tb', 'TFM-B P3')
    tsha = sha256(path)
    wv = waiver_file(tmp_path / 'wt.json', tsha)
    assert 'gate_record_waiver' in _refusals(path, tsha, wv)


def _static_case(wx, gate, waiver=None, name='p11c_waiver'):
    FC = wx['FC']

    def edit(case):
        g = case['source']['gate_records'][0]
        g.update(path=str(gate['path']), sha256=gate['sha256'])
        if waiver is not None:
            g['waiver'] = waiver
    return FC.xcase(wx['xp'], name=name, edits=[edit])


@pytest.fixture(scope='module')
def wruns(wx):
    """run_tfm on the static case: the passing record (default), the R4-failed
    record with its waiver, and without it."""
    FC, tmp = wx['FC'], wx['tmp']
    wf = tmp / 'case_waiver.json'
    write_json(wf, {'kind': 'msre gate waiver', 'gate_record_sha256': wx['r4']['sha256'],
                    'waives': ['R4_lambda']})
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['default'] = FC._run_to(_static_case(wx, wx['xp']['gate']), tmp / 'run_default')
        out['waived'] = FC._run_to(_static_case(wx, wx['r4'], {'path': str(wf),
                                                              'sha256': sha256(wf)}),
                                   tmp / 'run_waived')
        out['refused'] = FC._run_to(_static_case(wx, wx['r4']), tmp / 'run_refused')
    out['waiver_file'] = wf
    return out


def test_run_tfm_waived_run_is_caveated(wruns):
    d, w, r = wruns['default'], wruns['waived'], wruns['refused']
    assert d['rc'] == 0 and w['rc'] == 0 and r['rc'] == 2
    assert not (r['out'] / 'manifest.json').exists()
    m = w['m']
    assert m['caveated'] is True
    wv = m['gate_record_waivers']
    assert len(wv) == 1 and wv[0]['gate_record_id'] == 'g' and wv[0]['waives'] == ['R4_lambda']
    assert wv[0]['waived'] == ['R4_lambda'] and wv[0]['sha256'] == sha256(wruns['waiver_file'])
    gi = m['inputs']['gate_records'][0]
    assert gi['caveated'] is True and gi['waiver']['waived'] == ['R4_lambda']
    # the default run carries no caveat and no waiver
    md = d['m']
    assert 'caveated' not in md and 'gate_record_waivers' not in md
    assert 'waiver' not in md['inputs']['gate_records'][0]
    assert 'caveated' not in md['inputs']['gate_records'][0]
    # the waiver changes no number
    assert set(w['z']) == set(d['z'])
    num = [k for k in d['z'] if d['z'][k].dtype.kind in 'fcbiu']
    assert 'K' in num and len(num) >= 10
    for k in num:                       # every numeric array bit for bit (strings name the case)
        assert np.array_equal(w['z'][k], d['z'][k]), k
    assert w['m']['physics_sha256'] != d['m']['physics_sha256']   # another gate record pinned

# ================================================================== records tests

def _records_root():
    """$MSRNOISE_RUNS_ROOT, else <tree>/00runs, else the 00runs/ above a
    worktree or scratch tree; None if the P11b records are absent. Probed in
    the test, never at import."""
    cands = []
    if os.environ.get('MSRNOISE_RUNS_ROOT'):
        cands.append(Path(os.environ['MSRNOISE_RUNS_ROOT']))
    cands.append(ROOT / '00runs')
    cands += [p for p in ROOT.parents if p.name == '00runs']
    need = ('msre-p3-r1-exports-full/seed1/manifest.json',
            'msre-p11b-r1-c2-sa-gate_record/manifest.json',
            'tfm_msre/2026-11-06/p8-r2/C2/tfm_kernel.npz')
    return next((c for c in cands if all(readable_file(c / n) for n in need)), None)


@pytest.fixture(scope='module')
def records():
    r = _records_root()
    if r is None:
        pytest.skip('the P3, P7a, P8 and P11b records (gitignored 00runs/) are absent')
    return r


REAL = {
    'S0': dict(exports='msre-p3-r1-exports-full', dc='msre-p7a-r1-exports',
               gate='tfm_msre/2026-10-20/p3-r1/gate_record',
               baseline='tfm_msre/2026-10-14/p1-r1/baseline/baseline_record.json'),
    'c2-sa': dict(exports='msre-p11b-r1-c2-sa-exports', dc='msre-p11b-r1-c2-sa-dc-exports',
                  gate='msre-p11b-r1-c2-sa-gate_record',
                  baseline='msre-p11b-r1-c2-sa-checks/salt_baseline/salt_baseline.json'),
    'c2-sp': dict(exports='msre-p11b-r2-c2-sp/exports', dc='msre-p11b-r2-c2-sp/dc/exports',
                  gate='msre-p11b-r2-c2-sp/gate_record',
                  baseline='msre-p11b-r2-c2-sp/checks/salt_baseline/salt_baseline.json'),
}


def _real_argv(rr, v, out, gate=None, exports=None, dc=None, baseline=None):
    s = REAL.get(v, {})
    ex = rr / (exports or s['exports'])
    dcd = rr / (dc or s['dc'])
    argv = ['salt', 'evaluate', 'derive', '--variant', v, '--out-dir', str(out), '--site', 'owl',
            '--exports', *sorted(str(p) for p in ex.iterdir() if p.name.startswith('seed')),
            '--delayed-columns',
            *sorted(str(p) for p in dcd.iterdir() if p.name.startswith('seed')),
            '--gate-record', str(rr / (gate or s['gate'])),
            '--baseline', str(rr / (baseline or s['baseline'])),
            '--volume-record', str(rr / 'tfm_msre/2026-10-14/p1-r2/volumes')]
    if v != 'S0':
        argv += ['--deck-record', str(rr / 'tfm_msre/2026-11-20/p11a-r1-variants/records' / v /
                                      'corrections.json')]
    return argv


def test_records_base_resolved_is_the_p8_config(records):
    p8 = json.loads((records / 'tfm_msre/2026-11-06/p8-r2/C2/resolved_config.json').read_text())
    assert cfg.load_tfm_case(BASE)['resolved_config'] == p8


@pytest.mark.parametrize('v', ['S0', 'c2-sa', 'c2-sp'])
def test_records_derive(records, tmp_path, v):
    if not readable_dir(records / REAL[v]['exports']):
        pytest.skip(f'{v} records absent')
    out = tmp_path / v
    assert TM.main(_real_argv(records, v, out)) == 0
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    assert rec['key_check']['pass'] is True
    raw = yaml.safe_load((out / rec['case']['yaml']).read_text())
    base = yaml.safe_load(BASE.read_text())
    assert [x['id'] for x in raw['variants']] == ['flow_off']
    assert raw['source']['gate_records'][0]['id'] == GATE_ID
    assert len(raw['source']['replicas']) == 5
    for r in raw['source']['replicas']:
        d = (out / r['path']).resolve()
        man = json.loads((d / 'manifest.json').read_text())
        assert r['sha256'] == man['artifacts_sha256'][TM.EIGEN_EXPORT_NPZ]
        if readable_file(d / TM.EIGEN_EXPORT_NPZ):       # owl keeps some npz only
            assert sha256(d / TM.EIGEN_EXPORT_NPZ) == r['sha256']
    if v == 'S0':      # S0 from its own inputs pins the base's sha256s, physics included
        assert raw['source']['replicas'] == [dict(r, path=x['path']) for r, x in
                                             zip(base['source']['replicas'],
                                                 raw['source']['replicas'])]
        assert raw['operator']['delayed_columns']['replicas'] == [
            dict(r, path=x['path']) for r, x in zip(base['operator']['delayed_columns']['replicas'],
                                                    raw['operator']['delayed_columns']['replicas'])]
        assert raw['source']['gate_records'][0]['sha256'] == \
            base['source']['gate_records'][0]['sha256']
    else:
        assert rec['deck_variant']['record']['sha256'] == TM.VARIANT_RECORD_PINS[v]
        assert raw['operator']['delayed_columns']['id'] == f'p11_{v}'


def test_records_sc_refused_on_both_gate_records(records, tmp_path, capsys):
    """Without --owner-ruling: Sc's five-replica gate record fails R3 and its
    15-replica record R4, and derive refuses both (with the ruling Sc derives
    on the 15-replica record: the next test)."""
    sc = records / 'msre-p11b-r2-c2-sc'
    if not readable_dir(sc / 'exports'):
        pytest.skip('Sc records absent')
    five = ['msre-p11b-r2-c2-sc/exports/seed%d' % s for s in range(1, 6)]
    for gate, ex in (('msre-p11b-r2-c2-sc/gate_record', five),
                     ('msre-p11b-r3-c2-sc-gate_record15b', None)):
        g = json.loads((records / gate / 'manifest.json').read_text())['gate_summary']
        assert False in g.values()
        argv = _real_argv(records, 'c2-sc', tmp_path / Path(gate).name, gate=gate,
                          exports='msre-p11b-r2-c2-sc/exports', dc='msre-p11b-r4-c2-sc-dc-exports',
                          baseline='msre-p11b-r2-c2-sc/checks/salt_baseline/salt_baseline.json')
        if ex is not None:
            i = argv.index('--exports')
            j = argv.index('--delayed-columns')
            argv = argv[:i + 1] + [str(records / e) for e in ex] + argv[j:]
        capsys.readouterr()
        assert TM.main(argv) == 2
        err = capsys.readouterr().err
        assert 'not true (the gate-record reader refuses it)' in err, err


def test_records_t4_fires_on_the_gate_records(records):
    """T4 (Lambda_IFP, Sa against S0), re-derived from the two analysis.json:
    paired by seed, D = -4.65e-5 s, |D|/3.218e-4 = 0.145 > 0.05, z > 100."""
    a = json.loads((records / REAL['S0']['gate'] / 'analysis' / 'analysis.json').read_text())
    b = json.loads((records / REAL['c2-sa']['gate'] / 'analysis' / 'analysis.json').read_text())
    la = {r['seed']: r['lambda_IFP_s'] for r in a['replicas']}
    lb = {r['seed']: r['lambda_IFP_s'] for r in b['replicas']}
    assert sorted(la) == sorted(lb) == [1, 2, 3, 4, 5]
    D, sig = paired(la, lb)
    assert -4.7e-5 < D < -4.6e-5 and 3.0e-7 < sig < 3.3e-7
    rel = abs(D) / T4_SCALE
    assert 0.14 < rel < 0.15
    # the tool's functions on the same records
    ca = {'variant': 'S0', 'analysis': a}
    cb = {'variant': 'c2-sa', 'analysis': b}
    ra = TM._salt_rep(a['aggregates']['lambda_IFP_s']['values'], TM._salt_gate_seeds(ca), 's0')
    rb = TM._salt_rep(b['aggregates']['lambda_IFP_s']['values'], TM._salt_gate_seeds(cb), 'sa')
    d = TM.salt_difference(ra, rb)
    t = TM.salt_trigger(d, T4_SCALE, T4_LIMIT)
    assert d['pairing'] == 'paired'
    assert d['D'] == pytest.approx(D, rel=1e-12) and d['sigma_D'] == pytest.approx(sig, rel=1e-9)
    assert t['outcome'] == 'fires' and t['z'] > 100


def test_records_p8_controls(records):
    """C3 F0 and F1 pass and C1 is zero on the P8 C2 run against itself; its
    flow_off K is more than 1e-3 from its static twin (why F0 is ruled on k)."""
    d = records / 'tfm_msre/2026-11-06/p8-r2/C2'
    ref = TM._salt_run_arrays(d)
    z = ref['arrays']
    twin = (np.abs(z['K' + FO] - z['static_fuel_K' + FO]).max(axis=1)
            / np.abs(z['static_fuel_K' + FO]).max(axis=1)).max()
    assert twin > 1e-3
    case = dict(ref, variant='P8', seeds=list(range(1, 6)))
    c3 = TM.salt_c3(case)
    assert c3['F0']['pass'] is True and c3['F0']['value'] < 1e-15
    assert c3['F1']['pass'] is True and c3['F1']['value'] < 1e-15
    c1 = TM.salt_compare_runs(case, ref, TM.SALT_C1, 'self')
    assert c1['pass'] is True and c1['primary']['K_rel_max'] == 0.0
    shas = [r['npz_sha256'] for r in ref['manifest']['inputs']['replicas']]
    base = yaml.safe_load(BASE.read_text())
    assert shas == [r['sha256'] for r in base['source']['replicas']]


def test_records_sc_derives_under_the_ruling_and_its_waiver_loads(records, tmp_path):
    """Sc on its pooled 15-replica gate record (R4 failed) with the P11b final
    record (pinned afc120ec): derive exits 0; the derived case loads with
    the waiver; validate accepts the record with that waiver (caveated) and
    refuses it without; a waiver on Sp's passing R4 is refused."""
    from msrnoise.tfm import validate as V
    from msrnoise.tfm import TFMDataError
    ruling = records / 'tfm_msre/2026-11-22/p11b-final/p11b_final_record.json'
    gate = records / 'msre-p11b-r3-c2-sc-gate_record15b'
    if not (readable_file(ruling) and readable_dir(records / 'msre-p11b-r5-c2-sc-exports')
            and readable_file(gate / 'manifest.json')):
        pytest.skip('the P11b final record or the Sc records are absent')
    assert sha256(ruling) == 'afc120ecb82cb827a43fa3fa229e92a8be0ab071a0c44fbe5a0b58d773809234'
    argv = _real_argv(records, 'c2-sc', tmp_path / 'sc', gate=str(gate.relative_to(records)),
                      exports='msre-p11b-r5-c2-sc-exports', dc='msre-p11b-r5-c2-sc-dc-exports',
                      baseline='msre-p11b-r2-c2-sc/checks/salt_baseline/salt_baseline.json')
    assert TM.main(argv) == 2                        # without the ruling
    assert not (tmp_path / 'sc').exists()
    assert TM.main(argv + ['--owner-ruling', str(ruling)]) == 0
    out = tmp_path / 'sc'
    rec = json.loads((out / TM.SALT_CASE_JSON).read_text())
    assert rec['key_check']['pass'] is True and rec['caveat']['failed_gates'] == ['R4_lambda']
    assert len(rec['inputs']['replicas']) == 15
    d = cfg.load_tfm_case(out / rec['case']['yaml'])
    g = d['source']['gate_records'][0]
    assert g['sha256'] == sha256(gate / 'manifest.json') and g['waiver']['waives'] == ['R4_lambda']
    gr = V.load_gate_record(g['resolved_path'], g['sha256'], waiver=g['waiver'])
    assert gr.record.refusals == [] and gr.waiver['waived'] == ['R4_lambda']
    with pytest.raises(TFMDataError):
        V.load_gate_record(g['resolved_path'], g['sha256'])
    sp = records / REAL['c2-sp']['gate'] / 'manifest.json'
    wv = waiver_file(tmp_path / 'sp_waiver.json', sha256(sp))
    assert 'gate_record_waiver' in _refusals(sp, sha256(sp), wv)


def test_reader_refuses_a_waiver_on_a_build_link(tmp_path):
    """fix 19cfc52: a waiver given with a TFM-C build-link record is refused
    (gate_record_waiver), never dropped; the same record without it loads."""
    from msrnoise.tfm import validate as V
    import test_tfm_c_p7b4 as B4
    ks = [B4.make_v2(tmp_path, name='kA', key='A', seed=801),
          B4.make_v2(tmp_path, name='kR1', key='R1', seed=802)]
    path, bsha = B4.write_build_link(tmp_path / 'bl', ks)
    gr = V.load_gate_record(path, bsha)
    assert gr.kind == 'tfm_c build link' and gr.waiver is None
    wv = waiver_file(tmp_path / 'w.json', bsha)
    refusals = _refusals(path, bsha, wv)
    assert refusals == ['gate_record_waiver']


def test_run_tfm_caveated_only_when_the_reader_applied_the_waiver(wx, monkeypatch):
    """fix 19cfc52: the case's waiver key alone does not caveat a run; only a
    waiver the reader returned does (a reader returning none: no caveat)."""
    import dataclasses
    FC, tmp = wx['FC'], wx['tmp']
    from msrnoise.tfm import validate as V
    real = V.load_gate_record

    def unapplied(path, sha, waiver=None):
        return dataclasses.replace(real(path, sha, waiver=waiver), waiver=None)
    monkeypatch.setattr(V, 'load_gate_record', unapplied)   # run_tfm imports it per call
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)
    wf = tmp / 'case_waiver_unapplied.json'
    write_json(wf, {'kind': 'msre gate waiver', 'gate_record_sha256': wx['r4']['sha256'],
                    'waives': ['R4_lambda']})
    r = FC._run_to(_static_case(wx, wx['r4'], {'path': str(wf), 'sha256': sha256(wf)}),
                   tmp / 'run_unapplied')
    assert r['rc'] == 0
    assert 'caveated' not in r['m'] and 'gate_record_waivers' not in r['m']
    gi = r['m']['inputs']['gate_records'][0]
    assert 'waiver' not in gi and 'caveated' not in gi


# ================================================================== 9. frequency grids to 4 ulp

def ulp_shift(x, n: int):
    """x moved by |n| ulp (toward +inf for n > 0), one nextafter per step."""
    y = float(x)
    for _ in range(abs(n)):
        y = float(np.nextafter(y, np.inf if n > 0 else -np.inf))
    return y


def _grid_edit(shifts: dict):
    """A run edit moving omega[i] by n ulp for each i: n of shifts."""
    def edit(z):
        w = np.array(z['omega'], dtype=float)
        for i, n in shifts.items():
            w[i] = ulp_shift(w[i], n)
        z['omega'] = w
    return edit


def _variant_case(world, v, shifts):
    rd = _edited_run(world, v, edit=_grid_edit(shifts))
    return _cases(world, **{v: (world['derive_dirs'][v], rd)})


def _ulps(a, b) -> int:
    """This module's ulp count: the doubles strictly between a and b, plus one."""
    a, b = float(a), float(b)
    if a == b:
        return 0
    n, x, up = 0, a, b > a
    while x != b:
        x = float(np.nextafter(x, np.inf if up else -np.inf))
        n += 1
    return n


def test_grids_bitwise_in_the_world(world):
    g = world['impact']['frequency_grids']
    assert g['limit_ulp'] == 4 and g['max_ulp'] == 0 and g['max_abs_difference_rad_s'] == 0.0
    assert set(g['comparisons']) == {'c2-sc against S0', 'c2-sp against S0', 'c2-sa against S0',
                                     'C1', 'C2'}
    for x in g['comparisons'].values():
        assert x['points'] == 61 and x['max_ulp'] == 0 and x['indices_differing'] == []
    assert world['impact']['controls']['C1']['frequency_grid']['max_ulp'] == 0


@pytest.mark.parametrize('n', [1, -1, 4, -4])
def test_variant_grid_within_4_ulp_accepted(world, n):
    """omega[60] = 1e4 of Sp moved by n ulp (|n| <= 4): accepted and recorded;
    at 1e4 four ulp are 7.3e-12 rad/s."""
    rc, rec = _impact(world, f'g{n}', cases=_variant_case(world, 'c2-sp', {60: n}))
    assert rc == 0
    x = rec['frequency_grids']['comparisons']['c2-sp against S0']
    want = abs(ulp_shift(OMEGA[60], n) - OMEGA[60])
    assert _ulps(ulp_shift(OMEGA[60], n), OMEGA[60]) == abs(n)
    assert x['max_ulp'] == abs(n) and x['indices_differing'] == [60]
    assert x['max_abs_difference_rad_s'] == want
    assert x['max_abs_difference_over_max_abs_ref'] == want / OMEGA.max()
    assert rec['frequency_grids']['max_ulp'] == abs(n)
    assert rec['frequency_grids']['max_abs_difference_rad_s'] == want
    # the readings are those of the bitwise grid
    assert rec['readings']['c2-sp']['drho_circ_pcm'] == world['impact']['readings']['c2-sp'][
        'drho_circ_pcm']


@pytest.mark.parametrize('n,i', [(5, 60), (-5, 60), (5, 0), (6, 30)])
def test_variant_grid_beyond_4_ulp_refused(world, capsys, n, i):
    """5 ulp at 1e4 is 9.1e-16 relative (a 1e-15 relative rule would accept
    it); below the reference as above it."""
    capsys.readouterr()
    rc, _ = _impact(world, 'gbad', cases=_variant_case(world, 'c2-sp', {i: n}))
    assert rc == 2
    err = capsys.readouterr().err
    assert f'differ by {abs(n)} ulp at index {i} (limit 4 ulp per point)' in err, err
    assert abs(ulp_shift(OMEGA[60], 5) / OMEGA[60] - 1) < 1e-15


def test_c1_and_c2_grids_within_4_ulp(world, capsys):
    """The reference (C1) and the overlap (C2) grids are checked to 4 ulp each:
    4 accepted and recorded per comparison, 5 refused."""
    ref = _ref_with(world, _grid_edit({0: 3, 5: -3}))
    ov = _edited_run(world, 'S0', edit=_grid_edit({20: 2}))
    rc, rec = _impact(world, 'g12', reference=ref, overlap=(world['derive_dirs']['S0'], ov),
                      cases=_variant_case(world, 'c2-sa', {40: 1}))
    assert rc == 0
    c = rec['frequency_grids']['comparisons']
    assert (c['C1']['max_ulp'], c['C1']['indices_differing']) == (3, [0, 5])
    assert (c['C2']['max_ulp'], c['C2']['indices_differing']) == (2, [20])
    assert c['c2-sa against S0']['max_ulp'] == 1 and c['c2-sp against S0']['max_ulp'] == 0
    assert rec['controls']['C1']['frequency_grid'] == c['C1']
    assert rec['controls']['C2']['frequency_grid'] == c['C2']
    # the maxima over all comparisons (C1 holds the largest ulp, the variant the largest step)
    assert rec['frequency_grids']['max_ulp'] == 3
    steps = [abs(ulp_shift(OMEGA[i], n) - OMEGA[i]) for i, n in ((0, 3), (5, -3), (20, 2),
                                                                 (40, 1))]
    assert rec['frequency_grids']['max_abs_difference_rad_s'] == max(steps)
    assert c['C1']['max_abs_difference_rad_s'] == max(steps[:2])
    for what, kw in (('C1', dict(reference=_ref_with(world, _grid_edit({7: 5})))),
                     ('C2', dict(overlap=(world['derive_dirs']['S0'], _edited_run(
                         world, 'S0', edit=_grid_edit({7: -5})))))):
        capsys.readouterr()
        rc, _ = _impact(world, f'g{what}', **kw)
        assert rc == 2
        err = capsys.readouterr().err
        assert f'{what} (' in err and 'differ by 5 ulp at index 7' in err, err


def test_max_ulp_is_the_largest_point_not_a_count(world):
    rc, rec = _impact(world, 'gcount', cases=_variant_case(world, 'c2-sp', {3: 1, 4: 1, 9: 3}))
    assert rc == 0
    x = rec['frequency_grids']['comparisons']['c2-sp against S0']
    assert x['max_ulp'] == 3 and x['indices_differing'] == [3, 4, 9]


def test_grid_length_and_finiteness_refused(world, capsys):
    """A 60-point reference grid, and a NaN or an infinity in a grid: exit 2
    with the rule's own message."""
    def short(z):
        for k in list(z):
            if k == 'omega':
                z[k] = z[k][:60]
            elif z[k].ndim >= 2 and z[k].shape[1] == 61:
                z[k] = z[k][:, :60]
    capsys.readouterr()
    rc, _ = _impact(world, 'glen', reference=_ref_with(world, short))
    assert rc == 2
    assert 'the frequency grids differ in length (61 and 60)' in capsys.readouterr().err
    for bad in (np.nan, np.inf):
        def nonfinite(z, bad=bad):
            w = np.array(z['omega'], dtype=float)
            w[5] = bad
            z['omega'] = w
        rc, _ = _impact(world, 'gnan', reference=_ref_with(world, nonfinite))
        assert rc == 2
        assert 'a frequency grid is not finite' in capsys.readouterr().err
        rd = _edited_run(world, 'c2-sc', edit=nonfinite)
        rc, _ = _impact(world, 'gnanv', cases=_cases(world, **{'c2-sc': (
            world['derive_dirs']['c2-sc'], rd)}))
        assert rc == 2
        assert 'a frequency grid is not finite' in capsys.readouterr().err


def test_grid_match_ulp_order_across_zero():
    """The ulp count is exact across the sign: +0 and -0 are 0 ulp apart,
    the smallest subnormals of both signs 2, and +-1 ulp around -1.0 counts 1."""
    tiny = 5e-324
    r = TM.salt_grid_match(np.array([0.0, tiny, -1.0]), np.array([-0.0, -tiny, -1.0]), 't')
    assert r['max_ulp'] == 2 and r['indices_differing'] == [1]
    r = TM.salt_grid_match(np.array([ulp_shift(-1.0, -4)]), np.array([-1.0]), 't')
    assert r['max_ulp'] == 4
    with pytest.raises(ValueError, match='differ by 5 ulp'):
        TM.salt_grid_match(np.array([-tiny * 3]), np.array([tiny * 2]), 't')
    with pytest.raises(ValueError, match='differ in length'):
        TM.salt_grid_match(np.zeros(3), np.zeros(4), 't')
    r = TM.salt_grid_match(OMEGA, OMEGA.copy(), 't')
    assert r == {'points': 61, 'limit_ulp': 4, 'max_ulp': 0, 'max_abs_difference_rad_s': 0.0,
                 'max_abs_difference_over_max_abs_ref': 0.0, 'indices_differing': []}
