"""TASK-20261012-04 P9: WP5 comparability on the static MSRE cases (reported).

Written from the card (A2, "P9 -- WP5 comparability on the static MSRE
cases") and the committed code (ace95e4), not from the implementer's drivers.
The phase adds to ``msrnoise.tfm.wp5.summarize`` the keyword-only
``applicability=`` and ``headline_case=`` (defaults: the TRIGA strings),
passes the run's label and the headline case from
``workflows.tfm_exports._wp5_finish``, and puts the card's ``reporting.wp5``
block into ``configs/tfm/msre_c2_{C2,C1}.yaml``.

Without ``00runs/``:

* the TRIGA strings are the defaults, byte for byte (pinned literals);
* an MSRE-labeled summary gets the MSRE strings, everything else equal;
* a synthetic TFM-MSRE static run (C2-like and C1-like meshes) and a
  synthetic TRIGA-like run carry the right label and headline in the
  manifest, the record and every artifact (the end-to-end route through
  ``_wp5_finish``);
* the two configs differ from their base only by the card's block (file
  bytes), resolve ``reporting.wp5`` as given (no ``overflow_bin_s``), keep
  ``physics_sha256``, and the flowing and delayed-column MSRE configs refuse
  a ``wp5`` block (exit 2).

With the P9 runs of record (``00runs/tfm_msre/2026-11-12/p9-r1``; skipped
when absent; ``MSRNOISE_MSRE_P9_RECORDS`` names another ``00runs``): R9.1
arrays against ``p8a-r2``, R9.2 identities, R9.3 and R9.4 bounds, R9.5
labels, R9.6 TRIGA reruns, R9.7 relations among the reported values, with
``k``, ``k_p``, ``beta_prompt_method``, ``l_eff`` and the W1 Schur root
recomputed here (numpy only, from the P3 exports' matrices) for every
replica on both meshes, and the informative band re-derived from the npz.

Every git process started here gets an environment without any ``GIT_*``
variable (tests/test_git_env_hygiene.py).
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml

import msrnoise
from msrnoise import config, tfm
from msrnoise.tfm import wp5
from msrnoise.tfm.layout import TFMDataError
from msrnoise.workflows import run_tfm, tfm_exports

import test_tfm_c_p5 as P5
import test_tfm_flow_cases as FC
from path_probe import readable_file
from test_tfm_c_p5 import p5x  # noqa: F401  (module fixture: synthetic TFM-B P3 exports)
from test_tfm_flow_cases import xp  # noqa: F401  (module fixture: synthetic TFM-MSRE exports)

ROOT = Path(__file__).resolve().parents[1]
TFM_CFG = ROOT / 'configs' / 'tfm'
CASES = {'C2': TFM_CFG / 'msre_c2_C2.yaml', 'C1': TFM_CFG / 'msre_c2_C1.yaml'}
REGISTER = TFM_CFG / 'registers' / 'msre_c2.yaml'
NOT_STATIC = ['msre_c2_flow_C2', 'msre_c2_flow_C1', 'msre_c2_flow_C2_eigen',
              'msre_c2_flow_C2_fine', 'msre_c2_dc_C2']
RECORDS_ENV = 'MSRNOISE_MSRE_P9_RECORDS'
#: all five C2 replicas in the own recomputation (about 40 s); the default reads one
FULL = os.environ.get('MSRNOISE_MSRE_P9_FULL') == '1'

# ------------------------------------------------------------------ card values

MSRE = 'msr_static_fuel_workflow_verification'
SOLID = 'solid_fuel_workflow_verification'
FLOW = 'msr_flowing_fuel_model'
#: the pre-P9 strings of wp5.summarize (TRIGA): pinned character for character
TRIGA_HEADLINE = ('the R1 case of record\'s rapid_slow informative run from 0.01 rad/s '
                  '(OQ-P8-4); every other run is "also within the rule", never part of the '
                  'headline')
#: card A2: the MSRE headline (no owner-decision citation)
MSRE_HEADLINE = ('the MSRE C2 case of record\'s rapid_slow informative run from 0.01 rad/s; '
                 'every other run is "also within the rule", never part of the headline')

#: the card's block, byte for byte, directly after ``static_products`` and before ``register``
BLOCK = (b'  wp5:\n'
         b'    modes: [nu, src]\n'
         b'    detectors: [births, production]\n'
         b'    informative_rule: {gain_max: 2.0e-2, phase_max_rad: 2.0e-2}\n')
BEFORE, AFTER = b'  static_products: true\n', b'  register:\n'
#: the block as the loader resolves it (no overflow_bin_s: no fixed-source binding before P10b)
WP5_RESOLVED = {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
                'informative_rule': {'gain_max': 0.02, 'phase_max_rad': 0.02}}
#: sha256 of the config FILES at d4c8ce4 (the runs p4-r2 .. p8a-r2) and at the P9 base 34bb839
BASE_FILE_SHA = {
    'C2': '699ef861cc05783c6ccdcaf276ab6b9797e6bc654a91d0283f59db6bf0dd5ccf',
    'C1': '7d9ed6c85f218ed0650ab4b2f047c1291ada192ade449311ff3998b6e2e64e67'}
#: sha256 of the committed FILES at ace95e4 (the base plus the block, nothing else)
P9_FILE_SHA = {
    'C2': 'e62caa7117b61725d5f111b7ddc8bad1baad6b4289ff69a628f230681271c7f1',
    'C1': 'e332e24de477b2dfee76ec33be134e0585f3dc6a9d8bad16a1016998164b3000'}
#: loader digests (case sha256, physics_sha256): before P9 (the p4-r2 .. p8a-r2 runs) and at P9;
#: the physics digest does not move: the block is reporting only
OLD_CASE = {'C2': 'd5ac76bd2b8c69bf3e96431c315f3c272f4408137a8738e20b266e880e603b9e',
            'C1': '8d5584ce429b5cf218e474a4ada8f5272837992b431fa0c8baad65f87f9f8277'}
NEW_CASE = {'C2': '305aac9d77b5bbc9b29921bc52ec786e2b36f26ab0fcfb6ffe970af881424e43',
            'C1': '5821f3c7cd0909952d7804f00839436e0791119886bb221e0b8ae17d5fe07937'}
PHYSICS = {'C2': 'd6e2c362700631893542e1cef7459cb0f0899dbb1a27b5ac540977859d837a39',
           'C1': 'd2115e97aa3275318d5019574cd70e7d9b050d7a47fa9848766fb6a4e492ee01'}
REGISTER_SHA = '72f1e54794c925e322bd099950aa3802b43ea5696bb02a948fad9392382bc183'


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """run_tfm records the repository state through git: no inherited GIT_*
    variable may reach it."""
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def labels_in(obj, path='') -> list:
    """Every (path, value) of an ``applicability`` key in a JSON tree."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'applicability':
                out.append((f'{path}/{k}', v))
            out += labels_in(v, f'{path}/{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += labels_in(v, f'{path}[{i}]')
    return out


# ============================================================ summarize: the strings

LAM = np.array([0.08, 1.2])
OM = np.logspace(-2.0, 4.0, 7)


def _one_bin_op():
    """A one-bin, two-family primary (pooled, critical, element delayed
    kernel), exponential kernels (T_0 = 5.5e-5 s)."""
    p0 = np.array([[[0.97]], [[0.0040]], [[0.0030]]]) * 1.37
    pf = np.array([[[[0.0028]], [[1.5e-5]], [[1.0e-5]]],
                   [[[0.0042]], [[1.2e-5]], [[1.3e-5]]]]) * 1.37
    n, c = 1, 2
    de = np.moveaxis(pf, 0, -1).copy()
    nu = p0 + pf.sum(axis=0)
    one = np.ones((n, n))
    t0 = 5.5e-5 * one
    tf = np.array([8.0e-5, 1.2e-4]).reshape(c, 1, 1) * np.ones((c, n, n))
    pm = np.stack([one, t0, 2.0 * t0 * t0])
    dm = np.stack([np.moveaxis(np.broadcast_to(one, (c, n, n)), 0, -1),
                   np.moveaxis(tf, 0, -1), np.moveaxis(2.0 * tf * tf, 0, -1)])
    mom = tfm.MomentSet(pm, dm, pm + dm.sum(axis=3))
    return tfm.TFMOperator.from_arrays(nu, de, LAM, mom, kernel_policy='exponential')


def _modes():
    return [tfm.SourceMode(), tfm.ProductionScalingMode()]


def _dets():
    return [tfm.Detector('births'), tfm.Detector('production')]


@pytest.fixture(scope='module')
def replicas():
    """Two evaluations of the one-bin primary and the primary K (R, omega,
    detector, mode)."""
    op = _one_bin_op()
    res = []
    for r in range(2):
        ev = wp5.evaluate_replica(op, OM, _modes(), _dets())
        ev['label'] = f'rep{r}'
        res.append(ev)
    k = np.array([tfm.solve(op, OM, _modes(), _dets()).K] * 2)
    return res, k


def _summ(replicas, **kw):
    res, k = replicas
    return wp5.summarize(res, k, OM, mode_ids=['src', 'nu'],
                         detector_ids=['births', 'production'], gain_max=0.02, phase_max=0.02,
                         **kw)


def test_the_defaults_are_the_triga_strings_byte_for_byte(replicas):
    """No label argument: the pre-P9 TRIGA label and headline, the owner
    decision OQ-P8-4 cited (M3, M10)."""
    assert wp5.APPLICABILITY == SOLID == 'solid_fuel_workflow_verification'
    assert wp5.HEADLINE_CASE == 'the R1 case of record'
    out = _summ(replicas)
    rec = out['record']
    assert rec['applicability'] == SOLID
    assert rec['rapid_slow']['headline'] == TRIGA_HEADLINE
    assert wp5.USED_BY == ('reported only: no V6 gate, discrepancy candidate, register entry or '
                           'claim band uses it')
    assert rec['used_by'] == wp5.USED_BY


def test_an_msre_label_gives_the_msre_strings_and_changes_nothing_else(replicas):
    """The two arguments change the label and the headline only (M1, M3,
    M4, M10); every array is bitwise the default run's and every other
    record key equal; every array name starts with wp5_ (M8); no solid_fuel
    string anywhere in the record."""
    base = _summ(replicas)
    msre = _summ(replicas, applicability=MSRE, headline_case='the MSRE C2 case of record')
    r = msre['record']
    assert r['applicability'] == MSRE
    assert r['rapid_slow']['headline'] == MSRE_HEADLINE
    assert '(OQ-P8-4)' not in r['rapid_slow']['headline']
    assert 'solid_fuel' not in json.dumps(r)
    a, b = base['arrays'], msre['arrays']
    assert list(a) == list(b) and all(k.startswith('wp5_') for k in b)
    for key in a:
        assert a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes(), key
    ra, rb = copy.deepcopy(base['record']), copy.deepcopy(r)
    for rec in (ra, rb):
        rec.pop('applicability')
        rec['rapid_slow'].pop('headline')
    assert json.dumps(ra, sort_keys=True) == json.dumps(rb, sort_keys=True)


def test_the_label_and_the_headline_case_are_independent_keywords(replicas):
    """Each argument acts alone: the headline cites OQ-P8-4 only beside the
    default case, whatever the label (M10 either way); the label is the
    argument's whatever the case."""
    only_label = _summ(replicas, applicability=MSRE)['record']
    assert only_label['applicability'] == MSRE
    assert only_label['rapid_slow']['headline'] == TRIGA_HEADLINE
    only_case = _summ(replicas, headline_case='the MSRE C2 case of record')['record']
    assert only_case['applicability'] == SOLID
    assert only_case['rapid_slow']['headline'] == MSRE_HEADLINE
    flow = _summ(replicas, applicability=FLOW, headline_case=wp5.HEADLINE_CASE)['record']
    assert flow['applicability'] == FLOW
    assert flow['rapid_slow']['headline'] == TRIGA_HEADLINE
    other = _summ(replicas, headline_case='a case of mine')['record']
    assert other['rapid_slow']['headline'] == (
        'a case of mine\'s rapid_slow informative run from 0.01 rad/s; every other run is '
        '"also within the rule", never part of the headline')


def test_the_new_arguments_are_keyword_only_with_the_triga_defaults():
    sig = inspect.signature(wp5.summarize)
    for name, default in (('applicability', wp5.APPLICABILITY),
                          ('headline_case', wp5.HEADLINE_CASE)):
        p = sig.parameters[name]
        assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default == default, name
    # the pre-P9 keywords keep their defaults
    assert sig.parameters['bands'].default == wp5.DEFAULT_BANDS
    assert sig.parameters['overflow_bin_s'].default is None


# ============================================================ the workflow route (synthetic)

def _wp5_block(dets):
    return {'modes': ['nu', 'src'], 'detectors': list(dets),
            'informative_rule': {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2}}


def _coarse(case):
    """The C1-like case: no regions of the C2 mesh, the two wp5 observables only."""
    case.pop('regions')
    case['modes'] = copy.deepcopy(FC.MODES_X[:2])
    case['detectors'] = copy.deepcopy(FC.DETS_X[:2])


@pytest.fixture(scope='module')
def syn_msre(xp, tmp_path_factory):  # noqa: F811
    """Static runs on the synthetic TFM-MSRE exports with reporting.wp5: the
    C2-like mesh (identity gates, statistics) and the C1-like mesh."""
    tmp = tmp_path_factory.mktemp('p9syn')
    rep = dict(copy.deepcopy(FC.REPORTING), wp5=_wp5_block(['b', 'p']))
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        out['C2'] = FC._run_to(FC.xcase(xp, name='p9_syn_c2', reporting=copy.deepcopy(rep)),
                               tmp / 'C2')
        out['C1'] = FC._run_to(FC.xcase(xp, name='p9_syn_c1', mesh='C1', identity=False,
                                        reporting=copy.deepcopy(rep), edits=[_coarse]),
                               tmp / 'C1')
        out['nowp5'] = FC._run_to(FC.xcase(xp, name='p9_syn_c2',
                                           reporting=copy.deepcopy(FC.REPORTING)),
                                  tmp / 'nowp5')
    return out


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_synthetic_msre_run_carries_the_msre_label_and_headline(syn_msre, mesh):
    """R9.5 on a synthetic TFM-MSRE run (M1, M2, M4, M11): the record's
    label is the manifest's and the npz's, the headline is the MSRE one on
    both meshes (the C1 run carries the C2 case's headline too), and no
    solid_fuel string occurs in the manifest or in the resolved config."""
    r = syn_msre[mesh]
    assert r['rc'] == 0
    m = r['m']
    assert m['applicability'] == MSRE == str(r['z']['applicability'])
    w = m['reporting']['wp5']
    assert w['applicability'] == m['applicability']
    assert w['rapid_slow']['headline'] == MSRE_HEADLINE
    assert 'solid_fuel' not in json.dumps(m) and 'solid_fuel' not in json.dumps(r['rc_json'])
    assert 'msr_flowing_fuel_model' not in json.dumps(m['reporting']['wp5'])
    assert {v for _, v in labels_in(m)} == {MSRE}
    assert all(k.startswith('wp5_') for k in r['z'] if k.startswith('wp5'))
    assert 'wp5_rapid_slow_K' in r['z'] and w['identities']['all_hold'] is True
    assert r['rc_json']['reporting']['wp5'] == _wp5_block(['b', 'p'])


def test_synthetic_msre_wp5_adds_only_wp5_arrays(syn_msre):
    """R9.1 in miniature: the run with the block equals the run without it in
    every array but case_sha256 (M8), the added names are all wp5_ ones, the
    gates, verification and candidates are equal, physics_sha256 does not
    move."""
    a, b = syn_msre['nowp5'], syn_msre['C2']
    assert a['rc'] == b['rc'] == 0
    za, zb = a['z'], b['z']
    assert set(za) <= set(zb) and set(zb) - set(za)
    assert all(k.startswith('wp5_') for k in set(zb) - set(za))
    assert [k for k in za if not (za[k].dtype == zb[k].dtype and za[k].shape == zb[k].shape
                                  and za[k].tobytes() == zb[k].tobytes())] == ['case_sha256']
    assert a['m']['verification'] == b['m']['verification']
    assert a['m']['physics_sha256'] == b['m']['physics_sha256']
    assert a['m']['case_sha256'] != b['m']['case_sha256']
    assert a['m']['applicability'] == b['m']['applicability'] == MSRE
    assert 'wp5' not in a['m']['reporting'] and 'wp5' in b['m']['reporting']


@pytest.fixture(scope='module')
def syn_triga(p5x, tmp_path_factory):  # noqa: F811
    """The synthetic TFM-B P3 (TRIGA-like) exports case run with reporting.wp5."""
    tmp = tmp_path_factory.mktemp('p9triga')
    block = dict(_wp5_block(['births', 'production']), overflow_bin_s=[1.0e-3, 1.0e+0])
    with pytest.MonkeyPatch.context() as mp:
        for k in [k for k in os.environ if k.startswith('GIT_')]:
            mp.delenv(k)
        case = P5.p5x_case(p5x, tmp, name='p9_triga', edits={('reporting', 'wp5'): block})
        rc, man, z = P5._run(case, tmp / 'out')
    return {'rc': rc, 'man': man, 'z': z}


def test_synthetic_triga_run_keeps_the_triga_label_and_headline(syn_triga):
    """R9.6 in miniature (M3, M12): a non-MSRE producer keeps the solid-fuel
    label and the R1 headline with OQ-P8-4, byte for byte."""
    assert syn_triga['rc'] == 0
    m = syn_triga['man']
    assert m['applicability'] == SOLID == m['reporting']['wp5']['applicability']
    assert m['reporting']['wp5']['rapid_slow']['headline'] == TRIGA_HEADLINE
    assert 'msr_static' not in json.dumps(m)
    assert all(k.startswith('wp5_') for k in syn_triga['z'] if k.startswith('wp5'))


def test_wp5_finish_names_the_label_and_the_headline_case(monkeypatch):
    """_wp5_finish passes the run's label and the headline case by producer
    (M1, M2, M4, M11, M12): MSRE static gets the MSRE case, every other
    label (solid-fuel, flowing) the default case, whatever the replica
    names; a wp5_ guard on the array names."""
    seen = {}

    def spy(rows, k, om, **kw):
        seen.update(kw)
        return {'record': {'applicability': kw['applicability']},
                'arrays': {'wp5_x': np.zeros(1)}}

    monkeypatch.setattr(tfm_exports.wp5, 'summarize', spy)

    def finish(label, labels=('C1',)):
        ev = object.__new__(tfm_exports.ExportsEvaluation)
        ev.applicability = label
        ev.wp5 = _wp5_block(['b', 'p'])
        ev.wp5_labels = list(labels)
        ev.wp5_pooled = None
        ev.wp5_rows = []
        ev.omega = OM
        ev._sel = lambda prim, dets, modes: None
        seen.clear()
        return ev._wp5_finish(None, None, None)

    finish(MSRE, ('C1',))
    assert seen['applicability'] == MSRE and seen['headline_case'] == 'the MSRE C2 case of record'
    finish(SOLID, ('C2',))
    assert seen['applicability'] == SOLID and seen['headline_case'] == wp5.HEADLINE_CASE
    finish(FLOW)
    assert seen['applicability'] == FLOW and seen['headline_case'] == wp5.HEADLINE_CASE

    monkeypatch.setattr(tfm_exports.wp5, 'summarize', lambda *a, **k: {
        'record': {}, 'arrays': {'wp5_ok': np.zeros(1), 'rapid_slow_K': np.zeros(1)}})
    with pytest.raises(RuntimeError, match='wp5_'):
        finish(MSRE)


# ============================================================ the configs

def _raw(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _copy_cfg(tmp: Path, name: str, edit=None) -> Path:
    d = tmp / 'configs' / 'tfm'
    (d / 'registers').mkdir(parents=True, exist_ok=True)
    shutil.copy(REGISTER, d / 'registers' / REGISTER.name)
    case = _raw(TFM_CFG / f'{name}.yaml')
    if edit is not None:
        edit(case)
    p = d / f'{name}.yaml'
    p.write_text(yaml.safe_dump(case, sort_keys=False))
    return p


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_config_is_the_base_plus_the_block_and_nothing_else(mesh):
    """R9.1 (configs; M5, M6, M7, M13, M14): the committed file is the base
    (d4c8ce4, also the P9 base) plus the card's block exactly once, between
    ``static_products`` and ``register`` inside ``reporting:``; deleting it
    gives the base bytes (BASE_FILE_SHA: the sha256 of the d4c8ce4 files)."""
    text = CASES[mesh].read_bytes()
    assert text.count(BLOCK) == 1
    i = text.index(BLOCK)
    assert text[i - len(BEFORE):i] == BEFORE and text[i + len(BLOCK):].startswith(AFTER)
    head = text[:i].splitlines()
    tops = [ln for ln in head if ln[:1] not in (b' ', b'#', b'') and b':' in ln]
    assert tops[-1].rstrip() == b'reporting:'
    base = text[:i] + text[i + len(BLOCK):]
    assert sha_bytes(base) == BASE_FILE_SHA[mesh]
    assert sha_bytes(text) == P9_FILE_SHA[mesh]


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_config_resolves_the_block_as_given(mesh):
    """The loader resolves ``reporting.wp5`` exactly as the card gives it:
    modes nu and src, detectors births and production (no regional
    production detector), the 2 % and 0.02 rad rule, no ``overflow_bin_s``;
    in the raw YAML and the resolved config."""
    case = config.load_tfm_case(CASES[mesh])
    assert case['reporting']['wp5'] == WP5_RESOLVED
    assert case['resolved_config']['reporting']['wp5'] == WP5_RESOLVED
    assert 'overflow_bin_s' not in case['reporting']['wp5']
    rule = case['reporting']['wp5']['informative_rule']
    assert rule['gain_max'] == 2.0e-2 and rule['phase_max_rad'] == 2.0e-2
    assert _raw(CASES[mesh])['reporting']['wp5'] == {
        'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
        'informative_rule': {'gain_max': 0.02, 'phase_max_rad': 0.02}}
    assert case['reporting']['register']['sha256'] == REGISTER_SHA


def test_the_two_configs_carry_the_same_block():
    """M7: the block is on both meshes (not one)."""
    a, b = (config.load_tfm_case(CASES[m])['reporting']['wp5'] for m in ('C2', 'C1'))
    assert a == b == WP5_RESOLVED


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_loader_digests_the_block_moves_the_case_hash_only(tmp_path, mesh):
    """The block is reporting only: case sha256 moves to the pinned P9 value
    (location-free), physics_sha256 is the one of the runs p4-r2 .. p8a-r2;
    the base bytes load to the old case sha256 (the runs' digests)."""
    c = config.load_tfm_case(CASES[mesh])
    assert (c['sha256'], c['physics_sha256']) == (NEW_CASE[mesh], PHYSICS[mesh])
    cp = config.load_tfm_case(_copy_cfg(tmp_path / 'same', CASES[mesh].stem))
    assert (cp['sha256'], cp['physics_sha256']) == (NEW_CASE[mesh], PHYSICS[mesh])
    text = CASES[mesh].read_bytes()
    d = tmp_path / 'base' / 'configs' / 'tfm'
    (d / 'registers').mkdir(parents=True)
    shutil.copy(REGISTER, d / 'registers' / REGISTER.name)
    (d / CASES[mesh].name).write_bytes(text.replace(BLOCK, b'', 1))
    old = config.load_tfm_case(d / CASES[mesh].name)
    assert (old['sha256'], old['physics_sha256']) == (OLD_CASE[mesh], PHYSICS[mesh])
    assert 'wp5' not in old['reporting'] and 'wp5' not in old['resolved_config']['reporting']
    assert NEW_CASE[mesh] != OLD_CASE[mesh]


@pytest.mark.parametrize('name', NOT_STATIC)
def test_a_wp5_block_is_refused_with_flow_and_delayed_columns(tmp_path, name):
    """M9: the flowing and the delayed-column MSRE configs refuse a wp5 block
    (ConfigError, exit 2): the RAPID-slow model has no flow, and the WP5
    quantities are defined on the eigen columns of the static case. None of
    the committed ones carries one."""
    assert 'wp5' not in (_raw(TFM_CFG / f'{name}.yaml').get('reporting') or {})

    def add(case):
        case.setdefault('reporting', {})['wp5'] = copy.deepcopy(WP5_RESOLVED)
    p = _copy_cfg(tmp_path, name, add)
    flowing = 'flow' in _raw(p)['operator']
    with pytest.raises(config.ConfigError, match='reporting.wp5 is refused with operator.'
                       + ('flow' if flowing else 'delayed_columns')):
        config.load_tfm_case(p)


def test_a_wp5_case_on_a_flowing_config_exits_2_and_writes_nothing(tmp_path):
    p = _copy_cfg(tmp_path, 'msre_c2_flow_C2', lambda c: c['reporting'].__setitem__(
        'wp5', copy.deepcopy(WP5_RESOLVED)))
    out = tmp_path / 'out'
    assert run_tfm.main([str(p), '--output-dir', str(out)]) == 2
    assert not (out / 'manifest.json').exists()


def test_the_static_cases_and_the_flow_case_labels(xp):  # noqa: F811
    """The label of the record is the run's: the loader's applicability
    function reads MSRE for the TFM-MSRE exports and solid-fuel for TRIGA
    exports."""
    ds = [type('D', (), {'producer': 'x'})()]
    assert tfm_exports.applicability(ds) == SOLID
    from msrnoise.tfm import readers
    prod = sorted(readers.CYL_PRODUCERS)[0]
    assert tfm_exports.applicability([type('D', (), {'producer': prod})()]) == MSRE


# ============================================================ real data (skipped without 00runs/)

P9R1 = Path('tfm_msre') / '2026-11-12' / 'p9-r1'
P8AR2 = Path('tfm_msre') / '2026-11-05' / 'p8a-r2'
P8AR2_TRIGA = Path('tfm_c') / '2026-11-05' / 'p8a-r2'
EXPORTS = Path('msre-p3-r1-exports-full')
RUNS = {'C2': 'C2', 'C1': 'C1', 'C2_haswell': 'C2_haswell', 'C1_haswell': 'C1_haswell'}


def _git_main_runs() -> Path | None:
    if shutil.which('git') is None:
        return None
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=git_env())
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    common = Path(p.stdout.strip())
    return (common if common.is_absolute() else ROOT / common).resolve().parent / '00runs'


@lru_cache(maxsize=None)
def runs_root() -> Path | None:
    cands = ([Path(os.environ[RECORDS_ENV])] if os.environ.get(RECORDS_ENV)
             else [ROOT / '00runs', _git_main_runs()])
    for c in cands:
        if c is not None and readable_file(c / P9R1 / 'C2' / 'manifest.json'):
            return c
    return None


def _need(*rels) -> Path:
    root = runs_root()
    if root is None:
        pytest.skip('the P9 runs of record (00runs/tfm_msre/2026-11-12/p9-r1) are absent')
    for rel in rels:
        if not readable_file(root / rel):
            pytest.skip(f'{rel} is absent or unreadable')
    return root


def _files(rel: Path) -> list:
    return [rel / 'manifest.json', rel / 'tfm_kernel.npz', rel / 'resolved_config.json']


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


@lru_cache(maxsize=None)
def rec(run: str):
    """(manifest, npz arrays, resolved config) of a P9 run of record."""
    d = runs_root() / P9R1 / RUNS[run]
    return (json.loads((d / 'manifest.json').read_text()), load_npz(d / 'tfm_kernel.npz'),
            json.loads((d / 'resolved_config.json').read_text()))


@lru_cache(maxsize=None)
def base_rec(mesh: str):
    d = runs_root() / P8AR2 / mesh
    return (json.loads((d / 'manifest.json').read_text()), load_npz(d / 'tfm_kernel.npz'))


def wp(run: str) -> dict:
    return rec(run)[0]['reporting']['wp5']


def per_rep(run: str, name: str) -> np.ndarray:
    return np.array(wp(run)['scalars'][name]['per_replica'], dtype=float)


MESH_RUNS = [('C2', 'C2'), ('C1', 'C1'), ('C2', 'C2_haswell'), ('C1', 'C1_haswell')]
NEED4 = [_files(P9R1 / r) for r in RUNS]


def _need_all():
    return _need(*[f for fs in NEED4 for f in fs])


# ------------------------------------------------------------ R9.1 unchanged arrays

@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_r91_native_arrays_equal_p8a_r2_but_two_hashes(mesh):
    """R9.1: every pre-existing npz array of the native run equals p8a-r2
    bitwise except case_sha256 and source_sha256; physics_sha256, the gate
    record, the candidates and the claim band are equal; every new array
    name starts with wp5_; the manifest's reporting equals the base's but
    for wp5 and the register's location."""
    _need(*_files(P9R1 / mesh), *_files(P8AR2 / mesh))
    m, z, _ = rec(mesh)
    mb, zb = base_rec(mesh)
    assert set(zb) <= set(z)
    assert all(k.startswith('wp5_') for k in set(z) - set(zb)) and set(z) - set(zb)
    assert [k for k in zb if not same(z[k], zb[k])] == ['case_sha256', 'source_sha256']
    assert str(z['case_sha256']) == m['case_sha256'] == NEW_CASE[mesh]
    assert str(zb['case_sha256']) == mb['case_sha256'] == OLD_CASE[mesh]
    assert m['physics_sha256'] == mb['physics_sha256'] == PHYSICS[mesh]
    assert m['verification'] == mb['verification'] and m['verification_passed'] is True
    assert m['operators'] == mb['operators'] and m['parameters'] == mb['parameters']
    cand = m['reporting']['register']['candidates']
    assert cand == mb['reporting']['register']['candidates'] and len(cand) == 20

    def strip(r):
        r = copy.deepcopy(r)
        r.pop('wp5', None)
        r['register']['register'].pop('path', None)
        return r
    assert strip(m['reporting']) == strip(mb['reporting'])
    assert 'wp5' not in mb['reporting'] and 'wp5' in m['reporting']
    if mesh == 'C2':
        for key in ('claim_claimed', 'claim_gain_spread', 'claim_phase_spread'):
            assert same(z[key], zb[key]), key
        assert m['reporting']['cross_mesh']['claim_band'] == mb['reporting']['cross_mesh'][
            'claim_band']


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_r91_haswell_run_has_the_same_arrays_and_labels(mesh):
    """The Haswell run has the native run's array names, shapes and dtypes,
    the same digests, and equal wp5_ names; its values differ from the
    native ones at roundoff only (K to 1e-9 of the largest)."""
    _need(*_files(P9R1 / mesh), *_files(P9R1 / f'{mesh}_haswell'))
    m, z, _ = rec(mesh)
    mh, zh, _ = rec(f'{mesh}_haswell')
    assert list(zh) == list(z) and all(zh[k].shape == z[k].shape and zh[k].dtype == z[k].dtype
                                       for k in z)
    assert mh['case_sha256'] == m['case_sha256'] and mh['physics_sha256'] == m['physics_sha256']
    assert mh['source_sha256'] == m['source_sha256']
    assert np.abs(zh['K'] - z['K']).max() <= 1e-9 * np.abs(z['K']).max()
    assert all(zh[k].tolist() == z[k].tolist() for k in z if k.startswith('wp5_') and
               z[k].dtype.kind in 'US')


# ------------------------------------------------------------ R9.5 labels

@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r95_labels_and_headline(mesh, run):
    """R9.5: reporting.wp5.applicability equals the manifest's label in all
    four MSRE runs; the headline is the MSRE string (the C1 runs carry the C2
    case's headline too); no solid_fuel string occurs anywhere in an MSRE
    manifest, its resolved config or its npz label; the resolved config
    carries the block."""
    _need_all()
    m, z, rc = rec(run)
    assert m['applicability'] == MSRE == str(z['applicability'])
    assert wp(run)['applicability'] == m['applicability']
    assert wp(run)['rapid_slow']['headline'] == MSRE_HEADLINE
    assert 'solid_fuel' not in json.dumps(m) and 'solid_fuel' not in json.dumps(rc)
    assert {v for _, v in labels_in(m)} == {MSRE} and len(labels_in(m)) > 2
    assert rc['reporting']['wp5'] == WP5_RESOLVED
    assert rc['name'] == config.load_tfm_case(CASES[mesh])['resolved_config']['name']
    assert m['case_sha256'] == NEW_CASE[mesh] and m['physics_sha256'] == PHYSICS[mesh]
    assert m['verification_passed'] is True and m['threads']['required'] == 12
    assert m['threads']['match'] is True
    assert wp(run)['rapid_slow']['definition'].startswith('K_slow(s)')
    assert wp(run)['used_by'] == wp5.USED_BY


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_the_resolved_config_of_the_run_is_the_committed_case(mesh, run):
    """The run's resolved config is the loader's resolved config of the
    committed case (location-free), including the wp5 block."""
    _need_all()
    assert rec(run)[2] == config.load_tfm_case(CASES[mesh])['resolved_config']


# ------------------------------------------------------------ R9.2 identities, R9.3 C1

IDENT_LIMITS = {'W1': 1e-12, 'W3a': 1e-12, 'W3b': 1e-10, 'W3c': 1e-12, 'W4': 1e-12, 'W5': 1e-12}


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r92_identities_hold_in_every_replica_and_the_pooled_operator(mesh, run):
    """R9.2: W1-W5 hold in every replica and on the pooled operator, with
    the limits of X1 (W5 against 1e-12). The recorded values re-judged here
    from the numbers against the limits written here; a value above half its
    limit is reported by the margin test below, not failed."""
    _need_all()
    w = wp(run)
    assert w['identities']['all_hold'] is True
    per = w['identities']['per_replica']
    labels = w['labels']
    assert len(labels) == 5 and set(per) == set(labels) | {'pooled'}
    assert w['identities']['limits']['W1'] == 1e-12 and w['identities']['limits']['W5'] == (
        'the case max_backward_error')
    assert rec(run)[2]['verification']['max_backward_error'] == 1e-12
    for lab in labels:
        got = per[lab]
        assert {k.split(':')[0] for k in got} == {'W1', 'W2', 'W3a', 'W3b', 'W3c', 'W4', 'W5'}
        for name, item in got.items():
            assert item['holds'] is True, (lab, name)
            lim = IDENT_LIMITS.get(name.split(':')[0])
            if lim is not None:
                assert abs(item['value']) <= lim, (lab, name)
                assert item['limit'] == lim, (lab, name)
        assert got['W2']['checks'] == {'k_p_between_0_and_k': True,
                                       'beta_prompt_method_between_0_and_1': True,
                                       'k_d_positive': True, 'l_eff_within_T0_range': True}
    pooled = per['pooled']
    assert set(pooled) == {'W1', 'W2'} and pooled['W1']['holds'] is True
    assert abs(pooled['W1']['value']) <= 1e-12 and pooled['W2']['holds'] is True


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r92_identity_margins_are_below_half_the_limit(mesh, run):
    """The reading of a thin margin (R9.2): reported, not failed. Here:
    every identity value is below half its limit on both kernels (largest
    ratio about 0.18, W3a)."""
    _need_all()
    worst = 0.0
    for lab, got in wp(run)['identities']['per_replica'].items():
        for name, item in got.items():
            lim = IDENT_LIMITS.get(name.split(':')[0])
            if lim is not None and 'value' in item:
                worst = max(worst, abs(item['value']) / lim)
    assert worst < 0.5, worst


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r93_beta_prompt_method_against_beta_op_per_replica_and_pooled(mesh, run):
    """R9.3: |beta_prompt_method / beta^op - 1| <= 1e-3 per replica and pooled
    (the recorded C1 bound, re-derived from the scalars)."""
    _need_all()
    w = wp(run)
    assert w['consistency']['limit'] == 1e-3 and w['consistency']['all_hold'] is True
    ratio = per_rep(run, 'beta_prompt_method') / per_rep(run, 'beta_op') - 1.0
    assert np.abs(ratio).max() <= 1e-3               # measured 9e-6 (stored values)
    pooled = (w['scalars']['beta_prompt_method']['pooled'] / w['scalars']['beta_op']['pooled']
              - 1.0)
    assert abs(pooled) <= 1e-3
    for lab, c in w['consistency']['per_replica'].items():
        assert c['C1']['holds'] is True and abs(c['C1']['value']) <= 1e-3


# ------------------------------------------------------------ R9.4 mesh consistency

@pytest.mark.parametrize('suffix', ['', '_haswell'])
def test_r94_mesh_consistency_per_replica(suffix):
    """R9.4 (per replica, C2 against C1): |k_C2/k_C1 - 1| <= 1e-6,
    |k_p,C2/k_p,C1 - 1| <= 1e-3, |(l_eff ratio)/(Lambda_c ratio) - 1| <= 1e-2."""
    _need_all()
    c2, c1 = 'C2' + suffix, 'C1' + suffix
    k = per_rep(c2, 'k') / per_rep(c1, 'k') - 1.0
    kp = per_rep(c2, 'k_p') / per_rep(c1, 'k_p') - 1.0
    ll = (per_rep(c2, 'l_eff_s') / per_rep(c1, 'l_eff_s')) / (
        per_rep(c2, 'Lambda_c_op_s') / per_rep(c1, 'Lambda_c_op_s')) - 1.0
    assert k.shape == kp.shape == ll.shape == (5,)
    assert np.abs(k).max() <= 1e-6 and np.abs(kp).max() <= 1e-3 and np.abs(ll).max() <= 1e-2
    # decades of margin: measured 7e-16, 1.5e-6 and 1.9e-5
    assert np.abs(k).max() < 1e-9 and np.abs(kp).max() < 1e-4 and np.abs(ll).max() < 1e-3


# ------------------------------------------------------------ own recomputation

def _perron(a):
    """(root, right vector sum 1, left vector with u.v = 1) of a nonnegative
    matrix by numpy's dense eigensolver (the largest real root)."""
    w, vr = np.linalg.eig(a)
    i = int(np.argmax(w.real))
    wl, vl = np.linalg.eig(a.T)
    j = int(np.argmax(wl.real))
    v = np.abs(vr[:, i].real)
    u = np.abs(vl[:, j].real)
    return float(w[i].real), v / v.sum(), u / (u @ v)


def _own_blocks(root, seed: int, mesh: str) -> dict:
    """The pooled blocks of the unnormalized K0 of one replica from the P3
    export's matrices, by the orientation document's definition: production
    by type (type 0 = nu - sum of the delayed, clipped at 0; type f the
    delayed family f) per born type j, birth fractions from the destination
    row sums, K[g<-h][d, b] = sum_{j in h, i in g} prod[i, j, d, b] / s_h[b]."""
    z = np.load(root / EXPORTS / f'seed{seed}' / 'tfm_msre_matrices.npz')
    nu = z[f'{mesh}_bt_nu_fission_mean']
    de = z[f'{mesh}_bt_delayed_nu_fission_mean']
    mom = z[f'{mesh}_prompt_nu_fission_mom_mean']
    n_fam = de.shape[3]
    prompt = np.clip(nu - de.sum(axis=3), 0.0, None)            # (born j, d, b)
    prod = np.empty((n_fam + 1,) + nu.shape)
    prod[0] = prompt
    for f in range(n_fam):
        prod[f + 1] = de[..., f]
    row = prod.sum(axis=(1, 3))
    s = row / row.sum()
    sp, sd = s[0], s[1:].sum(axis=0)
    ip, idd = np.flatnonzero(sp > 0), np.flatnonzero(sd > 0)
    app = prod[0, 0][np.ix_(ip, ip)] / sp[ip][None, :]
    apd = prod[0, 1:].sum(axis=0)[np.ix_(ip, idd)] / sd[idd][None, :]
    adp = prod[1:, 0].sum(axis=0)[np.ix_(idd, ip)] / sp[ip][None, :]
    add = prod[1:, 1:].sum(axis=(0, 1))[np.ix_(idd, idd)] / sd[idd][None, :]
    t0 = np.where(mom[0] > 0, mom[1] / np.where(mom[0] > 0, mom[0], 1.0), 0.0)[np.ix_(ip, ip)]
    return {'pp': app, 'pd': apd, 'dp': adp, 'dd': add, 't0': t0,
            'k0': np.block([[app, apd], [adp, add]])}


def _rel(a, b):
    return abs(a / b - 1.0)


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_r97_scalars_recomputed_from_the_exports(mesh):
    """k, k_p, beta_prompt_method, l_eff and the W1 Schur root recomputed
    from the P3 exports' matrices (own assembly, numpy's eig), every replica
    of C1 and replica 1 of C2 (all five of C2 with MSRNOISE_MSRE_P9_FULL=1),
    against the native record: k, k_p and l_eff within 1e-12 relative
    (measured 5e-15, 5e-15, 6e-16); beta_prompt_method = 1 - k_p/k within
    1e-13 absolute (a difference of two numbers near 1: its relative
    difference is 6e-13 at most, 1e-12 would sit 1.7x from it); the Schur
    root of A_pp + A_pd (k I - A_dd)^-1 A_dp equals k (the W1 value, below
    1e-12)."""
    root = _need_all()
    seeds = range(1, 6) if (mesh == 'C1' or FULL) else (1,)
    for seed in seeds:
        if not readable_file(root / EXPORTS / f'seed{seed}' / 'tfm_msre_matrices.npz'):
            pytest.skip('the P3 exports (00runs/msre-p3-r1-exports-full) are absent')
    assert [lab.split(':')[1] for lab in wp(mesh)['labels']] == [f'seed{i}' for i in range(1, 6)]
    rec_k, rec_kp = per_rep(mesh, 'k'), per_rep(mesh, 'k_p')
    rec_b, rec_l = per_rep(mesh, 'beta_prompt_method'), per_rep(mesh, 'l_eff_s')
    for seed in seeds:
        i = seed - 1
        b = _own_blocks(root, seed, mesh)
        k, _, _ = _perron(b['k0'])
        kp, pv, ps = _perron(b['pp'])
        schur = b['pp'] + b['pd'] @ np.linalg.solve(k * np.eye(b['dd'].shape[0]) - b['dd'],
                                                    b['dp'])
        k_schur, _, _ = _perron(schur)
        l_eff = float(ps @ ((b['pp'] * b['t0']) @ pv) / (ps @ (b['pp'] @ pv)))
        assert _rel(k, rec_k[i]) < 1e-12, (seed, 'k')
        assert _rel(kp, rec_kp[i]) < 1e-12, (seed, 'k_p')
        assert _rel(l_eff, rec_l[i]) < 1e-12, (seed, 'l_eff')
        assert abs((1.0 - kp / k) - rec_b[i]) < 1e-13, (seed, 'beta_prompt_method')
        assert abs(k_schur / k - 1.0) < 1e-12, (seed, 'W1')
        assert 0.0 < kp < k and 0.0 < 1.0 - kp / k < 1.0
        # the stored W1 value is the same kind of number (below its limit)
        assert abs(wp(mesh)['identities']['per_replica'][wp(mesh)['labels'][i]]['W1'][
            'value']) < 1e-12


# ------------------------------------------------------------ R9.7 reported values

@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r97_scalar_statistics_and_relations(mesh, run):
    """R9.7: per scalar the replica mean, sd (ddof 1) and se (sd/sqrt 5) are
    the per-replica numbers' own; the pooled value is stored; the ratios
    k/k_p, (k/k_p)(1 - beta^op) - 1, alpha_rapid = -beta_prompt_method /
    (l_eff/k_p), l_eff/k_p and l_eff/Lambda_c^op hold between the per-replica
    scalars; k/k_p = 1/(1 - beta_prompt_method)."""
    _need_all()
    sc = wp(run)['scalars']
    for name, st in sc.items():
        if 'per_replica' not in st or any(v is None for v in st['per_replica']):
            continue
        v = np.array(st['per_replica'], dtype=float)
        assert st['R'] == 5
        if not name.startswith('k_d'):          # k_d: the pooled value where resolved (OQ-P8-5)
            assert st['point_estimate'] == 'replica mean', name
        assert np.isclose(st['mean'], v.mean(), rtol=1e-14, atol=0), name
        assert np.isclose(st['sd'], v.std(ddof=1), rtol=1e-12, atol=0), name
        assert np.isclose(st['se'], v.std(ddof=1) / np.sqrt(5), rtol=1e-12, atol=0), name
        if 'ifp' not in name and name != 'k_combined_ifp':    # the pooled operator has no IFP
            assert st['pooled'] is not None, name
    k, kp = per_rep(run, 'k'), per_rep(run, 'k_p')
    bp, bo = per_rep(run, 'beta_prompt_method'), per_rep(run, 'beta_op')
    le, lc = per_rep(run, 'l_eff_s'), per_rep(run, 'Lambda_c_op_s')
    assert np.allclose(per_rep(run, 'k_over_k_p'), k / kp, rtol=1e-14, atol=0)
    assert np.allclose(k / kp, 1.0 / (1.0 - bp), rtol=1e-13, atol=0)
    assert np.allclose(per_rep(run, 'k_over_k_p_times_one_minus_beta_op_minus_1'),
                       (k / kp) * (1.0 - bo) - 1.0, rtol=0, atol=1e-14)
    assert np.allclose(per_rep(run, 'Lambda_eff_rapid_s'), le / kp, rtol=1e-14, atol=0)
    assert np.allclose(per_rep(run, 'alpha_rapid_per_s'), -bp / (le / kp), rtol=1e-14, atol=0)
    assert np.allclose(per_rep(run, 'l_eff_over_Lambda_c_op'), le / lc, rtol=1e-14, atol=0)
    assert np.allclose(per_rep(run, 'alpha_op_per_s'), -bo * k / lc, rtol=1e-14, atol=0)
    assert np.allclose(per_rep(run, 'alpha_pk_per_s'), -bo / lc, rtol=1e-14, atol=0)
    assert np.allclose(per_rep(run, 'beta_prompt_method_over_beta_op_minus_1'),
                       bp / bo - 1.0, rtol=0, atol=1e-14)
    # k beside k_combined_ifp: both reported
    assert all(v is not None for v in sc['k_combined_ifp']['per_replica'])
    assert np.allclose(per_rep(run, 'k'), np.asarray(rec(run)[1]['k']), rtol=0, atol=0)


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r97_k_d_of_record_and_its_resolution(mesh, run):
    """R9.7 and the stops: k_d is defined in every replica (state sets equal)
    and on the pooled operator; the flag is resolved in every replica and
    pooled, so the k_d of record is the pooled value; the replica mean is
    reported beside it with the participation ratios."""
    _need_all()
    kd = wp(run)['k_d_resolution']
    reps = kd['per_replica']
    assert len(reps) == 5 and {r['defined'] for r in reps.values()} == {True}
    assert {r['resolved'] for r in reps.values()} == {True}
    assert kd['pooled']['defined'] is True and kd['pooled']['resolved'] is True
    assert kd['threshold_ratio'] == 0.5
    for r in reps.values():
        assert np.isclose(r['ratio'], r['participation_ratio_D'] / r['participation_ratio_P'],
                          rtol=1e-14, atol=0) and r['ratio'] >= 0.5
    sc = wp(run)['scalars']
    assert kd['of_record'] == sc['k_d']['pooled'] > 0
    assert 'pooled-matrix k_d' in kd['of_record_basis']
    assert np.isclose(sc['k_d']['mean'], np.mean(sc['k_d']['per_replica']), rtol=1e-14, atol=0)
    assert sc['k_d_over_k_p']['pooled'] == pytest.approx(kd['of_record'] / sc['k_p']['pooled'],
                                                         rel=1e-14)


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r97_informative_band_rederived_from_the_npz(mesh, run):
    """R9.7: the rapid_slow informative band re-derived from the npz: the
    strict 2 % / 0.02 rad rule on the replica means of wp5_rapid_slow_K
    against the primary K at the wp5 observables, every observable and
    point; the stored mask, spreads and the headline run from 0.01 rad/s
    (C2 to 501 rad/s, C1 to 631 rad/s: reported as a frequency)."""
    _need_all()
    m, z, _ = rec(run)
    mid, did = list(z['mode_ids']), list(z['detector_ids'])
    mi = [mid.index(x) for x in z['wp5_mode_ids']]
    di = [did.index(x) for x in z['wp5_detector_ids']]
    assert list(z['wp5_mode_ids']) == ['nu', 'src'] and list(z['wp5_detector_ids']) == [
        'births', 'production']
    kref = z['K'][:, :, di][:, :, :, mi].mean(axis=0)
    ks = z['wp5_rapid_slow_K'].mean(axis=0)
    q = ks / kref
    gain, phase = np.abs(np.abs(q) - 1.0), np.abs(np.angle(q))
    mask = ((gain < 0.02) & (phase < 0.02)).all(axis=(1, 2))
    assert np.array_equal(mask, z['wp5_informative'])
    assert np.allclose(z['wp5_gain_spread'], gain, rtol=1e-12, atol=0)
    assert np.allclose(z['wp5_phase_spread'], phase, rtol=1e-12, atol=0)
    om = z['omega']
    run_end = {'C2': 501.18723362727246, 'C1': 630.9573444801943}[mesh]
    n = {'C2': 48, 'C1': 49}[mesh]
    idx = np.flatnonzero(mask)
    assert idx.tolist() == list(range(n)) and om[idx[-1]] == run_end and om[0] == 0.01
    head = wp(run)['rapid_slow']['informative_band']['headline']
    assert head['run_rad_s'] == [0.01, run_end] and head['n_points'] == n
    assert head['anchor_rad_s'] == 0.01 and head['index_range'] == [0, n - 1]
    assert wp(run)['rapid_slow']['informative_band']['n_informative'] == n
    assert wp(run)['rapid_slow']['informative_band']['n_omega'] == 61
    assert wp(run)['rapid_slow']['informative_band']['also_within_rule_rad_s'] == []


@pytest.mark.parametrize('mesh', ['C2', 'C1'])
def test_r97_haswell_masks_and_scalars_against_the_native_ones(mesh):
    """R9.7 (reported): the informative masks of the Haswell run equal the
    native ones (no differing frequency), the three flavors' masks too; the
    scalars differ at roundoff only (k, k_p, l_eff to 1e-12 relative,
    beta_prompt_method to 1e-12 absolute)."""
    _need_all()
    _, z, _ = rec(mesh)
    _, zh, _ = rec(f'{mesh}_haswell')
    assert np.array_equal(z['wp5_informative'], zh['wp5_informative'])
    assert np.array_equal(z['wp5_flavor_informative'], zh['wp5_flavor_informative'])
    assert np.array_equal(z['wp5_informative_n_replicas'], zh['wp5_informative_n_replicas'])
    for name in ('k', 'k_p', 'l_eff_s', 'Lambda_c_op_s', 'beta_op'):
        assert np.abs(per_rep(f'{mesh}_haswell', name) / per_rep(mesh, name) - 1).max() < 1e-12
    assert np.abs(per_rep(f'{mesh}_haswell', 'beta_prompt_method')
                  - per_rep(mesh, 'beta_prompt_method')).max() < 1e-12


@pytest.mark.parametrize('mesh,run', MESH_RUNS)
def test_r97_flavors_and_intersection_with_the_claim_band(mesh, run):
    """R9.7: the two partial flavors and rapid_slow against PK(tfm_own) are
    reported; the intersection with C2's claim band (C2 only: C1 has no claim
    rule) is the pointwise AND of the informative and claimed masks, from
    the npz."""
    _need_all()
    m, z, _ = rec(run)
    rs = wp(run)['rapid_slow']
    assert set(rs['partial_flavors']) == {'rapid_slow_prompt_only', 'rapid_slow_delayed_only'}
    assert list(z['wp5_flavors']) == ['rapid_slow', 'rapid_slow_prompt_only',
                                      'rapid_slow_delayed_only']
    assert np.array_equal(z['wp5_flavor_informative'][0], z['wp5_informative'])
    for i, name in enumerate(['rapid_slow_prompt_only', 'rapid_slow_delayed_only'], start=1):
        flav = rs['partial_flavors'][name]
        assert flav['n_informative'] == int(z['wp5_flavor_informative'][i].sum())
    assert rs['vs_pk_own']['reported'] is not None
    inter = rs['intersection_with_claim_band']
    if mesh.startswith('C2'):
        both = z['wp5_informative'] & z['claim_claimed']
        assert inter['n_points'] == int(both.sum()) and inter['n_claimed'] == int(
            z['claim_claimed'].sum()) == 61
        assert inter['omega_rad_s'] == z['omega'][both].tolist()
    else:
        assert 'not applicable' in inter.get('status', '')


# ------------------------------------------------------------ R9.6 TRIGA unchanged

@pytest.mark.parametrize('case', ['A', 'R1'])
def test_r96_triga_reruns_equal_p8a_r2_but_the_source_hash(case):
    """R9.6: the TRIGA reruns equal 00runs/tfm_c/2026-11-05/p8a-r2 in every npz
    array bitwise except source_sha256, and reporting.wp5 is equal as JSON,
    with the solid-fuel label and the R1 headline of OQ-P8-4 (M3, M12)."""
    rels = [P9R1 / 'triga' / case / n for n in ('manifest.json', 'tfm_kernel.npz')] + [
        P8AR2_TRIGA / case / n for n in ('manifest.json', 'tfm_kernel.npz')]
    root = _need(*rels)
    new = load_npz(root / P9R1 / 'triga' / case / 'tfm_kernel.npz')
    old = load_npz(root / P8AR2_TRIGA / case / 'tfm_kernel.npz')
    assert set(new) == set(old)
    assert [k for k in old if not same(new[k], old[k])] == ['source_sha256']
    mn = json.loads((root / P9R1 / 'triga' / case / 'manifest.json').read_text())
    mo = json.loads((root / P8AR2_TRIGA / case / 'manifest.json').read_text())
    assert json.dumps(mn['reporting']['wp5'], sort_keys=True) == json.dumps(
        mo['reporting']['wp5'], sort_keys=True)
    assert mn['reporting']['wp5']['applicability'] == SOLID == mn['applicability']
    assert mn['reporting']['wp5']['rapid_slow']['headline'] == TRIGA_HEADLINE
    assert mn['case_sha256'] == mo['case_sha256'] and mn['physics_sha256'] == mo['physics_sha256']
    assert 'msr_static' not in json.dumps(mn)
