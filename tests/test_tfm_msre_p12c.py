"""TASK-20261012-04 P12c (card addendum 2026-11-22, C5, CF1-CF4): the deck-c3
cases ``configs/tfm/msre_c3_*.yaml`` and registers
``configs/tfm/registers/msre_c3*.yaml``.

Every expected value is this module's: the P12b pins below were hashed by the
test author from the P12b record directories (``00runs/msre-p12b-r1-*``, the
gate record ``00runs/tfm_msre/2026-11-23/p12b-r1/gate_record/``) and checked
against the run tree's ``SHA256SUMS``; the c2 file digests were taken from the
commit before P12c. Nothing is read from the implementer's tooling.

What is checked (default suite, no records needed):

1. Layout: nine c3 configs, each the counterpart of one c2 config; three c3
   registers, each the counterpart of one c2 register.
2. CF3: every c3 config loads with ``config.load_tfm_case``; every c2 config
   and register is byte-unchanged (sha256 pinned here).
3. CF1: each c3 config's resolved config (``load_tfm_case``, every key but
   ``description``) equals its c2 counterpart's with exactly these
   substitutions: ``name``, ``outputs.dir``; the replica exports (P3 ->
   P12b, by seed, path and npz sha256); the gate record (P3 -> P12b manifest
   ``8abde33f``; the id ``msre_gates_p3`` kept, so
   ``verification.identity.gate_record`` is unchanged); the delayed-column
   set (P7a -> P12b seeds 801, 802; set id ``p7a_c2`` -> ``p12b_c3``) wherever
   it appears (operator, variants, cross-mesh operator); the time-binned
   kernels (P10a -> P12b seeds 901, 902 per mesh; set ids ``p10a_ce_C<m>``
   -> ``p12b_ce_C<m>``) on the source and the cross-mesh binding; the
   register (path and the sha256 of the c3 file). The flow volume record,
   frequency grid, variants, regions, modes, detectors, reporting and every
   tolerance are therefore the c2 config's. ``physics_sha256`` differs from
   c2's (other pins) and the description names no c2 record.
4. CF2: each c3 register loads against its schema with the pin of every c3
   config that names it (``compare.load_register``); its entries keep c2's
   ids, match patterns, owners, status and next experiments in c2's order;
   no ``prompt-k`` entry; its name is the c3 name; its texts cite P12b's
   numbers (z = 1.334, 0.146 %, about 25 rad/s) wherever c2's cite P3's (z =
   0.682, 0.143 %, about 21 rad/s) and no P3 number is left.

Records tests (skip unless the gitignored records are found: the 00runs/ of
this tree, of a parent of a worktree, or ``$MSRNOISE_RUNS_ROOT``):

5. Every pinned file of every c3 config hashes to its pin; the replica
   manifests are deck c3 and are exactly what the gate record pins, in seed
   order; ``run_tfm``'s export opening (the P1 checks, the gate record's
   reader, the replica set) passes on them with no refusal and no warning;
   the gate record is of record with R6 reading "consistent" (hence no
   ``prompt-k`` entry) and the register numbers are the gate record's (R4 z,
   the refinement, beta/Lambda in 1e1..1e2); the DC kernels are deck c3,
   seeds 801 and 802; the time kernels are deck c3, seeds 901 and 902 on
   their mesh, not pilots; the P12b final record names the gate record and
   passes (the round-2 record of record, 1d73d396, and the round-1 record
   beside it). Every c2 pin still hashes to its file (the c2 records
   unchanged).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from pathlib import Path

import pytest
import yaml

from msrnoise import config as cfg
from msrnoise.tfm.compare import load_register

ROOT = Path(__file__).resolve().parents[1]
TFM = ROOT / 'configs' / 'tfm'
REG = TFM / 'registers'

CASES = ('C1', 'C1_binned', 'C2', 'C2_binned', 'dc_C2', 'flow_C1', 'flow_C2',
         'flow_C2_eigen', 'flow_C2_fine')
REGISTERS = ('', '_flow', '_binned')
NO_REGISTER = ('dc_C2', 'flow_C2_eigen', 'flow_C2_fine')

# c2 files at the commit before P12c (672c8e3f), sha256 of the bytes
C2_FILE_SHA256 = {
    'msre_c2_C1.yaml': 'e332e24de477b2dfee76ec33be134e0585f3dc6a9d8bad16a1016998164b3000',
    'msre_c2_C1_binned.yaml': 'ba0e9c1fc4983f20bff9be0ab81da2150ff3262808460cb75a4f33d258b9ca2b',
    'msre_c2_C2.yaml': 'e62caa7117b61725d5f111b7ddc8bad1baad6b4289ff69a628f230681271c7f1',
    'msre_c2_C2_binned.yaml': '25819fa2703856d47e7ac500b70bced63a4eb372d46a58d0ed88cc44bb98fa9f',
    'msre_c2_dc_C2.yaml': 'f855ae767b77511c06ace570741900717096c56d61050873268037fa54303bec',
    'msre_c2_flow_C1.yaml': '5f95a1d2707a0cacb8d113afd84497b3577021e53b253269d3ed749cc6c3f491',
    'msre_c2_flow_C2.yaml': 'e91a06d3858d4f76e9e331375235a83cf6dc6a88f650df9c2e6ba2f0edbce70a',
    'msre_c2_flow_C2_eigen.yaml': '0d827ff2e1c3b286ed0acad0d03b5368052d0098629abf3866bcaf9800786a21',
    'msre_c2_flow_C2_fine.yaml': 'd2c7fea26b663373b13f05276b7f77b095f6b7b2f6bab84fb371155d9bf5eee2',
    'registers/msre_c2.yaml': '72f1e54794c925e322bd099950aa3802b43ea5696bb02a948fad9392382bc183',
    'registers/msre_c2_flow.yaml': '5690aa275b56faf2c670dc039248bed1ff035af641a603fc8b8b3e88fa8b11ee',
    'registers/msre_c2_binned.yaml': '208e50db882eb2f89342f9f88bcaf79257b03436cb7f3b9f708718193a7d4fca',
}

R = '../../00runs/'
# P12b records (sha256 of the npz, of the gate record's manifest.json), hashed by the
# test author and equal to 00runs/msre-p12b-r1-meta/checks/SHA256SUMS
P12B_REPLICAS = {
    'seed1': '19e01c704385ecc2ef8f892896b055472ef88ca4cd731135a83b3cd97ea4e9ea',
    'seed2': '0eac7350da72e888994ee539d60e508b235add5c815c031c199045ebc23b88bd',
    'seed3': '9b6cc0c33b1e623faa88782045108fd260c0823cfc185495f90892b1d5fa9feb',
    'seed4': '89704c25631dd5e995a65d30022a257043c116d310208fd7be25610cf4beaac0',
    'seed5': '8017d8ad7970748106d39ed794fca3f5c17a174c6b33d7e5c8d55cf51dc7e472',
}
P12B_REPLICA_MANIFESTS = {      # sha256 of each export's manifest.json (gate record inputs)
    'seed1': '4119e208b2a69736dff5a0ee3fd0e2ae1e33404e05e26c500407689b56785f58',
    'seed2': '9bd744d6a122cdaf5c627018108dc5d0748127e9715305f52ed9159ab1774747',
    'seed3': '988662a044b980cbd24965ae603c9dd885e6b96a1f301198038714235486b0e0',
    'seed4': '9eb0cdaed134b71d621158666c83a4559ad4abebc9909db72da8d3c5324e02b0',
    'seed5': '33b2dd23fff4ee72115baf57ceb1990722b26d0b9c427701b308386d882581da',
}
P12B_GATE = ('tfm_msre/2026-11-23/p12b-r1/gate_record/manifest.json',
             '8abde33fc02c5fe57869cd78d2b9541c5d72e6f5707fee7e996a66ef0d16274b')
P12B_DC = {
    'seed801': '5d9e053c94f98698586dd770a5739d418bb2fb33028f57e3336d22b139b881cb',
    'seed802': 'd7931f7998e7219328f5323bb1216b29d6a1fa9328c37b597e473950879ac8b0',
}
P12B_TK = {
    'seed901_C1': '9b5a4ef2a18d8bb7d9475047dd77670bce77e6c59d961a37f4f3a36e9beb3269',
    'seed902_C1': 'f5b0a99da257f1da495ef68ede72d8213f9c9a4f43f8b8a6e24d60c248c73109',
    'seed901_C2': 'e6d54da0d6f5de9186aa546e57e2de88cc14306fa93d9c208226d6df0fbb0112',
    'seed902_C2': '905dbe72a80f81fc97ec8f13574fee9b0726912416068afdf9363d9d84d38551',
}
# the P12b final record of record (round 2, adds TK5 and the notes; REV-b5f2c3f-01) and the
# round-1 record kept beside it; both name the gate record and pass
P12B_FINAL = ('tfm_msre/2026-11-23/p12b-final/p12b_record-r2.json',
              '1d73d3964b51e2d21bcf32e611a078c40a9e16a140d309fb8d031f5fd0bee6dc')
P12B_FINAL_R1 = ('tfm_msre/2026-11-23/p12b-final/p12b_record.json',
                 '23bced73717e2490636df84fe88e21e2073ebdd2b63ff380148bc91f0eb18c4b')

# c2 pinned path -> c3 (path, sha256): the only allowed pin substitutions
PIN_MAP = {R + f'msre-p3-r1-exports-full/{s}': (R + f'msre-p12b-r1-exports/{s}', h)
           for s, h in P12B_REPLICAS.items()}
PIN_MAP[R + 'tfm_msre/2026-10-20/p3-r1/gate_record/manifest.json'] = (R + P12B_GATE[0],
                                                                     P12B_GATE[1])
PIN_MAP.update({R + f'msre-p7a-r1-exports/{s}': (R + f'msre-p12b-r1-dc-exports/{s}', h)
                for s, h in P12B_DC.items()})
PIN_MAP.update({R + f'msre-p10a-r1-exports/{s}': (R + f'msre-p12b-r1-tk-exports/{s}', h)
                for s, h in P12B_TK.items()})
SET_IDS = {'p7a_c2': 'p12b_c3', 'p10a_ce_C1': 'p12b_ce_C1', 'p10a_ce_C2': 'p12b_ce_C2'}
GATE_ID = 'msre_gates_p3'


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _c2(case):
    return TFM / f'msre_c2_{case}.yaml'


def _c3(case):
    return TFM / f'msre_c3_{case}.yaml'


_LOADED: dict = {}


def _load(path: Path) -> dict:
    if path not in _LOADED:
        _LOADED[path] = cfg.load_tfm_case(path)
    return copy.deepcopy(_LOADED[path])


def _expected_c3(node, case):
    """The c2 resolved node with this module's substitutions applied."""
    if isinstance(node, list):
        return [_expected_c3(v, case) for v in node]
    if not isinstance(node, dict):
        return node
    out = {SET_IDS.get(k, k): _expected_c3(v, case) for k, v in node.items()}
    if 'path' in node and node['path'] in PIN_MAP and 'sha256' in node:
        new_path, new_sha = PIN_MAP[node['path']]
        out['path'], out['sha256'] = new_path, new_sha
        if 'resolved_path' in node:
            out['resolved_path'] = str((TFM / new_path).resolve())
    if 'path' in node and re.fullmatch(r'registers/msre_c2(_flow|_binned)?\.yaml', str(node['path'])):
        new_path = node['path'].replace('msre_c2', 'msre_c3')
        out['path'], out['sha256'] = new_path, _sha(TFM / new_path)
        if 'resolved_path' in node:
            out['resolved_path'] = str((TFM / new_path).resolve())
    if out.get('id') in SET_IDS and ('replicas' in node or 'kernels' in node):
        out['id'] = SET_IDS[out['id']]
    return out


def _expected_from_c2(case) -> dict:
    a = _load(_c2(case))
    for k in ('source_path', 'sha256', 'physics_sha256'):
        a.pop(k)
    a['resolved_config'].pop('description', None)
    exp = _expected_c3(a, case)
    for d in (exp, exp['resolved_config']):
        d['name'] = f'msre_c3_{case}'
        d['outputs'] = dict(d['outputs'], dir=f'00runs/tfm_msre/msre_c3_{case}')
    return exp


def _actual_c3(case) -> dict:
    b = _load(_c3(case))
    for k in ('source_path', 'sha256', 'physics_sha256'):
        b.pop(k)
    b['resolved_config'].pop('description', None)
    return b


def _flat(d, p=''):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _flat(v, f'{p}.{k}' if p else str(k))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _flat(v, f'{p}[{i}]')
    else:
        yield p, d


def _diff(a, b) -> list:
    fa, fb = dict(_flat(a)), dict(_flat(b))
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, '<absent>') != fb.get(k, '<absent>'))


# ================================================================== 1. layout

def test_layout_nine_cases_three_registers():
    """P12c's own files, by name: the nine c3 cases and three c3 registers
    exist, each beside its c2 mirror. Later c3 files (e.g. P5c's h cases and
    registers) are not P12c's and are allowed. P12c's pattern is the c2 mirror:
    the c2 history is exactly the nine cases and three registers (a new
    msre_c2_* file fails), and every c3 file or register with a c2 mirror is
    one of P12c's (REV-7ba1f99-03)."""
    c3 = sorted(f'msre_c3_{c}.yaml' for c in CASES)
    c2 = sorted(n.replace('c3', 'c2') for n in c3)
    r3 = sorted(f'msre_c3{s}.yaml' for s in REGISTERS)
    r2 = sorted(n.replace('c3', 'c2') for n in r3)
    for n in c3 + c2:
        assert (TFM / n).is_file(), n
    for n in r3 + r2:
        assert (REG / n).is_file(), n
    assert sorted(p.name for p in TFM.glob('msre_c2_*.yaml')) == c2
    assert sorted(p.name for p in REG.glob('msre_c2*.yaml')) == r2
    mirrored = sorted(p.name for p in TFM.glob('msre_c3_*.yaml')
                      if (TFM / p.name.replace('msre_c3_', 'msre_c2_', 1)).exists())
    assert mirrored == c3
    mirrored_reg = sorted(p.name for p in REG.glob('msre_c3*.yaml')
                          if (REG / p.name.replace('msre_c3', 'msre_c2', 1)).exists())
    assert mirrored_reg == r3


# ================================================================== 2. CF3

@pytest.mark.parametrize('case', CASES)
def test_c3_config_loads(case):
    c = _load(_c3(case))
    assert c['name'] == f'msre_c3_{case}'
    assert c['source_kind'] == 'exports'


@pytest.mark.parametrize('rel', sorted(C2_FILE_SHA256))
def test_c2_files_byte_unchanged(rel):
    assert _sha(TFM / rel) == C2_FILE_SHA256[rel]


def _register_of(c):
    return (c.get('reporting') or {}).get('register')


@pytest.mark.parametrize('case', CASES)
def test_c2_config_register_pin_matches_c2_register(case):
    reg = _register_of(_load(_c2(case)))
    if reg is None:                     # the dc and eigen-column cases pin no register
        assert case in NO_REGISTER
        return
    assert C2_FILE_SHA256[reg['path']] == reg['sha256']


# ================================================================== 3. CF1

@pytest.mark.parametrize('case', CASES)
def test_c3_equals_c2_but_listed_keys(case):
    """Key by key after load_tfm_case: c3 = c2 with the module's substitutions."""
    exp, got = _expected_from_c2(case), _actual_c3(case)
    assert _diff(exp, got) == []
    assert exp == got


@pytest.mark.parametrize('case', CASES)
def test_c3_differs_from_c2_only_where_listed(case):
    """The differing keys are exactly the allowed classes (a record as P11c's
    derive): every one is name, outputs.dir, a pinned path/sha256 (or its
    resolved path), a set id, or the register."""
    a, b = _actual_c3(case), _load(_c2(case))
    for k in ('source_path', 'sha256', 'physics_sha256'):
        b.pop(k)
    b['resolved_config'].pop('description', None)
    allowed = re.compile(r'(^|\.)(name|outputs\.dir|path|resolved_path|sha256|id)$')
    keys = [k for k in _diff(b, a) if not k.startswith('delayed_columns_sets.')]
    assert keys, 'a c3 config identical to c2'
    bad = [k for k in keys if not allowed.search(k)]
    assert bad == []
    # no pin is left at c2's value: every c2 pin sha256 is absent from the c3 config
    c2_shas = {v for k, v in _flat(b) if k.endswith('sha256') and 'volume_record' not in k}
    c3_shas = {v for k, v in _flat(a) if k.endswith('sha256')}
    assert c2_shas & c3_shas == set()


@pytest.mark.parametrize('case', CASES)
def test_c3_pins_are_p12b(case):
    c = _load(_c3(case))
    src = c['source']
    assert [(r['id'], r['path'], r['sha256']) for r in src['replicas']] == [
        (s, R + f'msre-p12b-r1-exports/{s}', h) for s, h in P12B_REPLICAS.items()]
    assert [(g['id'], g['path'], g['sha256']) for g in src['gate_records']] == [
        (GATE_ID, R + P12B_GATE[0], P12B_GATE[1])]
    ident = (c.get('verification') or {}).get('identity')
    if ident is not None:
        assert ident['gate_record'] == GATE_ID
    sets = []
    for k, v in _flat(c):
        if k.endswith('.path') and isinstance(v, str) and v.startswith(R):
            sets.append(v)
    allowed_prefix = (R + 'msre-p12b-r1-exports/', R + 'msre-p12b-r1-dc-exports/',
                      R + 'msre-p12b-r1-tk-exports/', R + P12B_GATE[0],
                      R + 'tfm_msre/2026-10-14/p1-r2/volumes')
    assert sets and all(v.startswith(allowed_prefix) for v in sets), sets


@pytest.mark.parametrize('case', [c for c in CASES if c.startswith(('dc_', 'flow_'))
                                  and c != 'flow_C2_eigen'])
def test_c3_delayed_columns_are_p12b_801_802(case):
    c = _load(_c3(case))
    dc = c['operator']['delayed_columns']
    assert dc['id'] == 'p12b_c3'
    assert [(k['id'], k['path'], k['sha256']) for k in dc['replicas']] == [
        (s, R + f'msre-p12b-r1-dc-exports/{s}', h) for s, h in P12B_DC.items()]
    cm = ((c.get('reporting') or {}).get('cross_mesh') or {}).get('operator') or {}
    if 'delayed_columns' in cm:                 # the cross mesh: same set and kernels
        assert {k: v for k, v in cm['delayed_columns'].items() if k != 'mesh'} == {
            k: v for k, v in dc.items() if k != 'mesh'}
    for v in c.get('variants', []):
        if v.get('delayed_columns') is not None:
            assert v['delayed_columns'] == dc, v['id']
    assert set(c['delayed_columns_sets']) == {'p12b_c3'}


def test_c3_eigen_flow_case_has_no_delayed_columns():
    c = _load(_c3('flow_C2_eigen'))
    assert 'delayed_columns' not in c['operator']
    assert 'delayed_columns_sets' not in c


@pytest.mark.parametrize('mesh', ['C1', 'C2'])
def test_c3_binned_kernels_are_p12b_901_902(mesh):
    c = _load(_c3(f'{mesh}_binned'))
    fs = c['source']['fixed_source']
    assert fs['id'] == f'p12b_ce_{mesh}'
    assert [(k['path'], k['sha256']) for k in fs['replicas']] == [
        (R + f'msre-p12b-r1-tk-exports/seed{s}_{mesh}', P12B_TK[f'seed{s}_{mesh}'])
        for s in (901, 902)]
    if mesh == 'C2':
        x = c['reporting']['cross_mesh']['fixed_source']
        assert x['id'] == 'p12b_ce_C1'
        assert [(k['path'], k['sha256']) for k in x['replicas']] == [
            (R + f'msre-p12b-r1-tk-exports/seed{s}_C1', P12B_TK[f'seed{s}_C1'])
            for s in (901, 902)]


@pytest.mark.parametrize('case', CASES)
def test_c3_register_pin_is_the_c3_file(case):
    reg, reg2 = _register_of(_load(_c3(case))), _register_of(_load(_c2(case)))
    if reg2 is None:
        assert reg is None
        return
    sfx = '_flow' if case.startswith('flow') else '_binned' if 'binned' in case else ''
    assert reg2['path'] == f'registers/msre_c2{sfx}.yaml'
    assert reg['path'] == f'registers/msre_c3{sfx}.yaml'
    assert reg['sha256'] == _sha(REG / f'msre_c3{sfx}.yaml')
    assert reg['require_registered'] is True


@pytest.mark.parametrize('case', CASES)
def test_c3_physics_hash_differs_and_description_is_c3(case):
    a, b = _load(_c2(case)), _load(_c3(case))
    assert a['physics_sha256'] != b['physics_sha256']
    raw = yaml.safe_load(_c3(case).read_text())
    for bad in ('deck c2', 'P3 exports', 'P7a', 'P10a', 'msre_c2_'):
        assert bad not in raw.get('description', ''), bad


def test_c3_physics_hash_is_c2_physics_with_p12b_pins(tmp_path):
    """physics_sha256 excludes names, ids and paths: the c2 YAML with only its
    pinned sha256 replaced by P12b's hashes to the c3 physics."""
    sha_map = {}
    for old_path, (_, new_sha) in PIN_MAP.items():
        sha_map[old_path] = new_sha
    for case in CASES:
        raw = yaml.safe_load(_c2(case).read_text())

        def sub(node):
            if isinstance(node, list):
                return [sub(v) for v in node]
            if isinstance(node, dict):
                o = {k: sub(v) for k, v in node.items()}
                if node.get('path') in sha_map and 'sha256' in node:
                    o['sha256'] = sha_map[node['path']]
                return o
            return node
        d = tmp_path / case
        d.mkdir()
        p = d / 'case.yaml'
        p.write_text(yaml.safe_dump(sub(raw), sort_keys=False))
        assert cfg.load_tfm_case(p)['physics_sha256'] == _load(_c3(case))['physics_sha256'], case


# ================================================================== 4. CF2

def _reg(name):
    return yaml.safe_load((REG / f'{name}.yaml').read_text())


@pytest.mark.parametrize('sfx', REGISTERS)
def test_c3_register_loads_against_schema_with_its_pins(sfx):
    regs = [_register_of(_load(_c3(c))) for c in CASES]
    pins = [r['sha256'] for r in regs if r and r['path'] == f'registers/msre_c3{sfx}.yaml']
    assert len(pins) >= 2, sfx              # each register serves a C2 and a C1 case
    for pin in pins:
        reg = load_register(REG / f'msre_c3{sfx}.yaml', pin)
        assert reg.name == f'msre_c3{sfx}'
        assert [e['id'] for e in reg.entries] == [e['id'] for e in _reg(f'msre_c2{sfx}')['entries']]


@pytest.mark.parametrize('sfx', REGISTERS)
def test_c3_register_keeps_c2_ids_patterns_owners(sfx):
    a, b = _reg(f'msre_c2{sfx}'), _reg(f'msre_c3{sfx}')
    assert b['name'] == f'msre_c3{sfx}'
    keep = ('id', 'match', 'owner', 'status', 'next_experiment')
    assert [{k: e.get(k) for k in keep} for e in b['entries']] == [
        {k: e.get(k) for k in keep} for e in a['entries']]
    assert set(b) == set(a)
    for ea, eb in zip(a['entries'], b['entries']):
        assert set(eb) == set(ea), ea['id']


@pytest.mark.parametrize('sfx', REGISTERS)
def test_c3_register_has_no_prompt_k_entry(sfx):
    ids = [e['id'] for e in _reg(f'msre_c3{sfx}')['entries']]
    assert not [i for i in ids if 'prompt' in i.lower()]
    assert not [e for e in _reg(f'msre_c3{sfx}')['entries']
                if 'prompt' in e['cause_hypothesis'].lower()
                and 'k' == (e['match'].get('observable') or '')]


C2_NUMBERS = {'z = 0.682': 'z = 1.334', '0.143 %': '0.146 %', 'about 21 rad/s': 'about 25 rad/s'}


@pytest.mark.parametrize('sfx', REGISTERS)
def test_c3_register_texts_cite_p12b_numbers(sfx):
    a, b = _reg(f'msre_c2{sfx}'), _reg(f'msre_c3{sfx}')
    fields = ('cause_hypothesis', 'notes', 'next_experiment')
    n_cited = 0
    for ea, eb in zip(a['entries'], b['entries']):
        for f in fields:
            ta, tb = ' '.join(str(ea.get(f, '')).split()), ' '.join(str(eb.get(f, '')).split())
            for old, new in C2_NUMBERS.items():
                assert old not in tb, (eb['id'], f, old)
                if old in ta:
                    assert new in tb, (eb['id'], f, new)
                    n_cited += 1
            assert 'P3 R4:' not in tb and 'P3 R4 gates' not in tb and 'P3 R4 refinement' not in tb
    assert n_cited >= 4
    desc = ' '.join(str(b.get('description', '')).split())
    assert 'deck c3' in desc and 'deck c2' not in desc and 'P3 exports' not in desc


# ================================================================== 5. records

def _records_root():
    """$MSRNOISE_RUNS_ROOT, else <tree>/00runs, else the 00runs/ above a
    worktree or scratch tree; None if the P12b records are absent."""
    cands = []
    if os.environ.get('MSRNOISE_RUNS_ROOT'):
        cands.append(Path(os.environ['MSRNOISE_RUNS_ROOT']))
    cands.append(ROOT / '00runs')
    cands += [p for p in ROOT.parents if p.name == '00runs']
    need = [P12B_GATE[0], P12B_FINAL[0], P12B_FINAL_R1[0], 'msre-p12b-r1-meta/checks/SHA256SUMS']
    need += [f'msre-p12b-r1-exports/{s}/manifest.json' for s in P12B_REPLICAS]
    need += [f'msre-p12b-r1-dc-exports/{s}/manifest.json' for s in P12B_DC]
    need += [f'msre-p12b-r1-tk-exports/{s}/manifest.json' for s in P12B_TK]
    return next((c for c in cands if all((c / n).is_file() for n in need)), None)


@pytest.fixture(scope='module')
def records():
    r = _records_root()
    if r is None:
        pytest.skip('the P12b records (gitignored 00runs/) are absent')
    return r


_HASHES: dict = {}


def _rec_sha(p: Path) -> str:
    if p not in _HASHES:
        _HASHES[p] = _sha(p)
    return _HASHES[p]


def _on_records(records: Path, rel: str) -> Path:
    assert rel.startswith(R), rel
    return records / rel[len(R):]


def _pin_file(records, item, kind):
    d = _on_records(records, item['path'])
    if kind == 'gate':
        return d
    name = {'replica': 'tfm_msre_matrices.npz', 'dc': 'tfm_msre_delayed_columns.npz',
            'tk': 'tfm_msre_time_kernel.npz'}[kind]
    return d / name


def _pins(c):
    """(kind, item) of every pinned input of a resolved case (volume records aside)."""
    out = [('replica', r) for r in c['source']['replicas']]
    out += [('gate', g) for g in c['source']['gate_records']]
    for fs in (c['source'].get('fixed_source'),
               ((c.get('reporting') or {}).get('cross_mesh') or {}).get('fixed_source')):
        if fs:
            out += [('tk', k) for k in fs['replicas']]
    ops = [c['operator']] + list(c.get('variants', []))
    ops.append(((c.get('reporting') or {}).get('cross_mesh') or {}).get('operator') or {})
    for op in ops:
        if op.get('delayed_columns'):
            out += [('dc', k) for k in op['delayed_columns']['replicas']]
    return out


def test_records_p12b_pins_equal_run_tree_sums(records):
    sums = {}
    for line in (records / 'msre-p12b-r1-meta/checks/SHA256SUMS').read_text().splitlines():
        h, _, name = line.partition('  ')
        sums[name] = h
    for s, h in P12B_REPLICAS.items():
        assert sums[f'c3/exports/{s}/tfm_msre_matrices.npz'] == h
    for s, h in P12B_DC.items():
        assert sums[f'c3/dc/exports/{s}/tfm_msre_delayed_columns.npz'] == h
    for s, h in P12B_TK.items():
        assert sums[f'c3/tk/exports/{s}/tfm_msre_time_kernel.npz'] == h
    assert sums['c3/gate_record/manifest.json'] == P12B_GATE[1]


@pytest.mark.parametrize('case', CASES)
def test_records_every_c3_pin_verifies(records, case):
    c = _load(_c3(case))
    pins = _pins(c)
    assert pins
    for kind, item in pins:
        assert _rec_sha(_pin_file(records, item, kind)) == item['sha256'], (kind, item['path'])
    for kind, item in pins:
        if kind == 'gate':
            continue
        man = json.loads((_on_records(records, item['path']) / 'manifest.json').read_text())
        assert man['deck_label'] == 'c3'
        assert man['of_record'] is True
        npz = _pin_file(records, item, kind).name
        if kind == 'tk':
            assert (man['kernel_export']['file'], man['kernel_export']['sha256']) == (
                npz, item['sha256'])
        else:
            assert man['artifacts_sha256'][npz] == item['sha256']
        if kind == 'dc':
            assert man['settings']['seed'] in (801, 802)
            assert f"seed{man['settings']['seed']}" == Path(item['path']).name
        if kind == 'tk':
            assert man['pilot'] is False
            assert man['settings']['seed'] in (901, 902)
            assert Path(item['path']).name == f"seed{man['settings']['seed']}_{man['mesh_key']}"


def test_records_gate_record_pins_the_c3_replicas(records):
    gm = json.loads((records / P12B_GATE[0]).read_text())
    assert _rec_sha(records / P12B_GATE[0]) == P12B_GATE[1]
    assert gm['kind'] == 'msre_gates_v1' and gm['of_record'] is True
    assert gm['deck_label'] == 'c3'
    pinned = list(gm['inputs']['exports'].values())
    got = [_rec_sha(records / f'msre-p12b-r1-exports/{s}/manifest.json') for s in P12B_REPLICAS]
    assert got == list(P12B_REPLICA_MANIFESTS.values())
    assert pinned == got
    for rel, pin in (P12B_FINAL, P12B_FINAL_R1):
        fin = json.loads((records / rel).read_text())
        assert _rec_sha(records / rel) == pin, rel
        assert fin['pass'] is True
        assert fin['gate_record']['manifest_sha256'] == P12B_GATE[1]
        assert sorted(fin['DC']) == ['801', '802']


def test_records_run_tfm_opens_c3_exports_and_gate_record(records):
    """run_tfm's own opening of an exports case (P1 checks, the gate record's
    reader, the replica set) on msre_c3_C2's pins: no refusal, no warning."""
    from msrnoise.workflows.run_tfm import _open_exports
    c = _load(_c3('C2'))
    for r in c['source']['replicas']:
        r['resolved_path'] = str(_on_records(records, r['path']))
    for g in c['source']['gate_records']:
        g['resolved_path'] = str(_on_records(records, g['path']))
    _, gates, inputs, labels = _open_exports(c)
    assert len(labels) == 5
    rec = gates[0].record.to_dict()
    assert rec['refused'] is False and rec['warnings'] == []
    assert rec['subject']['of_record'] is True
    rs = inputs['replica_set']
    assert rs['refused'] is False and rs['warnings'] == []
    assert [r['manifest_sha256'] for r in inputs['replicas']] == list(P12B_REPLICA_MANIFESTS.values())


def test_records_register_numbers_and_no_prompt_k(records):
    g = json.loads((records / P12B_GATE[0]).parent.joinpath('analysis/gates.json').read_text())
    a = json.loads((records / P12B_GATE[0]).parent.joinpath('analysis/analysis.json').read_text())
    assert g['R6_prompt_k']['evaluated'] is True
    assert g['R6_prompt_k']['reading'] == 'consistent'
    assert abs(g['R6_prompt_k']['difference']) <= g['R6_prompt_k']['bound']
    z = f"z = {g['R4_lambda']['z_abs']:.3f}"
    ref = f"{100 * g['R4_refinement']['value']:.3f} %"
    bl = a['aggregates']['beta_IFP']['mean'] / a['aggregates']['lambda_IFP_s']['mean']
    assert 1.0e1 < bl < 1.0e2                         # band patterns unchanged
    about = f'about {round(bl)} rad/s'
    assert (z, ref, about) == tuple(C2_NUMBERS.values())
    for sfx in REGISTERS:
        b = _reg(f'msre_c3{sfx}')
        assert 'prompt-k' not in [e['id'] for e in b['entries']]
        txt = ' '.join(' '.join(str(e.get(f, '')).split()) for e in b['entries']
                       for f in ('cause_hypothesis', 'notes'))
        assert z in txt and ref in txt and about in txt
        assert math.isclose(round(bl, 1), 25.1)


@pytest.mark.parametrize('case', CASES)
def test_records_c2_pins_unchanged(records, case):
    c = _load(_c2(case))
    for kind, item in _pins(c):
        p = _pin_file(records, item, kind)
        if not p.is_file():
            pytest.skip(f'c2 record absent: {p}')
        assert _rec_sha(p) == item['sha256'], (kind, item['path'])
