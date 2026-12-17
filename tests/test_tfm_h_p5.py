"""TASK-20261121-03 P5c (paper-H, card A1.9.14.4): the cases of record and their
registers, CH-1..CH-4.

New files (commit ``18180e0f`` on master ``85bfaeb5``): ``configs/tfm/triga_h_R1.yaml``,
``triga_h_A.yaml``, ``triga_p3_R1_sd1.yaml``, ``msre_c3_h_C2.yaml``, ``msre_c3_h_C1.yaml``,
``msre_c3_flow_h_C2.yaml``, ``msre_c3_flow_h_C1.yaml``, ``msre_c3_flow_transit_C2.yaml`` and
the registers ``configs/tfm/registers/triga_h.yaml``, ``msre_c3_h.yaml``,
``msre_c3_flow_h.yaml``.

Every expected value is this module's. The pins below were hashed by the test author
from the owl records (the npz of each export, each kernel npz, each source.h5 of the P4
kernel runs, the step-AR ``analysis.json``, the T5 cluster build record, the P3-M gate
record manifest); the base-file digests from ``git show 85bfaeb5:<path>``. The expected
new configs are built here from the base files by the card's change table (and the owner's
ruling of 2026-11-25 that drops the TRIGA ``blind`` grouping variant and its grouping
systematic entry); nothing is read from the implementer's tooling or records.

Default suite (no records needed):

1. Layout: the eight configs and three registers exist; the six base configs and three
   base registers are byte-unchanged (pinned sha256 of the ``85bfaeb5`` files).
2. CH-1, raw: each new config's YAML equals the expected one (base plus the listed
   changes), ``description`` aside; the differing keys fall exactly in the case's listed
   key classes (an unlisted difference or a listed class without a difference fails).
3. CH-1, resolved: ``config.load_tfm_case`` of the new config equals that of the expected
   YAML (staged beside it), ``physics_sha256`` included; the resolved key classes are the
   listed ones. Without the records the two TRIGA h cases are loaded with a stub identity
   analysis in both files (the loader reads that file at load).
4. The blind drop: present in both base TRIGA cases (variant and grouping systematic),
   absent from both h cases; the loader refuses it beside ``born: prompt``.
5. CH-2: every register loads with the pin of every config naming it; ``triga_h`` = the
   23 ids and match patterns of ``triga_p3`` in order, then the R-5 family-5 entry, then
   new ids only; ``msre_c3_h``/``msre_c3_flow_h`` = the ids, patterns and owners of
   ``msre_c3``/``msre_c3_flow`` in order, with R4 z 1.578 wherever the base quotes P12b's
   1.334 and the refinement 0.146 %.
6. The transit scan: five variants appended after the base's, each the base's
   ``n0_dulla`` with ``tau_core_s`` 7.684, 8.0, 8.8, 9.1, 10.0 at ``tau_circuit_s`` 25.2.
7. (CH-4, the commit's file list, was a git-history check: removed, TASK-20261130-01 P5;
   it stays at ``refs/test-trim/pre-p5``.)

Records tests (skip, naming ``00runs/``, unless the gitignored records are found in this
tree, the main checkout of a linked worktree, or ``$MSRNOISE_P5C_RECORDS_ROOT``): every
new and base config loads with every pin verifying (small files hashed; an export's npz
against the sha256 its manifest records, or hashed in full with
``MSRNOISE_P5C_HASH_RECORDS=1``); the TRIGA replicas are the analysis's 20 run exports
by manifest sha256; FS_1..FS_4 are four independent sources over disjoint fifths of the
20 replicas, A and R1 of one run sharing statepoint and source; the MSRE replicas are
the P3-M gate record's 20 exports; the register numbers are the gate record's.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
from pathlib import Path

import pytest
import yaml

from msrnoise import config
from msrnoise.config import ConfigError
from msrnoise.tfm import compare

from path_probe import readable_dir, readable_file
from support_tfm import _classes, _flat, _pinned, _real_roots, _sha_file

ROOT = Path(__file__).resolve().parents[1]
TFM = ROOT / 'configs' / 'tfm'
REG = TFM / 'registers'
RECORDS_ENV = 'MSRNOISE_P5C_RECORDS_ROOT'
HASH_ENV = 'MSRNOISE_P5C_HASH_RECORDS'
R = '../../00runs/'

# ------------------------------------------------------------------ the change table

NEW_BASE = {
    'triga_h_R1': 'triga_p3_R1',
    'triga_h_A': 'triga_p3_A',
    'triga_p3_R1_sd1': 'triga_p3_R1',
    'msre_c3_h_C2': 'msre_c3_C2',
    'msre_c3_h_C1': 'msre_c3_C1',
    'msre_c3_flow_h_C2': 'msre_c3_flow_C2',
    'msre_c3_flow_h_C1': 'msre_c3_flow_C1',
    'msre_c3_flow_transit_C2': 'msre_c3_flow_C2',
}
CASES = sorted(NEW_BASE)
TRIGA_H = ('triga_h_R1', 'triga_h_A')
NEW_REGISTERS = ('triga_h.yaml', 'msre_c3_h.yaml', 'msre_c3_flow_h.yaml')
REGISTER_BASE = {'triga_h.yaml': 'triga_p3.yaml', 'msre_c3_h.yaml': 'msre_c3.yaml',
                 'msre_c3_flow_h.yaml': 'msre_c3_flow.yaml'}
CASE_REGISTER = {'triga_h_R1': 'triga_h.yaml', 'triga_h_A': 'triga_h.yaml',
                 'msre_c3_h_C2': 'msre_c3_h.yaml', 'msre_c3_h_C1': 'msre_c3_h.yaml',
                 'msre_c3_flow_h_C2': 'msre_c3_flow_h.yaml',
                 'msre_c3_flow_h_C1': 'msre_c3_flow_h.yaml'}

# base files at 85bfaeb5 (git show 85bfaeb5:<path> | sha256sum)
BASE_FILE_SHA256 = {
    'triga_p3_R1.yaml': '054d03419aa5425da9ea3a4e4aaccbb14ca7a495f2ae7ba7a5101e3556ddb2d8',
    'triga_p3_A.yaml': '43045de217d0c5327950f036c4f55b64ff3c8a812a2f60f1c04792086a4a5a55',
    'msre_c3_C2.yaml': '03524c7f610f15222b98969d7d9c2f90a03e3a6e9616c4d478a3be3d301dccde',
    'msre_c3_C1.yaml': '682aa01d769b655eb6ce7106e6d80dc0e90d0487e6fa4b8f29a18f58ad515956',
    'msre_c3_flow_C2.yaml': '84f3effca50762eeccfa066d33b999991d464f693acc4a8b55fecde2223a2e09',
    'msre_c3_flow_C1.yaml': '99b5fd2eed027bb2665321e23c1f61f9656cf402cdfac0479ec473e2aa4c402c',
    'registers/triga_p3.yaml': '48fc20ea31a1f47adf6f67d6deedbc6028ee2f512d216f2b2b2e1ffa92b72c7f',
    'registers/msre_c3.yaml': 'f6f50126b3897e0d7497cc1b764c650340af0abb8bea2a895d5e69af29868aee',
    'registers/msre_c3_flow.yaml': 'eea62c4dadb0f64618766d6d24cc73170e1dcc7df2cc2b166f95276842587c12',
}

# the 20 P3 run exports (TRIGA; sha256 of tfm_b_matrices.npz, hashed by the test author);
# seeds 2 and 16-20 are the round-2 exports
TRIGA_REPLICAS = [
    (1, 'TASK-20261121-03-P3t-s01-export-2026-11-23', '51efc2975f7b3d0d12610e1a44bc609301adc614ee4c3d96478dde7168709aa8'),
    (2, 'TASK-20261121-03-P3t-r2-s02-export-2026-11-24', 'dd249fa0fb8270cfeb7afeb301e2db850f6915e7f60cc56aaf9bf1eb9523d397'),
    (3, 'TASK-20261121-03-P3t-s03-export-2026-11-23', 'b62287708193faff088085f0c8f6a50f820b18c83be6ba093c3e71c59ace95f1'),
    (4, 'TASK-20261121-03-P3t-s04-export-2026-11-23', '47be6e310eb7b90c9dba2b219fe6aab24068e043c19dab327343e4af6585560a'),
    (5, 'TASK-20261121-03-P3t-s05-export-2026-11-23', 'b59c335fa1fd20e8762d576f6517270301c53e5e36e38779f9c657f2580ecdb1'),
    (6, 'TASK-20261121-03-P3t-s06-export-2026-11-23', 'a760b2da3ae16c0547f1548d3116349e3cbed96b7d999ab7c4087d34655790ee'),
    (7, 'TASK-20261121-03-P3t-s07-export-2026-11-23', '20ceb54f5e207731005122047550500504fad984f6850a66f3a41f1b6b3c4d1c'),
    (8, 'TASK-20261121-03-P3t-s08-export-2026-11-23', '1e88aaa4e4ad8acc85e3d5608a35117d10807e698a629570089ce5201ac44b9d'),
    (9, 'TASK-20261121-03-P3t-s09-export-2026-11-23', 'c3f0748c716938c6fb6f5321927df6c34a9ee0c25650ac5a6d1c430881b4619f'),
    (10, 'TASK-20261121-03-P3t-s10-export-2026-11-23', 'e88a785b7595897513a466433902cd95f29f4414a55d547833cf07b9adc08a0d'),
    (11, 'TASK-20261121-03-P3t-s11-export-2026-11-23', '589dbf3350f5f907a5535c443e893b0bec7be1967971ae5871d358441e94e2f6'),
    (12, 'TASK-20261121-03-P3t-s12-export-2026-11-23', '11795f0375e9b4052f489d58cb3abde294d533beae53ae4e59ebb3ca77cf0344'),
    (13, 'TASK-20261121-03-P3t-s13-export-2026-11-23', '71e9c9d8f93a97205625cd283891e6abc8c0edf7435478b17e1f95f51c2b036b'),
    (14, 'TASK-20261121-03-P3t-s14-export-2026-11-23', 'b66e0f47371b36558414825714536c349c9ea92edc13b106b7641e8399d518ec'),
    (15, 'TASK-20261121-03-P3t-s15-export-2026-11-23', 'a56c50e4c8b16386f1db2f74a7ce11611ad5b2ba23ab297e1a30e1ce3f7d4d74'),
    (16, 'TASK-20261121-03-P3t-r2-s16-export-2026-11-24', 'fefdc77c277a9becce42d49207453db1506ba9f51873a3e19e7ef05ccdb6a924'),
    (17, 'TASK-20261121-03-P3t-r2-s17-export-2026-11-24', '4acfda648a334b769e0b6912f6c27c3d3051f25fdeee14066e02f29b60ec7599'),
    (18, 'TASK-20261121-03-P3t-r2-s18-export-2026-11-24', '3b8b271504ea395ed3519e0516baa22c90d5d87e6e99ee287d3a91c466337c30'),
    (19, 'TASK-20261121-03-P3t-r2-s19-export-2026-11-24', '6e4fd70e989b58d961adfbea2b96e2468a4770edc57e13fddcd8f9aea1dda043'),
    (20, 'TASK-20261121-03-P3t-r2-s20-export-2026-11-24', 'f13493f44cda6acd72319c0325b068719e98398ca3eeac8bb7272f2acd3eed9d'),
]
# the P4 kernels FS_1..FS_4 (sha256 of tfm_c_ce_fixed_source_kernel.npz) and their sources
FS_NPZ = {
    'A': {1: '7331df33aa530cca24af5401c2bdb8dd3643926a8d71f312597ade54d7589720',
          2: '2c1d2e8cc4e0318b108194d6ee9e30369022e1d7abbf1c8a46f95fb6935085cc',
          3: '202b0d26b9f28086d26ddde4d3bca6af5bca390b88dba15db4dec36268321bb3',
          4: '8621293c71b90f0a6c4ab7c657353deaa2ad7da119f42304fd95bc2fbbba8997'},
    'R1': {1: 'df724c4a5e1d536dfed7466c4a37bb788f115442d1c310a2de515777e8b042cf',
           2: 'd77f107d257c540cb527dc2d7cd3762a4d39d1f9f0bd1719a457ce084cc2691a',
           3: '48768442a9deffa5676a3aeaf7a8a5c954e5cb2fbaeb67ab79c343909b838862',
           4: '96bcd97876661c726932d501ad9fd643e7478729a9b6805cf649c5785f5af8de'},
}
FS_SOURCE = {1: 'e360665197689f9b6254de05afc135c569fd95b1046ac9f47735c69400f04d96',
             2: '76938d4b15a49c0f567fd0fcb1f7608fb5eae0b010c0c3a5677320e9484c9e4d',
             3: '61d02b0d4c9e9fff23a055a80180fba5658791d14e9fdb34dc17730edd244a7c',
             4: 'b5e61e79182dff6b97389ec95249e38264c46f450faba90718f9afadb85f5410'}
FS_DIR = 'TASK-20261121-03-P4-fs{j}-export-2026-11-24/exp_{m}'
ANALYSIS = ('TASK-20261121-03/P5/identity_analysis/analysis.json',
            '08a0c9a279b7560b19bf7d3fb765cdf55dfe80721a5cd6642c0562c3a7edaa78')
CLUSTER_BUILD_RECORD = (
    'wp2_surrogate/2026-10-18/p3b-implementer-a2/build_record_necluster/build_record.json',
    '0474211e22f39eb3e2efd28b3e68d29a897e26de23293fd58fcfe843bf07ca84')
# the 20 P3-M exports (MSRE deck c3; sha256 of tfm_msre_matrices.npz)
MSRE_NPZ = [
    '8cf1f0dce8932e6520060ee6c1974f5c15ec4504a78334272990075c13052a2f',
    '523489162736690acfc51afc3e18bd113979d5fd798988fa90364cbc44f2c90c',
    '3576a67259a258b380939cd6359120af92451f3426e971ab20ecf356e3d80a41',
    '2c3763b0f84950b1ec8c7938aa7bf13168ea48089a0305259b6934dff909007c',
    'cc458ca59a9caba5e3374d6884c31cc60acde4aa66f930d487782d76ae358646',
    '67de2396ca47378fcb777991ebb16f5638f25576fa590dfbb133bda47b8dd407',
    '6c14a7d4e2579d4541d11b697532712599a0c8ed90d5a64b11abf86421330939',
    '9902e3ea91406bac1c332b150423483e490c68e3a4e8621daa57753a03b6a886',
    'b41e5f46c6c8f35a18395c20a7a57683f5d6c4faecdd02788a101f9fc2fe4c10',
    'b5619b19926c2143625ca2f6f692ac791dcc82c65df72f307de1ef0051cff5b3',
    '72605f3ee13bed77a0a965f6da489e70c6fb639b07eaa4bae72a6ecde8a4ab2b',
    'a68dab10634437c914c1fef727a43140482bebf8067977ff75d68629ed0ed6c1',
    'd174bc7b40e9e837a681e2dd3916f8318dbe9f58c8c531185fc124cca1175bec',
    '1299edcf0d442d1d4ea87241f7fd386780964525dcddd1b631929a454eb473e2',
    '71bb241b9a19d4cab00d6f18289d0caa3fd0ecc9f15939d47bc3577a67203a57',
    '0123f19525289a7d05546ec5aa222aebfa6fd0929f81efb8db424b190d300d9a',
    '865bf83180e504100ebe46dd8732fd219c58d83065511897973a5eec755ca786',
    'ee31c8cd7d45a13f3baa9cbe2165a7f386d14bcda748995d72e010c621ef2976',
    '47155d80efbfa9f125c55f36d4f38ff64fac16a55e42e6914aec40ff33108827',
    '711cf9f3ed86ba400c0060e69913049e4b4d05a6abeb2b1556771b39c67d7254',
]
MSRE_DIR = 'TASK-20261121-03-P3m3-s{i:02d}-export-2026-11-24/export'
P3M_GATE = ('TASK-20261121-03/P3-M/gate_record/manifest.json',
            '92b7ba7d957f657f648e5587982255c71937d2905963331eb13fb81365e9e442')
MSRE_GATE_ID = 'msre_gates_p3'
TRANSIT = [(7.684, 'tau_core_7p684'), (8.0, 'tau_core_8p0'), (8.8, 'tau_core_8p8'),
           (9.1, 'tau_core_9p1'), (10.0, 'tau_core_10p0')]
TAU_CIRCUIT_S = 25.2

# CH-1: the listed key classes per case (flat keys, list indices collapsed); every
# difference falls in one, every class holds at least one difference
_TRIGA_COMMON = ('name', 'outputs.dir', 'source.replicas', 'source.fixed_source',
                 'source.gate_records', 'source.cluster_build_record', 'operator.born_kernels',
                 'variants', 'verification.identity.gate_record',
                 'verification.identity.analysis', 'reporting.systematics', 'reporting.register')
_MSRE_COMMON = ('name', 'outputs.dir', 'source.replicas', 'source.gate_records',
                'operator.born_kernels', 'variants', 'reporting.register')
LISTED = {
    'triga_h_R1': _TRIGA_COMMON + ('reporting.cross_mesh.operator.born_kernels',
                                   'reporting.cross_mesh.fixed_source'),
    'triga_h_A': _TRIGA_COMMON,
    'triga_p3_R1_sd1': ('name', 'outputs.dir', 'source.fixed_source.support'),
    'msre_c3_h_C2': _MSRE_COMMON + ('reporting.cross_mesh.operator.born_kernels',),
    'msre_c3_h_C1': _MSRE_COMMON,
    'msre_c3_flow_h_C2': _MSRE_COMMON + ('reporting.cross_mesh.operator.born_kernels',),
    'msre_c3_flow_h_C1': _MSRE_COMMON,
    'msre_c3_flow_transit_C2': ('name', 'outputs.dir', 'variants'),
}
# the loaded form adds the resolved identity analysis record, and the flow cases' volume
# record per variant id (derived from the variants)
LISTED_RESOLVED_EXTRA = {'triga_h_R1': ('identity_analysis',), 'triga_h_A': ('identity_analysis',),
                         'msre_c3_flow_h_C2': ('flow_volume_records',),
                         'msre_c3_flow_h_C1': ('flow_volume_records',),
                         'msre_c3_flow_transit_C2': ('flow_volume_records',)}
_BOOKKEEPING = ('source_path', 'sha256', 'physics_sha256')


# ------------------------------------------------------------------ helpers

def _raw(path) -> dict:
    return config.load_yaml(path)


def _diff_keys(a, b) -> list:
    fa, fb = dict(_flat(a)), dict(_flat(b))
    return sorted(k for k in set(fa) | set(fb)
                  if fa.get(k, '<absent>') != fb.get(k, '<absent>'))


def _strip_description(d: dict) -> dict:
    d = copy.deepcopy(d)
    d.pop('description', None)
    return d


# ------------------------------------------------------------------ the expected configs

def _triga_replicas():
    return [{'id': f'seed{i}', 'path': f'{R}{d}/export', 'sha256': s}
            for i, d, s in TRIGA_REPLICAS]


def _fs_binding(mesh: str, kernel_term: bool) -> dict:
    b = {'id': f'p4_fs_{mesh}', 'mesh': mesh, 'born': 'prompt'}
    if kernel_term:
        b['kernel_term'] = 'jackknife'
    b['sources'] = 'independent'
    b['source_sha256'] = {f'fs{j}_{mesh}': FS_SOURCE[j] for j in (1, 2, 3, 4)}
    b['replicas'] = [{'id': f'fs{j}_{mesh}', 'path': R + FS_DIR.format(j=j, m=mesh),
                      'sha256': FS_NPZ[mesh][j]} for j in (1, 2, 3, 4)]
    return b


def _register_pin(name: str) -> dict:
    return {'path': f'registers/{name}', 'sha256': _sha_file(REG / name),
            'require_registered': True}


def expected_raw(case: str, analysis=None) -> dict:
    """The new config's YAML as the card's table builds it from its base (description
    excluded). ``analysis`` replaces the identity analysis pin (stub loads)."""
    e = _strip_description(_raw(TFM / f'{NEW_BASE[case]}.yaml'))
    e['name'] = case
    root = 'tfm_c' if case.startswith('triga') else 'tfm_msre'
    e['outputs'] = dict(e['outputs'], dir=f'00runs/{root}/{case}')
    if case in TRIGA_H:
        mesh = e['source']['mesh']
        src = e['source']
        src['replicas'] = _triga_replicas()
        src['fixed_source'] = _fs_binding(mesh, kernel_term=True)
        del src['gate_records']
        src['cluster_build_record'] = {'path': R + CLUSTER_BUILD_RECORD[0],
                                       'sha256': CLUSTER_BUILD_RECORD[1]}
        e['operator'] = dict(e['operator'], born_kernels='resolved')
        # owner 2026-11-25: the blind grouping is dropped (no prompt-born group)
        e['variants'] = [v for v in e['variants'] if v['id'] != 'blind']
        e['variants'].append({'id': 'born_independent', 'born_kernels': 'independent'})
        ident = e['verification']['identity']
        del ident['gate_record']
        ident['analysis'] = analysis or {'path': R + ANALYSIS[0], 'sha256': ANALYSIS[1]}
        for s in e['reporting']['systematics']:
            if s['id'] == 'grouping':
                s['variants'] = [v for v in s['variants'] if v != 'blind']
        cm = e['reporting'].get('cross_mesh')
        if cm is not None:
            cm['operator'] = dict(cm['operator'], born_kernels='resolved')
            cm['fixed_source'] = _fs_binding(cm['mesh'], kernel_term=False)
        e['reporting']['register'] = _register_pin('triga_h.yaml')
    elif case == 'triga_p3_R1_sd1':
        e['source']['fixed_source'] = dict(e['source']['fixed_source'], support='common')
    elif case == 'msre_c3_flow_transit_C2':
        dulla = [v for v in e['variants'] if v['id'] == 'n0_dulla']
        assert len(dulla) == 1
        for tau, vid in TRANSIT:
            v = copy.deepcopy(dulla[0])
            v['id'] = vid
            v['flow']['network']['tau_core_s'] = tau
            assert v['flow']['network']['tau_circuit_s'] == TAU_CIRCUIT_S
            e['variants'].append(v)
    else:                                   # the four MSRE h cases
        src = e['source']
        src['replicas'] = [{'id': f'seed{i}', 'path': R + MSRE_DIR.format(i=i), 'sha256': s}
                           for i, s in enumerate(MSRE_NPZ, start=1)]
        assert [g['id'] for g in src['gate_records']] == [MSRE_GATE_ID]
        src['gate_records'] = [dict(src['gate_records'][0], path=R + P3M_GATE[0],
                                    sha256=P3M_GATE[1])]
        e['operator'] = dict(e['operator'], born_kernels='resolved')
        e['variants'].append({'id': 'born_independent', 'born_kernels': 'independent'})
        cm = e['reporting'].get('cross_mesh')
        if cm is not None:
            cm['operator'] = dict(cm['operator'], born_kernels='resolved')
        e['reporting']['register'] = _register_pin(CASE_REGISTER[case])
    return e


# ------------------------------------------------------------------ records and staging


def _records_root():
    env = os.environ.get(RECORDS_ENV)
    roots = [Path(env)] if env else _real_roots()
    for r in roots:
        if (readable_file(r / '00runs' / ANALYSIS[0])
                and readable_file(r / '00runs' / P3M_GATE[0])
                and readable_file(r / '00runs' / TRIGA_REPLICAS[0][1] / 'export' / 'manifest.json')):
            return r
    return None


@pytest.fixture(scope='module')
def records_root():
    return _records_root()


@pytest.fixture(scope='module')
def records(records_root):
    if records_root is None:
        pytest.skip('the P5c input records (the gitignored TASK-20261121-03 and tfm '
                    'record directories and 00runs/wp2_surrogate) are absent')
    return records_root / '00runs'


_STUB = {'kind': 'analysis', 'phase': 'TFM-B P3', 'replicas': [],
         'note': 'test stub: the step-AR analysis is a gitignored record'}


@pytest.fixture(scope='module')
def stage(tmp_path_factory, records_root):
    """A copy of configs/tfm (the eight new and six base configs and the registers) in
    a scratch tree whose 00runs/ links to the records' (when found), so that every
    config resolves its ../../00runs/ paths alike; a stub identity analysis beside."""
    top = tmp_path_factory.mktemp('p5c_stage')
    tfm = top / 'configs' / 'tfm'
    tfm.mkdir(parents=True)
    for name in set(NEW_BASE) | set(NEW_BASE.values()):
        shutil.copyfile(TFM / f'{name}.yaml', tfm / f'{name}.yaml')
    shutil.copytree(REG, tfm / 'registers')
    if records_root is not None:
        (top / '00runs').symlink_to((records_root / '00runs').resolve(),
                                    target_is_directory=True)
    stub = top / 'stub' / 'analysis.json'
    stub.parent.mkdir()
    stub.write_text(json.dumps(_STUB))
    return {'tfm': tfm, 'records': records_root is not None,
            'stub': {'path': '../../stub/analysis.json', 'sha256': _sha_file(stub)}}


def _write(stage, name: str, doc: dict) -> Path:
    p = stage['tfm'] / f'{name}.yaml'
    p.write_text(yaml.safe_dump(doc, sort_keys=False))
    return p


_LOADED: dict = {}


def _load(p: Path) -> dict:
    key = (str(p), _sha_file(p))
    if key not in _LOADED:
        _LOADED[key] = config.load_tfm_case(p)
    return copy.deepcopy(_LOADED[key])


def _new_path(stage, case) -> Path:
    """The committed new config in the stage (byte copy), or, for a TRIGA h case without
    the records, its YAML with the stub identity analysis."""
    if case in TRIGA_H and not stage['records']:
        doc = _raw(TFM / f'{case}.yaml')
        doc['verification']['identity']['analysis'] = dict(stage['stub'])
        return _write(stage, f'_new_stub_{case}', doc)
    return stage['tfm'] / f'{case}.yaml'


def _expected_path(stage, case) -> Path:
    analysis = dict(stage['stub']) if case in TRIGA_H and not stage['records'] else None
    return _write(stage, f'_expected_{case}', expected_raw(case, analysis=analysis))


def _strip_loaded(c: dict) -> dict:
    c = copy.deepcopy(c)
    for k in ('source_path', 'sha256'):
        c.pop(k)
    c['resolved_config'].pop('description', None)
    c['resolved_config'].pop('name', None)
    c.pop('name', None)
    return c


# ================================================================== 1. layout (CH-3)

def test_layout_eight_configs_and_three_registers():
    for case in CASES:
        assert (TFM / f'{case}.yaml').is_file(), case
    for name in NEW_REGISTERS:
        assert (REG / name).is_file(), name
    assert sorted(p.name for p in TFM.glob('*_h_*.yaml')) == sorted(
        f'{c}.yaml' for c in CASES if '_h_' in c)
    assert sorted(p.name for p in REG.glob('*_h.yaml')) == sorted(NEW_REGISTERS)


@pytest.mark.parametrize('rel', sorted(BASE_FILE_SHA256))
def test_base_files_byte_unchanged(rel):
    assert _sha_file(TFM / rel) == BASE_FILE_SHA256[rel]


# ================================================================== 3. CH-1, raw YAML

@pytest.mark.parametrize('case', CASES)
def test_raw_config_equals_base_with_the_listed_changes(case):
    got = _strip_description(_raw(TFM / f'{case}.yaml'))
    exp = expected_raw(case)
    assert _diff_keys(exp, got) == []
    assert got == exp


@pytest.mark.parametrize('case', CASES)
def test_raw_differences_are_exactly_the_listed_key_classes(case):
    base = _strip_description(_raw(TFM / f'{NEW_BASE[case]}.yaml'))
    new = _strip_description(_raw(TFM / f'{case}.yaml'))
    hit, bad = _classes(_diff_keys(base, new), LISTED[case])
    assert bad == []
    assert hit == set(LISTED[case])


@pytest.mark.parametrize('case', CASES)
def test_description_names_the_case(case):
    d = _raw(TFM / f'{case}.yaml')
    assert d['name'] == case
    assert isinstance(d['description'], str) and d['description'].strip()
    assert d['description'] != _raw(TFM / f'{NEW_BASE[case]}.yaml')['description']


# ================================================================== 4. CH-1, resolved

@pytest.mark.parametrize('case', CASES)
def test_resolved_config_equals_the_expected_one(stage, case):
    """load_tfm_case of the new config equals that of the expected YAML (the base with
    the listed changes, staged beside it): every resolved default, the operator, the
    variants, the pins and physics_sha256."""
    got = _strip_loaded(_load(_new_path(stage, case)))
    exp = _strip_loaded(_load(_expected_path(stage, case)))
    assert _diff_keys(exp, got) == []
    assert got == exp


@pytest.mark.parametrize('case', CASES)
def test_resolved_differences_are_exactly_the_listed_key_classes(stage, case):
    base = _load(stage['tfm'] / f'{NEW_BASE[case]}.yaml')
    new = _load(_new_path(stage, case))
    assert new['physics_sha256'] != base['physics_sha256']
    keys = []
    for k in _diff_keys(_strip_loaded(base), _strip_loaded(new)):
        if k.startswith('resolved_config.'):
            k = k[len('resolved_config.'):]
        keys.append(k)
    keys = [k for k in keys if k not in _BOOKKEEPING and k != 'description']
    listed = LISTED[case] + LISTED_RESOLVED_EXTRA.get(case, ())
    hit, bad = _classes(keys, tuple(c for c in listed if c != 'name'))
    assert bad == []
    assert hit == set(listed) - {'name'}


# ================================================================== 5. the blind drop

@pytest.mark.parametrize('base', ['triga_p3_R1', 'triga_p3_A'])
def test_blind_grouping_present_in_the_base_cases(base):
    d = _raw(TFM / f'{base}.yaml')
    assert {'id': 'blind', 'grouping': 'blind'} in d['variants']
    sys_ = {s['id']: s for s in d['reporting']['systematics']}
    assert sys_['grouping']['variants'] == ['family', 'blind']


@pytest.mark.parametrize('case', TRIGA_H)
def test_blind_grouping_dropped_from_the_h_cases(case):
    d = _raw(TFM / f'{case}.yaml')
    assert [v for v in d['variants'] if v['id'] == 'blind' or v.get('grouping') == 'blind'] == []
    sys_ = {s['id']: s for s in d['reporting']['systematics']}
    assert sys_['grouping']['variants'] == ['family']
    assert d['source']['fixed_source']['born'] == 'prompt'


@pytest.mark.parametrize('case', TRIGA_H)
def test_loader_refuses_blind_beside_born_prompt(stage, case):
    """The owner's reason for the drop: a blind grouping has no prompt-born group, so
    the loader refuses it next to born: prompt (as a variant)."""
    doc = _raw(_new_path(stage, case))
    doc['variants'].append({'id': 'blind', 'grouping': 'blind'})
    p = _write(stage, f'_blind_{case}', doc)
    with pytest.raises(ConfigError, match='blind'):
        config.load_tfm_case(p)


# ================================================================== 6. CH-2 registers

def _register_doc(name):
    return _raw(REG / name)


@pytest.mark.parametrize('case', sorted(CASE_REGISTER))
def test_register_pin_of_each_case_loads(case):
    d = _raw(TFM / f'{case}.yaml')
    reg = d['reporting']['register']
    assert reg['path'] == f'registers/{CASE_REGISTER[case]}'
    assert reg['require_registered'] is True
    assert reg['sha256'] == _sha_file(REG / CASE_REGISTER[case])
    r = compare.load_register(REG / CASE_REGISTER[case], reg['sha256'])
    assert r is not None


@pytest.mark.parametrize('case', ['triga_p3_R1_sd1', 'msre_c3_flow_transit_C2'])
def test_diagnostic_cases_keep_the_base_register(case):
    assert (_raw(TFM / f'{case}.yaml')['reporting']['register']
            == _raw(TFM / f'{NEW_BASE[case]}.yaml')['reporting']['register'])


def test_triga_h_register_layout():
    """triga_h.yaml: the 23 ids and match patterns of triga_p3.yaml in order, then the
    R-5 family-5 entry, then new entries only."""
    base = _register_doc('triga_p3.yaml')['entries']
    new_doc = _register_doc('triga_h.yaml')
    new = new_doc['entries']
    assert new_doc['name'] == 'triga_h'
    assert len(base) == 23
    assert [(e['id'], e['match']) for e in new[:23]] == [(e['id'], e['match']) for e in base]
    assert [e['owner'] for e in new[:23]] == [e['owner'] for e in base]
    r5 = new[23]
    assert re.search(r'family-?5', r5['id']), r5['id']
    assert 'R-5' in r5['cause_hypothesis'] and 'family 5' in r5['cause_hypothesis']
    base_ids = {e['id'] for e in base}
    assert len(new) >= 24
    assert all(e['id'] not in base_ids for e in new[23:])
    ids = [e['id'] for e in new]
    assert len(ids) == len(set(ids))
    # restated on P3's 20-replica numbers, R-6 included
    text = (REG / 'triga_h.yaml').read_text()
    assert 'R-6' in text and '20-replica' in text


# The 20-replica numbers of registers/triga_h.yaml (REV-7ba1f99-01): (where, phrase, the
# phrase's numbers by derivation key). 'header' is the comment header, else an entry id
# (its cause_hypothesis, notes and next_experiment). Each key is re-derived from the
# records by test_triga_h_register_numbers_against_the_records with this module's own
# formulas: the per-replica means over the 20 replicas of the step-AR analysis.json
# (resolved, pooled grouping; unpaired z = difference / sqrt(se_a^2 + se_b^2)), its
# lambda_check (primary seed 1 against the replica sd of both), the P3 judge's r6_20.json
# rows (R-6), and P4's p4_readings.json (W3: O's mean and B95 = |mean| + t_crit se).
TRIGA_H_NUMBERS = [
    ('header', 'Lambda_TFM/Lambda_IFP (resolved, pooled) 1.0765 on A (z 85.6) and 1.0124 on R1 '
               '(z 14.6)',
     [('lam_ratio_A', '1.0765'), ('lam_z_A', '85.6'), ('lam_ratio_R1', '1.0124'),
      ('lam_z_R1', '14.6')]),
    ('header', "R1 resolved Lambda against IFP +1.391 % (z 3.656, the analysis's lambda_check, "
               'gate lambda_resolved_vs_IFP_2sigma false)',
     [('lc_rel', '+1.391'), ('lc_z', '3.656')]),
    ('header', 'beta_TFM (resolved, pooled) against beta_IFP -0.30 % on R1 (z -1.03, P3 R-4) and '
               '-1.03 % on A (z -3.71)',
     [('beta_rel_R1', '-0.30'), ('beta_z_R1', '-1.03'), ('beta_rel_A', '-1.03'),
      ('beta_z_A', '-3.71')]),
    ('header', 'beta_IFP 7.166e-3, Lambda_IFP 5.1335e-5 s, beta/Lambda 139.6 rad/s',
     [('beta_ifp', '7.166e-3'), ('lam_ifp', '5.1335e-5'), ('beta_over_lam', '139.6')]),
    ('header', 'against k Lambda_IFP +1.24 % (z 14.8, paired 20.3), Lambda_c^op = k_TFM '
               'Lambda_TFM within 3.3e-9',
     [('r6_rel', '+1.24'), ('r6_z', '14.8'), ('r6_paired', '20.3'), ('r6_k_lambda', '3.3e-9')]),
    ('header', '|O| <= B95 = 0.39 % (O -0.059 %)', [('w3_b95', '0.39'), ('w3_o', '-0.059')]),
    ('A-lambda-bias-ifp', 'Mesh A carries a +7.65 % Lambda bias against IFP (20 replicas: '
                          'Lambda_TFM/Lambda_IFP = 1.0765 on A, 1.0124 on R1)',
     [('lam_bias_A', '+7.65'), ('lam_ratio_A', '1.0765'), ('lam_ratio_R1', '1.0124')]),
    ('A-lambda-bias-ifp-scalar', 'Mesh A carries a +7.65 % Lambda bias against IFP',
     [('lam_bias_A', '+7.65')]),
    ('A-lambda-bias-cross-mesh', "Mesh A carries a +7.65 % Lambda bias (A Lambda_TFM about "
                                 "6.3 % above R1's, 20 replicas)",
     [('lam_bias_A', '+7.65'), ('lam_A_over_R1', '6.3')]),
    ('A-lambda-bias-cross-mesh', 'beta/Lambda (~140 rad/s)', [('beta_over_lam_0', '140')]),
    ('A-lambda-bias-cross-mesh-scalar', 'Mesh A carries a +7.65 % Lambda bias',
     [('lam_bias_A', '+7.65')]),
    ('beta-tfm-vs-ifp', '-0.30 % on R1 (z -1.03, P3 R-4) and -1.03 % on A (z -3.71)',
     [('beta_rel_R1', '-0.30'), ('beta_z_R1', '-1.03'), ('beta_rel_A', '-1.03'),
      ('beta_z_A', '-3.71')]),
    ('beta-tfm-vs-ifp-scalar', 'beta_TFM against IFP: -0.30 % on R1, -1.03 % on A',
     [('beta_rel_R1', '-0.30'), ('beta_rel_A', '-1.03')]),
    ('beta-tfm-vs-ifp-high', 'R1 -0.30 %, A -1.03 %',
     [('beta_rel_R1', '-0.30'), ('beta_rel_A', '-1.03')]),
    ('eigen-vs-fixed-source-moments', '|O| <= B95 = 0.39 % (O -0.059 %, four groups)',
     [('w3_b95', '0.39'), ('w3_o', '-0.059')]),
    ('r1-lambda-vs-ifp', 'Lambda_TFM/Lambda_IFP 1.0124 (z 14.6), the resolved R1 Lambda +1.391 % '
                         '(z 3.656), and Lambda_c^op of the two-moment R1 operator +1.24 % against '
                         'k Lambda_IFP (P3 R-6, z 14.8, paired 20.3; Lambda_c^op = k_TFM '
                         'Lambda_TFM within 3.3e-9)',
     [('lam_ratio_R1', '1.0124'), ('lam_z_R1', '14.6'), ('lc_rel', '+1.391'), ('lc_z', '3.656'),
      ('r6_rel', '+1.24'), ('r6_z', '14.8'), ('r6_paired', '20.3'),
      ('r6_k_lambda', '3.3e-9')]),
    ('r1-lambda-vs-ifp-scalar', 'Lambda_c^op of the two-moment R1 operator is +1.24 % above k '
                                'Lambda_IFP (P3 R-6, z 14.8), the resolved R1 Lambda_TFM +1.391 % '
                                'above Lambda_IFP (z 3.656)',
     [('r6_rel', '+1.24'), ('r6_z', '14.8'), ('lc_rel', '+1.391'), ('lc_z', '3.656')]),
    ('r1-lambda-vs-ifp-scalar', 'which P4\'s W3 bounds at |O| <= 0.39 %', [('w3_b95', '0.39')]),
    ('r5-family-5-beta-vs-ifp', 'family 5 beta_TFM 1.13971e-3 against beta_IFP 1.16159e-3, '
                                '-1.88 % (z -3.39), a finding; family 3 -1.59 % (z -2.24) '
                                'recorded; families 1, 2, 4, 6 within |z| <= 2',
     [('fam5_tfm', '1.13971e-3'), ('fam5_ifp', '1.16159e-3'), ('fam5_rel', '-1.88'),
      ('fam5_z', '-3.39'), ('fam3_rel', '-1.59'), ('fam3_z', '-2.24')]),
]
# five-replica numbers quoted from registers/triga_p3.yaml: (entry id, phrase also in the base)
TRIGA_H_FIVE_REPLICA = [
    ('kernel-form-high-omega', '0.24 % / 0.44 % / 2.54 %'),
    ('kernel-form-high-omega', '0.81 % / 2.39 % / 13.5 %'),
    ('binning-shape', '0.018 % / 0.050 % / 0.26 %'),
    ('born-type-independence', '1.55e-7 s'),
    ('born-type-independence', '0.14 % / 0.18 % / 0.30 %'),
    ('r1-family-summed-delayed-kernel', '2.3e-5'),
    ('regional-higher-modes', '2.5e-3 to 2.8e-3'),
    ('regional-higher-modes', '31.6 rad/s'),
    ('r1-lambda-vs-ifp', 'z 1.98'),
    ('A-lambda-bias-ifp', '22.5 x 22.5 x 20 cm'),
]
# numbers of no record: the BT-4 bound of the card (delta bound 0.0065 x 1.08 x 6e-5 s), the
# history budgets h-1e5, 1e6, 1e7, and the finding id REV-5e7558f; '+0.97' is P7c's offset,
# derived below from the base register's P7c mean times
TRIGA_H_OTHER_NUMBERS = {'4.2e-7', '-4.2e-7', '1e5', '1e6', '1e7', '5e7558', '+0.97'}
_NUM = re.compile(r'(?<![\w.])[-+]?\d+\.\d+(?:e[-+]?\d+)?|(?<![\w.])[-+]?\d+e[-+]?\d+')


def _norm_ws(s: str) -> str:
    return re.sub(r'\s+', ' ', s).strip()


def _triga_h_texts() -> dict:
    raw = (REG / 'triga_h.yaml').read_text()
    header = _norm_ws(' '.join(re.sub(r'^#\s?', '', ln) for ln in raw.splitlines()
                               if ln.startswith('#')))
    out = {'header': header}
    for e in _register_doc('triga_h.yaml')['entries']:
        out[e['id']] = _norm_ws(' '.join(str(e.get(k, '')) for k in
                                         ('cause_hypothesis', 'notes', 'next_experiment')))
    return out


def _base_register_text(name='triga_p3.yaml') -> str:
    raw = (REG / name).read_text()
    return _norm_ws(re.sub(r'(?m)^\s*#\s?', '', raw))


def test_triga_h_register_quotes_the_20_replica_numbers():
    """REV-7ba1f99-01 (default suite): every 20-replica number of triga_h.yaml stands in its
    phrase where it is quoted (header and entries), each phrase's numbers are its listed
    ones, and the same derivation key reads the same text everywhere."""
    texts = _triga_h_texts()
    written = {}
    for where, phrase, nums in TRIGA_H_NUMBERS:
        assert _norm_ws(phrase) in texts[where], (where, phrase)
        assert [t for t in _NUM.findall(phrase)] == [w for _, w in nums
                                                     if _NUM.fullmatch(w)], phrase
        for key, w in nums:
            assert w in phrase, (key, w)
            assert written.setdefault(key, w) == w, key


def test_triga_h_register_five_replica_quotes_are_the_base_registers():
    texts, base = _triga_h_texts(), _base_register_text()
    for where, phrase in TRIGA_H_FIVE_REPLICA:
        assert phrase in texts[where], (where, phrase)
        assert phrase in base, phrase


def test_triga_h_register_numbers_are_all_accounted_for():
    """Every decimal or exponent number of triga_h.yaml's text is one of the 20-replica
    table's, a number of the base register's text, or one of the listed others; P7c's
    +0.97 % is the mean of its two kernels' fixed-source mean times (5.7841e-5, 5.7875e-5 s)
    against the eigenvalue replica mean 5.7302e-5 s, quoted in the base register."""
    raw = (REG / 'triga_h.yaml').read_text()
    text = _norm_ws(re.sub(r'(?m)^\s*#\s?', '', raw))
    base = _base_register_text()
    table = {w for _, _, nums in TRIGA_H_NUMBERS for _, w in nums}
    base_nums = {t.lstrip('+-') for t in _NUM.findall(base)}
    stray = sorted({t for t in _NUM.findall(text) if t not in table
                    and t not in TRIGA_H_OTHER_NUMBERS and t.lstrip('+-') not in base_nums})
    assert stray == []
    assert '5.7841e-5 / 5.7875e-5 s against the eigenvalue replica mean 5.7302e-5 s' in base
    assert f'{100 * ((5.7841e-5 + 5.7875e-5) / 2 / 5.7302e-5 - 1):+.2f}' == '+0.97'
    assert "P7c's +0.97 % is not reproduced" in _triga_h_texts()['eigen-vs-fixed-source-moments']


# records of the TRIGA register's numbers (sha256 hashed by the test author on owl)
P5_GATES = ('TASK-20261121-03/P5/identity_analysis/gates.json',
            '8cf1d8c577c2cc3c0743e61ca457ce0dd12734175209071e6cdb837c3799b784')
P3_R6 = ('TASK-20261121-03-P3t-judge2-2026-11-24/outputs/r6_20.json',
         '9273cbd08e48ddab5cb95b300398a43de6d1c4e700789911a139ea477c301c84')
P4_READINGS = ('TASK-20261121-03/P4/p4_readings.json',
               '6a9a8e616015bd61b5bfcb851e152e007e0b445b0ab883607767a4c43c8f5846')


def _mean_se(v):
    import numpy as np
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size))


def _unpaired(a, b):
    import math
    (ma, sa), (mb, sb) = _mean_se(a), _mean_se(b)
    return ma / mb - 1.0, (ma - mb) / math.hypot(sa, sb)


def _triga_h_derived(records) -> dict:
    """The register's numbers from the records, as written (this module's formulas)."""
    import math
    import numpy as np
    a = json.loads((records / ANALYSIS[0]).read_text())
    rep = sorted(a['replicas'], key=lambda r: r['seed'])
    assert [r['seed'] for r in rep] == list(range(1, 21))
    pooled = {m: [r['resolved'][m]['pooled'] for r in rep] for m in ('A', 'R1')}
    lam_ifp = [r['lambda_IFP_s'] for r in rep]
    beta_ifp = [r['beta_IFP'] for r in rep]
    d = {}
    for m in ('A', 'R1'):
        lam = [p['lambda_s'] for p in pooled[m]]
        d[f'lam_ratio_{m}'] = f"{_mean_se([p['lambda_over_IFP'] for p in pooled[m]])[0]:.4f}"
        d[f'lam_z_{m}'] = f'{_unpaired(lam, lam_ifp)[1]:.1f}'
        rel, z = _unpaired([p['beta'] for p in pooled[m]], beta_ifp)
        d[f'beta_rel_{m}'], d[f'beta_z_{m}'] = f'{100 * rel:+.2f}', f'{z:+.2f}'
    d['lam_bias_A'] = f"{100 * (_mean_se([p['lambda_over_IFP'] for p in pooled['A']])[0] - 1):+.2f}"
    lam_a = _mean_se([p['lambda_s'] for p in pooled['A']])[0]
    lam_r1 = _mean_se([p['lambda_s'] for p in pooled['R1']])[0]
    d['lam_A_over_R1'] = f'{100 * (lam_a / lam_r1 - 1):.1f}'
    b, lm = _mean_se(beta_ifp)[0], _mean_se(lam_ifp)[0]
    d['beta_ifp'], d['lam_ifp'] = f'{1e3 * b:.3f}e-3', f'{1e5 * lm:.4f}e-5'
    d['beta_over_lam'], d['beta_over_lam_0'] = f'{b / lm:.1f}', f'{b / lm:.0f}'
    # lambda_check: primary seed 1, R1 resolved pooled against its IFP, sigma = replica sds
    r1 = np.array([p['lambda_s'] for p in pooled['R1']])
    li = np.array(lam_ifp)
    d['lc_rel'] = f'{100 * (r1[0] / li[0] - 1):+.3f}'
    d['lc_z'] = f'{(r1[0] - li[0]) / math.hypot(r1.std(ddof=1), li.std(ddof=1)):.3f}'
    # R-5 per family, R1 pooled split against IFP
    for f in (1, 2, 3, 4, 5, 6):
        t = [p['beta_by_family'][f - 1] for p in pooled['R1']]
        i = [r['beta_IFP_by_family'][f - 1] for r in rep]
        rel, z = _unpaired(t, i)
        d[f'fam{f}_rel'], d[f'fam{f}_z'] = f'{100 * rel:+.2f}', f'{z:+.2f}'
        d[f'fam{f}_absz'] = abs(z)
        if f == 5:
            d['fam5_tfm'] = f'{1e3 * _mean_se(t)[0]:.5f}e-3'
            d['fam5_ifp'] = f'{1e3 * _mean_se(i)[0]:.5f}e-3'
    # R-6 rows (two-moment R1 operator, born-type independent) in replica order
    r6 = json.loads((records / P3_R6[0]).read_text())
    rows = r6['rows']
    assert len(rows) == 20 and r6['n'] == 20
    op = np.array([r['Lambda_c_op_s'] for r in rows])
    ci = np.array([r['Lambda_c_ifp_s'] for r in rows])
    rel, z = _unpaired(op, ci)
    diff = op - ci
    d['r6_rel'], d['r6_z'] = f'{100 * rel:+.2f}', f'{z:.1f}'
    d['r6_paired'] = f'{diff.mean() / (diff.std(ddof=1) / math.sqrt(diff.size)):.1f}'
    kl = max(abs(r['Lambda_c_op_s'] / (r['k_op'] * p['lambda_s']) - 1)
             for r, p in zip(rows, pooled['R1']))
    d['r6_k_lambda'] = f'{math.ceil(kl / 1e-10) / 10:.1f}e-9'
    # W3: O over the four fixed-source groups
    o = json.loads((records / P4_READINGS[0]).read_text())['O']
    assert o['n'] == 4 and len(o['values']) == 4
    mo, so = _mean_se(o['values'])
    d['w3_o'] = f'{100 * mo:+.3f}'
    d['w3_b95'] = f"{100 * (abs(mo) + o['t_crit'] * so):.2f}"
    return d, a, json.loads((records / P5_GATES[0]).read_text()), r6


def _number_records_root():
    """The first root (``$MSRNOISE_P5C_RECORDS_ROOT``, else this checkout and the main
    worktree) holding all four records; called inside the fixture only."""
    env = os.environ.get(RECORDS_ENV)
    for r in ([Path(env)] if env else _real_roots()):
        if all(readable_file(r / '00runs' / rel) for rel, _ in
               (ANALYSIS, P5_GATES, P3_R6, P4_READINGS)):
            return r / '00runs'
    return None


@pytest.fixture(scope='module')
def triga_number_records():
    rec = _number_records_root()
    if rec is None:
        pytest.skip('the TRIGA register-number records (the P5 identity analysis and its '
                    'gates.json, the P3 judge R-6 record, P4 readings) are absent')
    return rec


def test_triga_h_register_numbers_against_the_records(triga_number_records):
    """REV-7ba1f99-01 (records): each key of TRIGA_H_NUMBERS re-derived from the pinned
    records equals its text; the analysis's own lambda_check and R-6's own fields agree."""
    rec = triga_number_records
    for rel, sha in (ANALYSIS, P5_GATES, P3_R6, P4_READINGS):
        assert _sha_file(rec / rel) == sha, rel
    d, a, gates, r6 = _triga_h_derived(rec)
    for where, phrase, nums in TRIGA_H_NUMBERS:
        for key, w in nums:
            assert d[key] == w, (key, d[key], w, where)
    assert all(d[f'fam{f}_absz'] <= 2 for f in (1, 2, 4, 6))
    lc = gates['lambda_check']
    assert lc['mesh'] == 'R1' and lc['variant'] == 'pooled'
    assert f"{100 * lc['resolved_over_IFP_minus_1']:+.3f}" == d['lc_rel']
    assert f"{lc['vs_IFP_z']:.3f}" == d['lc_z'] and lc['vs_IFP_pass_2sigma'] is False
    assert f"{100 * r6['Lambda_c']['relative_difference']:+.2f}" == d['r6_rel']
    assert f"{r6['Lambda_c']['z']:.1f}" == d['r6_z']
    assert f"{r6['Lambda_c']['paired']['z']:.1f}" == d['r6_paired']
    assert f"{100 * r6['beta']['relative_difference']:+.2f}" == d['beta_rel_R1']


@pytest.mark.parametrize('name', ['msre_c3_h.yaml', 'msre_c3_flow_h.yaml'])
def test_msre_h_register_layout_and_numbers(name):
    """The ids, match patterns and owners of the base register in order; the texts on
    P3-M's gate record: R4 z 1.578 wherever the base quoted P12b's 1.334, the refinement
    0.146 %, and no 1.334 left."""
    base_doc = _register_doc(REGISTER_BASE[name])
    new_doc = _register_doc(name)
    assert new_doc['name'] == name[:-len('.yaml')]
    base, new = base_doc['entries'], new_doc['entries']
    assert [(e['id'], e['match'], e['owner']) for e in new] == [
        (e['id'], e['match'], e['owner']) for e in base]
    for b, n in zip(base, new):
        if '1.334' in b['cause_hypothesis']:
            assert '1.578' in n['cause_hypothesis'], n['id']
        if '0.146 %' in b['cause_hypothesis']:
            assert '0.146 %' in n['cause_hypothesis'], n['id']
    text = (REG / name).read_text()
    assert '1.334' not in text
    assert 'z = 1.578' in text and '0.146 %' in text
    assert '92b7ba7d' in text


# ================================================================== 7. the transit scan

def test_transit_appends_five_tau_core_variants():
    base = _raw(TFM / 'msre_c3_flow_C2.yaml')['variants']
    new = _raw(TFM / 'msre_c3_flow_transit_C2.yaml')['variants']
    assert new[:len(base)] == base
    added = new[len(base):]
    assert [v['id'] for v in added] == [vid for _, vid in TRANSIT]
    dulla = next(v for v in base if v['id'] == 'n0_dulla')
    for (tau, vid), v in zip(TRANSIT, added):
        net = v['flow']['network']
        assert net['tau_core_s'] == tau and type(net['tau_core_s']) is float, vid
        assert net['tau_circuit_s'] == TAU_CIRCUIT_S
        assert v['flow']['volume_record'] == dulla['flow']['volume_record']
        assert {k: x for k, x in net.items() if k != 'tau_core_s'} == {
            k: x for k, x in dulla['flow']['network'].items() if k != 'tau_core_s'}
    assert sorted(t for t, _ in TRANSIT) == [t for t, _ in TRANSIT]
    # beside the primary (9.4 s) and n0_dulla (8.4 s): five new, distinct tau_core values
    primary = _raw(TFM / 'msre_c3_flow_C2.yaml')['operator']['flow']['network']
    assert (primary['tau_core_s'], primary['tau_circuit_s']) == (9.4, TAU_CIRCUIT_S)
    assert dulla['flow']['network']['tau_core_s'] == 8.4
    new_taus = [t for t, _ in TRANSIT]
    assert len(set(new_taus)) == 5 and not set(new_taus) & {9.4, 8.4}


# ================================================================== 8. records


def _pin_target(p: Path) -> Path:
    if readable_file(p):
        return p
    if readable_file(p / 'volume_record.json'):
        return p / 'volume_record.json'
    npz = sorted(p.glob('*.npz'))
    assert len(npz) == 1, (p, npz)
    return npz[0]


_SMALL = 1 << 26


def _verify_pin(target: Path, pin: str) -> str:
    """Hash small files; an export's large npz against the sha256 its manifest records
    (``artifacts_sha256`` or ``kernel_export``), in full with $MSRNOISE_P5C_HASH_RECORDS=1."""
    if target.stat().st_size <= _SMALL or os.environ.get(HASH_ENV) == '1':
        return _sha_file(target)
    man = json.loads((target.parent / 'manifest.json').read_text())
    if target.name in (man.get('artifacts_sha256') or {}):
        return man['artifacts_sha256'][target.name]
    ke = man.get('kernel_export') or {}
    assert ke.get('file') == target.name, target
    return ke['sha256']


def _check_pins(cfg_path: Path) -> int:
    doc = _raw(cfg_path)
    n = 0
    missing = []
    for where, rel, pin in _pinned(doc):
        p = (cfg_path.parent / rel)
        if not (readable_file(p) or readable_dir(p)):
            missing.append(rel)
            continue
        assert _verify_pin(_pin_target(p), pin) == pin.lower(), (cfg_path.name, where)
        n += 1
    if missing:
        pytest.skip(f'pinned records under 00runs/ absent: {missing[:3]}')
    return n


@pytest.mark.parametrize('case', CASES)
def test_new_config_loads_with_every_pin_verifying(stage, records, case):
    p = stage['tfm'] / f'{case}.yaml'
    c = _load(p)
    assert c['name'] == case and c['source_kind'] == 'exports'
    assert _check_pins(p) > 0
    doc = _raw(p)
    for b in (doc['source'].get('fixed_source'),
              (doc['reporting'].get('cross_mesh') or {}).get('fixed_source')):
        if not b or 'source_sha256' not in b:
            continue
        for r in b['replicas']:
            man = json.loads((p.parent / r['path'] / 'manifest.json').read_text())
            assert man['source_file']['sha256'] == b['source_sha256'][r['id']], r['id']
            assert man['run_inputs_sha256']['source.h5'] == b['source_sha256'][r['id']]


@pytest.mark.parametrize('base', sorted(set(NEW_BASE.values())))
def test_base_config_pins_still_verify(stage, records, base):
    """CH-3: the base cases' records are unchanged (every pin of every base config)."""
    assert _check_pins(stage['tfm'] / f'{base}.yaml') > 0


def test_triga_replicas_are_the_identity_analysis_exports(records):
    a = json.loads((records / ANALYSIS[0]).read_text())
    assert _sha_file(records / ANALYSIS[0]) == ANALYSIS[1]
    assert a['kind'] == 'analysis' and a['phase'] == 'TFM-B P3'
    assert a['gate_mesh'] == 'R1' and a['primary_seed'] == 1
    assert a['gates_summary'] == {'G2': True, 'G6': True,
                                  'lambda_resolved_vs_IFP_2sigma': False, 'neutrality': False}
    by_seed = {r['seed']: r['export_manifest_sha256'] for r in a['replicas']}
    assert sorted(by_seed) == list(range(1, 21))
    for i, d, npz in TRIGA_REPLICAS:
        man_path = records / d / 'export' / 'manifest.json'
        assert _sha_file(man_path) == by_seed[i], i
        man = json.loads(man_path.read_text())
        assert man['artifacts_sha256']['tfm_b_matrices.npz'] == npz, i


def test_fs_kernels_are_four_independent_sources_over_the_replicas(records):
    pins = {s for _, _, s in TRIGA_REPLICAS}
    seen = []
    for j in (1, 2, 3, 4):
        man = {m: json.loads((records / FS_DIR.format(j=j, m=m) / 'manifest.json').read_text())
               for m in ('A', 'R1')}
        for m in ('A', 'R1'):
            assert man[m]['kernel_export']['sha256'] == FS_NPZ[m][j], (j, m)
            assert man[m]['source_file']['sha256'] == FS_SOURCE[j], (j, m)
        assert man['A']['statepoint_sha256'] == man['R1']['statepoint_sha256'], j
        src = [e['npz_sha256'] for e in man['R1']['source_exports']]
        assert src == [e['npz_sha256'] for e in man['A']['source_exports']], j
        assert len(src) == 5
        seen.extend(src)
    assert len(set(seen)) == 20 and set(seen) == pins
    assert len(set(FS_SOURCE.values())) == 4


def test_msre_replicas_are_the_p3m_gate_record_exports(records):
    gate = records / P3M_GATE[0]
    assert _sha_file(gate) == P3M_GATE[1]
    man = json.loads(gate.read_text())
    exports = man['inputs']['exports']
    by_seed = {int(re.search(r'exp_s(\d+)$', k).group(1)): v for k, v in exports.items()}
    assert sorted(by_seed) == list(range(1, 21))
    for i, npz in enumerate(MSRE_NPZ, start=1):
        mp = records / MSRE_DIR.format(i=i) / 'manifest.json'
        assert _sha_file(mp) == by_seed[i], i
        assert json.loads(mp.read_text())['artifacts_sha256']['tfm_msre_matrices.npz'] == npz
    assert man['deck_label'] == 'c3'
    gates_path = gate.parent / 'analysis' / 'gates.json'
    assert _sha_file(gates_path) == man['results']['gates.json']
    g = json.loads(gates_path.read_text())
    # the register's numbers: R4 z 1.578 and the refinement 0.146 %
    assert f"{g['R4_lambda']['z_abs']:.3f}" == '1.578'
    assert f"{100 * g['R4_refinement']['value']:.3f}" == '0.146'
    assert g['R4_lambda']['pass'] is True and g['R4_refinement']['pass'] is True


def test_without_records_the_records_tests_skip(monkeypatch, tmp_path):
    """An absent records root reads as absent (the records tests skip, never fail)."""
    monkeypatch.setenv(RECORDS_ENV, str(tmp_path / 'absent'))
    assert _records_root() is None
