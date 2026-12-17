"""TASK-20261012-04 P10b: the binned static MSRE cases on the P10a kernels.

Written from the card (A5 "P10b -- the binned static cases", criteria B1-B6;
A7 Q54, Q56) and the committed configs (4d79f12, a configs-only commit on
dc64274), not from the implementer's drivers or evaluation script.

Without ``00runs/`` (the default suite):

* the two ``*_binned.yaml`` cases and their register: file digests, loader
  digests, the resolved operator, the four variants, the P10a kernel sets of
  both meshes (ids, paths, sha256, distinct), the cross-mesh binding of the
  C2 case, kernel-check bands, ``no_kernel_share_max``, ``eigen_variant``,
  ``overflow_bin_s``, the register pin, the systematics; and the whole of
  each case against the P9 case it copies (a derived expected dict, so a
  changed threshold, grid, region, mode, detector or gate record anywhere
  else is caught);
* the register: P4's entries verbatim plus the one new entry, whose match
  can register nothing; the pinned sha256, ``compare.load_register``;
* B6, configs: the P9 cases and P4's register at their pinned digests (those
  of ``dc64274``'s files); the record's register and cases (4d79f12) as stored
  digests (TASK-20261130-01 P5: no git object is read).

With the runs of record (``00runs/tfm_msre/2026-11-13/p10b-r1``; skipped
when absent; ``MSRNOISE_MSRE_P10B_RECORDS`` names another ``00runs``), since
TASK-20261130-01 P6: the record pin (``logs/SHA256SUMS`` and the evaluation at
their digests, every file read matching its entry), the verdict pin (the judged
words and values of B1-B6 in ``eval/p10b_eval.json``) and one reader smoke per
format (the run manifest and the kernel npz through ``msrnoise.tfm.readers``;
B5's KF reproduced bit for bit). The re-derivations of B1-B6 from the arrays
are at ``refs/test-trim/pre-p6``.

Every git process started here gets an environment without any ``GIT_*``
variable (tests/test_git_env_hygiene.py).
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config
from msrnoise.tfm import compare
from msrnoise.tfm import readers

from path_probe import readable_file
from support_history import canon_sha256

ROOT = Path(__file__).resolve().parents[1]
TFM_CFG = ROOT / 'configs' / 'tfm'
REG_DIR = TFM_CFG / 'registers'
BINNED = {'C2': TFM_CFG / 'msre_c2_C2_binned.yaml', 'C1': TFM_CFG / 'msre_c2_C1_binned.yaml'}
P9CFG = {'C2': TFM_CFG / 'msre_c2_C2.yaml', 'C1': TFM_CFG / 'msre_c2_C1.yaml'}
REG_BINNED = REG_DIR / 'msre_c2_binned.yaml'
REG_P4 = REG_DIR / 'msre_c2.yaml'
RECORDS_ENV = 'MSRNOISE_MSRE_P10B_RECORDS'


# ------------------------------------------------------------------ pinned values

FILE_SHA = {
    'C2': '25819fa2703856d47e7ac500b70bced63a4eb372d46a58d0ed88cc44bb98fa9f',
    'C1': 'ba0e9c1fc4983f20bff9be0ab81da2150ff3262808460cb75a4f33d258b9ca2b'}
#: the file digests the run of record p10b-r1 ran on (before the 2026-11-14 re-pin of the register,
#: GROK-20261114-04: the cause text of `kernel-form` only)
FILE_SHA_RECORD = {
    'C2': '514287ab072272921ad7cfd8760f3f688c15aa346c248f6be96fda88c7bd8c72',
    'C1': 'fed047083ccf5f34a0c93edffbbb38d345858d72ba1f1619b06ebdeeaf170186'}
#: loader digests (case sha256, physics_sha256) of the committed binned cases
CASE_SHA = {
    'C2': 'f91be2d9a6e20900d1d7682881ea11f396231416ed8a9fa5b8874806a16d419e',
    'C1': 'e071c95cb0d26b677986fe2b634b2b1d77f46f9a773ff2a2610a8aecf0fe4b77'}
#: the case digests stored in the record (physics_sha256 is the same, `reporting` is outside it)
CASE_SHA_RECORD = {
    'C2': '12af3c912396da4618a7781f2c0ead88da10e4b0aa7bb7df921570a6b963e095',
    'C1': '1096c02391cfdbd26eb0736914db34338502f979c423e9ce0410f5034003b122'}
PHYSICS_SHA = {
    'C2': '9e696839eec8cccc91d03b1f2d6e2bb1330e4204e5ff80c70797eab9161bea14',
    'C1': 'ed035cb560d1b0b0c628563bc4f67c0cd274432185257faf60434a7d67d05290'}
REGISTER_SHA = '208e50db882eb2f89342f9f88bcaf79257b03436cb7f3b9f708718193a7d4fca'
REGISTER_SHA_RECORD = '13962c7c36b39c1d07fc7e352651acbe717f21d33a1cafaa8f45094895990dc9'
P4_REGISTER_SHA = '72f1e54794c925e322bd099950aa3802b43ea5696bb02a948fad9392382bc183'
P9_FILE_SHA = {
    'C2': 'e62caa7117b61725d5f111b7ddc8bad1baad6b4289ff69a628f230681271c7f1',
    'C1': 'e332e24de477b2dfee76ec33be134e0585f3dc6a9d8bad16a1016998164b3000'}

#: the P10a kernel sets (sha256 of each seed's tfm_msre_time_kernel.npz)
FS = {
    'C2': {'id': 'p10a_ce_C2', 'replicas': [
        ('fs901_C2', '../../00runs/msre-p10a-r1-exports/seed901_C2',
         'ea45451965f92853340f33b898f13f5bc6e50588b0160f4df2da97b5e57c15da'),
        ('fs902_C2', '../../00runs/msre-p10a-r1-exports/seed902_C2',
         '4c8969fafcfa4fc3663662a7378cdcc00e6c2c4db0063facb6036488e732c2af')]},
    'C1': {'id': 'p10a_ce_C1', 'replicas': [
        ('fs901_C1', '../../00runs/msre-p10a-r1-exports/seed901_C1',
         '74247fa3fd365d3425bc6ccef4ead013604fbd0353db048b636c945c52c6256e'),
        ('fs902_C1', '../../00runs/msre-p10a-r1-exports/seed902_C1',
         '2b353a030ead707aabfb37cc66048803a6e2a023402101b61db2d530bf75be29')]}}

PRIMARY = {'grouping': 'pooled', 'normalization': 'critical', 'delayed_kernel': 'element',
           'shape_source': 'pooled', 'absorption_kernel': 'two_moment',
           'kernel_policy': 'binned_moment>two_moment'}
#: the four variants as the loader resolves them (card A5: P4's primary, the raw histogram,
#: the two groupings, which inherit the primary's kernel policy)
VARIANTS = [
    dict(PRIMARY, kernel_policy='two_moment', id='two_moment'),
    dict(PRIMARY, kernel_policy='binned>two_moment', id='binned'),
    dict(PRIMARY, grouping='family', id='family'),
    dict(PRIMARY, grouping='blind', id='blind')]
KERNEL_CHECK_BANDS = [{'omega_max': 10.0, 'rtol': 1.0e-4}, {'omega_max': 100.0, 'rtol': 2.0e-3}]
MESHES = ['C2', 'C1']


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def _git(*args) -> subprocess.CompletedProcess | None:
    try:
        top = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, timeout=60, env=git_env())
        if top.returncode != 0 or Path(top.stdout.strip()).resolve() != ROOT.resolve():
            return None
        return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, timeout=60,
                              env=git_env())
    except (OSError, subprocess.SubprocessError):
        return None


def _raw(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _copy_cfg(tmp: Path, mesh: str, edit=None, register_edit=None) -> Path:
    """The binned case (and its register) copied to ``tmp/configs/tfm``; ``edit`` mutates
    the parsed case, ``register_edit`` the parsed register (the sha pin follows it)."""
    d = tmp / 'configs' / 'tfm'
    (d / 'registers').mkdir(parents=True, exist_ok=True)
    if edit is None and register_edit is None:       # a verbatim copy
        shutil.copy(REG_BINNED, d / 'registers' / REG_BINNED.name)
        shutil.copy(BINNED[mesh], d / BINNED[mesh].name)
        return d / BINNED[mesh].name
    reg = _raw(REG_BINNED)
    if register_edit is not None:
        register_edit(reg)
    rtext = yaml.safe_dump(reg, sort_keys=False)
    (d / 'registers' / REG_BINNED.name).write_text(rtext)
    case = _raw(BINNED[mesh])
    case['reporting']['register']['sha256'] = sha_bytes(rtext.encode())
    if edit is not None:
        edit(case)
    p = d / BINNED[mesh].name
    p.write_text(yaml.safe_dump(case, sort_keys=False))
    return p


def _load(mesh):
    return config.load_tfm_case(BINNED[mesh])


# ============================================================ config: files and digests

@pytest.mark.parametrize('mesh', MESHES)
def test_file_and_loader_digests(mesh):
    """The committed bytes and the loader's digests are the ones the runs of record were made
    with (a changed threshold or binding anywhere moves them)."""
    assert sha_bytes(BINNED[mesh].read_bytes()) == FILE_SHA[mesh]
    c = _load(mesh)
    assert (c['sha256'], c['physics_sha256']) == (CASE_SHA[mesh], PHYSICS_SHA[mesh])
    assert c['name'] == f'msre_c2_{mesh}_binned'
    assert c['resolved_config']['name'] == c['name']
    assert c['threads'] == 12 and c['source']['mesh'] == mesh and c['source']['kind'] == 'exports'


@pytest.mark.parametrize('mesh', MESHES)
def test_the_loader_digest_is_location_free(tmp_path, mesh):
    c = config.load_tfm_case(_copy_cfg(tmp_path, mesh))
    assert (c['sha256'], c['physics_sha256']) == (CASE_SHA[mesh], PHYSICS_SHA[mesh])


# ============================================================ config: operator and variants

@pytest.mark.parametrize('mesh', MESHES)
def test_primary_is_the_binned_moment_policy_and_the_variants_are_the_four(mesh):
    """M1, M9, M10, M11: the primary kernel policy is binned_moment>two_moment with pooled
    shapes; the variants, in order, are two_moment (P4's primary: policy two_moment, pooled
    shapes), binned (binned>two_moment, not binned_moment, not binned_shift), family and blind
    (both inherit the primary's policy). The primary differs from the two_moment variant."""
    c = _load(mesh)
    assert c['operator'] == PRIMARY
    assert c['resolved_config']['operator'] == PRIMARY
    assert c['variants'] == VARIANTS
    assert c['resolved_config']['variants'] == VARIANTS
    ids = [v['id'] for v in c['variants']]
    assert ids == ['two_moment', 'binned', 'family', 'blind']
    pol = {v['id']: v['kernel_policy'] for v in c['variants']}
    assert pol['two_moment'] != c['operator']['kernel_policy']      # B2 is not trivially true
    assert pol == {'two_moment': 'two_moment', 'binned': 'binned>two_moment',
                   'family': PRIMARY['kernel_policy'], 'blind': PRIMARY['kernel_policy']}
    # the two_moment variant is P4's primary operator, as the P9 case resolves it
    p9 = config.load_tfm_case(P9CFG[mesh])
    assert p9['operator']['kernel_policy'] == 'two_moment'
    two = {k: v for k, v in c['variants'][0].items() if k != 'id'}
    assert two == p9['operator']


@pytest.mark.parametrize('mesh', MESHES)
def test_eigen_variant_is_two_moment_and_the_primary_is_refused_there(tmp_path, mesh):
    """M12: Lambda conventions are judged against the eigenvalue-moment operator, P4's primary
    (variant two_moment). Naming the primary is refused by the loader (it carries kernels)."""
    c = _load(mesh)
    lc = c['verification']['identity']['lambda_conventions']
    assert lc == {'rtol': 1.0e-4, 'eigen_variant': 'two_moment'}
    p = _copy_cfg(tmp_path, mesh, lambda x: x['verification']['identity'][
        'lambda_conventions'].__setitem__('eigen_variant', 'primary'))
    with pytest.raises(config.ConfigError, match='not an eigenvalue-moment operator'):
        config.load_tfm_case(p)


# ============================================================ config: the kernel bindings

@pytest.mark.parametrize('mesh', MESHES)
def test_source_fixed_source_is_the_p10a_set_of_its_mesh(mesh):
    """M2, M3, M4: the set of the case's own mesh, two distinct kernels (seeds 901, 902),
    each pinned by the sha256 of its P10a export's npz (a non-empty hex string, distinct)."""
    fs = _load(mesh)['source']['fixed_source']
    want = FS[mesh]
    assert fs['id'] == want['id'] and fs['mesh'] == mesh
    got = [(r['id'], r['path'], r['sha256']) for r in fs['replicas']]
    assert got == want['replicas']                    # paths are relative to the config file
    assert len({s for _, _, s in got}) == 2 and len({i for i, _, _ in got}) == 2


def test_the_c2_case_binds_the_c1_set_on_its_cross_mesh_only():
    """M5, M6: reporting.cross_mesh of the C2 case is mesh C1, operator = the primary's
    configuration (binned_moment>two_moment, pooled shapes), bound to the C1 set; the C1
    kernels never appear in source.fixed_source, nor the C2 kernels in the cross binding."""
    c = _load('C2')
    cm = c['reporting']['cross_mesh']
    assert cm['mesh'] == 'C1' and cm['id'] == 'C1'
    assert cm['operator'] == PRIMARY
    assert cm['modes'] == ['nu', 'src'] and cm['detectors'] == ['births', 'production']
    assert cm['floor'] == {'eps_rel': 2.0e-2}
    fs = cm['fixed_source']
    assert fs['id'] == FS['C1']['id'] and fs['mesh'] == 'C1'
    assert [(r['id'], r['sha256']) for r in fs['replicas']] == [(i, s) for i, _, s in
                                                                FS['C1']['replicas']]
    own = {r['sha256'] for r in c['source']['fixed_source']['replicas']}
    assert own.isdisjoint({r['sha256'] for r in fs['replicas']})
    assert c['reporting']['claim_rule'] == {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2}


def test_the_c1_case_has_no_cross_mesh_and_no_claim_rule():
    """M18: as the P9 C1 case, the C1 binned case has no cross_mesh and no claim_rule."""
    r = _load('C1')['reporting']
    assert 'cross_mesh' not in r and 'claim_rule' not in r
    assert 'cross_mesh' not in _raw(P9CFG['C1'])['reporting']


@pytest.mark.parametrize('name,edit,match', [
    ('wrong-mesh set', lambda c: c['source']['fixed_source'].__setitem__('mesh', 'C1'),
     'needs the fixed-source binding on the source mesh'),
    ('one kernel', lambda c: c['source']['fixed_source']['replicas'].pop(),
     'needs at least 2 kernels'),
    ('repeated id', lambda c: c['source']['fixed_source']['replicas'][1].__setitem__(
        'id', 'fs901_C2'), 'duplicate input id'),
    ('no cross binding', lambda c: c['reporting']['cross_mesh'].pop('fixed_source'),
     'needs the fixed-source binding on that mesh'),
    ('cross binding on the wrong mesh', lambda c: c['reporting']['cross_mesh'][
        'fixed_source'].__setitem__('mesh', 'C2'), 'differs from cross_mesh.mesh')])
def test_binding_mutants_are_refused_by_the_loader(tmp_path, name, edit, match):
    """M2, M3, M5: the loader refuses a C2 case whose bindings are off."""
    p = _copy_cfg(tmp_path, 'C2', edit)
    with pytest.raises(config.ConfigError, match=match):
        config.load_tfm_case(p)


# ============================================================ config: thresholds and reporting

@pytest.mark.parametrize('mesh', MESHES)
def test_kernel_check_bands_and_no_kernel_share(mesh):
    """M7, M8 (card A5; owner Q56): kernel check 1e-4 up to 10 rad/s and 2e-3 up to
    100 rad/s; no-kernel share 1e-3. Exact values, in this order."""
    ident = _load(mesh)['verification']['identity']
    assert ident['kernel_check'] == {'bands': KERNEL_CHECK_BANDS}
    assert ident['no_kernel_share_max'] == 1.0e-3


@pytest.mark.parametrize('mesh', MESHES)
def test_wp5_block_with_the_overflow_bin(mesh):
    """M13, M20: the P9 block plus overflow_bin_s [1e-3, 1] s (RAPID's overflow bin)."""
    c = _load(mesh)
    want = {'modes': ['nu', 'src'], 'detectors': ['births', 'production'],
            'informative_rule': {'gain_max': 0.02, 'phase_max_rad': 0.02},
            'overflow_bin_s': [1.0e-3, 1.0]}
    assert c['reporting']['wp5'] == want
    assert c['resolved_config']['reporting']['wp5'] == want
    p9 = _load_p9(mesh)['reporting']['wp5']
    assert {k: v for k, v in want.items() if k != 'overflow_bin_s'} == p9


def _load_p9(mesh):
    return config.load_tfm_case(P9CFG[mesh])


@pytest.mark.parametrize('mesh', MESHES)
def test_systematics_are_the_kernel_form_and_grouping(mesh):
    """M22: kernel_form [binned, two_moment] (the primary against the raw histogram and the
    two-moment form), grouping [family, blind]; P4's exponential, gamma and shape_source
    entries are gone."""
    s = _load(mesh)['reporting']['systematics']
    assert [(x['id'], x['variants'], x.get('reference', 'primary')) for x in s] == [
        ('kernel_form', ['binned', 'two_moment'], 'primary'),
        ('grouping', ['family', 'blind'], 'primary')]


@pytest.mark.parametrize('mesh', MESHES)
def test_register_pin_and_path(mesh):
    """M14: the case names registers/msre_c2_binned.yaml with the pinned sha256, requires every
    candidate registered, and the pin is the sha256 of the committed register."""
    reg = _load(mesh)['reporting']['register']
    assert reg['path'] == 'registers/msre_c2_binned.yaml'
    assert (BINNED[mesh].parent / reg['path']).resolve() == REG_BINNED.resolve()
    assert Path(reg['path']).name == 'msre_c2_binned.yaml'
    assert reg['sha256'] == REGISTER_SHA == sha_bytes(REG_BINNED.read_bytes())
    assert reg['require_registered'] is True


@pytest.mark.parametrize('mesh', MESHES)
def test_the_case_is_the_p9_case_with_the_derived_changes_only(mesh):
    """M16, M17, M19, M20, M21, M22: the raw binned case equals the P9 case (committed at the
    base) after the changes the card names are applied to the latter; nothing else differs,
    so every other threshold, the frequency grid, threads, regions, modes, detectors,
    statistics, pk reporting, gate records, claim rule and the PK floors are P9's."""
    exp = _raw(P9CFG[mesh])
    exp.pop('description')
    got = _raw(BINNED[mesh])
    got.pop('description')
    exp['name'] = f'msre_c2_{mesh}_binned'
    exp['outputs']['dir'] = f'00runs/tfm_msre/msre_c2_{mesh}_binned'
    # source: the kernel set
    exp['source']['fixed_source'] = {
        'id': FS[mesh]['id'], 'mesh': mesh,
        'replicas': [{'id': i, 'path': p, 'sha256': s} for i, p, s in FS[mesh]['replicas']]}
    exp['operator']['kernel_policy'] = 'binned_moment>two_moment'
    exp['variants'] = [
        {'id': 'two_moment', 'kernel_policy': 'two_moment'},
        {'id': 'binned', 'kernel_policy': 'binned>two_moment'},
        {'id': 'family', 'grouping': 'family'},
        {'id': 'blind', 'grouping': 'blind'}]
    ident = exp['verification']['identity']
    ident['lambda_conventions']['eigen_variant'] = 'two_moment'
    ident['kernel_check'] = {'bands': KERNEL_CHECK_BANDS}
    ident['no_kernel_share_max'] = 1.0e-3
    rep = exp['reporting']
    rep['systematics'] = [{'id': 'kernel_form', 'variants': ['binned', 'two_moment']},
                          {'id': 'grouping', 'variants': ['family', 'blind']}]
    rep['wp5']['overflow_bin_s'] = [1.0e-3, 1.0]
    rep['register'] = {'path': 'registers/msre_c2_binned.yaml', 'sha256': REGISTER_SHA,
                       'require_registered': True}
    if mesh == 'C2':
        rep['cross_mesh']['operator']['kernel_policy'] = 'binned_moment>two_moment'
        rep['cross_mesh']['fixed_source'] = {
            'id': FS['C1']['id'], 'mesh': 'C1',
            'replicas': [{'id': i, 'path': p, 'sha256': s} for i, p, s in FS['C1']['replicas']]}
    assert got == exp


@pytest.mark.parametrize('mesh', MESHES)
def test_gate_records_are_the_p9_ones(mesh):
    """M19: the V6 gate record (the P3 record msre_gates_p3) and the five P3 export replicas
    are P9's, with no build link added."""
    c, p9 = _load(mesh), _load_p9(mesh)
    assert c['source']['gate_records'] == p9['source']['gate_records']
    assert c['source']['replicas'] == p9['source']['replicas']
    assert c['verification']['identity']['gate_record'] == 'msre_gates_p3'


# ============================================================ the register

def test_the_register_is_p4s_verbatim_plus_one_entry_that_matches_nothing():
    """M14, M15 (B3): entries[:-1] equal P4's register entries exactly (ids, matches, texts);
    the added entry is binned-vs-two-moment with the match {comparison: none} (no comparison
    of the case has that name, so it can register no candidate), a cause hypothesis, an
    owner, the next experiment; the pinned sha256; loads through compare.load_register."""
    new, old = _raw(REG_BINNED), _raw(REG_P4)
    assert new['name'] == 'msre_c2_binned'
    assert len(new['entries']) == len(old['entries']) + 1
    # amended 2026-11-14 (GROK-20261114-04, REV-4d79f12-02): the `kernel-form` cause carries P4's
    # text verbatim plus a qualifier; every other entry, and every id and match, is P4's
    kf_new = [e for e in new['entries'][:-1] if e['id'] == 'kernel-form']
    kf_old = [e for e in old['entries'] if e['id'] == 'kernel-form']
    assert len(kf_new) == len(kf_old) == 1
    assert kf_new[0]['cause_hypothesis'].startswith(kf_old[0]['cause_hypothesis'].rstrip())
    assert 'binned-vs-two-moment' in kf_new[0]['cause_hypothesis']
    assert {k: v for k, v in kf_new[0].items() if k != 'cause_hypothesis'} == {
        k: v for k, v in kf_old[0].items() if k != 'cause_hypothesis'}
    assert ([e for e in new['entries'][:-1] if e['id'] != 'kernel-form']
            == [e for e in old['entries'] if e['id'] != 'kernel-form'])
    assert [e['id'] for e in new['entries'][:-1]] == [e['id'] for e in old['entries']]
    last = new['entries'][-1]
    assert last['id'] == 'binned-vs-two-moment' and last['match'] == {'comparison': 'none'}
    for key in ('cause_hypothesis', 'owner', 'next_experiment'):
        assert str(last[key]).strip()
    ids = [e['id'] for e in new['entries']]
    assert len(set(ids)) == len(ids) == 8
    assert sha_bytes(REG_BINNED.read_bytes()) == REGISTER_SHA
    assert sha_bytes(REG_P4.read_bytes()) == P4_REGISTER_SHA
    assert compare.load_register(REG_BINNED, REGISTER_SHA) is not None
    with pytest.raises(Exception):
        compare.load_register(REG_BINNED, '0' * 64)


# The implementation commit's (4d79f12) register and cases, the record p10b-r1 ran on, as stored
# digests (TASK-20261130-01 P5; support_history.canon_sha256 of the git blobs' parsed YAML,
# computed on owl at 668235b0; no git object is read): the register without
# entries[kernel-form].cause_hypothesis, that cause text's sha256, and each case without its
# register pin.
RECORD_REGISTER_REST_SHA = '9ee52d282bc380e1d0d0a2936d35c0c8653f61308a0715fa1f050561e6ee445f'
RECORD_KERNEL_FORM_CAUSE_SHA = '6e0f674db225fd4888869ac37dda88e17e088c513a857b12073cfea8a19f1eeb'
RECORD_CASE_REST_SHA = {'C2': 'ff7339c8c0b857c896c4f0cb93dadeb2d4d408769d23de2c9b0d3aaa50d1b75d',
                        'C1': '90a9ba6d7bebdfa9ae9f04bfcc21556667a72b1fc89a4611cb78aaf6f9603afb'}


def test_the_register_amendment_changes_only_the_kernel_form_cause_text():
    """The re-pin (owner 2026-11-14): against the register the record p10b-r1 ran on (the
    implementation commit's, digest REGISTER_SHA_RECORD) only entries[kernel-form]
    .cause_hypothesis differs; ids, matches, owners, next experiments and the name are equal
    (the record's side as stored digests)."""
    assert REGISTER_SHA_RECORD != REGISTER_SHA
    new = _raw(REG_BINNED)
    kf = [e for e in new['entries'] if e['id'] == 'kernel-form']
    assert len(kf) == 1
    cause = kf[0].pop('cause_hypothesis')
    assert canon_sha256(new) == RECORD_REGISTER_REST_SHA
    assert sha_bytes(cause.encode()) != RECORD_KERNEL_FORM_CAUSE_SHA


@pytest.mark.parametrize('mesh', MESHES)
def test_the_amended_cases_differ_from_the_record_only_in_reporting(mesh):
    """physics_sha256 (which excludes `reporting`) is the record's; the file and loader digests
    moved with the register pin, and the case's register pin is the committed register's; the
    case without its pin is the record's (stored digest)."""
    assert FILE_SHA[mesh] != FILE_SHA_RECORD[mesh] and CASE_SHA[mesh] != CASE_SHA_RECORD[mesh]
    n = _raw(BINNED[mesh])
    assert n['reporting']['register'].pop('sha256') == REGISTER_SHA
    assert canon_sha256(n) == RECORD_CASE_REST_SHA[mesh]


def test_no_comparison_of_the_binned_cases_is_named_none():
    """The 'none' pattern registers nothing only while no candidate comparison has that name:
    the comparisons of the run are '<mesh>:pk_tfm_own', '<mesh>:pk_ifp', 'C2:cross_mesh_C1'."""
    for e in _raw(REG_BINNED)['entries']:
        for key, pat in e['match'].items():
            assert key in ('comparison', 'observable', 'band')
    names = {e['match']['comparison'] for e in _raw(REG_BINNED)['entries']}
    assert names == {'none', 'C2:pk_ifp', 'C1:pk_ifp', 'C2:cross_mesh_C1', '*:pk_tfm_own'}


# ============================================================ B6: configs unchanged

@pytest.mark.parametrize('mesh', MESHES)
def test_b6_p9_configs_and_p4_register_are_byte_unchanged(mesh):
    """M17 (B6): the P9 configs and P4's register: pinned digests (those of the base commit's
    files)."""
    assert sha_bytes(P9CFG[mesh].read_bytes()) == P9_FILE_SHA[mesh]
    assert sha_bytes(REG_P4.read_bytes()) == P4_REGISTER_SHA


# ============================================================ real data (skipped without 00runs/)

P10 = Path('tfm_msre') / '2026-11-13' / 'p10b-r1'

# The record tests were collapsed by TASK-20261130-01 P6 into the record pin, the verdict pin
# and one reader smoke per record format; the re-derivations of B1-B6 from the arrays (and the
# digests of the P10a kernel files and of B6's 274 earlier files) are at refs/test-trim/pre-p6.


def _git_main_runs() -> Path | None:
    if shutil.which('git') is None:
        return None
    p = _git('rev-parse', '--git-common-dir')
    if p is None or p.returncode != 0:
        return None
    common = Path(p.stdout.decode().strip())
    return (common if common.is_absolute() else ROOT / common).resolve().parent / '00runs'


@lru_cache(maxsize=None)
def runs_root() -> Path | None:
    cands = ([Path(os.environ[RECORDS_ENV])] if os.environ.get(RECORDS_ENV)
             else [ROOT / '00runs', _git_main_runs()])
    for c in cands:
        if c is not None and readable_file(c / P10 / 'C2' / 'manifest.json'):
            return c
    return None


def _need(*rels) -> Path:
    root = runs_root()
    if root is None:
        pytest.skip('the P10b runs of record (00runs/tfm_msre/2026-11-13/p10b-r1) are absent')
    for rel in rels:
        if not readable_file(root / rel):
            pytest.skip(f'{rel} is absent or unreadable')
    return root


def sel(z):
    """Index lists of the PK observables inside K[replica, omega, detector, mode]."""
    det = [str(x) for x in z['detector_ids']]
    mode = [str(x) for x in z['mode_ids']]
    return [det.index('births'), det.index('production')], [mode.index('nu'), mode.index('src')]


DECADES = [(1e-2, 1e-1), (1e-1, 1e0), (1e0, 1e1), (1e1, 1e2), (1e2, 1e3), (1e3, 1e4)]


def kf_table(z):
    """KF(band, observable) = max over the band of |Kbar_two_moment - Kbar_binned_moment| /
    max over the band |Kbar_binned_moment|, replica means, the four PK observables."""
    w = z['omega']
    di, mi = sel(z)
    Kb = z['K'].mean(axis=0)[:, di][..., mi]
    K2 = z['K_variant_two_moment'].mean(axis=0)[:, di][..., mi]
    out = []
    for lo, hi in DECADES:
        s = (w >= lo) & (w <= hi)
        out.append((np.abs(K2 - Kb)[s].max(axis=0) / np.abs(Kb[s]).max(axis=0)))
    return np.array(out)                               # (6, 2, 2)


EVAL_SHA = '8a7b0ca5a36b7d3ab6a7c756fdbc5cb38999931dd97b1fd4a190150d4349e8c5'
SUMS_SHA = '69ac6bd2dfa2a763ebc6dc26d5497c840ee1c2b21e4017e5620d139f4213cbcc'
#: the files the verdict pin and the reader smokes read (each listed in logs/SHA256SUMS)
P6_FILES = ('C2/manifest.json', 'C2/tfm_kernel.npz', 'eval/p10b_eval.json')
#: B5's high-band readings of record (eval/p10b_eval.json, KF 1e3..1e4 rad/s)
KF_HIGH = {'C2': (0.014245072336625485, 'differs by 0.0142'),
           'C2_haswell': (0.014245072336625463, 'differs by 0.0142'),
           'C1': (0.014330520577613236, 'differs by 0.0143'),
           'C1_haswell': (0.014330520577613198, 'differs by 0.0143')}


def _sums(root) -> dict:
    out = {}
    for ln in (root / P10 / 'logs' / 'SHA256SUMS').read_text().splitlines():
        h, rel = ln.split(None, 1)
        out[rel.strip().removeprefix('./')] = h
    return out


def test_p6_record_pin():
    """The record pin: logs/SHA256SUMS (the record's own hash list, 25 entries) and
    eval/p10b_eval.json have their pinned digests, and every file the verdict pin and the
    reader smokes read matches its SHA256SUMS entry."""
    root = _need(P10 / 'logs' / 'SHA256SUMS', *[P10 / f for f in P6_FILES])
    assert sha_bytes((root / P10 / 'logs' / 'SHA256SUMS').read_bytes()) == SUMS_SHA
    sums = _sums(root)
    assert len(sums) == 25 and sums['eval/p10b_eval.json'] == EVAL_SHA
    for f in P6_FILES:
        assert sha_bytes((root / P10 / f).read_bytes()) == sums[f], f


def test_p6_verdict_pin():
    """The verdict pin: eval/p10b_eval.json at its digest holds every judged criterion of
    record: all judged hold, no failure; B1-B3 and B4 (identities, bound C1, mesh) hold on all
    four runs (C2, C1, native and Haswell); B6 holds with 274 earlier files checked and none
    changed; B5's KF reading is 'adequate' in the five decades to 1e3 rad/s and the high band
    differs by 0.0142 (C2) and 0.0143 (C1)."""
    root = _need(P10 / 'eval' / 'p10b_eval.json')
    f = root / P10 / 'eval' / 'p10b_eval.json'
    assert sha_bytes(f.read_bytes()) == EVAL_SHA
    ev = json.loads(f.read_text())
    assert ev['all_judged_hold'] is True and ev['failures'] == []
    cr = ev['criteria']
    runs = ['C1', 'C1_haswell', 'C2', 'C2_haswell']
    for b in ('B1', 'B2', 'B3'):
        assert all(cr[b][r]['holds'] is True for r in runs), b
    for part in ('identities', 'bound_C1'):
        assert all(cr['B4'][part][r]['holds'] is True for r in runs), part
    assert cr['B4']['mesh']['native']['holds'] is True and cr['B4']['mesh']['haswell']['holds'] is True
    assert cr['B6']['holds'] is True and cr['B6']['records_files_checked'] == 274
    assert cr['B6']['records_changed_or_missing'] == []
    for r in runs:
        kf = cr['B5'][r]['KF']
        assert [kf[b]['reading'] for b in ('1e-2..1e-1', '1e-1..1e0', '1e0..1e1', '1e1..1e2',
                                           '1e2..1e3')] == ['adequate'] * 5, r
        assert (kf['1e3..1e4']['max'], kf['1e3..1e4']['reading']) == KF_HIGH[r], r


def test_p6_reader_smoke_manifest():
    """Reader smoke, run manifest (JSON): ``msrnoise.tfm.readers.read_manifest`` reads C2's
    manifest; its physics digest is the current loader's for the committed C2 case, its case
    digest the record's (before the 2026-11-14 reporting amendment), and every gate passed."""
    root = _need(*[P10 / f for f in P6_FILES])
    _, m = readers.read_manifest(root / P10 / 'C2')
    assert m['physics_sha256'] == _load('C2')['physics_sha256'] == PHYSICS_SHA['C2']
    assert m['case_sha256'] == CASE_SHA_RECORD['C2']
    assert m['verification_passed'] is True
    assert all(g['pass'] is True for g in m['verification']['gates'].values())


def test_p6_reader_smoke_npz():
    """Reader smoke, kernel npz: ``readers.read_npz`` reads C2's arrays, and this module's KF
    of B5 from their replica means reproduces the evaluation's high-band maximum bit for bit."""
    root = _need(*[P10 / f for f in P6_FILES])
    npz = root / P10 / 'C2' / 'tfm_kernel.npz'
    z = {k: readers.read_npz(npz, k) for k in ('omega', 'detector_ids', 'mode_ids', 'K',
                                                'K_variant_two_moment', 'case_sha256')}
    assert str(z['case_sha256']) == CASE_SHA_RECORD['C2']
    assert float(kf_table(z)[5].max()) == KF_HIGH['C2'][0]
