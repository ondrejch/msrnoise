"""load_tfm_case refuses the primary and variant kernel policies run_tfm can
only refuse at its first operator build (TASK-20261007-03 item 3, with the
owner's Q6 and the orchestrator's Q9/Q10 decisions).

run_tfm gives the fixed-source binding to the primary and the variants only
when the binding is on ``source.mesh`` (``bind = binding if bmesh == mesh
else None``), and ``tfm.operator.parse_policy`` refuses a policy whose last
form is binned. Until this card both shapes loaded; ``run_tfm`` then opened
every export (or built the manufactured model) and exited 2 with "needs a
fixed-source kernel" or "must end in a form available on every element".
Now the loader refuses them (ConfigError, CLI exit 2) before any input is
opened. Operators are checked in order (the resolved primary ``operator``,
then each resolved variant in case order), each by:

- 3a (exports only): a binned form (``binned``, ``binned_moment``,
  ``binned_shift``) anywhere in the policy without the binding on the
  source mesh (no ``source.fixed_source``, or ``fixed_source.mesh`` another
  mesh): ``<where>: a binned kernel policy '<p>' ... needs the
  fixed-source binding on the source mesh '<mesh>'`` with the state;
- 3b (exports, bound or not, and manufactured): the last form binned:
  ``<where>: kernel policy '<p>' ends in the binned form '<last>' ... must
  end in a form available on every element (an eigenvalue-moment form,
  instantaneous or exact)``.

The first failure raises; both rules run after every other load-time
refusal (each keeps its message). Accepted cases are unchanged (resolved
config, sha256, physics_sha256: pinned digests of the ``b57263d`` loader,
and re-derived from ``git archive b57263d`` when that commit is present).
L1-L9 of the card, R-3 in tests/test_tfm_c_p3.py.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from msrnoise import config
from msrnoise.tfm import manufactured as mf
from msrnoise.tfm import validate as tfm_validate
from msrnoise.workflows import run_tfm

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests'
CASE_V5 = ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml'
MATERIAL = ROOT / 'configs' / 'materials' / 'msr_1g_baseline.yaml'
GEOMETRY = ROOT / 'configs' / 'geometries' / 'slab_1d_uniform.yaml'
BASE = 'b57263d'                       # master before TASK-20261007-03 P1

BINNED = ('binned', 'binned_moment', 'binned_shift')
STATE = {'none': 'no source.fixed_source', 'R1': "source.fixed_source is on mesh 'R1'"}
BINDING_MSG = "needs the fixed-source binding on the source mesh 'A'"
LAST_MSG = ('must end in a form available on every element (an eigenvalue-moment form, '
            'instantaneous or exact)')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_case(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def exports_dict(*, policy=None, binding='none', variants=None, kernel_check=False):
    """A loader-only exports case on source mesh A (relative dummy pins; the
    loader opens no input, so the hashes do not depend on where it lies).
    ``binding``: 'none' (no source.fixed_source), 'omit' (fixed_source
    without a mesh: the source mesh), 'A' (explicit source mesh) or 'R1'
    (another mesh). ``policy`` None leaves the default policy."""
    d = {'name': 'binned_rule',
         'source': {'kind': 'exports', 'mesh': 'A',
                    'replicas': [{'id': 'r1', 'path': 'r1', 'sha256': '1' * 64},
                                 {'id': 'r2', 'path': 'r2', 'sha256': '2' * 64}],
                    'gate_records': [{'id': 'g3', 'path': 'g3.json', 'sha256': '3' * 64}]},
         'frequency': {'unit': 'rad/s', 'min': 1.0, 'max': 1.0e+3, 'n_points': 4,
                       'spacing': 'log'},
         'operator': {'grouping': 'pooled'},
         'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
         'detectors': [{'id': 'b', 'kind': 'births'}, {'id': 'p', 'kind': 'production'}],
         'outputs': {'format': 'npz', 'dir': 'unused'}}
    if binding != 'none':
        fs = {'id': 'fs', 'path': 'fs', 'sha256': 'f' * 64}
        if binding != 'omit':
            fs['mesh'] = binding
        d['source']['fixed_source'] = fs
    if policy is not None:
        d['operator']['kernel_policy'] = policy
    if variants is not None:
        d['variants'] = copy.deepcopy(variants)
    if kernel_check:
        d['verification'] = {'identity': {'gate_record': 'g3', 'kernel_check': {
            'bands': [{'omega_max': 1.0e+1, 'rtol': 1.0e-3}]}}}
    return d


def v5_dict(*, policy=None, variants=()):
    """The shipped V5 manufactured case (material and geometry by absolute
    path), with an optional primary policy and added variants."""
    d = config.load_yaml(CASE_V5)
    d['source']['material'] = str(MATERIAL)
    d['source']['geometry'] = str(GEOMETRY)
    if policy is not None:
        d.setdefault('operator', {})['kernel_policy'] = policy
    d['variants'] = list(d.get('variants', [])) + copy.deepcopy(list(variants))
    return d


def _refused(tmp_path, d, name='case.yaml') -> str:
    with pytest.raises(config.ConfigError) as info:
        config.load_tfm_case(write_case(tmp_path / name, d))
    return str(info.value)


def _loads(tmp_path, d, name='case.yaml') -> dict:
    return config.load_tfm_case(write_case(tmp_path / name, d))


def assert_binding_msg(msg, where, policy, state):
    """Rule 3a's message."""
    assert msg.startswith(f'{where}: a binned kernel policy'), msg
    assert repr(policy) in msg and BINDING_MSG in msg and STATE[state] in msg, msg
    assert 'ends in the binned form' not in msg, msg


def assert_last_msg(msg, where, policy, last):
    """Rule 3b's message."""
    assert msg.startswith(f'{where}: kernel policy {policy!r} ends in the binned form '
                          f'{last!r}'), msg
    assert LAST_MSG in msg, msg
    assert 'needs the fixed-source binding' not in msg, msg


def test_the_binned_forms_are_the_kernel_module_s_three():
    """The rules' binned set is msrnoise.tfm.kernels.BINNED_FORMS, the forms
    of the schema's kernel_policy pattern that need a fixed-source kernel."""
    import re
    from msrnoise.tfm.kernels import BINNED_FORMS
    assert tuple(BINNED_FORMS) == BINNED
    schema = json.loads((Path(config.__file__).parent / 'schemas' /
                         'tfm_case.schema.json').read_text())
    pattern = schema['$defs']['kernel_policy']['pattern']
    forms = set(re.match(r'\^\(([^)]*)\)', pattern).group(1).split('|'))
    assert {f for f in forms if f.startswith('binned')} == set(BINNED)
    assert forms - set(BINNED) == {'exponential', 'gamma', 'two_moment', 'instantaneous',
                                   'exact'}


# ====================================================================== L1

L1_POLICIES = ['binned>two_moment', 'binned_moment>two_moment', 'binned_shift>two_moment',
               'two_moment>binned_moment>exponential']


@pytest.mark.parametrize('state', ['none', 'R1'])
@pytest.mark.parametrize('policy', L1_POLICIES)
def test_l1_binned_primary_without_the_source_mesh_binding_is_refused(tmp_path, policy,
                                                                      state):
    """L1 (3a). A primary policy with a binned form anywhere, without a
    fixed source or with the binding on another mesh."""
    msg = _refused(tmp_path, exports_dict(policy=policy, binding=state))
    assert_binding_msg(msg, 'operator', policy, state)


# ====================================================================== L2

def test_l2_binned_variant_without_binding_is_refused_by_its_id(tmp_path):
    """L2 (3a). A variant: the offending variant is named by its id."""
    variants = [{'id': 'ok', 'kernel_policy': 'exponential'},
                {'id': 'bin', 'kernel_policy': 'binned>two_moment'}]
    for state in ('none', 'R1'):
        msg = _refused(tmp_path, exports_dict(policy='two_moment', binding=state,
                                              variants=variants), f'{state}.yaml')
        assert_binding_msg(msg, 'variant bin', 'binned>two_moment', state)


def test_l2_the_first_offending_variant_in_case_order_is_named(tmp_path):
    variants = [{'id': 'ok', 'kernel_policy': 'gamma'},
                {'id': 'second', 'kernel_policy': 'two_moment>binned_shift>exponential'},
                {'id': 'third', 'kernel_policy': 'binned>two_moment'}]
    msg = _refused(tmp_path, exports_dict(policy='two_moment', variants=variants))
    assert_binding_msg(msg, 'variant second', 'two_moment>binned_shift>exponential', 'none')
    msg = _refused(tmp_path, exports_dict(policy='two_moment', variants=variants[::-1]), 'r.yaml')
    assert_binding_msg(msg, 'variant third', 'binned>two_moment', 'none')


def test_l2_a_variant_inheriting_a_binned_primary_names_the_primary(tmp_path):
    """A variant without its own policy under a binned primary: the primary
    is checked first and named."""
    msg = _refused(tmp_path, exports_dict(policy='binned_moment>two_moment', binding='R1',
                                          variants=[{'id': 'blind', 'grouping': 'blind'}]))
    assert_binding_msg(msg, 'operator', 'binned_moment>two_moment', 'R1')


# ====================================================================== L3

L3_VARIANTS = [{'id': 'b', 'kernel_policy': 'binned>two_moment'},
               {'id': 's', 'kernel_policy': 'binned_shift>exponential'},
               {'id': 'mid', 'kernel_policy': 'two_moment>binned_moment>exponential'},
               {'id': 'inh', 'grouping': 'blind'},
               {'id': 'tm', 'kernel_policy': 'two_moment'}]

# sha256 and physics_sha256 of the b57263d loader for the accepted cases built
# here (relative pins and manufactured contents: the digests do not depend on
# where the case or the checkout lies)
ACCEPTED_PINS = {
    'bound_omit': ('109d3e234e2e132a25e5902cb71469392c6f8ff56d38b5a5a2bbc79f1887ca72',
                   '26c2cdf7d1fcccc626497c360f9dd7fe327dccf37dde241869f09771695a26d6'),
    'bound_explicit': ('109d3e234e2e132a25e5902cb71469392c6f8ff56d38b5a5a2bbc79f1887ca72',
                       '26c2cdf7d1fcccc626497c360f9dd7fe327dccf37dde241869f09771695a26d6'),
    'bound_default_policy': (
        '109d3e234e2e132a25e5902cb71469392c6f8ff56d38b5a5a2bbc79f1887ca72',
        '26c2cdf7d1fcccc626497c360f9dd7fe327dccf37dde241869f09771695a26d6'),
    'unbound_default_policy': (
        'b2e92844a407795c0d3a5a2713e4f366b092702865434b95ecd566b6930e7941',
        'a5314581fca226dca3b3702ac556b2e1029d11015acc536dd6733b06f1419112'),
    'binding_elsewhere_default_policy': (
        'aae1adf574c7ef7460f88e7757f65834bbf7766d4c0c0683175ff37c61ba2740',
        '3d8631eb655793ddfc05e57b538d9b37e97588025c31ec51aa26f7841b8bbde2'),
    'bound_kernel_check': ('7d6fed41cba6bf960705cedca77d8bd325c6e70dcace078586bbdc978c6378c3',
                           '03633238e2e2fbff408ff3eb35cb44cdc1089043cf75066c9d58f39b50e842d7'),
    'v5_binned_variant': ('96f6a00ea4496d40eae829fcab1b27beaff7e9d3f232cc17f0599e1c4fda5cf1',
                          '01fb36b4ed5cd4db31826d2656bb93b410f1f95f34f557ebb58b018400595148'),
    'v5_binned_primary': ('299c7c1bc6d1105d3713eac86c67a068866058c469ca2b215bd964b8ca5bc51c',
                          '045c74f422470d8453b3c7ca8535115ad0c8c882cc3b119836307db23d758944'),
    'v5_binned_chain': ('b5ecba5288068e18af49623c91fbba651046d7083a3c5e3db017364fc217ed44',
                        '059f4d18a8de1d6139b5be5cc9501cfc5529618f91e3d1c67d66d1b6b060bbe7'),
}


def _accepted_cases():
    """The accepted cases of L3, L4 and L8, by label (dicts)."""
    pol = 'binned_moment>two_moment'
    return {
        'bound_omit': exports_dict(policy=pol, binding='omit', variants=L3_VARIANTS),
        'bound_explicit': exports_dict(policy=pol, binding='A', variants=L3_VARIANTS),
        'bound_default_policy': exports_dict(binding='omit', variants=L3_VARIANTS),
        'unbound_default_policy': exports_dict(variants=[{'id': 'e',
                                                          'kernel_policy': 'exponential'}]),
        'binding_elsewhere_default_policy': exports_dict(binding='R1'),
        'bound_kernel_check': exports_dict(policy=pol, binding='A', kernel_check=True),
        'v5_binned_variant': v5_dict(variants=[{'id': 'bm', 'kernel_policy': pol}]),
        'v5_binned_primary': v5_dict(policy=pol),
        'v5_binned_chain': v5_dict(policy='exact', variants=[
            {'id': 'bs', 'kernel_policy': 'binned_shift>exact'},
            {'id': 'b', 'kernel_policy': 'two_moment>binned>instantaneous'}]),
    }


def test_l3_bound_binned_policies_not_ending_binned_load(tmp_path):
    """L3. A binned primary and binned variants (none ending in a binned
    form) with the binding on the source mesh, its mesh omitted or
    explicit, load with their resolved policies; omitted and explicit hash
    alike."""
    got = {}
    for label in ('bound_omit', 'bound_explicit'):
        c = _loads(tmp_path, _accepted_cases()[label], f'{label}.yaml')
        assert c['source']['fixed_source']['mesh'] == 'A'
        assert c['operator']['kernel_policy'] == 'binned_moment>two_moment'
        assert [v['kernel_policy'] for v in c['variants']] == [
            'binned>two_moment', 'binned_shift>exponential',
            'two_moment>binned_moment>exponential', 'binned_moment>two_moment', 'two_moment']
        got[label] = (c['sha256'], c['physics_sha256'])
    assert got['bound_omit'] == got['bound_explicit']


def test_l3_default_policies_follow_the_binding(tmp_path):
    """The default primary policy is binned only with the binding on the
    source mesh, so no default is refused."""
    cases = _accepted_cases()
    want = {'bound_default_policy': 'binned_moment>two_moment',
            'unbound_default_policy': 'two_moment',
            'binding_elsewhere_default_policy': 'two_moment'}
    for label, policy in want.items():
        assert _loads(tmp_path, cases[label], f'{label}.yaml')['operator']['kernel_policy'] \
            == policy, label


SHIPPED = {   # the committed cases: sha256, physics_sha256, primary, variant policies
    'v5_fv_manufactured_1g': (
        '2e910deed7bb21af43a4015db9e59f4a5a45a2feee87a8b45060ae698e10cf62',
        'dcee11b9d18e49baf31c5e74f0d4d011770c1eb6249e93054ef308ea2e64d74d',
        'exact', ['exact', 'exact']),
    # TFM-C P7c2 (a49a391, c76c05d): A changes only its register pin (case sha256 new,
    # physics_sha256 the P5 one); R1 is the case of record, binned_moment>two_moment
    # bound to the P7c R1 kernel set, two_moment_own explicitly two_moment, the family
    # and blind groupings inherit the binned primary. TFM-C P8b (4e80b65): both add the
    # reporting.wp5 block only (case sha256 new, physics_sha256 unchanged; the c76c05d
    # digests are SHIPPED_PRE_P8B)
    'triga_p3_A': (
        '0de5fc62c99eeff03df27e5b0f3d3da2ac42db117e0cab9ccc6c2696f8b7b7e4',
        '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd',
        'binned_moment>two_moment',
        ['binned>two_moment', 'binned_shift>two_moment', 'two_moment', 'exponential',
         'binned_moment>two_moment', 'binned_moment>two_moment']),
    'triga_p3_R1': (
        '2e0d90ec9223bcc7b8fd14ba187f8e5590f63a41c1b59ad63accee01be7092dc',
        '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524',
        'binned_moment>two_moment',
        ['two_moment', 'binned>two_moment', 'binned_shift>two_moment', 'two_moment',
         'exponential', 'binned_moment>two_moment', 'binned_moment>two_moment']),
}
# the TRIGA cases as at c76c05d (the P7c2 runs of record p7c-r1/r2; equal at 1437e08
# and fc24ac3): the committed files minus the P8b block (tests/tfm_p8b_configs.py)
SHIPPED_PRE_P8B = {
    'triga_p3_A': ('a39ce04b076e964fba96b31d7e1f107e08b38a0e08478e4fc59439a81dbc562c',
                   '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd'),
    'triga_p3_R1': ('22ebab499382ce7520eca33470975f2bfbc3292aadb3027414642fc1de061f9e',
                    '8bb0fad6c281dbf009544fcaa1fa9f6af21aa10f26c9c053d05c6966b9bee524')}
P8B = _load('_tfm_p8b_configs_for_binned_binding', TESTS / 'tfm_p8b_configs.py')
# the P5-era TRIGA cases (configs/tfm/triga_p3_{A,R1}.yaml at P5_ERA, the commit before
# TFM-C P7c2; unchanged since 502693c): the b57263d loader's digests and policies
P5_ERA = '7d3d6f3'
SHIPPED_P5_ERA = {
    'triga_p3_A': (
        'e0b6f032fc302deae47381a171d70fcd2983125a4e41fc5cbd47f07c14191cf3',
        '7848af5845ca521d940c37bb82e0336171b4a401c80e82e30e3c3d12a5c9b9cd',
        'binned_moment>two_moment',
        ['binned>two_moment', 'binned_shift>two_moment', 'two_moment', 'exponential',
         'binned_moment>two_moment', 'binned_moment>two_moment']),
    'triga_p3_R1': (
        'cdbea285d73395d8a1e335520e52c0591670b8786f982e90decd7ae7d8ba0f60',
        'fc1a3233c88260970d1b6375312ecc526b1656f6e092ad7d7396adcfba115d2a',
        'two_moment', ['two_moment', 'exponential', 'two_moment', 'two_moment']),
}


def _git_toplevel(env):
    top = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                         capture_output=True, text=True, timeout=60, env=env)
    return top.stdout.strip() if top.returncode == 0 else None


def p5_era_cases(tmp) -> dict | None:
    """The P5-era TRIGA configs (``git show P5_ERA:configs/tfm/<name>.yaml``,
    run without any GIT_* variable) written under ``tmp/p5era/configs/tfm``
    (the hashes are path-independent: paths as written), or None without
    git, a work tree or that commit (CI's shallow checkout)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    out = {}
    try:
        top = _git_toplevel(env)
        if top is None:
            return None
        for name in SHIPPED_P5_ERA:
            p = subprocess.run(['git', '-C', top, 'show', f'{P5_ERA}:configs/tfm/{name}.yaml'],
                               capture_output=True, timeout=60, env=env)
            if p.returncode != 0:
                return None
            dest = Path(tmp) / 'p5era' / 'configs' / 'tfm' / f'{name}.yaml'
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(p.stdout)
            out[f'p5era_{name}'] = dest
    except (OSError, subprocess.SubprocessError):
        return None
    return out


@pytest.mark.parametrize('name', sorted(SHIPPED))
def test_l3_l9_shipped_tfm_cases_load_unchanged(name):
    """L3/L9. The committed TFM cases load with their pinned case_sha256 (the
    hash of the resolved config) and physics_sha256, and their policies
    (triga_p3_A: binned forms in the primary and four variants, bound on A;
    triga_p3_R1 since P7c2: the binned_moment primary bound to the R1 kernel
    set, two_moment_own two_moment). The P5-era cases are pinned to the
    b57263d loader's digests below."""
    sha, phys, primary, variants = SHIPPED[name]
    c = config.load_tfm_case(ROOT / 'configs' / 'tfm' / f'{name}.yaml')
    assert c['sha256'] == sha and c['physics_sha256'] == phys
    assert config.config_hash(c['resolved_config']) == sha
    assert c['operator']['kernel_policy'] == primary
    assert [v['kernel_policy'] for v in c['variants']] == variants
    if name in SHIPPED_PRE_P8B:            # P8b: the wp5 block alone moved the case sha256
        rc = copy.deepcopy(c['resolved_config'])
        assert rc['reporting'].pop('wp5') == P8B.WP5_RESOLVED
        assert (config.config_hash(rc), phys) == SHIPPED_PRE_P8B[name]


@pytest.mark.parametrize('name', sorted(SHIPPED_PRE_P8B))
def test_l3_l9_pre_p8b_tfm_cases_load_unchanged(name, tmp_path):
    """L3/L9 on the TRIGA cases as at c76c05d (the P7c2 runs of record;
    git show, else the committed file minus the P8b block, either checked
    by its file sha256): the digests and policies of record, no wp5 key."""
    case = name.split('_')[-1]
    c = config.load_tfm_case(P8B.write_pre_p8b(ROOT, tmp_path, case))
    assert (c['sha256'], c['physics_sha256']) == SHIPPED_PRE_P8B[name]
    assert c['operator']['kernel_policy'] == SHIPPED[name][2]
    assert [v['kernel_policy'] for v in c['variants']] == SHIPPED[name][3]
    assert 'wp5' not in (c['reporting'] or {})


@pytest.mark.parametrize('name', sorted(SHIPPED_P5_ERA))
def test_l3_l9_p5_era_tfm_cases_load_unchanged(name, tmp_path):
    """L3/L9 on the P5-era TRIGA cases (the configs of the P5 and P7b3
    runs, read from commit P5_ERA; skipped without it): the b57263d
    loader's case_sha256 and physics_sha256 and their policies (R1:
    two_moment, the P2 binding on A). P7c2 changed A's register pin only,
    so its physics_sha256 is the committed one."""
    cases = p5_era_cases(tmp_path)
    if cases is None:
        pytest.skip(f'commit {P5_ERA} not available (no git history)')
    sha, phys, primary, variants = SHIPPED_P5_ERA[name]
    c = config.load_tfm_case(cases[f'p5era_{name}'])
    assert c['sha256'] == sha and c['physics_sha256'] == phys
    assert config.config_hash(c['resolved_config']) == sha
    assert c['operator']['kernel_policy'] == primary
    assert [v['kernel_policy'] for v in c['variants']] == variants
    if name == 'triga_p3_A':
        assert SHIPPED[name][1] == phys and SHIPPED[name][0] != sha
    else:
        assert SHIPPED[name][1] != phys and SHIPPED[name][0] != sha


# ================================================================= L4, L8

def test_l4_l8i_manufactured_binned_policies_not_ending_binned_load(tmp_path):
    """L4, L8 (i), (iii). A manufactured case needs no binding (its exact
    histogram is the fixed source): V5 with a binned_moment>two_moment
    variant, with that primary, and with binned forms inside exact- and
    instantaneous-ending chains, loads."""
    cases = _accepted_cases()
    c = _loads(tmp_path, cases['v5_binned_variant'], 'v.yaml')
    assert [v['kernel_policy'] for v in c['variants']][-1] == 'binned_moment>two_moment'
    assert c['source']['kind'] == 'manufactured' and 'fixed_source' not in c['source']
    c = _loads(tmp_path, cases['v5_binned_primary'], 'p.yaml')
    assert c['operator']['kernel_policy'] == 'binned_moment>two_moment'
    assert [v['kernel_policy'] for v in c['variants']] == ['binned_moment>two_moment'] * 2
    c = _loads(tmp_path, cases['v5_binned_chain'], 'c.yaml')
    assert [v['kernel_policy'] for v in c['variants']][-2:] == [
        'binned_shift>exact', 'two_moment>binned>instantaneous']


def test_l4_l8i_a_manufactured_binned_variant_runs(tmp_path, capsys):
    """L4, L8 (i), the optional run. A small manufactured slab (the V5
    material, 30 cm, 12 reflecting cells) with an exact primary and a
    binned_moment>two_moment variant runs with exit 0: the variant uses
    binned_moment on every element (its exact histogram), and the FV gate
    covers the exact primary only."""
    geo = write_case(tmp_path / 'geo.yaml', {'name': 'slab_small', 'type': 'slab_1d',
                                             'units': {'length_cm': 'cm'}, 'length_cm': 30.0,
                                             'n_cells': 12, 'bc': 'reflecting'})
    case = write_case(tmp_path / 'small.yaml', {
        'name': 'binned_rule_small',
        'source': {'kind': 'manufactured', 'material': str(MATERIAL), 'geometry': str(geo)},
        'frequency': {'unit': 'rad/s', 'min': 1.0, 'max': 1.0e+3, 'n_points': 4,
                      'spacing': 'log'},
        'operator': {'kernel_policy': 'exact'},
        'variants': [{'id': 'bm', 'kernel_policy': 'binned_moment>two_moment'}],
        'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
        'detectors': [{'id': 'b', 'kind': 'births'}, {'id': 'f', 'kind': 'flux'}],
        'outputs': {'format': 'npz', 'dir': 'unused'}})
    out = tmp_path / 'out'
    assert run_tfm.main([str(case), '--output-dir', str(out)]) == 0, capsys.readouterr().err
    man = json.loads((out / 'manifest.json').read_text())
    (bm,) = man['kernel_policy']['bm']
    assert bm['kernel_policy'] == 'binned_moment>two_moment'
    assert bm['form_shares']['share'] == {'binned_moment': 1.0}
    assert set(man['verification']['gates']['fv_reference']['per_operator']) == {'primary'}


def test_l8ii_manufactured_variant_ending_binned_is_refused(tmp_path):
    """L8 (ii), (vi). V5 plus a variant binned_moment: the 3b message
    naming the variant, never the binding message."""
    msg = _refused(tmp_path, v5_dict(variants=[{'id': 'bm', 'kernel_policy': 'binned_moment'}]))
    assert_last_msg(msg, 'variant bm', 'binned_moment', 'binned_moment')


@pytest.mark.parametrize('policy, last', [('two_moment>binned', 'binned'),
                                          ('binned_shift', 'binned_shift'),
                                          ('exact>binned_moment', 'binned_moment')])
def test_l8iv_manufactured_primary_ending_binned_is_refused(tmp_path, policy, last):
    """L8 (iv), (vi). V5 with a primary ending in a binned form: the 3b
    message naming the operator (its variants inherit it, the primary is
    named first)."""
    assert_last_msg(_refused(tmp_path, v5_dict(policy=policy)), 'operator', policy, last)


# ====================================================================== L7

L7_POLICIES = [('binned_moment', 'binned_moment'), ('binned', 'binned'),
               ('binned_shift', 'binned_shift'), ('two_moment>binned', 'binned'),
               ('exponential>binned_shift', 'binned_shift'),
               ('binned>binned_moment', 'binned_moment')]


@pytest.mark.parametrize('state', ['none', 'R1'])
@pytest.mark.parametrize('policy, last', L7_POLICIES)
def test_l7i_unbound_policy_ending_binned_gets_the_binding_message(tmp_path, policy, last,
                                                                    state):
    """L7 (i). Unbound: the binding rule is checked first."""
    assert_binding_msg(_refused(tmp_path, exports_dict(policy=policy, binding=state)),
                       'operator', policy, state)


@pytest.mark.parametrize('binding', ['omit', 'A'])
@pytest.mark.parametrize('policy, last', L7_POLICIES)
def test_l7ii_bound_policy_ending_binned_is_refused(tmp_path, policy, last, binding):
    """L7 (ii). Bound (mesh omitted or explicit): the last-form message."""
    assert_last_msg(_refused(tmp_path, exports_dict(policy=policy, binding=binding)),
                    'operator', policy, last)


def test_l7iii_bound_variant_ending_binned_is_refused(tmp_path):
    """L7 (iii)."""
    variants = [{'id': 'ok', 'kernel_policy': 'two_moment'},
                {'id': 'b', 'kernel_policy': 'binned_shift'}]
    msg = _refused(tmp_path, exports_dict(policy='binned_moment>two_moment', binding='A',
                                          variants=variants))
    assert msg.startswith("variant b: kernel policy 'binned_shift' ends in the binned form "
                          "'binned_shift'"), msg
    assert_last_msg(msg, 'variant b', 'binned_shift', 'binned_shift')


def test_l7iv_variant_inheriting_a_bound_binned_last_primary_names_the_primary(tmp_path):
    """L7 (iv)."""
    msg = _refused(tmp_path, exports_dict(policy='binned_moment', binding='omit',
                                          variants=[{'id': 'fam', 'grouping': 'family'}]))
    assert_last_msg(msg, 'operator', 'binned_moment', 'binned_moment')


def test_l7v_kernel_check_with_a_binned_moment_alone_primary_is_refused(tmp_path):
    """L7 (v). The kernel check needs a bound primary starting with
    binned_moment: binned_moment alone passes that rule and the last-form
    rule refuses it."""
    assert_last_msg(_refused(tmp_path, exports_dict(policy='binned_moment', binding='A',
                                                    kernel_check=True)),
                    'operator', 'binned_moment', 'binned_moment')
    c = _loads(tmp_path, exports_dict(policy='binned_moment>two_moment', binding='A',
                                      kernel_check=True), 'ok.yaml')
    assert 'kernel_check' in c['verification']['identity']


# ====================================================================== L6

def test_l6_the_kernel_check_refusals_keep_their_message(tmp_path):
    """L6. A binned primary with the kernel check and no binding (or the
    binding elsewhere) gets the kernel_check refusal, not the new rule:
    the new rules run after _tfm_p5_blocks."""
    for state in ('none', 'R1'):
        msg = _refused(tmp_path, exports_dict(policy='binned_moment>two_moment', binding=state,
                                              kernel_check=True), f'{state}.yaml')
        assert 'verification.identity.kernel_check needs the fixed-source binding on the ' \
               'source mesh' in msg and 'a binned kernel policy' not in msg, msg


def _edit(d, *path_values):
    for path, value in path_values:
        cur = d
        for key in path[:-1]:
            cur = cur[key]
        cur[path[-1]] = value
    return d


ORDER_CASES = [
    # manufactured refusals (before the new rules) with a binned-last variant
    ('manufactured_absorption_detector',
     lambda: _edit(v5_dict(variants=[{'id': 'bm', 'kernel_policy': 'binned_moment'}]),
                   (('detectors',), [{'id': 'a', 'kind': 'absorption'}])),
     'the absorption detector uses the two-moment absorption kernel'),
    ('manufactured_pooled_shape',
     lambda: v5_dict(variants=[{'id': 'bm', 'kernel_policy': 'binned_moment',
                                'shape_source': 'pooled'}]),
     'shape_source must be own'),
    ('manufactured_identity_block',
     lambda: _edit(v5_dict(policy='two_moment>binned'),
                   (('verification', 'identity'), {'gate_record': 'g'})),
     'verification.identity and reporting apply to exports sources only'),
    ('manufactured_kernel_forms_mode',
     lambda: _edit(v5_dict(policy='two_moment>binned'),
                   (('verification', 'kernel_forms', 'mode'), 'nope')),
     "verification.kernel_forms: unknown mode id 'nope'"),
    # exports refusals with an unbound binned policy
    ('exports_flux_detector',
     lambda: _edit(exports_dict(policy='binned_moment>two_moment'),
                   (('detectors',), [{'id': 'f', 'kind': 'flux'}])),
     'the flux detector needs a manufactured source'),
    ('exports_pooled_one_replica',
     lambda: _edit(exports_dict(policy='binned_moment', variants=[
         {'id': 'p', 'shape_source': 'pooled'}]),
         (('source', 'replicas'), [{'id': 'r1', 'path': 'r1', 'sha256': '1' * 64}])),
     'shape_source pooled needs at least two replicas'),
    ('exports_fv_reference',
     lambda: _edit(exports_dict(policy='binned'),
                   (('verification',), {'fv_reference': {'rtol': 1.0e-9}})),
     'verification.fv_reference applies to manufactured sources only'),
    ('exports_same_pin',
     lambda: _edit(exports_dict(policy='binned_moment>two_moment'),
                   (('source', 'replicas', 1, 'sha256'), '1' * 64)),
     'pin the same sha256'),
    ('exports_eigen_variant',
     lambda: _edit(exports_dict(policy='binned_shift', binding='omit', variants=[
         {'id': 'g', 'kernel_policy': 'gamma', 'delayed_kernel': 'instantaneous'}]),
         (('verification',), {'identity': {'gate_record': 'g3',
                                           'lambda_conventions': {'rtol': 1.0e-6,
                                                                  'eigen_variant': 'g'}}})),
     "'g' is not an eigenvalue-moment operator"),
]


@pytest.mark.parametrize('label, build, want', ORDER_CASES, ids=[c[0] for c in ORDER_CASES])
def test_l6_every_earlier_refusal_keeps_its_message(tmp_path, label, build, want):
    """The new rules run after every other load-time refusal of both source
    kinds: a case that also has an offending policy keeps the earlier
    message."""
    msg = _refused(tmp_path, build())
    assert want in msg, msg
    assert 'a binned kernel policy' not in msg and 'ends in the binned form' not in msg, msg


# ============================================================= L5, L8 (v)

@pytest.fixture(scope='module')
def synthetic(tmp_path_factory):
    """Synthetic TFM-B exports (the P1 helpers through the P2a module, as
    the P3 ``exports`` fixture builds them): two TFM-B P3 replicas (build 2,
    physical M2; replica 2 with 1.3x flight times) with their gates_v2
    record and a P2 fixed-source kernel on mesh A (build 1) with its
    record."""
    p2a = _load('_tfm_c_p2a_helpers_for_binned_rule', TESTS / 'test_tfm_c_p2a.py')
    p1 = p2a.P1
    tmp = tmp_path_factory.mktemp('binned_rule_exports')
    p3 = _load('_tfm_c_p3_helpers_for_binned_rule', TESTS / 'test_tfm_c_p3.py')
    reps = [p1.make(tmp, 'p3', seed=s, build=p1.BUILD_2) for s in (1, 2)]
    for r in reps:
        r.rewrite(p2a._physical_m2())
    reps[1].rewrite(p3._time_scaled(1.3))  # replica 2: other flight times (a distinct pin)
    g3 = p1.write_gate_record(tmp, 'TFM-B P3', name='g3', exports=reps, builds=(p1.BUILD_2,))
    fs = p1.make_fs(tmp, name='fs', build=p1.BUILD_1, drop=[(10, 10)])
    g2 = p1.write_gate_record(tmp, 'TFM-B P2', name='g2', fixed_source=fs, builds=(p1.BUILD_1,))
    return {'reps': reps, 'fs': fs, 'g2': g2, 'g3': g3, 'sha': p1.sha256}


def synthetic_case(ex, *, mesh='A', binding=None, policy='binned_moment>two_moment'):
    """An exports case on the synthetic exports (source mesh ``mesh``; the
    fixed-source kernel bound on ``binding``, None for no fixed source)."""
    sha = ex['sha']
    src = {'kind': 'exports', 'mesh': mesh,
           'replicas': [{'id': f'r{i + 1}', 'path': str(r.root), 'sha256': sha(r.npz)}
                        for i, r in enumerate(ex['reps'])],
           'gate_records': [{'id': 'g2', 'path': str(ex['g2'][0]), 'sha256': ex['g2'][1]},
                            {'id': 'g3', 'path': str(ex['g3'][0]), 'sha256': ex['g3'][1]}]}
    if binding is not None:
        src['fixed_source'] = {'id': 'fs', 'path': str(ex['fs'].root),
                               'sha256': sha(ex['fs'].npz), 'mesh': binding}
    return {'name': 'binned_rule_cli', 'source': src,
            'frequency': {'unit': 'rad/s', 'min': 1.0e+1, 'max': 1.0e+5, 'n_points': 3,
                          'spacing': 'log'},
            'operator': {'grouping': 'pooled', 'kernel_policy': policy},
            'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'}],
            'detectors': [{'id': 'b', 'kind': 'births'}],
            'outputs': {'format': 'npz', 'dir': 'unused'}}


@pytest.fixture
def spies(monkeypatch):
    """Counts of every input opening and model build run_tfm could reach."""
    calls = {'open_artifact': 0, 'load_gate_record': 0, 'from_config': 0, '_run_exports': 0,
             '_run_manufactured': 0}

    def spy(owner, name):
        real = getattr(owner, name)

        def wrapped(*args, **kwargs):
            calls[name] += 1
            return real(*args, **kwargs)
        monkeypatch.setattr(owner, name, wrapped)
    spy(tfm_validate, 'open_artifact')
    spy(tfm_validate, 'load_gate_record')
    spy(mf, 'from_config')
    spy(run_tfm, '_run_exports')
    spy(run_tfm, '_run_manufactured')
    return calls


L5_CASES = {   # card probe: (source mesh, binding mesh, policy, rule, where-free message head)
    'a_no_binding': ('A', None, 'binned_moment>two_moment', '3a', 'none'),
    'b_binding_elsewhere': ('R1', 'A', 'binned_moment>two_moment', '3a', 'A'),
    'd_bound_binned_alone': ('A', 'A', 'binned_moment', '3b', None),
}


@pytest.mark.parametrize('label', sorted(L5_CASES))
def test_l5_run_tfm_exits_2_at_load_before_opening_any_input(tmp_path, capsys, synthetic,
                                                             spies, label):
    """L5. run_tfm on the card's probes (a), (b), (d) over real synthetic
    exports exits 2 with the rule's message, no output directory, and zero
    open_artifact / load_gate_record calls (before: 2, 3 and 3 openings,
    then "needs a fixed-source kernel" resp. "must end in a form available
    on every element" at the first operator build)."""
    mesh, binding, policy, rule, state = L5_CASES[label]
    case = write_case(tmp_path / f'{label}.yaml',
                      synthetic_case(synthetic, mesh=mesh, binding=binding, policy=policy))
    out = tmp_path / 'out'
    rc = run_tfm.main([str(case), '--output-dir', str(out)])
    err = capsys.readouterr().err
    assert (rc, spies) == (2, dict.fromkeys(spies, 0)), (rc, spies, err)
    assert err.startswith('tfm case failed: operator: ') and err.endswith('\n'), err
    msg = err[len('tfm case failed: '):-1]
    if rule == '3a':
        assert msg.startswith('operator: a binned kernel policy') and repr(policy) in msg, msg
        assert f'needs the fixed-source binding on the source mesh {mesh!r}' in msg, msg
        assert ('no source.fixed_source' if state == 'none'
                else f'source.fixed_source is on mesh {state!r}') in msg, msg
    else:
        assert_last_msg(msg, 'operator', policy, policy.split('>')[-1])
    assert not out.exists()


def test_l5_the_bound_synthetic_case_opens_its_inputs(tmp_path, synthetic, spies):
    """Control of L5: the same bound exports with a policy that does not end
    in a binned form passes the loader and opens the two replicas and the
    fixed-source kernel (the spies see run_tfm's openings)."""
    case = write_case(tmp_path / 'ok.yaml', synthetic_case(synthetic, binding='A',
                                                           policy='binned_moment>two_moment'))
    rc = run_tfm.main([str(case), '--output-dir', str(tmp_path / 'out')])
    assert rc in (0, 1)
    assert spies['open_artifact'] == 3 and spies['_run_exports'] == 1


def test_l8v_run_tfm_refuses_the_manufactured_binned_last_variant_at_load(tmp_path, capsys,
                                                                          spies):
    """L8 (v). run_tfm on V5 plus a variant binned_moment exits 2 at load
    with the 3b message (before: after building the model), builds no model
    and writes no output directory."""
    case = write_case(tmp_path / 'v5bm.yaml',
                      v5_dict(variants=[{'id': 'bm', 'kernel_policy': 'binned_moment'}]))
    out = tmp_path / 'out'
    rc = run_tfm.main([str(case), '--output-dir', str(out)])
    err = capsys.readouterr().err
    assert (rc, spies) == (2, dict.fromkeys(spies, 0)), (rc, spies, err)
    assert err.startswith('tfm case failed: variant bm: kernel policy ') and err.endswith('\n')
    assert_last_msg(err[len('tfm case failed: '):-1], 'variant bm', 'binned_moment',
                    'binned_moment')
    assert not out.exists()


# ====================================================================== L9

def _fake_exports(tmp):
    """Stand-ins for the P3/P5 synthetic-export fixtures (the loader reads
    only paths and pins)."""
    tmp = Path(tmp)

    def sha(path):
        return hashlib.sha256(str(path).encode()).hexdigest()

    def export(name):
        return SimpleNamespace(root=tmp / name, npz=tmp / name / f'{name}.npz')
    return {'reps': [export(f'rep{i}') for i in range(1, 5)], 'fs': export('fs'),
            'g2': (tmp / 'g2' / 'manifest.json', 'a' * 64),
            'g3': (tmp / 'g3' / 'manifest.json', 'b' * 64), 'sha': sha}


def l9_cases(tmp) -> dict:
    """Every case of the card's L9 list that loads today, written under
    ``tmp``: the shipped TFM cases, and the P5-era TRIGA cases of commit
    P5_ERA when git has it (p5era_*); P3 v5_dict and small_case; P3
    _exports_dict and exports_case; P5 p5_dict; P5 p5x_case in the A and
    R1 layouts; the accepted cases of L3/L4/L8; on a tree with tfm-c's P7b3
    tests, its p7_dict (checked by the current loader only)."""
    tmp = Path(tmp)
    p3 = _load('_l9_test_tfm_c_p3', TESTS / 'test_tfm_c_p3.py')
    p5 = _load('_l9_test_tfm_c_p5', TESTS / 'test_tfm_c_p5.py')
    out = {name: ROOT / 'configs' / 'tfm' / f'{name}.yaml' for name in SHIPPED}
    out.update(p5_era_cases(tmp) or {})
    out['p3_v5_dict'] = write_case(tmp / 'p3_v5.yaml', p3.v5_dict())
    out['p3_small_case'] = p3.small_case(tmp / 'small')
    out['p3_exports_dict'] = write_case(tmp / 'p3_exports_dict.yaml', p3._exports_dict(tmp))
    ex = _fake_exports(tmp / 'ex')
    out['p3_exports_case'] = p3.exports_case(tmp / 'p3x', dict(ex, reps=ex['reps'][:2]))
    out['p5_dict'] = write_case(tmp / 'p5_dict.yaml', p5.p5_dict(tmp))
    out['p5x_case_A'] = p5.p5x_case(ex, tmp / 'p5x', name='p5x_A')
    out['p5x_case_R1'] = p5.p5x_case(ex, tmp / 'p5x', name='p5x_R1', mesh='R1', fs_mesh='A',
                                     edits={
        ('operator',): {'grouping': 'pooled', 'shape_source': 'pooled'},
        ('regions',): [{'id': 'lo', 'bin_range': [0, 3]}, {'id': 'hi', 'bin_range': [3, 6]}],
        ('verification', 'identity', 'kernel_check'): p5._DEL,
        ('verification', 'identity', 'lambda_conventions'): {'rtol': 1.0e-2},
        ('reporting', 'cross_mesh'): {'id': 'A', 'mesh': 'A', 'modes': ['nu', 'src'],
                                      'detectors': ['births', 'production'],
                                      'operator': {'shape_source': 'pooled'},
                                      'floor': {'eps_rel': 2.0e-2}},
        ('variants',): [{'id': 'tm_own', 'shape_source': 'own'}],
        ('reporting', 'systematics'): [{'id': 'shape', 'variants': ['tm_own']}]})
    for label, d in _accepted_cases().items():
        out[label] = write_case(tmp / 'accepted' / f'{label}.yaml', d)
    return out


def test_l9_every_listed_case_loads_and_keeps_the_resolved_policies(tmp_path):
    """L9 (current loader). Every listed case loads; P5 p5x in the R1
    layout resolves the default primary (two_moment, the binding is on A)
    and its cross-mesh operator binned; on a merged tree tfm-c's p7_dict
    loads too."""
    cases = l9_cases(tmp_path)
    loaded = {label: config.load_tfm_case(path) for label, path in cases.items()}
    assert loaded['p5x_case_R1']['operator']['kernel_policy'] == 'two_moment'
    assert loaded['p5x_case_R1']['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    assert loaded['p5x_case_A']['operator']['kernel_policy'] == 'binned_moment>two_moment'
    assert loaded['p3_exports_dict']['operator']['kernel_policy'] == 'two_moment'
    p7 = TESTS / 'test_tfm_c_p7b3.py'
    if p7.is_file():                       # a merged tree with tfm-c (S6)
        mod = _load('_l9_test_tfm_c_p7b3', p7)
        config.load_tfm_case(write_case(tmp_path / 'p7.yaml', mod.p7_dict(tmp_path)))


def test_l9_pinned_digests_of_the_accepted_cases(tmp_path):
    """L3/L9 (pinned). The accepted cases built here (relative pins, path-
    independent hashes) give the b57263d loader's sha256 and
    physics_sha256."""
    cases = _accepted_cases()
    got = {}
    for label in ACCEPTED_PINS:
        c = _loads(tmp_path, cases[label], f'{label}.yaml')
        got[label] = (c['sha256'], c['physics_sha256'])
    assert got == ACCEPTED_PINS


_BASE_DUMP = '''
import json, sys
from msrnoise import config
import msrnoise
out = {'__file__': msrnoise.__file__}
for label, path in json.loads(sys.argv[1]).items():
    try:
        c = config.load_tfm_case(path)
        out[label] = {'resolved_config': c['resolved_config'], 'sha256': c['sha256'],
                      'physics_sha256': c['physics_sha256']}
    except config.ConfigError as exc:
        out[label] = {'refused': str(exc)}
print(json.dumps(out))
'''


def _base_src(tmp) -> Path | None:
    """src/ of commit BASE (git archive at the work tree's top level, so the
    pathspec is the repository's src wherever this tree lies), or None
    without git, a work tree or that commit."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        top = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, timeout=60, env=env)
        if top.returncode != 0:
            return None
        p = subprocess.run(['git', '-C', top.stdout.strip(), 'archive', '--format=tar', BASE,
                            'src'], capture_output=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    dest = Path(tmp) / 'base'
    dest.mkdir()
    with tarfile.open(fileobj=io.BytesIO(p.stdout)) as tf:
        tf.extractall(dest, filter='data')
    return dest / 'src'


# listed cases the b57263d loader cannot load: the P7c2 R1 case of record binds a
# kernel set (source.fixed_source.replicas, TFM-C P7b3) and a cross-mesh binding,
# which that schema does not have (pre_p8b_triga_p3_R1, the config at c76c05d); its
# P5-era config (p5era_triga_p3_R1) is compared. Since P8b (4e80b65) both committed
# TRIGA cases carry reporting.wp5, which that schema does not have either (R1 is
# refused on its first violation, either one); the A case of record before P8b
# (pre_p8b_triga_p3_A: the register pin only) is compared
BASE_REFUSES = {
    'pre_p8b_triga_p3_R1': "tfm_case validation failed: $.reporting.cross_mesh: "
                           "Additional properties are not allowed ('fixed_source' was "
                           "unexpected)",
    'triga_p3_A': "tfm_case validation failed: $.reporting: Additional properties are not "
                  "allowed ('wp5' was unexpected)",
    'triga_p3_R1': "tfm_case validation failed: $.reporting"}


def test_l9_digests_equal_the_base_loader(tmp_path):
    """L9 (re-derived). Every listed case gives the b57263d loader's resolved
    config, sha256 and physics_sha256 (the base loader runs from git
    archive b57263d in a child; skipped without that commit, e.g. CI's
    shallow checkout). The P5-era TRIGA cases are listed (from P5_ERA) and
    equal; the P7c2 R1 case of record (as at c76c05d) is refused by that
    loader's schema (BASE_REFUSES), and the A case of record before P8b
    (register pin only) equals; the committed TRIGA cases (P8b: with
    reporting.wp5) are refused by that schema."""
    src = _base_src(tmp_path)
    if src is None:
        pytest.skip(f'commit {BASE} not available (no git history)')
    cases = l9_cases(tmp_path / 'cases')
    for case in ('A', 'R1'):
        cases[f'pre_p8b_triga_p3_{case}'] = P8B.write_pre_p8b(ROOT, tmp_path / 'cases', case)
    assert {'p5era_triga_p3_A', 'p5era_triga_p3_R1', 'triga_p3_A',
            'pre_p8b_triga_p3_A', 'pre_p8b_triga_p3_R1'} <= set(cases)
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['PYTHONPATH'] = str(src)
    p = subprocess.run([sys.executable, '-c', _BASE_DUMP,
                        json.dumps({k: str(v) for k, v in cases.items()})],
                       cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    base = json.loads(p.stdout)
    assert Path(base.pop('__file__')).resolve().is_relative_to(src.resolve())
    assert set(base) == set(cases)
    for label, path in cases.items():
        c = config.load_tfm_case(path)
        if label in BASE_REFUSES:
            assert base[label]['refused'].startswith(BASE_REFUSES[label]), (label, base[label])
            continue
        assert 'refused' not in base[label], (label, base[label])
        assert base[label]['sha256'] == c['sha256'], label
        assert base[label]['physics_sha256'] == c['physics_sha256'], label
        assert base[label]['resolved_config'] == json.loads(json.dumps(c['resolved_config'])), \
            label


def test_l9_the_refused_shapes_loaded_at_the_base(tmp_path):
    """The refused shapes are new refusals: the b57263d loader accepted each
    (L1, L2, L7, L8 (ii), (iv) samples), so they fail before this card
    (skipped without that commit)."""
    src = _base_src(tmp_path)
    if src is None:
        pytest.skip(f'commit {BASE} not available (no git history)')
    shapes = {
        'l1': exports_dict(policy='binned>two_moment'),
        'l1_elsewhere': exports_dict(policy='two_moment>binned_moment>exponential',
                                     binding='R1'),
        'l2': exports_dict(policy='two_moment', variants=[
            {'id': 'bin', 'kernel_policy': 'binned>two_moment'}]),
        'l7_bound': exports_dict(policy='two_moment>binned', binding='A'),
        'l7_kernel_check': exports_dict(policy='binned_moment', binding='A', kernel_check=True),
        'l8_variant': v5_dict(variants=[{'id': 'bm', 'kernel_policy': 'binned_moment'}]),
        'l8_primary': v5_dict(policy='two_moment>binned')}
    paths = {k: str(write_case(tmp_path / 'shapes' / f'{k}.yaml', d)) for k, d in shapes.items()}
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['PYTHONPATH'] = str(src)
    p = subprocess.run([sys.executable, '-c', _BASE_DUMP, json.dumps(paths)], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    base = json.loads(p.stdout)
    base.pop('__file__')
    assert {k: 'refused' in v for k, v in base.items()} == dict.fromkeys(shapes, False)
    for k, path in paths.items():
        with pytest.raises(config.ConfigError):
            config.load_tfm_case(path)
