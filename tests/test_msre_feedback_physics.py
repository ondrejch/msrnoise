"""TASK-20261111-01 P5: the MSRE comparison rerun with the at-power state and
decay heat (``scripts/msre_feedback_physics.py``,
``configs/feedback/msre_physics.yaml``). The P5c script
(``scripts/msre_feedback_compare.py``) and the P6c script
(``scripts/msre_feedback_plant.py``) are imported unchanged; their own
tests are in ``tests/test_msre_feedback_compare.py`` and
``tests/test_msre_feedback_plant.py``.

References are made here from the card and from the library, never from the
script's outputs:

* the P5c script byte-identical to its pin (owner ruling 2026-11-17, which
  replaces the card's "run without --physics plans P5c's 217 units");
* the plan: 320 ids written out here from the card's sets (sys 4, v6 4,
  a1 36, d1 48, d2 48, d3a-c 144, b1 36), their per-set counts, the order
  pinned by a digest, 10 or 11 salt units in each chunk of 8;
* the loader: every card value refused when changed;
* 16-cell units in process (four frequencies): the kernel power against
  ``feedback.kernel`` / ``at_power.solve`` + ``at_power.kernel`` built here
  (decay model, r_T, plant), rho_A about the state by central differences
  of the FV mode (``at_power._eigen``), K_rho = power/rho_A, the held inlet
  (the fixed point on the core-deposited fraction written out here, the
  implied sink), V10 and its failure paths, the tolerance spec covering every
  key a unit writes;
* the readings and their floor phrases on synthetic inputs, ``summary`` on a
  16-cell set with stand-in P5c and P6c summaries (V1, V7, V10, V11, the
  reference chosen per unit), and tampered copies;
* the run of record (``feedback/2026-11-18/atpower-p5-run-M4096`` and
  ``atpower-p5-summary-M4096``; gitignored 00runs/, skipped when absent;
  MSRNOISE_P5_PHYSICS_RUNS or the checkout's, or its main checkout's,
  ``00runs``): V1-V8, V10, V11 pass, the 320 units, the plan order against
  the chunk records, every unit re-judged, the reported phrases re-derived
  from the stored changes. ``summary`` replaying the record is opt in
  (MSRNOISE_P5_PHYSICS_REPLAY=1). The record's plant script is pinned as
  the compare script is (TASK-20261124-03 P2): its sha256 is
  PLANT_PIN_RECORD, the blob PLANT_PIN_BLOB hashes to it, and this tree's
  plant script differs only in summary_p6c and its docstring.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_feedback_physics.py'
COMPARE_SCRIPT = ROOT / 'scripts' / 'msre_feedback_compare.py'
PLANT_SCRIPT = ROOT / 'scripts' / 'msre_feedback_plant.py'
PHYS_YAML = ROOT / 'configs' / 'feedback' / 'msre_physics.yaml'
COMPARE_PIN = 'd128636a2d79794701ffdbde7e88a958f302e98af1e99d12cc3a64226d27fbd5'
#: the plant script the P5 records ran on (TASK-20261124-03 P2 changed summary_p6c only)
PLANT_PIN_RECORD = 'a40e28220a386158e1733983a652c3d805721691c1d9bf27637b9ccb5bb9afcd'
PLANT_PIN_BLOB = '2b01a065962d8e3624c315315471975afbfcb82c'      # git blob id of that file
PLAN_ORDER_SHA = {4096: 'a0e31e99e9ec523bd68dfddbbb63573f2fa18b5ca626cec8a369d150c9639561',
                  16: 'cb8d34936b14d418ab680c661995745963421ef38905e891df9234fca852997c'}
THREAD_VARS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS')
RUNS_ENV = 'MSRNOISE_P5_PHYSICS_RUNS'
REPLAY_ENV = 'MSRNOISE_P5_PHYSICS_REPLAY'
P5_DATE = Path('feedback') / '2026-11-18'
SUMMARY_REL = P5_DATE / 'atpower-p5-summary-M4096' / 'summary.json'
SUMMARY_SHA = '2ce65bfb8c5520b3b70ab008d7cb60587b8b077f1c6a8e7b49fbf8992b4f4e4e'       # superseded (r1)
SUMMARY_R2_REL = P5_DATE / 'atpower-p5-summary-M4096-r2' / 'summary.json'
SUMMARY_R2_SHA = 'd5af21d6f83b7d33e76157891af30d444fbaac1e45cddeeca7302ad79a71e19d'
GATHER_REL = Path('fb-atpower-p5-run-2026-11-18-gathered-overlap') / 'gather.json'
FEW_OMEGA = (2.0e-3, 0.09, 0.3, 2.0)
POWERS = (1.0, 5.0, 8.0)
FUELS = ('235U', '233U')
E1 = {'d3a': (0.066, 0.0053), 'd3b': (0.0053, 0.066), 'd3c': (0.0564, 0.0053)}


def _load_script():
    name = 'msre_feedback_physics_p5_under_test'
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


PH = _load_script()
MC = PH.mfc                            # the P5c module the script runs on
MP = PH.mfp                            # the P6c module
UsageError = MC.UsageError


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean_env(**extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env.update(extra)
    return env


class _EnvGuard:
    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in THREAD_VARS}

    def __exit__(self, *a):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _main(argv) -> int:
    with _EnvGuard():
        return PH.main([str(a) for a in argv])


def _runs_dir(tmp_path) -> Path:
    d = tmp_path / '00runs'
    d.mkdir(exist_ok=True)
    return d


@functools.lru_cache(maxsize=None)
def _cfgs() -> dict:
    return PH._load_cfgs(PH.SHIPPED_CONFIGS)


# =============================================================================
# the P5c script is unchanged (replaces "run without --physics plans 217 units")
# =============================================================================
def test_compare_script_is_byte_identical_to_its_pin():
    assert _sha(COMPARE_SCRIPT) == COMPARE_PIN


def test_physics_script_imports_the_pinned_modules():
    assert Path(MC.__file__).resolve() == COMPARE_SCRIPT.resolve()
    assert Path(MP.__file__).resolve() == PLANT_SCRIPT.resolve()
    assert PH.P5C_SUMMARY_SHA256 == '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'
    assert PH.P6C_SUMMARY_SHA256 == '3e1093b4f4d587e5bb6b42bbc68059e2dd918fd9f16b5670c39f94cf67e913d0'


# =============================================================================
# the plan
# =============================================================================
def _expected_ids(M: int) -> set:
    """The card's matrix written out here: per fuel and mesh (M, M/2) sys and
    v6, then every set at 1, 5, 8 MW with its r_T values and the plant."""
    ids = set()
    meshes = (M, M//2)
    rt = {'a1': ('rT0', 'rT0p5'), 'b1': ('rT0', 'rT0p5')}
    for s in ('d1', 'd2', 'd3a', 'd3b', 'd3c'):
        rt[s] = ('rT0', 'rT0p5', 'rT1')
    for f in FUELS:
        for n in meshes:
            ids |= {f'sys__{f}__N{n}', f'v6__{f}__N{n}'}
            for s, rts in rt.items():
                for P in ('1', '5', '8'):
                    for r in rts:
                        ids.add(f'{s}__{f}__P{P}__{r}__N{n}')
                    ids.add(f'{s}__{f}__P{P}__plant__N{n}')
    return ids


@pytest.mark.parametrize('M', [4096, 16])
def test_plan_is_the_card_matrix(M):
    units = PH.plan_physics(_cfgs(), M)
    ids = [u.run_id for u in units]
    assert len(ids) == 320 == len(set(ids))
    assert set(ids) == _expected_ids(M)
    counts = {}
    for u in units:
        counts[u.series] = counts.get(u.series, 0) + 1
    assert counts == dict(sys=4, v6=4, a1=36, d1=48, d2=48, d3a=48, d3b=48, d3c=48, b1=36)
    for u in units:
        assert u.fuel in FUELS
        assert u.n in (M, M//2) and u.mesh_role == ('M' if u.n == M else 'M/2')
        if u.kind in ('sys', 'v6'):
            assert u.physics is None and u.plant is None and u.reading is None
            assert u.power_MW == (0.0 if u.kind == 'v6' else None)
            continue
        assert u.kind == 'ker' and u.power_MW in POWERS
        assert u.physics == ('d3' if u.series.startswith('d3') else u.series)
        assert u.reading == (u.series if u.physics == 'd3' else None)
        if u.plant is None:
            assert u.r_T in (0.0, 0.5, 1.0) and f'__rT{PH._num_text(u.r_T)}'.replace(
                '.', 'p') in u.run_id
            assert u.run_id.endswith(f'__N{u.n}')
        else:
            assert u.plant == 'primary' and u.r_T is None and '__plant__' in u.run_id
        if u.physics in ('a1', 'b1'):
            assert u.r_T in (None, 0.0, 0.5)
    # the r_T values of each set
    by_set = {}
    for u in units:
        if u.kind == 'ker' and u.plant is None:
            by_set.setdefault(u.series, set()).add(u.r_T)
    assert by_set == dict(a1={0.0, 0.5}, b1={0.0, 0.5}, d1={0.0, 0.5, 1.0}, d2={0.0, 0.5, 1.0},
                          d3a={0.0, 0.5, 1.0}, d3b={0.0, 0.5, 1.0}, d3c={0.0, 0.5, 1.0})


def test_plan_order_is_deterministic_and_pinned():
    a = [u.run_id for u in PH.plan_physics(_cfgs(), 4096)]
    b = [u.run_id for u in PH.plan_physics(dict(_cfgs()), 4096)]
    assert a == b
    for M, sha in PLAN_ORDER_SHA.items():
        got = hashlib.sha256('\n'.join(u.run_id for u in PH.plan_physics(_cfgs(), M)).encode())
        assert got.hexdigest() == sha, M
    # the first units: the heavy and the light streams interleave from the start
    assert a[:3] == ['sys__235U__N4096', 'd2__235U__P1__rT0__N4096', 'v6__235U__N4096']


def test_plan_salt_units_spread_over_chunks_of_eight():
    units = PH.plan_physics(_cfgs(), 4096)
    salt = [u for u in units if u.kind == 'ker' and u.series in ('d2', 'b1')]
    assert len(salt) == 84 == sum(PH._is_salt(u) for u in units)
    for u in units:
        assert PH._is_salt(u) == (u.kind == 'ker' and u.physics in ('d2', 'b1'))
    per = []
    for i in range(8):
        blk = list(MP.chunk_block(320, i, 8))
        assert len(blk) == 40
        per.append(sum(PH._is_salt(units[j]) for j in blk))
    assert sorted(per) == [10]*4 + [11]*4 and sum(per) == 84


def test_cost_salt_is_fifteen_times_a_fixed_unit():
    cfgs = _cfgs()
    units = [u for u in PH.plan_physics(cfgs, 16) if u.kind == 'ker'
             and u.fuel == '235U' and u.n == 16 and u.power_MW == 8.0 and u.plant is None
             and u.r_T == 0.5 and u.series in ('d1', 'd2')]
    assert {u.series for u in units} == {'d1', 'd2'}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', _few_grid)
        st = MC.prepare(units, cfgs, M=16, smoke=True)
    c = {u.series: PH._cost(u, st) for u in units}
    assert c['d2'] == pytest.approx(15.0*c['d1'], rel=1e-12)
    assert c['d1'] == MC._cost([u for u in units if u.series == 'd1'][0], st)


# =============================================================================
# the loader
# =============================================================================
def _phys_dict() -> dict:
    return yaml.safe_load(PHYS_YAML.read_text(encoding='utf-8'))


def _write_phys(tmp_path, d, name='p.yaml') -> Path:
    p = tmp_path / name
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    return p


def test_shipped_physics_loads():
    p = PH.load_physics(PHYS_YAML)
    assert p['path'] == 'configs/feedback/msre_physics.yaml' and p['sha256'] == _sha(PHYS_YAML)
    assert set(p['decay_heat']) == set(FUELS)
    for f, n in (('235U', 'u235'), ('233U', 'u233')):
        assert p['decay_heat'][f]['path'] == f'configs/feedback/decay_heat_{n}.yaml'
        assert p['decay_heat'][f]['sha256'] == _sha(ROOT / p['decay_heat'][f]['path'])
    assert [(r['id'], r['power_fraction'], r['decay_per_s']) for r in p['e1']] == \
        [(k, f, lam) for k, (f, lam) in E1.items()]
    assert p['plant_pin']['path'] == 'configs/feedback/msre_plant.yaml'
    assert p['plant_pin']['sha256'] == _sha(ROOT / 'configs/feedback/msre_plant.yaml')
    assert PH._plant_checked(p)['sha256'] == p['plant_pin']['sha256']
    d = _phys_dict()
    assert d['sets'] == {
        'a1': dict(state=True, decay_heat='none', r_T=[0.0, 0.5], plant=True),
        'd1': dict(state=False, decay_heat='chain_fixed', r_T=[0.0, 0.5, 1.0], plant=True),
        'd2': dict(state=False, decay_heat='chain_salt', r_T=[0.0, 0.5, 1.0], plant=True),
        'd3': dict(state=False, decay_heat='e1_fixed', r_T=[0.0, 0.5, 1.0], plant=True),
        'b1': dict(state=True, decay_heat='chain_salt', r_T=[0.0, 0.5], plant=True)}
    assert d['floors'] == dict(gain_decade=1.5e-2, phase_deg=2.0, omega_decade=1.0e-2)
    assert d['expectations'] == dict(decay_heat_decade=1.3e-2, state_decade=9.0e-3)
    assert PH.CARD_FLOORS == d['floors'] and PH.CARD_EXPECTATIONS == d['expectations']


def _edit_cases():
    def top(key, val):
        def f(d):
            d[key] = val
        return f

    def nest(*path, val):
        def f(d):
            x = d
            for k in path[:-1]:
                x = x[k]
            x[path[-1]] = val
        return f

    def drop(*path):
        def f(d):
            x = d
            for k in path[:-1]:
                x = x[k]
            del x[path[-1]]
        return f

    def add(*path, val):
        def f(d):
            x = d
            for k in path[:-1]:
                x = x[k]
            x[path[-1]] = val
        return f
    other = 'ab'*32
    cases = {
        'format': top('format', 'msrnoise-msre-physics/2'),
        'mesh_M': top('mesh_M', 2048),
        'mesh_M_bool': top('mesh_M', True),
        'powers': top('powers_MW', [1.0, 5.0, 10.0]),
        'powers_order': top('powers_MW', [8.0, 5.0, 1.0]),
        'powers_neg': top('powers_MW', [-1.0, 5.0, 8.0]),
        'dh_sha_other': nest('decay_heat_files', '235U', 'sha256', val=other),
        'dh_sha_bad': nest('decay_heat_files', '233U', 'sha256', val='XYZ'),
        'dh_sha_upper': nest('decay_heat_files', '233U', 'sha256',
                             val=_phys_dict()['decay_heat_files']['233U']['sha256'].upper()),
        'dh_missing_file': nest('decay_heat_files', '235U', 'path',
                                val='configs/feedback/no_such_file.yaml'),
        'dh_fuel_missing': drop('decay_heat_files', '233U'),
        'dh_fuel_extra': add('decay_heat_files', '232U', val=dict(path='x', sha256='0'*64)),
        'plant_variant': nest('plant', 'variant', val='s7'),
        'plant_sha_bad': nest('plant', 'sha256', val='nothex'),
        'p5c_sha': nest('records', 'p5c_summary_sha256', val=other),
        'p6c_sha': nest('records', 'p6c_summary_sha256', val=other),
        'e1_count': top('e1_readings', _phys_dict()['e1_readings'][:2]),
        'e1_id': nest('e1_readings', 0, 'id', val='d3z'),
        'e1_f': nest('e1_readings', 1, 'power_fraction', val=5.4e-3),
        'e1_lam': nest('e1_readings', 2, 'decay_per_s', val=6.6e-2),
        'e1_swapped': (lambda d: d['e1_readings'].reverse()),
        'e1_not_list': top('e1_readings', 'x'),
        'a1_state': nest('sets', 'a1', 'state', val=False),
        'a1_dh': nest('sets', 'a1', 'decay_heat', val='chain_salt'),
        'a1_rt': nest('sets', 'a1', 'r_T', val=[0.0, 0.5, 1.0]),
        'a1_plant': nest('sets', 'a1', 'plant', val=False),
        'd1_dh': nest('sets', 'd1', 'decay_heat', val='chain_salt'),
        'd2_dh': nest('sets', 'd2', 'decay_heat', val='chain_fixed'),
        'd2_rt': nest('sets', 'd2', 'r_T', val=[0.0, 1.0]),
        'd3_dh': nest('sets', 'd3', 'decay_heat', val='chain_fixed'),
        'd3_rt': nest('sets', 'd3', 'r_T', val=[0.5, 0.0, 1.0]),
        'b1_state': nest('sets', 'b1', 'state', val=False),
        'b1_dh': nest('sets', 'b1', 'decay_heat', val='chain_fixed'),
        'b1_rt': nest('sets', 'b1', 'r_T', val=[0.0, 0.5, 1.0]),
        'set_extra': add('sets', 'c1', val=dict(state=False, decay_heat='none', r_T=[0.0],
                                                 plant=True)),
        'set_missing': drop('sets', 'b1'),
        'set_key_extra': add('sets', 'a1', 'foo', val=1),
        'floor_gain': nest('floors', 'gain_decade', val=2.0e-2),
        'floor_phase': nest('floors', 'phase_deg', val=3.0),
        'floor_omega': nest('floors', 'omega_decade', val=2.0e-2),
        'floor_missing': drop('floors', 'phase_deg'),
        'expect_dh': nest('expectations', 'decay_heat_decade', val=1.0e-2),
        'expect_state': nest('expectations', 'state_decade', val=1.0e-2),
        'top_extra': top('extra', 1),
        'top_missing_name': drop('name'),
        'top_missing_sets': drop('sets'),
        'name_empty': top('name', ''),
        'locator_empty': nest('e1_readings', 0, 'locator', val=''),
    }
    return cases


@pytest.mark.parametrize('case', sorted(_edit_cases()))
def test_load_physics_refuses(tmp_path, case):
    d = _phys_dict()
    _edit_cases()[case](d)
    with pytest.raises(UsageError):
        PH.load_physics(_write_phys(tmp_path, d))


def test_load_physics_refuses_unreadable_and_not_yaml(tmp_path):
    with pytest.raises(UsageError, match='unreadable'):
        PH.load_physics(tmp_path / 'nope.yaml')
    bad = tmp_path / 'bad.yaml'
    bad.write_text('a: [1, 2\n', encoding='utf-8')
    with pytest.raises(UsageError, match='YAML'):
        PH.load_physics(bad)


def test_load_physics_accepts_integer_floats_and_reordered_keys(tmp_path):
    d = _phys_dict()
    d['powers_MW'] = [1, 5, 8]
    d['sets'] = dict(reversed(list(d['sets'].items())))
    p = PH.load_physics(_write_phys(tmp_path, d))
    assert p['cfg']['powers_MW'] == [1, 5, 8]


def test_plant_checked_refuses_a_plant_sha_mismatch(tmp_path):
    p = PH.load_physics(PHYS_YAML)
    p = dict(p, plant_pin=dict(p['plant_pin'], sha256='cd'*32))
    with pytest.raises(UsageError, match='pinned'):
        PH._plant_checked(p)


# =============================================================================
# CLI refusals (no model run)
# =============================================================================
def _chunk_env(mp, **kw):
    env = dict(NOISEDT_GW_PROCS='1', NOISEDT_GW_THREADS='1', NOISEDT_GW_WORKER_LABEL='owl',
               NOISEDT_GW_TREE=str(ROOT))
    env.update(kw)
    for k, v in env.items():
        if v is None:
            mp.delenv(k, raising=False)
        else:
            mp.setenv(k, v)


@pytest.mark.parametrize('extra,only', [
    (['--cells', '15'], 'sys__235U__N16'), (['--cells', '17'], 'sys__235U__N17'),
    (['--cells', '14'], 'sys__235U__N14'), (['--cells', '8'], 'sys__235U__N8'),
    (['--cells', '16', '--mesh', '4096'], 'sys__235U__N16'),
    (['--mesh', '2048'], 'sys__235U__N2048'), (['--mesh', '1024'], 'sys__235U__N1024'),
    (['--jobs', '0', '--cells', '16'], 'sys__235U__N16'),
    (['--only', '   ', '--cells', '16'], None),
    (['--only', 'no_such__*', '--cells', '16'], None),
])
def test_run_refusals_exit_2(tmp_path, capsys, extra, only):
    """Each refusal is checked with a one-unit --only, so that a missing
    refusal would run one cheap unit and exit 0, never the 320-unit plan."""
    out = _runs_dir(tmp_path) / 'x'
    argv = ['run', *extra, '--output-dir', out, '--host-label', 'test author']
    if only is not None:
        argv += ['--only', only]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', _few_grid)
        code = _main(argv)
    assert code == 2 and not out.exists()
    assert capsys.readouterr().err.startswith('error:')


def test_run_refuses_host_label_existing_dir_and_dir_outside_runs(tmp_path, capsys):
    runs = _runs_dir(tmp_path)
    assert _main(['run', '--cells', '16', '--only', 'sys__235U__N16', '--output-dir', runs / 'a']) == 2
    assert _main(['run', '--cells', '16', '--only', 'sys__235U__N16', '--output-dir', runs / 'a',
                  '--host-label', 'bad host name with /slash']) == 2
    (runs / 'there').mkdir()
    assert _main(['run', '--cells', '16', '--only', 'sys__235U__N16', '--output-dir',
                  runs / 'there', '--host-label', 'test author']) == 2
    assert _main(['run', '--cells', '16', '--only', 'sys__235U__N16', '--output-dir',
                  '/no_such_root/out', '--host-label', 'test author']) == 2
    err = capsys.readouterr().err
    assert err.count('error:') == 4


def test_run_refuses_unknown_physics_file_config_and_missing_fuel(tmp_path):
    runs = _runs_dir(tmp_path)
    base = ['run', '--cells', '16', '--only', 'sys__235U__N16', '--host-label', 'test author']
    assert _main([*base, '--physics', tmp_path / 'none.yaml', '--output-dir', runs / 'a']) == 2
    assert _main([*base, '--config', ROOT / 'configs/feedback/msre_235u.yaml',
                  '--output-dir', runs / 'b']) == 2           # one fuel only
    c = ROOT / 'configs/feedback/msre_235u.yaml'
    assert _main([*base, '--config', c, '--config', c, '--output-dir', runs / 'c']) == 2


def test_chunk_mode_refusals(tmp_path, monkeypatch):
    out = tmp_path / 'chunk'
    base = ['run', '--cells', '16', '--output-dir', out]
    with monkeypatch.context() as mp:
        _chunk_env(mp)
        for bad in (['--jobs', '2'], ['--host-label', 'owl'], ['--only', 'sys*'],
                    ['--chunk', '8/8'], ['--chunk', 'x'], ['--chunk', '0/321'], ['--chunk', '0/0']):
            argv = list(base)
            if '--chunk' not in bad:
                argv += ['--chunk', '0/320']
            assert _main([*argv, *bad]) == 2, bad
        assert not out.exists()
    for key, val in (('NOISEDT_GW_PROCS', None), ('NOISEDT_GW_PROCS', '0'),
                     ('NOISEDT_GW_THREADS', '2'), ('NOISEDT_GW_THREADS', None),
                     ('NOISEDT_GW_WORKER_LABEL', 'somewhere'), ('NOISEDT_GW_TREE', None)):
        with monkeypatch.context() as mp:
            _chunk_env(mp, **{key: val})
            assert _main([*base, '--chunk', '0/320']) == 2, (key, val)
    out.mkdir()
    (out / 'stale').write_text('x')
    with monkeypatch.context() as mp:
        _chunk_env(mp)
        assert _main([*base, '--chunk', '0/320']) == 2


def test_chunk_mode_without_smoke_needs_the_tree_src(tmp_path, monkeypatch):
    """A run of record (no --cells) needs msrnoise imported from the tree's src/."""
    imported = MC._import_record()
    if imported['msrnoise_from_tree_src']:
        pytest.skip('msrnoise is imported from this tree here')
    with monkeypatch.context() as mp:
        _chunk_env(mp)
        assert _main(['run', '--chunk', '0/320', '--output-dir', tmp_path / 'c']) == 2


def test_tolerance_spec_command(tmp_path, capsys):
    runs = _runs_dir(tmp_path)
    out = runs / 'tol' / 'tolerance.json'
    assert _main(['tolerance-spec', '--out', out]) == 0
    printed = capsys.readouterr().out.strip()
    assert printed == f'{_sha(out)}  tolerance.json'
    spec = json.loads(out.read_text())
    assert spec == json.loads(json.dumps(PH.tolerance_spec(), sort_keys=True))
    assert _main(['tolerance-spec', '--out', out]) == 2
    assert _main(['tolerance-spec', '--out', '/no_such_root/t.json']) == 2


def test_tolerance_spec_rules():
    spec = PH.tolerance_spec()
    assert spec['format'] == 'noisedt-gw-tolerance/1' and spec['default'] == 'equal'
    keys = spec['keys']
    assert keys['omega'] == {'rel': 1.0e-15}
    for k in ('power', 'K', 'K_rho', 'rho_A', 'rho_A_p5c', 'K_rho_p5c', 'dT_outlet', 'H_T',
              'deposited_power', 'state_sink_K', 'state_inlet_offset_K', 'state_rho_A_half',
              'dh_core', 'dh_loop', 'dh_discharged', 'dh_fam_core', 'state_salt_K',
              'state_node_power_fraction', 'k_plus', 'state_k_hot'):
        assert keys[k] == {'rel': 1.0e-7}, k
    for k in ('backward_error', 'thermal_backward_error', 'state_inlet_K', 'dh_balance',
              'state_history_K', 'state_inlet_hold_history_K', 'state_last_change_K',
              'rho_A_rel_diff', 'V8_balance_rel'):
        assert keys[k] == 'report', k
    for k in ('is_base', 'V4_pass', 'V10_pass', 'V8_pass', 'state_iterations',
              'state_inlet_hold_solves', 'dh_fam_is_salt', 'dh_fam_decay_per_s',
              'dh_fam_power_fraction', 'dh_total_fraction', 'thermal_above_omega_res',
              'state_rho_k0_equals_k_hot'):
        assert keys[k] == 'equal', k
    classes = {json.dumps(v, sort_keys=True) for v in keys.values()}
    assert classes == {'"equal"', '"report"', '{"rel": 1e-07}', '{"rel": 1e-15}'}
    assert len(keys) == len(PH._EQUAL_KEYS) + len(PH._REPORT_KEYS) + len(PH._VALUE_KEYS) + 1


# =============================================================================
# 16-cell units in process
# =============================================================================
def _few_grid(u, curves, e3):
    w = np.array(FEW_OMEGA)
    return w, np.zeros(w.size, dtype=bool)


class _Run:
    """The 16-cell units of one ``run``: the npz arrays, the driver, the manifests."""

    def __init__(self, out: Path, code: int):
        self.out, self.code = out, code
        self.ids = sorted(p.name for p in out.iterdir() if p.is_dir())
        self.driver = [json.loads(p.read_text()) for p in out.glob('driver-*.json')]
        assert len(self.driver) == 1
        self.driver = self.driver[0]
        self.entries = {e['run_id']: e for e in self.driver['runs']}

    def arrays(self, rid) -> dict:
        with np.load(self.out / rid / 'result.npz', allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def manifest(self, rid) -> dict:
        return json.loads((self.out / rid / 'manifest.json').read_text())

    def record(self, rid) -> dict:
        return self.entries[rid]['record']


def _do_run(base: Path, name: str, only: str, extra=()) -> _Run:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', _few_grid)
        code = _main(['run', '--cells', '16', '--only', only, '--output-dir', base / name,
                      '--host-label', 'test author p5', *extra])
    return _Run(base / name, code)


@pytest.fixture(scope='module')
def smoke(tmp_path_factory):
    base = tmp_path_factory.mktemp('p5_smoke') / '00runs'
    base.mkdir()
    a = _do_run(base, 'a', '*__235U__P8*__N16')          # every set at 8 MW (26 units)
    b = _do_run(base, 'b', 'b1__233U__P*__N16')          # the state with decay heat, 233U (9)
    c = _do_run(base, 'c', '[sv]*__N16')                 # sys and v6 (4)
    return dict(base=base, a=a, b=b, c=c)


@functools.lru_cache(maxsize=None)
def _own_system(fuel: str):
    built = MC.build_flowing(_cfgs()[fuel]['cfg'], 16)
    return built['system'], built['derived']


@functools.lru_cache(maxsize=None)
def _own_plant():
    return MP.load_plant('configs/feedback/msre_plant.yaml')['plants']['primary']


def _own_decay(series: str, fuel: str):
    if series in ('a1',):
        return None
    if series.startswith('d3'):
        f, lam = E1[series]
        return PH.dhm.DecayHeat((PH.dhm.HeatFamily('e1_' + series, lam, f, 'fixed'),),
                                source=dict(kind='own'))
    carrier = 'fixed' if series == 'd1' else 'salt'
    name = 'u235' if fuel == '235U' else 'u233'
    return PH.dhm.from_yaml(str(ROOT / f'configs/feedback/decay_heat_{name}.yaml'),
                            carrier=carrier)


def _parse(rid: str):
    parts = rid.split('__')
    series, fuel, P = parts[0], parts[1], float(parts[2][1:])
    tail = parts[3]
    n = int(parts[-1][1:])
    plant = tail == 'plant'
    rT = None if plant else float(tail[2:].replace('p', '.'))
    return series, fuel, P, rT, plant, n


def _own_hold(system, fb, rho_hint=None):
    """The held-inlet fixed point written out here (owner ruling 2026-11-17):
    the offset that puts the core inlet at the reference, -rho P0 c/Wc with c
    the core-deposited fraction, iterated from c = 1 to |T_in| <= 1e-12 K."""
    probe = PH.at_power.solve(system, fb)
    rho = probe.loop_return
    Wc = float(PH.feedback._setup(system, fb)['Wc'])
    P0 = float(fb.thermal.power_W)
    c, solves = 1.0, 0
    while True:
        off = -rho*P0*c/Wc
        st = PH.at_power.solve(system, fb, inlet_offset_K=off)
        solves += 1
        c = (float(st.decay_heat_steady['core']) if st.decay_heat_steady is not None
             else float(np.sum(st.node_power_fraction)))
        if abs(st.inlet_K) <= 1.0e-12 or solves > 20:
            break
    return st, rho, Wc, P0, solves


def _own_unit(rid: str):
    """feedback.kernel / at_power.kernel on the 16-cell system with the model
    built here; returns (kernel result, state or None, rho_A, extras)."""
    series, fuel, P, rT, plant, n = _parse(rid)
    system, dm = _own_system(fuel)
    th = MP.thermal_model_plant(dm, P, _own_plant()) if plant else MC.thermal_model(dm, P, rT)
    fb = PH.feedback.FeedbackModel(th, MC.channels(dm, 'primary'), decay_heat=_own_decay(series, fuel))
    omega = np.array(FEW_OMEGA)
    mode, det = MC.absorption_input(), MC.detector()
    if series in ('a1', 'b1'):
        if plant:
            state, rho, Wc, P0, solves = _own_hold(system, fb)
        else:
            state, solves = PH.at_power.solve(system, fb), None
        r = PH.at_power.kernel(state, [mode], [det], omega)
        return r, state, system, dict(solves=solves)
    r = PH.feedback.kernel(system, fb, [mode], [det], omega)
    return r, None, system, {}


def _own_state_rho(state, system):
    """rho_A about the state by central differences of the FV mode: sigma_a of
    group 0 plus d, per-cell nu_sigma_f held, d = 1e-4 sigma_a(reference)."""
    p = PH.flowing._group_arrays(system.medium)
    sa0 = np.array(state.sigma_a, dtype=float)
    nf0 = np.array(state.nu_sigma_f, dtype=float)
    d = 1.0e-4*float(system.group_values('sigma_a')[0])

    def k(dd):
        sa = sa0.copy()
        sa[0] = sa[0] + dd
        return float(PH.at_power._eigen(system, p, sa, nf0).k)
    k0, kp, km = k(0.0), k(d), k(-d)
    return dict(k0=k0, kp=kp, km=km, d=d, rho=k0*(1.0/km - 1.0/kp)/(2.0*d))


def _all_ids(smoke):
    return [(r, rid) for r in (smoke['a'], smoke['b'], smoke['c']) for rid in r.ids]


def test_smoke_runs_wrote_the_units(smoke):
    a, b, c = smoke['a'], smoke['b'], smoke['c']
    assert a.code == 0 and b.code == 0
    assert len(a.ids) == 26 and len(b.ids) == 9 and len(c.ids) == 4
    assert c.code in (0, 1)
    exp = _expected_ids(16)
    for r in (a, b, c):
        assert set(r.ids) <= exp
        assert all(r.entries[i]['status'] == 'ok' for i in r.ids)
        assert (r.out / r.ids[0] / 'result.npz').is_file()
        assert not [p for p in r.out.iterdir() if p.name.startswith('.')]
    assert set(c.ids) == {'sys__235U__N16', 'sys__233U__N16', 'v6__235U__N16', 'v6__233U__N16'}
    assert {i.split('__')[0] for i in a.ids} == {'a1', 'd1', 'd2', 'd3a', 'd3b', 'd3c', 'b1'}


def test_driver_record(smoke):
    d = smoke['a'].driver
    assert d['record'] == 'p5-physics-batch-driver'
    assert d['schema'] == 'msrnoise.feedback.msre_compare.p5-physics'
    assert d['driver'] == 'scripts/msre_feedback_physics.py'
    assert d['script_sha256'] == _sha(SCRIPT)
    assert d['compare_script_sha256'] == COMPARE_PIN
    assert d['plant_script_sha256'] == _sha(PLANT_SCRIPT)
    assert d['smoke'] is True and d['mesh_M'] == 16 and d['unit_count'] == 320
    assert d['units'] == [i for i in (u.run_id for u in PH.plan_physics(_cfgs(), 16))
                          if i in set(smoke['a'].ids)]
    assert d['host_label'] == 'test author p5' and d['procs'] == 1 and d['threads'] == 1
    assert d['chunk'] is None and d['only'] == '*__235U__P8*__N16' and d['exit_code'] == 0
    assert d['physics'] == dict(path='configs/feedback/msre_physics.yaml', sha256=_sha(PHYS_YAML))
    assert d['plant']['sha256'] == _sha(ROOT / 'configs/feedback/msre_plant.yaml')
    assert set(d['decay_heat']) == set(FUELS)
    assert d['commit'] and d['environment']
    assert [e['run_id'] for e in d['runs']] == sorted(e['run_id'] for e in d['runs'])


def test_manifests_hold_identity_only(smoke):
    run = smoke['a']
    for rid in run.ids:
        m = run.manifest(rid)
        assert m['record'] == 'p5-physics-run' and m['status'] == 'ok'
        assert m['schema'] == 'msrnoise.feedback.msre_compare.p5-physics' and m['run_id'] == rid
        assert m['script_sha256'] == _sha(SCRIPT) and m['smoke'] is True and m['mesh_M'] == 16
        assert m['pins']['physics'] == dict(path='configs/feedback/msre_physics.yaml',
                                            sha256=_sha(PHYS_YAML))
        series = rid.split('__')[0]
        has_chain = series in ('d1', 'd2', 'b1')
        assert ('decay_heat' in m['pins']) == has_chain, rid
        assert ('plant' in m['pins']) == ('__plant__' in rid), rid
        if has_chain:
            fuel = rid.split('__')[1]
            name = 'u235' if fuel == '235U' else 'u233'
            assert m['pins']['decay_heat'] == dict(
                path=f'configs/feedback/decay_heat_{name}.yaml',
                sha256=_sha(ROOT / f'configs/feedback/decay_heat_{name}.yaml'))
        text = json.dumps(m)
        for word in ('endf_h5', 'utc', 'wall', 'host_label'):
            assert word not in text, (rid, word)
        assert m['npz_keys'] == sorted(run.arrays(rid))
        assert m['criteria']['V10_last_change_K'] == 1e-10 and m['criteria']['V10_balance'] == 1e-12
        assert m['unit']['series'] == series
    # one case sha per distinct model
    shas = [run.manifest(i)['case_sha256'] for i in run.ids]
    assert len(set(shas)) == len(shas)


@pytest.mark.parametrize('which', ['a', 'b'])
def test_kernel_units_equal_an_own_build(smoke, which):
    """Each kernel unit's power equals the library kernel on the 16-cell system
    with the thermal model, decay model and state built here (decay families:
    chain or one fixed E1 family, fixed or salt carrier; r_T or the plant;
    the held inlet for plant states). K_rho = power/rho_A."""
    run = smoke[which]
    n_state_plant = 0
    for rid in run.ids:
        a = run.arrays(rid)
        r, state, system, extra = _own_unit(rid)
        np.testing.assert_array_equal(a['omega'], np.array(FEW_OMEGA))
        np.testing.assert_allclose(a['power'], r['power'][:, 0], rtol=1e-11, atol=0, err_msg=rid)
        np.testing.assert_allclose(a['K'], r['K'][:, 0, 0], rtol=1e-11, atol=0, err_msg=rid)
        np.testing.assert_allclose(a['K_open'], r['K_open'][:, 0, 0], rtol=1e-11, atol=0)
        np.testing.assert_allclose(a['dT_outlet'], r['dT_outlet'][:, 0], rtol=1e-11, atol=0)
        if 'deposited_power' in r:
            np.testing.assert_allclose(a['deposited_power'], r['deposited_power'][:, 0],
                                       rtol=1e-11, atol=0)
        else:
            assert 'deposited_power' not in a
        assert (a['backward_error'] <= 1e-10).all() and bool(a['V4_pass'])
        series = rid.split('__')[0]
        if state is None:
            _, dm = _own_system(rid.split('__')[1])
            rho_p5c = MC.rho_absorption(system, MC.DELTA_REL*float(
                system.group_values('sigma_a')[0]))['rho_A']
            assert float(a['rho_A']) == float(a['rho_A_p5c']) == pytest.approx(rho_p5c, rel=1e-12)
            assert 'state_k_hot' not in a and 'state_inlet_offset_K' not in a
        else:
            sr = _own_state_rho(state, system)
            assert sr['k0'] == state.k_hot == float(a['state_k_hot'])
            assert sr['km'] > sr['k0'] > sr['kp']          # more absorption lowers k
            assert float(a['rho_A']) == pytest.approx(sr['rho'], rel=1e-12)
            assert float(a['state_rho_k0']) == pytest.approx(sr['k0'], rel=1e-14)
            assert float(a['state_rho_k_plus']) == pytest.approx(sr['kp'], rel=1e-13)
            assert float(a['state_rho_k_minus']) == pytest.approx(sr['km'], rel=1e-13)
            assert bool(a['state_rho_k0_equals_k_hot'])
            assert float(a['rho_A_p5c']) != float(a['rho_A'])
            assert float(a['rho_A']) == pytest.approx(float(a['rho_A_p5c']), rel=1e-2)
            # the half step agrees: central differences, step d and d/2
            assert float(a['state_rho_A_half']) == pytest.approx(sr['rho'], rel=1e-5)
            assert float(a['state_rho_A_rel_diff']) == pytest.approx(
                abs(float(a['state_rho_A_half'])/float(a['rho_A']) - 1.0), rel=1e-12)
            assert float(a['state_last_change_K']) == float(state.history[-1])
            assert float(a['state_last_change_K']) <= 1e-10
            assert float(a['state_k_hot_over_k_iso_minus_1']) == pytest.approx(
                state.k_hot/state.k_iso - 1.0, rel=1e-9)
            assert float(a['state_k_hot_over_k_iso_minus_1']) < 0.0
            if extra.get('solves') is not None:
                n_state_plant += 1
        np.testing.assert_allclose(a['K_rho'], a['power']/float(a['rho_A']), rtol=1e-14, atol=0)
        np.testing.assert_allclose(a['K_rho_p5c'], a['power']/float(a['rho_A_p5c']), rtol=1e-14,
                                   atol=0)
        assert bool(a['V10_pass'])
    if which == 'a':
        assert n_state_plant == 2          # a1 and b1 at 8 MW with the plant


def test_state_rho_formula_pinned_against_a_central_difference_by_hand():
    """rho_A = k0 (1/k(-d) - 1/k(+d))/(2 d), the reactivity per unit
    absorption: a more absorbing medium has a lower k, so km > kp and
    1/km < 1/kp, and the bracket is negative; to second order in d,
    rho_A = +d(ln k)/d sigma_a < 0 (REV-cf14e22-01; the assertions compare
    magnitudes and the ordering km > k0 > kp)."""
    system, dm = _own_system('235U')
    th = MC.thermal_model(dm, 8.0, 0.5)
    fb = PH.feedback.FeedbackModel(th, MC.channels(dm, 'primary'))
    state = PH.at_power.solve(system, fb)
    out = PH.state_rho(state, system)
    sr = _own_state_rho(state, system)
    assert out['rho_A'] == pytest.approx(sr['rho'], rel=1e-14)
    assert out['delta'] == sr['d'] and out['delta_half'] == 0.5*sr['d']
    assert out['k0_equals_k_hot'] is True and out['k0'] == state.k_hot
    # reactivity of an absorber per unit sigma_a: 1/km - 1/kp = 2 d (-d(1/k)/dsa) -> sign
    assert out['k_minus'] > out['k0'] > out['k_plus']
    expect = out['k0']*(1.0/out['k_minus'] - 1.0/out['k_plus'])/(2.0*sr['d'])
    assert out['rho_A'] == expect and out['rho_A'] != 0.0
    # second-order agreement of the two steps
    assert out['rho_A_half'] == pytest.approx(out['rho_A'], rel=1e-6)
    assert out['rho_A_rel_diff'] == abs(out['rho_A_half']/out['rho_A'] - 1.0)
    # d(ln k)/d sigma_a from the log of the two eigenvalues
    dlnk = (math.log(out['k_plus']) - math.log(out['k_minus']))/(2.0*sr['d'])
    assert abs(out['rho_A']) == pytest.approx(abs(dlnk), rel=1e-6)


def test_decay_heat_arrays(smoke):
    run = smoke['a']
    for rid in run.ids:
        a = run.arrays(rid)
        series = rid.split('__')[0]
        if series == 'a1':
            assert not [k for k in a if k.startswith('dh_')]
            continue
        n_fam = 37 if series in ('d1', 'd2', 'b1') else 1
        assert a['dh_fam_decay_per_s'].shape == (n_fam,) == a['dh_fam_is_salt'].shape
        assert bool(np.all(a['dh_fam_is_salt'])) == (series in ('d2', 'b1'))
        assert bool(np.any(a['dh_fam_is_salt'])) == (series in ('d2', 'b1'))
        core, loop, disch = float(a['dh_core']), float(a['dh_loop']), float(a['dh_discharged'])
        assert core + loop + disch == pytest.approx(1.0, abs=1e-12)
        assert abs(float(a['dh_balance'])) <= 1e-12
        assert float(a['dh_total_fraction']) == pytest.approx(
            float(np.sum(a['dh_fam_power_fraction'])), rel=1e-14)
        for key in ('core', 'loop', 'discharged'):
            assert a[f'dh_fam_{key}'].shape == (n_fam,)
        if series.startswith('d3'):
            f, lam = E1[series]
            assert a['dh_fam_decay_per_s'][0] == lam and a['dh_fam_power_fraction'][0] == f
            assert float(a['dh_total_fraction']) == f
        else:
            assert float(np.sum(a['dh_fam_power_fraction'])) == pytest.approx(
                float(a['dh_total_fraction']))
        # the unit's record
        rec = run.record(rid)
        assert rec['decay_heat']['n_families'] == n_fam
        assert rec['decay_heat']['carriers'] == (['salt'] if series in ('d2', 'b1') else ['fixed'])
        if series.startswith('d3'):
            assert rec['decay_heat']['source']['id'] == series


def test_decay_heat_fractions_by_carrier(smoke):
    """Fixed carrier: no family leaves the core (loop and discharged 0 for
    r_T unrestricted); salt carrier: a share leaves (card: d2/b1 core about
    0.96 of the deposit at 8 MW 235U with the plant; own band 0.9-0.99)."""
    run = smoke['a']
    for rid in run.ids:
        series = rid.split('__')[0]
        if series in ('a1',):
            continue
        a = run.arrays(rid)
        if series in ('d1', 'd3a', 'd3b', 'd3c'):
            assert float(a['dh_loop']) == 0.0 and float(a['dh_core']) == 1.0, rid
        else:
            assert 0.9 < float(a['dh_core']) < 0.995 and float(a['dh_loop']) > 0.003, rid


def test_held_inlet_of_the_plant_states(smoke):
    """a1 and b1 plant units hold the core inlet at the reference: the offset
    and sink from the fixed point written out here; T_in = T_s + H(T_out - T_s)."""
    seen = 0
    for run in (smoke['a'], smoke['b']):
        for rid in run.ids:
            series, fuel, P, rT, plant, n = _parse(rid)
            a = run.arrays(rid)
            if series not in ('a1', 'b1'):
                continue
            if not plant:
                assert float(a['state_inlet_offset_K']) == 0.0
                assert 'state_sink_K' not in a and 'state_inlet_hold_solves' not in a
                assert 'state_inlet_hold_history_K' not in a
                rec = run.record(rid)
                assert rec['inlet_hold'] is None and rec['V10']['inlet_held'] is None
                continue
            seen += 1
            _, state, system, extra = _own_unit(rid)
            _, dm = _own_system(fuel)
            Wc = dm['Wc_W_per_K']
            P0 = P*MC.MW
            H = float(np.real(a['H_T0']))
            assert H == pytest.approx(_own_plant().transfer(0.0, Wc).real, rel=1e-13)
            assert 0.0 < H < 1.0
            Tin, Tout = float(a['state_inlet_K']), float(a['state_outlet_K'])
            assert abs(Tin) <= 1e-12
            off = float(a['state_inlet_offset_K'])
            assert off == pytest.approx(state.inlet_offset_K, rel=1e-9)
            assert off < 0.0
            c = (float(a['dh_core']) if series == 'b1' else float(np.sum(a['state_node_power_fraction'])))
            assert off == pytest.approx(-H*P0*c/Wc, rel=1e-9)
            assert Tout == pytest.approx(P0*c/Wc, rel=1e-6)
            assert off == pytest.approx(-H*Tout, rel=1e-6)
            sink = float(a['state_sink_K'])
            assert Tin - (sink + H*(Tout - sink)) == pytest.approx(0.0, abs=1e-9)
            assert sink == pytest.approx((Tin - H*Tout)/(1.0 - H), rel=1e-12, abs=1e-12)
            assert sink < 0.0
            # solves: the fixed point's count, history of the inlet
            solves = int(a['state_inlet_hold_solves'])
            assert solves == extra['solves']
            assert a['state_inlet_hold_history_K'].shape == (solves,)
            assert a['state_inlet_hold_history_K'][-1] == Tin
            if series == 'a1':
                assert solves == 1
            else:
                assert solves >= 3
                assert np.all(np.abs(a['state_inlet_hold_history_K'][:-1]) > 1e-12)
            rec = run.record(rid)
            assert rec['inlet_hold']['held'] is True and rec['inlet_hold']['solves'] == solves
            assert rec['inlet_hold']['tol_K'] == 1e-12 and rec['V10']['inlet_held'] is True
            assert rec['inlet_hold']['H_T0'] == H and rec['inlet_hold']['sink_K'] == sink
    assert seen == 5        # a1 and b1 (235U 8 MW), the three b1 233U plant units


def test_plant_units_carry_the_plant_return(smoke):
    n_seen = 0
    for run in (smoke['a'], smoke['b']):
        for rid in run.ids:
            series, fuel, P, rT, plant, n = _parse(rid)
            a = run.arrays(rid)
            if not plant:
                assert 'H_T' not in a and 'V8_pass' not in a
                continue
            n_seen += 1
            _, dm = _own_system(fuel)
            Wc = dm['Wc_W_per_K']
            ref = np.array([_own_plant().transfer(float(w), Wc) for w in FEW_OMEGA])
            np.testing.assert_allclose(a['H_T'], ref, rtol=1e-13, atol=0)
            assert bool(a['V8_pass']) and bool(a['V10_pass'])
            assert run.record(rid)['plant']['variant'] == 'primary'
    assert n_seen == 7 + 3


def test_sys_and_v6_units(smoke):
    c = smoke['c']
    assert c.code in (0, 1)
    for rid in c.ids:
        a = c.arrays(rid)
        if rid.startswith('sys'):
            assert set(a) == set(MC_NPZ_SYS())
            assert c.manifest(rid)['unit']['kind'] == 'sys'
        else:
            assert 'V6_pass' in a and 'omega' in a
            assert c.manifest(rid)['unit']['kind'] == 'v6'


def MC_NPZ_SYS():
    from test_msre_feedback_compare import NPZ_SYS
    return NPZ_SYS


def test_every_unit_key_has_a_tolerance_class(smoke):
    keys = PH.tolerance_spec()['keys']
    seen = set()
    for run, rid in _all_ids(smoke):
        a = run.arrays(rid)
        for k, v in a.items():
            seen.add(k)
            if v.dtype.kind in 'fc':
                assert k in keys, (rid, k)
            else:
                assert keys.get(k, 'equal') == 'equal', (rid, k)
    assert {'state_sink_K', 'state_inlet_hold_history_K', 'dh_fam_core', 'H_T',
            'state_rho_A_half'} <= seen


def test_record_bodies_in_the_driver(smoke):
    run = smoke['a']
    for rid in run.ids:
        rec = run.record(rid)
        series = rid.split('__')[0]
        assert rec['V4']['tol'] == 1e-10 and rec['V4']['max'] <= 1e-10
        assert rec['V10']['last_change_tol_K'] == 1e-10 and rec['V10']['balance_tol'] == 1e-12
        assert (rec['state'] is not None) == (series in ('a1', 'b1'))
        assert (rec['decay_heat'] is not None) == (series != 'a1')
        assert rec['rho']['kind'].startswith('about the at-power state') == (series in ('a1', 'b1'))
        assert rec['derived']['Wc_W_per_K'] > 0
        assert rec['mode'] and rec['detector']
        if series in ('a1', 'b1'):
            assert rec['rho']['rho_A_p5c'] == float(run.arrays(rid)['rho_A_p5c'])
            assert rec['state']['k_hot'] == float(run.arrays(rid)['state_k_hot'])
        if series == 'a1':
            assert rec['V10']['balanced'] is None and rec['V10']['balance'] is None
        if series.startswith('d'):
            assert rec['V10']['converged'] is None and rec['V10']['balanced'] is True


# --- V10 and the exit code ------------------------------------------------------------
def _exec_units(ids, patches=()):
    cfgs = _cfgs()
    phys = PH.load_physics(PH.SHIPPED_PHYSICS)
    plant = PH._plant_checked(phys)
    plan = {u.run_id: u for u in PH.plan_physics(cfgs, 16)}
    units = [plan[i] for i in ids]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', _few_grid)
        for obj, name, val in patches:
            mp.setattr(obj, name, val)
        st = PH.prepare_physics(units, cfgs, M=16, smoke=True, phys=phys, plant=plant)
        old = dict(PH._STATE)
        PH._STATE.clear()
        PH._STATE.update(st)
        try:
            return [PH.execute(u) for u in units]
        finally:
            PH._STATE.clear()
            PH._STATE.update(old)


def test_v10_passes_only_when_every_term_does():
    ids = ['b1__235U__P8__plant__N16', 'd1__235U__P8__rT0p5__N16', 'a1__235U__P8__rT0__N16']
    ok = _exec_units(ids)
    assert [r['status'] for r in ok] == ['ok']*3
    assert all(bool(r['arrays']['V10_pass']) for r in ok)
    assert PH._failed(ok[0]['arrays']) == []
    # the state not converged (b1 plant: converged False, balanced and held True)
    r = _exec_units(ids[:1], [(PH, 'V10_LAST_CHANGE_K', 0.0)])[0]
    assert r['status'] == 'ok' and not bool(r['arrays']['V10_pass'])
    assert r['record']['V10']['converged'] is False and r['record']['V10']['balanced'] is True
    assert r['record']['V10']['inlet_held'] is True
    assert PH._failed(r['arrays']) == ['V10']
    # no state, balance out of its bound (d1: converged None, balanced False)
    r = _exec_units(ids[1:2], [(PH, 'V10_BALANCE', -1.0)])[0]
    assert not bool(r['arrays']['V10_pass'])
    assert r['record']['V10']['converged'] is None and r['record']['V10']['balanced'] is False
    # a1: balance None, converged False
    r = _exec_units(ids[2:], [(PH, 'V10_LAST_CHANGE_K', 0.0)])[0]
    assert not bool(r['arrays']['V10_pass']) and r['record']['V10']['balanced'] is None
    # the inlet not held, the rest passing (b1 plant)
    orig = PH.solve_held

    def not_held(system, fb):
        st, hold = orig(system, fb)
        return st, dict(hold, held=False)
    r = _exec_units(ids[:1], [(PH, 'solve_held', not_held)])[0]
    assert not bool(r['arrays']['V10_pass'])
    assert r['record']['V10']['converged'] is True and r['record']['V10']['balanced'] is True
    assert r['record']['V10']['inlet_held'] is False


def test_failed_v10_gives_exit_1_with_records_written(tmp_path):
    base = _runs_dir(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PH, 'V10_LAST_CHANGE_K', 0.0)
        run = _do_run(base, 'x', 'a1__235U__P8__rT0__N16')
    assert run.code == 1
    assert run.entries['a1__235U__P8__rT0__N16']['failed'] == ['V10']
    assert (run.out / 'a1__235U__P8__rT0__N16' / 'result.npz').is_file()


def test_failed_plant_check_is_named_V8():
    assert PH._failed(dict(V3_pass=True, V4_pass=False, V6_pass=True, V8_pass=False,
                           V10_pass=True)) == ['V4', 'V8']
    assert PH._failed(dict(V3_pass=np.bool_(False))) == ['V3']
    assert PH._failed({}) == []


def test_hold_gives_up_after_eight_solves_and_with_a_wrong_tolerance():
    # b1 plant needs several solves: an allowance of one is an error unit
    r = _exec_units(['b1__235U__P8__plant__N16'], [(PH, 'HOLD_MAX_SOLVES', 2)])[0]
    assert r['status'] == 'error' and 'did not reach' in r['error']
    r = _exec_units(['b1__235U__P8__plant__N16'], [(PH, 'HOLD_TOL_K', -1.0)])[0]
    assert r['status'] == 'error' and '8 solves' in r['error']
    assert PH.HOLD_TOL_K == 1.0e-12 and PH.HOLD_MAX_SOLVES == 8


def test_hold_checks_the_state_loop_return_against_rho():
    orig = PH.at_power.solve

    class Shift:
        def __init__(self, st):
            self._st = st

        def __getattr__(self, name):
            if name == 'loop_return':
                return self._st.loop_return + 1.0e-9
            return getattr(self._st, name)
    r = _exec_units(['a1__235U__P8__plant__N16'],
                    [(PH.at_power, 'solve', lambda *a, **k: Shift(orig(*a, **k)))])[0]
    assert r['status'] == 'error' and 'differs from the state loop return' in r['error']


def test_solve_held_against_the_fixed_point_with_decay_heat():
    system, dm = _own_system('233U')
    th = MP.thermal_model_plant(dm, 5.0, _own_plant())
    fb = PH.feedback.FeedbackModel(th, MC.channels(dm, 'primary'),
                                   decay_heat=_own_decay('b1', '233U'))
    state, hold = PH.solve_held(system, fb)
    st2, rho, Wc, P0, solves = _own_hold(system, fb)
    assert hold['solves'] == solves and hold['H_T0'] == rho and hold['Wc_W_per_K'] == Wc
    assert hold['inlet_offset_K'] == pytest.approx(st2.inlet_offset_K, rel=1e-9)
    assert hold['outlet_K'] == pytest.approx(st2.outlet_K, rel=1e-9)
    assert [h['inlet_K'] for h in hold['history']][-1] == state.inlet_K
    assert hold['history'][0]['inlet_offset_K'] == -rho*P0*1.0/Wc
    for h, nxt in zip(hold['history'][:-1], hold['history'][1:]):
        assert nxt['inlet_offset_K'] == pytest.approx(-rho*P0*h['core_fraction']/Wc, rel=1e-14)
    assert hold['held'] is True and hold['tol_K'] == 1e-12
    assert 'sink_definition' in hold and 'owner ruling' in hold['rule']


def test_k0_is_compared_with_k_hot_bit_for_bit():
    """rho_A's k0 and the state's k_hot are one and the same double; a state
    whose k_hot differs (here by 1e-9) is recorded as not equal."""
    orig = PH.at_power.solve

    class Shift:
        def __init__(self, st):
            self._st = st

        def __getattr__(self, name):
            if name == 'k_hot':
                return self._st.k_hot*(1.0 + 1.0e-9)
            return getattr(self._st, name)
    ok = _exec_units(['a1__235U__P8__rT0__N16'])[0]
    assert ok['arrays']['state_rho_k0_equals_k_hot'] and ok['record']['rho']['k0_equals_k_hot'] is True
    kern = PH.at_power.kernel
    r = _exec_units(['a1__235U__P8__rT0__N16'],
                    [(PH.at_power, 'solve', lambda *a, **k: Shift(orig(*a, **k))),
                     (PH.at_power, 'kernel', lambda st, *a, **k: kern(st._st, *a, **k))])
    assert r[0]['status'] == 'ok', r[0].get('error')
    assert r[0]['record']['rho']['k0_equals_k_hot'] is False
    assert not bool(r[0]['arrays']['state_rho_k0_equals_k_hot'])


def test_v10_balance_is_the_kernels_steady_balance(smoke):
    """The balance of V10 is the kernel's record['decay_heat']['steady'] value
    (a roundoff quantity, nonzero on some units); a bound of 0 refuses those."""
    run = smoke['a']
    nonzero = []
    for rid in run.ids:
        if rid.startswith('a1'):
            continue
        r, state, system, _ = _own_unit(rid)
        bal = float(r['record']['decay_heat']['steady']['balance'])
        a = run.arrays(rid)
        assert float(a['dh_balance']) == bal and run.record(rid)['V10']['balance'] == bal
        if bal != 0.0:
            nonzero.append(rid)
    assert nonzero, 'no unit with a nonzero balance in this set'
    rid = nonzero[0]
    ok = _exec_units([rid])[0]
    assert ok['record']['V10']['balanced'] is True
    r = _exec_units([rid], [(PH, 'V10_BALANCE', 0.0)])[0]
    assert r['record']['V10']['balanced'] is False and not bool(r['arrays']['V10_pass'])


def test_publish_is_append_only(tmp_path):
    cfgs = _cfgs()
    phys = PH.load_physics(PH.SHIPPED_PHYSICS)
    plant = PH._plant_checked(phys)
    u = [x for x in PH.plan_physics(cfgs, 16) if x.run_id == 'd1__235U__P8__rT0p5__N16']
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', _few_grid)
        st = PH.prepare_physics(u, cfgs, M=16, smoke=True, phys=phys, plant=plant)
    st.update(ident=MC.tree_identity(), script_sha256=_sha(SCRIPT))
    old = dict(PH._STATE)
    PH._STATE.clear()
    PH._STATE.update(st)
    try:
        res = PH.execute(u[0])
    finally:
        PH._STATE.clear()
        PH._STATE.update(old)
    out = tmp_path / 'out'
    out.mkdir()
    dest = PH.publish(out, res, st)
    assert dest == out / u[0].run_id and (dest / 'manifest.json').is_file()
    with pytest.raises(UsageError, match='already exists'):
        PH.publish(out, res, st)
    assert not [p for p in out.iterdir() if p.name.startswith('.')]
    # an error unit publishes its manifest with the error status and no npz
    err = dict(res, status='error', error='boom')
    out2 = tmp_path / 'out2'
    out2.mkdir()
    d2 = PH.publish(out2, err, st)
    m = json.loads((d2 / 'manifest.json').read_text())
    assert m['status'] == 'error' and m['npz_keys'] == [] and not (d2 / 'result.npz').exists()


# --- chunk mode --------------------------------------------------------------------------
def test_chunk_mode_writes_the_chunk_driver(tmp_path, monkeypatch):
    out = tmp_path / 'chunk'
    plan = [u.run_id for u in PH.plan_physics(_cfgs(), 16)]
    with monkeypatch.context() as mp:
        _chunk_env(mp)
        mp.setattr(MC, 'unit_grid', _few_grid)
        code = _main(['run', '--cells', '16', '--chunk', '1/320', '--output-dir', out])
    assert code == 0
    d = json.loads((out / 'chunk-driver.json').read_text())
    assert d['record'] == 'p5-physics-chunk-driver' and d['chunk'] == '1/320'
    assert d['units'] == [plan[1]] and d['unit_count'] == 320
    assert d['host_label'] == 'owl' and d['procs'] == 1 and d['threads'] == 1
    assert [e['run_id'] for e in d['runs']] == [plan[1]]
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == [plan[1]]
    assert not list(out.glob('driver-*.json'))
    assert all(d['thread_vars'][k] == '1' for k in THREAD_VARS)
    # the compact record is one line
    assert (out / 'chunk-driver.json').read_text().count('\n') == 1


# =============================================================================
# readings and phrases (synthetic)
# =============================================================================
def _R(g=0.0, ph=0.0, peak=2.0, dip=0.5, ratio=0.1, period=40.0, n=3):
    def band(v, key):
        return {b: ({'n': n, key: v + 0.1*i} if i < 3 else {'n': 0}) for i, b in
                enumerate(('B1', 'B2', 'B3', 'B4'))}
    r1 = [dict(quantity='gain', key='src_g', bands=dict(unambiguous=band(g, 'log10_g_med'))),
          dict(quantity='phase', key='src_p', bands=dict(unambiguous=band(ph, 'dphi_med')))]
    model = dict(peak=dict(status='peak', omega=peak), dip=dict(status='dip', omega=dip, R=ratio),
                 period_min=period)
    return dict(r1=r1, model=model)


def test_reading_values_forms_and_skips():
    v = PH.reading_values(_R(g=0.5, ph=10.0))
    assert v[('gain_band', 'src_g@B1')] == 0.5 and v[('gain_band', 'src_g@B3')] == pytest.approx(0.7)
    assert ('gain_band', 'src_g@B4') not in v and ('phase_band', 'src_p@B4') not in v
    assert v[('phase_band', 'src_p@B2')] == pytest.approx(10.1)
    assert v[('omega_pk', 'model')] == pytest.approx(math.log10(2.0))
    assert v[('T_pk', 'model')] == pytest.approx(math.log10(40.0))
    assert v[('dip_frequency', 'model')] == pytest.approx(math.log10(0.5))
    assert v[('dip_ratio', 'model')] == pytest.approx(-1.0)
    assert PH.reading_values(None) == {}
    R = _R()
    R['model']['peak'] = dict(status='none')
    R['model']['dip'] = dict(status='none')
    R['model']['period_min'] = None
    v = PH.reading_values(R)
    assert v[('omega_pk', 'model')] is None and v[('T_pk', 'model')] is None
    assert v[('dip_frequency', 'model')] is None and v[('dip_ratio', 'model')] is None


@pytest.mark.parametrize('cls,floor,unit', [
    ('gain_band', 0.015, 'decade'), ('dip_ratio', 0.015, 'decade'), ('T_pk', 0.015, 'decade'),
    ('phase_band', 2.0, 'deg'), ('omega_pk', 0.01, 'decade'), ('dip_frequency', 0.01, 'decade')])
def test_floors_and_phrases(cls, floor, unit):
    assert PH._floor(cls) == (floor, unit)
    for mag, phrase in ((0.5*floor, PH.PHRASE_BELOW), (floor, PH.PHRASE_BELOW),
                        (1.0001*floor, PH.PHRASE_ABOVE), (3*floor, PH.PHRASE_ABOVE)):
        for sign in (1.0, -1.0):
            rows = PH.change_rows({(cls, 'k'): sign*mag}, {(cls, 'k'): 0.0})
            (row,) = rows
            assert row['phrase'] == phrase, (cls, sign, mag)
            assert row['floor'] == floor and row['unit'] == unit
            assert row['change'] == pytest.approx(sign*mag, rel=1e-9)
            assert row['value'] is not None and row['reference'] is not None
    assert PH.PHRASE_BELOW == 'below the reading floor' and PH.PHRASE_ABOVE == 'above the reading floor'


def test_change_rows_phase_wraps_and_missing():
    (row,) = PH.change_rows({('phase_band', 'k'): 179.0}, {('phase_band', 'k'): -179.0})
    assert row['change'] == pytest.approx(-2.0) and row['phrase'] == PH.PHRASE_BELOW
    (row,) = PH.change_rows({('phase_band', 'k'): -178.0}, {('phase_band', 'k'): 178.0})
    assert row['change'] == pytest.approx(4.0) and row['phrase'] == PH.PHRASE_ABOVE
    (row,) = PH.change_rows({('gain_band', 'k'): 1.0}, {})
    assert row['phrase'] == 'not formed' and 'reference' in row['reason'] and 'change' not in row
    (row,) = PH.change_rows({}, {('gain_band', 'k'): 1.0})
    assert row['phrase'] == 'not formed' and 'set' in row['reason']
    (row,) = PH.change_rows({('omega_pk', 'model'): None}, {('omega_pk', 'model'): 0.3})
    assert row['phrase'] == 'not formed'
    rows = PH.change_rows({('gain_band', 'b'): 1.0, ('gain_band', 'a'): 2.0},
                          {('gain_band', 'a'): 2.0, ('gain_band', 'c'): 3.0})
    assert [r['key'] for r in rows] == ['a', 'b', 'c']


def test_reference_ids():
    u = dict(power_MW=8.0, fuel='235U', r_T=0.5, plant=None)
    assert PH._reference_id(u, 4096) == 'm1__235U__P8__rT0p5__N4096'
    assert PH._reference_id(dict(u, r_T=0.0, power_MW=1.0, fuel='233U'), 4096) == \
        'm1__233U__P1__rT0__N4096'
    assert PH._reference_id(dict(u, r_T=1.0, power_MW=5.0), 2048) == 'm1__235U__P5__rT1__N2048'
    assert PH._reference_id(dict(u, plant='primary', r_T=None), 4096) == 'p1__235U__P8__N4096'


# =============================================================================
# summary on the 16-cell set with stand-in P5c and P6c summaries
# =============================================================================
def _standin(base: Path, name: str, readings: dict) -> Path:
    d = base / name
    d.mkdir()
    (d / 'summary.json').write_text(json.dumps(dict(readings=readings)), encoding='utf-8')
    return d


def _summary(base, runs, name, p5, p6, *, patch_sha=True, extra=()):
    with pytest.MonkeyPatch.context() as mp:
        if patch_sha:
            orig = PH._summary_record
            shas = {'p5c': _sha(Path(p5) / 'summary.json'), 'p6c': _sha(Path(p6) / 'summary.json')}
            mp.setattr(PH, '_summary_record', lambda path, expected, n: orig(path, shas[n], n))
        code = _main(['summary', '--runs', *runs, '--output-dir', base / name,
                      '--p5c-summary', p5, '--p6c-summary', p6, *extra])
    out = base / name / 'summary.json'
    return code, (json.loads(out.read_text()) if out.is_file() else None)


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    """Units on the full G1 grid (the readings need it): a1 at 8 MW (r_T 0,
    0.5, plant) and d1 at r_T 0.5, 235U, 16 cells."""
    base = tmp_path_factory.mktemp('p5_full') / '00runs'
    base.mkdir()
    out = []
    for name, only in (('a', 'a1__235U__P8*__N16'), ('d', 'd1__235U__P8__rT0p5__N16')):
        code = _main(['run', '--cells', '16', '--only', only, '--output-dir', base / name,
                      '--host-label', 'test author p5'])
        out.append(_Run(base / name, code))
    return dict(base=base, a=out[0], d=out[1])


@pytest.fixture(scope='module')
def summaries(full):
    base = full['base']
    e5 = _standin(base, 'p5c0', {})
    e6 = _standin(base, 'p6c0', {})
    runs = [full['a'].out, full['d'].out]
    code0, s0 = _summary(base, runs, 's0', e5, e6)
    # references: the a1 units' own readings under the P5c / P6c ids -> zero change
    rid5, rid6 = 'a1__235U__P8__rT0__N16', 'a1__235U__P8__plant__N16'
    r5 = {'m1__235U__P8__rT0__N4096': s0['readings'][rid5]}
    r6 = {'p1__235U__P8__N4096': s0['readings'][rid6]}
    p5, p6 = _standin(base, 'p5c1', r5), _standin(base, 'p6c1', r6)
    code1, s1 = _summary(base, runs, 's1', p5, p6)
    code_bad, s_bad = _summary(base, runs, 's_bad', p5, p6, patch_sha=False)
    return dict(code0=code0, s0=s0, code1=code1, s1=s1, code_bad=code_bad, s_bad=s_bad, runs=runs,
                p5=p5, p6=p6, e5=e5, e6=e6)


def test_full_grid_units_pass(full):
    assert full['a'].code == 0 and full['d'].code == 0
    assert len(full['a'].ids) == 3 and len(full['d'].ids) == 1
    with np.load(full['a'].out / 'a1__235U__P8__rT0__N16' / 'result.npz') as z:
        assert int(z['is_base'].sum()) == 401 and z['omega'].size > 401


def test_summary_judgments_on_a_smoke_set(summaries, full):
    s = summaries['s0']
    assert summaries['code0'] == 1 and s['passed'] is False       # V7: 320 planned, 4 run
    ch = s['checks']
    assert set(ch) == {'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V10', 'V11'}
    for k in ('V1', 'V2', 'V3', 'V4', 'V8', 'V10', 'V11'):
        assert ch[k]['passed'] is True, k
    assert ch['V7']['passed'] is False and ch['V7']['n_planned'] == 320
    assert len(ch['V7']['missing_run_ids']) == 316 and ch['V7']['unplanned_run_ids'] == []
    ran = set(full['a'].ids) | set(full['d'].ids)
    assert set(ch['V7']['missing_run_ids']) == _expected_ids(16) - ran
    assert ch['V8']['n_runs'] == 1 and ch['V8']['tols']['range'] == '0 <= H_T(0) < 1'
    assert ch['V10']['failures'] == [] and ch['V10']['last_change_tol_K'] == 1e-10
    assert ch['V10']['balance_tol'] == 1e-12
    assert 0.0 < ch['V10']['worst_last_change_K'] <= 1e-10
    assert 0.0 <= ch['V10']['worst_balance'] <= 1e-12
    assert s['smoke'] is True and s['of_record'] is False and s['mesh_M'] == 16
    assert s['n_runs'] == 4 and s['floors'] == PH.CARD_FLOORS
    assert s['phrases'] == [PH.PHRASE_BELOW, PH.PHRASE_ABOVE]
    assert s['expectations']['decay_heat_decade'] == 0.013 and s['expectations']['state_decade'] == 0.009
    assert s['reference'] and 'no verdict' in s['reported_not_judged']
    assert s['compare_script_sha256'] == COMPARE_PIN and s['script_sha256'] == _sha(SCRIPT)
    assert s['physics']['sha256'] == _sha(PHYS_YAML)
    assert s['host_labels'] == ['test author p5']


def test_summary_states_and_heat_fractions(summaries, full):
    s = summaries['s0']
    assert set(s['states']) == set(full['a'].ids)
    assert set(s['heat_fractions']) == set(full['d'].ids)
    for rid, v in s['states'].items():
        a = full['a'].arrays(rid)
        assert v['rho_A_state'] == float(a['rho_A']) and v['rho_A_p5c'] == float(a['rho_A_p5c'])
        assert v['rho_A_state_over_p5c_minus_1'] == pytest.approx(
            float(a['rho_A'])/float(a['rho_A_p5c']) - 1.0, rel=1e-12)
        assert v['inlet_offset_K'] == float(a['state_inlet_offset_K'])
        assert v['iterations'] == int(a['state_iterations'])
        assert v['graphite_max_K'] == float(np.max(a['state_graphite_K']))
        assert v['last_change_K'] == float(a['state_last_change_K'])
        assert v['inlet_K'] == float(a['state_inlet_K']) and v['outlet_K'] == float(a['state_outlet_K'])
        assert (v['sink_K'] is not None) == ('__plant__' in rid)
        assert (v['inlet_hold_solves'] is not None) == ('__plant__' in rid)
        if v['sink_K'] is not None:
            assert v['sink_K'] == float(a['state_sink_K'])
            assert v['inlet_hold_solves'] == 1
    for rid, v in s['heat_fractions'].items():
        a = full['d'].arrays(rid)
        assert v['core'] == float(a['dh_core']) and v['loop'] == float(a['dh_loop'])
        assert v['discharged'] == float(a['dh_discharged'])
        assert v['balance'] == float(a['dh_balance'])
        assert v['total_fraction'] == float(a['dh_total_fraction'])


def test_summary_reads_the_reference_per_unit(summaries):
    s = summaries['s1']
    ch = s['changes']
    assert set(ch) == {'a1__235U__P8__rT0__N16', 'a1__235U__P8__rT0p5__N16',
                       'a1__235U__P8__plant__N16', 'd1__235U__P8__rT0p5__N16'}
    a1 = ch['a1__235U__P8__rT0__N16']
    assert a1['reference'] == 'P5c' and a1['reference_run'] == 'm1__235U__P8__rT0__N4096'
    assert a1['set'] == 'a1' and a1['plant'] is None and a1['r_T'] == 0.0
    assert a1['fuel'] == '235U' and a1['power_MW'] == 8.0
    formed = [r for r in a1['rows'] if 'change' in r]
    assert len(formed) > 20 and all(r['change'] == 0.0 and r['phrase'] == PH.PHRASE_BELOW
                                    for r in formed)
    assert all(r['value'] is None and r['reference'] is None
               for r in a1['rows'] if 'change' not in r)
    pl = ch['a1__235U__P8__plant__N16']
    assert pl['reference'] == 'P6c' and pl['reference_run'] == 'p1__235U__P8__N4096'
    assert pl['plant'] == 'primary' and pl['r_T'] is None
    formed = [r for r in pl['rows'] if 'change' in r]
    assert len(formed) > 20 and all(r['change'] == 0.0 for r in formed)
    # units whose reference id is absent in the stand-ins: not formed
    for rid in ('a1__235U__P8__rT0p5__N16', 'd1__235U__P8__rT0p5__N16'):
        c = ch[rid]
        assert c['reference'] == 'P5c' and c['reference_run'] == 'm1__235U__P8__rT0p5__N4096'
        assert c['rows'] and all(r['phrase'] == 'not formed' for r in c['rows'])
    # the alternative normalization (P5c rho_A) for states only
    st = {i for i in ch if i.startswith('a1')}
    assert set(s['changes_p5c_rho']) == st
    assert all(v['normalization'] == 'P5c rho_A' for v in s['changes_p5c_rho'].values())
    # the a1 r_T 0 unit differs from its own P5c-rho reading (rho_A of the state != P5c's)
    alt = s['changes_p5c_rho']['a1__235U__P8__rT0__N16']['rows']
    assert any(r.get('change', 0.0) != 0.0 for r in alt)
    # largest change per series
    big = s['largest_change']['a1']
    assert set(big) == {'gain_band', 'phase_band', 'omega_pk', 'dip_frequency', 'dip_ratio', 'T_pk'}
    assert big['gain_band']['abs_change'] == 0.0 and big['gain_band']['n_above'] == 0
    assert big['gain_band']['n_formed'] > 0
    assert s['largest_change']['d1']['gain_band'] is None      # nothing formed


def test_summary_v11_needs_both_stand_ins_to_match(summaries):
    assert summaries['code1'] == 1 and summaries['s1']['checks']['V11']['passed'] is True
    bad = summaries['s_bad']
    assert summaries['code_bad'] == 1
    v11 = bad['checks']['V11']
    assert v11['passed'] is False and v11['p5c']['passed'] is False and v11['p6c']['passed'] is False
    assert v11['p5c']['expected'] == PH.P5C_SUMMARY_SHA256 and v11['p6c']['expected'] == PH.P6C_SUMMARY_SHA256
    # one stand-in right, the other wrong: still fails
    base, runs = Path(summaries['p5'].parent), summaries['runs']
    sha5, sha6 = _sha(summaries['p5'] / 'summary.json'), _sha(summaries['p6'] / 'summary.json')
    for which in ('p5c', 'p6c'):
        with pytest.MonkeyPatch.context() as mp:
            orig = PH._summary_record
            mp.setattr(PH, '_summary_record',
                       lambda path, expected, n: orig(path, expected if n == which
                                                      else {'p5c': sha5, 'p6c': sha6}[n], n))
            code = _main(['summary', '--runs', *runs, '--output-dir', base / f's_one_{which}',
                          '--p5c-summary', summaries['p5'], '--p6c-summary', summaries['p6']])
        s = json.loads((base / f's_one_{which}' / 'summary.json').read_text())
        v11 = s['checks']['V11']
        assert code == 1 and v11['passed'] is False
        assert v11['p5c']['passed'] is (which != 'p5c') and v11['p6c']['passed'] is (which != 'p6c')


def _copy_run(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _tamper(run: Path, rid: str, drop=(), **upd) -> None:
    with np.load(run / rid / 'result.npz') as z:
        arr = {k: z[k] for k in z.files if k not in drop}
    arr.update(upd)
    np.savez(run / rid / 'result.npz', **arr)


def test_summary_tampered_copies(summaries, full):
    base = full['base']
    e5, e6 = summaries['e5'], summaries['e6']
    rid = 'a1__235U__P8__plant__N16'
    # V10: a stored V10_pass False beside good values is a flag disagreement, not a failure
    # (retargeted, grok1118b: V10 is recomputed from the stored values; tampered VALUES fail,
    # see test_summary_recomputes_v4_v8_v10)
    run = _copy_run(full['a'].out, base / 'tamper_v10')
    _tamper(run, rid, V10_pass=np.array(False))
    code, s = _summary(base, [run], 's_t_v10', e5, e6)
    assert s['checks']['V10']['passed'] is True and s['checks']['V10']['failures'] == []
    assert s['checks']['V10']['stored_flag_disagreements'] == [rid]
    # V1: the physics pin of one manifest
    run = _copy_run(full['a'].out, base / 'tamper_v1')
    mpath = run / rid / 'manifest.json'
    m = json.loads(mpath.read_text())
    m['pins']['physics']['sha256'] = '0'*64
    mpath.write_text(json.dumps(m))
    code, s = _summary(base, [run], 's_t_v1', e5, e6)
    assert code == 1 and s['checks']['V1']['passed'] is False
    assert s['checks']['V1']['failures'] == [dict(run_id=rid, mismatched=['physics'])]
    # V1: a missing plant pin of the plant unit and a missing decay-heat pin of the chain unit
    runs = [_copy_run(full['a'].out, base / 'tamper_v1b'), _copy_run(full['d'].out, base / 'tamper_v1c')]
    for run, r_id, key in ((runs[0], rid, 'plant'), (runs[1], 'd1__235U__P8__rT0p5__N16', 'decay_heat')):
        mpath = run / r_id / 'manifest.json'
        m = json.loads(mpath.read_text())
        del m['pins'][key]
        mpath.write_text(json.dumps(m))
    code, s = _summary(base, runs, 's_t_v1b', e5, e6)
    assert {f['run_id']: f['mismatched'] for f in s['checks']['V1']['failures']} == {
        rid: ['plant'], 'd1__235U__P8__rT0p5__N16': ['decay_heat']}
    # V8: a stored V8_pass False beside good values is only a flag disagreement (retargeted, grok1118b)
    run = _copy_run(full['a'].out, base / 'tamper_v8')
    _tamper(run, rid, V8_pass=np.array(False))
    code, s = _summary(base, [run], 's_t_v8', e5, e6)
    assert s['checks']['V8']['passed'] is True and s['checks']['V8']['failures'] == []
    assert s['checks']['V8']['stored_flag_disagreements'] == [rid]
    # V7: the driver record removed
    run = _copy_run(full['a'].out, base / 'tamper_v7')
    for p in run.glob('driver-*.json'):
        p.unlink()
    code, s = _summary(base, [run], 's_t_v7', e5, e6)
    assert code == 1 and any('driver record' in f['missing'] for f in s['checks']['V7']['failures'])
    # V7: the driver's script or commit differs from the manifest's
    for key in ('script_sha256', 'commit'):
        run = _copy_run(full['a'].out, base / f'tamper_drv_{key}')
        (dp,) = list(run.glob('driver-*.json'))
        d = json.loads(dp.read_text())
        d[key] = 'f'*40
        dp.write_text(json.dumps(d))
        code, s = _summary(base, [run], f's_t_drv_{key}', e5, e6)
        assert code == 1
        miss = [f['missing'] for f in s['checks']['V7']['failures'] if f.get('run_id') == rid]
        assert miss and f'driver {key} differs from the manifest' in miss[0]
    # V7: the plant return missing from a plant unit's npz
    run = _copy_run(full['a'].out, base / 'tamper_v7c')
    with np.load(run / rid / 'result.npz') as z:
        arr = {k: z[k] for k in z.files if k not in ('H_T', 'V8_pass')}
    np.savez(run / rid / 'result.npz', **arr)
    code, s = _summary(base, [run], 's_t_v7c', e5, e6)
    assert {'run_id': rid, 'missing': ['H_T', 'V8_pass']} in s['checks']['V7']['failures']
    # V1: an ENDF h5 status of the driver that is not accepted
    run = _copy_run(full['a'].out, base / 'tamper_h5')
    (dp,) = list(run.glob('driver-*.json'))
    d = json.loads(dp.read_text())
    assert d['endf_h5'] and all(v['status'] in MC.H5_ACCEPTED_STATUSES for v in d['endf_h5'].values())
    fuel = sorted(d['endf_h5'])[0]
    d['endf_h5'][fuel] = dict(d['endf_h5'][fuel], status='mismatch')
    dp.write_text(json.dumps(d))
    code, s = _summary(base, [run], 's_t_h5', e5, e6)
    assert code == 1 and s['checks']['V1']['passed'] is False
    assert any(f.get('mismatched') == [f'endf_h5 {fuel}'] for f in s['checks']['V1']['failures'])
    # V7: a state key missing from an npz
    run = _copy_run(full['a'].out, base / 'tamper_v7b')
    with np.load(run / rid / 'result.npz') as z:
        arr = {k: z[k] for k in z.files if k != 'state_sink_K'}
    np.savez(run / rid / 'result.npz', **arr)
    code, s = _summary(base, [run], 's_t_v7b', e5, e6)
    assert {'run_id': rid, 'missing': ['state_sink_K']} in s['checks']['V7']['failures']


# --- grok1118b: V4, V8, V10 recomputed from stored values; of_record from the overlap gather ---

RID_P = 'a1__235U__P8__plant__N16'          # kernel unit with a plant state and V8 values
RID_D = 'd1__235U__P8__rT0p5__N16'         # kernel unit with decay heat and a state
TOL = dict(V4=1e-10, V10_last=1e-10, V10_bal=1e-12, inlet=1e-12)


def _sum_of(base, full, summaries, name, run_id, **kw):
    src = full['a'] if run_id == RID_P else full['d']
    run = _copy_run(src.out, base / f'tv_{name}')
    _tamper(run, run_id, **kw)
    return _summary(base, [run], f's_tv_{name}', summaries['e5'], summaries['e6'])


def _flat(rec, key):
    return [f['run_id'] if isinstance(f, dict) else f for f in rec['checks'][key]['failures']]


def test_summary_recomputes_v4_v8_v10(summaries, full):
    base = full['base']
    with np.load(full['a'].out / RID_P / 'result.npz') as z:
        be = np.asarray(z['backward_error'])
        assert bool(z['V4_pass']) and bool(z['V8_pass']) and bool(z['V10_pass'])
    # V4: values above the bound fail although V4_pass is stored True (M7); exactly the bound passes (M8)
    bad = be.copy()
    bad[0] = 1.001e-10
    _, s = _sum_of(base, full, summaries, 'v4bad', RID_P, backward_error=bad)
    assert s['checks']['V4']['passed'] is False and s['checks']['V4']['failures'] == [RID_P]
    assert s['checks']['V4']['stored_flag_disagreements'] == [RID_P]
    at = np.full_like(be, 1e-10)
    _, s = _sum_of(base, full, summaries, 'v4at', RID_P, backward_error=at)
    assert s['checks']['V4']['passed'] is True
    # V4: a stored V4_pass False with good values is a disagreement only
    _, s = _sum_of(base, full, summaries, 'v4flag', RID_P, V4_pass=np.array(False))
    assert s['checks']['V4']['passed'] is True and s['checks']['V4']['stored_flag_disagreements'] == [RID_P]
    # V8: every bound on its own, V8_pass stored True
    cases = dict(balance=dict(V8_balance_rel=np.array(1e-9)),
                 psum=dict(V8_primary_sum_rel=np.array(1e-6)),
                 ssum=dict(V8_secondary_sum_rel=np.array(1e-6)),
                 imag=dict(H_T0=np.array(0.5 + 1e-6j)),
                 range_hi=dict(H_T0=np.array(1.25 + 0j)),
                 range_lo=dict(H_T0=np.array(-0.25 + 0j)))
    for name, upd in cases.items():
        _, s = _sum_of(base, full, summaries, f'v8{name}', RID_P, **upd)
        v8 = s['checks']['V8']
        assert v8['passed'] is False and _flat(s, 'V8') == [RID_P], name
        assert v8['stored_flag_disagreements'] == [RID_P], name
    # V8: good values stay good (inside the bounds), flag True
    _, s = _sum_of(base, full, summaries, 'v8ok', RID_P, V8_balance_rel=np.array(5e-13))
    assert s['checks']['V8']['passed'] is True and s['checks']['V8']['stored_flag_disagreements'] == []
    # V8: a missing value fails with 'no V8 record'
    _, s = _sum_of(base, full, summaries, 'v8miss', RID_P, drop=('V8_balance_rel',))
    assert s['checks']['V8']['passed'] is False
    assert s['checks']['V8']['failures'][0]['reason'] == 'no V8 record'
    # V10: each value on its own, V10_pass stored True
    for name, rid, upd in (('last', RID_P, dict(state_last_change_K=np.array(1e-6))),
                           ('inlet_pos', RID_P, dict(state_inlet_K=np.array(1e-9))),
                           ('inlet_neg', RID_P, dict(state_inlet_K=np.array(-1e-9))),
                           ('bal_pos', RID_D, dict(dh_balance=np.array(1e-9))),
                           ('bal_neg', RID_D, dict(dh_balance=np.array(-1e-9)))):
        _, s = _sum_of(base, full, summaries, f'v10{name}', rid, **upd)
        v10 = s['checks']['V10']
        assert v10['passed'] is False and v10['failures'] == [rid], name
        assert v10['stored_flag_disagreements'] == [rid], name
    # V10: values inside the bounds with the flag stored False pass (flag disagreement only)
    _, s = _sum_of(base, full, summaries, 'v10in', RID_D, dh_balance=np.array(-5e-13),
                   V10_pass=np.array(False))
    assert s['checks']['V10']['passed'] is True
    assert s['checks']['V10']['stored_flag_disagreements'] == [RID_D]
    # (a required V10 value dropped from the npz stops the summary later, in the state and
    # heat-fraction readings, with a KeyError traceback and exit 2; judged directly in
    # test_v10_recomputed_directly_missing_and_signed_values)


def _farm_fixture(tmp_path, **over):
    """Chunk records and a gather record in the shape _of_record reads."""
    run, mapsha = 'fb-test-run', 'ab' * 32
    recs, shas = [], []
    for i in range(2):
        d = dict(run=run, map_sha256=mapsha, driver=dict(chunk=dict(index=i)), tag=i)
        p = tmp_path / f'c{i}-chunk-manifest.json'
        p.write_text(json.dumps(d))
        recs.append(p)
        shas.append(_sha(p))
    g = dict(record='farm-gather', run=run, map_sha256=mapsha, of_record=True,
             verdicts=dict(overlap=True), overlap=dict(chunk=1, **{'pass': True}),
             chunks=[dict(manifest_sha256=x) for x in shas])
    g.update(over)
    gp = tmp_path / 'gather.json'
    gp.write_text(json.dumps(g))
    return recs, gp, g


HDR_FARM = [dict(chunk=dict(index=0))]
HDR_OWL = [dict(chunk=None)]


def _ofr(smoke, headers, recs, gp):
    return PH._of_record(smoke, headers, [str(r) for r in recs], None if gp is None else str(gp))


def test_of_record_by_the_overlap_gather(tmp_path):
    recs, gp, g = _farm_fixture(tmp_path)
    ok, src = _ofr(False, HDR_FARM, recs, gp)
    assert ok is True and src['basis'] == 'overlap gather' and src['farmed'] is True
    assert src['overlap_gather']['sha256'] == _sha(gp) and all(src['overlap_gather']['items'].values())
    assert src['overlap_gather']['run'] == 'fb-test-run' and src['overlap_gather']['overlap_chunk'] == 1
    # M1/M4: a farmed set without the gather is not of record
    ok, src = _ofr(False, HDR_FARM, recs, None)
    assert ok is False and 'not of record' in src['basis']
    # M3: a smoke is not of record even with a passing gather
    ok, src = _ofr(True, HDR_FARM, recs, gp)
    assert ok is False
    # owl run: of record unless a smoke; a gather is refused there
    assert _ofr(False, HDR_OWL, [], None)[0] is True
    assert _ofr(True, HDR_OWL, [], None)[0] is False
    with pytest.raises(UsageError):
        _ofr(False, HDR_OWL, [], gp)
    # M2/M6: the gather's own flags, each alone
    for name, over in (('of_record', dict(of_record=False)),
                       ('verdict', dict(verdicts=dict(overlap=False))),
                       ('verdict_missing', dict(verdicts={})),
                       ('overlap_pass', dict(overlap=dict(chunk=1, **{'pass': False}))),
                       ('overlap_missing', dict(overlap=None))):
        d = tmp_path / name
        d.mkdir()
        r2, g2, _ = _farm_fixture(d, **over)
        ok, src = _ofr(False, HDR_FARM, r2, g2)
        assert ok is False, name
        assert sum(not v for v in src['overlap_gather']['items'].values()) == 1, name
    # M5: another run, another map, a missing chunk, a changed chunk record
    for name, over in (('run', dict(run='fb-other')), ('map', dict(map_sha256='cd' * 32))):
        d = tmp_path / name
        d.mkdir()
        r2, g2, _ = _farm_fixture(d, **over)
        ok, src = _ofr(False, HDR_FARM, r2, g2)
        assert ok is False and src['overlap_gather']['items']['bound_to_chunk_records'] is False, name
    d = tmp_path / 'missing'
    d.mkdir()
    r2, g2, _ = _farm_fixture(d)
    ok, src = _ofr(False, HDR_FARM, r2[:1], g2)
    assert ok is False and src['overlap_gather']['items']['bound_to_chunk_records'] is False
    d = tmp_path / 'extra_in_gather'
    d.mkdir()
    r2, g2, gd = _farm_fixture(d, chunks=[])
    ok, src = _ofr(False, HDR_FARM, r2, g2)
    assert ok is False
    d = tmp_path / 'changed'
    d.mkdir()
    r2, g2, _ = _farm_fixture(d)
    r2[0].write_text(r2[0].read_text().replace('"tag": 0', '"tag": 7'))
    ok, src = _ofr(False, HDR_FARM, r2, g2)
    assert ok is False and src['overlap_gather']['items']['bound_to_chunk_records'] is False
    d = tmp_path / 'empty_both'
    d.mkdir()
    _, g2, _ = _farm_fixture(d, chunks=[])
    ok, src = _ofr(False, HDR_FARM, [], g2)                  # M5c: nothing to bind is not bound
    assert ok is False and src['overlap_gather']['items']['bound_to_chunk_records'] is False
    d = tmp_path / 'nochunkrec'
    d.mkdir()
    r2, g2, _ = _farm_fixture(d)
    assert _ofr(False, HDR_FARM, [], g2)[0] is False
    # unreadable and non-gather files are refused
    with pytest.raises(UsageError):
        _ofr(False, HDR_FARM, recs, tmp_path / 'none.json')
    bad = tmp_path / 'notgather.json'
    bad.write_text(json.dumps(dict(record='other')))
    with pytest.raises(UsageError):
        _ofr(False, HDR_FARM, recs, bad)


def test_summary_cli_of_record_on_a_smoke_and_gather_refusal(summaries, full, tmp_path):
    s = summaries['s0']
    assert s['of_record'] is False and s['smoke'] is True
    assert s['of_record_source']['smoke'] is True and s['of_record_source']['farmed'] is False
    # --overlap-gather on a set that is not farmed exits 2
    g = tmp_path / 'g.json'
    g.write_text(json.dumps(dict(record='farm-gather')))
    code, _ = _summary(full['base'], summaries['runs'], 's_gref', summaries['p5'], summaries['p6'],
                       extra=('--overlap-gather', g))
    assert code == 2


def test_summary_refusals(tmp_path, summaries, full):
    base = _runs_dir(tmp_path)
    runs = [full['d'].out]
    p5, p6 = summaries['p5'], summaries['p6']
    assert _main(['summary', '--runs', *runs, '--output-dir', full['base'] / 's1',
                  '--p5c-summary', p5, '--p6c-summary', p6]) == 2        # exists
    assert _main(['summary', '--runs', *runs, '--output-dir', '/no_such_root/out',
                  '--p5c-summary', p5, '--p6c-summary', p6]) == 2        # outside 00runs
    assert _main(['summary', '--runs', *runs, '--output-dir', base / 'n',
                  '--p5c-summary', tmp_path / 'none', '--p6c-summary', p6]) == 2
    assert _main(['summary', '--runs', *runs, '--output-dir', base / 'n2',
                  '--p5c-summary', p5, '--p6c-summary', tmp_path / 'none']) == 2
    with pytest.raises(SystemExit):
        _main(['summary', '--runs', *runs, '--output-dir', base / 'n3', '--p5c-summary', p5])
    # an alien run directory (P6c schema) is refused
    plant_runs = base / 'plant_runs'
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', _few_grid)
        code = MP.main(['run', '--config', str(ROOT / 'configs/feedback/msre_235u.yaml'),
                        '--plant', str(ROOT / 'configs/feedback/msre_plant.yaml'), '--cells', '16',
                        '--only', 'p1__235U__P8__N16', '--output-dir', str(plant_runs),
                        '--host-label', 'test author'])
    assert code == 0
    assert _main(['summary', '--runs', plant_runs, '--output-dir', base / 'n4',
                  '--p5c-summary', p5, '--p6c-summary', p6]) == 2


# =============================================================================
# the run of record (gitignored 00runs/; skipped when absent)
# =============================================================================
def _runs_root() -> Path | None:
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT / '00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT / common).resolve().parent
                cands.append(main / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_file(c / SUMMARY_REL):
            return c
    return None


@pytest.fixture(scope='module')
def record():
    root = _runs_root()
    run = None if root is None else root / P5_DATE / 'atpower-p5-run-M4096'
    if root is None or not readable_dir(run):
        pytest.skip('P5 records of record absent (gitignored 00runs/)')
    summ = root / SUMMARY_REL
    assert _sha(summ) == SUMMARY_SHA
    return dict(root=root, run=run, summary=summ)


@functools.lru_cache(maxsize=None)
def _stored(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _rec_unit(rec, rid):
    d = rec['run'] / rid
    with np.load(d / 'result.npz', allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    return arr, json.loads((d / 'manifest.json').read_text())


def test_record_summary_judgments(record):
    s = _stored(str(record['summary']))
    assert s['schema'] == 'msrnoise.feedback.msre_compare.p5-physics'
    assert set(s['checks']) == {'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V10', 'V11'}
    for k in ('V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V10', 'V11'):
        assert s['checks'][k]['passed'] is True, k
    assert s['passed'] is True and s['n_runs'] == 320 and s['of_record'] is True
    assert s['smoke'] is False and s['mesh_M'] == 4096
    assert s['checks']['V7']['n_planned'] == 320 and s['checks']['V7']['missing_run_ids'] == []
    assert s['checks']['V7']['unplanned_run_ids'] == []
    assert s['checks']['V10']['worst_last_change_K'] <= 1e-10 and s['checks']['V10']['worst_balance'] <= 1e-12
    assert s['checks']['V10']['worst_last_change_K'] < 8e-11          # margin 1.3 to the bound
    assert s['checks']['V10']['worst_balance'] < 1e-14
    assert s['checks']['V8']['n_runs'] == 84
    assert s['checks']['V11']['p5c']['sha256'] == PH.P5C_SUMMARY_SHA256
    assert s['checks']['V11']['p6c']['sha256'] == PH.P6C_SUMMARY_SHA256
    assert s['compare_script_sha256'] == COMPARE_PIN
    assert s['plant_script_sha256'] == PLANT_PIN_RECORD
    assert s['floors'] == PH.CARD_FLOORS
    assert s['physics']['sha256'] == _sha(PHYS_YAML)
    # the pinned plant script is the blob of master's history (PLANT_PIN_BLOB, also at
    # 4c868b38); the record commit itself is reachable only from a pre-rebase ref of the main
    # checkout, so the blob is read by id (REV-810f5cf-01). This tree's script differs from it
    # only in summary_p6c and the module docstring (TASK-20261124-03 P2), which P5 does not use
    from test_msre_feedback_plant import PLANT_P2_REMOVED, plant_change_since_record
    assert len(s['commits']) == 1
    old = subprocess.run(['git', '-C', str(ROOT), 'cat-file', 'blob', PLANT_PIN_BLOB],
                         capture_output=True, env=_clean_env())
    if old.returncode != 0:
        pytest.skip(f'blob {PLANT_PIN_BLOB[:8]} of the pinned plant script absent from this clone')
    assert hashlib.sha256(old.stdout).hexdigest() == PLANT_PIN_RECORD
    removed, outside = plant_change_since_record(old.stdout.decode(),
                                                 PLANT_SCRIPT.read_text(encoding='utf-8'))
    assert removed == PLANT_P2_REMOVED and outside == []


def test_record_has_the_320_planned_units(record):
    ids = sorted(p.name for p in record['run'].iterdir() if (p / 'manifest.json').is_file())
    assert len(ids) == 320 and set(ids) == _expected_ids(4096)
    assert set(ids) == {u.run_id for u in PH.plan_physics(_cfgs(), 4096)}
    scripts, commits = set(), set()
    for rid in ids:
        m = json.loads((record['run'] / rid / 'manifest.json').read_text())
        assert m['status'] == 'ok' and m['smoke'] is False and m['mesh_M'] == 4096
        scripts.add(m['script_sha256'])
        commits.add(m['commit'])
        assert m['tree_dirty'] is False
    assert len(scripts) == 1 and len(commits) == 1
    s = _stored(str(record['summary']))
    assert s['commits'] == sorted(commits)


def test_record_chunks_follow_the_plan_order(record):
    plan = [u.run_id for u in PH.plan_physics(_cfgs(), 4096)]
    chunks = sorted((record['run'] / 'chunk-records').glob('c0?-chunk-manifest.json'))
    assert len(chunks) == 8
    units, salt = [], []
    for i, p in enumerate(chunks):
        d = json.loads(p.read_text())['driver']
        assert d['chunk'] == f'{i}/8' and d['unit_count'] == 320 and d['smoke'] is False
        assert d['mesh_M'] == 4096 and d['exit_code'] == 0
        assert d['compare_script_sha256'] == COMPARE_PIN
        units += d['units']
        salt.append(sum(1 for r in d['units'] if r.split('__')[0] in ('d2', 'b1') and r[:2] != 'v6'))
    assert units == plan
    assert sorted(salt) == [10]*4 + [11]*4


def test_record_units_rejudged(record):
    ids = sorted(p.name for p in record['run'].iterdir() if (p / 'manifest.json').is_file())
    rho_by_sys = {}
    n_state = n_plant_state = n_dh = 0
    for rid in ids:
        if rid.startswith(('sys__', 'v6__')):
            continue
        a, m = _rec_unit(record, rid)
        series, fuel, P, rT, plant, n = _parse(rid)
        assert bool(a['V4_pass']) and bool(a['V10_pass']), rid
        assert float(a['backward_error'].max()) <= 1e-10
        assert float(a['backward_error'].max()) < 1e-12              # margin 100x
        np.testing.assert_allclose(a['K_rho'], a['power']/float(a['rho_A']), rtol=1e-14, atol=0)
        np.testing.assert_allclose(a['K_rho_p5c'], a['power']/float(a['rho_A_p5c']), rtol=1e-14, atol=0)
        key = (fuel, n)
        rho_by_sys.setdefault(key, set()).add(float(a['rho_A_p5c']))
        if series in ('a1', 'b1'):
            n_state += 1
            assert float(a['state_last_change_K']) <= 1e-10
            assert bool(a['state_rho_k0_equals_k_hot'])
            assert float(a['rho_A']) == pytest.approx(float(a['rho_A_p5c']), rel=1e-2)
            assert float(a['state_rho_k_minus']) > float(a['state_rho_k0']) > float(a['state_rho_k_plus'])
        else:
            assert float(a['rho_A']) == float(a['rho_A_p5c'])
            assert 'state_k_hot' not in a
        if series != 'a1':
            n_dh += 1
            assert float(a['dh_core']) + float(a['dh_loop']) + float(a['dh_discharged']) == \
                pytest.approx(1.0, abs=1e-12)
            assert abs(float(a['dh_balance'])) <= 1e-12
            assert bool(np.all(a['dh_fam_is_salt'])) == (series in ('d2', 'b1'))
            assert a['dh_fam_decay_per_s'].shape == ((1,) if series.startswith('d3') else (37,))
            if series.startswith('d3'):
                f, lam = E1[series]
                assert a['dh_fam_decay_per_s'][0] == lam and a['dh_fam_power_fraction'][0] == f
        if plant:
            assert bool(a['V8_pass'])
            H = float(np.real(a['H_T0']))
            assert 0.0 <= H < 1.0
            if series in ('a1', 'b1'):
                n_plant_state += 1
                Tin, Tout, sink = (float(a['state_inlet_K']), float(a['state_outlet_K']),
                                   float(a['state_sink_K']))
                assert abs(Tin) <= 1e-12
                assert Tin - (sink + H*(Tout - sink)) == pytest.approx(0.0, abs=1e-8)
                assert sink < 0.0 and float(a['state_inlet_offset_K']) < 0.0
                assert int(a['state_inlet_hold_solves']) == a['state_inlet_hold_history_K'].size
                if series == 'a1':
                    assert int(a['state_inlet_hold_solves']) == 1
                else:
                    assert int(a['state_inlet_hold_solves']) >= 3
        else:
            assert 'H_T' not in a
            if series in ('a1', 'b1'):
                assert float(a['state_inlet_offset_K']) == 0.0 and 'state_sink_K' not in a
    assert n_state == 72 and n_plant_state == 24 and n_dh == 276
    for key, vals in rho_by_sys.items():
        assert len(vals) == 1, key                       # one P5c rho_A per fuel and mesh


def test_record_reported_phrases_follow_the_floors(record):
    s = _stored(str(record['summary']))
    ch = s['changes']
    assert len(ch) == 156                                # the M-role kernel units
    floors = {'phase_band': 2.0, 'omega_pk': 0.01, 'dip_frequency': 0.01}
    n_rows = 0
    for rid, c in ch.items():
        assert rid.endswith('__N4096') and c['reference'] == ('P6c' if c['plant'] else 'P5c')
        u = _rec_unit(record, rid)[1]['unit']
        assert c['set'] == u['physics'] and c['series'] == u['series'] and c['fuel'] == u['fuel']
        for row in c['rows']:
            n_rows += 1
            fl = floors.get(row['kind'], 0.015)
            assert row['floor'] == fl
            if 'change' in row:
                assert row['phrase'] == (PH.PHRASE_BELOW if abs(row['change']) <= fl
                                         else PH.PHRASE_ABOVE)
                if row['kind'] != 'phase_band':
                    assert row['change'] == pytest.approx(row['value'] - row['reference'], abs=1e-12)
            else:
                assert row['phrase'] == 'not formed'
    assert n_rows > 1000
    # the largest change per series, re-derived from the rows
    for ser, per in s['largest_change'].items():
        for cls, rec in per.items():
            cand = [abs(r['change']) for c in ch.values() if c['series'] == ser
                    for r in c['rows'] if r['kind'] == cls and 'change' in r]
            if not cand:
                assert rec is None
                continue
            assert rec['abs_change'] == max(cand)
            n_above = sum(1 for c in ch.values() if c['series'] == ser for r in c['rows']
                          if r['kind'] == cls and r.get('phrase') == PH.PHRASE_ABOVE)
            assert rec['n_above'] == n_above and rec['n_formed'] == len(cand)


def test_record_readings_of_the_report(record):
    """The reported band-median gain changes (reported, not judged): the
    state alone stays below the 0.015 decade floor on every band; each decay
    heat set has its largest change above it (card expectations 0.013 and
    0.009 decade)."""
    s = _stored(str(record['summary']))
    g = {ser: per['gain_band'] for ser, per in s['largest_change'].items()}
    expect = dict(a1=0.0027, d1=0.026, d2=0.031, b1=0.030, d3a=0.038, d3b=0.0019, d3c=0.032)
    for ser, v in expect.items():
        assert g[ser]['abs_change'] == pytest.approx(v, abs=6e-4), ser
    assert g['a1']['n_above'] == 0 and g['a1']['n_formed'] == 81
    assert g['a1']['abs_change'] < PH.CARD_FLOORS['gain_decade']
    for ser in ('d1', 'd2', 'b1', 'd3a', 'd3c'):
        assert g[ser]['abs_change'] > PH.CARD_FLOORS['gain_decade'] and g[ser]['n_above'] > 0
    assert g['d3b']['abs_change'] < PH.CARD_FLOORS['gain_decade']
    heat = s['heat_fractions']
    for rid, v in heat.items():
        if rid.startswith(('d2__235U__P8__plant__N4096', 'b1__235U__P8__plant__N4096')):
            assert v['core'] == pytest.approx(0.960, abs=1.5e-3)
            assert v['loop'] == pytest.approx(0.040, abs=1.5e-3)
        if rid.startswith(('d2__233U__P8__plant__N4096', 'b1__233U__P8__plant__N4096')):
            assert v['core'] == pytest.approx(0.966, abs=1.5e-3)
            assert v['loop'] == pytest.approx(0.034, abs=1.5e-3)


@pytest.mark.skipif(not os.environ.get(REPLAY_ENV), reason=f'opt in: {REPLAY_ENV}=1')
def test_record_summary_replay(record, tmp_path):
    """Retargeted (grok1118b): the replay passes --overlap-gather and is compared with the summary
    of record r2 (everything but the script hash, of_record_source and the V4/V8/V10 recompute
    fields); the checks, readings, states, fractions and changes still equal the old summary 2ce65bfb."""
    root = record['root']
    p5 = root / 'feedback' / '2026-11-09' / 'p5c-summary-M4096'
    p6 = root / 'feedback' / '2026-11-14' / 'p6c-summary2-M4096'
    gather = root / GATHER_REL
    if not (readable_file(p5 / 'summary.json') and readable_file(p6 / 'summary.json')
            and readable_file(gather) and readable_file(root / SUMMARY_R2_REL)):
        pytest.skip('P5c, P6c summary, overlap gather or r2 summary of record absent')
    chunks = sorted((record['run'] / 'chunk-records').glob('c0?-chunk-manifest.json'))
    out = _runs_dir(tmp_path) / 'replay'
    code = _main(['summary', '--runs', record['run'], '--output-dir', out, '--p5c-summary', p5,
                  '--p6c-summary', p6, '--chunk-records', *chunks, '--overlap-gather', gather])
    new = json.loads((out / 'summary.json').read_text())
    r2 = _stored(str(root / SUMMARY_R2_REL))
    old = _stored(str(record['summary']))
    assert code == 0 and new['passed'] is True and new['of_record'] is True
    for k in set(r2) - {'script_sha256', 'of_record_source', 'checks'}:
        assert new[k] == r2[k], k
    assert new['of_record_source'] == r2['of_record_source']
    assert new['checks'] == r2['checks']
    for k in ('states', 'heat_fractions', 'changes', 'largest_change', 'n_runs'):
        assert new[k] == old[k], k
    assert set(new['checks']) == set(old['checks'])
    for k in new['checks']:
        if k in ('V4', 'V8', 'V10'):
            for kk, v in old['checks'][k].items():
                if kk not in ('judged_from', 'failed_items', 'inlet_tol_K', 'stored_flag_disagreements'):
                    assert new['checks'][k][kk] == v, (k, kk)
        else:
            assert new['checks'][k] == old['checks'][k], k


def test_record_summary_r2_of_record(record):
    root = record['root']
    p = root / SUMMARY_R2_REL
    if not readable_file(p):
        pytest.skip('r2 summary of record absent')
    assert _sha(p) == SUMMARY_R2_SHA
    s = _stored(str(p))
    assert s['of_record'] is True and s['smoke'] is False and s['passed'] is True
    src = s['of_record_source']
    assert src['farmed'] is True and src['smoke'] is False and src['basis'] == 'overlap gather'
    og = src['overlap_gather']
    assert og['items'] and all(v is True for v in og['items'].values())
    assert set(og['items']) == {'gather_of_record', 'verdict_overlap', 'overlap_pass',
                                'bound_to_chunk_records'}
    assert og['run'] == 'fb-atpower-p5-run-2026-11-18'
    assert og['map_sha256'] == 'ff8236bd387a5531249726b433e7be290da2a53efb2e6ae2da4043ed365001c5'
    assert og['overlap_chunk'] == 1
    gp = root / GATHER_REL
    if readable_file(gp):
        assert og['sha256'] == _sha(gp)
    for k in ('V4', 'V8', 'V10'):
        c = s['checks'][k]
        assert c['passed'] is True and c['stored_flag_disagreements'] == [], k
        assert 'recomputed' in c['judged_from'], k


# --- default-run mesh pairs: V5 scope and the M-only changes (REV-cf14e22-02) ------

@pytest.fixture(scope='module')
def mesh_pairs(tmp_path_factory):
    """Two sets (a1, d1) at one power, each at M = 32 and M/2 = 16 (smoke, ~40 s)."""
    base = tmp_path_factory.mktemp('p5_pairs') / '00runs'
    base.mkdir()
    runs = []
    for name, only in (('a', 'a1__235U__P8__rT0__N*'), ('d', 'd1__235U__P8__rT0p5__N*')):
        r = _Run(base / name, _main(['run', '--cells', '32', '--only', only,
                                     '--output-dir', base / name, '--host-label', 'test author p5']))
        assert r.code == 0 and len(r.ids) == 2
        runs.append(r)
    e5, e6 = _standin(base, 'p5c0', {}), _standin(base, 'p6c0', {})
    code, s = _summary(base, [r.out for r in runs], 's', e5, e6)
    return dict(code=code, s=s, ids=[i for r in runs for i in r.ids])


def test_summary_v5_judges_every_set_pair_and_changes_are_mesh_M_only(mesh_pairs):
    s = mesh_pairs['s']
    assert s is not None and s['mesh_M'] == 32 and s['n_runs'] == 4
    v5 = s['checks']['V5']
    assert v5['mesh_M'] == 32 and v5['n_pairs'] == 2
    by = {p['pair'][0]: p for p in v5['pairs']}
    assert set(by) == {'a1', 'd1'}                       # every set's pair, not a1 only
    for series, rid in (('a1', 'a1__235U__P8__rT0__N'), ('d1', 'd1__235U__P8__rT0p5__N')):
        p = by[series]
        assert p['runs'] == {'M': rid + '32', 'M/2': rid + '16'}
        assert p['n_judged'] > 20
    # changes against P5c / P6c are reported at mesh M only, never for the M/2 units
    ch = s['changes']
    assert set(ch) == {'a1__235U__P8__rT0__N32', 'd1__235U__P8__rT0p5__N32'}
    assert set(s['changes_p5c_rho']) <= set(ch)


def test_manifest_keys_are_the_identity_set_and_no_float_outside_unit_and_criteria(smoke):
    """Mutant M16 (a computed value, e.g. power0, in manifest.json): the key set
    is pinned and no float sits outside `unit` (identity) and `criteria`."""
    run = smoke['a']
    want = {'record', 'schema', 'run_id', 'status', 'unit', 'case_sha256', 'pins', 'commit',
            'tree', 'tree_dirty', 'script_sha256', 'smoke', 'mesh_M', 'npz_keys', 'criteria',
            'record_body_in'}

    def floats(x):
        if isinstance(x, float):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from floats(v)
        elif isinstance(x, list):
            for v in x:
                yield from floats(v)

    for rid in run.ids:
        m = run.manifest(rid)
        assert set(m) == want, (rid, set(m) ^ want)
        for k, v in m.items():
            if k not in ('unit', 'criteria'):
                assert not list(floats(v)), (rid, k)


def test_v10_recomputed_directly_missing_and_signed_values():
    ud = dict(physics='d1', plant=None)                 # decay heat, no state
    ub = dict(physics='b1', plant=None)                 # state and decay heat
    up = dict(physics='a1', plant='primary')            # state, plant, no decay heat
    assert PH._v10_recomputed(ud, dict(dh_balance=1e-13)) == []
    assert PH._v10_recomputed(ud, dict(dh_balance=-1e-9)) == ['balance']              # M11
    assert PH._v10_recomputed(ud, dict(dh_balance=1e-9)) == ['balance']
    assert PH._v10_recomputed(ud, dict(dh_balance=-1e-12)) == []
    assert PH._v10_recomputed(ud, {}) == ['dh_balance missing']                       # M12
    assert PH._v10_recomputed(ud, dict(dh_balance=float('nan'))) == ['balance']
    good_b = dict(state_last_change_K=1e-12, dh_balance=1e-13)
    assert PH._v10_recomputed(ub, good_b) == []
    assert PH._v10_recomputed(ub, dict(good_b, state_last_change_K=2e-10)) == ['last change']
    assert PH._v10_recomputed(ub, dict(dh_balance=0.0)) == ['state_last_change_K missing']
    good_p = dict(state_last_change_K=1e-12, state_inlet_K=-1e-13)
    assert PH._v10_recomputed(up, good_p) == []
    assert PH._v10_recomputed(up, dict(good_p, state_inlet_K=-1e-9)) == ['inlet held']
    assert PH._v10_recomputed(up, dict(state_last_change_K=1e-12)) == ['state_inlet_K missing']


def test_v8_recomputed_directly_range_and_imag_bounds():
    """REV-f959a61-01: H_T(0) = 1 fails the range (0 <= Re < 1; mutant 0 <= Re <= 1), |Im| exactly
    V8_IMAG_TOL passes (mutant '<'), just above fails; a 0 real part is inside."""
    good = dict(V8_primary_sum_rel=0.0, V8_secondary_sum_rel=0.0, V8_balance_rel=0.0)

    def v8(h):
        return PH._v8_recomputed(dict(good, H_T0=h))

    assert v8(complex(0.5, 0.0)) == (True, [])
    assert v8(complex(1.0, 0.0)) == (False, ['range'])
    assert v8(complex(0.0, 0.0)) == (True, [])
    assert v8(complex(-1e-3, 0.0)) == (False, ['range'])
    assert PH.mfp.V8_IMAG_TOL == 1e-12
    assert v8(complex(0.5, PH.mfp.V8_IMAG_TOL)) == (True, [])
    assert v8(complex(0.5, -PH.mfp.V8_IMAG_TOL)) == (True, [])
    assert v8(complex(0.5, 1.0000001e-12)) == (False, ['imag'])
    assert v8(complex(0.5, -1.0000001e-12)) == (False, ['imag'])   # REV-1d521b1-02 (mutant: sign dropped)


def test_of_record_overlap_pass_must_be_the_bool_true(tmp_path):
    """REV-f959a61-01: a truthy non-bool `pass` is not a pass (mutant overlap_pass=bool(...))."""
    for i, val in enumerate((1, 'yes', [1])):
        d = tmp_path / f'truthy{i}'
        d.mkdir()
        recs, gp, _ = _farm_fixture(d, overlap=dict(chunk=1, **{'pass': val}))
        ok, src = _ofr(False, HDR_FARM, recs, gp)
        assert ok is False and src['overlap_gather']['items']['overlap_pass'] is False, val
