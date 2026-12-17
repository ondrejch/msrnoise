"""TASK-20261124-01 P1 (owner 2026-11-24, "Pack 2 runs per worker"): the OpenMC
run tools' packed mode (``--packed``) and its preflight.

Derived from the card (P1 design item 8, OQ-2, OQ-3, OQ-6, mutants M13-M17,
M29-M32) and the committed tools, never from the implementer's drivers. The
references are the card's numbers written out here:

- a packed run is one of at most two runs of one c01 worker: the 1-minute
  load bound is 32 + 12 = 44.0 (exactly 44.0 passes, the next double above
  refuses), at most ONE process whose name contains 'openmc' (the
  co-tenant's), CPU model 'AMD EPYC 7543P 32-Core Processor'; without
  ``--packed`` the bound stays 32.0 with no openmc process (rule text and
  record unchanged: the default rule text is pinned below by sha256 of the
  text of master 77630d28, and by its key set);
- ``--packed`` needs NOISEDT_GW_SLOT in {0, 1} and the gateway job's
  meta.json (NOISEDT_GW_JOB_DIR) naming the worker index and the slot (else
  exit 2, nothing run), is refused at every other site, and keeps 12 threads;
- the cap gate of a packed run judges projection x 1.25 (OQ-6; 1.25 is a
  dyadic double, so the product is exact on dyadic projections) and records
  the factor; the site record gains ``slot``, ``packed`` and
  ``openmc_processes_at_start`` only under ``--packed``.

Everything is offline (stand-in ps, CPU model, load, ldd and OpenMC).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import platform
import sys
import types
from pathlib import Path

import pytest

import test_tfm_h_p1a as H
import test_tfm_msre_p2 as P2T
import test_tfm_msre_p3a as P3A
import test_tfm_msre_p7 as P7

TM = P2T.TM
TC = H.TC
ROOT = Path(__file__).resolve().parents[1]
CPU = 'AMD EPYC 7543P 32-Core Processor'
DEFAULT_RULE_SHA256 = hashlib.sha256((
    "1-minute load <= 32.0, no process whose name contains 'openmc', CPU model 'AMD EPYC 7543P "
    "32-Core Processor' (the E1 model): the owner's rule of 2026-10-18 for gateway runs (each "
    'worker only when its env probe matches E1 and its load is <= 32; card addendum 2026-10-18 '
    'PA4, SH1)').encode()).hexdigest()
LOAD_PACKED = 44.0


@pytest.fixture(autouse=True)
def _env_hygiene(monkeypatch):
    for key in [k for k in os.environ if k.startswith('GIT_') or k.startswith('NOISEDT_GW_')]:
        monkeypatch.delenv(key)


def _poll(load=1.0, openmc=0, cpu=CPU) -> dict:
    return {'checked': 't', 'openmc_processes': openmc, 'loadavg': [load, 1.0, 1.0],
            'cpu_model': cpu, 'host': 'necluster worker 3'}


def _slot_env(tmp_path, mp, *, index=3, slot=1, env_slot=None, meta=True):
    """The packed gateway job's environment: its job directory with meta.json, NOISEDT_GW_SLOT."""
    job = tmp_path / 'gwjob'
    job.mkdir(exist_ok=True)
    if meta:
        (job / 'meta.json').write_text(json.dumps({'worker_index': index, 'slot': slot, 'slots': 2}))
    mp.setenv('NOISEDT_GW_JOB_DIR', str(job))
    if env_slot is not False:
        mp.setenv('NOISEDT_GW_SLOT', str(slot if env_slot is None else env_slot))


# ------------------------------------------------------------------ the poll rule

@pytest.mark.parametrize('poll,ok', [
    (_poll(44.0), True), (_poll(0.0), True), (_poll(44.01), False),
    (_poll(math.nextafter(44.0, math.inf)), False), (_poll(32.5), True), (_poll(43.99), True),
    (_poll(10.0, openmc=1), True), (_poll(44.0, openmc=1), True), (_poll(10.0, openmc=2), False),
    (_poll(10.0, openmc=3), False), (_poll(10.0, cpu='AMD EPYC 7763 64-Core Processor'), False),
    (_poll(10.0, cpu=CPU + ' (x)'), False), (_poll(10.0, cpu=None), False)])
def test_packed_poll_boundaries(poll, ok):
    """M13 (two openmc processes accepted), M14 (the load bound stays 32): packed, load <= 44.0 and
    at most one openmc process and the E1 model."""
    assert TM.cluster_poll_pass(poll, packed=True) is ok
    assert TM.cluster_poll_pass(poll, True) is ok


@pytest.mark.parametrize('poll,ok', [
    (_poll(32.0), True), (_poll(32.01), False), (_poll(40.0), False), (_poll(5.0, openmc=1), False),
    (_poll(math.nextafter(32.0, math.inf)), False)])
def test_default_poll_is_unchanged(poll, ok):
    """P1-O1: without packed the rule is the 2026-10-18 one (32.0, no openmc process), whether packed
    is omitted or False."""
    assert TM.cluster_poll_pass(poll) is ok
    assert TM.cluster_poll_pass(poll, packed=False) is ok


def test_default_rule_text_and_constants_are_pinned():
    """M16: the default rule text is that of master (sha256 of the text), its dict unchanged, and the
    packed rule is a different text that names the owner ruling, 44.0 and one openmc process."""
    assert hashlib.sha256(TM.CLUSTER_PREFLIGHT_RULE.encode()).hexdigest() == DEFAULT_RULE_SHA256
    assert TM.CLUSTER_PREFLIGHT == {'load_max': 32.0, 'poll_s': 15, 'wait_s': 300, 'cpu_model': CPU}
    rule = TM.CLUSTER_PREFLIGHT_PACKED_RULE
    assert rule != TM.CLUSTER_PREFLIGHT_RULE
    for word in ('44.0', '2026-11-24', "'openmc'", 'at most 1', CPU, 'Pack 2 runs per worker'):
        assert word in rule, word
    assert TM.PACK_PROJECTION_FACTOR == 1.25


def test_default_preflight_record_has_no_packed_keys(monkeypatch):
    """M16: the default record is byte-for-byte master's keys, rule and load bound."""
    monkeypatch.setattr(TM, 'cluster_poll', lambda: _poll(31.0))
    pf = TM.preflight_cluster(wait_s=0.0, poll_s=0.01)
    assert sorted(pf) == sorted(['site', 'polls', 'n_polls', 'waited_s', 'poll_s', 'wait_s', 'rule', 'load_max',
                                 'cpu_model_expected', 'openmc_processes', 'load1', 'cpu_model', 'pass'])
    assert pf['rule'] == TM.CLUSTER_PREFLIGHT_RULE and pf['load_max'] == 32.0 and pf['pass'] is True
    monkeypatch.setattr(TM, 'cluster_poll', lambda: _poll(33.0))
    assert TM.preflight_cluster(wait_s=0.0, poll_s=0.01)['pass'] is False


def test_packed_preflight_record(monkeypatch):
    """M13, M14, M16: packed record: rule text of the packed rule, load_max 44.0, packed true, at most
    one openmc process; polls until one passes."""
    seq = iter([_poll(60.0), _poll(20.0, openmc=2), _poll(43.0, openmc=1)])
    monkeypatch.setattr(TM, 'cluster_poll', lambda: next(seq))
    pf = TM.preflight_cluster(wait_s=30.0, poll_s=0.001, packed=True)
    assert pf['pass'] is True and pf['n_polls'] == 3 and pf['load1'] == 43.0
    assert pf['rule'] == TM.CLUSTER_PREFLIGHT_PACKED_RULE and pf['load_max'] == 44.0
    assert pf['packed'] is True and pf['openmc_processes_max'] == 1 and pf['openmc_processes'] == 1
    assert pf['cpu_model_expected'] == CPU and pf['site'] == 'necluster'
    monkeypatch.setattr(TM, 'cluster_poll', lambda: _poll(44.5))
    assert TM.preflight_cluster(wait_s=0.0, poll_s=0.01, packed=True)['pass'] is False
    monkeypatch.setattr(TM, 'cluster_poll', lambda: _poll(5.0, openmc=2))
    assert TM.preflight_cluster(wait_s=0.0, poll_s=0.01, packed=True)['pass'] is False
    monkeypatch.setattr(TM, 'cluster_poll', lambda: _poll(5.0, cpu='Intel i7'))
    pf = TM.preflight_cluster(wait_s=5.0, poll_s=0.01, packed=True)
    assert pf['pass'] is False and pf['n_polls'] == 1          # another CPU model is refused at once


# ------------------------------------------------------------------ the slot record

def test_packed_slot_record_ok_and_counts_openmc(tmp_path, monkeypatch):
    """The slot, packed true and the openmc processes at start (names containing 'openmc')."""
    _slot_env(tmp_path, monkeypatch, index=7, slot=0)
    monkeypatch.setattr(TM, '_ps_comms', lambda: ['bash', 'openmc', 'x-openmc-y', 'python3'])
    assert TM.packed_slot_record(7) == {'slot': 0, 'packed': True, 'openmc_processes_at_start': 2}
    _slot_env(tmp_path, monkeypatch, index=7, slot=1)
    monkeypatch.setattr(TM, '_ps_comms', lambda: ['bash'])
    assert TM.packed_slot_record(7) == {'slot': 1, 'packed': True, 'openmc_processes_at_start': 0}


@pytest.mark.parametrize('case', ['no slot env', 'slot 2', 'slot empty', 'slot word', 'no job dir env', 'no meta',
                                  'meta other index', 'meta other slot', 'meta index bool', 'meta index string'])
def test_packed_slot_record_refusals(tmp_path, monkeypatch, case):
    """M15: every check of the packed gateway job is made (NOISEDT_GW_SLOT 0 or 1, the job directory, the
    meta.json worker index equal to --worker-index and slot equal to the variable): ValueError."""
    monkeypatch.setattr(TM, '_ps_comms', lambda: [])
    job = tmp_path / 'gwjob'
    job.mkdir()
    meta = {'worker_index': 3, 'slot': 1, 'slots': 2}
    env = {'NOISEDT_GW_SLOT': '1', 'NOISEDT_GW_JOB_DIR': str(job)}
    if case == 'no slot env':
        del env['NOISEDT_GW_SLOT']
    elif case == 'slot 2':
        env['NOISEDT_GW_SLOT'] = '2'
    elif case == 'slot empty':
        env['NOISEDT_GW_SLOT'] = ''
    elif case == 'slot word':
        env['NOISEDT_GW_SLOT'] = 'one'
    elif case == 'no job dir env':
        del env['NOISEDT_GW_JOB_DIR']
    elif case == 'meta other index':
        meta['worker_index'] = 4
    elif case == 'meta other slot':
        meta['slot'] = 0
    elif case == 'meta index bool':
        meta['worker_index'] = True
        monkeypatch.setattr(TM, '_json_object', lambda p: dict(meta))
    elif case == 'meta index string':
        meta['worker_index'] = '3'
    if case != 'no meta':
        (job / 'meta.json').write_text(json.dumps(meta))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError):
        TM.packed_slot_record(3 if case != 'meta index bool' else 1)


# ------------------------------------------------------------------ the cap gate

def test_packed_cap_factor():
    """M17, M32: the packed gate judges projection x 1.25 (equal passes), keeps projection_s, names the
    factor and the packed projection."""
    gate = {'prior_wall_s': 100.0, 'projection_s': 800.0, 'cap_s': 1100.0, 'pass': True}
    out = TM.packed_cap(gate, 800.0)
    assert out['pack_projection_factor'] == 1.25 and out['projection_s_packed'] == 1000.0
    assert out['projection_s'] == 800.0 and out['pass'] is True          # 100 + 1000 <= 1100 exactly
    gate = {'prior_wall_s': 100.0, 'projection_s': 800.0, 'cap_s': math.nextafter(1100.0, 0.0), 'pass': True}
    assert TM.packed_cap(gate, 800.0)['pass'] is False
    gate = {'prior_wall_s': 0.0, 'projection_s': 800.0, 'cap_s': 950.0, 'pass': True}   # unpacked would pass
    assert TM.packed_cap(gate, 800.0)['pass'] is False


@pytest.mark.parametrize('packed,ok', [(False, True), (True, False)])
def test_tfm_c_cap_gate_factor(packed, ok):
    """M17, M32 (tools/tfm_c.py): the same, through cap_gate; the unpacked gate has no factor keys."""
    proj = {'projection_s': 800.0}
    g = TC.cap_gate(950.0, 0.0, proj, 'earlier', 'necluster', packed)
    assert g['pass'] is ok and g['projection_s'] == 800.0
    if packed:
        assert g['pack_projection_factor'] == 1.25 and g['projection_s_packed'] == 1000.0
    else:
        assert 'pack_projection_factor' not in g and 'projection_s_packed' not in g
    g = TC.cap_gate(1000.0, 0.0, proj, 'earlier', 'necluster', packed)
    assert g['pass'] is True
    g = TC.cap_gate(math.nextafter(1000.0, 0.0), 0.0, proj, 'earlier', 'necluster', packed)
    assert g['pass'] is (not packed)


# ------------------------------------------------------------------ eigen run (tools/tfm_msre.py)

@pytest.fixture
def fake(tmp_path, monkeypatch):
    return P3A.Fake(tmp_path, monkeypatch)


def test_eigen_run_packed_passes_at_44_with_one_co_tenant(tmp_path, monkeypatch, fake, capsys):
    """M13, M14, M16: a packed eigen run at load 44.0 with one other openmc process runs, with the packed
    rule; the site keys are in its record (slot, packed, openmc_processes_at_start); 12 threads."""
    _slot_env(tmp_path, monkeypatch, index=3, slot=1)
    r = P3A.Run(tmp_path, monkeypatch, fake, load=44.0, comms=('bash', 'openmc', 'python3'), extra=['--packed'])
    assert r.rc == 0 and r.calls['run'] == 1, capsys.readouterr().err
    rec = r.rec
    assert rec['slot'] == 1 and rec['packed'] is True and rec['openmc_processes_at_start'] == 1
    assert rec['site_label'] == 'necluster worker 3' and rec['worker_index'] == 3
    assert rec['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_PACKED_RULE and rec['preflight']['load_max'] == 44.0
    assert rec['preflight']['packed'] is True and rec['preflight']['pass'] is True
    assert fake.scan(r.d) == {}


@pytest.mark.parametrize('load,comms', [(44.01, ('bash',)), (math.nextafter(44.0, math.inf), ('bash',)),
                                        (10.0, ('openmc', 'openmc-run')), (10.0, ('openmc', 'bash', 'a-openmc'))])
def test_eigen_run_packed_is_refused_beyond_the_bound(tmp_path, monkeypatch, fake, capsys, load, comms):
    """M13, M14: load above 44.0 or two other openmc processes: exit 3, a refusal record naming the
    packed rule, no run."""
    _slot_env(tmp_path, monkeypatch)
    r = P3A.Run(tmp_path, monkeypatch, fake, load=load, comms=comms, extra=['--packed'])
    assert r.rc == 3 and r.calls['run'] == 0 and r.rec is None and len(r.refused) == 1
    ref = json.loads(r.refused[0].read_text())
    assert ref['refused'] == 'preflight' and ref['preflight']['pass'] is False
    assert ref['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_PACKED_RULE
    assert ref['slot'] == 1 and ref['packed'] is True
    capsys.readouterr()


@pytest.mark.parametrize('load,comms', [(32.0, ('bash',)), (40.0, ('bash',)), (5.0, ('openmc',))])
def test_eigen_run_default_is_unchanged(tmp_path, monkeypatch, fake, capsys, load, comms):
    """M14, M16: without --packed even a set slot variable changes nothing: 32.0 passes, 40.0 and any openmc
    process are refused, the record has no slot keys and the default rule text."""
    _slot_env(tmp_path, monkeypatch)
    r = P3A.Run(tmp_path, monkeypatch, fake, load=load, comms=comms)
    ok = load <= 32.0 and not comms.count('openmc')
    if ok:
        assert r.rc == 0
        for key in ('slot', 'packed', 'openmc_processes_at_start'):
            assert key not in r.rec
        assert r.rec['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_RULE
        assert 'packed' not in r.rec['preflight'] and 'openmc_processes_max' not in r.rec['preflight']
    else:
        assert r.rc == 3 and r.calls['run'] == 0
        assert json.loads(r.refused[0].read_text())['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_RULE
    capsys.readouterr()


@pytest.mark.parametrize('case', ['no slot env', 'slot 2', 'no job dir', 'no meta', 'meta other index',
                                  'meta other slot', 'tnas', 'omp 6'])
def test_eigen_run_packed_refusals_run_nothing(tmp_path, monkeypatch, fake, capsys, case):
    """M15, M31: --packed without the packed job's slot and meta, or at --site tnas, or at 6 threads: exit
    2 before the preflight and the run, no run and no refusal record."""
    kw: dict = {}
    if case == 'no slot env':
        _slot_env(tmp_path, monkeypatch, env_slot=False)
    elif case == 'slot 2':
        _slot_env(tmp_path, monkeypatch, slot=2)
    elif case == 'no job dir':
        monkeypatch.setenv('NOISEDT_GW_SLOT', '0')
    elif case == 'no meta':
        _slot_env(tmp_path, monkeypatch, meta=False)
    elif case == 'meta other index':
        _slot_env(tmp_path, monkeypatch, index=4)
    elif case == 'meta other slot':
        _slot_env(tmp_path, monkeypatch, slot=0, env_slot=1)
    elif case == 'tnas':
        _slot_env(tmp_path, monkeypatch)
        kw = dict(site='tnas', worker=None, env=None, build='p7b2')
    elif case == 'omp 6':
        _slot_env(tmp_path, monkeypatch)
        kw = dict(omp='6')
    r = P3A.Run(tmp_path, monkeypatch, fake, extra=['--packed'], **kw)
    assert r.rc == 2 and r.calls['run'] == 0 and r.calls['tnas_preflight'] == 0
    assert r.rec is None and r.refused == []
    capsys.readouterr()


def test_eigen_run_packed_cap_gate_multiplies_the_projection(tmp_path, monkeypatch, fake, capsys):
    """M17, M32: a packed eigen run at the cap that its unpacked projection meets exactly is not started
    (exit 3, projection x 1.25 recorded); at cap = projection x 1.25 it runs; the unpacked run at the first
    cap runs."""
    earlier = P2T._rates_dir(tmp_path, rates=(12000.0, 3500.0))
    b = P3A.NEUT_BUDGET
    proj = (b['particles'] * b['inactive'] / 12000.0 + b['particles'] * (b['batches'] - b['inactive']) / 3500.0)
    _slot_env(tmp_path, monkeypatch)
    r = P3A.Run(tmp_path, monkeypatch, fake, name='u', extra=['--cap-s', repr(proj), '--prior-wall-s', '0',
                                                              '--project-from', str(earlier)])
    assert r.rc == 0 and 'pack_projection_factor' not in r.rec['cap_gate']
    r = P3A.Run(tmp_path, monkeypatch, fake, name='p1', extra=['--packed', '--cap-s', repr(proj), '--prior-wall-s',
                                                               '0', '--project-from', str(earlier)])
    assert r.rc == 3 and r.calls['run'] == 0
    g = json.loads(r.refused[0].read_text())['cap_gate']
    assert g['pass'] is False and g['pack_projection_factor'] == 1.25 and g['projection_s'] == proj
    assert g['projection_s_packed'] == proj * 1.25
    cap = proj * 1.25
    r = P3A.Run(tmp_path, monkeypatch, fake, name='p2', extra=['--packed', '--cap-s', repr(cap), '--prior-wall-s',
                                                               '0', '--project-from', str(earlier)])
    assert r.rc == 0 and r.rec['cap_gate']['pass'] is True and r.rec['cap_gate']['projection_s'] == proj
    r = P3A.Run(tmp_path, monkeypatch, fake, name='p3', extra=['--packed', '--cap-s', repr(math.nextafter(cap, 0.0)),
                                                               '--prior-wall-s', '0', '--project-from', str(earlier)])
    assert r.rc == 3
    capsys.readouterr()


# ------------------------------------------------------------------ delayed-columns run

def _dc_run(tmp, monkeypatch, *, extra=(), site=None, load=1.0, comms=('bash',), packed_env=True, blas='12'):
    """``delayed-columns run`` with the cluster poll's inputs stubbed (the real preflight_cluster runs)."""
    fk = P3A.Fake(tmp, monkeypatch)
    env = tmp / 'env.json'
    P7.write_json(env, {'host': P3A.FAKE_HOST})
    site = site or ('--site', 'necluster', '--worker-index', '3', '--env-record', str(env))
    if packed_env:
        _slot_env(tmp, monkeypatch, index=3, slot=0)
    d = P7.dc_run_dir(tmp / 'x')
    calls = {'run': 0}
    monkeypatch.setenv('OMP_NUM_THREADS', '12')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', blas)
    monkeypatch.setattr(TM.C.B, 'binary_provenance', lambda b: P7.bin_rec(P7.NB))
    monkeypatch.setattr(TM.C.P, 'cross_section_library', lambda path, run_dir=None: {
        'path': '/opt/fake/cross_sections.xml', 'resolved': '/opt/fake/cross_sections.xml', 'sha256': P7.XS})
    monkeypatch.setattr(TM, 'runtime_libraries', lambda exe: __import__('copy').deepcopy(P2T.STUB_LIBS))
    monkeypatch.setattr(TM, '_ps_comms', lambda: list(comms))
    monkeypatch.setattr(TM, '_cpu_model', lambda: CPU)
    monkeypatch.setattr(os, 'getloadavg', lambda: (load, 2.0, 2.0))
    monkeypatch.setattr(TM, 'data_files_hash', lambda *a: {'files_sha256': {}})
    monkeypatch.setattr(TM, '_finalize_log', lambda p, label: {'replaced': 0})
    monkeypatch.setattr(TM.B, 'run', lambda *a, **k: calls.__setitem__('run', calls['run'] + 1))
    tree = ['--tree-commit', 'c' * 40, '--tree-archive-sha256', 'a' * 64]
    import msrnoise
    monkeypatch.setattr(msrnoise, '__file__', str(TM.ROOT / 'src' / 'msrnoise' / '__init__.py'))
    rc = TM.main(['delayed-columns', 'run', '--run-dir', str(d), '--openmc-binary', '/opt/fake/openmc/bin/openmc',
                  '--preflight-wait-s', '0', *site, *tree, *extra])
    rec = json.loads((d / TM.DC_RUN_JSON).read_text()) if (d / TM.DC_RUN_JSON).is_file() else None
    return rc, calls, rec, sorted(d.glob('refused-*.json')), fk


def test_delayed_columns_run_packed(tmp_path, monkeypatch, capsys):
    """M13-M15, M17: delayed-columns run takes --packed: runs at load 44.0 beside one openmc process with the
    slot record; refused at 44.01 and with two openmc processes; the cap gate multiplies by 1.25."""
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'a', monkeypatch, extra=['--packed'], load=44.0,
                                         comms=('bash', 'openmc'))
    assert rc == 0 and calls['run'] == 1, capsys.readouterr().err
    assert rec['slot'] == 0 and rec['packed'] is True and rec['openmc_processes_at_start'] == 1
    assert rec['preflight']['rule'] == TM.CLUSTER_PREFLIGHT_PACKED_RULE
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'b', monkeypatch, extra=['--packed'], load=44.01)
    assert rc == 3 and calls['run'] == 0 and len(refused) == 1
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'c', monkeypatch, extra=['--packed'], comms=('openmc', 'openmc'))
    assert rc == 3 and calls['run'] == 0
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'd', monkeypatch, load=33.0)           # default: 32.0
    assert rc == 3 and calls['run'] == 0
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'e', monkeypatch)
    assert rc == 0 and 'slot' not in rec and 'packed' not in rec['preflight']
    proj = P7.cp2_projection()
    sm = P7.smoke_dir(tmp_path)
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'f', monkeypatch, extra=['--packed', '--cap-s', repr(proj),
                                                                            '--prior-wall-s', '0',
                                                                            '--project-from', str(sm)])
    assert rc == 3 and calls['run'] == 0
    g = json.loads(refused[0].read_text())['cap_gate']
    assert g['pass'] is False and g['pack_projection_factor'] == 1.25 and g['projection_s'] == proj
    rc, calls, rec, refused, _ = _dc_run(tmp_path / 'g', monkeypatch, extra=[
        '--packed', '--cap-s', repr(proj * 1.25), '--prior-wall-s', '0', '--project-from', str(sm)])
    assert rc == 0 and rec['cap_gate']['pass'] is True
    capsys.readouterr()


def test_delayed_columns_run_packed_without_its_slot_is_exit_2(tmp_path, monkeypatch, capsys):
    """M15: delayed-columns run --packed without the packed job's slot: exit 2, nothing run."""
    rc, calls, rec, refused, _ = _dc_run(tmp_path, monkeypatch, extra=['--packed'], packed_env=False)
    assert rc == 2 and calls['run'] == 0 and rec is None and refused == []
    capsys.readouterr()


def test_packed_is_refused_at_site_local_and_tnas(tmp_path, monkeypatch):
    """M31: --packed belongs to --site necluster: _dc_site at --site local and _site_record at tnas raise."""
    ns = types.SimpleNamespace(site='local', worker_index=None, env_record=None, site_config_sha256=None,
                               packed=True)
    with pytest.raises(ValueError, match='--packed'):
        TM._dc_site(ns, local_ok=True)
    ns.packed = False
    assert TM._dc_site(ns, local_ok=True)['site'] == 'local'
    ns = types.SimpleNamespace(site='tnas', worker_index=None, env_record=None, site_config_sha256=None,
                               packed=True)
    with pytest.raises(ValueError, match='--packed'):
        TM._site_record(ns)


def _functions(tree: ast.AST) -> dict:
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def _calls(node: ast.AST, name: str) -> list:
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)
            and getattr(n.func, 'attr', getattr(n.func, 'id', None)) == name]


def test_every_cluster_run_path_hands_packed_on() -> None:
    """M14d-g, M17b-c, M17e-g, M31d-f (structural, for the run paths that have no offline run harness:
    time-kernels run, and the replica and fixed-source runs of tools/tfm_c.py). The preflight call of each
    necluster run path passes ``packed=bool(site.get('packed'))``; each packed-gated cap gate of
    tools/tfm_msre.py is ``if site.get('packed'): packed_cap(...)``; the three site layers of tools/tfm_c.py
    pass ``packed`` to ``site_record`` (last argument) and to ``cap_gate``."""
    ms = ast.parse((ROOT / 'tools' / 'tfm_msre.py').read_text())
    funcs = _functions(ms)
    for fn in ('_eigen_run', '_dc_run', '_tk_run'):
        calls = _calls(funcs[fn], 'preflight_cluster')
        assert len(calls) == 1, fn
        kws = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
        assert kws.get('packed') == "bool(site.get('packed'))", (fn, kws)
        gated = [n for n in ast.walk(funcs[fn]) if isinstance(n, ast.If)
                 and ast.unparse(n.test) == "site.get('packed')"
                 and any(_calls(b, 'packed_cap') for b in n.body)]
        assert len(gated) == 1 and not gated[0].orelse, fn
    tc = ast.parse((ROOT / 'tools' / 'tfm_c.py').read_text())
    funcs = _functions(tc)
    calls = _calls(funcs['_site_run'], 'preflight_cluster')
    assert len(calls) == 1
    assert {k.arg: ast.unparse(k.value) for k in calls[0].keywords}.get('packed') == "bool(site.get('packed'))"
    for fn in ('eigen_replica_run', 'ce_fs_site_run', 'eg_run'):
        (rec,) = _calls(funcs[fn], 'site_record')
        assert len(rec.args) == 8 and ast.unparse(rec.args[-1]) == 'packed', fn
        (gate,) = _calls(funcs[fn], 'cap_gate')
        assert len(gate.args) == 6 and ast.unparse(gate.args[-1]) == 'packed', fn
        assert 'packed' in [a.arg for a in funcs[fn].args.args], fn
    gate_fn = funcs['cap_gate']
    gated = [n for n in ast.walk(gate_fn) if isinstance(n, ast.If) and ast.unparse(n.test) == 'packed']
    assert len(gated) == 1


# ------------------------------------------------------------------ tools/tfm_c.py

def _c01_env(tmp_path, name='env.json'):
    return H._env(tmp_path, {'host': platform.node(), 'python_env': {'cpu_class': {'class': 'c01'}}}, name)


def test_tfm_c_site_record_packed(tmp_path, monkeypatch):
    """M15, M31: tfm_c.site_record(packed=True) at necluster adds slot, packed, openmc_processes_at_start;
    the unpacked record has none of them; tnas and tacc refuse packed."""
    MS = TC._ms()
    monkeypatch.setattr(MS, '_ps_comms', lambda: ['openmc', 'bash'])
    env = _c01_env(tmp_path)
    plain = TC.site_record('necluster', 3, str(env), 'a' * 64)
    for key in ('slot', 'packed', 'openmc_processes_at_start'):
        assert key not in plain
    _slot_env(tmp_path, monkeypatch, index=3, slot=1)
    rec = TC.site_record('necluster', 3, str(env), 'a' * 64, None, None, None, True)
    assert rec['slot'] == 1 and rec['packed'] is True and rec['openmc_processes_at_start'] == 1
    assert rec['site_label'] == 'necluster worker 3' and rec['cpu_class']['pass'] is True
    with pytest.raises(ValueError):
        TC.site_record('necluster', 4, str(env), 'a' * 64, None, None, None, True)       # meta names worker 3
    with pytest.raises(ValueError, match='--packed'):
        TC.site_record('tnas', packed=True)
    with pytest.raises(ValueError, match='--packed'):
        TC.site_record(TC.TACC_SITE, None, None, None, 1, packed=True)
    monkeypatch.delenv('NOISEDT_GW_SLOT')
    with pytest.raises(ValueError):
        TC.site_record('necluster', 3, str(env), 'a' * 64, None, None, None, True)


def test_tfm_c_site_kw_and_cli_flag(monkeypatch, capsys):
    """The CLI flag --packed reaches the site call only when set; at --site tnas it is exit 2."""
    base = types.SimpleNamespace(site='necluster', worker_index=3, env_record='e', site_config_sha256=None,
                                 cap_s=None, prior_wall_s=0.0, project_from=None, preflight_wait_s=0.0,
                                 node_index=None, job_preflight=None, job_preflight_sha256=None)
    assert 'packed' not in TC._site_kw(base)
    base.packed = False
    assert 'packed' not in TC._site_kw(base)
    base.packed = True
    assert TC._site_kw(base)['packed'] is True
    unset = types.SimpleNamespace(site=None, worker_index=None, env_record=None, site_config_sha256=None,
                                  cap_s=None, project_from=None, node_index=None, job_preflight=None,
                                  job_preflight_sha256=None, packed=True)
    assert TC._site_args_unset(unset) is False
    unset.packed = False
    assert TC._site_args_unset(unset) is True


def test_tfm_c_cli_packed_at_tnas_is_exit_2(tmp_path, monkeypatch, capsys):
    """M31: eg-control run --site tnas --packed: exit 2, nothing run."""
    d, prior = H._eg_dir(tmp_path)
    monkeypatch.setattr(TC.B, 'run', lambda *a, **k: pytest.fail('ran'))
    monkeypatch.setattr(TC, 'prerun_check', lambda *a: pytest.fail('pre-run check'))
    rc = TC.main(['eg-control', 'run', '--run-dir', str(d), '--openmc-binary', '/fake/bin/openmc', '--site', 'tnas',
                  '--packed', '--preflight-wait-s', '0'])
    assert rc == 2 and not list(d.glob('refused-*.json'))
    capsys.readouterr()


@pytest.fixture
def packed_site(tmp_path, monkeypatch):
    """The host-dependent steps of tools/tfm_c.py's necluster site layer stubbed, with a preflight stub
    that records its ``packed`` argument."""
    MS = TC._ms()
    flags = types.SimpleNamespace(preflight=True, calls=[])
    monkeypatch.setattr(TC, 'prerun_check', lambda rd, b, e: (flags.calls.append('prerun') or
                                                               ({'path': b, 'resolved': b}, {'pass': True})))
    monkeypatch.setattr(MS, 'runtime_libraries', lambda p: {'ok': True})

    def pf(wait, packed=False):
        flags.calls.append(('preflight', packed))
        return {'pass': flags.preflight, 'site': 'stub', 'packed_seen': packed}
    monkeypatch.setattr(MS, 'preflight_cluster', pf)
    monkeypatch.setattr(MS, 'preflight', lambda w: pytest.fail('tnas preflight'))
    monkeypatch.setattr(MS, '_ps_comms', lambda: ['bash'])
    return flags


def test_tfm_c_eg_run_packed_preflight_and_cap(tmp_path, monkeypatch, packed_site):
    """M14, M17, M32: eg_run at necluster with packed=True passes packed=True to the preflight and refuses
    on projection x 1.25; unpacked passes packed=False and the same cap runs the gate unchanged."""
    d, prior = H._eg_dir(tmp_path)
    env = _c01_env(tmp_path)
    _slot_env(tmp_path, monkeypatch, index=3, slot=0)
    monkeypatch.setattr(TC.B, 'run', lambda *a, **k: pytest.fail('ran'))
    packed_site.preflight = False
    base = ['eg-control', 'run', '--run-dir', str(d), '--openmc-binary', '/fake/bin/openmc', '--site', 'necluster',
            '--worker-index', '3', '--env-record', str(env), '--preflight-wait-s', '0']
    # eg projection 1000 / 100 = 10 s; x 1.25 = 12.5 s
    cap = ['--cap-s', '12.0', '--prior-wall-s', '0', '--project-from', str(prior)]
    assert TC.main(base + cap) == 3
    assert packed_site.calls[-1] == ('preflight', False)
    ref = next(d.glob('refused-*.json'))
    assert json.loads(ref.read_text())['refused'] == 'preflight'
    ref.unlink()
    assert TC.main(base + ['--packed', *cap]) == 3
    rec = json.loads(next(d.glob('refused-*.json')).read_text())
    assert rec['refused'] == 'cap gate' and rec['cap_gate']['pass'] is False
    assert rec['cap_gate']['pack_projection_factor'] == 1.25 and rec['slot'] == 0 and rec['packed'] is True
    for p in d.glob('refused-*.json'):
        p.unlink()
    assert TC.main(base + ['--packed', '--cap-s', '12.5', '--prior-wall-s', '0', '--project-from', str(prior)]) == 3
    assert packed_site.calls[-1] == ('preflight', True)
    rec = json.loads(next(d.glob('refused-*.json')).read_text())
    assert rec['refused'] == 'preflight' and rec['preflight']['packed_seen'] is True
    assert rec['cap_gate']['pass'] is True and rec['openmc_processes_at_start'] == 0
