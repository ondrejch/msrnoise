"""TASK-20261027-03 P6c: the 1-D MSRE model with E1's plant return against the
published MSRE frequency responses (``scripts/msre_feedback_plant.py``,
``configs/feedback/msre_plant.yaml``). The P5c comparison
(``scripts/msre_feedback_compare.py``, unchanged and pinned by the void
configs) keeps its own tests in ``tests/test_msre_feedback_compare.py``;
this module imports that module's helpers only.

References are built here from the card and from the plant file (P6a's
values and its PI-5 chain), never from the script's outputs:

* the plan: the 80 ids of the card at M = 4096 (p2 on G2, s7 nodes=1, the
  plant variant per series);
* the plant file as transcribed (lump order, refusals, STOP-C2), the s6
  hot-leg shift, the s8 source rate in the plant equations only, H_T(0)
  equal to the PI-5 values, V8's sums, imaginary part, range and DC
  balance (stub plants for the refusals);
* chunk blocks and the chunk-set check, the host-label rule, refusals of
  ``run`` and ``summary``;
* R8's rules on synthetic readings (distance, floors, strictness, 'moves'
  against every r_T, 'not formed', unambiguous views, P5c at N4096, T_pk),
  R7 of s6-s8 against p1;
* 64-cell kernel units in process against a feedback.kernel build made
  here; a 64-cell smoke (p1, p2 at 1 MW, M and M/2) with V5 over the p2
  pairs, V1 (the plant pin), V7 (the H_T key), V8 (also with no kernel
  unit) and V9 judged; chunk mode with host-independent manifests;
* the P6c run-2 records of record (``feedback/2026-11-14/p6c-run2-M4096``
  and ``p6c-summary2-M4096``; skipped when absent, probed at test time):
  identity bound to the scripts under test, V1-V4 and V6-V9 re-judged from
  the units, R8 re-formed from the stored readings, V5's model items, and
  ``summary`` reproducing the stored one. Since TASK-20261124-03 P2 the
  plant script is bound as the compare script is: the records' sha256 is
  PLANT_PIN_RECORD, and this tree's differs only in summary_p6c and the
  docstring (the P2 tests are in ``tests/test_ocr01_s45_feedback.py``).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file
from test_msre_feedback_compare import (  # noqa: F401  (helpers only, no test)
    ALPHA_PER_K, CFG, CFG_DIR, DIG_DIR, NPZ_KER, NPZ_SYS, PERIOD_SET, ROOT, THREAD_VARS,
    TRANSIT_S, _MARKER, _cfg, _clean_env, _compare, _curves, _env_guard, _git_head, _runs_dir,
    _runs_root, _sha, _yaml)

import functools  # noqa: E402

PLANT_SCRIPT = ROOT / 'scripts' / 'msre_feedback_plant.py'
COMPARE_SCRIPT = ROOT / 'scripts' / 'msre_feedback_compare.py'
COMPARE_PIN = 'd128636a2d79794701ffdbde7e88a958f302e98af1e99d12cc3a64226d27fbd5'   # void configs
#: the compare script the P6c records and the RC/RD records ran on (before the 2026-11-14
#: tree_identity fix, strip=False; GROK-20261114-04, REV-c66b185-04)
COMPARE_PIN_RECORD = 'e704347063863ac4c5a7903d68f8ae3e77fd727675e839c929375ba55ad82aa9'
#: the plant script the P6c run-2 records and the P5 at-power records ran on (blob 2b01a065,
#: before TASK-20261124-03 P2: V1/V7 need the driver's endf_h5 block, and the summary reports
#: the compare module, REV-afb3199-01, -02); the later change is in summary_p6c only
PLANT_PIN_RECORD = 'a40e28220a386158e1733983a652c3d805721691c1d9bf27637b9ccb5bb9afcd'
#: the lines the P2 change removed from the record's plant script
PLANT_P2_REMOVED = [
    '-per class. R0 and R6 are not rerun.',
    "-        for f, st in (h.get('endf_h5') or {}).items():",
    "-        miss = [k for k in ('host_label', 'environment', 'commit') if not h.get(k)]"]


def plant_change_since_record(old_text: str, new_text: str) -> tuple[list, list]:
    """The removed lines of the plant script from the record's blob to
    this tree's, and the new-file line numbers (1-based) of every added
    line that lies neither in the module docstring nor in summary_p6c."""
    import ast
    import difflib
    tree = ast.parse(new_text)
    doc = tree.body[0]
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'summary_p6c')
    spans = [(doc.lineno, doc.end_lineno), (fn.lineno, fn.end_lineno)]
    ol, nl = old_text.splitlines(), new_text.splitlines()
    removed, outside = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ol, nl, autojunk=False).get_opcodes():
        if tag == 'equal':
            continue
        removed += ['-' + ln for ln in ol[i1:i2]]
        outside += [j + 1 for j in range(j1, j2)
                    if not any(a <= j + 1 <= b for a, b in spans)]
    return removed, outside


def _load_plant_script():
    name = 'msre_feedback_plant_p6c_under_test'
    spec = importlib.util.spec_from_file_location(name, PLANT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses resolve the module by name
    spec.loader.exec_module(mod)
    return mod


PL = _load_plant_script()
MC = PL.mfc                            # the P5c module the plant script runs on


def _main(argv) -> int:
    with _env_guard():
        return PL.main([str(a) for a in argv])


def _main_p5c(argv) -> int:
    with _env_guard():
        return MC.main([str(a) for a in argv])


def test_plant_script_runs_on_the_pinned_compare_module():
    """The plant script imports scripts/msre_feedback_compare.py of this
    tree, whose sha256 is the void configs' pin (unchanged by P6c)."""
    assert Path(MC.__file__).resolve() == COMPARE_SCRIPT.resolve()
    assert _sha(COMPARE_SCRIPT) == COMPARE_PIN
    assert PL.UsageError is MC.UsageError and PL.DRIVER_NAME == 'scripts/msre_feedback_plant.py'


PLANT = CFG_DIR / 'msre_plant.yaml'
P6C_DATE = Path('feedback') / '2026-11-14'
F5_SHA = '0b418d853c3b48d6b6037618154c5fb403fed59cf4d5202737fa17f932237163'   # card F-5
WC_MODEL = 3.6e+5                                  # the model's Wc (OQ-19)
WC_SOURCE = 0.2424/1.366*1.8e+6                    # PI-5: hA(fuel, total)/n_2 x 1.8e+6
PI5_H_T0 = {'model': 0.956627771158, 'source': 0.951251105786}      # 12 digits (P6a)
PI5_BALANCE = {'model': 15614.0023831, 'source': 15571.0962836}     # W/K per K
PRIMARY_S, SECONDARY_S = 16.73, 21.48                               # E1 Table I
R8_PH = ('closer than every return fraction', 'farther than every return fraction',
         'within the range of the return fractions')
P6C_NPZ_PLANT = {'H_T', 'H_T0', 'V8_primary_sum_s', 'V8_secondary_sum_s', 'V8_primary_sum_rel',
                 'V8_secondary_sum_rel', 'V8_imag_H_T0', 'V8_balance_rel',
                 'V8_primary_rate_W_per_K', 'V8_pass'}
P6C_MANIFEST = {'record', 'schema', 'run_id', 'unit', 'case_sha256', 'pins', 'commit', 'tree',
                'tree_dirty', 'script_sha256', 'smoke', 'mesh_M', 'npz_keys', 'criteria',
                'record_body_in', 'status'}


def _txt(x) -> str:
    return format(float(x), '.10g').replace('.', 'p')


def _plant_yaml() -> dict:
    return yaml.safe_load(PLANT.read_text(encoding='utf-8'))


def _plant_fields() -> dict:
    """The 16 D12 fields as transcribed (``si``; lump 1 first)."""
    f = _plant_yaml()['fields']
    return {k: (tuple(float(x) for x in v['si']) if isinstance(v['si'], list) else float(v['si']))
            for k, v in f.items()}


def _dc_chain(f: dict, Wc: float) -> dict:
    """H_T(0) of the plant by the DC chain printed with PI-5 in the plant
    file (q, a, rho, k, gR, sigma, theta, F1, F2), and the heat removed per
    unit core-outlet deviation Wc (1 - H_T(0))."""
    h11, h12 = f['hx_primary_hA_W_per_K']
    h21, h22 = f['hx_secondary_hA_W_per_K']
    hr1, hr2 = f['rad_coolant_hA_W_per_K']
    W2 = f['secondary_capacity_rate_W_per_K']
    hair, wair = f['rad_air_hA_W_per_K'], f['air_capacity_rate_W_per_K']
    q = 1.0/(1.0 + 2.0*wair/hair)
    a = hair*(1.0 - q)
    rho = (hr1 + hr2)/(hr1 + hr2 + a)
    k = W2/(W2 + hr1*(1.0 - rho))
    gR = ((W2 - hr2) + hr2*rho)*k/W2
    sigma = (h21 + gR*h22)/(W2 + h21 - gR*(W2 - h22))
    theta = (h11 + h12)/((h11 + h12) + (h21 + h22)*(1.0 - sigma))
    F1 = Wc/(Wc + h11*(1.0 - theta))
    H0 = ((Wc - h12)*F1 + h12*theta*F1)/Wc
    return dict(q=q, a=a, rho=rho, k=k, gR=gR, sigma=sigma, theta=theta, F1=F1, H_T0=H0,
                removed=Wc*(1.0 - H0))


def _within_12_digits(x: float, printed: float) -> bool:
    """x agrees with a value printed to 12 significant digits within one
    unit of its last digit (a correctly rounded print is within half)."""
    return abs(x - printed) <= 10.0**(math.floor(math.log10(abs(printed))) - 11)


def _rel(a, b) -> float:
    return abs(a - b)/abs(b)


@functools.lru_cache(maxsize=None)
def _plant_lc() -> dict:
    return PL.load_plant(PLANT)


def _period_powers() -> list:
    """P5c's period set: the config's powers and every E2 Fig. 12 point."""
    fig12 = {float(p['power']) for ps in _yaml('e2_fig12.yaml')['panels'][0]['point_sets']
             for p in ps['points']}
    return sorted(set(PERIOD_SET) | fig12)


def _expected_p6c_ids(M=4096) -> set:
    """The P6c matrix of the card, built here: per fuel and mesh (M, M/2)
    sys, v6, p1 at 1, 5, 8 MW, p2 (235U) at the period set of P5c's plan;
    at M s6 (mix0, mix5), s7, s8 at 1, 5, 8 MW."""
    pset = _period_powers()
    ids = set()
    for fuel in ('235U', '233U'):
        for n in (M, M//2):
            ids |= {f'sys__{fuel}__N{n}', f'v6__{fuel}__N{n}'}
            ids |= {f'p1__{fuel}__P{_txt(P)}__N{n}' for P in (1, 5, 8)}
            if fuel == '235U':
                ids |= {f'p2__{fuel}__P{_txt(P)}__N{n}' for P in pset}
        for P in (1, 5, 8):
            ids |= {f's6__{fuel}__P{_txt(P)}__{v}__N{M}' for v in ('mix0', 'mix5')}
            ids |= {f's7__{fuel}__P{_txt(P)}__N{M}', f's8__{fuel}__P{_txt(P)}__N{M}'}
    return ids


def _plan_plant(M=4096):
    cfgs = {f: _cfg(f) for f in ('235U', '233U')}
    return PL.plan_plant(cfgs, {f: _curves(f) for f in cfgs}, M)


# --- the plan ---------------------------------------------------------------
def test_p6c_plan_ids_series_and_units():
    """80 units at M = 4096 (card "about 80"): ids built here from the card;
    p2 on G2 only (MC23), s7 nodes=1 only, the plant variant per series, r_T
    unused, the core model P5c's (no literal M_f, primary channels, the
    absorption mode)."""
    units = _plan_plant()
    ids = [u.run_id for u in units]
    assert len(ids) == len(set(ids)) == 80
    assert set(ids) == _expected_p6c_ids()
    count = {}
    for u in units:
        count[u.series] = count.get(u.series, 0) + 1
    assert count == dict(sys=4, v6=4, p1=12, p2=36, s6=12, s7=6, s8=6)
    variant = dict(p1='primary', p2='primary', s7='primary', s8='wc_source')
    for u in units:
        assert u.grid == ('G2' if u.series == 'p2' else 'G1'), u.run_id
        assert u.nodes == (1 if u.series == 's7' else 'cells'), u.run_id
        assert u.r_T is None and u.literal_mf is False and u.D_cm is None
        assert u.channels == 'primary' and u.mode == 'absorption'
        assert u.kind == ({'sys': 'sys', 'v6': 'v6'}.get(u.series, 'ker'))
        if u.series in ('sys', 'v6'):
            assert u.plant is None
        elif u.series == 's6':
            assert u.plant == u.run_id.split('__')[3] and u.plant in ('mix0', 'mix5')
        else:
            assert u.plant == variant[u.series], u.run_id
        assert u.n == int(u.run_id.rsplit('__N', 1)[1])
        assert u.mesh_role == ('M' if u.n == 4096 else 'M/2')
        if u.kind == 'ker':
            assert u.run_id.split('__')[2] == 'P' + _txt(u.power_MW)
            assert u.power_MW in (_period_powers() if u.series == 'p2' else (1.0, 5.0, 8.0))
    assert {u.run_id for u in _plan_plant(64)} == _expected_p6c_ids(64)


# --- the plant file -----------------------------------------------------------
def test_p6c_plant_loads_as_transcribed():
    """The plant is the file's ``si`` values (never ``also_printed``, pairs
    in order; MC5), its sha256 pinned, the PI-4 references and the PI-5
    source rate read."""
    lc = _plant_lc()
    f = _plant_fields()
    assert lc['sha256'] == _sha(PLANT) and lc['path'] == 'configs/feedback/msre_plant.yaml'
    assert lc['fields'] == f
    p = lc['plants']['primary']
    assert type(p) is PL.feedback.PlantReturn
    for k, v in f.items():
        assert getattr(p, k) == v, k
    # the values P6a transcribed (spot checks against the printed numbers)
    assert p.hot_leg_delay_s == 3.77 and p.mixing_s == 2.0 and p.cold_leg_delay_s == 8.67
    assert p.hx_primary_hA_W_per_K == (0.2424/2*1.8e+6,)*2
    assert p.hx_secondary_hA_W_per_K == (0.1296/2*1.8e+6,)*2
    assert p.hx_metal_capacity_J_per_K == pytest.approx(0.0738*1.8e+6, rel=1e-15)
    assert p.hx_primary_residence_s == (1.145, 1.145)
    assert p.hx_secondary_residence_s == (1.005, 1.005)
    assert p.rad_coolant_residence_s == (3.26, 3.26)
    assert (p.secondary_hot_delay_s, p.secondary_cold_delay_s) == (4.71, 8.24)
    assert lc['references'] == dict(primary_s=PRIMARY_S, secondary_s=SECONDARY_S)
    assert lc['wc_source_W_per_K'] == _plant_yaml()['pi5']['primary_capacity_rate_source_W_per_K']
    assert _rel(lc['wc_source_W_per_K'], WC_SOURCE) <= 1e-15
    assert set(lc['plants']) == {'primary', 'mix0', 'mix5', 'wc_source'}
    assert set(lc['status'].values()) <= {'printed', 'derived'}


def test_p6c_plant_pairs_keep_the_lump_order(tmp_path):
    """A per-lump pair is (lump 1, lump 2) as in the file (the shipped pairs
    are equal, so an asymmetric copy shows the order; MC5)."""
    def edit(d):
        d['fields']['hx_primary_residence_s']['si'] = [1.0, 1.29]
        d['fields']['hx_secondary_hA_W_per_K']['si'] = [1.0e+5, 1.3328e+5]
    lc = PL.load_plant(_plant_copy(tmp_path, edit))
    for v in ('primary', 'mix0', 'mix5', 'wc_source'):
        p = lc['plants'][v]
        assert p.hx_primary_residence_s == (1.0, 1.29), v
        assert p.hx_secondary_hA_W_per_K == (1.0e+5, 1.3328e+5), v
        assert p.hx_primary_hA_W_per_K == (218160.0, 218160.0), v


def test_p6c_s6_variants_shift_the_hot_leg():
    """s6 (E1 Fig. 15): mixing pot 0 s and 5 s, the hot-leg delay changed
    by the same amount the other way (MC1, MC2), so the primary transit
    stays 16.73 s; every other field as transcribed."""
    pl = _plant_lc()['plants']
    f = _plant_fields()
    for v, tau_m, d1 in (('mix0', 0.0, 5.77), ('mix5', 5.0, 0.77)):
        p = pl[v]
        assert type(p) is PL.feedback.PlantReturn
        assert p.mixing_s == tau_m
        assert p.hot_leg_delay_s == pytest.approx(d1, rel=1e-14)
        assert _rel(p.residence_sum_s, PRIMARY_S) <= 1e-14
        for k, val in f.items():
            if k not in ('mixing_s', 'hot_leg_delay_s'):
                assert getattr(p, k) == val, (v, k)
    assert _rel(pl['primary'].residence_sum_s, PRIMARY_S) <= 1e-15


def test_p6c_dc_values_are_the_pi5_values():
    """H_T(0) of the transcribed plant (V8's value) equals the PI-5 chain
    computed here and the 12 printed digits of P6a: 0.956627771158 at the
    model's Wc, 0.951251105786 for s8 (the source's primary rate)."""
    f = _plant_fields()
    pi5 = _plant_yaml()['pi5']
    mine = {'model': _dc_chain(f, WC_MODEL), 'source': _dc_chain(f, WC_SOURCE)}
    assert pi5['digits'].startswith('12 significant')
    for name in ('q', 'rho', 'k', 'gR', 'sigma', 'theta'):
        assert _within_12_digits(mine['model'][name], pi5[name]), name
    for w in ('model', 'source'):
        assert _within_12_digits(mine[w]['H_T0'], PI5_H_T0[w])
        assert _within_12_digits(mine[w]['removed'], PI5_BALANCE[w])     # 0.49 unit (source)
    refs = _plant_lc()['references']
    pl = _plant_lc()['plants']
    for v in ('primary', 'mix0', 'mix5'):
        r = PL.v8_values(pl[v], WC_MODEL, refs)
        assert abs(r['H_T0'] - mine['model']['H_T0']) <= 1e-14
        assert r['H_T0'].imag == 0.0 and r['primary_rate_W_per_K'] == WC_MODEL
    r = PL.v8_values(pl['wc_source'], WC_MODEL, refs)
    assert abs(r['H_T0'] - mine['source']['H_T0']) <= 1e-14
    assert r['primary_rate_W_per_K'] == _plant_lc()['wc_source_W_per_K']
    assert abs(mine['model']['H_T0'] - mine['source']['H_T0']) > 5e-3


def test_p6c_s8_takes_the_source_rate_in_the_plant_only():
    """s8: the plant equations with the source's primary rate whatever Wc
    the kernel passes (MC4); the D12 fields unchanged."""
    pl = _plant_lc()['plants']
    p8, p = pl['wc_source'], pl['primary']
    assert isinstance(p8, PL.feedback.PlantReturn)
    for k in _plant_fields():
        assert getattr(p8, k) == getattr(p, k), k
    for w in (0.0, 1e-3, 0.05, 0.3754, 2.0):
        for wc in (WC_MODEL, 1.0e+5):
            assert p8.transfer(w, wc) == p.transfer(w, _plant_lc()['wc_source_W_per_K'])
    assert abs(p8.transfer(0.0, WC_MODEL) - p.transfer(0.0, WC_MODEL)) > 5e-3


def test_p6c_v8_passes_on_the_shipped_plant_and_its_values():
    """V8 on every variant: residence sums 16.73 s and 21.48 s (the
    secondary with d3 and d4, MC13), |Im H_T(0)| <= 1e-12, 0 <= H_T(0) < 1,
    and the DC balance with hA_air (1 - q) (MC14): lhs Wc (1 - H_T(0)) is
    the PI-5 removal, rhs equal to it within 1e-12."""
    f = _plant_fields()
    lc = _plant_lc()
    sec = sum(f['hx_secondary_residence_s']) + f['secondary_hot_delay_s'] + \
        sum(f['rad_coolant_residence_s']) + f['secondary_cold_delay_s']
    assert _rel(sec, SECONDARY_S) <= 1e-15
    for v, p in lc['plants'].items():
        assert PL.plant_secondary_sum(p) == pytest.approx(sec, rel=1e-15)
        r = PL.v8_values(p, WC_MODEL, lc['references'])
        assert r['passed'] and all(r['checks'].values()), (v, r['checks'])
        assert r['secondary_sum_s'] == pytest.approx(SECONDARY_S, rel=1e-14)
        assert r['primary_sum_s'] == pytest.approx(PRIMARY_S, rel=1e-14)
        wc = _plant_lc()['wc_source_W_per_K'] if v == 'wc_source' else WC_MODEL
        mine = _dc_chain(f, wc)
        assert _rel(r['balance_lhs'].real, mine['removed']) <= 1e-12
        assert _rel(r['balance_rhs'].real, mine['removed']) <= 1e-12
        assert r['balance_rel'] <= 1e-13          # probe 7.6e-15
        assert abs(r['balance_rhs'].imag) <= 1e-12*mine['removed']


class _StubPlant:
    """A duck-typed plant for V8's judging: H_T(0) and ThR set by hand."""

    def __init__(self, H, *, d3=4.71, f=None):
        f = dict(_plant_fields() if f is None else f)
        self.H = complex(H)
        for k, v in f.items():
            setattr(self, k, v)
        self.secondary_hot_delay_s = d3
        hair, wair = f['rad_air_hA_W_per_K'], f['air_capacity_rate_W_per_K']
        self.q = 1.0/(1.0 + 2.0*wair/hair)
        t11, t12 = f['hx_primary_residence_s']
        self.residence_sum_s = f['mixing_s'] + f['hot_leg_delay_s'] + t11 + t12 + \
            f['cold_leg_delay_s']

    def response(self, w, Wc):
        assert w == 0.0
        # ThR chosen so that the DC balance holds exactly for this H
        ThR = Wc*(1.0 - self.H)/(self.rad_air_hA_W_per_K*(1.0 - self.q))
        return dict(H_T=self.H, ThR=ThR)


@pytest.mark.parametrize('H,ok', [(0.0, True), (0.5, True), (float(np.nextafter(1.0, 0.0)), True),
                                  (1.0, False), (1.0 + 1e-9, False), (-1e-3, False),
                                  (complex(0.95, 0.5e-12), True), (complex(0.95, 2e-12), False),
                                  (complex(0.95, -2e-12), False)])
def test_p6c_v8_judges_the_range_and_the_imaginary_part(H, ok):
    """0 <= H_T(0) < 1 (H_T(0) = 1 refused, MC15) and |Im H_T(0)| <= 1e-12,
    on stub plants whose DC balance holds by construction."""
    r = PL.v8_values(_StubPlant(H), WC_MODEL, _plant_lc()['references'])
    assert r['checks']['primary_sum'] and r['checks']['secondary_sum']
    assert (r['checks']['range'] and r['checks']['imag']) is ok
    assert r['passed'] is ok


def test_p6c_v8_judges_the_sums_and_the_balance():
    refs = _plant_lc()['references']
    r = PL.v8_values(_StubPlant(0.95, d3=4.71 + 1e-6), WC_MODEL, refs)       # 21.480001 s
    assert not r['checks']['secondary_sum'] and not r['passed']
    r = PL.v8_values(_StubPlant(0.95, d3=4.71 + 1e-8), WC_MODEL, refs)       # 4.7e-10 relative
    assert r['checks']['secondary_sum']
    f = _plant_fields()
    f['cold_leg_delay_s'] = 8.67 + 1e-6
    assert not PL.v8_values(_StubPlant(0.95, f=f), WC_MODEL, refs)['checks']['primary_sum']

    class Off(_StubPlant):
        def response(self, w, Wc):
            d = super().response(w, Wc)
            d['ThR'] = d['ThR']*(1.0 + 1e-11)
            return d
    r = PL.v8_values(Off(0.95), WC_MODEL, refs)
    assert not r['checks']['balance'] and 5e-12 < r['balance_rel'] < 2e-11


def _plant_copy(tmp_path, edit) -> Path:
    d = _plant_yaml()
    edit(d)
    p = tmp_path / 'plant.yaml'
    p.write_text(yaml.safe_dump(d, sort_keys=False), encoding='utf-8')
    return p


PLANT_REFUSALS = {
    'stop_c2': lambda d: d['pi4']['primary'].__setitem__('mixing_pot_inside_reference', False),
    'null_field': lambda d: d['fields']['mixing_s'].__setitem__('status', None),
    'missing_field': lambda d: d['fields'].pop('cold_leg_delay_s'),
    'unknown_field': lambda d: d['fields'].__setitem__('extra_s', dict(status='printed', si=1.0)),
    'format': lambda d: d.__setitem__('format', 'msrnoise-msre-plant/2'),
    'pair_length': lambda d: d['fields']['hx_primary_residence_s'].__setitem__('si', [1.145]),
    'negative': lambda d: d['fields']['hot_leg_delay_s'].__setitem__('si', -1.0),
    'no_pi5': lambda d: d.pop('pi5'),
}


@pytest.mark.parametrize('case', sorted(PLANT_REFUSALS))
def test_p6c_plant_refusals(case, tmp_path):
    p = _plant_copy(tmp_path, PLANT_REFUSALS[case])
    with pytest.raises(PL.UsageError) as e:
        PL.load_plant(p)
    if case == 'stop_c2':
        assert 'STOP-C2' in str(e.value)
    PL.load_plant(_plant_copy(tmp_path, lambda d: None))        # an unedited copy loads


# --- chunks --------------------------------------------------------------------
def test_p6c_chunk_block_partitions_the_plan():
    """Contiguous blocks covering every unit once, the first n mod N one
    longer (MC18); 80 units in 3 chunks: 27, 27, 26."""
    for n in range(1, 90):
        for N in range(1, n + 1):
            blocks = [PL.chunk_block(n, i, N) for i in range(N)]
            assert [j for b in blocks for j in b] == list(range(n)), (n, N)
            sizes = [len(b) for b in blocks]
            assert sizes == [n//N + (1 if i < n % N else 0) for i in range(N)], (n, N)
    assert [len(PL.chunk_block(80, i, 3)) for i in range(3)] == [27, 27, 26]
    assert PL.parse_chunk('2/3', 80) == (2, 3)
    for bad in ('3/3', '-1/3', '1/0', '0/81', 'a/b', '1', '', None, '1/3 '):
        with pytest.raises(PL.UsageError):
            PL.parse_chunk(bad, 80)


# --- R8 rules (synthetic readings with known answers) ---------------------------------
def test_p6c_r8_floors():
    """0.015 decade (gain bands, dip ratio, T_pk), 2 deg (phase bands), 0.01
    decade in omega (omega_pk, dip frequency; MC7)."""
    assert PL._r8_floor('r2_omega_pk') == (0.01, False)
    assert PL._r8_floor('r3_dip_frequency') == (0.01, False)
    assert PL._r8_floor('r1_phase_band') == (2.0, True)
    for cls in ('r1_gain_band', 'r3_dip_ratio', 'r4_T_pk'):
        assert PL._r8_floor(cls) == (0.015, False)
    assert set(PL.R8_CLASSES) == {'r1_gain_band', 'r1_phase_band', 'r2_omega_pk',
                                  'r3_dip_frequency', 'r3_dip_ratio', 'r4_T_pk'}
    assert tuple(PL.R8_PHRASES) == R8_PH


def _v(d, c=False):
    return dict(d=d, consistent=c)


RT3 = {0.0: _v(0.10), 0.5: _v(-0.05), 1.0: _v(0.30)}     # distances 0.10, 0.05, 0.30


@pytest.mark.parametrize('plant_d,phrase', [
    (0.02, R8_PH[0]),        # 0.02 < 0.05 - 0.015
    (-0.03, R8_PH[0]),       # by distance (|-0.03|)
    (-0.04, R8_PH[2]),       # 0.04 > 0.035: within (floor kept, MC6)
    (0.0, R8_PH[0]),
    (-0.20, R8_PH[2]),       # signed -0.20 would be below every value (MC8)
    (0.20, R8_PH[2]),        # 0.20 > 0.05 + 0.015 but < 0.30 + 0.015 (MC9)
    (0.31, R8_PH[2]),        # 0.31 < 0.315: within (MC6)
    (-0.32, R8_PH[1]),
    (0.32, R8_PH[1]),
])
def test_p6c_r8_phrase_by_distance_and_floor(plant_d, phrase):
    row = PL.r8_item('r1_gain_band', 'k@B1', _v(plant_d), RT3, 0.015, phase=False)
    assert row['phrase'] == phrase
    assert row['distance']['plant'] == abs(plant_d)
    assert row['distance']['r_T'] == {'0': 0.10, '0.5': 0.05, '1': 0.30}


def test_p6c_r8_strict_margins_at_exact_doubles():
    """'By more than the floor': equal to the smallest minus the floor (or
    the largest plus it) is within."""
    rt = {0.0: _v(0.5), 0.5: _v(0.25), 1.0: _v(0.75)}
    assert PL.r8_item('x', 'k', _v(0.125), rt, 0.125, phase=False)['phrase'] == R8_PH[2]
    assert PL.r8_item('x', 'k', _v(0.0625), rt, 0.125, phase=False)['phrase'] == R8_PH[0]
    assert PL.r8_item('x', 'k', _v(0.875), rt, 0.125, phase=False)['phrase'] == R8_PH[2]
    assert PL.r8_item('x', 'k', _v(1.0), rt, 0.125, phase=False)['phrase'] == R8_PH[1]


def test_p6c_r8_moves_needs_every_return_fraction():
    """'moves': the plant's signed value differs from EVERY r_T value by more
    than the floor (MC21); phase differences wrapped to (-180, 180]."""
    r = PL.r8_item('g', 'k', _v(0.11), RT3, 0.015, phase=False)      # 0.01 from r_T = 0
    assert r['moves'] is False
    assert r['plant_minus_r_T'] == pytest.approx({'0': 0.01, '0.5': 0.16, '1': -0.19}, abs=1e-15)
    assert PL.r8_item('g', 'k', _v(0.2), RT3, 0.015, phase=False)['moves'] is True
    ph = {0.0: _v(-179.0), 0.5: _v(170.0), 1.0: _v(10.0)}
    r = PL.r8_item('p', 'k', _v(179.5), ph, 2.0, phase=True)
    assert r['plant_minus_r_T']['0'] == pytest.approx(-1.5, abs=1e-12)
    assert r['moves'] is False                                        # 1.5 deg after the wrap
    r = PL.r8_item('p', 'k', _v(175.0), ph, 2.0, phase=True)
    assert r['plant_minus_r_T']['0'] == pytest.approx(-6.0, abs=1e-12) and r['moves'] is True


@pytest.mark.parametrize('miss', ['plant', 0.0, 0.5, 1.0])
def test_p6c_r8_not_formed_without_all_four_values(miss):
    rt = dict(RT3)
    plant = _v(0.02)
    if miss == 'plant':
        plant = None
    else:
        rt[miss] = None
    r = PL.r8_item('g', 'k', plant, rt, 0.015, phase=False)
    assert r['phrase'] == 'not formed' and 'moves' not in r
    assert r['reason'].startswith('unavailable: ')
    assert ('plant' if miss == 'plant' else f'r_T = {miss:g}') in r['reason']


def _band(d, n=3, c=False):
    return dict(n=n, log10_g_med=d, dphi_med=d, g_med=10.0**d, consistent=c)


def _g1(d_gain, d_phase, *, pk=0.02, dipf=0.03, dipR=0.04, amb_shift=0.0, r3_status='ok',
        n_b4=3):
    """A minimal G1 reading: one gain and one phase curve with bands B1-B4
    (B4 of the gain curve empty when n_b4 = 0), an R2 and an R3 entry;
    the with_ambiguous view shifted by amb_shift."""
    def bands(d, q):
        out = {}
        for view, s in (('unambiguous', 0.0), ('with_ambiguous', amb_shift)):
            out[view] = {}
            for i, b in enumerate(('B1', 'B2', 'B3', 'B4')):
                empty = b == 'B4' and q == 'gain' and n_b4 == 0
                out[view][b] = dict(n=0) if empty else _band(d + i*0.001 + s)
        return out
    r2 = {v: dict(status='ok', log10_factor=pk + s, consistent=False)
          for v, s in (('unambiguous', 0.0), ('with_ambiguous', amb_shift))}
    r3 = {}
    for v, s in (('unambiguous', 0.0), ('with_ambiguous', amb_shift)):
        x = dict(status=r3_status, omega_factor=10.0**(dipf + s), omega_consistent=True)
        if r3_status == 'ok':
            x.update(log10_R_factor=dipR + s, R_consistent=False)
        r3[v] = x
    return dict(r1=[dict(key='fig/gain/c', quantity='gain', bands=bands(d_gain, 'gain')),
                    dict(key='fig/phase/c', quantity='phase', bands=bands(d_phase, 'phase'))],
                r2={'fig/gain/c': r2}, r3={'fig/gain/c': r3})


def _g2(tpk, td, power, amb_shift=0.0):
    rows = []
    for v, s in (('unambiguous', 0.0), ('with_ambiguous', amb_shift)):
        rows.append(dict(variant=v, key='fig09/period/theory', power_MW=power, status='ok',
                         T_pk=dict(status='ok', log10_factor=tpk + s, consistent=True),
                         T_d=dict(status='ok', log10_factor=td + s, consistent=False)))
    return dict(comparisons=rows, model={})


def test_p6c_r8_values_read_the_unambiguous_view_of_each_class():
    """_r8_values: unambiguous view only (MC10); the dip frequency whenever
    R3 has its omega factor, the dip ratio only with status ok (MC22); T_pk,
    never T_d (MC24); an empty band is unavailable."""
    v = PL._r8_values(_g1(0.1, 5.0, amb_shift=0.5, n_b4=0))
    assert v[('r1_gain_band', 'fig/gain/c@B1')] == dict(d=0.1, consistent=False)
    assert v[('r1_gain_band', 'fig/gain/c@B4')] is None
    assert v[('r1_phase_band', 'fig/phase/c@B3')] == dict(d=5.0 + 0.002, consistent=False)
    assert v[('r2_omega_pk', 'fig/gain/c')] == dict(d=0.02, consistent=False)
    assert v[('r3_dip_frequency', 'fig/gain/c')]['d'] == pytest.approx(0.03, abs=1e-15)
    assert v[('r3_dip_ratio', 'fig/gain/c')] == dict(d=0.04, consistent=False)
    w = PL._r8_values(_g1(0.1, 5.0, r3_status='unavailable'))
    assert w[('r3_dip_frequency', 'fig/gain/c')]['d'] == pytest.approx(0.03, abs=1e-15)
    assert w[('r3_dip_ratio', 'fig/gain/c')] is None
    t = PL._r8_values(_g2(0.07, 0.3, 8.0, amb_shift=0.5))
    assert t == {('r4_T_pk', 'fig09/period/theory@P8.0'): dict(d=0.07, consistent=True)}
    assert PL._r8_values(None) == {}


def _num_text_rt(rt) -> str:
    return '__rT' + _txt(rt)


def test_p6c_r8_readings_pair_the_plant_with_p5c_at_4096():
    """r8_readings: p1 beside P5c's m1 at r_T 0, 0.5, 1 and N4096 (never
    N2048, MC11; never the with_ambiguous view, MC10), p2 beside m2; the
    phrases and counts as derived here."""
    M = 4096
    readings = {f'p1__235U__P8__N{M}': _g1(0.02, 1.0),
                'p1__235U__P8__N2048': _g1(9.0, 90.0),
                f'p2__235U__P0p02__N{M}': _g2(0.01, 0.9, 0.02)}
    p5 = {}
    for rt, dg, dph in ((0.0, 0.10, 10.0), (0.5, -0.05, -6.0), (1.0, 0.30, 4.0)):
        t = _num_text_rt(rt)
        p5[f'm1__235U__P8{t}__N4096'] = _g1(dg, dph, pk=0.2, dipf=0.2, dipR=0.2, amb_shift=-5.0)
        p5[f'm1__235U__P8{t}__N2048'] = _g1(0.021, 1.0)        # a decoy at the other mesh
        p5[f'm2__235U__P0p02{t}__N4096'] = _g2(0.5 + rt, 0.0, 0.02, amb_shift=-5.0)
        p5[f'm2__235U__P0p02{t}__N2048'] = _g2(0.011, 0.9, 0.02)
    out = PL.r8_readings(readings, dict(readings=p5), M, ['235U'])
    rows = {(r['where'], r['kind'], r['key']): r for r in out['rows']}
    g = rows[('235U@P8', 'r1_gain_band', 'fig/gain/c@B1')]
    assert g['plant_run'] == 'p1__235U__P8__N4096'
    assert g['p5c_runs'] == {'0': 'm1__235U__P8__rT0__N4096', '0.5': 'm1__235U__P8__rT0p5__N4096',
                             '1': 'm1__235U__P8__rT1__N4096'}
    assert {k: v['d'] for k, v in g['r_T'].items()} == {'0': 0.10, '0.5': -0.05, '1': 0.30}
    assert g['phrase'] == R8_PH[0] and g['moves'] is True
    ph = rows[('235U@P8', 'r1_phase_band', 'fig/phase/c@B1')]
    assert ph['phrase'] == R8_PH[0] and ph['floor'] == 2.0        # 1 < 4 - 2
    ph3 = rows[('235U@P8', 'r1_phase_band', 'fig/phase/c@B3')]
    assert ph3['plant']['d'] == pytest.approx(1.002, abs=1e-12)
    pk = rows[('235U@P8', 'r2_omega_pk', 'fig/gain/c')]
    assert pk['phrase'] == R8_PH[0] and pk['floor'] == 0.01        # 0.02 < 0.2 - 0.01
    assert rows[('235U@P8', 'r3_dip_ratio', 'fig/gain/c')]['phrase'] == R8_PH[0]
    assert rows[('235U@P8', 'r3_dip_frequency', 'fig/gain/c')]['phrase'] == R8_PH[0]
    tp = rows[('235U@P0p02', 'r4_T_pk', 'fig09/period/theory@P0.02')]
    assert tp['plant_run'] == 'p2__235U__P0p02__N4096'
    assert tp['p5c_runs']['0.5'] == 'm2__235U__P0p02__rT0p5__N4096'
    assert {k: v['d'] for k, v in tp['r_T'].items()} == {'0': 0.5, '0.5': 1.0, '1': 1.5}
    assert tp['plant']['d'] == 0.01 and tp['phrase'] == R8_PH[0]
    assert not any(r['plant_run'].endswith('N2048') for r in out['rows'])
    c = out['counts']
    assert c['r1_gain_band']['n_formed'] == 4 and c['r1_gain_band']['phrases'][R8_PH[0]] == 4
    assert c['r4_T_pk']['n_formed'] == 1 and c['r4_T_pk']['n_moves'] == 1
    assert c['r1_gain_band']['consistent_over_formed'] == {'plant': 0, 'r_T=0': 0, 'r_T=0.5': 0,
                                                           'r_T=1': 0}
    assert c['r4_T_pk']['consistent_over_formed']['plant'] == 1
    assert out['floors'] == dict(gain=0.015, phase=2.0, omega=0.01)


def test_p6c_r7_takes_the_p1_plant_run_as_primary():
    """R7 of s6-s8 against p1 at mesh M, same fuel and power (MC20); never a
    P5c r_T = 0.5 run nor the M/2 run."""
    def unit(series, P, role='M'):
        return dict(meta=dict(unit=dict(series=series, mesh_role=role, fuel='235U', power_MW=P)))

    def rd(om_pk, g):
        return dict(r1=[dict(key='c/gain', quantity='gain',
                             bands=dict(unambiguous=dict(B1=dict(n=2, g_med=g, dphi_med=0.0),
                                                         B2=dict(n=0), B3=dict(n=0),
                                                         B4=dict(n=0))))],
                    model=dict(peak=dict(status='peak', omega=om_pk),
                               dip=dict(status='dip', omega=0.25, R=0.5)))
    runs = {'p1__235U__P8__N4096': unit('p1', 8.0), 'p1__235U__P8__N2048': unit('p1', 8.0, 'M/2'),
            'm1__235U__P8__rT0p5__N4096': unit('m1', 8.0),
            's6__235U__P8__mix0__N4096': unit('s6', 8.0), 's7__235U__P8__N4096': unit('s7', 8.0),
            's8__235U__P8__N4096': unit('s8', 8.0), 's8__235U__P5__N4096': unit('s8', 5.0)}
    readings = {'p1__235U__P8__N4096': rd(0.1, 2.0), 'p1__235U__P8__N2048': rd(0.3, 4.0),
                'm1__235U__P8__rT0p5__N4096': rd(0.5, 8.0),
                's6__235U__P8__mix0__N4096': rd(0.2, 3.0), 's7__235U__P8__N4096': rd(0.2, 3.0),
                's8__235U__P8__N4096': rd(0.2, 3.0), 's8__235U__P5__N4096': rd(0.2, 3.0)}
    out = PL.sensitivities_plant(runs, readings, 4096)
    assert set(out) == {'s6__235U__P8__mix0__N4096', 's7__235U__P8__N4096', 's8__235U__P8__N4096',
                        's8__235U__P5__N4096'}
    for rid in ('s6__235U__P8__mix0__N4096', 's7__235U__P8__N4096', 's8__235U__P8__N4096'):
        assert out[rid]['primary'] == 'p1__235U__P8__N4096'
        assert out[rid]['model']['omega_pk']['factor'] == pytest.approx(2.0, rel=1e-15)
        assert out[rid]['bands']['c/gain@B1']['factor'] == pytest.approx(1.5, rel=1e-15)
    assert out['s8__235U__P5__N4096']['status'] == 'unavailable'


# --- run: refusals ------------------------------------------------------------
def test_p6c_run_and_summary_refusals(tmp_path, monkeypatch):
    base = _runs_dir(tmp_path)
    bad = _plant_copy(tmp_path, PLANT_REFUSALS['stop_c2'])
    for k in ('NOISEDT_GW_PROCS', 'NOISEDT_GW_THREADS', 'NOISEDT_GW_WORKER_LABEL',
              'NOISEDT_GW_TREE'):
        monkeypatch.delenv(k, raising=False)
    cases = [
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--plant', PLANT, '--mesh',
         '2048', '--config', CFG['235U'], '--only', 'p1__235U__P8__N1024'],   # M = 4096 only
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--plant', bad, '--cells',
         '64'],                                                         # STOP-C2
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--plant',
         tmp_path / 'absent.yaml', '--cells', '64'],
        ['run', '--output-dir', base / 'a', '--host-label', 'node7.example.org', '--plant',
         PLANT, '--cells', '64'],
        ['run', '--output-dir', base / 'a', '--host-label', 'owl', '--plant', PLANT, '--cells',
         '64', '--only', 'm1__*'],                                      # no P5c id
        ['run', '--output-dir', base / 'a', '--chunk', '0/3', '--plant', PLANT, '--jobs', '2',
         '--cells', '64'],
        ['run', '--output-dir', base / 'a', '--chunk', '0/3', '--plant', PLANT, '--host-label',
         'owl', '--cells', '64'],
        ['run', '--output-dir', base / 'a', '--chunk', '0/3', '--plant', PLANT, '--only', 'p1*',
         '--cells', '64'],
        ['run', '--output-dir', base / 'a', '--chunk', '0/3', '--plant', PLANT, '--cells',
         '64'],                                                         # no NOISEDT_GW_*
    ]
    for argv in cases:
        assert _main(argv) == 2, argv
    for argv in (['run', '--output-dir', base / 'a', '--host-label', 'owl', '--cells', '64'],
                 ['summary', '--runs', base, '--output-dir', base / 's']):
        with pytest.raises(SystemExit) as e:                            # --plant, --p5c-summary
            _main(argv)
        assert e.value.code == 2
    assert not (base / 'a').exists()
    monkeypatch.setenv('NOISEDT_GW_PROCS', '1')
    monkeypatch.setenv('NOISEDT_GW_THREADS', '1')
    monkeypatch.setenv('NOISEDT_GW_WORKER_LABEL', 'necluster worker 3')
    monkeypatch.setenv('NOISEDT_GW_TREE', str(ROOT))
    assert _main(['run', '--output-dir', base / 'a', '--chunk', '0/81', '--plant', PLANT,
                  '--cells', '64']) == 2                                # N > 80 units
    for k, v in (('NOISEDT_GW_THREADS', '2'), ('NOISEDT_GW_WORKER_LABEL', 'node7.example.org')):
        monkeypatch.setenv(k, v)
        assert _main(['run', '--output-dir', base / 'a', '--chunk', '0/80', '--plant', PLANT,
                      '--cells', '64']) == 2, k
        monkeypatch.setenv(k, {'NOISEDT_GW_THREADS': '1'}.get(k, 'necluster worker 3'))
    assert not (base / 'a').exists()


def test_p6c_host_label_rule_of_the_driver_records(monkeypatch):
    """V7's host-label rule (OM4): owl, a worker by index or P5c's checked
    free text; never the host name, a dotted name, an address or a path
    (the host name pinned to 'box7' here, so the test is host-independent)."""
    monkeypatch.setattr(MC.platform, 'node', lambda: 'box7')
    for ok in ('owl', 'necluster worker 0', 'necluster worker 11', 'a quiet workstation'):
        assert PL._label_ok(ok) is True, ok
    for bad in ('node7.example.org', '10.0.0.2', '/home/x', 'user@box', '', None,
                'on box7 today', 'two\nlines'):
        assert PL._label_ok(bad) is False, bad


def test_p6c_chunk_set_failures():
    """V7's chunk-record check (OM2): indices 0..N-1 each once, one N, every
    unit_count the planned count, no mixing with batch drivers."""
    def h(chunk, n=80):
        return dict(chunk=chunk, unit_count=n)
    assert PL._chunk_set_failures([h('0/3'), h('1/3'), h('2/3')], 80) == []
    assert PL._chunk_set_failures([dict(chunk=None, unit_count=58)], 80) == []    # batch run
    bad = {'unit_count': [h('0/3'), h('1/3', 79), h('2/3')],
           'index_twice': [h('0/3'), h('1/3'), h('1/3')],
           'index_missing': [h('0/3'), h('2/3')],
           'two_N': [h('0/3'), h('1/3'), h('2/4')],
           'not_iN': [h('0/3'), h('1/3'), h('two')],
           'mixed': [h('0/3'), h('1/3'), h('2/3'), dict(chunk=None, unit_count=80)]}
    for name, hs in bad.items():
        probs = PL._chunk_set_failures(hs, 80)
        assert probs, name
    assert any('unit_count' in p for p in PL._chunk_set_failures(bad['unit_count'], 80))


# --- in-process kernel units at 64 cells against a build made here -----------
K6_OMEGA = (2.0e-3, 0.09, 0.3, 2.0)


class _OwnRatePlant(PL.feedback.PlantReturn):
    """s8 built here: the plant equations at the source's primary rate."""

    def response(self, omega_rad_s, Wc_W_per_K):
        return super().response(omega_rad_s, WC_SOURCE)


def _own_plant(variant):
    f = _plant_fields()
    if variant == 'mix0':
        f.update(mixing_s=0.0, hot_leg_delay_s=3.77 + 2.0)
    elif variant == 'mix5':
        f.update(mixing_s=5.0, hot_leg_delay_s=3.77 + 2.0 - 5.0)
    return (_OwnRatePlant if variant == 'wc_source' else PL.feedback.PlantReturn)(**f)


@pytest.fixture(scope='module')
def p6c_kernels(tmp_path_factory):
    """p1, s6 (mix0, mix5), s7 and s8 of 235U at 8 MW on 64 cells (in
    process, four frequencies) through ``run --plant``."""
    base = tmp_path_factory.mktemp('p6c_kernels') / '00runs'
    base.mkdir()
    out = base / 'k'

    def few(u, curves, e3):
        w = np.array(K6_OMEGA)
        return w, np.zeros(w.size, dtype=bool)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MC, 'unit_grid', few)
        code = _main(['run', '--config', CFG['235U'], '--plant', PLANT, '--cells', '64',
                      '--only', '[ps][1678]__235U__P8__*N64', '--output-dir', out,
                      '--host-label', 'test author p6c'])
    return dict(out=out, code=code)


def test_p6c_kernel_units_equal_an_own_build(p6c_kernels):
    """Each kernel unit's power equals feedback.kernel on the same critical
    64-cell system with the thermal model built here: P5c's core (M_f =
    3.6e+5 W/K x 8.46 s, MC3: s8 leaves the core alone), r_T 0 with the
    plant variant built here (s6 hot-leg shift, s8 source rate in the plant
    only, MC1, MC2, MC4), nodes 'cells' (s7: 1). H_T on the grid and V8."""
    assert p6c_kernels['code'] == 0
    out = p6c_kernels['out']
    ids = sorted(x.name for x in out.iterdir() if x.is_dir())
    assert ids == ['p1__235U__P8__N64', 's6__235U__P8__mix0__N64', 's6__235U__P8__mix5__N64',
                   's7__235U__P8__N64', 's8__235U__P8__N64']
    built = MC.build_flowing(_cfg('235U')['cfg'], 64)
    system, dm = built['system'], built['derived']
    assert dm['salt_heat_capacity_J_per_K'] == pytest.approx(WC_MODEL*TRANSIT_S, rel=1e-15)
    a_s, a_g = ALPHA_PER_K['235U']
    omega = np.array(K6_OMEGA)
    variant = {'p1': 'primary', 's6': None, 's7': 'primary', 's8': 'wc_source'}
    for rid in ids:
        series = rid.split('__')[0]
        v = rid.split('__')[3] if series == 's6' else variant[series]
        with np.load(out / rid / 'result.npz', allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        assert set(arr) == NPZ_KER | P6C_NPZ_PLANT, rid
        th = PL.feedback.ThermalModel(
            power_W=8.0e+6, salt_heat_capacity_J_per_K=WC_MODEL*TRANSIT_S,
            graphite_heat_capacity_J_per_K=dm['graphite_heat_capacity_J_per_K'],
            conductance_W_per_K=dm['conductance_W_per_K'],
            salt_power_fraction=dm['salt_power_fraction'], loop_return_fraction_T=0.0,
            nodes=(1 if series == 's7' else 'cells'), plant=_own_plant(v))
        fb = PL.feedback.FeedbackModel(th, PL.feedback.ProductionChannels(a_s, a_g))
        r = PL.feedback.kernel(system, fb, [MC.absorption_input()], [MC.detector()], omega)
        np.testing.assert_array_equal(arr['omega'], omega)
        ref = r['power'][:, 0]
        assert np.max(np.abs(arr['power'] - ref)/np.abs(ref)) <= 1e-12, rid
        Wc = float(r['record']['derived']['Wc_W_per_K'])
        assert Wc == pytest.approx(WC_MODEL, rel=1e-14)
        H = np.array([_own_plant(v).transfer(float(w), Wc) for w in omega])
        assert np.max(np.abs(arr['H_T'] - H)/np.abs(H)) <= 1e-13, rid
        wc_p = WC_SOURCE if v == 'wc_source' else Wc
        assert float(arr['V8_primary_rate_W_per_K']) == pytest.approx(wc_p, rel=1e-15)
        h0 = _dc_chain(_plant_fields(), wc_p)['H_T0']
        assert abs(complex(arr['H_T0']) - h0) <= 1e-14 and bool(arr['V8_pass'])
        assert float(arr['V8_secondary_sum_s']) == pytest.approx(SECONDARY_S, rel=1e-14)
    # the s8 kernel differs from p1's beyond roundoff (the source rate is used)
    with np.load(out / 'p1__235U__P8__N64' / 'result.npz') as a, \
            np.load(out / 's8__235U__P8__N64' / 'result.npz') as b:
        assert np.max(np.abs(a['power'] - b['power'])/np.abs(a['power'])) > 1e-3


def test_p6c_kernel_records_carry_the_plant(p6c_kernels):
    out = p6c_kernels['out']
    drv = [json.loads(p.read_text()) for p in out.glob('driver-*.json')]
    assert len(drv) == 1
    d = drv[0]
    assert d['record'] == 'p6c-batch-driver' and d['schema'] == 'msrnoise.feedback.msre_compare.p6c'
    assert d['plant'] == dict(path='configs/feedback/msre_plant.yaml', sha256=_sha(PLANT))
    assert d['unit_count'] == 58 and d['chunk'] is None and d['exit_code'] == 0   # 235U only
    assert d['driver'] == 'scripts/msre_feedback_plant.py'
    assert d['script_sha256'] == _sha(PLANT_SCRIPT) and d['compare_script_sha256'] == COMPARE_PIN
    by = {e['run_id']: e for e in d['runs']}
    for rid, e in by.items():
        rec = e['record']
        v = rec['plant']['variant']
        assert v == {'p1': 'primary', 's7': 'primary', 's8': 'wc_source'}.get(
            rid.split('__')[0], rid.split('__')[3])
        assert rec['plant']['V8']['passed'] is True
        kp = rec['plant']['kernel_plant_record']
        assert kp is not None
        # the plant's primary rate beside the core's Wc (REV-9048428-01)
        assert kp['Wc_W_per_K'] == pytest.approx(WC_SOURCE if v == 'wc_source' else WC_MODEL,
                                                 rel=1e-14)
        assert kp['core_Wc_W_per_K'] == pytest.approx(WC_MODEL, rel=1e-14)
        assert rec['derived']['salt_heat_capacity_J_per_K'] == pytest.approx(
            WC_MODEL*TRANSIT_S, rel=1e-15)


# --- 64-cell smoke of the P6c path: run, summary (V5 pairs, V8, V9, R8) ------------
@pytest.fixture(scope='module')
def p6c_smoke(tmp_path_factory):
    """p1 and p2 of 235U at 1 MW, meshes 64 and 32 (full grids) through
    ``run --plant``; summaries against a stand-in P5c summary (V9 fails) and
    against the same stand-in with the expected sha256 patched (V9 passes)."""
    base = tmp_path_factory.mktemp('p6c_smoke') / '00runs'
    base.mkdir()
    runs = base / 'run'
    code_r = _main(['run', '--config', CFG['235U'], '--plant', PLANT, '--cells', '64', '--only',
                    'p?__235U__P1__N*', '--output-dir', runs, '--host-label', 'test author p6c'])
    p5 = base / 'p5c'
    p5.mkdir()
    (p5 / 'summary.json').write_text(json.dumps(dict(readings={})), encoding='utf-8')
    code_bad = _main(['summary', '--runs', runs, '--output-dir', base / 's_bad',
                      '--p5c-summary', p5])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PL, 'P5C_SUMMARY_SHA256', _sha(p5 / 'summary.json'))
        code_ok = _main(['summary', '--runs', runs, '--output-dir', base / 's_ok',
                         '--p5c-summary', p5])
    try:
        code_nop5 = _main(['summary', '--runs', runs, '--output-dir', base / 's_nop5'])
    except SystemExit as exc:                     # --p5c-summary is required (argparse)
        code_nop5 = exc.code
    return dict(base=base, runs=runs, p5=p5, code_r=code_r, code_bad=code_bad, code_ok=code_ok,
                code_nop5=code_nop5,
                bad=json.loads((base / 's_bad' / 'summary.json').read_text()),
                ok=json.loads((base / 's_ok' / 'summary.json').read_text()))


def test_p6c_smoke_run_records(p6c_smoke):
    """Four units; manifests hold the identity only (no ENDF h5 pin, no
    record body, no time: MC19); the driver holds the bodies and the h5."""
    assert p6c_smoke['code_r'] == 0
    runs = p6c_smoke['runs']
    ids = sorted(x.name for x in runs.iterdir() if x.is_dir())
    assert ids == ['p1__235U__P1__N32', 'p1__235U__P1__N64', 'p2__235U__P1__N32',
                   'p2__235U__P1__N64']
    for rid in ids:
        m = json.loads((runs / rid / 'manifest.json').read_text())
        assert set(m) == P6C_MANIFEST, rid
        assert m['schema'] == 'msrnoise.feedback.msre_compare.p6c' and m['record'] == 'p6c-run'
        assert set(m['pins']) == {'config', 'config_sha256', 'digitized', 'pdf_sha256', 'plant'}
        assert m['pins']['plant'] == dict(path='configs/feedback/msre_plant.yaml',
                                          sha256=_sha(PLANT))
        text = json.dumps(m)
        for word in ('endf_h5', 'h5', 'utc', 'wall', 'host', 'record_body"'):
            assert word not in text.replace('record_body_in', ''), (rid, word)
        assert m['unit']['plant'] == 'primary' and m['unit']['r_T'] is None
        assert m['unit']['grid'] == ('G2' if rid.startswith('p2') else 'G1')
        assert m['commit'] == _git_head() and m['script_sha256'] == _sha(PLANT_SCRIPT)
        assert m['criteria']['V8_sum_rtol'] == 1e-9 and m['criteria']['V8_imag_tol'] == 1e-12
        assert m['criteria']['V8_balance_rtol'] == 1e-12
        with np.load(runs / rid / 'result.npz') as z:
            if rid.startswith('p2'):
                w = z['omega']
                assert w.size == 201 and w[0] == pytest.approx(1e-4, rel=1e-15)
                assert w[-1] == pytest.approx(0.15, rel=1e-15)
                np.testing.assert_allclose(np.diff(np.log10(w)), math.log10(1500)/200,
                                           rtol=1e-9)
            else:
                assert int(z['is_base'].sum()) == 401
    d = [json.loads(p.read_text()) for p in runs.glob('driver-*.json')]
    assert len(d) == 1 and set(d[0]['endf_h5']) == {'235U'}
    assert d[0]['host_label'] == 'test author p6c'
    assert {e['run_id'] for e in d[0]['runs']} == set(ids)


def test_p6c_smoke_summary_v5_includes_the_p2_pairs(p6c_smoke):
    """V5 over the p1 AND p2 (M, M/2) pairs (MC16)."""
    for s in (p6c_smoke['bad'], p6c_smoke['ok']):
        v5 = s['checks']['V5']
        assert v5['n_pairs'] == 2
        assert sorted(p['pair'][0] for p in v5['pairs']) == ['p1', 'p2']
        p2 = [p for p in v5['pairs'] if p['pair'][0] == 'p2'][0]
        assert p2['runs'] == {'M': 'p2__235U__P1__N64', 'M/2': 'p2__235U__P1__N32'}
        assert p2['n_judged'] >= 1


def test_p6c_smoke_summary_v9_and_r8(p6c_smoke):
    """V9: a P5c summary that is not F-5's refuses R8 and fails (exit 1;
    MC12); with the sha256 matching, R8 is formed (here 'not formed' rows:
    the stand-in has no readings). Without --p5c-summary: exit 2."""
    bad, ok = p6c_smoke['bad'], p6c_smoke['ok']
    assert PL.P5C_SUMMARY_SHA256 == F5_SHA
    assert p6c_smoke['code_bad'] == 1 and p6c_smoke['code_nop5'] == 2
    assert bad['checks']['V9']['passed'] is False and bad['passed'] is False
    assert bad['checks']['V9']['sha256'] == _sha(p6c_smoke['p5'] / 'summary.json')
    assert bad['checks']['V9']['expected'] == F5_SHA
    assert bad['r8']['status'] == 'not formed'
    assert ok['checks']['V9']['passed'] is True
    assert ok['r8']['rows'] and all(r['phrase'] == 'not formed' for r in ok['r8']['rows'])
    assert {r['plant_run'] for r in ok['r8']['rows']} == {'p1__235U__P1__N64',
                                                         'p2__235U__P1__N64'}
    assert p6c_smoke['code_ok'] == 1 and not ok['checks']['V7']['passed']      # a partial set


def test_p6c_smoke_summary_v8_and_identity(p6c_smoke):
    s = p6c_smoke['ok']
    c = s['checks']
    assert s['schema'] == 'msrnoise.feedback.msre_compare.p6c' and s['smoke'] is True
    assert s['of_record'] is False and s['mesh_M'] == 64
    assert c['V1']['passed'] and c['V4']['passed'] and c['V8']['passed']
    assert c['V8']['n_runs'] == 4
    h = c['V8']['H_T0_by_plant']
    assert list(h) == ['primary'] and len(h['primary']) == 1
    z = json.loads(h['primary'][0])
    assert abs(complex(z['re'], z['im']) - _dc_chain(_plant_fields(), WC_MODEL)['H_T0']) <= 1e-14
    assert c['V8']['references'] == dict(primary_s=PRIMARY_S, secondary_s=SECONDARY_S)
    assert c['V8']['worst']['balance_rel'] <= 1e-13
    planned = {u for u in _expected_p6c_ids(64) if '__235U__' in u}    # the driver's config
    assert len(planned) == 58
    assert set(c['V7']['missing_run_ids']) == planned - {
        'p1__235U__P1__N64', 'p1__235U__P1__N32', 'p2__235U__P1__N64', 'p2__235U__P1__N32'}
    assert c['V7']['n_planned'] == 58 and c['V7']['unplanned_run_ids'] == []
    assert set(s['by_plant']) == {'235U@P1', 'r4'}
    assert s['plant'] == dict(path='configs/feedback/msre_plant.yaml', sha256=_sha(PLANT),
                              wc_source_W_per_K=_plant_lc()['wc_source_W_per_K'])


def test_p6c_summary_refuses_p5c_records(p6c_smoke, tmp_path):
    """The plant script's summary reads P6c records only: a P5c record
    (here the zero-power static unit of the P5c script) alone or mixed
    with P6c records exits 2 and writes nothing."""
    base = _runs_dir(tmp_path)
    p5 = base / 'p5c-r6'
    assert _main_p5c(['run', '--config', CFG['235U'], '--cells', '64', '--only', 'r6__235U__N64',
                      '--output-dir', p5, '--host-label', 'test author']) == 0
    assert _main(['summary', '--runs', p6c_smoke['runs'], p5, '--output-dir', base / 'mix',
                  '--p5c-summary', p6c_smoke['p5']]) == 2
    assert _main(['summary', '--runs', p5, '--output-dir', base / 'p5',
                  '--p5c-summary', p6c_smoke['p5']]) == 2
    assert not any((base / n).exists() for n in ('mix', 'p5'))


def _copy_runs(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _summary_of(runs, p5, out) -> tuple[int, dict]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PL, 'P5C_SUMMARY_SHA256', _sha(p5 / 'summary.json'))
        code = _main(['summary', '--runs', *runs, '--output-dir', out, '--p5c-summary', p5])
    return code, json.loads((out / 'summary.json').read_text())


def test_p6c_summary_v1_compares_the_plant_pin(p6c_smoke, tmp_path):
    """V1 fails, naming 'plant', when one manifest's plant sha256 differs
    from the tracked plant file's (OM1)."""
    base = _runs_dir(tmp_path)
    runs = _copy_runs(p6c_smoke['runs'], base / 'run')
    mf = runs / 'p1__235U__P1__N64' / 'manifest.json'
    m = json.loads(mf.read_text())
    m['pins']['plant']['sha256'] = '0'*64
    mf.write_text(json.dumps(m))
    code, s = _summary_of([runs], p6c_smoke['p5'], base / 's')
    v1 = s['checks']['V1']
    assert code == 1 and v1['passed'] is False
    assert v1['failures'] == [dict(run_id='p1__235U__P1__N64', mismatched=['plant'])]
    assert p6c_smoke['ok']['checks']['V1']['passed'] is True


def test_p6c_summary_v7_needs_the_h_t_array(p6c_smoke, tmp_path):
    """V7 lists a kernel unit whose npz lacks H_T (OM6)."""
    base = _runs_dir(tmp_path)
    runs = _copy_runs(p6c_smoke['runs'], base / 'run')
    npz = runs / 'p2__235U__P1__N32' / 'result.npz'
    with np.load(npz) as z:
        arr = {k: z[k] for k in z.files if k != 'H_T'}
    np.savez(npz, **arr)
    code, s = _summary_of([runs], p6c_smoke['p5'], base / 's')
    rows = [f for f in s['checks']['V7']['failures'] if f.get('run_id') == 'p2__235U__P1__N32']
    assert code == 1 and rows and 'H_T' in rows[0]['missing']
    others = [f for f in p6c_smoke['ok']['checks']['V7']['failures'] if f.get('run_id')]
    assert others == []


def test_p6c_summary_v8_fails_without_a_kernel_unit(tmp_path, monkeypatch):
    """V8 is not passed vacuously: a run set with no kernel unit (here the
    first chunk of the plan, sys__235U__N64) fails V8 (OM5)."""
    monkeypatch.setenv('NOISEDT_GW_PROCS', '1')
    monkeypatch.setenv('NOISEDT_GW_THREADS', '1')
    monkeypatch.setenv('NOISEDT_GW_WORKER_LABEL', 'necluster worker 4')
    monkeypatch.setenv('NOISEDT_GW_TREE', str(ROOT))
    base = _runs_dir(tmp_path)
    out = base / 'chunk0'
    assert _main(['run', '--plant', PLANT, '--cells', '64', '--chunk', '0/80',
                  '--output-dir', out]) == 0
    p5 = base / 'p5c'
    p5.mkdir()
    (p5 / 'summary.json').write_text(json.dumps(dict(readings={})), encoding='utf-8')
    code, s = _summary_of([out], p5, base / 's')
    v8 = s['checks']['V8']
    assert code == 1 and v8['n_runs'] == 0 and v8['passed'] is False
    assert s['checks']['V2']['passed'] and s['checks']['V3']['passed']


# --- chunk mode: a chunk driver, and manifests independent of the host -----------
def test_p6c_chunk_mode_and_host_independent_manifests(tmp_path, monkeypatch):
    """--chunk 0/80 runs the first planned unit (sys__235U__N64) and writes
    chunk-driver.json with the chunk, the planned count and the worker
    label; two chunk runs with different ENDF h5 statuses give byte-equal
    manifests (the owl overlap compares them; MC19)."""
    monkeypatch.setenv('NOISEDT_GW_PROCS', '1')
    monkeypatch.setenv('NOISEDT_GW_THREADS', '1')
    monkeypatch.setenv('NOISEDT_GW_TREE', str(ROOT))
    outs = []
    for i, (label, status) in enumerate((('necluster worker 4', 'match'), ('owl', 'absent'))):
        monkeypatch.setenv('NOISEDT_GW_WORKER_LABEL', label)
        fake = dict(path='/opt/x.h5', status=status, expected_sha256='0'*64)
        monkeypatch.setattr(MC, '_h5_status', lambda cfg, fake=fake: dict(fake))
        out = tmp_path / f'chunk{i}'
        assert _main(['run', '--plant', PLANT, '--cells', '64', '--chunk', '0/80',
                      '--output-dir', out]) == 0
        outs.append(out)
    for out, label, status in zip(outs, ('necluster worker 4', 'owl'), ('match', 'absent')):
        assert sorted(x.name for x in out.iterdir()) == ['chunk-driver.json', 'sys__235U__N64']
        d = json.loads((out / 'chunk-driver.json').read_text())
        assert d['record'] == 'p6c-chunk-driver' and d['chunk'] == '0/80'
        assert d['unit_count'] == 80 and d['units'] == ['sys__235U__N64']
        assert d['host_label'] == label and d['procs'] == 1 and d['threads'] == 1
        assert {f: h['status'] for f, h in d['endf_h5'].items()} == {'235U': status,
                                                                    '233U': status}
    a, b = ((o / 'sys__235U__N64' / 'manifest.json').read_bytes() for o in outs)
    assert a == b
    with np.load(outs[0] / 'sys__235U__N64' / 'result.npz') as z0, \
            np.load(outs[1] / 'sys__235U__N64' / 'result.npz') as z1:
        assert set(z0.files) == NPZ_SYS
        for k in z0.files:
            assert np.array_equal(z0[k], z1[k]), k


# =============================================================================
# P6c records of record (gitignored 00runs/; skipped when absent; the probe
# runs at test time)
# =============================================================================
@pytest.fixture(scope='module')
def p6c_record():
    root = _runs_root()
    run = None if root is None else root / P6C_DATE / 'p6c-run2-M4096'
    summ = None if root is None else root / P6C_DATE / 'p6c-summary2-M4096' / 'summary.json'
    if root is None or not readable_dir(run) or not readable_file(summ) \
            or not readable_file(root / _MARKER):
        pytest.skip('P6c run-2 records of record absent (gitignored 00runs/)')
    return dict(root=root, run=run, summary=summ, p5c=root / _MARKER)


@functools.lru_cache(maxsize=None)
def _p6c_stored(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _p6c_unit(rec, rid):
    d = rec['run'] / rid
    with np.load(d / 'result.npz', allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files}
    return arr, json.loads((d / 'manifest.json').read_text())


def _record_commit(rec) -> str:
    commits = _p6c_stored(str(rec['summary']))['commits']
    assert len(commits) == 1
    return commits[0]


def _record_drivers(rec) -> list:
    """The driver records of the run: chunk records (``chunk-records/``,
    gateway manifests holding the chunk driver) or batch drivers."""
    out = [json.loads(p.read_text())['driver']
           for p in sorted((rec['run'] / 'chunk-records').glob('*.json'))] \
        if readable_dir(rec['run'] / 'chunk-records') else []
    return out + [json.loads(p.read_text()) for p in sorted(rec['run'].glob('driver-*.json'))]


def test_p6c_record_identity(p6c_record):
    """The 80 run ids of the card, one clean commit whose
    scripts/msre_feedback_plant.py and msre_feedback_compare.py are this
    tree's (blob ids), the summary written by this script with V1-V9
    passed, F-5's P5c summary, every driver on the pinned compare module.
    Retargeted by TASK-20261124-03 P2 as the compare pin was: the record
    commit's plant script is PLANT_PIN_RECORD, and this tree's differs from
    it only by the P2 lines (removed lines pinned, every added line in the
    module docstring or in summary_p6c)."""
    rec = p6c_record
    assert _sha(rec['p5c']) == F5_SHA
    dirs = {x.name for x in rec['run'].iterdir() if x.is_dir() and x.name != 'chunk-records'}
    assert dirs == _expected_p6c_ids()
    s = _p6c_stored(str(rec['summary']))
    commit = _record_commit(rec)
    assert s['passed'] is True and s['of_record'] is True and s['smoke'] is False
    assert s['tree_dirty'] == [False] and s['n_runs'] == 80 and s['mesh_M'] == 4096
    assert s['script_sha256'] == PLANT_PIN_RECORD
    assert {k: v['passed'] for k, v in s['checks'].items()} == {f'V{i}': True for i in range(1, 10)}
    assert s['checks']['V9']['sha256'] == F5_SHA
    path = 'scripts/msre_feedback_plant.py'
    old = subprocess.run(['git', '-C', str(ROOT), 'show', f'{commit}:{path}'],
                         capture_output=True, env=_clean_env())
    assert old.returncode == 0 and hashlib.sha256(old.stdout).hexdigest() == PLANT_PIN_RECORD
    cur = PLANT_SCRIPT.read_bytes()
    assert hashlib.sha256(cur).hexdigest() != PLANT_PIN_RECORD
    removed, outside = plant_change_since_record(old.stdout.decode(), cur.decode())
    assert removed == PLANT_P2_REMOVED and outside == []
    # the compare script moved after the record (tree_identity keeps a path's first character):
    # the record commit's blob is the recorded pin, and the only change to HEAD's is that fix
    path = 'scripts/msre_feedback_compare.py'
    old = subprocess.run(['git', '-C', str(ROOT), 'show', f'{commit}:{path}'],
                         capture_output=True, env=_clean_env())
    assert old.returncode == 0 and hashlib.sha256(old.stdout).hexdigest() == COMPARE_PIN_RECORD
    cur = COMPARE_SCRIPT.read_bytes()
    assert hashlib.sha256(cur).hexdigest() == COMPARE_PIN != COMPARE_PIN_RECORD
    ol, nl = old.stdout.decode().splitlines(), cur.decode().splitlines()
    import difflib
    ch = [ln for ln in difflib.unified_diff(ol, nl, n=0, lineterm='')
          if ln[:1] in '+-' and ln[:3] not in ('+++', '---')]
    assert [ln for ln in ch if ln[0] == '-'] == [
        '-def _git(args) -> str | None:',
        '-    return proc.stdout.strip() if proc.returncode == 0 else None',
        "-    status = _git(['status', '--porcelain'])"]
    assert [ln[1:].split('#')[0].rstrip() for ln in ch if ln[0] == '+'] == [
        'def _git(args, strip: bool = True) -> str | None:',
        '    if proc.returncode != 0:', '        return None',
        '    return proc.stdout.strip() if strip else proc.stdout',
        "    status = _git(['status', '--porcelain'], strip=False)"]
    drivers = _record_drivers(rec)
    assert drivers
    seen = []
    for dr in drivers:
        assert dr['commit'] == commit and not dr['tree_dirty'] and dr['unit_count'] == 80
        assert dr['driver'] == 'scripts/msre_feedback_plant.py'
        assert dr['script_sha256'] == PLANT_PIN_RECORD
        assert dr['compare_script_sha256'] == COMPARE_PIN_RECORD
        seen += [r['run_id'] for r in dr['runs']]
    assert sorted(seen) == sorted(dirs)
    for g in s['gateway']:
        assert re.fullmatch(r'necluster worker \d+', str(g['worker']))


def test_p6c_record_validity_re_judged_from_the_units(p6c_record):
    """V1-V4, V6-V9 re-judged here from the stored manifests and arrays:
    pins against the tracked files; sys V2/V3 (alpha within 1e-6); kernel
    backward errors <= 1e-10; V6 relative errors <= 2e-2 from 1e-2 rad/s;
    the planned ids; V8 by the PI-5 chain built here (H_T(0) per variant)
    and the plant's H_T on each stored grid; V9 the sha256 of F-5."""
    rec = p6c_record
    commit = _record_commit(rec)
    f = _plant_fields()
    wc_src = _plant_lc()['wc_source_W_per_K']
    want_h0 = {'primary': _dc_chain(f, WC_MODEL)['H_T0'], 'mix0': _dc_chain(f, WC_MODEL)['H_T0'],
               'mix5': _dc_chain(f, WC_MODEL)['H_T0'], 'wc_source': _dc_chain(f, wc_src)['H_T0']}
    worst = dict(be=0.0, v6=0.0, h=0.0)
    for rid in sorted(_expected_p6c_ids()):
        a, m = _p6c_unit(rec, rid)
        fuel = rid.split('__')[1]
        assert m['status'] == 'ok' and m['commit'] == commit and m['tree_dirty'] is False
        assert m['script_sha256'] == PLANT_PIN_RECORD
        assert m['pins']['config_sha256'] == _sha(CFG[fuel])
        assert m['pins']['plant'] == dict(path='configs/feedback/msre_plant.yaml',
                                          sha256=_sha(PLANT))
        assert m['pins']['digitized'] == {n: _sha(DIG_DIR / n)
                                          for n in _cfg(fuel)['cfg']['digitized']}
        assert 'endf_h5' not in m['pins']
        kind = m['unit']['kind']
        if kind == 'sys':
            assert bool(a['V2_pass']) and float(a['rho_A_rel_diff']) <= 1e-6
            assert abs(float(a['alpha_salt_FV'])/float(a['alpha_salt']) - 1) <= 1e-6
            assert abs(float(a['alpha_graphite_FV'])/float(a['alpha_graphite']) - 1) <= 1e-6
        elif kind == 'v6':
            j = a['omega'] >= 1e-2
            assert j.any() and not a['refused'][j].any()
            worst['v6'] = max(worst['v6'], float(np.max(a['rel_err'][j])))
        else:
            worst['be'] = max(worst['be'], float(np.max(a['backward_error'])))
            v = m['unit']['plant']
            assert abs(complex(a['H_T0']) - want_h0[v]) <= 1e-14, rid
            assert abs(float(a['V8_secondary_sum_s'])/SECONDARY_S - 1) <= 1e-9
            assert abs(float(a['V8_primary_sum_s'])/PRIMARY_S - 1) <= 1e-9
            assert float(a['V8_balance_rel']) <= 1e-13
            if rid.endswith('N4096') and rid.split('__')[2] in ('P8', 'P0p02'):
                p = _own_plant(v)
                H = np.array([p.transfer(float(w), WC_MODEL) for w in a['omega']])
                worst['h'] = max(worst['h'], float(np.max(np.abs(a['H_T'] - H)/np.abs(H))))
    assert worst['be'] <= 1e-10 and worst['v6'] <= 2e-2
    assert worst['h'] <= 1e-12          # Wc of the kernel: 3.6e+5 within roundoff
    assert hashlib.sha256(rec['p5c'].read_bytes()).hexdigest() == F5_SHA


def _own_r8(p6: dict, p5: dict) -> dict:
    """R8 from the card's words, on the stored readings: per (where, class,
    key) the phrase, or 'not formed'."""
    floors = dict(r1_gain_band=0.015, r1_phase_band=2.0, r2_omega_pk=0.01,
                  r3_dip_frequency=0.01, r3_dip_ratio=0.015, r4_T_pk=0.015)

    def vals(R):
        out = {}
        if R is None:
            return out
        for c in R.get('r1', []):
            cls = 'r1_gain_band' if c['quantity'] == 'gain' else 'r1_phase_band'
            for b in ('B1', 'B2', 'B3', 'B4'):
                x = c['bands']['unambiguous'][b]
                out[(cls, f'{c["key"]}@{b}')] = (None if x.get('n', 0) == 0 else
                                                 x['log10_g_med' if cls == 'r1_gain_band'
                                                   else 'dphi_med'])
        for key, v in R.get('r2', {}).items():
            x = v['unambiguous']
            out[('r2_omega_pk', key)] = x['log10_factor'] if x.get('status') == 'ok' else None
        for key, v in R.get('r3', {}).items():
            x = v['unambiguous']
            out[('r3_dip_frequency', key)] = (math.log10(x['omega_factor'])
                                              if 'omega_factor' in x else None)
            out[('r3_dip_ratio', key)] = x['log10_R_factor'] if x.get('status') == 'ok' else None
        for row in R.get('comparisons', []):
            if row['variant'] == 'unambiguous':
                x = row.get('T_pk') if row['status'] == 'ok' else None
                out[('r4_T_pk', f'{row["key"]}@P{row["power_MW"]!r}')] = (
                    x['log10_factor'] if x and x.get('status') == 'ok' else None)
        return out
    res = {}
    for pid in sorted(p6):
        sr = pid.split('__')
        if sr[0] not in ('p1', 'p2') or not pid.endswith('__N4096'):
            continue
        fuel, ptxt = sr[1], sr[2]
        base = 'm1' if sr[0] == 'p1' else 'm2'
        where = f'{fuel}@P{float(ptxt[1:].replace("p", ".")):g}' if sr[0] == 'p1' else \
            f'{fuel}@{ptxt}'
        A = vals(p6[pid])
        B = [vals(p5.get(f'{base}__{fuel}__{ptxt}__rT{t}__N4096')) for t in ('0', '0p5', '1')]
        for key in set(A) | set().union(*map(set, B)):
            vs = [A.get(key)] + [b.get(key) for b in B]
            if all(v is None for v in vs):
                continue
            if any(v is None for v in vs):
                res[(where,) + key] = 'not formed'
                continue
            fl = floors[key[0]]
            dp, ds = abs(vs[0]), [abs(v) for v in vs[1:]]
            res[(where,) + key] = (R8_PH[0] if dp < min(ds) - fl else
                                   R8_PH[1] if dp > max(ds) + fl else R8_PH[2])
    return res


def test_p6c_record_r8_re_derived(p6c_record):
    """R8 of record re-formed here from the stored P6c readings and F-5's
    P5c readings: every row's phrase, and the per-class counts."""
    s = _p6c_stored(str(p6c_record['summary']))
    p5 = _p6c_stored(str(p6c_record['p5c']))
    mine = _own_r8(s['readings'], p5['readings'])
    stored = {(r['where'], r['kind'], r['key']): r['phrase'] for r in s['r8']['rows']}
    assert stored == mine
    for cls, c in s['r8']['counts'].items():
        sel = [v for k, v in mine.items() if k[1] == cls]
        assert c['n'] == len(sel)
        assert c['n_formed'] == sum(v != 'not formed' for v in sel)
        assert c['phrases'] == {ph: sum(v == ph for v in sel) for ph in R8_PH}
    assert sum(c['n_formed'] for c in s['r8']['counts'].values()) >= 60


def test_p6c_record_v5_omega_pk_re_derived(p6c_record):
    """V5's model items on the stored readings, judged here: for every p1
    pair omega_pk and omega_dip within 0.005 decade, R within 0.5 sqrt(3)
    0.015; 24 pairs (6 p1, 18 p2)."""
    s = _p6c_stored(str(p6c_record['summary']))
    rd = s['readings']
    pairs = [rid for rid in rd if rid.startswith(('p1__', 'p2__')) and rid.endswith('__N4096')]
    assert len(pairs) == 24
    for rid in pairs:
        A, B = rd[rid]['model'], rd[rid.replace('__N4096', '__N2048')]['model']
        assert A['peak']['status'] == B['peak']['status']
        if A['peak']['status'] == 'peak':
            assert abs(math.log10(A['peak']['omega']/B['peak']['omega'])) <= 0.005, rid
        if rid.startswith('p1__'):
            assert A['dip']['status'] == B['dip']['status']
            if A['dip']['status'] == 'dip':
                assert abs(math.log10(A['dip']['omega']/B['dip']['omega'])) <= 0.005
                assert abs(math.log10(A['dip']['R']/B['dip']['R'])) <= 0.5*math.sqrt(3)*0.015
    assert s['checks']['V5']['n_pairs'] == 24


def test_p6c_record_summary_reproduces(p6c_record, tmp_path):
    """``summary`` of the run of record with F-5 and the three chunk
    records equals the stored summary (script_sha256 aside): exact on the
    native kernel, floats within 1e-10 relative under a forced
    OPENBLAS_CORETYPE. Since TASK-20261124-03 P2 the new summary also
    holds ``compare_module`` (reported, not judged): every driver ran on
    COMPARE_PIN_RECORD and reads ``compare_differs`` true against this
    tree's COMPARE_PIN; it is removed before the comparison."""
    rec = p6c_record
    out = _runs_dir(tmp_path) / 'sum'
    chunks = sorted((rec['run'] / 'chunk-records').glob('*.json'))
    code = _main(['summary', '--runs', rec['run'], '--output-dir', out, '--p5c-summary',
                  rec['p5c'].parent] + (['--chunk-records', *chunks] if chunks else []))
    assert code == 0
    new = json.loads((out / 'summary.json').read_text())
    old = json.loads(rec['summary'].read_text())
    cm = new.pop('compare_module')
    assert 'compare_module' not in old
    assert cm['judged'] is False and cm['summarizing_sha256'] == COMPARE_PIN
    assert len(cm['drivers']) == len(new['gateway']) >= 1
    assert all(d['compare_script_sha256'] == COMPARE_PIN_RECORD and d['compare_differs'] is True
               for d in cm['drivers'])
    for d in (new, old):                 # the script's own hash and the input paths aside
        d.pop('script_sha256')
        d['checks']['V9'].pop('path')
        d['p5c_summary'].pop('path')
        for g in d['gateway']:
            g.pop('source')
    exact = not os.environ.get('OPENBLAS_CORETYPE')
    diffs = []
    _compare(new, old, '', exact, diffs)
    assert diffs == [], diffs[:10]
