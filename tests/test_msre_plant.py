"""TASK-20261027-03 P6a: the MSRE plant parameters, ``configs/feedback/msre_plant.yaml``.

Independent of the implementer's work: the expected printed numbers (E1
Fig. 6 and Table I, ORNL-TM-1070 Appendix B and Table 6) are typed here as a
second copy; the card does not carry the Appendix B digits, and reading them
off the page images is the verifier's check (PI-3), not this module's.  Every
stored field is recomputed by this module's own arithmetic.  Covers PI-1 (source pins against ``scripts/msre_digitize.py``),
PI-2 (every D12 field present, non-null, positive, with locators whose PDF
page and printed page agree with the source's offset), the derived fields
(printed inputs recorded, recomputed from the TM-1070 definitions
tau = M C_p/hA and n = hA/(W C_p)), PI-4 (the transit sums) and PI-5 (the
DC balance, solved here as a linear system), the digitizer's default render
set (unchanged) and its p6a set, and, when the gitignored ``00runs/`` render
is present, the binding of the render manifest to the YAML.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
PLANT = ROOT / 'configs' / 'feedback' / 'msre_plant.yaml'
SCRIPT = ROOT / 'scripts' / 'msre_digitize.py'


def _load_script():
    spec = importlib.util.spec_from_file_location('msre_digitize_p6a_under_test', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MD = _load_script()
DOC = yaml.safe_load(PLANT.read_text(encoding='utf-8'))
FIELDS = DOC['fields']

# --- the card's printed numbers, typed here -------------------------------
F = 1.8e6            # 1 MW/degF = 1.8e6 W/K (an interval of 1 degF is 5/9 K)
TAU_M, D1, D2 = 2.0, 3.77, 8.67                  # E1 Fig. 6
D3, D4 = 4.71, 8.24                              # E1 Fig. 6
TSTAR_HX_FUEL, TSTAR_HX_COOL, TSTAR_RAD_COOL = 2.29, 2.01, 6.52   # TM-1070 App. B
HA_FUEL, HA_COOL, MC_T = 0.2424, 0.1296, 0.0738                    # TM-1070 Table 6
N1_HX, N1_RAD, N2_RAD = 1.10, 0.8803, 0.2591
TAU_T1_RAD, TAU_T2_RAD = 2.35, 19.7

D12_FIELDS = (
    'mixing_s', 'hot_leg_delay_s', 'cold_leg_delay_s',
    'hx_primary_residence_s', 'hx_primary_hA_W_per_K', 'hx_metal_capacity_J_per_K',
    'hx_secondary_hA_W_per_K', 'hx_secondary_residence_s', 'secondary_capacity_rate_W_per_K',
    'secondary_hot_delay_s', 'secondary_cold_delay_s',
    'rad_coolant_residence_s', 'rad_coolant_hA_W_per_K', 'rad_metal_capacity_J_per_K',
    'rad_air_hA_W_per_K', 'air_capacity_rate_W_per_K')
DERIVED = ('secondary_capacity_rate_W_per_K', 'rad_coolant_hA_W_per_K',
           'rad_metal_capacity_J_per_K', 'rad_air_hA_W_per_K', 'air_capacity_rate_W_per_K')
PAIRS = {'hx_primary_residence_s', 'hx_primary_hA_W_per_K', 'hx_secondary_hA_W_per_K',
         'hx_secondary_residence_s', 'rad_coolant_residence_s', 'rad_coolant_hA_W_per_K'}

# own recomputation of every field
W2 = HA_COOL / N1_HX * F
HAR_LUMP = N1_RAD * W2 / 2
MC_R = TAU_T1_RAD * 2 * HAR_LUMP
HA_AIR = MC_R / TAU_T2_RAD
WAIR = HA_AIR / N2_RAD
EXPECT = {
    'mixing_s': TAU_M, 'hot_leg_delay_s': D1, 'cold_leg_delay_s': D2,
    'hx_primary_residence_s': [TSTAR_HX_FUEL / 2] * 2,
    'hx_primary_hA_W_per_K': [HA_FUEL / 2 * F] * 2,
    'hx_metal_capacity_J_per_K': MC_T * F,
    'hx_secondary_hA_W_per_K': [HA_COOL / 2 * F] * 2,
    'hx_secondary_residence_s': [TSTAR_HX_COOL / 2] * 2,
    'secondary_capacity_rate_W_per_K': W2,
    'secondary_hot_delay_s': D3, 'secondary_cold_delay_s': D4,
    'rad_coolant_residence_s': [TSTAR_RAD_COOL / 2] * 2,
    'rad_coolant_hA_W_per_K': [HAR_LUMP] * 2,
    'rad_metal_capacity_J_per_K': MC_R,
    'rad_air_hA_W_per_K': HA_AIR,
    'air_capacity_rate_W_per_K': WAIR,
}
SI_UNIT = {k: ('s' if k.endswith('_s') else 'J/K' if k.endswith('J_per_K') else 'W/K')
           for k in D12_FIELDS}

PRINTED_INPUTS = {   # symbol -> (value, unit, source, pdf_page, printed_page)
    'tau_m': (2.0, 'sec', 'E1', 6, 123), 'd1': (3.77, 'sec', 'E1', 6, 123),
    'd2': (8.67, 'sec', 'E1', 6, 123), 'd3': (4.71, 'sec', 'E1', 6, 123),
    'd4': (8.24, 'sec', 'E1', 6, 123),
    't*_2 (heat exchanger, fuel)': (2.29, 'sec', 'TM1070', 75, 69),
    't*_1 (heat exchanger, coolant)': (2.01, 'sec', 'TM1070', 75, 69),
    't*_1 (radiator, coolant)': (6.52, 'sec', 'TM1070', 75, 69),
    'n_1 (heat exchanger, coolant)': (1.10, '1', 'TM1070', 75, 69),
    'n_1 (radiator, coolant)': (0.8803, '1', 'TM1070', 75, 69),
    'n_2 (radiator, air)': (0.2591, '1', 'TM1070', 75, 69),
    'tau_T1 (radiator, coolant to tube)': (2.35, 'sec', 'TM1070', 75, 69),
    'tau_T2 (radiator, tube to air)': (19.7, 'sec', 'TM1070', 75, 69),
    'hA (fuel side, total)': (0.2424, 'MW/degF', 'TM1070', 47, 41),
    'hA (coolant side, total)': (0.1296, 'MW/degF', 'TM1070', 47, 41),
    'MC_T': (0.0738, 'MW sec/degF', 'TM1070', 47, 41),
}


def _pairs(v):
    return v if isinstance(v, list) else [v]


# --- format, PI-1 ----------------------------------------------------------

def test_format_and_top_level():
    assert DOC['format'] == 'msrnoise-msre-plant/1'
    assert DOC['msrnoise_values_seen'] is False
    assert DOC['conversions']['MW_per_degF_to_W_per_K'] == F
    assert DOC['conversions']['MW_sec_per_degF_to_J_per_K'] == F


def test_sources_pinned_against_script():
    """PI-1 (kills DM3): sha256, url, citation, offset in the YAML equal SOURCES."""
    assert {s['id'] for s in DOC['sources']} == {'E1', 'E2', 'TM1070', 'TM2571', 'TM1647'}
    for s in DOC['sources']:
        pin = MD.SOURCES[s['id']]
        assert len(s['sha256']) == 64 and all(c in '0123456789abcdef' for c in s['sha256'])
        for key in ('file', 'sha256', 'url', 'citation', 'printed_page_offset'):
            assert s[key] == pin[key], (s['id'], key)
    for sid, off in {'E1': 117, 'E2': 102, 'TM1070': -6, 'TM2571': -4, 'TM1647': -4}.items():
        assert MD.SOURCES[sid]['printed_page_offset'] == off


# --- PI-2 -------------------------------------------------------------------

def test_every_d12_field_present_nonnull_positive():
    """Kills DM4 (field dropped or nulled)."""
    assert set(FIELDS) == set(D12_FIELDS)
    for name in D12_FIELDS:
        f = FIELDS[name]
        assert f.get('si') is not None, name
        assert f['status'] in ('printed', 'derived')
        assert f['si_unit'] == SI_UNIT[name], name
        vals = _pairs(f['si'])
        assert len(vals) == (2 if name in PAIRS else 1), name
        assert all(isinstance(v, float) and math.isfinite(v) and v > 0 for v in vals), name
        assert f['conversion']
        assert f['inputs'], name
    assert {n for n, f in FIELDS.items() if f['status'] == 'derived'} == set(DERIVED)


def _all_locators():
    for name, f in FIELDS.items():
        for inp in f['inputs']:
            yield name, inp
        for inp in f.get('also_printed') or []:
            yield name, inp


def test_locators_present_and_consistent_with_offset():
    """Kills DM2 (page vs offset)."""
    off = {s['id']: s['printed_page_offset'] for s in DOC['sources']}
    n = 0
    for name, inp in _all_locators():
        assert inp['source'] in off
        assert inp['locator'] and isinstance(inp['pdf_page'], int)
        assert inp['printed_page'] == inp['pdf_page'] + off[inp['source']], (name, inp)
        n += 1
    assert n >= 40
    for rname, rule in DOC['rules'].items():
        for loc in rule['locators']:
            assert loc['printed_page'] == loc['pdf_page'] + off[loc['source']], (rname, loc)
    for name, blk in DOC['not_in_d12'].items():
        assert blk['printed_page'] == blk['pdf_page'] + off[blk['source']], name
        assert blk['locator']


def test_primary_inputs_are_first_source_in_order():
    """Every used input comes from E1 (first in the card's order) when E1 prints it, else TM-1070."""
    for name, f in FIELDS.items():
        for inp in f['inputs']:
            exp = PRINTED_INPUTS[inp['symbol']]
            assert (inp['value'], inp['unit'], inp['source'], inp['pdf_page'],
                    inp['printed_page']) == exp, (name, inp['symbol'])


# --- stored values recompute (kills DM1, DM6, DM7, DM8, DM9, DM10, DM11) -----

@pytest.mark.parametrize('name', D12_FIELDS)
def test_value_recomputed_from_printed_numbers(name):
    got = _pairs(FIELDS[name]['si'])
    exp = _pairs(EXPECT[name])
    assert len(got) == len(exp)
    for g, e in zip(got, exp):
        assert g == pytest.approx(e, rel=1e-12, abs=0), (name, g, e)


def test_derived_fields_recompute_from_their_recorded_inputs():
    """The inputs written in each derived field, read back by symbol, give its stored value."""
    def val(name, symbol):
        (rec,) = [i for i in FIELDS[name]['inputs'] if i['symbol'] == symbol]
        return rec['value']
    for name in DERIVED:
        syms = {i['symbol'] for i in FIELDS[name]['inputs']}
        assert syms <= set(PRINTED_INPUTS)
    w2 = val('secondary_capacity_rate_W_per_K', 'hA (coolant side, total)') / \
        val('secondary_capacity_rate_W_per_K', 'n_1 (heat exchanger, coolant)') * F
    assert FIELDS['secondary_capacity_rate_W_per_K']['si'] == pytest.approx(w2, rel=1e-13)
    har = val('rad_coolant_hA_W_per_K', 'n_1 (radiator, coolant)') * w2 / 2
    assert _pairs(FIELDS['rad_coolant_hA_W_per_K']['si']) == pytest.approx([har] * 2, rel=1e-13)
    mcr = val('rad_metal_capacity_J_per_K', 'tau_T1 (radiator, coolant to tube)') * 2 * har
    assert FIELDS['rad_metal_capacity_J_per_K']['si'] == pytest.approx(mcr, rel=1e-13)
    haa = mcr / val('rad_air_hA_W_per_K', 'tau_T2 (radiator, tube to air)')
    assert FIELDS['rad_air_hA_W_per_K']['si'] == pytest.approx(haa, rel=1e-13)
    wa = haa / val('air_capacity_rate_W_per_K', 'n_2 (radiator, air)')
    assert FIELDS['air_capacity_rate_W_per_K']['si'] == pytest.approx(wa, rel=1e-13)
    # uses_fields and a conversion text for each derived field
    assert FIELDS['rad_coolant_hA_W_per_K']['uses_fields'] == ['secondary_capacity_rate_W_per_K']
    assert FIELDS['rad_metal_capacity_J_per_K']['uses_fields'] == ['rad_coolant_hA_W_per_K']
    assert FIELDS['rad_air_hA_W_per_K']['uses_fields'] == ['rad_metal_capacity_J_per_K']
    assert FIELDS['air_capacity_rate_W_per_K']['uses_fields'] == ['rad_air_hA_W_per_K']


def test_printed_hA_use_total_over_two_and_exact_conversion():
    """Kills DM8 (total instead of half), DM6/DM11 (units)."""
    assert FIELDS['hx_primary_hA_W_per_K']['si'] == [218160.0, 218160.0]
    assert FIELDS['hx_secondary_hA_W_per_K']['si'] == [116640.0, 116640.0]
    assert FIELDS['hx_metal_capacity_J_per_K']['si'] == 132840.0
    assert FIELDS['hx_primary_residence_s']['si'] == [1.145, 1.145]
    assert FIELDS['hx_secondary_residence_s']['si'] == [1.005, 1.005]
    assert FIELDS['rad_coolant_residence_s']['si'] == [3.26, 3.26]


def test_hx_fluid_labels_cross_mapped():
    """Kills DM7: TM-1070 fluid 2 (fuel) feeds the primary, fluid 1 (coolant) the secondary."""
    prim = FIELDS['hx_primary_hA_W_per_K']['inputs'][0]['value']
    sec = FIELDS['hx_secondary_hA_W_per_K']['inputs'][0]['value']
    assert (prim, sec) == (0.2424, 0.1296)
    assert FIELDS['hx_primary_residence_s']['inputs'][0]['value'] == 2.29
    assert FIELDS['hx_secondary_residence_s']['inputs'][0]['value'] == 2.01
    assert FIELDS['hx_primary_hA_W_per_K']['si'][0] > FIELDS['hx_secondary_hA_W_per_K']['si'][0]


# --- PI-4 -------------------------------------------------------------------

def test_pi4_transit_sums():
    """Kills DM5 (a residence term moved or counted twice)."""
    f = {k: _pairs(v['si']) for k, v in FIELDS.items()}
    prim = sum(f['mixing_s']) + sum(f['hot_leg_delay_s']) + sum(f['hx_primary_residence_s']) \
        + sum(f['cold_leg_delay_s'])
    sec = sum(f['hx_secondary_residence_s']) + sum(f['secondary_hot_delay_s']) \
        + sum(f['rad_coolant_residence_s']) + sum(f['secondary_cold_delay_s'])
    assert prim == pytest.approx(16.73, abs=1e-9)
    assert sec == pytest.approx(21.48, abs=1e-9)
    p4 = DOC['pi4']
    assert p4['primary']['terms'] == ['mixing_s', 'hot_leg_delay_s', 'hx_primary_residence_s',
                                      'cold_leg_delay_s']
    assert p4['secondary']['terms'] == ['hx_secondary_residence_s', 'secondary_hot_delay_s',
                                        'rad_coolant_residence_s', 'secondary_cold_delay_s']
    assert p4['primary']['sum_s'] == pytest.approx(prim, abs=1e-9)
    assert p4['secondary']['sum_s'] == pytest.approx(sec, abs=1e-9)
    assert p4['primary']['reference_s'] == 16.73 and p4['secondary']['reference_s'] == 21.48
    assert p4['primary']['tolerance_s'] == 0.05 and p4['secondary']['tolerance_s'] == 0.05
    assert p4['primary']['mixing_pot_inside_reference'] is True


# --- PI-5 -------------------------------------------------------------------

def _dc_solve(wc):
    """DC deviations with all delays and the mixing lag equal to 1, core-outlet deviation 1.
    Unknowns F1 F2 Th S1 S2 R1 R2 ThR; the tube holds no heat at DC; each fluid path is
    two lumps with the tube driving force at the first lump; air side hA(1-q), q = 1/(1+2W/hA).
    """
    hA11, hA12 = FIELDS['hx_primary_hA_W_per_K']['si']
    hA21, hA22 = FIELDS['hx_secondary_hA_W_per_K']['si']
    hAr1, hAr2 = FIELDS['rad_coolant_hA_W_per_K']['si']
    w2 = FIELDS['secondary_capacity_rate_W_per_K']['si']
    ha, wa = FIELDS['rad_air_hA_W_per_K']['si'], FIELDS['air_capacity_rate_W_per_K']['si']
    a = ha * (1 - 1 / (1 + 2 * wa / ha))
    idx = dict(F1=0, F2=1, Th=2, S1=3, S2=4, R1=5, R2=6, ThR=7)
    rows, rhs = [], []

    def eq(coef, b=0.0):
        r = np.zeros(8)
        for k, v in coef.items():
            r[idx[k]] += v
        rows.append(r)
        rhs.append(b)
    eq(dict(F1=wc + hA11, Th=-hA11), wc)                     # fuel lump 1, inlet 1
    eq(dict(F2=wc, F1=-wc + hA12, Th=-hA12))                 # fuel lump 2
    eq(dict(F1=hA11 + hA12, Th=-(hA11 + hA12) - (hA21 + hA22), S1=hA21 + hA22))   # HX tube
    eq(dict(S1=w2 + hA21, R2=-w2, Th=-hA21))                 # coolant lump 1 (inlet R2)
    eq(dict(S2=w2, S1=-w2 + hA22, Th=-hA22))                 # coolant lump 2
    eq(dict(R1=w2 + hAr1, S2=-w2, ThR=-hAr1))                # radiator lump 1 (inlet S2)
    eq(dict(R2=w2, R1=-w2 + hAr2, ThR=-hAr2))                # radiator lump 2
    eq(dict(R1=hAr1 + hAr2, ThR=-(hAr1 + hAr2) - a))         # radiator tube
    x = np.linalg.solve(np.array(rows), np.array(rhs))
    return dict(zip(idx, x)), a


def test_pi5_dc_balance_and_h_t0():
    p5 = DOC['pi5']
    wc_src = HA_FUEL * F / 1.366                 # hA(fuel, total)/n_2 of TM-1070 (OQ-19)
    assert p5['primary_capacity_rate_source_W_per_K'] == pytest.approx(wc_src, rel=1e-12)
    assert p5['primary_capacity_rate_model_W_per_K'] == 3.6e5
    assert p5['power_W'] == 8.0e6 and p5['radiator_duty_W'] == 8.0e6
    assert p5['delta_T_primary_K']['source_Wc'] == pytest.approx(8e6 / wc_src, rel=1e-12)
    assert p5['delta_T_primary_K']['model_Wc'] == pytest.approx(8e6 / 3.6e5, rel=1e-12)
    assert p5['delta_T_secondary_K'] == pytest.approx(8e6 / W2, rel=1e-12)
    assert p5['delta_T_air_K'] == pytest.approx(8e6 / WAIR, rel=1e-12)
    for key, wc in (('source_Wc', wc_src), ('model_Wc', 3.6e5)):
        x, a = _dc_solve(wc)
        # heat balance: heat leaving the fuel = heat into the air, per K of core-outlet deviation
        assert wc * (1 - x['F2']) == pytest.approx(a * x['ThR'], rel=1e-10)
        assert p5['H_T0'][key] == pytest.approx(x['F2'], abs=1e-11)
        assert 0.9 < x['F2'] < 1.0
    x, a = _dc_solve(wc_src)
    assert p5['theta'] == pytest.approx(x['Th'] / x['F1'], abs=1e-11)
    assert p5['rho'] == pytest.approx(x['ThR'] / x['R1'], abs=1e-11)
    assert p5['k'] == pytest.approx(x['R1'] / x['S2'], abs=1e-11)
    assert p5['gR'] == pytest.approx(x['R2'] / x['S2'], abs=1e-11)
    assert p5['sigma'] == pytest.approx(x['S1'] / x['Th'], abs=1e-11)
    assert p5['q'] == pytest.approx(1 / (1 + 2 * WAIR / HA_AIR), abs=1e-11)


# --- the other records ------------------------------------------------------

def test_not_in_d12_and_search_records():
    nd = DOC['not_in_d12']
    assert nd['hx_shell']['values'] == {'n_s': 0.1363, 'tau_s_sec': 1.14}
    assert nd['hx_tube_time_constants']['values'] == {'tau_T1_sec': 0.569, 'tau_T2_sec': 0.304}
    assert [s['source'] for s in DOC['search'][:5]] == ['E1', 'E2', 'TM1070', 'TM2571', 'TM1647']
    assert 'air side' in nd['radiator_air_basis']['note'] or '10-MW' in nd['radiator_air_basis']['note']


def test_null_fields_would_carry_reasons():
    """No D12 field is null; any null anywhere in fields must say 'not printed in'."""
    def walk(o, path=''):
        if isinstance(o, dict):
            for k, v in o.items():
                if v is None:
                    assert 'not printed in' in str(o.get('reason', '')), path + '/' + k
                walk(v, path + '/' + k)
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f'{path}[{i}]')
    walk(FIELDS)


# --- digitizer: default set unchanged, p6a set --------------------------------

def test_default_render_set_unchanged():
    assert MD.render_pages('p5b') == {
        'E1': (2, 5, 9, 11), 'E2': (7, 8, 11, 12),
        'E3': (49, 50, 51, 52, 53, 105, 108, 109, 110, 112, 113, 125, 126)}
    assert MD.TASK == 'TASK-20261027-03 P5b'


def test_p6a_render_set_lists_plant_pages():
    got = MD.render_pages('p6a')
    assert got == {'E1': (4, 5, 6), 'TM1070': (15, 23, 47, 64, 66, 75, 76),
                   'TM2571': (8, 9), 'TM1647': (7,)}
    with pytest.raises(MD.UsageError):
        MD.render_pages('p7')
    # every page a field input cites is rendered
    for name, f in FIELDS.items():
        for inp in f['inputs']:
            assert inp['pdf_page'] in got[inp['source']], (name, inp)
    for rule in DOC['rules'].values():
        for loc in rule['locators']:
            assert loc['pdf_page'] in got[loc['source']], loc


# --- record binding (gitignored 00runs/) --------------------------------------

def _render_dir():
    for c in [ROOT / '00runs' / 'feedback' / 'msre_digitize' / '2026-11-13' / 'p6a-render'] + \
            [p / 'feedback' / 'msre_digitize' / '2026-11-13' / 'p6a-render'
             for p in ROOT.parents if p.name == '00runs']:
        if readable_dir(c) and readable_file(c / 'manifest.json'):
            return c
    return None


def test_render_manifest_binds_to_yaml():
    d = _render_dir()
    if d is None:
        pytest.skip('00runs/feedback/msre_digitize/2026-11-13/p6a-render absent (gitignored)')
    man = json.loads((d / 'manifest.json').read_text(encoding='utf-8'))
    assert man['source_set'] == 'p6a'
    assert {k: v['sha256'] for k, v in man['sources'].items()} == \
        {s['id']: s['sha256'] for s in DOC['sources'] if s['id'] != 'E2'}
    off = {s['id']: s['printed_page_offset'] for s in DOC['sources']}
    rendered = {}
    for p in man['pages']:
        assert p['printed_page'] == p['pdf_page'] + off[p['source']]
        png = d / p['png']
        assert hashlib.sha256(png.read_bytes()).hexdigest() == p['png_sha256']
        rendered.setdefault(p['source'], set()).add(p['pdf_page'])
    assert {k: tuple(sorted(v)) for k, v in rendered.items()} == MD.render_pages('p6a')
    for name, inp in _all_locators():
        if inp['source'] in rendered and name in FIELDS:
            assert inp['pdf_page'] in rendered[inp['source']], (name, inp)


# --- findings REV-781f52b-01: CLI default and the recorded-but-unused values ---

def test_render_cli_default_set_is_p5b(monkeypatch):
    """Kills V9: ``render`` without ``--set`` selects p5b; ``--set p6a`` selects p6a."""
    seen = []
    monkeypatch.setattr(MD, 'cmd_render', lambda s, o, st='<unset>': seen.append(st) or 0)
    assert MD.main(['render', '--sources-dir', 'x', '--output-dir', 'y']) == 0
    assert MD.main(['render', '--sources-dir', 'x', '--output-dir', 'y', '--set', 'p6a']) == 0
    assert MD.main(['render', '--sources-dir', 'x', '--output-dir', 'y', '--set', 'p5b']) == 0
    assert seen == ['p5b', 'p6a', 'p5b']
    with pytest.raises(SystemExit):
        MD.main(['render', '--sources-dir', 'x', '--output-dir', 'y', '--set', 'p7'])


# field -> [(value, unit, source, pdf_page, printed_page)] of every also_printed entry
ALSO = {
    'mixing_s': [(2.0, 'sec', 'TM2571', 9, 5)],
    'hot_leg_delay_s': [(3.77, 'sec', 'TM2571', 9, 5), (5.77, 'sec', 'TM1070', 76, 70)],
    'cold_leg_delay_s': [(8.67, 'sec', 'TM2571', 9, 5), (8.67, 'sec', 'TM1070', 76, 70)],
    'hx_primary_hA_W_per_K': [(0.36, 'MW/degF', 'TM1647', 7, 3)],
    'hx_metal_capacity_J_per_K': [(0.4, 'MW sec/degF', 'TM1647', 7, 3)],
    'hx_secondary_hA_W_per_K': [(0.17, 'MW/degF', 'TM1647', 7, 3)],
    'secondary_hot_delay_s': [(4.71, 'sec', 'TM2571', 9, 5), (4.71, 'sec', 'TM1070', 76, 70)],
    'secondary_cold_delay_s': [(8.24, 'sec', 'TM2571', 9, 5), (8.24, 'sec', 'TM1070', 76, 70)],
    'air_capacity_rate_W_per_K': [(197, 'lb/sec', 'TM1070', 66, 60)],
}


def test_also_printed_values_equal_typed_numbers():
    """Kills V10: every also_printed entry, exactly, and no other field has one."""
    got = {n: [(a['value'], a['unit'], a['source'], a['pdf_page'], a['printed_page'])
               for a in f.get('also_printed') or []] for n, f in FIELDS.items()}
    assert {n: v for n, v in got.items() if v} == ALSO


def test_not_in_d12_values_equal_typed_numbers():
    nd = DOC['not_in_d12']
    assert nd['hx_shell']['values'] == {'n_s': 0.1363, 'tau_s_sec': 1.14}
    assert nd['hx_tube_time_constants']['values'] == {'tau_T1_sec': 0.569, 'tau_T2_sec': 0.304}
    assert nd['radiator_air_transport']['values'] == {'t_star_2_sec': 0.01}
    assert nd['pipe_wall_heat_transfer']['values'] == {
        'heat_exchanger_to_core': {'n': 0.155, 'tau_p_sec': 15.15},
        'heat_exchanger_to_radiator': {'n': 0.27, 'tau_p_sec': 6.67},
        'radiator_to_heat_exchanger': {'n': 0.40, 'tau_p_sec': 6.67}}
    t6 = nd['table6_design_column']
    assert t6['values'] == {'fuel_transit_external_sec': 17.03, 'secondary_loop_transit_sec': 24.2,
                            'fuel_heat_capacity_MW_sec_per_degF': 1.50}
    assert (t6['source'], t6['pdf_page'], t6['printed_page']) == ('TM1070', 47, 41)
    # the Table 6 design column mixes sets: its transits are not the pi4 references
    assert t6['values']['fuel_transit_external_sec'] != DOC['pi4']['primary']['reference_s']
    assert t6['values']['secondary_loop_transit_sec'] != DOC['pi4']['secondary']['reference_s']
    assert (nd['hx_shell']['pdf_page'], nd['pipe_wall_heat_transfer']['pdf_page']) == (75, 76)
