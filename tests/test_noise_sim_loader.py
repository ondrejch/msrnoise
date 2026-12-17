"""Noise-sim case schema and loader, P2 (card TASK-20261003-02):
``schemas/noise_sim.schema.json`` (Draft 2020-12) and
``config.load_noise_sim``.

Every refusal is a ``config.ConfigError`` (CLI exit 2; the CLI exit code is
checked in test_noise_sim_run_noise.py); a plain ValueError raised later by
the library does not count, so every refusal here is asserted on the loader
itself with the exact exception type. Accepted edge cases (a window [0, L],
a point at x = L, a band starting exactly at the verified band's lower edge)
are pinned beside the refusals.

Input densities: the stored convention is one-sided per Hz; a density given
per rad/s is S_f = 2 pi S_omega, a two-sided one 2 S (owner decision
2026-10-04, card N7). The expected stored values are computed here from
those two factors, not read from the code under test. Resolved defaults
(relative amplitude unit, OD-3; the base case's max_backward_error) and the
case / physics sha256 coverage are checked by their effect.
"""
from __future__ import annotations

import copy
import fnmatch
import hashlib
import importlib.resources
import json
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml
from jsonschema import Draft202012Validator

from msrnoise import config
from msrnoise.workflows import run_noise

ROOT = Path(__file__).resolve().parents[1]
CASE_DIR = ROOT/'configs'/'cases'
NOISE_DIR = ROOT/'configs'/'noise'
SEED = CASE_DIR/'t1_infinite_medium_1g.yaml'
FLOW_1G = CASE_DIR/'t1_flowing_slab_1g.yaml'
FLOW_2G = CASE_DIR/'t1_flowing_slab_2g.yaml'
TWO_PI = 2*np.pi
EXAMPLES = ('n1_stagnant_seed_1g', 'flowing_slab_1g_windows', 'flowing_slab_2g_groups')


def doc(base=SEED, **over) -> dict:
    """A minimal valid noise-sim case on a base case (one absorption mode,
    one uniform absolute detector, white source one-sided per Hz, five log
    points inside the base case's verified band). For a two-group base the
    term and detector name group 0."""
    two = base == FLOW_2G
    d = dict(name='t_noise', base_case=str(base),
             frequency=dict(unit='rad/s', min=1.0e-1, max=1.0e+2, n_points=5, spacing='log'),
             modes=[dict(name='A', terms=[dict(kind='absorption', **({'groups': 0} if two else {}))])],
             detectors=[dict(name='d', kind='uniform', normalization='absolute',
                             **({'groups': 0} if two else {}))],
             source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0e-6),
             output_convention=dict(per='Hz', sides='one'),
             outputs=dict(format='npz', dir='00runs/noise/t_noise'))
    d.update(over)
    return d


def two_modes(d: dict) -> dict:
    d['modes'] = [dict(name='A', terms=[dict(kind='absorption')]),
                  dict(name='F', terms=[dict(kind='fission')])]
    return d


def write(tmp_path: Path, d: dict, name: str = 'case.yaml') -> Path:
    p = tmp_path/name
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return p


def load(tmp_path: Path, d: dict) -> dict:
    return config.load_noise_sim(write(tmp_path, d))


def refused(tmp_path: Path, d: dict, match: str | None = None):
    with pytest.raises(config.ConfigError, match=match):
        load(tmp_path, d)


# ------------------------------------------------------------ the schema

def test_schema_is_draft_2020_12_package_data():
    """The schema is a valid Draft 2020-12 schema shipped as package data
    (pyproject's package-data glob covers it and importlib.resources finds
    it in the msrnoise under test), with signed exponents asked for in its
    description and the top-level keys the card lists."""
    res = importlib.resources.files('msrnoise').joinpath('schemas/noise_sim.schema.json')
    assert res.is_file()
    s = json.loads(res.read_text())
    assert s['$schema'] == 'https://json-schema.org/draft/2020-12/schema'
    assert s['$id'] == 'noise_sim.schema.json'
    Draft202012Validator.check_schema(s)
    assert 'signed' in s['description'] and '1.0e+3' in s['description']
    assert s['additionalProperties'] is False
    assert set(s['required']) == {'name', 'base_case', 'frequency', 'modes', 'detectors',
                                  'source_csd', 'output_convention', 'outputs'}
    assert {'detector_noise', 'band_variances', 'verification'} <= set(s['properties'])
    globs = tomllib.loads((ROOT/'pyproject.toml').read_text())['tool']['setuptools'][
        'package-data']['msrnoise']
    assert any(fnmatch.fnmatch('schemas/noise_sim.schema.json', g) for g in globs)


@pytest.mark.parametrize('name', EXAMPLES)
def test_examples_load_and_write_signed_exponents_only(name):
    """The three example cases load; none writes an unsigned exponent
    (PyYAML reads 1.0e3 as a string)."""
    path = NOISE_DIR/f'{name}.yaml'
    values = '\n'.join(line.split('#', 1)[0] for line in path.read_text().splitlines())
    assert re.search(r'\d[eE][+-]\d', values), 'the examples write exponents'
    assert not re.search(r'\d[eE]\d', values), 'unsigned exponent'
    case = config.load_noise_sim(path)
    assert case['name'] == name
    assert case['output_convention'] == {'per': 'Hz', 'sides': 'one'}


def test_an_unsigned_exponent_is_refused(tmp_path):
    """`max: 1.0e3` is a YAML string, not a number: refused by the schema
    (ConfigError), while 1.0e+3 loads."""
    good = yaml.safe_dump(doc(), sort_keys=False)
    assert 'max: 100.0' in good
    p = tmp_path/'bad.yaml'
    p.write_text(good.replace('max: 100.0', 'max: 1.0e3'))
    with pytest.raises(config.ConfigError, match='noise_sim validation failed'):
        config.load_noise_sim(p)
    p.write_text(good.replace('max: 100.0', 'max: 1.0e+3'))
    assert config.load_noise_sim(p)['frequency']['max'] == 1000.0


def test_duplicate_yaml_keys_and_non_finite_numbers_are_refused(tmp_path):
    good = yaml.safe_dump(doc(), sort_keys=False)
    p = tmp_path/'dup.yaml'
    p.write_text(good + 'name: again\n')
    with pytest.raises(config.ConfigError, match='duplicate YAML key'):
        config.load_noise_sim(p)
    p.write_text(good.replace('level: 1.0e-06', 'level: .inf'))
    assert 'level: .inf' in p.read_text()
    with pytest.raises(config.ConfigError, match='non-finite'):
        config.load_noise_sim(p)


def _set(path, value):
    """A doc edit: set d[path...] = value (list indices allowed)."""
    def edit(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
        return d
    return edit


def _drop(path):
    def edit(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]
        return d
    return edit


# (id, base, edit): every one a schema refusal (ConfigError).
SCHEMA_REFUSALS = [
    # L1: an input density never takes a default convention
    ('L1_source_unit_without_sides', SEED, _drop(['source_csd', 'unit', 'sides'])),
    ('L1_source_unit_without_per', SEED, _drop(['source_csd', 'unit', 'per'])),
    ('L1_source_without_unit', SEED, _drop(['source_csd', 'unit'])),
    ('L1_detector_noise_unit_without_sides', SEED,
     _set(['detector_noise'], {'kind': 'white', 'unit': {'per': 'Hz'}, 'levels': {'d': 1.0}})),
    ('L1_detector_noise_unit_without_per', SEED,
     _set(['detector_noise'], {'kind': 'white', 'unit': {'sides': 'one'}, 'levels': {'d': 1.0}})),
    ('source_unit_per_hz_squared', SEED, _set(['source_csd', 'unit', 'per'], 'Hz^2')),
    ('source_unit_sides_both', SEED, _set(['source_csd', 'unit', 'sides'], 'both')),
    # L22: the stored convention is one-sided per Hz, nothing else
    ('L22_output_per_rad_s', SEED, _set(['output_convention', 'per'], 'rad/s')),
    ('L22_output_two_sided', SEED, _set(['output_convention', 'sides'], 'two')),
    ('L22_output_convention_missing', SEED, _drop(['output_convention'])),
    # L25: unknown keys at every level
    ('L25_top_level', SEED, _set(['extra'], 1)),
    ('L25_frequency', SEED, _set(['frequency', 'extra'], 1)),
    ('L25_mode', SEED, _set(['modes', 0, 'extra'], 1)),
    ('L25_term', SEED, _set(['modes', 0, 'terms', 0, 'extra'], 1)),
    ('L25_shape_uniform', SEED, _set(['modes', 0, 'terms', 0, 'shape'],
                                     {'kind': 'uniform', 'x0_cm': 1.0})),
    ('L25_shape_window', SEED, _set(['modes', 0, 'terms', 0, 'shape'],
                                    {'kind': 'window', 'x_lo_cm': 0.0, 'x_hi_cm': 1.0,
                                     'width_cm': 1.0})),
    ('L25_detector', SEED, _set(['detectors', 0, 'extra'], 1)),
    ('L25_electronics', SEED, _set(['detectors', 0, 'electronics'], {'gain': 1.0, 'pole': 1.0})),
    ('L25_source_csd', SEED, _set(['source_csd', 'extra'], 1)),
    ('L25_source_unit', SEED, _set(['source_csd', 'unit', 'extra'], 1)),
    ('L25_detector_noise', SEED,
     _set(['detector_noise'], {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                               'levels': {'d': 1.0}, 'extra': 1})),
    ('L25_band_variance', SEED, _set(['band_variances'], [{'name': 'b', 'band_hz': [1.0e-2, 1.0],
                                                            'extra': 1}])),
    ('L25_output_convention', SEED, _set(['output_convention', 'extra'], 1)),
    ('L25_verification', SEED, _set(['verification'], {'max_backward_error': 1.0e-10,
                                                       'rtol': 1.0})),
    ('L25_outputs', SEED, _set(['outputs', 'extra'], 1)),
    # term units by kind
    ('absorption_in_source_unit', SEED, _set(['modes', 0, 'terms', 0, 'unit'], 'n/(cm^3 s)')),
    ('source_in_relative_unit', SEED,
     _set(['modes', 0, 'terms', 0], {'kind': 'source', 'unit': 'relative'})),
    ('source_in_1_per_cm', SEED, _set(['modes', 0, 'terms', 0], {'kind': 'source', 'unit': '1/cm'})),
    ('unknown_term_kind', SEED, _set(['modes', 0, 'terms', 0, 'kind'], 'density')),
    ('zero_coefficient', SEED, _set(['modes', 0, 'terms', 0, 'coefficient'], 0)),
    ('no_terms', SEED, _set(['modes', 0, 'terms'], [])),
    ('no_modes', SEED, _set(['modes'], [])),
    ('no_detectors', SEED, _set(['detectors'], [])),
    ('bad_mode_name', SEED, _set(['modes', 0, 'name'], '1A')),
    # shapes
    ('window_shape_without_x_hi', SEED, _set(['modes', 0, 'terms', 0, 'shape'],
                                             {'kind': 'window', 'x_lo_cm': 0.0})),
    ('window_shape_negative_x_lo', SEED, _set(['modes', 0, 'terms', 0, 'shape'],
                                              {'kind': 'window', 'x_lo_cm': -1.0, 'x_hi_cm': 1.0})),
    ('gaussian_zero_width', SEED, _set(['modes', 0, 'terms', 0, 'shape'],
                                       {'kind': 'gaussian', 'x0_cm': 1.0, 'width_cm': 0.0})),
    ('explicit_without_values', SEED, _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'explicit'})),
    ('unknown_shape_kind', SEED, _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'cosine'})),
    # detectors
    ('uniform_detector_with_window', SEED, _set(['detectors', 0, 'x_lo_cm'], 0.0)),
    ('window_detector_without_x_hi', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'window', 'x_lo_cm': 0.0,
                             'normalization': 'absolute'})),
    ('point_detector_without_x', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'point', 'normalization': 'absolute'})),
    ('point_detector_with_window', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'point', 'x_cm': 1.0, 'x_lo_cm': 0.0,
                             'x_hi_cm': 2.0, 'normalization': 'absolute'})),
    ('point_detector_negative_x', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'point', 'x_cm': -1.0,
                             'normalization': 'absolute'})),
    ('detector_normalization_relative', SEED, _set(['detectors', 0, 'normalization'], 'relative')),
    ('detector_without_normalization', SEED, _drop(['detectors', 0, 'normalization'])),
    ('ex_core_detector_kind', SEED, _set(['detectors', 0, 'kind'], 'ex_core')),
    ('electronics_empty', SEED, _set(['detectors', 0, 'electronics'], {})),
    ('electronics_zero_gain', SEED, _set(['detectors', 0, 'electronics'], {'gain': 0})),
    ('electronics_negative_tau', SEED, _set(['detectors', 0, 'electronics'],
                                            {'time_constant_s': -1.0e-3})),
    ('electronics_negative_delay', SEED, _set(['detectors', 0, 'electronics'], {'delay_s': -1.0})),
    ('groups_boolean', SEED, _set(['detectors', 0, 'groups'], True)),
    ('groups_negative', SEED, _set(['detectors', 0, 'groups'], -1)),
    # frequency grid
    ('frequency_unit_khz', SEED, _set(['frequency', 'unit'], 'kHz')),
    ('frequency_zero_min', SEED, _set(['frequency', 'min'], 0.0)),
    ('frequency_one_point', SEED, _set(['frequency', 'n_points'], 1)),
    ('frequency_fractional_points', SEED, _set(['frequency', 'n_points'], 5.5)),
    ('frequency_spacing', SEED, _set(['frequency', 'spacing'], 'octave')),
    # source CSD
    ('white_with_corner', SEED, _set(['source_csd', 'corner_hz'], 1.0)),
    ('white_without_level', SEED, _drop(['source_csd', 'level'])),
    ('lowpass_without_corner', SEED, _set(['source_csd', 'kind'], 'lowpass')),
    ('explicit_with_level', SEED, _set(['source_csd', 'kind'], 'explicit')),
    ('negative_level', SEED, _set(['source_csd', 'level'], -1.0)),
    ('negative_level_per_mode', SEED, _set(['source_csd', 'level'], [-1.0])),
    ('zero_corner', SEED, lambda d: _set(['source_csd'], {
        'kind': 'lowpass', 'unit': {'per': 'Hz', 'sides': 'one'}, 'level': 1.0,
        'corner_hz': 0.0})(d)),
    ('negative_detector_noise', SEED,
     _set(['detector_noise'], {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                               'levels': {'d': -1.0}})),
    ('detector_noise_lowpass', SEED,
     _set(['detector_noise'], {'kind': 'lowpass', 'unit': {'per': 'Hz', 'sides': 'one'},
                               'levels': {'d': 1.0}})),
    # bands, verification, base case
    ('band_one_edge', SEED, _set(['band_variances'], [{'name': 'b', 'band_hz': [1.0]}])),
    ('band_below_band_ignore', SEED, _set(['band_variances'], [
        {'name': 'b', 'band_hz': [1.0e-2, 1.0], 'below_band': 'ignore'}])),
    ('band_rule_simpson', SEED, _set(['band_variances'], [
        {'name': 'b', 'band_hz': [1.0e-2, 1.0], 'rule': 'simpson'}])),
    ('zero_backward_error', SEED, _set(['verification'], {'max_backward_error': 0.0})),
    ('base_case_not_yaml', SEED, _set(['base_case'], str(SEED).replace('.yaml', '.json'))),
]


@pytest.mark.parametrize('cid,base,edit', SCHEMA_REFUSALS, ids=[r[0] for r in SCHEMA_REFUSALS])
def test_schema_refusals_are_config_errors(tmp_path, cid, base, edit):
    refused(tmp_path, edit(doc(base)), match='noise_sim validation failed')


# (id, base, edit, message): loader rules beyond the schema (ConfigError).
LOADER_REFUSALS = [
    ('L4_duplicate_mode_names', SEED,
     lambda d: _set(['modes'], [dict(name='A', terms=[dict(kind='absorption')]),
                                dict(name='A', terms=[dict(kind='fission')])])(d),
     'duplicate mode name'),
    ('L5_duplicate_detector_names', SEED,
     lambda d: _set(['detectors'], [dict(name='d', kind='uniform', normalization='absolute'),
                                    dict(name='d', kind='uniform', normalization='own')])(d),
     'duplicate detector name'),
    ('duplicate_band_names', SEED,
     _set(['band_variances'], [{'name': 'b', 'band_hz': [1.0e-2, 1.0e+1]},
                               {'name': 'b', 'band_hz': [1.0e-1, 1.0e+1]}]),
     'duplicate band variance name'),
    ('L6_window_detector_beyond_L', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'window', 'x_lo_cm': 50.0, 'x_hi_cm': 120.0,
                             'normalization': 'absolute'}), 'window'),
    ('L6_window_detector_reversed', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'window', 'x_lo_cm': 60.0, 'x_hi_cm': 40.0,
                             'normalization': 'absolute'}), 'window'),
    ('L6_window_detector_empty', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'window', 'x_lo_cm': 40.0, 'x_hi_cm': 40.0,
                             'normalization': 'absolute'}), 'window'),
    ('L6_window_shape_beyond_L', SEED,
     _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'window', 'x_lo_cm': 90.0,
                                              'x_hi_cm': 110.0}), 'window'),
    ('L6_window_shape_reversed', SEED,
     _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'window', 'x_lo_cm': 60.0,
                                              'x_hi_cm': 40.0}), 'window'),
    ('L6_window_shape_empty', SEED,
     _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'window', 'x_lo_cm': 40.0,
                                              'x_hi_cm': 40.0}), 'window'),
    ('L7_point_beyond_L', SEED,
     _set(['detectors', 0], {'name': 'd', 'kind': 'point', 'x_cm': 100.5,
                             'normalization': 'absolute'}), 'outside'),
    ('L8_advected_on_stagnant', SEED,
     _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'advected'}), 'advected'),
    ('L9_2g_detector_without_groups', FLOW_2G, _drop(['detectors', 0, 'groups']), 'groups'),
    ('L9_2g_term_without_groups', FLOW_2G, _drop(['modes', 0, 'terms', 0, 'groups']), 'groups'),
    ('L10_group_index_G_on_2g_detector', FLOW_2G, _set(['detectors', 0, 'groups'], 2), 'range'),
    ('L10_group_index_G_on_2g_term', FLOW_2G, _set(['modes', 0, 'terms', 0, 'groups'], 2),
     'range'),
    ('L10_group_index_1_on_1g', SEED, _set(['detectors', 0, 'groups'], 1), 'range'),
    ('L10_three_weights_on_2g', FLOW_2G, _set(['detectors', 0, 'groups'], [1.0, 1.0, 1.0]),
     'weights'),
    ('L10_one_weight_on_2g_term', FLOW_2G, _set(['modes', 0, 'terms', 0, 'groups'], [1.0]),
     'weights'),
    ('L10_two_weights_on_1g', SEED, _set(['detectors', 0, 'groups'], [1.0, 1.0]), 'weights'),
    ('zero_weights', FLOW_2G, _set(['detectors', 0, 'groups'], [0.0, 0.0]), 'zero'),
    ('L11_mixed_units_in_one_mode', SEED,
     _set(['modes', 0, 'terms'], [dict(kind='absorption', unit='relative'),
                                  dict(kind='fission', unit='1/cm')]), 'one amplitude unit'),
    ('L11_mixed_default_units_in_one_mode', SEED,
     _set(['modes', 0, 'terms'], [dict(kind='absorption'), dict(kind='source')]),
     'one amplitude unit'),
    ('L13_scalar_level_two_modes', SEED, lambda d: two_modes(d), 'scalar level'),
    ('level_list_wrong_length', SEED,
     lambda d: _set(['source_csd', 'level'], [1.0, 1.0, 1.0])(two_modes(d)), 'levels for 2 modes'),
    ('level_matrix_wrong_shape', SEED,
     lambda d: _set(['source_csd', 'level'], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])(two_modes(d)),
     '2 x 2'),
    ('L14_level_matrix_indefinite', SEED,
     lambda d: _set(['source_csd', 'level'], [[1.0, 2.0], [2.0, 1.0]])(two_modes(d)),
     'positive semidefinite'),
    ('L14_level_matrix_not_symmetric', SEED,
     lambda d: _set(['source_csd', 'level'], [[1.0, 0.5], [0.4, 1.0]])(two_modes(d)),
     'Hermitian'),
    ('L14_level_imag_symmetric', SEED,
     lambda d: _set(['source_csd', 'level_imag'], [[0.0, 0.1], [0.1, 0.0]])(
         _set(['source_csd', 'level'], [[1.0, 0.5], [0.5, 1.0]])(two_modes(d))), 'Hermitian'),
    ('level_imag_wrong_shape', SEED,
     lambda d: _set(['source_csd', 'level_imag'], [[0.0]])(
         _set(['source_csd', 'level'], [[1.0, 0.5], [0.5, 1.0]])(two_modes(d))), 'level_imag'),
    ('level_imag_without_matrix', SEED,
     lambda d: _set(['source_csd', 'level_imag'], [[0.0, 0.1], [-0.1, 0.0]])(
         _set(['source_csd', 'level'], [1.0, 1.0])(two_modes(d))), 'level_imag'),
    ('L15_explicit_one_value_too_many', SEED,
     _set(['source_csd'], {'kind': 'explicit', 'unit': {'per': 'Hz', 'sides': 'one'},
                           'values': [1.0]*6}), 'n_points'),
    ('L15_explicit_one_value_too_few', SEED,
     _set(['source_csd'], {'kind': 'explicit', 'unit': {'per': 'Hz', 'sides': 'one'},
                           'values': [1.0]*4}), 'n_points'),
    ('explicit_scalars_for_two_modes', SEED,
     lambda d: _set(['source_csd'], {'kind': 'explicit', 'unit': {'per': 'Hz', 'sides': 'one'},
                                     'values': [1.0]*5})(two_modes(d)), 'one mode'),
    ('explicit_matrix_not_hermitian_at_one_frequency', SEED,
     lambda d: _set(['source_csd'], {'kind': 'explicit', 'unit': {'per': 'Hz', 'sides': 'one'},
                                     'values': [[[1.0, 0.5], [0.5, 1.0]]]*4
                                     + [[[1.0, 0.5], [0.3, 1.0]]]})(two_modes(d)), 'Hermitian'),
    ('explicit_matrix_indefinite_at_one_frequency', SEED,
     lambda d: _set(['source_csd'], {'kind': 'explicit', 'unit': {'per': 'Hz', 'sides': 'one'},
                                     'values': [[[1.0, 0.5], [0.5, 1.0]]]*4
                                     + [[[1.0, 1.5], [1.5, 1.0]]]})(two_modes(d)),
     'positive semidefinite'),
    ('explicit_values_imag_count', SEED,
     lambda d: _set(['source_csd'], {'kind': 'explicit', 'unit': {'per': 'Hz', 'sides': 'one'},
                                     'values': [[[1.0, 0.5], [0.5, 1.0]]]*5,
                                     'values_imag': [[[0.0, 0.0], [0.0, 0.0]]]*4})(two_modes(d)),
     'values_imag'),
    ('L16_explicit_shape_wrong_length', SEED,
     _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'explicit', 'values': [1.0]*63}), 'cells'),
    ('L16_explicit_shape_imag_wrong_length', SEED,
     _set(['modes', 0, 'terms', 0, 'shape'], {'kind': 'explicit', 'values': [1.0]*64,
                                              'values_imag': [0.0]*65}), 'cells'),
    ('L17_detector_noise_unknown_detector', SEED,
     _set(['detector_noise'], {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                               'levels': {'d': 1.0, 'other': 1.0}}), 'unknown detector'),
    ('L19_band_below_verified_band_refused', FLOW_1G,
     lambda d: _set(['band_variances'], [{'name': 'b', 'band_hz': [1.0e-3, 1.0e-1]}])(
         _set(['frequency'], dict(unit='rad/s', min=1.0e-2, max=1.0e+1, n_points=31,
                                  spacing='log'))(d)), 'below the verified band'),
    ('L19_band_below_verified_band_explicit_refuse', FLOW_1G,
     lambda d: _set(['band_variances'], [{'name': 'b', 'band_hz': [1.0e-3, 1.0e-1],
                                          'below_band': 'refuse'}])(
         _set(['frequency'], dict(unit='rad/s', min=1.0e-2, max=1.0e+1, n_points=31,
                                  spacing='log'))(d)), 'below the verified band'),
    ('L20_band_without_grid_points', SEED,
     _set(['band_variances'], [{'name': 'b', 'band_hz': [2.0e+1, 3.0e+1]}]), 'two'),
    ('L20_band_with_one_grid_point', SEED,
     _set(['band_variances'], [{'name': 'b', 'band_hz': [1.5e-2, 2.0e-2]}]), 'two'),
    ('band_reversed', SEED, _set(['band_variances'], [{'name': 'b', 'band_hz': [1.0, 1.0e-2]}]),
     'reversed'),
    ('L21_frequency_min_above_max', SEED, _set(['frequency', 'min'], 1.0e+3),
     'min must be less than max'),
    ('L21_frequency_min_equal_max', SEED, _set(['frequency', 'min'], 1.0e+2),
     'min must be less than max'),
    ('integral_float_n_points', SEED, _set(['frequency', 'n_points'], 5.0), 'integer'),
    ('base_case_missing', SEED, _set(['base_case'], 'no_such_case.yaml'), 'no_such_case'),
    ('base_case_not_a_case', SEED, _set(['base_case'], str(NOISE_DIR/'n1_stagnant_seed_1g.yaml')),
     'case validation failed'),
]


@pytest.mark.parametrize('cid,base,edit,match', LOADER_REFUSALS,
                         ids=[r[0] for r in LOADER_REFUSALS])
def test_loader_refusals_are_config_errors(tmp_path, cid, base, edit, match):
    refused(tmp_path, edit(doc(base)), match=match)


def test_band_check_uses_the_one_point_band_of_the_grid(tmp_path):
    """The one-grid-point refusal counts grid points inside the band, not
    the band's width: a wide band between two grid points is refused, the
    same band widened over two points is accepted."""
    d = doc()                         # grid 0.1 .. 100 rad/s, 5 log points: 0.1, 0.56, 3.2, 18, 100
    f = np.geomspace(0.1, 100.0, 5)/TWO_PI
    d['band_variances'] = [{'name': 'b', 'band_hz': [float(f[1]*1.01), float(f[2]*0.99)]}]
    refused(tmp_path, d, match='two')
    d['band_variances'] = [{'name': 'b', 'band_hz': [float(f[1]*0.99), float(f[2]*1.01)]}]
    assert load(tmp_path, d)['band_variances'][0]['band_hz'] == [float(f[1]*0.99),
                                                               float(f[2]*1.01)]


# ------------------------------------------------------- accepted edges

def test_geometry_edges_are_accepted(tmp_path):
    """A window [0, L] (detector and shape), a point at x = 0 and at x = L
    (the last cell), and a window up to L load."""
    d = doc()
    d['detectors'] = [dict(name='w', kind='window', x_lo_cm=0.0, x_hi_cm=100.0,
                           normalization='absolute'),
                      dict(name='p0', kind='point', x_cm=0.0, normalization='absolute'),
                      dict(name='pL', kind='point', x_cm=100.0, normalization='own')]
    d['modes'][0]['terms'][0]['shape'] = {'kind': 'window', 'x_lo_cm': 0.0, 'x_hi_cm': 100.0}
    case = load(tmp_path, d)
    assert [x['name'] for x in case['detectors']] == ['w', 'p0', 'pL']
    assert case['detectors'][2]['x_cm'] == 100.0
    assert case['length_cm'] == 100.0 and case['n_cells'] == 64


def test_band_starting_at_the_verified_lower_edge_is_not_below_it(tmp_path):
    """Flowing base (verified band [0.1, 1e3] rad/s): a grid point exactly
    at 0.1 rad/s is inside the verified band; a band whose first grid point
    is that point loads with the default below_band refuse, and one grid
    point lower (the grid extended below 0.1) is refused."""
    d = doc(FLOW_1G, frequency=dict(unit='rad/s', min=1.0e-1, max=1.0e+1, n_points=21,
                                    spacing='log'))
    d['band_variances'] = [{'name': 'b', 'band_hz': [1.0e-3, 1.0]}]
    case = load(tmp_path, d)
    assert case['verified_band_rad_s'] == (0.1, 1000.0)
    assert case['band_variances'][0]['below_band'] == 'refuse'
    d['frequency'] = dict(unit='rad/s', min=0.099999, max=1.0e+1, n_points=21, spacing='log')
    refused(tmp_path, d, match='below the verified band')
    d['band_variances'][0]['below_band'] = 'flag'
    assert load(tmp_path, d)['band_variances'][0]['below_band'] == 'flag'


# ------------------------------------- zero-forcing explicit shapes (B77)
#
# Z2 (card TASK-20261025-01 P2, owner decision B77): load_noise_sim refuses
# an explicit shape whose `values` are all 0.0 while `values_imag` is absent
# or all 0.0, after the existing length checks, with a message starting
# with the `mode <name> term <k>:` prefix and containing `zero`.

def b77_doc(terms) -> dict:
    """The card's common R1-R3 / N1-N4 configuration (the r1 verifier's):
    base t1_flowing_slab_1g; 11 log points in [1e-2, 1e3] rad/s; window
    'own' detectors upstream [0, 25] and downstream [75, 100] in group 0;
    white source 1e-6 per Hz, one-sided; one mode Z of the given terms."""
    return dict(name='b77', base_case=str(FLOW_1G),
                frequency=dict(unit='rad/s', min=1.0e-2, max=1.0e+3, n_points=11,
                               spacing='log'),
                modes=[dict(name='Z', terms=terms)],
                detectors=[dict(name='upstream', kind='window', x_lo_cm=0.0, x_hi_cm=25.0,
                                normalization='own', groups=0),
                           dict(name='downstream', kind='window', x_lo_cm=75.0,
                                x_hi_cm=100.0, normalization='own', groups=0)],
                source_csd=dict(kind='white', unit=dict(per='Hz', sides='one'), level=1.0e-6),
                output_convention=dict(per='Hz', sides='one'),
                outputs=dict(format='npz', dir='00runs/noise/b77'))


def _explicit_term(values, values_imag=None) -> dict:
    shape = {'kind': 'explicit', 'values': list(values)}
    if values_imag is not None:
        shape['values_imag'] = list(values_imag)
    return dict(kind='absorption', unit='relative', groups=0, shape=shape)


def _z2_refused(tmp_path, d, prefix):
    with pytest.raises(config.ConfigError) as exc:
        load(tmp_path, d)
    msg = str(exc.value)
    assert msg.startswith(prefix) and 'zero' in msg, msg


_Z2_REFUSED = [
    ('R1_512_zeros', [0.0]*512, None),
    ('negative_zeros', [-0.0]*512, None),
    ('mixed_sign_zeros', [0.0, -0.0]*256, None),
    ('zero_imag_too', [0.0]*512, [0.0]*512),
    ('negative_zero_imag', [-0.0]*512, [-0.0]*512),
]


@pytest.mark.parametrize('values,values_imag', [r[1:] for r in _Z2_REFUSED],
                         ids=[r[0] for r in _Z2_REFUSED])
def test_all_zero_explicit_shape_is_refused_at_load(tmp_path, values, values_imag):
    """R1 (512 values 0.0) and its variants (-0.0, values_imag all 0.0)
    through config.load_noise_sim directly: ConfigError, prefix
    `mode Z term 0:`, containing `zero`."""
    _z2_refused(tmp_path, b77_doc([_explicit_term(values, values_imag)]), 'mode Z term 0:')


def test_zero_explicit_term_is_named_by_its_index(tmp_path):
    """The refusal names the zero term, not the mode's first: a uniform
    term then an all-zero explicit one is refused as `mode Z term 1:`."""
    d = b77_doc([dict(kind='absorption', unit='relative', groups=0),
                 _explicit_term([0.0]*512)])
    _z2_refused(tmp_path, d, 'mode Z term 1:')


def test_explicit_shape_length_checks_keep_precedence_over_zero(tmp_path):
    """Z2 runs after the length checks: 511 zeros, and 512 zeros with 511
    zero imaginary parts, get the cell-count message (not the zero one)."""
    for values, imag, want in (([0.0]*511, None,
                                'mode Z term 0: explicit shape has 511 values for 512 cells'),
                               ([0.0]*512, [0.0]*511,
                                'mode Z term 0: explicit shape values_imag has 511 values '
                                'for 512 cells')):
        with pytest.raises(config.ConfigError) as exc:
            load(tmp_path, b77_doc([_explicit_term(values, imag)]))
        assert str(exc.value) == want


def _one_at(n, k, value, fill=0.0):
    v = [fill]*n
    v[k] = value
    return v


_Z2_ACCEPTED = [
    # values all 0.0, values_imag nonzero (one entry, and every entry)
    ('imag_one_nonzero', [0.0]*512, _one_at(512, 300, 1.0e-3)),
    ('imag_all_nonzero', [0.0]*512, [2.5e-1]*512),
    # one nonzero real value among zeros, values_imag absent or all zero
    ('one_real_nonzero_last', _one_at(512, 511, 1.0), None),
    ('one_real_nonzero_zero_imag', _one_at(512, 0, -3.0), [0.0]*512),
    # no tolerance: subnormal values are nonzero (N4's 1e-310, the smallest 5e-324)
    ('N4_subnormal_1e-310', [1.0e-310]*512, None),
    ('one_5e-324', _one_at(512, 17, 5e-324), None),
    ('N3_1e-160', [1.0e-160]*512, None),
]


@pytest.mark.parametrize('values,values_imag', [r[1:] for r in _Z2_ACCEPTED],
                         ids=[r[0] for r in _Z2_ACCEPTED])
def test_explicit_shape_with_a_nonzero_entry_loads(tmp_path, values, values_imag):
    """Z2 refuses only when no entry of values or values_imag is nonzero:
    a zero real part with a nonzero imaginary part (one entry or all), a
    single nonzero cell, and subnormal values load, and the resolved shape
    keeps the given values bit for bit."""
    case = load(tmp_path, b77_doc([_explicit_term(values, values_imag)]))
    (t,) = case['modes'][0]['terms']
    assert t['shape']['kind'] == 'explicit'
    got = np.array(t['shape']['values'], dtype=float)
    assert np.array_equal(got, values) and got.size == 512
    if values_imag is None:
        assert 'values_imag' not in t['shape']
    else:
        assert np.array_equal(np.array(t['shape']['values_imag'], dtype=float), values_imag)


def test_r2_r3_and_n1_n2_configurations_load(tmp_path):
    """The run-time cases load: Z2 is an explicit-shape rule only, so
    R2 (uniform terms 1.0 and -1.0, cancelling), R3 (a gaussian at 200 cm,
    width 1 cm, zero on every cell), N1 (gaussian at 110 cm, width 5 cm)
    and N2 (coefficients 1.0 and -(1 - 2^-52)) pass the loader."""
    uni = dict(kind='absorption', unit='relative', groups=0)
    cases = {'R2': [dict(uni, coefficient=1.0), dict(uni, coefficient=-1.0)],
             'R3': [dict(uni, shape={'kind': 'gaussian', 'x0_cm': 2.0e+2, 'width_cm': 1.0})],
             'N1': [dict(uni, shape={'kind': 'gaussian', 'x0_cm': 1.1e+2, 'width_cm': 5.0})],
             'N2': [dict(uni, coefficient=1.0), dict(uni, coefficient=-0.9999999999999998)]}
    assert -0.9999999999999998 == -(1 - 2.0**-52)
    for name, terms in cases.items():
        case = load(tmp_path, b77_doc(terms))
        assert [t['coefficient'] for t in case['modes'][0]['terms']] == [
            t.get('coefficient', 1.0) for t in terms], name


# ------------------------------------------------------- resolved values

def test_defaults_are_resolved(tmp_path):
    """Defaults the loader resolves (and hashes): a cross-section term's
    amplitude unit is relative (OD-3), a source's n/(cm^3 s); shape uniform;
    coefficient 1.0; groups 0 on one group (terms and detectors);
    below_band refuse and rule trapezoid_log_f; detectors not named in the
    detector noise get 0.0; max_backward_error the base case's, with its
    source; the verified band is the base case's grid [min, max] (rad/s)."""
    d = doc(FLOW_1G)
    d['modes'] = [dict(name='A', terms=[dict(kind='absorption')]),
                  dict(name='F', terms=[dict(kind='fission')]),
                  dict(name='S', terms=[dict(kind='source')])]
    d['detectors'] = [dict(name='a', kind='uniform', normalization='absolute'),
                      dict(name='b', kind='uniform', normalization='own')]
    d['source_csd']['level'] = [1.0, 2.0, 3.0]
    d['detector_noise'] = {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                           'levels': {'b': 2.5e-9}}
    d['band_variances'] = [{'name': 'b1', 'band_hz': [2.0e-2, 1.0e+1]}]
    case = load(tmp_path, d)
    want_units = {'A': 'relative', 'F': 'relative', 'S': 'n/(cm^3 s)'}
    for m in case['modes']:
        (t,) = m['terms']
        assert t['unit'] == want_units[m['name']]
        assert t['shape'] == {'kind': 'uniform'}
        assert t['coefficient'] == 1.0 and t['groups'] == 0
    assert [x['groups'] for x in case['detectors']] == [0, 0]
    assert case['band_variances'] == [{'name': 'b1', 'band_hz': [2.0e-2, 1.0e+1],
                                       'below_band': 'refuse', 'rule': 'trapezoid_log_f'}]
    assert case['detector_noise']['levels'] == {'a': 0.0, 'b': 2.5e-9}
    base = yaml.safe_load(FLOW_1G.read_text())
    assert case['verification']['max_backward_error'] == base['verification']['max_backward_error']
    assert case['verification']['max_backward_error'] == 1.0e-10
    assert 'base case' in case['verification']['max_backward_error_source']
    bf = base['noise_case']['frequency']
    assert case['verified_band_rad_s'] == (bf['min'], bf['max'])
    assert (case['system_kind'], case['groups'], case['n_cells']) == ('flowing', 1, 512)
    # the stagnant seed's default is its own bound (1e-12)
    seed = load(tmp_path, doc(SEED))
    assert seed['verification']['max_backward_error'] == yaml.safe_load(SEED.read_text())[
        'verification']['max_backward_error'] == 1.0e-12
    assert seed['system_kind'] == 'stagnant' and seed['verified_band_rad_s'] == (1.0e-4, 1.0e+3)
    # an override is taken as given, with its source
    d['verification'] = {'max_backward_error': 3.0e-11}
    case = load(tmp_path, d)
    assert case['verification'] == {'max_backward_error': 3.0e-11,
                                    'max_backward_error_source': 'noise-sim case'}


def test_explicit_units_groups_and_weights_are_kept(tmp_path):
    """Given values are kept: an absolute 1/cm unit, a coefficient, a group
    index and a weight list on the 2-G base, and electronics as floats."""
    d = doc(FLOW_2G)
    d['modes'][0]['terms'] = [dict(kind='absorption', unit='1/cm', groups=[1.0, 0.5],
                                   coefficient=-2.0),
                              dict(kind='fission', unit='1/cm', groups=1)]
    d['detectors'] = [dict(name='w', kind='uniform', groups=[0.25, 1.0], normalization='own',
                           electronics={'gain': 2, 'delay_s': 1.0e-3})]
    case = load(tmp_path, d)
    t0, t1 = case['modes'][0]['terms']
    assert (t0['unit'], t0['groups'], t0['coefficient']) == ('1/cm', [1.0, 0.5], -2.0)
    assert (t1['unit'], t1['groups']) == ('1/cm', 1)
    (det,) = case['detectors']
    assert det['groups'] == [0.25, 1.0] and det['normalization'] == 'own'
    assert det['electronics'] == {'gain': 2.0, 'delay_s': 1.0e-3}
    assert isinstance(det['electronics']['gain'], float)


def test_detector_noise_levels_follow_detector_order(tmp_path):
    """Levels are listed by detector name in the YAML; the resolved levels
    follow the detector order whatever the YAML order (and the CLI's S_e
    diagonal does too: test_noise_sim_run_noise.py)."""
    d = doc()
    d['detectors'] = [dict(name=n, kind='uniform', normalization='absolute')
                      for n in ('d1', 'd2', 'd3')]
    d['detector_noise'] = {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                           'levels': {'d3': 3.0e-6, 'd1': 1.0e-6}}
    case = load(tmp_path, d)
    assert list(case['detector_noise']['levels'].items()) == [('d1', 1.0e-6), ('d2', 0.0),
                                                             ('d3', 3.0e-6)]


# ------------------------------------------- conversion of input densities

def _factor(per: str, sides: str) -> float:
    """Stored one-sided per Hz from a density given (per, sides): per rad/s
    S_f = 2 pi S_omega (the variance integral over omega equals the one
    over f = omega/(2 pi)); two-sided: the one-sided density is twice the
    two-sided one at f > 0."""
    return (TWO_PI if per == 'rad/s' else 1.0)*(2.0 if sides == 'two' else 1.0)


CONVENTIONS = [('Hz', 'one'), ('rad/s', 'one'), ('Hz', 'two'), ('rad/s', 'two')]


@pytest.mark.parametrize('kind', ['white', 'lowpass', 'explicit'])
@pytest.mark.parametrize('per,sides', CONVENTIONS)
def test_input_densities_are_converted_to_one_sided_per_hz(tmp_path, kind, per, sides):
    """Source CSD (white, low-pass, explicit) and detector noise given in
    each (per, sides) convention: the stored S_q and S_e equal the factor
    computed here times the given values (1e-15 relative, card N7), on the
    stored f_hz; the manifest records the given unit, the factor and the
    stored convention. Two modes (a correlated level matrix), two
    detectors."""
    d = two_modes(doc(frequency=dict(unit='rad/s', min=1.0e-2, max=1.0e+2, n_points=4,
                                     spacing='log')))
    d['detectors'] = [dict(name='a', kind='uniform', normalization='absolute'),
                      dict(name='b', kind='uniform', normalization='own')]
    lvl = np.array([[4.0e-6, 1.0e-6], [1.0e-6, 2.0e-6]])
    lvl_im = np.array([[0.0, 5.0e-7], [-5.0e-7, 0.0]])
    unit = {'per': per, 'sides': sides}
    if kind == 'explicit':
        scale = np.array([1.0, 0.5, 0.25, 2.0])
        vals = [(s*lvl).tolist() for s in scale]
        ims = [(s*lvl_im).tolist() for s in scale]
        d['source_csd'] = {'kind': 'explicit', 'unit': unit, 'values': vals, 'values_imag': ims}
    else:
        d['source_csd'] = {'kind': kind, 'unit': unit, 'level': lvl.tolist(),
                           'level_imag': lvl_im.tolist()}
        if kind == 'lowpass':
            d['source_csd']['corner_hz'] = 0.3
    d['detector_noise'] = {'kind': 'white', 'unit': unit, 'levels': {'b': 7.0e-9, 'a': 3.0e-9}}
    out = tmp_path/'out'
    assert run_noise.main([str(write(tmp_path, d)), '--output-dir', str(out)]) == 0
    z = np.load(out/'spectra.npz')
    f = z['f_hz']
    assert np.allclose(f, np.geomspace(1.0e-2, 1.0e+2, 4)/TWO_PI, rtol=1e-15, atol=0)
    c = _factor(per, sides)
    given = lvl + 1j*lvl_im
    if kind == 'white':
        want = np.broadcast_to(c*given, (4, 2, 2))
    elif kind == 'lowpass':
        want = c*given[None]/(1 + (f/0.3)**2)[:, None, None]
    else:
        want = c*scale[:, None, None]*given[None]
    assert z['S_q'].shape == (4, 2, 2) and z['S_q'].dtype == complex
    assert np.allclose(z['S_q'], want, rtol=1e-15, atol=0)
    want_e = np.zeros((4, 2, 2))
    want_e[:, 0, 0], want_e[:, 1, 1] = c*3.0e-9, c*7.0e-9
    assert np.allclose(z['S_e'], want_e, rtol=1e-15, atol=0)
    assert np.all(z['S_e'][:, 0, 1] == 0) and np.all(z['S_e'][:, 1, 0] == 0)
    man = json.loads((out/'manifest.json').read_text())
    assert man['source_csd']['unit'] == unit and man['detector_noise']['unit'] == unit
    for block in (man['source_csd'], man['detector_noise']):
        assert block['stored'] == 'one-sided per Hz'
        assert block['conversion_factor_to_stored'] == pytest.approx(c, rel=1e-15, abs=0)


def test_two_sided_half_density_equals_the_one_sided_input(tmp_path):
    """A two-sided density of half the level stores the same one-sided
    density as the one-sided level (and per rad/s at 1/(2 pi) of it): the
    stored arrays are one-sided per Hz whatever the input convention."""
    outs = {}
    for tag, unit, level in (('one', {'per': 'Hz', 'sides': 'one'}, 2.0e-6),
                             ('two', {'per': 'Hz', 'sides': 'two'}, 1.0e-6),
                             ('rad', {'per': 'rad/s', 'sides': 'one'}, 2.0e-6/TWO_PI)):
        d = doc()
        d['source_csd'] = {'kind': 'white', 'unit': unit, 'level': level}
        out = tmp_path/tag
        assert run_noise.main([str(write(tmp_path, d, f'{tag}.yaml')), '--output-dir',
                               str(out)]) == 0
        outs[tag] = np.load(out/'spectra.npz')
    for key in ('S_q', 'S_y', 'apsd'):
        assert np.array_equal(outs['one'][key], outs['two'][key])
        assert np.allclose(outs['rad'][key], outs['one'][key], rtol=1e-15, atol=0)
    assert np.allclose(outs['one']['S_q'][:, 0, 0], 2.0e-6, rtol=0, atol=0)


@pytest.mark.parametrize('unit,factor', [('Hz', TWO_PI), ('rad/s', 1.0)])
def test_frequency_grid_unit(tmp_path, unit, factor):
    """frequency.unit Hz: the grid numbers are f (Hz) and the kernel is
    evaluated at omega = 2 pi f; unit rad/s: they are omega. Both axes are
    stored (f_hz = omega_rad_s/(2 pi)); a Hz grid past 1e3/(2 pi) Hz on the
    seed (verified to 1e3 rad/s) flags the points above it."""
    d = doc(frequency=dict(unit=unit, min=1.0e-2, max=1.0e+3, n_points=6, spacing='log'))
    out = tmp_path/'out'
    assert run_noise.main([str(write(tmp_path, d)), '--output-dir', str(out)]) == 0
    z = np.load(out/'spectra.npz')
    grid = np.geomspace(1.0e-2, 1.0e+3, 6)
    omega = factor*grid
    assert np.allclose(z['omega_rad_s'], omega, rtol=1e-15, atol=0)
    assert np.allclose(z['f_hz'], omega/TWO_PI, rtol=1e-15, atol=0)
    assert np.array_equal(z['above_verified_band'], omega > 1.0e+3)
    assert z['above_verified_band'].sum() == (1 if unit == 'Hz' else 0)
    man = json.loads((out/'manifest.json').read_text())
    assert man['frequency']['unit'] == unit
    assert man['frequency']['omega_rad_s_range'] == pytest.approx([omega[0], omega[-1]],
                                                                  rel=1e-15)


def test_linear_frequency_grid(tmp_path):
    d = doc(frequency=dict(unit='Hz', min=1.0e-1, max=1.0e+1, n_points=5, spacing='linear'))
    out = tmp_path/'out'
    assert run_noise.main([str(write(tmp_path, d)), '--output-dir', str(out)]) == 0
    z = np.load(out/'spectra.npz')
    assert np.allclose(z['f_hz'], np.linspace(0.1, 10.0, 5), rtol=1e-15, atol=0)


# ------------------------------------------------------------ the hashes

def _hashes(tmp_path, d, name='h.yaml'):
    case = config.load_noise_sim(write(tmp_path, d, name))
    return case['physics_sha256'], case['sha256']


def _canonical_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


PHYSICS_CHANGES = [
    ('source_level', lambda d: _set(['source_csd', 'level'], 2.0e-6)(d)),
    ('source_unit_per', lambda d: _set(['source_csd', 'unit', 'per'], 'rad/s')(d)),
    ('source_unit_sides', lambda d: _set(['source_csd', 'unit', 'sides'], 'two')(d)),
    ('source_kind', lambda d: _set(['source_csd'], {'kind': 'lowpass', 'unit': {
        'per': 'Hz', 'sides': 'one'}, 'level': 1.0e-6, 'corner_hz': 1.0})(d)),
    ('detector_noise_level', lambda d: _set(['detector_noise', 'levels', 'd'], 2.0e-9)(d)),
    ('detector_noise_unit', lambda d: _set(['detector_noise', 'unit', 'sides'], 'two')(d)),
    ('mode_unit', lambda d: _set(['modes', 0, 'terms', 0, 'unit'], '1/cm')(d)),
    ('mode_shape', lambda d: _set(['modes', 0, 'terms', 0, 'shape'],
                                  {'kind': 'window', 'x_lo_cm': 0.0, 'x_hi_cm': 50.0})(d)),
    ('detector_normalization', lambda d: _set(['detectors', 0, 'normalization'], 'own')(d)),
    ('detector_electronics', lambda d: _set(['detectors', 0, 'electronics'],
                                            {'time_constant_s': 1.0e-3})(d)),
    ('frequency_grid', lambda d: _set(['frequency', 'n_points'], 6)(d)),
    ('base_case', lambda d: _set(['base_case'], str(FLOW_1G))(d)),
]
NAME_ONLY_CHANGES = [
    ('case_name', lambda d: _set(['name'], 'other')(d)),
    ('mode_name', lambda d: _set(['modes', 0, 'name'], 'B')(d)),
    ('mode_description', lambda d: _set(['modes', 0, 'description'], 'words')(d)),
    ('detector_description', lambda d: _set(['detectors', 0, 'description'], 'words')(d)),
    ('outputs_dir', lambda d: _set(['outputs', 'dir'], '00runs/noise/elsewhere')(d)),
    ('verification', lambda d: _set(['verification'], {'max_backward_error': 1.0e-9})(d)),
]


def _hash_doc():
    d = doc()
    d['detector_noise'] = {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                           'levels': {'d': 1.0e-9}}
    return d


@pytest.mark.parametrize('cid,edit', PHYSICS_CHANGES, ids=[c[0] for c in PHYSICS_CHANGES])
def test_physics_and_case_sha256_cover_the_physics(tmp_path, cid, edit):
    """A change of the source CSD (level, unit, kind), the detector noise,
    a mode, a detector, the grid or the base case changes both physics_sha256
    and case_sha256."""
    p0, c0 = _hashes(tmp_path, _hash_doc(), 'a.yaml')
    p1, c1 = _hashes(tmp_path, edit(_hash_doc()), 'b.yaml')
    assert p1 != p0 and c1 != c0


@pytest.mark.parametrize('cid,edit', NAME_ONLY_CHANGES, ids=[c[0] for c in NAME_ONLY_CHANGES])
def test_names_outputs_and_verification_change_only_case_sha256(tmp_path, cid, edit):
    """Names, descriptions, the output directory and the verification
    override are not physics: physics_sha256 stays, case_sha256 changes."""
    p0, c0 = _hashes(tmp_path, _hash_doc(), 'a.yaml')
    p1, c1 = _hashes(tmp_path, edit(_hash_doc()), 'b.yaml')
    assert p1 == p0 and c1 != c0


def test_case_sha256_is_the_hash_of_the_resolved_config(tmp_path):
    """case_sha256 = sha256 of the canonical JSON of the resolved config,
    which embeds the base case's resolved config, sha256 and physics
    sha256; the hashes do not depend on where the YAML lives (a relative
    and an absolute base_case path give the same physics hash)."""
    case = config.load_noise_sim(NOISE_DIR/'flowing_slab_1g_windows.yaml')
    assert case['sha256'] == _canonical_sha(case['resolved_config'])
    rb = case['resolved_config']['base_case']
    base = config.load_case(FLOW_1G)
    assert rb['sha256'] == base['sha256'] and rb['physics_sha256'] == base['physics_sha256']
    assert rb['resolved_config'] == base['resolved_config']
    d = yaml.safe_load((NOISE_DIR/'flowing_slab_1g_windows.yaml').read_text())
    d['base_case'] = str(FLOW_1G)
    other = load(tmp_path, d)
    assert other['physics_sha256'] == case['physics_sha256']
    assert other['base_case_path'] == case['base_case_path'] == str(FLOW_1G.resolve())


def test_detector_noise_order_in_yaml_does_not_change_the_physics(tmp_path):
    d1 = doc()
    d1['detectors'] = [dict(name=n, kind='uniform', normalization='absolute') for n in ('a', 'b')]
    d2 = copy.deepcopy(d1)
    d1['detector_noise'] = {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                            'levels': {'a': 1.0e-9, 'b': 2.0e-9}}
    d2['detector_noise'] = {'kind': 'white', 'unit': {'per': 'Hz', 'sides': 'one'},
                            'levels': {'b': 2.0e-9, 'a': 1.0e-9}}
    assert _hashes(tmp_path, d1, 'a.yaml') == _hashes(tmp_path, d2, 'b.yaml')
