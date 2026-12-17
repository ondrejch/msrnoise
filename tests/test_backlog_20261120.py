"""TASK-20261120-01 H1: (I1) the overflow bound of
noise_field.check_cell_covariance (rule R2, b_n = DBL_MAX/(4n), NRH 47) and
(I2) the refusal of YAML 1.1 octal, hexadecimal, binary, base-60 and
underscore numbers by config._UniqueLoader (yaml.safe_load unchanged)."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from msrnoise import config, noise_field as nf

ROOT = Path(__file__).resolve().parents[1]
DBL_MAX = float(np.finfo(float).max)


# ---- I1 -------------------------------------------------------------------

def _stack(*mats):
    return np.array(mats, dtype=complex)


def test_cov_planner_matrix_refused_with_index():
    big = 1.7e308
    m = [[big, 1e308], [1e308, -1e308]]
    with pytest.raises(ValueError, match=r'must be bounded.*frequency index 0'):
        nf.check_cell_covariance(_stack(m))


def test_cov_bound_precedes_hermitian_and_psd_tests():
    # over-bound and non-Hermitian: the bound message must come first
    with pytest.raises(ValueError, match='must be bounded'):
        nf.check_cell_covariance(_stack([[1.7e308, 0.0], [1e308, 1e308]]))
    # over-bound and indefinite
    with pytest.raises(ValueError, match='must be bounded'):
        nf.check_cell_covariance(_stack([[1e308, 0.0], [0.0, -1e308]]))


def test_cov_three_frequencies_names_smallest_over_bound_index():
    ok = np.eye(2)
    bad = np.eye(2)*1.7e308
    with pytest.raises(ValueError, match=r'must be bounded \(frequency index 1:'):
        nf.check_cell_covariance(_stack(ok, bad, bad))
    with pytest.raises(ValueError, match=r'must be bounded \(frequency index 1:'):
        nf.check_cell_covariance(_stack(ok, bad, ok))


@pytest.mark.parametrize('n', [2, 3, 5])
def test_cov_exactly_bound_accepted_just_above_refused(n):
    b = DBL_MAX/(4*n)
    out = nf.check_cell_covariance(_stack(np.eye(n)*b, np.eye(n)*b))
    assert out.shape == (2, n, n)
    with pytest.raises(ValueError, match='must be bounded'):
        nf.check_cell_covariance(_stack(np.eye(n)*(b*1.01)))


def test_cov_bound_uses_matrix_order_not_one():
    # 1.5 b_2 is within DBL_MAX/4 (m = 1) but over b_2
    with pytest.raises(ValueError, match='must be bounded'):
        nf.check_cell_covariance(_stack(np.eye(2)*(1.5*(DBL_MAX/8))))
    # and an imaginary part counts through the modulus
    a = np.zeros((2, 2), complex)
    a[0, 1] = 1.5j*(DBL_MAX/8)
    a[1, 0] = -1.5j*(DBL_MAX/8)
    a[0, 0] = a[1, 1] = 1.5*(DBL_MAX/8)
    with pytest.raises(ValueError, match='must be bounded'):
        nf.check_cell_covariance(_stack(a))


def test_cov_bound_imaginary_only_through_modulus():
    # real and imaginary parts are each 0.75 b_2; only the modulus (1.06 b_2) is over
    b2 = DBL_MAX/8
    a = np.eye(2, dtype=complex)
    a[0, 1] = (0.75+0.75j)*b2
    a[1, 0] = np.conj(a[0, 1])
    with pytest.raises(ValueError, match='must be bounded'):
        nf.check_cell_covariance(_stack(a))


@pytest.mark.parametrize('bad', [complex(np.inf, 0), complex(0, np.inf), complex(np.inf, np.inf)])
def test_cov_inf_entry_reports_finite_first(bad):
    a = np.eye(2, dtype=complex)
    a[0, 1] = bad
    a[1, 0] = np.conj(bad)
    with pytest.raises(ValueError, match='must be finite'):
        nf.check_cell_covariance(_stack(a))


def test_cov_ordinary_still_accepted():
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert np.array_equal(nf.check_cell_covariance(_stack(a)), a[None].astype(complex))


# ---- I2 -------------------------------------------------------------------

REFUSED = ['010', '0x1A', '0b101', '1:30', '1_000', '1_000.5', '1:30.5', '-010', '+0x1A']


def _load(tmp_path, text):
    p = tmp_path/'c.yaml'
    p.write_text(text)
    return p, config.load_yaml(p)


@pytest.mark.parametrize('tok', REFUSED)
@pytest.mark.parametrize('shape', ['top', 'nested', 'seq', 'flowseq', 'key', 'deepseq'])
def test_refused_forms(tmp_path, tok, shape):
    text = {'top': f'a: {tok}\n',
            'nested': f'x:\n  y:\n    z: {tok}\n',
            'seq': f'x:\n  - 1\n  - {tok}\n',
            'flowseq': f'x: [1, {tok}]\n',
            'key': f'a: 1\n{tok}: v\n',
            'deepseq': f'x:\n  - k:\n      - {tok}\n'}[shape]
    line = len(text.splitlines()) if shape in ('top', 'nested', 'seq', 'deepseq') else None
    if shape == 'key':
        line = 2
    if shape == 'flowseq':
        line = 1
    p = tmp_path/'c.yaml'
    p.write_text(text)
    with pytest.raises(config.ConfigError) as ei:
        config.load_yaml(p)
    msg = str(ei.value)
    assert repr(tok) in msg and str(p) in msg
    assert f'line {line}' in msg


def test_explicit_int_tag_refused(tmp_path):
    p = tmp_path/'c.yaml'
    p.write_text('a: !!int "010"\n')
    with pytest.raises(config.ConfigError, match='010'):
        config.load_yaml(p)


@pytest.mark.parametrize('text', ['1:30', '1_0.5'])
def test_explicit_float_tag_refused(tmp_path, text):
    """V29, V29b: an explicit quoted ``!!float`` holding ':' or '_' is refused
    by name (the plain form is covered above)."""
    p = tmp_path/'c.yaml'
    p.write_text(f'a: !!float "{text}"\n')
    with pytest.raises(config.ConfigError, match=text):
        config.load_yaml(p)


def test_explicit_float_tag_decimal_loads(tmp_path):
    p = tmp_path/'c.yaml'
    p.write_text('a: !!float "1.5"\n')
    assert config.load_yaml(p) == {'a': 1.5}


def test_error_is_config_error_subclass_raised_directly():
    with pytest.raises(config.ConfigError, match="'010'"):
        yaml.load('a: 010', Loader=config._UniqueLoader)


def test_yaml_safe_load_unchanged():
    assert yaml.safe_load('a: 010') == {'a': 8}
    assert yaml.safe_load('a: 0x1A') == {'a': 26}
    assert yaml.safe_load('a: 1:30') == {'a': 90}
    assert yaml.safe_load('a: 1_000') == {'a': 1000}
    assert yaml.safe_load('a: 1:30.5') == {'a': 90.5}


def test_decimal_forms_unchanged(tmp_path):
    _, d = _load(tmp_path, 'a: 0\nb: -0\nc: +5\nd: 10\ne: 1.0e+3\nf: -2.5\n'
                           'g: .inf\nh: "010"\ni: 0o17\nj: -.inf\nk: .nan\n'
                           'l: "1_000"\nm: 1:x\n')
    for k, v in dict(a=0, b=0, c=5, d=10, h='010', i='0o17', l='1_000', m='1:x').items():
        assert d[k] == v and type(d[k]) is type(v), k
    assert d['e'] == 1000.0 and type(d['e']) is float
    assert d['f'] == -2.5 and type(d['f']) is float
    assert d['g'] == math.inf and d['j'] == -math.inf and math.isnan(d['k'])


def _same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(type(k) is type(j) for k, j in zip(a, b)) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return type(a) is type(b) and a == b


def test_shipped_yaml_loads_as_safe_load_with_equal_types():
    files = sorted((ROOT/'configs').rglob('*.yaml'))
    assert files
    for f in files:
        assert _same(config.load_yaml(f), yaml.safe_load(f.read_text())), f


def test_cli_exit_2_with_path_and_line(tmp_path):
    src = (ROOT/'configs/cases/t1_infinite_medium_1g.yaml').read_text()
    assert '    n_points: 61\n' in src
    bad = src.replace('    n_points: 61\n', '    n_points: 010\n')
    line = bad.splitlines().index('    n_points: 010') + 1
    case = tmp_path/'bad.yaml'
    case.write_text(bad)
    out = tmp_path/'out'
    r = subprocess.run([sys.executable, '-m', 'msrnoise.workflows.run_case', str(case),
                        '--output-dir', str(out)], capture_output=True, text=True,
                       env={k: v for k, v in __import__('os').environ.items()
                            if not k.startswith('GIT_')})
    assert r.returncode == 2, r.stderr
    assert str(case) in r.stderr and f'line {line}' in r.stderr and "'010'" in r.stderr
    assert not (out/'manifest.json').exists()
