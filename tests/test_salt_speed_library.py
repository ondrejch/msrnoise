"""Tests of scripts/salt_speed_library.py as a part of scripts/salt_speed_model.py.

What the library calculates is tested through the script, in test_salt_speed_model.py, against values of that file.
Here: the scripts need no part of the package but those listed, the integration rules that are used when none are
given, and the words of comments and texts.
"""
import hashlib
import importlib.util
import io
import math
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [ROOT/'scripts'/'salt_speed_library.py', ROOT/'scripts'/'salt_speed_model.py']
PARTS = ('detector', 'flowing', 'literature', 'mesh', 'modal', 'noise_field', 'noise_sim', 'operators',
         'perturbations', 'reference', 'spectra', 'synthesis', 'transport')
# a run of tests in which every other part of the package is missing
CHILD = f'''
import sys

class Missing:
    def find_spec(name, path=None, target=None):
        if name.startswith('msrnoise.') and name.removeprefix('msrnoise.') not in {PARTS!r}:
            raise ImportError('left out: ' + name)

sys.meta_path.insert(0, Missing)
try:
    import msrnoise.config
except ImportError as exc:
    print(exc)
import pytest
sys.exit(pytest.main(sys.argv[1:]))
'''


@pytest.fixture(scope='module')
def lib():
    spec = importlib.util.spec_from_file_location('salt_speed_library_under_test', SCRIPTS[0])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module                                # the library looks itself up there
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_the_quick_version_without_the_rest_of_the_package(tmp_path):
    """The tiny model of the other file, by one process and by two, with its guard of the random numbers."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT/'src'), os.environ.get('PYTHONPATH', '')]))
    tests = [f'{ROOT}/tests/test_salt_speed_model.py::test_{name}' for name in (
        'files_are_equal_for_one_and_two_processes', 'settings_are_written_last')]
    r = subprocess.run([sys.executable, '-c', CHILD, *tests, '-q', '-p', 'no:cacheprovider',
                        f'--basetemp={tmp_path}/run'], capture_output=True, text=True, env=env, cwd=ROOT, timeout=300)
    assert r.returncode == 0 and '2 passed' in r.stdout, r.stdout[-3000:] + r.stderr[-1000:]
    assert 'left out: msrnoise.config' in r.stdout


def small_table(lib):
    """Invented responses of two detectors at three frequencies, smooth in 1/u."""
    table = lib.FactorTable([0.2, 0.5, 1.1], [0.5, 2.0])
    w, z = table.omega[:, None, None], np.array([10.0, 60.0])
    table.z[...] = np.exp(-1j*w*z*table.v[None, :, None])
    return table


def test_the_rules_that_are_used_when_none_are_given(lib):
    """1388 and 924 equal panels with four nodes each, or twice as many; with a function, what it returns."""
    q = lib.BinPosterior(small_table(lib))
    for refined, factor in ((False, 1), (True, 2)):
        for rule, panels, lo, hi in zip(q.rules[refined], (1388, 924), (10.0, 0.1), (40.0, 10.0), strict=True):
            edges = np.linspace(math.log(lo), math.log(hi), panels*factor + 1)
            assert np.allclose(rule['edges'], edges, rtol=0.0, atol=1e-12)
            x, w = (rule[k].reshape(-1, 4) for k in 'xw')
            middle, half = 0.5*(edges[1:] + edges[:-1])[:, None], 0.5*(edges[1] - edges[0])
            a, b = math.sqrt(3/7 - 2/7*math.sqrt(6/5)), math.sqrt(3/7 + 2/7*math.sqrt(6/5))
            assert np.allclose(x, middle + half*np.array([-b, -a, a, b]), rtol=0.0, atol=1e-12)
            v, u = (18 + math.sqrt(30))/36, (18 - math.sqrt(30))/36
            assert np.allclose(w, half*np.array([u, v, v, u]), rtol=1e-9, atol=0.0)
    assert not q.checked
    given = {r: tuple(lib.composite_rule(rule['lo'], rule['hi'], 5 + r) for rule in q.rules[False]) for r in (0, 1)}
    other = lib.BinPosterior(small_table(lib), rules=given.get)
    assert other.checked and all(other.rules[r] is given[r] for r in (0, 1))


@pytest.mark.parametrize('path', SCRIPTS, ids=lambda p: p.stem)
def test_comments_and_texts_are_in_plain_words(path):
    """No labels of a kind that only the authors know: capitals with numbers but for the channels, or commits."""
    kinds = {tokenize.COMMENT, tokenize.STRING, getattr(tokenize, 'FSTRING_MIDDLE', tokenize.STRING)}
    with path.open('rb') as f:
        texts = [re.sub(r'# noqa: \w+', '', t.string) for t in tokenize.tokenize(f.readline) if t.type in kinds]
    assert len(texts) > 50
    found = [w for t in texts for w in re.findall(r'\b[A-Z]+-?\d\w*|\b[A-Z]{2,}-[A-Z]*\d\w*|\bp\d+[a-z]\w*', t)]
    assert set(found) <= {'C1', 'C2', 'C3'}
    commits = [w for t in texts for w in re.findall(r'\b[0-9a-f]{7,40}\b', t) if re.search('[a-f]', w)]
    assert commits == [] and not re.search(r'(?i)\b(private|internal|unpublished)\b', ' '.join(texts))


#: SHA-256 of the numbers written in each script (all numeric tokens of the code in their order, joined by blanks) as of
#: the run whose intervals the paper gives. Comments and texts may change; a changed number is another calculation.
NUMBERS = {'library': '10ad9749f20cd05397fd6f258eba123dae08c5d9592139a080069055311e9b81',
           'model': 'c966e8f8cb3f8e8012aeae802ff35aeda8dde23d9fc073080f3ebd4f04e36571',
           'numbers': 'ead339f5941659d849c9dcb15a1c0ab4ddeb597fbf4244611efcfd69418e4457'}


@pytest.mark.parametrize('name', NUMBERS)
def test_the_numbers_in_the_code_are_unchanged(name):
    code = (ROOT/'scripts'/f'salt_speed_{name}.py').read_bytes()
    numbers = [t.string for t in tokenize.tokenize(io.BytesIO(code).readline) if t.type == tokenize.NUMBER]
    assert len(numbers) > 250
    assert hashlib.sha256(' '.join(numbers).encode()).hexdigest() == NUMBERS[name]
