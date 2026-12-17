"""run_case and run_tfm exit 2, never 1, on any unexpected exception
(TASK-20261007-03 item 2), as run_noise and run_benchmark do.

Exit 1 is the gate-failure code (outputs written, ``verification_passed:
false``). Until this card an exception outside the caught tuples
propagated out of ``main()``: the interpreter printed a traceback and the
process exited 1, so a crash read as a failed gate. Now every
``Exception`` gives exit 2 with ``case failed: <Type>: <message>`` (run_case)
or ``tfm case failed: <Type>: <message>`` (run_tfm) on stderr and no
manifest; the known classes keep their message without the type name; a
``BaseException`` that is not an ``Exception`` (KeyboardInterrupt,
SystemExit) still propagates.

E1-E8 of the card; E7's existing gate-failure tests stay unchanged
(tests/test_review_workflow.py, tests/test_tfm_c_p3.py, tests/test_tfm_c_p5.py);
the stub-result tests below add a fast exit-0/exit-1 check of main's last
line.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import msrnoise
from msrnoise import config
from msrnoise.workflows import run_case, run_tfm

PYPATH = str(Path(msrnoise.__file__).resolve().parents[1])
CLIS = {'run_case': (run_case, 'case failed: '), 'run_tfm': (run_tfm, 'tfm case failed: ')}


class Boom(Exception):
    """An exception class no workflow knows."""


def _raiser(exc):
    def run(*args, **kwargs):
        raise exc
    return run


def _main(mod, tmp_path, name='x.yaml'):
    out = tmp_path / 'out'
    return mod.main([str(tmp_path / name), '--output-dir', str(out)]), out


# ------------------------------------------------------------------ E1, E2

E1_EXC = [TypeError('injected'), KeyError('k'), IndexError('i'), AttributeError('a'),
          LookupError('l'), Boom('b')]
E2_EXC = [TypeError('injected'), IndexError('i'), AttributeError('a'), LookupError('l'),
          Boom('b')]


@pytest.mark.parametrize('exc', E1_EXC, ids=lambda e: type(e).__name__)
def test_e1_run_case_unexpected_exception_exits_2_with_its_type(tmp_path, monkeypatch, capsys,
                                                                exc):
    """E1. run raising an exception outside run_case's known tuple: main
    returns 2, stderr is exactly ``case failed: <Type>: <message>``, stdout
    is empty and no output directory exists."""
    monkeypatch.setattr(run_case, 'run', _raiser(exc))
    rc, out = _main(run_case, tmp_path)
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.err == f'case failed: {type(exc).__name__}: {exc}\n'
    assert cap.out == ''
    assert not out.exists()


def test_e1_message_type_name_then_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_case, 'run', _raiser(TypeError('injected')))
    assert _main(run_case, tmp_path)[0] == 2
    assert 'case failed: TypeError: injected' in capsys.readouterr().err


@pytest.mark.parametrize('exc', E2_EXC, ids=lambda e: type(e).__name__)
def test_e2_run_tfm_unexpected_exception_exits_2_with_its_type(tmp_path, monkeypatch, capsys,
                                                               exc):
    """E2. The same for run_tfm."""
    monkeypatch.setattr(run_tfm, 'run', _raiser(exc))
    rc, out = _main(run_tfm, tmp_path)
    cap = capsys.readouterr()
    assert rc == 2
    assert cap.err == f'tfm case failed: {type(exc).__name__}: {exc}\n'
    assert cap.out == ''
    assert not out.exists()


def test_e2_run_tfm_key_error_keeps_the_known_message(tmp_path, monkeypatch, capsys):
    """E2. KeyError is in run_tfm's known tuple: its message keeps the old
    form, without the type name."""
    monkeypatch.setattr(run_tfm, 'run', _raiser(KeyError('k')))
    rc, out = _main(run_tfm, tmp_path)
    assert rc == 2
    assert capsys.readouterr().err == "tfm case failed: 'k'\n"
    assert not out.exists()


# ---------------------------------------------------------------------- E3

def _stub_case(tmp_path, kind):
    """A result that the real write_outputs takes up to resolved_config.json,
    whose resolved config is not JSON-serializable (json.dumps raises
    TypeError after the output directory and its lock exist)."""
    case = {'name': 'stub', 'outputs': {'dir': str(tmp_path / 'default_out')},
            'resolved_config': {'not_json': object()}, 'sha256': '0' * 64,
            'physics_sha256': '1' * 64, 'verification': {}}
    if kind == 'run_tfm':
        case['source_kind'] = 'manufactured'
    return {'case': case}


@pytest.mark.parametrize('cli', sorted(CLIS))
def test_e3_exception_inside_write_outputs_exits_2_without_manifest(tmp_path, monkeypatch,
                                                                    capsys, cli):
    """E3. The TypeError is raised inside the real write_outputs (after the
    directory and its lock exist): exit 2 with the type name, no
    manifest.json, the lock released."""
    mod, prefix = CLIS[cli]
    monkeypatch.setattr(mod, 'run', lambda path: _stub_case(tmp_path, cli))
    rc, out = _main(mod, tmp_path)
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith(f'{prefix}TypeError: ') and 'JSON serializable' in err, err
    assert out.is_dir()                    # write_outputs got as far as the directory
    assert not (out / 'manifest.json').exists()
    assert not (out / 'manifest.json.tmp').exists()
    assert not (out / '.writing').exists()


@pytest.mark.parametrize('cli', sorted(CLIS))
def test_e3_write_outputs_raising_type_error_exits_2(tmp_path, monkeypatch, capsys, cli):
    """E3. run returns a stub and write_outputs itself raises TypeError."""
    mod, prefix = CLIS[cli]
    monkeypatch.setattr(mod, 'run', lambda path: {'case': {}})
    monkeypatch.setattr(mod, 'write_outputs', _raiser(TypeError('in write_outputs')))
    rc, out = _main(mod, tmp_path)
    assert rc == 2
    assert capsys.readouterr().err == f'{prefix}TypeError: in write_outputs\n'
    assert not (out / 'manifest.json').exists()


# ---------------------------------------------------------------------- E4

@pytest.mark.parametrize('cli', sorted(CLIS))
@pytest.mark.parametrize('exc', [KeyboardInterrupt(), SystemExit(7), GeneratorExit()],
                         ids=lambda e: type(e).__name__)
def test_e4_base_exceptions_propagate(tmp_path, monkeypatch, cli, exc):
    """E4. A BaseException that is not an Exception, raised by run,
    propagates out of main (it is not turned into exit 2)."""
    mod, _ = CLIS[cli]
    monkeypatch.setattr(mod, 'run', _raiser(exc))
    with pytest.raises(type(exc)) as info:
        _main(mod, tmp_path)
    if isinstance(exc, SystemExit):
        assert info.value.code == 7


# ---------------------------------------------------------------------- E5

CHILD = '''
import sys
from msrnoise.workflows import {mod} as m

def run(*args, **kwargs):
    raise TypeError('injected')

m.run = run
sys.exit(m.main([sys.argv[1], '--output-dir', sys.argv[2]]))
'''


@pytest.mark.parametrize('cli', sorted(CLIS))
def test_e5_process_exit_status_is_2(tmp_path, cli):
    """E5. The interpreter's exit status: a child that injects the TypeError
    and calls sys.exit(main([...])) exits 2 (before: 1, the traceback
    exit), with the message on stderr and no traceback, and no output
    directory."""
    _, prefix = CLIS[cli]
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['PYTHONPATH'] = PYPATH
    out = tmp_path / 'out'
    p = subprocess.run([sys.executable, '-c', CHILD.format(mod=cli), str(tmp_path / 'x.yaml'),
                        str(out)], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=300)
    assert p.returncode == 2, p.stderr
    assert p.stderr == f'{prefix}TypeError: injected\n'
    assert 'Traceback' not in p.stderr
    assert not out.exists()


# ---------------------------------------------------------------------- E6

@pytest.mark.parametrize('cli', sorted(CLIS))
def test_e6_known_classes_keep_their_message(tmp_path, capsys, cli):
    """E6. A ConfigError (missing case file) prints the known message,
    without a type-name prefix, and exits 2."""
    mod, prefix = CLIS[cli]
    missing = tmp_path / 'missing.yaml'
    loader = config.load_case if cli == 'run_case' else config.load_tfm_case
    with pytest.raises(config.ConfigError) as info:
        loader(missing)
    rc, out = _main(mod, tmp_path, 'missing.yaml')
    err = capsys.readouterr().err
    assert rc == 2
    assert err == f'{prefix}{info.value}\n'
    assert not err.startswith(f'{prefix}ConfigError:')
    assert not out.exists()


KNOWN = {'run_case': [ValueError('v'), ArithmeticError('a'), ZeroDivisionError('z'),
                      OSError('o'), FileNotFoundError('f'), RuntimeError('r'),
                      np.linalg.LinAlgError('l'), config.ConfigError('c')],
         'run_tfm': [ValueError('v'), ArithmeticError('a'), OSError('o'), RuntimeError('r'),
                     KeyError('k'), config.ConfigError('c'), np.linalg.LinAlgError('l')]}


@pytest.mark.parametrize('cli, exc', [(c, e) for c in sorted(KNOWN) for e in KNOWN[c]],
                         ids=lambda x: x if isinstance(x, str) else type(x).__name__)
def test_e6_every_known_class_keeps_the_old_message(tmp_path, monkeypatch, capsys, cli, exc):
    """E6. Each class of the known tuples (and subclasses such as
    numpy.linalg.LinAlgError, a ValueError) gives ``<prefix><message>``,
    exit 2."""
    mod, prefix = CLIS[cli]
    monkeypatch.setattr(mod, 'run', _raiser(exc))
    rc, _ = _main(mod, tmp_path)
    assert rc == 2
    assert capsys.readouterr().err == f'{prefix}{exc}\n'


def test_e6_run_tfm_data_error_keeps_the_old_message(tmp_path, monkeypatch, capsys):
    from msrnoise.tfm.layout import TFMDataError
    monkeypatch.setattr(run_tfm, 'run', _raiser(TFMDataError('refused')))
    assert _main(run_tfm, tmp_path)[0] == 2
    assert capsys.readouterr().err == 'tfm case failed: refused\n'


# ---------------------------------------------------------------------- E7

def _gate_stub(cli, passed):
    if cli == 'run_case':
        return {'case': {'name': 'stub', 'verification': {'rtol': 1.0e-8,
                                                          'max_backward_error': 1.0e-12}},
                'max_rel_err': 0.0 if passed else 1.0, 'backward_error': np.zeros(2),
                'max_relative_flux_amplitude': 0.0}
    return {'case': {'name': 'stub', 'source_kind': 'manufactured'},
            'gates': {'g': {'pass': passed, 'max_rel': 0.0 if passed else 1.0}},
            'passed': passed}


@pytest.mark.parametrize('cli', sorted(CLIS))
@pytest.mark.parametrize('passed, code', [(True, 0), (False, 1)])
def test_e7_gate_outcome_is_still_exit_0_or_1(tmp_path, monkeypatch, capsys, cli, passed,
                                              code):
    """E7 (fast form). A run that completes and writes its outputs exits 0
    on a passed gate and 1 on a failed one; the catch-all does not touch
    that path."""
    mod, _ = CLIS[cli]
    monkeypatch.setattr(mod, 'run', lambda path: _gate_stub(cli, passed))
    monkeypatch.setattr(mod, 'write_outputs', lambda result, out=None: tmp_path / 'm.json')
    assert _main(mod, tmp_path)[0] == code
    cap = capsys.readouterr()
    assert cap.err == '' and 'm.json' in cap.out


# ---------------------------------------------------------------------- E8

@pytest.mark.parametrize('columns', ['200', '80', '60', '45', '30', '20'])
def test_e8_run_case_help_states_the_exit_codes(monkeypatch, capsys, columns):
    """E8. ``run_case --help`` contains ``2 invalid execution`` on one line
    at any terminal width (and the codes 0 and 1)."""
    monkeypatch.setenv('COLUMNS', columns)
    with pytest.raises(SystemExit) as info:
        run_case.main(['--help'])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert '2 invalid execution' in out
    assert '0 pass' in out and '1 verification failure' in out


def test_e8_run_tfm_help_keeps_its_exit_codes(monkeypatch, capsys):
    """run_tfm's description is unchanged: it states the three codes."""
    monkeypatch.setenv('COLUMNS', '200')
    with pytest.raises(SystemExit):
        run_tfm.main(['--help'])
    out = ' '.join(capsys.readouterr().out.split())
    assert '(exit 0 pass, 1 verification failure, 2 invalid execution)' in out
