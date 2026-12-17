"""TASK-20261011-01 H6 (backlog card: run_tfm and the TFM case loader).

Expected behaviour restated from the card's H6 section and its triage rows
(B85, B91, B92, B95, B127), never read from the implementer's notes:

* B91: a ``reporting.cross_mesh.operator`` kernel policy whose last form is
  binned (``binned``, ``binned_moment``, ``binned_shift``) is refused at
  load (ConfigError, run_tfm exit 2 before any input is opened) with rule
  3b's message prefixed ``reporting.cross_mesh:``, whether the cross mesh
  is bound by ``reporting.cross_mesh.fixed_source`` or by a
  ``source.fixed_source`` on the cross mesh. The cross check runs after the
  primary and the variants and after every other load-time refusal; an
  unbound cross policy with a binned form keeps the cross binding rule's
  message; the default bound policy (``binned_moment>two_moment``) and any
  bound policy that does not end in a binned form still load.
* B92 (run_tfm, as H2's B92): the exit code is computed inside the main
  try; a failure while printing the summary writes ``tfm case summary
  failed: <Type>: <message>`` on stderr and keeps the code (0 or 1); a
  failure while computing the code exits 2 (``tfm case failed: ...``);
  normal stdout is the base commit's summary, byte for byte.
* B95 (run_tfm): ``repo_state`` runs every git query with
  ``--no-optional-locks`` and an environment without ``GIT_*`` except
  ``GIT_CEILING_DIRECTORIES`` (which can only stop the repository search):
  an exported GIT_DIR, work-tree, index, object or common-dir variable
  pointing at a sentinel repository does not redirect it, and ``git
  status`` never rewrites the index.
* B127: ``head`` is None, with a ``note``, when ``git rev-parse HEAD``
  exits non-zero (a repository without commits); a checkout with a commit
  records its HEAD and no note.
* B147: ``dirty`` is None, with a ``note``, when its ``git status`` query
  fails (a failure must not read as a clean checkout); the counts that
  query feeds are None too, and a failure of only the untracked query
  leaves ``dirty`` and ``n_modified_tracked`` recorded.

B85 (the no-binding text of an exports case, V19) is asserted in
tests/test_tfm_c_p3.py beside the bound exports run.

Git: every git process started here gets an environment without any
``GIT_*`` key (``_clean_env``), and every inherited ``GIT_*`` variable is
removed from os.environ for each test; the B95 tests then export sentinel
variables on purpose, always pointing at a repository under their own
``tmp_path`` (never the real repository), and check that the sentinel and
the real repository's HEAD and refs are unchanged.
"""
from __future__ import annotations

import builtins
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from msrnoise import config
from msrnoise.tfm import validate as tfm_validate
from msrnoise.workflows import run_tfm

ROOT = Path(__file__).resolve().parents[1]
CASE_V5 = ROOT / 'configs' / 'tfm' / 'v5_fv_manufactured_1g.yaml'
GIT_CFG = ['-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c',
           'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null', '-c',
           'init.defaultBranch=master']

needs_git = pytest.mark.skipif(shutil.which('git') is None, reason='git not available')


def _clean_env():
    """os.environ without any GIT_* key."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch):
    """Every GIT_* variable removed (AGENTS.md, Validation Guidance)."""
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key)


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


# ============================================== B91: cross-mesh policy ending binned

LAST_MSG = ('a kernel policy must end in a form available on every element (an '
            'eigenvalue-moment form, instantaneous or exact)')
# bound cross policies whose last form is binned (refused) and not (loaded)
ENDS_BINNED = ['binned', 'binned_moment', 'binned_shift', 'two_moment>binned',
               'binned_moment>binned_shift', 'exact>binned_moment',
               'binned_moment>two_moment>binned']
ENDS_OTHER = ['binned_moment>two_moment', 'binned>gamma', 'binned_shift>binned_moment>exponential',
              'binned>instantaneous', 'binned_moment>exact', 'two_moment', 'exponential']


def exports_case(*, cross_policy=None, bind='cross', primary=None, variants=None,
                 source_fs_mesh=None):
    """A loader-only exports case (dummy relative pins: the loader opens no
    input) on source mesh A with the cross mesh R1. ``bind``: 'cross'
    (reporting.cross_mesh.fixed_source), 'source' (source.fixed_source on
    the cross mesh R1) or None (no binding on R1). ``source_fs_mesh`` adds a
    source.fixed_source on that mesh (with ``bind`` 'cross' only)."""
    d = {'name': 'b91_cross_policy',
         'source': {'kind': 'exports', 'mesh': 'A',
                    'replicas': [{'id': 'r1', 'path': 'r1', 'sha256': '1' * 64},
                                 {'id': 'r2', 'path': 'r2', 'sha256': '2' * 64}],
                    'gate_records': [{'id': 'g3', 'path': 'g3.json', 'sha256': '3' * 64}]},
         'frequency': {'unit': 'rad/s', 'min': 1.0, 'max': 1.0e+3, 'n_points': 4,
                       'spacing': 'log'},
         'operator': {'grouping': 'pooled'},
         'regions': [{'id': 'lo', 'bins': [0]}],
         'modes': [{'id': 'nu', 'kind': 'production_scaling'}, {'id': 'src', 'kind': 'source'},
                   {'id': 'nu_lo', 'kind': 'production_scaling', 'region': 'lo'}],
         'detectors': [{'id': 'b', 'kind': 'births'}, {'id': 'p', 'kind': 'production'}],
         'reporting': {'cross_mesh': {'id': 'X', 'mesh': 'R1', 'modes': ['nu', 'src'],
                                      'detectors': ['b', 'p']}},
         'outputs': {'format': 'npz', 'dir': 'unused'}}
    cm = d['reporting']['cross_mesh']
    if cross_policy is not None:
        cm['operator'] = {'kernel_policy': cross_policy}
    if bind == 'cross':
        cm['fixed_source'] = {'id': 'cfs', 'path': 'cfs', 'sha256': 'c' * 64}
        if source_fs_mesh is not None:
            d['source']['fixed_source'] = {'id': 'fs', 'path': 'fs', 'sha256': 'f' * 64,
                                           'mesh': source_fs_mesh}
    elif bind == 'source':
        assert source_fs_mesh is None
        d['source']['fixed_source'] = {'id': 'fs', 'path': 'fs', 'sha256': 'f' * 64,
                                       'mesh': 'R1'}
    if primary is not None:
        d['operator']['kernel_policy'] = primary
    if variants is not None:
        d['variants'] = copy.deepcopy(variants)
    return d


def _refused(tmp_path, d, name='case.yaml') -> str:
    with pytest.raises(config.ConfigError) as info:
        config.load_tfm_case(_write(tmp_path / name, d))
    return str(info.value)


def _loads(tmp_path, d, name='case.yaml') -> dict:
    return config.load_tfm_case(_write(tmp_path / name, d))


def b91_msg(policy):
    """Rule 3b's message with the cross-mesh prefix (card H6, B91)."""
    return (f'reporting.cross_mesh: kernel policy {policy!r} ends in the binned form '
            f'{policy.split(">")[-1]!r}: {LAST_MSG}')


UNBOUND_MSG = ("reporting.cross_mesh: a binned kernel policy needs the fixed-source binding on "
               "that mesh (reporting.cross_mesh.fixed_source, or source.fixed_source with mesh "
               "'R1')")


@pytest.mark.parametrize('bind', ['cross', 'source'])
@pytest.mark.parametrize('policy', ENDS_BINNED)
def test_b91_bound_cross_policy_ending_in_a_binned_form_is_refused_at_load(tmp_path, bind,
                                                                           policy):
    """Mutants M-B91 (no last-form rule on the cross mesh), M-B91m (only
    with the cross binding: a cross mesh bound by source.fixed_source
    passes), M-B91p (another prefix) and the own M-B91-last (only
    binned_moment counted): the bound cross policy ending in any binned
    form is a ConfigError with exactly rule 3b's message prefixed
    'reporting.cross_mesh:', with either binding."""
    assert _refused(tmp_path, exports_case(cross_policy=policy, bind=bind)) == b91_msg(policy)


@pytest.mark.parametrize('bind', ['cross', 'source'])
@pytest.mark.parametrize('policy', ENDS_OTHER)
def test_b91_bound_cross_policies_not_ending_binned_still_load(tmp_path, bind, policy):
    """Mutants M-B91f (forms[0]) and M-B91a (any binned form): a bound
    cross policy that ends in an eigenvalue-moment form, instantaneous or
    exact loads, binned forms before the last included (the shipped R1
    policy binned_moment>two_moment first); the resolved cross operator and
    the resolved config carry it."""
    c = _loads(tmp_path, exports_case(cross_policy=policy, bind=bind))
    assert c['reporting']['cross_mesh']['operator']['kernel_policy'] == policy
    assert c['resolved_config']['reporting']['cross_mesh']['operator']['kernel_policy'] == policy
    assert c['operator']['kernel_policy'] == 'two_moment'      # no binding on the source mesh


@pytest.mark.parametrize('bind', ['cross', 'source'])
def test_b91_default_bound_cross_policy_still_loads(tmp_path, bind):
    """The default policy of a bound cross mesh (no cross kernel_policy) is
    binned_moment>two_moment and loads; it resolves to the same case as the
    explicit spelling (sha256 and physics_sha256 equal). Unbound, the
    default is two_moment."""
    c = _loads(tmp_path, exports_case(bind=bind), 'default.yaml')
    assert c['reporting']['cross_mesh']['operator']['kernel_policy'] == \
        'binned_moment>two_moment'
    e = _loads(tmp_path, exports_case(cross_policy='binned_moment>two_moment', bind=bind),
               'explicit.yaml')
    assert (c['sha256'], c['physics_sha256']) == (e['sha256'], e['physics_sha256'])
    u = _loads(tmp_path, exports_case(bind=None), 'unbound.yaml')
    assert u['reporting']['cross_mesh']['operator']['kernel_policy'] == 'two_moment'


@pytest.mark.parametrize('policy', ['binned_moment', 'binned', 'two_moment>binned_shift',
                                    'binned_moment>two_moment'])
def test_b91_unbound_cross_policy_keeps_the_binding_message(tmp_path, policy):
    """Mutant M-B91b (the last-form check before the cross binding rule): an
    unbound cross policy with a binned form, last or not, is refused by the
    cross binding rule with its own message, never the B91 text."""
    assert _refused(tmp_path, exports_case(cross_policy=policy, bind=None)) == UNBOUND_MSG


def test_b91_primary_and_variants_are_checked_before_the_cross_mesh(tmp_path):
    """Mutant M-B91o (the cross check first): with a binned-last cross
    policy, a refused primary (rule 3b with the binding on A; rule 3a
    without it) or a refused variant reports its own message."""
    cross = 'binned'
    msg = _refused(tmp_path, exports_case(cross_policy=cross, primary='binned_moment',
                                          source_fs_mesh='A'), 'p3b.yaml')
    assert msg == f"operator: kernel policy 'binned_moment' ends in the binned form " \
                  f"'binned_moment': {LAST_MSG}"
    msg = _refused(tmp_path, exports_case(
        cross_policy=cross, source_fs_mesh='A',
        variants=[{'id': 'tm', 'kernel_policy': 'two_moment'},
                  {'id': 'bs', 'kernel_policy': 'binned_shift'}]), 'v3b.yaml')
    assert msg == f"variant bs: kernel policy 'binned_shift' ends in the binned form " \
                  f"'binned_shift': {LAST_MSG}"
    msg = _refused(tmp_path, exports_case(cross_policy=cross,
                                          primary='binned_moment>two_moment'), 'p3a.yaml')
    assert msg.startswith("operator: a binned kernel policy 'binned_moment>two_moment' needs "
                          "the fixed-source binding on the source mesh 'A' (no "
                          "source.fixed_source"), msg
    # the same cases with a cross policy that loads: the same refusals
    for name, kw in (('p3b', dict(primary='binned_moment', source_fs_mesh='A')),
                     ('p3a', dict(primary='binned_moment>two_moment'))):
        assert _refused(tmp_path, exports_case(cross_policy='two_moment', **kw),
                        f'{name}_ok.yaml').startswith('operator: ')


def test_b91_other_load_time_refusals_keep_their_message(tmp_path):
    """The B91 check runs after every other load-time refusal (own mutant
    M-B91e: the check inside the cross block, before its mode and detector
    rules): a binned-last bound cross policy with a cross mode that has a
    region, an unknown cross detector or an unknown wp5 mode reports that
    refusal."""
    d = exports_case(cross_policy='binned_moment')
    d['reporting']['cross_mesh']['modes'] = ['nu', 'nu_lo']
    assert _refused(tmp_path, d, 'mode.yaml') == (
        "reporting.cross_mesh: mode 'nu_lo' must exist and have no region (regions are mesh "
        "bins)")
    d = exports_case(cross_policy='binned_moment')
    d['reporting']['cross_mesh']['detectors'] = ['b', 'zz']
    assert _refused(tmp_path, d, 'det.yaml') == (
        "reporting.cross_mesh: detector 'zz' must exist and have no region (regions are mesh "
        "bins)")
    d = exports_case(cross_policy='binned_shift')
    d['reporting']['wp5'] = {'modes': ['zz'], 'detectors': ['b'],
                             'informative_rule': {'gain_max': 2.0e-2, 'phase_max_rad': 2.0e-2}}
    assert _refused(tmp_path, d, 'wp5.yaml') == "reporting.wp5: unknown mode id 'zz'"


def test_b91_run_tfm_exits_2_at_load_without_opening_an_input(tmp_path, monkeypatch, capsys):
    """run_tfm on the bound binned-last cross case exits 2 with 'tfm case
    failed: ' and the B91 message, opens no export or gate record and
    creates no output directory (with M-B91 the loader passes and the run
    fails later, on the dummy inputs, with another message)."""
    opened = []

    def spy(owner, name):
        real = getattr(owner, name)

        def wrapped(*args, **kwargs):
            opened.append(name)
            return real(*args, **kwargs)
        monkeypatch.setattr(owner, name, wrapped)
    spy(tfm_validate, 'open_artifact')
    spy(tfm_validate, 'load_gate_record')
    spy(run_tfm, '_run_exports')
    case = _write(tmp_path / 'c.yaml', exports_case(cross_policy='binned_moment', bind='cross'))
    out = tmp_path / 'out'
    rc = run_tfm.main([str(case), '--output-dir', str(out)])
    cap = capsys.readouterr()
    assert rc == 2 and cap.out == '' and opened == []
    assert cap.err == f"tfm case failed: {b91_msg('binned_moment')}\n"
    assert not out.exists()


# ===================================================== B92: the run_tfm summary

class _PrintBoom(RuntimeError):
    pass


def _failing_print(after=0, exc=None):
    """A print that raises on stdout after ``after`` stdout calls (stderr
    calls pass through)."""
    exc = exc or _PrintBoom('summary boom')
    n = [0]

    def fake(*args, **kwargs):
        if kwargs.get('file') in (None, sys.stdout):
            if n[0] >= after:
                raise exc
            n[0] += 1
        builtins.print(*args, **kwargs)
    return fake


@pytest.fixture(scope='module')
def v5_result():
    """run_tfm.run on the CI case V5 (about 2 s), shared by the B92 tests
    (main's run is replaced by this result)."""
    return run_tfm.run(CASE_V5)


def _cli(result, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run_tfm, 'run', lambda *a, **k: result)
    out = tmp_path / 'out'
    rc = run_tfm.main([str(CASE_V5), '--output-dir', str(out)])
    return rc, capsys.readouterr(), out


def _summary_lines(result, manifest) -> list:
    """The summary of the base commit (4c164a2 main), line by line: the case
    and its source kind, one line per gate (pass/FAIL and, when the gate's
    max_rel or else max is a float, ' (max %.3e)'), the manifest path."""
    lines = [f"tfm case: {result['case']['name']} ({result['case']['source_kind']})\n"]
    for name, g in result['gates'].items():
        val = g['max_rel'] if 'max_rel' in g else g.get('max')
        lines.append(f"  gate {name}: {'pass' if g['pass'] else 'FAIL'}"
                     + (' (max ' + format(val, '.3e') + ')' if isinstance(val, float) else '')
                     + '\n')
    lines.append(f'manifest: {manifest}\n')
    return lines


def test_b92_normal_stdout_is_the_base_summary(v5_result, tmp_path, monkeypatch, capsys):
    """Mutant M-B92t-out (a summary line moved or changed): exit 0, stderr
    empty, stdout byte-identical to the base summary: for V5 the case line,
    the three gates fv_reference (max_rel), kernel_forms (no value) and
    backward_error (max), the resolved manifest path."""
    rc, cap, out = _cli(v5_result, tmp_path, monkeypatch, capsys)
    assert rc == 0 and cap.err == ''
    lines = _summary_lines(v5_result, out.resolve() / 'manifest.json')
    assert cap.out == ''.join(lines)
    assert list(v5_result['gates']) == ['fv_reference', 'kernel_forms', 'backward_error']
    assert cap.out.splitlines()[0] == 'tfm case: v5_fv_manufactured_1g (manufactured)'
    assert cap.out.splitlines()[2] == '  gate kernel_forms: pass'
    assert cap.out.splitlines()[1].startswith('  gate fv_reference: pass (max ')
    assert json.loads((out / 'manifest.json').read_text())['verification_passed'] is True


@pytest.mark.parametrize('after', [0, 1, 4])
@pytest.mark.parametrize('exc', [_PrintBoom('summary boom'), TypeError('no summary'),
                                 KeyError('k'), OSError('o')],
                         ids=['RuntimeError', 'TypeError', 'KeyError', 'OSError'])
def test_b92_summary_failure_keeps_the_gate_code(v5_result, after, exc, tmp_path, monkeypatch,
                                                 capsys):
    """Mutants M-B92t (the prints outside any try: the exception escapes
    main), M-B92t-2 (another code), M-B92t-p (the line on stdout or another
    prefix) and the own M-B92t-narrow (only some exception types caught):
    the summary raises on its first, second or last (manifest) line after
    the outputs are written: main returns the gate code 0, stderr is exactly
    'tfm case summary failed: <Type>: <message>', the manifest exists
    (verification_passed true) and stdout holds the lines printed before."""
    monkeypatch.setattr(run_tfm, 'print', _failing_print(after, exc), raising=False)
    rc, cap, out = _cli(v5_result, tmp_path, monkeypatch, capsys)
    assert rc == 0
    assert cap.err == f'tfm case summary failed: {type(exc).__name__}: {exc}\n'
    assert json.loads((out / 'manifest.json').read_text())['verification_passed'] is True
    lines = _summary_lines(v5_result, out.resolve() / 'manifest.json')
    assert len(lines) == 5
    assert cap.out == ''.join(lines[:after])


def test_b92_failing_run_keeps_exit_1_with_or_without_the_summary(v5_result, tmp_path,
                                                                  monkeypatch, capsys):
    """A failing result (passed False): exit 1 and the manifest written
    with verification_passed false, the normal summary otherwise; with the
    summary raising, exit 1, the stderr line and no stdout."""
    failing = dict(v5_result, passed=False)
    rc, cap, out = _cli(failing, tmp_path / 'plain', monkeypatch, capsys)
    assert rc == 1 and cap.err == ''
    assert cap.out == ''.join(_summary_lines(failing, out.resolve() / 'manifest.json'))
    assert json.loads((out / 'manifest.json').read_text())['verification_passed'] is False
    monkeypatch.setattr(run_tfm, 'print', _failing_print(0, TypeError('no summary')),
                        raising=False)
    rc, cap, out = _cli(failing, tmp_path / 'boom', monkeypatch, capsys)
    assert rc == 1
    assert cap.err == 'tfm case summary failed: TypeError: no summary\n'
    assert cap.out == '' and (out / 'manifest.json').is_file()


class _BadBool(int):
    """An int whose truth value raises (the exit code cannot be computed)."""

    def __bool__(self):
        raise TypeError('passed has no truth value')


def test_b92_failure_computing_the_code_exits_2(v5_result, tmp_path, monkeypatch, capsys):
    """Mutant M-B92t-code (the code computed inside the summary try): an
    exception while computing the exit code (after write_outputs, here
    stubbed) exits 2 with 'tfm case failed: <Type>: <message>' and prints no
    summary."""
    monkeypatch.setattr(run_tfm, 'write_outputs', lambda r, d=None: tmp_path / 'stub.json')
    rc, cap, _ = _cli(dict(v5_result, passed=_BadBool(1)), tmp_path, monkeypatch, capsys)
    assert rc == 2
    assert cap.err == 'tfm case failed: TypeError: passed has no truth value\n'
    assert cap.out == ''


# ========================================================== B95, B127: repo_state

def _git(repo, *args, check=True):
    p = subprocess.run(['git', '-C', str(repo), *GIT_CFG, *args], capture_output=True,
                       text=True, timeout=120, env=_clean_env())
    if check and p.returncode != 0:
        raise AssertionError(f'git {args} in {repo}: {p.returncode} {p.stderr}')
    return p


def _init(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    try:
        _git(repo, 'init', '-q')
    except (OSError, AssertionError) as exc:
        pytest.skip(f'git not usable: {exc}')
    assert (repo / '.git').is_dir()
    return repo


def _checkout(base: Path, commit=True):
    """A checkout at ``base`` (under tmp_path) holding the module path
    src/msrnoise/workflows/run_tfm.py, committed when ``commit``: (module
    path, HEAD or None)."""
    _init(base)
    mod = base / 'src' / 'msrnoise' / 'workflows' / 'run_tfm.py'
    mod.parent.mkdir(parents=True)
    mod.write_text('# checkout copy\n')
    if not commit:
        return mod, None
    _git(base, 'add', '.')
    _git(base, 'commit', '-q', '-m', 'own')
    return mod, _git(base, 'rev-parse', 'HEAD').stdout.strip()


def _sentinel(base: Path) -> Path:
    """A sentinel repository with one commit and a tracked file the
    checkout does not have (under tmp_path, never the real repository)."""
    _init(base)
    (base / 'sentinel.txt').write_text('sentinel\n')
    _git(base, 'add', 'sentinel.txt')
    _git(base, 'commit', '-q', '-m', 'sentinel')
    return base


def _state(s: Path) -> dict:
    return {'HEAD': _git(s, 'rev-parse', 'HEAD').stdout,
            'refs': _git(s, 'for-each-ref').stdout,
            'index_sha256': hashlib.sha256((s / '.git' / 'index').read_bytes()).hexdigest(),
            'count_objects': _git(s, 'count-objects', '-v').stdout,
            'config': (s / '.git' / 'config').read_text()}


def _real_state() -> tuple:
    head = _git(ROOT, 'rev-parse', 'HEAD', check=False)
    refs = _git(ROOT, 'for-each-ref', check=False)
    return (head.returncode, head.stdout, refs.returncode, refs.stdout)


def _variants(sentinel: Path) -> dict:
    g = sentinel / '.git'
    return {'A': {'GIT_DIR': str(g)},
            'B': {'GIT_WORK_TREE': str(sentinel), 'GIT_INDEX_FILE': str(g / 'index'),
                  'GIT_OBJECT_DIRECTORY': str(g / 'objects')},
            'C': {'GIT_COMMON_DIR': str(g)},
            'D': {'GIT_INDEX_FILE': str(g / 'index')}}


CLEAN_KEYS = {'head', 'dirty', 'toplevel', 'n_modified_tracked', 'n_untracked',
              'dirty_definition'}


@needs_git
@pytest.mark.parametrize('variant', ['A', 'B', 'C', 'D'])
def test_b95_exported_git_variables_do_not_redirect_repo_state(tmp_path, monkeypatch,
                                                               variant):
    """Mutant M-B95r (git without env=) and the own M-B95g (GIT_DIR and
    GIT_WORK_TREE stripped only): with GIT_DIR (A), the work-tree, index and
    object variables (B), GIT_COMMON_DIR (C) or GIT_INDEX_FILE alone (D)
    exported at a sentinel repository, repo_state of a clean checkout
    records that checkout's HEAD, top level and clean state, no note, and
    after an edit of its tracked file the dirty state (a leaked index,
    object or common directory makes git status fail on the sentinel's
    data, which repo_state would record as clean); the sentinel and the
    real repository's HEAD and refs are unchanged."""
    mod, head = _checkout(tmp_path / 'own')
    sentinel = _sentinel(tmp_path / 'sentinel')
    assert _git(sentinel, 'rev-parse', 'HEAD').stdout.strip() != head
    before, real_before = _state(sentinel), _real_state()
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    for key, value in _variants(sentinel)[variant].items():
        monkeypatch.setenv(key, value)
    st = run_tfm.repo_state()
    assert set(st) == CLEAN_KEYS, st
    assert st['head'] == head and Path(st['toplevel']) == (tmp_path / 'own').resolve()
    assert (st['dirty'], st['n_modified_tracked'], st['n_untracked']) == (False, 0, 0)
    mod.write_text('# edited\n')
    st = run_tfm.repo_state()
    assert set(st) == CLEAN_KEYS, st
    assert st['head'] == head
    assert (st['dirty'], st['n_modified_tracked'], st['n_untracked']) == (True, 1, 0)
    for key in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(key)
    assert _state(sentinel) == before
    assert _real_state() == real_before


@needs_git
@pytest.mark.parametrize('commit', [True, False], ids=['commit', 'no_commit'])
def test_b95_every_git_call_is_lock_free_with_the_stripped_environment(tmp_path, monkeypatch,
                                                                       commit):
    """Mutants M-B95r, M-B95c (GIT_CEILING_DIRECTORIES dropped too), M-B95l
    (--no-optional-locks dropped), M-B95f (the environment frozen at import)
    and the own M-B95s (the option on some calls only): every git process
    repo_state starts (rev-parse --show-toplevel, rev-parse HEAD and both
    status calls; four, with or without a commit) runs 'git
    --no-optional-locks -C <checkout> ...' with an env= whose GIT_* keys are
    GIT_CEILING_DIRECTORIES alone (the value exported now) and whose other
    keys are os.environ's at the call (a variable exported after import
    included)."""
    mod, _ = _checkout(tmp_path / 'own', commit=commit)
    sentinel = _sentinel(tmp_path / 'sentinel')
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    monkeypatch.setenv('MSRNOISE_H6_PROBE', 'exported after import')
    for key, value in {**_variants(sentinel)['A'], **_variants(sentinel)['B'],
                       **_variants(sentinel)['C'], 'GIT_CONFIG_NOSYSTEM': '1'}.items():
        monkeypatch.setenv(key, value)
    want_other = _clean_env()
    calls = []
    real_run = subprocess.run

    def spy(args, *a, **kw):
        calls.append((list(args), kw.get('env')))
        return real_run(args, *a, **kw)
    with monkeypatch.context() as mp:
        mp.setattr(run_tfm.subprocess, 'run', spy)
        st = run_tfm.repo_state()
    assert st['toplevel'] == str((tmp_path / 'own').resolve())
    subs = [next(x for x in argv if x in ('rev-parse', 'status')) for argv, _ in calls]
    assert subs == ['rev-parse', 'rev-parse', 'status', 'status'], calls
    for argv, env in calls:
        assert argv[0] == 'git'
        pre = argv[1:argv.index(next(x for x in argv if x in ('rev-parse', 'status')))]
        assert '--no-optional-locks' in pre, argv
        assert pre[pre.index('-C') + 1] == str((tmp_path / 'own').resolve()), argv
        assert env is not None
        assert {k for k in env if k.startswith('GIT_')} == {'GIT_CEILING_DIRECTORIES'}, env
        assert env['GIT_CEILING_DIRECTORIES'] == str(tmp_path)
        assert {k: v for k, v in env.items() if not k.startswith('GIT_')} == want_other
        assert env['MSRNOISE_H6_PROBE'] == 'exported after import'


@needs_git
def test_b95_status_never_rewrites_the_index(tmp_path, monkeypatch):
    """Mutants M-B95l and M-B95s, behaviour: with the tracked file's stat
    data stale in the index (same content, mtime moved back), a plain 'git
    status' refreshes and rewrites the index (the control, on a twin
    checkout; without that rewrite the check would be vacuous and is
    skipped); repo_state's status calls leave the index bytes and the clean
    state alone."""
    old = 978307200                                      # 2001-01-01 UTC
    twin_mod, _ = _checkout(tmp_path / 'twin')
    os.utime(twin_mod, (old, old))
    twin_index = tmp_path / 'twin' / '.git' / 'index'
    twin_before = twin_index.read_bytes()
    _git(tmp_path / 'twin', 'status', '--porcelain')
    if twin_index.read_bytes() == twin_before:
        pytest.skip('this git does not rewrite a stale index on status (check vacuous)')
    mod, head = _checkout(tmp_path / 'own')
    index = tmp_path / 'own' / '.git' / 'index'
    os.utime(mod, (old, old))
    before = index.read_bytes()
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    st = run_tfm.repo_state()
    assert (st['head'], st['dirty'], st['n_untracked']) == (head, False, 0)
    assert index.read_bytes() == before
    assert not (index.parent / 'index.lock').exists()


@needs_git
def test_b95_ceiling_directories_still_stop_the_search(tmp_path, monkeypatch):
    """Mutant M-B95c (GIT_CEILING_DIRECTORIES stripped with the rest): an
    installed-layout module inside an unrelated repository 'outer' with
    GIT_CEILING_DIRECTORIES = outer: git does not walk up into outer, and
    repo_state reports 'not a git checkout'; without the ceiling it finds
    outer ('does not run from this checkout', toplevel outer). Independent
    of whether tmp_path lies inside another repository."""
    outer = _init(tmp_path / 'outer')
    mod = outer / 'lone' / 'lib' / 'site-packages' / 'msrnoise' / 'workflows' / 'run_tfm.py'
    mod.parent.mkdir(parents=True)
    mod.write_text('# installed copy\n')
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(outer))
    st = run_tfm.repo_state()
    assert st == {'head': None, 'dirty': None, 'note': 'not a git checkout (installed package)'}
    monkeypatch.delenv('GIT_CEILING_DIRECTORIES')
    st = run_tfm.repo_state()
    assert st['head'] is None and st['dirty'] is None
    assert Path(st['toplevel']) == outer.resolve()
    assert st['note'] == 'the package does not run from this checkout (installed package)'


@needs_git
def test_b127_no_head_commit_is_none_with_a_note(tmp_path, monkeypatch):
    """Mutants M-B127 (the echoed 'HEAD' recorded as the head) and M-B127n
    (no note): in a checkout without commits, head is None and the note is
    'no HEAD commit: git rev-parse HEAD exited <code> (<first stderr
    line>)', the code and line re-read here from git itself (non-zero); the
    dirty flag and counts are still recorded (nothing staged: clean, the
    untracked src/ counted once)."""
    own = tmp_path / 'own'
    mod, _ = _checkout(own, commit=False)
    probe = _git(own, 'rev-parse', 'HEAD', check=False)
    assert probe.returncode != 0 and probe.stdout.strip() == 'HEAD'
    first = probe.stderr.strip().splitlines()[0]
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    st = run_tfm.repo_state()
    assert st['head'] is None
    assert st['note'] == f'no HEAD commit: git rev-parse HEAD exited {probe.returncode} ({first})'
    assert set(st) == CLEAN_KEYS | {'note'}
    assert (st['dirty'], st['n_modified_tracked'], st['n_untracked']) == (False, 0, 1)
    assert Path(st['toplevel']) == own.resolve()
    _git(own, 'add', '.')                                 # staged, still no commit
    st = run_tfm.repo_state()
    assert st['head'] is None and st['note'].startswith('no HEAD commit: ')
    assert (st['dirty'], st['n_modified_tracked']) == (True, 1)


@needs_git
def test_b127_a_committed_checkout_records_its_head_and_no_note(tmp_path, monkeypatch):
    """Own mutant M-B127a (the note always added): a checkout with a commit
    records that HEAD and carries no note, clean or dirty."""
    own = tmp_path / 'own'
    mod, head = _checkout(own)
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    st = run_tfm.repo_state()
    assert set(st) == CLEAN_KEYS and st['head'] == head and st['dirty'] is False
    mod.write_text('# edited\n')
    st = run_tfm.repo_state()
    assert set(st) == CLEAN_KEYS and st['head'] == head and st['dirty'] is True


# ============================================================ B147: status fails

@needs_git
def test_b147_a_failed_git_status_is_not_clean(tmp_path, monkeypatch):
    """Mutants M-B147 (a failed status read as clean) and M-B147c (its
    counts recorded as zero): a corrupt index makes both status queries
    exit non-zero, so head and toplevel are still recorded but dirty and
    both counts are None, with a note naming each failed command, its exit
    code and git's first error line."""
    own = tmp_path / 'own'
    mod, head = _checkout(own)
    (own / '.git' / 'index').write_bytes(b'not an index')
    probe_no = _git(own, 'status', '--porcelain', '--untracked-files=no', check=False)
    probe_un = _git(own, 'status', '--porcelain', '--untracked-files=normal', check=False)
    assert probe_no.returncode != 0 and probe_un.returncode != 0
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    st = run_tfm.repo_state()
    assert set(st) == CLEAN_KEYS | {'note'}
    assert st['head'] == head and Path(st['toplevel']) == own.resolve()
    assert st['dirty'] is None
    assert st['n_modified_tracked'] is None and st['n_untracked'] is None
    first_no = probe_no.stderr.strip().splitlines()[0]
    first_un = probe_un.stderr.strip().splitlines()[0]
    assert st['note'] == (
        f'git status --porcelain --untracked-files=no exited {probe_no.returncode} '
        f'({first_no}); git status --porcelain --untracked-files=normal exited '
        f'{probe_un.returncode} ({first_un})')


@needs_git
@pytest.mark.parametrize('broken', ['no', 'normal'])
def test_b147_only_the_values_of_the_failed_query_are_unknown(tmp_path, monkeypatch, broken):
    """Own mutants M-B147a (every count None on either failure) and
    M-B147b (dirty None on the untracked query's failure): when only the
    tracked query fails, dirty and n_modified_tracked are None and the
    untracked count is recorded; when only the untracked query fails, the
    modified count and dirty are recorded and n_untracked is None. The note
    names the failed command only."""
    own = tmp_path / 'own'
    mod, head = _checkout(own)
    (own / 'notes.txt').write_text('untracked\n')
    mod.write_text('# edited\n')
    real_run = subprocess.run

    def spy(args, *a, **kw):
        if f'--untracked-files={broken}' in args:
            return subprocess.CompletedProcess(args, 3, '', 'fatal: probe failure\n')
        return real_run(args, *a, **kw)
    monkeypatch.setattr(run_tfm, '__file__', str(mod))
    monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path))
    with monkeypatch.context() as mp:
        mp.setattr(run_tfm.subprocess, 'run', spy)
        st = run_tfm.repo_state()
    assert st['head'] == head
    if broken == 'no':
        assert st['dirty'] is None and st['n_modified_tracked'] is None
        assert st['n_untracked'] == 1
        assert st['note'] == ('git status --porcelain --untracked-files=no exited 3 '
                              '(fatal: probe failure)')
    else:
        assert st['dirty'] is True and st['n_modified_tracked'] == 1
        assert st['n_untracked'] is None
        assert st['note'] == ('git status --porcelain --untracked-files=normal exited 3 '
                              '(fatal: probe failure)')
