"""analyze_variant pools salt-variant replicas by deck identity (variant, record
sha256, deck sha256), never by run-budget fields; the returned entry conforms
only if every replica does (fix f506c9e of TASK-20261012-04 P11a)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import test_tfm_msre_p2 as P2T
from path_probe import readable_dir

TM = P2T.TM
_ROOT = Path(__file__).resolve().parents[1]
_REC = 'msre-p11b-r2-c2-sc'


def _records_runs():
    """The Sc runs: $MSRNOISE_RUNS_ROOT/<rec>, else <tree>/00runs/<rec>, else the
    00runs/ above a worktree or scratch tree (any depth); None if absent.
    Probed inside the test, never at import."""
    cands = []
    if os.environ.get('MSRNOISE_RUNS_ROOT'):
        cands.append(Path(os.environ['MSRNOISE_RUNS_ROOT']) / _REC)
    cands.append(_ROOT / '00runs' / _REC)
    cands += [p / _REC for p in _ROOT.parents if p.name == '00runs']
    return next((c / 'runs' for c in cands if readable_dir(c / 'runs')), None)
_CUR = {}


def _dv(variant='c2-sc', sha='a' * 64, deck='d' * 64, conforms=True, path='/x/rec.json'):
    e = {'variant': variant, 'card_id': 'Sc', 'definition': 'x',
         'record': {'sha256': sha, 'path': path},
         'deck_sha256': {'materials.xml': deck}, 'of_record': False, 'rule': 'r'}
    if conforms is not None:
        e['budget_conforms'] = conforms
    return e


def _ds(dv):
    return SimpleNamespace(manifest={'deck_variant': dv})


@pytest.fixture(autouse=True)
def _fake_record(monkeypatch):
    def load(given):
        d = _CUR['dv']
        return {'variant': d['variant'], 'record': {'sha256': d['record']['sha256']},
                'deck_sha256': d['deck_sha256']}
    monkeypatch.setattr(TM, 'load_deck_record', load)


def _args(dv=True):
    return SimpleNamespace(neutrality=None, deck_record='rec' if dv else None,
                           xb1_baseline=None, baseline_record=None)


def run(dss):
    _CUR['dv'] = dss[0].manifest['deck_variant']
    return TM.analyze_variant(dss, _args())


def test_pool_across_budget_flags_accepted_and_not_conforming():          # A1, A6, A7
    for order in ([True, False], [False, True], [True] * 5 + [False] * 10):
        out = run([_ds(_dv(conforms=c)) for c in order])
        assert out['budget_conforms'] is False
        assert out['variant'] == 'c2-sc'


def test_all_conforming_true():
    assert run([_ds(_dv(conforms=True)) for _ in range(5)])['budget_conforms'] is True


def test_all_nonconforming_false():
    assert run([_ds(_dv(conforms=False)) for _ in range(3)])['budget_conforms'] is False


def test_conforms_requires_literal_true():                                  # A11
    for bad in ('yes', 1, None):
        dss = [_ds(_dv(conforms=True)), _ds(_dv(conforms=bad))]
        assert run(dss)['budget_conforms'] is False
        assert run(dss[::-1])['budget_conforms'] is False


def test_missing_flag_on_one_replica_not_conforming():
    assert run([_ds(_dv(conforms=True)), _ds(_dv(conforms=None))])['budget_conforms'] is False


def test_no_flag_anywhere_adds_none():                                      # A8
    assert 'budget_conforms' not in run([_ds(_dv(conforms=None)) for _ in range(2)])


def test_record_path_ignored():                                             # A5
    assert run([_ds(_dv(path='/a')), _ds(_dv(path='/b/c'))])['variant'] == 'c2-sc'


@pytest.mark.parametrize('other', [dict(variant='c2-sp'), dict(sha='b' * 64),
                                   dict(deck='e' * 64)])                    # A2, A3, A4
def test_mixed_decks_refused_both_orders(other):
    a, b = _ds(_dv()), _ds(_dv(**other))
    for dss in ([a, b], [b, a]):
        with pytest.raises(ValueError, match='more than one deck variant'):
            run(dss)


def test_c2_mixed_with_variant_refused_both_orders():                       # A9
    c2, v = _ds(None), _ds(_dv())
    for dss in ([c2, v], [v, c2]):
        with pytest.raises(ValueError, match='more than one deck variant'):
            TM.analyze_variant(dss, _args(False))


def test_c2_pool_returns_none():
    assert TM.analyze_variant([_ds(None), _ds(None)], _args(False)) is None


def test_c2_pool_with_deck_record_refused():
    with pytest.raises(ValueError, match='salt-variant'):
        TM.analyze_variant([_ds(None)], _args(True))


def test_inputs_not_mutated():                                              # A10
    dss = [_ds(_dv(conforms=True)), _ds(_dv(conforms=False))]
    before = copy.deepcopy([d.manifest for d in dss])
    out = run(dss)
    assert [d.manifest for d in dss] == before
    single = [_ds(_dv(conforms=True))]
    out = run(single)
    out['budget_conforms'] = 'tampered'
    assert single[0].manifest['deck_variant']['budget_conforms'] is True


def test_records_sc_pool_of_15():
    RUNS = _records_runs()
    if RUNS is None:
        pytest.skip('00runs/msre-p11b-r2-c2-sc absent')
    dss = [_ds(json.loads((RUNS / f'seed{s}' / 'msre_eigen_spec.json').read_text())['deck_variant'])
           for s in range(1, 16)]
    flags = [d.manifest['deck_variant']['budget_conforms'] for d in dss]
    assert flags[:5] == [True] * 5 and not any(flags[5:])
    out = run(dss)
    assert out['variant'] == 'c2-sc' and out['budget_conforms'] is False
    assert run(dss[:5])['budget_conforms'] is True
    assert run(dss[::-1])['budget_conforms'] is False


# ---- ffd525e: the entry is the lowest seed's; analyze makes its directory last ----

def _dss(seeds, paths=None):
    out = []
    for i, s in enumerate(seeds):
        dv = _dv(path=(paths or [f'/p/{j}' for j in range(len(seeds))])[i])
        m = {'deck_variant': dv}
        if s is not None:
            m['budget'] = {'seed': s}
        out.append(SimpleNamespace(manifest=m))
    return out


@pytest.mark.parametrize('order', [(0, 1, 2), (2, 1, 0), (1, 2, 0), (1, 0, 2)])
def test_entry_is_lowest_seed_whatever_order(order):                   # A12, V9, V14, V16
    base = _dss([7, 3, 11])                  # lowest seed 3 -> /p/1
    out = run([base[i] for i in order])
    assert out['record']['path'] == '/p/1'
    assert out['budget_conforms'] is True


def test_manifest_without_seed_sorts_last():
    for order in ((0, 1), (1, 0)):
        base = _dss([None, 9])               # the seedless one is /p/0
        out = run([base[i] for i in order])
        assert out['record']['path'] == '/p/1'


def test_seed_is_read_from_budget_seed():                              # V16
    a, b = _dss([5, 2])
    a.manifest['seed'] = 1                   # a decoy key must not count
    a.manifest['budget']['n'] = 0
    assert run([a, b])['record']['path'] == '/p/1'


class _Refused(Exception):
    pass


def _cli_args(out):
    return SimpleNamespace(out_dir=str(out), exports=['e0', 'e1'], neutrality=None,
                           deck_record='rec', xb1_baseline=None, baseline_record=None,
                           build_record=None)


def _stub_artifacts(monkeypatch, dss):
    from msrnoise import tfm
    monkeypatch.setattr(tfm, 'open_artifact', lambda e, compare_h5=False: dss[int(e[1])])
    monkeypatch.setattr(tfm, 'check_replicas', lambda d: None)


def _keyed(dss):
    key = ('TFM-MSRE P2', TM.KIND_EIGEN_EXPORT, TM.ARTIFACT_SCHEMA_VERSION)
    for d in dss:
        d.key = key
        d.root = 'r'
    return dss


def test_refused_analyze_leaves_no_directory(tmp_path, monkeypatch):    # A13
    out = tmp_path / 'fresh'
    mixed = _keyed([_ds(_dv()), _ds(_dv(variant='c2-sp'))])
    _stub_artifacts(monkeypatch, mixed)
    with pytest.raises(ValueError, match='more than one deck variant'):
        TM.cmd_eigen_analyze(_cli_args(out))
    assert not out.exists()
    # a refusal before analyze_variant (wrong producer) likewise
    bad = [_ds(_dv()), _ds(_dv())]
    for d in bad:
        d.key, d.root = ('other', 'k', 0), 'r'
    _stub_artifacts(monkeypatch, bad)
    with pytest.raises(ValueError, match='not the MSRE eigenvalue export'):
        TM.cmd_eigen_analyze(_cli_args(out))
    assert not out.exists()


def test_nonempty_out_dir_refused_first(tmp_path, monkeypatch):
    from msrnoise import tfm
    out = tmp_path / 'used'
    out.mkdir()
    (out / 'keep').write_text('x')
    monkeypatch.setattr(tfm, 'open_artifact',
                        lambda *a, **k: pytest.fail('exports opened before the directory check'))
    with pytest.raises(ValueError, match='not empty'):
        TM.cmd_eigen_analyze(_cli_args(out))
    assert [p.name for p in out.iterdir()] == ['keep']
