"""TASK-20261012-04 P10a-h: TK4 hardened with the reader's orientation statistic.

TK4 = support rule AND orientation rule (``tk_orientation``: the reader's
``validate._transposition_mesh`` on M0 (dest, born); owner ruling 2026-11-13,
"(a) Use the reader's statistic"). Derived here from the reader's formula,
written out in numpy (births rowsum/total, production per birth colsum/births
over the columns with births > 0, strict '>' at 3.0, '<=' at 0.01), never from
the tool's output. Synthetic kernels where a dest/born exchange leaves every
support equal; the stored exports are re-judged when 00runs/ is present.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from msrnoise.tfm import validate as V

import test_tfm_msre_p10a as T
from path_probe import readable_dir, readable_file
from test_tfm_msre_p10a import world, _no_git_environ  # noqa: F401  (fixtures)

TM = T.TM
LIMIT, FRAC = 3.0, 0.01


def own_stat(m0):
    """Independent numpy statistic: (n_active, ppb max, fraction ppb > 3)."""
    m0 = np.asarray(m0, dtype=float)
    s = m0.sum(axis=1) / m0.sum()
    act = s > 0
    ppb = m0.sum(axis=0)[act] / s[act]
    return int(act.sum()), (float(ppb.max()) if ppb.size else None), \
        (float((ppb > LIMIT).sum()) / ppb.size if ppb.size else 0.0)


# ------------------------------------------------------------------ synthetic kernels

def oriented_m0(n=8, ratio=10.0):
    """M0[d, b] = s_b (0.6 delta_{d,b} + 0.4 delta_{d,b+1 mod n}), s_b ~ ratio^-b:
    production per birth of the true orientation <= 1.67; of its exchange 4.6
    in n - 1 columns."""
    s = ratio ** -np.arange(n, dtype=float)
    s /= s.sum()
    m0 = np.zeros((n, n))
    for b in range(n):
        m0[b, b] += 0.6 * s[b]
        m0[(b + 1) % n, b] += 0.4 * s[b]
    return m0


def kernel_from_m0(m0):
    """A small_kernel whose A and M carry the given M0 (A sums to M0 over time bins)."""
    n = m0.shape[0]
    kern, ea, eb = T.small_kernel(n)
    ta = T._bounds_time(ea)
    A = kern['A_mean']
    A = A * (m0 / A.sum(axis=-1))[..., None]
    kern['A_mean'] = A
    kern['M_mean'] = np.stack([A.sum(axis=-1), (A * ta).sum(axis=-1), (A * ta ** 2).sum(axis=-1)])
    return kern, ea, eb


def exchange(kern):
    return dict(kern, A_mean=np.ascontiguousarray(kern['A_mean'].transpose(1, 0, 2)),
                M_mean=np.ascontiguousarray(kern['M_mean'].transpose(0, 2, 1)))


def test_true_orientation_passes_exchange_fails_with_supports_equal():
    kern, ea, eb = kernel_from_m0(oriented_m0())
    c = T._checks(kern, ea, eb)
    tk4 = c['TK4']
    assert c['TK1']['pass'] and c['TK2']['pass']
    assert tk4['pass'] is True and tk4['orientation']['pass'] is True
    assert tk4['orientation']['production_per_birth_frac_gt_3'] == 0.0
    assert tk4['orientation']['production_per_birth_max'] < 1.7
    # the same kernel read the other way round: 7 of 8 columns above 3
    assert tk4['orientation']['exchanged_reading_frac_gt_3_reported'] == 0.875
    x = T._checks(exchange(kern), ea, eb)
    xt = x['TK4']
    assert x['TK1']['pass'] and x['TK2']['pass']          # nothing else sees it
    assert xt['n_support'] == xt['n_bins_with_sites'] == 8
    assert xt['support_not_sites'] == [] and xt['sites_not_support'] == []
    assert xt['orientation']['production_per_birth_frac_gt_3'] == 0.875
    assert xt['orientation']['pass'] is False
    assert xt['pass'] is False
    assert xt['orientation']['exchanged_reading_frac_gt_3_reported'] == 0.0


def test_orientation_statistic_is_the_readers_on_the_same_matrix():
    rng = np.random.default_rng(5)
    for n in (3, 7, 30):
        m0 = rng.random((n, n)) * (rng.random((n, n)) < 0.6)
        m0[0, 0] += 1.0
        m0[n - 1, :] = 0.0          # a column with no births: inactive, not in the denominator
        m0[n - 1, 0] = 0.0
        m0[1, n - 1] += 5.0 * m0[0, 0]
        for mat, key in ((m0, 'production_per_birth_frac_gt_3'), (m0.T, None)):
            o = TM.tk_orientation(mat)
            n_act, pmax, frac = own_stat(mat)
            ref = V._transposition_mesh(mat)
            assert o['n_active_columns'] == n_act == ref['n_active_columns']
            assert o['production_per_birth_max'] == ref['production_per_birth_max']
            assert o['production_per_birth_max'] == pytest.approx(pmax, rel=1e-14)
            assert o['production_per_birth_frac_gt_3'] == ref['production_per_birth_frac_gt_3']
            assert o['production_per_birth_frac_gt_3'] == frac
        o = TM.tk_orientation(m0)
        assert o['exchanged_reading_frac_gt_3_reported'] == own_stat(m0.T)[2]
        assert o['limit_production_per_birth'] == V.PROD_PER_BIRTH_LIMIT == LIMIT
        assert o['frac_columns_above_limit_max'] == V.PROD_PER_BIRTH_FRAC_MAX == FRAC


def test_inactive_columns_stay_out_of_the_denominator():
    # rows 0, 1 carry births; column 2 has none (row 2 is empty) and is not counted
    m0 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    m0[0, 2] = 0.0
    m0[1, 0] = 20.0            # column 0: 21 production for births 1/22 -> 462 > 3
    o = TM.tk_orientation(m0)
    n_act, _, frac = own_stat(m0)
    assert n_act == 2 and o['n_active_columns'] == 2
    assert frac == 0.5 and o['production_per_birth_frac_gt_3'] == 0.5   # not 1/3
    assert o['pass'] is False


def test_births_are_rows_not_columns():
    """Rows and columns differ: births from the column sums would read the
    exchanged matrix (fails the true orientation)."""
    m0 = oriented_m0()
    o = TM.tk_orientation(m0)
    assert o['production_per_birth_max'] == pytest.approx(own_stat(m0)[1], rel=1e-14)
    assert own_stat(m0)[1] < 1.7 and own_stat(m0.T)[2] == 0.875
    assert o['pass'] is True and TM.tk_orientation(m0.T)['pass'] is False


# ------------------------------------------------------------------ the limit and the fraction

def test_production_per_birth_exactly_at_the_limit_passes_strictly_above_fails():
    assert TM.tk_orientation(np.array([[3.0]]))['pass'] is True       # '>' not '>='
    assert TM.tk_orientation(np.array([[3.0]]))['production_per_birth_max'] == 3.0
    o = TM.tk_orientation(np.array([[np.nextafter(3.0, 4.0)]]))
    assert o['pass'] is False and o['production_per_birth_frac_gt_3'] == 1.0
    o = TM.tk_orientation(np.array([[30.0]]))                          # not 10x loosened
    assert o['pass'] is False


def _hundred_columns(n_above):
    """100 columns: diagonal 0.025 (production per birth T = 2.5 + extras < 3);
    the first n_above columns from the end get a feed-in making them > 3."""
    n = 100
    m0 = 0.025 * np.eye(n)
    for k in range(n_above):
        m0[k, n - 1 - k] += 0.005
    return m0


@pytest.mark.parametrize('n_above, ok', [(0, True), (1, True), (2, False), (5, False),
                                         (19, False)])
def test_fraction_at_and_above_the_maximum(n_above, ok):
    m0 = _hundred_columns(n_above)
    _, _, frac = own_stat(m0)
    assert frac == n_above / 100
    o = TM.tk_orientation(m0)
    assert o['production_per_birth_frac_gt_3'] == frac
    assert o['pass'] is ok           # 0.01 passes ('<='), 0.02, 0.05, 0.19 fail


# ------------------------------------------------------------------ recorded, not raised

def test_no_active_column_is_a_recorded_failure():
    m0 = np.array([[np.inf, 0.0], [0.0, 1.0]])       # births nan/0: no column has births > 0
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        assert V._transposition_mesh(m0)['n_active_columns'] == 0   # the reader would pass it
        o = TM.tk_orientation(m0)
    assert o['n_active_columns'] == 0 and o['pass'] is False and 'error' not in o


@pytest.mark.parametrize('m0', [np.zeros((3, 3)), -np.ones((2, 2)),
                                np.full((2, 2), np.nan)])
def test_tfmdataerror_is_recorded_not_raised(m0):
    with pytest.raises(V.TFMDataError):
        V._transposition_mesh(m0)
    with np.errstate(all='ignore'):
        o = TM.tk_orientation(m0)
    assert o['pass'] is False and o['n_active_columns'] == 0
    assert isinstance(o['error'], str) and 'production' in o['error']
    assert o['production_per_birth_max'] is None


def test_tk_checks_records_zero_production_without_raising():
    kern, ea, eb = T.small_kernel()
    kern['M_mean'][0] = 0.0
    c = T._checks(kern, ea, eb)
    assert c['TK4']['pass'] is False and 'error' in c['TK4']['orientation']


def test_tk4_needs_both_rules():
    kern, ea, eb = kernel_from_m0(oriented_m0())
    # support rule alone fails (a site-free bin) while orientation passes
    c = T._checks(kern, ea, eb, np.array([True] * 7 + [False]))
    assert c['TK4']['orientation']['pass'] is True and c['TK4']['pass'] is False
    # orientation alone fails (see the exchange test): both keys present and consistent
    c = T._checks(exchange(kern), ea, eb)
    assert set(c['TK4']['orientation']) >= {'pass', 'n_active_columns',
                                            'production_per_birth_max',
                                            'production_per_birth_frac_gt_3',
                                            'exchanged_reading_frac_gt_3_reported'}
    assert c['TK4']['pass'] is False


# ------------------------------------------------------------------ export: exit code and manifest

@T.needs_h5py
def test_export_manifest_carries_the_orientation_and_the_exit_code_follows(world):
    r = T.TKRun(world, seed=901)
    assert r.export('C2') == 0
    tk4 = r.kernel('C2').m()['tk_checks']['TK4']
    o = tk4['orientation']
    assert tk4['pass'] is True and o['pass'] is True
    assert set(o) >= {'pass', 'n_active_columns', 'production_per_birth_max',
                      'production_per_birth_frac_gt_3', 'limit_production_per_birth',
                      'frac_columns_above_limit_max', 'exchanged_reading_frac_gt_3_reported'}
    # the manifest value is the reader's statistic of the stored M0
    m0 = r.models['C2']['M'][0]
    ref = V._transposition_mesh(m0)
    assert o['n_active_columns'] == ref['n_active_columns']
    assert o['production_per_birth_max'] == ref['production_per_birth_max']
    assert o['production_per_birth_frac_gt_3'] == ref['production_per_birth_frac_gt_3'] == \
        own_stat(m0)[2]


@T.needs_h5py
def test_export_with_a_failing_orientation_exits_1_and_records_it(world):
    """A model whose M0 has production per birth > 3 in more than 1 % of the born columns
    with the support equal to the sites: TK4 false from the orientation alone, exit 1,
    manifest written."""
    def edit(models):
        for key in ('C2', 'C1'):
            m = models[key]
            m['A'] = m['A'] * 50.0
            m['M'] = m['M'] * 50.0
    r = T.TKRun(world, seed=901, edit=edit)
    code = r.export('C2')
    m = r.kernel('C2').m()
    tk4 = m['tk_checks']['TK4']
    assert tk4['n_support'] == tk4['n_bins_with_sites'] and not tk4['support_not_sites']
    assert tk4['orientation']['pass'] is False and tk4['pass'] is False
    assert m['tk_checks']['pass']['TK4'] is False
    assert code == 1


# ------------------------------------------------------------------ the stored exports

RJ = 'tfm_msre/2026-11-13/p10a-h-r2'
NAMES = ('seed901_C2', 'seed901_C1', 'seed902_C2', 'seed902_C1', 'pilot900_C2', 'pilot900_C1')


def _records_root():
    """Evaluated at run time (path_probe: no raise at import or on EACCES)."""
    env = os.environ.get(T.RUNS_ENV)
    for p in ([Path(env)] if env else []) + [T.ROOT / '00runs']:
        if readable_dir(p / 'msre-p10a-r1-exports'):
            return p
    return None


def _stored(root, name):
    rel = T.KERNELS[tuple(name.split('_'))]
    d = root / rel
    if not (readable_file(d / 'manifest.json') and readable_file(d / TM.TK_NPZ)):
        pytest.skip(f'{rel} is absent')
    return d


def _judge(root, d, exchanged=False):
    import h5py
    src = root / T.BANKS / 'source.h5'
    if not readable_file(src):
        pytest.skip('source.h5 is absent')
    mf = json.loads((d / 'manifest.json').read_text())
    with np.load(d / TM.TK_NPZ) as z:
        kern = {k: np.array(z[k]) for k in ('A_mean', 'M_mean', 'hist_B_mean',
                                            'global_moments_mean', 'time_bin_moments_B_mean',
                                            'edges_A_s', 'edges_B_s')}
    with h5py.File(src, 'r') as f:
        bank = f['source_bank'][()]
    mesh = mf['meshes'][mf['mesh_key']]
    sb = TM.site_bins(bank, mesh)
    has = np.zeros(int(mesh['n_bins']), dtype=bool)
    has[sb[sb >= 0]] = True
    if exchanged:
        kern = exchange(kern)
    return TM.tk_checks(kern, kern['edges_A_s'], kern['edges_B_s'], has,
                        int(np.count_nonzero(sb < 0))), kern


@pytest.mark.skipif(not T.HAVE_H5PY, reason='h5py is not importable')
@pytest.mark.parametrize('name', NAMES)
def test_stored_exports_pass_the_hardened_tk4_and_their_exchange_fails(name):
    root = _records_root()
    if root is None:
        pytest.skip('00runs/ records are absent')
    d = _stored(root, name)
    chk, kern = _judge(root, d)
    stored = json.loads((d / 'manifest.json').read_text())['tk_checks']
    assert all(chk[k]['pass'] for k in ('TK1', 'TK2', 'TK4')), name
    assert chk['TK1']['pass'] == stored['pass']['TK1'] and chk['TK2']['pass'] == \
        stored['pass']['TK2']
    o = chk['TK4']['orientation']
    assert o['production_per_birth_frac_gt_3'] == 0.0
    assert o['production_per_birth_max'] < LIMIT
    # the statistic is the reader's on the stored M0
    ref = V._transposition_mesh(kern['M_mean'][0])
    assert o['production_per_birth_max'] == ref['production_per_birth_max']
    assert o['n_active_columns'] == ref['n_active_columns']
    x, _ = _judge(root, d, exchanged=True)
    assert x['TK4']['pass'] is False and x['TK4']['orientation']['pass'] is False
    frac = x['TK4']['orientation']['production_per_birth_frac_gt_3']
    assert frac > FRAC and frac == own_stat(kern['M_mean'][0].T)[2]
    if name.endswith('C1'):          # the support rule cannot see C1's exchange
        assert x['TK4']['n_support'] == x['TK4']['n_bins_with_sites']
        assert not x['TK4']['support_not_sites'] and not x['TK4']['sites_not_support']


def test_the_rejudgment_record_agrees_when_present():
    root = _records_root()
    p = None if root is None else root / RJ / 'rejudge.json'
    if p is None or not readable_file(p):
        pytest.skip('the p10a-h-r2 record is absent')
    rec = json.loads(p.read_text())
    assert all(rec['criteria'].values())
    assert set(rec['exports']) == set(NAMES)
    assert hashlib.sha256(p.read_bytes()).hexdigest().startswith('6bd9a223')


def test_a_only_exchange_is_not_seen_by_orientation_but_by_tk1():
    """R11: the orientation rule reads M only; an exchange of A alone breaks sum_A = M0 (TK1)."""
    kern, ea, eb = kernel_from_m0(oriented_m0())
    bad = dict(kern, A_mean=np.ascontiguousarray(kern['A_mean'].transpose(1, 0, 2)))
    c = T._checks(bad, ea, eb)
    assert c['TK4']['orientation']['pass'] is True
    assert c['TK1']['pass'] is False
