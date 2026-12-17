"""TASK-20261121-03 P3-Mf: the transposition check of ``python -m msrnoise.tfm``
judges only well-resolved born columns (owner 2026-11-24, 'Check ignores
noisy bins'; original: every active column judged against the 1.5 limit).

The rule restated from the card's execution record (never from the
implementer's notes): a born column j enters a per-birth ratio
``r_j = N_j / s_j`` (``N_j = sum_d X[d, j]``, s_j the births) only when it is
active (s_j > 0) and the ratio's relative error
``e_j = sqrt((sigma_N_j / N_j)^2 + (sigma_R_j / R_j)^2)`` is finite and
strictly below 0.2. The sigmas are the export's per-bin std summed in
quadrature over the bins of the sum; ``R_j = sum_b M0[j, b]`` (births are
the row sums of M0, so their error is the row's); a delayed-column kernel's
births are exact source shares (no birth term). Each ratio (production,
absorption, born-type absorption at moment 0) keeps its own judged set; the
excluded columns are recorded with e_j, the ratio and the reason; a ratio
with no judged column is refused (never a vacuous pass); the share of
production-per-birth values above 3 is taken over the judged columns only.
TK4 (``tools/tfm_msre.py tk_orientation``) keeps its rule: it reads
``validate._transposition_mesh``, which is unchanged (owner 'No, leave TK4').

References are this module's own: the ratios, the quadrature errors and the
verdicts are recomputed from the written arrays with ``math.fsum`` loops.
Synthetic exports come from the existing builders (``test_tfm_c_p6`` MG
eigenvalue exports and fixed-source kernels, ``test_tfm_msre_p7``
delayed-column kernels). The record test of seed 15 (the P3-M stop) reads
the gitignored ``00runs/`` export and runs only with
``MSRNOISE_P3MF_RECORD=1`` (or the path of a ``00runs`` directory); it
skips without the export.

No transport, no git (every GIT_* variable is removed for each test).
"""
from __future__ import annotations

import inspect
import math
import os
import shutil
import statistics
import subprocess
from pathlib import Path

import numpy as np
import pytest

from msrnoise import tfm
from msrnoise.tfm import validate as V

import test_tfm_c_p1 as P1
import test_tfm_c_p6 as P6
import test_tfm_msre_p7 as P7
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
E_MAX = 0.2                    # owner 2026-11-24
ABS_MAX, PROD_LIMIT, FRAC_MAX = 1.5, 3.0, 0.01
TR = 'transposition'
PROD, ABS, COLL = 'production_per_birth', 'absorption_per_birth', 'absorption_collision'


@pytest.fixture(autouse=True)
def _no_git_env(monkeypatch):
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


# ------------------------------------------------------------------ the reference

def _fsum(v) -> float:
    return math.fsum(float(x) for x in np.ravel(v))


def _quad(v) -> float:
    return math.sqrt(math.fsum(float(x) * float(x) for x in np.ravel(v)))


def ref_ratio(X, Xs, births, births_rel) -> dict:
    """One ratio over the born columns: X, Xs (..., born), born axis last."""
    out = {'judged': [], 'r_judged': [], 'excluded': [], 'e': [], 'r_excluded': [],
           'n_active': 0, 'r_all': []}
    for j in range(births.size):
        if not births[j] > 0:
            continue
        out['n_active'] += 1
        N, sig = _fsum(X[..., j]), _quad(Xs[..., j])
        r = N / float(births[j])
        out['r_all'].append(r)
        if N == 0.0:
            e = math.nan if sig == 0.0 else math.inf
        else:
            e = math.sqrt((sig / abs(N)) ** 2 + float(births_rel[j]) ** 2)
        if math.isfinite(e) and e < E_MAX:
            out['judged'].append(j)
            out['r_judged'].append(r)
        else:
            out['excluded'].append(j)
            out['e'].append(e)
            out['r_excluded'].append(r)
    return out


def ref_births(m0, m0s):
    R = np.array([_fsum(m0[d, :]) for d in range(m0.shape[0])])
    s = R / math.fsum(R)
    br = np.array([_quad(m0s[j, :]) / abs(R[j]) if s[j] > 0 else math.inf
                   for j in range(R.size)])
    return s, br


def ref_eigen(a, key) -> dict:
    """The three ratios of an eigenvalue export's mesh (MG or CE)."""
    m0, m0s = a[f'{key}_nu_fission_mom_mean'][0], a[f'{key}_nu_fission_mom_std'][0]
    s, br = ref_births(m0, m0s)
    out = {PROD: ref_ratio(m0, m0s, s, br),
           ABS: ref_ratio(a[f'{key}_absorption_mean'], a[f'{key}_absorption_std'], s, br)}
    if f'{key}_bt_absorption_mom_mean' in a:
        out[COLL] = ref_ratio(a[f'{key}_bt_absorption_mom_mean'][:, 0],
                              a[f'{key}_bt_absorption_mom_std'][:, 0], s, br)
    return out


def ref_dc(a, key) -> dict:
    s = np.asarray(a[f'{key}_source_share'], dtype=float)
    z = np.zeros_like(s)
    return {PROD: ref_ratio(a[f'{key}_nu_fission_mean'], a[f'{key}_nu_fission_std'], s, z),
            ABS: ref_ratio(a[f'{key}_absorption_mean'], a[f'{key}_absorption_std'], s, z)}


def ref_fs(a) -> dict:
    m0, m0s = a['M_mean'][0], a['M_std'][0]
    s, br = ref_births(m0, m0s)
    return {PROD: ref_ratio(m0, m0s, s, br)}


def ref_refused(ratios: dict, *, filtered=True) -> list:
    """The refusing items of one mesh under the rule (filtered) or under the
    original rule (every active column judged)."""
    bad = []
    for k, r in ratios.items():
        vals = r['r_judged'] if filtered else r['r_all']
        if not vals:
            bad.append(f'{k}: none judged')
            continue
        if k == PROD and sum(v > PROD_LIMIT for v in vals) / len(vals) > FRAC_MAX:
            bad.append(f'{k}: frac')
        if k in (ABS, COLL) and max(vals) > ABS_MAX:
            bad.append(f'{k}: max')
    return bad


def assert_record(v: dict, ratios: dict) -> None:
    """The record of one mesh equals the reference: judged counts, the
    excluded columns with e_j, ratio and reason, and the judged values."""
    assert set(v['judged']) == set(ratios)
    for k, r in ratios.items():
        rec = v['judged'][k]
        assert rec['n_judged_columns'] == len(r['judged']), k
        ex = rec['excluded']
        assert ex['columns'] == r['excluded'], k
        assert len(ex['relative_error']) == len(ex['ratio']) == len(ex['reason']) == len(
            r['excluded'])
        for e_rec, e_ref, rr, rref, why in zip(ex['relative_error'], r['e'], ex['ratio'],
                                               r['r_excluded'], ex['reason']):
            assert rr == pytest.approx(rref, rel=1e-12)
            if math.isfinite(e_ref):
                assert e_rec == pytest.approx(e_ref, rel=1e-12), (k, e_rec, e_ref)
                assert why.startswith('relative error ') and why.endswith(f'>= {E_MAX}'), why
                assert float(why.split()[2]) == pytest.approx(e_ref, rel=5e-3), why
            else:
                x = float(e_rec)         # the record writes a non-finite e_j as a string
                assert (math.isnan(x) if math.isnan(e_ref) else x == e_ref), (e_rec, e_ref)
                assert why == 'relative error not finite (zero column sum)', why
    assert v['n_active_columns'] == ratios[PROD]['n_active']
    p = ratios[PROD]['r_judged']
    if p:
        assert v['production_per_birth_max'] == pytest.approx(max(p), rel=1e-12)
        assert v['production_per_birth_frac_gt_3'] == sum(x > PROD_LIMIT for x in p) / len(p)
    else:
        assert v['production_per_birth_max'] is None
        assert v['production_per_birth_frac_gt_3'] is None
    if ABS in ratios:
        q = ratios[ABS]['r_judged']
        if q:
            assert v['absorption_per_birth_max'] == pytest.approx(max(q), rel=1e-12)
            assert v['absorption_per_birth_median'] == pytest.approx(statistics.median(q),
                                                                     rel=1e-12)
        else:
            assert v['absorption_per_birth_max'] is None
            assert v['absorption_per_birth_median'] is None
    if COLL in ratios:
        c = ratios[COLL]['r_judged']
        assert (v['absorption_collision'] == pytest.approx(max(c), rel=1e-12) if c
                else v['absorption_collision'] is None)


def record(root):
    return tfm.open_artifact(root, strict=False).checks


def check_mg(e, *, refused: bool):
    """Open an MG export, compare every mesh's record with the reference and
    the verdict with the reference's and the expected one."""
    rec = record(e.root)
    t = rec.checks[TR]
    for key in e.m()['meshes']:
        assert_record(t['values'][key], ref_eigen(e.arrays, key))
    want = any(ref_refused(ref_eigen(e.arrays, k)) for k in e.m()['meshes'])
    assert want is refused
    assert rec.refusals == ([TR] if refused else []), rec.to_dict()['checks']
    return rec, t


# ------------------------------------------------------------------ edits

def _noisy_offdiag(m, s, j, f):
    """std f |X[d, j]| on the entries d != j of column j (the column's own
    sum error; row j untouched)."""
    for d in range(m.shape[-2]):
        if d != j:
            s[..., d, j] = f * np.abs(m[..., d, j])


def edit_abs(key, j, *, f=None, scale=1.0, std=None):
    def fn(a):
        m, s = a[f'{key}_absorption_mean'].copy(), a[f'{key}_absorption_std'].copy()
        m[:, j] *= scale
        s[:, j] = P6.STD_FRAC * np.abs(m[:, j])
        if f is not None:
            _noisy_offdiag(m, s, j, f)
        if std is not None:
            s[:, j] = std(m[:, j])
        a[f'{key}_absorption_mean'], a[f'{key}_absorption_std'] = m, s
    return fn


def edit_coll(key, j, *, f=None, scale=1.0, f_m1=None):
    def fn(a):
        m = a[f'{key}_bt_absorption_mom_mean'].copy()
        s = a[f'{key}_bt_absorption_mom_std'].copy()
        m[:, 0, :, j] *= scale
        s[:, 0, :, j] = P6.STD_FRAC * np.abs(m[:, 0, :, j])
        if f is not None:
            _noisy_offdiag(m[:, 0], s[:, 0], j, f)
        if f_m1 is not None:
            s[:, 1, :, j] = f_m1 * np.abs(m[:, 1, :, j])
        a[f'{key}_bt_absorption_mom_mean'], a[f'{key}_bt_absorption_mom_std'] = m, s
    return fn


def chain(*fns):
    def fn(a):
        for g in fns:
            g(a)
    return fn


@pytest.fixture
def mg(tmp_path):
    return P6.make_mg_eigen(tmp_path, C=1)


# ================================================================ 1. constants, control

def test_limit_constants_and_recorded_rule(mg):
    """The limit is 0.2 (owner 2026-11-24); the other limits unchanged; the
    record carries the limit and the column rule."""
    assert V.TRANSPOSITION_REL_ERR_MAX == E_MAX
    assert (V.ABS_PER_BIRTH_MAX, V.PROD_PER_BIRTH_LIMIT, V.PROD_PER_BIRTH_FRAC_MAX) == (
        ABS_MAX, PROD_LIMIT, FRAC_MAX)
    rec = record(mg.root)
    lim = rec.checks[TR]['limits']
    assert lim['relative_error_max'] == E_MAX
    assert (lim['absorption_per_birth_max'], lim['production_per_birth_limit'],
            lim['frac_columns_above_limit_max']) == (ABS_MAX, PROD_LIMIT, FRAC_MAX)
    assert 'quadrature' in lim['judged_column_rule']


def test_control_judges_every_active_column(mg):
    """The builder's exports (2 % std everywhere): every active column is
    judged in every ratio; Q4's bin 2 (no births) is not a column at all."""
    rec, t = check_mg(mg, refused=False)
    for key in ('X3', 'Q4'):
        v = t['values'][key]
        assert v['n_active_columns'] == 3
        for k in (PROD, ABS, COLL):
            assert v['judged'][k]['n_judged_columns'] == 3
            assert v['judged'][k]['excluded']['columns'] == []


# ================================================================ 2. column_ratio unit

@pytest.mark.parametrize('how', ['numerator', 'births'])
def test_column_ratio_boundary_is_strict(how):
    """e_j exactly 0.2 (the double) is excluded, the next double below is
    judged; from the numerator term alone and from the births term alone."""
    below = np.nextafter(E_MAX, 0.0)
    for e, kept in ((E_MAX, False), (below, True), (0.4, False), (0.0, True)):
        num, sig = np.array([1.0]), np.array([e if how == 'numerator' else 0.0])
        br = np.array([e if how == 'births' else 0.0])
        out = V._column_ratio(num, sig, np.array([True]), np.array([0.5]), br)
        assert out['n_judged_columns'] == int(kept), (e, how)
        assert out['excluded']['columns'] == ([] if kept else [0])
        if not kept:
            assert out['excluded']['relative_error'] == [e]
            assert out['excluded']['ratio'] == [2.0]


def test_column_ratio_records_mesh_indices_of_active_columns():
    """Excluded columns are named by their mesh index, not by their position
    among the active columns; inactive columns are neither judged nor
    excluded; a zero column sum is excluded as not finite."""
    act = np.array([False, True, False, True, True])
    num = np.array([5.0, 1.0, 7.0, 0.0, 2.0])
    sig = np.array([0.0, 0.5, 9.0, 0.0, 0.1])
    out = V._column_ratio(num, sig, act, np.array([0.0, 0.5, 0.0, 0.25, 0.25]), np.zeros(5))
    assert out['n_active_columns'] == 3 and out['n_judged_columns'] == 1
    assert list(out['judged_columns']) == [4] and list(out['judged']) == [8.0]
    assert out['excluded']['columns'] == [1, 3]
    assert out['excluded']['relative_error'][0] == 0.5
    assert math.isnan(out['excluded']['relative_error'][1])
    assert out['excluded']['reason'] == ['relative error 0.5 >= 0.2',
                                         'relative error not finite (zero column sum)']


# ================================================================ 3. noisy columns excluded

@pytest.mark.parametrize('key,j', [('X3', 1), ('Q4', 3)])
def test_noisy_absorption_column_is_excluded_and_recorded(mg, key, j):
    """Absorption column j tripled (above 1.5 per birth) with std 0.6 |X| on
    its off-diagonal entries: excluded from the absorption ratio only, with
    its e_j (quadrature), ratio and reason; the export passes, where the
    original rule refuses it. Q4's column 3 is the fourth bin, the third
    active column (mesh index recorded)."""
    mg.rewrite(edit_abs(key, j, f=0.6, scale=3.0))
    ref = ref_eigen(mg.arrays, key)
    assert ref[ABS]['excluded'] == [j] and ref[ABS]['e'][0] > 0.25
    assert ref[PROD]['excluded'] == ref[COLL]['excluded'] == []
    assert ref_refused(ref, filtered=False) == [f'{ABS}: max']
    rec, t = check_mg(mg, refused=False)
    ex = t['values'][key]['judged'][ABS]['excluded']
    assert ex['columns'] == [j] and ex['ratio'][0] > 2.0


def _f_for(a, key, j, target, br):
    """The factor f of std f |X[d, j]| on every entry of absorption column j
    giving a quadrature e_j of `target` with the births term br."""
    col = a[f'{key}_absorption_mean'][:, j] * 3.0
    return math.sqrt(target ** 2 - br ** 2) * _fsum(col) / _quad(col)


@pytest.mark.parametrize('target,kept', [(0.15, True), (0.225, False)])
def test_quadrature_decides_the_column(mg, target, kept):
    """The column error is the quadrature sum: a column at quadrature e 0.15
    whose linear-sum e is above 0.2 is judged (and refused at 3x absorption);
    one at 0.225 whose largest single std gives e below 0.2 is excluded."""
    key, j = 'X3', 1
    _, br = ref_births(mg.arrays[f'{key}_nu_fission_mom_mean'][0],
                       mg.arrays[f'{key}_nu_fission_mom_std'][0])
    f = _f_for(mg.arrays, key, j, target, br[j])
    mg.rewrite(edit_abs(key, j, scale=3.0, std=lambda c: f * np.abs(c)))
    ref = ref_eigen(mg.arrays, key)
    col = mg.arrays[f'{key}_absorption_mean'][:, j]
    s = mg.arrays[f'{key}_absorption_std'][:, j]
    lin = math.hypot(_fsum(s) / _fsum(col), br[j])
    mx = math.hypot(float(s.max()) / _fsum(col), br[j])
    assert (ref[ABS]['excluded'] == []) is kept
    if kept:
        assert lin > 0.21
    else:
        assert mx < 0.19 and ref[ABS]['e'][0] == pytest.approx(target, rel=1e-9)
    check_mg(mg, refused=kept)


def test_births_error_excludes_the_column_from_every_ratio(mg):
    """sigma_R_j / R_j from row j of the M0 std (off-diagonal entries of row
    j at g |M0|, column j's own std unchanged): e_j carries the births term,
    column j leaves all three ratios, and a tripled absorption column j
    passes. A births error taken over column j (not row j), or e_j from the
    numerator alone, would judge it and refuse."""
    key, j = 'X3', 2

    def fn(a):
        s = a[f'{key}_nu_fission_mom_std'].copy()
        m0 = a[f'{key}_nu_fission_mom_mean'][0]
        for b in range(m0.shape[1]):
            if b != j:
                s[0, j, b] = 0.6 * abs(m0[j, b])
        a[f'{key}_nu_fission_mom_std'] = s
    mg.rewrite(chain(fn, edit_abs(key, j, scale=3.0)))
    ref = ref_eigen(mg.arrays, key)
    _, br = ref_births(mg.arrays[f'{key}_nu_fission_mom_mean'][0],
                       mg.arrays[f'{key}_nu_fission_mom_std'][0])
    assert br[j] > 0.3
    assert ref[ABS]['excluded'] == ref[COLL]['excluded'] == ref[PROD]['excluded'] == [j]
    assert ref_refused(ref, filtered=False) == [f'{ABS}: max']
    check_mg(mg, refused=False)


def test_noisy_production_column_is_excluded_from_production_only(mg):
    """One off-diagonal M0 std entry (d0, j) at 0.3 N_j, with R_d0 three
    times N_j: production column j is excluded (e_j from its column), the
    births of row d0 stay resolved, the other ratios keep column j."""
    key, j, d0 = 'X3', 2, 1

    def fn(a):
        s = a[f'{key}_nu_fission_mom_std'].copy()
        m0 = a[f'{key}_nu_fission_mom_mean'][0]
        s[0, d0, j] = 0.3 * _fsum(m0[:, j])
        a[f'{key}_nu_fission_mom_std'] = s
    mg.rewrite(fn)
    ref = ref_eigen(mg.arrays, key)
    assert ref[PROD]['excluded'] == [j] and ref[PROD]['e'][0] > 0.29
    assert ref[ABS]['excluded'] == ref[COLL]['excluded'] == []
    rec, t = check_mg(mg, refused=False)
    assert t['values'][key]['judged'][PROD]['n_judged_columns'] == 2


def test_noisy_collision_column_moment_0_is_excluded(mg):
    """Born-type absorption column j at moment 0 tripled with noisy std (moment
    0's): excluded from the collision ratio only, the export passes."""
    key, j = 'Q4', 1
    mg.rewrite(edit_coll(key, j, f=0.8, scale=3.0))
    ref = ref_eigen(mg.arrays, key)
    assert ref[COLL]['excluded'] == [j] and ref[ABS]['excluded'] == []
    assert ref_refused(ref, filtered=False) == [f'{COLL}: max']
    check_mg(mg, refused=False)


def test_collision_error_is_moment_0s_not_moment_1s(mg):
    """Moment 1's std of the born-type absorption made huge (10 |X|) on column
    j, moment 0 well resolved and tripled: column j stays judged and the
    export is refused by absorption_collision."""
    key, j = 'X3', 0
    mg.rewrite(edit_coll(key, j, scale=3.0, f_m1=10.0))
    ref = ref_eigen(mg.arrays, key)
    assert ref[COLL]['excluded'] == []
    rec, t = check_mg(mg, refused=True)
    assert f'{key}: absorption_collision' in t['detail']


def test_noisy_zero_column_is_excluded_as_not_finite(mg):
    """A zero absorption column: e_j not finite (0/0 with zero std, inf with
    a positive std), excluded with that reason, never judged."""
    for key, j, std in (('X3', 0, 0.0), ('Q4', 3, 1e-3)):
        mg.rewrite(edit_abs(key, j, scale=0.0, std=lambda c, v=std: np.full_like(c, v)))
    ref_x, ref_q = ref_eigen(mg.arrays, 'X3'), ref_eigen(mg.arrays, 'Q4')
    assert math.isnan(ref_x[ABS]['e'][0]) and ref_q[ABS]['e'][0] == math.inf
    rec, t = check_mg(mg, refused=False)
    assert t['values']['X3']['judged'][ABS]['n_judged_columns'] == 2


# ================================================================ 4. per-ratio sets

@pytest.mark.parametrize('noisy', [ABS, COLL])
def test_each_ratio_keeps_its_own_column_set(mg, noisy):
    """Column j noisy in one absorption ratio only and tripled (resolved) in
    the other: the other ratio still judges j and refuses."""
    key, j = 'X3', 1
    if noisy == ABS:
        mg.rewrite(chain(edit_abs(key, j, f=0.8), edit_coll(key, j, scale=3.0)))
        other = COLL
    else:
        mg.rewrite(chain(edit_coll(key, j, f=0.8), edit_abs(key, j, scale=3.0)))
        other = ABS
    ref = ref_eigen(mg.arrays, key)
    assert ref[noisy]['excluded'] == [j] and ref[other]['excluded'] == []
    assert ref_refused(ref) == [f'{other}: max']
    rec, t = check_mg(mg, refused=True)
    assert f'{key}: {other if other == COLL else "absorption_per_birth_max"}' in t['detail']
    assert t['values'][key]['judged'][noisy]['excluded']['columns'] == [j]


# ================================================================ 5. no column qualifies

@pytest.mark.parametrize('which', [ABS, COLL, 'births'])
def test_no_judged_column_is_refused(mg, which):
    """Every column of a ratio noisy (0.5 |X| everywhere): refused with a
    'cannot judge' message, never a vacuous pass; the births case (M0 std
    0.5 |M0|) empties all three ratios. The other mesh is not named."""
    key = 'Q4'
    if which == ABS:
        mg.rewrite(lambda a: a.update({f'{key}_absorption_std':
                                       0.5 * np.abs(a[f'{key}_absorption_mean'])}))
    elif which == COLL:
        mg.rewrite(lambda a: a.update({f'{key}_bt_absorption_mom_std':
                                       0.5 * np.abs(a[f'{key}_bt_absorption_mom_mean'])}))
    else:
        mg.rewrite(lambda a: a.update({f'{key}_nu_fission_mom_std':
                                       0.5 * np.abs(a[f'{key}_nu_fission_mom_mean'])}))
    ref = ref_eigen(mg.arrays, key)
    names = [ABS] if which == ABS else [COLL] if which == COLL else [PROD, ABS, COLL]
    for k in names:
        assert ref[k]['judged'] == [] and len(ref[k]['excluded']) == 3
    rec, t = check_mg(mg, refused=True)
    for k in names:
        assert (f'{key}: no active column of {k} has relative error < {E_MAX} (3 active)'
                in t['detail']), t['detail']
    assert 'X3:' not in t['detail']


# ================================================================ 6. boundary at 0.2

@pytest.mark.parametrize('at,refused', [('equal', False), ('below', True)])
def test_boundary_exactly_0_2_end_to_end(mg, at, refused):
    """Absorption column j tripled, its std one entry s with e_j = s / A_j
    exactly the double 0.2 (births term 0: M0 std of row j zero): excluded,
    the export passes; at the next double below it is judged and refused."""
    key, j = 'X3', 1

    def fn(a):
        s = a[f'{key}_nu_fission_mom_std'].copy()
        s[0, j, :] = 0.0
        a[f'{key}_nu_fission_mom_std'] = s
        m = a[f'{key}_absorption_mean'].copy()
        m[:, j] *= 3.0
        a[f'{key}_absorption_mean'] = m
        A = m.sum(axis=0)[j]
        want = E_MAX if at == 'equal' else np.nextafter(E_MAX, 0.0)
        x = 0.2 * A
        for _ in range(200):
            e = np.sqrt((np.sqrt(np.sum(np.array([x, 0.0, 0.0]) ** 2)) / np.abs(A)) ** 2
                        + 0.0 ** 2)
            if e == want:
                break
            x = np.nextafter(x, np.inf if e < want else -np.inf)
        assert e == want
        st = a[f'{key}_absorption_std'].copy()
        st[:, j] = 0.0
        st[0, j] = x
        a[f'{key}_absorption_std'] = st
    mg.rewrite(fn)
    ref = ref_eigen(mg.arrays, key)
    assert ref_refused(ref, filtered=False) == [f'{ABS}: max']
    rec = record(mg.root)
    ex = rec.checks[TR]['values'][key]['judged'][ABS]['excluded']
    if refused:
        assert ex['columns'] == [] and rec.refusals == [TR]
    else:
        assert ex['columns'] == [j] and ex['relative_error'] == [E_MAX]
        assert rec.refusals == []


# ================================================================ 7. transposed still refused

def test_well_resolved_transposed_absorption_is_refused(mg):
    """The transpose of X3's absorption (std transposed with it, 2 %): every
    column judged and the maximum above 1.5: refused, as before P3-Mf."""
    key = 'X3'
    mg.rewrite(lambda a: a.update({f'{key}_absorption_mean':
                                   np.ascontiguousarray(a[f'{key}_absorption_mean'].T),
                                   f'{key}_absorption_std':
                                   np.ascontiguousarray(a[f'{key}_absorption_std'].T)}))
    ref = ref_eigen(mg.arrays, key)
    assert ref[ABS]['excluded'] == [] and max(ref[ABS]['r_judged']) > 2.0
    rec, t = check_mg(mg, refused=True)
    assert f'{key}: absorption_per_birth_max' in t['detail']


# ================================================================ 8. production share (big mesh)

N_BIG = 400


def _big_mg(tmp_path, monkeypatch, high, noisy):
    """A 20 x 20 x 1 MG mesh (400 active bins): production of born columns
    `high` four times larger (production per birth about 3.9), and columns
    `noisy` excluded by a diagonal M0 std of 0.5 R_j."""
    g = np.ones(N_BIG)
    g[list(high)] = 4.0

    class Model(P6.MGModel):
        def bt_nu(self, t, d, b):
            return super().bt_nu(t, d, b) * g[b]
    monkeypatch.setattr(P6, 'MGModel', Model)
    u = [1.0 + 0.1 * (i % 7) for i in range(N_BIG)]
    spec = {'dims': (20, 20, 1), 'll': (0.0, 0.0, 0.0), 'ur': (40.0, 40.0, 20.0), 'u': u}
    e = P6.make_mg_eigen(tmp_path, C=1, keys=('X3',), mesh_specs={'X3': spec})

    def fn(a):
        s = a['X3_nu_fission_mom_std'].copy()
        R = a['X3_nu_fission_mom_mean'][0].sum(axis=1)
        for j in noisy:
            s[0, j, j] = 0.5 * R[j]
        a['X3_nu_fission_mom_std'] = s
    e.rewrite(fn)
    return e


def test_production_share_is_over_judged_columns(tmp_path, monkeypatch):
    """3 resolved columns above 3 among 200 judged (200 others excluded):
    3/200 = 1.5 % > 1 %, refused; over all 400 active columns it would be
    0.75 % (a pass)."""
    high, noisy = (10, 150, 388), range(1, N_BIG, 2)
    e = _big_mg(tmp_path, monkeypatch, high, noisy)
    ref = ref_eigen(e.arrays, 'X3')
    p = ref[PROD]
    assert p['n_active'] == N_BIG and len(p['judged']) == 200
    assert sorted(j for j, r in zip(p['judged'], p['r_judged']) if r > PROD_LIMIT) == list(high)
    assert min(r for r in p['r_judged'] if r > PROD_LIMIT) > 3.3
    assert ref_refused(ref, filtered=False) == []
    rec, t = check_mg(e, refused=True)
    v = t['values']['X3']
    assert v['production_per_birth_frac_gt_3'] == 3 / 200
    assert 'X3: 1.500% of active columns judged (200 with relative error < 0.2)' in t['detail']


def test_noisy_columns_above_3_are_not_counted(tmp_path, monkeypatch):
    """5 columns above 3, all noisy: excluded, share 0 over 395 judged, pass;
    the original rule (5/400 = 1.25 %) refuses."""
    high = (1, 3, 5, 7, 9)
    e = _big_mg(tmp_path, monkeypatch, high, high)
    ref = ref_eigen(e.arrays, 'X3')
    assert ref[PROD]['excluded'] == list(high)
    assert ref_refused(ref, filtered=False) == [f'{PROD}: frac']
    rec, t = check_mg(e, refused=False)
    assert t['values']['X3']['production_per_birth_frac_gt_3'] == 0.0
    assert t['values']['X3']['judged'][PROD]['n_judged_columns'] == N_BIG - 5


# ================================================================ 9. fixed-source kernel

def test_fixed_source_kernel_excludes_a_noisy_production_column(tmp_path):
    """A fixed-source kernel (production only, M0 = M_mean[0], its std
    M_std[0]): one moment-0 std entry (d0, j) at 0.3 N_j (R_d0 three times
    N_j) excludes column j with its e_j; nothing else. Moment 1's std (a
    different scale) would leave it judged."""
    f = P6.make_fs(tmp_path, kind='mg', key='X3')
    j, d0 = 2, 1

    def fn(a):
        s = a['M_std'].copy()
        s[0, d0, j] = 0.3 * _fsum(a['M_mean'][0][:, j])
        a['M_std'] = s
    f.rewrite(fn)
    ref = ref_fs(f.arrays)
    assert ref[PROD]['excluded'] == [j] and ref[PROD]['e'][0] > 0.29
    rec = record(f.root)
    assert rec.refusals == []
    assert_record(rec.checks[TR]['values']['X3'], ref)


# ================================================================ 10. delayed-column kernel

@pytest.fixture
def dc(tmp_path, monkeypatch):
    w = P7.World(tmp_path, monkeypatch)
    return P7.exported(w)[1]


def check_dc(k, *, refused):
    rec = k.record()
    t = rec.checks[TR]
    a = k.a()
    for key in ('C2', 'C1'):
        assert_record(t['values'][key], ref_dc(a, key))
    assert any(ref_refused(ref_dc(a, key)) for key in ('C2', 'C1')) is refused
    assert rec.refusals == ([TR] if refused else []), rec.refusals
    return rec, t


def _dc_edit(stem, key, j, *, f=None, scale=1.0, everywhere=None, std=None):
    def fn(a):
        m, s = a[f'{key}_{stem}_mean'].copy(), a[f'{key}_{stem}_std'].copy()
        if everywhere is not None:
            s = everywhere * np.abs(m)
        elif std is not None:
            s[:, j] = std(m[:, j])
        else:
            m[:, j] *= scale
            s[:, j] = 0.01 * np.abs(m[:, j])
            if f is not None:
                _noisy_offdiag(m, s, j, f)
        a[f'{key}_{stem}_mean'], a[f'{key}_{stem}_std'] = m, s
    return fn


def test_dc_control(dc):
    """The kernel of the synthetic world passes with every source column
    judged (C2: 8 source bins, C1: 3)."""
    rec, t = check_dc(dc, refused=False)
    assert t['values']['C2']['judged'][ABS]['n_judged_columns'] == 8


def test_dc_noisy_absorption_column_is_excluded_without_a_share_term(dc):
    """A delayed-column kernel's births are exact source shares: e_j is the
    absorption column's quadrature error alone (std |X| off the diagonal of
    column j); the column is excluded and recorded, the others judged. (The
    means are untouched: the kernel's identities tie them across meshes.)"""
    a = dc.a()
    j = int(np.flatnonzero(a['C2_source_share'] > 0)[3])
    dc.rewrite(_dc_edit('absorption', 'C2', j, f=1.0))
    a = dc.a()
    ref = ref_dc(a, 'C2')
    m, s = a['C2_absorption_mean'][:, j], a['C2_absorption_std'][:, j]
    assert ref[ABS]['excluded'] == [j] and ref[PROD]['excluded'] == []
    assert ref[ABS]['e'][0] == pytest.approx(_quad(s) / _fsum(m), rel=1e-14)
    assert ref[ABS]['e'][0] > 0.25
    rec, t = check_dc(dc, refused=False)
    assert t['values']['C2']['judged'][ABS]['excluded']['relative_error'][0] == pytest.approx(
        _quad(s) / _fsum(m), rel=1e-12)
    assert t['values']['C2']['judged'][ABS]['n_judged_columns'] == 7


def test_dc_production_share_over_judged_columns(dc):
    """C2 production: one resolved column at 4x (above 3 per birth) and one
    noisy column: the share is 1/7 of the judged columns, the noisy one is
    recorded; the kernel is refused by the production share."""
    a = dc.a()
    src = np.flatnonzero(a['C2_source_share'] > 0)
    hi, nz = int(src[1]), int(src[5])
    dc.rewrite(chain(_dc_edit('nu_fission', 'C2', hi, scale=4.0),
                     _dc_edit('nu_fission', 'C2', nz, f=0.8)))
    ref = ref_dc(dc.a(), 'C2')
    assert ref[PROD]['excluded'] == [nz] and len(ref[PROD]['judged']) == 7
    rec = dc.record()
    t = rec.checks[TR]
    assert_record(t['values']['C2'], ref)
    assert t['values']['C2']['production_per_birth_frac_gt_3'] == 1 / 7
    assert TR in rec.refusals


def test_dc_no_judged_column_is_refused(dc):
    dc.rewrite(_dc_edit('absorption', 'C1', 0, everywhere=0.5))
    rec, t = check_dc(dc, refused=True)
    assert (f'C1: no source column of {ABS} has relative error < {E_MAX} (3 active)'
            in t['detail']), t['detail']


def test_dc_well_resolved_transposed_kernel_is_refused(tmp_path, monkeypatch):
    """The delayed-column kernel exported with dest and born exchanged in
    every tally (mean and std, 1 %): every source column judged, production
    per birth above 3 in more than 1 % of them: refused."""
    w = P7.World(tmp_path, monkeypatch)

    def transpose(full):
        for stem, ax in P7.STEM_AXES.items():
            if stem == 'column_nu_fission':
                continue
            for p in ('C2', 'C1'):
                for st in ('mean', 'std'):
                    x = full[f'{p}_{stem}_{st}']
                    full[f'{p}_{stem}_{st}'] = np.swapaxes(
                        x, ax.index('d'), ax.index('b')).copy()
        for p in ('C2', 'C1'):
            full[f'{p}_column_nu_fission_mean'] = full[f'{p}_nu_fission_mean'].sum(axis=0)
    r = P7.DCRun(w, edit_full=transpose)
    r.export()
    k = r.kernel()
    rec = k.record()
    assert TR in rec.refusals
    a = k.a()
    ref = ref_dc(a, 'C2')
    assert ref[PROD]['excluded'] == [] and ref[PROD]['judged']
    assert ref_refused(ref) and 'C2: ' in rec.checks[TR]['detail']
    assert_record(rec.checks[TR]['values']['C2'], ref)


# ================================================================ 10b. one judged column

@pytest.mark.parametrize('ratio', [ABS, COLL])
def test_a_ratio_with_one_judged_column_is_judged(mg, ratio):
    """Two of X3's three columns noisy (std 0.8 |X| on every entry) in one
    ratio: the third alone is judged and the export passes; one judged
    column is enough."""
    key = 'X3'
    for j in (0, 2):
        mg.rewrite(edit_abs(key, j, std=lambda c: 0.8 * np.abs(c)) if ratio == ABS
                   else edit_coll(key, j, f=0.8))
    if ratio == COLL:
        mg.rewrite(lambda a: [a[f'{key}_bt_absorption_mom_std'].__setitem__(
            (slice(None), 0, j, j), 0.8 * np.abs(a[f'{key}_bt_absorption_mom_mean'][:, 0, j, j]))
            for j in (0, 2)])
    ref = ref_eigen(mg.arrays, key)
    assert ref[ratio]['judged'] == [1] and ref[ratio]['excluded'] == [0, 2]
    rec, t = check_mg(mg, refused=False)
    assert t['values'][key]['judged'][ratio]['n_judged_columns'] == 1


#: T6 (REV-9b27e1e-02): the factor the one judged column (1) is scaled by. X3's resolved
#: columns sit at r ~ 1 (probed before the head run), so 8x puts the only judged value
#: safely above the 1.5 limit.
T6_SCALE = 8.0


@pytest.mark.parametrize('ratio', [ABS, COLL])
def test_rev_9b27e1e_02_one_judged_column_above_the_limit_is_refused(mg, ratio):
    """REV-9b27e1e-02: one judged column alone carries its ratio, and a value
    above the 1.5 limit refuses the export; the judged set does not hide an
    above-limit column. Two of X3's three columns are noisy as in the test
    above, and the one still judged (column 1) is scaled by T6_SCALE."""
    key = 'X3'
    for j in (0, 2):
        mg.rewrite(edit_abs(key, j, std=lambda c: 0.8 * np.abs(c)) if ratio == ABS
                   else edit_coll(key, j, f=0.8))
    if ratio == COLL:
        mg.rewrite(lambda a: [a[f'{key}_bt_absorption_mom_std'].__setitem__(
            (slice(None), 0, j, j), 0.8 * np.abs(a[f'{key}_bt_absorption_mom_mean'][:, 0, j, j]))
            for j in (0, 2)])
    mg.rewrite(edit_abs(key, 1, scale=T6_SCALE) if ratio == ABS
               else edit_coll(key, 1, scale=T6_SCALE))
    ref = ref_eigen(mg.arrays, key)
    assert ref[ratio]['judged'] == [1]
    assert max(ref[ratio]['r_judged']) > ABS_MAX
    rec, t = check_mg(mg, refused=True)
    assert t['values'][key]['judged'][ratio]['n_judged_columns'] == 1


def test_dc_ratio_with_one_judged_column_is_judged(dc):
    a = dc.a()
    src = np.flatnonzero(a['C2_source_share'] > 0)
    for j in src[1:]:
        dc.rewrite(_dc_edit('absorption', 'C2', int(j), std=lambda c: 0.8 * np.abs(c)))
    ref = ref_dc(dc.a(), 'C2')
    assert ref[ABS]['judged'] == [int(src[0])]
    rec, t = check_dc(dc, refused=False)
    assert t['values']['C2']['judged'][ABS]['n_judged_columns'] == 1


# ================================================================ 10c. TFM-A v2 and TFM-B R2 births

def _ref_plain(m0, m0s, extra=()):
    s, br = ref_births(m0, m0s)
    out = {PROD: ref_ratio(m0, m0s, s, br)}
    for name, X, Xs in extra:
        out[name] = ref_ratio(X, Xs, s, br)
    return out


def _row_noise(m0_key, std_key, g=0.6):
    """M0 std g |M0| on the off-diagonal entries of the active row j with the
    smallest births (its births error large, the other columns' sums
    resolved); returns the edit and a holder of j."""
    hold = {}

    def fn(a):
        m0, s = a[m0_key], a[std_key].copy()
        R = m0.sum(axis=1)
        act = np.flatnonzero(R > 0)
        j = int(act[np.argmin(R[act])])
        for b in range(m0.shape[1]):
            if b != j:
                s[j, b] = g * abs(m0[j, b])
        a[std_key] = s
        hold['j'] = j
    return fn, hold


def test_tfm_a_v2_births_error_is_read_from_its_std_dev(tmp_path):
    """TFM-A v2 (M0 = nu_fission on A, std '_std_dev'): a noisy row j of the
    M0 std excludes column j from production and absorption through the
    births term; the record equals the recomputation."""
    e = P1.make_tfm_a(tmp_path / 'a')
    fn, hold = _row_noise('nu_fission_mean', 'nu_fission_std_dev')
    e.rewrite(fn)
    a, j = e.arrays, hold['j']
    ref = _ref_plain(a['nu_fission_mean'], a['nu_fission_std_dev'],
                     [(ABS, a['absorption_mean'], a['absorption_std_dev'])])
    assert j in ref[PROD]['excluded'] and j in ref[ABS]['excluded']
    rec = record(e.root)
    assert rec.refusals == [], rec.refusals
    assert_record(rec.checks[TR]['values']['A'], ref)


def test_tfm_b_r2_births_error_is_read_from_r2s_std(tmp_path):
    """TFM-B P2 mesh R2 (M0 = the plain R2 nu_fission, its std): a noisy row
    j of the R2 std excludes column j from R2's production ratio; the
    record equals the recomputation; mesh A is untouched."""
    e = P1.make_eigen(tmp_path / 'e', 'p2')
    fn, hold = _row_noise('r2_nu_fission_mean', 'r2_nu_fission_std')
    e.rewrite(fn)
    a, j = e.arrays, hold['j']
    ref = _ref_plain(a['r2_nu_fission_mean'], a['r2_nu_fission_std'])
    assert j in ref[PROD]['excluded']
    rec = record(e.root)
    assert rec.refusals == [], rec.refusals
    t = rec.checks[TR]['values']
    assert_record(t['R2'], ref)
    assert t['A']['judged'][PROD]['excluded']['columns'] == []


# ================================================================ 11. TK4 unchanged

def test_tk4_statistic_is_unchanged_and_judges_every_active_column():
    """validate._transposition_mesh keeps its signature and its rule (every
    active column, no std): exact values on a hand matrix; tk_orientation
    reads it with no relative-error filter (owner 'No, leave TK4')."""
    assert list(inspect.signature(V._transposition_mesh).parameters) == ['m0', 'absorption']
    m0 = np.array([[1.0, 0.0, 2.0],
                   [1.0, 0.0, 0.0],
                   [1.0, 0.0, 0.0]])
    ab = np.array([[0.5, 9.0, 0.25],
                   [0.25, 9.0, 0.25],
                   [0.25, 9.0, 0.0]])
    v = V._transposition_mesh(m0, ab)
    # births s = (3, 1, 1)/5, all three columns active (column 1 sums to 0):
    # production per birth (5, 0, 10), absorption per birth (1/0.6, 135, 2.5)
    assert set(v) == {'n_active_columns', 'production_per_birth_max',
                      'production_per_birth_frac_gt_3', 'absorption_per_birth_max',
                      'absorption_per_birth_median'}
    assert v['n_active_columns'] == 3
    assert v['production_per_birth_max'] == pytest.approx(10.0, rel=1e-15)
    assert v['production_per_birth_frac_gt_3'] == 2 / 3
    assert v['absorption_per_birth_max'] == pytest.approx(135.0, rel=1e-15)
    assert v['absorption_per_birth_median'] == pytest.approx(2.5, rel=1e-15)
    TM = P7.TM
    src = inspect.getsource(TM.tk_orientation)
    assert '_transposition_mesh' in src and 'TRANSPOSITION_REL_ERR_MAX' not in src
    o = TM.tk_orientation(m0)
    assert (o['n_active_columns'], o['production_per_birth_frac_gt_3'], o['pass']) == (
        3, 2 / 3, False)
    assert o['production_per_birth_max'] == v['production_per_birth_max']


# ================================================================ 12. record: seed 15 (opt-in)

S15 = 'TASK-20261121-03-P3m3-s15-export-2026-11-24/export'
RECORD_ENV = 'MSRNOISE_P3MF_RECORD'


def _main_checkout():
    """The main checkout of this tree (the git common dir's parent), so a
    linked worktree under 00runs/tmp sees the main checkout's 00runs/;
    None outside a git checkout (an archive export). git runs with every
    GIT_* variable removed."""
    if not shutil.which('git'):
        return None
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                           capture_output=True, text=True, timeout=30, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0 or not p.stdout.strip():
        return None
    common = Path(p.stdout.strip())
    return (common if common.is_absolute() else ROOT / common).resolve().parent


def _s15_dir():
    """Opt-in by RECORD_ENV: '1' looks in this checkout's and its main
    checkout's 00runs/, a path looks there first. With the opt-in set, an
    absent export fails (the opt-in asks for this record), never skips."""
    env = os.environ.get(RECORD_ENV, '')
    if not env:
        pytest.skip(f'opt-in: set {RECORD_ENV}=1 (or the path of a 00runs directory)')
    main = _main_checkout()
    roots = ([Path(env)] if env != '1' else []) + [ROOT / '00runs'] + (
        [main / '00runs'] if main is not None else [])
    for r in roots:
        d = r / S15
        if readable_dir(d) and readable_file(d / 'manifest.json') and readable_file(
                d / 'tfm_msre_matrices.npz'):
            return d
    pytest.fail(f'{RECORD_ENV} is set but 00runs/{S15} is absent or unreadable under '
                f'{[str(r) for r in roots]}')


def test_main_checkout_of_a_linked_worktree_is_its_common_dirs_parent(tmp_path):
    """The record root of a linked worktree: a throwaway repository and a
    worktree of it under the repository's 00runs/tmp (no GIT_* variable)."""
    if not shutil.which('git'):
        pytest.skip('git is absent')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    main = tmp_path / 'main'
    main.mkdir()
    for cmd in (['init', '-q'],
                ['-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty',
                 '-m', 'x'],
                ['worktree', 'add', '-q', str(main / '00runs' / 'tmp' / 'wt')]):
        subprocess.run(['git', '-C', str(main)] + cmd, check=True, env=env,
                       capture_output=True, timeout=60)
    mod = globals()
    saved = mod['ROOT']
    try:
        mod['ROOT'] = main / '00runs' / 'tmp' / 'wt'
        assert _main_checkout() == main.resolve()
        mod['ROOT'] = main
        assert _main_checkout() == main.resolve()
    finally:
        mod['ROOT'] = saved


def test_record_seed15_export_passes_with_noisy_c2_columns_excluded():
    """Seed 15 of P3-M (refused before P3-Mf: C2 born-type absorption per
    birth 2.33 > 1.5 on a sparse column) passes; each mesh's record equals
    this module's recomputation from the npz; C2 column 6 (e about 0.45-0.5)
    is excluded from every ratio, C1 judges every active column; the
    original rule refuses C2."""
    d = _s15_dir()
    rec = record(d)
    assert TR not in rec.refusals and rec.refusals == [], rec.refusals
    t = rec.checks[TR]
    assert t['status'] == 'pass'
    keys = ('C2_nu_fission_mom_mean', 'C2_nu_fission_mom_std', 'C2_absorption_mean',
            'C2_absorption_std', 'C1_nu_fission_mom_mean', 'C1_nu_fission_mom_std',
            'C1_absorption_mean', 'C1_absorption_std')
    with np.load(d / 'tfm_msre_matrices.npz') as z:
        a = {k: np.array(z[k]) for k in keys}
        for key in ('C2', 'C1'):
            for st in ('mean', 'std'):      # moment 0 only (born type, moment, dest, born)
                a[f'{key}_bt_absorption_mom_{st}'] = np.array(
                    z[f'{key}_bt_absorption_mom_{st}'][:, :1])
    refs = {key: ref_eigen(a, key) for key in ('C2', 'C1')}
    for key, ref in refs.items():
        assert_record(t['values'][key], ref)
        assert ref_refused(ref) == []
    c2, c1 = refs['C2'], refs['C1']
    for k in (PROD, ABS, COLL):
        assert c1[k]['excluded'] == []
        assert 6 in c2[k]['excluded'] and c2[k]['e'][c2[k]['excluded'].index(6)] > 0.4
        assert max(c2[k]['r_judged']) < 1.45
    assert COLL + ': max' in ref_refused(c2, filtered=False)
    assert max(c2[COLL]['r_all']) == pytest.approx(2.325, abs=5e-3)
