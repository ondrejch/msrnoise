"""TFM-B P3 (tools/tfm_b_p3.py): born-type (DelayedGroupBornFilter) export
layout, consistency with the P2 tallies, stationarity birth fractions,
per-birth transfers and column status, the multi-type operator, the
type-resolved beta_eff / Lambda, gates G6 and G2 (owner decision 2026-10-02:
replica means with standard errors, seed-1 and other definitions as
diagnostics), the pk-transient time-domain mesh option, the `run` wrapper and
the CLI refusals.

Expected values are derived here, independently of the tool:

* OpenMC layout: filter bins are flat with the FIRST filter SLOWEST; the
  synthetic statepoint enumerates bins with itertools.product in filter order
  (last filter fastest). P3 tallies put DelayedGroupBorn (born type t) first.
  Each bin's value is linear in its own indices with distinct weights
  (b: 1, d: 13, f: 169, m: 13^3, t: 13^4), on non-cubic meshes (A 3x2x2 = 12
  bins, R1 2x1x3 = 6 bins = number of families, so (d, b, f) transpositions on
  R1 keep the shape and only the values catch them).
* The P2 tallies of the same run are the sums over born type of the P3 ones
  (moment 0), so the synthetic run is consistent by construction; a single
  perturbed element must make the export refuse.
* Birth types (module doc): M_0^(j) = nu-fission - sum_f delayed-nu-fission_f
  (not the prompt-nu-fission score), M_i^(j) = delayed-nu-fission of family i;
  s^(i)_d = sum_{j,b} M_i^(j)[d, b] / sum(M); G^(j) = M^(j) diag(1/s^(j)) on
  columns with s^(j)_b > 0; column status sampled / empty / dropped / none;
  empty columns stay zero.
* Rank-one closed form: G_i^(j)[d, b] = f_i q_d c_j h_b has right Perron vector
  s_(i,d) = f_i q_d, left vector c_j h_b, k = (sum_i c_i f_i)(h.q), so
  beta_eff = sum_{i>=1} c_i f_i / sum_i c_i f_i (c_i/c_0 = importance excess of
  a family-i birth) while the type-blind beta is sum_{i>=1} f_i.
* Random stationary systems are checked against a dense numpy eigensolve.
* Gates use synthetic replica records with closed-form means, sample stds and
  standard errors; boundaries are at 0.99x / 1.01x of the hand-derived 2-sigma
  limit on both signs (derivations next to each test).

Everything runs without openmc and h5py (stub modules serve the synthetic
statepoint; write_h5=False). Only the generate test needs the TFM-B clone's
openmc (skipped otherwise). No OpenMC transport.
"""
import importlib.util
import itertools
import json
import math
import os
import resource
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from support_tfm import _deck, FakeH5, RegularMesh

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('tfm_b_p3', ROOT / 'tools' / 'tfm_b_p3.py')
p3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p3)
B = p3.B                      # the tfm_b instance the P3 tool itself uses

NF, BT = 6, 7
MESH_OVR = {'A': {'dims': (3, 2, 2)}, 'R1': {'dims': (2, 1, 3)}}
NBINS = {'A': 12, 'R1': 6}
BUDGET = {'particles': 1000, 'batches': 20, 'inactive': 5}
SEED = 7
N_REAL = BUDGET['batches'] - BUDGET['inactive']
N_HIST = BUDGET['particles'] * N_REAL
SP_VERSION = (0, 16, 1)
KEFF = (1.0071, 0.0004)
AXIS = {'DelayedGroupBorn': 't', 'MeshBorn': 'b', 'Mesh': 'd', 'DelayedGroup': 'f',
        'LifetimeMoment': 'm'}
FAM = np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])          # sums to 1
TW = 13 ** 4                                                          # born-type weight
MOMF = (1.0, 3e-5, 2e-9)                                              # moment factors
SCALE = {'A': 1.0, 'R1': 1.5}                                         # mesh marker
EPS = 3e-7                       # prompt-nu-fission = (1 - EPS) nu - delayed (reported)


# ----------------------------------------------------- synthetic statepoint

def nu_v(t, d, b, key):
    return SCALE[key] * (1.0 + b + 13 * d + TW * t)


def de_v(t, d, b, f, key):
    return 1e-6 * SCALE[key] * (2.0 + b + 13 * d + 169 * f + TW * t)


def pr_v(t, d, b, key):
    return (1.0 - EPS) * nu_v(t, d, b, key) - sum(de_v(t, d, b, f, key) for f in range(NF))


def payload(name, j, ix):
    """Value of one (filter bin, score j) of tally `name`; P2 tallies = sums over
    born type of the P3 ones (moment 0)."""
    key = 'R1' if name.startswith('r1_') else 'A'
    t, b, d, f, m = (ix.get(a, 0) for a in 'tbdfm')
    if name in ('bt_nu', 'r1_bt_nu'):
        return nu_v(t, d, b, key) if j == 0 else pr_v(t, d, b, key)
    if name in ('bt_del', 'r1_bt_del'):
        return de_v(t, d, b, f, key)
    if name == 'bt_abs':
        return 0.01 * (1.0 + b + 13 * d + 13 ** 3 * m + TW * t)
    if name in ('nu_mom', 'r1_mom'):
        fn = nu_v if j == 0 else pr_v
        return MOMF[m] * sum(fn(u, d, b, key) for u in range(BT))
    if name == 'del_mom':
        return MOMF[m] * sum(de_v(u, d, b, f, 'A') for u in range(BT))
    if name == 'r1_del':
        return sum(de_v(u, d, b, f, 'R1') for u in range(BT))
    if name == 'r1_del_rowmom':
        return MOMF[m] * sum(de_v(u, d, bb, f, 'R1') for u in range(BT)
                             for bb in range(NBINS['R1']))
    return 1.0 + 0.5 * j + b + 13 * d + 169 * f + 0.01 * len(name)   # other P2 tallies


FILTER_CLS = {k: type(k + 'Filter', (), {}) for k in AXIS}


def _counts(t, spec):
    out = []
    for f in t['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            out.append(spec['meshes'][f['mesh']]['n_bins'])
        elif f['type'] in ('DelayedGroupBorn', 'DelayedGroup'):
            out.append(len(f['bins']))
        else:
            out.append(f['order'] + 1)
    return out


def _filter(f, meshes, spec, dgb_bins):
    obj = FILTER_CLS[f['type']]()
    obj.id = f['id']
    if f['type'] in ('MeshBorn', 'Mesh'):
        obj.mesh = meshes[spec['meshes'][f['mesh']]['id']]
        obj.num_bins = spec['meshes'][f['mesh']]['n_bins']
    elif f['type'] in ('DelayedGroupBorn', 'DelayedGroup'):
        obj.bins = list(dgb_bins if f['type'] == 'DelayedGroupBorn' else f['bins'])
        obj.num_bins = len(f['bins'])
    else:
        obj.order = f['order']
        obj.num_bins = f['order'] + 1
    return obj


def flat_values(name, t, spec, j):
    """OpenMC flat filter-bin vector: itertools.product varies the LAST filter
    fastest, i.e. the first filter (DelayedGroupBorn for P3) is slowest."""
    names = [AXIS[f['type']] for f in t['filters']]
    return np.array([payload(name, j, dict(zip(names, c)))
                     for c in itertools.product(*[range(n) for n in _counts(t, spec)])])


class FakeStatePoint:
    def __init__(self, spec, tweak=None, dgb_bins=tuple(range(BT))):
        self.seed, self.run_mode = SEED, 'eigenvalue'
        self.n_particles, self.n_batches = BUDGET['particles'], BUDGET['batches']
        self.n_inactive, self.generations_per_batch = BUDGET['inactive'], 1
        self.n_realizations = N_REAL
        self.keff = types.SimpleNamespace(n=KEFF[0], s=KEFF[1])
        self.date_and_time = '2026-10-02 10:00:00'
        self.version = SP_VERSION
        self._f = types.SimpleNamespace(attrs={'version': (18, 1), 'git_sha1': 'f' * 40})
        self.meshes = {m['id']: RegularMesh(m) for m in spec['meshes'].values()}
        self.tallies, self.h5 = {}, {'source_bank': _bank()}
        for name, t in spec['tallies'].items():
            means = np.stack([flat_values(name, t, spec, j) for j in range(len(t['scores']))],
                             axis=1)
            if tweak:
                tweak(name, means)            # before both readers: they stay consistent
            std = 0.25 * means + 0.1
            self.tallies[t['id']] = types.SimpleNamespace(
                filters=[_filter(f, self.meshes, spec, dgb_bins) for f in t['filters']],
                scores=list(t['scores']), estimator=t['estimator_expected'],
                mean=means[:, None, :], std_dev=std[:, None, :])
            n = N_REAL
            res = np.stack([means * n, n * ((n - 1) * std ** 2 + means ** 2)], axis=2)
            self.h5[f'tallies/tally {t["id"]}'] = {'n_realizations': np.array(n),
                                                   'results': res}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_tally(self, id):
        return self.tallies[id]


def _bank():
    dt = np.dtype([('r', [('x', 'f8'), ('y', 'f8'), ('z', 'f8')]), ('wgt', 'f8'),
                   ('delayed_group', 'i4')])
    b = np.zeros(4, dtype=dt)
    b['r']['x'], b['r']['y'], b['r']['z'] = [0.0, 1.0, 2.0, 95.0], 0.0, 0.0
    b['wgt'] = 1.0
    b['delayed_group'] = [0, 2, 0, 0]
    return b


def make_kit(tmp: Path, monkeypatch, tweak=None, dgb_bins=tuple(range(BT))):
    """Run directory recorded as a successful run of a P3 spec on the small
    non-cubic meshes, plus stub openmc/h5py serving the synthetic statepoint."""
    deck = _deck(tmp)
    with monkeypatch.context() as m:
        orig = B.eigen_spec
        m.setattr(B, 'eigen_spec', lambda *a, **k: orig(*a, **k, mesh_overrides=MESH_OVR))
        spec = p3.eigen_spec(deck, SEED, BUDGET)
    run = tmp / 'run'
    run.mkdir()
    for n in ('geometry.xml', 'materials.xml'):
        (run / n).write_text((deck / n).read_text())
    (run / 'settings.xml').write_text(
        '<settings><run_mode>eigenvalue</run_mode><ifp_n_generation>10</ifp_n_generation>'
        f'<seed>{SEED}</seed></settings>\n')
    (run / 'tallies.xml').write_text('<tallies/>\n')
    spec['inputs_sha256'] = {n: B._sha256(run / n) for n in B.RUN_INPUTS}
    (run / B.SPEC).write_text(json.dumps(spec))
    sp_path = run / 'statepoint.20.h5'
    sp_path.write_bytes(b'synthetic statepoint placeholder')
    info = {'tool': 'tfm_b run', 'returncode': 0, 'inputs_sha256': spec['inputs_sha256'],
            'statepoints_sha256': {sp_path.name: B._sha256(sp_path)},
            'openmc_binary': {'path': '/fake/openmc', 'version': list(SP_VERSION)},
            'cross_sections': {'path': '/fake/cross_sections.xml'},
            'openmc_clone_at_run': None, 'OMP_NUM_THREADS': '1'}
    (run / B.RUN_INFO).write_text(json.dumps(info))
    sp = FakeStatePoint(spec, tweak, dgb_bins)
    stub = types.ModuleType('openmc')
    stub.StatePoint = lambda path, autolink=True: sp
    h5 = types.ModuleType('h5py')
    h5.File = lambda path, mode='r': FakeH5(sp.h5)
    monkeypatch.setitem(sys.modules, 'openmc', stub)
    monkeypatch.setitem(sys.modules, 'h5py', h5)
    monkeypatch.setattr(B, 'OPENMC_CLONE', tmp / 'no-openmc-clone')
    return types.SimpleNamespace(spec=spec, run=run, sp=sp, sp_path=sp_path)


def _expected_bt(key):
    """Hand loops over the documented exported axes: nu, prompt (t, d, b),
    delayed (t, d, b, f); birth fractions s (t, d) and transfer (t, d, b)."""
    n = NBINS[key]
    nu, pr, de = np.empty((BT, n, n)), np.empty((BT, n, n)), np.empty((BT, n, n, NF))
    for t, d, b in itertools.product(range(BT), range(n), range(n)):
        nu[t, d, b], pr[t, d, b] = nu_v(t, d, b, key), pr_v(t, d, b, key)
        for f in range(NF):
            de[t, d, b, f] = de_v(t, d, b, f, key)
    s = np.zeros((BT, n))
    for d in range(n):          # type-0 births: nu - delayed; type i: delayed family i
        for j, b in itertools.product(range(BT), range(n)):
            s[0, d] += nu[j, d, b] - sum(de[j, d, b, f] for f in range(NF))
            for i in range(1, BT):
                s[i, d] += de[j, d, b, i - 1]
    s /= nu.sum()
    g = np.empty_like(nu)
    for t, d, b in itertools.product(range(BT), range(n), range(n)):
        g[t, d, b] = nu[t, d, b] / s[t, b]
    return nu, pr, de, s, g


# ------------------------------------------------------------ export tests

def test_export_born_type_layout_axes_and_derived(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch)
    man_path = p3.export(kit.run, tmp_path / 'exp', write_h5=False)
    arrays, man = B.load_export(tmp_path / 'exp')
    assert man_path == tmp_path / 'exp' / 'manifest.json' and man['phase'] == 'TFM-B P3'
    for key, pre in (('A', ''), ('R1', 'r1_')):
        n = NBINS[key]
        nu, pr, de, s, g = _expected_bt(key)
        got = arrays[f'{pre}bt_nu_fission_mean']
        assert got.shape == (BT, n, n)
        np.testing.assert_array_equal(got, nu, err_msg=key)
        np.testing.assert_array_equal(arrays[f'{pre}bt_prompt_nu_fission_mean'], pr)
        np.testing.assert_array_equal(arrays[f'{pre}bt_delayed_nu_fission_mean'], de)
        np.testing.assert_allclose(arrays[f'{pre}bt_nu_fission_std'], 0.25 * nu + 0.1,
                                   rtol=1e-15)
        # axis traps: born type first (slowest OpenMC filter), then dest, born, family
        a = arrays[f'{pre}bt_delayed_nu_fission_mean'] / (1e-6 * SCALE[key])
        assert np.allclose(a[1] - a[0], TW) and np.allclose(a[:, 1] - a[:, 0], 13)
        assert np.allclose(a[:, :, 1] - a[:, :, 0], 1)
        assert np.allclose(a[..., 1] - a[..., 0], 169)
        # derived: stationarity birth fractions, per-birth transfer, all columns sampled
        np.testing.assert_allclose(arrays[f'{pre}bt_birth_fraction'], s, rtol=1e-12)
        np.testing.assert_allclose(arrays[f'{pre}bt_transfer_nu_fission'], g, rtol=1e-12)
        assert np.all(arrays[f'{pre}bt_column_status'] == 1)
        assert arrays[f'{pre}bt_column_status'].shape == (BT, n)
        rel = arrays[f'{pre}bt_column_rel_error']
        want = np.sqrt(((0.25 * nu + 0.1) ** 2).sum(axis=1)) / nu.sum(axis=1)
        np.testing.assert_allclose(rel, want, rtol=1e-12)
        info = man['born_type'][key]
        c = info['checks']
        assert all(c[f'sum_over_born_type_vs_P2_{k}_max_rel'] < 1e-12
                   for k in ('nu', 'prompt', 'delayed'))
        assert c['nu_minus_prompt_minus_delayed_max_rel'] == pytest.approx(EPS, rel=1e-6)
        assert c['prompt_births_most_negative_clipped'] == 0.0
        assert c['birth_fraction_sum'] == pytest.approx(1.0, abs=1e-14)
        assert info['delayed_born_birth_share'] == pytest.approx(s[1:].sum(), rel=1e-12)
        assert man['quick_values']['delayed_born_birth_share'][key] == pytest.approx(
            s[1:].sum(), rel=1e-12)
        assert info['k_sum_production'] == pytest.approx(nu.sum(), rel=1e-12)
        for t in range(BT):
            st = info['column_statistics'][str(t)]
            assert (st['n_sampled'], st['n_empty'], st['n_dropped']) == (n, 0, 0)
            assert st['expected_histories'] == pytest.approx(s[t].sum() * N_HIST, rel=1e-12)
            assert st['production_per_birth'] == pytest.approx(
                nu[t].sum() / s[t].sum(), rel=1e-12)
    assert man['born_type']['R1']['checks']['r1_rowmom0_vs_r1_delayed_rowsum_max_rel'] < 1e-12
    # absorption (t, m, d, b) and R1 per-family time-moment rows (m, d, f)
    ab = arrays['bt_absorption_mom_mean']
    assert ab.shape == (BT, 3, 12, 12)
    for t, m, d, b in ((0, 0, 0, 0), (2, 1, 5, 3), (6, 2, 11, 7), (3, 0, 4, 9)):
        assert ab[t, m, d, b] == pytest.approx(0.01 * (1 + b + 13 * d + 13 ** 3 * m + TW * t),
                                               rel=1e-15)
    rm = arrays['r1_delayed_nu_fission_rowmom_mean']
    assert rm.shape == (3, 6, 6)
    _, _, de1, _, _ = _expected_bt('R1')
    for m in range(3):
        np.testing.assert_allclose(rm[m], MOMF[m] * de1.sum(axis=(0, 2)), rtol=1e-13)
    s_a = _expected_bt('A')[3]
    absr = man['born_type']['A']['absorption']
    tot = ab[:, 0].sum(axis=(1, 2))
    np.testing.assert_allclose(absr['per_birth_by_type'], tot / s_a.sum(axis=1), rtol=1e-12)
    np.testing.assert_allclose(absr['mean_time_to_absorption_by_type_s'],
                               ab[:, 1].sum(axis=(1, 2)) / tot, rtol=1e-12)
    # documented axes in the manifest; mapping and round trip exact
    ax = man['orientation']['axes']
    assert ax['bt_nu_fission'] == ax['r1_bt_prompt_nu_fission'] == ['born_type', 'dest', 'born']
    assert ax['bt_delayed_nu_fission'] == ['born_type', 'dest', 'born', 'family']
    assert ax['bt_absorption_mom'] == ['born_type', 'moment', 'dest', 'born']
    assert ax['r1_delayed_nu_fission_rowmom'] == ['moment', 'dest', 'family']
    assert ax['r1_bt_birth_fraction'] == ['born_type', 'dest']
    assert ax['bt_transfer_nu_fission'] == ['born_type', 'dest', 'born']
    mc = man['statepoint_mapping_check']['max_abs_diff']
    assert {'bt_nu_fission_mean', 'r1_bt_delayed_nu_fission_std',
            'bt_absorption_mom_mean', 'nu_fission_mom_mean'} <= set(mc)
    assert all(v == 0 for v in mc.values()) and man['round_trip']['npz_max_abs_diff'] == 0
    assert man['source_bank_delayed_site_fraction'] == 0.25
    assert man['budget']['seed'] == SEED and not (tmp_path / 'exp' / B.H5).exists()


# (tally, score, flat index perturbed, check key expected in the refusal)
MISMATCH = [('bt_nu', 0, 5, 'A', 'sum_over_born_type_vs_P2_nu'),
            ('bt_nu', 1, 40, 'A', 'sum_over_born_type_vs_P2_prompt'),
            ('bt_del', 0, 0, 'A', 'sum_over_born_type_vs_P2_delayed'),
            ('nu_mom', 0, 9, 'A', 'sum_over_born_type_vs_P2_nu'),       # P2 side, moment 0
            ('r1_bt_nu', 0, 3, 'R1', 'sum_over_born_type_vs_P2_nu'),
            ('r1_del_rowmom', 0, 0, 'R1', 'r1_rowmom0_vs_r1_delayed_rowsum')]


@pytest.mark.parametrize('tally,score,idx,key,check', MISMATCH)
def test_export_refuses_born_type_sums_inconsistent_with_p2(tmp_path, monkeypatch, tally,
                                                            score, idx, key, check):
    def tweak(name, means):
        if name == tally:
            means[idx, score] += 1e-6 * means[:, score].max()
    kit = make_kit(tmp_path, monkeypatch, tweak=tweak)
    with pytest.raises(ValueError, match=f'{key}: born-type tallies inconsistent') as e:
        p3.export(kit.run, tmp_path / 'exp', write_h5=False)
    assert check in str(e.value)
    assert not (tmp_path / 'exp').exists()


def test_export_rejects_wrong_born_type_bins_and_is_append_only(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch, dgb_bins=(0, 1, 2, 3, 4, 5, 7))
    with pytest.raises(ValueError, match='DelayedGroupBorn bins'):
        p3.export(kit.run, tmp_path / 'exp', write_h5=False)
    kit = make_kit(tmp_path / 'ok', monkeypatch)
    out = tmp_path / 'ok' / 'exp'
    p3.export(kit.run, out, write_h5=False)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError, match='append-only'):
        p3.export(kit.run, out, write_h5=False)
    assert p3.main(['export', '--run-dir', str(kit.run), '--out-dir', str(out),
                    '--no-h5']) == 2
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


# --------------------------------------------- born-type arrays (no export)

def _arrays(nu, de, key='A', prompt=None, mom1=None):
    """Export-like arrays of one mesh from born-type tallies nu[t, d, b] and
    de[t, d, b, f]; the P2 tallies are their sums over born type (moment 0),
    mom1 = (total M1 (d, b), delayed M1 (d, b, f)) the moment-1 tallies."""
    nu, de = np.asarray(nu, dtype=float), np.asarray(de, dtype=float)
    n = nu.shape[1]
    prompt = nu - de.sum(axis=3) if prompt is None else np.asarray(prompt, dtype=float)
    t1, d1 = mom1 if mom1 is not None else (np.zeros((n, n)), np.zeros((n, n, NF)))
    z2, z3 = np.zeros((n, n)), np.zeros((n, n, NF))
    pre = B._PREFIX[key]
    a = {f'{pre}bt_nu_fission_mean': nu, f'{pre}bt_nu_fission_std': 0.1 * nu,
         f'{pre}bt_prompt_nu_fission_mean': prompt, f'{pre}bt_delayed_nu_fission_mean': de}
    mom = np.stack([nu.sum(axis=0), t1, z2])
    pmom = np.stack([prompt.sum(axis=0), z2, z2])
    if key == 'A':
        a.update(nu_fission_mom_mean=mom, prompt_nu_fission_mom_mean=pmom,
                 delayed_nu_fission_mom_mean=np.stack([de.sum(axis=0), d1, z3]))
    else:
        a.update(r1_nu_fission_mom_mean=mom, r1_prompt_nu_fission_mom_mean=pmom,
                 r1_delayed_nu_fission_mean=de.sum(axis=0),
                 r1_delayed_nu_fission_rowmom_mean=np.stack(
                     [de.sum(axis=0).sum(axis=1), d1.sum(axis=1), np.zeros((n, NF))]))
    return a


# hand-worked 2 bins x 2 born types (prompt, family 1); families 2..6 absent
NU2 = np.zeros((BT, 2, 2))
NU2[0] = [[0.5, 0.1], [0.2, 0.197]]
NU2[1] = [[0.002, 0.0], [0.001, 0.0]]          # family-1 births in b=1 produced nothing
DE2 = np.zeros((BT, 2, 2, NF))
DE2[0, :, :, 0] = [[0.003, 0.001], [0.001, 0.001]]
DE2[1, :, :, 0] = [[0.00002, 0.0], [0.0, 0.0]]
# s^(0)_d = sum_{t,b} (nu - delayed)[t, d, b]; s^(1)_d = sum_{t,b} delayed_1[t, d, b]; sum nu = 1
S2_0 = [0.497 + 0.099 + 0.00198, 0.199 + 0.196 + 0.001]       # (0.59798, 0.396)
S2_1 = [0.003 + 0.001 + 0.00002, 0.001 + 0.001]               # (0.00402, 0.002)


def test_birth_fractions_transfer_and_empty_column_two_bin_by_hand():
    prompt = (NU2 - DE2.sum(axis=3)) * (1 - 1e-4)    # prompt score is NOT the birth rule
    arrays = _arrays(NU2, DE2, prompt=prompt)
    prod, s, neg = p3.production_by_type(arrays, 'A')
    want = np.zeros((BT, 2))
    want[0], want[1] = S2_0, S2_1
    assert math.isclose(sum(S2_0) + sum(S2_1), 1.0, rel_tol=1e-14)
    np.testing.assert_allclose(s, want, rtol=1e-12, atol=0)
    assert neg == 0.0
    np.testing.assert_allclose(prod[0, 1], [[0.00198, 0.0], [0.001, 0.0]], rtol=1e-12)
    np.testing.assert_allclose(prod[1, 0], DE2[0, :, :, 0], rtol=0)
    assert not prod[2:].any()
    der, info = p3.born_derived(arrays, 'A', n_histories=1000)
    np.testing.assert_allclose(der['bt_birth_fraction'], want, rtol=1e-12)
    g = der['bt_transfer_nu_fission']
    np.testing.assert_allclose(g[0, :, 0], [0.5 / S2_0[0], 0.2 / S2_0[0]], rtol=1e-12)
    np.testing.assert_allclose(g[0, :, 1], [0.1 / S2_0[1], 0.197 / S2_0[1]], rtol=1e-12)
    np.testing.assert_allclose(g[1, :, 0], [0.002 / S2_1[0], 0.001 / S2_1[0]], rtol=1e-12)
    assert np.all(g[1, :, 1] == 0.0) and np.all(g[2:] == 0.0)      # empty column kept zero
    st = der['bt_column_status']
    assert st[0].tolist() == [1, 1] and st[1].tolist() == [1, 2] and not st[2:].any()
    c1 = info['column_statistics']['1']
    assert (c1['n_columns_with_births'], c1['n_sampled'], c1['n_empty'], c1['n_dropped']) \
        == (2, 1, 1, 0)
    assert c1['birth_share'] == pytest.approx(0.00602, rel=1e-12)
    assert c1['birth_share_in_empty_columns'] == pytest.approx(0.002 / 0.00602, rel=1e-12)
    assert c1['expected_histories'] == pytest.approx(6.02, rel=1e-12)
    assert c1['production_per_birth'] == pytest.approx(0.003 / 0.00602, rel=1e-12)
    assert info['column_statistics']['2']['birth_share'] == 0.0
    assert info['column_statistics']['2']['production_per_birth'] is None
    assert info['checks']['nu_minus_prompt_minus_delayed_max_rel'] == pytest.approx(
        1e-4 * 0.497 / 0.5, rel=1e-9)


# 3 bins: bin 2 receives no fission production (s = 0 there) but prompt-born
# (n,xn) secondaries born in it cause 0.02 of production in bin 0 -> dropped;
# family-1 births in bin 1 produce nothing -> empty; families 2..6 -> none
NU3 = np.zeros((BT, 3, 3))
NU3[0] = [[0.40, 0.10, 0.02], [0.15, 0.25, 0.0], [0.0, 0.0, 0.0]]
NU3[1] = [[0.004, 0.0, 0.0], [0.002, 0.0, 0.0], [0.0, 0.0, 0.0]]
DE3 = np.zeros((BT, 3, 3, NF))
DE3[0, :, :, 0] = [[0.002, 0.0006, 0.0001], [0.0008, 0.0015, 0.0], [0.0, 0.0, 0.0]]
DE3[1, :, :, 0] = [[0.00003, 0.0, 0.0], [0.00001, 0.0, 0.0], [0.0, 0.0, 0.0]]
TOT3 = 0.926
S3 = np.zeros((BT, 3))
S3[0, :2] = np.array([0.52127, 0.39969]) / TOT3
S3[1, :2] = np.array([0.00273, 0.00231]) / TOT3


def _left_perron(k_mat):
    w, v = np.linalg.eig(np.asarray(k_mat).T)
    i = int(np.argmax(w.real))
    x = np.abs(v[:, i].real)
    return float(w[i].real), x / x.sum()


def _right_perron(k_mat):
    w, v = np.linalg.eig(np.asarray(k_mat))
    i = int(np.argmax(w.real))
    x = np.abs(v[:, i].real)
    return float(w[i].real), x / x.sum()


def test_column_status_dropped_empty_and_operator_by_hand():
    arrays = _arrays(NU3, DE3)
    prod, s, _ = p3.production_by_type(arrays, 'A')
    np.testing.assert_allclose(s, S3, rtol=1e-12, atol=1e-17)
    der, info = p3.born_derived(arrays, 'A', n_histories=1000)
    st = der['bt_column_status']
    assert st[0].tolist() == [1, 1, 3] and st[1].tolist() == [1, 2, 0] and not st[2:].any()
    g = der['bt_transfer_nu_fission']
    assert np.all(g[0, :, 2] == 0) and np.all(g[1, :, 1] == 0) and np.all(g[1, :, 2] == 0)
    np.testing.assert_allclose(g[0, :, 1], NU3[0, :, 1] / S3[0, 1], rtol=1e-12)
    c0 = info['column_statistics']['0']
    assert (c0['n_columns_with_births'], c0['n_sampled'], c0['n_empty'], c0['n_dropped']) \
        == (2, 2, 0, 1)
    assert c0['dropped_production_fraction'] == pytest.approx(0.02 / 0.92, rel=1e-12)
    assert c0['production_per_birth'] == pytest.approx(0.90 / S3[0].sum(), rel=1e-12)
    assert info['column_statistics']['1']['n_empty'] == 1
    # family operator: states (0,0), (0,1), (1,0), (1,1); K = prod / s on active columns,
    # the empty column (1,1) stays zero, the dropped birth bin (0,2) is not a state
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]
    k_hand = np.array([[prod[i, j, d, b] / S3[j, b] for (j, b) in states] for (i, d) in states])
    assert np.all(k_hand[:, 3] == 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        for name in ('family', 'pooled'):
            op = p3.grouped_operator(prod, s, p3.GROUPINGS[name])
            assert op['n_states'] == 4
            np.testing.assert_allclose(op['K'], k_hand, rtol=1e-12, atol=0)
            assert op['status'][0].tolist() == [1, 1, 3] and op['status'][1].tolist() == [1, 2, 0]
            q = p3.resolved_parameters(op, prod, np.ones((3, BT, 3)))
            k, psi = _left_perron(k_hand)
            p_act = np.array([[sum(prod[i, j, d, b] for (j, b) in states) for d in range(3)]
                              for i in (0, 1)])
            w = np.array([[psi[states.index((i, d))] if (i, d) in states else 0.0
                           for d in range(3)] for i in (0, 1)])
            beta = (w[1] * p_act[1]).sum() / (w * p_act).sum()
            assert q['k'] == pytest.approx(k, rel=1e-12)
            assert q['beta'] == pytest.approx(beta, rel=1e-10)
            assert q['k_over_sum_production_minus_1'] == pytest.approx(k / TOT3 - 1, rel=1e-9)
            assert q['column_status_counts']['2'] == 1 and q['column_status_counts']['3'] == 1
        blind = p3.grouped_operator(prod, s, p3.GROUPINGS['blind'])
        assert blind['status'].tolist() == [[1, 1, 3]] and blind['n_states'] == 2
    # filling the empty column with the prompt transfer changes beta: the policy matters
    k_fill = k_hand.copy()
    k_fill[:, 3] = k_fill[:, 1] * (S3[1].sum() / S3[0].sum())
    _, psi_f = _left_perron(k_fill)
    w_f = np.array([[psi_f[states.index((i, d))] if d < 2 else 0.0 for d in range(3)]
                    for i in (0, 1)])
    assert abs((w_f[1] * p_act[1]).sum() / (w_f * p_act).sum() / beta - 1) > 1e-3


def _random_stationary(seed, n=3):
    """Random positive 7-type generation operator Gm[(i,d),(j,b)] (prompt rows
    O(1), delayed rows O(1e-3)), its right Perron vector s and the stationary
    tallies prod[i, j, d, b] = Gm s."""
    rng = np.random.default_rng(seed)
    gm = rng.uniform(0.1, 1.0, (BT * n, BT * n))
    gm[n:] *= 1e-3 * rng.uniform(0.5, 2.0, (BT - 1, 1)).repeat(n, axis=0)
    k, sv = _right_perron(gm)
    prod = np.empty((BT, BT, n, n))
    for i, j, d, b in itertools.product(range(BT), range(BT), range(n), range(n)):
        prod[i, j, d, b] = gm[i * n + d, j * n + b] * sv[j * n + b]
    nu = prod.sum(axis=0)
    de = np.moveaxis(prod[1:], 0, -1)                             # (j, d, b, f)
    return gm, k, sv.reshape(BT, n), prod, nu, de


@pytest.mark.parametrize('seed', [3, 11])
def test_multitype_operator_vs_dense_eigensolve(seed):
    n = 3
    gm, k, sv, prod_true, nu, de = _random_stationary(seed, n)
    prod, s, _ = p3.production_by_type(_arrays(nu, de), 'A')
    np.testing.assert_allclose(prod, prod_true, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(s, sv, rtol=1e-10)
    rows = np.random.default_rng(seed + 1).uniform(1.0, 2.0, (3, BT, n))
    betas = {}
    for name, groups in p3.GROUPINGS.items():
        op = p3.grouped_operator(prod, s, groups)
        ng = len(groups)
        # hand K[(g,d),(h,b)] = sum_{j in h} sum_{i in g} prod[i,j,d,b] / sum_{j in h} s_j[b]
        kh = np.empty((ng * n, ng * n))
        for g, h, d, b in itertools.product(range(ng), range(ng), range(n), range(n)):
            kh[g * n + d, h * n + b] = (sum(prod[i, j, d, b] for i in groups[g] for j in groups[h])
                                        / sum(s[j, b] for j in groups[h]))
        np.testing.assert_allclose(op['K'], kh, rtol=1e-12)
        assert op['n_states'] == ng * n
        if name == 'family':
            np.testing.assert_allclose(op['K'], gm, rtol=1e-9)
        q = p3.resolved_parameters(op, prod, rows)
        kd, right = _right_perron(kh)
        _, psi = _left_perron(kh)
        assert q['k'] == pytest.approx(kd, rel=1e-11)
        assert q['k'] == pytest.approx(prod.sum(), rel=1e-11) and kd == pytest.approx(k, rel=1e-11)
        sg = np.concatenate([s[m].sum(axis=0) for m in groups])
        np.testing.assert_allclose(right, sg / sg.sum(), rtol=1e-9)
        assert q['right_vs_birth_fraction_max_abs'] < 1e-12
        w = np.array([[psi[[g for g, m in enumerate(groups) if i in m][0] * n + d]
                       for d in range(n)] for i in range(BT)])
        p_rows = prod.sum(axis=(1, 3))
        beta = (w[1:] * p_rows[1:]).sum() / (w * p_rows).sum()
        lam = (w * rows[1]).sum() / (kd * (w * rows[0]).sum())
        assert q['beta'] == pytest.approx(beta, rel=1e-10)
        np.testing.assert_allclose(q['beta_by_family'], (w[1:] * p_rows[1:]).sum(axis=1)
                                   / (w * p_rows).sum(), rtol=1e-10)
        assert q['lambda_s'] == pytest.approx(lam, rel=1e-10)
        assert q['beta_unweighted'] == pytest.approx(p_rows[1:].sum() / p_rows.sum(), rel=1e-12)
        betas[name] = q['beta']
    # blind grouping = the P2 type-blind definition psi.rowsum(D) / psi.rowsum(M0)
    m0, dsum = prod.sum(axis=(0, 1)), prod[1:].sum(axis=(0, 1))
    sb = m0.sum(axis=1) / m0.sum()
    _, psib = _left_perron(m0 / sb[None, :])
    assert betas['blind'] == pytest.approx((psib @ dsum.sum(axis=1)) / (psib @ m0.sum(axis=1)),
                                           rel=1e-10)
    assert abs(betas['pooled'] / betas['family'] - 1) > 1e-6       # groupings differ here
    assert abs(betas['blind'] / betas['family'] - 1) > 1e-6


# rank-one closed form: G_i^(j)[d, b] = f_i q_d c_j h_b
F1 = np.concatenate([[1 - 0.0065], 0.0065 * FAM])
C1 = np.array([1.0, 1.06, 1.08, 1.10, 1.12, 1.16, 1.20])          # importance per birth type
Q1, H1 = np.array([0.6, 0.4]), np.array([1.0, 0.75])
T1 = np.array([5e-5, 4e-5, 4.5e-5, 5.5e-5, 6e-5, 3e-5, 7e-5])      # time moment per type [s]


def _rank_one_arrays(key):
    prod = np.empty((BT, BT, 2, 2))
    for i, j, d, b in itertools.product(range(BT), range(BT), range(2), range(2)):
        prod[i, j, d, b] = F1[i] * Q1[d] * C1[j] * H1[b] * F1[j] * Q1[b]   # G s, s = f q
    nu, de = prod.sum(axis=0), np.moveaxis(prod[1:], 0, -1)
    tot1 = np.einsum('i,ijdb->db', T1, prod)
    del1 = np.moveaxis(T1[1:, None, None] * prod[1:].sum(axis=1), 0, -1)
    return _arrays(nu, de, key, mom1=(tot1, del1))


@pytest.mark.parametrize('key', ['A', 'R1'])
def test_resolved_beta_lambda_closed_form_with_delayed_importance_excess(key):
    arrays = _rank_one_arrays(key)
    ifp_beta, ifp_lam = 0.0072, 5.1e-5
    res = p3.resolved_mesh(arrays, key, ifp_beta, ifp_lam, list(0.0072 * FAM))
    c = (C1 * F1).sum()
    k = c * (H1 @ Q1)                                                  # = c * 0.9
    beta = (C1[1:] * F1[1:]).sum() / c
    cbar = (C1[1:] * F1[1:]).sum() / F1[1:].sum()                      # pooled delayed importance
    lam = {'family': (C1 * T1 * F1).sum() / (k * c),
           'pooled': (C1[0] * T1[0] * F1[0] + cbar * (T1[1:] * F1[1:]).sum()) / (k * c),
           'blind': (T1 * F1).sum() / k}
    want_beta = {'family': beta, 'pooled': beta, 'blind': 0.0065}
    ratio = {'family': C1[1:] / C1[0], 'pooled': np.full(NF, cbar), 'blind': np.ones(NF)}
    for name in ('family', 'pooled', 'blind'):
        q = res[name]
        assert q['k'] == pytest.approx(k, rel=1e-12)
        assert q['beta'] == pytest.approx(want_beta[name], rel=1e-12), name
        assert q['lambda_s'] == pytest.approx(lam[name], rel=1e-12), name
        np.testing.assert_allclose(q['importance_ratio_family_over_prompt'], ratio[name],
                                   rtol=1e-12)
        assert q['beta_unweighted'] == pytest.approx(0.0065, rel=1e-12)
        assert q['beta_over_IFP'] == pytest.approx(want_beta[name] / ifp_beta, rel=1e-12)
        assert q['lambda_over_IFP'] == pytest.approx(lam[name] / ifp_lam, rel=1e-12)
        assert q['right_vs_birth_fraction_max_abs'] < 1e-13
    np.testing.assert_allclose(res['family']['beta_by_family'], C1[1:] * F1[1:] / c, rtol=1e-12)
    np.testing.assert_allclose(res['family']['beta_by_family_over_IFP'],
                               C1[1:] * F1[1:] / c / (0.0072 * FAM), rtol=1e-12)
    assert res['family']['importance_ratio_delayed_over_prompt'] == pytest.approx(cbar, rel=1e-12)
    assert res['blind']['importance_ratio_delayed_over_prompt'] == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(res['production_per_birth_by_type'], C1 * 0.9, rtol=1e-12)
    assert res['family']['beta'] / res['blind']['beta'] == pytest.approx(cbar / c, rel=1e-12)


def test_moment_rows_type_split():
    arrays = _rank_one_arrays('R1')
    rows = p3.moment_rows(arrays, 'R1')
    r0 = np.array([[F1[i] * Q1[d] * 0.9 * (C1 * F1).sum() for d in range(2)] for i in range(BT)])
    np.testing.assert_allclose(rows[0], r0, rtol=1e-12)
    np.testing.assert_allclose(rows[1], T1[:, None] * r0, rtol=1e-12)
    with pytest.raises(ValueError, match='no born-type rows'):
        p3.moment_rows(arrays, 'R2')


# ------------------------------------------------------------------ gate G6
# Owner decision 2026-10-02: G6 is decided on the pooled replicas (replica means,
# se = sd/sqrt(R), 2 sigma); the seed-1 rule (sd = replica sample std, the G6 rule
# before the decision) is kept under primary_seed_diagnostic. Five replicas with
# offsets e = (0, -1, -1, +1, +1) (TFM) and e' = (0, -1, +1, 0, 0) (IFP),
#   beta_TFM,j = I + S + u e_j (+ D on seed 1 only),  beta_IFP,j = I + v e'_j.
# * D = 0: mean difference S, sd_TFM = u (sum e^2 = 4 over R - 1 = 4), sd_IFP =
#   v/sqrt(2), se^2 = u^2/5 and v^2/10, so the pooled boundary is |S| = S_BOUND =
#   2 sqrt(u^2/5 + v^2/10). The seed-1 difference is S on sigma_1 = sqrt(u^2 +
#   v^2/2) = sqrt(5) sigma_pooled: z_1 = 0.4 sqrt(5) factor ~ 0.894 factor, so the
#   seed-1 rule passes on both sides of the pooled boundary.
# * S = 0 (the pre-decision design): seed-1 difference D, sd_TFM^2 = u^2 + D^2/5,
#   seed-1 boundary |D| = D_BOUND = sqrt(5 (4 u^2 + 2 v^2)); the pooled difference
#   D/5 on sqrt((u^2 + D^2/5)/5 + v^2/10) > |D|/5 never reaches 1 sigma.

I_B, U_B, V_B = 0.0068, 1e-4, 1e-4
E_T, E_I = (0, -1, -1, 1, 1), (0, -1, 1, 0, 0)
S_BOUND = 2 * math.sqrt(U_B ** 2 / 5 + V_B ** 2 / 10)    # pooled |z| = 2 at S = S_BOUND
D_BOUND = math.sqrt(5 * (4 * U_B ** 2 + 2 * V_B ** 2))   # seed-1 |z| = 2 at D = D_BOUND


def _variant(beta, beta_ifp):
    return {'beta': beta, 'lambda_s': 5.2e-5, 'k': 1.0, 'beta_over_IFP': beta / beta_ifp,
            'lambda_over_IFP': 1.0, 'importance_ratio_delayed_over_prompt': 1.1,
            'beta_unweighted': 0.0065, 'beta_by_family': list(beta * FAM),
            'importance_ratio_family_over_prompt': [1.1] * NF}


def _g6_recs(pooled, family):
    """Five replicas (seed 1 first): the given pooled / family beta, IFP I + v e'."""
    ifp = [I_B + V_B * e for e in E_I]
    cs = {str(t): {q: 1.0 for q in ('expected_histories', 'n_sampled', 'n_empty',
                                    'birth_share_in_empty_columns', 'production_per_birth',
                                    'total_production_rel_error_no_cov',
                                    'column_rel_error_birth_weighted_median')}
          for t in range(BT)}
    return [{'seed': i + 1, 'beta_IFP': ifp[i], 'lambda_IFP_s': 5.1e-5,
             'beta_IFP_by_family': list(ifp[i] * FAM),
             'meshes': {'R1': {'beta_TFM_typeblind': 0.00622, 'lambda_TFM_s': 5.18e-5}},
             'resolved': {'R1': {'pooled': _variant(pooled[i], ifp[i]),
                                 'family': _variant(family[i], ifp[i]),
                                 'blind': _variant(0.00622, ifp[i]),
                                 'production_per_birth_by_type': [1.0] * BT}},
             'column_statistics': {'R1': cs}} for i in range(5)]


@pytest.mark.parametrize('factor', [0.99, 1.01, -0.99, -1.01])
def test_gate_g6_two_sigma_boundary_on_pooled_replica_means(factor):
    s = factor * S_BOUND
    pooled = [I_B + s + U_B * e for e in E_T]
    # the family variant would decide the other way: the gate must use 'pooled'
    off = 3.0 * S_BOUND if abs(factor) < 1 else -s
    recs = _g6_recs(pooled, [b + off for b in pooled])
    agg = p3.aggregate_p3(recs)
    g = p3.gate_g6(recs, agg, recs[0], 'R1')
    se_t, se_i = U_B / math.sqrt(5), V_B / math.sqrt(10)
    sig = math.hypot(se_t, se_i)
    assert (g['mesh'], g['variant'], g['n_replicas']) == ('R1', 'pooled', 5)
    assert g['value'] == pytest.approx(I_B + s, rel=1e-12)
    assert g['reference'] == pytest.approx(I_B, rel=1e-12)
    assert g['se'] == pytest.approx(se_t, rel=1e-9)
    assert g['reference_se'] == pytest.approx(se_i, rel=1e-9)
    assert g['sigma'] == pytest.approx(sig, rel=1e-9)
    assert g['difference'] == pytest.approx(s, rel=1e-9)
    assert g['z'] == pytest.approx(s / sig, rel=1e-9)
    assert (abs(g['z']) < 2) is (abs(factor) < 1)
    assert g['pass'] is (abs(factor) < 1)
    assert g['explanation'].startswith('PASS' if abs(factor) < 1 else 'FAIL')
    assert g['relative_difference'] == pytest.approx(s / I_B, rel=1e-9)
    assert 'mean beta_TFM,resolved(R1, pooled)' in g['criterion']
    assert 'se_TFM' in g['criterion'] and '2026-10-02' in g['decision']
    # the seed-1 rule, now a diagnostic, passes on BOTH sides of the pooled boundary
    pd = g['primary_seed_diagnostic']
    sig1 = math.hypot(U_B, V_B / math.sqrt(2))
    assert pd['seed'] == 1 and pd['value'] == I_B + s and pd['reference'] == I_B
    assert pd['sd_TFM'] == pytest.approx(U_B, rel=1e-9)
    assert pd['sigma'] == pytest.approx(sig1, rel=1e-9)
    assert pd['z'] == pytest.approx(s / sig1, rel=1e-9) and pd['pass'] is True
    # the replica-mean diagnostic of the gated variant is the gate; 'family' decides
    # the other way
    rm = g['diagnostics']['R1/pooled']['replica_mean']
    assert rm['z'] == pytest.approx(g['z'], rel=1e-12) and rm['pass'] is g['pass']
    assert g['diagnostics']['R1/family']['replica_mean']['pass'] is (abs(factor) > 1)
    assert g['typeblind_same_runs']['relative_to_IFP'] == pytest.approx(0.00622 / I_B - 1,
                                                                        rel=1e-12)
    assert [f['family'] for f in g['families']] == list(range(1, NF + 1))


@pytest.mark.parametrize('factor', [0.99, 1.01, -0.99, -1.01])
def test_gate_g6_primary_seed_diagnostic_keeps_pre_decision_rule(factor):
    dd = factor * D_BOUND
    pooled = [I_B + U_B * e for e in E_T]
    pooled[0] += dd                                    # seed 1 only (S = 0)
    recs = _g6_recs(pooled, pooled)
    agg = p3.aggregate_p3(recs)
    g = p3.gate_g6(recs, agg, recs[0], 'R1')
    pd = g['primary_seed_diagnostic']
    sd_t, sd_i = math.sqrt(U_B ** 2 + dd ** 2 / 5), V_B / math.sqrt(2)
    sig = math.hypot(sd_t, sd_i)
    assert pd['sd_TFM'] == pytest.approx(sd_t, rel=1e-9)
    assert pd['sd_IFP'] == pytest.approx(sd_i, rel=1e-9)
    assert pd['sigma'] == pytest.approx(sig, rel=1e-9)
    assert pd['difference'] == pytest.approx(dd, rel=1e-9)
    assert pd['z'] == pytest.approx(dd / sig, rel=1e-9)
    assert pd['pass'] is (abs(factor) < 1)
    assert pd['value'] == I_B + dd and pd['reference'] == I_B
    assert pd['relative_difference'] == pytest.approx(dd / I_B, rel=1e-12)
    assert 'on seed 1' in pd['criterion'] and 'before 2026-10-02' in pd['criterion']
    assert g['diagnostics']['R1/pooled']['primary_seed']['pass'] is (abs(factor) < 1)
    # governing pooled verdict: difference D/5 on sqrt(sd_t^2/5 + sd_i^2/5), |z| < 1
    zp = (dd / 5) / math.sqrt((sd_t ** 2 + sd_i ** 2) / 5)
    assert abs(zp) < 1 and g['z'] == pytest.approx(zp, rel=1e-9)
    assert g['pass'] is True and g['explanation'].startswith('PASS')


# ------------------------------------------------------------------ gate G2
# Owner decision 2026-10-02 (governing G2 in the P3 analysis): alpha_TFM,PK =
# (rho - beta_eff)/Lambda per replica, rho = rho_combined = 1 - 1/k of THAT
# replica, with the type-resolved 'pooled' beta_eff and Lambda on R1, vs the
# replica's alpha_PK(IFP); verdict on the replica means, |difference| <= 2
# sqrt(se_TFM^2 + se_IFP^2). Four replicas, e = (+1, -1, +1, -1):
#   alpha_gate,j = A + D + p e_j,   alpha_IFP,j = A + q e_j
# -> means A + D and A, se^2 = p^2/3 and q^2/3 (sum e^2 = 4, R - 1 = 3, R = 4),
# boundary |D| = 2 sqrt((p^2 + q^2)/3). Every other definition (R1 'family'
# variant, R1 type-blind, mesh A resolved and type-blind) has alpha A + D' + p e
# with D' = 10 x boundary when the gate passes and 0 when it fails (decides the
# other way), and its own Lambda. beta = rho - alpha Lambda, so the tool's
# (rho - beta)/Lambda returns the designed alpha only with the matching Lambda.

A_PK, P_PK, Q_PK = -130.0, 3.0, 2.0
E_PK = (1, -1, 1, -1)
A_BOUND = 2 * math.sqrt((P_PK ** 2 + Q_PK ** 2) / 3)
K_PK = (1.0004, 0.9996, 1.0010, 0.9990)
L_PK = (5.20e-5, 5.24e-5, 5.16e-5, 5.28e-5)
SEEDS_PK = (4, 2, 7, 1)
NO_ROOT = 'no root within (-0.99/max T_p, 0]'


def _g2_recs(dd, d_other):
    recs = []
    for j, (k, lam, seed) in enumerate(zip(K_PK, L_PK, SEEDS_PK)):
        rho = 1.0 - 1.0 / k
        a_g = A_PK + dd + P_PK * E_PK[j]
        a_o = A_PK + d_other + P_PK * E_PK[j]
        lam_b, lam_a, lam_ab = 1.03 * lam, 0.98 * lam, 1.01 * lam
        recs.append({
            'seed': seed, 'k_combined': k, 'rho_combined': rho,
            'alpha_PK_IFP_per_s': A_PK + Q_PK * E_PK[j],
            'meshes': {
                'R1': {'beta_TFM_typeblind': rho - a_o * lam_b, 'lambda_TFM_s': lam_b,
                       'prompt_alpha': {'alpha_per_s': None, 'alpha_linearized_per_s': -121.0,
                                        'T_max_s': 2.0e-2, 'pole_per_s': -50.0,
                                        'reason': NO_ROOT}},
                'A': {'beta_TFM_typeblind': rho - a_o * lam_ab, 'lambda_TFM_s': lam_ab,
                      'prompt_alpha': {'alpha_per_s': -128.5, 'alpha_linearized_per_s': -131.0,
                                       'T_max_s': 1.0e-3, 'pole_per_s': -1000.0,
                                       'pole_pinned': False}}},
            'resolved': {
                'R1': {'pooled': {'beta': rho - a_g * lam, 'lambda_s': lam},
                       'family': {'beta': rho - a_o * lam, 'lambda_s': lam}},
                'A': {'pooled': {'beta': rho - a_o * lam_a, 'lambda_s': lam_a}}}})
    return recs


@pytest.mark.parametrize('factor', [0.99, 1.01, -0.99, -1.01])
def test_gate_g2_type_resolved_pk_alpha_on_r1_pooled_replicas(factor):
    dd = factor * A_BOUND
    ok = abs(factor) < 1
    d_other = 10.0 * A_BOUND if ok else 0.0
    recs = _g2_recs(dd, d_other)
    primary = recs[SEEDS_PK.index(1)]
    g = p3.gate_g2(recs, primary, 'R1')
    se_t, se_i = P_PK / math.sqrt(3), Q_PK / math.sqrt(3)
    sig = math.hypot(se_t, se_i)
    assert (g['mesh'], g['variant']) == ('R1', 'pooled')
    np.testing.assert_allclose(g['alpha_TFM_PK_per_replica']['values'],
                               [A_PK + dd + P_PK * e for e in E_PK], rtol=1e-9)
    assert g['value'] == pytest.approx(A_PK + dd, rel=1e-9)
    assert g['se'] == pytest.approx(se_t, rel=1e-7)
    assert g['reference'] == pytest.approx(A_PK, rel=1e-12)
    assert g['reference_se'] == pytest.approx(se_i, rel=1e-9)
    assert g['sigma'] == pytest.approx(sig, rel=1e-7)
    assert g['z'] == pytest.approx(dd / sig, rel=1e-7)
    assert g['pass'] is ok and g['explanation'].startswith('PASS' if ok else 'FAIL')
    assert g['relative_difference'] == pytest.approx(dd / A_PK, rel=1e-7)
    assert 'governing' in g['status'] and '2026-10-02' in g['decision']
    assert 'type-resolved' in g['criterion'] and 'se_TFM' in g['criterion']
    # diagnostics: mesh A and the type-blind P2 definition, each with its own
    # beta and Lambda, decide the other way
    assert sorted(g['other_meshes']) == ['A']
    assert sorted(g['typeblind_P2_definition']) == ['A', 'R1']
    for d in [g['other_meshes']['A']] + list(g['typeblind_P2_definition'].values()):
        assert d['value'] == pytest.approx(A_PK + d_other, rel=1e-9)
        assert d['pass'] is (not ok)
    # the elementwise-exponential renewal root: recorded per mesh, no root on R1
    rr = g['renewal_root_diagnostic']
    assert rr['diagnostic_only'] is True and rr['seed'] == 1
    assert rr['per_mesh']['R1']['alpha_TFM_renewal_root_per_s'] is None
    assert rr['per_mesh']['R1']['reason'] == NO_ROOT
    assert rr['per_mesh']['R1']['pole_per_s'] == -50.0
    assert rr['per_mesh']['R1']['pole_pinned'] is None
    assert rr['per_mesh']['R1']['root_extended_bracket_per_s'] is None
    assert rr['per_mesh']['A']['alpha_TFM_renewal_root_per_s'] == -128.5
    assert rr['per_mesh']['A']['pole_pinned'] is False


# ------------------------------------------------------ pk-transient option

def _pk_fakes(monkeypatch, calls):
    monkeypatch.setattr(B, 'self_test', lambda: {'summary': {'pass': True}})
    monkeypatch.setattr(p3, 'self_test', lambda: {'summary': {'pass': True}})
    monkeypatch.setattr(B, 'load_export', lambda e: ({}, {'statepoint_metadata': {'seed': 1}}))
    monkeypatch.setattr(B, 'ifp_params', lambda a: {
        'k_combined': 1.0, 'lambda_s': 5e-5, 'beta': 0.007, 'family_fractions': list(FAM),
        'lam': [0.0133, 0.0327, 0.1208, 0.3028, 0.8495, 2.853]})

    def model(tag):
        return {'op': tag, 'n_active': 3, 'k_TFM': 1.0, 'k_kin': 1.0, 'lambda_TFM_s': 5e-5,
                'beta_TFM': 0.0068}
    monkeypatch.setattr(B, 'mesh_kinetics', lambda a, key: model(('tfm_b', key)))
    monkeypatch.setattr(p3, 'resolved_kinetics',
                        lambda a, key, grouping='pooled': model((grouping, key)))
    monkeypatch.setattr(B, 'inhour_models', lambda mk, ifp, rho: {
        's_per_s': {'TFM_matrix': 1.0}, 'relative_differences': {
            'TFM_vs_PK_IFP [total]': 0.01,
            'TFM_vs_PK_TFM [spatial/kernel + model form]': 0.001}})
    monkeypatch.setattr(B, 'inhour_tfm', lambda op, rho: 1.0)

    def time_case(mk, ifp, rho, t_end):
        calls.append((mk['op'], t_end))
        d = {'max_abs_rel': 0.02}
        return ({'differences': {'TFM_vs_PK_IFP [total]': d, 'TFM_vs_PK_IFP late': d}},
                {'t': np.arange(3.0), 'P_TFM': np.ones(3)})
    monkeypatch.setattr(p3, '_time_case', time_case)


@pytest.mark.parametrize('td,skipped', [('A', ['R1']), ('A,R1', []), ('R1', ['A'])])
def test_pk_transient_time_domain_meshes_option_recorded(tmp_path, monkeypatch, td, skipped):
    calls = []
    _pk_fakes(monkeypatch, calls)
    exp = tmp_path / 'exp'
    exp.mkdir()
    (exp / 'manifest.json').write_text('{}')
    out = tmp_path / 'pk'
    rc = p3.main(['pk-transient', '--export', str(exp), '--out-dir', str(out), '--meshes',
                  'A,R1', '--steps-dollars', '0.5', '--time-cases', '0.5:10',
                  '--time-domain-meshes', td])
    assert rc == 0
    res = json.loads((out / 'pk_transient.json').read_text())
    td_list = td.split(',')
    assert res['time_domain_meshes'] == td_list
    assert sorted(res['time_domain_skipped']) == skipped
    assert calls == [((tag, key), 10.0) for key in ('A', 'R1') if key in td_list
                     for tag in ('tfm_b', 'pooled')]
    for key in ('A', 'R1'):
        m = res['meshes'][key]
        assert len(m['inhour']) == 1                     # inhour roots on every mesh
        assert len(m['time_domain']) == (1 if key in td_list else 0)
        if key in skipped:
            assert m['summary']['time_TFM_vs_PK_IFP_max_abs_rel'] == \
                'skipped (see time_domain_skipped)'
        else:
            assert m['summary']['time_TFM_vs_PK_IFP_max_abs_rel'] == {'blind': 0.02,
                                                                      'resolved': 0.02}
    with np.load(out / 'pk_transient_curves.npz') as z:
        assert {f.split('_')[0] for f in z.files} == set(td_list)
    md = (out / 'pk_transient.md').read_text()
    for key in skipped:
        assert f'Time domain on {key}: skipped' in md


def test_pk_transient_cli_refusals(tmp_path, capsys):
    out = tmp_path / 'pk'
    assert p3.main(['pk-transient', '--export', str(tmp_path), '--out-dir', str(out),
                    '--meshes', 'A', '--time-domain-meshes', 'A,R1']) == 2
    assert 'not among' in capsys.readouterr().err and not out.exists()
    out.mkdir()
    (out / 'pk_transient.md').write_text('old')
    assert p3.main(['pk-transient', '--export', str(tmp_path), '--out-dir', str(out)]) == 2
    assert 'append-only' in capsys.readouterr().err
    assert (out / 'pk_transient.md').read_text() == 'old'


# ---------------------------------------------------------- run (fake binary)

BANNER = 'OpenMC version 0.16.1-dev53\nCommit hash: 1f95c65b9\n'


def _fake_openmc(tmp, run_rc=0, writes=('statepoint.20.h5',), name='openmc'):
    path = tmp / 'bin' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['#!/bin/sh', 'if [ "$1" = "--version" ]; then', f"cat <<'EOF'\n{BANNER}EOF",
             'exit 0', 'fi', 'echo running > ran.marker']
    lines += [f"echo synthetic > '{sp}'" for sp in writes]
    lines.append(f'exit {run_rc}')
    path.write_text('\n'.join(lines) + '\n')
    path.chmod(0o755)
    return path


def _run_dir(tmp, name='run'):
    run = tmp / name
    run.mkdir(parents=True)
    for n in B.RUN_INPUTS:
        (run / n).write_text(f'<{n.split(".")[0]}/>\n')
    (run / B.SPEC).write_text(json.dumps({'tally_memory': {'bytes': 123456, 'p3_bytes': 7890}}))
    xs = tmp / 'cross_sections.xml'
    xs.write_text('<cross_sections/>\n')
    return run, xs


def test_run_writes_memory_record_only_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr(B, 'OPENMC_CLONE', tmp_path / 'no-openmc-clone')
    run, xs = _run_dir(tmp_path)
    out = p3.run(run, _fake_openmc(tmp_path), xs)
    assert out == run / B.RUN_INFO
    assert json.loads(out.read_text())['returncode'] == 0
    mem = json.loads((run / 'run_memory.json').read_text())
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    assert mem['platform'] == sys.platform
    if sys.platform != 'darwin':
        assert mem['ru_maxrss_unit'] == 'KiB'
        assert mem['peak_rss_children_bytes'] == mem['ru_maxrss_raw'] * 1024
    assert 0 < mem['ru_maxrss_raw'] <= after
    assert (mem['tally_memory_estimate_bytes'], mem['p3_tally_memory_estimate_bytes']) == \
        (123456, 7890)
    # an existing record is refused before the binary runs
    run2, _ = _run_dir(tmp_path, 'run2')
    (run2 / 'run_memory.json').write_text('old')
    with pytest.raises(FileExistsError):
        p3.run(run2, _fake_openmc(tmp_path), xs)
    assert not (run2 / 'ran.marker').exists() and not (run2 / B.RUN_INFO).exists()
    assert (run2 / 'run_memory.json').read_text() == 'old'


def test_run_failure_raises_original_exception_without_memory_record(tmp_path, monkeypatch,
                                                                     capsys):
    monkeypatch.setattr(B, 'OPENMC_CLONE', tmp_path / 'no-openmc-clone')
    run, xs = _run_dir(tmp_path)
    crash = _fake_openmc(tmp_path, run_rc=5, writes=(), name='openmc-crash')
    with pytest.raises(RuntimeError, match=r'^OpenMC exited with 5 and 0 statepoint\(s\)'):
        p3.run(run, crash, xs)
    assert (run / 'ran.marker').exists() and (run / B.RUN_INFO).exists()
    assert not (run / 'run_memory.json').exists()
    # inputs missing: tfm_b.run's ValueError passes through unchanged
    run2, _ = _run_dir(tmp_path, 'run2')
    (run2 / 'tallies.xml').unlink()
    with pytest.raises(ValueError, match='OpenMC inputs missing'):
        p3.run(run2, crash, xs)
    assert not (run2 / 'run_memory.json').exists()
    # CLI: exit 2 with the original exception reported
    run3, _ = _run_dir(tmp_path, 'run3')
    assert p3.main(['run', '--run-dir', str(run3), '--openmc-binary', str(crash),
                    '--cross-sections', str(xs)]) == 2
    assert 'RuntimeError: OpenMC exited with 5' in capsys.readouterr().err
    assert not (run3 / 'run_memory.json').exists()


# ------------------------------------------------- self-test, CLI, generate

def test_self_test_subcommand_without_openmc_or_h5py(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setitem(sys.modules, 'h5py', None)
    out = tmp_path / 'self_test.json'
    assert p3.main(['self-test', '--out', str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec['summary']['pass'] is True
    assert set(rec['checks']) == {'family_beta_vs_dense', 'family_k_vs_dense',
                                  'pooled_vs_family_identical_delayed_columns',
                                  'blind_vs_unweighted_identical_columns',
                                  'family_vs_unweighted_identical_columns'}
    assert all(v < 1e-10 for v in rec['checks'].values())
    assert f'wrote {out}' in capsys.readouterr().out
    before = out.read_bytes()
    assert p3.main(['self-test', '--out', str(out)]) == 2
    assert out.read_bytes() == before
    assert p3.main(['self-test']) == 0
    assert 'self-test passed' in capsys.readouterr().out


@pytest.mark.parametrize('bm', ['R1', 'A,R2', 'R2'])
def test_generate_cli_rejects_born_meshes(tmp_path, capsys, bm):
    out = tmp_path / 'run'
    assert p3.main(['generate', '--deck-dir', str(tmp_path / 'nodeck'), '--out-dir', str(out),
                    '--seed', '1', '--born-meshes', bm]) == 2
    assert '--born-meshes must contain A' in capsys.readouterr().err and not out.exists()


def test_analyze_cli_append_only_and_missing_subcommand(tmp_path, capsys):
    out = tmp_path / 'an'
    out.mkdir()
    (out / 'gates.json').write_text('old')
    assert p3.main(['analyze', '--exports', str(tmp_path / 'x'), '--out-dir', str(out)]) == 2
    assert 'append-only' in capsys.readouterr().err
    assert (out / 'gates.json').read_text() == 'old' and not (out / 'analysis.json').exists()
    with pytest.raises(SystemExit) as e:
        p3.main([])
    assert e.value.code == 2


def test_spec_and_tally_memory_per_documented_filters(tmp_path):
    deck = _deck(tmp_path)
    spec = p3.eigen_spec(deck, 3, BUDGET)
    na, n1 = 8 * 8 * 4, 10 ** 3
    want = {'bt_nu': (31, ['DelayedGroupBorn', 'MeshBorn', 'Mesh'], [BT, na, na], 2),
            'bt_del': (32, ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup'],
                       [BT, na, na, NF], 1),
            'bt_abs': (33, ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'LifetimeMoment'],
                       [BT, na, na, 3], 1),
            'r1_bt_nu': (41, ['DelayedGroupBorn', 'MeshBorn', 'Mesh'], [BT, n1, n1], 2),
            'r1_bt_del': (42, ['DelayedGroupBorn', 'MeshBorn', 'Mesh', 'DelayedGroup'],
                          [BT, n1, n1, NF], 1),
            'r1_del_rowmom': (43, ['Mesh', 'DelayedGroup', 'LifetimeMoment'], [n1, NF, 3], 1)}
    lay = spec['tally_memory']
    for name, (tid, kinds, counts, ns) in want.items():
        t = spec['tallies'][name]
        assert t['id'] == tid and [f['type'] for f in t['filters']] == kinds
        assert t['estimator_expected'] == 'collision'
        assert lay['per_tally'][name]['filter_bin_counts'] == counts
        assert lay['per_tally'][name]['n_results'] == int(np.prod(counts)) * ns
    dgb = spec['tallies']['bt_nu']['filters'][0]
    assert dgb['bins'] == list(range(BT)) and dgb['id'] == 7
    assert spec['tallies']['r1_bt_del']['filters'][1]['id'] == 11
    p3n = sum(int(np.prod(c)) * ns for _, _, c, ns in want.values())
    assert lay['p3_n_results'] == p3n and lay['p3_bytes'] == 24 * p3n
    assert 'r2_nu' not in spec['tallies'] and spec['born_meshes'] == ['A', 'R1']
    only_a = p3.eigen_spec(deck, 3, BUDGET, born_meshes=('A',))
    assert not {'r1_bt_nu', 'r1_bt_del', 'r1_del_rowmom'} & set(only_a['tallies'])
    assert 'r1_mom' in only_a['tallies']                        # P2 R1 tallies kept


def test_generate_writes_born_type_tallies(tmp_path):
    openmc = pytest.importorskip('openmc')
    if not hasattr(openmc, 'DelayedGroupBornFilter'):
        pytest.skip('installed openmc has no DelayedGroupBornFilter (not the P3 clone)')
    deck = _deck(tmp_path)
    p3.generate(deck, tmp_path / 'run', seed=3)
    root = ET.parse(tmp_path / 'run' / 'tallies.xml').getroot()
    filters = {int(f.get('id')): f for f in root.findall('filter')}
    assert filters[7].get('type') == 'delayedgroupborn'
    assert filters[7].findtext('bins').split() == [str(i) for i in range(BT)]
    tallies = {int(t.get('id')): t for t in root.findall('tally')}
    doc = {31: ([7, 1, 2], 'collision'), 32: ([7, 1, 2, 3], 'collision'), 33: ([7, 1, 2, 4], None),
           41: ([7, 11, 12], 'collision'), 42: ([7, 11, 12, 3], 'collision'),
           43: ([12, 3, 4], None)}
    for tid, (fids, est) in doc.items():
        t = tallies[tid]
        assert [int(x) for x in t.findtext('filters').split()] == fids, tid
        assert t.findtext('estimator') == est, tid
    with pytest.raises(FileExistsError):
        p3.generate(deck, tmp_path / 'run', seed=3)


# ----------------------------- TASK-20261128-01 P2 (D3): --npz-uncompressed

def _npz_members(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return {i.filename: i.compress_type for i in z.infolist()}


def test_save_arrays_default_is_deflated_and_option_is_stored(tmp_path):
    import zipfile
    arrays = {'a': np.zeros(4000), 'b': np.arange(7.0), 'c': np.array([1, -3, 7])}
    outs = {}
    for name, kw in (('d', {}), ('t', dict(compressed=True)), ('f', dict(compressed=False)),
                     ('d2', {})):                       # last: the option leaves no state behind
        d = tmp_path / name
        d.mkdir()
        rt, reread, digests, finalize, cleanup = B._save_arrays(d, arrays, False, **kw)
        finalize()
        outs[name] = d / B.NPZ
        assert rt['npz_max_abs_diff'] == 0.0 and digests[B.NPZ] == B._sha256(d / B.NPZ)
        assert not (d / (B.NPZ + '.partial.npz')).exists()
    for n in ('d', 't', 'd2'):
        assert set(_npz_members(outs[n]).values()) == {zipfile.ZIP_DEFLATED}, n
    assert set(_npz_members(outs['f']).values()) == {zipfile.ZIP_STORED}
    assert outs['d'].read_bytes() == outs['t'].read_bytes() == outs['d2'].read_bytes()
    assert outs['f'].stat().st_size > outs['d'].stat().st_size
    with np.load(outs['f']) as zf, np.load(outs['d']) as zd:
        assert zf.files == zd.files
        for k in zf.files:
            assert zf[k].dtype == zd[k].dtype and zf[k].tobytes() == zd[k].tobytes()


def _run_pk(tmp_path, monkeypatch, name, *extra):
    _pk_fakes(monkeypatch, [])
    exp = tmp_path / 'exp'
    exp.mkdir(exist_ok=True)
    (exp / 'manifest.json').write_text('{}')
    out = tmp_path / name
    rc = p3.main(['pk-transient', '--export', str(exp), '--out-dir', str(out), '--meshes',
                  'A,R1', '--steps-dollars', '0.5', '--time-cases', '0.5:10',
                  '--time-domain-meshes', 'A,R1', *extra])
    assert rc == 0
    return out


def test_pk_transient_python_api_option_defaults_off():
    import inspect
    sig = inspect.signature(p3.pk_transient)
    prm = sig.parameters['npz_uncompressed']
    assert prm.default is False and prm.kind is inspect.Parameter.KEYWORD_ONLY
    assert inspect.signature(B._save_arrays).parameters['compressed'].default is True


# ---------------------- TASK-20261129-02 H1 T2 (a): a ~/ run_info path (backlog:652)


def test_backlog652_run_info_path_expands_home(tmp_path, monkeypatch):
    """backlog:652: a replica's ``run_info`` read from a ``~/...`` path is found
    under $HOME (``expanduser``); an absolute path reads as before, and a
    missing file raises ``FileNotFoundError``."""
    ri = tmp_path / 'ri' / 'run_info.json'
    ri.parent.mkdir()
    ri.write_text('{"seed": 7}')
    monkeypatch.setenv('HOME', str(tmp_path))
    assert p3._run_info_of({'run_info': {'path': '~/ri/run_info.json'}}) == {'seed': 7}
    assert p3._run_info_of({'run_info': {'path': str(ri)}}) == {'seed': 7}
    with pytest.raises(FileNotFoundError):
        p3._run_info_of({'run_info': {'path': '~/ri/missing.json'}})
