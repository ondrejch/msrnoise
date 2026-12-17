"""TFM-B P2 (tools/tfm_b.py): lifetime-moment export layout and units, and
the analysis math (fission matrix, Lambda/beta, prompt alpha, R, inhour and
point kinetics, fixed-source containment and transfer functions).

Expected values are derived here, independently of the tool:

* OpenMC layout: tally filter bins are flat with the FIRST filter SLOWEST;
  the synthetic statepoint enumerates bins with itertools.product in filter
  order (last filter fastest) and encodes each bin's own indices in its
  value, on non-cubic meshes, so any axis permutation shows. Mesh bins are
  OpenMC's flat RegularMesh index d = ix + nx*(iy + ny*iz) (x fastest).
* LifetimeMomentFilter bin n weights the score by tau^n: units score x s^n.
  An exponential time kernel with mean T gives M_n = A n! T^n.
* Matrices are per total source neutron, M[d, b] = s_b G[d, b], with
  s = rowsum(M0)/sum(M0) stationary; G = M diag(1/s); 2x2 examples have
  closed-form Perron pairs.
* Inhour equations are checked against the roots of their own polynomial
  forms; point kinetics with one delayed group against its two-exponential
  closed form; the one-bin TFM time domain against an eigen-decomposition of
  its 2x2 system.
* Gates (owner decisions 2026-10-02): synthetic replica records with
  closed-form means, sample stds and standard errors; G1 refinement at 0.99 % /
  1.01 % relative change, 2-sigma boundaries at 0.99x / 1.01x on both signs.

The export tests run without openmc and h5py (CI installs neither): stub
`openmc` / `h5py` modules serve a StatePoint-like object and an HDF5-like
dict, and the HDF5 copy is skipped (write_h5=False). Only the generate test
needs the TFM-B OpenMC clone (skipped otherwise). No OpenMC run.
"""
import cmath
import importlib.util
import itertools
import json
import math
import sys
import types
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from support_tfm import _deck, FakeH5, RegularMesh

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('tfm_b', ROOT / 'tools' / 'tfm_b.py')
tfm_b = importlib.util.module_from_spec(_spec)
sys.modules.setdefault('tfm_b', tfm_b)
_spec.loader.exec_module(tfm_b)

NF = 6
# non-cubic meshes (nx != ny, nz > 1 where possible)
MESH_OVR = {'A': {'dims': (3, 2, 2)}, 'R1': {'dims': (2, 1, 3)}, 'R2': {'dims': (1, 2, 2)}}
BUDGET = {'particles': 1000, 'batches': 20, 'inactive': 5}
SEED = 7
N_REAL = BUDGET['batches'] - BUDGET['inactive']
SP_VERSION = (0, 16, 1)
KEFF = (1.0071, 0.0004)
AXIS = {'MeshBorn': 'b', 'Mesh': 'd', 'DelayedGroup': 'f', 'LifetimeMoment': 'm'}
FAM = np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042])          # sums to 1
LAM = np.array([0.0133, 0.0327, 0.1208, 0.3028, 0.8495, 2.853])      # 1/s


def flat_d(ix, iy, iz, dims):
    """OpenMC RegularMesh flat bin, x fastest."""
    nx, ny, _ = dims
    return ix + nx * (iy + ny * iz)


# ----------------------------------------------------- synthetic statepoint

def index_payload(tally, score_j, ix):
    """Distinct positive value encoding the tally, score and every axis index
    (all axis sizes here are < 13)."""
    v = 1.0 + 0.5 * score_j + 1e5 * tally['id']
    for a, w in (('b', 1), ('d', 13), ('f', 13 ** 2), ('m', 13 ** 3)):
        v += w * ix.get(a, 0)
    return v


def _a_t(d, b):
    """Physical payload: production A[d, b] and exponential mean time T[d, b] [s]."""
    return 0.01 * (1 + b + 13 * d), 1e-5 * (1.0 + 0.37 * d + 0.11 * b)


def physical_payload(tally, score_j, ix):
    """Exponential kernels on the A-mesh moment tally: M_n = A n! T^n."""
    if tally['id'] != 1:
        return index_payload(tally, score_j, ix)
    a, t = _a_t(ix['d'], ix['b'])
    n = ix['m']
    if score_j == 1:                          # prompt: 0.993 A, kernel 0.9 T
        a, t = 0.993 * a, 0.9 * t
    return a * math.factorial(n) * t ** n


FILTER_CLS = {k: type(k + 'Filter', (), {}) for k in
              ('MeshBorn', 'Mesh', 'DelayedGroup', 'LifetimeMoment', 'Time')}


def _filter(f, meshes, spec):
    obj = FILTER_CLS[f['type']]()
    obj.id = f['id']
    if f['type'] in ('MeshBorn', 'Mesh'):
        obj.mesh = meshes[spec['meshes'][f['mesh']]['id']]
        obj.num_bins = spec['meshes'][f['mesh']]['n_bins']
    elif f['type'] == 'DelayedGroup':
        obj.bins = list(f['bins'])
        obj.num_bins = len(f['bins'])
    else:
        obj.order = f['order']
        obj.num_bins = f['order'] + 1
    return obj


def _counts(t, spec):
    out = []
    for f in t['filters']:
        if f['type'] in ('MeshBorn', 'Mesh'):
            out.append(spec['meshes'][f['mesh']]['n_bins'])
        elif f['type'] == 'DelayedGroup':
            out.append(NF)
        else:
            out.append(3)
    return out


def flat_values(t, spec, payload, j):
    """OpenMC flat filter-bin vector: itertools.product varies the LAST filter
    fastest, i.e. the first filter is slowest."""
    names = [AXIS[f['type']] for f in t['filters']]
    combos = itertools.product(*[range(n) for n in _counts(t, spec)])
    return np.array([payload(t, j, dict(zip(names, c))) for c in combos], dtype=float)


class FakeStatePoint:
    def __init__(self, spec, payload, bank, tweak=None):
        self.seed, self.run_mode = SEED, 'eigenvalue'
        self.n_particles, self.n_batches = BUDGET['particles'], BUDGET['batches']
        self.n_inactive, self.generations_per_batch = BUDGET['inactive'], 1
        self.n_realizations = N_REAL
        self.keff = types.SimpleNamespace(n=KEFF[0], s=KEFF[1])
        self.date_and_time = '2026-10-02 10:00:00'
        self.version = SP_VERSION
        self._f = types.SimpleNamespace(attrs={'version': (18, 1), 'git_sha1': 'f' * 40})
        self.meshes = {m['id']: RegularMesh(m) for m in spec['meshes'].values()}
        self.tallies, self.h5 = {}, {'source_bank': bank}
        for name, t in spec['tallies'].items():
            means = np.stack([flat_values(t, spec, payload, j)
                              for j in range(len(t['scores']))], axis=1)
            std = 0.25 * means + 0.1
            tally = types.SimpleNamespace(
                filters=[_filter(f, self.meshes, spec) for f in t['filters']],
                scores=list(t['scores']), estimator=t['estimator_expected'],
                mean=means[:, None, :], std_dev=std[:, None, :])
            if tweak:
                tweak(name, tally)
            self.tallies[t['id']] = tally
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


BANK_R = np.array([[0.0, 0.0, 0.0], [25.0, -25.0, 19.0], [30.0, 0.0, 0.0],
                   [0.0, 0.0, 20.0], [-89.0, 89.0, -39.0], [95.0, 0.0, 0.0],
                   [-26.0, -26.0, -40.0]])
BANK_W = np.array([1.0, 2.0, 1.5, 0.5, 1.0, 0.25, 3.0])


def _bank():
    dt = np.dtype([('r', [('x', 'f8'), ('y', 'f8'), ('z', 'f8')]), ('wgt', 'f8'),
                   ('delayed_group', 'i4')])
    b = np.zeros(len(BANK_R), dtype=dt)
    b['r']['x'], b['r']['y'], b['r']['z'] = BANK_R.T
    b['wgt'] = BANK_W
    b['delayed_group'] = [0, 0, 3, 0, 0, 1, 0]
    return b


def make_kit(tmp: Path, payload=index_payload, tweak=None, monkeypatch=None):
    """Run directory recorded as a successful `tfm_b run`, plus the stub
    openmc/h5py modules serving the synthetic statepoint."""
    deck = _deck(tmp)
    spec = tfm_b.eigen_spec(deck, SEED, BUDGET, ('A', 'R1', 'R2'), MESH_OVR)
    run = tmp / 'run'
    run.mkdir()
    (run / 'geometry.xml').write_text((deck / 'geometry.xml').read_text())
    (run / 'materials.xml').write_text((deck / 'materials.xml').read_text())
    (run / 'settings.xml').write_text(
        '<settings><run_mode>eigenvalue</run_mode><ifp_n_generation>10</ifp_n_generation>'
        f'<seed>{SEED}</seed></settings>\n')
    (run / 'tallies.xml').write_text('<tallies/>\n')
    spec['inputs_sha256'] = {n: tfm_b._sha256(run / n) for n in tfm_b.RUN_INPUTS}
    (run / tfm_b.SPEC).write_text(json.dumps(spec))
    sp_path = run / 'statepoint.20.h5'
    sp_path.write_bytes(b'synthetic statepoint placeholder')
    info = {'tool': 'tfm_b run', 'returncode': 0, 'inputs_sha256': spec['inputs_sha256'],
            'statepoints_sha256': {sp_path.name: tfm_b._sha256(sp_path)},
            'openmc_binary': {'path': '/fake/openmc', 'version': list(SP_VERSION)},
            'cross_sections': {'path': '/fake/cross_sections.xml'},
            'openmc_clone_at_run': None, 'OMP_NUM_THREADS': '1'}
    (run / tfm_b.RUN_INFO).write_text(json.dumps(info))
    sp = FakeStatePoint(spec, payload, _bank(), tweak)
    if monkeypatch is not None:
        stub = types.ModuleType('openmc')
        stub.StatePoint = lambda path, autolink=True: sp
        h5 = types.ModuleType('h5py')
        h5.File = lambda path, mode='r': FakeH5(sp.h5)
        monkeypatch.setitem(sys.modules, 'openmc', stub)
        monkeypatch.setitem(sys.modules, 'h5py', h5)
        monkeypatch.setattr(tfm_b, 'OPENMC_CLONE', tmp / 'no-openmc-clone')
    return types.SimpleNamespace(spec=spec, run=run, sp=sp, sp_path=sp_path)


def _export(kit, out):
    return tfm_b.export(kit.run, out, write_h5=False)


def _expected(t, spec, payload, j, dst):
    """Expected exported array on axes dst from the payload function."""
    names = [AXIS[f['type']] for f in t['filters']]
    sizes = dict(zip(names, _counts(t, spec)))
    out = np.empty([sizes[a] for a in dst])
    for idx in itertools.product(*[range(sizes[a]) for a in dst]):
        out[idx] = payload(t, j, dict(zip(dst, idx)))
    return out


# exported key, tally name, score index, exported axes (documented orientation)
EXPORTED = [
    ('nu_fission_mom', 'nu_mom', 0, 'mdb'), ('prompt_nu_fission_mom', 'nu_mom', 1, 'mdb'),
    ('delayed_nu_fission_mom', 'del_mom', 0, 'mdbf'), ('nu_fission_tl', 'nu_tl', 0, 'db'),
    ('absorption', 'abs', 0, 'db'), ('inverse_velocity', 'inv', 0, 'd'),
    ('ifp_time_num', 'ifp', 0, ''), ('ifp_beta_num', 'ifp', 1, ''), ('ifp_denom', 'ifp', 2, ''),
    ('ifp_beta_num_by_family', 'ifp_dg', 0, 'f'),
    ('delayed_nu_fission_global', 'decay', 0, 'f'), ('decay_rate', 'decay', 1, 'f'),
    ('r1_nu_fission_mom', 'r1_mom', 0, 'mdb'), ('r1_prompt_nu_fission_mom', 'r1_mom', 1, 'mdb'),
    ('r1_delayed_nu_fission', 'r1_del', 0, 'dbf'), ('r2_nu_fission', 'r2_nu', 0, 'db'),
    ('r2_nu_fission_rowmom', 'r2_rowmom', 0, 'md'),
]


# ------------------------------------------------------------ export tests

def test_export_layout_orientation_and_birth_fraction(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch=monkeypatch)
    man_path = _export(kit, tmp_path / 'exp')
    arrays, man = tfm_b.load_export(tmp_path / 'exp')
    spec = kit.spec
    for key, tname, j, dst in EXPORTED:
        t = spec['tallies'][tname]
        want = _expected(t, spec, index_payload, j, list(dst))
        got = arrays[f'{key}_mean']
        assert got.shape == want.shape, key
        np.testing.assert_array_equal(got, want, err_msg=key)
        np.testing.assert_allclose(arrays[f'{key}_std'], 0.25 * want + 0.1, rtol=1e-15,
                                   err_msg=key)
    nA, n1, n2 = 12, 6, 4
    assert arrays['nu_fission_mom_mean'].shape == (3, nA, nA)
    assert arrays['delayed_nu_fission_mom_mean'].shape == (3, nA, nA, NF)
    assert arrays['r2_nu_fission_rowmom_mean'].shape == (3, n2)
    # moment axis first: bin n of M_n is LifetimeMoment bin n
    m = arrays['nu_fission_mom_mean']
    assert np.all(m[1] - m[0] == 13 ** 3) and np.all(m[2] - m[0] == 2 * 13 ** 3)
    # destination = Mesh filter, birth = MeshBorn filter
    assert m[0, 1, 0] - m[0, 0, 0] == 13 and m[0, 0, 1] - m[0, 0, 0] == 1
    # birth fraction s = rowsum(M0)/sum(M0) over destinations (dest axis)
    for pre, m0 in (('', m[0]), ('r1_', arrays['r1_nu_fission_mom_mean'][0]),
                    ('r2_', arrays['r2_nu_fission_mean'])):
        row = np.array([sum(m0[d, b] for b in range(m0.shape[1])) for d in range(m0.shape[0])])
        np.testing.assert_allclose(arrays[f'{pre}birth_fraction'], row / row.sum(), rtol=1e-14)
    lam = arrays['decay_rate_mean'] / arrays['delayed_nu_fission_global_mean']
    np.testing.assert_allclose(arrays['decay_constant_per_s'], lam, rtol=1e-15)
    # flat x-fastest mesh bins on the non-cubic meshes: dims recorded in (nx, ny, nz)
    # order and the dest axis is the flat index itself (no reshaping)
    for pre, key in (('', 'A'), ('r1_', 'R1'), ('r2_', 'R2')):
        dims = MESH_OVR[key]['dims']
        assert arrays[f'{pre}mesh_dims'].tolist() == list(dims)
        assert man['meshes'][key]['n_bins'] == int(np.prod(dims))
    inv = arrays['inverse_velocity_mean']
    for ix, iy, iz in itertools.product(range(3), range(2), range(2)):
        d = flat_d(ix, iy, iz, (3, 2, 2))
        assert inv[d] == index_payload(spec['tallies']['inv'], 0, {'d': d})
    assert arrays['mesh_lower_left'].tolist() == [-90.0, -90.0, -40.0]
    assert arrays['r1_mesh_upper_right'].tolist() == [26.0, 26.0, 20.0]
    # manifest: completion marker with the checks and provenance
    assert man_path == tmp_path / 'exp' / 'manifest.json'
    assert set(man['statepoint_mapping_check']['max_abs_diff']) == {
        f'{k}_{s}' for k, *_ in EXPORTED for s in ('mean', 'std')}
    assert all(v == 0 for v in man['statepoint_mapping_check']['max_abs_diff'].values())
    assert man['round_trip']['npz_max_abs_diff'] == 0
    assert man['statepoint_sha256'] == tfm_b._sha256(kit.sp_path)
    assert man['budget'] == {'n_particles': 1000, 'n_batches': 20, 'n_inactive': 5,
                             'n_realizations': N_REAL, 'seed': SEED}
    assert man['ifp_n_generation'] == 10
    assert man['statepoint_metadata']['k_combined'] == list(KEFF)
    assert float(arrays['k_combined_mean']) == KEFF[0]
    assert man['quick_values']['n_active_bins_A'] == nA
    assert not (tmp_path / 'exp' / tfm_b.H5).exists()


def test_export_source_bank_coverage_per_mesh(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch=monkeypatch)
    _export(kit, tmp_path / 'exp')
    cov = json.loads((tmp_path / 'exp' / 'manifest.json').read_text())[
        'statepoint_source_bank_coverage']
    assert cov['n_sites'] == len(BANK_R) and cov['delayed_sites'] == 2
    for key, m in kit.spec['meshes'].items():
        ll, ur = np.array(m['lower_left']), np.array(m['upper_right'])
        out = [not all(ll[a] <= r[a] < ur[a] for a in range(3)) for r in BANK_R]
        assert cov[f'outside_{key}'] == sum(out), key
        assert cov[f'outside_weight_fraction_{key}'] == pytest.approx(
            BANK_W[out].sum() / BANK_W.sum(), rel=1e-14)
    # A: x = 95 is outside; R1/R2: x = 30, x = 95, z = 20 (upper bound open), and the
    # (-89, 89, -39) site are outside, (-26, -26, -40) is inside (lower bound closed)
    assert cov['outside_A'] == 1 and cov['outside_R1'] == 4


def test_export_moment_units_on_physical_payload(tmp_path, monkeypatch):
    """Exponential kernels M_n = A n! T^n: M1/M0 is the mean time in seconds,
    M2/M0 = 2 T^2 [s^2], R = 1 per element; units recorded in the manifest."""
    kit = make_kit(tmp_path, payload=physical_payload, monkeypatch=monkeypatch)
    _export(kit, tmp_path / 'exp')
    arrays, man = tfm_b.load_export(tmp_path / 'exp')
    m, mp = arrays['nu_fission_mom_mean'], arrays['prompt_nu_fission_mom_mean']
    n = m.shape[1]
    a = np.array([[_a_t(d, b)[0] for b in range(n)] for d in range(n)])
    t = np.array([[_a_t(d, b)[1] for b in range(n)] for d in range(n)])
    np.testing.assert_allclose(m[0], a, rtol=1e-14)
    np.testing.assert_allclose(m[1] / m[0], t, rtol=1e-13)              # seconds
    np.testing.assert_allclose(m[2] / m[0], 2 * t ** 2, rtol=1e-13)     # seconds^2
    np.testing.assert_allclose(mp[1] / mp[0], 0.9 * t, rtol=1e-13)
    np.testing.assert_allclose(tfm_b.elementwise_r(m[0], m[1], m[2]), 1.0, rtol=1e-12)
    np.testing.assert_allclose(arrays['birth_fraction'], a.sum(1) / a.sum(), rtol=1e-14)
    assert 1e-6 < float(np.max(m[1] / m[0])) < 1e-3      # tau in s, not shakes or us
    assert 's^n' in man['units']['M_n'] and 'n = 0, 1, 2' in man['units']['M_n']
    assert 's^n' in man['score_semantics']['LifetimeMoment']
    assert man['orientation']['moment_matrices'].startswith('(moment n = 0..2, dest, born)')
    assert man['orientation']['delayed_moment'].startswith('(moment, dest, born, family')
    assert 'M[d, b] = s_b G[d, b]' in man['normalization_basis']


def test_statepoint_mapping_check_detects_transposed_arrays(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch=monkeypatch)
    spec = kit.spec
    _, raw, _, _ = tfm_b.read_statepoint(kit.sp_path, spec)
    arrays = tfm_b.build_arrays(raw, spec)
    good = tfm_b.statepoint_mapping_check(arrays, raw, spec)
    assert good and all(v == 0 for v in good.values())
    bad = dict(arrays)
    bad['nu_fission_mom_mean'] = np.swapaxes(arrays['nu_fission_mom_mean'], 1, 2).copy()
    res = tfm_b.statepoint_mapping_check(bad, raw, spec)
    assert res['nu_fission_mom_mean'] > 0
    assert all(v == 0 for k, v in res.items() if k != 'nu_fission_mom_mean')


def test_explicit_flat_index_is_first_filter_slowest():
    sizes = {'b': 3, 'd': 4, 'f': 6, 'm': 3}
    idx = tfm_b.flat_index(('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f'), sizes)
    for m, d, b, f in itertools.product(range(3), range(4), range(3), range(6)):
        assert idx[m, d, b, f] == ((b * 4 + d) * 6 + f) * 3 + m
    flat = np.arange(3 * 4 * 6 * 3, dtype=float)
    arr = tfm_b.flat_to_array(flat, ('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f'), sizes)
    assert arr[2, 1, 0, 5] == ((0 * 4 + 1) * 6 + 5) * 3 + 2
    with pytest.raises(ValueError):
        tfm_b.flat_to_array(flat[:-1], ('b', 'd', 'f', 'm'), ('m', 'd', 'b', 'f'), sizes)


def test_tally_memory_counts_per_documented_filters():
    spec = {'meshes': {'A': {'n_bins': 12}},
            'tallies': {'x': {'filters': [{'type': 'MeshBorn', 'mesh': 'A'},
                                          {'type': 'Mesh', 'mesh': 'A'},
                                          {'type': 'DelayedGroup'},
                                          {'type': 'LifetimeMoment'}],
                              'scores': ['delayed-nu-fission']},
                        'g': {'filters': [], 'scores': ['a', 'b', 'c']}}}
    lay = tfm_b.tally_layout(spec)
    assert lay['per_tally']['x']['n_results'] == 12 * 12 * 6 * 3
    assert lay['per_tally']['g']['n_results'] == 3
    assert lay['bytes'] == (12 * 12 * 6 * 3 + 3) * 24


@pytest.mark.parametrize('what', ['estimator', 'filter_order', 'mesh', 'moment_order'])
def test_export_rejects_statepoint_tally_differing_from_spec(tmp_path, monkeypatch, what):
    def tweak(name, tally):
        if name != 'nu_mom':
            return
        if what == 'estimator':
            tally.estimator = 'tracklength'        # moment tallies must be collision
        elif what == 'filter_order':
            tally.filters = [tally.filters[1], tally.filters[0], tally.filters[2]]
        elif what == 'mesh':
            mesh = RegularMesh({'id': 1, 'dims': [2, 3, 2], 'lower_left': [-90, -90, -40],
                                'upper_right': [90, 90, 40]})
            tally.filters[0].mesh = mesh
        else:
            tally.filters[2].order = 3
            tally.filters[2].num_bins = 4
    kit = make_kit(tmp_path, tweak=tweak, monkeypatch=monkeypatch)
    with pytest.raises(ValueError):
        _export(kit, tmp_path / 'exp')
    assert not (tmp_path / 'exp' / 'manifest.json').exists()


def test_export_is_append_only(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch=monkeypatch)
    out = tmp_path / 'exp'
    _export(kit, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError, match='append-only'):
        _export(kit, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    partial = tmp_path / 'partial'
    partial.mkdir()
    (partial / tfm_b.NPZ).write_bytes(b'stale')
    with pytest.raises(FileExistsError):
        _export(kit, partial)
    assert (partial / tfm_b.NPZ).read_bytes() == b'stale'
    assert not (partial / 'manifest.json').exists()


def test_export_refuses_statepoint_not_recorded_by_the_run(tmp_path, monkeypatch):
    kit = make_kit(tmp_path, monkeypatch=monkeypatch)
    kit.sp_path.write_bytes(b'a different statepoint')
    with pytest.raises(ValueError, match='not a statepoint recorded'):
        _export(kit, tmp_path / 'exp')


# ------------------------------------------------------- fission matrix math

# 2x2 G with closed-form Perron pair: k = (a+d)/2 + sqrt(((a-d)/2)^2 + bc) = 0.9,
# right ~ (b, k-a) = (0.3, 0.1) -> (3/4, 1/4), left ~ (c, k-a) = (0.2, 0.1) -> (2/3, 1/3)
G2 = np.array([[0.8, 0.3], [0.2, 0.3]])
K2, PHI2, PSI2 = 0.9, np.array([0.75, 0.25]), np.array([2 / 3, 1 / 3])
M0_2 = G2 * PHI2[None, :]                     # [[0.6, 0.075], [0.15, 0.075]]
T2 = np.array([[1e-5, 4e-5], [2e-5, 2e-5]])
M1_2 = M0_2 * T2                              # rowsums (9e-6, 4.5e-6)
BFRAC2 = np.array([[0.01, 0.02], [0.005, 0.01]])
LAMBDA2 = 7.5e-6 / (0.9 * 0.525)              # = 1/63000 s, by hand
BETA2 = 0.0055 / 0.525                        # psi.rowsum(D) / psi.rowsum(M0) = 11/1050


def test_birth_fraction_and_fission_matrix_from_stationary_tally():
    assert M0_2.sum() == pytest.approx(K2, rel=1e-15)
    s = tfm_b.birth_fraction(M0_2)
    np.testing.assert_allclose(s, PHI2, rtol=1e-15)
    act = tfm_b.active_bins(M0_2)
    assert act.tolist() == [True, True]
    g = tfm_b.fission_matrix(M0_2, s, act)
    np.testing.assert_allclose(g, G2, rtol=1e-14)
    k, right, left = tfm_b.perron_pair(g)
    assert k == pytest.approx(K2, rel=1e-13) and k == pytest.approx(M0_2.sum(), rel=1e-13)
    np.testing.assert_allclose(right, PHI2, rtol=1e-12)
    np.testing.assert_allclose(left, PSI2, rtol=1e-12)
    # the dominant eigenvalue of the raw (joint) tally M is NOT k
    assert abs(tfm_b.perron_value(M0_2) - K2) > 0.1


def test_fission_matrix_restricts_to_active_bins():
    m0 = np.zeros((3, 3))
    m0[np.ix_([0, 2], [0, 2])] = M0_2
    m0[1, 1] = 0.0
    act = tfm_b.active_bins(m0)
    assert act.tolist() == [True, False, True]
    s = tfm_b.birth_fraction(m0)
    np.testing.assert_allclose(tfm_b.fission_matrix(m0, s, act), G2, rtol=1e-14)
    assert tfm_b.dropped_mass_fraction(m0, act) == 0.0
    m0[0, 1] = 0.1                 # production in bin 0 from births in bin 1 (row 1 empty)
    act = tfm_b.active_bins(m0)
    assert act.tolist() == [True, False, True]
    assert tfm_b.dropped_mass_fraction(m0, act) == pytest.approx(0.1 / m0.sum(), rel=1e-14)


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_stationary_random_system_has_k_equal_sum_m0(seed):
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.0, 1.0, (5, 5))
    w, v = np.linalg.eig(g)
    i = int(np.argmax(w.real))
    k = w[i].real
    phi = np.abs(v[:, i].real)
    phi /= phi.sum()
    m0 = g * phi[None, :]
    s = tfm_b.birth_fraction(m0)
    np.testing.assert_allclose(s, phi, rtol=1e-10)
    assert m0.sum() == pytest.approx(k, rel=1e-12)
    g_back = tfm_b.fission_matrix(m0, s, tfm_b.active_bins(m0))
    assert tfm_b.perron_value(g_back) == pytest.approx(m0.sum(), rel=1e-10)


def _arpack_size_matrix(n=450):
    """Fixed non-negative, non-symmetric fission-matrix-like kernel above the
    dense/ARPACK switch (n > 400): exp(-|i - j|/40) with a column modulation;
    dominance ratio ~0.86, so ARPACK iterates."""
    i = np.arange(n)
    return np.exp(-np.abs(i[:, None] - i[None, :]) / 40.0) * (1 + 0.3 * np.sin(i)[None, :] ** 2)


def _dense_perron(a):
    """Reference Perron pair by numpy dense eig (unit-sum vectors)."""
    out = []
    for m in (a, a.T):
        w, v = np.linalg.eig(m)
        i = int(np.argmax(w.real))
        x = np.abs(v[:, i].real)
        out.append((w[i].real, x / x.sum()))
    (k, right), (k_left, left) = out
    assert k == pytest.approx(k_left, rel=1e-12)
    return k, right, left


def test_perron_pair_arpack_path_is_bitwise_reproducible(monkeypatch):
    """REV-5d4d277 repair: above n = 400 perron_pair/perron_value use ARPACK
    started from a deterministic vector (never ARPACK's random default), so
    repeated analyses of one matrix are bitwise equal; the result is the
    dense Perron pair."""
    import scipy.linalg
    import scipy.sparse.linalg
    a = _arpack_size_matrix()
    calls = []
    eigs = scipy.sparse.linalg.eigs

    def spy(*args, **kw):
        calls.append(kw.get('v0'))
        return eigs(*args, **kw)

    def no_dense(*args, **kw):
        raise AssertionError('dense fallback taken instead of ARPACK')

    monkeypatch.setattr(scipy.sparse.linalg, 'eigs', spy)
    monkeypatch.setattr(scipy.linalg, 'eig', no_dense)
    monkeypatch.setattr(scipy.linalg, 'eigvals', no_dense)
    runs = [tfm_b.perron_pair(a) for _ in range(3)]
    values = [tfm_b.perron_value(a) for _ in range(2)]
    assert len(calls) == 2 * 3 + 2               # right + left per pair, right per value
    assert all(v0 is not None for v0 in calls)   # never ARPACK's random start
    k0, r0, l0 = runs[0]
    for k, r, l in runs[1:]:
        assert k == k0
        np.testing.assert_array_equal(r, r0)
        np.testing.assert_array_equal(l, l0)
    assert values == [k0, k0]
    k, right, left = _dense_perron(a)
    assert k0 == pytest.approx(k, rel=1e-12)
    np.testing.assert_allclose(r0, right, rtol=0, atol=1e-11 * right.max())
    np.testing.assert_allclose(l0, left, rtol=0, atol=1e-11 * left.max())
    assert r0.sum() == pytest.approx(1.0, rel=1e-14) and l0.sum() == pytest.approx(1.0, rel=1e-14)


def test_lambda_tfm_two_bin_by_hand_and_one_bin_reduction():
    lam = tfm_b.lambda_tfm(PSI2, M1_2.sum(1), M0_2.sum(1), K2)
    assert lam == pytest.approx(1 / 63000, rel=1e-13)
    assert lam == pytest.approx(LAMBDA2, rel=1e-13)
    # psi normalization cancels
    assert tfm_b.lambda_tfm(5 * PSI2, M1_2.sum(1), M0_2.sum(1), K2) == pytest.approx(lam)
    # importance matters: the unweighted (forward) value is 1.35e-5/0.81 = 1/60000 s
    assert tfm_b.lambda_forward(M1_2, M0_2, K2) == pytest.approx(1 / 60000, rel=1e-13)
    # one bin: M0 = k, M1 = k T -> Lambda = T/k
    k, t = 1.013, 4.7e-5
    assert tfm_b.lambda_tfm(np.array([1.0]), np.array([k * t]), np.array([k]), k) == \
        pytest.approx(t / k, rel=1e-14)


def test_ifp_kinetics_definitions():
    r = tfm_b.ifp_kinetics(3.0e-5, 4.0e-3, 0.5, 1.2)
    assert r['lambda_s'] == pytest.approx(3.0e-5 / (0.5 * 1.2), rel=1e-15)   # 5e-5 s
    assert r['beta'] == pytest.approx(8.0e-3, rel=1e-15)
    with pytest.raises(ValueError):
        tfm_b.ifp_kinetics(1.0, 1.0, 0.0, 1.0)


def _two_bin_arrays():
    d_sum = M0_2 * BFRAC2
    mp0 = M0_2 - d_sum
    tot = np.stack([M0_2, M1_2, 2 * M0_2 * T2 ** 2])
    pr = np.stack([mp0, mp0 * T2, 2 * mp0 * T2 ** 2])
    dmom = np.zeros((3, 2, 2, NF))
    dmom[0] = d_sum[:, :, None] * FAM[None, None, :]
    return {'nu_fission_mom_mean': tot, 'nu_fission_mom_std': 0.01 * tot,
            'prompt_nu_fission_mom_mean': pr, 'prompt_nu_fission_mom_std': 0.01 * pr,
            'delayed_nu_fission_mom_mean': dmom,
            'mesh_dims': np.array([2, 1, 1]), 'mesh_lower_left': np.zeros(3),
            'mesh_upper_right': np.ones(3)}


def _rho_dom(a):
    return float(np.max(np.linalg.eigvals(a).real))


def test_mesh_quantities_two_bin_lambda_beta_alpha():
    arrays = _two_bin_arrays()
    ifp = {'lambda_s': 1.6e-5, 'beta': 0.011}
    q = tfm_b.mesh_quantities(arrays, 'A', 0.9, ifp)
    assert q['k_TFM'] == pytest.approx(K2, rel=1e-13)
    assert q['n_active'] == 2 and q['dropped_column_mass_fraction'] == 0.0
    assert q['lambda_TFM_s'] == pytest.approx(LAMBDA2, rel=1e-12)
    assert q['lambda_fwd_s'] == pytest.approx(1 / 60000, rel=1e-12)
    assert q['lambda_TFM_over_IFP'] == pytest.approx(LAMBDA2 / 1.6e-5, rel=1e-12)
    # type-blind beta: psi.rowsum(D)/psi.rowsum(M0), by hand 0.0055/0.525
    assert q['beta_TFM_typeblind'] == pytest.approx(BETA2, rel=1e-12)
    assert q['beta_TFM_unweighted'] == pytest.approx(0.01, rel=1e-12)
    np.testing.assert_allclose(q['beta_TFM_by_family'], BETA2 * FAM, rtol=1e-12)
    np.testing.assert_allclose(q['beta_TFM_family_fractions'], FAM, rtol=1e-12)
    assert q['beta_TFM_over_IFP'] == pytest.approx(BETA2 / 0.011, rel=1e-12)
    # prompt alpha: rho_dom(G0p ./ (1 + alpha T)) = 1, checked with numpy eigvals
    a = q['alpha_TFM_per_s']
    g0p = (M0_2 - M0_2 * BFRAC2) / PHI2[None, :]
    assert a < 0 and _rho_dom(g0p / (1 + a * T2)) == pytest.approx(1.0, abs=1e-10)
    rho = 1 - 1 / K2
    assert q['alpha_PK_TFM_params_per_s'] == pytest.approx((rho - BETA2) / LAMBDA2, rel=1e-12)
    assert q['R_total']['R_global'] == pytest.approx(
        M0_2.sum() * (2 * M0_2 * T2 ** 2).sum() / (2 * M1_2.sum() ** 2), rel=1e-12)
    np.testing.assert_allclose(q['_R_elem']['total'], 1.0, rtol=1e-12)


def test_r_statistic_exponential_and_two_exponential_mixture():
    # pure exponential: M_n = A n! T^n -> R = 1
    a, t = np.array([0.3, 0.7]), np.array([2e-5, 9e-5])
    m0, m1, m2 = a, a * t, 2 * a * t ** 2
    np.testing.assert_allclose(tfm_b.elementwise_r(m0, m1, m2), 1.0, rtol=1e-14)
    # one element holding a two-exponential mixture w = (1/2, 1/2), T = (1, 3) us:
    # R = (w1 + w2)(w1 T1^2 + w2 T2^2)/(w1 T1 + w2 T2)^2 = 1 * 5 / 4
    w, tt = np.array([0.5, 0.5]), np.array([1e-6, 3e-6])
    M0, M1, M2 = w.sum(), (w * tt).sum(), 2 * (w * tt ** 2).sum()
    assert float(tfm_b.elementwise_r(np.array([M0]), np.array([M1]), np.array([M2]))[0]) == \
        pytest.approx(1.25, rel=1e-13)
    st = tfm_b.r_statistics(np.array([M0]), np.array([M1]), np.array([M2]),
                            np.array([0.0]), np.array([0.0]), np.array([0.0]))
    assert st['R_global'] == pytest.approx(1.25, rel=1e-13) and st['R_global'] > 1
    # global R over two exponential elements is the mixture value (> 1)
    st2 = tfm_b.r_statistics(m0, m1, m2, 0.01 * m0, 0.01 * m1, 0.01 * m2)
    want = m0.sum() * m2.sum() / (2 * m1.sum() ** 2)
    assert st2['R_global'] == pytest.approx(want, rel=1e-13) and want > 1
    # relative error: sqrt(r0^2 + r2^2 + 4 r1^2) with summed bin variances
    r0 = math.sqrt(np.sum((0.01 * m0) ** 2)) / m0.sum()
    r1 = math.sqrt(np.sum((0.01 * m1) ** 2)) / m1.sum()
    r2 = math.sqrt(np.sum((0.01 * m2) ** 2)) / m2.sum()
    assert st2['R_global_rel_error_upper'] == pytest.approx(
        math.sqrt(r0 ** 2 + r2 ** 2 + 4 * r1 ** 2), rel=1e-12)


# ------------------------------------------------------------ prompt alpha

@pytest.mark.parametrize('kp', [0.95, 0.9934, 1.003, 1.03])
def test_prompt_alpha_one_bin_is_kp_minus_1_over_t(kp):
    t = 5.4e-5
    r = tfm_b.prompt_alpha(np.array([[kp]]), np.array([[t]]))
    assert r['alpha_per_s'] == pytest.approx((kp - 1) / t, rel=1e-10)
    assert r['alpha_linearized_per_s'] == pytest.approx((kp - 1) / t, rel=1e-12)
    assert r['k_prompt'] == pytest.approx(kp, rel=1e-14)
    assert r['pole_per_s'] == pytest.approx(-1 / t, rel=1e-14)


def test_prompt_alpha_one_bin_equals_pk_identity():
    """alpha = (k_p - 1)/T = (rho - beta)/Lambda with k_p = k(1-beta),
    rho = 1 - 1/k, Lambda = T/k."""
    k, beta, t = 0.9947, 0.0068, 5.4e-5
    r = tfm_b.prompt_alpha(np.array([[k * (1 - beta)]]), np.array([[t]]))
    want = (k * (1 - beta) - 1) / t
    assert tfm_b.alpha_pk(1 - 1 / k, beta, t / k) == pytest.approx(want, rel=1e-12)
    assert r['alpha_per_s'] == pytest.approx(want, rel=1e-10)


def test_prompt_alpha_pole_limitation_is_reported_not_raised():
    """A slow element (T = 10 ms, pole -100 /s) with negligible production
    bounds the elementwise-exponential root above -100 /s while the bulk mode
    is near (k_p - 1)/T_bulk ~ -1000 /s: no root in the bracket."""
    g = np.array([[0.99, 1e-6], [1e-6, 1e-9]])
    t = np.array([[1e-5, 1e-5], [1e-5, 1e-2]])
    r = tfm_b.prompt_alpha(g, t)
    assert r['alpha_per_s'] is None
    assert 'no root' in r['reason']
    assert r['pole_per_s'] == pytest.approx(-100.0, rel=1e-14)
    assert r['T_max_s'] == pytest.approx(1e-2)
    assert r['slowest_element']['dest_active_index'] == 1
    assert r['slowest_element']['born_active_index'] == 1
    assert r['slowest_element']['G_share'] < 1e-8
    assert r['alpha_linearized_per_s'] == pytest.approx(-1000.0, rel=2e-3)
    assert r['bracket'][0] == pytest.approx(-99.0, rel=1e-14)
    # without the slow element the bulk root is found
    r2 = tfm_b.prompt_alpha(g, t, nz=np.array([[True, True], [True, False]]))
    assert r2['alpha_per_s'] == pytest.approx(-1000.0, rel=2e-3)


# --------------------------------------------------------- inhour and PK

BETA_I = 0.0068 * FAM


def _prod(roots):
    return np.polynomial.Polynomial.fromroots(roots) if len(roots) else \
        np.polynomial.Polynomial([1.0])


def _dominant_real_root(poly):
    r = poly.roots()
    real = r[np.abs(r.imag) < 1e-9 * np.maximum(1.0, np.abs(r.real))].real
    return float(real.max())


def _pk_poly(rho, lam_gen, beta_i, lam):
    """(Lambda s - rho) prod(s + l_j) + sum_i beta_i s prod_{j!=i}(s + l_j)."""
    P = np.polynomial.Polynomial
    out = P([-rho, lam_gen]) * _prod(-lam)
    for i in range(len(lam)):
        out = out + beta_i[i] * P([0, 1]) * _prod(-np.delete(lam, i))
    return out


def _one_bin_poly(rho, t, beta_i, lam):
    """[s T (1-beta) - rho (1 + sT)] prod(s + l_j) + (1 + sT) sum_i beta_i s prod_{j!=i}."""
    P = np.polynomial.Polynomial
    b = beta_i.sum()
    out = P([-rho, t * (1 - b) - rho * t]) * _prod(-lam)
    for i in range(len(lam)):
        out = out + beta_i[i] * P([1, t]) * P([0, 1]) * _prod(-np.delete(lam, i))
    return out


@pytest.mark.parametrize('dollars', [-1.0, -0.5, 0.1, 0.5, 0.8, 1.2, 2.0, 3.0])
def test_inhour_pk_root_is_dominant_root_of_its_polynomial(dollars):
    lam_gen, rho = 5.1e-5, dollars * BETA_I.sum()
    s = tfm_b.inhour_pk(rho, lam_gen, BETA_I, LAM)
    resid = s * lam_gen + float(np.sum(BETA_I * s / (s + LAM))) - rho
    assert abs(resid) < 1e-10 * abs(rho)
    assert s == pytest.approx(_dominant_real_root(_pk_poly(rho, lam_gen, BETA_I, LAM)),
                              rel=1e-6)
    if dollars < 0:
        assert -LAM.min() < s < 0
    elif dollars > 1:                          # prompt supercritical: ~ (rho - beta)/Lambda
        assert s > 0.5 * (rho - BETA_I.sum()) / lam_gen
    else:
        assert 0 < s < (rho - 0) / lam_gen


@pytest.mark.parametrize('dollars', [-1.0, -0.5, 0.1, 0.5, 1.2, 2.0, 3.0])
def test_one_bin_tfm_inhour_identity_and_matrix_form(dollars):
    """One bin: rho = sT(1-beta)/(1+sT) + sum beta_i s/(s+lambda_i); the matrix
    model on a 1x1 operator has the same root for any k."""
    t, rho = 5.4e-5, dollars * BETA_I.sum()
    s = tfm_b.inhour_one_bin(rho, t, BETA_I, LAM)
    resid = s * t * (1 - BETA_I.sum()) / (1 + s * t) + float(np.sum(BETA_I * s / (s + LAM))) \
        - rho
    assert abs(resid) < 1e-10 * abs(rho)
    assert s == pytest.approx(_dominant_real_root(_one_bin_poly(rho, t, BETA_I, LAM)),
                              rel=1e-6)
    for k in (0.9947, 1.0, 1.02):
        op = tfm_b.one_bin_operator(k, t, BETA_I, LAM)
        assert op['k_kin'] == pytest.approx(k, rel=1e-14)
        assert tfm_b.inhour_tfm(op, rho) == pytest.approx(s, rel=1e-9)


def test_pk_and_one_bin_tfm_differ_by_the_model_form_term():
    """At equal s: rho_PK(s) - rho_TFM1(s) = s T/k - (1-beta) s T/(1+sT) with
    Lambda = T/k; in the prompt-supercritical regime the two roots differ."""
    k, t, beta = 0.9947, 5.4e-5, BETA_I.sum()
    for dollars in (0.5, 2.0):
        rho = dollars * beta
        s = tfm_b.inhour_one_bin(rho, t, BETA_I, LAM)
        rho_pk = s * t / k + float(np.sum(BETA_I * s / (s + LAM)))
        term = s * t / k - (1 - beta) * s * t / (1 + s * t)
        assert rho_pk - rho == pytest.approx(term, rel=1e-9, abs=1e-15)
    s_pk = tfm_b.inhour_pk(2 * beta, t / k, BETA_I, LAM)
    s_t1 = tfm_b.inhour_one_bin(2 * beta, t, BETA_I, LAM)
    assert abs(s_pk / s_t1 - 1) > 1e-3        # prompt-supercritical model-form gap


def test_kinetics_matrix_definition():
    rng = np.random.default_rng(5)
    g0p = rng.uniform(0.05, 0.4, (3, 3))
    tp = rng.uniform(2e-5, 2e-4, (3, 3))
    gd = rng.uniform(0.001, 0.003, (NF, 3, 3))
    op = tfm_b.kinetics_operator(g0p, tp, gd, LAM)
    assert op['k_kin'] == pytest.approx(_rho_dom(g0p + gd.sum(0)), rel=1e-12)
    s, rho = 37.0, 0.004
    want = g0p / (1 + s * tp) + sum(gd[i] * LAM[i] / (LAM[i] + s) for i in range(NF))
    want /= op['k_kin'] * (1 - rho)
    np.testing.assert_allclose(tfm_b.kinetics_matrix(op, s, rho), want, rtol=1e-13)
    root = tfm_b.inhour_tfm(op, rho)
    assert _rho_dom(tfm_b.kinetics_matrix(op, root, rho)) == pytest.approx(1.0, abs=1e-10)


def _one_group(beta, lam1):
    """Families 2..6 carry no delayed fraction (their lambda > lam1)."""
    beta_i = np.zeros(NF)
    beta_i[0] = beta
    lam = np.array([lam1, 0.5, 1.0, 2.0, 3.0, 4.0])
    return beta_i, lam


@pytest.mark.parametrize('rho', [-0.004, 0.002, 0.009])
def test_pk_time_domain_vs_one_group_closed_form(rho):
    """n(t) = A1 e^{s1 t} + A2 e^{s2 t}, s1,2 roots of
    Lambda s^2 + (Lambda lam + beta - rho) s - rho lam = 0, n(0) = 1,
    n'(0) = rho/Lambda; births/births(0) = Lambda n' + (1 - rho) n."""
    beta, lam1, lam_gen = 0.0065, 0.08, 5e-5
    beta_i, lam = _one_group(beta, lam1)
    s1, s2 = np.roots([lam_gen, lam_gen * lam1 + beta - rho, -rho * lam1]).real
    a1 = (rho / lam_gen - s2) / (s1 - s2)
    a2 = 1 - a1
    t = np.array([0.0, 1e-4, 1e-3, 0.01, 0.1, 1.0])
    n = a1 * np.exp(s1 * t) + a2 * np.exp(s2 * t)
    dn = a1 * s1 * np.exp(s1 * t) + a2 * s2 * np.exp(s2 * t)
    r = tfm_b.pk_time(rho, lam_gen, beta_i, lam, t)
    np.testing.assert_allclose(r['n'], n, rtol=1e-8)
    np.testing.assert_allclose(r['births'], lam_gen * dn + (1 - rho) * n, rtol=1e-8)
    # the asymptotic period is the dominant inhour root
    assert tfm_b.inhour_pk(rho, lam_gen, beta_i, lam) == pytest.approx(max(s1, s2), rel=1e-9)


@pytest.mark.parametrize('rho', [-0.003, 0.0035, 0.012])
def test_one_bin_tfm_time_domain_vs_eigen_decomposition(rho):
    """y' = (g_p x - y)/T, C' = g_d x - lam C, x = (y + lam C)/(k (1 - rho)),
    from the critical steady state (x0 = 1, y0 = g_p, C0 = g_d/lam); the
    dominant eigenvalue is the one-bin inhour root."""
    k, t, beta, lam1 = 0.9947, 5.4e-5, 0.0065, 0.08
    beta_i, lam = _one_group(beta, lam1)
    gp, gd = k * (1 - beta), k * beta
    kap = k * (1 - rho)
    a = np.array([[(gp / kap - 1) / t, gp * lam1 / (kap * t)],
                  [gd / kap, gd * lam1 / kap - lam1]])
    w, v = np.linalg.eig(a)
    z0 = np.array([gp, gd / lam1])
    c = np.linalg.solve(v, z0)
    tout = np.array([0.0, 2e-4, 2e-3, 0.01, 0.03])
    z = np.array([(v * np.exp(w * tt)) @ c for tt in tout]).real
    p = (z[:, 0] + lam1 * z[:, 1]) / kap
    op = tfm_b.one_bin_operator(k, t, beta_i, lam)
    ex = tfm_b.exact_tfm(op, rho, tout)
    np.testing.assert_allclose(ex['P'], p, rtol=1e-9)
    np.testing.assert_allclose(ex['Y'], z[:, 0] / gp, rtol=1e-9)
    assert ex['P'][0] == pytest.approx(1 / (1 - rho), rel=1e-12)   # prompt jump of births
    # the integrator is second order (exponential differencing, x linear per step)
    errs = []
    for h0, gr, hm in ((1e-8, 1.01, 1e-5), (5e-9, 1.005, 5e-6)):
        it = tfm_b.integrate_tfm(op, rho, tout, h0=h0, growth=gr, h_max=hm)
        errs.append(float(np.max(np.abs(it['P'] / p - 1))))
    assert errs[0] < 1e-4 and errs[1] < errs[0] / 3.2, errs
    assert float(np.max(w.real)) == pytest.approx(tfm_b.inhour_one_bin(rho, t, beta_i, lam),
                                                  rel=1e-8)
    assert float(np.max(w.real)) == pytest.approx(tfm_b.inhour_tfm(op, rho), rel=1e-8)


@pytest.mark.parametrize('dollars', [-0.5, -1.0, -3.0])
def test_negative_rho_inhour_with_zero_beta_in_the_slowest_family(dollars):
    """REV-5d4d277 repair: family 1 has the smallest lambda but beta_1 = 0, so
    it has no pole; the negative-rho root lies in (-lambda_min over beta_i > 0,
    0), here below -lambda_1 (outside a (-min lambda, 0) bracket). Each root
    equals the dominant real root of its closed-form inhour polynomial over
    the families with beta_i > 0."""
    beta_i = BETA_I.copy()
    beta_i[0] = 0.0
    lam = LAM                                    # LAM[0] is the smallest lambda
    assert lam[0] == lam.min()
    pos = beta_i > 0
    rho = dollars * beta_i.sum()
    lam_gen, t, k = 5.1e-5, 5.4e-5, 0.9947
    want_pk = _dominant_real_root(_pk_poly(rho, lam_gen, beta_i[pos], lam[pos]))
    want_t1 = _dominant_real_root(_one_bin_poly(rho, t, beta_i[pos], lam[pos]))
    for want in (want_pk, want_t1):
        assert -lam[pos].min() < want < -lam[0]
    s_pk = tfm_b.inhour_pk(rho, lam_gen, beta_i, lam)
    assert s_pk == pytest.approx(want_pk, rel=1e-9)
    assert abs(s_pk * lam_gen + float(np.sum(beta_i * s_pk / (s_pk + lam))) - rho) \
        < 1e-10 * abs(rho)
    s_t1 = tfm_b.inhour_one_bin(rho, t, beta_i, lam)
    assert s_t1 == pytest.approx(want_t1, rel=1e-9)
    op = tfm_b.one_bin_operator(k, t, beta_i, lam)
    assert tfm_b.inhour_tfm(op, rho) == pytest.approx(want_t1, rel=1e-9)


# ------------------------------------------------------- fixed-source math

def _f_by_hand(counts, edges, w):
    tot = sum(counts)
    acc = 0j
    for a, lo, hi in zip(counts, edges[:-1], edges[1:]):
        acc += a * (cmath.exp(-1j * w * lo) - cmath.exp(-1j * w * hi)) / (1j * w * (hi - lo))
    return acc / tot


def test_binned_transfer_function_formula_and_sign_convention():
    counts, edges = [3.0, 1.0, 0.5], [0.0, 1e-5, 1e-4, 1e-3]
    om = np.array([0.1, 10.0, 1e3, 1e4, 1e5])
    f = tfm_b.binned_transfer_function(counts, edges, om)
    for w, fw in zip(om, f):
        assert fw == pytest.approx(_f_by_hand(counts, edges, w), rel=1e-12)
    assert np.all(f.imag < 0)                  # exp(+i w t): a delay gives negative phase
    assert abs(tfm_b.binned_transfer_function(counts, edges, np.array([1e-9]))[0] - 1) < 1e-9
    # a narrow bin at t0 is a pure delay exp(-i w t0): phase -w t0
    t0 = 1e-3
    fn = tfm_b.binned_transfer_function([1.0], [t0 * (1 - 1e-7), t0 * (1 + 1e-7)],
                                        np.array([1000.0]))[0]
    assert cmath.phase(fn) == pytest.approx(-1.0, rel=1e-9)


def test_binned_exponential_distribution_vs_single_pole():
    tt = 3e-5
    edges = np.concatenate([[0.0], np.logspace(-10, -2, 8 * 300 + 1)])
    a = np.exp(-edges[:-1] / tt) - np.exp(-edges[1:] / tt)
    om = np.logspace(-1, 4, 41)
    f = tfm_b.binned_transfer_function(a, edges, om)
    want = 1 / (1 + 1j * om * tt)
    assert float(np.max(np.abs(f - want) / np.abs(want))) < 1e-3
    np.testing.assert_allclose(tfm_b.exponential_kernel(om, 2.0, 2.0 * tt), want, rtol=1e-14)
    err = tfm_b.kernel_errors(om, f, want)
    assert err['max_complex_rel_error'] == pytest.approx(
        float(np.max(np.abs(want - f) / np.abs(f))), rel=1e-12)
    assert err['omega_max_grid'] == om[-1]


def test_gamma_kernel_moment_matching():
    """Gamma(shape kappa, scale theta): M1/M0 = kappa theta,
    M2/M0 = kappa (kappa + 1) theta^2 -> the kernel (1 + i w theta)^-kappa."""
    kappa, theta, a0 = 2.5, 1.2e-5, 0.37
    m0, m1, m2 = a0, a0 * kappa * theta, a0 * kappa * (kappa + 1) * theta ** 2
    om = np.logspace(-1, 4, 21)
    np.testing.assert_allclose(tfm_b.gamma_kernel(om, m0, m1, m2),
                               (1 + 1j * om * theta) ** (-kappa), rtol=1e-12)
    # kappa = 1 is the exponential kernel
    np.testing.assert_allclose(tfm_b.gamma_kernel(om, 1.0, 2e-5, 2 * (2e-5) ** 2),
                               1 / (1 + 1j * om * 2e-5), rtol=1e-12)
    # binned gamma histogram vs the matched kernel (independent numerics)
    from scipy.stats import gamma
    edges = np.concatenate([[0.0], np.logspace(-10, -2, 8 * 300 + 1)])
    a = np.diff(gamma.cdf(edges, kappa, scale=theta))
    f = tfm_b.binned_transfer_function(a, edges, om)
    assert float(np.max(np.abs(f - (1 + 1j * om * theta) ** (-kappa)))) < 1e-3
    with pytest.raises(ValueError):
        tfm_b.gamma_kernel(om, 1.0, 1e-5, 1e-10)       # delta: zero variance


def _synthetic_kernel(seed=11):
    rng = np.random.default_rng(seed)
    edges = np.concatenate([[0.0], np.logspace(-8, 0, 81)])
    hist, m0, m1, m2 = [], [], [], []
    for tmean, n in ((2e-5, 5000), (3e-4, 3000), (1e-3, 400)):
        x = np.concatenate([rng.exponential(tmean, n), rng.exponential(10 * tmean, n // 5)])
        hist.append(np.histogram(x, edges)[0].astype(float))
        m0.append(float(len(x)))
        m1.append(float(x.sum()))
        m2.append(float((x ** 2).sum()))
    return np.array(hist), edges, np.array(m0), np.array(m1), np.array(m2)


def test_containment_holds_for_sampled_kernel_and_flags_violations():
    a, e, m0, m1, m2 = _synthetic_kernel()
    ok = tfm_b.containment(a, e, m0, m1, m2)
    assert ok['pass'] and ok['n_nonzero'] == 3
    assert ok['sum_A_vs_M0_max_rel'] == 0.0 and ok['worst_violation_rel'] <= 0.0
    lo, hi = e[:-1], e[1:]
    assert np.all((a * lo).sum(1) <= m1) and np.all(m1 <= (a * hi).sum(1))
    # globally too (sums over elements)
    g = tfm_b.containment(a.sum(0), e, np.array(m0.sum()), np.array(m1.sum()),
                          np.array(m2.sum()))
    assert g['pass']
    # injected violation: element 1's M1 above sum_j A_j t_hi
    h1 = (a[1] * hi).sum()
    bad = m1.copy()
    bad[1] = 1.01 * h1
    r = tfm_b.containment(a, e, m0, bad, m2)
    assert not r['pass']
    assert r['M1_above_upper_max_rel'] == pytest.approx((bad[1] - h1) / bad[1], rel=1e-12)
    # M2 below sum_j A_j t_lo^2
    l2 = (a[2] * lo ** 2).sum()
    bad2 = m2.copy()
    bad2[2] = 0.5 * l2
    r2 = tfm_b.containment(a, e, m0, m1, bad2)
    assert not r2['pass'] and r2['M2_below_lower_max_rel'] == pytest.approx(
        (l2 - bad2[2]) / bad2[2], rel=1e-12)
    # sum A != M0, and histogram counts on an element with M0 = 0
    r3 = tfm_b.containment(a, e, m0 * (1 + 1e-6), m1, m2)
    assert not r3['pass'] and r3['sum_A_vs_M0_max_rel'] == pytest.approx(1e-6 / (1 + 1e-6),
                                                                         rel=1e-6)
    z = m0.copy()
    z[0] = 0.0
    r4 = tfm_b.containment(a, e, z, m1, m2)
    assert not r4['pass'] and r4['zero_M0_with_nonzero_A'] == 1


def test_time_edges_layout():
    e = tfm_b.time_edges(-9, -1, 4)
    assert e[0] == 0.0 and e[1] == pytest.approx(1e-9) and e[-1] == pytest.approx(0.1)
    assert e.size == 8 * 4 + 2
    np.testing.assert_allclose(np.diff(np.log10(e[1:])), 0.25, rtol=1e-12)


# ------------------------------------- gates (owner decisions 2026-10-02)
# G2 since the decision: alpha_TFM,PK = (rho - beta_TFM)/Lambda_TFM per replica,
# rho = rho_combined = 1 - 1/k of THAT replica (k varies, so a mean rho would
# shift every value by ~10 1/s), vs the replica's alpha_PK(IFP); verdict on the
# replica means, |difference| <= 2 sqrt(se_TFM^2 + se_IFP^2). Four replicas,
# e = (+1, -1, +1, -1):  alpha_TFM,j = A + D + p e_j,  alpha_IFP,j = A + q e_j
# -> means A + D and A, sd^2 = 4 p^2/3 and 4 q^2/3, se^2 = p^2/3 and q^2/3,
# boundary |D| = 2 sqrt((p^2 + q^2)/3). The per-replica differences D + (p - q) e_j
# have mean D and se |p - q|/sqrt(3) = 1/sqrt(3), far below the unpaired sigma
# sqrt(13/3): the paired statistic must come from the differences. beta = rho -
# alpha Lambda so (rho - beta)/Lambda returns the designed alpha.

A_PK, P_PK, Q_PK = -130.0, 3.0, 2.0
E_PK = (1, -1, 1, -1)
A_BOUND = 2 * math.sqrt((P_PK ** 2 + Q_PK ** 2) / 3)
K_PK = (1.0004, 0.9996, 1.0010, 0.9990)
L_PK = (5.20e-5, 5.24e-5, 5.16e-5, 5.28e-5)
SEEDS_PK = (4, 2, 7, 1)


def _pk_recs(dd):
    recs = []
    for j, (k, lam, seed) in enumerate(zip(K_PK, L_PK, SEEDS_PK)):
        rho = 1.0 - 1.0 / k
        a_t = A_PK + dd + P_PK * E_PK[j]
        recs.append({'seed': seed, 'k_combined': k, 'rho_combined': rho,
                     'alpha_PK_IFP_per_s': A_PK + Q_PK * E_PK[j],
                     'beta_t': rho - a_t * lam, 'lam_t': lam})
    return recs


@pytest.mark.parametrize('factor', [0.99, 1.01, -0.99, -1.01])
def test_alpha_pk_tfm_test_pooled_two_sigma_boundary_and_paired(factor):
    dd = factor * A_BOUND
    recs = _pk_recs(dd)
    t = tfm_b.alpha_pk_tfm_test(recs, lambda r: r['beta_t'], lambda r: r['lam_t'], 7)
    np.testing.assert_allclose(t['alpha_TFM_PK_per_replica']['values'],
                               [A_PK + dd + P_PK * e for e in E_PK], rtol=1e-9)
    assert t['alpha_PK_IFP_per_replica']['values'] == [A_PK + Q_PK * e for e in E_PK]
    se_t, se_i = P_PK / math.sqrt(3), Q_PK / math.sqrt(3)
    sig = math.hypot(se_t, se_i)
    assert t['value'] == pytest.approx(A_PK + dd, rel=1e-9)
    assert t['se'] == pytest.approx(se_t, rel=1e-7)
    assert t['reference'] == pytest.approx(A_PK, rel=1e-12)
    assert t['reference_se'] == pytest.approx(se_i, rel=1e-9)
    assert t['difference'] == pytest.approx(dd, rel=1e-7)
    assert t['sigma'] == pytest.approx(sig, rel=1e-7)
    assert t['z'] == pytest.approx(dd / sig, rel=1e-7)
    assert (abs(t['z']) <= 2) is (abs(factor) < 1)
    assert t['pass'] is (abs(factor) < 1)
    assert t['relative_difference'] == pytest.approx(dd / A_PK, rel=1e-7)
    pd = t['paired']
    assert pd['mean'] == pytest.approx(dd, rel=1e-9)
    assert pd['se'] == pytest.approx(abs(P_PK - Q_PK) / math.sqrt(3), rel=1e-7)
    assert pd['z'] == pytest.approx(dd * math.sqrt(3) / abs(P_PK - Q_PK), rel=1e-7)
    # seed 7 is the third record: its own values against the replica sample stds
    ps = t['primary_seed_diagnostic']
    z7 = (dd + P_PK - Q_PK) / math.sqrt(4 * (P_PK ** 2 + Q_PK ** 2) / 3)
    assert ps['seed'] == 7
    assert ps['value'] == pytest.approx(A_PK + dd + P_PK, rel=1e-9)
    assert ps['reference'] == A_PK + Q_PK
    assert ps['z'] == pytest.approx(z7, rel=1e-7) and ps['pass'] is (abs(z7) <= 2)


def test_alpha_pk_tfm_test_needs_two_replicas():
    with pytest.raises(ValueError, match='at least two replicas'):
        tfm_b.alpha_pk_tfm_test(_pk_recs(0.0)[:1], lambda r: r['beta_t'],
                                lambda r: r['lam_t'], 4)


# G1 refinement since the decision: |Lambda(R2) - Lambda(R1)| / Lambda(R1) <= 1 %
# on the primary seed (R1 stays the gate mesh); the primary 2-sigma test vs IFP is
# unchanged; the old 1-sigma rule |R2 - R1| <= sd_TFM(R1) is kept under
# superseded_1sigma_rule. Five replicas, seed 1 first, e = (0, -1, -1, +1, +1),
# e' = (0, -1, +1, 0, 0):  Lambda_R1,j = L1 + u e_j (sd u),  Lambda_IFP,j = I + v e'_j
# (sd v/sqrt(2)),  L1 - I = pf 2 sqrt(u^2 + v^2/2) (primary boundary at |pf| = 1),
# Lambda_R2,j = Lambda_R1,j (1 + rf 1 %) (refinement boundary at |rf| = 1).
# u = 2 % of I when |rf| > 1, else 0.1 %: the superseded rule always decides the
# other way (|R2 - R1| = |rf| 1 % L1, L1 within 2.1 % of I).

E_T, E_I = (0, -1, -1, 1, 1), (0, -1, 1, 0, 0)
I_L, V_L = 5.2e-5, 0.002 * 5.2e-5
K_G = (1.0004, 0.9996, 1.0010, 0.9990, 1.0002)


def _gate_design(pf, rf):
    u = (0.02 if abs(rf) > 1 else 0.001) * I_L
    sig = math.sqrt(u ** 2 + V_L ** 2 / 2)
    return u, sig, I_L + pf * 2 * sig, rf * 0.01


def _gate_recs(pf, rf):
    u, _, l1, rel = _gate_design(pf, rf)
    pa_r1 = {'alpha_per_s': None, 'T_max_s': 2.0e-2, 'pole_per_s': -50.0,
             'alpha_linearized_per_s': -121.0, 'reason': 'no root'}
    pa_a = {'alpha_per_s': -128.0, 'T_max_s': 1.0e-3, 'pole_per_s': -1000.0,
            'alpha_linearized_per_s': -131.0, 'pole_pinned': False}
    rs = {'R_global': 3.0, 'R_global_rel_error_upper': 0.01,
          'per_element_M0_rel_std_lt_cut': 0.9, 'per_element_R_rel_error_lt_cut': 0.8}
    box = {'lower_left': [-1.0, -1.0, -1.0], 'upper_right': [1.0, 1.0, 1.0]}
    recs = []
    for j in range(5):
        k = K_G[j]
        rho = 1.0 - 1.0 / k
        li, lr1 = I_L + V_L * E_I[j], l1 + u * E_T[j]
        bi = 0.0068 + 1e-5 * E_I[j]

        def mesh(lam, beta, alpha, pa):
            return {'lambda_TFM_s': lam, 'lambda_fwd_s': 0.9 * lam,
                    'lambda_TFM_over_IFP': lam / li, 'lambda_TFM_minus_IFP_s': lam - li,
                    'beta_TFM_typeblind': beta, 'beta_TFM_over_IFP': beta / bi,
                    'alpha_TFM_per_s': alpha, 'alpha_TFM_linearized_per_s': -125.0,
                    'alpha_PK_TFM_params_per_s': (rho - beta) / lam, 'prompt_alpha': pa,
                    'R_total': dict(rs), 'R_prompt': dict(rs)}

        recs.append({
            'seed': j + 1, 'k_combined': k, 'rho_combined': rho, 'lambda_IFP_s': li,
            'beta_IFP': bi, 'alpha_PK_IFP_per_s': (rho - bi) / li, 'lambda_p_hat_s': 4.9e-5,
            'meshes': {
                'A': mesh(1.02 * lr1, 0.0062 + 1e-5 * E_T[j], -128.0 + E_T[j], pa_a),
                'R1': dict(mesh(lr1, 0.00622 + 1e-5 * E_T[j], None, pa_r1),
                           dims=[2, 1, 3], **box),
                'R2': dict({'lambda_TFM_s': lr1 * (1.0 + rel)}, dims=[4, 2, 6], **box)}})
    return recs


@pytest.mark.parametrize('pf, rf', [(0.5, 0.99), (0.5, -0.99), (0.5, 1.01), (0.5, -1.01),
                                    (0.99, 0.5), (-0.99, 0.5), (1.01, 0.5), (-1.01, 0.5)])
def test_gates_g1_refinement_one_percent_limit_and_primary_two_sigma(pf, rf):
    recs = _gate_recs(pf, rf)
    g = tfm_b.gates(recs, tfm_b.aggregate_replicas(recs), recs[0], None)
    u, sig, l1, rel = _gate_design(pf, rf)
    g1 = g['G1']
    # primary test, unchanged: seed 1 vs IFP, 2 sqrt(sd_TFM^2 + sd_IFP^2)
    assert g1['value'] == l1 and g1['reference'] == I_L
    assert g1['sd_TFM'] == pytest.approx(u, rel=1e-9)
    assert g1['sd_IFP'] == pytest.approx(V_L / math.sqrt(2), rel=1e-9)
    assert g1['sigma'] == pytest.approx(sig, rel=1e-9)
    assert g1['z'] == pytest.approx(2 * pf, rel=1e-9)
    assert g1['primary_pass'] is (abs(pf) < 1)
    # refinement: 1 % relative limit on R1 -> R2 (seed 1)
    ref = g1['refinement_R2_vs_R1']
    assert ref['value_R1'] == l1 and ref['value_R2'] == l1 * (1.0 + rel)
    assert ref['relative_change'] == pytest.approx(rel, rel=1e-9)
    assert ref['limit_relative'] == 0.01
    assert ref['pass'] is (abs(rf) < 1)
    assert '1 %' in ref['criterion'] and '2026-10-02' in ref['decision']
    assert ref['paired_replica_mean_relative_change'] == pytest.approx(rel, rel=1e-9)
    old = ref['superseded_1sigma_rule']
    assert old['sigma'] == pytest.approx(u, rel=1e-9)
    assert old['pass'] is bool(abs(l1 * rel) <= u) is (abs(rf) > 1)
    assert g1['pass'] is (abs(pf) < 1 and abs(rf) < 1)
    assert g['summary']['G1'] is g1['pass']
    assert g1['explanation'].startswith('Primary gate' if g1['pass'] else 'FAIL')
    # G2 here: the PK alpha with the type-blind beta on R1 (superseded by P3); the
    # renewal root has no root on R1 and is a diagnostic only
    g2 = g['G2']
    a_t = [(r['rho_combined'] - r['meshes']['R1']['beta_TFM_typeblind'])
           / r['meshes']['R1']['lambda_TFM_s'] for r in recs]
    assert g2['mesh'] == 'R1' and 'superseded' in g2['status']
    assert g2['value'] == pytest.approx(sum(a_t) / 5, rel=1e-12)
    assert sorted(g2['other_meshes']) == ['A']
    rr = g2['renewal_root_diagnostic']
    assert rr['diagnostic_only'] is True and rr['value'] is None
    assert rr['pass_old_rule'] is False and rr['pass_note'] == 'undetermined'


# ------------------------------------------------------ self-test subcommand

def test_self_test_subcommand_without_openmc_or_h5py(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, 'openmc', None)
    monkeypatch.setitem(sys.modules, 'h5py', None)
    out = tmp_path / 'self_test.json'
    assert tfm_b.main(['self-test', '--out', str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec['pass'] is True
    assert rec['containment_synthetic']['pass'] is True
    assert rec['inhour_matrix_vs_one_bin_max_rel'] < 1e-9
    assert rec['integrator_one_bin_order'] > 1.7
    assert f'wrote {out}' in capsys.readouterr().out
    # append-only: the record is not overwritten
    before = out.read_bytes()
    assert tfm_b.main(['self-test', '--out', str(out)]) == 2
    assert out.read_bytes() == before


# ---------------------------------------------- generate (needs the clone)

def _clone_openmc():
    openmc = pytest.importorskip('openmc')
    if not hasattr(openmc, 'LifetimeMomentFilter'):
        pytest.skip('installed openmc has no LifetimeMomentFilter (not the TFM-B clone)')
    return openmc


# documented tallies: id -> (filters by XML type, scores, estimator in XML)
MOM, TL = None, 'tracklength'
DOC_TALLIES = {
    1: (['meshborn', 'mesh', 'lifetimemoment'], ['nu-fission', 'prompt-nu-fission'], MOM),
    2: (['meshborn', 'mesh', 'delayedgroup', 'lifetimemoment'], ['delayed-nu-fission'], MOM),
    3: (['meshborn', 'mesh'], ['nu-fission'], TL),
    4: (['meshborn', 'mesh'], ['absorption'], TL),
    5: (['mesh'], ['inverse-velocity'], TL),
    6: ([], ['ifp-time-numerator', 'ifp-beta-numerator', 'ifp-denominator'], None),
    7: (['delayedgroup'], ['ifp-beta-numerator'], None),
    8: (['delayedgroup'], ['delayed-nu-fission', 'decay-rate'], TL),
    11: (['meshborn', 'mesh', 'lifetimemoment'], ['nu-fission', 'prompt-nu-fission'], MOM),
    12: (['meshborn', 'mesh', 'delayedgroup'], ['delayed-nu-fission'], 'collision'),
    21: (['meshborn', 'mesh'], ['nu-fission'], 'collision'),
    22: (['mesh', 'lifetimemoment'], ['nu-fission'], MOM),
}
DOC_MESHES = {1: ((8, 8, 4), (-90, -90, -40), (90, 90, 40)),
              2: ((10, 10, 10), (-26, -26, -40), (26, 26, 20)),
              3: ((14, 14, 14), (-26, -26, -40), (26, 26, 20))}
MESH_OF_TALLY = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 11: 2, 12: 2, 21: 3, 22: 3}


def test_generate_writes_documented_tallies_without_idwarning(tmp_path):
    openmc = _clone_openmc()
    from openmc.mixin import IDWarning
    deck = _deck(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter('error', IDWarning)
        spec_path = tfm_b.generate(deck, tmp_path / 'run1', seed=3)
        tfm_b.generate(deck, tmp_path / 'run2', seed=4)      # repeated: IDs reset
    run = tmp_path / 'run1'
    root = ET.parse(run / 'tallies.xml').getroot()
    meshes = {int(m.get('id')): m for m in root.findall('mesh')}
    for mid, (dims, ll, ur) in DOC_MESHES.items():
        m = meshes[mid]
        assert [int(x) for x in m.findtext('dimension').split()] == list(dims)
        assert [float(x) for x in m.findtext('lower_left').split()] == list(map(float, ll))
        assert [float(x) for x in m.findtext('upper_right').split()] == list(map(float, ur))
    filters = {int(f.get('id')): f for f in root.findall('filter')}
    tallies = {int(t.get('id')): t for t in root.findall('tally')}
    assert set(tallies) == set(DOC_TALLIES)
    for tid, (ftypes, scores, est) in DOC_TALLIES.items():
        t = tallies[tid]
        fids = [int(x) for x in (t.findtext('filters') or '').split()]
        assert [filters[i].get('type') for i in fids] == ftypes, tid
        assert t.findtext('scores').split() == scores, tid
        assert t.findtext('estimator') == est, tid
        for i in fids:
            f = filters[i]
            if f.get('type') in ('mesh', 'meshborn'):
                assert int(f.findtext('bins')) == MESH_OF_TALLY[tid], tid
            elif f.get('type') == 'delayedgroup':
                assert f.findtext('bins').split() == ['1', '2', '3', '4', '5', '6']
            elif f.get('type') == 'lifetimemoment':
                assert int(f.findtext('order')) == 2
                assert fids[-1] == i                       # moment bins last
        if 'lifetimemoment' in ftypes:
            assert est in (None, 'collision')              # never track-length
    spec = json.loads(spec_path.read_text())
    for name, t in spec['tallies'].items():
        if any(f['type'] == 'LifetimeMoment' for f in t['filters']):
            assert t['estimator_expected'] == 'collision', name
    # settings: deck + ifp_n_generation + seed + budget; no ASCII tallies.out
    st = ET.parse(run / 'settings.xml').getroot()
    assert st.findtext('ifp_n_generation') == '10' and st.findtext('seed') == '3'
    assert (st.findtext('particles'), st.findtext('batches'), st.findtext('inactive')) == \
        ('10000', '150', '50')
    assert st.find('output').findtext('tallies') == 'false'
    for n in ('geometry.xml', 'materials.xml'):
        assert (run / n).read_bytes() == (deck / n).read_bytes()
    assert spec['inputs_sha256'] == {n: tfm_b._sha256(run / n) for n in tfm_b.RUN_INPUTS}
    # the clone parses the XML back into the same tallies
    openmc.reset_auto_ids()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', IDWarning)
        back = openmc.Tallies.from_xml(str(run / 'tallies.xml'))
    lm = [f for t in back for f in t.filters if isinstance(f, openmc.LifetimeMomentFilter)]
    assert lm and all(f.order == 2 for f in lm)
    with pytest.raises(FileExistsError):
        tfm_b.generate(deck, run, seed=3)


# ------------------------- fixed-source convention sentence (REV-fea24a7-01)

_FS_OLD = 'exp(+i omega t); F(omega) = sum_j A_j exp(-i omega t) / sum_j A_j'
_FS_BINNED = ('exp(+i omega t); F(omega) = sum_j A_j (exp(-i omega t_j) - exp(-i omega t_{j+1})) / '
              '(i omega (t_{j+1} - t_j)) / sum_j A_j; midpoint limit exp(-i omega (t_j + t_{j+1}) / 2) '
              'for |omega (t_{j+1} - t_j)| <= 1e-8')


def _tfm_c_module():
    spec = importlib.util.spec_from_file_location('tfm_c_fsconv', ROOT / 'tools' / 'tfm_c.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault('tfm_c_fsconv', mod)
    spec.loader.exec_module(mod)
    return mod


def _reader_convention_verdict(sentence):
    """Run the validator's fixed-string check on a TFM-B P2 manifest carrying
    `sentence`; return the verdict recorded for the 'convention' item."""
    from msrnoise.tfm import readers, validate
    acc = validate._Acc()
    ctx = types.SimpleNamespace(producer=readers.TFM_B_P2_FIXED_SOURCE, fields=[],
                                manifest={'kernel_adequacy': {'convention': sentence}},
                                acc={'fixed_strings': acc})
    validate._check_fixed_strings(ctx)
    return acc.values['convention'], acc


def test_tfm_b_writes_the_bin_integral_sentence_and_the_reader_mirrors_it():
    from msrnoise.tfm import readers
    assert tfm_b.FS_CONVENTION == readers.FS_CONVENTION_BINNED == _FS_BINNED
    s = tfm_b.FS_CONVENTION
    assert '\n' not in s and s.startswith('exp(+i omega t); ')
    assert 'exp(-i omega t)' not in s.replace('exp(-i omega t_j)', '').replace(
        'exp(-i omega t_{j+1})', '').replace('exp(-i omega (t_j', '')
    assert 'for |omega (t_{j+1} - t_j)| <= 1e-8' in s
    # old sentence unchanged, and it differs from the new one
    assert readers.FS_CONVENTION == _FS_OLD != s
    assert readers.FS_CONVENTIONS_TFM_B == (_FS_OLD, _FS_BINNED)
    # TFM-C keeps the point-sample sentence
    assert _tfm_c_module().FS_CONVENTION == _FS_OLD


def test_tfm_b_analyze_writes_the_module_sentence():
    """The recorded kernel_adequacy convention comes from FS_CONVENTION, not a literal."""
    import inspect
    src = inspect.getsource(tfm_b.fixed_source_analyze)
    assert "'convention': FS_CONVENTION" in src
    assert _FS_OLD not in src


@pytest.mark.parametrize('sentence, verdict', [
    (_FS_OLD, 'equal'),
    (_FS_BINNED, 'equal'),
    (_FS_BINNED.replace('exp(+i omega t)', 'exp(-i omega t)', 1), 'differs'),
    (_FS_OLD.replace('exp(+i omega t)', 'exp(-i omega t)', 1), 'differs'),
    (_FS_BINNED.replace('(i omega', '(omega', 1), 'differs'),
    (_FS_BINNED.replace('<= 1e-8', '<= 1e-6'), 'differs'),
    (_FS_BINNED + ' ', 'differs'),
    ('', 'differs'),
    ('anything', 'differs'),
])
def test_reader_fixed_string_check_accepts_old_and_new_convention_only(sentence, verdict):
    got, acc = _reader_convention_verdict(sentence)
    assert got == verdict
    mine = [n for n in acc.notes if n.startswith('kernel_adequacy.convention')]
    assert bool(mine) == (verdict == 'differs')   # the other items are absent from this manifest
    if verdict == 'differs':
        assert 'one of' in mine[0]


def test_reader_tfm_b_convention_item_is_a_two_sentence_tuple_and_others_stay_strings():
    from msrnoise.tfm import readers
    items = readers.fixed_strings(readers.TFM_B_P2_FIXED_SOURCE, {}, [])
    path, want = items['convention']
    assert path == ('kernel_adequacy', 'convention') and want == (_FS_OLD, _FS_BINNED)
    for k in ('flat_index', 'units_layout', 'kernel_file'):
        assert not isinstance(items[k][1], tuple)


def test_binned_transfer_function_one_bin_closed_form():
    """Single bin [0, 1]: F = (1 - exp(-i w)) / (i w); 0 at w = 2 pi, -2i/pi at w = pi."""
    om = np.array([2 * np.pi, np.pi, 0.5, 3.0])
    f = tfm_b.binned_transfer_function([5.0], [0.0, 1.0], om)
    assert abs(f[0]) < 1e-15
    assert f[1] == pytest.approx(-2j / np.pi, rel=1e-14, abs=0)
    for w, fw in zip(om, f):
        assert fw == pytest.approx((1 - cmath.exp(-1j * w)) / (1j * w), rel=1e-13, abs=1e-15)
    # two bins with weights (A_j normalised by the total)
    f2 = tfm_b.binned_transfer_function([1.0, 3.0], [0.0, 1.0, 3.0], np.array([np.pi]))[0]
    ref = (1 * (-2j / np.pi) + 3 * (cmath.exp(-1j * np.pi) - cmath.exp(-3j * np.pi))
           / (1j * np.pi * 2)) / 4
    assert f2 == pytest.approx(ref, rel=1e-13)


def test_binned_transfer_function_midpoint_limit_threshold_is_1e_minus_8():
    """|omega dt| <= 1e-8 takes the midpoint limit exp(-i w (lo + hi)/2) (bitwise);
    above it the difference quotient, which has roundoff ~1e-8 relative and so differs."""
    lo, hi = 0.3, 0.3 + 1.0
    for wdt, midpoint in ((0.9e-8, True), (1.0e-8, True), (1.2e-8, False), (2e-8, False)):
        w = wdt / (hi - lo)
        got = tfm_b.binned_transfer_function([1.0], [lo, hi], np.array([w]))[0]
        mid = np.exp(-1j * w * 0.5 * (lo + hi))
        if midpoint:
            assert got == mid
        else:
            assert got != mid
        assert abs(got - mid) < 1e-7             # both are the same transform
    # tiny omega dt: the limit is the unit-modulus midpoint phase, not 0/0
    got = tfm_b.binned_transfer_function([2.0], [0.0, 1e-3], np.array([1e-6]))[0]
    assert got == pytest.approx(cmath.exp(-1j * 1e-6 * 0.5e-3), abs=1e-15)
    assert abs(got) == pytest.approx(1.0, abs=1e-15)
