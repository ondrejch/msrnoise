"""TASK-20261124-03 P5 (OCR-20261123-01 S5, the MSRE TFM tool and the deck
script): items M1-M12 of the card, tested against this module's arithmetic.

* M1 (b-E1, owner OQ-11 (a)): ``b_e1_check`` sums materials and void only (the
  HOLE column -3 left out) and passes only when that error is <= 1e-9 and the
  hole area is <= 1e-9 x the sum of the mesh's ring areas, in both
  cross-sections. A HOLE area 1e-6 of a ring beside rings that close fails; a
  hole carved out of the smallest ring (rings that close only with the HOLE
  column) fails on the row sums although its area is below the area bound; a
  hole between 1e-9 x the largest ring and 1e-9 x the sum passes; the HOLE-free
  case passes with error 0. On the I4 record of record (``p1-r2/volumes``,
  skips without it) the stored areas give the stored (b-E1) values bit for bit.
* M2: a ray-traced ``volumes`` run at the default N (``--rays 4000000``,
  ``run_volumes`` and a clear preflight stubbed; ``--skip-preflight`` alone
  sets the field false) records ``of_record: false`` and defines the field.
* M3: ``eigen analyze`` on one export exits 0 and writes the analysis; R3, R4
  and R5 are recorded ``evaluated: false`` with the reason "one replica: no
  standard error" and ``pass: None``; with two replicas no such key appears
  and z is this module's.
* M4: ``site_bins`` against this module's binner of OpenMC's rule
  (``lower_bound_index``): equal off the grid lines; on an interior edge the
  tool takes the upper bin and OpenMC the lower; on the last edge the tool says
  outside and OpenMC the last bin; on the first edge both say bin 0.
* M6: DC6a leaves a replica with B_r = 0 out of N/B and its sd (the reviewer's
  probe ``probe_dc_edge2``: the bin keeps four replicas, the inverse-variance
  mean is over all three bins); a bin with fewer than two replicas with births
  has se NaN and is dropped from the inverse-variance mean, which is then over
  the other two bins and records ``inverse_variance_bins_dropped`` 1; no
  RuntimeWarning.
* M7: a fueled C2 bin with V11 = 0 is refused by name (``ValueError``, exit 2
  in the CLI), by ``dc_source_table`` and by ``_dc_volumes`` on a synthetic
  volume record, before any division.
* M9: ``salt_trigger``'s z is None at sigma_D 0 or absent; ``beyond_3_sigma``
  is then D != 0 at sigma_D = 0 and false without sigma_D.
* M11: ``check`` of a salt-variant record and of a c3 record with an edited c0
  exits 1 with ``check.json`` and ``manifest.json`` written (DK1 false, the
  other checks not run), as ``cmd_check`` does.
* M12: ``generate --variant c2-sa`` refuses a non-empty ``--record-dir`` (exit
  2, nothing written) and accepts an existing empty one (the record of P11a,
  ``100e576c``; needs openmc).

M8 (the salt controls' bindings) is tested in ``test_tfm_msre_p11c.py``,
whose synthetic world it needs.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import test_tfm_msre_p2 as P2T
from path_probe import readable_dir

TM = P2T.TM                 # tools/tfm_msre.py as test_tfm_msre_p2 loads it (one instance)
ROOT = Path(__file__).resolve().parents[1]
DECK_SCRIPT = ROOT / 'scripts' / 'msre_deck_c1.py'
C0 = ROOT / 'reactors' / 'MSRE-OpenMC_c0'
C3 = ROOT / 'reactors' / 'MSRE-OpenMC_c3'
HAVE_OPENMC = importlib.util.find_spec('openmc') is not None
DECK_FILES = ('geometry.xml', 'materials.xml', 'settings.xml', 'tallies.xml', 'plots.xml')

B_E1_TOL = 1e-9             # card (b-E1)
HOLE_ID = -3
ONE_REPLICA = 'one replica: no standard error'
RAYS_DEFAULT = 4_000_000    # the tool's N (card I4)
SA_RECORD_SHA256 = '100e576c61b1e6911aaec73fe7ba1506f4e0baa1bbe403b8b777520dd928ecb0'  # P11a c2-sa


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    """The tool's records run git: no inherited GIT_* variable may reach it."""
    for k in list(os.environ):
        if k.startswith('GIT_'):
            monkeypatch.delenv(k)


# ================================================================== M1 (b-E1)

# four rings of radii 0, 1, 2, 3, 4 cm; materials [11, 15, -1 (void), -3 (HOLE)]
R_EDGES = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
RING = math.pi * np.diff(R_EDGES ** 2)          # pi, 3 pi, 5 pi, 7 pi
MATS = [11, 15, -1, HOLE_ID]
IH = MATS.index(HOLE_ID)


def areas(hole_in_ring=None, hole_extra=None) -> dict:
    """A[s] (rings x materials): salt 0.4, graphite 0.5 and void 0.1 of each
    ring. hole_in_ring {i: h}: h cm^2 of ring i is HOLE (taken from the void,
    so rings close only with the HOLE column); hole_extra {i: h}: h cm^2 of
    HOLE beside a ring that closes without it."""
    A = np.stack([0.4 * RING, 0.5 * RING, 0.1 * RING, np.zeros_like(RING)], axis=1)
    for i, h in (hole_in_ring or {}).items():
        A[i, 2] -= h
        A[i, IH] += h
    for i, h in (hole_extra or {}).items():
        A[i, IH] += h
    return A


def own_b_e1(A: dict):
    """The card's (b-E1): per s, max_i |sum over materials and void - ring_i| / ring_i,
    and the hole area sum_i A[i, HOLE]; pass iff both errors <= tol and both hole
    areas <= tol x sum_i ring_i."""
    e1, hole = {}, {}
    for s, a in A.items():
        keep = [j for j in range(a.shape[1]) if j != IH]
        e1[s] = max(abs(math.fsum(a[i, keep]) - RING[i]) / RING[i] for i in range(a.shape[0]))
        hole[s] = math.fsum(a[:, IH])
    ok = max(e1.values()) <= B_E1_TOL and all(h <= B_E1_TOL * math.fsum(RING)
                                             for h in hole.values())
    return e1, hole, ok


def test_b_e1_hole_free_rings_pass():
    A = areas()
    got = TM.b_e1_check({'lo': A, 'hi': A.copy()}, RING, IH, {'lo': 0, 'hi': 0})
    e1, hole, ok = own_b_e1({'lo': A, 'hi': A})
    assert ok and got['pass'] is True
    assert got['hole_area_cm2'] == {'lo': 0.0, 'hi': 0.0}
    assert got['max_rel'] <= 1e-15 and max(e1.values()) <= 1e-15
    assert got['hole_area_max_cm2'] == B_E1_TOL * float(RING.sum())
    assert got['tol'] == B_E1_TOL and got['overlap_points'] == {'lo': 0, 'hi': 0}


def test_b_e1_hole_of_1e_6_of_a_ring_fails_on_the_hole_bound():
    """The card's case: HOLE area 1e-6 of ring 2 in the 'hi' cross-section beside
    rings that close without it: the row sums are exact (error 0 <= tol) and the
    hole area 1e-6 x 5 pi exceeds 1e-9 x 16 pi: fails (P5M2: without the hole
    bound it would pass; with the HOLE column summed it fails on the rows)."""
    lo, hi = areas(), areas(hole_extra={2: 1e-6 * RING[2]})
    got = TM.b_e1_check({'lo': lo, 'hi': hi}, RING, IH, {'lo': 0, 'hi': 0})
    e1, hole, ok = own_b_e1({'lo': lo, 'hi': hi})
    assert not ok and got['pass'] is False
    assert got['max_rel'] <= 1e-15                       # rings close without HOLE
    assert got['hole_area_cm2'] == {'lo': 0.0, 'hi': hole['hi']}
    assert hole['hi'] == 1e-6 * RING[2] > got['hole_area_max_cm2']


def test_b_e1_excludes_the_hole_column_from_the_row_sums():
    """A hole carved out of ring 0 (pi cm^2), 5e-9 of it: the rings close only
    with the HOLE column. Without it the row error is 5e-9 > 1e-9: fails,
    although the hole area 5e-9 pi is below 1e-9 x 16 pi (P5M1: summing HOLE
    again would pass it)."""
    A = areas(hole_in_ring={0: 5e-9 * RING[0]})
    got = TM.b_e1_check({'lo': A, 'hi': A.copy()}, RING, IH, {'lo': 0, 'hi': 0})
    e1, hole, ok = own_b_e1({'lo': A, 'hi': A})
    assert not ok and got['pass'] is False
    assert hole['lo'] <= B_E1_TOL * math.fsum(RING)
    assert got['hole_area_cm2']['lo'] <= got['hole_area_max_cm2']
    assert got['max_rel'] == pytest.approx(5e-9, rel=1e-6)
    assert got['by_cross_section']['lo'] == pytest.approx(e1['lo'], rel=1e-6)


def test_b_e1_hole_bound_is_the_sum_of_the_ring_areas():
    """A HOLE area of 2e-9 x 7 pi (ring 3, the largest) beside closing rings:
    above 1e-9 x the largest ring, below 1e-9 x the sum 16 pi: passes."""
    A = areas(hole_extra={3: 2e-9 * RING[3]})
    got = TM.b_e1_check({'lo': A, 'hi': areas()}, RING, IH, {'lo': 0, 'hi': 0})
    assert got['pass'] is True and own_b_e1({'lo': A, 'hi': areas()})[2]
    assert B_E1_TOL * RING.max() < got['hole_area_cm2']['lo'] < got['hole_area_max_cm2']


def test_b_e1_does_not_edit_its_input():
    A = areas(hole_extra={1: 1.0})
    before = A.copy()
    TM.b_e1_check({'lo': A, 'hi': A}, RING, IH, {})
    assert np.array_equal(A, before)


def _volume_record_dir():
    for c in [ROOT / '00runs'] + [p for p in ROOT.parents if p.name == '00runs']:
        d = c / 'tfm_msre' / '2026-10-14' / 'p1-r2' / 'volumes'
        if readable_dir(d):
            return d
    return None


def test_b_e1_on_the_volume_record_of_record():
    """PC-M1 re-derived: the I4 record's stored S_lo/S_hi areas (2n) give the
    record's (b-E1) by_cross_section bit for bit, a hole area 0.0 and a pass."""
    d = _volume_record_dir()
    if d is None:
        pytest.skip('00runs/tfm_msre/2026-10-14/p1-r2/volumes (gitignored) is absent')
    rec = json.loads((d / 'volume_record.json').read_text())
    with np.load(d / 'volumes.npz') as z:
        for key in ('C2', 'C1'):
            ring = z[f'{key}_ring_area']
            assert np.array_equal(ring, math.pi * np.diff(z[f'{key}_r_edges'] ** 2))
            ih = list(z[f'{key}_material_ids']).index(HOLE_ID)
            A = {'lo': z[f'{key}_areas_S_lo'], 'hi': z[f'{key}_areas_S_hi']}
            got = TM.b_e1_check(A, ring, ih, {'lo': 0, 'hi': 0})
            st = rec['checks'][key]['b_E1']
            assert got['by_cross_section'] == st['by_cross_section'], key
            assert got['hole_area_cm2'] == st['hole_area_cm2'] == {'lo': 0.0, 'hi': 0.0}
            assert got['pass'] is True and st['pass'] is True


# ================================================================== M2 (rays of_record)

def test_rays_record_is_never_of_record(tmp_path, monkeypatch):
    """--method rays at the default N (4e6; run_volumes replaced by a writer of
    test_tfm_msre_p1's ray tables): of_record false, and the definitions name
    the field."""
    P1T = importlib.import_module('test_tfm_msre_p1')
    M = P1T.M
    if not P1T._tracked(P1T.C2):
        pytest.skip('c2 is not a tracked deck here (deck_record)')
    assert M.RAYS_N == RAYS_DEFAULT
    tables = P1T._base_tables()
    xs = tmp_path / 'cross_sections.xml'
    xs.write_text('<cross_sections/>')
    monkeypatch.setattr(M.C, 'XS_SHA256', sha256(xs))
    monkeypatch.setattr(M, 'data_files_hash', lambda *a: {'files_sha256': {}})
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    monkeypatch.setenv('OPENMC_CROSS_SECTIONS', str(xs))
    n1 = RAYS_DEFAULT
    labels = {n1: 'N', 4 * n1: '4N', 16 * n1: '16N'}

    def fake_run(model_dir, meshes, ray_counts, raw_dir, log):
        out = {'library': {'path': 'fake'}, 'calls': [], 'init_s': 0.0, 'finalize_s': 0.0}
        for n, keys in ray_counts:
            for key in keys:
                mats, vols = tables[(key, labels[n])]
                np.savez(Path(raw_dir) / f'{key}_{n}.npz', materials=mats, volumes=vols)
                out['calls'].append({'mesh': key, 'n_samples': n, 'wall_s': 0.0})
        return out
    monkeypatch.setattr(M, 'run_volumes', fake_run)
    # a clear preflight (stubbed), not --skip-preflight, which alone sets of_record false
    monkeypatch.setattr(M, 'preflight', lambda wait_s: {'pass': True, 'stub': 'test'})
    out = tmp_path / 'out'
    rc = M.main(['volumes', '--method', 'rays', '--deck', str(P1T.C2), '--out-dir', str(out),
                 '--rays', str(n1), '--cross-sections', str(xs)])
    rec = json.loads((out / 'volume_record.json').read_text())
    assert rc == 0 and rec['preflight'] == {'pass': True, 'stub': 'test'}
    assert rec['of_record'] is False
    assert 'of_record' in rec['definitions'] and 'false' in rec['definitions']['of_record']


# ================================================================== M3 (one replica)

def _values_one():
    return {901: {'beta_C2': 6.60e-3, 'beta_C1': 6.61e-3, 'lambda_C2': 3.21e-4,
                  'lambda_C1': 3.20e-4, 'beta_IFP': 6.55e-3, 'lambda_IFP': 3.22e-4,
                  'k_p': 0.9846}}


def _analyze(tmp, monkeypatch, seeds, values, out='gates'):
    """eigen analyze on synthetic exports of test_tfm_msre_p2 with the replica
    record, build record and neutrality stubbed as that module stubs them."""
    exps = [P2T.make_export(tmp, seed=s) for s in seeds]
    monkeypatch.setattr(TM, 'replica_record', lambda ds, n: P2T._stub_record(ds, values))
    monkeypatch.setattr(TM.C, 'build_record_pins', lambda p: dict(
        P2T.BUILD, build_record={'path': str(Path(tmp) / 'no_build_record.json'),
                                 'sha256': P2T.BUILD_RECORD_SHA}))
    argv = ['eigen', 'analyze', *[str(e.root) for e in exps], '--out-dir', str(tmp / out)]
    rc = TM.main(argv)
    d = tmp / out
    gates = json.loads((d / 'analysis' / 'gates.json').read_text()) if rc == 0 else None
    return rc, d, gates


def test_analyze_one_export_writes_the_analysis(tmp_path, monkeypatch, capsys):
    """M3: one export: exit 0; R3, R4, R5 not evaluated (one replica: no standard
    error), z and sigma None, pass None (P5M3: _z with se None raises, exit 2;
    the R3/R4 pass would otherwise read False)."""
    rc, d, g = _analyze(tmp_path, monkeypatch, [901], _values_one())
    assert rc == 0, capsys.readouterr().err
    assert (d / 'manifest.json').is_file()
    for gate in ('R3_beta', 'R4_lambda', 'R5_k'):
        x = g[gate]
        assert x['evaluated'] is False and x['reason'] == ONE_REPLICA, gate
        assert x['z'] is None and x['z_abs'] is None and x['sigma'] is None, gate
        assert x['difference'] is None, gate
        assert x['pass'] is None, gate
    assert g['R3_beta']['C1_reported']['evaluated'] is False
    assert g['R3_beta']['summary'] == 'z = None'
    v = _values_one()[901]
    assert g['R4_refinement']['value'] == abs(v['lambda_C2'] / v['lambda_C1'] - 1.0)
    m = json.loads((d / 'manifest.json').read_text())
    assert m['gate_summary']['R3_beta'] is None and m['gate_summary']['R4_lambda'] is None


def test_analyze_two_exports_keep_the_two_sigma_test(tmp_path, monkeypatch, capsys):
    """Two replicas: R3 and R4 carry B.two_sigma_test's keys and z_abs only (no
    'evaluated' or 'reason'), z on standard errors as this module computes it."""
    vals = P2T._values(1.5, 2.5, 1.004)
    rc, d, g = _analyze(tmp_path, monkeypatch, [901, 902], vals)
    assert rc == 0, capsys.readouterr().err
    for gate, key, ifp, z in (('R3_beta', 'beta_C2', 'beta_IFP', 1.5),
                              ('R4_lambda', 'lambda_C2', 'lambda_IFP', 2.5)):
        x = g[gate]
        assert 'evaluated' not in x and 'reason' not in x, gate
        mt, _, st = P2T._stats([vals[s][key] for s in (901, 902)])
        mi, _, si = P2T._stats([vals[s][ifp] for s in (901, 902)])
        assert math.isclose(x['z_abs'], abs(mt - mi) / math.hypot(st, si), rel_tol=1e-12)
        assert x['pass'] is (z <= 2.0)


# ================================================================== M4 (site bins)

def own_openmc_bin(e, v):
    """OpenMC's lower_bound_index on one axis (0-based bin, None outside):
    0 if v equals the first edge, else lower_bound(e, v) - 1; inside iff in [0, n)."""
    e = list(e)
    i = 0 if v == e[0] else int(np.searchsorted(e, v, side='left')) - 1
    return i if 0 <= i < len(e) - 1 else None


def test_site_bins_rule_and_openmc_rule_differ_only_on_grid_lines():
    r_e, z_e = [0.0, 1.0, 2.5, 4.0], [-1.0, 0.0, 2.0]
    mesh = {'origin': [0.0, 0.0, 0.0], 'r_edges': r_e, 'phi_edges': [0.0, 2 * math.pi],
            'z_edges': z_e, 'nr': 3, 'nphi': 1}

    def both(r, z):
        bank = {'r': {'x': np.array([r]), 'y': np.array([0.0]), 'z': np.array([z])}}
        t = int(TM.site_bins(bank, mesh)[0])
        ir, iz = own_openmc_bin(r_e, r), own_openmc_bin(z_e, z)
        o = -1 if ir is None or iz is None else ir + 3 * iz
        return t, o
    rng = np.random.default_rng(20261124)
    for r, z in zip(rng.uniform(0.0, 4.0, 200), rng.uniform(-1.0, 2.0, 200)):
        if r in r_e or z in z_e:
            continue
        t, o = both(float(r), float(z))
        assert t == o != -1
    assert both(1.0, 0.5) == (1 + 3, 0 + 3)          # interior r edge: tool upper, OpenMC lower
    assert both(0.5, 0.0) == (0 + 3, 0)              # interior z edge
    assert both(4.0, 0.5) == (-1, 2 + 3)             # last r edge: tool outside, OpenMC last bin
    assert both(0.5, 2.0) == (-1, 0 + 3)             # last z edge
    assert both(0.5, -1.0) == (0, 0)                 # first z edge: bin 0 in both
    assert 'lower bin' in TM.SITE_BIN_RULE and 'grid line' in TM.SITE_BIN_RULE


# ================================================================== M6 (DC6a)

N_PROBE = np.array([[1.0, 2.0, 3.0], [1.0, 2.1, 3.1], [1.0, 1.9, 2.9], [1.0, 2.0, 3.0],
                    [1.0, 2.0, 3.0]])
B_PROBE = np.array([[1.0, 0.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0],
                    [1.0, 2.0, 3.0]])
P7_PROBE, SE7_PROBE = np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.1, 0.1])


def own_eig(N, B):
    """P_eig = sum N / sum B per bin; se the ddof-1 sd of N_r/B_r over the
    replicas with B_r > 0, over sqrt(their count); NaN below two."""
    p = N.sum(axis=0) / B.sum(axis=0)
    se = []
    for b in range(N.shape[1]):
        k = B[:, b] > 0
        x = N[k, b] / B[k, b]
        if x.size < 2:
            se.append(math.nan)
            continue
        m = math.fsum(x) / x.size
        se.append(math.sqrt(math.fsum((x - m) ** 2) / (x.size - 1)) / math.sqrt(x.size))
    return p, np.array(se)


def own_iv(p7, se7, p_eig, se_eig):
    """Inverse-variance mean of r = P_P7/P_eig - 1 over the bins whose
    se_r = q sqrt((se7/p7)^2 + (se_eig/p_eig)^2) is finite and > 0."""
    q = p7 / p_eig
    r = q - 1.0
    se_r = q * np.sqrt((se7 / p7) ** 2 + (se_eig / p_eig) ** 2)
    ok = np.isfinite(se_r) & (se_r > 0)
    w = 1.0 / se_r[ok] ** 2
    return math.fsum(w * r[ok]) / math.fsum(w), 1.0 / math.sqrt(math.fsum(w)), int((~ok).sum())


def _quiet(fn, *a):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        return fn(*a)


def test_dc6a_zero_birth_replica_left_out_of_its_bin():
    """probe_dc_edge2: bin 1 has one replica without births; its se is the sd of
    the four others' N/B over 2 (finite), P_eig keeps the ratio of sums; the
    inverse-variance mean is over the three bins (0.80257...), nothing dropped
    (P5M4: keeping B = 0 makes that se NaN)."""
    p, se = _quiet(TM._dc6a_eig, N_PROBE, B_PROBE, 5)
    wp, wse = own_eig(N_PROBE, B_PROBE)
    assert np.array_equal(p, wp)
    assert se[0] == 0.0 and wse[0] == 0.0
    assert math.isfinite(se[1]) and se[1] == pytest.approx(wse[1], rel=1e-14)
    assert wse[1] == pytest.approx(math.sqrt(0.005 / 3.0) / 2.0, rel=1e-12)
    assert se[2] == pytest.approx(wse[2], rel=1e-14)
    st = _quiet(TM._dc6a_stats, P7_PROBE, SE7_PROBE, p, se, np.array([True, True, True]))
    iv, iv_se, dropped = own_iv(P7_PROBE, SE7_PROBE, wp, wse)
    assert dropped == 0 and 'inverse_variance_bins_dropped' not in st
    assert st['inverse_variance_mean_r'] == pytest.approx(iv, rel=1e-12)
    assert st['inverse_variance_se'] == pytest.approx(iv_se, rel=1e-12)
    assert abs(iv - 0.80257) < 5e-6
    assert st['mean_r'] == pytest.approx((0.0 + 0.6 + 2.0) / 3, rel=1e-14)


def test_dc6a_bin_with_one_birth_replica_is_dropped_from_the_mean():
    """Bin 1 with births in one replica only: se NaN (no sd of one value), the
    inverse-variance mean over bins 0 and 2 with one bin dropped and recorded;
    median and mean still over the three bins; no RuntimeWarning (P5M4)."""
    N = N_PROBE.copy()
    B = B_PROBE.copy()
    B[:, 1] = [0.0, 0.0, 0.0, 0.0, 2.0]
    N[:, 1] = [0.0, 0.0, 0.0, 0.0, 2.2]
    p, se = _quiet(TM._dc6a_eig, N, B, 5)
    wp, wse = own_eig(N, B)
    assert p[1] == 1.1 and math.isnan(se[1]) and math.isnan(wse[1])
    st = _quiet(TM._dc6a_stats, P7_PROBE, SE7_PROBE, p, se, np.array([True, True, True]))
    iv, iv_se, dropped = own_iv(P7_PROBE, SE7_PROBE, wp, wse)
    assert dropped == 1 and st['inverse_variance_bins_dropped'] == 1
    assert st['inverse_variance_mean_r'] is not None
    assert st['inverse_variance_mean_r'] == pytest.approx(iv, rel=1e-12)
    assert st['inverse_variance_se'] == pytest.approx(iv_se, rel=1e-12)
    rb = P7_PROBE / wp - 1.0
    assert st['median_r'] == pytest.approx(float(np.median(rb)), rel=1e-14)
    # the mean of bins 0 and 2 alone, far from the probe's three-bin 0.80257
    assert iv == pytest.approx(own_iv(P7_PROBE[[0, 2]], SE7_PROBE[[0, 2]], wp[[0, 2]],
                                      wse[[0, 2]])[0], rel=1e-15)
    assert abs(iv - 0.80257) > 0.1


def test_dc6a_every_bin_dropped_gives_none():
    st = _quiet(TM._dc6a_stats, P7_PROBE, np.zeros(3), np.ones(3), np.zeros(3),
                np.array([True, True, True]))
    assert st['inverse_variance_mean_r'] is None and st['inverse_variance_se'] is None
    assert st['inverse_variance_bins_dropped'] == 3


# ================================================================== M7 (V11 = 0)

def _probe_volumes(b=6):
    """probe_dc_edge2 (b): one fueled C2 bin, V11 = 0 and V32 = 100 cm^3."""
    n = int(TM.eigen_mesh_specs()['C2']['n_bins'])
    fu = np.zeros(n, dtype=bool)
    fu[b] = True
    V11, V32 = np.zeros(n), np.zeros(n)
    V32[b] = 100.0
    return {'fueled': fu, 'V11': V11, 'V32': V32, 'V_salt_eq': TM.PHI_32 * V32,
            'V_bin': np.full(n, 1.0e6)}


def test_dc_source_table_refuses_a_fueled_bin_without_salt():
    """M7: the reviewer's bin 6 is refused by name (ValueError, the CLI's exit
    2), not a ZeroDivisionError (P5M5); a bin with V11 > 0 beside it still
    makes its terms."""
    with pytest.raises(ValueError, match=r'fueled C2 bin\(s\) \[6\] have V11 = 0'):
        TM.dc_source_table(_probe_volumes())
    vols = _probe_volumes()
    vols['fueled'][7] = True
    vols['V11'][7] = 50.0
    vols['V_salt_eq'][7] = 50.0
    with pytest.raises(ValueError, match=r'bin\(s\) \[6\]'):
        TM.dc_source_table(vols)
    terms = TM.dc_source_table(vols, [7])
    assert [(t['bin'], t['material']) for t in terms] == [(7, 11)]
    assert terms[0]['f'] == 50.0 / 1.0e6 and terms[0]['strength'] == 1.0


def test_dc_volumes_refuses_a_fueled_bin_without_salt(tmp_path, monkeypatch):
    """M7 at the volume record: test_tfm_msre_p7's synthetic record with the
    can bin 2 (V11 = 0) given basket volume, so V_salt_eq makes it fueled:
    _dc_volumes refuses it by name before the mask comparison (P5M5)."""
    P7T = importlib.import_module('test_tfm_msre_p7')
    monkeypatch.setattr(TM, 'eigen_mesh_specs', P7T.descs)
    b = 2
    assert P7T.V11_2[b] == 0.0
    v32 = P7T.V32_2.copy()
    v32[b] = 0.05 * P7T.VB2[b]
    veq = P7T.V11_2 + TM.PHI_32 * v32
    d = tmp_path / 'volumes'
    d.mkdir()
    z = {}
    for k, F, vb, v11, w32, weq in (('C2', P7T.F2, P7T.VB2, P7T.V11_2, v32, veq),
                                    ('C1', P7T.F1, P7T.VB1, P7T.V11_1, P7T.V32_1, P7T.VEQ1)):
        z.update({f'{k}_r_edges': np.array(F.r), f'{k}_phi_edges': np.array(F.phi),
                  f'{k}_z_edges': np.array(F.z), f'{k}_bin_volume': vb, f'{k}_V11': v11,
                  f'{k}_V32': w32, f'{k}_V_salt_eq': weq,
                  f'{k}_fueled': v11 > P7T.TAU * vb})
    np.savez(d / TM.VOLUME_NPZ, **z)
    (d / TM.VOLUME_JSON).write_text(json.dumps({'kind': 'msre volume record',
                                                'phase': 'TFM-MSRE P1', 'pass': True}))
    monkeypatch.setattr(TM, 'VOLUME_PINS', {TM.VOLUME_JSON: sha256(d / TM.VOLUME_JSON),
                                            TM.VOLUME_NPZ: sha256(d / TM.VOLUME_NPZ)})
    with pytest.raises(ValueError, match=r'volume record: fueled C2 bin\(s\) \[2\] have V11 = 0'):
        TM._dc_volumes(d)


# ================================================================== M9 (trigger z)

def test_salt_trigger_z_without_sigma():
    t = TM.salt_trigger({'D': 0.1, 'sigma_D': 0.0}, 1.0, 0.05)
    assert t['z'] is None and t['beyond_3_sigma'] is True and t['outcome'] == 'fires'
    t = TM.salt_trigger({'D': 0.0, 'sigma_D': 0.0}, 1.0, 0.05)
    assert t['z'] is None and t['beyond_3_sigma'] is False and t['outcome'] == 'does not fire'
    t = TM.salt_trigger({'D': 0.1}, 1.0, 0.05)
    assert t['z'] is None and t['beyond_3_sigma'] is False and t['outcome'] == 'unresolved'
    t = TM.salt_trigger({'D': 0.1, 'sigma_D': 0.02}, 1.0, 0.05)
    assert t['z'] == 0.1 / 0.02 and t['beyond_3_sigma'] is True


# ================================================================== M11, M12 (deck script)

def _deck():
    spec = importlib.util.spec_from_file_location('_msre_deck_c1_ocr01_s45', DECK_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _edited_c0(tmp: Path) -> Path:
    c0 = tmp / 'c0'
    shutil.copytree(C0, c0)
    with open(c0 / 'settings.xml', 'a') as f:
        f.write('<!-- edited -->\n')
    return c0


@pytest.mark.parametrize('kind', ['variant', 'c3'])
def test_check_with_an_edited_c0_writes_the_record_and_exits_1(tmp_path, kind, capsys):
    """M11: a salt-variant record (with --deck) and a c3 record, checked against
    an edited c0: exit 1, check.json (DK1 before and after false, settings.xml
    named, nothing else run, pass false) and manifest.json (its sha256) written
    (P5M8: the refusal raised, exit 2, no record)."""
    G = _deck()
    c0 = _edited_c0(tmp_path)
    if kind == 'variant':
        rec = {'kind': G.VARIANT_KIND, 'version': G.VARIANT_VERSION, 'variant': 'c2-sa'}
        want_kind = G.VARIANT_CHECK_KIND
    else:
        rec = {'kind': G.C3_KIND, 'version': G.C3_VERSION, 'variant': 'c3'}
        want_kind = G.C3_CHECK_KIND
    rp = tmp_path / 'corrections.json'
    rp.write_text(json.dumps(rec))
    work = tmp_path / '00runs' / 'check'
    rc = G.main(['check', '--record', str(rp), '--c0', str(c0), '--deck', str(C3),
                 '--check-dir', str(work)])
    err = capsys.readouterr()
    assert rc == 1, err
    assert sorted(p.name for p in work.iterdir()) == ['check.json', 'manifest.json']
    chk = json.loads((work / 'check.json').read_text())
    assert chk['kind'] == want_kind and chk['pass'] is False
    for k in ('DK1_before', 'DK1_after'):
        assert chk[k]['pass'] is False and chk[k]['mismatch'] == ['settings.xml'], k
    assert chk['verdicts'] == {'DK1': False} and chk['checks_run'] == ['DK1']
    assert 'regeneration' not in chk and 'SV' not in chk
    assert chk['record']['sha256'] == sha256(rp)
    man = json.loads((work / 'manifest.json').read_text())
    assert man['kind'] == want_kind + ' manifest' and man['pass'] is False
    assert man['check_sha256'] == sha256(work / 'check.json')
    assert man['verdicts'] == {'DK1': False}


def test_generate_variant_refuses_a_non_empty_record_dir(tmp_path, capsys):
    """M12: --record-dir holding any file is refused (exit 2) before the deck is
    built: no --out, no record, the file untouched (P5M9: only corrections.json
    and manifest.json were refused)."""
    G = _deck()
    base = tmp_path / '00runs'
    rdir = base / 'rec'
    rdir.mkdir(parents=True)
    (rdir / 'note.txt').write_text('keep\n')
    out = base / 'deck'
    rc = G.main(['generate', '--variant', 'c2-sa', '--out', str(out), '--record-dir', str(rdir)])
    err = capsys.readouterr().err
    assert rc == 2 and 'exists and is not empty' in err, err
    assert not out.exists()
    assert sorted(p.name for p in rdir.iterdir()) == ['note.txt']
    assert (rdir / 'note.txt').read_text() == 'keep\n'


@pytest.mark.skipif(not HAVE_OPENMC, reason='the generator needs the openmc Python package')
def test_generate_variant_accepts_an_existing_empty_record_dir(tmp_path):
    """M12: an existing empty --record-dir is accepted: the c2-sa deck is c3's
    bytes (Q70) and the record the P11a record of record (100e576c)."""
    G = _deck()
    base = tmp_path / '00runs'
    rdir = base / 'rec'
    rdir.mkdir(parents=True)
    out = base / 'deck'
    assert G.main(['generate', '--variant', 'c2-sa', '--out', str(out), '--record-dir',
                   str(rdir)]) == 0
    assert sha256(rdir / 'corrections.json') == SA_RECORD_SHA256
    for n in DECK_FILES:
        assert (out / n).read_bytes() == (C3 / n).read_bytes(), n
    assert sorted(p.name for p in rdir.iterdir()) == ['corrections.json', 'manifest.json']



# ================================================================== REV-7d41d3e-01 (M4, M5)

def test_tk4_definition_states_both_edge_rules():
    """M4: the TK4 record's definition carries SITE_BIN_RULE (the tool's rule and
    OpenMC's, differing only on a grid line), on test_tfm_msre_p10a's model kernel
    (verifier mutant V14)."""
    P10 = importlib.import_module('test_tfm_msre_p10a')
    kern, ea, eb = P10.small_kernel()
    d = P10._checks(kern, ea, eb)['TK4']['definition']
    assert d.endswith('edge rules: ' + TM.SITE_BIN_RULE)
    for words in ('searchsorted side right', 'interior edge goes to the lower bin',
                  'only for a coordinate on a grid line'):
        assert words in d, words


def test_tk_run_records_the_memory_rule_and_does_not_refuse(tmp_path, monkeypatch):
    """M5 (A4.6): _tk_run with OpenMC and its checks stubbed and a peak RSS of
    2e10 bytes (above 1.6e10): exit 0, the run record written with
    within_limit false and the rule text "recorded; above, the operator stops
    (the tool does not refuse)" (verifier mutant V15)."""
    from types import SimpleNamespace
    written = {}
    want = {'stub': 'build'}
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', TM.RUN_THREADS)
    for name, fn in {
            '_host_record': lambda: {}, 'interpreter_record': lambda: {},
            '_tree_record': lambda a: {'msrnoise_under_tree': True, 'msrnoise_file': 'stub'},
            '_tool_record_p2': lambda: {}, 'spec_deck': lambda s: 'c2',
            '_c3_label': lambda obj, label: obj,
            'spec_build': lambda s: (TM.C.NECLUSTER_BUILD_NAME, want),
            'runtime_libraries': lambda b: {'ok': True},
            'preflight_cluster': lambda *a, **k: {'pass': True},
            'data_files_hash': lambda *a: {},
            '_finalize_log': lambda p, lab: {'replaced': 0},
            '_scrub_identity_file': lambda p: {}, '_scan_log': lambda p: {},
            '_write_json_run': lambda p, obj: written.update({Path(p).name: obj})}.items():
        monkeypatch.setattr(TM, name, fn)
    monkeypatch.setattr(TM.C, 'prerun_check', lambda rd, b, e: (
        {'path': '/stub/openmc'}, {'pass': True, 'cross_sections': {'path': '/stub/xs.xml'}}))
    monkeypatch.setattr(TM.C, 'binary_values', lambda b: want)
    monkeypatch.setattr(TM.B, 'run', lambda *a: None)
    rss = 2.0e10
    monkeypatch.setattr(TM, 'resource', SimpleNamespace(
        RUSAGE_CHILDREN=-1, getrusage=lambda who: SimpleNamespace(ru_maxrss=rss / 1024)))
    args = SimpleNamespace(openmc_binary='/stub/openmc', cap_s=None, preflight_wait_s=0.0)
    spec = {'budget_name': 'stub', 'of_record': False, 'expected_build': want}
    rc = TM._tk_run(args, tmp_path, spec, {'site': 'necluster', 'site_label': 'necluster worker 0'})
    assert rc == 0
    mem = written[TM.TK_RUN_JSON]['memory']
    assert mem['peak_rss_bytes'] == rss and mem['limit_bytes'] == 1.6e10
    assert mem['within_limit'] is False
    assert mem['rule'] == ("A4.6: the pilot's peak RSS against 16 GB (1.6e10 bytes); recorded; "
                           "above, the operator stops (the tool does not refuse)")
