"""TASK-20261025-07 phase RD2a (level d at R = 1024 replicates per SNR): the options
``--replicates R`` and ``--first-replicate R0`` of ``closed-loop`` and ``closed-loop-summary``,
the summary's ``--chunk-records`` and partial overlap (``--overlap-chunk``), the readings block
``subset_r64`` and the new ``readings_scatter.json`` (card, addendum 2026-11-26, sections A and B;
OQ-G1..OQ-G6 at their defaults).

Independence: every reference here is the test author's own. Seeds: replicate r in [R0, R0 + R)
is ``SeedSequence(e).spawn(R0 + R)[r].spawn(2)``, compared by entropy, spawn key and generated
state; child r of a root has spawn key (r,), its two children (r, 0) and (r, 1), so the first 64
children of ``spawn(1024)`` are those of ``spawn(64)`` (nesting, A.2). The D2 bound is the
two-sided Sidak t quantile, m = 5, family 0.05, df R - 1 (scipy; df R moves the sixth decimal
at both sizes). The scatter of ``docs/VOID_NOISE.md`` (level d, supplementary): per replicate
sd(ddof 1)/mean of V/alpha0 over n = 1..k, k = 3, 4, 5, V/alpha0 = |G_e|/|G_P(VF_ref)| x
VF_ref/alpha0, the median over the replicates; E2 over every replicate, E1 (|G| = sqrt(E1)) over
the replicates with E1 >= 0 at every n <= k. The synthetic runs reuse the RD module's builders
(``tests/test_msre_void_replication_rd.py``) at R = 64 and an own builder at R = 1024.

- RD2-T1  admitted (R, R0) = (64, 0), (1024, 0); every other pair exits 2 (both subcommands).
- RD2-T2  the plan at R = 1024 (2050 units, ids r{r:02d}, the studies' entropies), its chunks.
- RD2-T3  seeds at R = 1024 and their nesting; the seed record's spawn text; the OQ-G1 (b) path
          of the code (R0 = 64) with the admitted set widened by monkeypatch.
- RD2-T4  the D2 bound table and df R - 1.
- RD2-T5  a synthetic R = 1024 summary through 32 chunk records: completeness over 2050, D2 at
          2.573542 (a t of 2.61 fails here and passes at R = 64), subset_r64 against own code
          and against an R = 64 evaluation of r < 64, readings_scatter against own code.
- RD2-T6  defaults: summary.json and readings.json keys as before RD2; readings_scatter.json.
- RD2-T7  --chunk-records: accepted sets, and missing, doubled, foreign, shifted, R-mismatched
          chunks and --driver-record beside them exit 2.
- RD2-T8  the partial overlap: per unit within 1e-9 relative (gp included), the five t with the
          overlap substituted within 1e-6 absolute, another chunk than the named one exits 2.
- RD2-T9  closed-loop --cells 64 --replicates 1024 on two units r = 64, 65 (seed records and the
          driver), and _rd_execute at R = 1024 against own records for r = 64 and r = 1023.
- RD2-T10 the record (skips without 00runs/void/2026-11-13/rd-closed-loop/): own scatter gives
          K3 (0.089, 0.126, 0.185 / 0.235, 0.349, 0.442; E1 drops 12, 33, 45 at SNR 1), and
          the summary rerun writes those values and the record's readings.json bytes.
- RD2-T11 opt-in (MSRNOISE_RD2_FULL=1): the partial overlap of chunk 0/32 at R = 1024.
- RD2-T12 (RD2a-fix) unit_count = the plan length (2 + 2R; 13) in every chunk: the R = 1024
          smoke of RD2-T9 checks unit_count 2050 on the real driver, and the synthetic chunk
          drivers of RD2-T5/T7 carry the plan length (retargeted from the per-chunk count).
          The rest of RD2-T12 lives in tests/test_msre_void_replication_rd2_private.py, which is
          not released.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import test_msre_void_replication_rd as RDT
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'msre_void_replication.py'
CL_CFG = ROOT / 'configs' / 'void' / 'msre_void_closed_loop.yaml'

_spec = importlib.util.spec_from_file_location('msre_void_replication_rd2_under_test', SCRIPT)
R = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = R
_spec.loader.exec_module(R)

# --- the card's settings (RD2 A, B), written here independently ---------------------------
BOUND = {64: 2.648467, 1024: 2.573542}
ADMITTED = ((64, 0), (1024, 0))
STUDIES = ((10.0, 2026111201), (1.0, 2026111203))
SNR_ID = {10.0: '10', 1.0: '1'}
A_V, P0, ALPHA0, VF_REF = 0.18, 19.696, 4.5e-4, 6.4e-4
HN = (1, 2, 3, 4, 5, 6)
D2_KEYS = ('Re_E2', 'Im_E2', 'Re_E3', 'Im_E3', 'E1_line')
#: max |t| 2.61 lies between the two bounds (0.036 above 2.573542, 0.038 below 2.648467)
D2_MID = dict(Re_E2=0.5, Im_E2=-1.2, Re_E3=1.7, Im_E3=-0.3, E1_line=-2.61)
COMMIT, TREE = RDT.COMMIT, RDT.TREE


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def own_sidak(df: int) -> float:
    from scipy import stats
    a1 = 1.0 - (1.0 - 0.05) ** (1.0 / 5.0)
    return float(stats.t.ppf(1.0 - a1 / 2.0, df))


def own_kids(seed: int, n: int, r: int):
    """SeedSequence(seed).spawn(n)[r].spawn(2), each child spawned once."""
    return np.random.SeedSequence(seed).spawn(n)[r].spawn(2)


def same_ss(a, b) -> bool:
    return (a.entropy == b.entropy and tuple(a.spawn_key) == tuple(b.spawn_key) and
            np.array_equal(a.generate_state(4), b.generate_state(4)))


def spawn_text(seed, r, n):
    return f'SeedSequence({seed}).spawn({n})[{r}].spawn(2)'


def own_scatter(rows_by_r, Kabs, k, est):
    """(median sd/mean, n_used, n_dropped) over replicates; rows_by_r: (R, 6) arrays of est."""
    a = np.asarray(rows_by_r)[:, :k]
    gref = (A_V * VF_REF / P0) * Kabs[:k]
    if est == 'E1':
        v = a.real
        keep = np.all(v >= 0, axis=1)
        mod = np.sqrt(v[keep])
    else:
        keep = np.ones(a.shape[0], bool)
        mod = np.abs(a)
    vr = mod / gref * VF_REF / ALPHA0
    ratio = vr.std(axis=1, ddof=1) / vr.mean(axis=1)
    return float(np.median(ratio)), int(keep.sum()), int((~keep).sum())


# ===========================================================================
# RD2-T1  admitted (R, R0)
# ===========================================================================
@pytest.mark.parametrize('pair', ADMITTED)
def test_admitted_pairs(pair):
    assert R.rd_replicates(*pair) == pair
    assert len(R.rd_plan(*pair)) == 2 + 2 * pair[0]


REFUSED_PAIRS = [(1024, 64), (64, 64), (64, 1), (1024, 1), (128, 0), (63, 0), (65, 0),
                 (1023, 0), (0, 0), (2048, 0), (64, -1)]


@pytest.mark.parametrize('pair', REFUSED_PAIRS)
def test_other_pairs_are_invalid(pair):
    """(1024, 64) is OQ-G1 (b), not ruled; under (a) it is refused like any other (M12)."""
    with pytest.raises(R.UsageError):
        R.rd_replicates(*pair)
    with pytest.raises(R.UsageError):
        R.rd_plan(*pair)


@pytest.fixture
def cl_env(monkeypatch):
    for name in R.RC_SIX_THREAD_VARS + ('PYTHONDONTWRITEBYTECODE',):
        monkeypatch.setenv(name, os.environ.get(name, '1'))
    monkeypatch.setattr(sys, 'dont_write_bytecode', sys.dont_write_bytecode)
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL', 'NOISEDT_GW_PROCS'):
        monkeypatch.delenv(k, raising=False)


class _Stop(Exception):
    pass


@pytest.mark.parametrize('pair', [(1024, 64), (128, 0), (64, 1)])
def test_cli_closed_loop_refuses_a_pair(tmp_path, cl_env, monkeypatch, pair):
    """Exit 2 before G_P is computed and before the output directory exists (M12)."""
    seen = []

    def fake_gp(*a):
        seen.append(1)
        raise _Stop()
    monkeypatch.setattr(R, '_rd_gp', fake_gp)
    out = tmp_path / '00runs' / 'cl'
    assert R.main(['closed-loop', '--cells', '64', '--host-label', 'owl', '--chunk', '0/2050',
                   '--replicates', str(pair[0]), '--first-replicate', str(pair[1]),
                   '--output-dir', str(out)]) == 2
    assert not seen and not out.exists()


def test_cli_closed_loop_admits_r1024(tmp_path, cl_env, monkeypatch):
    """The same command at (1024, 0) reaches the G_P stage (stopped there)."""
    seen = []

    def fake_gp(mc, lc, M):
        seen.append(M)
        raise _Stop()
    monkeypatch.setattr(R, '_rd_gp', fake_gp)
    monkeypatch.setattr(R._p5c(), '_import_record', lambda: dict(msrnoise_from_tree_src=True))
    assert R.main(['closed-loop', '--cells', '64', '--host-label', 'owl', '--chunk', '0/2050',
                   '--replicates', '1024', '--output-dir',
                   str(tmp_path / '00runs' / 'cl')]) == 2
    assert seen == [64]


# ===========================================================================
# RD2-T2  the plan at R = 1024 and its chunks
# ===========================================================================
def test_plan_r1024():
    plan = R.rd_plan(1024, 0)
    ids = [u['id'] for u in plan]
    assert len(plan) == 2050 and ids[:2] == ['gp', 'd1'] and len(set(ids)) == 2050
    assert ids[2:] == [f'snr{SNR_ID[s]}__r{r:02d}' for s, _ in STUDIES for r in range(1024)]
    assert ids[2] == 'snr10__r00' and ids[66] == 'snr10__r64' and ids[1025] == 'snr10__r1023'
    assert ids[-1] == 'snr1__r1023'
    for u in plan[2:]:
        assert u['kind'] == 'rep' and u['seed'] == dict(STUDIES)[u['snr']]     # no fresh entropy
        assert u['id'] == f'snr{SNR_ID[u["snr"]]}__r{u["r"]:02d}'
    # the R = 64 plan is the r < 64 part, unit for unit, and the default
    p64 = R.rd_plan()
    assert p64 == R.rd_plan(64, 0) and len(p64) == 130
    assert [u for u in plan if u['kind'] != 'rep' or u['r'] < 64] == p64


def test_chunks_r1024():
    plan = R.rd_plan(1024, 0)
    sizes = [len(R.chunk_units(plan, f'{i}/32')[0]) for i in range(32)]
    assert sizes[:2] == [65, 65] and set(sizes[2:]) == {64} and sum(sizes) == 2050
    c0 = [u['id'] for u in R.chunk_units(plan, '0/32')[0]]
    assert c0 == ['gp', 'd1'] + [f'snr10__r{r:02d}' for r in range(63)]
    c31 = [u['id'] for u in R.chunk_units(plan, '31/32')[0]]
    assert c31 == [f'snr1__r{r:02d}' for r in range(960, 1024)]


# ===========================================================================
# RD2-T3  seeds
# ===========================================================================
@pytest.mark.parametrize('seed', [2026111201, 2026111203])
def test_seeds_r1024_and_nesting(seed):
    k1024 = np.random.SeedSequence(seed).spawn(1024)
    k64 = np.random.SeedSequence(seed).spawn(64)
    for r in range(64):                                   # A.2: the record's 64 inside
        a, b = k1024[r].spawn(2), k64[r].spawn(2)
        assert same_ss(a[0], b[0]) and same_ss(a[1], b[1])
        got = R.rd_seeds(seed, r, 1024, 0)
        assert same_ss(got[0], a[0]) and same_ss(got[1], a[1]), r
    for r in (64, 65, 511, 1000, 1023):
        st, sn = R.rd_seeds(seed, r, 1024, 0)
        ot, on = own_kids(seed, 1024, r)
        assert same_ss(st, ot) and same_ss(sn, on), r
        assert tuple(st.spawn_key) == (r, 0) and tuple(sn.spawn_key) == (r, 1)
        assert st.entropy == seed
    for r in (-1, 1024, 2000):
        with pytest.raises(ValueError):
            R.rd_seeds(seed, r, 1024, 0)
    with pytest.raises(ValueError):
        R.rd_seeds(seed, 64, 64, 0)


def test_seed_formula_with_a_first_replicate():
    """The card's formula at R0 = 64: spawn(R0 + R)[r], r in [64, 1088), not spawn(R)[r - R0]
    (M1; the pair is not admitted, the function's formula is the card's)."""
    seed = 2026111203
    for r in (64, 100, 1087):
        st, sn = R.rd_seeds(seed, r, 1024, 64)
        ot, on = own_kids(seed, 1088, r)
        assert same_ss(st, ot) and same_ss(sn, on) and tuple(st.spawn_key) == (r, 0)
    with pytest.raises(ValueError):
        R.rd_seeds(seed, 63, 1024, 64)


def test_seed_record_names_the_spawn():
    """Unit manifests at R = 1024 say spawn(1024) (M17), at the default spawn(64)."""
    for snr, seed in STUDIES:
        for r, n in ((5, 64), (5, 1024), (700, 1024)):
            u = dict(id=f'snr{SNR_ID[snr]}__r{r:02d}', kind='rep', snr=snr, seed=seed, r=r)
            sr = R._rd_seed_record(u, n, 0)
            assert sr['spawn'] == spawn_text(seed, r, n)
            assert sr['entropy'] == seed and sr['replicate'] == r
            assert sr['test_spawn_key'] == [r, 0] and sr['notest_spawn_key'] == [r, 1]
    assert R._rd_seed_record(dict(id='gp', kind='gp'), 1024, 0) is None
    u = dict(id='snr10__r05', kind='rep', snr=10.0, seed=2026111201, r=5)
    assert R._rd_seed_record(u)['spawn'] == spawn_text(2026111201, 5, 64)


def test_oqg1b_path(monkeypatch):
    """Should OQ-G1 (b) be ruled, (1024, 64) gives r = 64..1087 from spawn(1088) (M22, M1)."""
    monkeypatch.setattr(R, 'RD_ADMITTED', ADMITTED + ((1024, 64),))
    plan = R.rd_plan(1024, 64)
    reps = [u for u in plan if u['kind'] == 'rep']
    assert len(plan) == 2050
    assert [u['r'] for u in reps] == list(range(64, 1088)) * 2
    assert reps[0]['id'] == 'snr10__r64' and reps[-1]['id'] == 'snr1__r1087'
    sr = R._rd_seed_record(reps[-1], 1024, 64)
    assert sr['spawn'] == spawn_text(2026111203, 1087, 1088)
    assert sr['test_spawn_key'] == [1087, 0]


def test_completeness_judges_the_spawn_text():
    """At R = 64 a unit whose record says spawn(1024) (another run's) is refused (M17)."""
    runs = RDT.synth_runs()
    for rid, r in runs.items():
        u = r['meta']['unit']
        if u['kind'] == 'rep':
            r['meta']['seeds']['spawn'] = spawn_text(u['seed'], u['r'], 64)
    rc = RDT.synth_rc(np.asarray(runs['gp']['arrays']['K_rho']))
    ev = R.rd_evaluate(runs, RDT.CL, RDT.LOADED, RDT.synth_driver(), rc)
    assert ev['checks']['completeness']['passed']
    runs['snr1__r07']['meta']['seeds']['spawn'] = spawn_text(2026111203, 7, 1024)
    ev = R.rd_evaluate(runs, RDT.CL, RDT.LOADED, RDT.synth_driver(), rc)
    assert not ev['checks']['completeness']['passed']


# ===========================================================================
# RD2-T4  the D2 bound table
# ===========================================================================
def test_d2_bound_table():
    assert R.RD_D2_SIDAK == BOUND and R.D2_SIDAK == BOUND[64]
    for n, b in BOUND.items():
        q = own_sidak(n - 1)
        assert abs(q - b) <= 5e-7 and round(q, 6) == b, n
        assert round(own_sidak(n), 6) != b, n            # df R is not the table (M4)


def _designed(t_target, rng, scale, n):
    z = rng.standard_normal(n)
    z = z - z.mean()
    return z * scale + t_target * (z * scale).std(ddof=1) / math.sqrt(n)


def test_d2_mid_design_passes_at_r64():
    """The same max |t| 2.61 passes under R = 64's bound (the contrast to RD2-T5)."""
    runs = RDT.synth_runs(d2=D2_MID)
    ev = R.rd_evaluate(runs, RDT.CL, RDT.LOADED, RDT.synth_driver(),
                       RDT.synth_rc(np.asarray(runs['gp']['arrays']['K_rho'])))
    d2 = ev['checks']['D2']
    assert abs(d2['max_abs_t'] - 2.61) <= 1e-9 and d2['passed'] and d2['bound'] == BOUND[64]
    assert 'df 63' in d2['definition'] and d2['R'] == 64


# ===========================================================================
# RD2-T5  a synthetic R = 1024 summary through 32 chunk records
# ===========================================================================
def synth_reps_n(G, snr, n, d2=None, seed=0):
    """n replicate arrays as RDT.synth_reps, vectorized; with d2 the n = 1 deviations have the
    given t exactly."""
    rng = np.random.default_rng(5000 + seed)
    hn = np.asarray(HN, float)
    g6 = np.asarray(G[:6])
    lp = RDT.line_power(hn)
    sd = 0.05 if snr == 10.0 else 0.8
    e2 = g6 * (1 + sd * (rng.standard_normal((n, 6)) + 1j * rng.standard_normal((n, 6))))
    e3 = g6 * (1 + sd * (rng.standard_normal((n, 6)) + 1j * rng.standard_normal((n, 6))))
    dn = np.abs(g6) ** 2 * lp * (1 + 2 * sd * rng.standard_normal((n, 6)))
    LP = lp * (1 + 1e-3 * rng.standard_normal((n, 6)))
    if d2 is not None:
        g1 = g6[0]
        sig = abs(g1) ** 2 * RDT.A ** 2 / (2 * math.pi ** 2)
        e2[:, 0] = g1 + _designed(d2['Re_E2'], rng, 1e-4, n) + \
            1j * _designed(d2['Im_E2'], rng, 1e-4, n)
        e3[:, 0] = g1 + _designed(d2['Re_E3'], rng, 1e-4, n) + \
            1j * _designed(d2['Im_E3'], rng, 1e-4, n)
        dn[:, 0] = sig + _designed(d2['E1_line'], rng, 4e-9, n)
    coh = rng.uniform(0.05, 0.99, (n, 6))
    sb = np.asarray(RDT.own_sb(G[0], snr))
    return [dict(E1=dn[r] / LP[r], E2=e2[r], E3=e3[r], delta_N=dn[r], L_P=LP[r],
                 coherence=coh[r], S_b=sb, snr=np.asarray(snr)) for r in range(n)]


def synth_runs_n(n, K, d2=None, pins_sha=None):
    G = RDT.g_true_of(K)
    runs = {}
    for u in (dict(id='gp', kind='gp'), dict(id='d1', kind='d1')):
        arrays = RDT.synth_gp(K) if u['kind'] == 'gp' else \
            RDT.own_estimates(RDT.own_signal(G), np.zeros((2, RDT.N)))
        runs[u['id']] = dict(meta=RDT._meta(u), arrays=arrays, manifest_sha256='m')
    for snr, seed in STUDIES:
        reps = synth_reps_n(G, snr, n, d2 if snr == 10.0 else None, seed=int(snr))
        for r in range(n):
            u = dict(id=f'snr{SNR_ID[snr]}__r{r:02d}', kind='rep', snr=snr, seed=seed, r=r)
            m = RDT._meta(u)
            m['seeds']['spawn'] = spawn_text(seed, r, n)
            runs[u['id']] = dict(meta=m, arrays=reps[r], manifest_sha256='m')
    if pins_sha is not None:
        for r in runs.values():
            r['meta']['pins']['closed_loop_config']['sha256'] = pins_sha
    return runs


def _base_setup(base: Path):
    """An own RC record and a config copy pinned to it (as the RD module's cli_setup)."""
    rc = base / 'rc'
    rc.mkdir(parents=True)
    K = RDT.synth_K()
    s = RDT.synth_rc(K)
    np.savez(rc / 'result.npz', **s['arrays'])
    (rc / 'manifest.json').write_text('{"record": "own"}\n')
    text = CL_CFG.read_text()
    old = yaml.safe_load(text)['rc_record']
    text = text.replace(old['result_sha256'], _sha(rc / 'result.npz'))
    text = text.replace(old['manifest_sha256'], _sha(rc / 'manifest.json'))
    cfg = base / 'closed_loop.yaml'
    cfg.write_text(text)
    return dict(base=base, rc=rc, cfg=cfg, K=K)


def _driver(n_rep, chunk, units, **kw):
    d = dict(RDT.synth_driver(), record='rd-closed-loop-driver', chunk=chunk, units=units,
             unit_count=2 + 2 * n_rep, replicates=n_rep, first_replicate=0, smoke=False,
             mesh_M=4096)
    d.update(kw)
    return d


def _chunk_records(d: Path, n_rep, N, edit=None, gateway=False):
    """One record per chunk i/N of the plan at (n_rep, 0); edit(i, rec) may change one."""
    d.mkdir(parents=True)
    plan = R.rd_plan(n_rep, 0)
    files = []
    for i in range(N):
        ids = [u['id'] for u in R.chunk_units(plan, f'{i}/{N}')[0]]
        rec = _driver(n_rep, f'{i}/{N}', ids)
        if gateway:
            rec = dict(record='farm-chunk-manifest', driver=rec, worker='necluster worker 0',
                       env_h8='49819ede', kernel_asked='haswell', kernel_probed='Haswell',
                       sha='s', tree=TREE, chunk_index=i, chunks=N)
        if edit is not None:
            rec = edit(i, rec) or rec
        f = d / f'chunk-{i:02d}.json'
        f.write_text(json.dumps(rec, indent=1))
        files.append(f)
    return files


def _summary(cs, runs_dir, out, *extra):
    return R.main(['closed-loop-summary', '--config', str(cs['cfg']), '--runs', str(runs_dir),
                   '--rc-record', str(cs['rc']), '--output-dir', str(out), *extra])


@pytest.fixture(scope='module')
def run1024(tmp_path_factory):
    base = tmp_path_factory.mktemp('rd2-1024') / '00runs'
    cs = _base_setup(base)
    runs = synth_runs_n(1024, cs['K'], d2=D2_MID, pins_sha=_sha(cs['cfg']))
    RDT._write_runs(base / 'runs', runs, None)
    files = _chunk_records(base / 'chunks', 1024, 32)
    out = base / 'summary'
    code = _summary(cs, base / 'runs', out, '--replicates', '1024', '--chunk-records',
                    *map(str, files))
    load = (lambda name: json.loads((out / name).read_text())) if out.is_dir() else None
    return dict(cs=cs, runs=runs, files=files, code=code, out=out,
                summ=load and load('summary.json'), readings=load and load('readings.json'),
                scatter=load and load('readings_scatter.json'),
                manifest=load and load('manifest.json'))


def test_r1024_summary_completeness(run1024):
    assert run1024['code'] == 1                       # D2 fails by design, nothing else
    c = run1024['summ']['checks']
    assert c['completeness']['passed'] and c['completeness']['n_planned'] == 2050   # M5
    assert c['completeness']['missing_units'] == [] == c['completeness']['unplanned_units']
    assert c['rc_identity']['passed'] and c['D1']['passed']
    s = run1024['summ']
    assert s['settings']['R'] == 1024 and s['settings']['first_replicate'] == 0
    assert s['driver'] is None and [d['chunk'] for d in s['chunk_records']] == \
        [f'{i}/32' for i in range(32)]
    man = run1024['manifest']
    assert man['replicates'] == 1024 and man['first_replicate'] == 0
    assert man['checks'] == dict(completeness=True, rc_identity=True, D1=True, D2=False)
    assert sorted(man['artifacts']) == ['readings.json', 'readings_scatter.json', 'summary.json']
    for name, sha in man['artifacts'].items():
        assert _sha(run1024['out'] / name) == sha
    assert [c['chunk'] for c in man['chunk_records']] == [f'{i}/32' for i in range(32)]


def test_r1024_d2(run1024):
    """Bound 2.573542 (M3), df 1023 (M4), n = 1024; own t over the 1024 replicates."""
    d2 = run1024['summ']['checks']['D2']
    assert d2['bound'] == BOUND[1024] and d2['R'] == 1024 and not d2['passed']
    assert 'df 1023' in d2['definition'] and 'df 63' not in d2['definition']
    assert abs(d2['max_abs_t'] - 2.61) <= 1e-9
    runs = run1024['runs']
    g1 = RDT.g_true_of(run1024['cs']['K'])[0]
    ids = [f'snr10__r{r:02d}' for r in range(1024)]
    E2 = np.asarray([runs[i]['arrays']['E2'][0] for i in ids])
    E3 = np.asarray([runs[i]['arrays']['E3'][0] for i in ids])
    dn = np.asarray([runs[i]['arrays']['delta_N'][0] for i in ids])
    sig = abs(g1) ** 2 * RDT.A ** 2 / (2 * math.pi ** 2)
    own = dict(Re_E2=RDT.own_t((E2 - g1).real), Im_E2=RDT.own_t((E2 - g1).imag),
               Re_E3=RDT.own_t((E3 - g1).real), Im_E3=RDT.own_t((E3 - g1).imag),
               E1_line=RDT.own_t(dn - sig))
    for k, v in own.items():
        assert abs(d2['statistics'][k]['t'] - v) <= 1e-12 * max(1, abs(v)), k
        assert abs(v - D2_MID[k]) <= 1e-9 and d2['statistics'][k]['n'] == 1024, k
    assert run1024['readings']['readings']['d2_t'] == {k: d2['statistics'][k]['t'] for k in own}


def test_r1024_subset_r64(run1024):
    """D3 and d2_t over r < 64 alone (M9: r <= 64), own t and an R = 64 evaluation of them."""
    rd = run1024['readings']['readings']
    assert sorted(rd) == ['D3', 'd2_t', 'subset_r64']
    sub = rd['subset_r64']
    assert sub['R'] == 64
    runs = run1024['runs']
    g1 = RDT.g_true_of(run1024['cs']['K'])[0]
    ids = [f'snr10__r{r:02d}' for r in range(64)]
    E2 = np.asarray([runs[i]['arrays']['E2'][0] for i in ids])
    E3 = np.asarray([runs[i]['arrays']['E3'][0] for i in ids])
    dn = np.asarray([runs[i]['arrays']['delta_N'][0] for i in ids])
    sig = abs(g1) ** 2 * RDT.A ** 2 / (2 * math.pi ** 2)
    own = dict(Re_E2=RDT.own_t((E2 - g1).real), Im_E2=RDT.own_t((E2 - g1).imag),
               Re_E3=RDT.own_t((E3 - g1).real), Im_E3=RDT.own_t((E3 - g1).imag),
               E1_line=RDT.own_t(dn - sig))
    assert set(sub['d2_t']) == set(D2_KEYS)
    for k, v in own.items():
        assert abs(sub['d2_t'][k] - v) <= 1e-12 * max(1, abs(v)), k
    # an R = 64 evaluation of the r < 64 units gives the same D3 (json-equal)
    keep = {rid: r for rid, r in runs.items()
            if r['meta']['unit']['kind'] != 'rep' or r['meta']['unit']['r'] < 64}
    ev = R.rd_evaluate(keep, RDT.CL, RDT.LOADED, RDT.synth_driver(),
                       RDT.synth_rc(run1024['cs']['K']))
    want = json.loads(json.dumps(ev['readings']['D3'], sort_keys=True, default=float))
    assert sub['D3'] == want
    assert json.loads(json.dumps(ev['readings']['d2_t'], default=float)) == sub['d2_t']
    # own: the SNR 1 E1 n_used at n = 1 over r < 64, and the E2 mean at n = 1
    s1 = sub['D3']['studies']['snr1']
    e1 = np.asarray([runs[f'snr1__r{r:02d}']['arrays']['E1'][0] for r in range(64)])
    assert s1['E1'][0]['n_used'] == int((e1 >= 0).sum()) < 64
    K = run1024['cs']['K']
    e2 = np.abs([runs[f'snr10__r{r:02d}']['arrays']['E2'][0] for r in range(64)])
    vr = e2 / abs((A_V * VF_REF / P0) * K[0]) * VF_REF / ALPHA0
    assert RDT.rel(sub['D3']['studies']['snr10']['E2'][0]['void_over_alpha0_mean'],
                   float(vr.mean())) <= 1e-12


def _check_scatter(sc, runs, K, n_rep):
    assert sc['record'] == 'rd-readings-scatter' and sc['R'] == n_rep
    assert sc['first_replicate'] == 0
    Kabs = np.abs(np.asarray(K)[:6])
    drops = {}
    for snr, seed in STUDIES:
        st = sc['scatter']['studies'][f'snr{SNR_ID[snr]}']
        assert st['seed'] == seed and st['R'] == n_rep
        for e in ('E2', 'E1'):
            rows = [np.asarray(runs[f'snr{SNR_ID[snr]}__r{r:02d}']['arrays'][e])
                    for r in range(n_rep)]
            assert [x['n_max'] for x in st[e]] == [3, 4, 5]
            for row in st[e]:
                k = row['n_max']
                med, used, dropped = own_scatter(rows, Kabs, k, e)
                assert row['harmonics'] == list(range(1, k + 1))
                assert row['n_used'] == used and row['n_dropped'] == dropped, (snr, e, k)
                assert used + dropped == n_rep
                assert RDT.rel(row['median_sd_over_mean'], med) <= 1e-12, (snr, e, k)
                drops[(snr, e, k)] = dropped
    return drops


def test_r1024_scatter(run1024):
    drops = _check_scatter(run1024['scatter'], run1024['runs'], run1024['cs']['K'], 1024)
    assert all(drops[(1.0, 'E1', k)] > 0 for k in (3, 4, 5))
    assert all(drops[(s, 'E2', k)] == 0 for s in (10.0, 1.0) for k in (3, 4, 5))


# ===========================================================================
# RD2-T6  defaults
# ===========================================================================
SUMMARY_KEYS = ['G_P', 'checks', 'driver', 'of_record', 'overlap', 'passed', 'record', 'runs',
                'schema', 'settings', 'stand_ins', 'task']
SETTINGS_KEYS = ['N', 'R', 'S_n', 'a_psi', 'band_hz', 'f0_cps', 'factor', 'fs_hz', 'mesh',
                 'n_harmonics', 'nperseg', 'power_MW', 'r_T', 'snr_bandwidth_cps', 'studies']
CHECK_KEYS = {'D1': ['coherence', 'definition', 'parts', 'passed'],
              'D2': ['G_P', 'R', 'bound', 'definition', 'harmonic', 'max_abs_t', 'passed',
                     'signal_line_power', 'snr', 'statistics'],
              'completeness': ['error_units', 'failures', 'missing_units', 'n_planned',
                               'passed', 'unplanned_units'],
              'rc_identity': ['definition', 'grid_equal', 'passed', 'rc_record', 'rows', 'tol',
                              'worst']}


@pytest.fixture(scope='module')
def r64(tmp_path_factory):
    """The RD synthetic runs at R = 64, a config pinned to an own RC record, written once."""
    base = tmp_path_factory.mktemp('rd2-64') / '00runs'
    cs = _base_setup(base)
    runs = RDT.synth_runs(cs['K'])
    for r in runs.values():
        r['meta']['pins']['closed_loop_config']['sha256'] = _sha(cs['cfg'])
    RDT._write_runs(base / 'runs', runs, _driver(64, '0/1', [u['id'] for u in R.rd_plan()]))
    out = base / 'default'
    code = _summary(cs, base / 'runs', out)
    return dict(cs=cs, runs=runs, dir=base / 'runs', base=base, default=out, code=code)


def test_defaults_add_no_key(r64):
    """At the defaults summary.json and readings.json keep RD's keys (M18: no subset_r64)."""
    assert r64['code'] == 0
    out = r64['default']
    assert sorted(p.name for p in out.iterdir()) == ['manifest.json', 'readings.json',
                                                     'readings_scatter.json', 'summary.json']
    s = json.loads((out / 'summary.json').read_text())
    assert sorted(s) == SUMMARY_KEYS and sorted(s['settings']) == SETTINGS_KEYS
    assert {k: sorted(v) for k, v in s['checks'].items()} == CHECK_KEYS
    assert s['settings']['R'] == 64 and s['checks']['completeness']['n_planned'] == 130
    assert s['checks']['D2']['bound'] == BOUND[64] and 'df 63' in s['checks']['D2']['definition']
    r = json.loads((out / 'readings.json').read_text())
    assert sorted(r) == ['readings', 'record', 'schema', 'task']
    assert sorted(r['readings']) == ['D3', 'd2_t']
    man = json.loads((out / 'manifest.json').read_text())
    assert man['replicates'] == 64 and man['first_replicate'] == 0
    assert man['chunk_records'] is None and man['overlap_chunk'] is None
    for name, sha in man['artifacts'].items():
        assert _sha(out / name) == sha


def test_default_scatter(r64):
    """readings_scatter.json at R = 64 against own code (M10 ddof 0, M19 drops)."""
    sc = json.loads((r64['default'] / 'readings_scatter.json').read_text())
    drops = _check_scatter(sc, r64['runs'], r64['cs']['K'], 64)
    assert all(drops[(1.0, 'E1', k)] > 0 for k in (3, 4, 5))
    assert drops[(1.0, 'E1', 3)] <= drops[(1.0, 'E1', 4)] <= drops[(1.0, 'E1', 5)]
    # ddof 0 would be off by a factor sqrt((k - 1)/k), far from the 1e-12 above
    row = sc['scatter']['studies']['snr10']['E2'][0]
    rows = [np.asarray(r64['runs'][f'snr10__r{r:02d}']['arrays']['E2']) for r in range(64)]
    med, _, _ = own_scatter(rows, np.abs(r64['cs']['K'][:6]), 3, 'E2')
    assert abs(row['median_sd_over_mean'] / med - 1) <= 1e-12


# ===========================================================================
# RD2-T7  --chunk-records
# ===========================================================================
def _cr(r64, tmp_path, *extra):
    out = tmp_path / '00runs' / 'out'
    return _summary(r64['cs'], r64['dir'], out, *extra), out


def test_chunk_records_accepted(r64, tmp_path):
    files = _chunk_records(tmp_path / 'c', 64, 2)
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files[::-1]))
    assert code == 0
    s = json.loads((out / 'summary.json').read_text())
    assert [d['chunk'] for d in s['chunk_records']] == ['0/2', '1/2'] and s['driver'] is None
    assert all(s['checks'][k]['passed'] for k in s['checks'])
    # the default readings are those of the driver-record run
    assert (out / 'readings.json').read_bytes() == (r64['default'] / 'readings.json').read_bytes()
    assert (out / 'readings_scatter.json').read_bytes() == \
        (r64['default'] / 'readings_scatter.json').read_bytes()


def test_chunk_records_gateway_manifests(r64, tmp_path):
    files = _chunk_records(tmp_path / 'c', 64, 3, gateway=True)
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files))
    assert code == 0
    s = json.loads((out / 'summary.json').read_text())
    assert [d['source'] for d in s['chunk_records']] == ['chunk-manifest.json'] * 3


def _shift(i, rec):
    """Chunk 0 gives its last unit to chunk 1: disjoint, the plan as union, blocks wrong."""
    if i == 0:
        rec['units'] = rec['units'][:-1]
    else:
        rec['units'] = [R.rd_plan()[64]['id']] + rec['units']
    # unit_count stays the plan length (RD2a-fix; it was the chunk's own count)


def _on(j, fn):
    def edit(i, rec):
        if i == j:
            fn(rec['driver'] if rec.get('record') == 'farm-chunk-manifest' else rec)
    return edit


CHUNK_REFUSALS = {
    'missing chunk (M6)': (dict(N=2), lambda fs: fs[:1]),
    'doubled chunk (M13)': (dict(N=2), lambda fs: [fs[0], fs[0], fs[1]]),
    'doubled, one missing (M13)': (dict(N=2), lambda fs: [fs[1], fs[1]]),
    'foreign commit (M14)': (dict(N=2, edit=_on(1, lambda r: r.update(commit='d' * 40))), None),
    'foreign tree (M14)': (dict(N=2, edit=_on(1, lambda r: r.update(tree='u' * 40))), None),
    'foreign kernel (M14)': (dict(N=2, edit=_on(0, lambda r: r.update(blas_kernel='Haswell'))),
                             None),
    'foreign h8 (M14)': (dict(N=2, gateway=True,
                              edit=lambda i, r: r.update(env_h8='10b9961a') if i else None),
                         None),
    'foreign probed kernel (M14)': (dict(N=2, gateway=True, edit=lambda i, r: r.update(
        kernel_probed='SkylakeX') if i else None), None),
    'no probed kernel': (dict(N=2, gateway=True, edit=lambda i, r: r.update(
        kernel_probed=None)), None),
    'gateway chunk differs': (dict(N=2, gateway=True, edit=lambda i, r: r.update(
        chunk_index=1 - i)), None),
    'shifted blocks (M15)': (dict(N=2, edit=_shift), None),
    'replicates of another R (M21)': (dict(N=2, edit=lambda i, r: r.update(replicates=1024)),
                                      None),
    'first replicate of another R0 (M21)': (dict(N=2, edit=lambda i, r: r.update(
        first_replicate=64)), None),
    'not a driver record': (dict(N=2, edit=_on(0, lambda r: r.update(record='rd-summary'))),
                            None),
    'no chunk': (dict(N=2, edit=_on(0, lambda r: r.pop('chunk'))), None),
    'smoke chunk': (dict(N=2, edit=_on(1, lambda r: r.update(smoke=True, mesh_M=64))), None),
}


@pytest.mark.parametrize('name', sorted(CHUNK_REFUSALS))
def test_chunk_records_refused(r64, tmp_path, name):
    kw, pick = CHUNK_REFUSALS[name]
    kw = dict(kw)
    N = kw.pop('N')
    files = _chunk_records(tmp_path / 'c', 64, N, **kw)
    if pick is not None:
        files = pick(files)
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files))
    assert code == 2 and not out.exists()


def test_chunk_records_with_a_driver_record(r64, tmp_path):
    """--chunk-records and --driver-record exclude each other (M16)."""
    files = _chunk_records(tmp_path / 'c', 64, 2)
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files), '--driver-record',
                    str(r64['dir'] / 'chunk-driver.json'))
    assert code == 2 and not out.exists()


def test_chunk_records_of_another_r(r64, tmp_path):
    """Records of the R = 64 plan under --replicates 1024: refused before any unit is read."""
    files = _chunk_records(tmp_path / 'c', 64, 2)
    code, out = _cr(r64, tmp_path, '--replicates', '1024', '--chunk-records', *map(str, files))
    assert code == 2 and not out.exists()


def test_chunk_records_absent_file(r64, tmp_path):
    files = _chunk_records(tmp_path / 'c', 64, 2)
    code, out = _cr(r64, tmp_path, '--chunk-records', str(files[0]),
                    str(tmp_path / 'c' / 'none.json'))
    assert code == 2 and not out.exists()


# ===========================================================================
# RD2-T8  the partial overlap
# ===========================================================================
def _overlap_dir(r64, d: Path, spec, edit=None, driver_chunk=None, gateway_index=None,
                 driver_kw=None):
    ids = [u['id'] for u in R.chunk_units(R.rd_plan(), spec)[0]]
    runs = {rid: copy.deepcopy(r64['runs'][rid]) for rid in ids}
    if edit is not None:
        edit(runs)
    drv = _driver(64, driver_chunk or spec, ids, host_label='other', **(driver_kw or {}))
    if gateway_index is not None:
        d.mkdir(parents=True)
        RDT._write_runs(d / 'outputs', runs, None)
        (d / 'chunk-manifest.json').write_text(json.dumps(dict(
            record='farm-chunk-manifest', driver=drv, worker='owl', env_h8='49819ede',
            kernel_asked='haswell', kernel_probed='Haswell', chunk_index=gateway_index,
            chunks=int(spec.split('/')[1]))))
        return d / 'outputs', ids
    RDT._write_runs(d, runs, drv)
    return d, ids


def _ov(r64, tmp_path, odir, spec):
    out = tmp_path / '00runs' / 'out'
    return _summary(r64['cs'], r64['dir'], out, '--overlap-runs', str(odir), '--overlap-chunk',
                    spec), out


@pytest.mark.parametrize('spec', ['0/4', '1/4', '3/4'])
def test_partial_overlap_identical(r64, tmp_path, spec):
    """The overlap's units substituted: t equal (M7: t from the subset alone fails)."""
    odir, ids = _overlap_dir(r64, tmp_path / 'ov', spec)
    code, out = _ov(r64, tmp_path, odir, spec)
    assert code == 0
    o = json.loads((out / 'summary.json').read_text())['overlap']
    assert o['passed'] and o['mode'] == 'partial' and o['chunk'] == spec and o['failures'] == []
    assert o['units'] == ids and o['n_units'] == len(ids) == (33 if spec != '3/4' else 32)
    assert o['worst_estimate_rel'] == 0.0 and set(o['t_abs_diff'].values()) == {0.0}
    assert o['estimate_rtol'] == 1e-9 and o['t_atol'] == 1e-6
    assert all(o['substituted_checks'].values())
    assert o['overlap_driver']['host_label'] == 'other'


def _scale(rid, key, f, idx=None):
    def edit(runs):
        a = np.array(runs[rid]['arrays'][key])
        if idx is None:
            a = a * f
        else:
            a[idx] = a[idx] * f
        runs[rid]['arrays'][key] = a
    return edit


@pytest.mark.parametrize('spec,rid,key,idx,f,passed', [
    ('1/4', 'snr10__r40', 'E3', None, 1 + 1e-8, False),
    ('1/4', 'snr10__r40', 'E3', None, 1 + 2e-10, True),
    ('1/4', 'snr10__r50', 'E1', 3, 1 + 1e-8, False),
    # gp off by 1e-8 at n = 51 only, outside every check's harmonics (M20)
    ('0/4', 'gp', 'K_rho', 50, 1 + 1e-8, False),
    ('0/4', 'gp', 'G_P_true', 50, 1 + 1e-8, False),
    ('0/4', 'gp', 'K_rho', 50, 1 + 2e-10, True)])
def test_partial_overlap_per_unit(r64, tmp_path, spec, rid, key, idx, f, passed):
    odir, _ = _overlap_dir(r64, tmp_path / 'ov', spec, edit=_scale(rid, key, f, idx))
    code, out = _ov(r64, tmp_path, odir, spec)
    s = json.loads((out / 'summary.json').read_text())
    o = s['overlap']
    assert code == (0 if passed else 1) and o['passed'] is passed
    assert all(s['checks'][k]['passed'] for k in s['checks'])
    assert all(o['substituted_checks'].values())      # only the per-unit rule decides
    if passed:
        assert 1.5e-10 <= o['worst_estimate_rel'] <= 2.5e-10
    else:
        assert any(x.get('unit') == rid and x.get('estimator') == key for x in o['failures'])


def test_partial_overlap_d1_off(r64, tmp_path):
    """d1 off by 1e-8: the unit, D1 with the overlap's d1, and the verdicts all fail."""
    odir, _ = _overlap_dir(r64, tmp_path / 'ov', '0/4', edit=_scale('d1', 'E2', 1 + 1e-8))
    code, out = _ov(r64, tmp_path, odir, '0/4')
    o = json.loads((out / 'summary.json').read_text())['overlap']
    assert code == 1 and not o['passed'] and not o['substituted_checks']['D1']
    items = [x.get('item') for x in o['failures']]
    assert 'verdicts differ' in items and any(x.get('unit') == 'd1' for x in o['failures'])


def _add_unit(source, rid):
    def edit(runs):
        runs[rid] = copy.deepcopy(source[rid])
    return edit


@pytest.mark.parametrize('case', ['other chunk units', 'other units, driver names the chunk',
                                  'one unit more', 'one unit less',
                                  'driver names another chunk',
                                  'gateway names another chunk', 'no overlap runs',
                                  'spec out of range'])
def test_partial_overlap_refusals(r64, tmp_path, case):
    """An overlap of another chunk than the named one is invalid input (M8)."""
    out = tmp_path / '00runs' / 'out'
    if case == 'other chunk units':
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '2/4')
        code = _summary(r64['cs'], r64['dir'], out, '--overlap-runs', str(odir),
                        '--overlap-chunk', '1/4')
    elif case == 'other units, driver names the chunk':
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '2/4', driver_chunk='1/4')
        code, out = _ov(r64, tmp_path, odir, '1/4')
    elif case == 'one unit more':
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4', edit=_add_unit(r64['runs'], 'snr1__r00'))
        code, out = _ov(r64, tmp_path, odir, '1/4')
    elif case == 'one unit less':
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4',
                               edit=lambda runs: runs.pop('snr10__r40'))
        code, out = _ov(r64, tmp_path, odir, '1/4')
    elif case == 'driver names another chunk':
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4', driver_chunk='2/4')
        code, out = _ov(r64, tmp_path, odir, '1/4')
    elif case == 'gateway names another chunk':
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4', gateway_index=2)
        code, out = _ov(r64, tmp_path, odir, '1/4')
    elif case == 'no overlap runs':
        code = _summary(r64['cs'], r64['dir'], out, '--overlap-chunk', '1/4')
    else:
        odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4')
        code, out = _ov(r64, tmp_path, odir, '4/4')
    assert code == 2 and not out.exists()


def test_partial_overlap_gateway_layout(r64, tmp_path):
    odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4', gateway_index=1)
    code, out = _ov(r64, tmp_path, odir, '1/4')
    assert code == 0
    assert json.loads((out / 'summary.json').read_text())['overlap']['passed']


def test_partial_overlap_without_its_driver_record(r64, tmp_path):
    """An overlap directory with no driver record fails (exit 1, the one failure; V2)."""
    ids = [u['id'] for u in R.chunk_units(R.rd_plan(), '0/4')[0]]
    odir = tmp_path / 'ov'
    RDT._write_runs(odir, {rid: copy.deepcopy(r64['runs'][rid]) for rid in ids}, None)
    code, out = _ov(r64, tmp_path, odir, '0/4')
    assert code == 1
    s = json.loads((out / 'summary.json').read_text())
    assert all(v['passed'] for v in s['checks'].values())
    o = s['overlap']
    assert not o['passed'] and o['failures'] == [dict(item='overlap driver record', missing=True)]
    assert o['worst_estimate_rel'] == 0.0 and set(o['t_abs_diff'].values()) == {0.0}
    assert o['overlap_driver'] == dict(host_label=None, blas_kernel=None)


def test_chunk_records_commit_foreign_to_the_units(r64, tmp_path):
    """Chunk records that agree with each other on a commit the units do not name: exit 1,
    'driver commit' for each chunk (V9)."""
    other = 'e' * 40
    assert other != COMMIT
    files = _chunk_records(tmp_path / 'c', 64, 2, edit=lambda i, r: r.update(commit=other))
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files))
    assert code == 1
    s = json.loads((out / 'summary.json').read_text())
    c = s['checks']['completeness']
    assert not c['passed'] and not s['passed']
    assert c['failures'] == [dict(item='driver commit', got=other, chunk='0/2'),
                             dict(item='driver commit', got=other, chunk='1/2')]
    assert all(v['passed'] for k, v in s['checks'].items() if k != 'completeness')
    assert [d['commit'] for d in s['chunk_records']] == [other, other]


@pytest.mark.parametrize('N,spec', [(2, '0/4'), (2, '1/4'), (4, '1/2'), (3, '0/2')])
def test_overlap_chunk_of_another_n_than_the_chunk_records(r64, tmp_path, capsys, N, spec):
    """--overlap-chunk i/M with chunk records of N != M chunks: exit 2, nothing written
    (M1: no N check; M2: i compared instead of N; 0/4 against N = 2 also kills i vs i)."""
    files = _chunk_records(tmp_path / 'c', 64, N)
    odir, _ = _overlap_dir(r64, tmp_path / 'ov', spec)
    capsys.readouterr()
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files), '--overlap-runs',
                    str(odir), '--overlap-chunk', spec)
    assert code == 2 and not out.exists()
    M = int(spec.split('/')[1])
    assert f'the chunk records farm the run in {N} chunks, not {M}' in capsys.readouterr().err


@pytest.mark.parametrize('N,spec', [(2, '1/2'), (2, '0/2'), (4, '3/4'), (3, '2/3')])
def test_overlap_chunk_with_the_chunk_records(r64, tmp_path, N, spec):
    """--overlap-chunk i/N with chunk records of N chunks: accepted, the overlap passes
    (M2: 1/2, 3/4, 2/3 have i != N and i != the first record's index 0)."""
    files = _chunk_records(tmp_path / 'c', 64, N)
    odir, ids = _overlap_dir(r64, tmp_path / 'ov', spec)
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files), '--overlap-runs',
                    str(odir), '--overlap-chunk', spec)
    assert code == 0
    s = json.loads((out / 'summary.json').read_text())
    o = s['overlap']
    assert o['passed'] and o['mode'] == 'partial' and o['chunk'] == spec and o['units'] == ids
    assert [d['chunk'] for d in s['chunk_records']] == [f'{i}/{N}' for i in range(N)]
    man = json.loads((out / 'manifest.json').read_text())
    assert man['overlap_chunk'] == spec


@pytest.fixture(scope='module')
def ov_parts(r64):
    runs = r64['runs']
    rc = RDT.synth_rc(np.asarray(runs['gp']['arrays']['K_rho']))
    drv = RDT.synth_driver()
    res = R.rd_evaluate(runs, RDT.CL, RDT.LOADED, drv, rc)
    ids = [u['id'] for u in R.chunk_units(R.rd_plan(), '1/4')[0]]
    oruns = {rid: copy.deepcopy(runs[rid]) for rid in ids}
    return dict(runs=runs, rc=rc, drv=drv, res=res, oruns=oruns,
                odrv=dict(drv, chunk='1/4'))


@pytest.mark.parametrize('shift,passed', [(0.0, True), (7e-7, True), (-7e-7, True),
                                          (1.5e-6, False), (-1.5e-6, False)])
def test_partial_overlap_t_is_absolute(ov_parts, shift, passed):
    """t near 0.5: 7e-7 is above 1e-6 relative but within the absolute 1e-6."""
    p = ov_parts
    main = copy.deepcopy(p['res'])
    t0 = main['readings']['d2_t']['Re_E2']
    assert abs(t0 - 0.5) <= 1e-9
    main['readings']['d2_t']['Re_E2'] = t0 + shift
    o = R.rd_partial_overlap(p['runs'], main, p['oruns'], p['odrv'], '1/4', RDT.CL, RDT.LOADED,
                             p['drv'], None, p['rc'])
    assert o['passed'] is passed
    assert abs(o['t_abs_diff']['Re_E2'] - abs(shift)) <= 1e-12
    assert all(o['t_abs_diff'][k] == 0.0 for k in D2_KEYS if k != 'Re_E2')


def test_partial_overlap_verdicts_must_agree(ov_parts):
    p = ov_parts
    main = copy.deepcopy(p['res'])
    main['checks']['D1'] = dict(main['checks']['D1'], passed=False)
    o = R.rd_partial_overlap(p['runs'], main, p['oruns'], p['odrv'], '1/4', RDT.CL, RDT.LOADED,
                             p['drv'], None, p['rc'])
    assert not o['passed'] and any(f.get('item') == 'verdicts differ' for f in o['failures'])


# ===========================================================================
# RD2-T9  closed-loop at R = 1024
# ===========================================================================
@pytest.fixture(scope='module')
def smoke1024(tmp_path_factory):
    """closed-loop --cells 64 --replicates 1024, chunk 33/1025: snr10__r64, snr10__r65 (5 s)."""
    out = tmp_path_factory.mktemp('rd2-smoke') / '00runs' / 'cl'
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['NOISEDT_GW_THREADS'] = '1'
    for k in ('NOISEDT_GW_OUT', 'NOISEDT_GW_WORKER_LABEL', 'NOISEDT_GW_PROCS'):
        env.pop(k, None)
    p = subprocess.run([sys.executable, str(SCRIPT), 'closed-loop', '--cells', '64',
                        '--replicates', '1024', '--chunk', '33/1025', '--host-label', 'owl',
                        '--procs', '1', '--output-dir', str(out)],
                       env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    return dict(out=out, code=p.returncode, log=p.stdout + p.stderr)


def test_smoke_r1024(smoke1024):
    assert smoke1024['code'] == 0, smoke1024['log']
    out = smoke1024['out']
    drv = json.loads((out / 'chunk-driver.json').read_text())
    assert drv['units'] == ['snr10__r64', 'snr10__r65'] and drv['chunk'] == '33/1025'
    assert type(drv['unit_count']) is int and drv['unit_count'] == 2 + 2 * 1024   # RD2a-fix
    assert drv['replicates'] == 1024 and drv['first_replicate'] == 0
    assert drv['smoke'] is True and drv['mesh_M'] == 64 and drv['exit_code'] == 0
    for r in (64, 65):
        with np.load(out / f'snr10__r{r}' / 'result.npz') as z:
            a = {k: z[k] for k in z.files}
        meta = json.loads((out / f'snr10__r{r}' / 'manifest.json').read_text())
        assert meta['status'] == 'ok' and sorted(a) == meta['npz_keys']
        assert meta['unit'] == dict(id=f'snr10__r{r}', kind='rep', snr=10.0, seed=2026111201,
                                    r=r)
        sr = meta['seeds']
        assert sr['spawn'] == spawn_text(2026111201, r, 1024)
        assert sr['test_spawn_key'] == [r, 0] and sr['notest_spawn_key'] == [r, 1]
        assert sr['entropy'] == 2026111201 and sr['replicate'] == r
        assert np.isfinite(a['E2']).all() and a['E2'].shape == (6,)


@pytest.fixture
def rd_state():
    K = RDT.synth_K()
    G = RDT.g_true_of(K)
    yield lambda n: R._rd_init(dict(gp=dict(G_P_true=G, K_rho=K), R=n, R0=0)) or G
    R._rd_init({})


@pytest.mark.parametrize('snr,seed,r', [(10.0, 2026111201, 64), (1.0, 2026111203, 1023)])
def test_execute_r1024_against_own_records(rd_state, snr, seed, r):
    G = rd_state(1024)
    u = dict(id=f'snr{SNR_ID[snr]}__r{r:02d}', kind='rep', snr=snr, seed=seed, r=r)
    res = R._rd_execute(u)
    assert res['status'] == 'ok', res.get('error')
    a = res['arrays']
    sb = RDT.own_sb(G[0], snr)
    test = RDT.own_signal(G) + RDT.own_background(sb, RDT.own_ss(seed, r, 0))
    notest = RDT.own_background(sb, RDT.own_ss(seed, r, 1))
    own = RDT.own_estimates(test, notest)
    for k in RDT.ESTIMATE_KEYS:
        assert RDT.maxrel(a[k], own[k]) <= 1e-9, k
    # at R = 64 the same unit is outside the replicate range: an error unit, not a fresh seed
    rd_state(64)
    assert R._rd_execute(u)['status'] == 'error'


# ===========================================================================
# RD2-T10 the record (skips without the gitignored 00runs/ records)
# ===========================================================================
REC_DATE = '2026-11-13'
REC_CFG_SHA = RDT.CL_CFG_SHA_RECORD
K3 = {('snr10', 'E2'): ('0.089', '0.126', '0.185'), ('snr1', 'E2'): ('0.235', '0.349', '0.442')}
K3_DROPS_SNR1_E1 = (12, 33, 45)
K3_DDOF0_SNR10 = ('0.073', '0.109', '0.165')


def _rd_record():
    """The date directory holding rd-closed-loop/ (units, summary, inputs) and rc-model-M4096/,
    or None; probed at run time."""
    env = os.environ.get('MSRNOISE_RD_RECORD_ROOT')
    starts = [Path(env)] if env else [ROOT, *ROOT.parents]
    for p in starts:
        for r in (p, p / 'void' / REC_DATE, p / '00runs' / 'void' / REC_DATE):
            if readable_file(r / 'rd-closed-loop' / 'summary' / 'manifest.json') and \
                    readable_dir(r / 'rd-closed-loop' / 'units') and \
                    readable_file(r / 'rd-closed-loop' / 'inputs' /
                                  'msre_void_closed_loop.yaml') and \
                    readable_dir(r / 'rc-model-M4096' / 'ker__P5__rT0p5__N4096'):
                return r
    return None


@pytest.fixture(scope='module')
def rec(tmp_path_factory):
    r = _rd_record()
    if r is None:
        pytest.skip('the RD run of record (00runs/void/2026-11-13/rd-closed-loop) is absent')
    rd = r / 'rd-closed-loop'
    units = {}
    for d in sorted(p for p in (rd / 'units').iterdir() if p.is_dir() and
                    (p / 'manifest.json').is_file()):
        with np.load(d / 'result.npz') as z:
            units[d.name] = {k: z[k] for k in ('E1', 'E2', 'K_rho') if k in z.files}
    return dict(rd=rd, rc=r / 'rc-model-M4096' / 'ker__P5__rT0p5__N4096', units=units,
                tmp=tmp_path_factory.mktemp('rd2-rec'))


def _own_record_scatter(rec, ddof=1):
    Kabs = np.abs(rec['units']['gp']['K_rho'][:6])
    out = {}
    for snr, _ in STUDIES:
        key = f'snr{SNR_ID[snr]}'
        for e in ('E2', 'E1'):
            rows = [rec['units'][f'{key}__r{r:02d}'][e] for r in range(64)]
            vals = []
            for k in (3, 4, 5):
                if ddof == 1:
                    vals.append(own_scatter(rows, Kabs, k, e))
                else:
                    a = np.abs(np.asarray(rows)[:, :k]) / Kabs[:k]
                    vals.append((float(np.median(a.std(axis=1) / a.mean(axis=1))), 64, 0))
            out[(key, e)] = vals
    return out


def test_record_scatter_own_is_k3(rec):
    own = _own_record_scatter(rec)
    for k, want in K3.items():
        assert tuple(f'{m:.3f}' for m, _, _ in own[k]) == want, k
    assert tuple(d for _, _, d in own[('snr1', 'E1')]) == K3_DROPS_SNR1_E1
    assert all(d == 0 for key in ('snr10', 'snr1') for _, _, d in own[(key, 'E2')])
    for key in ('snr10', 'snr1'):                      # E1 within 0.04 of E2 (the doc)
        for (m1, _, _), (m2, _, _) in zip(own[(key, 'E1')], own[(key, 'E2')]):
            assert abs(m1 - m2) <= 0.04
    d0 = _own_record_scatter(rec, ddof=0)
    assert tuple(f'{m:.3f}' for m, _, _ in d0[('snr10', 'E2')]) == K3_DDOF0_SNR10


def test_record_summary_rerun_scatter(rec):
    """The summary rerun on the record writes K3 and the record's readings.json bytes."""
    cfg = rec['rd'] / 'inputs' / 'msre_void_closed_loop.yaml'
    if _sha(cfg) != REC_CFG_SHA:
        pytest.skip('the record inputs hold another closed-loop config')
    out = rec['tmp'] / '00runs' / 'rerun'
    code = R.main(['closed-loop-summary', '--runs', str(rec['rd'] / 'units'), '--config',
                   str(cfg), '--rc-record', str(rec['rc']), '--output-dir', str(out)])
    assert code == 0
    man = json.loads((rec['rd'] / 'summary' / 'manifest.json').read_text())
    assert _sha(out / 'readings.json') == man['artifacts']['readings.json']
    sc = json.loads((out / 'readings_scatter.json').read_text())
    assert sc['R'] == 64 and sc['first_replicate'] == 0
    own = _own_record_scatter(rec)
    for (key, e), vals in own.items():
        rows = sc['scatter']['studies'][key][e]
        for row, (m, used, dropped) in zip(rows, vals):
            assert RDT.rel(row['median_sd_over_mean'], m) <= 1e-12, (key, e, row['n_max'])
            assert (row['n_used'], row['n_dropped']) == (used, dropped)
    for k, want in K3.items():
        assert tuple(f'{r["median_sd_over_mean"]:.3f}' for r in
                     sc['scatter']['studies'][k[0]][k[1]]) == want
    assert tuple(r['n_dropped'] for r in sc['scatter']['studies']['snr1']['E1']) == \
        K3_DROPS_SNR1_E1


# ===========================================================================
# RD2-T11 opt-in: the partial overlap of chunk 0/32 at R = 1024 (about 25 s more)
# ===========================================================================
@pytest.mark.skipif(os.environ.get('MSRNOISE_RD2_FULL') != '1',
                    reason='set MSRNOISE_RD2_FULL=1 for the R = 1024 partial overlap')
def test_r1024_partial_overlap_full(run1024, tmp_path):
    cs, runs = run1024['cs'], run1024['runs']
    ids = [u['id'] for u in R.chunk_units(R.rd_plan(1024, 0), '0/32')[0]]
    odir = tmp_path / '00runs' / 'ov'
    sub = {rid: copy.deepcopy(runs[rid]) for rid in ids}
    RDT._write_runs(odir, sub, _driver(1024, '0/32', ids, host_label='other'))
    out = tmp_path / '00runs' / 'out'
    code = _summary(cs, cs['base'] / 'runs', out, '--replicates', '1024', '--chunk-records',
                    *map(str, run1024['files']), '--overlap-runs', str(odir),
                    '--overlap-chunk', '0/32')
    assert code == 1                                     # D2 fails by design in both
    o = json.loads((out / 'summary.json').read_text())['overlap']
    assert o['passed'] and o['n_units'] == 65 and set(o['t_abs_diff'].values()) == {0.0}


# ---------------------------------------------------------------------------------------------
# TASK-20261128-01 P2 (D2): blas_kernel_asked is copied where the driver record has it
# ---------------------------------------------------------------------------------------------
def test_chunk_records_copy_blas_kernel_asked_where_present(r64, tmp_path):
    def edit(i, rec):
        rec['blas_kernel'] = 'Haswell'          # chunk records must agree on the kernel
        if i == 0:
            rec['blas_kernel_asked'] = 'native'
    files = _chunk_records(tmp_path / 'c', 64, 2, edit=edit)
    code, out = _cr(r64, tmp_path, '--chunk-records', *map(str, files))
    assert code == 0
    c = json.loads((out / 'summary.json').read_text())['chunk_records']
    assert c[0]['blas_kernel'] == 'Haswell' and c[0]['blas_kernel_asked'] == 'native'
    assert 'blas_kernel_asked' not in c[1] and c[1]['blas_kernel'] == 'Haswell'


def test_partial_overlap_driver_copies_blas_kernel_asked(r64, tmp_path):
    odir, _ = _overlap_dir(r64, tmp_path / 'ov', '1/4',
                           driver_kw=dict(blas_kernel='Haswell', blas_kernel_asked='haswell'))
    code, out = _ov(r64, tmp_path, odir, '1/4')
    assert code == 0
    o = json.loads((out / 'summary.json').read_text())['overlap']
    assert o['overlap_driver'] == dict(host_label='other', blas_kernel='Haswell',
                                       blas_kernel_asked='haswell')
    odir, _ = _overlap_dir(r64, tmp_path / 'ov2', '1/4')       # the old form: no new key
    out = tmp_path / '00runs' / 'out_old'
    code = _summary(r64['cs'], r64['dir'], out, '--overlap-runs', str(odir),
                    '--overlap-chunk', '1/4')
    assert code == 0
    o = json.loads((out / 'summary.json').read_text())['overlap']
    assert o['overlap_driver'] == dict(host_label='other', blas_kernel='native')


def test_full_run_and_overlap_drivers_copy_blas_kernel_asked(r64, tmp_path):
    ids = [u['id'] for u in R.rd_plan()]
    kw = dict(blas_kernel='Haswell', blas_kernel_asked='native')
    main = tmp_path / 'main'
    RDT._write_runs(main, {k: copy.deepcopy(v) for k, v in r64['runs'].items()},
                    _driver(64, '0/1', ids, **kw))
    ov = tmp_path / 'ov'
    RDT._write_runs(ov, {k: copy.deepcopy(v) for k, v in r64['runs'].items()},
                    _driver(64, '0/1', ids, host_label='other', **kw))
    out = tmp_path / '00runs' / 'out'
    assert _summary(r64['cs'], main, out, '--overlap-runs', str(ov)) == 0
    s = json.loads((out / 'summary.json').read_text())
    assert s['driver']['blas_kernel'] == 'Haswell' and s['driver']['blas_kernel_asked'] == 'native'
    assert s['overlap']['overlap_driver'] == dict(host_label='other', blas_kernel='Haswell',
                                                  blas_kernel_asked='native')
    # the default (old-form) driver of r64: the summary's block carries no new key
    d = json.loads((r64['default'] / 'summary.json').read_text())['driver']
    assert 'blas_kernel_asked' not in d and d['blas_kernel'] == 'native'
