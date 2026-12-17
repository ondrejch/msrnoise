"""WP2 P4c3: the plane-moment campaign of record (card TASK-20261015-01,
P4c3, criteria Q0-Q9; record tests).

The run of record is ``00runs/wp2_surrogate/2026-11-06/p4c3/`` (gitignored).
The tests read it through ``$MSRNOISE_WP2_P4C3_RUNS`` (a ``00runs`` root),
else the ``00runs/`` of this checkout or of the main checkout of a linked
worktree (``git rev-parse --git-common-dir``, run without any ``GIT_*``
variable), and skip when it is absent or unreadable. Beside it they read
three earlier records under the same root, each bound by its own sha256
pins: the P3 campaign of record (``2026-10-20/p3``), the P4a run of record
(``2026-10-20/p4a/native/s4.json``) and the P4c1 verifier pilot
(``2026-10-23/p4c1-verifier/check/check.json``).

1. Binding. ``manifest.json`` has the sha256 of the writing; its
   ``sha256_list_sha256`` is the sha256 of its file list in ``sha256sum``
   form (sorted paths, two spaces, a newline each); every listed file has
   its listed sha256 and size, and no file is unlisted. The owner's
   post-results ruling added ``manifest_addendum_1.json`` (base files
   unchanged); it and its three files are bound the same way. Every file
   these tests read from the P4c3 tree is checked against that list first.
2. Q0-Q2: the generated inputs equal P3's byte for byte; the check verdicts
   hold E10; R4(a)' and R4(b)' are re-derived from this export's CE
   reference; Q2's three G5 tests are re-run (the source bank by the
   sha256 of the ``source_bank`` dataset bytes, h5py; k; every mean array
   of ``replica_<seed>.npz`` against P3's), with E7c's time stops from the
   state points' runtime 'total' and the P4c1 pilot's t_rep^c.
3. Q3-Q8 are re-derived here with numpy and msrnoise from the exported
   npz, not by the implementer's driver (never read): the plane quantities
   from the per-replica raw moments of ``plane/plane.npz`` (condensation
   from the group edges, pooling, the OQ-43 unresolved rule), the plane
   sets by ``surrogate.with_plane_homogenization`` and
   ``dataclasses.replace``, and every static number by
   ``surrogate.static_state`` / ``static_comparison`` (m = 2, 4, 8),
   k_CE this export's ``k_combined[0]``. Q3's count is judged under both
   rules: the original (kept slices 10-70: 22 and 20 > 12) and the owner's
   post-results ruling (LZ slices 20-59: 1 and 2), and Q8 has its two
   readings, 'not replaced' (original) and 'fixed' (ruling).
4. Recorded readings are checked two ways: against this module's values
   (k at 1e-12 relative, Delta rho at 1e-7 pcm, the e's and the se at 1e-9
   relative: the native and Haswell kernels differ by <= 3e-15 in k and
   <= 1e-12 in e_J_fv at the writing), and by exact identities on the
   recorded doubles (Delta rho = 1e5 (1/k_CE - 1/k_FV) to 1e-11 pcm,
   kernel free), which separate the P3 CE k (3e-14 apart) from this one.

The implementer's mutants M1-M20 mutate its driver (not in the repository);
a kill means a recorded reading of that mutant disagrees with a value
derived here. Pure helper tests (no record) run in the default suite.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from msrnoise import surrogate as sg
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
RUNS_ENV = 'MSRNOISE_WP2_P4C3_RUNS'
P4C3_REL = Path('wp2_surrogate')/'2026-11-06'/'p4c3'
P3_REL = Path('wp2_surrogate')/'2026-10-20'/'p3'
P4A_S4_REL = Path('wp2_surrogate')/'2026-10-20'/'p4a'/'native'/'s4.json'
P4C1_CHECK_REL = Path('wp2_surrogate')/'2026-10-23'/'p4c1-verifier'/'check'/'check.json'

# ------------------------------------------------------------------ pins (the writing)
MANIFEST_SHA256 = 'fa75f294ffb960f15d1f41d2f9736653bacbe23a1b1f9649b7c44fcc8c6689be'
LIST_SHA256 = '4414e2fca88be6e8eb935345eea91f02c840061768c2dc1596a0d577ce2efaac'
N_FILES, TOTAL_BYTES = 308, 364006882
ADDENDUM_SHA256 = 'ba6f911865d08d258d22e3af0bcc518d7cea2962edf6234988306b64e2c2b711'
ADDENDUM_FILES = {
    'driver/q8b_20_59.py': 'efb6bcc81a4b580ab640a46b4db198f2e259c78c2036809ffb69a55452ff079d',
    'driver/q8b_20_59.py.sha256':
        '25c580c8d093cf0d115b6401f0a90a9ed4a9aee34d63a27247b3566c008b1da3',
    'readings/q8b_20_59.json': '211baa8cdb960e11773a6348f07990803ad7731b1fd03c47e29ca9142b713163'}
Q3Q9_SHA256 = '599f89edaeb78e8912f4db7da0a97f4f6ec104b4571866ed14a2d86d78802e98'
PLANE_NPZ_SHA256 = '0a21e5b8a75de72c00cffe2d25087f18684bc16619faca41e5ccfedeaf933917'
# earlier records (each bound by its own record tests; pinned here file by file)
P3_PINS = {
    'export_record/ce_reference.npz':
        '67d7f34e97c419da4794ae42c130edcf099b07a48e0c381c1432a68a68b912a0',
    'export_record/replica_2101.npz':
        '0b472718f40e1aeb49a0123e4f69868f3222211a116edc546cef1efc662657ad',
    'export_record/replica_2102.npz':
        'ade57533f1cf6f4376b7290eff898e725c3a3568eb2215b5439b2096778abd65',
    'export_record/replica_2103.npz':
        '94c9e15925565794685f95b729a609c27d32249beba9a194fe0e5bb3c8340707',
    'export_record/replica_2104.npz':
        '854133119f952584f44fad7ea0492f701f4693bdc876cf24154e3db3532e0cac',
    'export_record/replica_2105.npz':
        '04fe54bb26534c43956b584884e07fc08ef3e9096f44165ddf3d8a5e325b1027',
    'back/run_2101/statepoint.150.h5':
        '0c9236d2005a7c312c7b717f2f30e878c05762f8243d72a49b6616fd5ad564c7',
    'back/run_2102/statepoint.150.h5':
        '63fbe786384e4feb9c41b9ba48e11bc65e429de9dc20a20e615e6f580758c787',
    'back/run_2103/statepoint.150.h5':
        'd363fef3a0d7be36263f7cbd8ebc2898437d7757b4d11311200bb9fc1f5456d9',
    'back/run_2104/statepoint.150.h5':
        '1dcb7cf0d66141a305c6e84d50e38d75afb06961b96a89e8021d210d5631dded',
    'back/run_2105/statepoint.150.h5':
        '643898632c34219c653202c6bb6e3c91ab32b3b920ba8ca89b7eaa1d0bc93a7b',
    'gen/run_2101/settings.xml': '420f7282520fe1f6f6f23037d93742dd2f33c622603f2b2ca0e4360b1e2a114f',
    'gen/run_2102/settings.xml': 'ca31cece12f4ae161ff6ad7af9d1d1c5e756f661ff5bec9c52ffff3ea3f3336c',
    'gen/run_2103/settings.xml': 'cea3ef2618c3f1242267f2f12548888e156f87a8702ac727e454755fd9b89038',
    'gen/run_2104/settings.xml': '6c5458cae497b19e471361741e9cc6c5b1f5b09f9a26d045aa79dc8fc4cd6a37',
    'gen/run_2105/settings.xml': 'a253956aab91c4d790fd4ec4d9829a2a9a05a0308ad06b536489fc3162c76b12',
    'gen/run_2101/geometry.xml': 'b849d8b85592740b4d4b2a2cbf886f0e9c75f433062085def8f774e9dd5607d2',
    'gen/run_2101/materials.xml':
        'ede8507b2400dbd7a732be38df9f0fb90470fc29a2b5f2d2f5fb1c3ed0ec23f8'}
P4A_S4_SHA256 = '12fb2cd6a51325081c3a98a0b1447fb1bf9fae63d84045268f6042a998edf729'
P4C1_CHECK_SHA256 = 'db3b091071333f61e0cdd62ecee7bbce0bc7b5a980c3d42a2ed288710b2bcbd0'
P3_K_CE = 0.9944825753093116            # P3's k_combined[0] (M3's value; not used here)
RECORD_SETS = {'casmo-2': 'c483c2f8', 'casmo-4': '93f7ec5e', 'casmo-8': '7c042dcd'}

SEEDS = (2101, 2102, 2103, 2104, 2105)
K0, K1 = 10, 70
FUELED = tuple(range(30, 50))                 # LZ slices of the 20 fueled slices
RULING = (20, 59)                             # the owner's post-results Q8(b) range
STRUCTURES = {'casmo-2': 'CASMO-2', 'casmo-4': 'CASMO-4', 'casmo-8': 'CASMO-8'}
J_FRAC, RSE_MAX = 0.05, 0.05                  # OQ-43
MS = (2, 4, 8)

# this module's values at the writing (exact doubles; native SkylakeX and
# Haswell agree within the tolerances below)
PIN = {
    'counts_10_70': {'CASMO-2': (22, 20), 'CASMO-4': (21, 23, 22, 20),
                     'CASMO-8': (21, 23, 22, 24, 26, 25, 21, 22)},
    'counts_20_59': {'CASMO-2': (1, 2), 'CASMO-4': (0, 2, 1, 2),
                     'CASMO-8': (0, 2, 1, 3, 5, 5, 3, 4)},
    'J_counts_10_70_c2': (22, 19), 'se_counts_10_70_c2': (4, 5),
    'drho_DL_c2': -395.5810949180405, 'drho_B_c2': 2726.214539246574,
    'drho_DL_c8': -352.02964363669764,
    's_D': 2663.807225989118, 's_Lt': 457.98840817549694, 'interaction': -5.210463201177447,
    'e_J_fv_DL': (0.05014627333511898, 0.05049806082091353),
    'e_J_fv_B': (0.18008400120927384, 0.20524758424051295),
    'e_F_DL': 0.009411013694274408, 'q7_se': 18.14132718599474,
    'q7_se_own_k': 23.410058592122102, 'sum_L': 0.0036556000000000028,
}
K_RTOL = 1e-12          # k_FV against the record (kernels: <= 3e-15)
DRHO_ATOL = 1e-7        # pcm (kernels: <= 3e-10 pcm)
E_RTOL = 1e-9           # e_F, e_phi, e_J_fv, ratios, se (kernels: <= 1e-12)
EXACT_PCM = 1e-11       # identities on recorded doubles (ulp of 2726 pcm: 4.5e-13)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ================================================================ pure helpers (no record)
def coarse_nest(fine_edges, coarse_edges) -> list[list[int]]:
    """Fine groups (descending energy edges) of each coarse group: fine g in
    coarse G when its whole interval lies in G's."""
    fe, ce = np.asarray(fine_edges, float), np.asarray(coarse_edges, float)
    out = []
    for G in range(len(ce)-1):
        out.append([g for g in range(len(fe)-1) if fe[g] <= ce[G] and fe[g+1] >= ce[G+1]])
    if sorted(sum(out, [])) != list(range(len(fe)-1)):
        raise ValueError('the coarse edges do not partition the fine groups')
    return out


def plane_quantities(raw: dict, nest, k0: int, k1: int) -> dict:
    """The OQ-43 pooling and unresolved rule from per-replica raw moments
    raw[q] (n, 80, G8), q in J, T, S1, M00, M20, L, phi: coarse sums first,
    pooled ratios of replica sums, per-replica D_J for the se (ddof 1,
    over sqrt(n)), the mask per group over the kept slices."""
    c = {q: np.stack([a[:, :, g].sum(axis=2) for g in nest], axis=2) for q, a in raw.items()}
    n = c['J'].shape[0]
    kc = {q: a[:, k0:k1+1] for q, a in c.items()}
    with np.errstate(divide='ignore', invalid='ignore'):
        J, T, S1 = (kc[q].sum(axis=0) for q in ('J', 'T', 'S1'))
        s_tr = (T-S1)/J
        D_J = 1.0/(3.0*s_tr)
        per = kc['J']/(3.0*(kc['T']-kc['S1']))
        se = per.std(axis=0, ddof=1)/np.sqrt(n) if n >= 2 else np.full_like(D_J, np.nan)
        M00, M20 = kc['M00'].sum(axis=0), kc['M20'].sum(axis=0)
        f = (2.0*M20+M00)/(3.0*M00)
        sig_L = kc['L'].sum(axis=0)/kc['phi'].sum(axis=0)
        u_sig = ~np.isfinite(s_tr) | (s_tr <= 0)
        Jm = kc['J'].mean(axis=0)
        u_J = np.abs(Jm) < J_FRAC*np.abs(Jm).max(axis=0)[None, :]
        u_se = (se/np.abs(D_J) > RSE_MAX) if n >= 2 else np.zeros_like(u_J)
    return dict(Sigma_tr_J=s_tr, D_J=D_J, D_J_std=se, f=f, Sigma_L=sig_L, J_z=Jm,
                unresolved=u_sig | u_J | u_se, unresolved_sigma_tr=u_sig, unresolved_J=u_J,
                unresolved_se=u_se,
                sum_L_all=float(np.mean(c['L'].sum(axis=(1, 2)))),
                sum_L_kept=float(np.mean(kc['L'].sum(axis=(1, 2)))))


def counts_in(mask: np.ndarray, k0: int, lo: int, hi: int) -> tuple:
    """Unresolved count per group over the absolute LZ slices lo..hi."""
    idx = np.arange(k0, k0+mask.shape[0])
    sel = (idx >= lo) & (idx <= hi)
    return tuple(int(x) for x in mask[sel].sum(axis=0))


def drho_pcm(k_ce: float, k_fv: float) -> float:
    return 1e5*(1.0/k_ce-1.0/k_fv)


def shares(d: dict) -> dict:
    """Q5: s_D and s_Lt (symmetric), the interaction contrast B - D - L + DL."""
    return dict(s_D=((d['B']-d['D'])+(d['L']-d['DL']))/2.0,
                s_Lt=((d['B']-d['L'])+(d['D']-d['DL']))/2.0,
                interaction=d['B']-d['D']-d['L']+d['DL'])


def s_D_reading(s_D: float) -> str:
    if s_D >= 1800.0:
        return "the plane-homogenized D accounts for the Fick's-law share"
    if s_D >= 1150.0:
        return 'most of it'
    return 'not the current weighting alone'


def drho_reading(x: float) -> str:
    a = abs(x)
    return 'adequate' if a <= 500.0 else ('adequate with the stated error' if a <= 2000.0
                                          else 'stop')


def e_J_fv_reading(e_max: float) -> str:
    return ('axial currents preserved' if e_max <= 0.10 else
            'partly' if e_max <= 0.15 else 'not preserved')


def q8_reading(a, counts, drho, e_J_DL, e_J_B, e_F, q7) -> tuple[dict, str]:
    """Q8 (OQ-45): the criteria (a)-(f) and the reading."""
    crit = dict(a=bool(a), b=max(counts) <= 12, c=abs(drho) <= 1000.0,
                d=max(e_J_DL) <= 0.15 and max(e_J_DL) < max(e_J_B), e=e_F <= 0.05, f=bool(q7))
    if not all(crit.values()):
        return crit, 'not replaced'
    if abs(drho) <= 500.0 and max(e_J_DL) <= 0.10:
        return crit, 'fixed'
    return crit, 'improved'


def test_helper_coarse_nest():
    """CASMO-2 and -4 from CASMO-8 by the edges; a non-partition raises."""
    c8 = [2e7, 821e3, 5530.0, 4.0, 0.625, 0.28, 0.14, 0.058, 0.0]
    assert coarse_nest(c8, [2e7, 0.625, 0.0]) == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert coarse_nest(c8, [2e7, 821e3, 5530.0, 0.625, 0.0]) == [[0], [1], [2, 3], [4, 5, 6, 7]]
    assert coarse_nest(c8, c8) == [[g] for g in range(8)]
    with pytest.raises(ValueError):
        coarse_nest(c8, [2e7, 1.0, 0.0])


def test_helper_plane_rule_on_a_synthetic_case():
    """Pooled ratio of sums (not the mean of ratios), S1 into the coarse
    group from every fine group it sums, and each sub-rule of OQ-43 on a
    slice built to trip it alone."""
    rng = np.random.default_rng(20261106)
    n, Z, G8 = 3, 12, 2
    J = rng.uniform(1.0, 1.001, (n, Z, G8))            # replica scatter ~1e-3: se small
    T = rng.uniform(5.0, 5.005, (n, Z, G8))
    S1 = rng.uniform(0.5, 0.5005, (n, Z, G8))
    J[:, 3] = 0.01                                     # |J| < 0.05 max|J|
    S1[:, 4] = T[:, 4]+1.0                             # Sigma_tr <= 0
    T[0, 5] *= 3.0                                     # a replica outlier: large se
    raw = dict(J=J, T=T, S1=S1, M00=np.ones((n, Z, G8)), M20=np.full((n, Z, G8), 0.5),
               L=np.ones((n, Z, G8)), phi=np.full((n, Z, G8), 4.0))
    q = plane_quantities(raw, [[0, 1]], 2, 9)
    Js, Ts, Ss = (a[:, 2:10].sum(axis=2).sum(axis=0) for a in (J, T, S1))
    np.testing.assert_allclose(q['Sigma_tr_J'][:, 0], (Ts-Ss)/Js, rtol=1e-14)
    np.testing.assert_allclose(q['f'], 2.0/3.0, rtol=1e-14)
    np.testing.assert_allclose(q['Sigma_L'], 0.25, rtol=1e-14)
    assert q['unresolved_J'][:, 0].tolist() == [i == 1 for i in range(8)]
    assert q['unresolved_sigma_tr'][:, 0].tolist() == [i == 2 for i in range(8)]
    assert q['unresolved_se'][3, 0] and not q['unresolved_se'][[0, 4, 5, 6, 7], 0].any()
    assert q['sum_L_all'] == pytest.approx(Z*G8) and q['sum_L_kept'] == pytest.approx(8*G8)
    assert counts_in(q['unresolved'], 2, 3, 4) == (2,)


def test_helper_shares_and_readings():
    """Additive effects give s_D = the D effect, s_Lt = the leakage effect
    and no interaction; s_D + s_Lt = B - DL always; the Q8 reading."""
    a, b = 2600.0, 460.0
    s = shares(dict(B=a+b-400.0, D=b-400.0, L=a-400.0, DL=-400.0))
    assert s['s_D'] == pytest.approx(a) and s['s_Lt'] == pytest.approx(b)
    assert s['interaction'] == pytest.approx(0.0, abs=1e-9)
    s = shares(dict(B=10.0, D=3.0, L=7.0, DL=1.0))
    assert s['s_D']+s['s_Lt'] == pytest.approx(10.0-1.0) and s['interaction'] == 1.0
    assert s_D_reading(1800.0).startswith('the plane') and s_D_reading(1799.0) == 'most of it'
    assert s_D_reading(1149.0) == 'not the current weighting alone'
    args = dict(a=True, drho=-395.6, e_J_DL=(0.05, 0.0505), e_J_B=(0.18, 0.205), e_F=0.0094,
                q7=True)
    assert q8_reading(counts=(22, 20), **args)[1] == 'not replaced'
    assert q8_reading(counts=(1, 2), **args)[1] == 'fixed'
    assert q8_reading(counts=(1, 2), **dict(args, drho=600.0))[1] == 'improved'
    assert q8_reading(counts=(1, 2), **dict(args, e_J_B=(0.04, 0.05)))[1] == 'not replaced'


# ================================================================ the record
@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT/'00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                cands.append((common if common.is_absolute() else ROOT/common).resolve().parent
                             / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_file(c/P4C3_REL/'manifest.json') and readable_dir(c/P4C3_REL):
            return c
    return None


def _need(path: Path) -> Path:
    if not readable_file(path):
        pytest.skip(f'{path} is absent or unreadable')
    return path


class Record:
    """The P4c3 tree, bound by its sha256 list (verified once)."""

    def __init__(self, root: Path):
        self.root = root
        self.dir = root/P4C3_REL
        man = _need(self.dir/'manifest.json')
        add = _need(self.dir/'manifest_addendum_1.json')
        self.manifest_sha256, self.addendum_sha256 = sha256(man), sha256(add)
        self.manifest = json.loads(man.read_text())
        self.addendum = json.loads(add.read_text())
        self.files = {k: v['sha256'] for k, v in self.manifest['files'].items()}
        self.files.update({k: v['sha256'] for k, v in self.addendum['files'].items()})
        self.actual = {}
        for dp, _dn, fn in os.walk(self.dir):
            for f in fn:
                p = Path(dp)/f
                rel = p.relative_to(self.dir).as_posix()
                if rel in ('manifest.json', 'manifest_addendum_1.json'):
                    continue
                _need(p)
                self.actual[rel] = (sha256(p), p.stat().st_size)

    def path(self, rel: str) -> Path:
        """A bound file: listed, with its listed sha256."""
        assert rel in self.files, f'{rel} is not in the sha256 list'
        assert self.actual.get(rel, (None,))[0] == self.files[rel], f'{rel} changed'
        return self.dir/rel

    def json(self, rel: str):
        return json.loads(self.path(rel).read_text())

    def npz(self, rel: str):
        with np.load(self.path(rel), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def _set(rec: 'Record', rel_dir: str) -> sg.SurrogateSet:
    """A surrogate set of the tree, both of its files bound."""
    rec.path(f'{rel_dir}/manifest.json')
    return sg.read(rec.path(f'{rel_dir}/surrogate.npz').parent)


def _bound_other(root: Path, rel: Path, pin: str) -> Path:
    p = _need(root/rel)
    assert sha256(p) == pin, f'{rel} is not the pinned file'
    return p


@pytest.fixture(scope='module')
def rec() -> Record:
    root = _runs_root()
    if root is None:
        pytest.skip('the P4c3 run of record (00runs/wp2_surrogate/2026-11-06/p4c3/) is absent '
                    'or unreadable')
    return Record(root)


@pytest.fixture(scope='module')
def p3(rec) -> Path:
    d = rec.root/P3_REL
    if not readable_dir(d):
        pytest.skip('the P3 run of record (00runs/wp2_surrogate/2026-10-20/p3/) is absent')
    return d


def _p3_file(p3: Path, rel: str) -> Path:
    return _bound_other(p3, Path(rel), P3_PINS[rel])


@pytest.fixture(scope='module')
def q39(rec) -> dict:
    return rec.json('readings/q3_q9.json')


@pytest.fixture(scope='module')
def q02(rec) -> dict:
    return rec.json('readings/q0_q2.json')


@pytest.fixture(scope='module')
def q8b(rec) -> dict:
    return rec.json('readings/q8b_20_59.json')


@pytest.fixture(scope='module')
def plane(rec) -> dict:
    z = rec.npz('export_record/plane/plane.npz')
    z['meta'] = json.loads(str(z['metadata'][()]))
    return z


@pytest.fixture(scope='module')
def ce(rec) -> dict:
    return rec.npz('export_record/ce_reference.npz')


@pytest.fixture(scope='module')
def k_ce(ce) -> float:
    return float(ce['k_combined'][0])


def _close(a, b, rtol, where=''):
    assert np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=0.0,
                       equal_nan=True), where


# ------------------------------------------------------------------ 1. binding
def test_tree_bound_by_its_sha256_list(rec):
    """manifest.json is the one of the writing (fa75f294...); its list
    sha256 (4414e2fc...) is the sha256 of the sha256sum-form list of its
    files and of the files on disk; 308 files, 364006882 B, none unlisted
    but the two manifests; the addendum (ba6f9118...) names that base,
    changes no base file and binds its three files."""
    m, a = rec.manifest, rec.addendum
    assert rec.manifest_sha256 == MANIFEST_SHA256
    assert m['sha256_list_sha256'] == LIST_SHA256
    files = m['files']
    text = ''.join(f'{files[k]["sha256"]}  {k}\n' for k in sorted(files))
    assert hashlib.sha256(text.encode()).hexdigest() == LIST_SHA256
    assert m['n_files'] == len(files) == N_FILES
    assert m['total_bytes'] == sum(v['bytes'] for v in files.values()) == TOTAL_BYTES
    assert rec.addendum_sha256 == ADDENDUM_SHA256
    assert a['base_manifest_sha256'] == MANIFEST_SHA256 and a['base_files_changed'] == []
    assert {k: v['sha256'] for k, v in a['files'].items()} == ADDENDUM_FILES
    assert not set(a['files']) & set(files)
    assert set(rec.actual) == set(files) | set(a['files'])
    for k, v in list(files.items())+list(a['files'].items()):
        assert rec.actual[k] == (v['sha256'], v['bytes']), k
    assert rec.files['readings/q3_q9.json'] == Q3Q9_SHA256
    assert rec.files['export_record/plane/plane.npz'] == PLANE_NPZ_SHA256


def test_readings_name_their_inputs(rec, q39, q8b):
    """The readings point at the bound files they were read from: the plane
    file's sha256, q8b's q3_q9 sha256, provenance.json's readings list,
    and the driver sha256 files beside the drivers."""
    assert q39['plane_npz_sha256'] == PLANE_NPZ_SHA256
    assert q8b['plane_npz_sha256'] == PLANE_NPZ_SHA256 and q8b['q3_q9_sha256'] == Q3Q9_SHA256
    prov = rec.json('readings/provenance.json')
    for name, h in prov['readings'].items():
        assert rec.files[f'readings/{name}'] == h, name
    for drv in ('p4c3_driver.py', 'q8b_20_59.py'):
        line = rec.path(f'driver/{drv}.sha256').read_text().split()
        assert line[0] == rec.files[f'driver/{drv}']
    assert q39['provenance']['driver_sha256'] == rec.files['driver/p4c3_driver.py']
    assert q8b['driver_sha256'] == rec.files['driver/q8b_20_59.py']


# ------------------------------------------------------------------ Q0, Q1
def test_q0_inputs_equal_p3(rec, p3, q02):
    """Q0: settings.xml of each seed is byte-identical to P3's gen file, and
    geometry.xml and materials.xml (the deck, F3.1) too; the reading
    passes."""
    geo, mat = (_p3_file(p3, f'gen/run_2101/{f}.xml').read_bytes()
                for f in ('geometry', 'materials'))
    for s in SEEDS:
        here = rec.path(f'gen/run_{s}/settings.xml').read_bytes()
        assert here == _p3_file(p3, f'gen/run_{s}/settings.xml').read_bytes(), s
        assert rec.path(f'gen/run_{s}/geometry.xml').read_bytes() == geo
        assert rec.path(f'gen/run_{s}/materials.xml').read_bytes() == mat
        r = q02['Q0']['per_seed'][str(s)]
        assert r['equal_P3'] and r['settings_sha256'] == hashlib.sha256(here).hexdigest()
    assert q02['Q0']['pass'] is True


def test_q1_check_verdicts_hold_e10(rec, q02):
    """Q1: every check (five replicas and the record) exits 0, passes, and
    its verdict holds E10 among E1-E4, E6, E8, all true; the readings say
    so."""
    exits = rec.json('readings/exits.json')
    assert set(exits.values()) == {0} and len(exits) == 12
    for d in [f'check_{s}' for s in SEEDS]+['check_record']:
        c = rec.json(f'{d}/check.json')
        assert c['pass'] is True, d
        assert set(c['verdicts']) == {'E1', 'E2', 'E3', 'E4', 'E6', 'E8', 'E10'}, d
        assert all(c['verdicts'].values()), d
        assert c['results']['E10']['pass'] is True
        exp = 'export_record' if d == 'check_record' else d.replace('check', 'export')
        assert q02['Q1']['R1']['exports'][exp]['E10_in_verdict'] is True
    assert q02['Q1']['pass'] is True
    assert all(q02['Q1'][k]['pass'] for k in ('R1', 'R2', 'R4a_prime', 'R5'))


def test_q1_r4_rederived(p3, q02, ce):
    """R4(a)': the CASMO-2 flux outside the kept slices 10-70 over the total,
    per group, <= 1e-3; R4(b)': L_rad = L - L_ax (L_ax = -J[0] + J[80] over
    the groups) of this export equals P3's (same histories) within 1e-9
    relative, and both readings equal these values."""
    phi = ce['z_flux__CASMO-2']
    out = (phi[:K0].sum(axis=0)+phi[K1+1:].sum(axis=0))/phi.sum(axis=0)
    assert np.all(out <= 1e-3)
    # the record's 1 - kept/total loses about eps/x (2.6e-12 relative here): 1e-9
    _close(q02['Q1']['R4a_prime']['per_group'], out, 1e-9, 'R4a')
    ce3 = np.load(_p3_file(p3, 'export_record/ce_reference.npz'))

    def lrad(z):
        J = z['z_axial_current__CASMO-2']
        return float(z['leakage'][0]-(-J[0].sum()+J[-1].sum()))
    here, there = lrad(ce), lrad(ce3)
    assert abs(here/there-1.0) <= 1e-9
    rb = q02['Q1']['R4b_prime_reported']
    assert rb['L_rad'] == pytest.approx(here, rel=1e-12)
    assert rb['k_combined'] == float(ce['k_combined'][0])


# ------------------------------------------------------------------ Q2 and E7c
def _mean_compare(a: dict, b) -> tuple:
    """G5: every floating mean array of P3's replica npz (no _std) against
    this export's, relative abs-max over P3's finite entries; equal finite
    masks."""
    worst, n = (0.0, None), 0
    for k in b.files:
        y = b[k]
        if k.endswith('_std') or not np.issubdtype(y.dtype, np.floating):
            continue
        assert k in a, k
        x = a[k]
        fin = np.isfinite(y)
        assert np.array_equal(fin, np.isfinite(x)), k
        n += 1
        den = np.abs(y[fin]).max() if fin.any() else 0.0
        e = float(np.abs(x[fin]-y[fin]).max()/den) if den > 0 else (
            0.0 if np.array_equal(x[fin], y[fin]) else np.inf)
        if e > worst[0]:
            worst = (e, k)
    return worst, n


def test_q2_same_histories_replica_arrays(rec, p3, q02):
    """Q2 (G5 ii, iii) per replica: k_combined within 1e-11 relative and
    every mean array of replica_<seed>.npz within 1e-9 relative abs-max of
    P3's (the std arrays only reported); the recorded worst mean array, its
    count (167) and k equal this module's; each reads 'same histories'.
    Kills M13 (the std arrays in the mean test move the worst to a _std
    key and double the count)."""
    for s in SEEDS:
        a = rec.npz(f'export_record/replica_{s}.npz')
        b = np.load(_p3_file(p3, f'export_record/replica_{s}.npz'))
        k, kp = float(a['CE__k_combined'][0]), float(b['CE__k_combined'][0])
        assert abs(k-kp)/abs(kp) <= 1e-11, s
        worst, n = _mean_compare(a, b)
        assert worst[0] <= 1e-9, (s, worst)
        r = q02['Q2']['replicas'][str(s)]
        assert r['n_mean_arrays'] == n == 167
        assert r['worst_mean_rel_absmax'][1] == worst[1]
        assert r['worst_mean_rel_absmax'][0] == pytest.approx(worst[0], rel=1e-9)
        assert r['k'] == [k, kp] and r['k_ok'] and r['mean_ok']
        assert r['reading'] == 'same histories'
    assert q02['Q2']['any_diverged'] is False


def test_q2_source_banks_and_runtimes(rec, p3, q02):
    """Q2 (G5 i): the sha256 of the source_bank dataset bytes equals P3's and
    the recorded one (kills M12: the state point files differ, their
    tallies do); E7c's t_tot is the state point runtime 'total' (kills
    M20), t_rep^c is the P4c1 pilot's 3604.48 s, not P3b's 3496.48 s, f =
    1.5, the stops f t_rep^c and 5 f t_rep^c (kills M18), and the
    checkpoint is judged on both bounds (kills M19)."""
    h5py = pytest.importorskip('h5py')

    def sp(path):
        with h5py.File(path, 'r') as f:
            return (hashlib.sha256(np.ascontiguousarray(f['source_bank'][()]).tobytes())
                    .hexdigest(), float(f['runtime']['total'][()]), int(f['source_bank'].shape[0]))
    e7 = q02['E7c_time_stops']
    for s in SEEDS:
        here = rec.path(f'back/run_{s}/statepoint.150.h5')
        bank, t_tot, n = sp(here)
        bank3 = sp(_p3_file(p3, f'back/run_{s}/statepoint.150.h5'))[0]
        assert bank == bank3, s
        assert sha256(here) != P3_PINS[f'back/run_{s}/statepoint.150.h5']
        r = q02['Q2']['replicas'][str(s)]
        assert r['bank_sha256'] == bank and r['bank_sha256_p3'] == bank3 and r['bank_equal']
        assert r['bank_sites'] == n == 50000
        assert e7['t_tot_s'][str(s)] == t_tot, s
    pil = json.loads(_bound_other(rec.root, P4C1_CHECK_REL, P4C1_CHECK_SHA256).read_text())
    t_rep = pil['results']['E7_prime']['E7c']['replicas'][0]['t_rep_s']
    f = 1.5
    assert e7['t_rep_c'] == t_rep and e7['f'] == f
    assert e7['per_replica_stop_s'] == pytest.approx(f*t_rep, rel=1e-15)
    assert e7['sum_stop_s'] == pytest.approx(len(SEEDS)*f*t_rep, rel=1e-15)
    tt = [e7['t_tot_s'][str(s)] for s in SEEDS]
    assert e7['sum_t_tot_s'] == pytest.approx(sum(tt), rel=1e-15)
    assert e7['worker_hours'] == pytest.approx(sum(tt)/3600.0, rel=1e-15)
    assert e7['per_replica_over'] == [s for s in SEEDS if e7['t_tot_s'][str(s)] > f*t_rep] == []
    cp = e7['checkpoint_2101']
    assert cp['t_tot'] == tt[0]
    assert cp['le_9000'] == (tt[0] <= 9000.0) and cp['le_f_t_rep'] == (tt[0] <= f*t_rep)
    assert e7['sum_over'] is (sum(tt) > len(SEEDS)*f*t_rep) is False


# ------------------------------------------------------------------ Q3
@pytest.fixture(scope='module')
def derived(plane) -> dict:
    """Q3's plane quantities of every structure, from the raw moments."""
    meta = plane['meta']
    assert meta['k0'] == K0 and meta['k1'] == K1 and tuple(meta['seeds']) == SEEDS
    raw = {q: np.stack([plane[f'replica_{s}__{q}'] for s in SEEDS])
           for q in ('J', 'T', 'S1', 'M00', 'M20', 'L', 'phi')}
    edges = meta['group_edges_ev_msrnoise']
    return {S: plane_quantities(raw, coarse_nest(edges['CASMO-8'], edges[S]), K0, K1)
            for S in STRUCTURES.values()}


def test_q3_plane_file_rederived(plane, derived, rec):
    """The exported plane file's pooled arrays equal this module's from the
    replica moments (1e-13 relative), the unresolved masks and sub-masks
    bit for bit, and D_plane is the OQ-43 rule of the export's Z set (its
    D4' at unresolved slices, D_J elsewhere), bit for bit."""
    for st, S in STRUCTURES.items():
        d = derived[S]
        for name in ('Sigma_tr_J', 'D_J', 'D_J_std', 'f', 'Sigma_L', 'J_z'):
            _close(plane[f'{S}__{name}'], d[name], 1e-13, f'{S} {name}')
        for name in ('unresolved', 'unresolved_sigma_tr', 'unresolved_J', 'unresolved_se'):
            assert np.array_equal(plane[f'{S}__{name}'], d[name]), (S, name)
        B = _set(rec, f'export_record/surrogate_z_{st}')
        assert B.sha256 == plane['meta']['z_set_sha256'][S]
        assert np.array_equal(plane[f'{S}__D_plane'], np.where(d['unresolved'], B.D,
                                                               plane[f'{S}__D_J']))


def test_q3_counts_both_rules(derived, q39, q8b, plane):
    """Q3's unresolved count per group, CASMO-2 of record: over the kept
    slices 10-70 (the original rule) 22 and 20 (J rule 22 and 19, se rule
    4 and 5), above the stop 12; over LZ slices 20-59 (the owner's
    post-results ruling) 1 and 2. CASMO-4 and -8 reported. The records
    (q3_q9, q8b, plane metadata) carry these counts and slices. Kills M8
    (the J rule alone gives 22 and 19)."""
    for S in STRUCTURES.values():
        m = derived[S]['unresolved']
        c_all = counts_in(m, K0, K0, K1)
        c_rul = counts_in(m, K0, *RULING)
        assert c_all == PIN['counts_10_70'][S] and c_rul == PIN['counts_20_59'][S], S
        st = S.lower()
        assert tuple(q39['structures'][st]['Q3']['unresolved_count_per_group']) == c_all
        assert tuple(plane['meta']['unresolved_counts_per_group'][S]['unresolved']) == c_all
        r = q8b['structures'][S]
        assert tuple(r['unresolved_count_per_group']) == c_rul
        assert tuple(r['unresolved_count_per_group_10_70']) == c_all
        for sub in ('unresolved_J', 'unresolved_se', 'unresolved_sigma_tr'):
            assert tuple(r[f'{sub}_count_per_group']) == counts_in(derived[S][sub], K0, *RULING)
            assert tuple(r[f'{sub}_count_per_group_10_70']) == counts_in(derived[S][sub], K0,
                                                                         K0, K1)
        absl = [[K0+i for i in np.flatnonzero(m[:, g])] for g in range(m.shape[1])]
        assert q39['structures'][st]['Q3']['unresolved_slices_abs_per_group'] == absl
        assert r['unresolved_slices_abs_per_group'] == [[x for x in a if RULING[0] <= x
                                                         <= RULING[1]] for a in absl]
    c2 = derived['CASMO-2']
    assert counts_in(c2['unresolved_J'], K0, K0, K1) == PIN['J_counts_10_70_c2']
    assert counts_in(c2['unresolved_se'], K0, K0, K1) == PIN['se_counts_10_70_c2']
    assert max(PIN['counts_10_70']['CASMO-2']) > 12 >= max(PIN['counts_20_59']['CASMO-2'])
    assert q39['Q3_reading']['stop_above_12'] is True
    assert tuple(q39['Q3_reading']['unresolved_count_per_group_casmo2']) == (22, 20)


def test_q3_ratios_f_and_sum_L(rec, p3, derived, q39):
    """Q3 reported: D_J/D4' per kept slice and group, and f per slice, equal
    the record's (1e-12); the prediction 'D_J/D4' above 1 in most resolved
    slices, largest in the thermal group of the fueled slices' holds;
    |3f - 1| over the fueled slices as recorded; sum L over all 80 LZ
    slices and 8 groups (replica mean) equals P3's L_rad (L - L_ax of P3's
    CE reference) within 1e-9 absolute and the recorded mean (kills M9:
    the kept slices alone give 3.6544e-3)."""
    ce3 = np.load(_p3_file(p3, 'export_record/ce_reference.npz'))
    J3 = ce3['z_axial_current__CASMO-2']
    lrad3 = float(ce3['leakage'][0]-(-J3[0].sum()+J3[-1].sum()))
    for st, S in STRUCTURES.items():
        B = _set(rec, f'export_record/surrogate_z_{st}')
        d = derived[S]
        ratio = d['D_J']/B.D
        q3 = q39['structures'][st]['Q3']
        _close(q3['per_slice_D_J_over_D4p'], ratio, 1e-12, st)
        _close(q3['per_slice_f'], d['f'], 1e-12, st)
        fu = np.isin(np.arange(K0, K1+1), FUELED)
        for g in range(B.groups):
            res = ~d['unresolved'][:, g]
            r = q3['D_J_over_D4p'][str(g)]
            assert r['n_resolved'] == int(res.sum())
            assert r['n_above_1'] == int((ratio[res, g] > 1).sum())
            assert r['fueled_n_resolved'] == int((res & fu).sum())
            assert r['fueled_max'] == pytest.approx(ratio[res & fu, g].max(), rel=1e-12)
            assert r['n_above_1'] > r['n_resolved']/2           # 'most resolved slices'
            x = np.abs(3.0*d['f'][fu, g]-1.0)
            assert q3['f'][str(g)]['fueled_max_abs_3f_minus_1'] == pytest.approx(x.max(),
                                                                                rel=1e-12)
        if S == 'CASMO-2':
            fm = [q3['D_J_over_D4p'][str(g)]['fueled_max'] for g in range(2)]
            assert fm[1] > fm[0]                                  # largest: thermal
    d = derived['CASMO-2']
    assert abs(d['sum_L_all']-lrad3) <= 1e-9
    assert d['sum_L_all'] == pytest.approx(PIN['sum_L'], rel=1e-14)
    assert abs(d['sum_L_kept']-lrad3) > 1e-7                     # the M9 reading misses
    sl = q39['Q3_sum_L']
    assert sl['mean'] == pytest.approx(d['sum_L_all'], rel=1e-14)
    assert sl['P3_L_rad'] == pytest.approx(lrad3, rel=1e-14)
    assert sl['kept_slices_only_mean'] == pytest.approx(d['sum_L_kept'], rel=1e-14)
    assert sl['within_1e-9_absolute'] and sl['within_1e-9_relative']


# ------------------------------------------------------------------ plane sets
@pytest.fixture(scope='module')
def sets(rec) -> dict:
    """Per structure: B (the export's Z set, D4', no Sigma_L), D (D_plane, no
    Sigma_L), L (D4' + Sigma_L), DL (with_plane_homogenization)."""
    out = {}
    for st in STRUCTURES:
        B = _set(rec, f'export_record/surrogate_z_{st}')
        DL = sg.with_plane_homogenization(B, rec.path('export_record/plane/plane.npz'))
        D = dataclasses.replace(B, D=DL.D, D_std=DL.D_std)
        L = dataclasses.replace(B, transverse_leakage=DL.transverse_leakage,
                                transverse_leakage_std=DL.transverse_leakage_std)
        out[st] = dict(B=B, D=D, L=L, DL=DL)
    return out


@pytest.fixture(scope='module')
def kfv(sets) -> dict:
    return {st: {n: sg.static_state(s, 8).k for n, s in v.items()} for st, v in sets.items()}


def test_plane_sets_reproduced(rec, sets, q39):
    """The plane set of each structure, made here from the exported Z set and
    plane file, has the sha256 of plane_sets/z_<st> and of the record; its
    base is the plane file's Z set (not the P3 record set); D and L sets
    are those of the record; Q8(a): it reads back and gives a static
    state; labels: PLANE_APPROXIMATIONS, 'diffusion_surrogate'."""
    for st, v in sets.items():
        DL = v['DL']
        r = q39['structures'][st]
        disk = _set(rec, f'plane_sets/z_{st}')
        assert DL.sha256 == disk.sha256 == r['plane_set_sha256'], st
        assert v['B'].sha256 == r['base_sha256'] and not v['B'].sha256.startswith(
            RECORD_SETS[st])
        assert v['D'].sha256 == r['D_set_sha256'] and v['L'].sha256 == r['L_set_sha256']
        assert tuple(disk.approximations) == sg.PLANE_APPROXIMATIONS
        assert disk.labels()['model_fidelity'] == sg.MODEL_FIDELITY == 'diffusion_surrogate'
        assert disk.provenance['plane']['plane_npz_sha256'] == PLANE_NPZ_SHA256
        assert r['read_ok'] is True
        assert sg.static_state(disk, 8).k > 0


# ------------------------------------------------------------------ Q4
@pytest.fixture(scope='module')
def s4(sets, ce, k_ce) -> dict:
    zf = ce['z_fission_production_unit_total'][K0:K1+1]
    out = {}
    for st, v in sets.items():
        DL = v['DL']
        out[st] = dict(
            DL=sg.static_comparison(DL, [sg.static_state(DL, m) for m in MS], k_ce,
                                    ce_fission_production=zf),
            B=sg.static_comparison(v['B'], sg.static_state(v['B'], 8), k_ce,
                                   ce_fission_production=zf))
    return out


def _own_e_J_fv(s, state) -> tuple[list, int]:
    """This module's e_J_fv: FV net +z current on the R - 1 interior slice
    faces (harmonic D of the two adjacent cells over the centre distance,
    unit production with the set's nu_sigma_f) against the CE axial current
    at unit production; abs-max per group."""
    dx = np.asarray(state.mesh.cell_widths, float)
    Dc, ns = np.asarray(state.problem['D']), np.asarray(state.problem['nu_sigma_f'])
    phi = state.phi0/((ns*state.phi0).sum(axis=0)*dx).sum()
    reg = np.asarray(state.region)
    a = np.flatnonzero(reg[1:] != reg[:-1])
    b = a+1
    Df = 2.0*Dc[:, a]*Dc[:, b]/(Dc[:, a]+Dc[:, b])
    J = (-Df*(phi[:, b]-phi[:, a])/(0.5*(dx[a]+dx[b]))).T
    Jce = s.axial_current[1:-1]/(s.nu_sigma_f*s.flux).sum()
    return [float(np.abs(J[:, g]-Jce[:, g]).max()/np.abs(Jce[:, g]).max())
            for g in range(s.groups)], J.shape[0]


def test_q4_s4_on_the_plane_set(rec, sets, s4, q39, k_ce):
    """Q4 (CASMO-2 of record; -4 and -8 reported): Delta rho at m = 2, 4, 8
    and its Richardson value, e_F, e_phi, e_J_fv (60 interior faces), sum
    |J_FV|/sum |J_CE|, S4's e_J and the balance residual sum equal the
    record. CE production per kept slice from the CE reference (D5), k_CE
    this export's. Kills M2 (via k), M4 (n_faces 60, the sum ratio over 62
    faces differs; e_J_fv itself is the same over 62 faces here), M17."""
    for st in STRUCTURES:
        c = s4[st]['DL']
        r = q39['structures'][st]['Q4_DL']
        assert r['k_ce'] == k_ce
        for m in MS:
            g, w = c['states'][str(m)], r['states'][str(m)]
            assert g['k_fv'] == pytest.approx(w['k_fv'], rel=K_RTOL)
            assert abs(g['delta_rho_pcm']-w['delta_rho_pcm']) <= DRHO_ATOL
            _close(w['e_F'], g['e_F'], E_RTOL)
            _close(w['e_phi'], g['e_phi'], E_RTOL)
            _close(w['e_phi_shape'], g['e_phi_shape'], E_RTOL)
            a = g['axial_current_fv']
            _close(w['e_J_fv'], a['e_J_fv'], E_RTOL, f'{st} {m}')
            assert w['max_e_J_fv'] == pytest.approx(max(a['e_J_fv']), rel=E_RTOL)
            _close(w['sum_abs_ratio_fv_over_ce'], a['sum_abs_ratio_fv_over_ce'], E_RTOL)
            assert w['n_faces'] == a['n_faces'] == 60
        ri = c['richardson']
        assert abs(r['richardson']['delta_rho_inf_pcm']-ri['delta_rho_inf_pcm']) <= DRHO_ATOL
        assert r['richardson']['observed_order'] == pytest.approx(ri['observed_order'], rel=1e-6)
        assert r['richardson']['pair'] == [4, 8]
        _close(r['e_J_fick_S4'], c['axial_current']['e_J'], 1e-12)
        _close(r['balance']['sum_residual'], c['balance']['sum_residual'], 1e-9)
        own, nf = _own_e_J_fv(sets[st]['DL'], sg.static_state(sets[st]['DL'], 8))
        assert nf == 60
        _close(own, c['states']['8']['axial_current_fv']['e_J_fv'], 1e-12)
    c2 = s4['casmo-2']['DL']['states']['8']
    assert abs(c2['delta_rho_pcm']-PIN['drho_DL_c2']) <= DRHO_ATOL
    _close(c2['axial_current_fv']['e_J_fv'], PIN['e_J_fv_DL'], E_RTOL)
    _close(c2['e_F'], PIN['e_F_DL'], E_RTOL)


def test_q4_identities_on_recorded_doubles(q39, ce):
    """Kernel free: every recorded Delta rho is 1e5 (1/k_CE - 1/k_FV) of the
    recorded doubles to 1e-11 pcm, k_CE this export's k_combined[0] bit for
    bit (kills M3: P3's k, 3e-14 relative away, moves Delta rho by 3e-9
    pcm; and M17, the sign)."""
    k = float(ce['k_combined'][0])
    assert k != P3_K_CE
    assert q39['k_ce'] == k and q39['k_ce_source'].startswith('this export_record')
    for st, rs in q39['structures'].items():
        for key in ('Q4_DL', 'B_m8'):
            r = rs[key]
            assert r['k_ce'] == k
            for m, w in r['states'].items():
                assert abs(w['delta_rho_pcm']-drho_pcm(k, w['k_fv'])) <= EXACT_PCM, (st, key, m)
                assert abs(drho_pcm(P3_K_CE, w['k_fv'])-w['delta_rho_pcm']) > 1e-9
        for n, kf in rs['Q5']['k_fv'].items():
            assert abs(rs['Q5']['delta_rho_pcm'][n]-drho_pcm(k, kf)) <= EXACT_PCM, (st, n)
        for n, v in rs['Q6'].items():
            assert abs(v['delta_rho_pcm']-drho_pcm(k, v['k_fv'])) <= EXACT_PCM, (st, n)


def test_q4_readings_and_predictions(s4, q39):
    """Q4 readings from the bands, CASMO-2 at m = 8: |Delta rho| 395.6 pcm
    <= 500 'adequate'; max e_J_fv 0.0505 <= 0.10 'axial currents
    preserved'. Predictions: Delta rho in [-200, +800] missed; e_J_fv <=
    0.10 holds; sum ratios in [0.95, 1.05]; residual sum -1.83e-4 +-
    0.5e-4."""
    c = s4['casmo-2']['DL']
    g = c['states']['8']
    a = g['axial_current_fv']
    r = q39['Q4_reading']
    assert r['m'] == 8 and r['structure'] == 'CASMO-2'
    assert abs(r['delta_rho_pcm']-g['delta_rho_pcm']) <= DRHO_ATOL
    assert r['delta_rho_reading'] == drho_reading(g['delta_rho_pcm']) == 'adequate'
    assert r['e_J_fv_reading'] == e_J_fv_reading(max(a['e_J_fv'])) == 'axial currents preserved'
    _close(r['max_e_J_fv'], max(a['e_J_fv']), E_RTOL)
    _close(r['e_F'], g['e_F'], E_RTOL)
    p = r['predictions']
    assert p['delta_rho_in_-200_800'] == (-200 <= g['delta_rho_pcm'] <= 800) is False
    assert p['e_J_fv_le_0.10'] == (max(a['e_J_fv']) <= 0.10) is True
    assert p['sum_abs_ratio_in_0.95_1.05'] == [0.95 <= x <= 1.05
                                              for x in a['sum_abs_ratio_fv_over_ce']]
    assert p['residual_sum_in_-1.83e-4_pm_0.5e-4'] == (
        abs(c['balance']['sum_residual']+1.83e-4) <= 0.5e-4) is True


# ------------------------------------------------------------------ Q5
def test_q5_attribution(rec, sets, kfv, q39, k_ce):
    """Q5 at m = 8 (every structure; CASMO-2 of record): the four sets' k
    equal the record's; s_D = ((B - D) + (L - DL))/2, s_Lt = ((B - L) + (D
    - DL))/2 and the interaction B - D - L + DL from this module's Delta
    rho equal the record's. CASMO-2: s_D 2663.8 pcm >= 1800 reads 'the
    plane-homogenized D accounts for the Fick's-law share'; predictions
    s_D in [1500, 2500] missed, s_Lt in [350, 600] holds. Kills M1a, M1b
    (one-sided shares), M2 (k_FV of B for every set), M16 (D with Sigma_L,
    or L with -Sigma_L)."""
    for st in STRUCTURES:
        r = q39['structures'][st]['Q5']
        d = {n: drho_pcm(k_ce, kfv[st][n]) for n in ('B', 'D', 'L', 'DL')}
        for n in d:
            assert kfv[st][n] == pytest.approx(r['k_fv'][n], rel=K_RTOL), (st, n)
            assert abs(d[n]-r['delta_rho_pcm'][n]) <= DRHO_ATOL, (st, n)
        s = shares(d)
        for key in ('s_D', 's_Lt', 'interaction'):
            assert abs(s[key]-r[key]) <= 10*DRHO_ATOL, (st, key)
        sr = shares(r['delta_rho_pcm'])
        for key in ('s_D', 's_Lt', 'interaction'):
            assert abs(sr[key]-r[key]) <= EXACT_PCM*10, (st, key)
        assert len({round(x, 3) for x in d.values()}) == 4
        assert d['D'] != pytest.approx(d['DL'], abs=1.0)
    rr = q39['Q5_reading']
    c2 = q39['structures']['casmo-2']['Q5']
    for key in ('s_D', 's_Lt', 'interaction'):
        assert abs(rr[key]-c2[key]) <= EXACT_PCM and abs(rr[key]-PIN[key]) <= 10*DRHO_ATOL
    assert rr['s_D_reading'] == s_D_reading(rr['s_D'])
    assert rr['s_D_reading'].startswith('the plane-homogenized D')
    assert rr['predictions']['s_D_in_1500_2500'] == (1500 <= rr['s_D'] <= 2500) is False
    assert rr['predictions']['s_Lt_in_350_600'] == (350 <= rr['s_Lt'] <= 600) is True


def test_q5_record_delta_rho_b_and_group_structure(rec, kfv, q39, k_ce):
    """Q5: with the same histories Delta rho_B equals the P4a record's
    2726.2 pcm within 0.01 pcm (s4.json, casmo-2, m = 8); the group
    structure reads on Delta rho_DL: |DL(CASMO-2) - DL(CASMO-8)| = 43.6
    <= 150 pcm, 'CASMO-2 adequate' (kills M14: on Delta rho_B the
    difference is 335 pcm)."""
    s4a = json.loads(_bound_other(rec.root, P4A_S4_REL, P4A_S4_SHA256).read_text())
    rec_b = s4a['structures']['casmo-2']['states']['8']['delta_rho_pcm']
    b = drho_pcm(k_ce, kfv['casmo-2']['B'])
    assert abs(b-rec_b) <= 0.01 and abs(b-PIN['drho_B_c2']) <= DRHO_ATOL
    r = q39['Q5_reading']
    assert r['delta_rho_B_P4a_record'] == rec_b and r['delta_rho_B_within_0.01_pcm'] is True
    assert abs(r['delta_rho_B']-b) <= DRHO_ATOL
    dl2, dl8 = (drho_pcm(k_ce, kfv[s]['DL']) for s in ('casmo-2', 'casmo-8'))
    assert abs(dl8-PIN['drho_DL_c8']) <= DRHO_ATOL
    gs = r['group_structure']
    assert abs(gs['delta_rho_DL_casmo2']-dl2) <= DRHO_ATOL
    assert abs(gs['delta_rho_DL_casmo8']-dl8) <= DRHO_ATOL
    assert abs(gs['abs_diff']-abs(dl2-dl8)) <= 2*DRHO_ATOL
    assert gs['reading'] == ('CASMO-2 adequate' if abs(dl2-dl8) <= 150.0 else
                             'a stated group-structure error') == 'CASMO-2 adequate'
    bb = [drho_pcm(k_ce, kfv[s]['B']) for s in ('casmo-2', 'casmo-8')]
    assert abs(bb[0]-bb[1]) > 150.0


# ------------------------------------------------------------------ Q6
def test_q6_variants(rec, plane, sets, q39, k_ce):
    """Q6 (every structure): D_Jf and the mean of ratios on the resolved
    slices only (the pooled mask keeps D4' elsewhere; the mean of ratios
    replaces both D_J and Sigma_L), and Sigma_tr,J interpolated at the
    unresolved slices (D_J elsewhere); each Delta rho against DL's, <= 50
    pcm 'immaterial'. CASMO-2: D_Jf -131.7 pcm 'material', mean of ratios
    -1.5, interpolated -2.7 'immaterial'. Kills M7 (the variants at
    unresolved slices)."""
    for st, S in STRUCTURES.items():
        v = sets[st]
        B, DL = v['B'], v['DL']
        mask = plane[f'{S}__unresolved']
        assert np.array_equal(plane[f'{S}__D_J_interp'][~mask], plane[f'{S}__D_J'][~mask])
        var = {
            'D_Jf': dataclasses.replace(DL, D=np.where(mask, B.D, plane[f'{S}__D_Jf'])),
            'mean_of_ratios': dataclasses.replace(
                DL, D=np.where(mask, B.D, plane[f'{S}__D_J_mean_of_ratios']),
                transverse_leakage=plane[f'{S}__Sigma_L_mean_of_ratios']),
            'interpolated_unresolved': dataclasses.replace(DL, D=plane[f'{S}__D_J_interp'])}
        _close(plane[f'{S}__D_Jf'], 3.0*plane[f'{S}__f']*plane[f'{S}__D_J'], 1e-14)
        dl = drho_pcm(k_ce, sg.static_state(DL, 8).k)
        r = q39['structures'][st]['Q6']
        for n, s in var.items():
            k = sg.static_state(s, 8).k
            assert k == pytest.approx(r[n]['k_fv'], rel=K_RTOL), (st, n)
            diff = drho_pcm(k_ce, k)-dl
            assert abs(r[n]['minus_DL_pcm']-diff) <= 2*DRHO_ATOL, (st, n)
            assert r[n]['reading'] == ('immaterial' if abs(diff) <= 50.0 else 'material')
            if st == 'casmo-2' and n == 'D_Jf':              # the M7 reading differs
                m7 = dataclasses.replace(s, D=plane[f'{S}__D_Jf'])
                assert abs(drho_pcm(k_ce, sg.static_state(m7, 8).k)-drho_pcm(k_ce, k)) > 1.0
    r = q39['structures']['casmo-2']['Q6']
    assert [r[n]['reading'] for n in ('D_Jf', 'mean_of_ratios', 'interpolated_unresolved')] == \
        ['material', 'immaterial', 'immaterial']


# ------------------------------------------------------------------ Q7
def test_q7_replica_spread(rec, plane, q39, k_ce):
    """Q7 (S6'): per replica, its own Z set (export_<seed>, kept 14..64-66)
    with D = its D4' at the POOLED unresolved slices and its own D_J
    elsewhere, Sigma_L its own; k at m = 8 equals the record's; se =
    1e5 sd(1/k_r, ddof 1)/sqrt(5) = 18.1 pcm <= 50 (the per-replica k_CE
    reading 23.4 pcm also <= 50). Kills M5 (per-replica masks move k by
    0.4-2.3 pcm), M6 (ddof 0: 16.2; no sqrt(5): 40.6)."""
    pooled = plane['CASMO-2__unresolved']
    ks, own = [], []
    r = q39['Q7']
    for s in SEEDS:
        B = _set(rec, f'export_{s}/surrogate_z_casmo-2')
        p = rec.npz(f'export_{s}/plane/plane.npz')
        meta = json.loads(str(p['metadata'][()]))
        a0, a1 = meta['k0'], meta['k1']
        assert meta['n_replicas'] == 1 and meta['z_set_sha256']['CASMO-2'] == B.sha256
        assert K0 <= a0 and a1 <= K1 and a1-a0+1 == B.n_regions
        m = pooled[a0-K0:a1-K0+1]
        x = dataclasses.replace(B, D=np.where(m, B.D, p['CASMO-2__D_J']),
                                D_std=np.where(m, B.D_std, 0.0),
                                transverse_leakage=p['CASMO-2__Sigma_L'],
                                transverse_leakage_std=np.zeros_like(B.D))
        k = sg.static_state(x, 8).k
        w = r['replicas'][str(s)]
        assert w['base_sha256'] == B.sha256 and w['kept'] == [a0, a1]
        assert w['n_masked'] == m.sum(axis=0).tolist()
        assert k == pytest.approx(w['k_fv'], rel=K_RTOL), s
        own_mask = np.where(p['CASMO-2__unresolved'], B.D, p['CASMO-2__D_J'])
        if not np.array_equal(own_mask, x.D):
            k5 = sg.static_state(dataclasses.replace(x, D=own_mask), 8).k
            assert abs(drho_pcm(k_ce, k5)-drho_pcm(k_ce, k)) > 0.1      # the M5 reading
        ko = float(rec.npz(f'export_{s}/ce_reference.npz')['k_combined'][0])
        assert w['k_ce_own'] == ko
        ks.append(k)
        own.append(drho_pcm(ko, k))
    se = 1e5*np.std(1.0/np.array(ks), ddof=1)/np.sqrt(len(SEEDS))
    se_own = np.std(own, ddof=1)/np.sqrt(len(SEEDS))
    _close(r['se_pcm'], se, E_RTOL)
    _close(r['se_pcm_own_k_ce'], se_own, E_RTOL)
    _close(se, PIN['q7_se'], E_RTOL)
    _close(se_own, PIN['q7_se_own_k'], E_RTOL)
    assert se <= 50.0 and se_own <= 50.0 and r['pass'] is True and r['n'] == 5


# ------------------------------------------------------------------ Q8
def test_q8_both_readings(s4, q39, q8b, derived):
    """Q8 with this module's values: (a) the plane set reads and gives a
    static state; (c) |Delta rho_DL| 395.6 <= 1000 at m = 8; (d) max e_J_fv
    0.0505 <= 0.15 and below set B's e_J_fv 0.2052 (not S4's Fick e_J
    0.350); (e) e_F 0.0094 <= 5 %; (f) Q7. (b) under the original rule
    (10-70: 22, 20) fails: 'not replaced' (q3_q9); under the owner's
    ruling (20-59: 1, 2) holds, and |Delta rho_DL| <= 500 with max e_J_fv
    <= 0.10: 'fixed' (q8b). Kills M10 (set B's Fick e_J recorded as B's)
    and M11 (Richardson or m = 4 values recorded)."""
    g = s4['casmo-2']['DL']['states']['8']
    eB = s4['casmo-2']['B']['states']['8']['axial_current_fv']['e_J_fv']
    eB_fick = s4['casmo-2']['B']['axial_current']['e_J']
    _close(eB, PIN['e_J_fv_B'], E_RTOL)
    eJ = g['axial_current_fv']['e_J_fv']
    m = derived['CASMO-2']['unresolved']
    args = dict(a=True, drho=g['delta_rho_pcm'], e_J_DL=eJ, e_J_B=eB, e_F=g['e_F'],
                q7=q39['Q7']['se_pcm'] <= 50.0)
    crit0, read0 = q8_reading(counts=counts_in(m, K0, K0, K1), **args)
    crit1, read1 = q8_reading(counts=counts_in(m, K0, *RULING), **args)
    assert (read0, read1) == ('not replaced', 'fixed')
    assert [k for k, v in crit0.items() if not v] == ['b'] and all(crit1.values())
    r = q39['Q8']
    assert r['reading'] == read0 and r['replaces_record'] is False
    assert [r['a_read_and_static_state'], r['b_unresolved_le_12'], r['c_abs_delta_rho_le_1000'],
            r['d_e_J_fv_le_0.15_and_below_B'], r['e_e_F_le_0.05'], r['f_Q7']] == \
        list(crit0.values())
    v = r['values']
    assert abs(v['delta_rho_DL']-g['delta_rho_pcm']) <= DRHO_ATOL
    rich = s4['casmo-2']['DL']['richardson']['delta_rho_inf_pcm']
    m4 = s4['casmo-2']['DL']['states']['4']
    assert abs(v['delta_rho_DL']-rich) > 1.0 and abs(v['delta_rho_DL']-m4['delta_rho_pcm']) > 1.0
    _close(v['e_F_DL'], g['e_F'], E_RTOL)
    assert abs(v['e_F_DL']/m4['e_F']-1.0) > 1e-3
    _close(v['max_e_J_fv_DL'], max(eJ), E_RTOL)
    _close(v['max_e_J_fv_B'], max(eB), E_RTOL)
    assert abs(v['max_e_J_fv_B']-max(eB_fick)) > 0.1
    _close(v['Q7_se_pcm'], q39['Q7']['se_pcm'], 1e-15)
    q = q8b['Q8']
    assert q['reading'] == read1 == 'fixed' and q['replaces_record'] is True
    assert q['reading_q3_q9_original'] == read0
    assert tuple(q['casmo2_counts_20_59']) == counts_in(m, K0, *RULING) == (1, 2)
    assert tuple(q['casmo2_counts_10_70_reported']) == counts_in(m, K0, K0, K1) == (22, 20)
    assert q['b_unresolved_le_12_over_20_59'] is True
    assert all(q['other_criteria_from_q3_q9'].values())
    assert q['values_from_q3_q9'] == r['values']
    assert q8b['slice_range_abs'] == list(RULING) and q8b['n_slices'] == 40
    assert q8b['kept_range_record'] == [K0, K1]
    stops = q39['stops']
    assert stops['Q3_count_above_12'] and stops['Q8_not_replaced']
    assert not (stops['Q7_fails'] or stops['abs_delta_rho_DL_above_2000']
                or stops['static_state_refuses'])


# ------------------------------------------------------------------ Q9
def test_q9_wording(rec, q39):
    """Q9: the record states that every reading is static, that D_J is
    current-weighted and not fitted while the e_J check shares its
    histories with the weights, that Sigma_L is tallied, that the record
    surrogate and P4b's kernels stay as history, and that the set is a
    'diffusion surrogate'; the plane set's approximations say the same."""
    text = ' '.join(q39['Q9']).lower()
    for phrase in ('static', 'current-weighted', 'not fitted', 'shares its histories',
                   'tallied', 'stay as history', 'diffusion surrogate', "p4b's kernels"):
        assert phrase in text, phrase
    for h in RECORD_SETS.values():
        assert h in text
    disk = _set(rec, 'plane_sets/z_casmo-2')
    ap = ' '.join(disk.approximations)
    assert 'current-weighted' in ap and 'transverse-leakage' in ap
