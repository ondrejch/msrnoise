"""TFM-C E3 (TASK-20261207-02): the two-group multigroup (MG) opt-in of
tools/tfm_c.py, the injection runs (mg-fixed-source generate --inject-group),
mg-inject-assemble and mg-gates on a campaign 'E3' config. Nothing here runs
OpenMC transport.

Every reference is derived here, independently of the tool:

* The exact two-group infinite medium in mpmath (40 digits): A = diag(sigma_a
  + out-scatter) - scatter[to, from] off the diagonal, the type-t production
  p_t[h] = f_t[h] nu_sigma_f[h] with f_0 = 1 - sum_f beta_fh and f_f = beta_fh
  of the FISSIONING group h; the injection columns J[t, g] = p_t . A^-1 e_g and
  moments M[m, t, g] = m! p_t . (A^-1 V^-1)^m A^-1 e_g; the absorption moments;
  k_inf, beta_eff, T_s, Lambda_s from the Perron vector of the born-type
  matrix. The absorber response of card E3 (closure E) by a direct solve of
  the (G + C) flux-precursor system at s = i omega at criticality (nu_sigma_f
  / k), not by the tool's transfer-function formula.
* The born-type arrays from injection columns, the jackknife, the verdict
  rule (pass iff |d| <= delta, resolved iff se <= delta/5, card Constraints)
  and the assembly layout (sites j = g n + b, columns = joint / s_b) written
  out here.

E3-M1 (G = 1 neutrality): mg-generate on configs/tfm/mg_v7_infinite_1g.yaml
and mg_v8_slab_1g.yaml writes deck and run-input files whose sha256 equal
those the base tool (tools/tfm_c.py at df21c0f1, before E3) writes, pinned
below (generated with the base tool by the test author, same layout,
relative paths). The pins need the openmc Python API of the venv
(importorskip); a changed config or material is reported as such.

Gates scoring (E3-M2 to E3-M6) runs on synthetic injection exports written
here in the tool's export layout: exact columns with a known batch scatter
(pass), a 0.3 % column error (fail, resolved), a large scatter (unresolved,
never counted as pass), and responses substituted by monkeypatching
``_e3_responses`` so that the abs-max denominator, the per-detector
discrimination and the jackknife are each visible. One end-to-end run uses
the real responses.

Record-backed (skipped when the gitignored run of record is absent; set
MSRNOISE_E3_RECORD_DIR to the r1-back directory from a worktree): the
recorded columns re-derive E3-M3 and E3-M4, the recorded responses E3-M5,
against the references here; the group-0 injection run re-exports bitwise.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mpmath
import numpy as np
import pytest
import yaml

from path_probe import readable_dir

ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(f'{name}_for_tfm_c_e3',
                                                  ROOT / 'tools' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TC = _load_tool('tfm_c')

CFG_1G = {'mg_v7_infinite_1g.yaml': 'b9b6be518bdc46a46db740428a0ab96465b31e630a77abecf51664b4fabea95b',
          'mg_v8_slab_1g.yaml': '3a01ebf16e833cd20004973c5b5b415e274772e1d8fd79a40dcb7715be1fbe54'}
MAT_1G_SHA = 'f5df3fa593f51c408bf458d873fd2af06753584377a46ccb59938d65866252b9'
CFG_2G = ROOT / 'configs' / 'tfm' / 'mg_v7_infinite_2g.yaml'
MAT_2G = ROOT / 'configs' / 'materials' / 'msr_2g_flowing.yaml'

# E3-M1: sha256 of what the base tool (df21c0f1) writes for seed 1 of each 1-G config
M1_BASE = {
    'mg_v7_infinite_1g.yaml': {
        'deck/geometry.xml': '594855806baa005a84f9d62f44e6a02d4b97987ed5148703c4746258c41e13d2',
        'deck/materials.xml': '3574ec111fd813e025326c1b5ac976cec1e9167b5fefbee23902bf030aafe80c',
        'deck/mg_model.json': '0006c492947b308f53b3240f37bf3423693a262cc1d456496cef64e6d20f45eb',
        'deck/mgxs.h5': '204c67ab517d4876025f3526738a4369880b34287bb8d9bfe76316ecf483020d',
        'eig_seed1/geometry.xml': '594855806baa005a84f9d62f44e6a02d4b97987ed5148703c4746258c41e13d2',
        'eig_seed1/materials.xml': '3574ec111fd813e025326c1b5ac976cec1e9167b5fefbee23902bf030aafe80c',
        'eig_seed1/mgxs.h5': '204c67ab517d4876025f3526738a4369880b34287bb8d9bfe76316ecf483020d',
        'eig_seed1/settings.xml': '115000420571575af78fe4497bbee1109e455f3dec32b6fbf3d32ca7147b6299',
        'eig_seed1/tallies.xml': 'f5f7964ae043da27029e4a41d01f00bee6ebaaab042ede24e943ef830375794f'},
    'mg_v8_slab_1g.yaml': {
        'deck/geometry.xml': 'b8a07c4b27356584acadbd253cb4495b831e61f3b5cbe8544e7d1389746a47dc',
        'deck/materials.xml': '3574ec111fd813e025326c1b5ac976cec1e9167b5fefbee23902bf030aafe80c',
        'deck/mg_model.json': '0ad3fab67d68461b3fdb4aea52d494541a99313afe61338d2ef57e57b71fb703',
        'deck/mgxs.h5': '204c67ab517d4876025f3526738a4369880b34287bb8d9bfe76316ecf483020d',
        'eig_seed1/geometry.xml': 'b8a07c4b27356584acadbd253cb4495b831e61f3b5cbe8544e7d1389746a47dc',
        'eig_seed1/materials.xml': '3574ec111fd813e025326c1b5ac976cec1e9167b5fefbee23902bf030aafe80c',
        'eig_seed1/mgxs.h5': '204c67ab517d4876025f3526738a4369880b34287bb8d9bfe76316ecf483020d',
        'eig_seed1/settings.xml': 'ebf9c6db781db459057901617c63d436ae3f57694431a07c59021cccf086a0b9',
        'eig_seed1/tallies.xml': '7581e47da57a6aad83d6d1f8b6e8adfe07ec405946047ba5c9b5af909b39c033'}}

EDGES = [1.0e-5, 6.25e-1, 2.0e+7]
W = (1.0e-2, 1.0, 1.0e+2)
P3 = {'executable_sha256': 'c9cf7cfe23aafcb2fc6239b62135c3875842d469981c73d87fe7f4dea0490d44',
      'libopenmc_sha256': 'd02cc69bd8b854b70ea50453c16c3afe92f01b2079c4afc120a29c41cf7724b7',
      'commit_hash_printed': '1f95c65b97d0fc14cfaf0b358ad8058e56f84bd8'}

# medium M2 (msr_2g_flowing at u = 0), written out here
MAT_M2 = {'name': 'msr_2g_flowing', 'groups': 2,
          'medium': {'D': [1.45, 0.85], 'v': [1.8e+7, 4.0e+5], 'sigma_a': [2.0e-3, 1.73e-2],
                     'nu_sigma_f': [1.0e-3, 2.02e-2], 'u': 0.0,
                     'scatter': [[0.0, 0.0], [8.3e-3, 0.0]], 'chi_prompt': [1.0, 0.0]},
          'precursors': [{'beta': [6.4e-3, 6.4e-3], 'chi': [1.0, 0.0], 'lambda': 0.0784}]}
# a harder medium: group-dependent beta (fissioning group), two families with their own
# spectra, a prompt spectrum with a thermal part, and upscatter (scatter[to][from])
MAT_X = {'name': 'e3_test_x', 'groups': 2,
         'medium': {'D': [1.30, 0.70], 'v': [1.5e+7, 3.0e+5], 'sigma_a': [3.0e-3, 2.1e-2],
                    'nu_sigma_f': [2.0e-3, 2.6e-2], 'u': 0.0,
                    'scatter': [[0.0, 4.0e-4], [9.1e-3, 0.0]], 'chi_prompt': [0.95, 0.05]},
         'precursors': [{'beta': [2.0e-3, 5.0e-3], 'chi': [1.0, 0.0], 'lambda': 0.0124},
                        {'beta': [1.5e-3, 3.5e-3], 'chi': [0.7, 0.3], 'lambda': 0.305}]}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ============================================================ references (mpmath)

mp = type(mpmath.mp)()          # a private context: the global mpmath precision is untouched
mp.dps = 40


class Exact:
    """The exact two-group infinite medium of a material dict (mpmath)."""

    def __init__(self, mat):
        md = mat['medium']
        self.G = G = int(mat['groups'])
        self.D = [mp.mpf(x) for x in md['D']]
        self.v = [mp.mpf(x) for x in md['v']]
        self.sa = [mp.mpf(x) for x in md['sigma_a']]
        self.nsf = [mp.mpf(x) for x in md['nu_sigma_f']]
        sc = [[mp.mpf(x) for x in row] for row in md['scatter']]          # [to][from]
        self.sc = sc
        self.out = [sum(sc[to][h] for to in range(G)) for h in range(G)]
        self.A = mp.matrix(G, G)
        for i in range(G):
            for j in range(G):
                self.A[i, j] = (self.sa[i] + self.out[i]) if i == j else -sc[i][j]
        self.Ainv = mp.inverse(self.A)
        self.Vinv = mp.diag([1 / x for x in self.v])
        fams = mat['precursors']
        self.C = len(fams)
        self.lam = [mp.mpf(f['lambda']) for f in fams]
        self.beta = [[mp.mpf(b) for b in f['beta']] for f in fams]      # [f][h]
        chi = [[mp.mpf(x) for x in md['chi_prompt']]] + [[mp.mpf(x) for x in f['chi']]
                                                        for f in fams]
        self.chi = chi                                                   # [u][g]
        btot = [sum(self.beta[f][h] for f in range(self.C)) for h in range(G)]
        self.p = [[(1 - btot[h]) * self.nsf[h] for h in range(G)]] + \
            [[self.beta[f][h] * self.nsf[h] for h in range(G)] for f in range(self.C)]
        self.T = 1 + self.C

    def _row(self, vec_row, mat):
        return [sum(vec_row[h] * mat[h, g] for h in range(self.G)) for g in range(self.G)]

    def ops(self):
        step = self.Ainv * self.Vinv
        return [self.Ainv, step * self.Ainv, step * step * self.Ainv]

    def moments(self):
        """M[m][t][g] (production) and Ab[m][g] (absorption)."""
        ops = self.ops()
        M = [[[math.factorial(m) * x for x in self._row(self.p[t], ops[m])]
              for t in range(self.T)] for m in range(3)]
        Ab = [[math.factorial(m) * x for x in self._row(self.sa, ops[m])] for m in range(3)]
        return M, Ab

    def born_matrix(self, m=0):
        """B[t][u] = m-th moment of type-t production per type-u birth."""
        op = self.ops()[m]
        return [[sum(self.p[t][h] * op[h, g] * self.chi[u][g] * math.factorial(m)
                     for h in range(self.G) for g in range(self.G))
                 for u in range(self.T)] for t in range(self.T)]

    def perron(self):
        B = mp.matrix(self.born_matrix(0))
        x = mp.matrix([1] * self.T)
        for _ in range(400):                    # power iteration (positive matrix)
            y = B * x
            s = sum(y)
            x = y / s
        k = sum(B * x)
        return k, [x[i] for i in range(self.T)]

    def constants(self):
        k, x = self.perron()
        B0, B1 = self.born_matrix(0), self.born_matrix(1)
        prod = [sum(B0[t][u] * x[u] for u in range(self.T)) for t in range(self.T)]
        tot = sum(prod)
        T_s = sum(B1[t][u] * x[u] for t in range(self.T) for u in range(self.T)) / tot
        return {'k_inf': k, 'x': x, 'beta': [prod[t] / tot for t in range(1, self.T)],
                'T_s': T_s, 'Lambda_s': T_s / k}

    def absorber(self, omega, group, eps):
        """Births and production at the fission instant per unit time, the
        absorber source a e_group, a = -eps sigma_a,g phi0_g, phi0 = A^-1
        sum_u chi_u x_u (unit birth rate), at criticality (nu_sigma_f / k):
        a direct solve of the flux-precursor system."""
        k, x = self.perron()
        G, C = self.G, self.C
        birth = [sum(self.chi[u][g] * x[u] for u in range(self.T)) for g in range(G)]
        phi0 = self.Ainv * mp.matrix(birth)
        a = -mp.mpf(eps) * self.sa[group] * phi0[group]
        out_b, out_p = [], []
        for om in omega:
            s = mp.mpc(0, om)
            n = G + C
            Mx = mp.matrix(n, n)
            rhs = mp.matrix(n, 1)
            for g in range(G):
                for h in range(G):
                    Mx[g, h] = self.A[g, h] + (s / self.v[g] if g == h else 0) \
                        - self.chi[0][g] * self.p[0][h] / k
                for f in range(C):
                    Mx[g, G + f] = -self.chi[1 + f][g] * self.lam[f]
            rhs[group] = a
            for f in range(C):
                Mx[G + f, G + f] = s + self.lam[f]
                for h in range(G):
                    Mx[G + f, h] = -self.p[1 + f][h] / k
            sol = mp.lu_solve(Mx, rhs)
            phi = [sol[g] for g in range(G)]
            births = sum(self.p[0][h] * phi[h] for h in range(G)) / k + \
                sum(self.lam[f] * sol[G + f] for f in range(C))
            prod = sum(self.nsf[h] * phi[h] for h in range(G)) / k
            out_b.append(complex(births))
            out_p.append(complex(prod))
        return {'births': np.array(out_b), 'production': np.array(out_p),
                'rate': float(self.sa[group] * phi0[group]), 'strength': float(a)}

    def kappa1(self, omega):
        """1-norm condition number of the double-precision flux-precursor
        matrix at s = i omega (the near-pole bound C kappa_1 eps, NRH 41)."""
        k = float(self.perron()[0])
        G, C = self.G, self.C
        s = 1j * omega
        Mx = np.zeros((G + C, G + C), dtype=complex)
        for g in range(G):
            for h in range(G):
                Mx[g, h] = float(self.A[g, h]) + (s / float(self.v[g]) if g == h else 0) \
                    - float(self.chi[0][g]) * float(self.p[0][h]) / k
            for f in range(C):
                Mx[g, G + f] = -float(self.chi[1 + f][g]) * float(self.lam[f])
        for f in range(C):
            Mx[G + f, G + f] = s + float(self.lam[f])
            for h in range(G):
                Mx[G + f, h] = -float(self.p[1 + f][h]) / k
        return float(np.linalg.cond(Mx, 1))


EX_M2 = Exact(MAT_M2)
EX_X = Exact(MAT_X)
M_M2, AB_M2 = EX_M2.moments()
M_M2 = np.array([[[float(v) for v in r] for r in m] for m in M_M2])        # (3, T, G)
AB_M2 = np.array([[float(v) for v in r] for r in AB_M2])                   # (3, G)


def _hand_columns_m2():
    """J[t, g] of M2 written out by hand (lower-triangular A): a0 = sigma_a0 +
    r, a1 = sigma_a1; A^-1 e0 = (1/a0, r/(a0 a1)), A^-1 e1 = (0, 1/a1)."""
    sa0, sa1, r = 2.0e-3, 1.73e-2, 8.3e-3
    a0, a1 = sa0 + r, sa1
    nsf = (1.0e-3, 2.02e-2)
    b = 6.4e-3
    col = [(1 / a0, r / (a0 * a1)), (0.0, 1 / a1)]
    return np.array([[(1 - b) * (nsf[0] * c[0] + nsf[1] * c[1]) for c in col],
                     [b * (nsf[0] * c[0] + nsf[1] * c[1]) for c in col]])


# ======================================================== config loader (X)

def _write_cfg(tmp_path, base: Path, mutate=None, mat_src: Path | None = None,
               mat_mutate=None, name='c.yaml') -> Path:
    cfg = yaml.safe_load(base.read_text())
    d = tmp_path / 'configs' / 'tfm'
    m = tmp_path / 'configs' / 'materials'
    d.mkdir(parents=True, exist_ok=True)
    m.mkdir(parents=True, exist_ok=True)
    src = mat_src or (base.parent / cfg['material']).resolve()
    mat = yaml.safe_load(src.read_text())
    if mat_mutate:
        mat_mutate(mat)
    (m / src.name).write_text(yaml.safe_dump(mat))
    cfg['material'] = f'../materials/{src.name}'
    if mutate:
        mutate(cfg)
    p = d / name
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_shipped_2g_config_loads_with_the_override_applied():
    """mg_v7_infinite_2g.yaml: three edges, the two-group material at u = 0
    through material_overrides (the file's sha256, the effective content's
    hash, the override recorded); the 1-G config records no override."""
    cfg = TC.load_config(CFG_2G)
    c = cfg['content']
    assert c['campaign'] == 'E3' and c['mg_library']['group_edges_eV'] == EDGES
    assert c['source_energy_eV'] == 1.0e+6       # above edges[1]: inside the structure
    assert c['injection'] == {'seeds': [7301, 7302], 'particles': 10000000, 'batches': 10,
                              'meshes': ['B1']}
    assert c['meshes'] == {'B1': {'dims': [1, 1, 1]}}
    assert c['geometry']['boundary'] == 'reflective'
    mat = cfg['material']
    assert mat['content']['medium']['u'] == 0.0 and mat['content']['groups'] == 2
    assert yaml.safe_load(MAT_2G.read_text())['medium']['u'] == 20.0
    assert mat['sha256'] == sha256(MAT_2G)
    assert mat['overrides']['u'] == 0.0
    cfg1 = TC.load_config(ROOT / 'configs' / 'tfm' / 'mg_v7_infinite_1g.yaml')
    assert 'overrides' not in cfg1['material']


@pytest.mark.parametrize('case', ['1g_material_three_edges', '2g_material_two_edges',
                                  'four_edges', 'edges_not_increasing', 'override_u1',
                                  'override_extra_key', 'override_int', 'no_override_flowing',
                                  'seeds_one', 'seeds_repeated', 'seed_is_eigen_seed',
                                  'seeds_three', 'injection_mesh_unknown',
                                  'source_above_structure', 'source_below_structure'])
def test_load_config_refusals(tmp_path, case):
    base2, base1 = CFG_2G, ROOT / 'configs' / 'tfm' / 'mg_v7_infinite_1g.yaml'

    def edges3(c):
        c['mg_library']['group_edges_eV'] = list(EDGES)
    muts = {
        '1g_material_three_edges': (base1, edges3),
        '2g_material_two_edges': (base2, lambda c: c['mg_library'].update(
            group_edges_eV=[1.0e-5, 2.0e+7])),
        'four_edges': (base2, lambda c: c['mg_library'].update(
            group_edges_eV=[1.0e-5, 1.0, 1.0e+3, 2.0e+7])),
        'edges_not_increasing': (base2, lambda c: c['mg_library'].update(
            group_edges_eV=[1.0e-5, 3.0e+7, 2.0e+7])),
        'override_u1': (base2, lambda c: c.update(material_overrides={'u': 1.0})),
        'override_extra_key': (base2, lambda c: c.update(
            material_overrides={'u': 0.0, 'D': [1.0, 1.0]})),
        'override_int': (base2, lambda c: c.update(material_overrides={'u': 0})),
        'no_override_flowing': (base2, lambda c: c.pop('material_overrides')),
        'seeds_one': (base2, lambda c: c['injection'].update(seeds=[7301])),
        'seeds_repeated': (base2, lambda c: c['injection'].update(seeds=[7301, 7301])),
        'seed_is_eigen_seed': (base2, lambda c: c['injection'].update(seeds=[1, 7302])),
        'seeds_three': (base2, lambda c: c['injection'].update(seeds=[7301, 7302, 7303])),
        'injection_mesh_unknown': (base2, lambda c: c['injection'].update(meshes=['B9'])),
        'source_above_structure': (base2, lambda c: c.update(source_energy_eV=3.0e+7)),
        'source_below_structure': (base2, lambda c: c.update(source_energy_eV=1.0e-6)),
    }
    base, mut = muts[case]
    p = _write_cfg(tmp_path, base, mut)
    with pytest.raises(ValueError):
        TC.load_config(p)


def test_load_config_accepts_the_written_copy(tmp_path):
    """The refusal tests' writer is sound: an unmutated copy loads, the
    override applied, and a one-group copy loads with its two edges."""
    cfg = TC.load_config(_write_cfg(tmp_path, CFG_2G))
    assert cfg['material']['content']['medium']['u'] == 0.0
    one = TC.load_config(_write_cfg(tmp_path, ROOT / 'configs' / 'tfm' / 'mg_v7_infinite_1g.yaml',
                                    name='one.yaml'))
    assert one['content']['mg_library']['group_edges_eV'] == [1.0e-5, 2.0e+7]


# ======================================================== E3-M1: G = 1 neutrality

def _gen_1g(tmp_path, cfg_name):
    """mg-generate seed 1 of a shipped 1-G config in a copy of the layout,
    with relative paths (the records do not depend on where the tree is)."""
    base = ROOT / 'configs' / 'tfm' / cfg_name
    w = tmp_path / cfg_name.split('.')[0]
    (w / 'configs' / 'tfm').mkdir(parents=True)
    (w / 'configs' / 'materials').mkdir(parents=True)
    shutil.copy(base, w / 'configs' / 'tfm' / cfg_name)
    mrel = yaml.safe_load(base.read_text())['material']
    msrc = (base.parent / mrel).resolve()
    shutil.copy(msrc, w / 'configs' / 'materials' / msrc.name)
    cwd = os.getcwd()
    os.chdir(w)
    try:
        TC.mg_generate(f'configs/tfm/{cfg_name}', 'root', seeds=[1])
    finally:
        os.chdir(cwd)
    return w / 'root', base, msrc


@pytest.mark.parametrize('cfg_name', sorted(M1_BASE))
def test_e3_m1_one_group_decks_are_byte_identical_to_the_base_tool(tmp_path, cfg_name):
    """E3-M1: every deck and run-input file mg-generate writes for a 1-G
    config has the sha256 the base tool (df21c0f1) writes."""
    pytest.importorskip('openmc')
    root, base, msrc = _gen_1g(tmp_path, cfg_name)
    assert sha256(base) == CFG_1G[cfg_name], 'the shipped 1-G config changed: retarget M1_BASE'
    assert sha256(msrc) == MAT_1G_SHA, 'the 1-G material changed: retarget M1_BASE'
    got = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob('*'))
           if p.is_file() and p.name not in ('campaign.json', 'tfm_c_mg_spec.json')}
    assert got == M1_BASE[cfg_name]
    model = json.loads((root / 'deck' / 'mg_model.json').read_text())
    assert 'overrides' not in model['material']
    spec = json.loads((root / 'eig_seed1' / 'tfm_c_mg_spec.json').read_text())
    assert spec['constants']['k_inf'] == pytest.approx(1.0, rel=1e-15)
    assert 'groups' not in spec['constants']        # the 1-G constants keep their keys


# ======================================================== constants and the MG library (L)

def _expected_library(mat):
    md = mat['medium']
    D, sa, nsf = (np.array(md[k]) for k in ('D', 'sigma_a', 'nu_sigma_f'))
    sc = np.array(md['scatter'])                       # [to][from]
    beta = np.array([p['beta'] for p in mat['precursors']])       # (C, G) fissioning group
    st = 1.0 / (3.0 * D)
    out = sc.sum(axis=0)
    inout = sc.T.copy()                                # [g_in][g_out]
    inout[0, 0], inout[1, 1] = st[0] - sa[0] - out[0], st[1] - sa[1] - out[1]
    return {'total': st, 'absorption': sa, 'scatter': inout,
            'prompt_nu_fission': (1.0 - beta.sum(axis=0)) * nsf,
            'delayed_nu_fission': beta * nsf[None, :],
            'chi_prompt': np.array(md['chi_prompt']),
            'chi_delayed': np.array([p['chi'] for p in mat['precursors']]),
            'decay_rate': np.array([p['lambda'] for p in mat['precursors']]),
            'inverse_velocity': 1.0 / np.array(md['v'])}


@pytest.mark.parametrize('mat', [MAT_M2, MAT_X], ids=['M2', 'X'])
def test_material_constants_mg_against_the_exact_medium(mat):
    """k_inf, beta_eff (per family), T_s and Lambda_s from the mpmath Perron
    vector; Sigma_t, self-scatter and the [g_in][g_out] scatter matrix from
    the material written out here; material_constants dispatches G = 2."""
    c = TC.material_constants(mat)
    ex = Exact(mat).constants()
    assert c['groups'] == 2
    assert abs(c['k_inf'] / float(ex['k_inf']) - 1) <= 1e-13
    assert rel(c['beta'], [float(b) for b in ex['beta']]) <= 1e-12
    assert abs(c['beta_total'] / float(sum(ex['beta'])) - 1) <= 1e-12
    assert abs(c['T_s'] / float(ex['T_s']) - 1) <= 1e-12
    assert abs(c['Lambda_s'] / float(ex['Lambda_s']) - 1) <= 1e-12
    assert rel(c['birth_fraction_by_type'], [float(v) for v in ex['x']]) <= 1e-12
    lib = _expected_library(mat)
    assert np.array_equal(np.array(c['scatter_matrix_in_out']), lib['scatter'])
    assert np.array_equal(np.array(c['sigma_t']), lib['total'])
    assert rel(c['self_scatter'], np.diag(lib['scatter'])) <= 1e-15
    assert np.allclose(np.array(c['sigma_s']), lib['total'] - lib['absorption'], rtol=1e-15)
    assert c['n_families'] == len(mat['precursors'])


def test_material_constants_mg_m2_hand_values():
    """M2 by hand: one spectrum (fast), so x = column sums / k and beta_eff =
    the delayed share of production = 6.4e-3 (beta equal in both groups)."""
    J = _hand_columns_m2()
    c = TC.material_constants_mg(MAT_M2)
    k = J[:, 0].sum()
    assert abs(c['k_inf'] / k - 1) <= 1e-13
    assert abs(c['beta'][0] / 6.4e-3 - 1) <= 1e-12
    assert rel(c['birth_fraction_by_type'], J[:, 0] / k) <= 1e-12


def test_material_constants_mg_refuses_nonpositive_self_scatter():
    bad = json.loads(json.dumps(MAT_M2))
    bad['medium']['D'] = [1.45, 25.0]                  # Sigma_t1 = 0.0133 < sigma_a1
    with pytest.raises(ValueError, match='self-scatter'):
        TC.material_constants_mg(bad)
    diag = json.loads(json.dumps(MAT_M2))
    diag['medium']['scatter'] = [[1.0e-3, 0.0], [8.3e-3, 0.0]]
    with pytest.raises(ValueError, match='diagonal'):
        TC.mg_arrays(diag)


@pytest.mark.parametrize('mat', [MAT_M2, MAT_X], ids=['M2', 'X'])
def test_write_mg_library_mg_values_and_file(tmp_path, mat):
    """The two-group library record and the HDF5 file read back by openmc:
    Sigma_t = 1/(3D), absorption, P0 matrix [g_in][g_out] with the
    self-scatter, prompt (1 - sum_f beta_fg) nu_sigma_f,g and delayed beta_fg
    nu_sigma_f,g of the fissioning group g, spectra, decay rates, 1/v; group
    0 the highest energy; write_mg_library dispatches G = 2."""
    openmc = pytest.importorskip('openmc')
    p = tmp_path / 'mgxs.h5'
    rec = TC.write_mg_library(mat, {'group_edges_eV': EDGES, 'temperature_K': 294.0}, p,
                              mat['name'])
    exp = _expected_library(mat)
    v = rec['values']
    assert rec['groups'] == 2 and rec['group_edges_eV'] == EDGES
    for k in ('total', 'absorption', 'prompt_nu_fission', 'delayed_nu_fission', 'chi_prompt',
              'chi_delayed', 'decay_rate', 'inverse_velocity'):
        assert np.allclose(np.array(v[k]), exp[k], rtol=1e-15, atol=0), k
    assert np.allclose(np.array(v['scatter_matrix'])[:, :, 0], exp['scatter'], rtol=1e-15,
                       atol=0)
    lib = openmc.MGXSLibrary.from_hdf5(str(p))
    xs = lib.get_by_name(mat['name'])
    assert list(lib.energy_groups.group_edges) == EDGES
    assert np.allclose(xs.total[0], exp['total'], rtol=1e-15, atol=0)
    assert np.allclose(xs.absorption[0], exp['absorption'], rtol=1e-15, atol=0)
    assert np.allclose(np.asarray(xs.scatter_matrix[0])[:, :, 0], exp['scatter'], rtol=1e-15,
                       atol=0)
    assert np.allclose(xs.prompt_nu_fission[0], exp['prompt_nu_fission'], rtol=1e-15, atol=0)
    assert np.allclose(xs.delayed_nu_fission[0], exp['delayed_nu_fission'], rtol=1e-15, atol=0)
    assert np.allclose(xs.chi_prompt[0], exp['chi_prompt'], rtol=1e-15, atol=0)
    assert np.allclose(xs.chi_delayed[0], exp['chi_delayed'], rtol=1e-15, atol=0)
    assert np.allclose(xs.decay_rate[0], exp['decay_rate'], rtol=1e-15, atol=0)
    assert np.allclose(xs.inverse_velocity[0], exp['inverse_velocity'], rtol=1e-15, atol=0)
    # total = absorption + every scatter out of the group (in-group included)
    assert np.allclose(exp['scatter'].sum(axis=1) + exp['absorption'], exp['total'],
                       rtol=1e-14, atol=0)


# ======================================================== exact reference (R)

@pytest.mark.parametrize('mat', [MAT_M2, MAT_X], ids=['M2', 'X'])
def test_infinite_injection_reference_against_mpmath(mat):
    """J, M[m] (m! (A^-1 V^-1)^m A^-1) and the absorption moments."""
    ref = TC.infinite_injection_reference(mat)
    M, Ab = Exact(mat).moments()
    M = np.array([[[float(v) for v in r] for r in m] for m in M])
    Ab = np.array([[float(v) for v in r] for r in Ab])
    assert ref['M'].shape == M.shape
    for m in range(3):
        assert rel(ref['M'][m], M[m]) <= 1e-13, m
        assert rel(ref['absorption'][m], Ab[m]) <= 1e-13, m
    assert np.array_equal(ref['J'], ref['M'][0])


def test_infinite_injection_reference_m2_by_hand():
    assert rel(TC.infinite_injection_reference(MAT_M2)['J'], _hand_columns_m2()) <= 1e-14
    # nothing produced by a thermal injection reaches group 0 (no upscatter): J[:, 1] uses
    # nu_sigma_f,1 / a1 only
    J = TC.infinite_injection_reference(MAT_M2)['J']
    assert abs(J.sum(axis=0)[1] / (2.02e-2 / 1.73e-2) - 1) <= 1e-14


@pytest.mark.parametrize('mat', [MAT_M2, MAT_X], ids=['M2', 'X'])
def test_infinite_transfer_against_moments(mat):
    """J_t(s; g) at s = 0 is J and its s-derivative -M1 (finite difference
    at |s| = 1e-6 x the slowest rate), the sign convention exp(+i omega t)."""
    ref = TC.infinite_injection_reference(mat)
    assert rel(TC.infinite_transfer(mat, 0.0), ref['J']) <= 1e-14
    h = 1e-4
    d = (TC.infinite_transfer(mat, h) - TC.infinite_transfer(mat, -h)) / (2 * h)
    assert rel(-d.real, ref['M'][1]) <= 1e-6


@pytest.mark.parametrize('group', [0, 1])
def test_infinite_absorber_response_against_the_direct_solve(group):
    """Closure E's exact response (births and production at the fission
    instant) against the flux-precursor solve, every omega of W and a wider
    set, absorber in each group; strength and rate recorded. Near the
    critical 1/omega pole the bound is 10 kappa_1 eps per omega, kappa_1 of
    the double-precision system (NRH 41; measured margin >= 200x on owl's
    native and the Haswell OpenBLAS kernels)."""
    om = list(W) + [3.0e-3, 0.3, 30.0, 1.0e+3]
    r = TC.infinite_absorber_response(MAT_M2, om, group, 1.0)
    e = EX_M2.absorber(om, group, 1.0)
    eps = np.finfo(float).eps
    for i, w in enumerate(om):
        bound = 10.0 * EX_M2.kappa1(w) * eps
        for det in ('births', 'production'):
            assert abs(r[det][i] - e[det][i]) <= bound * abs(e[det][i]), (det, w)
    assert abs(r['rate_per_unit_birth'] / e['rate'] - 1) <= 1e-13
    assert abs(r['strength'] / e['strength'] - 1) <= 1e-13
    # births and production differ (the delayed filter acts on births only)
    assert rel(r['births'], r['production']) > 1e-4


def test_infinite_absorber_response_refuses_several_spectra():
    with pytest.raises(ValueError, match='one birth spectrum'):
        TC.infinite_absorber_response(MAT_X, list(W), 1, 1.0)


def test_reference_identities_hold_and_refuse_a_perturbed_reference(monkeypatch):
    """The closed forms agree with msrnoise.tfm.manufactured_mg; a relative
    error of 1e-9 in the columns (far above roundoff, far below 1e-6) is
    refused, and so is 1e-8 in the response."""
    _, checks = TC._e3_reference_identities(MAT_M2)
    assert checks['columns_moments_max_rel'] <= 1e-13
    real = TC.infinite_injection_reference

    def off(mat):
        out = real(mat)
        out['M'] = out['M'] * (1 + 1e-9)
        return out
    monkeypatch.setattr(TC, 'infinite_injection_reference', off)
    with pytest.raises(ValueError, match='identities'):
        TC._e3_reference_identities(MAT_M2)
    monkeypatch.setattr(TC, 'infinite_injection_reference', real)
    real_r = TC.infinite_absorber_response

    def off_r(*a, **k):
        out = real_r(*a, **k)
        out['births'] = out['births'] * (1 + 1e-8)
        return out
    monkeypatch.setattr(TC, 'infinite_absorber_response', off_r)
    with pytest.raises(ValueError, match='identities'):
        TC._e3_reference_identities(MAT_M2)


def test_preregistered_constants():
    """The card's E3 numbers in the tool."""
    assert TC.E3_W == W
    assert TC.E3_ABSORBER_GROUP == 1 and TC.E3_EPS == 1.0
    assert TC.E3_TOL == {'M3': (2.0e-3, 4.0e-4), 'M4': (5.0e-3, 1.0e-3), 'M5': (2.0e-3, 4.0e-4)}
    assert TC.E3_DISCRIMINATION == (5.0e-2, 1.0e-2)
    assert TC.E3_SEEDS == (7301, 7302)
    assert TC.E3_BUDGET == {'particles': 10000000, 'batches': 10, 'threads': '12',
                            'wall_max_s': 7200.0}
    assert TC.E3_IDENTITY_RTOL == {'columns': 1e-12, 'response': 1e-10}
    assert TC.E3_DETECTORS == ('births', 'production')


# ======================================================== verdict rule and jackknife (G3, G4)

def test_verdict_rule():
    """Pass iff |d| <= delta, resolved iff se <= delta/5 (never z)."""
    tol = (2.0e-3, 4.0e-4)
    v = TC._verdict(np.array([1.9e-3, -1.0e-3]), np.array([3.9e-4, 1e-5]), tol)
    assert v['pass'] and v['resolved'] and v['verdict'] == 'pass'         # z = 4.9
    v = TC._verdict(np.array([0.0, 1.0e-5]), np.array([1.0e-3, 1e-5]), tol)
    assert v['pass'] and not v['resolved'] and v['verdict'] == 'unresolved'   # z = 0
    v = TC._verdict(np.array([2.1e-3]), np.array([1e-4]), tol)
    assert not v['pass'] and v['resolved'] and v['verdict'] == 'fail'
    v = TC._verdict(np.array([-2.1e-3]), np.array([5e-4]), tol)
    assert v['verdict'] == 'unresolved'
    v = TC._verdict(np.array([2.0e-3]), np.array([4.0e-4]), tol)          # both bounds inclusive
    assert v['verdict'] == 'pass'


def test_jackknife_formula():
    """sqrt((n - 1)/n sum |x_i - mean|^2) over axis 0, complex values by the
    summed real and imaginary variances; for delete-1 means of a sample it is
    the standard error of the mean."""
    rng = np.random.default_rng(3)
    vals = rng.normal(size=(7, 3)) + 1j * rng.normal(size=(7, 3))
    n = 7
    want = np.sqrt((n - 1) / n * (np.abs(vals - vals.mean(axis=0)) ** 2).sum(axis=0))
    assert np.allclose(TC._jackknife(vals), want, rtol=1e-14, atol=0)
    x = rng.normal(size=(10,))
    loo = (x.sum() - x) / 9
    assert abs(float(TC._jackknife(loo)) / (x.std(ddof=1) / math.sqrt(10)) - 1) <= 1e-12


# ======================================================== batch values (I4)

def _fake_statepoints(tmp_path, batches, tally_id=41):
    """Statepoints 1..nb as OpenMC writes them: results[:, :, 0] the running
    sum of the batch values, [:, :, 1] the running sum of squares."""
    h5py = pytest.importorskip('h5py')
    nb = len(batches)
    paths = {}
    s = np.zeros_like(batches[0])
    q = np.zeros_like(batches[0])
    for b in range(1, nb + 1):
        s = s + batches[b - 1]
        q = q + batches[b - 1] ** 2
        p = tmp_path / f'statepoint.{b:02d}.h5'
        with h5py.File(p, 'w') as f:
            g = f.create_group(f'tallies/tally {tally_id}')
            g['n_realizations'] = b
            g['results'] = np.stack([s, q], axis=-1)
        paths[b] = p
    return paths


def test_batch_values_difference_the_running_sums(tmp_path):
    pytest.importorskip('h5py')
    rng = np.random.default_rng(11)
    xb = [rng.uniform(0.5, 1.5, size=(6, 2)) for _ in range(5)]
    paths = _fake_statepoints(tmp_path, xb)
    spec = {'tallies': {'t': {'id': 41, 'scores': ['nu-fission', 'prompt-nu-fission']}}}
    out, checks = TC._batch_values(paths, spec, 5)
    for j, sc in enumerate(('nu-fission', 'prompt-nu-fission')):
        assert np.allclose(out['t'][sc], np.stack([x[:, j] for x in xb]), rtol=1e-13, atol=0)
    assert checks['t'] <= 1e-13


def test_batch_values_refuse_an_inconsistent_sum_of_squares(tmp_path):
    h5py = pytest.importorskip('h5py')
    xb = [np.full((2, 1), float(b + 1)) for b in range(4)]
    paths = _fake_statepoints(tmp_path, xb)
    with h5py.File(paths[4], 'r+') as f:
        r = f['tallies/tally 41/results']
        r[:, :, 1] = r[:, :, 1] * 1.01
    with pytest.raises(ValueError, match='SUM_SQ'):
        TC._batch_values(paths, {'tallies': {'t': {'id': 41, 'scores': ['x']}}}, 4)


def test_batch_values_refuse_a_wrong_realization_count(tmp_path):
    h5py = pytest.importorskip('h5py')
    xb = [np.ones((2, 1)) for _ in range(3)]
    paths = _fake_statepoints(tmp_path, xb)
    with h5py.File(paths[2], 'r+') as f:
        del f['tallies/tally 41/n_realizations']
        f['tallies/tally 41/n_realizations'] = 3
    with pytest.raises(ValueError, match='realizations'):
        TC._batch_values(paths, {'tallies': {'t': {'id': 41, 'scores': ['x']}}}, 3)


def _fake_inject_run(d: Path, nb=3):
    """An injection run directory in the tool's layout (inputs, spec,
    run_info.json, statepoint.<b>.h5 with stand-in bytes), consistent."""
    d.mkdir(parents=True)
    for i, n in enumerate(TC.RUN_INPUTS):
        (d / n).write_bytes(f'input {i} {n}'.encode())
    inputs = {n: sha256(d / n) for n in TC.RUN_INPUTS}
    sps = {}
    for b in range(1, nb + 1):
        (d / f'statepoint.{b}.h5').write_bytes(bytes(range(b, b + 64)))
        sps[f'statepoint.{b}.h5'] = sha256(d / f'statepoint.{b}.h5')
    (d / TC.SPEC).write_text(json.dumps({'kind': 'injection', 'phase': TC.PHASE,
                                         'inputs_sha256': inputs,
                                         'settings': {'batches': nb}}))
    (d / TC.RUN_INFO).write_text(json.dumps({'tool': 'tfm_c mg-run', 'returncode': 0,
                                             'inputs_sha256': inputs,
                                             'statepoints_sha256': sps}))
    return sps


def test_load_inject_run_checks_every_statepoint_sha256(tmp_path):
    """The run record's per-statepoint sha256 is checked for every batch: the
    consistent run loads (paths and sha256 by batch); one byte of statepoint
    2 changed after the run is refused, as is a changed input."""
    sps = _fake_inject_run(tmp_path / 'run')
    info, spec, paths, shas = TC._load_inject_run(tmp_path / 'run')
    assert sorted(paths) == [1, 2, 3]
    assert shas == {b: sps[f'statepoint.{b}.h5'] for b in (1, 2, 3)}
    p = tmp_path / 'run' / 'statepoint.2.h5'
    raw = bytearray(p.read_bytes())
    raw[10] ^= 0x01
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match='differs from the run record'):
        TC._load_inject_run(tmp_path / 'run')
    _fake_inject_run(tmp_path / 'run2')
    (tmp_path / 'run2' / 'settings.xml').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed after generation'):
        TC._load_inject_run(tmp_path / 'run2')


# ======================================================== synthetic injection exports

def _binary(ok=True):
    return {'sha256': P3['executable_sha256'] if ok else '0' * 64,
            'libopenmc': {'sha256': P3['libopenmc_sha256']},
            'commit_hash_printed': P3['commit_hash_printed'], 'version': '0.15.3'}


def write_export(d: Path, g: int, cols_batch: np.ndarray, ab_batch: np.ndarray, s, *,
                 G=2, C=1, mesh_dims=(1, 1, 1), cfg_sha=None, deck='d' * 64, seed=None,
                 wall=600.0, threads='12', budget_source='config', binary=None,
                 particles=10000000, host='tnas', edges=EDGES):
    """An injection export in the tool's layout (tfm_c_mg_injection.npz +
    manifest.json) from the intended COLUMNS per batch: cols_batch (nb, 3, T,
    n, n) [batch, m, t, d, b], ab_batch (nb, 3, n, n); the export holds the
    joint values per source neutron, column x s_b."""
    s = np.asarray(s, dtype=float)
    nb = cols_batch.shape[0]
    joint = cols_batch * s[None, None, None, None, :]
    jab = ab_batch * s[None, None, None, :]
    pr = joint[:, :, 0]                                    # (nb, m, d, b)
    dl = np.moveaxis(joint[:, :, 1:], 2, -1)               # (nb, m, d, b, f)

    def stats(x):
        return x.mean(axis=0), x.std(axis=0, ddof=1) / math.sqrt(nb)
    arr = {}
    p = 'B1_'
    for stem, x in (('inj_prompt_nu_fission_mom', pr), ('inj_delayed_nu_fission_mom', dl),
                    ('inj_absorption_mom', jab)):
        m_, sd = stats(x)
        arr[f'{p}{stem}_mean'], arr[f'{p}{stem}_std'], arr[f'{p}{stem}_batch'] = m_, sd, x
    nu = pr + dl.sum(axis=-1)
    arr[f'{p}inj_nu_fission_mom_mean'], arr[f'{p}inj_nu_fission_mom_std'] = stats(nu)
    arr[f'{p}inj_nu_fission_mom_batch'] = nu
    arr[f'{p}source_fraction'] = s
    arr[f'{p}mesh_dims'] = np.array(mesh_dims)
    d.mkdir(parents=True)
    np.savez(d / TC.INJ_NPZ, **arr)
    n = int(np.prod(mesh_dims))
    man = {'kind': TC.KIND_INJ, 'phase': TC.INJ_PHASE, 'campaign': 'E3',
           'case_name': 'mg_v7_infinite_2g',
           'injection': {'group': g, 'n_groups': G, 'group_edges_eV': list(edges)},
           'config': {'path': 'c.yaml', 'sha256': cfg_sha or sha256(CFG_2G), 'config_hash': 'h'},
           'material': {'path': 'm.yaml', 'sha256': sha256(MAT_2G), 'config_hash': 'h'},
           'deck_sha256': deck,
           'budget': {'n_particles': particles, 'n_batches': nb, 'n_realizations': nb,
                      'seed': (7301, 7302)[g] if seed is None else seed},
           'budget_source': budget_source, 'omp_num_threads': threads,
           'run_wall_time_s': wall, 'run_host': {'hostname': host},
           'openmc_run_binary': binary or _binary(), 'run_inputs_sha256': {'settings.xml': 'x'},
           'statepoint_sha256': 's' * 64,
           'meshes': {'B1': {'prefix': p, 'n_bins': n, 'dims': list(mesh_dims),
                             'lower_left': [0.0, 0.0, 0.0],
                             'upper_right': [20.0, 100.0, 100.0]}},
           'delayed_families': C, 'constants': {},
           'kernel_export': {'sha256': sha256(d / TC.INJ_NPZ)}}
    (d / TC.MANIFEST).write_text(json.dumps(man))
    return d


def _pattern(nb, amp, phase=0):
    e = np.array([(-1.0) ** ((i + phase) % 2) * (1 + 0.37 * ((i * 7) % 5 - 2)) for i in range(nb)])
    e = e - e.mean()
    return amp * e / np.max(np.abs(e))


def _exact_batches(nb=10, amp=1e-4, scale=None):
    """Per group g (nb, 3, T, 1, 1) column batches and (nb, 3, 1, 1)
    absorption batches: the exact M2 columns x (1 + amp e_i)."""
    out = []
    for g in range(2):
        e = _pattern(nb, amp, phase=g)
        col = M_M2[:, :, g].copy()
        if scale is not None:
            col = col * scale(g)
        cb = col[None, :, :, None, None] * (1 + e)[:, None, None, None, None]
        ab = AB_M2[:, g][None, :, None, None] * (1 + e)[:, None, None, None]
        out.append((cb, ab))
    return out


def _campaign(tmp_path, batches, **kw):
    """campaign root with campaign.json, inject/g<g>/export and the
    assembled inject/columns; per-group keyword overrides as kw['per'][g]."""
    root = tmp_path / 'camp'
    (root / 'inject').mkdir(parents=True)
    (root / TC.CAMPAIGN).write_text(json.dumps({'phase': TC.PHASE,
                                                'config': {'sha256': sha256(CFG_2G)}}))
    per = kw.pop('per', {})
    dirs = []
    for g, (cb, ab) in enumerate(batches):
        dirs.append(write_export(root / 'inject' / f'g{g}' / 'export', g, cb, ab, [1.0],
                                 **{**kw, **per.get(g, {})}))
    TC.inject_assemble([str(d) for d in dirs], root / 'inject' / 'columns')
    return root


# ======================================================== mg-inject-assemble (I5-I9)

def _random_columns(rng, nb, T, n):
    base = rng.uniform(0.2, 2.0, size=(3, T, n, n))
    e = rng.normal(scale=1e-2, size=(nb, 3, T, n, n))
    ab0 = rng.uniform(0.2, 2.0, size=(3, n, n))
    ea = rng.normal(scale=1e-2, size=(nb, 3, n, n))
    return base[None] * (1 + e), ab0[None] * (1 + ea)


def test_inject_assemble_layout_two_bins_two_families(tmp_path):
    """n = 2 bins with unequal source fractions, C = 2 families, G = 2: the
    columns are joint / s_b, sites j = g n + b (group-major), the family
    axis moved to the type axis, batches, std, absorption, nu-fission, and
    the manifest counts; the exports given in reverse group order."""
    rng = np.random.default_rng(5)
    nb, C, n, s = 4, 2, 2, np.array([0.25, 0.75])
    cols = [_random_columns(rng, nb, 1 + C, n) for _ in range(2)]
    d = [write_export(tmp_path / f'g{g}', g, cols[g][0], cols[g][1], s, C=C, mesh_dims=(2, 1, 1))
         for g in range(2)]
    TC.inject_assemble([str(d[1]), str(d[0])], tmp_path / 'cols')
    man, a = TC.load_injection_columns(tmp_path / 'cols')
    assert [tuple(x) for x in a['sites']] == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert a['moments'].shape == (3, 3, 2, 4) and a['moments_batch'].shape == (nb, 3, 3, 2, 4)
    for g in range(2):
        for b in range(n):
            j = g * n + b
            cb, ab = cols[g]
            assert np.allclose(a['moments'][:, :, :, j], cb.mean(axis=0)[:, :, :, b],
                               rtol=1e-14, atol=0)
            assert np.allclose(a['moments_batch'][:, :, :, :, j], cb[:, :, :, :, b], rtol=1e-14,
                               atol=0)
            assert np.allclose(a['moments_std'][:, :, :, j],
                               cb.std(axis=0, ddof=1)[:, :, :, b] / math.sqrt(nb), rtol=1e-12,
                               atol=0)
            assert np.allclose(a['absorption'][:, :, j], ab.mean(axis=0)[:, :, b], rtol=1e-14,
                               atol=0)
            assert np.allclose(a['absorption_batch'][:, :, :, j], ab[:, :, :, b], rtol=1e-14,
                               atol=0)
            assert np.allclose(a['absorption_std'][:, :, j],
                               ab.std(axis=0, ddof=1)[:, :, b] / math.sqrt(nb), rtol=1e-12,
                               atol=0)
            assert np.allclose(a['nu_fission_moments'][:, :, j],
                               cb.mean(axis=0).sum(axis=1)[:, :, b], rtol=1e-13, atol=0)
    assert np.array_equal(a['P'], a['moments'][0])
    assert np.array_equal(a['edges_eV'], np.array(EDGES))
    assert np.array_equal(a['source_fraction'], s)
    assert man['n_groups'] == 2 and man['n_bins'] == 2 and man['n_types'] == 3
    assert man['n_sites'] == 4 and man['n_batches'] == nb and man['delayed_families'] == 2
    assert [e['group'] for e in man['exports']] == [0, 1]
    assert man['checks']['sum_over_types_vs_nu_fission_max_rel'] <= 1e-13


@pytest.mark.parametrize('case', ['same_group_twice', 'missing_group', 'batches_differ',
                                  'config_differs', 'deck_differs', 'edges_differ',
                                  'npz_changed'])
def test_inject_assemble_refusals(tmp_path, case):
    cb, ab = _exact_batches()[0]
    cb1, ab1 = _exact_batches()[1]
    g0 = write_export(tmp_path / 'g0', 0, cb, ab, [1.0])
    kw = {'same_group_twice': None, 'missing_group': None,
          'batches_differ': dict(), 'config_differs': dict(cfg_sha='0' * 64),
          'deck_differs': dict(deck='e' * 64),
          'edges_differ': dict(edges=[1.0e-5, 1.0, 2.0e+7]), 'npz_changed': dict()}[case]
    if case == 'same_group_twice':
        g1 = write_export(tmp_path / 'g0b', 0, cb, ab, [1.0])
        dirs = [g0, g1]
    elif case == 'missing_group':
        dirs = [g0]
    elif case == 'batches_differ':
        dirs = [g0, write_export(tmp_path / 'g1', 1, cb1[:9], ab1[:9], [1.0])]
    else:
        g1 = write_export(tmp_path / 'g1', 1, cb1, ab1, [1.0], **kw)
        if case == 'npz_changed':
            with np.load(g1 / TC.INJ_NPZ) as z:
                arr = {k: z[k] for k in z.files}
            arr['B1_inj_absorption_mom_mean'] = arr['B1_inj_absorption_mom_mean'] * 2
            np.savez(g1 / TC.INJ_NPZ, **arr)
        dirs = [g0, g1]
    match = {'same_group_twice': 'exactly once', 'missing_group': 'exactly once',
             'batches_differ': 'batch count', 'config_differs': 'config differs',
             'deck_differs': 'deck differs', 'edges_differ': 'group edges',
             'npz_changed': 'differs from its manifest'}[case]
    with pytest.raises(ValueError, match=match):
        TC.inject_assemble([str(x) for x in dirs], tmp_path / 'cols')
    assert not (tmp_path / 'cols' / TC.MANIFEST).exists()


# ======================================================== born-type arrays (B1-B4)

def _perron_power(B):
    x = np.ones(B.shape[0]) / B.shape[0]
    for _ in range(5000):
        y = B @ x
        x = y / y.sum()
    return float((B @ x).sum()), x


def test_born_type_from_injection_against_a_written_out_construction():
    """n = 2 bins, G = 2, C = 2, born types with distinct spectra, sites in a
    shuffled order: the born-type columns sum_g chi_u[g] J[(b, g)], x the
    Perron vector of the (T n) x (T n) M0 matrix (power iteration here),
    nu_bt, de_bt (family last), the moment set and the absorption moments
    weighted by x."""
    rng = np.random.default_rng(17)
    T, n, G = 3, 2, 2
    sites = [(1, 0), (0, 1), (0, 0), (1, 1)]
    Pm = rng.uniform(0.1, 1.0, size=(3, T, n, 4))
    Ab = rng.uniform(0.1, 1.0, size=(3, n, 4))
    chi = np.array([[0.9, 0.1], [1.0, 0.0], [0.6, 0.4]])
    out = TC.born_type_from_injection(Pm, Ab, sites, chi, n)
    j = {s: i for i, s in enumerate(sites)}
    gm = np.zeros((3, T, T, n, n))
    am = np.zeros((3, T, n, n))
    for u in range(T):
        for b in range(n):
            for g in range(G):
                gm[:, :, u, :, b] += chi[u, g] * Pm[:, :, :, j[(b, g)]]
                am[:, u, :, b] += chi[u, g] * Ab[:, :, j[(b, g)]]
    big = np.block([[gm[0, t, u] for u in range(T)] for t in range(T)])
    k, x = _perron_power(big)
    x = x.reshape(T, n)
    assert abs(out['k'] / k - 1) <= 1e-12
    assert np.allclose(out['x'], x, rtol=1e-11, atol=0)
    nu = np.einsum('tudb,ub->udb', gm[0], x)
    de = np.moveaxis(np.einsum('tudb,ub->tudb', gm[0, 1:], x), 0, -1)
    tot = np.einsum('mtudb,ub->mtdb', gm, x)
    absm = np.einsum('mudb,ub->umdb', am, x)
    assert np.allclose(out['nu_bt'], nu, rtol=1e-11, atol=0)
    assert out['de_bt'].shape == (T, n, n, 2)
    assert np.allclose(out['de_bt'], de, rtol=1e-11, atol=0)
    assert np.allclose(out['absorption'], absm, rtol=1e-11, atol=0)
    ms = out['moment_set']
    assert np.allclose(ms.prompt, tot[:, 0], rtol=1e-11, atol=0)
    assert np.allclose(ms.delayed, np.moveaxis(tot[:, 1:], 1, -1), rtol=1e-11, atol=0)
    assert np.allclose(ms.total, tot.sum(axis=1), rtol=1e-11, atol=0)
    with pytest.raises(ValueError, match='every'):
        TC.born_type_from_injection(Pm[..., :3], Ab[..., :3], sites[:3], chi, n)


def test_born_type_from_exact_columns_gives_the_exact_constants():
    """On the exact M2 columns (one bin) the born-type k is k_inf and x the
    exact birth fractions."""
    out = TC.born_type_from_injection(M_M2[:, :, None, :], AB_M2[:, None, :], [(0, 0), (0, 1)],
                                      np.array([[1.0, 0.0], [1.0, 0.0]]), 1)
    ex = EX_M2.constants()
    assert abs(out['k'] / float(ex['k_inf']) - 1) <= 1e-13
    assert np.allclose(out['x'][:, 0], [float(v) for v in ex['x']], rtol=1e-12, atol=0)


# ======================================================== gates scoring (G1-G7, M2, M6)

def _gates(tmp_path, root, name='gates'):
    out = tmp_path / name
    path, ok = TC.mg_gates(root, CFG_2G, out)
    return json.loads((out / TC.GATES_JSON).read_text()), ok, out


KX = np.stack([EX_M2.absorber(W, 1, 1.0)[d] for d in ('births', 'production')], axis=1)
DEN = np.abs(KX).max(axis=0)
J00 = M_M2[0, 0, 0]


def _fake_responses(factor_E=None, factor_B=None, c=0.0, c_B=None):
    """_e3_responses replaced: K = K_exact x (1 + c (m00/J00 - 1)) x factor
    (w, det); m00 the prompt column of group 0 in the arrays given; c_B
    (default c) is the closure-B slope."""
    fE = np.ones_like(KX) if factor_E is None else factor_E
    fB = np.full_like(KX, 1.2) if factor_B is None else factor_B
    cB = c if c_B is None else c_B

    def fake(cols_arr, mat, rates, Wg):
        q = float(cols_arr['moments'][0, 0, 0, 0]) / J00 - 1.0
        return {'E': KX * (1 + c * q) * fE, 'B': KX * (1 + cB * q) * fB, 'k': 1.0,
                'backward_error_max': 0.0}
    return fake


def test_e3_gates_end_to_end_pass_on_exact_columns(tmp_path):
    """Exact columns with a 1e-4 batch scatter through the real responses:
    every gate passes, resolved; reported exact values equal the references
    here; d_E is the abs-max form and the closure B difference is above 5 %
    for each detector; exit code 0 through the CLI."""
    root = _campaign(tmp_path, _exact_batches())
    g, ok, out = _gates(tmp_path, root)
    assert ok and g['passed'] and g['unresolved'] == [] and not g['stop_for_owner']
    assert g['gate_summary'] == {k: 'pass' for k in ('E3-M2', 'E3-M3', 'E3-M4', 'E3-M5',
                                                     'E3-M6')}
    with np.load(out / TC.GATES_NPZ) as z:
        assert rel(z['J_exact'], M_M2[0]) <= 1e-13
        assert rel(z['M_exact'], M_M2) <= 1e-13
        assert rel(z['K_exact'], KX) <= 1e-12
        dE = np.abs(z['K_E_mg'] - z['K_exact']) / np.abs(z['K_exact']).max(axis=0)
        dB = np.abs(z['K_B_mg'] - z['K_exact']) / np.abs(z['K_exact']).max(axis=0)
    for i, det in enumerate(('births', 'production')):
        r = g['reports']['responses'][det]
        assert np.allclose(r['d_E'], dE[:, i], rtol=1e-12, atol=1e-18)
        assert max(r['d_E']) <= 1e-5
        assert max(r['d_B']) > 0.05
    assert g['gates']['E3-M3']['max_abs_d'] <= 1e-12
    assert 0 < g['gates']['E3-M3']['max_se'] <= 1e-4
    assert g['reports']['absorber']['group'] == 1
    assert abs(g['reports']['absorber']['rate_per_unit_birth_exact']
               / EX_M2.absorber(W, 1, 1.0)['rate'] - 1) <= 1e-13
    code = TC.main(['mg-gates', '--campaign-dir', str(root), '--config', str(CFG_2G),
                    '--out-dir', str(tmp_path / 'cli')])
    assert code == 0


def test_e3_gates_columns_and_moments_reported_against_the_reference(tmp_path, monkeypatch):
    """M3 and M4 values: d = MG/exact - 1 and se = std/exact per (type,
    group) with the exact references here; a 0.3 % error in the delayed
    column of group 0 fails M3 (resolved), a 0.6 % error in the first moments
    fails M4; the stand-in responses keep M5 out of it."""
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses())

    def scale(g):
        s = np.ones((3, 2))
        if g == 0:
            s[0, 1] = 1.003
        s[1, :] = 1.006
        return s
    root = _campaign(tmp_path, _exact_batches(scale=scale))
    g, ok, _ = _gates(tmp_path, root)
    assert not ok
    assert g['gate_summary']['E3-M3'] == 'fail' and g['gate_summary']['E3-M4'] == 'fail'
    col = g['reports']['columns']
    assert abs(col['delayed_1_g0']['d'] - 3e-3) <= 1e-12
    assert abs(col['prompt_g1']['d']) <= 1e-12
    assert abs(col['delayed_1_g0']['exact'] / M_M2[0, 1, 0] - 1) <= 1e-13
    fm = g['reports']['first_moments']
    assert all(abs(v['d'] - 6e-3) <= 1e-12 for v in fm.values())
    assert abs(fm['prompt_g1']['exact'] / M_M2[1, 0, 1] - 1) <= 1e-13
    e = _pattern(10, 1e-4)
    se = e.std(ddof=1) / math.sqrt(10)
    assert abs(col['prompt_g0']['se'] / se - 1) <= 1e-9
    assert g['gate_summary']['E3-M5'] == 'pass'


def test_e3_gates_unresolved_is_never_a_pass(tmp_path, monkeypatch):
    """A 5e-3 batch scatter: M3 and M4 small d but se above delta/5 ->
    'unresolved', listed, passed false, stop for the owner, exit 1."""
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses())
    root = _campaign(tmp_path, _exact_batches(amp=5e-3))
    g, ok, _ = _gates(tmp_path, root)
    assert g['gates']['E3-M3']['pass'] and not g['gates']['E3-M3']['resolved']
    assert g['gate_summary']['E3-M3'] == 'unresolved'
    assert 'E3-M3' in g['unresolved'] and not ok and not g['passed'] and g['stop_for_owner']
    code = TC.main(['mg-gates', '--campaign-dir', str(root), '--config', str(CFG_2G),
                    '--out-dir', str(tmp_path / 'cli')])
    assert code == 1


def test_e3_gates_m5_uses_the_abs_max_denominator(tmp_path, monkeypatch):
    """K_E off by 1.5e-3 of max_W |K_exact| at omega = 100 rad/s only, where
    |K_exact| is about 19x smaller than its maximum: d = 1.5e-3 passes;
    the pointwise relative difference (2.8 %) is reported but not judged."""
    w = np.abs(KX[2]) / DEN
    assert np.all(w < 0.06)
    f = np.ones_like(KX, dtype=complex)
    f[2] = 1 + 1.5e-3 * DEN / np.abs(KX[2])
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses(factor_E=f))
    root = _campaign(tmp_path, _exact_batches())
    g, ok, _ = _gates(tmp_path, root)
    m5 = g['gates']['E3-M5']
    assert abs(m5['max_abs_d'] - 1.5e-3) <= 1e-12
    assert m5['verdict'] == 'pass' and g['gate_summary']['E3-M5'] == 'pass' and ok
    for det in ('births', 'production'):
        assert max(g['reports']['responses'][det]['pointwise_rel_E']) > 0.02


def test_e3_gates_discrimination_is_judged_per_detector(tmp_path, monkeypatch):
    """Closure B 10 % off for births but 1 % for production: the
    discrimination fails (each detector must exceed 5 %), so M5 fails."""
    fB = np.ones_like(KX)
    fB[:, 0], fB[:, 1] = 1.10, 1.01
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses(factor_B=fB))
    root = _campaign(tmp_path, _exact_batches())
    g, ok, _ = _gates(tmp_path, root)
    disc = g['gates']['E3-M5']['discrimination']
    assert disc['max_over_W_by_detector']['births'] == pytest.approx(0.10, rel=1e-9)
    assert disc['max_over_W_by_detector']['production'] == pytest.approx(0.01, rel=1e-9)
    assert not disc['pass'] and disc['verdict'] == 'fail'
    assert g['gates']['E3-M5']['verdict'] == 'pass'                      # closure E itself
    assert g['gate_summary']['E3-M5'] == 'fail' and not ok


def test_e3_gates_m5_jackknife_over_paired_batches(tmp_path, monkeypatch):
    """Responses linear in the group-0 prompt column (K = K_exact (1 + c q)):
    the delete-1 jackknife se of d_E is |c| |K_exact(omega)| / max |K_exact|
    times the standard error of the batch pattern (2.16e-4 at amplitude
    1e-3). At c = 3 the se at the abs-max omega is 6.5e-4, above the stated
    resolution 4e-4 (unresolved); at c = 0.3 it is 6.5e-5 (resolved, pass)."""
    e = _pattern(10, 1e-3)
    sem = e.std(ddof=1) / math.sqrt(10)
    for c, word in ((3.0, 'unresolved'), (0.3, 'pass')):
        monkeypatch.setattr(TC, '_e3_responses', _fake_responses(c=c))
        root = _campaign(tmp_path / f'c{c}', _exact_batches(amp=1e-3))
        g, ok, _ = _gates(tmp_path / f'c{c}', root)
        for i, det in enumerate(('births', 'production')):
            se = np.array(g['reports']['responses'][det]['se_E'])
            want = abs(c) * np.abs(KX[:, i]) / DEN[i] * sem
            assert np.allclose(se, want, rtol=1e-6, atol=0), (c, det)
        assert g['gates']['E3-M5']['verdict'] == word, c


def test_e3_gates_unresolved_discrimination_is_never_a_pass(tmp_path, monkeypatch):
    """Closure E exact (se at roundoff, resolved pass) and closure B 20 % off (above
    5 %) but with a jackknife se of 100 x 1.2 x 2.16e-4 = 2.6e-2 at the
    abs-max omega, above the discrimination resolution 1e-2: the discrimination is
    'unresolved', so E3-M5 reads 'unresolved' (never 'pass'), listed,
    passed false, stop for the owner, exit 1 (card E3 fallback)."""
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses(c=0.0, c_B=100.0))
    root = _campaign(tmp_path, _exact_batches(amp=1e-3))
    g, ok, _ = _gates(tmp_path, root)
    m5 = g['gates']['E3-M5']
    assert m5['verdict'] == 'pass' and m5['resolved'] and m5['max_se'] <= 1e-14
    disc = m5['discrimination']
    assert disc['pass'] and not disc['resolved'] and disc['verdict'] == 'unresolved'
    assert abs(disc['max_se'] / (120.0 * _pattern(10, 1e-3).std(ddof=1) / math.sqrt(10)) - 1) <= 1e-6
    for k in ('E3-M2', 'E3-M3', 'E3-M4', 'E3-M6'):
        assert g['gate_summary'][k] == 'pass', k
    assert m5['verdict_combined'] == 'unresolved' and g['gate_summary']['E3-M5'] == 'unresolved'
    assert g['unresolved'] == ['E3-M5'] and not ok and not g['passed'] and g['stop_for_owner']
    code = TC.main(['mg-gates', '--campaign-dir', str(root), '--config', str(CFG_2G),
                    '--out-dir', str(tmp_path / 'cli')])
    assert code == 1


def test_e3_gates_m4_is_judged_at_its_own_tolerance(tmp_path, monkeypatch):
    """First moments 0.3 % high at batch se 1.003 x 2.16e-4: inside M4's delta 5e-3
    and resolution 1e-3 (pass, resolved), though outside M3's delta 2e-3, so
    M4 must not be judged at the M3 tolerance; the columns themselves exact
    (M3 passes). The column jackknife of the delete-1 means equals the tally
    std of the mean (n - 1 divisor), reported to roundoff."""
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses())

    def scale(g):
        s = np.ones((3, 2))
        s[1, :] = 1.003
        return s
    root = _campaign(tmp_path, _exact_batches(amp=1e-3, scale=scale))
    g, ok, _ = _gates(tmp_path, root)
    m4 = g['gates']['E3-M4']
    assert abs(m4['max_abs_d'] - 3e-3) <= 1e-12
    sem = _pattern(10, 1e-3).std(ddof=1) / math.sqrt(10)
    assert abs(m4['max_se'] / (1.003 * sem) - 1) <= 1e-9
    assert m4['delta'] == 5e-3 and m4['se_max_resolved'] == 1e-3
    assert m4['pass'] and m4['resolved'] and m4['verdict'] == 'pass'
    assert g['gate_summary'] == {k: 'pass' for k in ('E3-M2', 'E3-M3', 'E3-M4', 'E3-M5',
                                                     'E3-M6')} and ok
    jk = g['reports']['jackknife_vs_tally_std_max_rel']
    assert set(jk) == {'J', 'M1'}
    assert jk['J'] <= 1e-10 and jk['M1'] <= 1e-10


@pytest.mark.parametrize('case', ['wall', 'seed_swapped', 'particles', 'threads', 'pilot',
                                  'no_wall'])
def test_e3_gates_m2_budget(tmp_path, monkeypatch, case):
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses())
    per = {'wall': {1: dict(wall=7300.0)}, 'seed_swapped': {0: dict(seed=7302), 1: dict(seed=7301)},
           'particles': {0: dict(particles=10000001)}, 'threads': {1: dict(threads='6')},
           'pilot': {0: dict(budget_source='override (pilot)')},
           'no_wall': {0: dict(wall=None)}}[case]
    root = _campaign(tmp_path, _exact_batches(), per=per)
    g, ok, _ = _gates(tmp_path, root)
    assert g['gate_summary']['E3-M2'] == 'fail' and not ok
    assert g['gate_summary']['E3-M6'] == 'pass'


def test_e3_gates_m2_accepts_the_wall_bound_and_m6_needs_the_p3_build(tmp_path, monkeypatch):
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses())
    root = _campaign(tmp_path / 'a', _exact_batches(), per={0: dict(wall=7200.0)})
    g, ok, _ = _gates(tmp_path / 'a', root)
    assert g['gate_summary']['E3-M2'] == 'pass' and ok
    root = _campaign(tmp_path / 'b', _exact_batches(), per={1: dict(binary=_binary(ok=False))})
    g, ok, _ = _gates(tmp_path / 'b', root)
    assert g['gate_summary']['E3-M6'] == 'fail' and not ok
    assert g['gates']['E3-M6']['p3_build_pin'] == P3
    root = _campaign(tmp_path / 'c', _exact_batches(), per={0: dict(host=None)})
    g, ok, _ = _gates(tmp_path / 'c', root)
    assert g['gate_summary']['E3-M6'] == 'fail'


def test_e3_gates_refuse_columns_of_another_config(tmp_path, monkeypatch):
    monkeypatch.setattr(TC, '_e3_responses', _fake_responses())
    root = _campaign(tmp_path, _exact_batches(), cfg_sha='0' * 64)
    with pytest.raises(ValueError):
        TC.mg_gates(root, CFG_2G, tmp_path / 'gates')
    code = TC.main(['mg-gates', '--campaign-dir', str(root), '--config', str(CFG_2G),
                    '--out-dir', str(tmp_path / 'cli')])
    assert code == 2


# ======================================================== injection run generation (I1-I3)

def _settings(run):
    r = ET.parse(run / 'settings.xml').getroot()
    return r


def test_inject_generate_settings_per_group(tmp_path):
    """mg-generate on the 2-G config, then one injection run per group: the
    source energy inside group g (group 0 the highest energy), the group's
    seed, no fission secondaries, fixed source, statepoint every batch, the
    config budget; the deck carries the override and the two-group library."""
    pytest.importorskip('openmc')
    root = tmp_path / 'root'
    TC.mg_generate(CFG_2G, root, seeds=[1])
    model = json.loads((root / 'deck' / 'mg_model.json').read_text())
    assert model['material']['overrides']['u'] == 0.0
    assert model['mg_library']['groups'] == 2
    bounds = {0: (EDGES[1], EDGES[2]), 1: (EDGES[0], EDGES[1])}
    for g in (0, 1):
        run = tmp_path / f'g{g}'
        TC.inject_generate(root, CFG_2G, g, run)
        spec = json.loads((run / TC.SPEC).read_text())
        inj = spec['injection']
        lo, hi = bounds[g]
        assert lo < inj['energy_eV'] < hi
        assert inj['energy_eV'] == pytest.approx(math.sqrt(lo * hi), rel=1e-15)
        assert inj['group_bounds_eV'] == [lo, hi] and inj['group'] == g
        assert spec['kind'] == 'injection' and spec['settings']['seed'] == (7301, 7302)[g]
        assert spec['budget']['source'] == 'config'
        s = _settings(run)
        assert int(s.find('seed').text) == (7301, 7302)[g]
        assert s.find('run_mode').text.strip() == 'fixed source'
        assert s.find('create_fission_neutrons').text.strip() == 'false'
        assert int(s.find('particles').text) == 10000000 and int(s.find('batches').text) == 10
        en = s.find('source').find('energy')
        assert en.get('type') == 'discrete'
        e = float(en.find('parameters').text.split()[0])
        assert e == inj['energy_eV'] and lo < e < hi
        sp = s.find('state_point')
        assert [int(x) for x in sp.find('batches').text.split()] == list(range(1, 11))
        assert {k.split('_', 1)[1] for k in spec['tallies']} == {'inj_nu_mom', 'inj_del_mom',
                                                                 'inj_abs_mom'}
        assert spec['inputs_sha256']['mgxs.h5'] == sha256(root / 'deck' / 'mgxs.h5')
    with pytest.raises(ValueError):
        TC.inject_generate(root, CFG_2G, 2, tmp_path / 'g2')


def test_inject_generate_source_fraction_on_a_multi_bin_mesh(tmp_path):
    """An injection mesh of 4 equal x bins next to B1: s_b = 1/n_bins per
    mesh (the source is uniform over the box)."""
    pytest.importorskip('openmc')

    def two_meshes(c):
        c['meshes']['X4'] = {'dims': [4, 1, 1]}
        c['injection']['meshes'] = ['B1', 'X4']
    cfg = _write_cfg(tmp_path, CFG_2G, two_meshes)
    root = tmp_path / 'root'
    TC.mg_generate(cfg, root, seeds=[1])
    TC.inject_generate(root, cfg, 1, tmp_path / 'g1')
    spec = json.loads((tmp_path / 'g1' / TC.SPEC).read_text())
    assert spec['injection']['source_fraction'] == {'B1': [1.0], 'X4': [0.25] * 4}
    assert sorted(spec['meshes']) == ['B1', 'X4']


# ======================================================== CLI (C1, C2)

def test_cli_inject_group_refusals(tmp_path, capsys):
    """--inject-group with --export, or without --campaign-dir, exits 2 and
    writes nothing."""
    out = tmp_path / 'o'
    code = TC.main(['mg-fixed-source', 'generate', '--config', str(CFG_2G), '--out-dir', str(out),
                    '--inject-group', '0', '--campaign-dir', str(tmp_path), '--export',
                    str(tmp_path)])
    assert code == 2 and 'takes no --export' in capsys.readouterr().err
    code = TC.main(['mg-fixed-source', 'generate', '--config', str(CFG_2G), '--out-dir', str(out),
                    '--inject-group', '0'])
    assert code == 2 and '--campaign-dir' in capsys.readouterr().err
    code = TC.main(['mg-fixed-source', 'generate', '--config', str(CFG_2G), '--out-dir',
                    str(out)])
    assert code == 2 and '--export' in capsys.readouterr().err
    assert not out.exists()


def test_cli_export_mesh_rules(tmp_path, capsys):
    """A fixed-source kernel run needs --mesh; an injection run takes none."""
    fs = tmp_path / 'fs'
    fs.mkdir()
    (fs / TC.SPEC).write_text(json.dumps({'kind': 'fixed source'}))
    code = TC.main(['mg-fixed-source', 'export', '--run-dir', str(fs), '--out-dir',
                    str(tmp_path / 'o1')])
    assert code == 2 and 'required: --mesh' in capsys.readouterr().err
    inj = tmp_path / 'inj'
    inj.mkdir()
    (inj / TC.SPEC).write_text(json.dumps({'kind': 'injection'}))
    code = TC.main(['mg-fixed-source', 'export', '--run-dir', str(inj), '--mesh', 'B1',
                    '--out-dir', str(tmp_path / 'o2')])
    assert code == 2 and 'no --mesh' in capsys.readouterr().err
    assert not (tmp_path / 'o1').exists() and not (tmp_path / 'o2').exists()


# ======================================================== record-backed (00runs, optional)

def _record_dir():
    env = os.environ.get('MSRNOISE_E3_RECORD_DIR')
    d = Path(env) if env else ROOT / '00runs' / 'TASK-20261207-02' / 'E3' / 'r1-back'
    if not readable_dir(d / 'campaign' / 'inject' / 'columns'):
        pytest.skip(f'run of record not present: {d}')
    return d


def test_record_m3_m4_rederived():
    """The recorded columns against the exact references here: M3 and M4 d,
    se and verdicts as recorded and by the card's rule."""
    d = _record_dir()
    g = json.loads((d / 'gates' / 'gates.json').read_text())
    with np.load(d / 'campaign' / 'inject' / 'columns' / TC.INJ_COLUMNS_NPZ) as z:
        mom, sd = z['moments'], z['moments_std']
    for key, m, tol, rep in (('E3-M3', 0, (2.0e-3, 4.0e-4), 'columns'),
                             ('E3-M4', 1, (5.0e-3, 1.0e-3), 'first_moments')):
        dd = mom[m, :, 0, :] / M_M2[m] - 1
        se = sd[m, :, 0, :] / M_M2[m]
        for t, lab in enumerate(('prompt', 'delayed_1')):
            for gi in range(2):
                r = g['reports'][rep][f'{lab}_g{gi}']
                assert abs(r['d'] - dd[t, gi]) <= 1e-12 and abs(r['se'] / se[t, gi] - 1) <= 1e-12
        word = ('pass' if np.all(np.abs(dd) <= tol[0]) else 'fail') \
            if np.all(se <= tol[1]) else 'unresolved'
        assert g['gate_summary'][key] == word
        # far from the tolerances (AGENTS numerics rules): margins of at least 5x
        assert np.max(np.abs(dd)) <= tol[0] / 5 and np.max(se) <= tol[1]


def test_record_m5_rederived():
    """The recorded MG responses against the direct solve here: K_exact,
    d_E with the abs-max denominator, the discrimination per detector."""
    d = _record_dir()
    g = json.loads((d / 'gates' / 'gates.json').read_text())
    with np.load(d / 'gates' / TC.GATES_NPZ) as z:
        kx, ke, kb = z['K_exact'], z['K_E_mg'], z['K_B_mg']
    assert rel(kx, KX) <= 1e-12
    dE = np.abs(ke - KX) / DEN
    dB = np.abs(kb - KX) / DEN
    for i, det in enumerate(('births', 'production')):
        r = g['reports']['responses'][det]
        # d_E is a difference of nearly equal responses: compare absolutely (the two exact
        # routes agree to 1e-12 of the abs-max)
        assert np.allclose(r['d_E'], dE[:, i], rtol=0, atol=1e-11)
        assert dB[:, i].max() > 0.05
    assert dE.max() <= 2.0e-3 / 5
    assert g['gate_summary']['E3-M5'] == 'pass'


def test_record_group0_reexports_bitwise(tmp_path):
    """mg-fixed-source export of a copy of the group-0 injection run gives
    the recorded arrays bit for bit."""
    pytest.importorskip('openmc')
    d = _record_dir()
    src = d / 'campaign' / 'inject' / 'g0'
    run = tmp_path / 'g0'
    shutil.copytree(src, run, ignore=shutil.ignore_patterns('export'))
    TC.inject_export(run, tmp_path / 'export')
    with np.load(tmp_path / 'export' / TC.INJ_NPZ) as a, \
            np.load(src / 'export' / TC.INJ_NPZ) as b:
        assert sorted(a.files) == sorted(b.files)
        for k in a.files:
            assert np.array_equal(a[k], b[k]), k
