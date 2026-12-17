"""TASK-20261015-01 P9d1: ``tools/surrogate_tfm.py attribution``, the attribution of
the two gaps P9c left open (beta_T/beta_eff(CASMO-4) and Lambda_surr/Lambda_T), as
fixed by the card's "Addendum 2026-12-01: P9d" (definitions D-a1 to D-a7 and D-p,
validity V-a0 to V-a6, the scratch tie, mutants MA1 to MA13) and the owner's
acceptance of OQ-90 to OQ-98 (2026-12-01).

Written from the card and the committed tool; the implementer's drivers, evidence
and transcript were not read (only its mutant list, MA1 to MA30). The references
are this module's own:

* the mesh index d = ix + nx (iy + ny iz) by ``numpy.unravel_index`` (Fortran
  order), the core2 and ring sets and the R1 rings and z bands from bin centres
  computed here (mesh edges by ``linspace``);
* D-a1, D-a2, D-a3 and D-p re-derived with ``math.fsum`` and ``einsum`` on
  synthetic born-type tallies (full mesh-A shapes, asymmetric in destination and
  birth, three moments distinct, destination bins with zero absorption);
* D-a4 on a dense neutron operator assembled here (removal sigma_a + Sigma_L +
  out-scatter, harmonic face conductivity over the centre distance, zero-flux
  faces 2 D/dx^2, in-scatter), checked first against the solver's own critical
  state, on four synthetic 'z' sets (G = 2 with chi_delayed = chi_prompt, G = 3
  with distinct family spectra; D != 1; transverse leakage; fissile layers of
  unequal widths, so no common dx cancels in a ratio; one cell centre on
  z = 40.0 exactly, so the window's strict edge is visible);
* D-a5 and D-a6 formed here from those values; D-a7 on synthetic XZ arrays;
* a synthetic world for the subcommand: five stand-in exports with ``case.yaml``
  pins, a P9 ``tfm_layers`` manifest listing its replicas out of order, a P9c
  native ``counterfactual.json`` (and a differing Haswell one), five P4c3
  replicas, the four sets; the tool's pins patched to it. The delayed birth
  share is designed from this module's gamma1_psi(C4) and beta_eff(C4), so the
  V-a5 residual is 2.3e-4 in the passing world and 3.0e-3 in a second one.

Default suite (no ``00runs/`` input): the above, the exit codes (0 written; 1
with the record written on a V-a1, V-a3, V-a4 or V-a5 failure; 2 with nothing
written on any V-a0 mismatch, refusal or non-fresh output), V-a4's edges (5e-10
passes, 2e-9 fails, in an array and in a headline value), and the other
subcommands' parsers unchanged by the addition.

Opt-in (``MSRNOISE_WP2_P9D_RECORD=1``; owl: bitwise against owl records; a record
not found FAILS when opted in): the records under ``$MSRNOISE_WP2_P9_RUNS``, else
``00runs/`` of this tree, of the main checkout of its git common dir, or of
``~/git/noisedt-sim``. V-a0 to V-a3 and V-a5 on the native leg (a child process
with ``OPENBLAS_CORETYPE`` unset), V-a4 on the Haswell leg (``Haswell`` forced),
this module's own D-a1 to D-a6 on the five exports and the z sets of record, the
scratch tie (``00runs/tmp/h-ratio-attr-20261130/summary.json``, sha256 pinned;
the card's ten values and every ``SCRATCH_KEYS`` entry within 1e-10 relative,
the fact-9 proxy means within 1e-9), and V-a6: ``counterfactual --leg native``
at this head bitwise equal to the P9c record (``counterfactual.npz``, the kernel
directories) and ``counterfactual.json`` equal, and the ``--help`` of ``case``,
``surrogate``, ``compare`` and ``counterfactual`` equal to the tool of the P9c
record (the git blob of its provenance head, sha256 checked).

Kill map: at the end of this module.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from msrnoise import surrogate as sg
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools'/'surrogate_tfm.py'
RECORD = os.environ.get('MSRNOISE_WP2_P9D_RECORD') == '1'
record_only = pytest.mark.skipif(not RECORD, reason='opt-in: MSRNOISE_WP2_P9D_RECORD=1 (owl)')

_spec = importlib.util.spec_from_file_location('surrogate_tfm_attr_under_test', TOOL)
T = importlib.util.module_from_spec(_spec)
sys.modules['surrogate_tfm_attr_under_test'] = T
_spec.loader.exec_module(T)

M = 8                                   # cells per region (the tool's M_CELLS)
NX, NY, NZ = 8, 8, 4                    # mesh A
NA = NX*NY*NZ
NR1 = 1000
R1_DEST = 7                             # destinations of the synthetic R1 production (CLI world)
FAM = np.array([0.033, 0.172, 0.171, 0.383, 0.16, 0.081])       # born-type shares, types 1-6
LABELS = [f'tfm_b_p3_eigen_v1:seed{r + 1}:eig_seed{r + 1}/export' for r in range(5)]


def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def _rel(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.abs(a - b).max()/np.abs(b).max())


def _close(a, b, rtol, what=''):
    r = _rel(a, b)
    assert r <= rtol, (what, r, a, b)


def my_mean_se(x):
    """Sample mean and se = sd (ddof 1)/sqrt(n) over axis 0, by fsum."""
    a = np.asarray(x, dtype=float)
    n = a.shape[0]
    flat = a.reshape(n, -1)
    m = np.array([math.fsum(flat[:, j])/n for j in range(flat.shape[1])])
    sd = np.array([math.sqrt(math.fsum((flat[:, j] - m[j])**2)/(n - 1))
                   for j in range(flat.shape[1])])
    return m.reshape(a.shape[1:]), (sd/math.sqrt(n)).reshape(a.shape[1:])


# ======================================================================== the card's constants
def test_tolerances_and_sets_are_the_cards():
    assert T.V_A1_RTOL == 1e-10 and T.V_A2_RTOL == 1e-12 and T.V_A3_RTOL == 1e-12
    assert T.V_A4_RTOL == 1e-9 and T.V_A5_MAX == 1e-3
    assert T.BETA_SET == 'casmo-4' and T.LAMBDA_SET == 'casmo-2'
    assert tuple(T.ATTR_SETS) == ('casmo-2', 'casmo-4', 'casmo-8')
    assert set(T.ATTR_V3_SETS) == {'casmo-2', 'casmo-4', 'casmo-8', 'p4b_record_casmo-2'}
    assert T.ATTR_V3_SETS['casmo-2'] == ('reductions', 'base')
    for n in ('casmo-4', 'casmo-8', 'p4b_record_casmo-2'):
        assert T.ATTR_V3_SETS[n] == ('reported_sets', n)
    assert T.N_TYPES == 7 and T.N_REPLICAS == 5 and T.M_CELLS == M
    assert tuple(T.BETA_FACTORS) == ('radial', 'axial', 'multigen')
    assert tuple(T.LAMBDA_FACTORS) == ('F1', 'F2', 'F3c', 'F3a', 'F3b', 'F4')


def test_geometry_constants_are_the_cards():
    assert T.MESH_A == dict(dims=(8, 8, 4), lower_left=(-90.0, -90.0, -40.0),
                            upper_right=(90.0, 90.0, 40.0))
    assert T.MESH_R1 == dict(dims=(10, 10, 10), lower_left=(-26.0, -26.0, -40.0),
                             upper_right=(26.0, 26.0, 20.0))
    assert tuple(T.CORE2_IXY) == (3, 4) and tuple(T.RING_IXY) == (2, 3, 4, 5)
    assert tuple(T.R1_RINGS_CM) == ((0.0, 10.0), (10.0, 17.0), (17.0, 22.0), (22.0, 40.0))
    assert tuple(T.R1_ZBANDS_CM) == ((-40.0, -22.0), (-22.0, 2.0), (2.0, 20.0))
    assert T.Z_WINDOW_CM == 40.0
    assert tuple(T.XZ_DIMS) == (45, 40) and tuple(T.XZ_LOWER) == (-90.0, -80.0)
    assert T.XZ_PITCH_CM == 4.0 and T.XZ_STRUCTURE == 'CASMO-2'
    assert (T.XZ_CORE_X_CM, T.XZ_REFL_X_CM) == (22.0, 30.0)
    assert T.EXPORT_KEYS == {
        'bt_birth_fraction': (7, 256), 'bt_nu_fission_mean': (7, 256, 256),
        'bt_absorption_mom_mean': (7, 3, 256, 256), 'nu_fission_mom_mean': (3, 256, 256),
        'absorption_mean': (256, 256), 'inverse_velocity_mean': (256,),
        'r1_bt_birth_fraction': (7, 1000), 'r1_bt_nu_fission_mean': (7, 1000, 1000)}


def test_pins_are_the_addendum_facts_4_7_8():
    assert T.P4C3_RECORD == '00runs/wp2_surrogate/2026-11-06/p4c3'
    assert T.P4C3_MANIFEST_SHA256.startswith('fa75f294')
    assert T.P4C3_EXPORT_MANIFEST_SHA256.startswith('53d3b358')
    assert T.P4C3_REPLICA_SHA256 == {
        2101: '1c398dd91358e38ca687c0de08d22725003c4a39fa229599f57498b046ea0366',
        2102: '21b87493e45fc71ab9202cc38a26b0b1a9fd0ae7434862759aa1a34de1642504',
        2103: 'e4d1f2f14eb32f253be31a3d6e313c05e3c03b419f890c0f276918191d9a3399',
        2104: '9a7a9fe5c576fc000aba8f17390ad4770a30df1e74a951e5d20030b265be2808',
        2105: 'f5d285c2212abb39c5e6aeb6a15131f3b95be95bbf19c3a5f262841573388896'}
    assert tuple(T.EXPORT_IDS) == ('seed1', 'seed2', 'seed3', 'seed4', 'seed5')
    assert tuple(T.EXPORT_SHA256) == (
        'd6e4da7e2dc6b4cf22cf1cb163a29566853681481d01117a1c44b6b662cf9ddf',
        '14b16077c85f9015761eed48be50506d6966844b07df29dfcb9c364196c28cfe',
        '0b7a89b8738e9335462d0d12d3f7883d3cc96bfea6d3bb97831b0c524aa153b6',
        '48ba983701343cf9e826d67e62e68c0df93eb91fcc9a11981dd0386d89acab7a',
        '8d27008259e96a8bbfbc086d95d5551afc310849e18b2dce37f1d019d5fdb1fd')
    assert T.EXPORT_NPZ == 'tfm_b_matrices.npz'
    assert T.P9_RECORD == '00runs/wp2_surrogate/2026-11-12/p9'
    assert T.P9_MANIFEST_SHA256.startswith('1f73f3dd')
    assert T.P9_TFM_MANIFEST_SHA256.startswith('bdfb9794')
    assert T.P9_COMPARE_NPZ_SHA256['native'].startswith('09877efc')
    assert T.P9C_RECORD == '00runs/wp2_surrogate/2026-11-30/p9c'
    assert T.P9C_MANIFEST_SHA256 == \
        '681eadfaadcedee2c3762d2893297d9f3ddbc729842195a77ab5b07497bd5350'
    assert T.P9C_CF_JSON == 'counterfactual/native/counterfactual.json'
    assert T.P9C_CF_JSON_SHA256 == \
        '9b51a26519b1b5b0a07e5dd6d32b43434bed9f6fc8e9e37b49be53a0f8e2bac4'
    assert T.SETS['casmo-2'][1].startswith('6395e95b')
    assert T.SETS['casmo-4'][1].startswith('6ab4242b')
    assert T.SETS['casmo-8'][1].startswith('928517af')


# ======================================================================== meshes and masks
def my_index(dims):
    nx, ny, nz = dims
    return np.unravel_index(np.arange(nx*ny*nz), (nx, ny, nz), order='F')


def my_centres(mesh):
    out = []
    idx = my_index(mesh['dims'])
    for a in range(3):
        e = np.linspace(mesh['lower_left'][a], mesh['upper_right'][a], mesh['dims'][a] + 1)
        out.append(((e[:-1] + e[1:])/2)[idx[a]])
    return out


def my_core2_ring():
    x, y, _ = my_centres(T.MESH_A)
    core = (np.abs(x) < 22.5) & (np.abs(y) < 22.5)
    box = (np.abs(x) < 45.0) & (np.abs(y) < 45.0)
    return core, box & ~core


def my_r1_masks():
    x, y, z = my_centres(T.MESH_R1)
    r = np.sqrt(x*x + y*y)
    out = {}
    for lo, hi in ((0, 10), (10, 17), (17, 22), (22, 40)):
        out[f'r{lo}-{hi}'] = (r >= lo) & (r < hi)
    for lo, hi in ((-40, -22), (-22, 2), (2, 20)):
        out[f'z{lo}..{hi}'] = (z >= lo) & (z < hi)
    return out


def test_mesh_index_is_x_fastest():
    for dims in ((8, 8, 4), (10, 10, 10), (3, 5, 7)):
        got = T.mesh_index(dims)
        mine = my_index(dims)
        for a in range(3):
            assert np.array_equal(np.asarray(got[a]), mine[a]), (dims, a)
    ix, iy, iz = T.mesh_index((8, 8, 4))
    assert (int(ix[1]), int(iy[1]), int(iz[1])) == (1, 0, 0)          # d = 1: x first
    assert (int(ix[8]), int(iy[8]), int(iz[8])) == (0, 1, 0)
    assert (int(ix[64]), int(iy[64]), int(iz[64])) == (0, 0, 1)


def test_mesh_centres_from_the_pitch():
    for mesh in (T.MESH_A, T.MESH_R1):
        got = T.mesh_centres(mesh)
        for a, mine in enumerate(my_centres(mesh)):
            assert np.allclose(got[a], mine, rtol=0, atol=1e-12)
    x, y, z = T.mesh_centres(T.MESH_R1)
    assert np.allclose(np.unique(np.round(x, 9)), -26 + 5.2*(np.arange(10) + 0.5), atol=1e-9)
    assert np.allclose(np.unique(np.round(z, 9)), -40 + 6.0*(np.arange(10) + 0.5), atol=1e-9)


def test_core2_and_ring_of_mesh_a():
    m = T.mesh_a_masks()
    core, ring = my_core2_ring()
    assert np.array_equal(m['core2'], core) and int(core.sum()) == 16
    assert np.array_equal(m['ring'], ring) and int(ring.sum()) == 48
    assert not np.any(m['core2'] & m['ring'])


def test_r1_rings_and_bands_from_the_bin_centres():
    got = T.r1_birth_masks()
    mine = my_r1_masks()
    assert len(got) == 7
    for (gk, gv), (mk, mv) in zip(got.items(), mine.items()):
        assert np.array_equal(gv, mv), (gk, mk)
    rings = np.array([mine[k] for k in list(mine)[:4]])
    bands = np.array([mine[k] for k in list(mine)[4:]])
    assert np.all(rings.sum(axis=0) == 1) and np.all(bands.sum(axis=0) == 1)
    assert [int(r.sum()) for r in rings] == [120, 200, 200, 480]   # 12, 20, 20, 48 per layer
    assert [int(b.sum()) for b in bands] == [300, 400, 300]


# ======================================================================== D-a1, D-a2, D-a3, D-p
def make_export(seed: int, s_r: float, r1_dest: int = R1_DEST) -> dict:
    """One synthetic export with the EXPORT_KEYS arrays: births in the 64 fuel bins of mesh
    A (ix, iy in 2..5), the delayed types more central and more productive; absorption
    from every birth in every destination within 70 cm, zero absorption in the four corner
    columns; three distinct moments; the R1 born-type tallies with r1_dest destinations."""
    rng = np.random.default_rng(1000 + seed)
    x, y, z = my_centres(T.MESH_A)
    ix, iy, _ = my_index((NX, NY, NZ))
    fuel = np.isin(ix, (2, 3, 4, 5)) & np.isin(iy, (2, 3, 4, 5))
    r2 = x*x + y*y
    dist = np.sqrt((x[:, None] - x[None, :])**2 + (y[:, None] - y[None, :])**2
                   + (z[:, None] - z[None, :])**2)                         # [d, b]
    bf = np.zeros((7, NA))
    w0 = fuel*np.exp(-r2/3000.0)*rng.uniform(0.8, 1.2, NA)
    bf[0] = (1.0 - s_r)*w0/w0.sum()
    for t in range(1, 7):
        wt = fuel*np.exp(-r2/(3000.0 - 150.0*t))*rng.uniform(0.8, 1.2, NA)
        bf[t] = s_r*FAM[t - 1]*wt/wt.sum()
    near = dist < 70.0
    corner = np.isin(ix, (0, 7)) & np.isin(iy, (0, 7))
    lt = np.array([24.0, 20.0, 20.5, 19.0, 21.0, 19.5, 18.0])
    nf = np.zeros((7, NA, NA))
    am = np.zeros((7, 3, NA, NA))
    for t in range(7):
        k = np.exp(-dist/lt[t])*near
        nf[t] = bf[t][None, :]*(1.25 + 0.02*t)*fuel[:, None]*k*rng.uniform(0.9, 1.1, (NA, NA))
        for mom, c in enumerate((1.0, 6.5e-5, 9.0e-9)):
            am[t, mom] = bf[t][None, :]*c*(1 + 0.03*mom*t)*k*(~corner)[:, None] \
                * rng.uniform(0.9, 1.1, (NA, NA))
    nfm = np.zeros((3, NA, NA))
    for mom, c in enumerate((1.3, 7.1e-5, 1.1e-8)):
        nfm[mom] = bf.sum(axis=0)[None, :]*c*fuel[:, None]*np.exp(-dist/22.0)*near \
            * rng.uniform(0.9, 1.1, (NA, NA))
    absm = am[:, 0].sum(axis=0)*rng.uniform(0.95, 1.05, (NA, NA))
    iv = 1.0e-4*(1.0 + 2.0*(~fuel))*rng.uniform(0.9, 1.1, NA)
    xr, yr, zr = my_centres(T.MESH_R1)
    rr2 = xr*xr + yr*yr
    rbf = np.zeros((7, NR1))
    rbf[0] = (1.0 - s_r)*np.exp(-rr2/400.0)*(1.1 + np.sin(zr/17.0))*rng.uniform(0.9, 1.1, NR1)
    for t in range(1, 7):
        rbf[t] = s_r*FAM[t - 1]*np.exp(-rr2/(380.0 - 10.0*t))*(1.1 + np.sin(zr/17.0)) \
            * rng.uniform(0.9, 1.1, NR1)
    rnf = rbf[:, None, :]*rng.uniform(0.5, 1.5, (7, r1_dest, NR1)) \
        * (1.3 - 0.4*rr2/700.0)[None, None, :]*(1.0 + 0.03*np.arange(7))[:, None, None]
    return {'bt_birth_fraction': bf, 'bt_nu_fission_mean': nf, 'bt_absorption_mom_mean': am,
            'nu_fission_mom_mean': nfm, 'absorption_mean': absm, 'inverse_velocity_mean': iv,
            'r1_bt_birth_fraction': rbf, 'r1_bt_nu_fission_mean': rnf}


def _fs(a) -> float:
    return math.fsum(np.asarray(a, dtype=float).ravel())


def my_tfm3d(z) -> dict:
    """D-a1 (no g_op), D-a2 (no Lambda_T), D-a3, the core-block population, D-p."""
    core, _ = my_core2_ring()
    bf, nf, am = z['bt_birth_fraction'], z['bt_nu_fission_mean'], z['bt_absorption_mom_mean']
    B = np.array([_fs(bf[t]) for t in range(7)])
    Bd = _fs(B[1:])
    Pt = np.array([_fs(nf[t]) for t in range(7)])
    At = np.array([_fs(am[t, 0]) for t in range(7)])
    Ac = np.array([_fs(am[t, 0][core, :]) for t in range(7)])           # destinations in core2
    P0, Pd = Pt[0]/B[0], _fs(Pt[1:])/Bd
    A0, Ad = At[0]/B[0], _fs(At[1:])/Bd
    Ac0, Acd = Ac[0]/B[0], _fs(Ac[1:])/Bd
    out = dict(B_t=B, s=Bd, P_type=Pt/B, gamma_P_by_family=(Pt[1:]/B[1:])/(Pt[0]/B[0]),
               P_0=P0, P_del=Pd, A_0=A0, A_del=Ad, A_core_0=Ac0, A_core_del=Acd,
               gamma_P=Pd/P0, gamma_A=Ad/A0, Y3=(Pd/P0)/(Ad/A0), Y3_core=(Pd/Acd)/(P0/Ac0),
               refl_abs_share_prompt=1 - Ac0/A0, refl_abs_share_delayed=1 - Acd/Ad)
    m, iv = z['nu_fission_mom_mean'], z['inverse_velocity_mean']
    P = _fs(m[0])
    NS = np.einsum('tdb->d', am[:, 1])
    out.update(P=P, L3=_fs(iv)/P, t_bf=_fs(m[1])/P, NS_all=_fs(NS)/P,
               NS_core=_fs(NS[core])/P, IV_core=_fs(iv[core])/P)
    rbf = z['r1_bt_birth_fraction']
    rnf = np.einsum('tdb->tb', z['r1_bt_nu_fission_mean'])
    r1 = {}
    for lab, s in my_r1_masks().items():
        b0, bd = _fs(rbf[0, s]), _fs(rbf[1:, s])
        p0, pd = _fs(rnf[0, s]), _fs(rnf[1:, s])
        r1[lab] = dict(gamma=(pd/bd)/(p0/b0), prompt_productivity=p0/b0,
                       prompt_birth_fraction=b0, delayed_birth_fraction=bd)
    out['r1'] = r1
    # D-p
    Pd_ = np.einsum('db->d', m[0])
    Ad_ = np.einsum('db->d', z['absorption_mean'])
    P3 = Pd_.reshape(NZ, NY, NX)                                           # [iz, iy, ix]
    A3 = Ad_.reshape(NZ, NY, NX)
    with np.errstate(divide='ignore', invalid='ignore'):
        y3 = np.where(A3 > 0, P3/np.where(A3 > 0, A3, 1.0), 0.0)
        sx, ax = P3.sum(axis=1), A3.sum(axis=1)                            # over iy: [iz, ix]
        yx = np.where(ax > 0, sx/np.where(ax > 0, ax, 1.0), 0.0)[:, None, :]*np.ones((1, NY, 1))
        sz, az = P3.sum(axis=(1, 2)), A3.sum(axis=(1, 2))
        yz = np.where(az > 0, sz/np.where(az > 0, az, 1.0), 0.0)[:, None, None]*np.ones((1, NY, NX))
    ys = dict(y3=y3.ravel(), y_x=yx.ravel(), y_z=yz.ravel())
    At_d = np.einsum('tdb->td', am[:, 0])
    out['proxy_onegen'] = {k: (_fs(At_d[1:].sum(axis=0)*y)/Bd)/(_fs(At_d[0]*y)/B[0])
                           for k, y in ys.items()}
    out['proxy_Lpop'] = {k: _fs(y*iv)/_fs(y*Pd_) for k, y in ys.items()}
    return out


@pytest.fixture(scope='module')
def export_full():
    return make_export(7, 0.0064, r1_dest=NR1)


def test_synthetic_export_preconditions(export_full):
    """The design the D-a1..D-p tests rely on: destination and birth not interchangeable
    in the absorption tallies (core2 on births differs), moments distinct, zero absorption in
    some destinations, the delayed types not all alike."""
    z = export_full
    core, _ = my_core2_ring()
    am = z['bt_absorption_mom_mean']
    assert abs(_fs(am[0, 0][core, :])/_fs(am[0, 0][:, core]) - 1) > 1e-2
    assert abs(_fs(am[1, 1])/_fs(am[1, 0]) - 1) > 0.5
    assert abs(_fs(z['nu_fission_mom_mean'][2])/_fs(z['nu_fission_mom_mean'][1]) - 1) > 0.5
    assert np.sum(np.einsum('db->d', z['absorption_mean']) == 0) == 16
    p = [_fs(z['bt_nu_fission_mean'][t])/_fs(z['bt_birth_fraction'][t]) for t in range(7)]
    assert np.ptp(p[1:])/p[0] > 1e-3 and abs(p[6]/p[0] - 1) > 1e-2


def _check_3d(got: dict, mine: dict, rtol=1e-12):
    for k in ('B_t', 'P_type', 'gamma_P_by_family'):
        _close(got[k], mine[k], rtol, k)
    for k in ('s', 'P_0', 'P_del', 'A_0', 'A_del', 'A_core_0', 'A_core_del', 'gamma_P', 'gamma_A',
              'Y3', 'Y3_core', 'refl_abs_share_prompt', 'refl_abs_share_delayed', 'P', 'L3',
              't_bf', 'NS_all', 'NS_core', 'IV_core'):
        assert got[k] == pytest.approx(mine[k], rel=rtol, abs=0), k
    assert list(got['r1']) == list(mine['r1']) or len(got['r1']) == len(mine['r1'])
    for (gk, gv), (mk, mv) in zip(got['r1'].items(), mine['r1'].items()):
        for q in ('gamma', 'prompt_productivity', 'prompt_birth_fraction',
                  'delayed_birth_fraction'):
            assert gv[q] == pytest.approx(mv[q], rel=rtol, abs=0), (gk, mk, q)
    for kind in ('proxy_onegen', 'proxy_Lpop'):
        assert set(got[kind]) == {'y3', 'y_x', 'y_z'}
        for y in ('y3', 'y_x', 'y_z'):
            assert math.isfinite(got[kind][y]), (kind, y)
            assert got[kind][y] == pytest.approx(mine[kind][y], rel=rtol, abs=0), (kind, y)


def test_tfm3d_replica_against_the_definitions(export_full):
    got = T.tfm3d_replica(export_full)
    mine = my_tfm3d(export_full)
    _check_3d(got, mine)
    # the proxy importances are distinct here, so their ratios say something
    assert abs(mine['proxy_onegen']['y_x']/mine['proxy_onegen']['y_z'] - 1) > 1e-4
    assert abs(mine['proxy_Lpop']['y3']/mine['proxy_Lpop']['y_z'] - 1) > 1e-3


def test_tfm3d_replica_born_types_and_families(export_full):
    """'del' sums types 1-6 (type 0 prompt); every family enters (a dropped family or the
    prompt type among the delayed moves s, P_del, A_del by far more than roundoff)."""
    z = export_full
    got = T.tfm3d_replica(z)
    B = z['bt_birth_fraction'].sum(axis=1)
    assert got['s'] == pytest.approx(B[1:].sum(), rel=1e-14)
    assert got['s'] == pytest.approx(0.0064, rel=1e-12)
    assert abs(B[1:6].sum()/got['s'] - 1) > 0.05 and abs(B[0:7].sum()/got['s'] - 1) > 10
    assert len(got['gamma_P_by_family']) == 6


def test_tfm3d_replica_r1_signature_is_per_birth_region(export_full):
    """R1: births selected per ring and band of the birth-bin centre, productivities
    summed over destinations (axis 1), never over births."""
    z = dict(export_full)
    got = T.tfm3d_replica(z)
    rbf, rnf = z['r1_bt_birth_fraction'], z['r1_bt_nu_fission_mean'].sum(axis=1)
    ring = my_r1_masks()['r10-17']
    want = (rnf[1:, ring].sum()/rbf[1:, ring].sum())/(rnf[0, ring].sum()/rbf[0, ring].sum())
    assert got['r1']['r10-17']['gamma'] == pytest.approx(want, rel=1e-12)
    gam = [v['gamma'] for v in got['r1'].values()]
    assert np.ptp(gam[:4]) > 1e-3                         # the rings differ in this design


# ======================================================================== D-a4 (1-D)
# ten fuel layers of unequal widths (4 to 8 cm, sum 60): a dx common to every fissile cell would
# cancel in a delayed-over-prompt ratio (the verifier's mutant V1, REV-03e47bd-01)
FUEL_W = (4.0, 8.0, 5.0, 7.0, 6.0, 6.0, 7.0, 5.0, 8.0, 4.0)
Z_EDGES = np.array([-60.0] + list(-40.0 + np.concatenate([[0.0], np.cumsum(FUEL_W)]))
                   + [39.75, 43.75, 62.0])
NREG = Z_EDGES.size - 1
FUEL = np.zeros(NREG, bool)
FUEL[1:11] = True
PROFILE = np.array([0.55, 0.8, 1.0, 1.2, 1.3, 1.3, 1.2, 1.05, 0.9, 0.6])
SPECS = {
    'casmo-2': dict(G=2, chi_p=[0.975, 0.025], chi_d=[[0.975, 0.025]]*3, scale=1.0, tl=True),
    'casmo-4': dict(G=3, chi_p=[0.76, 0.235, 0.005],
                    chi_d=[[0.30, 0.66, 0.04], [0.22, 0.73, 0.05], [0.12, 0.82, 0.06]],
                    scale=1.0, tl=True),
    'casmo-8': dict(G=3, chi_p=[0.74, 0.25, 0.01],
                    chi_d=[[0.35, 0.62, 0.03], [0.28, 0.68, 0.04], [0.18, 0.77, 0.05]],
                    scale=1.02, tl=True),
    'p4b_record_casmo-2': dict(G=2, chi_p=[0.975, 0.025], chi_d=[[0.975, 0.025]]*3,
                               scale=0.98, tl=False),
}


def _prov(tag, structure) -> dict:
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck' + tag),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp' + tag)], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': structure,
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


def make_set(name: str) -> sg.SurrogateSet:
    """Reflector [-60, -40] | ten fuel layers of 4-8 cm | reflector [20, 39.75], [39.75, 43.75]
    (its first cell centre is z = 40.0 exactly at m = 8), [43.75, 62]; D != 1; three
    families; transverse leakage except in the P4b stand-in."""
    sp = SPECS[name]
    G = sp['G']
    if G == 2:
        Dg, vg, sag, rsag = [1.37, 0.41], [1.7e+7, 2.9e+5], [2.5e-3, 6.1e-2], [4.2e-4, 1.8e-2]
        nsg = [3.3e-3, 1.04e-1]
        sc = np.zeros((NREG, 2, 2))
        sc[:, 1, 0] = 1.85e-2
        sc[~FUEL, 1, 0] = 4.4e-2
        sc[:, 0, 1] = 2.2e-5
        Drefl = [1.12, 0.26]
        edges = [2.0e+7, 0.625, 1.0e-5]
    else:
        Dg, vg, sag, rsag = ([1.9, 1.05, 0.38], [2.2e+7, 1.1e+6, 2.8e+5],
                            [1.1e-3, 6.0e-3, 6.4e-2], [2.0e-4, 1.1e-3, 1.9e-2])
        nsg = [1.6e-3, 6.5e-3, 1.10e-1]
        sc = np.zeros((NREG, 3, 3))
        sc[:, 1, 0] = 4.1e-2
        sc[:, 2, 0] = 3.0e-3
        sc[:, 2, 1] = 2.6e-2
        sc[:, 1, 2] = 1.5e-4
        sc[~FUEL, 1, 0] = 6.3e-2
        sc[~FUEL, 2, 1] = 5.1e-2
        Drefl = [1.55, 0.88, 0.24]
        edges = [2.0e+7, 1.0e+5, 0.625, 1.0e-5]
    D = np.tile(Dg, (NREG, 1))
    D[~FUEL] = Drefl
    D[:, 0] *= np.linspace(0.96, 1.04, NREG)
    v = np.tile(vg, (NREG, 1))
    v[:, -1] *= np.linspace(1.05, 0.95, NREG)
    sa = np.tile(sag, (NREG, 1))
    sa[~FUEL] = rsag
    ns = np.zeros((NREG, G))
    ns[1:11] = np.outer(PROFILE, nsg)*sp['scale']
    arrays = dict(D=D, v=v, sigma_a=sa, sigma_t=sa + sc.sum(axis=1), nu_sigma_f=ns,
                  chi_prompt=np.tile(sp['chi_p'], (NREG, 1)), scatter=sc,
                  flux=np.ones((NREG, G)), fission_production=ns.sum(axis=1),
                  beta=np.array([[2.1e-4, 2.4e-4, 2.3e-4][:G], [1.3e-3, 1.2e-3, 1.25e-3][:G],
                                 [4.0e-3, 4.6e-3, 4.4e-3][:G]]),
                  chi_delayed=np.array(sp['chi_d'], dtype=float),
                  lambda_=np.array([0.0133, 0.12, 0.85]),
                  beta_region=np.zeros((NREG, 3, G)), lambda_region=np.zeros((NREG, 3)),
                  chi_fallback=~FUEL, group_edges_ev=np.array(edges), z_edges_cm=Z_EDGES)
    if sp['tl']:
        tl = np.tile(np.linspace(3.0e-4, 9.0e-4, G), (NREG, 1))
        tl[~FUEL] *= 2.5
        arrays['transverse_leakage'] = tl*np.linspace(0.9, 1.1, NREG)[:, None]
    return sg.SurrogateSet(group_structure={2: 'CASMO-2', 3: 'CASMO-4'}[G], layout='z',
                           provenance=_prov(name, 'CASMO-2'), **arrays)


def my_cells(s):
    w = np.diff(np.asarray(s.z_edges_cm, dtype=float))
    reg = np.repeat(np.arange(w.size), M)
    dx = np.repeat(w/M, M)
    zc = float(s.z_edges_cm[0]) + np.concatenate([[0.0], np.cumsum(dx)[:-1]]) + dx/2
    return reg, dx, zc


def my_ann(s) -> np.ndarray:
    """Dense neutron block without fission, group-major (g n + i)."""
    reg, dx, _ = my_cells(s)
    G, n = s.groups, reg.size
    D = np.asarray(s.D)[reg].T
    rem = np.asarray(s.sigma_a)[reg].T
    if s.transverse_leakage is not None:
        rem = rem + np.asarray(s.transverse_leakage)[reg].T
    sc = np.asarray(s.scatter)[reg]                                     # (n, to, from)
    c = np.diff(np.concatenate([[0.0], np.cumsum(dx)])[:-1] + dx/2)
    A = np.zeros((G*n, G*n))
    ii = np.arange(n)
    for g in range(G):
        o = g*n
        A[o + ii, o + ii] += rem[g] + sc[:, :, g].sum(axis=1) - sc[:, g, g]
        for i in range(n - 1):
            # face conductance (TASK-20261201-01 R4b2-1): the harmonic mean over the centre
            # distance, or, where both the widths and D differ (exact float !=), the two
            # half-cell resistances in series
            if dx[i] != dx[i + 1] and D[g, i] != D[g, i + 1]:
                cf = 2.0*D[g, i]*D[g, i + 1]/(dx[i]*D[g, i + 1] + dx[i + 1]*D[g, i])
            else:
                cf = 2.0*D[g, i]*D[g, i + 1]/(D[g, i] + D[g, i + 1])/c[i]
            A[o + i, o + i] += cf/dx[i]
            A[o + i, o + i + 1] -= cf/dx[i]
            A[o + i + 1, o + i + 1] += cf/dx[i + 1]
            A[o + i + 1, o + i] -= cf/dx[i + 1]
        A[o, o] += 2.0*D[g, 0]/dx[0]**2
        A[o + n - 1, o + n - 1] += 2.0*D[g, -1]/dx[-1]**2
        for h in range(G):
            if h != g:
                A[o + ii, h*n + ii] -= sc[:, g, h]
    return A


def my_sources(s, st):
    reg, _, _ = my_cells(s)
    ns = np.asarray(s.nu_sigma_f)[reg].T/float(st.k)
    F = ns*np.asarray(st.phi0)
    beta = np.asarray(s.beta)
    chi_p = np.asarray(s.chi_prompt)[reg].T
    q0 = chi_p*np.einsum('h,hn->n', 1.0 - beta.sum(axis=0), F)[None, :]
    fam = np.einsum('ig,ih,hn->ign', np.asarray(s.chi_delayed), beta, F)
    return ns, q0, fam


def my_surr1d(s, st) -> dict:
    reg, dx, zc = my_cells(s)
    G, n = s.groups, reg.size
    A = my_ann(s)
    ns, q0, fam = my_sources(s, st)
    q = {'prompt': q0, 'delayed': fam.sum(axis=0)}
    for i in range(fam.shape[0]):
        q[f'family_{i + 1}'] = fam[i]
    sa = np.asarray(s.sigma_a)[reg].T                                   # physical absorption
    inv_v = 1.0/np.asarray(s.v)[reg].T
    psi0, phi0 = np.asarray(st.psi0), np.asarray(st.phi0)
    win = np.abs(zc) < 40.0
    f = {}
    for t, qt in q.items():
        Q = float(np.einsum('gn,n->', qt, dx))
        phi = np.linalg.solve(A, qt.ravel()).reshape(G, n)/Q
        f[t] = dict(P=np.einsum('gn,gn,n->', ns, phi, dx),
                    abs40=np.einsum('gn,gn,n->', sa[:, win], phi[:, win], dx[win]),
                    psi=np.einsum('gn,gn,n->', psi0, qt, dx)/Q)
    out = {f'gamma1_{k}': f['delayed'][k]/f['prompt'][k] for k in ('P', 'abs40', 'psi')}
    out['Y1'] = out['gamma1_P']/out['gamma1_abs40']
    prod = np.einsum('gn,gn,n->', ns, phi0, dx)
    out['Lambda1_flat40'] = np.einsum('gn,gn,n->', phi0[:, win], inv_v[:, win], dx[win])/prod
    out['Lambda1_flat'] = np.einsum('gn,gn,n->', phi0, inv_v, dx)/prod
    chk = np.linalg.solve(A, (q0 + fam.sum(axis=0)).ravel()).reshape(G, n)
    out['V_a1_rel'] = float(np.abs(chk - phi0).max()/np.abs(phi0).max())
    out['oracle_residual'] = float(np.abs(A @ phi0.ravel() - (q0 + fam.sum(axis=0)).ravel()).max()
                                   / np.abs(q0).max())
    out['gamma1_psi_by_family'] = [f[f'family_{i + 1}']['psi']/f['prompt']['psi']
                                   for i in range(fam.shape[0])]
    out['n_window'] = int(win.sum())
    out['n_on_edge'] = int(np.sum(np.abs(zc) == 40.0))
    return out


@pytest.fixture(scope='module')
def sets1d():
    sets = {n: make_set(n) for n in SPECS}
    st = {n: sg.static_state(s, M) for n, s in sets.items()}
    mine = {n: my_surr1d(sets[n], st[n]) for n in sets}
    return SimpleNamespace(sets=sets, st=st, mine=mine)


def test_oracle_operator_is_the_solvers_discretization(sets1d):
    """This module's A_nn reproduces the solver's critical state: A_nn phi0 = q_0 + q_del to
    roundoff (the one-generation identity, independently of the tool), and one cell centre
    lies on z = 40.0 exactly (outside the strict window)."""
    _, dx, _ = my_cells(sets1d.sets['casmo-4'])
    assert len(set(dx[np.repeat(FUEL, M)].tolist())) == 5            # unequal fissile cells
    assert Z_EDGES[1] == -40.0 and Z_EDGES[11] == 20.0
    for n, mine in sets1d.mine.items():
        assert mine['oracle_residual'] < 1e-9, n
        assert mine['V_a1_rel'] < 3e-11, n
        assert mine['n_on_edge'] == 1 and mine['n_window'] == 88, n
    m4, m2 = sets1d.mine['casmo-4'], sets1d.mine['casmo-2']
    assert abs(m4['gamma1_P'] - 1) > 0.02 and abs(m4['gamma1_psi'] - 1) > 0.02
    assert abs(m4['Y1']/m2['Y1'] - 1) > 0.02                         # C4 and C2 differ


def test_surr1d_against_the_definitions(sets1d):
    for n, s in sets1d.sets.items():
        got = T.surr1d(s, sets1d.st[n])
        mine = sets1d.mine[n]
        for k in ('gamma1_P', 'gamma1_abs40', 'gamma1_psi', 'Y1', 'Lambda1_flat40',
                  'Lambda1_flat'):
            assert got[k] == pytest.approx(mine[k], rel=1e-12, abs=0), (n, k)
        _close(got['gamma1_psi_by_family'], mine['gamma1_psi_by_family'], 1e-12, n)
        assert got['V_a1_rel'] == pytest.approx(mine['V_a1_rel'], rel=0.05), n
        assert got['V_a1_rel'] < 3e-11
        assert got['z_window_cells'] == 88 and got['m'] == M and got['k_fv'] == sets1d.st[n].k
        assert got['set_sha256'] == s.sha256
        assert got['Y1'] == pytest.approx(got['gamma1_P']/got['gamma1_abs40'], rel=1e-15)


def test_surr1d_fates_are_per_born_neutron(sets1d):
    """phi_t is normalized by <q_t> (one neutron born of each type): the prompt fate's
    absorption plus transverse loss plus the zero-flux face current is one neutron, its
    production is the k-scaled production per birth, and family fates follow chi_d,i."""
    s, st = sets1d.sets['casmo-4'], sets1d.st['casmo-4']
    got = T.surr1d(s, st)
    f = got['fates']
    for t in ('prompt', 'delayed', 'family_1', 'family_3'):
        assert 0.0 < f[t]['abs40'] < f[t]['abs'] < 1.0, t
        assert f[t]['abs'] + f[t]['transverse'] < 1.0
        assert f[t]['abs'] + f[t]['transverse'] > 0.95, t
    assert f['family_3']['psi']/f['prompt']['psi'] != pytest.approx(
        f['family_1']['psi']/f['prompt']['psi'], rel=1e-3)


def test_surr1d_v_a1_is_abs_max_relative_for_a_negative_state(sets1d):
    """V-a1's measure is max|phi_chk - phi0| / max|phi0|: with the state's sign flipped the
    identity still holds and the measure is the same positive number (a signed max(phi0)
    denominator gives a negative one)."""
    import dataclasses
    s, st = sets1d.sets['casmo-4'], sets1d.st['casmo-4']
    neg = dataclasses.replace(st, phi0=-np.asarray(st.phi0), C0=-np.asarray(st.C0))
    got = T.surr1d(s, neg)
    assert got['V_a1_rel'] > 0
    assert got['V_a1_rel'] == pytest.approx(T.surr1d(s, st)['V_a1_rel'], rel=1e-6)


def test_surr1d_refuses_another_speed_or_mesh(sets1d):
    s = sets1d.sets['casmo-2']
    with pytest.raises(T.Refusal):
        T.surr1d(s, sg.static_state(s, M, u=1e-6))
    with pytest.raises(T.Refusal):
        T.surr1d(s, sg.static_state(s, 4), m=M)


# ======================================================================== D-a7 (XZ side)
def make_xz(seed: int, G: int = 2) -> dict:
    rng = np.random.default_rng(500 + seed)
    r = np.arange(45*40)
    ix, iz = r % 45, r // 45                         # r = iz 45 + ix
    xc, zc = -90 + 4.0*(ix + 0.5), -80 + 4.0*(iz + 0.5)
    shape = np.exp(-(xc/45.0)**2 - (zc/50.0)**2)
    core = (np.abs(xc) < 26) & (np.abs(zc) < 40)
    flux = np.stack([shape*(1 + 0.2*g)*rng.uniform(0.9, 1.1, r.size) for g in range(G)], axis=1)
    iv = np.stack([1e-7*(1 + 300*g)*(1 + 0.5*(~core) + 0.002*xc)*rng.uniform(0.95, 1.05, r.size)
                   for g in range(G)], axis=1)
    nsf = np.stack([core*(0.004 + 0.1*g)*(1 + 0.003*zc)*rng.uniform(0.9, 1.1, r.size)
                    for g in range(G)], axis=1)
    return {'flux': flux, 'inverse_velocity': iv, 'nu_sigma_f': nsf}


def my_xz_side(reps):
    mean = {k: sum(np.asarray(r[k], dtype=float) for r in reps)/len(reps)
            for k in ('flux', 'inverse_velocity', 'nu_sigma_f')}
    g = mean['flux'].shape[1] - 1
    phi = mean['flux'][:, g].reshape(40, 45)                           # [iz, ix]
    iv = mean['inverse_velocity'][:, g].reshape(40, 45)
    nsf = mean['nu_sigma_f'][:, g].reshape(40, 45)
    xc = -90 + 4.0*(np.arange(45) + 0.5)
    zc = -80 + 4.0*(np.arange(40) + 0.5)
    X, Z = np.meshgrid(xc, zc)
    inz = np.abs(Z) < 40

    def fw(mask, w):
        return _fs(iv[mask]*w[mask])/_fs(w[mask])
    sl, pw = fw(inz, phi), fw(inz, nsf*phi)
    co, re = fw(inz & (np.abs(X) < 22), phi), fw(inz & (np.abs(X) > 30), phi)
    return dict(slice_flux_weighted=sl, production_weighted=pw, production_over_slice=pw/sl,
                core_columns=co, reflector_columns=re, reflector_over_core=re/co,
                core_over_slice=co/sl, group=g)


def test_xz_side_against_the_definitions():
    reps = [make_xz(i) for i in range(5)]
    got = T.xz_side(reps)
    mine = my_xz_side(reps)
    for k in ('slice_flux_weighted', 'production_weighted', 'production_over_slice',
              'core_columns', 'reflector_columns', 'reflector_over_core', 'core_over_slice'):
        assert got[k] == pytest.approx(mine[k], rel=1e-12, abs=0), k
    assert got['group'] == 1 and got['structure'] == 'CASMO-2'
    assert abs(mine['reflector_over_core'] - 1) > 0.1
    with pytest.raises(T.Refusal):
        T.xz_side([{k: v[:-45] for k, v in r.items()} for r in reps])


# ======================================================================== D-a5, D-a6
def mean_world_inputs():
    """Per-replica 3-D values with a spread (the mean of ratios differs from the ratio of
    means) and two distinct 1-D sets."""
    reps = []
    for r in range(5):
        e = [0.03, -0.02, 0.05, -0.04, 0.01][r]
        f = [-0.02, 0.04, 0.01, 0.03, -0.05][r]
        reps.append(dict(s=0.0064*(1 + e), gamma_P=1.10*(1 + f), gamma_A=1.012*(1 - 0.5*e),
                         Y3=1.10*(1 + f)/(1.012*(1 - 0.5*e)), Y3_core=1.0003*(1 + 0.3*f),
                         A_0=0.99*(1 + 0.1*e),
                         L3=1.39e-4*(1 + 0.3*e), NS_all=1.357e-4*(1 + 0.2*f),
                         NS_core=5.46e-5*(1 - 0.2*e), t_bf=5.73e-5*(1 + 0.1*f),
                         IV_core=4.65e-5*(1 + 0.05*e)))
    c4 = dict(gamma1_P=1.0288, gamma1_abs40=1.0003, gamma1_psi=1.0322,
              Y1=1.0288/1.0003, Lambda1_flat40=1.40e-4, Lambda1_flat=1.41e-4)
    c2 = dict(gamma1_P=1.0001, gamma1_abs40=0.9999, gamma1_psi=0.9998,
              Y1=1.0001/0.9999, Lambda1_flat40=1.3906e-4, Lambda1_flat=1.407e-4)
    bT = np.array([0.007256, 0.007097, 0.007271, 0.007032, 0.007199])
    LT = np.array([51.587, 51.755, 51.802, 51.619, 51.791])*1e-6
    return reps, {'casmo-4': c4, 'casmo-2': c2, 'casmo-8': dict(c4)}, bT, LT


SCALARS = ('s', 'gamma_P', 'gamma_A', 'Y3', 'Y3_core', 'L3', 'NS_all', 'NS_core', 't_bf',
           'IV_core')


def my_factors(reps, one_d, bT, LT, b4, Ls) -> dict:
    c4, c2 = one_d['casmo-4'], one_d['casmo-2']
    col = {k: np.array([p[k] for p in reps], dtype=float) for k in SCALARS}
    g_op = bT/col['s']
    Y1 = c4['gamma1_P']/c4['gamma1_abs40']
    out = dict(g_op=g_op, radial=col['Y3']/Y1, axial=col['gamma_A']/c4['gamma1_abs40'],
               multigen=(g_op/col['gamma_P'])*(c4['gamma1_P']/c4['gamma1_psi']),
               in_core=col['Y3_core']/Y1)
    out['product'] = out['radial']*out['axial']*out['multigen']
    out['gap'] = bT/b4
    out['residual'] = out['gap']/out['product']
    for k in ('radial', 'axial', 'multigen'):
        out[f'ln_share_{k}'] = np.log(out[k])/np.log(out['gap'])
    F = dict(F1=np.full(5, Ls/c2['Lambda1_flat40']), F2=c2['Lambda1_flat40']/col['L3'],
             F3c=col['L3']/col['NS_all'], F3a=col['NS_all']/col['NS_core'],
             F3b=col['NS_core']/col['t_bf'], F4=col['t_bf']/LT)
    out.update(F)
    out['F3'] = F['F3c']*F['F3a']*F['F3b']
    out['F_target'] = Ls/LT
    for k in F:
        out[f'ln_share_{k}'] = np.log(F[k])/np.log(out['F_target'])
    return out


def my_headline(reps, one_d, p9c) -> dict:
    """D-a6: ratios of five-replica means (gamma_P, gamma_A, s, L3, NS_all, NS_core and t_bf
    averaged first), beta_T, Lambda_T, beta_eff(C2), beta_eff(C4), Lambda_surr from P9c."""
    c4, c2 = one_d['casmo-4'], one_d['casmo-2']
    mean = {k: math.fsum(p[k] for p in reps)/len(reps) for k in SCALARS}
    bT, LT = p9c['targets']['beta_T'], p9c['targets']['Lambda_T_s']
    b0 = p9c['reductions']['base']['beta_eff']
    b4 = p9c['reported_sets']['casmo-4']['beta_eff']
    Ls = p9c['reductions']['base']['Lambda_s']
    g_op = bT/mean['s']
    Y1 = c4['gamma1_P']/c4['gamma1_abs40']
    b = dict(beta_T=bT, gap=bT/b4, gap_total=bT/b0, g_op=g_op, gamma_P=mean['gamma_P'],
             gamma_A=mean['gamma_A'], radial=(mean['gamma_P']/mean['gamma_A'])/Y1,
             axial=mean['gamma_A']/c4['gamma1_abs40'],
             multigen=(g_op/mean['gamma_P'])/(c4['gamma1_psi']/c4['gamma1_P']),
             in_core=mean['Y3_core']/Y1)
    b['product'] = b['radial']*b['axial']*b['multigen']
    b['residual'] = b['gap']/b['product']
    b['ln_shares'] = {k: math.log(b[k])/math.log(b['gap']) for k in ('radial', 'axial',
                                                                       'multigen')}
    L = dict(Lambda_surr=Ls, Lambda_T=LT, L3=mean['L3'], NS_all=mean['NS_all'],
             NS_core=mean['NS_core'], t_bf=mean['t_bf'], IV_core=mean['IV_core'],
             Lambda1_flat40=c2['Lambda1_flat40'])
    F = dict(F1=Ls/c2['Lambda1_flat40'], F2=c2['Lambda1_flat40']/mean['L3'],
             F3c=mean['L3']/mean['NS_all'], F3a=mean['NS_all']/mean['NS_core'],
             F3b=mean['NS_core']/mean['t_bf'], F4=mean['t_bf']/LT)
    L.update(F)
    L['F3'] = F['F3c']*F['F3a']*F['F3b']
    L['product'] = math.prod(F.values())
    L['target'] = Ls/LT
    L['ln_shares'] = {k: math.log(v)/math.log(L['target']) for k, v in F.items()}
    return dict(beta=b, Lambda=L, s=my_mean_se([p['s'] for p in reps]))


def _p9c_stub(bT_mean, LT_mean, b0, b4, Ls):
    return dict(targets=dict(beta_T=bT_mean, Lambda_T_s=LT_mean),
                reductions=dict(base=dict(beta_eff=b0, Lambda_s=Ls)),
                reported_sets={'casmo-4': dict(beta_eff=b4)})


def test_attribution_factors_per_replica():
    reps, one_d, bT, LT = mean_world_inputs()
    b4, Ls = 0.0066707, 1.25058e-4
    got = T.attribution_factors(reps, bT, LT, one_d, b4, Ls)
    mine = my_factors(reps, one_d, bT, LT, b4, Ls)
    for k, v in mine.items():
        _close(got[k], v, 1e-13, k)
    _close(got['product_identity'], got['g_op']/one_d['casmo-4']['gamma1_psi'], 1e-15)
    _close(got['product'], got['product_identity'], 1e-14)
    _close(got['F_product'], got['F_target'], 1e-14)
    assert np.ptp(got['gap']) > 1e-3 and np.ptp(got['F4']) > 1e-5      # per replica, not the mean


def test_attribution_factors_use_casmo_4_for_beta_and_casmo_2_for_lambda():
    reps, one_d, bT, LT = mean_world_inputs()
    swapped = {'casmo-4': one_d['casmo-2'], 'casmo-2': one_d['casmo-4'],
               'casmo-8': one_d['casmo-8']}
    a = T.attribution_factors(reps, bT, LT, one_d, 0.0066707, 1.25e-4)
    b = T.attribution_factors(reps, bT, LT, swapped, 0.0066707, 1.25e-4)
    assert _rel(a['radial'], b['radial']) > 1e-3 and _rel(a['F1'], b['F1']) > 1e-3


def test_attribution_headline_is_ratios_of_means():
    reps, one_d, bT, LT = mean_world_inputs()
    p9c = _p9c_stub(math.fsum(bT)/5, math.fsum(LT)/5, 0.0064639, 0.0066707, 1.25058e-4)
    got = T.attribution_headline(reps, one_d, p9c)
    mine = my_headline(reps, one_d, p9c)
    for k in ('beta_T', 'gap', 'gap_total', 'g_op', 'gamma_P', 'gamma_A', 'radial', 'axial',
              'multigen', 'in_core', 'product', 'residual'):
        assert got['beta'][k] == pytest.approx(mine['beta'][k], rel=1e-14, abs=0), k
    for k, v in mine['beta']['ln_shares'].items():
        assert got['beta']['ln_shares'][k] == pytest.approx(v, rel=1e-12), k
    for k in ('Lambda_surr', 'Lambda_T', 'L3', 'NS_all', 'NS_core', 't_bf', 'IV_core',
              'Lambda1_flat40', 'F1', 'F2', 'F3c', 'F3a', 'F3b', 'F4', 'F3', 'product', 'target'):
        assert got['Lambda'][k] == pytest.approx(mine['Lambda'][k], rel=1e-14, abs=0), k
    for k, v in mine['Lambda']['ln_shares'].items():
        assert got['Lambda']['ln_shares'][k] == pytest.approx(v, rel=1e-12), k
    m, se = mine['s']
    assert got['beta']['delayed_birth_share'][0] == pytest.approx(float(m), rel=1e-15)
    assert got['beta']['delayed_birth_share'][1] == pytest.approx(float(se), rel=1e-12)
    # the ratio of means is not the mean of the per-replica factors here
    fac = T.attribution_factors(reps, bT, LT, one_d, 0.0066707, 1.25058e-4)
    for k in ('radial', 'multigen'):
        assert abs(float(np.mean(fac[k]))/got['beta'][k] - 1) > 1e-6, k
    for k in ('F2', 'F3c', 'F3a', 'F3b', 'F4'):
        assert abs(float(np.mean(fac[k]))/got['Lambda'][k] - 1) > 1e-8, k
    assert got['beta']['residual'] == pytest.approx(
        got['beta']['gap']/got['beta']['product'], rel=1e-15)


def test_mean_se_is_ddof_1_over_sqrt_n():
    x = np.array([[1.0, 10.0], [2.0, 13.0], [4.0, 7.0], [8.0, 11.0], [5.0, 9.0]])
    m, se = T.mean_se(x)
    mm, ms = my_mean_se(x)
    _close(m, mm, 1e-15)
    _close(se, ms, 1e-15)
    assert float(se[0]) == pytest.approx(math.sqrt(np.var(x[:, 0], ddof=1)/5), rel=1e-15)
    d = T._ms([1.0, 2.0, 4.0, 8.0, 5.0])
    assert float(d['se']) == pytest.approx(float(ms[0]), rel=1e-15)


# ======================================================================== the synthetic world (CLI)
DELTA_PASS, DELTA_FAIL = 2.3e-4, 3.0e-3
E_S = np.array([0.02, -0.015, 0.01, -0.025, 0.01])
D_BT = np.array([0.012, -0.011, 0.014, -0.019, 0.004])
D_LT = np.array([-0.002, 0.0012, 0.0021, -0.0018, 0.0019])


def _meshes() -> dict:
    return {'A': dict(T.MESH_A, key='A'), 'R1': dict(T.MESH_R1, key='R1')}


def _write_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, sort_keys=True))


def write_world(root: Path, tag: str, sets: dict, s_r: np.ndarray, bT_r, LT_r,
                exports=None) -> SimpleNamespace:
    """P9 (tfm_layers listed out of order, case.yaml pinning five exports), P9c (native and a
    differing Haswell counterfactual.json), P4c3, the sets; returns the pins to patch."""
    w = root/tag
    p9, p9c, p4c3 = w/'p9', w/'p9c', w/'p4c3'
    sd = root/'sets'
    if not sd.exists():
        for n, s in sets.items():
            s.write(sd/n)
    set_pins = {n: (f'sets/{n}', s.sha256, f'rec/{{leg}}/{n}', {'native': _hx('k'),
                                                                 'haswell': _hx('k')})
                for n, s in sets.items()}
    # exports
    reps, ex = [], []
    for r in range(5):
        e = w/'exports'/f'e{r + 1}'
        e.mkdir(parents=True)
        z = exports[r] if exports is not None else make_export(r, float(s_r[r]))
        np.savez_compressed(e/'tfm_b_matrices.npz', **z, unrelated=np.arange(3))
        _write_json(e/'manifest.json', {'meshes': _meshes()})
        reps.append(dict(id=f'seed{r + 1}', path=os.path.relpath(e, p9/'case'),
                         sha256=_sha(e/'tfm_b_matrices.npz')))
        ex.append(my_tfm3d(z))
    (p9/'case').mkdir(parents=True)
    (p9/'case'/'case.yaml').write_text(yaml.safe_dump({'source': {'replicas': reps}}))
    _write_json(p9/'manifest.json', {'artifacts_sha256': {}, 'kind': 'synthetic P9'})
    fam = [[float(b*f) for f in FAM] for b in bT_r]
    per = [dict(replica=LABELS[r], parameters=dict(
        operator=dict(beta_by_family=fam[r], Lambda_c_s=float(LT_r[r]), definition='synthetic'),
        p3=dict(Lambda_TFM_s=float(LT_r[r])*1.04, beta=float(bT_r[r])*0.97,
                beta_by_family=[x*0.97 for x in fam[r]]))) for r in (3, 0, 4, 1, 2)]
    _write_json(p9/'tfm_layers'/'manifest.json', {'operators': {'primary': {'per_replica': per}}})
    (p9/'compare'/'native').mkdir(parents=True)
    np.savez(p9/'compare'/'native'/'compare.npz', x=np.arange(4.0))
    # P9c
    red = {n: T.reduction(s, sg.static_state(s, M)) for n, s in sets.items()}
    sums = [math.fsum(f) for f in fam]
    cf = dict(leg='native', valid=True, p9_manifest_sha256=_sha(p9/'manifest.json'),
              targets=dict(beta_T=math.fsum(sums)/5, Lambda_T_s=math.fsum(LT_r)/5,
                           per_replica=dict(labels=LABELS, beta_by_family=fam,
                                            Lambda_c_s=[float(x) for x in LT_r])),
              ifp=dict(Lambda_c_s_mean=float(np.mean(LT_r))*0.98, beta_mean=0.0070,
                       per_replica=[dict(Lambda_IFP_s=float(x)*0.98, Lambda_s=float(x)*0.985,
                                         beta=0.0068) for x in LT_r]),
              reductions={'base': T.jsonable(red['casmo-2'])},
              reported_sets={n: T.jsonable(red[n]) for n in
                             ('casmo-4', 'casmo-8', 'p4b_record_casmo-2')})
    _write_json(p9c/'counterfactual'/'native'/'counterfactual.json', cf)
    hw = copy.deepcopy(cf)
    hw['leg'] = 'haswell'
    for blk in [hw['reductions']['base']] + list(hw['reported_sets'].values()):
        blk['beta_eff'] *= 1 + 1e-9
        blk['k_fv'] *= 1 + 1e-9
    _write_json(p9c/'counterfactual'/'haswell'/'counterfactual.json', hw)
    _write_json(p9c/'manifest.json', {'artifacts_sha256': {}, 'kind': 'synthetic P9c'})
    # P4c3
    files = {}
    (p4c3/'export_record').mkdir(parents=True)
    for i, seed in enumerate(range(2101, 2106)):
        xz = make_xz(i)
        f = p4c3/'export_record'/f'replica_{seed}.npz'
        np.savez(f, **{f'XZ__CASMO-2__{k}': v for k, v in xz.items()},
                 **{'XZ__CASMO-4__flux': np.ones((1800, 4))})
        files[f.name] = _sha(f)
    _write_json(p4c3/'export_record'/'manifest.json', {'files_sha256': files})
    _write_json(p4c3/'manifest.json', {'kind': 'synthetic P4c3'})
    pins = dict(SETS=set_pins, P9_MANIFEST_SHA256=_sha(p9/'manifest.json'),
                P9_TFM_MANIFEST_SHA256=_sha(p9/'tfm_layers'/'manifest.json'),
                P9_COMPARE_NPZ_SHA256={'native': _sha(p9/'compare'/'native'/'compare.npz'),
                                       'haswell': _hx('none')},
                P9_CASE_YAML_SHA256=_sha(p9/'case'/'case.yaml'),
                EXPORT_SHA256=tuple(r['sha256'] for r in reps),
                P9C_MANIFEST_SHA256=_sha(p9c/'manifest.json'),
                P9C_CF_JSON_SHA256=_sha(p9c/'counterfactual'/'native'/'counterfactual.json'),
                P4C3_MANIFEST_SHA256=_sha(p4c3/'manifest.json'),
                P4C3_EXPORT_MANIFEST_SHA256=_sha(p4c3/'export_record'/'manifest.json'),
                P4C3_REPLICA_SHA256={seed: files[f'replica_{seed}.npz']
                                     for seed in range(2101, 2106)},
                EXPORT_KEYS=dict(T.EXPORT_KEYS, r1_bt_nu_fission_mean=(7, R1_DEST, NR1)))
    return SimpleNamespace(root=root, p9=p9, p9c=p9c, p4c3=p4c3, pins=pins, cf=cf, red=red,
                           mine3d=ex, bT=np.asarray(bT_r, dtype=float),
                           LT=np.asarray(LT_r, dtype=float), s_r=s_r)


def apply(mp, w):
    for k, v in w.pins.items():
        mp.setattr(T, k, v)
    mp.delenv('OPENBLAS_CORETYPE', raising=False)


def run_attr(w, out, leg='native', native=None, extra=(), p9=None, p9c=None, p4c3=None):
    argv = ['attribution', '--output-dir', str(out), '--leg', leg,
            '--p9-record', str(p9 or w.p9), '--p9c-record', str(p9c or w.p9c),
            '--p4c3', str(p4c3 or w.p4c3), '--root', str(w.root)]
    if native is not None:
        argv += ['--native', str(native)]
    return T.main(argv + list(extra))


def _load(out: Path):
    rec = json.loads((out/'attribution.json').read_text())
    man = json.loads((out/'manifest.json').read_text())
    with np.load(out/'attribution.npz') as zf:
        arr = {k: np.array(zf[k]) for k in zf.files}
    return rec, man, arr


@pytest.fixture(scope='module')
def world(tmp_path_factory, sets1d):
    """The passing world (V-a5 residual 2.3e-4 by design) and its native and Haswell runs."""
    root = tmp_path_factory.mktemp('attrworld')
    sets = sets1d.sets
    psi1 = sets1d.mine['casmo-4']['gamma1_psi']
    b4 = T.reduction(sets['casmo-4'], sets1d.st['casmo-4'])['beta_eff']
    Ls = T.reduction(sets['casmo-2'], sets1d.st['casmo-2'])['Lambda_s']
    s_r = b4/psi1*(1 + DELTA_PASS)*(1 + E_S)
    bT_r = b4*1.075*(1 + D_BT)
    LT_r = Ls/2.42*(1 + D_LT)
    w = write_world(root, 'pass', sets, s_r, bT_r, LT_r)
    mp = pytest.MonkeyPatch()
    apply(mp, w)
    out = root/'out_native'
    code = run_attr(w, out)
    mp.setenv('OPENBLAS_CORETYPE', 'Haswell')
    out_h = root/'out_haswell'
    code_h = run_attr(w, out_h, leg='haswell', native=out)
    mp.undo()
    return SimpleNamespace(w=w, out=out, code=code, out_h=out_h, code_h=code_h, psi1=psi1,
                           b4=b4, Ls=Ls, sets1d=sets1d)


def _mine_world(world):
    return world.w.mine3d, world.sets1d.mine


def test_world_preconditions(world):
    """The design the CLI tests rely on: replicas differ, the delayed share puts the V-a5
    residual at 2.3e-4, the per-replica targets differ from their mean, and the tfm_layers
    list is out of export order."""
    rep, one_d = _mine_world(world)
    s = np.array([p['s'] for p in rep])
    _close(s, world.w.s_r, 1e-13)
    resid = one_d['casmo-4']['gamma1_psi']*math.fsum(s)/5/world.b4
    assert resid - 1 == pytest.approx(DELTA_PASS, rel=1e-6)
    assert np.ptp(world.w.bT)/np.mean(world.w.bT) > 0.02
    per = json.loads((world.w.p9/'tfm_layers'/'manifest.json').read_text())
    assert [p['replica'] for p in per['operators']['primary']['per_replica']] != LABELS


def test_native_run_exit_and_files(world):
    assert world.code == 0
    rec, man, arr = _load(world.out)
    assert rec['valid'] is True and rec['leg'] == 'native' and 'stop' not in rec
    assert man['subcommand'] == 'attribution' and man['card'] == T.CARD_P9D
    assert man['verdict'] == {'passed': True, 'exit_code': 0}
    files = sorted(str(p.relative_to(world.out)) for p in world.out.rglob('*')
                   if p.is_file() and p.name != 'manifest.json')
    assert files == ['attribution.json', 'attribution.npz']
    assert sorted(man['artifacts_sha256']) == files
    for f in files:
        assert man['artifacts_sha256'][f] == _sha(world.out/f)
    assert set(rec['validity']) == {'V-a0', 'V-a1', 'V-a2', 'V-a3', 'V-a5'}
    for k, v in rec['validity'].items():
        assert v['passed'] is True, k
    assert 'OQ-98' in rec['uncertainty_note'] and 'not propagated' in rec['uncertainty_note']
    assert rec['replicas']['labels'] == LABELS
    assert rec['replicas']['exports'] == ['seed1', 'seed2', 'seed3', 'seed4', 'seed5']


def test_native_per_replica_3d_arrays(world):
    """attribution.npz: replica r is export seed r, paired by label (the tfm_layers list is
    out of order), with this module's D-a1, D-a2, D-a3 and D-p values."""
    _, _, arr = _load(world.out)
    rep, _ = _mine_world(world)
    assert arr['replica'].tolist() == [1, 2, 3, 4, 5]
    _close(arr['beta_T'], world.w.bT, 1e-15, 'beta_T')                # paired by label
    _close(arr['Lambda_T'], world.w.LT, 1e-15, 'Lambda_T')
    for k in ('s', 'P_0', 'P_del', 'A_0', 'A_del', 'A_core_0', 'A_core_del', 'gamma_P',
              'gamma_A', 'Y3', 'Y3_core', 'refl_abs_share_prompt', 'refl_abs_share_delayed',
              'P', 'L3', 't_bf', 'NS_all', 'NS_core', 'IV_core'):
        _close(arr[k], [p[k] for p in rep], 1e-12, k)
    _close(arr['B_t'], [p['B_t'] for p in rep], 1e-12)
    _close(arr['P_type'], [p['P_type'] for p in rep], 1e-12)
    _close(arr['gamma_P_by_family'], [p['gamma_P_by_family'] for p in rep], 1e-12)
    labs = list(rep[0]['r1'])
    for q in ('gamma', 'prompt_productivity', 'prompt_birth_fraction', 'delayed_birth_fraction'):
        _close(arr[f'r1_{q}'], [[p['r1'][lab][q] for lab in labs] for p in rep], 1e-12, q)
    for q in ('onegen', 'Lpop'):
        v = np.array([[p[f'proxy_{q}'][y] for y in ('y3', 'y_x', 'y_z')] for p in rep])
        _close(arr[f'proxy_{q}'], v, 1e-12, q)
        _close(arr[f'proxy_{q}_ratio'], np.stack([v[:, 1]/v[:, 2], v[:, 0]/v[:, 2]], axis=1),
               1e-12, q)


def test_native_factors_headline_and_uncertainty(world):
    rec, _, arr = _load(world.out)
    rep, one_d = _mine_world(world)
    cf = world.w.cf
    b4 = cf['reported_sets']['casmo-4']['beta_eff']
    Ls = cf['reductions']['base']['Lambda_s']
    fac = my_factors(rep, one_d, world.w.bT, world.w.LT, b4, Ls)
    for k, v in fac.items():
        _close(arr[f'factor_{k}'], v, 1e-11, k)
        m, se = my_mean_se(v)
        assert rec['factors'][k]['mean'] == pytest.approx(float(m), rel=1e-11), k
        if float(se) > 1e-14*abs(float(m)):
            assert rec['factors'][k]['se'] == pytest.approx(float(se), rel=1e-6), k
    head = my_headline(rep, one_d, cf)
    for k in ('radial', 'axial', 'multigen', 'product', 'gap', 'gap_total', 'g_op', 'in_core',
              'residual'):
        assert rec['headline']['beta'][k] == pytest.approx(head['beta'][k], rel=1e-11), k
    for k in ('F1', 'F2', 'F3c', 'F3a', 'F3b', 'F4', 'F3', 'product', 'target'):
        assert rec['headline']['Lambda'][k] == pytest.approx(head['Lambda'][k], rel=1e-11), k
    for k, v in head['beta']['ln_shares'].items():
        assert rec['headline']['beta']['ln_shares'][k] == pytest.approx(v, rel=1e-9), k
    for k, v in head['Lambda']['ln_shares'].items():
        assert rec['headline']['Lambda']['ln_shares'][k] == pytest.approx(v, rel=1e-9), k
    m, se = head['s']
    assert rec['headline']['beta']['delayed_birth_share'] == pytest.approx(
        [float(m), float(se)], rel=1e-9)
    # the headline uses the P9c targets (means), the factors the per-replica targets
    assert rec['headline']['beta']['beta_T'] == cf['targets']['beta_T']
    assert rec['headline']['Lambda']['Lambda_T'] == cf['targets']['Lambda_T_s']
    assert np.ptp(arr['factor_gap']) > 1e-3 and np.ptp(arr['factor_F4']) > 1e-3


def test_native_one_d_and_side_readings(world):
    rec, _, _ = _load(world.out)
    mine = world.sets1d.mine
    assert set(rec['one_d']) == {'casmo-2', 'casmo-4', 'casmo-8'}
    for n, v in rec['one_d'].items():
        for k in ('gamma1_P', 'gamma1_abs40', 'gamma1_psi', 'Y1', 'Lambda1_flat40'):
            assert v[k] == pytest.approx(mine[n][k], rel=1e-12), (n, k)
        assert rec['validity']['V-a1']['per'][n]['rel'] == v['V_a1_rel'] < 1e-10
    side = rec['side_readings']
    xz = my_xz_side([make_xz(i) for i in range(5)])
    for k in ('production_over_slice', 'core_columns', 'reflector_columns',
              'reflector_over_core'):
        assert side[k] == pytest.approx(xz[k], rel=1e-12), k
    rep, _ = _mine_world(world)
    m, se = my_mean_se([p['IV_core'] for p in rep])
    assert side['core_block_IV_per_production_s']['mean'] == pytest.approx(float(m), rel=1e-12)
    assert side['core_block_IV_per_production_s']['se'] == pytest.approx(float(se), rel=1e-9)
    # proxy summary
    pr = rec['proxy']
    v = np.array([[p['proxy_onegen'][y] for y in ('y3', 'y_x', 'y_z')] for p in rep])
    rat = np.stack([v[:, 1]/v[:, 2], v[:, 0]/v[:, 2]], axis=1)
    rm, rse = my_mean_se(rat)
    _close(pr['onegen_ratio']['mean'], rm, 1e-12)
    _close(pr['onegen_ratio']['se'], rse, 1e-8)
    assert pr['log_share_onegen'] == pytest.approx(math.log(rm[0])/math.log(rm[1]), rel=1e-9)


def test_native_validity_values(world):
    rec, _, _ = _load(world.out)
    va = rec['validity']
    assert va['V-a0']['per_replica_labels'] == LABELS
    assert va['V-a0']['export_npz_sha256'] == list(world.w.pins['EXPORT_SHA256'])
    assert va['V-a0']['set_sha256'] == {n: s.sha256 for n, s in world.sets1d.sets.items()}
    assert max(va['V-a2']['beta_rel']) < 1e-14 and max(va['V-a2']['Lambda_rel']) < 1e-14
    for n, v in va['V-a3']['per'].items():
        assert v['rel_max'] == 0.0 and v['set_sha256_equal'] is True, n
    assert set(va['V-a3']['per']) == {'casmo-2', 'casmo-4', 'casmo-8', 'p4b_record_casmo-2'}
    h = rec['headline']['beta']
    assert va['V-a5']['abs_residual'] == pytest.approx(abs(h['gap']/h['product'] - 1), rel=1e-12)
    assert va['V-a5']['abs_residual'] == pytest.approx(DELTA_PASS, rel=1e-6)


def test_haswell_leg_v_a4_against_native(world):
    assert world.code_h == 0
    rec, man, arr = _load(world.out_h)
    _, _, nat = _load(world.out)
    assert rec['leg'] == 'haswell' and rec['valid'] is True
    v4 = rec['validity']['V-a4']
    assert v4['passed'] is True and v4['arrays_rel_max'] == 0.0 and v4['headline_rel_max'] == 0.0
    assert v4['native_manifest_sha256'] == _sha(world.out/'manifest.json')
    assert v4['n_arrays'] == len(nat) and v4['n_headline'] > 40
    assert sorted(arr) == sorted(nat)


def _copy_native(world, tmp_path, name, edit_npz=None, edit_json=None) -> Path:
    d = tmp_path/name
    shutil.copytree(world.out, d)
    if edit_npz is not None:
        with np.load(d/'attribution.npz') as zf:
            a = {k: np.array(zf[k]) for k in zf.files}
        edit_npz(a)
        (d/'attribution.npz').unlink()
        np.savez(d/'attribution.npz', **a)
    if edit_json is not None:
        rec = json.loads((d/'attribution.json').read_text())
        edit_json(rec)
        (d/'attribution.json').write_text(json.dumps(rec))
    man = json.loads((d/'manifest.json').read_text())
    man['artifacts_sha256'] = {f: _sha(d/f) for f in man['artifacts_sha256']}
    (d/'manifest.json').write_text(json.dumps(man))
    return d


@pytest.fixture
def fast_states(monkeypatch, world):
    """Reuse the static states of the module's sets in further runs (same objects, same
    values): the extra worlds then run in about a second."""
    st = world.sets1d.st
    by_sha = {s.sha256: st[n] for n, s in world.sets1d.sets.items()}
    orig = sg.static_state

    def cached(s, m=8, **kw):
        if m == M and not kw and s.sha256 in by_sha:
            return by_sha[s.sha256]
        return orig(s, m, **kw)
    monkeypatch.setattr(sg, 'static_state', cached)


@pytest.mark.parametrize('rel,ok', [(5e-10, True), (2e-9, False)])
@pytest.mark.parametrize('where', ['array', 'headline'])
def test_v_a4_edges_in_an_array_and_a_headline_value(world, tmp_path, monkeypatch, fast_states,
                                                      rel, ok, where):
    if where == 'array':
        def ed(a):
            a['factor_radial'] = a['factor_radial'].copy()
            a['factor_radial'][int(np.argmax(np.abs(a['factor_radial'])))] *= 1 + rel
        nat = _copy_native(world, tmp_path, 'nat', edit_npz=ed)
    else:
        def ej(r):
            r['headline']['Lambda']['F3a'] *= 1 + rel
        nat = _copy_native(world, tmp_path, 'nat', edit_json=ej)
    apply(monkeypatch, world.w)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    out = tmp_path/'h'
    code = run_attr(world.w, out, leg='haswell', native=nat)
    assert code == (0 if ok else 1)
    rec, man, _ = _load(out)
    v4 = rec['validity']['V-a4']
    assert v4['passed'] is ok and rec['valid'] is ok and man['verdict']['exit_code'] == code
    got = v4['arrays_rel_max'] if where == 'array' else v4['headline_rel_max']
    assert got == pytest.approx(rel, rel=1e-3)
    assert v4['arrays_worst' if where == 'array' else 'headline_worst'] == (
        'factor_radial' if where == 'array' else 'Lambda.F3a')
    if not ok:
        assert 'stop' in rec


def _extra_array(a):
    a['extra'] = np.ones(3)


def _extra_headline(r):
    r['headline']['beta']['extra'] = 1.0


def _missing_headline(r):
    r['headline']['Lambda'].pop('F3b')


@pytest.mark.parametrize('edit', ['missing_array', 'extra_array', 'extra_headline',
                                  'missing_headline'])
def test_v_a4_judges_every_array_and_headline_value_of_both_legs(world, tmp_path, monkeypatch,
                                                                  fast_states, edit):
    """An array or a headline value on one leg only fails V-a4 (exit 1)."""
    if edit == 'missing_array':
        nat = _copy_native(world, tmp_path, 'nat', edit_npz=lambda a: a.pop('factor_F4'))
    elif edit == 'extra_array':
        nat = _copy_native(world, tmp_path, 'nat', edit_npz=_extra_array)
    elif edit == 'extra_headline':
        nat = _copy_native(world, tmp_path, 'nat', edit_json=_extra_headline)
    else:
        nat = _copy_native(world, tmp_path, 'nat', edit_json=_missing_headline)
    apply(monkeypatch, world.w)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    assert run_attr(world.w, tmp_path/'h', leg='haswell', native=nat) == 1
    rec, _, _ = _load(tmp_path/'h')
    assert rec['validity']['V-a4']['passed'] is False


def test_haswell_refuses_a_native_that_is_not_a_native_attribution(world, tmp_path, monkeypatch):
    apply(monkeypatch, world.w)
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    assert run_attr(world.w, tmp_path/'a', leg='haswell', native=world.out_h) == 2
    assert not (tmp_path/'a').exists()
    bad = _copy_native(world, tmp_path, 'bad', edit_json=lambda r: r.update(leg='haswell'))
    assert run_attr(world.w, tmp_path/'b', leg='haswell', native=bad) == 2
    tampered = tmp_path/'tampered'
    shutil.copytree(world.out, tampered)
    (tampered/'attribution.json').write_text('{}')
    assert run_attr(world.w, tmp_path/'c', leg='haswell', native=tampered) == 2


def test_v_a3_fails_on_a_reported_set_and_on_the_base(world, tmp_path, monkeypatch, fast_states):
    """V-a3 judges reductions.base and every reported set at 1e-12 (abs-max relative per
    array): 2e-12 on casmo-8's beta_eff fails (exit 1, the record written), 5e-13 passes."""
    for rel, which, ok in ((2e-12, 'casmo-8', False), (5e-13, 'casmo-8', True),
                           (2e-12, 'base', False), (2e-12, 'p4b_record_casmo-2', False)):
        cf = copy.deepcopy(world.w.cf)
        blk = cf['reductions']['base'] if which == 'base' else cf['reported_sets'][which]
        blk['beta_eff_by_family'] = [x*(1 + rel) for x in blk['beta_eff_by_family']]
        p9c = tmp_path/f'p9c_{which}_{rel:g}'
        shutil.copytree(world.w.p9c, p9c)
        f = p9c/'counterfactual'/'native'/'counterfactual.json'
        f.unlink()
        f.write_text(json.dumps(cf))
        apply(monkeypatch, world.w)
        monkeypatch.setattr(T, 'P9C_CF_JSON_SHA256', _sha(f))
        out = tmp_path/f'o_{which}_{rel:g}'
        code = run_attr(world.w, out, p9c=p9c)
        assert code == (0 if ok else 1), (which, rel)
        rec, _, _ = _load(out)
        key = 'casmo-2' if which == 'base' else which
        assert rec['validity']['V-a3']['per'][key]['rel_max'] == pytest.approx(rel, rel=0.01)
        assert rec['validity']['V-a3']['passed'] is ok


def test_v_a3_fails_on_another_set_sha256(world, tmp_path, monkeypatch, fast_states):
    cf = copy.deepcopy(world.w.cf)
    cf['reported_sets']['casmo-4']['set_sha256'] = _hx('another set')
    p9c = tmp_path/'p9c'
    shutil.copytree(world.w.p9c, p9c)
    f = p9c/'counterfactual'/'native'/'counterfactual.json'
    f.unlink()
    f.write_text(json.dumps(cf))
    apply(monkeypatch, world.w)
    monkeypatch.setattr(T, 'P9C_CF_JSON_SHA256', _sha(f))
    assert run_attr(world.w, tmp_path/'o', p9c=p9c) == 1
    rec, _, _ = _load(tmp_path/'o')
    v3 = rec['validity']['V-a3']
    assert v3['per']['casmo-4']['set_sha256_equal'] is False and v3['per']['casmo-4']['rel_max'] == 0
    assert v3['passed'] is False


@pytest.mark.parametrize('chain', ['beta', 'Lambda'])
@pytest.mark.parametrize('rel,ok', [(5e-13, True), (3e-12, False)])
def test_v_a2_judges_both_identities_at_1e_12(world, tmp_path, monkeypatch, fast_states, chain,
                                              rel, ok):
    """V-a2 compares the factor product with its identity, per replica, at 1e-12: a product
    moved by 3e-12 relative in one replica fails (exit 1), 5e-13 passes."""
    orig = T.attribution_factors

    def patched(*a, **k):
        out = orig(*a, **k)
        key = 'product' if chain == 'beta' else 'F_product'
        out[key] = np.array(out[key], dtype=float)
        out[key][3] *= 1 + rel
        return out
    apply(monkeypatch, world.w)
    monkeypatch.setattr(T, 'attribution_factors', patched)
    out = tmp_path/'o'
    assert run_attr(world.w, out) == (0 if ok else 1)
    rec, _, _ = _load(out)
    v2 = rec['validity']['V-a2']
    got = v2['beta_rel' if chain == 'beta' else 'Lambda_rel']
    assert got[3] == pytest.approx(rel, rel=1e-2)
    assert v2['passed'] is ok


def test_v_a1_judged_at_1e_10(world, tmp_path, monkeypatch, fast_states):
    orig = T.surr1d
    for val, ok in ((9.0e-11, True), (1.1e-10, False)):
        def patched(s, st=None, m=M, _v=val):
            out = orig(s, st, m)
            if s.sha256 == world.sets1d.sets['casmo-8'].sha256:
                out['V_a1_rel'] = _v
            return out
        apply(monkeypatch, world.w)
        monkeypatch.setattr(T, 'surr1d', patched)
        out = tmp_path/f'o{val:g}'
        assert run_attr(world.w, out) == (0 if ok else 1)
        rec, _, _ = _load(out)
        assert rec['validity']['V-a1']['per']['casmo-8']['passed'] is ok
        assert rec['validity']['V-a1']['passed'] is ok


def test_v_a5_fails_at_3e_3(world, tmp_path, monkeypatch, fast_states):
    """A world whose delayed birth share puts |gap/product - 1| at 3.0e-3 (between the card's
    1e-3 and 1e-2): exit 1 with the record written and the stop stated."""
    s_r = world.b4/world.psi1*(1 + DELTA_FAIL)*(1 + E_S)
    w = write_world(world.w.root, 'v_a5_fail', world.sets1d.sets, s_r, world.w.bT, world.w.LT)
    apply(monkeypatch, w)
    out = tmp_path/'o'
    assert run_attr(w, out) == 1
    rec, man, _ = _load(out)
    h = rec['headline']['beta']
    assert rec['validity']['V-a5']['passed'] is False and rec['valid'] is False
    assert rec['validity']['V-a5']['abs_residual'] == pytest.approx(DELTA_FAIL, rel=1e-6)
    assert rec['validity']['V-a5']['abs_residual'] == pytest.approx(
        abs(h['gap']/h['product'] - 1), rel=1e-12)
    assert h['residual'] - 1 == pytest.approx(DELTA_FAIL, rel=1e-6)
    assert man['verdict'] == {'passed': False, 'exit_code': 1} and 'stop' in rec
    for k in ('V-a0', 'V-a1', 'V-a2', 'V-a3'):
        assert rec['validity'][k]['passed'] is True, k


# ---- refusals (exit 2, nothing written) -----------------------------------------------------
def _refused(world, tmp_path, monkeypatch, **kw):
    apply(monkeypatch, world.w)
    for k, v in kw.pop('pins', {}).items():
        monkeypatch.setattr(T, k, v)
    out = tmp_path/'refused'
    code = run_attr(world.w, out, **kw)
    assert code == 2
    assert not out.exists()


def test_refusals_of_usage_and_leg(world, tmp_path, monkeypatch):
    apply(monkeypatch, world.w)
    assert run_attr(world.w, tmp_path/'a', leg='haswell') == 2              # no --native
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    assert run_attr(world.w, tmp_path/'b', leg='haswell') == 2
    monkeypatch.delenv('OPENBLAS_CORETYPE')
    assert run_attr(world.w, tmp_path/'c', native=world.out) == 2           # native + --native
    monkeypatch.setenv('OPENBLAS_CORETYPE', 'Haswell')
    assert run_attr(world.w, tmp_path/'d') == 2                             # native leg, forced
    monkeypatch.delenv('OPENBLAS_CORETYPE')
    (tmp_path/'e').mkdir()
    assert run_attr(world.w, tmp_path/'e') == 2                             # not fresh
    assert list((tmp_path/'e').iterdir()) == []
    for p in 'abcd':
        assert not (tmp_path/p).exists()
    assert T.main(['attribution', '--output-dir', str(tmp_path/'f')]) == 2   # --leg required
    assert T.main(['attribution', '--output-dir', str(tmp_path/'g'), '--leg', 'avx']) == 2


@pytest.mark.parametrize('pin', ['P9_MANIFEST_SHA256', 'P9_TFM_MANIFEST_SHA256',
                                 'P9_CASE_YAML_SHA256', 'P9C_MANIFEST_SHA256',
                                 'P9C_CF_JSON_SHA256', 'P4C3_MANIFEST_SHA256',
                                 'P4C3_EXPORT_MANIFEST_SHA256'])
def test_refusal_on_each_record_pin(world, tmp_path, monkeypatch, pin):
    _refused(world, tmp_path, monkeypatch, pins={pin: _hx('wrong')})


def test_refusal_on_the_compare_and_export_and_replica_pins(world, tmp_path, monkeypatch):
    _refused(world, tmp_path, monkeypatch,
             pins={'P9_COMPARE_NPZ_SHA256': {'native': _hx('w'), 'haswell': _hx('w')}})
    ex = list(world.w.pins['EXPORT_SHA256'])
    ex[3] = _hx('w')
    _refused(world, tmp_path, monkeypatch, pins={'EXPORT_SHA256': tuple(ex)})
    rp = dict(world.w.pins['P4C3_REPLICA_SHA256'])
    rp[2104] = _hx('w')
    _refused(world, tmp_path, monkeypatch, pins={'P4C3_REPLICA_SHA256': rp})
    sp = dict(world.w.pins['SETS'])
    sp['casmo-8'] = (sp['casmo-8'][0], _hx('w')) + tuple(sp['casmo-8'][2:])
    _refused(world, tmp_path, monkeypatch, pins={'SETS': sp})
    ids = ('seed1', 'seed2', 'seed4', 'seed3', 'seed5')
    _refused(world, tmp_path, monkeypatch, pins={'EXPORT_IDS': ids})
    ks = dict(world.w.pins['EXPORT_KEYS'])
    ks['bt_absorption_mom_mean'] = (7, 2, 256, 256)
    _refused(world, tmp_path, monkeypatch, pins={'EXPORT_KEYS': ks})


def _world_copy(world, dest: Path) -> Path:
    """A hard-linked copy of the passing world's directory (p9, p9c, p4c3, exports; the
    relative export paths of case.yaml still resolve); edit a file only after unlinking it."""
    shutil.copytree(world.w.p9.parent, dest, copy_function=os.link)
    return dest


def _edited_copy(world, tmp_path, rel_dir: str, fname: str, edit) -> Path:
    """The world copied with rel_dir/fname (rel_dir p9, p9c or p4c3) edited as JSON; returns
    the copy's rel_dir. The caller patches that file's pin, so only the content check can
    refuse."""
    d = _world_copy(world, tmp_path/'w')/rel_dir
    f = d/fname
    obj = json.loads(f.read_text())
    edit(obj)
    f.unlink()
    f.write_text(json.dumps(obj))
    return d


def test_refusal_on_record_contents(world, tmp_path, monkeypatch):
    # a P9c targets.per_replica that differs from the P9 tfm_layers
    def e1(cf):
        cf['targets']['per_replica']['Lambda_c_s'][2] *= 1 + 1e-12
    d = _edited_copy(world, tmp_path/'1', 'p9c', 'counterfactual/native/counterfactual.json', e1)
    _refused(world, tmp_path/'1', monkeypatch, p9c=d,
             pins={'P9C_CF_JSON_SHA256': _sha(d/'counterfactual/native/counterfactual.json')})
    # a P9c record that is not valid, or of another leg, or of another P9
    for i, edit in enumerate((lambda cf: cf.update(valid=False),
                              lambda cf: cf.update(leg='haswell'),
                              lambda cf: cf.update(p9_manifest_sha256=_hx('other')))):
        d = _edited_copy(world, tmp_path/f'2{i}', 'p9c',
                         'counterfactual/native/counterfactual.json', edit)
        _refused(world, tmp_path/f'2{i}', monkeypatch, p9c=d,
                 pins={'P9C_CF_JSON_SHA256': _sha(d/'counterfactual/native/counterfactual.json')})
    # a tfm_layers list with a replica twice, or six entries
    def e3(m):
        per = m['operators']['primary']['per_replica']
        per[1] = copy.deepcopy(per[0])
    d = _edited_copy(world, tmp_path/'3', 'p9', 'tfm_layers/manifest.json', e3)
    _refused(world, tmp_path/'3', monkeypatch, p9=d,
             pins={'P9_TFM_MANIFEST_SHA256': _sha(d/'tfm_layers/manifest.json')})
    # the P4c3 export manifest lists another replica sha256
    def e4(m):
        m['files_sha256']['replica_2103.npz'] = _hx('other')
    d = _edited_copy(world, tmp_path/'4', 'p4c3', 'export_record/manifest.json', e4)
    _refused(world, tmp_path/'4', monkeypatch, p4c3=d,
             pins={'P4C3_EXPORT_MANIFEST_SHA256': _sha(d/'export_record/manifest.json')})


def test_refusal_on_an_export_mesh(world, tmp_path, monkeypatch):
    d = _world_copy(world, tmp_path/'w')
    f = d/'exports'/'e2'/'manifest.json'
    m = json.loads(f.read_text())
    m['meshes']['R1']['upper_right'] = [26.0, 26.0, 22.0]
    f.unlink()
    f.write_text(json.dumps(m))
    _refused(world, tmp_path, monkeypatch, p9=d/'p9')


def test_refusal_on_a_changed_export(world, tmp_path, monkeypatch):
    d = _world_copy(world, tmp_path/'w')
    f = d/'exports'/'e5'/'tfm_b_matrices.npz'
    with np.load(f) as zf:
        a = {k: np.array(zf[k]) for k in zf.files}
    a['inverse_velocity_mean'][7] *= 1 + 1e-15
    f.unlink()
    np.savez_compressed(f, **a)
    _refused(world, tmp_path, monkeypatch, p9=d/'p9')


# ---- the parser and the other subcommands -----------------------------------------------------
def test_attribution_help_and_options(capsys):
    assert T.main(['attribution', '--help']) == 0
    out = capsys.readouterr().out
    for opt in ('--output-dir', '--leg', '--p9-record', '--p9c-record', '--p4c3', '--root',
                '--native'):
        assert opt in out, opt
    assert 'V-a0' in out and 'V-a5' in out


def test_other_subparsers_do_not_gain_attribution_options():
    ap = T.parser()
    sub = ap._subparsers._group_actions[0].choices
    assert set(sub) == {'case', 'surrogate', 'compare', 'counterfactual', 'attribution'}
    opts = {n: sorted(o for a in p._actions for o in a.option_strings) for n, p in sub.items()}
    assert opts['case'] == ['--help', '--output-dir', '--r1-config', '--root', '-h']
    assert opts['surrogate'] == ['--help', '--leg', '--output-dir', '--root', '--tfm-run', '-h']
    assert opts['compare'] == ['--case', '--help', '--output-dir', '--r1-r2', '--root',
                               '--surrogate', '--tfm-run', '-h']
    assert opts['counterfactual'] == ['--help', '--leg', '--native', '--output-dir',
                                      '--p9-record', '--root', '-h']


# ======================================================================== the records (opt-in)
SCRATCH_SHA256 = '051ba04c7f306122b09b070306cdd5348a5b9148815c4ee8e3e6598be57454c5'
CARD_TIE = {'beta.radial': 1.057054910701701, 'beta.axial': 1.010834388892232,
            'beta.multigen': 1.0058651426886396, 'beta.product': 1.0747744033702877,
            'Lambda.F1': 0.899335477954442, 'Lambda.F2': 1.001114010890079,
            'Lambda.F3c': 1.0234288383379349, 'Lambda.F3a': 2.487234949845206,
            'Lambda.F3b': 0.9522709270760163, 'Lambda.F4': 1.1081249626597223}
FACT9 = dict(onegen=[1.093464827982133, 1.082760027250804, 1.064114457259472],
             onegen_ratio=[1.0175086802111242, 1.0275650810949835],
             Lpop=[6.343808111411306e-05, 7.463801175846773e-05, 9.86754923057934e-05],
             Lpop_ratio=[0.7564003113443472, 0.6428971937332509])
REC_DIRS = ('wp2_surrogate/2026-11-12/p9', 'wp2_surrogate/2026-11-30/p9c',
            'wp2_surrogate/2026-11-06/p4c3', 'tmp/h-ratio-attr-20261130')


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    if os.environ.get('MSRNOISE_WP2_P9_RUNS'):
        cands = [Path(os.environ['MSRNOISE_WP2_P9_RUNS'])]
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
        cands.append(Path.home()/'git'/'noisedt-sim'/'00runs')
    for c in cands:
        if readable_file(c/REC_DIRS[0]/'manifest.json') and all(
                readable_dir(c/d) for d in REC_DIRS[1:]):
            return c
    return None


def _need_records() -> SimpleNamespace:
    r = _runs_root()
    if r is None:
        msg = ('the P9, P9c and P4c3 records and the scratch tie (' + ', '.join(REC_DIRS)
               + ') absent or unreadable under $MSRNOISE_WP2_P9_RUNS, this tree, the main '
               'checkout of its git common dir, and ~/git/noisedt-sim')
        if RECORD:
            pytest.fail('MSRNOISE_WP2_P9D_RECORD=1 but ' + msg)
        pytest.skip(msg)
    return SimpleNamespace(main=r.parent, runs=r, p9=r/REC_DIRS[0], p9c=r/REC_DIRS[1],
                           p4c3=r/REC_DIRS[2], scratch=r/REC_DIRS[3]/'summary.json')


def test_opted_in_missing_record_fails_not_skips(tmp_path, monkeypatch):
    monkeypatch.setenv('MSRNOISE_WP2_P9_RUNS', str(tmp_path/'nothing'))
    _runs_root.cache_clear()
    try:
        monkeypatch.setattr(sys.modules[__name__], 'RECORD', True)
        with pytest.raises(pytest.fail.Exception):
            _need_records()
        monkeypatch.setattr(sys.modules[__name__], 'RECORD', False)
        with pytest.raises(pytest.skip.Exception):
            _need_records()
    finally:
        _runs_root.cache_clear()


def _child(argv, env_extra, cwd):
    env = _clean_env()
    env.pop('OPENBLAS_CORETYPE', None)
    for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(k, '6')
    env.update(env_extra)
    env['PYTHONPATH'] = str(ROOT/'src') + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.run([sys.executable, str(TOOL)] + argv, capture_output=True, text=True,
                          env=env, cwd=str(cwd), timeout=900)


@pytest.fixture(scope='module')
def rec_native(tmp_path_factory):
    if not RECORD:
        pytest.skip('opt-in: MSRNOISE_WP2_P9D_RECORD=1 (owl)')
    r = _need_records()
    out = tmp_path_factory.mktemp('p9d1')/'native'
    p = _child(['attribution', '--output-dir', str(out), '--leg', 'native', '--root',
                str(r.main)], {}, ROOT)
    return SimpleNamespace(r=r, out=out, proc=p)


@record_only
def test_record_native_validity_v_a0_to_v_a5(rec_native):
    p = rec_native.proc
    assert p.returncode == 0, p.stderr
    rec, man, arr = _load(rec_native.out)
    assert rec['valid'] is True and man['verdict'] == {'passed': True, 'exit_code': 0}
    va = rec['validity']
    for k in ('V-a0', 'V-a1', 'V-a2', 'V-a3', 'V-a5'):
        assert va[k]['passed'] is True, k
    v0 = va['V-a0']
    assert v0['export_npz_sha256'] == list(T.EXPORT_SHA256)
    assert v0['p4c3_replica_sha256'] == {str(k): v for k, v in T.P4C3_REPLICA_SHA256.items()}
    assert v0['p9c_counterfactual_json_sha256'] == T.P9C_CF_JSON_SHA256
    assert v0['set_sha256'] == {n: T.SETS[n][1] for n in T.ATTR_V3_SETS}
    for n in ('casmo-2', 'casmo-4', 'casmo-8'):
        assert va['V-a1']['per'][n]['rel'] <= 1e-10, n
    assert max(va['V-a2']['beta_rel']) <= 1e-12 and max(va['V-a2']['Lambda_rel']) <= 1e-12
    for n, v in va['V-a3']['per'].items():
        assert v['rel_max'] <= 1e-12 and v['set_sha256_equal'], n
    assert va['V-a5']['abs_residual'] <= 1e-3
    assert rec['replicas']['labels'] == LABELS


@record_only
def test_record_own_recomputation(rec_native):
    """This module's D-a1 to D-a6 on the five exports, the z sets of record and the P9c
    record, against the record's per-replica arrays, factors and headline."""
    r = rec_native.r
    rec, _, arr = _load(rec_native.out)
    case = yaml.safe_load((r.p9/'case'/'case.yaml').read_text())
    rep = []
    for e in case['source']['replicas']:
        npz = (r.p9/'case'/e['path']/'tfm_b_matrices.npz').resolve()
        assert _sha(npz) == e['sha256']
        with np.load(npz) as zf:
            rep.append(my_tfm3d({k: np.array(zf[k]) for k in T.EXPORT_KEYS}))
    for k in ('s', 'gamma_P', 'gamma_A', 'Y3', 'Y3_core', 'L3', 't_bf', 'NS_all', 'NS_core',
              'IV_core'):
        _close(arr[k], [p[k] for p in rep], 1e-12, k)
    for q in ('onegen', 'Lpop'):
        v = np.array([[p[f'proxy_{q}'][y] for y in ('y3', 'y_x', 'y_z')] for p in rep])
        _close(arr[f'proxy_{q}'], v, 1e-12, q)
    tman = json.loads((r.p9/'tfm_layers'/'manifest.json').read_text())
    per = {p['replica']: p['parameters']['operator'] for p in
           tman['operators']['primary']['per_replica']}
    bT = np.array([math.fsum(per[lab]['beta_by_family']) for lab in LABELS])
    LT = np.array([per[lab]['Lambda_c_s'] for lab in LABELS])
    one_d = {}
    for n in ('casmo-2', 'casmo-4'):
        s = sg.read(r.main/T.SETS[n][0])
        assert s.sha256 == T.SETS[n][1]
        one_d[n] = my_surr1d(s, sg.static_state(s, M))
        for k in ('gamma1_P', 'gamma1_abs40', 'gamma1_psi', 'Lambda1_flat40'):
            assert rec['one_d'][n][k] == pytest.approx(one_d[n][k], rel=1e-10), (n, k)
    cf = json.loads((r.p9c/T.P9C_CF_JSON).read_text())
    fac = my_factors(rep, one_d, bT, LT, cf['reported_sets']['casmo-4']['beta_eff'],
                     cf['reductions']['base']['Lambda_s'])
    for k, v in fac.items():
        _close(arr[f'factor_{k}'], v, 1e-9, k)
    head = my_headline(rep, one_d, cf)
    for k in ('radial', 'axial', 'multigen', 'product', 'gap'):
        assert rec['headline']['beta'][k] == pytest.approx(head['beta'][k], rel=1e-10), k
    for k in ('F1', 'F2', 'F3c', 'F3a', 'F3b', 'F4', 'product', 'target'):
        assert rec['headline']['Lambda'][k] == pytest.approx(head['Lambda'][k], rel=1e-10), k


def _dig(d: dict, path: str):
    x = d
    for k in path.split('.'):
        x = x[k]
    return x


@record_only
def test_record_scratch_tie(rec_native):
    """The headlines equal the scratch summary.json (sha256 pinned) within 1e-10 relative,
    the card's ten values among them; the proxy means equal fact 9 within 1e-9. A mismatch
    stops for the owner (a definition differs from the one the owner read)."""
    r = rec_native.r
    assert readable_file(r.scratch), r.scratch
    assert _sha(r.scratch) == SCRATCH_SHA256
    scr = json.loads(r.scratch.read_text())
    rec, _, _ = _load(rec_native.out)
    head = rec['headline']
    n = 0
    for mine, theirs in T.SCRATCH_KEYS.items():
        a, b = _dig(head, mine), _dig(scr, theirs)
        if isinstance(b, dict):
            assert set(a) == set(b), mine
            for k in a:
                assert a[k] == pytest.approx(b[k], rel=1e-10), (mine, k)
                n += 1
        elif isinstance(b, list):
            assert a == pytest.approx(b, rel=1e-10), mine
            n += 1
        else:
            assert a == pytest.approx(b, rel=1e-10), mine
            n += 1
    assert n == 36                       # 34 keys, one of them beta's ln-share dict (3)
    # the Lambda chain's ln shares (not among SCRATCH_KEYS): scratch keys F1_adjoint_1d, ...
    lsh = scr['lam_factors']['ln_shares']
    assert len(lsh) == 6
    for k, v in head['Lambda']['ln_shares'].items():
        (name,) = [x for x in lsh if x.split('_')[0] == k]
        assert v == pytest.approx(lsh[name], rel=1e-10), k
    for k, v in CARD_TIE.items():
        assert _dig(head, k) == pytest.approx(v, rel=1e-10), k
    pr = rec['proxy']
    for k, v in FACT9.items():
        assert list(pr[k]['mean']) == pytest.approx(v, rel=1e-9), k


@record_only
def test_record_haswell_leg_v_a4(rec_native, tmp_path):
    r = rec_native.r
    out = tmp_path/'haswell'
    p = _child(['attribution', '--output-dir', str(out), '--leg', 'haswell', '--native',
                str(rec_native.out), '--root', str(r.main)], {'OPENBLAS_CORETYPE': 'Haswell'},
               ROOT)
    assert p.returncode == 0, p.stderr
    rec, _, _ = _load(out)
    for k in ('V-a0', 'V-a1', 'V-a2', 'V-a3', 'V-a4', 'V-a5'):
        assert rec['validity'][k]['passed'] is True, k
    assert rec['validity']['V-a4']['arrays_rel_max'] <= 1e-9


def _json_minus(d, drop):
    d = json.loads(json.dumps(d))
    for path in drop:
        x = d
        for k in path[:-1]:
            x = x[k]
        x.pop(path[-1], None)
    return d


@record_only
def test_record_v_a6_counterfactual_unchanged(tmp_path):
    """V-a6: counterfactual --leg native at this head writes counterfactual.npz and the
    kernel directories bitwise equal to the P9c record's, and counterfactual.json equal
    (manifest provenance aside)."""
    r = _need_records()
    out = tmp_path/'cf'
    p = _child(['counterfactual', '--output-dir', str(out), '--leg', 'native', '--p9-record',
                str(r.p9), '--root', str(r.main)], {}, ROOT)
    assert p.returncode == 0, p.stderr
    old = r.p9c/'counterfactual'/'native'
    assert (out/'counterfactual.npz').read_bytes() == (old/'counterfactual.npz').read_bytes()
    kd = sorted(str(f.relative_to(old/'kernels')) for f in (old/'kernels').rglob('*')
                if f.is_file())
    assert kd and kd == sorted(str(f.relative_to(out/'kernels'))
                               for f in (out/'kernels').rglob('*') if f.is_file())
    for f in kd:
        assert (out/'kernels'/f).read_bytes() == (old/'kernels'/f).read_bytes(), f
    a = json.loads((out/'counterfactual.json').read_text())
    b = json.loads((old/'counterfactual.json').read_text())
    assert _json_minus(a, [('provenance',)]) == _json_minus(b, [('provenance',)])
    ma = json.loads((out/'manifest.json').read_text())
    mb = json.loads((old/'manifest.json').read_text())
    assert _json_minus(ma, [('provenance',)]) == _json_minus(mb, [('provenance',)])


@record_only
def test_record_v_a6_help_of_the_other_subcommands_unchanged(tmp_path, monkeypatch):
    """The --help of case, surrogate, compare and counterfactual equals that of the tool of
    the P9c record (the git blob of its manifest's provenance head, sha256 checked)."""
    r = _need_records()
    prov = json.loads((r.p9c/'counterfactual'/'native'/'manifest.json').read_text())['provenance']
    p = subprocess.run(['git', '-C', str(ROOT), 'show', f'{prov["head"]}:tools/surrogate_tfm.py'],
                       capture_output=True, timeout=60, env=_clean_env())
    assert p.returncode == 0, p.stderr
    assert hashlib.sha256(p.stdout).hexdigest() == prov['tool_sha256']
    base_file = tmp_path/'surrogate_tfm_p9c.py'
    base_file.write_bytes(p.stdout)
    spec = importlib.util.spec_from_file_location('surrogate_tfm_p9c_base', base_file)
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    monkeypatch.setenv('COLUMNS', '100')
    cur = T.parser()._subparsers._group_actions[0].choices
    old = B.parser()._subparsers._group_actions[0].choices
    assert set(old) == {'case', 'surrogate', 'compare', 'counterfactual'}
    for n in old:
        assert cur[n].format_help() == old[n].format_help(), n


# ======================================================================== kill map
# Mutants (tools/surrogate_tfm.py at 33c408b1; MA1-MA13 the card's, MA14-MA30 the
# implementer's, MT1-MT25 this module's; a/b/c are variants) and the default-suite tests
# that kill them (abbreviated; every one also fails at least one other test where listed):
#   MA1  z-fastest index: mesh_index_is_x_fastest, core2_and_ring_of_mesh_a,
#        r1_rings_and_bands_from_the_bin_centres, tfm3d_replica_against_the_definitions
#   MA2  core2 on births: tfm3d_replica_against_the_definitions, native_per_replica_3d_arrays
#   MA3  type 0 among the delayed (a) / family 6 dropped (b): tfm3d_replica_against_the_
#        definitions, tfm3d_replica_born_types_and_families (b), native_run_exit_and_files (b)
#   MA4  ddof 0 (a, c) / sqrt(4) (b): mean_se_is_ddof_1_over_sqrt_n,
#        attribution_headline_is_ratios_of_means (c), native_factors_headline_and_uncertainty
#   MA5  mean beta_T (a) / Lambda_T (b) per replica: native_per_replica_3d_arrays,
#        native_factors_headline_and_uncertainty
#   MA6  IFP Lambda per replica (a) / in the headline (b): the same; attribution_headline_... (b)
#   MA7  CASMO-2 in the beta factors (a), headline (b), constant (c): attribution_factors_per_
#        replica, attribution_headline_is_ratios_of_means, tolerances_and_sets_are_the_cards
#   MA8  window dropped from abs40 (a) / Lambda1_flat40 (b): surr1d_against_the_definitions
#   MA9  NS from moment 0: tfm3d_replica_against_the_definitions
#   MA10 R1 radius from indices (a) / without the -26 offset (b): r1_rings_and_bands_...,
#        tfm3d_replica_r1_signature_is_per_birth_region
#   MA11 y_x over ix: tfm3d_replica_against_the_definitions, native_per_replica_3d_arrays
#   MA12 fission kept in A_nn: surr1d_against_the_definitions, native_run_exit_and_files (V-a1)
#   MA13 mean of per-replica values (a radial, b F2): attribution_headline_is_ratios_of_means
#   MA14 abs40 with sigma_a + Sigma_L: surr1d_against_the_definitions, surr1d_fates_are_per_...
#   MA15 psi by phi0 (a) / not over <q_t> (b): surr1d_against_the_definitions
#   MA16 q_0 full fission (a) / q_del with chi_p (b): surr1d_against_the_definitions, V-a1
#   MA17 z band at the 5.2 cm pitch (a): r1_rings_and_bands_...; (b) upper edges inclusive:
#        EQUIVALENT (no R1 centre within 0.366 cm of a ring edge nor 3 cm of a band edge)
#   MA18 signed max(phi0) (a): surr1d_v_a1_is_abs_max_relative_for_a_negative_state;
#        1e-9 (b) / 1e-11 (c): v_a1_judged_at_1e_10, tolerances_and_sets_are_the_cards
#   MA19 1e-8 (a) / 1e-10 (b) / against itself (c): v_a4_edges_in_an_array_and_a_headline_value,
#        v_a4_judges_every_array_and_headline_value_of_both_legs (c)
#   MA20 P over all moments: tfm3d_replica_against_the_definitions
#   MA21 t_bf from moment 2: tfm3d_replica_against_the_definitions
#   MA22 A^core over the ring: tfm3d_replica_against_the_definitions
#   MA23 y3 unguarded (a) / Lpop unweighted (b): tfm3d_replica_against_the_definitions
#   MA24 Y3_core with A_del: tfm3d_replica_against_the_definitions
#   MA25 XZ z fastest: xz_side_against_the_definitions
#   MA26 product/gap (a) / 1e-2 (b): native_validity_values (a), v_a5_fails_at_3e_3
#   MA27 ln shares over gap_total: attribution_headline_is_ratios_of_means
#   MA28 s = B_0 (a) / 1 - s (b): tfm3d_replica_born_types_and_families (a),
#        attribution_factors_per_replica (b)
#   MA29 pairing by position: native_run_exit_and_files (exit 2: the P9c labels differ)
#   MA30 V-a3 on the Haswell P9c record (a) / base only (b): v_a3_fails_on_a_reported_set_and_
#        on_the_base, native_run_exit_and_files (a)
#   MT1  window '<=' in surr1d (a cell centre on z = 40.0): surr1d_against_the_definitions;
#        MT1b the same in xz_side: EQUIVALENT (XZ centres at |z| = 38, 42)
#   MT2  ring includes core2: core2_and_ring_of_mesh_a
#   MT3  product identity over gamma1_P: attribution_factors_per_replica (V-a2 exit 1)
#   MT4  F1 from Lambda1_flat: attribution_factors_per_replica (V-a2 exit 1)
#   MT5  V-a3 at 1e-11: v_a3_fails_on_a_reported_set_and_on_the_base
#   MT6  gap over beta_eff(C2): attribution_headline_is_ratios_of_means, V-a5
#   MT7  XZ group 0 / MT8 XZ first replica only: xz_side_against_the_definitions
#   MT9  delayed reflector share from the prompt: tfm3d_replica_against_the_definitions
#   MT10 a native-only headline value ignored / MT11 a native-only array ignored:
#        v_a4_judges_every_array_and_headline_value_of_both_legs
#   MT12 P9c Lambda_c_s not compared: refusal_on_record_contents
#   MT13 --native of another leg accepted: haswell_refuses_a_native_that_is_not_a_native_...
#   MT14 exit 0 on a failed item: v_a5_fails_at_3e_3, v_a1_judged_at_1e_10
#   MT15 Lambda1 over the unscaled production: surr1d_against_the_definitions
#   MT16 scatter dropped / MT17 a reflecting face in A_nn: surr1d_against_the_definitions
#   MT18 R1 productivity summed over births: tfm3d_replica_r1_signature_is_per_birth_region
#   MT19 P4c3 export manifest not checked: refusal_on_record_contents
#   MT20 R1 mesh not checked: refusal_on_an_export_mesh
#   MT21 in_core from Y3: attribution_headline_is_ratios_of_means
#   MT22 V-a2 at 1e-11 / MT23, MT25 an identity against itself:
#        v_a2_judges_both_identities_at_1e_12
#   MT24 set sha256 not judged in V-a3: v_a3_fails_on_another_set_sha256
# Verifier r01 (REV-03e47bd-01): V1, <q_t> of gamma1_psi without dx: surr1d_against_the_
#   definitions (the fissile layers now differ in width; equivalent on the record's planes)
# The record tier (opt-in) kills none of these alone; it ties the definitions to the scratch
# summary (D-a6 underspecified in the card: the tie fixes it) and checks V-a6.
