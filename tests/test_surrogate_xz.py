"""TASK-20261015-01 P9d2: ``tools/surrogate_xz.py``, the x-z diffusion surrogate of the
TRIGA core from the P4c3 XZ tallies, the confirming test of the P9d1 attribution, as
fixed by the card's "Addendum 2026-12-01: P9d" (definitions D-x1 to D-x9, validity
V-x0 to V-x9, criteria C-x1 to C-x3, mutants MX1 to MX21) and the owner's acceptance
of OQ-90 to OQ-98 (2026-12-01). V-x2's bin is ix 22, iz 20 (x [-2, 2], z [0, 4] cm),
the orchestrator's reading of 2026-12-01 (the card's "z [-2, 2]" is not a bin of the
4 cm mesh).

Written from the card and the committed tool; the implementer's drivers, evidence and
transcript were not read (only its mutant list, MX1 to MX26). The references are this
module's own:

* the XZ layout r = iz 45 + ix from ``r // 45`` and ``r % 45`` (never a reshape), the
  domain bins and V-x2's bin from mesh edges computed here;
* D-x2 and D-x3 re-derived with ``math.fsum`` per (bin, group): ratio-of-sums
  coefficients, the flux-weighted scatter by its source group, chi_p by its
  denominator with the G0 fallback, the zero-flux window, tau and its delete-one
  jackknife; every level decision is checked to sit at least 1e-5 relative away from
  the 0.05 edge, so the decisions do not hang on the last bits;
* the transverse term assembled densely here (harmonic face D over the centre
  distance, V_i on row i, V_(i+1) on row i + 1), on a graded x mesh with a D per
  (group, column, z cell), and its conservation (sum_i V_i (T phi)_i = 0);
* fv2d as the uniform-medium oracle (also on a graded x mesh), and the 1-D surrogate
  (``static_state``, ``surrogate_tfm.reduction``, ``noise_kernel``) as the
  x-invariant oracle on a three-group set with distinct family spectra, transverse
  leakage and D != 1, as three columns of unequal widths;
* point kinetics written here, (1 + s Lambda)/(s Lambda + sum_i beta_i s/(lambda_i + s));
* f, se and the bands from the card's formulas;
* a synthetic world (five replicas of full 45 x 40 XZ arrays for three structures,
  with noisy-D bins, a corner bin, zero-flux bins, reflector bins without fission;
  three G = 2 'z' sets; P9, P9c and P9d1r stand-ins; a run omega grid shifted from
  P9's so that a positional index picks wrong omegas), with the tool's pins patched
  to it, run once as ``run --smoke``; and crafted chunk records for ``summary``.

Default suite (no ``00runs/`` input): all of the above.

Opt-in record tier (``MSRNOISE_WP2_P9D2_RECORD=1``, owl; an inputs directory not
found FAILS when opted in): the staged inputs ``00runs/wp2_surrogate/2026-12-01/
p9d2-inputs/`` (``$MSRNOISE_WP2_P9D2_INPUTS``, else this tree, the main checkout of
its git common dir, or ``~/git/noisedt-sim``): SHA256SUMS by own hashing; V-x0
(``pins``); V-x1 by own code; this module's D-x2/D-x3 on CASMO-4 against
``pool_bins``; the planner's D-x3 probe (fact 5: 1985 of the 2000 CASMO-4 (bin,
group) values native within |x| < 50, |z| < 40 cm; 1 and 5 zero-flux values for
CASMO-4 and CASMO-8); V-x2; V-x3 against P9c's ``reported_sets.casmo-4`` and P9's
``casmo-4__theta_own``; gamma_T = 1.10943 (fact 8).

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
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from msrnoise import flowing, fv2d, surrogate as sg
from msrnoise.mesh import Mesh1D, slab_1d
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/'tools'/'surrogate_xz.py'
RECORD = os.environ.get('MSRNOISE_WP2_P9D2_RECORD') == '1'
record_only = pytest.mark.skipif(not RECORD, reason='opt-in: MSRNOISE_WP2_P9D2_RECORD=1 (owl)')

_spec = importlib.util.spec_from_file_location('surrogate_xz_under_test', TOOL)
X = importlib.util.module_from_spec(_spec)
sys.modules['surrogate_xz_under_test'] = X
_spec.loader.exec_module(X)
T = X.T

U = 1e-8
NXF, NZF = 45, 40                       # the full XZ mesh (x, z)
SEEDS = (2101, 2102, 2103, 2104, 2105)
STRUCTS = {'CASMO-4': 1.00, 'CASMO-2': 0.97, 'CASMO-8': 1.03}   # nu scale per structure
NAME_OF = {'CASMO-4': 'casmo-4', 'CASMO-2': 'casmo-2', 'CASMO-8': 'casmo-8'}
KEYS = ('flux', 'sigma_t', 'sigma_a', 'nu_sigma_f', 'inverse_velocity', 'D', 'chi_prompt',
        'chi_denominator', 'scatter', 'nu_fission_rate')
EDGE_MARGIN = 1e-5                      # level decisions at least this far (relative) from 0.05


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape, (a.shape, b.shape)
    den = float(np.abs(b).max())
    return float(np.abs(a - b).max())/den if den > 0 else float(np.abs(a - b).max())


def _close(a, b, rtol, what=''):
    r = _rel(a, b)
    assert r <= rtol, (what, r)


def my_pk(beta_f, lam, Lam, omega):
    """(1 + s Lambda)/(s Lambda + sum_i beta_i s/(lambda_i + s)), s = i omega."""
    out = []
    for w in np.asarray(omega, dtype=float):
        s = 1j*w
        d = s*Lam + sum(b*s/(lm + s) for b, lm in zip(beta_f, lam))
        out.append((1.0 + s*Lam)/d)
    return np.array(out)


# ======================================================================== the card's values
def test_constants_are_the_cards():
    assert (X.IX0, X.IX1, X.IZ0, X.IZ1) == (2, 42, 5, 34)
    assert (X.NXD, X.NZD) == (41, 30) and (X.XZ_NX, X.XZ_NZ) == (NXF, NZF)
    assert X.WIDTH_CM == 164.0 and X.HEIGHT_CM == 120.0 and X.PITCH_CM == 4.0
    assert X.XZ_LOWER == (-90.0, -80.0) and X.Z_PER_ROW == 2
    assert tuple(X.HALF_WIDTHS) == (1, 2, 4, 8) and X.TAU_JK_REL_MAX == 0.05
    assert tuple(X.M_LIST) == (1, 2, 4) and (X.M_JUDGED, X.M_JK, X.M_KERNEL) == (4, 2, 2)
    assert X.M_ORACLE_1D == 8 and X.U == sg.STAGNANT_U == U
    assert tuple(X.FACES_Z) == ('zero_flux', 'zero_flux')
    assert X.ORACLE_BIN == (22, 20) and X.ORACLE_GRID == (6, 8)
    assert tuple(X.ORACLE_OMEGAS) == (0.0, 10.0)
    assert X.VX1_RTOL == 1e-10 and (X.VX2_BLOCK_RTOL, X.VX2_K_RTOL) == (1e-14, 1e-10)
    assert (X.VX3_K_RTOL, X.VX3_RED_RTOL, X.VX3_THETA_RTOL) == (1e-10, 1e-9, 1e-8)
    assert (X.VX4_N_TOL, X.VX4_FORM_RTOL) == (1e-12, 1e-8)
    assert (X.VX5_ADJ_RTOL, X.VX5_CRIT_MAX) == (1e-10, 1e-9)
    assert (X.VX6_GAMMA_TOL, X.VX6_LAMBDA_TOL) == (5e-3, 0.05)
    assert X.VX7_F_TOL == 0.03 and X.VX8_LN_TOL == 2e-3 and X.VX9_RTOL == 1e-9
    assert tuple(X.CONFIRM) == (0.25, 0.75) and X.REFUTE_MAX == 0.10
    assert X.OVERSHOOT_MIN == 1.0 and X.SE_F_MAX == 0.08
    assert X.CX3_TOL == 1.3e-2 and X.CX3_N == 46 and X.CX3_RANGE == (1e-2, 10**2.5)
    assert X.RECORD_1D_GAMMA == 1.03203 and X.RECORD_1D_LAMBDA_S == 125.382e-6
    assert tuple(X.SET_NAMES) == ('casmo-4', 'casmo-2', 'casmo-8')
    assert X.JUDGED == 'casmo-4' and X.SPECTRUM_CONTROL == 'casmo-2'
    assert X.STRUCTURE == {'casmo-2': 'CASMO-2', 'casmo-4': 'CASMO-4', 'casmo-8': 'CASMO-8'}
    assert X.N_REP == 5 and tuple(X.UNITS) == ('statics', 'kernels')
    # fact 4's replica pins and the P9d1r pins of the execution record (8ae61965)
    assert X.P4C3_REPLICAS == {
        2101: '1c398dd91358e38ca687c0de08d22725003c4a39fa229599f57498b046ea0366',
        2102: '21b87493e45fc71ab9202cc38a26b0b1a9fd0ae7434862759aa1a34de1642504',
        2103: 'e4d1f2f14eb32f253be31a3d6e313c05e3c03b419f890c0f276918191d9a3399',
        2104: '9a7a9fe5c576fc000aba8f17390ad4770a30df1e74a951e5d20030b265be2808',
        2105: 'f5d285c2212abb39c5e6aeb6a15131f3b95be95bbf19c3a5f262841573388896'}
    assert X.P9D1R_ATTR_NPZ_SHA256.startswith('8ae61965')
    assert X.P9C_CF_SHA256 == '9b51a26519b1b5b0a07e5dd6d32b43434bed9f6fc8e9e37b49be53a0f8e2bac4'


def test_domain_and_oracle_bin_from_the_mesh_edges():
    xe = -90.0 + 4.0*np.arange(NXF + 1)
    ze = -80.0 + 4.0*np.arange(NZF + 1)
    assert (xe[X.IX0], xe[X.IX1 + 1]) == (-82.0, 82.0)
    assert (ze[X.IZ0], ze[X.IZ1 + 1]) == (-60.0, 60.0)
    ix, iz = X.ORACLE_BIN
    assert (xe[ix], xe[ix + 1]) == (-2.0, 2.0) and (ze[iz], ze[iz + 1]) == (0.0, 4.0)


# ======================================================================== layout (D-x1, V-x1)
def test_xz_grid_is_x_fastest():
    r = np.arange(NXF*NZF)
    a = np.stack([r*1.0, -r*1.0], axis=1)                         # (1800, 2)
    g = X.xz_grid(a)
    assert g.shape == (NZF, NXF, 2)
    iz, ix = r//NXF, r % NXF
    assert np.array_equal(g[iz, ix, 0], r*1.0) and np.array_equal(g[iz, ix, 1], -r*1.0)
    s = np.arange(NXF*NZF*4, dtype=float).reshape(NXF*NZF, 2, 2)
    gs = X.xz_grid(s)
    assert np.array_equal(gs[iz, ix], s[r])
    with pytest.raises(X.Refusal):
        X.xz_grid(np.zeros((NXF*NZF - 1, 2)))


def test_domain_slices_rows_5_to_34_and_columns_2_to_42():
    rng = np.random.default_rng(3)
    Xd = {k: rng.random((2, NZF, NXF, 2)) for k in KEYS}
    d = X.domain(Xd)
    for k in KEYS:
        assert d[k].shape == (2, 30, 41, 2)
        for i, j in ((0, 0), (29, 40), (15, 20), (3, 37)):
            assert np.array_equal(d[k][:, i, j], Xd[k][:, i + 5, j + 2])


def _vx1_world(rng, G=2):
    flux = rng.random((5, NZF, NXF, G)) + 0.5
    rate = rng.random((5, NZF, NXF, G)) + 0.1
    split = 0.3 + 0.4*np.arange(NZF)/(NZF - 1)                   # unequal halves per row
    Z = {}
    for k, a in (('Z_flux', flux), ('Z_nu_fission_rate', rate)):
        rows = a.sum(axis=2)                                    # (5, 40, G)
        z = np.empty((5, 2*NZF, G))
        z[:, 0::2] = rows*split[None, :, None]
        z[:, 1::2] = rows*(1.0 - split)[None, :, None]
        Z[k] = z
    return dict(flux=flux, nu_fission_rate=rate, **Z)


def test_v_x1_pairs_slices_2iz_and_2iz_plus_1():
    rng = np.random.default_rng(11)
    W = _vx1_world(rng)
    v = X.v_x1(W)
    assert v.shape == (5, 2, 2) and float(v.max()) <= 1e-14
    # a 1e-9 relative change of one slice of one replica is seen (and only there)
    W2 = copy.deepcopy(W)
    W2['Z_nu_fission_rate'][3, 17, 1] *= 1.0 + 1e-9
    v2 = X.v_x1(W2)
    assert 2e-10 < v2[3, 1, 1] < 2e-9 and float(np.delete(v2.ravel(), 3*4 + 1*2 + 1).max()) <= 1e-14
    assert X.judge_vx1({f'vx1__{n}': v2 for n in X.SET_NAMES})['passed'] is False


def test_judge_vx1_edge_inclusive():
    a = {f'vx1__{n}': np.zeros((5, 2, 2)) for n in X.SET_NAMES}
    a['vx1__casmo-8'][2, 0, 1] = 1e-10
    assert X.judge_vx1(a)['passed'] is True
    a['vx1__casmo-8'][2, 0, 1] = np.nextafter(1e-10, 1.0)
    assert X.judge_vx1(a)['passed'] is False


# ======================================================================== synthetic XZ world
NOISY_SINGLE = ((20, 25), (14, 18), (26, 21))
NOISY_BLOCK = [(iz, ix) for iz in (24, 25, 26) for ix in (33, 34, 35)]
CORNER = (5, 2)
MODERATE = ((16, 22), (22, 17), (18, 27), (13, 24), (27, 19), (21, 23))
ZERO_G1 = (8, 30)
ZERO_EDGE = ((5, 42, 1), (20, 2, 0))          # (iz, ix, g): domain row 0 and column 0
# D-x3's wide windows: a common lognormal factor per replica over a 5 x 5 and a 7 x 7 block,
# so that their centres need half-widths 4 and 8
BLOCK5 = [(iz, ix) for iz in range(7, 12) for ix in range(10, 15)]
BLOCK7 = [(iz, ix) for iz in range(16, 23) for ix in range(28, 35)]
ZERO_G0_BLOCK = [(iz, ix) for iz in (30, 31, 32) for ix in (6, 7, 8)]


@lru_cache(maxsize=None)
def xz_world():
    """{structure: dict of (5, 40, 45, ...) arrays} plus the Z and G0 data, G = 2."""
    out = {}
    iz, ix = np.meshgrid(np.arange(NZF), np.arange(NXF), indexing='ij')
    core = (iz >= 12) & (iz <= 27) & (ix >= 16) & (ix <= 28)
    zc, xc = -78.0 + 4.0*iz, -88.0 + 4.0*ix
    shape = np.cos(np.pi*xc/200.0)*np.cos(np.pi*zc/180.0)
    G = 2
    for si, (struct, scale) in enumerate(STRUCTS.items()):
        rng = np.random.default_rng(1000 + si)
        c3 = core[..., None]
        D0 = np.where(c3, [1.40, 0.38], [1.20, 0.20])
        sa0 = np.where(c3, [3.0e-3, 6.5e-2], [5.0e-4, 1.5e-2])
        ns0 = np.where(c3, np.array([4.5e-3, 1.15e-1])*scale, 0.0)
        iv0 = np.broadcast_to(np.array([5.0e-8, 3.5e-6]), (NZF, NXF, G)).copy()
        sc0 = np.zeros((NZF, NXF, G, G))                          # [to, from]
        sc0[..., 1, 0] = np.where(core, 1.8e-2, 4.0e-2)
        sc0[..., 0, 1] = 2.0e-5
        sc0[..., 0, 0] = 0.30
        sc0[..., 1, 1] = 1.20
        phi0 = shape[..., None]*np.where(c3, [1.0, 0.45], [1.0, 0.9])
        reps = {k: [] for k in KEYS}
        Zf, Zr, g0c, g0d = [], [], [], []
        split = 0.3 + 0.4*np.arange(NZF)/(NZF - 1)
        for r in range(5):
            n = lambda *s: rng.standard_normal(s)                    # noqa: E731
            phi = phi0*(1.0 + 0.01*n(NZF, NXF, G))
            sa = sa0*(1.0 + 3e-3*n(NZF, NXF, G))
            ns = ns0*(1.0 + 3e-3*n(NZF, NXF, G))
            iv = iv0*(1.0 + 3e-3*n(NZF, NXF, G))
            sc = sc0*(1.0 + 3e-3*n(NZF, NXF, G, G))
            st = sa + sc.sum(axis=2)                                 # sum over 'to'
            D = D0*(1.0 + 0.01*n(NZF, NXF, G))
            for (a, b) in NOISY_SINGLE + tuple(NOISY_BLOCK) + (CORNER,):
                D[a, b] = D0[a, b]*np.exp(0.5*n(G))
            for (a, b) in MODERATE:
                D[a, b] = D0[a, b]*np.exp(0.12*n(G))
            for blk, sig in ((BLOCK5, 0.25), (BLOCK7, 0.25)):
                f = math.exp(sig*float(n(1)[0]))
                for (a, b) in blk:
                    D[a, b] = D[a, b]*f
            # zero pooled flux: (bin, group) and a 3 x 3 block of group 0
            for (a, b, g) in ([ZERO_G1 + (1,)] + [p + (0,) for p in ZERO_G0_BLOCK]
                              + list(ZERO_EDGE)):
                phi[a, b, g] = 0.0
                D[a, b, g] = 0.0
                sa[a, b, g] = st[a, b, g] = ns[a, b, g] = iv[a, b, g] = 0.0
                sc[a, b, :, g] = 0.0
            fis = (ns*phi).sum(axis=-1)
            chi = np.zeros((NZF, NXF, G))
            e = 4e-3*n(NZF, NXF)
            chi[..., 0] = np.where(core, 0.97 + e, 0.0)
            chi[..., 1] = np.where(core, 0.03 - e, 0.0)
            vals = dict(flux=phi, sigma_t=st, sigma_a=sa, nu_sigma_f=ns, inverse_velocity=iv,
                        D=D, chi_prompt=chi, chi_denominator=np.where(core, fis, 0.0),
                        scatter=sc, nu_fission_rate=ns*phi)
            for k in KEYS:
                reps[k].append(vals[k])
            for lst, a in ((Zf, phi), (Zr, ns*phi)):
                rows = a.sum(axis=1)
                z = np.empty((2*NZF, G))
                z[0::2] = rows*split[:, None]
                z[1::2] = rows*(1.0 - split)[:, None]
                lst.append(z)
            eg = 2e-3*float(n(1)[0])
            g0c.append(np.array([0.975 + eg, 0.025 - eg]))
            g0d.append(1.0e+3*(1.0 + 0.01*float(n(1)[0])))
        W = {k: np.array(v) for k, v in reps.items()}
        W.update(Z_flux=np.array(Zf), Z_nu_fission_rate=np.array(Zr), G0_chi=np.array(g0c),
                 G0_den=np.array(g0d))
        out[struct] = W
    return out


def _flat(a):
    """(40, 45, ...) -> (1800, ...) by r = iz 45 + ix, from r // 45 and r % 45."""
    r = np.arange(NXF*NZF)
    return np.ascontiguousarray(np.asarray(a)[r//NXF, r % NXF])


def write_replicas(directory: Path, seeds=SEEDS) -> list:
    W = xz_world()
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for r, seed in enumerate(seeds):
        arr = {}
        for struct, Ws in W.items():
            for k in KEYS:
                arr[f'XZ__{struct}__{k}'] = _flat(Ws[k][r])
                arr[f'XZ__{struct}__{k}_std'] = np.zeros_like(_flat(Ws[k][r]))
            arr[f'Z__{struct}__flux'] = Ws['Z_flux'][r]
            arr[f'Z__{struct}__nu_fission_rate'] = Ws['Z_nu_fission_rate'][r]
            arr[f'G0__{struct}__chi_prompt'] = Ws['G0_chi'][r]
            arr[f'G0__{struct}__chi_prompt_denominator'] = np.array([Ws['G0_den'][r]])
        p = directory/f'replica_{seed}.npz'
        np.savez(p, **arr)
        paths.append(p)
    return paths


@pytest.fixture(scope='module')
def replica_paths(tmp_path_factory):
    return write_replicas(tmp_path_factory.mktemp('xz_replicas'))


# ---- this module's D-x2 / D-x3 ------------------------------------------------------------
def _dom(W):
    return {k: np.asarray(W[k])[:, 5:35, 2:43] for k in KEYS}


def my_tau(S, Tt):
    """tau = sum S / sum T over the replicas, its delete-one jackknife relative se."""
    n = len(S)
    sS, sT = math.fsum(S), math.fsum(Tt)
    if sT == 0.0:
        return math.nan, math.nan
    tau = sS/sT
    jk = []
    for k in range(n):
        den = sT - Tt[k]
        jk.append((sS - S[k])/den if den != 0 else math.nan)
    if not all(math.isfinite(x) for x in jk):
        return tau, math.nan
    m = math.fsum(jk)/n
    se = math.sqrt((n - 1)/n*math.fsum((x - m)**2 for x in jk))
    return tau, se/abs(tau)


def _win(i, j, h, nz, nx):
    return slice(max(0, i - h), min(nz, i + h + 1)), slice(max(0, j - h), min(nx, j + h + 1))


def my_pool_bins(W, keep=range(5), tau_levels=None, zero_levels=None):
    """D-x2 and D-x3 per (bin, group), by this module's loops."""
    d = _dom(W)
    keep = list(keep)
    phi = d['flux'][keep]                                            # (r, nz, nx, G)
    _, nz, nx, G = phi.shape
    coef = {k: np.zeros((nz, nx, G)) for k in ('sigma_t', 'sigma_a', 'nu_sigma_f',
                                                'inverse_velocity')}
    sc = np.zeros((nz, nx, G, G))
    zl = np.zeros((nz, nx, G), dtype=int)
    for i in range(nz):
        for j in range(nx):
            for g in range(G):
                fixed = 0 if zero_levels is None else int(zero_levels[i, j, g])
                levs = [fixed] if fixed else [0, 1, 2, 3, 4]
                for lev in levs:
                    h = 0 if lev == 0 else (1, 2, 4, 8)[lev - 1]
                    wz, wx = _win(i, j, h, nz, nx)
                    p = phi[:, wz, wx, g].ravel()
                    P = math.fsum(p)
                    if P > 0:
                        for k in coef:
                            coef[k][i, j, g] = math.fsum(
                                (d[k][keep][:, wz, wx, g]*phi[:, wz, wx, g]).ravel())/P
                        for to in range(G):
                            sc[i, j, to, g] = math.fsum(
                                (d['scatter'][keep][:, wz, wx, to, g]*phi[:, wz, wx, g]).ravel())/P
                        zl[i, j, g] = lev
                        break
                else:
                    raise AssertionError('no window with flux')
    den = d['chi_denominator'][keep]                                 # (r, nz, nx)
    g0 = sum(W['G0_chi'][r]*W['G0_den'][r] for r in keep)/math.fsum(W['G0_den'][r] for r in keep)
    chi = np.zeros((nz, nx, G))
    nofis = np.zeros((nz, nx), bool)
    for i in range(nz):
        for j in range(nx):
            cd = math.fsum(den[:, i, j])
            if cd > 0:
                for g in range(G):
                    chi[i, j, g] = math.fsum(d['chi_prompt'][keep][:, i, j, g]*den[:, i, j])/cd
            else:
                chi[i, j] = g0
                nofis[i, j] = True
    with np.errstate(divide='ignore', invalid='ignore'):
        Sr = np.where(phi > 0, phi/(3.0*d['D'][keep]), 0.0)
    Tr = d['sigma_t'][keep]*phi
    tau = np.zeros((nz, nx, G))
    rel = np.full((nz, nx, G), np.nan)
    tl = np.zeros((nz, nx, G), dtype=int)
    margins = []
    for i in range(nz):
        for j in range(nx):
            for g in range(G):
                if tau_levels is not None:
                    lev = int(tau_levels[i, j, g])
                    h = 0 if lev == 0 else (1, 2, 4, 8)[lev - 1]
                    wz, wx = _win(i, j, h, nz, nx)
                    tau[i, j, g] = (math.fsum(Sr[:, wz, wx, g].ravel())
                                    / math.fsum(Tr[:, wz, wx, g].ravel()))
                    tl[i, j, g] = lev
                    continue
                for lev, h in enumerate((0, 1, 2, 4, 8)):
                    wz, wx = _win(i, j, h, nz, nx)
                    S = [math.fsum(Sr[r, wz, wx, g].ravel()) for r in range(len(keep))]
                    Tt = [math.fsum(Tr[r, wz, wx, g].ravel()) for r in range(len(keep))]
                    t, rr = my_tau(S, Tt)
                    if math.isfinite(rr):
                        margins.append(abs(rr/0.05 - 1.0))
                    if math.isfinite(t) and t > 0 and math.isfinite(rr) and rr <= 0.05:
                        tau[i, j, g], rel[i, j, g], tl[i, j, g] = t, rr, lev
                        break
                else:
                    raise AssertionError('no D-x3 level')
    D = 1.0/(3.0*coef['sigma_t']*tau)
    return dict(D=D, v=1.0/coef['inverse_velocity'], scatter=sc, chi_prompt=chi,
                flux=phi.sum(axis=0), tau=tau, tau_rel_se=rel, tau_level=tl, zero_level=zl,
                no_fission=nofis, g0_chi=g0, min_margin=min(margins, default=math.inf), **coef)


def my_pool_rows(W, keep=range(5)):
    d = _dom(W)
    keep = list(keep)
    phi = d['flux'][keep]
    _, nz, nx, G = phi.shape
    out = {k: np.zeros((nz, 1, G)) for k in ('D', 'sigma_a', 'nu_sigma_f', 'inverse_velocity',
                                              'sigma_t', 'flux')}
    sc = np.zeros((nz, 1, G, G))
    chi = np.zeros((nz, 1, G))
    g0 = sum(W['G0_chi'][r]*W['G0_den'][r] for r in keep)/math.fsum(W['G0_den'][r] for r in keep)
    for i in range(nz):
        for g in range(G):
            p = phi[:, i, :, g].ravel()
            P = math.fsum(p)
            out['flux'][i, 0, g] = P
            for k in ('sigma_a', 'nu_sigma_f', 'inverse_velocity', 'sigma_t'):
                out[k][i, 0, g] = math.fsum((d[k][keep][:, i, :, g]*phi[:, i, :, g]).ravel())/P
            for to in range(G):
                sc[i, 0, to, g] = math.fsum((d['scatter'][keep][:, i, :, to, g]
                                             * phi[:, i, :, g]).ravel())/P
            str_ = math.fsum(float(x)/(3.0*float(Dv)) for x, Dv in
                             zip(phi[:, i, :, g].ravel(), d['D'][keep][:, i, :, g].ravel())
                             if x > 0)
            out['D'][i, 0, g] = 1.0/(3.0*str_/P)
        cd = math.fsum(d['chi_denominator'][keep][:, i, :].ravel())
        if cd > 0:
            for g in range(G):
                chi[i, 0, g] = math.fsum((d['chi_prompt'][keep][:, i, :, g]
                                          * d['chi_denominator'][keep][:, i, :]).ravel())/cd
        else:
            chi[i, 0] = g0
    out['v'] = 1.0/out['inverse_velocity']
    return dict(out, scatter=sc, chi_prompt=chi)


@lru_cache(maxsize=None)
def tool_bins(struct: str):
    return X.pool_bins(xz_world()[struct], range(5))


@lru_cache(maxsize=None)
def ref_bins(struct: str):
    return my_pool_bins(xz_world()[struct])


# ======================================================================== D-x2, D-x3
def test_load_replicas_reads_the_layout(replica_paths):
    L = X.load_replicas(replica_paths, 'CASMO-4')
    W = xz_world()['CASMO-4']
    for k in KEYS:
        assert np.array_equal(L[k], W[k]), k
    for k in ('Z_flux', 'Z_nu_fission_rate', 'G0_chi', 'G0_den'):
        assert np.array_equal(L[k], W[k]), k
    assert float(X.v_x1(L).max()) <= 1e-14


@pytest.mark.parametrize('struct', list(STRUCTS))
def test_pool_bins_equals_own_d_x2_d_x3(struct):
    got, ref = tool_bins(struct), ref_bins(struct)
    assert ref['min_margin'] >= EDGE_MARGIN          # no decision hangs on the last bits
    for k in ('sigma_t', 'sigma_a', 'nu_sigma_f', 'inverse_velocity', 'v', 'scatter',
              'chi_prompt', 'flux', 'tau', 'D'):
        assert got[k].shape == ref[k].shape, k
        _close(got[k], ref[k], 1e-13, k)
    for k in ('tau_level', 'zero_level', 'no_fission'):
        assert np.array_equal(got[k], ref[k]), k
    _close(got['g0_chi'], ref['g0_chi'], 1e-14)
    ok = np.isfinite(ref['tau_rel_se'])
    assert np.array_equal(np.isfinite(got['tau_rel_se']), ok)
    _close(got['tau_rel_se'][ok], ref['tau_rel_se'][ok], 1e-11, 'tau_rel_se')
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'sigma_t'):
        assert np.all(np.isfinite(got[k])), k


def test_pool_bins_world_exercises_every_rule():
    ref = ref_bins('CASMO-4')
    lv = ref['tau_level']
    assert set(np.unique(lv)) == {0, 1, 2, 3, 4}
    assert np.all(lv[9 - 5, 12 - 2] == 3) and np.all(lv[19 - 5, 31 - 2] == 4)
    # noisy single bins go to a window, the corner bin is clipped at the domain
    for (a, b) in NOISY_SINGLE:
        assert np.all(lv[a - 5, b - 2] >= 1)
    assert np.all(lv[CORNER[0] - 5, CORNER[1] - 2] >= 1)
    zl = ref['zero_level']
    assert zl[ZERO_G1[0] - 5, ZERO_G1[1] - 2, 1] == 1
    assert zl[31 - 5, 7 - 2, 0] == 2 and zl[30 - 5, 6 - 2, 0] == 1
    assert int((zl > 0).sum()) == 12
    for (a, b, g) in ZERO_EDGE:                       # clipped at the low domain edge
        assert zl[a - 5, b - 2, g] == 1
    # reflector bins take the G0 chi_p, and every pooled chi_p of the domain sums to 1
    got = tool_bins('CASMO-4')
    assert got['no_fission'][0, 0] and not got['no_fission'][15, 20]
    assert np.array_equal(got['chi_prompt'][0, 0], got['g0_chi'])
    assert np.abs(got['chi_prompt'].sum(axis=-1) - 1.0).max() <= 1e-14


def test_d_is_through_sigma_tr_not_a_mean_of_d():
    """At a native bin, D = sum phi / (3 sum phi/(3 D)) (ratio of sums); neither the
    flux-weighted D nor the mean of per-replica ratios."""
    W = xz_world()['CASMO-4']
    got = tool_bins('CASMO-4')
    d = _dom(W)
    i, j, g = 15, 20, 0
    assert got['tau_level'][i, j, g] == 0
    phi, D = d['flux'][:, i, j, g], d['D'][:, i, j, g]
    want = math.fsum(phi)/math.fsum(phi/D)
    assert abs(got['D'][i, j, g]/want - 1.0) <= 1e-13
    a = (NOISY_SINGLE[0][0] - 5, NOISY_SINGLE[0][1] - 2)
    phi, D = d['flux'][:, a[0], a[1], g], d['D'][:, a[0], a[1], g]
    fw = math.fsum(phi*D)/math.fsum(phi)
    st = got['sigma_t'][a[0], a[1], g]
    mr = float(np.mean(1.0/(3.0*D)))/st
    assert abs(got['D'][a[0], a[1], g]/fw - 1.0) > 1e-3
    assert abs(1.0/(3.0*st*mr)/got['D'][a[0], a[1], g] - 1.0) > 1e-3


def test_tau_test_jackknife_scale_and_edge(monkeypatch):
    rng = np.random.default_rng(5)
    S = rng.random((5, 3)) + 1.0
    Tt = rng.random((5, 3)) + 2.0
    tau, rel, ok = X.tau_test(S, Tt)
    for g in range(3):
        t, r = my_tau(list(S[:, g]), list(Tt[:, g]))
        assert abs(tau[g]/t - 1.0) <= 1e-15 and abs(rel[g]/r - 1.0) <= 1e-12
    # the 0.05 edge is inclusive: move the bound onto a computed rel
    r0 = float(rel[1])
    monkeypatch.setattr(X, 'TAU_JK_REL_MAX', r0)
    assert bool(X.tau_test(S, Tt)[2][1]) is True
    monkeypatch.setattr(X, 'TAU_JK_REL_MAX', float(np.nextafter(r0, 0.0)))
    assert bool(X.tau_test(S, Tt)[2][1]) is False
    # tau <= 0 or a zero denominator is refused
    _, _, ok2 = X.tau_test(-S, Tt)
    assert not ok2.any()


def test_d_x3_edge_at_exactly_the_bound_in_pool_bins(monkeypatch):
    """A bin whose native jackknife rel se equals the bound is accepted natively."""
    W = xz_world()['CASMO-4']
    ref = ref_bins('CASMO-4')
    d = _dom(W)
    # the native-accepted MODERATE (bin, group) with the largest rel se
    cand = [((a - 5, b - 2), g) for (a, b) in MODERATE for g in range(2)
            if ref['tau_level'][a - 5, b - 2, g] == 0]
    (a, g) = max(cand, key=lambda c: ref['tau_rel_se'][c[0] + (c[1],)])
    phi = d['flux'][:, a[0], a[1], g]
    S = phi/(3.0*d['D'][:, a[0], a[1], g])
    Tt = d['sigma_t'][:, a[0], a[1], g]*phi
    rel = float(X.tau_test(S[:, None], Tt[:, None])[1][0])
    assert 0.02 < rel < 0.05
    monkeypatch.setattr(X, 'TAU_JK_REL_MAX', rel)
    assert X.pool_bins(W, range(5))['tau_level'][a[0], a[1], g] == 0
    monkeypatch.setattr(X, 'TAU_JK_REL_MAX', float(np.nextafter(rel, 0.0)))
    assert X.pool_bins(W, range(5))['tau_level'][a[0], a[1], g] >= 1


def test_levels_are_held_fixed_in_the_jackknife_builds():
    W = xz_world()['CASMO-4']
    full = tool_bins('CASMO-4')
    changed = 0
    for drop in range(5):
        keep = [r for r in range(5) if r != drop]
        free = X.pool_bins(W, keep)
        fixed = X.pool_bins(W, keep, tau_levels=full['tau_level'], zero_levels=full['zero_level'])
        changed += int((free['tau_level'] != full['tau_level']).sum())
        assert np.array_equal(fixed['tau_level'], full['tau_level'])
        assert np.array_equal(fixed['zero_level'], full['zero_level'])
        mine = my_pool_bins(W, keep, tau_levels=full['tau_level'], zero_levels=full['zero_level'])
        _close(fixed['tau'], mine['tau'], 1e-13, 'tau at fixed levels')
        _close(fixed['D'], mine['D'], 1e-13, 'D at fixed levels')
    assert changed >= 1                      # the world makes a re-choice visible
    # an arbitrary level array is used as given
    lv = np.full_like(full['tau_level'], 2)
    got = X.pool_bins(W, range(5), tau_levels=lv, zero_levels=full['zero_level'])
    assert np.array_equal(got['tau_level'], lv)
    mine = my_pool_bins(W, range(5), tau_levels=lv, zero_levels=full['zero_level'])
    _close(got['D'], mine['D'], 1e-13)


def test_fixed_zero_flux_level_without_flux_is_refused():
    """D-x2 levels are held in the jackknife: a zero-flux bin whose level-1 window has flux
    only from one replica is refused in the pool without it, never re-windowed (MV1)."""
    W = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in xz_world()['CASMO-4'].items()}
    a, b, g = ZERO_G1[0], ZERO_G1[1], 1
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            if (da, db) != (0, 0):
                for r in (0, 1, 2, 4):
                    W['flux'][r, a + da, b + db, g] = 0.0
    full = X.pool_bins(W, range(5))
    assert full['zero_level'][a - 5, b - 2, g] == 1
    keep = [0, 1, 2, 4]
    with pytest.raises(X.Refusal, match='D-x2.*fixed level 1'):
        X.pool_bins(W, keep, tau_levels=full['tau_level'], zero_levels=full['zero_level'])
    free = X.pool_bins(W, keep)                        # chosen freely it widens the window
    assert free['zero_level'][a - 5, b - 2, g] == 2


def test_d_x3_window_failure_is_a_refusal():
    W = copy.deepcopy(dict(xz_world()['CASMO-4']))
    W['D'] = W['D'].copy()
    W['D'][1, 10:30, 10:30, 0] *= -1.0                    # tau <= 0 in every window of a block
    W['D'][3, 10:30, 10:30, 0] *= -1.0
    with pytest.raises(X.Refusal, match='D-x3'):
        X.pool_bins(W, range(5))


@pytest.mark.parametrize('struct', list(STRUCTS))
def test_pool_rows_is_the_control_of_d_x6(struct):
    W = xz_world()[struct]
    got, ref = X.pool_rows(W, range(5)), my_pool_rows(W)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux'):
        assert got[k].shape == ref[k].shape, k
        _close(got[k], ref[k], 1e-13, k)
    assert got['D'].shape[1] == 1
    # rows outside the core take the G0 chi_p
    assert got['no_fission'][0, 0] and np.array_equal(got['chi_prompt'][0, 0],
                                                      X._g0_chi(W, range(5)))


# ======================================================================== models (D-x5)
def test_bins_to_cells_mapping():
    rng = np.random.default_rng(9)
    nzB, nxB, G, m = 3, 4, 2, 2
    b = {k: rng.random((nzB, nxB, G)) + 0.1 for k in ('D', 'v', 'sigma_a', 'nu_sigma_f',
                                                      'chi_prompt')}
    b['scatter'] = rng.random((nzB, nxB, G, G))
    c = X.bins_to_cells(b, m)
    for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt'):
        assert c[k].shape == (G, nxB*m, nzB*m)
        for g in range(G):
            for xc in range(nxB*m):
                for zc in range(nzB*m):
                    assert c[k][g, xc, zc] == b[k][zc//m, xc//m, g]
    assert c['scatter'].shape == (G, G, nxB*m, nzB*m)
    for xc in range(nxB*m):
        for zc in range(nzB*m):
            assert np.array_equal(c['scatter'][:, :, xc, zc], b['scatter'][zc//m, xc//m])
    one = {k: v[:, :1] for k, v in b.items()}
    c1 = X.bins_to_cells(one, m)
    assert c1['D'].shape == (G, 1, nzB*m)


def test_xz_model_takes_the_sets_precursors():
    """D-x4: beta (C, G), chi_d and lambda of the z set, never beta_region (MX20)."""
    s = make_zset(2, 'casmo-4')
    assert not np.array_equal(s.beta_region[3], s.beta)
    md = X.xz_model(tool_bins('CASMO-4'), s, 1, 'x')
    assert np.array_equal(md.betas, s.beta) and np.array_equal(md.chi_d, s.chi_delayed)
    assert np.array_equal(md.lam, s.lambda_)
    mc = X.xz_model(X.pool_rows(xz_world()['CASMO-4'], range(5)), s, 1, 'c')
    assert np.array_equal(mc.betas, s.beta) and np.array_equal(mc.lam, s.lambda_)


def test_xz_model_meshes():
    G = 2
    s = make_zset(G, 'mesh')
    b = {k: np.ones((30, 41, G)) for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    b['scatter'] = np.zeros((30, 41, G, G))
    for m in (1, 2, 4):
        md = X.xz_model(b, s, m, 'x')
        assert (md.nx, md.nz) == (41*m, 30*m)
        assert np.allclose(md.xm.cell_widths, 4.0/m, rtol=1e-15) and md.xm.length == 164.0
        assert np.allclose(md.zm.cell_widths, 4.0/m, rtol=1e-15) and md.zm.length == 120.0
        r = {k: v[:, :1] for k, v in b.items()}
        mc = X.xz_model(r, s, m, 'c')
        assert (mc.nx, mc.nz) == (1, 30*m) and mc.xm.length == 164.0


# ---- the transverse term ------------------------------------------------------------------
PREC2 = [{'beta': [2.0e-4, 2.3e-4], 'chi': [0.40, 0.60], 'lambda': 0.0124},
         {'beta': [3.0e-3, 3.4e-3], 'chi': [0.20, 0.80], 'lambda': 0.30}]
MED2 = dict(D=[1.3, 0.42], v=[2.0e+7, 3.0e+5], sigma_a=[2.6e-3, 5.8e-2],
            nu_sigma_f=[4.4e-3, 1.25e-1], u=U, scatter=[[0.0, 2.0e-5], [1.9e-2, 0.0]],
            chi_prompt=[0.97, 0.03])
X_EDGES = (0.0, 1.0, 2.5, 4.5, 7.0, 10.0)


def _graded_mesh(edges=X_EDGES):
    e = np.asarray(edges, dtype=float)
    w = np.diff(e)
    return Mesh1D(e[:-1] + w/2, w, length=float(e[-1]))


def _uniform_cells(med, nx, nz):
    G = len(med['D'])
    cells = {k: np.broadcast_to(np.asarray(med[k], dtype=float)[:, None, None], (G, nx, nz)).copy()
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cells['scatter'] = np.broadcast_to(np.asarray(med['scatter'], dtype=float)[:, :, None, None],
                                       (G, G, nx, nz)).copy()
    return cells


def my_transverse_dense(xm, Dcells, F, nz):
    """-div(D grad) in x per unit volume, as the matrix T added with A = blocks - T."""
    G, nx = Dcells.shape[0], xm.n_cells
    c = np.asarray(xm.cell_centers, dtype=float)
    w = np.asarray(xm.cell_widths, dtype=float)
    N = nx*F*nz
    Tm = np.zeros((N, N))
    for g in range(G):
        for k in range(nz):
            for i in range(nx - 1):
                Da, Db = Dcells[g, i, k], Dcells[g, i + 1, k]
                cond = (2.0*Da*Db/(Da + Db))/(c[i + 1] - c[i])
                ra, rb = (i*F + g)*nz + k, ((i + 1)*F + g)*nz + k
                Tm[ra, ra] -= cond/w[i]
                Tm[ra, rb] += cond/w[i]
                Tm[rb, rb] -= cond/w[i + 1]
                Tm[rb, ra] += cond/w[i + 1]
    return Tm


def _hetero_model(G=2, nz=4):
    rng = np.random.default_rng(21)
    xm = _graded_mesh()
    zm = slab_1d(12.0, nz)
    nx = xm.n_cells
    cells = _uniform_cells(MED2, nx, nz)
    cells['D'] = cells['D']*(0.5 + rng.random((G, nx, nz)))
    cells['sigma_a'] = cells['sigma_a']*(0.8 + 0.4*rng.random((G, nx, nz)))
    cells['nu_sigma_f'] = cells['nu_sigma_f']*(0.5 + rng.random((G, nx, nz)))
    cells['nu_sigma_f'][:, 0] = 0.0                                 # a column without fission
    return X.Model(xm, zm, cells, PREC2, 'hetero')


def test_transverse_against_own_dense_on_a_graded_mesh():
    md = _hetero_model()
    T_ = X.transverse(md).toarray()
    ref = my_transverse_dense(md.xm, md.cells['D'], md.F, md.nz)
    assert np.abs(T_ - ref).max() <= 1e-15*np.abs(ref).max()
    # only flux rows and columns carry it; it conserves: sum_i V_i (T x)_i = 0 per (g, k)
    fl = np.zeros(md.N, bool)
    fl[md.flux_index()] = True
    nzr, nzc = np.nonzero(T_)
    assert fl[nzr].all() and fl[nzc].all()
    x = np.random.default_rng(1).random(md.N)
    Tx = (T_@x).reshape(md.nx, md.F, md.nz)
    w = np.asarray(md.xm.cell_widths)
    bal = np.einsum('i,igk->gk', w, Tx[:, :md.G])
    assert np.abs(bal).max() <= 1e-14*np.abs(Tx).max()*w.sum()


def test_assemble_is_column_blocks_minus_transverse():
    md = _hetero_model()
    ns = md.cells['nu_sigma_f']/1.07
    for om in (0.0, 3.0):
        A = X.assemble(md, ns, om).toarray()
        blocks = [flowing.coupled_block_arrays(
            md.zm, md.cells['D'][:, i], md.cells['v'][:, i], md.cells['sigma_a'][:, i], ns[:, i],
            U, PREC2, om, None, 1.0, md.cells['scatter'][:, :, i], 'zero_flux', 'zero_flux',
            groups=md.G, chi_prompt=md.cells['chi_prompt'][:, i]).toarray()
            for i in range(md.nx)]
        ref = np.zeros_like(A)
        n = md.F*md.nz
        for i, b in enumerate(blocks):
            ref[i*n:(i + 1)*n, i*n:(i + 1)*n] = b
        ref = ref - my_transverse_dense(md.xm, md.cells['D'], md.F, md.nz)
        assert np.abs(A - ref).max() <= 1e-15*np.abs(ref).max()


def test_fission_b_against_own_dense():
    md = _hetero_model()
    B = X.fission_B(md).toarray()
    G, C, F, nz = md.G, md.C, md.F, md.nz
    betas = np.array([p['beta'] for p in PREC2])
    ref = np.zeros_like(B)
    for i in range(md.nx):
        for k in range(nz):
            for g in range(G):
                for h in range(G):
                    ref[(i*F + g)*nz + k, (i*F + h)*nz + k] = -(
                        md.cells['chi_prompt'][g, i, k]*(1.0 - betas[:, h].sum())
                        * md.cells['nu_sigma_f'][h, i, k])
            for j in range(C):
                for h in range(G):
                    ref[(i*F + G + j)*nz + k, (i*F + h)*nz + k] = -betas[j, h]*md.cells[
                        'nu_sigma_f'][h, i, k]
    assert np.abs(B - ref).max() <= 1e-15*np.abs(ref).max()


@pytest.mark.parametrize('edges', [None, X_EDGES], ids=['uniform', 'graded'])
def test_uniform_medium_against_fv2d(edges):
    """V-x2's oracle, also on a graded x mesh: the tool's block equals fv2d's within
    1e-14 of its abs max at omega 0 and 10 rad/s; B = -F; k within 1e-10 of k1."""
    nz = 6
    if edges is None:
        grid = fv2d.grid_xz(24.0, 24.0, 6, nz)
    else:
        grid = fv2d.grid_xz(10.0, 24.0, None, nz, x_edges=list(edges))
    sys2 = fv2d.system_2d(grid, U, 'open', dict(MED2), PREC2,
                          faces_x=('reflecting', 'reflecting'), faces_z=('zero_flux', 'zero_flux'),
                          verified_band_rad_s=(1e-2, 1e3), name='oracle')
    md = X.Model(grid.x_mesh, grid.z_mesh, _uniform_cells(MED2, grid.nx, nz), PREC2, 'tool')
    ns = np.broadcast_to(np.asarray(sys2.critical_nu_sigma_f)[:, None, None],
                         (2, grid.nx, nz)).copy()
    for om in (0.0, 10.0):
        a = X.assemble(md, ns, om).toarray()
        ref = sys2.block(om).toarray()
        assert np.abs(a - ref).max() <= 1e-14*np.abs(ref).max(), om
    assert np.abs((X.fission_B(md) + sys2.fission_block()).toarray()).max() == 0.0
    st = X.lambda_mode_2d(md)
    k1 = float(np.real(sys2.k1))
    assert abs(st['k'] - k1) <= 1e-10*k1


def test_oracle_fv2d_function_on_world_bins():
    s = make_zset(2, 'casmo-4')
    o = X.oracle_fv2d(tool_bins('CASMO-4'), s)
    assert o['block_rel'].shape == (2,) and float(o['block_rel'].max()) <= 1e-14
    assert o['k_rel'] <= 1e-10 and o['B_plus_F_absmax'] == 0.0
    assert o['unknowns'] == 6*8*(2 + 3)
    i, j = 20 - 5, 22 - 2
    assert np.array_equal(o['medium_D'], tool_bins('CASMO-4')['D'][i, j])


# ======================================================================== 'z' sets
def _prov(tag):
    h = lambda t: hashlib.sha256(t.encode()).hexdigest()           # noqa: E731
    return {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': h('exe'), 'libopenmc_sha256': h('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': h('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': h('deck' + tag),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': h('xs'),
            'statepoint_sha256': [h('sp' + tag)], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}


Z_EDGES = np.array([-60.0, -46.0, -40.0, -22.0, -3.0, 14.0, 33.0, 41.0, 60.0])
ZFUEL = np.array([False, False, True, True, True, True, False, False])


@lru_cache(maxsize=None)
def make_zset(G: int, tag: str, scale: float = 1.0) -> sg.SurrogateSet:
    R = Z_EDGES.size - 1
    prof = np.array([0.0, 0.0, 0.8, 1.2, 1.25, 0.9, 0.0, 0.0])
    if G == 2:
        D = np.tile([1.37, 0.41], (R, 1))
        D[~ZFUEL] = [1.12, 0.26]
        v = np.tile([1.7e+7, 2.9e+5], (R, 1))
        sa = np.tile([2.5e-3, 6.1e-2], (R, 1))
        sa[~ZFUEL] = [4.2e-4, 1.8e-2]
        nsg = np.array([3.3e-3, 1.04e-1])
        sc = np.zeros((R, 2, 2))
        sc[:, 1, 0] = np.where(ZFUEL, 1.85e-2, 4.4e-2)
        sc[:, 0, 1] = 2.2e-5
        chi_p = [0.975, 0.025]
        chi_d = [[0.975, 0.025]]*3
        edges = [2.0e+7, 0.625, 1.0e-5]
    else:
        D = np.tile([1.9, 1.05, 0.38], (R, 1))
        D[~ZFUEL] = [1.55, 0.88, 0.24]
        v = np.tile([2.2e+7, 1.1e+6, 2.8e+5], (R, 1))
        sa = np.tile([1.1e-3, 6.0e-3, 6.4e-2], (R, 1))
        sa[~ZFUEL] = [2.0e-4, 1.1e-3, 1.9e-2]
        nsg = np.array([1.6e-3, 6.5e-3, 1.10e-1])
        sc = np.zeros((R, 3, 3))
        sc[:, 1, 0] = np.where(ZFUEL, 4.1e-2, 6.3e-2)
        sc[:, 2, 0] = 3.0e-3
        sc[:, 2, 1] = np.where(ZFUEL, 2.6e-2, 5.1e-2)
        sc[:, 1, 2] = 1.5e-4
        chi_p = [0.76, 0.235, 0.005]
        chi_d = [[0.30, 0.66, 0.04], [0.22, 0.73, 0.05], [0.12, 0.82, 0.06]]
        edges = [2.0e+7, 1.0e+5, 0.625, 1.0e-5]
    D[:, 0] *= np.linspace(0.96, 1.04, R)
    ns = np.outer(prof, nsg)*scale
    beta = np.array([[2.1e-4, 2.4e-4, 2.3e-4][:G], [1.3e-3, 1.2e-3, 1.25e-3][:G],
                     [4.0e-3, 4.6e-3, 4.4e-3][:G]])
    tl = np.tile(np.linspace(3.0e-4, 9.0e-4, G), (R, 1))*np.linspace(0.9, 1.1, R)[:, None]
    arrays = dict(D=D, v=v, sigma_a=sa, sigma_t=sa + sc.sum(axis=1), nu_sigma_f=ns,
                  chi_prompt=np.tile(chi_p, (R, 1)), scatter=sc, flux=np.ones((R, G)),
                  fission_production=ns.sum(axis=1), beta=beta,
                  chi_delayed=np.array(chi_d, dtype=float),
                  lambda_=np.array([0.0133, 0.12, 0.85]),
                  # per-region data that D-x4 must not use (MX20)
                  beta_region=np.broadcast_to(1.7*beta, (R, 3, G)).copy(),
                  lambda_region=np.tile([0.02, 0.2, 1.1], (R, 1)),
                  chi_fallback=~ZFUEL, group_edges_ev=np.array(edges), z_edges_cm=Z_EDGES,
                  transverse_leakage=tl)
    return sg.SurrogateSet(group_structure={2: 'CASMO-2', 3: 'CASMO-4'}[G], layout='z',
                           provenance=_prov(tag), **arrays)


def two_column_model(s, m, widths):
    ca = s.cell_arrays(m, U)
    nc = len(widths)
    cells = {k: np.repeat(np.asarray(ca[k], dtype=float)[:, None, :], nc, axis=1)
             for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    cells['scatter'] = np.repeat(np.asarray(ca['scatter'], dtype=float)[:, :, None, :], nc, axis=2)
    e = np.concatenate([[0.0], np.cumsum(widths)])
    return X.Model(_graded_mesh(e), ca['mesh'], cells, s.precursors(), 'x-invariant')


def theta_1d(s, st1, omegas):
    win = sg.slab_window(s)
    k = sg.noise_kernel(s, st1, [sg.fission_mode(win, 'nu')],
                        [sg.fission_rate_detector(win, 'prod')], omegas, 'forward')
    dx = np.asarray(st1.mesh.cell_widths)
    direct = float((st1.nu_sigma_f_critical()*st1.phi0).sum(axis=0)@dx)
    return (k.K[:, 0, 0] + direct)/float(k.R0[0])


@lru_cache(maxsize=None)
def x_invariant(G=3, m=2):
    s = make_zset(G, f'xinv{G}')
    md = two_column_model(s, m, (2.0, 3.0, 5.0))
    st = X.lambda_mode_2d(md)
    st1 = sg.static_state(s, m)
    return s, md, st, st1


OMEGAS = np.array([1e-2, 1.0, 10**1.5, 1e3])


def test_x_invariant_statics_equal_the_1d_surrogate():
    s, md, st, st1 = x_invariant()
    assert abs(st['k']/st1.k - 1.0) <= 1e-10
    assert abs(st['k_adj']/st['k'] - 1.0) <= 1e-10
    Wtot = float(md.xm.length)
    for i in range(md.nx):
        _close(st['phi0'][:, i]*Wtot, st1.phi0, 1e-9, f'phi0 column {i}')
        _close(st['C0'][:, i]*Wtot, st1.C0, 1e-9, f'C0 column {i}')
        _close(st['psi0'][:, i], st['psi0'][:, 0], 1e-9, 'psi0 x-invariant')
    assert abs(st['production'] - 1.0) <= 1e-13
    assert st['flux_positive'] and st['adjoint_positive']
    assert st['critical_residual'] <= 1e-11


def test_x_invariant_reduction_equals_surrogate_tfm_reduction():
    s, md, st, st1 = x_invariant()
    red = X.reduction_2d(st)
    ref = T.reduction(s, st1, 2)
    assert abs(red['N'] - 1.0) <= 1e-12
    _close(red['beta_eff_by_family'], ref['beta_eff_by_family'], 1e-9, 'beta_eff')
    assert abs(red['Lambda_s']/ref['Lambda_s'] - 1.0) <= 1e-9
    _close(red['beta_pw_by_family'], ref['beta_production_weighted_by_family'], 1e-12)
    _close(red['Lambda_share_by_group'], ref['Lambda_share_by_group'], 1e-9)
    assert abs(red['gamma'] - red['beta_eff']/red['beta_pw']) <= 1e-15
    assert red['form_rel'] <= 1e-8
    # D-x4: the set's beta, chi_d and lambda, not the per-region data
    assert np.array_equal(md.betas, s.beta) and np.array_equal(md.chi_d, s.chi_delayed)
    assert np.array_equal(md.lam, s.lambda_)


def test_x_invariant_kernel_equals_noise_kernel():
    s, md, st, st1 = x_invariant()
    ker = X.kernel_2d(st, OMEGAS)
    ref = theta_1d(s, st1, OMEGAS)
    _close(ker['theta'], ref, 1e-8, 'theta')
    assert abs(ker['R0'] - 1.0) <= 1e-13 and abs(ker['direct']/ker['R0'] - 1.0) <= 1e-13
    assert float(ker['backward_error'].max()) <= 1e-12


def test_oracle_1d_function():
    s = make_zset(3, 'xinv3')
    om = np.concatenate([[0.5], 10.0**np.array([-2.0, 0.0, 2.0])])
    o = X.oracle_1d(s, om, [1, 2, 3])
    st1 = sg.static_state(s, 8)
    ref = T.reduction(s, st1)
    assert o['k_rel'] <= 1e-10 and abs(o['k_ref'] - st1.k) == 0.0
    _close(o['beta_eff_by_family'], ref['beta_eff_by_family'], 1e-9)
    assert abs(o['Lambda_s']/ref['Lambda_s'] - 1.0) <= 1e-9
    _close(o['theta'], theta_1d(s, st1, om[1:]), 1e-8)
    assert np.array_equal(o['omega'], om[1:])


def test_trans_h_equals_trans_t_on_the_real_steady_block():
    """MX9a is equivalent: A0 and B are real (``_real``), so the conjugate transpose
    is the transpose and SuperLU gives the same solve."""
    s, md, st, st1 = x_invariant()
    A0 = X._real(X.assemble(md, np.zeros_like(md.cells['nu_sigma_f']), 0.0), 'A0')
    assert not np.iscomplexobj(A0.data)
    lu = spla.splu(sp.csc_matrix(A0))
    b = np.random.default_rng(4).random(md.N)
    assert np.array_equal(lu.solve(b, trans='T'), lu.solve(b, trans='H'))


def test_heterogeneous_adjoint_is_the_left_eigenvector():
    md = _hetero_model()
    st = X.lambda_mode_2d(md)
    A0 = X.assemble(md, np.zeros_like(md.cells['nu_sigma_f']), 0.0).toarray().real
    B = X.fission_B(md).toarray()
    k = st['k']
    y = md.pack(st['psi0']*md.V[None], st['psi0_C']*md.V[None])
    r = y@(A0 + B/k)
    assert np.abs(r).max() <= 1e-10*np.abs(y@A0).max()
    x0 = md.pack(st['phi0'], st['C0'])
    assert np.abs((A0 + B/k)@x0).max() <= 1e-10*np.abs(A0@x0).max()
    assert abs(float(y@(-(B@x0)/k)) - 1.0) <= 1e-12          # <psi0, F x0> = 1
    assert abs(st['production'] - 1.0) <= 1e-13


# ---- scale invariance (MX11, MX15b) ----------------------------------------------------------
def test_reduction_computes_n():
    s, md, st, st1 = x_invariant()
    base = X.reduction_2d(st)
    sc = dict(st, psi0=3.7*st['psi0'], psi0_C=3.7*st['psi0_C'])
    red = X.reduction_2d(sc)
    assert abs(red['N']/base['N'] - 3.7) <= 1e-14
    for k in ('beta_eff', 'Lambda_s', 'gamma'):
        assert abs(red[k]/base[k] - 1.0) <= 1e-14, k


def test_theta_is_relative_to_the_states_own_r0():
    s, md, st, st1 = x_invariant()
    base = X.kernel_2d(st, OMEGAS)
    c = 0.37
    sc = dict(st, x0=c*st['x0'], phi0=c*st['phi0'], C0=c*st['C0'])
    ker = X.kernel_2d(sc, OMEGAS)
    assert abs(ker['R0']/base['R0'] - c) <= 1e-14 and abs(ker['direct']/base['direct'] - c) <= 1e-14
    _close(ker['K'], c*base['K'], 1e-13)
    _close(ker['theta'], base['theta'], 1e-13)


# ---- the control is the 1-D slab of the same data (D-x6) ------------------------------------
def test_control_model_is_one_column_without_transverse():
    s = make_zset(2, 'casmo-4')
    rows = X.pool_rows(xz_world()['CASMO-4'], range(5))
    md = X.xz_model(rows, s, 2, 'ctrl')
    assert md.nx == 1 and md.xm.length == 164.0 and md.nz == 60
    ns = md.cells['nu_sigma_f']/1.01
    for om in (0.0, 5.0):
        A = X.assemble(md, ns, om).toarray()
        ref = flowing.coupled_block_arrays(
            md.zm, md.cells['D'][:, 0], md.cells['v'][:, 0], md.cells['sigma_a'][:, 0], ns[:, 0],
            U, s.precursors(), om, None, 1.0, md.cells['scatter'][:, :, 0], 'zero_flux',
            'zero_flux', groups=2, chi_prompt=md.cells['chi_prompt'][:, 0]).toarray()
        assert np.array_equal(A, ref)
    st = X.lambda_mode_2d(md)
    st1 = sg.lambda_mode(md.zm, md.cells['D'][:, 0], md.cells['v'][:, 0],
                         md.cells['sigma_a'][:, 0], md.cells['nu_sigma_f'][:, 0], s.precursors(),
                         u=U, scatter=md.cells['scatter'][:, :, 0],
                         chi_prompt=md.cells['chi_prompt'][:, 0], groups=2, left='zero_flux',
                         right='zero_flux', loop_time_s=None)
    assert abs(st['k']/st1.k - 1.0) <= 1e-10


# ======================================================================== f, se, bands (D-x8)
def test_f_formulas_are_logarithmic():
    gT, gc, gx = 1.10943, 1.03203, 1.0650
    want = (math.log(gx) - math.log(gc))/(math.log(gT) - math.log(gc))
    assert abs(X.f_beta(gx, gc, gT) - want) <= 1e-14
    LT, Lc, Lx = 51.711e-6, 125.382e-6, 80.0e-6
    want = (math.log(Lc) - math.log(Lx))/(math.log(Lc) - math.log(LT))
    assert abs(X.f_lambda(Lx, Lc, LT) - want) <= 1e-14
    # far from the linear form
    assert abs(X.f_beta(gx, gc, gT) - (gx - gc)/(gT - gc)) > 1e-3


def test_jackknife_se():
    a = [0.41, 0.47, 0.44, 0.39, 0.45]
    m = math.fsum(a)/5
    want = math.sqrt(4/5*math.fsum((x - m)**2 for x in a))
    assert abs(X.jackknife_se(a)/want - 1.0) <= 1e-14


@pytest.mark.parametrize('f,band', [
    (0.25, 'confirmed'), (0.75, 'confirmed'), (0.5, 'confirmed'),
    (float(np.nextafter(0.25, 0.0)), 'partial'), (float(np.nextafter(0.75, 1.0)), 'partial'),
    (0.10, 'refuted'), (float(np.nextafter(0.10, 1.0)), 'partial'), (0.12, 'partial'),
    (0.0, 'refuted'), (-0.3, 'refuted'), (1.0, 'partial'),
    (float(np.nextafter(1.0, 2.0)), 'overshoot'), (1.7, 'overshoot'),
    (math.nan, 'undefined'), (math.inf, 'undefined')])
def test_band_edges(f, band):
    assert X.band(f) == band


def test_pk_is_production_scaling_over_production():
    beta = np.array([2.1e-4, 1.1e-3, 1.0e-3, 2.6e-3, 8.0e-4, 2.0e-4])
    lam = np.array([0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87])
    w = 10.0**np.linspace(-2, 4, 13)
    got = X.pk_xz(beta, lam, 5.1711e-5, w, 'x')
    _close(got, my_pk(beta, lam, 5.1711e-5, w), 1e-13)


# ---- crafted chunk records -------------------------------------------------------------------
OMEGA_P9 = 10.0**np.linspace(-2.0, 4.0, 61)
OMEGA_SHIFTED = 10.0**np.linspace(-2.5, 4.0, 66)
BETA6 = np.array([2.1e-4, 1.1e-3, 1.0e-3, 2.6e-3, 8.0e-4, 2.0e-4])
LAM6 = np.array([0.0127, 0.0317, 0.115, 0.311, 1.40, 3.87])
S_R = np.array([0.00646372, 0.00646382, 0.00646389, 0.00646367, 0.00646385])
BT_R = np.array([0.00725648, 0.00709708, 0.0072709, 0.00703176, 0.00719936])
LT_R = np.array([51.5872806e-6, 51.7552438e-6, 51.8018353e-6, 51.6186119e-6, 51.7911959e-6])
BETA_T, LAMBDA_T = 0.0071711, 51.711e-6


def _gT():
    return BETA_T/float(np.mean(S_R))


def _fill(keys):
    a = {}
    for k, kind in keys.items():
        a[k] = {'f': np.array(0.0), 'c': np.array(0j), 'i': np.array(0, dtype=np.int64),
                'b': np.array(True)}[kind]
    return a


def _state(a, prefix, n=None):
    shape = () if n is None else (n,)
    a[prefix + 'N'] = np.ones(shape)
    a[prefix + 'form_rel'] = np.zeros(shape)
    a[prefix + 'k_adj_rel'] = np.zeros(shape)
    a[prefix + 'critical_residual'] = np.zeros(shape)
    a[prefix + 'flux_positive'] = np.ones(shape, bool)
    a[prefix + 'adjoint_positive'] = np.ones(shape, bool)


def craft_chunk0(f4=(0.44, 0.50), f2=(0.45, 0.51), f1=(0.46, 0.52), gc=1.0335,
                 Lc=1.03*125.382e-6, jk_spread=0.01, c2=(1.04, 1.04)):
    a = _fill(X.chunk0_keys(False))
    for n in X.SET_NAMES:
        a[f'vx1__{n}'] = np.zeros((5, 2, 2))
    a['vx2__block_rel'] = np.zeros(2)
    a['vx3__N'] = a['vx3__N_ref'] = np.array(1.0)
    a['vx3__beta_eff_by_family'] = a['vx3__beta_eff_by_family_ref'] = BETA6.copy()
    a['vx3__Lambda_s'] = a['vx3__Lambda_ref'] = np.array(1e-4)
    a['vx3__theta'] = a['vx3__theta_ref'] = np.ones(12, complex)
    for p in X._state_prefixes(a):
        _state(a, p, 5 if p.startswith('jk__') else None)
    gT = _gT()
    for m, (fb, fl) in ((1, f1), (2, f2), (4, f4)):
        p = f'static__casmo-4__'
        a[p + f'ctrl__m{m}__gamma'] = np.array(gc)
        a[p + f'xz__m{m}__gamma'] = np.array(gc*(gT/gc)**fb)
        a[p + f'ctrl__m{m}__Lambda_s'] = np.array(Lc)
        a[p + f'xz__m{m}__Lambda_s'] = np.array(Lc*(LAMBDA_T/Lc)**fl)
    for m in X.M_LIST:
        for mdl, g in zip(('xz', 'ctrl'), c2):
            a[f'static__casmo-2__{mdl}__m{m}__gamma'] = np.array(g)
            a[f'static__casmo-8__{mdl}__m{m}__gamma'] = np.array(1.03)
            a[f'static__casmo-2__{mdl}__m{m}__Lambda_s'] = np.array(1.2e-4)
            a[f'static__casmo-8__{mdl}__m{m}__Lambda_s'] = np.array(1.2e-4)
    dev = jk_spread*np.array([-1.0, 0.5, 0.2, -0.4, 0.7])
    a['jk__ctrl__gamma'] = np.full(5, gc)
    a['jk__xz__gamma'] = gc*(gT/gc)**(f2[0] + dev)
    a['jk__ctrl__Lambda_s'] = np.full(5, Lc)
    a['jk__xz__Lambda_s'] = Lc*(LAMBDA_T/Lc)**(f2[1] + dev)
    a['jk__refilled'] = np.zeros(5, dtype=np.int64)
    a.update({'targets__beta_T': np.array(BETA_T), 'targets__beta_T_by_family': BETA6*1.1,
              'targets__lambda_T': LAM6.copy(), 'targets__Lambda_T': np.array(LAMBDA_T),
              'targets__s_r': S_R.copy(), 'targets__beta_T_r': BT_R.copy(),
              'targets__Lambda_T_r': LT_R.copy(), 'targets__gamma_1d_record': np.array(1.03203),
              'targets__Lambda_1d_record': np.array(125.382e-6),
              'targets__beta_eff_1d_record': np.array(0.00667),
              'targets__g_op_attribution': np.array(_gT())})
    a['smoke'] = np.array(False)
    return a


def craft_chunk1(omega=OMEGA_P9):
    a = _fill(X.chunk1_keys(False))
    t_idx = T.locate(omega, [10.0**x for x in T.TABLE_EXPONENTS])
    a['omega'] = omega.copy()
    a['ref'] = (1.0 + 0.2j*np.log10(omega))*np.exp(-omega/1e3)
    a['theta_1d'] = a['ref']*1.07
    a['table_index'] = np.asarray(t_idx, dtype=np.int64)
    for lab, which in (('xz_m2', 'all'), ('xz_m4', 'table'), ('ctrl_m2', 'all')):
        p = f'kernel__{lab}__'
        w = omega if which == 'all' else omega[t_idx]
        bf = BETA6*{'xz_m2': 1.03, 'xz_m4': 1.031, 'ctrl_m2': 1.0}[lab]
        L = {'xz_m2': 8e-5, 'xz_m4': 7.9e-5, 'ctrl_m2': 1.25e-4}[lab]
        a[p + 'omega'] = w.copy()
        a[p + 'theta'] = my_pk(bf, LAM6, L, w)
        a[p + 'K'] = a[p + 'theta'] - 1.0
        a[p + 'R0'] = np.array(1.0)
        a[p + 'direct'] = np.array(1.0)
        a[p + 'backward_error'] = np.zeros(w.size)
        a[p + 'lambda'] = LAM6.copy()
        a[p + 'state__beta_eff_by_family'] = bf
        a[p + 'state__Lambda_s'] = np.array(L)
        _state(a, p + 'state__')
    a['smoke'] = np.array(False)
    return a


def _driver(i, commit='c0ffee', kernel='Haswell'):
    return dict(record='surrogate_xz run driver', card=X.CARD, chunk=f'{i}/2',
                provenance=dict(head=commit, tree_id='tree'), host_label=f'worker {i}',
                blas_kernel=kernel, smoke=False, wall_seconds=1.0, peak_rss_bytes=1)


def write_chunks(d: Path, c0, c1, pins=None, card=None, smoke=False):
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d/'chunk0.npz', **c0)
    np.savez(d/'chunk1.npz', **c1)
    for i in (0, 1):
        X.write_json(d/f'chunk{i}.json', dict(card=card or X.CARD, smoke=smoke,
                                              pins=pins or {'p': 'same'}))
    return d


GW_COMMIT, GW_TREE = '5'*40, 'a'*40
GW_RUN, GW_MAP, GW_INPUTS = 'synthetic-farm', 'b'*64, 'c'*64


def gw_manifest(i, d: Path) -> dict:
    """A gateway chunk manifest of chunk i (the shape of pytest_job's farm-chunk-manifest:
    job id, run, map, commit, tree, inputs digest, kernel, outputs with sha256)."""
    return dict(record='farm-chunk-manifest', format=1, chunk=f'{i}/2', chunk_index=i, chunks=2,
                accepted=True, sha=GW_COMMIT, tree=GW_TREE, worker=f'necluster worker {i}',
                kernel_asked='native', kernel_probed='Haswell', kernel_driver='Haswell',
                env_h8='49819ede', gateway_job_id=f'20261201T170318Z-job{i}', run=GW_RUN,
                map_sha256=GW_MAP, inputs_check=dict(sha256=GW_INPUTS, files=19),
                driver_exit=0, wall_s=1.0,
                driver=dict(record='surrogate_xz run driver', smoke=False, wall_seconds=1.0,
                            provenance=dict(threads=dict(OPENBLAS_CORETYPE=None))),
                outputs=[dict(path=f'chunk{i}.{e}', sha256=_sha(d/f'chunk{i}.{e}'), kind='x')
                         for e in ('json', 'npz')])


def gw_overlap_manifest(ov: Path) -> dict:
    """pytest_job overlap-run's manifest of chunk 0 on owl, Haswell forced."""
    m = gw_manifest(0, ov)
    m.update(gateway_job_id=None, overlap_of='20261201T170318Z-job0', worker='owl',
             kernel_set='Haswell')
    m['driver']['provenance']['threads']['OPENBLAS_CORETYPE'] = 'Haswell'
    return m


def run_summary(tmp_path, c0, c1, *, overlap='same', records=None, extra=(), overlap_json=None,
                ov_mod=None, ov_record=None, ov_dir=None, c0_mod=None):
    runs = write_chunks(tmp_path/'runs', c0, c1)
    recs = records
    if recs in (None, 'driver'):
        kind, recs = recs, []
        for i in (0, 1):
            p = tmp_path/f'record{i}.json'
            m = _driver(i) if kind == 'driver' else gw_manifest(i, runs)
            if i == 0 and c0_mod is not None:
                c0_mod(m)
            p.write_text(json.dumps(m))
            recs.append(p)
    argv = ['summary', '--runs', str(runs), '--chunk-records', *map(str, recs),
            '--output-dir', str(tmp_path/'summary')]
    if overlap is not None:
        if ov_dir == 'runs':
            ov = runs                                     # a self-overlap
        else:
            ov = tmp_path/'overlap'
            ov.mkdir()
            np.savez(ov/'chunk0.npz', **(c0 if overlap == 'same' else overlap))
            if overlap_json is None:
                shutil.copyfile(runs/'chunk0.json', ov/'chunk0.json')
            else:
                (ov/'chunk0.json').write_text(overlap_json((runs/'chunk0.json').read_text()))
        m = gw_overlap_manifest(ov) if ov_record is None else ov_record()
        if ov_mod is not None:
            ov_mod(m)
        p = tmp_path/'overlap-manifest.json'
        p.write_text(json.dumps(m))
        argv += ['--overlap-runs', str(ov), '--overlap-chunk-record', str(p)]
    code = X.main(argv + list(extra))
    out = tmp_path/'summary'
    rec = json.loads((out/'summary.json').read_text()) if (out/'summary.json').is_file() else None
    return code, rec, out


def my_f(c0, m):
    gT = float(c0['targets__beta_T'])/math.fsum(c0['targets__s_r'])*5
    LT = float(c0['targets__Lambda_T'])
    p = f'static__casmo-4__'
    gx, gc = float(c0[p + f'xz__m{m}__gamma']), float(c0[p + f'ctrl__m{m}__gamma'])
    Lx, Lc = float(c0[p + f'xz__m{m}__Lambda_s']), float(c0[p + f'ctrl__m{m}__Lambda_s'])
    return (math.log(gx/gc)/math.log(gT/gc), math.log(Lc/Lx)/math.log(Lc/LT),
            math.log(gT/gc), math.log(Lc/LT), gT)


def test_summary_all_pass_world(tmp_path):
    c0, c1 = craft_chunk0(), craft_chunk1()
    code, rec, out = run_summary(tmp_path, c0, c1)
    assert code == 0 and rec['passed'] is True and rec['of_record'] is True
    assert rec['stop_for_owner'] == []
    J = rec['judged']
    assert all(J[k]['passed'] for k in J), {k: J[k]['passed'] for k in J}
    fb, fl, bb, bl, gT = my_f(c0, 4)
    assert abs(J['C-x1']['f'] - fb) <= 1e-12 and abs(J['C-x2']['f'] - fl) <= 1e-12
    assert J['C-x1']['band'] == J['C-x2']['band'] == 'confirmed'
    # D-x8 uncertainty: jackknife over the m = 2 builds and the target part by the delta method
    gTr = np.log(c0['targets__beta_T_r']/c0['targets__s_r'])
    se_lng = float(np.std(gTr, ddof=1))/math.sqrt(5)
    se_lnL = float(np.std(np.log(c0['targets__Lambda_T_r']), ddof=1))/math.sqrt(5)
    fjk = [math.log(x/c)/math.log(gT/c) for x, c in zip(c0['jk__xz__gamma'], c0['jk__ctrl__gamma'])]
    m = math.fsum(fjk)/5
    se_jk = math.sqrt(4/5*math.fsum((x - m)**2 for x in fjk))
    se_t = abs(fb/bb)*se_lng
    assert abs(J['C-x1']['se_jk']/se_jk - 1.0) <= 1e-10
    assert abs(J['C-x1']['se_target']/se_t - 1.0) <= 1e-10 and se_t > 0.01*se_jk
    assert abs(J['C-x1']['se_f']/math.hypot(se_jk, se_t) - 1.0) <= 1e-10
    assert abs(J['C-x2']['se_target']/(abs(fl/bl)*se_lnL) - 1.0) <= 1e-10
    # the kernel table on the table omegas, by value
    tab = rec['readings']['kernel_table']
    assert [r['log10_omega'] for r in tab] == list(T.TABLE_EXPONENTS)
    for r in tab:
        assert abs(r['omega']/10.0**r['log10_omega'] - 1.0) <= 1e-12
    man = json.loads((out/'manifest.json').read_text())
    assert set(man['artifacts_sha256']) == {'summary.json', 'summary.npz'}
    assert man['verdict'] == {'passed': True, 'exit_code': 0}


def test_summary_f_is_against_the_control_not_the_1d_record(tmp_path):
    c0 = craft_chunk0(gc=1.0335)
    code, rec, _ = run_summary(tmp_path, c0, craft_chunk1(), overlap=None)
    fb, fl, *_ = my_f(c0, 4)
    assert abs(rec['judged']['C-x1']['f'] - fb) <= 1e-12
    g1d = 1.03203
    gT = _gT()
    alt = math.log(float(c0['static__casmo-4__xz__m4__gamma'])/g1d)/math.log(gT/g1d)
    assert abs(alt - fb) > 5e-3
    # gamma_T = beta_T / mean s_r (not a beta_pw)
    assert abs(rec['readings']['f_by_m']['m4']['gamma_T']/gT - 1.0) <= 1e-14


def test_summary_reads_the_overlap_directory(tmp_path):
    """--overlap-runs DIR is one directory: its chunk0.npz and chunk0.json are found
    there (V-x9 evaluated and passed for a bitwise copy)."""
    code, rec, _ = run_summary(tmp_path, craft_chunk0(), craft_chunk1())
    assert rec is not None, 'summary refused the overlap directory'
    v9 = rec['judged']['V-x9']
    assert v9['passed'] is True and v9['chunk0_json_equal'] is True
    assert v9['chunk0_json_bitwise'] is True
    assert v9['n_keys'] == len(my_chunk0_keys(False)) and v9['worst_rel'] == 0.0
    assert v9['overlap_worker'] == 'owl' and v9['overlap_kernel'] == 'Haswell'
    b = v9['overlap_binding']
    assert all(b['checks'].values()) and b['overlap_of'] == '20261201T170318Z-job0'


def _m(**kw):
    def f(m):
        for k, v in kw.items():
            m[k] = v
    return f


def _core(m):
    m['driver']['provenance']['threads']['OPENBLAS_CORETYPE'] = None


def _outs(m):
    m['outputs'][1]['sha256'] = '0'*64


def _no_inputs(m):
    del m['inputs_check']


@pytest.mark.parametrize('mod,word', [
    (_m(chunk_index=1), 'chunk_0'), (_m(accepted=False), 'accepted'),
    (_m(overlap_of='20261201T170318Z-job1'), 'overlap_of_chunk0_job'),
    (_m(run='other-run'), 'run'), (_m(map_sha256='d'*64), 'map_sha256'),
    (_m(sha='6'*40), 'commit'), (_m(tree='e'*40), 'tree'),
    (_m(inputs_check=dict(sha256='f'*64)), 'inputs_sha256'), (_no_inputs, 'inputs_sha256'),
    (_m(kernel_set='SkylakeX'), 'kernel_forced_haswell'),
    (_m(kernel_probed='SkylakeX'), 'kernel_forced_haswell'),
    (_core, 'kernel_forced_haswell'),
    (_m(worker='necluster worker 0'), 'another_worker'), (_outs, 'outputs_sha256'),
    (_m(overlap_of=None), 'overlap-run chunk manifest'),
    (_m(record='surrogate_xz run driver'), 'overlap-run chunk manifest')],
    ids=['chunk', 'accepted', 'overlap_of', 'run', 'map', 'commit', 'tree', 'inputs',
         'inputs-absent', 'kernel_set', 'kernel_probed', 'coretype', 'worker', 'outputs',
         'no-overlap_of', 'record'])
def test_summary_overlap_binding_refusals(tmp_path, capsys, mod, word):
    code, rec, out = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), ov_mod=mod)
    err = capsys.readouterr().err
    assert code == 2 and rec is None and not out.exists()
    assert word in err, err
    if 'overlap-run' not in word:                     # exactly one check fails
        bad = err.split('(')[-1].split(')')[0]
        assert bad == word, err


def test_summary_overlap_needs_an_inputs_digest(tmp_path, capsys):
    """No inputs digest on either side is not a match (None == None)."""
    code, rec, out = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), ov_mod=_no_inputs,
                                 c0_mod=_no_inputs)
    err = capsys.readouterr().err
    assert code == 2 and not out.exists() and '(inputs_sha256)' in err, err


def test_summary_overlap_refuses_a_self_overlap(tmp_path, capsys):
    code, rec, out = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), ov_dir='runs')
    err = capsys.readouterr().err
    assert code == 2 and not out.exists() and '(another_directory)' in err, err


def test_summary_overlap_refuses_a_driver_record(tmp_path, capsys):
    code, rec, out = run_summary(tmp_path, craft_chunk0(), craft_chunk1(),
                                 ov_record=lambda: dict(_driver(0), host_label='owl'))
    err = capsys.readouterr().err
    assert code == 2 and not out.exists() and 'overlap-run chunk manifest' in err, err


def test_summary_overlap_needs_a_gateway_chunk0(tmp_path, capsys):
    """Chunk records that are tool driver records give no job id to bind to."""
    code, rec, out = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), records='driver')
    err = capsys.readouterr().err
    assert code == 2 and not out.exists() and 'not a gateway chunk manifest' in err, err


def test_summary_overlap_bound_inclusive(tmp_path):
    """V-x9's 1e-9 is inclusive: 1e9 + 1 against 1e9 is exactly 1e-9 relative (MV7)."""
    c0 = craft_chunk0()
    c0['static__casmo-8__xz__m2__beta_eff'] = np.array(1e9)
    ov = {k: v.copy() for k, v in c0.items()}
    ov['static__casmo-8__xz__m2__beta_eff'] = np.array(1e9 + 1.0)
    assert 1.0/1e9 == 1e-9
    code, rec, _ = run_summary(tmp_path, c0, craft_chunk1(), overlap=ov)
    v9 = rec['judged']['V-x9']
    assert v9['worst_rel'] == 1e-9 and v9['passed'] is True and code == 0


def test_summary_overlap_json_judged_parsed_not_bytes(tmp_path):
    """V-x9 compares chunk0.json parsed: the gateway's rewrite (indent 2, sorted keys)
    against the tool's indent 1 passes, the bytes differing (reported only)."""
    def regateway(text):
        return json.dumps(json.loads(text), indent=2, sort_keys=True) + '\n'
    code, rec, _ = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), overlap_json=regateway)
    v9 = rec['judged']['V-x9']
    assert v9['chunk0_json_bitwise'] is False and v9['chunk0_json_equal'] is True
    assert v9['passed'] is True and code == 0 and rec['of_record'] is True


def test_summary_overlap_json_differing_value_fails(tmp_path):
    """One parsed value differs (same formatting): V-x9 fails, exit 1."""
    def changed(text):
        d = json.loads(text)
        d['pins']['p'] = 'other'
        return json.dumps(d, indent=1, sort_keys=True) + '\n'
    code, rec, _ = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), overlap_json=changed)
    v9 = rec['judged']['V-x9']
    assert v9['chunk0_json_equal'] is False and v9['chunk0_json_bitwise'] is False
    assert v9['passed'] is False and code == 1
    assert 'V-x9 failed or not evaluated' in rec['stop_for_owner']


def test_summary_without_overlap_is_not_of_record(tmp_path):
    code, rec, out = run_summary(tmp_path, craft_chunk0(), craft_chunk1(), overlap=None)
    assert code == 1 and rec['passed'] is False and rec['of_record'] is False
    assert rec['judged']['V-x9']['evaluated'] is False
    assert 'V-x9 failed or not evaluated' in rec['stop_for_owner']
    assert (out/'manifest.json').is_file()


@pytest.mark.parametrize('rel,ok', [(5e-10, True), (2e-9, False)])
def test_summary_overlap_tolerance(tmp_path, rel, ok):
    c0 = craft_chunk0()
    ov = {k: v.copy() for k, v in c0.items()}
    ov['static__casmo-8__xz__m2__gamma'] = c0['static__casmo-8__xz__m2__gamma']*(1.0 + rel)
    code, rec, _ = run_summary(tmp_path, c0, craft_chunk1(), overlap=ov)
    v9 = rec['judged']['V-x9']
    assert v9['passed'] is ok and code == (0 if ok else 1)
    if not ok:
        assert v9['failing'] == ['static__casmo-8__xz__m2__gamma']


def test_summary_overlap_integer_must_be_equal(tmp_path):
    c0 = craft_chunk0()
    ov = {k: v.copy() for k, v in c0.items()}
    ov['bins__casmo-2__tau_level'] = np.array(1, dtype=np.int64)
    code, rec, _ = run_summary(tmp_path, c0, craft_chunk1(), overlap=ov)
    assert code == 1 and rec['judged']['V-x9']['failing'] == ['bins__casmo-2__tau_level']


@pytest.mark.parametrize('case,stop', [
    (dict(f4=(0.20, 0.50)), 'C-x1 partial'),
    (dict(f4=(0.44, 0.09), f2=(0.45, 0.10), f1=(0.45, 0.1)), 'C-x2 refuted'),
    (dict(f4=(1.05, 0.50), f2=(1.04, 0.51), f1=(1.0, 0.5)), 'C-x1 overshoot'),
    (dict(jk_spread=0.4), 'se_f > 0.08'),
    (dict(f2=(0.40, 0.51)), 'V-x7 failed or not evaluated'),
    (dict(gc=1.0385), 'V-x6 failed or not evaluated'),
    (dict(Lc=1.06*125.382e-6), 'V-x6 failed or not evaluated'),
    (dict(c2=(1.045, 1.04)), 'V-x8 failed or not evaluated')])
def test_summary_stops(tmp_path, case, stop):
    code, rec, _ = run_summary(tmp_path, craft_chunk0(**case), craft_chunk1(), overlap=None)
    assert code == 1 and rec['passed'] is False and stop in rec['stop_for_owner'], \
        rec['stop_for_owner']
    allowed = {stop, 'V-x9 failed or not evaluated', 'V-x7 failed or not evaluated'}
    if 'overshoot' in stop:
        allowed.add('se_f > 0.08')                     # se_target grows with f
    assert set(rec['stop_for_owner']) - allowed == set()


def test_summary_edges_pass(tmp_path):
    """V-x7 at |df| = 0.029, V-x6 at 4.9e-3 and V-x8 at 1.9e-3 pass (inclusive bounds, kept
    off the edge)."""
    gc = 1.03203*(1 + 4.9e-3)
    c0 = craft_chunk0(f4=(0.44, 0.50), f2=(0.469, 0.529), gc=gc,
                      c2=(1.04*math.exp(1.9e-3), 1.04))
    code, rec, _ = run_summary(tmp_path, c0, craft_chunk1(), overlap=None)
    assert rec['stop_for_owner'] == ['V-x9 failed or not evaluated'], rec['stop_for_owner']


def test_summary_v_x8_is_the_casmo2_control(tmp_path):
    c0 = craft_chunk0()
    assert abs(math.log(float(c0['static__casmo-4__xz__m4__gamma'])
                        / float(c0['static__casmo-4__ctrl__m4__gamma']))) > 2e-2
    code, rec, _ = run_summary(tmp_path, c0, craft_chunk1(), overlap=None)
    assert rec['judged']['V-x8']['structure'] == 'casmo-2' and rec['judged']['V-x8']['passed']


def test_summary_c_x3(tmp_path):
    c1 = craft_chunk1()
    w = c1['omega']
    i_in = int(np.argmin(np.abs(w - 10.0**2.5)))              # the range's upper edge
    c1['kernel__xz_m2__theta'] = c1['kernel__xz_m2__theta'].copy()
    c1['kernel__xz_m2__theta'][i_in] *= 1.0 + 1.25e-2
    code, rec, _ = run_summary(tmp_path/'a', craft_chunk0(), c1, overlap=None)
    assert rec['judged']['C-x3']['passed'] and rec['judged']['C-x3']['n_points'] == 46
    c1['kernel__xz_m2__theta'][i_in] *= (1.0 + 1.4e-2)/(1.0 + 1.25e-2)
    code, rec, _ = run_summary(tmp_path/'b', craft_chunk0(), c1, overlap=None)
    assert code == 1 and 'C-x3 failed or not evaluated' in rec['stop_for_owner']
    c1 = craft_chunk1()
    j = int(np.argmin(np.abs(w - 1e3)))                       # outside the range
    c1['kernel__xz_m2__theta'] = c1['kernel__xz_m2__theta'].copy()
    c1['kernel__xz_m2__theta'][j] *= 1.1
    code, rec, _ = run_summary(tmp_path/'c', craft_chunk0(), c1, overlap=None)
    assert rec['judged']['C-x3']['passed']


def test_summary_locates_omegas_by_value(tmp_path):
    c1 = craft_chunk1(OMEGA_SHIFTED)
    code, rec, _ = run_summary(tmp_path, craft_chunk0(), c1, overlap=None)
    assert rec['stop_for_owner'] == ['V-x9 failed or not evaluated'], rec['stop_for_owner']
    tab = rec['readings']['kernel_table']
    for r in tab:
        assert abs(r['omega']/10.0**r['log10_omega'] - 1.0) <= 1e-12
        assert abs(r['r_1d'] - 1.07) <= 1e-12
    assert rec['judged']['C-x3']['n_points'] == 46


def test_summary_gateway_manifests(tmp_path):
    c0, c1 = craft_chunk0(), craft_chunk1()
    runs = write_chunks(tmp_path/'runs', c0, c1)

    def man(i, sha=None, commit='c0ffee'):
        outs = [dict(path=f'chunk{i}.npz', sha256=sha or _sha(runs/f'chunk{i}.npz')),
                dict(path=f'chunk{i}.json', sha256=_sha(runs/f'chunk{i}.json'))]
        p = tmp_path/f'man{i}-{commit}-{bool(sha)}.json'
        p.write_text(json.dumps(dict(record='farm-chunk-manifest', chunk_index=i, chunk=f'{i}/2',
                                     sha=commit, tree='t', worker=f'necluster worker {i}',
                                     kernel_probed='Haswell', env_h8='49819ede', outputs=outs,
                                     driver=dict(smoke=False))))
        return p
    base = ['summary', '--runs', str(runs), '--chunk-records']
    assert X.main(base + [str(man(0)), str(man(1)), '--output-dir', str(tmp_path/'s1')]) == 1
    assert (tmp_path/'s1'/'manifest.json').is_file()
    assert X.main(base + [str(man(0, sha='0'*64)), str(man(1)),
                          '--output-dir', str(tmp_path/'s2')]) == 2
    assert X.main(base + [str(man(0)), str(man(1, commit='beef')),
                          '--output-dir', str(tmp_path/'s3')]) == 2
    assert X.main(base + [str(man(0)), '--output-dir', str(tmp_path/'s4')]) == 2
    assert X.main(base + [str(man(0)), str(man(0)), str(man(1)),
                          '--output-dir', str(tmp_path/'s5')]) == 2
    for d in ('s2', 's3', 's4', 's5'):
        assert not (tmp_path/d).exists()


def test_summary_refusals(tmp_path):
    c0, c1 = craft_chunk0(), craft_chunk1()
    runs = write_chunks(tmp_path/'runs', c0, c1)
    d0, d1 = tmp_path/'d0.json', tmp_path/'d1.json'
    d0.write_text(json.dumps(_driver(0)))
    d1.write_text(json.dumps(_driver(1)))
    dk = tmp_path/'dk.json'
    dk.write_text(json.dumps(_driver(1, kernel='SkylakeX')))
    junk = tmp_path/'junk.json'
    junk.write_text(json.dumps(dict(record='other')))
    base = ['summary', '--runs', str(runs), '--chunk-records']
    cases = {
        'kernel': base + [str(d0), str(dk)],
        'junk': base + [str(d0), str(junk)],
        'overlap-alone': base + [str(d0), str(d1), '--overlap-runs', str(runs)],
    }
    for name, argv in cases.items():
        out = tmp_path/f'out-{name}'
        assert X.main(argv + ['--output-dir', str(out)]) == 2, name
        assert not out.exists(), name
    out = tmp_path/'exists'
    out.mkdir()
    assert X.main(base + [str(d0), str(d1), '--output-dir', str(out)]) == 2
    # a chunk of another card, a smoke mismatch, a missing key: refused
    for name, kw in (('card', dict(card='other card')), ('smoke', dict(smoke=True))):
        r2 = write_chunks(tmp_path/f'runs-{name}', c0, c1, **kw)
        assert X.main(['summary', '--runs', str(r2), '--chunk-records', str(d0), str(d1),
                       '--output-dir', str(tmp_path/f'o-{name}')]) == 2
    c0m = dict(c0)
    del c0m['vx2__medium_D']
    r3 = write_chunks(tmp_path/'runs-key', c0m, c1)
    assert X.main(['summary', '--runs', str(r3), '--chunk-records', str(d0), str(d1),
                   '--output-dir', str(tmp_path/'o-key')]) == 2


# ======================================================================== chunks, keys, spec
def my_chunk0_keys(smoke=False):
    keys = {}
    ms = (1,) if smoke else (1, 2, 4)
    state = dict(X.STATE_FIELDS)
    assert (state['eigenvalues'], state['flux_positive'], state['unknowns'], state['N']) == (
        'c', 'b', 'i', 'f')
    assert set(state) == {'k', 'k_adj', 'k_adj_rel', 'eigenvalues', 'residual_forward',
                          'residual_adjoint', 'critical_residual', 'flux_positive',
                          'adjoint_positive', 'flux_min_over_max', 'adjoint_min_over_max',
                          'production', 'unknowns', 'cells', 'N', 'beta_eff_by_family',
                          'beta_eff', 'beta_eff_chi_by_family', 'form_rel', 'Lambda_s',
                          'Lambda_share_by_group', 'beta_pw_by_family', 'beta_pw', 'gamma'}
    for n in ('casmo-4', 'casmo-2', 'casmo-8'):
        keys[f'vx1__{n}'] = 'f'
        for q in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux',
                  'tau', 'tau_rel_se'):
            keys[f'bins__{n}__{q}'] = 'f'
        keys[f'bins__{n}__tau_level'] = keys[f'bins__{n}__zero_level'] = 'i'
        keys[f'bins__{n}__no_fission'] = 'b'
        for q in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux'):
            keys[f'rows__{n}__{q}'] = 'f'
        for mdl in ('xz', 'ctrl'):
            for m in ms:
                for f, kind in state.items():
                    keys[f'static__{n}__{mdl}__m{m}__{f}'] = kind
    for f in ('block_rel', 'omegas', 'k_tool', 'k_fv2d', 'k_rel', 'B_plus_F_absmax', 'medium_D'):
        keys[f'vx2__{f}'] = 'f'
    keys['vx2__unknowns'] = 'i'
    for f in ('k', 'k_ref', 'k_rel', 'N', 'N_ref', 'beta_eff_by_family', 'beta_eff_by_family_ref',
              'Lambda_s', 'Lambda_ref', 'omega'):
        keys[f'vx3__{f}'] = 'f'
    keys['vx3__theta'] = keys['vx3__theta_ref'] = 'c'
    keys['vx3__table_index'] = 'i'
    for f, kind in state.items():
        keys[f'vx3__state__{f}'] = kind
        keys[f'jk__xz__{f}'] = keys[f'jk__ctrl__{f}'] = kind
    keys['jk__refilled'] = 'i'
    for f in ('beta_T', 'beta_T_by_family', 'lambda_T', 'Lambda_T', 's_r', 'beta_T_r',
              'Lambda_T_r', 'gamma_1d_record', 'Lambda_1d_record', 'beta_eff_1d_record',
              'g_op_attribution'):
        keys[f'targets__{f}'] = 'f'
    keys['smoke'] = 'b'
    return keys


def test_chunk0_keys_are_every_recorded_value():
    assert X.chunk0_keys(False) == my_chunk0_keys(False)
    assert X.chunk0_keys(True) == my_chunk0_keys(True)


def test_tolerance_spec_lists_every_chunk0_key(tmp_path):
    out = tmp_path/'spec'/'overlap-spec.json'
    assert X.main(['tolerance-spec', '--out', str(out)]) == 0
    spec = json.loads(out.read_text())
    want = my_chunk0_keys(False)
    assert set(spec['keys']) == set(want)
    for k, kind in want.items():
        assert spec['keys'][k] == ('equal' if kind in ('i', 'b') else {'rel': 1e-9}), k
    assert spec['default'] == 'equal' and spec['format'] == 1
    assert X.main(['tolerance-spec', '--out', str(out)]) == 2


def test_chunk_parsing():
    assert X.chunk_of('0/2') == (0, 2) and X.chunk_of('1/2') == (1, 2)
    for bad in ('2/2', '0/3', '-1/2', 'x', '1', '0/2/1'):
        with pytest.raises(X.Refusal):
            X.chunk_of(bad)
    assert X.kernel_plan(False) == (('xz_m2', 'xz', 2, 'all'), ('xz_m4', 'xz', 4, 'table'),
                                    ('ctrl_m2', 'ctrl', 2, 'all'))


def test_run_needs_exactly_one_of_host_label_and_chunk(tmp_path):
    assert X.main(['run', '--output-dir', str(tmp_path/'a')]) == 2
    assert X.main(['run', '--output-dir', str(tmp_path/'b'), '--host-label', 'h',
                   '--chunk', '0/2']) == 2
    assert not (tmp_path/'a').exists() and not (tmp_path/'b').exists()


# ======================================================================== the synthetic world run
def world_sets():
    return {n: make_zset(2, n, scale) for n, scale in (('casmo-4', 1.0), ('casmo-2', 0.98),
                                                        ('casmo-8', 1.02))}


def build_world(root: Path, omega=OMEGA_SHIFTED) -> dict:
    """Stand-ins for every V-x0 input under root; returns the pins to patch."""
    reps = write_replicas(root/X.P4C3_EXPORT_DIR)
    shas = {seed: _sha(p) for seed, p in zip(SEEDS, reps)}
    sets = world_sets()
    s4 = sets['casmo-4']
    st1 = sg.static_state(s4, 8)
    th = theta_1d(s4, st1, omega)
    F = omega.size
    ref = np.ones((F, 11, 11), complex)
    ref[:, 10, 10] = (1.0 + 0.1j*np.log10(omega))/(1.0 + omega/50.0)
    th_full = np.ones((F, 11, 11), complex)
    th_full[:, 10, 10] = th
    p = root/X.P9_COMPARE
    p.parent.mkdir(parents=True)
    np.savez(p, omega=omega, tfm_mean_own=ref, **{'casmo-4__theta_own': th_full})
    tk = root/X.P9_TFM_NPZ
    tk.parent.mkdir(parents=True)
    np.savez(tk, omega=omega)
    tm = root/X.P9_TFM_MANIFEST
    tm.write_text(json.dumps({'artifacts_sha256': {'tfm_kernel.npz': _sha(tk)}}))
    cf = dict(leg='native', valid=True, p9_manifest_sha256=T.P9_MANIFEST_SHA256,
              reported_sets={'casmo-4': dict(beta_eff=1.03203*0.0064637,
                                             beta_production_weighted=0.0064637,
                                             Lambda_s=125.382e-6)},
              targets=dict(beta_T=BETA_T, beta_T_by_family=list(BETA6*1.1),
                           lambda_T_per_s=list(LAM6), Lambda_T_s=LAMBDA_T))
    cfp = root/X.P9C_CF
    cfp.parent.mkdir(parents=True)
    cfp.write_text(json.dumps(cf))
    rec = root/X.P9D1R_RECORD
    an = rec/X.P9D1R_ATTR_NPZ
    an.parent.mkdir(parents=True)
    np.savez(an, s=S_R, beta_T=BT_R, Lambda_T=LT_R)
    aj = rec/X.P9D1R_ATTR_JSON
    aj.write_text(json.dumps(dict(leg='native', valid=True,
                                  replicas=dict(beta_T=BT_R.tolist(), Lambda_T_s=LT_R.tolist()),
                                  headline=dict(beta=dict(g_op=_gT())))))
    man = rec/'manifest.json'
    man.write_text(json.dumps({'artifacts_sha256': {X.P9D1R_ATTR_JSON: _sha(aj),
                                                    X.P9D1R_ATTR_NPZ: _sha(an)}}))
    return dict(P4C3_REPLICAS=shas, P9_COMPARE_SHA256=_sha(p), P9_TFM_MANIFEST_SHA256=_sha(tm),
                P9_TFM_NPZ_SHA256=_sha(tk), P9C_CF_SHA256=_sha(cfp),
                P9D1R_MANIFEST_SHA256=_sha(man), P9D1R_ATTR_JSON_SHA256=_sha(aj),
                P9D1R_ATTR_NPZ_SHA256=_sha(an), sets=sets, theta_1d=th, omega=omega)


def _patch(mp, w):
    for k in ('P4C3_REPLICAS', 'P9_COMPARE_SHA256', 'P9_TFM_MANIFEST_SHA256', 'P9_TFM_NPZ_SHA256',
              'P9C_CF_SHA256', 'P9D1R_MANIFEST_SHA256', 'P9D1R_ATTR_JSON_SHA256',
              'P9D1R_ATTR_NPZ_SHA256'):
        mp.setattr(X, k, w[k])
    sets = w['sets']
    mp.setattr(X.T, 'load_set', lambda root, name: sets[name])


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp('world')
    w = build_world(root)
    out = root/'run'
    with pytest.MonkeyPatch.context() as mp:
        _patch(mp, w)
        code = X.main(['run', '--output-dir', str(out), '--host-label', 'synthetic',
                       '--root', str(root), '--smoke'])
    w.update(root=root, out=out, code=code)
    return w


def test_world_run_writes_both_chunks(world):
    assert world['code'] == 0
    out = world['out']
    for f in ('chunk0.npz', 'chunk0.json', 'chunk1.npz', 'chunk1.json', 'driver.json'):
        assert (out/f).is_file(), f
    with np.load(out/'chunk0.npz') as z:
        assert set(z.files) == set(my_chunk0_keys(True))
    drv = json.loads((out/'driver.json').read_text())
    assert drv['exit_code'] == 0 and drv['units'] == ['statics', 'kernels']
    assert drv['validity'] == {'0': dict(vx1=True, vx2=True, vx3=True, vx4=True, vx5=True),
                               '1': dict(vx4=True, vx5=True)}
    j0 = json.loads((out/'chunk0.json').read_text())
    assert j0['smoke'] is True and j0['chunk'] == '0/2'


def _c0(world):
    with np.load(world['out']/'chunk0.npz') as z:
        return {k: np.array(z[k]) for k in z.files}


def _c1(world):
    with np.load(world['out']/'chunk1.npz') as z:
        return {k: np.array(z[k]) for k in z.files}


def test_world_bins_and_rows_are_own_pooling(world):
    c0 = _c0(world)
    for struct in STRUCTS:
        n = NAME_OF[struct]
        ref = ref_bins(struct)
        for q in ('D', 'v', 'sigma_a', 'sigma_t', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux',
                  'tau'):
            _close(c0[f'bins__{n}__{q}'], ref[q], 1e-13, (n, q))
        for q in ('tau_level', 'zero_level', 'no_fission'):
            assert np.array_equal(c0[f'bins__{n}__{q}'], ref[q]), (n, q)
        rr = my_pool_rows(xz_world()[struct])
        for q in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux'):
            _close(c0[f'rows__{n}__{q}'], rr[q], 1e-13, (n, q))
        assert float(c0[f'vx1__{n}'].max()) <= 1e-14


def test_world_oracles(world):
    c0 = _c0(world)
    assert float(c0['vx2__block_rel'].max()) <= 1e-14 and float(c0['vx2__k_rel']) <= 1e-10
    assert float(c0['vx3__k_rel']) <= 1e-10
    # V-x3's reference is this module's noise_kernel theta at the table omegas, by value
    t_idx = [int(np.argmin(np.abs(np.log10(world['omega']) - x))) for x in T.TABLE_EXPONENTS]
    assert c0['vx3__table_index'].tolist() == t_idx
    assert np.array_equal(c0['vx3__theta_ref'], world['theta_1d'][t_idx])
    _close(c0['vx3__theta'], world['theta_1d'][t_idx], 1e-8)
    _close(c0['vx3__omega'], 10.0**np.array(T.TABLE_EXPONENTS), 1e-12)
    s4 = world['sets']['casmo-4']
    ref = T.reduction(s4, sg.static_state(s4, 8))
    _close(c0['vx3__beta_eff_by_family'], ref['beta_eff_by_family'], 1e-9)
    assert abs(float(c0['vx3__Lambda_s'])/ref['Lambda_s'] - 1.0) <= 1e-9


def test_world_statics_states(world):
    c0 = _c0(world)
    for n in X.SET_NAMES:
        for mdl in ('xz', 'ctrl'):
            p = f'static__{n}__{mdl}__m1__'
            assert bool(c0[p + 'flux_positive']) and bool(c0[p + 'adjoint_positive'])
            assert abs(float(c0[p + 'N']) - 1.0) <= 1e-12
            assert float(c0[p + 'k_adj_rel']) <= 1e-10
            assert int(c0[p + 'cells']) == (41*30 if mdl == 'xz' else 30)
            assert abs(float(c0[p + 'gamma']) - float(c0[p + 'beta_eff'])
                       / float(c0[p + 'beta_pw'])) <= 1e-15
    # the control reproduced from this module's row pooling
    s = world['sets']['casmo-4']
    rows = my_pool_rows(xz_world()['CASMO-4'])
    md = X.xz_model(rows, s, 1, 'ctrl')
    st = X.lambda_mode_2d(md)
    assert abs(st['k']/float(c0['static__casmo-4__ctrl__m1__k']) - 1.0) <= 1e-12


def test_world_jackknife_uses_the_full_pool_levels(world):
    c0 = _c0(world)
    W = xz_world()['CASMO-4']
    full = tool_bins('CASMO-4')
    s = world['sets']['casmo-4']
    for drop in range(5):
        keep = [r for r in range(5) if r != drop]
        bj = X.pool_bins(W, keep, tau_levels=full['tau_level'], zero_levels=full['zero_level'])
        st = X.lambda_mode_2d(X.xz_model(bj, s, 1, 'jk'))
        assert float(c0['jk__xz__gamma'][drop]) == X.reduction_2d(st)['gamma'], drop
        rj = my_pool_rows(W, keep)
        st = X.lambda_mode_2d(X.xz_model(rj, s, 1, 'jkc'))
        assert abs(float(c0['jk__ctrl__gamma'][drop])/X.reduction_2d(st)['gamma'] - 1.0) <= 1e-12
    assert c0['jk__refilled'].shape == (5,)


def test_world_kernels_on_the_table_omegas_by_value(world):
    c1 = _c1(world)
    w = world['omega']
    want = 10.0**np.array(T.TABLE_EXPONENTS)
    idx = c1['table_index'].tolist()
    _close(w[idx], want, 1e-12)
    for lab in X.kernel_labels(True):
        _close(c1[f'kernel__{lab}__omega'], want, 1e-12, lab)
        k = f'kernel__{lab}__'
        assert abs(float(c1[k + 'R0']) - 1.0) <= 1e-13
        _close(c1[k + 'theta'], (c1[k + 'K'] + c1[k + 'direct'])/c1[k + 'R0'], 1e-15)
    with np.load(world['root']/X.P9_COMPARE) as z:
        assert np.array_equal(c1['ref'], z['tfm_mean_own'][:, 10, 10])


def test_world_summary_of_a_smoke_run(world, tmp_path):
    out = tmp_path/'summary'
    code = X.main(['summary', '--runs', str(world['out']), '--chunk-records',
                   str(world['out']/'driver.json'), '--output-dir', str(out)])
    assert code == 1
    rec = json.loads((out/'summary.json').read_text())
    assert rec['smoke'] is True and rec['passed'] is False and rec['of_record'] is False
    assert rec['judged']['C-x3']['evaluated'] is False
    assert rec['judged']['V-x7']['evaluated'] is False
    for k in ('V-x1', 'V-x2', 'V-x3', 'V-x4', 'V-x5'):
        assert rec['judged'][k]['passed'] is True, k


def test_world_refusals(world, tmp_path, monkeypatch):
    _patch(monkeypatch, world)
    root = world['root']
    # a non-fresh output directory
    assert X.main(['run', '--output-dir', str(world['out']), '--host-label', 'h',
                   '--root', str(root), '--smoke']) == 2
    # V-x0: a replica that is not the pinned one
    bad = dict(world['P4C3_REPLICAS'])
    bad[2103] = '0'*64
    monkeypatch.setattr(X, 'P4C3_REPLICAS', bad)
    with pytest.raises(X.Refusal, match='V-x0'):
        X.pins(root)
    assert X.main(['run', '--output-dir', str(tmp_path/'r1'), '--host-label', 'h',
                   '--root', str(root), '--smoke']) == 2
    assert not (tmp_path/'r1').exists()
    monkeypatch.setattr(X, 'P4C3_REPLICAS', world['P4C3_REPLICAS'])
    assert X.pins(root)['targets']['beta_T'] == BETA_T
    # a missing pinned file
    monkeypatch.setattr(X, 'P9D1R_ATTR_NPZ', 'attribution/native/absent.npz')
    with pytest.raises(X.Refusal, match='missing'):
        X.pins(root)


def test_world_pins_content_checks(world, tmp_path, monkeypatch):
    """V-x0 beyond the hashes: the P9c record's casmo-4 gamma and Lambda are the card's."""
    root = tmp_path/'w2'
    shutil.copytree(world['root'], root, ignore=shutil.ignore_patterns('run'))
    cfp = root/X.P9C_CF
    cf = json.loads(cfp.read_text())
    cf['reported_sets']['casmo-4']['Lambda_s'] = 125.382e-6*(1 + 2e-5)
    cfp.write_text(json.dumps(cf))
    w = dict(world, P9C_CF_SHA256=_sha(cfp))
    _patch(monkeypatch, w)
    with pytest.raises(X.Refusal, match='1.03203'):
        X.pins(root)


def test_world_chunk_mode(world, tmp_path, monkeypatch):
    """--chunk 1/2: the gateway label, chunk 1 only, chunk-driver.json; the kernels
    themselves are the world run's (stubbed here, to keep the module fast)."""
    _patch(monkeypatch, world)
    root = world['root']
    c1 = _c1(world)
    monkeypatch.setattr(X, 'run_chunk1', lambda pn, smoke, log: (dict(c1), {}))
    monkeypatch.delenv('NOISEDT_GW_WORKER_LABEL', raising=False)
    assert X.main(['run', '--output-dir', str(tmp_path/'c'), '--chunk', '1/2',
                   '--root', str(root), '--smoke']) == 2
    assert X.main(['run', '--output-dir', str(tmp_path/'c'), '--chunk', '2/2',
                   '--root', str(root), '--smoke']) == 2
    monkeypatch.setenv('NOISEDT_GW_WORKER_LABEL', 'necluster worker 3')
    out = tmp_path/'c1'
    out.mkdir()
    assert X.main(['run', '--output-dir', str(out), '--chunk', '1/2', '--root', str(root),
                   '--smoke']) == 0
    assert sorted(p.name for p in out.iterdir()) == ['chunk-driver.json', 'chunk1.json',
                                                     'chunk1.npz']
    drv = json.loads((out/'chunk-driver.json').read_text())
    assert drv['host_label'] == 'necluster worker 3' and drv['units'] == ['kernels']
    with np.load(out/'chunk1.npz') as a, np.load(world['out']/'chunk1.npz') as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            assert np.array_equal(a[k], b[k]), k


# ======================================================================== record tier (opt-in)
INPUTS_REL = Path('00runs/wp2_surrogate/2026-12-01/p9d2-inputs')


def _main_checkout():
    g = ROOT/'.git'
    if not readable_file(g):
        return None
    try:
        line = g.read_text().strip()
    except OSError:
        return None
    if not line.startswith('gitdir:'):
        return None
    gd = Path(line.split(':', 1)[1].strip())
    return gd.parents[2] if len(gd.parents) >= 3 else None


def _inputs_dir():
    env = os.environ.get('MSRNOISE_WP2_P9D2_INPUTS')
    cands = [Path(env)] if env else []
    cands.append(ROOT/INPUTS_REL)
    mc = _main_checkout()
    if mc is not None:
        cands.append(mc/INPUTS_REL)
    cands.append(Path.home()/'git'/'noisedt-sim'/INPUTS_REL)
    for c in cands:
        if readable_file(c/'SHA256SUMS') and readable_dir(c/'root'):
            return c
    return None


@pytest.fixture(scope='module')
def inputs():
    if not RECORD:
        pytest.skip('opt-in: MSRNOISE_WP2_P9D2_RECORD=1 (owl)')
    d = _inputs_dir()
    if d is None:
        pytest.fail(f'MSRNOISE_WP2_P9D2_RECORD=1 but {INPUTS_REL} was not found')
    pn = X.pins(d/'root')
    data = {n: X.load_replicas(pn['replicas'], X.STRUCTURE[n]) for n in X.SET_NAMES}
    return dict(dir=d, root=d/'root', pins=pn, data=data)


@record_only
def test_record_inputs_hash_and_pins(inputs):
    for line in (inputs['dir']/'SHA256SUMS').read_text().splitlines():
        sha, rel = line.split(maxsplit=1)
        assert _sha(inputs['dir']/rel) == sha, rel
    assert len((inputs['dir']/'SHA256SUMS').read_text().splitlines()) == 18
    tg = inputs['pins']['targets']
    gT = tg['beta_T']/float(np.mean(tg['s_r']))
    assert abs(gT/1.10943 - 1.0) <= 5e-6                      # fact 8
    assert abs(tg['Lambda_T'] - 51.711e-6) <= 5e-10
    assert inputs['pins']['omega'].size == 61


@record_only
def test_record_v_x1_by_own_code(inputs):
    for n, W in inputs['data'].items():
        for q, zq in (('flux', 'Z_flux'), ('nu_fission_rate', 'Z_nu_fission_rate')):
            for r in range(5):
                xz = W[q][r].sum(axis=1)                              # over the 45 columns
                zz = W[zq][r][0::2] + W[zq][r][1::2]
                for g in range(xz.shape[-1]):
                    assert np.abs(zz[:, g] - xz[:, g]).max() <= 1e-10*np.abs(xz[:, g]).max()
        assert float(X.v_x1(W).max()) <= 1e-10


@record_only
def test_record_pool_bins_casmo4_against_own_rules(inputs):
    W = inputs['data']['casmo-4']
    got = X.pool_bins(W, range(5))
    ref = my_pool_bins(W)
    assert ref['min_margin'] >= EDGE_MARGIN
    for k in ('tau_level', 'zero_level', 'no_fission'):
        assert np.array_equal(got[k], ref[k]), k
    for k in ('sigma_t', 'sigma_a', 'nu_sigma_f', 'v', 'scatter', 'chi_prompt', 'tau', 'D'):
        _close(got[k], ref[k], 1e-12, k)
    # fact 5 (the planner's probe): 1985 of 2000 native within |x| < 50, |z| < 40 cm
    sub = got['tau_level'][10 - 5:30 - 5, 10 - 2:35 - 2]
    assert sub.size == 2000 and int((sub == 0).sum()) == 1985
    assert int((got['zero_level'] > 0).sum()) == 1


@record_only
def test_record_zero_flux_count_casmo8(inputs):
    got = X.pool_bins(inputs['data']['casmo-8'], range(5))
    assert int((got['zero_level'] > 0).sum()) == 5


@record_only
def test_record_v_x2(inputs):
    b4 = X.pool_bins(inputs['data']['casmo-4'], range(5))
    o = X.oracle_fv2d(b4, inputs['pins']['sets']['casmo-4'])
    assert float(o['block_rel'].max()) <= 1e-14 and o['k_rel'] <= 1e-10


@record_only
def test_record_v_x3(inputs):
    pn = inputs['pins']
    s = pn['sets']['casmo-4']
    t_idx = T.locate(pn['omega'], [10.0**x for x in T.TABLE_EXPONENTS])
    o = X.oracle_1d(s, pn['omega'], t_idx)
    cf = json.loads((inputs['root']/X.P9C_CF).read_text())['reported_sets']['casmo-4']
    assert o['k_rel'] <= 1e-10 and abs(o['k']/cf['k_fv'] - 1.0) <= 1e-10
    _close(o['beta_eff_by_family'], np.asarray(cf['beta_eff_by_family']), 1e-9)
    assert abs(o['Lambda_s']/cf['Lambda_s'] - 1.0) <= 1e-9
    assert abs(o['N'] - cf['N']) <= 1e-9
    with np.load(inputs['root']/X.P9_COMPARE) as z:
        ref = np.array(z['casmo-4__theta_own'])[:, 10, 10][t_idx]
    _close(o['theta'], ref, 1e-8)


# ======================================================================== kill map
# Measured (gateway job 20261201T163638Z-e00d603c, necluster worker 0, Haswell) on da4d421a
# with the one-line --overlap-runs fix in scratch (the committed tool fails the five
# overlap tests); the implementer's MX1-MX26 implemented here from its list's words, plus
# own mutants. Every mutant is killed but MX9a (equivalent: A0 and B are real, so trans='H'
# is trans='T'; test_trans_h_equals_trans_t_on_the_real_steady_block).
# MX1 z fastest: test_xz_grid_is_x_fastest, test_load_replicas_reads_the_layout, test_world_*.
# MX2a flux-weighted D, MX2b mean of ratios: test_d_is_through_sigma_tr_not_a_mean_of_d,
#     test_pool_bins_equals_own_d_x2_d_x3.
# MX3 jackknife (n - 1)/n dropped: test_pool_bins_equals_own_*, test_tau_test_jackknife_*;
#     MX3b (in jackknife_se): test_jackknife_se, test_summary_all_pass_world.
# MX4a '<': test_tau_test_jackknife_scale_and_edge, test_d_x3_edge_at_exactly_the_bound_*.
# MX4b half-widths (1, 2, 3, 4): test_pool_bins_world_exercises_every_rule (levels 3 and 4),
#     test_pool_bins_equals_own_*, test_constants_are_the_cards.
# MX4c levels re-chosen in run's jackknife: test_world_jackknife_uses_the_full_pool_levels;
#     MX4d (pool_bins ignores them): test_levels_are_held_fixed_in_the_jackknife_builds.
# MX5 arithmetic face D: test_transverse_against_own_dense_on_a_graded_mesh,
#     test_assemble_is_column_blocks_minus_transverse.
# MX6 precursor rows, MX7a no V_i, MX7b V_(i+1) on row i, MX8a zero-flux x faces: the same
#     two and test_uniform_medium_against_fv2d[graded] (MX7b: also x-invariant statics).
# MX8b zero-flux faces in the control: test_control_model_is_one_column_without_transverse.
# MX9b adjoint untransposed: test_heterogeneous_adjoint_*, test_reduction_computes_n, V-x3.
# MX10 Lambda with phi0: test_x_invariant_reduction_*, test_oracle_1d_function, test_world_oracles.
# MX11 N = 1: test_reduction_computes_n.
# MX12a mean of coefficients: test_pool_rows_is_the_control_of_d_x6; MX12b 41 columns:
#     test_control_model_*, test_xz_model_meshes, test_bins_to_cells_mapping, test_world_statics_states.
# MX13a/c linear f: test_f_formulas_are_logarithmic; MX13b record baseline:
#     test_summary_f_is_against_the_control_not_the_1d_record, test_summary_all_pass_world.
# MX14a/e strict confirm edges, MX14b refute 0.15, MX14c '>=' overshoot, MX14d '<' refute:
#     test_band_edges (the edge cases).
# MX15a no direct term: test_x_invariant_kernel_*, test_world_oracles; MX15b absolute K:
#     test_theta_is_relative_to_the_states_own_r0.
# MX16 table omegas by position in run: test_world_oracles, test_world_kernels_on_the_table_*;
#     MX16b in summary: test_world_summary_of_a_smoke_run.
# MX17 PK 1 + 1/D: test_pk_is_production_scaling_over_production, test_summary_c_x3.
# MX18 full fission on the neutron rows: test_x_invariant_kernel_*, test_world_oracles.
# MX19a zero-flux bin left 0/0, MX19b chi_p 0 without fission: test_pool_bins_*.
# MX20 precursors from beta_region: test_xz_model_takes_the_sets_precursors.
# MX21 V-x8 on CASMO-4: test_summary_v_x8_*, test_summary_all_pass_world, test_constants_*.
# MX22 slices (iz, iz + 1): test_v_x1_pairs_slices_2iz_and_2iz_plus_1.
# MX23 gamma_T over beta_pw: test_summary_f_is_against_the_control_not_the_1d_record.
# MX24 se_target omitted: test_summary_all_pass_world.
# MX25a domain off by one column: test_domain_slices_*; MX25b V-x2 bin off by one:
#     test_oracle_fv2d_function_on_world_bins.
# MX26 spec misses a key: test_tolerance_spec_lists_every_chunk0_key.
# Own: MX27 chi_p not by its denominator, MX28 scatter by the destination flux, MX29 window
# not clipped, MX30 G0 chi_p unweighted, MX42 chi_p 0 without fission: test_pool_bins_*,
# test_pool_rows_*; MX32 production without V, MX33 psi unnormalized, MX38 detector without
# V: the x-invariant and adjoint tests; MX34 judged m = 2, MX35 C-x3 on the control, MX39
# se gate dropped: test_summary_*; MX36 integers not compared in V-x9:
# test_summary_overlap_integer_must_be_equal; MX37 chunk sha256 not checked, MX43 commits
# not compared: test_summary_gateway_manifests; MX41 tau <= 0 accepted: test_tau_test_*.
