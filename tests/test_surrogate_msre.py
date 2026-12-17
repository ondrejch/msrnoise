"""TASK-20261015-01 P6d: the MSRE readings and kernels (runs only).

The run of record is ``00runs/wp2_surrogate/2026-11-12/p6d/`` (gitignored),
made on master ``709efce`` code by a driver copied into the tree: the plane
sets, the readings ``readings/*.json`` (M0-M11), the M8 and M10 arrays and
four kernels of record. There is no implementation commit: the product is
the tree, bound here by its sha256 list. Inputs: the P6b record
``00runs/wp2_surrogate/2026-11-11/p6b/`` (its own sha256 list) and MSRE P8's
evaluation ``00runs/tfm_msre/2026-11-06/p8-r2/eval/p8_eval.json`` (M5).

Card text read (``.collab/tasks/TASK-20261015-01.md``): "P6d - the MSRE
readings and kernels" (M0-M11, the mutant minimum, the stops), the P6
addendum's flow map (OQ-59: u_c = 170.027/9.4 cm/s, tau_L = 25.2 s - L/u,
r = 1; V-D 170.027/8.4 cm/s; V-V u = L/20.7 s with the loop at 4.5 s;
V-L+/- tau_L x 1.1 / 0.9; the static companion at u = 1e-8 cm/s with an
open inlet), the salt-free slices and eta, the MSRE windows (D9), D8-D11
(criticality, kernels, frequencies, metrics), S4/S6 (M1, M2), K3 and K6 (M8,
M9), K7 (M10), P4c3's Q7 (the per-replica plane sets) and Q8, OQ-66 (M7
aligned with L3': the reference at its own critical factor, e <= 5e-3 on
Omega_G at m = 8, the order >= 1.6 gated at 1e3 rad/s only, e(8) < e(4) on
Omega_G) and OQ-68 (the map kept on the 373 cm slab). The implementer's
driver and notes are bound by sha256 and never read; its mutant list is the
only part of its notes read.

References are this module's own:

* the flow map, Delta rho, Richardson values, replica standard errors, the
  bands of every reading, the salt-free rule and eta, the MSRE windows, the
  nearest source cells, the per-group kernel error and its order, the K3
  ratio and the M10 grid, from the card's formulas (numpy);
* the static quantities of M1 (e_F, e_phi, e_J of the FV and of Fick's law,
  the per-slice balance) from the set arrays and the states;
* the per-replica plane sets of M2/M4 from each replica's own Z set and plane
  moments and the pooled unresolved mask of the record plane file;
* M7's exact reference: the flowing system's ODE (phi_g, J_g = -D phi'_g,
  u C_i' = sum_h beta_ih s nu_sigma_f,h phi_h - (lambda_i + i omega) C_i,
  zero-flux faces, the loop rows C_i(0) = exp(-(lambda_i + i omega) tau_L)
  C_i(L)) by multiple shooting on every region face and every cell centre
  (scipy expm, one sparse solve), its critical factor s from the det sign of
  the steady system (sparse LU, permutation parities), never
  ``flowing.point_source_response`` or ``critical_nu_sigma_f``; the card's
  reference is compared with it (default: a small system and the MSRE case
  at one point; opt-in: Omega_P on the MSRE case);
* kappa_1 = ||A||_1 ||A^-1||_1 of M8 from the dense inverse of the flowing
  operator with the loop.

The FV objects under test (``surrogate.static_state``, ``flowing_state``,
``noise_kernel`` and the flowing block) are called as the card names them;
the readings and kernels of record are compared with this module's numbers,
never used as inputs. Record tests skip without the tree (``path_probe``);
the record is found in this checkout's ``00runs/`` or in the main worktree's
(``git rev-parse --git-common-dir`` without any GIT_* variable), or at
``MSRNOISE_WP2_P6D_RUNS``.

Default suite (owl, 6 threads, about 15 s with the record): every
reading M0-M6 and M8-M11 re-derived, M7 at Omega_P on both meshes and at
0.01 rad/s on m = 8 (all five sources, both groups), the critical factor's
det sign, kappa_1 at one omega, K6 on two omegas. Opt-in
``MSRNOISE_WP2_P6_FULL=1`` (the card's full grid): all 520 M7 errors, s by
bisection to the last bit, the card's reference on Omega_P, one M7h call
(about 6 min: the reference's own refusal), kappa_1 and both K3 routes on all
17 omegas (about 6 min in all, 5.5 of them the M7h call).

The kill matrix is at the end of the module.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.linalg import splu

from msrnoise import flowing
from msrnoise import surrogate as sg
from msrnoise.mesh import Mesh1D
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
RUNS_ENV = 'MSRNOISE_WP2_P6D_RUNS'
P6D_REL = Path('wp2_surrogate') / '2026-11-12' / 'p6d'
P6B_REL = Path('wp2_surrogate') / '2026-11-11' / 'p6b'
S1_REL = Path('wp2_surrogate') / '2026-11-12' / 'p6d-s1'      # REV-d45272f-01's supplement
P8_REL = Path('tfm_msre') / '2026-11-06' / 'p8-r2' / 'eval' / 'p8_eval.json'
FULL = os.environ.get('MSRNOISE_WP2_P6_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_WP2_P6_FULL=1')

# ------------------------------------------------------------------ the card
U_C = 170.027 / 9.4                      # OQ-59 primary (TM-728 core time)
U_VD = 170.027 / 8.4                     # V-D (Dulla)
T_LOOP, T_VESSEL, TAU_VV = 25.2, 20.7, 4.5
TAU_PLUS, TAU_MINUS = 1.1, 0.9
U_STAGNANT = 1e-8                        # D7
DRHO_MSRE, DRHO_DALTON = 212.0, 203.0    # M4
M1_RHO = (500.0, 2000.0)
M1_EF = (0.05, 0.15)
M2_SE, M4_SE = 50.0, 10.0
M4_BANDS = (0.15, 0.30)
M5_BANDS = (0.15, 0.30)
M6_BANDS = (1e-3, 1e-2)
M7_E, M7_ORDER = 5e-3, 1.6
K3_C = 10.0
K6_TOL = 1e-14
LAYER = 17.0027                          # MSRE windows (C1's core layers)
Z_SOURCES = (-12.0, 20.0, 85.0, 150.0, 182.0)
OMEGA_W = tuple(10.0 ** (k / 4) for k in range(13))
OMEGA_G = OMEGA_W[4:]
OMEGA_P = (10.0, 100.0, 1000.0)
OMEGA_DC = (0.01, 0.03, 0.1, 0.3)
SEEDS = (2601, 2602, 2603, 2604, 2605)
EPS = float(np.finfo(float).eps)

# ------------------------------------------------------------------ pins
# taken from the trees at the writing of this module (2026-11-12); every
# value below is re-derived by the tests
TREE_FILES, TREE_ALL_FILES = 38, 52
TREE_LIST_SHA256 = '6216e9fcafb808991270526784947fee2d3243618453cbfc10aaddec600887de'
MANIFEST_SHA256 = 'd45272f97587a70ffdfa6ecb2bbda1e56e8948749c66b0bfb83bd819552ff43c'
DRIVER = {'driver/p6d_driver.py':
          '6107ae7e3982f4a1e4c17c9d0dbe8bb808fcfebdd4fb8394aa89a5ed065c74b0',
          'driver/settings.md':
          'a8b9c8b07040e788f0869c3173da9bb76ff67d7bc13242dea6f8a4accd0935b5',
          'driver/mutants.md':
          '31b4ab78b9045379db83cdf3a5cbeba11a2b814e6c46178ce6ad94713ad8c6b4',
          'driver/run.sh':
          '144f30c39a01443045043af090f7ee16bb7b242ab68f20c4968dd0c3b7a86458'}
SUMMARY_SHA256 = 'badd25e3f6bc92c7a13b01580ee4c3961655ecef5a86567ee98c177fa3c7465c'
P6B_TREE_SHA256 = 'aa846d6323fc57e206c44c1172ca19b27f1e8c7599ffca02bd57b1ad9572395f'
P6B_MANIFEST_SHA256 = '38d58c962acd3068bca3a601e99943875eca51304f8f2fc44f096b2dc4486462'
P8_SHA256 = '9e2488ee9928e4f095039892c1268823a8b45c6095b2427432f542c7a3f9e84e'
CODE_SHA256 = {'surrogate': '5759eda60911b5ba099f770f1795f4491f1aea141d6e98189a6d08bc87ae4fd3',
               'flowing': '496a45225bb3039944ac993115fdba8975e2166a5032286cd30e61f3e8b995b3'}
HEAD = '709efcecc485bc9f1235acd2c1e3584111e81877'
# CODE_SHA256 is the record's provenance (the code at HEAD, named in every
# part's provenance) and never changes. The code under test may move on only
# by a change reviewed to leave every re-derivation of this module unchanged,
# listed here with its evidence; any other edit of surrogate.py or flowing.py
# fails test_code_under_test_is_the_record_code until its own entry is added
# after this module passes with the record.
CODE_UNDER_TEST_SHA256 = {
    'surrogate': {
        CODE_SHA256['surrogate']: 'the record code (709efce)',
        'b7901239fae5a5e17e22621e045e06aaf30520fd179bbbf6fa21c9017b5e46dd':
            'TASK-20261124-02 P4 (2434e7a2): A7, a with_plane_homogenization refusal and '
            'its docstring only; this module with the record: 93 passed, 4 opt-in skipped '
            '(owl, 2026-11-27)',
        'f09ee5ed70f7e9aa01277f05bc120306bacd7a36cb91965fb703323107c3a218':
            'TASK-20261127-03 H1 I3 (7ed1f6d8): an OverflowError of the plane file\'s group '
            'edges becomes the same ValueError, and its docstring only; this module with the '
            'record: 93 passed, 4 opt-in skipped (owl, 2026-11-27; log '
            '00runs/tmp/TASK-20261127-03/H1/test-author/claude-1/logs/after.log)',
        'f24c69ac9f80f82a7cf63d78943a35f2b4c0a01f04b4cdb0b7f7ca4c0a4fd354':
            'TASK-20261201-01 R4a0 (9efb1c9a): lambda_mode(refine=), _bordered_step, '
            '_critical_measures, REFINE_FORM and their docstrings; the default path '
            '(refine omitted or 0) runs no new code and is bit for bit the base 9a9acf0e '
            '(tests/test_surrogate_refine.py CR0-0); this module with the record: 93 passed, '
            '4 opt-in skipped (owl, 2026-12-01)',
        '62b8c6b4de64d91268dc7b4a170246b186c9782fa31842f7f2c24d8268e87adb':
            "TASK-20261201-01 R4b2a (7f1143d2): the 'rz' layout (r_edges_cm, the optional "
            "D_z, cell_arrays_rz, their V1 rules, the 'rz' region text of material_yaml, the "
            "D_z refusal of material_set), cell_arrays' m check moved into _positive_int and "
            "an 'rz' refusal ahead of it, docstrings; the 'z' paths otherwise unchanged "
            '(tests/test_surrogate_rz.py pins a \'z\' and an \'xz\' npz sha256 to the base '
            "e778d14b's); this module with the record: 91 passed and this test, 4 opt-in "
            'skipped (owl, 2026-12-09; log 00runs/tmp/TASK-20261201-01/R4b2a/test-author/1/'
            'logs/msre_full_before.log)'},
    'flowing': {
        CODE_SHA256['flowing']: 'the record code (709efce)',
        'df0c1d61c8045761d47034da43677a753625624f4e54d58461e53e1fef9de7d4':
            'TASK-20261123-02 P1 (71723906): new refusals, refusal texts and docstrings '
            'only; this module with the record: 91 passed, 4 opt-in skipped (owl, '
            '2026-11-24)',
        'f7c5c79c12d2c7d02f516e0e48cf7d6f9baf51b6e2942ea79cc9cad2ce4477a7':
            'TASK-20261201-01 R4b2-1 (5daa2969): leakage takes the series conductance '
            'K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i) only at a face where both the '
            'widths and D differ (exact float !=), the harmonic-mean expressions token for '
            'token elsewhere, and docstrings; the P6d sets have one slice width (card R5; the '
            'B2-1-1 census of the CASMO-2 plane set: 0 such faces), so every operator here is '
            "the base's bit for bit; this module with the record: 91 passed and this test, 4 "
            'opt-in skipped (owl, 2026-12-09; log 00runs/tmp/TASK-20261201-01/R4b2-1/'
            'test-author/1/logs/msre_after.log)'},
}
PLANE_SHA = {'casmo-2': '7f6f500556321837da5a2c9d25cded845d45da15ee884f6fd54f189400cdce72',
             'casmo-4': '3b0c6275939278466f17fb6c3d268e4f065a2a3440577576bd4da142f46373e9',
             'casmo-8': '3803d83a5b37568d813e19599ab6bbbfc9dfa8460ebbdb4a18cdc638b60b5b8c'}
BASE_SHA = {'casmo-2': '5531e8d571bbbc8a0341d06b0b746bee6d0570759a40d546d4da8fbe89017541',
            'casmo-4': '61c930dfeaae27eb1338ec2b6e4b299a0707b8154b2704e968f0f3f03ce665d8',
            'casmo-8': '5fc3170598589c4fa1cc0a83e5366548da49f035c333dfdc2549586ce5297bec'}
KERNEL_SHA = {'casmo-2_m8_forward':
              '42184a6ae16b3920d669012fcf342470193a2799459726c3befc28dcf9b06b6a',
              'casmo-2_m8_adjoint':
              '27a6d4030dde78693e214f6699fda65399b37fa7d18255810ad4e44b1e645041',
              'casmo-2_m8_static_forward':
              '1e6b16372e5558e97739bd5e00a65a56bba0fe88592e1a9ddf678d20df0a6012',
              'casmo-8_m8_forward':
              '28d7908640f722c379ce31ef527b70a65c38a06f471261cf9b2ee8723101890f'}
# the supplement p6d-s1 (the CASMO-8 flowing kernel with the full model_error)
S1_TREE_LIST_SHA256 = '9dea337d8c855667f7aa0f0848306feb1e302125e7e59b2049dc30847db69215'
S1_MANIFEST_SHA256 = 'e6af88d1604f77b71b2cc1832746bff671fe9761eb23073cf318e1196ad017c6'
S1_KERNEL_SHA256 = 'ca75eeb2ecdd74c457aac88b519b8eb7ad1e076698d3117f701653bb65b2093d'
S1_TREE_FILES, S1_ALL_FILES = 7, 9
L_CM, Z_LO = 373.0625, -89.814
N_REG = 188
SALT_FREE = tuple(range(0, 32)) + tuple(range(144, 188))     # 76 slices
SEED_L = {2601: 365.125, 2602: 367.109375, 2603: 367.109375, 2604: 365.125, 2605: 365.125}
PIN = {
    'tau_L': 4.575113952489893, 'k_ce': 0.9908952469454375,
    'k_static8': 0.9873769064389588, 'k_flow8': 0.9853477059244127,
    'drho_FV8': -359.60618917516564, 'drho_FV_rich': -359.6629986610367, 'e_F8': 0.030972586044069817,
    'drho_record8': 3357.683724420346,
    'M2_se': 13.721280673658134, 'M2_record_se': 10.751107939020722,
    'drho_s8': 208.57031093772792, 'drho_s4': 208.5628790306826,
    'drho_s_rich': 208.5727882400764, 'M4_se': 0.01691414659242142,
    'eta': 0.2139943562897425, 'drho_TFM': 216.08950800830138,
    's': 1.0148707833459854, 'M7_a': 0.0005689521648312776, 'M7_b': 1.8502824662333377,
    'M7_c': 0.277338062494906, 'M8_native': 0.00015879523282298063,
    'M8_haswell': 0.00015152206156718312, 'M10_e_C2_C8': 7.335439096223127,
}
RTOL = 1e-9          # a reading against this module's derivation (same code, other order)
RTOL_E = 1e-6        # an M7 error (the reference is this module's, ~1e-13 from the card's)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@pytest.fixture(autouse=True)
def _no_git_environ(monkeypatch):
    for k in [k for k in os.environ if k.startswith('GIT_')]:
        monkeypatch.delenv(k)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(got, want) -> float:
    """max|got - want| / max|want| (abs-max denominator, AGENTS.md)."""
    g, w = np.asarray(got), np.asarray(want)
    assert g.shape == w.shape, (g.shape, w.shape)
    d = float(np.max(np.abs(g - w), initial=0.0))
    s = float(np.max(np.abs(w), initial=0.0))
    return d if s == 0.0 else d / s


def close(got, want, rtol=RTOL) -> bool:
    return rel(got, want) <= rtol


# ================================================================== references
def flow_map(L: float, variant: str = 'primary') -> tuple[float, float]:
    """OQ-59: (u, tau_L). Primary u_c with tau_L = 25.2 - L/u; V-D the same
    rule at 170.027/8.4; V-V u = L/20.7 s with the loop fixed at 4.5 s;
    V-L+/- the primary with tau_L x 1.1 / 0.9."""
    if variant == 'primary':
        return U_C, T_LOOP - L / U_C
    if variant == 'V-D':
        return U_VD, T_LOOP - L / U_VD
    if variant == 'V-V':
        return L / T_VESSEL, TAU_VV
    if variant in ('V-L+', 'V-L-'):
        f = TAU_PLUS if variant == 'V-L+' else TAU_MINUS
        return U_C, (T_LOOP - L / U_C) * f
    raise ValueError(variant)


def drho_pcm(k_ref: float, k: float) -> float:
    """D11: Delta rho_X = 1e5 (1/k_ref - 1/k_X)."""
    return 1e5 * (1.0 / k_ref - 1.0 / k)


def drho_s(k_flow: float, k_static: float) -> float:
    """M4: the circulation loss 1e5 (1/k_flow - 1/k_static) (positive)."""
    return 1e5 * (1.0 / k_flow - 1.0 / k_static)


def richardson(coarse: float, fine: float) -> float:
    """Order 2, fine = half the coarse cell: (4 fine - coarse) / 3."""
    return (4.0 * fine - coarse) / 3.0


def replica_se(values) -> float:
    v = np.asarray(values, dtype=float)
    return float(v.std(ddof=1) / math.sqrt(v.size))


def band(x: float, edges, names):
    return names[0] if x <= edges[0] else (names[1] if x <= edges[1] else names[2])


def m1_rho_reading(d: float) -> str:
    return band(abs(d), M1_RHO, ('adequate', 'adequate with the stated error', 'stop'))


def m1_ef_reading(e: float) -> str:
    return band(e, M1_EF, ('adequate', 'adequate with the stated error', 'stop'))


def m4_reading(x: float) -> str:
    return band(abs(x), M4_BANDS, ('consistent', 'a stated difference', 'stop'))


def m5_reading(x: float) -> str:
    return band(abs(x), M5_BANDS, ('the two models agree', 'differ',
                                   'differ, with a cause hypothesis'))


def m6_reading(eta: float) -> str:
    return band(eta, M6_BANDS, ('negligible', 'stated', 'stated, a bias of approximation (6m)'))


def salt_free(nu_sigma_f) -> tuple:
    """A kept slice with nu_sigma_f = 0 in every group holds no salt."""
    a = np.asarray(nu_sigma_f, dtype=float)
    return tuple(int(i) for i in np.flatnonzero(np.all(a == 0.0, axis=1)))


def eta(C0, lam, dx, region, free) -> float:
    """M6: sum of lambda_i C_i dx over the salt-free slices' cells over the
    sum over every cell."""
    em = (np.asarray(lam)[:, None] * np.asarray(C0)).sum(axis=0) * np.asarray(dx)
    mask = np.isin(np.asarray(region), np.asarray(free, dtype=int))
    return float(em[mask].sum() / em.sum())


def msre_windows(z_edges) -> list:
    """D9 for P6d: W_j, j = 0..9, the slices whose centres lie in
    [17.0027 j, 17.0027 (j + 1)) cm of deck z (edges on slice faces), then
    the whole slab."""
    z = np.asarray(z_edges, dtype=float)
    c = 0.5 * (z[:-1] + z[1:])
    out = []
    for j in range(10):
        idx = np.flatnonzero((c >= LAYER * j) & (c < LAYER * (j + 1)))
        assert idx.size and np.all(np.diff(idx) == 1)
        out.append((float(z[idx[0]]), float(z[idx[-1] + 1])))
    out.append((float(z[0]), float(z[-1])))
    return out


def nearest_cell(centres, x: float) -> int:
    """The cell whose centre is nearest x (the lower index on a tie)."""
    c = np.asarray(centres, dtype=float)
    return int(np.argmin(np.abs(c - x)))


def group_errors(K, R) -> list:
    """D11: e per response group, max over cells |K_h - R_h| / max|R_h|."""
    return [float(np.abs(K[h] - R[h]).max() / np.abs(R[h]).max()) for h in range(len(R))]


def order(e_coarse: float, e_fine: float) -> float:
    """D11: p = log2(e(dz) / e(dz/2))."""
    return math.log2(e_coarse / e_fine)


def m10_grid() -> np.ndarray:
    return np.array([10.0 ** (-2 + k / 40) for k in range(121)])


def k3_ratio(Kf, Ka, kappa, absorption) -> np.ndarray:
    """K3 on one omega, per detector over the absorption modes:
    max_j |K_f - K_a| / (kappa_1 eps max_j |K_f|) (gate: <= C = 10)."""
    a = np.asarray(absorption, dtype=bool)
    d = np.abs(np.asarray(Kf) - np.asarray(Ka))[:, a].max(axis=1)
    return d / (kappa * EPS * np.abs(np.asarray(Kf))[:, a].max(axis=1))


# ------------------------------------------------------------------ the exact flowing system
def set_coeffs(s_) -> dict:
    """Per-region arrays of a 'z' set, the solvers' sigma_a = sigma_a +
    transverse_leakage (the plane set's removal), slab x = z - z_lo."""
    sa = np.array(s_.sigma_a, dtype=float)
    if s_.transverse_leakage is not None:
        sa = sa + np.asarray(s_.transverse_leakage, dtype=float)
    z = np.asarray(s_.z_edges_cm, dtype=float)
    return dict(D=np.asarray(s_.D, float), v=np.asarray(s_.v, float), sa=sa,
                ns=np.asarray(s_.nu_sigma_f, float), S=np.asarray(s_.scatter, float),
                chi=np.asarray(s_.chi_prompt, float), beta=np.asarray(s_.beta, float),
                chid=np.asarray(s_.chi_delayed, float), lam=np.asarray(s_.lambda_, float),
                x=z - z[0])


def ode_matrix(c: dict, r: int, s: float, omega: float, u: float) -> np.ndarray:
    """y' = M y, y = (phi_g, J_g = -D phi'_g, C_i), nu_sigma_f x s; scatter
    [to, from]; out-scatter the column sum off the diagonal."""
    G, C = c['D'].shape[1], c['lam'].size
    n = 2 * G + C
    D, v, sa, S, chi = c['D'][r], c['v'][r], c['sa'][r], c['S'][r], c['chi'][r]
    ns = s * c['ns'][r]
    beta, chid, lam = c['beta'], c['chid'], c['lam']
    bh = beta.sum(axis=0)
    M = np.zeros((n, n), complex)
    for g in range(G):
        M[g, G + g] = -1.0 / D[g]
        out = sum(S[h, g] for h in range(G) if h != g)
        for h in range(G):
            births = chi[g] * (1.0 - bh[h]) * ns[h]
            # J_g' = q - removal phi_g + in-scatter + prompt births + delayed births
            M[G + g, h] = -(1j * omega / v[g] + sa[g] + out - births) if h == g \
                else S[g, h] + births
        for i in range(C):
            M[G + g, 2 * G + i] = chid[i, g] * lam[i]
    for i in range(C):
        M[2 * G + i, :G] = beta[i] * ns / u
        M[2 * G + i, 2 * G + i] = -(lam[i] + 1j * omega) / u
    return M


def ms_system(c, s, omega, u, tau, nodes, sources=()):
    """Multiple shooting on `nodes`: Y_{k+1} = T_k Y_k (+ e_{J_g} at a source
    node: [J_g] = +1 for a unit point source in group g), phi_g(0) = 0,
    C_i(0) = exp(-(lambda_i + i omega) tau) C_i(L) (r = 1), phi_g(L) = 0.
    Returns the sparse matrix and the right-hand sides (one per source)."""
    G, C = c['D'].shape[1], c['lam'].size
    n, K = 2 * G + C, nodes.size
    H = np.exp(-c['lam'] * tau) * complex(math.cos(omega * tau), -math.sin(omega * tau))
    mid = 0.5 * (nodes[:-1] + nodes[1:])
    reg = np.clip(np.searchsorted(c['x'], mid, side='right') - 1, 0, c['x'].size - 2)
    h = np.diff(nodes)
    cache: dict = {}
    T = np.empty((K - 1, n, n), complex)
    for k in range(K - 1):
        key = (int(reg[k]), float(h[k]))
        if key not in cache:
            cache[key] = expm(ode_matrix(c, int(reg[k]), s, omega, u) * h[k])
        T[k] = cache[key]
    nb = G + C
    rows = [np.arange(G), G + np.arange(C), G + np.arange(C)]
    cols = [np.arange(G), 2 * G + np.arange(C), (K - 1) * n + 2 * G + np.arange(C)]
    vals = [np.ones(G), np.ones(C), -H]
    kk, a, b = np.meshgrid(np.arange(K - 1), np.arange(n), np.arange(n), indexing='ij')
    rows.append((nb + kk * n + a).ravel())
    cols.append((kk * n + b).ravel())
    vals.append(T.ravel())
    kk, a = np.meshgrid(np.arange(K - 1), np.arange(n), indexing='ij')
    rows.append((nb + kk * n + a).ravel())
    cols.append(((kk + 1) * n + a).ravel())
    vals.append(-np.ones(kk.size))
    rows.append(nb + (K - 1) * n + np.arange(G))
    cols.append((K - 1) * n + np.arange(G))
    vals.append(np.ones(G))
    A = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n * K, n * K))
    B = np.zeros((n * K, len(sources)), complex)
    pos = {float(x): i for i, x in enumerate(nodes)}
    for j, (x0, g) in enumerate(sources):
        k = pos[float(x0)]
        assert 0 < k < K - 1
        B[nb + (k - 1) * n + G + g, j] = -1.0
    return A, B


def exact_response(c, s, omega, u, tau, xs, sources) -> np.ndarray:
    """phi_h at the points xs for unit point sources (x0, g): (nsrc, G, nx).
    Nodes: every region face, every point and every source position."""
    G = c['D'].shape[1]
    n = 2 * G + c['lam'].size
    nodes = np.unique(np.concatenate([c['x'], np.asarray(xs, float),
                                      np.array([x0 for x0, _ in sources], float)]))
    A, B = ms_system(c, s, omega, u, tau, nodes, sources)
    Y = splu(A).solve(B).reshape(nodes.size, n, len(sources))
    idx = np.searchsorted(nodes, xs)
    assert np.array_equal(nodes[idx], np.asarray(xs, float))
    return np.transpose(Y[idx][:, :G, :], (2, 1, 0))


def _parity(p) -> int:
    p = np.asarray(p)
    seen = np.zeros(p.size, bool)
    swaps = 0
    for i in range(p.size):
        j, cyc = i, 0
        while not seen[j]:
            seen[j] = True
            j = p[j]
            cyc += 1
        swaps += max(cyc - 1, 0)
    return -1 if swaps % 2 else 1


def det_sign(c, s, u, tau, nodes) -> int:
    """sign det of the steady (omega = 0, real) multiple-shooting system:
    sparse LU, sign(prod diag U) x the parities of both permutations."""
    A, _ = ms_system(c, s, 0.0, u, tau, nodes)
    A = A.real.tocsc()
    A.sum_duplicates()
    A = sparse.csc_matrix((np.ascontiguousarray(A.data, dtype=float),
                           A.indices.astype(np.int32), A.indptr.astype(np.int32)), shape=A.shape)
    lu = splu(A)
    d = lu.U.diagonal()
    assert np.all(d != 0.0)
    return int(np.prod(np.sign(d))) * _parity(lu.perm_r) * _parity(lu.perm_c)


def steady_nodes(c) -> np.ndarray:
    x = c['x']
    return np.unique(np.concatenate([x, 0.5 * (x[1:] + x[:-1])]))


def bisect_root(c, u, tau, lo, hi) -> float:
    nodes = steady_nodes(c)
    fa = det_sign(c, lo, u, tau, nodes)
    assert det_sign(c, hi, u, tau, nodes) == -fa
    while True:
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            return 0.5 * (lo + hi)
        if det_sign(c, mid, u, tau, nodes) == fa:
            lo = mid
        else:
            hi = mid


# ------------------------------------------------------------------ FV objects under test
def fv_block(s_, st, m, omega, u, tau):
    """The flowing FV block of the state's critical system (nu_sigma_f / k_FV,
    the loop, zero-flux faces) on cell_arrays(m, u)."""
    ca = s_.cell_arrays(m, u)
    return ca, flowing.coupled_block_arrays(
        ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], np.asarray(ca['nu_sigma_f']) / st.k, u,
        s_.precursors(), omega, tau, 1.0, ca['scatter'], 'zero_flux', 'zero_flux',
        groups=ca['groups'], chi_prompt=ca['chi_prompt'])


def fv_box_responses(s_, st, m, omega, u, tau, cells_groups) -> np.ndarray:
    """phi (nsrc, G, n) for one-cell box sources (density 1/dz)."""
    ca, A = fv_block(s_, st, m, omega, u, tau)
    n, G = ca['mesh'].n_cells, ca['groups']
    dx = np.asarray(ca['mesh'].cell_widths)
    B = np.zeros((A.shape[0], len(cells_groups)), complex)
    for j, (k, g) in enumerate(cells_groups):
        B[g * n + k, j] = 1.0 / dx[k]
    X = splu(sparse.csc_matrix(A)).solve(B)
    return np.stack([X[:G * n, j].reshape(G, n) for j in range(len(cells_groups))])


# ================================================================== default suite (no record)
def test_flow_map_closed_forms():
    """OQ-59 on L = 373.0625 cm: u_c = 18.08797872340425, tau_L =
    4.575113952489893 (25.2 - L/u, P6b's pinned value); V-D 6.7693 s; V-V
    u = L/20.7 with the loop at 4.5 s exactly; V-L+/- 1.1 / 0.9 tau_L. C2
    (tau_L = 25.2) and C3 (a variant's u as the primary) differ."""
    u, t = flow_map(L_CM)
    assert u == 18.08797872340425 and t == PIN['tau_L']
    assert flow_map(L_CM, 'V-D') == (20.241309523809523, 6.769250766054803)
    assert flow_map(L_CM, 'V-V') == (18.022342995169083, 4.5)
    assert flow_map(L_CM, 'V-L+')[1] == 5.0326253477388825
    assert flow_map(L_CM, 'V-L-')[1] == 4.117602557240904
    assert t != T_LOOP and abs(t - T_LOOP) > 20.0                        # C2
    assert flow_map(L_CM, 'V-D')[0] != u and flow_map(L_CM, 'V-V')[0] != u   # C3
    assert {s: T_LOOP - L / U_C for s, L in SEED_L.items()}[2601] == 5.0139413152028744
    # O24 is equivalent on this slab: 25.2 - L/(L/20.7) rounds to 4.5 exactly
    assert T_LOOP - L_CM / (L_CM / T_VESSEL) == TAU_VV


def test_drho_richardson_and_se_closed_forms():
    """drho_s > 0 when the flowing k is below the static one (O4 flips it);
    Delta rho = 1e5 (1/k_ref - 1/k); Richardson (4 fine - coarse)/3 (O5's
    (4 coarse - fine)/3 differs); the replica se with ddof 1 over sqrt(n)
    (O9: ddof 0 is x 0.894, without sqrt(5) x 2.24)."""
    assert drho_s(0.98, 0.99) == pytest.approx(1e5 * (1 / 0.98 - 1 / 0.99), rel=1e-15)
    assert drho_s(0.98, 0.99) > 0 > drho_s(0.99, 0.98)
    assert drho_pcm(1.0, 0.99) == pytest.approx(-1e5 * (1 / 0.99 - 1), rel=1e-15)
    assert richardson(10.0, 4.0) == 2.0 and (4 * 10.0 - 4.0) / 3 != 2.0
    v = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert replica_se(v) == pytest.approx(math.sqrt(0.5), rel=1e-15)
    assert np.std(v, ddof=0) / math.sqrt(5) == pytest.approx(0.894427191 * replica_se(v), rel=1e-9)
    assert np.std(v, ddof=1) == pytest.approx(math.sqrt(5) * replica_se(v), rel=1e-15)


def test_reading_bands_at_their_edges():
    """M1 (500/2000 pcm, 5 %/15 %), M4/M5 (0.15/0.30 off unity), M6
    (1e-3/1e-2): each edge belongs to the lower band."""
    assert [m1_rho_reading(x) for x in (-500.0, 500.0001, 2000.0, -2000.1)] == \
        ['adequate', 'adequate with the stated error', 'adequate with the stated error', 'stop']
    assert [m1_ef_reading(x) for x in (0.05, 0.0500001, 0.15, 0.1500001)] == \
        ['adequate', 'adequate with the stated error', 'adequate with the stated error', 'stop']
    assert [m4_reading(x) for x in (-0.15, 0.1500001, 0.30, -0.3000001)] == \
        ['consistent', 'a stated difference', 'a stated difference', 'stop']
    assert [m5_reading(x) for x in (0.15, 0.2, 0.31)] == \
        ['the two models agree', 'differ', 'differ, with a cause hypothesis']
    assert [m6_reading(x) for x in (1e-3, 2e-3, 1e-2, 0.0100001)] == \
        ['negligible', 'stated', 'stated', 'stated, a bias of approximation (6m)']
    assert m4_reading(208.57031093772792 / DRHO_MSRE - 1) == 'consistent'
    assert 208.57031093772792 / DRHO_DALTON - 1 > 0 > 208.57031093772792 / DRHO_MSRE - 1  # O8


def test_salt_free_rule_reads_every_group():
    """A slice is salt-free when nu_sigma_f = 0 in every group: a slice with
    fission in the thermal group only holds salt (O6, one group's rule, would
    call it salt-free); a 'fueled' share threshold is another set (O6)."""
    ns = np.array([[0.0, 0.0], [0.0, 1e-9], [1.0, 2.0], [0.0, 0.0]])
    assert salt_free(ns) == (0, 3)
    assert tuple(int(i) for i in np.flatnonzero(ns[:, 0] == 0)) == (0, 1, 3)


def test_eta_closed_form_and_its_mutants():
    """eta = sum lambda_i C_i dx over the salt-free cells / over all; O7
    (no lambda, no dx) give other values on unequal cells and families."""
    lam = np.array([0.1, 2.0])
    C0 = np.array([[1.0, 2.0, 3.0], [0.5, 0.25, 4.0]])
    dx = np.array([1.0, 2.0, 0.5])
    region = np.array([0, 1, 2])
    em = np.array([0.1 * 1 + 2 * 0.5, 0.1 * 2 + 2 * 0.25, 0.1 * 3 + 2 * 4]) * dx
    assert eta(C0, lam, dx, region, (1,)) == pytest.approx(em[1] / em.sum(), rel=1e-15)
    no_lam = (C0.sum(axis=0) * dx)
    no_dx = (lam[:, None] * C0).sum(axis=0)
    assert no_lam[1] / no_lam.sum() != pytest.approx(em[1] / em.sum(), rel=1e-3)
    assert no_dx[1] / no_dx.sum() != pytest.approx(em[1] / em.sum(), rel=1e-3)


def test_windows_are_half_open_in_deck_z():
    """D9 windows: a slice centre exactly on 17.0027 j opens window j and
    never closes window j - 1 (O13's (a, b] moves it); slab x = z - z_lo
    is another set (O13)."""
    a, b = 3 * LAYER - 0.25, 3 * LAYER + 0.25
    z = np.concatenate([np.linspace(-5.0, a, 120), np.linspace(b, 10 * LAYER + 3.0, 300)])
    c = 0.5 * (z[:-1] + z[1:])
    k = 119                                  # the slice [a, b]
    assert c[k] == 3 * LAYER                 # its centre exactly on the layer edge
    w = msre_windows(z)
    assert len(w) == 11 and w[-1] == (z[0], z[-1])
    assert w[3][0] == a and w[2][1] == a     # opens window 3, closes window 2 before it
    alt = (float(z[np.flatnonzero(c <= 3 * LAYER)[-1] + 1]))   # (a, b] would end W2 at b
    assert alt == b != w[2][1]
    for i in range(10):
        assert w[i][0] in z and w[i][1] in z
    x = msre_windows(z - z[0])
    assert x[0] != w[0]


def test_nearest_cell_and_searchsorted_off_by_one():
    """The source cell is the nearest centre (O3: searchsorted without -1
    lands one cell up on the left half)."""
    centres = np.arange(10) + 0.5
    assert nearest_cell(centres, 3.2) == 3 and nearest_cell(centres, 3.9) == 3
    assert nearest_cell(centres, 4.1) == 4
    assert int(np.searchsorted(centres, 3.2)) == 3 and int(np.searchsorted(centres, 3.9)) == 4


def test_group_errors_not_pooled_and_order_sign():
    """D11 per group: a small thermal response with a 1e-2 error is hidden
    by a pooled max over groups (C5); the order is log2(e4/e8) > 0 when the
    error falls (O16 flips its sign); e(8) < e(4) is strict (O23)."""
    R = np.array([[100.0, 50.0], [1.0, 0.5]])
    K = R.copy()
    K[1, 0] += 1e-2
    e = group_errors(K, R)
    assert e[0] == 0.0 and e[1] == pytest.approx(1e-2, rel=1e-12)
    assert float(np.abs(K - R).max() / np.abs(R).max()) == pytest.approx(1e-4)
    assert order(4e-3, 1e-3) == 2.0 and math.log2(1e-3 / 4e-3) == -2.0
    e8, e4 = 1e-3, 1e-3
    assert not (e8 < e4) and (e8 <= e4)


def test_m10_grid_and_k3_scope():
    """M10: omega = 10^(-2 + k/40), k = 0..120 (121 points, 0.01 to 10 rad/s;
    O15's k = 0..119 and 10^(-2 + k/4) differ). K3's ratio is per detector over
    the absorption modes (O12: all modes or pooled detectors give other
    numbers on a designed kernel)."""
    g = m10_grid()
    assert g.size == 121 and g[0] == 0.01 and g[-1] == pytest.approx(10.0, rel=1e-15)
    assert g[40] == pytest.approx(0.1, rel=1e-15) and g[80] == 1.0
    Kf = np.array([[1.0, 10.0, 5.0], [2.0, 1.0, 1.0]], complex)
    Ka = Kf + np.array([[2.0 ** -50, 0.0, 2.0 ** -40], [2.0 ** -49, 0.0, 0.0]])
    ab = [True, True, False]
    r = k3_ratio(Kf, Ka, 1.0, ab)
    assert np.allclose(r, [0.4, 4.0], rtol=1e-12)
    pooled_det = np.abs(Kf - Ka)[:, ab].max() / (EPS * np.abs(Kf)[:, ab].max())
    all_modes = (np.abs(Kf - Ka).max(axis=1) / (EPS * np.abs(Kf).max(axis=1))).max()
    assert pooled_det != pytest.approx(r.max()) and all_modes != pytest.approx(r.max())


# ------------------------------------------------------------------ the exact reference itself
SMALL_FAM = [dict(beta=[0.0021, 0.0026], chi=[1.0, 0.0], **{'lambda': 0.0124}),
             dict(beta=[0.0011, 0.0014], chi=[0.9, 0.1], **{'lambda': 0.3})]


def _small(s: float = 1.0) -> tuple[dict, dict, list]:
    """A 3-region, 2-group slab (reflector | core | reflector, D != 1,
    region scatter), its coefficient dict and flowing media / regions."""
    layers = [(0.0, 15.0, dict(D=[1.6, 0.45], v=[1.0e7, 2.2e5], sigma_a=[0.002, 0.03],
                               nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 0.0], [0.021, 0.0]],
                               chi_prompt=[1.0, 0.0])),
              (15.0, 45.0, dict(D=[1.4, 0.38], v=[1.0e7, 2.2e5], sigma_a=[0.009, 0.08],
                                nu_sigma_f=[0.006, 0.13], scatter=[[0.0, 0.001], [0.017, 0.0]],
                                chi_prompt=[0.97, 0.03])),
              (45.0, 60.0, dict(D=[1.7, 0.5], v=[1.0e7, 2.2e5], sigma_a=[0.001, 0.02],
                                nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 0.0], [0.025, 0.0]],
                                chi_prompt=[1.0, 0.0]))]
    c = dict(D=np.array([m['D'] for _, _, m in layers]), v=np.array([m['v'] for _, _, m in layers]),
             sa=np.array([m['sigma_a'] for _, _, m in layers]),
             ns=np.array([m['nu_sigma_f'] for _, _, m in layers]),
             S=np.array([m['scatter'] for _, _, m in layers]),
             chi=np.array([m['chi_prompt'] for _, _, m in layers]),
             beta=np.array([f['beta'] for f in SMALL_FAM]),
             chid=np.array([f['chi'] for f in SMALL_FAM]),
             lam=np.array([f['lambda'] for f in SMALL_FAM]),
             x=np.array([0.0, 15.0, 45.0, 60.0]))

    def med(m):
        return dict(m, nu_sigma_f=[s * y for y in m['nu_sigma_f']], u=40.0)
    regions = [dict(x0=a, x1=b, medium=med(m)) for a, b, m in layers]
    return c, med(layers[1][2]), regions


@pytest.mark.parametrize('omega', [0.0, 3.0, 300.0])
@pytest.mark.parametrize('g', [0, 1])
def test_exact_reference_matches_point_source_response_small(omega, g):
    """This module's multiple-shooting response equals the card's
    flowing.point_source_response (a source problem at any criticality) on
    a small loop system with D != 1, within 1e-9 per response group."""
    s, u, tau = 3.1, 40.0, 7.0
    c, root, regions = _small(s)
    xs = np.linspace(0.5, 59.5, 60)
    x0 = 22.25
    mine = exact_response(c, s, omega, u, tau, xs, [(x0, g)])[0]
    card = flowing.point_source_response(root, SMALL_FAM, 60.0, tau, 1.0, xs, x0, omega,
                                         group=g, regions=regions, left='zero_flux',
                                         right='zero_flux')['phi']
    for h in (0, 1):
        assert rel(mine[h], card[h]) <= 1e-9, (omega, g, h)


def test_exact_det_root_is_the_fv_limit_small():
    """The det-sign root s of the small loop system lies within the FV
    lambda-mode's Richardson value of 1/k_FV (m = 4, 8 cells per cm) to
    2e-6, and det changes sign there (the fundamental's bracket)."""
    c, root, regions = _small(1.0)
    u, tau = 40.0, 7.0
    inv = {}
    for m in (4, 8):
        n = int(60 * m)
        w = np.full(n, 1.0 / m)
        mesh = Mesh1D(np.cumsum(w) - 0.5 * w, w, length=60.0)
        reg = np.searchsorted(c['x'], mesh.cell_centers, side='right') - 1
        st = sg.lambda_mode(mesh, c['D'][reg].T, c['v'][reg].T, c['sa'][reg].T, c['ns'][reg].T,
                            SMALL_FAM, u=u, scatter=c['S'][reg].transpose(1, 2, 0),
                            chi_prompt=c['chi'][reg].T, groups=2, left='zero_flux',
                            right='zero_flux', loop_time_s=tau, return_fraction=1.0)
        inv[m] = 1.0 / st.k
    est = richardson(inv[4], inv[8])
    s = bisect_root(c, u, tau, est * (1 - 1e-3), est * (1 + 1e-3))
    assert abs(est - s) <= 2e-6 * s
    nodes = steady_nodes(c)
    assert det_sign(c, s * (1 - 1e-9), u, tau, nodes) != det_sign(c, s * (1 + 1e-9), u, tau, nodes)


# ================================================================== the record
@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs directory holding the P6d record: MSRNOISE_WP2_P6D_RUNS if
    set, else 00runs of this checkout or of the main worktree of a linked
    one (git rev-parse --git-common-dir, without any GIT_* variable)."""
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT / '00runs']
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT / common).resolve().parent
                cands.append(main / '00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if (readable_file(c / P6D_REL / 'tree.sha256') and readable_dir(c / P6D_REL)
                and readable_file(c / P6B_REL / 'tree.sha256')):
            return c
    return None


def _need_file(path: Path) -> Path:
    if not readable_file(path):
        pytest.skip(f'{path} is absent or unreadable')
    return path


def _root() -> Path:
    root = _runs_root()
    if root is None:
        pytest.skip('the P6d run of record (00runs/wp2_surrogate/2026-11-12/p6d) or its P6b '
                    'input is absent')
    return root


@pytest.fixture(scope='module')
def p6d() -> Path:
    return _root() / P6D_REL


@pytest.fixture(scope='module')
def p6b() -> Path:
    return _root() / P6B_REL


@pytest.fixture(scope='module')
def s1() -> Path:
    d = _root() / S1_REL
    if not (readable_dir(d) and readable_file(d / 'tree.sha256')):
        pytest.skip(f'{d} (supplement s1 of the P6d record) is absent or unreadable')
    return d


@lru_cache(maxsize=None)
def _json(path: str) -> dict:
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=None)
def _npz(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def J(p: Path) -> dict:
    return _json(str(_need_file(p)))


def N(p: Path) -> dict:
    return _npz(str(_need_file(p)))


def rd(p6d: Path, part: str) -> dict:
    return J(p6d / 'readings' / f'{part}.json')


def _tree_list(d: Path) -> dict:
    out = {}
    for ln in _need_file(d / 'tree.sha256').read_text().splitlines():
        h, _, name = ln.partition('  ')
        assert name.startswith('./') and len(h) == 64
        out[name[2:]] = h
    return out


@lru_cache(maxsize=None)
def _read_set(path: str):
    return sg.read(path)


@lru_cache(maxsize=None)
def base_set(struct: str = 'casmo-2'):
    return _read_set(str(_root() / P6B_REL / 'export_record' / f'surrogate_z_{struct}'))


@lru_cache(maxsize=None)
def plane_set(struct: str = 'casmo-2'):
    """This module's plane set: with_plane_homogenization of P6b's record Z
    set and plane file (P4c3 Q8 read "fixed": the primary set, OQ-60)."""
    return sg.with_plane_homogenization(base_set(struct), _root() / P6B_REL / 'export_record'
                                        / 'plane' / 'plane.npz')


def the_set(route: str, struct: str):
    return plane_set(struct) if route == 'plane' else base_set(struct)


@lru_cache(maxsize=None)
def static(route: str, struct: str, m: int):
    return sg.static_state(the_set(route, struct), m)


@lru_cache(maxsize=None)
def flowing_st(route: str, struct: str, m: int, variant: str = 'primary'):
    s_ = the_set(route, struct)
    u, tau = flow_map(s_.slab_length, variant)
    return sg.flowing_state(s_, m, u=u, loop_time_s=tau)


@lru_cache(maxsize=None)
def seed_z(seed: int):
    return _read_set(str(_root() / P6B_REL / f'export_{seed}' / 'surrogate_z_casmo-2'))


@lru_cache(maxsize=None)
def seed_plane_record(seed: int):
    return _read_set(str(_root() / P6D_REL / 'plane_sets' / f'z_casmo-2_{seed}'))


def k_ce(p6b: Path) -> float:
    return float(N(p6b / 'export_record' / 'ce_reference.npz')['k_combined'][0])


# ------------------------------------------------------------------ binding
def test_tree_bound_by_its_sha256_list(p6d):
    """The list (38 files, digest pinned) verifies file by file; the tree
    holds 52 files, the other 14 the list, the run manifest and the twelve
    kernel and plane-set manifests (completion markers, each checked below
    against its npz); the driver files carry their sha256 (bound, not read),
    the summary its pinned sha256, and the manifest its pinned sha256 and
    the list's."""
    tree = _tree_list(p6d)
    assert len(tree) == TREE_FILES
    assert sha256(p6d / 'tree.sha256') == TREE_LIST_SHA256
    for name, h in tree.items():
        assert sha256(p6d / name) == h, name
    on_disk = set()
    for dp, _dn, fn in os.walk(p6d):
        on_disk |= {(Path(dp) / f).relative_to(p6d).as_posix() for f in fn}
    unlisted = on_disk - set(tree)
    assert len(on_disk) == TREE_ALL_FILES and len(unlisted) == 14
    assert {'tree.sha256', 'manifest.json'} <= unlisted
    assert all(Path(x).name == 'manifest.json' for x in unlisted - {'tree.sha256'})
    assert sha256(p6d / 'manifest.json') == MANIFEST_SHA256
    for name, h in DRIVER.items():
        assert tree[name] == h, name
    sums = dict(reversed(ln.split('  ')) for ln in
                (p6d / 'driver' / 'SHA256SUMS').read_text().splitlines())
    assert {f'driver/{k}': v for k, v in sums.items()} == DRIVER
    assert tree['readings/summary.json'] == SUMMARY_SHA256
    man = J(p6d / 'manifest.json')
    assert man['tree_sha256_list_sha256'] == TREE_LIST_SHA256
    assert man['summary_sha256'] == SUMMARY_SHA256
    assert man['stop_for_owner'] == [] and not any(man['stops'].values())


def test_artifact_manifests_and_parts(p6d):
    """Every plane-set and kernel manifest names its npz's sha256 (the list's
    entry); the summary's parts sha256 are the parts'; every part ran on
    709efce with a clean src, the pinned surrogate.py and flowing.py, six
    threads and the driver recorded in SHA256SUMS; the exit codes are 0."""
    tree = _tree_list(p6d)
    for d in sorted((p6d / 'plane_sets').iterdir()):
        m = J(d / 'manifest.json')
        assert m['surrogate_sha256'] == tree[f'plane_sets/{d.name}/surrogate.npz']
    for d in sorted((p6d / 'kernels').iterdir()):
        m = J(d / 'manifest.json')
        assert m['kernel_sha256'] == tree[f'kernels/{d.name}/kernel.npz'] == KERNEL_SHA[d.name]
    summ = rd(p6d, 'summary')
    for part, h in summ['parts_sha256'].items():
        assert tree[f'readings/{part}.json'] == h, part
    for part in ('m0', 'static', 'flow', 'm7', 'm8_native', 'm8_haswell', 'kernels', 'summary'):
        pv = rd(p6d, part)['provenance']
        assert pv['driver_sha256'] == DRIVER['driver/p6d_driver.py'], part
        assert pv['surrogate_sha256'] == CODE_SHA256['surrogate'], part
        assert pv['flowing_sha256'] == CODE_SHA256['flowing'], part
        assert pv['git']['head'] == HEAD and pv['git']['src_dirty'] is False, part
        assert pv['host'] == 'owl', part
        assert all(pv['threads'][k] == '6' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                       'MKL_NUM_THREADS')), part
        want = 'Haswell' if part == 'm8_haswell' else None
        assert pv['threads']['OPENBLAS_CORETYPE'] == want, part
    ex = (p6d / 'readings' / 'exits.txt').read_text().split('\n')
    rows = [r.split() for r in ex if r.strip()]
    assert len(rows) == 8 and all(r[-1] == '0' for r in rows)


def test_code_under_test_is_the_record_code():
    """The worktree's surrogate.py and flowing.py are the record's (709efce)
    or a reviewed successor that leaves the re-derivations below unchanged
    (CODE_UNDER_TEST_SHA256): the re-derivations run the code of record."""
    src = ROOT / 'src' / 'msrnoise'
    for name in ('surrogate', 'flowing'):
        got = sha256(src / f'{name}.py')
        assert got in CODE_UNDER_TEST_SHA256[name], (name, got)


# ------------------------------------------------------------------ M0
def test_m0_inputs(p6d, p6b):
    """M0: the P6b tree (digest and manifest pinned) verifies for every input
    read here; the three plane sets are with_plane_homogenization of P6b's
    record Z sets and plane file, sha256 equal to the record's and to its
    read() copies; m0.json carries the same digests, the slab (188 slices,
    z -89.814 to 283.2485, L 373.0625) and the unresolved counts of the
    sets' provenance."""
    tree = _tree_list(p6b)
    assert sha256(p6b / 'tree.sha256') == P6B_TREE_SHA256
    assert sha256(p6b / 'manifest.json') == P6B_MANIFEST_SHA256
    used = ['export_record/plane/plane.npz', 'export_record/ce_reference.npz'] + \
        [f'export_record/surrogate_z_{s}/surrogate.npz' for s in PLANE_SHA] + \
        [f'export_{s}/surrogate_z_casmo-2/surrogate.npz' for s in SEEDS] + \
        [f'export_{s}/plane/plane.npz' for s in SEEDS]
    for name in used:
        assert sha256(p6b / name) == tree[name], name
    m0 = rd(p6d, 'm0')
    assert m0['pass_'] is True
    assert m0['p6b']['manifest_sha256'] == P6B_MANIFEST_SHA256
    assert m0['p6b']['tree_list_sha256'] == P6B_TREE_SHA256 and m0['p6b']['mismatches'] == []
    assert m0['plane_npz_sha256'] == tree['export_record/plane/plane.npz']
    for struct, h in PLANE_SHA.items():
        ps = plane_set(struct)
        assert ps.sha256 == h == m0['plane_sets'][struct]['plane_set_sha256']
        assert _read_set(str(p6d / 'plane_sets' / f'z_{struct}')).sha256 == h
        assert base_set(struct).sha256 == BASE_SHA[struct] == m0['plane_sets'][struct]['base_sha256']
        assert ps.n_regions == N_REG and ps.slab_length == L_CM and ps.z_edges_cm[0] == Z_LO
        pl = ps.provenance['plane']
        un = [list(map(int, x)) for x in pl['unresolved_mesh_slices']] \
            if 'unresolved_mesh_slices' in pl else None
        rec = m0['plane_sets'][struct]
        assert rec['n_regions'] == N_REG and rec['slab_length'] == L_CM
        if un is not None:
            assert un == rec['unresolved_mesh_slices']
        assert rec['unresolved_counts'] == [len(x) for x in rec['unresolved_mesh_slices']]
    assert m0['plane_sets']['casmo-2']['unresolved_counts'] == [16, 69]


# ------------------------------------------------------------------ M1
def _slice_sums(st, w, R):
    return np.bincount(np.asarray(st.region), weights=w, minlength=R)


def my_static_quantities(s_, st, kce, fission_ce) -> dict:
    """S4/Q4 quantities of one state against the CE run (this module's)."""
    R, G = s_.n_regions, s_.groups
    dx = np.asarray(st.mesh.cell_widths)
    ns = np.asarray(st.problem['nu_sigma_f'])
    F = _slice_sums(st, (ns * st.phi0).sum(axis=0) * dx, R)
    P = F.sum()
    Phi = np.stack([_slice_sums(st, st.phi0[g] * dx, R) for g in range(G)], axis=1)
    prod_ce = float((s_.nu_sigma_f * s_.flux).sum())
    phi_ce = s_.flux / prod_ce
    fce = np.asarray(fission_ce, float) / np.sum(fission_ce)
    region = np.asarray(st.region)
    a = np.flatnonzero(region[1:] != region[:-1])
    b = a + 1
    Dc = np.asarray(st.problem['D'])
    Df = 2 * Dc[:, a] * Dc[:, b] / (Dc[:, a] + Dc[:, b])
    Jfv = -Df * (st.phi0[:, b] / P - st.phi0[:, a] / P) / (0.5 * (dx[a] + dx[b]))[None, :]
    Jce = (s_.axial_current[1:-1] / prod_ce).T
    return dict(
        k=st.k, drho=drho_pcm(kce, st.k), e_F=rel(F / P, fce),
        e_phi=[rel(Phi[:, g] / P, phi_ce[:, g]) for g in range(G)],
        e_phi_shape=[rel(Phi[:, g] / Phi[:, g].sum(), s_.flux[:, g] / s_.flux[:, g].sum())
                     for g in range(G)],
        e_J_fv=[rel(Jfv[g], Jce[g]) for g in range(G)],
        sum_abs_ratio=[float(np.abs(Jfv[g]).sum() / np.abs(Jce[g]).sum()) for g in range(G)])


def my_fick_and_balance(s_, kce) -> dict:
    """S4's e_J (Fick's law with the CE slice fluxes, the FV's harmonic face
    D, against the CE axial currents) and the per-slice balance residual of
    the CE quantities over the removal rate (the solvers' sigma_a)."""
    dz = np.diff(s_.z_edges_cm)
    phi = s_.flux / dz[:, None]
    D = s_.D
    Df = 2 * D[:-1] * D[1:] / (D[:-1] + D[1:])
    Jf = -Df * (phi[1:] - phi[:-1]) / (0.5 * (dz[:-1] + dz[1:]))[:, None]
    Jce = s_.axial_current[1:-1]
    G = s_.groups
    e_J = [rel(Jf[:, g], Jce[:, g]) for g in range(G)]
    S, fl = s_.scatter, s_.flux                    # (R, to, from)
    sa = np.array(s_.sigma_a) + (0 if s_.transverse_leakage is None else s_.transverse_leakage)
    res = np.empty_like(fl)
    rem = np.empty_like(fl)
    bh = s_.beta.sum(axis=0)
    for g in range(G):
        out = sum(S[:, h, g] for h in range(G) if h != g)
        inn = sum(S[:, g, h] * fl[:, h] for h in range(G) if h != g)
        births = sum((s_.chi_prompt[:, g] * (1 - bh[h])
                      + (s_.chi_delayed[:, g] * s_.beta[:, h]).sum()) * s_.nu_sigma_f[:, h] * fl[:, h]
                     for h in range(G))
        rem[:, g] = (sa[:, g] + out) * fl[:, g]
        res[:, g] = (s_.axial_current[1:, g] - s_.axial_current[:-1, g]) + rem[:, g] - inn \
            - births / kce
    relr = np.where(rem > 0, res / np.where(rem > 0, rem, 1.0), np.nan)
    return dict(e_J=e_J, max_rel=[float(np.nanmax(np.abs(relr[:, g]))) for g in range(G)],
                sum_res=float(res.sum()), per_slice=res.sum(axis=1))


@pytest.mark.parametrize('route,struct', [('plane', 'casmo-2'), ('plane', 'casmo-4'),
                                          ('plane', 'casmo-8'), ('record', 'casmo-2'),
                                          ('record', 'casmo-4'), ('record', 'casmo-8')])
def test_m1_static_quantities(p6d, p6b, route, struct):
    """M1 (S4 and Q4 quantities, m = 2, 4, 8): k_FV of static_state at the
    stagnant limit, Delta rho against P6b's k_combined[0] (O19), its
    Richardson value (4 d8 - d4)/3 (O5) and observed order, e_F against the
    CE fission production (unit totals), e_phi and its shape, e_J_fv and
    the FV/CE current sums, S4's Fick e_J and the per-slice balance, each
    within 1e-9 of this module's (k bit for bit)."""
    kce = k_ce(p6b)
    assert kce == PIN['k_ce']
    r = rd(p6d, 'static')['routes'][route][struct]
    s_ = the_set(route, struct)
    assert r['surrogate_sha256'] == s_.sha256 and r['k_ce'] == kce
    fce = N(p6b / 'export_record' / 'ce_reference.npz')['z_fission_production'][:N_REG]
    inv = {}
    for m in (2, 4, 8):
        st = static(route, struct, m)
        q = my_static_quantities(s_, st, kce, fce)
        got = r['states'][str(m)]
        assert got['k_fv'] == q['k'], m
        inv[m] = 1.0 / q['k']
        assert close(got['delta_rho_pcm'], q['drho'], 1e-12)
        assert close(got['e_F'], q['e_F'])
        for key in ('e_phi', 'e_phi_shape', 'e_J_fv'):
            assert close(got[key], q[key]), (m, key)
        assert close(got['sum_abs_ratio_fv_over_ce'], q['sum_abs_ratio'])
        assert got['max_e_J_fv'] == pytest.approx(max(q['e_J_fv']), rel=RTOL)
        assert got['second_to_first_ratio'] == st.record['second_to_first_ratio']
    rich = r['richardson']
    assert rich['pair'] == [4, 8] and rich['order_assumed'] == 2
    inv_inf = richardson(inv[4], inv[8])
    assert close(rich['inv_k_inf'], inv_inf, 1e-14)
    assert close(rich['delta_rho_inf_pcm'], 1e5 * (1 / kce - inv_inf), 1e-12)
    assert close(rich['observed_order'],
                 math.log2(abs(inv[2] - inv[4]) / abs(inv[4] - inv[8])), 1e-9)
    assert rich['observed_order'] > 1.9
    fb = my_fick_and_balance(s_, kce)
    assert close(r['e_J_fick_S4'], fb['e_J'])
    assert close(r['balance']['max_abs_relative_per_group'], fb['max_rel'])
    assert close(r['balance']['sum_residual'], fb['sum_res'], 1e-8)
    if 'per_slice_residual_sum_over_groups' in r['balance']:
        assert close(r['balance']['per_slice_residual_sum_over_groups'], fb['per_slice'], 1e-8)
    want_rule = 'transverse_leakage' if route == 'plane' else 'no transverse_leakage member'
    assert want_rule in r['balance']['removal_rule']


def test_m1_reading_of_the_case_of_record(p6d, p6b):
    """M1's case of record is the plane set (Q8 "fixed", OQ-60; O10 would
    give the record route's +3357.7 pcm) at m = 8: Delta rho_FV -359.606 pcm
    (|.| <= 500: "adequate"; Richardson -359.663), e_F 3.10 % ("adequate");
    max e_J_fv 0.183; the other route reported; R4(b)''s Delta rho_L and
    R4(a2)'s Delta rho_vac beside it as P6b's readings; no stop."""
    kce = k_ce(p6b)
    st = static('plane', 'casmo-2', 8)
    d8 = drho_pcm(kce, st.k)
    assert d8 == PIN['drho_FV8']
    fce = N(p6b / 'export_record' / 'ce_reference.npz')['z_fission_production'][:N_REG]
    q = my_static_quantities(plane_set(), st, kce, fce)
    m1 = rd(p6d, 'static')['M1_reading']
    assert m1['case'] == 'plane set CASMO-2, m = 8'
    assert m1['delta_rho_FV_pcm'] == d8
    inv = richardson(1 / static('plane', 'casmo-2', 4).k, 1 / st.k)
    assert close(m1['delta_rho_FV_richardson_pcm'], 1e5 * (1 / kce - inv), 1e-12)
    assert close(m1['e_F'], q['e_F']) and close(q['e_F'], PIN['e_F8'])
    assert m1['delta_rho_reading'] == m1_rho_reading(d8) == 'adequate'
    assert m1['e_F_reading'] == m1_ef_reading(q['e_F']) == 'adequate'
    assert close(m1['max_e_J_fv'], max(q['e_J_fv']))
    other = drho_pcm(kce, static('record', 'casmo-2', 8).k)
    assert m1['other_route_m8'] == other == PIN['drho_record8']
    assert abs(other - d8) > 3000.0                                    # O10
    assert rd(p6d, 'static')['M1_stop'] is False
    n = J(p6b / 'readings' / 'n_readings.json')
    beside = rd(p6d, 'static')['beside']
    assert json.dumps(n).count(repr(beside['delta_rho_L_pcm'])) >= 1
    assert json.dumps(n).count(repr(beside['delta_rho_vac'][0]['drho_pcm'])) >= 1
    assert beside['delta_rho_L_pcm'] == 10.880060261902674
    assert beside['delta_rho_vac'][0]['face'] == 0


# ------------------------------------------------------------------ M2 and the per-replica sets
def my_seed_plane_arrays(p6b: Path, seed: int) -> dict:
    """Q7: the replica's plane set from its own Z set, its own plane moments
    (D_J, Sigma_L of export_<seed>/plane) and the pooled unresolved mask of
    the record plane file: D = the Z set's D where the pooled mask holds,
    D_J elsewhere; transverse_leakage = the replica's Sigma_L."""
    z = seed_z(seed)
    own = N(p6b / f'export_{seed}' / 'plane' / 'plane.npz')
    pooled = N(p6b / 'export_record' / 'plane' / 'plane.npz')['CASMO-2__unresolved']
    R = z.n_regions
    mask = np.asarray(pooled[:R], dtype=bool)
    D = np.where(mask, z.D, own['CASMO-2__D_J'])
    return dict(D=D, TL=own['CASMO-2__Sigma_L'], mask=mask,
                own_mask=np.asarray(own['CASMO-2__unresolved'], bool))


@pytest.mark.parametrize('seed', SEEDS)
def test_m2_seed_plane_sets_are_q7(p6d, p6b, seed):
    """The record's per-replica plane set equals this module's Q7
    construction bit for bit (D, transverse_leakage; every other array the
    replica's Z set), on the replica's own kept range (z edges equal to the
    record set's first R + 1); the replica's own mask differs from the
    pooled one (O25 would change D on those slices)."""
    rec = seed_plane_record(seed)
    z = seed_z(seed)
    my = my_seed_plane_arrays(p6b, seed)
    assert rec.n_regions == z.n_regions and rec.slab_length == SEED_L[seed]
    assert np.array_equal(rec.z_edges_cm, z.z_edges_cm)
    assert np.array_equal(z.z_edges_cm, plane_set().z_edges_cm[:z.n_regions + 1])
    assert np.all(np.isfinite(my['D']))
    assert np.array_equal(rec.D, my['D'])
    assert np.array_equal(rec.transverse_leakage, my['TL'])
    for k in ('sigma_a', 'nu_sigma_f', 'scatter', 'chi_prompt', 'flux', 'beta', 'v'):
        assert np.array_equal(getattr(rec, k), getattr(z, k)), k
    alt = np.where(my['own_mask'], z.D, N(p6b / f'export_{seed}' / 'plane' / 'plane.npz')
                   ['CASMO-2__D_J'])
    assert not np.array_equal(alt, my['D'])                            # O25
    assert rec.provenance['plane']['pooled_plane_npz_sha256'] == \
        sha256(p6b / 'export_record' / 'plane' / 'plane.npz')


def test_m2_static_replica_spread(p6d):
    """M2 (S6 on the plane sets): se_rho = 1e5 sd(1/k_FV,r; ddof 1)/sqrt(5)
    over the five per-replica plane sets at m = 8 = 13.72 pcm <= 50 (pass;
    O9 changes it); the record route's per-replica Z sets 10.75 pcm
    reported. Each k bit for bit this module's static_state."""
    m2 = rd(p6d, 'static')['M2']
    kp = {s: sg.static_state(seed_plane_record(s), 8).k for s in SEEDS}
    kr = {s: sg.static_state(seed_z(s), 8).k for s in SEEDS}
    assert {int(k): v for k, v in m2['primary'].items()} == kp
    assert {int(k): v for k, v in m2['record'].items()} == kr
    se = replica_se([1e5 / kp[s] for s in SEEDS])
    assert close(m2['primary_se_pcm'], se, 1e-9) and close(se, PIN['M2_se'], 1e-9)
    assert close(m2['record_se_pcm_reported'], replica_se([1e5 / kr[s] for s in SEEDS]), 1e-9)
    assert se <= M2_SE and m2['pass_'] is True
    v = np.array([1e5 / kp[s] for s in SEEDS])
    assert abs(v.std(ddof=0) / math.sqrt(5) - se) > 1.0 and abs(v.std(ddof=1) - se) > 10.0  # O9


# ------------------------------------------------------------------ M3
CONFIGS = [('plane', 'casmo-2', 'primary'), ('plane', 'casmo-2', 'V-D'),
           ('plane', 'casmo-2', 'V-V'), ('plane', 'casmo-2', 'V-L+'),
           ('plane', 'casmo-2', 'V-L-'), ('plane', 'casmo-4', 'primary'),
           ('plane', 'casmo-8', 'primary'), ('record', 'casmo-2', 'primary')]


@pytest.mark.parametrize('route,struct,variant', CONFIGS)
def test_m3_flowing_states_pass_d8(p6d, route, struct, variant):
    """M3: flowing_state of the case of record and every variant (u and
    tau_L from this module's flow map, tau_L > 0) at m = 4 and 8: k_FV
    real and dominant (bit for bit the record's), phi0 and psi0 positive in
    every group and cell, the zero-flux face currents 2 D phi/dx of the
    right sign (computed here from phi0, equal to the record's), the second
    eigenvalue ratio recorded; the record's D8 checks all true (O20)."""
    s_ = the_set(route, struct)
    u, tau = flow_map(s_.slab_length, variant)
    c = rd(p6d, 'flow')['configs'][f'{route}|{struct}|{variant}']
    assert c['u_cm_s'] == u and c['tau_L_s'] == tau and tau > 0 and c['L_cm'] == L_CM
    assert c['surrogate_sha256'] == s_.sha256
    for m in (4, 8):
        st = flowing_st(route, struct, m, variant)
        d8 = c['meshes'][str(m)]['D8']
        assert d8['k'] == st.k and c['meshes'][str(m)]['k_flow'] == st.k
        assert c['meshes'][str(m)]['loop_time_s'] == tau
        assert c['meshes'][str(m)]['return_fraction'] == 1.0
        ev = np.asarray(st.eigenvalues)
        assert np.all(ev.imag == 0) if np.iscomplexobj(ev) else True
        assert abs(ev[0]) == st.k and abs(ev[1]) < abs(ev[0])
        assert d8['second_to_first_ratio'] == pytest.approx(abs(ev[1]) / abs(ev[0]), rel=1e-12)
        assert np.all(st.phi0 > 0) and np.all(st.psi0 > 0)
        dx = np.asarray(st.mesh.cell_widths)
        D = np.asarray(st.problem['D'])
        jl = 2 * D[:, 0] * st.phi0[:, 0] / dx[0]
        jr = -2 * D[:, -1] * st.phi0[:, -1] / dx[-1]
        assert np.all(jl > 0) and np.all(jr < 0)
        assert close(d8['face_current_left'], jl, 1e-12)
        assert close(d8['face_current_right'], jr, 1e-12)
        assert all(d8['checks'][k] is True for k in
                   ('real_dominant', 'flux_positive', 'adjoint_positive', 'slope_left_positive',
                    'slope_right_negative'))
        assert d8['pass_'] is True
    assert rd(p6d, 'flow')['M3']['pass_'] is True
    assert rd(p6d, 'flow')['M3']['tau_L_positive_all'] is True


# ------------------------------------------------------------------ M4
@pytest.mark.parametrize('route,struct,variant', CONFIGS)
def test_m4_circulation_loss_per_config(p6d, route, struct, variant):
    """M4: drho_s = 1e5 (1/k_flow - 1/k_static), the static companion the
    stagnant static_state (u = 1e-8, open inlet; C1 at u_c differs), the same
    set and m, at m = 4 and 8 and its Richardson value; reported per config."""
    c = rd(p6d, 'flow')['configs'][f'{route}|{struct}|{variant}']
    rep = rd(p6d, 'flow')['M4']['reported'][f'{route}|{struct}|{variant}']
    d = {}
    for m in (4, 8):
        kf, ks = flowing_st(route, struct, m, variant).k, static(route, struct, m).k
        assert c['meshes'][str(m)]['k_static'] == ks
        d[m] = drho_s(kf, ks)
        assert close(c['meshes'][str(m)]['drho_s_pcm'], d[m], 1e-12)
        assert d[m] > 0
    assert close(rep['drho_s_m4'], d[4], 1e-12) and close(rep['drho_s_m8'], d[8], 1e-12)
    assert close(rep['drho_s_richardson'], richardson(d[4], d[8]), 1e-12)
    assert close(c['drho_s_richardson_pcm'], richardson(d[4], d[8]), 1e-12)
    assert close(rep['ratio_minus_1_vs_212'], d[8] / DRHO_MSRE - 1, 1e-12)


def test_m4_case_of_record_and_its_mutants(p6d):
    """M4 on the case of record: 208.570 pcm at m = 8 (m = 4 208.563,
    Richardson 208.573), -1.62 % against 212 pcm ("consistent"), +2.74 %
    against DALTON's 203 (reported, O8). Mutants: the static companion at
    u_c (C1), tau_L = 25.2 s (C2), V-D's u as the primary (C3), the sign
    flipped (O4) and the Richardson direction (O5) each move it by more
    than 1 pcm."""
    m4 = rd(p6d, 'flow')['M4']
    kf = {m: flowing_st('plane', 'casmo-2', m).k for m in (4, 8)}
    ks = {m: static('plane', 'casmo-2', m).k for m in (4, 8)}
    assert ks[8] == PIN['k_static8'] and kf[8] == PIN['k_flow8']
    d = {m: drho_s(kf[m], ks[m]) for m in (4, 8)}
    assert m4['case'] == 'plane set CASMO-2, m = 8, primary map'
    assert m4['drho_s_pcm'] == d[8] == PIN['drho_s8'] and m4['drho_s_m4_pcm'] == d[4]
    assert close(m4['drho_s_richardson_pcm'], richardson(d[4], d[8]), 1e-12)
    x = d[8] / DRHO_MSRE - 1
    assert close(m4['ratio_minus_1_vs_212'], x, 1e-12) and m4['reading'] == m4_reading(x)
    assert m4['reading'] == 'consistent' and m4['replica']['pass_'] is True
    assert rd(p6d, 'flow')['M4_stop'] is False
    assert close(m4['ratio_minus_1_vs_dalton_203'], d[8] / DRHO_DALTON - 1, 1e-12)
    ps = plane_set()
    u, tau = flow_map(ps.slab_length)
    ks_uc = sg.static_state(ps, 8, u=u).k                                 # C1
    assert abs(drho_s(kf[8], ks_uc) - d[8]) > 1.0
    k_c2 = sg.flowing_state(ps, 8, u=u, loop_time_s=T_LOOP).k             # C2
    assert abs(drho_s(k_c2, ks[8]) - d[8]) > 1.0
    k_c3 = sg.flowing_state(ps, 8, u=U_VD, loop_time_s=T_LOOP - ps.slab_length / U_VD).k
    assert abs(drho_s(k_c3, ks[8]) - d[8]) > 1.0                          # C3
    assert abs(drho_s(ks[8], kf[8]) - d[8]) > 1.0                         # O4
    assert abs((4 * d[4] - d[8]) / 3 - m4['drho_s_richardson_pcm']) > 1e-3   # O5


def test_m4_replica_se_from_the_five_replica_sets(p6d):
    """M4's se: drho_s of each per-replica plane set at m = 8 and the primary
    u, each replica's own tau_L = 25.2 - L_s/u (O21: the record's tau_L is
    the reported form); se = sd(ddof 1)/sqrt(5) = 0.0169 pcm <= 10 (pass);
    C4 (an se from the record set alone) leaves no per-replica list."""
    rep = rd(p6d, 'flow')['M4']['replica']
    assert sorted(int(s) for s in rep['seeds']) == list(SEEDS)
    own, rtau = [], []
    for s in SEEDS:
        ps = seed_plane_record(s)
        L = ps.slab_length
        tau_own = T_LOOP - L / U_C
        ks = sg.static_state(ps, 8).k
        kf = sg.flowing_state(ps, 8, u=U_C, loop_time_s=tau_own).k
        kr = sg.flowing_state(ps, 8, u=U_C, loop_time_s=PIN['tau_L']).k
        got = rep['seeds'][str(s)]
        assert got['L_cm'] == L == SEED_L[s] and got['tau_L_own'] == tau_own
        assert got['k_static'] == ks and got['k_flow_own'] == kf and got['k_flow_record_tau'] == kr
        assert close(got['drho_s_own'], drho_s(kf, ks), 1e-12)
        assert close(got['drho_s_record_tau'], drho_s(kr, ks), 1e-12)
        own.append(drho_s(kf, ks))
        rtau.append(drho_s(kr, ks))
    se = replica_se(own)
    assert close(rep['se_pcm'], se, 1e-6) and close(se, PIN['M4_se'], 1e-6)
    assert close(rep['se_pcm_record_tau_reported'], replica_se(rtau), 1e-6)
    assert se <= M4_SE and rep['pass_'] is True
    assert abs(replica_se(rtau) - se) > 0.05                              # O21
    assert rd(p6d, 'flow')['M4_stop'] is False


# ------------------------------------------------------------------ M5
def test_m5_against_the_tfm(p6d):
    """M5: MSRE P8's C2 circulation loss (F2 drho_mean_pcm, 216.09 pcm; the
    file pinned, O18 names another case), drho_s / drho_TFM - 1 = -3.48 %
    ("the two models agree"), the common-cause label."""
    p8 = _root() / P8_REL
    assert sha256(_need_file(p8)) == P8_SHA256
    tfm = J(p8)['F2']['drho_mean_pcm']
    m5 = rd(p6d, 'flow')['M5']
    assert m5['available'] is True and m5['source_sha256'] == P8_SHA256
    assert m5['drho_TFM_pcm'] == tfm == PIN['drho_TFM'] and 'C2' in m5['drho_TFM_case']
    x = PIN['drho_s8'] / tfm - 1
    assert close(m5['ratio_minus_1'], x, 1e-12)
    assert m5['reading'] == m5_reading(x) == 'the two models agree'
    assert 'deck' in m5['label'] and 'nuclear data' in m5['label']


# ------------------------------------------------------------------ M6
@pytest.mark.parametrize('route,struct,variant', CONFIGS)
def test_m6_salt_free_share(p6d, route, struct, variant):
    """M6: the salt-free slices (nu_sigma_f = 0 in every group: 0-31 and
    144-187, 76 of 188; O6) and eta = sum lambda_i C_i dx over their cells /
    over every cell at the flowing state (O7), at m = 4 and 8 per config."""
    s_ = the_set(route, struct)
    free = salt_free(s_.nu_sigma_f)
    assert free == SALT_FREE
    c = rd(p6d, 'flow')['configs'][f'{route}|{struct}|{variant}']
    assert tuple(c['salt_free_slices']) == free and c['n_salt_free_slices'] == 76
    for m in (4, 8):
        st = flowing_st(route, struct, m, variant)
        e = eta(st.C0, s_.lambda_, st.mesh.cell_widths, st.region, free)
        assert close(c['meshes'][str(m)]['eta'], e, 1e-12)


def test_m6_reading_of_the_case_of_record(p6d):
    """M6 on the case of record: eta = 0.2140 > 1e-2: "stated, a bias of
    approximation (6m)" (no stop); O6's one-group rule or O7's variants
    give other values."""
    m6 = rd(p6d, 'flow')['M6']
    st = flowing_st('plane', 'casmo-2', 8)
    ps = plane_set()
    e = eta(st.C0, ps.lambda_, st.mesh.cell_widths, st.region, SALT_FREE)
    assert m6['eta'] == pytest.approx(e, rel=1e-12) and e == pytest.approx(PIN['eta'], rel=1e-12)
    assert m6['n_salt_free_slices'] == 76
    assert m6['reading'] == m6_reading(e) == 'stated, a bias of approximation (6m)'
    one = tuple(int(i) for i in np.flatnonzero(np.asarray(ps.nu_sigma_f)[:, 0] == 0))
    fueled = tuple(int(i) for i in np.flatnonzero(
        np.asarray(ps.fission_production) / np.sum(ps.fission_production) < 1e-3))
    assert fueled != SALT_FREE                                            # O6 (fueled share)
    assert abs(eta(st.C0, ps.lambda_, st.mesh.cell_widths, st.region, fueled) - e) > 1e-3
    if one != SALT_FREE:                                                  # O6 (one group)
        assert eta(st.C0, ps.lambda_, st.mesh.cell_widths, st.region, one) != e
    no_lam = eta(st.C0, np.ones_like(ps.lambda_), st.mesh.cell_widths, st.region, SALT_FREE)
    assert abs(no_lam - e) > 1e-3                                         # O7 (no lambda)
    # O7 without dx is equivalent here: every slice is 1.984375 cm, so dx is one constant
    assert np.all(np.asarray(st.mesh.cell_widths) == st.mesh.cell_widths[0])
    for key, v in m6['reported'].items():
        route, struct, variant = key.split('|')
        assert v == rd(p6d, 'flow')['configs'][key]['meshes']['8']['eta']


# ------------------------------------------------------------------ M7
@lru_cache(maxsize=None)
def m7_case():
    ps = plane_set()
    u, tau = flow_map(ps.slab_length)
    return ps, set_coeffs(ps), u, tau


def m7_sources(m: int) -> list:
    ps, _, u, _ = m7_case()
    ca = ps.cell_arrays(m, u)
    xc = np.asarray(ca['mesh'].cell_centers)
    out = []
    for z in Z_SOURCES:
        k = nearest_cell(xc, z - Z_LO)
        sl = int(ca['region'][k])
        assert 1 <= sl <= ps.n_regions - 2          # at least one slice inside the kept range
        out.append(dict(z=z, cell=k, slice=sl, x0=float(xc[k]), z_cell=float(xc[k] + Z_LO)))
    return out


@lru_cache(maxsize=None)
def m7_errors(m: int, omega: float, factor: str = 'own') -> dict:
    """{(z, g, h): e} at (m, omega): the FV with the loop on the critical
    system (nu_sigma_f / k_FV(m)) against this module's exact response on
    nu_sigma_f x s, s the record's (verified as the det root below) or, for
    factor '1/k8', reading 1's 1/k_FV(8) (O1). Also the pooled value per
    (z, g) under key (z, g, 'pooled') (C5)."""
    ps, c, u, tau = m7_case()
    st = flowing_st('plane', 'casmo-2', m)
    s = PIN['s'] if factor == 'own' else 1.0 / flowing_st('plane', 'casmo-2', 8).k
    src = m7_sources(m)
    xc = np.asarray(ps.cell_arrays(m, u)['mesh'].cell_centers)
    pairs = [(d['cell'], g) for d in src for g in (0, 1)]
    K = fv_box_responses(ps, st, m, omega, u, tau, pairs)
    R = exact_response(c, s, omega, u, tau, xc, [(xc[k], g) for k, g in pairs])
    out = {}
    for j, (d, g) in enumerate([(d, g) for d in src for g in (0, 1)]):
        e = group_errors(K[j], R[j])
        for h in (0, 1):
            out[(d['z'], g, h)] = e[h]
        out[(d['z'], g, 'pooled')] = float(np.abs(K[j] - R[j]).max() / np.abs(R[j]).max())
    return out


def record_errors(p6d) -> dict:
    out = {}
    for key, v in rd(p6d, 'm7')['errors'].items():
        m, w, z, g, h = key.split('|')
        out[(int(m), float(w), float(z), int(g), int(h))] = v
    return out


def _w(ws, w):
    hit = [x for x in ws if math.isclose(x, w, rel_tol=1e-14)]
    assert len(hit) == 1, (w, ws)
    return hit[0]


def test_m7_the_critical_factor_is_the_exact_root(p6d):
    """s (1.0148707833459854) is a root of this module's steady system: det
    changes sign between s (1 -+ 1e-10); reading 1's 1/k_FV(8) (6.0e-7
    below s, O1) is not: det there has the sign of s (1 - 1e-10). The FV's
    own Richardson value of 1/k_FV(4, 8) lies within 1e-7 of s (measured
    1.4e-8). The record's s is P6d's tau_L, u and L; the root slice is the
    one with the largest fission production (88)."""
    m7 = rd(p6d, 'm7')
    ps, c, u, tau = m7_case()
    assert m7['s'] == PIN['s'] and m7['u_cm_s'] == u and m7['tau_L_s'] == tau
    assert m7['L_cm'] == L_CM and m7['surrogate_sha256'] == ps.sha256
    nodes = steady_nodes(c)
    s = PIN['s']
    lo, hi = det_sign(c, s * (1 - 1e-10), u, tau, nodes), det_sign(c, s * (1 + 1e-10), u, tau, nodes)
    assert lo == -hi
    k8 = flowing_st('plane', 'casmo-2', 8).k
    k4 = flowing_st('plane', 'casmo-2', 4).k
    assert (1 / k8 - s) / s == pytest.approx(-5.98e-7, rel=1e-2)
    assert det_sign(c, 1 / k8, u, tau, nodes) == lo
    assert abs(richardson(1 / k4, 1 / k8) - s) <= 1e-7 * s
    assert m7['root_region'] == int(np.argmax(ps.fission_production)) == 88


def test_m7_source_cells(p6d):
    """The one-cell sources sit at the cell centres nearest deck z = -12,
    20, 85, 150, 182 cm on both meshes (slices 39, 55, 88, 120, 136), each
    inside the kept range (O3)."""
    m7 = rd(p6d, 'm7')
    for m in (4, 8):
        mine = m7_sources(m)
        got = m7['meshes'][str(m)]['sources']
        assert [(d['z'], d['cell'], d['slice']) for d in got] == \
            [(d['z'], d['cell'], d['slice']) for d in mine]
        assert close([d['x0'] for d in got], [d['x0'] for d in mine], 1e-15)
        assert m7['meshes'][str(m)]['n_cells'] == N_REG * m
        assert m7['meshes'][str(m)]['k_fv'] == flowing_st('plane', 'casmo-2', m).k
    assert [d['slice'] for d in m7_sources(8)] == [39, 55, 88, 120, 136]


@pytest.mark.parametrize('m,omega', [(8, 10.0), (8, 100.0), (8, 1000.0), (4, 10.0),
                                     (4, 100.0), (4, 1000.0), (8, 0.01)])
def test_m7_errors_rederived(p6d, m, omega):
    """M7's e per response group (each source, source group and response
    group) re-derived with this module's exact reference: within 1e-6 of
    the record's, every one <= 5e-3. C5: the pooled value differs from the
    thermal response's somewhere at this omega (larger fast scale hides it);
    O2 (a source of density 1 or dz) would scale every e to O(1)."""
    rec = record_errors(p6d)
    mine = m7_errors(m, omega)
    ws = sorted({k[1] for k in rec if k[0] == m})
    w = _w(ws, omega)
    n = 0
    for (z, g, h), e in mine.items():
        if h == 'pooled':
            continue
        assert rec[(m, w, z, g, h)] == pytest.approx(e, rel=RTOL_E), (z, g, h)
        assert e <= M7_E
        n += 1
    assert n == 20
    pooled_hides = [k for k in mine if k[2] == 'pooled'
                    and abs(mine[k] - mine[(k[0], k[1], 1)]) > 1e-2 * mine[(k[0], k[1], 1)]]
    if omega != 0.01:
        assert pooled_hides


def test_m7_reading_1_reference_is_not_the_record(p6d):
    """O1: with reading 1's reference (nu_sigma_f / k_FV(8)) the errors at
    0.01 and 10 rad/s differ from the record's by more than a factor 1.5
    (2.16e-3 against 1.62e-4 at 0.01 rad/s, source 182 cm)."""
    rec = record_errors(p6d)
    for omega in (0.01, 10.0):
        mine = m7_errors(8, omega, '1/k8')
        w = _w(sorted({k[1] for k in rec if k[0] == 8}), omega)
        worst = max(mine[(z, g, h)] / rec[(8, w, z, g, h)] for z in Z_SOURCES
                    for g in (0, 1) for h in (0, 1))
        assert worst > 1.5


def test_m7_gates_from_the_record_table(p6d):
    """M7 (a)-(c) recomputed from the record's 520 errors: m = 8 on
    Omega_DC + Omega_W (17 omegas), m = 4 on Omega_G only (9; O17 gates
    Omega_W); (a) max over Omega_G at m = 8 = 5.69e-4 <= 5e-3, at 1e3 rad/s,
    182 cm, source 0, response 1; (b) min over keys of log2(e4/e8) at 1e3
    rad/s = 1.850 >= 1.6 (O16); (c) e8 < e4 strictly on Omega_G, worst 0.277
    (O23 is equivalent on this record: no equality); the per-omega maxima,
    the orders at every Omega_G omega and the reported DC and below-10 rad/s
    maxima; M7 passes, no stop."""
    m7 = rd(p6d, 'm7')
    rec = record_errors(p6d)
    assert len(rec) == 520
    w8 = sorted({k[1] for k in rec if k[0] == 8})
    w4 = sorted({k[1] for k in rec if k[0] == 4})
    assert np.allclose(w8, sorted(OMEGA_DC + OMEGA_W), rtol=1e-15)
    assert np.allclose(w4, OMEGA_G, rtol=1e-15)
    keys = [(z, g, h) for z in Z_SOURCES for g in (0, 1) for h in (0, 1)]
    a = max((rec[(8, w, *k)], w, k) for w in w8 if w >= 10.0 - 1e-9 for k in keys)
    assert m7['a_e_max_omega_G_m8'] == a[0] == PIN['M7_a'] and a[0] <= M7_E
    assert m7['a_where'] == dict(omega=a[1], z=a[2][0], src_group=a[2][1], resp_group=a[2][2])
    orders = {w: {k: order(rec[(4, w, *k)], rec[(8, w, *k)]) for k in keys} for w in w4}
    b = min(orders[1000.0].values())
    assert m7['b_order_min_1e3'] == b == PIN['M7_b'] and b >= M7_ORDER
    for w in w4:
        for k, o in orders[w].items():
            got = m7['orders_all_omega_G'][repr(w)][f'{k[0]!r}|{k[1]}|{k[2]}']
            assert got == o
    ratios = [rec[(8, w, *k)] / rec[(4, w, *k)] for w in w4 for k in keys]
    assert all(r < 1.0 for r in ratios) and m7['c_worst_ratio_e8_over_e4'] == max(ratios)
    assert max(ratios) == PIN['M7_c']
    for w in w8:
        assert m7['e_max_m8_per_omega'][repr(w)] == max(rec[(8, w, *k)] for k in keys)
    for w in OMEGA_DC:
        assert m7['reported_e_max_omega_DC'][repr(w)] == max(rec[(8, w, *k)] for k in keys)
    assert m7['reported_e_max_omega_W_below_10'] == \
        max(rec[(8, w, *k)] for w in w8 if 1.0 - 1e-12 <= w < 10.0 for k in keys)
    assert m7['a_pass'] and m7['b_pass'] and m7['c_pass'] and m7['pass_'] is True
    assert m7['stop'] is False


def test_m7h_refusal_is_outside_the_reach(p6d):
    """M7h: the harmonic reference refused at every omega of Omega_P with
    its own ValueError (no positive-fundamental criticality root on the
    373 cm slab), each read "outside the reference's reach", none returned,
    pass true and no stop (C6); the call was on the critical regions
    (nu_sigma_f x s, O22) with the root slice of the largest fission."""
    m7 = rd(p6d, 'm7')
    h = m7['M7h']
    assert h['n_returned'] == 0 and h['pass_'] is True and m7['M7h_stop'] is False
    assert sorted(float(w) for w in h['omegas']) == list(OMEGA_P)
    for v in h['omegas'].values():
        assert v['refused'] is True and v['reading'] == "outside the reference's reach"
        assert v['error'].startswith('no positive-fundamental criticality root')
    assert 'nu_sigma_f x s' in h['rule'] and 'zero-flux' in h['rule']
    assert 'M7h' not in [k for k, v in rd(p6d, 'summary')['stops'].items() if v]


@full_only
def test_full_m7_all_errors_and_the_card_reference(p6d):
    """Opt-in: all 520 M7 errors re-derived within 1e-6; the card's
    flowing.point_source_response on nu_sigma_f x s equals this module's
    reference within 1e-10 at Omega_P (m = 8, every source and group)."""
    rec = record_errors(p6d)
    seen = 0
    for m in (4, 8):
        for w in sorted({k[1] for k in rec if k[0] == m}):
            mine = m7_errors(m, w)
            for (z, g, h), e in mine.items():
                if h != 'pooled':
                    assert rec[(m, w, z, g, h)] == pytest.approx(e, rel=RTOL_E), (m, w, z, g, h)
                    seen += 1
    assert seen == 520
    ps, c, u, tau = m7_case()
    s = PIN['s']
    regs = [dict(x0=q['x0'], x1=q['x1'],
                 medium=dict(q['medium'], nu_sigma_f=[s * y for y in q['medium']['nu_sigma_f']]))
            for q in ps.regions(u)]
    xc = np.asarray(ps.cell_arrays(8, u)['mesh'].cell_centers)
    for w in OMEGA_P:
        for d in m7_sources(8):
            for g in (0, 1):
                card = flowing.point_source_response(regs[0]['medium'], ps.precursors(),
                                                     ps.slab_length, tau, 1.0, xc, d['x0'], w,
                                                     group=g, regions=regs, left='zero_flux',
                                                     right='zero_flux')['phi']
                mine = exact_response(c, s, w, u, tau, xc, [(d['x0'], g)])[0]
                for h in (0, 1):
                    assert rel(mine[h], card[h]) <= 1e-10, (w, d['z'], g, h)


@full_only
def test_full_m7_critical_factor_by_bisection(p6d):
    """Opt-in: this module's det root, bisected to the last bit in s (1 -+
    1e-6), equals the record's s within 1e-12 relative (measured 3.6e-14)."""
    _, c, u, tau = m7_case()
    s = PIN['s']
    mine = bisect_root(c, u, tau, s * (1 - 1e-6), s * (1 + 1e-6))
    assert abs(mine - s) <= 1e-12 * s


@full_only
def test_full_m7h_one_call_refuses():
    """Opt-in (about 6 min): harmonic_reference_cell_averages on the critical
    regions (root slice 88, m = 8, the loop, zero-flux faces) at 1e3 rad/s
    raises its own ValueError, the record's message."""
    ps, _, u, tau = m7_case()
    s = PIN['s']
    regs = [dict(x0=q['x0'], x1=q['x1'],
                 medium=dict(q['medium'], nu_sigma_f=[s * y for y in q['medium']['nu_sigma_f']]))
            for q in ps.regions(u)]
    root = regs[88]['medium']
    with pytest.raises(ValueError, match='no positive-fundamental criticality root'):
        flowing.harmonic_reference_cell_averages(root, ps.precursors(),
                                                 ps.cell_arrays(8, u)['mesh'], 1000.0, tau, 1.0,
                                                 1.0, regions=regs, left='zero_flux',
                                                 right='zero_flux')


# ------------------------------------------------------------------ M8
def _modes(kernel_dir: Path) -> tuple:
    md = json.loads(str(N(kernel_dir / 'kernel.npz')['metadata']))
    return md['modes'], md['detectors']


def kappa_1(omega: float) -> float:
    """||A||_1 ||A^-1||_1 of the flowing block with the loop at m = 2 (dense)."""
    ps = plane_set()
    u, tau = flow_map(ps.slab_length)
    st = flowing_st('plane', 'casmo-2', 2)
    _, A = fv_block(ps, st, 2, omega, u, tau)
    Ad = np.asarray(A.todense())
    return float(np.abs(Ad).sum(axis=0).max() * np.abs(np.linalg.inv(Ad)).sum(axis=0).max())


@pytest.mark.parametrize('leg', ['native', 'haswell'])
def test_m8_k3_ratios_from_the_stored_kernels(p6d, leg):
    """M8 (K3 on the flowing operator at m = 2): per omega of Omega_DC and
    Omega_W and per detector, max over the absorption modes |K_f - K_a| over
    kappa_1 eps max |K_f| (the record's kappa_1) reproduces the record's
    ratio from the stored arrays; every ratio <= C = 10 on both kernels
    (native 1.59e-4, Haswell 1.52e-4); the fission modes reported apart
    (O12: pooled detectors or all modes give other values); the stored
    arrays bound by sha256; k_FV(m = 2) the flowing state's."""
    r = rd(p6d, f'm8_{leg}')
    z = N(p6d / 'readings' / f'm8_{leg}_K.npz')
    modes, _ = _modes(p6d / 'kernels' / 'casmo-2_m8_forward')
    ab = np.array([m['kind'] == 'absorption' for m in modes])
    fi = np.array([m['kind'] == 'fission' for m in modes])
    assert np.allclose(z['omega'], sorted(OMEGA_DC + OMEGA_W), rtol=1e-15)
    k2 = flowing_st('plane', 'casmo-2', 2).k        # this host's native kernel
    assert r['k_fv_m2'] == k2 if leg == 'native' else r['k_fv_m2'] == pytest.approx(k2, rel=1e-14)
    assert r['u_cm_s'] == U_C and r['tau_L_s'] == PIN['tau_L']
    worst, worst_fis, worst_pooled = 0.0, 0.0, 0.0
    for f, po in enumerate(r['per_omega']):
        assert po['omega'] == z['omega'][f]
        rat = k3_ratio(z['K_forward'][f], z['K_adjoint'][f], po['kappa_1'], ab).max()
        assert po['ratio_max'] == pytest.approx(rat, rel=1e-12)
        fr = k3_ratio(z['K_forward'][f], z['K_adjoint'][f], po['kappa_1'], fi).max()
        assert po['fission_ratio_max'] == pytest.approx(fr, rel=1e-12)
        d = np.abs(z['K_forward'][f] - z['K_adjoint'][f])[:, ab]
        worst_pooled = max(worst_pooled, d.max() / (po['kappa_1'] * EPS
                                                    * np.abs(z['K_forward'][f])[:, ab].max()))
        worst, worst_fis = max(worst, rat), max(worst_fis, fr)
        assert rat <= K3_C
    assert not math.isclose(max(worst, worst_fis), worst, rel_tol=1e-6)    # O12 (fission in)
    assert not math.isclose(worst_pooled, worst, rel_tol=1e-6)             # O12 (pooled)
    assert r['ratio_max'] == worst == PIN[f'M8_{leg}'] and r['pass_'] is True
    want = 'Haswell' if leg == 'haswell' else 'SkylakeX'
    assert rd(p6d, 'summary')['items']['M8'][leg]['blas'][0] == want


def test_m8_kappa_1_at_one_omega(p6d):
    """kappa_1 at 0.01 rad/s from this module's dense inverse of the flowing
    block with the loop (m = 2, 3008 unknowns) is the record's within 1e-6
    (O11: an infinity-norm, 7.6e8, or a block without the loop, 3.2e8,
    differ; at 100 rad/s the loop leaves kappa_1 unchanged to 15 digits)."""
    W = 0.01
    r = rd(p6d, 'm8_native')
    po = next(p for p in r['per_omega'] if p['omega'] == W)
    kap = kappa_1(W)
    assert po['kappa_1'] == pytest.approx(kap, rel=1e-6)
    ps = plane_set()
    u, tau = flow_map(ps.slab_length)
    st = flowing_st('plane', 'casmo-2', 2)
    _, A = fv_block(ps, st, 2, W, u, tau)
    Ad = np.asarray(A.todense())
    inf = float(np.abs(Ad).sum(axis=1).max() * np.abs(np.linalg.inv(Ad)).sum(axis=1).max())
    assert not math.isclose(inf, kap, rel_tol=1e-3)
    ca = ps.cell_arrays(2, u)
    A0 = np.asarray(flowing.coupled_block_arrays(
        ca['mesh'], ca['D'], ca['v'], ca['sigma_a'], np.asarray(ca['nu_sigma_f']) / st.k, u,
        ps.precursors(), W, None, 1.0, ca['scatter'], 'zero_flux', 'zero_flux',
        groups=2, chi_prompt=ca['chi_prompt']).todense())
    no_loop = float(np.abs(A0).sum(axis=0).max() * np.abs(np.linalg.inv(A0)).sum(axis=0).max())
    assert not math.isclose(no_loop, kap, rel_tol=1e-3)


def test_m8_routes_at_m8_reported(p6d):
    """Both routes written at m = 8: e(adjoint, forward) per (omega,
    detector) over the absorption modes from the two kernels of record =
    1.08e-11 (reported); the fission modes 1.47e-11."""
    kf = sg.read_kernel(p6d / 'kernels' / 'casmo-2_m8_forward')
    ka = sg.read_kernel(p6d / 'kernels' / 'casmo-2_m8_adjoint')
    ab = np.array([m['kind'] == 'absorption' for m in kf.modes])
    fi = ~ab
    rep = rd(p6d, 'kernels')['M8_m8_routes_reported']

    def e(mask):
        d = np.abs(ka.K - kf.K)[:, :, mask].max(axis=2)
        return (d / np.abs(kf.K)[:, :, mask].max(axis=2)).max(axis=1)
    assert close(rep['e_per_omega'], e(ab), 1e-9)
    assert rep['e_adjoint_vs_forward_max'] == pytest.approx(e(ab).max(), rel=1e-9)
    assert rep['fission_e_max'] == pytest.approx(e(fi).max(), rel=1e-9)


@full_only
def test_full_m8_both_routes_rederived(p6d):
    """Opt-in: this run's own K_f and K_a at m = 2 on all 17 omegas with
    this module's kappa_1: every ratio <= 10 (this host's kernel), and
    kappa_1 within 1e-6 of the record's at every omega."""
    r = rd(p6d, 'm8_native')
    ps = plane_set()
    st = flowing_st('plane', 'casmo-2', 2)
    w = [p['omega'] for p in r['per_omega']]
    win = msre_windows(ps.z_edges_cm)
    modes, dets = sg.default_modes(ps, win), sg.default_detectors(ps, win)
    kf = sg.noise_kernel(ps, st, modes, dets, w, route='forward').K
    ka = sg.noise_kernel(ps, st, modes, dets, w, route='adjoint').K
    ab = np.array([m.kind == 'absorption' for m in modes])
    for f, po in enumerate(r['per_omega']):
        kap = kappa_1(po['omega'])
        assert po['kappa_1'] == pytest.approx(kap, rel=1e-6)
        assert k3_ratio(kf[f], ka[f], kap, ab).max() <= K3_C


# ------------------------------------------------------------------ M9
def _plain(x):
    if isinstance(x, dict) or hasattr(x, 'items'):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


KERNELS = {'casmo-2_m8_forward': ('casmo-2', 'flow', 'forward'),
           'casmo-2_m8_adjoint': ('casmo-2', 'flow', 'adjoint'),
           'casmo-2_m8_static_forward': ('casmo-2', 'static', 'forward'),
           'casmo-8_m8_forward': ('casmo-8', 'flow', 'forward')}


@pytest.mark.parametrize('name', list(KERNELS))
def test_m9_kernels_of_record(p6d, name):
    """M9: each kernel of record reads back (read_kernel), sha256 pinned; D9
    with the MSRE windows (this module's half-open deck-z windows, O13):
    the modes and detectors are default_modes / default_detectors of those
    windows in order, omegas Omega_DC + Omega_W; the operator is the
    state's (u, loop, k_FV); recomputing noise_kernel at 0.01 and 10 rad/s
    gives the stored K within 1e-12 per detector."""
    struct, kind, route = KERNELS[name]
    k = sg.read_kernel(p6d / 'kernels' / name)
    assert k.sha256 == KERNEL_SHA[name] == rd(p6d, 'summary')['items']['M9']['kernels'][name]
    ps = plane_set(struct)
    win = msre_windows(ps.z_edges_cm)
    modes, dets = sg.default_modes(ps, win), sg.default_detectors(ps, win)
    assert [m['name'] for m in k.modes] == [m.name for m in modes]
    assert [d['name'] for d in k.detectors] == [d.name for d in dets]
    for got, want in zip(k.modes, modes):
        assert tuple(got['window_z_cm']) == want.window
    assert np.allclose(k.omega_rad_s, sorted(OMEGA_DC + OMEGA_W), rtol=1e-15)
    assert k.route == route and k.labels['surrogate_sha256'] == ps.sha256
    st = static('plane', struct, 8) if kind == 'static' else flowing_st('plane', struct, 8)
    op = k.labels['operator']
    assert op['k_fv'] == st.k and op['m'] == 8 and op['n_cells'] == N_REG * 8
    if kind == 'flow':
        assert op['inlet'] == 'loop' and op['loop_time_s'] == PIN['tau_L'] and op['u_cm_s'] == U_C
        assert op['return_fraction'] == 1.0
    else:
        assert op['inlet'] == 'open' and op['u_cm_s'] == U_STAGNANT
    idx = [int(np.argmin(np.abs(k.omega_rad_s - w))) for w in (0.01, 10.0)]
    mine = sg.noise_kernel(ps, st, modes, dets, [0.01, 10.0], route=route)
    for j, f in enumerate(idx):
        for d in range(len(dets)):
            assert rel(mine.K[j, d], k.K[f, d]) <= 1e-12, (name, j, d)
    assert np.array_equal(mine.R0, k.R0) or close(mine.R0, k.R0, 1e-14)


def test_m9_model_error_labels(p6d, p6b):
    """The kernels of record carry the stated model error of their own set:
    Delta rho_FV at m = 8 and its Richardson value, e_F, k_CE, Delta rho_L
    and Delta rho_vac beside, the D4' note, and the MSRE plane
    approximations ((6m) on the flowing kernels only). The three CASMO-2
    kernels also carry M1's readings and M4's circulation loss (drho_s,
    replica se, "consistent", the (6m) wording). The CASMO-8 kernel of p6d
    carries neither (REV-d45272f-01: M9 names "M4's reading as the stated
    model error"); that gap is asserted here and its fix, the p6d-s1
    kernel, in the tests after test_m9_casmo8_gap_in_p6d_and_fix_in_s1."""
    kce = k_ce(p6b)
    for name, (struct, kind, _) in KERNELS.items():
        k = sg.read_kernel(p6d / 'kernels' / name)
        me = _plain(k.labels['model_error'])
        st8, st4 = static('plane', struct, 8), static('plane', struct, 4)
        assert me['delta_rho_FV_pcm'] == drho_pcm(kce, st8.k), name
        assert close(me['delta_rho_FV_richardson_pcm'],
                     1e5 * (1 / kce - richardson(1 / st4.k, 1 / st8.k)), 1e-12)
        assert me['k_ce'] == kce and me['m'] == 8 and me['structure'] == struct
        assert me['delta_rho_L_pcm'] == 10.880060261902674
        assert me['delta_rho_vac_pcm'] == [3992.1041222007393]
        assert "D4'" in me['d4_note'] and 'static agreement' in me['static_note']
        ap = k.labels['approximations']
        assert any(a.startswith('(6m)') for a in ap) == (kind == 'flow')
        assert any('r = 156.21 cm vacuum cylinder' in a for a in ap)
        if struct == 'casmo-2':
            assert me['delta_rho_FV_pcm'] == PIN['drho_FV8'] and close(me['e_F'], PIN['e_F8'])
            cl = me['circulation_loss']
            assert cl['drho_s_pcm'] == PIN['drho_s8'] and cl['reading'] == 'consistent'
            assert cl['replica_se_pcm'] == rd(p6d, 'flow')['M4']['replica']['se_pcm']
            assert 'validated only against one measured number' in cl['flow_model']
            assert me['M1_reading'] == {'delta_rho': 'adequate', 'e_F': 'adequate'}
        else:
            # the gap of REV-d45272f-01, recorded in p6d and fixed in p6d-s1
            # (test_m9_casmo8_gap_in_p6d_and_fix_in_s1)
            assert 'circulation_loss' not in me and 'M1_reading' not in me


# ------------------------------------------------------------------ p6d-s1
def _model_error(d: Path, name: str) -> dict:
    return _plain(sg.read_kernel(d / 'kernels' / name).labels['model_error'])


def test_s1_tree_bound_by_its_sha256_list_and_manifest(s1):
    """p6d-s1 (REV-d45272f-01): the list (7 files, digest pinned) verifies
    file by file; the tree holds 9 files, the list and the run manifest the
    two others; the manifest has its pinned sha256 and names the list's
    digest and the new kernel's, which the kernel manifest and the list
    carry too. README.md and the driver are bound (not read)."""
    tree = _tree_list(s1)
    assert len(tree) == S1_TREE_FILES
    assert sha256(s1 / 'tree.sha256') == S1_TREE_LIST_SHA256
    for name, h in tree.items():
        assert sha256(s1 / name) == h, name
    on_disk = set()
    for dp, _dn, fn in os.walk(s1):
        on_disk |= {(Path(dp) / f).relative_to(s1).as_posix() for f in fn}
    assert len(on_disk) == S1_ALL_FILES
    assert on_disk - set(tree) == {'tree.sha256', 'manifest.json'}
    assert sha256(s1 / 'manifest.json') == S1_MANIFEST_SHA256
    man = J(s1 / 'manifest.json')
    assert man['tree_sha256_list_sha256'] == S1_TREE_LIST_SHA256
    assert man['kernels'] == {'casmo-8_m8_forward': S1_KERNEL_SHA256}
    kdir = 'kernels/casmo-8_m8_forward'
    assert tree[f'{kdir}/kernel.npz'] == S1_KERNEL_SHA256
    assert J(s1 / kdir / 'manifest.json')['kernel_sha256'] == S1_KERNEL_SHA256
    assert S1_KERNEL_SHA256 != KERNEL_SHA['casmo-8_m8_forward']
    assert man['checks_pass'] is True and man['finding'] == 'REV-d45272f-01'
    rec = J(s1 / 'readings' / 's1.json')
    assert rec['finding'] == 'REV-d45272f-01' and rec['kernel'] == 'casmo-8_m8_forward'
    flags = {k: v for k, v in rec['checks'].items() if isinstance(v, bool)}
    assert len(flags) >= 10 and all(flags.values()), flags


def test_s1_parent_link_is_the_p6d_record(s1, p6d):
    """The supplement names p6d's manifest (read from disk, its sha256), p6d's
    list digest, and supersedes the kernel that p6d's list holds."""
    man = J(s1 / 'manifest.json')
    par = man['parent']
    assert par['record'] == '00runs/wp2_surrogate/2026-11-12/p6d/'
    assert par['manifest_sha256'] == sha256(p6d / 'manifest.json') == MANIFEST_SHA256
    assert par['tree_sha256_list_sha256'] == sha256(p6d / 'tree.sha256') == TREE_LIST_SHA256
    sup = man['supersedes']
    assert sup['path'] == ('00runs/wp2_surrogate/2026-11-12/p6d/kernels/'
                           'casmo-8_m8_forward/')
    old = _tree_list(p6d)['kernels/casmo-8_m8_forward/kernel.npz']
    assert sup['kernel_sha256'] == old == KERNEL_SHA['casmo-8_m8_forward']
    assert sha256(p6d / 'kernels' / 'casmo-8_m8_forward' / 'kernel.npz') == old
    assert sha256(s1 / 'kernels' / 'casmo-8_m8_forward' / 'kernel.npz') != old
    assert man['host'] == 'owl' and man['phase'] == 'P6d'


def test_s1_kernel_is_the_p6d_kernel_but_for_model_error(s1, p6d):
    """The new kernel reads back (read_kernel, sha256 pinned); K, R0 and omega
    are bitwise those of p6d's casmo-8_m8_forward (the npz members too);
    modes, detectors, route, record and every label but model_error equal;
    in model_error every p6d entry is unchanged and exactly M1_reading and
    circulation_loss are added."""
    new = sg.read_kernel(s1 / 'kernels' / 'casmo-8_m8_forward')
    old = sg.read_kernel(p6d / 'kernels' / 'casmo-8_m8_forward')
    assert new.sha256 == S1_KERNEL_SHA256 and old.sha256 == KERNEL_SHA['casmo-8_m8_forward']
    for a in ('K', 'R0', 'omega_rad_s'):
        x, y = np.asarray(getattr(new, a)), np.asarray(getattr(old, a))
        assert x.dtype == y.dtype and x.shape == y.shape, a
        assert x.tobytes() == y.tobytes(), a
    assert new.K.shape[0] == len(OMEGA_DC) + len(OMEGA_W) and np.all(np.isfinite(new.K))
    assert _plain(new.modes) == _plain(old.modes)
    assert _plain(new.detectors) == _plain(old.detectors)
    assert new.route == old.route == 'forward'
    assert set(new.labels) == set(old.labels)
    for key in old.labels:
        if key != 'model_error':
            assert _plain(new.labels[key]) == _plain(old.labels[key]), key
    me_new, me_old = _plain(new.labels['model_error']), _plain(old.labels['model_error'])
    assert set(me_new) - set(me_old) == {'M1_reading', 'circulation_loss'}
    assert set(me_old) <= set(me_new)
    for key in me_old:
        assert me_new[key] == me_old[key], key
    # the member arrays on disk, bit for bit (not through read_kernel)
    with np.load(s1 / 'kernels' / 'casmo-8_m8_forward' / 'kernel.npz') as zn, \
            np.load(p6d / 'kernels' / 'casmo-8_m8_forward' / 'kernel.npz') as zo:
        for a in ('K', 'R0', 'omega_rad_s'):
            assert zn[a].tobytes() == zo[a].tobytes(), a


def test_s1_model_error_has_the_casmo2_key_set(s1, p6d):
    """model_error's top-level keys now equal those of the three CASMO-2
    kernels of p6d (which agree with each other)."""
    want = {tuple(sorted(_model_error(p6d, n))) for n in KERNELS if n.startswith('casmo-2')}
    assert len(want) == 1
    got = _model_error(s1, 'casmo-8_m8_forward')
    assert tuple(sorted(got)) == want.pop()
    assert 'circulation_loss' in got and 'M1_reading' in got


def test_s1_circulation_loss_and_m1_reading_of_the_casmo8_kernel(s1, p6d, p6b):
    """circulation_loss: drho_s_pcm is p6d's M4 CASMO-8 value (flow.json
    reported['plane|casmo-8|primary'], bitwise) and this module's own
    1e5 (1/k_flow - 1/k_static) of the CASMO-8 plane set at m = 8 (and m = 4,
    Richardson, the ratio against 212 pcm); the CASMO-2 case of record gives
    the reading, replica se and its own drho_s and ratio, M4 reading that
    case only. M1_reading is the case of record's (static.json); the
    kernel's own Delta rho_FV and e_F are CASMO-8's and unchanged."""
    me = _model_error(s1, 'casmo-8_m8_forward')
    cl = me['circulation_loss']
    flow = rd(p6d, 'flow')
    rep = flow['M4']['reported']['plane|casmo-8|primary']
    assert cl['drho_s_pcm'] == rep['drho_s_m8'] and cl['drho_s_m4_pcm'] == rep['drho_s_m4']
    assert cl['drho_s_richardson_pcm'] == rep['drho_s_richardson']
    assert cl['ratio_minus_1_vs_212'] == rep['ratio_minus_1_vs_212']
    d = {m: drho_s(flowing_st('plane', 'casmo-8', m).k, static('plane', 'casmo-8', m).k)
         for m in (4, 8)}
    assert close(cl['drho_s_pcm'], d[8], 1e-12) and close(cl['drho_s_m4_pcm'], d[4], 1e-12)
    assert close(cl['drho_s_richardson_pcm'], richardson(d[4], d[8]), 1e-12)
    assert close(cl['ratio_minus_1_vs_212'], d[8] / DRHO_MSRE - 1, 1e-12)
    assert abs(cl['drho_s_pcm'] - PIN['drho_s8']) > 0.1       # CASMO-8's, not the case of record's
    # the case of record (CASMO-2, m = 8, primary map) is M4's reading
    m4 = flow['M4']
    assert cl['case_of_record_drho_s_pcm'] == m4['drho_s_pcm'] == PIN['drho_s8']
    assert cl['case_of_record_ratio_minus_1_vs_212'] == m4['ratio_minus_1_vs_212']
    assert cl['reading'] == m4['reading'] == m4_reading(m4['ratio_minus_1_vs_212']) == 'consistent'
    assert cl['replica_se_pcm'] == m4['replica']['se_pcm']
    assert 'validated only against one measured number' in cl['flow_model']
    assert '(6m)' in cl['flow_model']
    # M1_reading: the case of record's readings
    m1, m1r = rd(p6d, 'static')['M1_reading'], me['M1_reading']
    assert m1r['delta_rho'] == m1['delta_rho_reading'] == 'adequate'
    assert m1r['e_F'] == m1['e_F_reading'] == 'adequate'
    assert m1r['case_of_record_delta_rho_FV_pcm'] == m1['delta_rho_FV_pcm'] == PIN['drho_FV8']
    assert m1r['case_of_record_e_F'] == m1['e_F']
    assert close(m1r['case_of_record_e_F'], PIN['e_F8'])
    # the kernel's own CASMO-8 values
    kce = k_ce(p6b)
    st8 = static('plane', 'casmo-8', 8)
    assert me['delta_rho_FV_pcm'] == drho_pcm(kce, st8.k) != m1['delta_rho_FV_pcm']
    assert me['structure'] == 'casmo-8' and me['m'] == 8 and me['k_ce'] == kce
    assert me['e_F'] == _model_error(p6d, 'casmo-8_m8_forward')['e_F']


def test_m9_casmo8_gap_in_p6d_and_fix_in_s1(s1, p6d):
    """REV-d45272f-01: p6d's CASMO-8 kernel (its tree is not modified) has
    neither M1_reading nor circulation_loss while the CASMO-2 kernels have
    both; the p6d-s1 kernel has both, and the p6d summary still pins the old
    kernel. The gap is recorded, the fix is the supplement."""
    full = {tuple(sorted(_model_error(p6d, n))) for n in KERNELS if n.startswith('casmo-2')}
    (full,) = full
    old = _model_error(p6d, 'casmo-8_m8_forward')
    assert set(full) - set(old) == {'M1_reading', 'circulation_loss'}
    assert set(old) < set(full)
    new = _model_error(s1, 'casmo-8_m8_forward')
    assert tuple(sorted(new)) == full
    assert rd(p6d, 'summary')['items']['M9']['kernels']['casmo-8_m8_forward'] \
        == KERNEL_SHA['casmo-8_m8_forward']


def test_m9_k6_normalization(p6d):
    """K6 on the flowing kernel: (phi0, C0) -> 2 (phi0, C0) scales K by 2
    within 1e-14 per detector over the absorption modes (two omegas of
    Omega_W); phi0 scaled without C0 (O14) is refused as not critical. The
    record's K6 passes with its gated cases (c = 2, 0.25) at 0."""
    ps = plane_set()
    st = flowing_st('plane', 'casmo-2', 8)
    win = msre_windows(ps.z_edges_cm)
    modes, dets = sg.default_modes(ps, win), sg.default_detectors(ps, win)
    ab = np.array([m.kind == 'absorption' for m in modes])
    w = [1.0, 100.0]
    K1 = sg.noise_kernel(ps, st, modes, dets, w).K
    st2 = dataclasses.replace(st, phi0=2.0 * np.asarray(st.phi0), C0=2.0 * np.asarray(st.C0))
    K2 = sg.noise_kernel(ps, st2, modes, dets, w).K
    for f in range(2):
        for d in range(len(dets)):
            assert rel(K2[f, d, ab], 2.0 * K1[f, d, ab]) <= K6_TOL
    bad = dataclasses.replace(st, phi0=2.0 * np.asarray(st.phi0))
    with pytest.raises(ValueError):
        sg.noise_kernel(ps, bad, modes, dets, w)
    k6 = rd(p6d, 'kernels')['K6']
    assert k6['pass_'] is True
    for case, v in k6['cases'].items():
        if v['gated']:
            assert v['e_K'] <= K6_TOL and v['e_K_relative'] <= K6_TOL, case
    assert {c for c, v in k6['cases'].items() if v['gated']} == \
        {f'{r} c={c}' for r in ('forward', 'adjoint') for c in ('0.25', '2.0')}


# ------------------------------------------------------------------ M10
def test_m10_flow_over_static(p6d):
    """M10: the fine grid 10^(-2 + k/40), k = 0..120 (O15); ratio =
    K_flow / K_static element for element; K_flow and K_static at 0.01,
    0.1, 1 and 10 rad/s equal the kernels of record there; the circulation
    frequencies 2 pi n / 25.2 s; e(K_CASMO-2, K_CASMO-8) of K7's form on
    Omega_W = 7.335 (fission-rate detectors x lowest-group absorption
    modes, max over modes per (omega, detector)), reported."""
    z = N(p6d / 'readings' / 'm10_ratio.npz')
    g = m10_grid()
    assert z['omega'].shape == (121,) and np.allclose(z['omega'], g, rtol=1e-15)
    assert np.array_equal(z['ratio'], z['K_flow'] / z['K_static'])
    kf = sg.read_kernel(p6d / 'kernels' / 'casmo-2_m8_forward')
    ks = sg.read_kernel(p6d / 'kernels' / 'casmo-2_m8_static_forward')
    assert list(z['detectors']) == [d['name'] for d in kf.detectors]
    assert list(z['modes']) == [m['name'] for m in kf.modes]
    for kk in (0, 40, 80, 120):
        f = int(np.argmin(np.abs(kf.omega_rad_s - g[kk])))
        assert math.isclose(kf.omega_rad_s[f], g[kk], rel_tol=1e-14)
        assert rel(z['K_flow'][kk], kf.K[f]) <= 1e-12 and rel(z['K_static'][kk], ks.K[f]) <= 1e-12
    m10 = rd(p6d, 'kernels')['M10']
    assert m10['n_omega'] == 121 and m10['omega_ends'] == [0.01, g[-1]]
    assert np.allclose(m10['circulation_frequencies'],
                       [2 * math.pi * n / T_LOOP for n in range(1, 41)], rtol=1e-15)
    k8 = sg.read_kernel(p6d / 'kernels' / 'casmo-8_m8_forward')
    fr = [i for i, d in enumerate(kf.detectors) if d['kind'] == 'fission_rate']
    lo2 = [i for i, m in enumerate(kf.modes) if m['kind'] == 'absorption' and m['group'] == 1]
    lo8 = [i for i, m in enumerate(k8.modes) if m['kind'] == 'absorption' and m['group'] == 7]
    W = [i for i, w in enumerate(kf.omega_rad_s) if w >= 1.0 - 1e-12]
    assert len(W) == 13
    K2, K8 = kf.K[np.ix_(W, fr, lo2)], k8.K[np.ix_(W, fr, lo8)]
    e = np.abs(K2 - K8).max(axis=2) / np.abs(K8).max(axis=2)
    assert m10['e_C2_C8']['e_max'] == pytest.approx(e.max(), rel=1e-12)
    assert e.max() == pytest.approx(PIN['M10_e_C2_C8'], rel=1e-12)
    assert rd(p6d, 'summary')['items']['M10']['e_C2_C8'] == m10['e_C2_C8']['e_max']


# ------------------------------------------------------------------ M11 and the summary
def test_m11_wording(p6d):
    """M11: the manifest and the summary state that the static readings are
    static agreement, that the flow model is approximation (6m) validated
    only against one measured number, and that the set is a "diffusion
    surrogate", not the TFM and not an MPACT result."""
    for words in (J(p6d / 'manifest.json')['wording'], rd(p6d, 'summary')['items']['M11'],
                  rd(p6d, 'summary')['wording']):
        text = ' '.join(words)
        assert 'static agreement' in text
        assert 'approximation (6m)' in text
        assert 'validated only against one measured number' in text
        assert '"diffusion surrogate"' in text
        assert 'not the TFM and not an MPACT result' in text


def test_summary_is_the_parts(p6d):
    """The summary's items are the parts' readings (M1-M10), every stop
    false, nothing stopped for the owner."""
    s = rd(p6d, 'summary')
    it = s['items']
    st, fl, m7 = rd(p6d, 'static'), rd(p6d, 'flow'), rd(p6d, 'm7')
    assert it['M1']['reading'] == st['M1_reading'] and it['M1']['stop'] is False
    assert it['M2']['primary_se_pcm'] == st['M2']['primary_se_pcm']
    assert it['M4']['drho_s_pcm'] == fl['M4']['drho_s_pcm']
    assert it['M4']['replica_se_pcm'] == fl['M4']['replica']['se_pcm']
    assert it['M5']['drho_TFM_pcm'] == fl['M5']['drho_TFM_pcm']
    assert it['M6']['eta'] == fl['M6']['eta']
    assert it['M7']['a_e_max_omega_G_m8'] == m7['a_e_max_omega_G_m8']
    assert it['M7']['s'] == m7['s'] and it['M7h']['n_returned'] == 0
    assert it['M8']['native']['ratio_max'] == rd(p6d, 'm8_native')['ratio_max']
    assert it['M8']['haswell']['ratio_max'] == rd(p6d, 'm8_haswell')['ratio_max']
    assert it['M9']['K6'] is True
    assert not any(s['stops'].values()) and s['stop_for_owner'] == []


# ================================================================== kill matrix
# Driver mutants are killed on the record: each was applied to a scratch copy
# of the tree (the fields the mutant driver writes, recomputed with the code
# of record) and this module run against it with the two sha256 binding
# tests deselected (they fail on any change). Killing tests:
#   C1 k_static at u_c        test_m4_case_of_record_and_its_mutants,
#                             test_m4_circulation_loss_per_config, test_summary_is_the_parts
#   C2 tau_L = 25.2 s         test_m3_flowing_states_pass_d8, test_m4_case..., test_m4_circ...
#   C3 V-D's u as primary     test_m3_flowing_states_pass_d8, test_m4_case..., test_m4_circ...
#   C4 se of the record set   test_m4_replica_se_from_the_five_replica_sets, test_m9_model_error_labels
#   C5 e pooled over groups   test_m7_errors_rederived (m = 8, Omega_P), test_m7_gates_from_the_record_table
#   C6 M7h refusal a failure  test_m7h_refusal_is_outside_the_reach, test_summary_is_the_parts
#   O1  reading 1's 1/k_FV    test_m7_errors_rederived, test_m7_reading_1_reference_is_not_the_record,
#                             test_m7_the_critical_factor_is_the_exact_root, test_m7_gates...
#   O2  source density        test_m7_errors_rederived, test_m7_gates...
#   O3  source cell + 1       test_m7_source_cells
#   O4  drho_s sign           test_m4_case..., test_m4_circulation_loss_per_config (8 configs)
#   O5  Richardson direction  test_m1_static_quantities (6 sets), test_m4_case...
#   O6  fueled-share rule     test_m6_salt_free_share (8 configs), test_m6_reading...;
#                             the one-group rule is equivalent here (same 76 slices)
#   O7  eta without lambda    test_m6_salt_free_share, test_m6_reading...; without dx
#                             equivalent here (one cell width), killed in the helper test
#   O8  against 203 pcm       test_m4_case_of_record_and_its_mutants
#   O9  se ddof 0             test_m2_static_replica_spread
#   O10 record route primary  test_m1_reading_of_the_case_of_record
#   O11 kappa_1 inf-norm      test_m8_kappa_1_at_one_omega (0.01 rad/s; at 100 rad/s the
#                             loop leaves kappa_1 unchanged to 15 digits)
#   O12 fission in the gate   test_m8_k3_ratios_from_the_stored_kernels
#   O13 windows in slab x     refused by noise_kernel (a fission mode on a salt-free window);
#                             (a, b] equivalent here (no slice centre within 0.067 cm of
#                             17.0027 j); both killed in test_windows_are_half_open_in_deck_z
#   O14 K6 phi0 without C0    test_m9_k6_normalization
#   O15 grid k = 0..119       test_m10_flow_over_static
#   O16 order log2(e8/e4)     test_m7_gates_from_the_record_table
#   O17 gate on Omega_W       test_m7_gates_from_the_record_table (m = 4 keys below 10 rad/s)
#   O18 TFM case C1           test_m5_against_the_tfm
#   O19 k_CE per-replica mean equivalent here (bitwise k_combined[0]); a single replica's
#                             k_CE: test_m1_static_quantities, test_m1_reading...
#   O20 D8 checks missing     test_m3_flowing_states_pass_d8 (8 configs)
#   O21 se with the record tau test_m4_replica_se_from_the_five_replica_sets
#   O22 M7h raw regions       test_m7h_refusal_is_outside_the_reach (the recorded call text only)
#   O23 <= for e8 < e4        equivalent here (worst e8/e4 0.277); the helper test only
#   O24 V-V tau 25.2 - L/u    equivalent here (rounds to 4.5 exactly), test_flow_map_closed_forms
#   O25 replica's own mask    test_m2_seed_plane_sets_are_q7, test_m2_static_replica_spread,
#                             test_m4_replica_se...
# Supplement p6d-s1 (REV-d45272f-01), killed by a scratch copy of the tree under
# MSRNOISE_WP2_P6D_RUNS: a kernel whose K differs
# (test_s1_kernel_is_the_p6d_kernel_but_for_model_error, test_s1_tree_bound...);
# a model_error without circulation_loss (test_s1_model_error_has_the_casmo2_key_set,
# test_s1_kernel_is_the_p6d_kernel_but_for_model_error, test_m9_casmo8_gap_in_p6d_and_fix_in_s1);
# a wrong parent manifest (test_s1_parent_link_is_the_p6d_record).
# Test author's: T1 kernel loop tau_L + L/u (test_m9_kernels_of_record,
# test_m8_routes_at_m8_reported, test_m10_flow_over_static); T2 M10 ratio
# inverted (test_m10_flow_over_static); T3 e_J_fv pooled over groups
# (test_m1_static_quantities).
