"""TASK-20261015-01 P5s: the static importance of the plane-set surrogate
against the CE fission-matrix (TFM) importance on R1's ten z layers, and on
mesh A's layers (I-f), as the record of record
``00runs/wp2_surrogate/2026-11-12/p5s-3/`` holds it (supersedes ``p5s-2``
and ``p5s``).

Definitions (card P5s, "Definitions (fixed now)"), re-derived here with this
module's own code:

* surrogate, per FV cell n of ``st = surrogate.static_state(set, m)``:
  P_n = sum_h nu_sigma_f,h phi0_h; N_n = [sum_g psi0_g chi_prompt,g]
  [sum_h (1 - B_h) nu_sigma_f,h phi0_h] + sum_i psi0_C,i [sum_h beta_ih
  nu_sigma_f,h phi0_h], B_h = sum_i beta_ih (nu_sigma_f unscaled, divided
  once by k_FV). Layer i holds the cells whose center z lies in its window;
  p_S,i = sum dx P / k_FV, I_S,i = (sum dx N / k_FV) / p_S,i; p^ and I~
  renormalized over the normalization layers;
* TFM, per replica: ``build_operator(open_artifact(export, pin=sha256), mesh,
  grouping)``; p_T,i = sum of x0 over the states whose ``state_bin`` lies in
  layer i (``state_bin // 100`` on R1, ``// 64`` on A); I_T,i = sum x0 psi /
  p_T,i, no renormalization; mean and standard error (ddof 1, / sqrt 5).

Owner rulings (card, 2026-11-13): I2's positivity is judged on the states
with x0 > 0 whose static fission column K0 is nonzero, the empty-column
counts and x0 share reported (59-69 states per replica on R1 pooled, one in
blind seeds 1, 4, 5, none on A; psi exactly 0 on each); mesh A is normalized
over its fissile layers 0-2, which are counted, and layer 3 [20, 40] cm is
listed as having no fission in either model (p_S = p_T = 0 there, else the
driver refuses).

Default suite (no ``00runs/`` input, well under a second): a synthetic
two-layer case with a known answer for the layer formulas of both sides, the
I1 identity of a real ``lambda_mode`` state (which the mutated N_n formulas
violate), the I2 ruling on a Perron pair with an empty column, and the reading
rules (inclusive class edges, the 2 se mark, the se gate, abs-max
denominators, se = sd / sqrt(n) with ddof 1, the I3 controls).

Records (skip when ``00runs/`` is absent or unreadable; the runs root is
``$MSRNOISE_P5S_RUNS`` or ``00runs/`` of this tree or of its main checkout;
``$MSRNOISE_P5S_RECORD`` points the record tests at a copy). Since
TASK-20261130-01 P6:

* the record pin: the manifest's sha256 (its ``artifacts_sha256`` is the
  record's own hash list) and every file read matching its listed digest;
* the verdict pin: run_record.json's validity (I0-I5), rulings, wording and
  the readings I-a to I-c of record on both layer meshes;
* one reader smoke per format: the legs' npz against the run record's tables,
  a plane set through ``msrnoise.surrogate.read``, a TFM-B export manifest
  through ``msrnoise.tfm.readers``;
* the TFM side recomputed from the five exports (pooled, both meshes; blind
  for every seed) only under ``MSRNOISE_P5S_FULL=1`` (about 60 s on owl).

The re-derivations of the surrogate side, I1-I5, the readings I-a..I-f and
the tests of the driver of record are at ``refs/test-trim/pre-p6``; the kill
map at the end of this module is P5s history.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
RUNS_ENV = 'MSRNOISE_P5S_RUNS'
RECORD_ENV = 'MSRNOISE_P5S_RECORD'
FULL_ENV = 'MSRNOISE_P5S_FULL'

RECORD_REL = 'wp2_surrogate/2026-11-12/p5s-3'
MANIFEST_SHA256 = '2a5e18e2c772c145dd82a407418ef0ae98e3d56d07a32c92e6fa2d5d44c71e3d'
RUN_RECORD_SHA256 = 'cb89c2fa4c972798d520e825239e11b7c78fd8eaf43c42989405909958d94fca'
DRIVER_SHA256 = '8a16688734b8a0b613e21c5e011d0772cb70d0dc694572ec78168d8e55b789b6'
SURROGATE_PY_PIN = '5759eda60911b5ba099f770f1795f4491f1aea141d6e98189a6d08bc87ae4fd3'

# fact 7: the plane sets (SurrogateSet.sha256), paths under 00runs/
SETS = {
    'casmo-2': ('wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-2',
                '6395e95b580a07450b45ebcfd1920cc41af5bcb8280612f5aa19f3d5217aaa4e'),
    'casmo-4': ('wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-4',
                '6ab4242b9d3eeabc402fc391725e8d0d0dcfe3bc14fed0846be014b559c3f29f'),
    'casmo-8': ('wp2_surrogate/2026-11-06/p4c3/plane_sets/z_casmo-8',
                '928517afe2ab189c0deada7affb4cfc78ffa70b7d4dfe5a300c790c3edc7b34e'),
    'p4b_record_casmo-2': ('wp2_surrogate/2026-10-20/p3/export_record/surrogate_z_casmo-2',
                           'c483c2f8d2c8a6005f30821b448f78a8d2d62cbee02000fd02864968438ea7ee'),
}
PRIMARY, M_PRIMARY = 'casmo-2', 8
# fact 8: the five TFM-B P3 exports (npz sha256), paths under 00runs/
EXPORTS = {
    'seed1': ('tfm_b_p3/2026-10-02/reprov/eig_seed1/export',
              'd6e4da7e2dc6b4cf22cf1cb163a29566853681481d01117a1c44b6b662cf9ddf'),
    'seed2': ('tfm_b_p3/2026-10-02/reprov/eig_seed2/export',
              '14b16077c85f9015761eed48be50506d6966844b07df29dfcb9c364196c28cfe'),
    'seed3': ('tfm_b_p3/2026-10-02/reprov/eig_seed3/export',
              '0b7a89b8738e9335462d0d12d3f7883d3cc96bfea6d3bb97831b0c524aa153b6'),
    'seed4': ('tfm_b_p3/2026-10-02/reprov/eig_seed4/export',
              '48ba983701343cf9e826d67e62e68c0df93eb91fcc9a11981dd0386d89acab7a'),
    'seed5': ('tfm_b_p3/2026-10-02/reprov/eig_seed5/export',
              '8d27008259e96a8bbfbc086d95d5551afc310849e18b2dce37f1d019d5fdb1fd'),
}
SEEDS = tuple(EXPORTS)

# the card's layer meshes: windows [cm], TFM bins per z layer, counted (core)
# layers, normalization layers (A: owner ruling), layers without fission
R1_WINDOWS = tuple((-40.0 + 6.0*i, -34.0 + 6.0*i) for i in range(10))
A_WINDOWS = tuple((-40.0 + 20.0*j, -20.0 + 20.0*j) for j in range(4))
MESH = {
    'R1': dict(windows=R1_WINDOWS, bins=100, core=tuple(range(3, 10)), norm=tuple(range(10)),
               no_fission=()),
    'A': dict(windows=A_WINDOWS, bins=64, core=(0, 1, 2), norm=(0, 1, 2), no_fission=(3,)),
}

I1_TOL = 1e-10
I2_PSI_X0, I2_SUM_P, I2_RES = 1e-12, 1e-12, 1e-10
CLASS_FINE, CLASS_COARSE = 2e-2, 1e-1
RESOLVED_SE = 2.0
SE_GATE = 2e-2
# agreement of this module's recomputation with the stored arrays (observed
# <= 4e-16 relative on owl; the mutants move them by >= 1e-7)
RECOMPUTE_RTOL = 1e-12

# ruling-reported empty-column counts (states with an all-zero static K0
# column), per replica; every other (replica, mesh, grouping) has none
EMPTY_COLUMNS = {('seed1', 'R1', 'pooled'): 59, ('seed2', 'R1', 'pooled'): 64,
                 ('seed3', 'R1', 'pooled'): 69, ('seed4', 'R1', 'pooled'): 65,
                 ('seed5', 'R1', 'pooled'): 60, ('seed1', 'R1', 'blind'): 1,
                 ('seed4', 'R1', 'blind'): 1, ('seed5', 'R1', 'blind'): 1}


# ============================================================ reference formulas
def cell_terms(ns, chi, beta, phi0, psi0, psiC):
    """P_n and N_n per cell (card P5s). ns, chi, phi0, psi0: (G, n);
    beta: (C, G) beta_ih of the fissioning group h; psiC: (C, n)."""
    ns, chi, beta = (np.asarray(a, dtype=float) for a in (ns, chi, beta))
    phi0, psi0, psiC = (np.asarray(a, dtype=float) for a in (phi0, psi0, psiC))
    prod = ns*phi0                                          # (G, n)
    P = prod.sum(axis=0)
    B = beta.sum(axis=0)                                    # B_h
    prompt = np.einsum('gn,gn->n', psi0, chi)*np.einsum('h,hn->n', 1.0 - B, prod)
    delayed = np.einsum('in,in->n', psiC, beta @ prod)
    return P, prompt + delayed


def layer_masks(z, windows):
    z = np.asarray(z, dtype=float)
    return np.array([(z >= lo) & (z <= hi) for lo, hi in windows])


def surrogate_layers(z, dx, P, N, k, windows, norm):
    """p_S, N_S, I_S, p^, I~, w over the windows; NaN where p_S = 0."""
    masks = layer_masks(z, windows)
    dx = np.asarray(dx, dtype=float)
    pS = np.array([np.sum(dx[m]*P[m]) for m in masks])/k
    NS = np.array([np.sum(dx[m]*N[m]) for m in masks])/k
    nl = list(norm)
    with np.errstate(invalid='ignore', divide='ignore'):
        IS = NS/pS
        ph = pS/pS[nl].sum()
        It = IS/np.sum(ph[nl]*IS[nl])
    return dict(p_S=pS, N_S=NS, I_S=IS, p_hat=ph, I_tilde=It, w=ph*It,
                cells=masks.sum(axis=1))


def tfm_layers(x0, psi, state_bin, bins, n_layers):
    """p_T, sum x0 psi and I_T per layer (no renormalization)."""
    lay = np.asarray(state_bin)//bins
    assert lay.min() >= 0 and lay.max() < n_layers
    p = np.bincount(lay, weights=x0, minlength=n_layers)
    w = np.bincount(lay, weights=np.asarray(x0)*np.asarray(psi), minlength=n_layers)
    with np.errstate(invalid='ignore', divide='ignore'):
        I = w/p
    return p, I, w, lay


def empty_columns(K0):
    """True for each state whose K0 column holds no production."""
    if hasattr(K0, 'toarray'):
        K0 = K0.toarray()
    return ~(np.abs(np.asarray(K0)).sum(axis=0) > 0)


def i2_judged(x0, psi, p, perron_info, empty):
    """I2 as ruled; returns (passed, the judged state mask)."""
    judged = (x0 > 0) & ~empty
    ok = (abs(float(psi @ x0) - 1.0) <= I2_PSI_X0 and abs(float(p.sum()) - 1.0) <= I2_SUM_P
          and perron_info['residual_left'] <= I2_RES and perron_info['residual_right'] <= I2_RES
          and bool(np.all(psi[judged] > 0)))
    return ok, judged


def rel_absmax(a, ref):
    a, ref = np.asarray(a, dtype=float), np.asarray(ref, dtype=float)
    return float(np.max(np.abs(a - ref))/np.max(np.abs(ref)))


def mean_se(rows):
    """Replica mean and standard error (sample sd, ddof 1, over sqrt(n))."""
    x = np.asarray(rows, dtype=float)
    n = x.shape[0]
    return x.mean(axis=0), np.sqrt(np.sum((x - x.mean(axis=0))**2, axis=0)/(n - 1))/math.sqrt(n)


def classify(e):
    if e <= CLASS_FINE:
        return 'within 2 %'
    if e <= CLASS_COARSE:
        return 'within 10 %'
    return 'differs'


def class_with_se(e, se_rel):
    cls = classify(e)
    if se_rel > SE_GATE and cls == 'within 2 %':
        return 'within 10 %'
    return cls


def i3(ph, pT):
    ph = np.asarray(ph, dtype=float)
    return dict(e=rel_absmax(ph, pT), reversed=rel_absmax(ph[::-1], pT),
                shifted=rel_absmax(np.roll(ph, 1), pT))


def readings(It, wS, IT, seIT, wT, sewT, core):
    """I-a..I-d on the counted layers."""
    c = np.asarray(core)
    It, wS, IT, seIT, wT, sewT = (np.asarray(a, dtype=float)[c]
                                  for a in (It, wS, IT, seIT, wT, sewT))
    dI = np.abs(It - IT)
    eI = float(dI.max()/np.abs(IT).max())
    ew = float(np.abs(wS - wT).max()/np.abs(wT).max())
    se_rel = float(np.max(seIT/np.abs(IT)))
    sew_rel = float(np.max(sewT/np.abs(wT)))
    ratio = dI/seIT
    q = It/IT
    return dict(e_I=eI, cls_I=class_with_se(eI, se_rel), worst_I=int(c[np.argmax(dI)]),
                per_layer_rel=dI/np.abs(IT).max(), ratio_S_over_T=q,
                largest_ratio=float(q[np.argmax(np.abs(q - 1.0))]),
                e_w=ew, cls_w=class_with_se(ew, sew_rel),
                worst_w=int(c[np.argmax(np.abs(wS - wT))]), w_S=wS, w_T=wT,
                ratio=ratio, not_resolved=[int(i) for i in c[ratio <= RESOLVED_SE]],
                se_rel=seIT/np.abs(IT), largest_se_rel=se_rel, largest_se_rel_w=sew_rel,
                spread_S=float(It.max()/It.min()), spread_T=float(IT.max()/IT.min()))


# ===================================================== synthetic two-layer case
# G = 2, C = 1, four cells (z = 0.5, 1.5, 3, 5 cm; dx 1, 1, 2, 2), k = 2,
# windows [0, 2] and [2, 6]. By hand: prod_0 = (1, 2, 1, 1), prod_1 =
# (2, 2, 4, 2), P = (3, 4, 5, 3); sum_g psi chi = (1, 1, 1.5, 1.5);
# sum_h (1 - B_h) prod_h = (2.5, 3.4, 4.1, 2.5); prompt = (2.5, 3.4, 6.15,
# 3.75); delayed = 4 (0.5, 0.6, 0.9, 0.5) = (2, 2.4, 3.6, 2); N = (4.5, 5.8,
# 9.75, 5.75). Layers: p_S = (3.5, 8), N_S = (5.15, 15.5), I_S = (5.15/3.5,
# 1.9375), p^ = (3.5, 8)/11.5, I~ = I_S 11.5/20.65, w = N_S/20.65.
SYN = dict(ns=[[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]],
           phi0=[[1.0, 2.0, 1.0, 1.0], [1.0, 1.0, 2.0, 1.0]],
           chi=[[1.0, 1.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]],
           beta=[[0.1, 0.2]],
           psi0=[[1.0, 1.0, 2.0, 2.0], [3.0, 3.0, 1.0, 1.0]],
           psiC=[[4.0, 4.0, 4.0, 4.0]],
           z=[0.5, 1.5, 3.0, 5.0], dx=[1.0, 1.0, 2.0, 2.0], k=2.0,
           windows=((0.0, 2.0), (2.0, 6.0)))
SYN_P = np.array([3.0, 4.0, 5.0, 3.0])
SYN_N = np.array([4.5, 5.8, 9.75, 5.75])
SYN_LAYERS = dict(p_S=np.array([3.5, 8.0]), N_S=np.array([5.15, 15.5]),
                  I_S=np.array([5.15/3.5, 1.9375]), p_hat=np.array([3.5, 8.0])/11.5,
                  I_tilde=np.array([5.15/3.5, 1.9375])*11.5/20.65,
                  w=np.array([5.15, 15.5])/20.65)

# TFM: six states, state_bin (4, 0, 5, 2, 1, 3), three bins per layer, so
# layers (1, 0, 1, 0, 0, 1) while the state index // 3 gives (0, 0, 0, 1, 1,
# 1). Layer 0 (states 1, 3, 4): p = 0.4, sum x0 psi = 0.3 + 0.3 + 0 = 0.6,
# I = 1.5; layer 1 (states 0, 2, 5): p = 0.6, sum = 0.05 + 0.3 + 0.05 = 0.4,
# I = 2/3; psi^T x0 = 1. State 4 has an empty K0 column and psi = 0.
SYN_T = dict(x0=np.array([0.1, 0.2, 0.3, 0.15, 0.05, 0.2]),
             psi=np.array([0.5, 1.5, 1.0, 2.0, 0.0, 0.25]),
             state_bin=np.array([4, 0, 5, 2, 1, 3]), bins=3, n_layers=2)
SYN_T_P = np.array([0.4, 0.6])
SYN_T_I = np.array([1.5, 2.0/3.0])
SYN_T_W = np.array([0.6, 0.4])


def _syn_K0():
    K0 = np.full((6, 6), 0.1)
    K0[:, 4] = 0.0                       # state 4: no tallied production
    return K0


def test_synthetic_cell_terms_known_answer():
    P, N = cell_terms(SYN['ns'], SYN['chi'], SYN['beta'], SYN['phi0'], SYN['psi0'], SYN['psiC'])
    np.testing.assert_allclose(P, SYN_P, rtol=0, atol=1e-15)
    np.testing.assert_allclose(N, SYN_N, rtol=0, atol=1e-14)


def test_synthetic_surrogate_layers_known_answer():
    L = surrogate_layers(SYN['z'], SYN['dx'], SYN_P, SYN_N, SYN['k'], SYN['windows'], (0, 1))
    for key, want in SYN_LAYERS.items():
        np.testing.assert_allclose(L[key], want, rtol=1e-15, atol=0, err_msg=key)
    assert abs(np.sum(L['p_hat']*L['I_tilde']) - 1.0) <= 1e-15
    # a layer without production is 0/0 (listed), and is left out of the norm
    L2 = surrogate_layers(SYN['z'], SYN['dx'], SYN_P, SYN_N, SYN['k'],
                          SYN['windows'] + ((6.0, 9.0),), (0, 1))
    assert L2['p_S'][2] == 0.0 and np.isnan(L2['I_tilde'][2])
    np.testing.assert_allclose(L2['I_tilde'][:2], SYN_LAYERS['I_tilde'], rtol=1e-15)


def test_synthetic_tfm_layers_known_answer():
    p, I, w, lay = tfm_layers(SYN_T['x0'], SYN_T['psi'], SYN_T['state_bin'], SYN_T['bins'],
                              SYN_T['n_layers'])
    np.testing.assert_array_equal(lay, [1, 0, 1, 0, 0, 1])
    np.testing.assert_allclose(p, SYN_T_P, rtol=1e-15)
    np.testing.assert_allclose(I, SYN_T_I, rtol=1e-15)
    np.testing.assert_allclose(w, SYN_T_W, rtol=1e-15)
    assert abs(np.sum(p*I) - 1.0) <= 1e-15           # no renormalization needed
    info = dict(residual_left=0.0, residual_right=0.0)
    ok, judged = i2_judged(SYN_T['x0'], SYN_T['psi'], p, info, empty_columns(_syn_K0()))
    assert ok and not judged[4]
    assert not np.all(SYN_T['psi'][SYN_T['x0'] > 0] > 0)   # the original I2 would fail


def test_i1_identity_of_a_real_lambda_mode():
    """sum dx N / k_FV = 1 by the adjoint normalization <psi0, F x0> = 1 for the
    card's N_n; a missing precursor term, a missing chi_prompt, a dropped
    (1 - B_h), or B of the birth group, all break it far beyond I1's 1e-10."""
    from msrnoise.mesh import Mesh1D
    from msrnoise.surrogate import lambda_mode
    n, G = 24, 2
    dx = np.full(n, 2.5)
    mesh = Mesh1D(np.cumsum(dx) - dx/2, dx, length=float(dx.sum()))
    ns = np.zeros((G, n))
    ns[0, :16], ns[1, :16] = 0.006, 0.12
    precursors = [dict(beta=[0.0030, 0.0020], chi=[1.0, 0.0], **{'lambda': 0.08}),
                  dict(beta=[0.0020, 0.0010], chi=[0.6, 0.4], **{'lambda': 1.2})]
    chi_p = np.array([0.9, 0.1])
    scatter = np.array([[0.0, 0.0], [0.02, 0.0]])
    st = lambda_mode(mesh, [1.4, 0.4], [2.0e+7, 2.2e+5], [0.01, 0.08], ns, precursors,
                     u=1e-8, scatter=scatter, chi_prompt=chi_p, groups=G)
    beta = np.array([p['beta'] for p in precursors])
    chi = np.repeat(chi_p[:, None], n, axis=1)
    args = (ns, chi, beta, st.phi0, st.psi0, st.psi0_C)
    P, N = cell_terms(*args)
    assert abs(np.sum(dx*N)/st.k - 1.0) <= 1e-12
    assert abs(np.sum(dx*P)/st.k - 1.0) <= 1e-12       # unit critical production
    prod = ns*st.phi0
    B = beta.sum(axis=0)
    psichi = np.einsum('gn,gn->n', st.psi0, chi)
    delayed = np.einsum('in,in->n', st.psi0_C, beta @ prod)
    wrong = {
        'no precursor term': psichi*np.einsum('h,hn->n', 1 - B, prod),
        'no chi_prompt': st.psi0.sum(axis=0)*np.einsum('h,hn->n', 1 - B, prod) + delayed,
        'no (1 - B_h)': psichi*prod.sum(axis=0) + delayed,
        'B of the birth group': np.einsum('gn,gn,g->n', st.psi0, chi, 1 - B)*prod.sum(axis=0)
        + delayed,
        'divided by k twice': N/st.k,
        'dx omitted': N/dx,
    }
    for name, Nw in wrong.items():
        assert abs(np.sum(dx*Nw)/st.k - 1.0) > 1e3*I1_TOL, name


def test_i2_ruling_on_a_perron_pair_with_an_empty_column():
    """K0 = [[.5, .2, 0], [.3, .6, 0], [.1, .1, 0]]: k = 0.8, x0 = (16, 24, 5)/45,
    psi = (9/8, 9/8, 0). The third state is born (x0 > 0) but its column is
    empty, so psi is exactly 0 there: judged out by the ruling."""
    from msrnoise.tfm.operator import perron
    K0 = np.array([[0.5, 0.2, 0.0], [0.3, 0.6, 0.0], [0.1, 0.1, 0.0]])
    k, x0, psi, info = perron(K0, refine=1)
    assert abs(k - 0.8) <= 1e-14
    np.testing.assert_allclose(x0, np.array([16.0, 24.0, 5.0])/45.0, rtol=1e-13)
    np.testing.assert_allclose(psi[:2], [1.125, 1.125], rtol=1e-13)
    assert psi[2] == 0.0
    empty = empty_columns(K0)
    np.testing.assert_array_equal(empty, [False, False, True])
    p, _, _, _ = tfm_layers(x0, psi, np.arange(3), 1, 3)
    ok, judged = i2_judged(x0, psi, p, info, empty)
    assert ok and judged.tolist() == [True, True, False]
    # row sums would find no empty state
    assert not np.any(~(np.abs(K0).sum(axis=1) > 0))


def test_reading_rules_synthetic():
    # inclusive class edges
    assert classify(2e-2) == 'within 2 %' and classify(1e-1) == 'within 10 %'
    assert classify(np.nextafter(2e-2, 1.0)) == 'within 10 %'
    assert classify(np.nextafter(1e-1, 1.0)) == 'differs'
    # the se gate: "exceeds 2e-2" withholds "within 2 %"; exactly 2e-2 does not
    assert class_with_se(1e-2, 2e-2) == 'within 2 %'
    assert class_with_se(1e-2, np.nextafter(2e-2, 1.0)) == 'within 10 %'
    # se: sample sd (ddof 1) over sqrt(n)
    m, se = mean_se([[1.0], [2.0], [3.0], [4.0], [5.0]])
    assert m[0] == 3.0 and abs(se[0] - math.sqrt(0.5)) <= 1e-15
    # abs-max denominators
    assert rel_absmax([-1.0, -2.0], [-1.0, -1.0]) == 1.0
    # the 2 se mark is inclusive; ratio exactly 2.0
    r = readings([1.5, 1.0], [0.5, 0.5], [1.0, 1.0], [0.25, 0.25], [0.5, 0.5], [0.01, 0.01],
                 (0, 1))
    assert r['ratio'].tolist() == [2.0, 0.0] and r['not_resolved'] == [0, 1]
    # the worth share is judged against the TFM's denominator
    r = readings([1.0], [0.5], [1.0], [0.1], [1.0], [0.01], (0,))
    assert r['e_w'] == 0.5
    # I3 controls: reversed and np.roll(+1) (not -1)
    c = i3([0.1, 0.2, 0.3, 0.4], [0.4, 0.1, 0.1, 0.4])
    assert abs(c['shifted'] - 0.25) <= 1e-15 and abs(c['reversed'] - 0.75) <= 1e-15
    assert abs(rel_absmax(np.roll([0.1, 0.2, 0.3, 0.4], -1), [0.4, 0.1, 0.1, 0.4])
               - 0.75) <= 1e-15


# ================================================================ the records
def _clean_env():
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


@lru_cache(maxsize=None)
def _runs_root():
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
        if readable_file(c/RECORD_REL/'manifest.json') and all(
                readable_file(c/p/'manifest.json') for p, _ in SETS.values()) and all(
                readable_file(c/p/'manifest.json') for p, _ in EXPORTS.values()):
            return c
    return None


def _need_runs():
    r = _runs_root()
    if r is None:
        pytest.skip('00runs/ record p5s-3 or its plane sets and exports are absent or '
                    'unreadable')
    return r


@lru_cache(maxsize=None)
def _record_dir():
    if os.environ.get(RECORD_ENV):
        return Path(os.environ[RECORD_ENV])
    r = _runs_root()
    return None if r is None else r/RECORD_REL


def _need_record():
    _need_runs()
    d = _record_dir()
    if d is None or not readable_file(d/'manifest.json'):
        pytest.skip('the P5s record is absent or unreadable')
    return d


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _json(rel):
    return json.loads((_need_record()/rel).read_text())


@lru_cache(maxsize=None)
def _npz(rel):
    with np.load(_need_record()/rel) as z:
        return {k: z[k] for k in z.files}


def _close(a, b, rtol=RECOMPUTE_RTOL, what=''):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, what
    fa, fb = np.isfinite(a), np.isfinite(b)
    np.testing.assert_array_equal(fa, fb, err_msg=f'{what}: non-finite positions')
    if fa.any():
        den = np.max(np.abs(b[fb]))
        assert np.max(np.abs(a[fa] - b[fb])) <= rtol*den, (what, a, b)


# The record tests were collapsed by TASK-20261130-01 P6 into the record pin, the verdict pin
# and one reader smoke per record format; the re-derivations of the surrogate side, I1-I5,
# the readings I-a..I-f and the tests of the driver of record are at refs/test-trim/pre-p6.
# The TFM side stays as the full opt-in (MSRNOISE_P5S_FULL=1).

# -------------------------------------------------------------- the TFM side
def _tfm_cases():
    full = os.environ.get(FULL_ENV) == '1'
    return [(sd, mesh, g) for sd in SEEDS for mesh in MESH for g in ('pooled', 'blind')
            if g == 'pooled' or full or sd == 'seed1']


@lru_cache(maxsize=None)
def _tfm_recomputed():
    from msrnoise.tfm.operator import build_operator
    from msrnoise.tfm.validate import open_artifact
    runs = _need_runs()
    out, ds = {}, {}
    for sd, mesh, g in _tfm_cases():
        if sd not in ds:
            rel, pin = EXPORTS[sd]
            ds[sd] = open_artifact(runs/rel, pin=pin)
        op = build_operator(ds[sd], mesh, grouping=g)
        x0, psi = np.asarray(op.x0, dtype=float), np.asarray(op.psi, dtype=float)
        p, I, w, lay = tfm_layers(x0, psi, op.state_bin, MESH[mesh]['bins'],
                                  len(MESH[mesh]['windows']))
        empty = empty_columns(op.K0())
        ok, _ = i2_judged(x0, psi, p, op.perron, empty)
        out[(sd, mesh, g)] = dict(
            p=p, I=I, w=w, ok=ok, psi_x0=float(psi @ x0), residual_left=op.perron['residual_left'],
            residual_right=op.perron['residual_right'],
            n_empty=int(empty.sum()), n_empty_x0=int((empty & (x0 > 0)).sum()),
            share=float(x0[empty].sum()), psi_empty_zero=bool(np.all(psi[empty] == 0.0)),
            per_layer=np.bincount(lay[empty], minlength=len(MESH[mesh]['windows'])).tolist(),
            original=bool(np.all(psi[x0 > 0] > 0)))
    return out


@pytest.mark.skipif(os.environ.get(FULL_ENV) != '1',
                    reason=f'opt-in: {FULL_ENV}=1 (TASK-20261130-01 P6: the TFM side is '
                    're-derived only under the full opt-in)')
def test_tfm_side_recomputed_and_i2_as_ruled():
    Ta = _npz('native/tfm.npz')
    tj = _json('native/tfm.json')
    for (sd, mesh, g), r in _tfm_recomputed().items():
        key = f'{sd}__{mesh}__{g}__'
        for a in ('p', 'I', 'w'):
            _close(Ta[key + a], r[a], what=key + a)
        # I2 as ruled, recomputed
        assert r['ok'], key
        assert abs(r['psi_x0'] - 1.0) <= I2_PSI_X0 and abs(r['p'].sum() - 1.0) <= I2_SUM_P
        assert r['residual_left'] <= 1e-12 and r['residual_right'] <= 1e-12   # 100x inside
        # the empty columns: the ruling's counts, psi exactly 0 on each
        assert r['n_empty'] == r['n_empty_x0'] == EMPTY_COLUMNS.get((sd, mesh, g), 0), key
        assert r['psi_empty_zero']
        assert r['share'] <= 1e-4
        assert r['original'] == (r['n_empty'] == 0)
        rec = tj['replicas'][sd]['meshes'][mesh]['groupings'][g]['I2']
        assert rec['passed'] is True and rec['psi_positive_judged'] is True
        assert rec['empty_columns']['n_states'] == r['n_empty']
        assert rec['empty_columns']['per_layer'] == r['per_layer']
        assert abs(rec['empty_columns']['x0_share'] - r['share']) <= 1e-12*max(r['share'], 1e-300)
        # no births in A's layer 3 (the I-f refusal condition)
        for j in MESH[mesh]['no_fission']:
            assert r['p'][j] == 0.0 and r['w'][j] == 0.0


# pinned decisions per mesh (record of record, native leg)
PINNED = {
    'R1': dict(cls_I='differs', worst_I=9, cls_w='within 10 %', worst_w=5, not_resolved=[3],
               e_I=0.11948993392797011, e_w=0.07281709868528063),
    'A': dict(cls_I='within 10 %', worst_I=0, cls_w='within 10 %', worst_w=2, not_resolved=[],
              e_I=0.050111646103708475, e_w=0.025891192862033122),
}


#: files the verdict pin and the reader smokes read, each listed in the manifest's
#: artifacts_sha256 (the record's own hash list)
P6_READ = ('run_record.json', 'native/surrogate.npz')


def test_p6_record_pin():
    """The record pin: manifest.json (whose artifacts_sha256 is the record's own hash list) has
    its pinned digest, names run_record.json by its pin and the driver by DRIVER_SHA256, and
    every file the verdict pin and the reader smokes read matches its listed digest."""
    d = _need_record()
    assert _sha256(d/'manifest.json') == MANIFEST_SHA256
    man = _json('manifest.json')
    assert man['exit_code'] == 0 and man['validity_passed'] is True
    listed = man['artifacts_sha256']
    assert listed['run_record.json'] == RUN_RECORD_SHA256
    assert listed['driver/p5s.py'] == DRIVER_SHA256
    for rel in P6_READ:
        assert _sha256(d/rel) == listed[rel], rel


def test_p6_verdict_pin():
    """The verdict pin: run_record.json at its digest holds every validity criterion (I0-I5)
    passed, the owner's rulings and the wording, and the readings I-a to I-c of record on both
    layer meshes (classes, worst layers, unresolved layers, e_I and e_w)."""
    d = _need_record()
    assert _sha256(d/'run_record.json') == RUN_RECORD_SHA256
    rr = _json('run_record.json')
    assert rr['validity_passed'] is True
    assert all(rr['validity'][k]['passed'] is True for k in ('I0', 'I1', 'I2', 'I3', 'I4', 'I5'))
    assert rr['validity']['I0']['surrogate']['surrogate_py_sha256'] == SURROGATE_PY_PIN
    assert rr['norm_layers'] == {'R1': list(range(10)), 'A': [0, 1, 2]}
    assert rr['no_fission_layers'] == {'R1': [], 'A': [3]}
    assert rr['wording'] == 'common-cause comparison of two reductions of one CE model'
    assert rr['static'] == 'static: verifies no frequency response'
    assert rr['readings_leg'].startswith('native')
    for mesh, pin in PINNED.items():
        rec = rr['readings'][mesh]
        assert (rec['I_a']['cls'], rec['I_a']['worst_layer'], rec['I_a']['e_I']) == \
            (pin['cls_I'], pin['worst_I'], pin['e_I']), mesh
        assert (rec['I_b']['cls'], rec['I_b']['worst_layer'], rec['I_b']['e_w']) == \
            (pin['cls_w'], pin['worst_w'], pin['e_w']), mesh
        assert rec['I_c']['not_resolved'] == pin['not_resolved'], mesh
        assert rec['I_a']['se_note'] is None and rec['I_b']['se_note'] is None, mesh


def test_p6_reader_smoke_npz():
    """Reader smoke, the legs' npz: the native surrogate arrays of the primary (casmo-2, m = 8,
    R1), read without pickle, are the run record's reading tables bit for bit."""
    d = _need_record()
    with np.load(d/'native'/'surrogate.npz', allow_pickle=False) as z:
        t = _json('run_record.json')['readings']['R1']['tables']
        for a, key in (('p_hat', 'p_hat_S'), ('I_tilde', 'I_tilde_S'), ('w', 'w_S')):
            assert [float(x) for x in z[f'{PRIMARY}__m{M_PRIMARY}__R1__{a}']] == t[key], a


def test_p6_reader_smoke_plane_set():
    """Reader smoke, the plane sets: ``msrnoise.surrogate.read`` reads the primary's set, its
    content hash is the pin of fact 7 and the run record's I0 entry, and its parsed arrays are
    the stored members bit for bit."""
    from msrnoise import surrogate as S
    runs = _need_runs()
    rel, pin = SETS[PRIMARY]
    rec = _json('run_record.json')['validity']['I0']['surrogate']['sets'][PRIMARY]
    s = S.read(runs/rel)
    assert s.sha256 == pin == rec['sha256']
    # every array it parsed is the stored member bit for bit (numpy as the independent reader;
    # s.sha256 is the verified file's, so it alone does not see the parsed content)
    with np.load(runs/rel/'surrogate.npz', allow_pickle=False) as z:
        members = [k for k in z.files if k != 'metadata']
        assert {'D', 'nu_sigma_f', 'scatter', 'transverse_leakage'} <= set(members)
        for k in members:
            got = np.asarray(getattr(s, 'lambda_' if k == 'lambda' else k))
            assert (got.dtype, got.shape) == (z[k].dtype, z[k].shape), k
            assert got.tobytes() == z[k].tobytes(), k


def test_p6_reader_smoke_export():
    """Reader smoke, the TFM-B exports: ``msrnoise.tfm.readers`` reads seed 1's export manifest;
    the manifest and npz digests are the run record's I0 entries (the npz the pin of fact 8)."""
    from msrnoise.tfm import readers
    runs = _need_runs()
    rel, pin = EXPORTS['seed1']
    mpath, man = readers.read_manifest(runs/rel)
    rec = _json('run_record.json')['validity']['I0']['tfm']['exports']['seed1']
    assert isinstance(man, dict) and _sha256(mpath) == rec['manifest_sha256']
    assert _sha256(runs/rel/'tfm_b_matrices.npz') == pin == rec['npz_sha256']


# ============================================================ kill map
# (P5s history: the tests it names, but for tfm_side_recomputed_and_i2_as_ruled, were
# removed by TASK-20261130-01 P6 and are at refs/test-trim/pre-p6.)
# Driver mutants (the implementer's D1-D23; own D16b, M1-M5), each a patch of
# a copy of driver/p5s.py in scratch. Leg mutants rerun the native leg into a
# record copy (its Haswell leg a copy of it) and run `summary`; summary
# mutants run the mutated `summary` on a copy of the record's legs. The module
# then ran with MSRNOISE_P5S_RECORD on the copy. Every such copy also fails
# test_record_pins and test_record_driver_hash_and_legs (and summary mutants
# test_i5_order: the legs ran another driver), as the unmutated control does
# for the first two; the killers beyond those are (test_ prefix dropped):
#  D1 psi -> x0:                 tfm_side_recomputed_and_i2_as_ruled,
#                                tfm_stored_arrays_self_consistent, readings_ia_to_id[R1, A],
#                                driver_tfm_layers_synthetic
#  D2 no precursor term:         i1_from_stored_arrays (the run stops at I1),
#                                surrogate_side_recomputed, record_rulings_and_wording,
#                                readings_ia_to_id, if_mesh_a_ruling, ie_sensitivities,
#                                driver_surrogate_layers_synthetic
#  D3 no chi_prompt:             as D2, also ia_classes_far_from_edges
#  D4 (1 - B_h) dropped:         as D2
#  D5 beta of the birth group:   as D2
#  D6 R1 layers reversed:        surrogate_side_recomputed, i3_mapping_and_controls (the run
#                                stops at I3), readings_ia_to_id, driver_constants, ...
#  D7 R1 windows shifted 6 cm:   as D6, also i4_legs_from_stored_arrays
#  D8 I~ = I_S:                  driver_surrogate_layers_synthetic. Equivalent on the record:
#                                R1's ten layers and A's layers 0-2 hold all the production,
#                                so sum p_S = sum N_S = 1 (I1) and the factor is 1 to 1e-16
#  D9 p^ = p_S:                  as D8
#  D10 signed max denominators:  driver_reading_rules_synthetic (equivalent on the record:
#                                every denominator there is positive)
#  D11 se = sd:                  readings_ia_to_id, ie_sensitivities,
#                                driver_reading_rules_synthetic
#  D12 se with ddof 0:           as D11
#  D13 `<` at the class edges:   driver_reading_rules_synthetic (equivalent on the record:
#                                no reading within 15 % of an edge)
#  D14 `<` at 2 se:              driver_reading_rules_synthetic (equivalent on the record:
#                                no ratio at 2)
#  D15 state index for state_bin: the leg refuses (exit 2, no record);
#                                driver_tfm_layers_synthetic
#  D16 A binned // 100:          tfm_side_recomputed_and_i2_as_ruled,
#                                tfm_stored_arrays_self_consistent, i4_legs_from_stored_arrays,
#                                readings_ia_to_id[A], ie_sensitivities[A]
#  D16b R1 binned // 10:         the leg refuses (exit 2, no record); no test reaches it
#  D17 core layers 0-9:          readings_ia_to_id[R1], ie_sensitivities[R1],
#                                record_rulings_and_wording, driver_constants
#  D18 TFM renormalized:         driver_tfm_layers_synthetic (equivalent on the record:
#                                sum p_T I_T = psi^T x0 = 1 to 2e-16)
#  D19 w with the S denominator: readings_ia_to_id, ie_sensitivities,
#                                driver_reading_rules_synthetic
#  D20 I3 roll(-1):              i3_mapping_and_controls, readings_ia_to_id, ie_sensitivities,
#                                driver_reading_rules_synthetic
#  D21 dx omitted:               as D2
#  D22 nu_sigma_f / k twice:     as D2
#  D23 I4 relative to Haswell:   driver_summary_i4_relative_to_native (equivalent on the
#                                record: the worst ratio is the same double)
#  M1 se gate `>=`:              driver_reading_rules_synthetic
#  M2 I2 on every x0 > 0 state:  i2_record_both_legs, tfm_side_recomputed_and_i2_as_ruled
#                                (the run stops at I2), driver_tfm_layers_synthetic, ...
#  M3 K0 row sums for columns:   as M2
#  M4 worst layer as core index: readings_ia_to_id[R1], driver_reading_rules_synthetic
#  M5 A normalized over 0-3:     surrogate_side_recomputed, if_mesh_a_ruling,
#                                readings_ia_to_id[A], ie_sensitivities[A], driver_constants
