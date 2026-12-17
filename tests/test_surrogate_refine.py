"""Card TASK-20261201-01 R4a0: the refined lambda-mode state
(``surrogate.lambda_mode(refine=)``, one bordered Newton step on (x, 1/k)
in residual-correction form) and ``noise_sim.cell_system``'s second
criticality arm (the componentwise backward error, owner ruling OQ-12 (b)).

References are the test author's (``tests/lambda_refine_ref.py``): the D8
pencil assembled from the documented equations (no ``coupled_block_arrays``,
no ``_fission_block``), an eight-step bordered iteration with the residual
in ``np.longdouble``, checked against a 30-digit mpmath solve, and the two
criticality measures written from the card.

* CR0-0  default bit for bit: the digests of
         ``tests/fixtures/make_surrogate_refine_cr00.py`` (every StaticState
         field and the record, refine omitted and refine = 0; cell_system's
         arrays, critical_residual and describe() on the loop states) of the
         msrnoise under test equal those of an export of the base 9a9acf0e,
         computed here in two children of one interpreter (skips without
         git or the base commit; the P6d cases join when the gitignored set
         is readable). In-process: refine omitted, 0 and numpy 0 agree.
         Opt-in (MSRNOISE_R4A0_S4=1, owl only: a bitwise record of owl's
         kernel): the S4 spike reproduces out/s4.json without its timings
         and provenance.
* CR0-1  (P6d set; skips when absent) S10, S10-F and S10-N with the loop at
         m = 16, 32, 64, refine = 1: cw <= 2e-15; ratio <= 1e-9 at m = 16
         and 32; cell_system accepts all nine (critical_arm recorded); the
         refine = 0 values are printed beside (pytest -rP).
* CR0-2  forward error against the extended-precision reference: the
         reference method against mpmath (30 digits) on TS-1-F at n = 20
         (k 1e-14, x 1e-13 per block); np.longdouble must be extended
         (fails, not skips). On the nine loop and six static S10 states
         (P6d) and the synthetic TS states: |k/k_ref - 1| <= 1e-11 at
         refine 0 and 1, x per block <= 1e-10 at refine 1; refine 1 not
         worse than refine 0 beyond max(10 x its error, floor), floor 1e-12
         for k and 1e-11 per block (P6d states; owner ruling on
         REV-bffc4b6-01, 2026-12-01; original: a bare factor 10).
* CR0-3  consistency of a refined state: unit critical production within
         1e-14, <psi0, F x0> = 1 within 1e-13, phi0 > 0, psi0 > 0,
         |k_adj - k| <= 1e-10 k, record['refine'] keys, its after values
         bitwise equal to the test's recomputation (cell_system's formula
         on the same block), no 'refine' key at refine = 0.
* CR0-4  refusals: refine True, False, -1, 1.0, '1', None, 1.5; a
         non-finite step, a step with 1/k <= 0, a step with a zero or
         negative flux entry (naming the refinement).
* CR0-5  (2), (3) on the P6d set: S10 at m = 64 unrefined refused (ratio
         and cw both over), refined accepted by 'backward_error'; the
         refined state with nu_sigma_f x (1 + 1e-12) refused. The synthetic
         arms, the hand fixture and describe() are in
         tests/test_noise_sim_cells.py (CA0-5).
* Mutants: the refinement from a perturbed eigensolver pair (monkeypatched
  ``_real_mode``): one step must restore k to 1e-13 and x to 1e-12, two
  steps from a 1e-3 start bring cw to roundoff; the adjoint check against
  both the refined and the eigensolver k (monkeypatched step).
"""
from __future__ import annotations

import dataclasses
import functools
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

import lambda_refine_ref as R
from path_probe import readable_dir, readable_file
from msrnoise import flowing
from msrnoise import noise_sim as ns
from msrnoise import surrogate as sg
from msrnoise.mesh import Mesh1D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CARD = 'TASK-20261201-01'
BASE_COMMIT = '9a9acf0e'
GENERATOR = HERE/'fixtures'/'make_surrogate_refine_cr00.py'
REFINE_KEYS = {'steps', 'form', 'k_eigensolver', 'dk_rel', 'dx0_max_rel',
               'critical_ratio_before', 'critical_ratio_after',
               'backward_error_componentwise_before', 'backward_error_componentwise_after'}
FORM = 'bordered Newton on (x, 1/k), residual correction'


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# ===================================================================== helpers
def mesh_of(case: dict) -> Mesh1D:
    return Mesh1D(np.asarray(case['centers'], float), np.asarray(case['widths'], float),
                  float(np.sum(case['widths'])))


def lm(case: dict, **extra):
    return sg.lambda_mode(mesh_of(case), case['D'], case['v'], case['sigma_a'],
                          case['nu_sigma_f'], [dict(p) for p in case['precursors']],
                          **case['kwargs'], **extra)


@functools.lru_cache(maxsize=None)
def ts(key: str, n: int = 40) -> dict:
    return R.ts_case(key, n)


@functools.lru_cache(maxsize=None)
def ts_state(key: str, n: int, refine: int):
    return lm(ts(key, n), refine=refine)


def ref_of(case: dict) -> dict:
    """The test author's reference eigenpair of a case's own pencil."""
    kw = case['kwargs']
    G = int(kw['groups'])
    n = np.asarray(case['widths']).size
    chi = kw.get('chi_prompt')
    chi = np.ones((1, n)) if chi is None else np.asarray(chi, float)
    S = kw.get('scatter')
    S = np.zeros((G, G, n)) if S is None else np.asarray(S, float)
    A0, B = R.pencil(case['widths'], case['D'], case['sigma_a'], case['nu_sigma_f'], chi, S,
                     case['precursors'], u=kw['u'], left=kw['left'], right=kw['right'],
                     loop_time_s=kw['loop_time_s'], return_fraction=kw['return_fraction'],
                     centers=case['centers'])
    c = R.production_row(case['widths'], case['nu_sigma_f'], A0.shape[0])
    ref = R.reference_eigenpair(A0, B, c, n*G)
    ref.update(A0=A0, B=B, c=c, n=n, G=G, C=len(case['precursors']))
    return ref


@functools.lru_cache(maxsize=None)
def ts_ref(key: str, n: int) -> dict:
    return ref_of(ts(key, n))


def x_of(st) -> np.ndarray:
    return np.concatenate([np.asarray(st.phi0).ravel(), np.asarray(st.C0).ravel()])


def forward_errors(st, ref) -> tuple[float, float]:
    e = R.block_errors(x_of(st), ref['x'], ref['n'], ref['G'], ref['C'])
    return abs(st.k/ref['k']-1.0), max(e.values())


# CR0-2's comparison of refine 1 with refine 0. Owner ruling on
# REV-bffc4b6-01 (2026-12-01, "Add an absolute floor"): the refined error
# passes when <= max(10 x the refine-0 error, floor), floor 1e-12 for k and
# 1e-11 per block (phi0 per group, C0 per family); the absolute bounds (k
# 1e-11, x 1e-10 per block) are unchanged. Original (card CR0-2): "refine = 1
# not worse than refine = 0 by more than a factor 10 in either" (no floor),
# which compares two roundoff floors (c01 Haswell S10 m = 16: k 3.33e-14 ->
# 3.04e-13, a factor 9.13).
NOT_WORSE_FACTOR = 10.0
NOT_WORSE_FLOOR_K = 1e-12
NOT_WORSE_FLOOR_BLOCK = 1e-11


def not_worse(e1: float, e0: float, floor: float) -> bool:
    return e1 <= max(NOT_WORSE_FACTOR*e0, floor)


def not_worse_errors(s0, s1, ref) -> list:
    """The failures of the floored factor-10 rule: k, then every block."""
    bad = []
    ek0, ek1 = abs(s0.k/ref['k']-1.0), abs(s1.k/ref['k']-1.0)
    if not not_worse(ek1, ek0, NOT_WORSE_FLOOR_K):
        bad.append(('k', ek0, ek1))
    b0 = R.block_errors(x_of(s0), ref['x'], ref['n'], ref['G'], ref['C'])
    b1 = R.block_errors(x_of(s1), ref['x'], ref['n'], ref['G'], ref['C'])
    for b in b0:
        if not not_worse(b1[b], b0[b], NOT_WORSE_FLOOR_BLOCK):
            bad.append((b, b0[b], b1[b]))
    return bad


def test_cr02_not_worse_rule_floor_applies_at_tiny_refine0_error():
    """The floored rule: with a refine-0 error at 1e-16 the floor decides
    (k 5e-13 passes, 2e-12 fails; a block 5e-12 passes, 2e-11 fails); with
    a refine-0 error of 1e-11 the factor 10 decides (5e-11 passes, 2e-10
    fails, for k and blocks alike)."""
    assert (NOT_WORSE_FACTOR, NOT_WORSE_FLOOR_K, NOT_WORSE_FLOOR_BLOCK) == (10.0, 1e-12, 1e-11)
    assert not_worse(5e-13, 1e-16, NOT_WORSE_FLOOR_K)
    assert not not_worse(2e-12, 1e-16, NOT_WORSE_FLOOR_K)
    assert not_worse(5e-12, 1e-16, NOT_WORSE_FLOOR_BLOCK)
    assert not not_worse(2e-11, 1e-16, NOT_WORSE_FLOOR_BLOCK)
    for floor in (NOT_WORSE_FLOOR_K, NOT_WORSE_FLOOR_BLOCK):
        assert not_worse(5e-11, 1e-11, floor)
        assert not not_worse(2e-10, 1e-11, floor)


def test_cr02_not_worse_rule_on_states_with_tiny_errors():
    """On a stand-in pair whose refine-0 errors are at 1e-16 (the
    reference itself), errors of 5e-13 in k and 5e-12 in one block pass by
    the floors, 2e-12 and 2e-11 fail."""
    ref = ts_ref('TS-1-F', 40)
    s0 = ts_state('TS-1-F', 40, 0)
    ref = dict(ref, k=s0.k, x=x_of(s0))           # refine-0 errors exactly 0
    phi = np.array(s0.phi0)

    def moved(dk, dphi):
        p = phi.copy()
        p[1] = p[1]*(1.0+dphi)
        return dataclasses.replace(s0, k=s0.k*(1.0+dk), phi0=p)
    assert not_worse_errors(s0, moved(5e-13, 5e-12), ref) == []
    bad = not_worse_errors(s0, moved(2e-12, 2e-11), ref)
    assert [b[0] for b in bad] == ['k', ('phi', 1)]


def crit_block(st):
    """cell_system's A(0) of a state (the same coupled_block_arrays call as
    CellSystem.block(0.0), so a static state has one too)."""
    p = st.problem
    G = int(p['groups'])
    return flowing.coupled_block_arrays(
        st.mesh, p['D'], p['v'], p['sigma_a'], np.asarray(p['nu_sigma_f'])/st.k, p['u'],
        [dict(q) for q in p['precursors']], 0.0, p['loop_time_s'], p['return_fraction'],
        p['scatter'], p['left'], p['right'], groups=G, chi_prompt=p['chi_prompt'])


def fission_block(st):
    p = st.problem
    G = int(p['groups'])
    betas, _ = flowing._precursor_arrays([dict(q) for q in p['precursors']], G)
    return sg._fission_block(st.n_cells, G, np.asarray(p['nu_sigma_f'], float),
                             np.asarray(p['chi_prompt'], float), betas)


def own_measures(st) -> tuple[float, float]:
    return R.measures(crit_block(st), fission_block(st), st.k, x_of(st))


def check_consistency(st, ref_B=None) -> None:
    """CR0-3 on a refined state (ref_B: the test author's B of the case)."""
    p = st.problem
    dx = np.asarray(st.mesh.cell_widths, float)
    nsf = np.asarray(p['nu_sigma_f'], float)
    assert abs(float(np.sum(nsf/st.k*np.asarray(st.phi0)*dx[None, :]))-1.0) <= 1e-14
    assert np.all(np.asarray(st.phi0) > 0) and np.all(np.asarray(st.psi0) > 0)
    assert abs(st.record['k_adjoint']-st.k) <= 1e-10*st.k
    B = fission_block(st) if ref_B is None else ref_B
    Fx = -(B@x_of(st))/st.k
    psi = np.concatenate([np.asarray(st.psi0).ravel(), np.asarray(st.psi0_C).ravel()])
    w = np.tile(dx, st.groups+st.families)
    assert abs(float(np.sum(psi*w*Fx))-1.0) <= 1e-13
    assert abs(st.record['production_critical']-1.0) <= 1e-14
    # the face currents are the refined flux's (recorded per production 1)
    D = np.asarray(p['D'])
    phi = np.asarray(st.phi0)
    pos = st.record['positivity']
    for side, j, sgn in (('left', 0, 1.0), ('right', -1, -1.0)):
        if p[side] == 'zero_flux':
            J = sgn*2.0*D[:, j]*phi[:, j]/dx[j]
            assert np.allclose(pos[f'face_current_{side}'], J, rtol=1e-14, atol=0), side
        else:
            assert pos[f'face_current_{side}'] is None
    rf = st.record['refine']
    assert set(rf) >= REFINE_KEYS
    assert rf['form'] == FORM and FORM in st.record['method']
    ratio, cw = own_measures(st)
    assert rf['critical_ratio_after'] == ratio
    assert rf['backward_error_componentwise_after'] == cw


# ===========================================================================
# CR0-2: the reference method itself
# ===========================================================================

def test_cr02_longdouble_is_extended():
    """The reference's residual needs x86 extended precision (or better):
    the test fails, not skips, without it."""
    assert R.longdouble_ok(), np.finfo(np.longdouble)


def test_cr02_reference_pencil_is_the_dense_d8_system():
    """The sparse pencil of lambda_refine_ref equals the dense one of
    tests/fv_percell_ref.py (another author's derivation of the same
    equations) at omega = 0, within 4 eps of the largest entry: TS-1-Fc
    (return fraction 0.5, reflecting right face) and TS-1-Fb."""
    import fv_percell_ref as F
    for key in ('TS-1-Fc', 'TS-1-Fb'):
        case = ts(key, 40)
        kw = case['kwargs']
        A0, B = R.pencil(case['widths'], case['D'], case['sigma_a'], case['nu_sigma_f'],
                         kw['chi_prompt'], kw['scatter'], case['precursors'], u=kw['u'],
                         left=kw['left'], right=kw['right'], loop_time_s=kw['loop_time_s'],
                         return_fraction=kw['return_fraction'])
        A0d, Bd = F.blocks(case['widths'], case['D'], case['v'], case['sigma_a'],
                           case['nu_sigma_f'], kw['chi_prompt'], kw['scatter'],
                           case['precursors'], u=kw['u'], omega=0.0, left=kw['left'],
                           right=kw['right'], loop_time_s=kw['loop_time_s'],
                           return_fraction=kw['return_fraction'])
        assert np.abs(A0.toarray()-A0d.real).max() <= 4*R_EPS*np.abs(A0d).max(), key
        assert np.abs(B.toarray()-Bd.real).max() <= 4*R_EPS*np.abs(Bd).max(), key


R_EPS = 2.0**-52


def test_cr02_reference_method_against_mpmath():
    """The reference iteration on TS-1-F at n = 20 cells (with its loop)
    against a dense bordered Newton solve at 30 digits (mpmath): k within
    1e-14 relative, x within 1e-13 per block; the reference is valid (the
    last two corrections <= 1e-14), positive, and its k is the dominant
    eigenvalue of the dense -A0^-1 B."""
    ref = ts_ref('TS-1-F', 20)
    assert ref['valid'] and ref['positive'], (ref['corrections_x'], ref['corrections_f'])
    mp = R.mp_eigenpair(ref['A0'], ref['B'], ref['c'], ref['k'], ref['x'])
    assert mp['residual'] <= 1e-25
    assert abs(ref['k']/mp['k_float']-1.0) <= 1e-14
    e = R.block_errors(ref['x'], mp['x_float'], ref['n'], ref['G'], ref['C'])
    assert max(e.values()) <= 1e-13, e
    w = np.linalg.eigvals(-np.linalg.solve(ref['A0'].toarray(), ref['B'].toarray()))
    w = w[np.argsort(-np.abs(w))]
    assert abs(w[0].real/ref['k']-1.0) <= 1e-12 and abs(w[0].imag) <= 1e-12*abs(w[0])
    assert abs(w[1]) < 0.999*abs(w[0])


@pytest.mark.parametrize('key,n', [('TS-1-F', 40), ('TS-1-Fc', 40), ('TS-1-Fb', 40),
                                   ('TS-1-F', 400)])
def test_cr02_synthetic_forward_errors(key, n):
    """CR0-2's bounds on the TS fixtures (refine 0 and 1): k within 1e-11,
    x per block within 1e-10 (refine 1; observed about 1e-14)."""
    ref = ts_ref(key, n)
    assert ref['valid'] and ref['positive']
    for refine in (0, 1):
        ek, ex = forward_errors(ts_state(key, n, refine), ref)
        assert ek <= 1e-11, (refine, ek)
        if refine:
            assert ex <= 1e-10, ex


# ===========================================================================
# CR0-3: consistency of a refined state (synthetic)
# ===========================================================================

@pytest.mark.parametrize('key,n', [('TS-1-F', 40), ('TS-1-Fc', 40), ('TS-1-Fb', 40),
                                   ('TS-1-F', 400)])
def test_cr03_synthetic_refined_state_consistent(key, n):
    st = ts_state(key, n, 1)
    check_consistency(st, ref_B=ts_ref(key, n)['B'])
    # the record's after values are cell_system's own, bit for bit
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2))
    assert st.record['refine']['critical_ratio_after'] == c.critical_residual
    assert st.record['refine']['backward_error_componentwise_after'] == c.critical_backward_error
    assert (crit_block(st)-c.block(0.0)).count_nonzero() == 0


@pytest.mark.parametrize('key', ['TS-1-F', 'TS-1-Fc'])
def test_cr03_record_fields_of_a_refined_state(key):
    """The record of refine = 1 against the refine = 0 run of the same
    inputs: k_eigensolver is its k bit for bit, dk_rel = k/k_eig - 1,
    dx0_max_rel the abs-max change of x0 over the abs-max of x0, the
    before values cell_system's on the eigensolver state (bit for bit);
    face currents of the refined flux; the method names the refinement;
    the adjoint is renormalized, not refined (its eigenvalues equal)."""
    s0, s1 = ts_state(key, 40, 0), ts_state(key, 40, 1)
    rf = s1.record['refine']
    assert rf['steps'] == 1 and isinstance(rf['steps'], int)
    assert rf['k_eigensolver'] == s0.k
    assert rf['dk_rel'] == s1.k/s0.k-1.0
    x0, x1 = x_of(s0), x_of(s1)
    assert rf['dx0_max_rel'] == float(np.abs(x1-x0).max()/np.abs(x0).max())
    c0 = ns.cell_system(s0, verified_band_rad_s=(1e-3, 1e2))
    assert rf['critical_ratio_before'] == c0.critical_residual
    assert rf['backward_error_componentwise_before'] == c0.critical_backward_error
    assert s1.record['method'].startswith(s0.record['method'])
    assert s1.record['method'] != s0.record['method'] and FORM in s1.record['method']
    assert np.array_equal(s1.eigenvalues, s0.eigenvalues)
    p = s1.problem
    D, dx = np.asarray(p['D']), np.asarray(s1.mesh.cell_widths)
    J0 = 2.0*D[:, 0]*np.asarray(s1.phi0)[:, 0]/dx[0]
    assert np.allclose(s1.record['positivity']['face_current_left'], J0, rtol=1e-14, atol=0)
    if p['right'] == 'zero_flux':
        JL = -2.0*D[:, -1]*np.asarray(s1.phi0)[:, -1]/dx[-1]
        assert np.allclose(s1.record['positivity']['face_current_right'], JL, rtol=1e-14,
                           atol=0)
    else:
        assert s1.record['positivity']['face_current_right'] is None
    assert s1.record['k_fv'] == s1.k
    assert s1.record['residual_forward'] <= 1e-14
    json.dumps(dict(s1.record), allow_nan=False)


def test_cr03_refine0_has_no_refine_key_and_equals_omitted():
    """refine omitted, 0 and numpy.int64(0) give the same state bit for
    bit, with no 'refine' key and no refinement in the method."""
    case = ts('TS-1-Fc', 40)
    a, b, c = lm(case), lm(case, refine=0), lm(case, refine=np.int64(0))
    for st in (a, b, c):
        assert 'refine' not in st.record and FORM not in st.record['method']
    for st in (b, c):
        assert st.k == a.k
        for f in ('phi0', 'C0', 'psi0', 'psi0_C', 'eigenvalues'):
            assert getattr(st, f).tobytes() == getattr(a, f).tobytes(), f
        assert json.dumps(dict(st.record), sort_keys=True) == \
            json.dumps(dict(a.record), sort_keys=True)


# ===========================================================================
# the refinement from a perturbed eigensolver pair (mutants MR1-MR5, MR14)
# ===========================================================================

def _perturbed(monkeypatch, ek: float, ex: float):
    """Make the forward eigensolver pair wrong: k x (1 + ek), the vector x
    (1 + ex sin^2(3 pi t)) (smooth, positive); the adjoint untouched."""
    orig = sg._real_mode

    def fake(w0, v0, nG, what):
        k, v = orig(w0, v0, nG, what)
        if what == 'forward':
            t = np.linspace(0.0, 1.0, v.size)
            return k*(1.0+ek), v*(1.0+ex*np.sin(3*np.pi*t)**2)
        return k, v
    monkeypatch.setattr(sg, '_real_mode', fake)


@pytest.mark.parametrize('key', ['TS-1-F', 'TS-1-Fb'])
def test_refine_restores_a_perturbed_pair(monkeypatch, key):
    """With k off by 5e-11 and x off by 1e-6, one step restores k to 1e-13
    and x to 1e-12 of the reference, with cw at roundoff, a production of
    1 and <psi0, F x0> = 1; the unrefined state keeps the error (so the
    perturbation is not vacuous); the record reports the step."""
    ref = ts_ref(key, 40)
    _perturbed(monkeypatch, 5e-11, 1e-6)
    s0 = lm(ts(key, 40))
    s1 = lm(ts(key, 40), refine=1)
    ek0, ex0 = forward_errors(s0, ref)
    assert ek0 >= 4e-11 and ex0 >= 1e-7
    ek1, ex1 = forward_errors(s1, ref)
    assert ek1 <= 1e-13 and ex1 <= 1e-12, (ek1, ex1)
    check_consistency(s1, ref_B=ref['B'])
    rf = s1.record['refine']
    assert rf['backward_error_componentwise_after'] <= 1e-15
    assert rf['backward_error_componentwise_before'] >= 1e-8
    assert abs(rf['dk_rel']+5e-11) <= 1e-13
    assert 1e-7 <= rf['dx0_max_rel'] <= 1e-5
    assert rf['k_eigensolver'] == s0.k
    c = ns.cell_system(s1, verified_band_rad_s=(1e-3, 1e2))
    assert c.critical_arm == 'both' and c.critical_backward_error <= 1e-15
    with pytest.raises(ValueError, match='not critical'):
        ns.cell_system(s0, verified_band_rad_s=(1e-3, 1e2))


def test_refine_steps_count(monkeypatch):
    """refine = 2 takes two steps: from x off by 1e-3 one step leaves cw
    above 2e-15, two bring it below 5e-16 (k and x at the reference)."""
    ref = ts_ref('TS-1-F', 40)
    _perturbed(monkeypatch, 5e-11, 1e-3)
    s1 = lm(ts('TS-1-F', 40), refine=1)
    s2 = lm(ts('TS-1-F', 40), refine=2)
    assert s1.record['refine']['backward_error_componentwise_after'] >= 3e-15
    assert s2.record['refine']['steps'] == 2
    assert s2.record['refine']['backward_error_componentwise_after'] <= 5e-16
    ek2, ex2 = forward_errors(s2, ref)
    assert ek2 <= 1e-13 and ex2 <= 1e-12
    assert '2 '+FORM in s2.record['method']


# ===========================================================================
# CR0-4: refusals; the adjoint check after the step (MR15)
# ===========================================================================

@pytest.mark.parametrize('bad', [True, False, -1, 1.0, '1', None, 1.5, np.float64(1.0)])
def test_cr04_refine_values_refused(bad):
    with pytest.raises(ValueError, match='refine must be an integer >= 0'):
        lm(ts('TS-1-F', 40), refine=bad)


def test_cr04_numpy_integer_accepted():
    st = lm(ts('TS-1-F', 40), refine=np.int64(1))
    assert st.record['refine']['steps'] == 1
    assert st.k == ts_state('TS-1-F', 40, 1).k


def test_cr04_nonfinite_step_refused(monkeypatch):
    """A solve of the bordered system that returns NaN (a monkeypatched
    splu used only for the (N + 1) system) raises ValueError."""
    orig = sg.splu
    N = 40*(2+3)

    class Bad:
        def __init__(self, lu):
            self.lu = lu

        def solve(self, b, *a, **k):
            return np.full_like(self.lu.solve(b, *a, **k), np.nan)

    def fake(M, *a, **k):
        lu = orig(M, *a, **k)
        return Bad(lu) if M.shape[0] == N+1 else lu
    monkeypatch.setattr(sg, 'splu', fake)
    with pytest.raises(ValueError, match='not finite'):
        lm(ts('TS-1-F', 40), refine=1)
    lm(ts('TS-1-F', 40))                      # the default path does not solve it


@pytest.mark.parametrize('f_scale', [-1.0, 0.0])
def test_cr04_step_with_nonpositive_inverse_k_refused(monkeypatch, f_scale):
    orig = sg._bordered_step
    monkeypatch.setattr(sg, '_bordered_step',
                        lambda A0, B, c, x, f: (orig(A0, B, c, x, f)[0], f_scale*f))
    with pytest.raises(ValueError, match='1/k <= 0|not finite'):
        lm(ts('TS-1-F', 40), refine=1)


@pytest.mark.parametrize('bad', [0.0, -1e-300, -0.5])
def test_cr04_nonpositive_refined_flux_refused(monkeypatch, bad):
    """A step returning a flux entry 0 or below raises, naming the
    refinement."""
    orig = sg._bordered_step

    def step(A0, B, c, x, f):
        xn, fn = orig(A0, B, c, x, f)
        xn = xn.copy()
        xn[57] = bad*abs(xn[57]) if bad else 0.0
        return xn, fn
    monkeypatch.setattr(sg, '_bordered_step', step)
    with pytest.raises(ValueError, match=r'refined FV mode \(bordered Newton, refine = 1\) '
                                         r'is not positive'):
        lm(ts('TS-1-F', 40), refine=1)


def test_cr04_adjoint_checked_against_the_refined_k(monkeypatch):
    """A step that moves k by 3e-10 (beyond the adjoint's 1e-10) raises:
    the adjoint is checked against the new k, not only the eigensolver's."""
    orig = sg._bordered_step
    monkeypatch.setattr(sg, '_bordered_step', lambda A0, B, c, x, f: (
        orig(A0, B, c, x, f)[0], orig(A0, B, c, x, f)[1]*(1.0+3e-10)))
    with pytest.raises(ValueError, match=r'adjoint eigenvalue .* differs from k_FV'):
        lm(ts('TS-1-F', 40), refine=1)


def test_cr04_adjoint_checked_against_the_eigensolver_k(monkeypatch):
    """An eigensolver k off by 3e-10 is refused even when the step repairs
    it (the adjoint is also checked against the eigensolver's k), and the
    default path refuses it as before."""
    _perturbed(monkeypatch, 3e-10, 0.0)
    with pytest.raises(ValueError, match='eigensolver k_FV'):
        lm(ts('TS-1-F', 40), refine=1)
    with pytest.raises(ValueError, match='adjoint eigenvalue'):
        lm(ts('TS-1-F', 40))


# ===========================================================================
# CR0-0: default paths bit for bit against the base 9a9acf0e
# ===========================================================================

def _base_export(dest: Path) -> Path:
    import tarfile
    env = _clean_env()
    try:
        p = subprocess.run(['git', '-C', str(ROOT), 'cat-file', '-e', f'{BASE_COMMIT}^{{commit}}'],
                           capture_output=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f'git is not available: {exc}')
    if p.returncode != 0:
        pytest.skip(f'the base commit {BASE_COMMIT} is not in this checkout')
    tar = dest/'base.tar'
    with open(tar, 'wb') as fh:
        p = subprocess.run(['git', '-C', str(ROOT), 'archive', '--format=tar', BASE_COMMIT, 'src'],
                           stdout=fh, stderr=subprocess.PIPE, timeout=300, env=env)
    assert p.returncode == 0, p.stderr
    with tarfile.open(tar) as tf:
        tf.extractall(dest/'base', filter='data')
    return dest/'base'/'src'


def _child(out: Path, pythonpath: str | None, p6d: Path | None) -> subprocess.Popen:
    env = _clean_env()
    if pythonpath is not None:
        env['PYTHONPATH'] = pythonpath+(os.pathsep+env['PYTHONPATH']
                                        if env.get('PYTHONPATH') else '')
    cmd = [sys.executable, str(GENERATOR), '--out', str(out)]
    if p6d is not None:
        cmd += ['--p6d', str(p6d)]
    return subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def test_cr00_default_paths_bitwise_against_base(tmp_path):
    """CR0-0: every StaticState field and record (refine omitted and 0) and
    every cell_system field, critical_residual and describe() (R4a0's new
    keys aside) equal the base's, both computed here (the P6d cases when
    the set is readable)."""
    base_src = _base_export(tmp_path)
    root = runs_root()
    p6d = None if root is None else root/P6D_SET
    procs = {'base': _child(tmp_path/'base.json', str(base_src), p6d),
             'head': _child(tmp_path/'head.json', None, p6d)}
    rec = {}
    for name, p in procs.items():
        _, err = p.communicate(timeout=600)
        assert p.returncode == 0, (name, err[-2000:])
        rec[name] = json.loads((tmp_path/f'{name}.json').read_text())
    assert Path(rec['base']['msrnoise']) == (base_src/'msrnoise').resolve()
    assert tmp_path.resolve() not in Path(rec['head']['msrnoise']).parents
    assert rec['base']['has_refine'] is False and rec['head']['has_refine'] is True
    assert rec['base']['new_fields'] == []
    assert rec['head']['new_fields'] == ['critical_arm', 'critical_backward_error',
                                         'describe.critical_arm',
                                         'describe.critical_backward_error',
                                         'describe.critical_backward_error_rtol']
    base, head = rec['base']['digests'], rec['head']['digests']
    assert sorted(head) == sorted(base)
    assert len(base) == (18 if p6d is not None else 14)
    bad = []
    for case, variants in base.items():
        assert sorted(head[case]) == ['omitted', 'refine0']
        b = variants['omitted']
        if 'cell_system' in b:
            assert not isinstance(b['cell_system'], str), (case, b['cell_system'])
        for v in ('omitted', 'refine0'):
            h = head[case][v]
            assert sorted(h) == sorted(b), (case, v)
            bad += [f'{case}/{v}/{f}' for f in b if h[f] != b[f]]
    assert not bad, f'{len(bad)} default fields differ from the base: {bad[:20]}'


S4_ENV = 'MSRNOISE_R4A0_S4'
S4_DIR = Path('wp2_surrogate/2026-12-01/n6-s4')
S4_SCRIPT_SHA = 'c6385ce13bccc175657697f63b09b2d9300255ce17a665ba53db287a645d767c'


def _strip_volatile(d):
    if isinstance(d, dict):
        return {k: _strip_volatile(v) for k, v in d.items()
                if k not in ('seconds', 'provenance')}
    if isinstance(d, list):
        return [_strip_volatile(v) for v in d]
    return d


def test_cr00_s4_spike_reproduces_on_owl(tmp_path):
    """Opt-in (MSRNOISE_R4A0_S4=1; a bitwise record of owl's SkylakeX
    kernel at six threads): the S4 spike, its sha256 the record manifest's,
    run on the msrnoise under test reproduces out/s4.json except its
    timings and provenance."""
    if os.environ.get(S4_ENV) != '1':
        pytest.skip(f'opt-in: {S4_ENV}=1 (owl only)')
    root = runs_root()
    if root is None or not readable_dir(root/S4_DIR) or \
            not readable_file(root/S4_DIR/'out'/'s4.json'):
        pytest.skip('the S4 record (00runs/wp2_surrogate/2026-12-01/n6-s4) is absent')
    d = root/S4_DIR
    script = d/'code'/'s4.py'
    assert hashlib.sha256(script.read_bytes()).hexdigest() == S4_SCRIPT_SHA
    man = json.loads((d/'out'/'manifest.json').read_text())
    assert man['script_sha256'] == S4_SCRIPT_SHA
    env = _clean_env()
    for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        env[v] = '6'
    env.pop('OPENBLAS_CORETYPE', None)
    p = subprocess.run([sys.executable, str(script), '--estimator-dir', str(d/'estimator'),
                        '--out', str(tmp_path/'out')], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    got = json.loads((tmp_path/'out'/'s4.json').read_text())
    want = json.loads((d/'out'/'s4.json').read_text())
    assert _strip_volatile(got) == _strip_volatile(want)


# ===========================================================================
# the P6d S10 states (CR0-1, CR0-2, CR0-3, CR0-5 (2), (3)); skip when absent
# ===========================================================================

RUNS_ENV = 'MSRNOISE_R4A_RUNS'
P6D_SET = Path('wp2_surrogate/2026-11-12/p6d/plane_sets/z_casmo-2')
P6D_SHA = '7f6f500556321837da5a2c9d25cded845d45da15ee884f6fd54f189400cdce72'
U_TM, TOTAL_TM = 170.027/9.4, 25.2          # TM-728 map (P6d)
U_E1, TOTAL_E1 = 170.027/8.46, 25.19        # E1 map (S10-F)
MESHES = (16, 32, 64)
VARIANTS = ('S10', 'S10-F', 'S10-N')
LOOP_STATES = [(v, m) for v in VARIANTS for m in MESHES]
STATIC_STATES = [(v, m) for v in ('S10', 'S10-N') for m in MESHES]


@functools.lru_cache(maxsize=None)
def runs_root():
    """00runs holding the P6d set: MSRNOISE_R4A_RUNS, else this checkout's
    or the main checkout's (git rev-parse --git-common-dir, no GIT_*);
    called inside tests only (P6 of test_path_probe)."""
    cands = []
    if os.environ.get(RUNS_ENV):
        cands.append(Path(os.environ[RUNS_ENV]))
    else:
        cands.append(ROOT/'00runs')
        try:
            p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--git-common-dir'],
                               capture_output=True, text=True, timeout=30, env=_clean_env())
            if p.returncode == 0:
                common = Path(p.stdout.strip())
                main = (common if common.is_absolute() else ROOT/common).resolve().parent
                cands.append(main/'00runs')
        except (OSError, subprocess.SubprocessError):
            pass
    for c in cands:
        if readable_dir(c/P6D_SET) and readable_file(c/P6D_SET/'surrogate.npz'):
            return c
    return None


@functools.lru_cache(maxsize=None)
def p6d_set() -> sg.SurrogateSet:
    root = runs_root()
    if root is None:
        pytest.skip('the P6d CASMO-2 plane set (00runs/wp2_surrogate/2026-11-12/p6d) is absent')
    d = root/P6D_SET
    assert hashlib.sha256((d/'surrogate.npz').read_bytes()).hexdigest() == P6D_SHA
    return sg.read(d)


@functools.lru_cache(maxsize=None)
def paper_b_families() -> tuple:
    """Paper B's six families (scripts/msre_feedback_compare.py
    derived_model of configs/feedback/msre_235u.yaml), beta_ih = beta_i in
    both groups, the set's delayed chi (card D3.3)."""
    name = 'msre_feedback_compare_r4a0_under_test'
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/'msre_feedback_compare.py')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    dm = mod.derived_model(mod.load_config(ROOT/'configs'/'feedback'/'msre_235u.yaml')['cfg'])
    s = p6d_set()
    assert len(dm['beta']) == 6 and abs(dm['beta_total']-6.66e-3) <= 1e-15
    return tuple({'beta': [float(b), float(b)], 'chi': s.chi_delayed[i].tolist(),
                  'lambda': float(lam)}
                 for i, (b, lam) in enumerate(zip(dm['beta'], dm['decay_constants_per_s'])))


@functools.lru_cache(maxsize=None)
def s10_case(variant: str, m: int, static: bool) -> dict:
    s = p6d_set()
    L = float(s.z_edges_cm[-1]-s.z_edges_cm[0])
    fam = list(s.precursors()) if variant == 'S10-N' else [dict(p) for p in paper_b_families()]
    if static:
        u, loop = sg.STAGNANT_U, None
    else:
        u, total = (U_E1, TOTAL_E1) if variant == 'S10-F' else (U_TM, TOTAL_TM)
        loop = total-L/u
    ca = s.cell_arrays(m, u)
    return dict(widths=np.asarray(ca['mesh'].cell_widths, float),
                centers=np.asarray(ca['mesh'].cell_centers, float), D=ca['D'], v=ca['v'],
                sigma_a=ca['sigma_a'], nu_sigma_f=ca['nu_sigma_f'], precursors=fam,
                kwargs=dict(u=ca['u'], scatter=ca['scatter'], chi_prompt=ca['chi_prompt'],
                            groups=ca['groups'], left='zero_flux', right='zero_flux',
                            loop_time_s=loop, return_fraction=1.0))


@functools.lru_cache(maxsize=None)
def s10_state(variant: str, m: int, static: bool, refine: int):
    return lm(s10_case(variant, m, static), refine=refine)


@functools.lru_cache(maxsize=None)
def s10_ref(variant: str, m: int, static: bool) -> dict:
    return ref_of(s10_case(variant, m, static))


@pytest.mark.parametrize('variant,m', LOOP_STATES)
def test_cr01_refined_loop_states(variant, m):
    """CR0-1 (i)-(iv) on the nine loop states (pytest -rP prints the
    refine = 0 values beside)."""
    st = s10_state(variant, m, False, 1)
    rf = st.record['refine']
    c = ns.cell_system(st, verified_band_rad_s=(1e-3, 1e2), name=f'{variant}-m{m}')
    assert c.critical_backward_error == rf['backward_error_componentwise_after']
    assert c.critical_residual == rf['critical_ratio_after']
    assert c.critical_backward_error <= 2e-15
    if m in (16, 32):
        assert c.critical_residual <= 1e-9
        assert c.critical_arm == 'both'
    else:
        assert c.critical_arm in ('both', 'backward_error')
    print(f'{variant} m={m}: refine=0 ratio {rf["critical_ratio_before"]:.3e} cw '
          f'{rf["backward_error_componentwise_before"]:.3e}; refine=1 ratio '
          f'{c.critical_residual:.3e} cw {c.critical_backward_error:.3e} arm {c.critical_arm}')


@pytest.mark.parametrize('variant,m,static', [(v, m, False) for v, m in LOOP_STATES]
                         + [(v, m, True) for v, m in STATIC_STATES])
def test_cr02_cr03_s10_states(variant, m, static):
    """CR0-2 (forward errors against the reference; refine 1 not worse
    than refine 0 by the floored factor-10 rule, not_worse_errors) and CR0-3
    on the fifteen states."""
    ref = s10_ref(variant, m, static)
    assert ref['valid'], (ref['corrections_x'][-2:], ref['corrections_f'][-2:])
    assert ref['positive']
    s0, s1 = s10_state(variant, m, static, 0), s10_state(variant, m, static, 1)
    ek0, ex0 = forward_errors(s0, ref)
    ek1, ex1 = forward_errors(s1, ref)
    print(f'{variant} m={m} static={static}: |dk| {ek0:.2e} -> {ek1:.2e}, x {ex0:.2e} -> '
          f'{ex1:.2e}; reference corrections {ref["corrections_x"][-2:]}')
    assert ek0 <= 1e-11 and ek1 <= 1e-11
    assert ex1 <= 1e-10
    assert not_worse_errors(s0, s1, ref) == []
    check_consistency(s1, ref_B=ref['B'])
    assert 'refine' not in s0.record


def test_cr05_s10_m64_arms():
    """CR0-5 (2): S10 at m = 64 unrefined is refused, its ratio and cw both
    over their bounds (the test's measures); refined it is accepted by the
    backward-error arm alone. (3): the refined state with nu_sigma_f x
    (1 + 1e-12) is refused, its cw near 5e-13."""
    s0, s1 = s10_state('S10', 64, False, 0), s10_state('S10', 64, False, 1)
    r0, cw0 = own_measures(s0)
    assert r0 > 2e-9 and cw0 > 4e-15, (r0, cw0)
    with pytest.raises(ValueError, match='not critical') as e:
        ns.cell_system(s0, verified_band_rad_s=(1e-3, 1e2))
    assert 'componentwise backward error' in str(e.value) and CARD in str(e.value)
    c = ns.cell_system(s1, verified_band_rad_s=(1e-3, 1e2))
    assert c.critical_arm == 'backward_error'
    assert c.critical_residual > 1e-9 and c.critical_backward_error <= 1e-15
    prob = dict(s1.problem)
    prob['nu_sigma_f'] = np.asarray(prob['nu_sigma_f'])*(1.0+1e-12)
    off = dataclasses.replace(s1, problem=prob)
    _, cw = own_measures(off)
    assert 1e-13 <= cw <= 2e-12, cw
    with pytest.raises(ValueError, match='not critical'):
        ns.cell_system(off, verified_band_rad_s=(1e-3, 1e2))


def test_s10_families_and_maps():
    """The S10 inputs as the card's D3: paper B's six families with
    beta_T 6.66e-3 on both fissioning groups and the set's delayed chi;
    the TM-728 loop 25.2 s - L/u and the E1 loop 25.19 s - L/u; the
    slab of 188 slices, L = 373.0625 cm; the static states open."""
    s = p6d_set()
    L = float(s.z_edges_cm[-1]-s.z_edges_cm[0])
    assert s.n_regions == 188 and L == 373.0625 and s.families == 6
    fam = paper_b_families()
    assert math.isclose(sum(f['beta'][0] for f in fam), 6.66e-3, rel_tol=1e-14)
    assert all(f['beta'][0] == f['beta'][1] for f in fam)
    c = s10_case('S10', 16, False)
    assert c['kwargs']['loop_time_s'] == TOTAL_TM-L/U_TM
    assert s10_case('S10-F', 16, False)['kwargs']['loop_time_s'] == TOTAL_E1-L/U_E1
    assert s10_case('S10-N', 16, True)['kwargs']['loop_time_s'] is None
    assert s10_case('S10-N', 16, True)['kwargs']['u'] == sg.STAGNANT_U
    assert c['widths'].size == 188*16
