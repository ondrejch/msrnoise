"""TASK-20261015-01 P4a: the FV lambda-mode, static_state and
static_comparison of msrnoise.surrogate (criteria S3-S6).

References are the test author's (``tests/fv_percell_ref.py``): the dense
FV block and its fission part B transcribed from the documented
discretization, dense eigenpairs of -A0^-1 B (numpy) or a power iteration
on the test author's sparse assembly, the discrete closed form of the
bare slab, a double-precision multiple-shooting criticality of the
precursor-free TS-1 slab (and the same in mpmath when importable), and
transcriptions of S4's quantities from the card's text.

* lambda_mode against the dense reference (both eigen paths: ARPACK above
  16 unknowns, dense eig at or below): k_FV, the three leading
  eigenvalues and the ratio |w1| / |w0|, phi0 and C0 at unit production of
  the critical system, the adjoint as the transposed (bilinear) left null
  vector of A0 + B / k on a non-uniform mesh (density y / dx), its
  normalization <psi0, F x0> = 1 with the precursor rows of F, the record's
  productions, positivity ratios and face currents (None on a reflecting
  face, each face from its own boundary cell); group-dependent
  delayed fractions and chi_d != chi_p, so the prompt term's
  (1 - beta_h) by FISSIONING group and the scaled precursor production
  are both visible. The transposed solve is pinned in the source
  (AGENTS.md: ``trans='T'``, never ``'H'``); numerically trans='H' is
  equivalent here (lambda_mode builds the real steady block and refuses
  an imaginary part, so 'H' = 'T' bit for bit; P4b's omega > 0 is where it
  becomes live).
* Refusals: a non-positive forward or adjoint flux in any group or cell
  (a zero of either sign included: a group without a source), an adjoint
  eigenvalue off by 1e-8 relative (accepted at 1e-12), a
  complex dominant eigenvalue, faces other than zero_flux / reflecting,
  u <= 0, no fission (the eigen calls are wrapped to tamper the results;
  the physical modes are Perron-positive, so no physical input reaches
  these branches).
* S3 (a): the bare 2-G slab (msr_2g_flowing coefficients, L = 100 cm, its
  family) against ``literature.b5_k``: |1/k_FV - 1/k| <= 5e-7 at n = 800
  and order >= 1.9 (200 -> 400); against the discrete closed form
  (B_h^2 = (4/dx^2) sin^2(pi dx / 2L), exact for the zero_flux FV) within
  5e-11.
* S3 (b): TS-1 with one family (beta 6.5e-3, chi_d (0.9, 0.1), lambda
  0.08 /s) against the precursor-free exact s with chi_tot = (1 - beta)
  chi_p + beta chi_d: |1/k_FV - s| <= 2e-5 at dz = 0.25 cm, Richardson
  (0.5, 0.25) within 1e-6 of s, order >= 1.8. Opt-in
  (``MSRNOISE_WP2_P4A_FULL=1``): s from the card's reference
  ``flowing.critical_nu_sigma_f(regions, steady='multiple_shooting')``.
* S3 (c): D8's positivity and face-current signs hold; the second
  eigenvalue's ratio is recorded and equals the dense reference's.
* static_state on a synthetic 'z' set (unequal slices, an upscatter, a
  reflector region): zero_flux faces, open inlet, m and u honoured, the
  D13 labels, STATIC_NOTE (S5) and the sha256 in the record.
* static_comparison on that set: every S4 quantity against the test
  author's transcription (Delta rho = 1e5 (1/k_CE - 1/k_FV), F per slice
  at unit totals with the cell widths, e_F / e_phi / e_J with abs-max
  denominators, Fick's current with the harmonic face D and flux / dz, the
  per-slice balance over the removal rate, Richardson on 1/k with the two
  finest meshes), and its refusals.
* The runs of record (``00runs/``, skipped when absent or unreadable):
  the P4a run of record bound by its sha256 list; S4 pinned as recorded,
  the stop included (Delta rho +2726.2 pcm, CASMO-2, m = 8, past the
  2000 pcm band: "STOP for owner", not a pass); S4 re-derived from the P3
  record surrogates (static_state + static_comparison against the record;
  k_FV of all three structures by the test author's own assembly and power
  iteration; e_J, the balance and e_F by the test author's own code); S6
  re-derived from the five single-replica CASMO-2 sets (se 13.886 pcm).
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import fv_percell_ref as R
from msrnoise import flowing, literature
from msrnoise import surrogate as sg
from msrnoise.mesh import Mesh1D
from path_probe import readable_dir, readable_file

ROOT = Path(__file__).resolve().parents[1]
FULL = os.environ.get('MSRNOISE_WP2_P4A_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_WP2_P4A_FULL=1')
try:
    import mpmath
except ImportError:                     # a venv without the test extra (mpmath since 2026-10-31)
    mpmath = None


def mesh_of(widths) -> Mesh1D:
    w = np.asarray(widths, dtype=float)
    return Mesh1D(R.centres(w), w, length=float(w.sum()))


def prec_arrays(prec, G):
    beta = np.array([p['beta'] for p in prec], dtype=float).reshape(len(prec), G)
    chi = np.array([p['chi'] for p in prec], dtype=float).reshape(len(prec), G)
    lam = np.array([p['lambda'] for p in prec], dtype=float)
    return beta, chi, lam


# ================================================================ small systems
def small_system(n: int, *, seed: int = 5):
    """G = 2, two families (beta by fissioning group differs, chi_d != chi_p),
    three regions on non-uniform cells (reflector | core | reflector),
    per-cell scatter with an upscatter and an in-group diagonal, D != 1."""
    r = np.random.default_rng(seed)
    w = r.uniform(0.6, 1.4, n)*(30.0/n)
    x = R.centres(w)
    core = (x > 0.25*w.sum()) & (x < 0.75*w.sum())
    G = 2
    D = np.where(core, [[1.4], [0.45]], [[1.25], [0.2]])
    v = np.where(core, [[1.8e7], [3.0e5]], [[1.7e7], [2.8e5]])
    sa = np.where(core, [[2.5e-3], [5.5e-2]], [[6.0e-4], [1.8e-2]])
    ns = np.where(core, [[4.0e-3], [1.2e-1]], [[0.0], [0.0]])
    chi = np.where(core, [[0.98], [0.02]], [[1.0], [0.0]])
    S = np.zeros((G, G, n))
    S[1, 0] = np.where(core, 1.9e-2, 3.0e-2)*np.linspace(1.1, 0.9, n)
    S[0, 1] = np.where(core, 0.0, 2.0e-4)
    S[0, 0] = 1.0e-3                         # in-group: cancels in the out-scatter
    prec = [dict(beta=[2.0e-3, 6.0e-3], chi=[0.7, 0.3], **{'lambda': 0.05}),
            dict(beta=[1.0e-3, 4.0e-4], chi=[0.95, 0.05], **{'lambda': 1.2})]
    return w, D, v, sa, ns, chi, S, prec


def run_both(n, *, u=1e-8, left='zero_flux', right='zero_flux', seed=5):
    w, D, v, sa, ns, chi, S, prec = small_system(n, seed=seed)
    st = sg.lambda_mode(mesh_of(w), D, v, sa, ns, prec, u=u, scatter=S, chi_prompt=chi,
                        groups=2, left=left, right=right)
    A0, B = R.blocks(w, D, v, sa, ns, chi, S, prec, u=u, left=left, right=right)
    return st, (w, D, v, sa, ns, chi, S, prec), A0.real, B.real


# (n, u, left, right): the ARPACK path (N > 16) and the dense path (n = 4, N = 16)
SMALL_CASES = [(24, 1e-8, 'zero_flux', 'zero_flux'), (24, 0.5, 'zero_flux', 'zero_flux'),
               (20, 0.3, 'reflecting', 'zero_flux'), (4, 0.2, 'zero_flux', 'reflecting')]


@pytest.fixture(scope='module', params=SMALL_CASES, ids=lambda c: f'n{c[0]}-u{c[1]}-{c[2]}')
def small(request):
    n, u, left, right = request.param
    st, data, A0, B = run_both(n, u=u, left=left, right=right)
    w = data[0]
    nG = 2*n
    wv, x, wa0, y = R.dense_lambda_mode(A0, B, nG)
    return dict(st=st, data=data, A0=A0, B=B, w_ref=wv, x=x, y=y, k_adj_ref=wa0, n=n,
                u=u, left=left, right=right, nG=nG, dx=w)


def test_lambda_mode_k_and_eigenvalues(small):
    st, w_ref = small['st'], small['w_ref']
    k = float(w_ref[0].real)
    assert abs(w_ref[0].imag) == 0.0 and k > 0
    assert st.k == pytest.approx(k, rel=1e-12)
    assert 0.7 < st.k < 0.95 or 1.05 < st.k < 1.5           # k far from 1
    ev = np.asarray(st.eigenvalues)
    assert ev.size >= 2
    m = min(3, ev.size)
    np.testing.assert_allclose(np.abs(ev[:m]), np.abs(w_ref[:m]), rtol=1e-9)
    ratio = st.record['second_to_first_ratio']
    assert ratio == pytest.approx(abs(w_ref[1])/abs(w_ref[0]), rel=1e-9)
    assert 0.0 < ratio < 1.0
    assert st.record['k_fv'] == st.k
    eig = np.array(st.record['eigenvalues'])
    np.testing.assert_array_equal(eig[:, 0] + 1j*eig[:, 1], ev)


def test_lambda_mode_state_normalization(small):
    """phi0 and C0 equal the dense eigenvector at unit production of the
    critical system, sum_g int (nu_sigma_f/k) phi0 dx = 1 (D8), with the
    unscaled production equal to k."""
    st, (w, D, v, sa, ns, chi, S, prec), n, nG = (small['st'], small['data'], small['n'],
                                                   small['nG'])
    k = st.k
    x = small['x']
    phi = x[:nG].reshape(2, n)
    prod = float(((ns/k)*phi*w).sum())
    x0 = x/prod
    phi0, C0 = x0[:nG].reshape(2, n), x0[nG:].reshape(len(prec), n)
    assert np.abs(st.phi0-phi0).max() <= 1e-10*np.abs(phi0).max()
    assert np.abs(st.C0-C0).max() <= 1e-10*np.abs(C0).max()
    assert float(((ns/k)*st.phi0*w).sum()) == pytest.approx(1.0, abs=1e-13)
    assert st.record['production_critical'] == pytest.approx(1.0, abs=1e-13)
    assert st.record['production_unscaled'] == pytest.approx(k, rel=1e-13)
    np.testing.assert_array_equal(st.nu_sigma_f_critical(), ns/k)
    # the critical system's balance, with the test author's matrices
    xs = np.concatenate([st.phi0.ravel(), st.C0.ravel()])
    res = small['A0']@xs + (small['B']@xs)/k
    assert np.abs(res).max() <= 1e-11*np.abs(small['A0']@xs).max()


def test_lambda_mode_precursors_at_their_balance(small):
    """C0 solves its own upwind balance with the CRITICAL production:
    (lambda + u/dx_i) C_i - (u/dx_i) C_i-1 = sum_h beta_ih (ns_h/k) phi0_h,
    open inlet (C_-1 = 0)."""
    st, (w, D, v, sa, ns, chi, S, prec) = small['st'], small['data']
    beta, _, lam = prec_arrays(prec, 2)
    u = small['u']
    for i in range(len(prec)):
        src = (beta[i][:, None]*ns/st.k*st.phi0).sum(axis=0)
        C = st.C0[i]
        lhs = (lam[i]+u/w)*C - np.concatenate([[0.0], u/w[1:]*C[:-1]])
        assert np.abs(lhs-src).max() <= 1e-12*np.abs(src).max()


def test_lambda_mode_adjoint_is_the_transposed_left_vector(small):
    """psi0 dx (flux and precursor parts) is the left null vector of
    A0 + B/k (bilinear transpose), equal to the dense left eigenvector, and
    <psi0 dx, F x0> = 1 with F = -B/k including the precursor rows."""
    st, w, n, nG = small['st'], small['dx'], small['n'], small['nG']
    C = st.families
    yv = np.concatenate([(st.psi0*w).ravel(), (st.psi0_C*w).ravel()])
    A0, B, k = small['A0'], small['B'], st.k
    res = A0.T@yv + (B.T@yv)/k
    assert np.abs(res).max() <= 1e-11*np.abs(A0.T@yv).max()
    yref = small['y']
    j = int(np.argmax(np.abs(yref[:nG])))
    assert np.abs(yv/yv[j]-yref/yref[j]).max() <= 1e-9*np.abs(yref/yref[j]).max()
    x0 = np.concatenate([st.phi0.ravel(), st.C0.ravel()])
    Fx0 = -(B@x0)/k
    assert float(yv@Fx0) == pytest.approx(1.0, rel=1e-12)
    # the precursor rows of F x0 carry a visible share of the normalization
    share = abs(float(yv[nG:]@Fx0[nG:]))
    assert C == 0 or share > 1e-6
    assert st.record['k_adjoint'] == pytest.approx(k, rel=1e-10)
    assert st.record['adjoint_relative_difference'] <= 1e-12
    assert np.all(st.psi0 > 0)


def _check_face_currents(pos, faces, J0, JL):
    """The record's face currents: on a zero-flux face the list of the
    per-group J (per unit production), on a reflecting face None (its FV
    face current is 0; since 08ffe0b, REV-5c61027-03), never 0 or NaN;
    JSON-safe either way."""
    for side, face, ref in (('left', faces[0], J0), ('right', faces[1], JL)):
        rec = pos[f'face_current_{side}']
        if face == 'reflecting':
            assert rec is None, (side, rec)
        else:
            assert face == 'zero_flux'
            assert isinstance(rec, list) and len(rec) == ref.size
            np.testing.assert_allclose(rec, ref, rtol=1e-10)
    js = json.loads(json.dumps({k: pos[k] for k in ('face_current_left', 'face_current_right')},
                               allow_nan=False))
    assert js['face_current_left'] == pos['face_current_left']
    assert js['face_current_right'] == pos['face_current_right']


def test_lambda_mode_positivity_record(small):
    """D8: phi0 > 0 in every group and cell; the record's per-group
    min/max ratios and the face currents: on a zero-flux face J(0) =
    2 D phi_0/dx_0 > 0, J(L) = -2 D phi_n/dx_n < 0 (per unit production),
    on a reflecting face None (the mixed fixtures n20 reflecting | zero_flux
    and n4 zero_flux | reflecting; retargeted at 08ffe0b, which pinned the
    half-cell value on every face before)."""
    st, (w, D, *_) = small['st'], small['data']
    pos = st.record['positivity']
    assert pos['holds'] is True and np.all(st.phi0 > 0)
    np.testing.assert_allclose(pos['flux_min_over_max_per_group'],
                               st.phi0.min(axis=1)/st.phi0.max(axis=1), rtol=1e-12)
    np.testing.assert_allclose(pos['adjoint_min_over_max_per_group'],
                               st.psi0.min(axis=1)/st.psi0.max(axis=1), rtol=1e-12)
    J0 = 2.0*D[:, 0]*st.phi0[:, 0]/w[0]
    JL = -2.0*D[:, -1]*st.phi0[:, -1]/w[-1]
    assert np.all(J0 > 0) and np.all(JL < 0)
    _check_face_currents(pos, (small['left'], small['right']), J0, JL)
    assert st.record['left'] == small['left'] and st.record['right'] == small['right']
    assert st.record['u_cm_s'] == small['u'] and st.record['loop_time_s'] is None


@pytest.mark.parametrize('n, left, right', [(24, 'zero_flux', 'zero_flux'),
                                            (24, 'reflecting', 'reflecting'),
                                            (4, 'zero_flux', 'zero_flux')])
def test_face_currents_use_their_own_boundary_cell(n, left, right):
    """Each face's current takes D, phi and dx of its own boundary cell: in
    small_system the two reflectors have the same D, so here D is graded
    and the cell widths, D and phi0 differ at the two ends (guards); phi0
    is the test author's dense eigenvector at unit production (both
    reflecting: both entries None)."""
    w, D, v, sa, ns, chi, S, prec = small_system(n, seed=11)
    D = D*np.linspace(0.6, 1.5, n)[None, :]
    st = sg.lambda_mode(mesh_of(w), D, v, sa, ns, prec, u=0.4, scatter=S, chi_prompt=chi,
                        groups=2, left=left, right=right)
    A0, B = R.blocks(w, D, v, sa, ns, chi, S, prec, u=0.4, left=left, right=right)
    nG = 2*n
    _, x, _, _ = R.dense_lambda_mode(A0.real, B.real, nG)
    phi = x[:nG].reshape(2, n)
    phi0 = phi/float(((ns/st.k)*phi*w).sum())
    assert np.all(np.abs(st.phi0-phi0) <= 1e-9*np.abs(phi0))      # per entry
    assert abs(w[0]/w[-1]-1) > 0.05 and np.all(np.abs(D[:, 0]/D[:, -1]-1) > 0.5)
    J0 = 2.0*D[:, 0]*st.phi0[:, 0]/w[0]
    JL = -2.0*D[:, -1]*st.phi0[:, -1]/w[-1]
    assert np.all(np.abs(J0/JL+1) > 0.05)                # the two faces differ
    _check_face_currents(st.record['positivity'], (left, right), J0, JL)


def test_lambda_mode_problem_record(small):
    st, (w, D, v, sa, ns, chi, S, prec) = small['st'], small['data']
    p = st.problem
    for key, ref in (('D', D), ('v', v), ('sigma_a', sa), ('nu_sigma_f', ns),
                     ('chi_prompt', chi), ('scatter', S)):
        np.testing.assert_array_equal(p[key], ref)
    assert p['groups'] == 2 and p['u'] == small['u'] and p['loop_time_s'] is None
    assert st.groups == 2 and st.n_cells == small['n'] and st.families == len(prec)


def test_lambda_mode_k_sees_the_fissioning_group_beta():
    """The prompt term carries (1 - beta_h) of the fissioning group h:
    swapping the two groups' delayed fractions moves k by far more than
    the 1e-12 agreement with the dense reference (guard: beta differs by
    group in small_system)."""
    w, D, v, sa, ns, chi, S, prec = small_system(24)
    sw = [dict(p, beta=p['beta'][::-1]) for p in prec]
    k1 = sg.lambda_mode(mesh_of(w), D, v, sa, ns, prec, u=1e-8, scatter=S, chi_prompt=chi,
                        groups=2).k
    k2 = sg.lambda_mode(mesh_of(w), D, v, sa, ns, sw, u=1e-8, scatter=S, chi_prompt=chi,
                        groups=2).k
    assert abs(k1-k2) > 1e-6*k1


# ---------------------------------------------------------------- refusals
def _tamper(monkeypatch, which, fn):
    orig = sg._dominant

    def wrapped(apply, dense, N, what):
        w, V = orig(apply, dense, N, what)
        if what == which:
            w, V = fn(np.array(w), np.array(V))
        return w, V
    monkeypatch.setattr(sg, '_dominant', wrapped)


def _lm(n=24, **kw):
    w, D, v, sa, ns, chi, S, prec = small_system(n)
    return sg.lambda_mode(mesh_of(w), D, v, sa, ns, prec, u=kw.pop('u', 1e-8), scatter=S,
                          chi_prompt=chi, groups=2, **kw)


@pytest.mark.parametrize('n', [24, 4])
@pytest.mark.parametrize('where', ['last-group-interior', 'last-group-last-cell',
                                   'first-group-interior', 'last-group-interior-zero+',
                                   'last-group-interior-zero-', 'unsourced-group'])
def test_refuses_a_non_positive_forward_flux(monkeypatch, n, where):
    """A flux entry of the wrong sign in any group and cell is refused (the
    entry flipped is small, so the scaling by the largest entry stays); so
    is a ZERO entry, of either sign (REV-5258261-02: a test phi >= 0
    accepts both). Tampered: +0.0 and -0.0 are set, since the scaling by
    the largest entry can change the zero's sign (measured: n = 24 refuses
    -0.0 and +0.0, n = 4 +0.0 twice). 'unsourced-group' is untampered:
    small_system with chi_prompt (1, 0), no scatter and no precursors, so
    group 1 has no source and its flux is exactly zero in every cell
    (guard: the test author's dense reference; -0.0 at n = 24 and 4, the
    review's case); both eigen paths keep it exact (n = 4: dense eig,
    whose balancing isolates the zero rows of -A0^-1 B; n = 24: ARPACK,
    whose start vector is taken into the range of the operator, whose
    group-1 rows are zero). Refused on group 1, cell 0."""
    if where == 'unsourced-group':
        w, D, v, sa, ns, chi, S, prec = small_system(n)
        chi1 = np.vstack([np.ones(n), np.zeros(n)])
        A0, B = R.blocks(w, D, v, sa, ns, chi1, np.zeros((2, 2, n)), [], u=1e-8,
                         left='zero_flux', right='zero_flux')
        _, x, _, _ = R.dense_lambda_mode(A0.real, B.real, 2*n)
        assert np.all(x[n:2*n] == 0) and np.all(x[:n] > 0)        # guard
        with pytest.raises(ValueError, match=r'not positive: phi\[1, 0\] = '):
            sg.lambda_mode(mesh_of(w), D, v, sa, ns, [], u=1e-8, chi_prompt=chi1, groups=2)
        return
    g, i = {'last-group-interior': (1, n//2-1 if n > 4 else 1),
            'last-group-last-cell': (1, n-1), 'first-group-interior': (0, n-2),
            'last-group-interior-zero+': (1, n//2-1 if n > 4 else 1),
            'last-group-interior-zero-': (1, n//2-1 if n > 4 else 1)}[where]

    def flip(w, V):
        if where.endswith('zero+'):
            V[g*n+i, 0] = 0.0
        elif where.endswith('zero-'):
            V[g*n+i, 0] = -0.0
        else:
            V[g*n+i, 0] *= -1
        return w, V
    _tamper(monkeypatch, 'forward', flip)
    with pytest.raises(ValueError, match='not positive'):
        _lm(n)


@pytest.mark.parametrize('n', [24, 4])
def test_refuses_a_non_positive_adjoint_flux(monkeypatch, n):
    def flip(w, V):
        V[n+n-2, 0] *= -1
        return w, V
    _tamper(monkeypatch, 'adjoint', flip)
    with pytest.raises(ValueError, match='adjoint flux is not positive'):
        _lm(n)


@pytest.mark.parametrize('n', [24, 4])
def test_refuses_an_adjoint_eigenvalue_off_by_1e_8(monkeypatch, n):
    def off(w, V):
        w[0] *= 1+1e-8
        return w, V
    _tamper(monkeypatch, 'adjoint', off)
    with pytest.raises(ValueError, match='adjoint eigenvalue'):
        _lm(n)


def test_accepts_an_adjoint_eigenvalue_off_by_1e_12(monkeypatch):
    def off(w, V):
        w[0] *= 1+1e-12
        return w, V
    _tamper(monkeypatch, 'adjoint', off)
    st = _lm()
    assert st.record['adjoint_relative_difference'] == pytest.approx(1e-12, rel=0.05)


def test_refuses_a_complex_dominant_eigenvalue(monkeypatch):
    def cplx(w, V):
        w = w.astype(complex)
        w[0] = w[0]*(1+1e-6j)
        return w, V
    _tamper(monkeypatch, 'forward', cplx)
    with pytest.raises(ValueError, match='not real'):
        _lm()


def test_second_ratio_is_a_modulus_ratio(monkeypatch):
    """second_to_first_ratio = |w1| / |w0| (a negative w1 gives a positive
    ratio)."""
    def neg(w, V):
        w = w.astype(complex)
        w[1] = -abs(w[1])
        return w, V
    _tamper(monkeypatch, 'forward', neg)
    st = _lm()
    ev = np.asarray(st.eigenvalues)
    assert st.record['second_to_first_ratio'] == pytest.approx(abs(ev[1])/abs(ev[0]),
                                                               rel=1e-15)
    assert st.record['second_to_first_ratio'] > 0


@pytest.mark.parametrize('kw, msg', [(dict(left='vacuum'), 'face'),
                                     (dict(right='robin'), 'face'),
                                     (dict(u=0.0), 'u must be'), (dict(u=-1.0), 'u must be'),
                                     (dict(u=float('nan')), 'u must be')])
def test_lambda_mode_refusals(kw, msg):
    with pytest.raises(ValueError, match=msg):
        _lm(**kw)


def test_lambda_mode_refuses_no_fission():
    w, D, v, sa, ns, chi, S, prec = small_system(10)
    with pytest.raises(ValueError, match='no fission'):
        sg.lambda_mode(mesh_of(w), D, v, sa, 0.0*ns, prec, u=1e-8, scatter=S, chi_prompt=chi,
                       groups=2)


def test_adjoint_solve_is_the_transpose_in_source():
    """AGENTS.md: the importance is the TRANSPOSED solve (trans='T'),
    never trans='H'. Every solve with a trans keyword in lambda_mode says
    'T', and none says 'H' anywhere in the module. (Numerically 'H' is
    equivalent in P4a: A0 is real and lambda_mode refuses an imaginary
    part, so the two agree bit for bit.)"""
    src = inspect.getsource(sg.lambda_mode)
    tree = ast.parse(src.lstrip())
    vals = [kw.value.value for node in ast.walk(tree) if isinstance(node, ast.Call)
            for kw in node.keywords if kw.arg == 'trans']
    assert vals and all(v == 'T' for v in vals)
    mod = ast.parse(Path(sg.__file__).read_text())
    assert not [kw for node in ast.walk(mod) if isinstance(node, ast.Call)
                for kw in node.keywords
                if kw.arg == 'trans' and getattr(kw.value, 'value', None) == 'H']


# ================================================================ S3 (a)
MSR2G = dict(D=(1.45, 0.85), v=(1.8e7, 4.0e5), sigma_a=(2.0e-3, 1.73e-2),
             nu_sigma_f=(1.0e-3, 2.02e-2), sigma_r=8.3e-3)
MSR2G_FAMILY = [dict(beta=[6.4e-3, 6.4e-3], chi=[1.0, 0.0], **{'lambda': 0.0784})]
L_S3A = 100.0


def bare_slab(n):
    w = np.full(n, L_S3A/n)
    G = 2
    ones = np.ones((1, n))
    S = np.zeros((G, G, n))
    S[1, 0] = MSR2G['sigma_r']
    st = sg.lambda_mode(mesh_of(w), np.array(MSR2G['D'])[:, None]*ones,
                        np.array(MSR2G['v'])[:, None]*ones,
                        np.array(MSR2G['sigma_a'])[:, None]*ones,
                        np.array(MSR2G['nu_sigma_f'])[:, None]*ones, MSR2G_FAMILY,
                        u=sg.STAGNANT_U, scatter=S, chi_prompt=np.array([1.0, 0.0]), groups=2)
    return st


def two_group_k(B2):
    D1, D2 = MSR2G['D']
    a1, a2 = MSR2G['sigma_a']
    f1, f2 = MSR2G['nu_sigma_f']
    sr = MSR2G['sigma_r']
    return (f1 + f2*sr/(a2+D2*B2))/(a1+sr+D1*B2)


@pytest.fixture(scope='module')
def s3a():
    return {n: bare_slab(n) for n in (200, 400, 800)}


def test_b5_k_is_the_bare_two_group_closed_form():
    kb = literature.b5_k(H=L_S3A, D1=1.45, D2=0.85, nu_sigma_f1=1.0e-3, nu_sigma_f2=2.02e-2,
                         sigma_a1=2.0e-3, sigma_a2=1.73e-2, sigma_r=8.3e-3)
    assert kb == pytest.approx(two_group_k((math.pi/L_S3A)**2), rel=1e-15)


def test_s3a_against_b5_k(s3a):
    """S3 (a): |1/k_FV - 1/k| <= 5e-7 at n = 800, observed order >= 1.9
    (n = 200 -> 400); record: d(800) = -2.4096892e-7, order 2.000."""
    kb = literature.b5_k(H=L_S3A, D1=1.45, D2=0.85, nu_sigma_f1=1.0e-3, nu_sigma_f2=2.02e-2,
                         sigma_a1=2.0e-3, sigma_a2=1.73e-2, sigma_r=8.3e-3)
    d = {n: 1.0/st.k - 1.0/kb for n, st in s3a.items()}
    assert abs(d[800]) <= 5e-7
    assert math.log2(d[200]/d[400]) >= 1.9
    assert math.log2(d[400]/d[800]) >= 1.9
    assert d[800] == pytest.approx(-2.4096892e-07, abs=1e-12)


def test_s3a_against_the_discrete_closed_form(s3a):
    """The zero_flux FV Laplacian on uniform cells has the exact
    eigenvector sin(pi x_i / L) with B_h^2 = (4/dx^2) sin^2(pi dx/(2L)); with
    every neutron born fast the FV k is the closed form at B_h^2 (the family's
    advection at u = 1e-8 cm/s moves it by < 1e-12): within 5e-11."""
    for n, st in s3a.items():
        dx = L_S3A/n
        kh = two_group_k((4.0/dx**2)*math.sin(math.pi*dx/(2*L_S3A))**2)
        assert abs(1.0/st.k - 1.0/kh) <= 5e-11, n
        x = R.centres(np.full(n, dx))
        shape = np.sin(math.pi*x/L_S3A)
        for g in range(2):
            p = st.phi0[g]/st.phi0[g].max()
            assert np.abs(p-shape/shape.max()).max() <= 1e-7, (n, g)


def test_s3a_precursor_production_is_scaled_with_k(s3a):
    """In the static limit the precursors return the delayed neutrons at
    their production rate over k: C0 = beta (ns/k) phi0 / lambda to the
    advection's O(u/(lambda dx)) (u = 1e-8 cm/s)."""
    st = s3a[200]
    ns = np.array(MSR2G['nu_sigma_f'])[:, None]
    src = 6.4e-3*(ns/st.k*st.phi0).sum(axis=0)/0.0784
    assert np.abs(st.C0[0]-src).max() <= 1e-4*np.abs(src).max()


# ================================================================ S3 (b): TS-1, one family
TS1_CORE = dict(D=[1.4, 0.4], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 6.0e-2],
                nu_sigma_f=[3.0e-3, 9.0e-2], scatter=[[0.0, 0.0], [2.0e-2, 0.0]],
                chi_prompt=[1.0, 0.0])
TS1_REFL = dict(D=[1.3, 0.16], v=[1.8e7, 3.0e5], sigma_a=[5.0e-4, 2.0e-2],
                nu_sigma_f=[0.0, 0.0], scatter=[[0.0, 1.0e-4], [3.2e-2, 0.0]],
                chi_prompt=[1.0, 0.0])
BETA_B = 6.5e-3
FAMILY_B = [dict(beta=[BETA_B, BETA_B], chi=[0.9, 0.1], **{'lambda': 0.08})]
CHI_TOT_B = [(1-BETA_B)*1.0 + BETA_B*0.9, (1-BETA_B)*0.0 + BETA_B*0.1]
TS1_LAYERS = [(20.0, TS1_REFL), (40.0, TS1_CORE), (20.0, TS1_REFL)]
S_RECORD = 0.8053530551053381          # the run of record's critical_nu_sigma_f s


def ts1_state(dz):
    n = int(round(80.0/dz))
    w = np.full(n, dz)
    x = R.centres(w)
    inc = (x > 20.0) & (x < 60.0)
    arr = {k: np.where(inc, np.array(TS1_CORE[k], float)[:, None],
                       np.array(TS1_REFL[k], float)[:, None])
           for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    S = np.where(inc[None, None, :], np.array(TS1_CORE['scatter'])[:, :, None],
                 np.array(TS1_REFL['scatter'])[:, :, None])
    return sg.lambda_mode(mesh_of(w), arr['D'], arr['v'], arr['sigma_a'], arr['nu_sigma_f'],
                          FAMILY_B, u=sg.STAGNANT_U, scatter=S, chi_prompt=arr['chi_prompt'],
                          groups=2)


@pytest.fixture(scope='module')
def s3b():
    s = R.critical_s_regions_ms(TS1_LAYERS, CHI_TOT_B)
    return s, {dz: ts1_state(dz) for dz in (1.0, 0.5, 0.25)}


def test_s3b_reference_s(s3b):
    """The test author's multiple-shooting s equals the record's
    critical_nu_sigma_f value to 1e-12 (measured 5.5e-15)."""
    s, _ = s3b
    assert s == pytest.approx(S_RECORD, abs=1e-12)


@pytest.mark.skipif(mpmath is None, reason='mpmath is not importable')
def test_s3b_reference_s_in_mpmath(s3b):
    """The same s by single shooting in mpmath at 40 digits (1e-12;
    measured 2.2e-16)."""
    s, _ = s3b
    assert R.critical_s_regions(TS1_LAYERS, CHI_TOT_B) == pytest.approx(s, abs=1e-12)


def test_s3b_lambda_mode_against_s(s3b):
    """S3 (b): |1/k_FV - s| <= 2e-5 at dz = 0.25, Richardson (0.5, 0.25)
    within 1e-6, order >= 1.8 (record: 1.3295e-5, 2.068e-7, 1.932 and
    1.983)."""
    s, st = s3b
    d = {dz: 1.0/st[dz].k - s for dz in st}
    assert abs(d[0.25]) <= 2e-5
    assert abs((4*d[0.25]-d[0.5])/3) <= 1e-6
    assert math.log2(d[1.0]/d[0.5]) >= 1.8
    assert math.log2(d[0.5]/d[0.25]) >= 1.8
    assert d[0.25] == pytest.approx(1.3295458460627074e-05, rel=1e-7)
    assert (4*d[0.25]-d[0.5])/3 == pytest.approx(2.0678197898416073e-07, rel=1e-5)


def test_s3c_positivity_and_ratio(s3a, s3b):
    """S3 (c): D8's positivity and face-current signs hold on (a) and (b);
    the second eigenvalue's ratio is recorded (record: a 0.651612 /
    0.651594 / 0.651589, b 0.629293 / 0.629481 / 0.629532)."""
    rec = {('a', 200): 0.6516124423056068, ('a', 400): 0.6515939158827568,
           ('a', 800): 0.6515892842661909, ('b', 1.0): 0.6292928497691148,
           ('b', 0.5): 0.6294811374603544, ('b', 0.25): 0.6295324809265712}
    states = {**{('a', n): st for n, st in s3a.items()},
              **{('b', dz): st for dz, st in s3b[1].items()}}
    for key, st in states.items():
        pos = st.record['positivity']
        assert pos['holds'] and np.all(st.phi0 > 0) and np.all(st.psi0 > 0)
        assert all(j > 0 for j in pos['face_current_left'])
        assert all(j < 0 for j in pos['face_current_right'])
        assert st.record['second_to_first_ratio'] == pytest.approx(rec[key], rel=1e-9)


def test_s3c_ratio_against_dense():
    """The recorded ratio equals |w1|/|w0| of the test author's dense
    eigenvalues of -A0^-1 B (bare slab, n = 200)."""
    n = 200
    w = np.full(n, L_S3A/n)
    ones = np.ones((1, n))
    S = np.zeros((2, 2, n))
    S[1, 0] = MSR2G['sigma_r']
    arr = [np.array(MSR2G[k])[:, None]*ones for k in ('D', 'v', 'sigma_a', 'nu_sigma_f')]
    chi = np.array([[1.0], [0.0]])*ones
    A0, B = R.blocks(w, *arr, chi, S, MSR2G_FAMILY, u=sg.STAGNANT_U, left='zero_flux',
                     right='zero_flux')
    wv = np.linalg.eigvals(-np.linalg.solve(A0.real, B.real))
    wv = wv[np.argsort(-np.abs(wv))]
    st = bare_slab(n)
    assert st.k == pytest.approx(wv[0].real, rel=1e-12)
    assert st.record['second_to_first_ratio'] == pytest.approx(abs(wv[1])/abs(wv[0]),
                                                               rel=1e-10)


@full_only
def test_s3b_card_reference_critical_nu_sigma_f(s3b):
    """Opt-in: the card's reference, the precursor-free exact
    critical_nu_sigma_f(regions, steady='multiple_shooting') with chi_tot,
    equals the test author's s (1e-12) and so the S3 (b) bounds hold
    against it."""
    def med(m):
        return dict(D=m['D'], v=m['v'], sigma_a=m['sigma_a'], nu_sigma_f=m['nu_sigma_f'],
                    u=1e-2, scatter=m['scatter'], chi_prompt=CHI_TOT_B)
    regions = [dict(x0=0.0, x1=20.0, medium=med(TS1_REFL)),
               dict(x0=20.0, x1=60.0, medium=med(TS1_CORE)),
               dict(x0=60.0, x1=80.0, medium=med(TS1_REFL))]
    s_card, _ = flowing.critical_nu_sigma_f(med(TS1_CORE), [], 80.0, None, 1.0,
                                            regions=regions, left='zero_flux',
                                            right='zero_flux', steady='multiple_shooting')
    s, st = s3b
    assert s_card == pytest.approx(s, abs=1e-12)
    assert abs(1.0/st[0.25].k - s_card) <= 2e-5


# ================================================================ synthetic 'z' set
def _hx(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()


def synthetic_set(**edit) -> sg.SurrogateSet:
    """R = 4 slices of widths 6, 12, 26, 6 cm (z_lo = -40), G = 2, C = 2:
    region 1 a reflector (no fission), an upscatter in region 2, an in-group
    scatter in region 0, D varying by region, beta by fissioning group,
    chi_d != chi_p; CE flux, fission production (total 0.83, not 1) and
    axial currents arbitrary (group 1 negative on every face)."""
    D = np.array([[1.40, 0.80], [1.30, 0.55], [1.20, 0.60], [1.35, 0.70]])
    v = np.array([[1.8e+7, 4.0e+5], [1.7e+7, 3.9e+5], [1.6e+7, 3.8e+5], [1.6e+7, 3.7e+5]])
    sa = np.array([[2.0e-3, 1.7e-2], [2.1e-3, 1.8e-2], [2.2e-3, 1.9e-2], [2.0e-3, 1.6e-2]])
    ns = np.array([[2.0e-3, 3.0e-2], [0.0, 0.0], [2.2e-3, 3.2e-2], [1.9e-3, 2.9e-2]])
    scatter = np.array([[[1.0e-3, 0.0], [8.3e-3, 0.0]],
                        [[0.0, 0.0], [9.1e-3, 0.0]],
                        [[0.0, 2.0e-4], [7.7e-3, 0.0]],
                        [[0.0, 0.0], [8.0e-3, 0.0]]])
    arrays = dict(
        D=D, v=v, sigma_a=sa, sigma_t=sa+scatter.sum(axis=1), nu_sigma_f=ns,
        chi_prompt=np.array([[0.97, 0.03], [0.97, 0.03], [0.96, 0.04], [0.98, 0.02]]),
        scatter=scatter,
        flux=np.array([[3.1, 1.2], [0.8, 0.9], [2.9, 1.1], [1.3, 0.6]]),
        fission_production=np.array([0.31, 0.0, 0.39, 0.13]),
        beta=np.array([[2.1e-4, 1.5e-3], [1.4e-3, 3.0e-3]]),
        chi_delayed=np.array([[0.9, 0.1], [0.8, 0.2]]),
        lambda_=np.array([0.0124, 0.0305]),
        beta_region=np.zeros((4, 2, 2)), lambda_region=np.zeros((4, 2)),
        chi_fallback=np.array([False, True, False, False]),
        group_edges_ev=np.array([2.0e+7, 0.625, 1.0e-5]),
        z_edges_cm=np.array([-40.0, -34.0, -22.0, 4.0, 10.0]),
        axial_current=np.array([[0.05, -0.02], [0.02, -0.01], [-0.03, -0.04],
                                [0.11, -0.03], [-0.07, -0.01]]))
    prov = {'generator': 'openmc.mgxs', 'openmc_version': 'synthetic',
            'executable_sha256': _hx('exe'), 'libopenmc_sha256': _hx('lib'),
            'openmc_commit': 'synthetic', 'build_record_sha256': _hx('build'),
            'deck_path': 'synthetic/deck', 'deck_sha256': _hx('deck'),
            'cross_sections': 'synthetic.xml', 'cross_sections_sha256': _hx('xs'),
            'statepoint_sha256': [_hx('sp')], 'seeds': [1], 'particles': 1, 'batches': 2,
            'inactive': 1, 'mgxs': {}, 'tallied_structure': 'CASMO-2',
            'condensation': 'none', 'domain': {}, 'truncation': {}, 'host': 'synthetic'}
    arrays.update(edit)
    return sg.SurrogateSet(group_structure='CASMO-2', layout='z', provenance=prov, **arrays)


def my_cells(s: sg.SurrogateSet, m: int):
    """The test author's cell arrays: each region cut into m equal cells."""
    dz = np.diff(s.z_edges_cm)
    w = np.repeat(dz/m, m)
    reg = np.repeat(np.arange(s.n_regions), m)
    T = lambda a: np.ascontiguousarray(a[reg].T)              # noqa: E731
    S3 = np.ascontiguousarray(s.scatter[reg].transpose(1, 2, 0))
    return w, reg, T(s.D), T(s.v), T(s.sigma_a), T(s.nu_sigma_f), T(s.chi_prompt), S3


def my_state(s: sg.SurrogateSet, m: int, u: float = sg.STAGNANT_U):
    """k and phi0 (unit critical production) by the test author's dense
    lambda-mode: zero_flux faces, open inlet."""
    w, reg, D, v, sa, ns, chi, S3 = my_cells(s, m)
    A0, B = R.blocks(w, D, v, sa, ns, chi, S3, s.precursors(), u=u, left='zero_flux',
                     right='zero_flux')
    nG = s.groups*w.size
    wv, x, _, _ = R.dense_lambda_mode(A0.real, B.real, nG)
    k = float(wv[0].real)
    phi = x[:nG].reshape(s.groups, w.size)
    return k, phi/float(((ns/k)*phi*w).sum()), w, reg, ns


@pytest.fixture(scope='module')
def zset():
    return synthetic_set()


@pytest.mark.parametrize('m', [1, 2, 4])
def test_static_state_is_the_zero_flux_open_inlet_lambda_mode(zset, m):
    """static_state(m): k and phi0 equal the test author's dense lambda-mode
    of the m-cell slab (zero_flux faces, open inlet, u = 1e-8 cm/s)."""
    st = sg.static_state(zset, m)
    k, phi0, w, reg, ns = my_state(zset, m)
    assert st.k == pytest.approx(k, rel=1e-12)
    assert np.abs(st.phi0-phi0).max() <= 1e-10*np.abs(phi0).max()
    assert st.n_cells == m*zset.n_regions
    np.testing.assert_array_equal(st.region, reg)
    np.testing.assert_allclose(st.mesh.cell_widths, w, rtol=1e-15)
    rec = st.record
    assert rec['left'] == rec['right'] == 'zero_flux'
    assert rec['loop_time_s'] is None and 'open' in rec['inlet']
    assert rec['u_cm_s'] == sg.STAGNANT_U == 1e-8
    assert rec['m'] == m and rec['regions'] == zset.n_regions


def test_static_state_faces_and_inlet_are_visible(zset):
    """Guards for the test above: reflecting faces or a closed loop (at a
    speed where the loop matters) move k far beyond its 1e-12 agreement."""
    w, reg, D, v, sa, ns, chi, S3 = my_cells(zset, 2)
    kz = sg.static_state(zset, 2).k
    kr = sg.lambda_mode(mesh_of(w), D, v, sa, ns, zset.precursors(), u=1e-8, scatter=S3,
                        chi_prompt=chi, groups=2, left='reflecting', right='reflecting').k
    assert abs(kr-kz) > 1e-3*kz
    ko = sg.static_state(zset, 2, u=0.5).k
    kl = sg.lambda_mode(mesh_of(w), D, v, sa, ns, zset.precursors(), u=0.5, scatter=S3,
                        chi_prompt=chi, groups=2, loop_time_s=2.0).k
    assert abs(kl-ko) > 1e-6*ko


def test_static_state_honours_u(zset):
    st = sg.static_state(zset, 2, u=0.5)
    k, phi0, *_ = my_state(zset, 2, u=0.5)
    assert st.k == pytest.approx(k, rel=1e-12)
    assert st.record['u_cm_s'] == 0.5
    assert abs(st.k-sg.static_state(zset, 2).k) > 1e-6*st.k


def test_static_state_record_labels_and_note(zset):
    """D13 labels (generator, model_fidelity, the surrogate sha256, the
    state normalization, the approximation list), S5's note and the set's
    identity in the record."""
    rec = sg.static_state(zset, 2).record
    lab = rec['labels']
    assert lab['generator'] == 'openmc.mgxs'
    assert lab['model_fidelity'] == 'diffusion_surrogate'
    assert lab['surrogate_sha256'] == zset.sha256 == rec['surrogate_sha256']
    assert lab['normalization'] == sg.STATE_NORMALIZATION == rec['normalization']
    assert 'unit production' in lab['normalization']
    assert lab['approximations'] == list(zset.approximations)
    assert len(lab['approximations']) == 9
    assert rec['static_note'] == sg.STATIC_NOTE
    assert 'verifies no frequency response' in rec['static_note']
    assert rec['group_structure'] == 'CASMO-2'
    json.dumps(dict(rec))                        # JSON data


@pytest.mark.parametrize('bad', [0, -1, 1.5, True])
def test_static_state_refuses_bad_m(zset, bad):
    with pytest.raises(ValueError):
        sg.static_state(zset, bad)


@pytest.mark.parametrize('u', [0.0, -1e-3])
def test_static_state_refuses_non_positive_u(zset, u):
    with pytest.raises(ValueError):
        sg.static_state(zset, 2, u=u)


# ---------------------------------------------------------------- static_comparison
K_CE = 0.9876


def my_comparison(s: sg.SurrogateSet, ms, k_ce: float, fce_raw=None) -> dict:
    """The test author's transcription of S4 (card P4a, D11)."""
    out = {}
    fce = np.array(s.fission_production if fce_raw is None else fce_raw, dtype=float)
    fce = fce/fce.sum()
    prod_ce = float((s.nu_sigma_f*s.flux).sum())
    for m in ms:
        k, phi0, w, reg, ns = my_state(s, m)
        F = np.zeros(s.n_regions)
        Phi = np.zeros((s.n_regions, s.groups))
        for i, r in enumerate(reg):
            F[r] += (ns[:, i]*phi0[:, i]).sum()*w[i]
            Phi[r] += phi0[:, i]*w[i]
        P = F.sum()
        e = lambda a, b: float(np.abs(a-b).max()/np.abs(b).max())     # noqa: E731
        out[m] = dict(k=k, drho=1e5*(1/k_ce-1/k), F=F/P, e_F=e(F/P, fce),
                      e_phi=[e(Phi[:, g]/P, s.flux[:, g]/prod_ce) for g in range(s.groups)],
                      e_shape=[e(Phi[:, g]/Phi[:, g].sum(), s.flux[:, g]/s.flux[:, g].sum())
                               for g in range(s.groups)])
    dz = np.diff(s.z_edges_cm)
    ph = s.flux/dz[:, None]
    Df = 2*s.D[:-1]*s.D[1:]/(s.D[:-1]+s.D[1:])
    c = 0.5*(dz[1:]+dz[:-1])
    Jf = -Df*(ph[1:]-ph[:-1])/c[:, None]
    Jce = s.axial_current[1:-1]
    out['e_J'] = [float(np.abs(Jf[:, g]-Jce[:, g]).max()/np.abs(Jce[:, g]).max())
                  for g in range(s.groups)]
    out['J_fick'] = Jf
    G, Rn = s.groups, s.n_regions
    res = np.zeros((Rn, G))
    rem = np.zeros((Rn, G))
    bh = s.beta.sum(axis=0)
    for r in range(Rn):
        for g in range(G):
            out_g = sum(s.scatter[r, h, g] for h in range(G) if h != g)
            inn = sum(s.scatter[r, g, h]*s.flux[r, h] for h in range(G) if h != g)
            births = sum((s.chi_prompt[r, g]*(1-bh[h])
                          + sum(s.chi_delayed[i, g]*s.beta[i, h] for i in range(s.families)))
                         * s.nu_sigma_f[r, h]*s.flux[r, h] for h in range(G))
            rem[r, g] = (s.sigma_a[r, g]+out_g)*s.flux[r, g]
            leak = s.axial_current[r+1, g]-s.axial_current[r, g]
            res[r, g] = leak + rem[r, g] - inn - births/k_ce
    out['residual'] = res
    out['relative'] = np.where(rem > 0, res/np.where(rem > 0, rem, 1.0), np.nan)
    out['prod_over_k'] = prod_ce/k_ce
    return out


@pytest.fixture(scope='module')
def zcmp(zset):
    states = [sg.static_state(zset, m) for m in (2, 4, 8)]
    return sg.static_comparison(zset, states, K_CE), my_comparison(zset, (2, 4, 8), K_CE)


def test_comparison_per_state(zcmp):
    got, ref = zcmp
    for m in (2, 4, 8):
        g, r = got['states'][str(m)], ref[m]
        assert g['k_fv'] == pytest.approx(r['k'], rel=1e-12)
        assert g['inv_k_fv'] == 1.0/g['k_fv']
        assert g['delta_rho_pcm'] == pytest.approx(r['drho'], abs=1e-7)
        assert g['delta_rho_pcm'] == pytest.approx(1e5*(1/K_CE-1/g['k_fv']), abs=1e-9)
        np.testing.assert_allclose(g['F_unit_total'], r['F'], rtol=1e-9, atol=1e-13)
        assert sum(g['F_unit_total']) == pytest.approx(1.0, abs=1e-14)
        assert g['e_F'] == pytest.approx(r['e_F'], rel=1e-8)
        np.testing.assert_allclose(g['e_phi'], r['e_phi'], rtol=1e-8)
        np.testing.assert_allclose(g['e_phi_shape'], r['e_shape'], rtol=1e-8)
    assert got['m'] == [2, 4, 8]
    assert got['k_ce'] == K_CE


def test_comparison_delta_rho_sign():
    """Delta rho = 1e5 (1/k_CE - 1/k_FV): positive when the FV is the more
    reactive (k_FV > k_CE)."""
    s = synthetic_set()
    st = sg.static_state(s, 2)
    c = sg.static_comparison(s, st, 0.9*st.k)
    assert c['states']['2']['delta_rho_pcm'] > 0
    assert c['states']['2']['delta_rho_pcm'] == pytest.approx(1e5*(1/(0.9*st.k)-1/st.k),
                                                              rel=1e-12)


def test_comparison_richardson(zcmp):
    """Richardson on 1/k with the two finest meshes (4, 8), order 2:
    (4/k_8 - 1/k_4)/3; the observed order from (2, 4, 8)."""
    got, ref = zcmp
    rich = got['richardson']
    assert rich['pair'] == [4, 8] and rich['order_assumed'] == 2
    inv = (4/ref[8]['k'] - 1/ref[4]['k'])/3
    assert rich['inv_k_inf'] == pytest.approx(inv, rel=1e-12)
    assert rich['k_inf'] == pytest.approx(1/inv, rel=1e-12)
    assert rich['delta_rho_inf_pcm'] == pytest.approx(1e5*(1/K_CE-inv), abs=1e-7)
    d1 = abs(1/ref[2]['k']-1/ref[4]['k'])
    d2 = abs(1/ref[4]['k']-1/ref[8]['k'])
    assert rich['observed_order'] == pytest.approx(math.log2(d1/d2), rel=1e-6)
    assert rich['observed_order_meshes'] == [2, 4, 8]
    # visible: k-space extrapolation and p = 1 differ far above 1e-12
    assert abs((4*ref[8]['k']-ref[4]['k'])/3 - 1/inv) > 1e-9
    assert abs((2/ref[8]['k']-1/ref[4]['k']) - inv) > 1e-6


def test_comparison_richardson_pairs(zset):
    s2, s4, s8 = (sg.static_state(zset, m) for m in (2, 4, 8))
    r = sg.static_comparison(zset, [s4, s2], K_CE)['richardson']
    assert r['pair'] == [2, 4] and r['observed_order'] is None
    assert r['inv_k_inf'] == pytest.approx((4/s4.k-1/s2.k)/3, rel=1e-14)
    assert sg.static_comparison(zset, [s2, s8], K_CE)['richardson'] is None
    assert sg.static_comparison(zset, s8, K_CE)['richardson'] is None


def test_comparison_axial_current(zcmp):
    """Fick's law on the interior faces: J = -D_f (flux_r/dz_r -
    flux_r-1/dz_r-1)/c_f, D_f the harmonic face D, c_f the centre distance;
    e_J per group with abs-max denominators (group 1's CE currents are all
    negative)."""
    got, ref = zcmp
    ac = got['axial_current']
    np.testing.assert_allclose(np.array(ac['J_fick']), ref['J_fick'], rtol=1e-13, atol=0)
    np.testing.assert_allclose(ac['e_J'], ref['e_J'], rtol=1e-12)
    assert all(e > 0 for e in ac['e_J'])
    np.testing.assert_array_equal(np.array(ac['J_ce']), synthetic_set().axial_current[1:-1])


def test_comparison_balance(zcmp):
    """Per-slice per-group residual (J_r+1 - J_r) + (sigma_a + out) flux -
    in-scatter - births/k_CE, births with chi_p (1 - beta_h) + chi_d beta_ih
    by fissioning group; relative to the removal rate."""
    got, ref = zcmp
    bal = got['balance']
    np.testing.assert_allclose(np.array(bal['residual']), ref['residual'], rtol=1e-12,
                               atol=1e-15)
    rel = np.array(bal['relative'], dtype=float)
    np.testing.assert_allclose(rel, ref['relative'], rtol=1e-11, equal_nan=True)
    np.testing.assert_allclose(bal['max_abs_relative_per_group'],
                               np.nanmax(np.abs(ref['relative']), axis=0), rtol=1e-11)
    assert bal['sum_residual'] == pytest.approx(ref['residual'].sum(), rel=1e-12)
    assert bal['ce_production_over_k_ce'] == pytest.approx(ref['prod_over_k'], rel=1e-14)
    assert 'transverse' in bal['note']


def test_comparison_ce_fission_production_argument(zset):
    """A supplied CE production per slice is taken at unit total; refusals
    of a wrong shape, a negative entry and an all-zero production."""
    s2 = sg.static_state(zset, 2)
    raw = np.array([0.5, 0.0, 1.5, 0.25])
    got = sg.static_comparison(zset, s2, K_CE, ce_fission_production=raw)
    ref = my_comparison(zset, (2,), K_CE, fce_raw=raw)
    np.testing.assert_allclose(got['F_ce_unit_total'], raw/raw.sum(), rtol=1e-15)
    assert got['states']['2']['e_F'] == pytest.approx(ref[2]['e_F'], rel=1e-8)
    for bad in (np.ones(3), np.array([0.1, -0.1, 0.2, 0.3]), np.zeros(4)):
        with pytest.raises(ValueError):
            sg.static_comparison(zset, s2, K_CE, ce_fission_production=bad)


def test_comparison_labels_and_note(zcmp, zset):
    got, _ = zcmp
    assert got['static_note'] == sg.STATIC_NOTE
    assert got['labels']['surrogate_sha256'] == zset.sha256 == got['surrogate_sha256']
    assert got['labels']['model_fidelity'] == 'diffusion_surrogate'
    assert got['labels']['normalization'] == sg.COMPARISON_NORMALIZATION
    json.dumps(got)


def test_comparison_refusals(zset):
    s2, s4 = sg.static_state(zset, 2), sg.static_state(zset, 4)
    other = synthetic_set(D=synthetic_set().D*1.01)
    with pytest.raises(ValueError, match='another surrogate'):
        sg.static_comparison(other, [s2], K_CE)
    with pytest.raises(ValueError, match='same m'):
        sg.static_comparison(zset, [s2, sg.static_state(zset, 2)], K_CE)
    with pytest.raises(ValueError, match='differ in u'):
        sg.static_comparison(zset, [s2, sg.static_state(zset, 4, u=0.5)], K_CE)
    for k in (0.0, -1.0, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='k_ce'):
            sg.static_comparison(zset, [s4], k)
    w, reg, D, v, sa, ns, chi, S3 = my_cells(zset, 2)
    bare = sg.lambda_mode(mesh_of(w), D, v, sa, ns, zset.precursors(), u=1e-8, scatter=S3,
                          chi_prompt=chi, groups=2)
    with pytest.raises(ValueError):
        sg.static_comparison(zset, [bare], K_CE)
    with pytest.raises(ValueError):
        sg.static_comparison(zset, [], K_CE)


def test_comparison_without_axial_currents():
    s = synthetic_set(axial_current=None)
    c = sg.static_comparison(s, sg.static_state(s, 2), K_CE)
    assert c['axial_current'] is None and c['balance'] is None


# ================================================================ runs of record (00runs)
RUNS_ENV = 'MSRNOISE_WP2_P4A_RUNS'
P4A_REL = Path('wp2_surrogate')/'2026-10-20'/'p4a'
P3_REL = Path('wp2_surrogate')/'2026-10-20'/'p3'
P4A_MANIFEST_SHA256 = '8eb1f7942333fc605e3d5764b5f6d2db8d0703a90e903a09134c1f8766aa049e'
P4A_RUN_RECORD_SHA256 = '36598eb8fba3c2c2f1594093b7022d5f1a9ea84d0b3f0011f25ec759aaf822b6'
P4A_S4_NATIVE_SHA256 = '12fb2cd6a51325081c3a98a0b1447fb1bf9fae63d84045268f6042a998edf729'
P4A_DIAG_SHA256 = 'f9a65e31e19485f9eefd8c28fb740ecdfc90309f23a9e0b5275d395a984c37a3'
# the blobs of 5c61027 (file sha256), as the card's DF1 states
SRC_SHA256 = {'flowing.py': '8c853253f6e1d8a52091a489df646a9273d11cfd35a262aec80ba976fed0b9df',
              'surrogate.py': 'b27d212a3f535436fc0c861b056051d00a70c40ac2356af923ed758feeaf7bfe'}
CE_REFERENCE_SHA256 = '67d7f34e97c419da4794ae42c130edcf099b07a48e0c381c1432a68a68b912a0'
RECORD_SETS = {'casmo-2': 'c483c2f8d2c8a6005f30821b448f78a8d2d62cbee02000fd02864968438ea7ee',
               'casmo-4': '93f7ec5e517877d4d8d9ac4266168be9e82882339e0afd7b6347b3e513906108',
               'casmo-8': '7c042dcd73868c3fd92a186f8bf7b36e9b560710e846f564f9a18e6e976abc0a'}
REPLICA_SETS = {2101: '1ee7c3ce42b4b203405b3a3112bf905f42cbe711d64784970c6a6abb8642109a',
                2102: 'bda3955fa8d575a67625c100db586b2080dd6cab035d6971db7dabd2749fcc04',
                2103: '1ee74e4fb40a81ad130e92bb7443c15d9c5bd0777692ea168508718a7b8a5444',
                2104: '19f6e8a5c9591e243994fe1c2c6bf296daa30681a3d40721cf5a61c78200c62e',
                2105: '7d4bab87c2494bf626716d44c3a707ade5cee2cf8c02f4217797a04151bf2112'}
K_COMBINED = 0.9944825753093116
# S4 of record (native/s4.json; the Haswell leg agrees to 2e-9 pcm), CASMO-2 at m = 8
S4_RECORD = dict(delta_rho_pcm=2726.214539249949, k_fv_m8=1.022196077906976,
                 k_inf=1.0221852359682286, delta_rho_inf_pcm=2725.176907779103,
                 observed_order=1.9954640187212074, e_F=0.01757249203379659,
                 e_J=(0.21763412203318838, 0.3497101235615709),
                 balance_max_rel=(0.007002307500441628, 0.05180492951212225),
                 sum_residual=-0.0038385487586605808, delta_rho_L_pcm=367.5881398789724)
S4_OTHER = {'casmo-4': 2500.9958947521004, 'casmo-8': 2391.155979687365}
S6_RECORD = dict(se_rho_pcm=13.88645426128092, F_ratio=0.0014221078661968399)


def _clean_env() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _runs_root() -> Path | None:
    """The 00runs holding both records: MSRNOISE_WP2_P4A_RUNS if set, else
    00runs of this checkout or of the main worktree of a linked one (git
    rev-parse --git-common-dir, no GIT_* variable). Unreadable is absent."""
    if os.environ.get(RUNS_ENV):
        cands = [Path(os.environ[RUNS_ENV])]
    else:
        cands = [ROOT/'00runs']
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
        if readable_file(c/P4A_REL/'manifest.json') and readable_dir(c/P3_REL/'export_record'):
            return c
    return None


@pytest.fixture(scope='module')
def runs() -> Path:
    root = _runs_root()
    if root is None:
        pytest.skip('the P4a / P3 runs of record (00runs/wp2_surrogate/2026-10-20/) are '
                    'absent or unreadable')
    return root


def _need(path: Path) -> Path:
    if not readable_file(path):
        pytest.skip(f'{path} is absent or unreadable')
    return path


def test_unreadable_records_read_as_absent(tmp_path, monkeypatch):
    """CI's rule: records the running user cannot read are absent."""
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        pytest.skip('root reads everything')
    root = tmp_path/'runs'
    (root/P3_REL/'export_record').mkdir(parents=True)
    marker = root/P4A_REL/'manifest.json'
    marker.parent.mkdir(parents=True)
    marker.write_text('{}')
    monkeypatch.setenv(RUNS_ENV, str(root))
    _runs_root.cache_clear()
    try:
        assert _runs_root() == root
        os.chmod(marker, 0o000)
        _runs_root.cache_clear()
        assert _runs_root() is None
    finally:
        os.chmod(marker, 0o600)
        _runs_root.cache_clear()


def test_record_bound_by_its_sha256_list(runs):
    """The P4a run of record: the manifest and run record by sha256, every
    file of the directory listed with its sha256 (the manifest itself
    excepted), and the record made from the blobs of 5c61027."""
    d = runs/P4A_REL
    assert sha256(d/'manifest.json') == P4A_MANIFEST_SHA256
    files = json.loads((d/'manifest.json').read_text())['files']
    present = {p.relative_to(d).as_posix() for p in d.rglob('*') if p.is_file()}
    assert present - {'manifest.json'} == set(files)
    for name, h in files.items():
        assert sha256(d/name) == h, name
    assert files['run_record.json'] == P4A_RUN_RECORD_SHA256
    assert files['native/s4.json'] == P4A_S4_NATIVE_SHA256
    assert files['native/diag.json'] == P4A_DIAG_SHA256
    rr = json.loads((d/'run_record.json').read_text())
    assert rr['src_sha256'] == SRC_SHA256
    for kernel in ('native', 'haswell'):
        s4 = json.loads((d/kernel/'s4.json').read_text())
        assert s4['provenance']['flowing_sha256'] == SRC_SHA256['flowing.py']
        assert s4['provenance']['surrogate_sha256'] == SRC_SHA256['surrogate.py']
    assert json.loads((d/'native'/'s4.json').read_text())['provenance']['blas_kernel'][0] \
        == 'SkylakeX'


def test_record_s4_pinned_as_recorded_a_stop(runs):
    """S4 of record, CASMO-2 at m = 8: Delta rho +2726.2 pcm, past the
    2000 pcm band, so the reading is "STOP for owner" on both kernels and
    the run record's S4 item is not a pass (owner 2026-10-21: diagnose,
    P4a-D). S1, S2, S3 and S6 pass. Values pinned as recorded."""
    d = runs/P4A_REL
    rr = json.loads((d/'run_record.json').read_text())
    for kernel in ('native', 'haswell'):
        gates = rr['gates'][kernel]
        s4g = gates['S4 (reported, reading bands)']
        assert s4g['pass_'] is False and s4g['value']['stop'] is True
        assert s4g['value']['reading'] == 'STOP for owner'
        assert s4g['value']['structure'] == 'CASMO-2' and s4g['value']['m'] == 8
        assert s4g['value']['delta_rho_pcm'] == pytest.approx(S4_RECORD['delta_rho_pcm'],
                                                              abs=1e-8)
        assert s4g['value']['delta_rho_pcm'] > 2000.0
        for key in ('S1 (i) pre-phase block bitwise, 3 random media',
                    'S1 (ii) (G,G,n) equal columns vs (G,G)', 'S2', 'S3 (a)', 'S3 (b)',
                    'S3 (c)', 'S6'):
            assert gates[key]['pass_'] is True, (kernel, key)
        s4 = json.loads((d/kernel/'s4.json').read_text())
        c2 = s4['structures']['casmo-2']
        assert s4['reading']['stop'] is True and s4['reading']['reading'] == 'STOP for owner'
        assert s4['k_ce'] == K_COMBINED == c2['k_ce']
        assert c2['states']['8']['delta_rho_pcm'] == pytest.approx(
            S4_RECORD['delta_rho_pcm'], abs=1e-8)
        assert c2['states']['8']['k_fv'] == pytest.approx(S4_RECORD['k_fv_m8'], rel=1e-14)
        assert c2['richardson']['k_inf'] == pytest.approx(S4_RECORD['k_inf'], rel=1e-14)
        assert c2['richardson']['delta_rho_inf_pcm'] == pytest.approx(
            S4_RECORD['delta_rho_inf_pcm'], abs=1e-8)
        assert c2['richardson']['observed_order'] == pytest.approx(
            S4_RECORD['observed_order'], abs=1e-6)
        assert c2['states']['8']['e_F'] == pytest.approx(S4_RECORD['e_F'], rel=1e-9)
        assert c2['axial_current']['e_J'] == pytest.approx(list(S4_RECORD['e_J']), rel=1e-12)
        assert c2['balance']['max_abs_relative_per_group'] == pytest.approx(
            list(S4_RECORD['balance_max_rel']), rel=1e-12)
        assert c2['balance']['sum_residual'] == pytest.approx(S4_RECORD['sum_residual'],
                                                              rel=1e-12)
        for st, drho in S4_OTHER.items():
            assert s4['structures'][st]['states']['8']['delta_rho_pcm'] == pytest.approx(
                drho, abs=1e-6)
            assert s4['structures'][st]['states']['8']['delta_rho_pcm'] > 2000.0
        assert s4['delta_rho_L_pcm'] == pytest.approx(S4_RECORD['delta_rho_L_pcm'], rel=1e-12)
        assert s4['delta_rho_L_expected_sign'] == '+'
        assert 'verifies no frequency response' in s4['static_note']
        assert 'verifies no frequency response' in c2['static_note']


def _record_set(runs, st):
    d = runs/P3_REL/'export_record'/f'surrogate_z_{st}'
    _need(d/'surrogate.npz')
    s = sg.read(d)
    assert s.sha256 == RECORD_SETS[st] == sha256(d/'surrogate.npz')
    return s


def _k_ce(runs) -> float:
    p = _need(runs/P3_REL/'export_record'/'ce_reference.npz')
    assert sha256(p) == CE_REFERENCE_SHA256
    k = float(np.load(p)['k_combined'][0])
    assert k == K_COMBINED
    return k


@pytest.fixture(scope='module')
def s4_rederived(runs):
    k_ce = _k_ce(runs)
    out = {}
    for st in RECORD_SETS:
        s = _record_set(runs, st)
        states = [sg.static_state(s, m) for m in (2, 4, 8)]
        out[st] = (s, states, sg.static_comparison(s, states, k_ce))
    s4 = json.loads((runs/P4A_REL/'native'/'s4.json').read_text())
    return out, s4


def test_record_s4_rederived_from_the_p3_sets(s4_rederived):
    """static_state + static_comparison on the P3 record surrogates
    reproduce the record's S4 per structure (k per m to 1e-12, Delta rho to
    1e-6 pcm, F, e_F, e_phi, the Richardson value, e_J and the balance)."""
    out, s4 = s4_rederived
    for st, (s, states, cmp_) in out.items():
        rec = s4['structures'][st]
        assert cmp_['surrogate_sha256'] == rec['surrogate_sha256'] == RECORD_SETS[st]
        for m in ('2', '4', '8'):
            g, r = cmp_['states'][m], rec['states'][m]
            assert g['k_fv'] == pytest.approx(r['k_fv'], rel=1e-12), (st, m)
            assert g['delta_rho_pcm'] == pytest.approx(r['delta_rho_pcm'], abs=1e-6)
            np.testing.assert_allclose(g['F_unit_total'], r['F_unit_total'], rtol=1e-8,
                                       atol=1e-14)
            assert g['e_F'] == pytest.approx(r['e_F'], rel=1e-8)
            np.testing.assert_allclose(g['e_phi'], r['e_phi'], rtol=1e-8)
        assert cmp_['richardson']['pair'] == [4, 8]
        assert cmp_['richardson']['k_inf'] == pytest.approx(rec['richardson']['k_inf'],
                                                            rel=1e-12)
        np.testing.assert_allclose(cmp_['axial_current']['e_J'], rec['axial_current']['e_J'],
                                   rtol=1e-12)
        # atol: 1e-13 of the largest balance term (0.14); the residual cancels to 1e-6
        # of its terms in some slices, so a last-bit change there is 1e-10 relative
        np.testing.assert_allclose(cmp_['balance']['residual'], rec['balance']['residual'],
                                   rtol=1e-12, atol=1e-14)


def test_record_s4_independent_k_and_reading(s4_rederived):
    """k_FV at m = 8 for CASMO-2, -4 and -8 by the test author's sparse
    assembly and power iteration (no msrnoise assembly or eigen solver):
    within 1e-11 of the record; with it Delta rho > 2000 pcm for every
    structure, the S4 stop."""
    out, s4 = s4_rederived
    for st, (s, states, _) in out.items():
        w, reg, D, v, sa, ns, chi, S3 = my_cells(s, 8)
        A0, B = R.sparse_blocks(w, D, v, sa, ns, chi, S3, s.precursors(), u=sg.STAGNANT_U,
                                left='zero_flux', right='zero_flux')
        k, _ = R.power_k(A0, B, s.groups*w.size, iters=600)
        rec_k = s4['structures'][st]['states']['8']['k_fv']
        assert k == pytest.approx(rec_k, rel=1e-11), st
        assert 1e5*(1/K_COMBINED-1/k) > 2000.0


def test_record_s4_independent_comparison_quantities(s4_rederived):
    """e_J, the balance residual and e_F of CASMO-2 by the test author's
    transcription (my_comparison's formulas on the record set, the FV
    production per slice from the product's phi0) equal the record."""
    out, s4 = s4_rederived
    s, states, _ = out['casmo-2']
    rec = s4['structures']['casmo-2']
    dz = np.diff(s.z_edges_cm)
    ph = s.flux/dz[:, None]
    Df = 2*s.D[:-1]*s.D[1:]/(s.D[:-1]+s.D[1:])
    Jf = -Df*(ph[1:]-ph[:-1])/(0.5*(dz[1:]+dz[:-1]))[:, None]
    Jce = s.axial_current[1:-1]
    e_J = [np.abs(Jf[:, g]-Jce[:, g]).max()/np.abs(Jce[:, g]).max() for g in range(2)]
    np.testing.assert_allclose(e_J, rec['axial_current']['e_J'], rtol=1e-12)
    np.testing.assert_allclose(Jf, rec['axial_current']['J_fick'], rtol=1e-12)
    st8 = states[2]
    w = st8.mesh.cell_widths
    F = np.zeros(s.n_regions)
    np.add.at(F, st8.region, (np.asarray(st8.problem['nu_sigma_f'])*st8.phi0).sum(axis=0)*w)
    fce = np.asarray(s.fission_production)/np.sum(s.fission_production)
    e_F = np.abs(F/F.sum()-fce).max()/np.abs(fce).max()
    assert e_F == pytest.approx(rec['states']['8']['e_F'], rel=1e-10)
    assert rec['F_ce_unit_total'] == pytest.approx(fce.tolist(), rel=1e-14, abs=1e-18)
    bh = s.beta.sum(axis=0)
    res = np.zeros((s.n_regions, 2))
    for r in range(s.n_regions):
        for g in range(2):
            h = 1-g
            births = sum((s.chi_prompt[r, g]*(1-bh[hh])
                          + float(s.chi_delayed[:, g]@s.beta[:, hh]))
                         * s.nu_sigma_f[r, hh]*s.flux[r, hh] for hh in range(2))
            res[r, g] = (s.axial_current[r+1, g]-s.axial_current[r, g]
                         + (s.sigma_a[r, g]+s.scatter[r, h, g])*s.flux[r, g]
                         - s.scatter[r, g, h]*s.flux[r, h] - births/K_COMBINED)
    np.testing.assert_allclose(res, rec['balance']['residual'], rtol=1e-10, atol=1e-14)
    assert res.sum() == pytest.approx(S4_RECORD['sum_residual'], rel=1e-10)


def test_record_s6_rederived(runs):
    """S6: the five single-replica CASMO-2 sets at m = 8: se_rho = 1e5
    sd(1/k_FV,r; ddof 1)/sqrt(5) = 13.886 pcm <= 50 pcm; the reported F
    spread, max over z slices of the replica se of F (unit totals, slices
    aligned by z, absent = 0) over the max of the mean F, 1.4221e-3."""
    ks, Fs = [], {}
    for seed, h in REPLICA_SETS.items():
        d = runs/P3_REL/f'export_{seed}'/'surrogate_z_casmo-2'
        _need(d/'surrogate.npz')
        s = sg.read(d)
        assert s.sha256 == h
        st = sg.static_state(s, 8)
        ks.append(st.k)
        F = np.zeros(s.n_regions)
        np.add.at(F, st.region,
                  (np.asarray(st.problem['nu_sigma_f'])*st.phi0).sum(axis=0)*st.mesh.cell_widths)
        i0 = int(round((s.z_edges_cm[0]+80.0)/2.0))
        Fs[seed] = (i0, F/F.sum())
    se = 1e5*np.std(1/np.array(ks), ddof=1)/math.sqrt(5)
    assert se <= 50.0
    assert se == pytest.approx(S6_RECORD['se_rho_pcm'], rel=1e-8)
    M = np.zeros((5, 80))
    for i, (i0, F) in enumerate(Fs.values()):
        M[i, i0:i0+F.size] = F
    ratio = (M.std(axis=0, ddof=1)/math.sqrt(5)).max()/M.mean(axis=0).max()
    assert ratio == pytest.approx(S6_RECORD['F_ratio'], rel=1e-8)
    s6 = json.loads((runs/P4A_REL/'native'/'s6.json').read_text())
    assert s6['pass_'] is True
    np.testing.assert_allclose(s6['k_fv'], ks, rtol=1e-12)
    assert s6['surrogate_sha256'] == list(REPLICA_SETS.values())
