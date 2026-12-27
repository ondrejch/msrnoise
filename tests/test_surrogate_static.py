"""The FV lambda-mode, static_state and
static_comparison of msrnoise.surrogate (criteria S3-S6).

References are the test's own (``tests/fv_percell_ref.py``): the dense
FV block and its fission part B transcribed from the documented
discretization, dense eigenpairs of -A0^-1 B (numpy) or a power iteration
on the test's own sparse assembly, the discrete closed form of the
bare slab, a double-precision multiple-shooting criticality of the
precursor-free TS-1 slab (and the same in mpmath when importable), and
transcriptions of S4's quantities from the specified text.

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
  (``trans='T'``, never ``'H'``); numerically trans='H' is
  equivalent here (lambda_mode builds the real steady block and refuses
  an imaginary part, so 'H' = 'T' bit for bit; the kernel's omega > 0 is where it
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
  (``MSRNOISE_SURROGATE_STATIC_FULL=1``): s from the specified reference
  ``flowing.critical_nu_sigma_f(regions, steady='multiple_shooting')``.
* S3 (c): the sign and normalization rules' positivity and face-current signs hold; the second
  eigenvalue's ratio is recorded and equals the dense reference's.
* static_state on a synthetic 'z' set (unequal slices, an upscatter, a
  reflector region): zero_flux faces, open inlet, m and u honoured, the
  specified labels, STATIC_NOTE (S5) and the sha256 in the record.
* static_comparison on that set: every S4 quantity against the test's
  transcription (Delta rho = 1e5 (1/k_CE - 1/k_FV), F per slice
  at unit totals with the cell widths, e_F / e_phi / e_J with abs-max
  denominators, Fick's current with the harmonic face D and flux / dz, the
  per-slice balance over the removal rate, Richardson on 1/k with the two
  finest meshes), and its refusals.
* The checks on stored run records are not part of this release.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import fv_percell_ref as R
from msrnoise import flowing, literature
from msrnoise import surrogate as sg
from msrnoise.mesh import Mesh1D

FULL = os.environ.get('MSRNOISE_SURROGATE_STATIC_FULL') == '1'
full_only = pytest.mark.skipif(not FULL, reason='opt-in: MSRNOISE_SURROGATE_STATIC_FULL=1')
try:
    import mpmath
except ImportError:                     # a venv without the test extra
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
    critical system, sum_g int (nu_sigma_f/k) phi0 dx = 1, with the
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
    # the critical system's balance, with the test's own matrices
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
    face current is 0; since a fix), never 0 or NaN;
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
    """The sign and normalization rules: phi0 > 0 in every group and cell; the record's per-group
    min/max ratios and the face currents: on a zero-flux face J(0) =
    2 D phi_0/dx_0 > 0, J(L) = -2 D phi_n/dx_n < 0 (per unit production),
    on a reflecting face None (the mixed fixtures n20 reflecting | zero_flux
    and n4 zero_flux | reflecting; before a fix the
    half-cell value was pinned on every face)."""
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
    is the test's own dense eigenvector at unit production (both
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
    is a ZERO entry, of either sign (a test phi >= 0
    accepts both). Tampered: +0.0 and -0.0 are set, since the scaling by
    the largest entry can change the zero's sign (measured: n = 24 refuses
    -0.0 and +0.0, n = 4 +0.0 twice). 'unsourced-group' is untampered:
    small_system with chi_prompt (1, 0), no scatter and no precursors, so
    group 1 has no source and its flux is exactly zero in every cell
    (guard: the test's own dense reference; -0.0 at n = 24 and 4); both eigen
    paths keep it exact (n = 4: dense eig, whose balancing isolates the zero
    rows of -A0^-1 B; n = 24: ARPACK, whose start vector is taken into the
    range of the operator, whose group-1 rows are zero). Refused on group 1,
    cell 0."""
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
    """The importance is the TRANSPOSED solve (trans='T'),
    never trans='H'. Every solve with a trans keyword in lambda_mode says
    'T', and none says 'H' anywhere in the module. (Numerically 'H' is
    equivalent here: A0 is real and lambda_mode refuses an imaginary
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
S_RECORD = 0.8053530551053381          # the recorded critical_nu_sigma_f s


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
    """The test's multiple-shooting s equals the record's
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
    """S3 (c): the sign and normalization rules' positivity and face-current signs hold on (a) and (b);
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
    """The recorded ratio equals |w1|/|w0| of the test's own dense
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
def test_s3b_spec_reference_critical_nu_sigma_f(s3b):
    """Opt-in: the specified reference, the precursor-free exact
    critical_nu_sigma_f(regions, steady='multiple_shooting') with chi_tot,
    equals the test's own s (1e-12) and so the S3 (b) bounds hold
    against it."""
    def med(m):
        return dict(D=m['D'], v=m['v'], sigma_a=m['sigma_a'], nu_sigma_f=m['nu_sigma_f'],
                    u=1e-2, scatter=m['scatter'], chi_prompt=CHI_TOT_B)
    regions = [dict(x0=0.0, x1=20.0, medium=med(TS1_REFL)),
               dict(x0=20.0, x1=60.0, medium=med(TS1_CORE)),
               dict(x0=60.0, x1=80.0, medium=med(TS1_REFL))]
    s_spec, _ = flowing.critical_nu_sigma_f(med(TS1_CORE), [], 80.0, None, 1.0,
                                            regions=regions, left='zero_flux',
                                            right='zero_flux', steady='multiple_shooting')
    s, st = s3b
    assert s_spec == pytest.approx(s, abs=1e-12)
    assert abs(1.0/st[0.25].k - s_spec) <= 2e-5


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
    """The test's cell arrays: each region cut into m equal cells."""
    dz = np.diff(s.z_edges_cm)
    w = np.repeat(dz/m, m)
    reg = np.repeat(np.arange(s.n_regions), m)
    T = lambda a: np.ascontiguousarray(a[reg].T)              # noqa: E731
    S3 = np.ascontiguousarray(s.scatter[reg].transpose(1, 2, 0))
    return w, reg, T(s.D), T(s.v), T(s.sigma_a), T(s.nu_sigma_f), T(s.chi_prompt), S3


def my_state(s: sg.SurrogateSet, m: int, u: float = sg.STAGNANT_U):
    """k and phi0 (unit critical production) by the test's own dense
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
    """static_state(m): k and phi0 equal the test's own dense lambda-mode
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
    """specified labels (generator, model_fidelity, the surrogate sha256, the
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
    """The test's transcription of S4."""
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


def graded_set(**edit) -> sg.SurrogateSet:
    """R = 5 slices of widths 2, 4, 4, 8, 4 cm, D by group so that the four
    interior faces hold every kind: both widths and D change (1:2) at face 1
    in group 1, at face 3 in group 2, and at face 4 (2:1 in width) in group 1;
    only D changes at face 2; only the widths change in the other group at
    faces 1, 3, and 4. Region 1 without fission, an upscatter in region 2."""
    R_ = 5
    D = np.array([[0.8, 0.4], [1.6, 0.4], [0.8, 0.2], [0.8, 0.4], [1.6, 0.4]])
    sa = np.array([[2.0e-3, 1.7e-2], [2.1e-3, 1.8e-2], [2.2e-3, 1.9e-2], [2.0e-3, 1.6e-2],
                   [2.3e-3, 1.8e-2]])
    ns = np.array([[2.0e-3, 3.0e-2], [0.0, 0.0], [2.2e-3, 3.2e-2], [1.9e-3, 2.9e-2],
                   [2.1e-3, 3.1e-2]])
    scatter = np.zeros((R_, 2, 2))
    scatter[:, 1, 0] = [8.3e-3, 9.1e-3, 7.7e-3, 8.0e-3, 8.4e-3]
    scatter[2, 0, 1] = 2.0e-4
    arrays = dict(
        D=D, v=np.array([[1.8e+7, 4.0e+5]]*R_), sigma_a=sa, sigma_t=sa+scatter.sum(axis=1),
        nu_sigma_f=ns, chi_prompt=np.array([[0.97, 0.03]]*R_), scatter=scatter,
        flux=np.ones((R_, 2)), fission_production=ns.sum(axis=1),
        beta_region=np.zeros((R_, 2, 2)), lambda_region=np.zeros((R_, 2)),
        chi_fallback=np.array([False, True, False, False, False]),
        z_edges_cm=np.array([-10.0, -8.0, -4.0, 0.0, 8.0, 12.0]),
        axial_current=np.array([[0.05, -0.02], [0.02, -0.01], [-0.03, -0.04], [0.11, -0.03],
                                [-0.07, -0.01], [0.04, -0.02]]))
    arrays.update(edit)
    return synthetic_set(**arrays)


def _graded_faces(s, m):
    """(left cell, right cell, widths, per-cell D, 'both differ' (R - 1, G)) of
    the interior slice faces."""
    w, reg, D, *_ = my_cells(s, m)
    a = np.arange(1, s.n_regions)*m-1
    both = np.array([[w[i] != w[i+1] and D[g, i] != D[g, i+1] for g in range(s.groups)]
                     for i in a])
    return a, a+1, w, D, both


@pytest.mark.parametrize('m', [1, 2])
def test_fv_axial_current_uses_the_face_conductance_of_leakage(m):
    """axial_current_fv is the current of the FV equations: J = -K (phi_b -
    phi_a) with K = 2 D_a D_b/(dx_a D_b + dx_b D_a) (the two half cells in
    series) where both the widths and D differ across the slice face, and the
    harmonic mean of D over the centre distance elsewhere, there bit for bit.
    The two forms differ by at least 9 % on the faces of this set where both change."""
    s = graded_set()
    st = sg.static_state(s, m)
    a, b, w, D, both = _graded_faces(s, m)
    assert both.tolist() == [[True, False], [False, False], [False, True], [True, False]]
    J = np.array(sg._fv_axial_currents(s, st, 1.0, 1.0)['J_fv'])
    assert J.shape == (4, 2)
    dphi = (st.phi0[:, b]-st.phi0[:, a]).T
    mean = np.zeros((4, 2))
    for f in range(4):
        for g in range(2):
            da, db, xa, xb = D[g, a[f]], D[g, b[f]], w[a[f]], w[b[f]]
            mean[f, g] = -(2.0*da*db/(da+db))*dphi[f, g]/(0.5*(xa+xb))
            if both[f, g]:
                want = -2.0*da*db/(xa*db+xb*da)*dphi[f, g]
                assert J[f, g] == pytest.approx(want, rel=1e-14)
                assert abs(J[f, g]-mean[f, g]) > 0.09*abs(mean[f, g])
            else:
                assert J[f, g] == mean[f, g]


def test_fv_axial_current_widths_one_step_apart():
    """The condition is the exact inequality of the two widths: slices whose
    widths differ in the last bits only take the series form bit for bit, and
    on some face its value is not that of the harmonic mean."""
    s0 = graded_set()
    z = [0.0]
    for f in range(5):                         # widths 3, 3 + eps, 3, 3 + eps, 3
        z.append(z[-1]+3.0)
    z = np.array(z)
    z[1], z[3] = np.nextafter(z[1], 9.0), np.nextafter(z[3], 99.0)
    s = graded_set(z_edges_cm=z, D=s0.D*np.array([[1.0, 1.1], [1.3, 0.9], [0.7, 1.2], [1.1, 1.3],
                                                  [0.9, 0.7]]))
    st = sg.static_state(s, 1)
    w = np.asarray(st.mesh.cell_widths)
    assert np.all(w[1:] != w[:-1]) and np.allclose(w, 3.0, rtol=1e-14, atol=0)
    J = np.array(sg._fv_axial_currents(s, st, 1.0, 1.0)['J_fv'])
    other = 0
    for f in range(4):
        for g in range(2):
            da, db, xa, xb = s.D[f, g], s.D[f+1, g], w[f], w[f+1]
            assert da != db
            d = st.phi0[g, f+1]-st.phi0[g, f]
            assert J[f, g] == -(2.0*da*db)*d/(xa*db+xb*da)
            other += J[f, g] != -(2.0*da*db/(da+db))*d/(0.5*(xa+xb))
            num, den = flowing._face_conductance(xa, xb, da, db, 0.5*(xa+xb))
            assert (num, den) == (2.0*da*db, xa*db+xb*da)
            num, den = flowing._face_conductance(xa, xa, da, db, xa)
            assert (num, den) == (2.0*da*db/(da+db), xa)
            num, den = flowing._face_conductance(xa, xb, da, da, 0.5*(xa+xb))
            assert (num, den) == (2.0*da*da/(da+da), 0.5*(xa+xb))
    assert other > 0


@pytest.mark.parametrize('m', [1, 2])
def test_fv_axial_current_closes_the_balance_of_each_slice(m):
    """The current of static_comparison and the state's own reaction rates
    balance in every slice between two interior faces, group by group: net
    outflow + removal = in-scatter + prompt births/k + lambda C, at the FV's
    unit production. With the harmonic mean over the centre distance on every
    face the balance is off by more than 1e-2 of the largest current."""
    s = graded_set()
    st = sg.static_state(s, m)
    got = sg.static_comparison(s, st, K_CE)['states'][str(m)]['axial_current_fv']
    J = np.array(got['J_fv'])
    w, reg, D, v, sa, ns, chi, S3 = my_cells(s, m)
    P = float((ns*st.phi0*w).sum())
    phi, C = st.phi0/P, st.C0/P
    bh = s.beta.sum(axis=0)
    a, b, _, _, both = _graded_faces(s, m)
    mean = np.array([[-(2.0*D[g, i]*D[g, j]/(D[g, i]+D[g, j]))*(phi[g, j]-phi[g, i])
                      / (0.5*(w[i]+w[j])) for g in range(2)] for i, j in zip(a, b)])
    scale = np.abs(J).max(axis=0)

    def residual(cur):
        out = np.zeros((3, 2))
        for r in range(1, 4):
            for i in np.flatnonzero(reg == r):
                for g in range(2):
                    h = 1-g
                    out[r-1, g] += w[i]*((sa[g, i]+S3[h, g, i])*phi[g, i]
                                         - S3[g, h, i]*phi[h, i]
                                         - chi[g, i]*((1-bh)*ns[:, i]*phi[:, i]).sum()/st.k
                                         - (s.chi_delayed[:, g]*s.lambda_*C[:, i]).sum())
            out[r-1] += cur[r]-cur[r-1]
        return np.abs(out)/scale

    assert residual(J).max() <= 1e-10
    assert residual(mean).max() > 1e-2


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
