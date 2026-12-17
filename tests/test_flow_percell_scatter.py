"""TASK-20261015-01 P4a: per-cell scatter (G, G, n) in msrnoise.flowing.

Card P4a, criteria S1 and S2, plus the per-cell layout rules. Every
reference is the test author's: the pre-phase block digests were computed
on an export of the base commit ``2ee6378`` (``git archive 2ee6378 src``,
the test author's scratch), the dense FV block is transcribed from the
documented discretization in ``tests/fv_percell_ref.py`` (no msrnoise
assembly), and S2's exact reference is the card's,
``flowing.point_source_response(regions)`` (pre-phase code, its own
per-region (G, G) scatter).

* S1 (i): a (G, G) scatter gives the pre-phase block bitwise on three
  random media (G = 2, 3, 5; every face kind; omega 0 and 10 rad/s), plus
  G = 8 and 9 (numpy sums 8 or more terms pairwise): the sha256 of the
  canonical CSC arrays equals the digest of the base commit.
* S1 (ii): a (G, G, n) scatter with every column equal to the (G, G) one
  gives the same block bitwise, G = 1, 2, 3 and 5 (the card's bound is
  bitwise for G <= 2 and 4 eps x max|entry| for G >= 3; the code promises
  bitwise for any G, ``_cell_outscatter``, and both are asserted), and the
  same solution of ``solve_coupled_arrays``.
* Per cell: distinct per-cell matrices (upscatter, an in-group diagonal,
  cells whose distinct matrices sort in another order than the cells)
  against the dense transcription, entry by entry within 16 eps x
  max|entry|, at D != 1 on a non-uniform mesh with vacuum, robin,
  zero_flux and reflecting faces; the solve against a dense solve.
* Layout: a cell-first (n, G, G) array, any other 3-D shape, a NaN, an
  inf or a negative entry raise ValueError; a 1-D D of length n beside an
  (n, n, n) scatter is ambiguous (ValueError) unless groups= is given.
* S2: TS-1 (the F8 3-region slab with region scatter: core
  scatter[1, 0] = 2.0e-2, reflector 3.2e-2 and the upscatter
  scatter[0, 1] = 1.0e-4; zero_flux faces, open inlet, u = 1e-2 cm/s, the
  three F8 families) with one-cell box sources in group 0 and in group 1
  at the cell centre nearest 30 cm (30 cm is a face on every mesh, so
  both neighbours are tested), omega in {1, 10, 1e3} rad/s: the FV cell
  values against the exact point-source response at the cell centres,
  e = max|FV - ref| / max|ref| per group (abs-max denominator) <= 2e-3 at
  dz = 0.25 cm and the observed order >= 1.7 between 0.5 and 0.25 cm.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
import scipy.sparse as sp

import face_rule_ref as FRR
import fv_percell_ref as R
from msrnoise import flowing
from msrnoise.mesh import Mesh1D

EPS = np.finfo(float).eps


def mesh_of(widths) -> Mesh1D:
    w = np.asarray(widths, dtype=float)
    return Mesh1D(R.centres(w), w, length=float(w.sum()))


def random_medium(seed: int, G: int, n: int):
    """A seeded random per-cell medium (non-uniform cells, D != 1, a cell
    without fission, per-cell chi_prompt, a (G, G) scatter with an in-group
    diagonal, two families with group-dependent beta)."""
    r = np.random.default_rng(seed)
    w = r.uniform(0.3, 1.7, n)
    D = r.uniform(0.3, 2.0, (G, n))
    v = r.uniform(1e5, 2e7, (G, n))
    sa = r.uniform(1e-3, 5e-2, (G, n))
    ns = r.uniform(0.0, 3e-2, (G, n))
    ns[:, 0] = 0.0
    chi = r.uniform(0.0, 1.0, (G, n))
    chi /= chi.sum(axis=0)
    S = r.uniform(0.0, 2e-2, (G, G))
    prec = [dict(beta=r.uniform(1e-4, 3e-3, G).tolist(), chi=(np.ones(G)/G).tolist(),
                 **{'lambda': float(r.uniform(0.01, 3.0))}) for _ in range(2)]
    return w, D, v, sa, ns, chi, S, prec


def digest(A) -> str:
    """sha256 of the canonical CSC form (shape, int64 indptr and indices,
    complex128 data)."""
    A = sp.csc_matrix(A)
    A.sort_indices()
    h = hashlib.sha256()
    h.update(repr(A.shape).encode())
    for a, dt in ((A.indptr, np.int64), (A.indices, np.int64), (A.data, np.complex128)):
        h.update(np.ascontiguousarray(a, dtype=dt).tobytes())
    return h.hexdigest()


def same_csc(A, B) -> bool:
    A, B = sp.csc_matrix(A), sp.csc_matrix(B)
    A.sort_indices()
    B.sort_indices()
    return (A.shape == B.shape and np.array_equal(A.indptr, B.indptr)
            and np.array_equal(A.indices, B.indices)
            and np.array_equal(A.data.view(np.float64), B.data.view(np.float64)))


# ------------------------------------------------------------------ S1 (i)
# (seed, G, n, left, right, gamma_left, gamma_right); u = 0.7 cm/s, loop 3 s, r = 0.9. The
# card's three random media, plus G = 8 and 9, where numpy sums an 8-term column pairwise.
S1_MEDIA = [(101, 2, 7, 'zero_flux', 'vacuum', None, None),
            (202, 3, 9, 'robin', 'zero_flux', 0.37, None),
            (303, 5, 6, 'reflecting', 'robin', None, [0.2, 0.4, 0.6, 0.8, 1.1]),
            (404, 8, 5, 'vacuum', 'zero_flux', None, None),
            (505, 9, 4, 'zero_flux', 'reflecting', None, None)]
# Computed on `git archive 2ee6378 src` (the pre-phase flowing.py), owl, numpy 2.5.3,
# scipy 1.18.1; the block is elementwise arithmetic (no BLAS), so kernel independent.
# TASK-20261201-01 R4b2-1 changed the face conductance where both the widths and D differ
# (these random media have such faces): this table is the pre-phase block under the old
# rule (tests/face_rule_ref.py patched in, test_s1_old_rule_reproduces_the_pre_phase_digests),
# S1_HEAD_DIGESTS the same blocks under the R4b2-1 rule (5daa2969, owl, the same versions).
S1_BASE_DIGESTS = {
    (101, 0.0): '2224425956d99aba80da09834dbf5fec34e34dae6d72af563af010c131ec0554',
    (101, 10.0): 'd0ccaf6d92502b64709cea3c99520ec7130ef84d55fded3148fdfe78482aa824',
    (202, 0.0): 'f2c23a03cfaf864d0a8b29574f2c01adc67a68e1130d9ea420abb3be809b3186',
    (202, 10.0): 'b55a2b2171975c4cf4f3fa1c4fb4c27415497a1f2a8114d096f5a4bc4b7e44d4',
    (303, 0.0): 'eace12dcefaa219bcc59b0284706364b63cb75fb73672365da30cc48bf175fb9',
    (303, 10.0): '935be36e1a072740128854e7ab1841dce0f440aa3578475c4f3bed11a80e99b6',
    (404, 0.0): '1ee09704403ec478b40083141ecbb2d6f9a5ac0f22bdca4af35ec0013935c7af',
    (404, 10.0): '9b9c8ac5bf0b439cc95997b8d20bf06299e1a8956935f3881148315493a35ad7',
    (505, 0.0): 'a99410250c8ad2fd06b31deaa2523485096aca48e4e747335a7c2f69760fa6cc',
    (505, 10.0): '1d1b577a4fab250334aaa4cf0075e42af8b02226fa44ea02f296e97e6bf4518e',
}
S1_HEAD_DIGESTS = {
    (101, 0.0): 'fd6c406a3459907b3fe0e7ddcb42999ecfd04308cf80085d3ef67c89991a97e2',
    (101, 10.0): 'e61ec1236de80e19925bca2cb0796958ab054e1861a3002ec0bd1909223d5874',
    (202, 0.0): 'c0c24073ca4eaa99ac132df70b5a5e232ef55fbde4c5d5ddcecdb552d9a7e8cb',
    (202, 10.0): '3d205453b36ebb50c69e704e8537970859304ffc42b3abc85179dadae17178b2',
    (303, 0.0): '359883094089c45f75f5b059833d1c38bf4c87ed457734d468fcc7c6b3a53d70',
    (303, 10.0): '0315a865524a321ef9a07904e772ee2aa3ca77eb6664303eb70074ca3424dbfd',
    (404, 0.0): '9b6d29fd4d59fe9ec05fca990240b1a1ccd22ab1f6e2683e71f126730decc3e9',
    (404, 10.0): 'afa63d24573f5901b8df7eb55017a187ef7b855b4628f49712a2d70c2fdb7b64',
    (505, 0.0): '39660fb1b80de3a91d4ccb8be99cb630eb6815efd3ff0e6e8238d677cbbefc82',
    (505, 10.0): '7135a6662520ab9600d6a83b942518a4b32715bd9212540fe0226cb3e7b503c9',
}


def _s1_block(case, omega, scatter=None):
    seed, G, n, left, right, gl, gr = case
    w, D, v, sa, ns, chi, S, prec = random_medium(seed, G, n)
    return flowing.coupled_block_arrays(mesh_of(w), D, v, sa, ns, 0.7, prec, omega, 3.0, 0.9,
                                        S if scatter is None else scatter(S, n), left, right,
                                        gl, gr, groups=G, chi_prompt=chi)


@pytest.mark.parametrize('omega', [0.0, 10.0])
@pytest.mark.parametrize('case', S1_MEDIA, ids=lambda c: f'seed{c[0]}-G{c[1]}')
def test_s1_uniform_scatter_block_is_the_pre_phase_block(case, omega):
    """S1 (i): the (G, G) path is bitwise the pre-phase (2ee6378) block with
    the R4b2-1 face rule (S1_HEAD_DIGESTS; the pre-phase table itself under
    the old rule: test_s1_old_rule_reproduces_the_pre_phase_digests)."""
    assert digest(_s1_block(case, omega)) == S1_HEAD_DIGESTS[(case[0], omega)]


@pytest.mark.parametrize('omega', [0.0, 10.0])
@pytest.mark.parametrize('case', S1_MEDIA, ids=lambda c: f'seed{c[0]}-G{c[1]}')
def test_s1_old_rule_reproduces_the_pre_phase_digests(case, omega, monkeypatch):
    """With the old face rule patched in (tests/face_rule_ref.py), the
    (G, G) and the equal-columns paths hash to the 2ee6378 digests, and the
    R4b2-1 head's differ (these media have faces where both the widths and D
    differ)."""
    FRR.old_rule(monkeypatch)
    old = digest(_s1_block(case, omega))
    assert old == S1_BASE_DIGESTS[(case[0], omega)]
    assert digest(_s1_block(case, omega, _equal_columns)) == old
    assert S1_HEAD_DIGESTS[(case[0], omega)] != old


def _equal_columns(S, n):
    return np.repeat(np.asarray(S, dtype=float)[:, :, None], n, axis=2)


@pytest.mark.parametrize('omega', [0.0, 10.0])
@pytest.mark.parametrize('case', S1_MEDIA, ids=lambda c: f'seed{c[0]}-G{c[1]}')
def test_s1_equal_columns_give_the_pre_phase_digest(case, omega):
    """S1 (ii) on the S1 (i) media: (G, G, n) with equal columns hashes to
    the pre-phase digest too (bitwise for G = 2, 3, 5; R4b2-1 rule)."""
    assert digest(_s1_block(case, omega, _equal_columns)) == S1_HEAD_DIGESTS[(case[0], omega)]


@pytest.mark.parametrize('omega', [0.0, 10.0])
@pytest.mark.parametrize('G', [1, 2, 3, 5, 8, 9])
def test_s1_equal_columns_bitwise_any_group_count(G, omega):
    """S1 (ii): every column equal to the (G, G) matrix gives the (G, G)
    block bitwise (card: G <= 2; within 4 eps x max|entry| for G >= 3, also
    asserted) and the same solve, bit for bit; faces zero_flux | vacuum.
    G = 8 (CASMO-8) and 9: from 8 terms numpy sums a column pairwise, so an
    out-scatter reduced along the group axis of the (G, G, n) array (in
    sequence) would differ in its last bits; the per-cell branch evaluates
    the uniform branch's own expression per distinct matrix."""
    n = 11
    w, D, v, sa, ns, chi, S, prec = random_medium(1000+G, G, n)
    S = S + np.diag(np.full(G, 7.5e-3))          # an in-group term that must cancel
    mesh = mesh_of(w)
    kw = dict(groups=G, chi_prompt=chi)
    A2 = flowing.coupled_block_arrays(mesh, D, v, sa, ns, 0.3, prec, omega, None, 1.0, S,
                                      'zero_flux', 'vacuum', **kw)
    A3 = flowing.coupled_block_arrays(mesh, D, v, sa, ns, 0.3, prec, omega, None, 1.0,
                                      _equal_columns(S, n), 'zero_flux', 'vacuum', **kw)
    diff = np.abs(np.asarray((A2-A3).todense())).max()
    assert diff <= 4*EPS*np.abs(A2.data).max()
    assert same_csc(A2, A3)
    q = np.linspace(0.5, 1.5, G*n).reshape(G, n)
    x2 = flowing.solve_coupled_arrays(mesh, D, v, sa, ns, 0.3, prec, omega, None, 1.0, S,
                                      source_n=q, left='zero_flux', right='vacuum', **kw)
    x3 = flowing.solve_coupled_arrays(mesh, D, v, sa, ns, 0.3, prec, omega, None, 1.0,
                                      _equal_columns(S, n), source_n=q, left='zero_flux',
                                      right='vacuum', **kw)
    for a, b in zip([*np.atleast_2d(x2[0]), *x2[1]], [*np.atleast_2d(x3[0]), *x3[1]]):
        assert np.array_equal(np.asarray(a).view(np.float64), np.asarray(b).view(np.float64))


# ------------------------------------------------------------------ per-cell block
def percell_scatter(G: int, n: int, seed: int) -> np.ndarray:
    """Distinct per-cell (G, G) matrices, an in-group diagonal and an
    upscatter; the cells' matrices decrease along the slab, so their sorted
    order (np.unique) is the reverse of the cell order."""
    r = np.random.default_rng(seed)
    base = r.uniform(1e-3, 2e-2, (G, G))
    scale = np.linspace(2.0, 0.5, n)
    S = base[:, :, None]*scale[None, None, :]
    S[0, -1, :] = 1.0e-4*scale                   # upscatter (G-1 -> 0)
    S[:, :, n//2] = S[:, :, 1]                   # a repeated matrix (distinct-cell map)
    return S


FACE_SETS = [('zero_flux', 'vacuum', None, None), ('robin', 'reflecting', 0.45, None),
             ('vacuum', 'zero_flux', None, None)]


@pytest.mark.parametrize('omega', [0.0, 7.0])
@pytest.mark.parametrize('faces', FACE_SETS, ids=lambda f: f'{f[0]}-{f[1]}')
@pytest.mark.parametrize('G', [2, 3])
def test_percell_block_against_dense_transcription(G, faces, omega):
    """The (G, G, n) block entry by entry against the dense transcription
    (fv_percell_ref.blocks: out-scatter sum_{h != g} S[h, g, i], the
    off-diagonal -S[g, h, i]), within 16 eps x max|entry|; D != 1,
    non-uniform cells, two families, the 1-D chi by cell."""
    n = 9
    w, D, v, sa, ns, chi, _, prec = random_medium(40+G, G, n)
    S = percell_scatter(G, n, 7+G)
    left, right, gl, gr = faces
    A = flowing.coupled_block_arrays(mesh_of(w), D, v, sa, ns, 0.9, prec, omega, None, 1.0,
                                     S, left, right, gl, gr, groups=G, chi_prompt=chi)
    A0, B = R.blocks(w, D, v, sa, ns, chi, S, prec, u=0.9, omega=omega, left=left,
                     right=right, gamma_left=gl, gamma_right=gr)
    ref = A0+B
    got = np.asarray(A.todense())
    assert np.abs(got-ref).max() <= 16*EPS*np.abs(ref).max()
    # the scatter entries themselves are visible far above that bound
    assert np.abs(S).min()*0.5 > 1e3*16*EPS*np.abs(ref).max()


def test_percell_block_dense_check_sees_the_cell_map():
    """The dense check is sensitive to a per-cell scatter read from another
    cell: reversing the cell order of S changes the reference by far more
    than the bound (a guard for the test above)."""
    G, n = 2, 9
    w, D, v, sa, ns, chi, _, prec = random_medium(42, G, n)
    S = percell_scatter(G, n, 9)
    a, b = (np.add(*R.blocks(w, D, v, sa, ns, chi, s_, prec, u=0.9, left='zero_flux',
                             right='zero_flux')) for s_ in (S, S[:, :, ::-1]))
    assert np.abs(a-b).max() > 1e6*EPS*np.abs(a).max()


@pytest.mark.parametrize('omega', [0.0, 3.0])
def test_percell_solve_against_dense_solve(omega):
    """solve_coupled_arrays with a (G, G, n) scatter equals a dense solve
    of the transcribed block (relative 1e-11, abs-max denominators)."""
    G, n = 3, 12
    w, D, v, sa, ns, chi, _, prec = random_medium(77, G, n)
    S = percell_scatter(G, n, 5)
    q = np.zeros((G, n))
    q[1, 4] = 1.0/w[4]
    q[0, 9] = 0.5/w[9]
    phi, C = flowing.solve_coupled_arrays(mesh_of(w), D, v, sa, ns, 0.4, prec, omega, None,
                                          1.0, S, source_n=q, left='zero_flux',
                                          right='vacuum', groups=G, chi_prompt=chi)
    A0, B = R.blocks(w, D, v, sa, ns, chi, S, prec, u=0.4, omega=omega, left='zero_flux',
                     right='vacuum')
    b = np.zeros(n*(G+len(prec)), dtype=complex)
    b[:G*n] = q.ravel()
    x = np.linalg.solve(A0+B, b)
    for g in range(G):
        ref = x[g*n:(g+1)*n]
        assert np.abs(np.asarray(phi[g])-ref).max() <= 1e-11*np.abs(ref).max()
    for k in range(len(prec)):
        ref = x[(G+k)*n:(G+k+1)*n]
        assert np.abs(np.asarray(C[k])-ref).max() <= 1e-11*np.abs(ref).max()


def test_percell_out_scatter_is_the_column_sum():
    """Two groups, a pure downscatter that varies by cell: the fast
    diagonal carries scatter[1, 0, i] of its own cell, the thermal one
    none, and the off-diagonal (1, 0) entry is -scatter[1, 0, i] (the
    orientation scatter[to, from, cell])."""
    G, n = 2, 5
    w = np.array([1.0, 2.0, 0.5, 1.5, 1.0])
    S = np.zeros((G, G, n))
    S[1, 0] = [1e-2, 2e-2, 3e-2, 4e-2, 5e-2]
    A = np.asarray(flowing.coupled_block_arrays(
        mesh_of(w), np.full((G, n), 1.3), np.full((G, n), 2e5), np.full((G, n), 1e-2),
        np.zeros((G, n)), 1.0, [], 0.0, None, 1.0, S, 'reflecting', 'reflecting', groups=G,
        chi_prompt=np.array([1.0, 0.0])).todense()).real
    L = R.leakage_dense(w, np.full(n, 1.3), 'reflecting', 'reflecting')
    np.testing.assert_allclose(np.diag(A[:n, :n]), 1e-2+S[1, 0]+np.diag(L), rtol=1e-14)
    np.testing.assert_allclose(np.diag(A[n:, n:]), 1e-2+np.diag(L), rtol=1e-14)
    np.testing.assert_array_equal(np.diag(A[n:, :n]), -S[1, 0])
    np.testing.assert_array_equal(A[:n, n:], 0.0)


# ------------------------------------------------------------------ layout rules
def _block(S, G=2, n=4, D=None, groups='G'):
    w = np.linspace(0.5, 1.5, n)
    D = np.full((G, n), 1.2) if D is None else D
    return flowing.coupled_block_arrays(
        mesh_of(w), D, np.full((G, n), 1e6), np.full((G, n), 1e-2), np.full((G, n), 1e-2),
        1.0, [], 0.0, None, 1.0, S, 'zero_flux', 'zero_flux',
        groups=(G if groups == 'G' else groups), chi_prompt=np.eye(G)[0])


def test_layout_cell_first_refused_with_its_name():
    G, n = 2, 4
    with pytest.raises(ValueError, match=r'\(n, G, G\)'):
        _block(np.full((n, G, G), 1e-3), G, n)


@pytest.mark.parametrize('shape', [(2, 4, 2), (2, 2, 5), (2, 2, 3), (4, 2), (2, 2, 4, 1),
                                   (8,)])
def test_layout_other_shapes_refused(shape):
    with pytest.raises(ValueError, match='scatter'):
        _block(np.full(shape, 1e-3))


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1e-6])
def test_layout_percell_values_checked(bad):
    S = np.full((2, 2, 4), 1e-3)
    S[1, 0, 2] = bad
    with pytest.raises(ValueError, match='nonnegative'):
        _block(S)


def test_layout_one_d_D_beside_nnn_scatter_is_ambiguous():
    """G == n: a 1-D D of length n beside an (n, n, n) scatter reads as n
    groups or as one group per cell: ValueError (flowing._ambiguous); with
    groups= stated it is accepted and (G, G, n) is assumed."""
    n = 3
    w = np.ones(n)
    S = np.full((n, n, n), 1e-3)
    args = (mesh_of(w), np.full(n, 1.1), np.full(n, 1e6), np.full(n, 1e-2), np.full(n, 1e-2),
            1.0, [], 0.0, None, 1.0, S, 'zero_flux', 'zero_flux')
    with pytest.raises(ValueError, match='ambiguous'):
        flowing.coupled_block_arrays(*args, chi_prompt=None)
    D = np.full((n, n), 1.1)
    A = flowing.coupled_block_arrays(mesh_of(w), D, np.full((n, n), 1e6),
                                     np.full((n, n), 1e-2), np.full((n, n), 1e-2), 1.0, [],
                                     0.0, None, 1.0, S, 'zero_flux', 'zero_flux', groups=n,
                                     chi_prompt=np.eye(n)[0])
    assert A.shape == (n*n, n*n)


# ------------------------------------------------------------------ S2 (TS-1)
U_S2 = 1e-2
TS1_CORE = dict(D=[1.4, 0.4], v=[1.8e7, 3.0e5], sigma_a=[2.0e-3, 6.0e-2],
                nu_sigma_f=[3.0e-3, 9.0e-2], u=U_S2, scatter=[[0.0, 0.0], [2.0e-2, 0.0]],
                chi_prompt=[1.0, 0.0])
TS1_REFL = dict(D=[1.3, 0.16], v=[1.8e7, 3.0e5], sigma_a=[5.0e-4, 2.0e-2],
                nu_sigma_f=[0.0, 0.0], u=U_S2, scatter=[[0.0, 1.0e-4], [3.2e-2, 0.0]],
                chi_prompt=[1.0, 0.0])
F8_FAMILIES = [dict(beta=[2.5e-4, 2.5e-4], chi=[1.0, 0.0], **{'lambda': 0.0124}),
               dict(beta=[2.0e-3, 2.0e-3], chi=[1.0, 0.0], **{'lambda': 0.3}),
               dict(beta=[3.0e-3, 3.0e-3], chi=[1.0, 0.0], **{'lambda': 3.0})]
TS1_EDGES = (0.0, 20.0, 60.0, 80.0)


def ts1_cells(dz: float):
    n = int(round(80.0/dz))
    w = np.full(n, dz)
    x = R.centres(w)
    inc = (x > 20.0) & (x < 60.0)
    arr = {k: np.where(inc, np.array(TS1_CORE[k], float)[:, None],
                       np.array(TS1_REFL[k], float)[:, None])
           for k in ('D', 'v', 'sigma_a', 'nu_sigma_f', 'chi_prompt')}
    S = np.where(inc[None, None, :], np.array(TS1_CORE['scatter'])[:, :, None],
                 np.array(TS1_REFL['scatter'])[:, :, None])
    return mesh_of(w), w, x, arr, S


TS1_REGIONS = [dict(x0=0.0, x1=20.0, medium=TS1_REFL), dict(x0=20.0, x1=60.0, medium=TS1_CORE),
               dict(x0=60.0, x1=80.0, medium=TS1_REFL)]
S2_OMEGAS = (1.0, 10.0, 1e3)
S2_DZ = (0.5, 0.25)


@pytest.fixture(scope='module')
def s2_errors():
    """e[(dz, side, source group, omega)] = per-group e of the FV box source
    against the exact point-source response at the cell centres; side
    'below' / 'above' the face at 30 cm."""
    out = {}
    for dz in S2_DZ:
        mesh, w, x, arr, S = ts1_cells(dz)
        n = w.size
        for side in ('below', 'above'):
            k = int(np.searchsorted(x, 30.0)) - (1 if side == 'below' else 0)
            assert abs(abs(x[k]-30.0)-dz/2) < 1e-12        # a nearest centre
            for g in (0, 1):
                for om in S2_OMEGAS:
                    q = np.zeros((2, n))
                    q[g, k] = 1.0/w[k]
                    phi, _ = flowing.solve_coupled_arrays(
                        mesh, arr['D'], arr['v'], arr['sigma_a'], arr['nu_sigma_f'], U_S2,
                        F8_FAMILIES, om, None, 1.0, S, source_n=q, left='zero_flux',
                        right='zero_flux', groups=2, chi_prompt=arr['chi_prompt'])
                    ref = flowing.point_source_response(
                        TS1_CORE, F8_FAMILIES, 80.0, None, 1.0, x, float(x[k]), om, group=g,
                        regions=TS1_REGIONS, left='zero_flux', right='zero_flux')['phi']
                    out[(dz, side, g, om)] = [
                        float(np.abs(np.asarray(phi[h])-ref[h]).max()/np.abs(ref[h]).max())
                        for h in (0, 1)]
    return out


def test_s2_error_at_quarter_cm(s2_errors):
    """S2: e <= 2e-3 in every group at dz = 0.25 cm, both sources, every
    omega, either nearest cell (largest 1.0144e-3, above the face, thermal
    response to the thermal source at 1e3 rad/s; F8 with uniform scatter
    7.6e-4)."""
    worst = max(max(e) for (dz, *_), e in s2_errors.items() if dz == 0.25)
    assert worst <= 2e-3
    assert 9.0e-4 < worst < 1.1e-3          # the measured value, far from the bound


def test_s2_observed_order(s2_errors):
    """S2: observed order log2(e(0.5)/e(0.25)) >= 1.7 per group, source,
    omega and side (smallest 1.860 below, 1.864 above the face)."""
    orders = [math.log2(s2_errors[(0.5, side, g, om)][h]/s2_errors[(0.25, side, g, om)][h])
              for side in ('below', 'above') for g in (0, 1) for om in S2_OMEGAS
              for h in (0, 1)]
    assert min(orders) >= 1.7
    assert min(orders) > 1.8


def test_s2_record_value_reproduced(s2_errors):
    """The run of record's S2 (cell above the face): e_max at dz = 0.25 is
    1.0144071728e-3 and the smallest order 1.8639124029 (the two kernels
    of record differ by 2.6e-10 and 1.0e-10 relative); reproduced to 1e-7
    relative here."""
    e = max(max(v) for (dz, side, *_), v in s2_errors.items() if dz == 0.25 and side == 'above')
    order = min(math.log2(s2_errors[(0.5, 'above', g, om)][h]
                          / s2_errors[(0.25, 'above', g, om)][h])
                for g in (0, 1) for om in S2_OMEGAS for h in (0, 1))
    assert e == pytest.approx(0.0010144071728406562, rel=1e-7)
    assert order == pytest.approx(1.8639124028861063, rel=1e-7)
