"""Card TASK-20261201-01 R4b2-1: the interior-face conductance of
``flowing.leakage`` and ``fv2d._transverse_bands`` where both the cell
widths and D differ, checks B2-1-0 (i), B2-1-2, B2-1-3, B2-1-4 and the
kill tests of B2-1-5.

The rule (card, "Design"): at the face between cells i and i + 1, when
``dx[i] != dx[i+1] and D[i] != D[i+1]`` (exact float), the conductance is
K = 2 D_i D_(i+1)/(dx_i D_(i+1) + dx_(i+1) D_i) (two half-cell resistances
in series), leakage K/dx_i on row i and K/dx_(i+1) on row i + 1, fv2d
K A_f/V_i and K A_f/V_(i+1); otherwise the harmonic mean over the centre
distance, token for token the base cef97dcf.

References are the test author's, never the implementer's drivers:

* the old rule: ``face_rule_ref.old_leakage`` and ``old_transverse_bands``,
  transcriptions of the base functions, patched in for the "base" legs
  (their bitwise agreement with the base: the 2ee6378 digests of
  ``tests/test_flow_percell_scatter.py`` and a scratch check against an
  export of cef97dcf);
* dense assemblies with the new rule: ``fv_percell_ref.leakage_dense`` and
  ``blocks`` (``face_conductance``), ``test_fv2d_cells.my_transverse``,
  ``my_dense``, ``test_fv2d_aniso.my_dense_aniso``;
* B2-1-2: the closed-form cell averages of the two-region slab (cosh/sinh
  per region, flux and current continuity at 40 cm, phi = 0 on both faces,
  integrated analytically) in mpmath at 40 digits;
* B2-1-3 (a'') (the setup of record under the owner's "investigate and
  fix", 2026-12-09; record 00runs/spacetime/2026-12-09/r4b2-1-b213r): B1-4's
  radial two-region Bessel determinant with axial term 0 (reflecting z
  faces, n_z = 2) at 40 digits; B2-1-3 (b'): B2-0-3 (c)'s two-layer slab
  condition (``test_fv2d_aniso.f_c``) at 40 digits.

Windows (preregistered): head p of the three finest in [1.8, 2.2] (B2-1-2:
log2(e(160, 80)/e(320, 160))) and the Richardson k within 1e-6 relative of
the exact k; base (old rule) p <= 1.3.

Kill tests (default suite, no 00runs/ data): MC1-MC15 of the implementer
(MC15 as redefined: ``_series_face_count`` judges axial row 0 only; MC1
also per file) and the test author's own: TC1 the branch divides K by the
centre distance (K/c_i), TC2 the fv2d branch takes the face area A_i of
the low side, TC3 the condition on D alone, TC4 the summary count on the
axial widths.
"""
from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import pytest
import scipy.sparse as sp

import face_rule_ref as FRR
import fv_percell_ref as FR
from msrnoise import flowing, fv2d
from msrnoise.mesh import Mesh1D
from test_fv2d_aniso import (A3_R, A3_Z, CORE, DZ3, H3, PRE3, R3, SHELL, _mpf, _radial, f_c,
                             flux_c_positive, largest_positive_root, my_dense_aniso,
                             spec_aniso)
from test_fv2d_cells import (BAND, FAM2, dense, edges_of, my_dense, my_transverse, relmax,
                             spec_graded, spec_system)

SEED = 20261209
N_CASES = 200
FACES_1D = ('reflecting', 'zero_flux', 'vacuum', 'robin')
FACES_2D = fv2d.FACE_KINDS
GAMMA = 0.37


def mesh_from_widths(w) -> Mesh1D:
    w = np.asarray(w, dtype=float)
    e = np.concatenate([[0.0], np.cumsum(w)])
    return Mesh1D(0.5*(e[:-1]+e[1:]), w, float(e[-1]))


def bands(A):
    A = sp.csc_matrix(A)
    return A.diagonal(-1), A.diagonal(0), A.diagonal(1)


def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def same_csc(A, B) -> bool:
    A, B = sp.csc_matrix(A), sp.csc_matrix(B)
    A.sort_indices()
    B.sort_indices()
    return (A.shape == B.shape and same(A.indptr, B.indptr) and same(A.indices, B.indices)
            and same(A.data, B.data))


# ===========================================================================
# the 200 cases of B2-1-0 (i)
# ===========================================================================

def draw_case(rng, dyadic: bool):
    """(widths, D, kinds): n in 2-12; widths all equal (np.full) or drawn
    per face as equal widths, equal D or both differing; D in [0.2, 5].
    dyadic: widths multiples of 1/64 (edges and their differences exact,
    for the fv2d grids built from edges); else real draws in [0.5, 3]."""
    n = int(rng.integers(2, 13))

    def width():
        return float(rng.integers(32, 193))/64.0 if dyadic else float(rng.uniform(0.5, 3.0))

    if rng.uniform() < 0.25:
        w = np.full(n, width())
        D = rng.uniform(0.2, 5.0, n)
        return w, D, ['full']*(n-1)
    w, D, kinds = [width()], [float(rng.uniform(0.2, 5.0))], []
    for _ in range(n-1):
        kind = ('equal_width', 'equal_D', 'both')[int(rng.integers(3))]
        if kind == 'equal_width':
            w.append(w[-1])
            D.append(float(rng.uniform(0.2, 5.0)))
        elif kind == 'equal_D':
            w.append(width())
            D.append(D[-1])
        else:
            w.append(width())
            D.append(float(rng.uniform(0.2, 5.0)))
        kinds.append(kind)
    return np.asarray(w), np.asarray(D), kinds


def cases(dyadic: bool):
    rng = np.random.default_rng(SEED+int(dyadic))
    return [draw_case(rng, dyadic) for _ in range(N_CASES)]


CASES_1D = cases(False)
CASES_2D = cases(True)


def grid_of(w, geom: str):
    e = np.concatenate([[0.0], np.cumsum(w)])
    if geom == 'xz':
        return fv2d.grid_xz(float(e[-1]), 10.0, x_edges=e, nz=2)
    return fv2d.grid_rz(float(e[-1]), 10.0, r_edges=e, nz=2)


def _compare_bands(head, old, fire, tag, stats):
    """Non-firing faces' off-diagonals and the diagonal of cells without a
    firing face bitwise the old rule's; an operator without a firing face
    bitwise in full."""
    hl, hd, hu = head
    ol, od, ou = old
    keep = ~fire
    assert same(hl[keep], ol[keep]) and same(hu[keep], ou[keep]), tag
    cell_fire = np.zeros(hd.size, dtype=bool)
    cell_fire[:-1] |= fire
    cell_fire[1:] |= fire
    assert same(hd[~cell_fire], od[~cell_fire]), tag
    if not fire.any():
        assert same(hd, od) and same(hl, ol) and same(hu, ou), tag
    stats['moved'] += int(np.count_nonzero((hu != ou) | (hl != ol)))


def test_b210_cases_cover_every_face_kind():
    """Guard on the draws: every face kind is well represented in both
    case sets, and the widths of the dyadic set survive edges -> diff."""
    for cs in (CASES_1D, CASES_2D):
        kinds = [k for _, _, ks in cs for k in ks]
        for k in ('full', 'equal_width', 'equal_D', 'both'):
            assert kinds.count(k) >= 60, (k, kinds.count(k))
    for w, _, _ in CASES_2D:
        assert same(np.asarray(grid_of(w, 'xz').x_mesh.cell_widths, dtype=float), w)


def test_b210_leakage_unit_level_against_the_old_rule():
    """B2-1-0 (i), leakage: 200 cases x 16 face pairs; non-firing entries
    bitwise the old rule's (MC1, MC11), firing faces K/dx_i and
    K/dx_(i+1) bitwise with the card's K (MC2, MC3, MC10), the zero-flux
    half-cell term 2 D_b/dx_b^2 (MC9), and the new rule's dense operator
    within 1e-14 relative abs-max."""
    stats = dict(moved=0, firing=0, worst=0.0)
    for j, (w, D, _) in enumerate(CASES_1D):
        mesh = mesh_from_widths(w)
        fire = FRR.fires(mesh.cell_widths, D)
        K = FRR.series_k(mesh.cell_widths, D)
        stats['firing'] += int(fire.sum())
        for left in FACES_1D:
            for right in FACES_1D:
                gl = GAMMA if left == 'robin' else None
                gr = GAMMA if right == 'robin' else None
                A = flowing.leakage(mesh, D, left, right, gamma_left=gl, gamma_right=gr)
                head = bands(A)
                old = bands(FRR.old_leakage(mesh, D, left, right, gl, gr))
                _compare_bands(head, old, fire, (j, left, right), stats)
                hl, hd, hu = head
                dx = mesh.cell_widths
                assert same(hu[fire], (K/dx[:-1])[fire]), (j, left, right)
                assert same(hl[fire], (K/dx[1:])[fire]), (j, left, right)
                if left == 'zero_flux':
                    assert hd[0] == (0.0-hu[0])-2.0*D[0]/dx[0]/dx[0]
                if right == 'zero_flux':
                    assert hd[-1] == (0.0-hl[-1])-2.0*D[-1]/dx[-1]/dx[-1]
                Lk = FR.leakage_dense(w, D, left, right, gamma_left=gl, gamma_right=gr)
                e = relmax(A.toarray(), -Lk)
                stats['worst'] = max(stats['worst'], e)
                assert e <= 1e-14, (j, left, right, e)
    assert stats['firing'] >= 200 and stats['moved'] >= 100, stats


def test_b210_transverse_unit_level_against_the_old_rule():
    """B2-1-0 (i), transverse_operator: 200 dyadic cases, x-z and r-z, r-z
    orders 0 and 2, every face pair; non-firing entries bitwise the old
    rule's, firing faces K A_f/V_i and K A_f/V_(i+1) bitwise (MC6, MC7,
    MC12), the dense operator (my_transverse) within 1e-14."""
    stats = dict(moved=0, firing=0, worst=0.0)
    for j, (w, D, _) in enumerate(CASES_2D):
        for geom in ('xz', 'rz'):
            grid = grid_of(w, geom)
            dx = np.asarray(grid.x_mesh.cell_widths, dtype=float)
            fire = FRR.fires(dx, D)
            K = FRR.series_k(dx, D)
            V = grid.transverse_volumes()
            Af = grid.transverse_face_areas()
            stats['firing'] += int(fire.sum())
            for order in ((0, 2) if geom == 'rz' else (0,)):
                for left in FACES_2D:
                    for right in FACES_2D:
                        T = fv2d.transverse_operator(grid, D, left, right, order)
                        head = bands(T)
                        old = FRR.old_transverse_bands(grid, np.asarray(D, dtype=float),
                                                       left, right, order)
                        _compare_bands(head, old, fire, (j, geom, order, left, right), stats)
                        hl, _, hu = head
                        assert same(hu[fire], (K*Af[1:-1]/V[:-1])[fire])
                        assert same(hl[fire], (K*Af[1:-1]/V[1:])[fire])
                        ref = my_transverse(edges_of(grid.x_mesh), D, (left, right), geom,
                                            order)
                        e = relmax(T.toarray(), ref)
                        stats['worst'] = max(stats['worst'], e)
                        assert e <= 1e-14, (j, geom, order, left, right, e)
    assert stats['firing'] >= 400 and stats['moved'] >= 200, stats


# ===========================================================================
# B2-1-4: structure
# ===========================================================================

def test_b214_xz_transverse_equals_leakage_bitwise():
    """x-z transverse_operator is flowing.leakage on the transverse mesh bit
    for bit on every dyadic case (graded, D jumps; MC5, MC5')."""
    n_fire = 0
    for w, D, _ in CASES_2D:
        grid = grid_of(w, 'xz')
        n_fire += int(FRR.fires(grid.x_mesh.cell_widths, D).sum())
        for left in FACES_2D:
            for right in FACES_2D:
                assert same_csc(fv2d.transverse_operator(grid, D, left, right),
                                flowing.leakage(grid.x_mesh, D, left, right))
    assert n_fire >= 200


def _sym_and_rowsum(L, V, reflecting: bool, worst):
    VL = V[:, None]*L
    s = np.abs(VL-VL.T).max()/np.abs(VL).max()
    worst['sym'] = max(worst['sym'], s)
    assert s <= 1e-15, s
    if reflecting:
        r = np.abs(L.sum(axis=1)).max()/np.abs(L).max()
        worst['rowsum'] = max(worst['rowsum'], r)
        assert r <= 1e-15, r


def test_b214_symmetry_and_row_sums(record_property):
    """V L symmetric within 1e-15 relative abs-max (leakage V = dx; fv2d V
    the transverse volumes), a reflecting operator's row sums within
    1e-15 max|L| of 0 (r-z order 0: the axis has area 0); MC10."""
    worst = dict(sym=0.0, rowsum=0.0)
    for w, D, _ in CASES_1D:
        mesh = mesh_from_widths(w)
        for left in FACES_1D:
            for right in FACES_1D:
                L = flowing.leakage(mesh, D, left, right, gamma_left=GAMMA,
                                    gamma_right=GAMMA).toarray()
                _sym_and_rowsum(L, np.asarray(mesh.cell_widths), left == right == 'reflecting',
                                worst)
    for w, D, _ in CASES_2D:
        for geom in ('xz', 'rz'):
            grid = grid_of(w, geom)
            for left in FACES_2D:
                for right in FACES_2D:
                    L = fv2d.transverse_operator(grid, D, left, right).toarray()
                    refl = right == 'reflecting' and (left == 'reflecting' or geom == 'rz')
                    _sym_and_rowsum(L, grid.transverse_volumes(), refl, worst)
    record_property('b214_sym_worst', worst['sym'])
    record_property('b214_rowsum_worst', worst['rowsum'])


def _ulp_pairs():
    """D pairs at which K and the old form differ in the last bits on the
    face of widths (1, 1 + 2^-51) (the guard that the ulp test discriminates)."""
    out = []
    for D1 in (1.0, 0.3, 1.7, 2.9, 4.1):
        for D2 in (3.0, 0.7, 2.3, 0.45, 1.3):
            out.append((D1, D2))
    return out


def test_b214_ulp_width_difference_takes_k():
    """A face whose widths differ by one ulp of the edge 2.0 at a D jump
    takes K bitwise, in leakage and in fv2d (x-z and r-z), and K differs
    from the old form there for some D pairs (MC4: np.isclose would keep
    the old form)."""
    e = np.array([0.0, 1.0, np.nextafter(2.0, 3.0), 3.5])
    grid_x = fv2d.grid_xz(float(e[-1]), 5.0, x_edges=e, nz=2)
    grid_r = fv2d.grid_rz(float(e[-1]), 5.0, r_edges=e, nz=2)
    dx = np.asarray(grid_x.x_mesh.cell_widths, dtype=float)
    assert dx[0] == 1.0 and dx[1] == 1.0+2.0**-51
    differs = 0
    for D1, D2 in _ulp_pairs():
        D = np.array([D1, D2, D2])
        K = FRR.series_k(dx, D)[0]
        _, _, hu = bands(flowing.leakage(grid_x.x_mesh, D, 'zero_flux', 'zero_flux'))
        _, _, ou = bands(FRR.old_leakage(grid_x.x_mesh, D, 'zero_flux', 'zero_flux'))
        assert hu[0] == K/dx[0]
        differs += int(hu[0] != ou[0])
        for grid in (grid_x, grid_r):
            V, Af = grid.transverse_volumes(), grid.transverse_face_areas()
            _, _, tu = bands(fv2d.transverse_operator(grid, D, 'zero_flux', 'zero_flux'))
            assert tu[0] == K*Af[1]/V[0]
    assert differs >= 3, differs


def _graded_z(spec, faces_z=None):
    """The spec on a graded axial mesh (same n_z, widths in a geometric
    ratio 1.25; D varies along z in every column, so axial faces fire)."""
    nz = spec['grid'].z_mesh.n_cells
    H = float(spec['grid'].z_mesh.length)
    w = 1.25**np.arange(nz)
    e = np.concatenate([[0.0], np.cumsum(w)])*(H/np.sum(w))
    e[-1] = H
    zm = Mesh1D(0.5*(e[:-1]+e[1:]), np.diff(e), H)
    xe = edges_of(spec['grid'].x_mesh)
    if spec['geom'] == 'xz':
        grid = fv2d.grid_xz(float(xe[-1]), x_edges=xe, z_mesh=zm)
    else:
        grid = fv2d.grid_rz(float(xe[-1]), r_edges=xe, z_mesh=zm)
    out = dict(spec, grid=grid, z_widths=np.asarray(zm.cell_widths, dtype=float))
    if faces_z is not None:
        out['faces_z'] = faces_z
    return out


def _axial_fires(spec, key='D'):
    zw = spec['z_widths']
    Dz = spec['cells'][key]
    return int(sum(FRR.fires(zw, Dz[g, i]).sum() for g in range(Dz.shape[0])
                   for i in range(Dz.shape[1])))


DENSE_CASES = [('graded', 'xz', 'mixed'), ('graded', 'rz', 'mixed'), ('graded', 'xz', 'channel'),
               ('aniso', 'xz', 'mixed'), ('aniso', 'rz', 'mixed'), ('aniso', 'rz', 'open')]


@pytest.mark.parametrize('name,geom,inlet', DENSE_CASES)
def test_b214_dense_blocks_on_graded_z(name, geom, inlet, record_property):
    """B2-1-4: removal_block, fission_block, block(1.0) (r-z also order 2)
    of the B1-3 graded spec and the B2-0-4 anisotropic spec, each on a
    graded z mesh (axial and transverse faces fire), against the own dense
    assembly with the new rule, 1e-14 relative abs-max."""
    if name == 'graded':
        spec = _graded_z(spec_graded(geom, inlet))
        ref, key = my_dense, 'D'
    else:
        spec = _graded_z(spec_aniso(geom, inlet))
        ref, key = my_dense_aniso, 'D_z'
    assert _axial_fires(spec, key) >= 10
    s2 = spec_system(spec) if name == 'graded' else fv2d.system_2d(
        spec['grid'], spec['profile'], spec['inlet'], None, spec['precursors'],
        cells=spec['cells'], loop_time_s=spec['loop_time_s'],
        return_fraction=spec['return_fraction'], faces_x=spec['faces_x'],
        faces_z=spec['faces_z'], verified_band_rad_s=BAND)
    s = s2.nu_scale
    _, a0, b = ref(spec, 0.0, s)
    e = {'A0': relmax(dense(s2.removal_block()), a0.real),
         'F': relmax(dense(s2.fission_block()), -b.real),
         'block(1.0)': relmax(dense(s2.block(1.0)), ref(spec, 1.0, s)[0])}
    if geom == 'rz':
        e['block(1.0, m=2)'] = relmax(dense(s2.block(1.0, order=2)), ref(spec, 1.0, s, order=2)[0])
    for k, v in e.items():
        record_property(f'b214_{name}_{k}', v)
        assert v <= 1e-14, (k, v)
    assert np.all(s2.phi0 > 0)


# ===========================================================================
# the summary clause (MC8, MC13, MC14, MC15)
# ===========================================================================

def _clause_system(Dfun, graded_x=True, aniso=None, geom='xz', nx=5, nz=4):
    t = np.linspace(0.0, 1.0, nx+1)
    if graded_x:
        e = 40.0*(t+0.3*t*(1.0-t))
        grid = (fv2d.grid_xz(40.0, 30.0, x_edges=e, nz=nz) if geom == 'xz'
                else fv2d.grid_rz(40.0, 30.0, r_edges=e, nz=nz))
    else:                   # slab_1d: np.full widths, no face can fire
        grid = (fv2d.grid_xz(40.0, 30.0, nx, nz) if geom == 'xz'
                else fv2d.grid_rz(40.0, 30.0, nx, nz))
    ii, kk = np.meshgrid(np.arange(nx), np.arange(nz), indexing='ij')
    cells = dict(D=Dfun(ii, kk)[None].astype(float), v=np.full((1, nx, nz), 2.0e5),
                 sigma_a=np.full((1, nx, nz), 0.011), nu_sigma_f=np.full((1, nx, nz), 0.0175))
    if aniso is not None:
        cells['D_z'] = aniso(ii, kk)[None].astype(float)
    return fv2d.system_2d(grid, 10.0, 'open', None, [dict(p) for p in PRE3], cells=cells,
                          nu_scale=1.0, verified_band_rad_s=BAND)


def _has_clause(s2) -> bool:
    t = s2.describe()['transverse']
    assert t.count(fv2d.FACE_K_CLAUSE) <= 1
    return t.endswith(fv2d.FACE_K_CLAUSE)


@pytest.mark.parametrize('geom', ['xz', 'rz'])
def test_summary_clause_follows_the_transverse_faces(geom):
    """The summary record's ``transverse`` string carries the K clause iff
    some transverse face of the system takes K: graded edges with a D jump
    across columns (yes, MC13), graded edges with D varying only along z
    (no: axial faces are not transverse; MC8), uniform edges with D jumps
    (no), a uniform medium on graded edges (no), a jump in axial row 2
    only (yes; MC15)."""
    assert _has_clause(_clause_system(lambda i, k: 1.0+0.3*i+0.1*k, geom=geom))
    assert not _has_clause(_clause_system(lambda i, k: 1.0+0.0*i+0.2*k, geom=geom))
    assert not _has_clause(_clause_system(lambda i, k: 1.0+0.3*i, graded_x=False, geom=geom))
    assert _has_clause(_clause_system(lambda i, k: 1.0+0.3*i*(k == 2), geom=geom))
    t = np.linspace(0.0, 1.0, 6)
    grid = fv2d.grid_xz(40.0, 30.0, x_edges=40.0*(t+0.3*t*(1.0-t)), nz=4)
    s2 = fv2d.system_2d(grid, 10.0, 'open', dict(D=1.3, v=2.0e5, sigma_a=0.011, u=10.0,
                                                 nu_sigma_f=0.0175),
                        [dict(p) for p in PRE3], nu_scale=1.0, verified_band_rad_s=BAND)
    assert not _has_clause(s2)


def test_summary_clause_reads_the_transverse_d():
    """Anisotropic media: the clause follows D (transverse), never D_z
    (MC14): D jumping across columns with D_z uniform carries it; D
    uniform across columns with D_z jumping does not."""
    assert _has_clause(_clause_system(lambda i, k: 1.0+0.3*i, aniso=lambda i, k: 0.5+0.0*i))
    assert not _has_clause(_clause_system(lambda i, k: 1.0+0.0*i,
                                          aniso=lambda i, k: 0.5+0.2*i))


def _clause_system_2g(D0fun, D1fun, geom='xz', nx=5, nz=4):
    """Two groups on graded transverse edges, group g's transverse D given
    by Dgfun(i, k); chi_prompt all fast, a down-scatter, FAM2's families."""
    t = np.linspace(0.0, 1.0, nx+1)
    e = 40.0*(t+0.3*t*(1.0-t))
    grid = (fv2d.grid_xz(40.0, 30.0, x_edges=e, nz=nz) if geom == 'xz'
            else fv2d.grid_rz(40.0, 30.0, r_edges=e, nz=nz))
    ii, kk = np.meshgrid(np.arange(nx), np.arange(nz), indexing='ij')

    def per_group(a, b):
        return np.broadcast_to(np.array([a, b])[:, None, None], (2, nx, nz)).copy()

    cells = dict(D=np.stack([np.asarray(D0fun(ii, kk), dtype=float)+0.0*ii,
                             np.asarray(D1fun(ii, kk), dtype=float)+0.0*ii]),
                 v=per_group(1.8e7, 3.0e5), sigma_a=per_group(2.0e-3, 6.0e-2),
                 nu_sigma_f=per_group(3.0e-3, 9.0e-2), chi_prompt=per_group(1.0, 0.0))
    cells['scatter'] = np.broadcast_to(
        np.array([[0.0, 1.0e-4], [2.0e-2, 0.0]])[:, :, None, None], (2, 2, nx, nz)).copy()
    return fv2d.system_2d(grid, 10.0, 'open', None, [dict(p) for p in FAM2], cells=cells,
                          nu_scale=1.0, verified_band_rad_s=BAND)


def _my_firing_faces(s2, g) -> int:
    """Test author's count of group g's firing transverse faces: a loop over
    (face i, row k), widths from the grid's edges, D from the system's
    cells (exact float !=)."""
    w = np.diff(edges_of(s2.grid.x_mesh))
    D = s2.cell_values('D')
    nx, nz = D.shape[1], D.shape[2]
    return sum(1 for i in range(nx-1) for k in range(nz)
               if w[i] != w[i+1] and D[g, i, k] != D[g, i+1, k])


@pytest.mark.parametrize('geom', ['xz', 'rz'])
def test_summary_clause_two_groups(geom):
    """REV-3d096a7-01 (verifier's O5: ``_series_face_count`` judges group 0
    only): with G = 2 the clause and the count follow every group. Group 0
    uniform and group 1 jumping across columns (in rows 1 and 3 only):
    clause present, count = group 1's firing faces (> 0); the mirror, group 0
    jumping and group 1 uniform: clause present, count = group 0's; both
    uniform across columns (z variation only): no clause, count 0."""
    rows = lambda k: (k % 2 == 1)                                    # noqa: E731
    s_hi = _clause_system_2g(lambda i, k: 1.4+0.0*i+0.1*k,
                             lambda i, k: 0.4+0.07*i*rows(k), geom=geom)
    n1 = _my_firing_faces(s_hi, 1)
    assert _my_firing_faces(s_hi, 0) == 0 and n1 == 4*2
    assert fv2d._series_face_count(s_hi.grid, s_hi._p) == n1
    assert _has_clause(s_hi)
    s_lo = _clause_system_2g(lambda i, k: 1.4+0.2*i*rows(k),
                             lambda i, k: 0.4+0.0*i+0.03*k, geom=geom)
    n0 = _my_firing_faces(s_lo, 0)
    assert _my_firing_faces(s_lo, 1) == 0 and n0 == 4*2
    assert fv2d._series_face_count(s_lo.grid, s_lo._p) == n0
    assert _has_clause(s_lo)
    s_no = _clause_system_2g(lambda i, k: 1.4+0.0*i+0.1*k,
                             lambda i, k: 0.4+0.0*i+0.03*k, geom=geom)
    assert fv2d._series_face_count(s_no.grid, s_no._p) == 0
    assert not _has_clause(s_no)


def test_rows_decide_per_row():
    """_transverse_cells: each axial row takes its own decision (MC15 of the
    implementer's list as first written): a jump in row 2 only moves row 2's
    entries away from the old rule and leaves rows 0, 1, 3 bitwise."""
    s_new = _clause_system(lambda i, k: 1.0+0.3*i*(k == 2))
    T = s_new.removal_block().toarray()
    nx, nz, F = 5, 4, 2
    grid = s_new.grid
    D2 = 1.0+0.3*np.arange(nx)
    lo, dg, up = fv2d._transverse_bands(grid, D2, 'zero_flux', 'zero_flux', 0)
    olo, odg, oup = FRR.old_transverse_bands(grid, D2, 'zero_flux', 'zero_flux', 0)
    assert not same(up, oup)
    idx = (np.arange(nx)*F+0)*nz+2
    sub = T[np.ix_(idx, idx)]
    assert same(np.diag(sub, 1), -up) and same(np.diag(sub, -1), -lo)


# ===========================================================================
# B2-1-2: 1-D exactness against the closed form
# ===========================================================================

A1, L1 = 40.0, 100.0
M1 = dict(D=1.0, sigma_a=0.02)
M2 = dict(D=3.0, sigma_a=0.05)
GRADED_1D = ((20, 10), (40, 20), (80, 40), (160, 80), (320, 160))
EQUAL_1D = ((20, 30), (40, 60), (80, 120), (160, 240))


def exact_cell_averages(edges, D2: float = 3.0) -> np.ndarray:
    """-D phi'' + sigma_a phi = 1 on [0, 40] (D 1.0, sigma_a 0.02) and [40,
    100] (D D2, sigma_a 0.05), phi(0) = phi(100) = 0, phi and D phi'
    continuous at 40: phi_1 = q1 (1 - cosh k1 x) + B sinh k1 x, phi_2 = q2 (1
    - cosh k2 y) + E sinh k2 y (y = 100 - x), q = 1/sigma_a, k =
    sqrt(sigma_a/D); cell averages from the antiderivatives, 40 digits."""
    with mp.workdps(40):
        d1, d2 = _mpf(M1['D']), _mpf(D2)
        s1, s2 = _mpf(M1['sigma_a']), _mpf(M2['sigma_a'])
        k1, k2 = mp.sqrt(s1/d1), mp.sqrt(s2/d2)
        q1, q2 = 1/s1, 1/s2
        a, b = mp.mpf(A1), mp.mpf(L1-A1)
        M = mp.matrix([[mp.sinh(k1*a), -mp.sinh(k2*b)],
                       [d1*k1*mp.cosh(k1*a), d2*k2*mp.cosh(k2*b)]])
        rhs = mp.matrix([q2*(1-mp.cosh(k2*b))-q1*(1-mp.cosh(k1*a)),
                         d1*k1*q1*mp.sinh(k1*a)+d2*k2*q2*mp.sinh(k2*b)])
        B, E = mp.lu_solve(M, rhs)

        def F1(x):
            return q1*x-q1*mp.sinh(k1*x)/k1+B*mp.cosh(k1*x)/k1

        def F2(x):
            y = L1-x
            return q2*x+q2*mp.sinh(k2*y)/k2-E*mp.cosh(k2*y)/k2

        out = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            lo, hi = mp.mpf(float(lo)), mp.mpf(float(hi))
            F = F1 if hi <= a else F2
            assert lo >= a or hi <= a
            out.append((F(hi)-F(lo))/(hi-lo))
        return np.array([float(v) for v in out])


def slab_solve(n1: int, n2: int, D2: float = 3.0):
    w = np.concatenate([np.full(n1, A1/n1), np.full(n2, (L1-A1)/n2)])
    if n1*n2 and A1/n1 == (L1-A1)/n2:
        w = np.full(n1+n2, A1/n1)
    mesh = mesh_from_widths(w)
    e = np.concatenate([[0.0], np.cumsum(w)])
    low = np.arange(n1+n2) < n1
    D = np.where(low, M1['D'], D2)
    sa = np.where(low, M1['sigma_a'], M2['sigma_a'])
    out = flowing.solve_coupled_arrays(mesh, D, 2.0e5, sa, 0.0, 1.0, [], 0.0, source_n=1.0,
                                       left='zero_flux', right='zero_flux')
    phi = np.asarray(out[0])
    return phi, e, w, D


def slab_error(n1, n2, D2=3.0):
    phi, e, _, _ = slab_solve(n1, n2, D2)
    ref = exact_cell_averages(e, D2)
    return float(np.abs(np.real(phi).ravel()-ref).max()/np.abs(ref).max())


@pytest.fixture(scope='module')
def b212_head():
    return [slab_error(n1, n2) for n1, n2 in GRADED_1D]


@pytest.fixture(scope='module')
def b212_base():
    mpatch = pytest.MonkeyPatch()
    try:
        FRR.old_rule(mpatch)
        return [slab_error(n1, n2) for n1, n2 in GRADED_1D]
    finally:
        mpatch.undo()


def test_b212_graded_order_at_head(b212_head, record_property):
    """B2-1-2: graded (h2 = 3 h1), p = log2(e(160, 80)/e(320, 160)) in
    [1.8, 2.2] (MC2, MC3, MC5, MC9)."""
    e = b212_head
    ps = [math.log2(e[i]/e[i+1]) for i in range(len(e)-1)]
    record_property('b212_errors_head', e)
    record_property('b212_orders_head', ps)
    assert 1.8 <= ps[-1] <= 2.2, ps
    assert e[-1] <= 2.0e-4, e


def test_b212_graded_order_of_the_old_rule(b212_base, record_property):
    """B2-1-2: the old rule (patched in) is first order on the same meshes,
    p <= 1.3 (the check discriminates)."""
    e = b212_base
    ps = [math.log2(e[i]/e[i+1]) for i in range(len(e)-1)]
    record_property('b212_errors_base', e)
    record_property('b212_orders_base', ps)
    assert ps[-1] <= 1.3, ps


def _solve_both(monkeypatch, n1, n2, D2):
    head = slab_solve(n1, n2, D2)[0]
    with monkeypatch.context() as m:
        FRR.old_rule(m)
        old = slab_solve(n1, n2, D2)[0]
    return head, old


def test_b212_equal_widths_bitwise_and_second_order(monkeypatch, record_property):
    """B2-1-2: equal widths everywhere (n1, n2) in (20, 30) ... (160, 240):
    head bitwise the old rule, p of the last pair in [1.8, 2.2]."""
    errs = []
    for n1, n2 in EQUAL_1D:
        head, old = _solve_both(monkeypatch, n1, n2, 3.0)
        assert same(head, old), (n1, n2)
        errs.append(slab_error(n1, n2))
    p = math.log2(errs[-2]/errs[-1])
    record_property('b212_equal_errors', errs)
    assert 1.8 <= p <= 2.2, p


def test_b212_graded_equal_d_bitwise(monkeypatch):
    """B2-1-2: graded with D = 1.0 in both regions: head bitwise the old
    rule on every graded mesh."""
    for n1, n2 in GRADED_1D[:4]:
        head, old = _solve_both(monkeypatch, n1, n2, 1.0)
        assert same(head, old), (n1, n2)


def test_b212_reference_against_the_expm_route():
    """The closed form against flowing.steady_source_cell_averages with
    regions (the card's expm reference) on the finest graded mesh, 1e-8
    relative abs-max (observed 1.43e-9 on owl: the expm route's own
    roundoff grows toward the far zero-flux face, about exp(k L) eps; 1.6e-7
    relative in the last cell even for one uniform region; the FV errors
    judged above are 1.6e-4 and larger)."""
    n1, n2 = GRADED_1D[-1]
    _, e, w, _ = slab_solve(n1, n2)
    mesh = mesh_from_widths(w)
    med = dict(D=M1['D'], v=2.0e5, sigma_a=M1['sigma_a'], nu_sigma_f=0.0, u=1.0)
    reg = [dict(x0=0.0, x1=A1, medium=med),
           dict(x0=A1, x1=L1, medium=dict(med, D=M2['D'], sigma_a=M2['sigma_a']))]
    out = flowing.steady_source_cell_averages(med, [], L1, None, 0.0, mesh, source_n=1.0,
                                              regions=reg, left='zero_flux', right='zero_flux')
    ref = exact_cell_averages(e)
    got = np.real(np.asarray(out[0])).ravel()
    assert relmax(got, ref) <= 1e-8


# ===========================================================================
# B2-1-3: 2-D exact references on graded meshes
# ===========================================================================

NC_A = (40, 80, 160, 320)
N_B = (20, 40, 80, 160)
K_A_RECORD = 1.53679009422514881           # r4b2-1-b213r NOTES (40 digits there)


def _a_buckling(k):
    return [(_mpf(m['nu_sigma_f'])/k-_mpf(m['sigma_a']))/_mpf(m['D']) for m in (CORE, SHELL)]


def det_a(k):
    """B1-4's radial determinant, axial term 0: flux and current
    continuity at r = 50, zero flux at R (shell J0, Y0; core J0 or I0)."""
    k = mp.mpf(k)
    B1, B2 = _a_buckling(k)
    a, R = mp.mpf(A3_R), mp.mpf(R3)
    pc, jc = _radial(B1, _mpf(CORE['D']), a, 'J')
    pj, jj = _radial(B2, _mpf(SHELL['D']), a, 'J')
    py, jy = _radial(B2, _mpf(SHELL['D']), a, 'Y')
    return mp.det(mp.matrix([[pj, py, -pc], [jj, jy, -jc],
                             [_radial(B2, 1, R, 'J')[0], _radial(B2, 1, R, 'Y')[0], 0]]))


def flux_a_positive(k) -> bool:
    B1, B2 = _a_buckling(mp.mpf(k))
    a, R = mp.mpf(A3_R), mp.mpf(R3)
    pc = _radial(B1, 1, a, 'J')[0]
    M = mp.matrix([[_radial(B2, 1, a, 'J')[0], _radial(B2, 1, a, 'Y')[0]],
                   [_radial(B2, 1, R, 'J')[0], _radial(B2, 1, R, 'Y')[0]]])
    cc = mp.lu_solve(M, mp.matrix([pc, 0]))
    core = [_radial(B1, 1, mp.mpf(r), 'J')[0] for r in np.linspace(0.0, A3_R, 101)]
    shell = [cc[0]*_radial(B2, 1, mp.mpf(r), 'J')[0]+cc[1]*_radial(B2, 1, mp.mpf(r), 'Y')[0]
             for r in np.linspace(A3_R, R3, 101)[:-1]]
    return all(v > 0 for v in core+shell)


@pytest.fixture(scope='module')
def exact_k():
    with mp.workdps(40):
        kinf_s = _mpf(SHELL['nu_sigma_f'])/_mpf(SHELL['sigma_a'])
        ka = largest_positive_root(det_a, flux_a_positive, 1.0, float(kinf_s)*(1.0-1e-9))
        kc = min(_mpf(m['nu_sigma_f'])/_mpf(m['sigma_a']) for m in (CORE, SHELL))
        kb = largest_positive_root(f_c, flux_c_positive, 1.0, float(kc)*(1.0-1e-9))
        return dict(a=float(ka), b=float(kb))


def k_radial(nc: int) -> float:
    """(a''): B2-0-3 (b)'s media (D_z 1.8 core, 0.6 shell), r edges
    linspace(0, 50, n_c + 1) then 50 + 50 j/(n_c/2), reflecting z faces,
    n_z = 2, zero flux at r = R, open inlet, u = 1e-8."""
    e = np.concatenate([np.linspace(0.0, A3_R, nc+1),
                        A3_R+(R3-A3_R)*np.arange(1, nc//2+1)/(nc//2)])
    grid = fv2d.grid_rz(R3, H3, r_edges=e, nz=2)
    nr = grid.nx
    core = np.asarray(grid.x_mesh.cell_centers, dtype=float) < A3_R

    def field(a, b):
        return np.broadcast_to(np.where(core, a, b)[None, :, None], (1, nr, 2)).copy()

    cells = {k: field(CORE[k], SHELL[k]) for k in ('D', 'sigma_a', 'nu_sigma_f')}
    cells['D_z'] = field(*DZ3)
    cells['v'] = np.full((1, nr, 2), 2.0e5)
    s2 = fv2d.system_2d(grid, 1e-8, 'open', None, [dict(p) for p in PRE3], cells=cells,
                        faces_x=('zero_flux', 'zero_flux'),
                        faces_z=('reflecting', 'reflecting'), verified_band_rad_s=BAND)
    assert np.all(s2.phi0 > 0) and abs(np.imag(s2.k1)) <= 1e-12*abs(s2.k1)
    return float(np.real(s2.k1))


def k_axial(n: int) -> float:
    """(b'): B2-0-3 (c) (two axial layers, D_z 1.8 lower, 0.6 upper) with n
    equal z cells in [0, 40] and n in [40, 100] cm, n_r = n, zero-flux faces."""
    ze = np.concatenate([np.linspace(0.0, A3_Z, n+1), A3_Z+(H3-A3_Z)*np.arange(1, n+1)/n])
    zm = Mesh1D(0.5*(ze[:-1]+ze[1:]), np.diff(ze), float(ze[-1]))
    grid = fv2d.grid_rz(R3, H3, n, z_mesh=zm)
    nz = grid.z_mesh.n_cells
    low = np.broadcast_to((np.asarray(zm.cell_centers) < A3_Z)[None, :], (n, nz))
    cells = {k: np.where(low, CORE[k], SHELL[k])[None].copy()
             for k in ('D', 'sigma_a', 'nu_sigma_f')}
    cells['D_z'] = np.where(low, DZ3[0], DZ3[1])[None].copy()
    cells['v'] = np.full((1, n, nz), 2.0e5)
    s2 = fv2d.system_2d(grid, 1e-8, 'open', None, [dict(p) for p in PRE3], cells=cells,
                        faces_x=('zero_flux', 'zero_flux'), faces_z=('zero_flux', 'zero_flux'),
                        verified_band_rad_s=BAND)
    assert np.all(s2.phi0 > 0) and abs(np.imag(s2.k1)) <= 1e-12*abs(s2.k1)
    return float(np.real(s2.k1))


def _order(ks):
    return math.log2((ks[1]-ks[2])/(ks[2]-ks[3]))


def _ks(case, old: bool):
    fun, meshes = (k_radial, NC_A) if case == 'a' else (k_axial, N_B)
    if not old:
        return [fun(n) for n in meshes]
    mpatch = pytest.MonkeyPatch()
    try:
        FRR.old_rule(mpatch)
        return [fun(n) for n in meshes]
    finally:
        mpatch.undo()


def test_b213_exact_k_of_record(exact_k, record_property):
    """(a'')'s exact k (own determinant, axial term 0) is the record's
    1.53679009422514881 to the last bit; (b')'s exact k is B2-0-3 (c)'s."""
    record_property('b213_exact', exact_k)
    assert exact_k['a'] == K_A_RECORD
    assert 1.40 < exact_k['b'] < 1.43


@pytest.mark.parametrize('case', ['a', 'b'])
def test_b213_head_order_and_richardson(case, exact_k, record_property):
    """B2-1-3 (a'') radial and (b') axial at head: p of the three finest in
    [1.8, 2.2], Richardson k within 1e-6 relative of the exact k (MC2,
    MC3, MC5, MC5', MC6, MC7, MC12)."""
    ks = _ks(case, old=False)
    kx = exact_k[case]
    p = _order(ks)
    kr = ks[3]+(ks[3]-ks[2])/(2.0**p-1.0)
    record_property(f'b213{case}_k', ks)
    record_property(f'b213{case}_p', p)
    record_property(f'b213{case}_p_coarse', math.log2((ks[0]-ks[1])/(ks[1]-ks[2])))
    record_property(f'b213{case}_kR_rel', kr/kx-1.0)
    record_property(f'b213{case}_kR_p2_rel', (ks[3]+(ks[3]-ks[2])/3.0)/kx-1.0)
    assert 1.8 <= p <= 2.2, p
    assert abs(kr/kx-1.0) <= 1e-6, kr/kx-1.0


@pytest.mark.parametrize('case', ['a', 'b'])
def test_b213_old_rule_is_first_order(case, record_property):
    """B2-1-3 at the base (the old rule patched in): p <= 1.3 (the
    redesigned (a'') and (b') discriminate)."""
    ks = _ks(case, old=True)
    p = _order(ks)
    record_property(f'b213{case}_p_base', p)
    assert p <= 1.3, p
