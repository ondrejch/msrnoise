"""Tests for TASK-20261123-02 P1: the numerics fixes of OpenCode review
OCR-20261123-01, session S1 (items N1-N19 of the card; T1.1 and T1.2 are in
test_scan_dominance.py and test_modal_p6a.py).

Each test is written from the card's item text and from independent
arithmetic, never from the implementer's drivers:

* N1 (bug): a mesh cell that straddles a region boundary is refused by
  propagating_reference_cell_averages on both steady paths, before any
  steady check or solve (the multiple-shooting path used to integrate such
  a cell with its midpoint region's matrices: 2.2e-3 off, certified at
  9e-13). The reviewer's 2-G case at D != 1 (fast D = 4 D0 in the right
  region).
* N2 (bug): noise_field.importance on a flowing system with no precursor
  family (C = 0) returns precursor (D, 0, n), and its neutron part is the
  dense transposed solve y = A^-T r (NRH 35) with r built here from the
  uniform detector's definition (dx/L per cell).
* N3-N7, N10, N13-N19: one refusal or layout rule each, with the accepted
  neighbours of every refusal pinned (a scalar or a one-value-per-cell
  precursor source; a one-element beta; a supplied subcritical nu_scale and
  the r-z orders m >= 1 at omega = 0; the 1 x 3 grid; h = 1e-5 cm).
* N8, N9: the 1-group walk reports the cell of its last pass walked, and
  critical_sigma_a hands that cell to the dominance refusal.

Accepted paths are checked bit for bit against the arithmetic that the
base commit ran (a hand-filled right-hand side through the same
spsolve(coupled_block), the conversion of the level without the check, the
scalar-beta block), so they pin "unchanged" without stored doubles.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import mpmath
import numpy as np
import pytest
from scipy.sparse.linalg import spsolve

from msrnoise import (analytical, config, flowing, fv2d, modal, noise_field, noise_sim,
                      operators, shooting, spectra)
from msrnoise.mesh import Mesh1D, slab_1d

ROOT = Path(__file__).resolve().parents[1]
MAT = ROOT/'configs'/'materials'


def _shipped(name: str):
    d = config.load_yaml(MAT/f'{name}.yaml')
    return dict(d['medium']), [dict(p) for p in d['precursors']]


def _edges_mesh(edges) -> Mesh1D:
    e = np.asarray(edges, dtype=float)
    w = np.diff(e)
    return Mesh1D(e[:-1]+w/2, w, float(e[-1]))


_ALIGN_MSG = 'mesh cells must align with region boundaries'
_PRE_MSG = 'finite nonnegative beta and positive lambda required'
_SUM_MSG = 'sum of precursor beta over families must be less than one in every group'

# ==========================================================================
# N1: a straddling cell in propagating_reference_cell_averages
# ==========================================================================

L1 = 100.0


@pytest.fixture(scope='module')
def misaligned_case():
    """The reviewer's case (S1-03 probe_misaligned4): shipped 2-G medium,
    L = 100 cm, regions (0, 50) and (50, 100) with D = [4 D0, D1] on the
    right, open inlet, r = 1, the multiple-shooting scan root."""
    med, pre = _shipped('msr_2g_flowing')
    med2 = dict(med, D=[4.0*med['D'][0], med['D'][1]])
    regs = [dict(x0=0.0, x1=50.0, medium=med), dict(x0=50.0, x1=100.0, medium=med2)]
    crit = flowing.critical_sigma_a(med, pre, L1, None, 1.0, regions=regs,
                                    steady='multiple_shooting')
    return med, pre, regs, crit[1]


def _prop(case, mesh, steady, **kw):
    med, pre, regs, sa = case
    return flowing.propagating_reference_cell_averages(
        med, pre, mesh, 1.0, None, 1.0, {'sigma_a': 1e-3}, sigma_a=sa, regions=regs,
        steady=steady, **kw)


_STRADDLE = (0.0, 40.0, 60.0, 80.0, 100.0)          # [40, 60] straddles x = 50
_ALIGNED = (0.0, 40.0, 50.0, 60.0, 80.0, 100.0)


@pytest.mark.parametrize('steady', ['single_shooting', 'multiple_shooting'])
def test_n1_straddling_cell_refused_before_any_solve(misaligned_case, steady, monkeypatch):
    calls = []
    orig = flowing._critical_steady_checks

    def spy(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(flowing, '_critical_steady_checks', spy)
    with pytest.raises(ValueError) as ei:
        _prop(misaligned_case, _edges_mesh(_STRADDLE), steady)
    assert str(ei.value) == _ALIGN_MSG
    assert calls == [], 'the refusal must come before the steady checks and any solve'


@pytest.mark.parametrize('offset,refused', [(1e-6, True), (-1e-6, True), (1e-11, False)])
def test_n1_alignment_tolerance_is_the_cell_matrix_rule(misaligned_case, offset, refused):
    # The cell-matrix rule accepts a cell within 1e-9 cm of its region; a
    # face 1e-6 cm off the boundary straddles it (1000x the rule), 1e-11 cm
    # (100x below) does not. Multiple shooting, the path the bug was on.
    edges = list(_ALIGNED)
    edges[2] = 50.0+offset
    mesh = _edges_mesh(edges)
    if refused:
        with pytest.raises(ValueError, match=re.escape(_ALIGN_MSG)):
            _prop(misaligned_case, mesh, 'multiple_shooting')
    else:
        out = _prop(misaligned_case, mesh, 'multiple_shooting')
        assert np.all(np.isfinite(np.asarray(out['phi'])))


def test_n1_aligned_mesh_solves_on_both_paths(misaligned_case):
    # The aligned 5-cell mesh solves on both paths, and the two paths agree
    # within the sum of their own error estimates (each below the 1e-3
    # determinacy tolerance), per group relative to that group's max |phi|.
    mesh = _edges_mesh(_ALIGNED)
    ms = _prop(misaligned_case, mesh, 'multiple_shooting')
    ss = _prop(misaligned_case, mesh, 'single_shooting')
    a, b = np.atleast_2d(ms['phi']), np.atleast_2d(ss['phi'])
    assert a.shape == b.shape == (2, 5)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    tol = 1.25*(float(ms['error_estimate'])+float(ss['error_estimate']))+1e-12
    for g in range(2):
        e = np.abs(a[g]-b[g]).max()/np.abs(a[g]).max()
        assert e <= tol, (g, e, tol)


# ==========================================================================
# N2: importance with no precursor family (C = 0)
# ==========================================================================

def test_n2_importance_without_precursors():
    L, n = 100.0, 64
    m = slab_1d(L, n)
    D, v, u, nsf = 1.0, 1.0e5, 20.0, 1.0e-2
    sa = nsf-D*(np.pi/L)**2
    medium = dict(D=D, v=v, sigma_a=sa, nu_sigma_f=nsf, u=u)
    s = noise_sim.flowing_system(m, medium, [], None, 1.0, verified_band_rad_s=(0.1, 1e3),
                                 sigma_a=sa, left='zero_flux', right='zero_flux')
    assert (s.G, s.C, s.n) == (1, 0, n)
    det = [noise_sim.Detector('u', 'uniform')]
    out = noise_field.importance(s, det, 0.3)
    assert out['precursor'].shape == (1, 0, n)
    assert out['neutron'].shape == (1, 1, n)
    # the uniform detector: the flux average, dx/L per cell
    r = m.cell_widths/L
    np.testing.assert_allclose(np.asarray(out['rows'])[0], r, rtol=1e-15, atol=0)
    A = noise_field.system_block(s, 0.3).toarray()
    assert A.shape == (n, n)
    y = np.linalg.solve(A.T, r.astype(complex))            # transposed, not conjugated
    got = out['neutron'][0, 0]
    # The system sits at the continuous critical sigma_a, so A(0.3) is near
    # the critical pole (kappa_1 = 6.9e5): the card's fixed 1e-12 between
    # the two double routes is ill-posed there (measured 3.66e-12, owl
    # SkylakeX and Haswell). Judged as NRH 41 says: each route against an
    # extended-precision solve of the same matrix within 10 kappa_1 eps
    # (bound 1.5e-9; measured splu 3.07e-12, dense 5.9e-13).
    k1 = np.linalg.norm(A, 1)*np.linalg.norm(np.linalg.inv(A), 1)
    bound = 10.0*k1*np.finfo(float).eps
    assert 1e5 < k1 < 1e7, k1
    with mpmath.workdps(40):
        At = mpmath.matrix([[mpmath.mpc(complex(A[j, i])) for j in range(n)] for i in range(n)])
        yt = mpmath.lu_solve(At, mpmath.matrix([mpmath.mpf(float(x)) for x in r]))
        yt = np.array([complex(yt[i]) for i in range(n)])
    den = np.abs(yt).max()
    e_splu = np.abs(got-yt).max()/den
    e_dense = np.abs(y-yt).max()/den
    assert e_splu <= bound and e_dense <= bound, (e_splu, e_dense, bound)
    assert np.abs(got-y).max()/den <= bound
    # the conjugate-transpose route differs by far more (NRH 35)
    yh = np.linalg.solve(A.conj().T, r.astype(complex))
    assert np.abs(got-yh).max()/den > 1e-6


# ==========================================================================
# N3: source_c layout in the FV solves
# ==========================================================================

_N3_MED = dict(D=1.3, v=2.2e5, sigma_a=0.012, nu_sigma_f=0.01, u=20.0)
_N3_PRE = [dict(beta=0.0064, **{'lambda': 0.0784})]
_N3_MESH = slab_1d(40.0, 4)


def _n3_solve(which, source_c):
    if which == 'solve_coupled':
        return flowing.solve_coupled(_N3_MESH, _N3_MED, _N3_PRE, 0.3, 8.0, 1.0,
                                     source_n=1.0, source_c=source_c)
    md = _N3_MED
    return flowing.solve_coupled_arrays(_N3_MESH, md['D'], md['v'], md['sigma_a'],
                                        md['nu_sigma_f'], md['u'], _N3_PRE, 0.3, 8.0, 1.0,
                                        source_n=1.0, source_c=source_c)


@pytest.mark.parametrize('which', ['solve_coupled', 'solve_coupled_arrays'])
@pytest.mark.parametrize('bad,text', [
    (np.array([1.0, 2.0, 3.0, 4.0]), 'exactly'),       # a bare per-cell array: 4 families
    ([1.0, 2.0], 'exactly'),                            # two entries for one family
    ([np.array([5.0])], 'a scalar or one value per cell'),
    ([np.array([1.0, 2.0])], 'a scalar or one value per cell'),
    ([np.ones((1, 4))], 'a scalar or one value per cell'),
], ids=['bare-per-cell', 'two-entries', 'len1-entry', 'len2-entry', '2d-entry'])
def test_n3_source_c_layout_refused(which, bad, text):
    with pytest.raises(ValueError) as ei:
        _n3_solve(which, bad)
    msg = str(ei.value)
    assert 'source_c' in msg, msg
    if text == 'a scalar or one value per cell':
        assert text in msg, msg


def _n3_by_hand(which, source_c_cells: np.ndarray):
    """The base commit's arithmetic: b filled by hand, then spsolve of the
    solve's own block (coupled_block or coupled_block_arrays)."""
    n = _N3_MESH.n_cells
    b = np.zeros(2*n, dtype=complex)
    b[:n] = 1.0
    b[n:] = source_c_cells
    md = _N3_MED
    if which == 'solve_coupled':
        A = flowing.coupled_block(_N3_MESH, md, _N3_PRE, 0.3, 8.0, 1.0)
    else:
        A = flowing.coupled_block_arrays(_N3_MESH, md['D'], md['v'], md['sigma_a'],
                                         md['nu_sigma_f'], md['u'], _N3_PRE, 0.3, 8.0, 1.0,
                                         groups=1)
    x = spsolve(A, b)
    return x[:n], x[n:]


@pytest.mark.parametrize('which', ['solve_coupled', 'solve_coupled_arrays'])
@pytest.mark.parametrize('good,cells', [
    ([np.arange(4.0)], np.arange(4.0)),
    ([1.0], np.full(4, 1.0)),
    ((2.5,), np.full(4, 2.5)),
], ids=['per-cell', 'scalar', 'tuple-scalar'])
def test_n3_source_c_accepted_unchanged(which, good, cells):
    phi, c = _n3_solve(which, good)
    phi_h, c_h = _n3_by_hand(which, cells)
    assert len(c) == 1
    assert np.array_equal(phi, phi_h) and np.array_equal(c[0], c_h)


# ==========================================================================
# N4, N5, N6: check_precursors at entry
# ==========================================================================

_BAD_FAMILIES = [
    ([dict(beta=-0.1, **{'lambda': 0.0784})], _PRE_MSG),
    ([dict(beta=0.0064, **{'lambda': -0.0784})], _PRE_MSG),
    ([dict(beta=1.5, **{'lambda': 0.0784})], _SUM_MSG),
    # two families: every family is checked, and the sum runs over families
    ([dict(beta=0.0064, **{'lambda': 0.0784}), dict(beta=-0.1, **{'lambda': 0.5})], _PRE_MSG),
    ([dict(beta=0.6, **{'lambda': 0.0784}), dict(beta=0.6, **{'lambda': 0.5})], _SUM_MSG),
]
_BAD_IDS = ['beta-negative', 'lambda-negative', 'beta-1.5', 'second-family-negative',
            'two-families-sum-1.2']


@pytest.mark.parametrize('pre,msg', _BAD_FAMILIES, ids=_BAD_IDS)
def test_n4_steady_source_checks_precursors(pre, msg):
    med = dict(D=1.3, v=2.2e5, sigma_a=0.012, nu_sigma_f=0.01, u=20.0)
    with pytest.raises(ValueError, match=re.escape(msg)):
        flowing.steady_source_cell_averages(med, pre, 40.0, None, 1.0, slab_1d(40.0, 8),
                                            source_n=1.0)


def test_n4_steady_source_valid_precursors_solve():
    med = dict(D=1.3, v=2.2e5, sigma_a=0.012, nu_sigma_f=0.01, u=20.0)
    out = flowing.steady_source_cell_averages(med, _N3_PRE, 40.0, None, 1.0,
                                              slab_1d(40.0, 8), source_n=1.0)
    assert np.all(np.isfinite(np.asarray(out[0])))


_SHOOT_MED = dict(D=1.3, v=2.2e5, sigma_a=0.012, nu_sigma_f=0.01, u=20.0)


def _shoot(pre, omega=0.3):
    return shooting.harmonic_source_cell_averages(_SHOOT_MED, pre, 40.0, slab_1d(40.0, 8),
                                                  omega, None, 1.0, 1.0)


def test_n5_shooting_checks_precursors():
    pre = [dict(beta=0.6, **{'lambda': 0.0784}), dict(beta=0.6, **{'lambda': 0.5})]
    with pytest.raises(ValueError, match=re.escape(_SUM_MSG)):
        _shoot(pre)


@pytest.mark.parametrize('pre,msg', _BAD_FAMILIES, ids=_BAD_IDS)
def test_n5_shooting_refuses_bad_families(pre, msg):
    with pytest.raises(ValueError, match=re.escape(msg)):
        _shoot(pre)


def test_n5_shooting_valid_families_solve():
    pre = [dict(beta=0.3, **{'lambda': 0.0784}), dict(beta=0.3, **{'lambda': 0.5})]
    out = _shoot(pre)
    assert all(np.all(np.isfinite(np.asarray(o))) for o in out)


@pytest.mark.parametrize('lam', [0.0, -0.05])
def test_n6_fv_check_refuses_nonpositive_lambda(lam):
    med = dict(D=1.0, v=2.2e5, sigma_a=1e-2, nu_sigma_f=1.02e-2, u=20.0)
    pre = [dict(beta=0.0064, **{'lambda': lam})]
    with pytest.raises(ValueError) as ei:
        flowing._fv_perron_scale_1g(med, pre, 100.0, None, 1.0)
    assert str(ei.value) == _PRE_MSG


# ==========================================================================
# N7: u <= 0 before the default k
# ==========================================================================

@pytest.mark.parametrize('kw', [{}, {'k': 0.01}], ids=['k-default', 'k-given'])
def test_n7_propagating_refuses_zero_speed(kw):
    med, pre = _shipped('msr_2g_flowing')
    med0 = dict(med, u=0.0)
    with pytest.raises(ValueError, match='requires positive velocity'):
        flowing.propagating_reference_cell_averages(med0, pre, slab_1d(100.0, 10), 1.0, None,
                                                    1.0, {'sigma_a': 1e-5}, **kw)


# ==========================================================================
# N8, N9: the walk's final cell
# ==========================================================================

_REG1 = [(0., 100., dict(nu_sigma_f=np.array([1.]), sigma_a=np.array([1.])))]


def _cells():
    """The walk's cells relative to the upper bound, computed here: 3e-3
    refined by 8 until at most _CRIT_RTOL = 1e-5."""
    c = [3e-3]
    while c[-1] > 1e-5:
        c.append(c[-1]/8)
    return c


def test_walk_constants():
    assert (flowing._SCAN_CELL, flowing._SCAN_REFINE, flowing._SCAN_MAX_CELLS,
            flowing._CRIT_RTOL) == (3e-3, 8, 20000, 1e-5)
    assert len(_cells()) == 4 and f'{_cells()[-1]:.1e}' == '5.9e-06'


def test_n8_capped_walk_reports_its_last_pass():
    # The S1-02 zero-flux no-root case: bounds [0, 1.00001], passes of 3e-3
    # and 3.75e-4 walked (334 and 2667 cells), the third (21334 cells) above
    # the cap. The message names the second pass's cell, not the skipped
    # third's 4.7e-05.
    seen = []

    def det(f):
        seen.append(float(f))
        return 1.0
    with pytest.raises(ValueError) as ei:
        flowing._scan_1g(det, lambda f: 'unresolved', _REG1, 0.0, 1e-13, 1.0, 100.0, [],
                         leaky=True)
    msg = str(ei.value)
    c = flowing._SCAN_CELL/flowing._SCAN_REFINE
    assert f'{c:.1e}' == f'{_cells()[1]:.1e}'
    assert f'down to a scan cell of {c:.1e} (relative; 20000 cells a pass)' in msg, msg
    assert '4.7e-05' not in msg, msg
    # the record: two descending passes walked
    starts = [i for i in range(1, len(seen)) if seen[i] > seen[i-1]]
    assert len(starts) == 1, starts
    assert starts[0]-1 == 334 and len(seen)-starts[0] == 2667


@pytest.mark.parametrize('det,cell', [
    (lambda x: x-0.5, 3e-3),                       # found on the first pass
    (lambda x: (x-0.5)*(x-0.5009), 3e-3/8),        # a pair one 3e-3 cell holds
], ids=['pass-1', 'pass-2'])
def test_n8_undetermined_exit_reports_the_pass_walked(det, cell):
    # An undetermined root ends the walk after the pass that met it (no cap):
    # the message names that pass's cell, not the 8x coarser one. A higher
    # mode at 0.9 is supplied as a refused grid root (bracket end 0.3, so the
    # walk covers [0.3, top]); its class is 'negative', every root the walk
    # finds is classified 'undetermined'.
    classified = []

    def classify(f):
        classified.append(f)
        return 'undetermined'
    with pytest.raises(ValueError) as ei:
        flowing._scan_1g(det, classify, _REG1, 0.0, 1e-13, 1.0, 100.0, [(0.9, 'negative', 0.3)],
                         leaky=True)
    msg = str(ei.value)
    assert len(classified) == (1 if cell == 3e-3 else 2), classified
    assert f'at a scan cell of {cell:.1e} (relative)' in msg, msg
    assert f'{8*cell:.1e} (relative)' not in msg, msg


def test_n8_uncapped_walk_reports_the_final_cell():
    def det(f):
        return 1.0
    with pytest.raises(ValueError) as ei:
        flowing._scan_1g(det, lambda f: 'unresolved', _REG1, 0.0, 1e-13, 1.0, 100.0, [])
    msg = str(ei.value)
    assert 'down to a scan cell of 5.9e-06 (relative)' in msg, msg


@pytest.mark.parametrize('root,npass', [(0.5, 3), (0.99, 4)], ids=['capped', 'uncapped'])
def test_n9_walk_root_carries_its_final_cell(root, npass):
    # One simple det root, classified unresolved: the walk returns it as the
    # largest root found, a float carrying the cell of its last pass walked.
    # Root at 0.5 (leaky, bounds [0, top]): the fourth pass needs 85335 cells
    # (cap 20000), so the third (3e-3/64) is the last walked; root at 0.99:
    # every pass runs, the last 3e-3/512.
    classified = []

    def classify(f):
        classified.append(f)
        return 'unresolved'
    f = flowing._scan_1g(lambda x: x-root, classify, _REG1, 0.0, 1e-13, 1.0, 100.0, [],
                         leaky=True)
    assert isinstance(f, float) and len(classified) == 1
    assert abs(f-root) <= 1e-12 and float(f) == f and hash(float(f)) == hash(f)
    want = _cells()[npass-1]
    assert abs(f.final_cell-want) <= 1e-12*want, (f.final_cell, want)


def _fa_slab():
    """Fuel (0, 50) | absorber (50, 80), 1 group, no family, reflecting."""
    fuel = dict(D=1.3, v=2.2e5, sigma_a=0.01, nu_sigma_f=0.012, u=20.0)
    absorber = dict(D=1.0, v=2.2e5, sigma_a=0.002, nu_sigma_f=0.0, u=20.0)
    regions = [dict(x0=0., x1=50., medium=fuel), dict(x0=50., x1=80., medium=absorber)]
    return absorber, regions


@pytest.mark.parametrize('cell', [3e-3/8, 3e-3/64, None], ids=['3.75e-4', '4.7e-5', 'plain'])
def test_n9_critical_sigma_a_passes_the_walk_cell(monkeypatch, cell):
    # critical_sigma_a's dominance refusal names the cell of the walk that
    # produced the root. The walk is stubbed to return 0.97 x the true
    # fundamental (a lower root: the independent check puts it above, so
    # the "a root lies above" clause), as a walk root with the given final
    # cell; a plain double has no cell and the message keeps the cell of a
    # walk that runs every pass.
    absorber, regions = _fa_slab()
    f_true = flowing._fv_perron_scale_1g(absorber, [], 80.0, None, 1.0,
                                         regions=regions)['scale']
    f = 0.97*f_true
    ret = f if cell is None else flowing._walk_root(f, cell)
    monkeypatch.setattr(flowing, '_scan_1g', lambda *a, **k: ret)
    with pytest.raises(ValueError) as ei:
        flowing.critical_sigma_a(absorber, [], 80.0, None, 1.0, regions=regions)
    msg = str(ei.value)
    assert 'a root lies above' in msg, msg
    want = _cells()[-1] if cell is None else cell
    assert f'closer than its final cell of {want:.1e} (relative)' in msg, msg
    if cell is not None:
        assert '5.9e-06' not in msg


def test_n9_dominance_message_from_a_walk_record():
    # A real walk's return handed to the decision rule: the 'above' message
    # quotes the walk's own final cell.
    f = flowing._scan_1g(lambda x: x-0.5, lambda x: 'unresolved', _REG1, 0.0, 1e-13, 1.0,
                         100.0, [], leaky=True)
    top = 1.2
    res = dict(scale=f+1e-2*top, mesh_difference=3e-6, top=top, levels=1, scales=[f, f],
               unknowns=1000)
    msg = flowing._dominance_refusal(f, 0.01, res, final_cell=f.final_cell)
    assert f'closer than its final cell of {f.final_cell:.1e} (relative)' in msg, msg
    assert f'{f.final_cell:.1e}' == '4.7e-05'


# ==========================================================================
# N10: coefficients of more than two dimensions
# ==========================================================================

@pytest.mark.parametrize('shape', [(2, 3, 1), (1, 1, 3)])
def test_n10_group_count_refuses_3d_d(shape):
    with pytest.raises(ValueError, match='D must be a scalar, 1-D or'):
        flowing._group_count(np.ones(shape), 3)


@pytest.mark.parametrize('shape', [(2, 3, 1), (1, 1, 3)])
def test_n10_per_cell_refuses_3d(shape):
    with pytest.raises(ValueError, match='sigma_a must be a scalar, 1-D or'):
        flowing._per_cell(np.ones(shape), 1, 3, 'sigma_a')


@pytest.mark.parametrize('shape', [(2, 3, 1), (1, 1, 3)])
def test_n10_public_solve_refuses_3d_d(shape):
    mesh = slab_1d(30.0, 3)
    with pytest.raises(ValueError, match='D must be a scalar, 1-D or'):
        flowing.solve_coupled_arrays(mesh, 1.3*np.ones(shape), 2.2e5, 0.012, 0.01, 20.0,
                                     _N3_PRE, 0.3, source_n=1.0)


def test_n10_public_solve_refuses_3d_sigma_a():
    # D is fine, so only _per_cell can refuse the (1, 1, n) sigma_a
    mesh = slab_1d(30.0, 3)
    with pytest.raises(ValueError, match='sigma_a must be a scalar, 1-D or'):
        flowing.solve_coupled_arrays(mesh, 1.3, 2.2e5, 0.012*np.ones((1, 1, 3)), 0.01, 20.0,
                                     _N3_PRE, 0.3, source_n=1.0)


def test_n10_two_d_still_accepted():
    a = flowing._per_cell(np.full((1, 3), 0.5), 1, 3, 'sigma_a')
    assert a.shape == (1, 3) and np.all(a == 0.5)
    assert flowing._group_count(np.full((2, 3), 1.0), 3) == 2


# ==========================================================================
# N13: non-finite omega in shooting
# ==========================================================================

@pytest.mark.parametrize('omega', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('pre', [[], _N3_PRE], ids=['no-family', 'one-family'])
def test_n13_shooting_refuses_nonfinite_omega(omega, pre):
    with pytest.raises(ValueError, match='omega must be finite'):
        _shoot(pre, omega)


# ==========================================================================
# N14: one beta per family on the 1-group stagnant paths
# ==========================================================================

_STAG = dict(D=1.3, v=2.2e5, sigma_a=0.0101, nu_sigma_f=0.01, u=0.0)
_STAG_MESH = slab_1d(50.0, 6)


@pytest.mark.parametrize('beta', [[0.0064], np.array([0.0064]), (0.0064,)],
                         ids=['list', 'array', 'tuple'])
def test_n14_one_element_beta_is_the_scalar(beta):
    lam = {'lambda': 0.0784}
    pre1, pres = [dict(beta=beta, **lam)], [dict(beta=0.0064, **lam)]
    a = operators.noise_block(_STAG_MESH, _STAG, pre1, 0.3).toarray()
    b = operators.noise_block(_STAG_MESH, _STAG, pres, 0.3).toarray()
    assert np.array_equal(a, b)
    a = operators.noise_operator_reduced(_STAG_MESH, _STAG, pre1, 0.3).toarray()
    b = operators.noise_operator_reduced(_STAG_MESH, _STAG, pres, 0.3).toarray()
    assert np.array_equal(a, b)
    w = np.array([0.1, 1.0, 10.0])
    a = analytical.g_uniform_1g(w, 2.0, 2.2e5, 0.01, pre1)
    b = analytical.g_uniform_1g(w, 2.0, 2.2e5, 0.01, pres)
    assert a.shape == (3,) and np.array_equal(a, b)


def test_n14_scalar_block_entries():
    # the scalar-beta block against its definition, (1 + C) n x (1 + C) n
    lam, beta = 0.0784, 0.0064
    A = operators.noise_block(_STAG_MESH, _STAG, [dict(beta=[beta], **{'lambda': lam})],
                              0.3).toarray()
    n = _STAG_MESH.n_cells
    assert A.shape == (2*n, 2*n)
    np.testing.assert_array_equal(np.diag(A[n:, :n]), -beta*_STAG['nu_sigma_f'])
    np.testing.assert_array_equal(np.diag(A[n:, n:]), lam+0.3j)
    np.testing.assert_array_equal(np.diag(A[:n, n:]), -lam)


@pytest.mark.parametrize('beta', [[0.003, 0.003], np.array([0.003, 0.003])],
                         ids=['list', 'array'])
def test_n14_per_group_beta_refused_on_1g_paths(beta):
    pre = [dict(beta=beta, **{'lambda': 0.0784})]
    operators.check_precursors(pre)                # accepted for the multigroup paths
    for fn in (lambda: operators.noise_block(_STAG_MESH, _STAG, pre, 0.3),
               lambda: operators.noise_operator_reduced(_STAG_MESH, _STAG, pre, 0.3),
               lambda: analytical.g_uniform_1g(np.array([0.1, 1.0]), 2.0, 2.2e5, 0.01, pre)):
        with pytest.raises(ValueError, match='one beta per family on the 1-group path'):
            fn()


# ==========================================================================
# N15: white_csd and lowpass_csd bound the stored matrix
# ==========================================================================

_B2 = float(np.finfo(float).max)/8                 # b_M = DBL_MAX/(4M), M = 2
_F = np.array([0.1, 1.0, 10.0])


def _builders():
    return [('white', lambda lev, **k: spectra.white_csd(_F, lev, **k)),
            ('lowpass', lambda lev, **k: spectra.lowpass_csd(_F, lev, 2.0, **k))]


@pytest.mark.parametrize('name', ['white', 'lowpass'])
@pytest.mark.parametrize('form', ['matrix', 'vector'])
def test_n15_bound_applies_to_the_stored_matrix(name, form):
    # 0.6 b_2 two-sided is 1.2 b_2 stored one-sided: refused; 0.4 b_2
    # two-sided (0.8 b_2 stored) passes. Both far from the bound.
    fn = dict(_builders())[name]
    lev = (lambda x: np.diag([x, x])) if form == 'matrix' else (lambda x: np.array([x, x]))
    with pytest.raises(ValueError, match='exceeds b_m'):
        fn(lev(0.6*_B2), sides='two')
    out = fn(lev(0.4*_B2), sides='two')
    assert np.all(np.isfinite(out))
    assert out[0, 0, 0].real == 2*(0.4*_B2)/(1.0 if name == 'white' else 1+(0.1/2.0)**2)
    # the stored matrix is what check_csd judges
    spectra.check_csd(out)
    with pytest.raises(ValueError):
        spectra.check_csd(np.broadcast_to(2*np.diag([0.6*_B2]*2).astype(complex),
                                          (3, 2, 2)))


@pytest.mark.parametrize('per', ['Hz', 'rad/s'])
@pytest.mark.parametrize('sides', ['one', 'two'])
@pytest.mark.parametrize('form', ['matrix', 'vector', 'scalar'])
def test_n15_ordinary_levels_unchanged(per, sides, form):
    # The base arithmetic: to_one_sided_per_hz of the level matrix, unchecked
    # (check_csd returns its input unmodified, F5), broadcast (white) or
    # divided by 1 + (f/f_c)^2 (low-pass).
    lev = {'matrix': np.diag([1.0, 2.0]), 'vector': np.array([1.0, 2.0]),
           'scalar': 1.5}[form]
    m = np.diag(np.atleast_1d(np.asarray(lev, dtype=float))).astype(complex) \
        if form != 'matrix' else np.asarray(lev, dtype=complex)
    factor = (2*math.pi if per == 'rad/s' else 1.0)*(2.0 if sides == 'two' else 1.0)
    m1 = m if factor == 1.0 else m*factor
    w = spectra.white_csd(_F, lev, per=per, sides=sides)
    assert np.array_equal(w, np.broadcast_to(m1, (3,)+m1.shape))
    lp = spectra.lowpass_csd(_F, lev, 2.0, per=per, sides=sides)
    assert np.array_equal(lp, m1[None]/(1.0+(_F/2.0)**2)[:, None, None])


# ==========================================================================
# N16: the propagating record's basis text
# ==========================================================================

def test_n16_basis_text():
    med, pre = _shipped('msr_1g_flowing')
    m = slab_1d(100.0, 64)
    s = noise_sim.flowing_system(m, med, pre, None, 1.0, verified_band_rad_s=(0.1, 1e3),
                                 left='zero_flux', right='zero_flux')
    d = [noise_sim.Detector('w', 'window', x_lo_cm=29.0, x_hi_cm=31.0)]
    t = [noise_sim.Term('absorption', noise_sim.uniform(), 0, 'relative', -1.0)]
    r = noise_field.field_csd(s, d, t, noise_field.propagating(s, 1.0), [0.1])
    basis = r['propagating_verification']['basis']
    assert '1024 uniform cells' in basis and 'n >= 1024' not in basis, basis
    assert 'exact_route_checked says which calls were checked' in basis, basis


# ==========================================================================
# N17: fv2d.solve at omega = 0 (owner ruling: refuse order 0 only)
# ==========================================================================

_BAND = (0.1, 1.0e3)


@pytest.fixture(scope='module')
def xz_critical():
    med, pre = _shipped('msr_2g_flowing')
    return fv2d.system_2d(fv2d.grid_xz(100.0, 100.0, 8, 10), 20.0, 'channel', med, pre,
                          loop_time_s=8.0, return_fraction=1.0, verified_band_rad_s=_BAND)


def test_n17_critical_xz_refuses_omega_zero(xz_critical):
    s = xz_critical
    assert s.phi0 is not None
    src = np.ones((s.G, s.nx, s.nz))
    for kw in ({'source_n': src}, {}, {'source_c': np.ones((s.C, s.nx, s.nz))}):
        with pytest.raises(ValueError, match='omega = 0 at order 0'):
            fv2d.solve(s, 0.0, **kw)
    with pytest.raises(ValueError, match='omega = 0 at order 0'):
        fv2d.solve(s, source_n=src)                       # the default omega
    out = fv2d.solve(s, 0.5, source_n=src)
    assert np.all(np.isfinite(out['x'])) and out['backward_error'] < 1e-12


def test_n17_subcritical_nu_scale_solves_at_omega_zero(xz_critical):
    med, pre = _shipped('msr_2g_flowing')
    s9 = fv2d.system_2d(fv2d.grid_xz(100.0, 100.0, 8, 10), 20.0, 'channel', med, pre,
                        loop_time_s=8.0, return_fraction=1.0, verified_band_rad_s=_BAND,
                        nu_scale=0.9*xz_critical.nu_scale)
    assert s9.phi0 is None
    out = fv2d.solve(s9, 0.0, source_n=np.ones((s9.G, s9.nx, s9.nz)))
    assert np.all(np.isfinite(out['x'])) and out['backward_error'] < 1e-12
    # a positive source in a subcritical system: a positive flux, bounded
    assert np.all(out['phi'].real > 0) and np.abs(out['x']).max() < 1e8


@pytest.fixture(scope='module')
def rz_critical():
    med, pre = _shipped('msr_1g_flowing')
    return fv2d.system_2d(fv2d.grid_rz(75.0, 100.0, 6, 8), 20.0, 'channel', med, pre,
                          loop_time_s=8.0, return_fraction=1.0, verified_band_rad_s=_BAND)


def test_n17_rz_orders(rz_critical):
    s = rz_critical
    src = np.ones((s.G, s.nx, s.nz))
    with pytest.raises(ValueError, match='omega = 0 at order 0'):
        fv2d.solve(s, 0.0, source_n=src, order=0)
    for m in (1, 2):
        out = fv2d.solve(s, 0.0, source_n=src, order=m)
        assert np.all(np.isfinite(out['x'])) and out['backward_error'] < 1e-12
        assert np.abs(out['x']).max() < 1e8


# ==========================================================================
# N18: the minimum grid of the criticality eigen-solve
# ==========================================================================

def _families(k):
    return [dict(beta=0.001, **{'lambda': 0.05*(i+1)}) for i in range(k)]


@pytest.mark.parametrize('nz,nfam,N', [(2, 1, 4), (1, 4, 5)], ids=['N4', 'N5'])
def test_n18_small_grid_refused(nz, nfam, N):
    med, _ = _shipped('msr_1g_flowing')
    pre = _families(nfam)
    assert 1*(1+nfam)*nz == N
    with pytest.raises(ValueError) as ei:
        fv2d.system_2d(fv2d.grid_xz(100.0, 100.0, 1, nz), 20.0, 'open', med, pre,
                       verified_band_rad_s=_BAND)
    msg = str(ei.value)
    assert f'{N} unknowns' in msg and 'at least 6' in msg, msg


def test_n18_six_unknowns_build():
    med, pre = _shipped('msr_1g_flowing')
    s = fv2d.system_2d(fv2d.grid_xz(100.0, 100.0, 1, 3), 20.0, 'open', med, pre,
                       verified_band_rad_s=_BAND)
    assert s.n_unknowns == 6 and s.phi0 is not None and np.isfinite(s.nu_scale)


def test_n18_eigs_k_unchanged():
    assert fv2d.EIGS_K == 4


# ==========================================================================
# N19: non-finite standoff moments
# ==========================================================================

@pytest.fixture(scope='module')
def disk():
    med, pre = _shipped('msr_1g_flowing')
    return modal.disk_system(75.0, slab_1d(100.0, 8), med, pre, 8.0, 1.0,
                             verified_band_rad_s=(0.01, 1000.0))


def test_n19_underflowing_standoff_raises(disk):
    det = modal.DiskStandoffDetector('s', 0.0, 50.0, 1e-321)
    with np.errstate(all='ignore'):
        with pytest.raises(FloatingPointError, match='non-finite standoff moments'):
            modal.disk_standoff_moments(disk, det, [0, 1])
        with pytest.raises(FloatingPointError, match='non-finite standoff moments'):
            modal.disk_standoff_local_factor(disk, det, modal.disk_point(37.5, 10.0),
                                             cross_section=False)
        with pytest.raises(FloatingPointError, match='non-finite standoff moments'):
            modal.standoff_moments(75.0, slab_1d(100.0, 8), 1e-321, 50.0, [0, 1])


def test_n19_small_standoff_unchanged(disk):
    det = modal.DiskStandoffDetector('s', 0.0, 50.0, 1e-5)
    C = modal.disk_standoff_moments(disk, det, [0, 1, 3])
    C2 = modal.standoff_moments(75.0, slab_1d(100.0, 8), 1e-5, 50.0, [0, 1, 3])
    assert C.shape == (3, 8) and np.all(np.isfinite(C)) and np.array_equal(C, C2)
    # G6a.10 (c): R sum_k C_0,k = Omega/pi; 1e-5 cm off the wall the wall
    # fills nearly a half space, Omega -> 2 pi (measured 1.99934)
    assert abs(75.0*C[0].sum()-2.0) < 1e-2
